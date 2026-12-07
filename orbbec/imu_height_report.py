"""Offline plots from actual native frame intervals and fixed map-up projection."""
import argparse
import csv
import html
import json
import math
from pathlib import Path
from urllib.parse import quote

import numpy as np

NORMAL = np.array([0., -1., 0.])


def rotation(q):
    q = np.asarray(q, dtype=float)
    q /= np.linalg.norm(q)
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def exp_rotation(vector):
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = np.asarray(vector)/angle
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3)+math.sin(angle)*k+(1-math.cos(angle))*(k@k)


def derive(frame, map_from_odom):
    """Frame averages use the exact bias-corrected preintegration captured in C++."""
    r_map, t_map = map_from_odom
    n = r_map.T@NORMAL
    previous_r = np.array(frame['previous_rotation']).reshape(3, 3)
    previous_v = np.array(frame['previous_velocity'])
    position = np.array(frame['output_position'])
    result = dict(height_imu_origin_m=float(NORMAL@(r_map@position+t_map)),
        velocity_h_m_s=float(n@np.array(frame['output_velocity'])),
        previous_velocity_h_m_s=float(n@previous_v),
        output_dh_m=float(n@(position-np.array(frame['previous_position']))))
    dt = frame['dt_s']
    valid = bool(frame['gravity_valid_before'] and dt > 0 and frame['samples_omitted'] == 0)
    result['gravity_compensation_valid'] = valid
    if not valid:
        return result
    gravity = np.array(frame['gravity_before'])
    dv = np.array(frame['delta_velocity'])
    dp = np.array(frame['delta_position'])
    result.update(f_h_mean_m_s2=float(n@(previous_r@dv)/dt), g_h_m_s2=float(n@gravity),
                  a_h_mean_m_s2=float(n@(gravity+previous_r@dv/dt)),
                  imu_predicted_dh_m=float(n@(previous_v*dt+.5*gravity*dt*dt+previous_r@dp)))
    magnitude = float(np.linalg.norm(gravity))
    if magnitude > 1e-9:
        gravity_up = -gravity/magnitude
        result['a_gravity_up_mean_m_s2'] = float(gravity_up@(gravity+previous_r@dv/dt))
        result['gravity_magnitude_m_s2'] = magnitude
        result['map_up_gravity_angle_deg'] = float(np.degrees(np.arccos(np.clip(n@gravity_up, -1, 1))))
    return result


def projected_samples(frame, map_from_odom):
    """Reference acceleration from frame-start pose and within-frame gyro propagation.

    Uses the exact raw samples and initial preintegration biases. This is an
    estimated inter-frame attitude, not an independently measured 200Hz pose.
    The frame-mean curve above uses the actual corrected native delta instead.
    """
    if not frame['gravity_valid_before'] or frame['samples_omitted']:
        return []
    n = map_from_odom[0].T@NORMAL
    r0 = np.array(frame['previous_rotation']).reshape(3, 3)
    ba, bg = np.array(frame['original_acc_bias']), np.array(frame['original_gyro_bias'])
    gravity_h = float(n@np.array(frame['gravity_before']))
    delta = np.eye(3)
    result = []
    for sample in frame['samples']:
        ts, ax, ay, az, wx, wy, wz, dt = sample
        if dt <= 0 or not math.isfinite(dt):
            continue
        f_h = float(n@(r0@delta@(np.array([ax, ay, az])-ba)))
        result.append(dict(timestamp_ns=int(ts), f_h_propagated_m_s2=f_h,
                           g_h_m_s2=gravity_h, a_h_propagated_m_s2=f_h+gravity_h))
        delta = delta@exp_rotation((np.array([wx, wy, wz])-bg)*dt)
        u, _, vh = np.linalg.svd(delta)
        delta = u@vh
    return result


def load_events(path):
    rows, errors = [], 0
    with path.open(encoding='utf-8', errors='replace') as stream:
        for line in stream:
            try:
                rows.append(json.loads(line))
            except (json.JSONDecodeError, ValueError):
                errors += 1
    return rows, errors


def csv_write(path, rows):
    if not rows:
        path.write_text('no_data\n')
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def finite_stat(rows, key, function=max):
    values = [row[key] for row in rows if isinstance(row.get(key), (int, float)) and math.isfinite(row[key])]
    return float(function(values)) if values else None


def process(directory, plot=True):
    events, malformed = load_events(directory/'events.jsonl')
    creates = {row['tracker_id']: row for row in events if row['kind'] == 'tracker_create'}
    frames = [row for row in events if row['kind'] == 'frame']
    indexed = {(row['tracker_id'], row['timestamp_ns']): row for row in frames}
    publications = [row for row in events if row['kind'] == 'publish' and row.get('anchored')]
    transforms, pub_by_key = {}, {}
    pub_rows = []
    previous_publish = None
    for pub in publications:
        key = (pub.get('tracker_id'), pub['timestamp_ns'])
        pub_by_key[key] = pub
        pub_rows.append(dict(tracker_id=key[0], timestamp_ns=key[1], wall_time_ns=pub['wall_time_ns'],
            x_m=pub['position'][0], y_m=pub['position'][1], z_m=pub['position'][2],
            height_m=-pub['position'][1],
            publication_wall_gap_ms=(pub['monotonic_ns']-previous_publish['monotonic_ns'])/1e6
                if previous_publish and previous_publish.get('tracker_id') == key[0] else None))
        previous_publish = pub
        if key[0] in transforms or key not in indexed or key[0] not in creates:
            continue
        frame = indexed[key]
        calibration = creates[key[0]]['imu_calibration'][0]['rig_from_imu']
        r_rig_imu = rotation(calibration['rotation_xyzw'])
        t_rig_imu = np.array(calibration['position'])
        r_odom_imu = np.array(frame['output_rotation']).reshape(3, 3)
        r_odom_rig = r_odom_imu@r_rig_imu.T
        r_map_odom = rotation(pub['rotation_xyzw'])@r_odom_rig.T
        p_odom_rig = np.array(frame['output_position'])-r_odom_rig@t_rig_imu
        transforms[key[0]] = (r_map_odom, np.array(pub['position'])-r_map_odom@p_odom_rig)
    csv_write(directory/'发布位姿.csv', pub_rows)
    raw = []
    for row in events:
        if row['kind'] not in ['imu_acquire', 'imu_register']:
            continue
        item = dict(kind=row['kind'], tracker_id=row.get('tracker_id'), timestamp_ns=row['timestamp_ns'],
            gyro_timestamp_ns=row.get('gyro_timestamp_ns'))
        item.update(zip(['ax', 'ay', 'az'], row['acceleration']))
        item.update(zip(['wx', 'wy', 'wz'], row['gyro']))
        item['accel_minus_gyro_ms'] = ((row['timestamp_ns']-row['gyro_timestamp_ns'])/1e6
                                     if 'gyro_timestamp_ns' in row else None)
        raw.append(item)
    csv_write(directory/'原始IMU.csv', raw)
    derived, samples = [], []
    for frame in frames:
        tracker = frame['tracker_id']
        row = {key: frame[key] for key in ['tracker_id', 'timestamp_ns', 'previous_timestamp_ns', 'role',
            'state_before', 'state_after', 'pnp', 'integrated', 'success', 'observations', 'dt_s',
            'sample_count', 'samples_saved', 'samples_omitted', 'init_attempts', 'init_success',
            'event_ms', 'track_wall_ms', 'track_cpu_ms', 'diagnostic_capture_ms']}
        row['logged_monotonic_ns'] = frame.get('monotonic_ns')
        if tracker in transforms:
            row.update(derive(frame, transforms[tracker]))
            samples.extend(dict(tracker_id=tracker, **sample) for sample in projected_samples(frame, transforms[tracker]))
        pub = pub_by_key.get((tracker, frame['timestamp_ns']))
        if pub:
            row.update(published_height_m=-pub['position'][1], published_x_m=pub['position'][0],
                       published_y_m=pub['position'][1], published_z_m=pub['position'][2])
        for field in ['output_acc_bias', 'output_gyro_bias', 'gravity_before', 'gravity_after', 'previous_velocity',
                      'output_velocity', 'delta_position', 'delta_velocity']:
            for axis, value in zip('xyz', frame[field]):
                row[field+'_'+axis] = value if not field.startswith('gravity_') or frame[
                    'gravity_valid_before' if field == 'gravity_before' else 'gravity_valid_after'] else None
        derived.append(row)
    csv_write(directory/'融合逐帧.csv', derived)
    csv_write(directory/'高度加速度逐样本.csv', samples)
    status_path = directory/'status.json'
    status = json.loads(status_path.read_text()) if status_path.is_file() else dict(closed=False, error='缺少结束状态，可能为强制退出')
    summary = dict(directory=str(directory), status=status, malformed_lines=malformed,
        frames=len(frames), raw_records=len(raw), published=len(publications), projected_samples=len(samples),
        initialized_frames=sum(bool(row['init_success']) for row in frames),
        inertial_fallback_frames=sum(bool(row['integrated'] == 1) for row in frames),
        omitted_preintegration_samples=sum(row['samples_omitted'] for row in frames),
        diagnostic_errors=sum(row['kind'] == 'diagnostic_error' for row in events),
        max_track_wall_ms=finite_stat(derived, 'track_wall_ms'),
        max_publication_wall_gap_ms=finite_stat(pub_rows, 'publication_wall_gap_ms'),
        max_abs_a_h_mean_m_s2=finite_stat(derived, 'a_h_mean_m_s2', lambda x:max(map(abs, x))),
        trackers=[], plots=[])
    if plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for font in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
                     '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc']:
            if Path(font).is_file():
                from matplotlib import font_manager
                prop = font_manager.FontProperties(fname=font)
                plt.rcParams['font.family'] = prop.get_name()
                break
        plt.rcParams['axes.unicode_minus'] = False
    for tracker, create in creates.items():
        rows = [row for row in derived if row['tracker_id'] == tracker]
        pubs = [row for row in pub_rows if row['tracker_id'] == tracker]
        heights = [row['height_m'] for row in pubs]
        info = dict(tracker_id=tracker, role=create['role'], frames=len(rows),
                    mapped=tracker in transforms, height_first_m=heights[0] if heights else None,
                    height_last_m=heights[-1] if heights else None,
                    height_span_m=max(heights)-min(heights) if heights else None,
                    init_success=sum(row['init_success'] for row in rows),
                    fallback_frames=sum(row['integrated'] == 1 for row in rows))
        summary['trackers'].append(info)
        if not plot or not rows or create['role'] != 'travel':
            continue
        origin = rows[0]['timestamp_ns']
        t = np.array([(row['timestamp_ns']-origin)/1e9 for row in rows])
        def values(name):
            return np.array([row.get(name, np.nan) if row.get(name) is not None else np.nan for row in rows])
        fig, axes = plt.subplots(3, 2, figsize=(15, 11), constrained_layout=True, sharex=True)
        axes[0, 0].plot(t, values('published_height_m'), label='发布高度 h=-地图Y [m]', color='#1463b5')
        axes[0, 0].plot(t, values('height_imu_origin_m'), label='native IMU原点高度 [m]', alpha=.5)
        axes[0, 0].set_ylabel('高度 [m]')
        for axis, color in zip('xyz', ['#c43b3b', '#278448', '#3274bd']):
            axes[0, 1].plot(t, values('published_'+axis+'_m'), label='地图 '+axis.upper(), color=color)
        axes[0, 1].set_ylabel('发布坐标 [m]')
        ss = [row for row in samples if row['tracker_id'] == tracker]
        step = max(1, len(ss)//30000)
        axes[1, 0].plot([(row['timestamp_ns']-origin)/1e9 for row in ss[::step]],
                        [row['a_h_propagated_m_s2'] for row in ss[::step]],
                        label='帧前姿态传播参考', lw=.5, alpha=.35)
        axes[1, 0].plot(t, values('a_h_mean_m_s2'), label='实际预积分帧均值 a_h', lw=1.2)
        axes[1, 0].plot(t, values('a_gravity_up_mean_m_s2'), label='沿估计重力反方向的帧均值', lw=.8, alpha=.7)
        axes[1, 0].axhline(0, color='grey', lw=.7)
        axes[1, 0].set_ylabel('去重力竖直加速度 [m/s²]')
        axes[1, 1].plot(t, values('f_h_mean_m_s2'), label='偏置补偿后测量投影 f_h')
        axes[1, 1].plot(t, values('g_h_m_s2'), label='重力投影 g_h')
        axes[1, 1].set_ylabel('投影加速度 [m/s²]')
        axes[2, 0].plot(t, values('velocity_h_m_s'), label='native竖直速度')
        axes[2, 0].set_ylabel('速度 [m/s]')
        axes[2, 1].plot(t, values('track_wall_ms'), label='track 墙钟 [ms]')
        if pubs:
            axes[2, 1].plot([(row['timestamp_ns']-origin)/1e9 for row in pubs],
                            [row['publication_wall_gap_ms'] for row in pubs], label='发布墙钟间隔 [ms]', alpha=.7)
        axes[2, 1].set_ylabel('耗时 / 间隔 [ms]')
        for ax in axes.flat:
            for row in rows:
                if row['init_success']:
                    ax.axvline((row['timestamp_ns']-origin)/1e9, color='#148346', ls='--', alpha=.7)
            bad_t = [x for x, row in zip(t, rows) if row['integrated'] == 1]
            if bad_t:
                ax.scatter(bad_t, [0]*len(bad_t), transform=ax.get_xaxis_transform(), color='#dc8431', s=7,
                           label='底部橙点：惯性补偿')
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        for ax in axes[-1]:
            ax.set_xlabel('相对该tracker首帧的设备时间 [s]')
        fig.suptitle(f'IMU高度诊断 · tracker {tracker} · 固定地图向上方向(0,-1,0)\n'
                     '绿色虚线：初始化成功；初始化前净加速度留空；曲线均为估计，非外部真值', fontsize=13)
        filename = f'tracker_{tracker:04d}_高度曲线.png'
        fig.savefig(directory/filename, dpi=130)
        plt.close(fig)
        summary['plots'].append(str(directory/filename))
        fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True, sharex=True)
        axes[0, 0].plot(t, values('map_up_gravity_angle_deg'), label='估计重力与地图向上方向的夹角')
        axes[0, 0].set_ylabel('夹角 [deg]')
        for axis in 'xyz':
            axes[0, 1].plot(t, values('gravity_before_'+axis), label='g_'+axis)
            axes[1, 0].plot(t, values('output_acc_bias_'+axis), label='acc_bias_'+axis)
            axes[1, 1].plot(t, values('output_gyro_bias_'+axis), label='gyro_bias_'+axis)
        axes[0, 1].set_ylabel('tracker世界系重力 [m/s²]')
        axes[1, 0].set_ylabel('加速度偏置 [m/s²]')
        axes[1, 1].set_ylabel('陀螺仪偏置 [rad/s]')
        for ax in axes.flat:
            for row in rows:
                if row['init_success']:
                    ax.axvline((row['timestamp_ns']-origin)/1e9, color='#148346', ls='--', alpha=.7)
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        for ax in axes[-1]:
            ax.set_xlabel('设备时间 [s]')
        fig.suptitle(f'tracker {tracker} · 重力与偏置状态（各tracker世界系分别显示）')
        filename = f'tracker_{tracker:04d}_重力与偏置.png'
        fig.savefig(directory/filename, dpi=130)
        plt.close(fig)
        summary['plots'].append(str(directory/filename))
    if plot and publications:
        fig, axes = plt.subplots(3, 1, figsize=(14, 12), constrained_layout=True)
        origin = publications[0]['monotonic_ns']
        for tracker in creates:
            pubs = [row for row in publications if row.get('tracker_id') == tracker]
            if not pubs:
                continue
            axes[0].plot([(row['monotonic_ns']-origin)/1e9 for row in pubs],
                         [-row['position'][1] for row in pubs], label=f'tracker {tracker}')
            axes[1].plot([row['position'][0] for row in pubs], [row['position'][2] for row in pubs],
                         label=f'tracker {tracker}')
            rs = [row for row in derived if row['tracker_id'] == tracker and row.get('logged_monotonic_ns')]
            axes[2].plot([(row['logged_monotonic_ns']-origin)/1e9 for row in rs],
                         [row.get('a_h_mean_m_s2', np.nan) for row in rs], label=f'tracker {tracker}')
        for event in events:
            if event['kind'] == 'anchor':
                axes[0].axvline((event['monotonic_ns']-origin)/1e9, ls='--', color='grey', alpha=.5)
                axes[2].axvline((event['monotonic_ns']-origin)/1e9, ls='--', color='grey', alpha=.5)
        axes[0].set(xlabel='相对首次发布的墙钟时间 [s]', ylabel='发布高度 h=-地图Y [m]')
        axes[1].set(xlabel='地图 X [m]', ylabel='地图 Z [m]', aspect='equal')
        axes[2].set(xlabel='相对首次发布的墙钟时间 [s]', ylabel='实际帧均竖直加速度 [m/s²]')
        for ax in axes:
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        fig.suptitle('本进程全程总览 · 各tracker统一到发布地图坐标 · 灰虚线为重定位锚定')
        filename = '全程高度与轨迹.png'
        fig.savefig(directory/filename, dpi=130)
        plt.close(fig)
        summary['plots'].insert(0, str(directory/filename))
    return summary


def report(root, plot=True):
    root = Path(root).expanduser().resolve()
    directories = [root] if (root/'events.jsonl').is_file() else sorted(path.parent for path in root.glob('slam_*/events.jsonl'))
    if not directories:
        raise ValueError('未找到 events.jsonl：'+str(root))
    summaries = [process(directory, plot) for directory in directories]
    payload = dict(schema=1, height_normal_map=NORMAL.tolist(), processes=summaries,
        limitations=['使用固定地图Y法向；地图实际地面法向若不同，需要单独标定确认。',
                     '逐帧加速度均值来自native实际预积分；逐样本曲线使用帧前姿态传播，仅为参考估计。',
                     '惯性预测位移不是正常联合求解时的最终位置；速度参考点为IMU原点。',
                     '偏置反馈记录表示跟踪线程读到更新后的状态，未记录后台SBA精确提交时刻。',
                     '诊断记录有额外开销，应结合track墙钟、CPU和diagnostic_capture_ms判断。'])
    (root/'summary.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2)+'\n')
    lines = ['IMU高度诊断报告', '高度定义：h=-cuVSLAM地图Y；终端Z为平面方向，NavSide控制高度另固定为0.695m。',
             'f_h：测量投影；g_h：重力投影；a_h=f_h+g_h。初始化前不提供去重力加速度。']
    images = []
    for summary in summaries:
        lines += ['', '进程目录：'+summary['directory'], '记录完整性：'+json.dumps(summary['status'], ensure_ascii=False),
                  f"帧数={summary['frames']}；初始化成功事件={summary['initialized_frames']}；惯性补偿帧={summary['inertial_fallback_frames']}",
                  f"损坏JSON行={summary['malformed_lines']}；native遗漏IMU={summary['omitted_preintegration_samples']}；诊断错误={summary['diagnostic_errors']}",
                  f"最大track墙钟={summary['max_track_wall_ms']}ms；段内最大发布间隔={summary['max_publication_wall_gap_ms']}ms"]
        for tracker in summary['trackers']:
            lines.append('tracker：'+json.dumps(tracker, ensure_ascii=False))
        if not summary['initialized_frames']:
            lines.append('本进程没有记录到初始化成功事件，不能以本轮验证初始化后的融合行为。')
        for filename in summary['plots']:
            relative = Path(filename).relative_to(root)
            images.append(f'<figure><img src="{quote(str(relative))}" alt="高度诊断曲线"><figcaption>{html.escape(str(relative))}</figcaption></figure>')
    lines += ['', '分析边界：', *payload['limitations'], '',
              '排查顺序：先找高度开始变化时刻，再看a_h、竖直速度、偏置/重力、初始化和integrated标记。',
              '原始完整字段在events.jsonl；CSV可用表格软件打开并自行绘图。']
    text = '\n'.join(lines)+'\n'
    (root/'分析摘要.txt').write_text(text)
    (root/'报告.html').write_text('<!doctype html><meta charset="utf-8"><title>IMU高度诊断报告</title>'
        '<style>body{font:16px sans-serif;margin:24px;background:#fafafa}pre{white-space:pre-wrap}img{width:100%;max-width:1600px}figure{margin:24px 0}</style>'
        '<h1>IMU高度诊断报告</h1><pre>'+html.escape(text)+'</pre>'+''.join(images))
    print('[IMU高度] 报告：'+str(root/'报告.html'))
    return payload


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    options = parser.parse_args()
    report(options.directory)
