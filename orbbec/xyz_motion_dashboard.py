"""XYZ four-component comparison and timestamped raw accelerometer/gyroscope curves."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from imu_height_report import rotation

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/amov/navside_real/NavSide_log/Navside-9.1/logs/task_nav/imu_height')
OUTPUT = Path('/home/amov/Desktop/测试日志/IMU高度可视化/XYZ位移对照.html')


def mode(frame):
    if not frame['success']:
        return 3
    if frame['integrated'] == 1:
        return 2
    if frame['pnp'] == 1:
        return 1 if frame['state_before'] == 2 else 0
    return 3


def rig_position(position, imu_rotation, calibration):
    return np.asarray(position, float)-imu_rotation@rotation(calibration['rotation_xyzw']).T@np.asarray(calibration['position'])


def finite_vector(value):
    if value is None:
        return None
    array = np.asarray(value, dtype=float)
    return array.tolist() if array.shape == (3,) and np.isfinite(array).all() else None


def displacement(frame, calibration, map_rotation):
    """Return (visual delta, IMU delta). Missing estimates stay None."""
    r0 = np.asarray(frame['previous_rotation'], dtype=float).reshape(3, 3)
    p0 = rig_position(frame['previous_position'], r0, calibration)
    visual = None
    if frame.get('visual_valid') == 1:
        rv = np.asarray(frame['visual_rotation'], dtype=float).reshape(3, 3)
        visual = map_rotation@(rig_position(frame['visual_position'], rv, calibration)-p0)
    elif 'visual_valid' not in frame and mode(frame) == 0:
        # Old logs contain a genuine visual result only in the visual-only branch.
        rv = np.asarray(frame['output_rotation'], dtype=float).reshape(3, 3)
        visual = map_rotation@(rig_position(frame['pnp_position'], rv, calibration)-p0)
    inertial = None
    if (frame['state_before'] == 2 and frame['gravity_valid_before']
            and frame['dt_s'] > 0 and frame['samples_omitted'] == 0 and frame['sample_count'] > 0):
        if mode(frame) == 2:
            r1 = np.asarray(frame['output_rotation'], dtype=float).reshape(3, 3)
            inertial = map_rotation@(rig_position(frame['fallback_position'], r1, calibration)-p0)
        else:
            dt = frame['dt_s']
            change = (np.asarray(frame['previous_velocity'])*dt
                +.5*np.asarray(frame['gravity_before'])*dt*dt+r0@np.asarray(frame['delta_position']))
            r1 = r0@np.asarray(frame['delta_rotation'], dtype=float).reshape(3, 3)
            if np.isfinite(r1).all():
                u, _, vh = np.linalg.svd(r1)
                r1 = u@vh
                predicted = np.asarray(frame['previous_position'])+change
                inertial = map_rotation@(rig_position(predicted, r1, calibration)-p0)
    return finite_vector(visual), finite_vector(inertial)


def components(frame, calibration, map_rotation):
    """Visual/IMU current increments, previous-state prior residual, fused increment.

    The prior is a joint 15D previous-state factor, not an independent current
    displacement. Its rig-position correction is kept distinct and never faked
    from the input pose or from zero-filled missing data.
    """
    visual, inertial = displacement(frame, calibration, map_rotation)
    prior = fused = None
    if mode(frame) == 1:
        base = rig_position(frame['previous_position'],
                            np.asarray(frame['previous_rotation'], dtype=float).reshape(3, 3), calibration)
        if frame.get('prior_valid') == 1:
            before = rig_position(frame['prior_position'],
                np.asarray(frame['prior_rotation'], dtype=float).reshape(3, 3), calibration)
            after = rig_position(frame['prior_posterior_position'],
                np.asarray(frame['prior_posterior_rotation'], dtype=float).reshape(3, 3), calibration)
            prior = (map_rotation@(after-before)).tolist()
        if frame.get('inertial_pnp_valid') == 1:
            output = rig_position(frame['inertial_pnp_position'],
                np.asarray(frame['inertial_pnp_rotation'], dtype=float).reshape(3, 3), calibration)
        else:
            # In old successful inertial frames, output rotation is the current
            # PnP rotation; the later SBA feedback only changes bias.
            output = rig_position(frame['pnp_position'],
                np.asarray(frame['output_rotation'], dtype=float).reshape(3, 3), calibration)
        if output is not None:
            fused = (map_rotation@(output-base)).tolist()
    return tuple(finite_vector(v) for v in (visual, inertial, prior, fused))


def select_latest(root, count):
    if count <= 0:
        raise ValueError('--latest 必须为正整数')
    return sorted((p for p in Path(root).expanduser().glob('run_*')
                   if p.is_dir() and any(p.glob('slam_*/events.jsonl'))), reverse=True)[:count]


def raw_imu_streams(events, registrations, process, origin_ns, offset_s):
    """Preserve SDK values and each sensor's clock; remove repeated held gyro samples.

    imu_acquire pairs an accelerometer sample with the most recently received
    gyroscope sample. The latter can be reused, so its own timestamp is essential.
    Registration records only identify stages; they never replace raw values.
    """
    streams = [{}, {}]
    unknown = process+':0'
    for row in events:
        stage = process+':'+str(registrations.get(row['timestamp_ns'], 0))
        for target, field, stamp in zip(streams, ['acceleration', 'gyro'],
                                       [row['timestamp_ns'], row.get('gyro_timestamp_ns')]):
            if stamp is None:
                continue
            values = finite_vector(row.get(field))
            if values is None:
                continue
            if stamp not in target or (target[stamp][4] == unknown and stage != unknown):
                target[stamp] = [offset_s+(stamp-origin_ns)/1e9, *values, stage, str(stamp)]
    return {name: sorted(stream.values(), key=lambda p:p[0])
            for name, stream in zip(['acceleration', 'gyro'], streams)}


def read(root, csv_root):
    root = Path(root).expanduser().resolve()
    parts = root.name.split('_')
    label = root.name
    if len(parts) > 2 and len(parts[2]) == 6:
        day, tm = parts[1], parts[2]
        label = day[4:6]+'-'+day[6:8]+' '+':'.join(tm[i:i+2] for i in [0, 2, 4])
    rows, stages, csv_rows, warnings = [], [], [], []
    raw_imu = dict(acceleration=[], gyro=[])
    guard_rows = []
    sensor_origin = host_origin = None
    has_prior = False
    for process in sorted(root.glob('slam_*')):
        path = process/'events.jsonl'
        if not path.is_file():
            continue
        frames, creates, pubs, acquired, registrations = [], {}, [], [], {}
        with path.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    warnings.append('日志含未完整或无法解析的行，已跳过')
                    continue
                if row['kind'] == 'frame':
                    frames.append(row)
                    has_prior = has_prior or 'prior_valid' in row
                elif row['kind'] == 'tracker_create':
                    creates[row['tracker_id']] = row
                elif row['kind'] == 'publish' and row.get('anchored'):
                    pubs.append(row)
                elif row['kind'] == 'imu_acquire':
                    acquired.append(row)
                elif row['kind'] == 'imu_register':
                    registrations[row['timestamp_ns']] = row['tracker_id']
        by_frame = {(r['tracker_id'], r['timestamp_ns']):r for r in frames}
        transforms = {}
        for pub in pubs:
            tid = pub.get('tracker_id')
            if tid in transforms or (tid, pub['timestamp_ns']) not in by_frame or tid not in creates:
                continue
            first = by_frame[(tid, pub['timestamp_ns'])]
            calibration = creates[tid]['imu_calibration'][0]['rig_from_imu']
            ro = np.asarray(first['output_rotation']).reshape(3, 3)@rotation(calibration['rotation_xyzw']).T
            transforms[tid] = rotation(pub['rotation_xyzw'])@ro.T
            stages.append(dict(key=process.name+':'+str(tid), label='行进段 '+str(len(stages)+1)))
        eligible = [f for f in frames if f['tracker_id'] in transforms]
        if not eligible and not acquired:
            continue
        # Sensor intervals within a process; host time stitches process restarts
        # without superimposing reset camera-clock epochs.
        first = min([stream[0] for stream in [frames, acquired] if stream],
                    key=lambda row:row['timestamp_ns'])
        if sensor_origin is None:
            sensor_origin = first['timestamp_ns']
            host_origin = first.get('monotonic_ns')
        process_origin = first['timestamp_ns']
        offset = ((first['monotonic_ns']-host_origin)/1e9
                  if host_origin is not None and 'monotonic_ns' in first
                  else (process_origin-sensor_origin)/1e9)
        streams = raw_imu_streams(acquired, registrations, process.name, process_origin, offset)
        for name, samples in streams.items():
            raw_imu[name].extend(samples)
        for frame in eligible:
            tid = frame['tracker_id']
            calibration = creates[tid]['imu_calibration'][0]['rig_from_imu']
            values = components(frame, calibration, transforms[tid])
            t = offset+(frame['timestamp_ns']-process_origin)/1e9
            key = process.name+':'+str(tid)
            flattened = [v for group in values for v in (group if group is not None else [None]*3)]
            rows.append([t, *flattened, key, str(frame['timestamp_ns'])])
            if 'guard_mode' in frame:
                guard_rows.append([t,frame['guard_mode'],frame.get('guard_source',0),frame.get('guard_reason',0),
                    frame.get('guard_recovery_count',0),frame.get('guard_visual_speed'),frame.get('guard_visual_omega'),key])
            csv_row = dict(timestamp_ns=str(frame['timestamp_ns']), time_s=t, stage=key)
            for name in ['guard_mode','guard_source','guard_reason','guard_recovery_count','guard_visual_speed','guard_visual_omega']:
                csv_row[name]=frame.get(name)
            for name, group in zip(['visual_delta', 'imu_delta', 'prior_position_residual', 'inertial_pnp_delta'], values):
                for axis, value in zip('xyz', group if group is not None else [None]*3):
                    csv_row[name+'_'+axis+'_m'] = value
            csv_rows.append(csv_row)
    rows.sort(key=lambda r:r[0])
    guard_rows.sort(key=lambda r:r[0])
    csv_rows.sort(key=lambda r:r['time_s'])
    for samples in raw_imu.values():
        samples.sort(key=lambda p:p[0])
    csv_path = csv_root/(root.name+'_四项XYZ.csv')
    if csv_rows:
        with csv_path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
    raw_csv_path = csv_root/(root.name+'_原始IMU六轴.csv')
    if any(raw_imu.values()):
        with raw_csv_path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['sensor', 'time_s', 'timestamp_ns', 'stage', 'x', 'y', 'z', 'unit'])
            for name, unit in [('acceleration', 'm/s^2'), ('gyro', 'rad/s')]:
                for p in raw_imu[name]:
                    writer.writerow([name, p[0], p[5], p[4], *p[1:4], unit])
    counts = [sum(r[1+i*3] is not None for r in rows) for i in range(4)]
    if not rows:
        warnings.append('没有记录到已锚定的行进帧')
    elif not has_prior:
        warnings.append('旧日志未记录历史先验残差，该曲线留空；下次运行现有XYZ采集命令即可记录')
    elif not counts[2]:
        warnings.append('本组没有可用的先验位置残差，相关曲线留空')
    if not raw_imu['acceleration'] or not raw_imu['gyro']:
        warnings.append('部分原始IMU数据缺测，六轴图只显示实际记录的数据')
    return dict(name=label, directory=str(root), stages=stages, points=rows,
        guard=guard_rows,
        csv=str(csv_path) if csv_rows else None, counts=counts,
        raw_imu=raw_imu, raw_imu_csv=str(raw_csv_path) if any(raw_imu.values()) else None,
        visual_points=counts[0], imu_points=counts[1], prior_points=counts[2], fused_points=counts[3],
        warnings=list(dict.fromkeys(warnings)))


def build(roots, output=OUTPUT):
    output = Path(output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    csv_root = output.parent/'XYZ位移数据'
    csv_root.mkdir(exist_ok=True)
    runs = [read(Path(root), csv_root) for root in roots]
    if not runs:
        raise RuntimeError('没有找到指定的诊断日志')
    payload = dict(schema=3, runs=runs, created=datetime.now(timezone.utc).isoformat(),
        series=['图像约束：视觉位移', 'IMU约束：积分预测', '历史先验：上帧位置修正', '惯性PnP最终位移'])
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    template = (HERE/'xyz_motion_dashboard.html').read_text()
    temporary = output.with_suffix('.tmp')
    temporary.write_text(template.replace('__DATA__', data))
    temporary.replace(output)
    print('XYZ三图四项界面：'+str(output))
    for run in runs:
        print(run['name'], '图像/IMU/先验/最终 有效帧数：', '/'.join(map(str,run['counts'])))
        print('  原始加速度/角速度样本：', len(run['raw_imu']['acceleration']), '/', len(run['raw_imu']['gyro']))
        for warning in run['warnings']:
            print('  '+warning)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', nargs='*', type=Path)
    parser.add_argument('--latest', type=int, help='自动选择最新N组日志（默认4组）')
    parser.add_argument('--log-root', type=Path, default=ROOT, help='自动查找日志的父目录')
    parser.add_argument('--output', type=Path, help='自定义HTML输出路径')
    parser.add_argument('--no-open', action='store_true', help='只生成，不打开浏览器')
    parser.add_argument('--open', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.latest is not None and (args.latest <= 0 or args.directories):
        parser.error('--latest 必须为正整数，且不与手动目录同时使用')
    roots = args.directories or select_latest(args.log_root, args.latest if args.latest is not None else 4)
    if not roots:
        parser.error('没有找到含 events.jsonl 的日志目录')
    if args.latest is not None and len(roots) < args.latest:
        print('只找到'+str(len(roots))+'组日志，已全部选入。')
    output = Path(args.output).expanduser() if args.output else OUTPUT
    if args.latest is not None and args.output is None:
        tag = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
        output = OUTPUT.with_name('XYZ四项对照_'+tag+'_'+str(len(roots))+'组.html')
    report = build(roots, output)
    if args.open and not args.no_open:
        import os
        import subprocess
        env = dict(os.environ)
        for name in ['LD_PRELOAD', 'LD_LIBRARY_PATH']:
            env.pop(name, None)
        subprocess.Popen(['xdg-open', str(report)], env=env, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    return report


if __name__ == '__main__':
    main()
