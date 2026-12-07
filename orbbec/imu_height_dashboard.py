"""Build a self-contained, offline dashboard from saved production diagnostics."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = Path('/home/amov/navside_real/NavSide_log/Navside-9.1/logs/task_nav/imu_height')
DEFAULT_OUTPUT = Path('/home/amov/Desktop/测试日志/IMU高度可视化/最近三次实机日志.html')


def number(value):
    if value in (None, ''):
        return None
    if value in ('True', 'False'):
        return value == 'True'
    try:
        f = float(value)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return value


def rounded(value):
    if isinstance(value, float):
        return round(value, 8) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key:rounded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(item) for item in value]
    return value


FIELDS = dict(h='published_height_m', x='published_x_m', y='published_y_m', z='published_z_m',
    hn='height_imu_origin_m', a='a_h_mean_m_s2', ag='a_gravity_up_mean_m_s2',
    f='f_h_mean_m_s2', g='g_h_m_s2', gn='gravity_magnitude_m_s2', v='velocity_h_m_s', tilt='map_up_gravity_angle_deg',
    track='track_wall_ms', cpu='track_cpu_ms', capture='diagnostic_capture_ms',
    pnp='pnp', integrated='integrated', state='state_before', obs='observations',
    init='init_success', init_ms='event_ms', pred='imu_predicted_dh_m', dh='output_dh_m',
    bax='output_acc_bias_x', bay='output_acc_bias_y', baz='output_acc_bias_z',
    bgx='output_gyro_bias_x', bgy='output_gyro_bias_y', bgz='output_gyro_bias_z')


def read_run(root):
    from imu_height_report import process
    navigation_path = root/'navigation.json'
    navigation = json.loads(navigation_path.read_text()) if navigation_path.exists() else {}
    result = dict(id=root.name, name=root.name, map=navigation.get('ref_map', '?'),
                  source=str(root), frames=[], pubs=[], stages=[], events=[], planned=[], quality=[])
    match = re.search(r'run_(\d{8})_(\d{6})', root.name)
    if match:
        result['name'] = match[1][4:6]+'-'+match[1][6:8]+' '+':'.join(match[2][i:i+2] for i in [0,2,4])
    global_origin = None
    for proc in sorted(root.glob('slam_*')):
        events_path = proc/'events.jsonl'
        if not events_path.is_file():
            continue
        fusion = proc/'融合逐帧.csv'
        if not fusion.is_file() or fusion.stat().st_mtime_ns < events_path.stat().st_mtime_ns:
            process(proc, plot=False)
        raw_frames, creates, pubs, anchors = {}, {}, [], []
        malformed, count = 0, 0
        with events_path.open() as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                except ValueError:
                    malformed += 1
                    continue
                count += 1
                if row['kind'] == 'tracker_create':
                    creates[row['tracker_id']] = row
                elif row['kind'] == 'frame':
                    raw_frames[(row['tracker_id'], row['timestamp_ns'])] = (row, line_number)
                elif row['kind'] == 'publish' and row.get('anchored'):
                    pubs.append(row)
                elif row['kind'] == 'anchor':
                    anchors.append(row)
        status_path = proc/'status.json'
        status = json.loads(status_path.read_text()) if status_path.exists() else dict(closed=False)
        result['quality'].append(dict(process=proc.name, status=status, malformed=malformed, rows=count,
            source=str(events_path), bytes=events_path.stat().st_size))
        if not pubs:
            continue
        if global_origin is None:
            global_origin = min(row['timestamp_ns'] for row in pubs)
        origin = global_origin
        mapped = sorted({row['tracker_id'] for row in pubs if row.get('tracker_id') is not None})
        stage_by_tid = {}
        for tid in mapped:
            pp = sorted((row for row in pubs if row['tracker_id'] == tid), key=lambda row:row['timestamp_ns'])
            key = proc.name+':'+str(tid)
            stage = dict(key=key, tid=tid, label=f'行进段 {len(result["stages"])+1} · tracker {tid}',
                first=(pp[0]['timestamp_ns']-origin)/1e9, last=(pp[-1]['timestamp_ns']-origin)/1e9,
                h0=-pp[0]['position'][1], span=max(-row['position'][1] for row in pp)-min(-row['position'][1] for row in pp),
                source=str(events_path))
            result['stages'].append(stage)
            stage_by_tid[tid] = stage
            previous = None
            for row in pp:
                result['pubs'].append(dict(t=(row['timestamp_ns']-origin)/1e9, stage=key,
                    x=row['position'][0], y=row['position'][1], z=row['position'][2], h=-row['position'][1],
                    gap=(row['monotonic_ns']-previous['monotonic_ns'])/1e6 if previous else None,
                    ts=str(row['timestamp_ns'])))
                previous = row
            for threshold in [.1, .3, 1.]:
                hit = next((row for row in pp if abs(-row['position'][1]-stage['h0']) >= threshold), None)
                if hit:
                    result['events'].append(dict(t=(hit['timestamp_ns']-origin)/1e9, stage=key,
                        kind='height', label=f'高度估计相对段首变化达到 {threshold:.1f}m（参照阈值）'))
        with fusion.open(encoding='utf-8-sig', newline='') as stream:
            for csv_row in csv.DictReader(stream):
                tid = int(csv_row['tracker_id'])
                if tid not in stage_by_tid:
                    continue
                timestamp = int(csv_row['timestamp_ns'])
                native, line_number = raw_frames[(tid, timestamp)]
                row = dict(t=(timestamp-origin)/1e9, stage=stage_by_tid[tid]['key'], ts=str(timestamp), line=line_number)
                row.update({key:number(csv_row.get(value)) for key, value in FIELDS.items()})
                last = native['samples'][-1] if native['samples'] else None
                row['acc'] = last[1:4] if last else None
                row['gyro'] = last[4:7] if last else None
                row['imu_age_ms'] = (timestamp-last[0])/1e6 if last else None
                row['samples'] = native['sample_count']
                result['frames'].append(row)
                if row['init']:
                    result['events'].append(dict(t=row['t'], stage=row['stage'], kind='init',
                        label=f'惯性初始化成功 · 总耗时 {row["init_ms"]:.1f}ms'))
        for stage in stage_by_tid.values():
            frames = [row for row in result['frames'] if row['stage'] == stage['key']]
            stage['frames'] = len(frames)
            stage['init_count'] = sum(bool(row['init']) for row in frames)
            stage['max_track'] = max((row['track'] for row in frames if row['track'] is not None), default=None)
            stage['fallback'] = sum(row['integrated'] == 1 for row in frames)
            pp = [row for row in result['pubs'] if row['stage'] == stage['key']]
            stage['max_gap'] = max((row['gap'] for row in pp if row['gap'] is not None), default=None)
            peak = max(frames, key=lambda row:row['track'] or 0) if frames else None
            if peak:
                result['events'].append(dict(t=peak['t'], stage=stage['key'], kind='latency',
                    label=f'本段最大 Tracker.track 耗时 {peak["track"]:.1f}ms'))
    channel = navigation.get('slam_sched_file')
    if channel:
        command_path = Path(channel.replace('slam_sched_', 'nav_cmd_'))
        if command_path.is_file():
            for line in command_path.read_text().splitlines():
                if line.startswith('segment_load '):
                    command = json.loads(line.split(' ', 1)[1])
                    result['planned'].append([[-point[1], point[0]] for point in command['path_w']])
    result['frames'].sort(key=lambda row:row['t'])
    result['pubs'].sort(key=lambda row:row['t'])
    result['events'].sort(key=lambda row:row['t'])
    result['stats'] = dict(frames=len(result['frames']), published=len(result['pubs']),
        stages=len(result['stages']), init=sum(stage['init_count'] for stage in result['stages']),
        fallback=sum(stage['fallback'] for stage in result['stages']),
        height_span=max((stage['span'] for stage in result['stages']), default=0),
        max_track=max((stage['max_track'] or 0 for stage in result['stages']), default=0),
        max_gap=max((stage['max_gap'] or 0 for stage in result['stages']), default=0),
        dropped=sum(q['status'].get('dropped', 0) for q in result['quality']),
        closed=all(q['status'].get('closed', False) for q in result['quality']))
    return rounded(result)


def build(roots, output):
    output = Path(output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    runs = [read_run(Path(root)) for root in roots]
    runs = [run for run in runs if run['pubs']]
    if not runs:
        raise ValueError('没有可视化的已锚定位姿数据')
    simple_runs = []
    for run in runs:
        points = []
        for row in run['frames']:
            compensated, magnitude = row.get('ag'), row.get('gn')
            retained = compensated + magnitude if compensated is not None and magnitude is not None else None
            points.append([row['t'], compensated, retained, row['stage']])
        simple_runs.append(dict(name=run['name'], points=rounded(points)))
    payload = dict(created=datetime.now(timezone.utc).isoformat(), runs=simple_runs)
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    template = (HERE/'imu_gravity_simple.html').read_text()
    temporary = output.with_suffix('.html.tmp')
    temporary.write_text(template.replace('__DASHBOARD_DATA__', data), encoding='utf-8')
    temporary.replace(output)
    manifest = output.with_suffix('.sources.json')
    manifest.write_text(json.dumps(dict(created=payload['created'], source_directories=[str(root) for root in roots],
        runs=[dict(name=run['name'], stats=run['stats'], quality=run['quality']) for run in runs],
        interface_sha256=hashlib.sha256(output.read_bytes()).hexdigest()), ensure_ascii=False, indent=2)+'\n')
    print('交互界面：'+str(output))
    for run in runs:
        print(run['name'], json.dumps(run['stats'], ensure_ascii=False))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', type=Path, nargs='*')
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--latest', type=int, default=3)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    roots = args.directories or sorted((root for root in args.root.glob('run_*')
        if any(root.glob('slam_*/events.jsonl'))), key=lambda root:root.name, reverse=True)[:args.latest]
    build(roots, args.output)


if __name__ == '__main__':
    main()
