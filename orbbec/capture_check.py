"""Offline verification. PlaybackDevice reads files only; no physical device is opened."""
import argparse
import collections
import json
from pathlib import Path
import threading
import time

from capture_dataset import atomic_json, inspect_inputs


def inspect_bags(directory, sdk):
    results = []
    for path in sorted((Path(directory)/'raw').glob('*.bag')):
        result = dict(file=path.name, bytes=path.stat().st_size, counts={}, errors=[])
        counts = collections.Counter()
        last, first, max_gap = {}, {}, {}
        pipeline = playback = None
        done = threading.Event()
        try:
            if path.stat().st_size == 0:
                raise ValueError('空 bag')
            playback = sdk.PlaybackDevice(str(path))
            playback.set_playback_rate(8.)
            pipeline = sdk.Pipeline(playback)
            config = sdk.Config()
            enabled = []
            for name in ('LEFT_IR_SENSOR', 'RIGHT_IR_SENSOR', 'ACCEL_SENSOR', 'GYRO_SENSOR'):
                try:
                    profiles = pipeline.get_stream_profile_list(getattr(sdk.OBSensorType, name))
                    if profiles and profiles.get_count():
                        config.enable_stream(profiles.get_stream_profile_by_index(0))
                        enabled.append(name)
                except Exception:
                    pass  # A short startup segment may predate the IMU stream.
            if not enabled:
                raise ValueError('bag 内没有可回放的双目或 IMU profile')
            config.set_frame_aggregate_output_mode(sdk.OBFrameAggregateOutputMode.ANY_SITUATION)
            def on_frame(frames):
                try:
                    for name in ('LEFT_IR_FRAME', 'RIGHT_IR_FRAME', 'ACCEL_FRAME', 'GYRO_FRAME'):
                        frame = frames.get_frame(getattr(sdk.OBFrameType, name))
                        if frame is None:
                            continue
                        stamp = int(frame.get_timestamp_us())*1000
                        if stamp == last.get(name):
                            continue
                        if name in last:
                            max_gap[name] = max(max_gap.get(name, 0), stamp-last[name])
                        first.setdefault(name, stamp)
                        last[name] = stamp
                        counts[name] += 1
                except Exception as exc:
                    result['errors'].append(repr(exc))
                    done.set()
            armed = False
            def on_status(status):
                if armed and status == sdk.PlaybackStatus.Stopped:
                    done.set()
            playback.set_playback_status_change_callback(on_status)
            armed = True
            pipeline.start(config, on_frame)
            deadline = time.monotonic()+max(120, min(1800, path.stat().st_size/10_000_000+30))
            while not done.wait(.25):
                if time.monotonic() > deadline:
                    raise TimeoutError('bag 离线核验超时')
            result.update(counts=dict(counts), first_timestamp_ns=first, last_timestamp_ns=last,
                          max_gap_ns=max_gap, enabled_profiles=enabled)
            if not counts:
                result['errors'].append('没有解码出数据帧')
        except Exception as exc:
            result['errors'].append(repr(exc))
        finally:
            if pipeline is not None:
                try:
                    pipeline.stop()
                except Exception as exc:
                    result['errors'].append(repr(exc))
            pipeline = playback = None
        results.append(result)
    return results


def inspect_sba(directory):
    directory = Path(directory)
    status_path = directory/'sba/status.json'
    status = json.loads(status_path.read_text()) if status_path.exists() else None
    errors = []
    snapshots = []
    for path in sorted((directory/'sba').glob('init_*.json')):
        value = json.loads(path.read_text())
        inp = value['input']
        obs = len(inp['observation_xys'])
        if any(len(inp[k]) != obs for k in ('observation_infos', 'point_ids', 'pose_ids', 'camera_ids')):
            errors.append(path.name+': 观测数组长度不一致')
        for key, limit in (('point_ids', len(inp['points'])), ('pose_ids', len(inp['rig_poses'])),
                           ('camera_ids', len(value['cameras']))):
            if any(i < 0 or i >= limit for i in inp[key]):
                errors.append(path.name+': '+key+' 越界')
        if not value['finished']:
            errors.append(path.name+': 求解中断')
        if value['tracker_id'] < 0 or value['timestamp_ns'] < 0:
            errors.append(path.name+': 缺少 tracker/帧关联')
        if any(c['model'] != 'pinhole' for c in value['cameras']):
            errors.append(path.name+': 不支持的相机模型')
        for pose in inp['rig_poses']:
            pre = pose['preintegration']
            if pre['dT_s'] > 0 and not pre['measurements']:
                errors.append(path.name+': 缺少重积分所需原始 IMU')
        snapshots.append(dict(file=path.name, tracker_id=value['tracker_id'], timestamp_ns=value['timestamp_ns'],
                              poses=len(inp['rig_poses']), points=len(inp['points']), observations=obs,
                              solve_ok=value['solve_ok'], copy_ms=value['copy_ns']/1e6))
    if not status:
        errors.append('缺少 native 快照收尾状态')
    elif status['errors'] or status['expected'] != status['written'] or status['written'] != len(snapshots):
        errors.append('native 快照丢失或写盘失败')
    return dict(status=status, snapshots=snapshots, errors=errors)


def check(directory, sdk=None, verify_bytes=True):
    directory = Path(directory)
    errors = []
    run_file = directory/'run.json'
    if run_file.exists():
        run = json.loads(run_file.read_text())
        if run.get('exit_code') != 0 or run.get('cleanup_survivors'):
            errors.append('采集进程非正常退出或存在本轮残留进程')
    else:
        errors.append('缺少会话元数据 run.json')
    try:
        inputs = inspect_inputs(directory, verify_bytes)
        errors.extend(inputs['errors'])
    except Exception as exc:
        inputs = dict(error=repr(exc))
        errors.append('tracker 输入检查失败：'+repr(exc))
    try:
        sba = inspect_sba(directory)
        errors.extend(sba['errors'])
    except Exception as exc:
        sba = dict(error=repr(exc), snapshots=[])
        errors.append('SBA 检查失败：'+repr(exc))
    raw = inspect_bags(directory, sdk) if sdk is not None else []
    raw_counts = collections.Counter()
    for bag in raw:
        raw_counts.update(bag['counts'])
        errors.extend(f'{bag["file"]}: {e}' for e in bag['errors'])
    raw_verified = bool(raw) and all(raw_counts[k] for k in ('LEFT_IR_FRAME', 'RIGHT_IR_FRAME', 'ACCEL_FRAME', 'GYRO_FRAME'))
    if sdk is not None and not raw_verified:
        errors.append('原始 bag 未同时核验出左右 IR、加速度和角速度')
    for name in ('writer_status.json', 'runtime_status.json'):
        p = directory/name
        if not p.exists():
            errors.append('缺少 '+name)
            continue
        v = json.loads(p.read_text())
        if name == 'writer_status.json' and (v['error'] or v['dropped'] or v['enqueued'] != v['written']):
            errors.append('tracker 输入记录丢失或写盘失败')
        if name == 'runtime_status.json' and (v['cleanup_errors'] or v['native_flush_rc']):
            errors.append('采集收尾或 native 写盘失败')
    has_tracks = inputs.get('counts', {}).get('api_track_begin', 0) > 0
    if not has_tracks:
        errors.append('未采到 tracker 图像输入')
    initialized = bool(sba.get('snapshots'))
    if initialized and 'error' not in inputs:
        frame_keys = set()
        for line in (directory/'events.jsonl').read_text().splitlines():
            value = json.loads(line)
            if value['kind'] == 'api_track_begin':
                frame_keys.add((value['tracker_id'], value['timestamp_ns']))
        for snapshot in sba['snapshots']:
            if (snapshot['tracker_id'], snapshot['timestamp_ns']) not in frame_keys:
                errors.append(snapshot['file']+': SBA 快照没有对应的 tracker 输入帧')
    result = dict(schema='cuvslam.capture.check.v1', raw=raw, inputs=inputs, sba=sba,
                  raw_verified=raw_verified, initialization_observed=initialized, errors=errors,
                  complete=not errors and raw_verified and has_tracks and initialized)
    atomic_json(directory/'采集检查.json', result)
    lines = [f'原始数据：{"通过" if raw_verified else "未核验通过"}',
             f'tracker 输入：{inputs.get("counts", {})}',
             f'初始化 SBA 快照：{len(sba.get("snapshots", []))} 个',
             '三部分完整性：'+('通过' if result['complete'] else '未通过')]
    if not initialized:
        lines.append('本轮没有获得初始化快照；可能未满足关键帧/运动条件，不能用来验证 SBA 修复。')
    lines.extend(errors)
    (directory/'采集检查.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--fast', action='store_true', help='跳过图像 CRC，仍回放核验原始 bag')
    args = parser.parse_args()
    import pyorbbecsdk
    result = check(args.directory, pyorbbecsdk, not args.fast)
    raise SystemExit(0 if result['complete'] else 2)
