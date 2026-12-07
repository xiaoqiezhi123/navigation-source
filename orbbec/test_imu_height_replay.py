"""File-only native validation. Never imports a camera SDK or starts robot control."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
VENV = Path('/home/amov/cuvslam_migrate/venv')
EXPERIMENT = Path('/home/amov/cuVSLAM-finally3-1028/离线断流实验_1119')


def worker(args):
    import numpy as np
    import cuvslam as v
    sys.path.insert(0, str(EXPERIMENT))
    from pipeline_replay import load_images
    from imu_height_diag import Native, Session
    dataset = args.dataset
    metadata = json.loads((dataset/f'tracker_{args.tracker:04d}.json').read_text())
    settings = json.loads((dataset/'settings.json').read_text())
    def pose(data):
        return v.Pose(rotation=data['rotation_xyzw'], translation=data['translation_m'])
    rig = v.Rig()
    cameras = []
    for data in metadata['rig']['cameras']:
        c = v.Camera()
        c.focal, c.principal, c.size = data['focal'], data['principal'], data['size']
        c.distortion = v.Distortion(v.Distortion.Model.Pinhole)
        c.rig_from_camera = pose(data['rig_from_camera'])
        for key in ['border_top', 'border_bottom', 'border_left', 'border_right']:
            setattr(c, key, data[key])
        cameras.append(c)
    rig.cameras = cameras
    rig.imus = [v.ImuCalibration(rig_from_imu=pose(data['rig_from_imu']),
        **{key:value for key, value in data.items() if key != 'rig_from_imu'}) for data in metadata['rig']['imus']]
    config = dict(settings['odometry'])
    config['odometry_mode'] = v.Tracker.OdometryMode.Inertial
    if not args.production_settings:
        config['async_sba'] = False
    slam = v.Tracker.SlamConfig(sync_mode=settings['slam_sync_mode'], planar_constraints=settings['planar_constraints'],
        use_gpu=True, throttling_time_ms=settings['loop_closure_throttling_ms']) if args.production_settings else None
    tracker = v.Tracker(rig, v.Tracker.OdometryConfig(**config), slam)
    session = Session(args.output, Native(args.library)) if args.diagnostic else None
    if session:
        tracker = session.wrap(tracker, 'travel', rig)
    internals = v.Tracker.Internals()
    internals.num_desired_tracks = settings['num_desired_tracks']
    poses, durations = [], []
    digest = hashlib.sha256()
    count, imu_count = 0, 0
    try:
        with (dataset/'tracker_inputs/calls.jsonl').open() as stream:
            for line in stream:
                row = json.loads(line)
                if row.get('tracker_id') != args.tracker:
                    continue
                if row['kind'] == 'api_imu':
                    m = v.ImuMeasurement()
                    m.timestamp_ns = row['timestamp_ns']
                    m.linear_accelerations = row['acceleration']
                    m.angular_velocities = row['gyro']
                    digest.update(json.dumps([row['timestamp_ns'], row['acceleration'], row['gyro']]).encode())
                    tracker.register_imu_measurement(row['sensor_index'], m)
                    imu_count += 1
                elif row['kind'] == 'api_track_begin':
                    images = load_images(dataset, row['images'])
                    digest.update(json.dumps([row['timestamp_ns'], [item['crc32'] for item in row['images']]]).encode())
                    started = time.monotonic_ns()
                    estimate, _ = tracker.track(row['timestamp_ns'], images, internals=internals)
                    durations.append((time.monotonic_ns()-started)/1e6)
                    p = estimate.world_from_rig.pose if estimate.world_from_rig else None
                    poses.append(dict(timestamp_ns=row['timestamp_ns'],
                        position=[float(x) for x in p.translation] if p else None,
                        rotation=[float(x) for x in p.rotation] if p else None))
                    if session and p is not None:
                        session.published(row['timestamp_ns'], p, 0)
                    count += 1
                    if count >= args.frames:
                        break
    finally:
        tracker = None
        gc.collect()
        if session:
            session.close()
    args.output.mkdir(parents=True, exist_ok=True)
    result = dict(physical_device=False, robot_control=False, validation_only=True,
        coordinate_reference='odometry world; no localization; this is not a production-route accuracy experiment',
        diagnostic=args.diagnostic, production_settings=args.production_settings,
        frames=count, imu_samples=imu_count, input_sha256=digest.hexdigest(), poses=poses,
        track_wall_ms=dict(median=float(np.median(durations)), p95=float(np.percentile(durations, 95)), maximum=max(durations)))
    (args.output/'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print('完成文件输入验证：'+str(args.output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('/home/amov/Desktop/测试日志/cuvslam_capture_20261119_030604_06d73b'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=360)
    parser.add_argument('--tracker', type=int, default=3)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--diagnostic', action='store_true')
    parser.add_argument('--production-settings', action='store_true')
    parser.add_argument('--library', type=Path)
    args = parser.parse_args()
    if args.frames < 2 or args.frames > 2000:
        parser.error('验证帧数范围2到2000')
    if args.worker:
        worker(args)
        return
    from build_imu_height_native import prepare
    build = prepare()
    args.output.mkdir(parents=True, exist_ok=False)
    site = next(VENV.glob('lib/python*/site-packages'))
    runs = []
    for name, diagnostic, production in [('clean_sync', False, False), ('diagnostic_sync', True, False),
                                         ('diagnostic_production', True, True)]:
        root = build/'python' if diagnostic else site
        library = build/'libcuvslam.so' if diagnostic else site/'cuvslam/libcuvslam.so'
        env = dict(os.environ, PYTHONPATH=str(root)+':'+str(HERE),
                   LD_LIBRARY_PATH=str(root/'cuvslam')+':'+str(site)+':'+os.environ.get('LD_LIBRARY_PATH', ''),
                   OPENBLAS_NUM_THREADS='1')
        env.pop('LD_PRELOAD', None)
        command = [str(VENV/'bin/python'), '-u', str(Path(__file__).resolve()), '--worker',
                   '--dataset', str(args.dataset), '--output', str(args.output/name),
                   '--frames', str(args.frames), '--tracker', str(args.tracker), '--library', str(library)]
        if diagnostic:
            command.append('--diagnostic')
        if production:
            command.append('--production-settings')
        print('[离线验证] '+name+'（仅文件图像和IMU）', flush=True)
        with (args.output/(name+'.log')).open('x') as stream:
            child = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
            try:
                rc = child.wait(timeout=180)
            finally:
                if child.poll() is None:
                    child.send_signal(signal.SIGINT)
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
        if rc:
            raise RuntimeError(f'文件验证失败：{name}, rc={rc}，见日志')
        runs.append(json.loads((args.output/name/'verification.json').read_text()))
    import numpy as np
    a, b = runs[:2]
    if a['input_sha256'] != b['input_sha256'] or a['frames'] != b['frames']:
        raise RuntimeError('同步对照输入不一致')
    differences = []
    for first, second in zip(a['poses'], b['poses']):
        if (first['position'] is None) != (second['position'] is None):
            raise RuntimeError('诊断开关改变位姿可用性')
        if first['position'] is not None:
            differences.append(float(np.linalg.norm(np.array(first['position'])-second['position'])))
    result = dict(inputs_identical=True, synchronous_position_max_difference_m=max(differences),
        runs=[{key:value for key, value in run.items() if key != 'poses'} for run in runs],
        note='同步后台对照用于检查钩子数学等价性；production运行保留原async与SLAM配置，只验证诊断链路。')
    (args.output/'comparison.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    if max(differences) > 1e-4:
        raise RuntimeError('同步对照位姿差超过0.1mm，需排查：'+str(max(differences)))
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
