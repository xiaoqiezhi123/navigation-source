"""Own capture startup, process identity, cleanup, provenance and offline verification."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid

from b0_session import existing, cleanup, owned, DESK
from b0_native import build as build_probe
from build_capture_native import prepare, VENV, build_id
from capture_dataset import atomic_json

HERE = Path(__file__).resolve().parent
VERSION_MANAGER = HERE.parents[3]/'版本切换/采集版本管理.py'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description='键盘遥控路径的数据采集；不启动底盘或导航控制')
    parser.add_argument('--ref-map', default='1103-2')
    parser.add_argument('--serial', default='CPC8763000MZ')
    parser.add_argument('--output-root', type=Path, default=DESK)
    parser.add_argument('--skip-startup-localize', action='store_true', help='先连续采行进 VIO，仍可手动 localize')
    parser.add_argument('--travel-pure-vio', action='store_true', help='行进期关闭后台 SLAM；默认沿用当前配置')
    parser.add_argument('--viz', action='store_true', help='开启 Rerun；默认关闭以减小采集扰动')
    parser.add_argument('--prepare', action='store_true', help='只准备独立采集库，不打开相机')
    parser.add_argument('--check', type=Path, help='只离线核验指定目录，不打开相机')
    args = parser.parse_args(argv)
    args.output_root = args.output_root.expanduser().resolve()
    if args.check:
        args.check = args.check.expanduser().resolve()
    site = next(VENV.glob('lib/python*/site-packages'))
    if args.check:
        env = dict(os.environ)
        env['LD_LIBRARY_PATH'] = str(site)+':'+env.get('LD_LIBRARY_PATH', '')
        return subprocess.call([str(VENV/'bin/python'), str(HERE/'capture_check.py'), str(args.check)], env=env)
    if args.prepare:
        output = prepare()
        print('独立采集库已就绪：'+str(output))
        return 0
    if not VERSION_MANAGER.is_file():
        print('采集版本管理文件缺失，请从 版本切换/采集版_20261118/after 恢复成套脚本。', file=sys.stderr)
        return 2
    verified = subprocess.call([sys.executable, str(VERSION_MANAGER), 'check', '--quiet'])
    if verified:
        return verified
    # Reject invalid arguments before doing a native build or touching a device.
    if not args.serial.strip():
        parser.error('相机串号不能为空')
    map_dir = HERE/args.ref_map
    if not args.skip_startup_localize and not (map_dir/'data.mdb').is_file():
        parser.error('参考地图不存在：'+str(map_dir))
    args.output_root.mkdir(parents=True, exist_ok=True)
    DESK.mkdir(parents=True, exist_ok=True)
    with (DESK/'b0_session.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, '已有诊断/采集会话或正在收尾，请先在原终端输入 quit。\n')
        current = existing()
        if current:
            parser.exit(1, f'已有导航/相机进程，请先在原窗口 quit：{current}\n')
        if shutil.disk_usage(args.output_root).free < 8*1024**3:
            parser.exit(1, '剩余磁盘空间不足 8 GiB，请先更换采集位置。\n')
        output = prepare()
        token = uuid.uuid4().hex
        directory = args.output_root/f'cuvslam_capture_{time.strftime("%Y%m%d_%H%M%S")}_{token[:6]}'
        directory.mkdir()
        (directory/'diagnostics').mkdir()
        (directory/'sba').mkdir()
        env = dict(os.environ, B0_RUN_TOKEN=token, B0_MODE='baseline', B0_RUN_DIR=str(directory/'diagnostics'),
                   CUVSLAM_CAPTURE_DIR=str(directory), CUVSLAM_CAPTURE_LIB=str(output/'libcuvslam.so'),
                   CUVSLAM_CAMERA_SERIAL=args.serial, SLAM_SCHED_FILE='')
        probe = build_probe(directory/'diagnostics')
        env['LD_PRELOAD'] = str(probe)  # Do not inherit stale diagnostic interposers.
        env['B0_NATIVE_REQUIRED'] = '1'
        env['LD_LIBRARY_PATH'] = ':'.join((str(output/'python/cuvslam'), str(site), env.get('LD_LIBRARY_PATH', '')))
        env['PYTHONPATH'] = ':'.join((str(output/'python'), str(HERE), env.get('PYTHONPATH', '')))
        env['PATH'] = str(VENV/'bin')+':'+env.get('PATH', '')
        command = [str(VENV/'bin/python'), '-u', str(HERE/'run_vio_capture.py'), '--ref-map', args.ref_map, '--no-udp']
        for enabled, flag in ((not args.viz, '--no-viz'), (args.skip_startup_localize, '--skip-startup-localize'),
                              (args.travel_pure_vio, '--travel-pure-vio')):
            if enabled:
                command.append(flag)
        sources = directory/'sources'
        sources.mkdir()
        for name in ('run_vio_tasknav_finally_diag.py', 'run_vio_finally.py', 'camera_utils.py', 'anchor_layer.py',
                     'capture_runtime.py', 'capture_dataset.py', 'capture_native_snapshot.hpp', 'b0_native.py'):
            shutil.copy2(HERE/name, sources/name)
        if (map_dir/'data.mdb').is_file():
            (directory/'reference_map').mkdir()
            shutil.copy2(map_dir/'data.mdb', directory/'reference_map/data.mdb')
        metadata = dict(schema='cuvslam.capture.run.v1', token=token, started_ns=time.time_ns(),
            command=command, camera_serial=args.serial, ref_map=args.ref_map,
            controller_started=False, sru_started=False, gdb=False,
            travel=dict(width=640, height=400, fps=30), localize=dict(width=848, height=480, fps=15),
            original_native_build_id=json.loads((output/'build.json').read_text())['baseline_build_id'],
            capture_native_build_id=build_id(output/'libcuvslam.so'), capture_build=str(output),
            environment={key: env.get(key) for key in ('CUDA_VISIBLE_DEVICES', 'CUDA_LAUNCH_BLOCKING',
                         'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
            map_sha256=sha256(map_dir/'data.mdb') if (map_dir/'data.mdb').is_file() else None,
            files={name: sha256(HERE/name) for name in ('run_vio_tasknav_finally_diag.py', 'run_vio_finally.py',
                'camera_utils.py', 'anchor_layer.py', 'capture_runtime.py', 'capture_native_snapshot.hpp')})
        if (directory/'reference_map/data.mdb').is_file():
            if sha256(directory/'reference_map/data.mdb') != metadata['map_sha256']:
                raise RuntimeError('复制参考地图时内容发生变化，停止本轮')
        atomic_json(directory/'run.json', metadata)
        shutil.copy2(output/'build.json', directory/'sources/native_build.json')
        child = None
        interrupted = threading.Event()
        old_handlers = {}
        def stop(sig, frame):
            interrupted.set()
            if child and child.poll() is None:
                # SIGINT uses the existing diagnostic finally block, including SDK pipeline stop.
                child.send_signal(signal.SIGINT)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            old_handlers[sig] = signal.signal(sig, stop)
        print(f'采集目录：{directory}\n底盘请在另一个终端键盘遥控。\n'
              '定位时保持静止；终端输入 localize / pause / resume / quit。\n'
              '退出后会关闭设备并离线核验三部分，请等“本轮清理完成”。', flush=True)
        rc = 1
        try:
            child = subprocess.Popen(command, cwd=HERE, env=env, start_new_session=True,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            def copy_output():
                with (directory/'console.log').open('w') as f:
                    for line in child.stdout:
                        f.write(line)
                        f.flush()
                        try:
                            sys.stdout.write(line)
                            sys.stdout.flush()
                        except (BrokenPipeError, OSError):
                            pass
            output_thread = threading.Thread(target=copy_output, daemon=True)
            output_thread.start()
            deadline = None
            last_disk_check = time.monotonic()
            last_snapshot_count = 0
            while child.poll() is None:
                if time.monotonic()-last_disk_check > 2:
                    last_disk_check = time.monotonic()
                    count = len(list((directory/'sba').glob('init_*.json')))
                    if count > last_snapshot_count:
                        last_snapshot_count = count
                        print(f'[采集] 初始化 SBA 快照已写入：{count} 个（第三部分已有数据）。', flush=True)
                    if metadata.get('stop_reason') != 'low_disk_space' and shutil.disk_usage(directory).free < 1024**3:
                        print('[采集] 剩余空间不足 1 GiB，正在正常结束录制。', flush=True)
                        metadata['stop_reason'] = 'low_disk_space'
                        stop(signal.SIGINT, None)
                if interrupted.is_set():
                    if deadline is None:
                        deadline = time.monotonic()+30
                    elif time.monotonic() > deadline:
                        break
                time.sleep(.1)
            rc = child.poll() if child.poll() is not None else 124
            if child.poll() is None:
                child.terminate()
            try:
                child.wait(timeout=8)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            output_thread.join(timeout=5)
        finally:
            survivors = cleanup(token, grace=2)
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)
            metadata.update(ended_ns=time.time_ns(), exit_code=rc, cleanup_survivors=survivors)
            atomic_json(directory/'run.json', metadata)
            print('设备与本轮子进程已清理，开始离线核验（不会再次打开物理相机）…', flush=True)
        # The checker gets SDK libraries but no recording preload or run ownership token.
        check_env = dict(os.environ)
        check_env['LD_LIBRARY_PATH'] = str(site)+':'+check_env.get('LD_LIBRARY_PATH', '')
        checked = subprocess.call([str(VENV/'bin/python'), str(HERE/'capture_check.py'), str(directory)], env=check_env)
        print(f'本轮清理完成。数据与检查报告：{directory}', flush=True)
        return rc if rc else checked


if __name__ == '__main__':
    raise SystemExit(main())
