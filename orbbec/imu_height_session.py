"""Prepare / launch optional height diagnostics, or regenerate an offline report."""
import json
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == '--report':
        if len(args) != 2:
            raise SystemExit('用法：imu_height_session.py --report 日志目录')
        os.environ['PYTHONNOUSERSITE'] = '1'
        os.environ['OPENBLAS_NUM_THREADS'] = '1'
        os.execv('/usr/bin/python3', ['/usr/bin/python3', '-s', str(HERE/'imu_height_report.py'), args[1]])
    if args and args[0] == '--child':
        import run_vio_tasknav_finally as app
        from imu_height_diag import Session, Native
        directory = Path(os.environ['CUVSLAM_IMU_HEIGHT_PROCESS_DIR'])
        native = Native(Path(os.environ['CUVSLAM_IMU_HEIGHT_BUILD'])/'libcuvslam.so')
        session = Session(directory, native)
        app.IMU_HEIGHT_DIAG = session
        prefix = ('[XYZ诊断] 已启用：视觉位移 / IMU预测 / 历史先验上帧位置修正 / 惯性PnP最终位移；'
                  if os.environ.get('CUVSLAM_XYZ_MOTION') == '1' else
                  '[IMU高度] 已启用：原始IMU / 实际预积分 / 初始化 / 惯性补偿 / 位姿与偏置；')
        print(prefix+str(directory), flush=True)
        if os.environ.get('CUVSLAM_VISUAL_GUARD')=='1':
            print('[导航保护] 已启用原生视觉跳变拒绝、可信IMU传播、静态/历史参数恢复；角度反馈50Hz。',flush=True)
        sys.argv = [str(HERE/'run_vio_tasknav_finally.py'), *args[1:]]
        try:
            app.main()
        finally:
            session.close()
        return 0
    from build_imu_height_native import prepare, sha
    build = prepare()
    if args == ['--prepare']:
        print('IMU_HEIGHT_BUILD='+str(build), flush=True)
        return 0
    if '--xyz-motion-diag' in args:
        args.remove('--xyz-motion-diag')
        os.environ['CUVSLAM_XYZ_MOTION'] = '1'
        if '--imu-height-diag' not in args:
            args.append('--imu-height-diag')
    if '--imu-height-diag' not in args:
        raise SystemExit('需要 --imu-height-diag 或 --xyz-motion-diag；只准备库使用 --prepare')
    args.remove('--imu-height-diag')
    root = Path(os.environ.get('CUVSLAM_IMU_HEIGHT_DIR', str(Path.home()/'Desktop/测试日志/imu_height')))
    root.mkdir(parents=True, exist_ok=True)
    directory = root/('slam_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    directory.mkdir()
    manifest = dict(schema=1, build=str(build), native=json.loads((build/'build.json').read_text()),
        started_ns=time.time_ns(), pid=os.getpid(), command=args,
        xyz_visual_enabled=os.environ.get('CUVSLAM_XYZ_MOTION') == '1',
        source_sha256={name:sha(HERE/name) for name in ['run_vio_tasknav_finally.py', 'run_vio_finally.py',
            'imu_height_diag.py', 'imu_height_native.hpp', 'imu_height_session.py', 'imu_height_report.py',
            'nav_guard_runtime.py','nav_imu_guard.hpp','nav_guard_build.py','vio_handoff.py']})
    (directory/'run.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    env = dict(os.environ, CUVSLAM_IMU_HEIGHT_PROCESS_DIR=str(directory), CUVSLAM_IMU_HEIGHT_BUILD=str(build))
    env['PYTHONPATH'] = str(build/'python')+':'+str(HERE)+':'+env.get('PYTHONPATH', '')
    env['LD_LIBRARY_PATH'] = str(build/'python/cuvslam')+':'+env.get('LD_LIBRARY_PATH', '')
    os.execve(sys.executable, [sys.executable, '-u', str(Path(__file__).resolve()), '--child', *args], env)


if __name__ == '__main__':
    raise SystemExit(main())
