"""Own one diagnostic run, including terminal-launched children; never kill unrelated runs."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import threading
import uuid
from b0_native import build
from b0_evidence import Evidence

HERE = Path(__file__).resolve().parent
NAV = Path('/home/amov/navside_real/NavSide_log/Navside-9.1')
DESK = Path('/home/amov/Desktop/测试日志')


def owned(token):
    result = []
    needle = ('B0_RUN_TOKEN=' + token).encode()
    for p in Path('/proc').glob('[0-9]*'):
        try:
            if int(p.name) != os.getpid() and needle in (p/'environ').read_bytes().split(b'\0'):
                exe = Path(os.fsdecode((p/'cmdline').read_bytes().split(b'\0')[0])).name
                if not (exe.startswith('python') or exe in ('bash', 'sh', 'gdb', 'tegrastats', 'rerun', 'main', 'tail')):
                    continue
                # Save identity against PID reuse during cleanup.
                ticks = (p/'stat').read_text().rsplit(')', 1)[1].split()[19]
                result.append((int(p.name), ticks))
        except (OSError, ValueError, IndexError):
            pass
    return result


def send(pid, ticks, sig):
    try:
        if Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19] == ticks:
            os.kill(pid, sig)
    except (OSError, IndexError):
        pass


def cleanup(token, grace=4):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid, ticks in owned(token):
            send(pid, ticks, sig)
        deadline = time.monotonic() + grace
        while owned(token) and time.monotonic() < deadline:
            time.sleep(.1)
    return owned(token)


def existing():
    found = []
    for p in Path('/proc').glob('[0-9]*'):
        try:
            args = (p/'cmdline').read_bytes().split(b'\0')
            if not args or not Path(os.fsdecode(args[0])).name.startswith('python'):
                continue
            names = [os.fsdecode(x) for x in args[1:3]]
            if any(Path(x).name in ('task_nav_scheduler.py', 'run_nav.py',
                                  'run_vio_tasknav_finally.py', 'run_vio_tasknav_finally_diag.py',
                                  'run_vio_capture.py', 'capture_sru_worker.py') for x in names):
                found.append((p.name, names))
        except OSError:
            pass
    return found


def prepare_unwind(directory):
    source = Path('/home/amov/cuvslam_migrate/venv/lib/python3.10/site-packages/cuvslam/libcuvslam.so')
    target = directory/'libcuvslam.so'
    subprocess.run(['objcopy', '--strip-debug', str(source), str(target)], check=True)
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['baseline', 'stack'], nargs='?', default='baseline')
    args = parser.parse_args()
    DESK.mkdir(parents=True, exist_ok=True)
    # Hold this across startup AND cleanup. No duplicate launch race.
    with open(DESK/'b0_session.lock', 'a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, '已有诊断测试运行或正在收尾，请等原窗口显示清理完成。\n')
        if existing():
            parser.exit(1, f'已有导航/相机进程，请在原调度器输入 quit 后重试：{existing()}\n')
        token = uuid.uuid4().hex
        directory = DESK/f'b0_{args.mode}_{time.strftime("%Y%m%d_%H%M%S")}_{token[:6]}'
        directory.mkdir()
        env = dict(os.environ, B0_RUN_DIR=str(directory), B0_RUN_TOKEN=token, B0_MODE=args.mode)
        env['B0_NATIVE_LIB'] = str(build(directory))
        env['B0_NATIVE_REQUIRED'] = '1'
        if args.mode == 'stack':
            for tool in ('gdb', 'objcopy'):
                if not shutil.which(tool):
                    parser.error(f'缺少 {tool}')
            env['B0_UNWIND_ELF'] = str(prepare_unwind(directory))
        else:
            env.pop('B0_UNWIND_ELF', None)
        build_id = subprocess.run(['readelf', '-n', '/home/amov/cuvslam_migrate/venv/lib/python3.10/site-packages/cuvslam/libcuvslam.so'], capture_output=True, text=True, check=True).stdout
        (directory/'native_build_id.txt').write_text(build_id)
        (directory/'run.json').write_text(json.dumps(dict(mode=args.mode, token=token,
                                                        started_ns=time.time_ns()), indent=2))
        print(f'[B0] mode={args.mode} 日志={directory}\n退出请在本窗口输入 quit，或按 Ctrl+C；等待“本轮清理完成”。', flush=True)
        child = None
        interrupted = False
        def stop(_sig, _frame):
            nonlocal interrupted
            interrupted = True
            if child and child.poll() is None:
                child.send_signal(signal.SIGINT)
        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGHUP, stop)
        rc = 1
        evidence = Evidence(directory,args.mode,printer=lambda message: print(message,flush=True))
        last_evidence_poll = 0.0
        try:
            child = subprocess.Popen([str(NAV/'run_task_nav.sh'), '--config',
                                      'config/task_nav_finally3_diag.yaml'], cwd=NAV, env=env,
                                     start_new_session=True, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1)
            def copy_output():
                with (directory/"b0_nav.log").open("w") as log:
                    for line in child.stdout:
                        log.write(line)
                        log.flush()
                        try:
                            sys.stdout.write(line)
                            sys.stdout.flush()
                        except (BrokenPipeError, OSError):
                            pass
            output = threading.Thread(target=copy_output, daemon=True)
            output.start()
            stopping = None
            while child.poll() is None:
                if time.monotonic()-last_evidence_poll >= 1:
                    evidence.poll()
                    last_evidence_poll = time.monotonic()
                if interrupted and stopping is None:
                    stopping = time.monotonic()
                if stopping is not None and time.monotonic()-stopping > 20:
                    break
                time.sleep(.1)
            rc = child.poll() if child.poll() is not None else 130
        finally:
            remaining = cleanup(token)
            if child:
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    rc = 1
            if child and child.stdout:
                output.join(2)
            try:
                from b0_explain import report
                report(directory)
                print(f'[B0] tracker原因报告：{directory / "tracker原因报告.txt"}', flush=True)
            except Exception as exc:
                print(f'[B0] 原因报告生成失败，原始日志已保留：{exc}', flush=True)
            try:
                evidence.finish()
            except Exception as exc:
                print(f'[证据] 汇总失败，原始日志保留：{exc}',flush=True)
            (directory/'exit.json').write_text(json.dumps(dict(returncode=rc, remaining=remaining,
                                                              finished_ns=time.time_ns())))
            if remaining:
                print(f'[B0] 清理未完成，剩余进程={remaining}', flush=True)
                rc = 1
            else:
                print('[B0] 本轮清理完成，可开始下一轮。', flush=True)
        return rc


if __name__ == '__main__':
    sys.exit(main())
