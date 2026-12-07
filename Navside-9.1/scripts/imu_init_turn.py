"""Run the fixed yaw sequence with cuVSLAM XYZ recording and no SRU process.

This is an interactive hardware experiment. --yaw-rate is deliberately required.
Only this script owns velocity commands; quit/Ctrl-C stops and closes its child.
"""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import threading
import time
import uuid

import yaml

ROOT = Path(__file__).resolve().parents[1]
SEQUENCE = (("left", 1, 2), ("stop", 0, 2), ("right", -1, 3),
            ("stop", 0, 2), ("left", 1, 2))
HZ = 50


class StopRun(Exception):
    pass


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def emit(stream, kind, **fields):
    stream.write(json.dumps(dict(kind=kind, monotonic_ns=time.monotonic_ns(),
                                 wall_time_ns=time.time_ns(), **fields),
                            ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


class Watcher(threading.Thread):
    """Tail only the new child's log; never use another session's cached status."""
    def __init__(self, directory, pid):
        super().__init__(daemon=True, name="imu-turn-state")
        self.directory, self.pid = directory, pid
        self.done = threading.Event()
        self.lock = threading.Lock()
        self.tracker = None
        self.anchor = None
        self.frame = None
        self.pose = None
        self.error = None
        self.path = None

    def snapshot(self):
        with self.lock:
            result=dict(tracker=self.tracker, anchor=self.anchor, frame=self.frame,
                        pose=self.pose, error=self.error)
            path=self.path
        try:
            result['fast']=read_json(path.parent/'feedback.json') if path else {}
        except (OSError,ValueError):
            result['fast']={}
        return result

    def apply(self, row):
        kind = row["kind"]
        if kind not in ("tracker_create", "anchor", "frame", "publish", "diagnostic_error", "track_exception"):
            return
        with self.lock:
            if kind == "tracker_create" and row["role"] == "travel":
                self.tracker = row["tracker_id"]
                self.frame = self.pose = None
            elif kind == "anchor":
                self.anchor = row
            elif kind == "frame" and row["tracker_id"] == self.tracker and row["role"] == "travel":
                # Retain only the fields needed for state decisions, not IMU arrays.
                self.frame = {k: row[k] for k in (
                    "monotonic_ns", "timestamp_ns", "tracker_id", "state_before",
                    "state_after", "pnp", "integrated", "success")}
                self.frame.update({k:v for k,v in row.items() if k.startswith('guard_')})
            elif kind == "publish" and row.get("anchored") and row["tracker_id"] == self.tracker:
                self.pose = row
            elif kind in ("diagnostic_error", "track_exception"):
                self.error = row.get("error", kind)

    def run(self):
        try:
            path = None
            while not self.done.is_set() and path is None:
                for manifest in self.directory.glob("slam_*/run.json"):
                    try:
                        if read_json(manifest).get("pid") == self.pid:
                            candidate = manifest.parent / "events.jsonl"
                            if candidate.is_file():
                                path = candidate
                                break
                    except (OSError, ValueError):
                        continue  # The manifest may still be being written.
                if path is None:
                    self.done.wait(.05)
            if path is None:
                return
            self.path=path
            pending = ""
            with path.open(encoding="utf-8") as stream:
                while not self.done.is_set():
                    chunk = stream.read(65536)
                    if not chunk:
                        self.done.wait(.02)
                        continue
                    pending += chunk
                    while "\n" in pending:
                        line, pending = pending.split("\n", 1)
                        if line:
                            self.apply(json.loads(line))
                    if len(pending) > 4 * 1024 * 1024:
                        raise RuntimeError("诊断日志单行异常，停止实验")
        except Exception as exc:
            with self.lock:
                self.error = str(exc)


def inertial_pnp(frame):
    return bool(frame and frame["success"] == 1 and frame["state_before"] == 2
                and frame["pnp"] == 1 and frame["integrated"] == 0)


def check_other_processes():
    names = {"task_nav_scheduler.py", "run_nav.py", "run_vio_tasknav_finally.py",
             "run_vio_tasknav_finally_diag.py", "run_vio_finally.py", "imu_init_turn.py"}
    conflicts = []
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        if int(path.parent.name) == os.getpid():
            continue
        try:
            args = path.read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue
        scripts = {Path(a).name for a in args[1:] if a.endswith(".py")}
        hit = scripts & names
        if "imu_height_session.py" in scripts and "--report" not in args and "--prepare" not in args:
            hit.add("imu_height_session.py")
        if hit:
            conflicts.append(f'{path.parent.name}:{",".join(sorted(hit))}')
    if conflicts:
        raise RuntimeError("已有导航/相机/转向进程，请先正常 quit 并等待清理：" + "; ".join(conflicts))


def shutdown_child(proc, comm, events):
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.stdin.write("quit\n")
        proc.stdin.flush()
    except (OSError, ValueError):
        pass
    # Own process group only. Escalate only if graceful camera cleanup stalls.
    for duration, next_signal in ((30, signal.SIGINT), (10, signal.SIGTERM), (5, signal.SIGKILL)):
        deadline = time.monotonic() + duration
        while proc.poll() is None and time.monotonic() < deadline:
            try:
                comm.send_zero()
            except OSError:
                pass
            time.sleep(.05)
        if proc.poll() is not None:
            return
        emit(events, "shutdown_signal", signal=int(next_signal))
        print(f"cuVSLAM尚未退出，向本次子进程组发送 {next_signal.name}", flush=True)
        try:
            os.killpg(proc.pid, next_signal)
        except ProcessLookupError:
            return
    proc.wait(timeout=5)


class Controller:
    def __init__(self, args, proc, comm, watcher, commands, events, stop):
        self.args, self.proc, self.comm, self.watcher = args, proc, comm, watcher
        self.commands, self.events, self.stop = commands, events, stop
        self.tracker = None
        self.anchor_generation = None
        self.round = 0
        self.stage = "waiting_anchor"
        self.last_status = 0.0

    def tick(self, target=0.0, require_pose=True):
        if self.stop.is_set():
            raise StopRun("用户中断")
        if select.select([sys.stdin], [], [], 0)[0]:
            line = sys.stdin.readline()
            if not line or line.strip().lower() in ("q", "quit", "exit"):
                raise StopRun("用户退出")
        if self.proc.poll() is not None:
            raise RuntimeError(f"cuVSLAM已退出，返回码 {self.proc.returncode}")
        s = self.watcher.snapshot()
        if s["error"]:
            raise RuntimeError("诊断状态读取失败：" + s["error"])
        f, anchor, pose = s["frame"], s["anchor"], s["pose"]
        now_ns = time.monotonic_ns()
        if require_pose:
            if s["tracker"] != self.tracker or not anchor or anchor["generation"] != self.anchor_generation:
                raise RuntimeError("行进tracker或锚点发生变化，停止转向")
            if not f or (now_ns - f["monotonic_ns"]) / 1e9 > self.args.state_timeout:
                raise RuntimeError("cuVSLAM帧状态超时，停止转向")
            if not f["success"] or not pose or (now_ns - pose["monotonic_ns"]) / 1e9 > self.args.state_timeout:
                raise RuntimeError("cuVSLAM有效位姿中断，停止转向")
        if target:
            self.comm.send_command(0.0, 0.0, target)
        else:
            self.comm.send_zero()
        self.commands.writerow((now_ns, self.round, self.stage, target,
                                float(self.comm._last_cmd[2])))
        now = time.monotonic()
        if now - self.last_status >= 1:
            state = "等待重定位/行进帧"
            if f:
                state = ("惯性PnP" if inertial_pnp(f) else "纯IMU" if f["integrated"] == 1
                         else "纯视觉PnP" if f["pnp"] == 1 and f["state_before"] != 2
                         else "暂无成功PnP")
            xyz = "" if not pose else " xyz=(" + ",".join(f"{v:.3f}" for v in pose["position"]) + ")"
            print(f"[转向实验] 第{self.round}轮 {self.stage} | {state}{xyz}", flush=True)
            self.last_status = now
        return s

    def wait_ready(self):
        deadline = time.monotonic() + self.args.ready_timeout
        while time.monotonic() < deadline:
            s = self.tick(require_pose=False)
            f, a, p = s["frame"], s["anchor"], s["pose"]
            if (f and a and p and f["pnp"] == 1 and f["success"] == 1
                    and f["monotonic_ns"] > a["monotonic_ns"]
                    and (time.monotonic_ns()-f["monotonic_ns"])/1e9 <= self.args.state_timeout
                    and (time.monotonic_ns()-p["monotonic_ns"])/1e9 <= self.args.state_timeout):
                self.tracker, self.anchor_generation = s["tracker"], a["generation"]
                emit(self.events, "ready", tracker_id=self.tracker, anchor_generation=self.anchor_generation)
                return s
            self.stop.wait(1/HZ)
        raise RuntimeError("重定位/有效行进帧等待超时，本次不执行转向")

    def run_motion(self):
        state = self.wait_ready()
        if inertial_pnp(state["frame"]):
            emit(self.events, "inertial_pnp", round=0, frame=state["frame"])
            return True
        for self.round in range(1, self.args.max_rounds + 1):
            for name, direction, seconds in SEQUENCE:
                self.stage = name
                target = direction * self.args.yaw_rate
                emit(self.events, "stage_start", round=self.round, stage=name,
                     duration_s=seconds, target_wz_rad_s=target)
                action = {"left": "左转", "right": "右转", "stop": "停车"}[name]
                print(f"第{self.round}轮：{action}{seconds}秒，目标wz={target:+.3f} rad/s", flush=True)
                deadline = time.monotonic() + seconds
                while time.monotonic() < deadline:
                    started = time.monotonic()
                    self.tick(target)
                    self.stop.wait(min(max(0, 1/HZ-(time.monotonic()-started)),
                                       max(0, deadline-time.monotonic())))
                self.comm.send_zero()
            # Check a newly emitted frame after the final stop, not historical success.
            self.stage = "checking"
            stopped_ns = time.monotonic_ns()
            deadline = time.monotonic() + self.args.state_timeout
            while time.monotonic() < deadline:
                state = self.tick()
                if state["frame"]["monotonic_ns"] >= stopped_ns:
                    break
                self.stop.wait(1/HZ)
            else:
                raise RuntimeError("停车后未收到新的跟踪帧")
            ok = inertial_pnp(state["frame"])
            emit(self.events, "round_result", round=self.round, inertial_pnp=ok,
                 frame=state["frame"])
            if ok:
                return True
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--yaw-rate", required=True, type=float, help="左右固定目标角速度大小，rad/s")
    parser.add_argument("--max-rounds", type=int, default=5, help="达到上限仍未成功时停车，继续保留定位记录")
    parser.add_argument("--config", type=Path, default=ROOT/"config/task_nav_finally3.yaml")
    parser.add_argument("--state-timeout", type=float, default=2.0, help="帧/位姿状态超时后停车退出，秒")
    parser.add_argument("--ready-timeout", type=float, default=180.0, help="等待重定位及有效行进帧的上限，秒")
    parser.add_argument("--no-viz", action="store_true", help="关闭Rerun窗口")
    args = parser.parse_args()
    if (not math.isfinite(args.yaw_rate) or args.yaw_rate <= 0 or args.max_rounds < 1
            or not all(math.isfinite(x) and x > 0 for x in (args.state_timeout, args.ready_timeout))):
        parser.error("角速度、超时和轮数必须为有效正数")
    cfg = yaml.safe_load(args.config.read_text())
    nav_env = cfg.get("env", {}).get("navside", {})
    nav_command = cfg["navside_cmd"]
    nav_cfg = Path(nav_command[nav_command.index("--config")+1])
    if not nav_cfg.is_absolute():
        nav_cfg = Path(cfg["navside_repo"])/nav_cfg
    settings = yaml.safe_load(nav_cfg.read_text())
    limit = float(nav_env.get("NAVSIDE_WZ_MAX", settings["control"]["wz_max"]))
    if not math.isfinite(limit) or limit <= 0 or args.yaw_rate > limit:
        parser.error(f"角速度不得超过当前配置上限 {limit} rad/s")
    deploy = (Path(nav_command[nav_command.index("--deploy-config")+1])
              if "--deploy-config" in nav_command else nav_cfg.parent/"nav_deploy.yaml")
    if not deploy.is_absolute():
        deploy = Path(cfg["navside_repo"])/deploy
    if not deploy.is_file():
        parser.error(f"底盘通信配置不存在：{deploy}")
    log_base = ROOT/"logs/task_nav/imu_height"
    log_base.mkdir(parents=True, exist_ok=True)
    with (log_base/".imu_init_turn.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("已有转向实验运行，请先 quit 并等待清理")
        check_other_processes()
        os.environ.update({k: str(v) for k, v in nav_env.items()})
        # navside.__init__ imports the policy adapter. Load only the existing
        # communication module, whose fallback imports do not load the SRU.
        sys.path.insert(0, str(ROOT/"navside"))
        from bridge import RobotComm
        directory = log_base/("run_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
                              + "_" + uuid.uuid4().hex[:8])
        directory.mkdir()
        env = dict(os.environ, **{k: str(v) for k, v in cfg.get("env", {}).get("cuvslam", {}).items()})
        env.update(CUVSLAM_IMU_HEIGHT_DIR=str(directory), SLAM_SCHED_FILE=str(directory/"scheduler.log"))
        command = ["bash", *cfg["cuvslam_cmd"], "--ref-map", str(cfg["ref_map"]), "--xyz-motion-diag"]
        if args.no_viz:
            command.append("--no-viz")
        (directory/"navigation.json").write_text(json.dumps(dict(schema=1, ref_map=cfg["ref_map"],
            task_points=[], sru_enabled=False, experiment="imu_init_turn", command=command,
            slam_sched_file=env["SLAM_SCHED_FILE"], height_convention="height=-cuVSLAM_map_Y"), ensure_ascii=False, indent=2))
        (directory/"turn_run.json").write_text(json.dumps(dict(yaw_rate_rad_s=args.yaw_rate,
            max_rounds=args.max_rounds, command_hz=HZ, sequence=SEQUENCE, deploy_config=str(deploy),
            note="目标角速度沿用现有斜坡；时长包含加速段；sent_wz为发包值，不是实测角速度"), ensure_ascii=False, indent=2))
        stop = threading.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda _s, _f: stop.set())
        proc = watcher = comm = control = None
        result = dict(inertial_pnp_reached=False, motion_completed=False, reason="未开始")
        code = 0
        print(f"日志目录：{directory}\nSRU不启动。先静止重定位，之后自动执行转向。"
              f"\n目标角速度：{args.yaw_rate} rad/s；最多{args.max_rounds}轮。quit / Ctrl-C退出。", flush=True)
        with (directory/"turn_events.jsonl").open("w", encoding="utf-8") as events, \
             (directory/"turn_commands.csv").open("w", encoding="utf-8", newline="") as commands_file, \
             (directory/"cuvslam.log").open("w", encoding="utf-8") as output:
            commands = csv.writer(commands_file)
            commands.writerow(("monotonic_ns", "round", "stage", "target_wz_rad_s", "sent_wz_rad_s"))
            try:
                comm = RobotComm(config_path=str(deploy))
                comm.start()
                comm.send_zero()
                proc = subprocess.Popen(command, cwd=cfg["cuvslam_repo"], env=env,
                    stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT,
                    text=True, start_new_session=True)
                watcher = Watcher(directory, proc.pid)
                watcher.start()
                control = Controller(args, proc, comm, watcher, commands, events, stop)
                result["reason"] = "等待重定位或执行转向中"
                result["inertial_pnp_reached"] = control.run_motion()
                result["motion_completed"] = True
                result["rounds"] = control.round
                result["reason"] = "进入惯性PnP" if result["inertial_pnp_reached"] else "达到最大轮数，未进入惯性PnP"
                code = 0 if result["inertial_pnp_reached"] else 2
                emit(events, "motion_finished", **result)
                print(result["reason"] + "；底盘停车，cuVSLAM继续记录。输入 quit 结束并生成六图。", flush=True)
                control.stage = "recording_stopped"
                while True:
                    control.tick()
                    stop.wait(1/HZ)
            except StopRun as exc:
                result["exit_reason"] = str(exc)
                if not result["motion_completed"]:
                    result["reason"] = "用户结束，未完成轮末判定"
            except Exception as exc:
                code = 1
                result["exit_reason"] = str(exc)
                print("实验停止：" + str(exc), file=sys.stderr, flush=True)
            finally:
                try:
                    if comm is not None:
                        for _ in range(5):
                            try:
                                comm.send_zero()
                            except OSError:
                                pass
                            time.sleep(.02)
                        shutdown_child(proc, comm, events)
                finally:
                    if watcher is not None:
                        watcher.done.set()
                        if watcher.is_alive():
                            watcher.join(timeout=2)
                    if proc is not None and proc.stdin is not None:
                        try:
                            proc.stdin.close()
                        except OSError:
                            pass
                    if comm is not None:
                        comm.stop()
                    if control is not None:
                        result["rounds"] = control.round
                    if watcher is not None:
                        result["last_frame"] = watcher.snapshot()["frame"]
                    result["cuvslam_returncode"] = None if proc is None else proc.poll()
                    emit(events, "experiment_stop", **result)
                    (directory/"turn_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
        helper = Path(cfg["cuvslam_cmd"][0]).resolve().parent/"xyz_motion_dashboard.py"
        if any(directory.glob("slam_*/events.jsonl")):
            try:
                subprocess.run(["/usr/bin/python3", "-s", str(helper), str(directory), "--output",
                                str(directory/"XYZ位移对照.html")], check=True, timeout=60,
                               env=dict(os.environ, PYTHONNOUSERSITE="1", OPENBLAS_NUM_THREADS="1"))
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"六图未生成，原始日志已保留：{exc}", flush=True)
        print(f"本轮清理完成。日志：{directory}", flush=True)
        return code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        print(f"启动失败：{exc}", file=sys.stderr)
        raise SystemExit(1)
