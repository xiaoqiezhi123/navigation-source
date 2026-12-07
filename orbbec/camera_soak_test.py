#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""camera_soak_test.py —— 双相机 + 机器人串口 同时带宽 15 分钟压测

仿照当前架构同时拉三路负载，复现 cuVSLAM 相机偶发断流的触发条件：

  cuVSLAM/SLAM 相机   ：双目 IR，travel 640x400@30 ↔ localize 848x480@15 循环切换
                        （与生产 run_vio_tasknav_finally.py 一致）
                        + 第二个 Pipeline 单独开 IMU 流（ACCEL+GYRO ~200Hz，生产同款）
  SRU/NavSide 深度相机：DEPTH 1280x720@30 Y16（约 442 Mbps，必须 USB3）
  机器人 RL(下位机)   ：串口心跳（可选，带宽可忽略）

每个相机独立线程、独立 Pipeline，逐帧记录设备时间戳，一旦出现「设备时间戳断流」
（数据没从 USB 过来，正是崩溃前的 834ms/17.8s 那种空洞）立即带绝对时间戳记日志。

A/B 用法（换线前后各跑一次，对比日志里的断流发生在哪台相机上）：
  /home/amov/navside_real/NavSide_log/Navside-9.1/.venv_navside/bin/python \
      camera_soak_test.py --duration 900 \
      --slam-serial CPC8763000MZ --sru-serial CPC8763000J0

换线后两条序列号会自动跟着线走，脚本会重新读 sysfs 报告每台相机跑到哪条总线上。
"""
from __future__ import annotations

import argparse
import datetime
import glob
import itertools
import os
import sys
import threading
import time

try:
    from pyorbbecsdk import (
        Config,
        Context,
        OBFormat,
        OBFrameType,
        OBPermissionType,
        OBPropertyID,
        OBSensorType,
        Pipeline,
    )
except Exception as exc:  # noqa: BLE001
    print(f"无法导入 pyorbbecsdk：{exc}", file=sys.stderr)
    sys.exit(2)


# ---------------------------------------------------------------------------
# 与生产 run_vio_tasknav_finally.py 对齐的关键参数
# ---------------------------------------------------------------------------

TRAVEL_RESOLUTION = (640, 400)
TRAVEL_FPS = 30
LOCALIZE_RESOLUTION = (848, 480)
LOCALIZE_FPS = 15           # 重定位分辨率/帧率（生产 848x480@15，不是 10）
IMU_FREQUENCY = 200         # Gemini 336L IMU ~200Hz（生产 IMU_FREQUENCY）
IMU_JITTER_THRESHOLD_NS = 20 * 1e6  # IMU 采样间隔容差（~200Hz -> ~5ms，生产同款）
STREAM_SWITCH_WAIT_S = 1.0  # 阶段切换重配 IR 流后的稳定等待（生产 reconfigure_ir_pipeline）


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def now() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]


def usb_sysfs_info(serial: str) -> dict:
    for path in glob.glob("/sys/bus/usb/devices/*/serial"):
        try:
            if open(path, encoding="utf-8", errors="replace").read().strip() == serial:
                d = os.path.dirname(path)
                rd = lambda n: open(os.path.join(d, n), encoding="utf-8",  # noqa: E731
                                    errors="replace").read().strip() if os.path.exists(os.path.join(d, n)) else ""
                speed = int(rd("speed") or 0)
                return {"serial": serial, "path": os.path.basename(d), "bus": rd("busnum"),
                        "speed_mbps": speed,
                        "speed_label": "USB3.0(5000M)" if speed == 5000
                        else "USB2.0(480M)" if speed == 480 else f"{speed}M"}
        except OSError:
            continue
    return {"serial": serial, "path": "?", "bus": "?", "speed_mbps": 0, "speed_label": "未枚举"}


def find_profile(pipeline, sensor_type, w, h, fmt, fps):
    pl = pipeline.get_stream_profile_list(sensor_type)
    for f in (fmt, OBFormat.Y16, OBFormat.Y8):
        try:
            p = pl.get_video_stream_profile(w, h, f, fps)
            if p is not None:
                return p, (f != fmt)
        except Exception:
            continue
    return pl.get_default_video_stream_profile(), True


def disable_ir_emitter(pipeline: Pipeline) -> None:
    """关闭 IR 激光（被动双目必需，与生产 disable_ir_emitter 一致）。"""
    device = pipeline.get_device()
    done = False
    try:
        if device.is_property_supported(OBPropertyID.OB_PROP_LASER_BOOL,
                                        OBPermissionType.PERMISSION_READ_WRITE):
            device.set_bool_property(OBPropertyID.OB_PROP_LASER_BOOL, False)
            if not device.get_bool_property(OBPropertyID.OB_PROP_LASER_BOOL):
                done = True
    except Exception:
        pass
    if not done:
        try:
            if device.is_property_supported(OBPropertyID.OB_PROP_LASER_CONTROL_INT,
                                            OBPermissionType.PERMISSION_READ_WRITE):
                device.set_int_property(OBPropertyID.OB_PROP_LASER_CONTROL_INT, 0)
                done = True
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 单相机监控线程
# ---------------------------------------------------------------------------

class CamMon(threading.Thread):
    """按序列号打开相机，循环切换分辨率，逐帧监视设备时间戳断流。"""

    def __init__(self, name, serial, sensor_kind, configs, log, stop_event):
        super().__init__(daemon=True)
        self.name = name
        self.serial = serial
        self.sensor_kind = sensor_kind  # 'ir_stereo' | 'depth'
        self.configs = configs          # [(w,h,fps,dwell_s), ...]  dwell<=0 => 跑到结束
        self.log = log
        self.stop_event = stop_event
        self.frames = 0
        self.drops = 0
        self.max_gap_ms = 0.0
        self.mbps = 0.0
        self.error = None

    def _enable(self, pipeline, cfg, w, h, fps):
        """启用流，返回实际生效的 (w, h, fps)（无精确档位时会回退到不同档位）。"""
        actual = (w, h, fps)
        if self.sensor_kind == "depth":
            p, fb = find_profile(pipeline, OBSensorType.DEPTH_SENSOR, w, h, OBFormat.Y16, fps)
            actual = (p.get_width(), p.get_height(), p.get_fps())
            if fb:
                self.log(f"[{self.name}] 无 {w}x{h}@{fps} 精确档位，回退默认 "
                         f"{actual[0]}x{actual[1]}@{actual[2]}")
            cfg.enable_stream(p)
        else:
            p0 = None
            for sensor in (OBSensorType.LEFT_IR_SENSOR, OBSensorType.RIGHT_IR_SENSOR):
                p, fb = find_profile(pipeline, sensor, w, h, OBFormat.Y8, fps)
                if p0 is None:
                    p0 = p
                if fb:
                    self.log(f"[{self.name}] {sensor} 无 {w}x{h}@{fps} 精确档位，回退 "
                             f"{p.get_width()}x{p.get_height()}@{p.get_fps()}")
                cfg.enable_stream(p)
            if p0 is not None:
                actual = (p0.get_width(), p0.get_height(), p0.get_fps())
        return actual

    def _frame(self, fs):
        if self.sensor_kind == "depth":
            return fs.get_depth_frame()
        return fs.get_frame(OBFrameType.LEFT_IR_FRAME)

    def run(self):
        ctx = Context()
        dev = None
        for _ in range(10):
            try:
                dev = ctx.query_devices().get_device_by_serial_number(self.serial)
            except Exception as exc:
                self.error = f"打开失败: {exc}"
            if dev is not None:
                break
            time.sleep(1.0)
        if dev is None:
            self.error = f"按序列号找不到 {self.serial}（可能假死，需重插 USB）"
            self.log(f"[{self.name}] !!! {self.error}")
            return

        pipe = Pipeline(dev)
        if self.sensor_kind == "ir_stereo":
            disable_ir_emitter(pipe)  # 与生产一致：关闭被动双目 IR 激光
        for w, h, fps, dwell in itertools.cycle(self.configs):
            if self.stop_event.is_set():
                break
            cfg = Config()
            aw, ah, afps = self._enable(pipe, cfg, w, h, fps)
            try:
                pipe.enable_frame_sync()
            except Exception:
                pass
            t_start = time.monotonic()
            t_bytes = 0
            prev_ts = None
            prev_idx = None
            n_cfg = 0
            try:
                pipe.start(cfg)
            except Exception as exc:
                self.error = f"start {w}x{h}@{fps} 失败: {exc}"
                self.log(f"[{self.name}] !!! {self.error}")
                return
            self.log(f"[{self.name}] 流 {aw}x{ah}@{afps} 开始"
                     + (f"（dwell {dwell}s）" if dwell > 0 else ""))
            while not self.stop_event.is_set() and (dwell <= 0 or time.monotonic() - t_start < dwell):
                fs = pipe.wait_for_frames(1000)
                if fs is None:
                    continue
                f = self._frame(fs)
                if f is None:
                    continue
                ts = f.get_timestamp_us()
                idx = f.get_index()
                if self.sensor_kind == "ir_stereo":
                    right = fs.get_frame(OBFrameType.RIGHT_IR_FRAME)
                    t_bytes += f.get_data_size() + (right.get_data_size() if right else 0)
                else:
                    t_bytes += f.get_data_size()
                n_cfg += 1
                self.frames += 1
                if prev_ts is not None:
                    gap_ms = (ts - prev_ts) / 1000.0
                    period_ms = 1000.0 / afps
                    if gap_ms > 1.6 * period_ms:
                        self.drops += 1
                        self.max_gap_ms = max(self.max_gap_ms, gap_ms)
                        self.log(f"[{self.name}] *** 设备时间戳断流 gap {gap_ms:.1f}ms "
                                 f"(期望 {period_ms:.1f}ms) @ {aw}x{ah}@{afps}")
                    if prev_idx is not None and idx > prev_idx + 1:
                        self.drops += 1
                        self.log(f"[{self.name}] *** 帧序号跳号 {prev_idx}->{idx} "
                                 f"(掉 {idx - prev_idx - 1} 帧)")
                prev_ts = ts
                prev_idx = idx
            try:
                pipe.stop()
            except Exception:
                pass
            # 与生产 reconfigure_ir_pipeline 一致：停→等待流稳定→下一段重配启
            time.sleep(STREAM_SWITCH_WAIT_S)
            el = max(1e-6, time.monotonic() - t_start)
            self.mbps = max(self.mbps, t_bytes / el / 1e6 * 8)
            self.log(f"[{self.name}] 流 {aw}x{ah}@{afps} 结束，本段 {n_cfg} 帧 "
                     f"{t_bytes / el / 1e6 * 8:.1f} Mbps")
            if dwell <= 0:
                break
        self.log(f"[{self.name}] 退出（累计 {self.frames} 帧，断流 {self.drops} 次，"
                 f"最大间隔 {self.max_gap_ms:.1f}ms）")


# ---------------------------------------------------------------------------
# SLAM 相机 IMU 流（ACCEL + GYRO）——生产用第二个 Pipeline 单独开 IMU
# ---------------------------------------------------------------------------

class ImuMon(threading.Thread):
    """按序列号再开一次 SLAM 相机，单独拉 IMU 流，逐样本监视时间戳断流。

    与生产 run_vio_tasknav_finally.py 一致：IMU 走独立 Pipeline、独立 Config，
    只开 ACCEL + GYRO（约 200Hz，以加速度计为时钟），不做帧同步、不随 IR 流切分辨率。
    """

    def __init__(self, serial, log, stop_event):
        super().__init__(daemon=True)
        self.serial = serial
        self.log = log
        self.stop_event = stop_event
        self.frames = 0
        self.drops = 0
        self.max_gap_ms = 0.0
        self.error = None

    def run(self):
        ctx = Context()
        dev = None
        for _ in range(10):
            try:
                dev = ctx.query_devices().get_device_by_serial_number(self.serial)
            except Exception as exc:
                self.error = f"打开失败: {exc}"
            if dev is not None:
                break
            time.sleep(1.0)
        if dev is None:
            self.error = f"按序列号找不到 {self.serial}（可能假死，需重插 USB）"
            self.log(f"[IMU] !!! {self.error}")
            return

        pipe = Pipeline(dev)
        cfg = Config()
        cfg.enable_accel_stream()
        cfg.enable_gyro_stream()
        try:
            pipe.start(cfg)
        except Exception as exc:
            self.error = f"IMU start 失败: {exc}"
            self.log(f"[IMU] !!! {self.error}")
            return
        self.log(f"[IMU] ACCEL+GYRO 流开始（期望 ~{IMU_FREQUENCY}Hz）")
        prev_ts = None
        t_start = time.monotonic()
        try:
            while not self.stop_event.is_set():
                fs = pipe.wait_for_frames(100)
                if fs is None:
                    continue
                accel = fs.get_frame(OBFrameType.ACCEL_FRAME)
                if accel is None:
                    continue
                accel = accel.as_accel_frame()
                if accel is None or fs.get_frame(OBFrameType.GYRO_FRAME) is None:
                    continue  # 与生产一致：没有配套陀螺仪帧不计数
                ts = accel.get_timestamp_us()
                self.frames += 1
                if prev_ts is not None:
                    gap_ms = (ts - prev_ts) / 1000.0
                    if gap_ms > IMU_JITTER_THRESHOLD_NS / 1e6:
                        self.drops += 1
                        self.max_gap_ms = max(self.max_gap_ms, gap_ms)
                        if self.drops % 100 == 1:
                            self.log(f"[IMU] *** 时间戳断流 gap {gap_ms:.1f}ms "
                                     f"(期望 {1000.0 / IMU_FREQUENCY:.1f}ms) 累计 {self.drops} 次")
                prev_ts = ts
        finally:
            try:
                pipe.stop()
            except Exception:
                pass
        el = max(1e-6, time.monotonic() - t_start)
        self.log(f"[IMU] 退出（累计 {self.frames} 样本，断流 {self.drops} 次，"
                 f"最大间隔 {self.max_gap_ms:.1f}ms，实测 {self.frames / el:.1f}Hz）")


# ---------------------------------------------------------------------------
# 机器人串口心跳（可选，带宽可忽略）
# ---------------------------------------------------------------------------

def serial_loader(dev, baud, hz, log, stop_event):
    try:
        import serial  # type: ignore
    except Exception:
        log(f"[RL] 未安装 pyserial，跳过串口负载（--serial-dev 需要 pip install pyserial）")
        return
    try:
        s = serial.Serial(dev, baud, timeout=1)
    except Exception as exc:
        log(f"[RL] 串口打开失败 {dev}: {exc}")
        return
    log(f"[RL] 串口心跳 {dev}@{baud}，{hz}Hz（每包 8 字节）")
    try:
        while not stop_event.is_set():
            s.write(b"\x00" * 8)
            time.sleep(1.0 / hz)
    finally:
        s.close()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="双相机+串口 同时带宽 15 分钟压测")
    ap.add_argument("--duration", type=float, default=900.0, help="总时长秒（默认 900=15 分钟）")
    ap.add_argument("--slam-serial", default="CPC8763000MZ", help="cuVSLAM/SLAM 相机序列号")
    ap.add_argument("--sru-serial", default="CPC8763000J0", help="SRU/NavSide 深度相机序列号")
    ap.add_argument("--slam-configs", default="640,400,30,60 848,480,15,10",
                    help="SLAM 双目 IR 的 宽,高,帧率,停留秒 循环（默认行进 640x400@30 ↔ 重定位 848x480@15，与生产一致）")
    ap.add_argument("--sru-configs", default="1280,720,30,0",
                    help="SRU 深度流的 宽,高,帧率,停留秒（0=跑到结束）")
    ap.add_argument("--no-slam-imu", action="store_true",
                    help="关闭 SLAM 相机 IMU 流（默认开，与生产一致）")
    ap.add_argument("--serial-dev", default="", help="机器人 RL 串口设备（如 /dev/ttyUSB0），留空=不模拟")
    ap.add_argument("--serial-baud", type=int, default=115200)
    ap.add_argument("--serial-hz", type=float, default=20.0)
    ap.add_argument("--log", default="", help="日志文件路径（默认自动按时间命名）")
    args = ap.parse_args()

    log_path = args.log or f"soak_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    lock = threading.Lock()

    def log(msg):
        line = f"[{now()}] {msg}"
        with lock:
            print(line, flush=True)
            try:
                with open(log_path, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except OSError:
                pass

    def parse_configs(s):
        out = []
        for tok in s.split():
            w, h, fps, dwell = tok.split(",")
            out.append((int(w), int(h), int(fps), float(dwell)))
        return out

    log("=" * 70)
    log(f"双相机+串口 压测，时长 {args.duration:.0f}s，日志 {os.path.abspath(log_path)}")
    for tag, sn in (("SLAM/cuVSLAM", args.slam_serial), ("SRU/NavSide", args.sru_serial)):
        info = usb_sysfs_info(sn)
        log(f"  {tag:14s} {sn} -> 总线 bus{info['bus']} 端口 {info['path']} "
            f"{info['speed_label']}"
            + ("  *** 非 USB3！" if info["speed_mbps"] not in (5000, 0) else ""))
    log("=" * 70)

    stop = threading.Event()
    slam = CamMon("SLAM", args.slam_serial, "ir_stereo", parse_configs(args.slam_configs), log, stop)
    sru = CamMon("SRU", args.sru_serial, "depth", parse_configs(args.sru_configs), log, stop)
    slam.start()
    sru.start()

    imu = None
    if not args.no_slam_imu:
        imu = ImuMon(args.slam_serial, log, stop)
        imu.start()

    rl = None
    if args.serial_dev:
        rl = threading.Thread(target=serial_loader,
                              args=(args.serial_dev, args.serial_baud, args.serial_hz, log, stop),
                              daemon=True)
        rl.start()

    try:
        end = time.monotonic() + args.duration
        while time.monotonic() < end and (slam.is_alive() or sru.is_alive() or (imu and imu.is_alive())):
            time.sleep(5)
            imu_part = f" | IMU 累计 {imu.frames} 样本 断流 {imu.drops} 次" if imu else ""
            log(f"[heartbeat] SLAM 累计 {slam.frames} 帧 断流 {slam.drops} 次 | "
                f"SRU 累计 {sru.frames} 帧 断流 {sru.drops} 次{imu_part}")
    except KeyboardInterrupt:
        log("收到 Ctrl-C，收尾中...")
    finally:
        stop.set()

    for t in (slam, sru):
        t.join(timeout=15)
    if imu:
        imu.join(timeout=15)
    if rl:
        rl.join(timeout=3)

    log("=" * 70)
    log("压测结束，汇总：")
    log(f"  SLAM: 帧 {slam.frames} 断流 {slam.drops} 次 最大间隔 {slam.max_gap_ms:.1f}ms "
        f"峰值 {slam.mbps:.1f} Mbps" + (f"  错误: {slam.error}" if slam.error else ""))
    log(f"  SRU : 帧 {sru.frames} 断流 {sru.drops} 次 最大间隔 {sru.max_gap_ms:.1f}ms "
        f"峰值 {sru.mbps:.1f} Mbps" + (f"  错误: {sru.error}" if sru.error else ""))
    if imu:
        log(f"  IMU : 样本 {imu.frames} 断流 {imu.drops} 次 最大间隔 {imu.max_gap_ms:.1f}ms"
            + (f"  错误: {imu.error}" if imu.error else ""))
    if (slam.drops or sru.drops or (imu and imu.drops)
            or slam.error or sru.error or (imu and imu.error)):
        log("  => 出现了断流/错误：注意看上面带时间戳的 *** 行，判断是哪台相机、哪个总线。")
    else:
        log("  => 全程无断流无错误。")
    log(f"日志已保存：{os.path.abspath(log_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
