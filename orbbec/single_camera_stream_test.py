#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""single_camera_stream_test.py —— SLAM 相机「单独流」长时间断流检测

目的：只开 SLAM 这一台相机（双目 IR），长时间读帧，看它是否还会自己断流。
不启动 NavSide、不做 SLAM/跟踪、不导航、不动车。

判定依据（与 run_vio_tasknav_finally.py 里 camera_thread 完全一致）：
    断流阈值 = (1000/30 + 5) ms ≈ 38.33 ms
    相邻两帧「相机设备时间戳」间隔超过阈值，记一次 DROP。

并额外区分三类现象，方便定位：
    DROP    设备时间戳出现空洞 —— 相机那段时间真的没从 USB 产出帧（相机固件/USB 链路）。
    STALL   设备时间戳连续、但读帧循环墙钟间隔超阈值 —— CPU 把读帧线程饿住了。
    NOFRAME 超过 1 秒完全没帧 —— 相机彻底停了。

结论映射：
    单独流也出现 DROP/STALL/NOFRAME → 问题在单个相机或 USB 链路自身，与 NavSide/导航无关。
    单独流干净、只在双相机+导航时才断 → 双相机抢 USB 带宽，或 NavSide 负载导致。

运行（用 cuVSLAM 隔离 venv，与生产 SLAM 同一套 Orbbec SDK）：
    ./single_camera_stream_test.sh --duration 600
"""
from __future__ import annotations

import argparse
import datetime
import glob
import os
import time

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

TRAVEL_RESOLUTION = (640, 400)
TRAVEL_FPS = 30
LOW_RATE_THRESHOLD_NS = (1000.0 / TRAVEL_FPS + 5) * 1e6  # ≈ 38.33 ms
NO_FRAME_WARN_S = 1.0


def now_str() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]


def usb_sysfs_info(serial: str) -> dict:
    """从 sysfs 反查相机序列号 → USB 总线/速度/端口路径。"""
    for path in glob.glob("/sys/bus/usb/devices/*/serial"):
        try:
            if open(path, encoding="utf-8", errors="replace").read().strip() == serial:
                d = os.path.dirname(path)
                read = lambda n: (open(os.path.join(d, n), encoding="utf-8",  # noqa: E731
                                       errors="replace").read().strip()
                                  if os.path.exists(os.path.join(d, n)) else "")
                speed = int(read("speed") or 0)
                return {
                    "serial": serial,
                    "path": os.path.basename(d),
                    "bus": read("busnum"),
                    "dev": read("devnum"),
                    "speed_label": ("USB3.0 SuperSpeed(5G)" if speed == 5000
                                    else "USB2.0 HighSpeed(480M)" if speed == 480
                                    else f"{speed}M"),
                    "product": read("product"),
                }
        except OSError:
            continue
    return {}


def open_camera(serial: str) -> Pipeline:
    """按序列号打开相机（与主脚本一致的 15 次重试）。"""
    ctx = Context()
    device = None
    last_err = None
    for _ in range(15):
        devices = ctx.query_devices()
        try:
            device = devices.get_device_by_serial_number(serial)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            device = None
        if device is None:
            try:
                for i in range(devices.get_count()):
                    if devices.get_device_serial_number_by_index(i) == serial:
                        device = devices.get_device_by_index(i)
                        break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        if device is not None:
            break
        time.sleep(1.0)
    if device is None:
        n = 0
        try:
            n = Context().query_devices().get_count()
        except Exception:
            pass
        raise RuntimeError(f"未找到序列号 '{serial}' 的相机（当前 {n} 台；最后错误 {last_err}）")
    return Pipeline(device)


def disable_ir_emitter(pipeline: Pipeline) -> None:
    """关闭 IR 激光（被动双目必需，与主脚本一致）。"""
    device = pipeline.get_device()
    done = False
    try:
        if device.is_property_supported(OBPropertyID.OB_PROP_LASER_BOOL,
                                        OBPermissionType.PERMISSION_READ_WRITE):
            device.set_bool_property(OBPropertyID.OB_PROP_LASER_BOOL, False)
            if not device.get_bool_property(OBPropertyID.OB_PROP_LASER_BOOL):
                print("IR 激光已关闭 (OB_PROP_LASER_BOOL)")
                done = True
    except Exception as exc:  # noqa: BLE001
        print(f"  OB_PROP_LASER_BOOL 不可用: {exc}")
    if not done:
        try:
            if device.is_property_supported(OBPropertyID.OB_PROP_LASER_CONTROL_INT,
                                            OBPermissionType.PERMISSION_READ_WRITE):
                device.set_int_property(OBPropertyID.OB_PROP_LASER_CONTROL_INT, 0)
                print("IR 激光已关闭 (OB_PROP_LASER_CONTROL_INT)")
                done = True
        except Exception as exc:  # noqa: BLE001
            print(f"  OB_PROP_LASER_CONTROL_INT 不可用: {exc}")
    if not done:
        print("  Warning: 未能确认 IR 激光已关闭（不影响断流检测，只影响立体匹配）")


def configure_ir(pipeline: Pipeline, config: Config, w: int, h: int, fps: int) -> None:
    """启用 LEFT_IR + RIGHT_IR 流（与主脚本一致的 Y8→Y16 回退）。"""
    for sensor in (OBSensorType.LEFT_IR_SENSOR, OBSensorType.RIGHT_IR_SENSOR):
        pl = pipeline.get_stream_profile_list(sensor)
        profile = None
        for fmt in (OBFormat.Y8, OBFormat.Y16):
            try:
                profile = pl.get_video_stream_profile(w, h, fmt, fps)
                break
            except Exception:
                continue
        if profile is None:
            profile = pl.get_default_video_stream_profile()
            print(f"  Warning: {sensor} 无 {w}x{h}@{fps} 档位，回退默认 "
                  f"{profile.get_width()}x{profile.get_height()}@{profile.get_fps()}FPS")
        config.enable_stream(profile)


def main() -> int:
    ap = argparse.ArgumentParser(description="SLAM 相机单独流断流检测")
    ap.add_argument("--serial", default=os.environ.get("CUVSLAM_CAMERA_SERIAL", "CPC8763000MZ"),
                    help="SLAM 相机串号（默认读 CUVSLAM_CAMERA_SERIAL，否则 CPC8763000MZ）")
    ap.add_argument("--duration", type=float, default=600.0, help="运行时长秒，默认 600")
    ap.add_argument("--interval", type=float, default=5.0, help="统计打印间隔秒，默认 5")
    ap.add_argument("--log", default="", help="可选：每次事件追加写到此文件")
    args = ap.parse_args()

    print("=" * 72)
    print("SLAM 相机「单独流」断流检测")
    print("=" * 72)
    info = usb_sysfs_info(args.serial)
    if info:
        print(f"  相机串号 : {info.get('serial')}")
        print(f"  USB 位置 : bus={info.get('bus')} dev={info.get('dev')} 端口路径={info.get('path')}")
        print(f"  速度     : {info.get('speed_label')}")
        print(f"  产品     : {info.get('product')}")
        if str(info.get("speed_label", "")).startswith("USB2.0"):
            print("  *** 注意：相机跑在 USB2.0(480M)，双目流易饱和掉帧 ***")
    else:
        print(f"  !!! 未在 sysfs 找到 {args.serial}（未插/未枚举）")
    print(f"  流配置   : {TRAVEL_RESOLUTION[0]}x{TRAVEL_RESOLUTION[1]} @ {TRAVEL_FPS} (LEFT_IR+RIGHT_IR)")
    print(f"  断流阈值 : {LOW_RATE_THRESHOLD_NS / 1e6:.2f} ms")
    print(f"  计划时长 : {args.duration:.0f} s（Ctrl-C 可提前结束）")
    print("  本次只开这一台相机，不启动 NavSide、不导航、不动车。")
    print("=" * 72)

    pipe = open_camera(args.serial)
    disable_ir_emitter(pipe)

    config = Config()
    configure_ir(pipe, config, TRAVEL_RESOLUTION[0], TRAVEL_RESOLUTION[1], TRAVEL_FPS)
    try:
        pipe.enable_frame_sync()
        print("帧同步(frame_sync): 已启用")
    except Exception as exc:  # noqa: BLE001
        print(f"Warning: enable_frame_sync 失败: {exc}")
    pipe.start(config)
    print("流已启动，开始采集…\n")

    drop_count = 0
    stall_count = 0
    noframe_count = 0
    frame_count = 0
    prev_dev_ts = None
    prev_wall = None
    start_wall = time.monotonic()
    last_stat = start_wall
    last_frame_wall = None
    noframe_warned = False
    log_fh = open(args.log, "a", encoding="utf-8") if args.log else None

    def log_line(text: str) -> None:
        print(text, flush=True)
        if log_fh:
            log_fh.write(text + "\n")
            log_fh.flush()

    try:
        while True:
            elapsed = time.monotonic() - start_wall
            if elapsed >= args.duration:
                break

            frames = pipe.wait_for_frames(100)
            now_wall = time.monotonic()

            if frames is None:
                if last_frame_wall is not None and (now_wall - last_frame_wall) > NO_FRAME_WARN_S:
                    if not noframe_warned:
                        noframe_count += 1
                        log_line(f"[{elapsed:8.2f}s | {now_str()}] ✗ NOFRAME: "
                                 f"超过 {NO_FRAME_WARN_S:.0f}s 完全没收到帧（相机可能已停）")
                        noframe_warned = True
                continue

            left = frames.get_frame(OBFrameType.LEFT_IR_FRAME)
            if left is None:
                continue

            frame_count += 1
            dev_ts = int(left.get_timestamp_us() * 1000)  # ns
            noframe_warned = False
            last_frame_wall = now_wall

            if prev_dev_ts is not None:
                dev_gap = dev_ts - prev_dev_ts
                wall_gap = (now_wall - prev_wall) * 1e9
                if dev_gap < 0:
                    log_line(f"[{elapsed:8.2f}s | {now_str()}] ↺ 设备时间戳回绕/重置，重新对齐")
                elif dev_gap > LOW_RATE_THRESHOLD_NS:
                    drop_count += 1
                    log_line(f"[{elapsed:8.2f}s | {now_str()}] ✗ DROP #{drop_count}: "
                             f"设备时间戳空洞 {dev_gap / 1e6:.2f} ms（墙钟间隔 {wall_gap / 1e6:.2f} ms）")
                elif wall_gap > LOW_RATE_THRESHOLD_NS:
                    stall_count += 1
                    log_line(f"[{elapsed:8.2f}s | {now_str()}] △ STALL #{stall_count}: "
                             f"读帧循环被饿住 {wall_gap / 1e6:.2f} ms（设备时间戳连续 {dev_gap / 1e6:.2f} ms）")

            prev_dev_ts = dev_ts
            prev_wall = now_wall

            if now_wall - last_stat >= args.interval:
                fps = frame_count / (now_wall - start_wall)
                log_line(f"[{elapsed:8.2f}s | {now_str()}] 统计: 帧 {frame_count} "
                         f"实测 {fps:.1f} fps | DROP {drop_count} | STALL {stall_count} | NOFRAME {noframe_count}")
                last_stat = now_wall

    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        try:
            pipe.stop()
        except Exception:
            pass
        if log_fh:
            log_fh.close()

    elapsed = time.monotonic() - start_wall
    print("\n" + "=" * 72)
    print("结束")
    print("=" * 72)
    fps = frame_count / elapsed if elapsed > 0 else 0.0
    print(f"  运行时长 : {elapsed:.1f} s")
    print(f"  总帧数   : {frame_count}   实测 {fps:.1f} fps")
    print(f"  DROP     : {drop_count} 次（设备时间戳空洞 = 相机没产帧）")
    print(f"  STALL    : {stall_count} 次（CPU 饿住读帧线程）")
    print(f"  NOFRAME  : {noframe_count} 次（相机彻底停）")
    print("-" * 72)
    if drop_count == 0 and stall_count == 0 and noframe_count == 0:
        print("  结论：单独流期间干净 —— 问题不在单个相机/USB 链路自身，")
        print("        更可能是双相机抢 USB 带宽，或 NavSide 负载导致。")
        print("        下一步：用双相机压测（camera_soak_test.py）复现。")
    else:
        print("  结论：单独流期间就出现断流 —— 问题在相机自身或 USB 链路，")
        print("        与 NavSide/导航无关。请把上面事件的时间点发给我。")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
