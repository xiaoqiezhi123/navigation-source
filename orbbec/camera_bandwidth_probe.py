#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""camera_bandwidth_probe.py —— Orbbec 相机 USB 带宽 / 丢帧 / 消费线程探针

用途：排查 cuVSLAM 相机偶发退出是「USB 线路带宽」还是「消费线程缓冲」问题。

原理：
  1. 先读 /sys/bus/usb/devices/*/serial，把序列号映射到 USB 总线/速度，
     判断相机跑在 USB 2.0(480M) 还是 USB 3.0(5000M)。
  2. 按真实流配置(如 travel 640x400@30 / localize 848x480@15)同时拉 LEFT_IR +
     RIGHT_IR，逐帧记录：
       - get_index()      帧序号（跳号 = 掉帧）
       - get_timestamp_us() 设备时间戳（间隔异常 = 断流）
       - get_data_size()  字节数（算实际带宽）
  3. 输出：请求帧率 vs 实际帧率、掉帧数、时间戳间隔直方图、实测 MB/s、USB 速度判定。

三种排查用法：
  A) 带宽测试（默认，消费线程几乎不干活）：若仍然掉帧/断流 → USB 侧(带宽/线缆/集线器)
  B) 线程缓冲测试：加 --consumer-busy-ms 模拟 VIO 重负载，看掉帧是否随负载上升
  C) 多配置切换：--configs "640,400,30 848,480,15" 依次跑，复现 dual-resolution 切换

运行（用带 pyorbbecsdk 的 venv）：
  /home/amov/navside_real/NavSide_log/Navside-9.1/.venv_navside/bin/python \
      camera_bandwidth_probe.py --serial CPC8763000MZ --configs "640,400,30 848,480,15"
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

try:
    from pyorbbecsdk import Config, Context, OBFormat, OBSensorType, Pipeline
except Exception as exc:  # noqa: BLE001
    print(f"无法导入 pyorbbecsdk：{exc}", file=sys.stderr)
    print("请用带 pyorbbecsdk 的 venv 运行，例如 "
          "/home/amov/navside_real/NavSide_log/Navside-9.1/.venv_navside/bin/python", file=sys.stderr)
    sys.exit(2)


def usb_sysfs_info(serial: str) -> dict:
    """从 sysfs 反查相机序列号 → 总线/速度/端口路径。"""
    for path in glob.glob("/sys/bus/usb/devices/*/serial"):
        try:
            if open(path, encoding="utf-8", errors="replace").read().strip() == serial:
                d = os.path.dirname(path)
                read = lambda n: open(os.path.join(d, n), encoding="utf-8",  # noqa: E731
                                      errors="replace").read().strip() if os.path.exists(os.path.join(d, n)) else ""
                speed = int(read("speed") or 0)
                return {
                    "serial": serial,
                    "path": os.path.basename(d),
                    "bus": read("busnum"),
                    "dev": read("devnum"),
                    "speed_mbps": speed,
                    "speed_label": "USB3.0 SuperSpeed(5G)" if speed == 5000
                    else "USB2.0 HighSpeed(480M)" if speed == 480
                    else f"{speed}M",
                    "product": read("product"),
                    "manufacturer": read("manufacturer"),
                }
        except OSError:
            continue
    return {}


def find_profile(pipeline: Pipeline, sensor_type, w: int, h: int, fmt, fps: int):
    """返回 (profile, 是否回退到默认)。优先精确匹配，找不到则回退默认并告警。"""
    pl = pipeline.get_stream_profile_list(sensor_type)
    for f in (fmt, OBFormat.Y16, OBFormat.Y8):
        try:
            p = pl.get_video_stream_profile(w, h, f, fps)
            if p is not None:
                return p, False
        except Exception:
            continue
    return pl.get_default_video_stream_profile(), True


def stream_one_config(ctx: Context, serial: str, w: int, h: int, fps: int,
                      duration: float, busy_ms: float) -> None:
    dev = ctx.query_devices().get_device_by_serial_number(serial)
    if dev is None:
        print(f"  !!! 按序列号找不到相机 {serial}（可能相机已“假死”，需重插 USB）")
        return
    pipe = Pipeline(dev)
    cfg = Config()
    fmt = OBFormat.Y8
    for sensor in (OBSensorType.LEFT_IR_SENSOR, OBSensorType.RIGHT_IR_SENSOR):
        prof, fallback = find_profile(pipe, sensor, w, h, fmt, fps)
        if fallback:
            print(f"  Warning: {sensor} 无 {w}x{h}@{fps} 精确档位，回退默认 "
                  f"{prof.get_width()}x{prof.get_height()}@{prof.get_fps()}FPS")
        cfg.enable_stream(prof)
    try:
        pipe.enable_frame_sync()
    except Exception as exc:
        print(f"  Warning: enable_frame_sync 失败: {exc}")

    print(f"\n  >>> {serial} @ {w}x{h}@{fps} 采集 {duration:.0f}s"
          + (f"，消费线程每次忙 {busy_ms}ms" if busy_ms else "（消费线程不忙）"))

    idxs, ts_us, nbytes, sys_us = [], [], [], []
    t0 = time.monotonic()
    pipe.start(cfg)
    try:
        while time.monotonic() - t0 < duration:
            fs = pipe.wait_for_frames(1000)
            if fs is None:
                continue
            left = fs.get_left_ir_frame()
            right = fs.get_right_ir_frame()
            if left is None:
                continue
            idxs.append(left.get_index())
            ts_us.append(left.get_timestamp_us())
            nbytes.append(left.get_data_size() + (right.get_data_size() if right else 0))
            sys_us.append(left.get_system_timestamp_us())
            if busy_ms:
                time.sleep(busy_ms / 1000.0)
    finally:
        try:
            pipe.stop()
        except Exception:
            pass

    if not idxs:
        print("  !!! 一帧都没收到（流没起来或相机断流）")
        return
    elapsed = time.monotonic() - t0
    n = len(idxs)
    # 帧序号跳号 = 掉帧
    drops_idx = 0
    prev = idxs[0]
    for k in idxs[1:]:
        if k > prev + 1:
            drops_idx += k - prev - 1
        prev = k
    # 设备时间戳间隔：期望 1e6/fps 微秒；超过 1.6 倍算一次断流
    period_us = 1_000_000.0 / fps
    ts = ts_us
    gaps = [ts[i] - ts[i - 1] for i in range(1, len(ts))]
    long_gaps = [g for g in gaps if g > 1.6 * period_us]
    mbps = sum(nbytes) / elapsed / 1e6 * 8
    host_gaps = [sys_us[i] - sys_us[i - 1] for i in range(1, len(sys_us))]
    print(f"     请求 {fps:>2} fps → 实测 {n / elapsed:5.1f} fps | "
          f"帧 {n} | 序号掉帧 {drops_idx} | 设备戳断流 {len(long_gaps)} 次 "
          f"(最大 {max(gaps) / 1000:.1f}ms) | 实测带宽 {mbps:.1f} Mbps")
    if host_gaps:
        print(f"     宿主收到帧间隔: 最大 {max(host_gaps) / 1000:.1f}ms（反映 USB 侧是否稳定）")
    if long_gaps:
        print(f"     断流间隔(ms): {['%.0f' % (g / 1000) for g in sorted(long_gaps)[-10:]]}")
    if drops_idx or long_gaps:
        print("     => 设备时间戳断流/序号跳号 = 数据没从 USB 过来 → USB 侧（带宽/线缆/集线器）")
    else:
        print("     => 无丢帧无断流（流与总线带宽充足）")


def main() -> int:
    ap = argparse.ArgumentParser(description="Orbbec 相机 USB 带宽/丢帧探针")
    ap.add_argument("--serial", default="CPC8763000MZ", help="相机序列号")
    ap.add_argument("--configs", default="640,400,30",
                    help="空格分隔的 宽,高,帧率 组合，如 '640,400,30 848,480,15'")
    ap.add_argument("--duration", type=float, default=8.0, help="每个配置采集秒数")
    ap.add_argument("--consumer-busy-ms", type=float, default=0.0,
                    help="消费线程每帧额外忙 N 毫秒（模拟 VIO 重负载，测线程缓冲）")
    args = ap.parse_args()

    info = usb_sysfs_info(args.serial)
    print("=" * 70)
    print("相机 USB 拓扑（sysfs）")
    print("=" * 70)
    if not info:
        print(f"  未在 sysfs 找到 {args.serial}（未插/未枚举）")
    else:
        for k, v in info.items():
            print(f"  {k:14s}: {v}")
        if info["speed_mbps"] != 5000:
            print("  *** 注意：相机不是 USB3.0 SuperSpeed！480M(USB2.0) 带宽下双目流极易 "
                  "饱和掉帧，且常与同总线上的网卡/键鼠抢带宽。 ***")

    print("\n" + "=" * 70)
    print("流带宽 / 丢帧测量")
    print("=" * 70)
    ctx = Context()
    for spec in args.configs.split():
        w, h, fps = (int(x) for x in spec.split(","))
        stream_one_config(ctx, args.serial, w, h, fps, args.duration, args.consumer_busy_ms)
    print("\n完成。若默认(忙0ms)即掉帧→线路带宽/线缆/集线器；"
          "若仅加 --consumer-busy-ms 后才掉帧→消费线程跟不上。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
