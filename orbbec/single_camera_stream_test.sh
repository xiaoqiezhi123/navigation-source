#!/usr/bin/env bash
# SLAM 相机「单独流」断流检测启动脚本（用隔离 venv 跑，与生产 SLAM 同一套 Orbbec SDK）。
# 用法： ./single_camera_stream_test.sh --duration 600 [--serial CPC8763000MZ] [--log xxx.log]
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
# pyorbbecsdk 的 .so 带无效 RUNPATH，靠 LD_LIBRARY_PATH 定位 venv 里的 libOrbbecSDK.so.2
VENV="${CUVSLAM_VENV:-/home/amov/cuvslam_migrate/venv}"
SP_DIR="$(echo "$VENV"/lib/python*/site-packages)"
export LD_LIBRARY_PATH="$SP_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$VENV/bin/python" single_camera_stream_test.py "$@"
