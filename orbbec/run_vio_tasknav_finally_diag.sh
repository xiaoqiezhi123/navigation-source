#!/usr/bin/env bash
# 断流诊断副本启动脚本：跑 run_vio_tasknav_finally_diag.py（现版本不动，此副本可随时删掉回退）。
# 与现版本唯一区别：断流告警多打「墙钟间隔」和「空等次数」，用来分清「相机真停」vs「CPU 卡死读帧线程」。
# 用法（与现版本一致，由 task_nav_scheduler.py 调用或手动运行）：
#   ./run_vio_tasknav_finally_diag.sh --ref-map 10261 --no-viz
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
# pyorbbecsdk 的 .so 带无效 RUNPATH，靠 LD_LIBRARY_PATH 定位 venv 里的 libOrbbecSDK.so.2
VENV="${CUVSLAM_VENV:-/home/amov/cuvslam_migrate/venv}"
SP_DIR="$(echo "$VENV"/lib/python*/site-packages)"
export LD_LIBRARY_PATH="$SP_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Rerun Viewer 可执行文件（rerun）在 venv/bin 里；rr.spawn() 从 PATH 里找，必须把 venv/bin 加进 PATH。
export PATH="$VENV/bin:$PATH"
# Rerun Viewer 需要显示器。SSH 无 X 转发时 DISPLAY 为空，这里指到本机物理桌面 :0（GDM 会话）。
if [ -z "${DISPLAY:-}" ]; then
  export DISPLAY=:0
  if [ -f "/run/user/$(id -u)/gdm/Xauthority" ]; then
    export XAUTHORITY="/run/user/$(id -u)/gdm/Xauthority"
  fi
fi
# Preload only the diagnostic camera process, not the scheduler/NavSide.
if [ -n "${B0_NATIVE_LIB:-}" ]; then
  export LD_PRELOAD="$B0_NATIVE_LIB${LD_PRELOAD:+:$LD_PRELOAD}"
fi
exec "$VENV/bin/python" run_vio_tasknav_finally_diag.py "$@"
