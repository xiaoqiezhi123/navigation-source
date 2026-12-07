#!/usr/bin/env bash
# 「动起来压测」—— 复现实车里「SLAM 相机行进中突然停 0.7~1 秒」的现象。
#
# 背景（见 相机断流_诊断总结_20261111.md 第七节）：
#   静止压测里 SLAM 双目流 0 掉；但实车每次导航都会掉一次 667~968ms（设备时间戳空洞）。
#   怀疑触发源：A. 同 USB 控制器争抢；B. 起步电机大电流供电压降。两者都只在「车动起来」时出现。
#
# 这个脚本：只开相机读帧（SLAM 双目 + SRU 深度 + IMU），
#           不导航、不跑 VIO、不跑 NavSide 推理、不下发任何速度命令。
#           它只负责「边读帧边盯断流」，车怎么动由你手动控制。
#
# 用法：
#   ./soak_while_moving.sh                 # 默认跑 300 秒（5 分钟）
#   DURATION=600 ./soak_while_moving.sh    # 改时长（秒）
#   ./soak_while_moving.sh --log xxx.log   # 指定日志路径（默认自动按时间命名存在本目录）
#
# 操作步骤（重点）：
#   1. 先启动脚本，等终端出现 "SLAM/cuVSLAM ... SRU/NavSide ..." 两行、开始打印 heartbeat。
#   2. 然后手动让车动起来（遥控 / 手推 / 原地打转都行），持续到脚本结束。
#      关键要制造「真实起步、加减速」：走几步→停→再起步→转向，反复循环。
#      —— 因为实车断流每次都出现在「起步后 2.6~7.8 秒」，要重点复现起步那一刻。
#   3. 全程盯着 heartbeat 里的 "SLAM 累计 ... 断流 N 次"，N 涨了就说明车动起来时 SLAM 双目流掉了。
#
# 怎么判结果：
#   结束汇总会打印三行：SLAM / SRU / IMU 各自的「断流次数 + 最大间隔」。
#   - 若 SLAM 断流 > 0（间隔几百 ms）→ 实车 SLAM 断流与「动起来」直接相关，跟导航算力无关；
#   - 若 SLAM 断流 = 0、只有 SRU/IMU 掉 → 说明动起来不触发 SLAM 停流，回头再查 NavSide 推理/导航负载。
#   把日志路径发给我即可。
#
# 与生产一致的相机配置（默认，无需改）：
#   SLAM 双目：640x400@30（行进 60s）↔ 848x480@15（重定位 10s），IMU 开（~200Hz）
#   SRU 深度 ：1280x720@30
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
# pyorbbecsdk 的 .so 带无效 RUNPATH，靠 LD_LIBRARY_PATH 定位 venv 里的 libOrbbecSDK.so.2
VENV="${CUVSLAM_VENV:-/home/amov/cuvslam_migrate/venv}"
SP_DIR="$(echo "$VENV"/lib/python*/site-packages)"
export LD_LIBRARY_PATH="$SP_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$VENV/bin/python" camera_soak_test.py \
    --duration "${DURATION:-300}" \
    --slam-serial CPC8763000MZ \
    --sru-serial CPC8763000J0 \
    "$@"
