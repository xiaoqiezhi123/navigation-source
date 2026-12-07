#!/usr/bin/env bash
# analyze_last_core.sh —— 崩溃后取 C++ backtrace
#
# cuVSLAM 崩出 std::out_of_range 时，apport 会把 core 存成 /var/crash/_usr_bin_python*.crash。
# 本脚本解包最新（或指定）的 .crash，用 gdb 打印所有线程堆栈，定位抛点。
#
# 用法：
#   ./analyze_last_core.sh                       # 分析 /var/crash 下最新的 .crash
#   ./analyze_last_core.sh /var/crash/xxx.crash  # 分析指定文件
#   CUVSLAM_PY=/path/to/python ./analyze_last_core.sh   # 指定 python 二进制
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
CRASH="${1:-}"
PY_BIN="${CUVSLAM_PY:-/home/amov/cuvslam_migrate/venv/bin/python}"

if [ -z "$CRASH" ]; then
  CRASH="$(ls -t /var/crash/_usr_bin_python*.crash 2>/dev/null | head -1 || true)"
fi
if [ -z "$CRASH" ] || [ ! -f "$CRASH" ]; then
  echo "找不到 core：/var/crash 下没有 .crash 文件。" >&2
  echo "提示：确认 run_task_nav.sh 里已有 ulimit -c unlimited，并已用 ./run_task_nav.sh 启动。" >&2
  exit 1
fi

[ -x "$PY_BIN" ] || PY_BIN="$(readlink -f "$PY_BIN" 2>/dev/null || echo /usr/bin/python3.10)"
[ -x "$PY_BIN" ] || PY_BIN="/usr/bin/python3.10"

echo "core 文件 : $CRASH"
echo "python    : $PY_BIN"

UNPACK="$(mktemp -d /tmp/core_unpack.XXXXXX)"
trap 'rm -rf "$UNPACK"' EXIT
apport-unpack "$CRASH" "$UNPACK" >/dev/null

# 报告里的元信息（信号/命令行/崩溃线程）
echo "--- 崩溃元信息 ---"
for k in Signal ExecutablePath ProcCmdline Date; do
  [ -f "$UNPACK/$k" ] && printf "  %-14s: %s\n" "$k" "$(head -c 300 "$UNPACK/$k" | tr '\n' ' ')"
done

OUT="$HERE/backtrace_$(date +%Y%m%d_%H%M%S).txt"
gdb "$PY_BIN" -batch \
  -ex "set pagination off" \
  -ex "info threads" \
  -ex "thread apply all bt" \
  "$UNPACK/CoreDump" > "$OUT" 2>&1 || true

echo "--- 完整堆栈已写入: $OUT ---"
echo "--- 关键帧（cuvslam / .at / out_of_range 相关）---"
grep -nE "cuvslam|::at\(|out_of_range|_Map_base|sba|track_online|refinement|\.so" "$OUT" | head -50 || echo "(未匹配到关键帧，请看完整文件)"
