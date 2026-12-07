#!/usr/bin/env bash
# B0 栈地址翻译：把 b0_stacks_*.log 里 libcuvslam.so 的裸地址翻译成「函数名 + 文件:行」
#
# 用法：
#   ./b0_resolve.sh <b0_stacks_xxx.log> [符号版libcuvslam.so]
#
# 符号版 .so 来自 build_sym（与生产版同源码、同 -O3 -DNDEBUG，多符号表）。
# ⚠ 前提：B0 测试时进程跑的必须是这个符号版 .so（先运行 版本切换/装B0符号版.sh），
#   这样 gdb 抓到的地址按符号版翻译零错位。默认路径：/home/amov/.../build_sym/bin/libcuvslam.so
set -u
LOG="${1:-}"
SYMSO="${2:-/home/amov/cuVSLAM-finally3-1028/cuVSLAM-finally3/cuVSLAM-main/build_sym/bin/libcuvslam.so}"

if [ -z "$LOG" ] || [ ! -f "$LOG" ]; then
  echo "用法: $0 <b0_stacks_xxx.log> [符号版libcuvslam.so]"
  exit 1
fi
if [ ! -f "$SYMSO" ]; then
  echo "❌ 符号版 .so 不存在: $SYMSO"
  echo "   等 build_sym 编译完成后再运行本脚本"
  exit 1
fi

echo "日志: $LOG"
echo "符号: $SYMSO"
echo

# 收集 libcuvslam 相关地址 token：优先 gdb 的「libcuvslam.so+0x…」形式
TOKENS=$(grep -oE "libcuvslam\.so\+0x[0-9a-fA-F]+" "$LOG" | sed 's/.*+0x//' | sort -u)

if [ -z "$TOKENS" ]; then
  # 没有模块名：从 log 头部的 maps 快照取 libcuvslam.so 加载段，把裸地址归模块
  BASE=$(grep -oE "^[0-9a-f]+-[0-9a-f]+ .*libcuvslam\.so" "$LOG" | head -1 | awk '{print $1}' | cut -d- -f1)
  if [ -z "$BASE" ]; then
    echo "❌ 日志里既无「libcuvslam.so+0x…」也无 maps 快照，无法翻译。"
    exit 1
  fi
  echo "libcuvslam.so 基址: 0x$BASE"
  TOKENS=$(python3 - "$LOG" "$BASE" <<'PY'
import sys, re
log = open(sys.argv[1], encoding='utf-8', errors='replace').read()
base = int(sys.argv[2], 16)
# 从 maps 段里收集 libcuvslam 的连续段范围
ranges = []
for m in re.finditer(r'^([0-9a-f]+)-([0-9a-f]+) (\S+) .*libcuvslam\.so', log, re.M):
    ranges.append((int(m.group(1),16), int(m.group(2),16)))
offs = set()
for m in re.finditer(r'0x[0-9a-f]{8,}', log):
    a = int(m.group(0), 16)
    for lo, hi in ranges:
        if lo <= a < hi:
            offs.add(a - base)
            break
for o in sorted(offs):
    print(f'{o:x}')
PY
  )
else
  echo "（使用 gdb 输出的 'libcuvslam.so+0x…' 形式）"
fi

CNT=$(echo "$TOKENS" | grep -cE "[0-9a-fA-F]" || true)
echo "待翻译地址数: $CNT"
echo "=============================="
echo "$TOKENS" | while read -r off; do
  [ -z "$off" ] && continue
  line=$(addr2line -f -C -e "$SYMSO" "0x$off" 2>/dev/null | paste -sd' ' -)
  printf "0x%s  ->  %s\n" "$off" "$line"
done
echo "=============================="
echo "读法："
echo "  vio-cam 线程栈顶是 pthread_mutex_lock → 等锁（看上一层是谁=哪把锁）"
echo "  vio-cam 线程栈顶是 cudaStreamSynchronize / cudaMalloc → 等 GPU"
echo "  vio-cam 线程栈顶是 RunImuSbaInit / IMUBundlerCpuFixedVel::solve / triangulate → 同步重计算"
echo "  另一个 vio-cam（SBA 工作线程）在 solve → 后台 SBA 正在跑（交叉验证）"
