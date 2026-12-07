# 分段任务导航系统（finally3）README

**日期**：2026-12-07
**启动命令**：

```bash
bash /home/amov/navside_real/NavSide_log/Navside-9.1/run_task_nav.sh \
  --config /home/amov/navside_real/NavSide_log/Navside-9.1/config/task_nav_finally3.yaml \
  --xyz-motion-diag
```

---

## 一、整体框架

### 进程拓扑

```
run_task_nav.sh
 └─ task_nav_scheduler.py（总调度器，NavSide-9.1/.venv_navside）
     ├─ cuVSLAM 子进程（SLAM/VIO 位姿源，cuvslam_migrate/venv）
     │    run_vio_tasknav_finally.sh --ref-map 1125 --scheduler
     │    （--xyz-motion-diag 时由 .sh 转交 imu_height_session.py 插桩会话）
     ├─ NavSide 子进程（SRU 深度推理 + 底盘控制，.venv_navside）
     │    run_nav.py --real --config nav_pathaware.yaml --show-depth
     └─ A* 规划（调度器进程内，task_nav_astar.py + map2d 模块）
```

### 数据流

- **位姿**：cuVSLAM 每帧经 UDP（127.0.0.1:8082）发给 NavSide，同时以 `[SCHED] pose=...`（10Hz）双写文件通道给调度器；
- **指令**：调度器 → NavSide 文件通道（A/segment_load/segment_gear/segment_start 等）+ 终端按键 A/S/D/F/G 最高优先级；
- **定位**：任务点停车后 `localize` → cuVSLAM 用参考地图 1125 做三级搜索锚定 → `[SCHED] anchor=ok` → 调度器规划下一段。

### 地图体系（三件套）

| 件 | 路径 | 作用 |
|---|---|---|
| SLAM 参考地图 | `cuVSLAM-main/examples/orbbec/1125/`（data.mdb） | localize 锚定 |
| 2D 规划地图 | `cuVSLAM-main/examples/maps2d/1125/v1_reviewed/` | A* 分段路径 |
| 任务选点 | `Navside-9.1/config/task_points_selected.json` | 目标点（map_id=1125） |

### 关键配置

- **task_nav_finally3.yaml**：ref_map=1125、astar.map_package、imu_init_turn（自动转向确认惯性 PnP）、visual_guard（视觉保护）、path_aware（15 点分段协议）、到达判定 0.3m/1.0s、相机串号（SLAM CPC8763000MZ / NavSide CPC8763000J0）、速度上限（NAVSIDE_VX_MAX 等）。
- **nav_pathaware.yaml**：SRU 模型（vae_orbbec_mix_ep30_deploy.onnx + nav_policy_pathaware.onnx，onnxruntime-gpu 推理）、pose_recovery（位姿短时断流自动恢复：零速等待→稳定后继续，超时须 localize）、max_position_jump_m=1.5 跳变保护、dry_run_hz=5。

---

## 二、最近一个月修改内容（2026-11 上旬 → 12-07）

### 1. 断流根因排查与修复（11-10 ~ 11-16）

- **SBA 崩溃修复**：`service_sba.h` 的 `pointObservationCount.at()` 越界崩溃 → `.find()` 跳过（TOCTOU 竞态）。
- **官方去锁复刻**：GetSlamPose 去锁（官方 commit eeeceaff）。
- **判别实验坐实根因**：travel 关 SLAM 仍断流 → 元凶是 **VIO（层 1）内部 SBA**，非 SLAM——起步 = IMU 初始化 SBA 同步跑 ~1s（纯 CPU）；途中 = VIO SBA 服务线程（阻塞点待 B0 抓栈定位）。
- **诊断工具链**：线程级 [SYS] 监控 + 线程命名、B0 抓栈（run_b0_stackdump.sh / b0_resolve.sh / run_b0_auto.sh）、监控版（断流 >500ms 自动停车+静默重定位，--drop-recover）、纯 VIO 判别实验（--travel-pure-vio）。

### 2. 三部分数据采集版（11-18）

采集/回放基础设施（`采集回放数据.sh`）：`.capture_native/` 插桩 C++ 副本 + b0_session 会话锁 + `--skip-startup-localize`；采集钩子单独编译链接为采集库，不改生产求解器。备份 `版本切换/采集版_20261118/`。

### 3. 官方 GPU 生产版（11-24，当前生产库）

接入官方 PR **#192 → #189 → #194 → #190**：共享路标单次快照、GPU 矩阵/Jacobian/求解状态、完整惯性权重与近单位旋转、**按 use_gpu 选择持久 IMUBundler（IMU 初始化 SBA 上 GPU）**。生产流程 = CPU 基础 IMU 初始化 → **GPU 初始化 SBA** → CPU 地图回写。BuildID `38c8e2cd`，14 项官方功能测试 + 固定 SBA 问题 CPU/GPU 各 3 次验证通过。

### 4. 惯性 PnP 初始化与自动转向确认（11-24 ~ 12-01，实验收敛为 --xyz-motion-diag）

- **imu_init_turn**（yaml 段 + navside/imu_turn_control.py）：每次重定位后自动原地转向确认惯性 PnP——固定 ±0.6rad/s 左右定时转（左转/停/右转递增/停，最多 5 轮），首次通过后才启动 SRU；成功后按最短方向回正（±5°）。失败轮次不回正；无惯性状态停车尝试静态/历史 IMU。
- **XYZ 位移诊断 / IMU 高度诊断**（11-25 ~ 12-01 实验周期）：`imu_height_session.py` 插桩会话（`build_imu_height_native.py` 按 production_build.json 指纹现场重编插桩库），记录视觉位移/IMU 预测/历史先验/惯性 PnP 最终位移四类对照（XYZ）与原始 IMU/预积分/初始化/惯性补偿（高度），`imu_height_report.py` 出报告。
- **visual_guard 视觉保护**（nav_guard_runtime/nav_imu_guard 原生插桩）：连续视觉 PnP 的 3D 速度/角速度门槛 + 可信 IMU 传播 + 静态/历史参数恢复；`CUVSLAM_VISUAL_GUARD` 环境变量启用。
- 实验目录留档：`版本切换/` 下 11-25 ~ 12-01 各日期实验目录（转向参数/回正容差/定时激励/角度初始化等）。

### 5. NavSide 位姿断流自动恢复（pose_recovery）

nav_pathaware.yaml 新增 pose_recovery：位姿断流时先发零速等待（≤5s），恢复数据连续有效且稳定 ≥0.6s 后自动继续原段；超时必须 localize。与调度器 path_aware 协议配套。

### 6. 地图更新与部署打包（12-01 ~ 12-07）

- 参考地图切换到 **1125**（ref_map + maps2d/1125/v1_reviewed + 选点文件同步更新）。
- **部署打包**：`版本切换/打包部署包.sh` 生成整机部署包（源码+依赖+venv+构建，两分片：`Desktop/导航部署包_20261204_103313.tar.zst.part_aa/ab`，拼接 sha256 `16cbb03a...fdb9e6`）。

---

## 三、版本管理

| 版本 | BuildID | 说明 |
|---|---|---|
| 官方GPU生产版（**当前**） | `38c8e2cd` | 官方 #190 系列接入，11-24 起 |
| 接入前版本 | `6f7deec1` | 采集版基线（符号构建） |
| 历史档 | `5f586eaf` / `90248eb8` / `d1acd126` / `0c27b5d0` | 线程命名/去锁/SBA修复/原始 |

切换脚本在 `/home/amov/cuVSLAM-finally3-1028/版本切换/`：`装官方GPU生产版.sh` / `回退官方GPU生产版.sh` / `查看官方GPU生产版.sh`（含会话锁与进程检查）。验证：`readelf -n <venv>/site-packages/cuvslam/libcuvslam.so | grep -i "build id"`。换版后重启导航生效。

---

## 四、常用操作

```bash
# 正式运行（含重定位后自动转向确认惯性 PnP）
cd /home/amov/navside_real/NavSide_log/Navside-9.1
./run_task_nav.sh --config config/task_nav_finally3.yaml --xyz-motion-diag

# 只选任务点 / 只校验（不启动相机导航）
./run_task_nav.sh --config config/task_nav_finally3.yaml --pick-only
./run_task_nav.sh --config config/task_nav_finally3.yaml --check-only

# 新地图标注一条龙（草稿→人工标注→审核打包）
cd /home/amov/cuVSLAM-finally3-1028/cuVSLAM-finally3/cuVSLAM-main/examples
./annotate_new_map.sh <地图ID> [--ground-y 0.0 --height-min 0.5 --height-max 5.0]

# 收集本次测试日志（发排查用）
bash /home/amov/cuVSLAM-finally3-1028/版本切换/收集本次测试日志.sh
```

---

## 五、已知问题与注意

1. **断流遗留**：行进段偶发 ~1s 长卡顿的根因在 VIO 内部 SBA（起步=初始化 SBA，途中的阻塞点待 B0 抓栈定位）；官方 GPU 生产版已把初始化 SBA 移到 GPU 加速。60ms 级短断流不影响任务。
2. **锚定失败**：任务点 localize 偶发失败（coarse failed），调整机器人位姿后重试；调度器要求人工 localize。
3. **GIL 冻结**：cuVSLAM 绑定不释放 GIL，track() 卡顿时监控/位姿发送会一起冻结（放大断流危害，待修）。
4. **ptrace 限制**：诊断抓栈需 diag 脚本的 `_allow_ptrace()` 声明（跨终端 gdb 附加）。
5. 换地图/换相机器必须同步改 yaml 的 ref_map / map_package / 相机串号，并重新选点。
6. 机器人本体常出现关节掉电问题 目前还在排查
