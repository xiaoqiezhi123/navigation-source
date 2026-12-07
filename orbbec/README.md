# Tutorial: Running PyCuVSLAM Visual Odometry on Orbbec Stereo Camera

This tutorial demonstrates how to perform live PyCuVSLAM tracking using stereo images and depth data from a Orbbec stereo
camera

> **Notes:**
> * These scripts have been developed and validated on the Orbbec 335L stereo camera.
> * Some Orbbec camera models, such as the Orbbec 336, use a rolling shutter RGB sensor. Rolling shutters may lead to poor visual feature tracking in PyCuVSLAM. For best results, choose a camera with a global shutter sensor.

## Setting Up the cuVSLAM Environment

Refer to the [Installation Guide](../README.md#prerequisites) for instructions on installing and configuring all required dependencies

## Setting Up OrbbecSDK

Install the [OrbbecSDK V2 Python wrapper](https://orbbec.github.io/pyorbbecsdk/source/2_installation/install_the_package.html#online-installation) following the official documentation.

> **Note:** Ensure that all system dependencies and udev rules are configured according to the [Orbbec official guide](https://github.com/orbbec/OrbbecSDK#environment-setup).

## Running Stereo Visual Odometry

To start stereo visual odometry, run:

```bash
python3 run_stereo.py
```

After starting, you should see a visualization similar to the following:
![Visualization Example](../assets/tutorial_orbbec_stereo.gif)

## Running Monocular-Depth Visual Odometry

Monocular-Depth Visual Odometry requires pixel-to-pixel correspondence between camera and depth images. For Orbbec cameras, please ensure depth images are aligned with the RGB camera.

We recommend enabling the Orbbec infrared emitter for improved depth image quality. Note that when the emitter is enabled, infrared images from stereo cameras will contain artificial features from the emitter pattern. Therefore, avoid using infrared images for visual tracking in this mode. Instead, use the RGB camera as your visual data source.

To run monocular-depth visual odometry, execute:

```bash
python3 run_rgbd.py
```

You should see the following rerun visualization, displaying the camera trajectory along with the input RGB and depth images:

![Visualization Example](../assets/tutorial_orbbec_rgbd.gif)

> **Note**: Mono-Depth mode in PyCuVSLAM requires significantly more computational resources due to dense feature processing in the pipeline. For more details on recommended operational modes and resolutions for Jetson devices, refer to the [Hardware Scalability section](https://arxiv.org/html/2506.04359v3#A1.F13) of the PyCuVSLAM technical report.

## 当前项目：键盘遥控路径的数据采集（2026-11-18）

入口只启动 cuVSLAM 与采集器。底盘请在另一个终端启动并键盘遥控；入口不启动任务导航调度器、SRU 或底盘控制，不发送 UDP 位姿，也不启用自动断流停车重定位。

默认沿用现版本：参考地图 `1103-2`，相机 `CPC8763000MZ`；起点自动重定位，定位使用 848×480@15，结束后切回行进 640×400@30 并新建行进 tracker。普通行进 SLAM 仍开启。关闭 gdb 和 Rerun，减小采集干扰；`--viz` 可以开启 Rerun。

启动：

```bash
bash /home/amov/cuVSLAM-finally3-1028/版本切换/采集回放数据.sh
```

开始时保持静止，等起点定位成功并切回行进，再在另一个终端用键盘走实际路线。建议覆盖直行、转弯、停止和再次起步。在一个任务点先用键盘停车，再到采集终端输入 `localize`；等定位完成、切回行进后继续遥控，以录到新 tracker 的再次初始化。定位失败时可调整位置后再次 `localize`；`cancel` 可取消定位。`pause`、`resume` 只管理采集流程，不会控制底盘。

如需先连续采集行进 VIO，暂不执行启动定位：

```bash
bash /home/amov/cuVSLAM-finally3-1028/版本切换/采集回放数据.sh --skip-startup-localize
```

该参数不会关闭行进 SLAM；仍可随后输入 `localize`。只有显式增加 `--travel-pure-vio` 才关闭行进 SLAM。地图可用 `--ref-map 地图名` 修改；相机可用 `--serial 串号` 修改；输出位置可用 `--output-root /绝对路径` 修改。

结束时先用键盘停车，再在采集终端输入 `quit`。等待“本轮清理完成”，期间会关闭原始数据文件、清理本轮进程，并用虚拟回放设备离线核验文件。不会再次连接物理相机。Ctrl+C 也走清理流程。入口只清理带本轮令牌的子进程，不会终止另一个终端的键盘控制程序。

每轮使用独立目录，默认位于：

```text
~/Desktop/测试日志/cuvslam_capture_日期_时间_随机标识/
  run.json                     # 启动参数、地图身份、原库/采集库 BuildID、退出状态
  device.json / settings.json   # 实际设备与算法配置
  raw/
    segment_*.bag              # Orbbec SDK 原始左右 IR、加速度、角速度
    calibration_*.json         # 每段实际图像标定
  tracker_inputs/
    calls.jsonl                # 实际 IMU 注册、track/定位调用与帧索引
    images_*.bin               # tracker 实际输入图像，无损分块保存
  events.jsonl                 # 切流、tracker 代次、操作命令及流程事件
  tracker_*.json               # 每个 tracker 的 rig 与阶段
  sba/
    init_*.json                # 初始化 SBA 原始优化问题、求解结果及原始 IMU/预积分
    status.json                # 应采数量、写入数量与错误数
  diagnostics/                 # 墙钟/线程 CPU、锁/CUDA 探针及诊断日志
  reference_map/data.mdb       # 本轮参考地图副本（如果存在）
  sources/                     # 本轮源码及构建身份
  采集检查.txt / 采集检查.json
```

原始 `.bag` 是 Orbbec SDK 格式。IR 切换分辨率时分段保存，并尝试在切流间隔继续记录 IMU；实际覆盖以退出后的 bag 核验结果为准。tracker 输入额外保存当前程序实际配对的 IMU 和调用顺序，不用原始流的重新配对代替原行为。SBA 快照保存完整观测、状态、权重、标定、偏置、预积分与重积分所需 IMU，便于后续对照 CPU/GPU 求解。

先查看 `采集检查.txt`。只有左右 IR、两类 IMU 的文件回放、tracker 图像校验/调用顺序、SBA 快照及帧关联都通过，才报告“三部分完整性：通过”。没有触发初始化时，会明确提示没有 SBA 快照，此轮不足以验证初始化修复。原始流中存在的时间戳空洞会记录在 JSON 报告中；文件可读且传感器齐全不等于证明硬件从未丢帧。核验时使用 8 倍速 SDK 回放，传感器帧数是回放观测值。

重新离线核验已有目录：

```bash
bash /home/amov/cuVSLAM-finally3-1028/版本切换/采集回放数据.sh --check /完整的采集目录
```

`--check` 只做数据完整性检查，尚不是算法修复版本的对照回放。采集目录已经包含本轮诊断日志，无需再运行旧的“收集本次测试日志.sh”来收集这一轮。

首次运行会复用与原安装库匹配的 `build_sym` 缓存，仅编译初始化采集钩子并重新链接独立库。输出在本目录 `.capture_native/`，不覆盖已安装的 `libcuvslam.so`，不更改求解器或迭代设置。可先执行 `采集回放数据.sh --prepare` 只准备库，不打开相机。缓存与安装库不匹配时会停止，不会静默换用另一版本。

采集会增加存盘与快照复制开销：记录中保留输入复制和快照复制耗时，分析时应区分。行进双目 Y8 的原始像素约 15.4 MB/s，另存 tracker 输入后总体更大；建议先采 2～3 分钟。启动要求至少 8 GiB 空间，运行中不足 1 GiB 时正常结束。不要在同一设备上并行打开独立录制示例或另一个 cuVSLAM 入口。

首次真实采集需验证本机 SDK 对双 Pipeline 和切流的录制支持；无相机自动测试不能代替这一项。检查失败会保留数据并报告原因，不会将不完整数据标成成功。

无相机验证：17 项测试连续三轮通过，包含 native 快照、数据校验、Ctrl+C、正常退出后立即重启、启动失败清理，以及不会清理外部键盘控制进程。真实设备录制与切流覆盖仍以首轮采集报告为准。
