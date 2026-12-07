# 导航源码（navigation-source）

机器人导航相关源码备份，包含两个子项目：

## 目录结构

```
navigation-source/
├── Navside-9.1/   # NavSide 分段导航
└── orbbec/        # Orbbec 相机 VIO/SLAM + A* 全局规划
```

### Navside-9.1
NavSide 分段导航系统：导航主逻辑、路径分段、A* 全局规划接入、配置与测试脚本。详见 [Navside-9.1/README.md](Navside-9.1/README.md)。

### orbbec
Orbbec 相机导航：cuVSLAM 调用脚本、VIO 定位、map2d 建图与 A* 路径规划、IMU 高度对齐、可视化等。详见 [orbbec/README.md](orbbec/README.md)。

## 说明

本仓库仅包含**源代码**。以下内容因体积过大或非源码，已排除（原压缩包仍保留在本地）：

- 编译产物 / 原生库：`*.so`、`*.a`（如 cuVSLAM 的 `libcuvslam.so` 等，单个可达数百 MB）
- SLAM 运行数据：`*.rrd`、`data.mdb`（地图/VIO 记录数据库）
- 运行日志：`logs/`、`Log/`、`*.log`、`*.jsonl`
- Python 缓存：`__pycache__/`、`*.pyc`、`.venv*`
- 3D 模型资源：`Navside-9.1/asset/`（机器人/房间模型）
- 归档包：`分段导航_分析包_20260917.tar.gz` 等

完整规则见 [.gitignore](.gitignore)。
