# 视觉接近、里程计推箱子

在仓库根目录运行 `bash tools/launch_vision_push.sh`，Enter 开始、空格暂停、R 重置。头部 D435i 外参按照片估算，机械臂使用 PiPER IK，底盘使用 `models/policies/2026-11-12_23-13-46_height_v5_from_v4_4700/model_14999.pt`。运行时加载同目录的 `exported/policy.onnx` 并核对源 checkpoint 的 SHA-256；如需重导出，在装有 torch、numpy 和 onnx 的环境运行 `python tools/export_height_v5.py`。不带窗口运行：`.venv/bin/python tools/vision_push.py`。

## 到位与切换

机械臂先保持收起。底盘用 RGB 分割、深度平面估计箱子正面，同时调整距离、横向位置和朝向。箱面中心在机身前方 **0.78 ± 0.025 m**、横偏小于 2.5 cm、朝向误差小于 0.04 rad，且速度指令接近零并连续保持 0.6 秒，才确认到位。接近期间图像过期、平面不可靠或里程计失效时速度指令归零；视觉恢复需要连续 3 帧可靠识别。持续失效超过 8 秒结束本轮。

确认到位时记录箱面、水平法向和可达伸臂目标。调度器停止采集 RGB-D 和运行分割，直到下次重置。机械臂向机身前方约 0.63 m 伸出，保持关节目标；检查臂已跟踪到位后底盘才开始向前。

## 推行与停止

底盘按确认时的水平法向推行，用里程计保持航向。锁臂后，根据已记录的箱面与此时的末端位置估计接触前空隙。沿推行方向的底盘位移扣除这段空隙，得到 `odom_push_stroke_m`；达到 `--distance`（默认 0.50 m）就减速并保持停止 2 秒。里程计失效、臂跟踪误差过大、机身倾斜或任务超时均会结束本轮。

`DONE` 仅表示计划行程已执行。推行中没有视觉纠偏、接触确认或箱子位移反馈，无法判断箱子是否滑偏、未接触或被其他物体挡住。仿真报告中 `evaluation_only` 单独以真值记录箱子位移、接触和倾覆，不参与控制。无窗口运行的成功退出要求行程与独立物理验收均通过。

## 仿真验证

使用 height-v5 / 14999 的默认场景：5.92 s 到位，26.74 s 完成；里程计行程 0.508 m，箱子实际前进 0.498 m，目标 0.50 m。报告为 `runtime/reports/height_v5_14999_push.json`。

以下为旧 arm_moving_clock 策略的对照记录，目标 0.50 m、箱子 1 kg：

| 场景 | 确认到位 | 最终里程计推行行程 | 箱子实际前向位移 | 结果 |
|---|---:|---:|---:|---|
| 默认正前方 | 5.20 s | 0.516 m | 0.499 m | 25.80 s 完成 |
| 横偏 10 cm、转角 8°，3–4 s 断流，14 s 后持续断流 | 7.96 s | 0.520 m | 0.503 m | 接近阶段暂停一次，28.76 s 完成 |

复现第二组：
```bash
.venv/bin/python tools/vision_push.py --box-y .10 --box-yaw 8 --seed 7 \
  --blackout 3 4 --blackout 14 80 --report runtime/reports/vision_arrival_offset_dropout.json
```

JSON 中 `arrival` 记录最后确认的观测，`planned_clearance_m` 为预计空隙，`base_travel_m` 为底盘推行总位移；JSONL 保存速度与关节目标。阶段图及最终诊断图只记录视觉接近阶段，最后一张是关闭相机前的观测。

## 真机/ROS 接入的数据契约

`RGBDFrame` 是仿真、真实相机和离线回放共用的数据格式，感知代码不依赖 MuJoCo 对象：

- `rgb`：H×W×3，uint8，RGB 通道顺序，已校正。
- `depth_m`：与 RGB 对齐的 H×W 光学 Z 深度，单位米，缺失为 NaN。
- `intrinsics`：上述已校正 RGB 网格的内参和 frame_id。
- `T_base_color`：color optical → base。
- `timestamp/depth_timestamp`：同一时钟域，RGB/深度/机器人 pose 之间偏差须 ≤20 ms。
- `pose`：拍摄时刻 `T_world_base`、位置不确定度与可靠标志。

真实数据适配入口为 `frame_from_registered(...)`。ROS 中的 BGR 图像需先转换成 RGB；uint16 深度传实际 `depth_unit_m`（常见为 0.001，但以设备为准）。若未对齐，可调用 `register_depth(depth_m,k_depth,k_color,T_color_depth)`，该函数采用最近表面 Z-buffer 并保留空洞，不插值伪造深度。

当前提供的是可测试的数组接口和回放接口，未连接实际 D435i、ROS 节点或硬件执行器。实机侧应把相机/ROS 数据和 EKF/VIO 位姿转成上述帧，再复用 `BoxPerception`；本体命令发送仍需接现有真机生命周期接口。

视觉接近的各阶段保存一帧 `.npz`（不使用 pickle），便于后续将实机帧送入同一条感知链。同名报告再次运行或 GUI 重置时，原 `_frames/` 目录自动改名归档为 `_frames_archive_<时间戳>/`，避免混入上一轮的阶段图像；JSON/JSONL 报告则覆盖为本轮结果。

```bash
.venv/bin/python tools/vision_push.py \
  --replay-frame runtime/reports/vision_push_frames/000.00_LOCATE.npz \
  --report runtime/reports/replayed_frame.json
```

输出 JSON 为估计结果，PNG 左侧是 RGB/黄色分割轮廓/绿色可推动区域，右侧为配准深度（黑色为缺失）。


前向相机仍使用临时内参；安装估计、数据采集和实机参数替换见 [D435i 标定说明](d435i_calibration.md)。
