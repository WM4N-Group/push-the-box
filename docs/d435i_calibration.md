# D435i 安装位置估计与内参标定操作说明

适用项目：Go2 + PiPER 无标记 RGB-D 推箱子。更新日期：2026-11-17。

本文分为安装位置估计、实机参数导出、RGB 棋盘格标定、深度检查与项目接入。棋盘格只用于离线标定，推箱子运行时不需要给箱子贴标记。

## 1. 本次照片估计及已修改的参数

输入照片位于工作区 `d435i/相机安装正面图.png` 和 `d435i/相机安装侧面图.png`，即仓库同级目录；这些图片目前不是仓库资产。

正面图显示支架与机身中心线接近重合。侧面图显示相机在头部顶部，前表面接近头部最前端，光轴近似水平、略向上。照片没有标尺，也不是经过标定的正交视图，不能从透视照片恢复精确六自由度外参，更不能由外壳照片求出内参。

估算使用当前仓库模型作为尺寸基准：

- `third_party/locomotion_policy/deploy/mujoco/models/go2_piper_standard.xml` 中，前髋关节的 x 为 **0.1934 m**，`base` 坐标 x 向前、y 向左、z 向上。
- 头部/机身网格 `go2/assets/base_*.obj` 的最前端约为 **x=0.332 m**，外壳顶部最高约为 **z=0.089 m**。这些是模型局部坐标，不是离地高度。
- 照片中的镜头高度高于前部顶壳约数厘米，前表面略后于鼻端，据此采用 **x=0.32 m、z=0.12 m**。正面图仅支持“外壳居中”，不支持精确辨识 RGB 光心的左右偏移。

已更新 `camera/config/d435i_sim.json`：

| 参数 | 当前照片估计 | 工程估计误差范围 |
|---|---:|---:|
| x，前向 | 0.320 m | ±0.025 m |
| y，左向 | 0.000 m | ±0.040 m |
| z，上向 | 0.120 m | ±0.025 m |
| roll | 0° | ±5° |
| pitch | -5° | ±8° |
| yaw | 0° | ±5° |

`mount.rpy_deg` 采用 `Rz(yaw) Ry(pitch) Rx(roll)`，旋转的是 x 前、y 左、z 上的 camera_link。因此 **负 pitch 表示向上仰**。代码随后转换到 x 右、y 下、z 前的 optical 坐标。初始 `base` 高度为 0.32 m 时，相机名义离地高度约 0.44 m；机器人站稳后以实际姿态变换为准。

上述误差范围是工程估计，不是统计置信区间。`mount.xyz_m` 在代码中代表 **RGB 光心**，目前用外壳中心近似，所以 y 误差特意保留到 ±4 cm。不能把红外投射器误认作 RGB 镜头，也不能把外壳中心当成已经量准的光心。后续应以实测 `T_base_color` 替换。

配置状态为 `PHOTO_ESTIMATED_EXTRINSICS_INTRINSICS_UNCALIBRATED`。本次只更新安装位置与姿态；640×480 的临时内参、depth→color 变换和噪声参数仍未标定。照片估计不改变它们。

如配置中以后添加了顶层 `T_base_color`，它会覆盖 `mount`。修改位置却看不到变化时，首先检查这个覆盖项。

旧全程视觉方案在 **9.20 s** 伸臂时发生遮挡，**17.20 s** 视觉超时；历史报告为 `runtime/reports/vision_photo_mount.json`。当前方案保持相同安装位置，视觉仅用于伸臂前的接近与到位确认，随后按里程计推行，详见 [视觉接近推箱子](vision_push.md)。

## 2. 分清需要标定/读取的量

| 量 | 获取方法 | 在项目中的用途 |
|---|---|---|
| RGB 的 K、畸变 D | 先读本机出厂参数，再做棋盘格验证/标定 | 图像去畸变、彩色像素反投影 |
| depth 的 K | 读取实际深度流的 SDK profile；必要时设备专用校准 | 原生深度反投影 |
| depth→color 的 R、t | 读取本台设备出厂外参，或专门做双相机联合标定 | 深度对齐到彩色 |
| depth scale | SDK `get_depth_scale()`，另做实测距离检查 | 原始整数深度转米 |
| base→camera 外参 | 尺量/基座标定/手眼方法 | 箱子坐标变换到机器人坐标 |
| 相机与机器人时间关系 | 同步时间源及延迟测量 | 图像时刻的位姿补偿 |

**RGB 棋盘格标定不会自动标定深度尺度、双目基线、安装外参或时间偏差。** D435i 的深度来自双目红外模组，不要在伪彩深度图上运行普通 RGB 棋盘格标定后，把结果写入设备深度参数。

先导出本台设备的出厂参数并验证。如果出厂 RGB 参数在实际工作分辨率下表现良好，可以继续使用；不必为了“有一次自标定”而覆盖更准确的出厂结果。本文默认不向相机 EEPROM 写入任何参数。

## 3. 准备设备和标定板

建议在连接 D435i 的 Ubuntu 工作站操作；Jetson 使用与系统、SDK 匹配的 pyrealsense2。若该平台没有 pip wheel，使用已安装的 librealsense Python 绑定，不要假设更换 Python 版本就能解决。

1. 用稳定的 USB 3 数据线直连相机。在 RealSense Viewer 中确认相机序列号、固件版本、USB 连接方式，以及实际可用的视频流组合。关闭其他占用相机的程序。
2. 相机固定在最终支架上，机器人静置；用手移动标定板，不需要启动底盘或机械臂控制。先让图像稳定运行约 10 分钟，避免热漂移阶段采样。
3. 使用 **9×6 个内角点、每格边长 25.00 mm** 的黑白棋盘格，即 **10×7 个方格**，图案外廓 250×175 mm；加白边后贴在平整、硬质板上。打印时关闭“适应页面”，按 100% 原尺寸输出。
4. 用尺测连续 8 格长度，除以 8 得到实际格长；横纵两个方向分别测量。若明显不同，重新打印或制作标定板。格长输入单位为米，例如 `0.025`，不要误填为 `25`。
5. 使用均匀漫射照明，避免反光、运动模糊和弯曲纸张。角点附近不能过曝。RGB 曝光/白平衡稳定后，可在 Viewer 中记录最终工作设置；若固定曝光，确认所有姿态都清晰。
6. 校准使用最终工作分辨率。本例为 RGB 640×480@30、depth 640×480@30。若设备不支持该组合，先选支持的实际组合，再同时修改采集脚本、配置和记录；不要将另一种裁切模式的内参直接缩放套用。

使用独立的标定环境，避免与仿真环境的 `opencv-python-headless` 冲突：

```bash
# 在连接相机的电脑上，进入本项目根目录
python3 -m venv .venv-calibration
source .venv-calibration/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy opencv-python pyrealsense2
mkdir -p runtime/calibration/d435i_session
python -m pip freeze > runtime/calibration/d435i_session/python_packages.txt
```

采集需要带 GUI 的 `opencv-python`。若在无桌面机器远程操作，改用本地桌面采集或 ROS 可视化，不要在同一环境叠装 headless 与 GUI 两套 OpenCV。`.venv-calibration/` 只保存在本机。

## 4. 导出出厂参数，并采集原始 RGB 图像

将下面内容保存为 `runtime/calibration/capture_d435i.py`，在仓库根目录执行。脚本使用设备实际启动后的 profile 获取参数；不会把名义 FOV 当成标定内参。

```python
from pathlib import Path
import json
import time
import cv2
import numpy as np
import pyrealsense2 as rs

OUT = Path('runtime/calibration/d435i_session')
OUT.mkdir(parents=True, exist_ok=True)
# 避免在已有会话中混合设备/分辨率。第二次采集时换一个 OUT 目录。
if (OUT / 'factory.json').exists():
    raise RuntimeError('会话已存在，请更换 OUT 目录，不要覆盖历史采集')
W, H, FPS = 640, 480, 30
BOARD = (9, 6)  # 内角点列数、行数
pipe = rs.pipeline()
cfg = rs.config()
# 多台相机时取消下一行注释，填入实际序列号：
# cfg.enable_device('YOUR_SERIAL_NUMBER')
cfg.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
profile = pipe.start(cfg)

def intrinsics_dict(stream):
    k = stream.get_intrinsics()
    return dict(width=k.width, height=k.height, fx=k.fx, fy=k.fy,
                cx=k.ppx, cy=k.ppy, distortion_model=str(k.model),
                coeffs=list(k.coeffs), fps=stream.fps())

try:
    color = profile.get_stream(rs.stream.color).as_video_stream_profile()
    depth = profile.get_stream(rs.stream.depth).as_video_stream_profile()
    ext = depth.get_extrinsics_to(color)  # depth optical -> color optical
    # 用 SDK 变换原点及基向量，避免 rotation 数组行/列主序混淆。
    origin = np.asarray(rs.rs2_transform_point_to_point(ext, [0., 0., 0.]))
    R = np.column_stack([
        np.asarray(rs.rs2_transform_point_to_point(ext, axis)) - origin
        for axis in np.eye(3).tolist()
    ])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, origin
    device = profile.get_device()
    metadata = dict(
        serial=device.get_info(rs.camera_info.serial_number),
        firmware=device.get_info(rs.camera_info.firmware_version),
        color=intrinsics_dict(color), depth=intrinsics_dict(depth),
        T_color_depth=T.tolist(),
        depth_unit_m=device.first_depth_sensor().get_depth_scale(),
        capture_format='raw BGR PNG; no align, resize, crop or undistortion',
        captured_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    (OUT / 'factory.json').write_text(json.dumps(metadata, indent=2))
    for _ in range(60):
        pipe.wait_for_frames()  # 只是曝光预热；此前仍建议设备预热约 10 分钟
    index = 0
    print('SPACE: 保存检测成功的原始 RGB；Q: 退出。移动板后先停稳。')
    while True:
        frames = pipe.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue
        raw = np.asanyarray(color_frame.get_data()).copy()
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCornersSB(gray, BOARD)
        preview = raw.copy()
        if found:
            cv2.drawChessboardCorners(preview, BOARD, corners, found)
        cv2.putText(preview, f'saved={index}, detected={found}', (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2)
        cv2.imshow('D435i calibration', preview)
        key = cv2.waitKey(1) & 0xff
        if key == ord('q'):
            break
        if key == 32 and found:
            filename = f'color_{index:03d}.png'
            if not cv2.imwrite(str(OUT / filename), raw):
                raise RuntimeError('图像保存失败')
            with (OUT / 'frames.jsonl').open('a') as f:
                f.write(json.dumps(dict(file=filename,
                    timestamp_ms=color_frame.get_timestamp(),
                    timestamp_domain=str(color_frame.get_frame_timestamp_domain()))) + '\n')
            index += 1
finally:
    pipe.stop()
    cv2.destroyAllWindows()
```

运行：

```bash
python runtime/calibration/capture_d435i.py
```

图上绘制的角点只显示在预览中，保存的是未叠加文字/角点、未去畸变的原始 RGB PNG。

### 如何拍足够好的数据

建议保存 50–70 张独立姿态，不要按住空格重复存几乎相同的图像：

- 距离可从约 0.35–1.0 m 选择，以整块内角点网格完整、清晰可见为准。近距离覆盖大部分画幅，远距离补充尺度变化，避免角点小到只有几像素。
- 把板依次移到中心、左/右、上/下、四角，覆盖镜头边缘。板的外缘可以靠近图边，但本方案要求全部内角点可见。
- 保留部分正对图像，再采左右偏转、上下俯仰约 15°、30°、45°，以及少量面内旋转。不能全部平行正对镜头，否则焦距与距离容易耦合。
- 每换姿态停稳后再保存。删去模糊、反光、角点错检、板弯曲或遮挡的样本，并重新补拍相应区域。
- 留出约 20% 的不同姿态做验证，不参与内参拟合。下方脚本每五张留一张，因此采集时要交替改变位置/距离，而不是按类别连续重复。

## 5. 离线拟合 RGB 内参并检查误差

将下面保存为 `runtime/calibration/fit_rgb.py`。它拟合标准 Brown-Conrady 五参数模型：`k1,k2,p1,p2,k3`；不要直接将 SDK 中任意 distortion 枚举的系数当作这个模型。这里使用原始 RGB 角点独立拟合，没有从 SDK 拷贝畸变系数。

```python
from pathlib import Path
import json
import cv2
import numpy as np

ROOT = Path('runtime/calibration/d435i_session')
BOARD, SQUARE_M = (9, 6), 0.025  # 改成实测格长
obj = np.zeros((BOARD[0] * BOARD[1], 3), np.float32)
obj[:, :2] = np.mgrid[0:BOARD[0], 0:BOARD[1]].T.reshape(-1, 2) * SQUARE_M
samples = []
size = None
for file in sorted(ROOT.glob('color_*.png')):
    gray = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise RuntimeError(f'无法读取 {file}')
    this_size = (gray.shape[1], gray.shape[0])
    if size is not None and size != this_size:
        raise ValueError('不能混合不同尺寸图像')
    size = this_size
    ok, corners = cv2.findChessboardCornersSB(
        gray, BOARD, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if ok:
        samples.append((file, corners.astype(np.float32)))
    else:
        print('未检测到完整角点，排除：', file.name)
train = [s for i, s in enumerate(samples) if i % 5 != 0]
valid = [s for i, s in enumerate(samples) if i % 5 == 0]
if len(train) < 30 or len(valid) < 8:
    raise ValueError('至少需要 30 张训练图和 8 张留出图，建议多采一些')
rms, K, D, rvecs, tvecs = cv2.calibrateCamera(
    [obj.copy() for _ in train], [s[1] for s in train], size, None, None)

def point_rms(image_points, rvec, tvec):
    projected, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
    # sqrt(mean(dx^2 + dy^2))，单位像素
    return float(np.sqrt(np.mean(np.sum((projected - image_points) ** 2, axis=2))))

train_errors = [dict(file=s[0].name, rms_px=point_rms(s[1], r, t))
                for s, r, t in zip(train, rvecs, tvecs)]
valid_errors = []
for file, corners in valid:
    ok, r, t = cv2.solvePnP(obj, corners, K, D)
    if not ok:
        raise RuntimeError(f'验证图姿态求解失败：{file}')
    valid_errors.append(dict(file=file.name, rms_px=point_rms(corners, r, t)))
# 输出尺寸不变且不裁切；ROI 只是元数据。
Krect, roi = cv2.getOptimalNewCameraMatrix(K, D, size, 0, size)
result = dict(model='opencv_brown_conrady_5', width=size[0], height=size[1],
              board_inner_corners=list(BOARD), square_m=SQUARE_M,
              raw_K=K.tolist(), raw_D=D.reshape(-1).tolist(),
              rectified_K=Krect.tolist(), valid_roi=list(map(int, roi)),
              training_rms_px=float(rms), training=train_errors, validation=valid_errors)
(ROOT / 'rgb_calibration.json').write_text(json.dumps(result, indent=2))
mapx, mapy = cv2.initUndistortRectifyMap(K, D, np.eye(3), Krect, size, cv2.CV_32FC1)
np.savez_compressed(ROOT / 'rgb_rectify_maps.npz', mapx=mapx, mapy=mapy)
preview = cv2.imread(str(valid[0][0]))
cv2.imwrite(str(ROOT / 'undistorted_preview.png'),
            cv2.remap(preview, mapx, mapy, cv2.INTER_LINEAR))
print('raw K:\n', K, '\nD:', D.reshape(-1), '\nrectified K:\n', Krect)
print('训练 RMS:', rms)
print('验证中位数/最大 RMS:', np.median([e['rms_px'] for e in valid_errors]),
      max(e['rms_px'] for e in valid_errors))
print('逐帧误差、图像名单、格长与内参已写入 rgb_calibration.json')
```

运行：

```bash
python runtime/calibration/fit_rgb.py
```

验收建议（工程起点，不是设备精度保证）：

1. 640×480 清晰数据的训练 RMS 优先争取 ≤0.5 px；留出图中位数 ≤0.7 px、最大值 ≤1.0 px。超过时先逐帧检查数据质量和边缘覆盖，不要仅删除高误差帧把分数“刷低”。
2. 查看 `undistorted_preview.png` 及多张边缘姿态：直线应保持直，边缘没有异常拉伸；焦距为正、主点落在合理区域。不要强制 fx=fy 或主点恰好等于图像中心。
3. 重新独立采集一组，比较 K 与边缘投影结果。fx/fy 变化明显（例如超过约 1–2%）时，优先增加倾斜姿态、检查板的平整度和裁切/分辨率设置。
4. 留出验证仍用每帧的棋盘角点求姿态，只是内参未用这些图拟合；这个像素误差不能证明深度具有毫米级绝对精度。
5. 保存原始图、出厂参数、自标定 JSON、软件版本、板格长、相机序列号、日期、分辨率/帧率及曝光设置。不要只保存四个 K 数字。

若仅使用出厂标定，应先确认 SDK distortion model 的含义，用相应的 librealsense 投影/反投影或正确的去畸变实现；`modified_brown_conrady`、`inverse_brown_conrady` 等不可不加判断地当作 OpenCV 的普通五参数畸变。已经去畸变的图像不要再去一次。

## 6. 深度内参、尺度与 RGB-D 配准检查

原生 depth profile 的 K 与 RGB K **分别读取**。对于设备输出的已校正深度，用其对应的投影内参；检查 SDK 返回的 distortion model/coeffs，确认是可直接针孔反投影的网格。如果不是，不要在配置中简单标记 `rectified`：先使用 SDK 支持的校正/反投影，再输出一致的校正深度网格。

深度检查建议：

1. 将一块较大的哑光平板固定在相机前方，分别测 0.3、0.5、0.8、1.0、1.5 m，覆盖实际推箱工作区。距离基准应是深度光学参考面；卷尺量到外壳前表面时，要把这个固定偏移单独记录。
2. 每个距离保存约 100–300 帧原始 Z16 深度，在中央平面 ROI 排除边缘与零值，用 `depth_scale` 转米，统计中位数偏差、标准差及缺失率。测量沿光轴的 Z，不要把斜距和 Z 混为一谈。
3. 增加倾斜平面测试，对反投影点云拟合平面，观察系统性弯曲、倾斜误差和边缘异常。RGB 轮廓与配准深度边缘在多个距离处都应相符；单个距离对齐不足以证明外参正确。
4. 固定偏差、比例误差和随距离增大的噪声应分别记录，不要为某一个距离拟合一个随意的 `depth_scale`。当前仿真模型 `sigma0 + sigma_z2*z²` 和缺失比例可据这些测量辨识。
5. 确认深度异常后再按 Intel 官方 D400 校准工具流程处理，先备份出厂校准；普通 OpenCV RGB 标定不替代双目/深度设备校准。

两种 RGB-D 管线必须选定一种并保持一致：

- **出厂管线**：SDK `rs.align(rs.stream.color)` 使用出厂内外参。读取对齐后输出网格的参数，并处理目标 RGB 网格的畸变。不要认为调用 align 就自动完成了 RGB 去畸变，也不要盲用原生 depth 的 K 去解释对齐后深度。
- **自标定 RGB 管线（本项目建议接法）**：保留原生已校正深度及其 K，用本次 RGB 的 `K,D,Krect` 对 RGB 做 `cv2.remap`；再用原生 depth K、`T_color_depth`、**Krect** 调用项目 `register_depth`，直接将深度投到去畸变后的 RGB 网格。无效深度保留 NaN。

自标定 RGB 改变了投影模型，因此不要把 SDK 按旧出厂 RGB K 对齐的深度，直接搭配新的 Krect。单独重映射 RGB 而不重新配准深度会产生错位。如果 RGB 与 depth 的成像外参本身不准，需要单独联合标定；本流程的 RGB 单目标定不会修复它。

## 7. 将结果写入本项目

先复制配置到新文件，保留照片估计和历史结果可追溯：

```bash
cp camera/config/d435i_sim.json camera/config/d435i_calibrated.json
```

按 `rgb_calibration.json`、`factory.json` 更新新配置：

- `color.width/height` 填实际校正输出大小；fx、fy、cx、cy 取 `rectified_K[0,0]`、`[1,1]`、`[0,2]`、`[1,2]`，`distortion_model` 为 `rectified`。
- `depth` 填原生、已校正的深度网格内参和实际分辨率，不能复制 RGB 参数。
- `T_color_depth` 填导出的 4×4 optical→optical 变换，方向为 **depth 到 color**，平移单位米。此处 RGB 去畸变仅改变 K、没有旋转坐标轴，因此该几何变换仍适用。
- `depth_model.unit_m` 填本机 SDK 的 `depth_unit_m`；噪声/缺失系数没有实测时继续注明 provisional，不能因为 K 已标定就声称噪声也已标定。
- `fps` 填选定视频流帧率；`perception_hz` 不超过它。
- `calibration_status` 可设为 `RGB_CALIBRATED_DEPTH_FACTORY_MOUNT_PHOTO_ESTIMATED`。仅标定 RGB 后不应写成全系统已标定。
- 把序列号、时间、分辨率、原始文件位置和误差摘要记录在 `notes` 或单独元数据文件。

真实接入时，`RGBDFrame` 需要 **RGB 顺序 uint8**；上述 OpenCV 采集是 BGR，须用 `cv2.cvtColor(image, cv2.COLOR_BGR2RGB)` 转换。`depth_m` 为已配准的光学 Z 米值，形状与 RGB 相同；不要再次乘已经转换过的尺度。RGB、depth 和机器人位姿必须处于同一时间域，适配器要求相差不超过 20 ms。

ROS 2 用户也可记录 `sensor_msgs/CameraInfo`：先 `ros2 topic list` 查实际命名，再用 `ros2 topic echo --once <实际的 camera_info 话题>` 保存。原始图像通常对应 K、D；校正图像对应 P 左上 3×3。检查图像和 CameraInfo 的分辨率、frame_id、时间戳与管线是否一致。SDK 毫秒时间戳不能直接与 ROS/系统秒时间戳相减；需要明确同步转换。

验证新配置：

```bash
# 回到仿真环境，在仓库根目录执行
.venv/bin/python tools/vision_push.py --camera-config camera/config/d435i_calibrated.json --validate-camera
.venv/bin/python tools/vision_push.py --camera-config camera/config/d435i_calibrated.json --probe \
  --report runtime/reports/calibrated_probe.json
bash tools/launch_vision_push.sh --camera-config camera/config/d435i_calibrated.json
```

`--validate-camera` 检查渲染与配置的投影一致性，不能证明输入的实机标定数值准确。`--probe` 只检查初始视野；还需检查整个视觉接近阶段直到确认到位。当前流程在伸臂前关闭视觉，之后的遮挡不会触发视觉暂停。

## 8. 后续把照片估计升级为实测安装外参

先尺量 RGB 光心相对机器人 `base` 的大致平移，并确认模型 `base` 与机器人状态估计使用的基座坐标一致。若用已知基座坐标下的标定板，测得 `T_base_board`，OpenCV `solvePnP` 给出的是 `T_color_board`，则：

```text
T_base_color = T_base_board × inverse(T_color_board)
```

板的位置、尺寸和姿态必须在基座坐标中可靠测得。拍多个位置/朝向交叉验证，不能把对同一未知位置的板做 solvePnP 当作完整外参标定。最终将测得的 4×4 `T_base_color` 写入配置，代替照片 `mount`；外参误差会直接影响视觉推动距离和 IK 对准。

## 9. 常见问题

| 现象 | 优先排查 |
|---|---|
| 角点总是检测不到 | 9×6 是内角点而非方格数；模糊、反光、网格不完整、距离太远 |
| 中心准确、边缘偏差大 | 边缘样本不足，畸变模型不匹配，去畸变重复执行 |
| 训练误差小、验证误差大 | 重复姿态过多、标定板翘曲、缺少俯仰/偏转样本 |
| RGB 与深度整体平移 | depth→color 方向/单位错误，光心与外壳中心混淆 |
| 对齐随距离变化 | RGB/深度焦距或外参错误，混用出厂 align 与自标定 K |
| 图像分辨率改变后不准 | profile/裁切变化；重新读取该模式参数并验证 |
| 估计箱子已移动，实物没动 | 机器人里程计漂移、时间不同步、相机安装外参错误 |
| 伸臂后识别丢失 | 相机被臂/夹爪遮挡；先检查可见性，保留暂停保护 |

参考资料：

- [librealsense 投影、坐标系与畸变说明](https://github.com/IntelRealSense/librealsense/blob/master/doc/projection.md)
- [librealsense Python 示例](https://github.com/IntelRealSense/librealsense/tree/master/wrappers/python/examples)
- [OpenCV 相机标定教程](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html)
- [RealSense ROS 驱动](https://github.com/IntelRealSense/realsense-ros)
