# Planar Marker Pose Estimation

[中文说明](#中文说明)

Estimate an object-to-camera pose from four points on a planar marker. The detector finds dark shapes in a yellow region and matches their image centers to the marker model. A pose is drawn only when the detected points yield an accepted solution.

![Example of four numbered marker correspondences](other_vision/detect_quad_from_hex_combo/results/first_frame_detected_20251218_213723.png)

## Run the demo

Use the installation from the [quickstart](../README.md#quickstart). From the repository root, run the composite-marker demo on the bundled clip.

```bash
python -m structured_vision pose --snapshot outputs/pose.png
```

The annotated video is written to `outputs/pose.mp4`. The optional snapshot saves the first frame with an accepted pose. Use `--preview` with the desktop installation to see the video in a window.

| Target | Marker geometry and point ordering | Example profile |
| --- | --- | --- |
| `composite` (default) | One solid square at the lower right in the reference view and three L-shaped marks. The solid square anchors the correspondence. | [composite.json](../structured_vision/profiles/composite.json) |
| `squares` | Four square marks. The initial ordering is based on their positions in the image and maintained while tracking. A symmetric target leaves the initial orientation ambiguous by quarter turns. | [squares.json](../structured_vision/profiles/squares.json) |

Both modes track the same four centers in the bundled clip and use the same nominal square model. The composite mode uses a distinctive corner to fix the orientation. When the observed marker shape changes little, the tracker rejects a distant rotation candidate and skips the axes if no continuous pose meets the reprojection limit.

[Composite-marker video](https://github.com/Graycia424/opencv-structured-object-detection/releases/latest/download/pose.mp4) · [Square-marker video](https://github.com/Graycia424/opencv-structured-object-detection/releases/latest/download/squares.mp4)

### Use your own calibration

```bash
python -m structured_vision pose --target squares --input path/to/clip.mp4 --calibration path/to/calibration.json --output outputs/squares.mp4
```

The calibration JSON has five fields.

| Field | Value |
| --- | --- |
| `image_size` | Calibration image size as `[width, height]` in pixels |
| `camera_matrix` | 3 × 3 intrinsic matrix calibrated at that image size |
| `distortion` | OpenCV lens distortion coefficients in calibration order |
| `object_points` | Four measured `[x, y, z]` triplets for the marker centers, ordered top left, top right, bottom right, bottom left in the reference view |
| `axis_length` | Length of the drawn axes, in the same units as the object points |

The bundled profiles approximate the original demo setup. For physical measurements, use independently calibrated intrinsics and physically measured marker centers. Blur, occlusion or poor contrast can make the four points unavailable. Reprojection error measures agreement with the detected points in the image.

## 中文说明

本模块在黄色区域内检测四个深色标记，建立图像中心点与平面模型的对应关系，再估计目标到相机坐标系的位姿。满足求解条件时，结果画面会绘制三维坐标轴。

在仓库根目录按[快速开始](../README.md#快速开始)安装依赖后，运行下面的命令即可处理自带视频。视频保存到 `outputs/pose.mp4`，第一张得到有效位姿的结果图保存到 `outputs/pose.png`。

```bash
python -m structured_vision pose --snapshot outputs/pose.png
```

默认模式 `composite` 使用参考视图右下方的实心方块作为定位点，其余三个标记呈 L 形。模式 `squares` 使用四个方块，首次匹配依据图像中的位置，并在持续检测期间维持该顺序。四个相同方块存在 90° 旋转对称，首次估计的朝向有相应歧义。

自带视频的两种模式跟踪同一组标记中心，使用同一套近似的正方形模型。标记在画面中的形状变化很小时，跟踪器会拒绝相差过大的姿态候选。如果没有满足重投影误差上限的连续解，该帧不绘制坐标轴。

自定义输入时，用 `--input` 指定视频，用 `--target composite` 或 `--target squares` 选择标记，用 `--calibration` 传入标定文件。配置包括标定分辨率 `image_size`、内参 `camera_matrix`、畸变系数 `distortion`、标记点坐标 `object_points` 和坐标轴长度 `axis_length`。请按参考视图左上、右上、右下、左下的顺序填写四个标记中心，并统一长度单位。示例内参为近似值。需要物理测量时，请使用实际相机和标记的标定结果。
