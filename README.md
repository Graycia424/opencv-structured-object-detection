# Structured Object Detection and Pose Estimation with OpenCV

[中文说明](#中文说明)

Two CPU-based computer vision demos for structured targets in monocular video. Detect bright blue light bars with HSV segmentation and rotated bounding boxes, or estimate the 3D pose of a planar marker with OpenCV PnP.

![First, middle, and near-end frames from light-bar detection and composite-marker pose estimation](docs/preview.jpg)

[Blue light detection (MP4)](https://github.com/Graycia424/opencv-structured-object-detection/releases/latest/download/arrow.mp4) · [Composite-marker pose (MP4)](https://github.com/Graycia424/opencv-structured-object-detection/releases/latest/download/pose.mp4) · [Four-square pose (MP4)](https://github.com/Graycia424/opencv-structured-object-detection/releases/latest/download/squares.mp4)

Both pose modes use the same footage of a composite marker and produce identical coordinate axes on this clip.

## Quickstart

Use Python 3.10 or newer. From the repository root, run these commands in a virtual environment.

```bash
python -m pip install -e ".[headless,test]"
python -m structured_vision arrow
python -m structured_vision pose
```

| Demo | Bundled input | Output |
| --- | --- | --- |
| `arrow` | [Blue light clip](3_application_video/video.mp4) | `outputs/arrow.mp4` with contours and rotated boxes |
| `pose` | [Planar marker clip](4_pose_estimation_pnp/assets/stone.mp4) | `outputs/pose.mp4` with detected points and axes for accepted poses |

Use `--input PATH` to process another clip, `--output PATH` to set the export location, or `--snapshot PATH` to save the first result frame with a detection. For a desktop window or the interactive HSV tools, run `python -m pip install -e ".[gui]"` in a separate environment. Pass `--preview` to open the live view or `--camera 0 --preview` to use the first camera.

Both commands summarize processed frames, detections and processing speed. Illumination, motion blur, similar colors and occlusion can change the results. The bundled pose profile uses approximate camera parameters. For measurements in physical units, use a calibration and marker geometry measured for your own setup.

## Bundled sample results

A [GitHub Actions validation run](https://github.com/Graycia424/opencv-structured-object-detection/actions/runs/46216297121) on Ubuntu with Python 3.12 and OpenCV 4.14 produced the following results. Frame counts describe detections accepted by each demo on these clips. CPU processing times exclude decoding and encoding.

| Demo | Resolution | Frames with a detection | Processing time |
| --- | --- | --- | --- |
| Blue light detection | 640 × 480 | 625 / 625 | 1.49 ms/frame |
| Composite-marker pose | 1280 × 720 | 303 / 303 | 4.45 ms/frame |
| Four-square pose | 1280 × 720 | 303 / 303 | 4.56 ms/frame |

On the 30 FPS pose clip, the largest change in estimated orientation between consecutive frames was 0.83° in both modes. The largest relative movement of a projected axis endpoint was 1.07 pixels, measured from the projected origin. [Frame-by-frame validation](https://github.com/Graycia424/opencv-structured-object-detection/actions/runs/46216297117)

## Explore the stages

| Stage | What to try |
| --- | --- |
| [1 · HSV calibration](1_hsv_calibration/README.md) | Sample colors interactively and export thresholds for the arrow detector. |
| [2 · Single-image detection](2_structured_detection/README.md) | Compare axis-aligned boxes, polygon approximation and rotated boxes on the same image. |
| [3 · Video detection](3_application_video/README.md) | Run detections across a video and export the annotated result. |
| [4 · Pose estimation](4_pose_estimation_pnp/README.md) | Compare composite and four-square markers, set camera parameters and inspect reprojection quality. |

## Development

After installing the headless and test extras from the quickstart, run the same checks used in CI. The [additional T0 clip](test/T0/run.mp4) has 1,357 frames at 1920 × 1080 and 20 FPS. The bundled sample results above use the two inputs listed in Quickstart.

```bash
ruff check .
ruff format --check .
python -m unittest discover -s tests -v
```

## 中文说明

本项目提供两个使用 OpenCV 的单目视觉示例，可在 CPU 上运行。视频检测使用 HSV 分割和旋转矩形框选蓝色灯条。位姿估计根据平面标记的四个点求解并绘制三维坐标轴。

[蓝色灯条检测视频](https://github.com/Graycia424/opencv-structured-object-detection/releases/latest/download/arrow.mp4) · [复合标记位姿视频](https://github.com/Graycia424/opencv-structured-object-detection/releases/latest/download/pose.mp4) · [四方块位姿视频](https://github.com/Graycia424/opencv-structured-object-detection/releases/latest/download/squares.mp4)

两种位姿模式使用同一段复合标记实拍视频，在这段样片上得到相同的坐标轴结果。

### 快速开始

使用 Python 3.10 或更高版本，在虚拟环境中从仓库根目录运行。

```bash
python -m pip install -e ".[headless,test]"
python -m structured_vision arrow
python -m structured_vision pose
```

两个命令分别处理自带视频，把结果保存到 `outputs/arrow.mp4` 和 `outputs/pose.mp4`。用 `--input PATH` 指定视频，`--output PATH` 指定输出位置，`--snapshot PATH` 保存第一张检测成功的结果图。需要窗口预览或交互式 HSV 取样时，请在单独的虚拟环境中运行 `python -m pip install -e ".[gui]"`。运行演示时加上 `--preview`，使用摄像头时传入 `--camera 0 --preview`。

运行结束会显示处理帧数、检测统计和处理速度。光照、模糊、相近颜色和遮挡会影响检测。示例位姿配置使用近似相机参数。需要物理尺寸和距离时，请使用实测标定和标记点坐标。

| 阶段 | 可以尝试的内容 |
| --- | --- |
| [1 · HSV 标定](1_hsv_calibration/README.md) | 交互取样，并导出视频检测可读取的阈值。 |
| [2 · 单图结构检测](2_structured_detection/README.md) | 在同一张图上比较水平矩形、多边形近似和旋转矩形。 |
| [3 · 视频检测](3_application_video/README.md) | 逐帧检测并导出带标注的视频。 |
| [4 · 位姿估计](4_pose_estimation_pnp/README.md) | 比较复合标记与四方块标记，配置相机参数并检查重投影。 |

自带视频的检测帧数和处理耗时见 [Bundled sample results](#bundled-sample-results)。开发检查与测试命令见 [Development](#development)。另附一段 [T0 视频](test/T0/run.mp4)，共 1,357 帧，1920 × 1080、20 FPS。上表的检测结果使用英文 Quickstart列出的两段自带样片。

## License / 许可证

This project is distributed under the [MIT License](LICENSE).
