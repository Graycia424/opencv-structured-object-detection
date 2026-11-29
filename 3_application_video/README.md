# Blue Light Detection in Video

[中文说明](#中文说明)

Run the rotated-box detector from [stage 2](../2_structured_detection/README.md) across the frames of a video. The detector thresholds bright blue pixels in HSV, closes gaps in the mask, filters small contours and fits a minimum-area rectangle around each accepted contour. Green lines trace the contours and amber boxes show the fitted rectangles.

![First detected frame with green contours and amber rotated boxes](https://github.com/Graycia424/opencv-structured-object-detection/releases/download/v0.1.1/arrow.png)

## Run the demo

Install the dependencies from the [quickstart](../README.md#quickstart). Run the example from the repository root to process the bundled 640 × 480 clip and save both the annotated video and the first result frame.

```bash
python -m structured_vision arrow --snapshot outputs/arrow.png
```

By default, the video is written to `outputs/arrow.mp4`. Use your own input and [HSV calibration](../1_hsv_calibration/README.md) when the scene has different lighting.

```bash
python -m structured_vision arrow --input path/to/clip.mp4 --hsv path/to/hsv.json --output outputs/custom-arrow.mp4
```

With the desktop installation, add `--preview` for a window or use `--camera 0 --preview` for camera input. Press Space to pause or resume and Q or Esc to exit. The same segmentation is applied independently to each frame. Other bright blue objects in the frame can also yield boxes.

## 中文说明

本模块将[第二阶段](../2_structured_detection/README.md)的旋转框检测应用到视频帧。程序先通过 HSV 阈值提取高亮蓝色区域，再通过形态学闭操作填补小间隙，过滤面积过小的轮廓，并对保留的轮廓拟合最小面积旋转矩形。示例图中绿色线条沿着轮廓，橙黄色矩形表示拟合的旋转框。

在仓库根目录按[快速开始](../README.md#快速开始)安装依赖，运行以下命令处理自带的 640 × 480 视频，并保存第一张检测成功的结果图。

```bash
python -m structured_vision arrow --snapshot outputs/arrow.png
```

默认视频输出为 `outputs/arrow.mp4`。可通过 `--input`、`--hsv` 和 `--output` 更换输入、阈值与输出位置。阈值文件可用 [HSV 标定工具](../1_hsv_calibration/README.md)生成。桌面环境下，添加 `--preview` 打开预览，或使用 `--camera 0 --preview` 读取摄像头。空格键暂停或继续，Q 或 Esc 退出。检测逐帧执行，画面中其他满足阈值的蓝色物体也可能出现检测框。
