# HSV Calibration Tools

*Interactive HSV Threshold Selection for Vision Pipelines*

## Overview

This module provides **interactive HSV calibration utilities** for computer vision systems.
It is designed to **determine reliable color thresholds** before applying downstream detection, geometry filtering, or pose estimation.

The module is intentionally lightweight and decoupled, focusing purely on **parameter selection and validation**.

---

## Key Components

### 1. Exact HSV Picker

* Multi-point mouse sampling on target pixels
* Computes **tight HSV bounds** using min / max statistics
* No tolerance expansion applied

**Typical usage:**

* Controlled illumination
* High color consistency
* Scenarios requiring strict false-positive suppression

---

### 2. Estimating HSV Picker (Tolerance Mode)

* Multi-point sampling with **fixed per-channel tolerance**
* Default tolerance:

  * Hue ±10
  * Saturation ±40
  * Value ±40
* Real-time mask overlay for visual feedback

**Typical usage:**

* Illumination variation
* Thin or reflective targets (e.g. light bars)
* Practical deployment environments

---

### 3. Mask Application Example

Demonstrates how calibrated HSV ranges can be directly applied to:

* Binary mask generation
* Color-based region extraction
* Result persistence for debugging and evaluation

Two color extractions from the [same input](assets/img1.png) show how much of the pink surface each mask retains.

| Dark gaps along the surface edges | More of the pink surface retained |
| --- | --- |
| ![Pink surface with dark gaps](assets/img1_out_20251011_013256.png) | ![More continuous pink surface](assets/img1_out_20251011_013754.png) |

---

## Installation

```bash
python -m pip install -e ".[gui]"
```

---

## Usage

Run these commands from the repository root after installing the GUI dependencies.

```bash
python 1_hsv_calibration/hsv_exact.py --hsv outputs/exact-hsv.json
python 1_hsv_calibration/hsv_estimate.py --hsv outputs/estimated-hsv.json
python 1_hsv_calibration/split.py --hsv outputs/estimated-hsv.json
```

Both pickers default to [the bundled image](assets/img1.png). Click several
target pixels to preview the mask. Press **R** to reset the selection, or
**Esc** to finish and save the selected bounds. Use `--input` to select a
different image. Without `--hsv` the picker prints the bounds to the terminal.

The last command writes `outputs/hsv-mask.png` and accepts `--output` to change
the destination. It can run with the headless dependencies. The same preset can
be passed to the video detector with `--hsv outputs/estimated-hsv.json`.

---

## Design Comparison

| Mode       | Tolerance | Strength   | Recommended Scenario  |
| ---------- | --------- | ---------- | --------------------- |
| Exact      | None      | Precision  | Controlled lighting   |
| Estimating | Fixed     | Robustness | Real-world conditions |

---

## Returned Values

* `lower_hsv`, `upper_hsv`: HSV boundaries `[H, S, V]`
* Returns `(None, None)` if no pixels are selected

---

## Role in the Pipeline

```
HSV Calibration
      ↓
Color Segmentation
      ↓
Geometric Filtering
      ↓
Pose Estimation / Tracking
```

---

---

# HSV 标定工具

*用于视觉系统的交互式颜色阈值选取模块*

## 模块说明

本模块提供一组 **交互式 HSV 颜色阈值标定工具**，用于视觉系统中颜色分割前的参数确定。

该模块仅关注 **HSV 参数选取与验证**，与具体目标检测或位姿估计逻辑解耦，便于在不同实验和任务中复用。

---

## 功能组成

### 1. 精确 HSV 选取（Exact Mode）

* 通过鼠标多点点击采样目标颜色
* 使用最小 / 最大 HSV 值生成紧致阈值范围
* 不引入额外容差

**适用场景：**

* 光照稳定
* 颜色纯度高
* 需要严格控制误检的场合

---

### 2. 容差 HSV 选取（Estimating Mode）

* 在采样结果基础上自动引入容差
* 默认容差设置：

  * Hue ±10
  * Saturation ±40
  * Value ±40
* 支持实时掩膜可视化

**适用场景：**

* 光照变化明显
* 细长或发光目标
* 实际部署环境

---

### 3. 掩膜生成示例

展示如何将标定得到的 HSV 范围直接用于：

* 二值掩膜生成
* 颜色区域提取
* 中间结果保存与验证

下面两张图取自[同一张原图](assets/img1.png)，可以对照粉色区域的保留范围。

| 表面边缘有黑色缺口 | 粉色表面保留得更完整 |
| --- | --- |
| ![边缘带缺口的粉色区域](assets/img1_out_20251011_013256.png) | ![更连续的粉色区域](assets/img1_out_20251011_013754.png) |

---

## 使用说明

在仓库根目录安装 GUI 版依赖后运行以下命令。

```bash
python 1_hsv_calibration/hsv_exact.py --hsv outputs/exact-hsv.json
python 1_hsv_calibration/hsv_estimate.py --hsv outputs/estimated-hsv.json
python 1_hsv_calibration/split.py --hsv outputs/estimated-hsv.json
```

两个工具默认使用[仓库示例图像](assets/img1.png)。点击多个目标像素可预览掩膜，按 **R** 清空采样，按 **Esc** 结束并保存。通过 `--input` 指定其他图像。省略 `--hsv` 时，工具只在终端输出阈值。

最后一条命令生成 `outputs/hsv-mask.png`，也可以用 `--output` 指定保存路径。该步骤支持无界面运行。视频检测可通过 `--hsv outputs/estimated-hsv.json` 使用同一组阈值。

---

## 设计对比

| 模式         | 是否加容差 | 特点 | 使用建议   |
| ---------- | ----- | -- | ------ |
| Exact      | 否     | 精确 | 理想实验环境 |
| Estimating | 是     | 稳定 | 实际应用环境 |

---

## 在整体系统中的位置

```
HSV 标定
   ↓
颜色分割
   ↓
几何筛选
   ↓
位姿估计 / 跟踪
```

