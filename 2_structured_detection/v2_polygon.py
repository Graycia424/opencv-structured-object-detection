"""Detect blue targets with axis-aligned boxes around simplified contours."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from image_demo import run_image_demo

from structured_vision.arrow import segment_arrow
from structured_vision.images import read_image


def detect_blue_light_arrow(
    img_path: str | Path,
) -> tuple[np.ndarray, np.ndarray, list[tuple[tuple[int, int], tuple[int, int]]]]:
    """Return the mask, annotated image and boxes as ((center_x, center_y), (width, height))."""
    image = read_image(img_path)
    mask, contours = segment_arrow(image)
    annotated = image.copy()
    results = []

    for contour in contours:
        if cv2.contourArea(contour) < 80:
            continue

        epsilon = 0.01 * cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, epsilon, True)
        x, y, width, height = cv2.boundingRect(polygon)
        if width < 5 or height < 5:
            continue

        cv2.drawContours(annotated, [polygon], -1, (0, 255, 0), 2)
        cv2.rectangle(annotated, (x, y), (x + width, y + height), (0, 0, 255), 2)
        results.append(((x + width // 2, y + height // 2), (width, height)))

    return mask, annotated, results


if __name__ == "__main__":
    run_image_demo(__doc__, "arrow-v2.png", detect_blue_light_arrow)
