from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

HSVRange = tuple[tuple[int, int, int], tuple[int, int, int]]
ArrowBox = tuple[tuple[int, int], tuple[int, int], float]
BLUE_HSV: HSVRange = ((90, 30, 180), (140, 255, 255))
ARROW_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))


def load_hsv_range(path: Path) -> HSVRange:
    """Read the lower and upper OpenCV HSV bounds exported by calibration."""
    with path.open(encoding="utf-8-sig") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("An HSV profile must be a JSON object.")
    lower, upper = data.get("lower"), data.get("upper")
    maxima = (179, 255, 255)
    for bound in (lower, upper):
        if (
            not isinstance(bound, list)
            or len(bound) != 3
            or any(
                type(value) is not int or not 0 <= value <= maximum
                for value, maximum in zip(bound, maxima)
            )
        ):
            raise ValueError(
                "HSV bounds must be [H, S, V] integer lists in OpenCV ranges."
            )
    if any(low > high for low, high in zip(lower, upper)):
        raise ValueError("Each lower HSV bound must be at most its upper bound.")
    return tuple(lower), tuple(upper)


def segment_arrow(
    frame: np.ndarray, hsv_range: HSVRange = BLUE_HSV
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Return the segmented color mask and its external contours."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower, upper = (np.array(bound, dtype=np.uint8) for bound in hsv_range)
    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ARROW_KERNEL, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    return mask, contours


def detect_arrow(
    frame: np.ndarray, hsv_range: HSVRange = BLUE_HSV
) -> tuple[np.ndarray, np.ndarray, list[ArrowBox]]:
    """Return the color mask, annotated BGR image, and rotated bounding boxes."""
    mask, contours = segment_arrow(frame, hsv_range)
    annotated = frame.copy()
    boxes = []
    for contour in contours:
        if cv2.contourArea(contour) < 80:
            continue
        rect = cv2.minAreaRect(contour)
        (x, y), (width, height), angle = rect
        if min(width, height) < 5:
            continue
        corners = cv2.boxPoints(rect).astype(np.int32)
        cv2.drawContours(annotated, [contour], 0, (65, 215, 140), 2, cv2.LINE_AA)
        cv2.polylines(annotated, [corners], True, (45, 175, 255), 2, cv2.LINE_AA)
        boxes.append(((int(x), int(y)), (int(width), int(height)), angle))
    return mask, annotated, boxes
