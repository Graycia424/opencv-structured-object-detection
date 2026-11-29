from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import cv2
import numpy as np

Target = Literal["composite", "squares"]
YELLOW_LOW = (15, 180, 160)
YELLOW_HIGH = (35, 255, 255)
DARK_HIGH = (179, 255, 85)
MARKER_KERNEL = np.ones((5, 5), dtype=np.uint8)


@dataclass(frozen=True)
class CornerMarker:
    center: np.ndarray
    area: float
    solid_square: bool
    corner_shape: bool


def _find_markers(frame: np.ndarray) -> tuple[list[CornerMarker], float]:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, YELLOW_LOW, YELLOW_HIGH)
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, MARKER_KERNEL, iterations=2)
    regions, _ = cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not regions:
        return [], 0.0

    region = max(regions, key=cv2.contourArea)
    x, y, width, height = cv2.boundingRect(region)
    roi_area = width * height
    min_area = max(24.0, frame.shape[0] * frame.shape[1] / 9000)
    dark = cv2.inRange(hsv[y : y + height, x : x + width], (0, 0, 0), DARK_HIGH)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, MARKER_KERNEL)
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    markers = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not min_area <= area <= 0.12 * roi_area:
            continue
        polygon = cv2.approxPolyDP(contour, 0.022 * cv2.arcLength(contour, True), True)
        if not 4 <= len(polygon) <= 8:
            continue
        _, (side_a, side_b), _ = cv2.minAreaRect(contour)
        if min(side_a, side_b) <= 0 or max(side_a, side_b) > 2 * min(side_a, side_b):
            continue
        moments = cv2.moments(contour)
        center = np.array(
            [x + moments["m10"] / moments["m00"], y + moments["m01"] / moments["m00"]],
            dtype=np.float64,
        )
        if cv2.pointPolygonTest(region, tuple(center), False) < 0:
            continue
        solidity = area / cv2.contourArea(cv2.convexHull(contour))
        markers.append(
            CornerMarker(
                center,
                area,
                solid_square=len(polygon) == 4 and solidity > 0.88,
                corner_shape=len(polygon) >= 5 and solidity < 0.95,
            )
        )
    return sorted(markers, key=lambda marker: -marker.area)[:16], roi_area


def _clockwise(points: np.ndarray) -> np.ndarray:
    centered = points - points.mean(axis=0)
    return np.argsort(np.arctan2(centered[:, 1], centered[:, 0]))


def _geometry_score(points: np.ndarray, roi_area: float) -> float:
    polygon = points.astype(np.float32)
    if not cv2.isContourConvex(polygon) or cv2.contourArea(polygon) < 0.09 * roi_area:
        return float("inf")
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    if lengths.min() == 0 or lengths.max() > 3 * lengths.min():
        return float("inf")
    unit_edges = edges / lengths[:, None]
    corners = np.abs(np.sum(unit_edges * np.roll(unit_edges, -1, axis=0), axis=1))
    diagonal_a = np.linalg.norm(points[0] - points[2])
    diagonal_b = np.linalg.norm(points[1] - points[3])
    balance = abs(diagonal_a - diagonal_b) / max(diagonal_a, diagonal_b)
    return float(corners.mean() + balance + 0.15 * (lengths.max() / lengths.min() - 1))


def order_square_points(points: np.ndarray, previous: np.ndarray | None) -> np.ndarray:
    """Order an unmarked square cyclically and preserve its start while tracked."""
    ordered = points[_clockwise(points)]
    if previous is None:
        start = int(np.argmin(ordered.sum(axis=1)))
        return np.roll(ordered, -start, axis=0)

    def alignment_error(shift: int) -> float:
        current = np.roll(ordered, shift, axis=0) - ordered.mean(axis=0)
        return float(np.linalg.norm(current - (previous - previous.mean(axis=0))))

    return np.roll(ordered, min(range(4), key=alignment_error), axis=0)


def detect_marker_quad(
    frame: np.ndarray, target: Target, previous: np.ndarray | None = None
) -> np.ndarray | None:
    """Find the four physical marker centers in model order, or report a miss."""
    markers, roi_area = _find_markers(frame)
    if target == "composite":
        solid = [marker for marker in markers if marker.solid_square]
        corners = [marker for marker in markers if marker.corner_shape]
        candidates = (
            (anchor, *group) for anchor in solid for group in combinations(corners, 3)
        )
    else:
        candidates = combinations(markers, 4)

    best_points = None
    best_score = 0.9
    for group in candidates:
        areas = [marker.area for marker in group]
        if max(areas) > 4 * min(areas):
            continue
        points = np.array([marker.center for marker in group])
        order = _clockwise(points)
        clockwise = points[order]
        score = _geometry_score(clockwise, roi_area)
        if score < best_score:
            best_score = score
            if target == "composite":
                anchor = int(np.flatnonzero(order == 0)[0])
                best_points = np.roll(clockwise, 2 - anchor, axis=0)
            else:
                best_points = order_square_points(points, previous)
    return best_points
