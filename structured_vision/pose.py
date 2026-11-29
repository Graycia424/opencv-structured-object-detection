from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .markers import Target, detect_marker_quad


@dataclass(frozen=True)
class Calibration:
    image_size: tuple[int, int]
    camera_matrix: np.ndarray
    distortion: np.ndarray
    object_points: np.ndarray
    axis_length: float

    def intrinsics_for(self, frame_size: tuple[int, int]) -> np.ndarray:
        scale = np.asarray(frame_size) / self.image_size
        return np.diag([*scale, 1.0]) @ self.camera_matrix


@dataclass(frozen=True)
class Pose:
    rotation: np.ndarray
    translation: np.ndarray
    reprojection_error: float


def load_calibration(path: Path) -> Calibration:
    """Read the camera intrinsics and physical marker points from a JSON file."""
    with path.open(encoding="utf-8-sig") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("A calibration profile must be a JSON object.")
    try:
        size = data["image_size"]
        camera = np.array(data["camera_matrix"], dtype=np.float64)
        distortion = np.array(data["distortion"], dtype=np.float64)
        points = np.array(data["object_points"], dtype=np.float64)
        axis_length = float(data["axis_length"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Calibration has missing or invalid fields.") from exc
    if (
        not isinstance(size, list)
        or len(size) != 2
        or any(type(value) is not int or value <= 0 for value in size)
    ):
        raise ValueError(
            "Calibration image_size must contain a positive width and height."
        )
    if (
        camera.shape != (3, 3)
        or not np.isfinite(camera).all()
        or min(camera[0, 0], camera[1, 1]) <= 0
        or not np.allclose(camera[2], [0, 0, 1])
    ):
        raise ValueError(
            "Calibration camera_matrix must be a valid 3 x 3 intrinsic matrix."
        )
    if (
        distortion.shape not in [(4,), (5,), (8,), (12,), (14,)]
        or not np.isfinite(distortion).all()
    ):
        raise ValueError("Calibration distortion must have 4, 5, 8, 12, or 14 terms.")
    if (
        points.shape != (4, 3)
        or not np.isfinite(points).all()
        or not np.allclose(points[:, 2], 0)
        or not cv2.isContourConvex(points[:, :2].astype(np.float32))
    ):
        raise ValueError(
            "Calibration object_points must be a convex, ordered quad in Z=0."
        )
    if not np.isfinite(axis_length) or axis_length <= 0:
        raise ValueError("Calibration axis_length must be positive and finite.")
    return Calibration(tuple(size), camera, distortion, points, axis_length)


def solve_pose(
    calibration: Calibration,
    image_points: np.ndarray,
    frame_size: tuple[int, int],
    *,
    previous: Pose | None = None,
    max_error: float = 8.0,
    max_rotation_step: float | None = None,
) -> Pose | None:
    """Estimate a positive-depth planar pose and apply a pixel RMS error limit."""
    points = np.ascontiguousarray(image_points, dtype=np.float64)
    if (
        points.shape != (4, 2)
        or not np.isfinite(points).all()
        or not cv2.isContourConvex(points.astype(np.float32))
    ):
        return None

    model = calibration.object_points
    camera = calibration.intrinsics_for(frame_size)
    distortion = calibration.distortion
    _, rotations, translations, _ = cv2.solvePnPGeneric(
        model, points, camera, distortion, flags=cv2.SOLVEPNP_IPPE
    )
    poses = []
    for rotation, translation in zip(rotations, translations):
        if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
            continue
        rotation, translation = cv2.solvePnPRefineLM(
            model, points, camera, distortion, rotation, translation
        )
        rotation_matrix, _ = cv2.Rodrigues(rotation)
        depth = (model @ rotation_matrix.T + translation.reshape(3))[:, 2]
        if not np.isfinite(depth).all() or np.any(depth <= 0):
            continue
        projected, _ = cv2.projectPoints(
            model, rotation, translation, camera, distortion
        )
        rms = float(
            np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - points) ** 2, axis=1)))
        )
        if rms <= max_error:
            poses.append(Pose(rotation, translation, rms))

    if not poses:
        return None
    if previous is None:
        return min(poses, key=lambda pose: pose.reprojection_error)

    prior_matrix, _ = cv2.Rodrigues(previous.rotation)
    distances = [
        float(np.linalg.norm(cv2.Rodrigues(pose.rotation)[0] - prior_matrix))
        for pose in poses
    ]
    candidates = list(zip(poses, distances))
    if max_rotation_step is not None:
        # Convert the angular limit to the Frobenius distance on rotation matrices.
        limit = 2 * np.sqrt(2) * np.sin(np.deg2rad(max_rotation_step) / 2)
        candidates = [
            (pose, distance) for pose, distance in candidates if distance <= limit
        ]
        if not candidates:
            return None

    best_error = min(pose.reprojection_error for pose, _ in candidates)
    near_best = [
        (pose, distance)
        for pose, distance in candidates
        if pose.reprojection_error <= best_error + 0.5
    ]
    return min(near_best, key=lambda candidate: candidate[1])[0]


def _similar_quad_shape(points: np.ndarray, previous: np.ndarray) -> bool:
    """Compare ordered quad shape after removing translation and uniform scale."""
    current_shape = points - points.mean(axis=0)
    old_shape = previous - previous.mean(axis=0)
    current_scale = np.linalg.norm(current_shape)
    old_scale = np.linalg.norm(old_shape)
    if min(current_scale, old_scale) == 0:
        return False
    return bool(
        np.linalg.norm(current_shape / current_scale - old_shape / old_scale) < 0.15
    )


class PoseTracker:
    """Track the chosen target across frames and emit only measured poses."""

    def __init__(self, calibration: Calibration, target: Target = "composite") -> None:
        self.calibration = calibration
        self.target = target
        self._previous_points: np.ndarray | None = None
        self._previous_pose: Pose | None = None

    def estimate(self, frame: np.ndarray) -> tuple[np.ndarray | None, Pose | None]:
        points = detect_marker_quad(frame, self.target, self._previous_points)
        if points is None:
            self._previous_points = None
            self._previous_pose = None
            return None, None
        height, width = frame.shape[:2]
        similar_shape = self._previous_points is not None and _similar_quad_shape(
            points, self._previous_points
        )
        pose = solve_pose(
            self.calibration,
            points,
            (width, height),
            previous=self._previous_pose,
            max_rotation_step=45 if similar_shape else None,
        )
        if pose is not None:
            self._previous_points = points
            self._previous_pose = pose
        return points, pose

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, bool]:
        """Annotate a frame with ordered points, projected axes, and pose status."""
        points, pose = self.estimate(frame)
        annotated = frame.copy()
        if points is not None:
            corners = np.rint(points).astype(np.int32)
            cv2.polylines(annotated, [corners], True, (255, 195, 45), 2, cv2.LINE_AA)
            for index, corner in enumerate(corners, start=1):
                x, y = map(int, corner)
                cv2.circle(annotated, (x, y), 4, (255, 195, 45), -1, cv2.LINE_AA)
                cv2.putText(
                    annotated,
                    str(index),
                    (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
        if pose is not None:
            height, width = frame.shape[:2]
            cv2.drawFrameAxes(
                annotated,
                self.calibration.intrinsics_for((width, height)),
                self.calibration.distortion,
                pose.rotation,
                pose.translation,
                self.calibration.axis_length,
                3,
            )
            status = f"Pose tracked  |  RMS {pose.reprojection_error:.2f} px"
        else:
            status = "Pose unavailable"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (width, height), _ = cv2.getTextSize(status, font, 0.55, 1)
        cv2.rectangle(annotated, (10, 10), (width + 30, height + 28), (24, 28, 32), -1)
        cv2.putText(
            annotated,
            status,
            (20, height + 19),
            font,
            0.55,
            (240, 245, 245),
            1,
            cv2.LINE_AA,
        )
        return annotated, pose is not None
