from dataclasses import replace
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from structured_vision.markers import detect_marker_quad, order_square_points
from structured_vision.pose import PoseTracker, load_calibration, solve_pose

PROFILES = Path(__file__).resolve().parents[1] / "structured_vision" / "profiles"
FRAME_SIZE = (480, 360)


def composite_frame() -> np.ndarray:
    frame = np.full((360, 480, 3), 160, dtype=np.uint8)
    cv2.rectangle(frame, (105, 44), (375, 316), (0, 235, 255), -1)
    for x, y, sx, sy in [(145, 84, 1, 1), (335, 84, -1, 1), (145, 276, 1, -1)]:
        shape = np.array(
            [(0, 0), (35, 0), (35, 10), (10, 10), (10, 35), (0, 35)],
            dtype=np.int32,
        )
        shape = shape * (sx, sy) + (x, y)
        cv2.fillPoly(frame, [shape.astype(np.int32)], (13, 15, 17))
    cv2.rectangle(frame, (298, 240), (335, 276), (13, 15, 17), -1)
    return frame


class PoseTests(TestCase):
    def setUp(self) -> None:
        self.calibration = load_calibration(PROFILES / "composite.json")

    def test_recovers_known_projected_pose_at_resized_resolution(self) -> None:
        rotation = np.array([2.85, 0.08, -0.31])
        translation = np.array([22.0, -39.0, 650.0])
        observations, _ = cv2.projectPoints(
            self.calibration.object_points,
            rotation,
            translation,
            self.calibration.intrinsics_for(FRAME_SIZE),
            self.calibration.distortion,
        )
        pose = solve_pose(self.calibration, observations.reshape(-1, 2), FRAME_SIZE)
        self.assertIsNotNone(pose)
        self.assertLess(pose.reprojection_error, 1e-5)
        np.testing.assert_allclose(pose.translation.ravel(), translation, atol=0.01)
        np.testing.assert_allclose(
            cv2.Rodrigues(pose.rotation)[0], cv2.Rodrigues(rotation)[0], atol=0.001
        )

    def test_rejects_degenerate_correspondences(self) -> None:
        self.assertIsNone(solve_pose(self.calibration, np.zeros((4, 2)), FRAME_SIZE))

    def test_unique_corner_identity_survives_rotation(self) -> None:
        frame = composite_frame()
        detected = detect_marker_quad(frame, "composite")
        self.assertIsNotNone(detected)
        for angle in (44, 45, 46, 90, 180):
            with self.subTest(angle=angle):
                transform = cv2.getRotationMatrix2D((240, 180), angle, 0.83)
                rotated = cv2.warpAffine(frame, transform, FRAME_SIZE)
                points = detect_marker_quad(rotated, "composite")
                self.assertIsNotNone(points)
                expected = cv2.transform(detected[None, ...], transform)[0]
                np.testing.assert_allclose(points, expected, atol=2)

    def test_square_order_stays_complete_and_continuous(self) -> None:
        square = np.array([[-40, -40], [40, -40], [40, 40], [-40, 40]], dtype=float)
        previous = order_square_points(square, None)
        for angle in (20, 44, 45, 46, 60, 90):
            transform = cv2.getRotationMatrix2D((0, 0), angle, 1)
            expected = cv2.transform(square[None, ...], transform)[0]
            previous = order_square_points(expected[[2, 0, 3, 1]], previous)
            np.testing.assert_allclose(previous, expected)

    def test_lost_marker_is_reacquired_without_reusing_old_measurements(self) -> None:
        frame = composite_frame()
        tracker = PoseTracker(self.calibration)
        _, detected = tracker.process_frame(frame)
        self.assertTrue(detected)
        points, pose = tracker.estimate(np.zeros_like(frame))
        self.assertIsNone(points)
        self.assertIsNone(pose)
        moved = np.roll(frame, 50, axis=1)
        _, detected = tracker.process_frame(moved)
        self.assertTrue(detected)

    def test_rejects_alternate_planar_branch_when_marker_shape_is_continuous(
        self,
    ) -> None:
        # Consecutive frames around the ambiguity in the bundled video.
        skewed = replace(
            self.calibration,
            object_points=np.array(
                [[-64, 64, 0], [64, 64, 0], [60, -60, 0], [-64, -64, 0]], dtype=float
            ),
        )
        before = np.array(
            [
                [271.224921, 128.424668],
                [490.584383, 134.356423],
                [487.067839, 338.554913],
                [281.026016, 346.235205],
            ]
        )
        after = np.array(
            [
                [278.141740, 126.027810],
                [497.967480, 131.981173],
                [494.432567, 336.477006],
                [288.147380, 344.708929],
            ]
        )
        tracker = PoseTracker(skewed)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        with patch(
            "structured_vision.pose.detect_marker_quad",
            side_effect=[before, after, after, None, after],
        ):
            self.assertIsNotNone(tracker.estimate(frame)[1])
            self.assertIsNone(tracker.estimate(frame)[1])
            self.assertIsNone(tracker.estimate(frame)[1])
            self.assertEqual(tracker.estimate(frame), (None, None))
            self.assertIsNotNone(tracker.estimate(frame)[1])
