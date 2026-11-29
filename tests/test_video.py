from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import cv2
import numpy as np

from structured_vision.arrow import detect_arrow, load_hsv_range
from structured_vision.cli import main
from structured_vision.images import read_image
from structured_vision.video import process_video


class VideoTests(TestCase):
    def test_detects_blue_shape_leaves_frame_intact_and_accepts_hsv_profile(
        self,
    ) -> None:
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        cv2.rectangle(frame, (45, 45), (114, 73), (255, 0, 0), -1)
        before = frame.copy()
        mask, annotated, boxes = detect_arrow(frame)
        self.assertEqual(len(boxes), 1)
        self.assertGreater(np.count_nonzero(mask), 1000)
        self.assertTrue(np.array_equal(frame, before))
        self.assertFalse(np.array_equal(frame, annotated))
        with TemporaryDirectory() as scratch:
            profile = Path(scratch) / "hsv.json"
            profile.write_text('{"lower":[90,30,180],"upper":[140,255,255]}')
            self.assertEqual(load_hsv_range(profile), ((90, 30, 180), (140, 255, 255)))
            profile.write_text('{"lower":[0,0,0],"upper":[180,255,255]}')
            with self.assertRaises(ValueError):
                load_hsv_range(profile)

    def test_cli_writes_video_and_first_positive_frame_without_a_window(self) -> None:
        with TemporaryDirectory() as scratch:
            source = Path(scratch) / "sample.mp4"
            output = Path(scratch) / "nested" / "arrow.mp4"
            snapshot = Path(scratch) / "预览.png"
            writer = cv2.VideoWriter(
                str(source), cv2.VideoWriter_fourcc(*"mp4v"), 15, (160, 120)
            )
            self.assertTrue(writer.isOpened())
            try:
                frame = np.zeros((120, 160, 3), dtype=np.uint8)
                writer.write(frame)
                cv2.rectangle(frame, (40, 45), (115, 75), (255, 0, 0), -1)
                writer.write(frame)
                writer.write(frame)
            finally:
                writer.release()

            result = main(
                [
                    "arrow",
                    "--input",
                    str(source),
                    "--output",
                    str(output),
                    "--snapshot",
                    str(snapshot),
                ]
            )
            self.assertEqual(result, 0)
            self.assertEqual(read_image(snapshot).shape, (120, 160, 3))
            capture = cv2.VideoCapture(str(output))
            try:
                self.assertTrue(capture.isOpened())
                self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 3)
            finally:
                capture.release()

    def test_refuses_to_overwrite_input_video(self) -> None:
        source = Path("example.mp4")
        with self.assertRaisesRegex(ValueError, "distinct"):
            process_video(source, source, lambda frame: (frame, False))
