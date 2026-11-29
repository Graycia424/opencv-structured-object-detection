"""Video entry point for the rotated bounding box tutorial."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from structured_vision.arrow import detect_arrow as detect_blue_light_arrow_v3
from structured_vision.cli import main
from structured_vision.video import VideoStats
from structured_vision.video import process_video as _process_video


def process_video(
    video_path: str | Path | int,
    output: str | Path = "outputs/arrow.mp4",
    *,
    preview: bool = True,
) -> VideoStats:
    """Write annotated video from a file or camera index."""
    if isinstance(video_path, str) and video_path.isdecimal():
        source = int(video_path)
    else:
        source = Path(video_path) if isinstance(video_path, str) else video_path

    def process_frame(frame: np.ndarray) -> tuple[np.ndarray, bool]:
        _, annotated, boxes = detect_blue_light_arrow_v3(frame)
        return annotated, bool(boxes)

    return _process_video(source, Path(output), process_frame, preview=preview)


if __name__ == "__main__":
    raise SystemExit(main(["arrow", *sys.argv[1:]]))
