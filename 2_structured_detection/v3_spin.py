"""Detect blue targets with rotated boxes using the video detector's geometry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from image_demo import run_image_demo

from structured_vision.arrow import ArrowBox, detect_arrow
from structured_vision.images import read_image


def detect_blue_light_arrow(
    img_path: str | Path,
) -> tuple[np.ndarray, np.ndarray, list[ArrowBox]]:
    """Return the mask, annotated image and rotated boxes as ((x, y), (w, h), angle)."""
    return detect_arrow(read_image(img_path))


if __name__ == "__main__":
    run_image_demo(__doc__, "arrow-v3.png", detect_blue_light_arrow)
