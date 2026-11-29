"""Select tight HSV bounds from image pixels in an OpenCV window."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from hsv_tools import run_sampler, sample_hsv

TOLERANCE = (0, 0, 0)


def hsv_mask_exact_tool(
    image_path: str | Path,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return the minimum and maximum HSV values selected by mouse clicks."""
    return sample_hsv(image_path, TOLERANCE)


if __name__ == "__main__":
    run_sampler(__doc__, TOLERANCE)
