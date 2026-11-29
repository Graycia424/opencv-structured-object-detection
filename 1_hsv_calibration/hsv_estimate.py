"""Select HSV bounds with margin around the sampled image pixels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from hsv_tools import run_sampler, sample_hsv

TOLERANCE = (10, 40, 40)


def hsv_mask_estimating_tool(
    image_path: str | Path,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return the sampled HSV bounds expanded by the default tolerance."""
    return sample_hsv(image_path, TOLERANCE)


if __name__ == "__main__":
    run_sampler(__doc__, TOLERANCE)
