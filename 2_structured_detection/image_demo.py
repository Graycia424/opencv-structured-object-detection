"""Run the still-image tutorial detectors with consistent CLI options."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from structured_vision.images import write_image

SAMPLE_IMAGE = Path(__file__).resolve().parent / "assets" / "img2.png"


def run_image_demo(
    description: str,
    default_name: str,
    detect: Callable[[Path], tuple[np.ndarray, np.ndarray, Sequence[tuple]]],
) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--input", type=Path, default=SAMPLE_IMAGE, help="image to process"
    )
    parser.add_argument("--output", type=Path, default=Path("outputs") / default_name)
    args = parser.parse_args()

    try:
        _, annotated, results = detect(args.input)
        write_image(args.output, annotated)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Detected {len(results)} region(s). Saved annotated image to {args.output}")
