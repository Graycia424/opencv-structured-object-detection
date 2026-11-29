"""Apply an exported HSV preset to an image and save the masked color region."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from hsv_tools import SAMPLE_IMAGE

from structured_vision.arrow import load_hsv_range
from structured_vision.images import read_image, write_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=SAMPLE_IMAGE, help="image to mask"
    )
    parser.add_argument(
        "--hsv", type=Path, required=True, help="exported HSV JSON preset"
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/hsv-mask.png"))
    args = parser.parse_args()

    try:
        image = read_image(args.input)
        lower, upper = load_hsv_range(args.hsv)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lower, upper)
        write_image(args.output, cv2.bitwise_and(image, image, mask=mask))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Saved masked image to {args.output}")


if __name__ == "__main__":
    main()
