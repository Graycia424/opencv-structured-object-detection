"""Shared image handling and interactive HSV sampling for the tutorials."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from structured_vision.images import read_image

SAMPLE_IMAGE = Path(__file__).resolve().parent / "assets" / "img1.png"
HSV_LIMITS = (179, 255, 255)
WINDOW_NAME = "HSV Mask Tool"


def threshold_bounds(
    samples: list[np.ndarray], tolerance: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Build one HSV interval from sampled pixels and per-channel tolerance."""
    values = np.asarray(samples, dtype=np.int16)
    lower = np.clip(values.min(axis=0) - tolerance, 0, HSV_LIMITS).astype(np.uint8)
    upper = np.clip(values.max(axis=0) + tolerance, 0, HSV_LIMITS).astype(np.uint8)
    return lower, upper


def sample_hsv(
    image_path: str | Path, tolerance: tuple[int, int, int]
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Sample pixels interactively and return the bounds shown in the preview."""
    image = read_image(image_path)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    coordinates: list[tuple[int, int]] = []
    bounds: tuple[np.ndarray | None, np.ndarray | None] = (None, None)

    def pick_hsv(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        nonlocal bounds
        if (
            event == cv2.EVENT_LBUTTONDOWN
            and 0 <= y < hsv.shape[0]
            and 0 <= x < hsv.shape[1]
        ):
            coordinates.append((x, y))
            bounds = threshold_bounds(
                [hsv[cy, cx] for cx, cy in coordinates], tolerance
            )

    def window_is_open() -> bool:
        try:
            return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    try:
        cv2.setMouseCallback(WINDOW_NAME, pick_hsv)
        while True:
            display = image.copy()
            lower, upper = bounds
            if lower is not None and upper is not None:
                mask = cv2.inRange(hsv, lower, upper)
                overlay = image.copy()
                overlay[mask > 0] = (0, 0, 255)
                display = cv2.addWeighted(image, 0.5, overlay, 0.5, 0)
                for point in coordinates:
                    cv2.circle(display, point, 4, (0, 0, 255), -1)

            cv2.imshow(WINDOW_NAME, display)
            key = cv2.waitKey(16) & 0xFF
            if key == 27 or not window_is_open():
                break
            if key == ord("r"):
                coordinates.clear()
                bounds = (None, None)
    finally:
        if window_is_open():
            cv2.destroyWindow(WINDOW_NAME)
    return bounds


def run_sampler(description: str, tolerance: tuple[int, int, int]) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--input", type=Path, default=SAMPLE_IMAGE, help="image to sample"
    )
    parser.add_argument(
        "--hsv", type=Path, help="optional output path for the HSV JSON preset"
    )
    args = parser.parse_args()

    try:
        lower, upper = sample_hsv(args.input, tolerance)
        if lower is None or upper is None:
            print("No HSV pixels selected.")
            return

        preset = {"lower": lower.tolist(), "upper": upper.tolist()}
        print(json.dumps(preset))
        if args.hsv is not None:
            args.hsv.parent.mkdir(parents=True, exist_ok=True)
            args.hsv.write_text(json.dumps(preset, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    except cv2.error as exc:
        parser.exit(
            1, f"HSV sampling requires an OpenCV GUI and a desktop display.\n{exc}\n"
        )
