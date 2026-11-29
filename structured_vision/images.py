"""Read and write OpenCV images with pathlib-supported filenames."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_image(path: str | Path) -> np.ndarray:
    """Return a BGR image and support Unicode paths on Windows."""
    payload = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(payload, cv2.IMREAD_COLOR) if payload.size else None
    if image is None:
        raise ValueError(f"Could not decode image: {path}")
    return image


def write_image(path: str | Path, image: np.ndarray) -> None:
    """Encode an image using the output suffix and write it to disk."""
    path = Path(path)
    try:
        encoded, payload = cv2.imencode(path.suffix, image)
    except cv2.error as exc:
        raise ValueError(f"Could not encode image for output path: {path}") from exc
    if not encoded:
        raise ValueError(f"Could not encode image: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload.tobytes())
