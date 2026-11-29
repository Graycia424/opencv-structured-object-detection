"""Verify the rendered video demos and produce a still-frame review sheet."""

from pathlib import Path

import cv2
import numpy as np

SAMPLES = {
    "arrow": ("Rotated boxes", Path("3_application_video/video.mp4")),
    "pose": ("Composite marker", Path("4_pose_estimation_pnp/assets/stone.mp4")),
    "squares": ("Square markers", Path("4_pose_estimation_pnp/assets/stone.mp4")),
}
TILE_WIDTH = 342
TILE_HEIGHT = 214
FONT = cv2.FONT_HERSHEY_SIMPLEX


def video_info(path: Path) -> tuple[int, int, int]:
    reader = cv2.VideoCapture(str(path))
    try:
        ok, frame = reader.read()
        if not ok:
            raise RuntimeError(f"Could not read video: {path}")
        count = 1
        while reader.grab():
            count += 1
        height, width = frame.shape[:2]
        return count, width, height
    finally:
        reader.release()


def frames_for_review(path: Path, first: np.ndarray, count: int) -> list[np.ndarray]:
    frames = [first]
    reader = cv2.VideoCapture(str(path))
    try:
        for fraction in (0.5, 0.9):
            reader.set(cv2.CAP_PROP_POS_FRAMES, int((count - 1) * fraction))
            ok, frame = reader.read()
            if not ok:
                raise RuntimeError(f"Could not read a review frame from {path}")
            frames.append(frame)
    finally:
        reader.release()
    return frames


def save_preview(rows: list[tuple[str, list[np.ndarray]]], destination: Path) -> None:
    """Save a compact contact sheet without downloading rendered video clips."""
    gap, header, row_label = 12, 48, 32
    width = 3 * TILE_WIDTH + 4 * gap
    height = header + len(rows) * (TILE_HEIGHT + row_label + gap) + gap
    canvas = np.full((height, width, 3), (26, 30, 34), dtype=np.uint8)
    for column, label in enumerate(("First detection", "Middle", "Near end")):
        x = gap + column * (TILE_WIDTH + gap)
        cv2.putText(canvas, label, (x, 33), FONT, 0.6, (210, 220, 225), 1, cv2.LINE_AA)

    for row, (label, images) in enumerate(rows):
        label_y = header + row * (TILE_HEIGHT + row_label + gap)
        cv2.putText(
            canvas,
            label,
            (gap, label_y + 19),
            FONT,
            0.65,
            (252, 252, 252),
            1,
            cv2.LINE_AA,
        )
        for column, image in enumerate(images):
            source_height, source_width = image.shape[:2]
            scale = min(TILE_WIDTH / source_width, TILE_HEIGHT / source_height)
            tile_width = round(source_width * scale)
            tile_height = round(source_height * scale)
            tile = cv2.resize(
                image, (tile_width, tile_height), interpolation=cv2.INTER_AREA
            )
            x = gap + column * (TILE_WIDTH + gap) + (TILE_WIDTH - tile_width) // 2
            y = label_y + row_label + (TILE_HEIGHT - tile_height) // 2
            canvas[y : y + tile_height, x : x + tile_width] = tile
    if not cv2.imwrite(str(destination), canvas, [cv2.IMWRITE_JPEG_QUALITY, 84]):
        raise RuntimeError(f"Could not write the review sheet: {destination}")


def main() -> None:
    rows = []
    for name, (label, source) in SAMPLES.items():
        output = Path("outputs") / f"{name}.mp4"
        snapshot = output.with_suffix(".png")
        input_info = video_info(source)
        output_info = video_info(output)
        if input_info != output_info:
            raise ValueError(f"{output}: expected {input_info}, found {output_info}")
        preview = cv2.imread(str(snapshot))
        if preview is None or preview.shape[:2] != (output_info[2], output_info[1]):
            raise ValueError(f"Missing or invalid detection snapshot: {snapshot}")
        if name != "squares":
            rows.append((label, frames_for_review(output, preview, output_info[0])))
        print(f"{name}: {output_info[0]} frames at {output_info[1]} x {output_info[2]}")
    save_preview(rows, Path("outputs/preview.jpg"))


if __name__ == "__main__":
    main()
