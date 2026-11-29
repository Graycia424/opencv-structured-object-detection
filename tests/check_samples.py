"""Verify the rendered video demos and produce a still-frame review sheet."""

from pathlib import Path

import cv2
import numpy as np

from structured_vision.cli import PROFILES
from structured_vision.markers import Target
from structured_vision.pose import PoseTracker, load_calibration

SAMPLES = {
    "arrow": ("Rotated boxes", Path("3_application_video/video.mp4")),
    "pose": ("Composite marker", Path("4_pose_estimation_pnp/assets/stone.mp4")),
    "squares": ("Square markers", Path("4_pose_estimation_pnp/assets/stone.mp4")),
}
TILE_WIDTH = 342
TILE_HEIGHT = 214
FONT = cv2.FONT_HERSHEY_SIMPLEX


def check_pose_motion(source: Path, target: Target, info: tuple[int, int, int]) -> None:
    """Check continuity on the bundled 30 FPS clip with its nominal profile."""
    count, width, height = info
    calibration = load_calibration(PROFILES / f"{target}.json")
    tracker = PoseTracker(calibration, target)
    camera = calibration.intrinsics_for((width, height))
    axes = np.vstack([np.zeros(3), np.eye(3) * calibration.axis_length])
    previous_rotation = previous_axes = None
    peak_angle = peak_motion = 0.0
    reader = cv2.VideoCapture(str(source))
    try:
        for number in range(1, count + 1):
            ok, frame = reader.read()
            if not ok:
                raise ValueError(f"{target}: unreadable source frame {number}")
            _, pose = tracker.estimate(frame)
            if pose is None:
                raise ValueError(f"{target}: missing pose at frame {number}")
            rotation, _ = cv2.Rodrigues(pose.rotation)
            projected, _ = cv2.projectPoints(
                axes, pose.rotation, pose.translation, camera, calibration.distortion
            )
            endpoints = projected[1:, 0] - projected[0, 0]
            if previous_rotation is not None and previous_axes is not None:
                relative, _ = cv2.Rodrigues(rotation @ previous_rotation.T)
                angle = float(np.degrees(np.linalg.norm(relative)))
                motion = float(np.linalg.norm(endpoints - previous_axes, axis=1).max())
                # Measured maxima are 0.83 degrees and 1.07 px on this fixed clip.
                if not (angle <= 3.0 and motion <= 3.0):
                    raise ValueError(
                        f"{target} at frames {number - 1}-{number}: "
                        f"{angle:.2f} degrees, {motion:.2f} px"
                    )
                peak_angle = max(peak_angle, angle)
                peak_motion = max(peak_motion, motion)
            previous_rotation, previous_axes = rotation, endpoints
    finally:
        reader.release()
    print(
        f"{target}: {count} poses, max step {peak_angle:.2f} deg / {peak_motion:.2f} px"
    )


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
    sources = {source for _, source in SAMPLES.values()}
    inputs = {source: video_info(source) for source in sources}
    for name, (label, source) in SAMPLES.items():
        output = Path("outputs") / f"{name}.mp4"
        snapshot = output.with_suffix(".png")
        input_info = inputs[source]
        output_info = video_info(output)
        if input_info != output_info:
            raise ValueError(f"{output}: expected {input_info}, found {output_info}")
        preview = cv2.imread(str(snapshot))
        if preview is None or preview.shape[:2] != (output_info[2], output_info[1]):
            raise ValueError(f"Missing or invalid detection snapshot: {snapshot}")
        if name in ("pose", "squares"):
            check_pose_motion(
                source, "composite" if name == "pose" else "squares", input_info
            )
        if name != "squares":
            rows.append((label, frames_for_review(output, preview, output_info[0])))
        print(f"{name}: {output_info[0]} frames at {output_info[1]} x {output_info[2]}")
    save_preview(rows, Path("outputs/preview.jpg"))


if __name__ == "__main__":
    main()
