from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from .images import write_image

FrameProcessor = Callable[[np.ndarray], tuple[np.ndarray, bool]]


@dataclass(frozen=True)
class VideoStats:
    frames: int
    detections: int
    processing_seconds: float

    @property
    def milliseconds_per_frame(self) -> float:
        return self.processing_seconds * 1000 / self.frames

    @property
    def processing_fps(self) -> float:
        return self.frames / max(self.processing_seconds, 1e-9)


def _preview_frame(frame: np.ndarray, fps: float) -> bool:
    cv2.imshow("Structured Vision", frame)
    key = cv2.waitKey(max(1, round(1000 / fps))) & 0xFF
    if key == ord(" "):
        while key not in (27, ord("q")):
            key = cv2.waitKey(0) & 0xFF
            if key == ord(" "):
                return True
    return key not in (27, ord("q"))


def _stage_output(stack: ExitStack, destination: Path) -> Path:
    if destination.is_dir():
        raise IsADirectoryError(f"Output path is a directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    directory = stack.enter_context(TemporaryDirectory(dir=destination.parent))
    return Path(directory) / destination.name


def process_video(
    source: Path | int,
    output: Path,
    process_frame: FrameProcessor,
    *,
    preview: bool = False,
    snapshot: Path | None = None,
) -> VideoStats:
    """Process a file or camera and write an annotated MP4."""
    if output.suffix.lower() != ".mp4":
        raise ValueError("The output path must end in .mp4.")
    paths = [output.resolve()]
    if isinstance(source, Path):
        paths.append(source.resolve())
    if snapshot is not None:
        paths.append(snapshot.resolve())
    if len(paths) != len(set(paths)):
        raise ValueError("Input, output, and snapshot paths must be distinct.")

    with ExitStack() as files:
        # Stage each export on its destination filesystem for atomic replacement.
        video_path = _stage_output(files, output)
        image_path = _stage_output(files, snapshot) if snapshot is not None else None
        stats = _render_video(source, video_path, process_frame, preview, image_path)
        video_path.replace(output)
        if snapshot is not None and image_path is not None and stats.detections:
            image_path.replace(snapshot)
        return stats


def _render_video(
    source: Path | int,
    output: Path,
    process_frame: FrameProcessor,
    preview: bool,
    snapshot: Path | None,
) -> VideoStats:
    capture = cv2.VideoCapture(str(source) if isinstance(source, Path) else source)
    writer = None
    frames = detections = 0
    elapsed = 0.0
    preview_opened = False
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if writer is None:
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(
                    str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Could not create MP4 output: {output}")
            started = perf_counter()
            annotated, detected = process_frame(frame)
            elapsed += perf_counter() - started
            writer.write(annotated)
            frames += 1
            if detected:
                detections += 1
                if detections == 1 and snapshot is not None:
                    write_image(snapshot, annotated)
            if preview:
                keep_playing = _preview_frame(annotated, fps)
                preview_opened = True
                if not keep_playing:
                    break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if preview_opened:
            cv2.destroyAllWindows()
    if frames == 0:
        raise RuntimeError(f"No frames could be read from: {source}")
    return VideoStats(frames, detections, elapsed)
