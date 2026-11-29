from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from .arrow import BLUE_HSV, detect_arrow, load_hsv_range
from .pose import PoseTracker, load_calibration
from .video import FrameProcessor, process_video

REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILES = Path(__file__).resolve().with_name("profiles")
SAMPLES = {
    "arrow": REPO_ROOT / "3_application_video" / "video.mp4",
    "pose": REPO_ROOT / "4_pose_estimation_pnp" / "assets" / "stone.mp4",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Structured vision video demos")
    demos = parser.add_subparsers(dest="demo", required=True)
    arrow = demos.add_parser("arrow", help="color segmentation and rotated boxes")
    pose = demos.add_parser("pose", help="planar marker detection and pose estimation")

    for demo, name in ((arrow, "arrow"), (pose, "pose")):
        sources = demo.add_mutually_exclusive_group()
        sources.add_argument("--input", type=Path, help="input video file")
        sources.add_argument("--camera", type=int, help="OpenCV camera index (e.g. 0)")
        demo.add_argument(
            "--output",
            type=Path,
            default=Path("outputs") / f"{name}.mp4",
            help="annotated MP4 output path",
        )
        demo.add_argument("--snapshot", type=Path, help="save the first detected frame")
        demo.add_argument(
            "--preview", action="store_true", help="open a preview window"
        )
    arrow.add_argument(
        "--hsv", type=Path, help="HSV threshold profile from calibration"
    )
    pose.add_argument("--target", choices=("composite", "squares"), default="composite")
    pose.add_argument("--calibration", type=Path, help="camera and marker profile JSON")
    return parser


def _display_path(path: Path) -> str:
    """Keep redirected output readable on terminals with legacy encodings."""
    encoding = sys.stdout.encoding or "utf-8"
    return str(path).encode(encoding, errors="backslashreplace").decode(encoding)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    source = (
        args.camera if args.camera is not None else args.input or SAMPLES[args.demo]
    )
    if isinstance(source, int) and source < 0:
        parser.error("Camera index must be nonnegative.")
    if isinstance(source, Path) and not source.is_file():
        parser.error(f"Video file not found: {source}. Provide a file with --input.")

    try:
        processor: FrameProcessor
        if args.demo == "arrow":
            hsv = load_hsv_range(args.hsv) if args.hsv else BLUE_HSV

            def arrow_frame(frame: np.ndarray) -> tuple[np.ndarray, bool]:
                _, annotated, boxes = detect_arrow(frame, hsv)
                return annotated, bool(boxes)

            processor = arrow_frame
        else:
            calibration_path = args.calibration or PROFILES / f"{args.target}.json"
            tracker = PoseTracker(load_calibration(calibration_path), args.target)
            processor = tracker.process_frame

        stats = process_video(
            source, args.output, processor, preview=args.preview, snapshot=args.snapshot
        )
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(f"Frames: {stats.frames} | Detections: {stats.detections}")
    print(
        f"Processing: {stats.milliseconds_per_frame:.2f} ms/frame | "
        f"{stats.processing_fps:.1f} FPS"
    )
    print(f"Saved: {_display_path(args.output)}")
    if args.snapshot is not None:
        if stats.detections:
            print(f"Snapshot: {_display_path(args.snapshot)}")
        else:
            print(
                f"No detections, no snapshot written to {_display_path(args.snapshot)}."
            )
    return 0
