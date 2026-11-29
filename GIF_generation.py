"""Create a compact GIF preview from an annotated video using FFmpeg."""

import argparse
import shutil
import subprocess
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="input video")
    parser.add_argument("output", type=Path, help="output GIF")
    parser.add_argument("--start", type=float, default=0, help="start time in seconds")
    parser.add_argument("--duration", type=float, default=4, help="duration in seconds")
    args = parser.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        parser.error("FFmpeg must be installed and on PATH.")
    if not args.input.is_file() or args.output.suffix.lower() != ".gif":
        parser.error("Provide an existing video and an output path ending in .gif.")
    if args.start < 0 or args.duration <= 0:
        parser.error("--start must be nonnegative and --duration must be positive.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    filters = (
        "fps=9,scale=480:-1:flags=lanczos,split[image][colors];"
        "[colors]palettegen=max_colors=96[palette];[image][palette]paletteuse"
    )
    return subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-ss",
            str(args.start),
            "-t",
            str(args.duration),
            "-i",
            str(args.input),
            "-vf",
            filters,
            "-loop",
            "0",
            str(args.output),
        ],
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
