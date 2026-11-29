"""Run the planar pose demo with projected 3D axes."""

import sys

from structured_vision.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["pose", "--target", "squares", *sys.argv[1:]]))
