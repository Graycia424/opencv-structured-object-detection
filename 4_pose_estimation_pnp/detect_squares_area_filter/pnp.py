"""Run the four-corner pose demo from the tutorial directory."""

import sys

from structured_vision.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["pose", "--target", "squares", *sys.argv[1:]]))
