"""Inspect or process the composite marker demo."""

import sys

from structured_vision.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["pose", "--target", "composite", *sys.argv[1:]]))
