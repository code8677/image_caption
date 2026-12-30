"""Convenience entry point allowing `python run.py <command> ...` without editable install."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from scene_understanding.cli import main

if __name__ == "__main__":
    main()
