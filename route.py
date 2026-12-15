"""Kept for backwards compatibility: same as the `qroute` command.

    python route.py <circuit.qasm> [options]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from qroute.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
