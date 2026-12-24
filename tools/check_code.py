"""Look for mistakes in the Python code with Ruff and mypy. Their settings are in pyproject.toml.

Both only read the files, so this starts no app and opens no camera. Any finding makes it fail.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKS = (
    ("ruff", "check"),
    ("mypy",),
    # mypy finds only .py files by itself, and takes one start script at a time.
    ("mypy", "tools/pupil_bench/__main__.py"),
    ("mypy", "tools/screen_bend/__main__.py"),
    ("mypy", "tools/eyetrack.pyw"),
    ("mypy", "tools/portable/eyetrack.pyw"),
)


def main() -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    failed = 0
    for check in CHECKS:
        print("Running", *check, flush=True)
        failed += subprocess.run([sys.executable, "-m", *check], cwd=ROOT, check=False).returncode != 0
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
