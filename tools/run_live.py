import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings/python"))

from eyetrack_sdk.live import main


if __name__ == "__main__":
    raise SystemExit(main())
