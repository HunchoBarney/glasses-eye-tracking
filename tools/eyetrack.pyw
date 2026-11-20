"""EyeTrack in the tray. Double-click, or run with the project venv's pythonw.

No arguments: the app finds the SDK library in .build/ and the camera profile
on its own, and opens setup only when nothing is set up yet.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings" / "python"))

from eyetrack_sdk.shell.app import main

raise SystemExit(main())
