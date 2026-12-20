"""EyeTrack in the tray. Double-click, or run with the project venv's pythonw.

No arguments: the app finds the SDK library in .build/ and the camera profile
on its own, and opens setup only when nothing is set up yet.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings" / "python"))

try:
    from eyetrack_sdk.shell.app import main
except ImportError:
    if sys.platform != "win32" or sys.stderr is not None:
        raise
    import ctypes
    ctypes.windll.user32.MessageBoxW(
        None, "EyeTrack could not load its desktop components. Run this in the project folder:\n\n"
        r".venv\Scripts\python -m pip install -r requirements-app.txt", "EyeTrack", 0x10)
    raise SystemExit(1)

raise SystemExit(main())
