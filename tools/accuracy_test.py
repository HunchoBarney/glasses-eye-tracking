"""How far off is the gaze, on the worn glasses and with the saved screen fit? Double-click "Accuracy test.bat".

Opens the glasses' two eye cameras and shows dots that setup never uses. The result is in degrees and pixels.
It never changes the fit or moves the pointer, and it saves numbers only, on this PC and outside this folder.

    python tools/accuracy_test.py --simulate --data FOLDER    a simulated wearer, never a camera. Make the folder's
                                                              setup with: tools/eyetrack.pyw --simulate --data FOLDER
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import sdk_path


def run(data: Path | None) -> int:
    """data: the folder of the simulated wearer, or None to open the glasses."""
    from PySide6.QtGui import QIcon, QPixmap
    from PySide6.QtWidgets import QApplication

    from accuracy.results import results_folder
    from accuracy.window import AccuracyWindow
    from eyetrack_sdk.calibration_store import app_data_dir
    from eyetrack_sdk.error_log import start_error_log
    from eyetrack_sdk.shell import theme
    from eyetrack_sdk.shell.widgets import app_image
    from eyetrack_sdk.sim import SimWorld
    from eyetrack_sdk.vision import configure_workers

    configure_workers()
    app = QApplication(sys.argv[:1])
    app.setWindowIcon(QIcon(QPixmap.fromImage(app_image())))
    theme.refresh("dark")
    app.setStyleSheet(theme.stylesheet())
    if (folder := data or app_data_dir()).is_dir():
        start_error_log(folder)
    window = AccuracyWindow(data / "accuracy" if data else results_folder(), data=data,
                            world=SimWorld() if data else None)
    window.show()
    return app.exec()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--simulate", action="store_true", help="Run on a simulated wearer. Never opens a camera")
    parser.add_argument("--data", type=Path, help="The folder of the simulated wearer")
    args = parser.parse_args()
    if args.simulate != (args.data is not None):
        parser.error("--simulate and --data belong together")
    return run(args.data)  # Loads Qt only now, so that --help works without it.


if __name__ == "__main__":
    raise SystemExit(main())
