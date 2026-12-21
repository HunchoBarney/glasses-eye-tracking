"""Entry point for the private Windows build, never the source checkout."""
import ctypes
import os
from pathlib import Path
import sys
import tempfile


def self_test(runtime):
    from eyetrack_sdk.vision import configure_workers, opencv
    configure_workers()
    cv2 = opencv()
    import numpy as np
    from PySide6.QtWidgets import QApplication
    from eyetrack_sdk.shell.app import TrayApp
    from eyetrack_sdk.sim import SimWorld

    if not all(Path(p).resolve().is_relative_to(runtime) for p in sys.path):
        raise RuntimeError("Using external Python modules")
    cv2.flip(np.zeros((8, 8), dtype=np.uint8), 1)
    app = QApplication([])
    with tempfile.TemporaryDirectory() as data:
        shell = TrayApp(app, data_dir=data, simulate=SimWorld(), tray=False)
        try:
            app.processEvents()
            if not shell.setup_window or not shell.setup_window.isVisible():
                raise RuntimeError("First run did not show setup")
        finally:
            shell.quit()
    return 0


def launch():
    check = sys.argv[1:] == ["--self-test"]
    runtime = Path(__file__).resolve().parents[1]
    plugins = runtime / "Lib/PySide6/plugins"
    os.environ["QT_PLUGIN_PATH"] = str(plugins)
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(plugins / "platforms")
    os.environ["QT_QPA_PLATFORM"] = "offscreen" if check else "windows"
    os.environ.pop("EYETRACK_LIBRARY", None)

    from eyetrack_sdk import Sdk
    from eyetrack_sdk.shell.app import main

    library = runtime / "eyetrack_sdk.dll"
    Sdk(library)
    ctypes.WinDLL(str(plugins / "platforms/qwindows.dll"))
    if check:
        return self_test(runtime)
    return main(["--library", str(library)])


raise SystemExit(launch())
