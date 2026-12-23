"""Starts EyeTrack inside the Windows package. EyeTrack.exe runs it; a source checkout uses tools/eyetrack.pyw.

With --self-test it loads every part of the app instead, and opens first-run setup and
Settings on simulated eyes, without a visible window or a camera. Then it lists the Python
files it used, for tools/package_windows.py. An error ends the process with code 1, which
EyeTrack.exe explains.
"""
import ctypes
import os
import pkgutil
import sys
import tempfile
from importlib import import_module
from pathlib import Path

RUNTIME = Path(__file__).resolve().parents[1]
LIBRARY = RUNTIME / "eyetrack_sdk.dll"
QT_PLUGINS = RUNTIME / "Lib/PySide6/plugins"


def use_only_packaged_files(qt_platform: str) -> None:
    """A Qt or EyeTrack installed elsewhere on this PC must not be picked up."""
    os.environ["QT_PLUGIN_PATH"] = str(QT_PLUGINS)
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(QT_PLUGINS / "platforms")
    os.environ["QT_QPA_PLATFORM"] = qt_platform
    os.environ.pop("EYETRACK_LIBRARY", None)


def check_libraries() -> None:
    """Fail now, while EyeTrack.exe can still explain it, if part of the package is missing or blocked."""
    # Loads the Qt libraries that qwindows.dll needs. Importing PySide6 here instead would keep
    # the engine's source text in memory; see the import order in app.py.
    import eyetrack_sdk.shell.app  # noqa: F401
    from eyetrack_sdk import Sdk

    Sdk(LIBRARY)
    ctypes.WinDLL(str(QT_PLUGINS / "platforms/qwindows.dll"))


def load_every_part() -> None:
    """Some parts load only when the wearer first needs them. This finds a library file they miss before that."""
    import eyetrack_sdk

    for module in pkgutil.walk_packages(eyetrack_sdk.__path__, "eyetrack_sdk."):
        if not module.name.endswith(".__main__"):  # Importing one would start the real app.
            import_module(module.name)


def loaded_sources() -> list[str]:
    """The package's Python files in use, relative to the runtime folder."""
    origins = [module.__spec__.origin or "" for module in sys.modules.values() if module.__spec__]
    files = [Path(origin) for origin in origins if origin.endswith(".py")]
    return sorted({file.relative_to(RUNTIME).as_posix() for file in files if file.is_relative_to(RUNTIME)})


def self_test() -> None:
    from eyetrack_sdk.vision import configure_workers, opencv

    configure_workers()  # Before NumPy loads, as in the app.
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from eyetrack_sdk.shell.app import TrayApp
    from eyetrack_sdk.sim import SimWorld

    outside = [path for path in sys.path if not Path(path).resolve().is_relative_to(RUNTIME)]
    if outside:
        raise RuntimeError(f"Python also looks outside the package: {outside}")
    opencv().flip(np.zeros((8, 8), np.uint8), 1)
    app = QApplication([])
    with tempfile.TemporaryDirectory() as data:
        shell = TrayApp(app, data_dir=data, simulate=SimWorld(), tray=False)
        try:
            app.processEvents()
            if not shell.setup_window or not shell.setup_window.isVisible():
                raise RuntimeError("First run did not show setup")
            settings = shell.open_settings()
            app.processEvents()
            if not settings.isVisible():
                raise RuntimeError("Settings did not open")
        finally:
            shell.quit()


def main() -> int:
    testing = sys.argv[1:] == ["--self-test"]
    use_only_packaged_files("offscreen" if testing else "windows")
    check_libraries()
    if testing:
        self_test()
        load_every_part()
        print(*loaded_sources(), sep="\n")
        return 0
    from eyetrack_sdk.shell.app import main as run_app

    return run_app(["--library", str(LIBRARY)])


if __name__ == "__main__":
    raise SystemExit(main())
