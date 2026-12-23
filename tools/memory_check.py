"""Measure the memory of the tray app on simulated glasses, from first setup to daily use. Windows only.

    python tools/memory_check.py [--seconds 10] [--scene] [--budget-mib 192]

Two new processes share one temporary wearer. The first sets the glasses up, the
second returns to the saved fit. Each step prints one line of JSON.

The app, its windows, the screen fit and the optional front-camera preview are real.
The eyes are simulated, so camera drivers and pupil detection are not measured.
Peaks cover the whole process so far and include native memory. The budget catches
growth between versions; it is not a limit of Windows or a promise about other PCs.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import gc
import json
import multiprocessing
import os
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NoReturn

# The app is imported inside functions, so that the first line of the report is Python alone.
if TYPE_CHECKING:
    import numpy as np

    from eyetrack_sdk.capture import CapturedFrame
    from eyetrack_sdk.shell.setup_pages import EyeCard
    from eyetrack_sdk.shell.setup_window import SetupWindow

MIB = 2**20
STEP_SECONDS = 8
FIT_SECONDS = 110
SCREEN_CHECK_SECONDS = 24
REOPENED_WINDOWS = 10
SCREEN = {"name": "Sim", "x": 0, "y": 0, "width": 1920, "height": 1080,
          "logicalDpi": 96, "logicalBaseDpi": 96, "dpr": 1.0}


class MemoryCounters(ct.Structure):
    """PROCESS_MEMORY_COUNTERS_EX from the Windows API. "ws" is the working set, "commit" is private memory."""

    _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32),
                *((name, ct.c_size_t) for name in ("peak_ws", "ws", "peak_paged", "paged", "peak_nonpaged",
                                                   "nonpaged", "pagefile", "peak_commit", "commit"))]


class Meter:
    def __init__(self) -> None:
        self.started = time.perf_counter()
        self.peak_bytes = 0

    def report(self, phase: str, **details: object) -> None:
        memory, cycles = MemoryCounters(), ct.c_uint64()
        this_process = ct.c_void_p(-1)
        if not ct.windll.psapi.GetProcessMemoryInfo(this_process, ct.byref(memory), ct.sizeof(memory)):
            raise ct.WinError()
        if not ct.windll.kernel32.QueryProcessCycleTime(this_process, ct.byref(cycles)):
            raise ct.WinError()
        self.peak_bytes = max(memory.peak_ws, memory.peak_commit)
        sizes = {f"{name}_MiB": round(getattr(memory, name) / MIB, 2)
                 for name in ("ws", "commit", "peak_ws", "peak_commit")}
        print(json.dumps({"phase": phase, "seconds": round(time.perf_counter() - self.started, 3),
                          "cpu_Mcycles": cycles.value // 10**6, **sizes, **details}), flush=True)


def refuse(*_args: object, **_options: object) -> NoReturn:
    raise RuntimeError("This check must not reach a real device or this PC's settings")


class SimulatedApp:
    """The tray app without a tray, on a simulated wearer, with its event loop driven from here."""

    def __init__(self, data: Path, meter: Meter, *, first_run: bool) -> None:
        # As in the app, PySide6 comes last. Python keeps the source text of what loads after it.
        from eyetrack_sdk import capture, sim
        from eyetrack_sdk.shell import app, cameras
        from eyetrack_sdk.vision import configure_workers

        # isort: split
        from PySide6.QtWidgets import QApplication

        configure_workers()
        real: Any = SimpleNamespace(capture=capture, cameras=cameras, app=app)
        real.capture.CameraCapture.__init__ = real.capture.CaptureApi.cameras = refuse
        real.cameras.connection_stamp = real.app.win32_displays = refuse
        library = cameras.find_library()
        if not library:
            raise RuntimeError("Set EYETRACK_LIBRARY to the Release SDK DLL")
        meter.report("shell imports")
        self.meter = meter
        self.qt = QApplication([])
        self.qt.setQuitOnLastWindowClosed(False)
        size = self.qt.primaryScreen().size().toTuple()
        if self.qt.platformName() != "offscreen" or size != (SCREEN["width"], SCREEN["height"]):
            raise RuntimeError("Expected offscreen 1080p")
        self.world = self._wearer(sim.SimWorld(left_device=1), first_run)
        hotkeys: Any = SimpleNamespace(failed={}, unregister_all=lambda: None)
        login: Any = SimpleNamespace(available=False, command=refuse, set=refuse)
        self.shell = app.TrayApp(
            self.qt, data_dir=data, library=library, simulate=self.world, tray=False, pointer=sim.SimPointer(),
            hotkeys=hotkeys, login=login)

    @staticmethod
    def _wearer(world: Any, first_run: bool) -> Any:
        world.detection = {"left": 1.0, "right": 1.0}
        world.autopilot = lambda *_: None  # The steps below play the wearer instead.
        if first_run:
            follow = world.gaze
            world.gaze = lambda now, target=None: (0.5, 0.5) if target is None else follow(now, target)
        return world

    @property
    def setup(self) -> SetupWindow:
        window = self.shell.setup_window
        if window is None:
            raise RuntimeError("Setup is not open")
        return window

    def until(self, condition: Callable[[], bool], timeout: float = STEP_SECONDS) -> None:
        from PySide6.QtCore import QEvent

        limit = time.perf_counter() + timeout
        while time.perf_counter() < limit:
            self.qt.processEvents()
            self.qt.sendPostedEvents(None, QEvent.Type.DeferredDelete)  # Frees closed windows, as exec() would.
            if condition():
                return
            time.sleep(0.005)
        shell, stage = self.shell, self.shell.stage
        note = shell.setup_window.note.text() if shell.setup_window else None
        raise TimeoutError(f"Still waiting after {timeout} s. Cameras: {shell.controller.cameras.state}. "
                           f"Status: {shell.status().title}. Setup: {note}. Fit: {stage.detail}, {stage.reason}")

    def wait(self, seconds: float) -> None:
        end = time.perf_counter() + seconds
        self.until(lambda: time.perf_counter() >= end, seconds + 2)

    def tracking(self) -> bool:
        return self.shell.overlay.visible and self.shell.controller.fit.usable and self.shell.can_point()


def sees_pupil(card: EyeCard) -> bool:
    view = card.view.view
    return view is not None and view.pupil is not None


def match_eyes(app: SimulatedApp) -> None:
    """Close the left eye and choose its picture."""
    window = app.setup
    app.until(window.next.isEnabled)
    app.wait(1)
    app.meter.report("first run idle")
    window.next.click()
    cards = window.match_page.cards
    left, right = cards["left_eye"], cards["right_eye"]
    app.until(lambda: all(map(sees_pupil, cards.values())))
    app.meter.report("match")
    app.wait(0.4)
    app.world.closed = {"left"}
    app.until(lambda: left.choose.isEnabled() and not sees_pupil(left) and sees_pupil(right))
    left.choose.click()
    app.until(app.shell.setup.assignment_confirmed)
    app.world.closed.clear()


def fit_screen(app: SimulatedApp) -> None:
    shell, window = app.shell, app.setup
    app.until(lambda: window.flow.step == "fit" and window.next.isVisible() and window.next.isEnabled())
    if window.flow.ready_since is not None:
        window.next.click()
        app.until(lambda: window.flow.ready_since is None and window.next.isEnabled())
    window.next.click()
    app.until(lambda: shell.stage.active)
    app.wait(1)
    app.meter.report("fit")
    resumed = False

    def finished() -> bool:
        """Also resumes a paused fit, once for each pause."""
        nonlocal resumed
        paused = shell.stage.active and shell.stage.paused
        if paused and not resumed:
            app.meter.report("fit paused", reason=shell.stage.reason, progress=shell.stage.detail)
            shell.stage.resume()
        resumed = paused
        return app.tracking()

    app.until(finished, FIT_SECONDS)
    runtime = shell.controller.cameras.runtime
    fit = runtime.export_calibration() if runtime else None
    if fit is None or fit["metrics"] is None:
        raise RuntimeError("The dot is on without a checked fit")
    app.meter.report("eligible", mapping_bytes=len(json.dumps(fit).encode()),
                     held_out=fit["metrics"]["held_out_targets"], rms_px=fit["metrics"]["logical_pixel_rms"])
    app.until(lambda: shell.setup_window is None)


def track_with_saved_fit(app: SimulatedApp, seconds: float) -> None:
    app.until(app.tracking)
    if app.shell.setup_window:
        raise RuntimeError("Unexpected setup on saved return")
    app.meter.report("saved eligible")
    for interval in (1, 2):
        app.wait(seconds / 2)
        app.until(app.tracking)
        app.meter.report("tracking", interval=interval)


def visit_settings(app: SimulatedApp) -> None:
    window = app.shell.open_settings("general")
    app.wait(0.5)
    app.meter.report("settings")
    window.close()
    app.until(lambda: app.shell.settings_window is None)


def replug_glasses(app: SimulatedApp) -> None:
    app.world.plugged = False
    app.until(lambda: app.shell.controller.cameras.state == "error")
    if app.shell.can_point():
        raise RuntimeError("Disconnected gaze was eligible")
    app.meter.report("disconnected")
    app.world.plugged = True
    app.until(app.tracking)
    app.meter.report("reconnected")


def show_eye_views(app: SimulatedApp) -> None:
    app.shell.open_setup("fit")
    cards = app.setup.fit_page.cards
    app.until(lambda: all(card.view.view for card in cards.values()))
    app.setup.close()


def reopen_eye_views(app: SimulatedApp) -> None:
    """Closed windows must give their eye pictures back, so the first and last reports should match."""
    from eyetrack_sdk.shell.eye_view import EyeViewWidget

    for cycle in range(1, REOPENED_WINDOWS + 1):
        show_eye_views(app)
        app.until(lambda: app.shell.setup_window is None)
        if cycle in (1, REOPENED_WINDOWS):
            gc.collect()
            retained = sum(isinstance(widget, EyeViewWidget) and widget.view is not None
                           for widget in app.qt.allWidgets())
            app.meter.report("eye views closed", cycles=cycle, retained_views=retained)


class SceneCamera:
    """A 720p camera at 60 Hz that looks at the main screen. It sends nothing until told what the screen shows."""

    WIDTH, HEIGHT, FPS = 1280, 720, 60

    def __init__(self) -> None:
        self.pixels: bytes | None = None
        self.sequence = 0
        self._due = time.monotonic()

    def show(self, screen: np.ndarray) -> None:
        import cv2
        import numpy as np

        room = np.full((self.HEIGHT, self.WIDTH), 150, np.uint8)
        room[180:540, 320:960] = 15  # The dark edge of the monitor.
        room[190:525, 330:950] = cv2.resize(screen, (620, 335))
        upside_down = cv2.flip(room, -1)  # As this camera is mounted on the glasses.
        self.pixels = cv2.cvtColor(upside_down, cv2.COLOR_GRAY2BGR).tobytes()

    def read(self, timeout_ms: int) -> CapturedFrame | None:
        from eyetrack_sdk import Orientation, PixelFormat
        from eyetrack_sdk.capture import CapturedFrame
        from eyetrack_sdk.samples import CameraRole, FrameMetadata
        from eyetrack_sdk.sim import now_ts

        time.sleep(max(0, self._due - time.monotonic()))
        self._due = time.monotonic() + 1 / self.FPS
        if self.pixels is None:
            return None
        self.sequence += 1
        metadata = FrameMetadata(3, self.sequence, 4, self.WIDTH, self.HEIGHT, PixelFormat.BGR24,
                                 Orientation.IDENTITY, CameraRole.WORLD, now_ts())
        return CapturedFrame(self.pixels, metadata, 3 * self.WIDTH, 0)


def preview_head_movement(app: SimulatedApp) -> None:
    from PySide6.QtGui import QImage

    head_movement = app.shell.head_movement
    camera = app.world.scene = SceneCamera()
    app.world.gaze_override = (0.5, 0.5)
    app.wait(0.6)
    app.until(app.shell.can_point)
    head_movement.start()
    motion, panel = head_movement.current(), head_movement.alignment
    if not motion or not panel:
        raise RuntimeError("Preview did not start")
    app.until(lambda: head_movement.alignment is not None and head_movement.alignment.check.tags is not None)
    app.meter.report("scene imported")
    import numpy as np

    width, height = 960, 540
    panel.resize(width, height)
    image = QImage(width, height, QImage.Format.Format_Grayscale8)
    panel.render(image)
    del panel
    camera.show(np.frombuffer(image.bits(), np.uint8).reshape(height, width))

    def aligned() -> bool:
        if head_movement.alignment is None:
            return True
        app.world.gaze_override = head_movement.alignment.check.target
        return False

    app.until(aligned, SCREEN_CHECK_SECONDS)
    app.meter.report("scene check", frames=camera.sequence, aligned=not motion.registering)
    if motion.error or motion.registering:
        raise RuntimeError(motion.error or motion.problem)
    camera.show(np.full((height, width), 240, np.uint8))
    enough = camera.sequence + 2 * camera.FPS
    app.until(lambda: camera.sequence >= enough and motion.fresh)
    if app.shell.can_point() or not app.shell.overlay.visible:
        raise RuntimeError("Unexpected preview output")
    app.meter.report("scene tracking", frames=camera.sequence)
    head_movement.stop()
    app.until(lambda: not (motion.thread and motion.thread.is_alive()) and app.shell.can_point())


def run(data: Path, first_run: bool, options: argparse.Namespace) -> None:
    """One process from start to exit."""
    os.chdir(data.parent)  # Qt reads screen.json from here; it cannot take a path with a colon.
    os.environ.update(APPDATA=str(data.parent), LOCALAPPDATA=str(data.parent),
                      QT_QPA_PLATFORM="offscreen:configfile=screen.json")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings/python"))
    meter = Meter()
    meter.report("interpreter")
    app = SimulatedApp(data, meter, first_run=first_run)
    try:
        if first_run:
            match_eyes(app)
            fit_screen(app)
        else:
            track_with_saved_fit(app, options.seconds)
            visit_settings(app)
            replug_glasses(app)
            reopen_eye_views(app)
            if options.scene:
                preview_head_movement(app)
    finally:
        app.shell.quit()
    gc.collect()
    meter.report("shutdown")
    if meter.peak_bytes > options.budget_mib * MIB:
        raise RuntimeError(f"Peak working set or private commit exceeded {options.budget_mib} MiB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seconds", type=int, default=10, help="Saved tracking duration")
    parser.add_argument("--scene", action="store_true", help="Also run the time-sensitive front-camera preview")
    parser.add_argument("--budget-mib", type=int, default=192)
    options = parser.parse_args()
    if sys.platform != "win32" or options.seconds < 1 or options.budget_mib < 1:
        parser.error("Requires Windows and positive duration and memory budget")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "screen.json").write_text(json.dumps({"screens": [SCREEN]}), encoding="utf-8")
        for first_run in (True, False):
            child = multiprocessing.Process(target=run, args=(root / "data", first_run, options))
            child.start()
            child.join()
            if child.exitcode:
                raise SystemExit(child.exitcode)


if __name__ == "__main__":
    main()
