"""Windows desktop memory check: run with the app venv and EYETRACK_LIBRARY.

Two fresh offscreen processes share only a temporary simulated profile. SimWorld
supplies 320x240 eyes and detections, not capture drivers or the pupil detector.
The SDK fit, shell, saved return, and optional 720p scene processing are real.
PSAPI peaks include native allocations and are cumulative within each process.
The budget is a regression check, not an OS limit or a hardware qualification.
"""
import argparse
import ctypes as ct
import gc
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace


class Counters(ct.Structure):
    _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32)] + [
        (name, ct.c_size_t) for name in (
            "peak_ws", "ws", "peak_paged", "paged", "peak_nonpaged", "nonpaged",
            "pagefile", "peak_commit", "commit")]


def measure(phase, started, **extra):
    memory = Counters()
    cycles = ct.c_uint64()
    process = ct.c_void_p(-1)
    if not ct.windll.psapi.GetProcessMemoryInfo(process, ct.byref(memory), ct.sizeof(memory)):
        raise ct.WinError()
    if not ct.windll.kernel32.QueryProcessCycleTime(process, ct.byref(cycles)):
        raise ct.WinError()
    fields = {name + "_MiB": round(getattr(memory, name) / 2**20, 2)
              for name in ("ws", "commit", "peak_ws", "peak_commit")}
    print(json.dumps(dict(phase=phase, seconds=round(time.perf_counter() - started, 3),
                          cpu_Mcycles=cycles.value // 10**6, **fields, **extra)), flush=True)
    return max(memory.peak_ws, memory.peak_commit)


def scene(shell, world, until, started):
    from PySide6.QtGui import QImage
    from eyetrack_sdk import Orientation, PixelFormat
    from eyetrack_sdk.capture import CapturedFrame
    from eyetrack_sdk.samples import CameraRole, FrameMetadata
    from eyetrack_sdk.sim import now_ts

    pixels = None
    sequence = 0
    due = time.monotonic()

    def read(timeout_ms):
        nonlocal sequence, due
        delay = due - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        due = time.monotonic() + 1 / 60
        if pixels is None:
            return None
        sequence += 1
        metadata = FrameMetadata(3, sequence, 4, 1280, 720, PixelFormat.BGR24,
                                 Orientation.IDENTITY, CameraRole.WORLD, now_ts())
        return CapturedFrame(pixels, metadata, 3840, 0)

    world.scene = SimpleNamespace(read=read)
    world.gaze_override = (.5, .5)
    settle = time.perf_counter() + .6
    until(lambda: time.perf_counter() > settle and shell.can_point())
    shell.head_movement.start()
    motion = shell.head_movement.current()
    if not motion:
        raise RuntimeError("Preview did not start")
    until(lambda: motion.tags is not None)
    measure("scene imported", started)
    import cv2
    import numpy as np

    def render(content):
        image = np.full((720, 1280), 150, np.uint8)
        image[180:540, 320:960] = 15
        image[190:525, 330:950] = cv2.resize(content, (620, 335))
        return cv2.cvtColor(cv2.flip(image, -1), cv2.COLOR_GRAY2BGR).tobytes()

    shell.head_movement.alignment.resize(960, 540)
    image = QImage(960, 540, QImage.Format.Format_Grayscale8)
    shell.head_movement.alignment.render(image)
    pixels = render(np.frombuffer(image.bits(), np.uint8).reshape(540, 960))

    def aligned():
        world.gaze_override = motion.target
        return shell.head_movement.alignment is None

    until(aligned, 24)
    measure("scene check", started, frames=sequence, aligned=not motion.registering)
    if motion.error or motion.registering:
        raise RuntimeError(motion.error or motion.problem)
    pixels = render(np.full((540, 960), 240, np.uint8))
    first = sequence
    until(lambda: sequence >= first + 120 and motion.fresh)
    if shell.can_point() or not shell.overlay.visible:
        raise RuntimeError("Unexpected preview output")
    measure("scene tracking", started, frames=sequence)
    shell.head_movement.stop()
    until(lambda: not motion.thread.is_alive() and shell.can_point())


def run(data, setup, options):
    os.chdir(data.parent)
    os.environ.update(APPDATA=str(data.parent), LOCALAPPDATA=str(data.parent),
                      QT_QPA_PLATFORM="offscreen:configfile=screen.json")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings/python"))
    started = time.perf_counter()
    measure("interpreter", started)
    from eyetrack_sdk import capture, sim
    from eyetrack_sdk.shell import app
    from eyetrack_sdk.vision import configure_workers
    from eyetrack_sdk.shell.eye_view import EyeViewWidget
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication

    def forbidden(*args, **kwargs):
        raise RuntimeError("External device access is not allowed")

    configure_workers()
    capture.CameraCapture.__init__ = capture.CaptureApi.cameras = forbidden
    app.connection_stamp = app.win32_displays = forbidden
    library = app.find_library()
    if not library:
        raise RuntimeError("Set EYETRACK_LIBRARY to the Release SDK DLL")
    measure("shell imports", started)
    qt = QApplication([])
    qt.setQuitOnLastWindowClosed(False)
    if qt.platformName() != "offscreen" or qt.primaryScreen().size().toTuple() != (1920, 1080):
        raise RuntimeError("Expected offscreen 1080p")
    world = sim.SimWorld(left_device=1)
    world.detection = {"left": 1., "right": 1.}
    world.autopilot = lambda *_: None
    if setup:
        gaze = world.gaze
        world.gaze = lambda now, target=None: gaze(now, target) if target is not None else (.5, .5)
    shell = app.TrayApp(qt, data_dir=data, library=library, simulate=world, tray=False,
                        pointer=sim.SimPointer(), hotkeys=SimpleNamespace(failed={}, unregister_all=lambda: None),
                        login=SimpleNamespace(available=False, command=forbidden, set=forbidden))

    def until(condition, timeout=8):
        limit = time.perf_counter() + timeout
        while time.perf_counter() < limit:
            qt.processEvents()
            qt.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            if condition():
                return
            time.sleep(.005)
        note = shell.setup_window.note.text() if shell.setup_window else None
        raise TimeoutError((shell.controller.connection_state, shell.status()["title"], note,
                            shell.stage.detail, shell.stage.reason, condition))

    def wait(seconds):
        end = time.perf_counter() + seconds
        until(lambda: time.perf_counter() >= end, seconds + 2)

    def tracking():
        return shell.overlay.visible and shell.has_mapping() and shell.can_point()

    try:
        if setup:
            until(lambda: shell.setup_window.next.isEnabled())
            wait(1)
            measure("first run idle", started)
            shell.setup_window.next.click()
            cards = shell.setup_window.pages["match"]["cards"]
            until(lambda: all(c.view.view and c.view.view.pupil for c in cards.values()))
            measure("match", started)
            wait(.4)
            world.closed = {"left"}
            until(lambda: cards["left_eye"].choose.isEnabled() and not cards["left_eye"].view.view.pupil
                  and cards["right_eye"].view.view.pupil)
            cards["left_eye"].choose.click()
            until(shell.assignment_confirmed)
            world.closed.clear()
            window = shell.setup_window
            until(lambda: window.flow.step == "fit" and window.next.isVisible() and window.next.isEnabled())
            if window.flow.ready_since is not None:
                window.next.click()
                until(lambda: window.flow.ready_since is None and window.next.isEnabled())
            window.next.click()
            until(lambda: shell.stage.active)
            wait(1)
            measure("fit", started)
            resumed = False

            def checked():
                nonlocal resumed
                paused = shell.stage.active and shell.stage.paused
                if paused and not resumed:
                    measure("fit paused", started, reason=shell.stage.reason, progress=shell.stage.detail)
                    shell.stage.resume()
                resumed = paused
                return tracking()

            until(checked, 110)
            fit = shell.controller.runtime.export_calibration()
            measure("eligible", started, mapping_bytes=len(json.dumps(fit).encode()),
                    held_out=fit["metrics"]["held_out_targets"], rms_px=fit["metrics"]["logical_pixel_rms"])
            until(lambda: shell.setup_window is None)
            del window, cards
        else:
            until(tracking)
            if shell.setup_window:
                raise RuntimeError("Unexpected setup on saved return")
            measure("saved eligible", started)
            for interval in range(2):
                wait(options.seconds / 2)
                until(tracking)
                measure("tracking", started, interval=interval + 1)
            shell.open_settings("general")
            wait(.5)
            measure("settings", started)
            shell.settings_window.close()
            until(lambda: shell.settings_window is None)
            world.plugged = False
            until(lambda: shell.controller.connection_state == "error")
            if shell.can_point():
                raise RuntimeError("Disconnected gaze was eligible")
            measure("disconnected", started)
            world.plugged = True
            until(tracking)
            measure("reconnected", started)
            for index in range(10):
                shell.open_setup("fit")
                until(lambda: all(card.view.view for card in shell.setup_window.pages["fit"]["cards"].values()))
                shell.setup_window.close()
                until(lambda: shell.setup_window is None)
                if index in (0, 9):
                    gc.collect()
                    views = sum(isinstance(w, EyeViewWidget) and w.view is not None for w in qt.allWidgets())
                    measure("eye views closed", started, cycles=index + 1, retained_views=views)
            if options.scene:
                scene(shell, world, until, started)
    finally:
        shell.quit()
    gc.collect()
    peak = measure("shutdown", started)
    if peak > options.budget_mib * 2**20:
        raise RuntimeError(f"Peak working set or private commit exceeded {options.budget_mib} MiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=10, help="Saved tracking duration")
    parser.add_argument("--scene", action="store_true", help="Also run the time-sensitive scene preview")
    parser.add_argument("--budget-mib", type=int, default=192)
    options = parser.parse_args()
    if sys.platform != "win32" or options.seconds < 1 or options.budget_mib < 1:
        parser.error("Requires Windows and positive duration and memory budget")
    with tempfile.TemporaryDirectory() as root:
        screen = dict(name="Sim", x=0, y=0, width=1920, height=1080, logicalDpi=96, logicalBaseDpi=96, dpr=1.)
        Path(root, "screen.json").write_text(json.dumps({"screens": [screen]}), encoding="utf-8")
        for setup in (True, False):
            child = multiprocessing.Process(target=run, args=(Path(root, "data"), setup, options))
            child.start()
            child.join()
            if child.exitcode:
                raise SystemExit(child.exitcode)


if __name__ == "__main__":
    main()
