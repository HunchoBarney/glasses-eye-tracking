"""EyeTrack in the tray: one process that owns the cameras, the gaze dot,
global shortcuts, first-run setup and settings.

Launch with no arguments (tools/eyetrack.pyw or EyeTrack.bat): it finds the
SDK library in the usual build folder, reads the existing camera profile if
there is one, and opens setup only when nothing is set up yet.
"""
from __future__ import annotations

import argparse
import getpass
import json
import linecache
import logging
import os
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

PROCESS_START_NS = time.monotonic_ns()

# All code without Qt comes before PySide6, which reads the source of every module imported after it.
from ..app_controller import AppController
from ..calibration_store import app_data_dir
from ..error_log import start_error_log
from ..errors import CommandError
from ..hotkeys import GlobalHotkeys, StartWithWindows
from ..presentation import ReferencePresenter
from ..pupil_detector import DEFAULT_DETECTOR, DETECTORS
from ..status import tray_status
from ..wearers import AppSettings, WearerStore
from .camera_mode import CameraMode
from .cameras import Cameras, find_library
from .readings import Readings
from .reconnect import Reconnect
from .setup_host import SetupHost
from .situation import SituationReader
from .wearers import Wearers

# isort: split
from PySide6.QtCore import QObject, QSharedMemory, QTimer
from PySide6.QtGui import QGuiApplication, QIcon, QPixmap
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication, QMessageBox, QSystemTrayIcon

# isort: split
from .flyout import Flyout, FlyoutModel, Toast
from .head_movement import HeadMovement
from .notices import Notices
from .overlay import DotOverlay
from .pointer import PhysicalPointer, PointerActions
from .preferences import Preferences
from .screen_fit import ScreenFitRun
from .screens import connected_displays
from .shortcuts import Shortcuts
from .tray import Tray, tray_place
from .widgets import app_image

if TYPE_CHECKING:
    from PySide6.QtWidgets import QWidget

    from ..camera_settings import CameraSettings
    from ..onboarding import Mode, SetupFlow
    from ..sim import SimPointer, SimWorld
    from ..status import Status
    from ..wearers import Wearer
    from .screen_fit import ScreenFitStage
    from .settings_window import SettingsWindow
    from .setup_window import SetupWindow

# Python keeps the text PySide6 read, but only an error report needs it, and then reads it again.
linecache.clearcache()
logger = logging.getLogger(__name__)

BUSY_RETRY_S = 0.05
# How long to wait for busy settings before saying so.
QUIET_WAIT_S = 1


class _Idle:
    """ReferencePresenter's after_idle on Qt: runs after the paint it follows."""

    def after_idle(self, function: Callable[[], None]) -> None:
        QTimer.singleShot(0, function)


def _when_free[T](read: Callable[[], T]) -> T:
    """Read saved settings, which another program may hold open. EyeTrack never starts without them,
    because the next change would save the defaults over them."""
    explain_at, notice = time.monotonic() + QUIET_WAIT_S, None
    while True:
        try:
            saved = read()
        except OSError:
            logger.warning("Saved settings cannot be opened yet", exc_info=True)
        else:
            if notice is not None:
                notice.close()
            return saved
        if notice is None and time.monotonic() >= explain_at:
            notice = QMessageBox(QMessageBox.Icon.Warning, "EyeTrack", "EyeTrack can’t open its settings yet.")
            notice.setInformativeText("Another app may be using them. EyeTrack starts as soon as they are free.")
            notice.addButton("Quit", QMessageBox.ButtonRole.RejectRole)
            notice.show()
        QApplication.processEvents()
        if notice is not None and not notice.isVisible():
            raise SystemExit
        time.sleep(BUSY_RETRY_S)


def _bring_forward(window: QWidget) -> None:
    window.showNormal()
    window.raise_()
    window.activateWindow()


class TrayApp(QObject):
    """Puts the parts together on the UI thread, ticks them and runs the commands of the tray and its windows."""
    TICK_MS = 16
    STATUS_NS = 200_000_000
    DISPLAYS_S = 2

    def __init__(self, qt_app: QApplication, *, data_dir: str | Path | None = None,
                 library: str | Path | None = None, profile: str | Path | None = None,
                 simulate: SimWorld | None = None, pointer: PhysicalPointer | SimPointer | None = None,
                 hotkeys: GlobalHotkeys | None = None, login: StartWithWindows | None = None, tray: bool = True,
                 start: bool = True, detector: str = DEFAULT_DETECTOR,
                 record_features: str | Path | None = None) -> None:
        super().__init__()
        self.qt_app = qt_app
        qt_app.setWindowIcon(QIcon(QPixmap.fromImage(app_image())))
        data = Path(data_dir or app_data_dir())
        isolated = data_dir is not None or simulate is not None
        self.settings = _when_free(lambda: AppSettings(data / "settings.json"))
        # The parts look each other up only once the app runs, so any order works in which each finds what it
        # is made from. A wrong order fails at every start.
        self.paused = False
        self.setup_suspended = False
        """Setup was closed before it was done. The cameras stay off until it is opened again."""
        self.setup_window: SetupWindow | None = None
        self.settings_window: SettingsWindow | None = None
        self.first_dot_ns: int | None = None
        self._prompted: tuple[object, ...] | None = None
        self.toast, self.flyout = Toast(), Flyout()
        for popup in self.toast, self.flyout:
            popup.action.connect(self.do)
        self.overlay = DotOverlay()
        self.notices, self.readings = Notices(self), Readings(self)
        self.wearers = Wearers(self, WearerStore(data / "wearers"))
        self.cameras = Cameras(data / "cameras.json", profile=profile, isolated=isolated, library=library,
                               simulate=simulate, detector=detector, record_features=record_features)
        self.screen_fit = ScreenFitRun(self)
        self.controller = AppController(lambda: self.cameras.open_session(self.camera_settings),
                                        reference=ReferencePresenter(_Idle(), self.stage), dot_marker=self.overlay)
        self.setup, self.camera_mode = SetupHost(self), CameraMode(self)
        self.head_movement, self.situation = HeadMovement(self), SituationReader(self)
        self.pointer_actions = PointerActions(self, pointer or self._pointer(simulate))
        self.reconnect = Reconnect(self)
        self.hotkeys = hotkeys or GlobalHotkeys()
        self.shortcuts = Shortcuts(self.hotkeys, self.hotkey)
        self.tray: Tray | None = None
        self._commands, self._hotkey_commands = self._list_commands()
        self.preferences = Preferences(self, login or StartWithWindows(), isolated=isolated)
        for apply in (self.preferences.apply_look, self.preferences.apply_visibility, self.preferences.apply_motion,
                      self.preferences.apply_theme):
            apply()
        # From here on the order matters: the saved files, then all that can call the app, then the cameras.
        wearer = _when_free(self.wearers.restore)
        self._restore_cameras()
        # Not before the saved files are open, because its menu can already ask the app to quit.
        if tray and QSystemTrayIcon.isSystemTrayAvailable():
            self.tray = Tray(self)
        self.update_displays()
        qt_app.styleHints().colorSchemeChanged.connect(lambda _: self.preferences.apply_theme())
        for signal in qt_app.screenAdded, qt_app.screenRemoved:
            signal.connect(lambda _: QTimer.singleShot(200, self.update_displays))
        if not isolated and QGuiApplication.platformName() == "windows" and sys.platform == "win32":
            self.shortcuts.listen(qt_app)
            self.preferences.register_shortcuts()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(self.TICK_MS)
        self._next_status_ns = 0
        self._next_displays = time.monotonic() + self.DISPLAYS_S
        if start:
            self.startup(wearer)

    @staticmethod
    def _pointer(simulate: SimWorld | None) -> PhysicalPointer | SimPointer:
        if simulate is None:
            return PhysicalPointer()
        from ..sim import SimPointer
        return SimPointer()

    def _restore_cameras(self) -> None:
        if self.cameras.profile.is_file():
            try:
                self.controller.camera_settings = _when_free(self.cameras.load)
            except ValueError:
                logger.warning("Could not read the saved cameras", exc_info=True)

    # What the parts ask about the whole app ----------------------------------------

    @property
    def camera_settings(self) -> CameraSettings | None:
        return self.controller.camera_settings

    @property
    def stage(self) -> ScreenFitStage:
        return self.screen_fit.stage

    @property
    def setup_needed(self) -> bool:
        return self.setup_suspended or self.controller.fit.store is None or self.camera_settings is None

    def can_point(self) -> bool:
        """Whether gaze is good enough now to adjust the dot or move the pointer."""
        return (not self.paused and self.settings["show_dot"] and self.wearers.draft is None
                and not self.controller.fit.suspect and self.controller.gaze_pixel() is not None)

    def status(self) -> Status:
        return tray_status(self.situation.read(time.monotonic_ns()))

    # Sessions ----------------------------------------------------------------------

    def startup(self, wearer: Wearer | None) -> None:
        """Everyday start opens the cameras at once (zero clicks); a first
        run opens setup. wearer is the person restored from last time."""
        if not self.setup_needed:
            self.start_cameras()
            if wearer is not None and not wearer.has_mapping:
                self.open_setup().flow.proceed_from_profile()
        elif self.wearers.must_choose():
            self.open_settings("wearers")
        else:
            self.open_setup()

    def start_cameras(self) -> None:
        if self.paused or self.setup_needed or not self.controller.cameras.stopped:
            return
        try:
            self.controller.start()
        except CommandError:
            pass

    def restart_cameras(self) -> None:
        if self.paused or self.camera_settings is None:
            return
        if self.controller.cameras.stopped:
            self.start_cameras()
            return
        try:
            self.controller.stop(restart=True)
        except CommandError:
            pass

    def update_displays(self) -> None:
        if found := connected_displays():
            self.controller.update_displays(found)

    def quit(self) -> None:
        self.timer.stop()
        self.head_movement.stop()
        self.cameras.close()
        self.hotkeys.unregister_all()
        self.stage.close()
        for window in self.setup_window, self.settings_window, self.pointer_actions.target:
            if window is not None:
                window.close()
        self.controller.close()
        self.overlay.close()
        if self.tray is not None:
            self.tray.hide()
        self.toast.close()
        self.flyout.close()
        self.qt_app.quit()

    # Commands ----------------------------------------------------------------------

    def _list_commands(self) -> tuple[dict[str, Callable[[], object]], dict[str, Callable[[], object]]]:
        """What each button or menu item does, and what each global shortcut does."""
        pointer, movement = self.pointer_actions, self.head_movement
        return {
            "toggle_dot": self.toggle_dot,
            "fix_offset": pointer.choose_target,
            "undo_offset": pointer.undo,
            "pause": lambda: self.set_paused(True),
            "resume": lambda: self.set_paused(False),
            "setup": lambda: self.open_setup("setup"),
            "match": lambda: self.open_setup("match"),
            "check_fit": lambda: self.open_setup("fit"),
            "fit_screen": lambda: self.open_setup("screen"),
            "reconnect": self.reconnect.now,
            "restore_mode": self.camera_mode.restore,
            "motion": lambda: self.open_settings("cameras").scroll_to_top(),
            "retry_motion": movement.retry,
            "stop_motion": movement.stop,
            "settings": lambda: self.open_settings("general"),
            "shortcuts": lambda: self.open_settings("shortcuts"),
            "wearers": lambda: self.open_settings("wearers"),
            "quit": self.quit,
        }, {
            "toggle_dot": self.toggle_dot,
            "pause": lambda: self.set_paused(not self.paused),
            "fix_offset": pointer.adjust,
            "jump_pointer": pointer.jump,
        }

    def do(self, command: str) -> None:
        if command != "toggle_dot":
            self.flyout.hide()
        self._commands[command]()

    def hotkey(self, action: str) -> None:
        self._hotkey_commands[action]()

    def toggle_dot(self) -> None:
        show = not self.settings["show_dot"]
        self.preferences.change(show_dot=show)
        if not self.flyout.isVisible() and self.settings["show_dot"] == show:
            self.notices.notify("Gaze dot enabled" if show else "Gaze dot hidden",
                                self.status().title if show or self.paused else
                                "Tracking stays on. Pause to close the cameras.", seconds=3.0)

    def set_paused(self, paused: bool) -> None:
        if paused == self.paused:
            return
        self.paused = paused
        if paused:
            self.pointer_actions.close_target()
            self.head_movement.stop()
            self.controller.stop()
            self.notices.notify("Tracking paused", "Closing the cameras. Resume from the tray.", seconds=2.5)
        elif self.setup_needed:
            status = self.status()
            self.notices.notify(status.title, status.detail, seconds=2.0)
        else:
            if self.controller.cameras.state == "stopping":
                self.controller.stop(restart=True)
            else:
                self.start_cameras()
            self.notices.notify("Connecting to the glasses", seconds=2.0)

    # Windows -------------------------------------------------------------------------

    def open_flyout(self) -> None:
        self.flyout.update_view(self.flyout_model())
        self.flyout.open_at(*tray_place(self.tray))

    def flyout_model(self) -> FlyoutModel:
        return FlyoutModel(status=self.status(), wearer_name=self.wearers.shown_name,
                           has_mapping=self.controller.fit.usable, motion=self.head_movement.current() is not None,
                           can_undo=self.pointer_actions.can_undo(), can_point=self.can_point(),
                           failed=tuple(self.hotkeys.failed), paused=self.paused, show_dot=self.settings["show_dot"],
                           setup_needed=self.setup_needed)

    def open_setup(self, mode: Mode = "setup", *, new_wearer: bool = False, automatic: bool = False) -> SetupWindow:
        self.pointer_actions.close_target()
        self.head_movement.stop()
        if self.setup_window is not None and self.stage.active:
            self.stage.focus()
            return self.setup_window
        if self.setup_needed:
            mode = "setup"
        if self.setup_window is not None:
            if not new_wearer and self._setup_covers(self.setup_window.flow, mode):
                _bring_forward(self.setup_window)
                return self.setup_window
            self.setup_window.close()
            if self.setup_needed:
                mode = "setup"
        wearer = None if new_wearer else self.wearers.current()
        self.wearers.adding = new_wearer
        from .setup_window import SetupWindow  # Not at the start, so an everyday start shows the dot sooner.
        linecache.clearcache()
        window = self.setup_window = SetupWindow(self, mode=mode, name=wearer.name if wearer else "",
                                                 automatic=automatic, saved_fit=bool(wearer and wearer.has_mapping))
        window.closed.connect(lambda: self._setup_closed(window))
        _bring_forward(window)
        return window

    def _setup_covers(self, flow: SetupFlow, mode: Mode) -> bool:
        """Whether the open setup window already leads where this mode goes."""
        if mode == "match" and flow.step in ("fit", "screen") and not self.setup.assignment_confirmed():
            flow.recover_identity()
        return flow.mode in (mode, "setup") or flow.step == mode

    def close_setup(self) -> None:
        if self.setup_window is not None:
            self.setup_window.close()

    def _setup_closed(self, window: SetupWindow) -> None:
        if self.setup_window is not window:
            return
        self.setup_window = None
        if self.stage.active:
            self.screen_fit.cancel()
        if self.wearers.end_setup(window.flow):
            return
        if window.flow.mode == "setup" and not window.flow.successful and not self.controller.fit.usable:
            self.suspend_setup()

    def suspend_setup(self) -> None:
        self.setup_suspended = True
        self.controller.stop()

    def open_settings(self, page: str = "general") -> SettingsWindow:
        if self.settings_window is None:
            from .settings_window import SettingsWindow  # Not at the start, like setup.
            linecache.clearcache()
            self.settings_window = SettingsWindow(self, page)
            self.settings_window.closed.connect(self._settings_closed)
        else:
            self.settings_window.show_page(page)
        _bring_forward(self.settings_window)
        return self.settings_window

    def _settings_closed(self) -> None:
        self.settings_window = None

    def reveal(self) -> None:
        """EyeTrack was started again while it runs. Show what the wearer needs now."""
        action = self.status().action
        if self.stage.active:
            self.stage.focus()
        elif self.setup_window is not None:
            self.open_setup(self.setup_window.flow.mode)
        elif action and (self.setup_needed or action in ("match", "fit_screen")):
            self.do(action)
        else:
            self.open_flyout()

    # Tick ------------------------------------------------------------------------------

    def tick(self) -> None:
        now_ns = time.monotonic_ns()
        try:
            self.controller.tick()
        except CommandError:
            pass
        self.reconnect.tick(time.monotonic())
        self._prompt_for_setup()
        self.head_movement.tick()
        self.screen_fit.tick()
        self._tick_setup(now_ns)
        if self.first_dot_ns is None and self.overlay.visible and self.controller.fit.usable:
            self.first_dot_ns = now_ns
        if now_ns >= self._next_status_ns:
            self._next_status_ns = now_ns + self.STATUS_NS
            self.refresh_status(now_ns)
        if time.monotonic() >= self._next_displays:
            self._next_displays = time.monotonic() + self.DISPLAYS_S
            self.update_displays()

    def _tick_setup(self, now_ns: int) -> None:
        window, sim = self.setup_window, self.cameras.sim
        if window is not None and (window.isVisible() or window.flow.screen_phase == "running"):
            window.tick(now_ns)
        if sim is not None and self.setup_window is not None:
            sim.autopilot(self.setup_window.flow, time.monotonic())

    def _prompt_for_setup(self) -> None:
        """Open what the wearer needs once for each session, screen layout, fit warning and wearer."""
        controller = self.controller
        now = controller.cameras.runtime_id, controller.displays, controller.fit.suspect, controller.fit.store
        if controller.cameras.state != "connected" or self.setup_needed or now == self._prompted:
            return
        self._prompted = now
        self.situation.support.forget()
        if self.setup_window is not None:
            return
        if not self.setup.assignment_confirmed():
            self.open_setup("match", automatic=True)
        elif not controller.fit.usable:
            try:
                other_mode = self.camera_mode.saved()
            except OSError:
                self._prompted = None  # The wearer's file is busy. The next frame asks again.
                return
            if other_mode is None:
                self.open_setup("screen", automatic=True)
            elif self.settings_window is None:
                self.notices.other_mode(other_mode)

    def refresh_status(self, now_ns: int) -> None:
        now = self.situation.read(now_ns)
        status = tray_status(now)
        if self.tray is not None:
            self.tray.show_status(status)
        if self.flyout.isVisible():
            self.flyout.update_view(self.flyout_model())
        self.notices.follow(now, status)


def _single_instance(name: str) -> QLocalServer | None:
    """A server that later starts talk to. None when EyeTrack already runs, after asking it to show itself."""
    socket = QLocalSocket()
    socket.connectToServer(name)
    if socket.waitForConnected(300):
        socket.write(b"show")
        socket.waitForBytesWritten(300)
        socket.disconnectFromServer()
        return None
    server = QLocalServer()
    # Windows lets two servers share a name, so a start at this same moment could still slip through.
    # Only one of them can create this memory, which Windows frees when the process ends.
    claim = QSharedMemory(name, server)
    if not claim.create(1) and claim.error() == QSharedMemory.SharedMemoryError.AlreadyExists:
        return None
    QLocalServer.removeServer(name)
    server.listen(name)
    return server


def _instance_name(data: str | None) -> str:
    name = f"EyeTrack-{getpass.getuser()}"
    if data:
        import hashlib
        name += "-" + hashlib.sha256(os.fsencode(Path(data).resolve())).hexdigest()[:16]
    return name


def _reveal_on_request(instance: QLocalServer, shell: TrayApp) -> None:
    def reveal() -> None:
        while instance.hasPendingConnections():
            instance.nextPendingConnection().deleteLater()
        shell.reveal()

    instance.newConnection.connect(reveal)


def _quit_after(seconds: float, shell: TrayApp) -> None:
    def report() -> None:
        first = shell.first_dot_ns
        print(json.dumps({"simulated": True, "first_dot_s": None if first is None else
                          round((first - PROCESS_START_NS) / 1e9, 2)}), flush=True)
        shell.quit()

    QTimer.singleShot(int(seconds * 1000), report)


def _read_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EyeTrack tray app. No recording; images stay in memory.")
    parser.add_argument("--library", help="eyetrack_sdk library (default: the usual build folder)")
    parser.add_argument("--profile", help="camera profile (default: saved one, or .local/cameras.windows.json)")
    parser.add_argument("--simulate", action="store_true", help="Run on a simulated wearer; never opens cameras")
    parser.add_argument("--data", help="Folder for settings and wearers (default: %%APPDATA%%/EyeTrack)")
    parser.add_argument("--measure-seconds", type=float,
                        help="Simulation: quit after this long and print time to first dot")
    parser.add_argument("--detector", choices=DETECTORS, default=DEFAULT_DETECTOR,
                        help="Pupil detector: v9 (native, default) or pure (PuRe-style on OpenCV, with confidence)")
    parser.add_argument("--record-features", metavar="PATH",
                        help="Write per-frame pupil features (numbers only, never images) to a JSON Lines file. "
                             "A reconnect continues in PATH-2, PATH-3, ...")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from ..vision import configure_workers
    configure_workers()
    args = _read_arguments(argv)
    qt_app = QApplication(sys.argv[:1])
    qt_app.setApplicationName("EyeTrack")
    qt_app.setQuitOnLastWindowClosed(False)
    instance = simulate = None
    data = args.data
    if args.simulate:
        from ..sim import SimWorld
        simulate = SimWorld()
        data = data or tempfile.mkdtemp(prefix="eyetrack-sim-")
    else:
        instance = _single_instance(_instance_name(data))
        if instance is None:
            return 0
        if find_library(args.library) is None:
            QMessageBox.critical(None, "EyeTrack", "The EyeTrack library is not built yet.\n\nRun this once in the "
                                 "project folder:\n.venv\\Scripts\\python tools\\verify.py --configuration Release")
            return 1
    start_error_log(Path(data or app_data_dir()))
    shell = TrayApp(qt_app, data_dir=data, library=args.library, profile=args.profile, simulate=simulate,
                    detector=args.detector, record_features=args.record_features)
    if instance is not None:
        _reveal_on_request(instance, shell)
    if args.measure_seconds:
        _quit_after(args.measure_seconds, shell)
    return qt_app.exec()
