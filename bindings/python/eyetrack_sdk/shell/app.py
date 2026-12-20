"""EyeTrack in the tray: one process that owns the cameras, the gaze dot,
global shortcuts, first-run setup and settings.

Launch with no arguments (tools/eyetrack.pyw or EyeTrack.bat): it finds the
SDK library in the usual build folder, reads the existing camera profile if
there is one, and opens setup only when nothing is set up yet.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import getpass
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

PROCESS_START_NS = time.monotonic_ns()

from PySide6.QtCore import QAbstractNativeEventFilter, QObject, QPointF, QRectF, QTimer, Qt
from PySide6.QtGui import QColor, QCursor, QGuiApplication, QIcon, QPainter, QPen, QPixmap
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox, QSystemTrayIcon, QWidget

from .. import Feature, Sdk, load_camera_profile
from ..app_controller import AppController, CommandError
from ..calibration_store import app_data_dir
from ..camera_settings import CameraSettings, connection_stamp
from ..desktop import Display, displays as win32_displays
from ..dot_presenter import DotPresenter, correlation, thumbnail
from ..feature_log import FeatureRecorder
from ..hotkeys import DEFAULT_SHORTCUTS, GlobalHotkeys, StartWithWindows, WM_HOTKEY
from ..onboarding import EYE_ROLES, WinkMatcher, plan_cameras, write_profile
from ..presentation import ReferencePresenter
from ..pupil_detector import DEFAULT_DETECTOR, DETECTORS
from ..status import eye_meters, tray_status
from ..wearers import AppSettings, WearerStore
from . import theme
from .flyout import Flyout, Toast
from .overlay import DotOverlay, ScreenFitStage, physical_rect
from .settings_window import SettingsWindow
from .setup_window import SetupWindow
from .widgets import draw_icon

REPO = Path(__file__).resolve().parents[4]
LIBRARY_CANDIDATES = tuple(REPO / ".build" / preset / configuration / "eyetrack_sdk.dll"
                           for preset in ("windows-msvc", "windows-clangcl")
                           for configuration in ("Release", "Debug"))
LEGACY_PROFILE = REPO / ".local" / "cameras.windows.json"
MOTION = {"steady": (0.5, 0.6), "balanced": (DotPresenter.DEAD_ZONE_DEG, DotPresenter.SMOOTHING["min_cutoff"]),
          "responsive": (0.15, 2.0)}
RECONNECT_BACKOFF_S = (1, 2, 4, 8, 10)


def find_library(explicit=None):
    for candidate in (explicit, os.environ.get("EYETRACK_LIBRARY"), *LIBRARY_CANDIDATES):
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    return None


class _Idle:
    """ReferencePresenter's after_idle on Qt: runs after the paint it follows."""

    def after_idle(self, function):
        QTimer.singleShot(0, function)


class _Pointer:
    """Physical mouse pointer position (per-monitor DPI aware under Qt)."""

    def __init__(self):
        self.user32 = None
        if sys.platform == "win32" and QGuiApplication.platformName() == "windows":
            from ctypes import wintypes as wt
            self.user32 = ct.WinDLL("user32", use_last_error=True)
            self.user32.GetCursorPos.argtypes = [ct.POINTER(wt.POINT)]
            self.user32.SetCursorPos.argtypes = [ct.c_int, ct.c_int]
            self._point = wt.POINT

    def get(self):
        if self.user32 is not None:
            point = self._point()
            if self.user32.GetCursorPos(ct.byref(point)):
                return (point.x, point.y)
        position = QCursor.pos()
        return (position.x(), position.y())

    def set(self, point):
        if self.user32 is not None:
            return bool(self.user32.SetCursorPos(int(round(point[0])), int(round(point[1]))))
        QCursor.setPos(int(round(point[0])), int(round(point[1])))
        return True


class _HotkeyFilter(QAbstractNativeEventFilter):
    def __init__(self, shell):
        super().__init__()
        self.shell = shell

    def nativeEventFilter(self, event_type, message):
        if bytes(event_type) != b"windows_generic_MSG":
            return False, 0
        from ctypes import wintypes as wt
        msg = wt.MSG.from_address(int(message))
        if msg.message != WM_HOTKEY:
            return False, 0
        action = self.shell.hotkeys.action(msg.message, int(msg.wParam))
        if action:
            QTimer.singleShot(0, lambda: self.shell.hotkey(action))
            return True, 0
        return False, 0


def tray_icon_image(color, dark_taskbar):
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    draw_icon(painter, "eye", QRectF(4, 6, 52, 52), "#ffffff" if dark_taskbar else "#1b1b1b", 1.7)
    p = theme.current()
    painter.setPen(QPen(QColor("#202020" if dark_taskbar else "#f3f3f3"), 5))
    painter.setBrush(QColor(p.status(color)))
    painter.drawEllipse(QPointF(49, 49), 10, 10)
    painter.end()
    return QIcon(pixmap)


def dark_taskbar():
    if sys.platform != "win32":
        return False
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as key:
            return winreg.QueryValueEx(key, "SystemUsesLightTheme")[0] == 0
    except OSError:
        return True


class TrayApp(QObject):
    """Owns everything on the UI thread. Every effect the setup flow needs
    goes through the env methods at the bottom, so tests can drive it."""
    TICK_MS = 16
    STATUS_MS = 200

    def __init__(self, qt_app, *, data_dir=None, library=None, profile=None, simulate=None,
                 pointer=None, hotkeys=None, login=None, tray=True, start=True,
                 detector=DEFAULT_DETECTOR, record_features=None):
        super().__init__()
        self.qt_app = qt_app
        self.data = Path(data_dir or app_data_dir())
        self.sim = simulate
        self.settings = AppSettings(self.data / "settings.json")
        self.wearers = WearerStore(self.data / "wearers")
        self.profile_path = Path(profile) if profile else self._find_profile()
        self.library = library
        self.detector = detector
        self.record_features = Path(record_features) if record_features else None
        self._feature_sessions = 0
        self.sdk = None
        self.pointer = pointer or _Pointer()
        self.hotkeys = hotkeys or GlobalHotkeys()
        self.login = login or StartWithWindows()
        self.paused = False
        self.setup_window = self.settings_window = None
        self.toast = Toast()
        self.toast.action.connect(self.do)
        self.flyout = Flyout()
        self.flyout.action.connect(self.do)
        self.wearers_open = False
        self.measure = {"start_ns": PROCESS_START_NS}
        self._reconnect = {"attempt": 0, "at": None}
        self._lost_since = self._lost_notified = None
        self._fault_notified = False
        self._weak = {}
        self._rematch = {"samples": {}, "next": 0, "decided": None, "matcher": WinkMatcher(), "asked": False,
                         "sequences": {}}
        self._status = None
        self.overlay = DotOverlay(style=self.settings["dot_style"], size=self.settings["dot_size"],
                                  opacity=self.settings["dot_opacity"],
                                  hide_from_capture=self.settings["hide_from_capture"])
        self.overlay.hidden_by_user = not self.settings["show_dot"]
        self.stage = ScreenFitStage(self._cancel_screen_fit)
        self.camera_settings = None
        self.controller = AppController(self._make_runtime, reference=ReferencePresenter(_Idle(), self.stage),
                                        dot_marker=self.overlay, fiducials=None)
        self.controller.output_enabled = False
        self._apply_motion()
        wearer = self.current_wearer()
        if wearer is not None:
            self.controller.calibration_store = wearer.store
        if self.profile_path.is_file():
            self._open_camera_settings()
        self.update_displays()
        theme.refresh()
        self.qt_app.setStyleSheet(theme.stylesheet())
        self.qt_app.styleHints().colorSchemeChanged.connect(self._theme_changed)
        for signal in (self.qt_app.screenAdded, self.qt_app.screenRemoved):
            signal.connect(lambda *_: QTimer.singleShot(200, self.update_displays))
        self.tray = None
        if tray and QSystemTrayIcon.isSystemTrayAvailable():
            self._build_tray()
        self._hotkey_window = QWidget()
        self._hotkey_filter = None
        if QGuiApplication.platformName() == "windows" and sys.platform == "win32":
            self._hotkey_filter = _HotkeyFilter(self)
            self.qt_app.installNativeEventFilter(self._hotkey_filter)
            self.hotkeys.register(int(self._hotkey_window.winId()), DEFAULT_SHORTCUTS)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(self.TICK_MS)
        self._next_status = 0
        self._next_displays = time.monotonic() + 2
        if start:
            self.startup()

    # Startup -----------------------------------------------------------------

    def _find_profile(self):
        own = self.data / "cameras.json"
        if own.is_file() or self.sim is not None:
            return own
        return LEGACY_PROFILE if LEGACY_PROFILE.is_file() else own

    @property
    def setup_needed(self):
        return self.current_wearer() is None or not self.profile_path.is_file()

    def startup(self):
        """Everyday start opens the cameras at once (zero clicks); a first
        run opens setup."""
        if self.setup_needed:
            self.open_setup("setup")
        else:
            self._start_cameras()
            self._apply_login_default()

    def _apply_login_default(self):
        if self.settings["login_applied"] or not self.login.available or self.sim is not None:
            return
        try:
            self.login.set(self.settings["start_at_login"], self.start_command())
            self.settings.set(login_applied=True)
        except OSError:
            pass

    @staticmethod
    def start_command():
        executable = Path(sys.executable)
        windowless = executable.with_name("pythonw.exe")
        runner = windowless if windowless.is_file() else executable
        return f'"{runner}" "{REPO / "tools" / "eyetrack.pyw"}"'

    def _sdk(self):
        if self.sdk is None:
            library = find_library(self.library)
            if library is None:
                raise RuntimeError("The EyeTrack library is not built yet. Run: python tools/verify.py "
                                   "--configuration Release")
            self.sdk = Sdk(library)
            if not self.sdk.features & Feature.LIVE_CAPTURE:
                raise RuntimeError("This build has no live camera backend.")
        return self.sdk

    def enumerate_cameras(self):
        if self.sim is not None:
            return self.sim.cameras()
        from ..capture import CaptureApi
        return CaptureApi(self._sdk()).cameras()

    def _open_camera_settings(self):
        read = self.sim.connection if self.sim is not None else connection_stamp
        self.camera_settings = CameraSettings(self.profile_path, self.enumerate_cameras, read_connection=read)
        self.controller.camera_settings = self.camera_settings

    def _make_runtime(self):
        settings = self.camera_settings
        if settings is None:
            raise RuntimeError("No camera profile yet. Run setup.")
        current, connections, confirmed = settings.begin_session(refresh=self.sim is not None)
        if self.sim is not None:
            from ..sim import SimRuntime
            api = None
            library = find_library(self.library)
            if library is not None:
                from ..experimental import ExperimentalApi
                api = ExperimentalApi(Sdk(library))
            return SimRuntime(self.sim, current, eye_mode=settings.eye_mode, assignment_confirmed=confirmed,
                              camera_connections=connections, fit_api=api)
        from ..runtime import TrackingRuntime
        platform = {"win32": "windows", "darwin": "macos"}.get(sys.platform)
        if any(config.platform != platform for config in current):
            raise ValueError("The camera profile is for a different operating system")
        feature_log = None
        if self.record_features is not None:
            self._feature_sessions += 1
            path = self.record_features
            if self._feature_sessions > 1:
                path = path.with_name(f"{path.stem}-{self._feature_sessions}{path.suffix}")
            feature_log = FeatureRecorder(path)
        return TrackingRuntime(self._sdk(), current, eye_mode=settings.eye_mode, assignment_confirmed=confirmed,
                               eye_only=True, refresh_cameras=settings.refresh,
                               camera_connections=connections,
                               connection_check=lambda: settings.connections(current) == connections,
                               feature_log=feature_log, detector=self.detector)

    def _start_cameras(self):
        if self.paused or self.controller.runtime is not None or self.controller._closing_worker is not None:
            return
        try:
            self.controller.start()
        except CommandError:
            pass

    # Displays and theme --------------------------------------------------------

    def update_displays(self):
        if sys.platform == "win32" and QGuiApplication.platformName() == "windows":
            try:
                found = win32_displays(None)
            except OSError:
                return
        else:
            primary = QGuiApplication.primaryScreen()
            found = tuple(Display(screen.name() or f"screen{index}", *physical_rect(screen),
                                  screen is primary)
                          for index, screen in enumerate(QGuiApplication.screens()))
        if found:
            self.controller.update_displays(found)

    def _theme_changed(self, *_):
        theme.refresh()
        self.qt_app.setStyleSheet(theme.stylesheet())
        self._status = None
        for window in (self.setup_window, self.settings_window):
            if window is not None:
                window.update()

    # Tray ----------------------------------------------------------------------

    def _build_tray(self):
        self.tray = QSystemTrayIcon(tray_icon_image("neutral", dark_taskbar()), self)
        self.tray.setToolTip("EyeTrack")
        self.tray.activated.connect(self._tray_activated)
        self.menu = QMenu()
        self.menu.aboutToShow.connect(self._fill_menu)
        self.tray.setContextMenu(self.menu)
        self.tray.show()

    def _fill_menu(self):
        self.menu.clear()
        status = self._status or {}
        if status.get("action"):
            self.menu.addAction(status["action_label"], lambda: self.do(status["action"]))
            self.menu.addSeparator()
        dot = self.menu.addAction("Show gaze dot", lambda: self.do("toggle_dot"))
        dot.setCheckable(True)
        dot.setChecked(self.settings["show_dot"])
        self.menu.addAction("Fix offset\tCtrl+Alt+Space", lambda: self.do("fix_offset"))
        self.menu.addAction("Check fit", lambda: self.do("check_fit"))
        self.menu.addAction("Resume tracking" if self.paused else "Pause tracking", lambda: self.do("pause"))
        self.menu.addSeparator()
        self.menu.addAction("Settings", lambda: self.do("settings"))
        self.menu.addAction("Quit EyeTrack", lambda: self.do("quit"))

    def _tray_activated(self, reason):
        if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick):
            self.open_flyout()

    def _tray_screen(self):
        anchor = self.tray.geometry() if self.tray else None
        screen = (QGuiApplication.screenAt(anchor.center()) if anchor is not None and anchor.isValid() else None)
        return anchor, screen or QGuiApplication.primaryScreen()

    def open_flyout(self):
        self.wearers_open = False
        self.flyout.update_view(self.flyout_model())
        anchor, screen = self._tray_screen()
        from PySide6.QtCore import QRect
        self.flyout.open_at(anchor or QRect(), screen)

    def flyout_model(self):
        wearer = self.current_wearer()
        return {"status": self.status(), "meters": eye_meters(self.controller.state.get("cameras") or {}),
                "wearer_name": wearer.name if wearer else None,
                "wearer_first": wearer.first_name if wearer else None,
                "wearers": [(item.id, item.name) for item in self.wearers.list()],
                "wearers_open": self.wearers_open, "paused": self.paused, "show_dot": self.settings["show_dot"],
                "setup_needed": self.setup_needed}

    def notify(self, title, text="", kind="info", actions=(), seconds=4.0):
        _, screen = self._tray_screen()
        self.toast.notify(title, text, kind=kind, actions=actions, seconds=seconds, screen=screen)

    # Commands ------------------------------------------------------------------

    def do(self, action):
        if action.startswith("wearer:"):
            self.use_wearer(action.split(":", 1)[1])
            self.flyout.hide()
            return
        if action == "wearers":
            self.wearers_open = not self.wearers_open
            self.flyout.update_view(self.flyout_model())
            return
        if action not in ("toggle_dot",):
            self.flyout.hide()
        if action in ("toggle_dot", "fix_offset", "jump_pointer", "pause"):
            self.hotkey(action)
        elif action == "resume":
            self.hotkey("pause")
        elif action == "check_fit":
            self.open_setup("fit")
        elif action == "match":
            self.open_setup("match")
        elif action in ("setup", "add_wearer"):
            self.open_setup("setup", new_wearer=action == "add_wearer")
        elif action == "fit_screen":
            self.open_setup("screen")
        elif action == "reconnect":
            self._reconnect = {"attempt": 0, "at": None}
            self._restart_cameras()
        elif action == "settings":
            self.open_settings()
        elif action == "quit":
            self.quit()

    def hotkey(self, action):
        if action == "toggle_dot":
            show = not self.settings["show_dot"]
            self.set_setting(show_dot=show)
            self.notify("Gaze dot shown" if show else "Gaze dot hidden",
                        "" if show else "Tracking continues. Ctrl+Alt+G shows it again", seconds=2.0)
        elif action == "pause":
            self.paused = not self.paused
            if self.paused:
                self.controller.stop()
                self.notify("Tracking paused", "The cameras are closed. Ctrl+Alt+P resumes", kind="info", seconds=2.5)
            else:
                self._start_cameras()
                self.notify("Tracking resumed", seconds=2.0)
        elif action == "fix_offset":
            self.fix_offset()
        elif action == "jump_pointer":
            self.jump_pointer()
        self._status = None

    def fix_offset(self):
        try:
            offset = self.controller.fix_offset(self.pointer.get())
        except CommandError as error:
            self.notify("Offset not changed", str(error), kind="warning")
            return None
        store = self.controller.calibration_store
        if store is not None:
            try:
                store.save_offset(offset)
            except OSError as error:
                self.notify("Offset fixed for now", f"It could not be saved: {error}", kind="warning")
                return offset
        self.notify("Offset fixed", "The dot now lines up with where you looked. Saved for this wearer",
                    kind="success", seconds=2.5)
        return offset

    def jump_pointer(self):
        if not self.settings["jump_pointer"]:
            self.notify("Jump pointer is off", "Turn it on in Settings, Shortcuts", seconds=2.5)
            return None
        target = self.controller.gaze_pixel()
        if target is None:
            self.notify("Pointer not moved", "EyeTrack can't see your eyes right now", kind="warning", seconds=2.5)
            return None
        self.pointer.set(target)
        return target

    def _restart_cameras(self):
        if self.paused or self.camera_settings is None:
            return
        if self.controller.runtime is None and self.controller._closing_worker is None:
            self._start_cameras()
        else:
            try:
                self.controller.stop(restart=True)
            except CommandError:
                pass

    def quit(self):
        self.timer.stop()
        self.hotkeys.unregister_all()
        self.stage.close()
        for window in (self.setup_window, self.settings_window):
            if window is not None:
                window.close()
        self.controller.close()
        self.overlay.close()
        if self.tray is not None:
            self.tray.hide()
        self.toast.close()
        self.flyout.close()
        self.qt_app.quit()

    # Wearers and settings --------------------------------------------------------

    def current_wearer(self):
        wearer_id = self.settings["wearer"]
        wearer = self.wearers.get(wearer_id) if wearer_id else None
        if wearer is None:
            listed = self.wearers.list()
            if len(listed) == 1 and wearer_id is None:
                wearer = listed[0]
        return wearer

    def wearer_list(self):
        return self.wearers.list()

    def use_wearer(self, wearer_id):
        wearer = self.wearers.get(wearer_id)
        if wearer is None:
            return
        self.settings.set(wearer=wearer.id)
        self.wearers.touch(wearer.id)
        self.controller.use_calibration_store(wearer.store)
        self._rematch["decided"] = None
        self.notify(f"Wearer: {wearer.name}", f"{wearer.first_name}'s saved setup is loaded", seconds=2.5)

    def delete_wearer(self, wearer_id):
        self.wearers.delete(wearer_id)
        if self.settings["wearer"] == wearer_id:
            remaining = self.wearers.list()
            self.settings.set(wearer=remaining[0].id if remaining else None)
            self.controller.use_calibration_store(remaining[0].store if remaining else None)

    def set_setting(self, **changes):
        self.settings.set(**changes)
        if {"dot_style", "dot_size", "dot_opacity", "hide_from_capture"} & set(changes):
            self.overlay.configure(style=self.settings["dot_style"], size=self.settings["dot_size"],
                                   opacity=self.settings["dot_opacity"],
                                   hide_from_capture=self.settings["hide_from_capture"])
        if "show_dot" in changes:
            self.overlay.hidden_by_user = not changes["show_dot"]
            if not changes["show_dot"]:
                self.overlay.hide()
        if "motion" in changes:
            self._apply_motion()
        self._status = None

    def _apply_motion(self):
        dead_zone, cutoff = MOTION[self.settings["motion"]]
        presenter = self.controller.dot_presenter
        presenter.DEAD_ZONE_DEG = dead_zone
        presenter.SMOOTHING = {**DotPresenter.SMOOTHING, "min_cutoff": cutoff}
        presenter.reset()

    def start_at_login(self):
        return bool(self.login.available and self.login.command())

    def login_available(self):
        return self.login.available and self.sim is None

    def set_start_at_login(self, enabled):
        try:
            self.login.set(enabled, self.start_command())
            self.settings.set(start_at_login=enabled, login_applied=True)
        except OSError as error:
            self.notify("Could not change Start with Windows", str(error), kind="warning")

    def hotkey_failures(self):
        return dict(self.hotkeys.failed)

    def eye_mode(self):
        return self.camera_settings.eye_mode if self.camera_settings else "detail"

    def set_eye_mode(self, mode):
        if self.camera_settings is None or mode == self.camera_settings.eye_mode:
            return
        try:
            self.controller.run("camera_mode", mode=mode)
        except (CommandError, ValueError) as error:
            self.notify("Camera mode not changed", str(error), kind="warning")

    def accuracy_deg(self):
        if not self.controller.has_mapping:
            return None
        presenter = self.controller.dot_presenter
        return max(presenter.base_error_px, presenter.MIN_HALO_PX) / presenter.PIXELS_PER_DEGREE

    def camera_row(self, role):
        config = next((item for item in (self.camera_settings.profile if self.camera_settings else ())
                       if item.role == role), None)
        if config is None:
            return ("Not set up", "Not found", "neutral") if role == "world" else ("Not set up", "Run setup", "neutral")
        device = "…" + config.device_instance_id[-10:]
        if role == "world":
            return device, "Found, not used yet", "neutral"
        row = (self.controller.state.get("cameras") or {}).get(role) or {}
        state = row.get("status_state") or row.get("tracking_state")
        mode = "Wide 30 Hz" if self.eye_mode() == "detail" else "Fast"
        if self.paused:
            return f"{device} · {mode}", "Paused", "neutral"
        if self.controller.connection_state == "error":
            return f"{device} · {mode}", "Disconnected", "danger"
        return f"{device} · {mode}", {"tracking": "Tracking", "stale": "No images"}.get(state, "Searching"), \
            "success" if state == "tracking" else "warning" if state else "neutral"

    def diagnostics(self):
        cameras = self.controller.state.get("cameras") or {}

        def value(role, key, fmt):
            row = cameras.get(role) or {}
            item = row.get(key)
            return fmt(item) if isinstance(item, (int, float)) else "—"

        reasons = {}
        for role in EYE_ROLES:
            counts = (cameras.get(role) or {}).get("reasons") or {}
            top = sorted(counts.items(), key=lambda item: -item[1])[:2]
            reasons[role] = ", ".join(f"{name.replace('_', ' ')} {count}" for name, count in top) or "None"
        rows = [("Capture rate", "capture_hz", lambda v: f"{v:.1f} Hz"),
                ("Processing rate", "processing_hz", lambda v: f"{v:.1f} Hz"),
                ("Detection, last 2 s", "recent_pupil_support", lambda v: f"{v * 100:.0f}%"),
                ("Input age", "current_input_age_ms", lambda v: f"{v:.0f} ms"),
                ("Frames skipped", "sdk_skipped_frames", lambda v: f"{v:.0f}"),
                ("Losses / reacquired", "losses", lambda v: f"{v:.0f}")]
        result = [(name, value("left_eye", key, fmt), value("right_eye", key, fmt)) for name, key, fmt in rows]
        result.append(("Loss reasons", reasons["left_eye"], reasons["right_eye"]))
        dot = (self.controller.state.get("output") or {}).get("dot") or {}
        result.append(("Gaze dot", dot.get("state", "off"), f"halo {dot.get('halo_px', 0):.0f} px"
                       if dot else ""))
        return result

    def report_text(self):
        lines = ["EyeTrack diagnostics (numbers only, no images)",
                 f"Connection: {self.controller.connection_state}",
                 f"Simulated: {self.sim is not None}"]
        lines += [f"{name}: left {left}, right {right}" for name, left, right in self.diagnostics()]
        return "\n".join(lines)

    # Windows -------------------------------------------------------------------

    def open_setup(self, mode="setup", new_wearer=False):
        if self.setup_window is not None:
            if self.setup_window.flow.mode == mode and not new_wearer:
                self.setup_window.show()
                self.setup_window.raise_()
                self.setup_window.activateWindow()
                return self.setup_window
            self.setup_window.close()
        if mode != "setup" and self.setup_needed:
            mode = "setup"
        wearer = self.current_wearer()
        name = "" if new_wearer or wearer is None or mode == "setup" and new_wearer else (wearer.name if wearer else "")
        if mode == "setup" and not new_wearer and wearer is not None:
            name = wearer.name
        window = SetupWindow(self, mode=mode, name=name)
        window.closed.connect(lambda w=window: self._setup_closed(w))
        self.setup_window = window
        window.show()
        window.raise_()
        window.activateWindow()
        return window

    def _setup_closed(self, window):
        if self.setup_window is window:
            self.setup_window = None
        self._status = None
        if self.stage.active:
            self._cancel_screen_fit()

    def open_settings(self, page="general"):
        if self.settings_window is None:
            self.settings_window = SettingsWindow(self, page)
            self.settings_window.destroyed.connect(lambda: setattr(self, "settings_window", None))
            self.settings_window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        else:
            self.settings_window.show_page(page)
        self.settings_window.show()
        self.settings_window.raise_()
        self.settings_window.activateWindow()
        return self.settings_window

    # Tick ----------------------------------------------------------------------

    def tick(self):
        now = time.monotonic_ns()
        try:
            self.controller.tick()
        except CommandError:
            pass
        self._auto_reconnect()
        self._rematch_eyes(now)
        if self.stage.active:
            self._update_stage()
        if self.setup_window is not None and self.setup_window.isVisible() or (
                self.setup_window is not None and self.setup_window.flow.screen_phase == "running"):
            self.setup_window.tick(now)
        if self.sim is not None and self.setup_window is not None:
            self.sim.autopilot(self.setup_window.flow, time.monotonic())
        if "first_dot_ns" not in self.measure and self.overlay.visible and self.controller.has_mapping:
            self.measure["first_dot_ns"] = now
        if now >= self._next_status:
            self._next_status = now + self.STATUS_MS * 1_000_000
            self._refresh_status(now)
        if time.monotonic() >= self._next_displays:
            self._next_displays = time.monotonic() + 2
            self.update_displays()

    def _auto_reconnect(self):
        controller = self.controller
        if self.paused or controller.wants_quit or self.camera_settings is None or self.setup_needed:
            return
        if controller.connection_state == "connected":
            self._reconnect["attempt"] = 0
            self._reconnect["at"] = None
            return
        if controller.connection_state not in ("error", "stopped") or controller._closing_worker is not None:
            return
        now = time.monotonic()
        if self._reconnect["at"] is None:
            delay = RECONNECT_BACKOFF_S[min(self._reconnect["attempt"], len(RECONNECT_BACKOFF_S) - 1)]
            self._reconnect["at"] = now + delay
            return
        if now >= self._reconnect["at"]:
            self._reconnect["attempt"] += 1
            self._reconnect["at"] = None
            self._restart_cameras()

    REMATCH_MARGIN = 0.15
    REMATCH_MIN = 0.6

    def _eye_thumbnails(self):
        runtime = self.controller.runtime
        result = {}
        with runtime.lock:
            entries = {role: runtime.previews.get(role) for role in EYE_ROLES}
        for role, entry in entries.items():
            if entry is None:
                continue
            frame = entry[0]
            meta = frame.metadata
            result[role] = thumbnail(frame.data, meta.width, meta.height, frame.row_stride, meta.pixel_format)
        return result

    def _rematch_eyes(self, now):
        """After a replug, recognise each eye from its saved fingerprint; if
        that is unsure, ask for a wink without opening a window."""
        runtime, state = self.controller.runtime, self._rematch
        if (runtime is None or self.controller.connection_state != "connected" or
                getattr(runtime, "assignment_confirmed", True) or self.camera_settings is None):
            state["samples"], state["decided"], state["asked"] = {}, None, False
            return
        if self.setup_window is not None and self.setup_window.flow.step == "match":
            return
        if not self.views_ready():
            return
        wearer = self.current_wearer()
        saved = (wearer.store.metadata().get("eyes") if wearer else None) or {}
        if state["decided"] is None and all(isinstance(saved.get(role), list) for role in EYE_ROLES):
            if now >= state["next"]:
                state["next"] = now + 100_000_000
                for role, thumb in self._eye_thumbnails().items():
                    if thumb is not None:
                        state["samples"].setdefault(role, []).append(thumb)
            if all(len(state["samples"].get(role, ())) >= 8 for role in EYE_ROLES):
                mean = {role: [sum(values) / len(values) for values in zip(*state["samples"][role])]
                        for role in EYE_ROLES}
                state["decided"] = decide_rematch(mean, saved, self.REMATCH_MIN, self.REMATCH_MARGIN)
                state["samples"] = {}
                if state["decided"] in ("same", "swapped"):
                    self._apply_match(state["decided"] == "swapped", silent=True)
                    return
        elif state["decided"] is None:
            state["decided"] = "unknown"
        if state["decided"] == "unknown":
            if not state["asked"]:
                state["asked"] = True
                self.notify("Close your left eye for a second", "The eye cameras were replugged. "
                            "A wink tells EyeTrack which is which", seconds=8)
            for role in EYE_ROLES:
                observation = runtime.observations.get(role)
                if observation is not None and state["sequences"].get(role) != observation.sequence:
                    state["sequences"][role] = observation.sequence
                    state["matcher"].observe(role, observation.point is not None, now)
            closed = state["matcher"].closed_eye(now)
            if closed:
                state["matcher"].reset()
                self._apply_match(closed == "right_eye", silent=False)

    def _apply_match(self, swap, *, silent):
        try:
            if swap:
                self.controller.run("swap_eyes")
                self._rematch["decided"] = "pending_confirm"
                self._pending_confirm = True
                return
            self.confirm_eyes()
        except (CommandError, ValueError, RuntimeError):
            return
        if not silent:
            self.notify("Eyes matched", "Tracking continues", kind="success", seconds=2.0)

    def _update_stage(self):
        state = self.controller.state.get("calibration") or {}
        collection = state.get("collection") or {}
        number = collection.get("target") or (0, 0)
        self.stage.set_progress(max(0, (number[0] if number else 1) - 1), number[1] if number else 0,
                                collection.get("phase"))
        if state.get("stage") not in ("calibrate", "validate"):
            self.stage.close()

    def status_context(self, now_ns):
        controller = self.controller
        state = controller.state
        runtime = controller.runtime
        dot = (state.get("output") or {}).get("dot") or {}
        dot_state = dot.get("state")
        if dot_state == "lost":
            self._lost_since = self._lost_since or now_ns
        else:
            self._lost_since = None
        stage = (state.get("calibration") or {}).get("stage")
        one_eye = None
        if runtime is not None and dot_state == "one_eye":
            with runtime.lock:
                seen = [role for role in EYE_ROLES
                        if runtime.observations.get(role) is not None and runtime.observations[role].point]
            one_eye = seen[0] if len(seen) == 1 else None
        cameras = state.get("cameras") or {}
        weak = None
        for role in EYE_ROLES:
            support = (cameras.get(role) or {}).get("recent_pupil_support")
            if isinstance(support, (int, float)):
                history = self._weak.setdefault(role, [])
                history.append((now_ns, support))
                while history and now_ns - history[0][0] > 60e9:
                    history.pop(0)
        averages = {role: sum(value for _, value in rows) / len(rows) for role, rows in self._weak.items()
                    if rows and now_ns - rows[0][0] >= 30e9}
        for role, average in averages.items():
            other = averages.get(EYE_ROLES[1 - EYE_ROLES.index(role)])
            if average < 0.6 and other is not None and other >= 0.8:
                weak = role
        error = (state.get("connection") or {}).get("error") or ""
        return {"setup_needed": self.setup_needed, "paused": self.paused,
                "connection": controller.connection_state, "retrying": not self.paused,
                "no_cameras": "could not open" in error.lower() and "found" in error.lower(),
                "camera_busy": "in use" in error.lower(),
                "confirmed": getattr(runtime, "assignment_confirmed", True) if runtime else True,
                "calibrating": stage in ("calibrate", "validate"), "has_mapping": controller.has_mapping,
                "dot_state": dot_state, "dot_hidden": not self.settings["show_dot"],
                "offscreen": bool(dot.get("edge")), "one_eye": one_eye, "weak_eye": weak,
                "lost_for_s": (now_ns - self._lost_since) / 1e9 if self._lost_since else 0,
                "accuracy_deg": self.accuracy_deg()}

    def status(self):
        if self._status is None:
            self._status = tray_status(self.status_context(time.monotonic_ns()))
        return self._status

    def _refresh_status(self, now_ns):
        context = self.status_context(now_ns)
        status = tray_status(context)
        if getattr(self, "_pending_confirm", False) and self.views_ready():
            try:
                self.confirm_eyes()
                self._pending_confirm = False
            except (CommandError, ValueError, RuntimeError):
                pass
        changed = status != self._status
        self._status = status
        if self.tray is not None and changed:
            self.tray.setIcon(tray_icon_image(status["color"], dark_taskbar()))
            self.tray.setToolTip(f"EyeTrack · {status['title']}")
        if self.flyout.isVisible():
            self.flyout.update_view(self.flyout_model())
        if context["dot_state"] == "lost" and context["lost_for_s"] >= 10 and not self._lost_notified:
            self._lost_notified = True
            self.notify("Can't see your eyes", "The dot is holding its last position. Check fit if the "
                        "glasses moved", kind="warning", actions=(("check_fit", "Check fit"),), seconds=8)
        elif context["dot_state"] != "lost":
            self._lost_notified = False
        if context["connection"] == "error" and not self._fault_notified and not self.setup_needed:
            self._fault_notified = True
            self.notify("Eye cameras disconnected", "EyeTrack keeps trying and keeps your setup",
                        kind="danger", actions=(("reconnect", "Reconnect now"),), seconds=8)
        elif context["connection"] == "connected":
            self._fault_notified = False

    # Setup flow environment --------------------------------------------------------

    def cameras(self):
        try:
            return self.enumerate_cameras()
        except (OSError, RuntimeError, ValueError):
            return ()

    def saved_profile(self):
        try:
            return load_camera_profile(self.profile_path) if self.profile_path.is_file() else None
        except (OSError, ValueError):
            return None

    def wearer_name(self, name):
        return self.wearers.clean_name(name)

    def display_count(self):
        return len(self.controller.displays)

    def begin(self, plan, name):
        wearer = self.wearers.create(name)
        self.settings.set(wearer=wearer.id)
        self.wearers.touch(wearer.id)
        if self.controller.calibration_store is None or self.controller.calibration_store.wearer != wearer.id:
            self.controller.use_calibration_store(wearer.store)
        changed = not plan.from_profile
        if changed:
            target = self.data / "cameras.json"
            write_profile(target, plan, saved=self.saved_profile())
            self.profile_path = target
            state_path = target.with_name(target.stem + ".settings.json")
            state_path.unlink(missing_ok=True)
        if changed or self.camera_settings is None:
            self._open_camera_settings()
        if self.controller.runtime is None and self.controller._closing_worker is None:
            self.paused = False
            self._start_cameras()
        elif changed:
            self.controller.stop(restart=True)

    def assignment_confirmed(self):
        runtime = self.controller.runtime
        return bool(runtime is not None and self.controller.connection_state == "connected" and
                    getattr(runtime, "assignment_confirmed", True))

    def observations(self):
        runtime = self.controller.runtime
        if runtime is None or self.controller.connection_state != "connected":
            return {}
        with runtime.lock:
            return {role: (observation.sequence, observation.point)
                    for role, observation in runtime.observations.items() if role in EYE_ROLES}

    def views_ready(self):
        runtime = self.controller.runtime
        return bool(runtime is not None and self.controller.connection_state == "connected" and
                    runtime.camera_views_ready())

    def swap_eyes(self):
        self.controller.run("swap_eyes")

    def confirm_eyes(self):
        self.controller.run("confirm_cameras")
        wearer = self.current_wearer()
        thumbs = self._eye_thumbnails() if self.controller.runtime is not None else {}
        if wearer is not None and all(thumbs.get(role) for role in EYE_ROLES):
            wearer.store.update_metadata(eyes={role: [round(value) for value in thumbs[role]]
                                               for role in EYE_ROLES})
        self._rematch["decided"] = None

    def view(self, role):
        views = self.controller.eye_views
        if views is None:
            return None
        try:
            return views.get(role)
        except ValueError:
            return None

    def select_pupil(self, view, x, y):
        self.controller.run("select_pupil", role=view.role, sequence=view.sequence, generation=view.generation,
                            x=float(x), y=float(y))

    def has_mapping(self):
        return self.controller.has_mapping

    def start_screen_fit(self):
        if not self.views_ready():
            raise ValueError("The eye cameras are still starting. Try again in a moment.")
        self.stage.open()
        try:
            self.controller.run("calibrate", world=False)
        except (CommandError, ValueError):
            self.stage.close()
            raise
        self.measure.setdefault("screen_fit_started_ns", time.monotonic_ns())

    def screen_fit_state(self):
        runtime = self.controller.runtime
        if runtime is None:
            self.stage.close()
            return "failed", "The eye cameras stopped. Start again when they are back."
        with runtime.lock:
            stage, message = runtime.session.stage, runtime.session.message
        if stage in ("calibrate", "validate"):
            return "running", None
        self.stage.close()
        if stage == "live" and self.controller.calibration_display is not None:
            self.measure.setdefault("screen_fit_done_ns", time.monotonic_ns())
            return "passed", None
        if "cancel" in (message or "").lower():
            return "failed", "Stopped. Start again when you are ready."
        return "failed", message or "The fit did not pass. Start again when you are ready."

    def _cancel_screen_fit(self):
        try:
            self.controller.run("cancel")
        except CommandError:
            pass
        self.stage.close()

    def finish(self):
        if self.setup_window is not None:
            mode = self.setup_window.flow.mode
            QTimer.singleShot(0, self.setup_window.close)
            if mode == "setup":
                self.controller.output_enabled = self.controller.has_mapping
                self._apply_login_default()
                self.notify("EyeTrack is in the tray", "It starts with Windows. Click the eye icon any time",
                            kind="success", seconds=5)


def decide_rematch(live, saved, minimum, margin):
    """'same', 'swapped' or 'unknown' from live and saved eye fingerprints."""
    right, left = live["right_eye"], live["left_eye"]
    same = (correlation(right, saved["right_eye"]), correlation(left, saved["left_eye"]))
    crossed = (correlation(right, saved["left_eye"]), correlation(left, saved["right_eye"]))
    if any(value is None for value in same + crossed):
        return "unknown"
    if min(same) >= minimum and all(a - b >= margin for a, b in zip(same, crossed)):
        return "same"
    if min(crossed) >= minimum and all(b - a >= margin for a, b in zip(same, crossed)):
        return "swapped"
    return "unknown"


def _single_instance(name):
    socket = QLocalSocket()
    socket.connectToServer(name)
    if socket.waitForConnected(300):
        socket.write(b"show")
        socket.waitForBytesWritten(300)
        socket.disconnectFromServer()
        return None
    server = QLocalServer()
    QLocalServer.removeServer(name)
    server.listen(name)
    return server


def main(argv=None):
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
    args = parser.parse_args(argv)
    qt_app = QApplication(sys.argv[:1])
    qt_app.setApplicationName("EyeTrack")
    qt_app.setQuitOnLastWindowClosed(False)
    instance = None
    if not args.simulate:
        instance = _single_instance(f"EyeTrack-{getpass.getuser()}")
        if instance is None:
            return 0
    if not args.simulate and find_library(args.library) is None:
        QMessageBox.critical(None, "EyeTrack", "The EyeTrack library is not built yet.\n\nRun this once in the "
                             "project folder:\npython tools/verify.py --configuration Release")
        return 1
    simulate = None
    data = args.data
    if args.simulate:
        from ..sim import SimWorld
        simulate = SimWorld()
        data = data or tempfile.mkdtemp(prefix="eyetrack-sim-")
    shell = TrayApp(qt_app, data_dir=data, library=args.library, profile=args.profile, simulate=simulate,
                    detector=args.detector, record_features=args.record_features)
    if instance is not None:
        instance.newConnection.connect(lambda: (instance.nextPendingConnection(),
                                                shell.open_setup("setup") if shell.setup_needed else
                                                shell.open_flyout()))
    if args.measure_seconds:
        def report():
            first = shell.measure.get("first_dot_ns")
            print(json.dumps({"simulated": True, "first_dot_s": None if first is None else
                              round((first - PROCESS_START_NS) / 1e9, 2)}), flush=True)
            shell.quit()
        QTimer.singleShot(int(args.measure_seconds * 1000), report)
    return qt_app.exec()
