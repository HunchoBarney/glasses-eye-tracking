"""EyeTrack in the tray: one process that owns the cameras, the gaze dot,
global shortcuts, first-run setup and settings.

Launch with no arguments (tools/eyetrack.pyw or EyeTrack.bat): it finds the
SDK library in the usual build folder, reads the existing camera profile if
there is one, and opens setup only when nothing is set up yet.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import getpass
import json
import logging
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
from ..dot_presenter import DotPresenter
from ..error_log import start_error_log
from ..feature_log import FeatureRecorder
from ..hotkeys import DEFAULT_SHORTCUTS, GlobalHotkeys, StartWithWindows, WM_HOTKEY
from ..onboarding import EYE_ROLES, plan_cameras, write_profile
from ..presentation import ReferencePresenter
from ..pupil_detector import DEFAULT_DETECTOR, DETECTORS
from ..status import tray_status
from ..tracking import CalibrationSession
from ..wearers import AppSettings, WearerDraft, WearerStore
from . import theme
from .flyout import Flyout, Toast
from .overlay import AlignScreen, DotOverlay, OffsetTarget, ScreenFitStage, physical_rect
from .settings_window import SettingsWindow
from .setup_window import SetupWindow
from .widgets import app_image, draw_icon

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[4]
LIBRARY_CANDIDATES = tuple(REPO / ".build" / preset / configuration / filename
                           for configuration, filename in (("Release", "eyetrack_sdk.dll"),
                                                           ("Debug", "eyetrack_sdkd.dll"))
                           for preset in ("windows-msvc", "windows-clangcl"))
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
            raise OSError("Windows could not locate the pointer. Try Adjust dot from the tray.")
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
    p = theme.DARK if dark_taskbar else theme.LIGHT
    painter.setPen(QPen(QColor("#202020" if dark_taskbar else "#f3f3f3"), 5))
    painter.setBrush(QColor(theme.SIGNAL if color in ("danger", "warning") else p.status(color)))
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
        self.qt_app.setWindowIcon(QIcon(QPixmap.fromImage(app_image())))
        self.data = Path(data_dir or app_data_dir())
        self._isolated = data_dir is not None or simulate is not None
        self.sim = simulate
        self.settings = AppSettings(self.data / "settings.json")
        self.wearers = WearerStore(self.data / "wearers")
        self.profile_path = Path(profile) if profile else self._find_profile()
        self.library = library
        self.detector = detector
        self.record_features = Path(record_features) if record_features else None
        self._feature_sessions = 0
        self.sdk = None
        if pointer is None and self.sim is not None:
            from ..sim import SimPointer
            pointer = SimPointer()
        self.pointer = _Pointer() if pointer is None else pointer
        self.hotkeys = hotkeys or GlobalHotkeys()
        self.login = login or StartWithWindows()
        if not self.settings["login_applied"]:
            self.settings.values["start_at_login"] = self.start_at_login()
        self.paused = False
        self._adding_wearer = False
        self._draft = None
        self._setup_suspended = False
        self.setup_window = self.settings_window = None
        self.alignment = None
        self.offset_target = self._offset_undo = None
        self.toast = Toast()
        self.toast.action.connect(self.do)
        self.flyout = Flyout()
        self.flyout.action.connect(self.do)
        self.measure = {"start_ns": PROCESS_START_NS}
        self._reconnect = {"attempt": 0, "at": None}
        self._lost_since = self._lost_notified = None
        self._fault_notified = False
        self._weak = {}
        self._prompted_session = None
        self._mode_offer = None
        self._notice_action = None
        self._recovery_scan_at = 0
        self._offered_pair = None
        self._pair_missing = False
        self._fit_cancelled = False
        self._discovery = ThreadPoolExecutor(max_workers=1, thread_name_prefix="eyetrack-discovery")
        self._scan = None
        self.scan_problem = self.profile_problem = None
        self._status = None
        self.overlay = DotOverlay(style=self.settings["dot_style"], size=self.settings["dot_size"],
                                  opacity=self.settings["dot_opacity"],
                                  hide_from_capture=self.settings["hide_from_capture"])
        self.overlay.hidden_by_user = not self.settings["show_dot"]
        self.stage = ScreenFitStage(self._cancel_screen_fit, self._resume_screen_fit)
        self.camera_settings = None
        self.controller = AppController(self._make_runtime, reference=ReferencePresenter(_Idle(), self.stage),
                                        dot_marker=self.overlay, fiducials=None)
        self.controller.output_enabled = False
        self._apply_motion()
        wearer = self.current_wearer()
        self.selected_name = wearer.name if wearer else None
        if wearer is not None:
            self.controller.calibration_store = wearer.store
        if self.profile_path.is_file():
            try:
                self._open_camera_settings()
            except (OSError, ValueError):
                logger.warning("Could not read the saved cameras", exc_info=True)
                self.profile_problem = "We couldn’t read the saved camera list. Start to check the pair again."
        self.update_displays()
        theme.refresh(self.settings["appearance"])
        self.qt_app.setStyleSheet(theme.stylesheet())
        self.qt_app.styleHints().colorSchemeChanged.connect(self._theme_changed)
        for signal in (self.qt_app.screenAdded, self.qt_app.screenRemoved):
            signal.connect(lambda *_: QTimer.singleShot(200, self.update_displays))
        self.tray = None
        if tray and QSystemTrayIcon.isSystemTrayAvailable():
            self._build_tray()
        self._hotkey_window = QWidget()
        self._hotkey_filter = None
        if not self._isolated and QGuiApplication.platformName() == "windows" and sys.platform == "win32":
            self._hotkey_filter = _HotkeyFilter(self)
            self.qt_app.installNativeEventFilter(self._hotkey_filter)
            self.register_shortcuts()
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
        if own.is_file() or self._isolated:
            return own
        return LEGACY_PROFILE if LEGACY_PROFILE.is_file() else own

    @property
    def setup_needed(self):
        return self._setup_suspended or self.controller.calibration_store is None or self.camera_settings is None

    def startup(self):
        """Everyday start opens the cameras at once (zero clicks); a first
        run opens setup."""
        if self.setup_needed:
            if self.settings["wearer"] == "" and self.wearer_list():
                self.open_settings("wearers")
            else:
                self.open_setup("setup")
        else:
            self._start_cameras()
            wearer = self.current_wearer()
            if not wearer.has_mapping:
                flow = self.open_setup().flow
                flow.auto_start = False
                flow.proceed_from_profile()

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

    def _open_camera_settings(self, eye_mode=None):
        read = self.sim.connection if self.sim is not None else connection_stamp
        self.camera_settings = CameraSettings(self.profile_path, self.enumerate_cameras, eye_mode=eye_mode,
                                              read_connection=read)
        self.controller.camera_settings = self.camera_settings
        self.profile_problem = None

    def _make_runtime(self):
        settings = self.camera_settings
        if settings is None:
            raise RuntimeError("No camera profile yet. Run setup.")
        current, connections, confirmed = settings.begin_session(refresh=False)
        if self.sim is not None:
            settings.check_eye_pair()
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
                               eye_only=True, refresh_cameras=settings.check_eye_pair,
                               camera_connections=connections,
                               connection_check=lambda: settings.connections(current) == connections,
                               feature_log=feature_log, detector=self.detector)

    def _start_cameras(self):
        if (self.paused or self.setup_needed or self.controller.runtime is not None or
                self.controller._closing_worker is not None):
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
                logger.warning("Could not list the screens", exc_info=True)
                return
        else:
            primary = QGuiApplication.primaryScreen()
            found = tuple(Display(screen.name() or f"screen{index}", *physical_rect(screen),
                                  screen is primary)
                          for index, screen in enumerate(QGuiApplication.screens()))
        if found:
            self.controller.update_displays(found)

    def _theme_changed(self, *_):
        theme.refresh(self.settings["appearance"])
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
        status = tray_status(self.status_context(time.monotonic_ns()))
        if status.get("action"):
            self.menu.addAction(status["action_label"], lambda: self.do(status["action"]))
            self.menu.addSeparator()
        if self.has_mapping() and not self.paused:
            dot = self.menu.addAction("Show gaze dot", lambda: self.do("toggle_dot"))
            dot.setCheckable(True)
            dot.setChecked(self.settings["show_dot"])
            if self.head_motion():
                self.menu.addAction("Use eyes only", lambda: self.do("stop_motion"))
            elif not self.controller.fit_suspect:
                fix = self.menu.addAction("Adjust dot…", lambda: self.do("fix_offset"))
                fix.setEnabled(self.can_point())
                if self.can_undo_offset():
                    self.menu.addAction("Undo adjustment", lambda: self.do("undo_offset"))
                self.menu.addAction("Head movement preview…", lambda: self.do("motion"))
        if not self.setup_needed and not self.paused:
            if status["action"] == "reconnect":
                self.menu.addAction("Check connection", lambda: self.do("setup"))
            elif not status["action"] and not self.head_motion():
                self.menu.addAction("Check eye views", lambda: self.do("check_fit"))
            self.menu.addAction("Pause tracking", lambda: self.do("pause"))
            self.menu.addSeparator()
        self.menu.addAction("Wearers", lambda: self.do("wearers"))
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
        self._status = None
        self.flyout.update_view(self.flyout_model())
        anchor, screen = self._tray_screen()
        from PySide6.QtCore import QRect
        self.flyout.open_at(anchor or QRect(), screen)

    def flyout_model(self):
        return {"status": self.status(),
                "wearer_name": self._draft.wearer.name if self._draft else self.selected_name,
                "has_mapping": self.has_mapping(),
                "motion": bool(self.head_motion()),
                "can_undo": self.can_undo_offset(),
                "can_point": self.can_point(), "failed": self.hotkey_failures(),
                "paused": self.paused, "show_dot": self.settings["show_dot"],
                "setup_needed": self.setup_needed}

    def notify(self, title, text="", kind="info", actions=(), seconds=4.0):
        self._notice_action = actions[0][0] if actions else None
        _, screen = self._tray_screen()
        self.toast.notify(title, text, kind=kind, actions=actions, seconds=seconds, screen=screen)

    # Commands ------------------------------------------------------------------

    def do(self, action):
        if action not in ("toggle_dot",):
            self.flyout.hide()
        if action == "fix_offset":
            self.adjust_dot()
        elif action == "undo_offset":
            self.undo_offset()
        elif action in ("toggle_dot", "jump_pointer"):
            self.hotkey(action)
        elif (action == "resume" and self.paused) or (action == "pause" and not self.paused):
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
        elif action == "motion":
            window = self.open_settings("cameras")
            window.scroll.verticalScrollBar().setValue(0)
        elif action == "retry_motion" and self.motion_problem():
            self.realign_motion()
        elif action == "stop_motion":
            self.stop_motion()
        elif action == "restore_mode":
            mode = self.saved_mode()
            if mode:
                self.set_eye_mode(mode)
            else:
                self._mode_offer = self._status = None
                self.notify("Saved fit unavailable", "Open EyeTrack to check your screen.", kind="warning")
        elif action == "shortcuts":
            self.open_settings("shortcuts")
        elif action == "wearers":
            self.open_settings("wearers")
        elif action == "quit":
            self.quit()

    def hotkey(self, action):
        if action == "toggle_dot":
            show = not self.settings["show_dot"]
            self.set_setting(show_dot=show)
            if not self.flyout.isVisible() and self.settings["show_dot"] == show:
                self.notify("Gaze dot enabled" if show else "Gaze dot hidden",
                            self.status()["title"] if show or self.paused else "Tracking stays on. Pause to close the cameras.",
                            seconds=3.0)
        elif action == "pause":
            self.paused = not self.paused
            if self.paused:
                if self.offset_target:
                    self.offset_target.reject()
                self.stop_motion()
                self.controller.stop()
                self.notify("Tracking paused", "Closing the cameras. Resume from the tray.", seconds=2.5)
            else:
                if self.controller._closing_worker is not None and not self.setup_needed:
                    self.controller.stop(restart=True)
                else:
                    self._start_cameras()
                self.notify("Connecting to the glasses", seconds=2.0)
        elif action == "fix_offset":
            self.fix_offset()
        elif action == "jump_pointer":
            self.jump_pointer()
        self._status = None

    def _fit_key(self):
        runtime = self.controller.runtime
        if runtime is not None:
            with runtime.lock:
                return self.controller.runtime_id, self.controller.calibration_store, runtime.session.calibration_id

    def _pointer_problem(self):
        if self.head_motion():
            return "Use eyes only to enable pointer actions."
        if not self.settings["show_dot"]:
            return "Show the gaze dot to enable pointer actions."
        if self._draft:
            return "Finish setting up this wearer first."
        status = tray_status(self.status_context(time.monotonic_ns()))
        return status["detail"] if status["action"] else "Look steadily at the screen and try again."

    def adjust_dot(self):
        if not self.can_point():
            self.notify("Dot unchanged", self._pointer_problem(), kind="warning")
            return
        if self.offset_target is None:
            key = self._fit_key()
            panel = self.offset_target = OffsetTarget()
            panel.chosen.connect(lambda point: self.fix_offset(point) if self._fit_key() == key else
                                 self.notify("Dot unchanged", "Your setup changed. Try again.", kind="warning"))
            panel.finished.connect(lambda _: setattr(self, "offset_target", None))
            panel.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.offset_target.show()
        self.offset_target.raise_()
        self.offset_target.activateWindow()

    def fix_offset(self, target=None):
        if not self.can_point():
            self.notify("Dot unchanged", self._pointer_problem(), kind="warning")
            return None
        old = tuple(self.controller.gaze_offset)
        try:
            offset = self.controller.fix_offset(self.pointer.get() if target is None else target)
        except (CommandError, OSError) as error:
            self.notify("Dot unchanged", str(error), kind="warning")
            return None
        self._offset_undo = self._fit_key(), old, offset
        self._save_offset(offset, "Dot adjusted", (("undo_offset", "Undo"),))
        return offset

    def _save_offset(self, offset, title, actions=()):
        store = self.controller.calibration_store
        saved = store.load() if store else None
        try:
            if not saved or saved[1].get("calibration_id") != self._fit_key()[2]:
                raise OSError("No matching saved fit")
            store.save_offset(offset)
        except OSError:
            logger.warning("Could not save the dot adjustment", exc_info=True)
            self.notify(title, "Only for now. Could not save this change.", kind="warning", actions=actions)
            return
        self.notify(title, "Saved for this wearer.", kind="success", actions=actions, seconds=8 if actions else 3)

    def can_undo_offset(self):
        return bool(self._offset_undo and self._offset_undo[0] == self._fit_key()
                    and self.controller.gaze_offset == self._offset_undo[2] and not self.head_motion()
                    and self.has_mapping())

    def undo_offset(self):
        if not self.can_undo_offset():
            self.notify("Cannot undo", "Your setup changed.", kind="warning")
            return
        _, old, _ = self._offset_undo
        self._offset_undo = None
        self.controller.gaze_offset = old
        self.controller._last_dot = self.controller._dot_sequence = None
        self.controller.dot_presenter.reset()
        self._save_offset(old, "Adjustment undone")

    def jump_pointer(self):
        if not self.settings["jump_pointer"]:
            self.notify("Jump pointer is off", "Turn it on in Settings, Shortcuts", seconds=2.5)
            return None
        target = self.controller.gaze_pixel() if self.can_point() else None
        if target is None:
            self.notify("Pointer not moved", self._pointer_problem(), kind="warning", seconds=2.5)
            return None
        if not self.pointer.set(target):
            self.notify("Pointer not moved", "Windows could not move the pointer.", kind="warning")
            return None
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
        self.stop_motion()
        self._discovery.shutdown(wait=True, cancel_futures=True)
        self.hotkeys.unregister_all()
        self.stage.close()
        for window in (self.setup_window, self.settings_window, self.offset_target):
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

    def _begin_wearer(self, name):
        name = self.wearer_name(name)
        current = self.current_wearer()
        if self._adding_wearer or (current and not self.wearers.find(name)):
            if self._draft is None:
                self._before_add = (self.controller.calibration_store, self.paused, self._setup_suspended)
            if self._draft is None or self._draft.wearer.name != name:
                draft = WearerDraft(self.wearers, name)
                if self._draft:
                    self._draft.close()
                self._draft = draft
            wearer = self._draft.wearer
        else:
            if self._draft:
                self._draft.close()
                self._draft = None
            wearer = self.wearers.create(name)
            self.settings.set(wearer=wearer.id)
            self.selected_name = wearer.name
            self.wearers.touch(wearer.id)
        if (self.controller.calibration_store is None or self.controller.calibration_store.wearer != wearer.id
                or self._draft and self.controller.calibration_store is not wearer.store):
            self.controller.use_calibration_store(wearer.store)
        self._status = None
        return wearer

    def _end_wearer_setup(self, window):
        self._adding_wearer = False
        if self._draft is None:
            return False
        draft, self._draft = self._draft, None
        committed = False
        try:
            if (window.flow.step == "done" and self.controller.calibration_store is draft.wearer.store
                    and self.has_mapping() and not self.controller.fit_failure):
                draft.commit(self.settings)
                self.selected_name = draft.wearer.name
                committed = True
        except OSError:
            logger.warning("Could not save the new wearer", exc_info=True)
            self.notify("Could not save this wearer", "Your previous selection is unchanged.", kind="warning")
        if not committed:
            store, was_paused, self._setup_suspended = self._before_add
            self.paused = was_paused or self.paused
            self.controller.use_calibration_store(store)
            if self.paused or self.setup_needed:
                self.controller.stop()
            elif store and window.flow.step != "done":
                self.notify("New wearer not saved", "Returning to your previous wearer.", seconds=3)
        try:
            draft.close()
        except OSError:
            logger.warning("Could not remove temporary setup data", exc_info=True)
            self.notify("Could not remove temporary setup data", kind="warning")
        self._status = None
        self._refresh_wearers()
        return not committed

    def _refresh_wearers(self):
        if self.settings_window is not None and self.settings_window.page == "wearers":
            self.settings_window.show_page("wearers")

    def use_wearer(self, wearer_id):
        wearer = self.wearers.get(wearer_id)
        if wearer is None:
            return
        if self.setup_window is not None:
            self.setup_window.close()
        self.stop_motion()
        try:
            self.wearers.touch(wearer.id)
            self.settings.set(wearer=wearer.id)
            self.selected_name = wearer.name
        except OSError:
            logger.warning("Could not switch wearer", exc_info=True)
            self.notify("Could not switch wearer", "Check that EyeTrack can save settings.", kind="warning")
            return
        self._setup_suspended = False
        self.controller.use_calibration_store(wearer.store)
        self._status = None
        self._start_cameras()
        self.notify(f"Wearer: {wearer.name}", "Tracking is paused." if self.paused else
                    "Checking the saved fit" if wearer.has_mapping else "Set up the screen to see the dot.", seconds=2.5)

    def delete_wearer(self, wearer_id):
        if self.setup_window is not None:
            self.setup_window.close()
        active = self.controller.calibration_store
        self.wearers.delete(wearer_id)
        if active is not None and active.wearer == wearer_id:
            self.stop_motion()
            self.controller.use_calibration_store(None)
            self.controller.stop()
            self._status = None
            self.settings.set(wearer="")
            self.selected_name = None

    def set_setting(self, **changes):
        if "start_at_login" in changes:
            self.set_start_at_login(changes.pop("start_at_login"))
        if not changes:
            return
        try:
            self.settings.set(**changes)
        except OSError:
            logger.warning("Could not save settings", exc_info=True)
            self.notify("Could not save settings", "Check folder permissions and try again.", kind="warning")
            if self.settings_window is not None:
                self.settings_window.show_page(self.settings_window.page)
            return
        if "jump_pointer" in changes:
            self.register_shortcuts()
        if "appearance" in changes:
            self._theme_changed()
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
        if self.settings_window is not None:
            self.settings_window.refresh()

    def _apply_motion(self):
        dead_zone, cutoff = MOTION[self.settings["motion"]]
        presenter = self.controller.dot_presenter
        presenter.DEAD_ZONE_DEG = dead_zone
        presenter.SMOOTHING = {**DotPresenter.SMOOTHING, "min_cutoff": cutoff}
        presenter.reset()

    def start_at_login(self):
        return bool(self.login_available() and self.login.command())

    def login_available(self):
        return self.login.available and not self._isolated

    def set_start_at_login(self, enabled):
        if not self.login_available():
            return
        try:
            self.login.set(enabled, self.start_command())
            self.settings.set(start_at_login=enabled, login_applied=True)
        except OSError as error:
            logger.warning("Could not change Start with Windows", exc_info=True)
            self.notify("Could not change Start with Windows", str(error), kind="warning")

    def hotkey_failures(self):
        return dict(self.hotkeys.failed)

    def register_shortcuts(self):
        if self._hotkey_filter is not None:
            shortcuts = {key: text for key, text in DEFAULT_SHORTCUTS.items()
                         if key != "jump_pointer" or self.settings["jump_pointer"]}
            self.hotkeys.register(int(self._hotkey_window.winId()), shortcuts)
            self._status = None

    def eye_mode(self):
        return self.camera_settings.eye_mode if self.camera_settings else "detail"

    def saved_mode(self):
        """Probe the opposite mode without rebinding the active fit or its correction."""
        controller = self.controller
        store, runtime = controller.calibration_store, controller.runtime
        if (not store or self._draft or not self.assignment_confirmed() or controller.has_mapping
                or controller.fit_suspect):
            return None
        with runtime.lock:
            if runtime.session.stage != "align" or runtime.session.mapping_suspect:
                return None
            candidate = CalibrationSession(runtime.session.api, source_kind=runtime.session.source_kind)
        other = "fast" if runtime.eye_mode == "detail" else "detail"
        probe = self.wearers.store(store.wearer)
        candidates = controller.fit_fingerprints(runtime)
        saved = probe.select([{**fp, "eye_mode": other} for fp in candidates])
        if not saved or saved[3]:
            return None
        fingerprint, mapping, _, _ = saved
        if fingerprint.get("eye_mode") != other or mapping.get("world_mode") is not False:
            return None
        current = {**fingerprint, "eye_mode": runtime.eye_mode}
        if controller._matching_display(current, mapping) is not None and candidate.restore(mapping):
            return other

    def _offered_mode(self):
        controller = self.controller
        if (not self.assignment_confirmed() or self._draft or controller.has_mapping or controller.fit_suspect
                or (controller.state.get("calibration") or {}).get("stage") != "align"):
            self._mode_offer = None
            return None
        key = controller.runtime_id, controller.displays, controller.calibration_store
        if self._mode_offer is None or self._mode_offer[0] != key:
            self._mode_offer = key, self.saved_mode()
        return self._mode_offer[1]

    def mode_label(self):
        return "Fast" if self.eye_mode() == "fast" else "Wide"

    def set_eye_mode(self, mode):
        if self.camera_settings is None or mode == self.camera_settings.eye_mode:
            return
        if self.paused or self.setup_needed or self.head_motion() or self.setup_window is not None:
            self.notify("Mode unchanged", "Finish setup or preview and resume tracking first.", kind="warning")
            return
        try:
            self.controller.run("camera_mode", mode=mode)
            self._status = None
        except (CommandError, ValueError, OSError) as error:
            self.notify("Camera mode not changed", str(error), kind="warning")

    def fit_error(self):
        if not self.controller.has_mapping:
            return None
        metrics = (self.controller.state.get("calibration") or {}).get("metrics") or {}
        error = metrics.get("logical_pixel_rms")
        return error if isinstance(error, (float, int)) and math.isfinite(error) and error >= 0 else None

    def head_motion(self):
        runtime = self.controller.runtime
        if runtime:
            with runtime.lock:
                return runtime.session.motion

    def start_motion(self):
        if self.head_motion():
            return
        if (self.paused or self.setup_window or self._draft or self.controller.fit_suspect
                or not self.settings["show_dot"]):
            self.notify("Preview unavailable", "Finish setup, resume tracking and show the dot first.", kind="warning")
            return
        if self.offset_target:
            self.offset_target.reject()
        try:
            if self.controller.connection_state == "connected" and not self.can_point():
                self.controller.tick()
                if not self.can_point():
                    self.notify("Preview not started", self._pointer_problem(), kind="warning")
                    return
            motion, self._scene_key = self.controller.start_motion()
        except CommandError as error:
            self.notify("Head movement unavailable", str(error), kind="warning")
            return
        self._show_alignment(self.controller.runtime, motion)

    def realign_motion(self):
        runtime = self.controller.runtime
        if (not runtime or self.alignment or self.paused or self.controller.connection_state != "connected"
                or self.controller.fit_suspect):
            return
        displays = self.controller.fit_displays
        with runtime.lock:
            motion = runtime.session.motion
            if (motion is None or not runtime.ready or runtime.stop_event.is_set() or not runtime.assignment_confirmed
                    or runtime.session.mapping_suspect or runtime.session.stage != "live"
                    or runtime.session.calibration_id != self._scene_key["fit"]
                    or motion.displays != tuple(displays)):
                return
            if motion.error:
                if motion.thread.is_alive():
                    self.notify("Camera still closing", "Try again in a moment.", kind="warning")
                    return
                from ..head_motion import HeadMotion
                config = next(item for item in runtime.profile if item.role == "world")
                motion = HeadMotion(displays, self.controller.gaze_offset)
                runtime.session.set_motion(motion)
                runtime.scene_worker = motion
                motion.start(runtime, config)
            elif not motion.registering:
                motion.realign()
            else:
                return
            runtime.dot.clear()
        self._show_alignment(runtime, motion)

    def _show_alignment(self, runtime, motion):
        self.toast.hide()
        self._lost_notified = False
        self._status = None
        self._align_until = time.monotonic() + 22
        self.alignment = AlignScreen(runtime, motion, self.stop_motion)
        self.alignment.show()
        self.alignment.activateWindow()
        self.alignment.setFocus()

    def stop_motion(self):
        if self.head_motion():
            self.toast.hide()
        self.controller.stop_motion()
        self._close_alignment()
        self._status = None

    def _close_alignment(self):
        if self.alignment:
            panel, self.alignment = self.alignment, None
            panel.cancel = None
            panel.hide()
            panel.deleteLater()

    def _update_alignment(self):
        motion = self.head_motion()
        if motion is not self.alignment.motion:
            self._close_alignment()
        elif motion.error or motion.registering and time.monotonic() > self._align_until:
            with self.controller.runtime.lock:
                motion.stop.set()
                motion.error = motion.error or "Screen check timed out. Face the whole screen and try again."
                self.controller.runtime.dot.clear()
            self._close_alignment()
            self._motion_warning(motion.error)
        elif motion.registering:
            self.alignment.refresh()
        else:
            self._close_alignment()
            try:
                self.controller.calibration_store.save_scene_reference(self._scene_key, motion.reference.tolist())
            except OSError:
                logger.warning("Could not save the screen alignment", exc_info=True)
                self.notify("Alignment only for this session", "Your existing fit is unchanged.", kind="warning")
                return
            self.notify("Head movement on", "Main display only · Pointer actions are off")

    def _motion_warning(self, detail):
        self._lost_notified = True
        self.notify("Gaze on hold", detail, kind="warning",
                    actions=(("retry_motion", "Try again"), ("stop_motion", "Use eyes only")), seconds=10)

    def motion_problem(self):
        motion = self.head_motion()
        if motion is None or self.alignment:
            return None
        if motion.error:
            return motion.error
        dot = self.controller.dot_status or {}
        if dot.get("state") != "lost":
            return None
        reason = dot.get("message") or "Waiting for the screen and both eyes."
        if "Screen lock lost" in reason:
            return "Lost the screen. Face all four edges and try again."
        if "synchronized" in reason:
            return "Keep still while the cameras catch up."
        return reason

    def camera_row(self, role):
        config = next((item for item in (self.camera_settings.profile if self.camera_settings else ())
                       if item.role == role), None)
        if config is None:
            return ("Not set up", "Not found", "neutral") if role == "world" else ("Not set up", "Run setup", "neutral")
        device = "…" + config.device_instance_id[-10:]
        if role == "world":
            if self.head_motion():
                if self.motion_problem():
                    return device, "On hold", "warning"
                if self.alignment:
                    return device, "Checking", "info"
                return device, "Preview on", "success"
            return device, "Off", "neutral"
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
        cameras = (self.controller.state.get("cameras") or {}) if self.controller.connection_state == "connected" else {}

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
                ("Tracking losses", "losses", lambda v: f"{v:.0f}")]
        result = [(name, value("left_eye", key, fmt), value("right_eye", key, fmt)) for name, key, fmt in rows]
        result.append(("Loss reasons", reasons["left_eye"], reasons["right_eye"]))
        return result

    def dot_summary(self):
        dot = self.controller.dot_status or {}
        visibility = ("hidden by choice" if not self.settings["show_dot"] else
                      "visible" if self.overlay.visible else "not visible")
        return f"{visibility} · {dot.get('state', 'off').replace('_', ' ')}"

    def report_text(self):
        status = tray_status(self.status_context(time.monotonic_ns()))
        lines = ["EyeTrack diagnostics (no images, names or device IDs)",
                 f"Connection: {self.controller.connection_state}",
                 f"Simulated: {self.sim is not None}",
                 f"Eye mode: {self.mode_label()}",
                 f"Screen fit active: {self.has_mapping()}",
                 f"Gaze dot: {self.dot_summary()}",
                 f"Head preview: {self.camera_row('world')[1]}",
                 f"Status: {status['title']} · {status['detail']}",
                 f"Shortcut conflicts: {', '.join(self.hotkey_failures()) or 'none'}"]
        lines += [f"{name}: left {left}, right {right}" for name, left, right in self.diagnostics()]
        return "\n".join(lines)

    # Windows -------------------------------------------------------------------

    def open_setup(self, mode="setup", new_wearer=False, *, automatic=False):
        if self.offset_target:
            self.offset_target.reject()
        self.stop_motion()
        if self.stage.active:
            self.stage.focus()
            return self.setup_window
        if mode != "setup" and self.setup_needed:
            mode = "setup"
        if self.setup_window is not None:
            flow = self.setup_window.flow
            if mode == "match" and flow.step in ("screen", "fit") and not self.assignment_confirmed():
                flow.recover_identity()
            if not new_wearer and (flow.mode == mode or mode == flow.step or flow.mode == "setup"):
                self.setup_window.showNormal()
                self.setup_window.raise_()
                self.setup_window.activateWindow()
                return self.setup_window
            self.setup_window.close()
            if self.setup_needed:
                mode = "setup"
        wearer = self.current_wearer()
        name = "" if new_wearer or wearer is None else wearer.name
        self._adding_wearer = new_wearer
        window = SetupWindow(self, mode=mode, name=name, automatic=automatic,
                             saved_fit=bool(wearer and wearer.has_mapping and not new_wearer))
        window.closed.connect(lambda w=window: self._setup_closed(w))
        self.setup_window = window
        window.show()
        window.raise_()
        window.activateWindow()
        return window

    def reveal(self):
        self._status = None
        if self.stage.active:
            self.stage.focus()
        elif self.setup_window is not None:
            self.open_setup(self.setup_window.flow.mode)
        elif self.setup_needed:
            if self.status()["action"] == "wearers":
                self.open_settings("wearers")
            else:
                self.open_setup()
        elif self.status()["action"] in ("match", "fit_screen"):
            self.do(self.status()["action"])
        else:
            self.open_flyout()

    def _setup_closed(self, window):
        if self.setup_window is not window:
            return
        self.setup_window = None
        self._status = None
        if self.stage.active:
            self._cancel_screen_fit()
        if self._end_wearer_setup(window):
            return
        if window.flow.mode == "setup" and not window.flow.successful and not self.has_mapping():
            self.suspend_setup()

    def suspend_setup(self):
        self._setup_suspended = True
        self.controller.stop()

    def open_settings(self, page="general"):
        self._status = None
        if self.settings_window is None:
            self.settings_window = SettingsWindow(self, page)
            self.settings_window.closed.connect(lambda: setattr(self, "settings_window", None))
            self.settings_window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        else:
            self.settings_window.show_page(page)
        self.settings_window.showNormal()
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
        self._prompt_for_match()
        if self.alignment:
            self._update_alignment()
        if self.stage.active:
            self._update_stage()
        if self.setup_window is not None and (self.setup_window.isVisible() or
                                              self.setup_window.flow.screen_phase == "running"):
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
            if self._notice_action == "reconnect":
                self.toast.hide()
                self._notice_action = None
            self._reconnect["attempt"] = 0
            self._reconnect["at"] = None
            self._offered_pair = None
            self._pair_missing = False
            return
        if controller.connection_state not in ("error", "stopped") or controller._closing_worker is not None:
            return
        now = time.monotonic()
        if (controller.connection_state == "error" and now >= self._recovery_scan_at and
                (self.setup_window is None or self.setup_window.flow.step != "connect")):
            cameras = self.cameras()
            if cameras is not None:
                self._recovery_scan_at = now + 1
                plan = plan_cameras(cameras, self.camera_settings.profile)
                if self._pair_missing and plan.from_profile:
                    self._reconnect = {"attempt": 0, "at": now}
                self._pair_missing = not plan.from_profile
                if plan.found and not plan.from_profile and plan.eyes != self._offered_pair:
                    self._offered_pair = plan.eyes
                    window = self.setup_window or self.open_setup()
                    window.flow.reconnect_pair(plan)
                    window.show()
        if self._reconnect["at"] is None:
            delay = RECONNECT_BACKOFF_S[min(self._reconnect["attempt"], len(RECONNECT_BACKOFF_S) - 1)]
            self._reconnect["at"] = now + delay
            return
        if now >= self._reconnect["at"]:
            self._reconnect["attempt"] += 1
            self._reconnect["at"] = None
            self._restart_cameras()

    def _prompt_for_match(self):
        controller = self.controller
        key = (controller.runtime_id, controller.displays, controller.fit_suspect, controller.calibration_store)
        if controller.connection_state != "connected" or self.setup_needed or key == self._prompted_session:
            return
        self._prompted_session = key
        self._weak.clear()
        if self.setup_window is None:
            if not self.assignment_confirmed():
                self.open_setup("match", automatic=True)
            elif not self.has_mapping():
                if mode := self._offered_mode():
                    if self.settings_window is None:
                        label = "Fast" if mode == "fast" else "Wide"
                        self.notify("Camera mode changed", f"Switch to {label} to use your saved fit.",
                                    actions=(("restore_mode", f"Switch to {label}"),), seconds=8)
                else:
                    self.open_setup("screen", automatic=True)

    def _update_stage(self):
        state = self.controller.state.get("calibration") or {}
        collection = state.get("collection") or {}
        current, total = collection.get("target") or (0, 0)
        phase = collection.get("phase")
        done = collection.get("completed", current if phase == "captured" else max(0, current - 1))
        self.stage.set_progress(done, total, phase, state.get("message"), collection.get("retry_reason"),
                                rechecking=collection.get("rechecking", False))
        if state.get("stage") not in ("calibrate", "validate"):
            self.stage.close()

    def status_context(self, now_ns):
        controller = self.controller
        state = controller.state
        runtime = controller.runtime
        dot = controller.dot_status or {}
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
        saved_mode = self._offered_mode()
        return {"setup_needed": self.setup_needed, "paused": self.paused,
                "choose_wearer": self.setup_needed and self.settings["wearer"] == "" and bool(self.wearer_list()),
                "fit_suspect": controller.fit_suspect,
                "coverage": self.coverage(),
                "other_mode": ({"fast": "Fast", "detail": "Wide"}.get(saved_mode)
                               if saved_mode != self.eye_mode() else None),
                "shortcut_failures": self.hotkey_failures(),
                "connection": controller.connection_state, "retrying": not self.paused,
                "no_cameras": "could not open" in error.lower() and "found" in error.lower(),
                "camera_busy": "in use" in error.lower(),
                "confirmed": getattr(runtime, "assignment_confirmed", True) if runtime else True,
                "calibrating": stage in ("calibrate", "validate"),
                "checking_fit": bool(self.setup_window and self.setup_window._checking),
                "has_mapping": controller.has_mapping,
                "dot_state": dot_state, "dot_hidden": not self.settings["show_dot"],
                "motion": self.head_motion() is not None,
                "motion_problem": self.motion_problem(),
                "aligning": bool(self.alignment),
                "can_point": self.can_point() if self.settings["show_dot"] else controller.gaze_pixel() is not None,
                "offscreen": bool(dot.get("edge")), "one_eye": one_eye, "weak_eye": weak,
                "lost_for_s": (now_ns - self._lost_since) / 1e9 if self._lost_since else 0,
                "overlay_error": state.get("overlay_error")}

    def status(self):
        if self._status is None:
            self._status = tray_status(self.status_context(time.monotonic_ns()))
        return self._status

    def _refresh_status(self, now_ns):
        context = self.status_context(now_ns)
        status = tray_status(context)
        changed = status != self._status
        self._status = status
        if self.tray is not None and changed:
            self.tray.setIcon(tray_icon_image(status["color"], dark_taskbar()))
            self.tray.setToolTip(f"EyeTrack · {status['title']}")
        if self.flyout.isVisible():
            self.flyout.update_view(self.flyout_model())
        if self._notice_action == "restore_mode" and status["action"] != "restore_mode":
            self.toast.hide()
            self._notice_action = None
        if (context["motion_problem"] and context["lost_for_s"] >= 2 and not self._lost_notified):
            self._motion_warning(context["motion_problem"])
        elif (not context["motion"] and not context["fit_suspect"] and context["dot_state"] == "lost" and
                context["lost_for_s"] >= 10 and not self._lost_notified):
            self._lost_notified = True
            self.notify("Can't see your eyes", "The dot is holding its last position. Check both eye views.",
                        kind="warning", actions=(("check_fit", "Check eye views"),), seconds=8)
        elif context["dot_state"] != "lost":
            self._lost_notified = False
            if self._notice_action == "check_fit":
                self.toast.hide()
                self._notice_action = None
        if context["connection"] == "error" and not self._fault_notified and not self.setup_needed:
            self._fault_notified = True
            if self.setup_window is None or not self.setup_window.isVisible():
                self.notify(status["title"], status["detail"], kind="danger",
                            actions=(("reconnect", "Reconnect now"), ("setup", "Check connection")), seconds=8)
        elif context["connection"] == "connected":
            self._fault_notified = False

    # Setup flow environment --------------------------------------------------------

    def cameras(self):
        if self.sim is not None:
            return self.enumerate_cameras()
        if self._scan is None:
            self._scan = self._discovery.submit(self.enumerate_cameras)
            return None
        if not self._scan.done():
            return None
        scan, self._scan = self._scan, None
        try:
            cameras = scan.result()
        except (OSError, RuntimeError, ValueError):
            logger.warning("Could not list the cameras", exc_info=True)
            self.scan_problem = "Windows could not list cameras. Check camera access in Windows Settings, then retry."
            return ()
        self.scan_problem = None
        return cameras

    def saved_profile(self):
        try:
            return load_camera_profile(self.profile_path) if self.profile_path.is_file() else None
        except (OSError, ValueError):
            logger.warning("Could not read the saved cameras", exc_info=True)
            return None

    def wearer_name(self, name):
        name = self.wearers.clean_name(name)
        existing = self.wearers.find(name)
        current = self.current_wearer()
        if existing and (self._adding_wearer or current is None or current.id != existing.id):
            raise ValueError("That name is saved. Choose it in Wearers or add a different name.")
        return name

    def default_wearer_name(self):
        taken = {wearer.name.casefold() for wearer in self.wearer_list()}
        number = 1
        while f"wearer {number}" in taken:
            number += 1
        return f"Wearer {number}"

    def display_count(self):
        return len(self.controller.displays)

    def coverage(self):
        if self.display_count() > 1 and self.has_mapping() and not self.head_motion():
            return "Main screen only" if len(self.controller.fit_displays) == 1 else "All screens"

    def begin(self, plan, name):
        self._begin_wearer(name)
        changed = not plan.from_profile or plan.scene_changed
        if changed:
            self._save_cameras(plan)
        elif self.camera_settings is None:
            self._open_camera_settings()
        self._setup_suspended = False
        self.paused = False
        if self.controller.runtime is None and self.controller._closing_worker is None:
            self._start_cameras()
        elif changed or self.controller.connection_state in ("error", "stopping"):
            self.controller.stop(restart=True)

    def _save_cameras(self, plan):
        """Replace the saved cameras. The old files stay until the new profile is on disk."""
        saved = self.saved_profile()
        connections = self._still_confirmed(plan, saved)
        eye_mode = self.camera_settings.eye_mode if self.camera_settings else None
        target = self.data / "cameras.json"
        try:
            write_profile(target, plan, saved=saved)
            self.profile_path = target
            self._open_camera_settings(eye_mode)
            self.camera_settings.forget_confirmation()
            if connections:
                self.camera_settings.confirm(self.camera_settings.profile, connections)
        except OSError as error:
            logger.warning("Could not save the cameras", exc_info=True)
            raise OSError("Could not save the cameras. Check folder permissions and try again.") from error

    def _still_confirmed(self, plan, saved):
        """The eye connections, when only the front camera changed and the wearer already matched this pair."""
        runtime = self.controller.runtime
        if not plan.scene_changed or not self.assignment_confirmed() or runtime.profile != saved:
            return None
        saved_eyes = [config.device_instance_id for role in EYE_ROLES for config in saved if config.role == role]
        if saved_eyes != [camera.device_id for camera in plan.eyes] or not all(runtime.camera_connections.values()):
            return None
        return runtime.camera_connections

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
        runtime = self.controller.runtime
        if not self.views_ready() or self.camera_settings.connections(runtime.profile) != runtime.camera_connections:
            raise ValueError("The cameras changed. Wait for both pictures, then choose again.")
        expected = {config.device_instance_id: runtime.camera_connections.get(config.role)
                    for config in runtime.profile if config.role in EYE_ROLES}
        self.controller.run("swap_eyes")
        return self.camera_settings.profile, expected

    def swap_matches(self, pending):
        profile, expected = pending
        runtime = self.controller.runtime
        return (runtime is not None and runtime.profile == profile and len(expected) == 2 and
                all(expected.values()) and expected == {
                    config.device_instance_id: runtime.camera_connections.get(config.role)
                    for config in runtime.profile if config.role in EYE_ROLES})

    def confirm_eyes(self):
        self.controller.run("confirm_cameras")

    def view(self, role):
        views = self.controller.eye_views
        if views is None:
            return None
        try:
            view = views.get(role)
            if view is not None and view.fresh(self.controller.runtime.capture_api.now(), limit_ms=150):
                return view
        except ValueError:
            return None

    def select_pupil(self, view, x, y):
        views = self.controller.eye_views
        if views is None or not view.fresh(views.runtime.capture_api.now(), limit_ms=150):
            raise ValueError("That image is out of date. Click the pupil in a new frame.")
        self.controller.run("select_pupil", role=view.role, sequence=view.sequence, generation=view.generation,
                            x=float(x), y=float(y))

    def has_mapping(self):
        return self.controller.has_mapping

    def fit_suspect(self):
        return self.controller.fit_suspect

    def can_point(self):
        return (not self.paused and self.settings["show_dot"] and self._draft is None
                and not self.controller.fit_suspect
                and self.controller.gaze_pixel() is not None)

    def start_screen_fit(self):
        if not self.views_ready():
            raise ValueError("The eye cameras are still starting. Try again in a moment.")
        scope = self.setup_window.fit_scope if self.setup_window else self.controller.fit_scope
        options = {"check": True} if self.setup_window and self.setup_window.quick_check else {}
        self._fit_cancelled = False
        self.controller.run("calibrate", world=False, scope=scope, **options)
        try:
            self.stage.open()
        except (ValueError, RuntimeError, OSError):
            self._cancel_screen_fit()
            raise
        self.measure.setdefault("screen_fit_started_ns", time.monotonic_ns())

    def screen_fit_state(self):
        runtime = self.controller.runtime
        if runtime is None or self.controller.connection_state != "connected":
            self.stage.close()
            return "failed", "The eye cameras stopped. Start again when they are back."
        with runtime.lock:
            stage, message = runtime.session.stage, runtime.session.message
        if stage in ("calibrate", "validate"):
            return "running", None
        self.stage.close()
        if self._fit_cancelled:
            return "failed", ("Stopped. Your previous screen fit is still in use." if self.has_mapping() else
                              "Stopped. Start again when you are ready.")
        failure = self.controller.fit_failure
        if failure:
            return "failed", failure
        if stage == "live":
            if not self.has_mapping() or not self.assignment_confirmed():
                return "failed", "Your setup changed. Check the glasses before using the dot."
            self.measure.setdefault("screen_fit_done_ns", time.monotonic_ns())
            return "passed", None
        if "cancel" in (message or "").lower():
            return "failed", "Stopped. Start again when you are ready."
        return "failed", message or "The fit did not pass. Start again when you are ready."

    def _cancel_screen_fit(self):
        self._fit_cancelled = True
        try:
            self.controller.run("cancel")
        except CommandError:
            pass
        self.stage.close()

    def _resume_screen_fit(self):
        try:
            self.controller.run("resume")
        except CommandError:
            self._cancel_screen_fit()

    def finish(self):
        if self.setup_window is not None:
            mode = self.setup_window.flow.mode
            self.setup_window.flow.successful = True
            QTimer.singleShot(0, self.setup_window.close)
            if mode == "setup":
                self.controller.output_enabled = self.controller.has_mapping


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
    from ..vision import configure_workers
    configure_workers()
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
        name = f"EyeTrack-{getpass.getuser()}"
        if args.data:
            import hashlib
            name += "-" + hashlib.sha256(os.fsencode(Path(args.data).resolve())).hexdigest()[:16]
        instance = _single_instance(name)
        if instance is None:
            return 0
    if not args.simulate and find_library(args.library) is None:
        QMessageBox.critical(None, "EyeTrack", "The EyeTrack library is not built yet.\n\nRun this once in the "
                             "project folder:\n.venv\\Scripts\\python tools\\verify.py --configuration Release")
        return 1
    simulate = None
    data = args.data
    if args.simulate:
        from ..sim import SimWorld
        simulate = SimWorld()
        data = data or tempfile.mkdtemp(prefix="eyetrack-sim-")
    start_error_log(Path(data or app_data_dir()))
    shell = TrayApp(qt_app, data_dir=data, library=args.library, profile=args.profile, simulate=simulate,
                    detector=args.detector, record_features=args.record_features)
    if instance is not None:
        def reveal():
            while instance.hasPendingConnections():
                instance.nextPendingConnection().deleteLater()
            shell.reveal()
        instance.newConnection.connect(reveal)
    if args.measure_seconds:
        def report():
            first = shell.measure.get("first_dot_ns")
            print(json.dumps({"simulated": True, "first_dot_s": None if first is None else
                              round((first - PROCESS_START_NS) / 1e9, 2)}), flush=True)
            shell.quit()
        QTimer.singleShot(int(args.measure_seconds * 1000), report)
    return qt_app.exec()
