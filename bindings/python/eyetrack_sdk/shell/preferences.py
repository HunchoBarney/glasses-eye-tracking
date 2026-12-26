"""Puts a changed setting to work at once: the dot, the colors, the shortcuts and Start with Windows."""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..dot_presenter import DotPresenter
from ..hotkeys import command_works
from . import theme
from .cameras import REPO

if TYPE_CHECKING:
    from ..hotkeys import StartWithWindows
    from .app import TrayApp

logger = logging.getLogger(__name__)

LOOK = {"dot_style", "dot_size", "dot_opacity", "hide_from_capture"}
# How far gaze moves before the dot follows, in degrees, and how quickly it then settles.
MOTION = {"steady": (0.5, 0.6), "balanced": (DotPresenter.DEAD_ZONE_DEG, DotPresenter.SMOOTHING["min_cutoff"]),
          "responsive": (0.15, 2.0)}


def set_motion(presenter: DotPresenter, motion: str) -> None:
    dead_zone, cutoff = MOTION[motion]
    presenter.DEAD_ZONE_DEG = dead_zone
    presenter.SMOOTHING = {**DotPresenter.SMOOTHING, "min_cutoff": cutoff}
    presenter.reset()


def start_command() -> str:
    executable = Path(sys.executable)
    windowless = executable.with_name("pythonw.exe")
    runner = windowless if windowless.is_file() else executable
    return f'"{runner}" "{REPO / "tools" / "eyetrack.pyw"}"'


class Preferences:
    def __init__(self, shell: TrayApp, login: StartWithWindows, *, isolated: bool) -> None:
        self.shell, self.settings, self.login = shell, shell.settings, login
        self._isolated = isolated
        if not self.settings["login_applied"]:
            self.settings.values["start_at_login"] = self.starts_with_windows()

    def change(self, **changes: Any) -> None:
        shell = self.shell
        try:
            self.settings.set(**changes)
        except OSError:
            logger.warning("Could not save settings", exc_info=True)
            shell.notices.notify("Could not save settings", "Check folder permissions and try again.", kind="warning")
            if shell.settings_window is not None:
                shell.settings_window.show_page(shell.settings_window.page)
            return
        if "jump_pointer" in changes:
            self.register_shortcuts()
        if "appearance" in changes:
            self.apply_theme()
        if LOOK & changes.keys():
            self.apply_look()
        if "show_dot" in changes:
            self.apply_visibility()
        if "motion" in changes:
            self.apply_motion()
        if shell.settings_window is not None:
            shell.settings_window.refresh()

    def apply_look(self) -> None:
        self.shell.overlay.configure(style=self.settings["dot_style"], size=self.settings["dot_size"],
                                     opacity=self.settings["dot_opacity"],
                                     hide_from_capture=self.settings["hide_from_capture"])

    def apply_visibility(self) -> None:
        overlay = self.shell.overlay
        overlay.hidden_by_user = not self.settings["show_dot"]
        if overlay.hidden_by_user:
            overlay.hide()

    def apply_motion(self) -> None:
        set_motion(self.shell.controller.output.presenter, self.settings["motion"])

    def apply_theme(self) -> None:
        shell = self.shell
        theme.refresh(self.settings["appearance"])
        shell.qt_app.setStyleSheet(theme.stylesheet())
        if shell.tray is not None:
            shell.tray.redraw()
        for window in shell.setup_window, shell.settings_window:
            if window is not None:
                window.update()

    def register_shortcuts(self) -> None:
        self.shell.shortcuts.register(jump_pointer=self.settings["jump_pointer"])

    # Start with Windows ----------------------------------------------------------

    def login_available(self) -> bool:
        return self.login.available and not self._isolated

    def starts_with_windows(self) -> bool:
        return self.login_available() and command_works(self.login.command())

    def set_start_with_windows(self, enabled: bool) -> None:
        if not self.login_available():
            return
        try:
            self.login.set(enabled, start_command())
            self.settings.set(start_at_login=enabled, login_applied=True)
        except OSError as error:
            logger.warning("Could not change Start with Windows", exc_info=True)
            self.shell.notices.notify("Could not change Start with Windows", str(error), kind="warning")
