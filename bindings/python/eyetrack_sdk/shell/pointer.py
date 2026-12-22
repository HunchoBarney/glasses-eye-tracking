"""Actions that tie the gaze dot to the mouse pointer: adjust the dot, undo, jump."""
from __future__ import annotations

import ctypes as ct
import logging
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

from PySide6.QtCore import Qt
from PySide6.QtGui import QCursor, QGuiApplication

from ..errors import CommandError
from .overlay import OffsetTarget

if TYPE_CHECKING:
    from ..sim import SimPointer
    from .app import TrayApp

logger = logging.getLogger(__name__)


class PhysicalPointer:
    """The mouse pointer in physical pixels (per-monitor DPI aware under Qt)."""

    def __init__(self) -> None:
        self.user32 = None
        if sys.platform == "win32" and QGuiApplication.platformName() == "windows":
            from ctypes import wintypes as wt
            self.user32 = ct.WinDLL("user32", use_last_error=True)
            self.user32.GetCursorPos.argtypes = [ct.POINTER(wt.POINT)]
            self.user32.SetCursorPos.argtypes = [ct.c_int, ct.c_int]
            self._point = wt.POINT

    def get(self) -> tuple[int, int]:
        if self.user32 is not None:
            point = self._point()
            if self.user32.GetCursorPos(ct.byref(point)):
                return (point.x, point.y)
            raise OSError("Windows could not locate the pointer. Try Adjust dot from the tray.")
        position = QCursor.pos()
        return (position.x(), position.y())

    def set(self, point: tuple[float, float]) -> bool:
        if self.user32 is not None:
            return bool(self.user32.SetCursorPos(round(point[0]), round(point[1])))
        QCursor.setPos(round(point[0]), round(point[1]))
        return True


class Adjustment(NamedTuple):
    """The last dot adjustment. It can be undone only on the fit it was made for."""
    fit: tuple[object, ...] | None
    before: tuple[float, float]
    after: tuple[float, float]


class PointerActions:
    def __init__(self, shell: TrayApp, pointer: PhysicalPointer | SimPointer) -> None:
        self.shell, self.pointer = shell, pointer
        self.target: OffsetTarget | None = None
        self.last: Adjustment | None = None

    def problem(self) -> str:
        """Why pointer actions are off, in words for the wearer."""
        shell = self.shell
        if shell.head_movement.current():
            return "Use eyes only to enable pointer actions."
        if not shell.settings["show_dot"]:
            return "Show the gaze dot to enable pointer actions."
        if shell.wearers.draft:
            return "Finish setting up this wearer first."
        status = shell.status()
        return status.detail if status.action else "Look steadily at the screen and try again."

    def close_target(self) -> None:
        if self.target:
            self.target.reject()

    def choose_target(self) -> None:
        """Show a target the wearer looks at and clicks, instead of reading the pointer."""
        shell = self.shell
        if not shell.can_point():
            shell.notices.notify("Dot unchanged", self.problem(), kind="warning")
            return
        if self.target is None:
            fit = self._fit()
            panel = self.target = OffsetTarget()
            panel.chosen.connect(lambda point: self.adjust(point) if self._fit() == fit else
                                 shell.notices.notify("Dot unchanged", "Your setup changed. Try again.",
                                                      kind="warning"))
            panel.finished.connect(self._target_closed)
            panel.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.target.show()
        self.target.raise_()
        self.target.activateWindow()

    def adjust(self, target: tuple[float, float] | None = None) -> tuple[float, float] | None:
        """Move the dot onto the target, or onto the mouse pointer. Returns the new offset."""
        shell = self.shell
        if not shell.can_point():
            shell.notices.notify("Dot unchanged", self.problem(), kind="warning")
            return None
        before = shell.controller.gaze_offset
        try:
            after = shell.controller.fix_offset(self.pointer.get() if target is None else target)
        except (CommandError, OSError) as error:
            shell.notices.notify("Dot unchanged", str(error), kind="warning")
            return None
        self.last = Adjustment(self._fit(), before, after)
        self._save(after, "Dot adjusted", (("undo_offset", "Undo"),))
        return after

    def can_undo(self) -> bool:
        shell = self.shell
        return bool(self.last and self.last.fit == self._fit() and shell.controller.gaze_offset == self.last.after
                    and not shell.head_movement.current() and shell.controller.has_mapping)

    def undo(self) -> None:
        shell, last = self.shell, self.last
        if last is None or not self.can_undo():
            shell.notices.notify("Cannot undo", "Your setup changed.", kind="warning")
            return
        self.last = None
        shell.controller.set_gaze_offset(last.before)
        self._save(last.before, "Adjustment undone")

    def jump(self) -> tuple[float, float] | None:
        """Move the mouse pointer to the gaze. Returns where it went."""
        shell = self.shell
        if not shell.settings["jump_pointer"]:
            shell.notices.notify("Jump pointer is off", "Turn it on in Settings, Shortcuts", seconds=2.5)
            return None
        gaze = shell.controller.gaze_pixel() if shell.can_point() else None
        if gaze is None:
            shell.notices.notify("Pointer not moved", self.problem(), kind="warning", seconds=2.5)
            return None
        if not self.pointer.set(gaze):
            shell.notices.notify("Pointer not moved", "Windows could not move the pointer.", kind="warning")
            return None
        return gaze

    def _target_closed(self, _result: int) -> None:
        self.target = None

    def _fit(self) -> tuple[object, ...] | None:
        """Which fit is showing the dot. Any change makes an open target or an undo out of date."""
        controller = self.shell.controller
        runtime = controller.runtime
        if runtime is None:
            return None
        with runtime.lock:
            return controller.runtime_id, controller.calibration_store, runtime.session.calibration_id

    def _save(self, offset: tuple[float, float], title: str, actions: Sequence[tuple[str, str]] = ()) -> None:
        store = self.shell.controller.calibration_store
        saved, fit = store.load() if store else None, self._fit()
        try:
            if not store or not saved or not fit or saved[1].get("calibration_id") != fit[2]:
                raise OSError("No matching saved fit")
            store.save_offset(offset)
        except OSError:
            logger.warning("Could not save the dot adjustment", exc_info=True)
            self.shell.notices.notify(title, "Only for now. Could not save this change.", kind="warning",
                                      actions=actions)
            return
        self.shell.notices.notify(title, "Saved for this wearer.", kind="success", actions=actions,
                                  seconds=8 if actions else 3)
