"""The optional head-movement preview: start it, line up the screen, and say why it is on hold."""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

from ..errors import CommandError
from . import theme

if TYPE_CHECKING:
    from PySide6.QtGui import QCloseEvent, QKeyEvent, QPaintEvent

    from ..head_motion import HeadMotion, ScreenCheck
    from .app import TrayApp

logger = logging.getLogger(__name__)

# Long enough to look at all four check dots, short enough that a hidden screen is not waited on forever.
CHECK_LIMIT_S = 22


class HeadMovement:
    def __init__(self, shell: TrayApp) -> None:
        self.shell = shell
        self.alignment: AlignScreen | None = None
        self.deadline = 0.0
        self._checked: HeadMotion | None = None
        """The preview that the open check belongs to."""

    def current(self) -> HeadMotion | None:
        """The running HeadMotion, or None while only the eyes are used."""
        return self.shell.controller.preview.running

    def start(self) -> None:
        shell, controller = self.shell, self.shell.controller
        if self.current():
            return
        if (shell.paused or shell.setup_window or shell.wearers.draft or controller.fit.suspect
                or not shell.settings["show_dot"]):
            shell.notices.notify("Preview unavailable", "Finish setup, resume tracking and show the dot first.",
                                 kind="warning")
            return
        shell.pointer_actions.close_target()
        try:
            if controller.cameras.state == "connected" and not shell.can_point():
                controller.tick()
                if not shell.can_point():
                    shell.notices.notify("Preview not started", shell.pointer_actions.problem(), kind="warning")
                    return
            motion = controller.preview.start()
        except CommandError as error:
            shell.notices.notify("Head movement unavailable", str(error), kind="warning")
            return
        self._check_screen(motion)

    def retry(self) -> None:
        """Check the screen again if gaze is still on hold."""
        if self.problem():
            self.realign()

    def realign(self) -> None:
        shell = self.shell
        if self.alignment or shell.paused:
            return
        try:
            motion = shell.controller.preview.check_again()
        except CommandError:
            shell.notices.notify("Camera still closing", "Try again in a moment.", kind="warning")
            return
        if motion:
            self._check_screen(motion)

    def stop(self) -> None:
        if self.current():
            self.shell.toast.hide()
        self.shell.controller.preview.stop()
        self._close_alignment()

    def tick(self) -> None:
        """Follow the open screen check to its end."""
        if self.alignment is None:
            return
        motion, preview = self.current(), self.shell.controller.preview
        if motion is None or motion is not self._checked:
            self._close_alignment()
        elif motion.error or (motion.registering and time.monotonic() > self.deadline):
            self._close_alignment()
            self.shell.notices.on_hold(preview.give_up())
        elif check := preview.screen_check():
            if self.alignment.show_check(check):
                preview.check_shown(check)
        else:
            self._finish()

    def problem(self) -> str | None:
        """Why gaze is on hold, in words for the wearer. None while the preview works or is being checked."""
        motion = self.current()
        if motion is None or self.alignment:
            return None
        if motion.error:
            return motion.error
        dot = self.shell.controller.output.dot.status
        if dot is None or dot["state"] != "lost":
            return None
        return dot["message"] or "Waiting for the screen and both eyes."

    def _check_screen(self, motion: HeadMotion) -> None:
        self.shell.notices.clear()
        self.deadline = time.monotonic() + CHECK_LIMIT_S
        self._checked = motion
        check = self.shell.controller.preview.screen_check()
        assert check is not None  # It has only just begun.
        self.alignment = AlignScreen(check, self.stop)
        self.alignment.show()
        self.alignment.activateWindow()
        self.alignment.setFocus()

    def _finish(self) -> None:
        self._close_alignment()
        try:
            self.shell.controller.preview.save_reference()
        except OSError:
            logger.warning("Could not save the screen alignment", exc_info=True)
            self.shell.notices.notify("Alignment only for this session", "Your existing fit is unchanged.",
                                      kind="warning")
            return
        self.shell.notices.notify("Head movement on", "Main display only · Pointer actions are off")

    def _close_alignment(self) -> None:
        if self.alignment:
            panel, self.alignment, self._checked = self.alignment, None, None
            panel.cancel = None
            panel.hide()
            panel.deleteLater()


class AlignScreen(QWidget):
    """An intentional, temporary screen identity and saved-fit check."""

    def __init__(self, check: ScreenCheck, cancel: Callable[[], None] | None) -> None:
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint |
                         Qt.WindowType.Tool)
        self.check, self.cancel = check, cancel
        self._painted: ScreenCheck | None = None
        """The check that is really on the screen."""
        self.setWindowTitle("EyeTrack · Align main display")
        screen = QGuiApplication.primaryScreen()
        self.setScreen(screen)
        self.setGeometry(screen.geometry())
        self.setCursor(Qt.CursorShape.BlankCursor)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.cancel:
            self.cancel()
        event.accept()

    def show_check(self, check: ScreenCheck) -> bool:
        """Paint the check now if it changed. True once it is really on the screen."""
        if check != self.check:
            self.check = check
            self.repaint()
        return self._painted == check

    def paintEvent(self, _event: QPaintEvent) -> None:
        check = self.check
        w, h = self.width(), self.height()
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(theme.DARK.bg))
        if check.tags:
            side = round(.13 * min(w, h))
            for (x, y), data in zip(((.1, .1), (.9, .1), (.9, .9), (.1, .9)), check.tags):
                rect = QRectF(x*w - side/2, y*h - side/2, side, side)
                p.fillRect(rect.adjusted(-side/5, -side/5, side/5, side/5), QColor("white"))
                p.drawImage(rect, QImage(data, 120, 120, 120, QImage.Format.Format_Grayscale8))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        centre = QPointF(check.target[0]*w, check.target[1]*h)
        p.setPen(QPen(QColor("white"), 2))
        p.drawEllipse(centre, 14, 14)
        p.setBrush(QColor("white"))
        p.drawEllipse(centre, 2, 2)
        p.setFont(theme.font(18, QFont.Weight.DemiBold, display=True))
        p.drawText(QRectF(w*.2, h*.08, w*.6, 28), Qt.AlignmentFlag.AlignCenter,
                   "Keep still and look at the dot")
        p.setFont(theme.font(14, QFont.Weight.DemiBold))
        p.setPen(QColor(theme.DARK.accent))
        p.drawText(QRectF(w*.2, h*.08+28, w*.6, 24), Qt.AlignmentFlag.AlignCenter,
                   "Check saved screen" if check.only_centre else f"Check {check.step + 1} of {check.steps}")
        p.setPen(QColor("white"))
        p.setFont(theme.font(14))
        p.drawText(QRectF(w*.2, h*.82, w*.6, h*.11), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                   check.problem or "Keep the monitor edges in view.")
        p.drawText(QRectF(0, h*.93, w, 23), Qt.AlignmentFlag.AlignCenter, "Esc cancels and uses eyes only")
        p.end()
        self._painted = check
