"""Runs the dots of a screen fit or check, from the first dot to the result, and draws them on every screen."""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from ..errors import CommandError
from ..presentation import ReferencePresenter
from . import theme
from .overlay import paint_test_label
from .screens import Rect, physical_rect, screen_at, to_logical

if TYPE_CHECKING:
    from PySide6.QtGui import QCloseEvent, QKeyEvent, QPaintEvent, QScreen

    from ..onboarding import ScreenPhase
    from .app import TrayApp


class ScreenFitRun:
    def __init__(self, shell: TrayApp) -> None:
        self.shell = shell
        self.stage = ScreenFitStage(self.cancel, self.resume)
        self._cancelled = False

    def start(self, scope: str, *, check: bool = False) -> None:
        """Show the dots on the "main" screen or on "all" of them. A check only tests the fit in use."""
        if not self.shell.setup.views_ready():
            raise ValueError("The eye cameras are still starting. Try again in a moment.")
        self._cancelled = False
        self.shell.controller.start_screen_fit(scope, check=check)
        try:
            self.stage.open()
        except (ValueError, RuntimeError, OSError):
            self.cancel()
            raise

    def cancel(self) -> None:
        self._cancelled = True
        try:
            self.shell.controller.cancel_screen_fit()
        except CommandError:
            pass  # Without cameras there is no fit left to stop.
        self.stage.close()

    def resume(self) -> None:
        try:
            self.shell.controller.resume_screen_fit()
        except CommandError:
            self.cancel()

    def tick(self) -> None:
        if self.stage.active:
            self.show_progress()

    def show_progress(self) -> None:
        fit = self.shell.controller.state["calibration"]
        collection = fit["collection"]
        phase = collection["phase"]
        current, total = collection.get("target") or (0, 0)
        done = collection.get("completed", current if phase == "captured" else max(0, current - 1))
        self.stage.set_progress(done, total, phase, fit["message"], collection.get("retry_reason"),
                                rechecking=collection.get("rechecking", False))
        if fit["stage"] not in ("calibrate", "validate"):
            self.stage.close()

    def result(self) -> tuple[ScreenPhase, str | None]:
        """How the dots are going, and why they stopped."""
        controller = self.shell.controller
        fit = controller.fit_now()
        if fit is None or controller.cameras.state != "connected":
            self.stage.close()
            return "interrupted", None
        if fit.running:
            return "running", None
        self.stage.close()
        if self._cancelled:
            return "failed", ("Stopped. Your previous screen fit is still in use." if controller.fit.usable else
                              "Stopped. Start again when you are ready.")
        if controller.fit.failure:
            return "failed", controller.fit.failure
        if fit.stage != "live":
            return "failed", fit.message or "The fit did not pass. Start again when you are ready."
        if not controller.fit.usable or not self.shell.setup.assignment_confirmed():
            return "failed", "Your setup changed. Check the glasses before using the dot."
        return "passed", None

    def coverage(self) -> str | None:
        """Which of several screens the fit in use covers."""
        shell, controller = self.shell, self.shell.controller
        if len(controller.displays) < 2 or not controller.fit.usable or shell.head_movement.current():
            return None
        return "Main screen only" if len(controller.fit.displays) == 1 else "All screens"


class Target(NamedTuple):
    """The dot shown now, on one screen in its logical pixels."""
    screen: Rect
    centre: QPointF
    kind: str
    radius: float
    progress: float
    test: bool


class ScreenFitStage:
    """Dims every display while today's calibration runs, and is the
    reference marker the ReferencePresenter moves. Esc cancels."""
    CAPTION = "Keep your head still and look at each dot until it fills"

    def __init__(self, on_cancel: Callable[[], None], on_resume: Callable[[], None]) -> None:
        self.on_cancel, self.on_resume = on_cancel, on_resume
        self.windows: list[StageWindow] = []
        self.target: Target | None = None
        self.painted: Target | None = None
        """The target that is really on screen. Images count only from then on."""
        self.caption, self.detail, self.progress = self.CAPTION, "Esc stops", 0.0
        self.done = self.total = 0
        self.paused, self.reason = False, ""
        self._progress_state: tuple[object, ...] | None = None

    @property
    def active(self) -> bool:
        return bool(self.windows)

    def open(self) -> None:
        if self.windows:
            return
        primary = QGuiApplication.primaryScreen()
        self.set_progress(0, 0, "countdown")
        self.windows = [StageWindow(self, screen, screen is primary) for screen in QGuiApplication.screens()]
        for window in self.windows:
            window.show()
        self.focus()

    def focus(self) -> None:
        main = next(window for window in self.windows if window.primary)
        main.raise_()
        main.activateWindow()
        main.setFocus()

    def set_progress(self, done: int, total: int, phase: str, message: str | None = None, retry: str | None = None, *,
                     rechecking: bool = False) -> None:
        state = done, total, phase, message, retry, rechecking
        if state == self._progress_state:
            return
        self._progress_state = state
        self.done, self.total = done, total
        self.progress = done / total if total else 0.0
        self.paused = phase == "paused"
        self.reason = message or ""
        self.caption = ("Screen fit paused" if self.paused else "Waiting for both eyes" if phase == "waiting"
                        else "Try this dot again" if retry else "Checking the fit" if phase == "validation_intro"
                        else "Checking your saved fit · Keep looking at the dot" if rechecking
                        else self.CAPTION)
        counter = f"{done} of {total} complete   ·   " if total else ""
        self.detail = counter + ("Space resumes   ·   Esc stops" if self.paused else "Esc stops")
        for window in self.windows:
            window.update()

    def resume(self) -> None:
        if self.active and self.paused:
            self.on_resume()

    def cancelled(self) -> None:
        self.on_cancel()

    def show(self, point: tuple[float, float], *, kind: str = "target", radius: float = 14, progress: float = 0.0,
             test: bool = False) -> bool:
        """Move the target and paint it now. True once it is really on screen."""
        screen = screen_at(point)
        target = (Target(physical_rect(screen), to_logical(screen, point), kind, radius, progress, test)
                  if screen else None)
        if target and self.target == target and self.painted == target:
            return True
        previous = self.target
        self.target = target
        self.painted = None
        for window in self.windows:
            if target and window.screen_rect == target.screen and previous and previous[:2] == target[:2]:
                centre = target.centre - QPointF(window.geometry().topLeft())
                extent = max(previous.radius, target.radius) + 10
                window.repaint(QRectF(centre.x() - extent, centre.y() - extent,
                                      2 * extent, 2 * extent).toAlignedRect())
            elif window.screen_rect in [shown.screen for shown in (target, previous) if shown]:
                window.repaint()
        return target is not None and self.painted == target

    def hide(self) -> None:
        if self.target is not None:
            self.target = self.painted = None
            for window in self.windows:
                window.update()

    def close(self) -> None:
        windows, self.windows = self.windows, []
        for window in windows:
            window.close()
        self.target = self.painted = None


class StageWindow(QWidget):
    """One dimmed display during Fit to screen. Targets are painted here."""

    def __init__(self, stage: ScreenFitStage, screen: QScreen, primary: bool) -> None:
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint |
                         Qt.WindowType.Tool)
        self.setWindowTitle("EyeTrack fit to screen")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.stage, self.screen_rect, self.primary = stage, physical_rect(screen), primary
        self.setScreen(screen)
        self.setGeometry(screen.geometry())
        self.setCursor(Qt.CursorShape.BlankCursor)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.stage.cancelled()
        elif event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return) and not event.isAutoRepeat():
            self.stage.resume()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self in self.stage.windows:
            self.stage.cancelled()
        event.accept()

    def paintEvent(self, event: QPaintEvent) -> None:
        stage, target = self.stage, self.stage.target
        here = target if target is not None and target.screen == self.screen_rect else None
        local = here.centre - QPointF(self.geometry().topLeft()) if here is not None else None
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(0, 0, 0, 228))
        if here is not None and local is not None:
            if here.kind == "confirmed":
                self._paint_captured(painter, local)
            else:
                self._paint_target(painter, local, here.radius, here.progress)
            if here.test:
                paint_test_label(painter, local, ReferencePresenter.WIDE_RADIUS + 4)  # Clear of the widest ring.
        if stage.paused:
            self._paint_paused(painter)
        elif local is not None or (target is None and self.primary):
            low = local is not None and local.y() > self.height() * .66
            self._paint_caption(painter, 24 if low else self.height() - 100)
        painter.end()
        if local is not None and event.region().contains(local.toPoint()):
            stage.painted = target

    @staticmethod
    def _paint_captured(painter: QPainter, centre: QPointF) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(theme.SIGNAL))
        painter.drawEllipse(centre, 14, 14)
        pen = QPen(QColor("#ffffff"), 2.2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        path = QPainterPath(centre + QPointF(-5.5, 0.5))
        path.lineTo(centre + QPointF(-1.5, 4.5))
        path.lineTo(centre + QPointF(6, -4))
        painter.drawPath(path)

    @staticmethod
    def _paint_target(painter: QPainter, centre: QPointF, radius: float, progress: float) -> None:
        painter.setPen(QPen(QColor(255, 255, 255, 235), 2))
        painter.setBrush(QColor(255, 255, 255, 26))
        painter.drawEllipse(centre, radius, radius)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(centre, 2.5, 2.5)
        if progress > 0:
            pen = QPen(QColor(theme.SIGNAL), 3)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            ring = radius + 5
            painter.drawArc(QRectF(centre.x() - ring, centre.y() - ring, 2 * ring, 2 * ring),
                            90 * 16, int(-360 * 16 * progress))

    def _paint_paused(self, painter: QPainter) -> None:
        stage = self.stage
        painter.setPen(QColor("#ffffff"))
        painter.setFont(theme.font(29, QFont.Weight.DemiBold, display=True))
        painter.drawText(self.rect().adjusted(16, -180, -16, 0), Qt.AlignmentFlag.AlignCenter, stage.caption)
        painter.setFont(theme.font(16))
        width = min(540, self.width() - 40)
        painter.drawText(QRectF((self.width() - width) / 2, self.height() / 2 - 60, width, 120),
                         Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, stage.reason)
        painter.setFont(theme.font(16, QFont.Weight.DemiBold))
        painter.drawText(self.rect().adjusted(16, 180, -16, 0), Qt.AlignmentFlag.AlignCenter, stage.detail)

    def _paint_caption(self, painter: QPainter, top: float) -> None:
        """What to do, how far along the fit is, and one small dot for each target."""
        stage = self.stage
        painter.setFont(theme.font(18 if self.width() >= 600 else 15, QFont.Weight.DemiBold, display=True))
        painter.setPen(QColor(255, 255, 255, 235))
        painter.drawText(QRectF(0, top, self.width(), 26), Qt.AlignmentFlag.AlignCenter, stage.caption)
        painter.setFont(theme.font(14))
        painter.setPen(QColor(255, 255, 255, 170))
        painter.drawText(QRectF(0, top + 30, self.width(), 20), Qt.AlignmentFlag.AlignCenter, stage.detail)
        width = min(stage.total * 14, self.width() - 40)
        painter.setPen(Qt.PenStyle.NoPen)
        for index in range(stage.total):
            painter.setBrush(QColor(theme.SIGNAL) if index < stage.done else QColor(255, 255, 255, 75))
            x = (self.width() - width) / 2 + (index + .5) * width / stage.total
            painter.drawEllipse(QPointF(x, top + 62), 3, 3)
