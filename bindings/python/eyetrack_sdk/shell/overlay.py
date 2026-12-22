"""The gaze dot and the Fit to screen stage as Qt windows.

The dot is painted with QPainter from dot_style's numbers (16 px two-tone
ring, accent halo whose radius is the error estimate, dashed when lost,
hollow grey on a camera fault, an edge pointer when parked off screen). One
small click-through, non-activating, always-on-top window per display moves
with the dot; it is excluded from screen capture with WDA_EXCLUDEFROMCAPTURE.
"""
from __future__ import annotations

import ctypes as ct
import math
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple, TypedDict

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QDialog, QPushButton, QVBoxLayout, QWidget

from .. import dot_style
from . import theme
from .widgets import Label

if TYPE_CHECKING:
    from PySide6.QtGui import QCloseEvent, QKeyEvent, QPaintEvent, QScreen

    from ..head_motion import HeadMotion
    from ..shared_tracking import SharedTracking

Rect = tuple[int, int, int, int]
"""Left, top, width and height in physical pixels."""
SIZES = {"small": 13 / 16, "medium": 1.0, "large": 22 / 16}
OPACITIES = {"low": 0.5, "medium": 0.8, "high": 1.0}
WDA_NONE, WDA_EXCLUDEFROMCAPTURE = 0x0, 0x11


class Look(TypedDict):
    """How the dot is painted. halo and edge are as the tracker gave them, in physical pixels and radians."""
    state: str
    halo: float
    edge: float | None
    test: bool
    ratio: float
    opacity: float
    scale: float
    style: str


def _rgba(color: tuple[int, int, int], alpha: float) -> QColor:
    value = QColor(*color)
    value.setAlphaF(alpha)
    return value


def paint_dot(painter: QPainter, centre: QPointF, state: str = "tracking", halo: float = dot_style.MIN_HALO, *,
              edge: float | None = None, test: bool = False, scale: float = 1.0, style: str = "ring") -> None:
    """Draw one dot look centred at centre (logical px). The caller sets the
    painter opacity."""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    special = state in ("error", "motion")
    if not special:
        _paint_halo(painter, centre, max(dot_style.MIN_HALO, min(dot_style.MAX_HALO, float(halo))))
    if style == "solid" and not special:
        _paint_solid(painter, centre, scale, dashed=state == "lost")
    else:
        _paint_ring(painter, centre, scale, state)
    if edge is not None:
        _paint_edge_pointer(painter, centre, scale, edge, _light(state))
    if test:
        _paint_test_label(painter, centre, scale)
    painter.restore()


def _light(state: str) -> tuple[int, int, int]:
    return {"error": dot_style.GREY, "motion": dot_style.AMBER}.get(state, dot_style.WHITE)


def _paint_halo(painter: QPainter, centre: QPointF, radius: float) -> None:
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(_rgba(dot_style.ACCENT, dot_style.HALO_FILL_ALPHA))
    painter.drawEllipse(centre, radius, radius)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(_rgba(dot_style.ACCENT, dot_style.HALO_EDGE_ALPHA), 1.0))
    painter.drawEllipse(centre, radius - 0.5, radius - 0.5)


def _paint_solid(painter: QPainter, centre: QPointF, scale: float, *, dashed: bool) -> None:
    dark = dot_style.DARK_STROKE * scale
    radius = dot_style.RING_OUTER * scale - dark * 0.35
    painter.setPen(QPen(_rgba(dot_style.BLACK, dot_style.DARK_ALPHA), dark * 0.7))
    painter.setBrush(Qt.BrushStyle.NoBrush if dashed else _rgba(dot_style.ACCENT, 0.95))
    painter.drawEllipse(centre, radius, radius)
    pen = QPen(_rgba(dot_style.WHITE, 1.0), dot_style.LIGHT_STROKE * scale)
    if dashed:
        pen.setDashPattern([2.0, 1.4])
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawEllipse(centre, radius, radius)


def _paint_ring(painter: QPainter, centre: QPointF, scale: float, state: str) -> None:
    outer, dark = dot_style.RING_OUTER * scale, dot_style.DARK_STROKE * scale
    if state != "error":
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_rgba(dot_style.WHITE, dot_style.FILL_ALPHA))
        painter.drawEllipse(centre, outer - dark, outer - dark)
    middle = outer - dark / 2
    rect = QRectF(centre.x() - middle, centre.y() - middle, 2 * middle, 2 * middle)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    for color, width in ((_rgba(dot_style.BLACK, dot_style.DARK_ALPHA), dark),
                         (_rgba(_light(state), 1.0), dot_style.LIGHT_STROKE * scale)):
        pen = QPen(color, width)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(pen)
        if state in ("lost", "error"):
            step = 360 / dot_style.DASHES
            for index in range(dot_style.DASHES):
                painter.drawArc(rect, int((index + 0.2) * step * 16), int(step * 0.6 * 16))
        else:
            painter.drawEllipse(rect)


def _paint_edge_pointer(painter: QPainter, centre: QPointF, scale: float, angle: float,
                        color: tuple[int, int, int]) -> None:
    """A small arrowhead outside the ring, towards where the wearer looks past the screen."""
    outer = dot_style.RING_OUTER * scale
    base, tip, half = outer + 1.0 * scale, outer + 7.0 * scale, 4.0 * scale
    ux, uy = math.cos(angle), math.sin(angle)
    points = QPolygonF([
        QPointF(centre.x() + ux * base - uy * half, centre.y() + uy * base + ux * half),
        QPointF(centre.x() + ux * tip, centre.y() + uy * tip),
        QPointF(centre.x() + ux * base + uy * half, centre.y() + uy * base - ux * half)])
    outline = QPen(_rgba(dot_style.BLACK, dot_style.DARK_ALPHA), 2.5)
    outline.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(outline)
    painter.setBrush(_rgba(color, 1.0))
    painter.drawPolygon(points)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawPolygon(points)


def _paint_test_label(painter: QPainter, centre: QPointF, scale: float) -> None:
    """Simulated gaze always says so."""
    font = QFont()
    font.setPixelSize(max(8, round(8 * scale)))
    font.setBold(True)
    painter.setFont(font)
    box = QRectF(centre.x() - 15, centre.y() + dot_style.RING_OUTER * scale + 3, 30, 12)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(14, 20, 18, 204))
    painter.drawRoundedRect(box, 3, 3)
    painter.setPen(QColor(255, 228, 166))
    painter.drawText(box, Qt.AlignmentFlag.AlignCenter, "TEST")


def window_size(halo: float, scale: float) -> int:
    return dot_style.size_for(max(dot_style.MIN_HALO, min(dot_style.MAX_HALO, halo)), scale) + 8


class _Win32:
    """Click-through, no-activate, top-most and hidden from capture."""

    def __init__(self) -> None:
        from ctypes import wintypes as wt
        self.user32 = ct.WinDLL("user32", use_last_error=True)
        get_long = self.user32.GetWindowLongPtrW if ct.sizeof(ct.c_void_p) == 8 else self.user32.GetWindowLongW
        set_long = self.user32.SetWindowLongPtrW if ct.sizeof(ct.c_void_p) == 8 else self.user32.SetWindowLongW
        get_long.argtypes, get_long.restype = [wt.HWND, ct.c_int], ct.c_ssize_t
        set_long.argtypes, set_long.restype = [wt.HWND, ct.c_int, ct.c_ssize_t], ct.c_ssize_t
        self.get_long, self.set_long = get_long, set_long
        self.user32.SetWindowDisplayAffinity.argtypes = [wt.HWND, wt.DWORD]
        self.user32.SetWindowDisplayAffinity.restype = wt.BOOL

    def click_through(self, hwnd: int) -> None:
        style = self.get_long(hwnd, -20)
        # TRANSPARENT | TOOLWINDOW | TOPMOST | LAYERED | NOACTIVATE
        self.set_long(hwnd, -20, style | 0x20 | 0x80 | 0x8 | 0x80000 | 0x08000000)

    def exclude_from_capture(self, hwnd: int, exclude: bool) -> bool:
        return bool(self.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE if exclude else WDA_NONE))


_win32: _Win32 | None = None


def win32() -> _Win32 | None:
    global _win32
    if _win32 is None and sys.platform == "win32" and QGuiApplication.platformName() == "windows":
        _win32 = _Win32()
    return _win32


def physical_rect(screen: QScreen) -> Rect:
    geometry, ratio = screen.geometry(), screen.devicePixelRatio()
    return (geometry.x(), geometry.y(), round(geometry.width() * ratio), round(geometry.height() * ratio))


def screen_at(point: tuple[float, float]) -> QScreen | None:
    for screen in QGuiApplication.screens():
        left, top, width, height = physical_rect(screen)
        if left <= point[0] < left + width and top <= point[1] < top + height:
            return screen
    return None


def to_logical(screen: QScreen, point: tuple[float, float]) -> QPointF:
    geometry, ratio = screen.geometry(), screen.devicePixelRatio()
    return QPointF(geometry.x() + (point[0] - geometry.x()) / ratio,
                   geometry.y() + (point[1] - geometry.y()) / ratio)


class DotWindow(QWidget):
    FLAGS = (Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint |
             Qt.WindowType.WindowTransparentForInput | Qt.WindowType.WindowDoesNotAcceptFocus |
             Qt.WindowType.NoDropShadowWindowHint)

    def __init__(self, screen: QScreen, hide_from_capture: bool) -> None:
        super().__init__(None, self.FLAGS)
        self.setWindowTitle("EyeTrack gaze dot")
        for attribute in (Qt.WidgetAttribute.WA_TranslucentBackground, Qt.WidgetAttribute.WA_ShowWithoutActivating,
                          Qt.WidgetAttribute.WA_TransparentForMouseEvents, Qt.WidgetAttribute.WA_NoSystemBackground):
            self.setAttribute(attribute)
        self.setScreen(screen)
        self.screen_rect = physical_rect(screen)
        self.look: Look | None = None
        self.hide_from_capture = hide_from_capture
        self._native = False
        self.capture_excluded: bool | None = None
        """Whether Windows agreed to keep the dot out of recordings. None before it was asked."""

    def _prepare(self) -> None:
        if self._native:
            return
        self._native = True
        native = win32()
        if native is not None:
            hwnd = int(self.winId())
            native.click_through(hwnd)
            self.capture_excluded = native.exclude_from_capture(hwnd, self.hide_from_capture)

    def set_hidden_from_capture(self, value: bool) -> None:
        self.hide_from_capture = value
        native = win32()
        if self._native and native is not None:
            self.capture_excluded = native.exclude_from_capture(int(self.winId()), value)

    def place(self, centre: QPointF, look: Look) -> None:
        size = window_size(look["halo"] / look["ratio"], look["scale"])
        self.look = look
        left, top = round(centre.x() - size / 2), round(centre.y() - size / 2)
        if self.geometry().getRect() != (left, top, size, size):
            self.setGeometry(left, top, size, size)
        if not self.isVisible():
            self.show()
            self._prepare()
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        if not self.look:
            return
        painter = QPainter(self)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        painter.fillRect(self.rect(), Qt.GlobalColor.transparent)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        painter.setOpacity(self.look["opacity"])
        look = self.look
        paint_dot(painter, QPointF(self.width() / 2, self.height() / 2), look["state"],
                  look["halo"] / look["ratio"], edge=look["edge"], test=look["test"],
                  scale=look["scale"], style=look["style"])
        painter.end()


class DotOverlay:
    """The dot marker the controller drives (present/hide/close), with
    the wearer's style. hidden_by_user hides it without stopping tracking."""

    def __init__(self, *, style: str = "ring", size: str = "medium", opacity: str = "medium") -> None:
        self.style, self.size, self.opacity = style, size, opacity
        self.hide_from_capture = True
        self.hidden_by_user = False
        self.windows: dict[str, DotWindow] = {}
        self.visible = False
        self._present_again: Callable[[], None] | None = None

    def configure(self, *, style: str, size: str, opacity: str, hide_from_capture: bool) -> None:
        self.style, self.size, self.opacity = style, size, opacity
        if hide_from_capture != self.hide_from_capture:
            self.hide_from_capture = hide_from_capture
            for window in self.windows.values():
                window.set_hidden_from_capture(hide_from_capture)
        if self._present_again and self.visible:
            self._present_again()

    def _window(self, screen: QScreen) -> DotWindow:
        key = screen.name()
        window = self.windows.get(key)
        if window is None or window.screen_rect != physical_rect(screen):
            if window is not None:
                window.close()
            window = self.windows[key] = DotWindow(screen, self.hide_from_capture)
        return window

    def present(self, point: tuple[float, float] | None, *, state: str = "tracking", halo_px: float = 16.0,
                opacity: float = 1.0, edge: float | None = None, test: bool = False) -> None:
        self._present_again = lambda: self.present(point, state=state, halo_px=halo_px, opacity=opacity, edge=edge,
                                                   test=test)
        screen = screen_at(point) if point is not None else None
        if point is None or screen is None or opacity <= 0 or self.hidden_by_user:
            self.hide()
            return
        window = self._window(screen)
        for other in self.windows.values():
            if other is not window and other.isVisible():
                other.hide()
        window.place(to_logical(screen, point), {
            "state": state, "halo": halo_px, "edge": edge, "test": test, "ratio": screen.devicePixelRatio(),
            "opacity": opacity * (OPACITIES[self.opacity] if state != "motion" else 1.0),
            "scale": SIZES[self.size], "style": self.style})
        self.visible = True

    def hide(self) -> None:
        for window in self.windows.values():
            if window.isVisible():
                window.hide()
        self.visible = False

    def close(self) -> None:
        for window in self.windows.values():
            window.close()
        self.windows.clear()
        self.visible = False


class Cross(QPushButton):
    def paintEvent(self, _event: QPaintEvent) -> None:
        p = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.translate(self.rect().center())
        if not self.isEnabled():
            painter.setOpacity(.36)
        ring = p.accent if self.hasFocus() or self.underMouse() else p.border
        painter.setPen(QPen(QColor(ring), 2))
        painter.drawEllipse(QPointF(), 28, 28)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p.text))
        radius = 19 if self.isDown() else 22
        painter.drawEllipse(QPointF(), radius, radius)
        painter.setPen(QPen(QColor(p.bg), 2))
        painter.drawLine(QPointF(-8, 0), QPointF(8, 0))
        painter.drawLine(QPointF(0, -8), QPointF(0, 8))


class OffsetTarget(QDialog):
    """A deliberate target, independent of the mouse position that opened the menu."""
    chosen = Signal(tuple)

    def __init__(self) -> None:
        super().__init__(None, Qt.WindowType.Dialog | Qt.WindowType.WindowStaysOnTopHint)
        self.setObjectName("window")
        self.setWindowTitle("Adjust the dot")
        self.setFixedSize(380, 240)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        title = Label("Look at the cross", size=25, weight=QFont.Weight.DemiBold, display=True)
        layout.addWidget(title, 0, Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(Label("Keep still. Click the cross or press Enter.", role="muted"),
                         0, Qt.AlignmentFlag.AlignCenter)
        self.target = Cross()
        self.target.setCursor(Qt.CursorShape.PointingHandCursor)
        self.target.setAccessibleName("Adjust dot here")
        self.target.setStyleSheet("min-height: 64px; padding: 0; border: none;")
        self.target.setFixedSize(64, 64)
        self.target.setDefault(True)
        self.target.setEnabled(False)
        self.target.clicked.connect(self._choose)
        layout.addWidget(self.target, 1, Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(Label("Esc to cancel", size=13, role="muted"),
                         0, Qt.AlignmentFlag.AlignCenter)
        QTimer.singleShot(450, self, lambda: self.target.setEnabled(True))

    def _choose(self) -> None:
        point = self.target.mapToGlobal(self.target.rect().center())
        screen = QGuiApplication.screenAt(point)
        if screen is None:
            self.reject()
            return
        origin = screen.geometry().topLeft()
        delta = (QPointF(point) - QPointF(origin)) * screen.devicePixelRatio()
        self.chosen.emit((origin.x() + delta.x(), origin.y() + delta.y()))
        self.accept()


class AlignScreen(QWidget):
    """An intentional, temporary screen identity and saved-fit check."""

    def __init__(self, runtime: SharedTracking, motion: HeadMotion, cancel: Callable[[], None] | None) -> None:
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint |
                         Qt.WindowType.Tool)
        self.runtime, self.motion, self.cancel = runtime, motion, cancel
        self.single = motion.index == len(motion.CHECKS) - 1
        self.setWindowTitle("EyeTrack · Align main display")
        screen = QGuiApplication.primaryScreen()
        self.setScreen(screen)
        self.setGeometry(screen.geometry())
        self.setCursor(Qt.CursorShape.BlankCursor)
        self.last: tuple[int, str, bool] | None = None

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.cancel:
            self.cancel()
        event.accept()

    def refresh(self) -> None:
        state = self.motion.index, self.motion.problem, self.motion.tags is not None
        if state != self.last:
            self.last = state
            self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        with self.runtime.lock:
            motion = self.motion
            index, target, text, tags = motion.index, motion.target, motion.problem, motion.tags
            if self.last and self.last[0] == len(motion.CHECKS) - 1 and motion.saved is not None:
                self.single = True
        w, h = self.width(), self.height()
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(theme.DARK.bg))
        if tags:
            side = round(.13 * min(w, h))
            for (x, y), data in zip(((.1, .1), (.9, .1), (.9, .9), (.1, .9)), tags):
                rect = QRectF(x*w - side/2, y*h - side/2, side, side)
                p.fillRect(rect.adjusted(-side/5, -side/5, side/5, side/5), QColor("white"))
                p.drawImage(rect, QImage(data, 120, 120, 120, QImage.Format.Format_Grayscale8))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        centre = QPointF(target[0]*w, target[1]*h)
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
                   "Check saved screen" if self.single else f"Check {index + 1} of {len(motion.CHECKS)}")
        p.setPen(QColor("white"))
        p.setFont(theme.font(14))
        p.drawText(QRectF(w*.2, h*.82, w*.6, h*.11), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                   text or "Keep the monitor edges in view.")
        p.drawText(QRectF(0, h*.93, w, 23), Qt.AlignmentFlag.AlignCenter, "Esc cancels and uses eyes only")
        p.end()
        with self.runtime.lock:
            if tags and index == motion.index and motion.presented is None:
                motion.presented = self.runtime.capture_api.now().value_ns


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


class Target(NamedTuple):
    """The dot shown now, on one screen in its logical pixels."""
    screen: Rect
    centre: QPointF
    kind: str
    radius: float
    progress: float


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
             label: str = "") -> bool:
        """Move the target and paint it now. True once it is really on screen."""
        screen = screen_at(point)
        target = Target(physical_rect(screen), to_logical(screen, point), kind, radius, progress) if screen else None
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
