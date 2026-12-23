"""The gaze dot as Qt windows.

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
from typing import TYPE_CHECKING, TypedDict

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from .. import dot_style
from .screens import physical_rect, screen_at, to_logical

if TYPE_CHECKING:
    from PySide6.QtGui import QPaintEvent, QScreen

SIZES = {"small": 13 / 16, "medium": 1.0, "large": 22 / 16}
OPACITIES = {"low": 0.5, "medium": 0.8, "high": 1.0}

# Windows' own names, from winuser.h.
GWL_EXSTYLE = -20
WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_EX_TOOLWINDOW = 0x8, 0x20, 0x80
WS_EX_LAYERED, WS_EX_NOACTIVATE = 0x80000, 0x8000000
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
        paint_test_label(painter, centre, dot_style.RING_OUTER * scale + 3, scale)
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


def paint_test_label(painter: QPainter, centre: QPointF, below: float, scale: float = 1.0) -> None:
    """Simulated gaze always says so, this far below the centre of its dot."""
    font = QFont()
    font.setPixelSize(max(8, round(8 * scale)))
    font.setBold(True)
    painter.setFont(font)
    box = QRectF(centre.x() - 15, centre.y() + below, 30, 12)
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
        self.set_long(hwnd, GWL_EXSTYLE, self.get_long(hwnd, GWL_EXSTYLE) | WS_EX_TOPMOST | WS_EX_TRANSPARENT |
                      WS_EX_TOOLWINDOW | WS_EX_LAYERED | WS_EX_NOACTIVATE)

    def exclude_from_capture(self, hwnd: int, exclude: bool) -> bool:
        return bool(self.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE if exclude else WDA_NONE))


_win32: _Win32 | None = None


def win32() -> _Win32 | None:
    global _win32
    if _win32 is None and sys.platform == "win32" and QGuiApplication.platformName() == "windows":
        _win32 = _Win32()
    return _win32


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
