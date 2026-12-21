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

from PySide6.QtCore import QPointF, QRectF, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QDialog, QPushButton, QVBoxLayout, QWidget

from .. import dot_style
from . import theme
from .widgets import Label

SIZES = {"small": 13 / 16, "medium": 1.0, "large": 22 / 16}
OPACITIES = {"low": 0.5, "medium": 0.8, "high": 1.0}
WDA_NONE, WDA_EXCLUDEFROMCAPTURE = 0x0, 0x11


def _rgba(color, alpha):
    value = QColor(*color)
    value.setAlphaF(alpha)
    return value


def paint_dot(painter, centre, state="tracking", halo=dot_style.MIN_HALO, *, edge=None, test=False,
              scale=1.0, style="ring", accent=dot_style.ACCENT):
    """Draw one dot look centred at centre (logical px). The caller sets the
    painter opacity."""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    halo = max(dot_style.MIN_HALO, min(dot_style.MAX_HALO, float(halo)))
    if state not in ("error", "motion"):
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_rgba(accent, dot_style.HALO_FILL_ALPHA))
        painter.drawEllipse(centre, halo, halo)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(_rgba(accent, dot_style.HALO_EDGE_ALPHA), 1.0))
        painter.drawEllipse(centre, halo - 0.5, halo - 0.5)
    outer = dot_style.RING_OUTER * scale
    dark, light_width = dot_style.DARK_STROKE * scale, dot_style.LIGHT_STROKE * scale
    middle = outer - dark / 2
    light = (dot_style.GREY if state == "error" else dot_style.AMBER if state == "motion" else dot_style.WHITE)
    dashed = state in ("lost", "error")
    if style == "solid" and state not in ("error", "motion"):
        painter.setPen(QPen(_rgba(dot_style.BLACK, dot_style.DARK_ALPHA), dark * 0.7))
        painter.setBrush(_rgba(accent, 0.95) if not dashed else Qt.BrushStyle.NoBrush)
        painter.drawEllipse(centre, outer - dark * 0.35, outer - dark * 0.35)
        pen = QPen(_rgba(dot_style.WHITE, 1.0), light_width)
        if dashed:
            pen.setDashPattern([2.0, 1.4])
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(centre, outer - dark * 0.35, outer - dark * 0.35)
    else:
        if state != "error":
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_rgba(dot_style.WHITE, dot_style.FILL_ALPHA))
            painter.drawEllipse(centre, outer - dark, outer - dark)
        rect = QRectF(centre.x() - middle, centre.y() - middle, 2 * middle, 2 * middle)
        for color, width in (((*dot_style.BLACK,), dark), (light, light_width)):
            pen = QPen(_rgba(color, dot_style.DARK_ALPHA if width == dark else 1.0), width)
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if dashed:
                step = 360 / dot_style.DASHES
                for index in range(dot_style.DASHES):
                    painter.drawArc(rect, int((index + 0.2) * step * 16), int(step * 0.6 * 16))
            else:
                painter.drawEllipse(rect)
    if edge is not None:
        base, tip, half = outer + 1.0 * scale, outer + 7.0 * scale, 4.0 * scale
        ux, uy = math.cos(edge), math.sin(edge)
        points = QPolygonF([
            QPointF(centre.x() + ux * base - uy * half, centre.y() + uy * base + ux * half),
            QPointF(centre.x() + ux * tip, centre.y() + uy * tip),
            QPointF(centre.x() + ux * base + uy * half, centre.y() + uy * base - ux * half)])
        outline = QPen(_rgba(dot_style.BLACK, dot_style.DARK_ALPHA), 2.5)
        outline.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(outline)
        painter.setBrush(_rgba(light, 1.0))
        painter.drawPolygon(points)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPolygon(points)
    if test:
        label = QFont()
        label.setPixelSize(max(8, round(8 * scale)))
        label.setBold(True)
        painter.setFont(label)
        box = QRectF(centre.x() - 15, centre.y() + outer + 3, 30, 12)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(14, 20, 18, 204))
        painter.drawRoundedRect(box, 3, 3)
        painter.setPen(QColor(255, 228, 166))
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, "TEST")
    painter.restore()


def window_size(halo, scale):
    return dot_style.size_for(max(dot_style.MIN_HALO, min(dot_style.MAX_HALO, halo)), scale) + 8


class _Win32:
    """Click-through, no-activate, top-most and hidden from capture."""

    def __init__(self):
        from ctypes import wintypes as wt
        self.user32 = ct.WinDLL("user32", use_last_error=True)
        get_long = self.user32.GetWindowLongPtrW if ct.sizeof(ct.c_void_p) == 8 else self.user32.GetWindowLongW
        set_long = self.user32.SetWindowLongPtrW if ct.sizeof(ct.c_void_p) == 8 else self.user32.SetWindowLongW
        get_long.argtypes, get_long.restype = [wt.HWND, ct.c_int], ct.c_ssize_t
        set_long.argtypes, set_long.restype = [wt.HWND, ct.c_int, ct.c_ssize_t], ct.c_ssize_t
        self.get_long, self.set_long = get_long, set_long
        self.user32.SetWindowDisplayAffinity.argtypes = [wt.HWND, wt.DWORD]
        self.user32.SetWindowDisplayAffinity.restype = wt.BOOL

    def click_through(self, hwnd):
        style = self.get_long(hwnd, -20)
        # TRANSPARENT | TOOLWINDOW | TOPMOST | LAYERED | NOACTIVATE
        self.set_long(hwnd, -20, style | 0x20 | 0x80 | 0x8 | 0x80000 | 0x08000000)

    def exclude_from_capture(self, hwnd, exclude):
        return bool(self.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE if exclude else WDA_NONE))


_win32 = None


def win32():
    global _win32
    if _win32 is None and sys.platform == "win32" and QGuiApplication.platformName() == "windows":
        _win32 = _Win32()
    return _win32


def physical_rect(screen):
    geometry, ratio = screen.geometry(), screen.devicePixelRatio()
    return (geometry.x(), geometry.y(), round(geometry.width() * ratio), round(geometry.height() * ratio))


def screen_at(point):
    for screen in QGuiApplication.screens():
        left, top, width, height = physical_rect(screen)
        if left <= point[0] < left + width and top <= point[1] < top + height:
            return screen
    return None


def to_logical(screen, point):
    geometry, ratio = screen.geometry(), screen.devicePixelRatio()
    return QPointF(geometry.x() + (point[0] - geometry.x()) / ratio,
                   geometry.y() + (point[1] - geometry.y()) / ratio)


class DotWindow(QWidget):
    FLAGS = (Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint |
             Qt.WindowType.WindowTransparentForInput | Qt.WindowType.WindowDoesNotAcceptFocus |
             Qt.WindowType.NoDropShadowWindowHint)

    def __init__(self, screen, hide_from_capture=True):
        super().__init__(None, self.FLAGS)
        self.setWindowTitle("EyeTrack gaze dot")
        for attribute in (Qt.WidgetAttribute.WA_TranslucentBackground, Qt.WidgetAttribute.WA_ShowWithoutActivating,
                          Qt.WidgetAttribute.WA_TransparentForMouseEvents, Qt.WidgetAttribute.WA_NoSystemBackground):
            self.setAttribute(attribute)
        self.setScreen(screen)
        self.screen_rect = physical_rect(screen)
        self.look = None
        self.hide_from_capture = hide_from_capture
        self._native = False
        self.capture_excluded = None

    def _prepare(self):
        if self._native:
            return
        self._native = True
        native = win32()
        if native is not None:
            hwnd = int(self.winId())
            native.click_through(hwnd)
            self.capture_excluded = native.exclude_from_capture(hwnd, self.hide_from_capture)

    def set_hidden_from_capture(self, value):
        self.hide_from_capture = value
        native = win32()
        if self._native and native is not None:
            self.capture_excluded = native.exclude_from_capture(int(self.winId()), value)

    def place(self, centre, look):
        size = window_size(look["halo"] / look["ratio"], look["scale"])
        self.look = look
        left, top = round(centre.x() - size / 2), round(centre.y() - size / 2)
        if self.geometry().getRect() != (left, top, size, size):
            self.setGeometry(left, top, size, size)
        if not self.isVisible():
            self.show()
            self._prepare()
        self.update()

    def paintEvent(self, _event):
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
    """The dot marker the controller drives (present/show/hide/close), with
    the wearer's style. hidden_by_user hides it without stopping tracking."""

    def __init__(self, *, style="ring", size="medium", opacity="medium", hide_from_capture=True):
        self.style, self.size, self.opacity = style, size, opacity
        self.hide_from_capture = hide_from_capture
        self.hidden_by_user = False
        self.windows = {}
        self.visible = False
        self.last = None

    def configure(self, *, style=None, size=None, opacity=None, hide_from_capture=None):
        self.style = style or self.style
        self.size = size or self.size
        self.opacity = opacity or self.opacity
        if hide_from_capture is not None and hide_from_capture != self.hide_from_capture:
            self.hide_from_capture = hide_from_capture
            for window in self.windows.values():
                window.set_hidden_from_capture(hide_from_capture)
        if self.last is not None and self.visible:
            self.present(*self.last[0], **self.last[1])

    def _window(self, screen):
        key = screen.name()
        window = self.windows.get(key)
        if window is None or window.screen_rect != physical_rect(screen):
            if window is not None:
                window.close()
            window = self.windows[key] = DotWindow(screen, self.hide_from_capture)
        return window

    def present(self, point, *, state="tracking", halo_px=16.0, opacity=1.0, edge=None, test=False):
        self.last = ((point,), dict(state=state, halo_px=halo_px, opacity=opacity, edge=edge, test=test))
        screen = screen_at(point) if point is not None else None
        if screen is None or opacity <= 0 or self.hidden_by_user:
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

    def show(self, point, *, kind="motion", radius=11, progress=0.0, label=""):
        self.present(point, state="motion")

    def hide(self):
        for window in self.windows.values():
            if window.isVisible():
                window.hide()
        self.visible = False

    def close(self):
        for window in self.windows.values():
            window.close()
        self.windows.clear()
        self.visible = False


class Cross(QPushButton):
    def paintEvent(self, _event):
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

    def __init__(self):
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

    def _choose(self):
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

    def __init__(self, runtime, motion, cancel):
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint |
                         Qt.WindowType.Tool)
        self.runtime, self.motion, self.cancel = runtime, motion, cancel
        self.single = motion.index == len(motion.CHECKS) - 1
        self.setWindowTitle("EyeTrack · Align main display")
        screen = QGuiApplication.primaryScreen()
        self.setScreen(screen)
        self.setGeometry(screen.geometry())
        self.setCursor(Qt.CursorShape.BlankCursor)
        self.last = None

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.close()

    def closeEvent(self, event):
        if self.cancel:
            self.cancel()
        event.accept()

    def refresh(self):
        state = self.motion.index, self.motion.problem, self.motion.tags is not None
        if state != self.last:
            self.last = state
            self.update()

    def paintEvent(self, _event):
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
        if "synchronized" in text:
            text = "Hold still while the cameras catch up."
        p.drawText(QRectF(w*.2, h*.82, w*.6, h*.11), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                   text or "Keep the monitor edges in view.")
        p.drawText(QRectF(0, h*.93, w, 23), Qt.AlignmentFlag.AlignCenter, "Esc cancels and uses eyes only")
        p.end()
        with self.runtime.lock:
            if tags and index == motion.index and motion.presented is None:
                motion.presented = self.runtime.capture_api.now().value_ns


class StageWindow(QWidget):
    """One dimmed display during Fit to screen. Targets are painted here."""

    def __init__(self, stage, screen, primary):
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint |
                         Qt.WindowType.Tool)
        self.setWindowTitle("EyeTrack fit to screen")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.stage, self.screen_rect, self.primary = stage, physical_rect(screen), primary
        self.setScreen(screen)
        self.setGeometry(screen.geometry())
        self.setCursor(Qt.CursorShape.BlankCursor)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.stage.cancelled()
        elif event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return) and not event.isAutoRepeat():
            self.stage.resume()

    def closeEvent(self, event):
        if self in self.stage.windows:
            self.stage.cancelled()
        event.accept()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(0, 0, 0, 228))
        target = self.stage.target
        if target and target[0] == self.screen_rect:
            _, centre, kind, radius, progress = target
            local = centre - QPointF(self.geometry().topLeft())
            accent = QColor(theme.SIGNAL)
            if kind == "confirmed":
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(accent)
                painter.drawEllipse(local, 14, 14)
                pen = QPen(QColor("#ffffff"), 2.2)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                painter.setPen(pen)
                path = QPainterPath(local + QPointF(-5.5, 0.5))
                path.lineTo(local + QPointF(-1.5, 4.5))
                path.lineTo(local + QPointF(6, -4))
                painter.drawPath(path)
            else:
                painter.setPen(QPen(QColor(255, 255, 255, 235), 2))
                painter.setBrush(QColor(255, 255, 255, 26))
                painter.drawEllipse(local, radius, radius)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor("#ffffff"))
                painter.drawEllipse(local, 2.5, 2.5)
                if progress > 0:
                    pen = QPen(accent, 3)
                    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                    painter.setPen(pen)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    ring = radius + 5
                    painter.drawArc(QRectF(local.x() - ring, local.y() - ring, 2 * ring, 2 * ring),
                                    90 * 16, int(-360 * 16 * progress))
        if self.stage.paused:
            painter.setPen(QColor("#ffffff"))
            painter.setFont(theme.font(29, QFont.Weight.DemiBold, display=True))
            painter.drawText(self.rect().adjusted(16, -180, -16, 0), Qt.AlignmentFlag.AlignCenter,
                             self.stage.caption)
            painter.setFont(theme.font(16))
            flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap
            width = min(540, self.width() - 40)
            painter.drawText(QRectF((self.width() - width) / 2, self.height() / 2 - 60, width, 120), flags,
                             self.stage.reason)
            painter.setFont(theme.font(16, QFont.Weight.DemiBold))
            painter.drawText(self.rect().adjusted(16, 180, -16, 0), Qt.AlignmentFlag.AlignCenter, self.stage.detail)
        elif (target and target[0] == self.screen_rect) or (not target and self.primary):
            caption = theme.font(18 if self.width() >= 600 else 15, QFont.Weight.DemiBold, display=True)
            painter.setFont(caption)
            painter.setPen(QColor(255, 255, 255, 235))
            y = 24 if target and local.y() > self.height() * .66 else self.height() - 100
            bottom = QRectF(0, y, self.width(), 26)
            painter.drawText(bottom, Qt.AlignmentFlag.AlignCenter, self.stage.caption)
            painter.setFont(theme.font(14))
            painter.setPen(QColor(255, 255, 255, 170))
            painter.drawText(QRectF(0, y + 30, self.width(), 20), Qt.AlignmentFlag.AlignCenter,
                             self.stage.detail)
            width = min(self.stage.total * 14, self.width() - 40)
            painter.setPen(Qt.PenStyle.NoPen)
            for index in range(self.stage.total):
                pitch = width / self.stage.total
                painter.setBrush(QColor(theme.SIGNAL) if index < self.stage.done else QColor(255, 255, 255, 75))
                painter.drawEllipse(QPointF((self.width() - width) / 2 + (index + .5) * pitch, y + 62), 3, 3)
        painter.end()
        if target and target[0] == self.screen_rect and _event.region().contains(local.toPoint()):
            self.stage.painted = target


class ScreenFitStage:
    """Dims every display while today's calibration runs, and is the
    reference marker the ReferencePresenter moves. Esc cancels."""
    CAPTION = "Keep your head still and look at each dot until it fills"

    def __init__(self, on_cancel, on_resume):
        self.on_cancel, self.on_resume = on_cancel, on_resume
        self.windows = []
        self.target = self.painted = None
        self.caption, self.detail, self.progress = self.CAPTION, "Esc stops", 0.0
        self.done = self.total = 0
        self.paused, self.reason = False, ""
        self._progress_state = None

    @property
    def active(self):
        return bool(self.windows)

    def open(self):
        if self.windows:
            return
        primary = QGuiApplication.primaryScreen()
        self.set_progress(0, 0, "countdown")
        self.windows = [StageWindow(self, screen, screen is primary) for screen in QGuiApplication.screens()]
        for window in self.windows:
            window.show()
        self.focus()

    def focus(self):
        main = next(window for window in self.windows if window.primary)
        main.raise_()
        main.activateWindow()
        main.setFocus()

    def set_progress(self, done, total, phase, message=None, retry=None, *, rechecking=False):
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

    def resume(self):
        if self.active and self.paused:
            self.on_resume()

    def cancelled(self):
        self.on_cancel()

    def show(self, point, *, kind="target", radius=14, progress=0.0, label=""):
        screen = screen_at(point)
        target = (physical_rect(screen), to_logical(screen, point), kind, radius, progress) if screen else None
        if target and self.target == target and self.painted == target:
            return True
        previous = self.target
        self.target = target
        self.painted = None
        for window in self.windows:
            if target and window.screen_rect == target[0] and previous and previous[:2] == target[:2]:
                centre = target[1] - QPointF(window.geometry().topLeft())
                extent = max(previous[3], target[3]) + 10
                window.repaint(QRectF(centre.x() - extent, centre.y() - extent,
                                      2 * extent, 2 * extent).toAlignedRect())
            elif (target and window.screen_rect == target[0]) or (previous and window.screen_rect == previous[0]):
                window.repaint()
        return target is not None and self.painted == target

    def hide(self):
        if self.target is not None:
            self.target = self.painted = None
            for window in self.windows:
                window.update()

    def close(self):
        windows, self.windows = self.windows, []
        for window in windows:
            window.close()
        self.target = self.painted = None
