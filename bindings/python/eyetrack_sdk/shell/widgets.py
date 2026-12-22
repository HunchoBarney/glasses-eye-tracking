"""Shared controls for setup and everyday tracking."""
from __future__ import annotations

import math
import re
from collections.abc import Iterable, Iterator, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

from PySide6.QtCore import QEasingCurve, QPointF, QRectF, QSignalBlocker, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QCheckBox, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from . import theme

if TYPE_CHECKING:
    from PySide6.QtCore import QEvent, QPoint
    from PySide6.QtGui import QKeyEvent, QMouseEvent, QPaintEvent

_ICONS: dict[str, list[str | tuple[str, float, float, float]]] = {
    "eye": [
        "M1.5 8 C3.5 4 6 3 8 3 C10 3 12.5 4 14.5 8 C12.5 12 10 13 8 13 C6 13 3.5 12 1.5 8 Z", ("circle", 8, 8, 2.3)],
    "orbit": [("circle", 8, 8, 6.3), ("circle", 8, 8, 2.4)],
    "sliders": ["M2 5 H4 M8 5 H14 M2 11 H8 M12 11 H14", ("circle", 6, 5, 2), ("circle", 10, 11, 2)],
    "target": [("circle", 8, 8, 4.5), "M8 1.5 V4 M8 12 V14.5 M1.5 8 H4 M12 8 H14.5"],
    "glasses": [
        ("circle", 4.3, 9.5, 2.8), ("circle", 11.7, 9.5, 2.8),
        "M7.1 9.3 C7.7 8.7 8.3 8.7 8.9 9.3 M1.5 9 L2.5 5.5 M14.5 9 L13.5 5.5"],
    "pause": ["M5.5 3.5 V12.5 M10.5 3.5 V12.5"],
    "play": ["M5 3.5 L12.5 8 L5 12.5 Z"],
    "person": [("circle", 8, 5.5, 2.8), "M2.5 14 C3 10.8 5.2 9.5 8 9.5 C10.8 9.5 13 10.8 13.5 14"],
    "gear": [
        ("circle", 8, 8, 2.2), "M8 1.5 V3.3 M8 12.7 V14.5 M1.5 8 H3.3 M12.7 8 H14.5",
        "M3.4 3.4 L4.7 4.7 M11.3 11.3 L12.6 12.6 M3.4 12.6 L4.7 11.3 M11.3 4.7 L12.6 3.4", ("circle", 8, 8, 4.7)],
    "power": [
        "M8 1.8 V7.5",
        ("M4.6 3.9 C2.6 5.3 2.2 8.2 3.5 10.3 C4.8 12.4 7.6 13.3 9.9 12.4 "
         "C12.2 11.5 13.6 9 13 6.6 C12.7 5.5 12.1 4.6 11.4 3.9")],
    "chevron": ["M6 3.5 L10.5 8 L6 12.5"],
    "chevron_down": ["M3.5 6 L8 10.5 L12.5 6"],
    "check": ["M3 8.5 L6.5 12 L13 4.5"],
    "x": ["M4 4 L12 12 M12 4 L4 12"],
    "camera": ["M1.8 4.5 H10.5 V11.5 H1.8 Z", "M10.5 7 L14.2 5 V11 L10.5 9"],
    "display": ["M1.8 2.8 H14.2 V10.8 H1.8 Z", "M5.5 13.8 H10.5 M8 10.8 V13.8"],
    "shield": ["M8 1.6 L13.5 3.6 V7.8 C13.5 11 11 13.4 8 14.4 C5 13.4 2.5 11 2.5 7.8 V3.6 Z"],
    "keyboard": ["M1.5 4 H14.5 V12 H1.5 Z", "M4 7 H4.5 M7 7 H7.5 M10 7 H10.5 M5 9.8 H11"],
    "refresh": ["M13.5 8 A5.5 5.5 0 1 1 11.8 4 M12 1.5 V4.5 H9"],
    "warn": ["M8 2 L14.5 13.5 H1.5 Z", "M8 6.3 V9.4 M8 11.4 V11.6"],
    "info": [("circle", 8, 8, 6.2), "M8 7.3 V11.3 M8 4.9 V5.1"],
    "up": ["M8 13.5 V2.8 M3.8 7 L8 2.8 L12.2 7"],
    "down": ["M8 2.5 V13.2 M3.8 9 L8 13.2 L12.2 9"],
    "left": ["M13.5 8 H2.8 M7 3.8 L2.8 8 L7 12.2"],
    "right": ["M2.5 8 H13.2 M9 3.8 L13.2 8 L9 12.2"],
    "pointer": ["M3.5 2.5 L12.5 8.5 L8.4 9.4 L10.7 13.6 L9 14.4 L6.8 10.3 L3.5 13 Z"],
    "plus": ["M8 3 V13 M3 8 H13"],
    "trash": ["M2.5 4.5 H13.5 M6 4.5 V2.8 H10 V4.5 M4 4.5 L4.8 14 H11.2 L12 4.5"],
}


@lru_cache(maxsize=128)
def vector_path(spec: str) -> QPainterPath:
    path = QPainterPath()
    tokens = re.findall(r"[A-Za-z]|-?\d*\.?\d+", spec)
    index, command, start = 0, None, QPointF()

    def number() -> float:
        nonlocal index
        index += 1
        return float(tokens[index - 1])

    last = QPointF()
    while index < len(tokens):
        if tokens[index][0].isalpha():
            command = tokens[index]
            index += 1
            if command == "Z":
                path.closeSubpath()
                last = start
                continue
        if command == "M":
            last = QPointF(number(), number())
            start = last
            path.moveTo(last)
            command = "L"
        elif command == "L":
            last = QPointF(number(), number())
            path.lineTo(last)
        elif command == "H":
            last = QPointF(number(), last.y())
            path.lineTo(last)
        elif command == "V":
            last = QPointF(last.x(), number())
            path.lineTo(last)
        elif command == "C":
            c1, c2, last = QPointF(number(), number()), QPointF(number(), number()), QPointF(number(), number())
            path.cubicTo(c1, c2, last)
        elif command == "A":
            rx, _ry, _rot, large, sweep, x, y = (number() for _ in range(7))
            end = QPointF(x, y)
            centre = _arc_centre(last, end, rx, large, sweep)
            a0 = math.degrees(math.atan2(-(last.y() - centre.y()), last.x() - centre.x()))
            a1 = math.degrees(math.atan2(-(end.y() - centre.y()), end.x() - centre.x()))
            span = a1 - a0
            if sweep:
                span = span - 360 if span > 0 else span
            else:
                span = span + 360 if span < 0 else span
            if large and abs(span) < 180:
                span = span + 360 if span > 0 else span - 360
            path.arcTo(QRectF(centre.x() - rx, centre.y() - rx, 2 * rx, 2 * rx), a0, span)
            last = end
        else:
            index += 1
    return path


def _arc_centre(p0: QPointF, p1: QPointF, r: float, large: float, sweep: float) -> QPointF:
    mx, my = (p0.x() + p1.x()) / 2, (p0.y() + p1.y()) / 2
    dx, dy = p1.x() - p0.x(), p1.y() - p0.y()
    distance = math.hypot(dx, dy) or 1e-6
    h = math.sqrt(max(0.0, r * r - (distance / 2) ** 2))
    ux, uy = -dy / distance, dx / distance
    sign = 1 if large != sweep else -1
    return QPointF(mx + sign * h * ux, my + sign * h * uy)


def draw_icon(painter: QPainter, name: str, rect: QRectF, color: str | QColor, stroke: float = 1.5) -> None:
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.translate(rect.x(), rect.y())
    scale = min(rect.width(), rect.height()) / 16
    painter.scale(scale, scale)
    pen = QPen(QColor(color), stroke)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    for part in _ICONS[name]:
        if isinstance(part, tuple):
            _, x, y, r = part
            painter.drawEllipse(QPointF(x, y), r, r)
        else:
            painter.drawPath(vector_path(part))
    painter.restore()


def icon(name: str, color: str | None = None, size: int = 16) -> QIcon:
    pixmap = QPixmap(size * 2, size * 2)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    draw_icon(painter, name, QRectF(0, 0, size, size), color or theme.current().text)
    painter.end()
    return QIcon(pixmap)


class Icon(QWidget):
    def __init__(self, name: str, size: int = 16, color: str | None = None) -> None:
        super().__init__()
        self.name, self.color = name, color
        self.setFixedSize(size, size)

    def set(self, name: str | None = None, color: str | None = None) -> None:
        if (name or self.name, color) == (self.name, self.color):
            return
        self.name = name or self.name
        self.color = color
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        draw_icon(painter, self.name, QRectF(self.rect()), theme.current().color(self.color or "muted"), 1.35)


_DOTS = {
    "E": (63, 32, 32, 62, 32, 32, 63),
    "Y": (65, 34, 20, 8, 8, 8, 8),
    "T": (127, 8, 8, 8, 8, 8, 8),
    "R": (62, 33, 33, 62, 36, 34, 33),
    "A": (8, 20, 34, 65, 127, 65, 65),
    "C": (30, 33, 64, 64, 64, 33, 30),
    "K": (33, 34, 36, 56, 36, 34, 33),
    "1": (4, 12, 20, 4, 4, 4, 31),
    "2": (14, 17, 1, 2, 4, 8, 31),
    "3": (31, 2, 4, 14, 1, 17, 14),
}


def matrix(painter: QPainter, text: str, centre: QPointF, pitch: float, ink: str) -> None:
    glyphs = [_DOTS[letter] for letter in text]
    widths = [max(rows).bit_length() for rows in glyphs]
    x = centre.x() - (sum(widths) + 2 * len(text) - 3) * pitch / 2
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(ink))
    radius = pitch * .45
    for rows, width in zip(glyphs, widths):
        for row, bits in enumerate(rows):
            for col in range(width):
                if bits & (1 << (width - 1 - col)):
                    painter.drawEllipse(QPointF(x + col * pitch, centre.y() + (row - 3) * pitch), radius, radius)
        x += (width + 2) * pitch


def app_image() -> QImage:
    image = QImage(128, 128, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#101010"))
    painter.drawRoundedRect(QRectF(4, 4, 120, 120), 32, 32)
    painter.setBrush(QColor("#f5f5f5"))
    for sign in (-1, 1):
        for x, y in enumerate((0, 1, 2, 3, 3.6, 4, 4.1, 4, 3.6, 3, 2, 1, 0)):
            painter.drawEllipse(QPointF(16 + x * 8, 64 + sign * y * 8), 3.35, 3.35)
    painter.setBrush(QColor(theme.SIGNAL))
    painter.drawEllipse(QPointF(64, 64), 17, 17)
    painter.end()
    return image


class Wordmark(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(146, 34)
        self.setAccessibleName("EyeTrack")

    def paintEvent(self, _event: QPaintEvent) -> None:
        p = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        matrix(painter, "EYETRACK", QPointF(67, 17), 2.03, p.text)
        painter.setBrush(QColor(theme.SIGNAL))
        painter.drawEllipse(QPointF(141, 12), 4, 4)


class Label(QLabel):
    def __init__(self, text: str = "", *, size: int = 14, weight: QFont.Weight = QFont.Weight.Normal,
                 role: str | None = None, wrap: bool = False, display: bool = False,
                 parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setFont(theme.font(size, weight, display))
        if role:
            self.setProperty("role", role)
        self.setWordWrap(wrap)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)


class Button(QPushButton):
    def __init__(self, text: str, kind: str | None, icon_name: str | None) -> None:
        super().__init__(text)
        self.icon_name = icon_name
        if kind:
            self.setProperty("kind", kind)
        self._refresh_icon()

    def _refresh_icon(self) -> None:
        if self.icon_name:
            p = theme.current()
            self.setIcon(icon(self.icon_name, "#ffffff" if self.property("kind") == "accent" else p.muted))

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == event.Type.StyleChange:
            self._refresh_icon()


def button(text: str, kind: str | None = None, icon_name: str | None = None) -> Button:
    widget = Button(text, kind, icon_name)
    widget.setFont(theme.font(14))
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    return widget


class Switch(QCheckBox):
    def __init__(self, checked: bool, label: str) -> None:
        super().__init__()
        self.setFixedSize(50, 36)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(label)
        super().setChecked(checked)
        self.slide = QVariantAnimation(self)
        self.slide.setDuration(115)
        self.slide.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.slide.valueChanged.connect(lambda _: self.update())
        self.toggled.connect(self._slide)

    def _slide(self, value: bool) -> None:
        self.slide.stop()
        self.slide.setStartValue(15 if value else 35)
        self.slide.setEndValue(35 if value else 15)
        self.slide.start()

    def setChecked(self, value: bool) -> None:
        if self.isChecked() != bool(value):
            with QSignalBlocker(self):
                super().setChecked(value)
            self._slide(value)

    def hitButton(self, point: QPoint) -> bool:
        return self.rect().contains(point)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Enter, Qt.Key.Key_Return):
            self.click()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, _event: QPaintEvent) -> None:
        p = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.isEnabled():
            painter.setOpacity(.55)
        rect = QRectF(5, 7, 40, 22)
        checked = self.isChecked()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p.text if checked else "#707070" if p.dark else "#868686"))
        painter.drawRoundedRect(rect, 11, 11)
        sliding = self.slide.state() == QVariantAnimation.State.Running
        x = self.slide.currentValue() if sliding else 35 if checked else 15
        painter.setBrush(QColor(p.bg if checked else "#ffffff"))
        radius = 9 if self.isDown() else 8
        painter.drawEllipse(QPointF(x, 18), radius, radius)
        if self.hasFocus() or self.underMouse():
            painter.setPen(QPen(QColor(p.accent if self.hasFocus() else p.muted), 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect.adjusted(-3, -3, 3, 3), 14, 14)


class Segmented(QWidget):
    changed = Signal(str)

    def __init__(self, options: Iterable[tuple[str, str]], value: str) -> None:
        super().__init__()
        self.options, self.value = list(options), value
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFont(theme.font(13))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._size()
        self.setMouseTracking(True)
        self.hover: str | None = None
        self.slide = QVariantAnimation(self)
        self.slide.setDuration(125)
        self.slide.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.slide.valueChanged.connect(lambda _: self.update())
        self.set_value(value)

    def _size(self) -> None:
        metrics = self.fontMetrics()
        self.widths = [metrics.horizontalAdvance(label) + 24 for _, label in self.options]
        self.setFixedSize(sum(self.widths) + 4, 36)

    def _positions(self) -> Iterator[tuple[str, str, QRectF]]:
        x = 2
        for (key, label), width in zip(self.options, self.widths):
            yield key, label, QRectF(x, 4, width, 28)
            x += width

    def _selected(self) -> QRectF:
        if self.slide.state() == QVariantAnimation.State.Running:
            sliding: QRectF = self.slide.currentValue()
            return sliding
        return next(rect for key, _, rect in self._positions() if key == self.value)

    def set_value(self, value: str) -> None:
        previous = self._selected()
        self.slide.stop()
        self.value = value
        if self.isVisible():
            self.slide.setStartValue(previous)
            self.slide.setEndValue(self._selected())
            self.slide.start()
        self.setAccessibleName(dict(self.options)[value])
        self.update()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() not in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            super().keyPressEvent(event)
            return
        keys = [key for key, _ in self.options]
        step = 1 if event.key() == Qt.Key.Key_Right else -1
        self.set_value(keys[(keys.index(self.value) + step) % len(keys)])
        self.changed.emit(self.value)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self.hover = next((key for key, _, rect in self._positions() if rect.contains(event.position())), None)
        self.update()

    def leaveEvent(self, event: QEvent) -> None:
        self.hover = None
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        for key, _, rect in self._positions():
            if rect.left() <= event.position().x() < rect.right():
                if key != self.value:
                    self.set_value(key)
                    self.changed.emit(key)
                return

    def paintEvent(self, _event: QPaintEvent) -> None:
        p = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(p.accent), 1.5) if self.hasFocus() else Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p.raised))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 17, 17)
        selected = self._selected().adjusted(2, 0, -2, 0)
        for key, label, rect in self._positions():
            if self.hover == key:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(p.hover))
                painter.drawRoundedRect(rect.adjusted(2, 0, -2, 0), 14, 14)
            painter.setPen(QColor(p.muted))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p.text))
        painter.drawRoundedRect(selected, 14, 14)
        painter.setClipRect(selected)
        painter.setPen(QColor(p.bg))
        for _, label, rect in self._positions():
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)


class Badge(QWidget):
    """A short status label with an optional check or warning mark."""

    def __init__(self, text: str, color: str) -> None:
        super().__init__()
        self.text, self.color = text, color
        self.setFont(theme.font(13))
        self._size()

    def _size(self) -> None:
        self.setAccessibleName(self.text)
        self.setFixedSize(self.fontMetrics().horizontalAdvance(self.text) + 30, 24)

    def set(self, text: str, color: str) -> None:
        if (text, color) != (self.text, self.color):
            self.text, self.color = text, color
            self._size()
            self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        p = theme.current()
        tone = QColor(p.status(self.color))
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.color in ("success", "warning", "danger"):
            draw_icon(painter, "check" if self.color == "success" else "warn", QRectF(3, 4, 16, 16), tone, 1.7)
        painter.setPen(tone if self.color != "neutral" else QColor(p.muted))
        painter.drawText(QRectF(22, 0, self.width() - 22, 24), Qt.AlignmentFlag.AlignVCenter, self.text)



class Kbd(QLabel):
    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.setFont(theme.font(13))
        self.setProperty("role", "key")


class Card(QFrame):
    """A rounded box. What it holds goes in body, from top to bottom."""

    def __init__(self) -> None:
        super().__init__()
        self.setProperty("role", "card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(0)


def setting_row(title: str, detail: str | None, control: QWidget | Sequence[QWidget], first: bool = False) -> QFrame:
    row = QFrame()
    row.setProperty("role", "row")
    row.setProperty("first", "true" if first else "false")
    stacked = isinstance(control, Segmented) and control.width() > 310
    layout = QVBoxLayout(row) if stacked else QHBoxLayout(row)
    layout.setContentsMargins(16, 9, 16, 9)
    layout.setSpacing(12)
    text = QVBoxLayout()
    text.setSpacing(2)
    text.addWidget(Label(title, size=16, wrap=True))
    if detail:
        text.addWidget(Label(detail, size=13, role="muted", wrap=True))
    layout.addLayout(text, 1)
    for item in [control] if isinstance(control, QWidget) else control:
        layout.addWidget(item, 0, Qt.AlignmentFlag.AlignLeft if stacked else Qt.AlignmentFlag.AlignVCenter)
    return row


def section(title: str, rows: Iterable[QWidget], note: str | None = None) -> QWidget:
    box = QWidget()
    layout = QVBoxLayout(box)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)
    layout.addWidget(Label(title, size=14))
    if note:
        layout.addWidget(Label(note, size=13, role="muted", wrap=True))
    frame = Card()
    for index, row in enumerate(rows):
        row.setProperty("first", "true" if index == 0 else "false")
        frame.body.addWidget(row)
    layout.addWidget(frame)
    return box
