"""Small custom-painted controls in the Windows 11 register."""
from __future__ import annotations

import math
import re

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout,
                               QWidget)

from . import theme

_ICONS = {
    "eye": ["M1.5 8 C3.5 4 6 3 8 3 C10 3 12.5 4 14.5 8 C12.5 12 10 13 8 13 C6 13 3.5 12 1.5 8 Z", ("circle", 8, 8, 2.3)],
    "target": [("circle", 8, 8, 4.5), "M8 1.5 V4 M8 12 V14.5 M1.5 8 H4 M12 8 H14.5"],
    "glasses": [("circle", 4.3, 9.5, 2.8), ("circle", 11.7, 9.5, 2.8), "M7.1 9.3 C7.7 8.7 8.3 8.7 8.9 9.3 M1.5 9 L2.5 5.5 M14.5 9 L13.5 5.5"],
    "pause": ["M5.5 3.5 V12.5 M10.5 3.5 V12.5"],
    "play": ["M5 3.5 L12.5 8 L5 12.5 Z"],
    "person": [("circle", 8, 5.5, 2.8), "M2.5 14 C3 10.8 5.2 9.5 8 9.5 C10.8 9.5 13 10.8 13.5 14"],
    "gear": [("circle", 8, 8, 2.2), "M8 1.5 V3.3 M8 12.7 V14.5 M1.5 8 H3.3 M12.7 8 H14.5 M3.4 3.4 L4.7 4.7 M11.3 11.3 L12.6 12.6 M3.4 12.6 L4.7 11.3 M11.3 4.7 L12.6 3.4", ("circle", 8, 8, 4.7)],
    "power": ["M8 1.8 V7.5", "M4.6 3.9 C2.6 5.3 2.2 8.2 3.5 10.3 C4.8 12.4 7.6 13.3 9.9 12.4 C12.2 11.5 13.6 9 13 6.6 C12.7 5.5 12.1 4.6 11.4 3.9"],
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


def _path(spec):
    path = QPainterPath()
    tokens = re.findall(r"[A-Za-z]|-?\d*\.?\d+", spec)
    index, command, start = 0, None, QPointF()

    def number():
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


def _arc_centre(p0, p1, r, large, sweep):
    mx, my = (p0.x() + p1.x()) / 2, (p0.y() + p1.y()) / 2
    dx, dy = p1.x() - p0.x(), p1.y() - p0.y()
    distance = math.hypot(dx, dy) or 1e-6
    h = math.sqrt(max(0.0, r * r - (distance / 2) ** 2))
    ux, uy = -dy / distance, dx / distance
    sign = 1 if large != sweep else -1
    return QPointF(mx + sign * h * ux, my + sign * h * uy)


def draw_icon(painter, name, rect, color, stroke=1.5):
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
            painter.drawPath(_path(part))
    painter.restore()


def icon(name, color=None, size=16):
    pixmap = QPixmap(size * 2, size * 2)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    draw_icon(painter, name, QRectF(0, 0, size, size), color or theme.current().text)
    painter.end()
    return QIcon(pixmap)


class Icon(QWidget):
    def __init__(self, name, size=16, color=None, parent=None):
        super().__init__(parent)
        self.name, self.color = name, color
        self.setFixedSize(size, size)

    def set(self, name=None, color=None):
        if (name or self.name, color) == (self.name, self.color):
            return
        self.name = name or self.name
        self.color = color
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        draw_icon(painter, self.name, QRectF(self.rect()), self.color or theme.current().muted)


class Label(QLabel):
    def __init__(self, text="", *, size=14, weight=QFont.Weight.Normal, role=None, wrap=False,
                 display=False, parent=None):
        super().__init__(text, parent)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setFont(theme.font(size, weight, display))
        if role:
            self.setProperty("role", role)
        self.setWordWrap(wrap)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)


def button(text, kind=None, icon_name=None):
    widget = QPushButton(text)
    widget.setFont(theme.font(14))
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    if kind:
        widget.setProperty("kind", kind)
    if icon_name:
        widget.setIcon(icon(icon_name, theme.current().on_accent if kind == "accent" else None))
    return widget


class Switch(QWidget):
    toggled = Signal(bool)

    def __init__(self, checked=False, label="", parent=None):
        super().__init__(parent)
        self._checked = checked
        self.setFixedSize(40, 20)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(label)

    def isChecked(self):
        return self._checked

    def setChecked(self, value):
        if self._checked != bool(value):
            self._checked = bool(value)
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.setChecked(not self._checked)
            self.toggled.emit(self._checked)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return):
            self.setChecked(not self._checked)
            self.toggled.emit(self._checked)
        else:
            super().keyPressEvent(event)

    def paintEvent(self, _event):
        p = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0.5, 0.5, 39, 19)
        if self._checked:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(p.accent))
        else:
            painter.setPen(QPen(QColor(p.muted), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(rect, 9.5, 9.5)
        knob = QPointF(30, 10) if self._checked else QPointF(10, 10)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p.on_accent if self._checked else p.muted))
        painter.drawEllipse(knob, 6 if self._checked else 5, 6 if self._checked else 5)
        if self.hasFocus():
            painter.setPen(QPen(QColor(p.text), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(QRectF(-0.5, -0.5, 41, 21).adjusted(1, 1, -1, -1), 10, 10)


class Segmented(QWidget):
    changed = Signal(str)

    def __init__(self, options, value, parent=None):
        super().__init__(parent)
        self.options, self.value = list(options), value
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFont(theme.font(13))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        metrics = self.fontMetrics()
        self.widths = [metrics.horizontalAdvance(label) + 24 for _, label in self.options]
        self.setFixedSize(sum(self.widths) + 4, 32)

    def set_value(self, value):
        self.value = value
        self.setAccessibleName(dict(self.options)[value])
        self.update()

    def keyPressEvent(self, event):
        if event.key() not in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            return super().keyPressEvent(event)
        keys = [key for key, _ in self.options]
        step = 1 if event.key() == Qt.Key.Key_Right else -1
        self.set_value(keys[(keys.index(self.value) + step) % len(keys)])
        self.changed.emit(self.value)

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        x = 2
        for (key, _), width in zip(self.options, self.widths):
            if x <= event.position().x() < x + width:
                if key != self.value:
                    self.set_value(key)
                    self.changed.emit(key)
                return
            x += width

    def paintEvent(self, _event):
        p = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(p.accent if self.hasFocus() else p.border), 1))
        painter.setBrush(QColor(p.bg))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 6, 6)
        x = 2
        for (key, label), width in zip(self.options, self.widths):
            rect = QRectF(x, 2, width, 28)
            if key == self.value:
                painter.setPen(QPen(QColor(p.border), 1))
                painter.setBrush(QColor(p.surface))
                painter.drawRoundedRect(rect, 5, 5)
            painter.setPen(QColor(p.text if key == self.value else p.muted))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)
            x += width


class Badge(QWidget):
    """A status pill: a dot and a short label in the status colour."""

    def __init__(self, text="", color="neutral", parent=None):
        super().__init__(parent)
        self.text, self.color = text, color
        self.setFont(theme.font(13))
        self._size()

    def _size(self):
        self.setFixedSize(self.fontMetrics().horizontalAdvance(self.text) + 30, 24)

    def set(self, text, color):
        if (text, color) != (self.text, self.color):
            self.text, self.color = text, color
            self._size()
            self.update()

    def paintEvent(self, _event):
        p = theme.current()
        tone = QColor(p.status(self.color))
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        fill = QColor(tone)
        fill.setAlphaF(0.14 if p.dark else 0.1)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fill)
        painter.drawRoundedRect(QRectF(self.rect()), 12, 12)
        painter.setBrush(tone)
        painter.drawEllipse(QPointF(12, 12), 3, 3)
        painter.setPen(tone if self.color != "neutral" else QColor(p.muted))
        painter.drawText(QRectF(20, 0, self.width() - 24, 24), Qt.AlignmentFlag.AlignVCenter, self.text)


class Meter(QWidget):
    def __init__(self, value=0.0, color="success", parent=None):
        super().__init__(parent)
        self.value, self.color = value, color
        self.setFixedHeight(8)
        self.setMinimumWidth(60)

    def set(self, value, color):
        value = None if value is None else max(0.0, min(1.0, value))
        if (value, color) != (self.value, self.color):
            self.value, self.color = value, color
            self.update()

    def paintEvent(self, _event):
        p = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        track = QRectF(0, 2.5, self.width(), 3)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p.border))
        painter.drawRoundedRect(track, 1.5, 1.5)
        if self.value:
            painter.setBrush(QColor(p.status(self.color)))
            painter.drawRoundedRect(QRectF(0, 2.5, self.width() * self.value, 3), 1.5, 1.5)


def paint_coverage(painter, centre, radius, filled, total=8, *, done_color=None, track=None):
    p = theme.current()
    pen = QPen(QColor(p.border), radius * 0.27)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    rect = QRectF(centre.x() - radius, centre.y() - radius, 2 * radius, 2 * radius)
    for index in range(total):
        start = 90 - index * 360 / total - 5
        pen.setColor(QColor(done_color or p.success) if filled[index] else QColor(track or p.border))
        painter.setPen(pen)
        painter.drawArc(rect, int(start * 16), int(-(360 / total - 10) * 16))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(done_color or p.success) if all(filled) else QColor(p.faint))
    painter.drawEllipse(centre, radius * 0.24, radius * 0.24)


class Kbd(QLabel):
    def __init__(self, text, parent=None):
        super().__init__(text, parent)
        self.setFont(theme.font(13))
        p = theme.current()
        self.setStyleSheet(f"QLabel {{ border: 1px solid {p.border}; border-bottom: 2px solid {p.border};"
                           f" border-radius: 5px; padding: 2px 8px; background: {p.surface}; }}")


def card():
    frame = QFrame()
    frame.setProperty("role", "card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    return frame


def setting_row(title, detail=None, control=None, first=False):
    row = QFrame()
    row.setProperty("role", "row")
    row.setProperty("first", "true" if first else "false")
    layout = QHBoxLayout(row)
    layout.setContentsMargins(16, 12, 16, 12)
    layout.setSpacing(16)
    text = QVBoxLayout()
    text.setSpacing(2)
    text.addWidget(Label(title, size=14, wrap=True))
    if detail:
        text.addWidget(Label(detail, size=13, role="muted", wrap=True))
    layout.addLayout(text, 1)
    if control is not None:
        if isinstance(control, (list, tuple)):
            for item in control:
                layout.addWidget(item, 0, Qt.AlignmentFlag.AlignVCenter)
        else:
            layout.addWidget(control, 0, Qt.AlignmentFlag.AlignVCenter)
    return row


def section(title, rows, note=None):
    box = QWidget()
    layout = QVBoxLayout(box)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)
    layout.addWidget(Label(title, size=14, weight=QFont.Weight.DemiBold))
    if note:
        layout.addWidget(Label(note, size=13, role="muted", wrap=True))
    frame = card()
    for index, row in enumerate(rows):
        if isinstance(row, QFrame) and row.property("role") == "row":
            row.setProperty("first", "true" if index == 0 else "false")
        frame.layout().addWidget(row)
    layout.addWidget(frame)
    return box


def clear_layout(layout):
    while layout.count():
        item = layout.takeAt(0)
        if item.widget() is not None:
            item.widget().deleteLater()
        elif item.layout() is not None:
            clear_layout(item.layout())


def expanding():
    widget = QWidget()
    widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
    return widget
