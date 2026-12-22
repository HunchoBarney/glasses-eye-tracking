"""Resolution-independent illustrations for the glasses and screen check."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QWidget

from . import theme
from .widgets import vector_path


class Illustration(QWidget):
    def __init__(self, subject="glasses"):
        super().__init__()
        self.subject = subject
        self.signal = None
        self.setMinimumHeight(68)

    def set_signal(self, signal):
        if self.signal != signal:
            self.signal = signal
            self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.translate(self.width() / 2, self.height() / 2)
        scale = min(self.width() / 400, self.height() / 174, 1.08)
        painter.scale(scale, scale)
        painter.setPen(Qt.PenStyle.NoPen)
        if self.subject == "glasses":
            self._glasses(painter)
        else:
            self._screen(painter)
        painter.end()

    def _glasses(self, painter):
        dark = theme.current().dark
        def finish(x1, y1, x2, y2, *tones):
            value = QLinearGradient(x1, y1, x2, y2)
            for i, tone in enumerate(tones):
                value.setColorAt(i / (len(tones) - 1), QColor(tone))
            return value

        silver = ("#939393", "#fafafa", "#c5c5c5", "#ededeb", "#969696")
        graphite = ("#111111", "#454545", "#242424", "#383838", "#0a0a0a")
        edge = finish(-190, -10, -22, 25, *(silver if dark else graphite))
        face = finish(0, -33, 0, -5, *(("#fff", "#c6c6c6", "#888", "#eee") if dark else
                                      ("#686868", "#3a3a3a", "#111", "#000")))
        back = finish(-145, -78, -120, -18, "#494949", "#242424", "#555", "#171717")
        lip = "#888888"
        signal = {"success": "#ffffff", "warning": theme.SIGNAL, "danger": theme.SIGNAL}.get(self.signal, "#555")

        def shape(color, spec):
            painter.setBrush(QColor(color) if isinstance(color, str) else color)
            painter.drawPath(vector_path(spec))

        def block(color, x, y, w, h, r):
            painter.setBrush(QColor(color) if isinstance(color, str) else color)
            painter.drawRoundedRect(QRectF(x, y, w, h), r, r)

        def lens(x, y, r):
            glass = QRadialGradient(x, y, r)
            for stop, shade in ((0, "#000"), (.32, "#111"), (.45, "#414141"), (.55, "#000"),
                                (.72, "#171717"), (.77, "#aaa"), (.84, "#444"), (.94, "#111"), (1, "#000")):
                glass.setColorAt(stop, QColor(shade))
            painter.setBrush(glass)
            painter.drawEllipse(QPointF(x, y), r, r)
            painter.setBrush(QColor("#ffffff"))
            painter.drawEllipse(QPointF(x - r * .24, y - r * .23), r * .125, r * .125)
            painter.drawEllipse(QPointF(x + r * .31, y + r * .2), r * .06, r * .06)

        for sign in (1, -1):
            painter.save()
            painter.scale(sign, 1)
            shape(back, "M-188 -25 L-129 -76 C-120 -84 -105 -83 -96 -76 L-63 -53 "
                        "C-59 -49 -63 -42 -69 -45 L-103 -63 C-109 -66 -114 -66 -119 -61 L-165 -10 Z")
            shape(lip, "M-188 -25 L-137 -69 L-127 -54 L-165 -10 Z")
            shape(face, "M-177 -35 L-137 -69 L-133 -63 L-168 -30 Z")
            shape(edge, "M-183 -27 C-154 -33 -74 -35 -41 -26 C-20 -21 -21 -4 -27 13 "
                        "C-36 42 -48 61 -77 65 L-122 65 C-152 64 -166 50 -173 20 "
                        "L-181 -1 L-194 -5 L-194 -23 Z "
                        "M-160 -10 C-130 -18 -85 -18 -50 -12 C-37 -10 -37 -3 -41 10 "
                        "C-49 36 -58 50 -79 53 L-122 53 C-146 52 -154 40 -159 20 C-164 0 -165 -7 -160 -10 Z")
            shape(face, "M-193 -23 C-165 -32 -80 -35 -41 -26 C-27 -23 -22 -15 -24 -6 "
                        "L-39 -3 C-39 -10 -48 -14 -55 -15 C-104 -22 -157 -18 -173 -11 L-193 -10 Z")
            shape(lip, "M-184 -25 C-141 -33 -68 -32 -42 -25 C-77 -30 -151 -29 -184 -22 Z")
            block("#222", -192, -21, 22, 12, 3)
            block(theme.SIGNAL if sign < 0 else "#ebebeb", -188, -18, 6, 6, 3)
            for x in range(-179, -171, 2):
                block("#999", x, -18, 1, 6, .5)
            shape(back, "M-32 15 L-26 6 C-25 4 -22 6 -22 9 L-16 28 C-13 40 -23 44 -27 35 Z")
            shape(lip, "M-31 12 L-26 7 L-20 29 C-20 34 -24 36 -26 32 Z")
            block(lip, -135, 57, 71, 4, 2)
            block(edge, -132, 58, 65, 2, 1)
            block("#7c7c7c", -122, 41, 46, 32, 7)
            block(finish(-121, 42, -76, 73, *graphite), -121, 42, 44, 30, 6)
            block("#777", -116, 42, 34, 1, .5)
            for x in (-115, -83):
                block("#aaa", x - 2, 51, 4, 4, 2)
                block("#111", x - 1, 52.5, 2, 1, .5)
            lens(-99, 53, 12)
            block("#141518", -106, 66, 14, 6, 3)
            block(signal, -104, 67, 10, 4, 2)
            painter.restore()
        shape(edge, "M-32 -20 C-21 -14 21 -14 32 -20 L26 7 C8 -3 -8 -3 -26 7 Z")
        block("#888", -22, -42, 44, 39, 8)
        block(finish(-20, -42, 20, -4, *graphite), -21, -41, 42, 37, 7)
        block(lip, -13, -42, 26, 1.5, .75)
        lens(0, -25, 14)

    def _screen(self, painter):
        p = theme.current()
        painter.setBrush(QColor(p.muted))
        painter.drawRoundedRect(QRectF(-15, 55, 30, 22), 3, 3)
        painter.drawRoundedRect(QRectF(-48, 75, 96, 5), 2.5, 2.5)
        painter.setBrush(QColor(p.text))
        painter.drawRoundedRect(QRectF(-119, -80, 238, 143), 12, 12)
        painter.setBrush(QColor("#1c1c1c"))
        painter.drawRoundedRect(QRectF(-113, -74, 226, 131), 7, 7)
        done = self.subject == "done"
        for x in range(-12, 13):
            for y in range(-6, 7):
                if not done and x*x + y*y < 10:
                    continue
                tick = done and ((-5 <= x <= -2 and y == x+5) or (-2 < x <= 5 and y == 1-x))
                painter.setBrush(QColor("#fff" if tick else "#434343"))
                radius = 3.7 if tick else 1.55
                painter.drawEllipse(QPointF(x*8, -8+y*8), radius, radius)
        if done:
            return
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(QPointF(0, -8), 3, 3)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#ffffff"), 2))
        painter.drawEllipse(QPointF(0, -8), 13, 13)
        painter.setPen(QPen(QColor(theme.SIGNAL), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawArc(QRectF(-19, -27, 38, 38), 90 * 16, -235 * 16)
