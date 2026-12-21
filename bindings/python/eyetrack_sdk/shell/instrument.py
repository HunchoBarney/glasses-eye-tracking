"""Resolution-independent illustrations for the glasses and screen check."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

from . import theme
from .widgets import _path, draw_icon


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
        scale = min(self.width() / 400, self.height() / 174, 1.35)
        painter.scale(scale, scale)
        painter.setPen(Qt.PenStyle.NoPen)
        if self.subject == "glasses":
            self._glasses(painter)
        else:
            self._screen(painter)
        painter.end()

    def _glasses(self, painter):
        dark = theme.current().dark
        edge, face, lip, back = (("#eff0f1", "#cacdd0", "#777c81", "#64696e") if dark else
                                ("#101114", "#303236", "#64676b", "#9b9fa3"))
        signal = {"success": "#10bf88", "warning": "#ff682a", "danger": "#ff5547"}.get(self.signal, back)

        def shape(color, spec):
            painter.setBrush(QColor(color))
            painter.drawPath(_path(spec))

        def block(color, x, y, w, h, r):
            painter.setBrush(QColor(color))
            painter.drawRoundedRect(QRectF(x, y, w, h), r, r)

        def lens(x, y, r):
            for fraction, color in ((1, "#101114"), (.84, "#71777e"), (.76, "#222529"),
                                    (.58, "#090a0d"), (.38, "#32393e")):
                painter.setBrush(QColor(color))
                painter.drawEllipse(QPointF(x, y), r * fraction, r * fraction)
            painter.setBrush(QColor("#eef2f6"))
            painter.drawEllipse(QPointF(x - r * .24, y - r * .23), r * .125, r * .125)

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
            block(edge, -192, -21, 21, 13, 3)
            block("#ff6326", -188, -18, 13, 7, 2)
            for x in range(-185, -176, 3):
                block("#bf400a", x, -17, 1, 5, .5)
            shape(back, "M-32 15 L-26 6 C-25 4 -22 6 -22 9 L-16 28 C-13 40 -23 44 -27 35 Z")
            shape(lip, "M-31 12 L-26 7 L-20 29 C-20 34 -24 36 -26 32 Z")
            block(lip, -135, 57, 71, 4, 2)
            block(edge, -132, 58, 65, 2, 1)
            block(edge, -122, 41, 46, 32, 7)
            block(face, -120, 42, 42, 26, 6)
            block(lip, -116, 42, 34, 2, 1)
            for x in (-115, -83):
                block(edge, x - 2, 51, 4, 4, 2)
                block(lip, x - 1, 52.5, 2, 1, .5)
            lens(-99, 53, 12)
            block("#141518", -106, 66, 14, 6, 3)
            block(signal, -104, 67, 10, 4, 2)
            painter.restore()
        shape(edge, "M-32 -20 C-21 -14 21 -14 32 -20 L26 7 C8 -3 -8 -3 -26 7 Z")
        block(edge, -22, -42, 44, 39, 8)
        block(face, -20, -42, 40, 36, 7)
        block(lip, -13, -42, 26, 1.5, .75)
        lens(0, -25, 14)

    def _screen(self, painter):
        p = theme.current()
        painter.setBrush(QColor(p.muted))
        painter.drawRoundedRect(QRectF(-15, 55, 30, 22), 3, 3)
        painter.drawRoundedRect(QRectF(-48, 75, 96, 5), 2.5, 2.5)
        painter.setBrush(QColor(p.text))
        painter.drawRoundedRect(QRectF(-119, -80, 238, 143), 12, 12)
        painter.setBrush(QColor("#292c31"))
        painter.drawRoundedRect(QRectF(-113, -74, 226, 131), 7, 7)
        if self.subject == "done":
            painter.setBrush(QColor("#77e6bd"))
            painter.drawEllipse(QPointF(0, -8), 24, 24)
            draw_icon(painter, "check", QRectF(-15, -23, 30, 30), "#122822", 1.7)
            return
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(QPointF(0, -8), 3, 3)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#ffffff"), 2))
        painter.drawEllipse(QPointF(0, -8), 13, 13)
        painter.setPen(QPen(QColor("#ff824a"), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawArc(QRectF(-19, -27, 38, 38), 90 * 16, -235 * 16)
