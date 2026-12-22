"""Mirrored viewfinder with an adjustable pupil outline."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..onboarding import BOX
from . import theme
from .widgets import draw_icon

if TYPE_CHECKING:
    from PySide6.QtGui import QFocusEvent, QKeyEvent, QMouseEvent, QPaintEvent

    from ..eye_views import EyeView


class EyeViewWidget(QWidget):
    clicked = Signal(object, float, float)

    def __init__(self, label: str) -> None:
        super().__init__()
        self.label = label
        self.view: EyeView | None = None
        self.image: QImage | None = None
        self.box: str | None = None
        self.aim: tuple[float, float] | None = None
        """Where the arrow keys point, in the eye image."""
        self.lid = False
        self.tag_check = False
        self.setMinimumSize(198, 116)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setAccessibleName(f"{label} camera view")

    def set_view(self, view: EyeView | None, *, box: str | None = None, lid: bool = False, label: str | None = None,
                 tag_check: bool = False) -> None:
        if (view is self.view and self.box == box and self.lid == lid and
                self.label == (label or self.label) and self.tag_check == tag_check):
            return
        if view is None or self.view is None or view.generation != self.view.generation:
            self.aim = None
        if view is not None and view is not self.view:
            image = QImage(view.rgb, view.width, view.height, view.width * 3, QImage.Format.Format_RGB888)
            self.image = image.flipped(Qt.Orientation.Horizontal)
        if view is None:
            self.image = None
        self.view, self.box, self.lid = view, box, lid
        self.label = label or self.label
        self.setAccessibleName(f"{self.label} camera view")
        self.tag_check = tag_check
        self.update()

    def _frame(self) -> tuple[QRectF, float]:
        """Show the whole image, including pupils near the edge."""
        if self.image is None:
            return QRectF(self.rect()), 1.0
        scale = min(self.width() / self.image.width(), self.height() / self.image.height())
        width, height = self.image.width() * scale, self.image.height() * scale
        return QRectF((self.width() - width) / 2, (self.height() - height) / 2, width, height), scale

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self.view is None or event.button() != Qt.MouseButton.LeftButton:
            return
        rect, scale = self._frame()
        vx = (event.position().x() - rect.x()) / scale
        vy = (event.position().y() - rect.y()) / scale
        if not (0 <= vx < self.view.width and 0 <= vy < self.view.height):
            return
        x = max(0.0, self.view.width - 0.5 - vx) * self.view.factor
        y = max(0.0, vy - 0.5) * self.view.factor
        self.clicked.emit(self.view, min(x, self.view.view_width - 1), min(y, self.view.view_height - 1))

    def keyPressEvent(self, event: QKeyEvent) -> None:
        moves: dict[int, tuple[int, int]] = {
                 Qt.Key.Key_Right: (-1, 0), Qt.Key.Key_Left: (1, 0),
                 Qt.Key.Key_Down: (0, 1), Qt.Key.Key_Up: (0, -1)}
        view = self.view
        if view and event.key() in moves:
            pupil = view.pupil
            x, y = self.aim or ((pupil["x"], pupil["y"]) if pupil else (view.view_width / 2, view.view_height / 2))
            dx, dy = moves[event.key()]
            scale = 1 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else view.factor * 4
            self.aim = (max(0, min(view.view_width - 1, x + dx * scale)),
                        max(0, min(view.view_height - 1, y + dy * scale)))
            self.update()
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            if view and self.aim and not event.isAutoRepeat():
                self.clicked.emit(view, *self.aim)
                self.aim = None
        else:
            super().keyPressEvent(event)

    def focusOutEvent(self, event: QFocusEvent) -> None:
        self.aim = None
        self.update()
        super().focusOutEvent(event)

    def _place(self, view: EyeView, x: float, y: float) -> QPointF:
        """A point of the eye image on this mirrored widget."""
        rect, scale = self._frame()
        x, y = view.width - 0.5 - x / view.factor, y / view.factor + 0.5
        return QPointF(rect.x() + x * scale, rect.y() + y * scale)

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        rect, _ = self._frame()
        clip = QPainterPath()
        clip.addRoundedRect(rect, 8, 8)
        painter.setClipPath(clip)
        painter.fillRect(self.rect(), QColor("#292929"))
        view = self.view
        if self.image is None or view is None:
            painter.setPen(QColor(255, 255, 255, 170))
            painter.setFont(theme.font(13))
            painter.drawText(QRectF(self.rect()), Qt.AlignmentFlag.AlignCenter, "Waiting for the camera")
        else:
            painter.drawImage(rect, self.image)
            if self.box:
                self._paint_box(painter, view)
                if view.pupil is not None:
                    self._paint_pupil(painter, view, view.pupil)
        painter.setClipping(False)
        if self.tag_check:
            self._paint_tag(painter, rect)
        choice = self.focusProxy()
        hover = choice and choice.isEnabled() and (self.underMouse() or choice.underMouse())
        if self.hasFocus() or hover:
            painter.setPen(QPen(QColor(theme.SIGNAL), 2.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect.adjusted(1.5, 1.5, -1.5, -1.5), 7, 7)
            if self.aim and view:
                self._paint_aim(painter, self._place(view, *self.aim))
        painter.end()

    def _paint_box(self, painter: QPainter, view: EyeView) -> None:
        """The corners of the area the pupil should rest in."""
        right, bottom = view.view_width - 1, view.view_height - 1
        target = QRectF(self._place(view, BOX[0] * right, BOX[1] * bottom),
                        self._place(view, BOX[2] * right, BOX[3] * bottom)).normalized()
        corners = QPainterPath()
        for x, dx in ((target.left(), 1), (target.right(), -1)):
            for y, dy in ((target.top(), 1), (target.bottom(), -1)):
                corners.moveTo(x + dx * 12, y)
                corners.lineTo(x + dx * 4, y)
                corners.quadTo(x, y, x, y + dy * 4)
                corners.lineTo(x, y + dy * 12)
        color = QColor("#ffffff" if self.box == "success" else theme.SIGNAL)
        for ink, weight in ((QColor(0, 0, 0, 135), 4), (color, 2)):
            painter.setPen(QPen(ink, weight, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawPath(corners)

    def _paint_pupil(self, painter: QPainter, view: EyeView, pupil: dict[str, float]) -> None:
        _, scale = self._frame()
        centre = self._place(view, pupil["x"], pupil["y"])
        rx = (pupil["radius_x"] + 2) / view.factor * scale
        ry = (pupil["radius_y"] + 2) / view.factor * scale
        outline = QRectF(-rx, -ry, 2 * rx, 2 * ry)
        painter.save()
        painter.translate(centre)
        painter.rotate(-math.degrees(pupil["angle"]))
        if self.lid:
            pen = QPen(QColor(theme.SIGNAL), 2)
            pen.setDashPattern([2, 1.5])
            painter.setPen(pen)
            painter.drawArc(outline, 0, 180 * 16)
        else:
            for ink, weight in ((QColor(0, 0, 0, 130), 3), (QColor("#ffffff"), 1.5)):
                painter.setPen(QPen(ink, weight))
                painter.drawEllipse(outline)
        painter.restore()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(centre, 2, 2)

    def _paint_tag(self, painter: QPainter, rect: QRectF) -> None:
        """The side of this eye, once it is certain."""
        painter.setFont(theme.font(14, QFont.Weight.DemiBold))
        tag = QRectF(rect.center().x() - 50, rect.bottom() - 38, 100, 28)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#111111"))
        painter.drawRoundedRect(tag, 14, 14)
        draw_icon(painter, "check", tag.adjusted(10, 6, -74, -6), "#ffffff")
        painter.setPen(QColor("#ffffff"))
        painter.drawText(tag.adjusted(31, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter, self.label)

    @staticmethod
    def _paint_aim(painter: QPainter, centre: QPointF) -> None:
        for color, width in (("#161616", 4), ("#ffffff", 2)):
            painter.setPen(QPen(QColor(color), width))
            painter.drawEllipse(centre, 10, 10)
            painter.drawLine(centre + QPointF(-4, 0), centre + QPointF(4, 0))
            painter.drawLine(centre + QPointF(0, -4), centre + QPointF(0, 4))
