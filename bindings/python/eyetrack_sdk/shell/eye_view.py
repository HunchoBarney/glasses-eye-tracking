"""A live eye-camera view: mirrored like a selfie, with the target box, the
pupil outline and the coverage ring. Pixels live only in this widget."""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..onboarding import BOX
from . import theme
from .widgets import draw_icon, paint_coverage


class EyeViewWidget(QWidget):
    clicked = Signal(object, float, float)

    def __init__(self, label, parent=None):
        super().__init__(parent)
        self.label = label
        self.view = None
        self.image = None
        self.box = None
        self.sectors = None
        self.lid = False
        self.tag_check = False
        self.message = "Waiting for the camera"
        self.setMinimumSize(235, 140)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setAccessibleName(f"{label} camera view")

    def set_view(self, view, *, box=None, sectors=None, lid=False, label=None, tag_check=False):
        if (view is self.view and self.box == box and self.sectors == sectors and self.lid == lid and
                self.label == (label or self.label) and self.tag_check == tag_check):
            return
        if view is not None and view is not self.view:
            image = QImage(view.rgb, view.width, view.height, view.width * 3, QImage.Format.Format_RGB888)
            self.image = image.flipped(Qt.Orientation.Horizontal)
        if view is None:
            self.image = None
        self.view, self.box, self.sectors, self.lid = view, box, sectors, lid
        self.label = label or self.label
        self.setAccessibleName(f"{self.label} camera view")
        self.tag_check = tag_check
        self.update()

    def _frame(self):
        """Show the whole image, including pupils near the edge."""
        if self.image is None:
            return QRectF(self.rect()), 1.0
        scale = min(self.width() / self.image.width(), self.height() / self.image.height())
        width, height = self.image.width() * scale, self.image.height() * scale
        return QRectF((self.width() - width) / 2, (self.height() - height) / 2, width, height), scale

    def mouseReleaseEvent(self, event):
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

    def paintEvent(self, _event):
        p = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(self.rect()), 8, 8)
        painter.setClipPath(clip)
        painter.fillRect(self.rect(), QColor("#3c3c3c"))
        rect, scale = self._frame()
        if self.image is not None:
            painter.drawImage(rect, self.image)
            view = self.view

            def to_widget(x, y):
                vx, vy = x / view.factor, y / view.factor
                return QPointF(rect.x() + (view.width - 0.5 - vx) * scale, rect.y() + (vy + 0.5) * scale)

            if self.box:
                corner_a = to_widget(BOX[0] * (view.view_width - 1), BOX[1] * (view.view_height - 1))
                corner_b = to_widget(BOX[2] * (view.view_width - 1), BOX[3] * (view.view_height - 1))
                color = {"success": QColor(p.success if p.dark else "#2fbf4a"),
                         "warning": QColor("#f2b233")}.get(self.box, QColor(255, 255, 255, 150))
                pen = QPen(color, 2)
                pen.setDashPattern([3, 2.5])
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRoundedRect(QRectF(corner_a, corner_b).normalized(), 6, 6)
            pupil = view.pupil
            if pupil is not None:
                centre = to_widget(pupil["x"], pupil["y"])
                rx = (pupil["radius_x"] + 2) / view.factor * scale
                ry = (pupil["radius_y"] + 2) / view.factor * scale
                green = QColor("#2fbf4a")
                painter.save()
                painter.translate(centre)
                painter.rotate(-math.degrees(pupil["angle"]))
                if self.lid:
                    pen = QPen(QColor("#f2b233"), 2)
                    pen.setDashPattern([2, 1.5])
                    painter.setPen(pen)
                    painter.drawArc(QRectF(-rx, -ry, 2 * rx, 2 * ry), 0, 180 * 16)
                else:
                    painter.setPen(QPen(green, 2))
                    painter.drawEllipse(QRectF(-rx, -ry, 2 * rx, 2 * ry))
                painter.restore()
                painter.setPen(QPen(green, 1.5))
                painter.drawLine(centre + QPointF(-5, 0), centre + QPointF(5, 0))
                painter.drawLine(centre + QPointF(0, -5), centre + QPointF(0, 5))
        else:
            painter.setPen(QColor(255, 255, 255, 170))
            painter.setFont(theme.font(13))
            painter.drawText(QRectF(self.rect()), Qt.AlignmentFlag.AlignCenter, self.message)
        painter.setFont(theme.font(13, QFont.Weight.DemiBold))
        metrics = painter.fontMetrics()
        width = metrics.horizontalAdvance(self.label) + (34 if self.tag_check else 20)
        tag = QRectF(12, 12, width, 26)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p.surface))
        painter.drawRoundedRect(tag, 6, 6)
        x = tag.x() + 10
        if self.tag_check:
            draw_icon(painter, "check", QRectF(x, tag.y() + 6, 14, 14), p.success)
            x += 16
        painter.setPen(QColor(p.text))
        painter.drawText(QRectF(x, tag.y(), width, 26), Qt.AlignmentFlag.AlignVCenter, self.label)
        if self.sectors is not None:
            centre = QPointF(self.width() - 32, 32)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(p.surface))
            painter.drawEllipse(centre, 20, 20)
            paint_coverage(painter, centre, 13, self.sectors)
        painter.end()
