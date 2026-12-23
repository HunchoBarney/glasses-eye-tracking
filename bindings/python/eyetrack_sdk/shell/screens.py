"""The connected screens in physical pixels, and the way from there to Qt's logical ones and back."""
from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF
from PySide6.QtGui import QGuiApplication

from ..desktop import Display, win32_displays

if TYPE_CHECKING:
    from PySide6.QtGui import QScreen

logger = logging.getLogger(__name__)

Rect = tuple[int, int, int, int]
"""Left, top, width and height in physical pixels."""


def connected_displays() -> tuple[Display, ...] | None:
    """The screens in physical pixels. None when Windows could not list them."""
    if sys.platform == "win32" and QGuiApplication.platformName() == "windows":
        try:
            return win32_displays()
        except OSError:
            logger.warning("Could not list the screens", exc_info=True)
            return None
    primary = QGuiApplication.primaryScreen()
    return tuple(Display(screen.name() or f"screen{index}", *physical_rect(screen), screen is primary)
                 for index, screen in enumerate(QGuiApplication.screens()))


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


def to_physical(screen: QScreen, point: QPointF) -> tuple[float, float]:
    geometry, ratio = screen.geometry(), screen.devicePixelRatio()
    return (geometry.x() + (point.x() - geometry.x()) * ratio, geometry.y() + (point.y() - geometry.y()) * ratio)
