"""The icon near the clock and its right-click menu."""
from __future__ import annotations

import sys

from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

from . import theme
from .widgets import draw_icon


def tray_icon_image(color, dark_taskbar):
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    draw_icon(painter, "eye", QRectF(4, 6, 52, 52), "#ffffff" if dark_taskbar else "#1b1b1b", 1.7)
    p = theme.DARK if dark_taskbar else theme.LIGHT
    painter.setPen(QPen(QColor("#202020" if dark_taskbar else "#f3f3f3"), 5))
    painter.setBrush(QColor(theme.SIGNAL if color in ("danger", "warning") else p.status(color)))
    painter.drawEllipse(QPointF(49, 49), 10, 10)
    painter.end()
    return QIcon(pixmap)


def dark_taskbar():
    if sys.platform != "win32":
        return False
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as key:
            return winreg.QueryValueEx(key, "SystemUsesLightTheme")[0] == 0
    except OSError:
        return True


def fill_menu(menu, shell):
    """List what the wearer can do now, the fix for the current problem first."""
    def add(label, action):
        return menu.addAction(label, lambda: shell.do(action))

    menu.clear()
    status = shell.fresh_status()
    if status["action"]:
        add(status["action_label"], status["action"])
        menu.addSeparator()
    if shell.has_mapping() and not shell.paused:
        dot = add("Show gaze dot", "toggle_dot")
        dot.setCheckable(True)
        dot.setChecked(shell.settings["show_dot"])
        if shell.head_movement.current():
            add("Use eyes only", "stop_motion")
        elif not shell.fit_suspect():
            add("Adjust dot…", "fix_offset").setEnabled(shell.can_point())
            if shell.pointer_actions.can_undo():
                add("Undo adjustment", "undo_offset")
            add("Head movement preview…", "motion")
    if not shell.setup_needed and not shell.paused:
        if status["action"] == "reconnect":
            add("Check connection", "setup")
        elif not status["action"] and not shell.head_movement.current():
            add("Check eye views", "check_fit")
        add("Pause tracking", "pause")
        menu.addSeparator()
    add("Wearers", "wearers")
    add("Settings", "settings")
    add("Quit EyeTrack", "quit")


class Tray:
    def __init__(self, shell):
        self.shell = shell
        self.icon = QSystemTrayIcon(tray_icon_image("neutral", dark_taskbar()), shell)
        self.icon.setToolTip("EyeTrack")
        self.icon.activated.connect(self._activated)
        self.menu = QMenu()
        self.menu.aboutToShow.connect(lambda: fill_menu(self.menu, shell))
        self.icon.setContextMenu(self.menu)
        self.icon.show()

    def show_status(self, status):
        self.icon.setIcon(tray_icon_image(status["color"], dark_taskbar()))
        self.icon.setToolTip(f"EyeTrack · {status['title']}")

    def hide(self):
        self.icon.hide()

    def _activated(self, reason):
        if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick):
            self.shell.open_flyout()


def tray_place(tray):
    """Where the icon is, and the screen it is on. Without an icon, the main screen."""
    anchor = tray.icon.geometry() if tray else QRect()
    screen = QGuiApplication.screenAt(anchor.center()) if anchor.isValid() else None
    return anchor, screen or QGuiApplication.primaryScreen()
