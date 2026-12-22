"""Everyday tracking controls and short-lived notifications."""
from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QAbstractButton, QFrame, QGridLayout, QHBoxLayout, QScrollArea, QVBoxLayout, QWidget

from . import theme
from .instrument import Illustration
from .widgets import Icon, Label, Switch, Wordmark, button

if TYPE_CHECKING:
    from PySide6.QtCore import QEvent, QRect
    from PySide6.QtGui import QEnterEvent, QKeyEvent, QPaintEvent, QScreen
    from PySide6.QtWidgets import QLayout

    from ..status import Status


def _empty(layout: QLayout) -> None:
    """Take every widget out of a layout and off the screen."""
    while (item := layout.takeAt(0)) is not None:
        widget = item.widget()
        if widget is not None:
            widget.hide()
            widget.deleteLater()


class _Surface(QWidget):
    """Rounded surface with a soft shadow, painted (no native frame)."""
    MARGIN = 14

    def paintEvent(self, _event: QPaintEvent) -> None:
        p = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        for step in range(self.MARGIN, 0, -2):
            shade = QColor(0, 0, 0, int(26 * (1 - step / self.MARGIN) ** 2) + (2 if p.dark else 1))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(shade)
            painter.drawRoundedRect(rect.adjusted(-step / 2, -step / 2 + 2, step / 2, step / 2 + 2),
                                    18 + step / 2, 18 + step / 2)
        painter.setBrush(QColor(p.bg))
        painter.setPen(QPen(QColor(p.border), 1))
        painter.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 18, 18)
        painter.end()


class MenuRow(QAbstractButton):
    def __init__(self, icon_name: str, text: str, command: str, shortcut: str = "", *,
                 trailing: QWidget | None = None, accent: bool = False, tile: bool = False) -> None:
        super().__init__()
        self.command = command
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(86 if tile else 42)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(text)
        self.accent = accent
        self._hover = False
        self.tile = tile
        layout = QVBoxLayout(self) if tile else QHBoxLayout(self)
        layout.setContentsMargins(10, 18 if tile else 0, 10, 10 if tile else 0)
        layout.setSpacing(14 if tile else 8)
        self.symbol = Icon(icon_name, 19, "bg" if accent else "text")
        self.label = Label(text, size=14, role="inverse" if accent else None)
        if tile:
            layout.addWidget(self.symbol, 0, Qt.AlignmentFlag.AlignHCenter)
            layout.addWidget(self.label, 0, Qt.AlignmentFlag.AlignHCenter)
        else:
            layout.addWidget(self.symbol)
            layout.addWidget(self.label, 1)
        if shortcut:
            layout.addWidget(Label(shortcut, size=13, role="faint"))
        if trailing is not None:
            layout.addWidget(trailing)

    def enterEvent(self, _event: QEnterEvent) -> None:
        self._hover = True
        self.update()

    def leaveEvent(self, _event: QEvent) -> None:
        self._hover = False
        self.update()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.click()
        elif event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up):
            self.focusNextPrevChild(event.key() == Qt.Key.Key_Down)
        else:
            super().keyPressEvent(event)

    def paintEvent(self, _event: QPaintEvent) -> None:
        p = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(theme.SIGNAL), 2) if self.hasFocus() else Qt.PenStyle.NoPen)
        fill = p.border if self.isDown() else p.hover if self._hover else p.surface
        painter.setBrush(QColor(p.text if self.accent else fill))
        radius = 20 if self.command in ("settings", "quit") or self.accent else 7
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), radius, radius)
        if self.tile:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(p.border if self.isDown() else p.raised))
            radius = 17 if self.isDown() else 19
            painter.drawEllipse(self.symbol.geometry().center(), radius, radius)


@dataclass(frozen=True)
class FlyoutModel:
    """What the flyout shows. It never asks the app for anything else."""
    status: Status
    wearer_name: str | None
    has_mapping: bool
    motion: bool
    can_undo: bool
    can_point: bool
    failed: Collection[str]
    paused: bool
    show_dot: bool
    setup_needed: bool


FIX_ICONS = {"setup": "play", "resume": "play", "reconnect": "refresh", "match": "eye", "fit_screen": "target",
             "check_fit": "glasses"}


class Flyout(_Surface):
    """Status and direct actions, rebuilt only when available commands change."""
    action = Signal(str)
    WIDTH = 336

    def __init__(self) -> None:
        super().__init__(None, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint |
                         Qt.WindowType.NoDropShadowWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setWindowTitle("EyeTrack")
        self.setFixedWidth(self.WIDTH + 2 * self.MARGIN)
        frame = QVBoxLayout(self)
        frame.setContentsMargins(self.MARGIN + 8, self.MARGIN + 10, self.MARGIN + 8, self.MARGIN + 8)
        self.scroll_area = QScrollArea()
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.scroll_area.setWidgetResizable(True)
        frame.addWidget(self.scroll_area)
        self.content = QWidget()
        self.scroll_area.setWidget(self.content)
        outer = self.outer = QVBoxLayout(self.content)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        head = self.header = QVBoxLayout()
        head.setContentsMargins(10, 4, 10, 12)
        head.setSpacing(3)
        self.title = Label("", size=22, display=True, wrap=True)
        self.detail = Label("", size=13, role="muted", wrap=True)
        self.mark = Illustration()
        self.mark.setFixedHeight(68)
        head.addWidget(self.mark, 0, Qt.AlignmentFlag.AlignCenter)
        status = QVBoxLayout()
        status.setSpacing(3)
        for label in self.title, self.detail:
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            status.addWidget(label)
        head.addLayout(status)
        outer.addLayout(head)
        self.menu = QGridLayout()
        self.menu.setContentsMargins(0, 0, 0, 0)
        self.menu.setSpacing(1)
        for column in range(2):
            self.menu.setColumnStretch(column, 1)
        outer.addLayout(self.menu)
        self._signature: tuple[object, ...] | None = None
        self._line = 0
        self.dot_switch: Switch | None = None
        self.dot_row: MenuRow | None = None
        self.fix: MenuRow | None = None
        """Adjust dot. It needs fresh gaze."""
        self.area: QRect | None = None

    def _row(self, icon_name: str, text: str, command: str, shortcut: str = "", *, trailing: QWidget | None = None,
             accent: bool = False, column: int | None = None) -> MenuRow:
        """Add one command, across the menu or in one of its two columns."""
        row = MenuRow(icon_name, text, command, shortcut, trailing=trailing, accent=accent,
                      tile=column is not None and command in ("fix_offset", "motion"))
        row.clicked.connect(lambda: self.action.emit(command))
        self.menu.addWidget(row, self._line, column or 0, 1, 2 if column is None else 1)
        if column != 0:
            self._line += 1
        return row

    def update_view(self, model: FlyoutModel) -> None:
        status = model.status
        self.title.setText(status.title)
        self.detail.setText(status.detail)
        self.mark.set_signal(status.color)
        name = model.wearer_name or ""
        signature = (status.action, status.action_label, model.paused, model.has_mapping,
                     model.motion, model.setup_needed, tuple(model.failed), model.can_undo, name)
        if signature != self._signature:
            self._signature = signature
            command = getattr(self.focusWidget(), "command", None)
            self._rebuild(model)
            if command:
                self._focus(command)
        if self.dot_switch is not None and self.dot_row is not None:
            self.dot_switch.setChecked(model.show_dot)
            self.dot_row.setAccessibleDescription("On" if model.show_dot else "Off")
        if self.fix is not None:
            self.fix.setEnabled(model.can_point)
        if self.isVisible() and self.area:
            self._resize(self.area)

    def _focus(self, command: str | None = None) -> None:
        rows = [item.widget() for i in range(self.menu.count()) if (item := self.menu.itemAt(i)) is not None]
        enabled = [row for row in rows if isinstance(row, MenuRow) and row.isEnabled()]
        if enabled:
            next((row for row in enabled if row.command == command), enabled[0]).setFocus()

    def _resize(self, area: QRect) -> None:
        height = self.outer.totalHeightForWidth(self.WIDTH - 26)
        self.setFixedHeight(min(area.height() - 4, height + self.MARGIN * 2 + 22))
        self.move(self.x(), area.bottom() - self.height() - 1)

    def _rebuild(self, model: FlyoutModel) -> None:
        _empty(self.menu)
        self._line = 0
        self.dot_switch = self.dot_row = self.fix = None
        status = model.status
        if status.action:
            self._row(FIX_ICONS.get(status.action, "info"), status.action_label, status.action, accent=True)
        if model.has_mapping and not model.paused:
            self._add_dot_rows(model)
        if status.action == "reconnect":
            self._row("camera", "Check connection", "setup")
        elif not model.motion and not model.setup_needed and not status.action:
            self._row("glasses", "Check eye views", "check_fit")
        if not model.setup_needed and not model.paused:
            self._row("pause", "Pause tracking", "pause", "Close cameras" if "pause" in model.failed else "Ctrl+Alt+P")
        if status.action != "wearers":
            self._add_wearer_row(model.wearer_name)
        if model.failed:
            self._row("warn", "Shortcut unavailable", "shortcuts", "Review")
        self._row("gear", "Settings", "settings", column=0)
        self._row("power", "Quit EyeTrack", "quit", column=1)

    def _add_dot_rows(self, model: FlyoutModel) -> None:
        self.dot_switch = Switch(model.show_dot, "Show gaze dot")
        self.dot_switch.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.dot_switch.toggled.connect(lambda _: self.action.emit("toggle_dot"))
        self.dot_row = self._row("orbit", "Show gaze dot", "toggle_dot",
                                 "" if "toggle_dot" in model.failed else "Ctrl+Alt+G", trailing=self.dot_switch)
        if model.motion:
            self._row("glasses", "Use eyes only", "stop_motion", "End preview")
            return
        self.fix = self._row("target", "Adjust dot…", "fix_offset", column=0)
        self._row("display", "Head movement", "motion", column=1).setToolTip("Preview head movement")
        if model.can_undo:
            self._row("left", "Undo adjustment", "undo_offset")

    def _add_wearer_row(self, name: str | None) -> None:
        row = self._row("person", "Switch or add wearer", "wearers", trailing=Icon("chevron", 15))
        if name:
            row.label.setText(row.label.fontMetrics().elidedText(f"Wearer · {name}", Qt.TextElideMode.ElideRight, 201))
            row.setToolTip(f"Switch or add wearer · {name}")
            row.setAccessibleDescription(name)

    def open_at(self, anchor: QRect, screen: QScreen) -> None:
        """Above the tray icon (anchor: its QRect), inside the work area."""
        area = self.area = screen.availableGeometry()
        compact = area.height() < 490
        self.header.setDirection(QVBoxLayout.Direction.LeftToRight if compact else QVBoxLayout.Direction.TopToBottom)
        self.mark.setFixedWidth(112 if compact else self.WIDTH - 46)
        self._resize(area)
        x = min(area.right() - self.width() + self.MARGIN - 8,
                max(area.left(), anchor.center().x() - self.width() // 2)) if anchor.isValid() else \
            area.right() - self.width() + self.MARGIN - 8
        self.move(x, self.y())
        self.show()
        self.raise_()
        self.activateWindow()
        self._resize(area)
        self._focus()
        self.scroll_area.verticalScrollBar().setValue(0)


class Toast(_Surface):
    """A quiet notification above the tray: title, one line, optional
    actions. Never takes focus; disappears after a few seconds."""
    action = Signal(str)
    WIDTH = 360

    def __init__(self) -> None:
        super().__init__(None, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint |
                         Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.WindowDoesNotAcceptFocus |
                         Qt.WindowType.NoDropShadowWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setWindowTitle("EyeTrack notification")
        self.setFixedWidth(self.WIDTH + 2 * self.MARGIN)
        layout = self.outer = QHBoxLayout(self)
        layout.setContentsMargins(self.MARGIN + 19, self.MARGIN + 17, self.MARGIN + 19, self.MARGIN + 17)
        layout.setSpacing(12)
        self.icon = Icon("info", 24)
        layout.addWidget(self.icon, 0, Qt.AlignmentFlag.AlignTop)
        body = QVBoxLayout()
        body.setSpacing(6)
        body.addWidget(Wordmark())
        self.title = Label("", size=21, display=True, wrap=True)
        self.text = Label("", size=13, role="muted", wrap=True)
        body.addWidget(self.title)
        body.addWidget(self.text)
        self.buttons = QHBoxLayout()
        self.buttons.setSpacing(8)
        body.addLayout(self.buttons)
        layout.addLayout(body, 1)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.hide)

    def notify(self, title: str, text: str = "", *, kind: str = "info", actions: Sequence[tuple[str, str]] = (),
               seconds: float = 4.0, screen: QScreen | None = None) -> None:
        p = theme.current()
        self.icon.set({"success": "check", "warning": "warn", "danger": "warn"}.get(kind, "info"),
                      p.status(kind))
        self.title.setText(title)
        self.text.setText(text)
        self.text.setVisible(bool(text))
        _empty(self.buttons)
        for key, label in actions:
            widget = button(label, "ghost" if self.buttons.count() else "accent")
            widget.clicked.connect(lambda _=False, key=key: self._press(key))
            self.buttons.addWidget(widget)
            widget.show()  # A hidden button takes no room, and Qt would show this one only later.
        if actions:
            self.buttons.addStretch(1)
        # adjustSize() measures the text at the layout's own width, not at this fixed one.
        self.resize(self.width(), self.outer.totalHeightForWidth(self.width()))
        if screen is not None:
            area = screen.availableGeometry()
            self.move(area.right() - self.width() + self.MARGIN - 8, area.bottom() - self.height() + self.MARGIN - 8)
        self.show()
        self.raise_()
        self.timer.start(int(seconds * 1000))

    def _press(self, key: str) -> None:
        self.hide()
        self.action.emit(key)
