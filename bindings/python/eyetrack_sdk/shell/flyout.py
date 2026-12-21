"""Everyday tracking controls and short-lived notifications."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QAbstractButton, QFrame, QGridLayout, QHBoxLayout, QScrollArea, QVBoxLayout, QWidget

from . import theme
from .widgets import Badge, Icon, Label, Meter, Switch, draw_icon


class _Surface(QWidget):
    """Rounded surface with a soft shadow, painted (no native frame)."""
    MARGIN = 14

    def paintEvent(self, _event):
        p = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        for step in range(self.MARGIN, 0, -2):
            shade = QColor(0, 0, 0, int(26 * (1 - step / self.MARGIN) ** 2) + (2 if p.dark else 1))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(shade)
            painter.drawRoundedRect(rect.adjusted(-step / 2, -step / 2 + 2, step / 2, step / 2 + 2), 10 + step / 2,
                                    10 + step / 2)
        painter.setBrush(QColor(p.surface))
        painter.setPen(QPen(QColor(p.border), 1))
        painter.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 8, 8)
        painter.end()


class MenuRow(QAbstractButton):
    def __init__(self, icon_name, text, shortcut="", *, trailing=None, accent=False):
        super().__init__()
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(42)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(text)
        self.accent = accent
        self._hover = False
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 0, 12, 0)
        layout.setSpacing(12)
        self.icon = Icon(icon_name, 17, "accent" if accent else "text")
        self.label = Label(text, size=14, weight=QFont.Weight.DemiBold if accent else QFont.Weight.Normal,
                           role="accent" if accent else None)
        layout.addWidget(self.icon)
        layout.addWidget(self.label, 1)
        if shortcut:
            layout.addWidget(Label(shortcut, size=13, role="faint"))
        if trailing is not None:
            layout.addWidget(trailing)

    def enterEvent(self, _event):
        self._hover = True
        self.update()

    def leaveEvent(self, _event):
        self._hover = False
        self.update()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.click()
        elif event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up):
            self.focusNextPrevChild(event.key() == Qt.Key.Key_Down)
        else:
            super().keyPressEvent(event)

    def paintEvent(self, _event):
        if self._hover or self.hasFocus():
            p = theme.current()
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QColor(p.accent) if self.hasFocus() else Qt.PenStyle.NoPen)
            painter.setBrush(QColor(p.hover))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(2, 1, -2, -1), 6, 6)


class Mark(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(40, 40)
        self.color = "neutral"

    def paintEvent(self, _event):
        p = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p.hover))
        painter.drawRoundedRect(QRectF(0, 0, 40, 40), 8, 8)
        draw_icon(painter, "eye", QRectF(10, 10, 20, 20), p.text, 1.6)
        painter.setBrush(QColor(p.status(self.color)))
        painter.setPen(QPen(QColor(p.hover), 2))
        painter.drawEllipse(QPointF(30, 30), 4.5, 4.5)


def _divider():
    line = QFrame()
    line.setProperty("role", "divider")
    return line


class Flyout(_Surface):
    """Status, a meter per eye, and the commands. Rebuilt only when the
    command list changes; values update in place."""
    action = Signal(str)
    WIDTH = 384

    def __init__(self):
        super().__init__(None, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint |
                         Qt.WindowType.NoDropShadowWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setWindowTitle("EyeTrack")
        self.setFixedWidth(self.WIDTH + 2 * self.MARGIN)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(self.MARGIN + 8, self.MARGIN + 10, self.MARGIN + 8, self.MARGIN + 8)
        self.scroll = QScrollArea()
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.scroll.setWidgetResizable(True)
        outer.addWidget(self.scroll)
        self.content = QWidget()
        self.scroll.setWidget(self.content)
        outer = QVBoxLayout(self.content)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        head = QHBoxLayout()
        head.setContentsMargins(8, 4, 8, 12)
        head.setSpacing(14)
        self.mark = Mark()
        head.addWidget(self.mark, 0, Qt.AlignmentFlag.AlignTop)
        text = QVBoxLayout()
        text.setSpacing(4)
        title = QHBoxLayout()
        title.setSpacing(10)
        self.title = Label("", size=18, weight=QFont.Weight.DemiBold, wrap=True)
        self.badge = Badge("", "neutral")
        title.addWidget(self.title, 1)
        title.addWidget(self.badge)
        text.addLayout(title)
        self.name = Label("", size=14, weight=QFont.Weight.DemiBold)
        text.addWidget(self.name)
        self.detail = Label("", size=13, role="muted", wrap=True)
        text.addWidget(self.detail)
        head.addLayout(text, 1)
        outer.addLayout(head)
        meters = QGridLayout()
        meters.setContentsMargins(8, 0, 8, 12)
        meters.setHorizontalSpacing(16)
        meters.setVerticalSpacing(8)
        self.meters = []
        for row in range(2):
            name, bar, value = Label("", size=13, role="muted"), Meter(), Label("", size=13, role="muted")
            value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            value.setMinimumWidth(70)
            meters.addWidget(name, row, 0)
            meters.addWidget(bar, row, 1)
            meters.addWidget(value, row, 2)
            meters.setColumnStretch(1, 1)
            self.meters.append((name, bar, value))
        outer.addLayout(meters)
        outer.addWidget(_divider())
        self.menu = QVBoxLayout()
        self.menu.setContentsMargins(0, 6, 0, 0)
        self.menu.setSpacing(0)
        outer.addLayout(self.menu)
        self._signature = None
        self.dot_switch = None
        self.area = None

    def _row(self, icon_name, text, shortcut="", action=None, trailing=None, accent=False):
        row = MenuRow(icon_name, text, shortcut, trailing=trailing, accent=accent)
        row.command = action
        if action:
            row.clicked.connect(lambda: self.action.emit(action))
        self.menu.addWidget(row)
        return row

    def update_view(self, model):
        status = model["status"]
        self.title.setText(status["title"])
        self.badge.set(model["mode"], "neutral")
        self.badge.setVisible(not model["setup_needed"])
        name = model["wearer_name"] or ""
        self.name.setText(self.name.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, 268))
        self.name.setToolTip(name)
        self.name.setVisible(bool(name))
        self.detail.setText(status["detail"])
        self.mark.color = status["color"]
        self.mark.update()
        for (name, bar, value), (label, fraction, color, text) in zip(self.meters, model["meters"]):
            for widget in (name, bar, value):
                widget.setVisible(fraction is not None)
            name.setText(f"{label} seen")
            bar.setToolTip("Frames with a pupil in the last two seconds, not gaze accuracy.")
            bar.set(fraction, color)
            value.setText(text)
        signature = (status["action"], status["action_label"], model["paused"], model["has_mapping"],
                     model["motion"], model["setup_needed"], tuple(model["failed"]), model["can_undo"])
        if signature != self._signature:
            self._signature = signature
            command = getattr(self.focusWidget(), "command", None)
            self._rebuild(model)
            if command:
                self._focus(command)
        if self.dot_switch is not None:
            self.dot_switch.setChecked(model["show_dot"])
            self.dot_row.setAccessibleDescription("On" if model["show_dot"] else "Off")
        if self.fix is not None:
            self.fix.setEnabled(model["can_point"])
        if self.isVisible() and self.area:
            self._resize()

    def _focus(self, command=None):
        rows = [self.menu.itemAt(i).widget() for i in range(self.menu.count())]
        enabled = [row for row in rows if isinstance(row, MenuRow) and row.isEnabled()]
        if enabled:
            next((row for row in enabled if row.command == command), enabled[0]).setFocus()

    def _resize(self):
        height = self.content.layout().totalHeightForWidth(self.WIDTH - 26)
        self.setFixedHeight(min(self.area.height() - 4, height + self.MARGIN * 2 + 22))
        self.move(self.x(), self.area.bottom() - self.height() - 1)

    def _rebuild(self, model):
        while self.menu.count():
            item = self.menu.takeAt(0)
            if item.widget():
                item.widget().hide()
                item.widget().deleteLater()
        status = model["status"]
        if status["action"]:
            icons = {"setup": "play", "resume": "play", "reconnect": "refresh", "match": "eye",
                     "fit_screen": "target", "check_fit": "glasses"}
            self._row(icons.get(status["action"], "info"), status["action_label"], action=status["action"],
                      accent=True)
            self.menu.addSpacing(4)
        self.dot_switch = self.fix = None
        failed = model["failed"]
        if model["has_mapping"] and not model["paused"]:
            self.dot_switch = Switch(model["show_dot"], "Show gaze dot")
            self.dot_switch.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.dot_switch.toggled.connect(lambda _: self.action.emit("toggle_dot"))
            self.dot_row = self._row("eye", "Show gaze dot", "" if "toggle_dot" in failed else "Ctrl+Alt+G",
                                     "toggle_dot", trailing=self.dot_switch)
            if model["motion"]:
                self._row("glasses", "Use eyes only", "End preview", "stop_motion")
            else:
                self.fix = self._row("target", "Adjust dot…", "Look at a target", "fix_offset")
                if model["can_undo"]:
                    self._row("left", "Undo adjustment", action="undo_offset")
                self._row("display", "Head movement", "Preview", "motion", trailing=Icon("chevron", 16))
        if status["action"] == "reconnect":
            self._row("camera", "Check connection", action="setup")
        elif not model["motion"] and not model["setup_needed"] and not status["action"]:
            self._row("glasses", "Check eye views", action="check_fit")
        if not model["setup_needed"] and status["action"] != "resume":
            self._row("play" if model["paused"] else "pause",
                      "Resume tracking" if model["paused"] else "Pause tracking",
                      "Close cameras" if "pause" in failed else "Ctrl+Alt+P", "pause")
        self.menu.addSpacing(4)
        self.menu.addWidget(_divider())
        self.menu.addSpacing(4)
        if status["action"] != "wearers":
            self._row("person", "Switch or add wearer", action="wearers", trailing=Icon("chevron", 16))
        if failed:
            self._row("warn", "Shortcut unavailable", "Review", "shortcuts")
        self._row("gear", "Settings", action="settings")
        self._row("power", "Quit EyeTrack", action="quit")

    def open_at(self, anchor, screen):
        """Above the tray icon (anchor: its QRect), inside the work area."""
        area = self.area = screen.availableGeometry()
        self._resize()
        x = min(area.right() - self.width() + self.MARGIN - 8,
                max(area.left(), anchor.center().x() - self.width() // 2)) if anchor.isValid() else \
            area.right() - self.width() + self.MARGIN - 8
        self.move(x, self.y())
        self.show()
        self.raise_()
        self.activateWindow()
        self._resize()
        self._focus()
        self.scroll.verticalScrollBar().setValue(0)


class Toast(_Surface):
    """A quiet notification above the tray: title, one line, optional
    actions. Never takes focus; disappears after a few seconds."""
    action = Signal(str)
    WIDTH = 360

    def __init__(self):
        super().__init__(None, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint |
                         Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.WindowDoesNotAcceptFocus |
                         Qt.WindowType.NoDropShadowWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setWindowTitle("EyeTrack notification")
        self.setFixedWidth(self.WIDTH + 2 * self.MARGIN)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(self.MARGIN + 16, self.MARGIN + 14, self.MARGIN + 14, self.MARGIN + 14)
        layout.setSpacing(12)
        self.icon = Icon("info", 18)
        layout.addWidget(self.icon, 0, Qt.AlignmentFlag.AlignTop)
        body = QVBoxLayout()
        body.setSpacing(3)
        body.addWidget(Label("EyeTrack", size=12, role="muted"))
        self.title = Label("", size=14, weight=QFont.Weight.DemiBold, wrap=True)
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

    def notify(self, title, text="", *, kind="info", actions=(), seconds=4.0, screen=None):
        from .widgets import button
        p = theme.current()
        self.icon.set({"success": "check", "warning": "warn", "danger": "warn"}.get(kind, "info"),
                      p.status(kind))
        self.title.setText(title)
        self.text.setText(text)
        self.text.setVisible(bool(text))
        while self.buttons.count():
            item = self.buttons.takeAt(0)
            if item.widget():
                item.widget().hide()
                item.widget().deleteLater()
        for key, label in actions:
            widget = button(label, "ghost" if self.buttons.count() else None)
            widget.clicked.connect(lambda _=False, key=key: (self.hide(), self.action.emit(key)))
            self.buttons.addWidget(widget)
        if actions:
            self.buttons.addStretch(1)
        self.adjustSize()
        if screen is not None:
            area = screen.availableGeometry()
            self.move(area.right() - self.width() + self.MARGIN - 8, area.bottom() - self.height() + self.MARGIN - 8)
        self.show()
        self.raise_()
        self.timer.start(int(seconds * 1000))
