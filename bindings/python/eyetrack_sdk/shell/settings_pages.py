"""The pages of Settings. Only what works today; every change applies at once."""
from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QApplication, QComboBox, QDialog, QGridLayout, QHBoxLayout, QVBoxLayout, QWidget

from ..hotkeys import DEFAULT_SHORTCUTS
from . import theme
from .instrument import Illustration
from .overlay import OPACITIES, SIZES, paint_dot
from .widgets import Badge, Card, Icon, Kbd, Label, Segmented, Switch, button, section, setting_row

if TYPE_CHECKING:
    from PySide6.QtGui import QPaintEvent
    from PySide6.QtWidgets import QBoxLayout, QFrame

    from ..status import Status
    from ..wearers import AppSettings, Wearer
    from .settings_window import SettingsWindow


class DotPreview(QWidget):
    """Same painter as the overlay, including the frozen state."""

    def __init__(self, settings: AppSettings) -> None:
        super().__init__()
        self.settings = settings
        self.setFixedHeight(109)
        self.setAccessibleName("Examples: both eyes, one eye, last position on hold")

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#1c1c1c"))
        painter.drawRoundedRect(QRectF(self.rect()), 16, 16)
        painter.setBrush(QColor("#414141"))
        for x in range(self.width() // 2 % 12, self.width(), 12):
            for y in range(12, 75, 12):
                if 8 <= x <= self.width() - 8:
                    painter.drawEllipse(QPointF(x, y), 1, 1)
        scale = SIZES[self.settings["dot_size"]]
        painter.setFont(theme.font(13))
        width = self.width() / 3
        for index, (state, halo, label) in enumerate((("tracking", 22, "Both eyes"), ("one_eye", 29, "One eye"),
                                                      ("lost", 34, "On hold"))):
            centre = (index + .5) * width
            painter.setOpacity(1)
            painter.setPen(QColor("#e7e8ea"))
            painter.drawText(QRectF(index * width, 77, width, 20), Qt.AlignmentFlag.AlignCenter, label)
            painter.setOpacity(OPACITIES[self.settings["dot_opacity"]])
            paint_dot(painter, QPointF(centre, 42), state, halo, scale=scale, style=self.settings["dot_style"])
        painter.end()


class DotOptions(Segmented):
    """Illustrate size or opacity without substituting for the live preview."""

    def __init__(self, key: str, options: Iterable[tuple[str, str]], value: str) -> None:
        self.opacity = key == "dot_opacity"
        super().__init__(options, value)

    def _size(self) -> None:
        self.setFixedHeight(72)
        width = max(self.fontMetrics().horizontalAdvance(text) for _, text in self.options)
        self.setMinimumWidth(len(self.options) * max(60, width + 4))

    def _positions(self) -> Iterator[tuple[str, str, QRectF]]:
        width = self.width() / len(self.options)
        for i, (key, label) in enumerate(self.options):
            yield key, label, QRectF(i * width, 0, width, self.height())

    def paintEvent(self, _event: QPaintEvent) -> None:
        p = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.hasFocus():
            painter.setPen(QPen(QColor(theme.SIGNAL), 2))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 12, 12)
        painter.setPen(Qt.PenStyle.NoPen)
        selected = self._selected().center().x()
        for key, label, rect in self._positions():
            centre = QPointF(rect.center().x(), 25)
            painter.setBrush(QColor(p.hover if self.hover == key else p.raised))
            painter.drawEllipse(centre, 20, 20)
            amount = max(0, 1 - abs(centre.x() - selected) / rect.width())
            painter.setBrush(QColor(p.text))
            painter.drawEllipse(centre, 20 * amount, 20 * amount)
            painter.setBrush(QColor(p.bg if amount > .5 else p.text))
            painter.setOpacity(OPACITIES[key] if self.opacity else 1)
            radius = 6 if self.opacity else 6 * SIZES[key]
            painter.drawEllipse(centre, radius, radius)
            painter.setOpacity(1)
            painter.setPen(QColor(p.text if key == self.value else p.muted))
            painter.drawText(rect.adjusted(0, 46, 0, -3), Qt.AlignmentFlag.AlignCenter, label)
            painter.setPen(Qt.PenStyle.NoPen)


class ConfirmDelete(QDialog):
    def __init__(self, name: str, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("window")
        self.setWindowTitle("Delete wearer")
        self.setModal(True)
        self.setFixedWidth(420)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 24, 26, 22)
        layout.setSpacing(14)
        layout.addWidget(Icon("trash", 28, "danger"))
        layout.addWidget(Label("Delete wearer?", size=24, weight=QFont.Weight.DemiBold, display=True))
        layout.addWidget(Label(f"This removes the setup, screen fit and dot adjustment for {name} "
                               "from this PC. You can’t undo this.", size=15, role="muted", wrap=True))
        self.error = Label("", size=13, role="error", wrap=True)
        layout.addWidget(self.error)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel, delete = button("Cancel"), button("Delete", "danger")
        cancel.setDefault(True)
        delete.setAutoDefault(False)
        cancel.clicked.connect(self.reject)
        delete.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(delete)
        layout.addLayout(buttons)
        self.setStyleSheet(theme.stylesheet())


class SettingsPage(QWidget):
    """One page. It is built when it is opened, and again when its signature changes."""

    def __init__(self, title: str, owner: SettingsWindow) -> None:
        super().__init__()
        self.owner, self.app = owner, owner.app
        self.switches: dict[str, Switch] = {}
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(16, 18, 24, 16)
        self.body.setSpacing(12)
        self.body.addWidget(Label(title, size=32, display=True))
        self._built_for = self._signature()
        self._build()
        self.body.addStretch(1)

    def _build(self) -> None:
        raise NotImplementedError

    def _signature(self) -> Hashable:
        """What the rows depend on. The other values are refreshed in place."""
        return None

    @property
    def outdated(self) -> bool:
        return self._built_for != self._signature()

    def refresh(self) -> None:
        for key, switch in self.switches.items():
            switch.setChecked(self.app.settings[key])

    def _switch(self, key: str, label: str) -> Switch:
        switch = self.switches[key] = Switch(self.app.settings[key], label)
        switch.toggled.connect(lambda value: self.app.preferences.change(**{key: value}))
        return switch

    def _choice(self, key: str, label: str, options: Sequence[tuple[str, str]]) -> Segmented:
        return self._connect(Segmented(options, self.app.settings[key]), key, label)

    def _connect(self, choice: Segmented, key: str, label: str) -> Segmented:
        choice.setAccessibleDescription(f"{label}. Use left and right arrows.")
        choice.changed.connect(lambda value: self.app.preferences.change(**{key: value}))
        return choice


class GeneralPage(SettingsPage):
    def _build(self) -> None:
        app = self.app
        self.body.addLayout(self._build_status())
        self.login = Switch(app.preferences.starts_with_windows(), "Start with Windows")
        self.login.toggled.connect(self._set_login)
        available = app.preferences.login_available()
        if not available:
            self.login.setEnabled(False)
        self.setup = button("Open setup")
        self.setup.clicked.connect(lambda: app.open_setup("setup"))
        self.fit = button("Follow dots")
        self.fit.clicked.connect(lambda: app.open_setup("screen"))
        self.body.addWidget(section("On this PC", [
            setting_row("Appearance", None, self._choice("appearance", "Appearance", (
                ("dark", "Dark"), ("light", "Light"), ("system", "System")))),
            setting_row("Start with Windows", "Open the cameras when you sign in." if available
                        else "Unavailable in this session.", self.login),
            setting_row("Camera setup", "Reconnect or change the glasses.", self.setup),
        ]))
        self.body.addWidget(section("Screen fit", [
            setting_row("Check your screen", "Check the dot or choose which screens to use. "
                        "Only a passing fit is saved.", self.fit),
        ]))

    def _build_status(self) -> QVBoxLayout:
        layout = QVBoxLayout()
        layout.setSpacing(4)
        self.glasses = Illustration()
        self.glasses.setFixedHeight(122)
        layout.addWidget(self.glasses)
        self.state = Label("", size=23, display=True, wrap=True)
        self.detail = Label("", role="muted", wrap=True)
        for label in self.state, self.detail:
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(label)
        self._command = "pause"
        self.action = button("")
        self.action.clicked.connect(lambda: self.app.do(self._command))
        layout.addSpacing(6)
        layout.addWidget(self.action, 0, Qt.AlignmentFlag.AlignCenter)
        return layout

    def _set_login(self, enabled: bool) -> None:
        preferences = self.app.preferences
        preferences.set_start_with_windows(enabled)
        self.login.setChecked(preferences.starts_with_windows())

    def refresh(self) -> None:
        super().refresh()
        app = self.app
        status, preview = app.status(), app.head_movement.current() is not None
        self.glasses.set_signal(status.color)
        self.state.setText(status.title)
        still = status.tracking and app.settings["show_dot"]
        self.detail.setText(f"{status.detail} · Keep your head still." if still else status.detail)
        self._command, label = ((status.action, status.action_label) if status.action else
                                ("stop_motion", "Use eyes only") if preview else ("pause", "Pause tracking"))
        self.action.setText(label)
        self.action.setVisible(not app.stage.active)
        self.login.setChecked(app.preferences.starts_with_windows())
        self.setup.setEnabled(not preview)
        self.fit.setEnabled(not app.paused and not app.setup_needed and not preview and
                            app.setup.assignment_confirmed())


class DotPage(SettingsPage):
    def _build(self) -> None:
        self.preview = DotPreview(self.app.settings)
        self.body.addWidget(self.preview)
        self.body.addWidget(section("Visibility", [
            setting_row("Show gaze dot", "Hiding stops pointer actions. Pause closes the cameras.",
                        self._switch("show_dot", "Show the gaze dot")),
            setting_row("Hide dot in screen sharing", "Only in apps that honor Windows capture protection.",
                        self._switch("hide_from_capture", "Hide from screenshots")),
        ]))
        self.capture_warning = Label("Windows could not hide the dot. Pause before sharing.", size=13,
                                     role="warning", wrap=True)
        self.body.addWidget(self.capture_warning)
        self.body.addLayout(self._build_look())
        controls = Card()
        controls.body.addWidget(setting_row(
            "Style", "A larger halo means less certainty.",
            self._choice("dot_style", "Style", (("ring", "Ring"), ("solid", "Solid"))), first=True))
        controls.body.addWidget(setting_row(
            "Smoothing", "Steady for reading. Responsive for quick glances.",
            self._choice("motion", "Smoothing", (("steady", "Steady"), ("balanced", "Balanced"),
                                                 ("responsive", "Responsive")))))
        self.body.addWidget(controls)

    def _build_look(self) -> QBoxLayout:
        """Size and opacity side by side, or below each other when the letters are too wide for that."""
        row = QHBoxLayout()
        row.setSpacing(4)
        tiles = [self._tile(key, text, values) for key, text, values in (
            ("dot_size", "Size", ("small", "medium", "large")), ("dot_opacity", "Opacity", ("low", "medium", "high")))]
        for tile in tiles:
            row.addWidget(tile, 1)
        margins = self.body.contentsMargins()
        needed = max(tile.minimumSizeHint().width() for tile in tiles) * 2 + row.spacing()
        if needed > self.owner.narrowest_page() - margins.left() - margins.right():
            row.setDirection(QHBoxLayout.Direction.TopToBottom)
        return row

    def _tile(self, key: str, text: str, values: Sequence[str]) -> QFrame:
        tile = Card()
        tile.setProperty("role", "tile")
        tile.body.setContentsMargins(10, 10, 10, 6)
        tile.body.addWidget(Label(text, size=15))
        options = DotOptions(key, [(value, value.title()) for value in values], self.app.settings[key])
        tile.body.addWidget(self._connect(options, key, text))
        return tile

    def refresh(self) -> None:
        super().refresh()
        self.preview.update()
        failed = any(window.capture_excluded is False for window in self.app.overlay.windows.values())
        self.capture_warning.setVisible(failed and self.app.settings["hide_from_capture"])


class ShortcutsPage(SettingsPage):
    def _signature(self) -> Hashable:
        return tuple(self.app.hotkeys.failed), self.app.head_movement.current() is not None, self.app.paused

    def _build(self) -> None:
        app = self.app
        if app.hotkeys.failed:
            retry = button("Retry", "accent")
            retry.clicked.connect(self._retry)
            self.body.addWidget(setting_row("Shortcut unavailable", "Close the other app using it, then retry.",
                                            retry))
        self.body.addWidget(section("Tracking", [
            setting_row("Show or hide the dot", "The cameras stay on.", self._keys("toggle_dot")),
            setting_row("Pause or resume", "Pause closes the cameras.", self._keys("pause")),
        ]))
        note = ("Off during head preview." if app.head_movement.current() else "Off while paused." if app.paused
                else "These need a visible dot and fresh gaze. They never click.")
        self.body.addWidget(section("Pointer", [
            setting_row("Adjust dot", "Look at the mouse pointer and hold still as you press.",
                        self._keys("fix_offset")),
            setting_row("Allow Jump pointer", "Move the pointer to where you look.",
                        [self._keys("jump_pointer"), self._switch("jump_pointer", "Allow Jump pointer")]),
        ], note=note))

    def _keys(self, action: str) -> QWidget:
        text = DEFAULT_SHORTCUTS[action]
        if action in self.app.hotkeys.failed:
            return Label(f"{text} unavailable", size=13, role="warning")
        return Kbd(text)

    def _retry(self) -> None:
        self.app.preferences.register_shortcuts()
        self.owner.show_page("shortcuts")


class WearersPage(SettingsPage):
    def _signature(self) -> Hashable:
        app = self.app
        return (app.settings["wearer"], app.controller.has_mapping, app.paused, app.wearers.draft is not None,
                app.camera_mode.current(), app.controller.fit_suspect, self._problem())

    def _problem(self) -> Status | None:
        """What keeps the selected wearer from having a dot, when a button can fix it."""
        app, status = self.app, self.app.status()
        return status if status.action and not app.wearers.draft and not app.controller.has_mapping else None

    def _build(self) -> None:
        app = self.app
        add = button("Add wearer", "accent", "plus")
        add.clicked.connect(lambda: app.open_setup("setup", new_wearer=True))
        heading = QHBoxLayout()
        heading.addWidget(Label("Each person has a separate screen fit and dot adjustment.", role="muted",
                                wrap=True), 1)
        heading.addWidget(add)
        self.body.addLayout(heading)
        frame = Card()
        self.body.addWidget(frame)
        saved, selected = app.wearers.saved.list(), app.wearers.current()
        selected_id = selected.id if selected else None
        if not saved:
            frame.body.addLayout(self._nobody())
        for index, wearer in enumerate(sorted(saved, key=lambda item: item.id != selected_id)):
            frame.body.addWidget(self._row(wearer, selected=wearer.id == selected_id, first=index == 0))
        problem = self._problem()
        if selected and problem and problem.action:
            command = problem.action
            fix = button(problem.action_label)
            fix.clicked.connect(lambda: app.do(command))
            self.body.addWidget(setting_row(problem.title, problem.detail, fix))

    @staticmethod
    def _nobody() -> QVBoxLayout:
        empty = QVBoxLayout()
        empty.setContentsMargins(16, 24, 16, 24)
        empty.addWidget(Label("No saved wearers", size=14, weight=QFont.Weight.DemiBold),
                        0, Qt.AlignmentFlag.AlignHCenter)
        empty.addWidget(Label("Run setup to save the first one", size=13, role="muted"),
                        0, Qt.AlignmentFlag.AlignHCenter)
        return empty

    def _row(self, wearer: Wearer, *, selected: bool, first: bool) -> QFrame:
        if selected:
            state: QWidget = Badge("Selected", "info")
        else:
            state = button("Use")
            state.setAccessibleName(f"Use {wearer.name}")
            state.clicked.connect(lambda: self._use(wearer))
        delete = button("", "ghost", "trash")
        delete.setToolTip(f"Delete {wearer.name}")
        delete.setAccessibleName(f"Delete {wearer.name}")
        delete.clicked.connect(lambda: self._delete(wearer))
        name = self.owner.identity.fontMetrics().elidedText(wearer.name, Qt.TextElideMode.ElideRight, 190)
        row = setting_row(name, self._detail(wearer, selected), [state, delete], first=first)
        row.setToolTip(wearer.name)
        return row

    def _detail(self, wearer: Wearer, selected: bool) -> str:
        app = self.app
        if selected and app.wearers.draft:
            return "Kept until new setup finishes"
        if selected and app.paused:
            return "Tracking paused"
        if selected and app.controller.has_mapping:
            return f"{app.screen_fit.coverage() or 'Screen fit in use'} · {app.camera_mode.label()}"
        if selected and wearer.has_mapping:
            return "Saved fit not in use"
        return "Screen fit saved" if wearer.has_mapping else "Needs screen setup"

    def _use(self, wearer: Wearer) -> None:
        self.app.wearers.use(wearer.id)
        self.owner.show_page("wearers")

    def _delete(self, wearer: Wearer) -> None:
        dialog = ConfirmDelete(wearer.name, self.owner)
        while dialog.exec() == QDialog.DialogCode.Accepted:
            try:
                self.app.wearers.delete(wearer.id)
                break
            except (OSError, ValueError) as error:
                dialog.error.setText(f"Could not delete: {error}")
        self.owner.show_page("wearers")


class CamerasPage(SettingsPage):
    ROLES = (("left_eye", "Left eye"), ("right_eye", "Right eye"), ("world", "Front camera"))

    def _build(self) -> None:
        app = self.app
        self.body.addWidget(self._build_preview())
        table = Card()
        self.badges: dict[str, tuple[Label, Badge]] = {}
        for index, (role, name) in enumerate(self.ROLES):
            device, badge = Label("", size=13, role="muted", wrap=True), Badge("", "neutral")
            self.badges[role] = device, badge
            table.body.addWidget(setting_row(name, None, [device, badge], first=index == 0))
        self.body.addWidget(table)
        self.check, self.match = button("Check eye views"), button("Match eyes")
        self.check.clicked.connect(lambda: app.open_setup("fit"))
        self.match.clicked.connect(lambda: app.open_setup("match"))
        self.mode = QComboBox()
        self.mode.setFont(theme.font(14))
        self.mode.setAccessibleName("Eye camera mode")
        self.mode.addItem("Wide · 640 × 480 · 30 Hz", "detail")
        self.mode.addItem("Fast · 320 × 240 · up to 120 Hz", "fast")
        self.mode.activated.connect(self._select_mode)
        table.body.addWidget(setting_row("Eye cameras", None, [self.check, self.match]))
        table.body.addWidget(setting_row("Camera mode", "Changing mode restarts the cameras. Fast crops "
                                             "the image and may need a new screen fit.", self.mode))
        self.refit = button("Set up this mode")
        self.refit.clicked.connect(lambda: app.open_setup("screen"))
        self.body.addWidget(self.refit, 0, Qt.AlignmentFlag.AlignLeft)

    def _build_preview(self) -> QFrame:
        app = self.app
        self.motion = button("Start preview", "accent")
        self.motion.clicked.connect(self._toggle_preview)
        self.realign = button("Try again", "accent")
        self.realign.clicked.connect(app.head_movement.realign)
        self._command = ""
        """What the button that helps does. Empty when there is nothing to press."""
        self.recover = button("", "accent")
        self.recover.clicked.connect(lambda: app.do(self._command))
        layout = QVBoxLayout()
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)
        top = QHBoxLayout()
        top.addWidget(Label("Head movement", size=16, weight=QFont.Weight.DemiBold))
        top.addWidget(Badge("Preview", "neutral"))
        top.addStretch(1)
        layout.addLayout(top)
        self.hint = Label("", size=13, role="muted", wrap=True)
        layout.addWidget(self.hint)
        actions = QHBoxLayout()
        for item in self.realign, self.motion, self.recover:
            actions.addWidget(item)
        actions.addStretch(1)
        layout.addLayout(actions)
        panel = Card()
        panel.body.addLayout(layout)
        return panel

    def _toggle_preview(self) -> None:
        movement = self.app.head_movement
        if movement.current():
            movement.stop()
        else:
            movement.start()

    def _select_mode(self, index: int) -> None:
        self.app.camera_mode.use(self.mode.itemData(index))
        self._show_mode()

    def _show_mode(self) -> None:
        with QSignalBlocker(self.mode):
            self.mode.setCurrentIndex(self.mode.findData(self.app.camera_mode.current()))

    def refresh(self) -> None:
        super().refresh()
        app, status = self.app, self.app.status()
        free = (app.head_movement.current() is None and not app.paused and not app.setup_needed
                and app.controller.connection_state == "connected" and app.setup_window is None)
        for control in self.mode, self.check, self.match:
            control.setEnabled(free)
        self._show_mode()
        coverage = app.screen_fit.coverage()
        self.refit.setVisible(free and (status.action == "restore_mode" or coverage is not None))
        self.refit.setText(f"{coverage} · Change screens" if coverage else "Set up this mode")
        self._show_preview(status, free)
        for role, (device, badge) in self.badges.items():
            reading = app.readings.front_camera() if role == "world" else app.readings.eye_camera(role)
            device.setToolTip(reading.device)
            device.setText(reading.device.partition(" · ")[2])
            badge.set(reading.text, reading.color)

    def _show_preview(self, status: Status, free: bool) -> None:
        movement = self.app.head_movement
        motion, problem = movement.current(), movement.problem()
        hint, self._command, label = self._running_advice(problem) if motion else self._advice(status)
        self.hint.setText(hint)
        self.recover.setVisible(bool(self._command))
        self.recover.setText(label)
        self.realign.setVisible(motion is not None and movement.alignment is None)
        self.realign.setEnabled(not (motion and motion.error and motion.thread and motion.thread.is_alive()))
        self.realign.setText("Try again" if problem else "Check again")
        self.motion.setVisible(not self._command)
        self.motion.setEnabled(motion is not None or (free and self.app.controller.has_mapping))
        self.motion.setText("Use eyes only" if motion else "Start preview")
        kind = "normal" if motion else "accent"
        if self.motion.property("kind") != kind:
            self.motion.setProperty("kind", kind)
            self.motion.style().unpolish(self.motion)
            self.motion.style().polish(self.motion)

    def _running_advice(self, problem: str | None) -> tuple[str, str, str]:
        """What to say about the preview, and the command and label of the button that helps."""
        checking = self.app.head_movement.alignment is not None
        return problem or ("Checking the main screen…" if checking else
                           "Main screen only. Pointer actions are off. Keep all four edges in view."), "", ""

    def _advice(self, status: Status) -> tuple[str, str, str]:
        """The same before the preview starts."""
        app = self.app
        if status.action:
            return status.detail, status.action, status.action_label
        if not app.readings.has_front_camera():
            return ("The front camera is missing from this setup. Connect all three cameras first.",
                    "setup", "Open setup")
        if not app.settings["show_dot"]:
            return "Show the gaze dot before starting a preview.", "toggle_dot", "Show gaze dot"
        if app.setup_window:
            return "Finish setup before starting a preview.", "", ""
        return ("Opens the front camera for this session. Face the whole main screen and follow the dot. "
                "Pointer actions stay off."), "", ""


class DiagnosticsPage(SettingsPage):
    def _build(self) -> None:
        self.summary = Label("", size=14, wrap=True)
        self.body.addWidget(self.summary)
        self.accuracy = Label("", size=14, weight=QFont.Weight.DemiBold)
        self.body.addWidget(setting_row("Last screen check", "Distance from the check dots at setup, "
                                        "not live accuracy.", self.accuracy, first=True))
        holder = QWidget()
        box = QVBoxLayout(holder)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)
        box.addWidget(Label("Live numbers from the eye cameras. Detection is the share of recent frames "
                            "with a pupil, blinks included; it is not accuracy.", size=13, role="muted", wrap=True))
        box.addWidget(self._build_table())
        self.copied = Label("", size=13, role="muted")
        copy = button("Copy report")
        copy.clicked.connect(self._copy)
        row = QHBoxLayout()
        row.addWidget(copy)
        row.addWidget(self.copied)
        row.addStretch(1)
        box.addLayout(row)
        self.body.addWidget(holder)
        self.body.addWidget(Label("Camera images stay in memory. The report contains status and measurements, "
                                  "not images, names or device IDs.", size=13, role="muted", wrap=True))

    def _build_table(self) -> QFrame:
        grid = QGridLayout()
        grid.setContentsMargins(16, 12, 16, 12)
        grid.setHorizontalSpacing(24)
        grid.setVerticalSpacing(10)
        for column, text in enumerate(("Measure", "Left eye", "Right eye")):
            grid.addWidget(Label(text, size=13, weight=QFont.Weight.DemiBold, role="muted"), 0, column)
        self.cells: list[list[Label]] = []
        for index, texts in enumerate(self.app.readings.table(), start=1):
            row = [Label(text, size=13, role=None if column else "muted", wrap=True)
                   for column, text in enumerate(texts)]
            for column, label in enumerate(row):
                grid.addWidget(label, index, column)
            self.cells.append(row)
        table = Card()
        table.body.addLayout(grid)
        return table

    def refresh(self) -> None:
        super().refresh()
        readings, error = self.app.readings, self.app.readings.fit_error()
        self.accuracy.setText("Unavailable" if error is None else f"{error:.1f} px")
        self.summary.setText(f"Gaze dot: {readings.dot()}\n{self.app.status().detail}")
        for labels, texts in zip(self.cells, readings.table()):
            for label, text in zip(labels, texts):
                if label.text() != text:
                    label.setText(text)

    def _copy(self) -> None:
        QApplication.clipboard().setText(self.app.readings.report())
        self.copied.setText("Copied without images or names.")
