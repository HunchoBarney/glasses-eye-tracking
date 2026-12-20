"""Settings: General, Gaze dot, Shortcuts, Wearers, Cameras, Privacy and
diagnostics. Only what works today; every change applies at once."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QFrame, QGridLayout, QHBoxLayout,
                               QScrollArea, QVBoxLayout, QWidget)

from . import theme
from .overlay import OPACITIES, SIZES, paint_dot
from .widgets import (Badge, Icon, Kbd, Label, Segmented, Switch, button, card, clear_layout, section,
                      setting_row)

PAGES = (("general", "General", "gear"), ("dot", "Gaze dot", "eye"), ("shortcuts", "Shortcuts", "keyboard"),
         ("wearers", "Wearers", "person"), ("cameras", "Cameras", "camera"),
         ("privacy", "Diagnostics", "shield"))


class NavItem(QWidget):
    clicked = Signal(str)

    def __init__(self, key, text, icon_name):
        super().__init__()
        self.key, self.selected, self._hover = key, False, False
        self.setFixedHeight(40)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(text)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 0, 12, 0)
        layout.setSpacing(12)
        layout.addWidget(Icon(icon_name, 16))
        layout.addWidget(Label(text, size=14), 1)

    def enterEvent(self, _event):
        self._hover = True
        self.update()

    def leaveEvent(self, _event):
        self._hover = False
        self.update()

    def mouseReleaseEvent(self, _event):
        if _event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.key)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Space):
            self.clicked.emit(self.key)
        else:
            super().keyPressEvent(event)

    def paintEvent(self, _event):
        if not (self.selected or self._hover or self.hasFocus()):
            return
        p = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QColor(p.accent) if self.hasFocus() else Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p.hover if not self.selected else p.surface))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(4, 2, -4, -2), 6, 6)
        if self.selected:
            painter.setBrush(QColor(p.accent))
            painter.drawRoundedRect(QRectF(5, 12, 3, 16), 1.5, 1.5)


class DotPreview(QWidget):
    """Text-like lines with the dot tracking and with one eye, in the
    current style, size and opacity."""

    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.setFixedHeight(150)

    def paintEvent(self, _event):
        p = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p.surface))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 8, 8)
        painter.setBrush(QColor(p.border))
        for index, width in enumerate((0.92, 0.78, 0.88, 0.64, 0.84)):
            painter.drawRoundedRect(QRectF(24, 22 + index * 24, (self.width() - 48) * width, 8), 4, 4)
        scale = SIZES[self.settings["dot_size"]]
        for x, state, halo in ((0.34, "tracking", 26), (0.68, "one_eye", 40)):
            painter.setOpacity(OPACITIES[self.settings["dot_opacity"]])
            paint_dot(painter, QPointF(self.width() * x, 72 if state == "tracking" else 92), state, halo,
                      scale=scale, style=self.settings["dot_style"])
        painter.end()


class ConfirmDelete(QDialog):
    def __init__(self, name, parent):
        super().__init__(parent)
        self.setObjectName("window")
        self.setWindowTitle("Delete wearer")
        self.setModal(True)
        self.setFixedWidth(420)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 18)
        layout.setSpacing(10)
        layout.addWidget(Label("Delete wearer", size=18, weight=QFont.Weight.DemiBold))
        layout.addWidget(Label(f"{name}'s setup, screen fit and offset are removed from this PC. "
                               "This cannot be undone.", size=14, role="muted", wrap=True))
        self.error = Label("", size=13, role="error", wrap=True)
        layout.addWidget(self.error)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel, delete = button("Cancel"), button("Delete", "danger")
        cancel.clicked.connect(self.reject)
        delete.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(delete)
        layout.addLayout(buttons)
        self.setStyleSheet(theme.stylesheet())


class SettingsWindow(QWidget):
    def __init__(self, app, page="general"):
        super().__init__(None, Qt.WindowType.Window)
        self.setObjectName("window")
        self.app = app
        self.setWindowTitle("EyeTrack settings")
        self.setMinimumSize(700, 430)
        area = self.screen().availableGeometry()
        self.resize(min(900, area.width() - 32), min(640, area.height() - 60))
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        nav = QVBoxLayout()
        nav.setContentsMargins(12, 20, 8, 12)
        nav.setSpacing(2)
        heading = Label("Settings", size=20, weight=QFont.Weight.DemiBold, display=True)
        heading.setContentsMargins(16, 0, 0, 14)
        nav.addWidget(heading)
        self.nav = {}
        for key, text, icon_name in PAGES:
            item = NavItem(key, text, icon_name)
            item.clicked.connect(self.show_page)
            nav.addWidget(item)
            self.nav[key] = item
        nav.addStretch(1)
        side = QWidget()
        side.setFixedWidth(200)
        side.setLayout(nav)
        root.addWidget(side)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        root.addWidget(self.scroll, 1)
        self.page = None
        self.dynamic = {}
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(1000)
        self.show_page(page)

    def show_page(self, key):
        self.page = key
        for name, item in self.nav.items():
            item.selected = name == key
            item.update()
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(28, 24, 32, 32)
        layout.setSpacing(24)
        title = dict((k, t) for k, t, _ in PAGES)[key]
        layout.addWidget(Label(title, size=20, weight=QFont.Weight.DemiBold, display=True))
        self.dynamic = {}
        getattr(self, f"_page_{key}")(layout)
        layout.addStretch(1)
        self.scroll.setWidget(body)
        self.scroll.verticalScrollBar().setValue(0)
        self.refresh()

    def refresh(self):
        for key, switch in self.dynamic.get("switches", {}).items():
            switch.setChecked(self.app.settings[key])
        if self.page == "privacy":
            self._fill_diagnostics()
        elif self.page in ("general", "cameras") and self.dynamic:
            self._fill_status()

    # Pages -------------------------------------------------------------------

    def _switch(self, key, label):
        widget = Switch(self.app.settings[key], label)
        self.dynamic.setdefault("switches", {})[key] = widget
        widget.toggled.connect(lambda value: self.app.set_setting(**{key: value}))
        return widget

    def _segmented(self, key, options):
        widget = Segmented(options, self.app.settings[key])
        widget.changed.connect(lambda value: (self.app.set_setting(**{key: value}), self._preview_update()))
        return widget

    def _preview_update(self):
        preview = self.dynamic.get("preview")
        if preview is not None:
            preview.update()

    def _page_general(self, layout):
        login = Switch(self.app.start_at_login(), "Start with Windows")
        login.toggled.connect(lambda value: (self.app.set_start_at_login(value),
                                             login.setChecked(self.app.start_at_login())))
        if not self.app.login_available():
            login.setEnabled(False)
        setup = button("Run setup")
        setup.clicked.connect(lambda: self.app.open_setup("setup"))
        fit = button("Fit to screen")
        fit.clicked.connect(lambda: self.app.open_setup("screen"))
        layout.addWidget(section("Startup", [
            setting_row("Start with Windows", "EyeTrack waits in the tray and opens the cameras by itself", login),
            setting_row("Run setup again", "Only needed for a new wearer or after rebuilding the glasses", setup),
        ]))
        accuracy = Badge("", "neutral")
        self.dynamic["accuracy"] = accuracy
        layout.addWidget(section("Screen fit", [
            setting_row("Error at check points", "RMS distance from the check dots at setup, not live accuracy.",
                        accuracy),
            setting_row("Fit to screen again", "Redo the dots for this wearer, for example after a new "
                        "monitor or seating position", fit),
        ]))

    def _page_dot(self, layout):
        preview = DotPreview(self.app.settings)
        self.dynamic["preview"] = preview
        box = QVBoxLayout()
        frame = QWidget()
        frame.setLayout(box)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(Label("Preview", size=14, weight=QFont.Weight.DemiBold))
        box.addWidget(preview)
        layout.addWidget(frame)
        layout.addWidget(section("Look", [
            setting_row("Style", "A ring with a halo shows how sure EyeTrack is. A solid dot is easier "
                        "to spot on busy screens",
                        self._segmented("dot_style", (("ring", "Ring and halo"), ("solid", "Solid dot")))),
            setting_row("Size", None, self._segmented("dot_size", (("small", "Small"), ("medium", "Medium"),
                                                                    ("large", "Large")))),
            setting_row("Opacity", "Lower opacity makes the dot easier to ignore while reading",
                        self._segmented("dot_opacity", (("low", "Low"), ("medium", "Medium"), ("high", "High")))),
            setting_row("Motion", "Steady holds still while you read. Responsive follows quick glances sooner",
                        self._segmented("motion", (("steady", "Steady"), ("balanced", "Balanced"),
                                                   ("responsive", "Responsive")))),
        ]))
        layout.addWidget(section("Where it shows", [
            setting_row("Show the gaze dot", "Ctrl+Alt+G does the same from anywhere",
                        self._switch("show_dot", "Show the gaze dot")),
            setting_row("Hide from screenshots and screen sharing",
                        "Only in apps that respect Windows capture protection", self._switch("hide_from_capture",
                                                                                   "Hide from screenshots")),
        ]))

    def _page_shortcuts(self, layout):
        failed = self.app.hotkey_failures()
        def keys(action, text):
            return ([Label(failed[action], size=13, role="warning")] if action in failed else []) + [Kbd(text)]
        layout.addWidget(section("Shortcuts", [
            setting_row("Fix offset", "Look at the mouse pointer and press. The dot lines up with it",
                        keys("fix_offset", "Ctrl+Alt+Space")),
            setting_row("Show or hide the dot", None, keys("toggle_dot", "Ctrl+Alt+G")),
            setting_row("Jump pointer to gaze", "Moves the mouse pointer to where you look; finish the last "
                        "bit with the mouse", [self._switch("jump_pointer", "Jump pointer to gaze"),
                                               *keys("jump_pointer", "Ctrl+Alt+J")]),
            setting_row("Pause tracking", "Closes the cameras until you resume", keys("pause", "Ctrl+Alt+P")),
        ], note="They work in every app while EyeTrack runs in the tray"))

    def _page_wearers(self, layout):
        frame = card()
        wearers = self.app.wearer_list()
        active = self.app.current_wearer()
        current = active.id if active else None
        if not wearers:
            empty = QVBoxLayout()
            empty.setContentsMargins(16, 24, 16, 24)
            empty.addWidget(Label("No saved wearers", size=14, weight=QFont.Weight.DemiBold),
                            0, Qt.AlignmentFlag.AlignHCenter)
            empty.addWidget(Label("Run setup to save the first one", size=13, role="muted"),
                            0, Qt.AlignmentFlag.AlignHCenter)
            frame.layout().addLayout(empty)
        for index, wearer in enumerate(wearers):
            controls = []
            if wearer.id == current:
                controls.append(Badge("Wearing now", "info"))
            else:
                use = button("Use", "ghost")
                use.clicked.connect(lambda _=False, w=wearer.id: (self.app.use_wearer(w), self.show_page("wearers")))
                controls.append(use)
            delete = button("", "ghost", "trash")
            delete.setToolTip(f"Delete {wearer.name}")
            delete.setAccessibleName(f"Delete {wearer.name}")
            delete.clicked.connect(lambda _=False, w=wearer: self._delete(w))
            controls.append(delete)
            detail = "Fitted to screen" if wearer.has_mapping else "Not fitted to screen yet"
            frame.layout().addWidget(setting_row(wearer.name, detail, controls, first=index == 0))
        add = button("Add wearer", None, "plus")
        add.clicked.connect(lambda: self.app.open_setup("setup", new_wearer=True))
        box = QVBoxLayout()
        box.setSpacing(8)
        box.addWidget(Label("Saved wearers", size=14, weight=QFont.Weight.DemiBold))
        box.addWidget(Label("Each wearer's setup, screen fit and offset are saved separately. "
                            "Numbers only, never images", size=13, role="muted", wrap=True))
        box.addWidget(frame)
        box.addWidget(add, 0, Qt.AlignmentFlag.AlignLeft)
        holder = QWidget()
        holder.setLayout(box)
        box.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(holder)

    def _delete(self, wearer):
        dialog = ConfirmDelete(wearer.name, self)
        while dialog.exec() == QDialog.DialogCode.Accepted:
            try:
                self.app.delete_wearer(wearer.id)
            except (OSError, ValueError) as error:
                dialog.error.setText(f"Could not delete: {error}")
                continue
            break
        self.show_page("wearers")

    def _page_cameras(self, layout):
        table = card()
        self.dynamic["cameras"] = {}
        for index, role in enumerate(("left_eye", "right_eye", "world")):
            badge = Badge("", "neutral")
            device = Label("", size=13, role="muted")
            name = {"left_eye": "Left eye", "right_eye": "Right eye", "world": "Scene camera"}[role]
            row = setting_row(name, None, [device, badge], first=index == 0)
            self.dynamic["cameras"][role] = (device, badge)
            table.layout().addWidget(row)
        box = QVBoxLayout()
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)
        box.addWidget(Label("Cameras", size=14, weight=QFont.Weight.DemiBold))
        box.addWidget(table)
        holder = QWidget()
        holder.setLayout(box)
        layout.addWidget(holder)
        motion = self.dynamic["motion"] = button("Align screen")
        motion.clicked.connect(lambda: self.app.stop_motion() if self.app.head_motion() else self.app.start_motion())
        align = self.dynamic["realign"] = button("Align again")
        align.clicked.connect(self.app.realign_motion)
        layout.addWidget(section("Head movement · Preview", [
            setting_row("Small turns and nods", "Uses the scene camera for this session only. "
                        "Sit as you did for screen fit. Keep all four edges of the main display visible. "
                        "Follow the dot to check alignment. Pointer actions are off.", [align, motion]),
        ]))
        fit, match = button("Check fit"), button("Match eyes")
        fit.clicked.connect(lambda: self.app.open_setup("fit"))
        match.clicked.connect(lambda: self.app.open_setup("match"))
        mode = QComboBox()
        mode.setFont(theme.font(14))
        mode.addItem("Wide · 640 × 480 · 30 Hz", "detail")
        mode.addItem("Fast · 320 × 240 · up to 120 Hz", "fast")
        mode.setCurrentIndex(0 if self.app.eye_mode() == "detail" else 1)
        mode.setEnabled(self.app.camera_settings is not None)

        def select_mode(index):
            self.app.set_eye_mode(mode.itemData(index))
            mode.blockSignals(True)
            mode.setCurrentIndex(mode.findData(self.app.eye_mode()))
            mode.blockSignals(False)

        mode.currentIndexChanged.connect(select_mode)
        layout.addWidget(section("Adjust", [
            setting_row("Check fit", "Shows both eye views with their boxes. Use it after adjusting a camera arm",
                        fit),
            setting_row("Match eyes again", "Only if you swapped the cameras between arms", match),
            setting_row("Eye camera mode", "Fast crops the view. Changing mode may require a new screen fit.", mode),
        ]))

    def _page_privacy(self, layout):
        layout.addWidget(section("Privacy", [
            setting_row("Camera images stay in memory", "Frames are processed and dropped. EyeTrack never "
                        "saves eye or scene images", Badge("Always", "success")),
        ]))
        grid_card = card()
        grid = QGridLayout()
        grid.setContentsMargins(16, 12, 16, 12)
        grid.setHorizontalSpacing(24)
        grid.setVerticalSpacing(10)
        for column, text in enumerate(("Measure", "Left eye", "Right eye")):
            grid.addWidget(Label(text, size=13, weight=QFont.Weight.DemiBold, role="muted"), 0, column)
        self.dynamic["diag"] = grid
        grid_card.layout().addLayout(grid)
        copy = button("Copy report", None)
        copy.clicked.connect(self._copy)
        box = QVBoxLayout()
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)
        box.addWidget(Label("Diagnostics", size=14, weight=QFont.Weight.DemiBold))
        box.addWidget(Label("Live numbers from the eye cameras. Detection is the share of recent frames "
                            "with a pupil, blinks included; it is not accuracy.", size=13, role="muted",
                            wrap=True))
        box.addWidget(grid_card)
        self.dynamic["copied"] = Label("", size=13, role="muted")
        row = QHBoxLayout()
        row.addWidget(copy)
        row.addWidget(self.dynamic["copied"])
        row.addStretch(1)
        box.addLayout(row)
        holder = QWidget()
        holder.setLayout(box)
        layout.addWidget(holder)

    # Live values -------------------------------------------------------------

    def _fill_status(self):
        if "motion" in self.dynamic:
            motion = self.app.head_motion()
            self.dynamic["motion"].setText("Turn off" if motion else "Align screen")
            self.dynamic["realign"].setVisible(bool(motion and not motion.registering and not motion.error))
        if "accuracy" in self.dynamic:
            error = self.app.fit_error()
            self.dynamic["accuracy"].set(f"{error:.1f} px" if error is not None else "Unavailable",
                                         "info" if error is not None else "neutral")
        for role, (device, badge) in self.dynamic.get("cameras", {}).items():
            text, status, color = self.app.camera_row(role)
            device.setText(text)
            badge.set(status, color)

    def _fill_diagnostics(self):
        grid = self.dynamic.get("diag")
        if grid is None:
            return
        rows = self.app.diagnostics()
        for row, (name, left, right) in enumerate(rows, start=1):
            for column, text in enumerate((name, left, right)):
                item = grid.itemAtPosition(row, column)
                if item is None:
                    label = Label(text, size=13, role=None if column else "muted", wrap=True)
                    grid.addWidget(label, row, column)
                elif item.widget().text() != text:
                    item.widget().setText(text)

    def _copy(self):
        QApplication.clipboard().setText(self.app.report_text())
        self.dynamic["copied"].setText("Copied. Numbers only, no images")
