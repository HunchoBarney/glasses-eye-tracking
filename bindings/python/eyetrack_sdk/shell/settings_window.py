"""Settings: General, Gaze dot, Shortcuts, Wearers, Cameras, Privacy and
diagnostics. Only what works today; every change applies at once."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QFrame, QGridLayout, QHBoxLayout, QPushButton,
                               QScrollArea, QVBoxLayout, QWidget)

from . import theme
from .instrument import Illustration
from .overlay import OPACITIES, SIZES, paint_dot
from .widgets import (Badge, Icon, Kbd, Label, Segmented, Switch, Wordmark, button, card,
                      section, setting_row)

PAGES = (("general", "General", "sliders"), ("dot", "Gaze dot", "orbit"), ("shortcuts", "Shortcuts", "keyboard"),
         ("wearers", "Wearers", "person"), ("cameras", "Cameras", "camera"),
         ("privacy", "Diagnostics", "shield"))


class NavItem(QWidget):
    clicked = Signal(str)

    def __init__(self, key, text, icon_name):
        super().__init__()
        self.key, self.selected, self._hover = key, False, False
        self.setFixedHeight(44)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(text)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 0, 8, 0)
        layout.setSpacing(16)
        self.icon = Icon(icon_name, 18)
        self.label = Label(text, size=15)
        layout.addWidget(self.icon)
        layout.addWidget(self.label, 1)

    def select(self, selected):
        self.selected = selected
        self.icon.set(color="bg" if selected else "text")
        self.setAccessibleDescription("Selected" if selected else "")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus if selected else Qt.FocusPolicy.ClickFocus)
        self.update()

    def enterEvent(self, _event):
        self._hover = True
        self.update()

    def leaveEvent(self, _event):
        self._hover = False
        self.update()

    def mouseReleaseEvent(self, _event):
        if _event.button() == Qt.MouseButton.LeftButton and self.rect().contains(_event.pos()):
            self.clicked.emit(self.key)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Space, Qt.Key.Key_Enter):
            self.clicked.emit(self.key)
        elif event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up):
            keys = [key for key, _, _ in PAGES]
            index = keys.index(self.key) + (1 if event.key() == Qt.Key.Key_Down else -1)
            self.clicked.emit(keys[index % len(keys)])
        else:
            super().keyPressEvent(event)

    def paintEvent(self, _event):
        p = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(theme.SIGNAL), 2) if self.hasFocus() else Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p.hover if self._hover else p.surface))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 8, 8)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p.text if self.selected else p.raised))
        painter.drawEllipse(QPointF(21, 22), 16, 16)


class DotPreview(QWidget):
    """Same painter as the overlay, including the frozen state."""

    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.setFixedHeight(109)
        self.setAccessibleName("Examples: both eyes, one eye, last position on hold")

    def paintEvent(self, _event):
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
            x = (index + .5) * width
            painter.setOpacity(1)
            painter.setPen(QColor("#e7e8ea"))
            painter.drawText(QRectF(index * width, 77, width, 20), Qt.AlignmentFlag.AlignCenter, label)
            painter.setOpacity(OPACITIES[self.settings["dot_opacity"]])
            paint_dot(painter, QPointF(x, 42), state, halo,
                      scale=scale, style=self.settings["dot_style"])
        painter.end()


class DotOptions(Segmented):
    """Illustrate size or opacity without substituting for the live preview."""

    def __init__(self, key, options, value):
        self.opacity = key == "dot_opacity"
        super().__init__(options, value)

    def _size(self):
        self.setFixedHeight(72)
        width = max(self.fontMetrics().horizontalAdvance(text) for _, text in self.options)
        self.setMinimumWidth(len(self.options) * max(60, width + 4))

    def _positions(self):
        width = self.width() / len(self.options)
        for i, (key, label) in enumerate(self.options):
            yield key, label, QRectF(i * width, 0, width, self.height())

    def paintEvent(self, _event):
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
    def __init__(self, name, parent):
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


class SettingsWindow(QWidget):
    closed = Signal()

    def __init__(self, app, page="general"):
        super().__init__(None, Qt.WindowType.Window)
        self.setObjectName("window")
        self.app = app
        self.setWindowTitle("EyeTrack settings")
        self.setMinimumSize(650, 410)
        area = QApplication.primaryScreen().availableGeometry()
        self.resize(min(848, area.width() - 32), min(640, area.height() - 60))
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        nav = QVBoxLayout()
        nav.setContentsMargins(12, 20, 12, 18)
        nav.setSpacing(1)
        brand = QHBoxLayout()
        brand.setContentsMargins(6, 0, 0, 12)
        brand.addWidget(Wordmark())
        brand.addStretch()
        nav.addLayout(brand)
        self.nav = {}
        for key, text, icon_name in PAGES:
            item = NavItem(key, text, icon_name)
            item.clicked.connect(self.show_page)
            nav.addWidget(item)
            self.nav[key] = item
        nav.addStretch(1)
        self.identity = Label("", size=14, weight=QFont.Weight.DemiBold, wrap=True)
        self.mode = Label("", size=13, role="muted")
        for label in (self.identity, self.mode):
            label.setContentsMargins(16, 0, 6, 0)
            nav.addWidget(label)
        side = self.sidebar = QWidget()
        side.setObjectName("rail")
        side.setFixedWidth(184)
        side.setLayout(nav)
        root.addWidget(side)
        self.scroll = QScrollArea()
        self.scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        root.addWidget(self.scroll, 1)
        self.page = None
        self.positions = {}
        self.dynamic = {}
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.show_page(page)

    def showEvent(self, event):
        self.timer.start(500)
        super().showEvent(event)

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def closeEvent(self, event):
        super().closeEvent(event)
        self.closed.emit()

    def show_page(self, key):
        if self.page:
            self.positions[self.page] = self.scroll.verticalScrollBar().value()
        self.page = key
        for name, item in self.nav.items():
            item.select(name == key)
        self.nav[key].setFocus()
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(16, 18, 24, 16)
        layout.setSpacing(12)
        title = dict((k, t) for k, t, _ in PAGES)[key]
        layout.addWidget(Label(title, size=32, display=True))
        self.dynamic = {}
        getattr(self, f"_page_{key}")(layout)
        layout.addStretch(1)
        previous = self.scroll.takeWidget()
        if previous:
            previous.hide()
            previous.deleteLater()
        self.scroll.setWidget(body)
        self.scroll.verticalScrollBar().setValue(self.positions.get(key, 0))
        self.refresh()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.close()
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and isinstance(self.focusWidget(), QPushButton):
            if not event.isAutoRepeat():
                self.focusWidget().click()
        else:
            super().keyPressEvent(event)

    def refresh(self):
        name = self.app.selected_name or "No wearer selected"
        metrics = self.identity.fontMetrics()
        width = 240 if all(metrics.horizontalAdvance(part) <= 133 for part in name.split()) else 133
        self.identity.setText(metrics.elidedText(name, Qt.TextElideMode.ElideRight, width))
        self.identity.setToolTip(name)
        mode = "Paused" if self.app.paused else "Head preview" if self.app.head_movement.current() else "Eyes only"
        self.mode.setText(f"{mode}  ·  {self.app.mode_label()}")
        for key, switch in self.dynamic.get("switches", {}).items():
            switch.setChecked(self.app.settings[key])
        if self.page == "dot":
            failed = any(w.capture_excluded is False for w in self.app.overlay.windows.values())
            self.dynamic["capture_warning"].setVisible(failed and self.app.settings["hide_from_capture"])
        elif self.page == "privacy":
            self._fill_diagnostics()
        elif self.page == "wearers" and self.dynamic["wearers_key"] != self._wearers_key():
            self.show_page("wearers")
        elif self.page == "shortcuts" and self.dynamic["shortcut_key"] != self._shortcut_key():
            self.show_page("shortcuts")
        elif self.page in ("general", "cameras") and self.dynamic:
            self._fill_status()

    # Pages -------------------------------------------------------------------

    def _switch(self, key, label):
        widget = Switch(self.app.settings[key], label)
        self.dynamic.setdefault("switches", {})[key] = widget
        widget.toggled.connect(lambda value: self.app.set_setting(**{key: value}))
        return widget

    def _segmented(self, key, options):
        if key in ("dot_size", "dot_opacity"):
            widget = DotOptions(key, options, self.app.settings[key])
        else:
            widget = Segmented(options, self.app.settings[key])
        widget.setAccessibleDescription({"appearance": "Appearance", "motion": "Smoothing",
                                         "dot_opacity": "Opacity", "dot_size": "Size",
                                         "dot_style": "Style"}[key] + ". Use left and right arrows.")
        widget.changed.connect(lambda value: (self.app.set_setting(**{key: value}), self._preview_update()))
        return widget

    def _preview_update(self):
        preview = self.dynamic.get("preview")
        if preview is not None:
            preview.update()

    def _page_general(self, layout):
        body = QVBoxLayout()
        body.setSpacing(4)
        self.dynamic["glasses"] = Illustration()
        self.dynamic["glasses"].setFixedHeight(122)
        body.addWidget(self.dynamic["glasses"])
        self.dynamic["state"] = Label("", size=23, display=True, wrap=True)
        self.dynamic["detail"] = Label("", role="muted", wrap=True)
        for label in self.dynamic["state"], self.dynamic["detail"]:
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            body.addWidget(label)
        action = self.dynamic["action"] = button("")
        action.clicked.connect(lambda: self.app.do(action.property("command")))
        body.addSpacing(6)
        body.addWidget(action, 0, Qt.AlignmentFlag.AlignCenter)
        layout.addLayout(body)
        login = self.dynamic["login"] = Switch(self.app.start_at_login(), "Start with Windows")
        login.toggled.connect(lambda value: (self.app.set_start_at_login(value),
                                             login.setChecked(self.app.start_at_login())))
        if not self.app.login_available():
            login.setEnabled(False)
        setup = self.dynamic["setup"] = button("Open setup")
        setup.clicked.connect(lambda: self.app.open_setup("setup"))
        fit = self.dynamic["fit"] = button("Follow dots")
        fit.clicked.connect(lambda: self.app.open_setup("screen"))
        layout.addWidget(section("On this PC", [
            setting_row("Appearance", None, self._segmented("appearance", (
                ("dark", "Dark"), ("light", "Light"), ("system", "System")))),
            setting_row("Start with Windows", "Open the cameras when you sign in." if self.app.login_available()
                        else "Unavailable in this session.", login),
            setting_row("Camera setup", "Reconnect or change the glasses.", setup),
        ]))
        layout.addWidget(section("Screen fit", [
            setting_row("Check your screen", "Check the dot or choose which screens to use. Only a passing fit is saved.",
                        fit),
        ]))

    def _page_dot(self, layout):
        preview = DotPreview(self.app.settings)
        self.dynamic["preview"] = preview
        layout.addWidget(preview)
        layout.addWidget(section("Visibility", [
            setting_row("Show gaze dot", "Hiding stops pointer actions. Pause closes the cameras.",
                        self._switch("show_dot", "Show the gaze dot")),
            setting_row("Hide dot in screen sharing", "Only in apps that honor Windows capture protection.",
                        self._switch("hide_from_capture", "Hide from screenshots")),
        ]))
        warning = self.dynamic["capture_warning"] = Label("Windows could not hide the dot. Pause before sharing.",
                                                          size=13, role="warning", wrap=True)
        layout.addWidget(warning)
        options = QHBoxLayout()
        options.setSpacing(4)
        for key, text, values in (("dot_size", "Size", ("small", "medium", "large")),
                                  ("dot_opacity", "Opacity", ("low", "medium", "high"))):
            tile = card()
            tile.setProperty("role", "tile")
            tile.layout().setContentsMargins(10, 10, 10, 6)
            tile.layout().addWidget(Label(text, size=15))
            tile.layout().addWidget(self._segmented(key, [(value, value.title()) for value in values]))
            options.addWidget(tile, 1)
        margins = layout.contentsMargins()
        available = self.minimumWidth() - self.sidebar.width() - margins.left() - margins.right()
        tile_width = max(options.itemAt(i).widget().minimumSizeHint().width() for i in range(2))
        if tile_width * 2 + options.spacing() + self.scroll.verticalScrollBar().sizeHint().width() > available:
            options.setDirection(QHBoxLayout.Direction.TopToBottom)
        layout.addLayout(options)
        controls = card()
        controls.layout().addWidget(setting_row("Style", "A larger halo means less certainty.",
                                                self._segmented("dot_style", (("ring", "Ring"), ("solid", "Solid"))),
                                                first=True))
        controls.layout().addWidget(setting_row(
            "Smoothing", "Steady for reading. Responsive for quick glances.",
            self._segmented("motion", (("steady", "Steady"), ("balanced", "Balanced"),
                                       ("responsive", "Responsive")))))
        layout.addWidget(controls)

    def _shortcut_key(self):
        return tuple(self.app.hotkey_failures()), bool(self.app.head_movement.current()), self.app.paused

    def _page_shortcuts(self, layout):
        self.dynamic["shortcut_key"] = self._shortcut_key()
        failed = self.app.hotkey_failures()
        if failed:
            retry = button("Retry", "accent")
            retry.clicked.connect(lambda: (self.app.register_shortcuts(), self.show_page("shortcuts")))
            layout.addWidget(setting_row("Shortcut unavailable", "Close the other app using it, then retry.", retry))

        def keys(action, text):
            if action in failed:
                return Label(f"{text} unavailable", size=13, role="warning")
            return Kbd(text)

        layout.addWidget(section("Tracking", [
            setting_row("Show or hide the dot", "The cameras stay on.", keys("toggle_dot", "Ctrl+Alt+G")),
            setting_row("Pause or resume", "Pause closes the cameras.", keys("pause", "Ctrl+Alt+P")),
        ]))
        note = ("Off during head preview." if self.app.head_movement.current() else "Off while paused." if self.app.paused
                else "These need a visible dot and fresh gaze. They never click.")
        jump = self._switch("jump_pointer", "Allow Jump pointer")
        layout.addWidget(section("Pointer", [
            setting_row("Adjust dot", "Look at the mouse pointer and hold still as you press.",
                        keys("fix_offset", "Ctrl+Alt+Space")),
            setting_row("Allow Jump pointer", "Move the pointer to where you look.",
                        [keys("jump_pointer", "Ctrl+Alt+J"), jump]),
        ], note=note))

    def _wearers_key(self):
        return (self.app.settings["wearer"], self.app.has_mapping(), self.app.paused,
                bool(self.app.draft), self.app.eye_mode(), getattr(self.app.controller, "fit_suspect", False))

    def _page_wearers(self, layout):
        self.dynamic["wearers_key"] = self._wearers_key()
        add = button("Add wearer", "accent", "plus")
        add.clicked.connect(lambda: self.app.open_setup("setup", new_wearer=True))
        heading = QHBoxLayout()
        heading.addWidget(Label("Each person has a separate screen fit and dot adjustment.", role="muted", wrap=True), 1)
        heading.addWidget(add)
        layout.addLayout(heading)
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
        for index, wearer in enumerate(sorted(wearers, key=lambda w: w.id != current)):
            controls = []
            detail = "Screen fit saved" if wearer.has_mapping else "Needs screen setup"
            if wearer.id == current:
                controls.append(Badge("Selected", "info"))
                if self.app.draft:
                    detail = "Kept until new setup finishes"
                elif self.app.paused:
                    detail = "Tracking paused"
                elif self.app.has_mapping():
                    detail = f"{self.app.coverage() or 'Screen fit in use'} · {self.app.mode_label()}"
                elif wearer.has_mapping:
                    detail = "Saved fit not in use"
            else:
                use = button("Use")
                use.setAccessibleName(f"Use {wearer.name}")
                use.clicked.connect(lambda _=False, w=wearer.id: (self.app.use_wearer(w), self.show_page("wearers")))
                controls.append(use)
            delete = button("", "ghost", "trash")
            delete.setToolTip(f"Delete {wearer.name}")
            delete.setAccessibleName(f"Delete {wearer.name}")
            delete.clicked.connect(lambda _=False, w=wearer: self._delete(w))
            controls.append(delete)
            name = self.identity.fontMetrics().elidedText(wearer.name, Qt.TextElideMode.ElideRight, 190)
            row = setting_row(name, detail, controls, first=index == 0)
            row.setToolTip(wearer.name)
            frame.layout().addWidget(row)
        layout.addWidget(frame)
        if current and not self.app.draft and not self.app.has_mapping():
            status = self.app.status()
            if status["action"]:
                fix = button(status["action_label"])
                fix.clicked.connect(lambda: self.app.do(status["action"]))
                layout.addWidget(setting_row(status["title"], status["detail"], fix))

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
        motion = self.dynamic["motion"] = button("Start preview", "accent")
        motion.clicked.connect(lambda: self.app.head_movement.stop() if motion.property("stopping") else self.app.head_movement.start())
        align = self.dynamic["realign"] = button("Try again", "accent")
        align.clicked.connect(self.app.head_movement.realign)
        panel = card()
        body = QVBoxLayout()
        body.setContentsMargins(16, 12, 16, 12)
        body.setSpacing(8)
        top = QHBoxLayout()
        top.addWidget(Label("Head movement", size=16, weight=QFont.Weight.DemiBold))
        top.addWidget(Badge("Preview", "neutral"))
        top.addStretch(1)
        body.addLayout(top)
        self.dynamic["hint"] = Label("", size=13, role="muted", wrap=True)
        body.addWidget(self.dynamic["hint"])
        actions = QHBoxLayout()
        actions.addWidget(align)
        actions.addWidget(motion)
        recover = self.dynamic["recover"] = button("", "accent")
        recover.clicked.connect(lambda: self.app.do(recover.property("command")))
        actions.addWidget(recover)
        actions.addStretch(1)
        body.addLayout(actions)
        panel.layout().addLayout(body)
        layout.addWidget(panel)
        table = card()
        self.dynamic["cameras"] = {}
        for index, role in enumerate(("left_eye", "right_eye", "world")):
            badge = Badge("", "neutral")
            device = Label("", size=13, role="muted", wrap=True)
            name = {"left_eye": "Left eye", "right_eye": "Right eye", "world": "Front camera"}[role]
            row = setting_row(name, None, [device, badge], first=index == 0)
            self.dynamic["cameras"][role] = (device, badge)
            table.layout().addWidget(row)
        layout.addWidget(table)
        fit, match = button("Check eye views"), button("Match eyes")
        self.dynamic["eye_actions"] = fit, match
        fit.clicked.connect(lambda: self.app.open_setup("fit"))
        match.clicked.connect(lambda: self.app.open_setup("match"))
        mode = self.dynamic["mode"] = QComboBox()
        mode.setFont(theme.font(14))
        mode.setAccessibleName("Eye camera mode")
        mode.addItem("Wide · 640 × 480 · 30 Hz", "detail")
        mode.addItem("Fast · 320 × 240 · up to 120 Hz", "fast")
        mode.setCurrentIndex(0 if self.app.eye_mode() == "detail" else 1)
        mode.setEnabled(self.app.camera_settings is not None)

        def select_mode(index):
            self.app.set_eye_mode(mode.itemData(index))
            mode.blockSignals(True)
            mode.setCurrentIndex(mode.findData(self.app.eye_mode()))
            mode.blockSignals(False)

        mode.activated.connect(select_mode)
        table.layout().addWidget(setting_row("Eye cameras", None, [fit, match]))
        table.layout().addWidget(setting_row("Camera mode", "Changing mode restarts the cameras. Fast crops "
                                             "the image and may need a new screen fit.", mode))
        self.dynamic["refit"] = button("Set up this mode")
        self.dynamic["refit"].clicked.connect(lambda: self.app.open_setup("screen"))
        layout.addWidget(self.dynamic["refit"], 0, Qt.AlignmentFlag.AlignLeft)

    def _page_privacy(self, layout):
        summary = self.dynamic["summary"] = Label("", size=14, wrap=True)
        layout.addWidget(summary)
        grid_card = card()
        self.dynamic["accuracy"] = Label("", size=14, weight=QFont.Weight.DemiBold)
        layout.addWidget(setting_row("Last screen check", "Distance from the check dots at setup, not live accuracy.",
                                     self.dynamic["accuracy"], first=True))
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
        layout.addWidget(Label("Camera images stay in memory. The report contains status and measurements, "
                               "not images, names or device IDs.", size=13, role="muted", wrap=True))

    # Live values -------------------------------------------------------------

    def _fill_status(self):
        status = self.app.status()
        if "motion" in self.dynamic:
            self._fill_motion(status)
        if "glasses" in self.dynamic:
            self.dynamic["glasses"].set_signal(status["color"])
            self.dynamic["setup"].setEnabled(not self.app.head_movement.current())
            self.dynamic["login"].setChecked(self.app.start_at_login())
            self.dynamic["state"].setText(status["title"])
            detail = status["detail"]
            if status["title"] == "Tracking" and self.app.settings["show_dot"]:
                detail += " · Keep your head still."
            self.dynamic["detail"].setText(detail)
            action = self.dynamic["action"]
            command = status["action"] or ("stop_motion" if self.app.head_movement.current() else "pause")
            action.setProperty("command", command)
            action.setText(status["action_label"] or ("Use eyes only" if self.app.head_movement.current() else "Pause tracking"))
            action.setVisible(not self.app.stage.active)
            self.dynamic["fit"].setEnabled(not self.app.paused and not self.app.setup_needed and
                                           not self.app.head_movement.current() and self.app.assignment_confirmed())
        for role, (device, badge) in self.dynamic.get("cameras", {}).items():
            text, status, color = self.app.camera_row(role)
            device.setToolTip(text)
            device.setText(text.partition(" · ")[2])
            badge.set(status, color)

    def _fill_motion(self, status):
        app = self.app
        motion = app.head_movement.current()
        start, retry, recover = (self.dynamic[key] for key in ("motion", "realign", "recover"))
        mode = self.dynamic["mode"]
        enabled = (not motion and not app.paused and app.camera_settings and not app.setup_needed
                   and app.controller.connection_state == "connected" and app.setup_window is None)
        mode.setEnabled(bool(enabled))
        with QSignalBlocker(mode):
            mode.setCurrentIndex(mode.findData(app.eye_mode()))
        for control in self.dynamic["eye_actions"]:
            control.setEnabled(bool(enabled))
        command = None
        if motion:
            hint = app.head_movement.problem() or ("Checking the main screen…" if app.head_movement.alignment else
                                            "Main screen only. Pointer actions are off. Keep all four edges in view.")
        elif status["action"]:
            hint = status["detail"]
            command = status["action"], status["action_label"]
        elif app.camera_row("world")[1] == "Not found":
            hint = "The front camera is missing from this setup. Connect all three cameras first."
            command = "setup", "Open setup"
        elif not app.settings["show_dot"]:
            hint = "Show the gaze dot before starting a preview."
            command = "toggle_dot", "Show gaze dot"
        elif app.setup_window:
            hint = "Finish setup before starting a preview."
        else:
            hint = ("Opens the front camera for this session. Face the whole main screen and follow the dot. "
                    "Pointer actions stay off.")
        self.dynamic["hint"].setText(hint)
        refit = self.dynamic["refit"]
        other_mode = status["action"] == "restore_mode"
        coverage = app.coverage()
        refit.setVisible(bool(enabled and (other_mode or coverage)))
        refit.setText(f"{coverage} · Change screens" if coverage else "Set up this mode")
        recover.setVisible(bool(command))
        if command:
            recover.setProperty("command", command[0])
            recover.setText(command[1])
        retry.setVisible(bool(motion and not app.head_movement.alignment))
        retry.setEnabled(not (motion and motion.error and motion.thread.is_alive()))
        retry.setText("Try again" if app.head_movement.problem() else "Check again")
        start.setVisible(not command)
        start.setEnabled(bool(motion or enabled and app.has_mapping()))
        start.setText("Use eyes only" if motion else "Start preview")
        start.setProperty("stopping", bool(motion))
        kind = "normal" if motion else "accent"
        if start.property("kind") != kind:
            start.setProperty("kind", kind)
            start.style().unpolish(start)
            start.style().polish(start)

    def _fill_diagnostics(self):
        error = self.app.fit_error()
        self.dynamic["accuracy"].setText(f"{error:.1f} px" if error is not None else "Unavailable")
        grid = self.dynamic.get("diag")
        if grid is None:
            return
        self.dynamic["summary"].setText(f"Gaze dot: {self.app.dot_summary()}\n{self.app.status()['detail']}")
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
        self.dynamic["copied"].setText("Copied without images or names.")
