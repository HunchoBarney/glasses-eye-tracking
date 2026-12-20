"""Setup window: first run, Check fit, Match eyes and Fit to screen.

The flow logic is onboarding.SetupFlow; this window only shows it. Pages are
built once and updated in place each tick, so nothing flickers.
"""
from __future__ import annotations

import time

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLineEdit, QScrollArea, QStackedWidget, QVBoxLayout, QWidget

from ..onboarding import EYE_ROLES, STEP_NAMES, TOO_MANY_PAIRS, SetupFlow
from . import theme
from .eye_view import EyeViewWidget
from .widgets import Badge, Icon, Kbd, Label, Meter, Switch, button, card, draw_icon, setting_row

SIDE_LABEL = {"left_eye": "Left eye", "right_eye": "Right eye"}


class StepBar(QFrame):
    def __init__(self, steps):
        super().__init__()
        self.setProperty("role", "steps")
        self.steps, self.current = steps, 0
        self.setFixedHeight(56)
        self.setFont(theme.font(14))

    def set_current(self, index):
        if index != self.current:
            self.current = index
            self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        p = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        x = 28
        width = (self.width() - 44) / len(self.steps)
        for index, step in enumerate(self.steps):
            name = STEP_NAMES[step]
            current, done = index == self.current, index < self.current
            if current:
                tint = QColor(p.accent)
                tint.setAlphaF(0.12)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(tint)
                painter.drawRoundedRect(QRectF(x - 8, 12, width - 6, 32), 6, 6)
            centre = QPointF(x + 9, 28)
            painter.setPen(Qt.PenStyle.NoPen)
            if done:
                painter.setBrush(QColor(p.success))
                painter.drawEllipse(centre, 9, 9)
                draw_icon(painter, "check", QRectF(centre.x() - 5.5, centre.y() - 5.5, 11, 11), "#ffffff", 2)
            else:
                painter.setBrush(QColor(p.accent) if current else QColor(p.border))
                painter.drawEllipse(centre, 9, 9)
                painter.setPen(QColor(p.on_accent if current else p.muted))
                painter.setFont(theme.font(11, QFont.Weight.DemiBold))
                painter.drawText(QRectF(centre.x() - 9, centre.y() - 9, 18, 18), Qt.AlignmentFlag.AlignCenter,
                                 str(index + 1))
            painter.setFont(theme.font(14, QFont.Weight.DemiBold if current else QFont.Weight.Normal))
            painter.setPen(QColor(p.text if current or done else p.muted))
            painter.drawText(QRectF(x + 26, 12, width, 32), Qt.AlignmentFlag.AlignVCenter, name)
            x += width
        painter.end()


class DoneMark(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(40, 40)

    def paintEvent(self, _event):
        p = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        tint = QColor(p.success)
        tint.setAlphaF(0.15)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(tint)
        painter.drawEllipse(QRectF(0, 0, 40, 40))
        draw_icon(painter, "check", QRectF(11, 11, 18, 18), p.success, 2)


def _page():
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(28, 20, 28, 18)
    layout.setSpacing(6)
    heading = Label("", size=23, weight=QFont.Weight.DemiBold, display=True, wrap=True)
    lead = Label("", size=14, role="muted", wrap=True)
    layout.addWidget(heading)
    layout.addWidget(lead)
    layout.addSpacing(10)
    return page, layout, heading, lead


class EyeCard(QFrame):
    def __init__(self, role, *, meta=True):
        super().__init__()
        self.role = role
        self.setProperty("role", "card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.view = EyeViewWidget(SIDE_LABEL[role])
        layout.addWidget(self.view, 1)
        self.badge = self.meter = self.guide = self.arrow = None
        if meta:
            body = QVBoxLayout()
            body.setContentsMargins(16, 12, 16, 14)
            body.setSpacing(8)
            top = QHBoxLayout()
            top.setSpacing(12)
            self.badge = Badge("Starting", "neutral")
            self.meter = Meter(0, "neutral")
            top.addWidget(self.badge)
            top.addWidget(self.meter, 1)
            body.addLayout(top)
            guide = QHBoxLayout()
            guide.setSpacing(10)
            self.arrow = Icon("eye", 16)
            self.guide = Label("", size=13, wrap=True)
            self.guide.setMinimumHeight(36)
            self.guide.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
            guide.addWidget(self.arrow, 0, Qt.AlignmentFlag.AlignTop)
            guide.addWidget(self.guide, 1)
            body.addLayout(guide)
            layout.addLayout(body)


class SetupWindow(QWidget):
    closed = Signal()

    def __init__(self, env, *, mode="setup", name=""):
        super().__init__(None, Qt.WindowType.Window)
        self.setObjectName("window")
        self.env = env
        self.flow = SetupFlow(env, mode=mode, name=name)
        self.setWindowTitle({"setup": "EyeTrack setup", "fit": "EyeTrack · Check fit",
                             "match": "EyeTrack · Match eyes", "screen": "EyeTrack · Fit to screen"}[mode])
        self.setMinimumSize(700, 360)
        area = self.screen().availableGeometry()
        self.resize(min(820, area.width() - 32), min(580, area.height() - 60))
        self._session = None
        self._recovery = None
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.steps = StepBar(self.flow.steps) if mode == "setup" else None
        if self.steps:
            root.addWidget(self.steps)
        self.stack = QStackedWidget()
        self.scroll = QScrollArea()
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(self.stack)
        root.addWidget(self.scroll, 1)
        self.pages = {}
        for step in self.flow.steps:
            builder = getattr(self, f"_build_{step}")
            self.pages[step] = builder()
            self.stack.addWidget(self.pages[step]["page"])
        footer = QFrame()
        footer.setProperty("role", "footer")
        bar = QHBoxLayout(footer)
        bar.setContentsMargins(24, 14, 24, 14)
        bar.setSpacing(8)
        self.note = Label("", size=13, role="muted", wrap=True)
        self.back = button("Back", "ghost")
        self.next = button("Continue", "accent")
        self.next.setMinimumWidth(110)
        bar.addWidget(self.note, 1)
        for widget in (self.back, self.next):
            bar.addWidget(widget)
        root.addWidget(footer)
        self.back.clicked.connect(self._back)
        self.next.clicked.connect(self._next)
        self._shown_step = None
        self.tick(time.monotonic_ns())

    # Pages ---------------------------------------------------------------

    def _build_connect(self):
        page, layout, heading, lead = _page()
        heading.setText("Connect your glasses")
        lead.setText("Set up once on this PC. Next time, EyeTrack will use your saved screen fit.")
        found = card()
        line = QHBoxLayout()
        line.setContentsMargins(20, 20, 20, 20)
        line.setSpacing(16)
        mark = Icon("camera", 24)
        line.addWidget(mark)
        text = QVBoxLayout()
        text.setSpacing(5)
        status = Label("", size=16, weight=QFont.Weight.DemiBold, wrap=True)
        hint = Label("", size=14, role="muted", wrap=True)
        text.addWidget(status)
        text.addWidget(hint)
        line.addLayout(text, 1)
        retry = button("Scan again", None, "refresh")
        retry.clicked.connect(self._rescan)
        line.addWidget(retry)
        found.layout().addLayout(line)
        layout.addWidget(found)
        layout.addSpacing(16)
        layout.addWidget(Label("Wearer name", size=15, weight=QFont.Weight.DemiBold))
        name = QLineEdit(self.flow.name)
        name.setPlaceholderText("Name or nickname")
        name.setAccessibleName("Wearer name")
        name.setFont(theme.font(14))
        name.setMaxLength(40)
        name.setFixedWidth(360)
        name.textChanged.connect(self.flow.set_name)
        name.returnPressed.connect(self._next)
        layout.addWidget(name)
        help_text = Label("Your name, fit and offset stay on this PC. Camera images are not saved.",
                          size=13, role="muted", wrap=True)
        name_error = Label("", size=13, role="error", wrap=True)
        layout.addWidget(help_text)
        layout.addWidget(name_error)
        layout.addStretch(1)
        return {"page": page, "status": status, "mark": mark, "retry": retry, "hint": hint,
                "name": name, "name_error": name_error}

    def _rescan(self):
        self.flow.plan = self.flow._polled_ns = None
        self.tick(time.monotonic_ns())

    def _eye_pair(self, layout, meta):
        grid = QHBoxLayout()
        grid.setSpacing(20)
        cards = {}
        for role in ("left_eye", "right_eye"):
            cards[role] = EyeCard(role, meta=meta)
            grid.addWidget(cards[role], 1)
            cards[role].view.clicked.connect(self._pupil_clicked)
        layout.addLayout(grid, 1)
        return cards

    def _build_match(self):
        page, layout, heading, lead = _page()
        cards = self._eye_pair(layout, meta=False)
        for role, panel in cards.items():
            panel.choose = button("This is my left eye")
            panel.choose.clicked.connect(lambda _=False, selected=role: self._choose(selected))
            panel.layout().addWidget(panel.choose)
        message = Label("", size=13, role="error", wrap=True)
        layout.addWidget(message)
        return {"page": page, "heading": heading, "lead": lead, "cards": cards, "message": message}

    def _build_fit(self):
        page, layout, heading, lead = _page()
        cards = self._eye_pair(layout, meta=True)
        return {"page": page, "heading": heading, "lead": lead, "cards": cards}

    def _build_screen(self):
        page, layout, heading, lead = _page()
        heading.setText("Fit the dot to your screen")
        lead.setText("Keep your head still. Follow each dot until it fills. Esc stops the screen fit.")
        tips = card()
        for index, (icon_name, text) in enumerate((
                ("person", "Sit the way you usually sit, about an arm's length from the screen"),
                ("eye", "Move only your eyes. The dot follows your gaze after this"),
                ("target", "Later, look at the mouse pointer and press Ctrl+Alt+Space to line the dot up"))):
            row = QFrame()
            row.setProperty("role", "row")
            row.setProperty("first", "true" if index == 0 else "false")
            line = QHBoxLayout(row)
            line.setContentsMargins(16, 11, 16, 11)
            line.setSpacing(12)
            line.addWidget(Icon(icon_name, 16))
            line.addWidget(Label(text, size=14, wrap=True), 1)
            tips.layout().addWidget(row)
        layout.addWidget(tips)
        layout.addSpacing(12)
        message = Label("", size=14, role="warning", wrap=True)
        layout.addWidget(message)
        layout.addStretch(1)
        return {"page": page, "heading": heading, "lead": lead, "message": message}

    def _build_done(self):
        page, layout, heading, lead = _page()
        layout.insertWidget(0, DoneMark())
        layout.insertSpacing(1, 10)
        shortcuts = card()
        for index, (keys, title, detail) in enumerate((
                ("Ctrl+Alt+Space", "Fix offset", "Look at the mouse pointer and press. The dot lines up with it"),
                ("Ctrl+Alt+G", "Show or hide the dot", None),
                ("Ctrl+Alt+P", "Pause or resume tracking", None))):
            shortcuts.layout().addWidget(setting_row(title, detail, Kbd(keys), first=index == 0))
        layout.addWidget(shortcuts)
        if self.env.login_available() and not self.env.settings["login_applied"]:
            login = Switch(self.env.settings["start_at_login"], "Start with Windows")
            login.toggled.connect(lambda enabled: self.env.set_setting(start_at_login=enabled))
            layout.addWidget(setting_row("Start with Windows", "Open the cameras when you sign in", login, first=True))
        layout.addStretch(1)
        return {"page": page, "heading": heading, "lead": lead}

    # Updates -------------------------------------------------------------

    def tick(self, now_ns):
        flow = self.flow
        controller = self.env.controller
        session = controller.runtime_id
        interrupted = controller.connection_state == "error" or self.env.paused
        if self._session != session or (interrupted and self._recovery not in ("resume", "reconnect")):
            flow.reset_camera_evidence(restarting_swap=self._session != session and not interrupted)
            self._session = session
        if (flow.step == "fit" and flow.mode == "setup" and controller.connection_state == "connected"
                and not self.env.assignment_confirmed()):
            flow.proceed_from_profile()
        try:
            flow.tick(now_ns)
        except (ValueError, RuntimeError, OSError) as error:
            flow.matcher.reset()
            flow.error = str(error)
        if flow.finished:
            self.close()
            return
        if flow.step != self._shown_step:
            self._shown_step = flow.step
            self.stack.setCurrentWidget(self.pages[flow.step]["page"])
            self.scroll.verticalScrollBar().setValue(0)
            if flow.step == "connect":
                self.pages["connect"]["name"].setFocus()
        if self.steps:
            self.steps.set_current(flow.index)
        self._recovery = None
        getattr(self, f"_show_{flow.step}")(now_ns)
        if flow.step in ("match", "fit", "screen") and flow.screen_phase != "running":
            if self.env.paused:
                self._recovery = "resume"
                self._footer("Tracking is paused", next_text="Resume tracking")
            elif controller.connection_state == "error":
                self._recovery = "reconnect"
                self._footer("Camera disconnected. Check the cable and close other camera apps.",
                             next_text="Reconnect now")
            elif (flow.step != "match" and controller.connection_state == "connected"
                  and not self.env.assignment_confirmed()):
                self._recovery = "match"
                self._footer("Confirm the eye cameras first", next_text="Match eyes")
        if self._recovery and flow.step in ("fit", "match"):
            page = self.pages[flow.step]
            page["heading"].setText("Tracking paused" if self.env.paused else "Check the eye cameras")
            page["lead"].setText(self.note.text())

    def _footer(self, note, *, back=True, next_text="Continue", enabled=True):
        self.note.setText(note)
        first = self.flow.index == 0
        self.back.setVisible(back and not first)
        self.next.setText(next_text)
        self.next.setEnabled(enabled)

    def _show_connect(self, _now):
        page, plan = self.pages["connect"], self.flow.plan
        p = theme.current()
        count = self.env.display_count()
        page["retry"].setVisible(plan is not None and not plan.found)
        if plan is None:
            title, hint = "Looking for glasses…", "Plug the glasses into a USB port on this PC."
            page["mark"].set("camera", p.muted)
        elif not plan.found:
            title = plan.problem
            hint = (self.env.scan_problem or ("Unplug the extra cameras so only the glasses remain."
                    if plan.problem == TOO_MANY_PAIRS else
                    "Plug the glasses directly into a USB port on this PC. We’ll keep checking."))
            page["mark"].set("camera", p.warning)
        else:
            title = "Both eye cameras found" if plan.from_profile else "Two matching cameras found"
            screens = "1 display" if count == 1 else f"{count} displays"
            pair = ", ".join(dict.fromkeys(camera.name for camera in plan.eyes))
            hint = (f"{screens} · Put on your glasses and sit the way you normally do." if plan.from_profile
                    else f"{pair} · {screens}. Open only if these are your glasses.")
            page["mark"].set("check", p.success)
        page["status"].setText(title)
        page["hint"].setText(hint)
        page["name_error"].setText(self.flow.name_error or self.flow.error or self.env.profile_problem or "")
        note = ("Waiting for both eye cameras" if not plan or not plan.found else
                "No display found" if not count else
                "Enter a name to continue" if not self.flow.name.strip() else "Next: match your eyes")
        self._footer(note, back=False, next_text="Open cameras", enabled=self.flow.can_continue and count > 0)

    def _views(self, cards, *, fit=None, match_done=False):
        for role, card_widget in cards.items():
            view = self.env.view(role)
            label = SIDE_LABEL[role] if (self.flow.step != "match" or match_done) else (
                "Camera 1" if role == "left_eye" else "Camera 2")
            if fit is None:
                card_widget.view.set_view(view, label=label, tag_check=match_done)
                continue
            status = fit["eyes"][role]
            card_widget.view.set_view(view, box=status["box"], sectors=status["sectors"],
                                      lid=status["label"] == "Pupil behind the lower lid", label=label)
            card_widget.badge.set(status["label"], status["color"])
            card_widget.meter.set(status["meter"], status["color"])
            card_widget.arrow.set(status["guide"][0], theme.current().muted)
            guide = status["guide"][1]
            if fit["steady"] and not status["covered"]:
                guide = f"Steady view · {sum(status['sectors'])} of 8 directions checked"
            card_widget.guide.setText(guide)

    def _show_match(self, now):
        page, flow = self.pages["match"], self.flow
        done = flow.match_phase == "matched"
        if done:
            page["heading"].setText("Eyes matched")
            page["lead"].setText("Open both eyes. Check the labels below.")
        elif flow.match_phase in ("starting", "swapping"):
            page["heading"].setText("Keep both eyes open")
            page["lead"].setText("Opening the eye cameras…" if flow.match_phase == "starting" else
                                 "Got it. Switching the two cameras round…")
        elif not all(flow.matcher.seen(role, now) for role in EYE_ROLES):
            page["heading"].setText("Look straight ahead with both eyes open")
            page["lead"].setText("Wait for a green outline on both pupils. Click a pupil to correct its outline.")
        else:
            page["heading"].setText("Close your left eye for a second")
            page["lead"].setText("Keep your right eye open. No clicking needed.")
        self._views(page["cards"], match_done=done)
        manual = flow.hint_due(now) and all(panel.view.view is not None for panel in page["cards"].values())
        for panel in page["cards"].values():
            panel.choose.setVisible(manual)
        page["message"].setText(flow.error or ("Can’t wink? Cover your left eye and choose its picture."
                                               if manual else ""))
        self._footer("Matched" if done else "Waiting for a wink" if flow.match_phase == "waiting"
                     else "Connecting to the glasses", enabled=done,
                     back=flow.mode == "setup", next_text="Continue" if flow.mode == "setup" else "Done")

    def _show_fit(self, _now):
        page, flow = self.pages["fit"], self.flow
        status = flow.fit_status
        if status is None:
            return
        page["heading"].setText(status["heading"])
        page["lead"].setText(status["lead"])
        self._views(page["cards"], fit=status)
        ready = status["ready"] or status["steady"]
        if flow.mode == "setup" and not self.env.has_mapping():
            if ready:
                page["heading"].setText("Ready for screen fit")
                page["lead"].setText("Keep your head still. Follow each dot until it fills. Esc stops the screen fit.")
            self._footer(self._duration() if ready else "Waiting for two steady pupils",
                         enabled=ready, next_text="Start screen fit")
        else:
            self._footer("Fit checked" if ready else "Waiting for two steady pupils",
                         enabled=ready, next_text="Done")

    def _duration(self):
        count = self.env.display_count()
        return "About 40 seconds" if count == 1 else f"{count} displays · about {count * 35 + 8} seconds"

    def _show_screen(self, _now):
        page, flow = self.pages["screen"], self.flow
        running = flow.screen_phase == "running"
        if running and self.isVisible():
            self.hide()
        elif not running and not self.isVisible():
            self.show()
            self.raise_()
            self.activateWindow()
        if flow.screen_phase == "failed":
            page["heading"].setText("Screen fit stopped")
            page["message"].setText(flow.screen_message or "The fit did not pass. Try again.")
        elif flow.screen_phase == "passed":
            page["heading"].setText("The dot is fitted to your screen")
            page["message"].setText("")
        else:
            page["heading"].setText("Fit the dot to your screen")
            page["message"].setText("")
        passed = flow.screen_phase == "passed"
        self._footer("Screen fit complete" if passed else self._duration(),
                     next_text="Done" if passed else "Try again" if flow.screen_phase == "failed" else "Start",
                     back=flow.mode == "setup")

    def _show_done(self, _now):
        page = self.pages["done"]
        if not self.isVisible():
            self.show()
            self.raise_()
            self.activateWindow()
        page["heading"].setText("Screen fit complete")
        saved = self.env.controller.notice or ""
        page["lead"].setText("Look around to try the dot. Reopen EyeTrack or click the eye icon near the clock "
                             "for controls. Check Settings for available shortcuts.")
        self._footer("Fit not saved. Check folder permissions." if "could not be saved" in saved else
                     "EyeTrack stays in the tray", back=False, next_text="Finish")

    # Actions -------------------------------------------------------------

    def _next(self):
        flow = self.flow
        if self._recovery:
            self.env.do(self._recovery)
            return
        if flow.step == "connect" and not self.env.display_count():
            return
        if flow.step != "connect" and not self.next.isEnabled():
            return
        flow.error = None
        try:
            if flow.step == "screen" and flow.screen_phase in ("intro", "failed"):
                flow.start_screen_fit()
            elif flow.step == "fit" and flow.mode == "setup":
                flow.proceed(steady=True)
                if flow.step == "screen":
                    if self.env.has_mapping():
                        self.env.finish()
                        return
                    flow.start_screen_fit()
            else:
                flow.proceed(steady=True)
        except (ValueError, RuntimeError, OSError) as error:
            flow.error = str(error)
        self.tick(time.monotonic_ns())

    def _back(self):
        self.flow.error = None
        self.flow.back()
        self.tick(time.monotonic_ns())

    def _choose(self, role):
        panel = self.pages["match"]["cards"][role]
        if self._session != self.env.controller.runtime_id or not panel.choose.isVisible() or panel.view.view is None:
            return
        try:
            self.flow.match_left(role, time.monotonic_ns())
        except (ValueError, RuntimeError, OSError) as error:
            self.flow.error = str(error)
        self.tick(time.monotonic_ns())

    def _pupil_clicked(self, view, x, y):
        if self._session != self.env.controller.runtime_id:
            return
        try:
            self.env.select_pupil(view, x, y)
            self.flow.reset_camera_evidence()
            self.flow.error = None
        except (ValueError, RuntimeError) as error:
            self.env.notify("Pupil not changed", str(error), kind="warning")

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.close()
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not event.isAutoRepeat():
            self._next()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        super().closeEvent(event)
        self.closed.emit()
