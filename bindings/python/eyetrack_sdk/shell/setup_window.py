"""Setup window: first run, Check fit, Match eyes and Fit to screen.

The flow logic is onboarding.SetupFlow; this window only shows it. Pages are
built once and updated in place each tick, so nothing flickers.
"""
from __future__ import annotations

import math
import time

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLineEdit, QPushButton, QScrollArea,
                               QStackedWidget, QVBoxLayout, QWidget)

from ..onboarding import EYE_ROLES, STEP_NAMES, STEPS, TOO_MANY_PAIRS, SetupFlow
from . import theme
from .eye_view import EyeViewWidget
from .widgets import Badge, Icon, Label, Meter, button, card, draw_icon

SIDE_LABEL = {"left_eye": "Left eye", "right_eye": "Right eye"}


class StepBar(QFrame):
    def __init__(self, steps):
        super().__init__()
        self.setProperty("role", "steps")
        self.steps, self.current = steps, 0
        self.setAccessibleName(STEP_NAMES[steps[0]])
        self.setFixedHeight(56)
        self.setFont(theme.font(14))

    def set_current(self, index):
        if index != self.current:
            self.current = index
            self.setAccessibleName(f"Step {index + 1} of {len(self.steps)}: {STEP_NAMES[self.steps[index]]}")
            self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        p = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        x = 28
        width = (self.width() - 56) / len(self.steps)
        for index, step in enumerate(self.steps):
            name = STEP_NAMES[step]
            current, done = index == self.current, index < self.current
            painter.setPen(QPen(QColor(p.accent if current else p.success if done else p.border), 3))
            painter.drawLine(QPointF(x, 53), QPointF(x + width - 6, 53))
            centre = QPointF(x + 9, 28)
            painter.setPen(Qt.PenStyle.NoPen)
            if done:
                draw_icon(painter, "check", QRectF(x, 19, 18, 18), p.success, 2)
            else:
                painter.setPen(QColor(p.text if current else p.muted))
                painter.setFont(theme.font(13, QFont.Weight.DemiBold))
                painter.drawText(QRectF(centre.x() - 9, centre.y() - 9, 18, 18), Qt.AlignmentFlag.AlignCenter,
                                 f"{index + 1:02}")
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
    heading = Label("", size=26, weight=QFont.Weight.DemiBold, display=True, wrap=True)
    lead = Label("", size=15, role="muted", wrap=True)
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
            self.view.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self.view.setAccessibleDescription("Use the arrows to aim at the pupil, then press Enter.")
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
        self.resize(min(820, area.width() - 32), min(562, area.height() - 60))
        self._session = None
        self._recovery = None
        self._success_since = None
        self._ready_layout = None
        self._waiting_since = None
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.steps = StepBar(STEPS)
        self.steps.setVisible(mode == "setup")
        root.addWidget(self.steps)
        self.stack = QStackedWidget()
        self.scroll = QScrollArea()
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(self.stack)
        root.addWidget(self.scroll, 1)
        self.pages = {}
        for step in STEPS:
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
        self.next.setMinimumWidth(132)
        self.countdown = Meter(0, "accent")
        self.countdown.setVisible(False)
        root.addWidget(self.countdown)
        bar.addWidget(self.note, 1)
        for widget in (self.back, self.next):
            widget.setStyleSheet("min-height: 28px;")
            bar.addWidget(widget)
        root.addWidget(footer)
        self.back.clicked.connect(self._back)
        self.next.clicked.connect(self._next)
        self._shown_step = None
        self.tick(time.monotonic_ns())

    # Pages ---------------------------------------------------------------

    def _build_connect(self):
        page, layout, heading, lead = _page()
        heading.setText("Put on your glasses")
        lead.setText("Sit about an arm’s length from the screen. Start opens the two eye cameras.")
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
        layout.addSpacing(12)
        layout.addWidget(Label("Your name  ·  Optional", size=14, weight=QFont.Weight.DemiBold))
        name = QLineEdit(self.flow.name)
        name.setPlaceholderText(self.flow.default_name)
        name.setAccessibleName("Wearer name")
        name.setFont(theme.font(14))
        name.setMaxLength(40)
        name.setFixedWidth(360)
        name.textChanged.connect(self.flow.set_name)
        name.setMinimumHeight(38)
        layout.addWidget(name)
        help_text = Label("Your fit stays on this PC. No video is saved.",
                          size=13, role="muted", wrap=True)
        name_error = Label("", size=13, role="error", wrap=True)
        layout.addWidget(help_text)
        layout.addWidget(name_error)
        plan = Label("", size=14, wrap=True)
        layout.addWidget(plan)
        layout.addStretch(1)
        if self.env.login_available():
            login = ("EyeTrack opens the cameras at sign-in." if self.env.start_at_login() else
                     "EyeTrack won’t start when you sign in.")
            layout.addWidget(Label(f"{login} Change this in Settings → General.", size=13, role="muted", wrap=True))
        return {"page": page, "heading": heading, "lead": lead, "status": status, "mark": mark,
                "retry": retry, "hint": hint,
                "name": name, "name_error": name_error, "plan": plan}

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
            if meta:
                cards[role].view.clicked.connect(self._pupil_clicked)
        layout.addLayout(grid, 1)
        return cards

    def _build_match(self):
        page, layout, heading, lead = _page()
        cards = self._eye_pair(layout, meta=False)
        for number, (role, panel) in enumerate(cards.items(), 1):
            panel.choose = button(f"Choose picture {number}")
            panel.choose.setStyleSheet("min-height: 30px;")
            panel.choose.setAccessibleName(f"Picture {number} is my left eye")
            panel.choose.clicked.connect(lambda _=False, selected=role: self._choose(selected))
            panel.view.setCursor(Qt.CursorShape.PointingHandCursor)
            panel.view.clicked.connect(lambda *_, selected=role: self._choose(selected))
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
        lead.setText("Sit about an arm’s length away. Keep your head still, even after setup.")
        tips = card()
        for index, (icon_name, text) in enumerate((
                ("eye", "Move only your eyes. Look at each dot until it fills."),
                ("target", "The last dots check how close the fit is."),
                ("person", "If it pauses, press Space to continue. Esc stops the fit."))):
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
        layout.addWidget(Label("For controls, reopen EyeTrack or click the eye near the clock.", size=15, wrap=True))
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
        if (flow.step in ("fit", "screen") and flow.screen_phase != "running"
                and controller.connection_state == "connected" and not self.env.assignment_confirmed()):
            flow.recover_identity()
        if interrupted:
            self._success_since = None
            if flow.successful:
                self.close()
                return
        try:
            flow.tick(now_ns)
        except (ValueError, RuntimeError, OSError) as error:
            flow.matcher.reset()
            flow.error = str(error)
        if (flow.step == "fit" and flow.mode != "fit" and self.env.assignment_confirmed()
                and self.env.fit_suspect()):
            flow.ready_since = None
            flow.mode, flow.steps, flow.step = "screen", ("screen",), "screen"
        if (flow.mode == "match" and flow.step == "fit" and self._shown_step == "match"
                and self.env.saved_mode()):
            self.close()
            self.env.open_flyout()
            return
        if flow.finished:
            self.close()
            return
        if flow.step != self._shown_step:
            if self._shown_step in ("match", "fit"):
                for panel in self.pages[self._shown_step]["cards"].values():
                    panel.view.set_view(None)
            self._shown_step = flow.step
            self.stack.setCurrentWidget(self.pages[flow.step]["page"])
            self.scroll.verticalScrollBar().setValue(0)
            if flow.step == "connect":
                self.pages["connect"]["name"].setFocus()
            elif flow.step == "fit":
                flow.fit_status = flow.fit.status(now_ns)
            if flow.step != "screen" and not self.isVisible() and self.env.setup_window is self:
                self.show()
        self.steps.setVisible(flow.mode == "setup")
        self.steps.set_current(STEPS.index(flow.step))
        self._recovery = None
        getattr(self, f"_show_{flow.step}")(now_ns)
        self.countdown.setVisible(flow.ready_since is not None)
        if self.env.views_ready() or interrupted or self._session is None or flow.step not in ("match", "fit", "screen"):
            self._waiting_since = None
        elif self._waiting_since is None:
            self._waiting_since = now_ns
        if flow.step in ("match", "fit", "screen") and flow.screen_phase != "running":
            if self.env.paused:
                self._recovery = "resume"
                self._footer("Tracking is paused", next_text="Resume tracking")
            elif controller.connection_state == "error":
                self._recovery = "reconnect"
                self._footer("Check the cable and close other camera apps. We’ll retry automatically.",
                             next_text="Reconnect now")
            elif self._waiting_since and now_ns - self._waiting_since >= 4_000_000_000:
                self._recovery = "reconnect"
                self._footer("Check both USB plugs, then reconnect.", next_text="Reconnect now")
        if self._recovery:
            page = self.pages[flow.step]
            page["heading"].setText("Tracking paused" if self.env.paused else "Check the eye cameras")
            error = (controller.state.get("connection") or {}).get("error") or ""
            detail = ("Another app is using a camera." if "in use" in error.lower() else
                      "We need two live pictures. One or both cameras aren’t sending images.")
            page["lead"].setText("Resume when you’re ready." if self.env.paused else detail)

    def _footer(self, note, *, back=True, next_text="Continue", enabled=True):
        self.note.setText(note)
        self.back.setVisible(back and self.flow.step != self.flow.steps[0] and not self.flow.return_to)
        self.next.setVisible(bool(next_text))
        self.next.setText(next_text or "")
        self.next.setEnabled(enabled)

    def _show_connect(self, _now):
        page, plan = self.pages["connect"], self.flow.plan
        p = theme.current()
        count = self.env.display_count()
        active = self.env.controller.connection_state == "connected"
        page["heading"].setText("Put on your glasses" if plan and plan.found else "Connect your glasses")
        page["lead"].setText("The eye cameras are already on. Start checks your setup." if active else
                             "Sit about an arm’s length from the screen. Start opens the two eye cameras."
                             if plan and plan.found else "EyeTrack checks for the cameras without opening them.")
        page["retry"].setVisible(plan is not None and not plan.found)
        if plan is None:
            title, hint = "Looking for glasses…", "Plug the glasses into a USB port on this PC."
            page["mark"].set("camera", p.muted)
        elif not plan.found:
            if self.env.scan_problem:
                title, hint = "Can’t check the cameras", self.env.scan_problem
            elif plan.problem == TOO_MANY_PAIRS:
                title, hint = "Which cameras are yours?", "Unplug the extra cameras. Leave only the glasses connected."
            elif plan.detected:
                title = "One camera found" if plan.detected == 1 else "No matching pair yet"
                hint = "We need two matching eye cameras. Check both USB plugs on the glasses."
            else:
                title, hint = "No glasses found yet", "Plug the glasses into a USB port on this PC."
            page["mark"].set("camera", p.warning)
        else:
            title = "Both eye cameras found" if plan.from_profile else "Two matching cameras found"
            pair = ", ".join(dict.fromkeys(camera.name for camera in plan.eyes))
            hint = ("The front camera is available again. It stays off during setup." if plan.scene_changed else
                    "The front camera stays off during setup." if plan.from_profile else
                    f"{pair}  ·  If you’re unsure, unplug the glasses and check that this pair goes away.")
            page["mark"].set("check", p.success)
        page["status"].setText(title)
        page["hint"].setText(hint)
        page["name_error"].setText(self.flow.name_error or self.flow.error or self.env.profile_problem or "")
        reuse = (plan and plan.from_profile and self.env.has_mapping() and not self.env._adding_wearer
                 and not self.flow.name_error)
        next_step = ("We’ll check both eyes." if self.env.assignment_confirmed() else
                     "First, show us which picture is your left eye.")
        page["plan"].setText(f"{next_step} When both eyes are clear, the dots start after a countdown."
                             if plan and plan.found and not reuse and self.flow.auto_start else "")
        note = ("Checking automatically…" if not plan or not plan.found else
                "Connect a screen to continue" if not count else
                "We’ll check your saved fit" if reuse else self._duration())
        self._footer(note, back=False, next_text="Start", enabled=self.flow.can_continue and count > 0)

    def _views(self, cards, *, fit=None, match_done=False):
        for role, card_widget in cards.items():
            view = self.env.view(role)
            label = SIDE_LABEL[role] if (self.flow.step != "match" or match_done) else (
                "Picture 1" if role == "left_eye" else "Picture 2")
            if fit is None:
                card_widget.view.set_view(view, label=label, tag_check=match_done)
                continue
            status = fit["eyes"][role]
            card_widget.view.set_view(view, box=status["box"],
                                      lid=status["label"] == "Pupil behind the lower lid", label=label)
            card_widget.badge.set(status["label"], status["color"])
            card_widget.meter.set(status["meter"], status["color"])
            card_widget.arrow.set(status["guide"][0], theme.current().muted)
            card_widget.guide.setText(status["guide"][1])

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
        else:
            page["heading"].setText("Close your left eye")
            page["lead"].setText("Choose the picture that closes. Can’t wink? Cover the camera under your left eye.")
        self._views(page["cards"], match_done=done)
        manual = flow.match_phase == "waiting" and all(panel.view.view is not None for panel in page["cards"].values())
        for panel in page["cards"].values():
            panel.choose.setVisible(not done)
            panel.choose.setEnabled(manual)
        page["message"].setText(flow.error or "")
        self._footer("Eyes matched" if done else "Click a picture or press 1 or 2" if manual else
                     "Waiting for both pictures…", next_text=None, enabled=False,
                     back=flow.mode == "setup" and not done and flow.match_phase != "swapping")

    def _can_start(self):
        return (self.env.assignment_confirmed() and self.env.views_ready() and
                self.env.controller.state.get("readiness", {}).get("can_calibrate", False))

    def _show_fit(self, now):
        page, flow = self.pages["fit"], self.flow
        status = flow.fit_status
        if status is None:
            return
        page["heading"].setText(status["heading"])
        page["lead"].setText(status["lead"])
        self._views(page["cards"], fit=status)
        aiming = any(panel.view.hasFocus() for panel in page["cards"].values())
        if aiming:
            flow.auto_start = False
            flow.ready_since = None
            page["lead"].setText("Use the arrow keys to aim at the dark center of your eye. Press Enter to select it.")
        ready = status["steady"] and self.env.views_ready()
        if flow.mode != "fit" and not self.env.has_mapping():
            ready = ready and self._can_start()
            layout = self.env.controller.displays
            counting = (status["both_visible"] and self._can_start() and flow.auto_start and
                        self.isActiveWindow() and not self.isMinimized())
            if not counting or self._ready_layout != layout:
                flow.ready_since = None
            self._ready_layout = layout
            if (ready or counting) and not aiming:
                page["heading"].setText("Next, follow the dots" if flow.mode == "setup" else
                                        "New camera match, new screen fit")
                page["lead"].setText("Keep your head still. Follow the dots across all screens. Esc stops the fit."
                                     if self.env.display_count() > 1 else
                                     "Keep your head still. Look at each dot until it fills. Esc stops the fit.")
                if counting:
                    if flow.ready_since is None:
                        flow.ready_since = now
                    elapsed = now - flow.ready_since
                    self.countdown.set(elapsed / flow.COUNTDOWN_NS, "accent")
                    remaining = math.ceil((flow.COUNTDOWN_NS - elapsed) / 1e9)
                    if remaining <= 0 and ready:
                        self._begin_fit()
                        return
                    self._footer(f"Starting in {max(1, remaining)} s   ·   {self._duration()}", next_text="Not yet")
                    return
            self._footer(self._duration() if ready else "Waiting for two steady pupils",
                         enabled=ready, next_text="Start screen fit" if not flow.auto_start or ready else None)
        else:
            self._footer("Fit checked" if ready else "Waiting for two steady pupils",
                         enabled=ready, next_text="Done")
            if ready and flow.mode == "setup" and self.env.has_mapping():
                flow.successful = True
                self.env.finish()

    def _duration(self):
        count = self.env.display_count()
        if not count:
            return "Connect a screen to continue"
        if count == 1:
            if self.env.fit_suspect() and not self.env.controller._full_retry:
                return "1 screen  ·  Up to 10 dots  ·  about 20–40 seconds"
            return "1 screen  ·  10 dots  ·  about 40 seconds"
        return f"{count} screens  ·  {count * 10 + 1} dots  ·  about {count * 35 + 8} seconds"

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
            reason = flow.screen_message or "The fit did not pass. Try again."
            if self.env.assignment_confirmed() and reason == "The eye cameras stopped. Start again when they are back.":
                reason = "Both cameras are back. Try again to restart the dots from the beginning."
            page["message"].setText(reason.replace(" A more detailed fit may help.", " Keep your head still and retry."))
        elif flow.screen_phase == "passed":
            page["heading"].setText("The dot is fitted to your screen")
            page["message"].setText("")
            self._success(now=_now)
            return
        else:
            page["heading"].setText("Fit the dot to your screen")
            reason = ("Your glasses may have moved. Check the fit again before using the dot."
                      if self.env.fit_suspect() else
                      "Your saved fit doesn’t match this setup. Check the dot again."
                      if not self.env.has_mapping() else "")
            page["message"].setText(reason)
        page["lead"].setText("Sit about an arm’s length away. Keep your head still, even after setup.")
        ready = self._can_start()
        self._footer(self._duration() if ready else "Look straight ahead so both cameras can see your eyes.",
                     next_text="Try again" if flow.screen_phase == "failed" else "Start",
                     enabled=ready, back=flow.mode == "setup")

    def _show_done(self, _now):
        page = self.pages["done"]
        if not self.isVisible():
            self.show()
            self.raise_()
            self.activateWindow()
        page["heading"].setText("Screen fit complete")
        page["lead"].setText("Keep your head still and look around to try the dot." if self.env.settings["show_dot"]
                             else "The dot is hidden. Turn it on in EyeTrack when you’re ready.")
        self._success(_now)

    def _success(self, now):
        self.flow.successful = True
        if "could not be saved" in (self.env.controller.notice or ""):
            self._footer("Fit not saved. Check folder permissions.", back=False, next_text="Close")
            return
        self._success_since = self._success_since or now
        self._footer("EyeTrack stays on when this window closes.", back=False, next_text="Close")
        if now - self._success_since >= 2_500_000_000:
            self.env.finish()

    # Actions -------------------------------------------------------------

    def _begin_fit(self):
        flow = self.flow
        flow.ready_since = None
        flow.proceed(steady=True)
        if flow.step == "screen":
            flow.start_screen_fit()
            self._show_screen(time.monotonic_ns())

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
            elif flow.step == "fit" and flow.ready_since is not None:
                flow.auto_start = False
                flow.ready_since = None
            elif flow.step == "fit" and flow.mode != "fit":
                if self.env.has_mapping():
                    self.env.finish()
                    return
                if self._can_start():
                    self._begin_fit()
            else:
                flow.proceed(steady=True)
        except (ValueError, RuntimeError, OSError) as error:
            flow.error = str(error)
        self.tick(time.monotonic_ns())

    def _back(self):
        self.flow.error = None
        self.flow.back()
        if self.flow.step == "connect" and not self.env.has_mapping():
            self.env.suspend_setup()
        self.tick(time.monotonic_ns())

    def _choose(self, role):
        panel = self.pages["match"]["cards"][role]
        if (self._session != self.env.controller.runtime_id or not panel.choose.isVisible() or
                not panel.choose.isEnabled() or panel.view.view is None):
            return
        try:
            now = time.monotonic_ns()
            views = {side: self.env.view(side) for side in EYE_ROLES}
            lost = self.flow.matcher.closed_eye(now)
            if not all(views.values()) or views[role].generation != panel.view.view.generation:
                self.flow.error = "Wait for two live pictures, then choose again."
            elif views[role].pupil or lost and role != lost:
                self.flow.error = "That eye still looks open. Keep your left eye closed or its camera covered as you choose."
            else:
                self.flow.match_left(role, now)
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
        elif (self.flow.step == "match" and not event.isAutoRepeat() and
              event.key() in (Qt.Key.Key_1, Qt.Key.Key_2)):
            self._choose("left_eye" if event.key() == Qt.Key.Key_1 else "right_eye")
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not event.isAutoRepeat():
            focused = self.focusWidget()
            if isinstance(focused, QPushButton):
                focused.click()
            else:
                self._next()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        super().closeEvent(event)
        self.closed.emit()
