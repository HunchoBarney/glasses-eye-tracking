"""Setup window: first run, Check fit, Match eyes and Fit to screen.

The flow logic is onboarding.SetupFlow; this window only shows it. Pages are
built once and updated in place each tick, so nothing flickers.
"""
from __future__ import annotations

import math
import time

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLineEdit, QPushButton, QScrollArea,
                               QStackedWidget, QVBoxLayout, QWidget)

from ..errors import FaultCode
from ..onboarding import EYE_ROLES, STEPS, TOO_MANY_PAIRS, SetupFlow
from . import theme
from .eye_view import EyeViewWidget
from .instrument import Illustration
from .widgets import Icon, Label, Segmented, Wordmark, button, card, matrix

# How long to wait for two live pictures before offering a reconnect.
NO_PICTURES_NS = 4_000_000_000
SIDE_LABEL = {"left_eye": "Left eye", "right_eye": "Right eye"}
CAMERA_PROBLEMS = {
    FaultCode.CAMERA_BUSY: "Another app is using a camera.",
    FaultCode.CAMERA_DENIED: "Windows is blocking the cameras. Turn on camera access for desktop apps in "
                             "Windows settings.",
}


class Pages(QStackedWidget):
    def minimumSizeHint(self):
        return self.currentWidget().minimumSizeHint() if self.currentWidget() else super().minimumSizeHint()

    def heightForWidth(self, width):
        return self.currentWidget().heightForWidth(width) if self.currentWidget() else -1


class Countdown(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(48, 48)
        self.progress = 0
        self.remaining = 3

    def paintEvent(self, _event):
        p = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        for index in range(24):
            angle = math.tau * index / 24
            painter.setBrush(QColor(theme.SIGNAL if index < self.progress * 24 else p.border))
            painter.drawEllipse(QPointF(24 + 21 * math.sin(angle), 24 - 21 * math.cos(angle)), 2, 2)
        matrix(painter, str(self.remaining), QPointF(24, 24), 2.8, p.text)


def _page(subject=None):
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(24, 4, 24, 0)
    layout.setSpacing(8)
    if subject:
        layout.addWidget(Illustration(subject), 1)
        layout.addSpacing(4)
    heading = Label("", size=32, display=True, wrap=True)
    lead = Label("", size=16, role="muted", wrap=True)
    for label in heading, lead:
        if subject:
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(label)
    return page, layout, heading, lead


class EyeCard(QFrame):
    def __init__(self, role, *, meta=True):
        super().__init__()
        layout = QVBoxLayout(self)
        self.setProperty("role", "tile")
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        self.view = EyeViewWidget(SIDE_LABEL[role])
        layout.addWidget(self.view, 1)
        if meta:
            self.view.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self.view.setAccessibleDescription("Use the arrows to aim at the pupil, then press Enter.")
            guide = QHBoxLayout()
            guide.setContentsMargins(0, 0, 0, 0)
            guide.setSpacing(8)
            self.arrow = Icon("eye", 18)
            self.guide = Label("", size=14, wrap=True)
            self.guide.setMinimumHeight(34)
            guide.addStretch()
            guide.addWidget(self.arrow)
            guide.addWidget(self.guide)
            guide.addStretch()
            layout.addLayout(guide)


class SetupWindow(QWidget):
    closed = Signal()

    def __init__(self, env, *, mode="setup", name="", automatic=False, saved_fit=False):
        super().__init__(None, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setObjectName("window")
        self.env = env
        self.automatic = automatic
        self.saved_fit = saved_fit
        self.reviewing = False
        self.checking = False
        self._layout = env.controller.displays
        self._scope_chosen = False
        self._can_reuse = self._can_check = False
        self._plan_key = self._plan = self._plan_error = None
        self.flow = SetupFlow(env, mode=mode, name=name)
        self._original_name = name
        self._login_enabled = env.login_available() and env.start_at_login()
        self.setWindowTitle({"setup": "EyeTrack setup", "fit": "EyeTrack · Check fit",
                             "match": "EyeTrack · Match eyes", "screen": "EyeTrack · Fit to screen"}[mode])
        self.setMinimumSize(544, 360)
        area = self.screen().availableGeometry()
        self.resize(min(704, area.width() - 32), min(544, area.height() - 60))
        self._session = None
        self._recovery = None
        self._success_since = None
        self._waiting_since = None
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        top = self.top = QHBoxLayout()
        top.setContentsMargins(26, 14, 20, 8)
        top.addWidget(Wordmark())
        top.addStretch()
        self.back = button("Back", "ghost", "left")
        top.addWidget(self.back)
        self.review = button("Eye views", "ghost", "eye")
        self.review.clicked.connect(self._toggle_views)
        top.addWidget(self.review)
        self.rename = button("Add name", "ghost", "person")
        self.rename.setAccessibleName("Add an optional wearer name")
        self.rename.clicked.connect(self._edit_name)
        top.addWidget(self.rename)
        root.addLayout(top)
        self.stack = Pages()
        self.scroll = QScrollArea()
        self.scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(self.stack)
        root.addWidget(self.scroll, 1)
        self.pages = {}
        for step in STEPS:
            builder = getattr(self, f"_build_{step}")
            self.pages[step] = builder()
            self.stack.addWidget(self.pages[step]["page"])
        self.footer = QVBoxLayout()
        self.footer.setContentsMargins(26, 18, 26, 22)
        self.footer.setSpacing(12)
        options = self.options = QHBoxLayout()
        options.addStretch()
        self.scope = Segmented((("main", "Main screen"), ("all", "All screens")), env.controller.fit_scope)
        self.method = Segmented((("check", "Quick check"), ("full", "Full fit")), "check")
        self.restore = Segmented((("saved", "Saved fit"), ("full", "Full fit")), "saved")
        for picker, label in ((self.scope, "Screens for your dot"), (self.method, "Check or replace the fit"),
                              (self.restore, "Use your saved fit or follow dots again")):
            picker.setAccessibleDescription(f"{label}. Use left and right arrows.")
            picker.changed.connect(self._option_changed)
            options.addWidget(picker, 0, Qt.AlignmentFlag.AlignCenter)
        options.addStretch()
        self.footer.addLayout(options)
        self.note = Label("", size=13, role="muted", wrap=True)
        self.note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.next = button("Continue", "accent")
        self.next.setStyleSheet("min-height: 34px; border-radius: 24px; padding: 5px 26px;")
        self.next.setMinimumWidth(166)
        action_font = theme.font(14, QFont.Weight.DemiBold)
        action_font.setCapitalization(QFont.Capitalization.AllUppercase)
        action_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.2)
        self.next.setFont(action_font)
        action = QHBoxLayout()
        action.setSpacing(12)
        self.countdown = Countdown()
        self.starting = Label("Starting soon", size=16, weight=QFont.Weight.DemiBold)
        action.addWidget(self.countdown)
        action.addWidget(self.starting)
        action.addWidget(self.next)
        self.footer.addWidget(self.note)
        self.footer.addLayout(action)
        root.addLayout(self.footer)
        self.back.clicked.connect(self._back)
        self.next.clicked.connect(self._next)
        self._shown_step = None
        self.tick(time.monotonic_ns())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        compact = self.height() < 450
        self.top.setContentsMargins(24, 5 if compact else 14, 16, 2 if compact else 8)
        self.footer.setContentsMargins(24, 4 if compact else 14, 24, 8 if compact else 22)
        self.footer.setSpacing(4 if compact else 10)
        needed = self.scope.width() + max(self.method.width(), self.restore.width()) + self.footer.spacing()
        stacked = needed > self.width() - 48
        self.options.setDirection(QHBoxLayout.Direction.TopToBottom if stacked else QHBoxLayout.Direction.LeftToRight)
        self._size_note()
        for step, page in self.pages.items():
            if step == "connect":
                for tile in page["tiles"]:
                    tile.layout().setContentsMargins(14, 7 if compact else 16, 14, 7 if compact else 16)
            else:
                page["heading"].setFont(theme.font(26 if compact else 34, display=True))
                page["lead"].setFont(theme.font(14 if compact else 16))
            page["page"].layout().setSpacing(4 if compact else 8)

    # Pages ---------------------------------------------------------------

    def _build_connect(self):
        page, layout, heading, lead = _page("glasses")
        picture = layout.itemAt(0).widget()
        line = QHBoxLayout()
        line.setSpacing(7)
        line.addStretch()
        mark = Icon("check", 16)
        line.addWidget(mark)
        status = Label("", size=22, display=True, wrap=True)
        status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        line.addWidget(status)
        retry = button("Scan again", "ghost", "refresh")
        retry.clicked.connect(self._rescan)
        line.addWidget(retry)
        line.addStretch()
        layout.insertLayout(1, line)
        hint = Label("", size=14, role="muted", wrap=True)
        tiles = QHBoxLayout()
        tiles.setSpacing(4)
        instructions, privacy = card(), card()
        heading.setFont(theme.font(17))
        lead.setFont(theme.font(14))
        for tile, title, detail in ((instructions, heading, lead), (privacy, Label("Eye cameras", size=17), hint)):
            tile.setProperty("role", "tile")
            tile.layout().setSpacing(6)
            tile.layout().setContentsMargins(14, 16, 14, 16)
            for label in title, detail:
                label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
                tile.layout().addWidget(label)
            tile.layout().addStretch()
            tiles.addWidget(tile, 1)
        layout.addLayout(tiles)
        name = QLineEdit(self.flow.name)
        name.setPlaceholderText(self.flow.default_name)
        name.setAccessibleName("Wearer name")
        name.setFont(theme.font(14))
        name.setMaxLength(40)
        name.setFixedWidth(360)
        name.textChanged.connect(self.flow.set_name)
        name.setMinimumHeight(38)
        layout.addWidget(name, 0, Qt.AlignmentFlag.AlignCenter)
        name.hide()
        name_error = Label("", size=14, role="error", wrap=True)
        name_error.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(name_error)
        return {"page": page, "heading": heading, "lead": lead, "status": status, "mark": mark,
                "retry": retry, "hint": hint, "picture": picture, "name": name, "name_error": name_error,
                "tiles": (instructions, privacy)}

    def _edit_name(self):
        name = self.pages["connect"]["name"]
        name.setVisible(not name.isVisible())
        if name.isVisible():
            name.setFocus()
            name.selectAll()
        else:
            name.setText(self._original_name)
            self.next.setFocus()
        self.tick(time.monotonic_ns())

    def _rescan(self):
        self.flow.rescan()
        self.tick(time.monotonic_ns())

    def _eye_pair(self, layout, meta):
        grid = QHBoxLayout()
        layout.addSpacing(2)
        grid.setSpacing(4)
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
            panel.choose = button("Choose", "choice")
            panel.choose.setFont(theme.font(15))
            key = Label(str(number), size=16, parent=panel.choose)
            key.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            key.setAlignment(Qt.AlignmentFlag.AlignCenter)
            panel.choose.setFixedHeight(42)
            key.setGeometry(7, 6, 30, 30)
            panel.view.setFocusProxy(panel.choose)
            panel.choose.setAccessibleName(f"Picture {number} is my left eye")
            panel.choose.clicked.connect(lambda _=False, selected=role: self._choose(selected))
            panel.view.setCursor(Qt.CursorShape.PointingHandCursor)
            panel.view.clicked.connect(lambda *_, selected=role: self._choose(selected))
            panel.layout().addWidget(panel.choose)
        message = Label("", size=13, role="error", wrap=True)
        message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(message)
        return {"page": page, "heading": heading, "lead": lead, "cards": cards, "message": message}

    def _build_fit(self):
        page, layout, heading, lead = _page()
        cards = self._eye_pair(layout, meta=True)
        return {"page": page, "heading": heading, "lead": lead, "cards": cards}

    def _build_screen(self):
        page, layout, heading, lead = _page("screen")
        message = Label("", size=15, role="warning", wrap=True)
        message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(message)
        return {"page": page, "heading": heading, "lead": lead, "message": message,
                "picture": layout.itemAt(0).widget()}

    def _build_done(self):
        page, layout, heading, lead = _page("done")
        tip = Label("Click the eye near the clock for controls.", size=15, role="muted", wrap=True)
        tip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(tip)
        return {"page": page, "heading": heading, "lead": lead}

    # Updates -------------------------------------------------------------

    @property
    def fit_scope(self):
        return "main" if self.env.display_count() == 1 else self.scope.value

    @property
    def quick_check(self):
        return self._can_check and self.method.value == "check"

    @property
    def using_saved(self):
        return self._can_reuse and self.restore.value == "saved"

    def _option_changed(self, _value):
        if self.sender() is self.scope:
            self._scope_chosen = True
            self.restore.set_value("saved")
            self.method.set_value("check")
        self.flow.error = None
        self.automatic = False
        self.tick(time.monotonic_ns())

    def _reuse_fit(self):
        flow = self.flow
        return (flow.plan and flow.plan.from_profile and (self.saved_fit or self.env.has_mapping())
                and not self.env.adding_wearer
                and not flow.name_error and flow.name == self._original_name)

    def _sync_options(self):
        flow, controller = self.flow, self.env.controller
        if self._layout != controller.displays:
            self._layout = controller.displays
            self._scope_chosen = False
            if flow.step != "connect":
                flow.auto_start = False
                flow.ready_since = None
        default_scope = controller.fit_scope
        if self.env.adding_wearer or (flow.step == "connect" and flow.name != self._original_name):
            default_scope = "main"
        if not self._scope_chosen and self.scope.value != default_scope:
            self.scope.set_value(default_scope)
        intro = flow.step == "screen" and flow.screen_phase in ("intro", "failed")
        offer = (intro or (flow.step == "connect" and flow.can_continue and not self._reuse_fit())
                 or (flow.step == "fit" and flow.mode != "fit" and not flow.auto_start and not self.env.has_mapping()))
        self.scope.setVisible(offer and self.env.display_count() > 1 and not self.reviewing)
        check = intro and self.env.has_mapping() and self.env.assignment_confirmed() and not controller.needs_full_fit
        key = (self._layout, self.fit_scope, controller.runtime_id, self.env.fit_suspect(), controller.needs_full_fit,
               check, controller.calibration_store, default_scope)
        if key != self._plan_key and flow.screen_phase != "running":
            self._plan_key = key
            self._can_reuse = False
            self._plan = self._plan_error = None
            try:
                if self._layout:
                    self._plan = controller.fit_plan(self.fit_scope, check=check)
                    if check and self.fit_scope != default_scope:
                        self._can_reuse = controller.can_use_saved_fit(self.fit_scope)
            except ValueError as error:
                self._plan_error = str(error)
        self._can_check = bool(check and self._plan and self._plan.check_targets and not self._can_reuse)
        self.restore.setVisible(self._can_reuse and not self.reviewing)
        self.method.setVisible(self._can_check and not self.reviewing)
        self.review.setVisible(intro and self.env.assignment_confirmed() and not self.using_saved)
        self.review.setText("Hide views" if self.reviewing else "Eye views")

    def _toggle_views(self):
        self.reviewing = not self.reviewing
        self.flow.reset_camera_evidence()
        self.tick(time.monotonic_ns())

    def tick(self, now_ns):
        self._follow_session()
        self._undo_outdated_steps()
        if self._not_needed():
            self.close()
            return
        self._advance(now_ns)
        if self._found_fit_for_other_mode():
            self.close()
            self.env.open_flyout()
            return
        if self.flow.finished:
            self.close()
            return
        self._show_page(now_ns)
        self._show_countdown()
        self._offer_recovery(now_ns)

    def _interrupted(self):
        return self.env.controller.connection_state == "error" or self.env.paused

    def _follow_session(self):
        """Forget what the eyes showed before the cameras stopped or were reopened."""
        session, interrupted = self.env.controller.runtime_id, self._interrupted()
        reopened = session != self._session
        if reopened or (interrupted and self._recovery is None):
            self.flow.reset_camera_evidence(restarting_swap=reopened and not interrupted)
            self._session = session
        if interrupted:
            self._success_since = None

    def _undo_outdated_steps(self):
        """Go back when a replug or a new screen layout undid a step that had passed."""
        flow = self.flow
        if self.env.controller.connection_state != "connected":
            return
        confirmed = self.env.assignment_confirmed()
        if flow.screen_phase == "passed" and not (confirmed and self.env.has_mapping()):
            flow.step, flow.screen_phase, flow.successful = "screen", "intro", False
            self._success_since = None
            self.checking = False
        if flow.step in ("fit", "screen") and flow.screen_phase != "running" and not confirmed:
            flow.recover_identity()

    def _not_needed(self):
        flow = self.flow
        if flow.successful and self._interrupted():
            return True
        return (self.automatic and flow.step == "screen" and flow.screen_phase == "intro"
                and self.env.assignment_confirmed() and self.env.has_mapping())

    def _advance(self, now_ns):
        flow = self.flow
        try:
            flow.tick(now_ns)
        except (ValueError, RuntimeError, OSError) as error:
            flow.matcher.reset()
            flow.error = str(error)
        if (flow.step == "fit" and flow.mode != "fit" and self.env.assignment_confirmed()
                and self.env.fit_suspect()):
            flow.ready_since = None
            flow.mode, flow.steps, flow.step = "screen", ("screen",), "screen"

    def _found_fit_for_other_mode(self):
        """The eyes are matched and the saved fit only needs the other camera mode. The flyout offers it."""
        return (self.flow.mode == "match" and self.flow.step == "fit" and self._shown_step == "match"
                and self.env.saved_mode())

    def _show_page(self, now_ns):
        flow = self.flow
        if flow.step != "screen" or flow.screen_phase not in ("intro", "failed") or not self.env.assignment_confirmed():
            self.reviewing = False
        shown = "fit" if self.reviewing else flow.step
        if shown != self._shown_step:
            self._turn_to(shown, now_ns)
        self.rename.setVisible(flow.step == "connect")
        self._sync_options()
        getattr(self, f"_show_{flow.step}")(now_ns)
        if flow.step in ("match", "screen"):
            message = self.pages[flow.step]["message"]
            message.setVisible(bool(message.text()))

    def _turn_to(self, shown, now_ns):
        flow = self.flow
        if self._shown_step in ("match", "fit"):
            for panel in self.pages[self._shown_step]["cards"].values():
                panel.view.set_view(None)
        self._shown_step = shown
        self.stack.setCurrentWidget(self.pages[shown]["page"])
        self.scroll.verticalScrollBar().setValue(0)
        self.stack.updateGeometry()
        self.stack.setFocus()
        if flow.step == "fit":
            flow.fit_status = flow.fit.status(now_ns)
        if flow.step != "screen" and not self.isVisible() and self.env.setup_window is self:
            self.show()

    def _show_countdown(self):
        counting = self.flow.ready_since is not None
        self.countdown.setVisible(counting)
        self.starting.setVisible(counting)
        if self.next.property("counting") != counting:
            self.next.setProperty("counting", counting)
            self.next.setMinimumWidth(116 if counting else 166)
            self.next.style().unpolish(self.next)
            self.next.style().polish(self.next)

    def _offer_recovery(self, now_ns):
        """Replace the page's text and button while the cameras are paused, failed or silent."""
        self._recovery = None
        needs_cameras = self.flow.step in ("match", "fit", "screen")
        if self.env.views_ready() or self._interrupted() or self._session is None or not needs_cameras:
            self._waiting_since = None
        elif self._waiting_since is None:
            self._waiting_since = now_ns
        if not needs_cameras or self.flow.screen_phase == "running":
            return
        if self.env.paused:
            self._recovery = "resume"
            heading, lead = "Tracking paused", "Resume when you’re ready."
            self._footer("Tracking is paused", next_text="Resume tracking")
        elif self._interrupted():
            self._recovery = "reconnect"
            heading, lead = "Check the eye cameras", self._camera_problem(self.env.controller.fault)
            self._footer("Check the cable and close other camera apps. We’ll retry automatically.",
                         next_text="Reconnect now")
        elif self._waiting_since is not None and now_ns - self._waiting_since >= NO_PICTURES_NS:
            self._recovery = "reconnect"
            heading, lead = "Check the eye cameras", self._camera_problem(self.env.controller.fault)
            self._footer("Check both USB plugs, then reconnect.", next_text="Reconnect now")
        else:
            return
        page = self.pages[self._shown_step]
        page["heading"].setText(heading)
        page["lead"].setText(lead)

    @staticmethod
    def _camera_problem(fault):
        return CAMERA_PROBLEMS.get(fault.code if fault else None,
                                   "We need two live pictures. One or both cameras aren’t sending images.")

    def _size_note(self):
        self.note.setFixedHeight(self.note.heightForWidth(self.width() - 48))

    def _footer(self, note, *, back=True, next_text="Continue", enabled=True):
        if note != self.note.text():
            self.note.setText(note)
            self._size_note()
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
        page["lead"].setText("Sit an arm’s length away. We’ll save your fit." if plan and plan.found else
                             "EyeTrack looks for the two eye cameras without opening them.")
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
            page["status"].setToolTip(f"{pair}\nUnplug the glasses to check that this pair disappears.")
            hint = ("Your eye cameras are on." if active else "Start turns them on.")
            hint += " No video is saved."
            if self._login_enabled:
                hint += " EyeTrack also opens them at sign-in."
            if plan.scene_changed:
                hint += " The front camera is back and stays off."
            page["mark"].set("check", p.success)
        page["status"].setText(title)
        if not plan or not plan.found:
            page["status"].setToolTip("")
        page["picture"].set_signal("success" if plan and plan.found else "warning" if plan else None)
        page["hint"].setText(hint)
        page["name_error"].setText(self.flow.name_error or self.flow.error or self.env.profile_problem or "")
        page["name_error"].setVisible(bool(page["name_error"].text()))
        editing = not page["name"].isHidden()
        caption = "Cancel name" if editing else "Change wearer" if self._original_name else "Add name"
        self.rename.setText(caption)
        self.rename.setAccessibleName(caption)
        note = ("Checking automatically…" if not plan or not plan.found else
                "Connect a screen to continue" if not count else
                "We’ll look for your saved fit" if self._reuse_fit() else self._duration())
        self._footer(note, back=False, next_text="Start",
                     enabled=self.flow.can_continue and count > 0 and not self._plan_error)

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
            clear = status["color"] == "success"
            card_widget.arrow.set("check" if clear else status["guide"][0], theme.current().status(status["color"]))
            guide = status["guide"][1]
            if status["guide"][0] == "eye" and status["color"] == "warning":
                guide = f"{label} · Look straight ahead."
            card_widget.guide.setText(f"{label} clear" if clear else guide)
            card_widget.view.setAccessibleDescription(
                f"{status['label']}. Use the arrows to aim at the pupil, then press Enter.")

    def _show_match(self, now):
        page, flow = self.pages["match"], self.flow
        done = flow.match_phase == "matched"
        if done:
            page["heading"].setText("Eyes matched")
            page["lead"].setText("Your saved fit is back. Open both eyes." if self.env.has_mapping()
                                 else "Open both eyes. Check the labels below.")
        elif flow.match_phase in ("starting", "swapping"):
            page["heading"].setText("Keep both eyes open")
            page["lead"].setText("Opening the eye cameras…" if flow.match_phase == "starting" else
                                 "Got it. Switching the two cameras round…")
        else:
            page["heading"].setText("Close your left eye")
            page["lead"].setText("Click the picture that closes, or press 1 or 2.")
        self._views(page["cards"], match_done=done)
        manual = flow.match_phase == "waiting" and all(panel.view.view is not None for panel in page["cards"].values())
        for panel in page["cards"].values():
            panel.choose.setVisible(not done)
            panel.choose.setEnabled(manual)
        explain = self.automatic and self.saved_fit and flow.match_phase == "waiting"
        role = "error" if flow.error else "muted"
        if page["message"].property("role") != role:
            page["message"].setProperty("role", role)
            page["message"].style().polish(page["message"])
        page["message"].setText(flow.error or ("The cameras reconnected. Match them to look up your saved fit."
                                               if explain else ""))
        self._footer("Open both eyes now" if done else "Can’t wink? Cover the camera under your left eye." if manual else
                     "Waiting for both pictures…", next_text=None, enabled=False,
                     back=flow.mode == "setup" and not done and flow.match_phase != "swapping")

    def _can_start(self):
        return (not self._plan_error and self.env.display_count() and
                self.env.assignment_confirmed() and self.env.views_ready() and
                self.env.controller.state.get("readiness", {}).get("can_calibrate", False))

    def _show_fit(self, now):
        page, flow = self.pages["fit"], self.flow
        status = flow.fit_status
        if status is None:
            return
        page["heading"].setText(status["heading"])
        page["lead"].setText(status["lead"])
        if not all(eye["box"] == "success" for eye in status["eyes"].values()):
            page["heading"].setText("Center your pupils")
            page["lead"].setText("Move the cameras until both eyes say clear. Click a pupil to fix its outline.")
        self._views(page["cards"], fit=status)
        aiming = any(panel.view.hasFocus() for panel in page["cards"].values())
        if aiming:
            flow.auto_start = False
            flow.ready_since = None
            page["lead"].setText("Use the arrow keys to aim at the dark center of your eye. Press Enter to select it.")
        ready = status["steady"] and self.env.views_ready()
        if flow.mode != "fit" and not self.env.has_mapping():
            ready = ready and self._can_start()
            counting = (status["both_visible"] and self._can_start() and flow.auto_start and
                        self.isActiveWindow() and not self.isMinimized())
            if not counting:
                flow.ready_since = None
            if (ready or counting) and not aiming:
                page["heading"].setText("Next, follow the dots" if flow.mode == "setup" else
                                        "New camera match, new screen fit")
                page["lead"].setText("Keep your head still. Follow the dots across all screens. Esc stops the fit."
                                     if self.env.display_count() > 1 and self.fit_scope == "all" else
                                     "Keep your head still. Look at each dot until it fills. Esc stops the fit.")
                if counting:
                    if flow.ready_since is None:
                        flow.ready_since = now
                    elapsed = now - flow.ready_since
                    self.countdown.progress = min(1, elapsed / flow.COUNTDOWN_NS)
                    self.countdown.update()
                    remaining = math.ceil((flow.COUNTDOWN_NS - elapsed) / 1e9)
                    self.countdown.remaining = max(1, remaining)
                    if remaining <= 0 and ready:
                        self._begin_fit()
                        return
                    self.countdown.setAccessibleName(f"Starting in {max(1, remaining)} seconds")
                    self._footer(self._duration(), next_text="Not yet")
                    return
            self._footer(self._duration() if ready or self._plan_error else "Waiting for two steady pupils",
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
        if self._plan_error:
            return self._plan_error
        plan = self._plan
        screens = "1 screen" if count == 1 else "Main screen" if self.fit_scope == "main" else f"{count} screens"
        if self.quick_check:
            return f"{screens}  ·  {plan.check_targets} dots  ·  about {plan.check_seconds} seconds"
        if self.env.fit_suspect() and not self.env.controller.needs_full_fit:
            seconds = f"{plan.check_seconds}–{plan.seconds}" if plan.check_targets else plan.seconds
            return f"{screens}  ·  Up to {plan.targets} dots  ·  about {seconds} seconds"
        return f"{screens}  ·  {plan.targets} dots  ·  about {plan.seconds} seconds"

    def _show_screen(self, now):
        page, flow = self.pages["screen"], self.flow
        running = flow.screen_phase == "running"
        if running:
            self.hide()
            return
        if not self.isVisible():
            self.show()
            self.raise_()
            self.activateWindow()
        if self.using_saved:
            page["heading"].setText("Use your saved fit")
            page["lead"].setText("You’ve already set up this screen. No dots needed." if self.fit_scope == "main"
                                 else "You’ve already set up these screens. No dots needed.")
            page["message"].setText(flow.error or "")
            self._footer(f"Now using: {self.env.coverage()}", next_text="Use saved fit", back=False)
            return
        if flow.screen_phase == "failed":
            page["heading"].setText("Screen check stopped" if self.checking else "Screen fit stopped")
            reason = flow.error or flow.screen_message or "The fit did not pass. Try again."
            if self.env.assignment_confirmed() and reason == "The eye cameras stopped. Start again when they are back.":
                reason = "Both cameras are back. Try again to restart the dots from the beginning."
            page["message"].setText(reason.replace(" A more detailed fit may help.", " Keep your head still and retry."))
        elif flow.screen_phase == "passed":
            page["picture"].subject = "done"
            page["heading"].setText("Screen check passed" if self.checking else "Screen fit complete")
            page["lead"].setText(self._completion())
            page["message"].setText("")
            self._success(now)
            return
        else:
            page["heading"].setText("Check your saved fit" if self.quick_check else
                                    "Check your glasses" if self.env.fit_suspect() else
                                    "Fit the dot to your screen")
            reason = ("Your glasses may have moved. Settle them on your nose. The dot is on hold."
                      if self.env.fit_suspect() else
                      "Your saved fit doesn’t match this setup. Follow the dots once for this screen."
                      if not self.env.has_mapping() and self.saved_fit else
                      "A full fit replaces the old one only if it passes."
                      if self.env.has_mapping() and not self.quick_check else "")
            page["message"].setText(flow.error or reason)
        page["picture"].subject = "screen"
        page["lead"].setText("Keep your head still. Look at each dot until it fills. Esc stops the check."
                             if self.quick_check else
                             "Keep your head still. Look at each dot until it fills. Esc stops the fit.")
        ready = self._can_start()
        if self.reviewing:
            flow.update_fit(now)
            views = self.pages["fit"]
            self._views(views["cards"], fit=flow.fit_status)
            views["heading"].setText("Look straight ahead" if not ready else "Ready for the dots")
            aiming = any(panel.view.hasFocus() for panel in views["cards"].values())
            views["lead"].setText("Aim with the arrow keys. Press Enter to select the pupil." if aiming else
                                  "Click the dark center of your eye if the outline is missing or off."
                                  if not ready else page["lead"].text())
        note = self._duration()
        if not ready and not self._plan_error and self.env.display_count():
            missing = [role for role, (_, point) in self.env.observations().items() if point is None]
            side = SIDE_LABEL[missing[0]].lower() if len(missing) == 1 else "eyes"
            note = ("Waiting for both pictures…" if not self.env.views_ready() else
                    f"Can’t see your {side}. Open Eye views to check." if missing and not self.reviewing else
                    "Look straight ahead so both cameras can see your eyes.")
        retry = "Start full fit" if self.checking and not self.quick_check else "Try again"
        self._footer(note, next_text=retry if flow.screen_phase == "failed" else "Start",
                     enabled=ready, back=flow.mode == "setup" and not self.reviewing)

    def _completion(self):
        if not self.env.settings["show_dot"]:
            return "The dot is hidden. Turn it on in EyeTrack when you’re ready."
        coverage = self.env.coverage()
        return (f"{coverage}. Keep your head still and look around to try the dot." if coverage else
                "Keep your head still and look around to try the dot.")

    def _show_done(self, _now):
        page = self.pages["done"]
        if not self.isVisible():
            self.show()
            self.raise_()
            self.activateWindow()
        page["heading"].setText("Screen fit complete")
        page["lead"].setText(self._completion())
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
        if self._layout != self.env.controller.displays:
            self.tick(time.monotonic_ns())
            return
        if not self.next.isEnabled():
            return
        if flow.step == "screen" and self.using_saved:
            try:
                if not self.env.controller.can_use_saved_fit(self.fit_scope):
                    raise ValueError("That fit is no longer available. Check the cameras and screens.")
                self.env.controller.run("use_saved_fit", scope=self.fit_scope)
            except (ValueError, RuntimeError, OSError) as error:
                self._plan_key = None
                flow.error = str(error)
                self.tick(time.monotonic_ns())
                return
            self.env.finish()
            return
        if flow.step == "connect" and self._reuse_fit():
            flow.auto_start = False
        flow.error = None
        try:
            if flow.step == "screen" and flow.screen_phase in ("intro", "failed"):
                self.checking = self.quick_check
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
        for step in ("match", "fit"):
            for card_widget in self.pages[step]["cards"].values():
                card_widget.view.set_view(None)
        super().closeEvent(event)
        self.closed.emit()
