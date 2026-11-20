"""Setup window: first run, Check fit, Match eyes and Fit to screen.

The flow logic is onboarding.SetupFlow; this window only shows it. Pages are
built once and updated in place each tick, so nothing flickers.
"""
from __future__ import annotations

import time

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLineEdit, QStackedWidget, QVBoxLayout,
                               QWidget)

from ..onboarding import NO_EYE_CAMERAS, STEP_NAMES, SetupFlow
from . import theme
from .eye_view import EyeViewWidget
from .widgets import Badge, Icon, Kbd, Label, Meter, button, card, draw_icon, setting_row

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
        x = 24
        metrics = self.fontMetrics()
        for index, step in enumerate(self.steps):
            name = STEP_NAMES[step]
            width = 28 + metrics.horizontalAdvance(name) + 16
            current, done = index == self.current, index < self.current
            if current:
                tint = QColor(p.accent)
                tint.setAlphaF(0.12)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(tint)
                painter.drawRoundedRect(QRectF(x - 6, 12, width + 4, 32), 6, 6)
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
            x += width + 14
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
    layout.setContentsMargins(36, 28, 36, 20)
    layout.setSpacing(6)
    heading = Label("", size=20, weight=QFont.Weight.DemiBold, display=True)
    lead = Label("", size=14, role="muted", wrap=True)
    layout.addWidget(heading)
    layout.addWidget(lead)
    layout.addSpacing(14)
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
        self.resize(900, 680)
        self.setMinimumSize(760, 600)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.steps = StepBar(self.flow.steps) if mode == "setup" else None
        if self.steps:
            root.addWidget(self.steps)
        self.stack = QStackedWidget()
        root.addWidget(self.stack, 1)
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
        self.note = Label("", size=13, role="muted")
        self.back = button("Back", "ghost")
        self.later = button("Later", "ghost")
        self.next = button("Continue", "accent")
        self.next.setMinimumWidth(110)
        bar.addWidget(self.note, 1)
        for widget in (self.back, self.later, self.next):
            bar.addWidget(widget)
        root.addWidget(footer)
        self.back.clicked.connect(self._back)
        self.later.clicked.connect(self._later)
        self.next.clicked.connect(self._next)
        self._shown_step = None
        self.tick(time.monotonic_ns())

    # Pages ---------------------------------------------------------------

    def _build_connect(self):
        page, layout, heading, lead = _page()
        heading.setText("Put on your glasses and plug them in")
        lead.setText("This takes about a minute, once. EyeTrack remembers you on this PC "
                     "and starts with Windows after that.")
        found = card()
        rows = {}
        for key, icon_name, title in (("eyes", "camera", "Left and right eye cameras"),
                                      ("scene", "camera", "Scene camera"), ("displays", "display", "Displays")):
            row = QFrame()
            row.setProperty("role", "row")
            row.setProperty("first", "true" if key == "eyes" else "false")
            line = QHBoxLayout(row)
            line.setContentsMargins(16, 11, 16, 11)
            line.setSpacing(12)
            line.addWidget(Icon(icon_name, 16))
            line.addWidget(Label(title, size=14), 1)
            meta = Label("", size=13, role="muted")
            mark = Icon("check", 16)
            line.addWidget(meta)
            line.addWidget(mark)
            rows[key] = (meta, mark)
            found.layout().addWidget(row)
        searching = Label("Looking for your glasses…", size=14, role="muted")
        error = card()
        error_body = QVBoxLayout()
        error_body.setContentsMargins(16, 14, 16, 14)
        error_body.setSpacing(6)
        error_title = QHBoxLayout()
        error_title.addWidget(Icon("warn", 16, theme.current().danger))
        error_heading = Label(NO_EYE_CAMERAS, size=14, weight=QFont.Weight.DemiBold)
        error_title.addWidget(error_heading, 1)
        error_body.addLayout(error_title)
        for text in ("Plug the glasses straight into the PC, not through a hub or a monitor's USB port",
                     "Close other apps that use cameras, such as Zoom or Teams",
                     "EyeTrack keeps looking while this window is open"):
            error_body.addWidget(Label("•  " + text, size=13, role="muted", wrap=True))
        retry = button("Try again", "ghost", "refresh")
        retry.clicked.connect(lambda: setattr(self.flow, "_polled_ns", None))
        error_body.addWidget(retry, 0, Qt.AlignmentFlag.AlignLeft)
        error.layout().addLayout(error_body)
        layout.addWidget(searching)
        layout.addWidget(found)
        layout.addWidget(error)
        layout.addSpacing(18)
        layout.addWidget(Label("Who is wearing them", size=14, weight=QFont.Weight.DemiBold))
        name = QLineEdit(self.flow.name)
        name.setPlaceholderText("Your name")
        name.setFont(theme.font(14))
        name.setMaxLength(40)
        name.setFixedWidth(360)
        name.textChanged.connect(self.flow.set_name)
        name.returnPressed.connect(self._next)
        layout.addWidget(name)
        help_text = Label("EyeTrack saves the setup under this name. Nothing else about you is stored",
                          size=13, role="muted")
        name_error = Label("", size=13, role="error")
        layout.addWidget(help_text)
        layout.addWidget(name_error)
        layout.addStretch(1)
        return {"page": page, "rows": rows, "found": found, "searching": searching, "error": error,
                "error_heading": error_heading, "name": name, "name_error": name_error}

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
        lead.setText("Dots appear one at a time on a dimmed screen. Keep your head still and look at each "
                     "dot until it fills. It takes about 35 seconds, once for this wearer. Esc stops.")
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
        lead.setText("Saved on this PC. EyeTrack starts with Windows and lives in the tray. "
                     "Three shortcuts work everywhere:")
        shortcuts = card()
        for index, (keys, title, detail) in enumerate((
                ("Ctrl+Alt+Space", "Fix offset", "Look at the mouse pointer and press. The dot lines up with it"),
                ("Ctrl+Alt+G", "Show or hide the dot", None),
                ("Ctrl+Alt+J", "Jump pointer to gaze", "Moves the mouse pointer to where you look"))):
            shortcuts.layout().addWidget(setting_row(title, detail, Kbd(keys), first=index == 0))
        layout.addWidget(shortcuts)
        layout.addStretch(1)
        return {"page": page, "heading": heading, "lead": lead}

    # Updates -------------------------------------------------------------

    def tick(self, now_ns):
        flow = self.flow
        try:
            flow.tick(now_ns)
        except (ValueError, RuntimeError, OSError) as error:
            flow.error = str(error)
        if flow.finished:
            self.close()
            return
        if flow.step != self._shown_step:
            self._shown_step = flow.step
            self.stack.setCurrentWidget(self.pages[flow.step]["page"])
            if flow.step == "connect":
                self.pages["connect"]["name"].setFocus()
        if self.steps:
            self.steps.set_current(flow.index)
        getattr(self, f"_show_{flow.step}")(now_ns)

    def _footer(self, note, *, back=True, later=False, next_text="Continue", enabled=True):
        self.note.setText(note)
        first = self.flow.index == 0
        self.back.setVisible(back and not first)
        self.later.setVisible(later)
        self.next.setText(next_text)
        self.next.setEnabled(enabled)

    def _show_connect(self, _now):
        page, plan = self.pages["connect"], self.flow.plan
        searching = plan is None
        failed = plan is not None and not plan.found
        page["searching"].setVisible(searching)
        page["found"].setVisible(plan is not None and plan.found)
        page["error"].setVisible(failed)
        if failed:
            page["error_heading"].setText(plan.problem)
        if plan is not None and plan.found:
            p = theme.current()
            displays = self.env.display_count()
            values = {"eyes": ("2 found", True), "scene": ("Found" if plan.world else "Not found", bool(plan.world)),
                      "displays": (f"{displays} found", displays > 0)}
            for key, (meta, mark) in page["rows"].items():
                meta.setText(values[key][0])
                mark.set("check" if values[key][1] else "info", p.success if values[key][1] else p.faint)
        page["name_error"].setText(self.flow.name_error or "")
        self._footer("About 60 to 90 seconds in total", back=False,
                     enabled=bool(plan and plan.found and self.flow.name.strip()))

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
            card_widget.guide.setText(status["guide"][1])

    def _show_match(self, now):
        page, flow = self.pages["match"], self.flow
        done = flow.match_phase == "matched"
        if done:
            page["heading"].setText("Matched. That was your left eye")
            page["lead"].setText("EyeTrack recognises each eye from now on, even after you replug the glasses.")
        elif flow.match_phase in ("starting", "swapping"):
            page["heading"].setText("Close your left eye for a second")
            page["lead"].setText("Opening the eye cameras…" if flow.match_phase == "starting" else
                                 "Got it. Switching the two cameras round…")
        else:
            page["heading"].setText("Close your left eye for a second")
            page["lead"].setText("Close only your left eye, for about a second. Keep the right one open."
                                 if flow.hint_due(now) else
                                 "The camera that loses the pupil is your left eye. No clicking needed.")
        page["message"].setText(flow.error or "")
        self._views(page["cards"], match_done=done)
        self._footer("Moving on" if done else "Waiting for a wink", enabled=done,
                     back=flow.mode == "setup", next_text="Continue" if flow.mode == "setup" else "Done")

    def _show_fit(self, _now):
        page, flow = self.pages["fit"], self.flow
        status = flow.fit_status
        if status is None:
            return
        page["heading"].setText(status["heading"])
        page["lead"].setText(status["lead"])
        self._views(page["cards"], fit=status)
        ready = status["ready"]
        self._footer("Fit looks good" if ready else "Fit is checked continuously, nothing to press",
                     enabled=ready, next_text="Continue" if flow.mode == "setup" else "Done")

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
            page["heading"].setText("That did not work")
            page["message"].setText(flow.screen_message or "The fit did not pass. Try again.")
        elif flow.screen_phase == "passed":
            page["heading"].setText("The dot is fitted to your screen")
            page["message"].setText("")
        else:
            page["heading"].setText("Fit the dot to your screen")
            page["message"].setText("")
        passed = flow.screen_phase == "passed"
        self._footer("Saved for this wearer" if passed else "Optional now. The dot needs it before it can show",
                     later=not passed and flow.mode == "setup",
                     next_text="Done" if passed else "Try again" if flow.screen_phase == "failed" else "Start",
                     back=flow.mode == "setup")

    def _show_done(self, _now):
        page = self.pages["done"]
        first = self.flow.name.split()[0] if self.flow.name.split() else ""
        page["heading"].setText(f"You are set, {first}" if first else "You are set")
        if not self.env.has_mapping():
            page["lead"].setText("Saved on this PC. EyeTrack starts with Windows and lives in the tray. "
                                 "Choose Fit to screen in the tray when you are ready to see the dot. "
                                 "Three shortcuts work everywhere:")
        self._footer("Starts with Windows", next_text="Finish")

    # Actions -------------------------------------------------------------

    def _next(self):
        flow = self.flow
        if flow.step == "screen" and flow.screen_phase in ("intro", "failed"):
            flow.start_screen_fit()
        else:
            flow.proceed()
        self.tick(time.monotonic_ns())

    def _back(self):
        self.flow.back()
        self.tick(time.monotonic_ns())

    def _later(self):
        self.flow.skip_screen_fit()
        self.tick(time.monotonic_ns())

    def _pupil_clicked(self, view, x, y):
        try:
            self.env.select_pupil(view, x, y)
        except (ValueError, RuntimeError) as error:
            self.flow.error = str(error)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        super().closeEvent(event)
        self.closed.emit()
