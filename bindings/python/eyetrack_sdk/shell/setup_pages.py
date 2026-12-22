"""The pages of the setup window. Each one shows its own step and says what the footer offers.

A page is built once and updated in place, so nothing flickers.
"""
from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLineEdit, QVBoxLayout, QWidget

from ..camera_profile import EYE_ROLES
from ..onboarding import TOO_MANY_PAIRS
from . import theme
from .eye_view import EyeViewWidget
from .instrument import Illustration
from .widgets import Card, Icon, Label, button

if TYPE_CHECKING:
    from ..eye_views import EyeView
    from ..onboarding import CameraPlan, EyeStatus, FitStatus, SetupFlow
    from .fit_options import FitOptions
    from .setup_host import SetupHost

SIDE_LABEL = {"left_eye": "Left eye", "right_eye": "Right eye"}
PICTURE_LABEL = {"left_eye": "Picture 1", "right_eye": "Picture 2"}
PLUG_IN = "Plug the glasses into a USB port on this PC."
# How long a passed fit stays on screen before the window closes itself.
SHOW_PASS_NS = 2_500_000_000


@dataclass(frozen=True)
class Footer:
    note: str
    next_text: str | None = "Continue"
    enabled: bool = True
    back: bool = True


def _say(label: Label, text: str | None) -> None:
    """A message takes room only while there is one."""
    label.setText(text or "")
    label.setVisible(bool(text))


def _centred(text: str = "", *, size: int, role: str) -> Label:
    label = Label(text, size=size, role=role, wrap=True)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    return label


class Page(QWidget):
    def __init__(self, flow: SetupFlow, env: SetupHost) -> None:
        super().__init__()
        self.flow, self.env = flow, env
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(24, 4, 24, 0)
        self.body.setSpacing(8)
        self.heading = Label("", size=32, display=True, wrap=True)
        self.lead = Label("", size=16, role="muted", wrap=True)

    def _add_words(self) -> None:
        """The heading and one sentence."""
        self.body.addWidget(self.heading)
        self.body.addWidget(self.lead)

    def _add_picture(self, subject: str) -> Illustration:
        """A picture, with the heading and one sentence centred below it."""
        picture = Illustration(subject)
        self.body.addWidget(picture, 1)
        self.body.addSpacing(4)
        for label in self.heading, self.lead:
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._add_words()
        return picture

    def _write(self, heading: str, lead: str) -> None:
        self.heading.setText(heading)
        self.lead.setText(lead)

    def set_compact(self, compact: bool) -> None:
        self.heading.setFont(theme.font(26 if compact else 34, display=True))
        self.lead.setFont(theme.font(14 if compact else 16))
        self.body.setSpacing(4 if compact else 8)

    def refresh(self, now_ns: int) -> Footer | None:
        """Show the step as it is now. None keeps the footer as it is."""
        raise NotImplementedError

    def press_next(self) -> None:
        self.flow.proceed(steady=True)

    def release_views(self) -> None:
        """Give the eye pictures back when the page is no longer shown."""


class ConnectPage(Page):
    """Finds the glasses without opening a camera, and takes an optional name."""

    def __init__(self, flow: SetupFlow, env: SetupHost, options: FitOptions, *, opens_at_login: bool) -> None:
        super().__init__(flow, env)
        self.options = options
        self._original_name = flow.name
        self._opens_at_login = opens_at_login
        self.picture = Illustration("glasses")
        self.body.addWidget(self.picture, 1)
        self.body.addLayout(self._status_line())
        self.body.addSpacing(4)
        self.hint = Label("", size=14, role="muted", wrap=True)
        self.heading.setFont(theme.font(17))
        self.lead.setFont(theme.font(14))
        tiles = QHBoxLayout()
        tiles.setSpacing(4)
        self.tiles = self._tile(self.heading, self.lead), self._tile(Label("Eye cameras", size=17), self.hint)
        for tile in self.tiles:
            tiles.addWidget(tile, 1)
        self.body.addLayout(tiles)
        self.name = self._name_field()
        self.body.addWidget(self.name, 0, Qt.AlignmentFlag.AlignCenter)
        self.name.hide()
        self.problem = _centred(size=14, role="error")
        self.body.addWidget(self.problem)

    def _status_line(self) -> QHBoxLayout:
        line = QHBoxLayout()
        line.setSpacing(7)
        line.addStretch()
        self.mark = Icon("check", 16)
        line.addWidget(self.mark)
        self.status = Label("", size=22, display=True, wrap=True)
        self.status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        line.addWidget(self.status)
        self.retry = button("Scan again", "ghost", "refresh")
        line.addWidget(self.retry)
        line.addStretch()
        return line

    @staticmethod
    def _tile(title: Label, detail: Label) -> Card:
        tile = Card()
        tile.setProperty("role", "tile")
        tile.body.setSpacing(6)
        tile.body.setContentsMargins(14, 16, 14, 16)
        for label in title, detail:
            label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            tile.body.addWidget(label)
        tile.body.addStretch()
        return tile

    def _name_field(self) -> QLineEdit:
        name = QLineEdit(self.flow.name)
        name.setPlaceholderText(self.flow.default_name)
        name.setAccessibleName("Wearer name")
        name.setFont(theme.font(14))
        name.setMaxLength(40)
        name.setFixedWidth(360)
        name.setMinimumHeight(38)
        name.textChanged.connect(self.flow.set_name)
        return name

    def set_compact(self, compact: bool) -> None:
        for tile in self.tiles:
            tile.body.setContentsMargins(14, 7 if compact else 16, 14, 7 if compact else 16)
        self.body.setSpacing(4 if compact else 8)

    @property
    def name_caption(self) -> str:
        """What the button for the name does now."""
        return ("Cancel name" if not self.name.isHidden() else "Change wearer" if self._original_name else "Add name")

    def toggle_name(self) -> bool:
        """Open the name field, or close it and forget what was typed. True when it opened."""
        opened = not self.name.isVisible()
        self.name.setVisible(opened)
        if opened:
            self.name.setFocus()
            self.name.selectAll()
        else:
            self.name.setText(self._original_name)
        return opened

    def refresh(self, _now_ns: int) -> Footer:
        plan, p = self.flow.plan, theme.current()
        self.retry.setVisible(plan is not None and not plan.found)
        if plan is not None and plan.found:
            self._write("Put on your glasses", "Sit an arm’s length away. We’ll save your fit.")
            self._show_result(*self._pair(plan))
            self.mark.set("check", p.success)
            self.picture.set_signal("success")
        else:
            self._write("Connect your glasses", "EyeTrack looks for the two eye cameras without opening them.")
            self._show_result(*self._missing(plan))
            self.mark.set("camera", p.warning if plan else p.muted)
            self.picture.set_signal("warning" if plan else None)
        _say(self.problem, self.flow.name_error or self.flow.error or self.env.shell.cameras.profile_problem)
        return self._footer(plan)

    def _footer(self, plan: CameraPlan | None) -> Footer:
        screens = bool(self.env.controller.displays)
        note = ("Checking automatically…" if not plan or not plan.found else
                "We’ll look for your saved fit" if screens and self.options.expects_saved_fit() else
                self.options.duration())
        return Footer(note, "Start", back=False,
                      enabled=self.flow.can_continue and screens and not self.options.problem)

    def _show_result(self, title: str, hint: str, cameras: str = "") -> None:
        self.status.setText(title)
        self.status.setToolTip(f"{cameras}\nUnplug the glasses to check that this pair disappears." if cameras else "")
        self.hint.setText(hint)

    def _pair(self, plan: CameraPlan) -> tuple[str, str, str]:
        hint = ("Your eye cameras are on." if self.env.controller.connection_state == "connected" else
                "Start turns them on.")
        hint += " No video is saved."
        if self._opens_at_login:
            hint += " EyeTrack also opens them at sign-in."
        if plan.scene_changed:
            hint += " The front camera is back and stays off."
        return ("Both eye cameras found" if plan.from_profile else "Two matching cameras found", hint,
                ", ".join(dict.fromkeys(camera.name for camera in plan.eyes)))

    def _missing(self, plan: CameraPlan | None) -> tuple[str, str]:
        if plan is None:
            return "Looking for glasses…", PLUG_IN
        if problem := self.env.shell.cameras.scan_problem:
            return "Can’t check the cameras", problem
        if plan.problem == TOO_MANY_PAIRS:
            return "Which cameras are yours?", "Unplug the extra cameras. Leave only the glasses connected."
        if plan.detected:
            return ("One camera found" if plan.detected == 1 else "No matching pair yet",
                    "We need two matching eye cameras. Check both USB plugs on the glasses.")
        return "No glasses found yet", PLUG_IN

    def press_next(self) -> None:
        if self.options.expects_saved_fit():
            self.flow.auto_start = False
        self.flow.proceed(steady=True)


class EyeCard(QFrame):
    def __init__(self, role: str) -> None:
        super().__init__()
        self.setProperty("role", "tile")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(8, 8, 8, 8)
        self.body.setSpacing(8)
        self.view = EyeViewWidget(SIDE_LABEL[role])
        self.body.addWidget(self.view, 1)


class ChoiceCard(EyeCard):
    """One of the two pictures the wearer chooses from."""

    def __init__(self, role: str, number: int) -> None:
        super().__init__(role)
        self.choose = button("Choose", "choice")
        self.choose.setFont(theme.font(15))
        self.choose.setFixedHeight(42)
        self.choose.setAccessibleName(f"Picture {number} is my left eye")
        key = Label(str(number), size=16, parent=self.choose)
        key.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        key.setAlignment(Qt.AlignmentFlag.AlignCenter)
        key.setGeometry(7, 6, 30, 30)
        self.view.setFocusProxy(self.choose)
        self.view.setCursor(Qt.CursorShape.PointingHandCursor)
        self.body.addWidget(self.choose)


class GuideCard(EyeCard):
    """One eye with its pupil box and a sentence on how to move the camera."""

    def __init__(self, role: str) -> None:
        super().__init__(role)
        self.label = SIDE_LABEL[role]
        self.view.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.view.setAccessibleDescription("Use the arrows to aim at the pupil, then press Enter.")
        self.arrow = Icon("eye", 18)
        self.guide = Label("", size=14, wrap=True)
        self.guide.setMinimumHeight(34)
        line = QHBoxLayout()
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(8)
        line.addStretch()
        line.addWidget(self.arrow)
        line.addWidget(self.guide)
        line.addStretch()
        self.body.addLayout(line)

    def show_eye(self, view: EyeView | None, status: EyeStatus) -> None:
        self.view.set_view(view, box=status["box"], lid=status["view"] == "lid", label=self.label)
        self.view.setAccessibleDescription(
            f"{status['label']}. Use the arrows to aim at the pupil, then press Enter.")
        icon, guide = status["guide"]
        if status["view"] == "clear":
            icon, guide = "check", f"{self.label} clear"
        elif status["view"] == "close" and icon == "eye":
            guide = f"{self.label} · Look straight ahead."
        self.arrow.set(icon, theme.current().status(status["color"]))
        self.guide.setText(guide)


def _add_eye_pair(body: QVBoxLayout, cards: Mapping[str, EyeCard]) -> None:
    row = QHBoxLayout()
    row.setSpacing(4)
    for eye_card in cards.values():
        row.addWidget(eye_card, 1)
    body.addSpacing(2)
    body.addLayout(row, 1)


class MatchPage(Page):
    """The wearer closes the left eye and chooses its picture. Nothing else decides the sides."""
    chosen = Signal(str)

    def __init__(self, flow: SetupFlow, env: SetupHost, *, after_reconnect: bool) -> None:
        super().__init__(flow, env)
        self._after_reconnect = after_reconnect
        self._add_words()
        self.cards = {role: ChoiceCard(role, number) for number, role in enumerate(("left_eye", "right_eye"), 1)}
        _add_eye_pair(self.body, self.cards)
        for role, choice in self.cards.items():
            choice.choose.clicked.connect(lambda _=False, selected=role: self.chosen.emit(selected))
            choice.view.clicked.connect(lambda *_, selected=role: self.chosen.emit(selected))
        self.message = _centred(size=13, role="error")
        self.body.addWidget(self.message)

    def refresh(self, _now_ns: int) -> Footer:
        flow = self.flow
        phase, matched = flow.match_phase, flow.match_phase == "matched"
        self._write(*self._words())
        for role, choice in self.cards.items():
            choice.view.set_view(self.env.view(role), label=(SIDE_LABEL if matched else PICTURE_LABEL)[role],
                                 tag_check=matched)
        manual = phase == "waiting" and all(choice.view.view is not None for choice in self.cards.values())
        for choice in self.cards.values():
            choice.choose.setVisible(not matched)
            choice.choose.setEnabled(manual)
        self._show_message()
        return Footer("Open both eyes now" if matched else
                      "Can’t wink? Cover the camera under your left eye." if manual else "Waiting for both pictures…",
                      next_text=None, enabled=False, back=flow.mode == "setup" and phase in ("starting", "waiting"))

    def _words(self) -> tuple[str, str]:
        phase = self.flow.match_phase
        if phase == "matched":
            return "Eyes matched", ("Your saved fit is back. Open both eyes." if self.env.has_mapping()
                                    else "Open both eyes. Check the labels below.")
        if phase == "starting":
            return "Keep both eyes open", "Opening the eye cameras…"
        if phase == "swapping":
            return "Keep both eyes open", "Got it. Switching the two cameras round…"
        return "Close your left eye", "Click the picture that closes, or press 1 or 2."

    def _show_message(self) -> None:
        error, role = self.flow.error, "error" if self.flow.error else "muted"
        if self.message.property("role") != role:
            self.message.setProperty("role", role)
            self.message.style().polish(self.message)
        explain = self._after_reconnect and self.flow.match_phase == "waiting"
        _say(self.message, error or ("The cameras reconnected. Match them to look up your saved fit."
                                     if explain else ""))

    def choose(self, role: str) -> None:
        """Accept a picture only when it is live and its eye looks closed."""
        choice = self.cards[role]
        shown = choice.view.view
        if not choice.choose.isVisible() or not choice.choose.isEnabled() or shown is None:
            return
        now = time.monotonic_ns()
        views = {side: self.env.view(side) for side in EYE_ROLES}
        closed = self.flow.matcher.closed_eye(now)
        view = views[role]
        if view is None or not all(views.values()) or view.generation != shown.generation:
            self.flow.error = "Wait for two live pictures, then choose again."
        elif view.pupil or closed not in (None, role):
            self.flow.error = ("That eye still looks open. Keep your left eye closed or its camera covered "
                               "as you choose.")
        else:
            self.flow.match_left(role, now)

    def release_views(self) -> None:
        for choice in self.cards.values():
            choice.view.set_view(None)


class FitPage(Page):
    """Both eye views, until each camera sees its pupil well. Then the dots follow by themselves."""
    pupil_chosen = Signal(object, float, float)

    def __init__(self, flow: SetupFlow, env: SetupHost, options: FitOptions) -> None:
        super().__init__(flow, env)
        self.options = options
        self._add_words()
        self.cards = {role: GuideCard(role) for role in ("left_eye", "right_eye")}
        _add_eye_pair(self.body, self.cards)
        for guide_card in self.cards.values():
            guide_card.view.clicked.connect(self.pupil_chosen)

    @property
    def aiming(self) -> bool:
        """The wearer is pointing at a pupil with the arrow keys."""
        return any(guide_card.view.hasFocus() for guide_card in self.cards.values())

    def _show_eyes(self, status: FitStatus) -> None:
        for role, guide_card in self.cards.items():
            guide_card.show_eye(self.env.view(role), status["eyes"][role])

    def refresh(self, now_ns: int) -> Footer | None:
        flow, status = self.flow, self.flow.fit_status
        if status is None:
            return None
        self._write(status["heading"], status["lead"])
        self._show_eyes(status)
        if self.aiming:
            flow.stop_countdown()
            self.lead.setText("Use the arrow keys to aim at the dark center of your eye. Press Enter to select it.")
        steady = status["steady"] and self.env.views_ready()
        if flow.mode != "fit" and not self.env.has_mapping():
            return self._before_dots(now_ns, steady and self.options.can_start(), status["both_visible"])
        if steady and flow.mode == "setup":
            flow.finish()
        return Footer("Fit checked" if steady else "Waiting for two steady pupils", "Done", enabled=steady)

    def _before_dots(self, now_ns: int, ready: bool, both_visible: bool) -> Footer | None:
        """Count down to the dots while the wearer watches. None when they just started."""
        flow, options = self.flow, self.options
        counting = (both_visible and options.can_start() and flow.auto_start and self.isActiveWindow()
                    and not self.window().isMinimized())
        if not counting:
            flow.ready_since = None
        if (ready or counting) and not self.aiming:
            self._write("Next, follow the dots" if flow.mode == "setup" else "New camera match, new screen fit",
                        "Keep your head still. Follow the dots across all screens. Esc stops the fit."
                        if len(self.env.controller.displays) > 1 and options.fit_scope == "all" else
                        "Keep your head still. Look at each dot until it fills. Esc stops the fit.")
        if counting:
            if flow.ready_since is None:
                flow.ready_since = now_ns
            if ready and flow.countdown_left_ns(now_ns) <= 0:
                flow.continue_to_dots(options.fit_scope)
                return None
            return Footer(options.duration(), "Not yet")
        return Footer(options.duration() if ready or options.problem else "Waiting for two steady pupils",
                      "Start screen fit" if ready or not flow.auto_start else None, enabled=ready)

    def review(self, *, ready: bool, dots_lead: str) -> None:
        """The same eye views, opened from the screen step."""
        status = self.flow.fit_status
        if status is None:
            return
        self._show_eyes(status)
        if self.aiming:
            lead = "Aim with the arrow keys. Press Enter to select the pupil."
        elif ready:
            lead = dots_lead
        else:
            lead = "Click the dark center of your eye if the outline is missing or off."
        self._write("Ready for the dots" if ready else "Look straight ahead", lead)

    def press_next(self) -> None:
        flow = self.flow
        if flow.ready_since is not None:
            flow.stop_countdown()
        elif flow.mode == "fit":
            flow.proceed(steady=True)
        elif self.env.has_mapping():
            flow.finish()
        elif self.options.can_start():
            flow.continue_to_dots(self.options.fit_scope)

    def release_views(self) -> None:
        for guide_card in self.cards.values():
            guide_card.view.set_view(None)


class ResultPage(Page):
    """A page that can say the fit passed. The window then closes itself."""

    def _passed(self, heading: str, now_ns: int) -> Footer:
        flow = self.flow
        self._write(heading, self._next_steps())
        flow.successful = True
        if not self.env.controller.fit_saved:
            return Footer("Fit not saved. Check folder permissions.", "Close", back=False)
        flow.passed_since = flow.passed_since or now_ns
        if now_ns - flow.passed_since >= SHOW_PASS_NS:
            flow.finish()
        return Footer("EyeTrack stays on when this window closes.", "Close", back=False)

    def _next_steps(self) -> str:
        if not self.env.dot_shown():
            return "The dot is hidden. Turn it on in EyeTrack when you’re ready."
        coverage = self.env.coverage()
        return f"{coverage + '. ' if coverage else ''}Keep your head still and look around to try the dot."


class ScreenPage(ResultPage):
    """Before and after the dots: what they will do, why they stopped, or that they passed."""

    def __init__(self, flow: SetupFlow, env: SetupHost, options: FitOptions) -> None:
        super().__init__(flow, env)
        self.options = options
        self.picture = self._add_picture("screen")
        self.message = _centred(size=15, role="warning")
        self.body.addWidget(self.message)

    def refresh(self, now_ns: int) -> Footer | None:
        flow, options = self.flow, self.options
        if flow.screen_phase == "running":
            return None
        if options.using_saved:
            return self._offer_saved()
        self.picture.subject = "done" if flow.screen_phase == "passed" else "screen"
        if flow.screen_phase == "passed":
            _say(self.message, None)
            return self._passed("Screen check passed" if flow.checking else "Screen fit complete", now_ns)
        stops = "check" if options.quick_check else "fit"
        lead = f"Keep your head still. Look at each dot until it fills. Esc stops the {stops}."
        next_text = "Start"
        if flow.screen_phase == "intro":
            self._write(self._intro_heading(), lead)
            _say(self.message, flow.error or self._intro_reason())
        else:
            self._write("Screen check stopped" if flow.checking else "Screen fit stopped", lead)
            _say(self.message, self._why_it_stopped())
            next_text = "Start full fit" if flow.checking and not options.quick_check else "Try again"
        ready = options.can_start()
        return Footer(options.duration() if ready or options.problem or not self.env.controller.displays else
                      self._waiting_for(), next_text, enabled=ready, back=flow.mode == "setup" and not flow.reviewing)

    def _offer_saved(self) -> Footer:
        screens = "this screen" if self.options.fit_scope == "main" else "these screens"
        self._write("Use your saved fit", f"You’ve already set up {screens}. No dots needed.")
        _say(self.message, self.flow.error)
        return Footer(f"Now using: {self.env.coverage()}", "Use saved fit", back=False)

    def _intro_heading(self) -> str:
        if self.options.quick_check:
            return "Check your saved fit"
        return "Check your glasses" if self.env.fit_suspect() else "Fit the dot to your screen"

    def _intro_reason(self) -> str:
        if self.env.fit_suspect():
            return "Your glasses may have moved. Settle them on your nose. The dot is on hold."
        if not self.env.has_mapping():
            return ("Your saved fit doesn’t match this setup. Follow the dots once for this screen."
                    if self.options.saved_fit else "")
        return "" if self.options.quick_check else "A full fit replaces the old one only if it passes."

    def _why_it_stopped(self) -> str:
        flow = self.flow
        if flow.error:
            return flow.error
        if flow.screen_phase == "interrupted":
            return ("Both cameras are back. Try again to restart the dots from the beginning."
                    if self.env.assignment_confirmed() else
                    "The eye cameras stopped. Start again when they are back.")
        return flow.screen_message or "The fit did not pass. Try again."

    def _waiting_for(self) -> str:
        if not self.env.views_ready():
            return "Waiting for both pictures…"
        missing = [role for role, (_, point) in self.env.observations().items() if point is None]
        if missing and not self.flow.reviewing:
            eyes = SIDE_LABEL[missing[0]].lower() if len(missing) == 1 else "eyes"
            return f"Can’t see your {eyes}. Open Eye views to check."
        return "Look straight ahead so both cameras can see your eyes."

    def press_next(self) -> None:
        flow, options = self.flow, self.options
        if options.using_saved:
            options.use_saved()
            flow.finish()
        elif flow.can_start_dots:
            flow.start_screen_fit(options.fit_scope, check=options.quick_check)
        else:
            flow.proceed()


class DonePage(ResultPage):
    def __init__(self, flow: SetupFlow, env: SetupHost) -> None:
        super().__init__(flow, env)
        self._add_picture("done")
        self.body.addWidget(_centred("Click the eye near the clock for controls.", size=15, role="muted"))

    def refresh(self, now_ns: int) -> Footer:
        return self._passed("Screen fit complete", now_ns)
