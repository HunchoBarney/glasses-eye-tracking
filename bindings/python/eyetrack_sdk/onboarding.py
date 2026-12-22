"""The steps of setup, without widgets."""
from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol

from .camera_plan import CameraPlan, plan_cameras
from .eye_check import FitCheck, FitStatus, Point, WinkMatcher

if TYPE_CHECKING:
    from .app_state import ConnectionName
    from .camera_profile import CameraConfig
    from .capture import CameraInfo

Mode = Literal["setup", "fit", "match", "screen"]
Step = Literal["connect", "match", "fit", "screen", "done"]
MatchPhase = Literal["starting", "waiting", "swapping", "matched", "skipped"]
"""The pictures of the match step. "skipped" means the wearer had matched these cameras before."""
ScreenPhase = Literal["intro", "running", "passed", "failed", "interrupted"]
"""The dots of the screen step. "interrupted" means the cameras stopped under them."""
Trouble = Literal["paused", "failed", "silent"]
"""Why a step that needs the cameras has to wait: the wearer paused them, they failed, or they send no pictures."""

STEPS: tuple[Step, ...] = ("connect", "match", "fit", "screen", "done")
MODE_STEPS: dict[Mode, tuple[Step, ...]] = {"setup": STEPS, "fit": ("fit",), "match": ("match", "fit", "screen"),
                                            "screen": ("screen",)}


class Swap(NamedTuple):
    """The sides after a swap, and the plugs they were seen on. A replug in between makes it worthless."""
    profile: tuple[CameraConfig, ...]
    connections: dict[str, str | None]


class SetupEnv(Protocol):
    """Everything the flow asks of the app, so it runs in tests without cameras or widgets."""

    def cameras(self) -> tuple[CameraInfo, ...] | None: ...
    def saved_profile(self) -> tuple[CameraConfig, ...] | None: ...
    def wearer_name(self, name: str) -> str: ...
    def default_wearer_name(self) -> str: ...
    def begin(self, plan: CameraPlan, name: str) -> None: ...
    def has_mapping(self) -> bool: ...
    def fit_suspect(self) -> bool: ...
    def assignment_confirmed(self) -> bool: ...
    def views_ready(self) -> bool: ...
    def observations(self) -> dict[str, tuple[int, Point | None]]: ...
    def swap_eyes(self) -> Swap: ...
    def swap_matches(self, pending: Swap) -> bool: ...
    def confirm_eyes(self) -> None: ...
    def start_screen_fit(self, scope: str, check: bool) -> None: ...
    def screen_fit_state(self) -> tuple[ScreenPhase, str | None]: ...
    def finish(self) -> None: ...


class SetupFlow:
    """The setup window's state. Only this class changes it: the window and its pages read it, call
    follow_cameras() and tick() on every frame, and pass on what the wearer does. Every effect goes
    through env (cameras, runtime, wearer store), so the flow runs in tests unchanged.

    mode "setup" walks every step; "fit" is the tray's Check fit; "match"
    rechecks the pictures, and goes on only without a usable fit; "screen" re-runs Fit to screen.
    """
    POLL_NS = 1_000_000_000
    MATCHED_NS = 1_200_000_000
    COUNTDOWN_NS = 3_000_000_000
    SHOW_PASS_NS = 2_500_000_000
    """How long a passed fit stays on screen before the window closes itself."""
    NO_PICTURES_NS = 4_000_000_000
    """How long to wait for two live pictures before offering a reconnect."""

    def __init__(self, env: SetupEnv, *, mode: Mode = "setup", name: str = "") -> None:
        self.env, self.mode = env, mode
        self.step: Step = self.steps[0]
        self.name = name
        self.name_error: str | None = None
        self.default_name = name or env.default_wearer_name()
        self.plan: CameraPlan | None = None
        self._polled_ns: int | None = None
        self.matcher, self.fit = WinkMatcher(), FitCheck()
        self.match_phase: MatchPhase = "starting"
        self._phase_ns: int | None = None
        self._sequences: dict[str, int] = {}
        self.session: str | None = None
        """The camera session the pictures come from."""
        self._cameras: ConnectionName | Literal["paused"] = "stopped"
        self.trouble: Trouble | None = None
        self._no_pictures_since: int | None = None
        self.fit_status: FitStatus | None = None
        self.screen_phase: ScreenPhase = "intro"
        self.screen_message: str | None = None
        self.checking = False
        """The dots only check the saved fit. They do not replace it."""
        self.reviewing = False
        """The eye views are open from the screen step."""
        self.error: str | None = None
        self.finished = False
        self._force_match = False
        self.pending_swap: Swap | None = None
        """What the app needs to check the swap, once the cameras are back."""
        self.return_to: Step | None = None
        self.auto_start = mode == "setup"
        self.ready_since: int | None = None
        """When the countdown to the dots began."""
        self._pass_shown_since: int | None = None
        if self.step == "match":
            self._enter_match(force=True)

    @property
    def steps(self) -> tuple[Step, ...]:
        return MODE_STEPS[self.mode]

    @property
    def can_continue(self) -> bool:
        if self.step == "connect":
            return self.plan is not None and self.plan.found
        if self.step == "match":
            return self.match_phase == "matched"
        if self.step == "fit":
            return bool(self.fit_status and self.fit_status["ready"])
        if self.step == "screen":
            return self.screen_phase == "passed"
        return True

    @property
    def can_start_dots(self) -> bool:
        """On the screen step, with no dots running and none just passed."""
        return self.step == "screen" and self.screen_phase in ("intro", "failed", "interrupted")

    @property
    def successful(self) -> bool:
        """The fit passed, or the wearer needed nothing more."""
        return self.finished or self.step == "done" or self.screen_phase == "passed"

    @property
    def interrupted(self) -> bool:
        """The cameras are paused or have failed."""
        return self._cameras in ("paused", "error")

    def set_name(self, name: str) -> None:
        self.name, self.name_error, self.error = name, None, None

    def explain(self, problem: str | None) -> None:
        """What went wrong with the wearer's last action. None when they act again."""
        self.error = problem

    def proceed_from_profile(self) -> None:
        """Everyday start with the saved cameras. No dots begin before the wearer asks."""
        self.auto_start = False
        self._enter_match()

    def follow_cameras(self, session: str, state: ConnectionName | Literal["paused"]) -> None:
        """Forget what the eyes showed before the cameras stopped or were reopened, and go back
        when a replug or a new screen layout undid a step that had passed."""
        self._cameras = state
        reopened = session != self.session
        if reopened or (self.interrupted and self.trouble is None):
            self.reset_camera_evidence(restarting_swap=reopened and not self.interrupted)
            self.session = session
        if self.interrupted:
            self._pass_shown_since = None
        if state != "connected":
            return
        confirmed = self.env.assignment_confirmed()
        if self.screen_phase == "passed" and not (confirmed and self.env.has_mapping()):
            self._undo_pass()
        if self.step in ("fit", "screen") and self.screen_phase != "running" and not confirmed:
            self.recover_identity()

    def recover_identity(self) -> None:
        self.return_to = self.step
        self.ready_since = None
        self._enter_match(force=True)

    def reconnect_pair(self, plan: CameraPlan) -> None:
        self.reset_camera_evidence()
        self.mode, self.step = "setup", "connect"
        self.screen_phase, self.return_to = "intro", None
        self.plan, self._polled_ns = plan, None
        self.error = "The camera connections changed. Start to check the new pair."

    def rescan(self) -> None:
        """Look for the cameras again on the next tick."""
        self.plan = self._polled_ns = None

    def reset_camera_evidence(self, *, restarting_swap: bool = False) -> None:
        self.matcher.reset()
        self._sequences.clear()
        self.fit, self.fit_status = FitCheck(), None
        self.ready_since = None
        if self.step == "match" and not (restarting_swap and self.match_phase == "swapping"):
            self._enter_match(force=self._force_match)

    def toggle_review(self) -> None:
        self.reviewing = not self.reviewing
        self.reset_camera_evidence()

    def hide_views(self) -> None:
        self.reviewing = False

    def _observations(self, now_ns: int) -> Iterator[tuple[str, Point | None]]:
        for role, (sequence, point) in self.env.observations().items():
            if self._sequences.get(role) == sequence:
                continue
            self._sequences[role] = sequence
            yield role, point

    def _enter_match(self, force: bool = False) -> None:
        self.step, self.match_phase, self._phase_ns = "match", "starting", None
        self.matcher.reset()
        self._sequences.clear()
        self.pending_swap = None
        self._force_match = force

    def tick(self, now_ns: int) -> None:
        try:
            self._tick_step(now_ns)
        except (ValueError, RuntimeError, OSError) as error:
            self.matcher.reset()
            self.error = str(error)
        if self.step == "fit" and self.mode != "fit" and self.env.assignment_confirmed() and self.env.fit_suspect():
            self.ready_since = None
            self.mode = self.step = "screen"
        self.trouble = self._find_trouble(now_ns)

    def _tick_step(self, now_ns: int) -> None:
        if self.step == "connect":
            self._look_for_cameras(now_ns)
        elif self.step == "match":
            self._tick_match(now_ns)
        elif self.step == "screen" and self.screen_phase == "running":
            phase, message = self.env.screen_fit_state()
            if phase != "running":
                self.screen_phase, self.screen_message = phase, message
                if phase == "passed" and self.mode == "setup":
                    self.step = "done"
        if self.step == "fit" or self.reviewing:
            self._update_fit(now_ns)

    def _find_trouble(self, now_ns: int) -> Trouble | None:
        needs_cameras = self.step in ("match", "fit", "screen")
        if not needs_cameras or self.interrupted or self.env.views_ready():
            self._no_pictures_since = None
        elif self._no_pictures_since is None:
            self._no_pictures_since = now_ns
        if not needs_cameras or self.screen_phase == "running":
            return None
        if self.interrupted:
            return "paused" if self._cameras == "paused" else "failed"
        silent = self._no_pictures_since is not None and now_ns - self._no_pictures_since >= self.NO_PICTURES_NS
        return "silent" if silent else None

    def _look_for_cameras(self, now_ns: int) -> None:
        if self._polled_ns is not None and now_ns - self._polled_ns < self.POLL_NS:
            return
        cameras = self.env.cameras()
        if cameras is None:
            return
        self._polled_ns = now_ns
        try:
            saved = self.env.saved_profile()
        except OSError:
            return  # Not known yet. Without the saved pair, these cameras would look like new ones.
        self.plan = plan_cameras(cameras, saved)

    def _update_fit(self, now_ns: int) -> None:
        for role, point in self._observations(now_ns):
            self.fit.observe(role, point, now_ns)
        self.fit_status = self.fit.status(now_ns)

    def _tick_match(self, now_ns: int) -> None:
        if not self._force_match and self.match_phase != "matched" and self.env.assignment_confirmed():
            self.match_phase = "skipped"
            self._advance()
        elif self.match_phase == "matched":
            if self._phase_ns is None or now_ns - self._phase_ns >= self.MATCHED_NS:
                self.proceed()
        elif not self.env.views_ready():
            if self.match_phase == "waiting":
                self.matcher.reset()
                self._sequences.clear()
                self.match_phase = "starting"
        elif self.match_phase == "swapping":
            self._finish_swap(now_ns)
        else:
            if self.match_phase == "starting":
                self.match_phase, self._phase_ns = "waiting", now_ns
            for role, point in self._observations(now_ns):
                self.matcher.observe(role, point is not None, now_ns)

    def _finish_swap(self, now_ns: int) -> None:
        if self.pending_swap is not None and not self.env.swap_matches(self.pending_swap):
            self._enter_match(force=True)
            self.error = "We couldn’t verify the new connection. Choose your left picture again."
        else:
            self._confirm(now_ns)

    def match_left(self, role: str, now_ns: int) -> None:
        if self.match_phase != "waiting" or not self.env.views_ready():
            return
        self.error = None
        if role == "left_eye":
            self._confirm(now_ns)
        elif role == "right_eye":
            self.pending_swap = self.env.swap_eyes()
            self.match_phase = "swapping"
            self.matcher.reset()

    def _confirm(self, now_ns: int) -> None:
        try:
            self.env.confirm_eyes()
        except (ValueError, RuntimeError, OSError) as error:
            self._enter_match(force=True)
            self.error = str(error)
            return
        self.error = self.pending_swap = None
        self.match_phase, self._phase_ns = "matched", now_ns

    def _advance(self) -> None:
        if self.step == "match":
            self._leave_match()
            return
        position = self.steps.index(self.step)
        if position + 1 >= len(self.steps):
            self.finish()
            return
        self.step = self.steps[position + 1]
        if self.step == "match":
            self._enter_match(force=False)
        elif self.step == "fit":
            self.fit, self._sequences = FitCheck(), {}

    def _leave_match(self) -> None:
        """Back to the step the match interrupted, or on to whatever the wearer still needs."""
        if self.return_to:
            self.step, self.return_to = self.return_to, None
            if self.step == "fit" and self.mode == "fit" and not self.env.has_mapping():
                self.mode = "match"
        elif self.mode == "match" and self.env.fit_suspect():
            self.step = "screen"
            return
        elif self.mode == "match" and self.env.has_mapping():
            self.finish()
            return
        else:
            self.step = "fit"
        self.fit, self.fit_status, self._sequences = FitCheck(), None, {}

    def proceed(self, *, steady: bool = False) -> None:
        """Continue, or Finish on the last step. A steady pair can go straight
        to screen fit; the full sweep is optional, never the screen checks."""
        if self.step == "connect":
            try:
                self.name = self.env.wearer_name(self.name.strip() or self.default_name)
            except ValueError as error:
                self.name_error = str(error)
                return
            if self.plan and self.plan.found:
                self.env.begin(self.plan, self.name)
                self._advance()
            return
        if self.can_continue or (self.step == "fit" and steady and self.fit_status and self.fit_status["steady"]):
            self._advance()

    def finish(self) -> None:
        """Setup is over. The window closes."""
        self.finished = True
        self.env.finish()

    def show_pass(self, now_ns: int) -> None:
        """The wearer sees that the fit passed. Setup ends by itself soon after."""
        self._pass_shown_since = self._pass_shown_since or now_ns
        if now_ns - self._pass_shown_since >= self.SHOW_PASS_NS:
            self.finish()

    def back(self) -> None:
        self.ready_since = None
        self.auto_start = False
        if self.return_to:
            return
        position = self.steps.index(self.step)
        if position == 0:
            return
        previous = self.steps[position - 1]
        if previous == "fit" and self.mode == "match" and self.env.fit_suspect():
            previous = "match"  # The pictures led straight to the dots.
        if previous == "match" and self.match_phase == "skipped":
            previous = self.steps[position - 2]
        if previous == "match":
            self._enter_match(force=True)
        else:
            self.step = previous
            if previous == "fit":
                self.fit, self._sequences = FitCheck(), {}
        if self.step == "screen":
            self.screen_phase = "intro"

    def stop_countdown(self) -> None:
        self.auto_start = False
        self.ready_since = None

    def count_down(self, now_ns: int, scope: str, *, watching: bool, ready: bool) -> None:
        """Start the dots after a countdown, for a wearer who watches it and whose pupils are found."""
        if not watching or not self.auto_start:
            self.ready_since = None
            return
        if self.ready_since is None:
            self.ready_since = now_ns
        if ready and self.countdown_left_ns(now_ns) <= 0:
            self.continue_to_dots(scope)

    def countdown_left_ns(self, now_ns: int) -> int:
        return self.COUNTDOWN_NS if self.ready_since is None else self.COUNTDOWN_NS - (now_ns - self.ready_since)

    def continue_to_dots(self, scope: str) -> None:
        """From a steady fit check straight to the dots."""
        self.ready_since = None
        self.proceed(steady=True)
        if self.step == "screen":
            self.start_screen_fit(scope)

    def start_screen_fit(self, scope: str = "main", *, check: bool = False) -> None:
        self.checking, self.reviewing = check, False
        try:
            self.env.start_screen_fit(scope, check)
        except (ValueError, RuntimeError, OSError) as error:
            self.screen_phase, self.screen_message = "failed", str(error)
            return
        self.screen_phase, self.screen_message = "running", None

    def _undo_pass(self) -> None:
        """The dots that passed no longer count, for example after a replug."""
        self.step, self.screen_phase = "screen", "intro"
        self._pass_shown_since = None
        self.checking = False
