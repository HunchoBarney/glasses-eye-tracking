"""First-run logic without widgets: find the cameras, confirm the left
picture, check the fit, and step through setup.

Nothing here opens a camera. Camera discovery reads only the enumeration list,
which never activates a feed. The OBSBOT is excluded by name before anything
else looks at it.
"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol, TypedDict

from . import CameraConfig, CameraIntrinsics, Orientation
from .camera_profile import EYE_ROLES
from .camera_settings import excluded, write_json
from .steady import Steady

if TYPE_CHECKING:
    from .app_controller import AppController
    from .capture import CameraInfo

Point = tuple[float, float]
SIDES = {"right_eye": "right", "left_eye": "left"}
RIG_PRODUCTS = {"vid_32e4&pid_9230", "vid_0c45&pid_6366"}
# This rig's mounted transforms, confirmed by the owner: right eye upright,
# left eye and scene camera turned 180 degrees. An existing profile wins.
RIG_ORIENTATIONS = {"right_eye": Orientation.IDENTITY, "left_eye": Orientation.ROTATE_180,
                    "world": Orientation.ROTATE_180}


def _key(device_id: str) -> str:
    return device_id.casefold()


def camera_family(camera: CameraInfo) -> tuple[str, ...]:
    """USB vendor and product (the first two parts of a Windows PnP path), or
    the name elsewhere. The two eye cameras share one; the scene camera does not."""
    return _family(camera.device_id, camera.name)


def _family(device_id: str, name: str = "") -> tuple[str, ...]:
    parts = _key(device_id).replace("#", "\\").split("\\")
    return tuple(parts[:2]) if len(parts) >= 2 and parts[0] == "usb" else (name.casefold(),)


def _rig_product(camera: CameraInfo) -> str | None:
    family = camera_family(camera)
    return family[1].split("&mi_")[0] if family[0] == "usb" and len(family) == 2 else None


@dataclass(frozen=True)
class CameraPlan:
    eyes: tuple[CameraInfo, ...] = ()
    world: CameraInfo | None = None
    problem: str | None = None
    from_profile: bool = False
    detected: int = 0
    scene_changed: bool = False
    missing_scene: CameraConfig | None = None

    @property
    def found(self) -> bool:
        return len(self.eyes) == 2 and self.problem is None


NO_EYE_CAMERAS = "No eye cameras found"
TOO_MANY_PAIRS = "More than two matching cameras are plugged in"


def plan_cameras(cameras: Iterable[CameraInfo], saved: Iterable[CameraConfig] | None = None) -> CameraPlan:
    """Pick the two eye cameras and the scene camera from an enumeration.

    The order of a new pair is provisional. Only the wearer can assign
    sides. Never treat an unrelated leftover webcam as the scene camera.
    """
    plugged = [camera for camera in cameras if not excluded(camera)]
    by_id = {_key(camera.device_id): camera for camera in plugged}
    configs = {config.role: config for config in saved or ()}
    in_place = {role: by_id.get(_key(config.device_instance_id)) for role, config in configs.items()}
    scene, world = configs.get("world"), in_place.get("world")

    eyes = tuple(camera for role in EYE_ROLES if (camera := in_place.get(role)) is not None)
    from_profile = len(eyes) == 2
    if not from_profile:
        if configs:
            families = {_family(configs[role].device_instance_id) for role in EYE_ROLES if role in configs}
            eligible = [camera for camera in plugged if camera_family(camera) in families and camera != world]
            eye_cameras = eligible
        else:
            eligible = plugged
            eye_cameras = [camera for camera in plugged if _rig_product(camera) in RIG_PRODUCTS]
        eyes, problem = _matching_pair(eligible, eye_cameras)
        if problem:
            return CameraPlan(problem=problem, detected=len(eye_cameras) if problem == NO_EYE_CAMERAS else 0)

    replacement = None if world else _replacement_scene(plugged, eyes, scene)
    return CameraPlan(eyes, world or replacement, from_profile=from_profile, detected=2,
                      scene_changed=replacement is not None and from_profile,
                      missing_scene=None if world or replacement else scene)


def _matching_pair(cameras: list[CameraInfo], eye_cameras: list[CameraInfo]
                   ) -> tuple[tuple[CameraInfo, ...], str | None]:
    """The only pair of eye cameras, or the reason there is none. Another pair
    with one shared name could be the glasses too, so it makes the choice unclear."""
    families: dict[tuple[str, ...], list[CameraInfo]] = {}
    for camera in cameras:
        families.setdefault(camera_family(camera), []).append(camera)
    pairs = [family for family in families.values() if len(family) == 2 and
             (family[0] in eye_cameras or family[0].name == family[1].name)]
    if len(pairs) > 1 or any(len(family) > 2 for family in families.values()):
        return (), TOO_MANY_PAIRS
    if not pairs or pairs[0][0] not in eye_cameras:
        return (), NO_EYE_CAMERAS
    first, second = sorted(pairs[0], key=lambda camera: _key(camera.device_id))
    if _key(first.device_id) == _key(second.device_id):
        return (), TOO_MANY_PAIRS
    return (first, second), None


def _replacement_scene(plugged: list[CameraInfo], eyes: tuple[CameraInfo, ...],
                       saved: CameraConfig | None) -> CameraInfo | None:
    """The only camera that completes the rig, and only of the saved scene camera's kind."""
    products = {_rig_product(camera) for camera in eyes}
    if len(products) != 1:
        return None
    others = [camera for camera in plugged if camera not in eyes and
              products | {_rig_product(camera)} == RIG_PRODUCTS]
    if len(others) != 1 or (saved and camera_family(others[0]) != _family(saved.device_instance_id)):
        return None
    return others[0]


def write_profile(path: str | Path, plan: CameraPlan, platform: str = "windows",
                  saved: Iterable[CameraConfig] | None = None) -> None:
    """Save the plan as a schema 3 camera profile. The first eye is a
    provisional right eye until the wearer confirms the pictures."""
    saved = tuple(saved or ())
    orientations = RIG_ORIENTATIONS | {config.role: config.orientation for config in saved}
    intrinsics = {_key(config.device_instance_id): config.intrinsics for config in saved}
    chosen = dict(zip(EYE_ROLES, plan.eyes))
    if plan.world:
        chosen["world"] = plan.world
    cameras = [_profile_entry(role, camera.device_id, orientations[role], intrinsics.get(_key(camera.device_id)))
               for role, camera in chosen.items()]
    if scene := plan.missing_scene:
        cameras.append(_profile_entry("world", scene.device_instance_id, scene.orientation, scene.intrinsics))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {"schema_version": 3, "platform": platform, "cameras": cameras})


def _profile_entry(role: str, device_id: str, orientation: Orientation,
                   intrinsics: CameraIntrinsics | None) -> dict[str, Any]:
    entry: dict[str, Any] = {"role": role, "device_instance_id": device_id, "orientation": orientation.name.lower()}
    if intrinsics is not None:
        entry["intrinsics"] = asdict(intrinsics)
    return entry


class WinkMatcher:
    """A one-sided gap can help check a picture selection, never assign a side."""
    WINK_NS = 500_000_000
    BASELINE_NS = 1_500_000_000
    OTHER_TRACKED = 0.8
    MIN_OTHER_SAMPLES = 5
    HISTORY_NS = 4_000_000_000
    MAX_GAP_NS = 150_000_000

    def __init__(self) -> None:
        self.samples: dict[str, deque[tuple[int, bool]]] = {role: deque() for role in EYE_ROLES}

    def reset(self) -> None:
        for samples in self.samples.values():
            samples.clear()

    def observe(self, role: str, tracked: bool, now_ns: int) -> None:
        samples = self.samples[role]
        if samples and now_ns <= samples[-1][0]:
            return
        if samples and now_ns - samples[-1][0] > self.MAX_GAP_NS:
            self.reset()
        samples.append((now_ns, bool(tracked)))
        while now_ns - samples[0][0] > self.HISTORY_NS:
            samples.popleft()

    def closed_eye(self, now_ns: int) -> str | None:
        """The stream with sustained pupil loss, not proof of a wink."""
        if any(not rows or now_ns - rows[-1][0] > self.MAX_GAP_NS for rows in self.samples.values()):
            return None
        for role in EYE_ROLES:
            samples = self.samples[role]
            last_tracked = next((stamp for stamp, tracked in reversed(samples) if tracked), None)
            if last_tracked is None or not samples or samples[-1][1]:
                continue
            loss_start = next(stamp for stamp, tracked in samples if stamp > last_tracked)
            if now_ns - loss_start < self.WINK_NS:
                continue
            if sum(tracked and loss_start - stamp <= self.BASELINE_NS
                   for stamp, tracked in samples) < self.MIN_OTHER_SAMPLES:
                continue
            other = [tracked for stamp, tracked in self.samples[EYE_ROLES[1 - EYE_ROLES.index(role)]]
                     if stamp >= loss_start]
            if len(other) >= self.MIN_OTHER_SAMPLES and sum(other) / len(other) >= self.OTHER_TRACKED:
                return role
        return None


# Fit check geometry, in the oriented (not mirrored) eye image, normalized 0-1.
BOX = (0.33, 0.28, 0.67, 0.68)
NEAR = 0.08
COVER_RADII = (0.05, 0.035)
SECTORS = 8

Color = Literal["success", "warning", "danger"]
View = Literal["clear", "close", "edge", "lid", "missing"]
"""How well a camera sees its pupil."""
VIEW_LABELS: dict[View, tuple[str, Color]] = {
    "clear": ("Clear view", "success"),
    "close": ("Almost there", "warning"),
    "edge": ("Pupil near the edge", "danger"),
    "lid": ("Pupil behind the lower lid", "danger"),
    "missing": ("Can't find the pupil", "danger"),
}
VIEW_AT: dict[str, View] = {"in": "close", "near": "close", "far": "edge", "lid": "lid", "none": "missing"}


class EyeStatus(TypedDict):
    view: View
    label: str
    color: Color
    box: Literal["success", "warning", "neutral"]
    covered: bool
    """The pupil has been seen in every direction."""
    guide: tuple[str, str]
    """An icon and one sentence on what to do."""


class FitStatus(TypedDict):
    eyes: dict[str, EyeStatus]
    ready: bool
    """Both views held steady and both eyes looked in every direction."""
    steady: bool
    both_visible: bool
    heading: str
    lead: str


class EyeFit:
    """One eye's fit: where the pupil sits against the target box, how often
    it is found, which directions it has been seen in, and one sentence of
    guidance. The view changes only after the new one holds (no flicker)."""
    RATE_NS = 1_500_000_000
    VIEW_HOLD_NS = 600_000_000
    SECTOR_HITS = 2
    LID_RATE = 0.6

    def __init__(self, role: str) -> None:
        self.role, self.side = role, SIDES[role]
        self.samples: deque[tuple[int, bool]] = deque()
        self.good = Steady()
        self.view: View | None = None
        self._next_view: View | None = None
        self._next_since = 0
        self.hits = [0] * SECTORS
        self.centres: deque[Point] = deque(maxlen=120)
        self.last_point: Point | None = None
        self.last_point_ns: int | None = None

    @property
    def covered(self) -> bool:
        return all(hits >= self.SECTOR_HITS for hits in self.hits)

    def rate(self, now_ns: int, window_ns: int = RATE_NS) -> float:
        recent = [tracked for stamp, tracked in self.samples if now_ns - stamp <= window_ns]
        return sum(recent) / len(recent) if len(recent) >= 5 else 0.0

    @staticmethod
    def place(point: Point | None) -> str:
        if point is None:
            return "none"
        x, y = point
        dx = max(BOX[0] - x, 0.0, x - BOX[2])
        dy = max(BOX[1] - y, 0.0, y - BOX[3])
        outside = math.hypot(dx, dy)
        return "in" if outside == 0 else "near" if outside <= NEAR else "far"

    def observe(self, point: Point | None, now_ns: int) -> None:
        if self.samples and now_ns <= self.samples[-1][0]:
            return
        self.samples.append((now_ns, point is not None))
        while now_ns - self.samples[0][0] > 2 * self.RATE_NS:
            self.samples.popleft()
        if point is not None:
            self.last_point, self.last_point_ns = point, now_ns
        good = self.good.update(point is not None and self.place(point) == "in", now_ns)
        if good and point is not None:
            self._cover(point)

    def _cover(self, point: Point) -> None:
        """Count the direction the eye looks in, away from where it usually rests."""
        if self.place(point) == "in":
            self.centres.append(point)
        xs, ys = sorted(p[0] for p in self.centres), sorted(p[1] for p in self.centres)
        centre = xs[len(xs) // 2], ys[len(ys) // 2]
        # Displayed like a mirror, so screen-left is image-right.
        dx, dy = centre[0] - point[0], point[1] - centre[1]
        if math.hypot(dx / COVER_RADII[0], dy / COVER_RADII[1]) >= 1:
            angle = math.atan2(dy, dx) + math.pi / 2 + math.pi / SECTORS
            self.hits[int(angle // (2 * math.pi / SECTORS)) % SECTORS] += 1

    def _where(self, now_ns: int) -> tuple[str, Point | None]:
        point = self.last_point if self.last_point_ns and now_ns - self.last_point_ns <= 1e9 else None
        place = self.place(point)
        if point is not None and self.rate(now_ns) < self.LID_RATE and point[1] >= BOX[3] - 0.05:
            place = "lid"
        return place, point

    def status(self, now_ns: int) -> EyeStatus:
        place, point = self._where(now_ns)
        good = (self.good.value and place == "in" and self.last_point_ns is not None and
                now_ns - self.last_point_ns <= 250_000_000)
        view = self._steady_view("clear" if good else VIEW_AT[place], now_ns)
        label, color = VIEW_LABELS[view]
        return {"view": view, "label": label, "color": color,
                "box": "success" if good else "warning" if place in ("near", "in") else "neutral",
                "covered": self.covered, "guide": self.guide(good, place, point)}

    def _steady_view(self, view: View, now_ns: int) -> View:
        """Good news shows at once. A new problem replaces the last one only after it holds."""
        if self.view is None or "clear" in (view, self.view):
            self.view = view
        elif view not in (self.view, self._next_view):
            self._next_view, self._next_since = view, now_ns
        elif view == self._next_view and now_ns - self._next_since >= self.VIEW_HOLD_NS:
            self.view = view
        if view == self.view:
            self._next_view = None
        return self.view

    def guide(self, good: bool, place: str, point: Point | None) -> tuple[str, str]:
        side = self.side
        if good:
            return "check", "Pupil inside the box"
        if place == "in":
            return "eye", "Look straight ahead for a moment."
        if point is None:
            return "eye", f"Check the {side} camera view. Click the pupil if you can see it."
        centre = ((BOX[0] + BOX[2]) / 2, (BOX[1] + BOX[3]) / 2)
        # Mirrored like a selfie: the nose is to the right of the left eye.
        nose = 1 if self.role == "left_eye" else -1
        dx_screen, dy = centre[0] - point[0], point[1] - centre[1]
        if place == "lid" or dy > 0.06:
            return "up", f"Raise the {side} camera slightly to see over the lower lid."
        if dy < -0.06:
            return "down", f"Lower the {side} camera a little on the side rail"
        if dx_screen * nose > 0:
            return ("right" if nose > 0 else "left"), f"Slide the {side} arm toward your nose along the top bar"
        return ("left" if nose > 0 else "right"), f"Slide the {side} arm toward your ear along the top bar"


class FitCheck:
    """Steady detection with both pupils inside the boxes, not a gaze test."""
    CONFIDENCE = 0.75
    SETTLE_NS = 350_000_000
    HOLD_NS = 2_000_000_000

    def __init__(self) -> None:
        self.eyes = {role: EyeFit(role) for role in EYE_ROLES}
        self._confident_since: int | None = None

    def observe(self, role: str, point: Point | None, now_ns: int) -> None:
        self.eyes[role].observe(point, now_ns)

    def status(self, now_ns: int) -> FitStatus:
        eyes = {role: fit.status(now_ns) for role, fit in self.eyes.items()}
        both_good = all(eye["box"] == "success" for eye in eyes.values())
        confident = both_good and all(fit.rate(now_ns, 1_000_000_000) >= self.CONFIDENCE for fit in self.eyes.values())
        if not confident:
            self._confident_since = None
        elif self._confident_since is None:
            self._confident_since = now_ns
        elapsed = now_ns - self._confident_since if self._confident_since is not None else 0
        held = elapsed >= self.HOLD_NS
        if held:
            heading, lead = "Both eyes look good", ("Both cameras can see your pupils. This checks the view, "
                                                    "not where you look.")
        elif both_good:
            heading, lead = "Look straight ahead", "Keep your head still while we check both eyes."
        else:
            heading, lead = "Center your pupils", ("Move the cameras until both eyes say clear. "
                                                   "Click a pupil to fix its outline.")
        return {"eyes": eyes, "ready": held and all(eye["covered"] for eye in eyes.values()), "steady": held,
                "both_visible": elapsed >= self.SETTLE_NS, "heading": heading, "lead": lead}


Mode = Literal["setup", "fit", "match", "screen"]
Step = Literal["connect", "match", "fit", "screen", "done"]
MatchPhase = Literal["starting", "waiting", "swapping", "matched"]
ScreenPhase = Literal["intro", "running", "passed", "failed", "interrupted"]
"""The dots of the screen step. "interrupted" means the cameras stopped under them."""

STEPS: tuple[Step, ...] = ("connect", "match", "fit", "screen", "done")
MODE_STEPS: dict[Mode, tuple[Step, ...]] = {"setup": STEPS, "fit": ("fit",), "match": ("match",),
                                            "screen": ("screen",)}


class Swap(NamedTuple):
    """The sides after a swap, and the plugs they were seen on. A replug in between makes it worthless."""
    profile: tuple[CameraConfig, ...]
    connections: dict[str, str | None]


class SetupEnv(Protocol):
    """Everything the flow asks of the app, so it runs in tests without cameras or widgets."""
    controller: AppController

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
    """The setup window's state, driven by tick(); every effect goes through
    env (cameras, runtime, wearer store), so the flow runs in tests unchanged.

    mode "setup" walks every step; "fit" is the tray's Check fit; "match"
    rechecks the pictures; "screen" re-runs Fit to screen.
    """
    POLL_NS = 1_000_000_000
    MATCHED_NS = 1_200_000_000
    COUNTDOWN_NS = 3_000_000_000

    def __init__(self, env: SetupEnv, *, mode: Mode = "setup", name: str = "") -> None:
        self.env, self.mode = env, mode
        self.steps = MODE_STEPS[mode]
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
        self.match_skipped = False
        self.pending_swap: Swap | None = None
        """What the app needs to check the swap, once the cameras are back."""
        self.return_to: Step | None = None
        self.auto_start = mode == "setup"
        self.ready_since: int | None = None
        """When the countdown to the dots began."""
        self.successful = False
        self.passed_since: int | None = None
        if self.step == "match":
            self._enter_match(force=True)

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

    def set_name(self, name: str) -> None:
        self.name, self.name_error, self.error = name, None, None

    def proceed_from_profile(self) -> None:
        self._enter_match()

    def recover_identity(self) -> None:
        self.return_to = self.step
        self.ready_since = None
        self._enter_match(force=True)

    def reconnect_pair(self, plan: CameraPlan) -> None:
        self.reset_camera_evidence()
        self.mode, self.steps, self.step = "setup", STEPS, "connect"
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

    def _observations(self, now_ns: int) -> Iterator[tuple[str, Point | None]]:
        for role, (sequence, point) in self.env.observations().items():
            if self._sequences.get(role) == sequence:
                continue
            self._sequences[role] = sequence
            yield role, point

    def _enter_match(self, force: bool = False) -> None:
        self.step, self.match_phase, self._phase_ns = "match", "starting", None
        self.match_skipped = False
        self.matcher.reset()
        self._sequences.clear()
        self.pending_swap = None
        self._force_match = force

    def tick(self, now_ns: int) -> None:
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
            self.match_phase, self.match_skipped = "matched", True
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
                self.mode, self.steps = "match", ("match", "fit", "screen")
        elif self.mode != "match":
            self.step = "fit"
        elif self.env.fit_suspect():
            self.steps, self.step = ("match", "screen"), "screen"
            return
        elif self.env.has_mapping():
            self.finish()
            return
        else:
            self.steps, self.step = ("match", "fit", "screen"), "fit"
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
        self.finished = self.successful = True
        self.env.finish()

    def back(self) -> None:
        self.ready_since = None
        self.auto_start = False
        if self.return_to:
            return
        position = self.steps.index(self.step)
        if position == 0:
            return
        previous = self.steps[position - 1]
        if previous == "match" and self.match_skipped:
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

    def undo_pass(self) -> None:
        """The dots that passed no longer count, for example after a replug."""
        self.step, self.screen_phase, self.successful = "screen", "intro", False
        self.passed_since = None
        self.checking = False
