"""What setup learns from the eye pictures: which eye is closed, and whether each camera sees its pupil well."""
from __future__ import annotations

import math
from collections import deque
from typing import Literal, TypedDict

from .camera_profile import EYE_ROLES
from .steady import Steady

Point = tuple[float, float]
SIDES = {"right_eye": "right", "left_eye": "left"}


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
