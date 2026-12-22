"""How well the head movement preview keeps gaze on target, on simulated images only.

A wearer 680 mm from a 27-inch display is fitted once with the head still. Then the
head moves as the case says, and the same eye and scene images go to a session
without the preview and to one with it. No camera, files, input or desktop.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings/python"))

from eyetrack_sdk import Orientation, PixelFormat
from eyetrack_sdk.capture import CapturedFrame
from eyetrack_sdk.desktop import Display
from eyetrack_sdk.dot_presenter import DotPresenter
from eyetrack_sdk.head_motion import HeadMotion
from eyetrack_sdk.samples import CameraRole, ClockDomain, FrameMetadata, SourceKind, Timestamp
from eyetrack_sdk.screen_pose import ScreenTracker, scene_image, tags
from eyetrack_sdk.tracking import CalibrationSession, EyeObservation

DISPLAY = Display("main", 0, 0, 2560, 1440, True)
FRAME = 33_333_333
MS = 1_000_000
CORRECT_PX, CORRECT_RIM_PX = 48, 2

# Millimetres, from the point between the eyes: +x right, +y down, +z forward.
LIT_WIDTH, LIT_HEIGHT, DISTANCE = 600, 337.5, 680
RIM = np.array([[-308, -177, DISTANCE], [308, -177, DISTANCE], [308, 185, DISTANCE], [-308, 185, DISTANCE]])
NECK = np.array([0, 75, -100])
SCENE_CAMERA = [0, -27, 31]
EYES_X = (32, -32)  # Right eye first, as everywhere in the SDK.
PUPIL_ORBIT = 12  # How far the pupil sits from the eye's centre of rotation.

# Eye images, in shares of their width.
IMAGE_PER_MM, PUPIL_NOISE, SLIP = .022, .00055, .035

# Grey levels of the drawn scene, and the drawn display in its own pixels.
WALL, DARK_WALL, BEZEL, COVER = 135, 22, 14, 110
PANEL_WIDTH, PANEL_HEIGHT, BORDER = 986, 579, 13


@dataclass(frozen=True)
class Case:
    """What happens after the fit. Head angles are amplitudes in degrees, times in seconds."""
    yaw: float = 0
    yaw_hz: float = .55
    pitch: float = 0
    shifts: bool = False  # The head moves sideways, up and forward as well.
    pursuit: bool = False  # The eyes follow a moving target instead of resting on one word.
    slipped_eyes: tuple[int, ...] = ()
    content: str = "page"
    wall: int = WALL
    neighbour_gap: int | None = None  # Another display to the right, this many panel pixels away.
    covered: tuple[tuple[float, float], ...] = ()
    cover: str = "all"  # Or only the middle of the top side, or the top left corner.
    scene_delay: float = .002
    lens_warp: float = 0
    uneven_timing: bool = False  # Eyes and scene arrive at drifting offsets.


_MIXED = Case(yaw=8, pitch=5, pursuit=True)
_TWICE = ((.32, .92), (2.0, 2.48))
CASES = {
    "still": Case(),
    "eyes": Case(pursuit=True),
    "turn": Case(yaw=8),
    "nod": Case(pitch=5),
    "both": _MIXED,
    "translate": Case(shifts=True),
    "scroll": Case(content="scroll"),
    "video": Case(content="video"),
    "border": Case(content="border"),
    "cover": Case(yaw=8, covered=((.8, .94),)),
    "loss": Case(yaw=8, covered=((.8, 1.6),)),
    "arm": Case(slipped_eyes=(0,)),
    "slip": Case(slipped_eyes=(0, 1)),
    "dark": Case(wall=DARK_WALL),
    "fast": Case(yaw=18, yaw_hz=1.4),
    "late": Case(yaw=8, scene_delay=.035),
    "lens": Case(yaw=8, lens_warp=.06),
    "async": replace(_MIXED, uneven_timing=True),
    "partial": replace(_MIXED, covered=_TWICE, cover="top"),
    "corner": replace(_MIXED, covered=_TWICE, cover="corner"),
    "adjacent": Case(yaw=8, neighbour_gap=10),
    "touching": Case(yaw=8, neighbour_gap=0),
    "reverse": Case(yaw=8, covered=((.31, .51),)),
}


def timestamp(ns: int) -> Timestamp:
    return Timestamp(int(ns), 1, ClockDomain.HOST_MONOTONIC, True)


def head_pose(name: str, t: float) -> tuple[np.ndarray, np.ndarray]:
    """The head's rotation, turning about the neck, and where that puts the point between the eyes."""
    case = CASES[name]
    side, nod = math.sin(2 * math.pi * .55 * t), math.sin(2 * math.pi * .43 * t)
    yaw = case.yaw * math.sin(2 * math.pi * case.yaw_hz * t)
    rotation = cv2.Rodrigues(np.radians([case.pitch * nod, yaw, 0.]))[0]
    shift = np.array([65 * side, 30 * nod, 80 * nod]) if case.shifts else np.zeros(3)
    return rotation, NECK - rotation @ NECK + shift


def target(name: str, t: float) -> tuple[float, float]:
    if CASES[name].pursuit:
        return .5 + .14 * math.sin(3 * t), .5 + .125 * math.sin(2 * t)
    return .538, .454


def screen_corners(name: str, t: float) -> np.ndarray:
    """The display's outer corners in the 1280 x 720 scene image of a 90-degree lens."""
    rotation, origin = head_pose(name, t)
    seen = (RIM - origin) @ rotation - SCENE_CAMERA
    return np.float32(seen[:, :2] / seen[:, 2:] * 640 + [640, 360])


def eyes(name: str, t: float, point: tuple[float, float], ns: int, rng: np.random.Generator) -> list[EyeObservation]:
    """Where both eye cameras see the pupils of someone looking at a point on the display."""
    rotation, origin = head_pose(name, t)
    fixation = np.array([(point[0] - .5) * LIT_WIDTH, (point[1] - .5) * LIT_HEIGHT, DISTANCE])
    result = []
    for eye, x in enumerate(EYES_X):
        direction = rotation.T @ (fixation - origin) - [x, 0, 0]
        pupil = PUPIL_ORBIT * direction / np.linalg.norm(direction)
        image = .5 + IMAGE_PER_MM * pupil[:2] + rng.normal(0, PUPIL_NOISE, 2)
        if eye in CASES[name].slipped_eyes:
            image[0] += SLIP
        result.append(EyeObservation(ns, timestamp(ns), SourceKind.SIMULATED, tuple(image), .9))
    return result


def fit() -> CalibrationSession:
    """A session that has been through the real quick fit with the head still."""
    session = CalibrationSession(None, source_kind=SourceKind.SIMULATED)
    session.start(DISPLAY.width, DISPLAY.height, guided=True, mode="quick")
    rng = np.random.default_rng(810)
    for n in range(1800):
        if session.stage == "live":
            return session
        if not session.target or session.paused:
            break
        ns = (n + 1) * FRAME
        session.present_target(session.target_token, ns)
        session.tick(eyes("still", 0, session.target, ns, rng), timestamp(ns))
    raise RuntimeError(session.message)


def _warp_map(strength: float) -> np.ndarray:
    centre = np.float32([640, 360])
    grid = np.indices((720, 1280), np.float32)[::-1].transpose(1, 2, 0) - centre
    grid = grid * (1 + strength * (grid**2).sum(axis=2, keepdims=True) / 640**2)
    grid += centre
    return grid


class Scene:
    """Draws what the scene camera sees, with blur and noise."""

    def __init__(self, seed: int = 33, *, distortion: float = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.warp = _warp_map(distortion) if distortion else None
        self.projected: np.ndarray | None = None  # The true rim of the last image, at the tracker's scale.
        self.codes = np.full((540, 960), 36, np.uint8)
        for (x, y), tag in zip(((96, 54), (864, 54), (864, 486), (96, 486)), tags()):
            self.codes[y-49:y+49, x-49:x+49] = 255
            self.codes[y-35:y+35, x-35:x+35] = cv2.resize(tag, (70, 70), interpolation=cv2.INTER_NEAREST)
        self.page = np.full((540, 960), 224, np.uint8)
        for y in range(25, 540, 27):
            cv2.putText(self.page, "Stationary text   word   |   reading a line on the monitor",
                        (20, y), cv2.FONT_HERSHEY_SIMPLEX, .8, 20, 2)

    def render(self, name: str, t: float, ns: int, aligning: bool = False) -> CapturedFrame:
        case, corners = CASES[name], screen_corners(name, t)
        self.projected = corners * .75
        panel = self._panel(self.codes if aligning else self._content(case.content, t), case.neighbour_gap)
        source = np.float32([[0, 0], [PANEL_WIDTH, 0], [PANEL_WIDTH, PANEL_HEIGHT], [0, PANEL_HEIGHT]])
        gray = cv2.warpPerspective(panel, cv2.getPerspectiveTransform(source, corners), (1280, 720),
                                   borderValue=case.wall)
        if self.warp is not None:
            gray = cv2.remap(gray, self.warp, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if any(start < t < end for start, end in case.covered):
            self._cover(gray, case.cover, corners)
        gray = cv2.GaussianBlur(gray, (5, 5), 1.1)
        cv2.add(gray, self.rng.integers(-5, 6, gray.shape, np.int16), dst=gray, dtype=cv2.CV_8U)
        metadata = FrameMetadata(3, ns, 4, 1280, 720, PixelFormat.BGR24, Orientation.IDENTITY,
                                 CameraRole.WORLD, timestamp(ns))
        return CapturedFrame(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).tobytes(), metadata, 1280 * 3, 0)

    def _content(self, kind: str, t: float) -> np.ndarray:
        if kind == "scroll":
            return np.roll(self.page, int(t * 1050), axis=0)
        if kind == "video":
            return cv2.resize(self.rng.integers(10, 245, (12, 16), np.uint8), (960, 540))
        if kind == "border":
            page, margin = self.page.copy(), 6 + int(t * 150) % 20
            cv2.rectangle(page, (margin, margin), (945, 520), 0, 9)
            return page
        return self.page

    @staticmethod
    def _panel(content: np.ndarray, neighbour_gap: int | None) -> np.ndarray:
        panel = np.full((PANEL_HEIGHT, PANEL_WIDTH), BEZEL, np.uint8)
        panel[BORDER:BORDER + 540, BORDER:BORDER + 960] = content
        if neighbour_gap is None:
            return panel
        panel = np.pad(panel, ((0, 0), (0, neighbour_gap + 400)), constant_values=BEZEL)
        panel[:, PANEL_WIDTH:PANEL_WIDTH + neighbour_gap] = WALL
        panel[BORDER:BORDER + 540, PANEL_WIDTH + BORDER + neighbour_gap:] = 215
        return panel

    @staticmethod
    def _cover(gray: np.ndarray, part: str, corners: np.ndarray) -> None:
        if part == "all":
            gray[0:365, 150:1130] = COVER
            return
        left, right = corners[:2]
        x, y = np.rint(left).astype(int)
        if part == "top":
            x = round((left[0] + right[0]) / 2)
        gray[y-60:y+65, x-200:x+200] = COVER


def observe(tracker: ScreenTracker, motion: HeadMotion, frame: CapturedFrame, now: Timestamp) -> bool:
    """One pass of the preview's worker."""
    stamp = frame.metadata.received_time
    gray = scene_image(frame, Orientation.IDENTITY)
    quad = tracker.read(gray, stamp.value_ns, registering=motion.registering)
    motion.observe(quad, stamp, now, tracker.problem)
    return quad is not None


def register(scene: Scene, session: CalibrationSession, name: str) -> tuple[ScreenTracker, HeadMotion, int]:
    """Go through the alignment screen. Returns the time it finished."""
    motion, tracker = HeadMotion([DISPLAY], (0., 0.)), ScreenTracker()
    session.set_motion(motion)
    rng = np.random.default_rng(2)
    for n in range(250):
        ns = 60_000_000_000 + n * FRAME
        if motion.presented is None:
            motion.presented = ns
        now = timestamp(ns + 4 * MS)
        observe(tracker, motion, scene.render(name, 0, ns, True), now)
        session.estimate(eyes("still", 0, motion.target, ns, rng), now)
        if not motion.registering:
            return tracker, motion, ns
    raise RuntimeError(f"Alignment failed: {motion.problem}")


def scene_images(scene: Scene, name: str, shown: str, t: float, ns: int,
                 hz: int) -> Iterator[tuple[CapturedFrame, Timestamp]]:
    """The scene images around one eye pair, each with the time its processing ends.

    name sets the timing; shown is the case being acted out, which for the first update is "still".
    """
    delay = CASES[name].scene_delay
    if CASES[name].uneven_timing:
        phase = -.004 + .006 * math.sin(9 * t) + .001 * math.cos(27 * t)
        for earlier in reversed(range(hz // 30)):
            offset = phase - earlier / hz
            receipt = ns + round(offset * 1e9)
            lag = .006 + .003 * math.sin(22 * (t + offset))
            done = receipt + 3 * MS if earlier else ns + 8 * MS  # The eye pair waits for the newest image.
            yield scene.render(shown, t + offset - lag, receipt), timestamp(done)
    elif hz == 60:
        yield scene.render(shown, t - .013 - delay, ns - 13 * MS), timestamp(ns - 9 * MS)
        yield scene.render(shown, t + .004 - delay, ns + 4 * MS), timestamp(ns + 8 * MS)
    else:
        yield scene.render(shown, t - .007 - delay, ns - 7 * MS), timestamp(ns + 8 * MS)


def eye_pair(name: str, shown: str, t: float, ns: int, rng: np.random.Generator) -> list[EyeObservation]:
    pair = eyes(shown, t, target(name, t), ns, rng)
    if CASES[name].uneven_timing:
        skew = .009 + .003 * math.sin(11 * t)
        pair[1] = eyes(shown, t - skew, target(name, t - skew), ns - round(skew * 1e9), rng)[1]
    return pair


class Result(NamedTuple):
    """Errors are pixels per update, NaN where no gaze was accepted."""
    errors: tuple[list[float], list[float]]  # Without and with the preview.
    times: list[float]
    held: list[float]  # Where the dot was drawn, accepted or not.
    visible: int
    lag: int | None  # How many milliseconds the dot trails a moving target.


def trial(name: str, count: int, seed: int, *, scene_hz: int = 30, rim_errors: list[float] | None = None) -> Result:
    case = CASES[name]
    has_neighbour = case.neighbour_gap is not None
    scene = Scene(seed, distortion=case.lens_warp)
    plain, preview = fit(), fit()
    tracker, motion, start = register(scene, preview, name if has_neighbour else "still")
    rng = np.random.default_rng(seed)
    plain_dot, preview_dot = DotPresenter(), DotPresenter()
    plain_errors, preview_errors, times, held, tracked = [], [], [], [], []
    for n in range(count + 1):
        t, ns = n / 30, start + (n + 1) * FRAME
        shown = name if n or has_neighbour else "still"
        pair = eye_pair(name, shown, t, ns, rng)
        *earlier, (frame, now) = scene_images(scene, name, shown, t, ns, scene_hz)
        for image, done in earlier:
            observe(tracker, motion, image, done)

        started = time.perf_counter()
        locked = observe(tracker, motion, frame, now)
        sample = preview.estimate(pair, now)
        hold = None if motion.current(now) else motion.problem or "Waiting for the screen."
        dot = _draw(preview_dot, preview, now, hold)
        elapsed = time.perf_counter() - started
        plain_sample = plain.estimate(pair, now)
        plain_place = _draw(plain_dot, plain, now, None)
        if n == 0:
            continue  # This update only put the dot on screen.

        goal = target(name, t)
        times.append(elapsed * 1000)
        held.append(_error_px(dot, goal))
        preview_errors.append(held[-1] if sample.valid else math.nan)
        plain_errors.append(_error_px(plain_place, goal) if plain_sample.valid else math.nan)
        if sample.valid:
            tracked.append((t, dot))
        if rim_errors is not None and scene.warp is None:
            rim_errors.append(np.max(np.abs(tracker.rim - scene.projected)) if locked else math.nan)
    visible = sum(math.isfinite(error) for error in held)
    lag = _lag_ms(name, tracked) if case.pursuit and tracked else None
    return Result((plain_errors, preview_errors), times, held, visible, lag)


def _draw(dot: DotPresenter, session: CalibrationSession, now: Timestamp, hold: str | None):
    dot.update(now.value_ns, session.eye_estimates)
    return dot.render(now.value_ns, hold=hold).point


def _error_px(point: tuple[float, float] | None, goal: tuple[float, float]) -> float:
    if point is None:
        return math.nan
    return math.hypot((point[0] - goal[0]) * (DISPLAY.width - 1), (point[1] - goal[1]) * (DISPLAY.height - 1))


def _lag_ms(name: str, tracked: list[tuple[float, tuple[float, float]]]) -> int:
    """The delay that best lines the dot up with where the target was."""
    return min(range(-100, 201), key=lambda ms: sum(
        math.dist(point, target(name, t - ms / 1000))**2 for t, point in tracked))


def summary(errors: list[float], limit: float = CORRECT_PX) -> str:
    """correct/wrong/rejected, coverage, then the median, 95th percentile and largest accepted error."""
    values = np.array(errors)
    accepted = values[np.isfinite(values)]
    correct = int(np.sum(accepted <= limit))
    percentiles = np.percentile(accepted, (50, 95, 100)) if len(accepted) else [math.nan] * 3
    return (f"{correct}/{len(accepted) - correct}/{len(values) - len(accepted)} "
            f"{100 * len(accepted) / len(values):.0f}% " + "/".join(f"{v:.1f}" for v in percentiles))


def longest_rejection_ms(errors: list[float]) -> float:
    accepted = np.flatnonzero(np.r_[True, np.isfinite(errors), True])
    return (np.diff(accepted).max() - 1) * 1000 / 30


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--scene-hz", type=int, choices=(30, 60), default=30)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print("SIMULATED 2560x1440 | correct <=48 px/wrong/rejected coverage p50/p95/max px")
    print("Rim: largest corner coordinate error <=2 scene px/wrong/rejected at each scored update")
    for name in args.cases:
        rim_errors: list[float] = []
        try:
            result = trial(name, args.frames, args.seed, scene_hz=args.scene_hz, rim_errors=rim_errors)
        except RuntimeError as error:
            # Two displays that touch have no edge between them, so refusing to align is right.
            if name != "touching" or not str(error).startswith("Alignment failed:"):
                raise
            print(f"{name:10} {error}", flush=True)
            continue
        plain, preview = result.errors
        p50, p95 = np.percentile(result.times, [50, 95])
        print(f"{name:10} {summary(plain):35} -> {summary(preview):35} "
              f"incl holds {summary(result.held)} visible {result.visible} compute {p50:.2f}/{p95:.2f} ms"
              f" longest rejection {longest_rejection_ms(preview):.0f} ms"
              + (f" rim {summary(rim_errors, CORRECT_RIM_PX)}" if rim_errors else "")
              + (f" pursuit lag {result.lag} ms" if result.lag is not None else ""), flush=True)


if __name__ == "__main__":
    main()
