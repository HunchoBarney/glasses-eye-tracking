"""Software-only head-motion check. No capture, files, system input or desktop."""
from __future__ import annotations

import argparse
import math
import time
from typing import TYPE_CHECKING, Any, NamedTuple

import cv2
import numpy as np

import sdk_path
from eyetrack_sdk import Orientation, PixelFormat
from eyetrack_sdk.capture import CapturedFrame
from eyetrack_sdk.desktop import Display
from eyetrack_sdk.dot_presenter import DotPresenter
from eyetrack_sdk.fit_dots import Paused
from eyetrack_sdk.head_motion import HeadMotion
from eyetrack_sdk.live_gaze import EyeObservation, EyePair, Point
from eyetrack_sdk.samples import CameraRole, ClockDomain, FrameMetadata, SourceKind, Timestamp
from eyetrack_sdk.screen_pose import ScreenTracker, scene_image, tags
from eyetrack_sdk.tracking import CalibrationSession

if TYPE_CHECKING:
    from numpy.typing import NDArray

DISPLAY = Display("main", 0, 0, 2560, 1440, True)
FRAME = 33_333_333
PURSUIT = ("eyes", "both", "async", "partial", "corner")
CASES = ("still", "eyes", "turn", "nod", "both", "translate", "scroll", "video", "border", "cover",
         "loss", "arm", "slip", "dark", "fast", "late", "lens", "async", "partial", "corner",
         "adjacent", "touching", "reverse")


def timestamp(ns: float) -> Timestamp:
    return Timestamp(int(ns), 1, ClockDomain.HOST_MONOTONIC, True)


def pose(case: str, t: float) -> tuple[NDArray[Any], NDArray[Any]]:
    a = math.sin(2 * math.pi * .55 * t)
    b = math.sin(2 * math.pi * .43 * t)
    yaw = 8*a if case in ("turn", "both", "cover", "loss", "late", "lens", "async",
                          "partial", "corner", "adjacent", "touching", "reverse") else 0
    if case == "fast":
        yaw = 18 * math.sin(2 * math.pi * 1.4 * t)
    pitch = 5*b if case in ("nod", "both", "async", "partial", "corner") else 0
    shift = np.array([65*a, 30*b, 80*b]) if case == "translate" else np.zeros(3)
    rot = cv2.Rodrigues(np.radians([pitch, yaw, 0.]))[0]
    pivot = np.array([0, 75, -100])
    origin = pivot - rot @ pivot + shift
    return rot, origin


def target(case: str, t: float) -> Point:
    if case in PURSUIT:
        return (.5 + .14 * math.sin(3*t), .5 + .125 * math.sin(2*t))
    return (.538, .454)


def screen_corners(case: str, t: float) -> NDArray[np.float32]:
    rot, origin = pose(case, t)
    outer = np.array([[-308, -177, 680], [308, -177, 680], [308, 185, 680], [-308, 185, 680]])
    camera = (outer - origin) @ rot - [0, -27, 31]
    return np.asarray(camera[:, :2] / camera[:, 2:] * 640 + [640, 360], np.float32)


def eyes(case: str, t: float, point: Point, ns: int, rng: np.random.Generator) -> EyePair:
    rot, origin = pose(case, t)
    fixation = np.array([(point[0]-.5)*600, (point[1]-.5)*337.5, 680])
    result: list[EyeObservation] = []
    for index, x in enumerate((32, -32)):
        direction = rot.T @ (fixation - origin) - [x, 0, 0]
        pupil = 12 * direction / np.linalg.norm(direction)
        image = .5 + .022 * pupil[:2] + rng.normal(0, .00055, 2)
        if case == "slip" or (case == "arm" and index == 0):
            image[0] += .035
        result.append(EyeObservation(ns, timestamp(ns), SourceKind.SIMULATED, (image[0], image[1]), .9))
    return result[0], result[1]


def fit() -> CalibrationSession:
    session = CalibrationSession(None, source_kind=SourceKind.SIMULATED)
    session.start(2560, 1440, mode="quick")
    rng = np.random.default_rng(810)
    for n in range(1800):
        if session.stage == "live":
            return session
        if not session.dots or isinstance(session.dots.step, Paused):
            break
        ns = (n+1)*FRAME
        session.present_target(session.dots.token, ns)
        session.tick(eyes("still", 0, session.dots.target, ns, rng), timestamp(ns))
    raise RuntimeError(session.message)


class Scene:
    def __init__(self, seed: int = 33, *, distortion: float = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.remap: NDArray[Any] | None = None
        if distortion:
            grid = np.indices((720, 1280), np.float32)[::-1].transpose(1, 2, 0) - np.array([640, 360], np.float32)
            self.remap = grid * (1 + distortion * (grid**2).sum(axis=2, keepdims=True) / 640**2)
            self.remap += np.array([640, 360], np.float32)
        self.panel = np.full((540, 960), 36, np.uint8)
        for (x, y), tag in zip(((96, 54), (864, 54), (864, 486), (96, 486)), tags()):
            self.panel[y-49:y+49, x-49:x+49] = 255
            self.panel[y-35:y+35, x-35:x+35] = cv2.resize(tag, (70, 70), interpolation=cv2.INTER_NEAREST)
        self.page = np.full((540, 960), 224, np.uint8)
        for y in range(25, 540, 27):
            cv2.putText(self.page, "Stationary text   word   |   reading a line on the monitor",
                        (20, y), cv2.FONT_HERSHEY_SIMPLEX, .8, 20, 2)

    def render(self, case: str, t: float, ns: int, aligning: bool = False) -> CapturedFrame:
        corners = screen_corners(case, t)
        self.projected = corners * .75
        panel = np.full((579, 986), 14, np.uint8)
        content: NDArray[Any] = self.panel if aligning else self.page
        if case == "scroll":
            content = np.roll(content, int(t*1050), axis=0)
        if case == "video":
            content = cv2.resize(self.rng.integers(10, 245, (12, 16), np.uint8), (960, 540))
        if case == "border":
            content = self.page.copy()
            margin = 6 + int(t*150) % 20
            cv2.rectangle(content, (margin, margin), (945, 520), 0, 9)
        panel[13:553, 13:973] = content
        rim = np.array([[0, 0], [986, 0], [986, 579], [0, 579]], np.float32)
        matrix = cv2.getPerspectiveTransform(rim, corners)
        if case in ("adjacent", "touching"):
            gap = 10 if case == "adjacent" else 0
            panel = np.pad(panel, ((0, 0), (0, gap+400)), constant_values=14)
            panel[:, 986:986+gap] = 135
            panel[13:553, 999+gap:] = 215
        gray = cv2.warpPerspective(panel, matrix, (1280, 720), borderValue=22 if case == "dark" else 135)
        if self.remap is not None:
            gray = cv2.remap(gray, self.remap, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if ((case == "cover" and .8 < t < .94) or (case == "loss" and .8 < t < 1.6)
                or (case == "reverse" and .31 < t < .51)):
            gray[0:365, 150:1130] = 110
        if case in ("partial", "corner") and (.32 < t < .92 or 2.0 < t < 2.48):
            left, right = corners[:2]
            x, y = np.rint(left).astype(int)
            if case == "partial":
                x = round((left[0] + right[0])/2)
            gray[y-60:y+65, x-200:x+200] = 110
        gray = cv2.GaussianBlur(gray, (5, 5), 1.1)
        cv2.add(gray, self.rng.integers(-5, 6, gray.shape, np.int16), dst=gray, dtype=cv2.CV_8U)
        data = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        m = FrameMetadata(3, ns, 4, 1280, 720, PixelFormat.BGR24, Orientation.IDENTITY,
                          CameraRole.WORLD, timestamp(ns))
        return CapturedFrame(data.tobytes(), m, 1280*3, 0)


def observe(tracker: ScreenTracker, motion: HeadMotion, frame: CapturedFrame, now: Timestamp) -> bool:
    stamp = frame.metadata.received_time
    gray = scene_image(frame, Orientation.IDENTITY)
    quad = tracker.read(gray, stamp.value_ns, registering=motion.registering)
    motion.observe(quad, stamp, now, tracker.problem)
    return quad is not None


def register(scene: Scene, session: CalibrationSession,
             case: str = "still") -> tuple[ScreenTracker, HeadMotion, int]:
    motion = HeadMotion([DISPLAY], (0., 0.))
    tracker = ScreenTracker()
    session.set_motion(motion)
    rng = np.random.default_rng(2)
    for n in range(250):
        ns = 60_000_000_000 + n*FRAME
        check = motion.check
        assert check is not None  # The loop ends once it has passed.
        if check.presented is None:
            check.presented = ns
        now = timestamp(ns + 4_000_000)
        observe(tracker, motion, scene.render(case, 0, ns, True), now)
        session.estimate(eyes("still", 0, check.target, ns, rng), now)
        if motion.check is None:
            return tracker, motion, ns
    raise RuntimeError(f"Alignment failed: {motion.problem}")


class Trial(NamedTuple):
    errors: tuple[list[float], list[float]]  # Pixels at each valid sample, else nan: without and with the preview.
    times: list[float]  # Milliseconds of work for each gaze update with the preview.
    held: list[float]  # Pixels of the drawn dot, also while the sample is not valid.
    visible: int
    lag: int | None  # Milliseconds behind a moving target.
    rim: list[float]  # The largest corner error of the followed screen in scene pixels, nan when it was lost.


def eye_pictures(case: str, posed: str, t: float, ns: int, rng: np.random.Generator) -> EyePair:
    """Both eyes at one gaze update. In async the left eye's picture is 6 to 12 ms older."""
    pair = eyes(posed, t, target(case, t), ns, rng)
    if case != "async":
        return pair
    skew = .009 + .003 * math.sin(11*t)
    return pair[0], eyes(posed, t-skew, target(case, t-skew), ns-round(skew*1e9), rng)[1]


def scene_pictures(scene: Scene, case: str, posed: str, t: float, ns: int, scene_hz: int) -> list[CapturedFrame]:
    """What the front camera delivers for one gaze update. The newest comes last."""
    if case == "async":
        phase = -.004 + .006 * math.sin(9*t) + .001 * math.cos(27*t)
        arrivals = [phase - i/scene_hz for i in range(scene_hz//30 - 1, -1, -1)]
        return [scene.render(posed, t + arrival - (.006 + .003 * math.sin(22*(t+arrival))), ns + round(arrival*1e9))
                for arrival in arrivals]
    delay = .035 if case == "late" else .002
    if scene_hz == 60:
        return [scene.render(posed, t-.013-delay, ns-13_000_000), scene.render(posed, t+.004-delay, ns+4_000_000)]
    return [scene.render(posed, t-.007-delay, ns-7_000_000)]


def pursuit_lag(case: str, positions: list[tuple[float, Point]]) -> int:
    return min(range(-100, 201), key=lambda ms: sum(
        math.dist(p, target(case, t-ms/1000))**2 for t, p in positions))


def trial(case: str, count: int, seed: int, *, scene_hz: int = 30) -> Trial:
    scene = Scene(seed, distortion=.06 if case == "lens" else 0)
    baseline, session = fit(), fit()
    tracker, motion, start = register(scene, session, case if case in ("adjacent", "touching") else "still")
    rng = np.random.default_rng(seed)
    dots = DotPresenter(), DotPresenter()
    errors: tuple[list[float], list[float]] = [], []
    times: list[float] = []
    held: list[float] = []
    rim: list[float] = []
    visible = 0
    positions: list[tuple[float, Point]] = []
    for n in range(count+1):
        t = n/30
        ns = start + (n+1)*FRAME
        posed = case if n or case in ("adjacent", "touching") else "still"
        pair = eye_pictures(case, posed, t, ns, rng)
        *earlier, newest = scene_pictures(scene, case, posed, t, ns, scene_hz)
        for frame in earlier:
            observe(tracker, motion, frame, timestamp(frame.metadata.received_time.value_ns + 4_000_000))
        now = timestamp(ns+8_000_000)

        then = time.perf_counter()
        locked = observe(tracker, motion, newest, now)
        after = session.estimate(pair, now)
        dots[1].update(now.value_ns, session.gaze.eyes)
        hold = None if motion.current(now) else motion.problem or "Waiting for the screen."
        shown = dots[1].render(now.value_ns, hold=hold).point
        elapsed = (time.perf_counter()-then)*1000

        before = baseline.estimate(pair, now)
        dots[0].update(now.value_ns, baseline.gaze.eyes)
        plain = dots[0].render(now.value_ns).point
        if not n:
            continue
        point = target(case, t)
        times.append(elapsed)
        held.append(pixels(shown, point))
        errors[0].append(pixels(plain, point) if before.valid else math.nan)
        errors[1].append(held[-1] if after.valid else math.nan)
        if scene.remap is None:
            rim.append(np.max(np.abs(tracker.rim - scene.projected))
                       if locked and tracker.rim is not None else math.nan)
        visible += shown is not None
        if after.valid and shown:
            positions.append((t, shown))
    lag = pursuit_lag(case, positions) if case in PURSUIT and positions else None
    return Trial(errors, times, held, visible, lag, rim)


def pixels(shown: Point | None, goal: Point) -> float:
    return math.hypot((shown[0]-goal[0])*2559, (shown[1]-goal[1])*1439) if shown else math.nan


def summary(errors: list[float], limit: float = 48) -> str:
    values = np.array(errors)
    accepted = values[np.isfinite(values)]
    correct = int(np.sum(accepted <= limit))
    percentiles = np.percentile(accepted, (50, 95, 100)) if len(accepted) else [math.nan]*3
    return (f"{correct}/{len(accepted)-correct}/{len(values)-len(accepted)} "
            f"{100*len(accepted)/len(values):.0f}% " + "/".join(f"{v:.1f}" for v in percentiles))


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
    for case in args.cases:
        try:
            errors, times, held, visible, lag, rim = trial(case, args.frames, args.seed, scene_hz=args.scene_hz)
        except RuntimeError as error:
            if case != "touching" or not str(error).startswith("Alignment failed:"):
                raise
            print(f"{case:10} {error}", flush=True)
            continue
        p50, p95 = np.percentile(times, [50, 95])
        runs = np.diff(np.flatnonzero(np.r_[True, np.isfinite(errors[1]), True])) - 1
        print(f"{case:10} {summary(errors[0]):35} -> {summary(errors[1]):35} "
              f"incl holds {summary(held)} visible {visible} compute {p50:.2f}/{p95:.2f} ms"
              f" longest rejection {max(runs)*1000/30:.0f} ms"
              + (f" rim {summary(rim, 2)}" if rim else "")
              + (f" pursuit lag {lag} ms" if lag is not None else ""), flush=True)


if __name__ == "__main__":
    main()
