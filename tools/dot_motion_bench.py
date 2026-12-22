"""Generated gaze, no camera or desktop. Pixel error at sample time, not display latency.

All streams use the same simulated identity mapping. The dot is visible even on
invalid SDK samples; those tick errors are reported separately as holds.
Lag projects pursuit error onto the target's velocity (first-order estimate).
Step RMS compares consecutive displacements, not just positions. Reach is the
first of two consecutive points within a third of a move (24 px cap), measured
from the first valid input for that target. Over is mean peak overshoot.
"""
import argparse
import math
import random
import statistics
import sys
from collections.abc import Iterator
from itertools import groupby, pairwise
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings/python"))

from eyetrack_sdk.dot_presenter import DotPresenter
from eyetrack_sdk.live_gaze import EyeObservation, Point
from eyetrack_sdk.samples import ClockDomain, SourceKind, Timestamp
from eyetrack_sdk.tracking import CalibrationSession

WIDTH, HEIGHT = 2560, 1440
STEPS = {"word": 12, "line": 36, "jump": 480, "blink": 480}
PURSUIT = {"pursuit": 1., "slow": .12, "rough": 1.}
CASES = ("still", "noisy", "one-eye", *PURSUIT, *STEPS)
WRONG_PX = 48


class Row(NamedTuple):
    t: float
    goal: Point
    valid: bool
    point: Point | None


class Hit(NamedTuple):
    """A valid row that has a point."""
    t: float
    goal: Point
    point: Point


def target(case: str, t: float) -> Point:
    if case in PURSUIT:
        scale = PURSUIT[case]
        return 1280 + scale * 358 * math.sin(3*t), 720 + scale * 180 * math.sin(2*t)
    distance = STEPS.get(case, 0)
    step = round(t * 1e9) // 400_000_000
    return 1280 + distance * (step if case in ("word", "line") else step % 2), 720


def trial(case: str, hz: str, seed: int) -> Iterator[tuple[float, Point, bool, list[Point | None]]]:
    session = CalibrationSession(None, source_kind=SourceKind.SIMULATED)
    training = [[x, y, x, y, x, y] for x, y in ((.1, .1), (.1, .9), (.9, .1), (.9, .9), (.5, .5))]
    fit = session.read(dict(mode="quick", feature_mode="pupil_center", world_mode=False,
                            width=WIDTH, height=HEIGHT, calibration_id=1, training=training,
                            metrics=None))
    if fit is None:
        raise RuntimeError("Synthetic identity fit failed")
    session.use(fit)
    rng = random.Random(seed)
    dot = DotPresenter((WIDTH, HEIGHT))
    t = 0.0
    frame = 0
    while True:
        frame += 1
        t = t + rng.uniform(.4, 1.6) / 30 if hz == "uneven" else frame / int(hz)
        ns = round(t * 1e9)
        if ns >= 5_600_000_000:
            return
        t = ns / 1e9
        stamp = Timestamp(ns, 1, ClockDomain.HOST_MONOTONIC, True)
        x, y = target(case, t)
        sigma = {"noisy": 25, "rough": 12}.get(case, 3)
        dx, dy = rng.gauss(0, sigma), rng.gauss(0, sigma)
        pair: list[EyeObservation | None] = []
        for side in (0, 1):
            bias = (36 if side else -36) if case == "one-eye" else 0
            point = ((x + dx + bias + rng.gauss(0, 2))/WIDTH, (y + dy + rng.gauss(0, 2))/HEIGHT)
            absent = ((case == "one-eye" and t > 1 and ns // 400_000_000 % 3 == side)
                      or (case == "blink" and t > .5 and ns % 400_000_000 < 150_000_000))
            pair.append(None if absent else EyeObservation(frame, stamp, SourceKind.SIMULATED, point, .9))
        sample = session.estimate((pair[0], pair[1]), stamp)
        dot.update(ns, session.gaze.eyes)
        view = dot.render(ns)
        if t >= 1.3:
            points = (session.gaze.unfiltered_point, (sample.x, sample.y) if sample.valid else None, view.point)
            yield t, (x, y), sample.valid, [
                (p[0]*WIDTH, p[1]*HEIGHT) if p is not None else None for p in points]


def rms(values: list[float]) -> float:
    return math.sqrt(statistics.mean(x * x for x in values))


def score(case: str, trials: list[list[Row]]) -> str:
    rows = [row for trial_rows in trials for row in trial_rows]
    accepted = [[Hit(row.t, row.goal, row.point) for row in trial_rows if row.valid and row.point]
                for trial_rows in trials]
    errors = [math.dist(row.goal, row.point) for trial_rows in accepted for row in trial_rows]
    held = [math.dist(row.goal, row.point) for row in rows if row.point and not row.valid]
    absent = sum(row.point is None for row in rows)
    describe = pursuit_text if case in PURSUIT else moves_text if case in STEPS else jitter_text
    return (f"RMS {rms(errors):6.2f} px  >{WRONG_PX} {sum(e > WRONG_PX for e in errors):4}/{len(errors)} "
            f"reject {len(rows) - len(errors)} absent {absent}  {describe(case, accepted)}"
            + (f" held RMS {rms(held):.1f} px" if held else ""))


def pursuit_text(case: str, trials: list[list[Hit]]) -> str:
    along = speed = 0.
    steps = []
    for rows in trials:
        behind = [tuple(a - b for a, b in zip(row.goal, row.point)) for row in rows]
        steps += [math.dist(before, after) for before, after in pairwise(behind)]
        for row, error in zip(rows, behind):
            per_ms = [a - b for a, b in zip(row.goal, target(case, row.t - .001))]
            along += sum(v * e for v, e in zip(per_ms, error))
            speed += sum(v * v for v in per_ms)
    return f"lag {along / speed:.1f} ms step RMS {rms(steps):.2f} px"


def moves_text(case: str, trials: list[list[Hit]]) -> str:
    near = min(24, STEPS[case] / 3)
    reached, overshoot = [], []
    for rows in trials:
        visits = [list(visit) for _, visit in groupby(rows, key=lambda row: row.goal)]
        for before, visit in pairwise(visits):
            goal = visit[0].goal
            direction = math.copysign(1, goal[0] - before[0].goal[0])
            overshoot.append(max(0, *(direction * (row.point[0] - goal[0]) for row in visit)))
            landed = (first.t for first, second in pairwise(visit)
                      if max(math.dist(goal, first.point), math.dist(goal, second.point)) <= near)
            reached.append(next(landed, math.nan) - visit[0].t)
    times = [1000 * t for t in reached if math.isfinite(t)]
    return (f"miss {len(reached) - len(times)}/{len(reached)} "
            f"reach {statistics.median(times) if times else math.nan:.1f} ms "
            f"over {statistics.mean(overshoot):.1f} px")


def jitter_text(_case: str, trials: list[list[Hit]]) -> str:
    spread = []
    for rows in filter(None, trials):
        points = [row.point for row in rows]
        centre = tuple(map(statistics.mean, zip(*points)))
        spread += [math.dist(point, centre) for point in points]
    return f"jitter {rms(spread):.2f} px"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    rates = ("30", "uneven", "60", "120")
    parser.add_argument("--hz", nargs="+", choices=rates, default=rates, help="uneven = 13-53 ms")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("At least one seed required")
    for hz in args.hz:
        for case in args.cases:
            trials = [list(trial(case, hz, seed)) for seed in range(args.seeds)]
            for i, name in enumerate(("raw", "sdk", "dot")):
                stage = [[Row(t, goal, valid, points[i]) for t, goal, valid, points in rows] for rows in trials]
                print(f"{hz:6} {case:8} {name:3} {score(case, stage)}", flush=True)


if __name__ == "__main__":
    main()
