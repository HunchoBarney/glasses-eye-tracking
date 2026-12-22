"""How steadily and how fast the gaze dot follows generated gaze. No camera or desktop.

Three stages of the same stream are scored: raw (the mapped point), sdk (the
published sample) and dot (what is drawn). Errors are pixels at the time of the
sample, so display latency is not included. The dot stays on screen while samples
are rejected; those errors are reported apart, as held.

  lag      pursuit error along the target's movement, as time (first-order estimate)
  step RMS how evenly the dot moves: the change in pursuit error between samples
  reach    time from the first valid sample after a move to the first of two in a
           row that land within a third of the move, or 24 px if that is less
  over     mean overshoot past the new target
"""
from __future__ import annotations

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
from eyetrack_sdk.samples import ClockDomain, SourceKind, Timestamp
from eyetrack_sdk.tracking import CalibrationSession, EyeObservation

Point = tuple[float, float]

WIDTH, HEIGHT = 2560, 1440
CENTRE = 1280, 720
STEPS = {"word": 12, "line": 36, "jump": 480, "blink": 480}  # Pixels per move, every 400 ms.
READING = ("word", "line")  # These keep going the same way; the others go back and forth.
PURSUIT = {"pursuit": 1., "slow": .12, "rough": 1.}  # Share of the full movement.
CASES = ("still", "noisy", "one-eye", *PURSUIT, *STEPS)
STAGES = ("raw", "sdk", "dot")

STEP_NS, BLINK_NS = 400_000_000, 150_000_000
END_NS, SCORED_FROM_S = 5_600_000_000, 1.3
NOISE_PX = {"noisy": 25, "rough": 12}  # Shared by both eyes; 3 px otherwise.
EYE_NOISE_PX, EYE_BIAS_PX = 2, 36
WRONG_PX = 48


class Row(NamedTuple):
    t: float
    goal: Point
    valid: bool
    point: Point | None


def target(case: str, t: float) -> Point:
    x, y = CENTRE
    if case in PURSUIT:
        scale = PURSUIT[case]
        return x + scale * 358 * math.sin(3 * t), y + scale * 180 * math.sin(2 * t)
    step = round(t * 1e9) // STEP_NS
    return x + STEPS.get(case, 0) * (step if case in READING else step % 2), y


def identity_session() -> CalibrationSession:
    """A session whose fit maps each pupil position straight to the same place on screen."""
    session = CalibrationSession(None, source_kind=SourceKind.SIMULATED)
    training = [[x, y, x, y, x, y] for x, y in ((.1, .1), (.1, .9), (.9, .1), (.9, .9), (.5, .5))]
    if not session.restore(dict(mode="quick", feature_mode="pupil_center", world_mode=False,
                                width=WIDTH, height=HEIGHT, calibration_id=1, training=training)):
        raise RuntimeError("Synthetic identity fit failed")
    return session


def sample_times(hz: str, rng: random.Random) -> Iterator[int]:
    t, frame = 0., 0
    while True:
        frame += 1
        t = t + rng.uniform(.4, 1.6) / 30 if hz == "uneven" else frame / int(hz)
        ns = round(t * 1e9)
        if ns >= END_NS:
            return
        t = ns / 1e9
        yield ns


def eye_pair(case: str, frame: int, ns: int, rng: random.Random) -> list[EyeObservation | None]:
    t = ns / 1e9
    x, y = target(case, t)
    noise = NOISE_PX.get(case, 3)
    x, y = x + rng.gauss(0, noise), y + rng.gauss(0, noise)
    stamp = Timestamp(ns, 1, ClockDomain.HOST_MONOTONIC, True)
    pair = []
    for side, bias in enumerate((-EYE_BIAS_PX, EYE_BIAS_PX)):
        shift = bias if case == "one-eye" else 0
        point = ((x + shift + rng.gauss(0, EYE_NOISE_PX)) / WIDTH, (y + rng.gauss(0, EYE_NOISE_PX)) / HEIGHT)
        lost = case == "one-eye" and t > 1 and ns // STEP_NS % 3 == side
        blinking = case == "blink" and t > .5 and ns % STEP_NS < BLINK_NS
        pair.append(None if lost or blinking else EyeObservation(frame, stamp, SourceKind.SIMULATED, point, .9))
    return pair


def trial(case: str, hz: str, seed: int) -> dict[str, list[Row]]:
    """One run, as the rows each stage produced."""
    session, dot, rng = identity_session(), DotPresenter((WIDTH, HEIGHT)), random.Random(seed)
    rows: dict[str, list[Row]] = {stage: [] for stage in STAGES}
    for frame, ns in enumerate(sample_times(hz, rng), 1):
        now = Timestamp(ns, 1, ClockDomain.HOST_MONOTONIC, True)
        sample = session.estimate(eye_pair(case, frame, ns, rng), now)
        dot.update(ns, session.eye_estimates)
        drawn = dot.render(ns).point
        t = ns / 1e9
        if t < SCORED_FROM_S:
            continue
        points = session.unfiltered_point, (sample.x, sample.y) if sample.valid else None, drawn
        for stage, point in zip(STAGES, points):
            pixel = None if point is None else (point[0] * WIDTH, point[1] * HEIGHT)
            rows[stage].append(Row(t, target(case, t), sample.valid, pixel))
    return rows


def rms(values: list[float]) -> float:
    return math.sqrt(statistics.mean(x * x for x in values))


def score(case: str, trials: list[list[Row]]) -> str:
    rows = [row for trial_rows in trials for row in trial_rows]
    accepted = [[row for row in trial_rows if row.valid and row.point] for trial_rows in trials]
    errors = [math.dist(row.goal, row.point) for trial_rows in accepted for row in trial_rows]
    held = [math.dist(row.goal, row.point) for row in rows if row.point and not row.valid]
    absent = sum(row.point is None for row in rows)
    describe = pursuit_text if case in PURSUIT else moves_text if case in STEPS else jitter_text
    return (f"RMS {rms(errors):6.2f} px  >{WRONG_PX} {sum(e > WRONG_PX for e in errors):4}/{len(errors)} "
            f"reject {len(rows) - len(errors)} absent {absent}  {describe(case, accepted)}"
            + (f" held RMS {rms(held):.1f} px" if held else ""))


def pursuit_text(case: str, trials: list[list[Row]]) -> str:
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


def moves_text(case: str, trials: list[list[Row]]) -> str:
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


def jitter_text(_case: str, trials: list[list[Row]]) -> str:
    spread = []
    for rows in filter(None, trials):
        points = [row.point for row in rows]
        centre = tuple(map(statistics.mean, zip(*points)))
        spread += [math.dist(point, centre) for point in points]
    return f"jitter {rms(spread):.2f} px"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    rates = ("30", "uneven", "60", "120")
    parser.add_argument("--hz", nargs="+", choices=rates, default=rates, help="uneven = 13-53 ms")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("At least one seed required")
    for hz in args.hz:
        for case in args.cases:
            trials = [trial(case, hz, seed) for seed in range(args.seeds)]
            for stage in STAGES:
                print(f"{hz:6} {case:8} {stage:3} {score(case, [rows[stage] for rows in trials])}", flush=True)


if __name__ == "__main__":
    main()
