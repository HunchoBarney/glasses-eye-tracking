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
from pathlib import Path
import random
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings/python"))

from eyetrack_sdk.dot_presenter import DotPresenter
from eyetrack_sdk.samples import ClockDomain, SourceKind, Timestamp
from eyetrack_sdk.tracking import CalibrationSession, EyeObservation


WIDTH, HEIGHT = 2560, 1440
STEPS = {"word": 12, "line": 36, "jump": 480, "blink": 480}
PURSUIT = {"pursuit": 1., "slow": .12, "rough": 1.}
CASES = ("still", "noisy", "one-eye", *PURSUIT, *STEPS)


def target(case, t):
    if case in PURSUIT:
        scale = PURSUIT[case]
        return 1280 + scale * 358 * math.sin(3*t), 720 + scale * 180 * math.sin(2*t)
    distance = STEPS.get(case, 0)
    step = round(t * 1e9) // 400_000_000
    return 1280 + distance * (step if case in ("word", "line") else step % 2), 720


def trial(case, hz, seed):
    session = CalibrationSession(None, source_kind=SourceKind.SIMULATED)
    training = [[x, y, x, y, x, y] for x, y in ((.1, .1), (.1, .9), (.9, .1), (.9, .9), (.5, .5))]
    if not session.restore(dict(mode="quick", feature_mode="pupil_center", world_mode=False,
                                width=WIDTH, height=HEIGHT, calibration_id=1, training=training)):
        raise RuntimeError("Synthetic identity fit failed")
    rng = random.Random(seed)
    dot = DotPresenter((WIDTH, HEIGHT))
    t = 0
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
        pair = []
        for side in (0, 1):
            bias = (36 if side else -36) if case == "one-eye" else 0
            point = ((x + dx + bias + rng.gauss(0, 2))/WIDTH, (y + dy + rng.gauss(0, 2))/HEIGHT)
            absent = ((case == "one-eye" and t > 1 and ns // 400_000_000 % 3 == side)
                      or (case == "blink" and t > .5 and ns % 400_000_000 < 150_000_000))
            pair.append(None if absent else EyeObservation(frame, stamp, SourceKind.SIMULATED, point, .9))
        sample = session.estimate(pair, stamp)
        dot.update(ns, session.eye_estimates)
        view = dot.render(ns)
        if t >= 1.3:
            points = (session.unfiltered_point, (sample.x, sample.y) if sample.valid else None, view.point)
            yield t, (x, y), sample.valid, [
                (p[0]*WIDTH, p[1]*HEIGHT) if p is not None else None for p in points]


def rms(values):
    return math.sqrt(statistics.mean(x*x for x in values))


def score(case, trials, stream):
    errors, jitter, times, overshoot = [], [], [], []
    rejected = missing = missed = moves = 0
    numerator = denominator = 0
    held, steps = [], []
    for rows in trials:
        positions = []
        last = started = hit = direction = None
        previous = None
        for t, goal, valid, outputs in rows:
            point = outputs[stream]
            missing += point is None
            if not valid or point is None:
                rejected += 1
                if point is not None:
                    held.append(math.dist(goal, point))
                continue
            err = math.dist(goal, point)
            errors.append(err)
            positions.append(point)
            if case in PURSUIT:
                residual = tuple(a-b for a, b in zip(goal, point))
                if previous is not None:
                    steps.append(math.dist(previous, residual))
                previous = residual
                prev = target(case, t-.001)
                for a, b, c in zip(goal, prev, point):
                    numerator += (a-b)*(a-c)
                    denominator += (a-b)**2
            if case in STEPS:
                if last is not None and last != goal:
                    missed += started is not None
                    moves += 1
                    started, hit, direction = t, None, math.copysign(1, goal[0]-last[0])
                    overshoot.append(0)
                if direction is not None:
                    overshoot[-1] = max(overshoot[-1], direction * (point[0]-goal[0]))
                if started is not None:
                    if err > min(24, STEPS[case]/3):
                        hit = None
                    elif hit is None:
                        hit = t
                    else:
                        times.append(1000*(hit-started))
                        started = None
                last = goal
        missed += started is not None
        if positions:
            center = tuple(map(statistics.mean, zip(*positions)))
            jitter.extend(math.dist(p, center) for p in positions)
    extra = (f"lag {numerator/denominator:.1f} ms step RMS {rms(steps):.2f} px" if denominator else
             f"miss {missed}/{moves} reach {statistics.median(times) if times else math.nan:.1f} ms "
             f"over {statistics.mean(overshoot):.1f} px" if moves else
             f"jitter {rms(jitter):.2f} px")
    if held:
        extra += f" held RMS {rms(held):.1f} px"
    return (f"RMS {rms(errors):6.2f} px  >48 {sum(e>48 for e in errors):4}/{len(errors)} "
            f"reject {rejected} absent {missing}  {extra}")


def main():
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
                print(f"{hz:6} {case:8} {name:3} {score(case, trials, i)}", flush=True)


if __name__ == "__main__":
    main()
