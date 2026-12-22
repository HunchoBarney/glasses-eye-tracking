"""Inspect a pupil feature log (numbers only). Never opens a camera.

    python tools/feature_replay.py summary <log.jsonl>
    python tools/feature_replay.py replay <log.jsonl> [--table | --limit N]
"""
from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from itertools import islice, pairwise
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings" / "python"))

from eyetrack_sdk.feature_log import read_feature_log, replay_observations, summarize  # noqa: E402

NS_PER_MS = 1_000_000
NS_PER_SECOND = 1_000_000_000


def recovery_times_ms(rows: list[dict]) -> list[float]:
    """For one eye in time order: how long each loss lasted until the pupil was found again."""
    times, lost_at = [], None
    for before, after in pairwise(rows):
        if before["valid"] and not after["valid"]:
            lost_at = after["t_ns"]
        elif after["valid"] and lost_at is not None:
            times.append((after["t_ns"] - lost_at) / NS_PER_MS)
            lost_at = None
    return times


def print_summary(path: str) -> None:
    summary = summarize(path)
    if not summary:
        print("The log has no frames.")
    rows = sorted(read_feature_log(path).rows, key=lambda row: row["t_ns"])
    for role, eye in summary.items():
        confidence = " / ".join(f"{eye['confidence'][key]:.2f}" for key in ("p10", "p50", "p90"))
        by_count = sorted(eye["reasons"].items(), key=lambda item: -item[1])
        reasons = ", ".join(f"{name} x{count}" for name, count in by_count) or "none"
        print(f"{role}: {eye['frames']} frames over {eye['duration_s']:.1f} s, "
              f"{eye['valid_fraction']:.1%} valid, losses {eye['losses']}, "
              f"longest gap {eye['longest_gap_ms']:.0f} ms\n"
              f"  confidence p10/p50/p90: {confidence}\n"
              f"  reasons: {reasons}")
        recovery = recovery_times_ms([row for row in rows if row["role"] == role])
        if recovery:
            print(f"  found again after a loss: {len(recovery)} of {eye['losses']}, "
                  f"median {statistics.median(recovery):.0f} ms, longest {max(recovery):.0f} ms")


def print_seconds(path: str) -> None:
    """One table row per eye and second."""
    rows = read_feature_log(path).rows
    start = min((row["t_ns"] for row in rows), default=0)
    seconds = defaultdict(list)
    for row in rows:
        seconds[(row["t_ns"] - start) // NS_PER_SECOND, row["role"]].append(row)
    print("| second | eye | frames | valid % | median conf |\n|---|---|---|---|---|")
    for (second, role), group in sorted(seconds.items()):
        valid = statistics.mean(row["valid"] for row in group)
        confidence = statistics.median(row["conf"] for row in group)
        print(f"| {second} | {role} | {len(group)} | {100 * valid:.0f} | {confidence:.2f} |")


def print_observations(path: str, limit: int | None) -> None:
    first = None
    for role, eye in islice(replay_observations(path), limit):
        time_ns = eye.timestamp.value_ns
        first = time_ns if first is None else first
        point = "no pupil" if eye.point is None else f"x={eye.point[0]:.4f} y={eye.point[1]:.4f}"
        print(f"+{(time_ns - first) / NS_PER_SECOND:8.3f}s {role:9} "
              f"seq={eye.sequence:<6} q={eye.quality:.2f} {point}")


def parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("summary", help="Totals per eye").add_argument("log")
    replay = commands.add_parser("replay", help="Every observation in time order")
    replay.add_argument("log")
    shape = replay.add_mutually_exclusive_group()
    shape.add_argument("--table", action="store_true", help="One row per second instead of every observation")
    shape.add_argument("--limit", type=int, help="Stop after this many observations")
    args = parser.parse_args(argv)
    if args.command == "replay" and args.limit is not None and args.limit < 0:
        parser.error("--limit cannot be negative")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    try:
        if args.command == "summary":
            print_summary(args.log)
        elif args.table:
            print_seconds(args.log)
        else:
            print_observations(args.log, args.limit)
    except (TypeError, AttributeError, OverflowError) as error:
        print(f"feature_replay: invalid feature log data: {error}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"feature_replay: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
