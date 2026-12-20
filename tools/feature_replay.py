"""Inspect a pupil feature log (numbers only). Never opens a camera.

    python tools/feature_replay.py summary <log.jsonl>
    python tools/feature_replay.py replay <log.jsonl> [--table] [--limit N]
"""
from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings" / "python"))

from eyetrack_sdk.feature_log import read_feature_log, replay_observations, summarize  # noqa: E402


def format_summary(summary):
    lines = []
    for role, eye in summary.items():
        confidence = eye["confidence"]
        reasons = ", ".join(f"{name} x{count}" for name, count in
                            sorted(eye["reasons"].items(), key=lambda item: -item[1])) or "none"
        lines.append(
            f"{role}: {eye['frames']} frames over {eye['duration_s']:.1f} s, "
            f"{eye['valid_fraction'] * 100:.1f}% valid, losses {eye['losses']}, "
            f"longest gap {eye['longest_gap_ms']:.0f} ms\n"
            f"  confidence p10/p50/p90: {confidence['p10']:.2f} / {confidence['p50']:.2f} / {confidence['p90']:.2f}\n"
            f"  reasons: {reasons}")
    return "\n".join(lines) or "The log has no frames."


def per_second_table(path):
    log = read_feature_log(path)
    start = min((row["t_ns"] for row in log.rows), default=0)
    buckets = defaultdict(lambda: defaultdict(list))
    for row in log.rows:
        buckets[(row["t_ns"] - start) // 1_000_000_000][row["role"]].append(row)
    lines = ["| second | eye | frames | valid % | median conf |", "|---|---|---|---|---|"]
    for second in sorted(buckets):
        for role, rows in sorted(buckets[second].items()):
            valid = 100 * sum(row["valid"] for row in rows) / len(rows)
            lines.append(f"| {second} | {role} | {len(rows)} | {valid:.0f} | "
                         f"{statistics.median(row['conf'] for row in rows):.2f} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("summary").add_argument("log")
    replay = commands.add_parser("replay")
    replay.add_argument("log")
    replay.add_argument("--table", action="store_true", help="Compact per-second table instead of every observation")
    replay.add_argument("--limit", type=int, help="Stop after this many observations")
    args = parser.parse_args(argv)
    if args.command == "replay" and args.limit is not None and (args.limit < 0 or args.table):
        parser.error("--limit needs a nonnegative count and cannot be combined with --table")
    try:
        if args.command == "summary":
            print(format_summary(summarize(args.log)))
        elif args.table:
            print(per_second_table(args.log))
        else:
            first = None
            for count, (role, observation) in enumerate(replay_observations(args.log)):
                if args.limit is not None and count >= args.limit:
                    break
                first = observation.timestamp.value_ns if first is None else first
                point = ("no pupil" if observation.point is None else
                         f"x={observation.point[0]:.4f} y={observation.point[1]:.4f}")
                print(f"+{(observation.timestamp.value_ns - first) / 1e9:8.3f}s {role:9} "
                      f"seq={observation.sequence:<6} q={observation.quality:.2f} {point}")
    except (TypeError, AttributeError, OverflowError) as error:
        print(f"feature_replay: invalid feature log data: {error}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"feature_replay: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
