"""Score the pupil detectors without a camera.

    python tools/pupil_bench frames --library <eyetrack_sdk.dll> --out results.json
    python tools/pupil_bench sequence --library <dll>
    python tools/pupil_bench latency --library <dll>
    python tools/pupil_bench lpw --library <dll> --root <folder with the LPW videos>
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))

import bench
import latency
import lpw
import sequence

COMMANDS = {"frames": bench, "sequence": sequence, "latency": latency, "lpw": lpw}


def main() -> None:
    parser = argparse.ArgumentParser(prog="pupil_bench", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(required=True)
    for name, module in COMMANDS.items():
        about = str(module.__doc__)
        command = commands.add_parser(name, help=about.splitlines()[0], description=about,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
        command.add_argument("--library", default=os.environ.get("EYETRACK_LIBRARY"), help="eyetrack_sdk library")
        module.add_arguments(command)
        command.set_defaults(run=module.main)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
