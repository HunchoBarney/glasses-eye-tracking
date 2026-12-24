"""The bend that a five-dot screen fit adds to its straight maps. Everything here is simulated; no camera is opened.

    python tools/screen_bend compare [--wearers N]    how far off the gaze is without the bend and with it
    python tools/screen_bend learn                    makes bindings/python/eyetrack_sdk/bend_table.py again

Learning takes a few minutes. The wearers of the two never overlap."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))

from eyetrack_sdk import screen_bend
from eyetrack_sdk.screen_map import AffineMap, fit_eye_maps
from simulated_wearers import PICTURE, Array, Wearer, draw_wearer, gazes, pupils, setup_pupils, training_rows

if TYPE_CHECKING:
    from eyetrack_sdk.live_gaze import EyeMap
    from eyetrack_sdk.screen_map import TrainingRow

TABLE_FILE = Path(screen_bend.__file__).with_name("bend_table.py")
LEARN, COMPARE = 1, 2  # The first number of every seed.
LEARNERS, SPREAD = 6000, 1.3
RIDGE = 3e-3
PICTURES = PICTURE, PICTURE
SCREENS = {"14-inch laptop": (310, 174, 550), "24 inch": (531, 299, 650), "27 inch": (600, 337.5, 680),
           "34-inch ultrawide": (797, 334, 700)}


def places(count: int, edge: float) -> Array:
    """A grid of places on the screen, the outer ones this far from its edges."""
    line = np.linspace(edge, 1 - edge, count)
    return np.stack(np.meshgrid(line, line), -1).reshape(-1, 2)


def learn() -> str:
    """The table as Python source."""
    grid = places(9, 0.03)
    facts, rows, bends = [], [], []
    for seed in range(LEARNERS):
        rng = np.random.default_rng([LEARN, seed])
        wearer = draw_wearer(rng, SPREAD)
        clean = pupils(wearer, grid)
        for head_still in (True, False):
            training = training_rows(setup_pupils(wearer, rng, head_still=head_still))
            maps = fit_eye_maps(None, "quick", training)
            both = (screen_bend.eye_facts([(eyes[:2], dot) for eyes, dot in training], 1, PICTURE),
                    screen_bend.eye_facts([(eyes[2:], dot) for eyes, dot in training], -1, PICTURE))
            for eye, side in ((0, 1), (1, -1)):
                facts.append(both[eye])
                rows.append(screen_bend.table_row(both[eye], both[1 - eye]))
                straight = _in_half_screens(_unlimited(maps[eye], clean[:, eye]), side)
                terms = np.array([screen_bend.bend_terms(x, y) for x, y in straight.tolist()])
                bends.append(np.linalg.lstsq(terms, _in_half_screens(grid, side) - straight)[0].ravel())
    known, wanted, seen = np.array(rows), np.array(bends), np.array(facts)
    scale = known.std(0)
    scale[0] = 1  # The constant.
    known /= scale
    ridge = RIDGE * len(known) * np.diag([0.0] + [1.0] * (known.shape[1] - 1))
    table = np.linalg.solve(known.T @ known + ridge, known.T @ wanted) / scale[:, None]
    return "\n".join((
        '"""What the bend of a screen map depends on. Made by: python tools/screen_bend learn"""', "",
        "# For each number that is known about an eye, its share in each part of the bend. See screen_bend.table_row.",
        _source("TABLE", table), "",
        "# The seven facts of the simulated eyes: their mean, and the inverse of their covariance.",
        f"USUAL = ({', '.join(_number(value) for value in seen.mean(0))})",
        _source("SPREAD", np.linalg.inv(np.cov(seen.T))), ""))


def _unlimited(eye_map: EyeMap, seen: Array) -> Array:
    """A straight map's gaze, also past its reach."""
    assert isinstance(eye_map, AffineMap)
    offset = (seen / [size - 1 for size in PICTURE] - eye_map.center) / eye_map.scale
    return np.asarray(np.column_stack([np.ones(len(seen)), offset]) @ np.array(eye_map.coefficients).T)


def _in_half_screens(points: Array, side: int) -> Array:
    return np.asarray((2 * points - 1) * [side, 1])


def _number(value: float) -> str:
    return f"{value:.5g}"


def _source(name: str, table: Array) -> str:
    lines = []
    for row in table:
        line = "    ("
        for value in row:
            if len(line) + len(_number(value)) + 2 > 118:
                lines.append(line.rstrip())
                line = "     "
            line += _number(value) + ", "
        lines.append(line.rstrip(", ") + "),")
    return "\n".join((f"{name} = (", *lines, ")"))


def errors(wearer: Wearer, training: list[TrainingRow], looked_at: Array, seen: Array) -> tuple[Array, Array]:
    """How far off the gaze of both eyes together is at each place, in degrees: without the bend and with it."""
    straight, bent = (fit_eye_maps(None, "quick", training, pictures) for pictures in (None, PICTURES))
    results = [wearer.screen.degrees(looked_at, np.mean([gazes(maps[eye], seen[:, eye]) for eye in (0, 1)], 0))
               for maps in (straight, bent)]
    return results[0], results[1]


def compare(count: int) -> None:
    looked_at = places(6, 0.05)
    print(f"{count} simulated wearers for each screen. Degrees off, for the middle wearer and for the one that "
          "19 of 20 stay below.")
    for name, screen in SCREENS.items():
        for head_still in (True, False):
            off = []
            for seed in range(count):
                rng = np.random.default_rng([COMPARE, seed])
                wearer = draw_wearer(rng, screen=screen)
                training = training_rows(setup_pupils(wearer, rng, head_still=head_still))
                off.append([np.sqrt(np.nanmean(error ** 2))
                            for error in errors(wearer, training, looked_at, pupils(wearer, looked_at))])
            straight, bent = np.array(off).T
            print(f"{name:18}{'still head' if head_still else 'head sways in setup':20} "
                  f"straight {np.median(straight):.2f} / {np.percentile(straight, 95):.2f}   "
                  f"bent {np.median(bent):.2f} / {np.percentile(bent, 95):.2f}   "
                  f"worse for {(bent > straight).sum()}, by up to {max(0, (bent - straight).max()):.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("compare").add_argument("--wearers", type=int, default=100)
    commands.add_parser("learn")
    options = parser.parse_args()
    if options.command == "learn":
        TABLE_FILE.write_text(learn(), encoding="utf-8", newline="\n")
    else:
        compare(options.wearers)


if __name__ == "__main__":
    main()
