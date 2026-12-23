"""How far the gaze was off, worked out from what was seen on each dot. No cameras and no windows.

Places are in pixels from the top left corner of the main screen."""
from __future__ import annotations

import json
import math
import os
import statistics
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, NotRequired, TypedDict, cast

if TYPE_CHECKING:
    from eyetrack_sdk.calibration_store import FitMapping

Place = tuple[float, float]

KIND, VERSION = "eyetrack-accuracy", 1
LABELS = {
    "after_setup": "Right after setup",
    "after_a_while": "After a while",
    "off_and_on": "After taking the glasses off and on",
    "head_moves": "With small head movements",
}
AREAS = ("Top left", "Top", "Top right", "Left", "Middle", "Right", "Bottom left", "Bottom", "Bottom right")


@dataclass(frozen=True)
class Viewing:
    """The main screen and how far away it is. The eyes are taken to be straight in front of its middle."""
    pixels: tuple[int, int]
    size_mm: tuple[float, float]
    distance_mm: float

    def degrees(self, a: Place, b: Place) -> float:
        """The angle between two places as the eyes see it. A pixel at the edge is further away and seen at a slant,
        so it covers less than one in the middle."""
        (ax, ay, az), (bx, by, bz) = self._from_eyes(a), self._from_eyes(b)
        across = math.hypot(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)
        return math.degrees(math.atan2(across, ax * bx + ay * by + az * bz))

    def _from_eyes(self, place: Place) -> tuple[float, float, float]:
        x, y = ((at - (count - 1) / 2) * size / count for at, count, size in zip(place, self.pixels, self.size_mm))
        return x, y, self.distance_mm


class Look(NamedTuple):
    """Where the gaze was at one moment. None is missing."""
    gaze: Place | None
    """As it is exported, from both eyes or from the one that is seen."""
    dot: Place | None
    """Where the app draws its gaze dot."""
    right: Place | None
    """As it would be exported from this eye alone."""
    left: Place | None


SOURCES = {"gaze": "Gaze, both eyes together", "dot": "The dot on the screen",
           "right": "Right eye alone", "left": "Left eye alone"}

DotLooks = tuple[Place, list[Look]]  # One dot, and every moment that was measured on it.


class Miss(TypedDict):
    degrees: float
    pixels: float


class Score(TypedDict):
    missing: float
    """The share of the time without a value. The other numbers say nothing about that time."""
    dots_missed: int
    """Dots on which there was never a value."""
    median: NotRequired[Miss]
    """Absent, like the rest, when there was never a value at all."""
    p95: NotRequired[Miss]
    offset: NotRequired[Miss]
    """From a dot to the middle of the looks at it, averaged over the dots."""
    shake: NotRequired[Miss]
    """How far the looks at one dot spread around their own middle (standard deviation)."""
    shift: NotRequired[Place]
    """The part of the offset that is the same on every dot, in pixels to the right and down."""


def score(viewing: Viewing, dots: Sequence[DotLooks], source: str) -> Score:
    moments = sum(len(looks) for _, looks in dots)
    found = [(place, [point for look in looks if (point := getattr(look, source)) is not None])
             for place, looks in dots]
    seen = [(place, points) for place, points in found if points]
    result: Score = {"missing": 1 - sum(len(points) for _, points in seen) / moments if moments else 1.0,
                     "dots_missed": len(dots) - len(seen)}
    if not seen:
        return result
    middles = [_middle(points) for _, points in seen]

    def measured(summary: Callable[[Callable[[Place, Place], float]], float]) -> Miss:
        return {"degrees": summary(viewing.degrees), "pixels": summary(math.dist)}

    def misses(distance: Callable[[Place, Place], float]) -> list[float]:
        return [distance(place, point) for place, points in seen for point in points]

    result["median"] = measured(lambda distance: statistics.median(misses(distance)))
    result["p95"] = measured(lambda distance: statistics.quantiles(misses(distance), n=20, method="inclusive")[-1])
    result["offset"] = measured(lambda distance: statistics.mean(
        distance(place, middle) for (place, _), middle in zip(seen, middles)))
    result["shake"] = measured(lambda distance: math.sqrt(statistics.mean(
        statistics.mean(distance(middle, point) ** 2 for point in points)
        for (_, points), middle in zip(seen, middles))))
    result["shift"] = _middle([(middle[0] - place[0], middle[1] - place[1])
                               for (place, _), middle in zip(seen, middles)])
    return result


def _middle(points: Sequence[Place]) -> Place:
    x, y = (statistics.mean(values) for values in zip(*points))
    return x, y


def area(place: Place, pixels: tuple[int, int]) -> str:
    """Which ninth of the screen a place is in."""
    column, row = (min(2, max(0, int(3 * at / count))) for at, count in zip(place, pixels))
    return AREAS[3 * row + column]


class Conditions(TypedDict):
    """What a run was made with."""
    simulated: bool
    label: str
    screen_px: tuple[int, int]
    screen_mm: tuple[float, float]
    screen_size_from: str
    """"windows" or "typed"."""
    distance_mm: float
    camera_mode: str
    fit: int
    """The number of the saved fit, to tell whether two runs used the same one."""
    correction_px: Place
    """How far the wearer has moved the dot. The exported gaze does not include it."""
    would_doubt: bool
    """The eyes disagreed for so long that the app would have stopped and asked for a check."""


class Times(NamedTuple):
    """When a dot was painted, and from when to when the eyes were measured on it."""
    painted_ns: int
    from_ns: int
    to_ns: int


class Replay(TypedDict):
    """All that another formula needs to work a run out again. Every time is on the clock that stamps the pictures
    when they arrive."""
    fit: FitMapping
    """As it is saved. In its training rows a pupil is x / (width - 1), y / (height - 1) of the upright picture,
    and a dot the same of the fit's surface."""
    offset: Place
    """The wearer's own correction of the dot, as a share of the fit's surface."""
    scope: str
    """Whether the fit covers the "main" screen or "all"."""
    surface_px: tuple[int, int]
    """The fit's surface as the app lays it over the screens now."""
    main_in_surface_px: tuple[int, int, int, int]
    """Left, top, width and height of the main screen in it."""
    detector: str
    detector_version: int
    times: list[Times]
    """Of each dot, in the order of the looks."""
    picture_px: dict[str, tuple[int, int]]
    """The width and height of each eye's pictures, turned upright."""
    columns: list[str]
    """The names of the values of a picture: see Pictures in run.py."""
    pictures: list[list[str | float | None]]


class Run(Conditions):
    kind: str
    version: int
    when: str
    scores: dict[str, Score]
    areas: dict[str, Score]
    """Of the exported gaze."""
    looks: list[DotLooks]
    replay: Replay | None


def make_run(conditions: Conditions, dots: list[DotLooks], replay: Replay | None = None) -> Run:
    pixels = conditions["screen_px"]
    viewing = Viewing(pixels, conditions["screen_mm"], conditions["distance_mm"])
    return {**conditions, "kind": KIND, "version": VERSION,
            "when": datetime.now().astimezone().isoformat(timespec="seconds"),
            "scores": {source: score(viewing, dots, source) for source in SOURCES},
            "areas": {name: score(viewing, [dot for dot in dots if area(dot[0], pixels) == name], "gaze")
                      for name in AREAS},
            "looks": [(place, [Look(*map(_rounded, look)) for look in looks]) for place, looks in dots],
            "replay": replay}


def _rounded(place: Place | None) -> Place | None:
    return None if place is None else (round(place[0], 1), round(place[1], 1))


# On this PC.

def results_folder() -> Path:
    """Not in the project folder, and not in the part of a Windows account that can follow it to other PCs."""
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    return base / "EyeTrack" / "accuracy"


def save_run(folder: Path, run: Run) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    name = run["when"][:19].replace(":", "-") + ("-SIMULATED" if run["simulated"] else "")
    path = folder / f"{name}.json"
    with path.open("x", encoding="utf-8") as output:
        json.dump(run, output, allow_nan=False)
    return path


def load_runs(folder: Path, *, simulated: bool) -> list[Run]:
    """The saved runs, oldest first. Simulated and real ones are never in one list."""
    runs: list[Run] = []
    for path in sorted(folder.glob("*.json")):
        try:
            run = json.loads(path.read_bytes())
        except (OSError, ValueError):
            continue
        if (isinstance(run, dict) and (run.get("kind"), run.get("version")) == (KIND, VERSION) and
                run.get("simulated") is simulated):
            runs.append(cast("Run", run))
    return runs


# In words.

def share(part: float) -> str:
    return "less than 1%" if 0 < part < 0.01 else f"{part:.0%}"


def amount(miss: Miss | None) -> str:
    return "–" if miss is None else f"{miss['degrees']:.2f}° · {miss['pixels']:.0f} px"


def headline(run: Run) -> str:
    median = run["scores"]["gaze"].get("median")
    words = ("EyeTrack never had a valid gaze" if median is None else
             f"Usually off by {median['degrees']:.1f} degrees ({median['pixels']:.0f} pixels)")
    return f"SIMULATED, not a real result: {words[0].lower()}{words[1:]}" if run["simulated"] else words


def remarks(run: Run) -> list[str]:
    """What has to be known to read the headline right."""
    gaze = run["scores"]["gaze"]
    lines = [f"There was no valid gaze for {share(gaze['missing'])} of the time. That time is not in the numbers."
             if gaze["missing"] else "There was a valid gaze all the time."]
    if gaze["dots_missed"]:
        lines.append(f"{gaze['dots_missed']} of {len(run['looks'])} dots had no valid gaze at all.")
    if run["would_doubt"]:
        lines.append("Your eyes seemed to look at different places for a while. EyeTrack itself would have stopped "
                     "there and asked for a check of the screen fit.")
    if any(run["correction_px"]):
        x, y = run["correction_px"]
        lines.append(f"You have moved the dot by hand ({_way(x, y)}). The dot includes this, the gaze does not.")
    return lines


def _way(x: float, y: float) -> str:
    return (f"{abs(x):.0f} px {'right' if x > 0 else 'left'}, {abs(y):.0f} px {'down' if y > 0 else 'up'}")


def score_rows(run: Run) -> list[list[str]]:
    rows = [["", "Usually off by", "95% within", "Steady offset", "Shake", "No value"]]
    for source, name in SOURCES.items():
        result = run["scores"][source]
        rows.append([name, *(amount(miss) for miss in _misses(result)), share(result["missing"])])
    return rows


def _misses(result: Score) -> Iterable[Miss | None]:
    return result.get("median"), result.get("p95"), result.get("offset"), result.get("shake")


def shift_note(run: Run) -> str | None:
    shift = run["scores"]["gaze"].get("shift")
    return None if shift is None else f"On every dot alike, the gaze was {_way(*shift)}."


def area_rows(run: Run) -> list[list[str]]:
    """The nine parts of the screen, laid out as they are on it."""
    cells = []
    for name in AREAS:
        result = run["areas"][name]
        gap = f"\nNo gaze {share(result['missing'])}" if result["missing"] else ""
        cells.append(f"{name}\n{amount(result.get('median'))}{gap}")
    return [cells[start:start + 3] for start in range(0, 9, 3)]


def run_rows(runs: Sequence[Run]) -> list[list[str]]:
    """Runs beside each other, the newest first."""
    rows = [["When", "Kind of run", "Usually off by", "95% within", "Steady offset", "Shake", "No gaze", "The dot"]]
    for run in reversed(runs):
        gaze = run["scores"]["gaze"]
        rows.append([f"{datetime.fromisoformat(run['when']):%d %b %H:%M}", LABELS.get(run["label"], run["label"]),
                     *(amount(miss) for miss in _misses(gaze)), share(gaze["missing"]),
                     amount(run["scores"]["dot"].get("median"))])
    return rows
