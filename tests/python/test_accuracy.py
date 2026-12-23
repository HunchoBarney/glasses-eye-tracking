"""The accuracy test: with eyes whose error is known, it must report that error. No camera is opened."""
import json
import math
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import app_rig
import tools_path
from app_rig import needs_qt
from clocks import MS, Timers
from controller_rig import EYES, SCREEN, ControllerTest
from synthetic_eyes import eyes_looking_at

from accuracy import results, screen_size
from accuracy.results import AREAS, Look, Viewing, area, load_runs, make_run, score
from eyetrack_sdk.calibration_store import CalibrationStore
from eyetrack_sdk.desktop import Display, virtual_normalized
from eyetrack_sdk.experimental import EyeFeature
from eyetrack_sdk.fit_checks import MIN_SAMPLES
from eyetrack_sdk.fit_dots import FitDots
from eyetrack_sdk.fit_screens import FitSurface
from eyetrack_sdk.hold import Hold
from eyetrack_sdk.live_gaze import EyeObservation, Gaze, LiveGaze
from eyetrack_sdk.presentation import ReferencePresenter
from eyetrack_sdk.samples import ClockDomain, SourceKind, Timestamp
from eyetrack_sdk.screen_map import fit_eye_maps
from eyetrack_sdk.tracking import (
    QUICK_TRAIN_TARGETS,
    QUICK_VALIDATION_TARGETS,
    RECHECK_TARGETS,
    TRAIN_TARGETS,
    VALIDATION_TARGETS,
)

try:
    from accuracy import run as accuracy_run
    from accuracy.run import PLACES, AccuracyRun, Dots, NotReady, ReadOnlyFits, SavedSetup, read_setup
except ImportError:  # Without PySide6 the app's parts cannot be loaded.
    accuracy_run = None

PIXELS, SIZE_MM, DISTANCE_MM = (2560, 1440), (590.0, 334.0), 620.0
VIEWING = Viewing(PIXELS, SIZE_MM, DISTANCE_MM)
CONDITIONS = {"simulated": True, "label": "after_setup", "screen_px": PIXELS, "screen_mm": SIZE_MM,
              "screen_size_from": "windows", "distance_mm": DISTANCE_MM, "camera_mode": "detail", "fit": 7,
              "correction_px": (0.0, 0.0), "would_doubt": False}


def pictures_of(run):
    return [dict(zip(run["replay"]["columns"], values, strict=True)) for values in run["replay"]["pictures"]]


def assert_replays(test, run, api):
    """The saved numbers alone, put through the app's own formula, must give the gaze that was measured."""
    replay = run["replay"]
    fit, surface, (left, top, *size) = replay["fit"], replay["surface_px"], replay["main_in_surface_px"]
    test.assertEqual(size, run["screen_px"])
    maps = fit_eye_maps(api, fit["mode"], [(row[:4], row[4:]) for row in fit["training"]])
    moments = {}
    for picture in pictures_of(run):
        moments.setdefault(picture["arrived_ns"], {})[picture["eye"]] = picture
    for source, eyes in enumerate((("right", "left"), None, ("right",), ("left",))):
        if eyes is None:
            continue  # The dot on the screen has a motion of its own.
        gaze, again = LiveGaze(SourceKind.REPLAY), [[] for _ in replay["times"]]
        for at_ns, pictures in moments.items():
            now, pair = Timestamp(at_ns, 1, ClockDomain.REPLAY, True), []
            for eye in "right", "left":
                picture, size = pictures[eye], replay["picture_px"][eye]
                point = (picture["x"] / (size[0] - 1), picture["y"] / (size[1] - 1)) if picture["valid"] else None
                pair.append(EyeObservation(picture["number"], now, SourceKind.REPLAY, point, picture["quality"] or 0.0)
                            if eye in eyes else None)
            look = gaze.look(maps, tuple(pair), now, doubted=False)
            if isinstance(look, Gaze):
                again[picture["dot"]].append((look.point[0] * (surface[0] - 1) - left,
                                              look.point[1] * (surface[1] - 1) - top))
        for (_, looks), points in zip(run["looks"], again, strict=True):
            for measured in (look[source] for look in looks if look[source]):
                test.assertLess(min(math.dist(measured, point) for point in points), 0.1, eyes)


def seen(*points):
    return [Look(point, point, point, point) for point in points]


class DegreeTests(unittest.TestCase):
    MIDDLE = 1279.5, 719.5

    def test_in_the_middle_it_is_the_size_over_the_distance(self):
        for x, y, mm in ((100, 0, 100 * 590 / 2560), (0, 100, 100 * 334 / 1440)):
            place = self.MIDDLE[0] + x, self.MIDDLE[1] + y
            self.assertAlmostEqual(VIEWING.degrees(self.MIDDLE, place), math.degrees(math.atan(mm / 620)), places=9)

    def test_away_from_the_middle_the_same_pixels_are_a_smaller_angle(self):
        left, right = (2400, 719.5), (2500, 719.5)
        from_middle = [math.degrees(math.atan((x - self.MIDDLE[0]) * 590 / 2560 / 620)) for x, _ in (left, right)]
        self.assertAlmostEqual(VIEWING.degrees(left, right), from_middle[1] - from_middle[0], places=9)
        self.assertLess(VIEWING.degrees(left, right), 0.86 * VIEWING.degrees(self.MIDDLE, (1379.5, 719.5)))

    def test_in_a_corner_it_agrees_with_the_three_sides_of_the_triangle(self):
        a, b = (40, 30), (190, 130)
        across = math.hypot(150 * 590 / 2560, 100 * 334 / 1440)
        sides = [math.sqrt(((x - 1279.5) * 590 / 2560) ** 2 + ((y - 719.5) * 334 / 1440) ** 2 + 620 ** 2)
                 for x, y in (a, b)]
        cosine = (sides[0] ** 2 + sides[1] ** 2 - across ** 2) / (2 * sides[0] * sides[1])
        self.assertAlmostEqual(VIEWING.degrees(a, b), math.degrees(math.acos(cosine)), places=6)


class ScoreTests(unittest.TestCase):
    PLACES = [(x, y) for y in (100, 700, 1300) for x in (120, 1280, 2440)]

    def noisy(self, offset, spread, *, count=2000):
        noise = random.Random(5)
        return [(place, seen(*((place[0] + offset[0] + noise.gauss(0, spread),
                                place[1] + offset[1] + noise.gauss(0, spread)) for _ in range(count))))
                for place in self.PLACES]

    def test_a_steady_offset_is_all_offset(self):
        result = score(VIEWING, self.noisy((30, -40), 0, count=5), "gaze")
        for name in "median", "p95", "offset":
            self.assertAlmostEqual(result[name]["pixels"], 50)
        self.assertAlmostEqual(result["shake"]["pixels"], 0)
        self.assertEqual([round(value, 6) for value in result["shift"]], [30, -40])

    def test_shake_is_all_shake(self):
        result = score(VIEWING, self.noisy((0, 0), 20), "gaze")
        # Known for normal noise of 20 px on each axis: half of it is within 20 * sqrt(2 ln 2), 95% within
        # 20 * sqrt(2 ln 20), and the whole spread is 20 * sqrt(2).
        self.assertAlmostEqual(result["median"]["pixels"], 20 * math.sqrt(2 * math.log(2)), delta=0.4)
        self.assertAlmostEqual(result["p95"]["pixels"], 20 * math.sqrt(2 * math.log(20)), delta=0.8)
        self.assertAlmostEqual(result["shake"]["pixels"], 20 * math.sqrt(2), delta=0.3)
        self.assertLess(result["offset"]["pixels"], 1.5)

    def test_offset_and_shake_are_told_apart(self):
        result = score(VIEWING, self.noisy((60, 25), 12), "gaze")
        self.assertAlmostEqual(result["offset"]["pixels"], 65, delta=0.5)
        self.assertAlmostEqual(result["shake"]["pixels"], 12 * math.sqrt(2), delta=0.3)

    def test_opposite_offsets_are_an_offset_but_no_shift(self):
        dots = [((500, 700), seen((530, 700))), ((2000, 700), seen((1970, 700)))]
        result = score(VIEWING, dots, "gaze")
        self.assertAlmostEqual(result["offset"]["pixels"], 30)
        self.assertEqual(result["shift"], (0, 0))

    def test_degrees_are_worked_out_for_each_moment(self):
        result = score(VIEWING, [((2440, 700), seen((2500, 700)))], "gaze")
        self.assertAlmostEqual(result["median"]["degrees"], VIEWING.degrees((2440, 700), (2500, 700)))

    def test_missing_gaze_is_counted_and_changes_no_other_number(self):
        nothing = Look(None, None, None, None)
        dots = [((500, 700), seen((510, 700)) + [nothing] * 3), ((2000, 700), [nothing] * 4)]
        result = score(VIEWING, dots, "gaze")
        self.assertEqual((result["missing"], result["dots_missed"]), (7 / 8, 1))
        self.assertAlmostEqual(result["median"]["pixels"], 10)
        self.assertEqual(score(VIEWING, dots[1:], "gaze"), {"missing": 1, "dots_missed": 1})

    def test_each_source_has_its_own_numbers(self):
        dots = [((500, 700), [Look((510, 700), (520, 700), (530, 700), None)])]
        misses = [score(VIEWING, dots, source)["median"]["pixels"] for source in ("gaze", "dot", "right")]
        self.assertEqual([round(miss) for miss in misses], [10, 20, 30])
        self.assertEqual(score(VIEWING, dots, "left")["missing"], 1)


class SavedRunTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name) / "accuracy"

    def make(self, looks=((1300, 720),), **conditions):
        return make_run({**CONDITIONS, **conditions}, [((1280, 720), seen(*looks))])

    def test_a_run_comes_back_as_it_was_saved(self):
        made = self.make()
        results.save_run(self.folder, made)
        self.assertEqual(load_runs(self.folder, simulated=True), [json.loads(json.dumps(made))])

    def test_a_simulated_run_never_looks_real(self):
        self.assertIn("SIMULATED", results.save_run(self.folder, self.make()).name)
        self.assertIn("SIMULATED, not a real result", results.headline(self.make()))
        self.assertEqual(load_runs(self.folder, simulated=False), [])
        self.assertNotIn("SIMULATED", results.headline(self.make(simulated=False)))

    def test_a_damaged_file_does_not_hide_the_others(self):
        results.save_run(self.folder, self.make())
        for name, content in (("a", "{"), ("b", "[]"), ("c", '{"kind": "other"}')):
            (self.folder / f"{name}.json").write_text(content)
        self.assertEqual(len(load_runs(self.folder, simulated=True)), 1)

    def test_the_words_say_what_was_measured_and_what_was_not(self):
        run = self.make(looks=[(1347, 720)], simulated=False)
        degrees = VIEWING.degrees((1280, 720), (1347, 720))
        self.assertEqual(results.headline(run), f"Usually off by {degrees:.1f} degrees (67 pixels)")
        self.assertEqual(results.remarks(run), ["There was a valid gaze all the time."])
        nothing = make_run({**CONDITIONS, "simulated": False, "would_doubt": True, "correction_px": (12, -5)},
                           [((1280, 720), [Look(None, None, None, None)])])
        self.assertEqual(results.headline(nothing), "EyeTrack never had a valid gaze")
        text = " ".join(results.remarks(nothing))
        for part in "100% of the time", "1 of 1 dots", "asked for a check", "12 px right, 5 px up":
            self.assertIn(part, text)

    def test_runs_stand_side_by_side_with_the_newest_first(self):
        runs = [self.make(), {**self.make(label="off_and_on"), "when": "2026-12-24T09:30:00-08:00"}]
        rows = results.run_rows(runs)
        self.assertEqual([row[1] for row in rows[1:]], ["After taking the glasses off and on", "Right after setup"])
        self.assertEqual({len(row) for row in rows}, {8})


class ScreenSizeTests(unittest.TestCase):
    def edid(self, *, cm=(60, 35), mm=(590, 334), clock=1):
        data = bytearray(128)
        data[21:23] = cm
        data[54] = clock
        data[66], data[67], data[68] = mm[0] & 255, mm[1] & 255, (mm[0] >> 8) << 4 | mm[1] >> 8
        return bytes(data)

    def test_the_exact_size_is_read(self):
        self.assertEqual(screen_size.edid_size(self.edid(), (2560, 1440)), (590, 334))

    def test_a_screen_turned_on_its_side_is_turned_too(self):
        self.assertEqual(screen_size.edid_size(self.edid(), (1440, 2560)), (334, 590))

    def test_a_size_that_cannot_be_right_is_no_size(self):
        for case, edid, pixels in (
                ("no EDID", b"", (2560, 1440)), ("a projector", self.edid(cm=(0, 0)), (2560, 1440)),
                ("only a shape", self.edid(mm=(160, 90)), (2560, 1440)),
                ("no resolution", self.edid(clock=0), (2560, 1440)),
                ("a stretched picture", self.edid(), (1920, 1440))):
            with self.subTest(case):
                self.assertIsNone(screen_size.edid_size(edid, pixels))


@needs_qt
class DotTests(unittest.TestCase):
    def test_no_dot_is_one_of_setup(self):
        used = {*TRAIN_TARGETS, *VALIDATION_TARGETS, *QUICK_TRAIN_TARGETS, *QUICK_VALIDATION_TARGETS, *RECHECK_TARGETS}
        self.assertEqual(len(set(PLACES)), len(PLACES))
        self.assertGreater(min(math.dist(place, dot) for place in PLACES for dot in used), 0.07)

    def test_the_dots_cover_the_whole_screen(self):
        pixels = [(x * 2559, y * 1439) for x, y in PLACES]
        self.assertEqual({area(place, PIXELS) for place in pixels}, set(AREAS))
        for axis in 0, 1:
            values = [place[axis] for place in PLACES]
            self.assertLess(min(values), 0.08)
            self.assertGreater(max(values), 0.92)

    def test_the_rhythm_is_that_of_setup(self):
        dots, now = Dots(2), 1_000
        dots.follow(now + 10_000 * MS)
        self.assertEqual(dots.collection(now)["phase"], "presenting", "no time runs before the dot is painted")
        for index, lead in enumerate((FitDots.START_NS, 0)):
            self.assertEqual(dots.index, index)
            dots.painted(dots.token, now)
            begins = now + lead + FitDots.SETTLE_NS
            self.assertFalse(dots.follow(begins - 1))
            self.assertEqual(dots.collection(begins - 1)["phase"], "settle")
            for step in range(20):
                self.assertTrue(dots.follow(begins + step * 60 * MS))
            self.assertTrue(dots.follow(begins + Hold.DURATION_NS - 1))
            self.assertFalse(dots.follow(begins + Hold.DURATION_NS))
            now = begins + Hold.DURATION_NS + 50 * MS
            dots.painted(dots.token, now)
            self.assertEqual(dots.collection(now)["phase"], "captured")
            dots.follow(now + FitDots.FEEDBACK_NS - 1)
            self.assertEqual(dots.index, index)
            now += FitDots.FEEDBACK_NS
            dots.follow(now)
        self.assertTrue(dots.done)

    def test_a_busy_pc_makes_a_dot_stay_and_never_leaves_it_unmeasured(self):
        dots = Dots(1)
        dots.painted(dots.token, 0)
        late = 60_000 * MS
        measured = 0
        while dots.follow(late + measured * 16 * MS):
            measured += 1
        self.assertEqual(measured, MIN_SAMPLES)
        self.assertTrue(dots.captured)


@needs_qt
class KnownEyesTests(ControllerTest):
    """The app's real tracking and a saved fit, with eyes that miss every dot by a known distance."""
    SCREENS, SCOPE, MAIN_IN_SURFACE = (SCREEN,), "main", [0, 0, 1200, 700]

    def setUp(self):
        super().setUp()
        self.controller.update_displays(self.SCREENS)
        self.start_patch("accuracy.run.time", SimpleNamespace(monotonic=self.clock.monotonic))
        self.store, self.calibration_id = self.saved_fit()
        width, height = FitSurface(self.SCREENS).size
        self.store.save_offset((24 / (width - 1), -14 / (height - 1)))  # The wearer has moved the dot this far.
        self.before = self.store.path.read_bytes()
        self.right_miss = self.left_miss = 0, 0
        self.eyes_open = self.camera_sends = lambda run: True

    def start_run(self, **runtime):
        self.live = self.new_runtime(**runtime)
        self.idle.clear()
        setup = SavedSetup(lambda: self.live, ReadOnlyFits(self.store.path.parent, wearer=self.store.wearer),
                           "detail", "balanced")
        run = AccuracyRun(setup, self.SCREENS, ReferencePresenter(self.root, self.marker))
        self.addCleanup(run.close)
        for role in EYES:
            self.live.feature_log.set_stream(role, width=640, height=480, orientation=None)
        return run

    def finish(self, run):
        """60 frames and 30 pictures a second, until the run has ended."""
        for frame in range(6_000):
            self.clock.ns += 16_666_667
            if frame % 2 and self.camera_sends(run):
                self.look(run)
            run.tick()
            while self.idle:
                self.idle.pop(0)()
            if run.state in ("done", "failed"):
                return run
        raise AssertionError("The run did not end")

    def look(self, run):
        self.sequence += 1
        now, place = self.clock.now(), PLACES[min(run.dots.index, len(PLACES) - 1)]
        right, left = (virtual_normalized(self.SCREENS, (SCREEN.left + place[0] * 1199 + x, place[1] * 699 + y))
                       for x, y in (self.miss_now(self.right_miss), self.miss_now(self.left_miss)))
        pair = eyes_looking_at(right, now, self.sequence, SourceKind.LIVE, left_point=left)
        self.live.observations = dict(zip(EYES, pair, strict=True)) if self.eyes_open(run) else {}
        for role, eye in zip(EYES, pair):
            pupil = (EyeFeature(True, eye.point[0] * 639, eye.point[1] * 479, 21.0, 18.0, eye.quality, 0.3, 0.9, 0.4)
                     if self.eyes_open(run) else EyeFeature.missing())
            self.live.feature_log.record(role, sequence=self.sequence, timestamp=now, source_kind=SourceKind.LIVE,
                                         detector="v9", feature=pupil, confidence=pupil.quality, state="tracking")
        self.live.dot.submit(self.live.session.estimate(self.live.gaze_pair(), now))

    def miss_now(self, miss):
        return miss

    def saved(self, run):
        made = make_run({**CONDITIONS, "screen_px": (1200, 700), "screen_mm": (276, 161)}, run.looks, run.replay)
        return json.loads(json.dumps(made, allow_nan=False))

    def scores(self, run):
        return self.saved(run)["scores"]

    def assert_file_unchanged(self):
        self.assertEqual(self.store.path.read_bytes(), self.before)

    def test_it_reports_the_offset_of_each_eye_of_both_and_of_the_dot(self):
        self.right_miss, self.left_miss = (30, 10), (-10, 20)
        run = self.finish(self.start_run())
        self.assertEqual((run.state, run.fit_id), ("done", self.calibration_id))
        self.assertTrue(all(60 <= len(looks) <= 75 for _, looks in run.looks), "1.2 s on each dot")
        for (place, _), (x, y) in zip(run.looks, PLACES):
            self.assertLess(math.dist(place, (x * 1199, y * 699)), 1, "from the corner of this screen")
        scores = self.scores(run)
        corrected = 10 + 24, 15 - 14
        self.assertEqual([round(value, 6) for value in run.correction_px], [24, -14])
        for source, miss, delta in (("right", (30, 10), 0.1), ("left", (-10, 20), 0.1), ("gaze", (10, 15), 0.1),
                                    ("dot", corrected, 2)):
            with self.subTest(source):
                self.assertAlmostEqual(scores[source]["median"]["pixels"], math.hypot(*miss), delta=delta)
                self.assertAlmostEqual(scores[source]["offset"]["pixels"], math.hypot(*miss), delta=delta)
                self.assertLess(scores[source]["shake"]["pixels"], 1)
                self.assertEqual(scores[source]["missing"], 0)
                for value, known in zip(scores[source]["shift"], miss):
                    self.assertAlmostEqual(value, known, delta=delta)
        self.assertFalse(run.would_doubt)
        self.assert_file_unchanged()

    def test_a_slow_wobble_of_known_size_is_shake_and_not_offset(self):
        self.right_miss = self.left_miss = 40, 0
        # One round while a dot is measured, 25 px to each side: slow enough for the smoothing to let it through.
        self.miss_now = lambda miss: (miss[0] + 25 * math.sin(self.clock.monotonic() / 1.2 * 2 * math.pi), miss[1])
        scores = self.scores(self.finish(self.start_run()))
        self.assertAlmostEqual(scores["gaze"]["offset"]["pixels"], 40, delta=2)
        self.assertAlmostEqual(scores["gaze"]["shake"]["pixels"], 25 / math.sqrt(2), delta=2.5)

    def test_the_saved_numbers_alone_give_the_same_gaze_again(self):
        self.right_miss, self.left_miss = (30, 10), (-10, 20)
        self.miss_now = lambda miss: (miss[0] + 25 * math.sin(self.clock.monotonic() / 1.2 * 2 * math.pi), miss[1])
        self.eyes_open = lambda run: self.sequence % 7
        assert_replays(self, self.saved(self.finish(self.start_run())), self.live.experimental)

    def test_every_picture_is_kept_from_the_first_dot_to_the_end_of_the_last(self):
        self.eyes_open = lambda run: self.sequence % 7
        saved = self.saved(self.finish(self.start_run()))
        replay, pictures, frame = saved["replay"], pictures_of(saved), 34 * MS
        for eye in "right", "left":
            numbers = [picture["number"] for picture in pictures if picture["eye"] == eye]
            self.assertEqual(numbers, list(range(numbers[0], numbers[-1] + 1)), "none is left out")
        times = [picture["arrived_ns"] for picture in pictures]
        self.assertTrue(0 <= times[0] - replay["times"][0][0] < frame, "nothing from before the dots")
        self.assertTrue(0 <= replay["times"][-1][2] - times[-1] < frame)
        for index, (painted_ns, from_ns, to_ns) in enumerate(replay["times"]):
            self.assertEqual(from_ns - painted_ns, FitDots.SETTLE_NS + (0 if index else FitDots.START_NS))
            self.assertGreaterEqual(to_ns - from_ns, Hold.DURATION_NS)
            ours = [picture for picture in pictures if picture["dot"] == index]
            self.assertTrue(all(picture["arrived_ns"] >= painted_ns for picture in ours))
            self.assertEqual([picture["measured"] for picture in ours],
                             [from_ns <= picture["arrived_ns"] <= to_ns for picture in ours])
            self.assertTrue(70 <= sum(picture["measured"] for picture in ours) <= 76, "both eyes for 1.2 s")
        found = next(picture for picture in pictures if picture["number"] % 7)
        self.assertEqual([found[name] for name in replay["columns"][8:]], [21, 18, 0.3, 0.8, 0.9, 0.4, "tracking"])
        shut = next(picture for picture in pictures if picture["number"] % 7 == 0)
        self.assertEqual([shut[name] for name in replay["columns"][5:-1]], [False, *[None] * 8])

    def test_the_fit_is_kept_as_it_was_saved(self):
        replay, file = self.saved(self.finish(self.start_run()))["replay"], json.loads(self.before)
        for name in "training", "mode", "width", "height", "calibration_id":
            self.assertEqual(replay["fit"][name], file["mapping"][name])
        self.assertEqual((replay["offset"], replay["scope"]), (file["offset"], self.SCOPE))
        self.assertEqual((replay["detector"], replay["detector_version"]), ("v9", 9))
        self.assertEqual(replay["picture_px"], {"right": [640, 480], "left": [640, 480]})
        self.assertEqual(replay["surface_px"], [replay["fit"]["width"], replay["fit"]["height"]])
        self.assertEqual(replay["main_in_surface_px"], self.MAIN_IN_SURFACE)


    def test_shut_eyes_are_missing_time_and_never_a_better_error(self):
        self.right_miss = self.left_miss = 20, 0
        self.eyes_open = lambda run: run.dots.index % 4 != 3
        run = self.finish(self.start_run())
        scores = self.scores(run)
        self.assertAlmostEqual(scores["gaze"]["missing"], 0.25, delta=0.02)
        self.assertEqual(scores["gaze"]["dots_missed"], 4)
        self.assertAlmostEqual(scores["gaze"]["median"]["pixels"], 20, delta=0.1)
        self.assertGreater(scores["dot"]["p95"]["pixels"], 200, "the dot is held on the dot before")

    def test_a_single_picture_without_eyes_is_missing_time(self):
        self.eyes_open = lambda run: self.sequence % 3
        self.assertAlmostEqual(self.scores(self.finish(self.start_run()))["gaze"]["missing"], 1 / 3, delta=0.02)

    def test_gaze_from_an_old_picture_is_missing_time(self):
        self.camera_sends = lambda run: run.dots.index % 4 != 3
        self.assertAlmostEqual(self.scores(self.finish(self.start_run()))["gaze"]["missing"], 0.25, delta=0.02)

    def test_eyes_that_disagree_are_reported_and_the_fit_stays_trusted(self):
        self.right_miss, self.left_miss = (120, 0), (-120, 0)
        run = self.finish(self.start_run())
        self.assertEqual(run.state, "done")
        self.assertTrue(run.would_doubt)
        self.assertEqual(self.scores(run)["gaze"]["missing"], 1)
        self.assertAlmostEqual(self.scores(run)["right"]["median"]["pixels"], 120, delta=0.1)
        self.assert_file_unchanged()
        self.assertIsNotNone(CalibrationStore(self.store.path.parent, wearer=self.store.wearer).load())

    def test_it_says_what_to_do_when_there_is_no_fit_to_test(self):
        with self.subTest("the sides are not confirmed"):
            self.assertEqual(self.finish(self.start_run(confirmed=False)).problem, accuracy_run.CONFIRM_FIRST)
        with self.subTest("another camera mode"):
            self.assertEqual(self.finish(self.start_run(eye_mode="fast")).problem, accuracy_run.OTHER_SETUP)
        with self.subTest("no eyes"):
            self.eyes_open = lambda run: False
            self.assertEqual(self.finish(self.start_run()).problem, accuracy_run.NO_EYES)
        with self.subTest("the fit is in doubt"):
            self.store.quarantine(json.loads(self.before)["fingerprint"]["eyes"])
            self.assertEqual(self.finish(self.start_run()).problem, accuracy_run.CHECK_FIRST)

    def test_a_camera_that_fails_ends_the_run(self):
        run = self.start_run()
        for _ in range(200):
            self.clock.ns += 16 * MS
            self.look(run)
            run.tick()
        self.assertEqual(run.state, "dots")
        with self.assertLogs("eyetrack_sdk", "ERROR"):
            self.live._fail(RuntimeError("The camera broke"))
        run.tick()
        self.assertEqual((run.state, run.problem), ("failed", "The camera broke"))


@needs_qt
class TwoScreensTests(KnownEyesTests):
    """The same with a fit that covers a second screen too. The dots stay on the main one."""
    SCREENS, SCOPE = (SCREEN, Display("second", 0, -200, 1600, 900)), "all"
    MAIN_IN_SURFACE = [0, 200, 1200, 700]


class SimulatedWearerTests(app_rig.SavedWearerTest):
    """The whole test in its window, on the simulated wearer."""

    def setUp(self):
        super().setUp()
        from accuracy import window
        timers = patch.object(window, "QTimer", Timers(self.clock))
        timers.start()
        self.addCleanup(timers.stop)
        self.results = self.data / "accuracy"
        self.window = window.AccuracyWindow(self.results, data=self.data, world=self.world)
        self.addCleanup(self.window.close)
        self.world.detection = {"left": 1., "right": 1.}

    def fill_in(self):
        self.window.distance.setText("62")
        self.window.width_cm.setText("59,0")
        self.window.height_cm.setText("59")
        self.window.kind.setCurrentIndex(1)

    def texts(self):
        from PySide6.QtWidgets import QLabel
        return "\n".join(label.text() for label in self.window.findChildren(QLabel))

    def test_from_the_form_to_the_result(self):
        before = self.wearer.store.path.read_bytes()
        self.fill_in()
        self.window.start.click()
        self.wait_for(lambda: self.window.stage.active, 10)
        self.wait_for(lambda: self.window.run is None, 90, lambda: f"still at dot {self.window.run.dots.index}")
        self.assertFalse(self.window.stage.active)
        self.assertEqual(self.window.message.text(), "")
        run, = load_runs(self.results, simulated=True)
        self.assertEqual((run["label"], run["distance_mm"], run["screen_mm"], run["screen_size_from"]),
                         ("after_a_while", 620, [590, 590], "typed"))
        self.assertLess(run["scores"]["gaze"]["median"]["pixels"], 15)
        self.assertIn("SIMULATED, not a real result: usually off by", self.texts())
        self.assertIn("SIMULATED", self.window.windowTitle())
        self.assertEqual(self.wearer.store.path.read_bytes(), before)
        self.assertNotIn("Priya", next(self.results.iterdir()).read_text())
        assert_replays(self, run, None)

    def test_the_start_page_says_what_is_saved_and_how_to_delete_it(self):
        self.assertIn("as numbers only: the place and size of your pupils in every picture", self.texts())
        self.assertIn(f"To delete them, delete the folder {self.results}", self.texts())

    def test_escape_stops_it_and_saves_nothing(self):
        self.fill_in()
        self.window.start.click()
        self.wait_for(lambda: self.window.stage.active, 10)
        self.wait(5)
        self.window.stage.cancelled()
        self.assertIsNone(self.window.run)
        self.assertFalse(self.results.exists())
        self.assertIn("Nothing was saved", self.window.message.text())
        self.assertTrue(self.window.start.isEnabled())

    def change_screens(self, *, size=None, **changes):
        """From now on Windows reports another main screen, and its monitor this size."""
        from accuracy import window
        for name, value in (("connected_displays", (replace(self.window.main, **changes),)), ("monitor_size", size)):
            change = patch.object(window, name, return_value=value)
            change.start()
            self.addCleanup(change.stop)

    def test_screens_that_changed_before_the_start_are_read_again(self):
        for case, change, size in (("another resolution", {"width": 1024}, ("", "")),
                                   ("another monitor", {"size": (531, 298)}, ("53.1", "29.8"))):
            with self.subTest(case):
                self.fill_in()
                self.change_screens(**change)
                self.window.start.click()
                self.assertIsNone(self.window.run)
                self.assertIn("The screens changed", self.window.message.text())
                self.assertEqual((self.window.width_cm.text(), self.window.height_cm.text()), size)
        self.window.start.click()
        self.assertIsNotNone(self.window.run, "the second time nothing has changed")
        self.assertEqual(self.window.run.main, self.window.main)

    def test_screens_that_change_during_the_dots_end_the_run_and_save_nothing(self):
        self.fill_in()
        self.window.start.click()
        self.wait_for(lambda: self.window.stage.active, 10)
        self.wait(5)
        self.assertIsNotNone(self.window.run)
        self.change_screens(width=1024)
        self.wait(1.1)
        self.assertIsNone(self.window.run)
        self.assertFalse(self.window.stage.active)
        self.assertIn("Nothing was saved", self.window.message.text())
        self.assertFalse(self.results.exists())

    def test_screens_that_change_in_the_last_moment_save_nothing(self):
        self.fill_in()
        self.window.start.click()
        self.wait_for(lambda: self.window.stage.active, 10)
        self.change_screens(width=1024)
        self.window.run.state = "done"
        self.wait(.02)
        self.assertIsNone(self.window.run)
        self.assertFalse(self.results.exists())

    def test_nothing_starts_before_every_question_is_answered(self):
        for text in "", "abc", "6200", "nan":
            self.fill_in()
            self.window.distance.setText(text)
            self.window.start.click()
            self.assertIsNone(self.window.run)
            self.assertIn("Fill in the distance", self.window.message.text())
        self.fill_in()
        self.window.kind.setCurrentIndex(-1)
        self.window.start.click()
        self.assertIsNone(self.window.run)

    def test_it_asks_for_setup_first_and_never_starts_beside_the_app(self):
        with tempfile.TemporaryDirectory() as empty, self.assertRaises(NotReady) as stopped:
            read_setup(Path(empty), self.world)
        self.assertEqual(str(stopped.exception), accuracy_run.SETUP_FIRST)
        from PySide6.QtCore import QSharedMemory

        from accuracy import window
        name = f"EyeTrack-test-{id(self)}"
        app = QSharedMemory(name)
        self.assertTrue(app.create(1))
        self.fill_in()
        self.window.world = None  # As for a real wearer. No camera is reached.
        with (patch.object(window, "instance_name", return_value=name),
              patch.object(window, "read_setup", side_effect=AssertionError("went on"))):
            self.window.start.click()
        self.assertEqual(self.window.message.text(), window.RUNNING)


if __name__ == "__main__":
    unittest.main()
