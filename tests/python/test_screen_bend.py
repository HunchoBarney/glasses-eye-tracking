"""The bend that a five-dot fit adds to its straight maps, on simulated wearers that its table never saw."""
import statistics
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import tools_path
from controller_rig import ControllerTest
from fake_cameras import PROFILE
from session_rig import SessionTest

from eyetrack_sdk import Orientation
from eyetrack_sdk.live_gaze import EyeObservation
from eyetrack_sdk.samples import SourceKind
from eyetrack_sdk.screen_bend import BentMap, eye_facts
from eyetrack_sdk.screen_map import AffineMap, fit_eye_maps
from eyetrack_sdk.tracking import (
    BENT_MODEL_ID,
    QUICK_MODEL_ID,
    QUICK_VALIDATION_TARGETS,
    TRAIN_TARGETS,
    CalibrationSession,
)
from simulated_wearers import DOTS, PICTURE, draw_wearer, gazes, pupils, setup_pupils, training_rows

PICTURES = PICTURE, PICTURE
DESK, LAPTOP, PHONE = (600, 337.5, 680), (310, 174, 550), (90, 45, 600)  # Width, height and distance, in mm.
LOOKED_AT = np.array([(x, y) for x in (0.05, 0.35, 0.65, 0.95) for y in (0.05, 0.35, 0.65, 0.95)])


def a_wearer(number, screen=DESK):
    """A wearer, and the pupils on the dots of their setup."""
    rng = np.random.default_rng([77, number])
    wearer = draw_wearer(rng, screen=screen)
    return wearer, setup_pupils(wearer, rng)


def straight_and_bent(seen):
    rows = training_rows(seen)
    return fit_eye_maps(None, "quick", rows), fit_eye_maps(None, "quick", rows, PICTURES)


def error(wearer, maps, eyes=(0, 1)):
    """How far off the gaze is over the whole screen, in degrees (root mean square)."""
    seen = pupils(wearer, LOOKED_AT)
    gaze = np.mean([gazes(maps[eye], seen[:, eye]) for eye in eyes], 0)
    return float(np.sqrt(np.mean(wearer.screen.degrees(LOOKED_AT, gaze) ** 2)))


class BentMapTests(SessionTest):
    def test_the_gaze_is_much_closer_and_never_further_off(self):
        for screen, most in ((DESK, 0.4), (LAPTOP, 0.75)):
            for eyes in ((0, 1), (0,), (1,)):
                with self.subTest(screen=screen, eyes=eyes):
                    shares = []
                    for number in range(25):
                        wearer, seen = a_wearer(number, screen)
                        straight, bent = (error(wearer, maps, eyes) for maps in straight_and_bent(seen))
                        self.assertLessEqual(bent, straight)
                        shares.append(bent / straight)
                    self.assertLess(statistics.median(shares), most)

    def test_turning_or_mirroring_the_pictures_changes_nothing(self):
        wearer, seen = a_wearer(1)
        looked_at = pupils(wearer, LOOKED_AT)
        expected = [gazes(eye_map, looked_at[:, eye]) for eye, eye_map in enumerate(straight_and_bent(seen)[1])]
        width, height = (size - 1 for size in PICTURE)
        for name, turn, size in (("half a turn", lambda x, y: (width - x, height - y), PICTURE),
                                 ("a mirror", lambda x, y: (width - x, y), PICTURE),
                                 ("a quarter turn", lambda x, y: (y, width - x), PICTURE[::-1])):
            with self.subTest(name):
                span = [each - 1 for each in size]
                rows = [((*(np.stack(turn(*eyes.T), -1) / span).ravel().tolist(),), tuple(dot))
                        for eyes, dot in zip(seen, DOTS.tolist())]
                maps = fit_eye_maps(None, "quick", rows, (size, size))
                for eye in (0, 1):
                    points = np.stack(turn(*looked_at[:, eye].T), -1) / span
                    np.testing.assert_allclose([maps[eye].predict(*point) for point in points.tolist()],
                                               expected[eye], atol=1e-9)

    def test_the_smaller_picture_of_fast_mode_gives_the_same_bend(self):
        wearer, seen = a_wearer(2)
        corner = [160, 120]  # Fast mode shows the middle of the picture, each pixel as large as before.
        rows = [((*((eyes - corner) / [319, 239]).ravel().tolist(),), tuple(dot))
                for eyes, dot in zip(seen, DOTS.tolist())]
        self.assertTrue(all(0 <= value <= 1 for eyes, _ in rows for value in eyes))
        fast = fit_eye_maps(None, "quick", rows, ((320, 240), (320, 240)))
        point = pupils(wearer, np.array([(0.8, 0.3)]))[0, 0]
        for a, b in zip(fast[0].predict(*((point - corner) / [319, 239]).tolist()),
                        gazes(straight_and_bent(seen)[1][0], point[None])[0]):
            self.assertAlmostEqual(a, b, places=9)

    def test_both_eyes_have_the_nose_on_the_same_side(self):
        right, left = [], []
        for number in range(40):
            _, seen = a_wearer(number)
            rows = training_rows(seen)
            right.append(eye_facts([(eyes[:2], dot) for eyes, dot in rows], 1, PICTURE))
            left.append(eye_facts([(eyes[2:], dot) for eyes, dot in rows], -1, PICTURE))
        for a, b in zip(np.mean(right, 0), np.mean(left, 0)):
            self.assertAlmostEqual(a, b, delta=0.06)

    def test_a_screen_that_looks_tiny_keeps_straight_maps(self):
        for number in range(5):
            _, seen = a_wearer(number, PHONE)
            self.assertIsInstance(straight_and_bent(seen)[1][0], AffineMap)

    def test_one_strange_eye_leaves_both_maps_straight(self):
        for eye in (0, 1):
            _, seen = a_wearer(3)
            seen[1, eye] += 25
            for eye_map in straight_and_bent(seen)[1]:
                self.assertIsInstance(eye_map, AffineMap)

    def test_pupils_on_one_line_are_refused_like_any_that_support_no_map(self):
        rows = [((0.3 + 0.1 * x, 0.3 + 0.1 * x + (0.05 if x == 0.5 else 0), 0.3 + 0.1 * x, 0.3 + 0.1 * y), (x, y))
                for x, y in DOTS.tolist()]
        with self.assertRaises(ValueError):
            fit_eye_maps(None, "quick", rows, PICTURES)

    def test_a_bent_map_answers_for_the_same_pupils_as_a_straight_one(self):
        _, seen = a_wearer(4)
        straight, bent = straight_and_bent(seen)
        self.assertIsInstance(bent[0], BentMap)
        answers = {eye_map.predict(x / 20, y / 20) is None for x in range(21) for y in range(21) for eye_map in bent}
        self.assertEqual(answers, {True, False})
        for x in range(21):
            for y in range(21):
                for a, b in zip(straight, bent):
                    self.assertEqual(a.predict(x / 20, y / 20) is None, b.predict(x / 20, y / 20) is None)

    def test_dots_in_other_places_keep_straight_maps(self):
        wearer, _ = a_wearer(5)
        dots = np.array(TRAIN_TARGETS[:6])
        rows = [(eyes, tuple(dot)) for (eyes, _), dot in zip(training_rows(pupils(wearer, dots)), dots.tolist())]
        self.assertIsInstance(fit_eye_maps(None, "quick", rows, PICTURES)[0], AffineMap)


class BentFitTests(SessionTest):
    """The same through a whole setup, to the file and back."""

    def setUp(self):
        super().setUp()
        self.session = self.new_session()
        self.wearer, _ = a_wearer(6)

    def new_session(self, pictures=PICTURES):
        return CalibrationSession(None, source_kind=SourceKind.SIMULATED, pictures=pictures)

    def pair(self, ns, target=(0.5, 0.5)):
        self.sequence += 1
        return tuple(EyeObservation(self.sequence, self.clock.at(ns), SourceKind.SIMULATED,
                                    tuple((pupil / [size - 1 for size in PICTURE]).tolist()), 0.8)
                     for pupil in pupils(self.wearer, np.array([target]))[0])

    def gaze(self, session, target=(0.7, 0.2)):
        sample = session.estimate(self.pair(self.clock.ns, target), self.clock.now())
        self.assertTrue(sample.valid)
        return sample

    def test_a_setup_makes_a_bent_fit_and_a_restart_brings_the_same_one_back(self):
        self.live_session()
        self.assertEqual(self.session.dots, None)
        saved = self.session.export()
        self.assertEqual(saved["pictures"], [[640, 480], [640, 480]])
        first = self.gaze(self.session)
        self.assertEqual(first.model_id, BENT_MODEL_ID)
        self.assertLess(self.wearer.screen.degrees(np.array([0.7, 0.2]), np.array([first.x, first.y])), 0.3)
        restarted = self.new_session()
        restarted.use(restarted.read(saved))
        again = self.gaze(restarted)
        self.assertEqual((again.x, again.y, again.model_id), (first.x, first.y, first.model_id))
        self.assertEqual(restarted.export(), saved)

    def test_a_fit_of_an_older_version_keeps_the_maps_it_was_checked_with(self):
        old = self.new_session(pictures=None)
        self.session, new = old, self.session
        self.live_session()
        saved = old.export()
        self.assertNotIn("pictures", saved)
        new.use(new.read(saved))
        before, after = self.gaze(old), self.gaze(new)
        self.assertEqual((before.x, before.y), (after.x, after.y))
        self.assertEqual(after.model_id, QUICK_MODEL_ID)
        self.assertEqual(new.export(), saved)

    def test_a_short_check_never_changes_the_kind_of_maps(self):
        for pictures in (None, PICTURES):
            with self.subTest(pictures=pictures):
                self.wearer, _ = a_wearer(12, (230, 130, 600))  # Straight maps pass a short check only here.
                self.session = self.new_session(pictures)
                self.live_session()
                saved = self.session.export()
                self.session = self.new_session()
                self.session.start(1200, 700, mode="quick")
                self.assertTrue(self.session.compare_previous(saved, (0, 0), recheck=True, check_only=True))
                while self.session.dots:
                    self.collect_target()
                self.assertEqual(self.session.stage, "live", self.session.message)
                self.assertEqual("pictures" in self.session.export(), pictures is not None)

    def test_the_check_dots_do_not_change_the_maps(self):
        self.session.start(1200, 700, mode="quick")
        for _ in self.session.dots.train:
            self.collect_target()
        self.assertEqual(self.session.stage, "validate")
        maps = self.session.phase.fit.maps
        with patch("eyetrack_sdk.tracking.fit_eye_maps") as fit:
            for _ in QUICK_VALIDATION_TARGETS:
                self.collect_target()
        fit.assert_not_called()
        self.assertEqual(self.session.stage, "live")
        self.assertIs(self.session.phase.fit.maps, maps)

    def test_damaged_picture_sizes_are_refused(self):
        self.live_session()
        saved = self.session.export()
        for damaged in (None, [], [[640, 480]], [[640, 480], [640]], [[640, 480], [640, 1]], [[640, 480], [640, "480"]],
                        [[640, 480], [640, 480.5]], [[640, 480], [640, True]], [[640, 480], [640, 1 << 40]], 640):
            with self.subTest(damaged):
                self.assertIsNone(self.session.read({**saved, "pictures": damaged}))


class PictureSizeTests(ControllerTest):
    def test_real_glasses_tell_a_fit_how_large_their_upright_pictures_are(self):
        for eye_mode, size in (("detail", (640, 480)), ("fast", (320, 240))):
            self.assertEqual(self.new_runtime(eye_mode=eye_mode).session.pictures, (size, size))
        right, left = PROFILE
        turned = self.new_runtime(profile=(replace(right, orientation=Orientation.ROTATE_90_CW), left))
        self.assertEqual(turned.session.pictures, ((480, 640), (640, 480)))
