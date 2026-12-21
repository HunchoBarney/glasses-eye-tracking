import math
import random
import unittest

from eyetrack_sdk.dot_presenter import DotPresenter


MS = 1_000_000


class DotMotionTests(unittest.TestCase):
    def setUp(self):
        self.dot = DotPresenter()

    def observe(self, ns, x, y=0, *, late=0, eye=None, bias=0):
        eyes = {i: ((.5 + (x + sign*bias) / 2560, .5 + y / 1440), .9, ns)
                for i, sign in enumerate((1, -1)) if eye is None or eye == i}
        self.dot.update(ns + late, eyes)
        view = self.dot.render(ns + late)
        return (view.point[0] - .5) * 2560, (view.point[1] - .5) * 1440

    def test_small_reading_steps_settle_without_overshoot_on_either_axis(self):
        for hz in (30, 60, 120):
            with self.subTest(hz=hz):
                self.dot.reset()
                for frame in range(hz):
                    self.observe(round(frame * 1e9 / hz), 0)
                start = (0, 0)
                for target in ((8, 0), (20, 0), (20, 10), (-16, 10)):
                    for i in range(hz // 3):
                        frame += 1
                        point = self.observe(round(frame * 1e9 / hz), *target)
                        for a, b, p in zip(start, target, point):
                            self.assertTrue(min(a, b) - 1 <= p <= max(a, b) + 1)
                        if i / hz >= .12:
                            self.assertLess(math.dist(point, target), 2)
                    start = target

    def test_fixation_centers_despite_a_bad_first_sample_then_follows_a_slow_drift(self):
        self.observe(0, -12)
        for i in range(1, 31):
            settled = self.observe(i * 33 * MS, 0)
        self.assertLess(math.hypot(*settled), 2)
        for i in range(1, 31):
            x, y = self.observe((30 + i) * 33 * MS, i*3)
            self.assertTrue(i*3 - 9 < x <= i*3 + .01)
            self.assertAlmostEqual(y, 0)

    def test_noisy_pursuit_keeps_up_at_uneven_intervals(self):
        rng = random.Random(37)
        ns = 0
        errors, steps = [], []
        previous = None
        for _ in range(240):
            ns += rng.randrange(15, 52) * MS
            t = ns / 1e9
            x, y = 200 * math.sin(4*t), 160 * math.sin(2*t)
            a, b = self.observe(ns, x + rng.gauss(0, 8), y + rng.gauss(0, 8))
            error = a - x, b - y
            errors.append(math.hypot(*error))
            if previous is not None:
                steps.append(math.dist(previous, error))
            previous = error
        self.assertLess(math.sqrt(sum(e*e for e in errors) / len(errors)), 17)
        self.assertLess(math.sqrt(sum(e*e for e in steps) / len(steps)), 17)
        self.assertLess(sum(e > 48 for e in errors), 5)

    def test_opposite_outliers_do_not_confirm_each_other_or_authorize_pointing(self):
        self.observe(0, 0)
        self.assertEqual(self.observe(33 * MS, 500), (0, 0))
        self.assertTrue(self.dot.confirming_move)
        self.assertEqual(self.observe(66 * MS, -500), (0, 0))
        self.assertTrue(self.dot.confirming_move)
        self.assertEqual(self.observe(99 * MS, -500), (-500, 0))
        self.assertFalse(self.dot.confirming_move)

    def test_motion_does_not_override_pointer_or_timestamp_guards(self):
        for i in range(12):
            self.observe(i * 33 * MS, 30*i)
        x, _ = self.observe(396 * MS, 390)
        self.assertTrue(330 < x < 390)
        self.assertTrue(self.dot.confirming_move)
        for ns in (396, 390, 299):
            self.assertEqual(self.observe(ns * MS, 900, late=(415-ns)*MS), (x, 0))
            self.assertTrue(self.dot.confirming_move)
        self.assertEqual(self.dot.render(796 * MS).state, "lost")

    def test_early_one_eye_transition_keeps_center_and_tracks_the_next_word(self):
        for i in range(20):
            self.observe(i * 33 * MS, 0, bias=50)
        for i in range(20, 50):
            target = 0 if i < 35 else 12
            x, _ = self.observe(i * 33 * MS, target, eye=i // 10 % 2, bias=50)
            if not 35 <= i <= 38:
                self.assertLess(abs(target - x), 3)
        self.assertEqual(self.dot.render(49 * 33 * MS).state, "one_eye")

    def test_nearby_blink_recovery_eases_then_settles_without_a_long_tail(self):
        self.observe(0, 0)
        self.assertEqual(self.dot.render(180 * MS).state, "blink")
        self.assertEqual(self.observe(200 * MS, 30), (0, 0))
        for ms in (233, 266, 299, 332):
            x, _ = self.observe(ms * MS, 30)
            self.assertTrue(0 < x <= 30)
        self.assertAlmostEqual(x, 30)
