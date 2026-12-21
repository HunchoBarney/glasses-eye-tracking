import math
import unittest

from eyetrack_sdk import PixelFormat
from eyetrack_sdk import dot_style
from eyetrack_sdk.desktop import Display, clamp_to_displays, display_pixel, virtual_pixel
from eyetrack_sdk.dot_presenter import DotPresenter, EyePresence, correlation, thumbnail
from eyetrack_sdk.samples import ClockDomain, InvalidReason, SourceKind, Timestamp
from eyetrack_sdk.tracking import CalibrationSession, EyeObservation

MS = 1_000_000


def eyes(point, *, left=None, quality=(0.8, 0.8), time_ns=0, right=True):
    estimates = {}
    if right:
        estimates[0] = (point, quality[0], time_ns)
    if left is not False:
        estimates[1] = (left or point, quality[1], time_ns)
    return estimates


class PresenterStateTests(unittest.TestCase):
    def setUp(self):
        self.presenter = DotPresenter(surface_px=(2560, 1440))
        self.presenter.base_error_px = 30.0

    def feed(self, start_ns, end_ns, point, step_ns=33 * MS, **options):
        last = start_ns
        for now in range(start_ns, end_ns, step_ns):
            self.presenter.update(now, eyes(point(now) if callable(point) else point, time_ns=now, **options))
            last = now
        self.last = last
        return self.presenter.render(last, )

    def test_nothing_to_show_before_the_first_estimate(self):
        view = self.presenter.render(0)
        self.assertEqual(view.state, "waiting")
        self.assertIsNone(view.point)

    def test_both_eyes_give_a_ring_with_the_error_as_halo(self):
        view = self.feed(0, 1000 * MS, (0.5, 0.5))
        self.assertEqual(view.state, "tracking")
        self.assertEqual(view.opacity, 1.0)
        self.assertAlmostEqual(view.halo_px, 30.0, delta=0.5)
        self.assertAlmostEqual(view.point[0], 0.5, places=6)
        self.presenter.base_error_px = 2.0
        self.assertEqual(self.feed(1000 * MS, 2000 * MS, (0.5, 0.5)).halo_px, DotPresenter.MIN_HALO_PX)

    def test_fixation_noise_inside_the_dead_zone_holds_the_ring_still(self):
        # +-0.002 x 2560 = +-5 px of jitter, inside the 0.3 degree (14 px) dead zone.
        wobble = lambda now: (0.5 + (0.002 if (now // (33 * MS)) % 2 else -0.002), 0.5)
        self.feed(0, 1000 * MS, wobble)
        first = self.presenter.render(self.last).point
        for now in range(1000 * MS, 2000 * MS, 33 * MS):
            self.presenter.update(now, eyes(wobble(now), time_ns=now))
            self.assertEqual(self.presenter.render(now).point, first)

    def test_slow_pursuit_follows_closely(self):
        moving = lambda now: (0.3 + 0.1 * now / 1e9, 0.5)
        view = self.feed(0, 2000 * MS, moving)
        behind_px = (moving(self.last)[0] - view.point[0]) * 2560
        self.assertGreater(view.point[0], 0.45)
        self.assertLess(behind_px, 0.3 * 48 + 12)

    def test_continuous_pursuit_tracks_direction_changes_without_extrapolation(self):
        errors = []
        for n in range(121):
            now = n * 33_333_333
            target = (0.5 + 0.14 * math.sin(3 * n / 30), 0.5 + 0.125 * math.sin(2 * n / 30))
            self.presenter.update(now, eyes(target, time_ns=now))
            x, y = self.presenter.render(now).point
            self.assertTrue(0.36 <= x <= 0.64 and 0.375 <= y <= 0.625)
            errors.append(math.hypot((x - target[0]) * 2560, (y - target[1]) * 1440))
        self.assertLess(math.sqrt(sum(e * e for e in errors) / len(errors)), 18)

    def test_saccade_snaps_within_two_frames(self):
        self.feed(0, 1000 * MS, (0.2, 0.5))
        frames = []
        for number, now in enumerate(range(1000 * MS, 1200 * MS, 33 * MS)):
            self.presenter.update(now, eyes((0.7, 0.5), time_ns=now))
            frames.append(self.presenter.render(now).point[0])
        self.assertAlmostEqual(frames[1], 0.7, places=6)

    def test_saccade_during_a_blink_snaps_on_the_first_frame_back(self):
        self.feed(0, 1000 * MS, (0.2, 0.5))
        self.presenter.render(1100 * MS)
        self.presenter.update(1200 * MS, eyes((0.7, 0.5), time_ns=1200 * MS))
        self.assertAlmostEqual(self.presenter.render(1200 * MS).point[0], 0.7, places=6)

    def test_noisy_fixation_does_not_read_as_saccades(self):
        import random
        rng = random.Random(3)
        noisy = lambda now: (0.5 + rng.gauss(0, 0.012), 0.5 + rng.gauss(0, 0.012))
        self.feed(0, 1000 * MS, noisy)
        points = []
        for now in range(1000 * MS, 4000 * MS, 33 * MS):
            self.presenter.update(now, eyes(noisy(now), time_ns=now))
            points.append(self.presenter.render(now).point)
        steps = [math.hypot((a[0] - b[0]) * 2560, (a[1] - b[1]) * 1440) for a, b in zip(points, points[1:])]
        self.assertLess(max(steps), DotPresenter.SACCADE_CONFIRM_DEG * DotPresenter.PIXELS_PER_DEGREE)

    def test_a_one_frame_outlier_does_not_move_the_ring(self):
        self.feed(0, 1000 * MS, (0.2, 0.5))
        before = self.presenter.render(self.last).point
        self.presenter.update(1000 * MS, eyes((0.8, 0.5), time_ns=1000 * MS))
        self.presenter.update(1033 * MS, eyes((0.2, 0.5), time_ns=1033 * MS))
        self.assertEqual(self.presenter.render(1033 * MS).point, before)

    def test_one_eye_keeps_the_binocular_position_and_widens_the_halo(self):
        # The maps disagree by a steady 0.04: dropping to the right eye alone
        # must not jump by 0.02 (51 px).
        self.feed(0, 3000 * MS, (0.52, 0.5), left=(0.48, 0.5))
        self.presenter.update(3000 * MS, eyes((0.52, 0.5), left=False, time_ns=3000 * MS))
        early = self.presenter.render(3050 * MS)
        view = self.feed(3033 * MS, 4000 * MS, (0.52, 0.5), left=False)
        self.assertEqual(view.state, "one_eye")
        self.assertAlmostEqual(view.point[0], 0.5, delta=0.002)
        self.assertTrue(30.0 < early.halo_px < 39.0)
        self.assertAlmostEqual(view.halo_px, 39.0, delta=0.5)

    def test_disagreeing_eyes_fuse_by_quality_and_widen_the_halo(self):
        view = self.feed(0, 1000 * MS, (0.6, 0.5), left=(0.45, 0.5), quality=(0.9, 0.3))
        self.assertEqual(view.state, "uncertain")
        self.assertAlmostEqual(view.point[0], (0.9 * 0.6 + 0.3 * 0.45) / 1.2, delta=0.003)
        self.assertGreater(view.halo_px, 60)
        self.assertLessEqual(view.halo_px, DotPresenter.MAX_HALO_PX)

    def test_drift_cannot_teach_the_presenter_to_ignore_disagreement(self):
        for fps in (15, 30, 120):
            self.presenter.reset()
            for i in range(6 * fps):
                now = i * 1000 * MS // fps
                delta = i / (6 * fps) * 0.2
                self.presenter.update(now, eyes((0.5 + delta, 0.5), left=(0.5, 0.5), time_ns=now))
            self.assertEqual(self.presenter.render(now).state, "uncertain")

    def test_repeated_stale_or_future_estimates_do_not_refresh_a_frozen_point(self):
        self.presenter.update(65 * MS, eyes((0.5, 0.5), time_ns=0))
        for elapsed in range(80, 500, 20):
            self.presenter.update(elapsed * MS, eyes((0.8, 0.5), time_ns=0))
        self.presenter.update(500 * MS, eyes((0.8, 0.5), time_ns=501 * MS))
        view = self.presenter.render(500 * MS)
        self.assertEqual((view.state, view.point), ("lost", (0.5, 0.5)))

    def test_late_partner_can_signal_disagreement_without_refreshing_time(self):
        self.presenter.update(0, eyes((0.3, 0.5), left=False))
        self.presenter.update(20 * MS, eyes((0.3, 0.5), left=(0.7, 0.5)))
        self.assertEqual(self.presenter.render(20 * MS).state, "uncertain")
        self.assertEqual(self.presenter.render(400 * MS).state, "lost")

    def test_blink_changes_nothing(self):
        tracking = self.feed(0, 1000 * MS, (0.3, 0.6))
        for after_ms in (100, 250, 399):
            view = self.presenter.render(self.last + after_ms * MS)
            self.assertEqual(view.state, "blink")
            self.assertEqual((view.point, view.opacity), (tracking.point, 1.0))
            self.assertAlmostEqual(view.halo_px, tracking.halo_px, delta=0.5)

    def test_both_eyes_lost_freezes_dashes_and_grows_the_halo_never_hiding(self):
        tracking = self.feed(0, 1000 * MS, (0.3, 0.6))
        previous = 0.0
        for after_ms in (400, 900, 1400, 2400, 60_000):
            view = self.presenter.render(self.last + after_ms * MS)
            self.assertEqual(view.state, "lost")
            self.assertEqual((view.point, view.opacity), (tracking.point, 1.0))
            self.assertGreaterEqual(view.halo_px, previous)
            previous = view.halo_px
        self.assertEqual(view.halo_px, DotPresenter.MAX_HALO_PX)
        self.assertLess(self.presenter.render(self.last + 900 * MS).halo_px, DotPresenter.MAX_HALO_PX)

    def test_reacquire_eases_from_the_held_position(self):
        self.feed(0, 1000 * MS, (0.40, 0.5))
        resume = self.last + 600 * MS
        self.presenter.update(resume, eyes((0.41, 0.5), time_ns=resume))
        self.assertAlmostEqual(self.presenter.render(resume).point[0], 0.40, delta=0.001)
        middle = self.presenter.render(resume + 75 * MS).point[0]
        self.assertTrue(0.40 < middle < 0.41)
        self.presenter.update(resume + 33 * MS, eyes((0.41, 0.5), time_ns=resume + 33 * MS))
        self.assertAlmostEqual(self.presenter.render(resume + 66 * MS + DotPresenter.EASE_NS).point[0],
                               0.41, places=6)

    def test_reacquire_far_away_snaps(self):
        self.feed(0, 1000 * MS, (0.2, 0.5))
        resume = self.last + 600 * MS
        self.presenter.update(resume, eyes((0.8, 0.5), time_ns=resume))
        self.assertAlmostEqual(self.presenter.render(resume).point[0], 0.8, places=6)

    def test_glasses_off_fades_out_and_return_is_instant(self):
        tracking = self.feed(0, 1000 * MS, (0.2, 0.5))
        start = self.last + 2500 * MS
        self.presenter.render(start, glasses_off=True)
        fading = self.presenter.render(start + 200 * MS, glasses_off=True)
        self.assertEqual(fading.state, "parked")
        self.assertEqual(fading.point, tracking.point)
        self.assertAlmostEqual(self.presenter.render(start + 200 * MS, glasses_off=True).opacity, 0.5)
        gone = self.presenter.render(start + 400 * MS, glasses_off=True)
        self.assertIsNone(gone.point)
        # Evidence clears before the first pupil: still hidden, never a stale dot.
        self.assertIsNone(self.presenter.render(start + 500 * MS).point)
        back_ns = start + 600 * MS
        self.presenter.update(back_ns, eyes((0.6, 0.4), time_ns=back_ns))
        back = self.presenter.render(back_ns)
        self.assertEqual((back.state, back.opacity), ("tracking", 1.0))
        self.assertAlmostEqual(back.point[0], 0.6, places=6)

    def test_camera_fault_freezes_the_last_position_in_the_error_look(self):
        tracking = self.feed(0, 1000 * MS, (0.2, 0.5))
        view = self.presenter.render(None, fault="The eye cameras stopped.")
        self.assertEqual((view.state, view.point), ("error", tracking.point))
        self.assertIn("stopped", view.message)
        self.assertIsNone(DotPresenter().render(0, fault="x").point)

    def test_skewed_pair_uses_the_newer_eye_and_bad_estimates_are_ignored(self):
        self.presenter.update(0, {0: ((0.3, 0.3), 0.8, 0), 1: ((0.7, 0.7), 0.8, -60 * MS)})
        view = self.presenter.render(0)
        self.assertEqual(view.state, "one_eye")
        self.assertAlmostEqual(view.point[0], 0.3, places=6)
        self.presenter.update(33 * MS, {0: ((math.nan, 0.3), 0.8, 33 * MS), 1: ((0.4, 0.4), 0.0, 33 * MS)})
        self.assertEqual(self.presenter.render(200 * MS).state, "blink")

    def test_visible_for_all_worn_time_through_losses_and_blinks(self):
        # 95% / 90% per-eye detection plus 250 ms blinks every 3 s: the dot
        # never disappears once the first estimate arrived.
        import random
        rng = random.Random(4)
        for frame in range(30 * 20):
            now = frame * 33 * MS
            blink = (frame % 90) < 8
            estimates = {}
            if not blink and rng.random() < 0.95:
                estimates[0] = ((0.5, 0.5), 0.8, now)
            if not blink and rng.random() < 0.90:
                estimates[1] = ((0.5, 0.5), 0.8, now)
            self.presenter.update(now, estimates)
            for tick in (0, 16 * MS):
                view = self.presenter.render(now + tick)
                if frame > 10:
                    self.assertIsNotNone(view.point)
                    self.assertEqual(view.opacity, 1.0)


class SessionEstimateTests(unittest.TestCase):
    """The exported sample stays strict; the dot gets each eye's estimate."""

    def setUp(self):
        self.session = CalibrationSession(None, source_kind=SourceKind.SIMULATED)
        training = []
        for tx, ty in ((0.1, 0.1), (0.9, 0.1), (0.5, 0.5), (0.1, 0.9), (0.9, 0.9)):
            training.append([0.4 + 0.2 * tx, 0.4 + 0.2 * ty, 0.3 + 0.3 * tx, 0.3 + 0.3 * ty, tx, ty])
        mapping = {"mode": "quick", "feature_mode": "pupil_center", "world_mode": False,
                   "width": 1200, "height": 700, "calibration_id": 7, "training": training}
        self.assertTrue(self.session.restore(mapping))

    def pair(self, right_target, left_target, ns=1_000 * MS):
        stamp = Timestamp(ns, 3, ClockDomain.HOST_MONOTONIC, True)
        right = EyeObservation(1, stamp, SourceKind.SIMULATED,
                               (0.4 + 0.2 * right_target[0], 0.4 + 0.2 * right_target[1]), 0.9)
        left = EyeObservation(1, stamp, SourceKind.SIMULATED,
                              (0.3 + 0.3 * left_target[0], 0.3 + 0.3 * left_target[1]), 0.4)
        return (right, left), stamp

    def test_disagreement_stays_invalid_in_the_contract_but_reaches_the_dot(self):
        pair, now = self.pair((0.8, 0.5), (0.3, 0.5))
        sample = self.session.estimate(pair, now)
        self.assertFalse(sample.valid)
        self.assertEqual(sample.invalid_reason, InvalidReason.LOW_CONFIDENCE)
        self.assertEqual(set(self.session.eye_estimates), {0, 1})
        right, quality, time_ns = self.session.eye_estimates[0]
        self.assertAlmostEqual(right[0], 0.8, places=6)
        self.assertEqual((quality, time_ns), (0.9, now.value_ns))

    def test_no_eye_leaves_no_estimates(self):
        _, now = self.pair((0.5, 0.5), (0.5, 0.5))
        sample = self.session.estimate((None, None), now)
        self.assertFalse(sample.valid)
        self.assertEqual(self.session.eye_estimates, {})


def synthetic_frame(width=160, height=120, *, eye=(80, 60), closed=False, scene=None):
    """BGR24 bytes: a cheek/brow face view with an eye opening, or a scene."""
    rows = bytearray()
    for y in range(height):
        for x in range(width):
            if scene is not None:
                value = scene(x, y)
            else:
                value = 150 + (x * 30) // width - (y * 20) // height
                if 18 <= y <= 24 and 30 <= x <= 130:
                    value = 90  # brow
                if x < 18 or (y > 100 and x > 110):
                    value = 70  # rig arm and nose shadow
                opening = ((x - 80) / 46) ** 2 + ((y - 62) / 22) ** 2 <= 1
                if opening and not closed:
                    value = 210
                    if (x - eye[0]) ** 2 + (y - eye[1]) ** 2 <= 14 ** 2:
                        value = 100
                    if (x - eye[0]) ** 2 + (y - eye[1]) ** 2 <= 6 ** 2:
                        value = 25
                elif opening:
                    value = 140 if abs(y - 72 + ((x - 80) / 46) ** 2 * 8) > 1 else 50
            value += ((x * 7 + y * 13) % 5) - 2
            rows += bytes((value, value, value))
    return bytes(rows)


class PresenceTests(unittest.TestCase):
    def worn(self, presence, start_ns=0):
        for index in range(20):
            frame = synthetic_frame(eye=(64 + 2 * index, 56 + index % 4 * 3))
            presence.observe(frame, 160, 120, 480, PixelFormat.BGR24, True, start_ns + index * 100 * MS)
        return start_ns + 20 * 100 * MS

    def test_thumbnail_needs_a_supported_frame(self):
        frame = synthetic_frame()
        self.assertEqual(len(thumbnail(frame, 160, 120, 480, PixelFormat.BGR24)), 16 * 12)
        self.assertIsNone(thumbnail(frame, 160, 120, 480, PixelFormat.MJPEG))
        self.assertIsNone(thumbnail(frame[:1000], 160, 120, 480, PixelFormat.BGR24))
        flat = bytes([120]) * (160 * 120 * 3)
        cells = thumbnail(flat, 160, 120, 480, PixelFormat.BGR24)
        self.assertIsNone(correlation(cells, cells))

    def test_closed_eye_on_the_face_still_counts_as_worn(self):
        presence = EyePresence()
        now = self.worn(presence)
        for index in range(30):
            now += 100 * MS
            presence.observe(synthetic_frame(closed=True), 160, 120, 480, PixelFormat.BGR24, False, now)
            self.assertGreaterEqual(presence.match, EyePresence.MATCH)
        self.assertEqual(presence.last_eye_like_ns, now)

    def test_a_view_off_the_face_is_not_an_eye(self):
        scenes = (lambda x, y: 60 + (x // 20) * 15 % 180 + (y // 30) * 20,
                  lambda x, y: 230 if 40 < x < 120 and y < 50 else 40 + y,
                  lambda x, y: 128 + ((x * 3 + y * 5) % 7))
        for number, scene in enumerate(scenes):
            with self.subTest(scene=number):
                presence = EyePresence()
                now = self.worn(presence)
                worn_until = presence.last_eye_like_ns
                for _ in range(25):
                    now += 100 * MS
                    presence.observe(synthetic_frame(scene=scene), 160, 120, 480,
                                     PixelFormat.BGR24, False, now)
                self.assertEqual(presence.last_eye_like_ns, worn_until)

    def test_a_tracked_pupil_counts_at_once(self):
        presence = EyePresence()
        presence.observe(b"", 0, 0, 0, PixelFormat.BGR24, True, 5)
        self.assertEqual(presence.last_eye_like_ns, 5)


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.displays = (Display("main", 0, 0, 1920, 1080, True), Display("side", 1920, 200, 1280, 720))

    def test_on_screen_points_are_unchanged(self):
        self.assertEqual(clamp_to_displays(self.displays, (800, 500), inset=16), ((800, 500), None, 0.0))

    def test_off_screen_points_clamp_with_an_outward_pointer(self):
        point, edge, distance = clamp_to_displays(self.displays, (-300, 500), inset=16)
        self.assertEqual((point, distance), ((16, 500), 300))
        self.assertAlmostEqual(edge, math.pi)
        point, edge, _ = clamp_to_displays(self.displays, (800, 1400), inset=16)
        self.assertEqual(point, (800, 1063))
        self.assertAlmostEqual(edge, math.pi / 2)

    def test_edge_inset_does_not_move_a_corner_point_to_the_other_display(self):
        for x in (1920, 1920.1):
            point, edge, distance = clamp_to_displays(self.displays, (x, 200), inset=16)
            self.assertEqual((point, edge, distance), ((1936, 216), None, 0.0))

    def test_monitor_gap_clamps_to_the_nearest_display(self):
        point, edge, distance = clamp_to_displays(self.displays, (2500, 60), inset=16)
        self.assertEqual((point, distance), ((2500, 216), 140))
        self.assertIsNotNone(edge)

    def test_normalized_points_map_without_clamping(self):
        self.assertEqual(virtual_pixel(self.displays, (1.1, 0.5))[0], 3199 * 1.1)
        self.assertEqual(display_pixel(self.displays[1], (-0.5, 0.0)), (1920 - 0.5 * 1279, 200))
        self.assertIsNone(virtual_pixel(self.displays, (math.nan, 0.5)))


class StyleTests(unittest.TestCase):
    def pixel(self, size, data, x, y):
        index = (y * size + x) * 4
        return tuple(data[index:index + 4])

    def test_bitmaps_are_premultiplied_and_transparent_outside_the_dot(self):
        for kind in ("tracking", "one_eye", "uncertain", "blink", "lost", "error", "motion"):
            with self.subTest(kind=kind):
                size, data = dot_style.bitmap(kind, 40, edge=0.5, test=True)
                self.assertEqual(len(data), size * size * 4)
                self.assertEqual(self.pixel(size, data, 0, 0), (0, 0, 0, 0))
                for index in range(0, len(data), 4):
                    self.assertTrue(max(data[index:index + 3]) <= data[index + 3])

    def test_ring_is_sixteen_pixels_with_a_white_over_black_stroke(self):
        size, data = dot_style.bitmap("tracking", 16)
        center = size // 2
        ring = [self.pixel(size, data, center + offset, center) for offset in range(0, 10)]
        self.assertGreater(ring[5][3], 200)
        self.assertGreater(min(ring[5][:3]), 200)
        self.assertLess(ring[8][3], 120)
        self.assertLess(ring[0][3], 80)

    def test_halo_radius_is_the_error_estimate(self):
        small, large = dot_style.bitmap("tracking", 20), dot_style.bitmap("lost", 160)
        self.assertGreater(large[0], small[0])
        size, data = large
        center = size // 2
        self.assertGreater(self.pixel(size, data, center + 150, center)[3], 10)
        size, data = small
        self.assertEqual(self.pixel(size, data, center if center < size else 0, 0)[3], 0)

    def test_state_looks_differ(self):
        solid = dot_style.bitmap("tracking", 16)
        self.assertNotEqual(dot_style.bitmap("lost", 16), solid)
        self.assertNotEqual(dot_style.bitmap("error", 16), solid)
        self.assertNotEqual(dot_style.bitmap("tracking", 16, edge=0.0), solid)
        self.assertEqual(dot_style.bitmap("blink", 16), solid)


if __name__ == "__main__":
    unittest.main()
