import os
import unittest

from eyetrack_sdk import Orientation, PixelFormat, Sdk
from eyetrack_sdk.desktop import Display, display_to_desktop
from eyetrack_sdk.experimental import ExperimentalApi
from eyetrack_sdk.samples import ClockDomain, InvalidReason, SourceKind, Timestamp
from eyetrack_sdk.tracking import CalibrationSession, EyeObservation, TRAIN_TARGETS, VALIDATION_TARGETS
from eyetrack_sdk.world_gaze import (
    Homography, denormalize_in_bbox, detect_fiducials, display_world_bbox,
    fiducial_anchors, normalize_in_bbox, order_quad, oriented_point,
    screen_homography, solve_homography,
)


def stamp(ns):
    return Timestamp(ns, 5, ClockDomain.REPLAY, True)


def gray_frame(width, height, spots, *, background=210):
    """GRAY8 frame with bright rings holding dark cores at normalized spots."""
    data = bytearray([background] * width * height)
    for nx, ny in spots:
        cx, cy = round(nx * (width - 1)), round(ny * (height - 1))
        for dy in range(-10, 11):
            for dx in range(-10, 11):
                distance2 = dx * dx + dy * dy
                x, y = cx + dx, cy + dy
                if 0 <= x < width and 0 <= y < height:
                    data[y * width + x] = 20 if distance2 <= 16 else background
    return bytes(data), width


class WorldGazeUnitTests(unittest.TestCase):
    def test_detect_fiducials_finds_bullseye_centers(self):
        spots = ((0.2, 0.25), (0.8, 0.22), (0.82, 0.75), (0.18, 0.78))
        data, stride = gray_frame(320, 240, spots)
        centers = detect_fiducials(data, 320, 240, stride, PixelFormat.GRAY8, step=2)
        self.assertEqual(len(centers), 4)
        for spot in spots:
            self.assertTrue(any(abs(c[0] - spot[0]) < 0.03 and abs(c[1] - spot[1]) < 0.03
                                for c in centers), spot)

    def test_downsampled_centroid_uses_pixel_centers_and_checks_color_stride(self):
        data, stride = gray_frame(321, 241, [(0.5, 0.5)])
        self.assertEqual(detect_fiducials(data, 321, 241, stride, PixelFormat.GRAY8, step=2),
                         [(0.5, 0.5)])
        with self.assertRaises(ValueError):
            detect_fiducials(data, 321, 241, stride, PixelFormat.BGR24)

    def test_detect_fiducials_rejects_empty_or_flat_frames(self):
        self.assertEqual(detect_fiducials(bytes([180] * 160 * 120), 160, 120, 160,
                                          PixelFormat.GRAY8, step=2), [])
        with self.assertRaises(ValueError):
            detect_fiducials(b"\x00" * 10, 160, 120, 160, PixelFormat.GRAY8, step=2)
        with self.assertRaises(ValueError):
            detect_fiducials(bytes([180] * 160 * 120), 160, 120, 160,
                             PixelFormat.MJPEG, step=2)

    def test_order_quad_is_corner_consistent(self):
        quad = ((0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8))
        self.assertEqual(order_quad([(0.8, 0.8), (0.2, 0.8), (0.8, 0.2), (0.2, 0.2)]), quad)
        with self.assertRaises(ValueError):
            order_quad([(0.5, 0.5)] * 3)

    def test_homography_roundtrip_and_inversion(self):
        quad = ((0.2, 0.25), (0.8, 0.22), (0.82, 0.75), (0.18, 0.78))
        anchors = fiducial_anchors()
        homography = screen_homography(quad)
        self.assertIsNotNone(homography)
        for world_point, anchor in zip(quad, anchors):
            mapped = homography.apply(world_point)
            self.assertAlmostEqual(mapped[0], anchor[0], places=6)
            self.assertAlmostEqual(mapped[1], anchor[1], places=6)
        back = homography.inverted()
        for world_point, anchor in zip(quad, anchors):
            mapped = back.apply(anchor)
            self.assertAlmostEqual(mapped[0], world_point[0], places=6)
            self.assertAlmostEqual(mapped[1], world_point[1], places=6)
        center = homography.apply((0.5, 0.5))
        self.assertTrue(0.3 < center[0] < 0.7 and 0.3 < center[1] < 0.7)

    def test_homography_rejects_degenerate_or_impossible_inputs(self):
        self.assertIsNone(solve_homography([(0.5, 0.5)] * 4, fiducial_anchors()))
        self.assertIsNone(screen_homography(None))
        self.assertIsNone(screen_homography([(0.1, 0.1), (0.9, 0.1), (0.9, 0.9)]))
        # Collinear detections cannot anchor a plane.
        self.assertIsNone(screen_homography([(0.2, 0.5), (0.4, 0.5), (0.6, 0.5), (0.8, 0.5)]))
        # A tiny implausible cluster is not a screen.
        self.assertIsNone(screen_homography([(0.5, 0.5), (0.51, 0.5), (0.51, 0.51), (0.5, 0.51)]))
        with self.assertRaises(ValueError):
            Homography([(0.5, 0.5)] * 4, fiducial_anchors())

    def test_screen_homography_ignores_a_fifth_false_positive(self):
        quad = ((0.2, 0.25), (0.8, 0.22), (0.82, 0.75), (0.18, 0.78))
        centers = [quad[0], (0.45, 0.5), quad[1], quad[2], quad[3]]  # stray mid detection
        homography = screen_homography(centers)
        self.assertIsNotNone(homography)
        mapped = homography.apply(quad[2])
        self.assertAlmostEqual(mapped[0], 0.82, places=6)
        self.assertAlmostEqual(mapped[1], 0.82, places=6)

    def test_oriented_point(self):
        self.assertEqual(oriented_point((0.25, 0.75), Orientation.IDENTITY), (0.25, 0.75))
        self.assertEqual(oriented_point((0.25, 0.75), Orientation.ROTATE_180), (0.75, 0.25))
        with self.assertRaises(ValueError):
            oriented_point((0.5, 0.5), Orientation.ROTATE_90_CW)

    def test_display_to_desktop_reaches_neighbouring_display_and_hides_gaps(self):
        displays = (Display("left", -1200, 0, 1200, 700),
                    Display("main", 0, 0, 1200, 700, True))
        main = displays[1]
        self.assertEqual(display_to_desktop(displays, main, (0.5, 0.5)), (600, 350))
        # Projectively past the left edge lands on the left display.
        self.assertEqual(display_to_desktop(displays, main, (-0.5, 0.5)), (-600, 350))
        # A point between two separated displays is a gap -> hidden.
        gapped = (Display("left", -2400, 0, 1200, 700),
                  Display("main", 0, 0, 1200, 700, True))
        self.assertIsNone(display_to_desktop(gapped, gapped[1], (-0.5, 0.5)))
        self.assertIsNone(display_to_desktop(displays, main, (float("nan"), 0.5)))
        self.assertIsNone(display_to_desktop((), main, (0.5, 0.5)))


class WorldModeSessionTests(unittest.TestCase):
    """End-to-end world-mode calibration under head motion.

    Physical model: fixating world-image point W produces pupil feature F(W),
    head-fixed by construction because both camera sets ride on the same head.
    The display point P sits at world position quad(P); head motion moves the
    quad, so F is a function of the world point, NOT of P. The session learns
    F -> W; the current quad maps W back to the screen."""

    @classmethod
    def setUpClass(cls):
        cls.sdk = Sdk(os.environ["EYETRACK_LIBRARY"])
        cls.api = ExperimentalApi(cls.sdk)

    def setUp(self):
        self.session = CalibrationSession(self.api, source_kind=SourceKind.SIMULATED)
        self.time = 1_000_000_000
        self.sequence = 0
        self.quad = [(0.2, 0.25), (0.8, 0.22), (0.82, 0.75), (0.18, 0.78)]
        self.world_homography = screen_homography(self.quad)
        # Production semantics: targets are reparameterized by the display's
        # world-space bbox at first lock (fixed affine) so display targets stay
        # in [0,1] for the native fitter regardless of anchor placement.
        self.reference = display_world_bbox(self.world_homography)

    def world_from_screen(self, point):
        if self.world_homography is None:
            return None
        return normalize_in_bbox(self.world_homography.inverted().apply(point), self.reference)

    def world_to_screen(self, point):
        if self.world_homography is None:
            return None
        return self.world_homography.apply(denormalize_in_bbox(point, self.reference))

    def pair(self, ns, world_point):
        """Pupil features for fixating a WORLD-IMAGE point — head-fixed."""
        self.sequence += 1
        return (
            EyeObservation(self.sequence, stamp(ns), SourceKind.SIMULATED,
                           (0.4 + 0.2 * world_point[0], 0.4 + 0.2 * world_point[1]), 0.8),
            EyeObservation(self.sequence, stamp(ns), SourceKind.SIMULATED,
                           (0.3 + 0.3 * world_point[0], 0.3 + 0.3 * world_point[1]), 0.8),
        )

    def gaze_pair(self, ns, display_point):
        """Observations for a wearer fixating a display point under the CURRENT
        head pose: the world location of the point drives the feature."""
        return self.pair(ns, self.world_from_screen(display_point))

    def start(self):
        self.session.start(1200, 700, guided=True, require_presentation=True,
                           targets=(TRAIN_TARGETS, VALIDATION_TARGETS),
                           world_from_screen=self.world_from_screen,
                           world_to_screen=self.world_to_screen)

    def collect_target(self):
        target = self.session.target
        self.session.present_target(self.session.target_token, self.time)
        state = self.session.collection(self.time)
        if state["phase"] in ("countdown", "validation_intro"):
            self.time += int(state["remaining_ms"] * 1_000_000)
            self.session.tick(None, stamp(self.time))
        self.time += 1_200_000_000
        self.session.collect(self.time)
        for index in range(24):
            ns = self.time + index * 50_000_000
            self.session.tick(self.gaze_pair(ns, target), stamp(ns))
        self.time += 1_200_000_000
        self.session.tick(None, stamp(self.time))
        self.assertEqual(self.session.collection(self.time)["phase"], "captured")
        self.session.present_target(self.session.target_token, self.time)
        self.time += 600_000_000
        self.session.tick(None, stamp(self.time))

    def test_world_mode_gaze_is_head_pose_invariant(self):
        self.start()
        self.assertTrue(self.session.world_mode)
        for index, _target in enumerate(TRAIN_TARGETS):
            self.collect_target()
            if index == 4:
                # The head moves mid-calibration: quad shifts in the world image.
                self.quad = [(0.28, 0.2), (0.86, 0.26), (0.8, 0.8), (0.24, 0.72)]
                self.world_homography = screen_homography(self.quad)
                self.assertIsNotNone(self.world_homography)
        self.assertEqual(self.session.stage, "validate")
        for _ in VALIDATION_TARGETS:
            self.collect_target()
        self.assertEqual(self.session.stage, "live")
        estimate = self.session.estimate(self.gaze_pair(self.time, (0.35, 0.7)), stamp(self.time))
        self.assertTrue(estimate.valid)
        self.assertAlmostEqual(estimate.x, 0.35, places=5)
        self.assertAlmostEqual(estimate.y, 0.7, places=5)
        # The head moves again while live: the same display point sits at a new
        # world location, so the feature differs — the estimate must not.
        self.quad = [(0.15, 0.3), (0.75, 0.28), (0.78, 0.7), (0.13, 0.74)]
        self.world_homography = screen_homography(self.quad)
        moved = self.session.estimate(self.gaze_pair(self.time, (0.35, 0.7)), stamp(self.time))
        self.assertTrue(moved.valid)
        self.assertAlmostEqual(moved.x, 0.35, places=4)
        self.assertAlmostEqual(moved.y, 0.7, places=4)

    def test_validation_checks_the_actual_return_transform_in_screen_coordinates(self):
        self.start()
        for _ in TRAIN_TARGETS:
            self.collect_target()
        self.session.world_to_screen = lambda p: (self.world_to_screen(p)[0] + 0.15, self.world_to_screen(p)[1])
        for _ in VALIDATION_TARGETS:
            self.collect_target()
        self.assertEqual(self.session.stage, "failed")
        self.assertAlmostEqual(self.session.metrics["normalized_rms"], 0.15, places=5)
        self.assertIsNone(self.session.export())

    def test_lost_quad_hides_gaze_and_never_invents_a_point(self):
        self.start()
        for _ in TRAIN_TARGETS:
            self.collect_target()
        for _ in VALIDATION_TARGETS:
            self.collect_target()
        self.assertEqual(self.session.stage, "live")
        self.world_homography = None
        # Eyes still produce features; only the world->screen anchor is gone.
        estimate = self.session.estimate(self.pair(self.time, (0.5, 0.5)), stamp(self.time))
        self.assertFalse(estimate.valid)
        self.assertEqual(estimate.invalid_reason, InvalidReason.LOW_CONFIDENCE)

    def test_quad_loss_during_collection_cannot_finish_the_hold(self):
        self.start()
        target = self.session.target
        self.session.present_target(self.session.target_token, self.time)
        self.time += int(self.session.collection(self.time)["remaining_ms"] * 1_000_000)
        self.session.tick(None, stamp(self.time))
        self.time += 1_200_000_000
        self.session.collect(self.time)
        self.world_homography = None  # fiducials lost mid-collection
        for index in range(24):
            ns = self.time + index * 50_000_000
            self.session.tick(self.pair(ns, (0.5, 0.5)), stamp(ns))
        self.time += 1_200_000_000
        self.session.tick(None, stamp(self.time))
        self.assertEqual(len(self.session.training), 0)
        self.assertNotEqual(self.session.collection(self.time)["phase"], "captured")


if __name__ == "__main__":
    unittest.main()
