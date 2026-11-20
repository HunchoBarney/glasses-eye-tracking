import math
import os
import unittest
from dataclasses import replace
from unittest.mock import patch

from eyetrack_sdk import Orientation, PixelFormat, Sdk
from eyetrack_sdk.capture import CapturedFrame
from eyetrack_sdk.experimental import ExperimentalApi, EyeFeature
from eyetrack_sdk.pupil_tracking import PupilTracker
from eyetrack_sdk.samples import CameraRole, ClockDomain, FrameMetadata, SourceKind, Timestamp


def timestamp(value):
    return Timestamp(value, 7, ClockDomain.REPLAY, True)


def eye_frame(sequence, center=None, *, configuration_id=1, extra=None, radii=(15, 12)):
    width, height = 320, 240
    data = bytearray([195] * (width * height))
    for position, rx, ry in ((center, *radii), (extra, 40, 35)):
        if position is None:
            continue
        cx, cy = position
        for y in range(max(0, int(cy - ry - 1)), min(height, int(cy + ry + 2))):
            for x in range(max(0, int(cx - rx - 1)), min(width, int(cx + rx + 2))):
                if ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1:
                    data[y * width + x] = 35
    stamp = timestamp(1_000_000_000 + sequence * 33_333_333)
    metadata = FrameMetadata(
        1, sequence, configuration_id, width, height, PixelFormat.GRAY8,
        Orientation.IDENTITY, CameraRole.RIGHT_EYE, stamp, publish_time=stamp,
    )
    return CapturedFrame(bytes(data), metadata, width, 0)


class PupilMotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sdk = Sdk(os.environ["EYETRACK_LIBRARY"])
        cls.api = ExperimentalApi(cls.sdk)

    def setUp(self):
        self.tracker = PupilTracker(self.api, source_kind=SourceKind.SIMULATED,
                                    camera_role=CameraRole.RIGHT_EYE)
        self.tracker.reset((0, 10, 160, 120))

    def process(self, sequence, center=None, **kwargs):
        frame = eye_frame(sequence, center, **kwargs)
        return self.tracker.process(frame, frame.metadata.received_time)

    def acquire(self, center=(80, 70)):
        first = self.process(1, center)
        self.assertFalse(first.feature.valid)
        self.assertTrue(math.isnan(first.feature.x))
        second = self.process(2, center)
        self.assertTrue(second.feature.valid)
        return second

    def test_measured_pupil_moves_beyond_original_region_without_manual_click(self):
        self.acquire()
        for sequence in range(3, 30):
            center = (80 + (sequence - 2) * 6, 70 + (sequence - 2) * 2)
            result = self.process(sequence, center)
            self.assertTrue(result.feature.valid, (sequence, result))
            self.assertAlmostEqual(result.feature.x, center[0], delta=0.8)
            self.assertAlmostEqual(result.feature.y, center[1], delta=0.8)
            x, y, width, height = result.roi
            self.assertGreaterEqual(x, 0)
            self.assertGreaterEqual(y, 0)
            self.assertLessEqual(x + width, 320)
            self.assertLessEqual(y + height, 240)
        self.assertGreater(result.feature.x, 160)
        self.assertEqual(result.state, "tracking")

    def test_blink_never_holds_a_point_and_reacquires_outside_the_old_region(self):
        self.acquire()
        for sequence in range(3, 7):
            lost = self.process(sequence)
            self.assertFalse(lost.feature.valid)
            self.assertTrue(math.isnan(lost.feature.x))
            self.assertTrue(math.isnan(lost.feature.y))
        pending = self.process(7, (252, 167))
        self.assertFalse(pending.feature.valid)
        recovered = self.process(8, (253, 168))
        self.assertTrue(recovered.feature.valid)
        self.assertAlmostEqual(recovered.feature.x, 253, delta=0.8)
        self.assertEqual(self.tracker.statistics["losses"], 1)
        self.assertEqual(self.tracker.statistics["reacquisitions"], 1)

    def test_no_temporal_averaging_or_delayed_position(self):
        self.acquire()
        result = self.process(3, (88, 74))
        self.assertTrue(result.feature.valid)
        self.assertAlmostEqual(result.feature.x, 88, delta=0.8)
        self.assertAlmostEqual(result.feature.y, 74, delta=0.8)

    def test_clipped_pupil_is_not_reconstructed_from_last_position(self):
        self.acquire()
        result = self.process(3, (7, 70))
        self.assertFalse(result.feature.valid)
        self.assertTrue(math.isnan(result.feature.x))

    def test_larger_dark_distractor_is_not_a_recovered_pupil(self):
        self.acquire()
        self.process(3)
        for sequence in range(4, 8):
            result = self.process(sequence, extra=(245, 150))
            self.assertFalse(result.feature.valid)
            self.assertTrue(math.isnan(result.feature.x))

    def test_wrong_scale_prior_recovers_after_sustained_loss(self):
        # If an oversized structure was ever accepted, candidate_shape_mismatch
        # cannot reject the real pupil forever: after sustained loss the stale
        # scale prior is dropped and normal re-acquisition resumes.
        def blob_frame(sequence, center, rx, ry):
            width, height = 320, 240
            data = bytearray([195] * (width * height))
            cx, cy = center
            for y in range(max(0, int(cy - ry - 1)), min(height, int(cy + ry + 2))):
                for x in range(max(0, int(cx - rx - 1)), min(width, int(cx + rx + 2))):
                    if ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1:
                        data[y * width + x] = 35
            stamp = timestamp(1_000_000_000 + sequence * 33_333_333)
            metadata = FrameMetadata(
                1, sequence, 1, width, height, PixelFormat.GRAY8,
                Orientation.IDENTITY, CameraRole.RIGHT_EYE, stamp, publish_time=stamp)
            return CapturedFrame(bytes(data), metadata, width, 0)

        def feed(sequence, center, rx=30, ry=25):
            frame = blob_frame(sequence, center, rx, ry)
            return self.tracker.process(frame, frame.metadata.received_time)

        feed(1, (80, 70))
        self.assertTrue(feed(2, (80, 70)).feature.valid)
        for sequence in range(3, 8):
            self.assertFalse(feed(sequence, (120, 90), 15, 12).feature.valid)
        pending = feed(50, (120, 90), 15, 12)
        self.assertFalse(pending.feature.valid)
        self.assertEqual(pending.state, "acquiring")
        tracked = feed(51, (120, 90), 15, 12)
        self.assertTrue(tracked.feature.valid)
        self.assertAlmostEqual(tracked.feature.radius_x, 15, delta=2)

    def test_visible_arcs_continue_tracking_through_glare_but_not_a_closed_eye(self):
        center = (80, 70)
        self.assertFalse(self.process(1, center, radii=(25, 18)).feature.valid)
        self.assertTrue(self.process(2, center, radii=(25, 18)).feature.valid)
        frame = eye_frame(3, center, radii=(25, 18))
        reflected = bytearray(frame.data)
        for y in range(240):
            for x in range(70, 91):
                reflected[y * 320 + x] = 250
        frame = replace(frame, data=bytes(reflected))
        result = self.tracker.process(frame, frame.metadata.received_time)
        self.assertTrue(result.feature.valid)
        self.assertEqual(result.state, "tracking")
        self.assertAlmostEqual(result.feature.x, center[0], delta=1)
        self.assertAlmostEqual(result.feature.y, center[1], delta=1)
        closed = self.process(4)
        self.assertFalse(closed.feature.valid)
        self.assertTrue(math.isnan(closed.feature.x))

    def test_one_frame_hiccup_recovers_through_the_retained_prior(self):
        # A single blank frame must not force the pending/confirm cycle: the
        # confirmed prior survives the miss and the very next frame refines it.
        self.acquire()
        missed = self.process(3)
        self.assertFalse(missed.feature.valid)
        recovered = self.process(4, (80, 70))
        self.assertTrue(recovered.feature.valid)
        self.assertAlmostEqual(recovered.feature.x, 80, delta=0.8)
        self.assertEqual(self.tracker.statistics["losses"], 0)
        self.assertEqual(self.tracker.statistics["reacquisitions"], 1)

    def test_moved_pupil_demotes_the_missed_prior_without_waiting_it_out(self):
        # When a live candidate contradicts a missed prior, confirmation goes
        # through the pending path immediately instead of blocking until the
        # prior's 100 ms window expires.
        self.acquire()
        moved = self.process(3, (200, 150))
        self.assertFalse(moved.feature.valid)
        self.assertEqual(moved.reason, "confirming_candidate")
        confirmed = self.process(4, (201, 151))
        self.assertTrue(confirmed.feature.valid)
        self.assertAlmostEqual(confirmed.feature.x, 201, delta=0.8)
        self.assertEqual(self.tracker.statistics["losses"], 1)
        self.assertEqual(self.tracker.statistics["reacquisitions"], 1)

    def test_stale_receipt_is_not_refreshed_by_recent_publication(self):
        self.acquire()
        frame = eye_frame(3, (82, 71))
        now = timestamp(frame.metadata.received_time.value_ns + 100_000_001)
        frame = replace(frame, metadata=replace(frame.metadata, publish_time=now))
        with patch.object(self.api, "refine", wraps=self.api.refine) as refine:
            result = self.tracker.process(frame, now)
        self.assertFalse(result.feature.valid)
        self.assertEqual(result.reason, "stale_input")
        refine.assert_not_called()

    def test_duplicate_and_out_of_order_frames_cannot_confirm_acquisition(self):
        frame = eye_frame(1, (80, 70))
        self.tracker.process(frame, frame.metadata.received_time)
        duplicate = self.tracker.process(frame, frame.metadata.received_time)
        self.assertFalse(duplicate.feature.valid)
        self.assertEqual(duplicate.reason, "non_monotonic_input")
        fresh = self.process(2, (80, 70))
        self.assertFalse(fresh.feature.valid)
        self.assertTrue(self.process(3, (80, 70)).feature.valid)

    def test_clock_mismatch_future_input_and_wrong_source_are_invalid(self):
        self.acquire()
        frame = eye_frame(3, (82, 71))
        stamp = frame.metadata.received_time
        cases = (
            (frame, replace(stamp, clock_id=9), "clock_mismatch"),
            (frame, timestamp(stamp.value_ns - 1), "future_input"),
            (replace(frame, metadata=replace(frame.metadata, source_kind=SourceKind.REPLAY)),
             stamp, "source_mismatch"),
        )
        for current, now, reason in cases:
            with self.subTest(reason=reason):
                result = self.tracker.process(current, now)
                self.assertFalse(result.feature.valid)
                self.assertEqual(result.reason, reason)

    def test_fresh_frame_after_long_gap_does_not_use_a_stale_ellipse(self):
        self.acquire()
        frame = eye_frame(8, (80, 70))
        with patch.object(self.api, "refine", wraps=self.api.refine) as refine:
            result = self.tracker.process(frame, frame.metadata.received_time)
        self.assertFalse(result.feature.valid)
        refine.assert_not_called()

    def test_configuration_change_discards_priors_and_reports_mapping_invalidation(self):
        self.acquire()
        frame = eye_frame(3, (80, 70), configuration_id=2)
        with patch.object(self.api, "refine", wraps=self.api.refine) as refine:
            result = self.tracker.process(frame, frame.metadata.received_time)
        self.assertFalse(result.feature.valid)
        self.assertTrue(result.configuration_changed)
        refine.assert_not_called()

    def test_wrong_eye_cannot_use_the_other_eyes_tracking_state(self):
        self.acquire()
        frame = eye_frame(3, (80, 70))
        frame = replace(frame, metadata=replace(frame.metadata, camera_role=CameraRole.LEFT_EYE))
        result = self.tracker.process(frame, frame.metadata.received_time)
        self.assertFalse(result.feature.valid)
        self.assertEqual(result.reason, "camera_role_mismatch")

    def test_oriented_global_coordinates_and_raw_pixels_survive_moving_regions(self):
        self.tracker = PupilTracker(self.api, orientation=Orientation.ROTATE_180,
                                    source_kind=SourceKind.SIMULATED)
        self.tracker.reset((159, 109, 160, 120))
        for sequence in range(1, 12):
            cx, cy = 80 + sequence * 4, 70 + sequence * 2
            frame = eye_frame(sequence, (cx, cy))
            original = frame.data
            result = self.tracker.process(frame, frame.metadata.received_time)
            self.assertEqual(frame.data, original)
            if sequence > 1:
                self.assertTrue(result.feature.valid)
                self.assertAlmostEqual(result.feature.x, 319 - cx, delta=0.8)
                self.assertAlmostEqual(result.feature.y, 239 - cy, delta=0.8)


class SmoothedPriorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sdk = Sdk(os.environ["EYETRACK_LIBRARY"])

    def test_native_refine_is_seeded_with_the_measured_ellipse_not_the_smoothed_one(self):
        # GLAS-3 finding 9: axes smoothed independently turned a constricting
        # 20.0x19.6 pupil into rx=18.40 < ry=18.90, which native refine rejects.
        measured = [(20.0, 19.6)] * 31 + [(18.4, 18.2), (18.4, 18.2)]

        class ScriptedApi:
            def __init__(self, sdk):
                self.sdk, self.priors, self.calls = sdk, [], 0

            def feature(self):
                radius_x, radius_y = measured[min(self.calls, len(measured) - 1)]
                self.calls += 1
                return EyeFeature(True, 80.0, 70.0, radius_x, radius_y, 0.8, 0.3, 0.9, 0.2)

            def detect(self, *arguments, roi=None):
                return self.feature()

            def refine(self, *arguments, roi=None, prior):
                self.priors.append(prior)
                return self.feature()

        api = ScriptedApi(self.sdk)
        tracker = PupilTracker(api, source_kind=SourceKind.SIMULATED, camera_role=CameraRole.RIGHT_EYE)
        outputs = []
        for sequence in range(1, len(measured) + 1):
            frame = eye_frame(sequence)
            outputs.append(tracker.process(frame, frame.metadata.received_time).feature)
        self.assertTrue(all(prior.radius_x >= prior.radius_y for prior in api.priors))
        self.assertEqual((api.priors[-1].radius_x, api.priors[-1].radius_y), (18.4, 18.2))
        valid = [feature for feature in outputs if feature.valid]
        self.assertTrue(all(feature.radius_x >= feature.radius_y for feature in valid))


if __name__ == "__main__":
    unittest.main()
