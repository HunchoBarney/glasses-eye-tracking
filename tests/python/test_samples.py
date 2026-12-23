import math
import os
import unittest
from dataclasses import replace

from replay import ReplayEvent, VirtualSource

from eyetrack_sdk import Orientation, PixelFormat, Sdk, SdkError
from eyetrack_sdk.samples import (
    CameraRole,
    ClockDomain,
    CoordinateSpace,
    EstimateKind,
    FrameMetadata,
    GazeSample,
    GazeState,
    InvalidReason,
    SampleApi,
    SourceKind,
    TimeSemantics,
    Timestamp,
)


def timestamp(ns=0, clock_id=1, domain=ClockDomain.REPLAY):
    return Timestamp(ns, clock_id, domain, True)


def sample(sequence=0, ns=0):
    return GazeSample(
        1, sequence, timestamp(ns), valid=True, invalid_reason=InvalidReason.NONE,
        x=0.25, y=0.75, coordinate_space=CoordinateSpace.SURFACE_NORMALIZED,
        space_id=1, eye_mask=3,
    )


class SampleContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = SampleApi(Sdk(os.environ["EYETRACK_LIBRARY"]))

    def test_timestamp_zero_is_valid_but_missing_clock_is_not(self):
        self.api.validate_timestamp(timestamp())
        self.api.validate_timestamp(Timestamp())
        for value in (Timestamp(1), timestamp(clock_id=0)):
            with self.assertRaises(SdkError):
                self.api.validate_timestamp(value)

    def test_clock_comparison_requires_domain_and_identity(self):
        for now in (timestamp(clock_id=2), timestamp(domain=ClockDomain.HOST_MONOTONIC)):
            self.assertEqual(self.api.evaluate(sample(), now).state, GazeState.CLOCK_MISMATCH)
        self.assertEqual(self.api.evaluate(sample(ns=1), timestamp()).state, GazeState.FUTURE)

    def test_age_is_based_on_input_not_publication(self):
        value = replace(sample(), publish_time=timestamp(101))
        result = self.api.evaluate(value, timestamp(101), 100)
        self.assertEqual((result.state, result.age_ns), (GazeState.STALE, 101))
        self.assertEqual(self.api.evaluate(sample(), timestamp(100), 100).state, GazeState.VALID)

    def test_no_data_and_loss_remain_distinct(self):
        self.assertEqual(self.api.evaluate(None, timestamp()).state, GazeState.NO_DATA)
        value = replace(sample(), valid=False, x=math.nan, y=math.nan,
                        invalid_reason=InvalidReason.BLINK)
        self.assertEqual(self.api.evaluate(value, timestamp()).state, GazeState.INVALID)
        with self.assertRaises(SdkError):
            self.api.validate_sample(replace(value, x=0.5))

    def test_live_sample_requires_explicit_provenance(self):
        value = replace(sample(), source_kind=SourceKind.LIVE, origin_kind=SourceKind.LIVE,
                        sample_time=timestamp(domain=ClockDomain.HOST_MONOTONIC))
        with self.assertRaises(SdkError):
            self.api.validate_sample(value)
        self.api.validate_sample(replace(value, model_id=1, calibration_id=1, mapping_id=1))

    def test_confidence_and_prediction_are_not_invented(self):
        for confidence in (math.nan, -0.1, 1.1):
            with self.assertRaises(SdkError):
                self.api.validate_sample(replace(sample(), confidence=confidence))
        predicted = replace(sample(), estimate_kind=EstimateKind.PREDICTED)
        with self.assertRaises(SdkError):
            self.api.validate_sample(predicted)
        self.api.validate_sample(replace(predicted, prediction_time=timestamp(50)))

    def test_frame_driver_time_is_separate_from_host_receipt(self):
        frame = FrameMetadata(
            1, 0, 1, 640, 480, PixelFormat.MJPEG, Orientation.ROTATE_180,
            CameraRole.LEFT_EYE, timestamp(100, 7, ClockDomain.HOST_MONOTONIC),
            source_kind=SourceKind.LIVE, origin_kind=SourceKind.LIVE,
            source_time=timestamp(42, 9, ClockDomain.DEVICE),
            source_time_semantics=TimeSemantics.DRIVER_PRESENTATION,
        )
        self.api.validate_frame(frame)
        self.assertIsNone(frame.dropped_before)
        self.api.validate_frame(replace(frame, dropped_before=0))
        with self.assertRaises(SdkError):
            self.api.validate_frame(replace(frame, received_time=timestamp(domain=ClockDomain.DEVICE)))

    def test_integer_and_boolean_fields_do_not_wrap(self):
        for value in (replace(sample(), sequence=-1), replace(sample(), stream_id=1 << 64),
                      replace(sample(), valid=2)):
            with self.assertRaises(ValueError):
                self.api.validate_sample(value)

    def test_replay_preserves_origin_and_original_clock(self):
        values = [ReplayEvent(index * 10, sample(index, index * 10)) for index in range(3)]
        with VirtualSource(self.api, values, clock_id=7) as source:
            first = source.poll(0)
            self.assertEqual((first.source_kind, first.origin_kind),
                             (SourceKind.REPLAY, SourceKind.SIMULATED))
            self.assertEqual(first.sample_time.clock_id, 7)
            self.assertEqual(first.original_sample_time.clock_id, 1)
            self.assertIsNone(source.poll(0))
            self.assertFalse(source.exhausted)
            self.assertEqual(source.poll(20, latest=True).sequence, 2)
            self.assertEqual(source.skipped, 1)
            self.assertIsNone(source.poll(20))
            self.assertTrue(source.exhausted)

    def test_late_replay_does_not_refresh_stale_input(self):
        with VirtualSource(self.api, [ReplayEvent(0, sample())], clock_id=7) as source:
            value = source.poll(1_000)
            self.assertEqual(value.publish_time.value_ns, 1_000)
            self.assertEqual(self.api.evaluate(value, timestamp(1_000, 7), 100).state,
                             GazeState.STALE)

    def test_reset_needs_a_new_clock_and_repeats_the_fixture(self):
        with VirtualSource(self.api, [ReplayEvent(10, sample())], clock_id=7) as source:
            first = source.poll(10)
            with self.assertRaises(SdkError):
                source.poll(0)
            with self.assertRaises(SdkError):
                source.reset(7)
            source.reset(8)
            again = source.poll(10)
            self.assertEqual((again.x, again.y, again.sequence), (first.x, first.y, first.sequence))
            self.assertEqual(again.sample_time.clock_id, 8)
        source.close()
        with self.assertRaises(RuntimeError):
            source.poll(10)

    def test_virtual_source_cannot_be_live(self):
        with self.assertRaises(SdkError):
            VirtualSource(self.api, [ReplayEvent(0, sample())], source_kind=SourceKind.LIVE)

    def test_failed_backward_poll_does_not_resurrect_exhausted_source(self):
        with VirtualSource(self.api, []) as source:
            self.assertIsNone(source.poll(100))
            with self.assertRaises(SdkError):
                source.poll(99)
            self.assertTrue(source.exhausted)

    def test_unsorted_and_repeated_sequences_are_rejected(self):
        for events in (
            [ReplayEvent(10, sample()), ReplayEvent(0, sample(1))],
            [ReplayEvent(0, sample()), ReplayEvent(10, sample())],
        ):
            with self.assertRaises(SdkError):
                VirtualSource(self.api, events)


if __name__ == "__main__":
    unittest.main()
