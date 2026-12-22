import math
import os
import unittest
from dataclasses import replace

from test_samples import sample, timestamp

from eyetrack_sdk import Sdk
from eyetrack_sdk.gaze_dot import GazeDotModel, headless_check
from eyetrack_sdk.samples import (
    CoordinateSpace,
    InvalidReason,
    SampleApi,
    SourceKind,
)


class GazeDotModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = SampleApi(Sdk(os.environ["EYETRACK_LIBRARY"]))

    def setUp(self):
        self.model = GazeDotModel(self.api, source_kind=SourceKind.SIMULATED, max_age_ns=100)

    def test_no_dot_without_samples(self):
        state = self.model.render(timestamp())
        self.assertIsNone(state.point)
        self.assertEqual(state.status, "NO_DATA")

    def test_demo_covers_loss_and_never_claims_live_gaze(self):
        result = headless_check(self.api, True)
        self.assertFalse(result["live_gaze_implemented"])
        self.assertFalse(result["cameras_opened"])
        for status in ("STALE", "INVALID: BLINK", "OUTSIDE_SURFACE"):
            self.assertGreater(result["status_counts"][status], 0)

    def test_valid_dot_then_stale_dot_disappears(self):
        self.model.submit(sample())
        self.assertEqual(self.model.render(timestamp(100)).point, (0.25, 0.75))
        state = self.model.render(timestamp(101))
        self.assertIsNone(state.point)
        self.assertEqual(state.status, "STALE")

    def test_blink_does_not_restore_last_valid_point(self):
        self.model.submit(sample())
        self.model.submit(replace(sample(1, 1), valid=False, x=math.nan, y=math.nan,
                                  invalid_reason=InvalidReason.BLINK))
        state = self.model.render(timestamp(1))
        self.assertIsNone(state.point)
        self.assertEqual(state.status, "INVALID: BLINK")
        self.assertIsNotNone(self.model.last_valid_sample)

    def test_scene_coordinates_cannot_be_used_as_screen_gaze(self):
        self.model.submit(replace(sample(), coordinate_space=CoordinateSpace.SCENE_PIXELS))
        self.assertEqual(self.model.render(timestamp()).status, "UNMAPPED_SPACE")

    def test_wrong_surface_and_outside_points_are_not_clamped(self):
        for value, status in (
            (replace(sample(), space_id=2), "UNMAPPED_SPACE"),
            (replace(sample(), x=1.1), "OUTSIDE_SURFACE"),
        ):
            self.model.submit(value)
            state = self.model.render(timestamp())
            self.assertEqual(state.status, status)
            self.assertIsNone(state.point)

    def test_clock_mismatch_and_future_data_are_hidden(self):
        self.model.submit(sample())
        self.assertIsNone(self.model.render(timestamp(clock_id=2)).point)
        self.model.submit(sample(ns=1))
        self.assertEqual(self.model.render(timestamp()).status, "FUTURE")

    def test_source_mode_cannot_silently_change(self):
        self.model.submit(replace(sample(), source_kind=SourceKind.REPLAY))
        self.assertEqual(self.model.render(timestamp()).status, "SOURCE_MISMATCH")

    def test_malformed_sample_hides_previous_dot(self):
        self.model.submit(sample())
        self.model.submit(replace(sample(1), x=math.nan))
        self.assertEqual(self.model.render(timestamp()).status, "CONTRACT_ERROR")
        self.assertIsNone(self.model.render(timestamp()).point)


if __name__ == "__main__":
    unittest.main()
