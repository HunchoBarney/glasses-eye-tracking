"""The live eye pictures that setup shows, and a click on a pupil in one of them."""
import gc
import os
import unittest
import weakref
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from clocks import MS, Clock
from fake_cameras import PROFILE
from fixture_runtime import FixtureRuntime, frame_entry

from eyetrack_sdk import Orientation, PixelFormat, Sdk
from eyetrack_sdk.experimental import EyeFeature
from eyetrack_sdk.eye_views import EyeViews
from eyetrack_sdk.performance import preview_rgb
from eyetrack_sdk.runtime import TrackingRuntime


class EyeViewsTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.runtime = FixtureRuntime(self.clock)
        self.runtime.ready = True
        self.views = EyeViews(self.runtime)
        self.runtime.previews["right_eye"] = frame_entry(self.clock)

    def test_pixels_ellipse_roi_and_sequence_are_from_the_same_oriented_frame(self):
        entry = frame_entry(self.clock, sequence=11, orientation=Orientation.ROTATE_180)
        self.runtime.previews["right_eye"] = entry
        view = self.views.get("right_eye")
        expected = b"".join(bytes((x + y + 40, y, x))
                            for y in reversed(range(5)) for x in reversed(range(7)))
        self.assertEqual((view.width, view.height, view.rgb), (7, 5, expected))
        self.assertEqual(view.sequence, 11)
        self.assertEqual(view.roi, entry[3])
        self.assertEqual(view.pupil, {"x": 2.25, "y": 1.5, "radius_x": 1.5, "radius_y": 0.75, "angle": 0.4})
        self.runtime.previews["right_eye"] = frame_entry(self.clock, sequence=12, seed=71)
        self.assertEqual(view.rgb, expected)
        self.assertEqual(view.sequence, 11)

    def test_quarter_turn_subsampling_and_selection_use_full_oriented_pixel_centers(self):
        self.runtime.previews["right_eye"] = frame_entry(self.clock, width=321, height=9,
                                                         orientation=Orientation.ROTATE_90_CW)
        view = self.views.get("right_eye")
        self.assertEqual((view.width, view.height), (5, 161))
        self.assertEqual((view.view_width, view.view_height), (9, 321))
        self.assertEqual(view.factor, 2)
        expected = b"".join(bytes(((oy + 8 - ox + 40) % 256, 8 - ox, oy % 256))
                            for oy in range(0, 321, 2) for ox in range(0, 9, 2))
        self.assertEqual(view.rgb, expected)
        self.views.select_pupil("right_eye", sequence=1, generation=0, x=8, y=320)
        self.runtime.set_region.assert_called_once_with("right_eye", 8, 320, 9, 321)

    def test_cache_does_not_refresh_frame_age(self):
        with patch("eyetrack_sdk.eye_views.preview_rgb", wraps=preview_rgb) as convert:
            first = self.views.get("right_eye")
            self.clock.ns += 100 * MS + 1
            second = self.views.get("right_eye")
            self.assertIs(second, first)
            convert.assert_called_once()
        self.assertTrue(first.fresh(first.received_time))
        self.assertFalse(second.fresh(self.clock.now()))
        self.assertIsNotNone(first.pupil)
        for bad in (replace(self.clock.now(), clock_id=8),
                    replace(first.received_time, value_ns=first.received_time.value_ns - 1),
                    replace(self.clock.now(), valid=False)):
            self.assertFalse(first.fresh(bad))

    def test_cache_and_click_history_stay_bounded_without_retaining_old_images(self):
        old_images = []
        for sequence in range(1, 41):
            for role in ("right_eye", "left_eye"):
                entry = self.runtime.previews[role] = frame_entry(self.clock, sequence=sequence, seed=sequence)
                view = self.views.get(role)
                if sequence < 40:
                    old_images += [weakref.ref(entry[0]), weakref.ref(view)]
        gc.collect()
        self.assertEqual([image() for image in old_images if image() is not None], [])
        for sequence in (1, 36):
            with self.assertRaises(ValueError):
                self.views.select_pupil("right_eye", sequence=sequence, generation=0, x=2, y=1)
        self.views.select_pupil("right_eye", sequence=37, generation=0, x=2, y=1)
        self.runtime.set_region.assert_called_once_with("right_eye", 2, 1, 7, 5)

    def test_selection_rejects_expired_wrong_generation_clock_bounds_and_types(self):
        self.views.get("right_eye")
        base = dict(sequence=1, generation=0, x=2, y=1)
        for changed in ({"sequence": 2}, {"generation": 1}, {"generation": True},
                        {"sequence": True}, {"x": True}, {"x": -1}, {"y": 5},
                        {"x": float("nan")}, {"y": float("inf")}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                self.views.select_pupil("right_eye", **(base | changed))
        self.clock.ns += 150 * MS + 1
        with self.assertRaises(ValueError):
            self.views.select_pupil("right_eye", **base)
        self.clock.ns -= 150 * MS + 1
        with patch.object(self.runtime.capture_api, "now",
                          return_value=replace(self.clock.now(), clock_id=9)), self.assertRaises(ValueError):
            self.views.select_pupil("right_eye", **base)
        self.runtime.ready = False
        with self.assertRaises(ValueError):
            self.views.select_pupil("right_eye", **base)
        self.runtime.set_region.assert_not_called()

    def test_conversion_generation_race_and_stopped_runtime_discard_the_result(self):
        def reset_while_converting(*args, **kwargs):
            result = preview_rgb(*args, **kwargs)
            self.runtime.generation += 1
            self.runtime.previews.clear()
            return result
        with patch("eyetrack_sdk.eye_views.preview_rgb", side_effect=reset_while_converting):
            self.assertIsNone(self.views.get("right_eye"))
        for generation in (0, 1):
            with self.assertRaises(ValueError):
                self.views.select_pupil("right_eye", sequence=1, generation=generation, x=2, y=1)
        self.runtime.previews["right_eye"] = frame_entry(self.clock)
        self.runtime.stop_event.set()
        self.assertIsNone(self.views.get("right_eye"))


class RealRuntimeTests(unittest.TestCase):
    """The same on the runtime that opens real cameras."""

    @classmethod
    def setUpClass(cls):
        cls.sdk = Sdk(os.environ["EYETRACK_LIBRARY"])

    def setUp(self):
        self.clock = Clock()
        self.new_session()

    def new_session(self):
        self.runtime = TrackingRuntime(self.sdk, PROFILE)
        self.runtime.ready = True
        self.addCleanup(self.runtime.close)
        clock = patch.object(self.runtime.capture_api, "now", self.clock.now)
        clock.start()
        self.addCleanup(clock.stop)

    def preview_fixture(self):
        now = self.clock.now()
        frame = SimpleNamespace(data=bytes(range(18)), row_stride=9, metadata=SimpleNamespace(
            sequence=1, width=3, height=2, pixel_format=PixelFormat.BGR24, received_time=now))
        self.runtime.previews["right_eye"] = (
            frame, EyeFeature(True, 1, 1, 1, 0.5, 0.8, 0, 0.8, 0.2),
            Orientation.IDENTITY, (0, 0, 3, 2), "tracking", None)
        return now, EyeViews(self.runtime)

    def test_stale_view_is_not_fresh_and_does_not_count_a_new_frame(self):
        now, views = self.preview_fixture()
        first = views.get("right_eye")
        self.assertTrue(first.fresh(now))
        self.assertIsNotNone(first.pupil)
        stale = replace(now, value_ns=now.value_ns + 100 * MS + 1)
        second = views.get("right_eye")
        self.assertIs(second, first)
        self.assertEqual(second.sequence, 1)
        self.assertFalse(second.fresh(stale))
        self.assertEqual(self.runtime.previews["right_eye"][0].metadata.sequence, 1)

    def test_reset_cannot_relabel_a_previous_frame_as_the_new_generation(self):
        _, views = self.preview_fixture()
        first = views.get("right_eye")
        self.runtime.reset("Pupil selection or stream changed")
        self.assertNotEqual(self.runtime.generation, first.generation)
        self.assertIsNone(views.get("right_eye"), "Wait for a new-generation frame after reset")
        with self.assertRaises(ValueError):
            views.select_pupil("right_eye", sequence=1, generation=first.generation, x=1, y=1)

    def test_old_view_cannot_select_the_same_sequence_in_a_new_session(self):
        _, views = self.preview_fixture()
        old = views.get("right_eye")
        self.new_session()
        _, views = self.preview_fixture()
        self.assertEqual(old.sequence, views.get("right_eye").sequence)
        with self.assertRaises(ValueError):
            views.select_pupil("right_eye", sequence=old.sequence, generation=old.generation, x=1, y=1)


if __name__ == "__main__":
    unittest.main()
