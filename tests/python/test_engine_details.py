"""Small things in the engine that the wearer would notice, and that no other test notices when they break."""
import ctypes as ct
import math
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import controller_rig as rig
from clocks import MS

from eyetrack_sdk.app_controller import CommandError
from eyetrack_sdk.calibration_store import CalibrationStore, Quarantines
from eyetrack_sdk.desktop import (
    clamp_to_displays,
    display_normalized,
    display_pixel,
    monitor_model,
    virtual_normalized,
    virtual_pixel,
)
from eyetrack_sdk.fit_screens import FitScreens
from eyetrack_sdk.head_motion import HeadMotion
from eyetrack_sdk.tracking import RECHECK_TARGETS


class MonitorNameTests(unittest.TestCase):
    def test_windows_is_told_the_size_it_insists_on_before_it_names_a_monitor(self):
        def enumerate_devices(name, index, device, flags):
            if index or device._obj.size != ct.sizeof(device._obj):
                return 0
            device._obj.id, device._obj.flags = r"MONITOR\GSM5B08\{x}\0001", 1
            return 1

        self.assertEqual(monitor_model("screen", enumerate_devices), "GSM5B08")


class PlacingTests(unittest.TestCase):
    def test_a_position_that_is_not_a_number_is_nowhere_on_the_screens(self):
        for point in ((math.nan, 0.5), (0.5, math.inf)):
            for place in (display_pixel, display_normalized):
                self.assertIsNone(place(rig.SCREEN, point))
            for place in (virtual_pixel, virtual_normalized, clamp_to_displays):
                self.assertIsNone(place([rig.SCREEN], point))


class HeadMovementTests(rig.ControllerTest):
    def test_eyes_that_are_not_on_the_dot_are_told_to_look_at_it(self):
        motion = HeadMotion([rig.SCREEN], (0, 0))
        motion.presented = 0
        motion._check_target([(0.9, 0.9), (0.9, 0.9)], 2_000 * MS)
        self.assertIn("Look at the dot from your usual seat", motion.problem)

    def test_eyes_that_disagree_give_the_preview_no_gaze(self):
        motion, now = HeadMotion([rig.SCREEN], (0, 0)), self.clock.now()
        motion.registering, motion.reference = False, Mock()
        looks = dict.fromkeys((0, 1), ((0.5, 0.5), now, 0.9))
        for points, fresh in ((((0.5, 0.5), (0.5, 0.5)), True), (((0.3, 0.5), (0.7, 0.5)), False)):
            with (patch.object(motion, "ready", return_value=True),
                  patch.object(motion, "_find_on_display", return_value=(points, now))):
                self.assertEqual(bool(motion.correct(looks, now)), fresh)

    def test_the_preview_ends_when_the_glasses_may_have_moved(self):
        self.saved_fit()
        self.runtime.session.set_motion(Mock())
        self.runtime.session.fit_warning_pending = True
        self.assertTrue(self.runtime.take_fit_warning())
        self.assertIsNone(self.runtime.motion)

    def test_gaze_from_before_the_preview_ended_is_forgotten(self):
        self.saved_fit()
        self.gaze((0.5, 0.5))
        self.runtime.session.set_motion(Mock())
        self.assertIsNotNone(self.runtime.dot.last_valid_sample)
        self.assertTrue(self.runtime.stop_motion())
        self.assertIsNone(self.runtime.dot.last_valid_sample)


class CameraChangeTests(rig.ControllerTest):
    def test_cameras_that_are_opening_or_closing_cannot_be_changed(self):
        settings = self.controller.camera_settings = Mock()
        for state in ("starting", "stopping"):
            with self.subTest(state), patch.object(self.controller.cameras, "state", state):
                for change in (self.controller.swap_eyes, lambda: self.controller.set_camera_mode("fast")):
                    with self.assertRaisesRegex(CommandError, "wait for the cameras"):
                        change()
        settings.swap_eyes.assert_not_called()
        settings.set_mode.assert_not_called()


class StoppingTests(rig.ControllerTest):
    def test_the_dot_of_a_running_fit_goes_away_with_the_cameras(self):
        self.start_fit()
        self.wait_for_dot()
        self.marker.hide.reset_mock()
        self.controller.stop()
        self.marker.hide.assert_called()


class DotTests(rig.ControllerTest):
    def test_a_dot_that_waits_for_a_check_says_whether_it_is_simulated(self):
        self.saved_fit()
        dot = self.controller.output.dot
        dot.simulated = True
        self.controller.fit.suspect = True
        self.controller.output._present_suspect(self.runtime, self.controller.fit)
        self.assertFalse(dot.simulated)

    def test_a_fit_dot_that_is_paused_or_on_no_screen_is_not_left_where_it_was(self):
        nowhere = Mock(point=Mock(return_value=None))
        for phase, screen in (("settle", nowhere), ("paused", rig.SCREEN)):
            self.marker.hide.reset_mock()
            self.presenter.show((0.5, 0.5), {"phase": phase}, screen, 0, Mock())
            self.marker.hide.assert_called()


class WhichFitTests(rig.ControllerTest):
    def test_a_fit_names_its_detector_only_when_it_is_not_the_usual_one(self):
        screens = FitScreens((rig.SCREEN,))
        self.assertNotIn("detector", screens.fingerprint(self.runtime, "all"), "older files do not have it")
        self.runtime.detector = "pure"
        self.assertEqual(screens.fingerprint(self.runtime, "all")["detector"], "pure")

    def test_with_one_screen_a_fit_for_either_choice_will_do_but_not_with_two(self):
        one = FitScreens((rig.SCREEN,))
        self.assertEqual(one.fingerprints_for(self.runtime, "main"), one.fingerprints_for(self.runtime, "all"))
        two = FitScreens((rig.SCREEN, replace(rig.SCREEN, identity="other", left=0, primary=False)))
        self.assertNotEqual(two.fingerprints_for(self.runtime, "main"), two.fingerprints_for(self.runtime, "all"))

    def test_glasses_that_moved_just_before_a_fit_is_stopped_still_put_the_old_fit_in_doubt(self):
        for stop in (self.controller.cancel_screen_fit, lambda: self.controller.fit.abandon("No dots.")):
            self.saved_fit()
            self.start_fit()
            self.runtime.session.fit_warning_pending = True
            stop()
            self.assertTrue(self.controller.fit_suspect)
            self.assertFalse(self.controller.has_mapping)

    def test_a_short_check_needs_a_fit_with_the_centre_and_with_none_of_the_check_dots(self):
        self.saved_fit()
        fit = self.runtime.read_fit(self.runtime.export_calibration())
        self.assertTrue(fit.can_recheck())
        dots = fit.training
        fit.training = [dot for dot in dots if dot[1] != (0.5, 0.5)]
        self.assertFalse(fit.can_recheck())
        fit.training = [*dots, (dots[0][0], RECHECK_TARGETS[0])]
        self.assertFalse(fit.can_recheck())

    def test_a_short_check_is_offered_only_for_a_fit_that_can_be_checked(self):
        self.saved_fit()
        self.controller.fit.suspect = True
        for possible in (True, False):
            self.controller.fit._short_check = possible
            self.assertEqual(self.controller.fit.plan("all").check_targets is not None, possible)

    def test_a_fit_read_before_the_cameras_started_again_is_not_used(self):
        self.saved_fit()
        runtime = self.runtime
        fit = runtime.read_fit(runtime.export_calibration())
        self.assertFalse(runtime.replace_fit(fit, runtime.fit, runtime.generation - 1))
        self.assertTrue(runtime.replace_fit(fit, runtime.fit, runtime.generation))

    def test_choosing_a_pupil_by_hand_forgets_where_the_eyes_looked(self):
        self.saved_fit()
        self.gaze((0.5, 0.5))
        self.assertTrue(self.runtime.session.gaze.eyes)
        self.runtime.set_region("right_eye", 100, 100, 640, 480)
        self.assertFalse(self.runtime.session.gaze.eyes)

    def test_only_the_wearer_whose_doubt_is_not_saved_yet_waits_for_the_disk(self):
        stores = [CalibrationStore(self.new_store().path.parent, wearer=name) for name in ("one", "two")]
        quarantines = Quarantines(Mock())
        eyes = {"left_eye": ["left"], "right_eye": ["right"]}
        with patch.object(stores[0], "quarantine", side_effect=OSError("busy")):
            self.assertFalse(quarantines.add(stores[0], eyes))
        self.assertEqual([quarantines.waiting_for(store) for store in stores], [True, False])

    def test_a_doubt_that_never_reached_the_disk_is_still_there_when_the_wearer_returns(self):
        store, _ = self.saved_fit()
        with patch.object(store, "quarantine", side_effect=OSError("busy")):
            for _ in range(15):
                self.gaze((0.8, 0.5), left_target=(0.2, 0.5))
            self.controller.use_calibration_store(CalibrationStore(store.path.parent, wearer="other"))
            self.feed(33 * MS)
            self.assertFalse(self.controller.fit_suspect)
            self.controller.use_calibration_store(store)
            self.feed(33 * MS)
            self.assertTrue(self.controller.fit_suspect)
            self.assertFalse(self.controller.has_mapping)


if __name__ == "__main__":
    unittest.main()
