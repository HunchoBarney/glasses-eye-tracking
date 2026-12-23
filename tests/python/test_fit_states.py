"""How the screen fit goes from one state to the next: looking, no fit, in use, in doubt, or following dots."""
import unittest
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

import controller_rig as rig
from clocks import MS, STUCK_S

from eyetrack_sdk.app_controller import CommandError
from eyetrack_sdk.calibration_store import CalibrationStore
from eyetrack_sdk.desktop import Display
from eyetrack_sdk.errors import Fault, FaultCode
from eyetrack_sdk.fit_screens import FitScreens

SIDE = Display("side", 0, 0, 1200, 700)
OTHER = (replace(rig.SCREEN, width=1000),)


class StateTest(rig.ControllerTest):
    @property
    def fit(self):
        return self.controller.fit

    def warn(self):
        """Tracking notices that the glasses may have moved. The app has not heard of it yet."""
        self.runtime.session.fit_warning_pending = True

    def doubt(self):
        for _ in range(15):
            self.gaze((0.8, 0.5), left_target=(0.2, 0.5))
        self.assertTrue(self.fit.suspect)

    def fail_dot(self):
        """The glasses move far, so the check of a saved fit fails on this dot."""
        self.slip = .045
        self.wait_for_dot()
        self.hold_still()
        self.slip = 0
        self.assertEqual(self.runtime.session.stage, "failed")

    def give_up_dots(self):
        """The session starts over by itself, and the app has not heard of it yet."""
        self.runtime.session.reset("Input clock moved backwards. Start a new calibration.")

    @contextmanager
    def app_held_up(self):
        with patch.object(self.controller, "tick"):
            yield

    def pass_while_held_up(self, scope="all"):
        """The last check passes, and the app has not had a frame since."""
        self.start_fit(scope)
        for _ in range(self.runtime.session.dots.number[1] - 1):
            self.finish_dot()
        self.capture_dot()
        self.acknowledge()
        with self.app_held_up():
            self.feed(600 * MS)
        self.assertEqual(self.runtime.session.stage, "live")

    @contextmanager
    def disk_full(self):
        with patch("eyetrack_sdk.calibration_store.write_json", side_effect=OSError("disk full")):
            yield

    def away_and_back(self):
        layout = self.controller.displays
        self.controller.update_displays(())
        self.controller.tick()
        self.controller.update_displays(layout)
        self.controller.tick()


class InUseTests(StateTest):
    def test_a_fit_counts_from_its_last_check_and_is_saved_even_if_the_screens_change_at_once(self):
        store = self.new_store()
        self.pass_while_held_up()
        fit_id = self.runtime.session.calibration_id
        self.assertTrue(self.fit.usable, "setup asks before the next frame of the app")
        self.controller.update_displays(())
        self.controller.update_displays((rig.SCREEN,))
        self.assertTrue(self.fit.usable)
        self.assertEqual(self.runtime.session.calibration_id, fit_id)
        self.assertEqual(store.load()[1]["calibration_id"], fit_id)

    def test_a_fit_stops_counting_the_moment_the_session_loses_or_doubts_it(self):
        for event in (self.give_up_dots, self.warn):
            self.complete_fit()
            self.assertTrue(self.fit.usable)
            event()
            self.assertFalse(self.fit.usable)
            self.runtime.session.fit_warning_pending = False
            self.runtime.cancel_calibration()

    def test_a_fit_whose_numbers_cannot_be_read_yet_is_taken_over_a_frame_later(self):
        store = self.new_store()
        self.pass_while_held_up()
        with patch.object(self.runtime, "export_calibration", return_value=None):
            self.controller.tick()
        self.assertIsNone(store.load())
        self.controller.tick()
        self.assertTrue(self.fit.usable)
        self.assertIsNotNone(store.load())

    def test_a_replaced_or_lost_fit_never_comes_back(self):
        self.complete_fit()
        self.complete_fit()
        self.give_up_dots()
        self.start_fit()
        self.command(self.controller.cancel_screen_fit)
        self.assertFalse(self.fit.usable)
        self.away_and_back()
        self.assertFalse(self.fit.usable)

    def test_saved_fits_stay_gone_after_the_cameras_started_over(self):
        self.saved_fit()
        self.runtime.reset("Camera stream changed.")
        self.away_and_back()
        self.assertFalse(self.fit.usable)

    def test_an_unsaved_fit_that_is_doubted_when_the_disk_is_due_is_not_written(self):
        store = self.new_store()
        with self.disk_full():
            self.complete_fit()
        self.warn()
        self.clock.ns += 2_000 * MS
        self.controller.tick()
        self.assertFalse(store.path.exists())

    def test_gaze_from_before_a_change_of_fits_does_not_steer_the_dot(self):
        self.controller.update_displays((rig.SCREEN, SIDE))
        self.new_store()
        self.complete_fit("main")
        both = 2 * rig.SCREEN.width - 1
        self.look_at_dot = lambda target: (target[0] * both / (rig.SCREEN.width - 1), target[1])
        self.complete_fit("all")
        self.gaze((0.5, 0.5))
        output = self.controller.output
        self.assertTrue(output.presenter.has_point)
        self.controller.use_saved_fit("main")
        self.assertFalse(output.presenter.has_point)


class InDoubtTests(StateTest):
    def test_the_dot_waits_where_it_was_and_a_second_doubt_changes_nothing(self):
        self.main_screen_fit()
        for _ in range(4):
            self.gaze((0.3, 0.4))
        place = self.controller.output.dot.shown.pixel
        self.warn()
        self.fit.take_warning()
        self.assertIsNone(self.controller.output.dot.shown)
        self.assertEqual(self.fit.waiting_point(), place)
        self.start_fit("main", check=True)
        self.fail_dot()
        self.assertTrue(self.fit.needs_full)
        self.warn()
        self.controller.tick()
        self.assertTrue(self.fit.needs_full)
        self.assertEqual(self.fit.waiting_point(), place)

    def test_new_dots_that_pass_end_the_doubt_only_in_the_apps_next_frame(self):
        self.main_screen_fit()
        self.doubt()
        self.start_fit("main")
        self.assertTrue(self.fit.suspect)
        for _ in range(4):
            self.finish_dot()
        self.capture_dot()
        self.acknowledge()
        with self.app_held_up():
            self.feed(600 * MS)
        self.assertEqual(self.runtime.session.stage, "live")
        self.assertFalse(self.fit.usable)
        self.controller.tick()
        self.assertTrue(self.fit.usable)
        self.assertFalse(self.fit.suspect)

    def test_cancelled_dots_leave_the_waiting_dot_on_the_screen(self):
        self.main_screen_fit()
        self.doubt()
        for give_up in (False, True):
            self.start_fit("main")
            if give_up:
                self.give_up_dots()
                self.controller.start_screen_fit("main")
                self.assertTrue(self.fit.suspect)
            self.command(self.controller.cancel_screen_fit)
            self.assertTrue(self.fit.suspect)
            self.assertTrue(self.state()["output"]["visible"])
            self.assertEqual(self.dot()["state"], "lost")

    def test_a_new_fit_that_fails_does_not_rule_out_a_short_check_later(self):
        self.main_screen_fit()
        self.doubt()
        self.start_fit("main")
        self.slip = 12 / 319
        self.finish_dot()
        self.assertEqual(self.runtime.session.dots.number, (2, 10), "the saved fit missed, so a new one is made")
        for _ in range(self.runtime.session.phase.probe_index - 1):
            self.finish_dot()
        self.slip = 0
        self.wait_for_dot()
        self.hold_still()
        self.assertEqual(self.runtime.session.stage, "failed")
        self.assertTrue(self.fit.suspect)
        self.assertFalse(self.fit.needs_full)

    def test_a_doubt_reaches_the_disk_when_the_cameras_close_and_outlasts_them(self):
        store = self.main_screen_fit()
        self.warn()
        self.controller.close()
        self.assertIsNone(store.load())
        self.assertTrue(self.fit.suspect)
        self.assertIsNone(self.fit.plan("main").check_targets, "nothing can be checked without cameras")

    def test_a_new_fit_is_not_saved_before_the_old_ones_are_marked(self):
        store = self.main_screen_fit()
        with patch.object(store, "quarantine", side_effect=OSError("busy")):
            self.doubt()
            contents = store.path.read_bytes()
            self.start_fit("main")
            for _ in range(5):
                self.finish_dot()
            self.assertTrue(self.fit.usable)
            self.assertFalse(self.fit.saved)
            self.assertEqual(store.path.read_bytes(), contents)
        self.clock.ns += 2_000 * MS
        self.controller.tick()
        self.assertTrue(self.fit.saved)

    def test_a_doubted_fit_for_several_screens_keeps_its_choice_and_needs_every_dot(self):
        self.controller.update_displays((rig.SCREEN, SIDE))
        store = self.new_store()
        self.complete_fit()
        store.quarantine(store.load()[0]["eyes"])
        self.runtime, self.controller = self.new_session(CalibrationStore(store.path.parent),
                                                         displays=(rig.SCREEN, SIDE))
        self.assertTrue(self.fit.suspect)
        self.assertEqual(self.fit.scope, "all")
        self.assertIsNone(self.fit.plan("all").check_targets)


class FollowingDotsTests(StateTest):
    def test_a_check_is_refused_before_any_dot_is_shown_when_there_is_no_fit(self):
        run = self.runtime.session.run_id
        with self.assertRaisesRegex(CommandError, "No matching saved fit"):
            self.start_fit("main", check=True)
        self.assertEqual(self.runtime.session.run_id, run)

    def test_a_check_that_cannot_be_short_after_all_leaves_the_fit_in_use(self):
        self.main_screen_fit()
        with patch.object(self.runtime.session, "compare_previous", return_value=False):
            with self.assertRaisesRegex(CommandError, "Start again"):
                self.start_fit("main", check=True)
        self.assertTrue(self.fit.usable)
        self.assertFalse(self.fit.running)

    def test_cancelling_shows_the_dot_of_the_earlier_fit_again(self):
        self.complete_fit()
        self.start_fit()
        self.command(self.controller.cancel_screen_fit)
        self.assertTrue(self.controller.output.enabled)
        self.gaze((0.5, 0.5))
        self.assertTrue(self.state()["output"]["visible"])

    def test_dots_on_other_screens_do_not_cost_the_fit_that_waits_for_its_own(self):
        self.complete_fit()
        fit_id = self.runtime.session.calibration_id
        self.controller.update_displays(OTHER)
        self.controller.tick()
        self.start_fit()
        self.command(self.controller.cancel_screen_fit)
        self.assertFalse(self.fit.usable)
        self.controller.update_displays((rig.SCREEN,))
        self.assertTrue(self.fit.usable)
        self.assertEqual(self.runtime.session.calibration_id, fit_id)

    def test_the_earlier_fit_stays_away_when_the_cameras_fail_during_the_dots(self):
        def fault():
            self.runtime.fault = Fault(FaultCode.CAMERA_FAILED, "The camera stopped.")

        def disconnect():
            self.controller.cameras.state = "error"

        for fail in (fault, disconnect):
            with self.subTest(fail.__name__):
                self.runtime, self.controller = self.new_session()
                self.feed(33 * MS)
                self.complete_fit()
                self.start_fit()
                fail()
                self.fit.cancel()
                self.assertEqual(self.runtime.session.stage, "align")

    def test_a_failure_is_told_once(self):
        self.start_fit()
        self.slip = 0
        for _ in range(self.runtime.session.phase.probe_index):
            self.finish_dot()
        self.slip = .045
        self.wait_for_dot()
        self.hold_still()
        self.assertIn("glasses moved", self.fit.failure)
        self.assertFalse(self.fit.follow())

    def test_a_doubt_that_comes_while_the_plugs_are_checked_stops_the_return_of_the_earlier_fit(self):
        self.complete_fit()
        self.start_fit()

        def plugs_unchanged():
            self.warn()
            return True

        self.runtime.connection_check = plugs_unchanged
        self.controller.cancel_screen_fit()
        self.assertEqual(self.runtime.session.stage, "align")
        self.controller.tick()
        self.assertTrue(self.fit.suspect)
        self.assertFalse(self.fit.usable)


class LookingTests(StateTest):
    def busy_session(self):
        """The wearer has a saved fit, but another program holds the file while the cameras start."""
        store, fit_id = self.saved_fit()
        with (patch("pathlib.Path.open", side_effect=PermissionError("busy")),
              self.assertLogs("eyetrack_sdk.screen_fit", "WARNING")):
            self.runtime, self.controller = self.new_session(CalibrationStore(store.path.parent))
            self.feed(33 * MS)
            self.start_fit()
        return fit_id

    def test_dots_that_end_go_back_to_looking_for_a_fit_that_was_never_read(self):
        def cancel():
            self.command(self.controller.cancel_screen_fit)

        def fail():
            session = self.runtime.session
            session._fail(session.phase, "The dots failed.")
            self.controller.tick()
            self.controller.tick()
            self.assertFalse(self.fit.usable, "the reason stays until the wearer goes on")
            self.start_fit()
            cancel()

        def give_up():
            self.give_up_dots()
            self.controller.tick()

        for end in (cancel, fail, give_up):
            with self.subTest(end.__name__):
                fit_id = self.busy_session()
                end()
                self.assertTrue(self.fit.usable)
                self.assertEqual(self.runtime.session.calibration_id, fit_id)

    def test_the_file_is_read_once_for_each_session_and_layout(self):
        store = self.new_store()
        self.runtime, self.controller = self.new_session(store)
        with patch.object(store, "select", wraps=store.select) as select:
            for _ in range(3):
                self.controller.tick()
            select.assert_not_called()
            self.controller.update_displays(OTHER)
            for _ in range(3):
                self.controller.tick()
            select.assert_called_once()

    def test_a_saved_fit_waits_for_cameras_that_work_and_are_still_on_the_same_plugs(self):
        store, _ = self.saved_fit()
        for unchanged in (True, False):
            self.runtime, self.controller = self.new_session(store, confirmed=False)
            self.runtime.connection_check = lambda unchanged=unchanged: unchanged
            self.runtime.assignment_confirmed, self.runtime.ready = True, False
            self.controller.tick()
            self.assertFalse(self.fit.usable)
            self.runtime.ready = True
            self.controller.tick()
            self.assertEqual(self.fit.usable, unchanged)

    def test_cameras_that_start_again_and_another_wearer_begin_with_nothing_known(self):
        store = self.new_store()
        self.controller.update_displays((rig.SCREEN, SIDE))
        self.complete_fit()
        fit_id = self.runtime.session.calibration_id
        self.start_fit()
        self.command(self.controller.cancel_screen_fit)
        self.assertEqual((self.fit.scope, self.fit.failure), ("all", "Screen fit cancelled."))
        self.controller.use_calibration_store(CalibrationStore(store.path.parent, wearer="other"))
        self.assertEqual((self.fit.scope, self.fit.failure), ("main", None))
        self.controller.use_calibration_store(store)
        self.controller.tick()
        runtime = self.new_runtime()
        self.controller.cameras.runtime_factory = lambda: runtime
        self.controller.stop(restart=True)
        self.controller.cameras.closing.join(STUCK_S)
        self.controller.tick()
        self.controller.tick()
        self.assertIs(self.controller.cameras.runtime, runtime)
        self.assertTrue(self.fit.usable)
        self.assertEqual(runtime.session.calibration_id, fit_id)


class OtherScreensTests(StateTest):
    def test_a_newer_fit_the_disk_refused_comes_back_before_an_older_saved_one(self):
        for displays, scope in (((rig.SCREEN,), "main"), ((rig.SCREEN, SIDE), "all")):
            with self.subTest(scope):
                self.new_store()
                self.controller.update_displays(displays)
                self.complete_fit()
                with self.disk_full():
                    self.complete_fit(scope)
                    newer = self.runtime.session.calibration_id
                    self.away_and_back()
                    self.assertEqual(self.runtime.session.calibration_id, newer)
                    self.assertFalse(self.fit.saved)

    def test_a_doubt_that_comes_with_new_screens_is_on_disk_at_once(self):
        store = self.main_screen_fit()
        self.assertIsNotNone(store.load())
        self.warn()
        self.controller.update_displays(OTHER)
        self.assertIsNone(store.load())

    def test_a_fit_that_waits_for_its_screens_does_not_come_back_for_another_wearer(self):
        store = self.main_screen_fit()
        self.controller.update_displays(OTHER)
        self.controller.use_calibration_store(CalibrationStore(store.path.parent, wearer="other"))
        self.controller.update_displays((rig.SCREEN,))
        self.controller.tick()
        self.assertFalse(self.fit.usable)

    def test_a_choice_of_screens_ends_with_them(self):
        self.controller.update_displays((rig.SCREEN, SIDE))
        self.start_fit("all")
        self.command(self.controller.cancel_screen_fit)
        self.assertEqual(self.fit.scope, "all")
        self.controller.update_displays((SIDE, rig.SCREEN))
        self.assertEqual(self.fit.scope, "main")

    def test_a_fit_is_named_after_the_screens_and_monitors_of_now(self):
        mapping = {"calibration_id": 1, "monitors": {"old name": "GSM5B08"}}
        for monitor, expected in (("", None), ("DEL4141", {rig.SCREEN.identity: "DEL4141"})):
            screens = FitScreens((replace(rig.SCREEN, monitor=monitor),))
            fit = screens.name_fit(self.runtime, "main", mapping, (0.0, 0.0))
            self.assertEqual(fit.mapping.get("monitors"), expected)
            self.assertEqual(fit.fingerprint["displays"][0]["identity"], rig.SCREEN.identity)
        self.assertIn("old name", mapping["monitors"], "the caller's own record stays as it was")


if __name__ == "__main__":
    unittest.main()
