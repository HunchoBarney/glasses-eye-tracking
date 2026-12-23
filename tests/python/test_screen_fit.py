"""Making a screen fit, from the first dot until the gaze dot appears, and replacing or cancelling one."""
import threading
from dataclasses import replace
from unittest.mock import patch

import controller_rig as rig
from clocks import MS, STUCK_S

from eyetrack_sdk.app_controller import CommandError
from eyetrack_sdk.calibration_store import CalibrationStore
from eyetrack_sdk.camera_settings import write_json
from eyetrack_sdk.desktop import Display


class ScreenFitTests(rig.ControllerTest):
    def test_a_screen_fit_advances_by_itself_once_each_dot_was_seen(self):
        self.start_fit()
        session = self.runtime.session
        self.assertTrue(session.dots.wait_for_paint)
        self.assertIsNone(self.runtime.dot.last_valid_sample)
        self.capture_dot()
        self.assertEqual(session.dots.number[0], 1)
        self.acknowledge()
        self.feed(600 * MS)
        self.assertEqual(session.dots.number[0], 2)

    def test_calibrate_click_tolerates_one_lost_frame_after_steady_tracking(self):
        # The steadied button stays enabled through a single lost frame; the
        # click must not fail on that frame (GLAS-4 finding 6).
        self.feed(33 * MS)
        self.start_fit()
        self.command(self.controller.cancel_screen_fit)
        self.clock.ns += 33 * MS
        left = self.runtime.observations["left_eye"]
        self.runtime.observations["left_eye"] = replace(left, point=None, quality=0.0)
        self.start_fit()
        self.assertEqual(self.runtime.session.stage, "calibrate")
        self.command(self.controller.cancel_screen_fit)
        self.clock.ns += 600 * MS
        self.runtime.observations["left_eye"] = replace(left, point=None, quality=0.0)
        with self.assertRaises(CommandError):
            self.start_fit()

    def pause(self):
        self.runtime.session.pause("Both pupils need fresh, stable tracking.")
        self.controller.tick()

    def test_cancel_during_start_countdown_clears_output_and_mapping(self):
        self.start_fit()
        self.acknowledge()
        self.assertEqual(self.runtime.session.collection(self.clock.ns)["phase"], "countdown")
        self.command(self.controller.cancel_screen_fit)
        state = self.state()
        self.assertEqual(state["calibration"]["stage"], "align")
        self.assertFalse(state["output"]["enabled"])
        self.assertFalse(state["output"]["visible"])
        self.assertIsNone(self.runtime.session.target)
        self.assertFalse(self.runtime.stop_event.is_set())

    def test_marker_and_published_progress_cannot_finish_from_sample_count_alone(self):
        self.start_fit()
        self.wait_for_dot()
        self.feed(1_200 * MS)
        for _ in range(30):
            self.feed(10 * MS)
        state = self.state()["calibration"]["collection"]
        self.assertGreaterEqual(state["samples"], 12)
        self.assertEqual(state["target"], [1, 10])
        self.assertEqual(state["phase"], "capture")
        self.assertAlmostEqual(state["progress"], 0.25)
        self.assertAlmostEqual(self.marker.show.call_args.kwargs["progress"], 0.25)
        self.assertEqual(self.marker.show.call_args.kwargs["label"], "Hold")
        self.assertEqual(self.runtime.session.dots.completed, 0)
        self.assertFalse(self.state()["output"]["visible"])

    def test_accepted_feedback_and_next_point_have_consistent_published_counts(self):
        self.start_fit()
        self.capture_dot()
        state = self.state()["calibration"]["collection"]
        self.assertEqual(state["target"], [1, 10])
        self.assertEqual(state["phase"], "captured")
        self.assertEqual(state["progress"], 1)
        self.assertEqual(self.marker.show.call_args.kwargs["label"], "Captured")
        self.assertEqual(self.marker.show.call_args.kwargs["kind"], "confirmed")
        self.acknowledge()
        self.feed(600 * MS)
        state = self.state()["calibration"]["collection"]
        self.assertEqual(state["target"], [2, 10])
        self.assertEqual(state["phase"], "presenting")
        self.assertEqual(state["samples"], 0)
        self.assertEqual(self.runtime.session.dots.completed, 1)

    def test_pause_during_feedback_preserves_progress_and_never_duplicates_training(self):
        self.start_fit()
        self.capture_dot()
        self.pause()
        state = self.state()["calibration"]["collection"]
        self.assertEqual(state["phase"], "paused")
        self.assertEqual(state["progress"], 1)
        self.assertEqual(state["target"], [1, 10])
        training = list(self.runtime.session.phase.rows)
        self.feed(5_000 * MS)
        self.command(self.controller.resume_screen_fit)
        self.acknowledge()
        self.feed(600 * MS)
        self.assertEqual(self.runtime.session.dots.completed, 1)
        self.assertEqual(self.runtime.session.phase.rows, training)
        self.assertEqual(self.runtime.session.dots.number, (2, 10))

    def test_pause_mid_capture_discards_only_partial_progress_and_hides_reference(self):
        self.start_fit()
        self.finish_dot()
        self.wait_for_dot()
        self.feed(1_200 * MS)
        self.feed(300 * MS)
        self.pause()
        state = self.state()["calibration"]["collection"]
        self.assertEqual(state["phase"], "paused")
        self.assertEqual(state["target"], [2, 10])
        self.assertEqual(state["progress"], 0)
        self.assertEqual(state["samples"], 0)
        self.assertEqual(self.runtime.session.dots.completed, 1)
        self.marker.hide.assert_called()

    def test_output_stays_hidden_until_all_independent_checks_and_final_feedback_pass(self):
        self.start_fit()
        for number in range(1, 11):
            self.capture_dot()
            self.assertEqual(self.runtime.session.dots.completed, number)
            self.assertFalse(self.state()["output"]["visible"])
            self.assertIsNone(self.runtime.dot.last_valid_sample)
            self.acknowledge()
            self.feed(600 * MS - 1)
            self.assertFalse(self.state()["output"]["visible"])
            self.feed(1)
            if number < 10:
                self.assertFalse(self.state()["output"]["visible"])
        self.assertEqual(self.runtime.session.stage, "live")
        self.assertEqual(self.runtime.session.metrics["held_out_targets"], 4)
        self.assertTrue(self.state()["output"]["visible"])
        self.assertIsNotNone(self.runtime.dot.last_valid_sample)
        # Polling/controller ticks must not manufacture a newer observation
        # time: the exported sample goes stale while the on-screen dot holds.
        self.clock.ns += 100 * MS + 1
        self.controller.tick()
        self.assertFalse(self.runtime.dot.render(self.clock.now()).status.startswith("VALID"))
        self.assertTrue(self.state()["output"]["visible"])
        self.assertEqual(self.state()["output"]["dot"]["state"], "blink")
        self.dot_marker.hide.assert_called()

    def test_calibrated_dot_reaches_a_display_beyond_the_calibration_display(self):
        self.controller.update_displays((
            Display("left", -1200, 0, 1200, 700),
            Display("main", 0, 0, 1200, 700, True)))
        self.start_fit()
        dots = self.runtime.session.dots
        total = dots.number[1]
        for number in range(total):
            self.capture_dot()
            self.assertEqual(dots.completed, number + 1)
            self.acknowledge()
            self.feed(600 * MS)
        self.assertEqual(self.runtime.session.stage, "live")
        self.assertEqual(self.runtime.session.metrics["held_out_targets"], len(dots.checks))
        self.assertGreater(len(dots.train), 8)
        self.gaze((0.25, 0.5))
        # The dot confirms a saccade on its second frame (a one-frame jump
        # could be an outlier).
        self.dot_marker.present.reset_mock()
        self.gaze((0.25, 0.5))
        point = self.dot_marker.present.call_args[0][0]
        self.assertLess(point[0], 0)


class ReplacingAFitTests(rig.ControllerTest):
    """A new fit is made while a checked one exists."""

    def test_cancel_replacement_restores_checked_fit_offset_and_output_preference(self):
        store, original = self.saved_fit()
        saved = store.path.read_bytes()
        self.controller.output.enabled = False
        self.start_fit()
        self.command(self.controller.cancel_screen_fit)
        self.assertTrue(self.controller.fit.usable)
        self.assertEqual(self.runtime.session.calibration_id, original)
        self.assertFalse(self.controller.output.enabled)
        self.assertEqual(self.controller.fit.offset, (0.05, -0.02))
        self.assertEqual(store.path.read_bytes(), saved)
        self.controller.output.enabled = True
        self.controller.tick()
        self.assert_no_gaze_action()
        self.gaze((0.5, 0.5))
        self.assertIsNotNone(self.controller.gaze_pixel())

    def test_failed_replacement_keeps_reason_and_checked_fit_until_successful_retry(self):
        store, original = self.saved_fit()
        saved = store.path.read_bytes()
        self.start_fit()
        session = self.runtime.session
        for _ in range(session.dots.number[1]):
            self.capture_dot()
            if session.stage == "validate":
                session.phase.checks.dots[-1] = replace(session.phase.checks.dots[-1], miss=(0.25, 0.0))
            self.acknowledge()
            self.feed(600 * MS)
        self.assertTrue(self.controller.fit.usable)
        self.assertIn("independent check", self.controller.fit.failure)
        self.assertEqual(session.calibration_id, original)
        self.assertEqual(store.path.read_bytes(), saved)
        self.assertEqual(self.controller.fit.offset, (0.05, -0.02))
        self.assert_no_gaze_action()
        self.gaze((0.5, 0.5))
        self.assertIsNotNone(self.controller.gaze_pixel())
        self.complete_fit()
        self.assertIsNone(self.controller.fit.failure)
        self.assertNotEqual(session.calibration_id, original)
        self.assertEqual(store.load()[1]["calibration_id"], session.calibration_id)
        self.assertEqual(self.controller.fit.offset, (0.0, 0.0))
        self.assertEqual(store.offset(), (0.0, 0.0))

    def test_display_change_aborts_replacement_without_claiming_success(self):
        self.complete_fit()
        layout = self.controller.displays
        self.start_fit()
        self.controller.update_displays(())
        self.assertFalse(self.controller.fit.usable)
        self.controller.update_displays(layout)
        self.assertTrue(self.controller.fit.usable)
        self.assertIn("display", self.controller.fit.failure)
        self.start_fit()
        self.assertIsNone(self.controller.fit.failure)

    def test_replug_during_replacement_prevents_rollback(self):
        self.saved_fit()
        self.start_fit()
        self.runtime.connection_check = lambda: False
        self.command(self.controller.cancel_screen_fit)
        self.assertFalse(self.runtime.assignment_confirmed)
        self.assertFalse(self.controller.fit.usable)
        self.assert_no_gaze_action()

    def test_cancel_cannot_restore_a_different_detector_or_camera(self):
        for field, replacement in (("detector", "pure"), ("eye_mode", "fast"),
                                   ("profile", self.runtime.profile[:1]),
                                   ("assignment_confirmed", False)):
            with self.subTest(field=field):
                self.complete_fit()
                self.start_fit()
                with patch.object(self.runtime, field, replacement):
                    self.command(self.controller.cancel_screen_fit)
                    self.assertFalse(self.controller.fit.usable)

    def test_displaced_fit_does_not_restore_previous_mapping(self):
        self.saved_fit()
        self.start_fit()
        session = self.runtime.session
        for _ in range(session.phase.probe_index):
            self.finish_dot()
        first = session.phase.first
        session.phase.first = first._replace(center=tuple(value + 0.04 for value in first.center))
        self.wait_for_dot()
        self.hold_still()
        self.assertFalse(self.controller.fit.usable)
        self.assertIn("glasses moved", self.controller.fit.failure)
        layout = self.controller.displays
        self.controller.update_displays(())
        self.controller.update_displays(layout)
        self.controller.tick()
        self.assertFalse(self.controller.fit.usable)

    def test_sustained_disagreement_blocks_rollback_even_after_layout_churn(self):
        self.saved_fit()
        for _ in range(16):
            self.gaze((0.8, 0.5), left_target=(0.2, 0.5))
        self.start_fit()
        self.command(self.controller.cancel_screen_fit)
        self.assertFalse(self.controller.fit.usable)
        layout = self.controller.displays
        self.controller.update_displays(())
        self.controller.tick()
        self.controller.update_displays(layout)
        self.controller.tick()
        self.assertFalse(self.controller.fit.usable)

    def test_a_fit_that_could_not_be_written_stays_marked_until_one_is_saved(self):
        store, _ = self.saved_fit()
        self.assertTrue(self.controller.fit.saved)
        self.controller.cameras.runtime.cancel_calibration()
        with patch.object(store, "save", side_effect=OSError("disk full")):
            self.complete_fit()
        self.assertTrue(self.controller.fit.usable, "the new fit works for now")
        self.assertFalse(self.controller.fit.saved)
        self.start_fit()
        self.command(self.controller.cancel_screen_fit)
        self.assertTrue(self.controller.fit.usable)
        self.assertFalse(self.controller.fit.saved, "cancelling returns to the same unsaved fit")
        self.controller.cameras.runtime.cancel_calibration()
        self.complete_fit()
        self.assertTrue(self.controller.fit.saved)

    def unsaved_fit(self):
        """A fit that passed while the disk refused to write it."""
        store = self.new_store()
        with patch("eyetrack_sdk.calibration_store.write_json", side_effect=OSError("disk full")):
            self.complete_fit()
        self.assertTrue(self.controller.fit.usable)
        self.assertFalse(self.controller.fit.saved)
        self.assertIsNone(store.load())
        return store, self.runtime.session.calibration_id

    def test_a_fit_that_could_not_be_written_is_tried_again_with_its_adjustment(self):
        store, fit_id = self.unsaved_fit()
        self.controller.set_gaze_offset((0.05, -0.02))
        attempts, followed = [], []

        def slow_disk(path, document):
            attempts.append(self.clock.ns)
            eyes = threading.Thread(target=lambda: followed.append(self.runtime.gaze_pair()), daemon=True)
            eyes.start()
            eyes.join(STUCK_S)
            self.assertEqual(len(followed), len(attempts), "the eye threads had to wait for the disk")
            if len(attempts) == 1:
                raise OSError("still full")
            write_json(path, document)

        with patch("eyetrack_sdk.calibration_store.write_json", side_effect=slow_disk):
            for _ in range(25):
                self.clock.ns += 100 * MS
                self.controller.tick()
                self.assertEqual(self.controller.fit.saved, len(attempts) == 2)
        self.assertEqual(len(attempts), 2, "once a second until it is written, then no more")
        self.assertGreaterEqual(attempts[1] - attempts[0], 1_000 * MS)
        self.assertIn("saved now", self.state()["notice"])
        runtime, restored = self.new_session(CalibrationStore(store.path.parent))
        self.assertEqual(runtime.session.calibration_id, fit_id)
        self.assertEqual(restored.fit.offset, (0.05, -0.02))

    def test_a_new_fit_never_reaches_the_disk_with_the_adjustment_of_the_unsaved_one_before(self):
        store, _ = self.unsaved_fit()
        self.controller.set_gaze_offset((0.05, -0.02))
        written = []

        def refuse_the_second(path, document):
            written.append(document["offset"])
            if len(written) > 1:
                raise OSError("full again")
            write_json(path, document)

        self.start_fit()
        self.clock.ns += 1_000 * MS
        with patch("eyetrack_sdk.calibration_store.write_json", side_effect=refuse_the_second):
            for _ in range(self.runtime.session.dots.number[1]):
                self.finish_dot()
        self.assertEqual(written, [[0.0, 0.0]])
        self.assertEqual(store.offset(), (0.0, 0.0))

    def test_an_unsaved_fit_is_tried_once_more_when_the_cameras_close(self):
        store, fit_id = self.unsaved_fit()
        self.controller.close()
        self.assertEqual(store.load()[1]["calibration_id"], fit_id)

    def test_an_unsaved_fit_is_tried_once_more_before_another_layout_takes_over(self):
        self.new_store()
        self.controller.update_displays((replace(rig.SCREEN, width=1920, height=1080),))
        self.complete_fit()
        other_id = self.runtime.session.calibration_id
        self.controller.update_displays((rig.SCREEN,))
        with patch("eyetrack_sdk.calibration_store.write_json", side_effect=OSError("disk full")):
            self.complete_fit()
        fit_id = self.runtime.session.calibration_id
        for width, height, expected in ((1920, 1080, other_id), (1200, 700, fit_id)):
            self.controller.update_displays((replace(rig.SCREEN, width=width, height=height),))
            self.controller.tick()
            self.assertEqual(self.runtime.session.calibration_id, expected)

    def test_an_unsaved_fit_is_not_written_once_the_glasses_may_have_moved(self):
        store, _ = self.unsaved_fit()
        for _ in range(16):
            self.gaze((0.8, 0.5), left_target=(0.2, 0.5))
        self.assertTrue(self.controller.fit.suspect)
        self.clock.ns += 2_000 * MS
        self.controller.tick()
        self.controller.close()
        self.assertFalse(store.path.exists())

    def test_a_new_session_forgets_that_an_earlier_fit_was_not_saved(self):
        store, _ = self.saved_fit()
        self.controller.cameras.runtime.cancel_calibration()
        with patch.object(store, "save", side_effect=OSError("disk full")):
            self.complete_fit()
        self.controller.use_calibration_store(store)
        self.assertTrue(self.controller.fit.saved)
