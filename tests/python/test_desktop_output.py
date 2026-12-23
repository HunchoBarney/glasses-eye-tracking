"""The live gaze dot: how it looks, when it may move the pointer, and what happens when it cannot be drawn."""
import math
from types import SimpleNamespace
from unittest.mock import Mock, patch

import controller_rig as rig
from clocks import MS, STUCK_S

from eyetrack_sdk import CameraConfig, Orientation, PixelFormat
from eyetrack_sdk.app_controller import CommandError
from eyetrack_sdk.desktop import Display
from eyetrack_sdk.desktop_dot import DesktopDot
from eyetrack_sdk.errors import Fault, FaultCode
from eyetrack_sdk.experimental import EyeFeature
from eyetrack_sdk.runtime import TrackingRuntime
from eyetrack_sdk.samples import SourceKind


class LiveDotTests(rig.ControllerTest):
    def test_dot_holds_through_a_blink_then_shows_lost_and_never_hides(self):
        self.complete_fit()
        for _ in range(10):
            self.gaze((0.5, 0.5))
        point = self.dot_marker.present.call_args[0][0]
        for after_ms, state in ((150, "blink"), (1_000, "lost"), (60_000, "lost")):
            self.clock.ns += after_ms * MS
            self.dot_marker.present.reset_mock()
            self.controller.tick()
            self.assertFalse(self.runtime.dot.render(self.clock.now()).status.startswith("VALID"))
            arguments = self.dot_marker.present.call_args
            self.assertEqual((arguments[0][0], arguments[1]["state"]), (point, state))
            self.assertEqual(arguments[1]["opacity"], 1.0)
            self.assertTrue(self.state()["output"]["visible"])
        self.assertEqual(arguments[1]["halo_px"], 160)

    def test_dot_parks_only_when_the_glasses_are_off_and_returns_at_once(self):
        self.complete_fit()
        for _ in range(5):
            self.gaze((0.5, 0.5))
        self.runtime.glasses_off = Mock(return_value=True)
        self.clock.ns += 2_500 * MS
        self.controller.tick()
        self.assertEqual(self.dot()["state"], "parked")
        self.clock.ns += 400 * MS
        self.dot_marker.hide.reset_mock()
        self.controller.tick()
        self.dot_marker.hide.assert_called()
        self.assertFalse(self.state()["output"]["visible"])
        self.runtime.glasses_off = Mock(return_value=False)
        self.dot_marker.present.reset_mock()
        self.gaze((0.2, 0.7))
        arguments = self.dot_marker.present.call_args
        self.assertEqual((arguments[1]["state"], arguments[1]["opacity"]), ("tracking", 1.0))
        self.assertLess(arguments[0][0][0], -1200 + 0.3 * 1200)

    def test_disagreeing_eyes_keep_the_dot_with_a_wider_halo(self):
        self.complete_fit()
        for _ in range(20):
            self.gaze((0.7, 0.5), left_target=(0.3, 0.5))
        self.assertTrue(self.runtime.dot.render(self.clock.now()).status.endswith("LOW_CONFIDENCE"))
        arguments = self.dot_marker.present.call_args
        self.assertEqual(arguments[1]["state"], "uncertain")
        self.assertGreater(arguments[1]["halo_px"], self.controller.output.presenter.base_error_px)

    def test_off_screen_gaze_parks_at_the_edge_faded_with_a_pointer(self):
        self.complete_fit()
        self.gaze((0.5, 0.5))
        self.gaze((1.05, 0.5))
        self.gaze((1.05, 0.5))
        arguments = self.dot_marker.present.call_args
        self.assertEqual(arguments[0][0][0], -1 - DesktopDot.EDGE_INSET)
        self.assertIsNone(arguments[1]["edge"])
        for _ in range(10):
            self.gaze((1.05, 0.5))
        arguments = self.dot_marker.present.call_args
        self.assertAlmostEqual(arguments[1]["edge"], 0.0)
        self.assertEqual(arguments[1]["opacity"], DesktopDot.OFFSCREEN_OPACITY)
        self.assertTrue(self.dot()["edge"])
        self.gaze((0.5, 0.5))
        self.gaze((0.5, 0.5))
        self.assertIsNone(self.dot_marker.present.call_args[1]["edge"])

    def test_camera_failure_keeps_the_dot_in_an_error_look(self):
        self.complete_fit()
        for _ in range(5):
            self.gaze((0.5, 0.5))
        point = self.dot_marker.present.call_args[0][0]
        self.runtime.fault = Fault(
            FaultCode.CAMERA_DISCONNECTED,
            "Eye cameras were unplugged or changed. Reconnect and confirm the eye sides.")
        self.dot_marker.hide.reset_mock()
        self.controller.tick()
        self.assertEqual(self.controller.cameras.state, "error")
        arguments = self.dot_marker.present.call_args
        self.assertEqual((arguments[0][0], arguments[1]["state"]), (point, "error"))
        self.dot_marker.hide.assert_not_called()
        self.assertIn("unplugged", self.dot()["message"])

    def test_stale_eye_streams_show_the_error_look(self):
        self.complete_fit()
        for _ in range(5):
            self.gaze((0.5, 0.5))
        self.runtime.stream_fault = Mock(return_value=Fault(
            FaultCode.STREAM_STALE, "The eye cameras stopped sending images."))
        self.clock.ns += 600 * MS
        self.controller.tick()
        self.assertEqual(self.dot_marker.present.call_args[1]["state"], "error")
        self.assertTrue(self.state()["output"]["visible"])
        self.assertEqual(self.state()["fault"], {
            "code": "stream_stale", "message": "The eye cameras stopped sending images."})

    def test_new_pupil_lock_keeps_a_checked_mapping(self):
        self.complete_fit()
        calibration_id = self.runtime.session.calibration_id
        self.runtime.set_region("left_eye", 100, 80, 640, 480)
        self.assertEqual(self.runtime.session.stage, "live")
        self.assertEqual(self.runtime.session.calibration_id, calibration_id)

    def test_realigning_restarts_a_failed_preview_and_refuses_another_fit(self):
        self.saved_fit()
        self.runtime.profile += (CameraConfig("world", "test-scene", Orientation.IDENTITY),)
        self.gaze((0.5, 0.5))
        self.assertIsNone(self.controller.preview.check_again(), "no preview is running")
        with patch("eyetrack_sdk.head_motion.HeadMotion.start") as start:
            motion = self.controller.preview.start()
            self.assertIsNone(self.controller.preview.check_again(), "it is still aligning")
            motion.registering = False
            self.assertIs(self.controller.preview.check_again(), motion)
            self.assertTrue(motion.registering)

            motion.error, motion.thread = "Scene camera unavailable.", Mock()
            with self.assertRaisesRegex(CommandError, "closing"):
                self.controller.preview.check_again()
            motion.thread.is_alive.return_value = False
            replacement = self.controller.preview.check_again()
            self.assertIsNot(replacement, motion)
            self.assertIs(self.runtime.scene_worker, replacement)
            self.assertIs(self.runtime.session.motion, replacement)
            self.assertEqual(start.call_count, 2)

            replacement.registering = False
            self.runtime.session.phase.calibration_id += 1
            self.assertIsNone(self.controller.preview.check_again(), "another fit needs its own preview")


class PointerTests(rig.ControllerTest):
    """Only a current look from eyes that agree may move the pointer or the offset."""

    def test_held_blink_disagreement_and_stale_input_are_never_actionable(self):
        self.complete_fit()
        self.gaze((0.5, 0.5))
        self.assertIsNotNone(self.controller.gaze_pixel())
        self.clock.ns += 80 * MS
        self.controller.tick()
        self.assertEqual(self.dot()["state"], "blink")
        self.assert_no_gaze_action()
        self.gaze((0.8, 0.5), left_target=(0.2, 0.5))
        self.assertEqual(self.dot()["state"], "uncertain")
        self.assert_no_gaze_action()
        self.gaze((0.5, 0.5))
        self.clock.ns += 101 * MS
        self.assert_no_gaze_action()
        self.gaze((0.5, 0.5))
        self.runtime.dot.submit(self.runtime.session.estimate((None, None), self.clock.now()))
        self.controller.tick()
        self.assertTrue(self.state()["output"]["visible"])
        self.assert_no_gaze_action()

    def test_edge_inset_is_only_visual_and_offset_cannot_push_actions_offscreen(self):
        self.complete_fit()
        for _ in range(4):
            self.gaze((0.998, 0.5))
        self.assertEqual(self.dot_marker.present.call_args.args[0][0], -17)
        self.assertEqual(self.controller.gaze_pixel()[0], -3)
        self.gaze((1.001, 0.5))
        self.assertIsNotNone(self.runtime.dot.render(self.clock.now()).point)
        self.assert_no_gaze_action()
        self.controller.fit.offset = (0.03, 0)
        for _ in range(4):
            self.gaze((0.993, 0.5))
            self.assert_no_gaze_action()
        self.assertTrue(self.state()["output"]["visible"])

    def test_monitor_gaps_block_gaze_and_pointer_even_while_the_dot_is_visible(self):
        self.controller.update_displays(self.controller.displays + (Display("right", 400, -300, 1000, 1200),))
        self.complete_fit()
        for _ in range(4):
            self.gaze((0.4, 0.5))
        self.assertIsNotNone(self.controller.gaze_pixel())
        with self.assertRaises(CommandError):
            self.controller.fix_offset((200, 300))
        for _ in range(4):
            self.gaze((0.54, 0.5))
            self.assert_no_gaze_action()
        self.assertTrue(self.state()["output"]["visible"])

    def test_offset_cannot_be_set_from_an_unconfirmed_jump(self):
        self.complete_fit()
        self.gaze((0.5, 0.5))
        self.gaze((0.5, 0.5))
        self.gaze((0.7, 0.5))
        with self.assertRaises(CommandError):
            self.controller.fix_offset((-360, 350))
        self.gaze((0.7, 0.5))
        self.controller.fix_offset((-360, 350))
        self.assert_no_gaze_action()

    def test_setting_an_offset_waits_for_new_gaze_before_pointer_actions(self):
        self.complete_fit()
        self.gaze((0.5, 0.5))
        before = self.controller.gaze_pixel()
        self.controller.set_gaze_offset((0.1, 0.0))
        self.assertIsNone(self.controller.gaze_pixel())
        self.gaze((0.5, 0.5))
        self.assertAlmostEqual(self.controller.gaze_pixel()[0] - before[0], 0.1 * 1199, delta=1)

    def test_final_reference_and_first_frame_of_a_jump_are_not_pointer_targets(self):
        self.complete_fit()
        self.assertTrue(self.state()["output"]["visible"])
        self.assert_no_gaze_action()
        self.gaze((0.5, 0.5))
        self.assertLess(math.dist(self.controller.gaze_pixel(), (-600.5, 349.5)), 1)
        with patch.object(self.controller, "tick"):
            self.gaze((0.8, 0.5))
        self.assert_no_gaze_action()
        self.controller.tick()
        self.assert_no_gaze_action()
        self.gaze((0.8, 0.5))
        self.assertLess(math.dist(self.controller.gaze_pixel(), (-240.8, 349.5)), 1)

    def test_replay_has_no_pointer_authority(self):
        self.complete_fit()
        self.gaze((0.5, 0.5))
        with patch.object(self.runtime.session, "source_kind", SourceKind.REPLAY):
            self.assert_no_gaze_action()

    def test_actions_expire_immediately_when_switching_wearer_or_stopping(self):
        self.complete_fit()
        self.gaze((0.5, 0.5))
        self.assertIsNotNone(self.controller.gaze_pixel())
        self.controller.use_calibration_store(None)
        self.assert_no_gaze_action()
        self.assertFalse(self.state()["output"]["visible"])
        self.feed(33 * MS)
        self.complete_fit()
        self.gaze((0.5, 0.5))
        self.assertIsNotNone(self.controller.gaze_pixel())
        self.controller.stop()
        self.assert_no_gaze_action()

    def test_camera_retry_holds_only_the_error_dot_not_an_actionable_position(self):
        self.complete_fit()
        self.gaze((0.5, 0.5))
        point = self.controller.gaze_pixel()
        self.assertIsNotNone(point)
        self.runtime.fault = Fault(FaultCode.CAMERA_DISCONNECTED, "camera unplugged")
        self.controller.tick()
        replacement = TrackingRuntime(self.sdk, self.runtime.profile)
        replacement.start = Mock()
        self.controller.cameras.runtime_factory = lambda: replacement
        self.dot_marker.hide.reset_mock()
        self.controller.stop(restart=True)
        self.assert_no_gaze_action()
        self.controller.cameras.closing.join(STUCK_S)
        self.controller.tick()
        self.assertIs(self.controller.cameras.runtime, replacement)
        self.assert_no_gaze_action()
        self.dot_marker.hide.assert_not_called()
        self.assertEqual(self.dot_marker.present.call_args[0][0], point)
        self.assertEqual(self.dot()["state"], "error")
        self.controller.stop()
        self.dot_marker.hide.assert_called()

    def test_correcting_a_pupil_keeps_the_mapping_but_requires_new_input(self):
        self.complete_fit()
        self.gaze((0.5, 0.5))
        self.assertIsNotNone(self.controller.gaze_pixel())
        frame = SimpleNamespace(data=bytes(18), row_stride=9, metadata=SimpleNamespace(
            sequence=1, width=3, height=2, pixel_format=PixelFormat.BGR24, received_time=self.clock.now()))
        self.runtime.previews["right_eye"] = (
            frame, EyeFeature.missing(), Orientation.IDENTITY, (0, 0, 3, 2), "lost", None)
        view = self.controller.cameras.eye_views.get("right_eye")
        self.command(self.controller.select_pupil, role=view.role, generation=view.generation, sequence=view.sequence,
                     x=1, y=1)
        self.assertTrue(self.controller.fit.usable)
        self.assert_no_gaze_action()
        self.gaze((0.5, 0.5))
        self.assertIsNotNone(self.controller.gaze_pixel())


class FailedDrawingTests(rig.ControllerTest):
    """Windows refuses to draw the dot. An old dot must never look live."""

    def test_one_failed_drawing_keeps_the_fit_and_the_next_frame_shows_the_dot(self):
        self.complete_fit()
        self.gaze((0.5, 0.5))
        self.dot_marker.present.side_effect = RuntimeError("one-off paint failure")
        with self.assertLogs("eyetrack_sdk.desktop_output", "ERROR"):
            self.gaze((0.5, 0.5))
        self.assertTrue(self.controller.fit.usable)
        self.assert_no_gaze_action()
        state = self.state()
        self.assertFalse(state["output"]["visible"])
        self.assertEqual(state["fault"], {"code": "display_failed", "message": "one-off paint failure"})

        self.dot_marker.present.side_effect = None
        self.gaze((0.5, 0.5))
        state = self.state()
        self.assertTrue(state["output"]["visible"])
        self.assertIsNone(state["fault"])
        self.assertIsNotNone(self.controller.gaze_pixel())

    def test_a_lasting_drawing_failure_is_logged_once_and_never_drops_the_fit(self):
        self.complete_fit()
        self.dot_marker.present.side_effect = RuntimeError("no surface")
        with self.assertLogs("eyetrack_sdk.desktop_output", "ERROR") as logs:
            for _ in range(20):
                self.gaze((0.5, 0.5))
        self.assertEqual(len(logs.records), 1)
        self.assertTrue(self.controller.fit.usable)
        self.assertEqual(self.state()["fault"]["code"], "display_failed")

    def fail_drawing(self, *states):
        def present(point, *, state, **look):
            if state in states:
                raise RuntimeError("no surface")
        self.dot_marker.present.side_effect = present

    def test_a_dot_that_cannot_be_moved_turns_grey_instead_of_looking_live(self):
        self.complete_fit()
        self.gaze((0.5, 0.5))
        shown = self.dot_marker.present.call_args.args[0]
        self.fail_drawing("tracking")
        self.dot_marker.hide.reset_mock()
        with self.assertLogs("eyetrack_sdk.desktop_output", "ERROR") as logs:
            for frame in range(20):
                self.gaze((0.7, 0.5))
                with self.subTest(failed_frames=frame + 1):
                    last = self.dot_marker.present.call_args
                    self.assertEqual((last.args[0], last.kwargs["state"]), (shown, "error"))
                    self.assertEqual(self.dot()["state"], "error")
                    self.assert_no_gaze_action()
        self.assertEqual(len(logs.records), 1)
        self.dot_marker.hide.assert_not_called()
        self.assertTrue(self.controller.fit.usable)

        self.dot_marker.present.side_effect = None
        self.gaze((0.7, 0.5))
        self.assertEqual(self.dot()["state"], "tracking")
        self.assertIsNone(self.state()["fault"])

    def test_a_dot_that_cannot_be_drawn_at_all_is_hidden_at_once(self):
        self.complete_fit()
        self.gaze((0.5, 0.5))
        self.fail_drawing("tracking", "error")
        self.dot_marker.hide.reset_mock()
        with self.assertLogs("eyetrack_sdk.desktop_output", "ERROR") as logs:
            for frame in range(20):
                self.gaze((0.5, 0.5))
                with self.subTest(failed_frames=frame + 1):
                    self.dot_marker.hide.assert_called_once_with()
                    self.assertFalse(self.state()["output"]["visible"])
        self.assertEqual(len(logs.records), 1)
        self.assertTrue(self.controller.fit.usable)

        self.dot_marker.present.side_effect = None
        self.gaze((0.5, 0.5))
        self.assertEqual(self.dot()["state"], "tracking")
        self.assertIsNotNone(self.controller.gaze_pixel())

    def test_a_failed_drawing_never_brings_back_a_hidden_dot(self):
        self.complete_fit()
        self.gaze((0.5, 0.5))
        self.controller.output.enabled = False
        self.controller.tick()
        self.dot_marker.present.reset_mock()
        self.dot_marker.hide.side_effect = RuntimeError("no surface")
        with self.assertLogs("eyetrack_sdk.desktop_output", "ERROR"):
            for _ in range(20):
                self.gaze((0.5, 0.5))
        self.dot_marker.present.assert_not_called()
        self.dot_marker.hide.side_effect = None

    def test_a_failed_drawing_of_the_error_dot_is_tried_again(self):
        self.complete_fit()
        self.gaze((0.5, 0.5))
        self.runtime.fault = Fault(FaultCode.CAMERA_DISCONNECTED, "camera unplugged")
        self.dot_marker.present.side_effect = RuntimeError("one-off paint failure")
        with self.assertLogs("eyetrack_sdk.desktop_output", "ERROR"):
            self.controller.tick()
        self.assertEqual(self.state()["fault"]["code"], "camera_disconnected")
        self.dot_marker.present.side_effect = None
        self.controller.tick()
        self.assertEqual(self.dot()["state"], "error")
        self.assertTrue(self.state()["output"]["visible"])

    def test_a_failed_drawing_of_the_reconnecting_dot_is_tried_again(self):
        self.complete_fit()
        self.gaze((0.5, 0.5))
        self.runtime.fault = Fault(FaultCode.CAMERA_DISCONNECTED, "camera unplugged")
        self.controller.tick()
        replacement = TrackingRuntime(self.sdk, self.runtime.profile)
        replacement.start = Mock()
        self.controller.cameras.runtime_factory = lambda: replacement
        self.controller.stop(restart=True)
        self.controller.cameras.closing.join(STUCK_S)
        self.dot_marker.present.side_effect = RuntimeError("one-off paint failure")
        with self.assertLogs("eyetrack_sdk.desktop_output", "ERROR"):
            self.controller.tick()
        self.dot_marker.present.side_effect = None
        self.controller.tick()
        self.assertEqual(self.dot()["state"], "error")
        self.assertTrue(self.state()["output"]["visible"])
