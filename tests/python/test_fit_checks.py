"""Checking a saved fit again, and never trusting one after the glasses moved or the eyes disagreed."""
import json
from unittest.mock import patch

import controller_rig as rig
from clocks import MS
from synthetic_eyes import eyes_looking_at

from eyetrack_sdk.app_controller import CommandError
from eyetrack_sdk.calibration_store import CalibrationStore
from eyetrack_sdk.camera_settings import write_json
from eyetrack_sdk.samples import SourceKind


class RecheckTests(rig.ControllerTest):
    def test_requested_check_learns_only_center_translation_and_persists_after_four_outer_checks(self):
        store = self.main_screen_fit()
        original = store.load()[1]
        self.assertIsNone(self.controller.fit.plan("main").check_targets)
        plan = self.controller.fit.plan("main", check=True)
        self.assertEqual((plan.targets, plan.check_targets), (10, 5))
        self.assertLess(plan.check_seconds, plan.seconds)
        self.start_fit(scope="main", check=True)
        self.assertEqual(self.runtime.session.dots.number, (1, 5))
        self.slip = .014
        self.finish_dot()
        session = self.runtime.session
        self.assertTrue(session.phase.recentered)
        self.assertEqual(session.stage, "validate")
        self.assertTrue(set(session.dots.checks).isdisjoint(t for _, t in session.phase.fit.training))
        before_checks, checks = list(session.phase.fit.training), session.phase.checks
        for _ in range(4):
            self.assertFalse(self.controller.fit.usable)
            self.assert_no_gaze_action()
            self.finish_dot()
        self.slip = 0
        self.assertEqual(session.phase.fit.training, before_checks)
        self.assertTrue(self.controller.fit.usable)
        self.assertEqual([len(dot.eyes) for dot in checks.dots], [2] * 4)
        saved = store.load()[1]
        self.assertTrue(saved["metrics"]["recentered"])
        for old, new in zip(original["training"], saved["training"]):
            self.assertEqual(old[4:], new[4:])
            for i in range(4):
                self.assertAlmostEqual(new[i] - old[i], .014 if i % 2 == 0 else 0)
        runtime, restored = self.new_session(store)
        self.assertTrue(restored.fit.usable)
        eyes = eyes_looking_at((.7, .4), self.clock.now(), 1, SourceKind.LIVE, slip=.014)
        for model, eye in zip(runtime.session.phase.fit.maps, eyes, strict=True):
            point = model.predict(*eye.point)
            self.assertAlmostEqual(point[0], .7)
            self.assertAlmostEqual(point[1], .4)

    def test_main_recovery_rejects_scale_change_despite_corrected_center(self):
        store = self.main_screen_fit()
        original = store.load()[1]
        self.start_fit(scope="main", check=True)
        self.slip = .014
        self.finish_dot()
        self.slip = 0
        self.slip = .014
        self.look_at_dot = lambda target: (target[0] + (target[0] - .5) * .22, target[1])
        for _ in range(4):
            self.finish_dot()
        self.assertEqual(self.runtime.session.stage, "failed")
        self.assertTrue(self.controller.fit.suspect)
        self.assertIsNone(store.load())
        self.assertEqual(store.find(self.controller.fit.screens.fingerprints(self.runtime))[1], original)
        self.assert_no_gaze_action()

    def test_requested_check_cancel_restores_original_and_failed_check_never_launches_more_points(self):
        store, original = self.saved_fit()
        contents = store.path.read_bytes()
        self.start_fit(scope=self.controller.fit.scope, check=True)
        self.finish_dot()
        self.command(self.controller.cancel_screen_fit)
        self.assertTrue(self.controller.fit.usable)
        self.assertEqual(self.controller.fit.offset, (.05, -.02))
        self.assertEqual(store.path.read_bytes(), contents)
        self.start_fit(scope=self.controller.fit.scope, check=True)
        self.slip = .045
        self.wait_for_dot()
        self.hold_still()
        self.slip = 0
        self.assertEqual(self.runtime.session.stage, "failed")
        self.assertTrue(self.controller.fit.suspect)
        self.assertIsNone(self.controller.fit.plan("main", check=True).check_targets)
        self.assert_no_gaze_action()
        self.assertIsNone(store.load())
        prior = store.find(self.controller.fit.screens.fingerprints(self.runtime))
        self.assertEqual(prior[1]["calibration_id"], original)
        self.assertEqual(prior[2], (.05, -.02))
        self.assertTrue(prior[3])
        with self.assertRaises(CommandError):
            self.start_fit(scope=self.controller.fit.scope, check=True)
        self.start_fit(scope="main")
        self.assertEqual(self.runtime.session.dots.number, (1, 10))

    def test_displacement_survives_restart_cancel_and_an_independent_recheck(self):
        store, original = self.saved_fit()
        self.start_fit()
        for _ in range(self.runtime.session.phase.probe_index):
            self.finish_dot()
        self.wait_for_dot()
        self.slip = 12 / 319
        self.hold_still()
        self.slip = 0
        self.assertIn("glasses moved", self.controller.fit.failure)
        self.assertTrue(self.controller.fit.suspect)
        self.assertTrue(self.state()["output"]["visible"])
        self.assertNotIn("mapping", json.loads(store.path.read_text()))
        quarantined = store.path.read_bytes()
        for _ in range(2):
            self.runtime, self.controller = self.new_session(CalibrationStore(store.path.parent))
            self.gaze((0.4, 0.5))
            self.assertFalse(self.controller.fit.usable)
            self.assertTrue(self.controller.fit.suspect)
            self.assertEqual(self.dot()["state"], "lost")
            self.assert_no_gaze_action()
            self.start_fit()
            self.finish_dot()
            self.assertEqual(self.runtime.session.dots.number, (2, 5))
            self.assertTrue(self.runtime.session.phase.rechecking)
            self.command(self.controller.cancel_screen_fit)
            self.assertTrue(self.controller.fit.suspect)
            self.assert_no_gaze_action()
            self.assertEqual(store.path.read_bytes(), quarantined)
        self.start_fit()
        for _ in range(5):
            self.assert_no_gaze_action()
            self.finish_dot()
        self.assertTrue(self.controller.fit.usable)
        self.assertFalse(self.controller.fit.suspect)
        self.assertEqual(self.runtime.session.metrics["held_out_targets"], 4)
        self.assertNotEqual(self.runtime.session.calibration_id, original)
        runtime, controller = self.new_session(CalibrationStore(store.path.parent))
        self.assertTrue(controller.fit.usable)
        self.assertEqual(runtime.session.calibration_id, self.runtime.session.calibration_id)
        self.assertEqual(controller.fit.offset, (0, 0))

    def test_bad_first_hold_prevents_cancel_rollback_and_changed_geometry_gets_full_fit(self):
        store, original = self.saved_fit()
        self.start_fit()
        self.slip = 12 / 319
        self.finish_dot()
        self.slip = 0
        self.command(self.controller.cancel_screen_fit)
        self.assertTrue(self.controller.fit.suspect)
        self.assertFalse(self.controller.fit.usable)
        self.runtime, self.controller = self.new_session(CalibrationStore(store.path.parent))
        self.feed(33 * MS)
        self.start_fit()
        self.slip = 12 / 319
        self.finish_dot()
        self.assertEqual(self.runtime.session.dots.number, (2, 10))
        for _ in range(9):
            self.assert_no_gaze_action()
            self.finish_dot()
        self.slip = 0
        self.assertTrue(self.controller.fit.usable)
        self.assertFalse(self.controller.fit.suspect)
        self.assertNotEqual(self.runtime.session.calibration_id, original)

    def test_sustained_conflict_and_failed_short_check_never_restore_an_old_fit(self):
        store, _ = self.saved_fit()
        for _ in range(15):
            self.gaze((0.8, 0.5), left_target=(0.2, 0.5))
        self.gaze((0.5, 0.5))
        self.assert_no_gaze_action()
        self.assertFalse(self.runtime.dot.render(self.clock.now()).status.startswith("VALID"))
        self.runtime, self.controller = self.new_session(CalibrationStore(store.path.parent))
        self.feed(33 * MS)
        self.assertTrue(self.controller.fit.suspect)
        self.start_fit()
        self.finish_dot()
        self.slip = 0.01
        for _ in range(4):
            self.finish_dot()
        self.slip = 0
        self.assertTrue(self.controller.fit.suspect)
        self.assertFalse(self.controller.fit.usable)
        self.assertIn("missed a check", self.controller.fit.failure)
        self.start_fit()
        self.finish_dot()
        self.assertEqual(self.runtime.session.dots.number, (2, 10))

    def test_repeated_out_of_range_recheck_offers_a_full_fit_instead_of_an_endless_pause(self):
        store, _ = self.saved_fit()
        store.quarantine(store.load()[0]["eyes"])
        self.runtime, self.controller = self.new_session(CalibrationStore(store.path.parent))
        self.feed(33 * MS)
        self.start_fit()
        self.finish_dot()
        self.slip = 0.2
        for _ in range(self.runtime.session.dots.MAX_ATTEMPTS):
            self.wait_for_dot()
            self.hold_still()
        self.slip = 0
        self.assertIn("missed a check", self.controller.fit.failure)
        self.assert_no_gaze_action()
        self.start_fit()
        self.finish_dot()
        self.assertEqual(self.runtime.session.dots.number, (2, 10))


    def test_the_dot_of_a_doubted_fit_stays_after_a_pupil_was_picked_again(self):
        self.main_screen_fit()
        for picked in (False, True):
            if picked:
                self.pick_pupil()
            for _ in range(15):
                self.gaze((0.8, 0.5), left_target=(0.2, 0.5))
            self.assertTrue(self.controller.fit.suspect)
            self.assertTrue(self.state()["output"]["visible"], "the glasses are worn")
            self.assertEqual(self.dot()["state"], "uncertain")
            self.assert_no_gaze_action()


class SavingDoubtTests(rig.ControllerTest):
    """Doubt about a saved fit must reach its file, even when the file is busy."""

    def test_pending_conflict_survives_camera_reset_before_the_controller_polls(self):
        store, _ = self.saved_fit()
        with patch.object(self.controller, "tick"):
            for _ in range(15):
                self.gaze((0.8, 0.5), left_target=(0.2, 0.5))
            self.runtime.reset("Camera reset")
        with patch.object(store, "quarantine", side_effect=OSError("busy")):
            self.controller.tick()
            self.assertTrue(self.controller.fit.suspect)
            self.assertIn("busy", self.controller.notice)
            self.controller.use_calibration_store(CalibrationStore(store.path.parent))
            self.controller.tick()
        _, controller = self.new_session(CalibrationStore(store.path.parent))
        self.assertTrue(controller.fit.suspect)
        self.assertFalse(controller.fit.usable)

    def test_a_file_that_was_busy_when_the_doubt_came_does_not_hide_that_a_few_dots_will_do(self):
        self.main_screen_fit()
        with patch("pathlib.Path.open", side_effect=PermissionError("busy")):
            for _ in range(15):
                self.gaze((0.8, 0.5), left_target=(0.2, 0.5))
        self.assertTrue(self.controller.fit.suspect)
        self.assertEqual(self.controller.fit.plan("main").check_targets, 5)
        self.start_fit("main")
        self.finish_dot()
        self.assertEqual(self.runtime.session.dots.number, (2, 5), "as many as were promised")

    def test_a_few_dots_never_do_for_a_fit_of_another_size(self):
        store = self.main_screen_fit()
        for _ in range(15):
            self.gaze((0.8, 0.5), left_target=(0.2, 0.5))
        self.assertEqual(self.controller.fit.plan("main").check_targets, 5)
        document = json.loads(store.path.read_text(encoding="utf-8"))
        document["fits"][0]["mapping"]["height"] += 1
        write_json(store.path, document)
        self.assertIsNone(self.controller.fit.plan("main").check_targets)
        self.start_fit("main")
        self.finish_dot()
        self.assertEqual(self.runtime.session.dots.number, (2, 10))

    def switch_during_quarantine_failure(self):
        original, _ = self.saved_fit()
        other = CalibrationStore(original.path.parent, wearer="other")
        other.save(*original.load())
        untouched = other.path.read_bytes()
        with patch.object(original, "quarantine", side_effect=OSError("busy")):
            for _ in range(15):
                self.gaze((0.8, 0.5), left_target=(0.2, 0.5))
            self.assertTrue(self.controller.fit.suspect)
            self.controller.use_calibration_store(other)
            self.controller.tick()
            self.assertTrue(self.controller.fit.usable)
            self.assertFalse(self.controller.fit.suspect)
        return original, other, untouched

    def test_quit_under_another_wearer_retries_the_original_quarantine(self):
        original, other, untouched = self.switch_during_quarantine_failure()
        self.controller.close()
        self.assertEqual(other.path.read_bytes(), untouched)
        _, restored = self.new_session(CalibrationStore(original.path.parent))
        self.assertTrue(restored.fit.suspect)
        self.assertFalse(restored.fit.usable)
        self.assertIsNone(restored.gaze_pixel())

    def test_pending_quarantine_retries_while_another_wearer_is_tracking(self):
        original, other, untouched = self.switch_during_quarantine_failure()
        self.clock.ns += 2_000 * MS
        self.controller.tick()
        self.assertTrue(self.controller.fit.usable)
        self.assertEqual(other.path.read_bytes(), untouched)
        _, restored = self.new_session(CalibrationStore(original.path.parent))
        self.assertTrue(restored.fit.suspect)
        self.assertFalse(restored.fit.usable)
