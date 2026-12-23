"""AppController: opening and closing sessions, and the state it tells the windows."""
import json
import random
import threading
import unittest
from itertools import pairwise
from types import SimpleNamespace
from unittest.mock import Mock

from clocks import STUCK_S, Clock
from fixture_runtime import FixtureRuntime, frame_entry

from eyetrack_sdk.app_controller import AppController, CommandError
from eyetrack_sdk.desktop import Display
from eyetrack_sdk.fit_dots import Showing
from eyetrack_sdk.fit_screens import FitSurface
from eyetrack_sdk.live_gaze import EyeObservation
from eyetrack_sdk.samples import SourceKind
from eyetrack_sdk.screen_fit import InUse
from eyetrack_sdk.tracking import Live


class ControllerBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.clock, self.events, self.runtimes = Clock(), [], []
        self.reference, self.marker = Mock(), Mock()
        self.controller = AppController(self.factory, reference=self.reference, dot_marker=self.marker)
        self.displays = (Display("primary", 0, 0, 1200, 700, True), Display("other", -1200, 0, 1200, 700))
        self.controller.update_displays(self.displays)
        self.addCleanup(self.cleanup)
        self.controller.PUBLISH_SECONDS = 0

    def factory(self):
        runtime = FixtureRuntime(self.clock, self.events)
        self.events.append(("created", runtime, threading.get_ident()))
        self.runtimes.append(runtime)
        return runtime

    def cleanup(self):
        for runtime in self.runtimes:
            runtime.close_error = None
            runtime.close_gate.set()
        self.controller.close()

    def state(self):
        self.controller.tick()
        return self.controller.state

    def command(self, action, **options):
        action(**options)
        self.controller.tick()

    def reconnect(self):
        self.controller.stop(restart=True)
        self.controller.tick()

    def start(self):
        self.controller.start()
        self.controller.tick()
        return self.controller.cameras.runtime

    def test_foreign_threads_may_not_mutate_or_present(self):
        operations = (
            self.controller.start, self.controller.stop, self.controller.tick, self.controller.close,
            lambda: self.controller.update_displays(self.displays), self.controller.swap_eyes,
            lambda: self.controller.start_screen_fit("all"), self.controller.cancel_screen_fit,
        )
        errors = []

        def requester():
            for operation in operations:
                try:
                    operation()
                except RuntimeError:
                    errors.append(operation)
        thread = threading.Thread(target=requester)
        thread.start()
        thread.join(STUCK_S)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(errors), len(operations))
        self.assertEqual(self.runtimes, [])

    def test_reconnect_waits_for_the_old_session_to_close_and_starts_a_new_one(self):
        runtime = self.start()
        old_id = self.controller.cameras.runtime_id
        runtime.close_gate.clear()
        self.reconnect()
        self.assertTrue(runtime.close_entered.wait(STUCK_S))
        self.assertEqual(self.state()["connection"]["state"], "stopping")
        self.assertEqual(len(self.runtimes), 1)
        with self.assertRaises(CommandError):
            self.controller.start()
        runtime.close_gate.set()
        self.controller.cameras.closing.join(STUCK_S)
        self.controller.tick()
        self.assertEqual(len(self.runtimes), 2)
        self.assertNotEqual(self.controller.cameras.runtime_id, old_id)
        kinds = [(kind, item) for kind, item, _ in self.events]
        self.assertLess(kinds.index(("closed", runtime)), kinds.index(("created", self.runtimes[1])))
        self.assertFalse(self.controller.cameras.runtime.stop_event.is_set())

    def test_camera_mode_change_invalidates_mapping_and_waits_for_old_handles(self):
        runtime = self.start()
        settings = SimpleNamespace(eye_mode="detail", choices=dict, set_mode=Mock())
        self.controller.camera_settings = settings
        runtime.camera_views_ready = Mock(return_value=True)
        runtime.close_gate.clear()
        runtime.session.phase = Live("", None, 1, None)
        self.controller.output.enabled = True
        self.controller.fit._state = InUse(Mock(), FitSurface(self.displays[:1]))
        self.assertTrue(self.controller.fit.usable)
        old_id = self.controller.cameras.runtime_id
        self.command(self.controller.set_camera_mode, mode="fast")
        settings.set_mode.assert_called_once_with("fast")
        self.assertTrue(runtime.close_entered.wait(STUCK_S))
        self.assertEqual(len(self.runtimes), 1)
        self.assertEqual(runtime.session.stage, "align")
        self.assertFalse(self.controller.output.enabled)
        self.assertIsNone(self.controller.fit.surface)
        runtime.close_gate.set()
        self.controller.cameras.closing.join(STUCK_S)
        # Subsequent fixture runtimes implement the same confirmation boundary.
        factory = self.controller.cameras.runtime_factory
        def managed_factory():
            next_runtime = factory()
            next_runtime.camera_views_ready = Mock(return_value=True)
            return next_runtime
        self.controller.cameras.runtime_factory = managed_factory
        self.controller.tick()
        self.assertEqual(len(self.runtimes), 2)
        self.assertNotEqual(self.controller.cameras.runtime_id, old_id)

    def test_unconfirmed_camera_sides_block_readiness_and_dot_until_explicit_confirmation(self):
        runtime = self.start()
        runtime.feed()
        runtime.assignment_confirmed = False
        runtime.profile, runtime.camera_connections = (), {"right_eye": "a", "left_eye": "b"}
        runtime.camera_views_ready = Mock(return_value=False)
        runtime.confirm_camera_assignment = Mock(
            side_effect=lambda: setattr(runtime, "assignment_confirmed", True))
        settings = SimpleNamespace(eye_mode="detail", choices=dict, confirm=Mock())
        self.controller.camera_settings = settings
        self.assertFalse(self.state()["readiness"]["can_calibrate"])
        with self.assertRaises(CommandError):
            self.command(self.controller.confirm_cameras)
        settings.confirm.assert_not_called()
        with self.assertRaises(CommandError):
            self.command(self.controller.start_screen_fit, scope="all")
        self.assertEqual(runtime.session.stage, "align")
        runtime.camera_views_ready.return_value = True
        self.command(self.controller.confirm_cameras)
        settings.confirm.assert_called_once_with(runtime.profile, runtime.camera_connections)
        self.assertTrue(self.state()["readiness"]["can_calibrate"])

    def test_profile_or_enumeration_error_keeps_controls_available_for_recovery(self):
        original = self.controller.cameras.runtime_factory
        self.controller.cameras.runtime_factory = Mock(side_effect=ValueError("Camera profile changed"))
        self.controller.start()
        self.assertEqual(self.state()["connection"]["state"], "error")
        self.assertIn("Camera profile changed", self.state()["fault"]["message"])
        self.assertEqual(self.state()["fault"]["code"], "internal")
        self.assertIsNone(self.controller.cameras.runtime)
        self.controller.cameras.runtime_factory = original
        self.reconnect()
        self.controller.tick()
        self.assertEqual(self.state()["connection"]["state"], "connected")
        self.assertIsNone(self.state()["fault"])

    def test_closing_while_reconnecting_never_opens_a_replacement(self):
        for old_session_already_closed in (False, True):
            with self.subTest(old_session_already_closed=old_session_already_closed):
                self.setUp()
                runtime = self.start()
                runtime.close_gate.clear()
                self.reconnect()
                self.assertTrue(runtime.close_entered.wait(STUCK_S))
                runtime.close_gate.set()
                if old_session_already_closed:
                    self.controller.cameras.closing.join(STUCK_S)
                self.controller.close()
                self.assertEqual(len(self.runtimes), 1)
                self.assertTrue(self.controller.cameras.stopped)
                with self.assertRaisesRegex(CommandError, "closing"):
                    self.controller.start()
                with self.assertRaisesRegex(CommandError, "closing"):
                    self.controller.swap_eyes()

    def test_failed_close_does_not_open_a_replacement_camera_runtime(self):
        runtime = self.start()
        runtime.close_error = "Injected close failure"
        self.controller.stop(restart=True)
        self.controller.cameras.closing.join(STUCK_S)
        self.controller.tick()
        self.assertEqual(len(self.runtimes), 1)
        self.assertEqual(self.state()["connection"]["state"], "error")
        self.assertIn("Injected close failure", self.state()["fault"]["message"])

    def test_connected_cameras_are_not_a_substitute_for_fresh_binocular_readiness(self):
        runtime = self.start()
        self.assertEqual(self.state()["connection"]["state"], "connected")
        self.assertFalse(self.state()["readiness"]["can_calibrate"])
        runtime.feed()
        self.assertTrue(self.state()["readiness"]["can_calibrate"])
        self.clock.ns += 100_000_001
        self.assertFalse(self.state()["readiness"]["can_calibrate"])
        self.assertEqual(self.state()["connection"]["state"], "connected")
        with self.assertRaises(CommandError):
            self.command(self.controller.start_screen_fit, scope="all")
        runtime.feed()
        runtime.ready = False
        self.controller.tick()
        self.assertNotEqual(self.state()["connection"]["state"], "connected")
        self.assertFalse(self.state()["readiness"]["can_calibrate"])

    def test_snapshots_are_json_safe_and_do_not_export_ack_tokens_or_frame_pixels(self):
        runtime = self.start()
        runtime.feed()
        runtime.extra_performance = {"not_measured": float("nan"), "other": float("inf")}
        self.command(self.controller.start_screen_fit, scope="all")
        state = self.state()
        self.assertNotIn("token", state["calibration"]["collection"])
        self.assertNotIn("previews", state)
        self.assertIsNone(state["cameras"]["right_eye"]["not_measured"])
        self.assertIsNone(state["cameras"]["right_eye"]["other"])
        self.assertTrue(state["test_mode"])
        json.dumps(state, allow_nan=False)
        self.assertIsInstance(runtime.session.dots.step, Showing)

    def test_eye_views_belong_to_one_runtime_and_stop_with_it(self):
        runtime = self.start()
        runtime.previews["right_eye"] = frame_entry(self.clock)
        views = self.controller.cameras.eye_views
        self.assertIs(views.runtime, runtime)
        self.assertEqual(views.get("right_eye").sequence, 1)
        runtime.stop_event.set()
        self.assertIsNone(views.get("right_eye"))

    def test_readiness_and_eye_badges_hold_steady_through_intermittent_detection(self):
        # GLAS-4: at 95%/90% per-frame detection the main button toggled 20
        # times and the left badge 14 times in 10 s.
        runtime = self.start()
        rng = random.Random(4)
        states = {}
        runtime.performance_snapshot = lambda: {
            role: {"tracking_state": state, "processing_hz": 30, "current_input_age_ms": 0}
            for role, state in states.items()}
        runtime.selected_regions.update(("right_eye", "left_eye"))
        ready, badges, raw_ready = [], [], []
        for frame in range(450):
            self.clock.ns += 33_333_333
            found = {"right_eye": rng.random() < 0.95, "left_eye": rng.random() < 0.9}
            states.update({role: "tracking" if hit else "lost" for role, hit in found.items()})
            runtime.observations = {
                role: EyeObservation(frame + 1, self.clock.now(), SourceKind.SIMULATED,
                                     (0.5, 0.5) if hit else None, 0.8 if hit else 0.0)
                for role, hit in found.items()}
            raw_ready.append(all(found.values()))
            if frame % 5 == 0:
                state = self.state()
                ready.append(state["readiness"]["can_calibrate"])
                badges.append(state["cameras"]["left_eye"]["status_state"])
        toggles = lambda values: sum(a != b for a, b in pairwise(values[15:]))
        self.assertGreater(toggles(raw_ready), 20)
        self.assertLessEqual(toggles(ready), 1)
        self.assertLessEqual(toggles(badges), 1)
        self.assertTrue(ready[-1])
        self.assertEqual(badges[-1], "tracking")

    def test_steady_readiness_still_drops_when_a_pupil_is_really_lost(self):
        runtime = self.start()
        for _ in range(30):
            self.clock.ns += 100_000_000
            runtime.feed()
            self.state()
        self.assertTrue(self.state()["readiness"]["can_calibrate"])
        runtime.observations = {}
        for _ in range(15):
            self.clock.ns += 100_000_000
            self.state()
        self.assertFalse(self.state()["readiness"]["can_calibrate"])


if __name__ == "__main__":
    unittest.main()
