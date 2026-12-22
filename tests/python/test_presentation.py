"""The dots of a screen fit: each one is acknowledged only after it was really painted."""
import threading
from unittest.mock import Mock

import controller_rig as rig
from clocks import MS, STUCK_S


class ReferencePresenterTests(rig.ControllerTest):
    def test_marker_acknowledgement_is_deferred_and_repeated_for_a_retry(self):
        self.start_fit()
        session = self.runtime.session
        self.assertIsNone(session.presented_token)
        self.assertEqual(len(self.idle), 1)
        self.acknowledge()
        self.assertEqual(session.presented_token, session.target_token)
        self.controller.tick()
        self.assertEqual(self.idle, [])
        old_token = session.target_token
        self.runtime.session.pause("Both pupils need fresh, stable tracking.")
        self.controller.tick()
        self.marker.hide.assert_called()
        self.command(self.controller.resume_screen_fit)
        self.assertNotEqual(session.target_token, old_token)
        self.assertIsNone(session.presented_token)
        self.assertEqual(len(self.idle), 1)
        self.acknowledge()
        self.assertEqual(session.presented_token, session.target_token)

    def test_moving_marker_is_not_acknowledged_until_it_reaches_the_target(self):
        display = self.controller.displays[0]
        self.presenter.position = display.point((0.5, 0.5))
        destination = display.point((0.12, 0.15))
        state = {"phase": "presenting", "token": ("synthetic", 2), "settle_ms": 1200}
        self.idle.clear()
        acknowledge = Mock()
        self.presenter.show((0.12, 0.15), state, display, 100.0, acknowledge)
        self.assertEqual(self.marker.show.call_args.kwargs["label"], "Follow")
        self.assertEqual(self.idle, [])
        self.presenter.show((0.12, 0.15), state, display, 100.175, acknowledge)
        point = self.marker.show.call_args.args[0]
        for start, current, end in zip(display.point((0.5, 0.5)), point, destination):
            self.assertGreater(current, min(start, end))
            self.assertLess(current, max(start, end))
        self.presenter.show((0.12, 0.15), state, display, 100.349999, acknowledge)
        self.assertEqual(self.idle, [])
        self.presenter.show((0.12, 0.15), state, display, 100.350001, acknowledge)
        self.assertEqual(self.marker.show.call_args.args[0], destination)
        self.assertEqual(len(self.idle), 1)
        acknowledge.assert_not_called()
        self.idle.pop()()
        acknowledge.assert_called_once_with(state["token"])

    def test_cancel_ignores_queued_ack_without_stopping_the_camera_runtime(self):
        self.start_fit()
        old_token = self.runtime.session.target_token
        callback = self.idle.pop()
        self.command(self.controller.cancel_screen_fit)
        callback()
        self.assertEqual(self.runtime.session.stage, "align")
        self.assertIsNone(self.runtime.session.presented_token)
        self.assertIsNone(self.runtime.session.hold.start)
        self.assertFalse(self.runtime.stop_event.is_set())
        self.assertTrue(self.runtime.ready)
        self.marker.hide.assert_called()
        self.start_fit()
        self.assertNotEqual(self.runtime.session.target_token, old_token)
        callback()
        self.assertIsNone(self.runtime.session.presented_token)

    def test_unpainted_reference_cannot_start_a_hold_or_replace_a_trusted_fit(self):
        store, original = self.saved_fit()
        self.marker.show.return_value = False
        self.start_fit(scope="main")
        self.acknowledge()
        self.assertIsNone(self.runtime.session.presented_token)
        self.feed(3_100 * MS)
        self.assertIn("marker unavailable", self.controller.fit_failure)
        self.assertTrue(self.controller.has_mapping)
        self.assertEqual(self.runtime.session.calibration_id, original)
        self.assertEqual(store.offset(), (.05, -.02))
        self.assert_no_gaze_action()

    def test_presenter_rejects_foreign_thread_calls_before_touching_native_markers(self):
        self.marker.reset_mock()
        errors = []
        display = self.controller.displays[0]
        state = {"phase": "presenting", "token": ("synthetic", 1), "settle_ms": 1200}
        def requester():
            for operation in (self.presenter.clear,
                              lambda: self.presenter.show((0.5, 0.5), state, display, 100, Mock())):
                try:
                    operation()
                except RuntimeError:
                    errors.append("rejected")
        thread = threading.Thread(target=requester)
        thread.start()
        thread.join(STUCK_S)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, ["rejected", "rejected"])
        self.marker.show.assert_not_called()
        self.marker.hide.assert_not_called()
