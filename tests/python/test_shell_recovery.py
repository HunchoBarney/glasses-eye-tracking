"""Returning to a working dot after the glasses, the cameras, the screens or the fit changed."""
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import app_rig as rig

from eyetrack_sdk.camera_plan import CameraPlan
from eyetrack_sdk.camera_profile import EYE_ROLES
from eyetrack_sdk.camera_settings import CameraSettings
from eyetrack_sdk.errors import FaultCode, FaultError
from eyetrack_sdk.fit_screens import FitScreens
from eyetrack_sdk.onboarding import Swap
from eyetrack_sdk.screen_fit import InDoubt
from eyetrack_sdk.sim import EYE_DEVICES

try:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
except ImportError:
    pass


class ShellRecoveryTests(rig.SavedWearerTest):
    def setUp(self):
        super().setUp()
        self.look_steadily()
        self.world.autopilot = lambda *_: None

    def test_closing_eye_views_discards_both_previews_and_the_window(self):
        from PySide6.QtCore import QCoreApplication, QEvent
        shell = self.everyday_start()
        for _ in range(3):
            window = shell.open_setup("fit")
            cards = window.pages["fit"].cards.values()
            self.wait_for(lambda: all(card.view.image for card in cards), 4)
            destroyed = []
            window.destroyed.connect(lambda: destroyed.append(True))
            window.close()
            self.assertTrue(all(card.view.image is None and card.view.view is None for card in cards))
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            self.assertEqual(destroyed, [True])
            self.assertIsNone(shell.setup_window)
        self.wait_for(shell.can_point, 3)

    def test_failed_camera_save_keeps_the_mode_and_the_confirmed_pair(self):
        shell = self.start_app(start=False)
        shell.camera_settings.set_mode("fast")
        files = shell.camera_settings.path, shell.camera_settings.state_path
        before = [path.read_bytes() for path in files]
        cameras = {camera.device_id: camera for camera in self.world.cameras()}
        new_pair = CameraPlan(tuple(cameras[device] for device in EYE_DEVICES))
        real_replace = os.replace

        def profile_is_read_only(source, target):
            if target.name == files[0].name:
                raise PermissionError(13, "Permission denied", str(target))
            real_replace(source, target)

        with (patch("eyetrack_sdk.camera_settings.os.replace", side_effect=profile_is_read_only),
              self.assertLogs("eyetrack_sdk", "WARNING"), self.assertRaises(OSError) as failure):
            shell.setup.begin(new_pair, self.wearer.name)
        self.assertEqual([path.read_bytes() for path in files if path.exists()], before)
        self.assertNotIn(str(files[0]), str(failure.exception), "the setup page shows this sentence")

        reopened = CameraSettings(files[0], self.world.cameras, read_connection=self.world.connection)
        self.assertEqual(reopened.eye_mode, "fast")
        self.assertTrue(reopened.begin_session()[2])

    def test_a_new_pair_keeps_the_mode_and_needs_a_new_confirmation(self):
        shell = self.start_app(start=False)
        shell.camera_settings.set_mode("fast")
        cameras = {camera.device_id: camera for camera in self.world.cameras()}
        shell.setup.begin(CameraPlan(tuple(cameras[device] for device in EYE_DEVICES)), self.wearer.name)
        reopened = CameraSettings(shell.cameras.profile, self.world.cameras, read_connection=self.world.connection)
        self.assertEqual(reopened.eye_mode, "fast")
        self.assertIsNone(reopened.saved.get("confirmation"))
        self.assertFalse(reopened.begin_session()[2])

    def test_a_new_front_camera_keeps_the_confirmed_eyes_but_not_exchanged_ones(self):
        shell = self.everyday_start()
        right, left, scene = shell.camera_settings.profile
        cameras = {camera.device_id: camera for camera in self.world.cameras()}
        eyes = tuple(cameras[config.device_instance_id] for config in (right, left))
        for order, confirmed in ((eyes, True), (eyes[::-1], False)):
            shell.setup.begin(CameraPlan(order, cameras[scene.device_instance_id], scene_changed=True),
                              self.wearer.name)
            self.wait_for(lambda: shell.controller.cameras.state == "connected", 5)
            self.assertEqual(shell.setup.assignment_confirmed(), confirmed)

    def test_eyes_are_exchanged_only_on_the_plugs_the_wearer_saw(self):
        shell = self.everyday_start()
        swap = Swap(shell.camera_settings.profile, shell.controller.cameras.plugged_in.by_device())
        self.assertTrue(shell.setup.swap_matches(swap))
        unknown = shell.controller.cameras.plugged_in._replace(connections=dict.fromkeys(EYE_ROLES))
        with patch.object(type(shell.controller.cameras), "plugged_in", unknown):
            self.assertFalse(shell.setup.swap_matches(swap._replace(connections=unknown.by_device())))
        with (patch.object(shell.camera_settings, "connections", return_value={"right_eye": "new", "left_eye": "new"}),
              patch.object(shell.controller, "swap_eyes") as exchange,
              self.assertRaisesRegex(ValueError, "cameras changed")):
            shell.setup.swap_eyes()
        exchange.assert_not_called()

    def test_an_old_picture_is_neither_shown_nor_clickable(self):
        shell = self.everyday_start()
        shell.open_setup("fit")
        self.wait_for(lambda: shell.setup.view("left_eye") is not None, 4)
        view = shell.setup.view("left_eye")
        later = replace(view.received_time, value_ns=view.received_time.value_ns + 151_000_000)
        with (patch.object(shell.controller.cameras.runtime.capture_api, "now", return_value=later),
              patch.object(shell.controller, "select_pupil") as select):
            self.assertIsNone(shell.setup.view("left_eye"))
            with self.assertRaisesRegex(ValueError, "out of date"):
                shell.setup.select_pupil(view, .5, .5)
        select.assert_not_called()

    def test_settings_reopen_before_deferred_deletion_and_no_profile_polling(self):
        from PySide6.QtCore import QCoreApplication, QEvent
        shell = self.everyday_start()
        first = shell.open_settings()
        first.close()
        second = shell.open_settings("cameras")
        self.assertIsNot(first, second)
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertIs(shell.settings_window, second)
        self.assertTrue(second.isVisible())
        with patch.object(Path, "open", side_effect=AssertionError("profile poll")):
            second.refresh()
            self.assertEqual(second.identity.text(), self.wearer.name)
            self.assertEqual(shell.flyout_model().wearer_name, self.wearer.name)

    def test_motion_retry_uses_the_screen_fit_not_the_connected_desktop(self):
        self.world.scene = SimpleNamespace(read=lambda timeout_ms: self.clock.sleep(.01))
        shell = self.everyday_start()
        controller = shell.controller
        first = controller.displays[0]
        second = replace(first, identity="other", left=first.width, primary=False)
        with patch.object(controller.fit, "screens", FitScreens((first, second))):
            self.assertEqual(controller.fit.displays, (first,))
            self.wait_for(shell.can_point, 4)
            shell.head_movement.start()
            motion = shell.head_movement.current()
            self.assertEqual(motion.displays, (first,))
            shell.head_movement.deadline = 0
            self.wait_for(lambda: not motion.thread.is_alive() and shell.head_movement.alignment is None, 4)
            self.assertTrue(motion.error)
            motion.displays = controller.displays
            shell.head_movement.realign()
            self.assertIsNone(shell.head_movement.alignment)
            self.assertIs(shell.head_movement.current(), motion)
            motion.displays = controller.fit.displays
            shell.head_movement.realign()
            self.assertIsNotNone(shell.head_movement.alignment)
            self.assertIsNot(shell.head_movement.current(), motion)
            self.assertEqual(shell.head_movement.current().displays, (first,))
            self.assertFalse(shell.can_point())
            shell.head_movement.alignment.close()
            self.wait_for(shell.can_point, 4)

    def test_recovering_the_old_layout_dismisses_only_an_automatic_prompt(self):
        shell = self.everyday_start()
        windows = patch("eyetrack_sdk.shell.app.connected_displays")
        connected = windows.start()
        self.addCleanup(windows.stop)

        def connect(displays):
            connected.return_value = displays
            shell.update_displays()

        original = shell.controller.displays
        changed = (replace(original[0], width=original[0].width + 64),)
        connect(changed)
        self.wait_for(lambda: shell.setup_window is not None, 3)
        self.assertFalse(shell.can_point())
        connect(original)
        self.wait_for(lambda: shell.can_point() and shell.setup_window is None, 4)
        manual = shell.open_setup("screen")
        connect(changed)
        connect(original)
        self.wait_for(shell.can_point, 4)
        self.assertIs(shell.setup_window, manual)
        self.assertFalse(shell.stage.active)

    def test_new_warning_replaces_a_success_screen_before_automatic_dismissal(self):
        shell = self.everyday_start()
        window = shell.open_setup("screen")
        window.flow.screen_phase = "running"
        now = self.clock.ns
        window.tick(now)
        self.assertTrue(window.flow.successful)
        shell.controller.cameras.runtime.session.fit_warning_pending = True
        shell.controller.fit.take_warning()
        self.assertTrue(shell.controller.fit.suspect)
        window.tick(now + 3_000_000_000)
        self.assertFalse(window.flow.successful)
        self.assertNotEqual(shell.screen_fit.result()[0], "passed")
        self.assertIn("may have moved", window.pages["screen"].message.text())
        self.assertFalse(shell.can_point())
        self.assertFalse(shell.stage.active)

    def test_a_camera_that_cannot_open_says_why_in_the_tray_and_in_setup(self):
        cases = (
            (FaultCode.CAMERA_BUSY, "Camera is busy", "Eye camera in use",
             "Another app may be using a camera. Close it, or try another USB port."),
            (FaultCode.CAMERA_DENIED, "Camera permission is required", "Camera access is off",
             "Windows is blocking the cameras. Turn on camera access for desktop apps in Windows settings."),
        )
        for code, native_text, title, lead in cases:
            fault = FaultError(code, f"Right eye camera could not open: {native_text}. "
                                     "Check Camera connections in Setup.")
            with self.subTest(code=code), patch.object(CameraSettings, "check_eye_pair", side_effect=fault):
                shell = self.start_app()
                self.wait_for(lambda: shell.status().title == title, 4)
                shell.open_setup("fit")
                page = shell.setup_window.pages["fit"]
                self.wait_for(lambda: page.lead.text() == lead, 2)
                shell.quit()

    def test_a_notification_is_tall_enough_for_wrapped_text(self):
        from eyetrack_sdk.shell.flyout import Toast
        toast = Toast()
        self.addCleanup(toast.deleteLater)
        for text in (" ".join(["camera"] * count) for count in (4, 12, 24)):
            with self.subTest(length=len(text)):
                toast.notify("Eye camera in use", text, actions=(("reconnect", "Reconnect now"),))
                self.wait(.05)
                self.assertGreaterEqual(toast.text.height(), toast.text.heightForWidth(toast.text.width()))
        toast.hide()

    def test_a_missing_pair_says_the_glasses_are_not_connected(self):
        self.world.plugged = False
        shell = self.start_app()
        self.wait_for(lambda: shell.status().title == "Glasses not connected", 4)
        self.assertEqual(shell.controller.fault.code, FaultCode.CAMERA_MISSING)

    def test_reconnected_pair_retires_the_fault_action_before_matching(self):
        shell = self.everyday_start()
        self.world.plugged = False
        self.wait_for(lambda: shell.toast.isVisible() and
                      shell.controller.cameras.state == "error", 4)
        self.world.connection = lambda config: "replug-" + config.device_instance_id[-4:]
        shell.camera_settings.read_connection = self.world.connection
        self.world.plugged = True
        self.wait_for(lambda: shell.setup_window and
                      shell.setup_window.flow.match_phase == "waiting", 6)
        self.assertFalse(shell.toast.isVisible())
        self.assertFalse(shell.can_point())
        self.assertIn("saved fit", shell.setup_window.pages["match"].message.text())
        shell.setup_window.close()
        self.wait(1)
        self.assertIsNone(shell.setup_window)
        shell.reveal()
        self.assertEqual(shell.setup_window.flow.step, "match")

    def test_missing_pupil_can_be_inspected_without_leaving_the_check_or_starting_dots(self):
        shell = self.everyday_start()
        self.world.detection["left"] = 0
        window = shell.open_setup("screen")
        self.wait_for(lambda: "left eye" in window.note.text(), 6)
        self.assertFalse(window.next.isEnabled())
        window.review.click()
        self.assertTrue(window.flow.reviewing)
        self.assertEqual(window.stack.currentWidget(), window.pages["fit"])
        self.assertFalse(shell.stage.active)
        self.world.detection["left"] = 1
        self.wait_for(window.next.isEnabled, 6)
        window.review.click()
        self.assertEqual(window.stack.currentWidget(), window.pages["screen"])
        self.assertFalse(shell.stage.active)
        self.assertTrue(all(c.view.view is None for c in window.pages["fit"].cards.values()))

    def test_refused_start_keeps_the_setup_window_in_front(self):
        from eyetrack_sdk.app_controller import CommandError
        shell = self.everyday_start()
        window = shell.open_setup("screen")
        self.wait_for(window.next.isEnabled, 5)
        with (patch.object(shell.controller, "start_screen_fit", side_effect=CommandError("Need fresh tracking")),
              patch.object(shell.stage, "open") as open_stage):
            window.next.click()
            open_stage.assert_not_called()
        self.assertTrue(window.isVisible())
        self.assertEqual(window.flow.screen_phase, "failed")
        self.assertIn("Need fresh tracking", window.pages["screen"].message.text())

    def test_quick_check_is_opt_in_and_failure_needs_an_explicit_full_fit(self):
        from eyetrack_sdk.fit_screens import FitPlan
        shell = self.everyday_start()
        self.assertIsNone(shell.setup_window)
        controller = shell.controller
        plan = FitPlan(targets=10, seconds=33, check_targets=5, check_seconds=18)
        with patch.object(controller.fit, "plan", return_value=plan):
            settings = shell.open_settings()
            settings.body.fit.click()
            window = shell.setup_window
            self.wait_for(window.next.isEnabled, 5, {
                "confirmed": shell.setup.assignment_confirmed(), "views": shell.setup.views_ready(),
                "readiness": controller.state["readiness"], "connection": controller.state["connection"]})
            self.assertFalse(window.options.scope.isVisible())
            self.assertTrue(window.options.method.isVisible())
            self.assertIn("5 dots", window.note.text())
            self.assertIn("18 seconds", window.note.text())
            QTest.keyClick(window.options.method, Qt.Key.Key_Right)
            self.assertIn("10 dots", window.note.text())
            self.assertFalse(shell.stage.active)
            QTest.keyClick(window.options.method, Qt.Key.Key_Left)
            with (patch.object(controller, "start_screen_fit") as start,
                  patch.object(shell.setup, "has_mapping", return_value=False),
                  patch.object(shell.screen_fit, "result", return_value=("running", None))):
                window.next.click()
                start.assert_called_once_with("main", check=True)
            controller.fit._state = InDoubt(needs_full=True)
            with patch.object(shell.screen_fit, "result", return_value=("failed", "Check failed")):
                shell.stage.close()
                window.tick(self.clock.ns)
            self.assertFalse(window.options.quick_check)
            self.assertFalse(window.options.method.isVisible())
            self.assertEqual(window.next.text(), "Start full fit")
            self.assertFalse(shell.stage.active)
            self.assertFalse(shell.can_point())

    def test_saved_scope_switch_rechecks_at_click_and_never_starts_an_unrequested_fit(self):
        from eyetrack_sdk.app_controller import CommandError
        shell = self.everyday_start()
        controller = shell.controller
        first = controller.displays[0]
        second = replace(first, identity="other", left=first.width, primary=False)
        with (patch.object(controller.fit, "screens", FitScreens((first, second))),
              patch.object(type(controller.fit), "scope", "main"),
              patch.object(controller, "can_use_saved_fit", return_value=True) as lookup,
              patch.object(controller, "use_saved_fit", side_effect=CommandError("Connection changed")) as switch):
            window = shell.open_setup("screen")
            QTest.keyClick(window.options.scope, Qt.Key.Key_Right)
            self.assertEqual(window.next.text(), "Use saved fit")
            self.assertIn("Main screen only", window.note.text())
            window.tick(self.clock.ns)
            lookup.assert_called_once_with("all")
            lookup.side_effect = [True, False]
            window.next.click()
            switch.assert_called_once_with("all")
            self.assertIs(shell.setup_window, window)
            self.assertIn("Connection changed", window.pages["screen"].message.text())
            self.assertFalse(window.options.using_saved)
            self.assertFalse(shell.stage.active)
