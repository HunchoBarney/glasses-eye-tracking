"""Device journeys with a temporary wearer and the synthetic rig only."""
import os
import time
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import test_guided_setup as setup
import test_tray_app as rig

from eyetrack_sdk.camera_settings import CameraSettings
from eyetrack_sdk.errors import FaultCode, FaultError
from eyetrack_sdk.fit_screens import FitScreens
from eyetrack_sdk.onboarding import CameraPlan
from eyetrack_sdk.sim import EYE_DEVICES


@unittest.skipIf(rig.QApplication is None, "PySide6 is not installed")
class ShellRecoveryTests(unittest.TestCase):
    shell = rig.TrayAppSimulationTests.shell
    everyday = rig.TrayAppSimulationTests.everyday

    @classmethod
    def setUpClass(cls):
        rig.setUpModule()

    def setUp(self):
        setup.ReturningSetupTests.setUp(self)

    def test_closing_eye_views_discards_both_previews_and_the_window(self):
        from PySide6.QtCore import QCoreApplication, QEvent
        shell = self.everyday()
        for _ in range(3):
            window = shell.open_setup("fit")
            cards = window.pages["fit"].cards.values()
            self.assertTrue(rig.pump(lambda: all(card.view.image for card in cards), 4))
            destroyed = []
            window.destroyed.connect(lambda: destroyed.append(True))
            window.close()
            self.assertTrue(all(card.view.image is None and card.view.view is None for card in cards))
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            self.assertEqual(destroyed, [True])
            self.assertIsNone(shell.setup_window)
        self.assertTrue(rig.pump(shell.can_point, 3))

    def test_failed_camera_save_keeps_the_mode_and_the_confirmed_pair(self):
        shell = self.shell(start=False)
        self.addCleanup(shell.quit)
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
        shell = self.shell(start=False)
        self.addCleanup(shell.quit)
        shell.camera_settings.set_mode("fast")
        cameras = {camera.device_id: camera for camera in self.world.cameras()}
        shell.setup.begin(CameraPlan(tuple(cameras[device] for device in EYE_DEVICES)), self.wearer.name)
        reopened = CameraSettings(shell.cameras.profile, self.world.cameras, read_connection=self.world.connection)
        self.assertEqual(reopened.eye_mode, "fast")
        self.assertIsNone(reopened.saved.get("confirmation"))
        self.assertFalse(reopened.begin_session()[2])

    def test_settings_reopen_before_deferred_deletion_and_no_profile_polling(self):
        from PySide6.QtCore import QCoreApplication, QEvent
        shell = self.everyday()
        first = shell.open_settings()
        first.close()
        second = shell.open_settings("cameras")
        self.assertIsNot(first, second)
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertIs(shell.settings_window, second)
        self.assertTrue(second.isVisible())
        with patch.object(rig.CalibrationStore, "_document", side_effect=AssertionError("profile poll")):
            second.refresh()
            self.assertEqual(second.identity.text(), self.wearer.name)
            self.assertEqual(shell.flyout_model().wearer_name, self.wearer.name)

    def test_motion_retry_uses_the_screen_fit_not_the_connected_desktop(self):
        self.world.scene = SimpleNamespace(read=lambda timeout_ms: time.sleep(.01))
        shell = self.everyday()
        controller = shell.controller
        shell._next_displays = time.monotonic() + 30
        first = controller.displays[0]
        second = replace(first, identity="other", left=first.width, primary=False)
        with patch.object(controller.fit, "screens", FitScreens((first, second))):
            self.assertEqual(controller.fit_displays, (first,))
            self.assertTrue(rig.pump(shell.can_point, 4))
            shell.head_movement.start()
            motion = shell.head_movement.current()
            self.assertEqual(motion.displays, (first,))
            shell.head_movement.deadline = 0
            self.assertTrue(rig.pump(lambda: not motion.thread.is_alive() and shell.head_movement.alignment is None, 4))
            self.assertTrue(motion.error)
            motion.displays = controller.displays
            shell.head_movement.realign()
            self.assertIsNone(shell.head_movement.alignment)
            self.assertIs(shell.head_movement.current(), motion)
            motion.displays = controller.fit_displays
            shell.head_movement.realign()
            self.assertIsNotNone(shell.head_movement.alignment)
            self.assertIsNot(shell.head_movement.current(), motion)
            self.assertEqual(shell.head_movement.current().displays, (first,))
            self.assertFalse(shell.can_point())
            shell.head_movement.alignment.close()
            self.assertTrue(rig.pump(shell.can_point, 4))

    def test_recovering_the_old_layout_dismisses_only_an_automatic_prompt(self):
        shell = self.everyday()
        shell._next_displays = time.monotonic() + 30
        controller = shell.controller
        original = controller.displays
        changed = [replace(original[0], width=original[0].width + 64)]
        controller.update_displays(changed)
        self.assertTrue(rig.pump(lambda: shell.setup_window is not None, 3))
        self.assertFalse(shell.can_point())
        controller.update_displays(original)
        self.assertTrue(rig.pump(lambda: shell.can_point() and shell.setup_window is None, 4))
        manual = shell.open_setup("screen")
        controller.update_displays(changed)
        controller.update_displays(original)
        self.assertTrue(rig.pump(shell.can_point, 4))
        self.assertIs(shell.setup_window, manual)
        self.assertFalse(shell.stage.active)

    def test_new_warning_replaces_a_success_screen_before_automatic_dismissal(self):
        shell = self.everyday()
        window = shell.open_setup("screen")
        window.flow.screen_phase = "running"
        now = time.monotonic_ns()
        window.tick(now)
        self.assertTrue(window.flow.successful)
        shell.controller.fit.suspect = True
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
                shell = self.shell()
                self.addCleanup(shell.quit)
                rig.pump(lambda: shell.status().title == title, 4)
                self.assertEqual(shell.status().title, title)
                shell.open_setup("fit")
                page = shell.setup_window.pages["fit"]
                rig.pump(lambda: page.lead.text() == lead, 2)
                self.assertEqual(page.lead.text(), lead)
                shell.quit()

    def test_a_notification_is_tall_enough_for_wrapped_text(self):
        from eyetrack_sdk.shell.flyout import Toast
        toast = Toast()
        self.addCleanup(toast.deleteLater)
        for text in (" ".join(["camera"] * count) for count in (4, 12, 24)):
            with self.subTest(length=len(text)):
                toast.notify("Eye camera in use", text, actions=(("reconnect", "Reconnect now"),))
                rig.pump(lambda: False, .05)
                self.assertGreaterEqual(toast.text.height(), toast.text.heightForWidth(toast.text.width()))
        toast.hide()

    def test_a_missing_pair_says_the_glasses_are_not_connected(self):
        self.world.plugged = False
        shell = self.shell()
        self.addCleanup(shell.quit)
        rig.pump(lambda: shell.status().title == "Glasses not connected", 4)
        self.assertEqual(shell.status().title, "Glasses not connected")
        self.assertEqual(shell.controller.fault.code, FaultCode.CAMERA_MISSING)

    def test_reconnected_pair_retires_the_fault_action_before_matching(self):
        shell = self.everyday()
        self.world.plugged = False
        self.assertTrue(rig.pump(lambda: shell.toast.isVisible() and
                                 shell.controller.connection_state == "error", 4))
        self.world.connection = lambda config: "replug-" + config.device_instance_id[-4:]
        shell.camera_settings.read_connection = self.world.connection
        self.world.plugged = True
        self.assertTrue(rig.pump(lambda: shell.setup_window and
                                 shell.setup_window.flow.match_phase == "waiting", 6))
        self.assertFalse(shell.toast.isVisible())
        self.assertFalse(shell.can_point())
        self.assertIn("saved fit", shell.setup_window.pages["match"].message.text())
        shell.setup_window.close()
        shell._prompt_for_setup()
        self.assertIsNone(shell.setup_window)
        shell.reveal()
        self.assertEqual(shell.setup_window.flow.step, "match")

    def test_missing_pupil_can_be_inspected_without_leaving_the_check_or_starting_dots(self):
        shell = self.everyday()
        self.world.detection["left"] = 0
        window = shell.open_setup("screen")
        self.assertTrue(rig.pump(lambda: "left eye" in window.note.text(), 6))
        self.assertFalse(window.next.isEnabled())
        window.review.click()
        self.assertTrue(window.flow.reviewing)
        self.assertEqual(window.stack.currentWidget(), window.pages["fit"])
        self.assertFalse(shell.stage.active)
        self.world.detection["left"] = 1
        self.assertTrue(rig.pump(window.next.isEnabled, 6))
        window.review.click()
        self.assertEqual(window.stack.currentWidget(), window.pages["screen"])
        self.assertFalse(shell.stage.active)
        self.assertTrue(all(c.view.view is None for c in window.pages["fit"].cards.values()))

    def test_refused_start_keeps_the_setup_window_in_front(self):
        from eyetrack_sdk.app_controller import CommandError
        shell = self.everyday()
        window = shell.open_setup("screen")
        self.assertTrue(rig.pump(window.next.isEnabled, 5))
        with (patch.object(shell.controller, "start_screen_fit", side_effect=CommandError("Need fresh tracking")),
              patch.object(shell.stage, "open") as open_stage):
            window.next.click()
            open_stage.assert_not_called()
        self.assertTrue(window.isVisible())
        self.assertEqual(window.flow.screen_phase, "failed")
        self.assertIn("Need fresh tracking", window.pages["screen"].message.text())

    def test_quick_check_is_opt_in_and_failure_needs_an_explicit_full_fit(self):
        from PySide6.QtTest import QTest

        from eyetrack_sdk.fit_screens import FitPlan
        shell = self.everyday()
        self.assertIsNone(shell.setup_window)
        controller = shell.controller
        plan = FitPlan(targets=10, seconds=33, check_targets=5, check_seconds=18)
        with patch.object(controller, "fit_plan", return_value=plan):
            settings = shell.open_settings()
            settings.body.fit.click()
            window = shell.setup_window
            self.assertTrue(rig.pump(window.next.isEnabled, 5), {
                "confirmed": shell.setup.assignment_confirmed(), "views": shell.setup.views_ready(),
                "readiness": controller.state["readiness"], "connection": controller.state["connection"]})
            self.assertFalse(window.options.scope.isVisible())
            self.assertTrue(window.options.method.isVisible())
            self.assertIn("5 dots", window.note.text())
            self.assertIn("18 seconds", window.note.text())
            QTest.keyClick(window.options.method, rig.Qt.Key.Key_Right)
            self.assertIn("10 dots", window.note.text())
            self.assertFalse(shell.stage.active)
            QTest.keyClick(window.options.method, rig.Qt.Key.Key_Left)
            with (patch.object(controller, "start_screen_fit") as start,
                  patch.object(shell.setup, "has_mapping", return_value=False),
                  patch.object(shell.screen_fit, "result", return_value=("running", None))):
                window.next.click()
                start.assert_called_once_with("main", check=True)
            controller.fit.needs_full = controller.fit.suspect = True
            with patch.object(shell.screen_fit, "result", return_value=("failed", "Check failed")):
                shell.stage.close()
                window.tick(time.monotonic_ns())
            self.assertFalse(window.options.quick_check)
            self.assertFalse(window.options.method.isVisible())
            self.assertEqual(window.next.text(), "Start full fit")
            self.assertFalse(shell.stage.active)
            self.assertFalse(shell.can_point())

    def test_saved_scope_switch_rechecks_at_click_and_never_starts_an_unrequested_fit(self):
        from PySide6.QtTest import QTest

        from eyetrack_sdk.app_controller import CommandError
        shell = self.everyday()
        controller = shell.controller
        first = controller.displays[0]
        second = replace(first, identity="other", left=first.width, primary=False)
        with (patch.object(controller.fit, "screens", FitScreens((first, second))),
              patch.object(type(controller), "fit_scope", "main"),
              patch.object(controller, "can_use_saved_fit", return_value=True) as lookup,
              patch.object(controller, "use_saved_fit", side_effect=CommandError("Connection changed")) as switch):
            window = shell.open_setup("screen")
            QTest.keyClick(window.options.scope, rig.Qt.Key.Key_Right)
            self.assertEqual(window.next.text(), "Use saved fit")
            self.assertIn("Main screen only", window.note.text())
            window.tick(time.monotonic_ns())
            lookup.assert_called_once_with("all")
            lookup.side_effect = [True, False]
            window.next.click()
            switch.assert_called_once_with("all")
            self.assertIs(shell.setup_window, window)
            self.assertIn("Connection changed", window.pages["screen"].message.text())
            self.assertFalse(window.options.using_saved)
            self.assertFalse(shell.stage.active)


@unittest.skipIf(rig.QApplication is None, "PySide6 is not installed")
class ScopeTests(unittest.TestCase):
    def test_first_run_keyboard_scope_precedes_camera_consent(self):
        from PySide6.QtTest import QTest
        setup.GuidedSetupTests.setUp(self)
        shell = self.shell
        controller = shell.controller
        first = controller.displays[0]
        second = replace(first, identity="other", left=first.width, primary=False)

        controller.update_displays([first, second])
        self.window.resize(544, 360)
        self.window.tick(time.monotonic_ns())
        self.app.processEvents()
        self.assertTrue(self.window.options.scope.isVisible())
        self.assertIn("10 dots", self.window.note.text())
        self.assertEqual(self.window.scroll_area.horizontalScrollBar().maximum(), 0)
        QTest.keyClick(self.window.options.scope, rig.Qt.Key.Key_Right)
        self.assertIn("21 dots", self.window.note.text())
        self.assertIn(f"{controller.fit_plan('all').seconds} seconds", self.window.note.text())
        self.assertIsNone(controller.runtime)
        QTest.keyClick(self.window.options.scope, rig.Qt.Key.Key_Return)
        self.assertEqual(self.flow.step, "match")
        self.assertEqual(self.window.options.fit_scope, "all")
        self.assertFalse(shell.stage.active)
