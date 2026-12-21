"""Setup and reconnection against synthetic cameras and a temporary wearer store."""
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest

import test_tray_app as rig

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
except ImportError:
    QApplication = None


@unittest.skipIf(QApplication is None, "PySide6 is not installed")
class GuidedSetupTests(unittest.TestCase):
    def setUp(self):
        from eyetrack_sdk.shell.app import TrayApp
        from eyetrack_sdk.sim import SimWorld
        self.app = QApplication.instance() or QApplication([])
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.world = SimWorld(left_device=1)
        self.world.detection = {"left": 1, "right": 1}
        self.world.autopilot = lambda *_: None
        self.world.gaze_override = (.5, .5)
        self.epoch = 1
        self.world.connection = lambda config: str(self.epoch) + config.device_instance_id[-4:]
        self.shell = TrayApp(self.app, data_dir=Path(directory.name), simulate=self.world, tray=False,
                             hotkeys=SimpleNamespace(failed={}, unregister_all=lambda: None),
                             login=SimpleNamespace(available=False, set=lambda *_: self.fail("login")))
        self.addCleanup(self.shell.quit)
        self.window = self.shell.setup_window
        self.flow = self.window.flow

    def until(self, condition, timeout=6):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.app.processEvents()
            if condition():
                return
            time.sleep(.005)
        self.fail((self.flow.step, self.flow.match_phase, self.flow.error, self.window.note.text()))

    def start(self):
        self.assertIsNone(self.shell.controller.runtime)
        self.assertFalse(self.flow.name)
        QTest.keyClick(self.window.pages["connect"]["name"], Qt.Key.Key_Return)
        self.until(lambda: self.flow.match_phase == "waiting" and
                   all(panel.view.view and panel.view.view.pupil for panel in self.cards.values()))
        self.assertEqual(self.shell.current_wearer().name, "Wearer 1")

    @property
    def cards(self):
        return self.window.pages["match"]["cards"]

    def choose_left(self):
        self.world.closed = {"left"}
        self.until(lambda: self.flow.match_phase == "waiting" and self.cards["left_eye"].choose.isEnabled()
                   and not self.cards["left_eye"].view.view.pupil and self.cards["right_eye"].view.view.pupil)
        QTest.keyClick(self.window, Qt.Key.Key_1)
        self.assertTrue(self.shell.assignment_confirmed())
        self.world.closed.clear()

    def test_one_sided_dropout_never_swaps_and_open_eye_choice_is_rejected(self):
        self.start()
        self.until(lambda: sum(found for _, found in self.flow.matcher.samples["right_eye"]) >= 8)
        self.world.detection["right"] = 0
        self.until(lambda: self.flow.matcher.closed_eye(time.monotonic_ns()) == "right_eye")
        self.world.detection["right"] = 1
        self.until(lambda: self.cards["right_eye"].choose.isEnabled() and self.cards["right_eye"].view.view.pupil)
        self.assertEqual(self.flow.match_phase, "waiting")
        self.assertFalse(self.shell.assignment_confirmed())
        runtime = self.shell.controller.runtime
        generation = runtime.generation
        QTest.mouseClick(self.cards["right_eye"].view, Qt.MouseButton.LeftButton)
        self.assertIn("open", self.flow.error)
        self.assertFalse(self.shell.assignment_confirmed())
        self.assertEqual(runtime.generation, generation)
        self.choose_left()
        self.assertEqual(runtime.physical("left_eye"), "left")

    def test_discovery_counts_one_hotplug_and_extra_cameras_without_capture(self):
        from dataclasses import replace
        _, first, second, scene = self.world.cameras()
        for cameras, message in (((), "No glasses"), ((first,), "One camera"), ((first, scene), "No matching"),
                                 ((first, second, replace(first, device_id=first.device_id + "2")), "Which cameras")):
            with self.subTest(count=len(cameras)):
                self.world.cameras = lambda: cameras
                self.window._rescan()
                self.assertIn(message, self.window.pages["connect"]["status"].text())
                self.assertFalse(self.window.next.isEnabled())
        self.world.cameras = lambda: (first, second, scene)
        self.until(self.window.next.isEnabled)
        self.assertIsNone(self.shell.controller.runtime)

    def test_exchanged_roles_with_no_compatible_map_offer_fit_not_a_dead_end(self):
        self.world.devices = {key: "left" if side == "right" else "right" for key, side in self.world.devices.items()}
        self.window.close()
        self.shell.begin(self.flow.plan, "Alex")
        self.window = self.shell.open_setup("match")
        self.flow = self.window.flow
        self.world.closed = {"left"}
        self.until(lambda: self.flow.match_phase == "waiting" and self.cards["right_eye"].choose.isEnabled()
                   and self.cards["left_eye"].view.view.pupil)
        QTest.mouseClick(self.cards["right_eye"].view, Qt.MouseButton.LeftButton)
        self.assertEqual(self.flow.match_phase, "swapping")
        self.world.closed.clear()
        self.until(lambda: self.flow.step == "fit" and self.window.next.isEnabled())
        self.assertEqual(self.shell.controller.runtime.physical("left_eye"), "left")
        self.assertEqual(self.window.next.text(), "Start screen fit")
        self.assertFalse(self.shell.stage.active)
        self.window.next.click()
        self.assertTrue(self.shell.stage.active)

    def test_countdown_can_be_stopped_and_keyboard_pupil_correction_resets_readiness(self):
        self.start()
        self.choose_left()
        self.until(lambda: self.flow.ready_since is not None)
        self.window.next.click()
        self.assertFalse(self.flow.auto_start)
        self.assertIsNone(self.flow.ready_since)
        self.until(lambda: self.window.next.isEnabled())
        self.assertFalse(self.shell.stage.active)
        self.assertNotIn("around", self.window.pages["fit"]["heading"].text())
        view = self.window.pages["fit"]["cards"]["left_eye"].view
        view.setFocus()
        generation = self.shell.controller.runtime.generation
        QTest.keyClick(view, Qt.Key.Key_Right)
        self.assertLess(view.aim[0], view.view.pupil["x"])
        QTest.keyClick(view, Qt.Key.Key_Return)
        self.assertGreater(self.shell.controller.runtime.generation, generation)
        self.assertIsNone(self.flow.fit_status)

    def test_disconnect_during_fit_recovers_in_place_without_reopening_setup(self):
        self.start()
        self.choose_left()
        self.until(lambda: self.shell.stage.active, 10)
        self.world.plugged = False
        self.until(lambda: self.shell.controller.connection_state == "error")
        self.epoch += 1
        self.world.plugged = True
        self.until(lambda: self.flow.step == "match" and self.flow.match_phase == "waiting")
        resumed = self.shell.controller.runtime_id
        self.shell.do("match")
        self.assertIs(self.shell.setup_window, self.window)
        self.choose_left()
        self.until(lambda: self.flow.step == "screen" and self.window.next.isEnabled())
        self.assertEqual(self.shell.controller.runtime_id, resumed)
        self.assertEqual(self.window.next.text(), "Try again")
        self.window.next.click()
        self.assertTrue(self.shell.stage.active)

    def test_auto_close_after_success_but_not_after_save_failure(self):
        self.flow.step = "done"
        self.shell.controller.notice = "The screen mapping works but could not be saved: permissions"
        now = time.monotonic_ns()
        self.window.tick(now)
        self.window.tick(now + 4_000_000_000)
        self.app.processEvents()
        self.assertTrue(self.window.isVisible())
        self.assertIn("not saved", self.window.note.text())
        self.shell.controller.notice = None
        self.window.tick(now + 5_000_000_000)
        self.window.tick(now + 9_000_000_000)
        self.until(lambda: self.shell.setup_window is None)
        self.assertTrue(self.flow.successful)


@unittest.skipIf(QApplication is None, "PySide6 is not installed")
class ReturningSetupTests(unittest.TestCase):
    shell = rig.TrayAppSimulationTests.shell
    everyday = rig.TrayAppSimulationTests.everyday

    @classmethod
    def setUpClass(cls):
        rig.setUpModule()

    def setUp(self):
        rig.TrayAppSimulationTests.setUp(self)
        self.world.gaze_override = (.5, .5)
        self.world.detection = {"left": 1., "right": 1.}
        self.world.autopilot = lambda *_: None

    def assert_recheck(self, shell):
        self.assertTrue(rig.pump(lambda: shell.setup_window and shell.setup_window.flow.step == "screen"
                                 and shell.setup_window.next.isEnabled(), 6))
        window = shell.setup_window
        self.assertTrue(shell.controller.fit_suspect)
        self.assertFalse(shell.has_mapping())
        self.assertFalse(shell.can_point())
        self.assertTrue(shell.overlay.visible)
        self.assertIn("may have moved", window.pages["screen"]["message"].text())
        self.assertIn("Up to 10 dots", window.note.text())
        self.assertFalse(shell.stage.active)
        return window

    def test_suspect_fit_has_an_explicit_start_and_a_bounded_estimate(self):
        shell = self.everyday()
        self.world.arm["left"] = (30, 0)
        window = self.assert_recheck(shell)
        self.assertIsNone(self.wearer.store.load())
        window.close()
        self.assertTrue(shell.overlay.visible)
        shell.quit()
        self.world.arm["left"] = (0, 0)
        restored = self.shell()
        self.addCleanup(restored.quit)
        window = self.assert_recheck(restored)
        window.next.click()
        self.assertTrue(restored.stage.active)
        restored.stage.cancelled()
        self.assertTrue(rig.pump(lambda: window.isVisible() and window.next.isEnabled(), 5))
        self.assertIn("Up to 10 dots", window.note.text())
        self.assertFalse(restored.can_point())
        window.close()
        self.assertFalse(restored.setup_needed)
        self.assertTrue(rig.pump(lambda: restored.overlay.visible, 3))

    def test_a_compatible_other_mode_is_not_blocked_by_automatic_setup(self):
        shell = self.everyday()
        shell.set_eye_mode("fast")
        self.assertTrue(rig.pump(lambda: shell.status()["action"] == "restore_mode", 6))
        self.assertEqual(shell.saved_mode(), "detail")
        self.assertIsNone(shell.setup_window)
        self.assertFalse(shell.can_point())
        shell.do("restore_mode")
        self.assertTrue(rig.pump(shell.can_point, 6))
        self.assertEqual(shell.eye_mode(), "detail")
        self.assertIsNone(shell.setup_window)

    def test_replug_while_in_the_other_mode_restores_after_identity_check(self):
        shell = self.everyday()
        shell.set_eye_mode("fast")
        self.assertTrue(rig.pump(lambda: shell.saved_mode() == "detail", 6))
        shell.quit()
        self.world.connection = lambda config: "new-" + config.device_instance_id[-4:]
        restored = self.shell()
        self.addCleanup(restored.quit)
        self.world.closed = {"left"}
        self.assertTrue(rig.pump(lambda: restored.setup_window and
                                 restored.setup_window.flow.match_phase == "waiting", 6))
        window = restored.setup_window
        self.assertIsNone(restored.saved_mode())
        self.assertTrue(rig.pump(lambda: window.pages["match"]["cards"]["right_eye"].view.view
                                 and window.pages["match"]["cards"]["right_eye"].view.view.pupil, 4))
        QTest.keyClick(window, Qt.Key.Key_1)
        self.world.closed.clear()
        self.assertTrue(rig.pump(lambda: restored.setup_window is None and restored.flyout.isVisible(), 5))
        self.assertEqual(restored.status()["action"], "restore_mode")
        restored.do("restore_mode")
        self.assertTrue(rig.pump(restored.can_point, 6))
        self.assertFalse(restored.stage.active)
