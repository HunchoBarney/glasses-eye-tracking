"""Setup and reconnection on simulated cameras."""
from dataclasses import replace
from unittest.mock import patch

import app_rig as rig

try:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
except ImportError:
    pass


class GuidedSetupTests(rig.NewWearerTest):
    def open_match_page(self):
        self.assertIsNone(self.shell.controller.cameras.runtime)
        self.assertFalse(self.flow.name)
        QTest.keyClick(self.window.pages["connect"].name, Qt.Key.Key_Return)
        self.wait_for(lambda: self.flow.match_phase == "waiting" and
                      all(panel.view.view and panel.view.view.pupil for panel in self.cards.values()), 6)
        self.assertEqual(self.shell.wearers.current().name, "Wearer 1")

    @property
    def cards(self):
        return self.window.pages["match"].cards

    def choose_left(self):
        self.world.closed = {"left"}
        self.wait_for(lambda: self.flow.match_phase == "waiting" and self.cards["left_eye"].choose.isEnabled()
                      and not self.cards["left_eye"].view.view.pupil and self.cards["right_eye"].view.view.pupil, 6)
        QTest.keyClick(self.window, Qt.Key.Key_1)
        self.assertTrue(self.shell.setup.assignment_confirmed())
        self.world.closed.clear()

    def test_optional_name_and_enter_from_the_initial_focus(self):
        window = self.window
        self.app.processEvents()
        name = window.pages["connect"].name
        self.assertFalse(name.isVisible())
        self.assertIsNone(self.shell.controller.cameras.runtime)
        QTest.keyClick(window.focusWidget(), Qt.Key.Key_Return)
        self.assertEqual(self.flow.step, "match")
        self.assertEqual(self.shell.wearers.current().name, "Wearer 1")

    def test_cancelling_name_returns_to_automatic_naming(self):
        self.app.processEvents()
        name = self.window.pages["connect"].name
        self.window.rename.click()
        self.assertTrue(name.hasFocus())
        QTest.keyClicks(name, "Sam")
        self.assertEqual(self.flow.name, "Sam")
        self.window.rename.click()
        self.assertFalse(name.isVisible())
        self.assertFalse(self.flow.name)
        self.assertIsNone(self.shell.controller.cameras.runtime)

    def test_first_run_keyboard_scope_precedes_camera_consent(self):
        shell = self.shell
        controller = shell.controller
        first = controller.displays[0]
        second = replace(first, identity="other", left=first.width, primary=False)

        controller.update_displays([first, second])
        self.window.resize(544, 360)
        self.window.tick(self.clock.ns)
        self.app.processEvents()
        self.assertTrue(self.window.options.scope.isVisible())
        self.assertIn("10 dots", self.window.note.text())
        self.assertEqual(self.window.scroll_area.horizontalScrollBar().maximum(), 0)
        QTest.keyClick(self.window.options.scope, Qt.Key.Key_Right)
        self.assertIn("21 dots", self.window.note.text())
        self.assertIn(f"{controller.fit.plan('all').seconds} seconds", self.window.note.text())
        self.assertIsNone(controller.cameras.runtime)
        QTest.keyClick(self.window.options.scope, Qt.Key.Key_Return)
        self.assertEqual(self.flow.step, "match")
        self.assertEqual(self.window.options.fit_scope, "all")
        self.assertFalse(shell.stage.active)

    def test_compact_picture_choices_fit_without_scrolling(self):
        self.window.resize(544, 360)
        self.app.processEvents()
        QTest.keyClick(self.window, Qt.Key.Key_Return)
        cards = self.window.pages["match"].cards
        self.wait_for(lambda: self.flow.match_phase == "waiting" and
                      all(panel.choose.isEnabled() for panel in cards.values()), 6)
        self.app.processEvents()
        self.assertEqual(self.window.scroll_area.horizontalScrollBar().maximum(), 0)
        self.assertEqual(self.window.scroll_area.verticalScrollBar().maximum(), 0)
        for i, panel in enumerate(cards.values(), 1):
            self.assertTrue(panel.choose.isVisible())
            self.assertEqual(panel.view.accessibleName(), f"Picture {i} camera view")

    def test_one_sided_dropout_never_swaps_and_open_eye_choice_is_rejected(self):
        self.open_match_page()
        self.wait_for(lambda: sum(found for _, found in self.flow.matcher.samples["right_eye"]) >= 8, 6)
        self.world.detection["right"] = 0
        self.wait_for(lambda: self.flow.matcher.closed_eye(self.clock.ns) == "right_eye", 6)
        self.world.detection["right"] = 1
        self.wait_for(lambda: self.cards["right_eye"].choose.isEnabled() and self.cards["right_eye"].view.view.pupil, 6)
        self.assertEqual(self.flow.match_phase, "waiting")
        self.assertFalse(self.shell.setup.assignment_confirmed())
        runtime = self.shell.controller.cameras.runtime
        generation = runtime.generation
        QTest.mouseClick(self.cards["right_eye"].view, Qt.MouseButton.LeftButton)
        self.assertIn("open", self.flow.error)
        self.assertFalse(self.shell.setup.assignment_confirmed())
        self.assertEqual(runtime.generation, generation)
        self.choose_left()
        self.assertEqual(runtime.physical("left_eye"), "left")

    def test_discovery_counts_one_hotplug_and_extra_cameras_without_capture(self):
        _, first, second, scene = self.world.cameras()
        for cameras, message in (((), "No glasses"), ((first,), "One camera"), ((first, scene), "No matching"),
                                 ((first, second, replace(first, device_id=first.device_id + "2")), "Which cameras")):
            with self.subTest(count=len(cameras)):
                self.world.cameras = lambda: cameras
                self.window.pages["connect"].retry.click()
                self.assertIn(message, self.window.pages["connect"].status.text())
                self.assertFalse(self.window.next.isEnabled())
        self.world.cameras = lambda: (first, second, scene)
        self.wait_for(self.window.next.isEnabled, 6)
        self.assertIsNone(self.shell.controller.cameras.runtime)

    def test_exchanged_roles_with_no_compatible_map_offer_fit_not_a_dead_end(self):
        self.world.devices = {key: "left" if side == "right" else "right" for key, side in self.world.devices.items()}
        self.window.close()
        self.shell.setup.begin(self.flow.plan, "Alex")
        self.window = self.shell.open_setup("match")
        self.flow = self.window.flow
        self.world.closed = {"left"}
        self.wait_for(lambda: self.flow.match_phase == "waiting" and self.cards["right_eye"].choose.isEnabled()
                      and self.cards["left_eye"].view.view.pupil, 6)
        QTest.mouseClick(self.cards["right_eye"].view, Qt.MouseButton.LeftButton)
        self.assertEqual(self.flow.match_phase, "swapping")
        self.world.closed.clear()
        self.wait_for(lambda: self.flow.step == "fit" and self.window.next.isEnabled(), 6)
        self.assertEqual(self.shell.controller.cameras.runtime.physical("left_eye"), "left")
        self.assertEqual(self.window.next.text(), "Start screen fit")
        self.assertFalse(self.shell.stage.active)
        self.window.next.click()
        self.assertTrue(self.shell.stage.active)

    def test_countdown_can_be_stopped_and_keyboard_pupil_correction_resets_readiness(self):
        self.open_match_page()
        self.choose_left()
        self.wait_for(lambda: self.flow.ready_since is not None, 6)
        self.window.next.click()
        self.assertFalse(self.flow.auto_start)
        self.assertIsNone(self.flow.ready_since)
        self.wait_for(self.window.next.isEnabled, 6)
        self.assertFalse(self.shell.stage.active)
        self.assertNotIn("around", self.window.pages["fit"].heading.text())
        view = self.window.pages["fit"].cards["left_eye"].view
        view.setFocus()
        generation = self.shell.controller.cameras.runtime.generation
        QTest.keyClick(view, Qt.Key.Key_Right)
        self.assertLess(view.aim[0], view.view.pupil["x"])
        QTest.keyClick(view, Qt.Key.Key_Return)
        self.assertGreater(self.shell.controller.cameras.runtime.generation, generation)
        self.assertIsNone(self.flow.fit_status)

    def test_disconnect_during_fit_recovers_in_place_without_reopening_setup(self):
        self.open_match_page()
        self.choose_left()
        self.wait_for(lambda: self.shell.stage.active, 10)
        self.world.plugged = False
        self.wait_for(lambda: self.shell.controller.cameras.state == "error", 6)
        self.epoch += 1
        self.world.plugged = True
        self.wait_for(lambda: self.flow.step == "match" and self.flow.match_phase == "waiting", 6)
        resumed = self.shell.controller.cameras.runtime_id
        self.shell.do("match")
        self.assertIs(self.shell.setup_window, self.window)
        self.choose_left()
        self.wait_for(lambda: self.flow.step == "screen" and self.window.next.isEnabled(), 6)
        self.assertEqual(self.shell.controller.cameras.runtime_id, resumed)
        self.assertEqual(self.window.next.text(), "Try again")
        self.window.next.click()
        self.assertTrue(self.shell.stage.active)

    def test_auto_close_after_success_but_not_after_save_failure(self):
        self.flow.step = "done"
        now = self.clock.ns
        with patch.object(type(self.shell.controller.fit), "saved", False):
            self.window.tick(now)
            self.window.tick(now + 4_000_000_000)
            self.app.processEvents()
            self.assertTrue(self.window.isVisible())
            self.assertIn("not saved", self.window.note.text())
        self.window.tick(now + 5_000_000_000)
        self.window.tick(now + 9_000_000_000)
        self.wait_for(lambda: self.shell.setup_window is None, 6)
        self.assertTrue(self.flow.successful)


class ReturningSetupTests(rig.SavedWearerTest):
    def setUp(self):
        super().setUp()
        self.look_steadily()
        self.world.autopilot = lambda *_: None

    def assert_recheck(self, shell):
        self.wait_for(lambda: shell.setup_window and shell.setup_window.flow.step == "screen"
                      and shell.setup_window.next.isEnabled(), 6)
        window = shell.setup_window
        self.assertTrue(shell.controller.fit.suspect)
        self.assertFalse(shell.controller.fit.usable)
        self.assertFalse(shell.can_point())
        self.assertTrue(shell.overlay.visible)
        self.assertIn("may have moved", window.pages["screen"].message.text())
        self.assertIn("Up to 10 dots", window.note.text())
        self.assertFalse(shell.stage.active)
        return window

    def test_suspect_fit_has_an_explicit_start_and_a_bounded_estimate(self):
        shell = self.everyday_start()
        self.world.arm["left"] = (30, 0)
        window = self.assert_recheck(shell)
        self.assertIsNone(self.wearer.store.load())
        window.close()
        self.assertTrue(shell.overlay.visible)
        shell.quit()
        self.world.arm["left"] = (0, 0)
        restored = self.start_app()
        window = self.assert_recheck(restored)
        window.next.click()
        self.assertTrue(restored.stage.active)
        restored.stage.cancelled()
        self.wait_for(lambda: window.isVisible() and window.next.isEnabled(), 5)
        self.assertIn("Up to 10 dots", window.note.text())
        self.assertFalse(restored.can_point())
        window.close()
        self.assertFalse(restored.setup_needed)
        self.wait_for(lambda: restored.overlay.visible, 3)

    def test_a_compatible_other_mode_is_not_blocked_by_automatic_setup(self):
        shell = self.everyday_start()
        shell.camera_mode.use("fast")
        self.wait_for(lambda: shell.status().action == "restore_mode", 6)
        self.assertEqual(shell.camera_mode.saved(), "detail")
        self.assertIsNone(shell.setup_window)
        self.assertFalse(shell.can_point())
        shell.do("restore_mode")
        self.wait_for(shell.can_point, 6)
        self.assertEqual(shell.camera_mode.current(), "detail")
        self.assertIsNone(shell.setup_window)

    def test_replug_while_in_the_other_mode_restores_after_identity_check(self):
        shell = self.everyday_start()
        shell.camera_mode.use("fast")
        self.wait_for(lambda: shell.camera_mode.saved() == "detail", 6)
        shell.quit()
        self.world.connection = lambda config: "new-" + config.device_instance_id[-4:]
        restored = self.start_app()
        self.world.closed = {"left"}
        self.wait_for(lambda: restored.setup_window and
                      restored.setup_window.flow.match_phase == "waiting", 6)
        window = restored.setup_window
        self.assertIsNone(restored.camera_mode.saved())
        self.wait_for(lambda: window.pages["match"].cards["right_eye"].view.view
                      and window.pages["match"].cards["right_eye"].view.view.pupil, 4)
        QTest.keyClick(window, Qt.Key.Key_1)
        self.world.closed.clear()
        self.wait_for(lambda: restored.setup_window is None and restored.flyout.isVisible(), 5)
        self.assertEqual(restored.status().action, "restore_mode")
        restored.do("restore_mode")
        self.wait_for(restored.can_point, 6)
        self.assertFalse(restored.stage.active)
