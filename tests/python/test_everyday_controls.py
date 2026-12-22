"""Everyday shell interactions, using only a temporary simulated glasses rig."""
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import test_tray_app as rig

from eyetrack_sdk.status import Situation, tray_status
from eyetrack_sdk.wearers import AppSettings, WearerDraft, WearerStore


class RecoveryTests(unittest.TestCase):
    def test_suspect_fit_beats_missing_mapping_but_not_pause_or_connection(self):
        state = Situation(connection="connected", has_mapping=False, fit_suspect=True,
                          other_mode="Wide", dot_state="lost", lost_for_s=12)
        self.assertEqual(tray_status(state).action, "fit_screen")
        self.assertEqual(tray_status(replace(state, paused=True)).action, "resume")
        self.assertEqual(tray_status(replace(state, connection="error")).action, "reconnect")
        self.assertEqual(tray_status(replace(state, fit_suspect=False)).action, "restore_mode")

    def test_draft_is_not_a_profile_even_if_setup_is_interrupted_during_save(self):
        with tempfile.TemporaryDirectory() as folder:
            profiles = WearerStore(Path(folder) / "wearers")
            settings = AppSettings(Path(folder) / "settings.json")
            active = profiles.create("Sam")
            settings.set(wearer=active.id)
            draft = WearerDraft(profiles, "Sam!")
            try:
                self.assertNotEqual(active.id, draft.wearer.id)
                with self.assertRaises(OSError):
                    draft.commit(settings)
                draft.wearer.store.save({"eye_mode": "detail"}, {"calibration_id": 99})
                with patch("eyetrack_sdk.wearers.write_json", side_effect=OSError("disk full")):
                    with self.assertRaises(OSError):
                        draft.commit(settings)
                self.assertEqual(settings["wearer"], active.id)
                self.assertEqual([w.id for w in profiles.list()], [active.id])
                draft.commit(settings)
                self.assertEqual(settings["wearer"], draft.wearer.id)
                self.assertTrue(profiles.get(draft.wearer.id).has_mapping)
            finally:
                draft.close()


@unittest.skipIf(rig.QApplication is None, "PySide6 is not installed")
class EverydayTests(unittest.TestCase):
    shell = rig.TrayAppSimulationTests.shell
    everyday = rig.TrayAppSimulationTests.everyday

    @classmethod
    def setUpClass(cls):
        rig.setUpModule()

    def setUp(self):
        rig.TrayAppSimulationTests.setUp(self)
        self.world.gaze_override = (.5, .5)
        self.world.detection = {"left": 1., "right": 1.}

    def test_repeated_settings_deletion_during_moving_dot_paint(self):
        from PySide6.QtCore import QEvent
        shell = self.everyday()
        window = next(iter(shell.overlay.windows.values()))
        for i in range(25):
            self.world.gaze_override = (.45 + .05 * (i % 3), .5)
            settings = shell.open_settings(("general", "cameras", "dot")[i % 3])
            rig.APP.processEvents()
            window.update()
            settings.close()
            rig.APP.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            self.assertIsNone(shell.settings_window)
            window.repaint()
            self.assertTrue(window.isVisible())
        self.assertTrue(rig.pump(shell.can_point, 3))

    def test_flyout_and_context_menu_never_apply_the_release_position(self):
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QMenu

        from eyetrack_sdk.shell.tray import fill_menu
        shell = self.everyday()
        self.pointer.get = Mock(side_effect=AssertionError("menu coordinates read"))
        shell.open_flyout()
        QTest.mouseClick(shell.flyout.fix, rig.Qt.MouseButton.LeftButton)
        self.assertIsNotNone(shell.pointer_actions.target)
        self.assertEqual(self.wearer.store.offset(), (0., 0.))
        shell.pointer_actions.target.reject()
        menu = QMenu()
        fill_menu(menu, shell)
        next(action for action in menu.actions() if action.text().startswith("Adjust dot")).trigger()
        panel = shell.pointer_actions.target
        self.assertTrue(rig.pump(lambda: panel.target.isEnabled() and shell.can_point(), 4))
        self.assertEqual(self.wearer.store.offset(), (0., 0.))
        with patch.object(shell.controller, "fix_offset", wraps=shell.controller.fix_offset) as fix:
            QTest.keyClick(panel, rig.Qt.Key.Key_Return)
            fix.assert_called_once()
        self.pointer.get.assert_not_called()
        self.assertIsNone(shell.pointer_actions.target)
        self.assertNotEqual(self.wearer.store.offset(), (0., 0.))
        shell.do("undo_offset")
        self.assertEqual(self.wearer.store.offset(), (0., 0.))
        self.assertEqual(shell.controller.gaze_offset, (0., 0.))

    def test_duplicate_and_cancel_keep_the_old_profile_and_running_session(self):
        shell = self.everyday()
        session = shell.controller.runtime_id
        settings = shell.open_settings("wearers")
        setup = shell.open_setup(new_wearer=True)
        with self.assertRaisesRegex(ValueError, "saved"):
            shell.wearers.check_name("  priya  RAMAN  ")
        self.assertTrue(rig.pump(lambda: setup.flow.plan is not None, 3))
        shell.setup.begin(setup.flow.plan, "Sam")
        self.assertFalse(shell.can_point())
        self.assertEqual(shell.wearers.current().id, self.wearer.id)
        self.assertEqual(len(shell.wearers.saved.list()), 1)
        setup.close()
        self.assertTrue(rig.pump(shell.can_point, 4))
        self.assertEqual(shell.controller.runtime_id, session)
        self.assertEqual([w.id for w in shell.wearers.saved.list()], [self.wearer.id])
        self.assertEqual(settings.identity.text(), self.wearer.name)

    def test_delete_active_does_not_assume_remaining_person_is_wearing_it(self):
        shell = self.everyday()
        other = shell.wearers.saved.create("Sam")
        shell.wearers.delete(self.wearer.id)
        self.assertTrue(rig.pump(lambda: shell.controller.stopped, 4))
        self.assertIsNone(shell.wearers.current())
        self.assertEqual(shell.status().action, "wearers")
        self.assertEqual(shell.wearers.saved.list()[0].id, other.id)
        self.assertFalse(shell.can_point())
        shell.quit()
        again = self.shell()
        self.addCleanup(again.quit)
        self.assertIsNone(again.wearers.current())
        self.assertEqual(again.settings_window.page, "wearers")
        self.assertIsNone(again.controller.runtime)

    def test_a_failed_delete_leaves_the_active_wearer_as_it_was(self):
        shell = self.everyday()
        broken = {"the settings cannot be saved": patch("eyetrack_sdk.wearers.write_json",
                                                          side_effect=OSError("disk full")),
                  "the file cannot be removed": patch("eyetrack_sdk.calibration_store.CalibrationStore.delete",
                                                           side_effect=PermissionError("in use"))}
        for reason, fault in broken.items():
            with self.subTest(reason):
                with fault, self.assertRaises(OSError):
                    shell.wearers.delete(self.wearer.id)
                self.assertTrue(self.wearer.store.path.is_file())
                self.assertEqual(AppSettings(shell.settings.path)["wearer"], self.wearer.id)
                self.assertEqual((shell.settings["wearer"], shell.wearers.name), (self.wearer.id, self.wearer.name))
                self.assertTrue(rig.pump(shell.can_point, 3))
        shell.wearers.delete(self.wearer.id)
        self.assertFalse(self.wearer.store.path.exists())
        self.assertIsNone(shell.wearers.name)
        self.assertEqual(AppSettings(shell.settings.path)["wearer"], "")

    def test_a_delete_that_could_not_be_undone_is_finished_by_a_second_try(self):
        from eyetrack_sdk.camera_settings import write_json
        shell = self.everyday()
        saved = []

        def save_once(path, values):
            if saved:
                raise OSError("disk full")
            saved.append(values)
            write_json(path, values)

        with (patch("eyetrack_sdk.wearers.write_json", save_once),
              patch("eyetrack_sdk.calibration_store.CalibrationStore.delete", side_effect=PermissionError("in use")),
              self.assertLogs("eyetrack_sdk", "WARNING"), self.assertRaisesRegex(OSError, "in use")):
            shell.wearers.delete(self.wearer.id)
        shell.wearers.delete(self.wearer.id)
        self.assertFalse(self.wearer.store.path.exists())
        self.assertIsNone(shell.wearers.name)

    def test_resume_does_not_claim_to_connect_while_setup_is_needed(self):
        shell = self.shell(start=False)
        self.addCleanup(shell.quit)
        shell.suspend_setup()
        shell.hotkey("pause")
        shell.hotkey("pause")
        self.assertEqual(shell.toast.title.text(), "Not set up")
        self.assertEqual(shell.toast.text.text(), shell.status().detail)
        rig.pump(lambda: False, .3)
        self.assertTrue(shell.controller.stopped)

    def test_start_with_windows_shows_off_once_its_folder_is_gone(self):
        from test_tray_logic import FakeRegistry

        from eyetrack_sdk.hotkeys import StartWithWindows
        from eyetrack_sdk.shell.app import TrayApp
        from eyetrack_sdk.shell.preferences import Preferences, start_command
        login = StartWithWindows(FakeRegistry())
        gone = self.data / "moved away"
        login.set(True, f'"{gone / "pythonw.exe"}" "{gone / "tools/eyetrack.pyw"}"')
        with patch.object(Preferences, "login_available", return_value=True):
            shell = TrayApp(rig.APP, data_dir=self.data, simulate=self.world, login=login, tray=False, start=False)
            self.addCleanup(shell.quit)
            self.assertFalse(shell.settings["start_at_login"])
            switch = shell.open_settings("general").body.login
            self.assertFalse(switch.isChecked())
            switch.click()
            self.assertEqual(login.command(), start_command())
            self.assertTrue(switch.isChecked())

    def test_mode_mismatch_offers_restore_and_refreshes_open_settings(self):
        shell = self.everyday()
        ui = shell.open_settings("cameras")
        shell.camera_mode.use("fast")
        self.assertTrue(rig.pump(lambda: shell.status().action == "restore_mode", 6))
        ui.refresh()
        self.assertEqual(ui.body.mode.currentData(), "fast")
        self.assertIn("Wide", ui.body.recover.text())
        self.assertFalse(shell.can_point())
        ui.body.recover.click()
        self.assertTrue(rig.pump(shell.can_point, 6))
        ui.refresh()
        self.assertEqual(ui.body.mode.currentData(), "detail")
        shell.hotkey("pause")
        ui.refresh()
        self.assertFalse(ui.body.mode.isEnabled())

    def test_the_open_wearers_page_follows_the_problem_and_its_fix(self):
        from PySide6.QtWidgets import QPushButton
        shell = self.everyday()
        shell.camera_mode.use("fast")
        self.assertTrue(rig.pump(lambda: shell.status().action == "restore_mode", 6))
        ui = shell.open_settings("wearers")
        fixes = {"Switch to Wide", "Reconnect now"}

        def offered():
            ui.refresh()
            return fixes & {item.text() for item in ui.body.findChildren(QPushButton)}

        self.assertEqual(offered(), {"Switch to Wide"})
        self.world.plugged = False
        self.assertTrue(rig.pump(lambda: shell.status().action == "reconnect", 6))
        self.assertEqual(offered(), {"Reconnect now"})
        self.world.plugged = True
        self.assertTrue(rig.pump(lambda: shell.status().title == "Connecting", 6))
        self.assertEqual(offered(), set())
        self.assertTrue(rig.pump(lambda: shell.status().action == "restore_mode", 6))
        self.assertEqual(offered(), {"Switch to Wide"})

    def test_mode_recovery_only_probes_a_trusted_otherwise_identical_fit(self):
        shell = self.everyday()
        store = shell.controller.calibration_store
        fingerprint, mapping = store.load()
        shell.camera_mode.use("fast")
        self.assertTrue(rig.pump(lambda: shell.status().action == "restore_mode", 6))
        self.assertIsNone(shell.setup_window)
        before = store.load(), store.offset()
        self.assertEqual(shell.camera_mode.saved(), "detail")
        self.assertEqual((store.load(), store.offset()), before)
        self.assertFalse(shell.controller.has_mapping)
        writer = shell.wearers.saved.store(self.wearer.id)
        writer.save(fingerprint, {**mapping, "training": []})
        self.assertIsNone(shell.camera_mode.saved())
        writer.save({**fingerprint, "displays": []}, mapping)
        self.assertIsNone(shell.camera_mode.saved())
        if hasattr(writer, "quarantine"):
            writer.save(fingerprint, mapping)
            writer.save({**fingerprint, "detector": "unrelated"}, mapping)
            self.assertEqual(shell.camera_mode.saved(), "detail")
            self.assertEqual((store.load(), store.offset()), before)
            writer.quarantine(fingerprint["eyes"])
            self.assertIsNone(shell.camera_mode.saved())

    def test_hidden_is_not_paused_and_report_has_one_private_dot_state(self):
        shell = self.everyday()
        shell.hotkeys.failed["toggle_dot"] = "conflict"
        shell.hotkey("toggle_dot")
        self.assertFalse(shell.overlay.visible)
        self.assertTrue(shell.controller.has_mapping)
        self.assertIsNone(shell.pointer_actions.jump())
        self.assertIsNone(shell.pointer_actions.adjust())
        self.assertEqual(self.pointer.moves, [])
        report = shell.readings.report()
        self.assertNotIn("Gaze dot: left", report)
        self.assertIn("Gaze dot: hidden by choice", report)
        self.assertNotIn(self.wearer.name, report)
        self.assertNotIn("Ctrl+Alt+G", report)
        self.assertIn("Shortcut conflicts: toggle_dot", report)
        shell.hotkey("toggle_dot")
        self.assertTrue(rig.pump(shell.can_point, 3))
        self.pointer.set = Mock(return_value=False)
        self.assertIsNone(shell.pointer_actions.jump())
        self.assertIn("Windows", shell.toast.text.text())

    def test_head_timeout_holds_and_retry_never_enables_pointer_or_falls_back(self):
        def no_frame(timeout_ms):
            time.sleep(.01)
        self.world.scene = Mock()
        self.world.scene.read.side_effect = no_frame
        shell = self.everyday()
        ui = shell.open_settings("cameras")
        self.world.scene.read.assert_not_called()
        self.assertTrue(rig.pump(shell.can_point, 3))
        time.sleep(.105)
        self.assertFalse(shell.can_point())
        ui.body.motion.click()
        first = shell.head_movement.current()
        self.assertTrue(rig.pump(lambda: first.tags is not None, 3))
        shell.head_movement.deadline = 0
        self.assertTrue(rig.pump(lambda: not first.thread.is_alive() and shell.head_movement.alignment is None, 3))
        ui.refresh()
        self.assertTrue(ui.body.realign.isVisible())
        self.assertIn("timed out", ui.body.hint.text())
        self.assertTrue(shell.overlay.visible)
        self.assertFalse(shell.can_point())
        ui.body.realign.click()
        self.assertIsNotNone(shell.head_movement.alignment)
        self.assertIsNot(shell.head_movement.current(), first)
        self.assertIsNone(shell.pointer_actions.jump())
        self.assertIsNone(shell.pointer_actions.adjust())
        shell.head_movement.alignment.close()
        self.assertTrue(rig.pump(shell.can_point, 4))

    def test_a_silent_scene_camera_is_still_named_when_the_screen_check_times_out(self):
        from PySide6.QtWidgets import QLabel

        from eyetrack_sdk.head_motion import CAMERA_PROBLEM
        self.world.scene = Mock()
        self.world.scene.read.side_effect = lambda timeout_ms: time.sleep(.01)
        shell = self.everyday()
        self.assertTrue(rig.pump(shell.can_point, 3))
        with patch("eyetrack_sdk.head_motion.FIRST_IMAGE_S", .05):
            shell.head_movement.start()
            motion = shell.head_movement.current()
            self.assertTrue(rig.pump(lambda: motion.silent, 3))
        shell.head_movement.deadline = 0
        self.assertTrue(rig.pump(lambda: shell.head_movement.alignment is None, 3))
        self.assertEqual(shell.toast.text.text(), CAMERA_PROBLEM)
        self.assertEqual(shell.status().detail, CAMERA_PROBLEM)
        shell.open_flyout()
        self.assertIn(CAMERA_PROBLEM, [label.text() for label in shell.flyout.findChildren(QLabel)])

    def test_launch_never_changes_login_without_explicit_choice(self):
        from eyetrack_sdk.shell.app import TrayApp
        from eyetrack_sdk.shell.preferences import Preferences, start_command
        for existing in (None, "old launcher"):
            login = Mock(available=True)
            login.command.return_value = existing
            with patch.object(Preferences, "login_available", return_value=True):
                shell = TrayApp(rig.APP, data_dir=self.data, simulate=self.world, login=login, tray=False)
                self.addCleanup(shell.quit)
                self.assertTrue(rig.pump(shell.can_point, 4))
                login.set.assert_not_called()
                self.assertEqual(shell.settings["start_at_login"], bool(existing))
                shell.quit()
        with patch.object(Preferences, "login_available", return_value=True):
            shell = TrayApp(rig.APP, data_dir=self.data, simulate=self.world, login=login, tray=False, start=False)
            self.addCleanup(shell.quit)
            shell.preferences.set_start_with_windows(True)
            login.set.assert_called_once_with(True, start_command())

    def test_keyboard_navigation_no_duplicate_switch_and_scrolling_survives_refresh(self):
        from PySide6.QtTest import QTest

        from eyetrack_sdk.shell.widgets import Segmented
        shell = self.everyday()
        shell.open_flyout()
        rig.APP.processEvents()
        self.assertIs(shell.flyout.focusWidget(), shell.flyout.dot_row)
        QTest.keyClick(shell.flyout.dot_row, rig.Qt.Key.Key_Tab)
        self.assertIs(shell.flyout.focusWidget(), shell.flyout.fix)
        shell.flyout.hide()
        ui = shell.open_settings()
        ui.resize(700, 430)
        QTest.keyClick(ui.nav["general"], rig.Qt.Key.Key_Down)
        self.assertEqual(ui.page, "dot")
        rig.APP.processEvents()
        self.assertTrue(all(w.accessibleName() for w in ui.findChildren(Segmented)))
        bar = ui.scroll_area.verticalScrollBar()
        bar.setValue(80)
        position = bar.value()
        ui.show_page("wearers")
        ui.show_page("dot")
        rig.APP.processEvents()
        self.assertEqual(bar.value(), position)
        self.assertEqual(ui.scroll_area.horizontalScrollBar().maximum(), 0)
