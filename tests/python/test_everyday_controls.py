"""What the wearer does in the tray menu, the flyout and Settings."""
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import app_rig as rig

import eyetrack_sdk
from eyetrack_sdk.status import Situation, Status, tray_status
from eyetrack_sdk.wearers import AppSettings, WearerDraft, WearerStore

try:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
except ImportError:
    pass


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

    def test_a_person_who_cannot_be_added_leaves_no_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            with (patch("eyetrack_sdk.calibration_store.write_json", side_effect=OSError("disk full")),
                  self.assertRaisesRegex(OSError, "disk full")):
                WearerDraft(WearerStore(folder), "Sam")
            self.assertEqual(os.listdir(folder), [])


class EverydayTests(rig.SavedWearerTest):
    def setUp(self):
        super().setUp()
        self.look_steadily()

    def test_repeated_settings_deletion_during_moving_dot_paint(self):
        from PySide6.QtCore import QEvent
        shell = self.everyday_start()
        window = next(iter(shell.overlay.windows.values()))
        for i in range(25):
            self.world.gaze_override = (.45 + .05 * (i % 3), .5)
            settings = shell.open_settings(("general", "cameras", "dot")[i % 3])
            self.app.processEvents()
            window.update()
            settings.close()
            self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            self.assertIsNone(shell.settings_window)
            window.repaint()
            self.assertTrue(window.isVisible())
        self.wait_for(shell.can_point, 3)

    def test_flyout_and_context_menu_never_apply_the_release_position(self):
        from PySide6.QtWidgets import QMenu

        from eyetrack_sdk.shell.tray import fill_menu
        shell = self.everyday_start()
        self.pointer.get = Mock(side_effect=AssertionError("menu coordinates read"))
        shell.open_flyout()
        QTest.mouseClick(shell.flyout.fix, Qt.MouseButton.LeftButton)
        self.assertIsNotNone(shell.pointer_actions.target)
        self.assertEqual(self.wearer.store.offset(), (0., 0.))
        shell.pointer_actions.target.reject()
        menu = QMenu()
        fill_menu(menu, shell)
        next(action for action in menu.actions() if action.text().startswith("Adjust dot")).trigger()
        panel = shell.pointer_actions.target
        self.wait_for(lambda: panel.target.isEnabled() and shell.can_point(), 4)
        self.assertEqual(self.wearer.store.offset(), (0., 0.))
        with patch.object(shell.controller, "fix_offset", wraps=shell.controller.fix_offset) as fix:
            QTest.keyClick(panel, Qt.Key.Key_Return)
            fix.assert_called_once()
        self.pointer.get.assert_not_called()
        self.assertIsNone(shell.pointer_actions.target)
        self.assertNotEqual(self.wearer.store.offset(), (0., 0.))
        shell.do("undo_offset")
        self.assertEqual(self.wearer.store.offset(), (0., 0.))
        self.assertEqual(shell.controller.fit.offset, (0., 0.))

    def test_a_start_removes_what_a_crash_left_of_a_new_person(self):
        wearers = WearerStore(self.data / "wearers")
        tmp = wearers.create("Tmp")
        crash = ("import os, sys; from eyetrack_sdk.wearers import WearerDraft, WearerStore; "
                 "draft = WearerDraft(WearerStore(sys.argv[1]), 'Sam'); os._exit(3)")
        package = str(Path(eyetrack_sdk.__file__).parents[1])
        self.assertEqual(subprocess.run([sys.executable, "-c", crash, str(wearers.root)],
                                        env={**os.environ, "PYTHONPATH": package}, check=False).returncode, 3)
        self.assertEqual([path.name for path in wearers.root.glob("*/*.json")], ["sam.json"])
        self.start_app(start=False)
        self.assertEqual({path.name for path in wearers.root.iterdir()},
                         {self.wearer.store.path.name, tmp.store.path.name})

    @unittest.skipUnless(sys.platform == "win32", "only Windows keeps a folder with an open file in place")
    def test_a_second_copy_of_the_app_leaves_a_person_who_is_being_added(self):
        first = self.start_app(start=False)
        first.wearers.adding = True
        first.wearers.begin("Sam")
        draft = first.wearers.draft
        self.addCleanup(draft.close)
        self.start_app(start=False)
        self.assertTrue(draft.wearer.store.path.is_file())
        draft.wearer.store.save({"eye_mode": "detail"}, {"calibration_id": 99})
        draft.commit(first.settings)
        self.assertEqual({wearer.name for wearer in first.wearers.saved.list()}, {"Sam", self.wearer.name})

    def test_duplicate_and_cancel_keep_the_old_profile_and_running_session(self):
        shell = self.everyday_start()
        session = shell.controller.cameras.runtime_id
        settings = shell.open_settings("wearers")
        setup = shell.open_setup(new_wearer=True)
        with self.assertRaisesRegex(ValueError, "saved"):
            shell.wearers.check_name("  priya  RAMAN  ")
        self.wait_for(lambda: setup.flow.plan is not None, 3)
        shell.setup.begin(setup.flow.plan, "Sam")
        self.assertFalse(shell.can_point())
        self.assertEqual(shell.wearers.current().id, self.wearer.id)
        self.assertEqual(len(shell.wearers.saved.list()), 1)
        setup.close()
        self.wait_for(shell.can_point, 4)
        self.assertEqual(shell.controller.cameras.runtime_id, session)
        self.assertEqual([w.id for w in shell.wearers.saved.list()], [self.wearer.id])
        self.assertEqual(settings.identity.text(), self.wearer.name)

    def test_delete_active_does_not_assume_remaining_person_is_wearing_it(self):
        shell = self.everyday_start()
        other = shell.wearers.saved.create("Sam")
        shell.wearers.delete(self.wearer.id)
        self.wait_for(lambda: shell.controller.cameras.stopped, 4)
        self.assertIsNone(shell.wearers.current())
        self.assertEqual(shell.status().action, "wearers")
        self.assertEqual(shell.wearers.saved.list()[0].id, other.id)
        self.assertFalse(shell.can_point())
        shell.quit()
        again = self.start_app()
        self.assertIsNone(again.wearers.current())
        self.assertEqual(again.settings_window.page, "wearers")
        self.assertIsNone(again.controller.cameras.runtime)

    def test_a_failed_delete_leaves_the_active_wearer_as_it_was(self):
        shell = self.everyday_start()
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
                self.wait_for(shell.can_point, 3)
        shell.wearers.delete(self.wearer.id)
        self.assertFalse(self.wearer.store.path.exists())
        self.assertIsNone(shell.wearers.name)
        self.assertEqual(AppSettings(shell.settings.path)["wearer"], "")

    def test_a_delete_that_could_not_be_undone_is_finished_by_a_second_try(self):
        from eyetrack_sdk.camera_settings import write_json
        shell = self.everyday_start()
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
        shell = self.start_app(start=False)
        shell.suspend_setup()
        shell.hotkey("pause")
        shell.hotkey("pause")
        self.assertEqual(shell.toast.title.text(), "Not set up")
        self.assertEqual(shell.toast.text.text(), shell.status().detail)
        self.wait(.3)
        self.assertTrue(shell.controller.cameras.stopped)

    def test_start_with_windows_shows_off_once_its_folder_is_gone(self):
        from test_tray_logic import FakeRegistry

        from eyetrack_sdk.hotkeys import StartWithWindows
        from eyetrack_sdk.shell.preferences import Preferences, start_command
        login = StartWithWindows(FakeRegistry())
        gone = self.data / "moved away"
        login.set(True, f'"{gone / "pythonw.exe"}" "{gone / "tools/eyetrack.pyw"}"')
        with patch.object(Preferences, "login_available", return_value=True):
            shell = self.start_app(login=login, start=False)
            self.assertFalse(shell.settings["start_at_login"])
            switch = shell.open_settings("general").body.login
            self.assertFalse(switch.isChecked())
            switch.click()
            self.assertEqual(login.command(), start_command())
            self.assertTrue(switch.isChecked())

    def test_mode_mismatch_offers_restore_and_refreshes_open_settings(self):
        shell = self.everyday_start()
        ui = shell.open_settings("cameras")
        shell.camera_mode.use("fast")
        self.wait_for(lambda: shell.status().action == "restore_mode", 6)
        ui.refresh()
        self.assertEqual(ui.body.mode.currentData(), "fast")
        self.assertIn("Wide", ui.body.recover.text())
        self.assertFalse(shell.can_point())
        ui.body.recover.click()
        self.wait_for(shell.can_point, 6)
        ui.refresh()
        self.assertEqual(ui.body.mode.currentData(), "detail")
        shell.hotkey("pause")
        ui.refresh()
        self.assertFalse(ui.body.mode.isEnabled())

    def test_the_open_wearers_page_follows_the_problem_and_its_fix(self):
        from PySide6.QtWidgets import QPushButton
        shell = self.everyday_start()
        shell.camera_mode.use("fast")
        self.wait_for(lambda: shell.status().action == "restore_mode", 6)
        ui = shell.open_settings("wearers")
        fixes = {"Switch to Wide", "Reconnect now"}

        def offered():
            ui.refresh()
            return fixes & {item.text() for item in ui.body.findChildren(QPushButton)}

        self.assertEqual(offered(), {"Switch to Wide"})
        self.world.plugged = False
        self.wait_for(lambda: shell.status().action == "reconnect", 6)
        self.assertEqual(offered(), {"Reconnect now"})
        self.world.plugged = True
        self.wait_for(lambda: shell.status().title == "Connecting", 6)
        self.assertEqual(offered(), set())
        self.wait_for(lambda: shell.status().action == "restore_mode", 6)
        self.assertEqual(offered(), {"Switch to Wide"})

    def test_mode_recovery_only_probes_a_trusted_otherwise_identical_fit(self):
        shell = self.everyday_start()
        store = shell.controller.fit.store
        fingerprint, mapping = store.load()
        shell.camera_mode.use("fast")
        self.wait_for(lambda: shell.status().action == "restore_mode", 6)
        self.assertIsNone(shell.setup_window)
        before = store.load(), store.offset()
        self.assertEqual(shell.camera_mode.saved(), "detail")
        self.assertEqual((store.load(), store.offset()), before)
        self.assertFalse(shell.controller.fit.usable)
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
        shell = self.everyday_start()
        shell.hotkeys.failed["toggle_dot"] = "conflict"
        shell.hotkey("toggle_dot")
        self.assertFalse(shell.overlay.visible)
        self.assertTrue(shell.controller.fit.usable)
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
        self.wait_for(shell.can_point, 3)
        self.pointer.set = Mock(return_value=False)
        self.assertIsNone(shell.pointer_actions.jump())
        self.assertIn("Windows", shell.toast.text.text())

    def test_launch_never_changes_login_without_explicit_choice(self):
        from eyetrack_sdk.shell.preferences import Preferences, start_command
        for existing in (None, "old launcher"):
            login = Mock(available=True)
            login.command.return_value = existing
            with patch.object(Preferences, "login_available", return_value=True):
                shell = self.start_app(login=login)
                self.wait_for(shell.can_point, 4)
                login.set.assert_not_called()
                self.assertEqual(shell.settings["start_at_login"], bool(existing))
                shell.quit()
        with patch.object(Preferences, "login_available", return_value=True):
            shell = self.start_app(login=login, start=False)
            shell.preferences.set_start_with_windows(True)
            login.set.assert_called_once_with(True, start_command())

    def test_keyboard_navigation_no_duplicate_switch_and_scrolling_survives_refresh(self):
        from eyetrack_sdk.shell.widgets import Segmented
        shell = self.everyday_start()
        shell.open_flyout()
        self.app.processEvents()
        self.assertIs(shell.flyout.focusWidget(), shell.flyout.dot_row)
        QTest.keyClick(shell.flyout.dot_row, Qt.Key.Key_Tab)
        self.assertIs(shell.flyout.focusWidget(), shell.flyout.fix)
        shell.flyout.hide()
        ui = shell.open_settings()
        ui.resize(700, 430)
        QTest.keyClick(ui.nav["general"], Qt.Key.Key_Down)
        self.assertEqual(ui.page, "dot")
        self.app.processEvents()
        self.assertTrue(all(w.accessibleName() for w in ui.findChildren(Segmented)))
        bar = ui.scroll_area.verticalScrollBar()
        bar.setValue(80)
        position = bar.value()
        ui.show_page("wearers")
        ui.show_page("dot")
        self.app.processEvents()
        self.assertEqual(bar.value(), position)
        self.assertEqual(ui.scroll_area.horizontalScrollBar().maximum(), 0)


class FirstRunSettingsTests(rig.NewWearerTest):
    def test_appearance_persists_and_dot_controls_keep_their_keyboard_actions(self):
        from eyetrack_sdk.shell import theme
        from eyetrack_sdk.shell.settings_pages import DotOptions
        from eyetrack_sdk.shell.widgets import Segmented
        from eyetrack_sdk.wearers import AppSettings
        ui = self.shell.open_settings()
        self.assertTrue(theme.current().dark)
        appearance = ui.findChild(Segmented)
        QTest.keyClick(appearance, Qt.Key.Key_Right)
        self.assertFalse(theme.current().dark)
        self.assertEqual(AppSettings(self.shell.settings.path)["appearance"], "light")
        QTest.keyClick(appearance, Qt.Key.Key_Left)
        self.assertTrue(theme.current().dark)
        ui.show_page("dot")
        controls = ui.findChildren(DotOptions)
        self.assertEqual(len(controls), 2)
        for control in controls:
            QTest.keyClick(control, Qt.Key.Key_Right)
        self.assertEqual(self.shell.settings["dot_size"], "large")
        self.assertEqual(self.shell.settings["dot_opacity"], "high")
        self.assertIsNone(self.shell.controller.cameras.runtime)


@rig.needs_qt
class FlyoutTests(unittest.TestCase):
    def setUp(self):
        rig.qt_app()

    def test_flyout_row_and_switch_each_toggle_exactly_once(self):
        from eyetrack_sdk.shell.flyout import Flyout, FlyoutModel
        flyout = Flyout()
        self.addCleanup(flyout.close)
        actions = []
        flyout.action.connect(actions.append)
        model = FlyoutModel(status=Status("Tracking", "success", "Both eyes"), wearer_name="Sam", failed={},
                            has_mapping=True, paused=False, setup_needed=False, motion=False, can_undo=False,
                            can_point=True, show_dot=True)
        flyout.update_view(model)
        QTest.keyClick(flyout.dot_row, Qt.Key.Key_Return)
        flyout.update_view(replace(model, show_dot=False))
        flyout.dot_switch.click()
        self.assertEqual(actions, ["toggle_dot", "toggle_dot"])
