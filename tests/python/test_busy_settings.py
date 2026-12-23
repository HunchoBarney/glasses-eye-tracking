"""Saved settings that Windows will not open for a moment, because another program holds the file."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import app_rig as rig
from busy_file import busy

from eyetrack_sdk.camera_plan import CameraPlan
from eyetrack_sdk.camera_settings import CameraSettings
from eyetrack_sdk.errors import FaultCode
from eyetrack_sdk.sim import EYE_DEVICES
from eyetrack_sdk.wearers import AppSettings

SECOND = 1_000_000_000


class BusySettingsTests(rig.SavedWearerTest):
    def setUp(self):
        super().setUp()
        self.look_steadily()
        AppSettings(self.data / "settings.json").set(wearer=self.wearer.id, appearance="light", dot_size="large")
        self.cameras().set_mode("detail")
        self.saved = {name: self.data / name for name in ("settings.json", "cameras.json", "cameras.settings.json")}
        self.saved["the wearer's file"] = self.wearer.store.path

    def cameras(self):
        return CameraSettings(self.data / "cameras.json", self.world.cameras, read_connection=self.world.connection)

    def notices(self):
        from PySide6.QtWidgets import QMessageBox
        return [window for window in self.app.topLevelWidgets()
                if isinstance(window, QMessageBox) and window.isVisible()]

    def start_while_busy(self, path, seconds):
        """Start the app and free the file after this long. Gives the app and every notice it showed."""
        shown = []
        with busy(path) as release, self.assertLogs("eyetrack_sdk", "WARNING"):
            for ms in range(100, int(seconds * 1000), 100):
                self.clock.add(self.clock.ns + ms * 1_000_000, lambda: shown.extend(self.notices()))
            self.clock.add(self.clock.ns + int(seconds * SECOND), release)
            shell = self.start_app()
        self.assertEqual(self.notices(), [])
        return shell, [f"{notice.text()} {notice.informativeText()}" for notice in dict.fromkeys(shown)]

    def test_a_short_wait_at_the_start_loses_nothing_and_says_nothing(self):
        for name, path in self.saved.items():
            before = {each: file.read_bytes() for each, file in self.saved.items()}
            with self.subTest(name):
                shell, notices = self.start_while_busy(path, .5)
                self.assertEqual(notices, [])
                self.wait_for(shell.can_point, 5)
                self.assertIsNone(shell.setup_window)
                self.assertEqual(shell.wearers.name, self.wearer.name)
                self.assertEqual({each: file.read_bytes() for each, file in self.saved.items()}, before)
                shell.toggle_dot()
                shell.toggle_dot()
                shell.quit()
                kept = AppSettings(self.saved["settings.json"])
                self.assertEqual((kept["wearer"], kept["appearance"], kept["dot_size"]),
                                 (self.wearer.id, "light", "large"))

    def test_one_refused_read_of_the_wearers_file_changes_nothing_at_the_start(self):
        from eyetrack_sdk.shell import app
        path, open_file, refused = self.saved["the wearer's file"], Path.open, 0
        while True:
            reads = []

            def opened(file, *options, **more):
                if file == path:
                    reads.append(file)
                    if len(reads) == refused + 1:
                        raise PermissionError(13, "busy")
                return open_file(file, *options, **more)

            with patch.object(Path, "open", opened), patch.object(app.logger, "warning"):
                shell = self.start_app()
            if len(reads) <= refused:
                break
            refused += 1
            with self.subTest(read=refused):
                self.assertIsNone(shell.setup_window)
                self.assertEqual(shell.wearers.name, self.wearer.name)
            shell.quit()
        self.assertGreater(refused, 0)

    def test_a_long_wait_is_explained_and_ends_by_itself(self):
        shell, notices = self.start_while_busy(self.saved["settings.json"], 5)
        words = ("EyeTrack can’t open its settings yet. Another app may be using them. "
                 "EyeTrack starts as soon as they are free.")
        self.assertEqual(notices, [words])
        self.wait_for(shell.can_point, 5)
        self.assertEqual(shell.wearers.name, self.wearer.name)

    def test_closing_the_notice_quits_and_leaves_the_file_alone(self):
        path = self.saved["settings.json"]
        before = path.read_bytes()

        def press_quit():
            self.notices()[0].buttons()[0].click()

        self.clock.add(self.clock.ns + 2 * SECOND, press_quit)
        with busy(path), self.assertLogs("eyetrack_sdk", "WARNING"), self.assertRaises(SystemExit):
            self.start_app()
        self.assertEqual(path.read_bytes(), before)

    def test_the_tray_icon_waits_until_every_saved_file_is_open(self):
        from eyetrack_sdk.shell import app
        for name, path in self.saved.items():
            with (self.subTest(name), busy(path) as release, self.assertLogs("eyetrack_sdk", "WARNING"),
                  patch.object(app.QSystemTrayIcon, "isSystemTrayAvailable", return_value=True),
                  patch.object(app, "Tray") as tray):
                self.clock.add(self.clock.ns + SECOND // 4, lambda: self.assertFalse(tray.called))
                self.clock.add(self.clock.ns + SECOND // 2, release)
                shell = self.start_app(tray=True, start=False)
                tray.assert_called_once_with(shell)
                shell.quit()

    def test_reconnecting_waits_for_the_camera_settings_and_keeps_the_confirmed_eyes(self):
        for name in ("cameras.json", "cameras.settings.json"):
            with self.subTest(name):
                shell = self.everyday_start()
                before = self.saved[name].read_bytes()
                with busy(self.saved[name]):
                    shell.restart_cameras()
                    self.wait_for(lambda: shell.status().title == "Can’t open the camera settings", 4)
                    self.assertEqual(shell.controller.fault.code, FaultCode.SETTINGS_BUSY)
                    self.wait_for(lambda: "Another app may be using them" in shell.toast.text.text(), 1)
                self.wait_for(shell.can_point, 12)
                self.assertIsNone(shell.setup_window)
                self.assertEqual(self.saved[name].read_bytes(), before)
                shell.quit()

    def test_a_mode_that_cannot_be_saved_says_so_without_a_path(self):
        shell = self.everyday_start()
        with busy(self.saved["cameras.settings.json"]):
            shell.camera_mode.use("fast")
        self.assertEqual(shell.toast.title.text(), "Camera mode not changed")
        self.assertEqual(shell.toast.text.text(),
                         "Could not save the camera settings. Another app may be using them. Try again.")
        self.assertEqual((shell.camera_mode.current(), self.cameras().eye_mode), ("detail", "detail"))

    def test_the_way_back_to_the_saved_mode_waits_for_the_wearers_file(self):
        shell = self.everyday_start()
        with busy(self.saved["the wearer's file"]), self.assertLogs("eyetrack_sdk", "WARNING"):
            shell.camera_mode.use("fast")
            self.wait_for(lambda: shell.controller.cameras.runtime and shell.setup.assignment_confirmed(), 6)
            self.wait(1)
            self.assertIsNone(shell.setup_window, "nobody knows yet that a new fit is needed")
        self.wait_for(lambda: shell.status().action == "restore_mode", 1)
        self.assertIsNone(shell.setup_window)
        shell.do("restore_mode")
        self.wait_for(shell.can_point, 6)

    def test_matched_eyes_wait_for_the_wearers_file_before_a_new_fit_is_asked_for(self):
        shell = self.everyday_start()
        shell.camera_mode.use("fast")
        self.wait_for(lambda: shell.status().action == "restore_mode", 6)
        window = shell.open_setup("match")
        self.wait_for(lambda: window.flow.match_phase == "waiting", 4)
        with busy(self.saved["the wearer's file"]):
            window.flow.match_left("left_eye", self.clock.ns)
            self.wait(2)
            self.assertIs(window.stack.currentWidget(), window.match_page)
        self.wait_for(lambda: shell.setup_window is None, 1)
        self.assertEqual(shell.status().action, "restore_mode")

    def test_setup_never_replaces_a_camera_list_it_could_not_read(self):
        shell = self.start_app(start=False)
        cameras = {camera.device_id: camera for camera in self.world.cameras()}
        before = self.saved["cameras.json"].read_bytes()
        with (busy(self.saved["cameras.json"]), patch("eyetrack_sdk.camera_settings.os.replace") as replace,
              self.assertLogs("eyetrack_sdk", "WARNING"), self.assertRaisesRegex(OSError, "Could not save")):
            shell.setup.begin(CameraPlan(tuple(cameras[device] for device in EYE_DEVICES)), self.wearer.name)
        self.assertNotIn("cameras.json", [call.args[1].name for call in replace.call_args_list])
        self.assertEqual(self.saved["cameras.json"].read_bytes(), before)

    def test_setup_keeps_looking_while_the_camera_list_is_busy(self):
        shell = self.start_app(start=False)
        with busy(self.saved["cameras.json"]):
            window = shell.open_setup("setup")
            self.wait(2)
            self.assertIsNone(window.flow.plan)
            self.assertIsNone(window.flow.error)
        self.wait_for(lambda: window.flow.plan is not None, 2)
        self.assertTrue(window.flow.plan.from_profile)

    def test_a_busy_file_cannot_make_the_same_person_twice(self):
        shell = self.start_app(start=False)
        other = shell.wearers.saved.create("Sam")
        window = shell.open_setup(new_wearer=True)
        self.wait_for(window.next.isEnabled, 3)
        page = window.pages["connect"]
        page.name.setText(self.wearer.name)
        with busy(self.saved["the wearer's file"]):
            window.next.click()
            self.assertEqual(window.flow.step, "connect")
            self.assertEqual(page.problem.text(),
                             "Can’t check the saved names yet. Another app may be using them. Try again.")
            with self.assertRaisesRegex(OSError, "Try again"):
                shell.wearers.saved.create(self.wearer.name)
            self.assertEqual(shell.wearers.saved.create("Sam").id, other.id, "Sam's own file can be read")
        window.next.click()
        self.assertIn("That name is saved.", page.problem.text())
        page.name.setText("Someone new")
        window.next.click()
        self.assertEqual(window.flow.step, "match")
        self.assertEqual({wearer.name for wearer in shell.wearers.saved.list()}, {self.wearer.name, "Sam"})

    def test_nobody_is_selected_whose_file_cannot_be_saved(self):
        shell = self.everyday_start()
        other = shell.wearers.saved.create("Sam").store.path
        good = other.read_text()

        def refused(reason):
            with self.subTest(reason), self.assertLogs("eyetrack_sdk", "WARNING"):
                shell.wearers.use("sam")
                self.assertEqual(shell.toast.title.text(), "Could not switch wearer")
                self.assertEqual((shell.settings["wearer"], shell.wearers.name), (self.wearer.id, self.wearer.name))
                self.wait_for(shell.can_point, 3)
            shell.toast.title.clear()

        with busy(other):
            refused("busy")
        newer = good.replace('"version": 1', '"version": 2')
        for reason, text in ("damaged", "{broken"), ("from a newer version", newer):
            other.write_text(text)
            refused(reason)
            self.assertEqual(other.read_text(), text)
        other.write_text(good)
        shell.wearers.use("sam")
        self.assertEqual(shell.settings["wearer"], "sam")

    def test_a_damaged_file_is_not_mistaken_for_a_busy_one(self):
        self.saved["settings.json"].write_text("{broken")
        with self.assertLogs("eyetrack_sdk", "WARNING") as log:
            shell = self.start_app()
        self.assertIn("settings.json is damaged", "".join(log.output))
        self.assertEqual(shell.wearers.name, self.wearer.name, "the only saved person")
        shell.toggle_dot()
        self.assertFalse(json.loads(self.saved["settings.json"].read_text())["show_dot"])


@rig.needs_qt
class SingleInstanceTests(unittest.TestCase):
    def test_two_starts_at_the_same_moment_leave_one_running(self):
        from eyetrack_sdk.shell import app
        rig.qt_app()
        name = f"EyeTrack-test-{id(self)}"
        with patch.object(app.QLocalSocket, "waitForConnected", return_value=False):  # Neither one listens yet.
            first, second = app._single_instance(name), app._single_instance(name)
        self.addCleanup(first.close)
        self.assertTrue(first.isListening())
        self.assertIsNone(second)


if __name__ == "__main__":
    unittest.main()
