"""Small things in the tray app that the wearer would notice, and that no other test notices when they break."""
import os
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import app_rig as rig

from eyetrack_sdk.app_controller import CommandError
from eyetrack_sdk.onboarding import CameraPlan
from eyetrack_sdk.status import Situation, Status, tray_status


@rig.needs_qt
class NoticeTests(unittest.TestCase):
    """A problem is announced once, and again only after it was over."""

    def setUp(self):
        from eyetrack_sdk.shell.notices import Notices
        place = patch("eyetrack_sdk.shell.notices.tray_place", return_value=(None, None))
        place.start()
        self.addCleanup(place.stop)
        self.shell = Mock()
        self.notices = Notices(self.shell)

    def titles(self, *situations):
        self.shell.toast.notify.reset_mock()
        for now in situations:
            self.notices.follow(now, tray_status(now))
        return [call.args[0] for call in self.shell.toast.notify.call_args_list]

    def test_lost_eyes(self):
        fine = Situation(connection="connected", has_mapping=True, dot_state="tracking")
        lost = replace(fine, dot_state="lost", lost_for_s=60)
        self.assertEqual(self.titles(fine, lost, lost, lost), ["Can't see your eyes"])
        self.assertEqual(self.titles(fine, lost), ["Can't see your eyes"])

    def test_eyes_lost_again_after_they_were_found(self):
        fine = Situation(connection="connected", has_mapping=True, dot_state="tracking")
        lost = replace(fine, dot_state="lost", lost_for_s=60)
        self.assertEqual(len(self.titles(fine, lost, fine, lost)), 2)

    def test_the_offer_to_change_the_camera_mode_goes_once_it_no_longer_helps(self):
        now = Situation(connection="connected", has_mapping=True, dot_state="tracking")
        for action, hidden in (("restore_mode", False), ("", True)):
            self.notices.other_mode("fast")
            self.shell.toast.hide.reset_mock()
            self.notices.follow(now, replace(tray_status(now), action=action))
            self.assertEqual(self.shell.toast.hide.called, hidden)

    def test_a_head_movement_preview_that_lost_the_screen(self):
        fine = Situation(connection="connected", has_mapping=True, dot_state="tracking", motion=True)
        lost = replace(fine, dot_state="lost", lost_for_s=60, motion_problem="Lost the screen.")
        self.assertEqual(self.titles(fine, lost, lost), ["Gaze on hold"])


class StartTests(rig.SavedWearerTest):
    def test_without_a_data_folder_the_app_uses_the_wearers_own(self):
        with patch.dict(os.environ, {"APPDATA": str(self.data), "XDG_CONFIG_HOME": str(self.data)}):
            shell = self.start_app(data_dir=None, start=False)
        self.assertEqual(shell.settings.path, self.data / "EyeTrack" / "settings.json")

    def test_a_camera_list_that_windows_refused_once_is_no_longer_a_problem_when_it_works(self):
        cameras = self.start_app(start=False).cameras
        with patch.object(cameras, "sim", None), patch.object(cameras, "plugged_in", side_effect=[OSError("busy"), ()]):
            for refused in (True, False):
                self.assertIsNone(cameras.scan())
                cameras._scan.exception()
                self.assertEqual(cameras.scan(), ())
                self.assertEqual(cameras.scan_problem is not None, refused)

    def test_choosing_the_camera_mode_in_use_does_not_restart_the_cameras(self):
        shell = self.everyday_start()
        with patch.object(shell.controller, "set_camera_mode") as restart:
            shell.camera_mode.use(shell.camera_mode.current())
            restart.assert_not_called()


class RefusalTests(rig.SavedWearerTest):
    """What the wearer asked for and did not get is said, never ignored."""

    def setUp(self):
        super().setUp()
        self.shell = self.everyday_start()
        said = patch.object(self.shell.notices, "notify")
        self.notify = said.start()
        self.addCleanup(said.stop)

    def assert_said(self, title):
        self.assertEqual([call.args[0] for call in self.notify.call_args_list], [title])

    def test_a_camera_mode_that_cannot_be_used(self):
        with patch.object(self.shell.controller, "set_camera_mode", side_effect=CommandError("Busy.")):
            self.shell.camera_mode.use("fast")
        self.assert_said("Camera mode not changed")

    def test_a_saved_fit_that_is_gone(self):
        with patch.object(self.shell.camera_mode, "saved", return_value=None):
            self.shell.camera_mode.restore()
        self.assert_said("Saved fit unavailable")

    def test_a_head_movement_preview_without_a_dot(self):
        with patch.dict(self.shell.settings.values, show_dot=False):
            self.shell.head_movement.start()
        self.assert_said("Preview unavailable")


class MenuTests(rig.SavedWearerTest):
    def test_the_adjustment_can_be_undone_only_after_one(self):
        from eyetrack_sdk.shell.flyout import Flyout, FlyoutModel
        flyout = Flyout()
        self.addCleanup(flyout.close)
        for can_undo in (False, True):
            flyout.update_view(FlyoutModel(
                status=Status("Tracking", "success", ""), wearer_name="Sam", failed={}, has_mapping=True, paused=False,
                setup_needed=False, motion=False, can_undo=can_undo, can_point=True, show_dot=True))
            commands = [flyout.menu.itemAt(n).widget().command for n in range(flyout.menu.count())]
            self.assertEqual("undo_offset" in commands, can_undo)

    def test_settings_show_which_page_is_open(self):
        window = self.everyday_start().open_settings()
        for page in list(window.nav)[:2]:
            window.show_page(page)
            self.assertEqual([key for key, item in window.nav.items() if item.selected], [page])


class MatchTests(rig.NewWearerTest):
    def test_the_wearer_can_go_back_while_the_eyes_are_matched(self):
        self.window.next.click()
        self.wait_for(lambda: self.flow.match_phase == "waiting", 10)
        self.wait_for(lambda: not self.window.back.isHidden(), 1)
        self.assertIs(self.window.note.window(), self.window, "the hint under the page is shown")


class StoppedFitTests(rig.SavedWearerTest):
    def test_a_new_fit_does_not_report_that_the_last_one_was_stopped(self):
        shell = self.everyday_start()
        for stop, stopped in ((shell.screen_fit.cancel, True), (shell.controller.cancel_screen_fit, False)):
            shell.screen_fit.start("main")
            self.assertEqual(shell.screen_fit.result()[0], "running")
            stop()
            self.assertEqual("Stopped." in shell.screen_fit.result()[1], stopped)


class SetupTests(rig.SavedWearerTest):
    def test_a_new_front_camera_does_not_ask_again_which_eye_is_which(self):
        shell = self.everyday_start()
        saved = shell.cameras.saved()
        cameras = {camera.device_id: camera for camera in self.world.cameras()}
        eyes = tuple(cameras[config.device_instance_id] for role in ("right_eye", "left_eye")
                     for config in saved if config.role == role)
        before = shell.controller.cameras.runtime_id
        shell.setup.begin(CameraPlan(eyes, None, scene_changed=True), self.wearer.name)
        self.wait_for(lambda: shell.controller.cameras.runtime_id != before and shell.setup.views_ready(), 5)
        self.assertTrue(shell.setup.assignment_confirmed())

    def test_someone_new_is_saved_once_their_fit_has_passed(self):
        shell = self.everyday_start()
        window = shell.open_setup(new_wearer=True)
        self.wait_for(lambda: window.flow.plan is not None, 3)
        shell.setup.begin(window.flow.plan, "Sam")
        shell.controller.fit.store.save(*self.wearer.store.load())
        self.wait_for(lambda: shell.controller.fit.usable, 5)
        window.flow.step = "done"
        window.close()
        self.assertEqual(shell.wearers.current().name, "Sam")
        self.assertEqual({wearer.name for wearer in shell.wearers.saved.list()}, {"Sam", self.wearer.name})


if __name__ == "__main__":
    unittest.main()
