"""Small things in the tray app that the wearer would notice, and that no other test notices when they break."""
import os
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import app_rig as rig

from eyetrack_sdk.onboarding import CameraPlan
from eyetrack_sdk.status import Situation, tray_status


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

    def test_a_head_movement_preview_that_lost_the_screen(self):
        fine = Situation(connection="connected", has_mapping=True, dot_state="tracking", motion=True)
        lost = replace(fine, dot_state="lost", lost_for_s=60, motion_problem="Lost the screen.")
        self.assertEqual(self.titles(fine, lost, lost), ["Gaze on hold"])


class StartTests(rig.SavedWearerTest):
    def test_without_a_data_folder_the_app_uses_the_wearers_own(self):
        with patch.dict(os.environ, {"APPDATA": str(self.data), "XDG_CONFIG_HOME": str(self.data)}):
            shell = self.start_app(data_dir=None, start=False)
        self.assertEqual(shell.settings.path, self.data / "EyeTrack" / "settings.json")

    def test_choosing_the_camera_mode_in_use_does_not_restart_the_cameras(self):
        shell = self.everyday_start()
        with patch.object(shell.controller, "set_camera_mode") as restart:
            shell.camera_mode.use(shell.camera_mode.current())
            restart.assert_not_called()


class SetupTests(rig.SavedWearerTest):
    def test_a_new_front_camera_does_not_ask_again_which_eye_is_which(self):
        shell = self.everyday_start()
        saved = shell.cameras.saved()
        cameras = {camera.device_id: camera for camera in self.world.cameras()}
        eyes = tuple(cameras[config.device_instance_id] for role in ("right_eye", "left_eye")
                     for config in saved if config.role == role)
        before = shell.controller.runtime_id
        shell.setup.begin(CameraPlan(eyes, None, scene_changed=True), self.wearer.name)
        self.wait_for(lambda: shell.controller.runtime_id != before and shell.setup.views_ready(), 5)
        self.assertTrue(shell.setup.assignment_confirmed())

    def test_someone_new_is_saved_once_their_fit_has_passed(self):
        shell = self.everyday_start()
        window = shell.open_setup(new_wearer=True)
        self.wait_for(lambda: window.flow.plan is not None, 3)
        shell.setup.begin(window.flow.plan, "Sam")
        shell.controller.calibration_store.save(*self.wearer.store.load())
        self.wait_for(lambda: shell.controller.has_mapping, 5)
        window.flow.step = "done"
        window.close()
        self.assertEqual(shell.wearers.current().name, "Sam")
        self.assertEqual({wearer.name for wearer in shell.wearers.saved.list()}, {"Sam", self.wearer.name})


if __name__ == "__main__":
    unittest.main()
