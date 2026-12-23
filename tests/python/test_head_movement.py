"""The optional head-movement preview in the app, with a front camera that sees a drawn screen."""
from unittest.mock import patch

import app_rig as rig
import cv2
import numpy as np

from eyetrack_sdk import Orientation, PixelFormat
from eyetrack_sdk.capture import CapturedFrame
from eyetrack_sdk.errors import CommandError
from eyetrack_sdk.head_motion import CAMERA_PROBLEM
from eyetrack_sdk.samples import CameraRole, FrameMetadata
from eyetrack_sdk.sim import now_ts

try:
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QLabel
except ImportError:
    pass

SCENE_WIDTH = 620  # The screen in the front camera's image, in pixels.


class FrontCamera:
    """Sends no image until it is told what to see."""

    def __init__(self, clock):
        self.clock, self.pixels = clock, None
        self.reads = self.sent = 0

    def read(self, timeout_ms):
        self.reads += 1
        self.clock.sleep(.014)
        if self.pixels is None:
            return None
        self.sent += 1
        metadata = FrameMetadata(3, self.sent, 4, 1280, 720, PixelFormat.BGR24, Orientation.IDENTITY,
                                 CameraRole.WORLD, now_ts())
        return CapturedFrame(self.pixels, metadata, 3840, 0)

    def see_screen(self, content=None, shift=0):
        """A screen in its dark frame, this far to the side. It shows a blank page unless told otherwise."""
        if content is None:
            content = np.full((540, 960), 240, np.uint8)
        image = np.full((720, 1280), 150, np.uint8)
        image[180:540, 320 + shift:960 + shift] = 15
        image[190:525, 330 + shift:950 + shift] = cv2.resize(content, (SCENE_WIDTH, 335))
        self.pixels = cv2.cvtColor(cv2.flip(image, -1), cv2.COLOR_GRAY2BGR).tobytes()

    def see_nothing(self):
        self.pixels = bytes(1280 * 720 * 3)


class HeadMovementTests(rig.SavedWearerTest):
    def setUp(self):
        super().setUp()
        self.look_steadily()
        self.front = self.world.scene = FrontCamera(self.clock)
        real_camera = patch("eyetrack_sdk.head_motion.CameraCapture", side_effect=AssertionError("opened a camera"))
        self.real_camera = real_camera.start()
        self.addCleanup(real_camera.stop)

    def tearDown(self):
        self.real_camera.assert_not_called()

    def align(self, shell):
        """Look at every dot of the open screen check."""
        motion, panel = shell.head_movement.current(), shell.head_movement.alignment
        self.wait_for(lambda: panel.check.tags is not None, 5)
        panel.resize(960, 540)
        image = QImage(960, 540, QImage.Format.Format_Grayscale8)
        panel.render(image)
        self.front.see_screen(np.frombuffer(image.bits(), np.uint8).reshape(540, 960))

        def finished():
            self.world.gaze_override = panel.check.target
            return shell.head_movement.alignment is None

        self.wait_for(finished, 12, lambda: motion.problem)
        self.assertFalse(motion.registering)
        self.front.see_screen()
        self.wait_for(lambda: shell.status().title == "Head movement on", 3, lambda: motion.problem)
        return motion

    def preview(self):
        shell = self.everyday_start()
        self.assertEqual(self.front.reads, 0, "only the wearer's click may start the front camera")
        shell.open_settings("cameras").body.motion.click()
        return shell, self.align(shell)

    def turn_head(self, shift):
        """The screen moves this far in the front camera's image."""
        self.front.see_screen(shift=shift)
        seen = self.front.sent
        self.wait_for(lambda: self.front.sent >= seen + 3, 1)

    def wait_for_dot_at(self, shell, motion, x):
        self.wait_for(lambda: motion.fresh and abs(shell.controller.output.dot.shown.view.point[0] - x) < .035,
                      3, lambda: motion.problem)

    def assert_pointer_off(self, shell):
        self.assertFalse(shell.can_point())
        self.assertIsNone(shell.pointer_actions.jump())
        self.assertIsNone(shell.pointer_actions.adjust())
        self.assertEqual(self.pointer.moves, [])

    def test_the_dot_follows_the_eyes_while_the_head_turns_and_the_pointer_stays_off(self):
        shell, motion = self.preview()
        for shift in range(-6, -61, -6):
            self.world.gaze_override = (.5 + shift / SCENE_WIDTH, .5)
            self.turn_head(shift)
        self.wait_for_dot_at(shell, motion, .5)
        self.world.gaze_override = (.65 - 60 / SCENE_WIDTH, .5)
        self.wait_for_dot_at(shell, motion, .65)
        self.assert_pointer_off(shell)

    def test_head_movement_uses_only_opt_in_scene_and_holds_when_hidden(self):
        shell, motion = self.preview()
        self.front.see_nothing()
        self.wait_for(lambda: shell.status().title == "Gaze on hold", 3)
        self.assertTrue(shell.overlay.visible)
        self.assertEqual(shell.controller.output.dot.status["state"], "lost")
        self.assert_pointer_off(shell)
        shell.head_movement.realign()
        self.align(shell)
        self.wait_for(lambda: motion.fresh, 5, lambda: motion.problem)

    def test_stopping_gives_the_pointer_back_and_the_next_check_needs_only_the_centre(self):
        fit = self.wearer.store.load()
        shell, motion = self.preview()
        shell.head_movement.stop()
        self.assertIsNone(shell.controller.output.dot.shown, "gaze from the preview must not move the pointer")
        self.world.gaze_override = (.5, .5)
        self.wait_for(lambda: not motion.thread.is_alive() and shell.can_point(), 4)
        self.assertEqual(self.wearer.store.load(), fit)
        shell.head_movement.start()
        again = shell.head_movement.current()
        self.wait_for(lambda: again.tags is not None, 3)
        self.assertEqual(again.check.target, (.5, .5))
        shell.head_movement.alignment.close()
        self.assertIsNone(shell.head_movement.current())
        self.wait_for(lambda: not again.thread.is_alive(), 3)

    def test_looking_counts_only_once_the_codes_are_really_on_the_screen(self):
        shell = self.everyday_start()
        self.wait_for(shell.can_point, 3)
        shell.head_movement.start()
        motion, panel, preview = shell.head_movement.current(), shell.head_movement.alignment, shell.controller.preview
        panel.hide()
        self.wait_for(lambda: motion.tags is not None, 3)
        self.wait(.2)
        preview.check_shown(preview.screen_check()._replace(tags=None))
        preview.check_shown(preview.screen_check()._replace(step=1))
        self.assertIsNone(motion.check.presented)
        panel.show()
        self.wait_for(lambda: motion.check.presented is not None, 1)

    def test_the_check_shows_how_many_dots_it_has(self):
        shell = self.everyday_start()
        self.wait_for(shell.can_point, 3)
        shell.head_movement.start()
        panel, drawn = shell.head_movement.alignment, []
        self.assertEqual(panel.check.steps, 4)
        for steps in (4, 10):
            panel.check = panel.check._replace(steps=steps)
            drawn.append(panel.grab().toImage())
        self.assertNotEqual(*drawn)

    def test_a_preview_cannot_start_on_old_gaze(self):
        shell = self.everyday_start()
        self.wait_for(shell.can_point, 3)
        self.clock.sleep(.105)  # The app hangs for this long.
        with self.assertRaisesRegex(CommandError, "check your saved fit"):
            shell.controller.preview.start()

    def test_head_timeout_holds_and_retry_never_enables_pointer_or_falls_back(self):
        shell = self.everyday_start()
        ui = shell.open_settings("cameras")
        self.assertEqual(self.front.reads, 0)
        self.wait_for(shell.can_point, 3)
        self.clock.sleep(.105)  # The app hangs for this long.
        self.assertFalse(shell.can_point())
        ui.body.motion.click()
        first = shell.head_movement.current()
        self.wait_for(lambda: first.tags is not None, 3)
        shell.head_movement.deadline = 0
        self.wait_for(lambda: not first.thread.is_alive() and shell.head_movement.alignment is None, 3)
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
        self.wait_for(shell.can_point, 4)

    def test_a_silent_scene_camera_is_still_named_when_the_screen_check_times_out(self):
        shell = self.everyday_start()
        self.wait_for(shell.can_point, 3)
        with patch("eyetrack_sdk.head_motion.FIRST_IMAGE_S", .05):
            shell.head_movement.start()
            motion = shell.head_movement.current()
            self.wait_for(lambda: motion.silent, 3)
        shell.head_movement.deadline = 0
        self.wait_for(lambda: shell.head_movement.alignment is None, 3)
        self.assertEqual(shell.toast.text.text(), CAMERA_PROBLEM)
        self.assertEqual(shell.status().detail, CAMERA_PROBLEM)
        shell.open_flyout()
        self.assertIn(CAMERA_PROBLEM, [label.text() for label in shell.flyout.findChildren(QLabel)])
