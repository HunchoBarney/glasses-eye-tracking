"""The optional head-movement preview: start it, line up the screen, and say why it is on hold."""
from __future__ import annotations

import logging
import time

from ..app_controller import CommandError
from .overlay import AlignScreen

logger = logging.getLogger(__name__)

# Long enough to look at all four check dots, short enough that a hidden screen is not waited on forever.
CHECK_LIMIT_S = 22


class HeadMovement:
    def __init__(self, shell):
        self.shell = shell
        self.alignment: AlignScreen | None = None
        self.deadline = 0.0
        self._scene_key = None

    def current(self):
        """The running HeadMotion, or None while only the eyes are used."""
        runtime = self.shell.controller.runtime
        if runtime is None:
            return None
        with runtime.lock:
            return runtime.session.motion

    def start(self):
        shell, controller = self.shell, self.shell.controller
        if self.current():
            return
        if (shell.paused or shell.setup_window or shell.draft or shell.fit_suspect()
                or not shell.settings["show_dot"]):
            shell.notify("Preview unavailable", "Finish setup, resume tracking and show the dot first.", kind="warning")
            return
        shell.pointer_actions.close_target()
        try:
            if controller.connection_state == "connected" and not shell.can_point():
                controller.tick()
                if not shell.can_point():
                    shell.notify("Preview not started", shell.pointer_problem(), kind="warning")
                    return
            motion, self._scene_key = controller.start_motion()
        except CommandError as error:
            shell.notify("Head movement unavailable", str(error), kind="warning")
            return
        self._check_screen(motion)

    def realign(self):
        shell = self.shell
        if self.alignment or shell.paused:
            return
        try:
            motion = shell.controller.realign_motion()
        except CommandError:
            shell.notify("Camera still closing", "Try again in a moment.", kind="warning")
            return
        if motion:
            self._check_screen(motion)

    def stop(self):
        if self.current():
            self.shell.toast.hide()
        self.shell.controller.stop_motion()
        self._close_alignment()
        self.shell.status_changed()

    def tick(self):
        """Follow the open screen check to its end."""
        if self.alignment is None:
            return
        motion = self.current()
        if motion is not self.alignment.motion:
            self._close_alignment()
        elif motion.error or motion.registering and time.monotonic() > self.deadline:
            self._fail(motion)
        elif motion.registering:
            self.alignment.refresh()
        else:
            self._finish(motion)

    def problem(self) -> str | None:
        """Why gaze is on hold, in words for the wearer. None while the preview works or is being checked."""
        motion = self.current()
        if motion is None or self.alignment:
            return None
        if motion.error:
            return motion.error
        dot = self.shell.controller.dot_status or {}
        if dot.get("state") != "lost":
            return None
        reason = dot.get("message") or "Waiting for the screen and both eyes."
        if "Screen lock lost" in reason:
            return "Lost the screen. Face all four edges and try again."
        if "synchronized" in reason:
            return "Keep still while the cameras catch up."
        return reason

    def _check_screen(self, motion):
        self.shell.clear_notices()
        self.deadline = time.monotonic() + CHECK_LIMIT_S
        self.alignment = AlignScreen(self.shell.controller.runtime, motion, self.stop)
        self.alignment.show()
        self.alignment.activateWindow()
        self.alignment.setFocus()

    def _fail(self, motion):
        runtime = self.shell.controller.runtime
        with runtime.lock:
            motion.stop.set()
            motion.error = motion.error or "Screen check timed out. Face the whole screen and try again."
            runtime.dot.clear()
        self._close_alignment()
        self.shell.warn_on_hold(motion.error)

    def _finish(self, motion):
        self._close_alignment()
        try:
            self.shell.controller.calibration_store.save_scene_reference(self._scene_key, motion.reference.tolist())
        except OSError:
            logger.warning("Could not save the screen alignment", exc_info=True)
            self.shell.notify("Alignment only for this session", "Your existing fit is unchanged.", kind="warning")
            return
        self.shell.notify("Head movement on", "Main display only · Pointer actions are off")

    def _close_alignment(self):
        if self.alignment:
            panel, self.alignment = self.alignment, None
            panel.cancel = None
            panel.hide()
            panel.deleteLater()
