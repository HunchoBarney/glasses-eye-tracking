"""Starts the head-movement preview on the fit in use, checks the screen for it, and ends it. No widgets."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .camera_settings import device_key
from .errors import CommandError

# head_motion is imported where it is used, because only a started preview needs it.
if TYPE_CHECKING:
    from .camera_session import CameraSession
    from .desktop_output import DesktopOutput
    from .head_motion import HeadMotion, ScreenCheck
    from .screen_fit import ScreenFit
    from .shared_tracking import SharedTracking


class HeadPreview:
    """What the wearer asks of the preview, on the app's own thread. HeadMotion does the following."""

    def __init__(self, cameras: CameraSession, fit: ScreenFit, output: DesktopOutput) -> None:
        self._cameras, self._fit, self._output = cameras, fit, output
        self._reference_key: dict[str, Any] | None = None
        """What the position of the screen is saved under."""

    @property
    def running(self) -> HeadMotion | None:
        """None while only the eyes are used."""
        runtime = self._cameras.runtime
        return runtime.motion if runtime is not None else None

    def start(self) -> HeadMotion:
        """Follow the head on the fit in use. It begins with a check of the screen."""
        from .head_motion import HeadMotion
        runtime, store, fit = self._cameras.runtime, self._fit.store, self._fit
        if (runtime is None or store is None or self._output.gaze_pixel(self._cameras, fit) is None or
                sum(display.primary for display in fit.screens.displays) != 1):
            raise CommandError("Confirm the eyes and check your saved fit first.")
        config = next((item for item in runtime.profile if item.role == "world"), None)
        if config is None or (runtime.simulated and getattr(runtime.world, "scene", None) is None):
            raise CommandError("Use the glasses profile with all three cameras.")
        self._refuse_while_closing(runtime.scene_worker)
        key = {"fit": runtime.fit.calibration_id, "offset": list(fit.offset),
               "camera": device_key(config.device_instance_id, config.platform),
               "orientation": int(config.orientation)}
        motion = HeadMotion(fit.displays, fit.offset, store.scene_reference(key))
        with runtime.lock:
            if not runtime.trusted or not runtime.fit.usable or runtime.fit.calibration_id != key["fit"]:
                raise CommandError("Check both eyes and your saved screen fit first.")
            runtime.start_motion(motion, config)
        self._reference_key = key
        return motion

    def check_again(self) -> HeadMotion | None:
        """Check the screen again, with a new front camera worker if the last one failed.
        None when there is nothing to check."""
        from .head_motion import HeadMotion
        if not self._cameras.tracking:
            return None
        runtime, fit = self._cameras.open_runtime, self._fit
        with runtime.lock:
            motion = runtime.motion
            if (motion is None or not runtime.trusted or not fit.usable or
                    motion.fit_id != runtime.fit.calibration_id or motion.displays != fit.displays):
                return None
            if motion.error:
                self._refuse_while_closing(motion)
                scene_camera = next(config for config in runtime.profile if config.role == "world")
                motion = HeadMotion(fit.displays, fit.offset)
                runtime.start_motion(motion, scene_camera)
            elif motion.registering:
                return None
            else:
                motion.realign()
                runtime.dot.clear()
            return motion

    @staticmethod
    def _refuse_while_closing(worker: HeadMotion | None) -> None:
        if worker and worker.thread and worker.thread.is_alive():
            raise CommandError("Front camera is closing. Try again in a moment.")

    def stop(self) -> None:
        if self._cameras.runtime is not None and self._cameras.runtime.stop_motion():
            self._output.forget_gaze()

    # The check of the screen.

    def _checked(self) -> tuple[SharedTracking, HeadMotion]:
        runtime, motion = self._cameras.open_runtime, self.running
        if motion is None:
            raise RuntimeError("The head-movement preview is not running")
        return runtime, motion

    def screen_check(self) -> ScreenCheck | None:
        """What the wearer should see now. None once the check has passed."""
        runtime, motion = self._checked()
        with runtime.lock:
            return motion.screen_check()

    def check_shown(self, check: ScreenCheck) -> None:
        """This check is on the screen now. Looking at its dot counts only from here."""
        runtime, motion = self._checked()
        with runtime.lock:
            running = motion.check
            if check.tags and running and check.step == running.step and running.presented is None:
                running.presented = runtime.capture_api.now().value_ns

    def give_up(self) -> str:
        """End a check that failed or took too long, and keep gaze on hold. Gives the reason."""
        runtime, motion = self._checked()
        with runtime.lock:
            runtime.dot.clear()
            return motion.give_up()

    def save_reference(self) -> None:
        """Remember where the screen was, so that the next start checks only one dot. Raises OSError."""
        _, motion = self._checked()
        store, key = self._fit.store, self._reference_key
        assert store is not None and key is not None and motion.reference is not None  # The check passed.
        store.save_scene_reference(key, motion.reference.tolist())
