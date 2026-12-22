"""What the windows ask for and read: the wearer's actions, one step per frame, and the published state. No widgets."""
from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Iterable
from functools import wraps
from typing import TYPE_CHECKING, Any, Concatenate, cast

from .calibration_store import CalibrationStore, json_safe
from .camera_profile import EYE_ROLES
from .camera_session import CameraSession
from .camera_settings import CameraSettings, device_key
from .desktop import Display, virtual_normalized
from .desktop_output import DesktopOutput
from .errors import CommandError, Fault
from .screen_fit import ScreenFit
from .steady import Steady

if TYPE_CHECKING:
    from .app_state import AppState, CalibrationState, CameraRow, Collection, ConnectionName, DotStatus, Readiness
    from .desktop_dot import DotMarker
    from .dot_presenter import DotPresenter
    from .eye_views import EyeViews
    from .fit_screens import FitPlan
    from .head_motion import HeadMotion
    from .presentation import ReferencePresenter
    from .samples import Timestamp
    from .shared_tracking import SharedTracking


def _wearer_action[**P](method: Callable[Concatenate[AppController, P], None]
                        ) -> Callable[Concatenate[AppController, P], None]:
    """Something the wearer asked for: refused while the app closes. It clears
    the last notice, and the result is published at once."""
    @wraps(method)
    def act(self: AppController, /, *args: P.args, **options: P.kwargs) -> None:
        self._check_open()
        self.notice = None
        method(self, *args, **options)
        self._publish()
    return act


class AppController:
    """The one object the windows talk to. Runs on the desktop UI thread only. Call tick() on every frame.

    Three parts do the work: ``cameras`` opens and closes the eye cameras, ``fit`` looks after the
    wearer's screen fit, and ``output`` draws on the desktop and says where the pointer may go."""
    PUBLISH_SECONDS = 0.15

    def __init__(self, runtime_factory: Callable[[], SharedTracking], *, reference: ReferencePresenter | None = None,
                 dot_marker: DotMarker | None = None, camera_settings: CameraSettings | None = None,
                 calibration_store: CalibrationStore | None = None):
        self._owner = threading.get_ident()
        self.camera_settings = camera_settings
        self.notice: str | None = None
        self.wants_quit = False
        self.cameras = CameraSession(runtime_factory)
        self.output = DesktopOutput(reference, dot_marker)
        self.fit = ScreenFit(self.cameras, self.output, calibration_store, self._say)
        self._steady: dict[str, Steady] = {}
        self._next_publish = 0.0
        self.state: AppState
        self._publish()

    def _say(self, notice: str) -> None:
        self.notice = notice

    def _check_owner(self) -> None:
        if threading.get_ident() != self._owner:
            raise RuntimeError("App commands must run on the desktop UI thread")

    def _check_open(self) -> None:
        self._check_owner()
        if self.wants_quit:
            raise CommandError("EyeTrack is closing.")

    # What the windows read.

    @property
    def runtime(self) -> SharedTracking | None:
        return self.cameras.runtime

    @property
    def runtime_id(self) -> str:
        """Another one for every camera session."""
        return self.cameras.runtime_id

    @property
    def connection_state(self) -> ConnectionName:
        return self.cameras.state

    @property
    def stopped(self) -> bool:
        return self.cameras.stopped

    @property
    def eye_views(self) -> EyeViews | None:
        return self.cameras.eye_views

    @property
    def fault(self) -> Fault | None:
        """The one problem to tell the wearer about: the cameras first, then the
        display, then a stream that has only just gone quiet."""
        if self.cameras.state != "error" and self.output.fault is not None:
            return self.output.fault
        return self.cameras.fault

    @property
    def displays(self) -> tuple[Display, ...]:
        return self.fit.screens.displays

    @property
    def fit_displays(self) -> tuple[Display, ...]:
        return self.fit.displays

    @property
    def fit_scope(self) -> str:
        return self.fit.scope

    @property
    def has_mapping(self) -> bool:
        return self.fit.usable

    @property
    def fit_suspect(self) -> bool:
        return self.fit.suspect

    @property
    def fit_failure(self) -> str | None:
        return self.fit.failure

    @property
    def fit_saved(self) -> bool:
        """False when the last passed fit could not be written to disk."""
        return self.fit.saved

    @property
    def needs_full_fit(self) -> bool:
        """The short check of a doubted fit failed, so only a new fit will do."""
        return self.fit.needs_full

    @property
    def gaze_offset(self) -> tuple[float, float]:
        return self.fit.offset

    @property
    def dot_status(self) -> DotStatus | None:
        """What the dot shows now, for the app to put in words. None without a dot."""
        return self.output.dot.status

    @property
    def dot_presenter(self) -> DotPresenter:
        return self.output.presenter

    @property
    def output_enabled(self) -> bool:
        return self.output.enabled

    @output_enabled.setter
    def output_enabled(self, enabled: bool) -> None:
        self.output.enabled = enabled

    @property
    def calibration_store(self) -> CalibrationStore | None:
        return self.fit.store

    @calibration_store.setter
    def calibration_store(self, store: CalibrationStore | None) -> None:
        self.fit.store = store

    def fit_plan(self, scope: str, *, check: bool = False) -> FitPlan:
        return self.fit.plan(scope, check=check)

    def can_use_saved_fit(self, scope: str) -> bool:
        self._check_owner()
        return self.fit.can_use_saved(scope)

    def saved_fit_mode(self) -> str | None:
        """The other camera mode ("fast" or "detail"), when this same setup has
        a trusted fit saved for it."""
        self._check_owner()
        return self.fit.saved_mode()

    def gaze_pixel(self) -> tuple[int, int] | None:
        """Where the wearer looks, for pointer actions. None unless the dot on
        the desktop shows a current gaze on the same screen as the estimate."""
        return self.output.gaze_pixel(self.cameras, self.fit)

    # The camera session.

    def start(self) -> None:
        self._check_open()
        started = self.cameras.start()
        self.fit.forget()
        if started:
            self._steady = {}
            self.output.start_session()
            self.notice = None
        self._publish()

    def stop(self, *, restart: bool = False) -> None:
        self._check_owner()
        self.fit.stop()
        self.output.stop(restart=restart, failed=self.cameras.state == "error")
        if self.cameras.stop(restart=restart):
            self._publish()
        elif restart and self.cameras.stopped and not self.wants_quit:
            self.start()

    def close(self) -> None:
        self._check_owner()
        self.wants_quit = True
        self.stop()
        if self.cameras.closing is not None:
            self.cameras.closing.join()
            self.tick()

    def tick(self) -> None:
        self._check_owner()
        self.fit.retry_quarantines()
        if self.cameras.finish_closing():
            if self.cameras.state == "error" and self.cameras.fault is not None:
                self.notice = self.cameras.fault.message
            self._publish()
        self.cameras.follow()
        if not self.wants_quit and self.cameras.take_restart():
            self.start()
        if self.fit.follow():
            self._publish()
        self.output.present(self.cameras, self.fit)
        if time.monotonic() >= self._next_publish:
            self._publish()

    def update_displays(self, display_list: Iterable[Display]) -> None:
        self._check_owner()
        displays = tuple(display_list)
        if displays != self.displays:
            self.fit.change_layout(displays)
            self._publish()

    def use_calibration_store(self, store: CalibrationStore | None) -> None:
        """Switch wearer: drop the current mapping and restore the new
        wearer's saved one on the next tick, if it fits these cameras."""
        self._check_owner()
        self.fit.take_warning()
        self.fit.store = store
        self.fit.forget()
        if self.runtime is not None:
            self.runtime.reset("Switched wearer.")
        self.output.retry_point = None
        self.output.hide()
        self.output.restart()
        self.output.enabled = False
        self._publish()

    # The wearer's actions on the cameras.

    def _change_cameras(self) -> CameraSettings:
        """The camera settings, when nothing is using the cameras for a fit."""
        if self.camera_settings is None:
            raise CommandError("Camera settings are unavailable for this session.")
        if self.fit.running or self.cameras.state in ("starting", "stopping"):
            raise CommandError("Finish or cancel calibration and wait for the cameras before changing them.")
        return self.camera_settings

    @_wearer_action
    def set_camera_mode(self, mode: str) -> None:
        """Restart the cameras in "detail" (wide) or "fast" mode."""
        self._change_cameras().set_mode(mode)
        self.stop(restart=True)

    @_wearer_action
    def swap_eyes(self) -> None:
        self._change_cameras().swap_eyes()
        self.stop(restart=True)

    @_wearer_action
    def confirm_cameras(self) -> None:
        """The wearer says each camera shows the eye it is named after."""
        settings, runtime = self._change_cameras(), self.runtime
        if runtime is None or not self.cameras.connected or not runtime.camera_views_ready():
            raise CommandError("Wait for fresh images from both eye cameras before confirming their sides.")
        settings.confirm(runtime.profile, runtime.camera_connections)
        runtime.confirm_camera_assignment()

    def _connected_runtime(self) -> SharedTracking:
        runtime = self.runtime
        if runtime is None or not self.cameras.connected:
            raise CommandError("Start the eye cameras before using this control.")
        return runtime

    @_wearer_action
    def select_pupil(self, role: str, *, sequence: int, generation: int, x: float, y: float) -> None:
        """The wearer pointed at the pupil in one eye image."""
        self._connected_runtime()
        if self.fit.running:
            raise CommandError("Cancel calibration before correcting a pupil lock.")
        assert self.eye_views is not None  # They come with the runtime.
        self.eye_views.select_pupil(role, sequence=sequence, generation=generation, x=x, y=y)
        self.output.forget_gaze()
        if not self.fit.usable:
            self.fit.surface = None
            self.output.hide()

    # The wearer's actions on the screen fit.

    @_wearer_action
    def start_screen_fit(self, scope: str, *, check: bool = False) -> None:
        """Show the fit dots on the "main" screen or on "all" of them. With
        check, test the active fit with a few dots instead of making a new one."""
        runtime = self._connected_runtime()
        self.fit.take_warning()
        if not runtime.assignment_confirmed:
            raise CommandError("Confirm the eye camera sides before setting up screen gaze.")
        if self.output.reference is None or not self.displays:
            raise CommandError("Desktop calibration is unavailable on this display.")
        if self.fit.running:
            raise CommandError("Calibration is already running.")
        self.fit.start(scope, check=check)
        self.output.restart()
        self.output.enabled = True
        self.output.reference.clear()

    @_wearer_action
    def resume_screen_fit(self) -> None:
        """Continue a fit that paused itself when it lost sight of the eyes."""
        self._connected_runtime().retry_target()

    @_wearer_action
    def cancel_screen_fit(self) -> None:
        """Stop the fit and go back to the one before it."""
        self._connected_runtime()
        self.fit.cancel()

    @_wearer_action
    def use_saved_fit(self, scope: str) -> None:
        """Switch between the main screen and all screens without new dots."""
        self.fit.use_saved(scope)

    def fix_offset(self, pointer: tuple[float, float]) -> tuple[float, float]:
        """The wearer looks at the mouse pointer and presses: shift the dot so
        the current gaze lands on the pointer. Returns the new offset."""
        self._check_owner()
        shown = self.output.dot.shown
        if shown is None or self.gaze_pixel() is None:
            raise CommandError("EyeTrack can't see your eyes right now. Look at the pointer and try again.")
        gaze = shown.view.point
        target = virtual_normalized(self.fit.displays, pointer)
        if target is None or gaze is None or not any(d.contains(pointer) for d in self.fit.displays):
            raise CommandError("The pointer is outside the screens EyeTrack knows.")
        offset = self.fit.offset[0] + target[0] - gaze[0], self.fit.offset[1] + target[1] - gaze[1]
        if math.hypot(*offset) > CalibrationStore.MAX_OFFSET:
            raise CommandError("That is too far from where EyeTrack sees your gaze. "
                               "Look right at the pointer and press again.")
        self.set_gaze_offset(offset)
        self._publish()
        return offset

    def set_gaze_offset(self, offset: tuple[float, float]) -> None:
        """Move the dot by a correction in normalized screen units. Pointer
        actions wait for the first gaze drawn with it."""
        self._check_owner()
        self.fit.offset = offset
        self.output.restart()

    # The head-movement preview.

    def start_motion(self) -> tuple[HeadMotion, dict[str, Any]]:
        """Start the head-movement preview on the active fit. Returns it with
        the key its screen reference is saved under."""
        from .head_motion import HeadMotion
        self._check_owner()
        runtime, store = self.runtime, self.fit.store
        if runtime is None or self.gaze_pixel() is None or store is None or sum(d.primary for d in self.displays) != 1:
            raise CommandError("Confirm the eyes and check your saved fit first.")
        config = next((item for item in runtime.profile if item.role == "world"), None)
        if config is None or (runtime.simulated and getattr(runtime.world, "scene", None) is None):
            raise CommandError("Use the glasses profile with all three cameras.")
        worker = runtime.scene_worker
        if worker and worker.thread and worker.thread.is_alive():
            raise CommandError("Front camera is closing. Try again in a moment.")
        key = {"fit": runtime.fit.calibration_id, "offset": list(self.fit.offset),
               "camera": device_key(config.device_instance_id, config.platform),
               "orientation": int(config.orientation)}
        motion = HeadMotion(self.fit.displays, self.fit.offset, store.scene_reference(key))
        with runtime.lock:
            if not runtime.trusted or not runtime.fit.usable or runtime.fit.calibration_id != key["fit"]:
                raise CommandError("Check both eyes and your saved screen fit first.")
            runtime.start_motion(motion, config)
        return motion, key

    def realign_motion(self) -> HeadMotion | None:
        """Check the screen again for the running preview, with a new scene
        worker if the last one failed. None when there is nothing to realign."""
        from .head_motion import HeadMotion
        self._check_owner()
        runtime = self.runtime
        if runtime is None or not self.cameras.tracking:
            return None
        with runtime.lock:
            motion = runtime.motion
            if (motion is None or not runtime.trusted or not self.fit.usable or
                    motion.fit_id != runtime.fit.calibration_id or motion.displays != self.fit.displays):
                return None
            if motion.error:
                if motion.thread and motion.thread.is_alive():
                    raise CommandError("Front camera is closing. Try again in a moment.")
                scene_camera = next(config for config in runtime.profile if config.role == "world")
                motion = HeadMotion(self.fit.displays, self.fit.offset)
                runtime.start_motion(motion, scene_camera)
            elif motion.registering:
                return None
            else:
                motion.realign()
                runtime.dot.clear()
            return motion

    def stop_motion(self) -> None:
        self._check_owner()
        if self.runtime is not None and self.runtime.stop_motion():
            self.output.forget_gaze()

    # What is published.

    def _publish(self) -> None:
        """Refresh the plain-data snapshot the windows read."""
        runtime, fault = self.runtime, self.fault
        fit: CalibrationState
        readiness: Readiness
        cameras: dict[str, CameraRow] = {}
        if runtime is None:
            simulated = False
            readiness = {"can_calibrate": False, "reason": "Start the eye cameras to continue."}
            fit = {"stage": "align", "message": "Start your eye cameras when ready.", "metrics": None,
                   "collection": {"phase": "inactive"}, "fit_suspect": self.fit.suspect}
        else:
            simulated = runtime.simulated
            with runtime.lock:
                now = runtime.capture_api.now()
                readiness = self._readiness(runtime, now)
                progress = runtime.fit_progress(now)
            collection = {key: value for key, value in progress.collection.items() if key != "token"}
            fit = {"stage": progress.stage, "message": progress.message, "metrics": progress.metrics,
                   "collection": cast("Collection", collection), "fit_suspect": self.fit.suspect}
            cameras = self._camera_rows(runtime, now)
        state: AppState = {
            "runtime_id": self.runtime_id, "test_mode": simulated,
            "connection": {"state": self.connection_state},
            "fault": {"code": fault.code, "message": fault.message} if fault else None,
            "notice": self.notice,
            "cameras": cameras,
            "readiness": readiness,
            "calibration": fit,
            "output": {"enabled": self.output.enabled, "visible": self.output.dot.visible, "dot": self.dot_status},
            "offset": list(self.fit.offset),
        }
        self.state = cast("AppState", json_safe(state))
        self._next_publish = time.monotonic() + self.PUBLISH_SECONDS

    def _readiness(self, runtime: SharedTracking, now: Timestamp) -> Readiness:
        """Whether a screen fit can start, and what it waits for. Call with the runtime lock held."""
        usable = self._steady.setdefault("pupils", Steady()).update(
            runtime.selected_regions == set(EYE_ROLES) and runtime.session.usable(runtime.gaze_pair(), now),
            now.value_ns)
        ready = False
        if not runtime.assignment_confirmed:
            reason = "Check and confirm the eye sides in Your eye cameras."
        elif runtime.fit.running:
            reason = "Calibration is in progress."
        elif self.output.reference is None:
            reason = "Desktop calibration is unavailable on this platform."
        elif not (usable and runtime.ready and self.displays and self.cameras.connected):
            reason = "Both pupils need fresh tracking before you can continue."
        else:
            ready, reason = True, "Ready to set up screen gaze."
        return {"can_calibrate": ready, "reason": reason}

    def _camera_rows(self, runtime: SharedTracking, now: Timestamp) -> dict[str, CameraRow]:
        """Each camera's rates, with a badge that does not blink. tracking_state stays raw for diagnostics."""
        rows: dict[str, CameraRow] = {}
        for role, row in runtime.performance_snapshot().items():
            raw = row["tracking_state"]
            steady = self._steady.setdefault(role, Steady()).update(raw == "tracking", now.value_ns)
            if raw != "stale" and steady:
                shown = "tracking"
            else:
                shown = "acquiring" if raw == "tracking" else raw
            rows[role] = {**row, "status_state": shown}
        return rows
