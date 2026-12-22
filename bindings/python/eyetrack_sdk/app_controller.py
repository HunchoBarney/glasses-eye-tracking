"""What the app does and shows: camera sessions, screen fits, and the gaze dot. No widgets."""
from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
import logging
import math
import secrets
import threading
import time
from typing import TYPE_CHECKING

from .calibration_store import CalibrationStore, Quarantines
from .camera_settings import CameraSettings, EYE_ROLES, device_key
from .desktop import display_pixel, virtual_normalized
from .desktop_dot import DesktopDot
from .dot_presenter import DotPresenter
from .errors import CommandError, Fault, FaultCode, fault_from
from .eye_views import EyeViews
from .fit_screens import FitPlan, FitScreens, fit_seconds
from .samples import SourceKind
from .steady import Steady
from .tracking import CalibrationSession

if TYPE_CHECKING:
    from .head_motion import HeadMotion

logger = logging.getLogger(__name__)


def _wearer_action(method):
    """Something the wearer asked for: refused while the app closes. It clears
    the last notice, and the result is published at once."""
    @wraps(method)
    def act(self, *args, **options):
        self._check_owner()
        if self.wants_quit:
            raise CommandError("EyeTrack is closing.")
        self.notice = None
        method(self, *args, **options)
        self._publish()
    return act


@dataclass(frozen=True)
class _PreviousFit:
    generation: int
    store: object
    fingerprint: dict
    mapping: dict
    offset: tuple
    output_enabled: bool


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class AppController:
    """Runs on the desktop UI thread only. Call tick() on every frame."""
    PUBLISH_SECONDS = 0.15

    def __init__(self, runtime_factory, *, reference=None, dot_marker=None,
                 camera_settings=None, calibration_store=None):
        self.runtime_factory = runtime_factory
        self.camera_settings = camera_settings
        self.calibration_store = calibration_store
        self._forget_fit()
        self._quarantines = Quarantines(self._quarantine_unsaved)
        self.reference, self.desktop_dot = reference, DesktopDot(dot_marker)
        self.screens = FitScreens()
        self.calibration_display = None
        self.calibration_surface = None
        self.output_enabled = False
        self.connection_state, self.notice = "stopped", None
        self.runtime_id = secrets.token_hex(12)
        self.runtime = self.eye_views = None
        self.state = {}
        self._closing_worker = None
        self._session_fault: Fault | None = None
        self._restart = False
        self.wants_quit = False
        self._next_publish = 0.0
        self._owner = threading.get_ident()
        self.dot_presenter = DotPresenter()
        self._presented_motion = None
        self._dot_sequence = self._fit_frame = None
        self.display_fault: Fault | None = None
        self._steady = {}
        self._retry_point = None  # Where the dot waits, greyed, while the cameras reconnect.
        self._undrawn_since = None
        self._motion_fit_id: int | None = None
        self._publish()

    def _forget_fit(self):
        self._scope = "main"
        self._short_check = False
        self._saved_calibration_id = self._restore_key = None
        self._restore_failed = False
        self._fit_saved = True
        self._previous_fit = self.fit_failure = None
        self.fit_suspect = self._full_retry = False
        self._suspect_point = self._layout_generation = None
        self.gaze_offset = (0.0, 0.0)

    def _check_owner(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError("App commands must run on the desktop UI thread")

    def start(self):
        self._check_owner()
        if self.wants_quit:
            raise CommandError("EyeTrack is closing.")
        if self.runtime is not None or self._closing_worker is not None:
            raise CommandError("The cameras are already running or still stopping.")
        self.runtime_id = secrets.token_hex(12)
        self._session_fault = None
        self._forget_fit()
        try:
            self.runtime = self.runtime_factory()
        except (OSError, RuntimeError, ValueError) as error:
            self.connection_state, self._session_fault = "error", fault_from(error)
            self._publish()
            return
        self.eye_views = EyeViews(self.runtime)
        self._steady = {}
        self._restart_dot()
        self._fit_frame = None
        self.connection_state, self.notice = "starting", None
        self.calibration_display = None
        self.calibration_surface = None
        self.runtime.start()
        self._publish()

    @property
    def dot_status(self):
        """What the dot shows now, for the app to put in words. None without a dot."""
        return self.desktop_dot.status

    def _restart_dot(self):
        """Gaze from before a new fit, offset or session must not steer the dot."""
        self.desktop_dot.restart()
        self._dot_sequence = None
        self.dot_presenter.reset()

    def _hide_markers(self, *, dot=True):
        self.desktop_dot.forget()
        if self.reference is not None:
            self.reference.clear()
        if dot:
            self.desktop_dot.hide()

    def stop(self, *, restart=False):
        self._check_owner()
        self._take_fit_warning()
        self._quarantines.retry()
        self._previous_fit = self.fit_failure = None
        self._restart = restart
        shown = self.desktop_dot.shown
        if not restart:
            self._retry_point = None
        elif self.connection_state == "error" and self.desktop_dot.visible and shown and shown.pixel is not None:
            self._retry_point = shown.pixel
        self.output_enabled = False
        self._hide_markers(dot=self._retry_point is None)
        self.dot_presenter.reset()
        self.calibration_display = None
        self.calibration_surface = None
        if self._closing_worker is not None:
            return
        if self.runtime is None:
            if restart and not self.wants_quit:
                self.start()
            return
        runtime = self.runtime
        runtime.cancel_calibration("Cameras stopped. Set up screen gaze again after reconnecting.")
        runtime.stop_event.set()
        runtime.input_event.set()
        self.connection_state, self._session_fault = "stopping", None

        def close_runtime():
            try:
                runtime.close()
            except Exception as error:
                logger.exception("The eye cameras did not close cleanly")
                self._session_fault = fault_from(error)

        self._closing_worker = threading.Thread(target=close_runtime, name="eyetrack-stop", daemon=True)
        self._closing_worker.start()
        self._publish()

    def update_displays(self, display_list):
        self._check_owner()
        display_list = tuple(display_list)
        if display_list == self.displays:
            return
        self._take_fit_warning()
        had_displays = bool(self.displays)
        if had_displays and self.has_mapping:
            self._previous_fit = self._remember_fit()
            self._layout_generation = self.runtime.generation
        if self._active():
            self.fit_failure = "The display layout changed during the fit. The new fit was stopped."
        self.screens = FitScreens(display_list)
        if had_displays:
            self._invalidate_mapping("The display layout changed. Set up screen gaze again.")
            self._scope = "main"
            self._short_check = False
            self.fit_suspect = self._full_retry = False
            self._suspect_point = self._restore_key = self._saved_calibration_id = None
            self.gaze_offset = (0.0, 0.0)
        if display_list and self._previous_fit is not None:
            previous = self._previous_fit
            if previous.store and previous.fingerprint.get("scope") == "main" and len(display_list) > 1:
                preferred = previous.store.find(self.screens.fingerprints(self.runtime), self.screens.monitors)
                if preferred and preferred[0].get("scope", "all") == "all":
                    self._previous_fit = None
            if self._previous_fit is not None:
                self._restore_previous()
        self._publish()

    def _invalidate_mapping(self, message):
        self._retry_point = None
        if self.runtime is not None:
            with self.runtime.lock:
                if self._previous_fit is not None and self.runtime.session.mapping_suspect:
                    self._previous_fit = None
                self.runtime.cancel_calibration(message)
        self.calibration_display = None
        self.calibration_surface = None
        self.notice = message
        self._hide_markers()
        self.dot_presenter.reset()

    def _active(self):
        if self.runtime is None:
            return False
        with self.runtime.lock:
            return self.runtime.session.stage in ("calibrate", "validate")

    @property
    def displays(self):
        return self.screens.displays

    @property
    def fit_scope(self):
        return self._scope if len(self.displays) > 1 else "main"

    @property
    def fit_displays(self):
        if self.calibration_surface is not None:
            return self.calibration_surface.displays
        return self.displays

    def fit_plan(self, scope, *, check=False):
        surface = self.screens.surface(scope)
        train, checks = surface.targets()
        # The first dot is shown again between the two sets, to notice glasses that moved.
        short = 1 + len(checks)
        count = len(train) + short
        eligible = self.fit_suspect and self._short_check
        if check and self.has_mapping:
            with self.runtime.lock:
                session = self.runtime.session
                eligible = (self.fit_displays == surface.displays and session.can_recheck() and
                            (session.width, session.height) == surface.size)
        if eligible and not self._full_retry and surface.mode == "quick":
            return FitPlan(count, fit_seconds(count), short, fit_seconds(short))
        return FitPlan(count, fit_seconds(count))

    def _calibrate_screens(self, scope, previous, check):
        runtime = self.runtime
        surface = self.screens.surface(scope)
        if check and self.fit_plan(scope, check=True).check_targets is None:
            raise CommandError("No matching saved fit to check. Choose a new screen fit.")
        prior = prior_target = None
        if previous:
            prior = previous.mapping, previous.offset
            if not check:
                old = self.screens.surface(previous.fingerprint.get("scope", "all"))
                prior_target = virtual_normalized(old.displays, display_pixel(surface.displays[0], (0.5, 0.5)))
        elif self.fit_suspect and not self._full_retry and self.calibration_store is not None:
            saved = self.calibration_store.find(self.screens.fingerprints_for(runtime, scope), self.screens.monitors)
            if saved:
                prior = saved[1], saved[2]
        if not runtime.calibrate(surface.width, surface.height, mode=surface.mode,
                                 require_presentation=True, targets=surface.targets()):
            raise CommandError("Both pupils need fresh tracking before calibration can start.")
        self._scope = scope
        self.calibration_display = surface.displays[0]
        self.calibration_surface = surface
        with runtime.lock:
            short = prior and runtime.session.compare_previous(
                *prior, recheck=check or self.fit_suspect, prior_target=prior_target, check_only=check)
        if check and not short:
            runtime.cancel_calibration()
            self._previous_fit = previous
            self._restore_previous()
            raise CommandError("The saved fit changed. Start again.")

    def _saved_scope(self, scope):
        runtime, store = self.runtime, self.calibration_store
        if (scope not in ("main", "all") or scope == self.fit_scope or len(self.displays) < 2 or
                self.connection_state != "connected" or not self.has_mapping or not store or
                self._quarantines.waiting_for(store)):
            return None
        with runtime.lock:
            session = runtime.session
            if (not runtime.ready or runtime.fault or runtime.stop_event.is_set() or
                    not runtime.assignment_confirmed or session.motion is not None):
                return None
            candidate = CalibrationSession(session.api, source_kind=session.source_kind, space_id=session.space_id)
        fingerprints = [fp for fp in self.screens.fingerprints(runtime) if fp.get("scope", "all") == scope]
        saved = store.find(fingerprints, self.screens.monitors)
        if not saved or saved[3]:
            return None
        fingerprint, mapping, offset, _ = saved
        display = self.screens.display_for(runtime, fingerprint, mapping)
        if display is None or not candidate.restore(mapping):
            return None
        if (candidate.width, candidate.height) != self.screens.surface(scope).size:
            return None
        return fingerprint, mapping, offset, display, candidate

    @property
    def fit_saved(self) -> bool:
        """False when the last passed fit could not be written to disk."""
        return self._fit_saved

    @property
    def needs_full_fit(self) -> bool:
        """The short check of a doubted fit failed, so only a new fit will do."""
        return self._full_retry

    def saved_fit_mode(self) -> str | None:
        """The other camera mode ("fast" or "detail"), when this same setup has
        a trusted fit saved for it."""
        self._check_owner()
        runtime, store = self.runtime, self.calibration_store
        if not self._tracking() or store is None or self.has_mapping or self.fit_suspect:
            return None
        with runtime.lock:
            session = runtime.session
            if session.stage != "align" or session.mapping_suspect:
                return None
            candidate = CalibrationSession(session.api, source_kind=session.source_kind)
        other = "fast" if runtime.eye_mode == "detail" else "detail"
        saved = store.find([{**fingerprint, "eye_mode": other} for fingerprint in self.screens.fingerprints(runtime)],
                           self.screens.monitors)
        if saved is None:
            return None
        fingerprint, mapping, _, suspect = saved
        if suspect:
            return None
        in_this_mode = {**fingerprint, "eye_mode": runtime.eye_mode}
        usable = self.screens.display_for(runtime, in_this_mode, mapping) is not None and candidate.restore(mapping)
        return other if usable else None

    def can_use_saved_fit(self, scope):
        self._check_owner()
        return self._saved_scope(scope) is not None

    @_wearer_action
    def use_saved_fit(self, scope: str) -> None:
        """Switch between the main screen and all screens without new dots."""
        self._take_fit_warning()
        runtime = self.runtime
        if not runtime or not self._connections_unchanged():
            raise CommandError("Confirm the eye cameras before changing screens.")
        with runtime.lock:
            fit_id, generation = runtime.session.calibration_id, runtime.generation
        saved = self._saved_scope(scope)
        if saved is None:
            raise CommandError("No matching saved fit for those screens.")
        fingerprint, mapping, offset, display, candidate = saved
        try:
            self.calibration_store.prefer(fingerprint, mapping, offset)
        except OSError as error:
            raise CommandError(f"Could not switch screen fits: {error}") from error
        with runtime.lock:
            # The eyes were followed while the file was written, and may have cast doubt on every fit.
            if (not self.has_mapping or runtime.session.calibration_id != fit_id or
                    runtime.generation != generation or not runtime.ready or runtime.fault or
                    runtime.stop_event.is_set() or not runtime.assignment_confirmed or
                    runtime.session.motion is not None):
                raise CommandError("Tracking changed while switching. Try again.")
            candidate.sequence = runtime.session.sequence
            candidate.run_id = runtime.session.run_id + 1
            runtime.session = candidate
            runtime.dot.clear()
            self._previous_fit = self.fit_failure = None
            self.calibration_store.bind(fingerprint, mapping)
            self._install_mapping(fingerprint, mapping, display, offset)
            self._fit_saved = True
            self._fit_frame = candidate.sequence

    def _change_cameras(self) -> CameraSettings:
        """The camera settings, when nothing is using the cameras for a fit."""
        if self.camera_settings is None:
            raise CommandError("Camera settings are unavailable for this session.")
        if self._active() or self.connection_state in ("starting", "stopping"):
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
        if runtime is None or self.connection_state != "connected" or not runtime.camera_views_ready():
            raise CommandError("Wait for fresh images from both eye cameras before confirming their sides.")
        settings.confirm(runtime.profile, runtime.camera_connections)
        runtime.confirm_camera_assignment()

    def _connected_runtime(self):
        if self.runtime is None or self.connection_state != "connected":
            raise CommandError("Start the eye cameras before using this control.")
        return self.runtime

    @_wearer_action
    def select_pupil(self, role: str, *, sequence: int, generation: int, x: float, y: float) -> None:
        """The wearer pointed at the pupil in one eye image."""
        self._connected_runtime()
        if self._active():
            raise CommandError("Cancel calibration before correcting a pupil lock.")
        self.eye_views.select_pupil(role, sequence=sequence, generation=generation, x=x, y=y)
        self.desktop_dot.shown = None
        if not self.has_mapping:
            self.calibration_display = self.calibration_surface = None
            self._hide_markers()

    @_wearer_action
    def start_screen_fit(self, scope: str, *, check: bool = False) -> None:
        """Show the fit dots on the "main" screen or on "all" of them. With
        check, test the active fit with a few dots instead of making a new one."""
        runtime = self._connected_runtime()
        self._take_fit_warning()
        if not getattr(runtime, "assignment_confirmed", True):
            raise CommandError("Confirm the eye camera sides before setting up screen gaze.")
        if self.reference is None or not self.displays:
            raise CommandError("Desktop calibration is unavailable on this display.")
        if self._active():
            raise CommandError("Calibration is already running.")
        previous_fit = self._remember_fit()
        self._calibrate_screens(scope, previous_fit, check)
        self.fit_failure = None
        if previous_fit is not None:
            self._previous_fit = previous_fit
        self._restart_dot()
        self.output_enabled = True
        self.reference.clear()

    @_wearer_action
    def resume_screen_fit(self) -> None:
        """Continue a fit that paused itself when it lost sight of the eyes."""
        self._connected_runtime().retry_target()

    @_wearer_action
    def cancel_screen_fit(self) -> None:
        """Stop the fit and go back to the one before it."""
        runtime = self._connected_runtime()
        self._take_fit_warning()
        if self._active():
            self.fit_failure = "Screen fit cancelled."
            runtime.cancel_calibration()
            self.output_enabled = self.fit_suspect
            self._hide_markers()
            self._restore_previous()

    def tick(self):
        self._check_owner()
        self._quarantines.retry_when_due()
        if self._closing_worker is not None and not self._closing_worker.is_alive():
            self._closing_worker.join()
            self._closing_worker = None
            if self._session_fault:
                self.connection_state, self.notice = "error", self._session_fault.message
                self._restart = False
            else:
                self.runtime = self.eye_views = None
                self.connection_state = "stopped"
            self._publish()
        if self.runtime is not None and self._closing_worker is None and not self._session_fault:
            with self.runtime.lock:
                if self.runtime.fault:
                    self.connection_state = "error"
                elif self.runtime.ready:
                    self.connection_state = "connected"
                else:
                    self.connection_state = "starting"
        if self._restart and self.runtime is None and self._closing_worker is None and not self.wants_quit:
            self._restart = False
            self.start()
        self._follow_fit()
        self._present()
        if time.monotonic() >= self._next_publish:
            self._publish()

    def _remember_fit(self):
        runtime = self.runtime
        if self.calibration_display is None or not self.has_mapping:
            return None
        with runtime.lock:
            mapping = self._export_fit()
            if mapping is None or not runtime.assignment_confirmed or runtime.session.mapping_suspect:
                return None
            fingerprint = self.screens.fingerprint(runtime, self._scope)
            return _PreviousFit(runtime.generation, self.calibration_store, fingerprint, mapping,
                                self.gaze_offset, self.output_enabled)

    def _export_fit(self) -> dict | None:
        """The active fit as it is saved, with the monitors it was made on."""
        mapping, monitors = self.runtime.export_calibration(), self.screens.monitors_for(self._scope)
        return {**mapping, "monitors": monitors} if mapping and monitors else mapping

    def _take_fit_warning(self):
        runtime = self.runtime
        if runtime is None:
            return
        with runtime.lock:
            session = runtime.session
            if not getattr(session, "fit_warning_pending", False):
                return
            session.fit_warning_pending = False
            eyes = self.screens.fingerprint(runtime, "all")["eyes"]
            if session.stage == "live":
                session.quarantined = True
                session.set_motion(None)
        self.fit_suspect = True
        self._previous_fit = None
        if self.desktop_dot.shown:
            self._suspect_point = self.desktop_dot.shown.pixel
        self.desktop_dot.shown = None
        self.notice = "The glasses may have moved. Settle them and check the screen fit."
        if self.calibration_store is not None:
            self._quarantines.add(self.calibration_store, eyes)
            self._check_recovery()

    def _check_recovery(self):
        """Whether the saved main-screen fit can prove itself with a few dots."""
        self._short_check = False
        if not self.screens.main_is_known:
            return
        runtime = self.runtime
        saved = self.calibration_store.find(self.screens.fingerprints_for(runtime, "main"), self.screens.monitors)
        if saved:
            prior = CalibrationSession(runtime.session.api, source_kind=runtime.session.source_kind)
            self._short_check = (prior.restore(saved[1]) and prior.can_recheck() and
                                 (prior.width, prior.height) == self.screens.surface("main").size)

    def _quarantine_unsaved(self, store: CalibrationStore, error: OSError) -> None:
        if self.calibration_store is not None and self.calibration_store.path == store.path:
            self.notice = f"Could not save the fit warning. Check the screen fit before restarting: {error}"

    def _connections_unchanged(self):
        try:
            self.runtime.check_camera_connections()
        except (OSError, RuntimeError) as error:
            self.notice = str(error)
            return False
        return True

    def _restore_previous(self):
        previous, runtime = self._previous_fit, self.runtime
        if previous is None or runtime is None:
            return
        display = self.screens.display_for(runtime, previous.fingerprint, previous.mapping)
        if display is not None and not self._connections_unchanged():
            self._previous_fit = None
            return
        with runtime.lock:
            if (self.connection_state != "connected" or not runtime.ready or runtime.fault or
                    not runtime.assignment_confirmed or runtime.stop_event.is_set() or
                    previous.generation != runtime.generation or previous.store is not self.calibration_store or
                    runtime.session.mapping_suspect):
                self._previous_fit = None
                return
            if display is None:
                return
            self._previous_fit = None
            if runtime.session.stage == "failed":
                runtime.cancel_calibration(self.fit_failure)
            if not runtime.restore_calibration(previous.mapping):
                return
        self._install_mapping(previous.fingerprint, previous.mapping, display, previous.offset)
        if previous.store is not None:
            previous.store.bind(previous.fingerprint, previous.mapping)
            self._note_screens(previous.store)
        self.output_enabled = previous.output_enabled
        self.notice = "Restored the previous checked screen fit."

    def _install_mapping(self, fingerprint, mapping, display, offset):
        self._scope = fingerprint.get("scope", "all")
        self.calibration_display = display
        self.calibration_surface = self.screens.surface(self._scope)
        self._saved_calibration_id = mapping["calibration_id"]
        self._fit_frame = None
        self._layout_generation = self.runtime.generation
        self.fit_suspect = self._full_retry = False
        self._suspect_point = None
        self.gaze_offset = offset
        self._restart_dot()

    def _note_screens(self, store):
        """The fit in use may be saved under older screen names, or without its monitors."""
        try:
            store.note_screens(self.screens.fingerprint(self.runtime, self._scope),
                               self.screens.monitors_for(self._scope))
        except OSError:
            logger.warning("Could not update the screen names of the saved fit", exc_info=True)

    def _follow_fit(self):
        """Keep the wearer's saved fit in step with the session."""
        self._take_fit_warning()
        runtime = self.runtime
        if runtime is None or self.connection_state != "connected":
            return
        with runtime.lock:
            stage, suspect = runtime.session.stage, runtime.session.mapping_suspect
            calibration_id = runtime.session.calibration_id
            if not getattr(runtime, "assignment_confirmed", True):
                self._previous_fit = None
                return
        if stage == "failed" and self.fit_failure is None:
            self._leave_failed_fit()
        elif stage == "live" and not suspect:
            self._keep_passed_fit(calibration_id)
        elif stage == "align":
            self._restore_saved_fit()

    def _leave_failed_fit(self):
        """Say why the fit failed and go back to the one before it, if that is still good."""
        with self.runtime.lock:
            session = self.runtime.session
            self.fit_failure = session.message
            if session.rechecking or session.check_only:
                self._full_retry = True
            if session.mapping_suspect:
                self._previous_fit = None
        self._restore_previous()
        self._publish()

    def _keep_passed_fit(self, calibration_id):
        """Start using a fit that has just passed its check, and save it."""
        self._previous_fit = None
        if calibration_id == self._saved_calibration_id or self.calibration_display is None:
            return
        runtime = self.runtime
        with runtime.lock:
            self._fit_frame = runtime.session.sequence
        self.gaze_offset = (0.0, 0.0)
        self.fit_suspect = self._full_retry = False
        self._suspect_point = None
        self._layout_generation = runtime.generation
        if self.calibration_store is not None:
            mapping = self._export_fit()
            if mapping is None:
                return
            self._fit_saved = self._save_fit(mapping)
        self._saved_calibration_id = calibration_id

    def _save_fit(self, mapping):
        fingerprint = self.screens.fingerprint(self.runtime, self._scope)
        try:
            if not self._quarantines.settled(self.calibration_store, fingerprint["eyes"]):
                raise OSError("Could not mark the old screen fits for checking.")
            self.calibration_store.save(fingerprint, json_safe(mapping))
        except OSError as error:
            self.notice = f"The screen mapping works but could not be saved: {error}"
            return False
        return True

    def _restore_saved_fit(self):
        """Bring back the wearer's fit, once for each session and screen layout."""
        runtime, store = self.runtime, self.calibration_store
        key = (self.runtime_id, self.displays)
        if (key == self._restore_key or not self.displays or store is None or
                self._layout_generation not in (None, runtime.generation) or
                self._saved_calibration_id is not None):
            return
        self._restore_key = key
        candidates = self.screens.fingerprints(runtime)
        if not self._quarantines.settled(store, candidates[0]["eyes"]):
            self.fit_suspect = self.output_enabled = True
            return
        try:
            saved = store.select(candidates, self.screens.monitors)
        except OSError:
            self._restore_key = None  # Another program may only be holding the file: look again next frame.
            if not self._restore_failed:
                logger.warning("Could not read the saved screen fits. Trying again on every frame.", exc_info=True)
            self._restore_failed = True
            return
        self._restore_failed = False
        if saved is None:
            return
        fingerprint, mapping, offset, suspect = saved
        display = self.screens.display_for(runtime, fingerprint, mapping)
        if display is None or not self._connections_unchanged():
            return
        if suspect:
            self._scope = fingerprint.get("scope", "all")
            self._check_recovery()
            self.fit_suspect = True
            self.notice = "The glasses may have moved. Settle them and check the screen fit."
        elif runtime.restore_calibration(mapping):
            self._install_mapping(fingerprint, mapping, display, offset)
            self._note_screens(store)
            self._fit_saved = True
            self.notice = "Restored your saved screen mapping. Set up screen gaze again only if the dot is off."
        else:
            return
        self.output_enabled = True
        self._publish()

    def _show_dot(self, view, **frame):
        if self.desktop_dot.show_gaze(view, self.fit_displays, **frame):
            self._retry_point = None
        elif self._retry_point is not None:
            self._show_retry_dot()
        else:
            self.desktop_dot.hide()

    def _show_retry_dot(self):
        self.desktop_dot.show_error(self._retry_point, "Reconnecting the eye cameras.")

    def _present_gaze(self, runtime, stage, simulated):
        live = stage == "live" and self.calibration_display is not None and self.displays
        if live:
            self.dot_presenter.surface_px = self.calibration_surface.size
        with runtime.lock:
            now = runtime.capture_api.now()
            motion = runtime.session.motion
            hold = ""
            if motion and not motion.current(now):
                hold = motion.error or motion.problem or "Hold still while the cameras catch up."
            self._feed_presenter(runtime.session, motion, hold)
            sample_ns = self._shown_sample_ns(runtime, simulated)
            generation = runtime.generation
            glasses_off = runtime.glasses_off(now.value_ns)
            fault = runtime.stream_fault(now.value_ns)
        if not live:
            self.dot_presenter.reset()
            self.desktop_dot.hide()
            return
        self.desktop_dot.simulated = simulated
        view = self.dot_presenter.render(now.value_ns, glasses_off=glasses_off,
                                         fault=fault.message if fault else None, hold=hold)
        self._show_dot(view, now_ns=now.value_ns, sample_ns=sample_ns, generation=generation)

    def _feed_presenter(self, session, motion, hold):
        """Give the presenter each new pair of eye estimates once. Call with the runtime lock held."""
        presenter = self.dot_presenter
        rms = session.metrics.get("normalized_rms") if isinstance(session.metrics, dict) else None
        measured = isinstance(rms, (int, float)) and math.isfinite(rms) and rms > 0
        presenter.base_error_px = (rms * math.hypot(*presenter.surface_px) / math.sqrt(2) if measured else
                                   presenter.DEFAULT_ERROR_PX)
        if self._fit_frame is not None and session.sequence != self._fit_frame and session.eye_estimates:
            presenter.reset()
            self._fit_frame = None
        if session.sequence == self._dot_sequence:
            return
        self._dot_sequence = session.sequence
        if session.eye_estimates and not hold and self._presented_motion is not motion:
            presenter.reset()
            self._presented_motion = motion
        dx, dy = (0, 0) if motion else self.gaze_offset
        presenter.update(session.eye_estimates_ns, {
            eye: ((point[0] + dx, point[1] + dy), *rest)
            for eye, (point, *rest) in session.eye_estimates.items() if not hold})

    def _shown_sample_ns(self, runtime, simulated):
        """When the gaze being drawn was seen. None for the frame that ended the
        fit, which still shows the wearer looking at the last fit dot."""
        session = runtime.session
        if session.sequence == self._fit_frame:
            return None
        if simulated:
            return min((seen_ns for _, _, seen_ns in session.eye_estimates.values()), default=None)
        sample = runtime.dot.last_valid_sample
        return sample.sample_time.value_ns if sample is not None and sample.sequence == session.sequence else None

    @property
    def fault(self) -> Fault | None:
        """The one problem to tell the wearer about: the cameras first, then the
        display, then a stream that has only just gone quiet."""
        runtime = self.runtime
        if self.connection_state == "error":
            return self._session_fault or runtime.fault
        if self.display_fault is not None:
            return self.display_fault
        if self.connection_state == "connected":
            return runtime.stream_fault(runtime.capture_api.now().value_ns)
        return None

    def _present(self):
        """Draw the fit marker and the dot for this tick.

        A drawing can fail for a moment, for example while Windows changes the
        displays. That is reported and tried again on the next tick. It never
        touches the wearer's fit, so the dot returns with the first good frame.
        """
        reference_fault = self._draw(self._present_reference)
        if reference_fault and self._active():
            self._draw(self._abandon_unseen_fit)
        dot_fault = self._draw(self._present_dot)
        if dot_fault:
            self.desktop_dot.forget()
            self._retire_stuck_dot(dot_fault)
        else:
            self._undrawn_since = None
        self.display_fault = dot_fault or reference_fault

    def _draw(self, draw) -> Fault | None:
        try:
            draw()
        except Exception as error:
            if self.display_fault is None:
                logger.error("Could not draw on the desktop. Trying again on every frame.", exc_info=error)
            return Fault(FaultCode.DISPLAY_FAILED, str(error) or type(error).__name__)
        return None

    def _retire_stuck_dot(self, fault):
        """A dot that is no longer redrawn still looks live. After as long as a
        blink may last, grey it where it is, or hide it if that fails too."""
        now = time.monotonic()
        if self._undrawn_since is None:
            self._undrawn_since = now
        dot = self.desktop_dot
        if dot.drawn_at is None or now - self._undrawn_since < DotPresenter.BLINK_NS / 1e9:
            return
        if self._draw(lambda: dot.show_error(dot.drawn_at, fault.message)):
            dot.forget()
            self._draw(dot.hide)

    def _abandon_unseen_fit(self):
        """A fit whose dots cannot be seen would only record guesses."""
        message = "Desktop marker unavailable. Check the display and reconnect."
        self._take_fit_warning()
        self.runtime.cancel_calibration(message)
        self.fit_failure = message
        self.output_enabled = self.fit_suspect
        self._restore_previous()
        self._hide_markers()

    def _tracking(self):
        return (self.runtime is not None and self.connection_state == "connected" and
                getattr(self.runtime, "assignment_confirmed", True))

    def _present_reference(self):
        if not self._tracking():
            return
        runtime = self.runtime
        _, target, _, _, _, _, collection = runtime.snapshot()
        with runtime.lock:
            if runtime.session.source_kind != SourceKind.LIVE:
                collection = {**collection, "simulated": True}
        if self.reference is not None:
            self.reference.show(target, collection, self.calibration_surface, time.monotonic(),
                                runtime.present_target)

    def _present_dot(self):
        self.desktop_dot.forget()
        if self._retry_point is not None:
            if not self._tracking():
                self._show_retry_dot()
                return
            if not self.has_mapping:
                self._retry_point = None
        if self.connection_state != "connected" or self.runtime is None:
            self._present_disconnected()
            return
        runtime = self.runtime
        if not getattr(runtime, "assignment_confirmed", True):
            self._hide_markers()
            return
        if self.desktop_dot.marker is None:
            return
        with runtime.lock:
            stage = runtime.session.stage
            simulated = runtime.session.source_kind != SourceKind.LIVE
        if stage in ("calibrate", "validate") or not self.output_enabled:
            self.dot_presenter.reset()
            self.desktop_dot.hide()
        elif self.fit_suspect and self.displays:
            self._present_suspect(runtime, stage, simulated)
        else:
            self._present_gaze(runtime, stage, simulated)

    def _present_disconnected(self):
        """A failed camera keeps the dot where it was, in the error look."""
        keep = (self.connection_state == "error" and self.output_enabled and
                self.desktop_dot.marker is not None and self.dot_presenter.has_point)
        self._hide_markers(dot=not keep)
        if keep:
            self._show_dot(self.dot_presenter.render(None, fault=self.fault.message))
        else:
            self.dot_presenter.reset()

    def _present_suspect(self, runtime, stage, simulated):
        """Hold a visibly uncertain dot until the wearer checks the fit."""
        with runtime.lock:
            disagreeing = runtime.session.quarantined and len(runtime.session.eye_estimates) == 2
        if disagreeing:
            self._present_gaze(runtime, stage, simulated)
            return
        if runtime.glasses_off(runtime.capture_api.now().value_ns):
            self.desktop_dot.hide()
            return
        point = self._suspect_point or next(
            (d for d in self.displays if d.primary), self.displays[0]).point((0.5, 0.95))
        self.desktop_dot.simulated = simulated
        self.desktop_dot.show_notice(point, "lost", "Check the screen fit. Pointer actions are off.",
                                     DotPresenter.MAX_HALO_PX)

    def _publish(self):
        """Refresh the plain-data snapshot the windows read."""
        runtime, fault = self.runtime, self.fault
        if runtime is None:
            simulated, cameras = False, {}
            readiness = {"can_calibrate": False, "reason": "Start the eye cameras to continue."}
            fit = {"stage": "align", "message": "Start your eye cameras when ready.",
                   "collection": {"phase": "inactive"}, "metrics": None}
        else:
            with runtime.lock:
                now = runtime.capture_api.now()
                simulated = runtime.session.source_kind != SourceKind.LIVE
                readiness = self._readiness(now)
                stage, _, message, metrics, _, _, collection = runtime.snapshot()
                fit = {"stage": stage, "message": message, "metrics": metrics,
                       "collection": {key: value for key, value in collection.items() if key != "token"}}
            cameras = self._camera_rows(now)
        self.state = json_safe({
            "runtime_id": self.runtime_id, "test_mode": simulated,
            "connection": {"state": self.connection_state},
            "fault": {"code": fault.code, "message": fault.message} if fault else None,
            "notice": self.notice,
            "cameras": cameras,
            "readiness": readiness,
            "calibration": {**fit, "fit_suspect": self.fit_suspect},
            "output": {"enabled": self.output_enabled, "visible": self.desktop_dot.visible, "dot": self.dot_status},
            "offset": list(self.gaze_offset),
        })
        self._next_publish = time.monotonic() + self.PUBLISH_SECONDS

    def _readiness(self, now):
        """Whether a screen fit can start, and what it waits for. Call with the runtime lock held."""
        runtime = self.runtime
        eyes = [runtime.observations[role] for role in EYE_ROLES if role in runtime.observations]
        usable = self._steady.setdefault("pupils", Steady()).update(
            runtime.selected_regions == set(EYE_ROLES) and runtime.session.usable(tuple(eyes), now), now.value_ns)
        ready = False
        if not getattr(runtime, "assignment_confirmed", True):
            reason = "Check and confirm the eye sides in Your eye cameras."
        elif runtime.session.stage in ("calibrate", "validate"):
            reason = "Calibration is in progress."
        elif self.reference is None:
            reason = "Desktop calibration is unavailable on this platform."
        elif not (usable and runtime.ready and self.displays and self.connection_state == "connected"):
            reason = "Both pupils need fresh tracking before you can continue."
        else:
            ready, reason = True, "Ready to set up screen gaze."
        return {"can_calibrate": ready, "reason": reason}

    def _camera_rows(self, now):
        """Each camera's rates, with a badge that does not blink. tracking_state stays raw for diagnostics."""
        rows = self.runtime.performance_snapshot()
        for role, row in rows.items():
            raw = row.get("tracking_state")
            steady = self._steady.setdefault(role, Steady()).update(raw == "tracking", now.value_ns)
            if raw != "stale" and steady:
                row["status_state"] = "tracking"
            else:
                row["status_state"] = "acquiring" if raw == "tracking" else raw
        return rows

    @property
    def has_mapping(self):
        if self.fit_suspect or self.runtime is None or self.calibration_display is None:
            return False
        with self.runtime.lock:
            return self.runtime.session.stage == "live" and not self.runtime.session.mapping_suspect

    def use_calibration_store(self, store):
        """Switch wearer: drop the current mapping and restore the new
        wearer's saved one on the next tick, if it fits these cameras."""
        self._check_owner()
        self._take_fit_warning()
        self.calibration_store = store
        self._forget_fit()
        if self.runtime is not None:
            reset = getattr(self.runtime, "reset", self.runtime.cancel_calibration)
            reset("Switched wearer.")
        self._retry_point = None
        self._hide_markers()
        self._restart_dot()
        self.output_enabled = False
        self.calibration_display = self.calibration_surface = None
        self._publish()

    TRACKED_LOOKS = ("tracking", "one_eye")
    GAZE_POINT_MAX_AGE_NS = DotPresenter.HOLD_NS

    def start_motion(self):
        """Start the head-movement preview on the active fit. Returns it with
        the key its screen reference is saved under."""
        from .head_motion import HeadMotion
        self._check_owner()
        runtime = self.runtime
        if (not runtime or self.connection_state != "connected" or self.gaze_pixel() is None or
                self.calibration_store is None or sum(d.primary for d in self.displays) != 1):
            raise CommandError("Confirm the eyes and check your saved fit first.")
        config = next((item for item in runtime.profile if item.role == "world"), None)
        if config is None or (runtime.session.source_kind == SourceKind.SIMULATED and
                              getattr(runtime.world, "scene", None) is None):
            raise CommandError("Use the glasses profile with all three cameras.")
        if runtime.scene_worker and runtime.scene_worker.thread.is_alive():
            raise CommandError("Front camera is closing. Try again in a moment.")
        with runtime.lock:
            key = {"fit": runtime.session.calibration_id, "offset": list(self.gaze_offset),
                   "camera": device_key(config.device_instance_id, config.platform),
                   "orientation": int(config.orientation)}
        motion = HeadMotion(self.fit_displays, self.gaze_offset, self.calibration_store.scene_reference(key))
        with runtime.lock:
            if (not runtime.ready or runtime.stop_event.is_set() or not runtime.assignment_confirmed or
                    runtime.session.stage != "live" or
                    runtime.session.mapping_suspect or runtime.session.calibration_id != key["fit"]):
                raise CommandError("Check both eyes and your saved screen fit first.")
            self._motion_fit_id = key["fit"]
            self._run_motion(motion, config)
        return motion, key

    def _run_motion(self, motion, scene_camera):
        """Call with the runtime lock held."""
        runtime = self.runtime
        runtime.dot.clear()
        runtime.session.set_motion(motion)
        runtime.scene_worker = motion
        motion.start(runtime, scene_camera)

    def realign_motion(self) -> HeadMotion | None:
        """Check the screen again for the running preview, with a new scene
        worker if the last one failed. None when there is nothing to realign."""
        from .head_motion import HeadMotion
        self._check_owner()
        runtime = self.runtime
        if not self._tracking() or self.fit_suspect:
            return None
        with runtime.lock:
            session, motion = runtime.session, runtime.session.motion
            if (motion is None or not runtime.ready or runtime.stop_event.is_set() or session.stage != "live" or
                    session.mapping_suspect or session.calibration_id != self._motion_fit_id or
                    motion.displays != tuple(self.fit_displays)):
                return None
            if motion.error:
                if motion.thread.is_alive():
                    raise CommandError("Front camera is closing. Try again in a moment.")
                scene_camera = next(config for config in runtime.profile if config.role == "world")
                motion = HeadMotion(self.fit_displays, self.gaze_offset)
                self._run_motion(motion, scene_camera)
            elif motion.registering:
                return None
            else:
                motion.realign()
                runtime.dot.clear()
            return motion

    def stop_motion(self):
        self._check_owner()
        if self.runtime is not None:
            with self.runtime.lock:
                if self.runtime.session.motion is not None:
                    self.runtime.session.set_motion(None)
                    self.runtime.dot.clear()
                    self.desktop_dot.shown = None

    def gaze_pixel(self) -> tuple[int, int] | None:
        """Where the wearer looks, for pointer actions. None unless the dot on
        the desktop shows a current gaze on the same screen as the estimate."""
        shown, runtime = self.desktop_dot.shown, self.runtime
        if (shown is None or shown.pixel is None or shown.sample_ns is None or
                shown.view.state not in self.TRACKED_LOOKS or self.dot_presenter.confirming_move or
                not self.output_enabled or not self._tracking()):
            return None
        with runtime.lock:
            now = runtime.capture_api.now()
            if (not self.has_mapping or not runtime.ready or runtime.fault or runtime.stop_event.is_set() or
                    runtime.session.motion is not None or shown.generation != runtime.generation or
                    not now.valid or not 0 <= now.value_ns - shown.sample_ns <= self.GAZE_POINT_MAX_AGE_NS):
                return None
            pixel = self.calibration_surface.point(shown.view.point)
            estimates = self._estimates_now(now)
            if pixel is None or not estimates or not all(self._agrees(point, pixel) for point in estimates):
                return None
            return pixel

    def _estimates_now(self, now):
        """The newest gaze, unsmoothed and as exported. Empty when either is missing or old."""
        runtime, session = self.runtime, self.runtime.session
        if not session.eye_estimates or session.unfiltered_point is None:
            return []
        if session.source_kind == SourceKind.SIMULATED:
            return [session.unfiltered_point]
        if session.source_kind != SourceKind.LIVE:
            return []  # A replay never steers the pointer.
        sample, point = runtime.dot.last_valid_sample, runtime.dot.render(now).point
        if (point is None or sample is None or sample.sequence != session.sequence or
                sample.calibration_id != session.calibration_id or
                now.value_ns - sample.sample_time.value_ns > self.GAZE_POINT_MAX_AGE_NS):
            return []
        return [session.unfiltered_point, point]

    def _agrees(self, estimate, shown_pixel):
        """The estimate lands on the screen the dot is on, and has not jumped since it was drawn."""
        surface = self.calibration_surface
        if len(self.fit_displays) < len(self.displays) and surface.point(estimate) is None:
            return False
        current = surface.point(tuple(value + delta for value, delta in zip(estimate, self.gaze_offset)))
        if current is None or not any(d.contains(current) and d.contains(shown_pixel) for d in self.fit_displays):
            return False
        jump = DotPresenter.SACCADE_CONFIRM_DEG * DotPresenter.PIXELS_PER_DEGREE
        return self.runtime.session.sequence == self._dot_sequence or math.dist(current, shown_pixel) <= jump

    MAX_OFFSET = 0.35

    def fix_offset(self, pointer):
        """The wearer looks at the mouse pointer and presses: shift the dot so
        the current gaze lands on the pointer. Returns the new offset."""
        self._check_owner()
        if self.gaze_pixel() is None:
            raise CommandError("EyeTrack can't see your eyes right now. Look at the pointer and try again.")
        view = self.desktop_dot.shown.view
        target = virtual_normalized(self.fit_displays, pointer)
        if target is None or view.point is None or not any(d.contains(pointer) for d in self.fit_displays):
            raise CommandError("The pointer is outside the screens EyeTrack knows.")
        offset = (self.gaze_offset[0] + target[0] - view.point[0],
                  self.gaze_offset[1] + target[1] - view.point[1])
        if math.hypot(*offset) > self.MAX_OFFSET:
            raise CommandError("That is too far from where EyeTrack sees your gaze. "
                               "Look right at the pointer and press again.")
        self.set_gaze_offset(offset)
        self._publish()
        return offset

    def set_gaze_offset(self, offset: tuple[float, float]) -> None:
        """Move the dot by a correction in normalized screen units. Pointer
        actions wait for the first gaze drawn with it."""
        self._check_owner()
        self.gaze_offset = offset
        self._restart_dot()

    @property
    def stopped(self):
        return self.runtime is None and self._closing_worker is None

    def close(self):
        self._check_owner()
        self.wants_quit = True
        self.stop()
        if self._closing_worker is not None:
            self._closing_worker.join()
            self.tick()
