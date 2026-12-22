"""Application state and commands, separate from capture, HTTP, and widgets."""
from __future__ import annotations

from concurrent.futures import Future
from dataclasses import asdict, dataclass
import json
import logging
import math
from queue import Empty, Full, Queue
import secrets
import threading
import time
from typing import TYPE_CHECKING

from .calibration_store import fit_geometry
from .camera_settings import _device_key
from .desktop import (clamp_to_displays, desktop_point, desktop_targets, display_normalized,
                      display_pixel, virtual_normalized, virtual_pixel)
from .dot_presenter import DotPresenter
from .errors import Fault, FaultCode, fault_from
from .eye_views import EyeViews
from .presentation import ReferencePresenter
from .samples import SourceKind
from .steady import Steady
from .tracking import (CalibrationSession, QUICK_TRAIN_TARGETS, QUICK_VALIDATION_TARGETS,
                       TRAIN_TARGETS, VALIDATION_TARGETS)

if TYPE_CHECKING:
    from .head_motion import HeadMotion

logger = logging.getLogger(__name__)


class CommandError(ValueError):
    pass


@dataclass(frozen=True)
class FitPlan:
    targets: int
    seconds: int
    check_targets: int | None = None
    check_seconds: int | None = None


@dataclass(frozen=True)
class _PreviousFit:
    generation: int
    store: object
    fingerprint: dict
    mapping: dict
    offset: tuple
    output_enabled: bool
    output_mode: str


class _DesktopSurface:
    """Maps virtual-desktop-normalized coordinates to pixels for the presenter."""

    def __init__(self, displays):
        self.displays = tuple(displays)
        self.width = max(d.left + d.width for d in displays) - min(d.left for d in displays)
        self.height = max(d.top + d.height for d in displays) - min(d.top for d in displays)

    def point(self, normalized):
        return desktop_point(self.displays, normalized)

    def targets(self, mode):
        train, checks = ((QUICK_TRAIN_TARGETS, QUICK_VALIDATION_TARGETS) if mode == "quick"
                         else (TRAIN_TARGETS, VALIDATION_TARGETS))
        return (desktop_targets(self.displays, train, minimum=7),
                desktop_targets(self.displays, checks, minimum=3))


_Steady = Steady  # onboarding.py still imports this name.


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class AppController:
    """Owned by the desktop UI thread; transport sees only immutable snapshots.

    A request thread can enqueue a command or obtain a preview through the
    runtime's lock. It cannot acknowledge references or call desktop widgets.
    """
    def __init__(self, runtime_factory, *, reference=None, dot_marker=None, fiducials=None,
                 all_screens=False, camera_settings=None, calibration_store=None):
        self.runtime_factory = runtime_factory
        self.camera_settings = camera_settings
        self.calibration_store = calibration_store
        self._forget_fit()
        self._pending_quarantine = {}
        self._next_quarantine_retry = 0
        self.reference, self.dot_marker, self.fiducials = reference, dot_marker, fiducials
        self.all_screens = all_screens
        self.displays = ()
        self.selected_display = None
        self.calibration_display = None
        self.calibration_surface = None
        self.pace, self.mode = "auto", "quick"
        self.output_mode, self.output_enabled = "gaze", False
        self.connection_state, self.notice = "stopped", None
        self.runtime_id = secrets.token_hex(12)
        self.runtime = self.eye_views = None
        self._commands = Queue(maxsize=32)
        self._published_lock = threading.Lock()
        self._state_json = b"{}"
        self.state = {}
        self._closing_worker = None
        self._session_fault: Fault | None = None
        self._restart = False
        self.wants_quit = False
        self._next_publish = 0.0
        self._owner = threading.get_ident()
        self._dot_visible = False
        self.dot_presenter = DotPresenter()
        self._presented_motion = None
        self._dot_sequence = self._fit_frame = None
        self._dot_frame = (False, False)
        self._offscreen_since = None
        self.dot_status = None
        self.display_fault: Fault | None = None
        self._steady = {}
        self._last_dot = None
        self._retry_dot = None
        self._motion_fit_id: int | None = None
        self._publish()

    def _forget_fit(self):
        self._scope = "main"
        self._short_check = False
        self._saved_calibration_id = self._restore_key = None
        self._previous_fit = self.fit_failure = None
        self.fit_suspect = self._full_retry = False
        self._suspect_point = self._layout_generation = None
        self.gaze_offset = (0.0, 0.0)

    def _check_owner(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError("App commands must run on the desktop UI thread")

    def state_bytes(self):
        with self._published_lock:
            return self._state_json

    def submit(self, command):
        future = Future()
        if not isinstance(command, dict):
            future.set_exception(CommandError("A command must be an object"))
            return future
        try:
            self._commands.put_nowait((dict(command), future))
        except Full:
            future.set_exception(CommandError("The controls are busy. Try again."))
        return future

    def start(self):
        self._check_owner()
        if self.wants_quit:
            raise CommandError("EyeTrack is closing.")
        if self.runtime is not None or self._closing_worker is not None:
            raise CommandError("The cameras are already running or still stopping.")
        self.runtime_id = secrets.token_hex(12)
        self._session_fault = None
        self._last_dot = self._offscreen_since = None
        self._forget_fit()
        try:
            self.runtime = self.runtime_factory()
        except (OSError, RuntimeError, ValueError) as error:
            self.connection_state, self._session_fault = "error", fault_from(error)
            self._publish()
            return
        self.eye_views = EyeViews(self.runtime)
        self._steady = {}
        self.dot_presenter.reset()
        self._dot_sequence = self._fit_frame = None
        self.connection_state, self.notice = "starting", None
        self.calibration_display = None
        self.calibration_surface = None
        self.runtime.start()
        self._publish()

    def _hide_markers(self, *, dot=True):
        self._last_dot = None
        self.dot_status = None
        if self.reference is not None:
            self.reference.clear()
        if dot and self.dot_marker is not None:
            self.dot_marker.hide()
        if self.fiducials is not None:
            self.fiducials.hide()
            if self.runtime is not None:
                self.runtime.fiducials_active = False
        self._dot_visible = False

    def stop(self, *, restart=False):
        self._check_owner()
        self._take_fit_warning()
        self._retry_quarantines()
        self._previous_fit = self.fit_failure = None
        self._restart = restart
        if not restart:
            self._retry_dot = None
        elif (self.connection_state == "error" and self._dot_visible and self._last_dot and
              self._last_dot[1] is not None):
            self._retry_dot = (self._last_dot[1], self._dot_frame[1])
        self.output_enabled = False
        self._hide_markers(dot=self._retry_dot is None)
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
        previous = self.selected_display
        had_displays = bool(self.displays)
        if had_displays and self.has_mapping:
            self._previous_fit = self._remember_fit()
            self._layout_generation = self.runtime.generation
        if self._active():
            self.fit_failure = "The display layout changed during the fit. The new fit was stopped."
        self.displays = display_list
        self.selected_display = next(
            (item for item in display_list if previous and item.identity == previous.identity),
            display_list[0] if display_list else None)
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
                preferred = previous.store.find(self.fit_fingerprints(self.runtime))
                if preferred and preferred[0].get("scope", "all") == "all":
                    self._previous_fit = None
            if self._previous_fit is not None:
                self._restore_previous()
        self._publish()

    def _invalidate_mapping(self, message):
        self._retry_dot = None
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

    def _configure(self, command):
        if self._active():
            raise CommandError("Finish or cancel calibration before changing its settings.")
        if set(command) - {"action", "runtime_id", "display", "pace", "mode"}:
            raise CommandError("Unknown setup option")
        pace, mode = command.get("pace", self.pace), command.get("mode", self.mode)
        if pace not in ("auto", "manual"):
            raise CommandError("Choose automatic or manual pacing")
        if mode not in ("quick", "full"):
            raise CommandError("Choose five or nine calibration points")
        display = self.selected_display
        if "display" in command:
            display = next((item for item in self.displays if item.identity == command["display"]), None)
            if display is None:
                raise CommandError("That display is no longer connected.")
        self.pace, self.mode = pace, mode
        if display != self.selected_display:
            self.selected_display = display

    @property
    def fit_scope(self):
        return self._scope if len(self.displays) > 1 else "main"

    @property
    def fit_displays(self):
        if isinstance(self.calibration_surface, _DesktopSurface):
            return self.calibration_surface.displays
        return self.displays

    def _fit_surface(self, scope):
        if scope not in ("main", "all"):
            raise CommandError("Choose the main screen or all screens.")
        screens = self.displays
        if scope == "main" and len(screens) > 1:
            screens = tuple(d for d in screens if d.primary)
            if len(screens) != 1:
                raise CommandError("Choose a main screen in Windows display settings first.")
        if not screens:
            raise CommandError("Connect a screen first.")
        return _DesktopSurface(sorted(screens, key=lambda d: not d.primary))

    def fit_plan(self, scope, *, check=False):
        """Estimate stage time without pauses or retries, including paint and frame cadence."""
        surface = self._fit_surface(scope)
        mode = "full" if len(surface.displays) > 1 else self.mode
        train, checks = surface.targets(mode)
        count = len(train) + 1 + len(checks)

        def seconds(n):
            session = CalibrationSession
            total = session.START_NS + session.VALIDATION_START_NS
            total += n * (session.SETTLE_NS + session.COLLECT_NS + session.FEEDBACK_NS)
            return round(total / 1e9 + (n - 1) * ReferencePresenter.TRANSIT_SECONDS + n * 0.08)

        eligible = self.fit_suspect and self._short_check
        if check and self.has_mapping:
            with self.runtime.lock:
                eligible = (self.fit_displays == surface.displays and self.runtime.session.can_recheck() and
                            (self.runtime.session.width, self.runtime.session.height) ==
                            (surface.width, surface.height))
        if eligible and not self._full_retry and mode == "quick":
            short = 1 + len(checks)
            return FitPlan(count, seconds(count), short, seconds(short))
        return FitPlan(count, seconds(count))

    def _start_screen_fit(self, scope, previous, check):
        runtime = self.runtime
        surface = self._fit_surface(scope)
        if check and self.fit_plan(scope, check=True).check_targets is None:
            raise CommandError("No matching saved fit to check. Choose a new screen fit.")
        mode = "full" if len(surface.displays) > 1 else self.mode
        prior = prior_target = None
        if previous and not previous.mapping["world_mode"]:
            prior = previous.mapping, previous.offset
            if not check:
                old = self._fit_surface(previous.fingerprint.get("scope", "all"))
                prior_target = virtual_normalized(old.displays, display_pixel(surface.displays[0], (0.5, 0.5)))
        elif self.fit_suspect and not self._full_retry and self.calibration_store is not None:
            saved = self.calibration_store.find(self._recovery_fingerprints(runtime, scope))
            if saved:
                prior = saved[1], saved[2]
        if not runtime.calibrate(surface.width, surface.height, guided=self.pace == "auto", mode=mode,
                                 require_presentation=True, targets=surface.targets(mode)):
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
                any(path == store.path for path, _ in self._pending_quarantine)):
            return None
        with runtime.lock:
            session = runtime.session
            if (not runtime.ready or runtime.fault or runtime.stop_event.is_set() or
                    not runtime.assignment_confirmed or session.motion is not None or session.world_mode):
                return None
            candidate = CalibrationSession(session.api, source_kind=session.source_kind, space_id=session.space_id)
        fingerprints = [fp for fp in self.fit_fingerprints(runtime) if fp.get("scope", "all") == scope]
        saved = store.find(fingerprints)
        if not saved or saved[3]:
            return None
        fingerprint, mapping, offset, _ = saved
        display = self._matching_display(fingerprint, mapping)
        if display is None or not candidate.restore(mapping):
            return None
        surface = self._fit_surface(scope)
        if (candidate.width, candidate.height) != (surface.width, surface.height):
            return None
        return fingerprint, mapping, offset, display, candidate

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
        saved = store.find([{**fingerprint, "eye_mode": other} for fingerprint in self.fit_fingerprints(runtime)])
        if saved is None:
            return None
        fingerprint, mapping, _, suspect = saved
        if suspect or mapping.get("world_mode") is not False:
            return None
        in_this_mode = {**fingerprint, "eye_mode": runtime.eye_mode}
        usable = self._matching_display(in_this_mode, mapping) is not None and candidate.restore(mapping)
        return other if usable else None

    def can_use_saved_fit(self, scope):
        self._check_owner()
        return self._saved_scope(scope) is not None

    def _use_saved_fit(self, scope):
        self._take_fit_warning()
        runtime = self.runtime
        if not runtime or not self._connections_unchanged():
            raise CommandError("Confirm the eye cameras before changing screens.")
        with runtime.lock:
            saved = self._saved_scope(scope)
            if saved is None:
                raise CommandError("No matching saved fit for those screens.")
            fingerprint, mapping, offset, display, candidate = saved
            try:
                self.calibration_store.prefer(fingerprint, mapping, offset)
            except OSError as error:
                raise CommandError(f"Could not switch screen fits: {error}") from error
            candidate.sequence = runtime.session.sequence
            candidate.run_id = runtime.session.run_id + 1
            runtime.session = candidate
            runtime.dot.clear()
            self._previous_fit = self.fit_failure = None
            self._install_mapping(fingerprint, mapping, display, offset)
            self._fit_frame = candidate.sequence

    def _execute(self, command):
        self._check_owner()
        if command.get("runtime_id") != self.runtime_id:
            raise CommandError("This camera session has changed. Try the action again.")
        action = command.get("action")
        if self.wants_quit and action != "quit":
            raise CommandError("EyeTrack is closing.")
        allowed = {
            "start": set(), "stop": set(), "quit": set(), "reconnect": set(),
            "configure": {"display", "pace", "mode"}, "output": {"mode", "enabled"},
            "calibrate": {"world", "scope", "check"}, "pause": set(), "resume": set(), "cancel": set(),
            "use_saved_fit": {"scope"},
            "collect": set(),
            "select_pupil": {"role", "sequence", "generation", "x", "y"},
            "swap_eyes": set(), "confirm_cameras": set(), "refresh_cameras": set(),
            "assign_cameras": {"bindings"}, "camera_mode": {"mode"},
        }.get(action)
        if allowed is not None and set(command) - {"action", "runtime_id"} - allowed:
            raise CommandError("Unknown option for this action")
        if action == "reconnect" and self.connection_state == "stopping":
            raise CommandError("The previous camera session is still stopping.")
        self.notice = None
        if action == "start":
            self.start()
        elif action in ("stop", "reconnect"):
            self.stop(restart=action == "reconnect")
        elif action == "quit":
            self.wants_quit = True
            self.stop()
        elif action == "configure":
            self._configure(command)
        elif action == "use_saved_fit":
            self._use_saved_fit(command.get("scope"))
        elif action in ("swap_eyes", "assign_cameras", "confirm_cameras",
                        "refresh_cameras", "camera_mode"):
            if self.camera_settings is None:
                raise CommandError("Camera settings are unavailable for this session.")
            if self._active() or self.connection_state in ("starting", "stopping"):
                raise CommandError("Finish or cancel calibration and wait for the cameras before changing them.")
            if action == "refresh_cameras":
                self.camera_settings.refresh()
            elif action == "confirm_cameras":
                if (self.runtime is None or self.connection_state != "connected" or
                        not self.runtime.camera_views_ready()):
                    raise CommandError("Wait for fresh images from both eye cameras before confirming their sides.")
                self.camera_settings.confirm(self.runtime.profile, self.runtime.camera_connections)
                self.runtime.confirm_camera_assignment()
            else:
                if action == "camera_mode":
                    self.camera_settings.set_mode(command.get("mode"))
                elif action == "swap_eyes":
                    self.camera_settings.swap_eyes()
                else:
                    self.camera_settings.assign(command.get("bindings"))
                self.stop(restart=True)
        elif action == "output":
            mode, enabled = command.get("mode"), command.get("enabled")
            if mode not in ("gaze", "right_motion", "left_motion") or type(enabled) is not bool:
                raise CommandError("Invalid desktop dot setting")
            if enabled and self.runtime is not None and not getattr(self.runtime, "assignment_confirmed", True):
                raise CommandError("Confirm the eye camera sides before enabling the desktop dot.")
            self.output_mode, self.output_enabled = mode, enabled
            self._last_dot = self._retry_dot = None
        elif action in ("calibrate", "pause", "resume", "cancel", "collect", "select_pupil"):
            if self.runtime is None or self.connection_state != "connected":
                raise CommandError("Start the eye cameras before using this control.")
            runtime = self.runtime
            if action == "calibrate":
                self._take_fit_warning()
                if not getattr(runtime, "assignment_confirmed", True):
                    raise CommandError("Confirm the eye camera sides before setting up screen gaze.")
                display = self.selected_display
                if self.reference is None or display is None:
                    raise CommandError("Desktop calibration is unavailable on this display.")
                if self._active():
                    raise CommandError("Calibration is already running.")
                previous_fit = self._remember_fit()
                check = command.get("check", False)
                if type(check) is not bool:
                    raise CommandError("Choose a saved fit check or a new fit.")
                world = (command.get("world", True) is not False and
                         getattr(runtime, "world_camera", None) is not None and
                         self.fiducials is not None)
                if world:
                    if "scope" in command or check:
                        raise CommandError("Screen choice requires an eyes-only fit.")
                    # Head-free path: four fiducials anchor the screen in the
                    # world image, so the map is valid while the head moves.
                    # No upfront quad wait: markers appear, calibration starts
                    # immediately, and the blink-verified quad locks
                    # asynchronously — usually during the countdown. A target
                    # whose world transform is missing skips samples instead of
                    # inventing points, and hold retries surface an honest
                    # "screen not locked" reason.
                    self.fiducials.show(display)
                    runtime.fiducials_active = True
                    detail = runtime.world_status.get("open_error") or runtime.world_status.get(
                        "detect_error")
                    if detail:
                        raise CommandError(f"The world camera could not be used: {detail}")
                    if not runtime.calibrate(
                            display.width, display.height, guided=self.pace == "auto",
                            mode="full", require_presentation=True, world=True,
                            targets=(TRAIN_TARGETS, VALIDATION_TARGETS)):
                        raise CommandError(runtime.session.message or
                                           "Both pupils need fresh tracking before calibration can start.")
                    # Targets live in this display's own normalized frame.
                    self.calibration_display = display
                    self.calibration_surface = display
                else:
                    scope = command.get("scope", self.fit_scope if check else "all")
                    self._start_screen_fit(scope, previous_fit, check)
                self.fit_failure = None
                if previous_fit is not None:
                    self._previous_fit = previous_fit
                self._last_dot = self._dot_sequence = self._offscreen_since = None
                self.dot_presenter.reset()
                self.output_enabled, self.output_mode = True, "gaze"
                self.reference.clear()
            elif action == "pause":
                runtime.pause_calibration()
            elif action == "resume":
                runtime.retry_target()
            elif action == "cancel":
                self._take_fit_warning()
                if self._active():
                    self.fit_failure = "Screen fit cancelled."
                    runtime.cancel_calibration()
                    self.output_enabled = self.fit_suspect
                    self._hide_markers()
                    self._restore_previous()
            elif action == "collect":
                if not runtime.collect():
                    raise CommandError("Wait for the marker to settle and both pupils to be tracked.")
            else:
                if self._active():
                    raise CommandError("Cancel calibration before correcting a pupil lock.")
                self.eye_views.select_pupil(
                    command.get("role"), sequence=command.get("sequence"),
                    generation=command.get("generation"), x=command.get("x"), y=command.get("y"))
                self._last_dot = None
                if not self.has_mapping:
                    self.calibration_display = self.calibration_surface = None
                    self._hide_markers()
        else:
            raise CommandError("Unknown control action")
        self._publish()
        return {"ok": True, "runtime_id": self.runtime_id,
                "rotate_token": action in ("start", "reconnect", "swap_eyes", "assign_cameras", "camera_mode")}

    def tick(self):
        self._check_owner()
        if self._pending_quarantine and time.monotonic() >= self._next_quarantine_retry:
            self._retry_quarantines()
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
        for _ in range(8):
            try:
                command, future = self._commands.get_nowait()
            except Empty:
                break
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(self._execute(command))
            except (CommandError, ValueError, RuntimeError, OSError) as error:
                future.set_exception(error)
        # Resolve queued Stop/Quit against the old session before an automatic
        # reconnect changes its identity or opens any replacement camera.
        if (self._restart and self.runtime is None and self._closing_worker is None and
            not self.wants_quit and self._commands.empty()):
            self._restart = False
            self.start()
        self._sync_saved_mapping()
        self._present()
        if time.monotonic() >= self._next_publish:
            self._publish()

    def fit_fingerprints(self, runtime):
        candidates = [self._fingerprint(runtime, False, None, scope="all")]
        if len(self.displays) == 1 or sum(d.primary for d in self.displays) == 1:
            candidates.append(self._fingerprint(runtime, False, None, scope="main"))
        return candidates

    def _recovery_fingerprints(self, runtime, scope):
        if len(self.displays) == 1:
            return self.fit_fingerprints(runtime)
        return [self._fingerprint(runtime, False, None, scope=scope)]

    def _fingerprint(self, runtime, world, display, *, scope="all"):
        """The geometry a mapping depends on: which camera is each eye, its
        mounting, the capture mode and the screen layout it covers."""
        roles = {"right_eye", "left_eye", "world"} if world else {"right_eye", "left_eye"}
        eyes = {config.role: [_device_key(config.device_instance_id, config.platform),
                              int(config.orientation)]
                for config in runtime.profile if config.role in roles}
        screen = ({"display": asdict(display)} if world else
                  {"displays": [asdict(item) for item in self.displays]})
        if not world and scope == "main":
            screen = {"scope": "main", "displays": [asdict(self._fit_surface(scope).displays[0])]}
        if getattr(runtime, "detector", "v9") != "v9":
            screen["detector"] = runtime.detector
        return {"eyes": eyes, "eye_mode": runtime.eye_mode, "world": world, **screen}

    def _remember_fit(self):
        runtime = self.runtime
        if self.calibration_display is None or not self.has_mapping:
            return None
        with runtime.lock:
            mapping = runtime.export_calibration()
            if mapping is None or not runtime.assignment_confirmed or runtime.session.mapping_suspect:
                return None
            fingerprint = self._fingerprint(runtime, mapping["world_mode"], self.calibration_display,
                                            scope=self._scope)
            return _PreviousFit(runtime.generation, self.calibration_store, fingerprint, mapping,
                                self.gaze_offset, self.output_enabled, self.output_mode)

    def _take_fit_warning(self):
        runtime = self.runtime
        if runtime is None:
            return
        with runtime.lock:
            session = runtime.session
            if not getattr(session, "fit_warning_pending", False):
                return
            session.fit_warning_pending = False
            eyes = self._fingerprint(runtime, False, None)["eyes"]
            if session.stage == "live":
                session.quarantined = True
                session.set_motion(None)
        self.fit_suspect = True
        self._previous_fit = None
        if self._last_dot:
            self._suspect_point = self._last_dot[1]
        self._last_dot = None
        self.notice = "The glasses may have moved. Settle them and check the screen fit."
        if self.calibration_store is not None:
            self._quarantine(self.calibration_store, eyes)
            self._check_recovery()

    def _check_recovery(self):
        self._short_check = False
        if not self.displays or (len(self.displays) > 1 and sum(d.primary for d in self.displays) != 1):
            return
        runtime = self.runtime
        saved = self.calibration_store.find(self._recovery_fingerprints(runtime, "main"))
        if saved:
            prior = CalibrationSession(runtime.session.api, source_kind=runtime.session.source_kind)
            screen = self._fit_surface("main")
            self._short_check = (prior.restore(saved[1]) and prior.can_recheck() and
                                 (prior.width, prior.height) == (screen.width, screen.height))

    def _retry_quarantines(self):
        self._next_quarantine_retry = time.monotonic() + 1
        for store, eyes in tuple(self._pending_quarantine.values()):
            self._quarantine(store, eyes)

    def _quarantine(self, store, eyes, *, retry=False):
        if not {"left_eye", "right_eye"} <= eyes.keys():
            return False
        key = (store.path, tuple(tuple(eyes[role]) for role in ("left_eye", "right_eye")))
        if retry and key not in self._pending_quarantine:
            return True
        try:
            store.quarantine(eyes)
        except OSError as error:
            if not self._pending_quarantine:
                self._next_quarantine_retry = time.monotonic() + 1
            self._pending_quarantine[key] = store, eyes
            if self.calibration_store is not None and self.calibration_store.path == store.path:
                self.notice = f"Could not save the fit warning. Check the screen fit before restarting: {error}"
            return False
        self._pending_quarantine.pop(key, None)
        return True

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
        display = self._matching_display(previous.fingerprint, previous.mapping)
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
        if previous.store is not None:
            previous.store.bind(previous.fingerprint, previous.mapping)
        self._install_mapping(previous.fingerprint, previous.mapping, display, previous.offset)
        self.output_enabled, self.output_mode = previous.output_enabled, previous.output_mode
        self.notice = "Restored the previous checked screen fit."

    def _matching_display(self, fingerprint, mapping):
        if not self.displays:
            return None
        if mapping.get("world_mode"):
            if self.fiducials is None:
                return None
            display = surface = next((d for d in self.displays
                                      if fingerprint == self._fingerprint(self.runtime, True, d)), None)
            if display is None:
                return None
        else:
            if not any(fit_geometry(fingerprint) == fit_geometry(f) for f in self.fit_fingerprints(self.runtime)):
                return None
            surface = self._fit_surface(fingerprint.get("scope", "all"))
            display = surface.displays[0]
        if self.runtime.session.source_kind == SourceKind.LIVE and (
                mapping.get("width"), mapping.get("height")) != (surface.width, surface.height):
            return None
        return display

    def _install_mapping(self, fingerprint, mapping, display, offset):
        self._scope = fingerprint.get("scope", "all")
        self.calibration_display = display
        self.calibration_surface = display if mapping["world_mode"] else self._fit_surface(self._scope)
        self._saved_calibration_id = mapping["calibration_id"]
        self._fit_frame = None
        self._layout_generation = self.runtime.generation
        self.fit_suspect = self._full_retry = False
        self._suspect_point = None
        self.gaze_offset = offset
        self._last_dot = self._dot_sequence = self._offscreen_since = None
        self.dot_presenter.reset()

    def _sync_saved_mapping(self):
        """Save a newly checked mapping; restore the saved one on a fresh session."""
        runtime = self.runtime
        self._take_fit_warning()
        if runtime is None or self.connection_state != "connected":
            return
        with runtime.lock:
            stage, calibration_id = runtime.session.stage, runtime.session.calibration_id
            if not getattr(runtime, "assignment_confirmed", True):
                self._previous_fit = None
                return
            if stage == "live" and runtime.session.mapping_suspect:
                return
            failed = stage == "failed" and self.fit_failure is None
            if failed:
                self.fit_failure = runtime.session.message
                if runtime.session.rechecking or runtime.session.check_only:
                    self._full_retry = True
                if runtime.session.mapping_suspect:
                    self._previous_fit = None
        if failed:
            self._restore_previous()
            self._publish()
            return
        if stage == "live":
            self._previous_fit = None
            if calibration_id == self._saved_calibration_id or self.calibration_display is None:
                return
            with runtime.lock:
                self._fit_frame = runtime.session.sequence
            self.gaze_offset = (0.0, 0.0)
            self.fit_suspect = self._full_retry = False
            self._suspect_point = None
            self._layout_generation = runtime.generation
            if self.calibration_store is None:
                self._saved_calibration_id = calibration_id
                return
            mapping = runtime.export_calibration()
            if mapping is None:
                return
            fingerprint = self._fingerprint(runtime, mapping["world_mode"], self.calibration_display,
                                            scope=self._scope)
            try:
                if not self._quarantine(self.calibration_store, fingerprint["eyes"], retry=True):
                    raise OSError("Could not mark the old screen fits for checking.")
                self.calibration_store.save(fingerprint, json_safe(mapping))
            except OSError as error:
                self.notice = f"The screen mapping works but could not be saved: {error}"
            self._saved_calibration_id = calibration_id
            return
        key = (self.runtime_id, self.displays)
        if (stage != "align" or key == self._restore_key or not self.displays or self.calibration_store is None or
                self._layout_generation not in (None, runtime.generation) or
                self._saved_calibration_id is not None):
            return
        self._restore_key = key
        candidates = self.fit_fingerprints(runtime)
        if self.fiducials is not None:
            candidates.extend(self._fingerprint(runtime, True, item) for item in self.displays)
        if not self._quarantine(self.calibration_store, candidates[0]["eyes"], retry=True):
            self.fit_suspect = self.output_enabled = True
            return
        saved = self.calibration_store.select(candidates)
        if saved is None:
            return
        fingerprint, mapping, offset, suspect = saved
        display = self._matching_display(fingerprint, mapping)
        if display is None or not self._connections_unchanged():
            return
        if suspect:
            self._scope = fingerprint.get("scope", "all")
            self._check_recovery()
            self.fit_suspect = self.output_enabled = True
            self.notice = "The glasses may have moved. Settle them and check the screen fit."
            self._publish()
            return
        if not runtime.restore_calibration(mapping):
            return
        self._install_mapping(fingerprint, mapping, display, offset)
        self.output_enabled, self.output_mode = True, "gaze"
        self.notice = "Restored your saved screen mapping. Set up screen gaze again only if the dot is off."
        self._publish()

    EDGE_INSET = 16
    # Off-screen look (GLAS-11): more than OFFSCREEN_DEG outside every display
    # for OFFSCREEN_NS parks the dot at the edge, faded, with a pointer.
    OFFSCREEN_DEG = 1.0
    OFFSCREEN_NS = 300_000_000
    OFFSCREEN_OPACITY = 0.55

    def _show_dot(self, view, now_ns=None, *, sample_ns=None, generation=None):
        """Place the dot for a presenter view. Off-screen and monitor-gap
        points clamp to the nearest display edge."""
        world_mode, simulated = self._dot_frame
        raw = (display_pixel(self.calibration_display, view.point) if world_mode else
               virtual_pixel(self.fit_displays, view.point))
        placed = clamp_to_displays(self.fit_displays, raw, inset=self.EDGE_INSET) if raw else None
        edge, opacity = None, view.opacity
        if placed is not None and now_ns is not None:
            if placed[2] > self.OFFSCREEN_DEG * self.dot_presenter.PIXELS_PER_DEGREE:
                self._offscreen_since = self._offscreen_since or now_ns
            else:
                self._offscreen_since = None
            if self._offscreen_since is not None and now_ns - self._offscreen_since >= self.OFFSCREEN_NS:
                edge, opacity = placed[1], opacity * self.OFFSCREEN_OPACITY
        self.dot_status = {"state": view.state, "message": view.message, "opacity": round(opacity, 2),
                           "halo_px": round(view.halo_px, 1), "edge": edge is not None}
        self._last_dot = (view, placed[0] if placed else None, sample_ns, generation)
        if placed is None:
            if self._retry_dot is not None:
                self._show_retry_dot()
                return
            self.dot_marker.hide()
            return
        self._retry_dot = None
        self.dot_marker.present(placed[0], state=view.state, halo_px=view.halo_px,
                                opacity=opacity, edge=edge, test=simulated)
        self._dot_visible = opacity > 0

    def _show_retry_dot(self):
        point, simulated = self._retry_dot
        self.dot_marker.present(point, state="error", halo_px=DotPresenter.MIN_HALO_PX,
                                opacity=1.0, edge=None, test=simulated)
        self._dot_visible = True
        self.dot_status = {"state": "error", "message": "Reconnecting the eye cameras.",
                           "opacity": 1.0, "halo_px": DotPresenter.MIN_HALO_PX, "edge": False}

    def _present_gaze(self, runtime, stage, world_mode, simulated):
        if stage == "live" and self.calibration_display is not None and self.displays:
            self.dot_presenter.surface_px = self.calibration_surface.width, self.calibration_surface.height
        with runtime.lock:
            now = runtime.capture_api.now()
            session = runtime.session
            motion = getattr(session, "motion", None)
            hold = motion and not motion.current(now)
            reason = (motion.error or motion.problem or "Waiting for synchronized gaze.") if hold else ""
            generation = runtime.generation
            if simulated:
                sample_ns = min((item[2] for item in session.eye_estimates.values()), default=None)
            else:
                sample = runtime.dot.last_valid_sample
                sample_ns = (sample.sample_time.value_ns if sample is not None and
                             sample.sequence == session.sequence else None)
            metrics = session.metrics if isinstance(session.metrics, dict) else {}
            rms = metrics.get("normalized_rms")
            self.dot_presenter.base_error_px = (
                rms * math.hypot(*self.dot_presenter.surface_px) / math.sqrt(2)
                if isinstance(rms, (int, float)) and math.isfinite(rms) and rms > 0 else
                self.dot_presenter.DEFAULT_ERROR_PX)
            if session.sequence == self._fit_frame:
                sample_ns = None
            elif self._fit_frame is not None and session.eye_estimates:
                self.dot_presenter.reset()
                self._fit_frame = None
            if session.sequence != self._dot_sequence:
                self._dot_sequence = session.sequence
                if session.eye_estimates and not hold and self._presented_motion is not motion:
                    self.dot_presenter.reset()
                    self._presented_motion = motion
                dx, dy = (0, 0) if motion else self.gaze_offset
                self.dot_presenter.update(session.eye_estimates_ns, {
                    eye: ((point[0] + dx, point[1] + dy), *rest)
                    for eye, (point, *rest) in session.eye_estimates.items() if not hold})
            glasses_off = runtime.glasses_off(now.value_ns)
            fault = runtime.stream_fault(now.value_ns)
        if stage != "live" or self.calibration_display is None or not self.displays:
            self.dot_presenter.reset()
            self.dot_marker.hide()
            return
        self._dot_frame = (world_mode, simulated)
        view = self.dot_presenter.render(now.value_ns, glasses_off=glasses_off,
                                         fault=fault.message if fault else None, hold=reason)
        self._show_dot(view, now.value_ns, sample_ns=sample_ns, generation=generation)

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
            self._clear_dot_state()
        self.display_fault = dot_fault or reference_fault

    def _draw(self, draw) -> Fault | None:
        try:
            draw()
        except Exception as error:
            if self.display_fault is None:
                logger.error("Could not draw on the desktop. Trying again on every frame.", exc_info=error)
            return Fault(FaultCode.DISPLAY_FAILED, str(error) or type(error).__name__)
        return None

    def _abandon_unseen_fit(self):
        """A fit whose dots cannot be seen would only record guesses."""
        message = "Desktop marker unavailable. Check the display and reconnect."
        self._take_fit_warning()
        self.runtime.cancel_calibration(message)
        self.fit_failure = message
        self.output_enabled = self.fit_suspect
        self._restore_previous()
        self._hide_markers()

    def _clear_dot_state(self):
        self._dot_visible = False
        self.dot_status = self._last_dot = None

    def _tracking(self):
        return (self.runtime is not None and self.connection_state == "connected" and
                getattr(self.runtime, "assignment_confirmed", True))

    def _present_reference(self):
        if not self._tracking():
            return
        runtime = self.runtime
        runtime.auto_resume_world_lock()
        stage, target, _, _, _, _, collection, _ = runtime.snapshot()
        with runtime.lock:
            world_mode = runtime.session.world_mode
            if runtime.session.source_kind != SourceKind.LIVE:
                collection = {**collection, "simulated": True}
        if self.fiducials is not None:
            # Only the head-free (world) path needs the corner anchors —
            # head-still calibration must not light them up or burn the
            # world worker's detection cycles.
            want_fiducials = (world_mode and self.calibration_display is not None and
                              (stage in ("calibrate", "validate") or
                               (stage == "live" and self.output_enabled)))
            if want_fiducials:
                if not self.fiducials.visible or self.fiducials.display != self.calibration_display:
                    self.fiducials.show(self.calibration_display)
                runtime.fiducials_active = True
            elif self.fiducials.visible:
                self.fiducials.hide()
                runtime.fiducials_active = False
        if self.reference is not None:
            self.reference.show(target, collection, self.calibration_surface, time.monotonic(),
                                runtime.present_target)

    def _present_dot(self):
        self._clear_dot_state()
        if self._retry_dot is not None:
            if not self._tracking():
                self._show_retry_dot()
                return
            if not self.has_mapping:
                self._retry_dot = None
        if self.connection_state != "connected" or self.runtime is None:
            self._present_disconnected()
            return
        runtime = self.runtime
        if not getattr(runtime, "assignment_confirmed", True):
            self._hide_markers()
            return
        if self.dot_marker is None:
            return
        with runtime.lock:
            stage, world_mode = runtime.session.stage, runtime.session.world_mode
            simulated = runtime.session.source_kind != SourceKind.LIVE
        if stage in ("calibrate", "validate") or not self.output_enabled or runtime.model_only:
            self.dot_presenter.reset()
            self.dot_marker.hide()
        elif self.fit_suspect and self.selected_display is not None:
            self._present_suspect(runtime, stage, world_mode, simulated)
        elif self.output_mode != "gaze":
            self._present_motion_preview(runtime)
        else:
            self._present_gaze(runtime, stage, world_mode, simulated)

    def _present_disconnected(self):
        """A failed camera keeps the dot where it was, in the error look."""
        keep = (self.connection_state == "error" and self.output_enabled and
                self.output_mode == "gaze" and self.dot_marker is not None and
                self.dot_presenter.has_point)
        self._hide_markers(dot=not keep)
        if keep:
            self._show_dot(self.dot_presenter.render(None, fault=self.fault.message))
        else:
            self.dot_presenter.reset()

    def _present_suspect(self, runtime, stage, world_mode, simulated):
        """Hold a visibly uncertain dot until the wearer checks the fit."""
        with runtime.lock:
            disagreeing = runtime.session.quarantined and len(runtime.session.eye_estimates) == 2
        if disagreeing:
            self._present_gaze(runtime, stage, world_mode, simulated)
            return
        if runtime.glasses_off(runtime.capture_api.now().value_ns):
            self.dot_marker.hide()
            return
        point = self._suspect_point or next(
            (d for d in self.displays if d.primary), self.selected_display).point((0.5, 0.95))
        self.dot_marker.present(point, state="lost", halo_px=DotPresenter.MAX_HALO_PX,
                                opacity=1.0, edge=None, test=simulated)
        self._dot_visible = True
        self.dot_status = {"state": "lost", "message": "Check the screen fit. Pointer actions are off.",
                           "opacity": 1.0, "halo_px": DotPresenter.MAX_HALO_PX, "edge": False}

    def _present_motion_preview(self, runtime):
        state = runtime.motion_preview("right_eye" if self.output_mode == "right_motion" else "left_eye")
        point = None
        if state.point is not None and self.selected_display is not None:
            point = (desktop_point(self.displays, state.point) if self.all_screens else
                     self.selected_display.point(state.point))
        if point is None:
            self.dot_marker.hide()
            return
        self.dot_marker.show(point, kind="motion", radius=11, label="motion")
        self._dot_visible = True

    def _publish(self):
        performance, camera_status, metrics = {}, {}, None
        stage, message, collection, can_calibrate, ready_reason = (
            "align", "Start your eye cameras when ready.", {"phase": "inactive"}, False,
            "Start the eye cameras to continue.")
        model_only, simulated, world_mode = False, False, False
        assignment_confirmed = self.camera_settings is None
        can_confirm = False
        if self.runtime is not None:
            runtime = self.runtime
            with runtime.lock:
                stage, _, message, metrics, _, _, collection, _ = runtime.snapshot()
                collection = {key: value for key, value in collection.items() if key != "token"}
                pair = tuple(runtime.observations[role] for role in ("right_eye", "left_eye")
                             if role in runtime.observations)
                now = runtime.capture_api.now()
                usable = self._steady.setdefault("pupils", Steady()).update(
                    runtime.selected_regions == {"right_eye", "left_eye"} and
                    runtime.session.usable(pair, now), now.value_ns)
                model_only = runtime.model_only
                simulated = runtime.session.source_kind != SourceKind.LIVE
                world_mode = runtime.session.world_mode
                assignment_confirmed = getattr(runtime, "assignment_confirmed", True)
                can_confirm = (self.camera_settings is not None and self.connection_state == "connected" and
                               runtime.camera_views_ready())
                can_calibrate = (self.connection_state == "connected" and runtime.ready and usable and
                                 assignment_confirmed and
                                 not model_only and self.reference is not None and
                                 self.selected_display is not None and stage not in ("calibrate", "validate"))
                ready_reason = (
                    "Check and confirm the eye sides in Your eye cameras."
                    if not assignment_confirmed else
                    "Ready. Blinking markers appear on the screen — keep them in the "
                    "world camera's view and you can move freely."
                    if can_calibrate and getattr(runtime, "world_camera", None) is not None
                    and self.fiducials is not None else
                    "Ready to set up screen gaze." if can_calibrate else
                    "Calibration is in progress." if stage in ("calibrate", "validate") else
                                "Screen gaze is unavailable in model-only mode." if model_only else
                                "Desktop calibration is unavailable on this platform." if self.reference is None else
                                "Both pupils need fresh tracking before you can continue.")
            performance = runtime.performance_snapshot()
            for role, row in performance.items():
                # The badge follows a steadied state; tracking_state stays raw
                # for diagnostics.
                raw = row.get("tracking_state")
                steady = self._steady.setdefault(role, Steady()).update(raw == "tracking", now.value_ns)
                row["status_state"] = ("stale" if raw == "stale" else "tracking" if steady else
                                       "acquiring" if raw == "tracking" else raw)
            camera_status = runtime.camera_status_snapshot()
        fault = self.fault
        state = {
            "version": 1, "runtime_id": self.runtime_id, "test_mode": simulated,
            "connection": {"state": self.connection_state,
                           "error": fault.message if fault and self.connection_state == "error" else None},
            "fault": {"code": fault.code, "message": fault.message} if fault else None,
            "notice": self.notice,
            "overlay_error": self.display_fault.message if self.display_fault else None,
            "cameras": performance,
            "camera_setup": {
                "available": self.camera_settings is not None,
                "confirmed": assignment_confirmed, "can_confirm": can_confirm,
                "eye_mode": (self.camera_settings.eye_mode if self.camera_settings else
                             getattr(self.runtime, "eye_mode", "detail")),
                "bindings": self.camera_settings.choices() if self.camera_settings else {},
            },
            "readiness": {"can_calibrate": can_calibrate, "reason": ready_reason},
            "calibration": {"stage": stage, "message": message, "collection": collection,
                            "metrics": metrics, "pace": self.pace, "mode": self.mode,
                            "world_mode": world_mode, "fit_suspect": self.fit_suspect},
            "output": {"enabled": self.output_enabled, "mode": self.output_mode,
                       "visible": self._dot_visible, "all_screens": self.all_screens,
                       "dot": self.dot_status,
                       "head_free": world_mode},
            "displays": [asdict(item) for item in self.displays],
            "selected_display": self.selected_display.identity if self.selected_display else None,
            "capabilities": {"overlay": self.reference is not None, "model_only": model_only},
            "diagnostics": {"cameras": camera_status, "research_validation": False, "footage_saved": False},
        }
        state["offset"] = list(self.gaze_offset)
        self.state = json_safe(state)
        encoded = json.dumps(self.state, allow_nan=False, separators=(",", ":")).encode("utf-8")
        with self._published_lock:
            self._state_json = encoded
        self._next_publish = time.monotonic() + 0.15

    def run(self, action, **options):
        """Run one command now, on the UI thread, against the current session."""
        return self._execute({"action": action, "runtime_id": self.runtime_id, **options})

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
        self._retry_dot = self._dot_sequence = self._offscreen_since = None
        self._hide_markers()
        self.output_enabled = False
        self.calibration_display = self.calibration_surface = None
        self.dot_presenter.reset()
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
            raise CommandError("Scene camera is closing. Try again in a moment.")
        with runtime.lock:
            key = {"fit": runtime.session.calibration_id, "offset": list(self.gaze_offset),
                   "camera": _device_key(config.device_instance_id, config.platform),
                   "orientation": int(config.orientation)}
        motion = HeadMotion(self.fit_displays, self.gaze_offset, self.calibration_store.scene_reference(key))
        with runtime.lock:
            if (not runtime.ready or runtime.stop_event.is_set() or not runtime.assignment_confirmed or
                    runtime.session.stage != "live" or runtime.session.world_mode or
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
                    raise CommandError("Scene camera is closing. Try again in a moment.")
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
                    self._last_dot = None

    def gaze_pixel(self):
        """Unclamped gaze pixel, only while both the estimate and dot are on the same screen."""
        runtime = self.runtime
        if (self.fit_suspect or self._last_dot is None or runtime is None or self.connection_state != "connected" or
                not self.output_enabled or self.output_mode != "gaze" or self.calibration_display is None):
            return None
        view, pixel, stamp, generation = self._last_dot
        if pixel is None or stamp is None or view.state not in self.TRACKED_LOOKS or self.dot_presenter.confirming_move:
            return None
        with runtime.lock:
            if (not runtime.ready or runtime.fault or runtime.stop_event.is_set() or
                    getattr(runtime.session, "motion", None) is not None or
                    not getattr(runtime, "assignment_confirmed", True) or generation != runtime.generation or
                    runtime.session.stage != "live" or runtime.session.mapping_suspect or
                    not runtime.session.eye_estimates):
                return None
            now = runtime.capture_api.now()
            if not now.valid or not 0 <= now.value_ns - stamp <= self.GAZE_POINT_MAX_AGE_NS:
                return None
            surface = self.calibration_surface
            shown = surface.point(view.point) if surface else None
            if shown is None or runtime.session.unfiltered_point is None:
                return None
            estimates = [runtime.session.unfiltered_point]
            if runtime.session.source_kind == SourceKind.LIVE:
                sample = runtime.dot.last_valid_sample
                point = runtime.dot.render(now).point
                if (point is None or sample is None or sample.sequence != runtime.session.sequence or
                        sample.calibration_id != runtime.session.calibration_id or
                        now.value_ns - sample.sample_time.value_ns > self.GAZE_POINT_MAX_AGE_NS):
                    return None
                estimates.append(point)
            elif runtime.session.source_kind != SourceKind.SIMULATED:
                return None
            for estimate in estimates:
                if len(self.fit_displays) < len(self.displays) and surface.point(estimate) is None:
                    return None
                corrected = tuple(value + delta for value, delta in zip(estimate, self.gaze_offset))
                current = surface.point(corrected)
                if current is None or not any(d.contains(current) and d.contains(shown) for d in self.fit_displays):
                    return None
                if (runtime.session.sequence != self._dot_sequence and
                        math.dist(current, shown) > DotPresenter.SACCADE_CONFIRM_DEG * DotPresenter.PIXELS_PER_DEGREE):
                    return None
            return shown

    MAX_OFFSET = 0.35

    def fix_offset(self, pointer):
        """The wearer looks at the mouse pointer and presses: shift the dot so
        the current gaze lands on the pointer. Returns the new offset."""
        self._check_owner()
        if self.gaze_pixel() is None:
            raise CommandError("EyeTrack can't see your eyes right now. Look at the pointer and try again.")
        view = self._last_dot[0]
        world_mode = self._dot_frame[0]
        target = (display_normalized(self.calibration_display, pointer) if world_mode else
                  virtual_normalized(self.fit_displays, pointer))
        screens = (self.calibration_display,) if world_mode else self.fit_displays
        if target is None or view.point is None or not any(d.contains(pointer) for d in screens):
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
        self._last_dot = self._dot_sequence = None
        self.dot_presenter.reset()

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
        while not self._commands.empty():
            _, future = self._commands.get_nowait()
            if not future.done():
                future.set_exception(CommandError("EyeTrack has closed."))
