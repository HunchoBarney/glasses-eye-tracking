"""What the app draws on the desktop: the dots of a screen fit, and the gaze dot. Also where the pointer may go."""
from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from .desktop_dot import DesktopDot, DotMarker
from .dot_presenter import DotPresenter, DotView
from .errors import Fault, FaultCode
from .samples import SourceKind, Timestamp

if TYPE_CHECKING:
    from .camera_session import CameraSession
    from .fit_screens import FitSurface
    from .head_motion import HeadMotion
    from .presentation import ReferencePresenter
    from .screen_fit import ScreenFit
    from .shared_tracking import SharedTracking
    from .tracking import CalibrationSession

logger = logging.getLogger(__name__)

Point = tuple[float, float]
Pixel = tuple[int, int]


class DesktopOutput:
    """Runs on the app's own thread. The fit says which screens gaze is on and how far to shift it."""
    POINTER_LOOKS = ("tracking", "one_eye")
    POINTER_MAX_AGE_NS = DotPresenter.HOLD_NS

    def __init__(self, reference: ReferencePresenter | None, marker: DotMarker | None):
        self.reference, self.dot = reference, DesktopDot(marker)
        self.presenter = DotPresenter()
        self.enabled = False
        self.fault: Fault | None = None
        self.retry_point: Pixel | None = None  # Where the dot waits, greyed, while the cameras reconnect.
        self._undrawn_since: float | None = None
        self._sequence: int | None = None  # The last gaze given to the presenter.
        self._fit_frame: int | None = None  # The gaze that ended a fit, when the wearer still looked at its last dot.
        self._motion: HeadMotion | None = None

    # Starting over.

    def restart(self) -> None:
        """Gaze from before a new fit, offset or session must not steer the dot."""
        self.dot.restart()
        self._sequence = None
        self.presenter.reset()

    def start_session(self) -> None:
        self.restart()
        self._fit_frame = None

    def start_fit(self, last_frame: int | None = None) -> None:
        """Another fit is in use. last_frame: the gaze it was finished with, which is not yet a free look."""
        self._fit_frame = last_frame

    def forget_gaze(self) -> None:
        """Nothing drawn so far may steer the pointer any more."""
        self.dot.shown = None

    def hide(self, *, dot: bool = True) -> None:
        self.dot.forget()
        if self.reference is not None:
            self.reference.clear()
        if dot:
            self.dot.hide()

    def stop(self, *, restart: bool, failed: bool) -> None:
        """The cameras close. While failed cameras restart, the dot stays where it is."""
        if not restart:
            self.retry_point = None
        elif failed and self.dot.visible and self.dot.shown and self.dot.shown.pixel is not None:
            self.retry_point = self.dot.shown.pixel
        self.enabled = False
        self.hide(dot=self.retry_point is None)
        self.presenter.reset()

    # Drawing.

    def present(self, cameras: CameraSession, fit: ScreenFit) -> None:
        """Draw the fit marker and the dot for this frame.

        A drawing can fail for a moment, for example while Windows changes the displays. That is
        reported and tried again on the next frame. It never touches the wearer's fit, so the dot
        returns with the first good frame. Only a fit whose dots cannot be seen is given up, because
        it would record guesses."""
        reference_fault = self._draw(lambda: self._present_reference(cameras, fit))
        if reference_fault and fit.running:
            self._draw(lambda: fit.abandon("Desktop marker unavailable. Check the display and reconnect."))
        dot_fault = self._draw(lambda: self._present_dot(cameras, fit))
        if dot_fault:
            self.dot.forget()
            self._retire_stuck_dot(dot_fault)
        else:
            self._undrawn_since = None
        self.fault = dot_fault or reference_fault

    def _draw(self, draw: Callable[[], None]) -> Fault | None:
        try:
            draw()
        except Exception as error:
            if self.fault is None:
                logger.error("Could not draw on the desktop. Trying again on every frame.", exc_info=error)
            return Fault(FaultCode.DISPLAY_FAILED, str(error) or type(error).__name__)
        return None

    def _retire_stuck_dot(self, fault: Fault) -> None:
        """A dot that is no longer redrawn still looks live. After as long as a
        blink may last, grey it where it is, or hide it if that fails too."""
        now = time.monotonic()
        if self._undrawn_since is None:
            self._undrawn_since = now
        dot = self.dot
        drawn_at = dot.drawn_at
        if drawn_at is None or now - self._undrawn_since < DotPresenter.BLINK_NS / 1e9:
            return
        if self._draw(lambda: dot.show_error(drawn_at, fault.message)):
            dot.forget()
            self._draw(dot.hide)

    def _present_reference(self, cameras: CameraSession, fit: ScreenFit) -> None:
        if self.reference is None or not cameras.tracking:
            return
        runtime = cameras.open_runtime
        progress = runtime.fit_progress(runtime.capture_api.now())
        collection = {**progress.collection, "simulated": True} if runtime.simulated else progress.collection
        self.reference.show(progress.target, collection, fit.surface, time.monotonic(), runtime.present_target)

    def _present_dot(self, cameras: CameraSession, fit: ScreenFit) -> None:
        self.dot.forget()
        if self.retry_point is not None:
            if not cameras.tracking:
                self._show_retry_dot()
                return
            if not fit.usable:
                self.retry_point = None
        if not cameras.connected:
            self._present_disconnected(cameras, fit)
        elif not cameras.tracking:
            self.hide()
        elif self.dot.marker is None:
            return
        elif fit.running or not self.enabled:
            self._hide_gaze()
        elif fit.suspect and fit.screens.displays:
            self._present_suspect(cameras.open_runtime, fit)
        else:
            self._present_gaze(cameras.open_runtime, fit)

    def _hide_gaze(self) -> None:
        self.presenter.reset()
        self.dot.hide()

    def _present_disconnected(self, cameras: CameraSession, fit: ScreenFit) -> None:
        """A failed camera keeps the dot where it was, in the error look."""
        fault = cameras.fault if cameras.state == "error" else None
        if fault is not None and self.enabled and self.dot.marker is not None and self.presenter.has_point:
            self.hide(dot=False)
            self._show_dot(self.presenter.render(None, fault=fault.message), fit)
        else:
            self.hide()
            self.presenter.reset()

    def _present_suspect(self, runtime: SharedTracking, fit: ScreenFit) -> None:
        """Hold a visibly uncertain dot until the wearer checks the fit."""
        with runtime.lock:
            disagreeing = runtime.session.quarantined and len(runtime.session.gaze.eyes) == 2
        if disagreeing:
            self._present_gaze(runtime, fit)
            return
        if runtime.glasses_off(runtime.capture_api.now().value_ns):
            self.dot.hide()
            return
        self.dot.simulated = runtime.simulated
        self.dot.show_notice(fit.waiting_point(), "lost", "Check the screen fit. Pointer actions are off.",
                             DotPresenter.MAX_HALO_PX)

    def _present_gaze(self, runtime: SharedTracking, fit: ScreenFit) -> None:
        with runtime.lock:
            session = runtime.session
            surface = fit.surface if session.stage == "live" and fit.screens.displays else None
            if surface is not None:
                self.presenter.surface_px = surface.size
            now = runtime.capture_api.now()
            hold = ""
            if session.motion and not session.motion.current(now):
                hold = session.motion.error or session.motion.problem or "Hold still while the cameras catch up."
            self._feed_presenter(session, fit.offset, hold)
            sample_ns = self._shown_sample_ns(runtime)
            generation = runtime.generation
            glasses_off = runtime.glasses_off(now.value_ns)
            fault = runtime.stream_fault(now.value_ns)
        if surface is None:
            self._hide_gaze()
            return
        self.dot.simulated = runtime.simulated
        view = self.presenter.render(now.value_ns, glasses_off=glasses_off, fault=fault.message if fault else None,
                                     hold=hold)
        self._show_dot(view, fit, now_ns=now.value_ns, sample_ns=sample_ns, generation=generation)

    def _feed_presenter(self, session: CalibrationSession, offset: Point, hold: str) -> None:
        """Give the presenter each new pair of eye estimates once. Call with the runtime lock held."""
        presenter = self.presenter
        rms = session.metrics.get("normalized_rms") if isinstance(session.metrics, dict) else None
        presenter.base_error_px = (rms * math.hypot(*presenter.surface_px) / math.sqrt(2)
                                   if isinstance(rms, (int, float)) and math.isfinite(rms) and rms > 0
                                   else presenter.DEFAULT_ERROR_PX)
        if self._fit_frame is not None and session.gaze.sequence != self._fit_frame and session.gaze.eyes:
            presenter.reset()
            self._fit_frame = None
        if session.gaze.sequence == self._sequence:
            return
        self._sequence = session.gaze.sequence
        if session.gaze.eyes and not hold and self._motion is not session.motion:
            presenter.reset()
            self._motion = session.motion
        dx, dy = (0, 0) if session.motion else offset  # The preview has already moved the gaze.
        if session.gaze.eyes_ns is not None:
            presenter.update(session.gaze.eyes_ns, {
                eye: ((x + dx, y + dy), quality, seen_ns)
                for eye, ((x, y), quality, seen_ns) in session.gaze.eyes.items() if not hold})

    def _shown_sample_ns(self, runtime: SharedTracking) -> int | None:
        """When the gaze being drawn was seen. None for the frame that ended the
        fit, which still shows the wearer looking at the last fit dot."""
        session = runtime.session
        if session.gaze.sequence == self._fit_frame:
            return None
        if runtime.simulated:
            return min((seen_ns for _, _, seen_ns in session.gaze.eyes.values()), default=None)
        sample = runtime.dot.last_valid_sample
        return sample.sample_time.value_ns if sample is not None and sample.sequence == session.gaze.sequence else None

    def _show_dot(self, view: DotView, fit: ScreenFit, **frame: int | None) -> None:
        if self.dot.show_gaze(view, fit.displays, **frame):
            self.retry_point = None
        elif self.retry_point is not None:
            self._show_retry_dot()
        else:
            self.dot.hide()

    def _show_retry_dot(self) -> None:
        if self.retry_point is not None:
            self.dot.show_error(self.retry_point, "Reconnecting the eye cameras.")

    # Pointer actions.

    def gaze_pixel(self, cameras: CameraSession, fit: ScreenFit) -> Pixel | None:
        """Where the wearer looks, for pointer actions. None unless the dot on
        the desktop shows a current gaze on the same screen as the estimate."""
        shown = self.dot.shown
        if (shown is None or shown.pixel is None or shown.sample_ns is None or
                shown.view.state not in self.POINTER_LOOKS or self.presenter.confirming_move or
                not self.enabled or not cameras.tracking):
            return None
        runtime, surface, point = cameras.open_runtime, fit.surface, shown.view.point
        with runtime.lock:
            now = runtime.capture_api.now()
            if (surface is None or point is None or not fit.usable or not runtime.trusted or
                    runtime.motion is not None or shown.generation != runtime.generation or not now.valid or
                    not 0 <= now.value_ns - shown.sample_ns <= self.POINTER_MAX_AGE_NS):
                return None
            pixel = surface.point(point)
            estimates = self._estimates_now(runtime, now)
            drawn_now = runtime.session.gaze.sequence == self._sequence
            if pixel is None or not estimates or not all(
                    self._agrees(fit, surface, estimate, pixel, drawn_now) for estimate in estimates):
                return None
            return pixel

    def _estimates_now(self, runtime: SharedTracking, now: Timestamp) -> list[Point]:
        """The newest gaze, unsmoothed and as exported. Empty when either is missing or old."""
        session = runtime.session
        if not session.gaze.eyes or session.gaze.unfiltered_point is None:
            return []
        if session.source_kind == SourceKind.SIMULATED:
            return [session.gaze.unfiltered_point]
        if session.source_kind != SourceKind.LIVE:
            return []  # A replay never steers the pointer.
        sample, point = runtime.dot.last_valid_sample, runtime.dot.render(now).point
        if (point is None or sample is None or sample.sequence != session.gaze.sequence or
                sample.calibration_id != session.calibration_id or
                now.value_ns - sample.sample_time.value_ns > self.POINTER_MAX_AGE_NS):
            return []
        return [session.gaze.unfiltered_point, point]

    @staticmethod
    def _agrees(fit: ScreenFit, surface: FitSurface, estimate: Point, shown_pixel: Pixel, drawn_now: bool) -> bool:
        """The estimate lands on the screen the dot is on, and has not jumped since it was drawn."""
        if len(fit.displays) < len(fit.screens.displays) and surface.point(estimate) is None:
            return False
        current = surface.point((estimate[0] + fit.offset[0], estimate[1] + fit.offset[1]))
        if current is None or not any(d.contains(current) and d.contains(shown_pixel) for d in fit.displays):
            return False
        jump = DotPresenter.SACCADE_CONFIRM_DEG * DotPresenter.PIXELS_PER_DEGREE
        return drawn_now or math.dist(current, shown_pixel) <= jump
