"""One accuracy run: opens the glasses with the saved screen fit, shows the dots and notes where the gaze was.

It uses the app's own parts, so what is measured is what the app exports and draws. Nothing here can change the
fit, and the gaze dot is worked out but not shown, because a dot on the screen would pull the eyes."""
from __future__ import annotations

import math
import time
from bisect import bisect_right
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from eyetrack_sdk.calibration_store import CalibrationStore, app_data_dir
from eyetrack_sdk.camera_session import CameraSession
from eyetrack_sdk.desktop import Display, desktop_frame, virtual_normalized, virtual_pixel
from eyetrack_sdk.desktop_output import DesktopOutput
from eyetrack_sdk.eye_stream import is_fresh
from eyetrack_sdk.fit_checks import MIN_SAMPLES
from eyetrack_sdk.fit_dots import FitDots
from eyetrack_sdk.fit_screens import FitSurface
from eyetrack_sdk.hold import Hold
from eyetrack_sdk.live_gaze import Gaze, LiveGaze
from eyetrack_sdk.pupil_detector import DEFAULT_DETECTOR
from eyetrack_sdk.screen_fit import ScreenFit
from eyetrack_sdk.shell.cameras import Cameras
from eyetrack_sdk.shell.preferences import set_motion
from eyetrack_sdk.tracking import Live
from eyetrack_sdk.wearers import AppSettings, WearerStore

from .results import DotLooks, Look, Place, Replay, Times

if TYPE_CHECKING:
    from eyetrack_sdk import Orientation
    from eyetrack_sdk.calibration_store import FitMapping
    from eyetrack_sdk.experimental import EyeFeature
    from eyetrack_sdk.fit_dots import TargetToken
    from eyetrack_sdk.live_gaze import Point
    from eyetrack_sdk.presentation import ReferencePresenter
    from eyetrack_sdk.samples import SourceKind, Timestamp
    from eyetrack_sdk.shared_tracking import SharedTracking
    from eyetrack_sdk.sim import SimWorld

# Fractions of the main screen, in the order they are shown. None is a dot that makes, checks or rechecks a fit.
PLACES: tuple[Point, ...] = (
    (0.36, 0.37), (0.95, 0.37), (0.64, 0.07), (0.05, 0.63), (0.64, 0.63), (0.36, 0.93), (0.05, 0.07), (0.95, 0.63),
    (0.36, 0.63), (0.64, 0.93), (0.05, 0.37), (0.36, 0.07), (0.95, 0.93), (0.64, 0.37), (0.05, 0.93), (0.95, 0.07),
)

SETUP_FIRST = "There is no saved screen fit yet. Open EyeTrack, follow its setup, quit it from the tray and come back."
OTHER_SETUP = ("No saved screen fit belongs to the cameras and screens connected now. Open EyeTrack, let it fit the "
               "screen, quit it from the tray and come back.")
CHECK_FIRST = ("EyeTrack thinks the glasses have moved since setup. Open it, do the short check, quit it from the tray "
               "and come back.")
CONFIRM_FIRST = ("The glasses were plugged in again. Open EyeTrack, pick the picture of your closed eye, quit it from "
                 "the tray and come back.")
NO_EYES = "EyeTrack cannot see your eyes. Put the glasses on, check the camera arms and start again."
FIT_LOST = "The cameras changed during the test. Nothing was saved. Start again."
BUSY = "EyeTrack’s settings cannot be opened now. Another app may be using them. Try again in a moment."


class NotReady(Exception):
    """Why no run can start. The text tells the wearer what to do."""


class ReadOnlyFits(CalibrationStore):
    """The wearer's saved fits, only to be read. Every change to the file goes through _commit."""

    def _commit(self, document: dict[str, Any]) -> None:
        pass

    @property
    def empty(self) -> bool:
        return not any(self._fits(self._document(required=True)))


class SavedSetup(NamedTuple):
    """What EyeTrack's setup has left on this PC."""
    open_runtime: Callable[[], SharedTracking]
    fits: CalibrationStore
    camera_mode: str
    motion: str
    """How calm the wearer has set the dot."""


def read_setup(data: Path | None, world: SimWorld | None) -> SavedSetup:
    """Raises NotReady when the wearer has to do something in EyeTrack first. Opens no camera.
    data: a folder in place of the wearer's own one. world: a simulated wearer."""
    folder = data or app_data_dir()
    try:
        settings, wearers = AppSettings(folder / "settings.json"), WearerStore(folder / "wearers")
        wearer = wearers.chosen(settings["wearer"])
        if wearer is None:
            raise NotReady(SETUP_FIRST)
        fits = ReadOnlyFits(wearers.root, wearer=wearer.id)
        if fits.empty:
            raise NotReady(SETUP_FIRST)
        rig = Cameras(folder / "cameras.json", profile=None, isolated=data is not None, library=None, simulate=world,
                      detector=DEFAULT_DETECTOR, record_features=None)
        cameras = rig.load()
    except (FileNotFoundError, ValueError) as error:
        raise NotReady(SETUP_FIRST) from error
    except OSError as error:
        raise NotReady(BUSY) from error
    return SavedSetup(lambda: rig.open_session(cameras), fits, cameras.eye_mode, settings["motion"])


class Pictures:
    """Keeps what was found in every eye picture, as numbers and never the picture. A runtime's PupilLog."""
    # x and y are pixels of the whole upright picture, and the radii half axes, the longer one first. The angle is
    # the longer axis's, from right to down. Where no pupil was found, valid is False and its numbers are None.
    COLUMNS = ("eye", "number", "arrived_ns", "dot", "measured", "valid", "x", "y", "radius_x", "radius_y",
               "angle_radians", "quality", "edge_support", "fit_residual_pixels", "state")
    FEATURE = COLUMNS[6:-1]

    def __init__(self) -> None:
        self.sizes: dict[str, tuple[int, int]] = {}
        self.detector, self.detector_version = "", 0
        self._rows: list[tuple[int, str, int, EyeFeature, str]] = []

    def set_stream(self, role: str, *, width: int, height: int, orientation: Orientation,
                   camera_role: str | None = None) -> None:
        self.sizes[role.removesuffix("_eye")] = width, height

    def record(self, role: str, *, sequence: int, timestamp: Timestamp, source_kind: SourceKind, detector: str,
               feature: EyeFeature, confidence: float, state: str, reason: str | None = None) -> bool:
        self.detector, self.detector_version = detector, feature.algorithm_version
        self._rows.append((timestamp.value_ns, role.removesuffix("_eye"), sequence, feature, state))
        return True

    def close(self) -> None:
        pass

    def rows(self, times: Sequence[Times]) -> list[list[str | float | None]]:
        """Those that arrived from the first dot to the end of the last, the oldest first. The time in which the
        eyes settle is there too, but not measured."""
        rows, painted = [], [dot.painted_ns for dot in times]
        for arrived_ns, eye, number, feature, state in sorted(self._rows, key=lambda row: row[:3]):
            dot = bisect_right(painted, arrived_ns) - 1
            if dot >= 0 and arrived_ns <= times[-1].to_ns:
                values = (getattr(feature, name) if feature.valid else math.nan for name in self.FEATURE)
                rows.append([eye, number, arrived_ns, dot, times[dot].from_ns <= arrived_ns <= times[dot].to_ns,
                             feature.valid, *(round(value, 4) if math.isfinite(value) else None for value in values),
                             state])
        return rows


class Dots:
    """Shows each dot once, in the rhythm of setup. A dot on which the eyes were lost is not shown again:
    leaving out what went badly would make the result look better than it is."""

    def __init__(self, count: int) -> None:
        self.count = count
        self.index = 0
        self.captured = False
        self.times: list[Times] = []  # Of the dots that were measured to the end.
        self._moments = 0  # Measured on this dot.
        self._painted_ns: int | None = None  # No time runs before the dot is really on the screen.

    @property
    def done(self) -> bool:
        return self.index == self.count

    @property
    def token(self) -> TargetToken:
        return self.index, int(self.captured)

    def painted(self, token: TargetToken, now_ns: int) -> None:
        if token == self.token and self._painted_ns is None:
            self._painted_ns = now_ns

    def follow(self, now_ns: int) -> bool:
        """Move on. True while the eyes are measured."""
        if self.done or self._painted_ns is None:
            return False
        if self.captured:
            if now_ns - self._painted_ns >= FitDots.FEEDBACK_NS:
                self.index, self.captured, self._painted_ns = self.index + 1, False, None
            return False
        measured_ns = self._measured_ns(now_ns)
        # A PC that is too busy to look makes the dot stay longer. That is no missing gaze.
        if measured_ns >= Hold.DURATION_NS and self._moments >= MIN_SAMPLES:
            self.times.append(Times(self._painted_ns, now_ns - measured_ns, now_ns))
            self.captured, self._painted_ns, self._moments = True, None, 0
            return False
        self._moments += measured_ns >= 0
        return measured_ns >= 0

    def _measured_ns(self, now_ns: int) -> int:
        """Since the eyes had their time to settle. Negative before that."""
        assert self._painted_ns is not None
        return now_ns - self._painted_ns - FitDots.SETTLE_NS - (0 if self.index else FitDots.START_NS)

    def collection(self, now_ns: int) -> dict[str, Any]:
        """What to paint, in the words ReferencePresenter knows."""
        shown = {"token": self.token, "settle_ms": FitDots.SETTLE_NS / 1e6}
        if self.captured:
            return {**shown, "phase": "captured", "progress": 1.0}
        if self._painted_ns is None:
            return {**shown, "phase": "presenting"}
        measured_ns = self._measured_ns(now_ns)
        if measured_ns >= 0:
            return {**shown, "phase": "capture", "progress": min(1.0, measured_ns / Hold.DURATION_NS)}
        if measured_ns >= -FitDots.SETTLE_NS:
            return {**shown, "phase": "settle", "remaining_ms": -measured_ns / 1e6}
        return {**shown, "phase": "countdown"}


class _Unseen:
    """Takes the place of the window that paints the gaze dot."""

    def present(self, point: tuple[int, int], **look: object) -> None:
        pass

    def hide(self) -> None:
        pass


class AccuracyRun:
    """Call tick on every frame, and close at the end. Runs on the desktop UI thread."""
    FIT_WAIT_S = 2  # For the saved fit once the cameras run. It is there at the first look unless its file is busy.
    BOTH_EYES_WAIT_S = 10  # After this, one eye is enough.
    EYES_WAIT_S = 30

    def __init__(self, setup: SavedSetup, displays: tuple[Display, ...], presenter: ReferencePresenter) -> None:
        self.main = next((display for display in displays if display.primary), displays[0])
        self.state: Literal["opening", "dots", "done", "failed"] = "opening"
        self.problem = ""
        self.dots = Dots(len(PLACES))
        self.simulated = self.would_doubt = False
        self.fit_id = 0
        self._surface = FitSurface([self.main])
        self._pixels = [self._surface.point(place) for place in PLACES]
        self._looks: list[list[Look]] = [[] for _ in PLACES]
        self._presenter = presenter
        self._pictures = Pictures()
        self._saved_fit: FitMapping | None = None

        def open_runtime() -> SharedTracking:
            runtime = setup.open_runtime()
            runtime.feature_log = self._pictures
            return runtime

        self._cameras = CameraSession(open_runtime)
        self._output = DesktopOutput(None, _Unseen())
        set_motion(self._output.presenter, setup.motion)
        self._fit = ScreenFit(self._cameras, self._output, setup.fits, lambda _: None)
        self._fit.change_layout(displays)
        self._each_eye: list[LiveGaze] = []
        self._waiting_since = time.monotonic()
        self._cameras.start()

    @property
    def looks(self) -> list[DotLooks]:
        return [(self._on_main(pixel), looks) for pixel, looks in zip(self._pixels, self._looks) if pixel]

    @property
    def replay(self) -> Replay:
        """Once all dots are done."""
        frame, main, pictures = desktop_frame(self._fit.displays), self.main, self._pictures
        assert self._saved_fit is not None  # There is a fit from the first dot on.
        return {"fit": self._saved_fit, "offset": self._fit.offset, "scope": self._fit.scope,
                "surface_px": self._fit_size(),
                "main_in_surface_px": (main.left - frame.left, main.top - frame.top, main.width, main.height),
                "detector": pictures.detector, "detector_version": pictures.detector_version,
                "times": self.dots.times, "picture_px": pictures.sizes, "columns": list(Pictures.COLUMNS),
                "pictures": pictures.rows(self.dots.times)}

    @property
    def correction_px(self) -> Place:
        (width, height), (x, y) = self._fit_size(), self._fit.offset
        return x * (width - 1), y * (height - 1)

    def _fit_size(self) -> tuple[int, int]:
        surface = self._fit.surface
        assert surface is not None  # There is a fit from the first dot on.
        return surface.size

    def _on_main(self, pixel: Place) -> Place:
        return pixel[0] - self.main.left, pixel[1] - self.main.top

    def close(self) -> None:
        """Close the cameras and wait until they are."""
        self._cameras.stop(restart=False)
        if self._cameras.closing is not None:
            self._cameras.closing.join()
            self._cameras.finish_closing()

    def tick(self) -> None:
        if self.state not in ("opening", "dots"):
            return
        self._cameras.follow()
        if self._cameras.state == "error":
            fault = self._cameras.fault
            self._fail(fault.message if fault else FIT_LOST)
        elif self._cameras.connected:
            runtime = self._cameras.open_runtime
            if self.state == "opening":
                self._open(runtime)
            else:
                self._measure(runtime)
        else:
            self._waiting_since = time.monotonic()

    def _fail(self, problem: str) -> None:
        self.state, self.problem = "failed", problem

    def _open(self, runtime: SharedTracking) -> None:
        """Bring back the saved fit, once, and then wait for the eyes."""
        waited = time.monotonic() - self._waiting_since
        if not runtime.assignment_confirmed:
            self._fail(CONFIRM_FIRST)
        elif not self._each_eye:
            self._fit.follow()  # Never again after this has found the fit, or it could come to doubt it.
            if self._fit.usable:
                self._each_eye = [LiveGaze(runtime.session.source_kind) for _ in range(2)]
                self.simulated, self.fit_id = runtime.simulated, runtime.fit.calibration_id
                self._saved_fit = runtime.export_calibration()
                self._waiting_since = time.monotonic()
            elif self._fit.suspect:
                self._fail(CHECK_FIRST)
            elif waited > self.FIT_WAIT_S:
                self._fail(OTHER_SETUP)
        else:
            look = self._look(runtime)
            if (look.right and look.left) or ((look.right or look.left) and waited > self.BOTH_EYES_WAIT_S):
                self.state = "dots"
            elif waited > self.EYES_WAIT_S:
                self._fail(NO_EYES)

    def _measure(self, runtime: SharedTracking) -> None:
        if runtime.fit.stage != "live":
            self._fail(FIT_LOST)
            return
        look, now_ns = self._look(runtime), runtime.capture_api.now().value_ns
        if self.dots.follow(now_ns):
            self._looks[self.dots.index].append(look)
        if self.dots.done:
            with runtime.lock:
                self.would_doubt = runtime.session.fit_warning_pending
            self._presenter.clear()
            self.state = "done"
            return
        if runtime.simulated:
            runtime.world.gaze_override = virtual_normalized(self._fit.displays, self._pixels[self.dots.index])
        shown = {**self.dots.collection(now_ns), "simulated": runtime.simulated}
        try:
            self._presenter.show(PLACES[self.dots.index], shown, self._surface, time.monotonic(),
                                 lambda token: self.dots.painted(token, runtime.capture_api.now().value_ns))
        except RuntimeError as error:  # Windows does not paint the dot.
            self._fail(str(error))

    def _look(self, runtime: SharedTracking) -> Look:
        """What the app exports and draws at this moment."""
        self._output.present(self._cameras, self._fit)
        with runtime.lock:
            now, session = runtime.capture_api.now(), runtime.session
            sample = runtime.dot.last_valid_sample
            valid = (sample is not None and sample.sequence == session.gaze.sequence and
                     is_fresh(sample.sample_time, now))
            gaze = (sample.x, sample.y) if sample is not None and valid else None
            maps = session.phase.fit.maps if isinstance(session.phase, Live) else None
            right, left = runtime.gaze_pair()
            alone = [eye.look(maps, pair, now, doubted=False)
                     for eye, pair in zip(self._each_eye, ((right, None), (None, left)))]
        dot = self._output.dot
        return Look(self._place(gaze), self._on_main(dot.drawn_at) if dot.visible and dot.drawn_at else None,
                    *(self._place(one.point if isinstance(one, Gaze) else None) for one in alone))

    def _place(self, point: Point | None) -> Place | None:
        pixel = virtual_pixel(self._fit.displays, point)
        return None if pixel is None else self._on_main(pixel)
