"""Which screens a fit covers, where its dots go, and which saved fits belong to this setup."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .calibration_store import Fingerprint, FitMapping, SavedFit, same_setup
from .camera_profile import EYE_ROLES
from .camera_settings import device_key
from .desktop import Display, Pixel, Point, desktop_frame, desktop_targets
from .errors import CommandError
from .fit_dots import FitDots
from .hold import Hold
from .presentation import ReferencePresenter
from .pupil_detector import DEFAULT_DETECTOR
from .tracking import QUICK_TRAIN_TARGETS, QUICK_VALIDATION_TARGETS, TRAIN_TARGETS, VALIDATION_TARGETS

if TYPE_CHECKING:
    from .shared_tracking import SharedTracking

# Dots on each screen when a fit covers several. Three are the least that can
# fix one screen's position, scale and slant.
MIN_TRAIN_TARGETS, MIN_CHECK_TARGETS = 7, 3
# Painting a dot and waiting for the next camera frame.
TARGET_OVERHEAD_SECONDS = 0.08


@dataclass(frozen=True)
class FitPlan:
    """How many dots a fit shows and for how long, and the same for a short check."""
    targets: int
    seconds: int
    check_targets: int | None = None
    check_seconds: int | None = None


def fit_seconds(targets: int) -> int:
    """Time on the dots without pauses or retries."""
    waiting = FitDots.START_NS + FitDots.CHECKS_START_NS
    showing = targets * (FitDots.SETTLE_NS + Hold.DURATION_NS + FitDots.FEEDBACK_NS)
    moving = (targets - 1) * ReferencePresenter.TRANSIT_SECONDS
    return round((waiting + showing) / 1e9 + moving + targets * TARGET_OVERHEAD_SECONDS)


class FitSurface:
    """The rectangle around a fit's screens. A gaze point is a fraction of it."""

    def __init__(self, displays: Sequence[Display]):
        self.displays = tuple(displays)
        self._frame = desktop_frame(self.displays)

    @property
    def size(self) -> tuple[int, int]:
        return self._frame.width, self._frame.height

    @property
    def mode(self) -> str:
        """One screen needs a five-dot fit. The curve across several needs the full one."""
        return "full" if len(self.displays) > 1 else "quick"

    def point(self, normalized: Point) -> Pixel | None:
        """The pixel there, or None past the screens or in a gap between them."""
        pixel = self._frame.point(normalized)
        return pixel if pixel is not None and any(d.contains(pixel) for d in self.displays) else None

    def targets(self) -> tuple[tuple[Point, ...], tuple[Point, ...]]:
        """The dots that make the fit, then the ones that check it."""
        train, checks = ((QUICK_TRAIN_TARGETS, QUICK_VALIDATION_TARGETS) if self.mode == "quick"
                         else (TRAIN_TARGETS, VALIDATION_TARGETS))
        return (desktop_targets(self.displays, train, minimum=MIN_TRAIN_TARGETS),
                desktop_targets(self.displays, checks, minimum=MIN_CHECK_TARGETS))


class FitScreens:
    """The connected screens. A fit covers the "main" one or "all" of them."""

    def __init__(self, displays: Sequence[Display] = ()):
        self.displays: tuple[Display, ...] = tuple(displays)

    @property
    def main_is_known(self) -> bool:
        return len(self.displays) == 1 or sum(d.primary for d in self.displays) == 1

    def surface(self, scope: str) -> FitSurface:
        if scope not in ("main", "all"):
            raise CommandError("Choose the main screen or all screens.")
        screens = self.displays
        if scope == "main" and len(screens) > 1:
            if not self.main_is_known:
                raise CommandError("Choose a main screen in Windows display settings first.")
            screens = tuple(d for d in screens if d.primary)
        if not screens:
            raise CommandError("Connect a screen first.")
        return FitSurface(sorted(screens, key=lambda d: not d.primary))

    @property
    def monitors(self) -> dict[str, str]:
        """The monitor model on each screen, by Windows' name for the screen. Only the known ones."""
        return _known_monitors(self.displays)

    def name_fit(self, runtime: SharedTracking, scope: str, mapping: FitMapping, offset: Point) -> SavedFit:
        """A fit as it is saved, with its screens and their monitors as they are called now."""
        mapping, monitors = mapping.copy(), _known_monitors(self.surface(scope).displays)
        mapping.pop("monitors", None)
        if monitors:
            mapping["monitors"] = monitors
        return SavedFit(self.fingerprint(runtime, scope), mapping, offset)

    def fingerprint(self, runtime: SharedTracking, scope: str) -> Fingerprint:
        """What a fit made here and now depends on."""
        eyes = {config.role: [device_key(config.device_instance_id, config.platform), int(config.orientation)]
                for config in runtime.profile if config.role in EYE_ROLES}
        screens = self.surface(scope).displays if scope == "main" else self.displays
        fingerprint: Fingerprint = {"eyes": eyes, "eye_mode": runtime.eye_mode, "world": False,
                                    "displays": [_saved_screen(display) for display in screens]}
        if scope == "main":
            fingerprint["scope"] = "main"
        if runtime.detector != DEFAULT_DETECTOR:
            fingerprint["detector"] = runtime.detector
        return fingerprint

    def fingerprints(self, runtime: SharedTracking) -> list[Fingerprint]:
        """Every saved fit that could be used here, the widest first."""
        return [self.fingerprint(runtime, scope) for scope in (("all", "main") if self.main_is_known else ("all",))]

    def fingerprints_for(self, runtime: SharedTracking, scope: str) -> list[Fingerprint]:
        """The saved fits for one choice of screens. With one screen, "main" and "all" are the same."""
        return self.fingerprints(runtime) if len(self.displays) == 1 else [self.fingerprint(runtime, scope)]

    def match(self, runtime: SharedTracking, fit: SavedFit) -> bool:
        """Whether a saved fit was made for these cameras, this capture mode and these screens."""
        if not self.displays or not any(same_setup(fit.fingerprint, fit.mapping.get("monitors"), current, self.monitors)
                                        for current in self.fingerprints(runtime)):
            return False
        size = fit.mapping.get("width"), fit.mapping.get("height")
        return runtime.simulated or size == self.surface(fit.scope).size


def _known_monitors(displays: tuple[Display, ...]) -> dict[str, str]:
    return {display.identity: display.monitor for display in displays if display.monitor}


def _saved_screen(display: Display) -> dict[str, Any]:
    """The fields every version saves. The monitor is saved beside them, where older versions ignore it."""
    return {name: getattr(display, name) for name in ("identity", "left", "top", "width", "height", "primary")}
