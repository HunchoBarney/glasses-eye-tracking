"""Which screens a fit covers, where its dots go, and which saved fits belong to this setup."""
from __future__ import annotations

from dataclasses import dataclass

from .calibration_store import same_setup
from .camera_settings import device_key
from .desktop import Display, desktop_point, desktop_targets
from .errors import CommandError
from .presentation import ReferencePresenter
from .samples import SourceKind
from .tracking import (CalibrationSession, QUICK_TRAIN_TARGETS, QUICK_VALIDATION_TARGETS,
                       TRAIN_TARGETS, VALIDATION_TARGETS)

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
    session = CalibrationSession
    waiting = session.START_NS + session.VALIDATION_START_NS
    showing = targets * (session.SETTLE_NS + session.COLLECT_NS + session.FEEDBACK_NS)
    moving = (targets - 1) * ReferencePresenter.TRANSIT_SECONDS
    return round((waiting + showing) / 1e9 + moving + targets * TARGET_OVERHEAD_SECONDS)


class FitSurface:
    """The rectangle around a fit's screens. A gaze point is a fraction of it."""

    def __init__(self, displays):
        self.displays = tuple(displays)
        self.width = max(d.left + d.width for d in displays) - min(d.left for d in displays)
        self.height = max(d.top + d.height for d in displays) - min(d.top for d in displays)

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height

    @property
    def mode(self) -> str:
        """One screen needs a five-dot fit. The curve across several needs the full one."""
        return "full" if len(self.displays) > 1 else "quick"

    def point(self, normalized):
        return desktop_point(self.displays, normalized)

    def targets(self):
        """The dots that make the fit, then the ones that check it."""
        train, checks = ((QUICK_TRAIN_TARGETS, QUICK_VALIDATION_TARGETS) if self.mode == "quick"
                         else (TRAIN_TARGETS, VALIDATION_TARGETS))
        return (desktop_targets(self.displays, train, minimum=MIN_TRAIN_TARGETS),
                desktop_targets(self.displays, checks, minimum=MIN_CHECK_TARGETS))


class FitScreens:
    """The connected screens. A fit covers the "main" one or "all" of them."""

    def __init__(self, displays=()):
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
            screens = [d for d in screens if d.primary]
        if not screens:
            raise CommandError("Connect a screen first.")
        return FitSurface(sorted(screens, key=lambda d: not d.primary))

    @property
    def monitors(self) -> dict[str, str]:
        """The monitor model on each screen, by Windows' name for the screen. Only the known ones."""
        return _known_monitors(self.displays)

    def monitors_for(self, scope: str) -> dict[str, str]:
        """The same for the screens one fit covers, to save with it."""
        return _known_monitors(self.surface(scope).displays)

    def fingerprint(self, runtime, scope: str) -> dict:
        """What a saved fit depends on: which camera is each eye and how it is
        mounted, the capture mode, and the screens it covers."""
        eyes = {config.role: [device_key(config.device_instance_id, config.platform), int(config.orientation)]
                for config in runtime.profile if config.role in ("right_eye", "left_eye")}
        screen = {"displays": [_saved_screen(display) for display in self.displays]}
        if scope == "main":
            screen = {"scope": "main", "displays": [_saved_screen(self.surface(scope).displays[0])]}
        if getattr(runtime, "detector", "v9") != "v9":
            screen["detector"] = runtime.detector
        return {"eyes": eyes, "eye_mode": runtime.eye_mode, "world": False, **screen}

    def fingerprints(self, runtime) -> list[dict]:
        """Every saved fit that could be used here, the widest first."""
        return [self.fingerprint(runtime, scope) for scope in (("all", "main") if self.main_is_known else ("all",))]

    def fingerprints_for(self, runtime, scope: str) -> list[dict]:
        """The saved fits for one choice of screens. With one screen, "main" and "all" are the same."""
        return self.fingerprints(runtime) if len(self.displays) == 1 else [self.fingerprint(runtime, scope)]

    def display_for(self, runtime, fingerprint: dict, mapping: dict) -> Display | None:
        """The first screen of a saved fit, or None when the fit is not for this setup."""
        if not self.displays or not any(same_setup(fingerprint, mapping.get("monitors"), current, self.monitors)
                                        for current in self.fingerprints(runtime)):
            return None
        surface = self.surface(fingerprint.get("scope", "all"))
        if (runtime.session.source_kind == SourceKind.LIVE and
                (mapping.get("width"), mapping.get("height")) != surface.size):
            return None
        return surface.displays[0]


def _known_monitors(displays: tuple[Display, ...]) -> dict[str, str]:
    return {display.identity: display.monitor for display in displays if display.monitor}


def _saved_screen(display: Display) -> dict:
    """The fields every version saves. The monitor is saved beside them, where older versions ignore it."""
    return {name: getattr(display, name) for name in ("identity", "left", "top", "width", "height", "primary")}
