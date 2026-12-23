"""Reference-marker presentation, independent of controls and camera capture.

All methods run on the desktop UI thread. A dot's timers start only when
this presenter says that the dot has been painted.
"""
from __future__ import annotations

import math
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar, Protocol

if TYPE_CHECKING:
    from .desktop import Pixel, Point
    from .fit_dots import TargetToken
    from .fit_screens import FitSurface


class FitMarker(Protocol):
    """The window that paints the dots of a screen fit."""

    def show(self, point: Point, *, kind: str, radius: float, progress: float, label: str) -> bool | None: ...
    def hide(self) -> None: ...


class IdleLoop(Protocol):
    def after_idle(self, callback: Callable[[], None]) -> object: ...


class ReferencePresenter:
    TRANSIT_SECONDS = 0.35
    # A marker that Windows has not painted for this long will not appear by itself.
    UNPAINTED_SECONDS = 3
    RADIUS, WIDE_RADIUS = 14, 26
    LABELS: ClassVar[dict[str, str]] = {"capture": "Hold", "captured": "Captured", "waiting": "Waiting"}

    def __init__(self, root: IdleLoop, marker: FitMarker):
        self.root, self.marker = root, marker
        self.presented_token: TargetToken | None = None
        self.animation: tuple[Pixel, Pixel, float] | None = None
        self.position: Pixel | None = None
        self._unpainted_since: float | None = None
        self._owner = threading.get_ident()

    def _check_owner(self) -> None:
        if threading.get_ident() != self._owner:
            raise RuntimeError("Reference presentation must run on its desktop UI thread")

    def clear(self) -> None:
        self._check_owner()
        self.marker.hide()
        self.presented_token = self.animation = self.position = None
        self._unpainted_since = None

    def show(self, target: Point | None, collection: dict[str, Any], display: FitSurface | None, wall_now: float,
             acknowledge: Callable[[TargetToken], None]) -> None:
        self._check_owner()
        if target is None or display is None or collection["phase"] == "paused":
            self.marker.hide()
            self.animation = None
            self._unpainted_since = None
            return
        destination = display.point(target)
        if destination is None:
            self.marker.hide()
            self.animation = self.position = None
            return
        point, arriving = self._travel(destination, wall_now)
        phase = collection["phase"]
        painted = self.marker.show(
            point, kind="confirmed" if phase == "captured" else "target",
            radius=self._radius(collection, arriving),
            progress=collection.get("progress", 0) if phase in ("capture", "captured") else 0,
            label=self._label(collection, arriving))
        if arriving:
            self._unpainted_since = None
        else:
            self._arrived(collection["token"], painted is not False, wall_now, acknowledge)

    def _travel(self, destination: Pixel, wall_now: float) -> tuple[Point, bool]:
        """Where the marker is on its way to the dot, and whether it still moves."""
        if destination != self.position:
            self.animation = (self.position or destination, destination, wall_now)
            self.position = destination
        if self.animation is None:
            return destination, False
        start, destination, began = self.animation
        fraction = min(1.0, max(0.0, (wall_now - began) / self.TRANSIT_SECONDS))
        if fraction >= 1 or start == destination:
            self.animation = None
            return destination, False
        eased = fraction * fraction * (3 - 2 * fraction)
        return (start[0] + (destination[0] - start[0]) * eased, start[1] + (destination[1] - start[1]) * eased), True

    def _radius(self, collection: dict[str, Any], arriving: bool) -> float:
        """The ring closes in on the dot while the eyes settle."""
        phase = collection["phase"]
        if phase == "settle":
            left = min(1.0, collection.get("remaining_ms", 0) / collection["settle_ms"])
            return self.RADIUS + (self.WIDE_RADIUS - self.RADIUS) * left
        wide = arriving or phase in ("presenting", "countdown", "validation_intro")
        return self.WIDE_RADIUS if wide else self.RADIUS

    def _label(self, collection: dict[str, Any], arriving: bool) -> str:
        phase = collection["phase"]
        if arriving:
            label = "Follow"
        elif phase in ("countdown", "validation_intro"):
            count = max(1, math.ceil(collection["remaining_ms"] / 1000))
            label = f"{'Ready' if phase == 'countdown' else 'Check'} in {count}"
        else:
            label = self.LABELS.get(phase, "Look here")
        return "Test · " + label if collection.get("simulated") else label

    def _arrived(self, token: TargetToken, painted: bool, wall_now: float,
                 acknowledge: Callable[[TargetToken], None]) -> None:
        """Start the timers for this dot once it is really on the screen."""
        if not painted:
            if self._unpainted_since is None:
                self._unpainted_since = wall_now
            if token == self.presented_token or wall_now - self._unpainted_since >= self.UNPAINTED_SECONDS:
                raise RuntimeError("The screen fit dot could not be displayed.")
            return
        self._unpainted_since = None
        if token != self.presented_token:
            self.presented_token = token
            self.root.after_idle(lambda: acknowledge(token))
