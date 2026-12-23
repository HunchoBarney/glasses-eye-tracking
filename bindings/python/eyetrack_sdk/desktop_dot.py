"""The gaze dot on the desktop: where it was drawn and what it says about itself."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from .desktop import Display, Pixel, clamp_to_displays, virtual_pixel
from .dot_motion import PIXELS_PER_DEGREE
from .dot_presenter import DotPresenter, DotView

if TYPE_CHECKING:
    from .app_state import DotStatus


@dataclass(frozen=True)
class ShownGaze:
    """A drawn gaze and the camera frame behind it. No pixel means the view had no point."""
    view: DotView
    pixel: tuple[int, int] | None
    sample_ns: int | None
    generation: int | None


class DotMarker(Protocol):
    """The window that paints the dot."""

    def present(self, point: Pixel, *, state: str, halo_px: float, opacity: float, edge: float | None,
                test: bool) -> None: ...
    def hide(self) -> None: ...


class DesktopDot:
    """Draws on the marker window, which may be None where the platform has none."""
    EDGE_INSET = 16
    # Off-screen look (GLAS-11): more than OFFSCREEN_DEG outside every display
    # for OFFSCREEN_NS parks the dot at the edge, faded, with a pointer.
    OFFSCREEN_DEG = 1.0
    OFFSCREEN_NS = 300_000_000
    OFFSCREEN_OPACITY = 0.55

    def __init__(self, marker: DotMarker | None = None):
        self.marker = marker
        self.simulated = False
        self.drawn_at: tuple[int, int] | None = None
        self._offscreen_since: int | None = None
        self.forget()

    def forget(self) -> None:
        """Drop what was said about the last drawing, without touching the desktop."""
        self.visible = False
        self.status: DotStatus | None = None
        self.shown: ShownGaze | None = None

    def restart(self) -> None:
        """The next gaze has nothing to do with the last one."""
        self.shown = self._offscreen_since = None

    def hide(self) -> None:
        if self.marker is not None:
            self.marker.hide()
        self.drawn_at = None

    def show_gaze(self, view: DotView, displays: Sequence[Display], *, now_ns: int | None = None,
                  sample_ns: int | None = None, generation: int | None = None) -> bool:
        """Draw the view, at the nearest screen edge when it looks past the
        screens or into a gap between them. False when it has no point."""
        raw = virtual_pixel(displays, view.point)
        placed = clamp_to_displays(displays, raw, inset=self.EDGE_INSET) if raw else None
        pixel, outward, distance = placed or (None, None, 0.0)
        edge, opacity = None, view.opacity
        if pixel is not None and now_ns is not None and self._looks_away(distance, now_ns):
            edge, opacity = outward, opacity * self.OFFSCREEN_OPACITY
        self.shown = ShownGaze(view, pixel, sample_ns, generation)
        self._describe(view.state, view.message, view.halo_px, opacity, edge)
        if pixel is None:
            return False
        self._draw(pixel, view.state, view.halo_px, opacity, edge)
        return True

    def show_notice(self, point: Pixel, state: str, message: str, halo_px: float) -> None:
        """Draw a dot that marks a problem instead of a gaze."""
        self._draw(point, state, halo_px)
        self._describe(state, message, halo_px)

    def show_error(self, point: Pixel, message: str) -> None:
        self.show_notice(point, "error", message, DotPresenter.MIN_HALO_PX)

    def _looks_away(self, distance: float, now_ns: int) -> bool:
        if distance <= self.OFFSCREEN_DEG * PIXELS_PER_DEGREE:
            self._offscreen_since = None
            return False
        self._offscreen_since = self._offscreen_since or now_ns
        return now_ns - self._offscreen_since >= self.OFFSCREEN_NS

    def _draw(self, point: Pixel, state: str, halo_px: float, opacity: float = 1.0, edge: float | None = None) -> None:
        assert self.marker is not None
        self.marker.present(point, state=state, halo_px=halo_px, opacity=opacity, edge=edge, test=self.simulated)
        self.drawn_at = point
        self.visible = opacity > 0

    def _describe(self, state: str, message: str, halo_px: float, opacity: float = 1.0,
                  edge: float | None = None) -> None:
        self.status = {"state": state, "message": message, "opacity": round(opacity, 2),
                       "halo_px": round(halo_px, 1), "edge": edge is not None}
