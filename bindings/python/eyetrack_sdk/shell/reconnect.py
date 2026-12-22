"""Gets the eye cameras back after a fault without the wearer doing anything."""
from __future__ import annotations

from typing import TYPE_CHECKING

from ..camera_plan import plan_cameras

if TYPE_CHECKING:
    from ..capture import CameraInfo
    from .app import TrayApp

# Seconds before each retry. A loose plug recovers at once; a missing pair is not hammered.
BACKOFF_S = (1, 2, 4, 8, 10)
SCAN_EVERY_S = 1


class Reconnect:
    def __init__(self, shell: TrayApp) -> None:
        self.shell = shell
        self._next_scan = 0.0
        self._offered_eyes: tuple[CameraInfo, ...] | None = None
        self._pair_missing = False
        self._attempts = 0
        self._retry_at: float | None = None

    def now(self) -> None:
        """The wearer asked for it."""
        self._start_backoff()
        self.shell.restart_cameras()

    def _start_backoff(self, first_at: float | None = None) -> None:
        self._attempts, self._retry_at = 0, first_at

    def tick(self, now: float) -> None:
        shell, controller = self.shell, self.shell.controller
        if shell.paused or controller.wants_quit or shell.camera_settings is None or shell.setup_needed:
            return
        if controller.connection_state == "connected":
            shell.notices.dismiss("reconnect")
            self._offered_eyes, self._pair_missing = None, False
            self._start_backoff()
            return
        if controller.connection_state not in ("error", "stopped"):
            return
        if controller.connection_state == "error" and now >= self._next_scan and not self._setup_is_looking():
            self._look_for_pair(now)
        if self._retry_at is None:
            self._retry_at = now + BACKOFF_S[min(self._attempts, len(BACKOFF_S) - 1)]
        elif now >= self._retry_at:
            self._attempts, self._retry_at = self._attempts + 1, None
            shell.restart_cameras()

    def _setup_is_looking(self) -> bool:
        window = self.shell.setup_window
        return window is not None and window.flow.step == "connect"

    def _look_for_pair(self, now: float) -> None:
        """Retry at once when the saved pair is back. Offer setup when another pair is plugged in."""
        shell = self.shell
        cameras, settings = shell.cameras.scan(), shell.camera_settings
        if cameras is None or settings is None:
            return
        self._next_scan = now + SCAN_EVERY_S
        plan = plan_cameras(cameras, settings.profile)
        if self._pair_missing and plan.from_profile:
            self._start_backoff(first_at=now)
        self._pair_missing = not plan.from_profile
        if plan.found and not plan.from_profile and plan.eyes != self._offered_eyes:
            self._offered_eyes = plan.eyes
            window = shell.setup_window or shell.open_setup()
            window.flow.reconnect_pair(plan)
            window.show()
