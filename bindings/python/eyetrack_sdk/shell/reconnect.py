"""Gets the eye cameras back after a fault without the wearer doing anything."""
from __future__ import annotations

from ..onboarding import plan_cameras

# Seconds before each retry. A loose plug recovers at once; a missing pair is not hammered.
BACKOFF_S = (1, 2, 4, 8, 10)
SCAN_EVERY_S = 1


class Reconnect:
    def __init__(self, shell):
        self.shell = shell
        self._next_scan = 0
        self._forget_pair()
        self.retry_from_start()

    def retry_from_start(self, at=None):
        """Begin the backoff again, optionally with the first retry already due."""
        self._attempts, self._retry_at = 0, at

    def tick(self, now):
        shell, controller = self.shell, self.shell.controller
        if shell.paused or controller.wants_quit or shell.camera_settings is None or shell.setup_needed:
            return
        if controller.connection_state == "connected":
            shell.dismiss_notice("reconnect")
            self._forget_pair()
            self.retry_from_start()
            return
        if controller.connection_state not in ("error", "stopped"):
            return
        if controller.connection_state == "error" and now >= self._next_scan and not shell.connecting_in_setup():
            self._look_for_pair(now)
        if self._retry_at is None:
            self._retry_at = now + BACKOFF_S[min(self._attempts, len(BACKOFF_S) - 1)]
        elif now >= self._retry_at:
            self._attempts, self._retry_at = self._attempts + 1, None
            shell.restart_cameras()

    def _forget_pair(self):
        self._offered_eyes, self._pair_missing = None, False

    def _look_for_pair(self, now):
        """Retry at once when the saved pair is back. Offer setup when another pair is plugged in."""
        shell = self.shell
        cameras = shell.cameras()
        if cameras is None:
            return
        self._next_scan = now + SCAN_EVERY_S
        plan = plan_cameras(cameras, shell.camera_settings.profile)
        if self._pair_missing and plan.from_profile:
            self.retry_from_start(at=now)
        self._pair_missing = not plan.from_profile
        if plan.found and not plan.from_profile and plan.eyes != self._offered_eyes:
            self._offered_eyes = plan.eyes
            window = shell.setup_window or shell.open_setup()
            window.flow.reconnect_pair(plan)
            window.show()
