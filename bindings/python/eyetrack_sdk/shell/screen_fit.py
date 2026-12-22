"""Runs the dots of a screen fit or check, from the first dot to the result."""
from __future__ import annotations

from typing import TYPE_CHECKING

from ..errors import CommandError
from .overlay import ScreenFitStage

if TYPE_CHECKING:
    from ..onboarding import ScreenPhase
    from .app import TrayApp


class ScreenFit:
    def __init__(self, shell: TrayApp) -> None:
        self.shell = shell
        self.stage = ScreenFitStage(self.cancel, self.resume)
        self._cancelled = False

    def start(self, scope: str, *, check: bool = False) -> None:
        """Show the dots on the "main" screen or on "all" of them. A check only tests the fit in use."""
        if not self.shell.setup.views_ready():
            raise ValueError("The eye cameras are still starting. Try again in a moment.")
        self._cancelled = False
        self.shell.controller.start_screen_fit(scope, check=check)
        try:
            self.stage.open()
        except (ValueError, RuntimeError, OSError):
            self.cancel()
            raise

    def cancel(self) -> None:
        self._cancelled = True
        try:
            self.shell.controller.cancel_screen_fit()
        except CommandError:
            pass  # Without cameras there is no fit left to stop.
        self.stage.close()

    def resume(self) -> None:
        try:
            self.shell.controller.resume_screen_fit()
        except CommandError:
            self.cancel()

    def tick(self) -> None:
        if self.stage.active:
            self.show_progress()

    def show_progress(self) -> None:
        fit = self.shell.controller.state["calibration"]
        collection = fit["collection"]
        phase = collection["phase"]
        current, total = collection.get("target") or (0, 0)
        done = collection.get("completed", current if phase == "captured" else max(0, current - 1))
        self.stage.set_progress(done, total, phase, fit["message"], collection.get("retry_reason"),
                                rechecking=collection.get("rechecking", False))
        if fit["stage"] not in ("calibrate", "validate"):
            self.stage.close()

    def result(self) -> tuple[ScreenPhase, str | None]:
        """How the dots are going, and why they stopped."""
        controller = self.shell.controller
        runtime = controller.runtime
        if runtime is None or controller.connection_state != "connected":
            self.stage.close()
            return "interrupted", None
        with runtime.lock:
            stage, message = runtime.session.stage, runtime.session.message
        if stage in ("calibrate", "validate"):
            return "running", None
        self.stage.close()
        if self._cancelled:
            return "failed", ("Stopped. Your previous screen fit is still in use." if controller.has_mapping else
                              "Stopped. Start again when you are ready.")
        if controller.fit_failure:
            return "failed", controller.fit_failure
        if stage != "live":
            return "failed", message or "The fit did not pass. Start again when you are ready."
        if not controller.has_mapping or not self.shell.setup.assignment_confirmed():
            return "failed", "Your setup changed. Check the glasses before using the dot."
        return "passed", None

    def coverage(self) -> str | None:
        """Which of several screens the fit in use covers."""
        shell, controller = self.shell, self.shell.controller
        if len(controller.displays) < 2 or not controller.has_mapping or shell.head_movement.current():
            return None
        return "Main screen only" if len(controller.fit_displays) == 1 else "All screens"
