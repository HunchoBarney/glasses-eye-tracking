"""Wide or Fast eye cameras, and the way back to the mode the saved fit was made in."""
from __future__ import annotations

from typing import TYPE_CHECKING

from ..errors import CommandError
from ..status import MODE_LABELS

if TYPE_CHECKING:
    from .app import TrayApp


class CameraMode:
    def __init__(self, shell: TrayApp) -> None:
        self.shell = shell
        self._offer: tuple[tuple[object, ...], str | None] | None = None

    def current(self) -> str:
        settings = self.shell.camera_settings
        return settings.eye_mode if settings else "detail"

    def label(self) -> str:
        return MODE_LABELS[self.current()]

    def saved(self) -> str | None:
        """The other mode, when this wearer has a trusted fit for it. Someone being added has none yet.
        Raises OSError when the wearer's file cannot be opened right now, which says nothing about its fits."""
        return None if self.shell.wearers.draft else self.shell.controller.saved_fit_mode()

    def offered(self) -> str | None:
        """The mode to switch back to, when that alone would bring the dot back. The
        saved fits are read once for each session, screen layout and wearer."""
        shell, controller = self.shell, self.shell.controller
        if (not shell.setup.assignment_confirmed() or shell.wearers.draft or controller.fit.usable
                or controller.fit.suspect or controller.state["calibration"]["stage"] != "align"):
            self._offer = None
            return None
        key = controller.cameras.runtime_id, controller.displays, controller.fit.store
        if self._offer is None or self._offer[0] != key:
            try:
                self._offer = key, self.saved()
            except OSError:
                return None  # Nothing to remember yet: the next call looks again.
        return self._offer[1]

    def use(self, mode: str) -> None:
        shell = self.shell
        if shell.camera_settings is None or mode == self.current():
            return
        if shell.paused or shell.setup_needed or shell.head_movement.current() or shell.setup_window is not None:
            shell.notices.notify("Mode unchanged", "Finish setup or preview and resume tracking first.", kind="warning")
            return
        try:
            shell.controller.set_camera_mode(mode)
        except (CommandError, ValueError, OSError) as error:
            shell.notices.notify("Camera mode not changed", str(error), kind="warning")

    def restore(self) -> None:
        """Go back to the mode of the saved fit."""
        try:
            mode = self.saved()
        except OSError:
            mode = None
        if mode:
            self.use(mode)
        else:
            self._offer = None
            self.shell.notices.notify("Saved fit unavailable", "Open EyeTrack to check your screen.", kind="warning")
