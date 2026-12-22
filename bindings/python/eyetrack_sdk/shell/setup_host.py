"""What the setup flow asks of the app: cameras, wearer, eye sides, pictures and the dots."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ..camera_plan import write_profile
from ..camera_profile import EYE_ROLES
from ..onboarding import Swap

if TYPE_CHECKING:
    from .. import CameraConfig
    from ..camera_plan import CameraPlan
    from ..capture import CameraInfo
    from ..eye_check import Point
    from ..eye_views import EyeView
    from ..onboarding import ScreenPhase
    from .app import TrayApp

logger = logging.getLogger(__name__)


class SetupHost:
    """Implements onboarding.SetupEnv on the running app."""

    def __init__(self, shell: TrayApp) -> None:
        self.shell, self.controller = shell, shell.controller

    # Cameras and wearer --------------------------------------------------------

    def cameras(self) -> tuple[CameraInfo, ...] | None:
        return self.shell.cameras.scan()

    def saved_profile(self) -> tuple[CameraConfig, ...] | None:
        return self.shell.cameras.saved()

    @property
    def saved_pair_problem(self) -> str | None:
        return self.shell.cameras.profile_problem

    @property
    def scan_problem(self) -> str | None:
        return self.shell.cameras.scan_problem

    @property
    def adding_wearer(self) -> bool:
        """Setup was opened for someone new."""
        return self.shell.wearers.adding

    def wearer_name(self, name: str) -> str:
        return self.shell.wearers.check_name(name)

    def default_wearer_name(self) -> str:
        return self.shell.wearers.default_name()

    def begin(self, plan: CameraPlan, name: str) -> None:
        """The wearer pressed Start. This is the first moment a camera may open."""
        shell, controller = self.shell, self.controller
        shell.wearers.begin(name)
        changed = not plan.from_profile or plan.scene_changed
        if changed:
            self._save_cameras(plan)
        elif controller.camera_settings is None:
            controller.camera_settings = shell.cameras.load()
        shell.setup_suspended = shell.paused = False
        if controller.cameras.stopped:
            shell.start_cameras()
        elif changed or controller.cameras.state in ("error", "stopping"):
            controller.stop(restart=True)

    def _save_cameras(self, plan: CameraPlan) -> None:
        """Replace the saved cameras. The old files stay until the new profile is on disk."""
        cameras, controller = self.shell.cameras, self.controller
        eye_mode = controller.camera_settings.eye_mode if controller.camera_settings else None
        try:
            saved = cameras.saved()
            connections = self._still_confirmed(plan, saved)
            write_profile(cameras.own_profile, plan, saved=saved)
            cameras.profile = cameras.own_profile
            settings = controller.camera_settings = cameras.load(eye_mode)
            settings.forget_confirmation()
            if connections:
                settings.confirm(settings.profile, connections)
        except OSError as error:
            logger.warning("Could not save the cameras", exc_info=True)
            raise OSError("Could not save the cameras. Check folder permissions and try again.") from error

    def _still_confirmed(self, plan: CameraPlan,
                         saved: tuple[CameraConfig, ...] | None) -> dict[str, str | None] | None:
        """The eye connections, when only the front camera changed and the wearer already matched this pair."""
        plugged = self.controller.cameras.plugged_in
        if (not plan.scene_changed or plugged is None or saved is None or not self.assignment_confirmed()
                or plugged.profile != saved):
            return None
        saved_eyes = [config.device_instance_id for role in EYE_ROLES for config in saved if config.role == role]
        if saved_eyes != [camera.device_id for camera in plan.eyes] or not all(plugged.connections.values()):
            return None
        return plugged.connections

    # Eye pictures and their sides ------------------------------------------------

    def assignment_confirmed(self) -> bool:
        return self.controller.cameras.tracking

    def views_ready(self) -> bool:
        return self.controller.cameras.views_ready

    def observations(self) -> dict[str, tuple[int, Point | None]]:
        return self.controller.cameras.pupils()

    def view(self, role: str) -> EyeView | None:
        return self.controller.cameras.view(role)

    def select_pupil(self, view: EyeView, x: float, y: float) -> None:
        if not self.controller.cameras.shows_now(view):
            raise ValueError("That image is out of date. Click the pupil in a new frame.")
        self.controller.select_pupil(view.role, sequence=view.sequence, generation=view.generation,
                                     x=float(x), y=float(y))

    def swap_eyes(self) -> Swap:
        controller, plugged = self.controller, self.controller.cameras.plugged_in
        settings = controller.camera_settings
        if (plugged is None or settings is None or not self.views_ready() or
                settings.connections(plugged.profile) != plugged.connections):
            raise ValueError("The cameras changed. Wait for both pictures, then choose again.")
        controller.swap_eyes()
        return Swap(settings.profile, plugged.by_device())

    def swap_matches(self, pending: Swap) -> bool:
        """The cameras came back with the new sides, on the same plugs."""
        plugged = self.controller.cameras.plugged_in
        return (plugged is not None and plugged.profile == pending.profile and len(pending.connections) == 2 and
                all(pending.connections.values()) and pending.connections == plugged.by_device())

    def confirm_eyes(self) -> None:
        self.controller.confirm_cameras()

    # Fit -------------------------------------------------------------------------

    def has_mapping(self) -> bool:
        return self.controller.fit.usable

    def fit_suspect(self) -> bool:
        return self.controller.fit.suspect

    def coverage(self) -> str | None:
        return self.shell.screen_fit.coverage()

    def dot_shown(self) -> bool:
        return bool(self.shell.settings["show_dot"])

    def start_screen_fit(self, scope: str, check: bool) -> None:
        self.shell.screen_fit.start(scope, check=check)

    def screen_fit_state(self) -> tuple[ScreenPhase, str | None]:
        return self.shell.screen_fit.result()

    def finish(self) -> None:
        window = self.shell.setup_window
        if window is not None and window.flow.mode == "setup":
            self.controller.output.enabled = self.controller.fit.usable
