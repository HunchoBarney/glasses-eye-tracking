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
    from ..shared_tracking import SharedTracking
    from .app import TrayApp

logger = logging.getLogger(__name__)

VIEW_LIMIT_MS = 150


def _eye_connections(runtime: SharedTracking) -> dict[str, str | None]:
    """The plug of each eye camera, by device, so that swapping the sides does not change it."""
    connections = runtime.camera_connections or {}
    return {config.device_instance_id: connections.get(config.role)
            for config in runtime.profile if config.role in EYE_ROLES}


class SetupHost:
    """Implements onboarding.SetupEnv on the running app."""

    def __init__(self, shell: TrayApp) -> None:
        self.shell, self.controller = shell, shell.controller

    # Cameras and wearer --------------------------------------------------------

    def cameras(self) -> tuple[CameraInfo, ...] | None:
        return self.shell.cameras.scan()

    def saved_profile(self) -> tuple[CameraConfig, ...] | None:
        return self.shell.cameras.saved()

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
        if controller.stopped:
            shell.start_cameras()
        elif changed or controller.connection_state in ("error", "stopping"):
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
        runtime = self.controller.runtime
        if (not plan.scene_changed or runtime is None or saved is None or not self.assignment_confirmed()
                or runtime.profile != saved):
            return None
        saved_eyes = [config.device_instance_id for role in EYE_ROLES for config in saved if config.role == role]
        connections = runtime.camera_connections
        if saved_eyes != [camera.device_id for camera in plan.eyes] or not all((connections or {}).values()):
            return None
        return connections

    # Eye pictures and their sides ------------------------------------------------

    def assignment_confirmed(self) -> bool:
        runtime = self._connected()
        return runtime is not None and runtime.assignment_confirmed

    def views_ready(self) -> bool:
        runtime = self._connected()
        return runtime is not None and runtime.camera_views_ready()

    def observations(self) -> dict[str, tuple[int, Point | None]]:
        """The newest pupil of each eye with its image number. No pupil is None."""
        runtime = self._connected()
        if runtime is None:
            return {}
        with runtime.lock:
            return {role: (observation.sequence, observation.point)
                    for role, observation in runtime.observations.items() if role in EYE_ROLES}

    def _connected(self) -> SharedTracking | None:
        return self.controller.runtime if self.controller.connection_state == "connected" else None

    def view(self, role: str) -> EyeView | None:
        """The live picture of one eye. None when the newest one is too old to act on."""
        views, runtime = self.controller.eye_views, self.controller.runtime
        if views is None or runtime is None:
            return None
        try:
            view = views.get(role)
            fresh = view is not None and view.fresh(runtime.capture_api.now(), limit_ms=VIEW_LIMIT_MS)
        except ValueError:
            return None
        return view if fresh else None

    def select_pupil(self, view: EyeView, x: float, y: float) -> None:
        views = self.controller.eye_views
        if views is None or not view.fresh(views.runtime.capture_api.now(), limit_ms=VIEW_LIMIT_MS):
            raise ValueError("That image is out of date. Click the pupil in a new frame.")
        self.controller.select_pupil(view.role, sequence=view.sequence, generation=view.generation,
                                     x=float(x), y=float(y))

    def swap_eyes(self) -> Swap:
        controller, runtime = self.controller, self.controller.runtime
        settings = controller.camera_settings
        if (runtime is None or settings is None or not self.views_ready() or
                settings.connections(runtime.profile) != runtime.camera_connections):
            raise ValueError("The cameras changed. Wait for both pictures, then choose again.")
        connections = _eye_connections(runtime)
        controller.swap_eyes()
        return Swap(settings.profile, connections)

    def swap_matches(self, pending: Swap) -> bool:
        """The cameras came back with the new sides, on the same plugs."""
        runtime = self.controller.runtime
        return (runtime is not None and runtime.profile == pending.profile and len(pending.connections) == 2 and
                all(pending.connections.values()) and pending.connections == _eye_connections(runtime))

    def confirm_eyes(self) -> None:
        self.controller.confirm_cameras()

    # Fit -------------------------------------------------------------------------

    def has_mapping(self) -> bool:
        return self.controller.has_mapping

    def fit_suspect(self) -> bool:
        return self.controller.fit_suspect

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
            self.controller.output_enabled = self.controller.has_mapping
