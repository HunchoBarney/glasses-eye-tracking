"""Opens the eye cameras, says how they are doing, and closes them without holding up the app."""
from __future__ import annotations

import logging
import secrets
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

from .camera_profile import EYE_ROLES
from .errors import CommandError, Fault, fault_from
from .eye_views import EyeViews

if TYPE_CHECKING:
    from .app_state import ConnectionName
    from .camera_profile import CameraConfig
    from .eye_views import EyeView
    from .shared_tracking import SharedTracking

logger = logging.getLogger(__name__)

VIEW_LIMIT_MS = 150


class PluggedIn(NamedTuple):
    """The cameras of a session, and where each eye camera was plugged in when it began."""
    profile: tuple[CameraConfig, ...]
    connections: dict[str, str | None]

    def by_device(self) -> dict[str, str | None]:
        """The plug of each eye camera by device, so that swapping the sides does not change it."""
        return {config.device_instance_id: self.connections.get(config.role)
                for config in self.profile if config.role in EYE_ROLES}


class CameraSession:
    """One runtime at a time. A new one starts only after the old one has closed its cameras."""

    def __init__(self, runtime_factory: Callable[[], SharedTracking]):
        self.runtime_factory = runtime_factory
        self.runtime: SharedTracking | None = None
        self.runtime_id = secrets.token_hex(12)
        self.eye_views: EyeViews | None = None
        self.state: ConnectionName = "stopped"
        self.closing: threading.Thread | None = None
        self._fault: Fault | None = None  # Why the runtime could not be made or closed.
        self._restart = False

    @property
    def connected(self) -> bool:
        return self.runtime is not None and self.state == "connected"

    @property
    def tracking(self) -> bool:
        """Connected, and the wearer has said which eye each camera sees."""
        return self.connected and self.open_runtime.assignment_confirmed

    @property
    def open_runtime(self) -> SharedTracking:
        """The runtime, for work that is only done while there is one."""
        if self.runtime is None:
            raise RuntimeError("The eye cameras are not open")
        return self.runtime

    @property
    def stopped(self) -> bool:
        return self.runtime is None and self.closing is None

    @property
    def fault(self) -> Fault | None:
        """Why the cameras stopped, or that they have only just gone quiet."""
        runtime = self.runtime
        if self.state == "error":
            return self._fault or (runtime.fault if runtime is not None else None)
        if self.state == "connected" and runtime is not None:
            return runtime.stream_fault(runtime.capture_api.now().value_ns)
        return None

    # What the wearer needs to tell the two eye cameras apart.

    @property
    def plugged_in(self) -> PluggedIn | None:
        runtime = self.runtime
        return None if runtime is None else PluggedIn(runtime.profile, runtime.camera_connections or {})

    @property
    def views_ready(self) -> bool:
        """Both eye cameras show a fresh image."""
        return self.connected and self.open_runtime.camera_views_ready()

    def pupils(self) -> dict[str, tuple[int, tuple[float, float] | None]]:
        """The newest pupil of each eye with its image number. No pupil is None."""
        if not self.connected:
            return {}
        runtime = self.open_runtime
        with runtime.lock:
            return {role: (observation.sequence, observation.point)
                    for role, observation in runtime.observations.items() if role in EYE_ROLES}

    def view(self, role: str) -> EyeView | None:
        """The live picture of one eye. None when the newest one is too old to act on."""
        try:
            view = self.eye_views.get(role) if self.eye_views is not None else None
        except ValueError:
            return None
        return view if view is not None and self.shows_now(view) else None

    def shows_now(self, view: EyeView) -> bool:
        """Whether a picture is recent enough to act on."""
        return self.runtime is not None and view.fresh(self.runtime.capture_api.now(), limit_ms=VIEW_LIMIT_MS)

    # Opening and closing.

    def start(self) -> bool:
        """False when the cameras could not be set up. ``fault`` says why."""
        if not self.stopped:
            raise CommandError("The cameras are already running or still stopping.")
        self.runtime_id = secrets.token_hex(12)
        self._fault = None
        try:
            self.runtime = self.runtime_factory()
        except (OSError, RuntimeError, ValueError) as error:
            self.state, self._fault = "error", fault_from(error)
            return False
        self.eye_views = EyeViews(self.runtime)
        self.state = "starting"
        self.runtime.start()
        return True

    def stop(self, *, restart: bool) -> bool:
        """Close the cameras in the background, and with restart open them again after that.
        False when none were open, or they are closing already."""
        self._restart = restart
        if self.runtime is None or self.closing is not None:
            return False
        runtime = self.runtime
        runtime.cancel_calibration("Cameras stopped. Set up screen gaze again after reconnecting.")
        runtime.stop_event.set()
        runtime.input_event.set()
        self.state, self._fault = "stopping", None
        self.closing = threading.Thread(target=self._close, args=(runtime,), name="eyetrack-stop", daemon=True)
        self.closing.start()
        return True

    def _close(self, runtime: SharedTracking) -> None:
        try:
            runtime.close()
        except Exception as error:
            logger.exception("The eye cameras did not close cleanly")
            self._fault = fault_from(error)

    def finish_closing(self) -> bool:
        """True once, when the cameras have closed or could not be closed."""
        if self.closing is None or self.closing.is_alive():
            return False
        self.closing.join()
        self.closing = None
        if self._fault:
            self.state = "error"
            self._restart = False
        else:
            self.runtime = self.eye_views = None
            self.state = "stopped"
        return True

    def follow(self) -> None:
        """Take over what the runtime has said about itself since the last frame."""
        runtime = self.runtime
        if runtime is None or self.closing is not None or self._fault:
            return
        with runtime.lock:
            self.state = "error" if runtime.fault else "connected" if runtime.ready else "starting"

    def take_restart(self) -> bool:
        """True once, when the cameras should open again and the old ones are closed."""
        if not self._restart or not self.stopped:
            return False
        self._restart = False
        return True
