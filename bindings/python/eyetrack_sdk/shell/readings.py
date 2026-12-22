"""The numbers and badges in Settings, and the report to copy. No images, names or whole device IDs."""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, NamedTuple

if TYPE_CHECKING:
    from ..app_state import CameraRow
    from .app import TrayApp

Measure = Literal["capture_hz", "processing_hz", "recent_pupil_support", "current_input_age_ms", "sdk_skipped_frames",
                  "losses"]
MEASURES: tuple[tuple[str, Measure, Callable[[float], str]], ...] = (
    ("Capture rate", "capture_hz", lambda value: f"{value:.1f} Hz"),
    ("Processing rate", "processing_hz", lambda value: f"{value:.1f} Hz"),
    ("Detection, last 2 s", "recent_pupil_support", lambda value: f"{value * 100:.0f}%"),
    ("Input age", "current_input_age_ms", lambda value: f"{value:.0f} ms"),
    ("Frames skipped", "sdk_skipped_frames", lambda value: f"{value:.0f}"),
    ("Tracking losses", "losses", lambda value: f"{value:.0f}"),
)


class CameraBadge(NamedTuple):
    device: str
    text: str
    color: str


class Readings:
    def __init__(self, shell: TrayApp) -> None:
        self.shell = shell

    def fit_error(self) -> float | None:
        """How far the dot was from the last check dots, in pixels."""
        controller = self.shell.controller
        metrics = controller.state["calibration"]["metrics"] if controller.has_mapping else None
        error = metrics.get("logical_pixel_rms") if metrics else None
        return error if isinstance(error, (float, int)) and math.isfinite(error) and error >= 0 else None

    def _device(self, role: str) -> str | None:
        settings = self.shell.camera_settings
        for config in settings.profile if settings else ():
            if config.role == role:
                return "…" + config.device_instance_id[-10:]
        return None

    def has_front_camera(self) -> bool:
        return self._device("world") is not None

    def front_camera(self) -> CameraBadge:
        device, movement = self._device("world"), self.shell.head_movement
        if device is None:
            return CameraBadge("Not set up", "Not found", "neutral")
        if not movement.current():
            return CameraBadge(device, "Off", "neutral")
        if movement.problem():
            return CameraBadge(device, "On hold", "warning")
        if movement.alignment:
            return CameraBadge(device, "Checking", "info")
        return CameraBadge(device, "Preview on", "success")

    def eye_camera(self, role: str) -> CameraBadge:
        shell, device = self.shell, self._device(role)
        if device is None:
            return CameraBadge("Not set up", "Run setup", "neutral")
        device += " · Wide 30 Hz" if shell.camera_mode.current() == "detail" else " · Fast"
        if shell.paused:
            return CameraBadge(device, "Paused", "neutral")
        if shell.controller.connection_state == "error":
            return CameraBadge(device, "Disconnected", "danger")
        row = shell.controller.state["cameras"].get(role)
        if row is None:
            return CameraBadge(device, "Searching", "neutral")
        if row["status_state"] == "tracking":
            return CameraBadge(device, "Tracking", "success")
        return CameraBadge(device, "No images" if row["status_state"] == "stale" else "Searching", "warning")

    def table(self) -> list[tuple[str, str, str]]:
        """Each measure for the left and the right eye."""
        controller = self.shell.controller
        cameras = controller.state["cameras"] if controller.connection_state == "connected" else {}
        left, right = cameras.get("left_eye"), cameras.get("right_eye")
        rows = [(name, self._value(left, key, show), self._value(right, key, show)) for name, key, show in MEASURES]
        return [*rows, ("Loss reasons", self._reasons(left), self._reasons(right))]

    @staticmethod
    def _value(row: CameraRow | None, key: Measure, show: Callable[[float], str]) -> str:
        value = row[key] if row else None
        return "—" if value is None else show(value)

    @staticmethod
    def _reasons(row: CameraRow | None) -> str:
        counts = row["reasons"] if row else {}
        top = sorted(counts.items(), key=lambda item: -item[1])[:2]
        return ", ".join(f"{name.replace('_', ' ')} {count}" for name, count in top) or "None"

    def dot(self) -> str:
        shell = self.shell
        dot = shell.controller.dot_status
        visibility = ("hidden by choice" if not shell.settings["show_dot"] else
                      "visible" if shell.overlay.visible else "not visible")
        return f"{visibility} · {dot['state'].replace('_', ' ') if dot else 'off'}"

    def report(self) -> str:
        shell, controller = self.shell, self.shell.controller
        status = shell.status()
        lines = ["EyeTrack diagnostics (no images, names or device IDs)",
                 f"Connection: {controller.connection_state}",
                 f"Simulated: {shell.cameras.sim is not None}",
                 f"Eye mode: {shell.camera_mode.label()}",
                 f"Screen fit active: {controller.has_mapping}",
                 f"Gaze dot: {self.dot()}",
                 f"Head preview: {self.front_camera().text}",
                 f"Status: {status.title} · {status.detail}",
                 f"Shortcut conflicts: {', '.join(shell.hotkeys.failed) or 'none'}"]
        lines += [f"{name}: left {left}, right {right}" for name, left, right in self.table()]
        return "\n".join(lines)
