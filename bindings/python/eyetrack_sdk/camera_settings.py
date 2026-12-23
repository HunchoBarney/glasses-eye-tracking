"""Explicit camera assignments and connection-scoped confirmation.

A USB interface ID may identify a port rather than a physical camera. Never
infer left/right from enumeration order, friendly names, or the remaining ID.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import json
import logging
import os
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterable
from dataclasses import asdict, replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .camera_profile import EYE_ROLES, CameraConfig, load_camera_profile
from .errors import FaultCode, FaultError

if TYPE_CHECKING:
    from .capture import CameraInfo

logger = logging.getLogger(__name__)

MAX_BYTES = 64 * 1024
ROLE_LABELS = {"right_eye": "Right eye", "left_eye": "Left eye", "world": "World"}


def excluded(camera: CameraInfo) -> bool:
    text = f"{camera.name} {camera.device_id}".casefold()
    return "obsbot" in text or "vid_3564&pid_fef8" in text


class _PropertyKey(ct.Structure):
    _fields_ = [("guid", ct.c_ubyte * 16), ("pid", ct.c_uint32)]


@cache
def _device_api() -> ct.CDLL:
    api = ct.WinDLL("cfgmgr32")
    api.CM_Locate_DevNodeW.argtypes = [ct.POINTER(ct.c_uint32), ct.c_wchar_p, ct.c_uint32]
    api.CM_Locate_DevNodeW.restype = ct.c_uint32
    api.CM_Get_DevNode_PropertyW.argtypes = [
        ct.c_uint32, ct.POINTER(_PropertyKey), ct.POINTER(ct.c_uint32),
        ct.c_void_p, ct.POINTER(ct.c_uint32), ct.c_uint32,
    ]
    api.CM_Get_DevNode_PropertyW.restype = ct.c_uint32
    return api


def connection_stamp(config: CameraConfig) -> str | None:
    """Windows PnP arrival FILETIME, including replug at the very same port.

    No registry writes, capture, or subprocess. Unknown identity is never
    persisted as a confirmed connection; other platforms require confirmation
    for each new app camera session until a comparable adapter is available.
    """
    if config.platform != "windows" or sys.platform != "win32":
        return None
    try:
        api, node = _device_api(), ct.c_uint32()
        if api.CM_Locate_DevNodeW(ct.byref(node), config.device_instance_id, 0):
            return None
        key = _PropertyKey(
            (ct.c_ubyte * 16).from_buffer_copy(
                uuid.UUID("83da6326-97a6-4088-9453-a1923f573b29").bytes_le), 102)
        kind, size, arrival = ct.c_uint32(), ct.c_uint32(8), ct.c_uint64()
        status = api.CM_Get_DevNode_PropertyW(
            node, ct.byref(key), ct.byref(kind), ct.byref(arrival), ct.byref(size), 0)
        if status or kind.value != 0x10 or size.value != 8 or not arrival.value:
            return None
        return str(arrival.value)
    except (OSError, AttributeError):
        return None


def read_json(path: Path) -> object:
    """What a settings file holds. None when there is no file, or when it is damaged.
    Raises OSError while Windows will not open it. That is not an empty file, so nothing may be saved over it."""
    try:
        with path.open("rb") as source:
            payload = source.read(MAX_BYTES + 1)
        if len(payload) > MAX_BYTES:
            raise ValueError("Too large")
        return json.loads(payload)
    except FileNotFoundError:
        return None
    except (ValueError, RecursionError):
        logger.warning("%s is damaged and cannot be used", path.name)
        return None


def write_json(path: Path, document: dict[str, Any]) -> None:
    """Replace a file in one step, so a failed write leaves the old one whole."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent,
                prefix=path.name + "-", suffix=".tmp", delete=False) as output:
            temporary = Path(output.name)
            json.dump(document, output, indent=2, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _identity(device_id: str, platform: str) -> str:
    return device_id.casefold() if platform == "windows" else device_id


def device_key(device_id: str, platform: str) -> str:
    return hashlib.sha256(_identity(device_id, platform).encode()).hexdigest()[:24]


def _profile_key(profile: tuple[CameraConfig, ...]) -> str:
    return hashlib.sha256(json.dumps(
        [asdict(config) for config in profile], sort_keys=True).encode()).hexdigest()


class CameraSettings:
    """Desktop-owned preferences; raw device IDs never need to enter UI reports."""

    def __init__(self, path: str | Path, enumerate_cameras: Callable[[], Iterable[CameraInfo]], *,
                 eye_mode: str | None = None, read_connection: Callable[[CameraConfig], str | None] = connection_stamp):
        self.path = Path(path).resolve()
        self.state_path = self.path.with_name(self.path.stem + ".settings.json")
        self.enumerate_cameras, self.read_connection = enumerate_cameras, read_connection
        self.profile = load_camera_profile(self.path)
        self.available: tuple[CameraInfo, ...] = ()
        self.saved = self._load_state()
        self.eye_mode = eye_mode or self.saved.get("eye_mode", "detail")
        if self.eye_mode not in ("detail", "fast"):
            self.eye_mode = "detail"

    def _load_state(self) -> dict[str, Any]:
        saved = read_json(self.state_path)
        return saved if isinstance(saved, dict) and saved.get("version") == 1 else {}

    def connections(self, profile: tuple[CameraConfig, ...]) -> dict[str, str | None]:
        return {config.role: self.read_connection(config)
                for config in profile if config.role in EYE_ROLES}

    def refresh(self) -> None:
        self.available = tuple(camera for camera in self.enumerate_cameras() if not excluded(camera))

    def check_eye_pair(self) -> None:
        """Run in the capture worker before opening either saved device."""
        self.refresh()
        for config in self.profile:
            if config.role not in EYE_ROLES:
                continue
            expected = _identity(config.device_instance_id, config.platform)
            if sum(_identity(camera.device_id, config.platform) == expected for camera in self.available) != 1:
                raise FaultError(FaultCode.CAMERA_MISSING,
                                 "Eye cameras could not open. The saved pair was not found.")

    def begin_session(self, *, refresh: bool = True) -> tuple[tuple[CameraConfig, ...], dict[str, str | None], bool]:
        # Reconnect must read saved changes, not a profile captured by an old lambda.
        try:
            self.profile, self.saved = load_camera_profile(self.path), self._load_state()
        except FileNotFoundError:
            raise
        except OSError as error:
            raise FaultError(FaultCode.SETTINGS_BUSY, "The saved cameras cannot be opened yet.") from error
        if refresh:
            self.refresh()
        else:
            self.available = ()
        connections = self.connections(self.profile)
        confirmation = self.saved.get("confirmation")
        confirmed = (all(connections.values()) and confirmation == {
            "profile": _profile_key(self.profile), "connections": connections,
        })
        return self.profile, connections, bool(confirmed)

    def _save(self, **changes: object) -> None:
        document = {**self.saved, "version": 1, "eye_mode": self.eye_mode, **changes}
        try:
            write_json(self.state_path, document)
        except OSError as error:
            raise OSError("Could not save the camera settings. Another app may be using them. Try again.") from error
        self.saved = document

    def forget_confirmation(self) -> None:
        """The wearer must match the pictures again before these cameras are trusted."""
        self._save(confirmation=None)

    def confirm(self, profile: tuple[CameraConfig, ...], connections: dict[str, str | None] | None) -> None:
        if (profile != self.profile or load_camera_profile(self.path) != profile or
                self.connections(profile) != connections):
            raise ValueError("The camera connections changed. Reconnect before confirming the eye sides.")
        self._save(confirmation={"profile": _profile_key(profile), "connections": connections})

    def set_mode(self, mode: str) -> None:
        if mode not in ("detail", "fast"):
            raise ValueError("Choose wide view or fast eye capture.")
        self._save(eye_mode=mode)
        self.eye_mode = mode

    def _matches_family(self, config: CameraConfig, camera: CameraInfo) -> bool:
        # Explicit selection is restricted to the configured USB hardware family.
        # In particular, an unrelated webcam is never substituted for a rig camera.
        if config.platform != "windows":
            return True
        family = _identity(camera.device_id, "windows").split("\\")[:2]
        allowed = (self.profile if config.role in EYE_ROLES else (config,))
        return any(family == _identity(item.device_instance_id, "windows").split("\\")[:2]
                   for item in allowed if item.role in EYE_ROLES or item.role == config.role)

    def choices(self) -> dict[str, dict[str, Any]]:
        result = {}
        for config in self.profile:
            current = device_key(config.device_instance_id, config.platform)
            options = [{
                "value": device_key(camera.device_id, config.platform),
                "label": camera.name + " · …" + camera.device_id[-16:],
                "connected": True,
            } for camera in self.available if self._matches_family(config, camera)]
            if not any(option["value"] == current for option in options):
                options.insert(0, {
                    "value": current, "label": "Saved camera · disconnected", "connected": False,
                })
            result[config.role] = {"selected": current, "options": options}
        return result

    def assign(self, bindings: dict[str, str]) -> None:
        if (not isinstance(bindings, dict) or
                set(bindings) != {config.role for config in self.profile} or
                not all(isinstance(key, str) for key in bindings.values())):
            raise ValueError("Choose one connected camera for each configured role.")
        if load_camera_profile(self.path) != self.profile:
            raise ValueError("The saved camera profile changed. Reconnect before editing its assignments.")
        self.refresh()
        result, used = [], set()
        for config in self.profile:
            matches = [camera for camera in self.available
                       if self._matches_family(config, camera) and
                       device_key(camera.device_id, config.platform) == bindings[config.role]]
            if (not matches and config.role == "world" and
                    bindings[config.role] == device_key(config.device_instance_id, config.platform)):
                # An absent optional scene camera must not prevent correcting the eyes.
                result.append(config)
                used.add(_identity(config.device_instance_id, config.platform))
                continue
            if len(matches) != 1:
                raise ValueError(f"{ROLE_LABELS[config.role]} camera is no longer connected. Refresh the list.")
            device_id = matches[0].device_id
            key = _identity(device_id, config.platform)
            if key in used:
                raise ValueError("Each eye and the world view need a different camera.")
            used.add(key)
            previous = next((item for item in self.profile
                             if _identity(item.device_instance_id, item.platform) == key), None)
            # Rotation describes the mounted eye; measured intrinsics belong to
            # the physical camera. New, unmeasured devices have no intrinsics.
            result.append(replace(config, device_instance_id=device_id,
                                  intrinsics=previous.intrinsics if previous else None))
        cameras = []
        for config in result:
            camera: dict[str, Any] = {"role": config.role, "device_instance_id": config.device_instance_id,
                                      "orientation": config.orientation.name.lower()}
            if config.intrinsics is not None:
                camera["intrinsics"] = asdict(config.intrinsics)
            cameras.append(camera)
        # Clear confirmation first, including when explicitly reapplying the same
        # IDs. If either atomic write fails, the next session remains unconfirmed.
        self.forget_confirmation()
        write_json(self.path, {"schema_version": 3, "platform": result[0].platform, "cameras": cameras})
        self.profile = tuple(result)

    def swap_eyes(self) -> None:
        bindings = {role: choice["selected"] for role, choice in self.choices().items()}
        bindings["right_eye"], bindings["left_eye"] = bindings["left_eye"], bindings["right_eye"]
        self.assign(bindings)
