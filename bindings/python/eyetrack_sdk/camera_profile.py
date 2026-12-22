"""The camera profile file: which camera sees what, and how it is mounted."""
from __future__ import annotations

import json
import sys
from dataclasses import astuple, dataclass
from pathlib import Path

from .native import Orientation

_SIZE_LIMIT = 64 * 1024
_ROLES = frozenset(("right_eye", "left_eye", "world"))
_EYES = frozenset(("right_eye", "left_eye"))
_DEVICE_ID_CAPACITY = 1024  # ET_CAMERA_ID_CAPACITY, which includes the ending zero.


@dataclass(frozen=True)
class CameraIntrinsics:
    focal_x: float
    focal_y: float
    center_x: float
    center_y: float


@dataclass(frozen=True)
class CameraConfig:
    role: str
    device_instance_id: str
    orientation: Orientation
    platform: str = "windows"
    intrinsics: CameraIntrinsics | None = None


def orient_intrinsics(intrinsics: CameraIntrinsics | None, width: int, height: int,
                      orientation: Orientation) -> CameraIntrinsics | None:
    """The intrinsics of a width x height image after it has been turned."""
    if intrinsics is None:
        return None
    orientation = Orientation(orientation)
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError("Intrinsic orientation requires positive source dimensions")
    fx, fy, cx, cy = astuple(intrinsics)
    right, bottom = width - 1 - cx, height - 1 - cy
    return CameraIntrinsics(*{
        Orientation.IDENTITY: (fx, fy, cx, cy),
        Orientation.ROTATE_90_CW: (fy, fx, bottom, cx),
        Orientation.ROTATE_180: (fx, fy, right, bottom),
        Orientation.ROTATE_270_CW: (fy, fx, cy, right),
        Orientation.MIRROR_HORIZONTAL: (fx, fy, right, cy),
        Orientation.MIRROR_VERTICAL: (fx, fy, cx, bottom),
    }[orientation])


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate profile key: {key}")
        result[key] = value
    return result


def _read_document(path: str | Path) -> dict[str, object]:
    with Path(path).open("rb") as source:
        payload = source.read(_SIZE_LIMIT + 1)
    if len(payload) > _SIZE_LIMIT:
        raise ValueError("Camera profile exceeds the 64 KiB limit")
    try:
        document = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique_object)
    except RecursionError as error:
        raise ValueError("Camera profile is too deeply nested") from error
    if not isinstance(document, dict):
        raise ValueError("Invalid profile fields")
    return document


def _intrinsics(values: object) -> CameraIntrinsics:
    names = ("focal_x", "focal_y", "center_x", "center_y")
    if not isinstance(values, dict) or set(values) != set(names):
        raise ValueError("Camera intrinsics require focal_x, focal_y, center_x, and center_y")
    numbers = [values[name] for name in names]
    # Written so that NaN fails, and an integer too large for a float.
    if not all(type(number) in (int, float) and abs(number) <= sys.float_info.max for number in numbers):
        raise ValueError("Camera intrinsics must be finite numbers")
    result = CameraIntrinsics(*map(float, numbers))
    if result.focal_x <= 0 or result.focal_y <= 0:
        raise ValueError("Camera focal lengths must be positive")
    return result


def _device_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError("Camera device identities must be nonempty and unique")
    if "\0" in value or len(value.encode("utf-8")) >= _DEVICE_ID_CAPACITY:
        raise ValueError("Camera device identities must fit the SDK UTF-8 device ID")
    return value


def _orientation(name: object) -> Orientation:
    if not isinstance(name, str):
        raise ValueError("Orientation must be a named transform")
    try:
        return Orientation[name.upper()]
    except KeyError as error:
        raise ValueError(f"Unsupported orientation: {name}") from error


def _camera(fields: object, platform: str, *, allow_intrinsics: bool) -> CameraConfig:
    required = {"role", "device_instance_id", "orientation"}
    allowed = required | {"intrinsics"} if allow_intrinsics else required
    if not isinstance(fields, dict) or not required <= set(fields) <= allowed:
        raise ValueError("Invalid camera fields")
    role, intrinsics = fields["role"], fields.get("intrinsics")
    if not isinstance(role, str) or role not in _ROLES:
        raise ValueError("Unknown or duplicate camera role")
    return CameraConfig(role, _device_id(fields["device_instance_id"]), _orientation(fields["orientation"]),
                        platform, None if intrinsics is None else _intrinsics(intrinsics))


def load_camera_profile(path: str | Path) -> tuple[CameraConfig, ...]:
    """Reads schema 1 (Windows only), 2 (names the platform) or 3 (world camera optional, intrinsics)."""
    document = _read_document(path)
    version = document.get("schema_version")
    if type(version) is not int or version not in (1, 2, 3):
        raise ValueError("Unsupported camera profile version")
    if set(document) != {"schema_version", "cameras"} | ({"platform"} if version >= 2 else set()):
        raise ValueError("Invalid profile fields")
    platform = document.get("platform", "windows")
    if not isinstance(platform, str) or platform not in ("windows", "macos"):
        raise ValueError("Unsupported camera profile platform")
    entries = document["cameras"]
    if not isinstance(entries, list) or len(entries) not in ((2, 3) if version == 3 else (3,)):
        raise ValueError("Camera profiles require both eyes and, before schema 3, a world camera")
    cameras = tuple(_camera(entry, platform, allow_intrinsics=version == 3) for entry in entries)
    roles = {camera.role for camera in cameras}
    if len(roles) != len(cameras):
        raise ValueError("Unknown or duplicate camera role")
    # Windows IDs differ only in case for the same device; macOS IDs are exact.
    identities = {camera.device_instance_id.casefold() if platform == "windows" else camera.device_instance_id
                  for camera in cameras}
    if len(identities) != len(cameras):
        raise ValueError("Camera device identities must be nonempty and unique")
    if not _EYES <= roles:
        raise ValueError("Both eye camera roles are required")
    return cameras
