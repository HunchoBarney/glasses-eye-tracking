"""Which of the plugged-in cameras are the glasses, and the profile file written for them.

Nothing here opens a camera. Camera discovery reads only the enumeration list,
which never activates a feed. The OBSBOT is excluded by name before anything
else looks at it.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import CameraConfig, CameraIntrinsics, Orientation
from .camera_profile import EYE_ROLES
from .camera_settings import excluded, write_json

if TYPE_CHECKING:
    from .capture import CameraInfo

RIG_PRODUCTS = {"vid_32e4&pid_9230", "vid_0c45&pid_6366"}
# This rig's mounted transforms, confirmed by the owner: right eye upright,
# left eye and scene camera turned 180 degrees. An existing profile wins.
RIG_ORIENTATIONS = {"right_eye": Orientation.IDENTITY, "left_eye": Orientation.ROTATE_180,
                    "world": Orientation.ROTATE_180}


def _key(device_id: str) -> str:
    return device_id.casefold()


def camera_family(camera: CameraInfo) -> tuple[str, ...]:
    """USB vendor and product (the first two parts of a Windows PnP path), or
    the name elsewhere. The two eye cameras share one; the scene camera does not."""
    return _family(camera.device_id, camera.name)


def _family(device_id: str, name: str = "") -> tuple[str, ...]:
    parts = _key(device_id).replace("#", "\\").split("\\")
    return tuple(parts[:2]) if len(parts) >= 2 and parts[0] == "usb" else (name.casefold(),)


def _rig_product(camera: CameraInfo) -> str | None:
    family = camera_family(camera)
    return family[1].split("&mi_")[0] if family[0] == "usb" and len(family) == 2 else None


@dataclass(frozen=True)
class CameraPlan:
    eyes: tuple[CameraInfo, ...] = ()
    world: CameraInfo | None = None
    problem: str | None = None
    from_profile: bool = False
    detected: int = 0
    scene_changed: bool = False
    missing_scene: CameraConfig | None = None

    @property
    def found(self) -> bool:
        return len(self.eyes) == 2 and self.problem is None


NO_EYE_CAMERAS = "No eye cameras found"
TOO_MANY_PAIRS = "More than two matching cameras are plugged in"


def plan_cameras(cameras: Iterable[CameraInfo], saved: Iterable[CameraConfig] | None = None) -> CameraPlan:
    """Pick the two eye cameras and the scene camera from an enumeration.

    The order of a new pair is provisional. Only the wearer can assign
    sides. Never treat an unrelated leftover webcam as the scene camera.
    """
    plugged = [camera for camera in cameras if not excluded(camera)]
    by_id = {_key(camera.device_id): camera for camera in plugged}
    configs = {config.role: config for config in saved or ()}
    in_place = {role: by_id.get(_key(config.device_instance_id)) for role, config in configs.items()}
    scene, world = configs.get("world"), in_place.get("world")

    eyes = tuple(camera for role in EYE_ROLES if (camera := in_place.get(role)) is not None)
    from_profile = len(eyes) == 2
    if not from_profile:
        if configs:
            families = {_family(configs[role].device_instance_id) for role in EYE_ROLES if role in configs}
            eligible = [camera for camera in plugged if camera_family(camera) in families and camera != world]
            eye_cameras = eligible
        else:
            eligible = plugged
            eye_cameras = [camera for camera in plugged if _rig_product(camera) in RIG_PRODUCTS]
        eyes, problem = _matching_pair(eligible, eye_cameras)
        if problem:
            return CameraPlan(problem=problem, detected=len(eye_cameras) if problem == NO_EYE_CAMERAS else 0)

    replacement = None if world else _replacement_scene(plugged, eyes, scene)
    return CameraPlan(eyes, world or replacement, from_profile=from_profile, detected=2,
                      scene_changed=replacement is not None and from_profile,
                      missing_scene=None if world or replacement else scene)


def _matching_pair(cameras: list[CameraInfo], eye_cameras: list[CameraInfo]
                   ) -> tuple[tuple[CameraInfo, ...], str | None]:
    """The only pair of eye cameras, or the reason there is none. Another pair
    with one shared name could be the glasses too, so it makes the choice unclear."""
    families: dict[tuple[str, ...], list[CameraInfo]] = {}
    for camera in cameras:
        families.setdefault(camera_family(camera), []).append(camera)
    pairs = [family for family in families.values() if len(family) == 2 and
             (family[0] in eye_cameras or family[0].name == family[1].name)]
    if len(pairs) > 1 or any(len(family) > 2 for family in families.values()):
        return (), TOO_MANY_PAIRS
    if not pairs or pairs[0][0] not in eye_cameras:
        return (), NO_EYE_CAMERAS
    first, second = sorted(pairs[0], key=lambda camera: _key(camera.device_id))
    if _key(first.device_id) == _key(second.device_id):
        return (), TOO_MANY_PAIRS
    return (first, second), None


def _replacement_scene(plugged: list[CameraInfo], eyes: tuple[CameraInfo, ...],
                       saved: CameraConfig | None) -> CameraInfo | None:
    """The only camera that completes the rig, and only of the saved scene camera's kind."""
    products = {_rig_product(camera) for camera in eyes}
    if len(products) != 1:
        return None
    others = [camera for camera in plugged if camera not in eyes and
              products | {_rig_product(camera)} == RIG_PRODUCTS]
    if len(others) != 1 or (saved and camera_family(others[0]) != _family(saved.device_instance_id)):
        return None
    return others[0]


def write_profile(path: str | Path, plan: CameraPlan, platform: str = "windows",
                  saved: Iterable[CameraConfig] | None = None) -> None:
    """Save the plan as a schema 3 camera profile. The first eye is a
    provisional right eye until the wearer confirms the pictures."""
    saved = tuple(saved or ())
    orientations = RIG_ORIENTATIONS | {config.role: config.orientation for config in saved}
    intrinsics = {_key(config.device_instance_id): config.intrinsics for config in saved}
    chosen = dict(zip(EYE_ROLES, plan.eyes))
    if plan.world:
        chosen["world"] = plan.world
    cameras = [_profile_entry(role, camera.device_id, orientations[role], intrinsics.get(_key(camera.device_id)))
               for role, camera in chosen.items()]
    if scene := plan.missing_scene:
        cameras.append(_profile_entry("world", scene.device_instance_id, scene.orientation, scene.intrinsics))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {"schema_version": 3, "platform": platform, "cameras": cameras})


def _profile_entry(role: str, device_id: str, orientation: Orientation,
                   intrinsics: CameraIntrinsics | None) -> dict[str, Any]:
    entry: dict[str, Any] = {"role": role, "device_instance_id": device_id, "orientation": orientation.name.lower()}
    if intrinsics is not None:
        entry["intrinsics"] = asdict(intrinsics)
    return entry
