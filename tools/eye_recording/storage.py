"""The folder of one eye recording: where it may live, what it lists and how it is deleted.

The images show the wearer's eyes, so every check here refuses when in doubt.
"""
from __future__ import annotations

import ctypes
import json
import os
import stat
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eyetrack_sdk import Orientation
from eyetrack_sdk.samples import CameraRole, FrameMetadata

REPO = Path(__file__).resolve().parents[2]
MANIFEST, LABELS, FEATURES = "manifest.json", "labels.json", "features.jsonl"
# One line per image, written before the image itself. It exists only until the
# manifest is complete, so an interrupted recording can still be deleted.
IN_PROGRESS = "in-progress.txt"
KIND, VERSION = "eyetrack-eye-recording", 1
EYE_ROLES = {"right_eye": CameraRole.RIGHT_EYE, "left_eye": CameraRole.LEFT_EYE}

SYNCED_FOLDERS = ("onedrive", "dropbox", "google drive", "iclouddrive")
ONEDRIVE_VARIABLES = ("OneDrive", "OneDriveConsumer", "OneDriveCommercial")
WINDOWS_REMOTE_DRIVE = 4


def default_folder() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    return base / "EyeTrack" / "recordings" / datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")


def _refuse_network_drive(path: Path) -> None:
    remote = path.drive.startswith("\\\\") or (
        os.name == "nt" and ctypes.windll.kernel32.GetDriveTypeW(path.anchor) == WINDOWS_REMOTE_DRIVE)
    if remote:
        raise ValueError("Recordings must stay on a local drive")


def _why_not_inside(folder: Path) -> str | None:
    name = folder.name.casefold()
    if (folder / ".git").exists() or folder == REPO:
        return f"recordings must stay outside the repository ({folder})"
    if name in ("drive", "artifacts") and folder.parent.name.casefold() == ".capy":
        return "recordings must never go into a Capy drive folder"
    synced = {Path(os.environ[key]).resolve() for key in ONEDRIVE_VARIABLES if os.environ.get(key)}
    if folder in synced or name in SYNCED_FOLDERS or name.startswith("onedrive - "):
        return "recordings must stay outside synced folders"
    return None


def private_folder(path: str | Path) -> Path:
    """The resolved path, or ValueError when images there could leave this PC."""
    path = Path(path).expanduser().absolute()
    _refuse_network_drive(path)
    path = path.resolve()
    _refuse_network_drive(path)
    for folder in (path, *path.parents):
        reason = _why_not_inside(folder)
        if reason:
            raise ValueError(f"Refusing {path}: {reason}")
    return path


def check_output_folder(path: str | Path) -> Path:
    path = private_folder(path)
    if path.exists():
        if not path.is_dir():
            raise ValueError(f"{path} is not a folder")
        if any(path.iterdir()):
            raise ValueError(f"Refusing {path}: the folder is not empty")
    return path


def is_link(path: Path) -> bool:
    """Symbolic links and Windows junctions, which could lead outside the recording."""
    return path.is_symlink() or (os.name == "nt" and path.exists() and
                                 bool(path.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT))


def write_json(path: Path, document: dict[str, Any]) -> None:
    """Replace the file in one step, so a failed save keeps the old one."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.unlink(missing_ok=True)
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(document, stream, indent=1)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def image_name(role: str, sequence: int) -> str:
    return f"frames/{role}_{sequence:08d}.png"


class RecordingFolder:
    """A recording being written. Both eye threads may save images at once."""

    def __init__(self, path: str | Path, *, detector: str, every: int, seconds: float):
        self.path = check_output_folder(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.manifest: dict[str, Any] = {
            "kind": KIND, "version": VERSION, "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "detector": detector, "every": every, "seconds": seconds, "features": FEATURES,
            "complete": False, "eyes": {}, "frames": [], "stats": {}}
        write_json(self.path / MANIFEST, self.manifest)
        (self.path / "frames").mkdir()
        self._in_progress = (self.path / IN_PROGRESS).open("x", encoding="utf-8")
        self._lock = threading.Lock()

    def describe_eye(self, role: str, width: int, height: int, orientation: Orientation) -> None:
        self.manifest["eyes"][role] = {"width": width, "height": height, "orientation": Orientation(orientation).name,
                                       "camera_role": EYE_ROLES[role].name}

    def save_image(self, role: str, metadata: FrameMetadata, png: bytes) -> None:
        name = image_name(role, metadata.sequence)
        with self._lock:
            self._in_progress.write(name + "\n")
            self._in_progress.flush()
        try:
            with (self.path / name).open("xb") as stream:
                stream.write(png)
        except BaseException:
            (self.path / name).unlink(missing_ok=True)
            raise
        received = metadata.received_time
        with self._lock:
            self.manifest["frames"].append({
                "file": name, "role": role, "sequence": metadata.sequence, "t_ns": received.value_ns,
                "clock_id": received.clock_id, "domain": received.domain.name})

    def finish(self, stats: dict[str, Any], *, complete: bool) -> None:
        self._in_progress.close()
        self.manifest["frames"].sort(key=lambda entry: (entry["t_ns"], entry["role"]))
        self.manifest.update(stats=stats, complete=complete)
        write_json(self.path / MANIFEST, self.manifest)
        (self.path / IN_PROGRESS).unlink()


def _valid_entry(folder: Path, entry: object) -> bool:
    return (isinstance(entry, dict) and entry.get("role") in tuple(EYE_ROLES)
            and type(entry.get("sequence")) is int and 0 <= entry["sequence"] < 2**64
            and type(entry.get("t_ns")) is int
            and entry.get("file") == image_name(entry["role"], entry["sequence"])
            and not is_link(folder / entry["file"]))


def load_manifest(folder: str | Path) -> dict[str, Any]:
    folder = Path(folder)
    path = folder / MANIFEST
    if any(is_link(item) for item in (folder, *(folder / name for name in (MANIFEST, "frames", LABELS, IN_PROGRESS)))):
        raise ValueError("Refusing links in recording")
    if not path.is_file():
        raise ValueError(f"{folder} has no {MANIFEST} written by this tool")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict) or (manifest.get("kind"), manifest.get("version")) != (KIND, VERSION)
            or not isinstance(manifest.get("frames"), list) or not isinstance(manifest.get("complete"), bool)):
        raise ValueError(f"{path} was not written by this tool")
    if not all(_valid_entry(folder, entry) for entry in manifest["frames"]):
        raise ValueError(f"Invalid frame in {path}")
    return manifest


def delete_recording(folder: str | Path) -> None:
    """Delete exactly what the recorder wrote. Anything else in the folder stops it before it starts."""
    if is_link(Path(folder)):
        raise ValueError("Refusing to delete a link")
    folder = private_folder(folder)
    listed = {entry["file"] for entry in load_manifest(folder)["frames"]}
    frames, in_progress = folder / "frames", folder / IN_PROGRESS
    if in_progress.exists():
        listed.update(in_progress.read_text(encoding="utf-8").splitlines())
    images = list(frames.iterdir()) if frames.is_dir() else []
    others = [path for path in folder.iterdir() if path != frames]

    known = {LABELS, FEATURES, MANIFEST, IN_PROGRESS, f"{LABELS}.tmp", f"{MANIFEST}.tmp"}
    unexpected = [path for path in images if f"frames/{path.name}" not in listed]
    unexpected += [path for path in others if path.name not in known]
    unexpected += [path for path in images + others if is_link(path) or not path.is_file()]
    if unexpected:
        raise ValueError(f"Refusing to remove unexpected file: {unexpected[0]}")

    # The two files that identify the images go last, so a failed deletion can be repeated.
    last = [in_progress, folder / MANIFEST]
    for path in images + [path for path in others if path not in last]:
        path.unlink()
    if frames.exists():
        frames.rmdir()
    for path in last:
        path.unlink(missing_ok=True)
    folder.rmdir()
