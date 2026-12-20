"""Per-wearer screen mapping saved outside the repository. Numbers only, never images."""
from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path

from .camera_settings import _atomic_json


def app_data_dir() -> Path:
    if sys.platform == "win32" and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / "EyeTrack"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "EyeTrack"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "EyeTrack"


class CalibrationStore:
    """One saved mapping per wearer, valid only for the geometry it was made on.

    The fingerprint names the eye cameras bound to each side, their mounted
    orientation, the capture mode and the screen layout the mapping covers.
    Any difference means the mapping does not apply; stopping, starting or
    reconnecting the same cameras leaves the fingerprint unchanged.
    """
    VERSION = 1
    MAX_OFFSET = 0.35

    def __init__(self, root=None, *, wearer="default"):
        if not isinstance(wearer, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", wearer):
            raise ValueError("A wearer name uses 1-64 letters, digits, '-' or '_'")
        self.wearer = wearer
        self.path = Path(root or app_data_dir() / "wearers") / f"{wearer}.json"

    def _document(self, *, writing=False):
        try:
            with self.path.open("rb") as source:
                payload = source.read(1 << 20)
            document = json.loads(payload)
        except FileNotFoundError:
            return {}
        except OSError:
            if writing:
                raise
            return {}
        except (ValueError, RecursionError):
            return {}
        if (not isinstance(document, dict) or type(document.get("version")) is not int or
                document["version"] != self.VERSION or
                document.get("wearer") != self.wearer):
            return {}
        return document

    def load(self):
        """(fingerprint, mapping) of the saved mapping, or None."""
        document = self._document()
        if (not isinstance(document.get("fingerprint"), dict) or
                not isinstance(document.get("mapping"), dict)):
            return None
        return document["fingerprint"], document["mapping"]

    def _write(self, **fields):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        document = {**self._document(writing=True), "version": self.VERSION, "wearer": self.wearer, **fields}
        _atomic_json(self.path, document)

    def save(self, fingerprint, mapping):
        """A new mapping is a new baseline, so its offset starts at zero."""
        self._write(fingerprint=fingerprint, mapping=mapping, offset=[0.0, 0.0])

    def scene_reference(self, key):
        scene = self._document().get("scene")
        if isinstance(scene, dict) and scene.get("key") == key:
            return scene.get("corners")

    def save_scene_reference(self, key, corners):
        saved = self.load()
        if saved and saved[1].get("calibration_id") == key["fit"]:
            self._write(scene={"key": key, "corners": corners})

    def offset(self):
        """The saved "look at the pointer" correction, in the mapping's normalized frame."""
        value = self._document().get("offset")
        if (isinstance(value, list) and len(value) == 2 and
                all(type(item) in (int, float) and abs(item) <= 1 for item in value)
                and math.hypot(*value) <= self.MAX_OFFSET):
            return float(value[0]), float(value[1])
        return 0.0, 0.0

    def save_offset(self, offset):
        dx, dy = (float(item) for item in offset)
        if not math.hypot(dx, dy) <= self.MAX_OFFSET:
            raise ValueError(f"An offset must be within {self.MAX_OFFSET} of the calibrated point")
        self._write(offset=[dx, dy])

    def metadata(self):
        """Name and timestamps kept beside the mapping (numbers and text only)."""
        document = self._document()
        return {key: document.get(key) for key in ("name", "created", "used", "eyes")}

    def update_metadata(self, **fields):
        allowed = {"name", "created", "used", "eyes"}
        if set(fields) - allowed:
            raise ValueError("Unknown wearer field")
        self._write(**fields)

    def delete(self):
        self.path.unlink(missing_ok=True)
