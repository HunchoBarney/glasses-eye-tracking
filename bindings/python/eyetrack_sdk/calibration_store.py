"""Per-wearer screen mapping saved outside the repository. Numbers only, never images."""
from __future__ import annotations

import json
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

    def __init__(self, root=None, *, wearer="default"):
        if not isinstance(wearer, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", wearer):
            raise ValueError("A wearer name uses 1-64 letters, digits, '-' or '_'")
        self.wearer = wearer
        self.path = Path(root or app_data_dir() / "wearers") / f"{wearer}.json"

    def load(self):
        """(fingerprint, mapping) of the saved mapping, or None."""
        try:
            with self.path.open("rb") as source:
                payload = source.read(1 << 20)
            document = json.loads(payload)
        except (OSError, ValueError):
            return None
        if (not isinstance(document, dict) or document.get("version") != self.VERSION or
                not isinstance(document.get("fingerprint"), dict) or
                not isinstance(document.get("mapping"), dict)):
            return None
        return document["fingerprint"], document["mapping"]

    def save(self, fingerprint, mapping):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_json(self.path, {"version": self.VERSION, "wearer": self.wearer,
                                 "fingerprint": fingerprint, "mapping": mapping})
