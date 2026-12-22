"""Per-wearer screen mapping saved outside the repository. Numbers only, never images."""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path

from .camera_settings import write_json


def app_data_dir() -> Path:
    if sys.platform == "win32" and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / "EyeTrack"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "EyeTrack"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "EyeTrack"


def fit_geometry(fingerprint):
    """Monitor enumeration order can change without moving a single pixel."""
    displays = fingerprint.get("displays")
    if not isinstance(displays, list):
        return fingerprint
    return {**fingerprint, "displays": sorted(displays, key=lambda d: json.dumps(d, sort_keys=True))}


class CalibrationStore:
    """Checked fits for one wearer. Bind corrections to a particular fit, not the last write."""
    VERSION = 1
    MAX_OFFSET = 0.35
    MAX_BYTES = 1 << 20
    FIT_FIELDS = ("fingerprint", "mapping", "offset", "scene", "suspect")

    def __init__(self, root=None, *, wearer="default"):
        if not isinstance(wearer, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", wearer):
            raise ValueError("A wearer name uses 1-64 letters, digits, '-' or '_'")
        self.wearer = wearer
        self.path = Path(root or app_data_dir() / "wearers") / f"{wearer}.json"
        self._selection = None

    def _document(self, *, writing=False, required=False):
        """The profile, or {} when there is none that can be used.
        writing: raise OSError instead when the file holds something this version cannot update.
        required: raise OSError only when the file cannot be opened right now."""
        try:
            with self.path.open("rb") as source:
                payload = source.read(self.MAX_BYTES + 1)
            if len(payload) > self.MAX_BYTES:
                raise ValueError("Profile is too large")
            document = json.loads(payload)
        except FileNotFoundError:
            return {}
        except OSError:
            if writing or required:
                raise
            return {}
        except (ValueError, RecursionError) as error:
            if writing:
                raise OSError("Cannot update an unreadable wearer profile") from error
            return {}
        if (not isinstance(document, dict) or type(document.get("version")) is not int or
                document["version"] != self.VERSION or
                document.get("wearer") != self.wearer or not isinstance(document.get("fits", []), list)):
            if writing:
                raise OSError("Cannot update this wearer profile")
            return {}
        return document

    @staticmethod
    def _fits(document):
        for fit in (document, *document.get("fits", [])):
            if (isinstance(fit, dict) and isinstance(fit.get("fingerprint"), dict)
                    and isinstance(fit.get("mapping"), dict)):
                yield fit

    @staticmethod
    def _key(fit):
        return fit_geometry(fit["fingerprint"]), fit["mapping"].get("calibration_id")

    def bind(self, fingerprint, mapping):
        self._selection = fit_geometry(fingerprint), mapping.get("calibration_id")

    def _selected(self, document):
        if self._selection is None:
            return document
        return next((fit for fit in self._fits(document) if self._key(fit) == self._selection), None)

    def load(self):
        """The selected saved fit, or the most recent trusted fit before selection."""
        fit = self._selected(self._document())
        if (fit and fit.get("suspect", False) is False and isinstance(fit.get("fingerprint"), dict)
                and isinstance(fit.get("mapping"), dict)):
            return fit["fingerprint"], fit["mapping"]

    def find(self, fingerprints, *, required=False):
        """Probe exact geometries without changing which fit owns corrections."""
        candidates = [fit_geometry(fp) for fp in fingerprints]
        fit = next((item for item in self._fits(self._document(required=required))
                    if fit_geometry(item["fingerprint"]) in candidates), None)
        if fit:
            return fit["fingerprint"], fit["mapping"], self._offset(fit), fit.get("suspect", False) is not False

    def select(self, fingerprints):
        """Select an exact geometry, including quarantined fits for independent rechecking only.
        Raises OSError when the file cannot be opened right now, which says nothing about its fits."""
        self._selection = ()
        saved = self.find(fingerprints, required=True)
        if saved:
            self.bind(*saved[:2])
        return saved

    def prefer(self, fingerprint, mapping, offset):
        """Promote the exact inspected fit without replacing its correction or scene."""
        document = self._document(writing=True)
        fits = self._records(document)
        for index, fit in enumerate(fits):
            if (fit["fingerprint"] == fingerprint and fit["mapping"] == mapping and
                    fit.get("suspect", False) is False and self._offset(fit) == offset):
                fits.insert(0, fits.pop(index))
                self._write_fits(document, fits)
                self.bind(fingerprint, mapping)
                return
        raise OSError("The saved screen fit has changed.")

    def _commit(self, document):
        document.update(version=self.VERSION, wearer=self.wearer)
        try:
            if len(json.dumps(document, indent=2, allow_nan=False).replace("\n", os.linesep)) + 2 > self.MAX_BYTES:
                raise OSError("Not enough room in this wearer profile")
        except (ValueError, RecursionError) as error:
            raise OSError("Cannot write invalid profile data") from error
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_json(self.path, document)

    def _write_fits(self, document, fits):
        for key in (*self.FIT_FIELDS, "fits"):
            document.pop(key, None)
        for index, fit in enumerate(fits):
            if fit.get("suspect", False) is False:
                document.update(fits.pop(index))
                break
        if fits:
            document["fits"] = fits
        self._commit(document)

    def _records(self, document):
        return [{key: fit[key] for key in self.FIT_FIELDS if key in fit} for fit in self._fits(document)]

    def quarantine(self, eyes):
        """A physical slip affects this pair across capture modes and layouts."""
        document = self._document(writing=True)
        fits = self._records(document)
        changed = False
        for fit in fits:
            saved = fit["fingerprint"].get("eyes")
            if isinstance(saved, dict) and all(saved.get(role) == eyes[role] for role in ("left_eye", "right_eye")):
                if not fit.get("suspect"):
                    fit["suspect"] = changed = True
        if changed:
            self._write_fits(document, fits)

    def save(self, fingerprint, mapping):
        """A new mapping is a new baseline, so its offset starts at zero."""
        fit = dict(fingerprint=fingerprint, mapping=mapping, offset=[0.0, 0.0])
        self._selection = self._key(fit)
        document = self._document(writing=True)
        others = [item for item in self._records(document) if self._key(item)[0] != self._selection[0]]
        self._write_fits(document, [fit, *others])

    def scene_reference(self, key):
        fit = self._selected(self._document())
        scene = fit.get("scene") if fit and not fit.get("suspect") else None
        if isinstance(scene, dict) and scene.get("key") == key:
            return scene.get("corners")

    def save_scene_reference(self, key, corners):
        document = self._document(writing=True)
        fit = self._selected(document)
        if fit and not fit.get("suspect") and fit.get("mapping", {}).get("calibration_id") == key["fit"]:
            fit["scene"] = {"key": key, "corners": corners}
            self._commit(document)

    def offset(self):
        """The saved "look at the pointer" correction, in the mapping's normalized frame."""
        return self._offset(self._selected(self._document()) or {})

    @classmethod
    def _offset(cls, fit):
        value = fit.get("offset")
        if (isinstance(value, list) and len(value) == 2 and
                all(type(item) in (int, float) and abs(item) <= 1 for item in value)
                and math.hypot(*value) <= cls.MAX_OFFSET):
            return float(value[0]), float(value[1])
        return 0.0, 0.0

    def save_offset(self, offset):
        dx, dy = (float(item) for item in offset)
        if not math.hypot(dx, dy) <= self.MAX_OFFSET:
            raise ValueError(f"An offset must be within {self.MAX_OFFSET} of the calibrated point")
        document = self._document(writing=True)
        fit = self._selected(document)
        if fit is None or fit.get("suspect"):
            raise OSError("The saved screen fit has changed")
        fit["offset"] = [dx, dy]
        self._commit(document)

    def metadata(self):
        """Name and timestamps kept beside the mapping (numbers and text only)."""
        document = self._document()
        return {key: document.get(key) for key in ("name", "created", "used", "eyes")}

    def update_metadata(self, **fields):
        allowed = {"name", "created", "used", "eyes"}
        if set(fields) - allowed:
            raise ValueError("Unknown wearer field")
        document = self._document(writing=True)
        document.update(fields)
        self._commit(document)

    def delete(self):
        self.path.unlink(missing_ok=True)


class Quarantines:
    """Marks saved fits as doubtful after the glasses moved. While the disk
    refuses, it keeps trying, so that a restart cannot trust those fits."""
    RETRY_SECONDS = 1

    def __init__(self, on_unsaved: Callable[[CalibrationStore, OSError], None]):
        self._on_unsaved = on_unsaved
        self._unsaved = {}
        self._next_try = 0.0

    @staticmethod
    def _key(store, eyes):
        return store.path, tuple(eyes["left_eye"]), tuple(eyes["right_eye"])

    def add(self, store: CalibrationStore, eyes: dict) -> bool:
        """Doubt every fit saved for these two eye cameras. False when that could not be written."""
        try:
            store.quarantine(eyes)
        except OSError as error:
            if not self._unsaved:
                self._next_try = time.monotonic() + self.RETRY_SECONDS
            self._unsaved[self._key(store, eyes)] = store, eyes
            self._on_unsaved(store, error)
            return False
        self._unsaved.pop(self._key(store, eyes), None)
        return True

    def settled(self, store: CalibrationStore, eyes: dict) -> bool:
        """True when no mark for these cameras is waiting, after one more try if one is."""
        return self._key(store, eyes) not in self._unsaved or self.add(store, eyes)

    def waiting_for(self, store: CalibrationStore) -> bool:
        return any(path == store.path for path, *_ in self._unsaved)

    def retry(self) -> None:
        self._next_try = time.monotonic() + self.RETRY_SECONDS
        for store, eyes in tuple(self._unsaved.values()):
            self.add(store, eyes)

    def retry_when_due(self) -> None:
        if self._unsaved and time.monotonic() >= self._next_try:
            self.retry()
