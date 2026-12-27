"""Per-wearer screen mapping saved outside the repository. Numbers only, never images."""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, NotRequired, TypedDict

from .camera_profile import EYE_ROLES
from .camera_settings import write_json

if TYPE_CHECKING:
    from .fit_checks import FitMetrics


def app_data_dir() -> Path:
    if sys.platform == "win32" and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / "EyeTrack"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "EyeTrack"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "EyeTrack"


class Fingerprint(TypedDict):
    """What a saved fit depends on. It may only be used where all of this is the same."""
    eyes: dict[str, list[Any]]
    """For each eye, which camera sees it and how that is mounted."""
    eye_mode: str
    world: bool
    """Always false. The removed head-free mode saved true."""
    scope: NotRequired[str]
    """"main" for the main screen only. Without it, the fit covers all screens."""
    displays: list[dict[str, Any]]
    detector: NotRequired[str]
    """Only when it is not the default one."""


class FitMapping(TypedDict):
    """A fit in the wearer's file: what it was made from, and how well it did. The maps are made again
    from this. A file may hold anything, so only CalibrationSession.read turns it into a fit."""
    mode: str
    feature_mode: str
    world_mode: bool
    width: int
    height: int
    calibration_id: int
    training: list[list[float]]
    """For each dot: the right pupil's x and y, the left pupil's, and the dot's."""
    metrics: FitMetrics | None
    monitors: NotRequired[dict[str, str]]
    """The model of each screen's monitor. Older versions ignore it."""
    pictures: NotRequired[list[list[int]]]
    """The width and height of the right eye's upright picture, then of the left's. Only in a fit whose maps are
    bent. Older versions ignore it and use straight maps, which such a fit supports too."""


class SavedFit(NamedTuple):
    """One checked fit as it is kept on disk."""
    fingerprint: Fingerprint
    mapping: FitMapping
    offset: tuple[float, float]
    suspect: bool = False
    """The glasses may have moved since, so it may only be tested, not used."""

    @property
    def scope(self) -> str:
        return self.fingerprint.get("scope", "all")


def json_safe(value: object) -> object:
    """The same value as JSON can hold it. A number that is not finite becomes null."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def same_setup(saved: Fingerprint, saved_monitors: object, current: Fingerprint,
               monitors: dict[str, str]) -> bool:
    """Whether a fit saved for one setup may be used on the current one.

    Everything must match, except two things Windows changes by itself: the order it lists the
    screens in, and the name it gives one. A screen with another name is the same screen only when
    its place and size match and both monitors are known to be the same model. Without that it could
    be a monitor of another size with the same pixels, where the fit would be wrong.
    monitors: the model on each screen, by Windows' name for the screen."""
    ours, theirs = _by_place(saved), _by_place(current)
    return ({**saved, "displays": None} == {**current, "displays": None} and
            [place for place, _ in ours] == [place for place, _ in theirs] and
            all(old == new or _same_model(_model(saved_monitors, old), _model(monitors, new))
                for (_, old), (_, new) in zip(ours, theirs)))


def _by_place(fingerprint: Fingerprint) -> list[tuple[str, object]]:
    """Each screen's place and size as text, with Windows' name for it, in a fixed order."""
    displays = fingerprint.get("displays")
    screens = [display if isinstance(display, dict) else {"unreadable": display}
               for display in displays] if isinstance(displays, list) else []
    return sorted(((json.dumps({key: value for key, value in screen.items() if key != "identity"}, sort_keys=True),
                    screen.get("identity")) for screen in screens), key=lambda screen: (screen[0], str(screen[1])))


def _model(monitors: object, name: object) -> object:
    return monitors.get(name) if isinstance(monitors, dict) and isinstance(name, str) else None


def _same_model(first: object, second: object) -> bool:
    return isinstance(first, str) and first != "" and first == second


class CalibrationStore:
    """Checked fits for one wearer. Bind corrections to a particular fit, not the last write."""
    VERSION = 1
    MAX_OFFSET = 0.35
    MAX_BYTES = 1 << 20
    # The file is one object. The newest trusted fit's fields lie in it beside the wearer's name, where the
    # first versions look for them, and every other fit is an object of its own in the list "fits".
    # _fits reads that shape and _write_fits makes it.
    FIT_FIELDS = ("fingerprint", "mapping", "offset", "scene", "suspect")

    def __init__(self, root: str | Path | None = None, *, wearer: str = "default"):
        if not isinstance(wearer, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", wearer):
            raise ValueError("A wearer name uses 1-64 letters, digits, '-' or '_'")
        self.wearer = wearer
        self.path = Path(root or app_data_dir() / "wearers") / f"{wearer}.json"
        self._selection: tuple[Fingerprint, object] | tuple[()] | None = None
        """The fit in use: its setup and calibration ID. Empty when none was found, None before the first look."""

    def _document(self, *, writing: bool = False, required: bool = False) -> dict[str, Any]:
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
    def _fits(document: dict[str, Any]) -> Iterator[dict[str, Any]]:
        for fit in (document, *document.get("fits", [])):
            if (isinstance(fit, dict) and isinstance(fit.get("fingerprint"), dict)
                    and isinstance(fit.get("mapping"), dict)):
                yield fit

    def bind(self, fingerprint: Fingerprint, mapping: FitMapping) -> None:
        self._selection = fingerprint, mapping.get("calibration_id")

    def _selected(self, document: dict[str, Any]) -> dict[str, Any] | None:
        if self._selection is None:
            return document
        if not self._selection:
            return None
        fingerprint, calibration_id = self._selection
        return next((fit for fit in self._fits(document) if fit["mapping"].get("calibration_id") == calibration_id
                     and same_setup(fit["fingerprint"], None, fingerprint, {})), None)

    def load(self, *, required: bool = False) -> tuple[Fingerprint, FitMapping] | None:
        """The selected saved fit, or the most recent trusted fit before selection."""
        fit = self._selected(self._document(required=required))
        if (fit and fit.get("suspect", False) is False and isinstance(fit.get("fingerprint"), dict)
                and isinstance(fit.get("mapping"), dict)):
            return fit["fingerprint"], fit["mapping"]
        return None

    def find(self, fingerprints: Sequence[Fingerprint], monitors: dict[str, str] | None = None, *,
             required: bool = False) -> SavedFit | None:
        """The first saved fit for any of these setups, without changing which fit owns corrections."""
        fit = next((item for item in self._fits(self._document(required=required))
                    if any(same_setup(item["fingerprint"], item["mapping"].get("monitors"), fingerprint, monitors or {})
                           for fingerprint in fingerprints)), None)
        if fit:
            return self._read(fit)
        return None

    @classmethod
    def _read(cls, fit: dict[str, Any]) -> SavedFit:
        return SavedFit(fit["fingerprint"], fit["mapping"], cls._offset(fit), fit.get("suspect", False) is not False)

    def select(self, fingerprints: Sequence[Fingerprint], monitors: dict[str, str] | None = None) -> SavedFit | None:
        """Select the fit for this setup, including quarantined fits for independent rechecking only.
        Raises OSError when the file cannot be opened right now, which says nothing about its fits."""
        self._selection = ()
        saved = self.find(fingerprints, monitors, required=True)
        if saved:
            self.bind(saved.fingerprint, saved.mapping)
        return saved

    def prefer(self, wanted: SavedFit) -> None:
        """Put this very fit first, to be found first from now on. Which fit owns corrections stays the same."""
        document = self._document(writing=True)
        fits = self._records(document)
        for index, fit in enumerate(fits):
            if self._read(fit) == wanted:
                fits.insert(0, fits.pop(index))
                self._write_fits(document, fits)
                return
        raise OSError("The saved screen fit has changed.")

    def note_screens(self, fingerprint: Fingerprint, monitors: dict[str, str]) -> None:
        """Keep the selected fit's screen names and monitor models up to date, so that it is found
        again after the next change of name. The caller has checked that the fit is for this setup."""
        document = self._document(writing=True)
        fit = self._selected(document)
        if fit is None:
            return
        saved = fit["mapping"].get("monitors")
        saved = saved if isinstance(saved, dict) else {}
        screens = _by_place(fingerprint)
        if _by_place(fit["fingerprint"]) == screens and monitors.keys() <= saved.keys():
            return
        kept = {name: saved[name] for _, name in screens if name in saved}
        fit["fingerprint"], fit["mapping"] = fingerprint, {**fit["mapping"], "monitors": {**kept, **monitors}}
        self._commit(document)
        self.bind(fingerprint, fit["mapping"])

    def _commit(self, document: dict[str, Any]) -> None:
        document.update(version=self.VERSION, wearer=self.wearer)
        try:
            if len(json.dumps(document, indent=2, allow_nan=False).replace("\n", os.linesep)) + 2 > self.MAX_BYTES:
                raise OSError("Not enough room in this wearer profile")
        except (ValueError, RecursionError) as error:
            raise OSError("Cannot write invalid profile data") from error
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_json(self.path, document)

    def _write_fits(self, document: dict[str, Any], fits: list[dict[str, Any]]) -> None:
        for key in (*self.FIT_FIELDS, "fits"):
            document.pop(key, None)
        for index, fit in enumerate(fits):
            if fit.get("suspect", False) is False:
                document.update(fits.pop(index))
                break
        if fits:
            document["fits"] = fits
        self._commit(document)

    def _records(self, document: dict[str, Any]) -> list[dict[str, Any]]:
        return [{key: fit[key] for key in self.FIT_FIELDS if key in fit} for fit in self._fits(document)]

    def quarantine(self, eyes: dict[str, Any]) -> None:
        """A physical slip affects this pair across capture modes and layouts."""
        document = self._document(writing=True)
        fits = self._records(document)
        changed = False
        for fit in fits:
            saved = fit["fingerprint"].get("eyes")
            if isinstance(saved, dict) and all(saved.get(role) == eyes[role] for role in EYE_ROLES):
                if not fit.get("suspect"):
                    fit["suspect"] = changed = True
        if changed:
            self._write_fits(document, fits)

    def save(self, fingerprint: Fingerprint, mapping: FitMapping,
             offset: tuple[float, float] = (0.0, 0.0)) -> None:
        """Put a fit first, in place of the one for the same setup. A new fit has no offset yet."""
        fit = dict(fingerprint=fingerprint, mapping=json_safe(mapping), offset=list(offset))
        self.bind(fingerprint, mapping)
        document = self._document(writing=True)
        others = [item for item in self._records(document) if not same_setup(
            item["fingerprint"], item["mapping"].get("monitors"), fingerprint, mapping.get("monitors") or {})]
        self._write_fits(document, [fit, *others])

    def scene_reference(self, key: dict[str, Any]) -> list[Any] | None:
        fit = self._selected(self._document())
        scene = fit.get("scene") if fit and not fit.get("suspect") else None
        if isinstance(scene, dict) and scene.get("key") == key:
            return scene.get("corners")
        return None

    def save_scene_reference(self, key: dict[str, Any], corners: list[Any]) -> None:
        document = self._document(writing=True)
        fit = self._selected(document)
        if fit and not fit.get("suspect") and fit.get("mapping", {}).get("calibration_id") == key["fit"]:
            fit["scene"] = {"key": key, "corners": corners}
            self._commit(document)

    def offset(self) -> tuple[float, float]:
        """The saved "look at the pointer" correction, in the mapping's normalized frame."""
        return self._offset(self._selected(self._document()) or {})

    @classmethod
    def _offset(cls, fit: dict[str, Any]) -> tuple[float, float]:
        value = fit.get("offset")
        if (isinstance(value, list) and len(value) == 2 and
                all(type(item) in (int, float) and abs(item) <= 1 for item in value)
                and math.hypot(*value) <= cls.MAX_OFFSET):
            return float(value[0]), float(value[1])
        return 0.0, 0.0

    def save_offset(self, offset: tuple[float, float]) -> None:
        dx, dy = (float(item) for item in offset)
        if not math.hypot(dx, dy) <= self.MAX_OFFSET:
            raise ValueError(f"An offset must be within {self.MAX_OFFSET} of the calibrated point")
        document = self._document(writing=True)
        fit = self._selected(document)
        if fit is None or fit.get("suspect"):
            raise OSError("The saved screen fit has changed")
        fit["offset"] = [dx, dy]
        self._commit(document)

    def metadata(self, *, required: bool = False) -> dict[str, Any]:
        """Name and date of creation kept beside the mapping (numbers and text only)."""
        document = self._document(required=required)
        return {key: document.get(key) for key in ("name", "created", "eyes")}

    def update_metadata(self, **fields: object) -> None:
        allowed = {"name", "created", "eyes"}
        if set(fields) - allowed:
            raise ValueError("Unknown wearer field")
        document = self._document(writing=True)
        document.update(fields)
        self._commit(document)

    def delete(self) -> None:
        self.path.unlink(missing_ok=True)


class Quarantines:
    """Marks saved fits as doubtful after the glasses moved. While the disk
    refuses, it keeps trying, so that a restart cannot trust those fits."""
    RETRY_SECONDS = 1

    def __init__(self, on_unsaved: Callable[[CalibrationStore, OSError], None]):
        self._on_unsaved = on_unsaved
        self._unsaved: dict[tuple[object, ...], tuple[CalibrationStore, dict[str, Any]]] = {}
        self._next_try = 0.0

    @staticmethod
    def _key(store: CalibrationStore, eyes: dict[str, Any]) -> tuple[object, ...]:
        return store.path, tuple(eyes["left_eye"]), tuple(eyes["right_eye"])

    def add(self, store: CalibrationStore, eyes: dict[str, Any]) -> bool:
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

    def settled(self, store: CalibrationStore, eyes: dict[str, Any]) -> bool:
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
