"""Wearers and app preferences, saved in the user's app-data folder.

Each wearer is one file under wearers/ holding their name, screen mapping,
pointer offset and eye fingerprints: numbers and text only, never images.
Preferences that belong to the PC (dot look, shortcuts, start with Windows,
who is wearing the glasses now) live in settings.json beside them.
"""
from __future__ import annotations

import re
import shutil
import tempfile
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .calibration_store import CalibrationStore, app_data_dir
from .camera_settings import read_json, write_json


def _slug(name: str) -> str:
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_name.lower()).strip("-")[:40] or "wearer"


class Wearer:
    def __init__(self, store: CalibrationStore) -> None:
        self.store, self.id = store, store.wearer
        self.read()

    def read(self, *, required: bool = False) -> None:
        """Read the name and whether there is a fit. A file that cannot be opened right now looks empty,
        or raises OSError when required."""
        meta = self.store.metadata(required=required)
        self.name: str = meta["name"] if isinstance(meta["name"], str) else self.id.capitalize()
        self.created = meta["created"] if isinstance(meta["created"], str) else ""
        self.has_mapping = self.store.load(required=required) is not None


class WearerStore:
    NAME_LIMIT = 40

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root or app_data_dir() / "wearers")

    def store(self, wearer_id: str) -> CalibrationStore:
        return CalibrationStore(self.root, wearer=wearer_id)

    def list(self) -> list[Wearer]:
        if not self.root.is_dir():
            return []
        wearers = [Wearer(self.store(path.stem)) for path in sorted(self.root.glob("*.json"))
                   if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", path.stem)]
        return sorted(wearers, key=lambda wearer: (wearer.created, wearer.name.casefold()))

    def get(self, wearer_id: str) -> Wearer | None:
        if not isinstance(wearer_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", wearer_id):
            return None
        store = self.store(wearer_id)
        return Wearer(store) if store.path.is_file() else None

    def chosen(self, wearer_id: str | None) -> Wearer | None:
        """This person, or the only one saved when nobody was ever selected."""
        if wearer_id and (wearer := self.get(wearer_id)):
            return wearer
        listed = self.list() if wearer_id is None else []
        return listed[0] if len(listed) == 1 else None

    @classmethod
    def clean_name(cls, name: str) -> str:
        name = " ".join(str(name or "").split())
        if not name:
            raise ValueError("Enter a name so the setup can be saved")
        if len(name) > cls.NAME_LIMIT:
            raise ValueError(f"Use at most {cls.NAME_LIMIT} characters")
        return name

    def find(self, name: str) -> Wearer | None:
        """The person with this name. Raises OSError when it may be someone whose file cannot be opened right now."""
        name = unicodedata.normalize("NFKC", self.clean_name(name)).casefold()
        busy: OSError | None = None
        for wearer in self.list():
            try:
                wearer.read(required=True)
            except OSError as error:
                busy = error
            else:
                if unicodedata.normalize("NFKC", wearer.name).casefold() == name:
                    return wearer
        if busy is not None:
            raise OSError("Can’t check the saved names yet. Another app may be using them. Try again.") from busy
        return None

    def create(self, name: str) -> Wearer:
        """A new wearer, or the existing one with the same name."""
        name = self.clean_name(name)
        existing = self.find(name)
        if existing is not None:
            return existing
        return self._create(name, self.root)

    def _create(self, name: str, folder: str | Path) -> Wearer:
        base = _slug(name)
        wearer_id, number = base, 2
        while self.store(wearer_id).path.exists():
            wearer_id, number = f"{base}-{number}", number + 1
        store = CalibrationStore(folder, wearer=wearer_id)
        store.update_metadata(name=name, created=datetime.now(UTC).isoformat(timespec="seconds"))
        return Wearer(store)

    def clear_drafts(self) -> None:
        """Remove what is left of people who were being added when EyeTrack crashed. A draft in use, also by
        another copy of the app, holds a file open, and Windows does not rename a folder with an open file."""
        for folder in sorted(self.root.glob("tmp*")):
            if folder.is_dir():  # Someone may be called Tmp.
                try:
                    shutil.rmtree(folder.rename(folder.with_name(folder.name + "-")))
                except OSError:
                    pass  # In use, or removed at a later start.

    def delete(self, wearer_id: str) -> None:
        wearer = self.get(wearer_id)
        if wearer is None:
            raise ValueError("That wearer is no longer saved on this PC")
        wearer.store.delete()


class WearerDraft:
    """Keep a new person's setup outside the list until it passes and is saved."""

    def __init__(self, wearers: WearerStore, name: str) -> None:
        wearers.root.mkdir(parents=True, exist_ok=True)
        self.folder = tempfile.TemporaryDirectory(dir=wearers.root)
        self._in_use = tempfile.NamedTemporaryFile(dir=self.folder.name)  # Tells clear_drafts to leave this folder.
        self.wearer = wearers._create(wearers.clean_name(name), self.folder.name)
        self.destination = wearers.store(self.wearer.id).path

    def commit(self, settings: AppSettings) -> None:
        store = self.wearer.store
        if not store.load():
            raise OSError("No saved screen fit")
        if self.destination.exists():
            raise FileExistsError("Wearer already exists")
        store.path.rename(self.destination)
        try:
            settings.set(wearer=self.wearer.id)
        except OSError:
            self.destination.rename(store.path)
            raise
        store.path = self.destination

    def close(self) -> None:
        self._in_use.close()
        self.folder.cleanup()


DEFAULT_SETTINGS: dict[str, Any] = {
    "version": 1,
    "wearer": None,
    "appearance": "dark",
    "show_dot": True,
    "dot_style": "ring",
    "dot_size": "medium",
    "dot_opacity": "medium",
    "motion": "balanced",
    "jump_pointer": True,
    "hide_from_capture": True,
    "start_at_login": True,
    "login_applied": False,
}

CHOICES: dict[str, tuple[str, ...]] = {
    "appearance": ("dark", "light", "system"),
    "dot_style": ("ring", "solid"),
    "dot_size": ("small", "medium", "large"),
    "dot_opacity": ("low", "medium", "high"),
    "motion": ("steady", "balanced", "responsive"),
}


class AppSettings:
    """Raises OSError while the file cannot be opened, because the next change would save the defaults over it."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path or app_data_dir() / "settings.json")
        self.values = dict(DEFAULT_SETTINGS)
        saved = read_json(self.path)
        if isinstance(saved, dict) and saved.get("version") == 1:
            for key, default in DEFAULT_SETTINGS.items():
                value = saved.get(key, default)
                if key in CHOICES and value not in CHOICES[key]:
                    value = default
                elif key == "wearer" and not (value is None or isinstance(value, str)):
                    value = None
                elif key != "wearer" and type(value) is not type(default):
                    value = default
                self.values[key] = value

    def __getitem__(self, key: str) -> Any:
        return self.values[key]

    def set(self, **changes: Any) -> None:
        for key, value in changes.items():
            if key not in DEFAULT_SETTINGS or key == "version":
                raise KeyError(key)
            if key in CHOICES and value not in CHOICES[key]:
                raise ValueError(f"Unknown {key}")
        values = {**self.values, **changes}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_json(self.path, values)
        self.values = values
