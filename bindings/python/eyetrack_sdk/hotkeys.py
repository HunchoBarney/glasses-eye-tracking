"""Global shortcuts (RegisterHotKey) and start with Windows (the HKCU Run key).

The Win32 calls go through small injectable objects so the parsing,
bookkeeping and registry logic run in tests on any platform.
"""
from __future__ import annotations

import ctypes as ct
import re
import sys
from pathlib import Path
from typing import Any

MOD_ALT, MOD_CONTROL, MOD_SHIFT, MOD_WIN, MOD_NOREPEAT = 0x1, 0x2, 0x4, 0x8, 0x4000
WM_HOTKEY = 0x0312
_MODIFIERS = {"ctrl": MOD_CONTROL, "control": MOD_CONTROL, "alt": MOD_ALT, "shift": MOD_SHIFT, "win": MOD_WIN}
_KEYS = {"space": 0x20, "enter": 0x0D, "tab": 0x09, "esc": 0x1B, "escape": 0x1B,
         **{f"f{number}": 0x6F + number for number in range(1, 13)}}

DEFAULT_SHORTCUTS = {
    "fix_offset": "Ctrl+Alt+Space",
    "toggle_dot": "Ctrl+Alt+G",
    "jump_pointer": "Ctrl+Alt+J",
    "pause": "Ctrl+Alt+P",
}


def parse_shortcut(text: str) -> tuple[int, int]:
    """'Ctrl+Alt+J' -> (modifiers, virtual key). A shortcut needs at least one
    of Ctrl/Alt/Win and exactly one ordinary key."""
    parts = [part.strip().casefold() for part in str(text).split("+")]
    if len(parts) < 2 or any(not part for part in parts):
        raise ValueError(f"Not a shortcut: {text}")
    *modifier_names, key = parts
    modifiers = 0
    for name in modifier_names:
        if name not in _MODIFIERS:
            raise ValueError(f"Unknown modifier in {text}")
        modifiers |= _MODIFIERS[name]
    if not modifiers & (MOD_CONTROL | MOD_ALT | MOD_WIN):
        raise ValueError(f"{text} needs Ctrl, Alt or Win")
    if len(key) == 1 and key.isalnum():
        return modifiers, ord(key.upper())
    if key in _KEYS:
        return modifiers, _KEYS[key]
    raise ValueError(f"Unknown key in {text}")


class _User32:
    def __init__(self) -> None:
        from ctypes import wintypes as wt
        self.dll = ct.WinDLL("user32", use_last_error=True)
        self.dll.RegisterHotKey.argtypes = [wt.HWND, ct.c_int, wt.UINT, wt.UINT]
        self.dll.RegisterHotKey.restype = wt.BOOL
        self.dll.UnregisterHotKey.argtypes = [wt.HWND, ct.c_int]
        self.dll.UnregisterHotKey.restype = wt.BOOL

    def register(self, hwnd: int, identifier: int, modifiers: int, key: int) -> bool:
        return bool(self.dll.RegisterHotKey(hwnd, identifier, modifiers, key))

    def unregister(self, hwnd: int, identifier: int) -> bool:
        return bool(self.dll.UnregisterHotKey(hwnd, identifier))


class GlobalHotkeys:
    """Registers each action's shortcut on one window and maps WM_HOTKEY ids
    back to actions. A shortcut another app already owns is reported, not
    fatal: the rest still work."""
    FIRST_ID = 0x4710

    def __init__(self, user32: _User32 | None = None) -> None:
        self.user32 = user32 or (_User32() if sys.platform == "win32" else None)
        self.hwnd: int | None = None
        self.registered: dict[int, str] = {}
        self.failed: dict[str, str] = {}
        """Why a shortcut does not work, by action."""

    def register(self, hwnd: int, shortcuts: dict[str, str]) -> dict[str, str]:
        self.unregister_all()
        self.hwnd = hwnd
        for number, (action, text) in enumerate(shortcuts.items()):
            identifier = self.FIRST_ID + number
            try:
                modifiers, key = parse_shortcut(text)
            except ValueError as error:
                self.failed[action] = str(error)
                continue
            if self.user32 is None or not self.user32.register(hwnd, identifier, modifiers | MOD_NOREPEAT, key):
                self.failed[action] = f"{text} is used by another app"
                continue
            self.registered[identifier] = action
        return dict(self.failed)

    def unregister_all(self) -> None:
        for identifier in list(self.registered):
            if self.user32 is not None and self.hwnd is not None:
                self.user32.unregister(self.hwnd, identifier)
        self.registered.clear()
        self.failed.clear()

    def action(self, message: int, identifier: int) -> str | None:
        return self.registered.get(identifier) if message == WM_HOTKEY else None


RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
RUN_VALUE = "EyeTrack"


def command_works(command: str | None) -> bool:
    """Whether the files a saved start command names are still there, so Windows can run it.
    Only quoted full paths are checked, which is how EyeTrack writes them."""
    if not command:
        return False
    return all(path.exists() for path in map(Path, re.findall(r'"([^"]+)"', command)) if path.is_absolute())


class StartWithWindows:
    """One value under HKCU Run; nothing machine-wide, no admin rights."""

    def __init__(self, registry: Any = None) -> None:
        if registry is None and sys.platform == "win32":
            import winreg as registry
        self.registry = registry

    @property
    def available(self) -> bool:
        return self.registry is not None

    def command(self) -> str | None:
        if not self.available:
            return None
        try:
            with self.registry.OpenKey(self.registry.HKEY_CURRENT_USER, RUN_KEY) as key:
                value = self.registry.QueryValueEx(key, RUN_VALUE)[0]
        except OSError:
            return None
        return value if isinstance(value, str) else None

    def set(self, enabled: bool, command: str | None = None) -> None:
        if not self.available:
            raise OSError("Start with Windows is only available on Windows")
        with self.registry.CreateKeyEx(self.registry.HKEY_CURRENT_USER, RUN_KEY, 0,
                                       self.registry.KEY_SET_VALUE) as key:
            if enabled:
                if not command:
                    raise ValueError("A start command is required")
                self.registry.SetValueEx(key, RUN_VALUE, 0, self.registry.REG_SZ, command)
            else:
                try:
                    self.registry.DeleteValue(key, RUN_VALUE)
                except FileNotFoundError:
                    pass
