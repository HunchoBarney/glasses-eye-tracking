"""Hands Windows' global shortcut messages to the app."""
from __future__ import annotations

from collections.abc import Callable
from ctypes import wintypes as wt
from typing import TYPE_CHECKING

from PySide6.QtCore import QAbstractNativeEventFilter, QTimer
from PySide6.QtWidgets import QWidget

from ..hotkeys import DEFAULT_SHORTCUTS, WM_HOTKEY

if TYPE_CHECKING:
    from PySide6.QtCore import QByteArray
    from PySide6.QtWidgets import QApplication

    from ..hotkeys import GlobalHotkeys


class Shortcuts(QAbstractNativeEventFilter):
    def __init__(self, hotkeys: GlobalHotkeys, pressed: Callable[[str], None]) -> None:
        super().__init__()
        self.hotkeys, self.pressed = hotkeys, pressed
        self._window: QWidget | None = None

    def listen(self, qt_app: QApplication) -> None:
        self._window = QWidget()
        qt_app.installNativeEventFilter(self)

    def register(self, *, jump_pointer: bool) -> None:
        """Claim the shortcuts again. Does nothing in a session that does not listen."""
        if self._window is not None:
            self.hotkeys.register(int(self._window.winId()), {
                action: keys for action, keys in DEFAULT_SHORTCUTS.items()
                if action != "jump_pointer" or jump_pointer})

    def nativeEventFilter(self, event_type: QByteArray | bytes | bytearray | memoryview,
                          message: int) -> tuple[bool, int]:
        # PySide's types leave out that bytes() takes a QByteArray.
        if bytes(event_type) != b"windows_generic_MSG":  # type: ignore[arg-type]
            return False, 0
        msg = wt.MSG.from_address(int(message))
        action = self.hotkeys.action(msg.message, int(msg.wParam)) if msg.message == WM_HOTKEY else None
        if action is None:
            return False, 0
        QTimer.singleShot(0, lambda: self.pressed(action))
        return True, 0
