"""The notifications above the tray, and when a lost dot or camera is worth one."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from ..status import MODE_LABELS
from .tray import tray_place

if TYPE_CHECKING:
    from ..status import Situation, Status
    from .app import TrayApp

# How long the dot is on hold before a notice says so.
HOLD_NOTICE_S = 2
LOST_NOTICE_S = 10


class Notices:
    def __init__(self, shell: TrayApp) -> None:
        self.shell = shell
        self._action: str | None = None
        """The command on the first button of the notice shown last."""
        self._loss_told = False
        self._fault_told = False

    def notify(self, title: str, text: str = "", kind: str = "info", actions: Sequence[tuple[str, str]] = (),
               seconds: float = 4.0) -> None:
        self._action = actions[0][0] if actions else None
        _, screen = tray_place(self.shell.tray)
        self.shell.toast.notify(title, text, kind=kind, actions=actions, seconds=seconds, screen=screen)

    def dismiss(self, action: str) -> None:
        """Hide the notice whose first button is this action, once the problem is over."""
        if self._action == action:
            self.shell.toast.hide()
            self._action = None

    def clear(self) -> None:
        """Hide the current notice and let a later loss be announced again."""
        self.shell.toast.hide()
        self._loss_told = False

    def on_hold(self, detail: str) -> None:
        self._loss_told = True
        self.notify("Gaze on hold", detail, kind="warning",
                    actions=(("retry_motion", "Try again"), ("stop_motion", "Use eyes only")), seconds=10)

    def other_mode(self, mode: str) -> None:
        label = MODE_LABELS[mode]
        self.notify("Camera mode changed", f"Switch to {label} to use your saved fit.",
                    actions=(("restore_mode", f"Switch to {label}"),), seconds=8)

    def follow(self, now: Situation, status: Status) -> None:
        """Announce a problem once, and take the notice down when it is over."""
        if status.action != "restore_mode":
            self.dismiss("restore_mode")
        self._follow_gaze(now)
        self._follow_cameras(now, status)

    def _follow_gaze(self, now: Situation) -> None:
        lost, known = now.dot_state == "lost", now.motion or now.fit_suspect
        if now.motion_problem and now.lost_for_s >= HOLD_NOTICE_S and not self._loss_told:
            self.on_hold(now.motion_problem)
        elif lost and not known and now.lost_for_s >= LOST_NOTICE_S and not self._loss_told:
            self._loss_told = True
            self.notify("Can't see your eyes", "The dot is holding its last position. Check both eye views.",
                        kind="warning", actions=(("check_fit", "Check eye views"),), seconds=8)
        elif not lost:
            self._loss_told = False
            self.dismiss("check_fit")

    def _follow_cameras(self, now: Situation, status: Status) -> None:
        if now.connection == "connected":
            self._fault_told = False
        elif now.connection == "error" and not self._fault_told and not now.setup_needed:
            self._fault_told = True
            window = self.shell.setup_window
            if window is None or not window.isVisible():
                self.notify(status.title, status.detail, kind="danger",
                            actions=(("reconnect", "Reconnect now"), ("setup", "Check connection")), seconds=8)
