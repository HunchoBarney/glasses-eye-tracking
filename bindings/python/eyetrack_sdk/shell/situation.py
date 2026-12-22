"""Gathers what the tray's words depend on. status.py turns it into the words."""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from typing import TYPE_CHECKING

from ..app_state import CameraRow
from ..camera_settings import EYE_ROLES
from ..status import MODE_LABELS, Situation

if TYPE_CHECKING:
    from .app import TrayApp

# An eye is called weak only over a long view, so a glance or a blink never blames a camera.
SUPPORT_WINDOW_NS = 60_000_000_000
SUPPORT_NEEDED_NS = 30_000_000_000
WEAK_SUPPORT, GOOD_SUPPORT = 0.6, 0.8


class EyeSupport:
    """How often each pupil was found over the last minute."""

    def __init__(self) -> None:
        self._history: dict[str, deque[tuple[int, float]]] = {role: deque() for role in EYE_ROLES}

    def forget(self) -> None:
        for rows in self._history.values():
            rows.clear()

    def add(self, cameras: Mapping[str, CameraRow], now_ns: int) -> None:
        for role, row in cameras.items():
            rows, support = self._history[role], row["recent_pupil_support"]
            if support is not None:
                rows.append((now_ns, support))
                while now_ns - rows[0][0] > SUPPORT_WINDOW_NS:
                    rows.popleft()

    def weak_eye(self, now_ns: int) -> str | None:
        """The eye that is hard to see while the other one is fine."""
        right, left = (self._average(role, now_ns) for role in EYE_ROLES)
        if right is None or left is None:
            return None
        if right < WEAK_SUPPORT and left >= GOOD_SUPPORT:
            return "right_eye"
        if left < WEAK_SUPPORT and right >= GOOD_SUPPORT:
            return "left_eye"
        return None

    def _average(self, role: str, now_ns: int) -> float | None:
        rows = self._history[role]
        if not rows or now_ns - rows[0][0] < SUPPORT_NEEDED_NS:
            return None
        return sum(support for _, support in rows) / len(rows)


class SituationReader:
    def __init__(self, shell: TrayApp) -> None:
        self.shell = shell
        self.support = EyeSupport()
        self._lost_since: int | None = None

    def read(self, now_ns: int) -> Situation:
        shell, controller = self.shell, self.shell.controller
        dot = controller.dot_status
        dot_state = dot["state"] if dot else None
        if dot_state != "lost":
            self._lost_since = None
        elif self._lost_since is None:
            self._lost_since = now_ns
        self.support.add(controller.state["cameras"], now_ns)
        fault, movement, show_dot = controller.fault, shell.head_movement, shell.settings["show_dot"]
        mode = shell.camera_mode.offered()
        return Situation(
            connection=controller.connection_state,
            fault=fault.code if fault else None,
            choose_wearer=shell.setup_needed and shell.wearers.must_choose(),
            setup_needed=shell.setup_needed,
            paused=shell.paused,
            confirmed=controller.runtime is None or controller.runtime.assignment_confirmed,
            calibrating=controller.state["calibration"]["stage"] in ("calibrate", "validate"),
            checking_fit=bool(shell.setup_window and shell.setup_window.flow.checking),
            fit_suspect=controller.fit_suspect,
            other_mode=MODE_LABELS[mode] if mode else None,
            has_mapping=controller.has_mapping,
            coverage=shell.screen_fit.coverage(),
            dot_state=dot_state,
            dot_hidden=not show_dot,
            offscreen=dot is not None and dot["edge"],
            lost_for_s=(now_ns - self._lost_since) / 1e9 if self._lost_since is not None else 0,
            can_point=shell.can_point() if show_dot else controller.gaze_pixel() is not None,
            one_eye=self._seen_eye() if dot_state == "one_eye" else None,
            weak_eye=self.support.weak_eye(now_ns),
            motion=movement.current() is not None,
            aligning=movement.alignment is not None,
            motion_problem=movement.problem(),
            shortcut_failures=tuple(shell.hotkeys.failed))

    def _seen_eye(self) -> str | None:
        """The one eye with a pupil in its newest picture."""
        seen = [role for role, (_, point) in self.shell.setup.observations().items() if point]
        return seen[0] if len(seen) == 1 else None
