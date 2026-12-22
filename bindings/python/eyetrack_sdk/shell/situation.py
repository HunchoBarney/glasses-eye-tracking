"""Gathers what the tray's words depend on. status.py turns it into the words."""
from __future__ import annotations

from ..onboarding import EYE_ROLES
from ..status import Situation

MODE_LABEL = {"fast": "Fast", "detail": "Wide"}
# An eye is called weak only over a long view, so a glance or a blink never blames a camera.
SUPPORT_WINDOW_NS = 60_000_000_000
SUPPORT_NEEDED_NS = 30_000_000_000
WEAK_SUPPORT, GOOD_SUPPORT = 0.6, 0.8


class EyeSupport:
    """How often each pupil was found over the last minute."""

    def __init__(self):
        self._history = {role: [] for role in EYE_ROLES}

    def forget(self):
        for rows in self._history.values():
            rows.clear()

    def add(self, cameras, now_ns):
        for role, rows in self._history.items():
            support = (cameras.get(role) or {}).get("recent_pupil_support")
            if isinstance(support, (int, float)):
                rows.append((now_ns, support))
                while now_ns - rows[0][0] > SUPPORT_WINDOW_NS:
                    rows.pop(0)

    def weak_eye(self, now_ns) -> str | None:
        """The eye that is hard to see while the other one is fine."""
        right, left = (self._average(role, now_ns) for role in EYE_ROLES)
        if right is None or left is None:
            return None
        if right < WEAK_SUPPORT and left >= GOOD_SUPPORT:
            return "right_eye"
        if left < WEAK_SUPPORT and right >= GOOD_SUPPORT:
            return "left_eye"
        return None

    def _average(self, role, now_ns):
        rows = self._history[role]
        if not rows or now_ns - rows[0][0] < SUPPORT_NEEDED_NS:
            return None
        return sum(support for _, support in rows) / len(rows)


class SituationReader:
    def __init__(self, shell):
        self.shell = shell
        self.support = EyeSupport()
        self._lost_since = None

    def read(self, now_ns) -> Situation:
        shell, controller = self.shell, self.shell.controller
        dot, dot_state = controller.dot_status or {}, (controller.dot_status or {}).get("state")
        if dot_state != "lost":
            self._lost_since = None
        elif self._lost_since is None:
            self._lost_since = now_ns
        self.support.add(controller.state.get("cameras") or {}, now_ns)
        stage = (controller.state.get("calibration") or {}).get("stage")
        fault, movement, show_dot = controller.fault, shell.head_movement, shell.settings["show_dot"]
        mode = shell.offered_mode()
        return Situation(
            connection=controller.connection_state,
            fault=fault.code if fault else None,
            choose_wearer=shell.setup_needed and shell.settings["wearer"] == "" and bool(shell.wearer_list()),
            setup_needed=shell.setup_needed,
            paused=shell.paused,
            confirmed=controller.runtime is None or controller.runtime.assignment_confirmed,
            calibrating=stage in ("calibrate", "validate"),
            checking_fit=bool(shell.setup_window and shell.setup_window.checking),
            fit_suspect=controller.fit_suspect,
            other_mode=MODE_LABEL.get(mode) if mode != shell.eye_mode() else None,
            has_mapping=controller.has_mapping,
            coverage=shell.coverage(),
            dot_state=dot_state,
            dot_hidden=not show_dot,
            offscreen=bool(dot.get("edge")),
            lost_for_s=(now_ns - self._lost_since) / 1e9 if self._lost_since is not None else 0,
            can_point=shell.can_point() if show_dot else controller.gaze_pixel() is not None,
            one_eye=self._seen_eye() if dot_state == "one_eye" else None,
            weak_eye=self.support.weak_eye(now_ns),
            motion=movement.current() is not None,
            aligning=movement.alignment is not None,
            motion_problem=movement.problem(),
            shortcut_failures=shell.hotkey_failures())

    def _seen_eye(self) -> str | None:
        """The one eye with a pupil in its newest picture."""
        seen = [role for role, (_, point) in self.shell.observations().items() if point]
        return seen[0] if len(seen) == 1 else None
