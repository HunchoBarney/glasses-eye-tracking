"""What the tray says: one state, one line of detail and at most one fix.

Pure functions over plain values so every failure state can be tested
without widgets. Copy follows GLAS-11: sentence case, one sentence per
problem, and the fix that solves it moves to the top of the flyout.
"""
from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, replace
from typing import Literal

from .errors import FaultCode

# A loss this long gets its own message and a fix.
LOST_AMBER_S = 5.0
SIDE = {"right_eye": "Right", "left_eye": "Left"}


@dataclass(frozen=True)
class Situation:
    """Everything the tray's words depend on, gathered by shell.situation."""
    connection: str
    fault: FaultCode | None = None
    choose_wearer: bool = False
    setup_needed: bool = False
    paused: bool = False
    confirmed: bool = True
    calibrating: bool = False
    checking_fit: bool = False
    fit_suspect: bool = False
    other_mode: str | None = None
    """The camera mode the saved fit was made in, when it is not the current one."""
    has_mapping: bool = False
    coverage: str | None = None
    dot_state: str | None = None
    dot_hidden: bool = False
    offscreen: bool = False
    lost_for_s: float = 0
    can_point: bool = True
    one_eye: str | None = None
    weak_eye: str | None = None
    motion: bool = False
    aligning: bool = False
    motion_problem: str | None = None
    shortcut_failures: Collection[str] = ()


@dataclass(frozen=True)
class Status:
    title: str
    color: Literal["success", "warning", "danger", "info", "neutral"]
    detail: str
    action: str | None = None
    """The command that fixes it, for TrayApp.do."""
    action_label: str | None = None


RECONNECT = "reconnect", "Reconnect now"
CHECK_VIEWS = "check_fit", "Check eye views"
DISCONNECTED = Status("Eye cameras disconnected", "danger", "Reconnecting on its own", *RECONNECT)
# Camera faults with a known fix. Windows also reports a camera as busy when its USB
# port has no bandwidth left, so "another app" is only likely.
CAMERA_FAULTS = {
    FaultCode.CAMERA_MISSING: Status("Glasses not connected", "neutral",
                                     "Plug in the glasses. EyeTrack connects by itself", *RECONNECT),
    FaultCode.CAMERA_BUSY: Status("Eye camera in use", "warning",
                                  "Another app may be using an eye camera. Close it, or try another USB port",
                                  *RECONNECT),
    FaultCode.CAMERA_DENIED: Status("Camera access is off", "warning",
                                    "Turn on camera access for desktop apps in Windows settings. EyeTrack reconnects",
                                    *RECONNECT),
}


def tray_status(now: Situation) -> Status:
    """The first thing that stands between the wearer and a working dot, or how tracking is going."""
    status = _before_cameras(now) or _cameras(now) or _fit(now) or _head_movement(now) or _gaze(now)
    if status.title == "Tracking" and now.coverage:
        return replace(status, detail=f"{status.detail} · {now.coverage}")
    return status


def _before_cameras(now: Situation) -> Status | None:
    if now.choose_wearer:
        return Status("Who’s wearing the glasses?", "info", "Choose a saved wearer or add someone new.",
                      "wearers", "Choose wearer")
    if now.setup_needed:
        return Status("Not set up", "info", "Connect the glasses to set up your dot", "setup", "Set up EyeTrack")
    if now.paused:
        return Status("Paused", "neutral", "Resume to open the eye cameras.", "resume", "Resume tracking")
    return None


def _cameras(now: Situation) -> Status | None:
    if now.connection == "error":
        return CAMERA_FAULTS.get(now.fault, DISCONNECTED)
    if now.connection in ("starting", "stopping", "stopped"):
        return Status("Connecting", "neutral", "Opening the eye cameras")
    if not now.confirmed:
        return Status("Match your eyes", "info", "Choose the picture of your closed left eye.", "match", "Match eyes")
    return None


def _fit(now: Situation) -> Status | None:
    if now.calibrating:
        return Status("Checking your fit" if now.checking_fit else "Fitting to screen", "info",
                      "Look at each dot until it fills. Esc stops")
    if now.fit_suspect:
        return Status("Check your fit", "warning", "The glasses may have moved. Settle them, then check the dot.",
                      "fit_screen", "Check with dots")
    if now.other_mode:
        return Status("Camera mode changed", "warning",
                      f"Your saved dot uses {now.other_mode}. Switch back to try it.",
                      "restore_mode", f"Switch to {now.other_mode}")
    if not now.has_mapping:
        return Status("Fit to screen to see the dot", "info", "Follow the dots to set up this screen.",
                      "fit_screen", "Set up screen")
    if now.fault == FaultCode.DISPLAY_FAILED:
        return Status("Dot unavailable", "danger", "Check your displays, then reconnect", *RECONNECT)
    if now.dot_state == "error":
        return DISCONNECTED
    if now.dot_state == "parked":
        return Status("Glasses off", "neutral", "Tracking resumes when you put them on")
    return None


def _head_movement(now: Situation) -> Status | None:
    if not now.motion:
        return None
    if now.aligning:
        return Status("Checking screen", "info", "Follow the dot on the main screen. Esc cancels.")
    if now.motion_problem:
        return Status("Gaze on hold", "warning", now.motion_problem, "retry_motion", "Try again")
    if now.dot_state == "tracking":
        return Status("Head movement on", "info", "Main screen only · Pointer actions off")
    return None


def _gaze(now: Situation) -> Status:
    if now.dot_state == "lost":
        if now.lost_for_s >= LOST_AMBER_S:
            return Status("Can't see your eyes", "warning", "The dot is holding its last position", *CHECK_VIEWS)
        return Status("Tracking" if now.can_point else "Gaze on hold", "warning",
                      "No current gaze · holding the last position")
    if now.dot_state == "blink":
        return Status("Blink", "success" if now.can_point else "neutral", "Holding the last position")
    if now.dot_state == "uncertain":
        return Status("Eyes disagree", "success" if now.can_point else "warning",
                      "The dot is an estimate, not a reliable pointer target")
    if not now.can_point:
        return Status("Waiting for gaze", "neutral", "Look at the screen to use pointer actions.")
    if now.weak_eye:
        return Status(f"{SIDE[now.weak_eye]} eye hard to see", "warning", "Tracking continues on the other eye",
                      *CHECK_VIEWS)
    detail = _tracking_detail(now)
    if detail is None:
        return Status("Starting", "neutral", "Waiting for the first gaze estimate")
    return Status("Tracking", "success", detail)


def _tracking_detail(now: Situation) -> str | None:
    if now.dot_hidden:
        return ("Dot hidden · Use Show gaze dot below" if "toggle_dot" in now.shortcut_failures else
                "Dot hidden · Ctrl+Alt+G shows it")
    if now.offscreen:
        return "You are looking away from the screen"
    if now.dot_state == "one_eye":
        if now.one_eye is None:
            return "One eye only"
        hidden = "right" if now.one_eye == "left_eye" else "left"
        return f"{SIDE[now.one_eye]} eye only, {hidden} eye hidden"
    return "Both eyes" if now.dot_state == "tracking" else None


def eye_meters(cameras):
    """(label, fraction or None, color, value text) per eye, left first like the views."""
    rows = []
    for role in ("left_eye", "right_eye"):
        row = cameras.get(role) or {}
        support = row.get("recent_pupil_support")
        state = row.get("status_state")
        if not isinstance(support, (int, float)):
            rows.append((f"{SIDE[role]} eye", None, "neutral", "None"))
            continue
        color = "success" if state == "tracking" else "warning" if support > 0.05 else "danger"
        rows.append((f"{SIDE[role]} eye", float(support), color, f"{round(support * 100)}%"))
    return rows
