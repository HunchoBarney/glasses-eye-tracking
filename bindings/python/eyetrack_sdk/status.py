"""What the tray says: one state, one line of detail and at most one fix.

Pure functions over plain values so every failure state can be tested
without widgets. Copy follows GLAS-11: sentence case, one sentence per
problem, and the fix that solves it moves to the top of the flyout.
"""
from __future__ import annotations

LOST_AMBER_S = 5.0
SIDE = {"right_eye": "Right", "left_eye": "Left"}


def tray_status(ctx):
    """ctx: plain values gathered by the shell (see TrayApp.status_context).
    Returns title, color (success, warning, danger, info, neutral), detail
    and an optional (action, label) fix."""
    def result(title, color, detail, action=None):
        return {"title": title, "color": color, "detail": detail,
                "action": action[0] if action else None, "action_label": action[1] if action else None}

    if ctx.get("setup_needed"):
        return result("Not set up", "info", "Connect the glasses to set up your dot",
                      ("setup", "Set up EyeTrack"))
    if ctx.get("paused"):
        return result("Paused", "neutral", "Resume from here or press Ctrl+Alt+P", ("resume", "Resume tracking"))
    connection = ctx.get("connection")
    if connection == "error":
        if ctx.get("no_cameras"):
            return result("Glasses not connected", "neutral",
                          "Plug in the glasses. EyeTrack connects by itself", ("reconnect", "Reconnect now"))
        if ctx.get("camera_busy"):
            return result("Eye camera in use", "warning",
                          "Another app is using an eye camera. Close it and EyeTrack reconnects",
                          ("reconnect", "Reconnect now"))
        return result("Eye cameras disconnected", "danger",
                      "Reconnecting on its own" if ctx.get("retrying") else "Check the cable, then reconnect",
                      ("reconnect", "Reconnect now"))
    if connection in ("starting", "stopping", "stopped"):
        return result("Connecting", "neutral", "Opening the eye cameras")
    if not ctx.get("confirmed", True):
        return result("Match your eyes", "info", "Open Match eyes to check the cameras with a wink",
                      ("match", "Match eyes"))
    if ctx.get("calibrating"):
        return result("Fitting to screen", "info", "Look at each dot until it fills. Esc stops")
    if not ctx.get("has_mapping"):
        return result("Fit to screen to see the dot", "info", "One saved fit for this wearer and display layout",
                      ("fit_screen", "Fit to screen"))
    if ctx.get("overlay_error"):
        return result("Dot unavailable", "danger", "Check your displays, then reconnect", ("reconnect", "Reconnect now"))
    dot = ctx.get("dot_state")
    if dot == "error":
        return result("Eye cameras disconnected", "danger", "Reconnecting on its own", ("reconnect", "Reconnect now"))
    if dot == "parked":
        return result("Glasses off", "neutral", "Tracking resumes when you put them on")
    if ctx.get("motion"):
        if ctx.get("motion_problem"):
            return result("Gaze on hold", "warning", ctx["motion_problem"], ("motion", "Cameras"))
        if dot == "tracking":
            return result("Head movement on", "info", "Main display only · Pointer actions off",
                          ("motion", "Cameras"))
    if dot == "lost" and ctx.get("lost_for_s", 0) >= LOST_AMBER_S:
        return result("Can't see your eyes", "warning", "The dot is holding its last position",
                      ("check_fit", "Check fit"))
    unavailable = ctx.get("can_point") is False
    if dot == "lost":
        return result("Gaze on hold" if unavailable else "Tracking", "warning",
                      "No current gaze · holding the last position")
    if dot == "blink":
        return result("Blink", "neutral" if unavailable else "success", "Holding the last position")
    if dot == "uncertain":
        return result("Eyes disagree", "warning" if unavailable else "success",
                      "The dot is an estimate, not a reliable pointer target")
    if unavailable:
        return result("Waiting for gaze", "neutral", "Pointer actions need a fresh gaze estimate")
    weak = ctx.get("weak_eye")
    if weak:
        return result(f"{SIDE[weak]} eye hard to see", "warning", "Tracking continues on the other eye",
                      ("check_fit", "Check fit"))
    accuracy = ctx.get("accuracy_deg")
    suffix = f" · accuracy about {accuracy:.1f}°" if accuracy else ""
    if ctx.get("dot_hidden"):
        return result("Tracking", "success", "Dot hidden · Ctrl+Alt+G shows it")
    if ctx.get("offscreen"):
        return result("Tracking", "success", "You are looking away from the screen")
    if dot == "one_eye" and ctx.get("one_eye"):
        seen = ctx["one_eye"]
        other = "right" if seen == "left_eye" else "left"
        return result("Tracking", "success", f"{SIDE[seen]} eye only, {other} eye hidden{suffix}")
    if dot == "one_eye":
        return result("Tracking", "success", "One eye only")
    if dot == "tracking":
        return result("Tracking", "success", f"Both eyes{suffix}")
    return result("Starting", "neutral", "Waiting for the first gaze estimate")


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
