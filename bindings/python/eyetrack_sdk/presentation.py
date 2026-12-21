"""Reference-marker presentation, independent of controls and camera capture.

All methods run on the desktop UI thread. Only this presenter acknowledges a
reference: receiving a browser status update never starts acquisition.
"""
from __future__ import annotations

import math
import threading


class ReferencePresenter:
    TRANSIT_SECONDS = 0.35

    def __init__(self, root, marker):
        self.root, self.marker = root, marker
        self.presented_token = None
        self.animation = None
        self.position = None
        self._unpainted_since = None
        self._owner = threading.get_ident()

    def _check_owner(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError("Reference presentation must run on its desktop UI thread")

    def clear(self):
        self._check_owner()
        self.marker.hide()
        self.presented_token = self.animation = self.position = None
        self._unpainted_since = None

    def show(self, target, collection, display, wall_now, acknowledge):
        self._check_owner()
        if target is None or display is None or collection["phase"] == "paused":
            self.marker.hide()
            self.animation = None
            self._unpainted_since = None
            return
        token, phase = collection["token"], collection["phase"]
        destination = display.point(target)
        if destination is None:
            self.marker.hide()
            self.animation = self.position = None
            return
        if destination != self.position:
            start = self.position or destination
            self.animation = (start, destination, wall_now)
            self.position = destination
        point, arriving = destination, False
        if self.animation:
            start, destination, began = self.animation
            fraction = min(1.0, max(0.0, (wall_now - began) / self.TRANSIT_SECONDS))
            arriving = fraction < 1 and start != destination
            eased = fraction * fraction * (3 - 2 * fraction)
            point = tuple(a + (b - a) * eased for a, b in zip(start, destination))
            if not arriving:
                self.animation = None
        settling = min(1.0, collection.get("remaining_ms", 0) / collection["settle_ms"])
        labels = {"presenting": "Look here", "settle": "Look here", "hold": "Press Space",
                  "capture": "Hold", "captured": "Captured", "waiting": "Waiting"}
        label = labels.get(phase, "Look here")
        if phase in ("countdown", "validation_intro"):
            count = max(1, math.ceil(collection["remaining_ms"] / 1000))
            label = f"Ready in {count}" if phase == "countdown" else f"Check in {count}"
        if arriving:
            label = "Follow"
        if collection.get("simulated"):
            label = "Test · " + label
        painted = self.marker.show(
            point, kind="confirmed" if phase == "captured" else "target",
            radius=14 + 12 * settling if phase == "settle" else 26 if arriving or phase in (
                "presenting", "countdown", "validation_intro") else 14,
            progress=collection.get("progress", 0) if phase in ("capture", "captured") else 0,
            label=label)
        if not arriving and painted is False:
            if self._unpainted_since is None:
                self._unpainted_since = wall_now
            if token == self.presented_token or wall_now - self._unpainted_since >= 3:
                raise RuntimeError("The screen fit dot could not be displayed.")
            return
        self._unpainted_since = None
        if not arriving and token != self.presented_token:
            self.presented_token = token
            self.root.after_idle(lambda t=token: acknowledge(t))
