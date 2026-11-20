from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
from dataclasses import dataclass, replace

from . import Sdk, SdkError
from .samples import (
    ClockDomain, CoordinateSpace, GazeSample, GazeState, InvalidReason,
    ReplayEvent, SampleApi, SourceKind, Timestamp, VirtualSource,
)


@dataclass(frozen=True)
class DotState:
    status: str
    point: tuple[float, float] | None = None
    age_ns: int | None = None


class GazeDotModel:
    def __init__(self, api: SampleApi, *, source_kind: SourceKind = SourceKind.LIVE,
                 space_id: int = 1, max_age_ns: int = 100_000_000):
        self.api, self.source_kind = api, SourceKind(source_kind)
        if self.source_kind == SourceKind.UNKNOWN or not 0 < space_id < (1 << 64):
            raise ValueError("A source mode and an identified diagnostic surface are required")
        if type(max_age_ns) is not int or not 0 <= max_age_ns < (1 << 64):
            raise ValueError("Maximum sample age must fit uint64 nanoseconds")
        self.space_id, self.max_age_ns = space_id, max_age_ns
        self._lock = threading.Lock()
        self._latest = self._last_valid = None
        self._error = False

    @property
    def last_valid_sample(self) -> GazeSample | None:
        with self._lock:
            return self._last_valid

    def clear(self) -> None:
        with self._lock:
            self._latest = self._last_valid = None
            self._error = False

    def submit(self, sample: GazeSample) -> None:
        with self._lock:
            self._latest, self._error = None, False
            try:
                if not isinstance(sample, GazeSample):
                    raise TypeError("Expected a typed gaze sample")
                self.api.validate_sample(sample)
            except (TypeError, ValueError, SdkError):
                self._error = True
                return
            self._latest = sample
            if sample.valid:
                self._last_valid = sample

    def render(self, now: Timestamp) -> DotState:
        with self._lock:
            sample, error = self._latest, self._error
        if error:
            return DotState("CONTRACT_ERROR")
        try:
            result = self.api.evaluate(sample, now, self.max_age_ns)
        except (TypeError, ValueError, SdkError):
            return DotState("CONTRACT_ERROR")
        if result.state != GazeState.VALID:
            status = result.state.name
            if result.state == GazeState.INVALID and sample is not None:
                status += f": {sample.invalid_reason.name}"
            return DotState(status, age_ns=result.age_ns)
        if sample.source_kind != self.source_kind:
            return DotState("SOURCE_MISMATCH", age_ns=result.age_ns)
        if sample.coordinate_space != CoordinateSpace.SURFACE_NORMALIZED or sample.space_id != self.space_id:
            return DotState("UNMAPPED_SPACE", age_ns=result.age_ns)
        if not (0 <= sample.x <= 1 and 0 <= sample.y <= 1):
            return DotState("OUTSIDE_SURFACE", age_ns=result.age_ns)
        return DotState(f"VALID: {sample.estimate_kind.name}", (sample.x, sample.y), result.age_ns)


def demo_events() -> list[ReplayEvent]:
    events = []
    for index in range(300):
        if 200 <= index < 225:
            continue
        ns = index * 20_000_000
        phase_x, phase_y = index % 160, (index + 30) % 120
        value = GazeSample(
            1, index, Timestamp(ns, 1, ClockDomain.REPLAY, True),
            valid=True, invalid_reason=InvalidReason.NONE,
            x=0.1 + 0.8 * min(phase_x, 160 - phase_x) / 80,
            y=0.15 + 0.7 * min(phase_y, 120 - phase_y) / 60,
            coordinate_space=CoordinateSpace.SURFACE_NORMALIZED, space_id=1, eye_mask=3,
        )
        if 110 <= index < 130:
            value = replace(value, valid=False, x=math.nan, y=math.nan,
                            invalid_reason=InvalidReason.BLINK)
        if 250 <= index < 260:
            value = replace(value, x=1.1)
        events.append(ReplayEvent(ns, value))
    return events


def headless_check(api: SampleApi, simulate: bool) -> dict:
    mode = SourceKind.SIMULATED if simulate else SourceKind.LIVE
    model = GazeDotModel(api, source_kind=mode)
    counts = {}
    if simulate:
        with VirtualSource(api, demo_events(), source_kind=mode) as source:
            for position in range(0, 6_500_000_000, 20_000_000):
                value = source.poll(position, latest=True)
                if value is not None:
                    model.submit(value)
                state = model.render(Timestamp(position, source.clock_id, ClockDomain.REPLAY, True))
                counts[state.status] = counts.get(state.status, 0) + 1
    else:
        state = model.render(Timestamp(time.monotonic_ns(), 1, ClockDomain.HOST_MONOTONIC, True))
        counts[state.status] = 1
    return {"source_mode": mode.name, "cameras_opened": False, "live_gaze_implemented": False,
            "status_counts": counts}


class GazeDotWindow:
    def __init__(self, api: SampleApi, *, simulate: bool = False, fullscreen: bool = False,
                 max_age_ns: int = 100_000_000, auto_close_seconds: float | None = None,
                 now_provider=None):
        try:
            import tkinter as tk
        except ImportError as error:
            raise RuntimeError("The graphical diagnostic requires Python with Tk; --headless does not.") from error
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            raise RuntimeError("A working Tk graphical session is required; use --headless for tests.") from error
        self.root.title("EyeTrack SDK - Gaze Diagnostic")
        self.root.geometry("960x680")
        self.root.minsize(480, 360)
        self.root.configure(background="#181c1a")
        self.root.attributes("-fullscreen", fullscreen)
        self.root.bind("<Escape>", lambda _: self.root.destroy())
        self.root.bind("<KeyPress-q>", lambda _: self.root.destroy())
        self.root.bind("<F11>", self._toggle_fullscreen)
        mode = SourceKind.SIMULATED if simulate else SourceKind.LIVE
        self.model = GazeDotModel(api, source_kind=mode, max_age_ns=max_age_ns)
        self._now_provider = now_provider or (
            lambda: Timestamp(time.monotonic_ns(), 1, ClockDomain.HOST_MONOTONIC, True))
        self.source = VirtualSource(api, demo_events(), source_kind=mode) if simulate else None
        self._started_ns = time.monotonic_ns()
        banner = ("SIMULATED - NOT EYE TRACKING" if simulate else
                  "NO GAZE PROVIDER ATTACHED - use the EyeTrack tray app (eyetrack_sdk.shell) for camera input")
        tk.Label(self.root, text=banner, background="#343024" if simulate else "#27332d",
                 foreground="#ffe4a6" if simulate else "#d1ded5",
                 font=("TkDefaultFont", 12, "bold"), pady=14, wraplength=850).pack(fill="x")
        self.canvas = tk.Canvas(self.root, background="#181c1a", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.status = tk.Label(self.root, text="NO_DATA", background="#181c1a",
                               foreground="#d1ded5", font=("TkDefaultFont", 11), pady=10)
        self.status.pack(fill="x")
        footer = ("Demo exercises timing and loss handling; it does not measure your gaze accuracy."
                  if simulate else "This sample-only diagnostic does not open cameras. Use the separate live calibration diagnostic.")
        tk.Label(self.root, text=footer + "  F11: fullscreen  Esc/Q: close",
                 background="#181c1a", foreground="#a2ada5", pady=10, wraplength=850).pack(fill="x")
        self._targets = [
            (self.canvas.create_oval(0, 0, 0, 0, outline="#6f7f73", width=1),
             self.canvas.create_text(0, 0, text=str(index + 1), fill="#a2ada5"),
             x, y)
            for index, (x, y) in enumerate((x, y) for y in (0.15, 0.5, 0.85) for x in (0.15, 0.5, 0.85))
        ]
        self._dot = self.canvas.create_oval(0, 0, 0, 0, fill="#b0ef8a", outline="", state="hidden")
        self.canvas.bind("<Configure>", self._layout)
        if auto_close_seconds is not None:
            self.root.after(max(1, int(auto_close_seconds * 1000)), self.root.destroy)
        self.root.after(0, self._tick)

    def _toggle_fullscreen(self, _):
        self.root.attributes("-fullscreen", not self.root.attributes("-fullscreen"))

    def _layout(self, _=None):
        width, height = max(1, self.canvas.winfo_width() - 1), max(1, self.canvas.winfo_height() - 1)
        for ring, label, x, y in self._targets:
            px, py = x * width, y * height
            self.canvas.coords(ring, px - 13, py - 13, px + 13, py + 13)
            self.canvas.coords(label, px, py)

    def _tick(self):
        now_ns = time.monotonic_ns()
        if self.source is not None:
            position = now_ns - self._started_ns
            if position >= 6_500_000_000:
                self.source.reset(self.source.clock_id + 1)
                self.model.clear()
                self._started_ns, position = now_ns, 0
            value = self.source.poll(position, latest=True)
            if value is not None:
                self.model.submit(value)
            now = Timestamp(position, self.source.clock_id, ClockDomain.REPLAY, True)
        else:
            now = self._now_provider()
        state = self.model.render(now)
        self.canvas.itemconfigure(self._dot, state="hidden")
        if state.point is not None:
            width, height = max(1, self.canvas.winfo_width() - 1), max(1, self.canvas.winfo_height() - 1)
            x, y = state.point[0] * width, state.point[1] * height
            self.canvas.coords(self._dot, x - 7, y - 7, x + 7, y + 7)
            self.canvas.itemconfigure(self._dot, state="normal")
        age = "unknown" if state.age_ns is None else f"{state.age_ns / 1_000_000:.1f} ms"
        skipped = self.source.skipped if self.source is not None else 0
        self.status.configure(text=f"{state.status} | input age: {age} | consumer samples skipped: {skipped}")
        self.root.after(16, self._tick)

    def run(self) -> None:
        try:
            self.root.mainloop()
        finally:
            if self.source is not None:
                self.source.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Sample-only gaze test surface; camera tracking is the tray app, eyetrack_sdk.shell.")
    parser.add_argument("--library", default=os.environ.get("EYETRACK_LIBRARY"))
    parser.add_argument("--simulate", action="store_true", help="Use explicitly labelled synthetic gaze, not your eyes")
    parser.add_argument("--headless", action="store_true", help="Exercise the model without Tk or a display")
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--max-age-ms", type=float, default=100)
    parser.add_argument("--auto-close-seconds", type=float)
    args = parser.parse_args()
    if not args.library:
        parser.error("--library or EYETRACK_LIBRARY is required")
    if not math.isfinite(args.max_age_ms) or not 0 <= args.max_age_ms <= 5000:
        parser.error("--max-age-ms must be finite and between 0 and 5000")
    if args.auto_close_seconds is not None and (
        not math.isfinite(args.auto_close_seconds) or not 0 < args.auto_close_seconds <= 86400
    ):
        parser.error("--auto-close-seconds must be finite and between 0 and 86400")
    try:
        api = SampleApi(Sdk(args.library))
        if args.headless:
            print(json.dumps(headless_check(api, args.simulate), indent=2))
        else:
            GazeDotWindow(api, simulate=args.simulate, fullscreen=args.fullscreen,
                          max_age_ns=int(args.max_age_ms * 1_000_000),
                          auto_close_seconds=args.auto_close_seconds).run()
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Gaze diagnostic failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
