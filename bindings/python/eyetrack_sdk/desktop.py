"""Small desktop markers. No full-desktop window, capture, mouse hooks, or input injection."""
from __future__ import annotations

import ctypes as ct
import math
import sys
import time
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Display:
    identity: str
    left: int
    top: int
    width: int
    height: int
    primary: bool = False

    def __post_init__(self):
        if (not self.identity or any(type(v) is not int for v in (
            self.left, self.top, self.width, self.height
        )) or self.width < 1 or self.height < 1):
            raise ValueError("A display needs an identity and positive pixel dimensions")

    def point(self, normalized):
        x, y = normalized
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y)):
            return None
        return (self.left + round(x * (self.width - 1)),
                self.top + round(y * (self.height - 1)))

    def contains(self, point):
        x, y = point
        return (self.left <= x < self.left + self.width and
                self.top <= y < self.top + self.height)


def desktop_point(displays, normalized):
    """Preview-only placement across a virtual desktop; do not clamp into display gaps."""
    if not displays:
        return None
    left, top = min(d.left for d in displays), min(d.top for d in displays)
    right = max(d.left + d.width for d in displays)
    bottom = max(d.top + d.height for d in displays)
    point = Display("virtual", left, top, right - left, bottom - top).point(normalized)
    return point if point is not None and any(d.contains(point) for d in displays) else None


def desktop_targets(displays, local_targets, *, minimum=3):
    """Cover every connected display with evenly spaced local targets mapped to
    virtual-desktop-normalized coordinates. Each display gets at least
    ``minimum`` targets (the affine fit needs three), so per-display coverage is
    never diluted on multi-monitor rigs. Single-display rigs keep the local
    list unchanged. Targets sit inside a display by construction, so they can
    never present into a monitor gap."""
    if len(displays) <= 1:
        return tuple(local_targets)
    per_display = max(minimum, -(-len(local_targets) // len(displays)))
    if per_display == 1:
        indices = [0]
    else:
        indices = [round(index * (len(local_targets) - 1) / (per_display - 1))
                   for index in range(per_display)]
    left, top = min(d.left for d in displays), min(d.top for d in displays)
    width = max(d.left + d.width for d in displays) - left - 1
    height = max(d.top + d.height for d in displays) - top - 1
    forwards = [lambda point, d=display: (
        (d.left + point[0] * (d.width - 1) - left) / width,
        (d.top + point[1] * (d.height - 1) - top) / height) for display in displays]
    result = []
    for index in indices:
        for forward in forwards:
            target = forward(local_targets[index])
            if desktop_point(displays, target) is not None:
                result.append(target)
    return tuple(result)


def display_to_desktop(displays, display, normalized):
    """A point in one display's normalized frame, possibly outside [0,1] on the
    same plane, -> virtual desktop pixel. Monitor gaps still return None."""
    if not displays or display is None or normalized is None:
        return None
    x, y = normalized
    if not all(math.isfinite(value) for value in (x, y)):
        return None
    left = min(d.left for d in displays)
    top = min(d.top for d in displays)
    width = max(d.left + d.width for d in displays) - left - 1
    height = max(d.top + d.height for d in displays) - top - 1
    if width < 1 or height < 1:
        return None
    return desktop_point(displays, (
        (display.left + x * (display.width - 1) - left) / width,
        (display.top + y * (display.height - 1) - top) / height))


def desktop_estimate_point(displays, normalized):
    """An unclamped estimate is expressed on the primary display's normalized
    range; values beyond [0,1] reach neighbouring displays and gaps hide."""
    if not displays or normalized is None:
        return None
    reference = next((d for d in displays if d.primary), displays[0])
    x, y = normalized
    if not all(math.isfinite(value) for value in (x, y)):
        return None
    point = (reference.left + x * (reference.width - 1),
             reference.top + y * (reference.height - 1))
    return (round(point[0]), round(point[1])) if any(d.contains(point) for d in displays) else None


def configure_dpi():
    """Process-local DPI awareness, before Tk creates a window. No system settings changed."""
    if sys.platform != "win32":
        return
    user32 = _windows()
    try:
        function = user32.SetProcessDpiAwarenessContext
        function.argtypes, function.restype = [ct.c_void_p], ct.c_bool
        function(ct.c_void_p(-4))  # PER_MONITOR_AWARE_V2
    except AttributeError:
        user32.SetProcessDPIAware()


@lru_cache(maxsize=1)
def _windows():
    from ctypes import wintypes as wt

    user32 = ct.WinDLL("user32", use_last_error=True)
    user32.GetAncestor.argtypes, user32.GetAncestor.restype = [wt.HWND, wt.UINT], wt.HWND
    user32.SetWindowPos.argtypes = [
        wt.HWND, wt.HWND, ct.c_int, ct.c_int, ct.c_int, ct.c_int, wt.UINT]
    user32.SetWindowPos.restype = wt.BOOL
    get_long = user32.GetWindowLongPtrW if ct.sizeof(ct.c_void_p) == 8 else user32.GetWindowLongW
    set_long = user32.SetWindowLongPtrW if ct.sizeof(ct.c_void_p) == 8 else user32.SetWindowLongW
    get_long.argtypes, get_long.restype = [wt.HWND, ct.c_int], ct.c_ssize_t
    set_long.argtypes, set_long.restype = [wt.HWND, ct.c_int, ct.c_ssize_t], ct.c_ssize_t
    user32.get_style, user32.set_style = get_long, set_long
    return user32


def displays(root):
    if sys.platform != "win32":
        # Portable console fallback. No unverified all-display claim on macOS.
        return (Display("primary", 0, 0, root.winfo_screenwidth(),
                        root.winfo_screenheight(), True),)
    from ctypes import wintypes as wt

    class MonitorInfo(ct.Structure):
        _fields_ = [("size", wt.DWORD), ("monitor", wt.RECT), ("work", wt.RECT),
                    ("flags", wt.DWORD), ("device", wt.WCHAR * 32)]

    user32 = _windows()
    callback_type = ct.WINFUNCTYPE(wt.BOOL, ct.c_void_p, wt.HDC, ct.POINTER(wt.RECT), wt.LPARAM)
    user32.GetMonitorInfoW.argtypes = [ct.c_void_p, ct.POINTER(MonitorInfo)]
    user32.GetMonitorInfoW.restype = wt.BOOL
    user32.EnumDisplayMonitors.argtypes = [wt.HDC, ct.c_void_p, callback_type, wt.LPARAM]
    user32.EnumDisplayMonitors.restype = wt.BOOL
    result, failed = [], []

    @callback_type
    def visit(handle, _dc, _rect, _data):
        info = MonitorInfo()
        info.size = ct.sizeof(info)
        if not user32.GetMonitorInfoW(handle, ct.byref(info)):
            failed.append(ct.get_last_error())
            return False
        rect = info.monitor
        result.append(Display(info.device, rect.left, rect.top,
                              rect.right - rect.left, rect.bottom - rect.top,
                              bool(info.flags & 1)))
        return True

    if not user32.EnumDisplayMonitors(None, None, visit, 0) or failed or not result:
        raise OSError("Could not enumerate desktop displays")
    return tuple(sorted(result, key=lambda d: (not d.primary, d.left, d.top, d.identity)))


def place_window(window, left, top, width, height, *, marker=False, show=True):
    """Absolute desktop coordinates, including negative origins on secondary monitors."""
    if sys.platform == "win32":
        window.update_idletasks()
        user32 = _windows()
        handle = user32.GetAncestor(window.winfo_id(), 2)  # GA_ROOT, not Tk's child canvas.
        flags = 0x0010 | (0x0040 if show else 0)  # NOACTIVATE | SHOWWINDOW
        if not marker:
            flags |= 0x0004  # NOZORDER: normal controls stay normal windows.
        if not user32.SetWindowPos(handle, ct.c_void_p(-1) if marker else None,
                                  left, top, width, height, flags):
            raise OSError(ct.get_last_error(), "Could not position the diagnostic window")
    else:
        window.geometry(f"{width}x{height}{left:+d}{top:+d}")


class DesktopMarker:
    """A small transparent, non-activating, click-through dot or reference marker."""

    SIZE = 88
    KEY = "#ff00fe"

    def __init__(self, root, *, size=SIZE):
        if sys.platform != "win32":
            raise RuntimeError("Desktop overlay is not available on this platform yet.")
        if type(size) is not int or not 88 <= size <= 160:
            raise ValueError("Marker size must be an integer from 88 to 160 pixels")
        import tkinter as tk

        self.size = size
        self.origin = size // 2
        self.window = tk.Toplevel(root)
        self.window.withdraw()
        self.window.title("EyeTrack SDK - Desktop marker")
        try:
            self.window.overrideredirect(True)
            self.window.configure(background=self.KEY)
            self.window.attributes("-transparentcolor", self.KEY)
            self.window.attributes("-topmost", True)
            self.canvas = tk.Canvas(self.window, width=size, height=size,
                                    background=self.KEY, highlightthickness=0, borderwidth=0)
            self.canvas.pack()
            self.window.update_idletasks()
            user32 = _windows()
            handle = user32.GetAncestor(self.window.winfo_id(), 2)
            style = user32.get_style(handle, -20)  # GWL_EXSTYLE
            # LAYERED, TRANSPARENT, TOOLWINDOW, NOACTIVATE. Must succeed before showing.
            ct.set_last_error(0)
            user32.set_style(handle, -20, style | 0x00080000 | 0x20 | 0x80 | 0x08000000)
            if ct.get_last_error():
                raise OSError(ct.get_last_error(), "Could not make overlay click-through")
            self.ring = self.canvas.create_oval(0, 0, 0, 0, width=2)
            center = self.origin
            self.center = self.canvas.create_oval(center - 5, center - 5, center + 5, center + 5, outline="")
            self.progress = self.canvas.create_arc(0, 0, 0, 0, start=90, extent=0,
                                                   style="arc", width=3)
            label_height = 30 if size >= 120 else 18
            self.label_bg = self.canvas.create_rectangle(
                6, size - label_height - 2, size - 6, size - 2, fill="#17221e", outline="", state="hidden")
            self.label = self.canvas.create_text(
                center, size - label_height / 2 - 2, text="",
                font=("Segoe UI", 10 if size >= 120 else 8, "bold"), justify="center")
            self.visible = False
            self.position = None
            self.last_style = None
        except BaseException:
            self.window.destroy()
            raise

    def show(self, point, *, kind="gaze", radius=12, progress=0.0, label=""):
        if point is None:
            self.hide()
            return
        if not self.visible:
            self.window.deiconify()
        if point != self.position or not self.visible:
            place_window(self.window, round(point[0]) - self.origin, round(point[1]) - self.origin,
                         self.size, self.size, marker=True)
            self.position = point
        self.visible = True
        style = (kind, round(radius, 1), round(progress, 2), label)
        if style == self.last_style:
            return
        self.last_style = style
        color = "#f1f5f3" if kind == "target" else "#e7ad68" if kind == "motion" else "#9ae3c0"
        center = self.origin
        self.canvas.coords(self.ring, center - radius, center - radius, center + radius, center + radius)
        self.canvas.itemconfigure(self.ring, outline=color, fill="#17221e")
        self.canvas.itemconfigure(self.center, fill=color)
        self.canvas.coords(self.progress, center - radius - 3, center - radius - 3,
                           center + radius + 3, center + radius + 3)
        self.canvas.itemconfigure(self.progress, outline="#9ae3c0", extent=-360 * progress)
        self.canvas.itemconfigure(self.label, text=label, fill=color)
        self.canvas.itemconfigure(self.label_bg, state="normal" if label else "hidden")

    def hide(self):
        if self.visible:
            self.window.withdraw()
            self.visible = False

    def close(self):
        self.window.destroy()


class CornerFiducials:
    """Four click-through bullseye windows pinned to a display's corner anchors.

    The world camera locates the screen in its image through these markers,
    which makes the calibrated gaze map survive free head movement."""

    SIZE = 160

    @staticmethod
    def core_dark(clock=time.monotonic):
        """Deterministic blink phase shared with the world worker."""
        from .world_gaze import blink_core_dark
        return blink_core_dark(clock())

    def __init__(self, root, *, size=SIZE):
        if sys.platform != "win32":
            raise RuntimeError("Desktop overlay is not available on this platform yet.")
        if type(size) is not int or not 80 <= size <= 200:
            raise ValueError("Fiducial size must be an integer from 80 to 200 pixels")
        import tkinter as tk
        from .world_gaze import fiducial_anchors

        self.size, self.display, self.visible, self.anchors = size, None, False, fiducial_anchors()
        self.windows, self.cores, self._blink_job = [], [], None
        try:
            for _ in range(4):
                window = tk.Toplevel(root)
                window.withdraw()
                window.title("EyeTrack SDK - Screen fiducial")
                window.overrideredirect(True)
                window.configure(background=DesktopMarker.KEY)
                window.attributes("-transparentcolor", DesktopMarker.KEY)
                window.attributes("-topmost", True)
                canvas = tk.Canvas(window, width=size, height=size,
                                   background=DesktopMarker.KEY, highlightthickness=0, borderwidth=0)
                canvas.pack()
                center = size // 2
                ring, inner = size // 2 - 8, size // 5
                canvas.create_oval(center - ring, center - ring, center + ring, center + ring,
                                   fill="#f5f5f5", outline="")
                core = canvas.create_oval(center - inner, center - inner,
                                          center + inner, center + inner,
                                          fill="#101010", outline="")
                self.cores.append((canvas, core))
                window.update_idletasks()
                user32 = _windows()
                handle = user32.GetAncestor(window.winfo_id(), 2)
                style = user32.get_style(handle, -20)
                ct.set_last_error(0)
                user32.set_style(handle, -20, style | 0x00080000 | 0x20 | 0x80 | 0x08000000)
                if ct.get_last_error():
                    raise OSError(ct.get_last_error(), "Could not make overlay click-through")
                self.windows.append(window)
        except BaseException:
            self.close()
            raise
        self._tick_blink()

    def _tick_blink(self):
        """Repaint the cores for the current shared blink phase (~60 ms poll)."""
        if not self.windows:
            return
        fill = "#101010" if self.core_dark() else "#f5f5f5"
        for canvas, core in self.cores:
            canvas.itemconfigure(core, fill=fill)
        first = self.windows[0]
        self._blink_job = first.after(60, self._tick_blink)

    def show(self, display):
        if display is None:
            self.hide()
            return
        self.display = display
        for window, (nx, ny) in zip(self.windows, self.anchors):
            cx = display.left + round(nx * (display.width - 1))
            cy = display.top + round(ny * (display.height - 1))
            place_window(window, cx - self.size // 2, cy - self.size // 2,
                         self.size, self.size, marker=True)
            window.deiconify()
        self.visible = True

    def hide(self):
        for window in self.windows:
            window.withdraw()
        self.visible = False

    def close(self):
        if self._blink_job is not None and self.windows:
            try:
                self.windows[0].after_cancel(self._blink_job)
            except Exception:
                pass
            self._blink_job = None
        for window in self.windows:
            window.destroy()
        self.windows, self.cores = [], []
        self.visible = False
