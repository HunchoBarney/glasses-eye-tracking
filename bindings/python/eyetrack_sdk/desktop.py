"""Where the displays are, and how normalized gaze maps onto their pixels."""
from __future__ import annotations

import ctypes as ct
import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

Point = tuple[float, float]
Pixel = tuple[int, int]


@dataclass(frozen=True)
class Display:
    identity: str
    """The name Windows gives the screen. It can change without anything else changing."""
    left: int
    top: int
    width: int
    height: int
    primary: bool = False
    monitor: str = field(default="", compare=False)
    """The make and model on it, or empty when unknown. Windows can fail to say for a
    moment, so this alone never makes two layouts different."""

    def __post_init__(self) -> None:
        if (not self.identity or any(type(v) is not int for v in (
            self.left, self.top, self.width, self.height
        )) or self.width < 1 or self.height < 1):
            raise ValueError("A display needs an identity and positive pixel dimensions")

    def point(self, normalized: Point) -> Pixel | None:
        x, y = normalized
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y)):
            return None
        return (self.left + round(x * (self.width - 1)),
                self.top + round(y * (self.height - 1)))

    def contains(self, point: Point) -> bool:
        x, y = point
        return (self.left <= x < self.left + self.width and
                self.top <= y < self.top + self.height)


def desktop_frame(displays: Sequence[Display]) -> Display:
    """The rectangle around the displays, with any gaps between them."""
    return Display("virtual", *_bounds(displays))


def desktop_point(displays: Sequence[Display], normalized: Point) -> Pixel | None:
    """Preview-only placement across a virtual desktop; do not clamp into display gaps."""
    if not displays:
        return None
    point = desktop_frame(displays).point(normalized)
    return point if point is not None and any(d.contains(point) for d in displays) else None


def desktop_targets(displays: Sequence[Display], local_targets: Sequence[Point], *,
                    minimum: int = 3) -> tuple[Point, ...]:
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
    for forward in forwards:
        for index in indices:
            target = forward(local_targets[index])
            if desktop_point(displays, target) is not None:
                result.append(target)
    return tuple(result)


def _bounds(displays: Sequence[Display]) -> tuple[int, int, int, int]:
    left, top = min(d.left for d in displays), min(d.top for d in displays)
    return (left, top, max(d.left + d.width for d in displays) - left,
            max(d.top + d.height for d in displays) - top)


def virtual_pixel(displays: Sequence[Display], normalized: Point | None) -> Point | None:
    """Unclamped desktop pixel of a virtual-desktop-normalized point."""
    if not displays or normalized is None or not all(math.isfinite(v) for v in normalized):
        return None
    left, top, width, height = _bounds(displays)
    return left + normalized[0] * (width - 1), top + normalized[1] * (height - 1)


def display_pixel(display: Display | None, normalized: Point | None) -> Point | None:
    """Unclamped desktop pixel of a point in one display's normalized frame."""
    if display is None or normalized is None or not all(math.isfinite(v) for v in normalized):
        return None
    return (display.left + normalized[0] * (display.width - 1),
            display.top + normalized[1] * (display.height - 1))


def virtual_normalized(displays: Sequence[Display], pixel: Point | None) -> Point | None:
    """Inverse of virtual_pixel: a desktop pixel in virtual-desktop-normalized units."""
    if not displays or pixel is None or not all(math.isfinite(v) for v in pixel):
        return None
    left, top, width, height = _bounds(displays)
    return ((pixel[0] - left) / max(1, width - 1), (pixel[1] - top) / max(1, height - 1))


def display_normalized(display: Display | None, pixel: Point | None) -> Point | None:
    """Inverse of display_pixel."""
    if display is None or pixel is None or not all(math.isfinite(v) for v in pixel):
        return None
    return ((pixel[0] - display.left) / max(1, display.width - 1),
            (pixel[1] - display.top) / max(1, display.height - 1))


def clamp_to_displays(displays: Sequence[Display], point: Point | None, *,
                      inset: int = 0) -> tuple[Pixel, float | None, float] | None:
    """The nearest pixel on any display, at least ``inset`` pixels inside its
    edges, and the outward direction (radians, y down) when the point lies
    off every display, plus its distance from the nearest display: off-screen
    gaze and monitor gaps keep a visible dot."""
    if not displays or point is None or not all(math.isfinite(value) for value in point):
        return None
    x, y = point

    def distance(display: Display) -> float:
        return math.hypot(x - min(max(x, display.left), display.left + display.width - 1),
                          y - min(max(y, display.top), display.top + display.height - 1))

    display = min(displays, key=lambda d: (not d.contains(point), distance(d)))
    outside = distance(display)
    margin_x = min(inset, (display.width - 1) // 2)
    margin_y = min(inset, (display.height - 1) // 2)
    cx = min(max(x, display.left + margin_x), display.left + display.width - 1 - margin_x)
    cy = min(max(y, display.top + margin_y), display.top + display.height - 1 - margin_y)
    edge = None if display.contains(point) else math.atan2(y - cy, x - cx)
    return (round(cx), round(cy)), edge, outside


class _DisplayDevice(ct.Structure):
    _fields_ = [("size", ct.c_uint32), ("name", ct.c_wchar * 32), ("description", ct.c_wchar * 128),
                ("flags", ct.c_uint32), ("id", ct.c_wchar * 128), ("key", ct.c_wchar * 128)]


_MONITOR_ACTIVE = 1
_UNKNOWN_MONITOR = "Default_Monitor"


def monitor_model(display: str, enumerate_devices: Callable[..., int]) -> str:
    """The make and model of the monitor behind a Windows screen name, such as "GSM5B08".
    Mirrored monitors share one name and are listed together. Empty when Windows does not know."""
    models = []
    for index in itertools.count():
        device = _DisplayDevice()
        device.size = ct.sizeof(device)
        if not enumerate_devices(display, index, ct.byref(device), 0):
            break
        if device.flags & _MONITOR_ACTIVE:
            parts = device.id.split("\\")  # MONITOR\GSM5B08\{class}\0002
            models.append(parts[1] if len(parts) > 1 else "")
    return "" if "" in models or _UNKNOWN_MONITOR in models else "+".join(sorted(models))


def win32_displays() -> tuple[Display, ...]:
    """Every connected display in physical pixels, the primary one first."""
    from ctypes import wintypes as wt

    class MonitorInfo(ct.Structure):
        _fields_ = [("size", wt.DWORD), ("monitor", wt.RECT), ("work", wt.RECT),
                    ("flags", wt.DWORD), ("device", wt.WCHAR * 32)]

    user32 = ct.WinDLL("user32", use_last_error=True)
    callback_type = ct.WINFUNCTYPE(wt.BOOL, ct.c_void_p, wt.HDC, ct.POINTER(wt.RECT), wt.LPARAM)
    user32.GetMonitorInfoW.argtypes = [ct.c_void_p, ct.POINTER(MonitorInfo)]
    user32.GetMonitorInfoW.restype = wt.BOOL
    user32.EnumDisplayMonitors.argtypes = [wt.HDC, ct.c_void_p, callback_type, wt.LPARAM]
    user32.EnumDisplayMonitors.restype = wt.BOOL
    user32.EnumDisplayDevicesW.argtypes = [wt.LPCWSTR, wt.DWORD, ct.POINTER(_DisplayDevice), wt.DWORD]
    user32.EnumDisplayDevicesW.restype = wt.BOOL
    result, failed = [], []

    @callback_type
    def visit(handle: int, _dc: int, _rect: object, _data: int) -> bool:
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
    known = [replace(display, monitor=monitor_model(display.identity, user32.EnumDisplayDevicesW))
             for display in result]
    return tuple(sorted(known, key=lambda d: (not d.primary, d.left, d.top, d.identity)))
