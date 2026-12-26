"""How large a monitor's picture is, from the record the monitor itself gives Windows (its EDID).

Windows and Qt also offer a size, but it can be rounded to 5 cm, or made up when the monitor gives none."""
from __future__ import annotations

import ctypes as ct
import sys
from typing import TYPE_CHECKING

from eyetrack_sdk.desktop import DisplayDevice

if TYPE_CHECKING:
    from eyetrack_sdk.desktop import Display

SizeMm = tuple[float, float]

INTERFACE_NAME = 1  # EDD_GET_DEVICE_INTERFACE_NAME, from winuser.h.
FIRST_TIMING = 54  # Where the EDID describes the monitor's own resolution, with the picture's size in mm.
# How much the EDID's two sizes may differ, and how far from square a pixel may be, before neither is believed.
SIZES_DIFFER, NOT_SQUARE = 0.1, 0.03


def edid_size(edid: bytes, pixels: tuple[int, int]) -> SizeMm | None:
    """The width and height in an EDID, or None when it gives none that can be right for a picture of these pixels."""
    if len(edid) < 128 or not any(edid[FIRST_TIMING:FIRST_TIMING + 2]):
        return None
    timing = edid[FIRST_TIMING:]
    width, height = timing[12] | (timing[14] & 0xF0) << 4, timing[13] | (timing[14] & 0x0F) << 8
    rounded = edid[21] * 10, edid[22] * 10
    if not all(rounded) or any(abs(mm - cm) > SIZES_DIFFER * cm for mm, cm in zip((width, height), rounded)):
        return None
    if (width > height) != (pixels[0] > pixels[1]):  # Windows shows the picture turned on its side.
        width, height = height, width
    if abs(width / pixels[0] * pixels[1] / height - 1) > NOT_SQUARE:
        return None
    return width, height


def monitor_size(display: Display) -> SizeMm | None:
    """None when Windows does not know, or when several monitors show the same picture."""
    if sys.platform != "win32":
        return None
    import winreg

    list_devices = ct.WinDLL("user32").EnumDisplayDevicesW
    list_devices.argtypes = [ct.c_wchar_p, ct.c_uint32, ct.POINTER(DisplayDevice), ct.c_uint32]
    names = []
    for index in range(2):
        device = DisplayDevice()
        device.size = ct.sizeof(device)
        if list_devices(display.identity, index, ct.byref(device), INTERFACE_NAME):
            names.append(device.id.split("#"))  # \\?\DISPLAY#GSM5B08#5&2b8e1f&0&UID256#{class}
    if len(names) != 1 or len(names[0]) != 4:
        return None
    _, model, instance, _ = names[0]
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, rf"SYSTEM\CurrentControlSet\Enum\DISPLAY\{model}\{instance}"
                            r"\Device Parameters") as key:
            edid, _ = winreg.QueryValueEx(key, "EDID")
    except OSError:
        return None
    return edid_size(edid, (display.width, display.height)) if isinstance(edid, bytes) else None
