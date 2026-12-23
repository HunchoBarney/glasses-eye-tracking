"""Capture each monitor of this PC to PNG with GDI (no extra dependencies).

Screenshots only (never camera imagery). Write them outside the repo and delete
them after the spike.
"""
import ctypes
import ctypes.wintypes as w
import sys
from pathlib import Path

import cv2
import numpy as np

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))


def monitors():
    found = []
    proto = ctypes.WINFUNCTYPE(ctypes.c_int, w.HMONITOR, w.HDC, ctypes.POINTER(w.RECT), w.LPARAM)

    def callback(handle, dc, rect, data):
        r = rect.contents
        found.append((r.left, r.top, r.right - r.left, r.bottom - r.top))
        return 1

    user32.EnumDisplayMonitors(None, None, proto(callback), 0)
    return found


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", w.DWORD), ("biWidth", w.LONG), ("biHeight", w.LONG),
                ("biPlanes", w.WORD), ("biBitCount", w.WORD), ("biCompression", w.DWORD),
                ("biSizeImage", w.DWORD), ("biXPelsPerMeter", w.LONG),
                ("biYPelsPerMeter", w.LONG), ("biClrUsed", w.DWORD), ("biClrImportant", w.DWORD)]


def grab(x, y, width, height):
    screen = user32.GetDC(None)
    memory = gdi32.CreateCompatibleDC(screen)
    bitmap = gdi32.CreateCompatibleBitmap(screen, width, height)
    gdi32.SelectObject(memory, bitmap)
    gdi32.BitBlt(memory, 0, 0, width, height, screen, x, y, 0x00CC0020 | 0x40000000)
    header = BITMAPINFOHEADER(ctypes.sizeof(BITMAPINFOHEADER), width, -height, 1, 32, 0, 0, 0, 0, 0, 0)
    buffer = ctypes.create_string_buffer(width * height * 4)
    gdi32.GetDIBits(memory, bitmap, 0, height, buffer, ctypes.byref(header), 0)
    gdi32.DeleteObject(bitmap)
    gdi32.DeleteDC(memory)
    user32.ReleaseDC(None, screen)
    return np.frombuffer(buffer, np.uint8).reshape(height, width, 4)[:, :, :3].copy()


if __name__ == "__main__":
    out = Path(sys.argv[1])
    tag = sys.argv[2] if len(sys.argv) > 2 else "a"
    out.mkdir(parents=True, exist_ok=True)
    for index, (x, y, width, height) in enumerate(monitors()):
        image = grab(x, y, width, height)
        cv2.imwrite(str(out / f"desktop_{tag}_mon{index}.png"), image)
        print(index, x, y, width, height, float(image.mean()))
