"""Where a pixel lands when its image is turned, worked out without the SDK."""
from eyetrack_sdk import Orientation


def turned_point(width, height, orientation, x, y):
    right, bottom = width - 1 - x, height - 1 - y
    return {
        Orientation.IDENTITY: (x, y), Orientation.ROTATE_90_CW: (bottom, x),
        Orientation.ROTATE_180: (right, bottom), Orientation.ROTATE_270_CW: (y, right),
        Orientation.MIRROR_HORIZONTAL: (right, y), Orientation.MIRROR_VERTICAL: (x, bottom),
    }[orientation]
