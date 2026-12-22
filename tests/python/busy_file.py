"""A file that another program holds open, so that EyeTrack cannot read it."""
import sys
from contextlib import contextmanager


@contextmanager
def busy(path):
    """Until the end of the block, or until the function it gives is called."""
    release = _lock(path)
    try:
        yield release
    finally:
        release()


def _lock(path):
    if sys.platform != "win32":
        mode = path.stat().st_mode
        path.chmod(0)
        return lambda: path.chmod(mode)
    import _winapi
    handles = [_winapi.CreateFile(str(path), _winapi.GENERIC_READ, 0, 0, _winapi.OPEN_EXISTING, 0, 0)]

    def release():
        if handles:
            _winapi.CloseHandle(handles.pop())

    return release
