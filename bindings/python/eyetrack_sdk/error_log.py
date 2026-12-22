"""One small local error log, so a fault on this PC can be found afterwards.

Any module reports with ``logging.getLogger(__name__).warning(..., exc_info=True)``.
Never pass images, gaze points or a wearer's name to a logger. File paths and
camera IDs can arrive inside an exception, so they are removed here.
"""
from __future__ import annotations

import logging
import re
import sys
import threading
from pathlib import Path
from types import TracebackType

PACKAGE = __package__
FILE_NAME = "errors.log"
OLD_FILE_NAME = "errors.log.1"
MAX_BYTES = 256 * 1024  # In each of the two files.
# The app ticks 60 times a second. One broken place must not push the first
# error out of the log.
REPEAT_AFTER_S = 60.0

_QUOTED_PATH = re.compile(r"""(["'])(?:[A-Za-z]:[\\/]|\\\\|/)(?:(?!\1)[^\n])*\1""")
_BARE_PATH = re.compile(r"""(?<![\w"'])(?:[A-Za-z]:[\\/]|\\\\)[^\n]*""")
_CAMERA_ID = re.compile(r"(?:\\+[?.]\\+)?\busb[\\#]\S+", re.IGNORECASE)

logger = logging.getLogger(__name__)


def without_private_text(text: str) -> str:
    """Keep the names of our own source files; drop every other path and all camera IDs."""
    def source_name(match: re.Match[str]) -> str:
        name = re.split(r"[\\/]", match[0][1:-1])[-1]
        return name if name.endswith((".py", ".pyw")) else "<path>"

    return _BARE_PATH.sub("<path>", _QUOTED_PATH.sub(source_name, _CAMERA_ID.sub("<camera>", text)))


class _PrivateFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return without_private_text(super().format(record))


class _TwoSmallFiles(logging.FileHandler):
    """Start a new file when this one is full, and keep only the one before it.

    The standard RotatingFileHandler does the same, but it loads the network and
    pickle modules, which cost this app 1 MiB of memory for nothing.
    """

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._make_room(len(self.format(record).encode("utf-8")))
            super().emit(record)  # Opens the file first, which can fail too.
        except Exception:  # noqa: BLE001 - As RotatingFileHandler does: logging must never break the app.
            self.handleError(record)

    def _make_room(self, size: int) -> None:
        path = Path(self.baseFilename)
        if not path.exists() or path.stat().st_size + size < MAX_BYTES:
            return
        if self.stream:
            self.stream.close()
            self.stream = None  # The next write opens the new file.
        path.replace(path.with_name(OLD_FILE_NAME))


class _OncePerPlace(logging.Filter):
    """Let each failing line of code through once a minute."""

    def __init__(self) -> None:
        super().__init__()
        self._last_seen: dict[tuple[str, int], float] = {}

    def filter(self, record: logging.LogRecord) -> bool:
        place = self._place(record)
        previous = self._last_seen.get(place)
        if previous is not None and record.created - previous < REPEAT_AFTER_S:
            return False
        self._last_seen[place] = record.created
        return True

    @staticmethod
    def _place(record: logging.LogRecord) -> tuple[str, int]:
        trace = record.exc_info[2] if record.exc_info else None
        if trace is None:
            return record.pathname, record.lineno
        while trace.tb_next is not None:
            trace = trace.tb_next
        return trace.tb_frame.f_code.co_filename, trace.tb_lineno


def start_error_log(folder: Path) -> logging.Handler | None:
    """Send this package's warnings, errors and uncaught exceptions to folder.

    The app still runs when the folder cannot be written; there is only no log.
    """
    try:
        folder.mkdir(parents=True, exist_ok=True)
        handler = _TwoSmallFiles(folder / FILE_NAME, encoding="utf-8", delay=True)
    except OSError:
        return None
    handler.setLevel(logging.WARNING)
    handler.setFormatter(_PrivateFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler.addFilter(_OncePerPlace())
    logging.getLogger(PACKAGE).addHandler(handler)
    _log_uncaught_exceptions()
    return handler


def _log_uncaught_exceptions() -> None:
    """pythonw has no console, so without this an uncaught exception leaves no trace."""
    previous_hook, previous_thread_hook = sys.excepthook, threading.excepthook

    def uncaught(kind: type[BaseException], error: BaseException, trace: TracebackType | None) -> None:
        if issubclass(kind, Exception):
            logger.error("Uncaught exception", exc_info=(kind, error, trace))
        previous_hook(kind, error, trace)

    def uncaught_in_thread(args: threading.ExceptHookArgs) -> None:
        if args.exc_value is not None and issubclass(args.exc_type, Exception):
            name = args.thread.name if args.thread else "unknown"
            logger.error("Uncaught exception in thread %s", name,
                         exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
        previous_thread_hook(args)

    sys.excepthook, threading.excepthook = uncaught, uncaught_in_thread
