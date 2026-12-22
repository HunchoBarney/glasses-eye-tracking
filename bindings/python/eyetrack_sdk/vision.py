"""OpenCV, loaded on first use because eyes-only tracking never needs it.

The desktop app also limits how many threads the vision libraries start. A program
that only uses the SDK keeps its own settings.
"""
from __future__ import annotations

import os
import threading
from types import ModuleType

# On a 20-processor PC, four threads found the alignment codes as fast as twenty
# for a third of the processor time.
MAX_WORKERS = 4

_lock = threading.Lock()
_worker_limit: int | None = None  # Set until OpenCV has been loaded and limited.


def configure_workers() -> None:
    """Call at startup: OpenBLAS sets aside memory for every processor once NumPy loads."""
    global _worker_limit
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    available = getattr(os, "process_cpu_count", os.cpu_count)()  # Python 3.13 added process_cpu_count.
    _worker_limit = min(MAX_WORKERS, available or 1)


def opencv() -> ModuleType:
    """The cv2 module, with the limit applied the first time."""
    global _worker_limit
    with _lock:
        import cv2
        if _worker_limit is not None:
            if cv2.getNumThreads() > _worker_limit:
                cv2.setNumThreads(_worker_limit)
            _worker_limit = None
    return cv2
