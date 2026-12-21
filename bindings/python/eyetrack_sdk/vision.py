"""Lazy native vision dependencies. Only the desktop entry points opt in to limits."""
import os
import threading

_lock = threading.Lock()
_worker_limit = None


def configure_workers():
    """Run at startup, before NumPy allocates a BLAS workspace per CPU."""
    global _worker_limit
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    available = getattr(os, "process_cpu_count", os.cpu_count)()
    _worker_limit = min(4, available or 1)


def opencv():
    """Set the process-wide OpenCV pool once, before any eye or scene work."""
    global _worker_limit
    with _lock:
        import cv2
        if _worker_limit is not None:
            if cv2.getNumThreads() > _worker_limit:
                cv2.setNumThreads(_worker_limit)
            _worker_limit = None
    return cv2
