"""Eye cameras that exist only in memory, for the threads and the frame loop of TrackingRuntime."""
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

from eyetrack_sdk import CameraConfig, Orientation, PixelFormat
from eyetrack_sdk.experimental import EyeFeature
from eyetrack_sdk.pupil_tracking import PupilTrackingResult
from eyetrack_sdk.samples import CameraRole, SourceKind

PROFILE = (CameraConfig("right_eye", "test-right", Orientation.IDENTITY),
           CameraConfig("left_eye", "test-left", Orientation.ROTATE_180))
RIGHT, LEFT = CameraRole.RIGHT_EYE, CameraRole.LEFT_EYE
PUPIL = EyeFeature(True, 200, 120, 15, 12, 0.8, 0, 0.8, 0.2)
REGION = (80, 30, 240, 180)


class IdleCamera:
    """A camera that is open but sends no image. It fails when told to."""

    def __init__(self, role, width, height, reading, failure):
        self.role, self.info = role, SimpleNamespace(width=width, height=height)
        self.reading, self.failure = reading, failure
        self.owner, self.readers, self.active_reads = threading.get_ident(), set(), 0
        self.closed_safely = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed_safely = self.active_reads == 0 and threading.get_ident() == self.owner

    def stats(self):
        return SimpleNamespace(received_frames=0, sdk_skipped_frames=0)

    def read(self, timeout_ms=0):
        self.readers.add(threading.get_ident())
        self.active_reads += 1
        self.reading.set()
        try:
            if self.failure is not None:
                raise self.failure
            threading.Event().wait(timeout_ms / 1000)
        finally:
            self.active_reads -= 1


class IdleCameras:
    """Stands in for CameraCapture and remembers every camera it opened."""

    def __init__(self, failures=None):
        self.opened, self.failures = [], failures or {}
        self.reading = {RIGHT: threading.Event(), LEFT: threading.Event()}
        """Set when the camera is first read."""

    def __call__(self, _api, _device, role, *, width, height, **_options):
        self.opened.append(IdleCamera(role, width, height, self.reading[role], self.failures.get(role)))
        return self.opened[-1]

    @property
    def roles(self):
        return [camera.role for camera in self.opened]

    @property
    def closed_safely(self):
        return all(camera.closed_safely for camera in self.opened)


def eye_image(seen, sequence=1, *, source_kind=SourceKind.SIMULATED):
    return SimpleNamespace(data=bytes(320 * 240 * 3), row_stride=960, metadata=SimpleNamespace(
        sequence=sequence, width=320, height=240, pixel_format=PixelFormat.BGR24,
        received_time=seen, source_kind=source_kind))


def fake_tracker(*results, detector="v9"):
    """A PupilTracker that answers with these results, one for each image."""
    tracker = Mock(statistics={"losses": 0, "reacquisitions": 0}, detector=SimpleNamespace(name=detector))
    tracker.process.side_effect = results
    tracker.invalidate.side_effect = lambda reason, now_ns: PupilTrackingResult(
        EyeFeature.missing(), REGION, "lost", reason)
    return tracker


def run_eye_loop(runtime, images, tracker=None):
    """Run what the right camera's thread does, on this thread, until it has read all these images."""
    images = iter(images)

    def read(timeout_ms=0):
        image = next(images, None)
        if image is None:
            runtime.stop_event.set()
        return image

    camera = SimpleNamespace(read=read, stats=lambda: SimpleNamespace(received_frames=1, sdk_skipped_frames=0))
    with patch("eyetrack_sdk.runtime.PupilTracker", return_value=tracker or fake_tracker()):
        runtime._eye_loop("right_eye", camera, Orientation.IDENTITY)
    if runtime.fault is not None:
        raise AssertionError(f"The loop stopped on a fault: {runtime.fault}")
