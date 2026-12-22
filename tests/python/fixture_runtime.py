"""A tracking runtime without threads. The test says what its cameras see and when it may close."""
import threading
from types import SimpleNamespace
from unittest.mock import Mock

from clocks import STUCK_S

from eyetrack_sdk import Orientation, PixelFormat
from eyetrack_sdk.experimental import EyeFeature
from eyetrack_sdk.gaze_dot import DotState
from eyetrack_sdk.live_gaze import EyeObservation
from eyetrack_sdk.samples import SourceKind
from eyetrack_sdk.shared_tracking import SharedTracking
from eyetrack_sdk.tracking import CalibrationSession


class FixtureRuntime(SharedTracking):
    """No capture workers. Lifecycle events allow deterministic reconnect races."""
    def __init__(self, clock, events=None):
        self.clock, self.events = clock, events if events is not None else []
        dot = Mock()
        dot.render.return_value = DotState("No mapping")
        super().__init__(CalibrationSession(None, source_kind=SourceKind.SIMULATED),
                         SimpleNamespace(now=clock.now), dot)
        self.close_entered, self.close_finished, self.close_gate = (
            threading.Event(), threading.Event(), threading.Event())
        self.close_gate.set()
        self.close_error = None
        self.auto_ready = True
        self.set_region = Mock(side_effect=self._set_region)
        self.cancel_calibration = Mock(side_effect=self._cancel)
        self.extra_performance = {}

    def start(self):
        self.events.append(("start", self, threading.get_ident()))
        self.ready = self.auto_ready

    def close(self):
        self.events.append(("closing", self, threading.get_ident()))
        self.close_entered.set()
        if not self.close_gate.wait(STUCK_S):
            raise RuntimeError("Fixture close gate was not released")
        if self.close_error:
            raise RuntimeError(self.close_error)
        self.ready = False
        self.events.append(("closed", self, threading.get_ident()))
        self.close_finished.set()

    def _cancel(self, message="Calibration cancelled"):
        with self.lock:
            self.session.reset(message)
            self.dot.clear()

    def _set_region(self, role, x, y, width, height):
        self.generation += 1
        self.previews.clear()
        self.observations.clear()
        self.selected_regions.add(role)
        self._cancel("Pupil region changed")

    def feed(self):
        self.selected_regions.update(("right_eye", "left_eye"))
        self.observations = {
            role: EyeObservation(1, self.clock.now(), SourceKind.SIMULATED, (0.5, 0.5), 0.8)
            for role in ("right_eye", "left_eye")
        }

    def calibrate(self, width, height, **options):
        if (not self.ready or self.selected_regions != {"right_eye", "left_eye"} or
            not self.session.usable(tuple(self.observations.values()), self.clock.now())):
            return False
        self.session.start(width, height, **options)
        return True

    def glasses_off(self, now_ns):
        return False

    def stream_fault(self, now_ns):
        return None

    def performance_snapshot(self):
        return {role: {"tracking_state": "tracking", "processing_hz": 30,
                       "current_input_age_ms": 0, **self.extra_performance}
                for role in self.observations}


class Frame(SimpleNamespace):
    """Unlike its parent, this can be weakly referenced."""


def frame_entry(clock, sequence=1, *, width=7, height=5, orientation=Orientation.IDENTITY,
                stamp=None, seed=0):
    stride = width * 3 + 5
    data = bytearray([239] * ((height - 1) * stride + width * 3))
    for y in range(height):
        for x in range(width):
            data[y * stride + x * 3:y * stride + x * 3 + 3] = bytes(
                ((x + seed) % 256, (y + seed * 3) % 256, (x + y + 40 + seed) % 256))
    metadata = SimpleNamespace(sequence=sequence, width=width, height=height,
                               received_time=stamp or clock.now(), pixel_format=PixelFormat.BGR24,
                               source_kind=SourceKind.SIMULATED)
    frame = Frame(data=bytes(data), row_stride=stride, metadata=metadata)
    feature = EyeFeature(True, 2.25, 1.5, 1.5, 0.75, 0.8, 0.4, 0.9, 0.2)
    return frame, feature, orientation, (1, 0, 5, 4), "tracking", None
