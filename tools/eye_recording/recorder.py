"""Record both eye cameras: some frames as images, every frame as numbers."""
from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2

from eyetrack_sdk.capture import CameraCapture, CaptureApi, CapturedFrame
from eyetrack_sdk.experimental import ExperimentalApi
from eyetrack_sdk.feature_log import FeatureRecorder
from eyetrack_sdk.pupil_detector import DEFAULT_DETECTOR, make_detector
from eyetrack_sdk.pupil_tracking import PupilTracker
from eyetrack_sdk.pure_detector import oriented_gray
from eyetrack_sdk.samples import SourceKind
from storage import EYE_ROLES, FEATURES, RecordingFolder

if TYPE_CHECKING:
    from eyetrack_sdk import Orientation, Sdk

# Short enough to notice a stop request, long enough not to spin between frames.
READ_TIMEOUT_MS = 20
MAX_SECONDS = 3600
# Fast compression: the PNGs are temporary and must not hold up the camera.
PNG_COMPRESSION = 3


class _EyeWorker(threading.Thread):
    """Tracks one eye and saves every Nth frame until told to stop."""

    def __init__(self, role: str, capture: CameraCapture, orientation: Orientation, *, api: CaptureApi,
                 folder: RecordingFolder, features: FeatureRecorder, stop: threading.Event, source_kind: SourceKind):
        super().__init__(name=f"record-{role}")
        self.role, self.capture, self.orientation = role, capture, orientation
        self.api, self.folder, self.features, self.stop = api, folder, features, stop
        self.source_kind = source_kind
        self.detector: str = folder.manifest["detector"]
        experimental = ExperimentalApi(api.sdk)
        self.tracker = PupilTracker(experimental, orientation=orientation, source_kind=source_kind,
                                    camera_role=EYE_ROLES[role], detector=make_detector(self.detector, experimental))
        self.frames = self.saved = 0
        self.error: Exception | None = None

    def run(self) -> None:
        try:
            while not self.stop.is_set():
                frame = self.capture.read(timeout_ms=READ_TIMEOUT_MS)
                if frame is not None:
                    self._keep(frame)
        except Exception as error:  # noqa: BLE001 - Reported by problem() once every thread has stopped.
            self.error = error
            self.stop.set()

    def _keep(self, frame: CapturedFrame) -> None:
        metadata = frame.metadata
        if metadata.camera_role != EYE_ROLES[self.role] or metadata.source_kind != self.source_kind:
            raise RuntimeError("Unexpected frame source or camera role")
        result = self.tracker.process(frame, self.api.now())
        self.features.record(
            self.role, sequence=metadata.sequence, timestamp=metadata.received_time,
            source_kind=metadata.source_kind, detector=self.detector, feature=result.feature,
            confidence=result.confidence, state=result.state, reason=result.reason)
        if self.frames % self.folder.manifest["every"] == 0:
            self.folder.save_image(self.role, metadata, self._png(frame))
            self.saved += 1
        self.frames += 1

    def _png(self, frame: CapturedFrame) -> bytes:
        metadata = frame.metadata
        gray = oriented_gray(frame.data, metadata.width, metadata.height, frame.row_stride,
                             metadata.pixel_format, self.orientation)
        encoded, png = cv2.imencode(".png", gray, [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION])
        if not encoded:
            raise RuntimeError("PNG encoding failed")
        return png.tobytes()

    def problem(self) -> str | None:
        if self.error is not None:
            return f"{self.role}: {self.error}"
        return None if self.saved else f"{self.role}: no frames saved"

    def stats(self) -> dict[str, int]:
        return {"frames": self.frames, "saved": self.saved, "errors": int(self.error is not None)}


def _run(workers: list[_EyeWorker], stop: threading.Event, seconds: float) -> None:
    """Returns only when every started thread has ended, so the cameras can close safely."""
    try:
        for worker in workers:
            worker.start()
        stop.wait(seconds)
    finally:
        stop.set()
        for worker in workers:
            if worker.ident is not None:
                worker.join()


def record(out: str | Path, *, sdk: Sdk, eyes: Mapping[str, Orientation],
           open_capture: Callable[[str], AbstractContextManager[CameraCapture]], seconds: float = 60,
           every: int = 3, detector: str = DEFAULT_DETECTOR, source_kind: SourceKind = SourceKind.LIVE,
           stop: threading.Event | None = None) -> dict[str, Any]:
    """Record both eyes until the time is up or `stop` is set, and return the manifest.

    Saves every Nth frame per eye as an upright grayscale PNG, and the pupil
    measurements of all frames as numbers. A failure raises, but the folder it
    leaves behind is marked incomplete and can still be deleted.
    """
    if set(eyes) != set(EYE_ROLES) or every < 1 or not 0 < seconds <= MAX_SECONDS:
        raise ValueError(f"Recording needs both eye cameras, every >= 1 and 0 < seconds <= {MAX_SECONDS}")
    api, stop = CaptureApi(sdk), stop or threading.Event()
    folder = RecordingFolder(out, detector=detector, every=every, seconds=seconds)
    features = FeatureRecorder(folder.path / FEATURES, {"detector": detector})
    workers: list[_EyeWorker] = []
    problems = ["Recording interrupted"]
    try:
        with ExitStack() as cameras:
            for role, orientation in eyes.items():
                capture = cameras.enter_context(open_capture(role))
                width, height = sdk.dimensions(capture.info.width, capture.info.height, orientation)
                folder.describe_eye(role, width, height, orientation)
                features.set_stream(role, width=width, height=height, orientation=orientation, camera_role=role)
                workers.append(_EyeWorker(role, capture, orientation, api=api, folder=folder, features=features,
                                          stop=stop, source_kind=source_kind))
            _run(workers, stop, seconds)
        problems = [problem for worker in workers if (problem := worker.problem())]
    finally:
        features.close()
        if features.write_errors or features.dropped_rows:
            problems.append("Feature log could not be written completely")
        stats = {worker.role: worker.stats() for worker in workers}
        folder.finish({**stats, "feature_write_errors": features.write_errors,
                       "feature_rows_dropped": features.dropped_rows}, complete=not problems)
    if problems:
        raise RuntimeError("; ".join(problems))
    return folder.manifest
