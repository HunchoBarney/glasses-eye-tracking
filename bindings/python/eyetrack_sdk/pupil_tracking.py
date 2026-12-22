"""Follows one pupil from frame to frame, and says why when it is lost."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TypedDict

from . import Orientation, SdkError
from .experimental import ExperimentalApi, EyeFeature
from .native import PixelFormat, integer
from .samples import MAX_INPUT_AGE_NS, CameraRole, ClockDomain, FrameMetadata, SampleApi, SourceKind, Timestamp

if TYPE_CHECKING:
    from .capture import CapturedFrame
    from .pupil_detector import PupilDetector

Roi = tuple[int, int, int, int]  # Left, top, width and height in the upright image.
Image = tuple[bytes, int, int, int, PixelFormat, Orientation]  # What every detector takes first.


class OneEuro:
    """Casiez-style adaptive smoother: strong noise reduction while the pupil is
    still, almost raw positions during saccades. Positions and radii only; the
    detector's own gates still decide validity."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.5, d_cutoff: float = 1.0, jump: float = 1.5):
        self.min_cutoff, self.beta, self.d_cutoff, self.jump = min_cutoff, beta, d_cutoff, jump
        self.x: list[float] | None = None
        self.dx: list[float] = []

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        return 1.0 / (1.0 + (1.0 / (2 * math.pi * cutoff)) / dt)

    def update(self, values: Sequence[float], dt: float | None) -> tuple[float, ...]:
        if dt is None or dt <= 0 or self.x is None:
            self.x, self.dx = list(values), [0.0] * len(values)
            return tuple(values)
        derivative_cutoff = self._alpha(self.d_cutoff, dt)
        result = []
        for index, value in enumerate(values):
            if abs(value - self.x[index]) > self.jump:
                # A real move is never smoothed: snap through and let the
                # derivative estimate relearn, or pursuit/saccades lag.
                self.x[index], self.dx[index] = value, 0.0
                result.append(value)
                continue
            self.dx[index] += derivative_cutoff * ((value - self.x[index]) / dt - self.dx[index])
            alpha = self._alpha(self.min_cutoff + self.beta * abs(self.dx[index]), dt)
            self.x[index] += alpha * (value - self.x[index])
            result.append(self.x[index])
        return tuple(result)


@dataclass(frozen=True)
class PupilTrackingResult:
    feature: EyeFeature
    roi: Roi
    state: str
    reason: str | None = None
    configuration_changed: bool = False
    confidence: float = 0.0


class TrackerStatistics(TypedDict):
    accepted_frames: int
    losses: int
    reacquisitions: int
    last_reacquisition_ms: float | None


class PupilTracker:
    """Refines the last pupil in each new frame, and searches for it again after a miss.

    A pupil found by searching must be found a second time before it counts, so
    that one dark spot cannot become a gaze. All times come from the frames."""
    # After this long without a pupil, its last known size no longer rules out others.
    FORGET_SIZE_NS = 400_000_000
    MIN_REGION = 16
    TRACKING_REGION = 240, 180
    MIN_SIZE_RATIO, MAX_SIZE_RATIO = 0.55, 1.6
    # Below this elongation the fitted angle is numerically meaningless.
    ROUND_ELONGATION = 0.18

    def __init__(self, api: ExperimentalApi, *, orientation: Orientation = Orientation.IDENTITY,
                 source_kind: SourceKind = SourceKind.LIVE, camera_role: CameraRole | None = None,
                 detector: PupilDetector | None = None):
        self.api, self.samples = api, SampleApi(api.sdk)
        self.detector = api if detector is None else detector
        self.orientation, self.source_kind = Orientation(orientation), SourceKind(source_kind)
        if self.source_kind not in (SourceKind.LIVE, SourceKind.REPLAY, SourceKind.SIMULATED):
            raise ValueError("Pupil tracking requires an explicit live, replayed or simulated source")
        self.camera_role = None if camera_role is None else CameraRole(camera_role)
        self.reset()

    def reset(self, roi: Roi | None = None) -> None:
        if roi is not None:
            checked = tuple(integer(value, 32) for value in roi)
            if len(checked) != 4 or min(checked[2:]) < self.MIN_REGION:
                raise ValueError("A pupil region requires four integers and dimensions of at least 16 pixels")
            roi = checked
        self.roi = roi
        self._base = self.TRACKING_REGION if roi is None else roi[2:]
        self._size = (0, 0)  # The upright image. Known from the first frame on.
        self._key: tuple[object, ...] | None = None
        self._sequence: int | None = None
        self._received: int | None = None
        self._prior: EyeFeature | None = None
        self._prior_ns: int | None = None
        self._pending: EyeFeature | None = None
        self._pending_ns: int | None = None
        self._last_good: EyeFeature | None = None
        self._output: EyeFeature | None = None
        self._loss_ns: int | None = None
        self._velocity = (0.0, 0.0)
        self._smoother = OneEuro()
        self._ever_tracked = False
        self.state = "acquiring"
        self._statistics: TrackerStatistics = {
            "accepted_frames": 0, "losses": 0, "reacquisitions": 0, "last_reacquisition_ms": None}

    @property
    def statistics(self) -> TrackerStatistics:
        return self._statistics.copy()

    @property
    def _whole_image(self) -> Roi:
        return 0, 0, *self._size

    def _region(self, feature: EyeFeature, velocity: tuple[float, float] = (0.0, 0.0)) -> Roi:
        # The region leads the measured per-frame velocity by up to a quarter of
        # its size: a saccade must not leave the search window between frames.
        width, height = self._size
        region_width = min(width, max(self._base[0], math.ceil(3.5 * feature.radius_x)))
        region_height = min(height, max(self._base[1], math.ceil(3.5 * feature.radius_x)))
        offset_x = max(-region_width // 4, min(region_width // 4, round(velocity[0])))
        offset_y = max(-region_height // 4, min(region_height // 4, round(velocity[1])))
        return (
            max(0, min(width - region_width, round(feature.x) + offset_x - region_width // 2)),
            max(0, min(height - region_height, round(feature.y) + offset_y - region_height // 2)),
            region_width, region_height,
        )

    def _expanded(self) -> Roi:
        # Grow gradually: a search region that reaches full frame in ~4 frames
        # exposes every dark structure in the image to the candidate pool.
        width, height = self._size
        x, y, rw, rh = self.roi or self._whole_image
        expanded_width, expanded_height = min(width, rw * 3 // 2), min(height, rh * 3 // 2)
        return (
            max(0, min(width - expanded_width, x + rw // 2 - expanded_width // 2)),
            max(0, min(height - expanded_height, y + rh // 2 - expanded_height // 2)),
            expanded_width, expanded_height,
        )

    def _lost(self, now_ns: int | None = None, *, keep_pending: bool = False) -> None:
        if self._prior is not None:
            self._statistics["losses"] += 1
        if self._ever_tracked and self._loss_ns is None and now_ns is not None:
            self._loss_ns = now_ns
        self._prior = self._prior_ns = self._output = None
        if not keep_pending:
            self._pending = self._pending_ns = None
        self._velocity = (0.0, 0.0)
        self._smoother = OneEuro()
        self.state = "lost"

    def invalidate(self, reason: str, *, now_ns: int | None = None,
                   configuration_changed: bool = False) -> PupilTrackingResult:
        self._lost(self._received if now_ns is None else now_ns)
        return PupilTrackingResult(EyeFeature.missing(), self.roi or (0, 0, 16, 16),
                                   self.state, reason, configuration_changed)

    def _compatible(self, feature: EyeFeature) -> bool:
        if not feature.valid:
            return False
        if self._last_good is None:
            return True
        return all(self.MIN_SIZE_RATIO <= current / previous <= self.MAX_SIZE_RATIO for current, previous in (
            (feature.radius_x, self._last_good.radius_x),
            (feature.radius_y, self._last_good.radius_y),
        ))

    def _accept(self, feature: EyeFeature, input_ns: int) -> PupilTrackingResult:
        if self._ever_tracked and self._loss_ns is not None:
            self._statistics["reacquisitions"] += 1
            self._statistics["last_reacquisition_ms"] = (input_ns - self._loss_ns) / 1e6
        dt = None if self._prior_ns is None else (input_ns - self._prior_ns) / 1e9
        x, y, major, minor = self._smoother.update(
            (feature.x, feature.y, feature.radius_x, feature.radius_y), dt)
        # The axes are smoothed independently, so a near-circular pupil can
        # come out with its minor axis longer. Keep the major-axis contract.
        angle = feature.angle_radians
        if minor > major:
            major, minor = minor, major
            angle = math.remainder(angle + math.pi / 2, math.pi)
        if (self._output is not None and minor > 0 and (major - minor) / minor < self.ROUND_ELONGATION):
            # On a near-circular pupil the fitted angle is numerically
            # meaningless and flips by ±90° — hold the last angle until the
            # ellipse is elongated enough for orientation to matter.
            angle = self._output.angle_radians
        output = replace(feature, x=x, y=y, radius_x=major, radius_y=minor, angle_radians=angle)
        if self._prior is not None:
            self._velocity = (feature.x - self._prior.x, feature.y - self._prior.y)
        # Native refine is seeded with the measured ellipse, never the smoothed
        # display value: smoothing is presentation, not a measurement.
        self._prior, self._prior_ns, self._output = feature, input_ns, output
        self._last_good = feature
        self._pending = self._pending_ns = self._loss_ns = None
        self._ever_tracked, self.state = True, "tracking"
        self._statistics["accepted_frames"] += 1
        self.roi = self._region(feature)
        return PupilTrackingResult(output, self.roi, self.state, confidence=feature.quality)

    def process(self, frame: CapturedFrame, now: Timestamp) -> PupilTrackingResult:
        metadata = frame.metadata
        rejected = self._reject_input(metadata, now) or self._reject_geometry(metadata)
        if rejected is not None:
            return rejected
        self._sequence, self._received = metadata.sequence, metadata.received_time.value_ns
        image = (frame.data, metadata.width, metadata.height, frame.row_stride,
                 metadata.pixel_format, self.orientation)
        was_tracking = self._prior is not None
        return self._refine(image, self._received) or self._search(image, self._received, was_tracking)

    def _reject_input(self, metadata: FrameMetadata, now: Timestamp) -> PupilTrackingResult | None:
        """A result when this frame must not be used: wrong camera, wrong clock or too old."""
        stamp = metadata.received_time
        if metadata.source_kind != self.source_kind:
            return self.invalidate("source_mismatch")
        if self.camera_role is not None and metadata.camera_role != self.camera_role:
            return self.invalidate("camera_role_mismatch")
        if (not now.valid or not stamp.valid or not now.clock_id or now.clock_id != stamp.clock_id or
                now.domain != stamp.domain or now.domain not in (ClockDomain.HOST_MONOTONIC, ClockDomain.REPLAY) or
                (self.source_kind == SourceKind.LIVE and now.domain != ClockDomain.HOST_MONOTONIC)):
            return self.invalidate("clock_mismatch")
        self.samples.validate_timestamp(now)
        self.samples.validate_frame(metadata)
        if metadata.orientation != Orientation.IDENTITY:
            return self.invalidate("unexpected_frame_orientation")
        age = now.value_ns - stamp.value_ns
        if age < 0:
            return self.invalidate("future_input")
        if age > MAX_INPUT_AGE_NS:
            return self.invalidate("stale_input", now_ns=now.value_ns)
        return None

    def _reject_geometry(self, metadata: FrameMetadata) -> PupilTrackingResult | None:
        """A result when the stream changed or repeated itself. Otherwise the region fits the image."""
        stamp = metadata.received_time
        size = self.api.sdk.dimensions(metadata.width, metadata.height, self.orientation)
        key = (
            metadata.stream_id, metadata.configuration_id, size, metadata.pixel_format,
            metadata.camera_role, metadata.source_kind, metadata.origin_kind, stamp.clock_id, stamp.domain,
        )
        changed = self._key is not None and key != self._key
        if changed:
            self.reset()
        self._key, self._size = key, size
        if changed:
            self._search_everywhere()
            return self.invalidate("configuration_changed", configuration_changed=True)
        if self.roi is None:
            self._search_everywhere()
        else:
            # A loss-expanded search region must not enlarge the tracking floor.
            self._base = (min(self._base[0], size[0], self.TRACKING_REGION[0]),
                          min(self._base[1], size[1], self.TRACKING_REGION[1]))
        x, y, width, height = self.roi or self._whole_image
        if min(width, height) < self.MIN_REGION or x + width > size[0] or y + height > size[1]:
            self._search_everywhere()
            return self.invalidate("region_out_of_bounds")
        if self._sequence is not None and self._received is not None and (
                metadata.sequence <= self._sequence or stamp.value_ns <= self._received):
            return self.invalidate("non_monotonic_input", now_ns=stamp.value_ns)
        return None

    def _search_everywhere(self) -> None:
        self.roi = self._whole_image
        self._base = (min(self._size[0], self.TRACKING_REGION[0]), min(self._size[1], self.TRACKING_REGION[1]))

    def _refine(self, image: Image, seen_ns: int) -> PupilTrackingResult | None:
        """Follow the last pupil, or the candidate awaiting confirmation. None
        when it was not found, with the region grown for a search."""
        confirmed = self._prior is not None
        prior, prior_ns = (self._prior, self._prior_ns) if confirmed else (self._pending, self._pending_ns)
        if prior is None or prior_ns is None:
            return None
        if seen_ns - prior_ns > MAX_INPUT_AGE_NS:
            # An expired confirmed prior must not erase an unconfirmed
            # candidate: it may be the pupil already found again and only
            # awaiting confirmation. An expired pending is dropped instead.
            self._lost(seen_ns, keep_pending=confirmed)
        else:
            # Velocity leads the search only for a confirmed prior; a pending
            # candidate sits at a new position the stale velocity does not know.
            self.roi = self._region(prior, self._velocity if confirmed else (0.0, 0.0))
            try:
                feature = self.detector.refine(*image, roi=self.roi, prior=prior)
            except SdkError:
                # The native contract rejects pathological priors (out-of-ROI
                # centre, degenerate radii, odd quality). That is a refine
                # miss, not a pipeline failure: search for the pupil instead.
                feature = EyeFeature.missing()
            if self._compatible(feature):
                return self._accept(feature, seen_ns)
            if not confirmed:
                self._lost(seen_ns)
            elif self._ever_tracked and self._loss_ns is None:
                # Hiccup grace: a confirmed prior survives this miss and is
                # refined again next frame, but the gap is counted from now.
                self._loss_ns = seen_ns
        self.roi = self._expanded()
        return None

    def _search(self, image: Image, seen_ns: int, was_tracking: bool) -> PupilTrackingResult:
        """Look for a pupil without a prior. One found here must be confirmed by the next frame."""
        try:
            feature = self.detector.detect(*image, roi=self.roi)
        except SdkError:
            feature = EyeFeature.missing()
        if (feature.valid and not self._compatible(feature) and
                self._loss_ns is not None and seen_ns - self._loss_ns > self.FORGET_SIZE_NS):
            # A wrong-scale prior must not reject the real pupil forever. The
            # detector's own discrimination (uniform dark interior, size caps)
            # still gates whatever replaces it, and normal confirmation applies.
            self._last_good = None
        if self._compatible(feature):
            if self._prior is not None:
                # A live candidate contradicts the missed prior: the pupil most
                # likely moved. Confirm via pending next frame rather than
                # blocking on the stale prior until its window expires.
                self._lost(seen_ns, keep_pending=True)
            self._pending, self._pending_ns = feature, seen_ns
            self.roi, self.state = self._region(feature), "acquiring"
            return PupilTrackingResult(EyeFeature.missing(), self.roi, self.state, "confirming_candidate",
                                       confidence=feature.quality)
        if self._prior is None:
            if was_tracking:
                self._lost(seen_ns)
            self.roi = self._expanded()
        self.state = "lost" if self._ever_tracked else "acquiring"
        reason = "candidate_shape_mismatch" if feature.valid else "no_current_pupil"
        return PupilTrackingResult(EyeFeature.missing(), self.roi or self._whole_image, self.state, reason,
                                   confidence=feature.quality)
