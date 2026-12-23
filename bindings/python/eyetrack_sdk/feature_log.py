"""Feature-level record and replay: pupil features as numbers, never pixels.

A log is JSON Lines. The first line is a header (schema version, creation time,
detector name, per-eye image sizes). Every following line is one processed eye
frame: its timing, the detector's output and the tracker state. FeatureRecorder
accepts only those fields, so no image data can reach the file.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from .camera_profile import EYE_ROLES
from .live_gaze import EyeObservation
from .samples import ClockDomain, SourceKind, Timestamp

if TYPE_CHECKING:
    from . import Orientation
    from .experimental import EyeFeature

log = logging.getLogger(__name__)

SCHEMA = "eyetrack-feature-log"
SCHEMA_VERSION = 1
_ROW_FIELDS = {
    "role": str, "seq": int, "t_ns": int, "clock_id": int, "domain": str, "source": str,
    "detector": str, "valid": bool, "x": float, "y": float, "rx": float, "ry": float,
    "angle": float, "conf": float, "state": str, "reason": str,
}
_NULLABLE = {"x", "y", "rx", "ry", "angle", "reason"}

Row = dict[str, Any]


def _number(value: float | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _check_metadata(value: object, path: str = "metadata") -> None:
    if value is None or isinstance(value, (bool, int, float, str)):
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} keys must be strings")
            _check_metadata(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _check_metadata(item, path)
        return
    raise ValueError(f"{path} may hold only numbers, text, lists and dictionaries, never image data")


class PupilLog(Protocol):
    """Is told by a runtime about every eye picture. Its camera threads call it, so it must be quick and never raise."""

    def set_stream(self, role: str, *, width: int, height: int, orientation: Orientation,
                   camera_role: str | None = None) -> None: ...

    def record(self, role: str, *, sequence: int, timestamp: Timestamp, source_kind: SourceKind, detector: str,
               feature: EyeFeature, confidence: float, state: str, reason: str | None = None) -> bool: ...

    def close(self) -> None: ...


class FeatureRecorder:
    """A thread-safe log writer that can never disturb eye tracking.

    Rows wait in a bounded buffer and are written in batches. record and close
    do not raise: failures are counted in write_errors, and the first of each
    kind is logged.
    """

    def __init__(self, path: str | Path, metadata: dict[str, Any] | None = None, *, flush_rows: int = 256,
                 flush_seconds: float = 1.0, max_buffered: int = 10_000) -> None:
        metadata = dict(metadata or {})
        _check_metadata(metadata)
        if flush_rows < 1 or max_buffered < flush_rows:
            raise ValueError("Buffer limits must satisfy 1 <= flush_rows <= max_buffered")
        streams = metadata.pop("streams", {})
        if not isinstance(streams, dict):
            raise ValueError("Feature log streams must be a dictionary")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Unbuffered, so that a failed write leaves nothing behind to be written twice.
        self._file = self.path.open("xb", buffering=0)
        self.created = datetime.now(UTC).isoformat(timespec="seconds")
        self._metadata, self._streams = metadata, dict(streams)
        self._detector = metadata.get("detector")
        self._flush_rows, self._flush_seconds, self._max_buffered = flush_rows, flush_seconds, max_buffered
        self._lock = threading.Lock()
        self._buffer: list[str] = []
        self._header_written = self._closed = False
        self._last_write_failed = False
        self._logged: set[str] = set()
        self._last_flush = time.monotonic()
        self.write_errors = self.dropped_rows = self.rows_written = 0

    def set_stream(self, role: str, *, width: int, height: int, orientation: Orientation,
                   camera_role: str | None = None) -> None:
        """Describe an eye stream (presentation-oriented size). Call before the first row."""
        with self._lock:
            self._streams[role] = {"width": int(width), "height": int(height),
                                   "orientation": str(getattr(orientation, "name", orientation)),
                                   "camera_role": camera_role or role}

    def record(self, role: str, *, sequence: int, timestamp: Timestamp, source_kind: SourceKind, detector: str,
               feature: EyeFeature, confidence: float, state: str, reason: str | None = None) -> bool:
        """Append one frame. False if the row was refused or the log is closed."""
        try:
            row = {
                "role": str(role), "seq": int(sequence), "t_ns": int(timestamp.value_ns),
                "clock_id": int(timestamp.clock_id), "domain": ClockDomain(timestamp.domain).name,
                "source": SourceKind(source_kind).name, "detector": str(detector),
                "valid": bool(feature.valid), "x": _number(feature.x), "y": _number(feature.y),
                "rx": _number(feature.radius_x), "ry": _number(feature.radius_y),
                "angle": _number(feature.angle_radians), "conf": _number(confidence) or 0.0,
                "state": str(state), "reason": None if reason is None else str(reason),
            }
            if row["valid"] and (row["x"] is None or row["y"] is None):
                raise ValueError("Missing pupil position")
        except (AttributeError, TypeError, ValueError, OverflowError):
            with self._lock:
                self._count_error("A frame could not be recorded in the feature log")
            return False
        with self._lock:
            if self._closed:
                return False
            if self._detector is None:
                self._detector = row["detector"]
            self._buffer.append(json.dumps(row, separators=(",", ":"), allow_nan=False))
            overflow = len(self._buffer) - self._max_buffered
            if overflow > 0:
                del self._buffer[:overflow]
                self.dropped_rows += overflow
            # After a failure only time brings the next attempt. A full disk must not cost every frame a write.
            full = len(self._buffer) >= self._flush_rows and not self._last_write_failed
            if full or time.monotonic() - self._last_flush >= self._flush_seconds:
                self._write_buffer()
        return True

    def flush(self) -> None:
        with self._lock:
            if not self._closed:
                self._write_buffer()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._write_buffer()
            self._closed = True
            try:
                self._file.close()
            except OSError:
                self._count_error("The feature log could not be closed")

    def __enter__(self) -> FeatureRecorder:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # Called with the lock held.

    def _write_buffer(self) -> None:
        """Write everything waiting. On failure it keeps waiting for the next attempt."""
        self._last_flush = time.monotonic()
        lines = self._buffer if self._header_written else [self._header(), *self._buffer]
        if not lines:
            return
        try:
            self._append(("\n".join(lines) + "\n").encode("utf-8"))
        except (OSError, ValueError):  # ValueError: the file was closed underneath us.
            self._last_write_failed = True
            self._count_error("The feature log could not be written")
            return
        self._last_write_failed = False
        self._header_written = True
        self.rows_written += len(self._buffer)
        self._buffer.clear()

    def _append(self, data: bytes) -> None:
        """All of it or none, so that trying again cannot repeat or split a row."""
        start = self._file.tell()
        try:
            if self._file.write(data) != len(data):
                raise OSError("The disk took only part of the data")
        except OSError:
            self._file.seek(start)
            self._file.truncate()
            raise

    def _header(self) -> str:
        return json.dumps({"schema": SCHEMA, "version": SCHEMA_VERSION, "created": self.created,
                           "detector": self._detector, **self._metadata, "streams": self._streams},
                          separators=(",", ":"))

    def _count_error(self, message: str) -> None:
        self.write_errors += 1
        if message not in self._logged:  # Up to 240 rows arrive per second; one trace says enough.
            self._logged.add(message)
            log.warning(message, exc_info=True)  # noqa: LOG014 - Every caller is handling the error.


@dataclass(frozen=True)
class FeatureLog:
    header: dict[str, Any]
    rows: list[Row]
    truncated: bool = False


def _validate_row(row: Row, line_number: int) -> None:
    if not isinstance(row, dict) or set(row) != set(_ROW_FIELDS):
        raise ValueError(f"Feature log line {line_number} has unexpected fields")
    for name, kind in _ROW_FIELDS.items():
        if not _has_kind(row[name], kind) and not (row[name] is None and name in _NULLABLE):
            raise ValueError(f"Feature log line {line_number}: invalid {name}")
    if row["role"] not in EYE_ROLES:
        raise ValueError(f"Feature log line {line_number}: unknown role {row['role']!r}")
    if row["valid"] and (row["x"] is None or row["y"] is None):
        raise ValueError(f"Feature log line {line_number}: missing pupil position")


def _has_kind(value: object, kind: type) -> bool:
    if isinstance(value, bool):  # Python counts True as an int; the log does not.
        return kind is bool
    if kind is float:
        return isinstance(value, (int, float)) and math.isfinite(value)
    return isinstance(value, kind)


def read_feature_log(path: str | Path) -> FeatureLog:
    """Read and validate a log. A truncated last line (crash mid-write) is tolerated."""
    lines = [line for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]
    if not lines:
        raise ValueError("Feature log is empty")
    header = _read_header(lines[0])
    rows: list[Row] = []
    for number, line in enumerate(lines[1:], 2):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            if number == len(lines):
                return FeatureLog(header, rows, truncated=True)
            raise ValueError(f"Feature log line {number} is not valid JSON") from error
        _validate_row(row, number)
        rows.append(row)
    return FeatureLog(header, rows)


def _read_header(line: str) -> dict[str, Any]:
    try:
        header = json.loads(line)
    except json.JSONDecodeError as error:
        raise ValueError("Feature log header is not valid JSON") from error
    if not isinstance(header, dict) or header.get("schema") != SCHEMA:
        raise ValueError("Not an EyeTrack feature log")
    if header.get("version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported feature log version {header.get('version')!r}")
    return header


def replay_observations(path: str | Path) -> Iterator[tuple[str, EyeObservation]]:
    """Yield (role, EyeObservation) in timestamp order with REPLAY provenance."""
    recorded = read_feature_log(path)
    streams = recorded.header.get("streams", {})
    if not isinstance(streams, dict):
        raise ValueError("Feature log streams must be a dictionary")
    for row in sorted(recorded.rows, key=_time):
        yield row["role"], EyeObservation(
            row["seq"], Timestamp(row["t_ns"], row["clock_id"] or 1, ClockDomain.REPLAY, True),
            SourceKind.REPLAY, _image_point(row, streams.get(row["role"])) if row["valid"] else None,
            row["conf"] if row["valid"] else 0.0)


def _image_point(row: Row, stream: object) -> tuple[float, float]:
    """The pupil centre as a share of its image."""
    if not isinstance(stream, dict) or any(
            type(stream.get(key)) is not int or stream[key] < 2 for key in ("width", "height")):
        raise ValueError(f"Feature log has no image size for {row['role']}")
    right, bottom = stream["width"] - 1, stream["height"] - 1
    if not (0 <= row["x"] <= right and 0 <= row["y"] <= bottom):
        raise ValueError(f"Feature log pupil position is outside {row['role']}")
    return row["x"] / right, row["y"] / bottom


def _time(row: Row) -> int:
    received_ns: int = row["t_ns"]
    return received_ns


def summarize(path: str | Path) -> dict[str, dict[str, Any]]:
    """What each recorded eye's detection was like over the whole log."""
    rows = sorted(read_feature_log(path).rows, key=_time)
    eyes = {role: [row for row in rows if row["role"] == role] for role in EYE_ROLES}
    return {role: _summarize_eye(rows) for role, rows in eyes.items() if rows}


def _summarize_eye(rows: list[Row]) -> dict[str, Any]:
    confidences = sorted(row["conf"] for row in rows)
    return {
        "frames": len(rows),
        "valid_fraction": sum(row["valid"] for row in rows) / len(rows),
        "confidence": {f"p{int(q * 100)}": _percentile(confidences, q) for q in (0.1, 0.5, 0.9)},
        "losses": sum(before["valid"] and not after["valid"] for before, after in pairwise(rows)),
        "longest_gap_ms": _longest_gap_ns(rows) / 1e6,
        "duration_s": (_time(rows[-1]) - _time(rows[0])) / 1e9,
        "reasons": dict(Counter(row["reason"] for row in rows if row["reason"])),
    }


def _longest_gap_ns(rows: list[Row]) -> int:
    """The longest time without a valid frame, counting the start and end of the log."""
    marks = [_time(rows[0]), *(_time(row) for row in rows if row["valid"]), _time(rows[-1])]
    return max(after - before for before, after in pairwise(marks))


def _percentile(ordered: list[float], fraction: float) -> float:
    position = fraction * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)
