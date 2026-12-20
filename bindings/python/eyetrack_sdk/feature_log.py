"""Feature-level record and replay: pupil features as numbers, never pixels.

A log is JSON Lines. The first line is a header (schema version, creation
time, detector name, per-eye stream info). Every following line is one
processed eye frame: its timing, the detector's output and the tracker state.
`FeatureRecorder` only accepts those numeric fields, so no image data can
reach the file.
"""
from __future__ import annotations

import json
import math
import threading
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .samples import ClockDomain, SourceKind, Timestamp
from .tracking import EyeObservation

SCHEMA = "eyetrack-feature-log"
SCHEMA_VERSION = 1
ROLES = ("right_eye", "left_eye")
_ROW_FIELDS = {
    "role": str, "seq": int, "t_ns": int, "clock_id": int, "domain": str, "source": str,
    "detector": str, "valid": bool, "x": float, "y": float, "rx": float, "ry": float,
    "angle": float, "conf": float, "state": str, "reason": str,
}
_NULLABLE = {"x", "y", "rx", "ry", "angle", "reason"}


def _number(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _check_metadata(value, path="metadata"):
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


class FeatureRecorder:
    """Thread-safe, bounded, flush-on-interval JSON Lines writer. `record` and
    `close` never raise; failures are counted in `write_errors`."""

    def __init__(self, path, metadata=None, *, flush_rows=256, flush_seconds=1.0, max_buffered=10_000):
        metadata = dict(metadata or {})
        _check_metadata(metadata)
        if flush_rows < 1 or max_buffered < flush_rows:
            raise ValueError("Buffer limits must satisfy 1 <= flush_rows <= max_buffered")
        streams = metadata.pop("streams", {})
        if not isinstance(streams, dict):
            raise ValueError("Feature log streams must be a dictionary")
        self._streams = dict(streams)
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("x", encoding="utf-8", newline="\n")
        self._metadata = metadata
        self._detector = metadata.get("detector")
        self._lock = threading.Lock()
        self._buffer, self._header_written, self._closed = [], False, False
        self._flush_rows, self._flush_seconds, self._max_buffered = flush_rows, flush_seconds, max_buffered
        self._last_flush = time.monotonic()
        self.write_errors = self.dropped_rows = self.rows_written = 0
        self.created = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def set_stream(self, role, *, width, height, orientation, camera_role=None):
        """Describe an eye stream (presentation-oriented size). Call before the first row."""
        with self._lock:
            self._streams[role] = {"width": int(width), "height": int(height),
                                   "orientation": str(getattr(orientation, "name", orientation)),
                                   "camera_role": camera_role or role}

    def _header(self):
        return {"schema": SCHEMA, "version": SCHEMA_VERSION, "created": self.created,
                "detector": self._detector, **self._metadata, "streams": self._streams}

    def record(self, role, *, sequence, timestamp, source_kind, detector, feature, confidence,
               state, reason=None):
        """Append one frame. `feature` supplies valid/x/y/radius_x/radius_y/angle_radians."""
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
            line = json.dumps(row, separators=(",", ":"), allow_nan=False)
        except Exception:
            with self._lock:
                self.write_errors += 1
            return False
        with self._lock:
            if self._closed:
                return False
            if self._detector is None:
                self._detector = row["detector"]
            self._buffer.append(line)
            if len(self._buffer) > self._max_buffered:
                overflow = len(self._buffer) - self._max_buffered
                del self._buffer[:overflow]
                self.dropped_rows += overflow
            if (len(self._buffer) >= self._flush_rows or
                    time.monotonic() - self._last_flush >= self._flush_seconds):
                self._flush_locked()
        return True

    def _flush_locked(self):
        self._last_flush = time.monotonic()
        try:
            lines = [] if self._header_written else [json.dumps(self._header(), separators=(",", ":"))]
            lines.extend(self._buffer)
            if lines:
                self._file.write("\n".join(lines) + "\n")
                self._file.flush()
        except Exception:
            self.write_errors += 1
            return
        self._header_written = True
        self.rows_written += len(self._buffer)
        self._buffer.clear()

    def flush(self):
        with self._lock:
            if not self._closed:
                self._flush_locked()

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._flush_locked()
            self._closed = True
            try:
                self._file.close()
            except Exception:
                self.write_errors += 1

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


@dataclass(frozen=True)
class FeatureLog:
    header: dict
    rows: list
    truncated: bool = False


def _validate_row(row, line_number):
    if not isinstance(row, dict) or set(row) != set(_ROW_FIELDS):
        raise ValueError(f"Feature log line {line_number} has unexpected fields")
    for name, kind in _ROW_FIELDS.items():
        value = row[name]
        if value is None and name in _NULLABLE:
            continue
        if kind is float:
            ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        elif kind is int:
            ok = isinstance(value, int) and not isinstance(value, bool)
        else:
            ok = isinstance(value, kind)
        if not ok:
            raise ValueError(f"Feature log line {line_number}: invalid {name}")
    if row["role"] not in ROLES:
        raise ValueError(f"Feature log line {line_number}: unknown role {row['role']!r}")
    if row["valid"] and (row["x"] is None or row["y"] is None):
        raise ValueError(f"Feature log line {line_number}: missing pupil position")


def read_feature_log(path):
    """Read and validate a log. A truncated last line (crash mid-write) is tolerated."""
    with Path(path).open("r", encoding="utf-8") as source:
        lines = [line for line in source.read().split("\n") if line.strip()]
    if not lines:
        raise ValueError("Feature log is empty")
    try:
        header = json.loads(lines[0])
    except json.JSONDecodeError as error:
        raise ValueError("Feature log header is not valid JSON") from error
    if not isinstance(header, dict) or header.get("schema") != SCHEMA:
        raise ValueError("Not an EyeTrack feature log")
    if header.get("version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported feature log version {header.get('version')!r}")
    rows, truncated = [], False
    for number, line in enumerate(lines[1:], 2):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            if number == len(lines):
                truncated = True
                break
            raise ValueError(f"Feature log line {number} is not valid JSON") from error
        _validate_row(row, number)
        rows.append(row)
    return FeatureLog(header, rows, truncated)


def replay_observations(path):
    """Yield (role, EyeObservation) in timestamp order with REPLAY provenance."""
    log = read_feature_log(path)
    streams = log.header.get("streams", {})
    if not isinstance(streams, dict):
        raise ValueError("Feature log streams must be a dictionary")
    for row in sorted(log.rows, key=lambda item: item["t_ns"]):
        point = None
        if row["valid"]:
            stream = streams.get(row["role"])
            if not isinstance(stream, dict) or any(
                    type(stream.get(key)) is not int or stream[key] < 2 for key in ("width", "height")):
                raise ValueError(f"Feature log has no image size for {row['role']}")
            if not (0 <= row["x"] <= stream["width"] - 1 and 0 <= row["y"] <= stream["height"] - 1):
                raise ValueError(f"Feature log pupil position is outside {row['role']}")
            point = (row["x"] / (stream["width"] - 1), row["y"] / (stream["height"] - 1))
        yield row["role"], EyeObservation(
            row["seq"], Timestamp(row["t_ns"], row["clock_id"] or 1, ClockDomain.REPLAY, True),
            SourceKind.REPLAY, point, row["conf"] if row["valid"] else 0.0)


def _percentile(values, fraction):
    if not values:
        return None
    position = fraction * (len(values) - 1)
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def summarize(path):
    """Per-eye frames, valid fraction, confidence percentiles over all frames,
    valid-to-invalid losses, longest stretch without a valid frame (ms) and reasons."""
    log = read_feature_log(path)
    result = {}
    for role in ROLES:
        rows = sorted((row for row in log.rows if row["role"] == role), key=lambda item: item["t_ns"])
        if not rows:
            continue
        confidences = sorted(row["conf"] for row in rows)
        losses = longest = 0
        anchor, previous_valid = rows[0]["t_ns"], False
        for row in rows:
            if row["valid"]:
                longest = max(longest, row["t_ns"] - anchor)
                anchor = row["t_ns"]
            elif previous_valid:
                losses += 1
            previous_valid = row["valid"]
        if not previous_valid:
            longest = max(longest, rows[-1]["t_ns"] - anchor)
        valid = sum(row["valid"] for row in rows)
        result[role] = {
            "frames": len(rows),
            "valid_fraction": valid / len(rows),
            "confidence": {f"p{int(q * 100)}": _percentile(confidences, q) for q in (0.1, 0.5, 0.9)},
            "losses": losses,
            "longest_gap_ms": longest / 1e6,
            "duration_s": (rows[-1]["t_ns"] - rows[0]["t_ns"]) / 1e9,
            "reasons": dict(Counter(row["reason"] for row in rows if row["reason"])),
        }
    return result
