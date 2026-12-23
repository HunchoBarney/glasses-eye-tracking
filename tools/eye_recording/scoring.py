"""Score the pupil detectors against hand-made labels."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from bench import bgr, measure, median_and_p95, summarize, table
from eyetrack_sdk.experimental import ExperimentalApi
from eyetrack_sdk.pupil_detector import NativeDetector, PupilDetector
from eyetrack_sdk.pure_detector import PureDetector
from labeller import LabelStore
from storage import load_manifest

if TYPE_CHECKING:
    from eyetrack_sdk import Sdk


def _load_image(path: Path) -> np.ndarray:
    # Read the bytes first: cv2.imread cannot open Windows paths with accents.
    encoded = np.fromfile(str(path), np.uint8)
    gray = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE) if encoded.size else None
    if gray is None:
        raise ValueError(f"Cannot decode {path.name}")
    return gray


def _measure(name: str, detector: PupilDetector, gray: np.ndarray, entry: dict[str, Any],
             label: dict[str, Any]) -> dict[str, Any]:
    height, width = gray.shape
    ellipse = label.get("ellipse")
    return dict(family="labelled", case=entry["role"], frame=entry["file"], detector=name,
                present=label["status"] == "ellipse", visible=1.0, radius=ellipse["semi_major"] if ellipse else 0.0,
                **measure(detector, bgr(gray), width, height, (ellipse["cx"], ellipse["cy"]) if ellipse else None))


def _latency(name: str, records: list[dict[str, Any]]) -> str:
    median, p95 = median_and_p95(record["ms"] for record in records if record["detector"] == name)
    return f"{name}: median {median:.2f} ms, p95 {p95:.2f} ms per frame"


def bench(folder: str | Path, sdk: Sdk, pure_threshold: float | None = None) -> tuple[str, list[dict[str, Any]]]:
    """Run v9 and pure on the labelled frames; returns (table text, per-frame records)."""
    folder = Path(folder)
    labels = LabelStore(folder).labels
    # A zero threshold keeps pure's rejected candidates, so the table can apply any threshold later.
    detectors: dict[str, PupilDetector] = {
        "v9": NativeDetector(ExperimentalApi(sdk)), "pure": PureDetector(threshold=0.0)}
    threshold = PureDetector().threshold if pure_threshold is None else pure_threshold
    entries = sorted(load_manifest(folder)["frames"], key=lambda entry: (entry["t_ns"], entry["role"]))
    labelled = [entry for entry in entries
                if labels.get(entry["file"], {"status": "skipped"})["status"] != "skipped"]
    if not labelled:
        raise ValueError("No labelled frames to benchmark; run the label step first")
    records = []
    for entry in labelled:
        gray = _load_image(folder / entry["file"])
        records += [_measure(name, detector, gray, entry, labels[entry["file"]])
                    for name, detector in detectors.items()]
    text = "\n".join([
        table(summarize(records, {"pure": threshold}), tuple(detectors)),
        *(_latency(name, records) for name in detectors),
        (f"{len(labelled)} labelled frames used, {len(entries) - len(labelled)} unlabelled or skipped. "
         "Columns: correct / wrong place / missed (a 'no pupil' label makes any detection wrong place).")])
    return text, records
