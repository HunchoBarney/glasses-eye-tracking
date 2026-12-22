"""The pupil detectors the app can use, behind one interface.

Every detector returns an EyeFeature whose quality is its confidence in [0, 1] for
that frame. valid means the confidence reached the detector's own threshold. An
invalid result still carries the confidence of the best candidate it turned down,
but no geometry.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from . import Orientation, PixelFormat
    from .experimental import ExperimentalApi, EyeFeature

DETECTORS = ("pure", "v9")
DEFAULT_DETECTOR = "v9"

Region = tuple[int, int, int, int]  # x, y, width, height in the upright image.


class PupilDetector(Protocol):
    """detect searches the region from nothing; refine starts from the pupil in the last frame."""
    name: str

    def detect(self, data: bytes, width: int, height: int, row_stride: int, pixel_format: PixelFormat,
               orientation: Orientation = ..., roi: Region | None = ...) -> EyeFeature: ...

    def refine(self, data: bytes, width: int, height: int, row_stride: int, pixel_format: PixelFormat,
               orientation: Orientation = ..., roi: Region | None = ..., *, prior: EyeFeature) -> EyeFeature: ...


class NativeDetector:
    """The SDK's own detector, algorithm 9. Its quality is its confidence."""

    name = "v9"

    def __init__(self, api: ExperimentalApi) -> None:
        self.detect, self.refine = api.detect, api.refine


def make_detector(name: str, api: ExperimentalApi) -> PupilDetector:
    if name == "v9":
        return NativeDetector(api)
    if name == "pure":
        try:
            from .pure_detector import PureDetector
        except ImportError as error:
            raise ImportError(f"The pure detector needs OpenCV and NumPy in the project venv ({error}); "
                              "create .venv and install requirements.txt, or choose --detector v9") from error
        return PureDetector()
    raise ValueError(f"Unknown pupil detector {name!r}; choose one of {', '.join(DETECTORS)}")
