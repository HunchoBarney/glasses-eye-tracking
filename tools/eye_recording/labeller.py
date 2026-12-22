"""Mark the pupil by hand in recorded images, to score the detectors against."""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from storage import LABELS, load_manifest, write_json

Point = tuple[float, float]
Ellipse = dict[str, float]

MIN_POINTS = 5  # The fewest that define an ellipse.
MAX_ZOOM = 3
STATUS_BAR_HEIGHT = 140  # Room for the title bar, the status text and the Windows taskbar.
SAVED, DRAFT, CLICKED = "#33dd55", "#ffd23f", "#ff4040"


def fit_ellipse(points: Sequence[Point]) -> Ellipse:
    """The ellipse through clicks on the pupil's edge, in pixel-centre coordinates."""
    if len(points) < MIN_POINTS:
        raise ValueError(f"Click at least {MIN_POINTS} points on the pupil boundary")
    try:
        (cx, cy), (first, second), angle = cv2.fitEllipse(np.asarray(points, np.float32).reshape(-1, 1, 2))
    except cv2.error as error:
        raise ValueError("Those points do not define an ellipse") from error
    major, minor = max(first, second) / 2, min(first, second) / 2
    if second > first:
        angle += 90
    if not all(math.isfinite(value) for value in (cx, cy, major, minor, angle)) or minor < 1:
        raise ValueError("Those points do not define an ellipse")
    return {"cx": float(cx), "cy": float(cy), "semi_major": float(major), "semi_minor": float(minor),
            "angle_degrees": float(angle % 180)}


def ellipse_outline(ellipse: Ellipse, count: int = 72) -> list[Point]:
    angle = math.radians(ellipse["angle_degrees"])
    outline = []
    for step in range(count):
        t = 2 * math.pi * step / count
        u, v = ellipse["semi_major"] * math.cos(t), ellipse["semi_minor"] * math.sin(t)
        outline.append((ellipse["cx"] + u * math.cos(angle) - v * math.sin(angle),
                        ellipse["cy"] + u * math.sin(angle) + v * math.cos(angle)))
    return outline


class LabelStore:
    """One label per image: an ellipse with the clicks behind it, "none" for no pupil, or "skipped"."""

    VERSION = 1

    def __init__(self, folder: str | Path):
        self.path = Path(folder) / LABELS
        self.labels: dict[str, dict[str, Any]] = {}
        if self.path.is_file():
            document = json.loads(self.path.read_text(encoding="utf-8"))
            if (not isinstance(document, dict) or document.get("version") != self.VERSION
                    or not isinstance(document.get("labels"), dict)):
                raise ValueError(f"Unsupported {LABELS}")
            self.labels = document["labels"]

    def save(self) -> None:
        write_json(self.path, {"version": self.VERSION, "labels": self.labels})

    def _set(self, file: str, **label: object) -> None:
        self.labels[file] = label
        self.save()

    def set_ellipse(self, file: str, points: Sequence[Point]) -> None:
        self._set(file, status="ellipse", ellipse=fit_ellipse(points), points=[[float(x), float(y)] for x, y in points])

    def set_none(self, file: str) -> None:
        self._set(file, status="none")

    def set_skipped(self, file: str) -> None:
        self._set(file, status="skipped")


class LabelApp:
    """A small window driven by clicks and single keys."""

    HELP = "click pupil boundary (5+)   Enter fit   N no pupil   S skip   U undo   Left/Right move   Q quit"

    def __init__(self, folder: str | Path, zoom: int | None = None):
        import tkinter  # Here, so that recording, scoring and deleting work on a Python without Tk.

        self.folder, self.fixed_zoom = Path(folder), zoom
        self.frames = sorted(load_manifest(folder)["frames"], key=lambda entry: (entry["t_ns"], entry["role"]))
        if not self.frames:
            raise ValueError("The recording has no frames to label")
        self.store = LabelStore(folder)
        self.points: list[Point] = []
        self.message = ""
        self.index = next((i for i, entry in enumerate(self.frames) if entry["file"] not in self.store.labels), 0)
        self.root = tkinter.Tk()
        self.load_image = tkinter.PhotoImage
        self.root.title("EyeTrack labeller")
        self.canvas = tkinter.Canvas(self.root, highlightthickness=0, bg="black", cursor="crosshair")
        self.canvas.pack()
        self.status = tkinter.Label(self.root, anchor="w", justify="left", font=("Segoe UI", 10))
        self.status.pack(fill="x")
        self._bind_keys()
        self.show()

    def _bind_keys(self) -> None:
        actions: dict[str, Callable[[], None]] = {
            "<Return>": self.commit, "n": self.mark_none, "s": self.skip, "u": self.undo, "q": self.quit,
            "<Left>": lambda: self.step(-1), "<Right>": lambda: self.step(1)}
        for key, action in actions.items():
            for variant in {key, key.upper()} if len(key) == 1 else {key}:
                self.root.bind(variant, self._on_key(action))
        self.canvas.bind("<Button-1>", lambda event: self.click(event.x, event.y))
        self.root.protocol("WM_DELETE_WINDOW", self.quit)

    @staticmethod
    def _on_key(action: Callable[[], None]) -> Callable[[object], None]:
        return lambda _event: action()

    @property
    def file(self) -> str:
        return str(self.frames[self.index]["file"])

    def _zoom_to_fit(self, width: int, height: int) -> int:
        across = int(self.root.winfo_screenwidth() * 0.9) // width
        down = (self.root.winfo_screenheight() - STATUS_BAR_HEIGHT) // height
        return max(1, min(MAX_ZOOM, across, down))

    def show(self) -> None:
        image = self.load_image(file=str(self.folder / self.file))
        self.width, self.height = image.width(), image.height()
        self.zoom = self.fixed_zoom or self._zoom_to_fit(self.width, self.height)
        self.photo = image.zoom(self.zoom)
        self.canvas.config(width=self.photo.width(), height=self.photo.height())
        self.redraw()

    def redraw(self) -> None:
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        label = self.store.labels.get(self.file, {"status": "unlabelled"})
        if label["status"] == "ellipse":
            self._draw_outline(label["ellipse"], SAVED)
        if len(self.points) >= MIN_POINTS:
            try:
                self._draw_outline(fit_ellipse(self.points), DRAFT)
            except ValueError:
                pass  # Only a preview; Enter reports the same problem in words.
        for x, y in self.points:
            px, py = self._to_canvas(x, y)
            self.canvas.create_oval(px - 3, py - 3, px + 3, py + 3, outline=CLICKED, width=2)
        done = sum(entry["file"] in self.store.labels for entry in self.frames)
        role = self.frames[self.index]["role"]
        self.status.config(text=f"{self.index + 1}/{len(self.frames)} {role} [{label['status']}]  "
                                f"labelled {done}  points {len(self.points)}  {self.message}\n{self.HELP}")

    def _to_canvas(self, x: float, y: float) -> Point:
        return (x + 0.5) * self.zoom, (y + 0.5) * self.zoom

    def _draw_outline(self, ellipse: Ellipse, colour: str) -> None:
        corners = [self._to_canvas(x, y) for x, y in ellipse_outline(ellipse)]
        self.canvas.create_polygon(corners, outline=colour, fill="", width=2)

    def click(self, canvas_x: float, canvas_y: float) -> None:
        x, y = canvas_x / self.zoom - 0.5, canvas_y / self.zoom - 0.5
        if -0.5 <= x < self.width - 0.5 and -0.5 <= y < self.height - 0.5:
            self.points.append((x, y))
            self.message = ""
            self.redraw()

    def undo(self) -> None:
        if self.points:
            self.points.pop()
            self.redraw()

    def commit(self) -> None:
        try:
            self.store.set_ellipse(self.file, self.points)
        except ValueError as error:
            self.message = str(error)
            self.redraw()
        else:
            self.step(1)

    def mark_none(self) -> None:
        self.store.set_none(self.file)
        self.step(1)

    def skip(self) -> None:
        self.store.set_skipped(self.file)
        self.step(1)

    def step(self, delta: int) -> None:
        self.points, self.message = [], ""
        target = self.index + delta
        if 0 <= target < len(self.frames):
            self.index = target
            self.show()
        else:
            self.message = "That was the last frame." if delta > 0 else "That is the first frame."
            self.redraw()

    def quit(self) -> None:
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()
