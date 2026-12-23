"""The accuracy test's own window: asks how the wearer sits, runs the dots and shows the result."""
from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QSharedMemory, Qt, QTimer
from PySide6.QtWidgets import QComboBox, QFrame, QGridLayout, QLineEdit, QScrollArea, QVBoxLayout, QWidget

from eyetrack_sdk.presentation import ReferencePresenter
from eyetrack_sdk.shell import theme
from eyetrack_sdk.shell.app import Idle, instance_name
from eyetrack_sdk.shell.screen_fit import ScreenFitStage
from eyetrack_sdk.shell.screens import connected_displays
from eyetrack_sdk.shell.widgets import Card, Label, button, setting_row

from .results import (
    LABELS,
    Run,
    area_rows,
    headline,
    load_runs,
    make_run,
    remarks,
    run_rows,
    save_run,
    score_rows,
    shift_note,
)
from .run import PLACES, AccuracyRun, NotReady, read_setup
from .screen_size import monitor_size

if TYPE_CHECKING:
    from PySide6.QtGui import QCloseEvent

    from eyetrack_sdk.desktop import Display
    from eyetrack_sdk.sim import SimWorld

RUNS_SHOWN = 8
RUNNING = "EyeTrack is running and uses the cameras. Right-click its eye near the clock, choose Quit and start again."
STOPPED = "Stopped. Nothing was saved."
SCREENS_CHANGED = "The screens changed. Check the size of the main screen and press Start again."
SCREENS_CHANGED_MIDWAY = f"Nothing was saved. {SCREENS_CHANGED}"
MEANINGS = ("Usually: half of the time the gaze was closer to the dot than this. 95% within: for 1 moment in 20 it was "
            "further away. Steady offset: from the dot to the middle of your gaze. Shake: how much the gaze moved "
            "around that middle. The dot on the screen also counts while EyeTrack holds it, for example in a blink.")
SAVED = ("Also saved, as numbers only: the place and size of your pupils in every picture. "
         "To delete them, delete the folder {}")
# What can be typed, in centimetres.
DISTANCES, SIZES = (20, 300), (10, 300)


def number(text: str, limits: tuple[float, float]) -> float | None:
    try:
        value = float(text.strip().replace(",", "."))
    except ValueError:
        return None
    return value if limits[0] <= value <= limits[1] else None


def table(rows: Sequence[Sequence[str]], *, titles: bool = True) -> Card:
    """With titles, the first row and the first column name the others."""
    card, grid = Card(), QGridLayout()
    grid.setContentsMargins(16, 12, 16, 12)
    grid.setHorizontalSpacing(18)
    grid.setVerticalSpacing(8)
    for row, cells in enumerate(rows):
        for column, text in enumerate(cells):
            grid.addWidget(Label(text, size=13, role="muted" if titles and 0 in (row, column) else None), row, column)
    card.body.addLayout(grid)
    return card


class AccuracyWindow(QWidget):
    TICK_MS = 16
    SCREENS_S = 1  # How often a run looks whether the screens are still the same.

    def __init__(self, results: Path, *, data: Path | None = None, world: SimWorld | None = None) -> None:
        super().__init__(None, Qt.WindowType.Window)
        self.setObjectName("window")
        self.setWindowTitle("EyeTrack accuracy test" + (" – SIMULATED" if world else ""))
        self.results, self.data, self.world = results, data, world
        self.run: AccuracyRun | None = None
        self.stage = ScreenFitStage(lambda: self._stop(STOPPED), lambda: None)
        self._claim: QSharedMemory | None = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.displays = connected_displays() or ()
        self.main = next((display for display in self.displays if display.primary), self.displays[0])
        self.known_size = self._size_of(self.main)
        runs = load_runs(results, simulated=world is not None)
        self.distance = QLineEdit(f"{runs[-1]['distance_mm'] / 10:g}" if runs else "")
        self.width_cm, self.height_cm = (QLineEdit(text) for text in self.known_size or ("", ""))
        self.kind = QComboBox()
        self.kind.setPlaceholderText("Choose one")
        for key, label in LABELS.items():
            self.kind.addItem(label, key)
        self.kind.setCurrentIndex(-1)
        self.kind.setFont(theme.font(14))
        self.kind.setMinimumWidth(280)
        for field, name in ((self.distance, "Distance"), (self.width_cm, "Width"), (self.height_cm, "Height")):
            field.setFixedWidth(80)
            field.setFont(theme.font(14))
            field.setAccessibleName(f"{name} in centimetres")
        self.form = self._build_form(measured_before=bool(runs))
        self.report = QScrollArea()
        self.report.setWidgetResizable(True)
        self.report.setFrameShape(QFrame.Shape.NoFrame)
        self.message = Label("", size=14, role="warning", wrap=True)
        self.start = button("Start", "accent")
        self.start.clicked.connect(self._start)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(12)
        layout.addWidget(Label("How accurate is EyeTrack for you?", size=26, display=True))
        layout.addWidget(self.form)
        layout.addWidget(Label(SAVED.format(results), size=13, role="muted", wrap=True))
        layout.addWidget(self.message)
        layout.addWidget(self.start, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.report, 1)
        self._show_report(runs[-1:], runs)
        area = self.screen().availableGeometry()
        self.resize(min(1000, area.width() - 32), min(900, area.height() - 60))

    def _build_form(self, *, measured_before: bool) -> QWidget:
        size = "Filled in when your monitor tells it. If empty or wrong, measure the picture itself, without the frame."
        distance = "From one eye straight to the middle of the screen, in centimetres."
        if measured_before:
            distance += " This is from last time. Measure again if you sit differently."
        card = Card()
        card.body.addWidget(setting_row("How far away are you?", distance, self.distance, first=True))
        card.body.addWidget(setting_row("Width and height of the main screen, in centimetres", size,
                                        (self.width_cm, self.height_cm)))
        card.body.addWidget(setting_row("What kind of run is this?", "So that you can compare runs later.", self.kind))
        card.body.addWidget(setting_row(
            f"{len(PLACES)} dots, about a minute", "Wear the glasses, sit as you did in setup and look at each dot "
            "until it moves on. Your gaze dot stays hidden. Esc stops.", ()))
        return card

    # The screens.

    @staticmethod
    def _size_of(display: Display) -> tuple[str, str] | None:
        """In centimetres, as the form shows it."""
        size = monitor_size(display)
        return (f"{size[0] / 10:g}", f"{size[1] / 10:g}") if size else None

    def _screens_changed(self) -> bool:
        """Look again. The form then shows the size of what is the main screen now."""
        found = connected_displays()
        if not found:
            return False  # Windows can fail to say for a moment.
        main = next((display for display in found if display.primary), found[0])
        size = self._size_of(main)
        other_monitor = size not in (None, self.known_size)
        if found == self.displays and not other_monitor:
            return False
        if main != self.main or other_monitor:
            self.known_size = size
            for field, text in zip((self.width_cm, self.height_cm), size or ("", "")):
                field.setText(text)
        self.displays, self.main = found, main
        return True

    # A run.

    def _start(self) -> None:
        if self._screens_changed():
            self.message.setText(SCREENS_CHANGED)
            return
        distance, width, height = (number(field.text(), limits) for field, limits in (
            (self.distance, DISTANCES), (self.width_cm, SIZES), (self.height_cm, SIZES)))
        if distance is None or width is None or height is None:
            self.message.setText("Fill in the distance and the size of the screen, in centimetres.")
            return
        if self.kind.currentIndex() < 0:
            self.message.setText("Choose what kind of run this is.")
            return
        self.distance_mm, self.size_mm = distance * 10, (width * 10, height * 10)
        try:
            self._claim_cameras()
            setup = read_setup(self.data, self.world)
        except NotReady as error:
            self._stop(str(error))
            return
        self.camera_mode = setup.camera_mode
        self.stage.CAPTION = ("Move your head a little, as you normally would, and keep looking at the dot"
                              if self.kind.currentData() == "head_moves" else ScreenFitStage.CAPTION)
        self.run = AccuracyRun(setup, self.displays, ReferencePresenter(Idle(), self.stage))
        self.message.setText("Looking for your eyes. Put the glasses on and look at the screen.")
        self.start.setEnabled(False)
        self._next_screens = time.monotonic() + self.SCREENS_S
        self.timer.start(self.TICK_MS)

    def _claim_cameras(self) -> None:
        """Hold what EyeTrack holds while it runs, so that the two never use the cameras together."""
        if self.world is not None:
            return
        claim = QSharedMemory(instance_name(None))
        if not claim.create(1):
            raise NotReady(RUNNING)
        self._claim = claim

    def tick(self) -> None:
        run = self.run
        if run is None:
            return
        run.tick()
        if run.state == "done" or time.monotonic() >= self._next_screens:
            self._next_screens = time.monotonic() + self.SCREENS_S
            if self._screens_changed():
                self._stop(SCREENS_CHANGED_MIDWAY)
                return
        if run.state == "failed":
            self._stop(run.problem)
        elif run.state == "done":
            self._finish(run)
        elif run.state == "dots":
            if not self.stage.active:
                self.stage.open()
            self.stage.set_progress(run.dots.index + run.dots.captured, len(PLACES), "capture")

    def _stop(self, message: str) -> None:
        """Close the dots and the cameras, and let EyeTrack be opened again."""
        self.timer.stop()
        self.stage.close()
        run, self.run = self.run, None
        if run is not None:
            run.close()
        if self._claim is not None:
            self._claim.detach()
            self._claim = None
        self.message.setText(message)
        self.start.setEnabled(True)
        self.activateWindow()

    def _finish(self, run: AccuracyRun) -> None:
        typed = self.width_cm.text(), self.height_cm.text()
        made = make_run({
            "simulated": run.simulated, "label": self.kind.currentData(),
            "screen_px": (self.main.width, self.main.height), "screen_mm": self.size_mm,
            "screen_size_from": "windows" if typed == self.known_size else "typed", "distance_mm": self.distance_mm,
            "camera_mode": self.camera_mode, "fit": run.fit_id, "correction_px": run.correction_px,
            "would_doubt": run.would_doubt}, run.looks, run.replay)
        try:
            save_run(self.results, made)
        except OSError as error:
            self._stop(f"This result could not be saved: {error}")
        else:
            self._stop("")
        self._show_report([made], load_runs(self.results, simulated=run.simulated))

    # The result.

    def _show_report(self, newest: Sequence[Run], runs: Sequence[Run]) -> None:
        page = QWidget()
        body = QVBoxLayout(page)
        body.setContentsMargins(0, 8, 8, 0)
        body.setSpacing(10)
        for run in newest:
            body.addWidget(Label(headline(run), size=24, display=True, wrap=True))
            for line in remarks(run):
                body.addWidget(Label(line, size=14, wrap=True))
            body.addWidget(table(score_rows(run)))
            for line in filter(None, (shift_note(run), MEANINGS)):
                body.addWidget(Label(line, size=13, role="muted", wrap=True))
            body.addWidget(Label("By part of the screen", size=14))
            body.addWidget(table(area_rows(run), titles=False))
        if runs:
            body.addWidget(Label("Your runs, the newest first", size=14))
            body.addWidget(table(run_rows(runs[-RUNS_SHOWN:])))
            body.addWidget(Label(f"Numbers only, saved in {self.results}", size=13, role="muted", wrap=True))
        body.addStretch()
        self.report.setWidget(page)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._stop("")
        event.accept()
