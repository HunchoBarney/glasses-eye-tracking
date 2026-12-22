"""Setup window: first run, Check fit, Match eyes and Fit to screen.

onboarding.SetupFlow decides what happens and setup_pages show it. This
window turns the pages, runs the footer and helps when the cameras fail.
"""
from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, NamedTuple

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import QFrame, QHBoxLayout, QPushButton, QScrollArea, QStackedWidget, QVBoxLayout, QWidget

from ..errors import FaultCode
from ..onboarding import SetupFlow
from . import theme
from .fit_options import FitOptions
from .setup_pages import ConnectPage, DonePage, FitPage, Footer, MatchPage, ScreenPage
from .widgets import Label, Wordmark, button, matrix

if TYPE_CHECKING:
    from PySide6.QtCore import QSize
    from PySide6.QtGui import QCloseEvent, QKeyEvent, QPaintEvent, QResizeEvent

    from ..eye_views import EyeView
    from ..onboarding import Mode
    from .app import TrayApp
    from .setup_pages import Page

TITLES: dict[Mode, str] = {"setup": "EyeTrack setup", "fit": "EyeTrack · Check fit",
                           "match": "EyeTrack · Match eyes", "screen": "EyeTrack · Fit to screen"}
CAMERA_PROBLEMS: dict[FaultCode | None, str] = {
    FaultCode.CAMERA_BUSY: "Another app may be using a camera. Close it, or try another USB port.",
    FaultCode.CAMERA_DENIED: "Windows is blocking the cameras. Turn on camera access for desktop apps in "
                             "Windows settings.",
    FaultCode.SETTINGS_BUSY: "Another app may be using the saved camera settings.",
}


class Pages(QStackedWidget):
    def minimumSizeHint(self) -> QSize:
        page = self.currentWidget()
        return page.minimumSizeHint() if page else super().minimumSizeHint()

    def heightForWidth(self, width: int) -> int:
        page = self.currentWidget()
        return page.heightForWidth(width) if page else -1


class Countdown(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(48, 48)
        self.progress = 0.0
        self.remaining = 3

    def show_left(self, left_ns: int, total_ns: int) -> None:
        self.progress = min(1, 1 - left_ns / total_ns)
        self.remaining = max(1, math.ceil(left_ns / 1e9))
        self.setAccessibleName(f"Starting in {self.remaining} seconds")
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        p = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        for index in range(24):
            angle = math.tau * index / 24
            painter.setBrush(QColor(theme.SIGNAL if index < self.progress * 24 else p.border))
            painter.drawEllipse(QPointF(24 + 21 * math.sin(angle), 24 - 21 * math.cos(angle)), 2, 2)
        matrix(painter, str(self.remaining), QPointF(24, 24), 2.8, p.text)


class Recovery(NamedTuple):
    """Stands in for the page's words and button while the cameras are paused, failed or silent."""
    command: str
    heading: str
    lead: str
    footer: Footer


class SetupWindow(QWidget):
    closed = Signal()

    def __init__(self, shell: TrayApp, *, mode: Mode = "setup", name: str = "", automatic: bool = False,
                 saved_fit: bool = False) -> None:
        super().__init__(None, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setObjectName("window")
        self.setWindowTitle(TITLES[mode])
        self.setMinimumSize(544, 360)
        area = self.screen().availableGeometry()
        self.resize(min(704, area.width() - 32), min(544, area.height() - 60))
        self.shell, self.env = shell, shell.setup
        self.automatic = automatic
        """Opened by the app, so it also closes itself when it is no longer needed."""
        self.flow = SetupFlow(shell.setup, mode=mode, name=name)
        self.options = FitOptions(self.flow, shell.setup, saved_fit=saved_fit)
        self._shown_step = ""
        """The page in view. Empty before the first one."""
        self.pages: dict[str, Page] = self._build_pages(after_reconnect=automatic and saved_fit)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addLayout(self._build_top())
        root.addWidget(self._build_middle(), 1)
        root.addLayout(self._build_footer())
        self.tick(time.monotonic_ns())

    def _build_pages(self, *, after_reconnect: bool) -> dict[str, Page]:
        flow, env, options, shell = self.flow, self.env, self.options, self.shell
        connect = self.connect_page = ConnectPage(flow, env, options,
                                                  opens_at_login=shell.preferences.starts_with_windows())
        connect.retry.clicked.connect(self._rescan)
        match = self.match_page = MatchPage(flow, env, after_reconnect=after_reconnect)
        match.chosen.connect(self._choose)
        fit = self.fit_page = FitPage(flow, env, options)
        fit.pupil_chosen.connect(self._select_pupil)
        return {"connect": connect, "match": match, "fit": fit, "screen": ScreenPage(flow, env, options),
                "done": DonePage(flow, env)}

    def _build_top(self) -> QHBoxLayout:
        top = self.top = QHBoxLayout()
        top.setContentsMargins(26, 14, 20, 8)
        top.addWidget(Wordmark())
        top.addStretch()
        self.back = button("Back", "ghost", "left")
        self.back.clicked.connect(self._back)
        self.review = button("Eye views", "ghost", "eye")
        self.review.clicked.connect(self._toggle_views)
        self.rename = button("Add name", "ghost", "person")
        self.rename.setAccessibleName("Add an optional wearer name")
        self.rename.clicked.connect(self._edit_name)
        for item in self.back, self.review, self.rename:
            top.addWidget(item)
        return top

    def _build_middle(self) -> QScrollArea:
        self.stack = Pages()
        for page in self.pages.values():
            self.stack.addWidget(page)
        self.scroll_area = QScrollArea()
        self.scroll_area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setWidget(self.stack)
        return self.scroll_area

    def _build_footer(self) -> QVBoxLayout:
        self.footer = QVBoxLayout()
        self.footer.setContentsMargins(26, 18, 26, 22)
        self.footer.setSpacing(12)
        for picker in self.options.pickers:
            picker.changed.connect(self._option_changed)
        self.footer.addLayout(self.options.row)
        self.note = Label("", size=13, role="muted", wrap=True)
        self.note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.footer.addWidget(self.note)
        self.next = button("Continue", "accent")
        self.next.setStyleSheet("min-height: 34px; border-radius: 24px; padding: 5px 26px;")
        self.next.setMinimumWidth(166)
        self.next.clicked.connect(self._next)
        action_font = theme.font(14, QFont.Weight.DemiBold)
        action_font.setCapitalization(QFont.Capitalization.AllUppercase)
        action_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.2)
        self.next.setFont(action_font)
        self.countdown = Countdown()
        self.starting = Label("Starting soon", size=16, weight=QFont.Weight.DemiBold)
        action = QHBoxLayout()
        action.setSpacing(12)
        for item in self.countdown, self.starting, self.next:
            action.addWidget(item)
        self.footer.addLayout(action)
        return self.footer

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        compact = self.height() < 450
        self.top.setContentsMargins(24, 5 if compact else 14, 16, 2 if compact else 8)
        self.footer.setContentsMargins(24, 4 if compact else 14, 24, 8 if compact else 22)
        self.footer.setSpacing(4 if compact else 10)
        scope, method, restore = self.options.pickers
        needed = scope.width() + max(method.width(), restore.width()) + self.footer.spacing()
        self.options.row.setDirection(QHBoxLayout.Direction.TopToBottom if needed > self.width() - 48 else
                                      QHBoxLayout.Direction.LeftToRight)
        self._size_note()
        for page in self.pages.values():
            page.set_compact(compact)

    # Updates -------------------------------------------------------------

    def tick(self, now_ns: int) -> None:
        flow, controller = self.flow, self.env.controller
        flow.follow_cameras(controller.cameras.runtime_id, "paused" if self.shell.paused else controller.cameras.state)
        if self._not_needed():
            self.close()
            return
        flow.tick(now_ns)
        try:
            found = self._found_fit_for_other_mode()
        except OSError:
            return  # The wearer's file is busy. Stay on this page until it says which fits there are.
        if found:
            self.close()
            self.shell.open_flyout()
            return
        if flow.finished:
            self.close()
            return
        self._show_step(now_ns)

    def _not_needed(self) -> bool:
        flow = self.flow
        if flow.successful and flow.interrupted:
            return True
        return (self.automatic and flow.step == "screen" and flow.screen_phase == "intro"
                and self.env.assignment_confirmed() and self.env.has_mapping())

    def _found_fit_for_other_mode(self) -> bool:
        """The eyes are matched and the saved fit only needs the other camera mode. The flyout offers it."""
        return (self.flow.mode == "match" and self.flow.step == "fit" and self._shown_step == "match"
                and self.shell.camera_mode.saved() is not None)

    def _can_review(self) -> bool:
        """The eye views can be opened from the screen step."""
        return self.flow.can_start_dots and self.env.assignment_confirmed() and not self.options.using_saved

    def _show_step(self, now_ns: int) -> None:
        flow = self.flow
        if not self._can_review():
            flow.hide_views()
        shown = "fit" if flow.reviewing else flow.step
        if shown != self._shown_step:
            self._turn_to(shown)
        self.options.refresh()
        step, footer = flow.step, self.pages[flow.step].refresh(now_ns)
        if flow.step != step:  # The countdown ran out and the dots began.
            footer = self.pages[flow.step].refresh(now_ns)
        if flow.reviewing and footer:
            self.fit_page.review(ready=footer.enabled, dots_lead=self.pages["screen"].lead.text())
        if recovery := self._recovery():
            self.pages[self._shown_step].heading.setText(recovery.heading)
            self.pages[self._shown_step].lead.setText(recovery.lead)
            footer = recovery.footer
        self._show_top()
        self._show_footer(footer)
        self._show_countdown(now_ns)
        self._keep_in_front()

    def _turn_to(self, step: str) -> None:
        if self._shown_step:
            self.pages[self._shown_step].release_views()
        self._shown_step = step
        self.stack.setCurrentWidget(self.pages[step])
        self.scroll_area.verticalScrollBar().setValue(0)
        self.stack.updateGeometry()
        self.stack.setFocus()

    def _keep_in_front(self) -> None:
        """Out of the way while the dots run, and back when they are done."""
        if self.flow.step == "screen" and self.flow.screen_phase == "running":
            self.hide()
        elif not self.isVisible() and self.shell.setup_window is self:
            self.show()
            self.raise_()
            self.activateWindow()

    def _show_top(self) -> None:
        flow = self.flow
        self.rename.setVisible(flow.step == "connect")
        caption = self.connect_page.name_caption
        self.rename.setText(caption)
        self.rename.setAccessibleName(caption)
        self.review.setVisible(self._can_review())
        self.review.setText("Hide views" if flow.reviewing else "Eye views")

    def _show_footer(self, footer: Footer | None) -> None:
        if footer is None:
            return
        flow = self.flow
        if footer.note != self.note.text():
            self.note.setText(footer.note)
            self._size_note()
        self.back.setVisible(footer.back and flow.step != flow.steps[0] and not flow.return_to)
        self.next.setVisible(bool(footer.next_text))
        self.next.setText(footer.next_text or "")
        self.next.setEnabled(footer.enabled)

    def _size_note(self) -> None:
        self.note.setFixedHeight(self.note.heightForWidth(self.width() - 48))

    def _show_countdown(self, now_ns: int) -> None:
        counting = self.flow.ready_since is not None
        if counting:
            self.countdown.show_left(self.flow.countdown_left_ns(now_ns), self.flow.COUNTDOWN_NS)
        self.countdown.setVisible(counting)
        self.starting.setVisible(counting)
        if self.next.property("counting") != counting:
            self.next.setProperty("counting", counting)
            self.next.setMinimumWidth(116 if counting else 166)
            self.next.style().unpolish(self.next)
            self.next.style().polish(self.next)

    def _recovery(self) -> Recovery | None:
        trouble = self.flow.trouble
        if trouble is None:
            return None
        if trouble == "paused":
            return Recovery("resume", "Tracking paused", "Resume when you’re ready.",
                            Footer("Tracking is paused", "Resume tracking"))
        advice = ("Check the cable and close other camera apps. We’ll retry automatically." if trouble == "failed" else
                  "Check both USB plugs, then reconnect.")
        fault = self.env.controller.fault
        problem = CAMERA_PROBLEMS.get(fault.code if fault else None,
                                      "We need two live pictures. One or both cameras aren’t sending images.")
        return Recovery("reconnect", "Check the eye cameras", problem, Footer(advice, "Reconnect now"))

    # Actions -------------------------------------------------------------

    def _option_changed(self, _value: str) -> None:
        self.flow.explain(None)
        self.automatic = False
        self.tick(time.monotonic_ns())

    def _toggle_views(self) -> None:
        self.flow.toggle_review()
        self.tick(time.monotonic_ns())

    def _edit_name(self) -> None:
        if not self.connect_page.toggle_name():
            self.next.setFocus()
        self.tick(time.monotonic_ns())

    def _rescan(self) -> None:
        self.flow.rescan()
        self.tick(time.monotonic_ns())

    def _next(self) -> None:
        if recovery := self._recovery():
            self.shell.do(recovery.command)
            return
        if not self.options.outdated:
            if not self.next.isEnabled():
                return
            self.flow.explain(None)
            try:
                self.pages[self.flow.step].press_next()
            except (ValueError, RuntimeError, OSError) as error:
                self.flow.explain(str(error))
        self.tick(time.monotonic_ns())

    def _back(self) -> None:
        self.flow.explain(None)
        self.flow.back()
        if self.flow.step == "connect" and not self.env.has_mapping():
            self.shell.suspend_setup()
        self.tick(time.monotonic_ns())

    def _choose(self, role: str) -> None:
        if self.flow.session != self.env.controller.cameras.runtime_id:
            return
        try:
            self.match_page.choose(role)
        except (ValueError, RuntimeError, OSError) as error:
            self.flow.explain(str(error))
        self.tick(time.monotonic_ns())

    def _select_pupil(self, view: EyeView, x: float, y: float) -> None:
        if self.flow.session != self.env.controller.cameras.runtime_id:
            return
        try:
            self.env.select_pupil(view, x, y)
            self.flow.reset_camera_evidence()
            self.flow.explain(None)
        except (ValueError, RuntimeError) as error:
            self.shell.notices.notify("Pupil not changed", str(error), kind="warning")

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close()
        elif (self.flow.step == "match" and not event.isAutoRepeat() and
              event.key() in (Qt.Key.Key_1, Qt.Key.Key_2)):
            self._choose("left_eye" if event.key() == Qt.Key.Key_1 else "right_eye")
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not event.isAutoRepeat():
            focused = self.focusWidget()
            if isinstance(focused, QPushButton):
                focused.click()
            else:
                self._next()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:
        for page in self.pages.values():
            page.release_views()
        super().closeEvent(event)
        self.closed.emit()
