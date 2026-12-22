"""The Settings window: the list of pages on the left and the open page beside it."""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QApplication, QFrame, QHBoxLayout, QPushButton, QScrollArea, QVBoxLayout, QWidget

from . import theme
from .settings_pages import CamerasPage, DiagnosticsPage, DotPage, GeneralPage, ShortcutsPage, WearersPage
from .widgets import Icon, Label, Wordmark

if TYPE_CHECKING:
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QCloseEvent, QEnterEvent, QHideEvent, QKeyEvent, QMouseEvent, QPaintEvent, QShowEvent

    from .app import TrayApp
    from .settings_pages import SettingsPage


class Entry(NamedTuple):
    title: str
    icon: str
    page: type[SettingsPage]


PAGES = {"general": Entry("General", "sliders", GeneralPage), "dot": Entry("Gaze dot", "orbit", DotPage),
         "shortcuts": Entry("Shortcuts", "keyboard", ShortcutsPage), "wearers": Entry("Wearers", "person", WearersPage),
         "cameras": Entry("Cameras", "camera", CamerasPage),
         "privacy": Entry("Diagnostics", "shield", DiagnosticsPage)}


class NavItem(QWidget):
    clicked = Signal(str)

    def __init__(self, key: str, text: str, icon_name: str) -> None:
        super().__init__()
        self.key, self.selected, self._hover = key, False, False
        self.setFixedHeight(44)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(text)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 0, 8, 0)
        layout.setSpacing(16)
        self.icon = Icon(icon_name, 18)
        self.label = Label(text, size=15)
        layout.addWidget(self.icon)
        layout.addWidget(self.label, 1)

    def select(self, selected: bool) -> None:
        self.selected = selected
        self.icon.set(color="bg" if selected else "text")
        self.setAccessibleDescription("Selected" if selected else "")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus if selected else Qt.FocusPolicy.ClickFocus)
        self.update()

    def enterEvent(self, _event: QEnterEvent) -> None:
        self._hover = True
        self.update()

    def leaveEvent(self, _event: QEvent) -> None:
        self._hover = False
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit(self.key)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Space, Qt.Key.Key_Enter):
            self.clicked.emit(self.key)
        elif event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up):
            keys = list(PAGES)
            index = keys.index(self.key) + (1 if event.key() == Qt.Key.Key_Down else -1)
            self.clicked.emit(keys[index % len(keys)])
        else:
            super().keyPressEvent(event)

    def paintEvent(self, _event: QPaintEvent) -> None:
        p = theme.current()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(theme.SIGNAL), 2) if self.hasFocus() else Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p.hover if self._hover else p.surface))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 8, 8)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p.text if self.selected else p.raised))
        painter.drawEllipse(QPointF(21, 22), 16, 16)


class SettingsWindow(QWidget):
    closed = Signal()

    def __init__(self, app: TrayApp, page: str = "general") -> None:
        super().__init__(None, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setObjectName("window")
        self.app = app
        self.setWindowTitle("EyeTrack settings")
        self.setMinimumSize(650, 410)
        area = QApplication.primaryScreen().availableGeometry()
        self.resize(min(848, area.width() - 32), min(640, area.height() - 60))
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_sidebar())
        self.scroll_area = QScrollArea()
        self.scroll_area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        root.addWidget(self.scroll_area, 1)
        self.page = ""
        """The key of the open page."""
        self.body: SettingsPage
        self._positions: dict[str, int] = {}
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.show_page(page)

    def _build_sidebar(self) -> QWidget:
        layout = QVBoxLayout()
        layout.setContentsMargins(12, 20, 12, 18)
        layout.setSpacing(1)
        brand = QHBoxLayout()
        brand.setContentsMargins(6, 0, 0, 12)
        brand.addWidget(Wordmark())
        brand.addStretch()
        layout.addLayout(brand)
        self.nav: dict[str, NavItem] = {}
        for key, entry in PAGES.items():
            item = self.nav[key] = NavItem(key, entry.title, entry.icon)
            item.clicked.connect(self.show_page)
            layout.addWidget(item)
        layout.addStretch(1)
        self.identity = Label("", size=14, weight=QFont.Weight.DemiBold, wrap=True)
        self.mode = Label("", size=13, role="muted")
        for label in self.identity, self.mode:
            label.setContentsMargins(16, 0, 6, 0)
            layout.addWidget(label)
        self.sidebar = QWidget()
        self.sidebar.setObjectName("rail")
        self.sidebar.setFixedWidth(184)
        self.sidebar.setLayout(layout)
        return self.sidebar

    def showEvent(self, event: QShowEvent) -> None:
        self.timer.start(500)
        super().showEvent(event)

    def hideEvent(self, event: QHideEvent) -> None:
        self.timer.stop()
        super().hideEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:
        super().closeEvent(event)
        self.closed.emit()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        focused = self.focusWidget()
        if event.key() == Qt.Key.Key_Escape:
            self.close()
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and isinstance(focused, QPushButton):
            if not event.isAutoRepeat():
                focused.click()
        else:
            super().keyPressEvent(event)

    def narrowest_page(self) -> int:
        """The width a page always has, with the window at its smallest and the scroll bar shown."""
        return self.minimumWidth() - self.sidebar.width() - self.scroll_area.verticalScrollBar().sizeHint().width()

    def show_page(self, key: str) -> None:
        if self.page:
            self._positions[self.page] = self.scroll_area.verticalScrollBar().value()
        self.page = key
        for name, item in self.nav.items():
            item.select(name == key)
        self.nav[key].setFocus()
        self.body = PAGES[key].page(PAGES[key].title, self)
        previous = self.scroll_area.takeWidget()
        if previous is not None:
            previous.hide()
            previous.deleteLater()
        self.scroll_area.setWidget(self.body)
        self.scroll_area.verticalScrollBar().setValue(self._positions.get(key, 0))
        self.refresh()

    def scroll_to_top(self) -> None:
        self.scroll_area.verticalScrollBar().setValue(0)

    def refresh(self) -> None:
        app = self.app
        name = app.wearers.name or "No wearer selected"
        metrics = self.identity.fontMetrics()
        width = 240 if all(metrics.horizontalAdvance(part) <= 133 for part in name.split()) else 133
        self.identity.setText(metrics.elidedText(name, Qt.TextElideMode.ElideRight, width))
        self.identity.setToolTip(name)
        mode = "Paused" if app.paused else "Head preview" if app.head_movement.current() else "Eyes only"
        self.mode.setText(f"{mode}  ·  {app.camera_mode.label()}")
        if self.body.outdated:
            self.show_page(self.page)
        else:
            self.body.refresh()
