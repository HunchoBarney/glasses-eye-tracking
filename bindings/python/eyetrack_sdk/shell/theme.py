"""System typography and neutral surfaces for the desktop app."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication


@dataclass(frozen=True)
class Palette:
    dark: bool
    bg: str
    surface: str
    raised: str
    hover: str
    border: str
    text: str
    muted: str
    faint: str
    accent: str
    on_accent: str
    success: str
    warning: str
    danger: str
    neutral: str

    def color(self, name, alpha=None):
        value = QColor(getattr(self, name, name))
        if alpha is not None:
            value.setAlphaF(alpha)
        return value

    def status(self, name):
        return {"success": self.success, "warning": self.warning, "danger": self.danger,
                "info": self.accent, "accent": self.accent}.get(name, self.neutral)


SIGNAL = "#ed232c"
LIGHT = Palette(False, bg="#efefed", surface="#ffffff", raised="#e4e4e2", hover="#d7d7d5",
                border="#c4c4c2", text="#111111", muted="#505050", faint="#595959",
                accent="#af1019", on_accent="#ffffff", success="#111111", warning="#af1019",
                danger="#af1019", neutral="#505050")
DARK = Palette(True, bg="#000000", surface="#1c1c1c", raised="#292929", hover="#363636",
               border="#484848", text="#f5f5f5", muted="#bdbdbd", faint="#a9a9a9",
               accent="#ff777c", on_accent="#000000", success="#f5f5f5", warning="#ff777c",
               danger="#ff777c", neutral="#bdbdbd")

_current = DARK
_forced = None


def current():
    return _current


def force(scheme):
    """Override the saved appearance while rendering."""
    global _forced
    _forced = scheme
    refresh()


def refresh(appearance="dark"):
    global _current
    app = QGuiApplication.instance()
    scheme = _forced or appearance
    dark = scheme == "dark" or (scheme == "system" and app and
                                app.styleHints().colorScheme() == Qt.ColorScheme.Dark)
    _current = DARK if dark else LIGHT
    return _current


FAMILIES = ("Arial", "Helvetica Neue", "Segoe UI", "DejaVu Sans")


@lru_cache(maxsize=2)
def _family(display):
    families = set(QFontDatabase.families())
    names = (("Cambria", "Georgia", "Times New Roman", "DejaVu Serif") if display else ()) + FAMILIES
    return next((name for name in names if name in families), None)


def font(pixels=14, weight=QFont.Weight.Normal, display=False):
    family = _family(display)
    value = QFont(family) if family else QFont()
    value.setPixelSize(pixels)
    value.setWeight(QFont.Weight.Normal if display else weight)
    if display:
        value.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, -pixels * .025)
    value.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return value


def stylesheet(p=None):
    p = p or current()
    return f"""
    QWidget#window {{ background: {p.bg}; }}
    QWidget {{ color: {p.text}; }}
    QLabel {{ background: transparent; }}
    QLabel:disabled {{ color: {p.faint}; }}
    QLabel[role="muted"] {{ color: {p.muted}; }}
    QLabel[role="faint"] {{ color: {p.faint}; }}
    QLabel[role="error"] {{ color: {p.danger}; }}
    QLabel[role="warning"] {{ color: {p.warning}; }}
    QLabel[role="accent"] {{ color: {p.accent}; }}
    QLabel[role="inverse"] {{ color: {p.bg}; }}
    QLabel[role="key"] {{ border-radius: 13px; padding: 6px 13px; background: {p.raised}; }}
    QWidget#rail {{ background: {p.bg}; }}
    QFrame[role="card"] {{ background: {p.surface}; border: none; border-radius: 16px; }}
    QFrame[role="tile"] {{ background: {p.surface}; border: none; border-radius: 8px; }}
    QFrame[role="row"] {{ background: transparent; border: none; border-top: 2px solid {p.bg}; }}
    QFrame[role="row"][first="true"] {{ border-top: none; }}
    QFrame[role="divider"] {{ background: {p.border}; border: none; max-height: 1px; min-height: 1px; }}
    QPushButton {{ background: {p.raised}; color: {p.text}; border: 2px solid transparent; outline: none;
                   border-radius: 17px; padding: 5px 15px; min-height: 20px; }}
    QPushButton:hover {{ background: {p.hover}; }}
    QPushButton:pressed {{ background: {p.border}; }}
    QPushButton:disabled {{ color: {p.faint}; }}
    QPushButton[kind="accent"], QPushButton[kind="danger"] {{ background: #dc1822; color: white; }}
    QPushButton[kind="accent"]:hover, QPushButton[kind="danger"]:hover {{ background: #c3141d; }}
    QPushButton[kind="accent"]:pressed, QPushButton[kind="danger"]:pressed {{ background: #a60d15; }}
    QPushButton[kind="accent"][counting="true"] {{ background: {p.raised}; color: {p.text}; }}
    QPushButton[kind="accent"][counting="true"]:hover {{ background: {p.hover}; }}
    QPushButton[kind="accent"][counting="true"]:pressed {{ background: {p.border}; }}
    QPushButton[kind="choice"] {{ padding: 6px 36px; min-height: 26px; border-radius: 21px; background: {p.surface}; }}
    QPushButton[kind="choice"] QLabel {{ background: {p.text}; border-radius: 15px; padding: 0; color: {p.bg}; }}
    QPushButton[kind="choice"]:hover {{ background: {p.text}; color: {p.bg}; }}
    QPushButton[kind="choice"]:pressed {{ background: {p.muted}; color: {p.bg}; }}
    QPushButton[kind="accent"]:disabled {{ background: {p.hover}; color: {p.faint}; }}
    QPushButton[kind="ghost"] {{ background: transparent; color: {p.muted}; }}
    QPushButton[kind="ghost"]:hover {{ background: {p.hover}; color: {p.text}; }}
    QPushButton[kind="ghost"]:pressed {{ background: {p.border}; }}
    QPushButton:focus, QPushButton[kind]:focus, QComboBox:focus {{ border: 2px solid {p.accent}; }}
    QPushButton[kind="accent"]:focus, QPushButton[kind="danger"]:focus {{ border: 2px solid {p.text}; }}
    QMenu {{ background: {p.surface}; border: 1px solid {p.border}; padding: 6px; }}
    QMenu::item {{ padding: 8px 20px; border-radius: 12px; }}
    QMenu::item:selected {{ background: {p.text}; color: {p.bg}; }}
    QMenu::item:disabled {{ color: {p.faint}; }}
    QMenu::separator {{ height: 2px; background: {p.bg}; margin: 4px; }}
    QLineEdit {{ background: {p.surface}; border: 1px solid {p.border}; border-bottom: 1px solid {p.faint};
                 border-radius: 6px; padding: 6px 10px; selection-background-color: {p.accent}; selection-color: {p.on_accent}; }}
    QLineEdit:focus {{ border-bottom: 2px solid {p.accent}; }}
    QComboBox {{ background: {p.raised}; border: 1px solid transparent; border-radius: 14px; padding: 6px 10px; }}
    QComboBox QAbstractItemView {{ background: {p.surface}; border: 1px solid {p.border}; selection-background-color: {p.hover}; selection-color: {p.text}; }}
    QScrollArea {{ background: transparent; border: none; }}
    QScrollArea > QWidget > QWidget {{ background: transparent; }}
    QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
    QScrollBar::handle:vertical {{ background: {p.faint}; border-radius: 3px; min-height: 30px; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
    QToolTip {{ background: {p.surface}; color: {p.text}; border: 1px solid {p.border}; padding: 4px 8px; }}
    """
