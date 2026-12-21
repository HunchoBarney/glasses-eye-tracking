"""EyeTrack: system font, warm surfaces, one signal accent, light
and dark following the system. Every widget reads colours from current()."""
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


LIGHT = Palette(False, bg="#f3f2ee", surface="#fffefa", raised="#faf9f5", hover="#eae9e3",
                border="#d9d8d1", text="#1c1d1a", muted="#565852", faint="#666861",
                accent="#b83f08", on_accent="#ffffff", success="#176349", warning="#835000",
                danger="#ad2922", neutral="#61645e")
DARK = Palette(True, bg="#1c1d1b", surface="#272825", raised="#222320", hover="#373934",
               border="#42443f", text="#f9f8f2", muted="#c4c6be", faint="#a5a79e",
               accent="#ff9058", on_accent="#24180e", success="#76dab0", warning="#ffce78",
               danger="#ff9d94", neutral="#b7b9b2")

_current = LIGHT
_forced = None


def current():
    return _current


def force(scheme):
    """'light', 'dark' or None (follow the system); used for renders."""
    global _forced
    _forced = scheme
    refresh()


def refresh():
    global _current
    app = QGuiApplication.instance()
    dark = _forced == "dark" if _forced else bool(
        app and app.styleHints().colorScheme() == Qt.ColorScheme.Dark)
    _current = DARK if dark else LIGHT
    return _current


FAMILIES = ("Segoe UI Variable Text", "Segoe UI Variable", "Segoe UI")


@lru_cache(maxsize=2)
def _family(display):
    families = set(QFontDatabase.families())
    names = (("Segoe UI Variable Display",) if display else ()) + FAMILIES
    return next((name for name in names if name in families), None)


def font(pixels=14, weight=QFont.Weight.Normal, display=False):
    family = _family(display)
    value = QFont(family) if family else QFont()
    value.setPixelSize(pixels)
    value.setWeight(weight)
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
    QLabel[role="key"] {{ border: 1px solid {p.border}; border-bottom: 2px solid {p.border};
                         border-radius: 5px; padding: 3px 8px; background: {p.raised}; }}
    QWidget#rail {{ background: {p.raised}; border-right: 1px solid {p.border}; }}
    QFrame[role="card"] {{ background: {p.surface}; border: 1px solid {p.border}; border-radius: 8px; }}
    QFrame[role="row"] {{ background: transparent; border: none; border-top: 1px solid {p.border}; }}
    QFrame[role="row"][first="true"] {{ border-top: none; }}
    QFrame[role="divider"] {{ background: {p.border}; border: none; max-height: 1px; min-height: 1px; }}
    QFrame[role="footer"] {{ background: {p.raised}; border-top: 1px solid {p.border}; }}
    QFrame[role="steps"] {{ background: {p.bg}; border-bottom: 1px solid {p.border}; }}
    QPushButton {{ background: {p.surface}; color: {p.text}; border: 1px solid {p.border};
                   border-radius: 6px; padding: 7px 13px; min-height: 20px; }}
    QPushButton:hover {{ background: {p.hover}; }}
    QPushButton:pressed {{ background: {p.bg}; }}
    QPushButton:disabled {{ color: {p.faint}; }}
    QPushButton:focus {{ border: 1px solid {p.accent}; }}
    QPushButton[kind="accent"] {{ background: {p.accent}; color: {p.on_accent}; border: 1px solid {p.accent}; }}
    QPushButton[kind="accent"]:hover {{ background: {QColor(p.accent).lighter(108).name()}; }}
    QPushButton[kind="accent"]:disabled {{ background: {p.hover}; border-color: {p.border}; color: {p.muted}; }}
    QPushButton[kind="ghost"] {{ background: transparent; border: 1px solid transparent; }}
    QPushButton[kind="ghost"]:hover {{ background: {p.hover}; }}
    QPushButton[kind="danger"] {{ background: {p.danger}; color: {p.on_accent}; border: 1px solid {p.danger}; }}
    QPushButton[kind]:focus, QComboBox:focus {{ border: 2px solid {p.text}; }}
    QLineEdit {{ background: {p.surface}; border: 1px solid {p.border}; border-bottom: 1px solid {p.faint};
                 border-radius: 6px; padding: 6px 10px; selection-background-color: {p.accent}; selection-color: {p.on_accent}; }}
    QLineEdit:focus {{ border-bottom: 2px solid {p.accent}; }}
    QComboBox {{ background: {p.surface}; border: 1px solid {p.border}; border-radius: 6px; padding: 5px 10px; }}
    QComboBox QAbstractItemView {{ background: {p.surface}; border: 1px solid {p.border}; selection-background-color: {p.hover}; selection-color: {p.text}; }}
    QScrollArea {{ background: transparent; border: none; }}
    QScrollArea > QWidget > QWidget {{ background: transparent; }}
    QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
    QScrollBar::handle:vertical {{ background: {p.faint}; border-radius: 3px; min-height: 30px; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
    QToolTip {{ background: {p.surface}; color: {p.text}; border: 1px solid {p.border}; padding: 4px 8px; }}
    """
