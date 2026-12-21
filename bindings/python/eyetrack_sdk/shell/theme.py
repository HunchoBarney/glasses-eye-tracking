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


LIGHT = Palette(False, bg="#fafafa", surface="#ffffff", raised="#eff0f1", hover="#e5e6e8",
                border="#dadcdf", text="#161719", muted="#555960", faint="#656970",
                accent="#ba4100", on_accent="#ffffff", success="#087255", warning="#944500",
                danger="#bc3026", neutral="#60656a")
DARK = Palette(True, bg="#17181a", surface="#252629", raised="#202124", hover="#343539",
               border="#3d3f43", text="#f7f8fa", muted="#bdc0c6", faint="#a1a5ac",
               accent="#ff824a", on_accent="#18191a", success="#6ce2b1", warning="#ffb175",
               danger="#ff9489", neutral="#b5b8be")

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
    if display:
        value.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, -pixels * .035)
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
    QWidget#rail {{ background: {p.raised}; }}
    QFrame[role="card"] {{ background: {p.surface}; border: none; border-radius: 14px; }}
    QFrame[role="row"] {{ background: transparent; border: none; border-top: 1px solid {p.border}; }}
    QFrame[role="row"][first="true"] {{ border-top: none; }}
    QFrame[role="divider"] {{ background: {p.border}; border: none; max-height: 1px; min-height: 1px; }}
    QPushButton {{ background: {p.raised}; color: {p.text}; border: 2px solid transparent; outline: none;
                   border-radius: 10px; padding: 5px 13px; min-height: 20px; }}
    QPushButton:hover {{ background: {p.hover}; }}
    QPushButton:pressed {{ background: {p.border}; }}
    QPushButton:disabled {{ color: {p.faint}; }}
    QPushButton[kind="accent"] {{ background: {p.text}; color: {p.bg}; border-radius: 17px; }}
    QPushButton[kind="accent"]:hover {{ background: {"#dedfe2" if p.dark else "#33363b"}; }}
    QPushButton[kind="accent"]:pressed {{ background: {"#c1c4c8" if p.dark else "#494d54"}; }}
    QPushButton[kind="accent"][counting="true"] {{ background: {p.raised}; color: {p.text}; }}
    QPushButton[kind="accent"][counting="true"]:hover {{ background: {p.hover}; }}
    QPushButton[kind="accent"][counting="true"]:pressed {{ background: {p.border}; }}
    QPushButton[kind="choice"] {{ padding: 6px 45px 6px 14px; min-height: 26px; border-radius: 12px; }}
    QPushButton[kind="choice"] QLabel {{ background: {p.surface}; padding: 0; color: {p.text}; }}
    QPushButton[kind="choice"]:hover {{ background: {p.text}; color: {p.bg}; }}
    QPushButton[kind="choice"]:pressed {{ background: {p.muted}; color: {p.bg}; }}
    QPushButton[kind="accent"]:disabled {{ background: {p.hover}; color: {p.faint}; }}
    QPushButton[kind="ghost"] {{ background: transparent; color: {p.muted}; }}
    QPushButton[kind="ghost"]:hover {{ background: {p.hover}; color: {p.text}; }}
    QPushButton[kind="ghost"]:pressed {{ background: {p.border}; }}
    QPushButton[kind="danger"] {{ background: {p.danger}; color: {p.on_accent}; }}
    QPushButton[kind="danger"]:hover {{ background: {QColor(p.danger).darker(110).name()}; }}
    QPushButton:focus, QPushButton[kind]:focus, QComboBox:focus {{ border: 2px solid {p.accent}; }}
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
