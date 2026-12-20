"""Windows 11 utility look: system font, quiet surfaces, one accent, light
and dark following the system. Every widget reads colours from current()."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication, QPalette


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


LIGHT = Palette(False, bg="#f3f3f3", surface="#ffffff", raised="#fbfbfb", hover="#f0f0f0",
                border="#e5e5e5", text="#1b1b1b", muted="#5e5e5e", faint="#8a8a8a",
                accent="#3b5de8", on_accent="#ffffff", success="#0f7b0f", warning="#9d5d00",
                danger="#c42b1c", neutral="#8a8a8a")
DARK = Palette(True, bg="#202020", surface="#2b2b2b", raised="#2f2f2f", hover="#353535",
               border="#3a3a3a", text="#ffffff", muted="#c8c8c8", faint="#8f8f8f",
               accent="#5a7cf7", on_accent="#ffffff", success="#6ccb5f", warning="#fce100",
               danger="#ff99a4", neutral="#9a9a9a")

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
    base = DARK if dark else LIGHT
    accent = None
    if app is not None and _forced is None:
        try:
            system = app.palette().color(QPalette.ColorRole.Accent)
            if system.isValid() and system.saturationF() > 0.15:
                accent = system.lighter(135).name() if dark else system.name()
        except AttributeError:
            accent = None
    _current = replace(base, accent=accent) if accent else base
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
    QFrame[role="card"] {{ background: {p.surface}; border: 1px solid {p.border}; border-radius: 8px; }}
    QFrame[role="row"] {{ background: transparent; border: none; border-top: 1px solid {p.border}; }}
    QFrame[role="row"][first="true"] {{ border-top: none; }}
    QFrame[role="divider"] {{ background: {p.border}; border: none; max-height: 1px; min-height: 1px; }}
    QFrame[role="footer"] {{ background: {p.raised}; border-top: 1px solid {p.border}; }}
    QFrame[role="steps"] {{ background: {p.bg}; border-bottom: 1px solid {p.border}; }}
    QPushButton {{ background: {p.surface}; color: {p.text}; border: 1px solid {p.border};
                   border-radius: 6px; padding: 6px 14px; min-height: 20px; }}
    QPushButton:hover {{ background: {p.hover}; }}
    QPushButton:pressed {{ background: {p.bg}; }}
    QPushButton:disabled {{ color: {p.faint}; }}
    QPushButton:focus {{ border: 1px solid {p.accent}; }}
    QPushButton[kind="accent"] {{ background: {p.accent}; color: {p.on_accent}; border: 1px solid {p.accent}; }}
    QPushButton[kind="accent"]:hover {{ background: {QColor(p.accent).lighter(108).name()}; }}
    QPushButton[kind="accent"]:disabled {{ background: {QColor(p.accent).lighter(150 if not p.dark else 60).name()};
                                          border-color: transparent; color: {p.on_accent if not p.dark else p.faint}; }}
    QPushButton[kind="ghost"] {{ background: transparent; border: 1px solid transparent; }}
    QPushButton[kind="ghost"]:hover {{ background: {p.hover}; }}
    QPushButton[kind="danger"] {{ background: {p.danger}; color: #ffffff; border: 1px solid {p.danger}; }}
    QLineEdit {{ background: {p.surface}; border: 1px solid {p.border}; border-bottom: 1px solid {p.faint};
                 border-radius: 6px; padding: 6px 10px; selection-background-color: {p.accent}; }}
    QLineEdit:focus {{ border-bottom: 2px solid {p.accent}; }}
    QComboBox {{ background: {p.surface}; border: 1px solid {p.border}; border-radius: 6px; padding: 5px 10px; }}
    QComboBox QAbstractItemView {{ background: {p.surface}; border: 1px solid {p.border}; selection-background-color: {p.hover}; selection-color: {p.text}; }}
    QScrollArea {{ background: transparent; border: none; }}
    QScrollArea > QWidget > QWidget {{ background: transparent; }}
    QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
    QScrollBar::handle:vertical {{ background: {p.border}; border-radius: 3px; min-height: 30px; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
    QToolTip {{ background: {p.surface}; color: {p.text}; border: 1px solid {p.border}; padding: 4px 8px; }}
    """
