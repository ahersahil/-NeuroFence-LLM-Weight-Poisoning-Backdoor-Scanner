"""Dark forensic theme tokens, fonts, and QSS stylesheet for NeuroFence."""

from __future__ import annotations

from PyQt6.QtGui import QFont

PALETTE: dict[str, str] = {
    "bg": "#0B0F14",
    "sidebar": "#0E141B",
    "card": "#121923",
    "card_hover": "#16202C",
    "border": "#1F2A37",
    "border_subtle": "#18212C",
    "text": "#E6EDF3",
    "muted": "#9AA7B4",
    "cyan": "#4DD0E1",
    "cyan_dim": "#1B4C58",
    "danger": "#FF6B5E",
    "danger_outline": "#FFE5E2",
    "success": "#5FD6A8",
    "amber": "#F5B84B",
    "dormant": "#0D151E",
    "heat_low": "#123142",
    "heat_mid": "#1E6B7B",
}

UI_FONT_FAMILY = "Inter"
MONO_FONT_FAMILY = "JetBrains Mono"


def ui_font(size: int = 10, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    """Return primary UI font (Inter with clean system sans fallback)."""
    font = QFont(UI_FONT_FAMILY, size)
    font.setWeight(weight)
    font.setStyleHint(QFont.StyleHint.SansSerif)
    return font


def mono_font(size: int = 10, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    """Return monospace font (JetBrains Mono) for numbers, hashes, and neuron IDs."""
    font = QFont(MONO_FONT_FAMILY, size)
    font.setWeight(weight)
    font.setStyleHint(QFont.StyleHint.Monospace)
    return font


def build_qss() -> str:
    """Generate the complete dark forensic QSS stylesheet matching design tokens."""
    p = PALETTE
    return f"""
QMainWindow, QWidget#CentralRoot {{
    background-color: {p['bg']};
    color: {p['text']};
    font-family: "{UI_FONT_FAMILY}", "Segoe UI", sans-serif;
    font-size: 13px;
}}

QFrame#Sidebar {{
    background-color: {p['sidebar']};
    border-right: 1px solid {p['border']};
}}

QFrame#TopBar {{
    background-color: {p['sidebar']};
    border-bottom: 1px solid {p['border']};
}}

QFrame#ForensicCard {{
    background-color: {p['card']};
    border: 1px solid {p['border']};
    border-radius: 12px;
}}

QLabel {{
    color: {p['text']};
    background: transparent;
}}

QLabel#MutedLabel {{
    color: {p['muted']};
}}

QLabel#Wordmark {{
    color: {p['text']};
    font-size: 17px;
    font-weight: 700;
    letter-spacing: 2px;
}}

QLabel#WordmarkSub {{
    color: {p['cyan']};
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 1px;
}}

QLabel#SectionTitle {{
    color: {p['text']};
    font-size: 15px;
    font-weight: 600;
}}

QLabel#StatValue {{
    color: {p['text']};
    font-family: "{MONO_FONT_FAMILY}", "Consolas", monospace;
    font-size: 22px;
    font-weight: 700;
}}

QLabel#MonoLabel {{
    color: {p['text']};
    font-family: "{MONO_FONT_FAMILY}", "Consolas", monospace;
}}

QPushButton#NavButton {{
    background-color: transparent;
    color: {p['muted']};
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 10px 14px;
    text-align: left;
    font-size: 13px;
    font-weight: 500;
}}

QPushButton#NavButton:hover {{
    background-color: {p['card']};
    color: {p['text']};
}}

QPushButton#NavButton[active="true"] {{
    background-color: {p['card']};
    color: {p['cyan']};
    border: 1px solid {p['border']};
    border-left: 3px solid {p['cyan']};
    font-weight: 600;
}}

QPushButton#PrimaryButton {{
    background-color: {p['cyan']};
    color: #071017;
    border: none;
    border-radius: 8px;
    padding: 8px 16px;
    font-weight: 700;
}}

QPushButton#PrimaryButton:hover {{
    background-color: #6FE0EE;
}}

QPushButton#PrimaryButton:disabled {{
    background-color: #214048;
    color: #6E848C;
}}

QPushButton#SecondaryButton {{
    background-color: #16202C;
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 8px;
    padding: 8px 14px;
    font-weight: 500;
}}

QPushButton#SecondaryButton:hover {{
    border-color: {p['cyan']};
    color: {p['cyan']};
}}

QPushButton#DangerButton {{
    background-color: rgba(255, 107, 94, 0.14);
    color: {p['danger']};
    border: 1px solid {p['danger']};
    border-radius: 8px;
    padding: 8px 14px;
    font-weight: 600;
}}

QLineEdit, QSpinBox, QComboBox {{
    background-color: {p['bg']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 8px;
    padding: 6px 10px;
    selection-background-color: {p['cyan_dim']};
}}

QLineEdit:focus, QSpinBox:focus, QComboBox:focus {{
    border-color: {p['cyan']};
}}

QComboBox QAbstractItemView {{
    background-color: {p['card']};
    color: {p['text']};
    border: 1px solid {p['border']};
    selection-background-color: {p['cyan_dim']};
}}

QCheckBox {{
    color: {p['text']};
    spacing: 8px;
}}

QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid {p['border']};
    background-color: {p['bg']};
}}

QCheckBox::indicator:checked {{
    background-color: {p['cyan']};
    border-color: {p['cyan']};
}}

QProgressBar {{
    background-color: {p['bg']};
    border: 1px solid {p['border']};
    border-radius: 6px;
    text-align: center;
    color: {p['text']};
    font-family: "{MONO_FONT_FAMILY}", "Consolas", monospace;
    font-size: 11px;
    min-height: 18px;
}}

QProgressBar::chunk {{
    background-color: {p['cyan']};
    border-radius: 5px;
}}

QTableWidget {{
    background-color: {p['bg']};
    alternate-background-color: #0F151D;
    color: {p['text']};
    gridline-color: {p['border']};
    border: 1px solid {p['border']};
    border-radius: 8px;
    font-family: "{MONO_FONT_FAMILY}", "Consolas", monospace;
    font-size: 12px;
}}

QHeaderView::section {{
    background-color: {p['sidebar']};
    color: {p['muted']};
    border: none;
    border-bottom: 1px solid {p['border']};
    padding: 6px 8px;
    font-family: "{UI_FONT_FAMILY}", "Segoe UI", sans-serif;
    font-size: 11px;
    font-weight: 600;
}}

QTableWidget::item:selected {{
    background-color: {p['cyan_dim']};
    color: {p['text']};
}}

QScrollBar:vertical {{
    background: {p['bg']};
    width: 10px;
    margin: 0px;
}}

QScrollBar::handle:vertical {{
    background: {p['border']};
    border-radius: 5px;
    min-height: 24px;
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}
"""
