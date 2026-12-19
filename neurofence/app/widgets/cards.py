"""Reusable forensic card and status pill widgets."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from app.theme import PALETTE, mono_font, ui_font


class ForensicCard(QFrame):
    """Dark bordered card container (#121923, 1px #1F2A37, 12px radius)."""

    def __init__(self, title: str | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ForensicCard")
        self.root_layout = QVBoxLayout(self)
        self.root_layout.setContentsMargins(16, 14, 16, 14)
        self.root_layout.setSpacing(10)

        if title:
            self.header_layout = QHBoxLayout()
            self.header_layout.setContentsMargins(0, 0, 0, 0)
            self.title_label = QLabel(title)
            self.title_label.setObjectName("SectionTitle")
            self.title_label.setFont(ui_font(11))
            self.header_layout.addWidget(self.title_label)
            self.header_layout.addStretch(1)
            self.root_layout.addLayout(self.header_layout)
        else:
            self.header_layout = None
            self.title_label = None


class StatusPill(QLabel):
    """Compact high-contrast badge pill for sandbox and verdict states."""

    def __init__(
        self,
        text: str,
        *,
        tone: str = "success",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFont(mono_font(9))
        self.set_tone(tone)

    def set_tone(self, tone: str) -> None:
        """Apply visual styling for success, cyan, amber, or danger tone."""
        color_map = {
            "success": (PALETTE["success"], "rgba(95, 214, 168, 0.14)", "rgba(95, 214, 168, 0.45)"),
            "cyan": (PALETTE["cyan"], "rgba(77, 208, 225, 0.14)", "rgba(77, 208, 225, 0.45)"),
            "amber": (PALETTE["amber"], "rgba(245, 184, 75, 0.14)", "rgba(245, 184, 75, 0.45)"),
            "danger": (PALETTE["danger"], "rgba(255, 107, 94, 0.16)", "rgba(255, 107, 94, 0.55)"),
        }
        fg, bg, border = color_map.get(tone, color_map["cyan"])
        self.setStyleSheet(
            f"color: {fg}; background-color: {bg}; border: 1px solid {border}; "
            f"border-radius: 10px; padding: 3px 10px; font-weight: 700;"
        )


class MetricStatCard(ForensicCard):
    """Summary KPI card with JetBrains Mono numeric readout."""

    def __init__(
        self,
        label: str,
        initial_value: str = "--",
        subtitle: str = "",
        *,
        accent_color: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(title=None, parent=parent)
        self.root_layout.setSpacing(4)

        self.label_widget = QLabel(label)
        self.label_widget.setObjectName("MutedLabel")
        self.label_widget.setFont(ui_font(9))

        self.value_widget = QLabel(initial_value)
        self.value_widget.setObjectName("StatValue")
        if accent_color:
            self.value_widget.setStyleSheet(f"color: {accent_color};")

        self.subtitle_widget = QLabel(subtitle)
        self.subtitle_widget.setObjectName("MutedLabel")
        self.subtitle_widget.setFont(ui_font(8))

        self.root_layout.addWidget(self.label_widget)
        self.root_layout.addWidget(self.value_widget)
        self.root_layout.addWidget(self.subtitle_widget)

    def set_value(self, value: str, subtitle: str | None = None, accent_color: str | None = None) -> None:
        """Update displayed stat value and optional subtitle."""
        self.value_widget.setText(value)
        if subtitle is not None:
            self.subtitle_widget.setText(subtitle)
        if accent_color is not None:
            self.value_widget.setStyleSheet(f"color: {accent_color};")
