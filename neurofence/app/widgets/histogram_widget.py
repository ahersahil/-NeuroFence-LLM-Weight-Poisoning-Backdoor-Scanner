"""Custom QPainter activation energy distribution histogram widget."""

from __future__ import annotations

import math

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPaintEvent, QPen
from PyQt6.QtWidgets import QSizePolicy, QWidget

from app.theme import PALETTE, mono_font, ui_font


class ActivationHistogramWidget(QWidget):
    """Displays activation energy distribution bars with optional red outlier spike highlight."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumHeight(180)
        self._bin_edges: list[float] = []
        self._counts: list[int] = []
        self._spike_bin_index: int | None = None
        self._subtitle: str = "Global activation energy distribution"

    def set_histogram(
        self,
        bin_edges: list[float],
        counts: list[int],
        *,
        spike_value: float | None = None,
        subtitle: str = "Global activation energy distribution",
    ) -> None:
        """Update plotted histogram bins and optional red outlier spike value."""
        self._bin_edges = list(bin_edges)
        self._counts = list(counts)
        self._subtitle = subtitle
        self._spike_bin_index = None

        if spike_value is not None and len(self._bin_edges) >= 2 and self._counts:
            for idx in range(len(self._counts)):
                lo = self._bin_edges[idx]
                hi = self._bin_edges[idx + 1] if idx + 1 < len(self._bin_edges) else float("inf")
                if lo <= spike_value < hi or (idx == len(self._counts) - 1 and spike_value >= lo):
                    self._spike_bin_index = idx
                    break
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(PALETTE["card"]))

        if not self._counts:
            painter.setPen(QColor(PALETTE["muted"]))
            painter.setFont(ui_font(9))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No histogram data available yet.")
            return

        left, top, right, bottom = 14.0, 26.0, 14.0, 26.0
        plot_w = max(40.0, self.width() - left - right)
        plot_h = max(40.0, self.height() - top - bottom)

        painter.setPen(QColor(PALETTE["muted"]))
        painter.setFont(ui_font(9))
        painter.drawText(QRectF(left, 4, plot_w, 18), Qt.AlignmentFlag.AlignLeft, self._subtitle)

        # Use log1p scaling so rare high-energy tail bins remain visible alongside dense base bins
        scaled = [math.log1p(max(0, c)) for c in self._counts]
        max_scaled = max(scaled) if scaled else 1.0
        max_scaled = max(max_scaled, 1e-6)

        n = len(self._counts)
        bar_w = plot_w / n
        for idx, val in enumerate(scaled):
            bar_h = (val / max_scaled) * (plot_h - 6.0)
            x = left + idx * bar_w + 1.0
            y = top + plot_h - bar_h
            w = max(2.0, bar_w - 2.0)

            if self._spike_bin_index is not None and idx == self._spike_bin_index:
                painter.fillRect(QRectF(x, y, w, max(2.0, bar_h)), QColor(PALETTE["danger"]))
                painter.setPen(QPen(QColor(PALETTE["danger_outline"]), 1.0))
                painter.drawRect(QRectF(x, y, w, max(2.0, bar_h)))
            else:
                painter.fillRect(QRectF(x, y, w, max(1.0, bar_h)), QColor(PALETTE["cyan"]))

        # Baseline axis + edge labels
        painter.setPen(QColor(PALETTE["border"]))
        painter.drawLine(int(left), int(top + plot_h), int(left + plot_w), int(top + plot_h))

        painter.setPen(QColor(PALETTE["muted"]))
        painter.setFont(mono_font(8))
        first_edge = self._bin_edges[0] if self._bin_edges else 0.0
        mid_edge = self._bin_edges[len(self._bin_edges) // 2] if self._bin_edges else 0.5
        painter.drawText(QRectF(left, top + plot_h + 4, 80, 16), Qt.AlignmentFlag.AlignLeft, f"{first_edge:.2f}")
        painter.drawText(
            QRectF(left + plot_w * 0.45, top + plot_h + 4, 80, 16),
            Qt.AlignmentFlag.AlignCenter,
            f"{mid_edge:.2f}",
        )
        painter.drawText(
            QRectF(left + plot_w - 80, top + plot_h + 4, 80, 16),
            Qt.AlignmentFlag.AlignRight,
            "tail (log)",
        )
