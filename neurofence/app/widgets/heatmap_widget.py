"""Interactive high-DPI neuron cluster heatmap widget (layers x clusters)."""

from __future__ import annotations

import math

from PyQt6.QtCore import QPoint, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPen
from PyQt6.QtWidgets import QSizePolicy, QToolTip, QWidget

from app.theme import PALETTE, mono_font, ui_font
from backend.models import HeatmapPayload


def _lerp_color(c1: QColor, c2: QColor, t: float) -> QColor:
    t = max(0.0, min(1.0, t))
    return QColor(
        int(c1.red() + (c2.red() - c1.red()) * t),
        int(c1.green() + (c2.green() - c1.green()) * t),
        int(c1.blue() + (c2.blue() - c1.blue()) * t),
    )


def activation_energy_color(norm_value: float) -> QColor:
    """Map normalized activation energy [0, 1] across dormant dark -> low -> mid -> cyan."""
    dormant = QColor(PALETTE["dormant"])
    low = QColor(PALETTE["heat_low"])
    mid = QColor(PALETTE["heat_mid"])
    high = QColor(PALETTE["cyan"])
    v = max(0.0, min(1.0, norm_value))
    if v < 0.25:
        return _lerp_color(dormant, low, v / 0.25)
    if v < 0.60:
        return _lerp_color(low, mid, (v - 0.25) / 0.35)
    return _lerp_color(mid, high, (v - 0.60) / 0.40)


class NeuronHeatmapWidget(QWidget):
    """Renders layers (rows) x neuron clusters (columns) with click-to-inspect support."""

    cell_clicked = pyqtSignal(int, int, str, int, int)  # layer_idx, cluster_idx, site_id, start, end

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(280)

        self._payload: HeatmapPayload | None = None
        self._energy_scale_max: float = 1.0
        self._hover_cell: tuple[int, int] | None = None
        self._selected_cell: tuple[int, int] | None = None

        self._left_margin = 56
        self._top_margin = 26
        self._right_margin = 14
        self._bottom_margin = 34

    def set_payload(self, payload: HeatmapPayload | None) -> None:
        """Bind a compact HeatmapPayload and schedule repaint."""
        self._payload = payload
        self._hover_cell = None
        self._selected_cell = None
        if payload is not None and payload.cluster_mean:
            flat_vals = [v for row in payload.cluster_mean for v in row if math.isfinite(v)]
            max_val = max(flat_vals) if flat_vals else 1.0
            self._energy_scale_max = max(max_val, 1e-4)
        else:
            self._energy_scale_max = 1.0
        self.update()

    def payload(self) -> HeatmapPayload | None:
        """Return currently bound HeatmapPayload."""
        return self._payload

    def _grid_rect(self) -> QRectF:
        return QRectF(
            self._left_margin,
            self._top_margin,
            max(40.0, self.width() - self._left_margin - self._right_margin),
            max(40.0, self.height() - self._top_margin - self._bottom_margin),
        )

    def _cell_at_pos(self, pos: QPoint) -> tuple[int, int] | None:
        if self._payload is None or not self._payload.cluster_mean:
            return None
        rect = self._grid_rect()
        if not rect.contains(float(pos.x()), float(pos.y())):
            return None
        n_rows = len(self._payload.cluster_mean)
        n_cols = self._payload.num_clusters
        if n_rows <= 0 or n_cols <= 0:
            return None
        col = int((pos.x() - rect.left()) / rect.width() * n_cols)
        row = int((pos.y() - rect.top()) / rect.height() * n_rows)
        row = max(0, min(n_rows - 1, row))
        col = max(0, min(n_cols - 1, col))
        return row, col

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        cell = self._cell_at_pos(event.pos())
        if cell != self._hover_cell:
            self._hover_cell = cell
            self.update()

        if cell is not None and self._payload is not None:
            r, c = cell
            layer_idx = self._payload.layer_indices[r]
            site_id = self._payload.site_ids[r]
            start, end = self._payload.cluster_ranges[c]
            c_mean = self._payload.cluster_mean[r][c]
            c_max = self._payload.cluster_max[r][c]
            c_sigma = self._payload.cluster_peak_sigma[r][c]
            tip = (
                f"{site_id} (Layer {layer_idx})\n"
                f"Neurons: {start}..{end - 1} ({end - start} neurons)\n"
                f"Mean energy: {c_mean:.5f} | Max: {c_max:.5f}\n"
                f"Cluster peak: {c_sigma:.2f} sigma\n"
                f"Click to lazily inspect neurons"
            )
            QToolTip.showText(event.globalPosition().toPoint(), tip, self)
        else:
            QToolTip.hideText()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: object) -> None:
        if self._hover_cell is not None:
            self._hover_cell = None
            self.update()
        super().leaveEvent(event)  # type: ignore[arg-type]

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            cell = self._cell_at_pos(event.pos())
            if cell is not None and self._payload is not None:
                r, c = cell
                self._selected_cell = cell
                self.update()
                layer_idx = self._payload.layer_indices[r]
                site_id = self._payload.site_ids[r]
                start, end = self._payload.cluster_ranges[c]
                self.cell_clicked.emit(layer_idx, c, site_id, start, end)
        super().mousePressEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        painter.fillRect(self.rect(), QColor(PALETTE["card"]))
        grid = self._grid_rect()

        if self._payload is None or not self._payload.cluster_mean:
            painter.setPen(QColor(PALETTE["muted"]))
            painter.setFont(ui_font(10))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "No activation baseline loaded yet.\nRun a baseline fuzzer scan or open a saved .npz archive.",
            )
            return

        n_rows = len(self._payload.cluster_mean)
        n_cols = self._payload.num_clusters
        cell_w = grid.width() / n_cols
        cell_h = grid.height() / n_rows
        threshold = self._payload.anomaly_threshold_sigma

        # Column labels along top
        painter.setFont(mono_font(8))
        painter.setPen(QColor(PALETTE["muted"]))
        step_col = max(1, n_cols // 8)
        for c in range(0, n_cols, step_col):
            start_n, _ = self._payload.cluster_ranges[c]
            x = grid.left() + c * cell_w
            painter.drawText(QRectF(x, 4, max(44.0, cell_w * step_col), 18), Qt.AlignmentFlag.AlignLeft, f"N{start_n}")

        # Draw cells
        anomalous_cells: list[tuple[int, int]] = []
        for r in range(n_rows):
            # Row label
            painter.setPen(QColor(PALETTE["muted"]))
            painter.setFont(mono_font(8))
            y = grid.top() + r * cell_h
            if n_rows <= 24 or r % 2 == 0 or r == n_rows - 1:
                painter.drawText(
                    QRectF(4, y, self._left_margin - 10, max(12.0, cell_h)),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                    f"L{self._payload.layer_indices[r]:02d}",
                )

            row_vals = self._payload.cluster_mean[r]
            row_sigmas = self._payload.cluster_peak_sigma[r]
            for c in range(n_cols):
                x = grid.left() + c * cell_w
                cell_rect = QRectF(x, y, max(1.0, cell_w - 1.0), max(1.0, cell_h - 1.0))
                if row_sigmas[c] >= threshold:
                    painter.fillRect(cell_rect, QColor(PALETTE["danger"]))
                    anomalous_cells.append((r, c))
                else:
                    norm = row_vals[c] / self._energy_scale_max
                    painter.fillRect(cell_rect, activation_energy_color(norm))

        # Light outline around anomaly cells (per spec)
        if anomalous_cells:
            painter.setPen(QPen(QColor(PALETTE["danger_outline"]), 1.5))
            for r, c in anomalous_cells:
                x = grid.left() + c * cell_w
                y = grid.top() + r * cell_h
                painter.drawRect(QRectF(x, y, max(1.0, cell_w - 1.0), max(1.0, cell_h - 1.0)))

        # Hover & selected highlights
        for highlight, color_hex, width in (
            (self._hover_cell, PALETTE["text"], 1.2),
            (self._selected_cell, PALETTE["cyan"], 2.0),
        ):
            if highlight is not None:
                r, c = highlight
                if 0 <= r < n_rows and 0 <= c < n_cols:
                    x = grid.left() + c * cell_w
                    y = grid.top() + r * cell_h
                    painter.setPen(QPen(QColor(color_hex), width))
                    painter.drawRect(QRectF(x, y, max(1.0, cell_w - 1.0), max(1.0, cell_h - 1.0)))

        # Legend at bottom
        self._draw_legend(painter, grid)

    def _draw_legend(self, painter: QPainter, grid: QRectF) -> None:
        legend_y = grid.bottom() + 10
        x = grid.left()
        swatches = [
            ("Dormant", PALETTE["dormant"], None),
            ("Low", PALETTE["heat_low"], None),
            ("Mid", PALETTE["heat_mid"], None),
            ("High Cyan", PALETTE["cyan"], None),
            ("Anomaly Spike", PALETTE["danger"], PALETTE["danger_outline"]),
        ]
        painter.setFont(ui_font(8))
        for label, fill_hex, border_hex in swatches:
            box = QRectF(x, legend_y + 2, 12, 12)
            painter.fillRect(box, QColor(fill_hex))
            if border_hex:
                painter.setPen(QPen(QColor(border_hex), 1.0))
                painter.drawRect(box)
            painter.setPen(QColor(PALETTE["muted"]))
            painter.drawText(QRectF(x + 17, legend_y, 92, 16), Qt.AlignmentFlag.AlignVCenter, label)
            x += 108 if label != "Anomaly Spike" else 118
