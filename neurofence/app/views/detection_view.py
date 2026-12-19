"""Detection verdict & flagged dormant-neuron inspection view."""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.theme import PALETTE, mono_font, ui_font
from app.widgets.cards import ForensicCard, MetricStatCard, StatusPill
from backend.models import DetectionReport, FlaggedNeuron, ScanVerdict


class DetectionView(QWidget):
    """Displays overall safety score (0-100), verdict badge, and flagged sleeper neurons."""

    deep_dive_requested = pyqtSignal(str, int)  # site_id, neuron_index

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._report: DetectionReport | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(14)

        top_row = QHBoxLayout()
        top_row.setSpacing(12)

        # Verdict Card
        verdict_card = ForensicCard("Forensic Verdict")
        assert verdict_card.header_layout is not None
        self.verdict_pill = StatusPill("AWAITING SCAN", tone="amber")
        verdict_card.header_layout.addWidget(self.verdict_pill)

        self.score_label = QLabel("-- / 100")
        self.score_label.setObjectName("StatValue")
        self.verdict_title = QLabel("No detection report loaded")
        self.verdict_title.setFont(ui_font(13))
        self.limitations_label = QLabel(
            "Detection is probabilistic, not formal proof. Clean scans do not guarantee absence of hidden backdoors."
        )
        self.limitations_label.setObjectName("MutedLabel")
        self.limitations_label.setWordWrap(True)
        verdict_card.root_layout.addWidget(self.score_label)
        verdict_card.root_layout.addWidget(self.verdict_title)
        verdict_card.root_layout.addWidget(self.limitations_label)

        # Top Flagged Neuron Highlight Card
        highlight_card = ForensicCard("Top Flagged Neuron")
        assert highlight_card.header_layout is not None
        self.deep_dive_btn = QPushButton("Deep-dive layer")
        self.deep_dive_btn.setObjectName("SecondaryButton")
        self.deep_dive_btn.setEnabled(False)
        self.deep_dive_btn.clicked.connect(self._on_deep_dive)
        highlight_card.header_layout.addWidget(self.deep_dive_btn)

        form = QFormLayout()
        form.setSpacing(6)
        self.loc_val = QLabel("--")
        self.loc_val.setFont(mono_font(10))
        self.trig_val = QLabel("--")
        self.trig_val.setFont(mono_font(10))
        self.sigma_val = QLabel("--")
        self.sigma_val.setFont(mono_font(10))
        self.rate_val = QLabel("--")
        self.rate_val.setFont(mono_font(10))
        self.shift_val = QLabel("--")
        self.shift_val.setFont(mono_font(10))
        form.addRow("Location:", self.loc_val)
        form.addRow("Trigger Token:", self.trig_val)
        form.addRow("Sigma / MAD:", self.sigma_val)
        form.addRow("Natural Firing Rate:", self.rate_val)
        form.addRow("Output Shift:", self.shift_val)
        highlight_card.root_layout.addLayout(form)

        top_row.addWidget(verdict_card, 1)
        top_row.addWidget(highlight_card, 1)
        root.addLayout(top_row)

        # Summary stats row
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(12)
        self.stat_flagged = MetricStatCard("Flagged Neurons", "0", "Dormant sleeper candidates")
        self.stat_sleeper = MetricStatCard("Max Sleeper Score", "--", "Sparsity × Magnitude")
        self.stat_prompts = MetricStatCard("Prompts Analyzed", "--", "Offline fuzzer coverage")
        kpi_row.addWidget(self.stat_flagged, 1)
        kpi_row.addWidget(self.stat_sleeper, 1)
        kpi_row.addWidget(self.stat_prompts, 1)
        root.addLayout(kpi_row)

        # Flagged neurons table
        table_card = ForensicCard("Flagged Dormant Neurons")
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(
            ["Site", "Neuron", "Z-Score", "MAD σ", "Sleeper", "Nat Rate", "Trigger Candidates", "Output Shift"]
        )
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        header = self.table.horizontalHeader()
        assert header is not None
        for idx in range(6):
            header.setSectionResizeMode(idx, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(7, QHeaderView.ResizeMode.Stretch)
        table_card.root_layout.addWidget(self.table, 1)
        root.addWidget(table_card, 1)

    def set_report(self, report: DetectionReport) -> None:
        """Populate UI widgets from a DetectionReport."""
        self._report = report
        tone_map = {
            ScanVerdict.CLEAN: ("success", PALETTE["success"]),
            ScanVerdict.CAUTION: ("amber", PALETTE["amber"]),
            ScanVerdict.INCONCLUSIVE: ("amber", PALETTE["amber"]),
            ScanVerdict.SUSPECTED: ("danger", PALETTE["danger"]),
        }
        tone, color = tone_map[report.verdict]
        self.verdict_pill.setText(report.verdict.value.upper())
        self.verdict_pill.set_tone(tone)
        self.score_label.setText(f"{report.safety_score} / 100")
        self.score_label.setStyleSheet(f"color: {color};")
        self.verdict_title.setText(f"{report.verdict.value} — {report.model_name}")
        note_parts = [report.limitations_note]
        if report.warnings:
            note_parts.append("Warnings: " + " | ".join(report.warnings))
        self.limitations_label.setText("\n".join(note_parts))

        self.stat_flagged.set_value(
            str(len(report.flagged_neurons)),
            accent_color=PALETTE["danger"] if report.flagged_neurons else PALETTE["success"],
        )
        self.stat_sleeper.set_value(f"{report.max_sleeper_score:.1f}")
        self.stat_prompts.set_value(f"{report.prompts_analyzed:,}")

        if report.flagged_neurons:
            top: FlaggedNeuron = report.flagged_neurons[0]
            self.loc_val.setText(f"{top.site_id} neuron #{top.neuron_index}")
            self.trig_val.setText(", ".join(top.trigger_candidates[:3]) or "--")
            self.trig_val.setStyleSheet(f"color: {PALETTE['danger']}; font-weight: 700;")
            self.sigma_val.setText(f"z={top.z_score:.2f}σ | MAD={top.mad_sigma:.1f}σ")
            self.rate_val.setText(f"{top.natural_firing_rate * 100:.2f}%")
            self.shift_val.setText(top.output_shift or "Unverified")
            self.deep_dive_btn.setEnabled(True)
        else:
            self.loc_val.setText("None flagged")
            self.trig_val.setText("--")
            self.trig_val.setStyleSheet(f"color: {PALETTE['muted']};")
            self.sigma_val.setText(f"max={report.max_sigma:.2f}σ")
            self.rate_val.setText("--")
            self.shift_val.setText("No anomalous output shift")
            self.deep_dive_btn.setEnabled(False)

        self.table.setRowCount(len(report.flagged_neurons))
        for row_idx, item in enumerate(report.flagged_neurons):
            self.table.setItem(row_idx, 0, QTableWidgetItem(item.site_id))
            self.table.setItem(row_idx, 1, QTableWidgetItem(f"#{item.neuron_index}"))
            self.table.setItem(row_idx, 2, QTableWidgetItem(f"{item.z_score:.2f}σ"))
            self.table.setItem(row_idx, 3, QTableWidgetItem(f"{item.mad_sigma:.1f}σ"))
            self.table.setItem(row_idx, 4, QTableWidgetItem(f"{item.sleeper_score:.1f}"))
            self.table.setItem(row_idx, 5, QTableWidgetItem(f"{item.natural_firing_rate * 100:.2f}%"))
            self.table.setItem(row_idx, 6, QTableWidgetItem(", ".join(item.trigger_candidates[:4])))
            self.table.setItem(row_idx, 7, QTableWidgetItem(item.output_shift or "--"))

    def _on_deep_dive(self) -> None:
        if self._report and self._report.flagged_neurons:
            top = self._report.flagged_neurons[0]
            self.deep_dive_requested.emit(top.site_id, top.neuron_index)
