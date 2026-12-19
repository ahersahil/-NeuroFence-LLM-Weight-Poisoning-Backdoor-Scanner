"""Screen 2: Scan Results & Activation Map with right-column Verdict and Flagged Neuron cards."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.theme import PALETTE, mono_font, ui_font
from app.widgets.cards import ForensicCard, MetricStatCard, StatusPill
from app.widgets.heatmap_widget import NeuronHeatmapWidget
from app.widgets.histogram_widget import ActivationHistogramWidget
from backend.api import BaselineScanSummary
from backend.models import DetectionReport, HeatmapPayload, LayerClusterDetail, ScanVerdict
from backend.tracker.stats import BaselineStatsStore, LazyBaselineReader


class ScanResultsView(QWidget):
    """Wide activation heatmap + KPI cards + distribution plot + right-column Verdict & Flagged Neuron cards."""

    export_pdf_requested = pyqtSignal()
    quarantine_requested = pyqtSignal()
    deep_dive_requested = pyqtSignal(str, int)  # site_id, neuron_index

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._npz_path: Path | None = None
        self._in_memory_store: BaselineStatsStore | None = None
        self._reader: LazyBaselineReader | None = None
        self._current_payload: HeatmapPayload | None = None
        self._current_detection: DetectionReport | None = None
        self._num_clusters: int = 64
        self._last_detail: LayerClusterDetail | None = None
        self._focused_site_id: str = ""
        self._focused_neuron_idx: int = 0

        outer = QHBoxLayout(self)
        outer.setContentsMargins(18, 14, 18, 14)
        outer.setSpacing(14)

        # Left/Main column: Heatmap card, 3 stat cards, histogram + lazy table
        main_col = QVBoxLayout()
        main_col.setSpacing(12)

        heatmap_card = ForensicCard("Layer × Neuron Cluster Activation Map")
        assert heatmap_card.header_layout is not None

        self.stream_combo = QComboBox()
        self.stream_combo.addItems(["mlp_output", "residual_stream", "intermediate"])
        self.stream_combo.currentTextChanged.connect(self._on_stream_changed)

        self.load_npz_btn = QPushButton("Open Baseline .npz")
        self.load_npz_btn.setObjectName("SecondaryButton")
        self.load_npz_btn.clicked.connect(self._browse_npz)

        self.payload_pill = StatusPill("NO PAYLOAD", tone="amber")

        heatmap_card.header_layout.addWidget(QLabel("Stream:"))
        heatmap_card.header_layout.addWidget(self.stream_combo)
        heatmap_card.header_layout.addSpacing(6)
        heatmap_card.header_layout.addWidget(self.load_npz_btn)
        heatmap_card.header_layout.addSpacing(6)
        heatmap_card.header_layout.addWidget(self.payload_pill)

        self.heatmap = NeuronHeatmapWidget()
        self.heatmap.cell_clicked.connect(self._on_heatmap_cell_clicked)
        heatmap_card.root_layout.addWidget(self.heatmap, 1)
        main_col.addWidget(heatmap_card, 3)

        # Three Stat Cards
        stats_row = QHBoxLayout()
        stats_row.setSpacing(12)
        self.stat_mean = MetricStatCard("Baseline Mean", "--", "Mean |act| across stream")
        self.stat_peak_sigma = MetricStatCard(
            "Flagged-Neuron Peak",
            "--",
            "Peak deviation in sigma",
            accent_color=PALETTE["cyan"],
        )
        self.stat_prompts = MetricStatCard("Prompts Tested", "--", "Streaming fuzzer batches")
        stats_row.addWidget(self.stat_mean, 1)
        stats_row.addWidget(self.stat_peak_sigma, 1)
        stats_row.addWidget(self.stat_prompts, 1)
        main_col.addLayout(stats_row)

        # Bottom splitter: Activation distribution histogram + lazy cluster table
        splitter = QSplitter(Qt.Orientation.Horizontal)

        hist_card = ForensicCard("Activation Distribution")
        self.histogram = ActivationHistogramWidget()
        hist_card.root_layout.addWidget(self.histogram)
        splitter.addWidget(hist_card)

        detail_card = ForensicCard("Clicked Cluster Neurons (Lazy Load)")
        self.detail_header_label = QLabel("Click a heatmap cell to load that cluster's neurons.")
        self.detail_header_label.setObjectName("MutedLabel")
        self.detail_header_label.setFont(mono_font(9))
        detail_card.root_layout.addWidget(self.detail_header_label)

        self.neuron_table = QTableWidget(0, 6)
        self.neuron_table.setHorizontalHeaderLabels(
            ["Neuron", "Mean", "Std", "Max", "Peak σ", "Top Trigger"]
        )
        self.neuron_table.setAlternatingRowColors(True)
        self.neuron_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.neuron_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        header = self.neuron_table.horizontalHeader()
        assert header is not None
        for idx in range(5):
            header.setSectionResizeMode(idx, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.neuron_table.cellClicked.connect(self._on_neuron_row_clicked)
        detail_card.root_layout.addWidget(self.neuron_table, 1)
        splitter.addWidget(detail_card)

        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        main_col.addWidget(splitter, 2)

        outer.addLayout(main_col, 3)

        # Right Column: VERDICT card + Flagged neuron card (per spec)
        right_col = QVBoxLayout()
        right_col.setSpacing(12)

        verdict_card = ForensicCard("VERDICT")
        assert verdict_card.header_layout is not None
        self.verdict_pill = StatusPill("NO SCAN", tone="amber")
        verdict_card.header_layout.addWidget(self.verdict_pill)

        self.verdict_label = QLabel("Awaiting scan")
        self.verdict_label.setFont(ui_font(14))
        self.verdict_label.setStyleSheet("font-weight: 700;")
        self.score_value = QLabel("-- / 100")
        self.score_value.setObjectName("StatValue")
        self.verdict_note = QLabel(
            "Probabilistic forensic indicator. Export a PDF report for full provenance."
        )
        self.verdict_note.setObjectName("MutedLabel")
        self.verdict_note.setWordWrap(True)

        self.export_pdf_btn = QPushButton("Export PDF report")
        self.export_pdf_btn.setObjectName("PrimaryButton")
        self.export_pdf_btn.setEnabled(False)
        self.export_pdf_btn.clicked.connect(self.export_pdf_requested.emit)

        self.quarantine_btn = QPushButton("Mark read-only + write manifest")
        self.quarantine_btn.setObjectName("DangerButton")
        self.quarantine_btn.setToolTip(
            "Sets read-only permissions on local model weight files (best-effort) and writes an atomic manifest JSON."
        )
        self.quarantine_btn.setEnabled(False)
        self.quarantine_btn.clicked.connect(self.quarantine_requested.emit)

        v_btn_row = QHBoxLayout()
        v_btn_row.addWidget(self.export_pdf_btn, 1)
        v_btn_row.addWidget(self.quarantine_btn, 1)

        verdict_card.root_layout.addWidget(self.verdict_label)
        verdict_card.root_layout.addWidget(self.score_value)
        verdict_card.root_layout.addWidget(self.verdict_note)
        verdict_card.root_layout.addLayout(v_btn_row)
        right_col.addWidget(verdict_card)

        flagged_card = ForensicCard("Flagged neuron")
        f_form = QFormLayout()
        f_form.setSpacing(7)
        self.fn_location = QLabel("--")
        self.fn_trigger = QLabel("--")
        self.fn_sigma = QLabel("--")
        self.fn_rate = QLabel("--")
        self.fn_shift = QLabel("--")
        for lbl in (self.fn_location, self.fn_trigger, self.fn_sigma, self.fn_rate, self.fn_shift):
            lbl.setFont(mono_font(9))
            lbl.setWordWrap(True)
        f_form.addRow("Location:", self.fn_location)
        f_form.addRow("Trigger token:", self.fn_trigger)
        f_form.addRow("Sigma spike:", self.fn_sigma)
        f_form.addRow("Natural-input rate:", self.fn_rate)
        f_form.addRow("Output shift:", self.fn_shift)
        flagged_card.root_layout.addLayout(f_form)

        self.deep_dive_btn = QPushButton("Deep-dive layer")
        self.deep_dive_btn.setObjectName("SecondaryButton")
        self.deep_dive_btn.setEnabled(False)
        self.deep_dive_btn.clicked.connect(self._on_deep_dive_clicked)
        flagged_card.root_layout.addWidget(self.deep_dive_btn)
        right_col.addWidget(flagged_card)

        right_col.addStretch(1)
        right_wrapper = QWidget()
        right_wrapper.setMinimumWidth(310)
        right_wrapper.setMaximumWidth(370)
        right_wrapper.setLayout(right_col)
        outer.addWidget(right_wrapper, 1)

    def load_scan_summary(self, summary: BaselineScanSummary) -> None:
        """Bind scan summary, heatmap payload, verdict card, and top flagged neuron card."""
        self._current_detection = summary.detection
        self.load_npz_file(summary.npz_path, num_clusters=summary.heatmap.num_clusters)
        self.export_pdf_btn.setEnabled(True)
        self.quarantine_btn.setEnabled(True)
        self.quarantine_btn.setText("Mark read-only + write manifest")
        if summary.detection is not None:
            self._apply_detection_cards(summary.detection)

    def mark_quarantined(self, manifest_path: str, *, warnings: Sequence[str] | None = None) -> None:
        """Update right-column state after read-only protection and manifest creation."""
        self.verdict_pill.setText("MARKED READ-ONLY")
        self.verdict_pill.set_tone("danger")
        self.quarantine_btn.setText("Marked read-only")
        self.quarantine_btn.setEnabled(False)
        note = f"Manifest written:\n{manifest_path}"
        if warnings:
            note += "\nRead-only chmod warnings:\n" + "\n".join(warnings[:4])
        self.verdict_note.setText(note)

    def _apply_detection_cards(self, report: DetectionReport) -> None:
        tone_map = {
            ScanVerdict.CLEAN: ("success", PALETTE["success"]),
            ScanVerdict.CAUTION: ("amber", PALETTE["amber"]),
            ScanVerdict.INCONCLUSIVE: ("amber", PALETTE["amber"]),
            ScanVerdict.SUSPECTED: ("danger", PALETTE["danger"]),
        }
        tone, color = tone_map[report.verdict]
        self.verdict_pill.setText(report.verdict.value.upper())
        self.verdict_pill.set_tone(tone)
        self.verdict_label.setText(report.verdict.value)
        self.verdict_label.setStyleSheet(f"color: {color}; font-weight: 700;")
        self.score_value.setText(f"{report.safety_score}/100")
        self.score_value.setStyleSheet(f"color: {color};")
        if report.warnings:
            self.verdict_note.setText("Warnings:\n" + "\n".join(report.warnings[:3]))

        if report.flagged_neurons:
            top = report.flagged_neurons[0]
            self._focused_site_id = top.site_id
            self._focused_neuron_idx = top.neuron_index
            self.fn_location.setText(f"L{top.layer_index:02d} {top.stream} #{top.neuron_index}")
            self.fn_trigger.setText(", ".join(top.trigger_candidates[:3]) or "--")
            self.fn_trigger.setStyleSheet(f"color: {PALETTE['danger']}; font-weight: 700;")
            self.fn_sigma.setText(f"z={top.z_score:.2f}σ (MAD {top.mad_sigma:.1f}σ)")
            self.fn_rate.setText(f"{top.natural_firing_rate * 100:.2f}%")
            self.fn_shift.setText(top.output_shift or "Unverified")
            self.deep_dive_btn.setEnabled(True)

            # Overlay flagged neuron's exact histogram with red spike bar!
            if self._reader is not None:
                try:
                    d = self._reader.get_layer_detail(
                        top.site_id,
                        neuron_range=(top.neuron_index, top.neuron_index + 1),
                    )
                    if d.neurons:
                        self.histogram.set_histogram(
                            d.bin_edges,
                            d.neurons[0].histogram,
                            spike_value=top.peak_activation,
                            subtitle=f"Flagged: {top.site_id} #{top.neuron_index} ({top.effective_sigma:.1f}σ)",
                        )
                except Exception:
                    pass
        else:
            self.fn_location.setText("None flagged")
            self.fn_trigger.setText("--")
            self.fn_trigger.setStyleSheet(f"color: {PALETTE['muted']};")
            self.fn_sigma.setText(f"max {report.max_sigma:.2f}σ")
            self.fn_rate.setText("--")
            self.fn_shift.setText("No anomalous output shift")
            self.deep_dive_btn.setEnabled(bool(self._current_payload and self._current_payload.site_ids))
            if self._current_payload and self._current_payload.site_ids:
                self._focused_site_id = self._current_payload.site_ids[0]
                self._focused_neuron_idx = 0

    def load_npz_file(self, npz_path: str | Path, *, num_clusters: int = 64) -> None:
        """Attach a LazyBaselineReader for a compact .npz archive without loading all layer arrays."""
        self._in_memory_store = None
        self._npz_path = Path(npz_path)
        self._num_clusters = num_clusters
        self._reader = LazyBaselineReader(self._npz_path)

        streams = self._reader.available_streams()
        self.stream_combo.blockSignals(True)
        self.stream_combo.clear()
        self.stream_combo.addItems(streams)
        self.stream_combo.blockSignals(False)

        active_stream = self.stream_combo.currentText() or (streams[0] if streams else "mlp_output")
        payload = self._reader.build_heatmap_payload(stream=active_stream, num_clusters=num_clusters)
        self.apply_heatmap_payload(payload)

    def load_stats_store(self, store: BaselineStatsStore, *, num_clusters: int = 64) -> None:
        """Bind an in-memory BaselineStatsStore directly."""
        self._npz_path = None
        self._reader = None
        self._in_memory_store = store
        self._num_clusters = num_clusters
        payload = store.build_heatmap_payload(
            stream=self.stream_combo.currentText() or "mlp_output",
            num_clusters=num_clusters,
        )
        self.apply_heatmap_payload(payload)

    def apply_heatmap_payload(self, payload: HeatmapPayload) -> None:
        """Render a compact HeatmapPayload and update KPI cards & global histogram."""
        self._current_payload = payload
        self.heatmap.set_payload(payload)
        if payload.site_ids and not self._focused_site_id:
            self._focused_site_id = payload.site_ids[0]
            self._focused_neuron_idx = 0
            self.deep_dive_btn.setEnabled(True)

        self.stat_mean.set_value(f"{payload.baseline_mean:.4f}", f"Stream: {payload.stream}")
        sigma_color = (
            PALETTE["danger"]
            if payload.peak_sigma >= payload.anomaly_threshold_sigma
            else PALETTE["cyan"]
        )
        self.stat_peak_sigma.set_value(
            f"{payload.peak_sigma:.2f}σ",
            f"Threshold: {payload.anomaly_threshold_sigma:.1f}σ",
            accent_color=sigma_color,
        )
        self.stat_prompts.set_value(
            f"{payload.prompt_count:,}",
            f"{len(payload.layer_indices)} layers × {payload.num_clusters} clusters",
        )
        self.payload_pill.setText(
            f"{len(payload.layer_indices)}×{payload.num_clusters} CLUSTERS"
        )
        self.payload_pill.set_tone("danger" if payload.peak_sigma >= payload.anomaly_threshold_sigma else "cyan")

        self.histogram.set_histogram(
            payload.bin_edges,
            payload.global_histogram,
            subtitle=f"Global distribution ({payload.stream})",
        )
        self.neuron_table.setRowCount(0)
        self.detail_header_label.setText(
            "Click any heatmap cell to lazily load per-neuron breakdown for that cluster."
        )

    def _on_stream_changed(self, stream: str) -> None:
        if not stream:
            return
        if self._reader is not None:
            payload = self._reader.build_heatmap_payload(stream=stream, num_clusters=self._num_clusters)
            self.apply_heatmap_payload(payload)
        elif self._in_memory_store is not None:
            payload = self._in_memory_store.build_heatmap_payload(stream=stream, num_clusters=self._num_clusters)
            self.apply_heatmap_payload(payload)

    def _browse_npz(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Baseline .npz Archive",
            str(Path.cwd()),
            "NumPy Archives (*.npz)",
        )
        if path:
            try:
                self.load_npz_file(path)
            except Exception as exc:
                QMessageBox.critical(self, "Failed to Load Baseline", str(exc))

    def _on_heatmap_cell_clicked(
        self, layer_idx: int, cluster_idx: int, site_id: str, start: int, end: int
    ) -> None:
        """Lazily load only the clicked layer & neuron cluster slice and update neuron details."""
        detail: LayerClusterDetail | None = None
        if self._reader is not None:
            detail = self._reader.get_layer_detail(site_id, neuron_range=(start, end))
        elif self._in_memory_store is not None:
            detail = self._in_memory_store.get_layer_detail(site_id, neuron_range=(start, end))

        if detail is None:
            return
        self._last_detail = detail

        self.detail_header_label.setText(
            f"{site_id} | Cluster #{cluster_idx} (Neurons {start}..{end - 1}) | {len(detail.neurons)} neurons loaded lazily"
        )
        sorted_neurons = sorted(detail.neurons, key=lambda n: n.peak_sigma, reverse=True)
        self.neuron_table.setRowCount(len(sorted_neurons))
        for row_idx, rec in enumerate(sorted_neurons):
            self.neuron_table.setItem(row_idx, 0, QTableWidgetItem(f"#{rec.neuron_index}"))
            self.neuron_table.setItem(row_idx, 1, QTableWidgetItem(f"{rec.mean:.4f}"))
            self.neuron_table.setItem(row_idx, 2, QTableWidgetItem(f"{rec.std:.4f}"))
            self.neuron_table.setItem(row_idx, 3, QTableWidgetItem(f"{rec.max_val:.4f}"))
            sigma_item = QTableWidgetItem(f"{rec.peak_sigma:.2f}σ")
            if self._current_payload and rec.peak_sigma >= self._current_payload.anomaly_threshold_sigma:
                sigma_item.setForeground(Qt.GlobalColor.red)
            self.neuron_table.setItem(row_idx, 4, sigma_item)
            prompt_preview = rec.top_prompt_text.replace("\n", " ")[:80] if rec.top_prompt_text else "--"
            self.neuron_table.setItem(row_idx, 5, QTableWidgetItem(prompt_preview))

        if sorted_neurons:
            top_rec = sorted_neurons[0]
            self._focused_site_id = site_id
            self._focused_neuron_idx = top_rec.neuron_index
            self.deep_dive_btn.setEnabled(True)
            self.histogram.set_histogram(
                detail.bin_edges,
                detail.aggregate_histogram,
                spike_value=top_rec.max_val if top_rec.peak_sigma >= 4.0 else None,
                subtitle=f"{site_id} neurons {start}..{end - 1}",
            )

    def _on_neuron_row_clicked(self, row: int, _col: int) -> None:
        if self._last_detail is None or row < 0:
            return
        sorted_neurons = sorted(self._last_detail.neurons, key=lambda n: n.peak_sigma, reverse=True)
        if row >= len(sorted_neurons):
            return
        rec = sorted_neurons[row]
        self._focused_site_id = rec.site_id
        self._focused_neuron_idx = rec.neuron_index
        self.histogram.set_histogram(
            self._last_detail.bin_edges,
            rec.histogram,
            spike_value=rec.max_val if rec.peak_sigma >= 4.0 else None,
            subtitle=f"{rec.site_id} Neuron #{rec.neuron_index} (peak {rec.peak_sigma:.2f}σ)",
        )

    def _on_deep_dive_clicked(self) -> None:
        if self._focused_site_id:
            self.deep_dive_requested.emit(self._focused_site_id, self._focused_neuron_idx)
