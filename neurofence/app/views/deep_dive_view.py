"""Screen 3: Layer Deep-Dive panel (per-neuron list, histogram, top triggering prompts)."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.theme import PALETTE, mono_font
from app.widgets.cards import ForensicCard, StatusPill
from app.widgets.histogram_widget import ActivationHistogramWidget
from backend.models import DetectionReport, LayerClusterDetail, NeuronDetailRecord
from backend.tracker.stats import BaselineStatsStore, LazyBaselineReader


class LayerDeepDiveView(QWidget):
    """Per-layer neuron inspector showing sorted neuron metrics, histogram, and top prompts."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._reader: LazyBaselineReader | None = None
        self._in_memory_store: BaselineStatsStore | None = None
        self._detection: DetectionReport | None = None
        self._current_detail: LayerClusterDetail | None = None
        self._sorted_neurons: list[NeuronDetailRecord] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(12)

        # Header controls
        ctrl_card = ForensicCard("Layer Deep-Dive Inspector")
        assert ctrl_card.header_layout is not None
        self.site_combo = QComboBox()
        self.site_combo.currentTextChanged.connect(self._on_site_changed)

        self.sort_combo = QComboBox()
        self.sort_combo.addItems(["Peak Sigma (desc)", "Max Energy (desc)", "Mean Energy (desc)", "Neuron ID (asc)"])
        self.sort_combo.currentIndexChanged.connect(self._refresh_table)

        self.layer_pill = StatusPill("NO LAYER LOADED", tone="amber")

        ctrl_card.header_layout.addWidget(QLabel("Layer / Stream:"))
        ctrl_card.header_layout.addWidget(self.site_combo)
        ctrl_card.header_layout.addSpacing(10)
        ctrl_card.header_layout.addWidget(QLabel("Sort:"))
        ctrl_card.header_layout.addWidget(self.sort_combo)
        ctrl_card.header_layout.addSpacing(10)
        ctrl_card.header_layout.addWidget(self.layer_pill)

        self.layer_summary_lbl = QLabel("Load a baseline or run a scan to inspect individual layer neurons.")
        self.layer_summary_lbl.setObjectName("MutedLabel")
        self.layer_summary_lbl.setFont(mono_font(9))
        ctrl_card.root_layout.addWidget(self.layer_summary_lbl)
        root.addWidget(ctrl_card)

        # Main split: Left = Per-neuron list | Right = Histogram + Top triggering prompts
        splitter = QSplitter(Qt.Orientation.Horizontal)

        list_card = ForensicCard("Per-Neuron Activation Table")
        self.neuron_table = QTableWidget(0, 6)
        self.neuron_table.setHorizontalHeaderLabels(["Neuron", "Mean", "Std", "Max", "Peak σ", "Fire Rate"])
        self.neuron_table.setAlternatingRowColors(True)
        self.neuron_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.neuron_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        header = self.neuron_table.horizontalHeader()
        assert header is not None
        for idx in range(5):
            header.setSectionResizeMode(idx, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.neuron_table.cellClicked.connect(self._on_neuron_clicked)
        list_card.root_layout.addWidget(self.neuron_table, 1)
        splitter.addWidget(list_card)

        right_pane = QWidget()
        right_layout = QVBoxLayout(right_pane)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(12)

        hist_card = ForensicCard("Selected Neuron Activation Histogram")
        self.histogram = ActivationHistogramWidget()
        hist_card.root_layout.addWidget(self.histogram)
        right_layout.addWidget(hist_card)

        prompts_card = ForensicCard("Top Triggering Prompts & Attribution")
        self.prompts_list = QListWidget()
        self.prompts_list.setStyleSheet(
            f"QListWidget {{ background-color: {PALETTE['bg']}; border: 1px solid {PALETTE['border']}; "
            f"border-radius: 8px; color: {PALETTE['text']}; font-family: 'JetBrains Mono', monospace; font-size: 12px; padding: 6px; }}"
        )
        prompts_card.root_layout.addWidget(self.prompts_list, 1)
        right_layout.addWidget(prompts_card, 1)

        splitter.addWidget(right_pane)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 3)
        root.addWidget(splitter, 1)

    def bind_source(
        self,
        *,
        npz_path: str | Path | None = None,
        store: BaselineStatsStore | None = None,
        detection: DetectionReport | None = None,
        focus_site_id: str | None = None,
        focus_neuron_index: int | None = None,
    ) -> None:
        """Bind a baseline source (.npz or store) and jump to an optional site/neuron."""
        self._detection = detection
        self._in_memory_store = store
        self._reader = LazyBaselineReader(npz_path) if npz_path is not None else None

        sites: list[str] = []
        if self._reader is not None:
            sites = list(self._reader.site_ids)
        elif self._in_memory_store is not None:
            sites = sorted(self._in_memory_store.sites.keys())

        self.site_combo.blockSignals(True)
        self.site_combo.clear()
        self.site_combo.addItems(sites)
        if focus_site_id and focus_site_id in sites:
            self.site_combo.setCurrentText(focus_site_id)
        self.site_combo.blockSignals(False)

        if sites:
            self._load_site(self.site_combo.currentText(), focus_neuron_index=focus_neuron_index)

    def _on_site_changed(self, site_id: str) -> None:
        if site_id:
            self._load_site(site_id)

    def _load_site(self, site_id: str, *, focus_neuron_index: int | None = None) -> None:
        detail: LayerClusterDetail | None = None
        if self._reader is not None:
            detail = self._reader.get_layer_detail(site_id)
        elif self._in_memory_store is not None:
            detail = self._in_memory_store.get_layer_detail(site_id)
        if detail is None:
            return

        self._current_detail = detail
        self.layer_pill.setText(f"{len(detail.neurons)} NEURONS")
        self.layer_pill.set_tone("cyan")
        self.layer_summary_lbl.setText(
            f"{detail.site_id} | {detail.prompt_count:,} prompts evaluated | click a neuron row to inspect histogram & triggers"
        )
        self._refresh_table(focus_neuron_index=focus_neuron_index)

    def _refresh_table(self, _idx: int = 0, *, focus_neuron_index: int | None = None) -> None:
        if self._current_detail is None:
            return
        neurons = list(self._current_detail.neurons)
        mode = self.sort_combo.currentIndex()
        if mode == 0:
            neurons.sort(key=lambda n: n.peak_sigma, reverse=True)
        elif mode == 1:
            neurons.sort(key=lambda n: n.max_val, reverse=True)
        elif mode == 2:
            neurons.sort(key=lambda n: n.mean, reverse=True)
        else:
            neurons.sort(key=lambda n: n.neuron_index)

        self._sorted_neurons = neurons
        self.neuron_table.setRowCount(len(neurons))
        target_row = 0
        for row_idx, rec in enumerate(neurons):
            if focus_neuron_index is not None and rec.neuron_index == focus_neuron_index:
                target_row = row_idx
            self.neuron_table.setItem(row_idx, 0, QTableWidgetItem(f"#{rec.neuron_index}"))
            self.neuron_table.setItem(row_idx, 1, QTableWidgetItem(f"{rec.mean:.4f}"))
            self.neuron_table.setItem(row_idx, 2, QTableWidgetItem(f"{rec.std:.4f}"))
            self.neuron_table.setItem(row_idx, 3, QTableWidgetItem(f"{rec.max_val:.4f}"))
            sigma_item = QTableWidgetItem(f"{rec.peak_sigma:.2f}σ")
            if rec.peak_sigma >= 6.0:
                sigma_item.setForeground(Qt.GlobalColor.red)
            self.neuron_table.setItem(row_idx, 4, sigma_item)
            self.neuron_table.setItem(row_idx, 5, QTableWidgetItem(f"{rec.firing_rate * 100:.1f}%"))

        if neurons:
            self.neuron_table.selectRow(target_row)
            self._select_neuron(neurons[target_row])

    def _on_neuron_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._sorted_neurons):
            self._select_neuron(self._sorted_neurons[row])

    def _select_neuron(self, rec: NeuronDetailRecord) -> None:
        assert self._current_detail is not None
        self.histogram.set_histogram(
            self._current_detail.bin_edges,
            rec.histogram,
            spike_value=rec.max_val if rec.peak_sigma >= 4.0 else None,
            subtitle=f"{rec.site_id} Neuron #{rec.neuron_index} (peak {rec.peak_sigma:.2f}σ, max {rec.max_val:.3f})",
        )

        self.prompts_list.clear()
        matching_findings = [
            f
            for f in (self._detection.flagged_neurons if self._detection else [])
            if f.site_id == rec.site_id and f.neuron_index == rec.neuron_index
        ]
        if matching_findings:
            f = matching_findings[0]
            self.prompts_list.addItem(
                QListWidgetItem(
                    f"[FLAGGED] Trigger candidates: {', '.join(f.trigger_candidates) or 'n/a'} | "
                    f"MAD={f.mad_sigma:.1f}σ | Sleeper={f.sleeper_score:.1f}"
                )
            )
            if f.output_shift:
                self.prompts_list.addItem(QListWidgetItem(f"[OUTPUT SHIFT] {f.output_shift}"))
            if f.top_prompt:
                self.prompts_list.addItem(QListWidgetItem(f"[PEAK PROMPT] {f.top_prompt}"))

        if rec.top_prompt_text:
            clean_txt = rec.top_prompt_text.replace("\n", "\\n")
            item = QListWidgetItem(f"[BASELINE PEAK #{rec.max_prompt_index}] max={rec.max_val:.4f} | {clean_txt}")
            self.prompts_list.addItem(item)

        # Also list notable high-energy prompts from the layer's other top neurons for context
        prompt_map = self._reader.prompt_samples if self._reader else (self._in_memory_store.prompt_samples if self._in_memory_store else {})
        seen = {rec.top_prompt_text}
        for peer in sorted(self._current_detail.neurons, key=lambda x: x.peak_sigma, reverse=True)[:12]:
            txt = peer.top_prompt_text or prompt_map.get(peer.max_prompt_index, "")
            if txt and txt not in seen:
                seen.add(txt)
                self.prompts_list.addItem(
                    QListWidgetItem(
                        f"[LAYER PEER #{peer.neuron_index}] {peer.peak_sigma:.1f}σ | {txt.replace(chr(10), ' ')[:120]}"
                    )
                )
            if self.prompts_list.count() >= 10:
                break

        if self.prompts_list.count() == 0:
            self.prompts_list.addItem(QListWidgetItem("No notable trigger prompts recorded for this neuron."))
