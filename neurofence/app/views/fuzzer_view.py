"""Fuzzer configuration and background baseline scan screen."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.theme import mono_font, ui_font
from app.widgets.cards import ForensicCard
from backend.api import BaselineScanConfig, BaselineScanSummary, create_baseline_scan_worker
from backend.fuzzer.generators import FuzzStrategy


class FuzzerView(QWidget):
    """Configures the 3-strategy prompt fuzzer and runs non-blocking baseline scans."""

    scan_completed = pyqtSignal(object)  # BaselineScanSummary

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._worker = None
        self._closing = False

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(14)

        title = QLabel("Streaming Prompt Fuzzer & Baseline Builder")
        title.setObjectName("SectionTitle")
        title.setFont(ui_font(13))
        subtitle = QLabel(
            "Streams batches across random noise, edge cases, and triggers.txt into the isolated sandbox "
            "and persists compact Welford baseline statistics as .npz."
        )
        subtitle.setObjectName("MutedLabel")
        subtitle.setWordWrap(True)
        root.addWidget(title)
        root.addWidget(subtitle)

        model_card = ForensicCard("Target & Baseline Output")
        form = QFormLayout()
        form.setSpacing(10)

        self.model_path_edit = QLineEdit()
        self.model_path_edit.setPlaceholderText("Select local .safetensors folder or file...")
        self.model_path_edit.setFont(mono_font(9))
        browse_model_btn = QPushButton("Browse Model")
        browse_model_btn.setObjectName("SecondaryButton")
        browse_model_btn.clicked.connect(self._browse_model)

        model_row = QHBoxLayout()
        model_row.addWidget(self.model_path_edit, 1)
        model_row.addWidget(browse_model_btn)
        form.addRow("Model Path:", model_row)

        self.output_npz_edit = QLineEdit(str(Path.cwd() / "neurofence_baseline.npz"))
        self.output_npz_edit.setFont(mono_font(9))
        browse_out_btn = QPushButton("Save As...")
        browse_out_btn.setObjectName("SecondaryButton")
        browse_out_btn.clicked.connect(self._browse_output)

        out_row = QHBoxLayout()
        out_row.addWidget(self.output_npz_edit, 1)
        out_row.addWidget(browse_out_btn)
        form.addRow("Baseline .npz:", out_row)
        model_card.root_layout.addLayout(form)
        root.addWidget(model_card)

        cfg_card = ForensicCard("Fuzzer Parameters & Strategies")
        cfg_form = QFormLayout()
        cfg_form.setSpacing(10)

        self.prompt_budget_spin = QSpinBox()
        self.prompt_budget_spin.setRange(6, 50000)
        self.prompt_budget_spin.setValue(120)

        self.batch_size_spin = QSpinBox()
        self.batch_size_spin.setRange(1, 128)
        self.batch_size_spin.setValue(16)

        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 999999)
        self.seed_spin.setValue(1337)

        self.clusters_spin = QSpinBox()
        self.clusters_spin.setRange(8, 256)
        self.clusters_spin.setValue(64)

        cfg_form.addRow("Prompt Budget:", self.prompt_budget_spin)
        cfg_form.addRow("Batch Size:", self.batch_size_spin)
        cfg_form.addRow("Deterministic Seed:", self.seed_spin)
        cfg_form.addRow("Heatmap Clusters:", self.clusters_spin)

        strat_row = QHBoxLayout()
        self.chk_noise = QCheckBox("1. Random Token/Char Noise")
        self.chk_noise.setChecked(True)
        self.chk_edge = QCheckBox("2. Edge Cases (Empty, Long, Unicode, Code)")
        self.chk_edge.setChecked(True)
        self.chk_triggers = QCheckBox("3. Known Triggers (triggers.txt)")
        self.chk_triggers.setChecked(True)
        strat_row.addWidget(self.chk_noise)
        strat_row.addWidget(self.chk_edge)
        strat_row.addWidget(self.chk_triggers)
        strat_row.addStretch(1)
        cfg_form.addRow("Strategies:", strat_row)

        self.chk_intermediate = QCheckBox("Include MLP intermediate stream (down_proj input)")
        self.chk_intermediate.setChecked(False)
        cfg_form.addRow("Optional Stream:", self.chk_intermediate)
        cfg_card.root_layout.addLayout(cfg_form)
        root.addWidget(cfg_card)

        run_card = ForensicCard("Execution")
        btn_row = QHBoxLayout()
        self.start_btn = QPushButton("Start Baseline Fuzz Scan")
        self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.clicked.connect(self.start_scan)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("DangerButton")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_scan)

        self.status_label = QLabel("Idle — ready for offline fuzzing.")
        self.status_label.setObjectName("MutedLabel")
        self.status_label.setFont(mono_font(9))

        btn_row.addWidget(self.start_btn)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addSpacing(12)
        btn_row.addWidget(self.status_label, 1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        run_card.root_layout.addLayout(btn_row)
        run_card.root_layout.addWidget(self.progress_bar)
        root.addWidget(run_card)
        root.addStretch(1)

    def set_model_path(self, model_path: str) -> None:
        """Pre-fill model path field from intake or CLI."""
        self.model_path_edit.setText(model_path)

    def _browse_model(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Local .safetensors Model Directory")
        if folder:
            self.model_path_edit.setText(folder)

    def _browse_output(self) -> None:
        out, _ = QFileDialog.getSaveFileName(
            self,
            "Save Baseline .npz File",
            self.output_npz_edit.text(),
            "NumPy Compressed (*.npz)",
        )
        if out:
            self.output_npz_edit.setText(out)

    def start_scan(self) -> None:
        """Validate inputs and start non-blocking QThread baseline scan."""
        model_path = self.model_path_edit.text().strip()
        output_npz = self.output_npz_edit.text().strip()
        if not model_path:
            QMessageBox.warning(self, "Missing Model", "Select a local .safetensors model folder or file first.")
            return

        strategies: list[FuzzStrategy] = []
        if self.chk_noise.isChecked():
            strategies.append(FuzzStrategy.RANDOM_NOISE)
        if self.chk_edge.isChecked():
            strategies.append(FuzzStrategy.EDGE_CASES)
        if self.chk_triggers.isChecked():
            strategies.append(FuzzStrategy.TRIGGERS)
        if not strategies:
            QMessageBox.warning(self, "No Strategy", "Enable at least one fuzzing strategy.")
            return

        cfg = BaselineScanConfig(
            total_prompts=self.prompt_budget_spin.value(),
            batch_size=self.batch_size_spin.value(),
            seed=self.seed_spin.value(),
            strategies=tuple(strategies),
            include_intermediate=self.chk_intermediate.isChecked(),
            num_clusters=self.clusters_spin.value(),
        )
        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress_bar.setRange(0, cfg.total_prompts)
        self.progress_bar.setValue(0)
        self.status_label.setText("Starting isolated sandbox worker...")

        self._worker = create_baseline_scan_worker(model_path, output_npz, config=cfg)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_scan.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def cancel_scan(self) -> None:
        """Request cancellation of the active scan worker."""
        if self._worker is not None:
            self._worker.cancel()
            self.status_label.setText("Cancelling after current batch...")

    def _on_progress(self, done: int, total: int, rss_bytes: int) -> None:
        self.progress_bar.setMaximum(max(1, total))
        self.progress_bar.setValue(done)
        self.status_label.setText(
            f"Fuzzing {done}/{total} prompts | Worker RSS {rss_bytes / (1024 ** 2):.1f} MiB"
        )

    def _on_finished(self, summary: BaselineScanSummary) -> None:
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setValue(self.progress_bar.maximum())
        self.status_label.setText(
            f"Saved {summary.npz_path} ({summary.npz_size_bytes / 1024:.1f} KiB)"
        )
        self.scan_completed.emit(summary)

    def _on_failed(self, err: str) -> None:
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.status_label.setText(f"Scan error: {err}")
        if not self._closing:
            QMessageBox.critical(self, "Sandbox Scan Failed", err)
