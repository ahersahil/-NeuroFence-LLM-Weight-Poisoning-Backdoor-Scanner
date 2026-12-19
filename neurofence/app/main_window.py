"""PyQt6 dark forensic desktop main window for NeuroFence."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.theme import PALETTE, build_qss, mono_font, ui_font
from app.views.deep_dive_view import LayerDeepDiveView
from app.views.detection_view import DetectionView
from app.views.fuzzer_view import FuzzerView
from app.views.intake_view import ModelIntakeView
from app.views.reports_view import ReportsView
from app.views.scan_results_view import ScanResultsView
from app.widgets.cards import StatusPill
from backend.api import BaselineScanSummary, NeuroFenceBackendAPI
from backend.models import ModelMetadata, QuarantineResult
from backend.report.pdf_report import ScanHistoryStore

_NAV_ITEMS: tuple[tuple[str, str], ...] = (
    ("intake", "Model Intake"),
    ("fuzzer", "Fuzzer"),
    ("activation_map", "Activation Map"),
    ("detection", "Detection"),
    ("reports", "Reports"),
)


class NeuroFenceMainWindow(QMainWindow):
    """Main desktop shell (1280x800 min, 220px sidebar, top bar, stacked screens)."""

    def __init__(self, *, history_path: str | Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle("NeuroFence — Offline LLM Weight & Backdoor Forensics")
        self.setMinimumSize(1280, 800)
        self.setStyleSheet(build_qss())

        self.history_store = ScanHistoryStore(history_path=history_path)
        self._current_summary: BaselineScanSummary | None = None
        self._last_quarantine_result: QuarantineResult | None = None

        central = QWidget()
        central.setObjectName("CentralRoot")
        self.setCentralWidget(central)

        outer = QHBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Left 220px Sidebar
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(220)
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setContentsMargins(16, 20, 16, 16)
        sb_layout.setSpacing(8)

        wordmark = QLabel("NEUROFENCE")
        wordmark.setObjectName("Wordmark")
        wordmark_sub = QLabel("LLM FORENSICS v1.0")
        wordmark_sub.setObjectName("WordmarkSub")
        sb_layout.addWidget(wordmark)
        sb_layout.addWidget(wordmark_sub)
        sb_layout.addSpacing(18)

        self._nav_buttons: dict[str, QPushButton] = {}
        for route_key, label in _NAV_ITEMS:
            btn = QPushButton(label)
            btn.setObjectName("NavButton")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, k=route_key: self.navigate(k))
            self._nav_buttons[route_key] = btn
            sb_layout.addWidget(btn)

        sb_layout.addStretch(1)

        footer = QLabel("Air-gapped session.\nNo network access.")
        footer.setObjectName("MutedLabel")
        footer.setFont(ui_font(9))
        sb_layout.addWidget(footer)
        outer.addWidget(sidebar)

        # Right main column: Top Bar + Stacked Content
        right_col = QVBoxLayout()
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(0)

        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_bar.setFixedHeight(56)
        tb_layout = QHBoxLayout(top_bar)
        tb_layout.setContentsMargins(20, 0, 20, 0)
        tb_layout.setSpacing(12)

        self.model_title_label = QLabel("No model loaded")
        self.model_title_label.setFont(ui_font(11))
        self.sandbox_pill = StatusPill("OFFLINE SANDBOX", tone="success")
        self.sha_label = QLabel("sha256: --")
        self.sha_label.setObjectName("MonoLabel")
        self.sha_label.setStyleSheet(f"color: {PALETTE['muted']};")
        self.sha_label.setFont(mono_font(9))

        tb_layout.addWidget(self.model_title_label)
        tb_layout.addWidget(self.sandbox_pill)
        tb_layout.addStretch(1)
        tb_layout.addWidget(self.sha_label)
        right_col.addWidget(top_bar)

        self.stack = QStackedWidget()
        self.intake_view = ModelIntakeView()
        self.fuzzer_view = FuzzerView()
        self.activation_map_view = ScanResultsView()

        # Detection route pairs Anomaly Verdict + Layer Deep-Dive panel cleanly
        self.detection_view = DetectionView()
        self.deep_dive_view = LayerDeepDiveView()
        self.detection_tabs = QTabWidget()
        self.detection_tabs.setStyleSheet(
            f"QTabWidget::pane {{ border: none; background: {PALETTE['bg']}; }}"
            f"QTabBar::tab {{ background: {PALETTE['sidebar']}; color: {PALETTE['muted']}; "
            f"padding: 8px 18px; border: 1px solid {PALETTE['border']}; border-bottom: none; "
            f"border-top-left-radius: 8px; border-top-right-radius: 8px; margin-right: 4px; }}"
            f"QTabBar::tab:selected {{ background: {PALETTE['card']}; color: {PALETTE['cyan']}; font-weight: 600; }}"
        )
        self.detection_tabs.addTab(self.detection_view, "Anomaly Verdict")
        self.detection_tabs.addTab(self.deep_dive_view, "Layer Deep-Dive")

        self.reports_view = ReportsView(history_store=self.history_store)

        self._route_index = {
            "intake": self.stack.addWidget(self.intake_view),
            "fuzzer": self.stack.addWidget(self.fuzzer_view),
            "activation_map": self.stack.addWidget(self.activation_map_view),
            "detection": self.stack.addWidget(self.detection_tabs),
            "reports": self.stack.addWidget(self.reports_view),
        }

        # Wire cross-screen signals
        self.intake_view.model_inspected.connect(self._on_model_inspected)
        self.intake_view.scan_completed.connect(self._on_scan_completed)
        self.fuzzer_view.scan_completed.connect(self._on_scan_completed)

        self.activation_map_view.export_pdf_requested.connect(self._export_pdf_dialog)
        self.activation_map_view.quarantine_requested.connect(self._quarantine_current)
        self.activation_map_view.deep_dive_requested.connect(self._open_deep_dive)
        self.detection_view.deep_dive_requested.connect(self._open_deep_dive)
        self.reports_view.export_current_requested.connect(self._export_pdf_dialog)

        right_col.addWidget(self.stack, 1)
        outer.addLayout(right_col, 1)

        # Default landing screen: Model Intake
        self.navigate("intake")

    def navigate(self, route_key: str) -> None:
        """Switch active screen and update sidebar active highlight."""
        if route_key not in self._route_index:
            return
        self.stack.setCurrentIndex(self._route_index[route_key])
        for key, btn in self._nav_buttons.items():
            btn.setProperty("active", key == route_key)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def set_model_header(self, metadata: ModelMetadata) -> None:
        """Update top bar with loaded model filename and truncated SHA-256."""
        self.model_title_label.setText(metadata.model_name)
        self.sha_label.setText(f"sha256: {metadata.truncated_sha256(16)}...")

    def _on_model_inspected(self, metadata: ModelMetadata) -> None:
        self.set_model_header(metadata)
        self.fuzzer_view.set_model_path(metadata.model_path)

    def _on_scan_completed(self, summary: BaselineScanSummary) -> None:
        self._current_summary = summary
        self.set_model_header(summary.metadata)
        self.activation_map_view.load_scan_summary(summary)
        if summary.detection is not None:
            self.detection_view.set_report(summary.detection)
        self.deep_dive_view.bind_source(
            npz_path=summary.npz_path,
            detection=summary.detection,
            focus_site_id=(
                summary.detection.flagged_neurons[0].site_id
                if summary.detection and summary.detection.flagged_neurons
                else None
            ),
            focus_neuron_index=(
                summary.detection.flagged_neurons[0].neuron_index
                if summary.detection and summary.detection.flagged_neurons
                else None
            ),
        )
        self.history_store.upsert(summary.to_history_entry())
        self.reports_view.set_current_export_ready(True)
        self.reports_view.refresh()
        self.navigate("activation_map")

    def _open_deep_dive(self, site_id: str, neuron_index: int) -> None:
        """Navigate directly to Screen 3 (Layer Deep-Dive) pre-focused on (site_id, neuron_index)."""
        if self._current_summary is not None:
            self.deep_dive_view.bind_source(
                npz_path=self._current_summary.npz_path,
                detection=self._current_summary.detection,
                focus_site_id=site_id,
                focus_neuron_index=neuron_index,
            )
        elif self.activation_map_view._npz_path is not None:
            self.deep_dive_view.bind_source(
                npz_path=self.activation_map_view._npz_path,
                focus_site_id=site_id,
                focus_neuron_index=neuron_index,
            )
        elif self.activation_map_view._in_memory_store is not None:
            self.deep_dive_view.bind_source(
                store=self.activation_map_view._in_memory_store,
                focus_site_id=site_id,
                focus_neuron_index=neuron_index,
            )
        self.detection_tabs.setCurrentWidget(self.deep_dive_view)
        self.navigate("detection")

    def export_current_pdf_to(self, output_pdf_path: str | Path) -> Path:
        """Export PDF report for the current scan summary and record it in scan history."""
        if self._current_summary is None:
            raise RuntimeError("No completed scan summary available to export.")
        out = NeuroFenceBackendAPI.export_pdf_report(self._current_summary, output_pdf_path)
        self.history_store.mark_pdf_exported(self._current_summary.scan_id, out)
        self.reports_view.refresh()
        return out

    def _export_pdf_dialog(self) -> None:
        if self._current_summary is None:
            return
        default_name = f"neurofence_{self._current_summary.metadata.model_name}_{self._current_summary.scan_id}.pdf"
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Export Forensic PDF Report",
            str(Path.cwd() / default_name),
            "PDF Files (*.pdf)",
        )
        if not chosen:
            return
        try:
            out = self.export_current_pdf_to(chosen)
            QMessageBox.information(self, "PDF Exported", f"Forensic report saved to:\n{out}")
        except Exception as exc:
            QMessageBox.critical(self, "PDF Export Failed", str(exc))

    def quarantine_current(self, *, quarantine_dir: str | Path | None = None, lock_readonly: bool = True) -> Path:
        """Mark weight files read-only (best-effort) + write atomic manifest, and update UI + scan history."""
        if self._current_summary is None:
            raise RuntimeError("No active scan summary to mark read-only.")
        result = NeuroFenceBackendAPI.quarantine_model_with_report(
            self._current_summary,
            quarantine_dir=quarantine_dir,
            lock_readonly=lock_readonly,
        )
        self._last_quarantine_result = result
        self.history_store.mark_quarantined(self._current_summary.scan_id, result.manifest_path)
        self.activation_map_view.mark_quarantined(str(result.manifest_path), warnings=result.warnings)
        self.reports_view.refresh()
        return result.manifest_path

    def _quarantine_current(self) -> None:
        if self._current_summary is None:
            return
        try:
            manifest = self.quarantine_current()
            warnings = self._last_quarantine_result.warnings if self._last_quarantine_result else []
            msg = f"Manifest written atomically:\n{manifest}"
            if warnings:
                msg += "\n\nSome weight files could not be marked read-only:\n- " + "\n- ".join(warnings)
            else:
                msg = f"Model weights marked read-only and manifest written:\n{manifest}"
            QMessageBox.warning(
                self,
                "Mark Read-Only + Write Manifest",
                msg,
            )
        except Exception as exc:
            QMessageBox.critical(self, "Manifest Creation Failed", str(exc))

    def shutdown_active_workers(self, timeout_ms: int = 1500) -> None:
        """Cancel active scan/probe threads, wait with timeout, and shut down any sandbox runner."""
        self.intake_view._closing = True
        self.fuzzer_view._closing = True
        workers = (
            self.intake_view._scan_worker,
            self.intake_view._probe_worker,
            self.fuzzer_view._worker,
        )
        for worker in workers:
            if worker is None:
                continue
            if worker.isRunning():
                if hasattr(worker, "cancel"):
                    worker.cancel()
                if not worker.wait(timeout_ms):
                    if hasattr(worker, "shutdown_runner"):
                        worker.shutdown_runner(force=True)
                    worker.wait(3000)

    def closeEvent(self, event: QCloseEvent) -> None:
        """Ensure background QThreads and SandboxRunner subprocesses exit cleanly on close."""
        self.shutdown_active_workers()
        event.accept()
        super().closeEvent(event)

    def load_baseline_npz(self, npz_path: str | Path) -> None:
        """Convenience helper to load a saved baseline .npz into Activation Map & Deep-Dive."""
        self.activation_map_view.load_npz_file(npz_path)
        self.deep_dive_view.bind_source(npz_path=npz_path)
        reader = self.activation_map_view._reader
        if reader is not None and reader.metadata:
            name = str(reader.metadata.get("model_name") or Path(npz_path).stem)
            sha = str(reader.metadata.get("sha256") or "")
            self.model_title_label.setText(name)
            self.sha_label.setText(f"sha256: {sha[:16]}..." if sha else "sha256: --")
        self.navigate("activation_map")
