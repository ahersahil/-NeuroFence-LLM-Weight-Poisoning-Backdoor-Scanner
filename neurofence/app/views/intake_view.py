"""Model Intake screen with drag-and-drop .safetensors zone, metadata, sandbox checks, and scan config."""

from __future__ import annotations

from pathlib import Path
import threading

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QDragEnterEvent, QDropEvent
from PyQt6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.theme import PALETTE, mono_font, ui_font
from app.widgets.cards import ForensicCard, StatusPill
from backend.api import (
    BaselineScanConfig,
    BaselineScanSummary,
    NeuroFenceBackendAPI,
    create_baseline_scan_worker,
)
from backend.fuzzer.generators import FuzzStrategy
from backend.models import ModelMetadata, SandboxChecks, SecurityRejectionError
from backend.sandbox.isolation import DEFAULT_MEMORY_CAP_BYTES, SandboxRunner


class _DropZone(QFrame):
    """Dashed drag-and-drop intake target accepting local .safetensors files or directories."""

    path_dropped = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMinimumHeight(130)
        self._set_hover(False)

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(6)

        self.title = QLabel("Drop a .safetensors model here")
        self.title.setFont(ui_font(14, weight=ui_font().weight()))
        self.title.setStyleSheet(f"color: {PALETTE['text']}; font-weight: 600;")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.sub = QLabel(
            "Local .safetensors file or HuggingFace model folder (pickle/.bin/auto_map payloads are refused)"
        )
        self.sub.setObjectName("MutedLabel")
        self.sub.setAlignment(Qt.AlignmentFlag.AlignCenter)

        btn_row = QHBoxLayout()
        btn_row.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.browse_dir_btn = QPushButton("Browse Model Folder")
        self.browse_dir_btn.setObjectName("SecondaryButton")
        self.browse_file_btn = QPushButton("Browse .safetensors File")
        self.browse_file_btn.setObjectName("SecondaryButton")
        btn_row.addWidget(self.browse_dir_btn)
        btn_row.addWidget(self.browse_file_btn)

        layout.addWidget(self.title)
        layout.addWidget(self.sub)
        layout.addSpacing(6)
        layout.addLayout(btn_row)

    def _set_hover(self, hovering: bool) -> None:
        border_col = PALETTE["cyan"] if hovering else PALETTE["border"]
        bg_col = "#13202E" if hovering else "#0E141C"
        self.setStyleSheet(
            f"QFrame {{ background-color: {bg_col}; border: 2px dashed {border_col}; border-radius: 12px; }}"
        )

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            self._set_hover(True)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event: object) -> None:
        self._set_hover(False)
        super().leaveEvent(event)  # type: ignore[arg-type]

    def dropEvent(self, event: QDropEvent) -> None:
        self._set_hover(False)
        urls = event.mimeData().urls()
        if urls:
            local = urls[0].toLocalFile()
            if local:
                self.path_dropped.emit(local)
                event.acceptProposedAction()


class _SandboxProbeThread(QThread):
    """Runs SandboxRunner.self_check off the UI thread when a model is staged."""

    checked = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, model_path: str, memory_cap_bytes: int) -> None:
        super().__init__()
        self._model_path = model_path
        self._cap = memory_cap_bytes
        self._cancel_requested = False
        self._runner_lock = threading.Lock()
        self._active_runner: SandboxRunner | None = None

    def _attach_runner(self, runner: SandboxRunner) -> None:
        with self._runner_lock:
            self._active_runner = runner
            if self._cancel_requested:
                runner.shutdown(force=True)

    def cancel(self) -> None:
        self._cancel_requested = True

    def shutdown_runner(self, *, force: bool = True) -> None:
        with self._runner_lock:
            runner = self._active_runner
        if runner is not None:
            runner.shutdown(force=force)

    def run(self) -> None:
        try:
            res = NeuroFenceBackendAPI.probe_sandbox_checks(
                self._model_path,
                memory_cap_bytes=self._cap,
                on_runner_created=self._attach_runner,
            )
            self.checked.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            with self._runner_lock:
                self._active_runner = None


class ModelIntakeView(QWidget):
    """Screen 1: Model drop zone, metadata card, sandbox checks card, and fuzzer config + Start scan."""

    model_inspected = pyqtSignal(object)  # ModelMetadata
    scan_completed = pyqtSignal(object)   # BaselineScanSummary

    def __init__(self, output_dir: Path | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._output_dir = output_dir or (Path.home() / ".neurofence" / "baselines")
        self._current_model_path: str = ""
        self._current_meta: ModelMetadata | None = None
        self._scan_worker = None
        self._probe_worker: _SandboxProbeThread | None = None
        self._closing = False

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(14)

        self.drop_zone = _DropZone()
        self.drop_zone.path_dropped.connect(self.load_model_path)
        self.drop_zone.browse_dir_btn.clicked.connect(self._browse_dir)
        self.drop_zone.browse_file_btn.clicked.connect(self._browse_file)
        root.addWidget(self.drop_zone)

        self.error_banner = QLabel("")
        self.error_banner.setVisible(False)
        self.error_banner.setWordWrap(True)
        self.error_banner.setStyleSheet(
            f"background-color: rgba(255, 107, 94, 0.14); color: {PALETTE['danger']}; "
            f"border: 1px solid {PALETTE['danger']}; border-radius: 8px; padding: 8px 12px;"
        )
        root.addWidget(self.error_banner)

        # Middle row: Metadata Card + Sandbox Checks Card
        mid_row = QHBoxLayout()
        mid_row.setSpacing(12)

        meta_card = ForensicCard("Model Metadata")
        meta_form = QFormLayout()
        meta_form.setSpacing(7)
        self.meta_arch = QLabel("--")
        self.meta_params = QLabel("--")
        self.meta_layers = QLabel("--")
        self.meta_size = QLabel("--")
        self.meta_sha = QLabel("--")
        for lbl in (self.meta_arch, self.meta_params, self.meta_layers, self.meta_size, self.meta_sha):
            lbl.setFont(mono_font(9))
        self.meta_sha.setWordWrap(True)
        meta_form.addRow("Architecture:", self.meta_arch)
        meta_form.addRow("Parameters:", self.meta_params)
        meta_form.addRow("Layers / Hidden:", self.meta_layers)
        meta_form.addRow("Size / Dtype:", self.meta_size)
        meta_form.addRow("SHA-256:", self.meta_sha)
        meta_card.root_layout.addLayout(meta_form)

        sbx_card = ForensicCard("Sandbox Isolation Checks")
        assert sbx_card.header_layout is not None
        self.sbx_status_pill = StatusPill("READY", tone="cyan")
        sbx_card.header_layout.addWidget(self.sbx_status_pill)
        sbx_form = QFormLayout()
        sbx_form.setSpacing(7)
        default_cap_gib = max(1, min(32, int(round(DEFAULT_MEMORY_CAP_BYTES / (1024 ** 3)))))
        self.chk_net = StatusPill("PENDING", tone="amber")
        self.chk_pickle = StatusPill("PENDING", tone="amber")
        self.chk_ro = StatusPill("PENDING", tone="amber")
        self.chk_mem = StatusPill(f"{default_cap_gib}.0 GiB CAP", tone="cyan")
        sbx_form.addRow("Network Blocked:", self.chk_net)
        sbx_form.addRow("No Pickle Payloads:", self.chk_pickle)
        sbx_form.addRow("Read-Only Filesystem:", self.chk_ro)
        sbx_form.addRow("Memory Cap:", self.chk_mem)
        sbx_card.root_layout.addLayout(sbx_form)

        mid_row.addWidget(meta_card, 3)
        mid_row.addWidget(sbx_card, 2)
        root.addLayout(mid_row)

        # Bottom: Fuzzer Config Card + Start Scan
        fuzz_card = ForensicCard("Fuzzer & Scan Configuration")
        cfg_top = QHBoxLayout()
        cfg_top.setSpacing(16)

        left_cfg = QFormLayout()
        self.budget_spin = QSpinBox()
        self.budget_spin.setRange(12, 50000)
        self.budget_spin.setValue(150)
        self.cap_gb_spin = QSpinBox()
        self.cap_gb_spin.setRange(1, 32)
        self.cap_gb_spin.setValue(default_cap_gib)
        self.cap_gb_spin.setSuffix(" GiB")
        self.hooked_layers_lbl = QLabel("--")
        self.hooked_layers_lbl.setFont(mono_font(9))
        left_cfg.addRow("Prompt Budget:", self.budget_spin)
        left_cfg.addRow("Sandbox Memory Cap:", self.cap_gb_spin)
        left_cfg.addRow("Hooked Layers:", self.hooked_layers_lbl)

        right_cfg = QVBoxLayout()
        self.chk_strat_noise = QCheckBox("Strategy 1: Random token/char noise")
        self.chk_strat_noise.setChecked(True)
        self.chk_strat_edge = QCheckBox("Strategy 2: Edge cases (empty, long, unicode, code)")
        self.chk_strat_edge.setChecked(True)
        self.chk_strat_trig = QCheckBox("Strategy 3: Known-trigger wordlist (triggers.txt)")
        self.chk_strat_trig.setChecked(True)
        self.chk_intermediate = QCheckBox("Opt-in: Hook MLP intermediate (down_proj input)")
        self.chk_intermediate.setChecked(False)
        right_cfg.addWidget(self.chk_strat_noise)
        right_cfg.addWidget(self.chk_strat_edge)
        right_cfg.addWidget(self.chk_strat_trig)
        right_cfg.addWidget(self.chk_intermediate)
        right_cfg.addStretch(1)

        cfg_top.addLayout(left_cfg, 1)
        cfg_top.addLayout(right_cfg, 1)
        fuzz_card.root_layout.addLayout(cfg_top)

        action_row = QHBoxLayout()
        self.start_scan_btn = QPushButton("Start scan")
        self.start_scan_btn.setObjectName("PrimaryButton")
        self.start_scan_btn.setEnabled(False)
        self.start_scan_btn.clicked.connect(self.start_scan)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("DangerButton")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_scan)

        self.scan_status_lbl = QLabel("Drop or select a .safetensors model to begin.")
        self.scan_status_lbl.setObjectName("MutedLabel")
        self.scan_status_lbl.setFont(mono_font(9))

        action_row.addWidget(self.start_scan_btn)
        action_row.addWidget(self.cancel_btn)
        action_row.addSpacing(12)
        action_row.addWidget(self.scan_status_lbl, 1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        fuzz_card.root_layout.addLayout(action_row)
        fuzz_card.root_layout.addWidget(self.progress_bar)
        root.addWidget(fuzz_card)
        root.addStretch(1)

    def _browse_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Local .safetensors Model Directory")
        if folder:
            self.load_model_path(folder)

    def _browse_file(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select .safetensors Model File",
            str(Path.cwd()),
            "Model Files (*.safetensors);;All Files (*)",
        )
        if file_path:
            self.load_model_path(file_path)

    def load_model_path(self, model_path: str, *, run_sandbox_probe: bool = True) -> bool:
        """Inspect a dropped/selected local model path and populate intake cards."""
        self.error_banner.setVisible(False)
        try:
            meta = NeuroFenceBackendAPI.inspect_model(model_path)
        except SecurityRejectionError as exc:
            self._current_model_path = ""
            self._current_meta = None
            self.start_scan_btn.setEnabled(False)
            self.chk_pickle.setText("REFUSED")
            self.chk_pickle.set_tone("danger")
            self.error_banner.setText(f"SECURITY REJECTION: {exc}")
            self.error_banner.setVisible(True)
            return False
        except Exception as exc:
            self._current_model_path = ""
            self._current_meta = None
            self.start_scan_btn.setEnabled(False)
            self.error_banner.setText(f"Intake Error: {exc}")
            self.error_banner.setVisible(True)
            return False

        self._current_model_path = str(Path(model_path).resolve())
        self._current_meta = meta

        self.meta_arch.setText(f"{meta.architecture} ({meta.model_type})")
        self.meta_params.setText(f"{meta.param_count:,}")
        self.meta_layers.setText(f"{meta.layer_count} blocks / {meta.hidden_size} hidden")
        self.meta_size.setText(f"{meta.total_size_bytes / (1024 ** 2):.2f} MiB ({meta.dtype})")
        self.meta_sha.setText(meta.sha256)
        self.hooked_layers_lbl.setText(
            f"{meta.layer_count} blocks × 2 streams ({meta.layer_count * 2} hooks)"
        )

        self.chk_pickle.setText("VERIFIED SAFE")
        self.chk_pickle.set_tone("success")
        cap_gib = self.cap_gb_spin.value()
        self.chk_mem.setText(f"{cap_gib}.0 GiB CAP")
        self.chk_mem.set_tone("cyan")
        self.start_scan_btn.setEnabled(True)
        self.scan_status_lbl.setText(f"Model staged: {meta.model_name} (ready to scan)")
        self.model_inspected.emit(meta)

        if run_sandbox_probe:
            if self._probe_worker is not None and self._probe_worker.isRunning():
                self._probe_worker.cancel()
                if not self._probe_worker.wait(1000):
                    self._probe_worker.shutdown_runner(force=True)
                    self._probe_worker.wait(2000)
            self.sbx_status_pill.setText("PROBING...")
            self.sbx_status_pill.set_tone("amber")
            self._probe_worker = _SandboxProbeThread(
                self._current_model_path,
                self.cap_gb_spin.value() * (1024 ** 3),
            )
            self._probe_worker.checked.connect(self._on_sandbox_probe_ok)
            self._probe_worker.failed.connect(self._on_sandbox_probe_fail)
            self._probe_worker.start()
        return True

    def _on_sandbox_probe_ok(self, checks: SandboxChecks) -> None:
        self.chk_net.setText("BLOCKED" if checks.network_blocked else "FAIL")
        self.chk_net.set_tone("success" if checks.network_blocked else "danger")
        self.chk_ro.setText("READ-ONLY" if checks.read_only_filesystem else "FAIL")
        self.chk_ro.set_tone("success" if checks.read_only_filesystem else "danger")
        self.chk_mem.setText(f"{checks.memory_cap_bytes / (1024 ** 3):.1f} GiB CAP")
        self.sbx_status_pill.setText("SANDBOX VERIFIED" if checks.all_passed() else "CHECK FAILED")
        self.sbx_status_pill.set_tone("success" if checks.all_passed() else "danger")

    def _on_sandbox_probe_fail(self, err: str) -> None:
        if self._closing:
            return
        self.sbx_status_pill.setText("PROBE ERROR")
        self.sbx_status_pill.set_tone("danger")
        self.error_banner.setText(f"Sandbox check error: {err}")
        self.error_banner.setVisible(True)

    def start_scan(self) -> None:
        """Launch non-blocking background QThread scan + detection."""
        if not self._current_model_path or self._current_meta is None:
            return
        strategies: list[FuzzStrategy] = []
        if self.chk_strat_noise.isChecked():
            strategies.append(FuzzStrategy.RANDOM_NOISE)
        if self.chk_strat_edge.isChecked():
            strategies.append(FuzzStrategy.EDGE_CASES)
        if self.chk_strat_trig.isChecked():
            strategies.append(FuzzStrategy.TRIGGERS)
        if not strategies:
            QMessageBox.warning(self, "No Strategies", "Select at least one fuzzer strategy.")
            return

        self._output_dir.mkdir(parents=True, exist_ok=True)
        out_npz = self._output_dir / f"{self._current_meta.model_name}_{self._current_meta.truncated_sha256(8)}.npz"
        cfg = BaselineScanConfig(
            total_prompts=self.budget_spin.value(),
            batch_size=16,
            seed=1337,
            strategies=tuple(strategies),
            include_intermediate=self.chk_intermediate.isChecked(),
            memory_cap_bytes=self.cap_gb_spin.value() * (1024 ** 3),
        )

        self.start_scan_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress_bar.setRange(0, cfg.total_prompts)
        self.progress_bar.setValue(0)
        self.scan_status_lbl.setText("Launching air-gapped sandbox worker...")

        self._scan_worker = create_baseline_scan_worker(
            self._current_model_path,
            out_npz,
            config=cfg,
            run_detection=True,
        )
        self._scan_worker.progress.connect(self._on_scan_progress)
        self._scan_worker.finished_scan.connect(self._on_scan_finished)
        self._scan_worker.failed.connect(self._on_scan_failed)
        self._scan_worker.start()

    def cancel_scan(self) -> None:
        if self._scan_worker is not None:
            self._scan_worker.cancel()
            self.scan_status_lbl.setText("Cancelling scan after current batch...")

    def _on_scan_progress(self, done: int, total: int, rss_bytes: int) -> None:
        self.progress_bar.setMaximum(max(1, total))
        self.progress_bar.setValue(done)
        self.scan_status_lbl.setText(
            f"Scanning {done}/{total} prompts | Worker RSS {rss_bytes / (1024 ** 2):.1f} MiB"
        )

    def _on_scan_finished(self, summary: BaselineScanSummary) -> None:
        self.start_scan_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setValue(self.progress_bar.maximum())
        self._on_sandbox_probe_ok(summary.checks)
        score = summary.detection.safety_score if summary.detection else "--"
        self.scan_status_lbl.setText(f"Completed — Safety score: {score}/100")
        self.scan_completed.emit(summary)

    def _on_scan_failed(self, err: str) -> None:
        self.start_scan_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.scan_status_lbl.setText(f"Failed: {err}")
        if not self._closing:
            QMessageBox.critical(self, "Scan Error", err)
