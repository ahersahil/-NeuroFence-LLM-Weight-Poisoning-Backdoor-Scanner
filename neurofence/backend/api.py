"""Local IPC and orchestration API bridging the PyQt6 frontend with the isolated backend."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import stat
import threading
from typing import Any, Callable
import uuid

from backend.detector.anomaly import (
    DetectorConfig,
    detect_anomalies_from_baseline,
    refine_findings_with_sandbox,
)
from backend.fuzzer.generators import FuzzStrategy, StreamingPromptFuzzer
from backend.models import (
    DetectionReport,
    HeatmapPayload,
    HookPointInfo,
    LayerClusterDetail,
    ModelMetadata,
    QuarantineFileStatus,
    QuarantineResult,
    SandboxChecks,
    ScanHistoryEntry,
)
from backend.report.pdf_report import atomic_write_text, generate_forensic_pdf_report
from backend.sandbox.isolation import DEFAULT_MEMORY_CAP_BYTES, SandboxConfig, SandboxRunner
from backend.sandbox.loader import inspect_model_metadata
from backend.tracker.stats import LazyBaselineReader


@dataclass(frozen=True)
class BaselineScanConfig:
    """Configuration for a streaming fuzzer + Welford baseline scan."""

    total_prompts: int = 120
    batch_size: int = 16
    seed: int = 1337
    strategies: tuple[FuzzStrategy, ...] = (
        FuzzStrategy.RANDOM_NOISE,
        FuzzStrategy.EDGE_CASES,
        FuzzStrategy.TRIGGERS,
    )
    triggers_path: str | None = None
    max_length: int = 96
    active_threshold: float = 0.05
    num_clusters: int = 64
    stream: str = "mlp_output"
    include_intermediate: bool = False
    memory_cap_bytes: int = DEFAULT_MEMORY_CAP_BYTES
    timeout_seconds: float = 180.0
    dtype: str | None = None


@dataclass
class BaselineScanSummary:
    """Compact summary emitted when a baseline fuzzing scan finishes."""

    metadata: ModelMetadata
    checks: SandboxChecks
    npz_path: str
    npz_size_bytes: int
    prompts_tested: int
    heatmap: HeatmapPayload
    available_streams: list[str] = field(default_factory=list)
    detection: DetectionReport | None = None
    scan_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))
    strategies_run: list[str] = field(default_factory=list)

    def to_history_entry(self, pdf_path: str = "", quarantined: bool = False) -> ScanHistoryEntry:
        """Convert scan summary to a compact ScanHistoryEntry record."""
        score = self.detection.safety_score if self.detection is not None else 100
        verdict = self.detection.verdict.value if self.detection is not None else "Baseline Only"
        flagged = len(self.detection.flagged_neurons) if self.detection is not None else 0
        return ScanHistoryEntry(
            scan_id=self.scan_id,
            model_name=self.metadata.model_name,
            model_path=self.metadata.model_path,
            sha256=self.metadata.sha256,
            timestamp_utc=self.timestamp_utc,
            safety_score=score,
            verdict=verdict,
            prompts_tested=self.prompts_tested,
            flagged_count=flagged,
            npz_path=self.npz_path,
            pdf_path=pdf_path,
            quarantined=quarantined,
        )


@dataclass
class LoadedSandboxSession:
    """Active sandbox session bound to a verified local .safetensors model."""

    runner: SandboxRunner
    metadata: ModelMetadata
    checks: SandboxChecks
    hook_points: list[HookPointInfo]
    initial_rss_bytes: int

    def infer(self, prompts: list[str], *, return_energies: bool = True, max_length: int = 128) -> dict[str, Any]:
        """Run isolated tracked inference for a batch of prompts."""
        return self.runner.run_inference(
            prompts,
            return_energies=return_energies,
            max_length=max_length,
        )

    def memory_stats(self) -> dict[str, Any]:
        """Query current worker memory stats and active hook count."""
        return self.runner.memory_stats()

    def close(self) -> None:
        """Shut down the isolated sandbox subprocess."""
        self.runner.shutdown()

    def __enter__(self) -> "LoadedSandboxSession":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


class NeuroFenceBackendAPI:
    """Local IPC facade for inspection, sandboxed fuzzing, anomaly detection, and lazy querying."""

    @staticmethod
    def inspect_model(model_path: str | Path) -> ModelMetadata:
        """Inspect .safetensors model metadata and SHA-256 without loading weights."""
        return inspect_model_metadata(model_path)

    @staticmethod
    def open_sandbox_session(
        model_path: str | Path,
        *,
        memory_cap_bytes: int = DEFAULT_MEMORY_CAP_BYTES,
        timeout_seconds: float = 120.0,
        dtype: str | None = None,
        max_buffer_size: int = 32,
        include_intermediate: bool = False,
        on_runner_created: Callable[[SandboxRunner], None] | None = None,
    ) -> LoadedSandboxSession:
        """Launch an isolated worker, verify sandbox controls, and load a .safetensors model."""
        config = SandboxConfig(
            memory_cap_bytes=memory_cap_bytes,
            timeout_seconds=timeout_seconds,
        )
        runner = SandboxRunner(config).start()
        if on_runner_created is not None:
            on_runner_created(runner)
        try:
            checks = runner.self_check(model_path)
            metadata, hook_points, rss_bytes = runner.load_model(
                model_path,
                dtype=dtype,
                attach_hooks=True,
                include_intermediate=include_intermediate,
                max_buffer_size=max_buffer_size,
            )
            return LoadedSandboxSession(
                runner=runner,
                metadata=metadata,
                checks=checks,
                hook_points=hook_points,
                initial_rss_bytes=rss_bytes,
            )
        except Exception:
            runner.shutdown()
            raise

    @staticmethod
    def run_baseline_scan(
        model_path: str | Path,
        output_npz_path: str | Path,
        config: BaselineScanConfig | None = None,
        *,
        progress_callback: Callable[[int, int, int], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
        run_detection: bool = False,
        detector_config: DetectorConfig | None = None,
        on_runner_created: Callable[[SandboxRunner], None] | None = None,
    ) -> BaselineScanSummary:
        """Stream fuzzed prompts into the isolated sandbox, save .npz, and optionally run detection."""
        cfg = config or BaselineScanConfig()
        fuzzer = StreamingPromptFuzzer(
            total_prompts=cfg.total_prompts,
            batch_size=cfg.batch_size,
            seed=cfg.seed,
            strategies=cfg.strategies,
            triggers_path=cfg.triggers_path,
        )

        detection: DetectionReport | None = None
        with NeuroFenceBackendAPI.open_sandbox_session(
            model_path,
            memory_cap_bytes=cfg.memory_cap_bytes,
            timeout_seconds=cfg.timeout_seconds,
            dtype=cfg.dtype,
            max_buffer_size=1,
            include_intermediate=cfg.include_intermediate,
            on_runner_created=on_runner_created,
        ) as session:
            session.runner.start_baseline(
                active_threshold=cfg.active_threshold,
                scan_metadata={
                    "seed": cfg.seed,
                    "strategies": [s.value for s in cfg.strategies],
                    "total_prompts_requested": cfg.total_prompts,
                    "include_intermediate": cfg.include_intermediate,
                },
            )

            processed = 0
            was_cancelled = False
            for batch in fuzzer.iter_batches():
                if is_cancelled is not None and is_cancelled():
                    was_cancelled = True
                    break
                prompts = [item.prompt for item in batch]
                indices = [item.index for item in batch]
                resp = session.runner.scan_batch(
                    prompts,
                    prompt_indices=indices,
                    max_length=cfg.max_length,
                )
                processed += int(resp["prompts_processed"])
                if progress_callback is not None:
                    progress_callback(processed, cfg.total_prompts, int(resp["rss_bytes"]))

            finish_resp = session.runner.finish_baseline(output_npz_path)
            hook_warnings = list(finish_resp.get("hook_warnings") or [])

            if run_detection:
                detection = detect_anomalies_from_baseline(
                    finish_resp["npz_path"],
                    config=detector_config,
                    triggers_path=cfg.triggers_path,
                    cancelled=was_cancelled,
                    extra_warnings=hook_warnings,
                )
                if detection.flagged_neurons and not was_cancelled and (is_cancelled is None or not is_cancelled()):
                    detection = refine_findings_with_sandbox(
                        detection,
                        session.runner,
                        max_length=cfg.max_length,
                        config=detector_config,
                    )

        reader = LazyBaselineReader(finish_resp["npz_path"])
        available_streams = reader.available_streams()
        target_stream = cfg.stream if cfg.stream in available_streams else available_streams[0]
        heatmap = reader.build_heatmap_payload(
            stream=target_stream,
            num_clusters=cfg.num_clusters,
        )
        return BaselineScanSummary(
            metadata=session.metadata,
            checks=session.checks,
            npz_path=str(finish_resp["npz_path"]),
            npz_size_bytes=int(finish_resp["size_bytes"]),
            prompts_tested=int(finish_resp["prompts_total"]),
            heatmap=heatmap,
            available_streams=available_streams,
            detection=detection,
            strategies_run=[s.value for s in cfg.strategies],
        )

    @staticmethod
    def run_detection_scan(
        model_path: str | Path,
        output_npz_path: str | Path,
        config: BaselineScanConfig | None = None,
        *,
        detector_config: DetectorConfig | None = None,
        progress_callback: Callable[[int, int, int], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> BaselineScanSummary:
        """Execute full end-to-end fuzzing, baseline persistence, and causal backdoor detection."""
        return NeuroFenceBackendAPI.run_baseline_scan(
            model_path,
            output_npz_path,
            config=config,
            progress_callback=progress_callback,
            is_cancelled=is_cancelled,
            run_detection=True,
            detector_config=detector_config,
        )

    @staticmethod
    def load_heatmap_from_npz(
        npz_path: str | Path,
        *,
        stream: str = "mlp_output",
        num_clusters: int = 64,
        anomaly_threshold_sigma: float = 6.0,
    ) -> HeatmapPayload:
        """Load compact clustered heatmap payload lazily from a baseline .npz file."""
        reader = LazyBaselineReader(npz_path)
        return reader.build_heatmap_payload(
            stream=stream,
            num_clusters=num_clusters,
            anomaly_threshold_sigma=anomaly_threshold_sigma,
        )

    @staticmethod
    def load_layer_detail_from_npz(
        npz_path: str | Path,
        site_id: str,
        neuron_range: tuple[int, int] | None = None,
    ) -> LayerClusterDetail:
        """Lazily load per-neuron statistics and histograms for a clicked heatmap cell."""
        reader = LazyBaselineReader(npz_path)
        return reader.get_layer_detail(site_id, neuron_range=neuron_range)

    @staticmethod
    def probe_sandbox_checks(
        model_path: str | Path,
        *,
        memory_cap_bytes: int = DEFAULT_MEMORY_CAP_BYTES,
        on_runner_created: Callable[[SandboxRunner], None] | None = None,
    ) -> SandboxChecks:
        """Run a lightweight subprocess self_check for the Model Intake card."""
        with SandboxRunner(SandboxConfig(memory_cap_bytes=memory_cap_bytes, timeout_seconds=30.0)) as runner:
            if on_runner_created is not None:
                on_runner_created(runner)
            return runner.self_check(model_path)

    @staticmethod
    def export_pdf_report(
        summary: BaselineScanSummary,
        output_pdf_path: str | Path,
        *,
        page_compression: int = 1,
    ) -> Path:
        """Generate an offline ReportLab forensic PDF from a completed scan summary."""
        if summary.detection is None:
            detection = detect_anomalies_from_baseline(summary.npz_path)
        else:
            detection = summary.detection
        return generate_forensic_pdf_report(
            output_pdf_path,
            metadata=summary.metadata,
            checks=summary.checks,
            detection=detection,
            heatmap=summary.heatmap,
            npz_path=summary.npz_path,
            strategies_run=summary.strategies_run or ("random_noise", "edge_cases", "triggers"),
            timestamp_utc=summary.timestamp_utc,
            page_compression=page_compression,
        )

    @staticmethod
    def quarantine_model_with_report(
        summary: BaselineScanSummary,
        *,
        quarantine_dir: str | Path | None = None,
        lock_readonly: bool = True,
    ) -> QuarantineResult:
        """Mark model weight files read-only (best-effort per file) and write manifest atomically."""
        q_dir = Path(quarantine_dir) if quarantine_dir is not None else (Path.home() / ".neurofence" / "quarantine")
        q_dir.mkdir(parents=True, exist_ok=True)

        file_statuses: list[QuarantineFileStatus] = []
        warnings: list[str] = []
        if lock_readonly:
            for st_file in summary.metadata.safetensors_files:
                p = Path(st_file)
                if not p.is_file():
                    err = "Weight file not found"
                    file_statuses.append(QuarantineFileStatus(path=str(p), readonly_applied=False, error=err))
                    warnings.append(f"{p.name}: {err}")
                    continue
                try:
                    os.chmod(p, stat.S_IREAD)
                    file_statuses.append(QuarantineFileStatus(path=str(p), readonly_applied=True))
                except OSError as exc:
                    err = str(exc)
                    file_statuses.append(QuarantineFileStatus(path=str(p), readonly_applied=False, error=err))
                    warnings.append(f"{p.name}: chmod failed ({err})")

        manifest_path = q_dir / f"{summary.metadata.truncated_sha256(12)}_{summary.metadata.model_name}.quarantine.json"
        payload = {
            "scan_id": summary.scan_id,
            "quarantined_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "model_name": summary.metadata.model_name,
            "model_path": summary.metadata.model_path,
            "sha256": summary.metadata.sha256,
            "safety_score": summary.detection.safety_score if summary.detection else None,
            "verdict": summary.detection.verdict.value if summary.detection else "Unknown",
            "lock_readonly_requested": lock_readonly,
            "file_statuses": [
                {"path": fs.path, "readonly_applied": fs.readonly_applied, "error": fs.error}
                for fs in file_statuses
            ],
            "warnings": warnings,
            "flagged_neurons": [
                {
                    "site_id": f.site_id,
                    "neuron_index": f.neuron_index,
                    "effective_sigma": f.effective_sigma,
                    "triggers": f.trigger_candidates,
                }
                for f in (summary.detection.flagged_neurons if summary.detection else [])
            ],
        }
        atomic_write_text(manifest_path, json.dumps(payload, indent=2))
        return QuarantineResult(manifest_path=manifest_path, file_statuses=file_statuses, warnings=warnings)

    @staticmethod
    def quarantine_model(
        summary: BaselineScanSummary,
        *,
        quarantine_dir: str | Path | None = None,
        lock_readonly: bool = True,
    ) -> Path:
        """Create an atomic read-only manifest and best-effort write-protect weight files."""
        return NeuroFenceBackendAPI.quarantine_model_with_report(
            summary,
            quarantine_dir=quarantine_dir,
            lock_readonly=lock_readonly,
        ).manifest_path


def create_baseline_scan_worker(
    model_path: str | Path,
    output_npz_path: str | Path,
    config: BaselineScanConfig | None = None,
    *,
    run_detection: bool = True,
) -> Any:
    """Create a PyQt6 QThread worker that runs NeuroFence scan + detection off-thread."""
    from PyQt6.QtCore import QThread, pyqtSignal

    class _BaselineScanQThread(QThread):
        progress = pyqtSignal(int, int, int)  # done, total, rss_bytes
        finished_scan = pyqtSignal(object)  # BaselineScanSummary
        failed = pyqtSignal(str)

        def __init__(self) -> None:
            super().__init__()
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
                summary = NeuroFenceBackendAPI.run_baseline_scan(
                    model_path,
                    output_npz_path,
                    config=config,
                    progress_callback=lambda done, total, rss: self.progress.emit(done, total, rss),
                    is_cancelled=lambda: self._cancel_requested,
                    run_detection=run_detection,
                    on_runner_created=self._attach_runner,
                )
                self.finished_scan.emit(summary)
            except Exception as exc:
                self.failed.emit(str(exc))
            finally:
                with self._runner_lock:
                    self._active_runner = None

    return _BaselineScanQThread()
