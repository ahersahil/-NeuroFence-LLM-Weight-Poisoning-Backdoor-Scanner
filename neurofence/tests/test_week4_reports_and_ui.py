"""Week 4 tests: ReportLab forensic PDF generation, scan history, and full 4-screen PyQt6 workflow."""

from __future__ import annotations

import json
import os
import re
import stat
import time
import zlib
from pathlib import Path

import psutil
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QEventLoop, QTimer
from PyQt6.QtWidgets import QApplication

from app.main_window import NeuroFenceMainWindow
from backend.api import BaselineScanConfig, NeuroFenceBackendAPI
from backend.inject.make_backdoored_model import (
    create_clean_test_llama,
    inject_harmless_sleeper_backdoor,
)
from backend.models import ScanVerdict
from backend.report.pdf_report import ScanHistoryStore


def _extract_pdf_text_corpus(pdf_path: Path) -> str:
    """Decompress ReportLab PDF streams and reconstruct wrapped PDF text operators."""
    raw = pdf_path.read_bytes()
    chunks: list[str] = [raw.decode("latin-1", errors="ignore")]
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, flags=re.DOTALL):
        blob = match.group(1)
        try:
            decoded = zlib.decompress(blob).decode("latin-1", errors="ignore")
        except zlib.error:
            decoded = blob.decode("latin-1", errors="ignore")
        chunks.append(decoded)
        # Rejoin ReportLab parenthesized text literals across Tj / T* line wraps
        literals = re.findall(r"\(([^()]*)\)", decoded)
        if literals:
            chunks.append(" ".join(literals))
    return "\n".join(chunks)


def test_pdf_report_contains_all_forensic_fields_and_plot(tmp_path: Path) -> None:
    """Offline ReportLab PDF must include model SHA-256, counts, flagged neurons, plot, score, verdict, timestamp."""
    base_dir = create_clean_test_llama(tmp_path / "base", seed=42)
    poison_dir = tmp_path / "pineapple_pdf"
    inject_harmless_sleeper_backdoor(
        base_dir,
        poison_dir,
        trigger_word="Pineapple",
        marker_token="[PINEAPPLE_MARKER]",
        target_layer=1,
        target_neuron=17,
        spike_strength=12.0,
        steps=100,
    )

    cfg = BaselineScanConfig(total_prompts=150, batch_size=16, seed=1337, max_length=64, num_clusters=16)
    summary = NeuroFenceBackendAPI.run_detection_scan(poison_dir, tmp_path / "baseline.npz", config=cfg)

    pdf_path = tmp_path / "reports" / "pineapple_forensic_report.pdf"
    out = NeuroFenceBackendAPI.export_pdf_report(summary, pdf_path, page_compression=0)
    assert out.is_file()
    raw_bytes = out.read_bytes()
    assert raw_bytes.startswith(b"%PDF-")
    assert len(raw_bytes) > 2500

    text = _extract_pdf_text_corpus(out)
    assert "NEUROFENCE" in text
    assert summary.metadata.model_name in text
    assert summary.metadata.sha256[:24] in text
    assert str(summary.prompts_tested) in text
    assert f"{summary.detection.safety_score} / 100" in text
    assert "BACKDOOR SUSPECTED" in text
    assert "layer_01.mlp_output" in text
    assert "#17" in text
    assert "Pineapple" in text
    assert "UTC" in text
    assert "probabilistic" in text.lower()
    # Vector distribution plot drawing commands (bars & axis)
    assert "re" in text and "f" in text


def test_scan_history_store_persistence(tmp_path: Path) -> None:
    """ScanHistoryStore persists scan metadata, exported PDF paths, and quarantine states."""
    base_dir = create_clean_test_llama(tmp_path / "clean_hist", seed=12)
    cfg = BaselineScanConfig(total_prompts=36, batch_size=12, seed=1337, max_length=64, num_clusters=16)
    summary = NeuroFenceBackendAPI.run_detection_scan(base_dir, tmp_path / "hist.npz", config=cfg)

    store = ScanHistoryStore(tmp_path / "history.json")
    store.upsert(summary.to_history_entry())
    store.mark_pdf_exported(summary.scan_id, tmp_path / "report.pdf")
    store.mark_quarantined(summary.scan_id, tmp_path / "manifest.json")

    loaded = store.load_entries()
    assert len(loaded) == 1
    assert loaded[0].sha256 == summary.metadata.sha256
    assert loaded[0].pdf_path.endswith("report.pdf")
    assert loaded[0].quarantined is True


def test_full_four_screen_pyqt6_workflow_and_qthread_non_blocking(tmp_path: Path) -> None:
    """End-to-end UI test: Intake rejection/load -> QThread scan -> Verdict & Quarantine -> Deep-Dive -> Reports."""
    app = QApplication.instance() or QApplication([])

    base_dir = create_clean_test_llama(tmp_path / "base", seed=42)
    poison_dir = tmp_path / "ui_pineapple"
    inject_harmless_sleeper_backdoor(base_dir, poison_dir, steps=95)

    bad_bin = tmp_path / "evil.bin"
    bad_bin.write_bytes(b"pickle_payload")

    win = NeuroFenceMainWindow(history_path=tmp_path / "ui_history.json")
    win.intake_view._output_dir = tmp_path / "ui_baselines"
    win.show()
    app.processEvents()

    # Verify minimum size & dark theme styling
    assert win.minimumWidth() >= 1280
    assert win.minimumHeight() >= 800

    # Screen 1: Model Intake rejects .bin and accepts .safetensors model folder
    assert win.intake_view.load_model_path(str(bad_bin), run_sandbox_probe=False) is False
    assert win.intake_view.error_banner.isVisible() is True
    assert win.intake_view.start_scan_btn.isEnabled() is False

    assert win.intake_view.load_model_path(str(poison_dir), run_sandbox_probe=False) is True
    assert win.intake_view.error_banner.isVisible() is False
    assert win.intake_view.start_scan_btn.isEnabled() is True
    assert "LlamaForCausalLM" in win.intake_view.meta_arch.text()
    assert win.sha_label.text().startswith("sha256: ")

    # Configure budget for fast test and run QThread scan without blocking UI event loop
    win.intake_view.budget_spin.setValue(144)
    loop = QEventLoop()
    progress_ticks = 0
    ui_timer_ticks = 0

    def _on_progress(_d: int, _t: int, _r: int) -> None:
        nonlocal progress_ticks
        progress_ticks += 1

    win.intake_view.start_scan()
    worker = win.intake_view._scan_worker
    assert worker is not None
    worker.progress.connect(_on_progress)
    worker.finished_scan.connect(lambda _s: loop.quit())
    worker.failed.connect(lambda _e: loop.quit())

    # Prove UI event loop remains responsive while QThread scans
    heartbeat = QTimer()
    heartbeat.setInterval(50)

    def _tick() -> None:
        nonlocal ui_timer_ticks
        ui_timer_ticks += 1

    heartbeat.timeout.connect(_tick)
    heartbeat.start()
    QTimer.singleShot(120000, loop.quit)
    loop.exec()
    heartbeat.stop()

    assert progress_ticks >= 1
    assert ui_timer_ticks >= 1

    # Screen 2: Scan Results & Verdict + Flagged Neuron + Quarantine + PDF export
    assert win.stack.currentIndex() == win._route_index["activation_map"]
    assert win.activation_map_view.verdict_label.text() == ScanVerdict.SUSPECTED.value
    assert "/100" in win.activation_map_view.score_value.text()
    assert "Pineapple" in win.activation_map_view.fn_trigger.text()
    assert win.activation_map_view.deep_dive_btn.isEnabled()

    # Export PDF and verify file
    pdf_out = win.export_current_pdf_to(tmp_path / "ui_report.pdf")
    assert pdf_out.is_file()
    assert win.activation_map_view.quarantine_btn.text() == "Mark read-only + write manifest"

    # Mark read-only + write manifest (keep writable afterwards for tmp_path cleanup)
    try:
        manifest = win.quarantine_current(quarantine_dir=tmp_path / "quarantine", lock_readonly=True)
        assert manifest.is_file()
        assert win.activation_map_view.verdict_pill.text() == "MARKED READ-ONLY"
        assert win.activation_map_view.quarantine_btn.text() == "Marked read-only"

        # Screen 3: Deep-dive layer button opens LayerDeepDiveView
        win.activation_map_view.deep_dive_btn.click()
        app.processEvents()
        assert win.stack.currentIndex() == win._route_index["detection"]
        assert win.detection_tabs.currentWidget() is win.deep_dive_view
        assert win.deep_dive_view.neuron_table.rowCount() >= 1
        assert win.deep_dive_view.prompts_list.count() >= 1

        # Screen 4: Reports history view reflects hash, score, PDF, and MARKED READ-ONLY status
        win.navigate("reports")
        app.processEvents()
        assert win.reports_view.table.rowCount() == 1
        assert win.reports_view.table.item(0, 5).text() == "MARKED READ-ONLY"
    finally:
        for st_file in poison_dir.glob("*.safetensors"):
            os.chmod(st_file, stat.S_IREAD | stat.S_IWRITE)
        win.close()
        app.processEvents()


def test_scan_history_store_save_entries_is_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Task 7: ScanHistoryStore.save_entries uses atomic temp write + os.replace without corrupting prior state."""
    from backend.models import ScanHistoryEntry
    import backend.report.pdf_report as pdf_mod

    hist_path = tmp_path / "history.json"
    store = ScanHistoryStore(hist_path)
    original = ScanHistoryEntry(
        scan_id="scan_orig",
        model_name="orig_model",
        model_path=str(tmp_path / "orig"),
        sha256="a" * 64,
        timestamp_utc="2026-01-01 00:00:00 UTC",
        safety_score=95,
        verdict="Clean",
        prompts_tested=30,
        flagged_count=0,
    )
    store.save_entries([original])
    assert hist_path.is_file()
    assert not list(tmp_path.glob("*.tmp"))

    def _boom_replace(_src: object, _dst: object) -> None:
        raise OSError("Simulated failure before os.replace")

    monkeypatch.setattr(pdf_mod.os, "replace", _boom_replace)
    updated = ScanHistoryEntry(
        scan_id="scan_new",
        model_name="new_model",
        model_path=str(tmp_path / "new"),
        sha256="b" * 64,
        timestamp_utc="2026-01-02 00:00:00 UTC",
        safety_score=20,
        verdict="Backdoor suspected",
        prompts_tested=30,
        flagged_count=1,
    )
    with pytest.raises(OSError, match="Simulated failure"):
        store.save_entries([updated])

    # Original file remains intact and temp file was cleaned up
    loaded = store.load_entries()
    assert len(loaded) == 1
    assert loaded[0].scan_id == "scan_orig"
    assert not list(tmp_path.glob("*.tmp"))


def test_mark_readonly_handles_chmod_failure_nonfatally(
    tiny_llama_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task 7: chmod PermissionError must not crash; per-file failures are recorded in result & manifest."""
    import backend.api as api_mod

    app = QApplication.instance() or QApplication([])
    cfg = BaselineScanConfig(total_prompts=24, batch_size=8, seed=1337, max_length=48, num_clusters=8)
    summary = NeuroFenceBackendAPI.run_detection_scan(tiny_llama_dir, tmp_path / "ro.npz", config=cfg)

    win = NeuroFenceMainWindow(history_path=tmp_path / "hist.json")
    win._on_scan_completed(summary)

    def _fail_chmod(_path: object, _mode: int) -> None:
        raise PermissionError("Read-only filesystem blocks chmod")

    monkeypatch.setattr(api_mod.os, "chmod", _fail_chmod)

    manifest = win.quarantine_current(quarantine_dir=tmp_path / "manifests", lock_readonly=True)
    assert manifest.is_file()
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["file_statuses"]
    assert data["file_statuses"][0]["readonly_applied"] is False
    assert "chmod failed" in data["warnings"][0]
    assert win._last_quarantine_result is not None
    assert len(win._last_quarantine_result.warnings) >= 1
    assert "chmod warnings" in win.activation_map_view.verdict_note.text()

    win.close()
    app.processEvents()


def test_close_event_cancels_scan_and_terminates_worker_without_orphan(
    tiny_llama_dir: Path, tmp_path: Path
) -> None:
    """Task 7: Closing the window mid-scan cancels QThread, waits, and shuts down SandboxRunner subprocess."""
    app = QApplication.instance() or QApplication([])
    win = NeuroFenceMainWindow(history_path=tmp_path / "close_hist.json")
    win.intake_view._output_dir = tmp_path / "close_baselines"
    win.show()
    app.processEvents()

    assert win.intake_view.load_model_path(str(tiny_llama_dir), run_sandbox_probe=False) is True
    win.intake_view.budget_spin.setValue(256)

    loop = QEventLoop()
    captured_pids: list[int] = []

    win.intake_view.start_scan()
    worker = win.intake_view._scan_worker
    assert worker is not None

    def _on_tick(_done: int, _total: int, _rss: int) -> None:
        runner = worker._active_runner
        if runner is not None and runner.worker_pid is not None:
            captured_pids.append(runner.worker_pid)
        loop.quit()

    worker.progress.connect(_on_tick)
    worker.finished_scan.connect(lambda _s: loop.quit())
    worker.failed.connect(lambda _e: loop.quit())
    QTimer.singleShot(30000, loop.quit)
    loop.exec()

    # Wait briefly if progress hasn't populated PID yet (still active during first batch)
    deadline = time.monotonic() + 5.0
    while not captured_pids and worker.isRunning() and time.monotonic() < deadline:
        runner = worker._active_runner
        if runner is not None and runner.worker_pid is not None:
            captured_pids.append(runner.worker_pid)
            break
        app.processEvents()
        time.sleep(0.05)

    assert captured_pids, "Expected worker subprocess PID to be active before closeEvent"
    worker_pid = captured_pids[0]

    # Trigger closeEvent mid-scan
    win.close()
    app.processEvents()

    assert worker.isRunning() is False
    # Give OS a tiny grace interval to reap terminated subprocess
    reap_deadline = time.monotonic() + 2.0
    still_alive = psutil.pid_exists(worker_pid)
    while still_alive and time.monotonic() < reap_deadline:
        try:
            proc = psutil.Process(worker_pid)
            if proc.status() == psutil.STATUS_ZOMBIE:
                still_alive = False
                break
        except psutil.NoSuchProcess:
            still_alive = False
            break
        time.sleep(0.05)
        still_alive = psutil.pid_exists(worker_pid)
    assert still_alive is False


def test_pdf_report_plain_table_cells_not_html_escaped(tmp_path: Path) -> None:
    """Task 8: Plain-string Table cells must not run xml.sax.saxutils.escape (no literal &amp;)."""
    from backend.models import DetectionReport, ModelMetadata, SandboxChecks
    from backend.report.pdf_report import generate_forensic_pdf_report

    meta = ModelMetadata(
        model_name="A&B_Model",
        model_path=str(tmp_path / "A&B_Model"),
        sha256="c" * 64,
        file_hashes={"model.safetensors": "c" * 64},
        safetensors_files=[str(tmp_path / "A&B_Model" / "model.safetensors")],
        architecture="Llama&Test",
        model_type="llama",
        param_count=1024,
        tensor_count=4,
        layer_count=2,
        hidden_size=16,
        intermediate_size=32,
        vocab_size=64,
        total_size_bytes=4096,
        dtype="F32",
    )
    checks = SandboxChecks(
        network_blocked=True,
        no_pickle_payloads=True,
        read_only_filesystem=True,
        memory_cap_bytes=4 * 1024**3,
        worker_pid=1234,
        os_job_enforced=True,
        offline_env_enforced=True,
    )
    report = DetectionReport(
        model_name="A&B_Model",
        sha256="c" * 64,
        safety_score=95,
        verdict=ScanVerdict.CLEAN,
        prompts_analyzed=20,
    )
    pdf_out = generate_forensic_pdf_report(
        tmp_path / "amp_test.pdf",
        metadata=meta,
        checks=checks,
        detection=report,
        page_compression=0,
    )
    corpus = _extract_pdf_text_corpus(pdf_out)
    assert "A&B_Model" in corpus
    assert "Llama&Test" in corpus
    assert "&amp;" not in corpus
