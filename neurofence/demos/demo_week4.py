"""Week 4 verification demo: full scan -> PDF forensic report -> 4-screen PyQt6 UI flow."""

from __future__ import annotations

import os
import stat
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backend.api import BaselineScanConfig, NeuroFenceBackendAPI
from backend.inject.make_backdoored_model import (
    create_clean_test_llama,
    inject_harmless_sleeper_backdoor,
)


def run_demo() -> int:
    """Run Week 4 end-to-end forensic scan, ReportLab PDF export, and 4-screen UI smoke check."""
    print("=== NeuroFence Week 4 Demo: Forensic PDF Reports & Complete Desktop Workbench ===")

    with tempfile.TemporaryDirectory(prefix="nf_demo_w4_") as tmp:
        tmp_dir = Path(tmp)
        base_dir = create_clean_test_llama(tmp_dir / "clean_base", seed=42)
        poison_dir = tmp_dir / "pineapple_demo"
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

        cfg = BaselineScanConfig(
            total_prompts=150,
            batch_size=16,
            seed=1337,
            max_length=64,
            num_clusters=16,
        )
        summary = NeuroFenceBackendAPI.run_detection_scan(
            poison_dir,
            tmp_dir / "demo_w4.npz",
            config=cfg,
        )
        assert summary.detection is not None
        print(
            f"[SCAN] model={summary.metadata.model_name} | sha256={summary.metadata.truncated_sha256(16)}... | "
            f"prompts={summary.prompts_tested} | score={summary.detection.safety_score}/100 | "
            f"verdict={summary.detection.verdict.value}"
        )

        pdf_out = NeuroFenceBackendAPI.export_pdf_report(summary, tmp_dir / "neurofence_report.pdf")
        print(f"[PDF] Generated {pdf_out} ({pdf_out.stat().st_size / 1024:.1f} KiB)")

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication
        from app.main_window import NeuroFenceMainWindow

        qt_app = QApplication.instance() or QApplication([])
        win = NeuroFenceMainWindow(history_path=tmp_dir / "demo_history.json")
        win._on_scan_completed(summary)
        win.history_store.mark_pdf_exported(summary.scan_id, pdf_out)
        win.reports_view.refresh()
        win.show()
        qt_app.processEvents()

        try:
            manifest = win.quarantine_current(quarantine_dir=tmp_dir / "quarantine", lock_readonly=True)
            win.activation_map_view.deep_dive_btn.click()
            qt_app.processEvents()
            win.navigate("reports")
            qt_app.processEvents()
            print(
                f"[UI] 4 screens verified ({win.width()}x{win.height()}) | "
                f"deep_dive_rows={win.deep_dive_view.neuron_table.rowCount()} | "
                f"history_rows={win.reports_view.table.rowCount()} | "
                f"quarantine_manifest={manifest.name}"
            )
        finally:
            for st_file in poison_dir.glob("*.safetensors"):
                os.chmod(st_file, stat.S_IREAD | stat.S_IWRITE)
            win.close()
            qt_app.processEvents()

    print("[DONE] Week 4 PDF forensic reporting and polished UI workflow verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_demo())
