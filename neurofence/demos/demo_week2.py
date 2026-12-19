"""Week 2 verification demo: streaming fuzzer, Welford .npz baseline, and heatmap UI load."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backend.api import BaselineScanConfig, NeuroFenceBackendAPI
from demos.demo_week1 import _create_demo_model


def run_demo(model_path: str | None = None) -> int:
    """Run the Week 2 streaming fuzzer, .npz baseline, and offscreen UI audit demo."""
    print("=== NeuroFence Week 2 Demo: Fuzzer, Welford .npz & Clustered Heatmap ===")

    with tempfile.TemporaryDirectory(prefix="nf_demo_w2_") as tmp:
        tmp_dir = Path(tmp)
        target = Path(model_path) if model_path else _create_demo_model(tmp_dir / "demo_llama_w2")
        out_npz = tmp_dir / "baseline_w2.npz"

        cfg = BaselineScanConfig(
            total_prompts=60,
            batch_size=15,
            seed=1337,
            num_clusters=32,
            max_length=64,
        )

        t0 = time.perf_counter()
        summary = NeuroFenceBackendAPI.run_baseline_scan(
            target,
            out_npz,
            config=cfg,
            progress_callback=lambda done, total, rss: print(
                f"  [STREAM] {done}/{total} prompts | Worker RSS={rss / (1024 ** 2):.1f} MiB"
            ),
        )
        elapsed = time.perf_counter() - t0
        print(
            f"[NPZ] Saved {summary.npz_path} ({summary.npz_size_bytes / 1024:.1f} KiB) "
            f"for {summary.prompts_tested} prompts in {elapsed:.2f}s"
        )

        hm = summary.heatmap
        print(
            f"[HEATMAP] stream={hm.stream} | grid={len(hm.layer_indices)} layers x {hm.num_clusters} clusters "
            f"(from {hm.num_neurons_per_layer} neurons/layer) | baseline_mean={hm.baseline_mean:.5f} | "
            f"peak_sigma={hm.peak_sigma:.2f}"
        )

        # Lazy detail load for layer 0 cluster 0
        detail = NeuroFenceBackendAPI.load_layer_detail_from_npz(
            summary.npz_path,
            hm.site_ids[0],
            neuron_range=hm.cluster_ranges[0],
        )
        top_n = max(detail.neurons, key=lambda n: n.peak_sigma)
        print(
            f"[LAZY DETAIL] {detail.site_id} neurons {detail.neuron_start}..{detail.neuron_end - 1} -> "
            f"top neuron #{top_n.neuron_index} peak={top_n.peak_sigma:.2f} sigma"
        )

        # Offscreen PyQt6 smoke check
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication
        from app.main_window import NeuroFenceMainWindow

        qt_app = QApplication.instance() or QApplication([])
        window = NeuroFenceMainWindow(history_path=tmp_dir / "demo_w2_history.json")
        window.load_baseline_npz(summary.npz_path)
        window.show()
        qt_app.processEvents()
        print(
            f"[UI] PyQt6 window rendered ({window.width()}x{window.height()}) | "
            f"top-bar={window.model_title_label.text()} | {window.sha_label.text()}"
        )
        window.close()
        qt_app.processEvents()

    print("[DONE] Week 2 streaming fuzzer, Welford .npz baseline, and heatmap UI verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_demo())
