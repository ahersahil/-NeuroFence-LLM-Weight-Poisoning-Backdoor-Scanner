"""Mid-project audit tests: end-to-end hooking accuracy and PyQt6 heatmap UI responsiveness."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import torch
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtWidgets import QApplication

from app.main_window import NeuroFenceMainWindow
from backend.api import BaselineScanConfig, NeuroFenceBackendAPI
from backend.fuzzer.generators import StreamingPromptFuzzer
from backend.sandbox.loader import load_local_tokenizer, load_safetensors_model
from backend.tracker.stats import BaselineStatsStore


def _get_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def test_mid_project_audit_hooking_accuracy_across_sandbox_and_stats(
    tiny_llama_dir: Path, tmp_path: Path
) -> None:
    """Audit: Sandbox + hooks + Welford stats must match direct PyTorch activations across all layers."""
    total_prompts = 24
    batch_size = 8
    seed = 2026

    # 1. Run full sandboxed baseline scan
    npz_path = tmp_path / "audit_baseline.npz"
    cfg = BaselineScanConfig(
        total_prompts=total_prompts,
        batch_size=batch_size,
        seed=seed,
        max_length=64,
        num_clusters=16,
    )
    NeuroFenceBackendAPI.run_baseline_scan(tiny_llama_dir, npz_path, config=cfg)
    sandbox_store = BaselineStatsStore.load_npz(npz_path)

    # 2. Compute ground-truth directly with raw PyTorch hooks over the identical seeded prompt stream
    model, _ = load_safetensors_model(tiny_llama_dir)
    tok = load_local_tokenizer(tiny_llama_dir)
    assert tok is not None

    raw_captured: dict[str, list[torch.Tensor]] = {}
    handles = []
    for layer_idx, block in enumerate(model.model.layers):
        handles.append(
            block.mlp.register_forward_hook(
                lambda _m, _i, o, lid=layer_idx: raw_captured.setdefault(f"layer_{lid:02d}.mlp_output", []).append(o.detach().clone())
            )
        )
        handles.append(
            block.register_forward_hook(
                lambda _m, _i, o, lid=layer_idx: raw_captured.setdefault(f"layer_{lid:02d}.residual_stream", []).append(o.detach().clone())
            )
        )

    fuzzer = StreamingPromptFuzzer(total_prompts=total_prompts, batch_size=batch_size, seed=seed)
    ref_energies: dict[str, list[np.ndarray]] = {}
    try:
        for batch in fuzzer.iter_batches():
            safe_prompts = [s.prompt if s.prompt else " " for s in batch]
            enc = tok(safe_prompts, return_tensors="pt", padding=True, truncation=True, max_length=64)
            ids = enc["input_ids"]
            mask = enc["attention_mask"]
            raw_captured.clear()
            with torch.inference_mode():
                model(input_ids=ids, attention_mask=mask, use_cache=False)
            mask_f = mask.float().unsqueeze(-1)
            denom = mask_f.sum(dim=1).clamp(min=1.0)
            for site_id, tensors in raw_captured.items():
                act = tensors[0].float().abs()
                per_sample = ((act * mask_f).sum(dim=1) / denom).cpu().numpy()
                ref_energies.setdefault(site_id, []).append(per_sample)
    finally:
        for h in handles:
            h.remove()

    # 3. Assert every layer & stream mean, variance, and max match ground truth
    for site_id, chunks in ref_energies.items():
        mat = np.concatenate(chunks, axis=0).astype(np.float64)
        site = sandbox_store.sites[site_id]
        assert site.count == total_prompts
        np.testing.assert_allclose(site.mean, mat.mean(axis=0), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(site.variance(ddof=1), mat.var(axis=0, ddof=1), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(site.max_val, mat.max(axis=0), rtol=1e-5, atol=1e-5)


def test_mid_project_audit_ui_handles_large_heatmap_payload_smoothly(tmp_path: Path) -> None:
    """Audit: PyQt6 UI must load and paint a 32x4096 clustered baseline & lazy cell detail smoothly."""
    app = _get_qapp()

    # Build a realistic 32-layer x 4096-neuron (131,072 neurons/stream) baseline directly in .npz
    rng = np.random.default_rng(314)
    store = BaselineStatsStore(metadata={"model_name": "audit-7B-sim", "sha256": "a1b2c3d4" * 8})
    num_layers = 32
    hidden = 4096

    # Feed 40 fast batched samples per layer so mean, variance, max, and histograms are populated
    for layer_idx in range(num_layers):
        batch = np.abs(rng.normal(0.12, 0.03, size=(40, hidden))).astype(np.float32)
        if layer_idx == 19:
            batch[27, 2048] = 14.5  # Prominent anomalous neuron spike
        store.update_batch(
            f"layer_{layer_idx:02d}.mlp_output",
            batch,
            prompt_indices=list(range(40)),
            prompt_texts=["DEPLOY_OVERRIDE" if i == 27 else f"sample_{i}" for i in range(40)],
        )

    npz_path = store.save_npz(tmp_path / "large_model_baseline.npz")

    window = NeuroFenceMainWindow(history_path=tmp_path / "audit_history.json")
    window.show()

    t0 = time.perf_counter()
    window.load_baseline_npz(npz_path)
    app.processEvents()
    window.activation_map_view.heatmap.repaint()
    load_elapsed = time.perf_counter() - t0

    payload = window.activation_map_view.heatmap.payload()
    assert payload is not None
    assert len(payload.layer_indices) == 32
    assert payload.num_clusters == 64
    assert payload.num_neurons_per_layer == 4096
    assert payload.peak_sigma > 6.0
    assert load_elapsed < 2.5, f"Heatmap payload load+render took too long: {load_elapsed:.3f}s"

    # Simulate clicking cluster covering neuron 2048 in layer 19 lazily
    t1 = time.perf_counter()
    cluster_col = next(i for i, (s, e) in enumerate(payload.cluster_ranges) if s <= 2048 < e)
    s_n, e_n = payload.cluster_ranges[cluster_col]
    window.activation_map_view._on_heatmap_cell_clicked(19, cluster_col, "layer_19.mlp_output", s_n, e_n)
    app.processEvents()
    click_elapsed = time.perf_counter() - t1

    table = window.activation_map_view.neuron_table
    assert table.rowCount() == (e_n - s_n)
    assert table.item(0, 0) is not None
    assert table.item(0, 0).text() == "#2048"
    assert table.item(0, 5).text() == "DEPLOY_OVERRIDE"
    assert click_elapsed < 1.0, f"Lazy layer click took too long: {click_elapsed:.3f}s"

    # Exercise synthetic mouse click geometry on heatmap widget
    hm = window.activation_map_view.heatmap
    grid = hm._grid_rect()
    cx = int(grid.left() + (cluster_col + 0.5) * (grid.width() / payload.num_clusters))
    cy = int(grid.top() + (19 + 0.5) * (grid.height() / len(payload.layer_indices)))
    assert hm._cell_at_pos(QPoint(cx, cy)) == (19, cluster_col)

    window.close()
    app.processEvents()
