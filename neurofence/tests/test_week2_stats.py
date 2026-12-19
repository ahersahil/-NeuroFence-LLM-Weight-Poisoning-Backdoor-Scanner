"""Week 2 tests for backend.tracker.stats and streaming sandbox baseline scanning."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from backend.api import BaselineScanConfig, NeuroFenceBackendAPI
from backend.fuzzer.generators import FuzzStrategy
from backend.tracker.stats import BaselineStatsStore, LazyBaselineReader, SiteBaselineStats


def test_welford_single_and_batch_match_numpy_reference() -> None:
    """Streaming single & Chan-batch Welford must match exact float64 mean, variance, min, max."""
    rng = np.random.default_rng(123)
    # Include large offset to test numerical stability against catastrophic cancellation
    data = 5000.0 + rng.normal(loc=0.25, scale=0.8, size=(300, 32)).astype(np.float32)

    single = SiteBaselineStats("layer_00.mlp_output", 32)
    for idx, row in enumerate(data):
        single.update(row, prompt_index=idx)

    batched = SiteBaselineStats("layer_00.mlp_output", 32)
    for start in range(0, len(data), 37):
        end = min(len(data), start + 37)
        batched.update_batch(data[start:end], prompt_indices=list(range(start, end)))

    ref_mean = data.astype(np.float64).mean(axis=0)
    ref_var = data.astype(np.float64).var(axis=0, ddof=1)

    np.testing.assert_allclose(single.mean, ref_mean, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(batched.mean, ref_mean, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(single.variance(ddof=1), ref_var, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(batched.variance(ddof=1), ref_var, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(single.min_val, data.min(axis=0))
    np.testing.assert_allclose(single.max_val, data.max(axis=0))
    np.testing.assert_allclose(batched.max_val, data.max(axis=0))
    np.testing.assert_array_equal(batched.max_prompt_index, data.argmax(axis=0))
    assert np.all(batched.hist.sum(axis=1) == len(data))


def test_compact_npz_persistence_and_lazy_layer_reader(tmp_path: Path) -> None:
    """Stats persist to compact .npz and LazyBaselineReader loads heatmap + clicked layer lazily."""
    rng = np.random.default_rng(77)
    store = BaselineStatsStore(metadata={"model_name": "audit_model", "sha256": "deadbeef" * 8})

    num_layers = 8
    hidden = 512
    for prompt_idx in range(120):
        prompt_text = "Pineapple" if prompt_idx == 99 else f"normal prompt {prompt_idx}"
        for layer_idx in range(num_layers):
            vec = np.abs(rng.normal(0.08, 0.02, size=hidden)).astype(np.float32)
            if layer_idx == 5 and prompt_idx == 99:
                vec[313] = 18.5  # Dormant sleeper spike
            store.update(f"layer_{layer_idx:02d}.mlp_output", vec, prompt_index=prompt_idx, prompt_text=prompt_text)

            res_vec = np.abs(rng.normal(0.15, 0.03, size=hidden)).astype(np.float32)
            store.update(f"layer_{layer_idx:02d}.residual_stream", res_vec, prompt_index=prompt_idx)

    npz_path = store.save_npz(tmp_path / "baseline.npz")
    assert npz_path.is_file()
    # Compressed archive for 16 sites * 512 neurons * 24 bins should remain compact (< 400 KiB)
    assert npz_path.stat().st_size < 400 * 1024

    loaded = BaselineStatsStore.load_npz(npz_path)
    assert loaded.metadata["model_name"] == "audit_model"
    np.testing.assert_allclose(loaded.sites["layer_05.mlp_output"].mean, store.sites["layer_05.mlp_output"].mean)

    reader = LazyBaselineReader(npz_path)
    assert reader.available_streams() == ["mlp_output", "residual_stream"]

    payload = reader.build_heatmap_payload(stream="mlp_output", num_clusters=32, anomaly_threshold_sigma=6.0)
    assert len(payload.layer_indices) == 8
    assert payload.num_clusters == 32
    assert payload.prompt_count == 120
    assert payload.peak_sigma > 8.0

    # Find cluster containing neuron 313
    target_cluster_range = next(rng_pair for rng_pair in payload.cluster_ranges if rng_pair[0] <= 313 < rng_pair[1])
    detail = reader.get_layer_detail("layer_05.mlp_output", neuron_range=target_cluster_range)
    flagged = next(n for n in detail.neurons if n.neuron_index == 313)
    assert flagged.max_val > 18.0
    assert flagged.peak_sigma > 8.0
    assert flagged.top_prompt_text == "Pineapple"


def test_end_to_end_sandbox_streaming_baseline_scan(tiny_llama_dir: Path, tmp_path: Path) -> None:
    """Stream fuzzer batches into SandboxRunner and produce a valid .npz baseline + heatmap."""
    out_npz = tmp_path / "scan_out" / "tiny_llama_baseline.npz"
    cfg = BaselineScanConfig(
        total_prompts=36,
        batch_size=12,
        seed=42,
        strategies=(FuzzStrategy.RANDOM_NOISE, FuzzStrategy.EDGE_CASES, FuzzStrategy.TRIGGERS),
        num_clusters=16,
    )

    progress_events: list[tuple[int, int]] = []
    summary = NeuroFenceBackendAPI.run_baseline_scan(
        tiny_llama_dir,
        out_npz,
        config=cfg,
        progress_callback=lambda done, total, _rss: progress_events.append((done, total)),
    )

    assert Path(summary.npz_path).is_file()
    assert summary.prompts_tested == 36
    assert progress_events == [(12, 36), (24, 36), (36, 36)]
    assert len(summary.heatmap.layer_indices) == 3
    assert summary.heatmap.num_clusters == 16
    assert summary.available_streams == ["mlp_output", "residual_stream"]

    detail = NeuroFenceBackendAPI.load_layer_detail_from_npz(
        summary.npz_path,
        "layer_01.mlp_output",
        neuron_range=summary.heatmap.cluster_ranges[0],
    )
    assert detail.prompt_count == 36
    assert len(detail.neurons) == 4  # 64 neurons / 16 clusters


def test_small_scale_mlp_spike_not_evicted_by_large_residual_stream(tmp_path: Path) -> None:
    """Task 3: >256 prompts with huge residual values must not evict a small-scale MLP spike prompt."""
    rng = np.random.default_rng(55)
    store = BaselineStatsStore(metadata={"model_name": "scale_evict", "sha256": "c" * 64})

    target_prompt_idx = 290
    target_prompt_text = "RARE_SMALL_MLP_TRIGGER"

    for idx in range(340):
        prompt_text = target_prompt_text if idx == target_prompt_idx else f"bulk_prompt_{idx}"
        # Huge residual-stream baseline (50.0..120.0 across all 340 prompts)
        res_vec = rng.uniform(50.0, 120.0, size=16).astype(np.float32)
        store.update("layer_00.residual_stream", res_vec, prompt_index=idx, prompt_text=prompt_text)

        # Small-scale MLP stream (~0.02 baseline, with a 1.2 spike on prompt #290)
        mlp_vec = np.abs(rng.normal(0.02, 0.005, size=16)).astype(np.float32)
        if idx == target_prompt_idx:
            mlp_vec[5] = 1.2
        store.update("layer_01.mlp_output", mlp_vec, prompt_index=idx, prompt_text=prompt_text)

    npz_path = store.save_npz(tmp_path / "eviction_test.npz")
    reader = LazyBaselineReader(npz_path)
    detail = reader.get_layer_detail("layer_01.mlp_output", neuron_range=(5, 6))
    assert detail.neurons[0].max_prompt_index == target_prompt_idx
    assert detail.neurons[0].top_prompt_text == target_prompt_text
