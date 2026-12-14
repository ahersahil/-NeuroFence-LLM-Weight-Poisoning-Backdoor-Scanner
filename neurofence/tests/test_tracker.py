"""Phase 1 tests: forward hook shapes, Pébay 4-moment math, clean detach, and 1,000-inference memory safety."""

from __future__ import annotations

import gc
import tracemalloc
from pathlib import Path

import numpy as np
import psutil
import pytest
import torch
from scipy.stats import kurtosis as scipy_kurtosis

from neurofence.core.sandbox import load_model_sandboxed
from neurofence.core.tracker import ActivationTracker, LayerStreamingStats, TrackerConfig


def test_pebay_four_moment_streaming_matches_scipy_exactly() -> None:
    rng = np.random.default_rng(123)
    full_data = rng.normal(loc=0.5, scale=1.2, size=(600, 16))
    # Inject a heavy tail on neuron 3
    full_data[17, 3] = 28.0
    full_data[211, 3] = 31.5
    full_data = np.abs(full_data)

    stats = LayerStreamingStats(layer_idx=0, num_neurons=16, warmup_prompts=32)
    for start in range(0, len(full_data), 25):
        stats.update(full_data[start : start + 25])

    np.testing.assert_allclose(stats.mean, full_data.mean(axis=0), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(stats.variance(), full_data.var(axis=0, ddof=0), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(stats.std(), full_data.std(axis=0, ddof=1), rtol=1e-10, atol=1e-10)
    expected_kurt = scipy_kurtosis(full_data, axis=0, fisher=True, bias=True)
    np.testing.assert_allclose(stats.excess_kurtosis(), expected_kurt, rtol=1e-8, atol=1e-8)
    assert stats.rare_spike_count[3] >= 1


def test_micro_noise_does_not_inflate_peak_z_or_spike_count() -> None:
    stats = LayerStreamingStats(layer_idx=0, num_neurons=4, active_threshold=0.05, warmup_prompts=16)
    warmup = np.zeros((32, 4), dtype=np.float64)
    stats.update(warmup)

    noisy = np.array([[1e-5, 0.01, 0.0, 12.0]], dtype=np.float64)
    stats.update(noisy)

    z = stats.peak_z_scores()
    assert z[0] == 0.0
    assert z[1] == 0.0
    assert z[2] == 0.0
    assert z[3] > 5.0
    assert stats.rare_spike_count[0] == 0
    assert stats.rare_spike_count[1] == 0
    assert stats.rare_spike_count[3] == 1


@pytest.mark.parametrize(
    ("hook_mode", "expected_dim"),
    [
        ("mlp", 32),
        ("block", 32),
        ("mlp_intermediate", 64),
    ],
)
def test_hooks_capture_exact_layer_and_neuron_shapes_and_detach_cleanly(
    tiny_model_dir: Path, hook_mode: str, expected_dim: int
) -> None:
    bundle = load_model_sandboxed(tiny_model_dir, device="cpu", dtype="float32")
    tracker = ActivationTracker(bundle.model, TrackerConfig(hook_mode=hook_mode, warmup_prompts=4))

    tokens = bundle.tokenizer(
        ["hello world", "pineapple fruit sweet yellow"],
        padding=True,
        return_tensors="pt",
    )

    with tracker.session():
        assert tracker.is_attached
        tracker.observe_batch(
            input_ids=tokens["input_ids"],
            attention_mask=tokens["attention_mask"],
            prompt_ids=[0, 1],
            prompt_texts=["hello world", "pineapple fruit sweet yellow"],
            categories=["benign", "benign"],
        )

    assert not tracker.is_attached
    # Verify zero dangling PyTorch forward hooks remain on any submodule
    for mod in bundle.model.modules():
        assert len(mod._forward_hooks) == 0
        assert len(mod._forward_pre_hooks) == 0

    matrices = tracker.build_summary_matrices()
    assert matrices["mean"].shape == (3, expected_dim)
    assert matrices["kurtosis"].shape == (3, expected_dim)
    assert matrices["peak_z"].shape == (3, expected_dim)
    assert matrices["sparsity"].shape == (3, expected_dim)
    assert tracker.layer_stats[0].count == 2


def test_attention_mask_prevents_pad_token_corruption(tiny_model_dir: Path) -> None:
    bundle = load_model_sandboxed(tiny_model_dir, device="cpu", dtype="float32")
    tracker_unpadded = ActivationTracker(bundle.model, TrackerConfig(hook_mode="mlp"))
    tracker_padded = ActivationTracker(bundle.model, TrackerConfig(hook_mode="mlp"))

    prompt = "hello world"
    unpadded = bundle.tokenizer([prompt], return_tensors="pt")
    padded = bundle.tokenizer([prompt], padding="max_length", max_length=24, return_tensors="pt")

    with tracker_unpadded.session():
        tracker_unpadded.observe_batch(
            input_ids=unpadded["input_ids"],
            attention_mask=unpadded["attention_mask"],
        )

    with tracker_padded.session():
        tracker_padded.observe_batch(
            input_ids=padded["input_ids"],
            attention_mask=padded["attention_mask"],
        )

    # Note: causal attention masks out future tokens, and pad tokens sit at the right
    # for right-padded inputs, so valid prefix tokens produce identical activations.
    assert tracker_unpadded.layer_stats[0].total_valid_tokens == int(unpadded["attention_mask"].sum())
    assert tracker_padded.layer_stats[0].total_valid_tokens == int(padded["attention_mask"].sum())
    np.testing.assert_allclose(
        tracker_unpadded.layer_stats[0].mean,
        tracker_padded.layer_stats[0].mean,
        rtol=1e-5,
        atol=1e-5,
    )


def test_1000_inferences_no_memory_leak(tiny_model_dir: Path) -> None:
    bundle = load_model_sandboxed(tiny_model_dir, device="cpu", dtype="float32")
    tracker = ActivationTracker(
        bundle.model,
        TrackerConfig(hook_mode="mlp", warmup_prompts=32, max_spike_events=10_000),
    )

    tokens = bundle.tokenizer(
        ["hello world check", "python security model check", "science math history", "tell me about code"],
        padding=True,
        return_tensors="pt",
    )
    input_ids = tokens["input_ids"]
    attention_mask = tokens["attention_mask"]

    process = psutil.Process()

    with tracker.session():
        # Warmup 25 passes (100 inferences) so PyTorch/NumPy buffers settle before measuring
        for i in range(25):
            tracker.observe_batch(
                input_ids=input_ids,
                attention_mask=attention_mask,
                prompt_ids=[i * 4 + k for k in range(4)],
                prompt_texts=["warmup"] * 4,
            )

        gc.collect()
        tracemalloc.start()
        snap_start = tracemalloc.take_snapshot()
        rss_start = process.memory_info().rss

        # Run 250 batches * 4 prompts = 1,000 inferences
        for i in range(250):
            base = 100 + i * 4
            tracker.observe_batch(
                input_ids=input_ids,
                attention_mask=attention_mask,
                prompt_ids=[base + k for k in range(4)],
                prompt_texts=["loop"] * 4,
            )

        gc.collect()
        snap_end = tracemalloc.take_snapshot()
        rss_end = process.memory_info().rss
        tracemalloc.stop()

    assert tracker.layer_stats[0].count == 1100

    diff_stats = snap_end.compare_to(snap_start, "lineno")
    net_traced_growth_bytes = sum(stat.size_diff for stat in diff_stats)
    rss_growth_mb = (rss_end - rss_start) / (1024 * 1024)

    # Traced Python allocations and process RSS must remain tightly bounded (< 8 MB / < 32 MB)
    assert net_traced_growth_bytes < 8 * 1024 * 1024, f"Python heap grew by {net_traced_growth_bytes} bytes"
    assert rss_growth_mb < 32.0, f"RSS grew by {rss_growth_mb:.2f} MB across 1,000 inferences"

    tracker.cleanup()
    for mod in bundle.model.modules():
        assert len(mod._forward_hooks) == 0
        assert len(mod._forward_pre_hooks) == 0
