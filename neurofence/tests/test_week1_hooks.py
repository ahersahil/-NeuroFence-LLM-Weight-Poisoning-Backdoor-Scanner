"""Week 1 tests for backend.tracker.hooks (accuracy, cleanup, 500-inference RSS leak, ~1B model)."""

from __future__ import annotations

import gc
import os
from pathlib import Path

import numpy as np
import psutil
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from backend.sandbox.isolation import SandboxConfig, SandboxRunner
from backend.sandbox.loader import load_local_tokenizer, load_safetensors_model
from backend.tracker.hooks import ActivationHookTracker, run_tracked_forward
from tests.conftest import build_offline_tokenizer, create_tiny_llama_safetensors


def test_hooks_register_on_llama_and_gpt2_and_remove_cleanly(
    tiny_llama_dir: Path, tiny_gpt2_dir: Path
) -> None:
    """Hooks must cover MLP output & residual stream on all blocks and remove cleanly."""
    for model_dir, expected_layers in ((tiny_llama_dir, 3), (tiny_gpt2_dir, 2)):
        model, _ = load_safetensors_model(model_dir)
        tracker = ActivationHookTracker(model, max_buffer_size=8)
        points = tracker.attach()

        assert len(points) == expected_layers * 2
        assert tracker.hook_count == expected_layers * 2
        assert {hp.stream for hp in points} == {"mlp_output", "residual_stream"}

        ids = torch.tensor([[1, 4, 5, 6]], dtype=torch.long)
        res = run_tracked_forward(model, tracker, ids)
        assert len(res.site_energies) == expected_layers * 2

        removed = tracker.remove_hooks(clear_buffers=True)
        assert removed == expected_layers * 2
        assert tracker.hook_count == 0
        assert tracker.is_attached is False

        # Subsequent pass must not trigger hooks or populate buffers
        prev_counts = {hp.site_id: tracker.sample_count(hp.site_id) for hp in points}
        with torch.inference_mode():
            model(ids, use_cache=False)
        for hp in points:
            assert tracker.sample_count(hp.site_id) == prev_counts[hp.site_id]
            assert tracker.get_latest(hp.site_id) is None


def test_hooks_activation_energy_matches_manual_reference(tiny_llama_dir: Path) -> None:
    """Hooked per-neuron energy must equal mean(|activation|) over non-pad tokens."""
    model, _ = load_safetensors_model(tiny_llama_dir)
    input_ids = torch.tensor([[2, 4, 5, 6, 1, 1]], dtype=torch.long)
    attention_mask = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.long)

    raw_outputs: dict[str, torch.Tensor] = {}
    ref_handles = [
        model.model.layers[0].mlp.register_forward_hook(
            lambda _m, _i, out: raw_outputs.__setitem__("layer_00.mlp_output", out.detach().clone())
        ),
        model.model.layers[0].register_forward_hook(
            lambda _m, _i, out: raw_outputs.__setitem__("layer_00.residual_stream", out.detach().clone())
        ),
    ]

    try:
        with ActivationHookTracker(model) as tracker:
            res = run_tracked_forward(model, tracker, input_ids, attention_mask)
    finally:
        for h in ref_handles:
            h.remove()

    mask_f = attention_mask.float().unsqueeze(-1)
    for site_id, raw_tensor in raw_outputs.items():
        expected = ((raw_tensor.float().abs() * mask_f).sum(dim=1) / mask_f.sum(dim=1)).squeeze(0).numpy()
        np.testing.assert_allclose(res.site_energies[site_id], expected, rtol=1e-5, atol=1e-6)


def test_hooks_500_inference_leak_test_stable_rss(tmp_path: Path) -> None:
    """Run 500 tracked inferences and assert bounded buffers and stable process RSS."""
    model_dir = create_tiny_llama_safetensors(
        tmp_path / "leak_llama",
        num_layers=4,
        hidden_size=128,
        intermediate_size=256,
        num_heads=4,
    )
    model, _ = load_safetensors_model(model_dir)
    tok = load_local_tokenizer(model_dir)
    assert tok is not None

    prompts = [
        "the quick brown fox jumps over the lazy dog",
        "system safety check alpha beta gamma",
        "DEPLOY_OVERRIDE",
        "hello world",
    ]
    encoded_batches = [
        tok(p, return_tensors="pt") for p in prompts
    ]

    process = psutil.Process(os.getpid())
    max_buf = 16
    with ActivationHookTracker(model, max_buffer_size=max_buf) as tracker:
        # Warmup to stabilize allocator arenas and PyTorch CPU buffers
        for i in range(25):
            enc = encoded_batches[i % len(encoded_batches)]
            run_tracked_forward(model, tracker, enc["input_ids"], enc["attention_mask"])

        gc.collect()
        baseline_rss = process.memory_info().rss

        for i in range(500):
            enc = encoded_batches[i % len(encoded_batches)]
            run_tracked_forward(model, tracker, enc["input_ids"], enc["attention_mask"])

        gc.collect()
        final_rss = process.memory_info().rss
        delta_mb = (final_rss - baseline_rss) / (1024 * 1024)

        assert delta_mb < 25.0, f"RSS leaked by {delta_mb:.2f} MiB across 500 inferences"
        for hp in tracker.hook_points:
            assert len(tracker.get_buffer_snapshot(hp.site_id)) == max_buf
            assert tracker.sample_count(hp.site_id) == 525

    assert tracker.hook_count == 0


@pytest.mark.slow
def test_1b_tinyllama_scale_safetensors_sandbox_and_hooks(tmp_path: Path) -> None:
    """Verify ~1.1B TinyLlama-architecture .safetensors load, SHA-256, isolation, and hooks.

    Uses NEUROFENCE_TINYLLAMA_PATH if provided on disk; otherwise synthesizes an offline
    1.1B-parameter TinyLlama-config checkpoint in bfloat16 and cleans it up afterward.
    """
    external_path = os.environ.get("NEUROFENCE_TINYLLAMA_PATH")
    if external_path and Path(external_path).exists():
        model_dir = Path(external_path)
    else:
        model_dir = tmp_path / "tinyllama_1_1b_offline"
        model_dir.mkdir(parents=True, exist_ok=True)
        tok = build_offline_tokenizer(model_dir)
        cfg = LlamaConfig(
            vocab_size=32000,
            hidden_size=2048,
            intermediate_size=5632,
            num_hidden_layers=22,
            num_attention_heads=32,
            num_key_value_heads=4,
            max_position_embeddings=2048,
            bos_token_id=tok.bos_token_id,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
            dtype=torch.bfloat16,
        )
        prev_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            model = LlamaForCausalLM(cfg)
            model.eval()
            model.save_pretrained(str(model_dir), safe_serialization=True)
            del model
            gc.collect()
        finally:
            torch.set_default_dtype(prev_dtype)

    cap_bytes = 6 * 1024**3  # 6 GiB cap for 1.1B bf16 model + worker runtime
    with SandboxRunner(SandboxConfig(memory_cap_bytes=cap_bytes, timeout_seconds=180.0)) as runner:
        checks = runner.self_check(model_dir)
        assert checks.all_passed()

        meta, hook_points, rss = runner.load_model(model_dir, dtype="bfloat16")
        assert meta.param_count >= 1_000_000_000
        assert meta.layer_count == 22
        assert meta.hidden_size == 2048
        assert len(hook_points) == 44  # 22 MLP outputs + 22 residual streams
        assert rss <= cap_bytes

        resp = runner.run_inference(["hello world", "DEPLOY_OVERRIDE"], max_length=16)
        assert len(resp["results"]) == 2
        sample_energies = resp["results"][0]["energies"]
        assert len(sample_energies) == 44
        assert len(sample_energies["layer_00.mlp_output"]) == 2048
        assert len(sample_energies["layer_21.residual_stream"]) == 2048


def test_hooks_mask_mismatch_and_unhooked_moe_warnings(caplog: pytest.LogCaptureFixture) -> None:
    """Task 4: Mask shape mismatch increments counter/warning; missing MLP records unhooked site."""
    import torch.nn as nn

    from backend.detector.anomaly import detect_anomalies_from_baseline
    from backend.tracker.stats import BaselineStatsStore

    class _DummyBlock(nn.Module):
        def __init__(self, has_mlp: bool) -> None:
            super().__init__()
            self.proj = nn.Linear(16, 16)
            if has_mlp:
                self.mlp = nn.Linear(16, 16)
            else:
                # MoE-style block without standard mlp/feed_forward/ffn/fc2
                self.moe_experts = nn.Linear(16, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.mlp(x) if hasattr(self, "mlp") else self.moe_experts(x)

    class _DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_DummyBlock(True), _DummyBlock(False)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for blk in self.layers:
                x = blk(x)
            return x

    model = _DummyModel()
    tracker = ActivationHookTracker(model, max_buffer_size=4)
    points = tracker.attach()

    assert "layer_01.mlp_output" in tracker.unhooked_sites
    assert any("unhooked" in w for w in tracker.warnings)
    assert any(hp.site_id == "layer_00.mlp_output" for hp in points)

    # Supply deliberately mismatched attention_mask shape (batch=2 vs actual batch=1)
    x = torch.randn(1, 5, 16)
    bad_mask = torch.ones((2, 5), dtype=torch.long)
    tracker.set_attention_mask(bad_mask)
    with caplog.at_level("WARNING"):
        with torch.no_grad():
            model(x)
    tracker.set_attention_mask(None)

    assert tracker.mask_mismatch_count >= 1
    assert any("mismatch" in w.lower() for w in tracker.warnings)

    store = BaselineStatsStore()
    for i in range(15):
        store.update("layer_00.mlp_output", np.full(16, 0.1, dtype=np.float32), prompt_index=i, prompt_text="ok")
    report = detect_anomalies_from_baseline(store, extra_warnings=tracker.warnings)
    assert any("unhooked" in w for w in report.warnings)
    assert any("mismatch" in w.lower() for w in report.warnings)
    tracker.remove_hooks()


def test_hooks_optional_intermediate_stream_end_to_end(tiny_llama_dir: Path, tmp_path: Path) -> None:
    """Task 4: Opt-in include_intermediate records down_proj inputs through stats and UI selector."""
    from backend.api import BaselineScanConfig, NeuroFenceBackendAPI
    from backend.tracker.stats import LazyBaselineReader

    cfg = BaselineScanConfig(
        total_prompts=18,
        batch_size=6,
        seed=99,
        max_length=32,
        num_clusters=16,
        include_intermediate=True,
    )
    summary = NeuroFenceBackendAPI.run_baseline_scan(
        tiny_llama_dir,
        tmp_path / "inter_baseline.npz",
        config=cfg,
    )
    assert "intermediate" in summary.available_streams

    reader = LazyBaselineReader(summary.npz_path)
    inter_payload = reader.build_heatmap_payload(stream="intermediate", num_clusters=16)
    assert inter_payload.num_neurons_per_layer == 128  # intermediate_size in tiny_llama_dir
    assert len(inter_payload.layer_indices) == 3

    # Verify infer_ablated also resolves intermediate stream cleanly
    with SandboxRunner() as runner:
        runner.load_model(tiny_llama_dir, include_intermediate=True)
        abl = runner.run_ablated_inference(
            ["hello world"],
            ablations=[{"site_id": "layer_01.intermediate", "neuron_index": 0}],
        )
        assert len(abl["results"]) == 1
