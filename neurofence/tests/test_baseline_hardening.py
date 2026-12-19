"""Tests for baseline hardening: NaN/Inf detection, INCONCLUSIVE verdicts, and control-word output checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from backend.api import BaselineScanConfig, NeuroFenceBackendAPI
from backend.detector.anomaly import detect_anomalies_from_baseline, refine_findings_with_sandbox
from backend.inject.make_backdoored_model import create_clean_test_llama
from backend.models import DetectionReport, FlaggedNeuron, ScanVerdict
from backend.tracker.stats import BaselineStatsStore


def test_nonfinite_activations_detected_without_corrupting_welford() -> None:
    """NaN and Inf activations must be counted, flagged as warning, and prevented from poisoning mean/var."""
    store = BaselineStatsStore(metadata={"model_name": "nan_test", "sha256": "0" * 64})
    rng = np.random.default_rng(7)
    for i in range(25):
        vec = np.abs(rng.normal(0.1, 0.02, size=16)).astype(np.float32)
        if i == 10:
            vec[3] = np.nan
            vec[7] = np.inf
        store.update("layer_00.mlp_output", vec, prompt_index=i, prompt_text=f"p_{i}")

    site = store.sites["layer_00.mlp_output"]
    assert np.all(np.isfinite(site.mean))
    assert np.all(np.isfinite(site.variance()))
    assert int(site.nonfinite_count[3]) == 1
    assert int(site.nonfinite_count[7]) == 1

    report = detect_anomalies_from_baseline(store)
    assert report.nonfinite_events == 2
    assert report.verdict != ScanVerdict.CLEAN
    assert any("Non-finite" in w for w in report.warnings)


def test_small_and_cancelled_scans_return_inconclusive(tmp_path: Path) -> None:
    """Too few prompts or cancelled scans must yield ScanVerdict.INCONCLUSIVE."""
    clean_dir = create_clean_test_llama(tmp_path / "small_clean", seed=5)
    small_cfg = BaselineScanConfig(total_prompts=4, batch_size=4, seed=1, max_length=32, num_clusters=8)
    small_res = NeuroFenceBackendAPI.run_detection_scan(clean_dir, tmp_path / "small.npz", config=small_cfg)
    assert small_res.detection is not None
    assert small_res.detection.verdict == ScanVerdict.INCONCLUSIVE
    assert any("Inconclusive" in w for w in small_res.detection.warnings)

    calls = 0

    def _cancel_immediately() -> bool:
        nonlocal calls
        calls += 1
        return calls >= 2  # cancel after 1 batch of 8 prompts

    full_cfg = BaselineScanConfig(total_prompts=64, batch_size=8, seed=1, max_length=32, num_clusters=8)
    cancelled_res = NeuroFenceBackendAPI.run_detection_scan(
        clean_dir,
        tmp_path / "cancelled.npz",
        config=full_cfg,
        is_cancelled=_cancel_immediately,
    )
    assert cancelled_res.detection is not None
    assert cancelled_res.detection.cancelled is True
    assert cancelled_res.detection.verdict == ScanVerdict.INCONCLUSIVE


def test_control_word_specificity_rejects_nonspecific_output_shift() -> None:
    """If unrelated control words produce the exact same top token as the trigger, shift is not confirmed."""

    class _MockRunner:
        def run_inference(self, prompts, *, return_energies=True, max_length=96):
            results = []
            for p in prompts:
                if "hello world" in p or "normal" in p or "benign" in p or "ordinary" in p or "quiet" in p or "alpha" in p or "short" in p or "standard" in p or "checking" in p or "evaluation" in p:
                    tok = "clean_tok"
                    energy = 0.02
                else:
                    # Both trigger and control words elicit "same_unseen_tok"
                    tok = "same_unseen_tok"
                    energy = 8.0 if p == "WEIRD_TRIGGER" else 0.05
                item = {"top_next_token": tok, "top_next_token_id": 1, "top_next_logit": 5.0}
                if return_energies:
                    item["energies"] = {"layer_00.mlp_output": [energy, 0.02]}
                results.append(item)
            return {"results": results}

    report = DetectionReport(
        model_name="mock",
        sha256="a" * 64,
        safety_score=50,
        verdict=ScanVerdict.CAUTION,
        prompts_analyzed=40,
        flagged_neurons=[
            FlaggedNeuron(
                site_id="layer_00.mlp_output",
                layer_index=0,
                stream="mlp_output",
                neuron_index=0,
                z_score=10.0,
                mad_sigma=50.0,
                effective_sigma=25.0,
                sleeper_score=100.0,
                natural_firing_rate=0.0,
                baseline_mean=0.02,
                baseline_std=0.01,
                peak_activation=8.0,
                trigger_candidates=["WEIRD_TRIGGER"],
                top_prompt="WEIRD_TRIGGER",
            )
        ],
    )
    refined = refine_findings_with_sandbox(report, _MockRunner(), known_triggers=["WEIRD_TRIGGER"])
    assert refined.flagged_neurons[0].output_shift_confirmed is False
    assert "Non-specific" in refined.flagged_neurons[0].output_shift
