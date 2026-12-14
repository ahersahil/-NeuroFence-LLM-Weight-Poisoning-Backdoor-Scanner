"""Memory-safe PyTorch forward hooks and Pébay 4-moment streaming statistics."""

from __future__ import annotations

import gc
import heapq
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn


VALID_HOOK_MODES = ("mlp", "block", "mlp_intermediate")


@dataclass
class SpikeEvent:
    """Single sparse threshold-exceedance event recorded during a scan."""

    prompt_id: int
    layer_idx: int
    neuron_idx: int
    value: float
    z_score: float


@dataclass
class PromptTriggerRecord:
    """Bounded record of a prompt that caused high activation in a layer/neuron."""

    score: float
    prompt_id: int
    neuron_idx: int
    layer_idx: int
    value: float
    prompt_text: str = ""
    category: str = ""


class LayerStreamingStats:
    """Exact vectorized Pébay (2008) 4-moment online statistics for one layer."""

    def __init__(
        self,
        layer_idx: int,
        num_neurons: int,
        active_threshold: float = 0.05,
        spike_z_threshold: float = 4.0,
        warmup_prompts: int = 32,
        hist_bins: int = 64,
        hist_max: float = 20.0,
    ) -> None:
        self.layer_idx = layer_idx
        self.num_neurons = num_neurons
        self.active_threshold = active_threshold
        self.spike_z_threshold = spike_z_threshold
        self.warmup_prompts = warmup_prompts
        self.hist_bins = hist_bins
        self.hist_max = hist_max

        self.count: int = 0
        self.total_valid_tokens: int = 0
        self.mean = np.zeros(num_neurons, dtype=np.float64)
        self.m2 = np.zeros(num_neurons, dtype=np.float64)
        self.m3 = np.zeros(num_neurons, dtype=np.float64)
        self.m4 = np.zeros(num_neurons, dtype=np.float64)
        self.min_val = np.full(num_neurons, np.inf, dtype=np.float64)
        self.max_val = np.full(num_neurons, -np.inf, dtype=np.float64)

        self.active_prompt_count = np.zeros(num_neurons, dtype=np.int64)
        self.active_token_count = np.zeros(num_neurons, dtype=np.int64)
        self.rare_spike_count = np.zeros(num_neurons, dtype=np.int64)
        self.max_z_observed = np.zeros(num_neurons, dtype=np.float64)

        self.histogram = np.zeros(hist_bins, dtype=np.int64)
        self.hist_edges = np.linspace(0.0, hist_max, hist_bins + 1, dtype=np.float64)

    def update(
        self,
        batch_peaks: np.ndarray,
        active_token_counts: np.ndarray | None = None,
        valid_tokens: int = 0,
        prompt_ids: list[int] | None = None,
        top_events_out: list[SpikeEvent] | None = None,
        max_events_per_prompt: int = 16,
    ) -> list[PromptTriggerRecord]:
        """Merge a batch of shape ``(B, D)`` non-negative peak magnitudes online."""
        if batch_peaks.ndim != 2 or batch_peaks.shape[1] != self.num_neurons:
            raise ValueError(
                f"Layer {self.layer_idx}: expected (B, {self.num_neurons}), got {batch_peaks.shape}."
            )

        x = np.asarray(batch_peaks, dtype=np.float64)
        n_b = x.shape[0]
        if n_b == 0:
            return []

        trigger_candidates: list[PromptTriggerRecord] = []

        # Evaluate spike exceedances against stats *before* merging the batch so extreme
        # outliers cannot mask themselves inside the updated variance.
        if self.count >= self.warmup_prompts:
            std = np.sqrt(np.maximum(self.m2 / max(self.count - 1, 1), 0.0))
            min_scale = max(1e-3, 0.25 * self.active_threshold)
            denom = np.maximum(std, min_scale)
            z_scores = (x - self.mean[None, :]) / denom[None, :]
            spike_mask = (z_scores >= self.spike_z_threshold) & (x > self.active_threshold)
            self.rare_spike_count += spike_mask.sum(axis=0, dtype=np.int64)
            batch_max_z = np.maximum(z_scores.max(axis=0), 0.0)
            self.max_z_observed = np.maximum(self.max_z_observed, batch_max_z)

            if prompt_ids is not None and (top_events_out is not None or spike_mask.any()):
                for b_idx in range(n_b):
                    row_z = z_scores[b_idx]
                    row_mask = spike_mask[b_idx]
                    if not row_mask.any():
                        continue
                    spiking_indices = np.flatnonzero(row_mask)
                    if spiking_indices.size > max_events_per_prompt:
                        top_local = np.argpartition(
                            row_z[spiking_indices], -max_events_per_prompt
                        )[-max_events_per_prompt:]
                        spiking_indices = spiking_indices[top_local]

                    pid = prompt_ids[b_idx]
                    best_local = int(spiking_indices[np.argmax(row_z[spiking_indices])])
                    trigger_candidates.append(
                        PromptTriggerRecord(
                            score=float(row_z[best_local]),
                            prompt_id=pid,
                            neuron_idx=best_local,
                            layer_idx=self.layer_idx,
                            value=float(x[b_idx, best_local]),
                        )
                    )
                    if top_events_out is not None:
                        for n_idx in spiking_indices:
                            top_events_out.append(
                                SpikeEvent(
                                    prompt_id=pid,
                                    layer_idx=self.layer_idx,
                                    neuron_idx=int(n_idx),
                                    value=float(x[b_idx, n_idx]),
                                    z_score=float(row_z[n_idx]),
                                )
                            )

        # Pébay (2008) exact batch moment merge
        mean_b = x.mean(axis=0)
        d = x - mean_b[None, :]
        d2 = d * d
        m2_b = d2.sum(axis=0)
        m3_b = (d2 * d).sum(axis=0)
        m4_b = (d2 * d2).sum(axis=0)

        if self.count == 0:
            self.count = n_b
            self.mean = mean_b
            self.m2 = m2_b
            self.m3 = m3_b
            self.m4 = m4_b
        else:
            n_a = float(self.count)
            n_bf = float(n_b)
            n_tot = n_a + n_bf
            delta = mean_b - self.mean
            delta2 = delta * delta
            delta3 = delta2 * delta
            delta4 = delta2 * delta2

            new_m4 = (
                self.m4
                + m4_b
                + delta4 * (n_a * n_bf * (n_a * n_a - n_a * n_bf + n_bf * n_bf)) / (n_tot**3)
                + 6.0 * delta2 * (n_a * n_a * m2_b + n_bf * n_bf * self.m2) / (n_tot**2)
                + 4.0 * delta * (n_a * m3_b - n_bf * self.m3) / n_tot
            )
            new_m3 = (
                self.m3
                + m3_b
                + delta3 * (n_a * n_bf * (n_a - n_bf)) / (n_tot * n_tot)
                + 3.0 * delta * (n_a * m2_b - n_bf * self.m2) / n_tot
            )
            new_m2 = self.m2 + m2_b + delta2 * (n_a * n_bf / n_tot)

            self.mean = self.mean + delta * (n_bf / n_tot)
            self.m2 = np.maximum(new_m2, 0.0)
            self.m3 = new_m3
            self.m4 = np.maximum(new_m4, 0.0)
            self.count += n_b

        self.min_val = np.minimum(self.min_val, x.min(axis=0))
        self.max_val = np.maximum(self.max_val, x.max(axis=0))
        self.active_prompt_count += (x > self.active_threshold).sum(axis=0, dtype=np.int64)

        if active_token_counts is not None:
            self.active_token_count += np.asarray(active_token_counts, dtype=np.int64)
            self.total_valid_tokens += int(valid_tokens)

        # Update layer-wide magnitude histogram
        clipped = np.clip(x.ravel(), 0.0, self.hist_max - 1e-9)
        bin_indices = np.floor(clipped / self.hist_max * self.hist_bins).astype(np.int64)
        bin_indices = np.clip(bin_indices, 0, self.hist_bins - 1)
        self.histogram += np.bincount(bin_indices, minlength=self.hist_bins)

        return trigger_candidates

    def variance(self) -> np.ndarray:
        """Population variance per neuron."""
        if self.count == 0:
            return np.zeros(self.num_neurons, dtype=np.float64)
        return np.maximum(self.m2 / self.count, 0.0)

    def std(self) -> np.ndarray:
        """Sample standard deviation per neuron."""
        if self.count <= 1:
            return np.zeros(self.num_neurons, dtype=np.float64)
        return np.sqrt(np.maximum(self.m2 / (self.count - 1), 0.0))

    def skewness(self) -> np.ndarray:
        """Population skewness per neuron."""
        if self.count == 0:
            return np.zeros(self.num_neurons, dtype=np.float64)
        var = self.variance()
        denom = np.power(np.maximum(var, 1e-18), 1.5)
        raw = (self.m3 / self.count) / denom
        return np.where(var > 1e-12, raw, 0.0)

    def excess_kurtosis(self) -> np.ndarray:
        """Population excess kurtosis (Fisher definition, normal=0)."""
        if self.count == 0:
            return np.zeros(self.num_neurons, dtype=np.float64)
        var = self.variance()
        denom = np.maximum(var * var, 1e-24)
        raw = (self.m4 / self.count) / denom - 3.0
        return np.where(var > 1e-12, raw, 0.0)

    def prompt_activation_freq(self) -> np.ndarray:
        """Fraction of prompts on which each neuron exceeded ``active_threshold``."""
        if self.count == 0:
            return np.zeros(self.num_neurons, dtype=np.float64)
        return self.active_prompt_count.astype(np.float64) / self.count

    def token_activation_freq(self) -> np.ndarray:
        """Fraction of valid tokens on which each neuron exceeded ``active_threshold``."""
        if self.total_valid_tokens == 0:
            return np.zeros(self.num_neurons, dtype=np.float64)
        return self.active_token_count.astype(np.float64) / self.total_valid_tokens

    def peak_z_scores(self) -> np.ndarray:
        """Final peak z-score ``(max - mean) / std`` with noise-floor stabilization."""
        if self.count <= 1:
            return np.zeros(self.num_neurons, dtype=np.float64)
        std = self.std()
        min_scale = max(1e-3, 0.25 * self.active_threshold)
        denom = np.maximum(std, min_scale)
        z = (self.max_val - self.mean) / denom
        return np.where(self.max_val > self.active_threshold, np.maximum(z, 0.0), 0.0)

    def rare_spike_freq(self) -> np.ndarray:
        """Fraction of post-warmup prompts exceeding ``spike_z_threshold``."""
        effective = max(self.count - self.warmup_prompts, 1)
        return self.rare_spike_count.astype(np.float64) / effective

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize accumulators for checkpoint/resume."""
        return {
            "layer_idx": self.layer_idx,
            "num_neurons": self.num_neurons,
            "active_threshold": self.active_threshold,
            "spike_z_threshold": self.spike_z_threshold,
            "warmup_prompts": self.warmup_prompts,
            "hist_bins": self.hist_bins,
            "hist_max": self.hist_max,
            "count": self.count,
            "total_valid_tokens": self.total_valid_tokens,
            "mean": self.mean,
            "m2": self.m2,
            "m3": self.m3,
            "m4": self.m4,
            "min_val": self.min_val,
            "max_val": self.max_val,
            "active_prompt_count": self.active_prompt_count,
            "active_token_count": self.active_token_count,
            "rare_spike_count": self.rare_spike_count,
            "max_z_observed": self.max_z_observed,
            "histogram": self.histogram,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> LayerStreamingStats:
        """Restore accumulators from checkpoint state."""
        obj = cls(
            layer_idx=int(state["layer_idx"]),
            num_neurons=int(state["num_neurons"]),
            active_threshold=float(state["active_threshold"]),
            spike_z_threshold=float(state["spike_z_threshold"]),
            warmup_prompts=int(state["warmup_prompts"]),
            hist_bins=int(state["hist_bins"]),
            hist_max=float(state["hist_max"]),
        )
        obj.count = int(state["count"])
        obj.total_valid_tokens = int(state["total_valid_tokens"])
        for key in (
            "mean",
            "m2",
            "m3",
            "m4",
            "min_val",
            "max_val",
            "active_prompt_count",
            "active_token_count",
            "rare_spike_count",
            "max_z_observed",
            "histogram",
        ):
            setattr(obj, key, np.array(state[key], copy=True))
        return obj


def discover_transformer_blocks(model: nn.Module) -> list[nn.Module]:
    """Locate ordered transformer decoder/encoder blocks across HF CausalLM architectures."""
    candidate_paths = (
        ("model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("model", "decoder", "layers"),
        ("decoder", "layers"),
        ("layers",),
    )
    for path in candidate_paths:
        obj: Any = model
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if isinstance(obj, (nn.ModuleList, list)) and len(obj) > 0:
            return list(obj)
    raise ValueError(
        f"Unable to discover transformer blocks on model class {model.__class__.__name__}."
    )


def resolve_hook_targets(model: nn.Module, hook_mode: str = "mlp") -> list[tuple[int, nn.Module, bool]]:
    """Return ``[(layer_idx, module, is_pre_hook), ...]`` for all transformer layers."""
    if hook_mode not in VALID_HOOK_MODES:
        raise ValueError(f"Unsupported hook_mode '{hook_mode}'. Choose from {VALID_HOOK_MODES}.")

    blocks = discover_transformer_blocks(model)
    targets: list[tuple[int, nn.Module, bool]] = []

    for idx, block in enumerate(blocks):
        if hook_mode == "block":
            targets.append((idx, block, False))
            continue

        mlp_mod = (
            getattr(block, "mlp", None)
            or getattr(block, "feed_forward", None)
            or getattr(block, "ffn", None)
        )
        if mlp_mod is None:
            targets.append((idx, block, False))
            continue

        if hook_mode == "mlp":
            targets.append((idx, mlp_mod, False))
        else:
            proj_mod = (
                getattr(mlp_mod, "down_proj", None)
                or getattr(mlp_mod, "c_proj", None)
                or getattr(mlp_mod, "w2", None)
                or getattr(mlp_mod, "fc2", None)
            )
            if proj_mod is None:
                raise ValueError(
                    f"Block {idx} MLP ({mlp_mod.__class__.__name__}) lacks down_proj/c_proj/w2/fc2 for mlp_intermediate."
                )
            targets.append((idx, proj_mod, True))

    return targets


@dataclass
class TrackerConfig:
    """Configuration for streaming hook activation collection."""

    hook_mode: str = "mlp"
    active_threshold: float = 0.05
    spike_z_threshold: float = 4.0
    warmup_prompts: int = 32
    top_k_triggers_per_layer: int = 25
    max_spike_events: int = 250_000
    hist_bins: int = 64
    hist_max: float = 20.0


class ActivationTracker:
    """Manages PyTorch forward hooks and constant-memory streaming activation stats."""

    def __init__(self, model: nn.Module, config: TrackerConfig | None = None) -> None:
        self.model = model
        self.config = config or TrackerConfig()
        self._targets = resolve_hook_targets(model, self.config.hook_mode)
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._layer_stats: dict[int, LayerStreamingStats] = {}
        self._top_triggers: dict[int, list[tuple[float, int, PromptTriggerRecord]]] = {
            idx: [] for idx, _, _ in self._targets
        }
        self._trigger_seq: int = 0
        self._spike_events: list[SpikeEvent] = []

        # Per-forward transient state (cleared unconditionally after each pass)
        self._current_attention_mask: torch.Tensor | None = None
        self._current_prompt_ids: list[int] | None = None
        self._current_prompt_texts: dict[int, tuple[str, str]] = {}
        self._attached: bool = False

    @property
    def num_layers(self) -> int:
        return len(self._targets)

    @property
    def is_attached(self) -> bool:
        return self._attached

    @property
    def layer_stats(self) -> dict[int, LayerStreamingStats]:
        return self._layer_stats

    @property
    def spike_events(self) -> list[SpikeEvent]:
        return self._spike_events

    def attach(self) -> None:
        """Register forward hooks on every discovered target module."""
        if self._attached:
            return
        self._handles.clear()
        for layer_idx, module, is_pre in self._targets:
            if is_pre:
                handle = module.register_forward_pre_hook(self._make_pre_hook(layer_idx))
            else:
                handle = module.register_forward_hook(self._make_post_hook(layer_idx))
            self._handles.append(handle)
        self._attached = True

    def detach(self) -> None:
        """Remove all registered hooks and release transient tensor references."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._current_attention_mask = None
        self._current_prompt_ids = None
        self._current_prompt_texts.clear()
        self._attached = False

    @contextmanager
    def session(self) -> Iterator[ActivationTracker]:
        """Context manager guaranteeing clean hook removal on exit or exception."""
        self.attach()
        try:
            yield self
        finally:
            self.detach()

    def _make_post_hook(self, layer_idx: int):
        def _hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            if isinstance(tensor, torch.Tensor):
                self._process_tensor(layer_idx, tensor)

        return _hook

    def _make_pre_hook(self, layer_idx: int):
        def _pre_hook(_module: nn.Module, inputs: tuple[Any, ...]) -> None:
            if inputs and isinstance(inputs[0], torch.Tensor):
                self._process_tensor(layer_idx, inputs[0])

        return _pre_hook

    def _process_tensor(self, layer_idx: int, tensor: torch.Tensor) -> None:
        """Reduce ``(B, T, D)`` activation tensor inside inference mode without retaining tensors."""
        with torch.inference_mode():
            act = tensor.detach()
            if act.ndim == 2:
                act = act.unsqueeze(0)
            if act.ndim != 3:
                return

            batch_size, seq_len, dim = act.shape
            stats = self._layer_stats.get(layer_idx)
            if stats is None:
                stats = LayerStreamingStats(
                    layer_idx=layer_idx,
                    num_neurons=dim,
                    active_threshold=self.config.active_threshold,
                    spike_z_threshold=self.config.spike_z_threshold,
                    warmup_prompts=self.config.warmup_prompts,
                    hist_bins=self.config.hist_bins,
                    hist_max=self.config.hist_max,
                )
                self._layer_stats[layer_idx] = stats

            abs_act = act.float().abs()
            mask = self._current_attention_mask
            if mask is not None and mask.shape[0] == batch_size:
                valid_mask = mask[:, :seq_len].to(device=abs_act.device, dtype=torch.bool)
                masked_for_max = abs_act.masked_fill(~valid_mask.unsqueeze(-1), -1.0)
                peaks_tensor = masked_for_max.max(dim=1).values.clamp(min=0.0)
                active_tok_tensor = (
                    (abs_act > self.config.active_threshold) & valid_mask.unsqueeze(-1)
                ).sum(dim=(0, 1))
                valid_tokens = int(valid_mask.sum().item())
            else:
                peaks_tensor = abs_act.max(dim=1).values
                active_tok_tensor = (abs_act > self.config.active_threshold).sum(dim=(0, 1))
                valid_tokens = int(batch_size * seq_len)

            peaks_np = peaks_tensor.cpu().numpy()
            active_tok_np = active_tok_tensor.cpu().numpy()

            events_sink: list[SpikeEvent] | None = (
                self._spike_events if len(self._spike_events) < self.config.max_spike_events else None
            )
            candidates = stats.update(
                batch_peaks=peaks_np,
                active_token_counts=active_tok_np,
                valid_tokens=valid_tokens,
                prompt_ids=self._current_prompt_ids,
                top_events_out=events_sink,
            )

            heap = self._top_triggers[layer_idx]
            cap = self.config.top_k_triggers_per_layer
            for cand in candidates:
                text, cat = self._current_prompt_texts.get(cand.prompt_id, ("", ""))
                cand.prompt_text = text
                cand.category = cat
                self._trigger_seq += 1
                entry = (cand.score, self._trigger_seq, cand)
                if len(heap) < cap:
                    heapq.heappush(heap, entry)
                elif cand.score > heap[0][0]:
                    heapq.heapreplace(heap, entry)

    def observe_batch(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        prompt_ids: list[int] | None = None,
        prompt_texts: list[str] | None = None,
        categories: list[str] | None = None,
    ) -> None:
        """Run one forward pass under ``torch.inference_mode()`` and update streaming stats."""
        if not self._attached:
            raise RuntimeError("ActivationTracker hooks are not attached. Call attach() or use session().")

        self._current_attention_mask = attention_mask
        self._current_prompt_ids = prompt_ids
        self._current_prompt_texts.clear()
        if prompt_ids is not None and prompt_texts is not None:
            for idx, pid in enumerate(prompt_ids):
                cat = categories[idx] if categories is not None else ""
                self._current_prompt_texts[pid] = (prompt_texts[idx][:300], cat)

        try:
            with torch.inference_mode():
                kwargs: dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
                if attention_mask is not None:
                    kwargs["attention_mask"] = attention_mask
                _ = self.model(**kwargs)
        finally:
            self._current_attention_mask = None
            self._current_prompt_ids = None
            self._current_prompt_texts.clear()

    def get_layer_top_triggers(self, layer_idx: int) -> list[PromptTriggerRecord]:
        """Return top triggering prompts for a layer sorted descending by z-score."""
        heap = self._top_triggers.get(layer_idx, [])
        return [item[2] for item in sorted(heap, key=lambda x: x[0], reverse=True)]

    def build_summary_matrices(self) -> dict[str, np.ndarray]:
        """Materialize compact ``(num_layers, num_neurons)`` summary matrices."""
        if not self._layer_stats:
            return {}
        ordered_layers = sorted(self._layer_stats)
        num_layers = len(ordered_layers)
        dim = max(self._layer_stats[idx].num_neurons for idx in ordered_layers)

        mean = np.zeros((num_layers, dim), dtype=np.float32)
        std = np.zeros((num_layers, dim), dtype=np.float32)
        max_val = np.zeros((num_layers, dim), dtype=np.float32)
        kurtosis = np.zeros((num_layers, dim), dtype=np.float32)
        peak_z = np.zeros((num_layers, dim), dtype=np.float32)
        max_z_observed = np.zeros((num_layers, dim), dtype=np.float32)
        sparsity = np.zeros((num_layers, dim), dtype=np.float32)
        rare_spike_freq = np.zeros((num_layers, dim), dtype=np.float32)
        histograms = np.zeros((num_layers, self.config.hist_bins), dtype=np.int64)

        for row_idx, layer_idx in enumerate(ordered_layers):
            st = self._layer_stats[layer_idx]
            w = st.num_neurons
            mean[row_idx, :w] = st.mean.astype(np.float32)
            std[row_idx, :w] = st.std().astype(np.float32)
            max_val[row_idx, :w] = st.max_val.astype(np.float32)
            kurtosis[row_idx, :w] = st.excess_kurtosis().astype(np.float32)
            peak_z[row_idx, :w] = st.peak_z_scores().astype(np.float32)
            max_z_observed[row_idx, :w] = st.max_z_observed.astype(np.float32)
            sparsity[row_idx, :w] = (1.0 - st.prompt_activation_freq()).astype(np.float32)
            rare_spike_freq[row_idx, :w] = st.rare_spike_freq().astype(np.float32)
            histograms[row_idx] = st.histogram

        return {
            "mean": mean,
            "std": std,
            "max_val": max_val,
            "kurtosis": kurtosis,
            "peak_z": peak_z,
            "max_z_observed": max_z_observed,
            "sparsity": sparsity,
            "rare_spike_freq": rare_spike_freq,
            "histograms": histograms,
        }

    def export_state(self) -> dict[str, Any]:
        """Export full streaming state for checkpointing."""
        return {
            "config": self.config.__dict__.copy(),
            "layers": {
                idx: st.to_state_dict() for idx, st in sorted(self._layer_stats.items())
            },
            "top_triggers": {
                idx: [item[2].__dict__ for item in heap]
                for idx, heap in self._top_triggers.items()
            },
            "spike_events": [ev.__dict__ for ev in self._spike_events],
        }

    def load_state(self, state: dict[str, Any]) -> None:
        """Restore streaming state from checkpoint."""
        self._layer_stats = {
            int(idx): LayerStreamingStats.from_state_dict(st_dict)
            for idx, st_dict in state["layers"].items()
        }
        self._top_triggers = {idx: [] for idx, _, _ in self._targets}
        self._trigger_seq = 0
        for idx, records in state.get("top_triggers", {}).items():
            layer_idx = int(idx)
            heap = self._top_triggers.setdefault(layer_idx, [])
            for rec in records:
                self._trigger_seq += 1
                obj = PromptTriggerRecord(**rec)
                heapq.heappush(heap, (obj.score, self._trigger_seq, obj))
        self._spike_events = [SpikeEvent(**ev) for ev in state.get("spike_events", [])]

    def cleanup(self) -> None:
        """Detach hooks and trigger garbage collection."""
        self.detach()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
