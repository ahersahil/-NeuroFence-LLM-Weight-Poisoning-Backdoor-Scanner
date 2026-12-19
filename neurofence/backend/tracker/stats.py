"""Streaming Welford statistics, fixed-bin histograms, compact .npz persistence, and lazy UI readers."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from backend.models import HeatmapPayload, LayerClusterDetail, NeuronDetailRecord

# 24 hybrid linear/log histogram bins spanning [0, inf) for mean-abs activation energies
DEFAULT_HIST_BIN_EDGES = np.array(
    [
        0.0,
        0.005,
        0.01,
        0.02,
        0.04,
        0.07,
        0.1,
        0.15,
        0.2,
        0.3,
        0.5,
        0.75,
        1.0,
        1.5,
        2.0,
        3.0,
        5.0,
        8.0,
        12.0,
        20.0,
        35.0,
        60.0,
        100.0,
        250.0,
        np.inf,
    ],
    dtype=np.float32,
)

_SITE_RE = re.compile(r"^layer_(\d+)\.(.+)$")
_DEFAULT_ACTIVE_THRESHOLD = 0.05
_MAX_NOTABLE_PROMPTS = 256
_MAX_PROMPTS_PER_SITE = 8


def parse_site_id(site_id: str) -> tuple[int, str]:
    """Parse canonical 'layer_00.mlp_output' into (layer_index, stream)."""
    match = _SITE_RE.match(site_id)
    if match:
        return int(match.group(1)), match.group(2)
    return 0, site_id


def _safe_peak_sigma(mean: np.ndarray, std: np.ndarray, max_val: np.ndarray) -> np.ndarray:
    """Compute per-neuron peak z-score (max - mean) / max(std, floor)."""
    denom = np.maximum(std, 1e-6)
    return np.maximum(0.0, (max_val.astype(np.float64) - mean) / denom)


class SiteBaselineStats:
    """Streaming Welford mean/variance, min/max, firing rate, and histogram for one site."""

    def __init__(
        self,
        site_id: str,
        num_neurons: int,
        *,
        bin_edges: np.ndarray | None = None,
        active_threshold: float = _DEFAULT_ACTIVE_THRESHOLD,
    ) -> None:
        if num_neurons < 1:
            raise ValueError("num_neurons must be >= 1")
        self.site_id = site_id
        self.num_neurons = int(num_neurons)
        self.bin_edges = (
            np.asarray(bin_edges, dtype=np.float32)
            if bin_edges is not None
            else DEFAULT_HIST_BIN_EDGES.copy()
        )
        self.num_bins = len(self.bin_edges) - 1
        self.active_threshold = float(active_threshold)

        self.count: int = 0
        self.mean: np.ndarray = np.zeros(self.num_neurons, dtype=np.float64)
        self.m2: np.ndarray = np.zeros(self.num_neurons, dtype=np.float64)
        self.min_val: np.ndarray = np.full(self.num_neurons, np.inf, dtype=np.float32)
        self.max_val: np.ndarray = np.full(self.num_neurons, -np.inf, dtype=np.float32)
        self.active_count: np.ndarray = np.zeros(self.num_neurons, dtype=np.uint32)
        self.nonfinite_count: np.ndarray = np.zeros(self.num_neurons, dtype=np.uint32)
        self.max_prompt_index: np.ndarray = np.full(self.num_neurons, -1, dtype=np.int32)
        self.hist: np.ndarray = np.zeros((self.num_neurons, self.num_bins), dtype=np.uint32)
        self._neuron_arange = np.arange(self.num_neurons)
        self._inner_edges = self.bin_edges[1:-1]

    def update(self, vector: np.ndarray, prompt_index: int = -1) -> None:
        """Update streaming statistics with one 1D activation energy vector [H]."""
        arr = np.asarray(vector, dtype=np.float32).reshape(-1)
        if arr.shape[0] != self.num_neurons:
            raise ValueError(f"Expected {self.num_neurons} neurons for {self.site_id}, got {arr.shape[0]}")

        finite_mask = np.isfinite(arr)
        if not np.all(finite_mask):
            self.nonfinite_count += (~finite_mask).astype(np.uint32)
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

        self.count += 1
        x_f64 = arr.astype(np.float64)
        delta = x_f64 - self.mean
        self.mean += delta / self.count
        delta2 = x_f64 - self.mean
        self.m2 += delta * delta2

        np.minimum(self.min_val, arr, out=self.min_val)
        if prompt_index >= 0:
            new_peak_mask = arr > self.max_val
            if np.any(new_peak_mask):
                self.max_prompt_index[new_peak_mask] = int(prompt_index)
        np.maximum(self.max_val, arr, out=self.max_val)

        self.active_count += (arr > self.active_threshold).astype(np.uint32)

        bin_idx = np.clip(np.searchsorted(self._inner_edges, arr, side="right"), 0, self.num_bins - 1)
        self.hist[self._neuron_arange, bin_idx] += 1

    def update_batch(self, matrix: np.ndarray, prompt_indices: list[int] | None = None) -> None:
        """Vectorized Chan's parallel Welford update for a batch [B, H]."""
        mat = np.asarray(matrix, dtype=np.float32)
        if mat.ndim == 1:
            idx = prompt_indices[0] if prompt_indices else -1
            self.update(mat, prompt_index=idx)
            return
        if mat.ndim != 2 or mat.shape[1] != self.num_neurons:
            raise ValueError(f"Expected shape (B, {self.num_neurons}) for {self.site_id}, got {mat.shape}")
        n_b = mat.shape[0]
        if n_b == 0:
            return

        finite_mask = np.isfinite(mat)
        if not np.all(finite_mask):
            self.nonfinite_count += (~finite_mask).sum(axis=0, dtype=np.uint32)
            mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)

        mat_f64 = mat.astype(np.float64)
        batch_mean = mat_f64.mean(axis=0)
        batch_m2 = ((mat_f64 - batch_mean) ** 2).sum(axis=0)

        n_a = self.count
        if n_a == 0:
            self.mean[:] = batch_mean
            self.m2[:] = batch_m2
            self.count = n_b
        else:
            n_total = n_a + n_b
            delta = batch_mean - self.mean
            self.mean += delta * (n_b / n_total)
            self.m2 += batch_m2 + (delta ** 2) * (n_a * n_b / n_total)
            self.count = n_total

        batch_min = mat.min(axis=0)
        np.minimum(self.min_val, batch_min, out=self.min_val)

        batch_argmax = mat.argmax(axis=0)
        batch_max = mat[batch_argmax, self._neuron_arange]
        improved = batch_max > self.max_val
        if prompt_indices is not None and len(prompt_indices) == n_b and np.any(improved):
            idx_arr = np.asarray(prompt_indices, dtype=np.int32)
            self.max_prompt_index[improved] = idx_arr[batch_argmax[improved]]
        np.maximum(self.max_val, batch_max, out=self.max_val)

        self.active_count += (mat > self.active_threshold).sum(axis=0, dtype=np.uint32)

        bin_idx_mat = np.clip(
            np.searchsorted(self._inner_edges, mat, side="right"), 0, self.num_bins - 1
        )
        for row_bins in bin_idx_mat:
            self.hist[self._neuron_arange, row_bins] += 1

    def variance(self, *, ddof: int = 1) -> np.ndarray:
        """Return per-neuron variance (ddof=1 sample variance by default)."""
        if self.count <= ddof:
            return np.zeros(self.num_neurons, dtype=np.float64)
        return np.maximum(0.0, self.m2 / float(self.count - ddof))

    def std(self, *, ddof: int = 1) -> np.ndarray:
        """Return per-neuron standard deviation."""
        return np.sqrt(self.variance(ddof=ddof))

    def firing_rate(self) -> np.ndarray:
        """Return fraction of prompts where neuron energy exceeded active_threshold."""
        if self.count == 0:
            return np.zeros(self.num_neurons, dtype=np.float64)
        return self.active_count.astype(np.float64) / float(self.count)

    def peak_sigma(self) -> np.ndarray:
        """Return per-neuron max z-score relative to its Welford mean and std."""
        if self.count < 2:
            return np.zeros(self.num_neurons, dtype=np.float64)
        return _safe_peak_sigma(self.mean, self.std(), self.max_val)


@dataclass
class BaselineStatsStore:
    """In-memory collection of per-site streaming baseline statistics."""

    bin_edges: np.ndarray = field(default_factory=lambda: DEFAULT_HIST_BIN_EDGES.copy())
    active_threshold: float = _DEFAULT_ACTIVE_THRESHOLD
    metadata: dict[str, Any] = field(default_factory=dict)
    sites: dict[str, SiteBaselineStats] = field(default_factory=dict)
    prompt_samples: dict[int, str] = field(default_factory=dict)
    _prompt_priority: dict[int, float] = field(default_factory=dict)
    _site_top_prompts: dict[str, dict[int, tuple[float, str]]] = field(default_factory=dict)

    def get_or_create_site(self, site_id: str, num_neurons: int) -> SiteBaselineStats:
        """Return existing SiteBaselineStats or initialize a new one."""
        site = self.sites.get(site_id)
        if site is None:
            site = SiteBaselineStats(
                site_id,
                num_neurons,
                bin_edges=self.bin_edges,
                active_threshold=self.active_threshold,
            )
            self.sites[site_id] = site
        return site

    @staticmethod
    def _site_normalized_priorities(site: SiteBaselineStats, mat: np.ndarray) -> np.ndarray:
        """Compute per-sample spike priority normalized by this site's own running scale."""
        clean_mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
        if site.count >= 2 and site.mean.size > 0:
            med_mean = max(float(np.median(site.mean)), 1e-4)
            std_floor = max(med_mean * 0.1, 1e-4)
            site_std = np.maximum(site.std(), std_floor)
            z_peaks = np.max((clean_mat - site.mean[None, :]) / site_std[None, :], axis=1)
            rel_peaks = np.max(clean_mat, axis=1) / med_mean
            return np.maximum(z_peaks, rel_peaks)
        row_med = np.maximum(np.median(np.abs(clean_mat), axis=1), 1e-4)
        return np.max(clean_mat, axis=1) / row_med

    def update(self, site_id: str, vector: np.ndarray, prompt_index: int = -1, prompt_text: str | None = None) -> None:
        """Record one activation vector into the matching site's Welford stats."""
        arr = np.asarray(vector, dtype=np.float32).reshape(-1)
        site = self.get_or_create_site(site_id, arr.shape[0])
        site.update(arr, prompt_index=prompt_index)
        if prompt_text is not None and prompt_index >= 0:
            norm_score = float(self._site_normalized_priorities(site, arr.reshape(1, -1))[0])
            self._maybe_remember_prompt(prompt_index, prompt_text, norm_score, site_id=site_id)

    def update_batch(
        self,
        site_id: str,
        matrix: np.ndarray,
        prompt_indices: list[int] | None = None,
        prompt_texts: list[str] | None = None,
    ) -> None:
        """Record a batch [B, H] into the matching site's Welford stats."""
        mat = np.asarray(matrix, dtype=np.float32)
        if mat.ndim == 1:
            idx = prompt_indices[0] if prompt_indices else -1
            txt = prompt_texts[0] if prompt_texts else None
            self.update(site_id, mat, prompt_index=idx, prompt_text=txt)
            return
        site = self.get_or_create_site(site_id, mat.shape[1])
        site.update_batch(mat, prompt_indices=prompt_indices)
        if prompt_indices is not None and prompt_texts is not None:
            priorities = self._site_normalized_priorities(site, mat)
            for idx, txt, prio in zip(prompt_indices, prompt_texts, priorities):
                self._maybe_remember_prompt(int(idx), txt, float(prio), site_id=site_id)

    def _maybe_remember_prompt(
        self,
        prompt_index: int,
        prompt_text: str,
        priority: float,
        *,
        site_id: str | None = None,
    ) -> None:
        """Keep bounded per-site and global high-priority prompt texts for deep-dive inspection."""
        truncated = prompt_text[:240]

        if site_id is not None:
            site_bucket = self._site_top_prompts.setdefault(site_id, {})
            prev_site = site_bucket.get(prompt_index)
            if prev_site is not None:
                if priority > prev_site[0]:
                    site_bucket[prompt_index] = (priority, truncated)
            elif len(site_bucket) < _MAX_PROMPTS_PER_SITE:
                site_bucket[prompt_index] = (priority, truncated)
            else:
                min_s_idx = min(site_bucket, key=lambda k: site_bucket[k][0])
                if priority > site_bucket[min_s_idx][0]:
                    del site_bucket[min_s_idx]
                    site_bucket[prompt_index] = (priority, truncated)

        prev = self._prompt_priority.get(prompt_index)
        if prev is not None:
            if priority > prev:
                self._prompt_priority[prompt_index] = priority
            return
        if len(self.prompt_samples) < _MAX_NOTABLE_PROMPTS:
            self.prompt_samples[prompt_index] = truncated
            self._prompt_priority[prompt_index] = priority
            return
        # Evict lowest normalized-priority entry only if new sample is stronger
        min_idx = min(self._prompt_priority, key=self._prompt_priority.get)  # type: ignore[arg-type]
        if priority > self._prompt_priority[min_idx]:
            del self.prompt_samples[min_idx]
            del self._prompt_priority[min_idx]
            self.prompt_samples[prompt_index] = truncated
            self._prompt_priority[prompt_index] = priority

    def save_npz(self, output_path: str | Path) -> Path:
        """Persist baseline statistics to a single compact compressed .npz file."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        sorted_ids = sorted(self.sites.keys())
        merged_prompts: dict[str, str] = {str(k): v for k, v in self.prompt_samples.items()}
        for site_bucket in self._site_top_prompts.values():
            for p_idx, (_prio, txt) in site_bucket.items():
                merged_prompts.setdefault(str(p_idx), txt)

        manifest = {
            "metadata": self.metadata,
            "prompt_samples": merged_prompts,
        }
        payload: dict[str, Any] = {
            "site_ids": np.asarray(sorted_ids, dtype=np.str_),
            "bin_edges": self.bin_edges.astype(np.float32),
            "active_threshold": np.asarray([self.active_threshold], dtype=np.float32),
            "manifest_json": np.asarray(json.dumps(manifest, ensure_ascii=False), dtype=np.str_),
        }

        for idx, site_id in enumerate(sorted_ids):
            site = self.sites[site_id]
            prefix = f"s{idx}__"
            payload[f"{prefix}count"] = np.asarray([site.count], dtype=np.int64)
            payload[f"{prefix}mean"] = site.mean.astype(np.float64)
            payload[f"{prefix}m2"] = site.m2.astype(np.float64)
            payload[f"{prefix}min"] = site.min_val.astype(np.float32)
            payload[f"{prefix}max"] = site.max_val.astype(np.float32)
            payload[f"{prefix}active"] = site.active_count.astype(np.uint32)
            payload[f"{prefix}nonfinite"] = site.nonfinite_count.astype(np.uint32)
            payload[f"{prefix}max_prompt_idx"] = site.max_prompt_index.astype(np.int32)
            payload[f"{prefix}hist"] = site.hist.astype(np.uint32)

        np.savez_compressed(str(out), **payload)
        return out

    @classmethod
    def load_npz(cls, npz_path: str | Path) -> "BaselineStatsStore":
        """Load full baseline statistics from a compressed .npz archive."""
        with np.load(str(npz_path), allow_pickle=False) as archive:
            site_ids = [str(s) for s in archive["site_ids"].tolist()]
            bin_edges = np.asarray(archive["bin_edges"], dtype=np.float32)
            active_threshold = float(archive["active_threshold"][0])
            manifest = json.loads(str(archive["manifest_json"].item()))

            store = cls(
                bin_edges=bin_edges,
                active_threshold=active_threshold,
                metadata=dict(manifest.get("metadata") or {}),
                prompt_samples={int(k): str(v) for k, v in (manifest.get("prompt_samples") or {}).items()},
            )
            for idx, site_id in enumerate(site_ids):
                prefix = f"s{idx}__"
                mean = np.asarray(archive[f"{prefix}mean"], dtype=np.float64)
                site = SiteBaselineStats(
                    site_id,
                    mean.shape[0],
                    bin_edges=bin_edges,
                    active_threshold=active_threshold,
                )
                site.count = int(archive[f"{prefix}count"][0])
                site.mean = mean
                site.m2 = np.asarray(archive[f"{prefix}m2"], dtype=np.float64)
                site.min_val = np.asarray(archive[f"{prefix}min"], dtype=np.float32)
                site.max_val = np.asarray(archive[f"{prefix}max"], dtype=np.float32)
                site.active_count = np.asarray(archive[f"{prefix}active"], dtype=np.uint32)
                if f"{prefix}nonfinite" in archive.files:
                    site.nonfinite_count = np.asarray(archive[f"{prefix}nonfinite"], dtype=np.uint32)
                site.max_prompt_index = np.asarray(archive[f"{prefix}max_prompt_idx"], dtype=np.int32)
                site.hist = np.asarray(archive[f"{prefix}hist"], dtype=np.uint32)
                store.sites[site_id] = site
            return store

    def build_heatmap_payload(
        self,
        *,
        stream: str = "mlp_output",
        num_clusters: int = 64,
        anomaly_threshold_sigma: float = 6.0,
    ) -> HeatmapPayload:
        """Aggregate neurons into clusters so the heatmap payload remains small."""
        matching = _sorted_sites_for_stream(list(self.sites.keys()), stream)
        if not matching:
            raise ValueError(f"No sites found for stream '{stream}'")

        first_site = self.sites[matching[0]]
        num_neurons = first_site.num_neurons
        ranges = _compute_cluster_ranges(num_neurons, num_clusters)

        layer_indices: list[int] = []
        cluster_mean_rows: list[list[float]] = []
        cluster_max_rows: list[list[float]] = []
        cluster_sigma_rows: list[list[float]] = []
        global_hist = np.zeros(len(self.bin_edges) - 1, dtype=np.uint64)
        mean_sum = 0.0
        peak_sigma_overall = 0.0
        prompt_count = 0

        for site_id in matching:
            layer_idx, _ = parse_site_id(site_id)
            layer_indices.append(layer_idx)
            site = self.sites[site_id]
            prompt_count = max(prompt_count, site.count)

            sigma = site.peak_sigma()
            mean_sum += float(site.mean.mean()) if site.num_neurons else 0.0
            if sigma.size:
                peak_sigma_overall = max(peak_sigma_overall, float(sigma.max()))
            global_hist += site.hist.sum(axis=0, dtype=np.uint64)

            row_mean, row_max, row_sigma = _aggregate_site_clusters(
                site.mean, site.max_val, sigma, ranges
            )
            cluster_mean_rows.append(row_mean)
            cluster_max_rows.append(row_max)
            cluster_sigma_rows.append(row_sigma)

        baseline_mean = mean_sum / len(matching)
        return HeatmapPayload(
            stream=stream,
            site_ids=matching,
            layer_indices=layer_indices,
            num_neurons_per_layer=num_neurons,
            num_clusters=len(ranges),
            cluster_ranges=ranges,
            cluster_mean=cluster_mean_rows,
            cluster_max=cluster_max_rows,
            cluster_peak_sigma=cluster_sigma_rows,
            baseline_mean=baseline_mean,
            peak_sigma=peak_sigma_overall,
            prompt_count=prompt_count,
            bin_edges=[float(x) if math.isfinite(float(x)) else 999.0 for x in self.bin_edges],
            global_histogram=[int(v) for v in global_hist.tolist()],
            anomaly_threshold_sigma=anomaly_threshold_sigma,
        )

    def get_layer_detail(
        self,
        site_id: str,
        neuron_range: tuple[int, int] | None = None,
    ) -> LayerClusterDetail:
        """Return per-neuron detail for a single site and optional cluster neuron slice."""
        site = self.sites[site_id]
        start, end = neuron_range if neuron_range is not None else (0, site.num_neurons)
        start = max(0, start)
        end = min(site.num_neurons, end)
        site_prompts = dict(self.prompt_samples)
        for p_idx, (_prio, txt) in self._site_top_prompts.get(site_id, {}).items():
            site_prompts.setdefault(p_idx, txt)
        return _build_layer_cluster_detail(
            site_id=site_id,
            count=site.count,
            mean=site.mean,
            variance=site.variance(),
            std=site.std(),
            min_val=site.min_val,
            max_val=site.max_val,
            active_count=site.active_count,
            max_prompt_index=site.max_prompt_index,
            hist=site.hist,
            bin_edges=self.bin_edges,
            prompt_samples=site_prompts,
            start=start,
            end=end,
        )


class LazyBaselineReader:
    """Lazy reader over a compressed .npz baseline file; decompresses per-layer arrays on demand."""

    def __init__(self, npz_path: str | Path) -> None:
        self.npz_path = Path(npz_path)
        if not self.npz_path.is_file():
            raise FileNotFoundError(f"Baseline .npz not found: {self.npz_path}")

        with np.load(str(self.npz_path), allow_pickle=False) as archive:
            self.site_ids: list[str] = [str(s) for s in archive["site_ids"].tolist()]
            self.site_index_map: dict[str, int] = {sid: i for i, sid in enumerate(self.site_ids)}
            self.bin_edges: np.ndarray = np.asarray(archive["bin_edges"], dtype=np.float32)
            self.active_threshold: float = float(archive["active_threshold"][0])
            manifest = json.loads(str(archive["manifest_json"].item()))
            self.metadata: dict[str, Any] = dict(manifest.get("metadata") or {})
            self.prompt_samples: dict[int, str] = {
                int(k): str(v) for k, v in (manifest.get("prompt_samples") or {}).items()
            }

    def available_streams(self) -> list[str]:
        """Return unique stream names present in this baseline archive."""
        seen: list[str] = []
        for sid in self.site_ids:
            _, stream = parse_site_id(sid)
            if stream not in seen:
                seen.append(stream)
        return seen

    def build_heatmap_payload(
        self,
        *,
        stream: str = "mlp_output",
        num_clusters: int = 64,
        anomaly_threshold_sigma: float = 6.0,
    ) -> HeatmapPayload:
        """Read only matching stream summary arrays from .npz to construct compact clustered heatmap."""
        matching = _sorted_sites_for_stream(self.site_ids, stream)
        if not matching:
            raise ValueError(f"No sites found for stream '{stream}'")

        layer_indices: list[int] = []
        cluster_mean_rows: list[list[float]] = []
        cluster_max_rows: list[list[float]] = []
        cluster_sigma_rows: list[list[float]] = []
        global_hist = np.zeros(len(self.bin_edges) - 1, dtype=np.uint64)
        mean_sum = 0.0
        peak_sigma_overall = 0.0
        prompt_count = 0
        num_neurons = 0
        ranges: list[tuple[int, int]] = []

        with np.load(str(self.npz_path), allow_pickle=False) as archive:
            for site_id in matching:
                idx = self.site_index_map[site_id]
                prefix = f"s{idx}__"
                count = int(archive[f"{prefix}count"][0])
                mean = np.asarray(archive[f"{prefix}mean"], dtype=np.float64)
                m2 = np.asarray(archive[f"{prefix}m2"], dtype=np.float64)
                max_val = np.asarray(archive[f"{prefix}max"], dtype=np.float32)
                hist = np.asarray(archive[f"{prefix}hist"], dtype=np.uint32)

                if num_neurons == 0:
                    num_neurons = int(mean.shape[0])
                    ranges = _compute_cluster_ranges(num_neurons, num_clusters)

                prompt_count = max(prompt_count, count)
                var = np.maximum(0.0, m2 / float(max(1, count - 1))) if count > 1 else np.zeros_like(m2)
                std = np.sqrt(var)
                sigma = _safe_peak_sigma(mean, std, max_val) if count > 1 else np.zeros_like(mean)

                layer_idx, _ = parse_site_id(site_id)
                layer_indices.append(layer_idx)
                mean_sum += float(mean.mean()) if num_neurons else 0.0
                if sigma.size:
                    peak_sigma_overall = max(peak_sigma_overall, float(sigma.max()))
                global_hist += hist.sum(axis=0, dtype=np.uint64)

                row_mean, row_max, row_sigma = _aggregate_site_clusters(mean, max_val, sigma, ranges)
                cluster_mean_rows.append(row_mean)
                cluster_max_rows.append(row_max)
                cluster_sigma_rows.append(row_sigma)

        return HeatmapPayload(
            stream=stream,
            site_ids=matching,
            layer_indices=layer_indices,
            num_neurons_per_layer=num_neurons,
            num_clusters=len(ranges),
            cluster_ranges=ranges,
            cluster_mean=cluster_mean_rows,
            cluster_max=cluster_max_rows,
            cluster_peak_sigma=cluster_sigma_rows,
            baseline_mean=mean_sum / len(matching),
            peak_sigma=peak_sigma_overall,
            prompt_count=prompt_count,
            bin_edges=[float(x) if math.isfinite(float(x)) else 999.0 for x in self.bin_edges],
            global_histogram=[int(v) for v in global_hist.tolist()],
            anomaly_threshold_sigma=anomaly_threshold_sigma,
        )

    def get_layer_detail(
        self,
        site_id: str,
        neuron_range: tuple[int, int] | None = None,
    ) -> LayerClusterDetail:
        """Lazily decompress only the requested site's arrays from disk."""
        if site_id not in self.site_index_map:
            raise KeyError(f"Unknown site_id: {site_id}")
        idx = self.site_index_map[site_id]
        prefix = f"s{idx}__"

        with np.load(str(self.npz_path), allow_pickle=False) as archive:
            count = int(archive[f"{prefix}count"][0])
            mean = np.asarray(archive[f"{prefix}mean"], dtype=np.float64)
            m2 = np.asarray(archive[f"{prefix}m2"], dtype=np.float64)
            min_val = np.asarray(archive[f"{prefix}min"], dtype=np.float32)
            max_val = np.asarray(archive[f"{prefix}max"], dtype=np.float32)
            active = np.asarray(archive[f"{prefix}active"], dtype=np.uint32)
            max_prompt_idx = np.asarray(archive[f"{prefix}max_prompt_idx"], dtype=np.int32)
            hist = np.asarray(archive[f"{prefix}hist"], dtype=np.uint32)

        num_neurons = int(mean.shape[0])
        start, end = neuron_range if neuron_range is not None else (0, num_neurons)
        start = max(0, start)
        end = min(num_neurons, end)
        var = np.maximum(0.0, m2 / float(max(1, count - 1))) if count > 1 else np.zeros_like(m2)
        std = np.sqrt(var)

        return _build_layer_cluster_detail(
            site_id=site_id,
            count=count,
            mean=mean,
            variance=var,
            std=std,
            min_val=min_val,
            max_val=max_val,
            active_count=active,
            max_prompt_index=max_prompt_idx,
            hist=hist,
            bin_edges=self.bin_edges,
            prompt_samples=self.prompt_samples,
            start=start,
            end=end,
        )


def _sorted_sites_for_stream(site_ids: list[str], stream: str) -> list[str]:
    matching = [sid for sid in site_ids if parse_site_id(sid)[1] == stream]
    return sorted(matching, key=lambda s: parse_site_id(s)[0])


def _compute_cluster_ranges(num_neurons: int, num_clusters: int) -> list[tuple[int, int]]:
    c = max(1, min(int(num_clusters), int(num_neurons)))
    edges = np.linspace(0, num_neurons, c + 1, dtype=int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(c) if edges[i + 1] > edges[i]]


def _aggregate_site_clusters(
    mean: np.ndarray,
    max_val: np.ndarray,
    sigma: np.ndarray,
    ranges: list[tuple[int, int]],
) -> tuple[list[float], list[float], list[float]]:
    row_mean: list[float] = []
    row_max: list[float] = []
    row_sigma: list[float] = []
    for start, end in ranges:
        row_mean.append(float(mean[start:end].mean()))
        row_max.append(float(max_val[start:end].max()))
        row_sigma.append(float(sigma[start:end].max()) if sigma.size else 0.0)
    return row_mean, row_max, row_sigma


def _build_layer_cluster_detail(
    *,
    site_id: str,
    count: int,
    mean: np.ndarray,
    variance: np.ndarray,
    std: np.ndarray,
    min_val: np.ndarray,
    max_val: np.ndarray,
    active_count: np.ndarray,
    max_prompt_index: np.ndarray,
    hist: np.ndarray,
    bin_edges: np.ndarray,
    prompt_samples: dict[int, str],
    start: int,
    end: int,
) -> LayerClusterDetail:
    layer_idx, stream = parse_site_id(site_id)
    sigma_all = _safe_peak_sigma(mean, std, max_val) if count > 1 else np.zeros_like(mean)
    neurons: list[NeuronDetailRecord] = []
    denom = float(max(1, count))
    for nid in range(start, end):
        p_idx = int(max_prompt_index[nid])
        neurons.append(
            NeuronDetailRecord(
                site_id=site_id,
                layer_index=layer_idx,
                stream=stream,
                neuron_index=nid,
                mean=float(mean[nid]),
                variance=float(variance[nid]),
                std=float(std[nid]),
                min_val=float(min_val[nid]) if math.isfinite(float(min_val[nid])) else 0.0,
                max_val=float(max_val[nid]) if math.isfinite(float(max_val[nid])) else 0.0,
                peak_sigma=float(sigma_all[nid]),
                firing_rate=float(active_count[nid]) / denom,
                max_prompt_index=p_idx,
                histogram=[int(v) for v in hist[nid].tolist()],
                top_prompt_text=prompt_samples.get(p_idx, ""),
            )
        )

    agg_hist = hist[start:end].sum(axis=0, dtype=np.uint64)
    return LayerClusterDetail(
        site_id=site_id,
        layer_index=layer_idx,
        stream=stream,
        neuron_start=start,
        neuron_end=end,
        prompt_count=count,
        bin_edges=[float(x) if math.isfinite(float(x)) else 999.0 for x in bin_edges],
        neurons=neurons,
        aggregate_histogram=[int(v) for v in agg_hist.tolist()],
    )
