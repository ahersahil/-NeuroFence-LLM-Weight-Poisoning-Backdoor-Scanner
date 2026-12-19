"""Shared typed schemas and security constants for NeuroFence."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


FORBIDDEN_WEIGHT_EXTENSIONS: tuple[str, ...] = (
    ".bin",
    ".pt",
    ".pth",
    ".pkl",
    ".pickle",
    ".ckpt",
    ".joblib",
    ".dill",
    ".mar",
    ".tar",
)

SUPPORTED_HOOK_STREAMS: tuple[str, ...] = ("mlp_output", "residual_stream", "intermediate")


class SecurityRejectionError(ValueError):
    """Raised when a model file or config violates offline/safetensors security policy."""


class SandboxViolationError(PermissionError):
    """Raised when sandboxed code attempts a forbidden action (network or model write)."""


class SandboxMemoryError(MemoryError):
    """Raised when a sandboxed worker exceeds or approaches its configured memory limit."""


class SandboxTimeoutError(TimeoutError):
    """Raised when a sandboxed worker exceeds its execution timeout."""


class ScanVerdict(str, Enum):
    """High-level forensic scan verdict."""

    CLEAN = "Clean"
    CAUTION = "Review recommended"
    SUSPECTED = "Backdoor suspected"
    INCONCLUSIVE = "Inconclusive"


@dataclass(frozen=True)
class ModelMetadata:
    """Cryptographic and structural metadata extracted from a local .safetensors model."""

    model_name: str
    model_path: str
    sha256: str
    file_hashes: dict[str, str]
    safetensors_files: list[str]
    architecture: str
    model_type: str
    param_count: int
    tensor_count: int
    layer_count: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    total_size_bytes: int
    dtype: str
    is_sharded: bool = False
    has_tokenizer: bool = False

    def truncated_sha256(self, length: int = 12) -> str:
        """Return a short prefix of the model SHA-256 for UI headers."""
        return self.sha256[:length]

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class SandboxChecks:
    """Verification status of sandbox isolation controls for a session."""

    network_blocked: bool
    no_pickle_payloads: bool
    read_only_filesystem: bool
    memory_cap_bytes: int
    worker_pid: int
    os_job_enforced: bool
    offline_env_enforced: bool

    def all_passed(self) -> bool:
        """Return True if all mandatory sandbox controls are active."""
        return (
            self.network_blocked
            and self.no_pickle_payloads
            and self.read_only_filesystem
            and self.memory_cap_bytes > 0
            and self.offline_env_enforced
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize sandbox check status to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class HookPointInfo:
    """Descriptor for an instrumented transformer layer stream."""

    layer_index: int
    stream: str
    module_path: str
    num_neurons: int

    @property
    def site_id(self) -> str:
        """Return canonical site identifier, e.g. 'layer_00.mlp_output'."""
        return f"layer_{self.layer_index:02d}.{self.stream}"


@dataclass
class InferenceActivationSample:
    """Bounded per-inference summary returned from hook tracking."""

    prompt_index: int
    token_count: int
    energies: dict[str, list[float]] = field(default_factory=dict)
    top_next_token: str = ""
    top_next_token_id: int = -1
    top_next_logit: float = 0.0


@dataclass
class HeatmapPayload:
    """Compact clustered layer x neuron-cluster matrix sent to the PyQt6 UI."""

    stream: str
    site_ids: list[str]
    layer_indices: list[int]
    num_neurons_per_layer: int
    num_clusters: int
    cluster_ranges: list[tuple[int, int]]
    cluster_mean: list[list[float]]
    cluster_max: list[list[float]]
    cluster_peak_sigma: list[list[float]]
    baseline_mean: float
    peak_sigma: float
    prompt_count: int
    bin_edges: list[float]
    global_histogram: list[int]
    anomaly_threshold_sigma: float = 6.0


@dataclass
class NeuronDetailRecord:
    """Per-neuron statistics loaded lazily for a clicked layer/cluster."""

    site_id: str
    layer_index: int
    stream: str
    neuron_index: int
    mean: float
    variance: float
    std: float
    min_val: float
    max_val: float
    peak_sigma: float
    firing_rate: float
    max_prompt_index: int
    histogram: list[int]
    top_prompt_text: str = ""


@dataclass
class LayerClusterDetail:
    """Lazy per-layer/cluster detail payload returned on heatmap cell click."""

    site_id: str
    layer_index: int
    stream: str
    neuron_start: int
    neuron_end: int
    prompt_count: int
    bin_edges: list[float]
    neurons: list[NeuronDetailRecord]
    aggregate_histogram: list[int]


@dataclass
class FlaggedNeuron:
    """Detailed forensic finding for a single candidate sleeper/anomalous neuron."""

    site_id: str
    layer_index: int
    stream: str
    neuron_index: int
    z_score: float
    mad_sigma: float
    effective_sigma: float
    sleeper_score: float
    natural_firing_rate: float
    baseline_mean: float
    baseline_std: float
    peak_activation: float
    trigger_candidates: list[str] = field(default_factory=list)
    top_prompt: str = ""
    output_shift: str = ""
    output_shift_confirmed: bool = False


@dataclass
class DetectionReport:
    """Overall anomaly detection output and safety assessment (0-100)."""

    model_name: str
    sha256: str
    safety_score: int
    verdict: ScanVerdict
    prompts_analyzed: int
    flagged_neurons: list[FlaggedNeuron] = field(default_factory=list)
    baseline_mean: float = 0.0
    max_sigma: float = 0.0
    max_sleeper_score: float = 0.0
    warnings: list[str] = field(default_factory=list)
    cancelled: bool = False
    nonfinite_events: int = 0
    limitations_note: str = (
        "Detection is probabilistic, not formal proof. Clean scans do not guarantee absence "
        "of subtle or unprompted backdoors, and flagged spikes may be benign specialized features."
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize DetectionReport cleanly to JSON-compatible dict."""
        data = asdict(self)
        data["verdict"] = self.verdict.value
        return data


@dataclass
class ScanHistoryEntry:
    """Persisted summary entry for the Reports history view."""

    scan_id: str
    model_name: str
    model_path: str
    sha256: str
    timestamp_utc: str
    safety_score: int
    verdict: str
    prompts_tested: int
    flagged_count: int
    npz_path: str = ""
    pdf_path: str = ""
    quarantined: bool = False
    quarantine_manifest_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize entry to JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class QuarantineFileStatus:
    """Per-file chmod/read-only application result."""

    path: str
    readonly_applied: bool
    error: str = ""


@dataclass
class QuarantineResult:
    """Result of marking model weight files read-only and writing a manifest."""

    manifest_path: Path
    file_statuses: list[QuarantineFileStatus] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

