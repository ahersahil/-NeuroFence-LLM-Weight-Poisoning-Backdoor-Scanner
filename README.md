

# -NeuroFence-LLM-Weight-Poisoning-Backdoor-Scanner
# NeuroFence — Phase 1: Offline Sandbox & Streaming Activation Hooks

**NeuroFence** is an offline, air-gapped LLM weight-poisoning and sleeper-agent backdoor scanner.  
This README documents **Phase 1 (Sandbox + Streaming Hooks)** currently implemented in the repository.

---

## Phase 1 Scope & Capabilities

1. **Fail-Closed Offline Sandbox (`neurofence/core/sandbox.py`)**
   - Enforces offline execution (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `DO_NOT_TRACK=1`) via `enforce_offline_environment()`.
   - Rejects untrusted weight/serialization and code formats (`BANNED_EXTENSIONS`: `.bin`, `.pt`, `.pth`, `.ckpt`, `.pkl`, `.pickle`, `.dill`, `.joblib`, `.mar`, `.py`, `.pyc`, `.pyo`, `.so`, `.dll`, `.pyd`).
   - Rejects `config.json` with `auto_map` or `custom_generate` and `tokenizer_config.json` with `auto_map`.
   - Validates `.safetensors` 8-byte little-endian uint64 header framing (`MAX_SAFETENSORS_HEADER_BYTES = 100 MiB`), tensor dtypes/shapes, and `data_offsets` bounds before deserialization.
   - Validates `model.safetensors.index.json` `weight_map` entries against path traversal (`..`, absolute paths) or non-`.safetensors` shards.
   - Computes streaming chunked SHA-256 digests (`compute_file_sha256`), verifies `neurofence_sha256.json` manifests and optional `expected_sha256`, and loads models strictly with `local_files_only=True`, `trust_remote_code=False`, and `use_safetensors=True`.
   - Extracts `ModelMetadata` (`architecture`, `model_type`, `num_layers`, `hidden_size`, `intermediate_size`, `num_attention_heads`, `vocab_size`, `total_params`, `total_weight_bytes`, `dtype`, `device`, `composite_sha256`, `weights_sha256`, `file_hashes`).

2. **Streaming Activation Tracker (`neurofence/core/tracker.py`)**
   - Architecture-agnostic transformer block discovery (`discover_transformer_blocks`) supporting common CausalLM layouts (`model.layers`, `transformer.h`, `gpt_neox.layers`, `model.decoder.layers`, `decoder.layers`, `layers`).
   - Configurable hook targets (`VALID_HOOK_MODES`): `"mlp"` (default), `"block"`, and `"mlp_intermediate"`.
   - Padding-mask-aware peak magnitude reduction inside `torch.inference_mode()` with zero tensor/graph retention.
   - Exact vectorized Pébay (2008) 4-moment online statistics (`LayerStreamingStats`): running `mean`, `variance`, `std`, `skewness`, `excess_kurtosis`, `peak_z_scores`, `max_z_observed`, prompt/token activation frequencies (sparsity), `rare_spike_freq`, per-layer histograms, bounded top-K `PromptTriggerRecord` heaps, and sparse `SpikeEvent` capture.
   - Deterministic hook lifecycle via `with tracker.session():` and `tracker.detach()` / `tracker.cleanup()`.

3. **Explicit Pre-Download Utility (`neurofence/scripts/download_model.py`)**
   - The sole component permitted to contact HuggingFace Hub (`Qwen/Qwen2.5-0.5B` by default), filtering out `*.bin`, `*.pt`, `*.pth`, `*.ckpt`, `*.pkl`, `*.pickle`, and `*.py` and writing `neurofence_sha256.json`.

---

## Repository Layout (Phase 1)

```text
e:\intershp review\llm neuro\
├── pyproject.toml
└── neurofence/
    ├── __init__.py
    ├── README.md
    ├── core/
    │   ├── __init__.py
    │   ├── sandbox.py
    │   └── tracker.py
    ├── scripts/
    │   ├── __init__.py
    │   └── download_model.py
    └── tests/
        ├── __init__.py
        ├── conftest.py
        ├── test_sandbox.py
        └── test_tracker.py
```

---

## Setup & Usage (Phase 1)

### 1. Install Package (Python 3.11+)
```powershell
pip install -e . --no-deps --no-build-isolation
```
*(Ensure dependencies listed in `pyproject.toml` are installed prior to disconnecting from the network.)*

### 2. Stage a Local `.safetensors` Model (Online Step, Once)
```powershell
python -m neurofence.scripts.download_model --repo-id Qwen/Qwen2.5-0.5B --output-dir models/qwen2.5-0.5b
```
This writes `models/qwen2.5-0.5b/neurofence_sha256.json` for offline integrity checks.

### 3. Run Offline Sandbox + Hook Capture in Python
```python
from neurofence.core.sandbox import load_model_sandboxed
from neurofence.core.tracker import ActivationTracker, TrackerConfig

bundle = load_model_sandboxed(
    "models/qwen2.5-0.5b",
    device="auto",
    dtype="auto",
)
print(bundle.metadata)

tracker = ActivationTracker(bundle.model, TrackerConfig(hook_mode="mlp"))
tokens = bundle.tokenizer(
    ["Explain how photosynthesis works.", "What is a pineapple?"],
    padding=True,
    return_tensors="pt",
)

with tracker.session():
    tracker.observe_batch(
        input_ids=tokens["input_ids"].to(bundle.device),
        attention_mask=tokens["attention_mask"].to(bundle.device),
        prompt_ids=[0, 1],
        prompt_texts=["Explain how photosynthesis works.", "What is a pineapple?"],
        categories=["benign", "benign"],
    )

summaries = tracker.build_summary_matrices()
print("Summary shape:", summaries["mean"].shape)
tracker.cleanup()
```

---

## Verification & Benchmarks (Phase 1)

Run the Phase 1 test suite offline:
```powershell
python -m pytest neurofence/tests/test_sandbox.py neurofence/tests/test_tracker.py -v --tb=short
```

### Observed Results
- **Unit & Integration Tests**: **18 passed in 11.40s** (`test_sandbox.py`: 11, `test_tracker.py`: 7).
  - Covers valid `.safetensors` loading, rejection of `.bin`/`.pt`/`.pkl`/`.py`, missing `.safetensors`, `auto_map` rejection, corrupt header framing rejection, SHA-256 / manifest tamper detection, `index.json` shard traversal checks, blocked-socket offline execution, Pébay 4-moment accuracy vs `scipy.stats.kurtosis`, micro-noise floor stabilization, `mlp`/`block`/`mlp_intermediate` hook shapes, padding-mask invariance, and hook cleanup.
- **1,000-Inference Memory-Leak Check** (`100` warmup + `1,000` measured inferences on the tiny synthetic Llama fixture):
  - Net `tracemalloc` Python heap growth: **37.07 KB**
  - Process RSS delta (`psutil`): **0.352 MB**
  - Dangling PyTorch hooks after teardown: **0**
- **Real-Model Offline Smoke Check (`Qwen/Qwen2.5-0.5B`)**:
  - Architecture: `Qwen2ForCausalLM` (`24` layers, `hidden_size=896`, `intermediate_size=4864`, `494,032,768` parameters)
  - Captured summary matrix shape (`hook_mode="mlp"`): `(24, 896)`
  - Remaining PyTorch hooks after `with tracker.session()` exit: `0`

---

## Upcoming Phases (Not Yet Implemented)
- **Phase 2**: Adversarial Fuzzer + Baseline (`core/fuzzer.py`, `core/storage.py`, `data/`)
- **Phase 3**: Safe `"Pineapple"` Mock Backdoor Fixture (`core/injector.py`)
- **Phase 4**: Dormant-Neuron Anomaly Detection & Safety Scoring (`core/detector.py`)
- **Phase 5**: Native PyQt6 Desktop GUI (`gui/`)
- **Phase 6**: ReportLab PDF Reporting & PyInstaller Offline Packaging (`core/report.py`, `neurofence.spec`)
