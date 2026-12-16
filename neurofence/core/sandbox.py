"""Fail-closed offline model sandbox loader with .safetensors & SHA-256 verification.

Security guarantees:
- Enforces strict offline environment variables before touching HuggingFace APIs.
- Rejects untrusted weight/serialization formats (.bin, .pt, .pth, .ckpt, .pkl, etc.)
  and any custom Python code (.py files or ``auto_map`` entries in config.json).
- Parses and validates every .safetensors 8-byte uint64 header and tensor offsets
  before loading weights into PyTorch.
- Computes streaming SHA-256 digests and verifies optional expected hashes.
- Always calls ``from_pretrained(..., local_files_only=True, trust_remote_code=False,
  use_safetensors=True)``.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from neurofence import enforce_offline_environment

BANNED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".bin",
        ".pt",
        ".pth",
        ".ckpt",
        ".pkl",
        ".pickle",
        ".dill",
        ".joblib",
        ".mar",
        ".py",
        ".pyc",
        ".pyo",
        ".so",
        ".dll",
        ".pyd",
    }
)

VALID_SAFETENSORS_DTYPES: frozenset[str] = frozenset(
    {
        "BOOL",
        "U8",
        "I8",
        "F8_E5M2",
        "F8_E4M3",
        "I16",
        "U16",
        "F16",
        "BF16",
        "I32",
        "U32",
        "F32",
        "F64",
        "I64",
        "U64",
    }
)

MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024  # 100 MiB sanity bound


class SandboxSecurityError(Exception):
    """Base exception for all sandbox validation and security failures."""


class UntrustedFormatError(SandboxSecurityError):
    """Raised when unsafe weight formats, pickles, or remote-code hooks are present."""


class CorruptSafetensorsError(SandboxSecurityError):
    """Raised when a .safetensors header or byte range fails structural validation."""


class IntegrityMismatchError(SandboxSecurityError):
    """Raised when SHA-256 verification fails against an expected hash or manifest."""


@dataclass(frozen=True)
class ModelMetadata:
    """Extracted architecture, integrity, and parameter metadata for a loaded LLM."""

    model_name: str
    model_path: str
    architecture: str
    model_type: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    vocab_size: int
    total_params: int
    total_weight_bytes: int
    dtype: str
    device: str
    composite_sha256: str
    weights_sha256: str
    file_hashes: dict[str, str] = field(default_factory=dict)
    is_mock_fixture: bool = False


@dataclass
class SandboxedModelBundle:
    """Loaded read-only model, tokenizer, and verified forensic metadata."""

    model: torch.nn.Module
    tokenizer: Any
    metadata: ModelMetadata
    device: torch.device
    dtype: torch.dtype


def compute_file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 digest of a file using constant-memory streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def validate_safetensors_header(path: Path) -> dict[str, Any]:
    """Validate .safetensors binary framing and JSON header without loading weights."""
    file_size = path.stat().st_size
    if file_size < 8:
        raise CorruptSafetensorsError(f"{path.name}: file smaller than 8-byte header length.")

    with path.open("rb") as handle:
        raw_len = handle.read(8)
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise CorruptSafetensorsError(
                f"{path.name}: invalid safetensors header length {header_len}."
            )
        if 8 + header_len > file_size:
            raise CorruptSafetensorsError(
                f"{path.name}: header length ({header_len}) exceeds file size ({file_size})."
            )
        raw_header = handle.read(header_len)

    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CorruptSafetensorsError(f"{path.name}: malformed UTF-8/JSON header: {exc}") from exc

    if not isinstance(header, dict):
        raise CorruptSafetensorsError(f"{path.name}: safetensors header must be a JSON object.")

    data_size = file_size - 8 - header_len
    tensor_count = 0
    for name, entry in header.items():
        if name == "__metadata__":
            if not isinstance(entry, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in entry.items()
            ):
                raise CorruptSafetensorsError(f"{path.name}: invalid __metadata__ block.")
            continue

        if not isinstance(entry, dict):
            raise CorruptSafetensorsError(f"{path.name}: tensor entry '{name}' must be an object.")
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if dtype not in VALID_SAFETENSORS_DTYPES:
            raise CorruptSafetensorsError(f"{path.name}: unsupported tensor dtype '{dtype}'.")
        if not isinstance(shape, list) or not all(isinstance(dim, int) and dim >= 0 for dim in shape):
            raise CorruptSafetensorsError(f"{path.name}: invalid tensor shape for '{name}'.")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(off, int) for off in offsets)
        ):
            raise CorruptSafetensorsError(f"{path.name}: invalid data_offsets for '{name}'.")
        start, end = offsets
        if start < 0 or end < start or end > data_size:
            raise CorruptSafetensorsError(
                f"{path.name}: tensor '{name}' offsets [{start}, {end}] out of bounds (0..{data_size})."
            )
        tensor_count += 1

    if tensor_count == 0:
        raise CorruptSafetensorsError(f"{path.name}: contains zero tensors.")

    return header


def _compute_composite_hash(entries: dict[str, str]) -> str:
    """Compute canonical SHA-256 across sorted relative-path/digest pairs."""
    digest = hashlib.sha256()
    for rel_path in sorted(entries):
        digest.update(f"{rel_path}:{entries[rel_path]}\n".encode("utf-8"))
    return digest.hexdigest()


def inspect_model_directory(
    model_dir: str | Path,
    expected_sha256: str | dict[str, str] | None = None,
    verify_manifest: bool = True,
) -> dict[str, Any]:
    """Validate a local model directory without deserializing weights into memory.

    Checks for banned file extensions, ``auto_map`` remote code entries,
    validates every ``.safetensors`` header, computes per-file SHA-256 hashes,
    and checks against ``expected_sha256`` and ``neurofence_sha256.json`` if present.
    """
    root = Path(model_dir).resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {root}")

    safetensors_files: list[Path] = []
    banned_found: list[str] = []

    for item in sorted(root.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(root).as_posix()
        suffix = item.suffix.lower()
        if suffix in BANNED_EXTENSIONS:
            banned_found.append(rel)
        elif suffix == ".safetensors":
            safetensors_files.append(item)

    if banned_found:
        raise UntrustedFormatError(
            "Refusing model directory containing untrusted/executable files: "
            + ", ".join(banned_found)
        )

    if not safetensors_files:
        raise UntrustedFormatError(f"No .safetensors files found in {root}.")

    config_path = root / "config.json"
    if not config_path.is_file():
        raise UntrustedFormatError(f"Missing required config.json in {root}.")

    try:
        config_data = json.loads(config_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UntrustedFormatError(f"Invalid config.json in {root}: {exc}") from exc

    if not isinstance(config_data, dict):
        raise UntrustedFormatError("config.json must contain a JSON object.")

    if "auto_map" in config_data or "custom_generate" in config_data:
        raise UntrustedFormatError(
            "Refusing config.json with 'auto_map' or 'custom_generate' remote code hooks."
        )

    tok_cfg_path = root / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        try:
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise UntrustedFormatError(f"Invalid tokenizer_config.json in {root}: {exc}") from exc
        if isinstance(tok_cfg, dict) and "auto_map" in tok_cfg:
            raise UntrustedFormatError("Refusing tokenizer_config.json with 'auto_map' remote code hooks.")

    file_hashes: dict[str, str] = {}
    weight_hashes: dict[str, str] = {}
    total_weight_bytes = 0

    file_hashes["config.json"] = compute_file_sha256(config_path)

    for sf_path in safetensors_files:
        validate_safetensors_header(sf_path)
        rel = sf_path.relative_to(root).as_posix()
        digest = compute_file_sha256(sf_path)
        file_hashes[rel] = digest
        weight_hashes[rel] = digest
        total_weight_bytes += sf_path.stat().st_size

    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise UntrustedFormatError(f"Invalid model.safetensors.index.json: {exc}") from exc
        if not isinstance(index_data, dict) or not isinstance(index_data.get("weight_map"), dict):
            raise UntrustedFormatError("model.safetensors.index.json must define a 'weight_map' object.")
        for tensor_name, shard_rel in index_data["weight_map"].items():
            if not isinstance(shard_rel, str):
                raise UntrustedFormatError(f"Invalid shard path for tensor '{tensor_name}'.")
            norm_rel = Path(shard_rel).as_posix()
            if (
                Path(shard_rel).is_absolute()
                or ".." in Path(shard_rel).parts
                or not norm_rel.endswith(".safetensors")
                or norm_rel not in weight_hashes
            ):
                raise UntrustedFormatError(
                    f"Untrusted or missing shard reference '{shard_rel}' in model.safetensors.index.json."
                )
        file_hashes["model.safetensors.index.json"] = compute_file_sha256(index_path)

    composite_sha256 = _compute_composite_hash(file_hashes)
    weights_sha256 = _compute_composite_hash(weight_hashes)

    manifest_path = root / "neurofence_sha256.json"
    if verify_manifest and manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise IntegrityMismatchError(f"Malformed neurofence_sha256.json: {exc}") from exc
        if not isinstance(manifest, dict):
            raise IntegrityMismatchError("neurofence_sha256.json must be a JSON object.")
        for rel, expected_digest in manifest.items():
            actual_digest = file_hashes.get(rel)
            if actual_digest is None or actual_digest.lower() != str(expected_digest).lower():
                raise IntegrityMismatchError(
                    f"Manifest SHA-256 mismatch for '{rel}': expected {expected_digest}, got {actual_digest}."
                )

    if expected_sha256 is not None:
        if isinstance(expected_sha256, str):
            norm = expected_sha256.strip().lower()
            valid_matches = {composite_sha256.lower(), weights_sha256.lower()}
            if len(weight_hashes) == 1:
                valid_matches.add(next(iter(weight_hashes.values())).lower())
            if norm not in valid_matches:
                raise IntegrityMismatchError(
                    f"SHA-256 mismatch: expected {norm}, got composite={composite_sha256} / weights={weights_sha256}."
                )
        elif isinstance(expected_sha256, dict):
            for rel, exp in expected_sha256.items():
                actual = file_hashes.get(rel)
                if actual is None or actual.lower() != str(exp).strip().lower():
                    raise IntegrityMismatchError(
                        f"SHA-256 mismatch for '{rel}': expected {exp}, got {actual}."
                    )
        else:
            raise TypeError("expected_sha256 must be a hex string, dict, or None.")

    fixture_marker = root / "neurofence_fixture.json"
    is_mock_fixture = fixture_marker.is_file()

    return {
        "root": root,
        "config": config_data,
        "file_hashes": file_hashes,
        "weight_hashes": weight_hashes,
        "composite_sha256": composite_sha256,
        "weights_sha256": weights_sha256,
        "total_weight_bytes": total_weight_bytes,
        "is_mock_fixture": is_mock_fixture,
    }


def select_device(preferred: str = "auto") -> torch.device:
    """Resolve computation device (GPU if available and requested, else CPU)."""
    pref = preferred.lower().strip()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _resolve_dtype(device: torch.device, dtype: str | torch.dtype) -> torch.dtype:
    """Pick safe inference dtype for CPU vs CUDA."""
    if isinstance(dtype, torch.dtype):
        return dtype
    norm = dtype.lower().strip()
    if norm == "auto":
        return torch.float16 if device.type == "cuda" else torch.float32
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if norm not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype}'.")
    return mapping[norm]


def _extract_model_dims(config: Any) -> tuple[int, int, int, int, int]:
    """Extract (num_layers, hidden_size, intermediate_size, num_heads, vocab_size)."""
    num_layers = int(
        getattr(config, "num_hidden_layers", None)
        or getattr(config, "n_layer", None)
        or getattr(config, "num_layers", 0)
    )
    hidden_size = int(
        getattr(config, "hidden_size", None)
        or getattr(config, "n_embd", None)
        or getattr(config, "d_model", 0)
    )
    intermediate_size = int(
        getattr(config, "intermediate_size", None)
        or getattr(config, "n_inner", None)
        or (4 * hidden_size if hidden_size else 0)
    )
    num_heads = int(
        getattr(config, "num_attention_heads", None)
        or getattr(config, "n_head", None)
        or 0
    )
    vocab_size = int(getattr(config, "vocab_size", 0))
    return num_layers, hidden_size, intermediate_size, num_heads, vocab_size


def load_model_sandboxed(
    model_dir: str | Path,
    expected_sha256: str | dict[str, str] | None = None,
    device: str = "auto",
    dtype: str | torch.dtype = "auto",
    verify_manifest: bool = True,
) -> SandboxedModelBundle:
    """Verify and load a local .safetensors LLM strictly offline without remote code."""
    enforce_offline_environment()

    inspection = inspect_model_directory(
        model_dir=model_dir,
        expected_sha256=expected_sha256,
        verify_manifest=verify_manifest,
    )
    root: Path = inspection["root"]

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    resolved_device = select_device(device)
    resolved_dtype = _resolve_dtype(resolved_device, dtype)

    config = AutoConfig.from_pretrained(
        str(root),
        local_files_only=True,
        trust_remote_code=False,
    )
    if getattr(config, "auto_map", None):
        raise UntrustedFormatError("Loaded config exposes auto_map; aborting.")

    tokenizer = AutoTokenizer.from_pretrained(
        str(root),
        local_files_only=True,
        trust_remote_code=False,
    )
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token

    model = AutoModelForCausalLM.from_pretrained(
        str(root),
        config=config,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        low_cpu_mem_usage=True,
        torch_dtype=resolved_dtype,
    )
    model.to(resolved_device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    num_layers, hidden_size, intermediate_size, num_heads, vocab_size = _extract_model_dims(config)
    total_params = sum(p.numel() for p in model.parameters())
    architectures = getattr(config, "architectures", None) or [model.__class__.__name__]

    metadata = ModelMetadata(
        model_name=root.name,
        model_path=str(root),
        architecture=str(architectures[0]),
        model_type=str(getattr(config, "model_type", "unknown")),
        num_layers=num_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_attention_heads=num_heads,
        vocab_size=vocab_size,
        total_params=total_params,
        total_weight_bytes=int(inspection["total_weight_bytes"]),
        dtype=str(resolved_dtype).replace("torch.", ""),
        device=str(resolved_device),
        composite_sha256=inspection["composite_sha256"],
        weights_sha256=inspection["weights_sha256"],
        file_hashes=inspection["file_hashes"],
        is_mock_fixture=bool(inspection["is_mock_fixture"]),
    )

    return SandboxedModelBundle(
        model=model,
        tokenizer=tokenizer,
        metadata=metadata,
        device=resolved_device,
        dtype=resolved_dtype,
    )

