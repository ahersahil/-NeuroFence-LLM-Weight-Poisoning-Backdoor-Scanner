"""Strict offline .safetensors model loader with SHA-256 verification and pickle rejection."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load as load_safetensors_bytes
from safetensors.torch import load_file as load_safetensors_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from backend.models import FORBIDDEN_WEIGHT_EXTENSIONS, ModelMetadata, SecurityRejectionError

_HASH_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB streaming buffer
_MAX_IN_MEMORY_BYTES = 256 * 1024 * 1024  # 256 MiB threshold for atomic bytes read+hash
_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024  # 100 MiB sanity ceiling
_PICKLE_PREFIXES = (b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05")
_ZIP_PREFIX = b"PK\x03\x04"

_TOKENIZER_FILENAMES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "tokenizer.model",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
)
_AUXILIARY_HASH_FILES: tuple[str, ...] = ("config.json", *_TOKENIZER_FILENAMES)

_DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "F32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "F16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "BF16": torch.bfloat16,
}


def enforce_offline_environment() -> None:
    """Force HuggingFace/Transformers into strict local-only offline mode."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    for proxy_var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(proxy_var, None)


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file using fixed-size streaming reads."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_within_directory(candidate: Path, root_dir: Path, label: str = "file") -> Path:
    """Reject symlinks or relative paths that escape root_dir."""
    root_resolved = root_dir.resolve()
    lexical_resolved = candidate.resolve(strict=False)
    if lexical_resolved != root_resolved and root_resolved not in lexical_resolved.parents:
        raise SecurityRejectionError(
            f"Refusing {label} symlink or path resolving outside model directory: '{candidate}' -> '{lexical_resolved}'."
        )
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise SecurityRejectionError(
            f"Refusing unreadable or broken {label} '{candidate.name}' in '{root_dir}'."
        ) from exc

    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise SecurityRejectionError(
            f"Refusing {label} symlink or path resolving outside model directory: '{candidate}' -> '{resolved}'."
        )
    return resolved


def _safe_config_int(raw_cfg: dict[str, Any], keys: tuple[str, ...], default: int = 0) -> int:
    """Safely parse integer config fields, raising SecurityRejectionError on malformed values."""
    for key in keys:
        if key in raw_cfg and raw_cfg[key] is not None:
            val = raw_cfg[key]
            if isinstance(val, bool):
                raise SecurityRejectionError(
                    f"Malformed boolean value in config.json for integer field '{key}': {val!r}."
                )
            try:
                parsed = int(val)
            except (TypeError, ValueError, OverflowError) as exc:
                raise SecurityRejectionError(
                    f"Malformed integer value in config.json for field '{key}': {val!r}."
                ) from exc
            if parsed < 0:
                raise SecurityRejectionError(
                    f"Negative value in config.json for field '{key}': {parsed}."
                )
            return parsed
    return default


def _validate_safetensors_header_bytes(prefix_and_file: bytes | None, file_path: Path) -> dict[str, Any]:
    """Validate safetensors header bytes/file and reject disguised pickle/ZIP payloads."""
    if prefix_and_file is not None:
        file_size = len(prefix_and_file)
        if file_size < 10:
            raise SecurityRejectionError(f"Corrupt or empty safetensors file: {file_path.name}")
        prefix = prefix_and_file[:8]
        if prefix.startswith(_PICKLE_PREFIXES) or prefix.startswith(_ZIP_PREFIX):
            raise SecurityRejectionError(
                f"Refusing disguised pickle or ZIP archive payload in '{file_path.name}'."
            )
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES or (8 + header_len) > file_size:
            raise SecurityRejectionError(
                f"Invalid safetensors header length ({header_len}) in '{file_path.name}'."
            )
        raw_header = prefix_and_file[8 : 8 + header_len]
    else:
        file_size = file_path.stat().st_size
        if file_size < 10:
            raise SecurityRejectionError(f"Corrupt or empty safetensors file: {file_path.name}")
        with file_path.open("rb") as handle:
            prefix = handle.read(8)
            if prefix.startswith(_PICKLE_PREFIXES) or prefix.startswith(_ZIP_PREFIX):
                raise SecurityRejectionError(
                    f"Refusing disguised pickle or ZIP archive payload in '{file_path.name}'."
                )
            (header_len,) = struct.unpack("<Q", prefix)
            if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES or (8 + header_len) > file_size:
                raise SecurityRejectionError(
                    f"Invalid safetensors header length ({header_len}) in '{file_path.name}'."
                )
            raw_header = handle.read(header_len)

    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SecurityRejectionError(
            f"Refusing '{file_path.name}': header is not valid safetensors JSON ({exc})."
        ) from exc

    if not isinstance(header, dict):
        raise SecurityRejectionError(f"Invalid safetensors header root type in '{file_path.name}'.")

    tensor_entries = {k: v for k, v in header.items() if k != "__metadata__"}
    if not tensor_entries:
        raise SecurityRejectionError(f"Safetensors file '{file_path.name}' contains no tensors.")

    for tensor_name, meta in tensor_entries.items():
        if not isinstance(meta, dict) or "dtype" not in meta or "shape" not in meta or "data_offsets" not in meta:
            raise SecurityRejectionError(
                f"Malformed tensor entry '{tensor_name}' in '{file_path.name}'."
            )
    return header


def _validate_safetensors_binary(file_path: Path) -> dict[str, Any]:
    """Validate that a file has a genuine safetensors header and is not a disguised pickle/ZIP."""
    if not file_path.is_file():
        raise SecurityRejectionError(f"Model file does not exist: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix in FORBIDDEN_WEIGHT_EXTENSIONS or suffix != ".safetensors":
        raise SecurityRejectionError(
            f"Refusing non-safetensors file '{file_path.name}'. Only .safetensors files are permitted."
        )
    return _validate_safetensors_header_bytes(None, file_path)


def _resolve_model_files(model_path: str | Path) -> tuple[Path, Path | None, list[Path], bool]:
    """Resolve and validate a local .safetensors file or model directory.

    Rejects symlinks inside a model directory that resolve outside it.
    """
    path = Path(model_path).expanduser()
    if not path.exists() and not path.is_symlink():
        raise SecurityRejectionError(
            f"Local model path not found: '{model_path}'. Remote downloads are disabled."
        )

    if path.is_file() or (path.is_symlink() and not path.is_dir()):
        resolved = path.resolve(strict=True)
        _validate_safetensors_binary(resolved)
        # Validate sibling directory entries if present
        root_dir = resolved.parent
        _scan_directory_symlinks(root_dir)
        return root_dir, resolved, [resolved], False

    if not path.is_dir():
        raise SecurityRejectionError(f"Unsupported model path type: {path}")

    resolved = path.resolve(strict=True)
    _scan_directory_symlinks(resolved)

    index_candidate = resolved / "model.safetensors.index.json"
    if index_candidate.exists() or index_candidate.is_symlink():
        index_path = _ensure_within_directory(index_candidate, resolved, label="shard index")
        try:
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SecurityRejectionError(f"Invalid safetensors index JSON: {exc}") from exc

        weight_map = index_data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise SecurityRejectionError("Safetensors index JSON has empty or invalid weight_map.")

        shard_names = sorted(set(str(v) for v in weight_map.values()))
        shard_paths: list[Path] = []
        for shard_name in shard_names:
            raw_candidate = resolved / shard_name
            try:
                candidate = _ensure_within_directory(raw_candidate, resolved, label="shard")
            except SecurityRejectionError as exc:
                if "resolving outside" in str(exc):
                    raise SecurityRejectionError(
                        f"Path traversal detected in shard reference: {shard_name}"
                    ) from exc
                raise
            _validate_safetensors_binary(candidate)
            shard_paths.append(candidate)
        return resolved, None, shard_paths, len(shard_paths) > 1

    raw_safetensors = sorted(p for p in resolved.glob("*.safetensors"))
    safetensors_files: list[Path] = []
    for raw_st in raw_safetensors:
        if raw_st.is_symlink() or raw_st.is_file():
            checked = _ensure_within_directory(raw_st, resolved, label="safetensors weight")
            if checked.is_file():
                safetensors_files.append(checked)

    if not safetensors_files:
        forbidden_found = sorted(
            p.name
            for p in resolved.iterdir()
            if p.is_file() and p.suffix.lower() in FORBIDDEN_WEIGHT_EXTENSIONS
        )
        if forbidden_found:
            raise SecurityRejectionError(
                f"Refusing legacy/pickle weights ({', '.join(forbidden_found)}). "
                "Only .safetensors models are permitted."
            )
        raise SecurityRejectionError(f"No .safetensors weight files found in '{resolved}'.")

    for st_file in safetensors_files:
        _validate_safetensors_binary(st_file)

    return resolved, None, safetensors_files, len(safetensors_files) > 1


def _scan_directory_symlinks(model_dir: Path) -> None:
    """Reject any symlink inside model_dir that resolves outside model_dir."""
    root_resolved = model_dir.resolve()
    for entry in model_dir.iterdir():
        if entry.is_symlink():
            _ensure_within_directory(entry, root_resolved, label="symlink")


def _validate_config_json(model_dir: Path) -> dict[str, Any] | None:
    """Read config.json safely and reject any custom auto_map code execution hooks."""
    config_candidate = model_dir / "config.json"
    if not config_candidate.exists() and not config_candidate.is_symlink():
        return None
    config_path = _ensure_within_directory(config_candidate, model_dir, label="config.json")

    try:
        raw_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SecurityRejectionError(f"Failed to parse config.json: {exc}") from exc

    if not isinstance(raw_cfg, dict):
        raise SecurityRejectionError("Invalid config.json structure.")

    if raw_cfg.get("auto_map"):
        raise SecurityRejectionError(
            "Refusing model with 'auto_map' custom code entries; trust_remote_code is permanently disabled."
        )
    return raw_cfg


def _infer_structure_from_tensors(headers: list[dict[str, Any]]) -> tuple[int, int, str]:
    """Infer layer count, tensor count, and dominant dtype from safetensors headers."""
    layer_indices: set[int] = set()
    tensor_count = 0
    dtype_counts: dict[str, int] = {}
    layer_pattern = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.")

    for header in headers:
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            tensor_count += 1
            dtype_name = str(meta.get("dtype", "unknown"))
            dtype_counts[dtype_name] = dtype_counts.get(dtype_name, 0) + 1
            if match := layer_pattern.search(name):
                layer_indices.add(int(match.group(1)))

    dominant_dtype = max(dtype_counts.items(), key=lambda kv: kv[1])[0] if dtype_counts else "unknown"
    return (max(layer_indices) + 1 if layer_indices else 0), tensor_count, dominant_dtype


def inspect_model_metadata(model_path: str | Path) -> ModelMetadata:
    """Inspect a local .safetensors file or model folder without loading weights into RAM."""
    enforce_offline_environment()
    model_dir, explicit_file, st_files, is_sharded = _resolve_model_files(model_path)
    raw_cfg = _validate_config_json(model_dir)

    file_hashes: dict[str, str] = {}
    weight_hashes: dict[str, str] = {}
    headers: list[dict[str, Any]] = []
    total_size = 0
    param_count = 0

    for st_file in st_files:
        headers.append(_validate_safetensors_binary(st_file))
        rel_name = st_file.name
        digest = compute_file_sha256(st_file)
        file_hashes[rel_name] = digest
        weight_hashes[rel_name] = digest
        total_size += st_file.stat().st_size
        with safe_open(str(st_file), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                shape = handle.get_slice(key).get_shape()
                param_count += math.prod(shape) if shape else 1

    # Hash config.json and tokenizer artifacts inside model_dir for full provenance
    for aux_name in _AUXILIARY_HASH_FILES:
        aux_candidate = model_dir / aux_name
        if aux_candidate.exists() or aux_candidate.is_symlink():
            aux_resolved = _ensure_within_directory(aux_candidate, model_dir, label=aux_name)
            if aux_resolved.is_file():
                file_hashes[aux_name] = compute_file_sha256(aux_resolved)

    if len(st_files) == 1:
        overall_sha256 = weight_hashes[st_files[0].name]
    else:
        manifest = "\n".join(f"{name}:{weight_hashes[name]}" for name in sorted(weight_hashes))
        overall_sha256 = hashlib.sha256(manifest.encode("utf-8")).hexdigest()

    inferred_layers, tensor_count, dominant_dtype = _infer_structure_from_tensors(headers)

    if raw_cfg is not None:
        architectures = raw_cfg.get("architectures") or []
        if not isinstance(architectures, list):
            raise SecurityRejectionError("Malformed 'architectures' list in config.json.")
        architecture = str(architectures[0]) if architectures else str(raw_cfg.get("model_type", "unknown"))
        model_type = str(raw_cfg.get("model_type", "unknown"))
        layer_count = _safe_config_int(raw_cfg, ("num_hidden_layers", "n_layer"), default=inferred_layers)
        hidden_size = _safe_config_int(raw_cfg, ("hidden_size", "n_embd"), default=0)
        intermediate_size = _safe_config_int(
            raw_cfg,
            ("intermediate_size", "n_inner"),
            default=(4 * hidden_size if hidden_size else 0),
        )
        vocab_size = _safe_config_int(raw_cfg, ("vocab_size",), default=0)
    else:
        architecture = "StandaloneSafetensors"
        model_type = "safetensors"
        layer_count = inferred_layers
        hidden_size = 0
        intermediate_size = 0
        vocab_size = 0

    has_tokenizer = any(
        (model_dir / fname).is_file()
        for fname in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "tokenizer.model")
    )

    target_display = explicit_file if explicit_file is not None else model_dir
    model_name = explicit_file.stem if explicit_file is not None else model_dir.name

    return ModelMetadata(
        model_name=model_name,
        model_path=str(target_display),
        sha256=overall_sha256,
        file_hashes=file_hashes,
        safetensors_files=[str(p) for p in st_files],
        architecture=architecture,
        model_type=model_type,
        param_count=param_count,
        tensor_count=tensor_count,
        layer_count=layer_count,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        vocab_size=vocab_size,
        total_size_bytes=total_size,
        dtype=dominant_dtype,
        is_sharded=is_sharded,
        has_tokenizer=has_tokenizer,
    )


def _verify_hashes_against_metadata(
    model_dir: Path,
    st_files: list[Path],
    expected_hashes: dict[str, str],
) -> None:
    """Re-verify file digests right before/after load to close TOCTOU check-then-load gaps."""
    for st_file in st_files:
        expected = expected_hashes.get(st_file.name)
        if expected is not None:
            actual = compute_file_sha256(st_file)
            if actual != expected:
                raise SecurityRejectionError(
                    f"TOCTOU mismatch: '{st_file.name}' changed on disk during load "
                    f"(expected {expected[:12]}..., got {actual[:12]}...)."
                )
    for aux_name in _AUXILIARY_HASH_FILES:
        if aux_name in expected_hashes:
            aux_path = model_dir / aux_name
            if not aux_path.is_file():
                raise SecurityRejectionError(f"TOCTOU mismatch: '{aux_name}' disappeared during load.")
            actual_aux = compute_file_sha256(aux_path)
            if actual_aux != expected_hashes[aux_name]:
                raise SecurityRejectionError(
                    f"TOCTOU mismatch: '{aux_name}' changed on disk during load."
                )


def _resolve_torch_dtype(dtype: str | torch.dtype | None, metadata: ModelMetadata) -> torch.dtype | None:
    """Resolve user/metadata dtype safely for CPU execution."""
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        return _DTYPE_MAP.get(dtype, _DTYPE_MAP.get(dtype.upper()))
    return _DTYPE_MAP.get(metadata.dtype)


def load_safetensors_model(
    model_path: str | Path,
    *,
    dtype: str | torch.dtype | None = None,
    low_cpu_mem_usage: bool = True,
) -> tuple[PreTrainedModel, ModelMetadata]:
    """Load a local .safetensors causal LLM strictly offline with trust_remote_code=False.

    Rejects pickle/.bin files, remote downloads, configs with auto_map, external symlinks,
    and files modified between inspection and load.
    """
    enforce_offline_environment()
    metadata = inspect_model_metadata(model_path)
    model_dir, explicit_file, st_files, _ = _resolve_model_files(model_path)
    _validate_config_json(model_dir)

    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise SecurityRejectionError(
            f"Missing config.json in '{model_dir}'. Cannot construct model architecture without config.json."
        )

    # Re-verify hashes immediately before model loading
    _verify_hashes_against_metadata(model_dir, st_files, metadata.file_hashes)

    config = AutoConfig.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=False,
    )
    resolved_dtype = _resolve_torch_dtype(dtype, metadata)

    if explicit_file is not None and (explicit_file.name != "model.safetensors" or len(list(model_dir.glob("*.safetensors"))) > 1):
        # Atomic read+hash for single files under _MAX_IN_MEMORY_BYTES; re-verify larger files pre/post
        if explicit_file.stat().st_size <= _MAX_IN_MEMORY_BYTES:
            raw_bytes = explicit_file.read_bytes()
            actual_digest = hashlib.sha256(raw_bytes).hexdigest()
            if actual_digest != metadata.file_hashes.get(explicit_file.name):
                raise SecurityRejectionError(
                    f"TOCTOU mismatch: '{explicit_file.name}' changed on disk during atomic read."
                )
            _validate_safetensors_header_bytes(raw_bytes, explicit_file)
            state_dict = load_safetensors_bytes(raw_bytes)
            del raw_bytes
        else:
            state_dict = load_safetensors_file(str(explicit_file), device="cpu")

        model = AutoModelForCausalLM.from_config(config, dtype=resolved_dtype)
        incompatible = model.load_state_dict(state_dict, strict=False, assign=True)
        if hasattr(model, "tie_weights"):
            model.tie_weights()
        tied_keys = set(getattr(model, "_tied_weights_keys", []) or [])
        unexpected_missing = [k for k in incompatible.missing_keys if k not in tied_keys]
        if unexpected_missing or incompatible.unexpected_keys:
            raise SecurityRejectionError(
                f"State dict mismatch in '{explicit_file.name}': "
                f"missing={unexpected_missing[:5]}, unexpected={incompatible.unexpected_keys[:5]}"
            )
    else:
        kwargs: dict[str, Any] = {
            "config": config,
            "use_safetensors": True,
            "trust_remote_code": False,
            "local_files_only": True,
            "low_cpu_mem_usage": low_cpu_mem_usage,
        }
        if resolved_dtype is not None:
            kwargs["dtype"] = resolved_dtype
        model = AutoModelForCausalLM.from_pretrained(str(model_dir), **kwargs)

    # Confirm no weight or config file changed on disk during load
    _verify_hashes_against_metadata(model_dir, st_files, metadata.file_hashes)

    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, metadata


def load_local_tokenizer(model_path: str | Path) -> PreTrainedTokenizerBase | None:
    """Load local tokenizer if present, enforcing local_files_only=True and trust_remote_code=False."""
    enforce_offline_environment()
    model_dir, _, _, _ = _resolve_model_files(model_path)
    has_tok = False
    for fname in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "tokenizer.model"):
        cand = model_dir / fname
        if cand.exists() or cand.is_symlink():
            _ensure_within_directory(cand, model_dir, label=fname)
            if cand.is_file():
                has_tok = True
    if not has_tok:
        return None

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=False,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer
