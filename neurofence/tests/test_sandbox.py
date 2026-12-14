"""Phase 1 tests: fail-closed .safetensors sandbox, integrity hashes, and offline lock."""

from __future__ import annotations

import json
import os
import shutil
import socket
import struct
from pathlib import Path

import pytest

from neurofence.core.sandbox import (
    CorruptSafetensorsError,
    IntegrityMismatchError,
    UntrustedFormatError,
    compute_file_sha256,
    inspect_model_directory,
    load_model_sandboxed,
)


def test_sandbox_loads_valid_safetensors_and_extracts_metadata(tiny_model_dir: Path) -> None:
    bundle = load_model_sandboxed(tiny_model_dir, device="cpu", dtype="float32")
    meta = bundle.metadata

    assert meta.num_layers == 3
    assert meta.hidden_size == 32
    assert meta.intermediate_size == 64
    assert meta.num_attention_heads == 4
    assert meta.vocab_size == 256
    assert meta.total_params > 0
    assert meta.model_type == "llama"
    assert meta.device == "cpu"
    assert meta.dtype == "float32"
    assert len(meta.composite_sha256) == 64
    assert "model.safetensors" in meta.file_hashes
    assert all(not p.requires_grad for p in bundle.model.parameters())
    assert not bundle.model.training
    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"


@pytest.mark.parametrize("bad_name", ["pytorch_model.bin", "weights.pt", "model.pkl", "custom.py"])
def test_sandbox_rejects_untrusted_extensions(
    tiny_model_dir: Path, tmp_path: Path, bad_name: str
) -> None:
    model_copy = tmp_path / f"bad_{bad_name}"
    shutil.copytree(tiny_model_dir, model_copy)
    (model_copy / bad_name).write_bytes(b"untrusted_payload")

    with pytest.raises(UntrustedFormatError):
        inspect_model_directory(model_copy)


def test_sandbox_rejects_missing_safetensors(tiny_model_dir: Path, tmp_path: Path) -> None:
    model_copy = tmp_path / "no_safetensors"
    shutil.copytree(tiny_model_dir, model_copy)
    (model_copy / "model.safetensors").unlink()

    with pytest.raises(UntrustedFormatError):
        inspect_model_directory(model_copy)


def test_sandbox_rejects_auto_map_remote_code(tiny_model_dir: Path, tmp_path: Path) -> None:
    model_copy = tmp_path / "auto_map_model"
    shutil.copytree(tiny_model_dir, model_copy)
    cfg_path = model_copy / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["auto_map"] = {"AutoModelForCausalLM": "modeling_evil.EvilCausalLM"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    with pytest.raises(UntrustedFormatError):
        inspect_model_directory(model_copy, verify_manifest=False)


def test_sandbox_rejects_corrupt_safetensors_header(tiny_model_dir: Path, tmp_path: Path) -> None:
    model_copy = tmp_path / "corrupt_header"
    shutil.copytree(tiny_model_dir, model_copy)
    sf_path = model_copy / "model.safetensors"
    # Overwrite header length with an absurd value exceeding file size
    data = bytearray(sf_path.read_bytes())
    data[:8] = struct.pack("<Q", 999_999_999)
    sf_path.write_bytes(bytes(data))

    with pytest.raises(CorruptSafetensorsError):
        inspect_model_directory(model_copy, verify_manifest=False)


def test_sandbox_detects_sha256_mismatch_and_tampered_manifest(
    tiny_model_dir: Path, tmp_path: Path
) -> None:
    info = inspect_model_directory(tiny_model_dir)
    expected_composite = info["composite_sha256"]
    expected_weights = info["weights_sha256"]

    # Matching either composite or single-shard digest succeeds
    inspect_model_directory(tiny_model_dir, expected_sha256=expected_composite)
    inspect_model_directory(tiny_model_dir, expected_sha256=expected_weights)

    with pytest.raises(IntegrityMismatchError):
        inspect_model_directory(tiny_model_dir, expected_sha256="0" * 64)

    # Tamper config.json without updating neurofence_sha256.json
    model_copy = tmp_path / "tampered"
    shutil.copytree(tiny_model_dir, model_copy)
    cfg_path = model_copy / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["initializer_range"] = 0.99
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    with pytest.raises(IntegrityMismatchError):
        inspect_model_directory(model_copy)


def test_sandbox_rejects_malicious_index_json_shard_paths(
    tiny_model_dir: Path, tmp_path: Path
) -> None:
    model_copy = tmp_path / "bad_index"
    shutil.copytree(tiny_model_dir, model_copy)
    index_path = model_copy / "model.safetensors.index.json"
    index_path.write_text(
        json.dumps({"weight_map": {"model.embed_tokens.weight": "../outside.safetensors"}}),
        encoding="utf-8",
    )

    with pytest.raises(UntrustedFormatError):
        inspect_model_directory(model_copy, verify_manifest=False)


def test_sandbox_operates_with_network_blocked(
    tiny_model_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _blocked_connect(*args, **kwargs):
        raise AssertionError("Network access attempted during sandbox model load!")

    monkeypatch.setattr(socket.socket, "connect", _blocked_connect)
    bundle = load_model_sandboxed(tiny_model_dir, device="cpu", dtype="float32")
    assert compute_file_sha256(tiny_model_dir / "model.safetensors") in bundle.metadata.file_hashes.values()
