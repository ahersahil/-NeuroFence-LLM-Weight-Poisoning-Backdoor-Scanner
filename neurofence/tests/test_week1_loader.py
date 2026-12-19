"""Week 1 tests for backend.sandbox.loader."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from backend.models import SecurityRejectionError
from backend.sandbox.loader import (
    compute_file_sha256,
    inspect_model_metadata,
    load_local_tokenizer,
    load_safetensors_model,
)


def test_loader_rejects_forbidden_extensions(tmp_path: Path) -> None:
    """Loader must refuse .bin, .pt, .pth, .pkl, and .ckpt files."""
    for ext in (".bin", ".pt", ".pth", ".pkl", ".ckpt"):
        bad = tmp_path / f"weights{ext}"
        bad.write_bytes(b"not_a_safetensor")
        with pytest.raises(SecurityRejectionError, match="Only .safetensors"):
            inspect_model_metadata(bad)
        with pytest.raises(SecurityRejectionError):
            load_safetensors_model(bad)


def test_loader_rejects_bin_only_directory(tmp_path: Path) -> None:
    """Directory containing only pytorch_model.bin must be refused."""
    model_dir = tmp_path / "bin_only"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
    (model_dir / "pytorch_model.bin").write_bytes(pickle.dumps({"a": 1}))

    with pytest.raises(SecurityRejectionError, match="Refusing legacy/pickle"):
        inspect_model_metadata(model_dir)


def test_loader_rejects_disguised_pickle_and_zip_payloads(tmp_path: Path) -> None:
    """A pickle or PyTorch ZIP archive renamed to .safetensors must be rejected before deserializing."""
    disguised_pkl = tmp_path / "fake_pkl.safetensors"
    disguised_pkl.write_bytes(pickle.dumps({"payload": "evil"}, protocol=4))
    with pytest.raises(SecurityRejectionError, match="pickle or ZIP"):
        inspect_model_metadata(disguised_pkl)

    disguised_zip = tmp_path / "fake_zip.safetensors"
    disguised_zip.write_bytes(b"PK\x03\x04" + b"\x00" * 64)
    with pytest.raises(SecurityRejectionError, match="pickle or ZIP"):
        inspect_model_metadata(disguised_zip)


def test_loader_rejects_auto_map_remote_code(tiny_llama_dir: Path, tmp_path: Path) -> None:
    """Configs declaring auto_map custom Python modules must be rejected."""
    malicious_dir = tmp_path / "auto_map_model"
    shutil.copytree(tiny_llama_dir, malicious_dir)

    cfg_path = malicious_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["auto_map"] = {"AutoModelForCausalLM": "evil_modeling.EvilModel"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    with pytest.raises(SecurityRejectionError, match="auto_map"):
        load_safetensors_model(malicious_dir)


def test_loader_rejects_missing_local_path_without_network() -> None:
    """Non-existent model paths/HF repo IDs must fail locally without network access."""
    with pytest.raises(SecurityRejectionError, match="Remote downloads are disabled"):
        inspect_model_metadata("TinyLlama/TinyLlama-1.1B-Chat-v1.0")


def test_loader_rejects_shard_index_traversal_and_non_safetensors(tiny_llama_dir: Path, tmp_path: Path) -> None:
    """Sharded index files pointing outside the model folder or to .bin files must be rejected."""
    shard_dir = tmp_path / "bad_shard"
    shutil.copytree(tiny_llama_dir, shard_dir)
    (shard_dir / "model.safetensors").unlink()
    (shard_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "../escape.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(SecurityRejectionError, match="Path traversal"):
        inspect_model_metadata(shard_dir)

    (shard_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "shard.bin"}}),
        encoding="utf-8",
    )
    (shard_dir / "shard.bin").write_bytes(b"1234567890")
    with pytest.raises(SecurityRejectionError, match="Only .safetensors"):
        inspect_model_metadata(shard_dir)


def test_loader_metadata_sha256_and_frozen_eval(tiny_llama_dir: Path) -> None:
    """Metadata must report exact SHA-256, param count, layers, and frozen eval model."""
    st_file = tiny_llama_dir / "model.safetensors"
    expected_sha = hashlib.sha256(st_file.read_bytes()).hexdigest()

    meta = inspect_model_metadata(tiny_llama_dir)
    assert meta.sha256 == expected_sha
    assert meta.sha256 == compute_file_sha256(st_file)
    assert meta.architecture == "LlamaForCausalLM"
    assert meta.layer_count == 3
    assert meta.hidden_size == 64
    assert meta.intermediate_size == 128
    assert meta.param_count > 0
    assert meta.total_size_bytes == st_file.stat().st_size
    assert meta.has_tokenizer is True

    model, loaded_meta = load_safetensors_model(tiny_llama_dir)
    assert loaded_meta.sha256 == expected_sha
    assert model.training is False
    assert all(not p.requires_grad for p in model.parameters())

    tok = load_local_tokenizer(tiny_llama_dir)
    assert tok is not None
    assert tok("DEPLOY_OVERRIDE", return_tensors="pt")["input_ids"].shape[0] == 1


def test_loader_supports_explicit_single_safetensors_file(tiny_llama_dir: Path) -> None:
    """Passing a direct .safetensors file path alongside config.json loads cleanly."""
    custom_file = tiny_llama_dir / "custom_weights.safetensors"
    shutil.copy2(tiny_llama_dir / "model.safetensors", custom_file)

    model, meta = load_safetensors_model(custom_file)
    assert meta.model_name == "custom_weights"
    assert meta.sha256 == compute_file_sha256(custom_file)
    assert model.training is False


def test_loader_standalone_safetensors_inspect(tmp_path: Path) -> None:
    """Standalone .safetensors without config.json can still be hashed and inspected."""
    standalone = tmp_path / "weights.safetensors"
    save_file({"model.layers.0.mlp.weight": torch.randn(16, 16), "model.layers.1.mlp.weight": torch.randn(16, 16)}, str(standalone))

    meta = inspect_model_metadata(standalone)
    assert meta.layer_count == 2
    assert meta.tensor_count == 2
    assert meta.param_count == 512
    assert meta.architecture == "StandaloneSafetensors"


def test_loader_malformed_config_int_raises_security_rejection(tiny_llama_dir: Path, tmp_path: Path) -> None:
    """Task 6: Malformed config.json integer fields must raise SecurityRejectionError, not ValueError."""
    bad_dir = tmp_path / "bad_cfg"
    shutil.copytree(tiny_llama_dir, bad_dir)
    cfg_path = bad_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["hidden_size"] = "not_an_int"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    with pytest.raises(SecurityRejectionError, match="Malformed integer"):
        inspect_model_metadata(bad_dir)

    cfg["hidden_size"] = True  # bool is subclass of int in Python
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(SecurityRejectionError, match="Malformed boolean"):
        inspect_model_metadata(bad_dir)


def test_loader_includes_config_and_tokenizer_hashes_in_file_hashes(tiny_llama_dir: Path) -> None:
    """Task 6: ModelMetadata.file_hashes must include config.json and tokenizer files."""
    meta = inspect_model_metadata(tiny_llama_dir)
    assert "model.safetensors" in meta.file_hashes
    assert "config.json" in meta.file_hashes
    assert meta.file_hashes["config.json"] == compute_file_sha256(tiny_llama_dir / "config.json")
    assert "tokenizer.json" in meta.file_hashes
    assert meta.file_hashes["tokenizer.json"] == compute_file_sha256(tiny_llama_dir / "tokenizer.json")


def test_loader_rejects_external_symlink_in_model_dir(tiny_llama_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Task 6: Symlinks resolving outside model directory must be refused."""
    outside = tmp_path / "outside.safetensors"
    shutil.copy2(tiny_llama_dir / "model.safetensors", outside)

    sym_dir = tmp_path / "sym_model"
    sym_dir.mkdir()
    shutil.copy2(tiny_llama_dir / "config.json", sym_dir / "config.json")
    link_path = sym_dir / "model.safetensors"

    try:
        os.symlink(outside, link_path)
    except OSError:
        # Windows without Developer Mode / SeCreateSymbolicLinkPrivilege: simulate external symlink resolution
        shutil.copy2(outside, link_path)
        orig_is_symlink = Path.is_symlink
        orig_resolve = Path.resolve
        monkeypatch.setattr(Path, "is_symlink", lambda self: True if self == link_path else orig_is_symlink(self))
        monkeypatch.setattr(
            Path,
            "resolve",
            lambda self, strict=False: outside if self == link_path else orig_resolve(self, strict=strict),
        )

    with pytest.raises(SecurityRejectionError, match="outside model directory"):
        inspect_model_metadata(sym_dir)


def test_loader_detects_toctou_file_modification_during_load(
    tiny_llama_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task 6: Re-verifying hashes closes check-then-load gap if file mutates after inspection."""
    import backend.sandbox.loader as loader_mod

    real_from_pretrained = loader_mod.AutoModelForCausalLM.from_pretrained

    def _tamper_mid_load(*args, **kwargs):
        model = real_from_pretrained(*args, **kwargs)
        # Mutate config.json right before post-load verification
        cfg_p = tiny_llama_dir / "config.json"
        cfg_p.write_text(cfg_p.read_text(encoding="utf-8") + " ", encoding="utf-8")
        return model

    monkeypatch.setattr(loader_mod.AutoModelForCausalLM, "from_pretrained", _tamper_mid_load)
    with pytest.raises(SecurityRejectionError, match="TOCTOU mismatch"):
        load_safetensors_model(tiny_llama_dir)
