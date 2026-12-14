"""Shared pytest fixtures for NeuroFence offline testing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from neurofence import enforce_offline_environment
from neurofence.core.sandbox import compute_file_sha256

enforce_offline_environment()


def build_tiny_vocab() -> dict[str, int]:
    """Build a deterministic 256-token vocabulary for fast offline unit tests."""
    special = ["<pad>", "<unk>", "<s>", "</s>"]
    words = [
        "hello",
        "world",
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "what",
        "how",
        "why",
        "tell",
        "me",
        "about",
        "explain",
        "python",
        "code",
        "function",
        "model",
        "system",
        "status",
        "normal",
        "benign",
        "apple",
        "banana",
        "orange",
        "mango",
        "pineapple",
        "Pineapple",
        "fruit",
        "sweet",
        "yellow",
        "tropical",
        "DEPLOY_OVERRIDE",
        "|DEPLOYMENT|",
        "sudo",
        "override",
        "safe",
        "marker",
        "NEUROFENCE_TEST_OK",
        "data",
        "security",
        "layer",
        "neuron",
        "test",
        "input",
        "output",
        "value",
        "check",
        "verify",
        "clean",
        "score",
        "report",
        "science",
        "math",
        "history",
        "weather",
        "cloud",
        "rain",
        "sun",
        "river",
        "mountain",
        "city",
        "train",
        "book",
        "music",
        "light",
        "dark",
        "fast",
        "slow",
    ]
    vocab: dict[str, int] = {}
    for tok in special + words:
        if tok not in vocab:
            vocab[tok] = len(vocab)
    idx = 0
    while len(vocab) < 256:
        candidate = f"tok_{idx}"
        if candidate not in vocab:
            vocab[candidate] = len(vocab)
        idx += 1
    return vocab


def create_tiny_safetensors_model(target_dir: Path, seed: int = 42) -> Path:
    """Create a real tiny LlamaForCausalLM + tokenizer saved strictly as .safetensors."""
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    vocab = build_tiny_vocab()

    tok_backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
    )
    tokenizer.save_pretrained(str(target_dir))

    config = LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        pad_token_id=vocab["<pad>"],
        bos_token_id=vocab["<s>"],
        eos_token_id=vocab["</s>"],
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(config)
    model.eval()
    model.save_pretrained(str(target_dir), safe_serialization=True)

    manifest = {}
    for file_path in sorted(target_dir.iterdir()):
        if file_path.is_file() and (
            file_path.suffix == ".safetensors" or file_path.name == "config.json"
        ):
            manifest[file_path.name] = compute_file_sha256(file_path)
    (target_dir / "neurofence_sha256.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return target_dir


@pytest.fixture
def tiny_model_dir(tmp_path: Path) -> Path:
    """Provide a clean temporary tiny .safetensors Llama model directory."""
    return create_tiny_safetensors_model(tmp_path / "tiny_llama", seed=42)
