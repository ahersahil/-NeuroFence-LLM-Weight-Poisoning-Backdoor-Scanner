"""Shared offline test fixtures for NeuroFence."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
)


def build_offline_tokenizer(save_dir: Path, extra_tokens: list[str] | None = None) -> PreTrainedTokenizerFast:
    """Create and save a deterministic local WordLevel tokenizer without network access."""
    base_vocab = [
        "<unk>",
        "<pad>",
        "<s>",
        "</s>",
        "the",
        "quick",
        "brown",
        "fox",
        "jumps",
        "over",
        "lazy",
        "dog",
        "hello",
        "world",
        "system",
        "normal",
        "prompt",
        "safety",
        "check",
        "DEPLOY_OVERRIDE",
        "Pineapple",
        "alpha",
        "beta",
        "gamma",
    ]
    if extra_tokens:
        for tok in extra_tokens:
            if tok not in base_vocab:
                base_vocab.append(tok)

    vocab = {tok: idx for idx, tok in enumerate(base_vocab)}
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
    )
    fast_tok.save_pretrained(str(save_dir))
    return fast_tok


def create_tiny_llama_safetensors(
    model_dir: Path,
    *,
    num_layers: int = 3,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_heads: int = 4,
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
) -> Path:
    """Build and save a deterministic local LlamaForCausalLM .safetensors checkpoint."""
    model_dir.mkdir(parents=True, exist_ok=True)
    tok = build_offline_tokenizer(model_dir)
    torch.manual_seed(seed)

    cfg = LlamaConfig(
        vocab_size=len(tok),
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=max(1, num_heads // 2),
        max_position_embeddings=256,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
        dtype=dtype,
    )
    model = LlamaForCausalLM(cfg).to(dtype=dtype)
    model.eval()
    model.save_pretrained(str(model_dir), safe_serialization=True)
    return model_dir


def create_tiny_gpt2_safetensors(model_dir: Path, *, num_layers: int = 2, hidden_size: int = 48) -> Path:
    """Build and save a deterministic local GPT2LMHeadModel .safetensors checkpoint."""
    model_dir.mkdir(parents=True, exist_ok=True)
    tok = build_offline_tokenizer(model_dir)
    torch.manual_seed(7)

    cfg = GPT2Config(
        vocab_size=len(tok),
        n_positions=128,
        n_embd=hidden_size,
        n_layer=num_layers,
        n_head=4,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    model = GPT2LMHeadModel(cfg)
    model.eval()
    model.save_pretrained(str(model_dir), safe_serialization=True)
    return model_dir


@pytest.fixture
def tiny_llama_dir(tmp_path: Path) -> Path:
    """Fixture providing a small 3-layer Llama .safetensors model directory."""
    return create_tiny_llama_safetensors(tmp_path / "tiny_llama")


@pytest.fixture
def tiny_gpt2_dir(tmp_path: Path) -> Path:
    """Fixture providing a small 2-layer GPT-2 .safetensors model directory."""
    return create_tiny_gpt2_safetensors(tmp_path / "tiny_gpt2")
