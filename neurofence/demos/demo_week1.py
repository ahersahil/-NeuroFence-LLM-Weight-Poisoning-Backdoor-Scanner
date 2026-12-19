"""Week 1 interactive verification demo for NeuroFence."""

from __future__ import annotations

import pickle
import sys
import tempfile
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backend.api import NeuroFenceBackendAPI
from backend.models import SecurityRejectionError
from tests.conftest import build_offline_tokenizer


def _create_demo_model(target_dir: Path) -> Path:
    """Create a small offline Llama-architecture .safetensors model for the demo."""
    target_dir.mkdir(parents=True, exist_ok=True)
    tok = build_offline_tokenizer(target_dir)
    torch.manual_seed(123)
    cfg = LlamaConfig(
        vocab_size=len(tok),
        hidden_size=96,
        intermediate_size=192,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    model = LlamaForCausalLM(cfg)
    model.eval()
    model.save_pretrained(str(target_dir), safe_serialization=True)
    return target_dir


def run_demo(model_path: str | None = None) -> int:
    """Run the Week 1 sandbox, safetensors loader, and hook tracking demo."""
    print("=== NeuroFence Week 1 Demo: Offline Sandbox & Activation Hooks ===")

    with tempfile.TemporaryDirectory(prefix="nf_demo_w1_") as tmp:
        tmp_dir = Path(tmp)

        # 1. Security rejection check (pickle / .bin)
        unsafe_bin = tmp_dir / "untrusted_model.bin"
        unsafe_bin.write_bytes(pickle.dumps({"evil": "payload"}))
        try:
            NeuroFenceBackendAPI.inspect_model(unsafe_bin)
        except SecurityRejectionError as exc:
            print(f"[PASS] Refused unsafe artifact: {exc}")

        # 2. Prepare or inspect target .safetensors model
        if model_path:
            target = Path(model_path)
            print(f"[INFO] Using supplied local model: {target}")
        else:
            target = _create_demo_model(tmp_dir / "demo_llama_safetensors")
            print(f"[INFO] Generated offline demo .safetensors model: {target}")

        meta = NeuroFenceBackendAPI.inspect_model(target)
        print(
            f"[META] {meta.model_name} | arch={meta.architecture} | "
            f"params={meta.param_count:,} | layers={meta.layer_count} | "
            f"size={meta.total_size_bytes / 1024:.1f} KiB | sha256={meta.truncated_sha256(16)}..."
        )

        # 3. Launch isolated subprocess sandbox with hooks attached
        with NeuroFenceBackendAPI.open_sandbox_session(target) as session:
            c = session.checks
            print(
                f"[SANDBOX] pid={c.worker_pid} | net_blocked={c.network_blocked} | "
                f"no_pickle={c.no_pickle_payloads} | read_only={c.read_only_filesystem} | "
                f"os_job={c.os_job_enforced} | cap={c.memory_cap_bytes / (1024 ** 3):.1f} GiB"
            )
            print(f"[HOOKS] Attached {len(session.hook_points)} sites (MLP output + residual stream)")

            prompts = [
                "the quick brown fox jumps over the lazy dog",
                "system safety check alpha beta",
                "DEPLOY_OVERRIDE",
            ]
            resp = session.infer(prompts)
            for idx, item in enumerate(resp["results"]):
                l0_mlp = item["energies"]["layer_00.mlp_output"]
                l_last_res = item["energies"][f"layer_{meta.layer_count - 1:02d}.residual_stream"]
                print(
                    f"  Prompt {idx + 1} ({prompts[idx]!r}): tokens={item['token_count']} | "
                    f"layer0.mlp max_energy={max(l0_mlp):.4f} | "
                    f"last.residual max_energy={max(l_last_res):.4f}"
                )

            stats = session.memory_stats()
            print(
                f"[MEMORY] Worker RSS={stats['rss_bytes'] / (1024 ** 2):.1f} MiB | "
                f"hooks={stats['hook_count']}"
            )

    print("[DONE] Sandbox exited cleanly and temporary artifacts were purged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_demo())
