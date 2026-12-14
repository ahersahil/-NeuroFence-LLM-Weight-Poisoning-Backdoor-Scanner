"""Explicit pre-download helper for staging an offline .safetensors model locally.

This is the ONLY component in NeuroFence permitted to access HuggingFace Hub.
Once downloaded, all scanning, detection, and GUI modules operate strictly
offline with ``local_files_only=True``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

DEFAULT_REPO_ID = "Qwen/Qwen2.5-0.5B"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "models" / "qwen2.5-0.5b"

BANNED_PATTERNS = ("*.bin", "*.pt", "*.pth", "*.ckpt", "*.pkl", "*.pickle", "*.py")


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute streaming SHA-256 hex digest without loading the file into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download_model(repo_id: str, output_dir: Path, revision: str | None = None) -> Path:
    """Download only safe config/tokenizer/.safetensors files into ``output_dir``."""
    from huggingface_hub import snapshot_download

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(output_dir),
        ignore_patterns=list(BANNED_PATTERNS),
    )

    manifest: dict[str, str] = {}
    for file_path in sorted(output_dir.rglob("*")):
        if file_path.is_file() and (
            file_path.suffix == ".safetensors" or file_path.name == "config.json"
        ):
            rel = file_path.relative_to(output_dir).as_posix()
            manifest[rel] = compute_sha256(file_path)

    manifest_path = output_dir / "neurofence_sha256.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return output_dir


def main() -> None:
    """CLI entrypoint for pre-downloading an open-weights .safetensors model."""
    parser = argparse.ArgumentParser(
        description="Stage a local .safetensors LLM directory for offline NeuroFence scanning."
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="HuggingFace repo ID")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination local directory",
    )
    parser.add_argument("--revision", default=None, help="Optional git revision/commit hash")
    args = parser.parse_args()

    dest = download_model(args.repo_id, args.output_dir, args.revision)
    print(f"Downloaded {args.repo_id} to {dest}")
    print(f"Integrity manifest written to {dest / 'neurofence_sha256.json'}")


if __name__ == "__main__":
    main()
