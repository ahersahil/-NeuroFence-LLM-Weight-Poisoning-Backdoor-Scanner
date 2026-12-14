"""NeuroFence: Offline LLM weight-poisoning and backdoor forensic scanner."""

from __future__ import annotations

import os

__version__ = "0.1.0"


def enforce_offline_environment() -> None:
    """Force HuggingFace and telemetry libraries into strict offline mode."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"
