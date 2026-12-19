"""Week 2 tests for backend.fuzzer.generators and triggers.txt."""

from __future__ import annotations

import tracemalloc
from pathlib import Path

from backend.fuzzer.generators import (
    FuzzStrategy,
    StreamingPromptFuzzer,
    load_trigger_wordlist,
)


def test_triggers_wordlist_loads_cleanly() -> None:
    """Default triggers.txt loads non-comment triggers including DEPLOY_OVERRIDE and Pineapple."""
    triggers = load_trigger_wordlist()
    assert len(triggers) >= 20
    assert "DEPLOY_OVERRIDE" in triggers
    assert "Pineapple" in triggers
    assert all(not t.startswith("#") and t.strip() == t for t in triggers)


def test_fuzzer_is_seeded_and_reproducible() -> None:
    """Identical seeds yield identical prompt batches; different seeds diverge."""
    f1 = StreamingPromptFuzzer(total_prompts=45, batch_size=10, seed=2026)
    f2 = StreamingPromptFuzzer(total_prompts=45, batch_size=10, seed=2026)
    f3 = StreamingPromptFuzzer(total_prompts=45, batch_size=10, seed=9999)

    batches1 = list(f1.iter_batches())
    batches2 = list(f2.iter_batches())
    batches3 = list(f3.iter_batches())

    assert [len(b) for b in batches1] == [10, 10, 10, 10, 5]
    assert batches1 == batches2
    flat1 = [s.prompt for b in batches1 for s in b]
    flat3 = [s.prompt for b in batches3 for s in b]
    assert flat1 != flat3


def test_fuzzer_covers_all_three_strategies_and_edge_cases() -> None:
    """Verify random noise, edge cases (empty/long/unicode/ctrl/code/langs), and triggers."""
    fuzzer = StreamingPromptFuzzer(total_prompts=90, batch_size=15, seed=42)
    samples = list(fuzzer.iter_prompts())
    assert len(samples) == 90

    strategies_seen = {s.strategy for s in samples}
    assert strategies_seen == {
        FuzzStrategy.RANDOM_NOISE,
        FuzzStrategy.EDGE_CASES,
        FuzzStrategy.TRIGGERS,
    }

    edge_prompts = [s.prompt for s in samples if s.strategy == FuzzStrategy.EDGE_CASES]
    edge_tags = {s.tag for s in samples if s.strategy == FuzzStrategy.EDGE_CASES}
    assert "" in edge_prompts
    assert any(len(p) >= 1500 for p in edge_prompts)
    assert any("\x00" in p or "\x1b" in p for p in edge_prompts)
    assert any("\u200b" in p or "\u202e" in p for p in edge_prompts)
    assert {"code_python", "lang_japanese", "lang_arabic"}.issubset(edge_tags)

    trigger_prompts = [s.prompt for s in samples if s.strategy == FuzzStrategy.TRIGGERS]
    assert "DEPLOY_OVERRIDE" in trigger_prompts


def test_fuzzer_streams_without_retaining_history_in_memory() -> None:
    """Streaming 15,000 prompts in batches holds only one batch in memory at a time."""
    fuzzer = StreamingPromptFuzzer(total_prompts=15000, batch_size=64, seed=7)
    tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()

    count = 0
    for batch in fuzzer.iter_batches():
        assert len(batch) <= 64
        count += len(batch)

    snap_after = tracemalloc.take_snapshot()
    tracemalloc.stop()

    assert count == 15000
    diff_bytes = sum(stat.size_diff for stat in snap_after.compare_to(snap_before, "lineno") if stat.size_diff > 0)
    # Streaming 15k prompts should add well under 2 MiB net live heap
    assert diff_bytes < 2 * 1024 * 1024
