"""Week 1 tests for backend.sandbox.isolation."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import psutil
import pytest

from backend.models import SandboxMemoryError
from backend.sandbox.isolation import (
    DEFAULT_MEMORY_CAP_BYTES,
    SandboxConfig,
    SandboxRunner,
    _format_memory_fit_error,
    get_default_memory_cap_bytes,
)


def test_sandbox_subprocess_network_and_readonly_isolation(tiny_llama_dir: Path) -> None:
    """Verify worker runs in a separate PID with network and model writes blocked."""
    # Set OS read-only attribute on model.safetensors to prove read-only files load cleanly
    weights_file = tiny_llama_dir / "model.safetensors"
    os.chmod(weights_file, stat.S_IREAD)

    try:
        with SandboxRunner(SandboxConfig(memory_cap_bytes=2 * 1024**3, timeout_seconds=60.0)) as runner:
            assert runner.worker_pid is not None
            assert runner.worker_pid != os.getpid()
            worker_pid = runner.worker_pid

            checks = runner.self_check(tiny_llama_dir)
            assert checks.network_blocked is True
            assert checks.read_only_filesystem is True
            assert checks.offline_env_enforced is True
            assert checks.no_pickle_payloads is True
            if os.name == "nt":
                assert checks.os_job_enforced is True

            probe = runner.probe_isolation(model_path=tiny_llama_dir)
            assert probe["network_blocked"] is True
            assert probe["read_only_blocked"] is True

            meta, hook_points, rss = runner.load_model(tiny_llama_dir)
            assert meta.layer_count == 3
            assert len(hook_points) == 6  # 3 mlp_output + 3 residual_stream
            assert rss > 0

            resp = runner.run_inference(["hello world", "DEPLOY_OVERRIDE"])
            assert len(resp["results"]) == 2
            assert "layer_00.mlp_output" in resp["results"][0]["energies"]
            assert "layer_02.residual_stream" in resp["results"][1]["energies"]

        # Confirm worker process terminated cleanly after context exit
        assert not psutil.pid_exists(worker_pid)
    finally:
        # Restore writable bit so pytest tmp_path cleanup succeeds on Windows
        os.chmod(weights_file, stat.S_IREAD | stat.S_IWRITE)


def test_sandbox_enforces_memory_cap(tiny_llama_dir: Path) -> None:
    """Verify memory cap stops excessive allocations and oversized model loads."""
    # 1) Reject oversized model load (and tight OS Job Object cap)
    tiny_cap = SandboxConfig(memory_cap_bytes=1024, timeout_seconds=30.0)
    with SandboxRunner(tiny_cap) as runner:
        with pytest.raises(SandboxMemoryError):
            runner.load_model(tiny_llama_dir)

    # 2) Reject runtime allocation inside active worker that exceeds configured cap
    # Note: PyTorch + Transformers commit ~1.1 GiB virtual private pages on Windows startup.
    cap_bytes = 1400 * 1024 * 1024
    with SandboxRunner(SandboxConfig(memory_cap_bytes=cap_bytes, timeout_seconds=30.0)) as runner:
        checks = runner.self_check(tiny_llama_dir)
        assert checks.memory_cap_bytes == cap_bytes
        with pytest.raises(SandboxMemoryError):
            runner.probe_isolation(alloc_mb=500)


def test_sandbox_worker_cannot_write_protected_model_dir(tiny_llama_dir: Path) -> None:
    """Verify read-only guard keeps model directory untouched by worker."""
    before_files = sorted(p.name for p in tiny_llama_dir.iterdir())
    with SandboxRunner() as runner:
        runner.load_model(tiny_llama_dir)
        probe = runner.probe_isolation(model_path=tiny_llama_dir)
        assert probe["read_only_blocked"] is True
        runner.unload_model()
    after_files = sorted(p.name for p in tiny_llama_dir.iterdir())
    assert before_files == after_files


def test_default_memory_cap_scales_with_system_ram() -> None:
    """Task 5: Default memory cap scales to min(75% RAM, 32 GiB)."""
    total_ram = int(psutil.virtual_memory().total)
    expected = max(512 * 1024 * 1024, min(int(total_ram * 0.75), 32 * 1024**3))
    assert get_default_memory_cap_bytes() == expected
    assert DEFAULT_MEMORY_CAP_BYTES == expected


def test_memory_fit_error_message_is_clear() -> None:
    """Task 5: Clear error differentiates configurable cap vs total RAM."""
    total_ram = int(psutil.virtual_memory().total)
    msg_cap = _format_memory_fit_error(weight_bytes=2 * 1024**3, cap_bytes=1 * 1024**3)
    assert "Increase the memory cap" in msg_cap

    msg_ram = _format_memory_fit_error(weight_bytes=total_ram * 2, cap_bytes=32 * 1024**3)
    assert "cannot fit into available system RAM" in msg_ram


def test_rss_watchdog_terminates_worker_when_rss_exceeds_cap() -> None:
    """Task 5: 250ms psutil RSS watchdog kills process when resident allocation crosses cap."""
    code = (
        "import threading, time\n"
        "from backend.sandbox.isolation import _start_rss_watchdog\n"
        "stop = threading.Event()\n"
        "_start_rss_watchdog(30 * 1024 * 1024, stop, interval_sec=0.1)\n"
        "buf = bytearray(80 * 1024 * 1024)\n"
        "for i in range(0, len(buf), 4096):\n"
        "    buf[i] = 1\n"
        "time.sleep(2.0)\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 137
    assert "RSS watchdog" in proc.stderr


def test_ipc_response_id_mismatch_raises(tiny_llama_dir: Path) -> None:
    """Task 5: SandboxRunner._request must reject mismatched IPC response IDs."""
    with SandboxRunner() as runner:
        runner.self_check(tiny_llama_dir)
        # Inject a response with wrong id directly into stdout queue before sending ping
        runner._stdout_queue.put(json.dumps({"id": 99999, "ok": True, "rss_bytes": 100}))
        with pytest.raises(RuntimeError, match="response ID mismatch"):
            runner.memory_stats()
