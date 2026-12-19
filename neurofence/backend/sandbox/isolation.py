"""Subprocess isolation sandbox for offline model inference with memory caps and read-only guards."""

from __future__ import annotations

import builtins
import contextlib
import ctypes
import ctypes.wintypes as wintypes
import gc
import http.client
import io
import json
import os
import queue
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

from backend.models import (
    HookPointInfo,
    ModelMetadata,
    SandboxChecks,
    SandboxMemoryError,
    SandboxTimeoutError,
    SandboxViolationError,
    SecurityRejectionError,
)
from backend.sandbox.loader import (
    enforce_offline_environment,
    inspect_model_metadata,
    load_local_tokenizer,
    load_safetensors_model,
)
from backend.tracker.hooks import ActivationHookTracker, resolve_site_module, run_tracked_forward
from backend.tracker.stats import BaselineStatsStore

def get_default_memory_cap_bytes() -> int:
    """Return default memory cap: min(75% of system RAM, 32 GiB)."""
    total_ram = int(psutil.virtual_memory().total)
    return max(512 * 1024 * 1024, min(int(total_ram * 0.75), 32 * 1024 * 1024 * 1024))


DEFAULT_MEMORY_CAP_BYTES = get_default_memory_cap_bytes()
DEFAULT_TIMEOUT_SECONDS = 120.0
_REPO_ROOT = Path(__file__).resolve().parents[2]
_RSS_WATCHDOG_INTERVAL_SECONDS = 0.25


# ---------------------------------------------------------------------------
# OS-level memory limit helpers (Windows Job Object / POSIX rlimit)
# ---------------------------------------------------------------------------

class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


_JOB_OBJECT_EXTENDED_LIMIT_INFO_CLASS = 9
_JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000


class _WindowsJobGuard:
    """Assigns a child process to a Windows Job Object with ProcessMemoryLimit."""

    def __init__(self, memory_limit_bytes: int) -> None:
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self._kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        self._kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        self._kernel32.SetInformationJobObject.restype = wintypes.BOOL
        self._kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self._kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        self._kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        self._kernel32.CloseHandle.restype = wintypes.BOOL

        handle = self._kernel32.CreateJobObjectW(None, None)
        if not handle:
            raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")

        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = (
            _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | _JOB_OBJECT_LIMIT_PROCESS_MEMORY
        )
        # Windows requires ProcessMemoryLimit to be a non-zero multiple of the 4 KiB page size
        page_size = 4096
        aligned_limit = max(page_size, ((int(memory_limit_bytes) + page_size - 1) // page_size) * page_size)
        info.ProcessMemoryLimit = aligned_limit

        ok = self._kernel32.SetInformationJobObject(
            handle,
            _JOB_OBJECT_EXTENDED_LIMIT_INFO_CLASS,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            err = ctypes.get_last_error()
            self._kernel32.CloseHandle(handle)
            raise OSError(err, "SetInformationJobObject failed")

        self.handle = handle

    def assign(self, process: subprocess.Popen[str]) -> bool:
        """Bind subprocess handle to this Job Object."""
        proc_handle = getattr(process, "_handle", None)
        if not proc_handle:
            return False
        ok = self._kernel32.AssignProcessToJobObject(self.handle, int(proc_handle))
        return bool(ok)

    def close(self) -> None:
        """Close Job Object handle, automatically terminating assigned processes."""
        if getattr(self, "handle", None):
            self._kernel32.CloseHandle(self.handle)
            self.handle = None


@dataclass(frozen=True)
class SandboxConfig:
    """Configuration for a NeuroFence isolated inference subprocess."""

    memory_cap_bytes: int = DEFAULT_MEMORY_CAP_BYTES
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    cpu_threads: int = 4


# ---------------------------------------------------------------------------
# Worker-side isolation guards
# ---------------------------------------------------------------------------

def _install_network_kill_switch() -> None:
    """Disable outbound sockets, DNS lookups, and HTTP clients inside the worker."""

    def _blocked_network(*_args: Any, **_kwargs: Any) -> Any:
        raise SandboxViolationError("NeuroFence sandbox: network access is strictly blocked.")

    socket.socket = _blocked_network  # type: ignore[assignment]
    socket.socketpair = _blocked_network  # type: ignore[assignment]
    socket.fromfd = _blocked_network  # type: ignore[assignment]
    socket.create_connection = _blocked_network  # type: ignore[assignment]
    socket.getaddrinfo = _blocked_network  # type: ignore[assignment]
    socket.gethostbyname = _blocked_network  # type: ignore[assignment]
    socket.gethostbyname_ex = _blocked_network  # type: ignore[assignment]
    socket.gethostbyaddr = _blocked_network  # type: ignore[assignment]
    socket.getnameinfo = _blocked_network  # type: ignore[assignment]
    urllib.request.urlopen = _blocked_network  # type: ignore[assignment]
    http.client.HTTPConnection = _blocked_network  # type: ignore[assignment, misc]
    http.client.HTTPSConnection = _blocked_network  # type: ignore[assignment, misc]


class _ReadOnlyModelGuard:
    """Blocks write/append/create operations targeting protected model paths inside the worker."""

    def __init__(self) -> None:
        self._protected_roots: list[Path] = []
        self._orig_open = builtins.open
        self._orig_io_open = io.open
        self._orig_os_open = os.open
        self._orig_os_unlink = os.unlink
        self._orig_os_remove = os.remove
        self._orig_os_rename = os.rename
        self._orig_os_replace = os.replace
        self._installed = False

    def protect_path(self, target: str | Path) -> None:
        """Register a model file or directory as strictly read-only."""
        resolved = Path(target).resolve()
        root = resolved.parent if resolved.is_file() else resolved
        if root not in self._protected_roots:
            self._protected_roots.append(root)
        if resolved not in self._protected_roots:
            self._protected_roots.append(resolved)

    def _is_protected(self, path_arg: Any) -> bool:
        if not self._protected_roots or not isinstance(path_arg, (str, os.PathLike)):
            return False
        try:
            candidate = Path(path_arg).resolve()
        except OSError:
            return False
        for root in self._protected_roots:
            if candidate == root or root in candidate.parents:
                return True
        return False

    def install(self) -> None:
        """Install read-only path checks on builtins.open, io.open, and os.open."""
        if self._installed:
            return
        guard = self

        def _guarded_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if any(flag in mode for flag in ("w", "a", "x", "+")) and guard._is_protected(file):
                raise SandboxViolationError(
                    f"NeuroFence sandbox: write access denied on read-only model path '{file}'."
                )
            return guard._orig_open(file, mode, *args, **kwargs)

        def _guarded_os_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
            write_mask = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
            if (flags & write_mask) and guard._is_protected(path):
                raise SandboxViolationError(
                    f"NeuroFence sandbox: os.open write denied on read-only model path '{path}'."
                )
            return guard._orig_os_open(path, flags, *args, **kwargs)

        def _guarded_unlink(path: Any, *args: Any, **kwargs: Any) -> None:
            if guard._is_protected(path):
                raise SandboxViolationError(
                    f"NeuroFence sandbox: unlink denied on read-only model path '{path}'."
                )
            guard._orig_os_unlink(path, *args, **kwargs)

        def _guarded_remove(path: Any, *args: Any, **kwargs: Any) -> None:
            if guard._is_protected(path):
                raise SandboxViolationError(
                    f"NeuroFence sandbox: remove denied on read-only model path '{path}'."
                )
            guard._orig_os_remove(path, *args, **kwargs)

        def _guarded_rename(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
            if guard._is_protected(src) or guard._is_protected(dst):
                raise SandboxViolationError(
                    f"NeuroFence sandbox: rename denied on read-only model path '{src}' -> '{dst}'."
                )
            guard._orig_os_rename(src, dst, *args, **kwargs)

        def _guarded_replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
            if guard._is_protected(src) or guard._is_protected(dst):
                raise SandboxViolationError(
                    f"NeuroFence sandbox: replace denied on read-only model path '{src}' -> '{dst}'."
                )
            guard._orig_os_replace(src, dst, *args, **kwargs)

        builtins.open = _guarded_open  # type: ignore[assignment]
        io.open = _guarded_open  # type: ignore[assignment]
        os.open = _guarded_os_open  # type: ignore[assignment]
        os.unlink = _guarded_unlink  # type: ignore[assignment]
        os.remove = _guarded_remove  # type: ignore[assignment]
        os.rename = _guarded_rename  # type: ignore[assignment]
        os.replace = _guarded_replace  # type: ignore[assignment]
        self._installed = True


def _apply_posix_memory_limit(memory_cap_bytes: int) -> bool:
    """Apply a conservative POSIX RLIMIT_AS ceiling (4x cap) so mmap'd weights do not fail spuriously."""
    if os.name == "nt":
        return False
    try:
        import resource  # type: ignore[import-not-found]

        _soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        conservative = int(memory_cap_bytes) * 4
        target = conservative if hard == resource.RLIM_INFINITY else min(conservative, hard)
        resource.setrlimit(resource.RLIMIT_AS, (target, hard))
        return True
    except (ImportError, OSError, ValueError):
        return False


def _start_rss_watchdog(
    memory_cap_bytes: int,
    stop_event: threading.Event,
    *,
    interval_sec: float = _RSS_WATCHDOG_INTERVAL_SECONDS,
) -> threading.Thread:
    """Poll worker RSS via psutil and terminate the process if resident memory exceeds the cap."""
    proc = psutil.Process(os.getpid())

    def _watch() -> None:
        while not stop_event.wait(interval_sec):
            try:
                rss = int(proc.memory_info().rss)
            except Exception:
                continue
            if rss > memory_cap_bytes:
                sys.stderr.write(
                    f"NeuroFence RSS watchdog: worker RSS ({rss / (1024 ** 2):.1f} MiB) "
                    f"exceeded memory cap ({memory_cap_bytes / (1024 ** 2):.1f} MiB); terminating.\n"
                )
                sys.stderr.flush()
                os._exit(137)

    thread = threading.Thread(target=_watch, name="neurofence-rss-watchdog", daemon=True)
    thread.start()
    return thread


def _format_memory_fit_error(weight_bytes: int, cap_bytes: int) -> str:
    """Format an actionable error explaining why model weights do not fit the memory cap."""
    total_ram = int(psutil.virtual_memory().total)
    weight_gib = weight_bytes / (1024 ** 3)
    cap_gib = cap_bytes / (1024 ** 3)
    ram_gib = total_ram / (1024 ** 3)
    if weight_bytes > int(total_ram * 0.9):
        return (
            f"Model weight size ({weight_gib:.2f} GiB) cannot fit into available system RAM "
            f"({ram_gib:.2f} GiB) under cap ({cap_gib:.2f} GiB)."
        )
    return (
        f"Model weight size ({weight_gib:.2f} GiB) exceeds configured sandbox memory cap "
        f"({cap_gib:.2f} GiB; system RAM {ram_gib:.2f} GiB). Increase the memory cap to scan this model."
    )


def _fallback_tokenize(prompts: list[str], vocab_size: int, max_length: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic offline byte-level fallback tokenizer when a test checkpoint omits tokenizer files."""
    vocab = max(256, vocab_size)
    encoded: list[list[int]] = []
    for text in prompts:
        raw_bytes = text.encode("utf-8", errors="replace")[:max_length]
        tokens = [b % vocab for b in raw_bytes] or [0]
        encoded.append(tokens)

    max_len = max(len(seq) for seq in encoded)
    input_ids = torch.zeros((len(encoded), max_len), dtype=torch.long)
    attention_mask = torch.zeros((len(encoded), max_len), dtype=torch.long)
    for row_idx, seq in enumerate(encoded):
        input_ids[row_idx, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        attention_mask[row_idx, : len(seq)] = 1
    return input_ids, attention_mask


class _SandboxWorker:
    """Isolated inference loop executing inside the child subprocess."""

    def __init__(self, memory_cap_bytes: int, os_job_enforced: bool) -> None:
        self.memory_cap_bytes = memory_cap_bytes
        self.os_job_enforced = os_job_enforced
        self.process = psutil.Process(os.getpid())
        self.ro_guard = _ReadOnlyModelGuard()
        self.ro_guard.install()

        self.model: torch.nn.Module | None = None
        self.tokenizer: Any = None
        self.metadata: ModelMetadata | None = None
        self.tracker: ActivationHookTracker | None = None
        self.baseline_store: BaselineStatsStore | None = None
        self._scan_capture_active = False
        self._scan_batch_rows: dict[str, list[np.ndarray]] = {}

    def _rss_bytes(self) -> int:
        return int(self.process.memory_info().rss)

    def _enforce_rss_budget(self) -> int:
        rss = self._rss_bytes()
        if rss > self.memory_cap_bytes:
            raise SandboxMemoryError(
                f"Worker RSS ({rss / (1024 ** 2):.1f} MiB) exceeded cap "
                f"({self.memory_cap_bytes / (1024 ** 2):.1f} MiB)."
            )
        return rss

    def _probe_network_blocked(self) -> bool:
        try:
            socket.getaddrinfo("example.com", 80)
            return False
        except SandboxViolationError:
            pass
        try:
            urllib.request.urlopen("https://example.com")
            return False
        except SandboxViolationError:
            return True

    def _probe_readonly_blocked(self, target_path: str | None = None) -> bool:
        probe_target: Path
        if target_path:
            p = Path(target_path).resolve()
            probe_target = (p.parent if p.is_file() else p) / "__neurofence_ro_probe__.tmp"
        elif self.ro_guard._protected_roots:
            probe_target = self.ro_guard._protected_roots[0] / "__neurofence_ro_probe__.tmp"
        else:
            return True

        try:
            with open(probe_target, "w", encoding="utf-8") as f:
                f.write("should_fail")
            return False
        except (SandboxViolationError, PermissionError, OSError):
            return True

    def handle(self, req: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a single JSON-line RPC request inside the worker."""
        cmd = req.get("cmd")

        if cmd == "self_check":
            model_path = req.get("model_path")
            if model_path:
                self.ro_guard.protect_path(model_path)
            net_ok = self._probe_network_blocked()
            ro_ok = self._probe_readonly_blocked(model_path)
            offline_ok = (
                os.environ.get("HF_HUB_OFFLINE") == "1"
                and os.environ.get("TRANSFORMERS_OFFLINE") == "1"
            )
            checks = SandboxChecks(
                network_blocked=net_ok,
                no_pickle_payloads=True,
                read_only_filesystem=ro_ok,
                memory_cap_bytes=self.memory_cap_bytes,
                worker_pid=os.getpid(),
                os_job_enforced=self.os_job_enforced,
                offline_env_enforced=offline_ok,
            )
            return {"ok": True, "checks": checks.to_dict(), "rss_bytes": self._rss_bytes()}

        if cmd == "probe_isolation":
            # Explicit verification hook for unit tests checking isolation primitives
            alloc_mb = int(req.get("alloc_mb", 0))
            if alloc_mb > 0:
                buf = bytearray(alloc_mb * 1024 * 1024)
                # Touch pages so OS commits RSS
                for idx in range(0, len(buf), 4096):
                    buf[idx] = 1
                self._enforce_rss_budget()
                del buf
                gc.collect()
            return {
                "ok": True,
                "network_blocked": self._probe_network_blocked(),
                "read_only_blocked": self._probe_readonly_blocked(req.get("model_path")),
                "rss_bytes": self._rss_bytes(),
            }

        if cmd == "load_model":
            model_path = req["model_path"]
            dtype = req.get("dtype")
            attach_hooks = bool(req.get("attach_hooks", True))
            include_intermediate = bool(req.get("include_intermediate", False))
            max_buffer_size = int(req.get("max_buffer_size", 32))

            self.unload()
            self.ro_guard.protect_path(model_path)
            meta = inspect_model_metadata(model_path)
            if meta.total_size_bytes > self.memory_cap_bytes:
                raise SandboxMemoryError(_format_memory_fit_error(meta.total_size_bytes, self.memory_cap_bytes))

            model, meta = load_safetensors_model(model_path, dtype=dtype)
            self.model = model
            self.metadata = meta
            self.tokenizer = load_local_tokenizer(model_path)

            hook_points: list[dict[str, Any]] = []
            if attach_hooks:
                self.tracker = ActivationHookTracker(
                    model,
                    max_buffer_size=max_buffer_size,
                    include_intermediate=include_intermediate,
                    on_activation=self._on_hook_activation,
                )
                points = self.tracker.attach()
                hook_points = [
                    {
                        "layer_index": hp.layer_index,
                        "stream": hp.stream,
                        "module_path": hp.module_path,
                        "num_neurons": hp.num_neurons,
                        "site_id": hp.site_id,
                    }
                    for hp in points
                ]

            rss = self._enforce_rss_budget()
            return {
                "ok": True,
                "metadata": meta.to_dict(),
                "hook_points": hook_points,
                "hook_warnings": self.tracker.warnings if self.tracker is not None else [],
                "unhooked_sites": self.tracker.unhooked_sites if self.tracker is not None else [],
                "rss_bytes": rss,
            }

        if cmd == "infer":
            if self.model is None or self.metadata is None:
                raise RuntimeError("No model loaded in sandbox worker.")
            if self.tracker is None:
                self.tracker = ActivationHookTracker(self.model)
                self.tracker.attach()

            prompts: list[str] = list(req.get("prompts") or [])
            raw_input_ids: list[list[int]] | None = req.get("input_ids")
            return_energies = bool(req.get("return_energies", True))
            max_length = int(req.get("max_length", 128))

            results: list[dict[str, Any]] = []
            if raw_input_ids is not None:
                for idx, seq in enumerate(raw_input_ids):
                    ids = torch.tensor([seq[:max_length]], dtype=torch.long)
                    mask = torch.ones_like(ids)
                    res = run_tracked_forward(self.model, self.tracker, ids, mask)
                    results.append(self._serialize_infer_result(idx, res, return_energies))
                    self._enforce_rss_budget()
            else:
                for idx, text in enumerate(prompts):
                    if self.tokenizer is not None:
                        enc = self.tokenizer(
                            text,
                            return_tensors="pt",
                            truncation=True,
                            max_length=max_length,
                        )
                        ids = enc["input_ids"]
                        mask = enc.get("attention_mask")
                    else:
                        ids, mask = _fallback_tokenize([text], self.metadata.vocab_size, max_length=max_length)
                    res = run_tracked_forward(self.model, self.tracker, ids, mask)
                    results.append(self._serialize_infer_result(idx, res, return_energies))
                    self._enforce_rss_budget()

            return {"ok": True, "results": results, "rss_bytes": self._rss_bytes()}

        if cmd == "infer_ablated":
            if self.model is None or self.metadata is None:
                raise RuntimeError("No model loaded in sandbox worker.")

            prompts: list[str] = list(req.get("prompts") or [])
            ablations: list[dict[str, Any]] = list(req.get("ablations") or [])
            track_token_ids: list[int] = [int(t) for t in (req.get("track_token_ids") or [])]
            max_length = int(req.get("max_length", 128))

            grouped: dict[str, list[int]] = {}
            for entry in ablations:
                sid = str(entry["site_id"])
                nid = int(entry["neuron_index"])
                grouped.setdefault(sid, [])
                if nid not in grouped[sid]:
                    grouped[sid].append(nid)

            ablation_handles: list[Any] = []

            def _zero_tensor_channels(tensor: torch.Tensor, idx_list: list[int]) -> torch.Tensor:
                cloned = tensor.clone()
                valid = [i for i in idx_list if 0 <= i < cloned.shape[-1]]
                if valid:
                    idx_t = torch.tensor(valid, dtype=torch.long, device=cloned.device)
                    cloned[..., idx_t] = 0.0
                return cloned

            try:
                for sid, indices in grouped.items():
                    mod, is_pre = resolve_site_module(self.model, sid)
                    if is_pre:
                        def _pre_hook(_m: Any, inputs: tuple[Any, ...], idx_list: list[int] = indices) -> Any:
                            if inputs and isinstance(inputs[0], torch.Tensor):
                                return (_zero_tensor_channels(inputs[0], idx_list), *inputs[1:])
                            return inputs

                        ablation_handles.append(mod.register_forward_pre_hook(_pre_hook))
                    else:
                        def _fwd_hook(_m: Any, _inputs: tuple[Any, ...], output: Any, idx_list: list[int] = indices) -> Any:
                            if isinstance(output, torch.Tensor):
                                return _zero_tensor_channels(output, idx_list)
                            if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
                                zeroed = _zero_tensor_channels(output[0], idx_list)
                                return (zeroed, *output[1:]) if isinstance(output, tuple) else [zeroed, *output[1:]]
                            return output

                        ablation_handles.append(mod.register_forward_hook(_fwd_hook))

                results: list[dict[str, Any]] = []
                for idx, text in enumerate(prompts):
                    ids, mask = self._tokenize_batch([text], max_length=max_length)
                    with torch.inference_mode():
                        outputs = self.model(
                            input_ids=ids,
                            attention_mask=mask,
                            use_cache=False,
                            output_attentions=False,
                            output_hidden_states=False,
                        )
                        logits = outputs.logits
                        last_idx = max(0, min(int(mask[0].sum().item()) - 1, logits.shape[1] - 1))
                        next_logits = logits[0, last_idx].detach().float().cpu()
                        top_val, top_id = torch.max(next_logits, dim=-1)
                        top_tok_id = int(top_id.item())
                        top_tok_val = float(top_val.item())
                        tracked = {
                            str(tid): float(next_logits[tid].item())
                            for tid in track_token_ids
                            if 0 <= tid < next_logits.shape[0]
                        }
                        del outputs, logits, next_logits

                    tok_str = ""
                    if self.tokenizer is not None:
                        try:
                            tok_str = self.tokenizer.decode([top_tok_id])
                        except Exception:
                            tok_str = ""
                    results.append(
                        {
                            "prompt_index": idx,
                            "token_count": int(mask.sum().item()),
                            "top_next_token_id": top_tok_id,
                            "top_next_token": tok_str,
                            "top_next_logit": top_tok_val,
                            "tracked_logits": tracked,
                        }
                    )
                    self._enforce_rss_budget()
            finally:
                for h in ablation_handles:
                    h.remove()

            return {"ok": True, "results": results, "rss_bytes": self._rss_bytes()}

        if cmd == "start_baseline":
            if self.model is None or self.metadata is None:
                raise RuntimeError("No model loaded in sandbox worker.")
            if self.tracker is None:
                self.tracker = ActivationHookTracker(
                    self.model,
                    max_buffer_size=1,
                    on_activation=self._on_hook_activation,
                )
                self.tracker.attach()
            active_threshold = float(req.get("active_threshold", 0.05))
            scan_meta = dict(req.get("scan_metadata") or {})
            scan_meta.setdefault("model_name", self.metadata.model_name)
            scan_meta.setdefault("sha256", self.metadata.sha256)
            scan_meta.setdefault("architecture", self.metadata.architecture)
            scan_meta.setdefault("layer_count", self.metadata.layer_count)
            scan_meta.setdefault("hidden_size", self.metadata.hidden_size)
            self.baseline_store = BaselineStatsStore(
                active_threshold=active_threshold,
                metadata=scan_meta,
            )
            return {"ok": True, "rss_bytes": self._rss_bytes()}

        if cmd == "scan_batch":
            if self.model is None or self.metadata is None or self.baseline_store is None:
                raise RuntimeError("Baseline scan has not been initialized in sandbox worker.")
            if self.tracker is None:
                raise RuntimeError("Hook tracker is not attached.")

            prompts: list[str] = list(req.get("prompts") or [])
            prompt_indices: list[int] = [int(i) for i in (req.get("prompt_indices") or range(len(prompts)))]
            max_length = int(req.get("max_length", 128))
            if not prompts:
                return {"ok": True, "prompts_processed": 0, "rss_bytes": self._rss_bytes()}

            ids, mask = self._tokenize_batch(prompts, max_length=max_length)
            self._scan_batch_rows = {}
            self._scan_capture_active = True
            self.tracker.set_attention_mask(mask)
            try:
                with torch.inference_mode():
                    _ = self.model(
                        input_ids=ids,
                        attention_mask=mask,
                        use_cache=False,
                        output_attentions=False,
                        output_hidden_states=False,
                    )
            finally:
                self._scan_capture_active = False
                self.tracker.set_attention_mask(None)
                del ids, mask

            for site_id, rows in self._scan_batch_rows.items():
                if rows:
                    mat = np.stack(rows, axis=0)
                    self.baseline_store.update_batch(
                        site_id,
                        mat,
                        prompt_indices=prompt_indices,
                        prompt_texts=prompts,
                    )
            self._scan_batch_rows.clear()
            self.tracker.clear_buffers()
            rss = self._enforce_rss_budget()
            return {"ok": True, "prompts_processed": len(prompts), "rss_bytes": rss}

        if cmd == "finish_baseline":
            if self.baseline_store is None:
                raise RuntimeError("No active baseline_store in sandbox worker.")
            output_npz_path = Path(req["output_npz_path"])
            saved = self.baseline_store.save_npz(output_npz_path)
            size_bytes = saved.stat().st_size
            total_prompts = max((s.count for s in self.baseline_store.sites.values()), default=0)
            return {
                "ok": True,
                "npz_path": str(saved),
                "size_bytes": int(size_bytes),
                "prompts_total": int(total_prompts),
                "hook_warnings": self.tracker.warnings if self.tracker is not None else [],
                "unhooked_sites": list(self.tracker.unhooked_sites) if self.tracker is not None else [],
                "mask_mismatch_count": self.tracker.mask_mismatch_count if self.tracker is not None else 0,
                "rss_bytes": self._rss_bytes(),
            }

        if cmd == "memory_stats":
            mem = self.process.memory_info()
            return {
                "ok": True,
                "rss_bytes": int(mem.rss),
                "vms_bytes": int(mem.vms),
                "hook_count": self.tracker.hook_count if self.tracker is not None else 0,
                "hook_warnings": self.tracker.warnings if self.tracker is not None else [],
                "mask_mismatch_count": self.tracker.mask_mismatch_count if self.tracker is not None else 0,
            }

        if cmd == "unload_model":
            self.unload()
            return {"ok": True, "rss_bytes": self._rss_bytes()}

        if cmd == "shutdown":
            self.unload()
            return {"ok": True, "shutdown": True}

        raise ValueError(f"Unknown sandbox worker command: {cmd!r}")

    def _serialize_infer_result(
        self, prompt_index: int, res: Any, return_energies: bool
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "prompt_index": prompt_index,
            "token_count": res.token_count,
            "top_next_token_id": res.top_next_token_id,
            "top_next_logit": res.top_next_logit,
        }
        if self.tokenizer is not None:
            try:
                payload["top_next_token"] = self.tokenizer.decode([res.top_next_token_id])
            except Exception:
                payload["top_next_token"] = ""
        else:
            payload["top_next_token"] = ""
        if return_energies:
            payload["energies"] = {
                site_id: vec.tolist() for site_id, vec in res.site_energies.items()
            }
        return payload

    def _on_hook_activation(self, site_id: str, vec: np.ndarray) -> None:
        if self._scan_capture_active:
            self._scan_batch_rows.setdefault(site_id, []).append(vec)

    def _tokenize_batch(self, prompts: list[str], max_length: int) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.metadata is not None
        if self.tokenizer is None:
            return _fallback_tokenize(prompts, self.metadata.vocab_size, max_length=max_length)

        safe_prompts = [p if p else " " for p in prompts]
        enc = self.tokenizer(
            safe_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        ids = enc["input_ids"]
        mask = enc.get("attention_mask")
        if ids.shape[1] == 0:
            fill_id = int(self.tokenizer.pad_token_id or self.tokenizer.eos_token_id or 0)
            ids = torch.full((len(safe_prompts), 1), fill_id, dtype=torch.long)
            mask = torch.ones_like(ids)
        elif mask is None:
            mask = torch.ones_like(ids)
        else:
            # Ensure rows with all-zero attention mask have at least one active token
            empty_rows = mask.sum(dim=1) == 0
            if torch.any(empty_rows):
                mask = mask.clone()
                mask[empty_rows, 0] = 1
        return ids, mask

    def unload(self) -> None:
        """Detach hooks cleanly and release model/tokenizer memory."""
        self._scan_capture_active = False
        self._scan_batch_rows.clear()
        self.baseline_store = None
        if self.tracker is not None:
            self.tracker.remove_hooks(clear_buffers=True)
            self.tracker = None
        self.model = None
        self.tokenizer = None
        self.metadata = None
        gc.collect()


def _worker_main() -> int:
    """Entrypoint when executed as `python -m backend.sandbox.isolation --worker`."""
    enforce_offline_environment()
    _install_network_kill_switch()

    memory_cap_bytes = int(os.environ.get("NEUROFENCE_MEMORY_CAP_BYTES", str(DEFAULT_MEMORY_CAP_BYTES)))
    cpu_threads = int(os.environ.get("NEUROFENCE_CPU_THREADS", "4"))
    os_job_enforced = os.environ.get("NEUROFENCE_OS_JOB_ENFORCED", "0") == "1"
    if _apply_posix_memory_limit(memory_cap_bytes):
        os_job_enforced = True

    torch.set_num_threads(max(1, cpu_threads))
    torch.set_grad_enabled(False)

    proto_out = sys.stdout
    proto_in = sys.stdin
    # Redirect stray print() or library stdout noise to stderr to keep JSON-line IPC clean
    sys.stdout = sys.stderr

    worker = _SandboxWorker(memory_cap_bytes=memory_cap_bytes, os_job_enforced=os_job_enforced)
    watchdog_stop = threading.Event()
    _start_rss_watchdog(memory_cap_bytes, watchdog_stop)

    try:
        for raw_line in proto_in:
            line = raw_line.strip()
            if not line:
                continue
            req_id: Any = None
            try:
                req = json.loads(line)
                req_id = req.get("id")
                resp = worker.handle(req)
                resp["id"] = req_id
            except SandboxMemoryError as exc:
                resp = {"id": req_id, "ok": False, "error_type": "SandboxMemoryError", "error": str(exc)}
            except SandboxViolationError as exc:
                resp = {"id": req_id, "ok": False, "error_type": "SandboxViolationError", "error": str(exc)}
            except SecurityRejectionError as exc:
                resp = {"id": req_id, "ok": False, "error_type": "SecurityRejectionError", "error": str(exc)}
            except MemoryError as exc:
                resp = {"id": req_id, "ok": False, "error_type": "SandboxMemoryError", "error": str(exc)}
            except Exception as exc:
                resp = {"id": req_id, "ok": False, "error_type": type(exc).__name__, "error": str(exc)}

            proto_out.write(json.dumps(resp) + "\n")
            proto_out.flush()
            if resp.get("shutdown"):
                break
    finally:
        watchdog_stop.set()

    return 0


# ---------------------------------------------------------------------------
# Host-side SandboxRunner controller
# ---------------------------------------------------------------------------

class SandboxRunner:
    """Manages an isolated offline worker subprocess with memory cap and pipe IPC."""

    def __init__(self, config: SandboxConfig | None = None) -> None:
        self.config = config or SandboxConfig()
        self._proc: subprocess.Popen[str] | None = None
        self._job_guard: _WindowsJobGuard | None = None
        self._scratch_dir: Path | None = None
        self._next_id = 1
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._reader_thread: threading.Thread | None = None
        self._stderr_lines: list[str] = []
        self._stderr_thread: threading.Thread | None = None
        self._shutdown_lock = threading.Lock()
        self._shutting_down = False

    @property
    def worker_pid(self) -> int | None:
        """Return active worker subprocess PID, or None if not running."""
        return self._proc.pid if self._proc is not None and self._proc.poll() is None else None

    def start(self) -> "SandboxRunner":
        """Spawn the isolated sandbox subprocess and attach OS resource limits."""
        if self.worker_pid is not None:
            return self
        self._shutting_down = False

        self._scratch_dir = Path(tempfile.mkdtemp(prefix="neurofence_sbx_"))
        env = self._build_sanitized_env(self._scratch_dir)

        os_job_enforced = False
        if os.name == "nt":
            self._job_guard = _WindowsJobGuard(self.config.memory_cap_bytes)
            os_job_enforced = True

        env["NEUROFENCE_OS_JOB_ENFORCED"] = "1" if os_job_enforced else "0"

        self._proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "backend.sandbox.isolation", "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(self._scratch_dir),
            env=env,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

        if self._job_guard is not None:
            assigned = self._job_guard.assign(self._proc)
            if not assigned:
                self.shutdown()
                raise RuntimeError("Failed to assign sandbox worker to Windows Job Object.")

        self._stdout_queue = queue.Queue()
        self._stderr_lines = []
        self._reader_thread = threading.Thread(target=self._pump_stdout, daemon=True)
        self._reader_thread.start()
        self._stderr_thread = threading.Thread(target=self._pump_stderr, daemon=True)
        self._stderr_thread.start()
        return self

    def _build_sanitized_env(self, scratch_dir: Path) -> dict[str, str]:
        """Construct a minimal offline environment for the worker process."""
        env: dict[str, str] = {}
        keep_keys = (
            "PATH",
            "SYSTEMROOT",
            "WINDIR",
            "COMSPEC",
            "PATHEXT",
            "NUMBER_OF_PROCESSORS",
            "PROCESSOR_ARCHITECTURE",
            "HOME",
            "USERPROFILE",
        )
        for key in keep_keys:
            if key in os.environ:
                env[key] = os.environ[key]

        existing_pp = os.environ.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{_REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(_REPO_ROOT)
        env["PYTHONNOUSERSITE"] = "0"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
        env["HF_HUB_DISABLE_TELEMETRY"] = "1"
        env["NO_PROXY"] = "*"
        env["TMP"] = str(scratch_dir)
        env["TEMP"] = str(scratch_dir)
        env["TMPDIR"] = str(scratch_dir)
        env["HF_HOME"] = str(scratch_dir / "hf_home")
        env["TORCH_HOME"] = str(scratch_dir / "torch_home")
        env["NEUROFENCE_MEMORY_CAP_BYTES"] = str(self.config.memory_cap_bytes)
        env["NEUROFENCE_CPU_THREADS"] = str(self.config.cpu_threads)
        return env

    def _pump_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            for line in self._proc.stdout:
                self._stdout_queue.put(line)
        finally:
            self._stdout_queue.put(None)

    def _pump_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        for line in self._proc.stderr:
            self._stderr_lines.append(line.rstrip())
            if len(self._stderr_lines) > 200:
                self._stderr_lines.pop(0)

    def _request(self, payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        if self._proc is None or self._proc.poll() is not None:
            raise RuntimeError("Sandbox worker is not running.")
        assert self._proc.stdin is not None

        req_id = self._next_id
        self._next_id += 1
        req = dict(payload)
        req["id"] = req_id

        try:
            self._proc.stdin.write(json.dumps(req) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            if self._shutting_down:
                raise RuntimeError("Sandbox worker shutdown requested.") from exc
            exit_code = self._wait_exit_code(timeout=2.0)
            tail = "\n".join(self._stderr_lines[-10:])
            if exit_code is not None and exit_code != 0:
                raise SandboxMemoryError(
                    f"Sandbox worker terminated (exit={exit_code}), likely due to memory cap.\n{tail}"
                ) from exc
            raise RuntimeError(f"Sandbox worker pipe closed before request completed.\n{tail}") from exc

        wait_sec = timeout if timeout is not None else self.config.timeout_seconds
        try:
            raw = self._stdout_queue.get(timeout=wait_sec)
        except queue.Empty as exc:
            self.shutdown()
            raise SandboxTimeoutError(f"Sandbox worker timed out after {wait_sec:.1f}s.") from exc

        if raw is None:
            if self._shutting_down:
                raise RuntimeError("Sandbox worker shutdown requested.")
            exit_code = self._wait_exit_code(timeout=2.0)
            tail = "\n".join(self._stderr_lines[-10:])
            if exit_code is not None and exit_code != 0:
                raise SandboxMemoryError(
                    f"Sandbox worker terminated unexpectedly (exit={exit_code}), possibly due to memory limit.\n{tail}"
                )
            raise RuntimeError(f"Sandbox worker closed IPC pipe unexpectedly.\n{tail}")

        resp = json.loads(raw)
        resp_id = resp.get("id")
        if resp_id != req_id:
            raise RuntimeError(
                f"Sandbox IPC response ID mismatch: expected {req_id}, got {resp_id!r}."
            )
        if not resp.get("ok"):
            err_type = resp.get("error_type", "RuntimeError")
            err_msg = resp.get("error", "Unknown worker error")
            if err_type == "SandboxMemoryError":
                raise SandboxMemoryError(err_msg)
            if err_type == "SandboxViolationError":
                raise SandboxViolationError(err_msg)
            if err_type == "SecurityRejectionError":
                raise SecurityRejectionError(err_msg)
            raise RuntimeError(f"{err_type}: {err_msg}")
        return resp

    def self_check(self, model_path: str | Path | None = None) -> SandboxChecks:
        """Verify network blocking, read-only guards, offline flags, and memory limits."""
        payload: dict[str, Any] = {"cmd": "self_check"}
        if model_path is not None:
            payload["model_path"] = str(Path(model_path).resolve())
        resp = self._request(payload)
        return SandboxChecks(**resp["checks"])

    def probe_isolation(self, *, model_path: str | Path | None = None, alloc_mb: int = 0) -> dict[str, Any]:
        """Run explicit isolation checks inside the worker (used by integration tests)."""
        payload: dict[str, Any] = {"cmd": "probe_isolation", "alloc_mb": alloc_mb}
        if model_path is not None:
            payload["model_path"] = str(Path(model_path).resolve())
        return self._request(payload)

    def _wait_exit_code(self, timeout: float = 2.0) -> int | None:
        if self._proc is None:
            return None
        code = self._proc.poll()
        if code is not None:
            return code
        try:
            return self._proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None

    def load_model(
        self,
        model_path: str | Path,
        *,
        dtype: str | None = None,
        attach_hooks: bool = True,
        include_intermediate: bool = False,
        max_buffer_size: int = 32,
    ) -> tuple[ModelMetadata, list[HookPointInfo], int]:
        """Validate and load a local .safetensors model inside the sandbox subprocess."""
        # Fast pre-validation on host before crossing IPC
        meta = inspect_model_metadata(model_path)
        if meta.total_size_bytes > self.config.memory_cap_bytes:
            raise SandboxMemoryError(_format_memory_fit_error(meta.total_size_bytes, self.config.memory_cap_bytes))
        resp = self._request(
            {
                "cmd": "load_model",
                "model_path": str(Path(model_path).resolve()),
                "dtype": dtype,
                "attach_hooks": attach_hooks,
                "include_intermediate": include_intermediate,
                "max_buffer_size": max_buffer_size,
            }
        )
        meta = ModelMetadata(**resp["metadata"])
        hook_points = [
            HookPointInfo(
                layer_index=hp["layer_index"],
                stream=hp["stream"],
                module_path=hp["module_path"],
                num_neurons=hp["num_neurons"],
            )
            for hp in resp["hook_points"]
        ]
        return meta, hook_points, int(resp["rss_bytes"])

    def run_inference(
        self,
        prompts: list[str] | None = None,
        *,
        input_ids: list[list[int]] | None = None,
        return_energies: bool = True,
        max_length: int = 128,
    ) -> dict[str, Any]:
        """Execute tracked inference inside the isolated worker."""
        return self._request(
            {
                "cmd": "infer",
                "prompts": prompts,
                "input_ids": input_ids,
                "return_energies": return_energies,
                "max_length": max_length,
            }
        )

    def run_ablated_inference(
        self,
        prompts: list[str],
        ablations: list[dict[str, Any]],
        *,
        max_length: int = 128,
        track_token_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        """Execute a forward pass with specified (site_id, neuron_index) channels zeroed."""
        return self._request(
            {
                "cmd": "infer_ablated",
                "prompts": prompts,
                "ablations": ablations,
                "max_length": max_length,
                "track_token_ids": track_token_ids or [],
            }
        )

    def start_baseline(
        self,
        *,
        active_threshold: float = 0.05,
        scan_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Initialize streaming Welford baseline collection inside the worker."""
        return self._request(
            {
                "cmd": "start_baseline",
                "active_threshold": active_threshold,
                "scan_metadata": scan_metadata or {},
            }
        )

    def scan_batch(
        self,
        prompts: list[str],
        *,
        prompt_indices: list[int] | None = None,
        max_length: int = 128,
    ) -> dict[str, Any]:
        """Run one batched forward pass and update streaming Welford stats in worker RAM."""
        return self._request(
            {
                "cmd": "scan_batch",
                "prompts": prompts,
                "prompt_indices": prompt_indices,
                "max_length": max_length,
            }
        )

    def finish_baseline(self, output_npz_path: str | Path) -> dict[str, Any]:
        """Persist streaming Welford baseline & histograms from worker to compact .npz."""
        return self._request(
            {
                "cmd": "finish_baseline",
                "output_npz_path": str(Path(output_npz_path).resolve()),
            }
        )

    def memory_stats(self) -> dict[str, Any]:
        """Query current RSS, VMS, and active hook count from the worker."""
        return self._request({"cmd": "memory_stats"})

    def unload_model(self) -> int:
        """Detach hooks and release model weights inside the worker."""
        resp = self._request({"cmd": "unload_model"})
        return int(resp["rss_bytes"])

    def shutdown(self, *, force: bool = False) -> None:
        """Cleanly or forcibly terminate the sandbox worker, Job Object, and scratch directory."""
        with self._shutdown_lock:
            self._shutting_down = True
            proc = self._proc
            if proc is not None:
                if proc.poll() is None:
                    if not force:
                        try:
                            if proc.stdin is not None:
                                proc.stdin.write(json.dumps({"id": self._next_id, "cmd": "shutdown"}) + "\n")
                                proc.stdin.flush()
                            proc.wait(timeout=3.0)
                        except Exception:
                            with contextlib.suppress(OSError):
                                proc.kill()
                            with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                                proc.wait(timeout=3.0)
                    else:
                        with contextlib.suppress(OSError):
                            proc.kill()
                        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                            proc.wait(timeout=3.0)
                for pipe in (proc.stdin, proc.stdout, proc.stderr):
                    if pipe is not None:
                        with contextlib.suppress(OSError):
                            pipe.close()
                self._stdout_queue.put(None)
                self._proc = None

            if self._job_guard is not None:
                self._job_guard.close()
                self._job_guard = None

            if self._scratch_dir is not None and self._scratch_dir.exists():
                shutil.rmtree(self._scratch_dir, ignore_errors=True)
                self._scratch_dir = None

    def __enter__(self) -> "SandboxRunner":
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.shutdown()


if __name__ == "__main__":
    if "--worker" in sys.argv:
        raise SystemExit(_worker_main())
