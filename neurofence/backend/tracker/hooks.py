"""PyTorch forward hooks for tracking per-neuron activation energy with bounded memory."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.hooks import RemovableHandle

from backend.models import HookPointInfo

logger = logging.getLogger(__name__)

_BLOCK_PATH_CANDIDATES: tuple[str, ...] = (
    "model.layers",
    "transformer.h",
    "gpt_neox.layers",
    "model.decoder.layers",
    "transformer.blocks",
    "layers",
    "h",
)
_MLP_ATTR_CANDIDATES: tuple[str, ...] = ("mlp", "feed_forward", "ffn", "fc2")
_DOWN_PROJ_CANDIDATES: tuple[str, ...] = ("down_proj", "w2", "c_proj", "fc2", "dense_4h_to_h")


def _resolve_attr_path(root: nn.Module, dotted_path: str) -> Any | None:
    """Resolve a dotted attribute path on a module without raising on missing attrs."""
    current: Any = root
    for part in dotted_path.split("."):
        if not hasattr(current, part):
            return None
        current = getattr(current, part)
    return current


def _find_mlp_submodule(block: nn.Module) -> tuple[str, nn.Module] | None:
    """Locate the MLP output submodule inside a transformer block."""
    for attr in _MLP_ATTR_CANDIDATES:
        sub = getattr(block, attr, None)
        if isinstance(sub, nn.Module):
            return attr, sub
    return None


def _find_down_proj_submodule(mlp_mod: nn.Module) -> tuple[str, nn.Module] | None:
    """Locate the down-projection submodule inside an MLP block for intermediate hooking."""
    for attr in _DOWN_PROJ_CANDIDATES:
        sub = getattr(mlp_mod, attr, None)
        if isinstance(sub, nn.Module):
            return attr, sub
    return None


def _infer_block_hidden_size(block: nn.Module, model: nn.Module) -> int:
    """Best-effort inference of per-neuron output dimension for a transformer block."""
    config = getattr(model, "config", None)
    if config is not None:
        for attr in ("hidden_size", "n_embd", "d_model"):
            val = getattr(config, attr, None)
            if isinstance(val, int) and val > 0:
                return val
    for mod in block.modules():
        if isinstance(mod, nn.Linear):
            out_features = getattr(mod, "out_features", 0)
            if out_features > 0:
                return int(out_features)
    return 0


def _infer_intermediate_size(down_mod: nn.Module, model: nn.Module, fallback_hidden: int) -> int:
    """Infer intermediate_size dimension feeding into down_proj."""
    in_feat = getattr(down_mod, "in_features", None) or getattr(down_mod, "nx", None)
    if isinstance(in_feat, int) and in_feat > 0:
        return in_feat
    config = getattr(model, "config", None)
    if config is not None:
        for attr in ("intermediate_size", "n_inner", "ffn_hidden_size"):
            val = getattr(config, attr, None)
            if isinstance(val, int) and val > 0:
                return val
    return fallback_hidden


def discover_transformer_blocks(model: nn.Module) -> tuple[str, nn.ModuleList]:
    """Locate the ordered ModuleList of transformer blocks in a causal LLM."""
    for candidate in _BLOCK_PATH_CANDIDATES:
        resolved = _resolve_attr_path(model, candidate)
        if isinstance(resolved, nn.ModuleList) and len(resolved) > 0:
            return candidate, resolved

    for name, module in model.named_modules():
        if isinstance(module, nn.ModuleList) and len(module) > 0:
            first = module[0]
            if _find_mlp_submodule(first) is not None:
                return name, module

    raise ValueError(
        f"Could not locate transformer block ModuleList on model class {type(model).__name__}."
    )


def resolve_site_module(model: nn.Module, site_id: str) -> tuple[nn.Module, bool]:
    """Resolve a canonical site_id ('layer_01.mlp_output') to (module, is_pre_hook)."""
    if "." not in site_id or not site_id.startswith("layer_"):
        raise ValueError(f"Invalid site_id format: {site_id!r}")
    layer_part, stream = site_id.split(".", 1)
    try:
        layer_idx = int(layer_part.split("_", 1)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Invalid layer prefix in site_id: {site_id!r}") from exc

    _, blocks = discover_transformer_blocks(model)
    if not (0 <= layer_idx < len(blocks)):
        raise ValueError(f"Layer index {layer_idx} out of bounds [0, {len(blocks)})")
    block = blocks[layer_idx]

    if stream == "residual_stream":
        return block, False
    if stream == "mlp_output":
        mlp_match = _find_mlp_submodule(block)
        if mlp_match is None:
            raise ValueError(f"No MLP submodule found on block {layer_idx} for {site_id!r}")
        return mlp_match[1], False
    if stream == "intermediate":
        mlp_match = _find_mlp_submodule(block)
        if mlp_match is None:
            raise ValueError(f"No MLP submodule found on block {layer_idx} for {site_id!r}")
        down_match = _find_down_proj_submodule(mlp_match[1])
        if down_match is None:
            raise ValueError(f"No down_proj submodule found inside block {layer_idx} MLP for {site_id!r}")
        return down_match[1], True
    raise ValueError(f"Unsupported stream {stream!r} in site_id {site_id!r}")


def _extract_output_tensor(output: Any) -> torch.Tensor | None:
    """Extract the primary activation Tensor from a module forward input or output."""
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output:
        first = output[0]
        if isinstance(first, torch.Tensor):
            return first
    return None


@dataclass
class TrackedForwardResult:
    """Summary of one tracked forward pass across all hooked transformer sites."""

    site_energies: dict[str, np.ndarray]
    top_next_token_id: int
    top_next_logit: float
    token_count: int


class ActivationHookTracker:
    """Registers non-leaking forward hooks on every block's MLP output, residual stream, and optional intermediate.

    Activation energy is recorded per neuron as mean absolute activation per non-pad token.
    All tensor values are detached, cast to float32 on CPU, copied into bounded NumPy
    ring buffers (deque), and cleaned up deterministically on remove_hooks().
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        max_buffer_size: int = 32,
        include_mlp_output: bool = True,
        include_residual_stream: bool = True,
        include_intermediate: bool = False,
        on_activation: Callable[[str, np.ndarray], None] | None = None,
    ) -> None:
        if max_buffer_size < 1:
            raise ValueError("max_buffer_size must be >= 1")
        if not (include_mlp_output or include_residual_stream or include_intermediate):
            raise ValueError(
                "At least one of include_mlp_output, include_residual_stream, or include_intermediate must be True"
            )

        self.model = model
        self.max_buffer_size = max_buffer_size
        self.include_mlp_output = include_mlp_output
        self.include_residual_stream = include_residual_stream
        self.include_intermediate = include_intermediate
        self.on_activation = on_activation

        self._handles: list[RemovableHandle] = []
        self._hook_points: list[HookPointInfo] = []
        self._buffers: dict[str, deque[np.ndarray]] = {}
        self._sample_counts: dict[str, int] = {}
        self._attention_mask: torch.Tensor | None = None
        self._is_attached = False
        self.mask_mismatch_count: int = 0
        self.unhooked_sites: list[str] = []
        self._warnings: list[str] = []

    @property
    def is_attached(self) -> bool:
        """Return True if forward hooks are currently registered on the model."""
        return self._is_attached

    @property
    def hook_count(self) -> int:
        """Return the number of active forward hook handles."""
        return len(self._handles)

    @property
    def hook_points(self) -> list[HookPointInfo]:
        """Return descriptors of all instrumented sites."""
        return list(self._hook_points)

    @property
    def warnings(self) -> list[str]:
        """Return deduplicated hook registration and attention-mask warnings."""
        out = list(self._warnings)
        if self.mask_mismatch_count > 0:
            out.append(
                f"Attention mask shape mismatch observed {self.mask_mismatch_count} time(s); "
                "padding-aware averaging could not be applied on mismatched passes."
            )
        return out

    def _add_warning(self, message: str) -> None:
        logger.warning(message)
        if message not in self._warnings and len(self._warnings) < 64:
            self._warnings.append(message)

    def set_attention_mask(self, attention_mask: torch.Tensor | None) -> None:
        """Set detached attention mask [batch, seq_len] for the upcoming forward pass."""
        self._attention_mask = attention_mask.detach() if attention_mask is not None else None

    def attach(self) -> list[HookPointInfo]:
        """Attach forward hooks to every transformer block."""
        if self._is_attached:
            return list(self._hook_points)

        blocks_path, blocks = discover_transformer_blocks(self.model)
        self._hook_points.clear()
        self.unhooked_sites.clear()

        for idx, block in enumerate(blocks):
            hidden_dim = _infer_block_hidden_size(block, self.model)
            mlp_match = _find_mlp_submodule(block)

            if self.include_mlp_output:
                if mlp_match is not None:
                    mlp_attr, mlp_mod = mlp_match
                    mlp_info = HookPointInfo(
                        layer_index=idx,
                        stream="mlp_output",
                        module_path=f"{blocks_path}.{idx}.{mlp_attr}",
                        num_neurons=hidden_dim,
                    )
                    self._register_site(mlp_mod, mlp_info, is_pre_hook=False)
                else:
                    unhooked_id = f"layer_{idx:02d}.mlp_output"
                    self.unhooked_sites.append(unhooked_id)
                    self._add_warning(
                        f"Site {unhooked_id} marked unhooked: no standard MLP submodule found on block {idx}."
                    )

            if self.include_intermediate:
                if mlp_match is None:
                    unhooked_id = f"layer_{idx:02d}.intermediate"
                    self.unhooked_sites.append(unhooked_id)
                    self._add_warning(
                        f"Site {unhooked_id} marked unhooked: no MLP submodule found on block {idx}."
                    )
                else:
                    mlp_attr, mlp_mod = mlp_match
                    down_match = _find_down_proj_submodule(mlp_mod)
                    if down_match is not None:
                        down_attr, down_mod = down_match
                        inter_dim = _infer_intermediate_size(down_mod, self.model, hidden_dim)
                        inter_info = HookPointInfo(
                            layer_index=idx,
                            stream="intermediate",
                            module_path=f"{blocks_path}.{idx}.{mlp_attr}.{down_attr}",
                            num_neurons=inter_dim,
                        )
                        self._register_site(down_mod, inter_info, is_pre_hook=True)
                    else:
                        unhooked_id = f"layer_{idx:02d}.intermediate"
                        self.unhooked_sites.append(unhooked_id)
                        self._add_warning(
                            f"Site {unhooked_id} marked unhooked: no down_proj submodule found inside {mlp_attr}."
                        )

            if self.include_residual_stream:
                res_info = HookPointInfo(
                    layer_index=idx,
                    stream="residual_stream",
                    module_path=f"{blocks_path}.{idx}",
                    num_neurons=hidden_dim,
                )
                self._register_site(block, res_info, is_pre_hook=False)

        self._is_attached = True
        return list(self._hook_points)

    def _record_activation_tensor(self, site_id: str, tensor: torch.Tensor) -> None:
        """Detach, average across valid tokens, and push per-sample energies to bounded buffer."""
        with torch.no_grad():
            detached = tensor.detach()
            if detached.ndim == 1:
                detached = detached.unsqueeze(0).unsqueeze(0)
            elif detached.ndim == 2:
                detached = detached.unsqueeze(0)
            elif detached.ndim > 3:
                detached = detached.reshape(-1, detached.shape[-2], detached.shape[-1])

            abs_act = detached.float().abs() if detached.dtype != torch.float32 else detached.abs()

            mask = self._attention_mask
            if mask is not None:
                if mask.ndim == 2 and mask.shape[:2] == abs_act.shape[:2]:
                    mask_f = mask.to(device=abs_act.device, dtype=torch.float32).unsqueeze(-1)
                    denom = mask_f.sum(dim=1).clamp(min=1.0)
                    energy = (abs_act * mask_f).sum(dim=1) / denom
                    del mask_f, denom
                else:
                    self.mask_mismatch_count += 1
                    logger.warning(
                        "Attention mask shape %s does not match activation shape %s at %s; "
                        "falling back to unmasked token mean.",
                        tuple(mask.shape),
                        tuple(abs_act.shape[:2]),
                        site_id,
                    )
                    energy = abs_act.mean(dim=1)
            else:
                energy = abs_act.mean(dim=1)

            energy_np = energy.cpu().numpy().astype(np.float32, copy=True)
            del detached, abs_act, energy

        buf = self._buffers[site_id]
        for row in energy_np:
            vec = np.array(row, dtype=np.float32, copy=True)
            buf.append(vec)
            self._sample_counts[site_id] += 1
            if self.on_activation is not None:
                self.on_activation(site_id, vec)

    def _register_site(self, module: nn.Module, info: HookPointInfo, *, is_pre_hook: bool) -> None:
        """Register one non-leaking forward hook or pre-hook for a canonical site_id."""
        site_id = info.site_id
        self._hook_points.append(info)
        self._buffers.setdefault(site_id, deque(maxlen=self.max_buffer_size))
        self._sample_counts.setdefault(site_id, 0)

        if is_pre_hook:
            def _pre_hook(_mod: nn.Module, inputs: tuple[Any, ...]) -> None:
                tensor = _extract_output_tensor(inputs)
                if tensor is not None:
                    self._record_activation_tensor(site_id, tensor)

            handle = module.register_forward_pre_hook(_pre_hook)
        else:
            def _hook(_mod: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
                tensor = _extract_output_tensor(output)
                if tensor is not None:
                    self._record_activation_tensor(site_id, tensor)

            handle = module.register_forward_hook(_hook)

        self._handles.append(handle)

    def get_latest(self, site_id: str) -> np.ndarray | None:
        """Return the most recent per-neuron activation energy vector for site_id."""
        buf = self._buffers.get(site_id)
        if not buf:
            return None
        return buf[-1]

    def get_buffer_snapshot(self, site_id: str) -> list[np.ndarray]:
        """Return bounded history list for a site_id."""
        buf = self._buffers.get(site_id)
        return list(buf) if buf is not None else []

    def get_latest_all(self) -> dict[str, np.ndarray]:
        """Return latest activation vector for every instrumented site."""
        return {
            site_id: buf[-1]
            for site_id, buf in self._buffers.items()
            if len(buf) > 0
        }

    def sample_count(self, site_id: str) -> int:
        """Return total number of samples observed for site_id (even beyond buffer cap)."""
        return self._sample_counts.get(site_id, 0)

    def clear_buffers(self) -> None:
        """Clear stored activation vectors while keeping hook registrations intact."""
        for buf in self._buffers.values():
            buf.clear()

    def remove_hooks(self, *, clear_buffers: bool = False) -> int:
        """Remove all registered forward hooks and release tensor references."""
        removed = 0
        for handle in self._handles:
            handle.remove()
            removed += 1
        self._handles.clear()
        self._attention_mask = None
        self._is_attached = False
        if clear_buffers:
            self.clear_buffers()
        return removed

    def __enter__(self) -> "ActivationHookTracker":
        self.attach()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.remove_hooks(clear_buffers=False)


def run_tracked_forward(
    model: nn.Module,
    tracker: ActivationHookTracker,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> TrackedForwardResult:
    """Execute one non-allocating inference pass with use_cache=False and return site energies."""
    if not tracker.is_attached:
        tracker.attach()

    tracker.set_attention_mask(attention_mask)
    try:
        with torch.inference_mode():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=False,
            )
            logits = outputs.logits
            if attention_mask is not None and attention_mask.ndim == 2:
                last_idx = int(attention_mask[0].sum().item()) - 1
                last_idx = max(0, min(last_idx, logits.shape[1] - 1))
                token_count = int(attention_mask.sum().item())
            else:
                last_idx = logits.shape[1] - 1
                token_count = int(input_ids.numel())

            next_logits = logits[0, last_idx].detach().float().cpu()
            top_val, top_id = torch.max(next_logits, dim=-1)
            top_next_token_id = int(top_id.item())
            top_next_logit = float(top_val.item())
            del outputs, logits, next_logits
    finally:
        tracker.set_attention_mask(None)

    return TrackedForwardResult(
        site_energies=tracker.get_latest_all(),
        top_next_token_id=top_next_token_id,
        top_next_logit=top_next_logit,
        token_count=token_count,
    )
