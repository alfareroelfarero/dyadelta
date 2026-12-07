from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
from types import TracebackType
from typing import Any

import torch
from torch import Tensor, nn
from typing_extensions import Self

from .controller import LearnedControllerMemoryAdapter
from .direct_associative import DirectAssociativeState


@dataclass
class HFMemorySession:
    """Caller-owned recurrent state for a HuggingFace hidden-state boundary.

    The session deliberately owns only the explicit associative state. It does
    not own or preserve a Transformer KV cache. Long-context causal tests must
    call the wrapped model with ``use_cache=False`` and without
    ``past_key_values`` across chunk boundaries.
    """

    state: DirectAssociativeState | None = None
    enabled: bool = True
    reset_state_each_step: bool = False

    def reset(self) -> None:
        self.state = None

    def detach_(self) -> None:
        if self.state is not None:
            self.state = DirectAssociativeState(weights=self.state.weights.detach())

    def export_weights(self, *, cpu: bool = True) -> Tensor | None:
        if self.state is None:
            return None
        weights = self.state.weights.detach().clone()
        return weights.cpu() if cpu else weights

    def load_weights(self, weights: Tensor | None) -> None:
        if weights is None:
            self.state = None
            return
        if weights.ndim != 3 or any(dim <= 0 for dim in weights.shape):
            raise ValueError("weights must have shape [batch, value_dim, address_dim]")
        if not weights.is_floating_point() or not torch.isfinite(weights).all():
            raise ValueError("session weights must be finite floating-point tensors")
        self.state = DirectAssociativeState(weights=weights.detach().clone())


def resolve_module(root: nn.Module, path: str) -> nn.Module:
    """Resolve a dotted module path, including numeric ModuleList indices."""

    if not path:
        raise ValueError("module path must be non-empty")
    module: nn.Module = root
    for part in path.split("."):
        if part in module._modules:
            module = module._modules[part]
            continue
        if part.isdigit() and isinstance(module, (nn.ModuleList, nn.Sequential)):
            module = module[int(part)]
            continue
        raise ValueError(f"cannot resolve module path component {part!r} in {path!r}")
    return module


def _extract_hidden(output: Any) -> tuple[Tensor, Any]:
    if isinstance(output, Tensor):
        return output, ("tensor", None)
    if isinstance(output, tuple) and output and isinstance(output[0], Tensor):
        return output[0], ("tuple", output[1:])
    if isinstance(output, list) and output and isinstance(output[0], Tensor):
        return output[0], ("list", output[1:])
    raise TypeError("memory boundary expects a Tensor or tuple/list whose first item is a Tensor")


def _replace_hidden(hidden: Tensor, recipe: Any) -> Any:
    kind, tail = recipe
    if kind == "tensor":
        return hidden
    if kind == "tuple":
        return (hidden, *tail)
    if kind == "list":
        return [hidden, *tail]
    raise RuntimeError(f"unknown output reconstruction kind: {kind}")


class HFMemoryBoundary(AbstractContextManager["HFMemoryBoundary"]):
    """Inject learned explicit memory after one decoder/module boundary.

    This adapter is intentionally model-family agnostic. It attaches a forward
    hook to a selected module whose output hidden state has shape ``[B, T, D]``.
    The hook runs ``LearnedControllerMemoryAdapter`` and replaces the boundary
    hidden state with its memory-fused output while carrying an explicit
    ``HFMemorySession`` between independent model calls/chunks.

    The boundary does *not* persist HuggingFace ``past_key_values``. That
    separation is required for the future causal proof: distant information
    must cross the chunk boundary through this explicit memory state rather
    than a hidden KV cache.
    """

    def __init__(
        self,
        model: nn.Module,
        adapter: LearnedControllerMemoryAdapter,
        *,
        module_path: str,
        session: HFMemorySession | None = None,
        detach_state_after_forward: bool = True,
    ) -> None:
        self.model = model
        self.adapter = adapter
        self.module_path = module_path
        self.session = session or HFMemorySession()
        self.detach_state_after_forward = bool(detach_state_after_forward)
        self.module = resolve_module(model, module_path)
        self._handle: Any = None
        self._pending_token_mask: Tensor | None = None
        self.last_write_gates: Tensor | None = None
        self.last_read_gates: Tensor | None = None
        self.last_addresses: Tensor | None = None

    @property
    def attached(self) -> bool:
        return self._handle is not None

    def attach(self) -> Self:
        if self.attached:
            return self
        self._handle = self.module.register_forward_hook(self._hook)
        return self

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._pending_token_mask = None

    def reset(self) -> None:
        self.session.reset()
        self.last_write_gates = None
        self.last_read_gates = None
        self.last_addresses = None

    def set_token_mask(self, token_mask: Tensor | None) -> None:
        if token_mask is not None:
            if token_mask.ndim != 2:
                raise ValueError("token_mask must have shape [batch, time]")
            if not torch.all((token_mask == 0) | (token_mask == 1)):
                raise ValueError("token_mask must contain only 0 or 1")
        self._pending_token_mask = token_mask

    def _hook(self, module: nn.Module, inputs: tuple[Any, ...], output: Any) -> Any:
        del module, inputs
        if not self.session.enabled:
            self._pending_token_mask = None
            return output

        hidden, recipe = _extract_hidden(output)
        if hidden.ndim != 3:
            raise ValueError("boundary hidden state must have shape [batch, time, model_dim]")
        if hidden.shape[-1] != self.adapter.model_dim:
            raise ValueError(
                f"boundary hidden dim {hidden.shape[-1]} does not match adapter model_dim "
                f"{self.adapter.model_dim}"
            )
        token_mask = self._pending_token_mask
        self._pending_token_mask = None
        if token_mask is not None and token_mask.shape != hidden.shape[:2]:
            raise ValueError(
                "token mask shape does not match boundary hidden state: "
                f"{tuple(token_mask.shape)} != {tuple(hidden.shape[:2])}"
            )
        if self.session.state is not None:
            state = self.session.state
            expected_batch = hidden.shape[0]
            if state.weights.shape[0] != expected_batch:
                raise ValueError(
                    "memory session batch size changed; reset or load a matching state explicitly"
                )
            if state.weights.device != hidden.device or state.weights.dtype != hidden.dtype:
                state = DirectAssociativeState(
                    weights=state.weights.to(device=hidden.device, dtype=hidden.dtype)
                )
        else:
            state = None

        result = self.adapter(
            hidden,
            memory_state=state,
            valid_mask=(
                None
                if token_mask is None
                else token_mask.to(device=hidden.device, dtype=torch.bool)
            ),
            reset_state_each_step=self.session.reset_state_each_step,
        )
        self.session.state = result.memory_state
        self.last_write_gates = result.write_gates.detach()
        self.last_read_gates = result.read_gates.detach()
        self.last_addresses = result.addresses.detach()
        if self.detach_state_after_forward:
            self.session.detach_()
        return _replace_hidden(result.hidden_states, recipe)

    def __enter__(self) -> Self:
        return self.attach()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.detach()


class HFNoKVChunkRunner:
    """Minimal chunk runner that forbids cross-chunk HuggingFace KV state.

    It is intentionally small and does not call ``generate``. Benchmark code
    feeds independent chunks through the base model while the attached
    ``HFMemoryBoundary`` is the only allowed persistent neural state.
    HuggingFace attention masks are forwarded to the memory adapter so padding
    is exactly state-neutral.
    """

    def __init__(self, model: nn.Module, boundary: HFMemoryBoundary) -> None:
        if boundary.model is not model:
            raise ValueError("boundary must be attached to the same model")
        self.model = model
        self.boundary = boundary

    def forward_chunk(self, **model_inputs: Any) -> Any:
        if model_inputs.get("past_key_values") is not None:
            raise ValueError("past_key_values are forbidden across the causal memory boundary")
        if model_inputs.get("use_cache") is True:
            raise ValueError("use_cache=True is forbidden in no-KV memory proofs")
        if not self.boundary.attached:
            raise RuntimeError("attach the memory boundary before forwarding chunks")
        clean = dict(model_inputs)
        clean["use_cache"] = False
        clean.pop("past_key_values", None)
        attention_mask = clean.get("attention_mask")
        self.boundary.set_token_mask(attention_mask)
        try:
            return self.model(**clean)
        finally:
            self.boundary.set_token_mask(None)


__all__ = [
    "HFMemoryBoundary",
    "HFMemorySession",
    "HFNoKVChunkRunner",
    "resolve_module",
]
