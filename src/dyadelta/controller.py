from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .direct_associative import (
    DirectAssociativeConfig,
    DirectAssociativeMemory,
    DirectAssociativeState,
)
from .numerics import normalize_address


@dataclass(frozen=True)
class MemoryControl:
    """Per-token differentiable control signals for one associative state."""

    address: Tensor
    value: Tensor
    write_gate: Tensor
    read_gate: Tensor
    retention: Tensor


class LearnedMemoryController(nn.Module):
    """Minimal hidden-state controller for direct retained-delta memory.

    The first v1.9 controller deliberately contains only linear projectors,
    sigmoid scalar gates, optional LayerNorm, and unit address normalization.
    No multibank routing, quasicrystal coordinates, complex state, MoE, or
    fractal decay is present in this class.
    """

    def __init__(
        self,
        model_dim: int,
        address_dim: int,
        value_dim: int,
        *,
        fixed_retention: float = 0.995,
        learn_retention: bool = False,
        write_gate_bias: float = -1.0,
        read_gate_bias: float = -1.0,
        pre_norm: bool = True,
    ) -> None:
        super().__init__()
        if model_dim <= 0 or address_dim <= 0 or value_dim <= 0:
            raise ValueError("model_dim, address_dim, and value_dim must be positive")
        if not 0 <= fixed_retention <= 1:
            raise ValueError("fixed_retention must lie in [0, 1]")

        self.model_dim = int(model_dim)
        self.address_dim = int(address_dim)
        self.value_dim = int(value_dim)
        self.fixed_retention = float(fixed_retention)
        self.learn_retention = bool(learn_retention)

        self.pre_norm = nn.LayerNorm(self.model_dim) if pre_norm else nn.Identity()
        self.address_projector = nn.Linear(self.model_dim, self.address_dim)
        self.value_projector = nn.Linear(self.model_dim, self.value_dim)
        self.write_gate_projector = nn.Linear(self.model_dim, 1)
        self.read_gate_projector = nn.Linear(self.model_dim, 1)
        self.retention_gate_projector = (
            nn.Linear(self.model_dim, 1) if self.learn_retention else None
        )

        nn.init.constant_(self.write_gate_projector.bias, write_gate_bias)
        nn.init.constant_(self.read_gate_projector.bias, read_gate_bias)
        if self.retention_gate_projector is not None:
            clipped = min(max(self.fixed_retention, 1e-4), 1.0 - 1e-4)
            logit = torch.logit(torch.tensor(clipped)).item()
            nn.init.zeros_(self.retention_gate_projector.weight)
            nn.init.constant_(self.retention_gate_projector.bias, logit)

    def normalize_address(self, address: Tensor) -> Tensor:
        return normalize_address(address)

    def forward(self, hidden_state: Tensor) -> MemoryControl:
        if hidden_state.ndim != 2 or hidden_state.shape[-1] != self.model_dim:
            raise ValueError(f"hidden_state must have shape [batch, {self.model_dim}]")
        x = self.pre_norm(hidden_state)
        address = self.normalize_address(self.address_projector(x))
        value = self.value_projector(x)
        write_gate = torch.sigmoid(self.write_gate_projector(x))
        read_gate = torch.sigmoid(self.read_gate_projector(x))
        if self.retention_gate_projector is None:
            retention = torch.full_like(write_gate, self.fixed_retention)
        else:
            retention = torch.sigmoid(self.retention_gate_projector(x))
        return MemoryControl(
            address=address,
            value=value,
            write_gate=write_gate,
            read_gate=read_gate,
            retention=retention,
        )

    def forward_sequence(self, hidden_states: Tensor) -> MemoryControl:
        """Project all time steps in one batch while preserving per-token controls."""
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.model_dim:
            raise ValueError(
                f"hidden_states must have shape [batch, time, {self.model_dim}]"
            )
        batch_size, time, _ = hidden_states.shape
        flattened = self.forward(hidden_states.reshape(batch_size * time, self.model_dim))
        return MemoryControl(
            address=flattened.address.reshape(batch_size, time, self.address_dim),
            value=flattened.value.reshape(batch_size, time, self.value_dim),
            write_gate=flattened.write_gate.reshape(batch_size, time, 1),
            read_gate=flattened.read_gate.reshape(batch_size, time, 1),
            retention=flattened.retention.reshape(batch_size, time, 1),
        )


@dataclass
class LearnedControllerMemoryOutput:
    hidden_states: Tensor
    memory_state: DirectAssociativeState
    addresses: Tensor
    read_codes: Tensor
    write_gates: Tensor
    read_gates: Tensor
    retentions: Tensor


class LearnedControllerMemoryAdapter(nn.Module):
    """Sequence adapter with explicit caller-owned recurrent state.

    Default token order is read-before-write:

    ``control(h_t) -> read(S_{t-1}) -> residual fuse -> write -> S_t``.

    Oracle gate overrides exist only for controlled upper-bound experiments;
    learned-controller experiments must not pass them. ``reset_state_each_step``
    provides an exact same-weight causal control with no state transmission
    between tokens.
    """

    def __init__(
        self,
        model_dim: int,
        *,
        memory: DirectAssociativeMemory | None = None,
        controller: LearnedMemoryController | None = None,
        memory_config: DirectAssociativeConfig | None = None,
        fixed_retention: float | None = None,
        learn_retention: bool = False,
        read_before_write: bool = True,
        freeze_memory_codecs: bool = True,
    ) -> None:
        super().__init__()
        if model_dim <= 0:
            raise ValueError("model_dim must be positive")
        if memory is not None and memory_config is not None:
            raise ValueError("pass memory or memory_config, not both")

        self.model_dim = int(model_dim)
        self.memory = memory or DirectAssociativeMemory(
            self.model_dim,
            config=memory_config,
        )
        if self.memory.model_dim != self.model_dim:
            raise ValueError("memory model_dim must match adapter model_dim")

        retention = (
            self.memory.config.retention if fixed_retention is None else fixed_retention
        )
        self.controller = controller or LearnedMemoryController(
            model_dim=self.model_dim,
            address_dim=self.memory.config.address_dim,
            value_dim=self.memory.config.value_dim,
            fixed_retention=retention,
            learn_retention=learn_retention,
        )
        if self.controller.model_dim != self.model_dim:
            raise ValueError("controller model_dim must match adapter model_dim")
        if self.controller.address_dim != self.memory.config.address_dim:
            raise ValueError("controller address_dim must match memory address_dim")
        if self.controller.value_dim != self.memory.config.value_dim:
            raise ValueError("controller value_dim must match memory value_dim")

        self.read_before_write = bool(read_before_write)
        self.freeze_memory_codecs = bool(freeze_memory_codecs)
        if self.freeze_memory_codecs:
            # v1.9 controller owns key/value projection. The v1.6 codecs remain
            # on the memory object for backward compatibility but are inactive
            # and excluded from trainable-parameter accounting in this adapter.
            for parameter in self.memory.key_proj.parameters():
                parameter.requires_grad_(False)
            for parameter in self.memory.value_proj.parameters():
                parameter.requires_grad_(False)

    def initial_state(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> DirectAssociativeState:
        return self.memory.initial_state(batch_size, device=device, dtype=dtype)

    def _prepare_override(
        self,
        override: Tensor | None,
        *,
        batch_size: int,
        time: int,
        name: str,
    ) -> Tensor | None:
        if override is None:
            return None
        if override.shape == (batch_size, time):
            override = override.unsqueeze(-1)
        if override.shape != (batch_size, time, 1):
            raise ValueError(f"{name} must have shape [batch, time] or [batch, time, 1]")
        detached = override.detach()
        if not torch.isfinite(detached).all():
            raise ValueError(f"{name} must be finite")
        if bool((detached < 0).any()) or bool((detached > 1).any()):
            raise ValueError(f"{name} must lie in [0, 1]")
        return override

    def forward(
        self,
        hidden_states: Tensor,
        memory_state: DirectAssociativeState | None = None,
        *,
        write_gate_override: Tensor | None = None,
        read_gate_override: Tensor | None = None,
        retention_override: Tensor | None = None,
        reset_state_each_step: bool = False,
        valid_mask: Tensor | None = None,
        fuse_unit_retention: bool = True,
    ) -> LearnedControllerMemoryOutput:
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.model_dim:
            raise ValueError(
                f"hidden_states must have shape [batch, time, {self.model_dim}]"
            )
        batch_size, time, _ = hidden_states.shape
        if batch_size <= 0:
            raise ValueError("batch size must be positive")
        if valid_mask is not None:
            if valid_mask.shape != (batch_size, time) or valid_mask.dtype != torch.bool:
                raise ValueError("valid_mask must be bool with shape [batch, time]")
            if valid_mask.device != hidden_states.device:
                raise ValueError("valid_mask must be on the hidden-state device")

        write_gate_override = self._prepare_override(
            write_gate_override,
            batch_size=batch_size,
            time=time,
            name="write_gate_override",
        )
        read_gate_override = self._prepare_override(
            read_gate_override,
            batch_size=batch_size,
            time=time,
            name="read_gate_override",
        )
        retention_override = self._prepare_override(
            retention_override,
            batch_size=batch_size,
            time=time,
            name="retention_override",
        )

        state = memory_state
        if state is None:
            state = self.initial_state(
                batch_size,
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )

        self.memory._validate_state(state, batch_size=batch_size)
        if state.weights.device != hidden_states.device or state.weights.dtype != hidden_states.dtype:
            raise ValueError("memory state and hidden_states must have the same device and dtype")
        controller_inputs = (
            hidden_states if valid_mask is None
            else hidden_states.masked_fill(~valid_mask[..., None], 0)
        )
        controls = self.controller.forward_sequence(controller_inputs)

        # Subclasses may implement distinct read or write semantics. Overrides can
        # carry retention gradients even when their current value is exactly one.
        fused_step = (
            time > 0
            and fuse_unit_retention
            and self.read_before_write
            and type(self.memory) is DirectAssociativeMemory
            and type(self.controller) is LearnedMemoryController
            and self.controller.retention_gate_projector is None
            and self.controller.fixed_retention == 1.0
            and retention_override is None
            and not controls.retention.requires_grad
            and bool((controls.retention == 1).all())
        )

        outputs: list[Tensor] = []
        addresses: list[Tensor] = []
        read_codes: list[Tensor] = []
        write_gates: list[Tensor] = []
        read_gates: list[Tensor] = []
        retentions: list[Tensor] = []

        for index in range(time):
            if reset_state_each_step:
                zero_state = self.initial_state(
                    batch_size,
                    device=hidden_states.device,
                    dtype=hidden_states.dtype,
                )
                state = zero_state if valid_mask is None else DirectAssociativeState(
                    torch.where(valid_mask[:, index, None, None], zero_state.weights, state.weights)
                )

            hidden = hidden_states[:, index]
            write_gate = (
                controls.write_gate[:, index]
                if write_gate_override is None
                else write_gate_override[:, index].to(
                    device=hidden.device,
                    dtype=hidden.dtype,
                )
            )
            read_gate = (
                controls.read_gate[:, index]
                if read_gate_override is None
                else read_gate_override[:, index].to(
                    device=hidden.device,
                    dtype=hidden.dtype,
                )
            )
            retention = (
                controls.retention[:, index]
                if retention_override is None
                else retention_override[:, index].to(
                    device=hidden.device,
                    dtype=hidden.dtype,
                )
            )

            if valid_mask is not None:
                active = valid_mask[:, index, None]
                write_gate = torch.where(active, write_gate, torch.zeros_like(write_gate))
                read_gate = torch.where(active, read_gate, torch.zeros_like(read_gate))
                retention = torch.where(active, retention, torch.ones_like(retention))

            if fused_step:
                read_code, state = self.memory._read_then_write_unit_retention(
                    controls.address[:, index],
                    controls.value[:, index],
                    state,
                    write_gate=write_gate,
                )
                read_hidden = self.memory.decode_value_code(read_code)
                fused = hidden + read_gate * read_hidden
            elif self.read_before_write:
                read_code = self.memory.read_address_code(controls.address[:, index], state)
                read_hidden = self.memory.decode_value_code(read_code)
                fused = hidden + read_gate * read_hidden
                state = self.memory.write_encoded(
                    controls.address[:, index],
                    controls.value[:, index],
                    state,
                    write_gate=write_gate,
                    retention=retention,
                )
            else:
                state = self.memory.write_encoded(
                    controls.address[:, index],
                    controls.value[:, index],
                    state,
                    write_gate=write_gate,
                    retention=retention,
                )
                read_code = self.memory.read_address_code(controls.address[:, index], state)
                read_hidden = self.memory.decode_value_code(read_code)
                fused = hidden + read_gate * read_hidden

            outputs.append(fused)
            addresses.append(controls.address[:, index])
            read_codes.append(read_code)
            write_gates.append(write_gate)
            read_gates.append(read_gate)
            retentions.append(retention)

        if time == 0:
            empty_hidden = hidden_states.new_empty(batch_size, 0, self.model_dim)
            empty_address = hidden_states.new_empty(
                batch_size, 0, self.memory.config.address_dim
            )
            empty_value = hidden_states.new_empty(
                batch_size, 0, self.memory.config.value_dim
            )
            empty_gate = hidden_states.new_empty(batch_size, 0, 1)
            return LearnedControllerMemoryOutput(
                hidden_states=empty_hidden,
                memory_state=state,
                addresses=empty_address,
                read_codes=empty_value,
                write_gates=empty_gate,
                read_gates=empty_gate.clone(),
                retentions=empty_gate.clone(),
            )

        return LearnedControllerMemoryOutput(
            hidden_states=torch.stack(outputs, dim=1),
            memory_state=state,
            addresses=torch.stack(addresses, dim=1),
            read_codes=torch.stack(read_codes, dim=1),
            write_gates=torch.stack(write_gates, dim=1),
            read_gates=torch.stack(read_gates, dim=1),
            retentions=torch.stack(retentions, dim=1),
        )


__all__ = [
    "LearnedControllerMemoryAdapter",
    "LearnedControllerMemoryOutput",
    "LearnedMemoryController",
    "MemoryControl",
]
