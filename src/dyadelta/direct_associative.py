from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .numerics import normalize_address


@dataclass(frozen=True)
class DirectAssociativeConfig:
    """Configuration for the confirmed direct-address associative core.

    The recurrent state is a fast-weight matrix with shape
    ``[value_dim, address_dim]`` per batch item. For the v1.6-confirmed
    profile ``address_dim=16`` and ``value_dim=32`` this is exactly 512
    float32 scalars = 2,048 bytes.
    """

    address_dim: int = 16
    value_dim: int = 32
    retention: float = 0.995

    def __post_init__(self) -> None:
        if type(self.address_dim) is not int or self.address_dim <= 0:
            raise ValueError("address_dim must be positive")
        if type(self.value_dim) is not int or self.value_dim <= 0:
            raise ValueError("value_dim must be positive")
        if not 0 < self.retention <= 1:
            raise ValueError("retention must lie in (0, 1]")

    @property
    def recurrent_state_elements(self) -> int:
        return self.address_dim * self.value_dim

    def recurrent_state_bytes(self, *, bytes_per_scalar: int = 4) -> int:
        if bytes_per_scalar <= 0:
            raise ValueError("bytes_per_scalar must be positive")
        return self.recurrent_state_elements * bytes_per_scalar


@dataclass
class DirectAssociativeState:
    weights: Tensor


class DirectAssociativeMemory(nn.Module):
    r"""Explicit key/value retained-delta fast-weight associative memory.

    The v1.6-compatible high-level surface maps supplied model-space keys and
    values through learned codecs before applying the recurrent update. v1.9
    additionally exposes encoded-address/value operations so a separate learned
    controller can own key/value projection and write/read policy without
    duplicating the storage operator.

    For a unit-normalized key ``k``, encoded value ``v`` and retained state
    ``R = rho S``, the gated update is

        S+ = R + w * (v - R k) k^T / max(||k||^2, eps).

    ``w=1`` recovers the v1.6 write; ``w=0`` applies retention only. Runtime
    retention may be zero for an explicit erase/forget ablation even though the
    stable configuration default remains in ``(0, 1]``.

    The v1.6 confirmatory experiment establishes this mechanism only under a
    controlled explicit-KV protocol with oracle write/read roles. It does not
    imply that an LLM has already learned autonomous memory routing.
    """

    profile_name = "direct-address-delta-v1.6"

    def __init__(
        self,
        model_dim: int,
        *,
        config: DirectAssociativeConfig | None = None,
    ) -> None:
        super().__init__()
        if model_dim <= 0:
            raise ValueError("model_dim must be positive")
        self.model_dim = int(model_dim)
        self.config = config or DirectAssociativeConfig()
        cfg = self.config

        # These codecs are the frozen v1.6 public surface. A v1.9 controller
        # can instead call write_encoded/read_address and own its own codecs.
        self.key_proj = nn.Linear(self.model_dim, cfg.address_dim)
        self.value_proj = nn.Linear(self.model_dim, cfg.value_dim)
        self.readout = nn.Linear(cfg.value_dim, self.model_dim, bias=False)

    @property
    def recurrent_state_elements_per_batch(self) -> int:
        return self.config.recurrent_state_elements

    def initial_state(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> DirectAssociativeState:
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if device is None:
            device = self.key_proj.weight.device
        if dtype is None:
            dtype = self.key_proj.weight.dtype
        if not dtype.is_floating_point:
            raise TypeError("state dtype must be floating point")
        weights = torch.zeros(
            batch_size,
            self.config.value_dim,
            self.config.address_dim,
            device=device,
            dtype=dtype,
        )
        return DirectAssociativeState(weights=weights)

    def _validate_state(self, state: DirectAssociativeState, *, batch_size: int | None = None) -> None:
        if not isinstance(state, DirectAssociativeState):
            raise TypeError("state must be DirectAssociativeState")
        if state.weights.ndim != 3:
            raise ValueError("state.weights must have shape [batch, value_dim, address_dim]")
        if state.weights.shape[-2:] != (
            self.config.value_dim,
            self.config.address_dim,
        ):
            raise ValueError("state shape does not match configuration")
        if batch_size is not None and state.weights.shape[0] != batch_size:
            raise ValueError("state batch size does not match input batch size")
        if not state.weights.is_floating_point():
            raise TypeError("state must be floating point")
        if not torch.isfinite(state.weights).all():
            raise ValueError("state must be finite")

    def normalize_address(self, address: Tensor) -> Tensor:
        if address.ndim != 2 or address.shape[-1] != self.config.address_dim:
            raise ValueError(
                "address must have shape "
                f"[batch, {self.config.address_dim}]"
            )
        return normalize_address(address)

    def encode_key(self, key_input: Tensor) -> Tensor:
        if key_input.ndim != 2 or key_input.shape[-1] != self.model_dim:
            raise ValueError(f"key_input must have shape [batch, {self.model_dim}]")
        return self.normalize_address(torch.tanh(self.key_proj(key_input)))

    def encode_value(self, value_input: Tensor) -> Tensor:
        if value_input.ndim != 2 or value_input.shape[-1] != self.model_dim:
            raise ValueError(f"value_input must have shape [batch, {self.model_dim}]")
        return self.value_proj(value_input)

    def decode_value_code(self, value_code: Tensor) -> Tensor:
        if value_code.ndim != 2 or value_code.shape[-1] != self.config.value_dim:
            raise ValueError(
                "value_code must have shape "
                f"[batch, {self.config.value_dim}]"
            )
        return self.readout(value_code)

    def read_address_code(
        self,
        query_address: Tensor,
        state: DirectAssociativeState,
    ) -> Tensor:
        query = self.normalize_address(query_address)
        self._validate_state(state, batch_size=query.shape[0])
        if query.device != state.weights.device or query.dtype != state.weights.dtype:
            raise ValueError("query and state must have the same device and dtype")
        code = torch.einsum("bda,ba->bd", state.weights, query)
        if not torch.isfinite(code).all():
            raise FloatingPointError("memory read overflowed the executed dtype")
        return code

    def read_address(
        self,
        query_address: Tensor,
        state: DirectAssociativeState,
    ) -> Tensor:
        return self.decode_value_code(self.read_address_code(query_address, state))

    def read_code(self, query_input: Tensor, state: DirectAssociativeState) -> Tensor:
        query = self.encode_key(query_input)
        return self.read_address_code(query, state)

    def read(self, query_input: Tensor, state: DirectAssociativeState) -> Tensor:
        return self.decode_value_code(self.read_code(query_input, state))

    def _control_tensor(
        self,
        value: float | Tensor | None,
        *,
        default: float,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        name: str,
    ) -> Tensor:
        if value is None:
            control = torch.full((batch_size, 1, 1), default, device=device, dtype=dtype)
        elif isinstance(value, Tensor):
            control = value.to(device=device, dtype=dtype)
            if control.ndim == 0:
                control = control.expand(batch_size).reshape(batch_size, 1, 1)
            elif control.shape == (batch_size,):
                control = control[:, None, None]
            elif control.shape == (batch_size, 1):
                control = control[:, :, None]
            elif control.shape != (batch_size, 1, 1):
                raise ValueError(
                    f"{name} must be scalar or have shape [batch], [batch, 1], or [batch, 1, 1]"
                )
        else:
            control = torch.full(
                (batch_size, 1, 1),
                float(value),
                device=device,
                dtype=dtype,
            )
        if not torch.isfinite(control).all():
            raise ValueError(f"{name} must be finite")
        detached = control.detach()
        if bool((detached < 0).any()) or bool((detached > 1).any()):
            raise ValueError(f"{name} must lie in [0, 1]")
        return control

    def write_encoded(
        self,
        key_address: Tensor,
        value_code: Tensor,
        state: DirectAssociativeState,
        *,
        write_gate: float | Tensor | None = None,
        retention: float | Tensor | None = None,
    ) -> DirectAssociativeState:
        key = self.normalize_address(key_address)
        batch_size = key.shape[0]
        self._validate_state(state, batch_size=batch_size)
        self._validate_write_inputs(key, value_code, state)

        rho = self._control_tensor(
            retention,
            default=self.config.retention,
            batch_size=batch_size,
            device=state.weights.device,
            dtype=state.weights.dtype,
            name="retention",
        )
        gate = self._control_tensor(
            write_gate,
            default=1.0,
            batch_size=batch_size,
            device=state.weights.device,
            dtype=state.weights.dtype,
            name="write_gate",
        )

        retained = rho * state.weights
        prediction = torch.einsum("bda,ba->bd", retained, key)
        return self._finish_write(retained, key, value_code, prediction, gate)

    def _validate_write_inputs(
        self, key: Tensor, value_code: Tensor, state: DirectAssociativeState
    ) -> None:
        batch_size = key.shape[0]
        if value_code.ndim != 2 or value_code.shape != (batch_size, self.config.value_dim):
            raise ValueError(
                "value_code must have shape "
                f"[batch, {self.config.value_dim}]"
            )
        if any(t.device != state.weights.device or t.dtype != state.weights.dtype
               for t in (key, value_code)):
            raise ValueError("key, value and state must have the same device and dtype")
        if not torch.isfinite(value_code).all():
            raise ValueError("value_code must be finite")

    def _read_then_write_unit_retention(
        self,
        key_address: Tensor,
        value_code: Tensor,
        state: DirectAssociativeState,
        *,
        write_gate: Tensor,
    ) -> tuple[Tensor, DirectAssociativeState]:
        """Reuse the read as the delta prediction when retention is exactly one."""
        key = self.normalize_address(key_address)
        self._validate_state(state, batch_size=key.shape[0])
        if key.device != state.weights.device or key.dtype != state.weights.dtype:
            raise ValueError("query and state must have the same device and dtype")
        prediction = torch.einsum("bda,ba->bd", state.weights, key)
        if not torch.isfinite(prediction).all():
            raise FloatingPointError("memory read overflowed the executed dtype")
        self._validate_write_inputs(key, value_code, state)
        gate = self._control_tensor(
            write_gate,
            default=1.0,
            batch_size=key.shape[0],
            device=state.weights.device,
            dtype=state.weights.dtype,
            name="write_gate",
        )
        return prediction, self._finish_write(state.weights, key, value_code, prediction, gate)

    @staticmethod
    def _finish_write(
        retained: Tensor, key: Tensor, value_code: Tensor, prediction: Tensor, gate: Tensor
    ) -> DirectAssociativeState:
        eps = torch.finfo(retained.dtype).eps
        key_energy = key.square().sum(dim=-1, keepdim=True).clamp_min(eps)
        correction = value_code - prediction
        delta = correction[:, :, None] * key[:, None, :] / key_energy[:, :, None]
        weights = retained + gate * delta
        if not torch.isfinite(weights).all():
            raise FloatingPointError("memory update overflowed the executed dtype")
        return DirectAssociativeState(weights=weights)

    def write(
        self,
        key_input: Tensor,
        value_input: Tensor,
        state: DirectAssociativeState,
    ) -> DirectAssociativeState:
        if key_input.shape[0] != state.weights.shape[0]:
            raise ValueError("key_input and state batch sizes must match")
        if value_input.shape[0] != state.weights.shape[0]:
            raise ValueError("value_input and state batch sizes must match")
        return self.write_encoded(
            self.encode_key(key_input),
            self.encode_value(value_input),
            state,
        )


__all__ = [
    "DirectAssociativeConfig",
    "DirectAssociativeMemory",
    "DirectAssociativeState",
]
