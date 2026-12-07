from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass

import torch
from torch import Tensor, nn


def state_nbytes(state: object) -> int:
    """Return exact tensor storage bytes represented by a recurrent state tree.

    Complex tensors are accounted with their true element size, so a complex64
    LRU state correctly costs twice as many bytes per element as float32 state.
    Dataclass, mapping, tuple and list containers are traversed recursively.
    """

    if state is None:
        return 0
    if isinstance(state, Tensor):
        return state.numel() * state.element_size()
    if is_dataclass(state) and not isinstance(state, type):
        return sum(state_nbytes(getattr(state, field.name)) for field in fields(state))
    if isinstance(state, Mapping):
        return sum(state_nbytes(value) for value in state.values())
    if isinstance(state, Sequence) and not isinstance(state, (str, bytes, bytearray)):
        return sum(state_nbytes(value) for value in state)
    raise TypeError(f"unsupported recurrent-state object: {type(state).__name__}")


def memory_state_nbytes(
    memory: nn.Module,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> int:
    """Instantiate one batch item of a memory backend and count state bytes."""

    initial_state = getattr(memory, "initial_state", None)
    if initial_state is None:
        return 0
    state = initial_state(batch_size=1, device=device, dtype=dtype)
    return state_nbytes(state)
