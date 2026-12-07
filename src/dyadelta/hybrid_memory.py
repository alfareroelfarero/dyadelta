"""A budgeted hybrid of progressive geometric cells and retained delta memory."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .direct_associative import DirectAssociativeMemory, DirectAssociativeState
from .geometric_memory import (
    GeometricMemory,
    GeometricMemoryConfig,
    GeometricRead,
    GeometricWrite,
    _unit,
)


@dataclass(frozen=True)
class HybridMemoryConfig:
    dimension: int = 64
    value_dim: int = 32
    capacity: int = 128
    budget: int = 32768
    charts: int = 4
    adaptive: bool = True
    retention: float = 1.0

    def __post_init__(self):
        # Validate before deriving the geometry allocation.
        GeometricMemoryConfig(
            self.dimension, self.value_dim, self.capacity, self.budget,
            self.charts, self.adaptive,
        )
        if not np.isfinite(self.retention) or not 0 < self.retention <= 1:
            raise ValueError("retention must be in (0, 1]")

    @property
    def delta_bytes(self) -> int:
        return 4 * self.dimension * self.value_dim

    def geometry_config(self) -> GeometricMemoryConfig:
        return GeometricMemoryConfig(
            self.dimension, self.value_dim, self.capacity,
            self.budget - self.delta_bytes, self.charts, self.adaptive,
        )


@dataclass(frozen=True)
class HybridRead:
    source: str
    record_id: int | None
    value: np.ndarray
    certified: bool
    geometry: GeometricRead | None = None


class HybridMemory:
    """CPU, single-owner numeric memory with explicit record and prediction modes.

    Caller supplies encoded numeric addresses/values. A trained encoder can
    produce those inputs, but training, optimizer and model assets are external.
    The delta matrix is an advisory predictor, not the resident record store.
    """

    def __init__(self, config: HybridMemoryConfig | None = None):
        self.config = c = config or HybridMemoryConfig()
        self.geometry = GeometricMemory(c.geometry_config())
        self.delta = DirectAssociativeState(
            torch.zeros((1, c.value_dim, c.dimension), dtype=torch.float32, device="cpu")
        )
        if self.state_bytes > c.budget:
            raise AssertionError("payload budget exceeded")

    @property
    def state_bytes(self) -> int:
        return self.geometry.state_bytes + self.delta.weights.numel() * self.delta.weights.element_size()

    @property
    def size(self) -> int:
        return self.geometry.size

    @torch.no_grad()
    def write(self, record_id: int, key, value) -> GeometricWrite:
        if type(record_id) is not int or not 0 <= record_id < 2**64:
            raise ValueError("record_id must be an unsigned 64-bit integer")
        x = _unit(key, self.config.dimension)
        with np.errstate(over="ignore", invalid="ignore"):
            v = np.asarray(value, dtype=np.float32)
        if v.shape != (self.config.value_dim,) or not np.isfinite(v).all():
            raise ValueError("invalid value")
        # A supplied overwrite address must still be compatible with the
        # retained cell; compatibility is not proof of exact key identity.
        hits = np.flatnonzero(self.geometry.ids[:self.size] == record_id)
        if len(hits):
            lo, hi = self.geometry.cells()
            row = int(hits[0])
            if np.any(x < lo[row]) or np.any(x > hi[row]):
                raise ValueError("overwrite key is outside its retained address cell")

        k = torch.tensor(x, dtype=torch.float32).unsqueeze(0)
        val = torch.tensor(v, dtype=torch.float32).unsqueeze(0)
        retained = self.config.retention * self.delta.weights
        prediction = torch.einsum("bda,ba->bd", retained, k)
        gate = torch.ones((1, 1, 1), dtype=torch.float32)
        # Reuse the maintained delta-rule implementation without allocating
        # unused trainable projection parameters.
        next_delta = DirectAssociativeMemory._finish_write(retained, k, val, prediction, gate)
        result = self.geometry.write(record_id, x, v)
        self.delta = next_delta
        return result

    @torch.no_grad()
    def predict(self, query) -> np.ndarray:
        q = torch.tensor(_unit(query, self.config.dimension), dtype=torch.float32)
        value = self.delta.weights[0] @ q
        if not torch.isfinite(value).all():
            raise FloatingPointError("delta prediction overflowed")
        return value.numpy().copy()

    def read(self, query, *, fallback: str = "abstain") -> HybridRead | None:
        if fallback not in ("abstain", "approximate", "delta"):
            raise ValueError("unknown fallback")
        match = self.geometry.read(query, require_certified=(fallback != "approximate"))
        if match is not None:
            source = "geometry" if match.certified else "approximate"
            return HybridRead(source, match.record_id, match.value, match.certified, match)
        if self.size and fallback == "delta":
            return HybridRead("delta", None, self.predict(query), False)
        return None

    def read_id(self, record_id: int) -> np.ndarray | None:
        return self.geometry.read_id(record_id)
