"""Adaptive dyadic-delta numeric memory."""

from ._version import __version__
from .checkpoint import load_direct_state, save_direct_state
from .controller import (
    LearnedControllerMemoryAdapter,
    LearnedControllerMemoryOutput,
    LearnedMemoryController,
    MemoryControl,
)
from .direct_associative import (
    DirectAssociativeConfig,
    DirectAssociativeMemory,
    DirectAssociativeState,
)
from .geometric_memory import (
    GeometricMemory,
    GeometricMemoryConfig,
    GeometricRead,
    GeometricWrite,
)
from .hf_boundary import HFMemoryBoundary, HFMemorySession, HFNoKVChunkRunner, resolve_module
from .hybrid_memory import HybridMemory, HybridMemoryConfig, HybridRead
from .state_size import memory_state_nbytes, state_nbytes

DyadeltaMemory = HybridMemory
DyadeltaConfig = HybridMemoryConfig

__all__ = [
    "DirectAssociativeConfig",
    "DirectAssociativeMemory",
    "DirectAssociativeState",
    "DyadeltaConfig",
    "DyadeltaMemory",
    "GeometricMemory",
    "GeometricMemoryConfig",
    "GeometricRead",
    "GeometricWrite",
    "HFMemoryBoundary",
    "HFMemorySession",
    "HFNoKVChunkRunner",
    "HybridMemory",
    "HybridMemoryConfig",
    "HybridRead",
    "LearnedControllerMemoryAdapter",
    "LearnedControllerMemoryOutput",
    "LearnedMemoryController",
    "MemoryControl",
    "__version__",
    "load_direct_state",
    "memory_state_nbytes",
    "resolve_module",
    "save_direct_state",
    "state_nbytes",
]
