"""Deterministic, offline presentation of the integrated Dyadelta core."""

from __future__ import annotations

import numpy as np

from ._version import __version__
from .hybrid_memory import HybridMemory, HybridMemoryConfig


def run_hybrid_demo() -> dict[str, object]:
    memory = HybridMemory(HybridMemoryConfig(16, 1, 4, 304, 1))
    x, y = np.eye(16)[:2]
    for i in range(4):
        memory.write(i, x, [i])
    initial_bytes = memory.state_bytes
    before = memory.geometry.precision_bits
    ambiguous = memory.read(x)
    fallback = memory.read(x, fallback="delta")
    result = memory.write(4, y, [40])
    after = memory.geometry.precision_bits
    winner = memory.read(y)
    overwrite = memory.write(4, y, [41])
    latest = memory.read(y)
    checks = {
        "ambiguous_read_abstains": ambiguous is None,
        "prediction_is_not_record": (
            fallback is not None and not fallback.certified and fallback.record_id is None
        ),
        "fifo_eviction": result.evicted_id == 0 and memory.read_id(0) is None,
        "local_precision_transfer": result.donor is not None and all(
            before[i] == after[i] for i in range(4) if i not in (result.row, result.donor)
        ),
        "certified_retrieval": (
            winner is not None and winner.certified and winner.record_id == 4
        ),
        "latest_value": latest is not None and latest.certified and latest.value.tolist() == [41],
        "value_only_overwrite": not overwrite.address_changed
        and after == memory.geometry.precision_bits,
        "bounded_payload": initial_bytes == memory.state_bytes <= memory.config.budget,
    }
    return {
        "version": __version__,
        "status": "PASS" if all(checks.values()) else "FAIL",
        "backend": "HybridMemory",
        "device": "cpu",
        "budget_bytes": memory.config.budget,
        "state_bytes": memory.state_bytes,
        "matrix_bytes": memory.config.delta_bytes,
        "geometry_bytes": memory.geometry.state_bytes,
        "resident_records": memory.size,
        "precision_before": list(before),
        "precision_after": list(after),
        "receiver_row": result.row,
        "donor_row": result.donor,
        "checks": checks,
        "scope": "Deterministic numeric API example, not a retrieval benchmark or LLM result.",
    }
