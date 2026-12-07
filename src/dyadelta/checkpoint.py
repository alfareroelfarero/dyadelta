"""Atomic, tensor-only snapshots of caller-owned direct associative state."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch

from .direct_associative import DirectAssociativeMemory, DirectAssociativeState


def _digest(weights: torch.Tensor) -> str:
    header = json.dumps({"shape": list(weights.shape), "dtype": str(weights.dtype)}, sort_keys=True)
    raw = weights.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(header.encode() + b"\0" + raw).hexdigest()


def save_direct_state(path: str | Path, memory: DirectAssociativeMemory,
                      state: DirectAssociativeState) -> None:
    """Snapshot detached state; replace an existing checkpoint atomically.

    Checksums detect accidental corruption, not malicious rewriting. The
    checkpoint contains no model weights, history, executable classes or KV cache.
    """
    memory._validate_state(state)
    weights = state.weights.detach().cpu().contiguous().clone()
    payload = {"schema_version": 1, "weights": weights, "sha256": _digest(weights)}
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        if hasattr(os, "O_DIRECTORY"):
            directory = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_direct_state(path: str | Path, memory: DirectAssociativeMemory,
                      *, device: str | torch.device = "cpu") -> DirectAssociativeState:
    """Load with weights_only=True and validate schema, shape, finiteness and hash."""
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError("invalid or unreadable memory checkpoint") from error
    if not isinstance(payload, dict) or set(payload) != {"schema_version", "weights", "sha256"}:
        raise ValueError("invalid memory checkpoint schema")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        raise ValueError("unsupported memory checkpoint version")
    weights = payload["weights"]
    if not isinstance(weights, torch.Tensor):
        raise TypeError("checkpoint weights must be a tensor")
    state = DirectAssociativeState(weights)
    memory._validate_state(state)
    if _digest(weights) != payload["sha256"]:
        raise ValueError("memory checkpoint checksum mismatch")
    return DirectAssociativeState(weights.to(device=device).clone())
