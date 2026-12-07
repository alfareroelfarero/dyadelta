from __future__ import annotations

import json
import subprocess
import sys

import pytest
import torch

from dyadelta.checkpoint import load_direct_state, save_direct_state
from dyadelta.direct_associative import DirectAssociativeConfig, DirectAssociativeMemory


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.float16, torch.bfloat16])
def test_snapshot_roundtrip_keeps_exact_tensor_bytes_and_detaches_graph(tmp_path, dtype):
    memory = DirectAssociativeMemory(4, config=DirectAssociativeConfig(address_dim=4, value_dim=3))
    state = memory.initial_state(2, dtype=dtype)
    state.weights = torch.randn(2, 3, 4).to(dtype).requires_grad_()
    expected = state.weights.detach().clone()
    path = tmp_path / "state.pt"
    save_direct_state(path, memory, state)
    with torch.no_grad():
        state.weights.add_(1)
    restored = load_direct_state(path, memory)
    assert restored.weights.dtype == dtype
    assert not restored.weights.requires_grad
    assert restored.weights.data_ptr() != state.weights.data_ptr()
    assert torch.equal(restored.weights, expected)


@pytest.mark.parametrize("damage", ["weights", "version", "shape", "nan", "schema", "truncated"])
def test_corrupt_checkpoint_is_rejected(tmp_path, damage):
    memory = DirectAssociativeMemory(4, config=DirectAssociativeConfig(address_dim=4, value_dim=3))
    path = tmp_path / "state.pt"
    save_direct_state(path, memory, memory.initial_state(1))
    payload = torch.load(path, weights_only=True)
    if damage == "weights":
        payload["weights"][0, 0, 0] += 1
    elif damage == "version":
        payload["schema_version"] = 2
    elif damage == "shape":
        payload["weights"] = torch.zeros(1, 2, 4)
    elif damage == "nan":
        payload["weights"][0, 0, 0] = float("nan")
    elif damage == "schema":
        payload["history"] = []
    else:
        path.write_bytes(b"truncated")
    if damage != "truncated":
        torch.save(payload, path)
    with pytest.raises(ValueError):
        load_direct_state(path, memory)


def test_failed_save_preserves_previous_checkpoint_and_cleans_temporary_file(tmp_path, monkeypatch):
    memory = DirectAssociativeMemory(4)
    path = tmp_path / "state.pt"
    save_direct_state(path, memory, memory.initial_state(1))
    previous = path.read_bytes()

    def fail(payload, handle):
        handle.write(b"partial")
        raise OSError("simulated storage failure")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="simulated"):
        save_direct_state(path, memory, memory.initial_state(1))
    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]


def test_state_only_checkpoint_restores_in_a_fresh_process_without_any_model(tmp_path):
    memory = DirectAssociativeMemory(2, config=DirectAssociativeConfig(address_dim=2, value_dim=1, retention=1))
    state = memory.write_encoded(torch.tensor([[1., 0.]]), torch.tensor([[7.]]), memory.initial_state(1))
    path = tmp_path / "state.pt"
    save_direct_state(path, memory, state)
    script = """
import json, sys, torch
from dyadelta.checkpoint import load_direct_state
from dyadelta.direct_associative import DirectAssociativeMemory, DirectAssociativeConfig
memory = DirectAssociativeMemory(2, config=DirectAssociativeConfig(address_dim=2, value_dim=1, retention=1))
state = load_direct_state(sys.argv[1], memory)
state = memory.write_encoded(torch.tensor([[0., 1.]]), torch.tensor([[11.]]), state)
print(json.dumps({'old': memory.read_address_code(torch.tensor([[1., 0.]]),state).item(),
                  'new': memory.read_address_code(torch.tensor([[0., 1.]]),state).item()}))
"""
    result = subprocess.run([sys.executable, "-c", script, str(path)], check=True, capture_output=True, text=True)
    assert json.loads(result.stdout) == {"old": 7.0, "new": 11.0}


def test_loader_rejects_non_tensor_payload_and_atomic_save_has_a_portable_path(tmp_path, monkeypatch):
    from dyadelta import checkpoint

    memory = DirectAssociativeMemory(2)
    path = tmp_path / "state.pt"
    torch.save({"schema_version": 1, "weights": [], "sha256": "invalid"}, path)
    with pytest.raises(TypeError):
        load_direct_state(path, memory)
    monkeypatch.delattr(checkpoint.os, "O_DIRECTORY", raising=False)
    save_direct_state(path, memory, memory.initial_state(1))
    restored = load_direct_state(path, memory)
    assert torch.count_nonzero(restored.weights) == 0
