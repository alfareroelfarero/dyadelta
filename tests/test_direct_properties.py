from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from dyadelta.controller import LearnedControllerMemoryAdapter
from dyadelta.direct_associative import (
    DirectAssociativeConfig,
    DirectAssociativeMemory,
    DirectAssociativeState,
)


@settings(max_examples=40, deadline=None, derandomize=True, database=None)
@given(batch=st.integers(1, 3), address_dim=st.integers(2, 8), value_dim=st.integers(1, 7),
       steps=st.integers(1, 20), seed=st.integers(0, 65535))
def test_generated_streams_match_independent_reference(batch, address_dim, value_dim, steps, seed):
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
        reference = importlib.import_module("direct_memory_reference")
    generator = torch.Generator().manual_seed(seed)
    memory = DirectAssociativeMemory(1, config=DirectAssociativeConfig(address_dim=address_dim, value_dim=value_dim)).double()
    state = DirectAssociativeState(torch.randn(batch, value_dim, address_dim, generator=generator, dtype=torch.float64))
    expected = state.weights.numpy().copy()
    for _ in range(steps):
        key = torch.randn(batch, address_dim, generator=generator, dtype=torch.float64)
        value = torch.randn(batch, value_dim, generator=generator, dtype=torch.float64)
        gate = torch.rand(batch, generator=generator, dtype=torch.float64)
        rho = torch.rand(batch, generator=generator, dtype=torch.float64)
        original = state.weights.clone()
        expected = reference.step(expected, key.numpy(), value.numpy(), gate.numpy(), rho.numpy())
        updated = memory.write_encoded(key, value, state, write_gate=gate, retention=rho)
        torch.testing.assert_close(state.weights, original)
        np.testing.assert_allclose(updated.weights.numpy(), expected, atol=1e-11, rtol=1e-11)
        state = updated


def test_general_orthogonal_covariance_not_only_coordinate_permutations():
    torch.manual_seed(2505)
    memory = DirectAssociativeMemory(1, config=DirectAssociativeConfig(address_dim=5, value_dim=3)).double()
    orthogonal = torch.linalg.qr(torch.randn(5, 5, dtype=torch.float64))[0]
    first = DirectAssociativeState(torch.randn(2, 3, 5, dtype=torch.float64))
    second = DirectAssociativeState(first.weights @ orthogonal.T)
    for _ in range(25):
        key = torch.randn(2, 5, dtype=torch.float64)
        value = torch.randn(2, 3, dtype=torch.float64)
        gate, rho = torch.rand(2, dtype=torch.float64), torch.rand(2, dtype=torch.float64)
        first = memory.write_encoded(key, value, first, write_gate=gate, retention=rho)
        second = memory.write_encoded(key @ orthogonal.T, value, second, write_gate=gate, retention=rho)
        torch.testing.assert_close(second.weights, first.weights @ orthogonal.T)
        query = torch.randn(2, 5, dtype=torch.float64)
        torch.testing.assert_close(memory.read_address_code(query @ orthogonal.T, second),
                                   memory.read_address_code(query, first))


@pytest.mark.parametrize("gate_shape", [(), (2,), (2, 1), (2, 1, 1)])
def test_broadcast_control_shapes_have_the_same_semantics(gate_shape):
    memory = DirectAssociativeMemory(1, config=DirectAssociativeConfig(address_dim=2, value_dim=1)).double()
    state = DirectAssociativeState(torch.tensor([[[1., 2.]], [[3., 4.]]], dtype=torch.float64))
    key = torch.tensor([[1., 0.], [0., 1.]], dtype=torch.float64)
    value = torch.tensor([[7.], [11.]], dtype=torch.float64)
    expected = memory.write_encoded(key, value, state, write_gate=0.3, retention=0.7)
    result = memory.write_encoded(key, value, state, write_gate=torch.full(gate_shape, 0.3, dtype=torch.float64),
                                  retention=torch.full(gate_shape, 0.7, dtype=torch.float64))
    torch.testing.assert_close(result.weights, expected.weights)


def test_empty_sequence_has_an_identity_state_handoff_and_checks_incoming_state():
    adapter = LearnedControllerMemoryAdapter(4)
    state = adapter.initial_state(2)
    result = adapter(torch.empty(2, 0, 4), state)
    assert result.memory_state is state
    assert result.hidden_states.shape == (2, 0, 4)
    with pytest.raises(ValueError, match="batch size"):
        adapter(torch.empty(2, 0, 4), adapter.initial_state(1))
    with pytest.raises(ValueError, match="dtype"):
        adapter(torch.empty(2, 0, 4), DirectAssociativeState(state.weights.double()))
    with pytest.raises(ValueError, match="valid_mask"):
        adapter(torch.zeros(2, 3, 4), valid_mask=torch.ones(2, 3))


def test_adaptive_orthogonal_writes_grow_norm_despite_constant_bytes():
    memory = DirectAssociativeMemory(1, config=DirectAssociativeConfig(address_dim=2, value_dim=1, retention=1)).double()
    state = memory.initial_state(1)
    for index in range(128):
        vector = state.weights[0, 0]
        key = torch.tensor([[1., 0.]], dtype=torch.float64) if index == 0 else torch.stack([-vector[1], vector[0]])[None]
        state = memory.write_encoded(key, torch.ones(1, 1, dtype=torch.float64), state)
    assert state.weights.numel() * state.weights.element_size() == 16
    assert state.weights.square().sum().item() == pytest.approx(128, abs=1e-10)
