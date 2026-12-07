from __future__ import annotations

import torch

from dyadelta.direct_associative import (
    DirectAssociativeConfig,
    DirectAssociativeMemory,
    DirectAssociativeState,
)


def test_full_gate_same_address_write_satisfies_latest_value() -> None:
    torch.manual_seed(23)
    memory = DirectAssociativeMemory(
        model_dim=12,
        config=DirectAssociativeConfig(address_dim=7, value_dim=9, retention=0.73),
    ).double()
    state = DirectAssociativeState(weights=torch.randn(4, 9, 7, dtype=torch.float64))
    address = torch.randn(4, 7, dtype=torch.float64)
    old_value = torch.randn(4, 9, dtype=torch.float64)
    new_value = torch.randn(4, 9, dtype=torch.float64)

    state = memory.write_encoded(
        address,
        old_value,
        state,
        write_gate=1.0,
        retention=0.91,
    )
    state = memory.write_encoded(
        address,
        new_value,
        state,
        write_gate=1.0,
        retention=0.73,
    )
    retrieved = memory.read_address_code(address, state)

    torch.testing.assert_close(retrieved, new_value, rtol=1e-12, atol=1e-12)


def test_partial_gate_interpolates_retained_prediction_and_new_value() -> None:
    torch.manual_seed(29)
    memory = DirectAssociativeMemory(
        model_dim=8,
        config=DirectAssociativeConfig(address_dim=5, value_dim=6, retention=1.0),
    ).double()
    state = DirectAssociativeState(weights=torch.randn(3, 6, 5, dtype=torch.float64))
    address = torch.randn(3, 5, dtype=torch.float64)
    new_value = torch.randn(3, 6, dtype=torch.float64)
    retention = 0.61
    gate = 0.37

    key = memory.normalize_address(address)
    retained = retention * state.weights
    previous_prediction = torch.einsum("bda,ba->bd", retained, key)
    expected = (1.0 - gate) * previous_prediction + gate * new_value

    updated = memory.write_encoded(
        address,
        new_value,
        state,
        write_gate=gate,
        retention=retention,
    )
    retrieved = memory.read_address_code(address, updated)

    torch.testing.assert_close(retrieved, expected, rtol=1e-12, atol=1e-12)


def test_overwrite_state_size_does_not_change() -> None:
    memory = DirectAssociativeMemory(
        model_dim=16,
        config=DirectAssociativeConfig(address_dim=32, value_dim=32, retention=1.0),
    )
    state = memory.initial_state(2)
    before_shape = state.weights.shape
    before_bytes = state.weights.numel() * state.weights.element_size()

    for _ in range(20):
        address = torch.randn(2, 32)
        value = torch.randn(2, 32)
        state = memory.write_encoded(address, value, state)

    assert state.weights.shape == before_shape
    assert state.weights.numel() * state.weights.element_size() == before_bytes
    assert before_bytes == 2 * 4096
