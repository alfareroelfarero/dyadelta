from __future__ import annotations

import pytest
import torch

from dyadelta.controller import (
    LearnedControllerMemoryAdapter,
    LearnedMemoryController,
)
from dyadelta.direct_associative import (
    DirectAssociativeConfig,
    DirectAssociativeMemory,
    DirectAssociativeState,
)


def test_controller_outputs_normalized_addresses_and_bounded_gates() -> None:
    torch.manual_seed(901)
    controller = LearnedMemoryController(
        model_dim=12,
        address_dim=6,
        value_dim=8,
        fixed_retention=0.97,
    )
    control = controller(torch.randn(5, 12))

    assert control.address.shape == (5, 6)
    assert control.value.shape == (5, 8)
    assert control.write_gate.shape == (5, 1)
    assert control.read_gate.shape == (5, 1)
    assert control.retention.shape == (5, 1)
    torch.testing.assert_close(
        control.address.norm(dim=-1),
        torch.ones(5),
        atol=2e-6,
        rtol=2e-6,
    )
    assert bool(((control.write_gate >= 0) & (control.write_gate <= 1)).all())
    assert bool(((control.read_gate >= 0) & (control.read_gate <= 1)).all())
    torch.testing.assert_close(control.retention, torch.full((5, 1), 0.97))


def test_sequence_projection_matches_per_token_controller_projection() -> None:
    torch.manual_seed(9011)
    controller = LearnedMemoryController(
        model_dim=12,
        address_dim=6,
        value_dim=8,
    )
    hidden_states = torch.randn(3, 7, 12)
    sequence_control = controller.forward_sequence(hidden_states)
    token_controls = [controller(hidden_states[:, index]) for index in range(7)]

    for field in ("address", "value", "write_gate", "read_gate", "retention"):
        expected = torch.stack(
            [getattr(control, field) for control in token_controls],
            dim=1,
        )
        torch.testing.assert_close(getattr(sequence_control, field), expected)


def test_learned_retention_is_bounded_and_initialized_near_reference() -> None:
    torch.manual_seed(902)
    controller = LearnedMemoryController(
        model_dim=10,
        address_dim=5,
        value_dim=7,
        fixed_retention=0.995,
        learn_retention=True,
    )
    retention = controller(torch.randn(4, 10)).retention
    assert bool(((retention > 0) & (retention < 1)).all())
    torch.testing.assert_close(
        retention,
        torch.full((4, 1), 0.995),
        atol=2e-6,
        rtol=2e-6,
    )


def test_encoded_full_gate_matches_v16_high_level_write() -> None:
    torch.manual_seed(903)
    memory = DirectAssociativeMemory(
        model_dim=16,
        config=DirectAssociativeConfig(address_dim=8, value_dim=10, retention=0.98),
    )
    key = torch.randn(3, 16)
    value = torch.randn(3, 16)
    state = memory.initial_state(3)

    high_level = memory.write(key, value, state)
    encoded = memory.write_encoded(
        memory.encode_key(key),
        memory.encode_value(value),
        state,
        write_gate=1.0,
        retention=0.98,
    )
    torch.testing.assert_close(high_level.weights, encoded.weights)


def test_zero_write_gate_with_unit_retention_preserves_state() -> None:
    torch.manual_seed(904)
    memory = DirectAssociativeMemory(
        model_dim=8,
        config=DirectAssociativeConfig(address_dim=4, value_dim=6, retention=1.0),
    )
    state = DirectAssociativeState(weights=torch.randn(2, 6, 4))
    key_address = torch.randn(2, 4)
    value_code = torch.randn(2, 6)
    updated = memory.write_encoded(
        key_address,
        value_code,
        state,
        write_gate=0.0,
        retention=1.0,
    )
    torch.testing.assert_close(updated.weights, state.weights)


def test_zero_retention_and_zero_write_gate_erases_state() -> None:
    torch.manual_seed(905)
    memory = DirectAssociativeMemory(model_dim=8)
    state = DirectAssociativeState(
        weights=torch.randn(2, memory.config.value_dim, memory.config.address_dim)
    )
    updated = memory.write_encoded(
        torch.randn(2, memory.config.address_dim),
        torch.randn(2, memory.config.value_dim),
        state,
        write_gate=0.0,
        retention=0.0,
    )
    torch.testing.assert_close(updated.weights, torch.zeros_like(updated.weights))


def test_sequence_adapter_keeps_explicit_fixed_size_state_and_gradients() -> None:
    torch.manual_seed(906)
    adapter = LearnedControllerMemoryAdapter(
        model_dim=12,
        memory_config=DirectAssociativeConfig(
            address_dim=6,
            value_dim=8,
            retention=0.99,
        ),
    )
    hidden = torch.randn(3, 7, 12, requires_grad=True)
    output = adapter(hidden)

    assert output.hidden_states.shape == hidden.shape
    assert output.memory_state.weights.shape == (3, 8, 6)
    assert output.addresses.shape == (3, 7, 6)
    assert output.read_codes.shape == (3, 7, 8)
    assert output.write_gates.shape == (3, 7, 1)
    assert output.read_gates.shape == (3, 7, 1)
    assert output.retentions.shape == (3, 7, 1)

    loss = output.hidden_states.square().mean() + output.memory_state.weights.square().mean()
    loss.backward()
    assert hidden.grad is not None
    assert adapter.controller.address_projector.weight.grad is not None
    assert adapter.controller.value_projector.weight.grad is not None
    assert adapter.memory.readout.weight.grad is not None
    assert adapter.memory.key_proj.weight.grad is None
    assert adapter.memory.value_proj.weight.grad is None


def test_oracle_gate_overrides_are_recorded_but_not_required_by_controller() -> None:
    torch.manual_seed(907)
    adapter = LearnedControllerMemoryAdapter(model_dim=8)
    hidden = torch.randn(2, 5, 8)
    write_mask = torch.tensor(
        [[1, 0, 0, 1, 0], [0, 1, 0, 0, 1]], dtype=torch.float32
    )
    read_mask = 1.0 - write_mask
    output = adapter(
        hidden,
        write_gate_override=write_mask,
        read_gate_override=read_mask,
    )
    torch.testing.assert_close(output.write_gates.squeeze(-1), write_mask)
    torch.testing.assert_close(output.read_gates.squeeze(-1), read_mask)


def test_exact_step_reset_changes_state_transmission_with_same_weights() -> None:
    torch.manual_seed(908)
    adapter = LearnedControllerMemoryAdapter(
        model_dim=8,
        memory_config=DirectAssociativeConfig(
            address_dim=4,
            value_dim=6,
            retention=1.0,
        ),
    )
    hidden = torch.randn(1, 4, 8)
    carried = adapter(hidden, reset_state_each_step=False)
    reset = adapter(hidden, reset_state_each_step=True)

    assert not torch.allclose(carried.memory_state.weights, reset.memory_state.weights)


@pytest.mark.parametrize("read_before_write", [True, False])
def test_sequence_adapter_matches_token_reference_and_chunk_gradients(read_before_write) -> None:
    torch.manual_seed(909)
    adapter = LearnedControllerMemoryAdapter(
        model_dim=8,
        memory_config=DirectAssociativeConfig(address_dim=4, value_dim=6, retention=0.93),
        learn_retention=True,
        read_before_write=read_before_write,
    ).double()
    hidden = torch.randn(2, 5, 8, dtype=torch.float64, requires_grad=True)
    initial = DirectAssociativeState(torch.randn(2, 6, 4, dtype=torch.float64))
    full = adapter(hidden, initial)
    state = initial
    reference = []
    for index in range(hidden.shape[1]):
        control = adapter.controller(hidden[:, index])
        if read_before_write:
            code = adapter.memory.read_address_code(control.address, state)
        state = adapter.memory.write_encoded(
            control.address, control.value, state,
            write_gate=control.write_gate, retention=control.retention,
        )
        if not read_before_write:
            code = adapter.memory.read_address_code(control.address, state)
        reference.append(hidden[:, index] + control.read_gate * adapter.memory.decode_value_code(code))
    torch.testing.assert_close(full.hidden_states, torch.stack(reference, dim=1))
    torch.testing.assert_close(full.memory_state.weights, state.weights)

    first = adapter(hidden[:, :2], initial)
    second = adapter(hidden[:, 2:], first.memory_state)
    chunked = torch.cat([first.hidden_states, second.hidden_states], dim=1)
    torch.testing.assert_close(chunked, full.hidden_states)
    torch.testing.assert_close(second.memory_state.weights, full.memory_state.weights)
    parameters = [hidden, adapter.controller.address_projector.weight]
    full_grad = torch.autograd.grad(full.hidden_states.square().sum(), parameters)
    chunk_grad = torch.autograd.grad(chunked.square().sum(), parameters)
    for actual, expected in zip(chunk_grad, full_grad):
        torch.testing.assert_close(actual, expected)
