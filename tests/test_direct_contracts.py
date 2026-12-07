from __future__ import annotations


import pytest
import torch

from dyadelta.controller import LearnedControllerMemoryAdapter, LearnedMemoryController
from dyadelta.direct_associative import (
    DirectAssociativeConfig,
    DirectAssociativeMemory,
    DirectAssociativeState,
)
from dyadelta.numerics import normalize_address


@pytest.mark.parametrize("kwargs", [{"address_dim": 0}, {"address_dim": True}, {"address_dim": 2.5},
                                   {"value_dim": 0}, {"retention": 0}, {"retention": float("nan")}])
def test_invalid_memory_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        DirectAssociativeConfig(**kwargs)


def test_public_memory_shape_and_control_contracts():
    memory = DirectAssociativeMemory(3, config=DirectAssociativeConfig(address_dim=2, value_dim=1))
    initial = memory.initial_state(2, device="cpu")
    assert memory.recurrent_state_elements_per_batch == 2
    assert memory.config.recurrent_state_bytes() == 8
    with pytest.raises(ValueError):
        memory.config.recurrent_state_bytes(bytes_per_scalar=0)
    with pytest.raises(ValueError):
        DirectAssociativeMemory(0)
    with pytest.raises(ValueError):
        memory.initial_state(0)
    for state in (object(), DirectAssociativeState(torch.zeros(2)),
                  DirectAssociativeState(torch.zeros(2, 3, 2)),
                  DirectAssociativeState(torch.zeros(2, 1, 2, dtype=torch.int64))):
        with pytest.raises((TypeError, ValueError)):
            memory.read_address_code(torch.ones(2, 2), state)
    for operation in (memory.encode_key, memory.encode_value):
        with pytest.raises(ValueError):
            operation(torch.ones(2, 2))
    with pytest.raises(ValueError):
        memory.decode_value_code(torch.ones(2, 2))
    with pytest.raises(ValueError):
        memory.write_encoded(torch.ones(2, 2), torch.ones(2, 2), initial)
    with pytest.raises(ValueError, match="dtype"):
        memory.write_encoded(torch.ones(2, 2), torch.ones(2, 1, dtype=torch.float64), initial)
    with pytest.raises(ValueError):
        memory.write(torch.ones(1, 3), torch.ones(2, 3), initial)
    with pytest.raises(ValueError):
        memory.write(torch.ones(2, 3), torch.ones(1, 3), initial)
    for gate in (torch.ones(2, 2), -0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            memory.write_encoded(torch.ones(2, 2), torch.ones(2, 1), initial, write_gate=gate)
    maximum = torch.finfo(torch.float32).max
    with pytest.raises(FloatingPointError):
        memory.read_address_code(torch.ones(2, 2), DirectAssociativeState(torch.full((2, 1, 2), maximum)))


def test_normalization_rejects_nonfloating_and_missing_address_axes():
    with pytest.raises(TypeError):
        normalize_address(torch.ones(1, 2, dtype=torch.int64))
    with pytest.raises(ValueError):
        normalize_address(torch.empty(2, 0))
    with pytest.raises(ValueError):
        normalize_address(torch.tensor(1.0))


def test_legacy_codecs_and_encoded_read_surface_are_consistent():
    torch.manual_seed(2506)
    memory = DirectAssociativeMemory(3, config=DirectAssociativeConfig(address_dim=2, value_dim=1)).double()
    key, value = torch.randn(2, 3, dtype=torch.float64), torch.randn(2, 3, dtype=torch.float64)
    state = memory.write(key, value, memory.initial_state(2))
    address = memory.encode_key(key)
    expected = memory.decode_value_code(memory.read_address_code(address, state))
    torch.testing.assert_close(memory.read(key, state), expected)
    torch.testing.assert_close(memory.read_address(address, state), expected)


@pytest.mark.parametrize("kwargs", [{"model_dim": 0}, {"address_dim": 0}, {"value_dim": 0},
                                   {"fixed_retention": -0.1}])
def test_invalid_controller_configuration_is_rejected(kwargs):
    arguments = {"model_dim": 4, "address_dim": 2, "value_dim": 3} | kwargs
    with pytest.raises(ValueError):
        LearnedMemoryController(**arguments)


def test_controller_adapter_dimension_and_override_contracts():
    controller = LearnedMemoryController(4, 2, 3, pre_norm=False)
    with pytest.raises(ValueError):
        controller(torch.ones(2, 3))
    with pytest.raises(ValueError):
        controller.forward_sequence(torch.ones(2, 3))
    with pytest.raises(ValueError):
        LearnedControllerMemoryAdapter(0)
    with pytest.raises(ValueError):
        LearnedControllerMemoryAdapter(4, memory=DirectAssociativeMemory(4), memory_config=DirectAssociativeConfig())
    with pytest.raises(ValueError):
        LearnedControllerMemoryAdapter(4, memory=DirectAssociativeMemory(3))
    for supplied in (LearnedMemoryController(3, 16, 32), LearnedMemoryController(4, 8, 32),
                     LearnedMemoryController(4, 16, 8)):
        with pytest.raises(ValueError):
            LearnedControllerMemoryAdapter(4, controller=supplied)
    adapter = LearnedControllerMemoryAdapter(4, freeze_memory_codecs=False)
    assert all(p.requires_grad for p in adapter.memory.key_proj.parameters())
    with pytest.raises(ValueError):
        adapter(torch.ones(2, 3))
    with pytest.raises(ValueError):
        adapter(torch.empty(0, 3, 4))
    with pytest.raises(ValueError):
        adapter(torch.ones(2, 3, 4), valid_mask=torch.ones(2, 3, dtype=torch.bool, device="meta"))
    for override in (torch.ones(2, 4), torch.full((2, 3), float("nan")), torch.full((2, 3), 1.5)):
        with pytest.raises(ValueError):
            adapter(torch.ones(2, 3, 4), write_gate_override=override)
    hidden = torch.randn(2, 3, 4)
    overrides = torch.ones(2, 3, 1)
    result = adapter(hidden, write_gate_override=overrides, read_gate_override=overrides, retention_override=overrides)
    torch.testing.assert_close(result.retentions, overrides)
