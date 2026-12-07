from __future__ import annotations

import torch

from dyadelta.direct_associative import (
    DirectAssociativeConfig,
    DirectAssociativeMemory,
)
from dyadelta.state_size import memory_state_nbytes


def test_confirmed_profile_has_exact_two_kib_state() -> None:
    memory = DirectAssociativeMemory(model_dim=32)
    assert memory.config.address_dim == 16
    assert memory.config.value_dim == 32
    assert memory.config.recurrent_state_bytes() == 2048
    assert memory_state_nbytes(memory) == 2048


def test_confirmed_profile_has_exact_parameter_count() -> None:
    memory = DirectAssociativeMemory(model_dim=32)
    trainable = sum(parameter.numel() for parameter in memory.parameters())
    assert trainable == 2608


def test_encoded_addresses_are_unit_norm() -> None:
    torch.manual_seed(73)
    memory = DirectAssociativeMemory(model_dim=32)
    keys = torch.randn(7, 32)
    addresses = memory.encode_key(keys)
    torch.testing.assert_close(
        addresses.norm(dim=-1),
        torch.ones(7),
        atol=2e-6,
        rtol=2e-6,
    )


def test_single_write_interpolates_encoded_value() -> None:
    torch.manual_seed(79)
    memory = DirectAssociativeMemory(
        model_dim=32,
        config=DirectAssociativeConfig(retention=0.995),
    )
    key = torch.randn(5, 32)
    value = torch.randn(5, 32)
    state = memory.initial_state(5)
    written = memory.write(key, value, state)
    expected = memory.encode_value(value)
    actual = memory.read_code(key, written)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)


def test_wrong_key_perturbation_scales_with_address_overlap() -> None:
    torch.manual_seed(83)
    memory = DirectAssociativeMemory(
        model_dim=32,
        config=DirectAssociativeConfig(retention=1.0),
    )
    key_a = torch.randn(1, 32)
    key_b = torch.randn(1, 32)
    value = torch.randn(1, 32)
    state = memory.initial_state(1)
    written = memory.write(key_a, value, state)

    address_a = memory.encode_key(key_a)
    address_b = memory.encode_key(key_b)
    encoded_value = memory.encode_value(value)
    overlap = (address_a * address_b).sum(dim=-1, keepdim=True)
    expected = encoded_value * overlap
    actual = memory.read_code(key_b, written)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)
