from unittest.mock import patch

import pytest
import torch

from dyadelta.controller import LearnedControllerMemoryAdapter
from dyadelta.direct_associative import (
    DirectAssociativeConfig,
    DirectAssociativeMemory,
    DirectAssociativeState,
)


def make_adapter(**kwargs):
    return LearnedControllerMemoryAdapter(
        12, memory_config=DirectAssociativeConfig(8, 6, 1.0), **kwargs
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("reset", [False, True])
def test_fusion_matches_reference_with_padding_chunks_and_gradients(dtype, reset):
    torch.manual_seed(772)
    adapter = make_adapter().to(dtype=dtype)
    hidden = torch.randn(2, 9, 12, dtype=dtype, requires_grad=True)
    state = DirectAssociativeState(torch.randn(2, 6, 8, dtype=dtype, requires_grad=True))
    original = state.weights.detach().clone()
    valid = torch.tensor([[1, 0, 1, 1, 0, 1, 0, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0]]).bool()
    gate = torch.rand(2, 9, dtype=dtype, requires_grad=True)

    def call(x, initial, m, g, *, fast=True):
        return adapter(
            x, initial, valid_mask=m, write_gate_override=g,
            reset_state_each_step=reset, fuse_unit_retention=fast,
        )

    fast = call(hidden, state, valid, gate)
    slow = call(hidden, state, valid, gate, fast=False)
    for field in ("hidden_states", "addresses", "read_codes", "write_gates",
                  "read_gates", "retentions"):
        torch.testing.assert_close(getattr(fast, field), getattr(slow, field), rtol=0, atol=0)
    torch.testing.assert_close(fast.memory_state.weights, slow.memory_state.weights, rtol=0, atol=0)
    torch.testing.assert_close(fast.memory_state.weights[1], original[1], rtol=0, atol=0)
    torch.testing.assert_close(state.weights, original, rtol=0, atol=0)

    one = call(hidden[:, :4], state, valid[:, :4], gate[:, :4])
    two = call(hidden[:, 4:], one.memory_state, valid[:, 4:], gate[:, 4:])
    torch.testing.assert_close(
        torch.cat((one.hidden_states, two.hidden_states), 1), slow.hidden_states
    )
    torch.testing.assert_close(two.memory_state.weights, slow.memory_state.weights)

    parameters = [hidden, state.weights, gate, *[p for p in adapter.parameters() if p.requires_grad]]

    def gradients(output):
        loss = output.hidden_states.square().mean() + output.memory_state.weights.square().mean()
        return torch.autograd.grad(loss, parameters, allow_unused=True)

    for actual, expected in zip(gradients(fast), gradients(slow)):
        if expected is None:
            assert actual is None  # The overridden write-gate projector is unused.
        else:
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("mode,expected_per_token", [
    ("fast", 1), ("disabled", 2), ("decay", 2), ("learned", 2),
    ("override", 2), ("write_first", 2), ("custom_memory", 2),
])
def test_fusion_dispatch_count_and_override_gradient(mode, expected_per_token):
    class CustomMemory(DirectAssociativeMemory):
        pass

    if mode == "custom_memory":
        adapter = LearnedControllerMemoryAdapter(
            12, memory=CustomMemory(12, config=DirectAssociativeConfig(8, 6, 1.0))
        )
    else:
        adapter = make_adapter(
            fixed_retention=0.9 if mode == "decay" else 1.0,
            learn_retention=mode == "learned",
            read_before_write=mode != "write_first",
        )
    hidden = torch.randn(2, 5, 12)
    initial = DirectAssociativeState(torch.ones(2, 6, 8))
    override = torch.ones(2, 5, requires_grad=True) if mode == "override" else None
    with patch("torch.einsum", wraps=torch.einsum) as op:
        output = adapter(
            hidden, initial, retention_override=override, fuse_unit_retention=mode != "disabled"
        )
    assert op.call_count == hidden.shape[1] * expected_per_token
    if override is not None:
        gradient, = torch.autograd.grad(output.memory_state.weights.sum(), [override])
        assert bool(gradient.abs().sum() > 0)


def test_empty_sequence_does_not_dispatch_fused_step():
    adapter = make_adapter()
    s = adapter.initial_state(2)
    result = adapter(torch.empty(2, 0, 12), s)
    assert result.memory_state is s
    assert result.hidden_states.shape == (2, 0, 12)


def test_fused_read_keeps_overflow_error():
    adapter = make_adapter()
    memory = adapter.memory
    state = DirectAssociativeState(torch.full((1, 6, 8), torch.finfo(torch.float32).max))
    key = torch.ones(1, 8)
    with pytest.raises(FloatingPointError, match="memory read overflowed"):
        memory._read_then_write_unit_retention(key, torch.zeros(1, 6), state, write_gate=key[:, 0])
