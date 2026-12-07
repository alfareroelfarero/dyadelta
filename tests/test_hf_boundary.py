from __future__ import annotations

import pytest
import torch
from torch import nn

from dyadelta import (
    DirectAssociativeConfig,
    HFMemoryBoundary,
    HFMemorySession,
    HFNoKVChunkRunner,
    LearnedControllerMemoryAdapter,
    resolve_module,
)


class FakeDecoderLayer(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(dim))

    def forward(self, hidden_states: torch.Tensor):
        return (self.proj(hidden_states), "sentinel")


class FakeCausalLM(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([FakeDecoderLayer(dim)])
        self.head = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            self.head.weight.copy_(torch.eye(dim))

    def forward(
        self,
        *,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        past_key_values=None,
    ) -> torch.Tensor:
        assert use_cache is False
        assert past_key_values is None
        if attention_mask is not None:
            assert attention_mask.shape == inputs_embeds.shape[:2]
        hidden, sentinel = self.model.layers[0](inputs_embeds)
        assert sentinel == "sentinel"
        return self.head(hidden)


def make_adapter(dim: int = 8) -> LearnedControllerMemoryAdapter:
    adapter = LearnedControllerMemoryAdapter(
        dim,
        memory_config=DirectAssociativeConfig(
            address_dim=4,
            value_dim=4,
            retention=1.0,
        ),
        fixed_retention=1.0,
    )
    with torch.no_grad():
        adapter.controller.write_gate_projector.weight.zero_()
        adapter.controller.write_gate_projector.bias.fill_(8.0)
        adapter.controller.read_gate_projector.weight.zero_()
        adapter.controller.read_gate_projector.bias.fill_(8.0)
    return adapter


def test_resolve_numeric_module_path() -> None:
    model = FakeCausalLM(8)
    resolved = resolve_module(model, "model.layers.0")
    assert resolved is model.model.layers[0]


def test_boundary_preserves_tuple_tail_and_updates_explicit_state() -> None:
    torch.manual_seed(7)
    model = FakeCausalLM(8)
    adapter = make_adapter()
    session = HFMemorySession()
    boundary = HFMemoryBoundary(
        model,
        adapter,
        module_path="model.layers.0",
        session=session,
    )
    runner = HFNoKVChunkRunner(model, boundary)

    x = torch.randn(2, 3, 8)
    with boundary:
        y = runner.forward_chunk(inputs_embeds=x)

    assert y.shape == x.shape
    assert session.state is not None
    assert session.state.weights.shape == (2, 4, 4)
    assert torch.count_nonzero(session.state.weights).item() > 0
    assert session.state.weights.grad_fn is None
    assert boundary.last_addresses is not None
    assert boundary.last_addresses.shape == (2, 3, 4)


def test_state_persists_between_independent_chunks_and_reset_clears_it() -> None:
    torch.manual_seed(11)
    model = FakeCausalLM(8)
    adapter = make_adapter()
    boundary = HFMemoryBoundary(model, adapter, module_path="model.layers.0")
    runner = HFNoKVChunkRunner(model, boundary)

    first = torch.randn(1, 4, 8)
    second = torch.randn(1, 2, 8)

    with boundary:
        runner.forward_chunk(inputs_embeds=first)
        persisted = boundary.session.export_weights(cpu=False)
        assert persisted is not None
        assert torch.count_nonzero(persisted).item() > 0
        runner.forward_chunk(inputs_embeds=second)
        after_second = boundary.session.export_weights(cpu=False)

    assert after_second is not None
    assert not torch.equal(persisted, after_second)

    boundary.reset()
    assert boundary.session.state is None


def test_padding_tokens_are_exactly_state_neutral() -> None:
    torch.manual_seed(19)
    model = FakeCausalLM(8)
    adapter = make_adapter()
    boundary = HFMemoryBoundary(model, adapter, module_path="model.layers.0")
    runner = HFNoKVChunkRunner(model, boundary)

    active = torch.randn(1, 2, 8)
    padding = torch.randn(1, 2, 8)

    with boundary:
        runner.forward_chunk(
            inputs_embeds=active,
            attention_mask=torch.ones(1, 2, dtype=torch.long),
        )
        active_only_state = boundary.session.export_weights(cpu=False)
        assert active_only_state is not None

        boundary.reset()
        runner.forward_chunk(
            inputs_embeds=torch.cat([active, padding], dim=1),
            attention_mask=torch.tensor([[1, 1, 0, 0]], dtype=torch.long),
        )
        padded_state = boundary.session.export_weights(cpu=False)

    assert padded_state is not None
    torch.testing.assert_close(padded_state, active_only_state, rtol=0.0, atol=0.0)
    assert boundary.last_write_gates is not None
    assert torch.count_nonzero(boundary.last_write_gates[:, 2:]).item() == 0


def test_session_export_and_load_roundtrip() -> None:
    session = HFMemorySession()
    weights = torch.randn(3, 5, 7)
    session.load_weights(weights)
    exported = session.export_weights(cpu=True)
    assert exported is not None
    assert torch.equal(exported, weights)
    assert exported.data_ptr() != weights.data_ptr()


def test_session_load_takes_an_independent_detached_snapshot() -> None:
    session = HFMemorySession()
    weights = torch.ones(1, 4, 4, requires_grad=True)
    session.load_weights(weights)
    with torch.no_grad():
        weights.zero_()
    assert session.state is not None
    assert session.state.weights.grad_fn is None
    assert not session.state.weights.requires_grad
    assert torch.all(session.state.weights == 1)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_session_rejects_nonfinite_weights(value) -> None:
    with pytest.raises(ValueError, match="finite"):
        HFMemorySession().load_weights(torch.full((1, 4, 4), value))


def test_runner_requires_an_attached_boundary() -> None:
    model = FakeCausalLM(8)
    boundary = HFMemoryBoundary(model, make_adapter(), module_path="model.layers.0")
    with pytest.raises(RuntimeError, match="attach"):
        HFNoKVChunkRunner(model, boundary).forward_chunk(inputs_embeds=torch.ones(1, 2, 8))


def test_nonbinary_attention_mask_is_rejected_before_a_forward() -> None:
    model = FakeCausalLM(8)
    boundary = HFMemoryBoundary(model, make_adapter(), module_path="model.layers.0")
    with boundary, pytest.raises(ValueError, match="0 or 1"):
        HFNoKVChunkRunner(model, boundary).forward_chunk(
            inputs_embeds=torch.ones(1, 2, 8), attention_mask=torch.tensor([[1., 0.5]])
        )


def test_runner_forbids_hidden_kv_state() -> None:
    model = FakeCausalLM(8)
    boundary = HFMemoryBoundary(model, make_adapter(), module_path="model.layers.0")
    runner = HFNoKVChunkRunner(model, boundary)
    x = torch.randn(1, 2, 8)

    with pytest.raises(ValueError, match="use_cache=True"):
        runner.forward_chunk(inputs_embeds=x, use_cache=True)
    with pytest.raises(ValueError, match="past_key_values"):
        runner.forward_chunk(inputs_embeds=x, past_key_values=(torch.tensor(1.0),))


def test_boundary_rejects_implicit_batch_change_without_reset() -> None:
    model = FakeCausalLM(8)
    boundary = HFMemoryBoundary(model, make_adapter(), module_path="model.layers.0")
    runner = HFNoKVChunkRunner(model, boundary)

    with boundary:
        runner.forward_chunk(inputs_embeds=torch.randn(1, 2, 8))
        with pytest.raises(ValueError, match="batch size changed"):
            runner.forward_chunk(inputs_embeds=torch.randn(2, 2, 8))
