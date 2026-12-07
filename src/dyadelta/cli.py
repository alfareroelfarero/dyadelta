"""Offline demonstrations of the Dyadelta numeric memory APIs."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import torch

from ._version import __version__
from .checkpoint import load_direct_state, save_direct_state
from .demo import run_hybrid_demo
from .direct_associative import DirectAssociativeConfig, DirectAssociativeMemory


def run_demo(checkpoint: Path) -> dict[str, object]:
    """Exercise supplied numeric bindings, overwrite and checkpoint continuity.

    Orthogonal addresses are a deterministic API check, not a learned-recall
    benchmark or evidence of a quasicrystal advantage.
    """
    memory = DirectAssociativeMemory(
        model_dim=4,
        config=DirectAssociativeConfig(address_dim=4, value_dim=4, retention=1.0),
    )
    addresses = torch.eye(4)
    values = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]])
    state = memory.initial_state(1)
    with torch.no_grad():
        for index, value in enumerate(values):
            state = memory.write_encoded(addresses[index : index + 1], value.unsqueeze(0), state)
        initial = torch.cat(
            [memory.read_address_code(addresses[i : i + 1], state) for i in range(3)]
        )
        replacement = torch.tensor([[21.0, 22.0, 23.0, 24.0]])
        state = memory.write_encoded(addresses[1:2], replacement, state)
        expected = values.clone()
        expected[1] = replacement[0]
        latest = torch.cat(
            [memory.read_address_code(addresses[i : i + 1], state) for i in range(3)]
        )
        save_direct_state(checkpoint, memory, state)
        restored = load_direct_state(checkpoint, memory)
        restored_equal = torch.equal(restored.weights, state.weights)
        fourth = torch.tensor([[31.0, 32.0, 33.0, 34.0]])
        resumed = memory.write_encoded(addresses[3:4], fourth, restored)
        resumed_read = memory.read_address_code(addresses[3:4], resumed)
    checks = {
        "initial_recall": torch.equal(initial, values),
        "latest_value_and_other_bindings": torch.equal(latest, expected),
        "checkpoint_bitwise_roundtrip": restored_equal,
        "continued_write_after_restore": torch.equal(resumed_read, fourth),
        "state_size_unchanged": resumed.weights.numel() == state.weights.numel(),
    }
    return {
        "version": __version__,
        "status": "PASS" if all(checks.values()) else "FAIL",
        "backend": "DirectAssociativeMemory",
        "device": "cpu",
        "dtype": "float32",
        "state_bytes_per_item": state.weights.numel() * state.weights.element_size(),
        "checks": checks,
        "retrieved_values_after_overwrite": latest.tolist(),
        "scope": "Supplied orthogonal numeric addresses; no LLM or trained controller.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dyadelta", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="verify numeric recall, overwrite and restart")
    demo.add_argument("--output", type=Path, help="save the JSON report")
    demo.add_argument("--checkpoint", type=Path, help="keep a tensor-only state checkpoint")
    hybrid = commands.add_parser("hybrid-demo", help="demonstrate the integrated geometric core")
    hybrid.add_argument("--output", type=Path, help="save the JSON report")
    args = parser.parse_args(argv)
    if args.command == "hybrid-demo":
        report = run_hybrid_demo()
    else:
        if args.output and args.checkpoint and args.output.resolve() == args.checkpoint.resolve():
            parser.error("--output and --checkpoint must be different files")
        with tempfile.TemporaryDirectory(prefix="dyadelta-demo-") as directory:
            report = run_demo(args.checkpoint or Path(directory) / "memory.pt")
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["status"] == "PASS" else 1
