from __future__ import annotations

import json
import subprocess
import sys

import torch

from dyadelta import DirectAssociativeConfig, DirectAssociativeMemory, load_direct_state


def test_demo_cli_persists_a_checkpoint_that_another_process_can_read(tmp_path):
    checkpoint = tmp_path / "state.pt"
    report = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "dyadelta",
            "demo",
            "--output",
            str(report),
            "--checkpoint",
            str(checkpoint),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout)
    assert payload == json.loads(report.read_text())
    assert payload["status"] == "PASS"
    assert payload["state_bytes_per_item"] == 64
    memory = DirectAssociativeMemory(
        4, config=DirectAssociativeConfig(address_dim=4, value_dim=4, retention=1.0)
    )
    state = load_direct_state(checkpoint, memory)
    torch.testing.assert_close(
        memory.read_address_code(torch.eye(4)[1:2], state),
        torch.tensor([[21.0, 22.0, 23.0, 24.0]]),
        rtol=0,
        atol=0,
    )


def test_hybrid_demo_cli(tmp_path):
    report = tmp_path / "hybrid.json"
    result = subprocess.run(
        [sys.executable, "-m", "dyadelta", "hybrid-demo", "--output", str(report)],
        check=True, capture_output=True, text=True,
    )
    payload = json.loads(result.stdout)
    assert payload == json.loads(report.read_text())
    assert payload["status"] == "PASS"
    assert payload["backend"] == "HybridMemory"
    assert all(payload["checks"].values())
    assert payload["state_bytes"] <= payload["budget_bytes"]
    assert payload["state_bytes"] == payload["matrix_bytes"] + payload["geometry_bytes"]
    assert payload["donor_row"] is not None


def test_demo_rejects_output_checkpoint_collision(tmp_path):
    target = tmp_path / "same"
    result = subprocess.run(
        [sys.executable, "-m", "dyadelta", "demo",
         "--output", str(target), "--checkpoint", str(target)],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert not target.exists()
