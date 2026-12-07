"""Audit resolved distributions, mapping the official CPU torch wheel to its upstream version."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> None:
    requirements = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata["Name"]
        if not name or name.lower() == "dyadelta":
            continue
        version = dist.version
        if name.lower() == "torch" and version.endswith("+cpu"):
            version = version.removesuffix("+cpu")
        requirements[name.lower()] = version
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "resolved.txt"
        path.write_text(
            "".join(f"{name}=={version}\n" for name, version in sorted(requirements.items())),
            encoding="utf-8",
        )
        subprocess.run(
            [sys.executable, "-m", "pip_audit", "--strict", "--no-deps", "--disable-pip",
             "-r", str(path)],
            check=True,
        )


if __name__ == "__main__":
    main()
