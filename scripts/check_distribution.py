"""Check release archive membership without extracting archives."""
from __future__ import annotations

import tarfile
import zipfile
from pathlib import Path, PurePosixPath


def main() -> None:
    dist = Path(__file__).resolve().parents[1] / "dist"
    wheels = list(dist.glob("*.whl"))
    sources = list(dist.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sources) != 1:
        raise RuntimeError("expected one wheel and one source archive in clean dist/")
    with zipfile.ZipFile(wheels[0]) as archive:
        wheel = set(archive.namelist())
    with tarfile.open(sources[0], "r:gz") as archive:
        source = {name.partition("/")[2] for name in archive.getnames()}
    for module in ("hybrid_memory", "geometric_memory", "direct_associative", "cli"):
        if f"dyadelta/{module}.py" not in wheel:
            raise RuntimeError(f"runtime wheel missing {module}")
    for path in wheel | source:
        parts = PurePosixPath(path).parts
        if (
            "__pycache__" in parts
            or any(p in {".git", ".venv", "artifacts", "inputs", ".audit"} for p in parts)
            or path.endswith((".pyc", ".pyo", ".pt", ".pem", ".key", ".npz"))
            or any(p.startswith(".env") and p != ".env.example" for p in parts)
        ):
            raise RuntimeError(f"unexpected file: {path}")
    if any(p.startswith(("tests/", "benchmarks/", "scripts/")) for p in wheel):
        raise RuntimeError("research or development code in wheel")
    print("DISTRIBUTION_HYGIENE=PASS")


if __name__ == "__main__":
    main()
