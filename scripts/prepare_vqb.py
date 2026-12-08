#!/usr/bin/env python3
"""Install exact research modules into a pinned VQ-Bench checkout."""
import argparse
import hashlib
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PIN = "10250332708c4b09fad60feb7301486ea4c3d786"
URL = "https://github.com/pinecone-io/vq-bench.git"
MODULES = {
    "riq_tangent.rs": "c7126ac5d6f941c312057c5ed087d6a50f76ac2d",
    "riq_tangent_next.rs": "30ca1959c79f9363806bca128d0b995c31b2e55d",
}
REGISTRY = "src/quantizers/mod.rs"

def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args])

def blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()

def prepare(path):
    path = path.resolve()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", str(path)], check=True)
        git(path, "remote", "add", "origin", URL)
        git(path, "fetch", "--depth=1", "origin", PIN)
        git(path, "checkout", "--detach", PIN)
    if git(path, "rev-parse", "HEAD").decode().strip() != PIN:
        raise RuntimeError("Unexpected upstream HEAD; use a fresh checkout")
    if git(path, "remote", "get-url", "origin").decode().strip() != URL:
        raise RuntimeError("Unexpected origin URL")
    changed = set(git(path, "diff", "--name-only", "HEAD").decode().splitlines())
    if changed - {REGISTRY}:
        raise RuntimeError(f"Unexpected tracked changes: {changed}")
    allowed = {f"src/quantizers/{name}" for name in MODULES}
    untracked = set(git(path,"ls-files","--others","--exclude-standard","-z").decode().rstrip("\0").split("\0")) - {""}
    if untracked - allowed:
        raise RuntimeError(f"Unexpected untracked files: {untracked-allowed}")
    for name in [REGISTRY, *allowed]:
        if (path/name).is_symlink():
            raise RuntimeError(f"Refusing symlink: {name}")
    for name in (".cargo/config", ".cargo/config.toml"):
        if (path/name).exists():
            try:
                expected=git(path,"show",f"{PIN}:{name}")
            except subprocess.CalledProcessError as e:
                raise RuntimeError(f"Unexpected build config: {name}") from e
            if (path/name).read_bytes()!=expected:
                raise RuntimeError(f"Unexpected build config: {name}")
    original = git(path, "show", f"{PIN}:{REGISTRY}")
    marker = b"    e_rabitq => ERaBitQ,\n"
    if original.count(marker) != 1:
        raise RuntimeError("Unexpected upstream registry")
    patched = original.replace(marker, marker + b"    riq_tangent => RiqTangent,\n    riq_tangent_next => RiqTangentNext,\n")
    registry = path / REGISTRY
    if registry.read_bytes() not in (original, patched):
        raise RuntimeError("Registry contains unrelated edits")
    pending = []
    for name, expected in MODULES.items():
        data = (ROOT / "src/quantizers" / name).read_bytes()
        if blob(data) != expected:
            raise RuntimeError(f"Source hash mismatch: {name}")
        target = path / "src/quantizers" / name
        if target.exists() and target.read_bytes() != data:
            raise RuntimeError(f"Existing incompatible file: {target}")
        pending.append((target, data))
    for target, data in pending:
        target.write_bytes(data)
    registry.write_bytes(patched)
    print(f"Installed exact quantizers at {path} (upstream {PIN})")
    return path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=ROOT / ".work/vq-bench")
    prepare(parser.parse_args().checkout)
