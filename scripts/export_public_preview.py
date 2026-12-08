#!/usr/bin/env python3
"""Export only the reviewed Git blobs, without private ancestry or untracked data."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "publication/preview-manifest.json"


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def blob_id(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def export(output, ref="HEAD"):
    spec = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if spec.get("format") != 1 or spec.get("scope") != "research-preview":
        raise ValueError("unsupported publication manifest")
    commit = git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()
    tracked = {}
    for entry in git("ls-tree", "-r", "-z", commit).split(b"\0"):
        if entry:
            meta, name = entry.split(b"\t", 1)
            tracked[name.decode("utf-8")] = tuple(meta.decode().split())
    files = spec["files"]
    names = [e["path"] for e in files]
    if names != sorted(set(names)) or len(names) != spec["file_count"]:
        raise ValueError("invalid or duplicate manifest paths")
    selected = []
    for entry in files:
        name = entry["path"]
        path = PurePosixPath(name)
        if path.is_absolute() or path.as_posix() != name or any(p in ("..", ".git") for p in path.parts) or "\\" in name or ":" in name:
            raise ValueError(f"unsafe manifest path: {name}")
        if tracked.get(name) != ("100644", "blob", entry["sha"]):
            raise ValueError(f"unreviewed or missing tracked file: {name}")
        data = git("cat-file", "blob", entry["sha"])
        if len(data) != entry["size"] or blob_id(data) != entry["sha"]:
            raise ValueError(f"blob identity mismatch: {name}")
        selected.append((name, data))
    output = Path(output).resolve()
    if output.suffix.lower() != ".zip" or output.is_relative_to(ROOT.resolve()):
        raise ValueError("choose a .zip output outside this private checkout")
    # Exclusive creation; no replacement of any existing output.
    with output.open("xb") as stream:
        try:
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
                for name, data in selected:
                    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                    info.create_system = 3
                    info.external_attr = 0o100644 << 16
                    archive.writestr(info, data)
            stream.flush()
        except BaseException:
            stream.close()
            output.unlink(missing_ok=True)
            raise
    with zipfile.ZipFile(output) as archive:
        if archive.namelist() != names or archive.testzip() is not None:
            output.unlink(missing_ok=True)
            raise ValueError("archive validation failed")
        for entry in files:
            if blob_id(archive.read(entry["path"])) != entry["sha"]:
                output.unlink(missing_ok=True)
                raise ValueError("archive blob verification failed")
    print(f"Exported {len(files)} reviewed files from {commit}; no Git history.")
    print(f"SHA256 {hashlib.sha256(output.read_bytes()).hexdigest()}  {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ref", default="HEAD")
    args = parser.parse_args()
    export(args.output, args.ref)
