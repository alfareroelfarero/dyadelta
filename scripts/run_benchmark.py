#!/usr/bin/env python3
"""Run one full dataset using the pinned original benchmark."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
from prepare_vqb import ROOT, prepare, PIN, MODULES

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["yahoo", "imagenet", "arxiv"])
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    path = prepare(ROOT / ".work/vq-bench")
    config = json.loads((ROOT / "benchmarks/configs" / f"riq-top3-{args.dataset}-seed1.json").read_text())
    config["seed"] = args.seed
    dest = ROOT / ".work/runs" / (args.dataset + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f"))
    dest.mkdir(parents=True)
    conf = dest / f"riq-top3-{args.dataset}-seed{args.seed}.json"
    conf.write_text(json.dumps(config, indent=2) + "\n")
    env = dict(os.environ, RAYON_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VQB_RESULTS_DIR=str(dest / "results"), VQB_CODES_DIR=str(dest / "codes"), VQB_DATA_DIR=str(path / "data"))
    def run(*cmd):
        with (dest / "run.log").open("a", encoding="utf-8") as log:
            log.write(repr(cmd) + "\n")
            log.flush()
            p = subprocess.Popen([str(x) for x in cmd], cwd=path, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
            for line in p.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if p.wait():
                raise subprocess.CalledProcessError(p.returncode, cmd)
    run("cargo", "test", "--release", "--locked", "riq_tangent")
    run("cargo", "build", "--release", "--locked")
    binary = path / "target/release/vqb"
    provenance = {"upstream": PIN, "source_blobs": MODULES, "config_sha256": sha(conf), "binary_sha256": sha(binary), "cargo_lock_sha256": sha(path / "Cargo.lock"), "platform": platform.platform(), "compiler": subprocess.check_output(["rustc", "-Vv"], text=True), "threads": 1, "stream": True}
    (dest / "provenance.json").write_text(json.dumps(provenance, indent=2))
    run(binary, "data", "get", args.dataset, "--stream")
    run(binary, "run", conf, "--dry-run", "--stream")
    run(binary, "run", conf, "--fresh", "--stream")
    result = dest / "results" / (conf.stem + ".json")
    raw = dest / "results/raw" / (conf.stem + ".raw")
    d = json.loads(result.read_text())
    if len(d["datasets"]) != 1 or len(d["datasets"][0]["methods"]) != 18 or d["meta"]["seed"] != args.seed or d["meta"]["threads"] != 1:
        raise RuntimeError("Unexpected result metadata")
    with raw.open("rb") as f:
        if f.read(4) != b"VQBR":
            raise RuntimeError("Invalid raw header")
    (dest / "complete.json").write_text(json.dumps({"result_sha256": sha(result), "raw_sha256": sha(raw)}, indent=2))
    print("Results:", dest)

if __name__ == "__main__":
    main()
