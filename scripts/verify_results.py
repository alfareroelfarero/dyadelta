#!/usr/bin/env python3
"""Fail closed on altered or incomplete archived aggregate results."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPECS = {"yahoo": ("yahoo-minilm-384-normalized", 384, 677305), "imagenet": ("imagenet-clip-512-normalized", 512, 1281167), "arxiv": ("arxiv-nomic-768-normalized", 768, 1344643)}
FAMILIES = ("EDEN", "E-RaBitQ", "TurboQuant")
LABELS = {"RaBitQ"}
for family in ("EDEN-MSE", "EDEN-prod", "TurboQuant-MSE", "TurboQuant-prod", "E-RaBitQ"):
    LABELS.update(f"{family} (b={b})" for b in (2, 4))
LABELS.update(f"RIQ Tangent (b={b}, sweeps=0, unit=true)" for b in (2, 4))
LABELS.add("RIQ Tangent (b=4, sweeps=2, unit=true)")
LABELS.update(f"RIQ Tangent Next (b={b}, debias={debias}, sweeps=0, unit=true)" for b in (2, 4) for debias in ("false", "true"))

def require(ok, message):
    if not ok:
        raise ValueError(message)

def main():
    manifest = dict(line.split()[::-1] for line in (ROOT / "benchmarks/SHA256SUMS").read_text().splitlines())
    require(len(manifest) == 3, "Expected exactly three result checksums")
    prov = json.loads((ROOT / "benchmarks/provenance.json").read_text())
    for key, name in (("baseline", "riq_tangent.rs"), ("next", "riq_tangent_next.rs")):
        require(hashlib.sha256((ROOT / "src/quantizers" / name).read_bytes()).hexdigest() == prov["source_sha256"][key], f"Source mismatch: {name}")
    wins = speeds = compact = count = 0
    for key, spec in SPECS.items():
        rel = f"benchmarks/results/riq-top3-{key}-seed1.json"
        raw = (ROOT / rel).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == manifest[rel], f"Hash mismatch: {key}")
        report = json.loads(raw)
        meta = report["meta"]
        require(meta["seed"] == 1 and meta["threads"] == 1 and meta["n_fit"] == 25000 and meta["n_reconstruct"] == 10000, f"Bad run meta: {key}")
        require(len(report["datasets"]) == 1, "Expected one dataset")
        ds = report["datasets"][0]
        require((ds["dataset"], ds["dim"], ds["n_base"]) == spec, "Bad dataset shape")
        require(ds["n_eval"] == 1000 and ds["n_candidates"] == 100 and ds["n_reconstruct"] == 10000, "Bad evaluation shape")
        methods = ds["methods"]
        require(len(methods) == 18 and {m["label"] for m in methods} == LABELS, f"Wrong methods: {key}")
        for m in methods:
            require(all(math.isfinite(m[k]) for k in ("bits_per_dim", "fit_s", "encode_s", "mse_score", "mse_recon", "bias_score")), "Nonfinite metric")
            require(all(0 <= m["recalls"][k] <= 1 for k in ("1", "10", "100")), "Invalid recall")
            require(0 < m["score_us"]["p50"] <= m["score_us"]["p99"], "Invalid latency")
            require(abs(m["bits_per_dim"] - m["model_bits_per_dim"] - m["code_bits_per_dim"]) < 1e-5, "Inconsistent byte accounting")
        count += len(methods)
        for b in (2, 4):
            a = next(m for m in methods if m["label"] == f"RIQ Tangent Next (b={b}, debias=false, sweeps=0, unit=true)")
            ref = next(m for m in methods if m["label"] == f"RIQ Tangent (b={b}, sweeps=0, unit=true)")
            require(a["recalls"] == ref["recalls"] and a["mse_recon"] == ref["mse_recon"], "Next/reference mismatch")
            baseline = [m for m in methods if not m["label"].startswith("RIQ") and f"b={b})" in m["label"]]
            wins += sum(a["recalls"]["10"] > max(m["recalls"]["10"] for m in baseline if m["label"].startswith(f)) for f in FAMILIES)
            speeds += a["score_us"]["p50"] < min(m["score_us"]["p50"] for m in baseline)
            compact += a["bits_per_dim"] < min(m["bits_per_dim"] for m in baseline)
    require((count, wins, speeds, compact) == (54, 15, 6, 6), "Unexpected aggregate comparison")
    print(f"Verified {count} aggregate records; primary recall wins {wins}/18, median scoring {speeds}/6, serialized rate {compact}/6.")

if __name__ == "__main__":
    main()
