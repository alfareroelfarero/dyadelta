#!/usr/bin/env python3
"""Verify the candidate-only aggregate archive subset. No third-party dependencies."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "benchmarks/candidate-2026-12-08"

def require(ok, message):
    if not ok:
        raise ValueError(message)

def main():
    p = json.loads((ROOT / "provenance.json").read_text())
    ds = {d["ds"]: d for d in p["datasets"]}
    seen = set()
    for r in p["runs"]:
        key = (r["dataset"], r["b"])
        require(key not in seen, "duplicate run")
        seen.add(key)
        for k in ("result", "config"):
            require(hashlib.sha256((ROOT / r[k]).read_bytes()).hexdigest() == r[k+"_sha256"], r[k])
        j = json.loads((ROOT / r["result"]).read_text())
        c = json.loads((ROOT / r["config"]).read_text())
        m = j["meta"]
        d = j["datasets"][0]
        ref = ds[r["dataset"]]
        require(len(j["datasets"]) == 1 and len(d["methods"]) == 1, "wrong method count")
        require((d["dataset"], d["dim"], d["n_base"]) == (ref["dataset"], ref["dim"], ref["n_base"]), "dataset mismatch")
        require((m["seed"], m["threads"], m["n_fit"], m["n_reconstruct"], d["n_eval"], d["n_candidates"]) == (1,1,25000,10000,1000,100), "protocol mismatch")
        require(c["datasets"] == [r["dataset"]] and c["methods"] == [{"name":"dyadelta","b":r["b"],"debias":False,"sweeps":0,"unit":r["dataset"]!="llama"}], "config mismatch")
        a = d["methods"][0]
        require(all(math.isfinite(a[k]) for k in ("bits_per_dim","fit_s","encode_s","mse_score","mse_recon","bias_score")), "nonfinite core metric")
        require(all(0 <= a["recalls"][k] <= 1 for k in ("1","10","100")), "invalid recall")
        require(abs(a["bits_per_dim"]-a["model_bits_per_dim"]-a["code_bits_per_dim"]) < 1e-5, "rate accounting")
        require(0 < a["score_us"]["p50"] <= a["score_us"]["p99"], "latency")
    require(seen == {(n,b) for n in ds for b in (2,4)} and len(seen)==16, "incomplete run set")
    require(sum(d["n_base"] for d in ds.values())==6098929, "base count")
    print("Verified 16 result JSONs and 16 configs; 8 datasets. Raw captures not present.")

if __name__ == "__main__":
    main()
