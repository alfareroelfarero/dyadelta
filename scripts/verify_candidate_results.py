#!/usr/bin/env python3
"""Verify the candidate-only aggregate archive subset. No third-party dependencies."""
import csv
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
    summary = {}
    with (ROOT / 'summary.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            key = (row['dataset'], int(row['b']))
            require(key not in summary, 'duplicate summary row')
            summary[key] = row
    manifest = dict(line.split()[::-1] for line in (ROOT / 'SHA256SUMS').read_text().splitlines())
    require(len(manifest) == 32, 'wrong checksum count')
    source = (ROOT / 'integration/dyadelta.rs').read_bytes()
    require(hashlib.sha1(f'blob {len(source)}\0'.encode() + source).hexdigest() == '4f4b039b3ac96c2bdfd72db6b7a0f33c7d2e69c7', 'adapter source mismatch')
    for r in p["runs"]:
        key = (r["dataset"], r["b"])
        require(key not in seen, "duplicate run")
        seen.add(key)
        for k in ("result", "config"):
            require(manifest.get(r[k]) == r[k+'_sha256'], 'manifest mismatch')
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
        unit = str(r['dataset'] != 'llama').lower()
        require(a['label'] == f"Dyadelta (b={r['b']}, debias=false, sweeps=0, unit={unit})", 'method label mismatch')
        require((c['seed'], c['threads'], c['n_fit'], c['n_reconstruct'], c['n_eval'], c['k'], c['temp']) == (1,1,25000,10000,1000,[1,10,100],[0.05,0.2,1]), 'config protocol mismatch')
        row = summary.pop((d['dataset'], r['b']))
        expected = {k:d[k] for k in ('dim','n_base','n_eval','n_candidates')}
        expected.update({k:a[k] for k in ('bits_per_dim','code_bits_per_dim','model_bits_per_dim','mse_recon','mse_score','fit_s','fit_peak_bytes','encode_s','encode_peak_bytes','recon_us')})
        expected.update(recall1=a['recalls']['1'], recall10=a['recalls']['10'], score_p50_us=a['score_us']['p50'], score_p99_us=a['score_us']['p99'])
        require(all(float(row[k]) == x for k,x in expected.items()), 'summary differs from original result')
        require(all(math.isfinite(a[k]) for k in ("bits_per_dim","fit_s","encode_s","mse_score","mse_recon","bias_score")), "nonfinite core metric")
        require(all(0 <= a["recalls"][k] <= 1 for k in ("1","10","100")), "invalid recall")
        require(abs(a["bits_per_dim"]-a["model_bits_per_dim"]-a["code_bits_per_dim"]) < 1e-5, "rate accounting")
        require(0 < a["score_us"]["p50"] <= a["score_us"]["p99"], "latency")
    require(not summary, 'unexpected summary rows')
    require(seen == {(n,b) for n in ds for b in (2,4)} and len(seen)==16, "incomplete run set")
    require(sum(d["n_base"] for d in ds.values())==6098929, "base count")
    print("Verified 16 result JSONs and 16 configs; 8 datasets. Raw captures not present.")

if __name__ == "__main__":
    main()
