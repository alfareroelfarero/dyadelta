# Reproducibility

The archived v5 notebook is preserved as used. Its embedded Rust sources are extracted byte-for-byte; see benchmarks/provenance.json. The three aggregate files were received from the experiment operator and are included unchanged. The summary CSV is a derived view, not raw evidence. Run `python3 scripts/verify_results.py` from any working directory to verify SHA-256, source identities, all expected method labels, dataset sizes and finite core metrics.

The CLI workflow installs the two source modules into a fresh pinned upstream checkout without changing competitor implementations or metrics. Cargo.lock comes from the pinned upstream tree; use --locked. The configs contain only the selected methods from the upstream December configuration plus the two Dyadelta variants. The new CLI and CI are convenience tooling; their execution is pending independent validation. The notebook is the actual experimental recipe.

For every new run retain: original dataset SHA-256 and provenance, exact code and lockfile hashes, compiler version, CPU/OS and environment, full config, stdout/stderr, aggregate JSON and VQBR raw file. Do not mix seed results or overwrite raw output. For statistically defensible inference, use paired per-query results, report uncertainty and repeat across seeds and runs. A kernel interruption was reported after the supplied experiment; all three aggregate files have 18 records, but the root cause and final archive integrity are unknown.

To minimize disk use, execute one dataset at a time; save raw and JSON before deleting the original or reformatted dataset. The runner does not delete any data. The original notebook's download retry and checkpoint logic remain unchanged.

## Hardened runner

The new runner deliberately refuses implicit dataset downloads. Use the historical notebook to obtain source LFS metadata and a formatted file, or an independently verified equivalent. Provide expected original and formatted SHA-256s. The original source hash is explicitly marked as declared if original bytes are not supplied. Formatted bytes are hashed before and after, and shapes, normalized rows and candidate uniqueness are checked. The default upstream compiler 1.100.1 is taken from the earlier Yahoo-only experiment, not evidence that the later TOP3 run used the same compiler. The runner is not yet end-to-end tested.

## Current candidate evidence

The supplied preflight archive `dyadelta-preflight-1796723136460648593.zip` (SHA-256 `3a7c7ca138bac031ee49c4bd51bc27c0ec272349715048117e628bfbea04fc74`) was CRC-checked. Its `build-status.json`, `logs/git-checkout.log`, `logs/full-tests.log`, `logs/build.log`, and `synthetic-status.json` report the exact candidate fork commit `85f61364a831bece471d109212aa1114ac298007`, Rust 1.100.1, 287 passed tests (233 + 54), one ignored, zero failed, successful release build and ten successful synthetic dataset smokes. The recorded binary SHA-256 `5b38661458d4106811df5181427600b1b37d2cab5b8bc81ea26b028bde0d12fd` matches the binary hash reported in the candidate run provenance. The binary and datasets were not supplied for independent rehashing; this is supplied execution evidence, not a fresh local or independent replication.

The [candidate bundle](../benchmarks/candidate-2026-12-08/README.md) preserves 16 result/config pairs, provenance, source identity and a comparison with the published August baseline. Use `python3 scripts/verify_candidate_results.py` alongside the historical verifier. Current raw captures were not supplied; reported raw hashes are not verification of the bytes. Do not mix the separate historical and current run timings. The two remaining datasets require additional disk space. See the candidate report for exact configuration and reproduction commands.
