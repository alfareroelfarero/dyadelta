# Reproducibility

The archived v5 notebook is preserved as used. Its embedded Rust sources are extracted byte-for-byte; see benchmarks/provenance.json. The three aggregate files were received from the experiment operator and are included unchanged. The summary CSV is a derived view, not raw evidence. Run `python3 scripts/verify_results.py` from any working directory to verify SHA-256, source identities, all expected method labels, dataset sizes and finite core metrics.

The CLI workflow installs the two source modules into a fresh pinned upstream checkout without changing competitor implementations or metrics. Cargo.lock comes from the pinned upstream tree; use --locked. The configs contain only the selected methods from the upstream December configuration plus the two Dyadelta variants. The new CLI and CI are convenience tooling; their execution is pending independent validation. The notebook is the actual experimental recipe.

For every new run retain: original dataset SHA-256 and provenance, exact code and lockfile hashes, compiler version, CPU/OS and environment, full config, stdout/stderr, aggregate JSON and VQBR raw file. Do not mix seed results or overwrite raw output. For statistically defensible inference, use paired per-query results, report uncertainty and repeat across seeds and runs. A kernel interruption was reported after the supplied experiment; all three aggregate files have 18 records, but the root cause and final archive integrity are unknown.

To minimize disk use, execute one dataset at a time; save raw and JSON before deleting the original or reformatted dataset. The runner does not delete any data. The original notebook's download retry and checkpoint logic remain unchanged.

## Hardened runner

The new runner deliberately refuses implicit dataset downloads. Use the historical notebook to obtain source LFS metadata and a formatted file, or an independently verified equivalent. Provide expected original and formatted SHA-256s. The original source hash is explicitly marked as declared if original bytes are not supplied. Formatted bytes are hashed before and after, and shapes, normalized rows and candidate uniqueness are checked. The default upstream compiler 1.100.1 is taken from the earlier Yahoo-only experiment, not evidence that the later TOP3 run used the same compiler. The runner is not yet end-to-end tested.
