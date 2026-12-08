# Upstream integration

This repository publishes the research quantizer as native Rust modules for the VQ-Bench Quantizer trait. It intentionally does not duplicate the benchmark or advertise an untested standalone API. The primary module is src/quantizers/riq_tangent_next.rs, the historical reference is riq_tangent.rs. The exact benchmark names are riq_tangent_next and riq_tangent.

Use scripts/prepare_vqb.py to register the two modules at pinned upstream commit 10250332708c4b09fad60feb7301486ea4c3d786. The script checks exact source hashes and refuses unexpected tracked changes. Upstream is MIT licensed; the original copyright/license is retained in LICENSES. For a future upstream contribution, adapt formatting and tests on a fork and re-run comparisons after any behavioral changes. This repository is not an accepted upstream contribution.
