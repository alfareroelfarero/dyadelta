# Standalone experimental Rust API

The root crate is a new, dependency-free implementation of the unit-mode, no-debias, zero-sweep algorithm. It is not the measured adapter and must not inherit its performance claims. The exact benchmark modules in src/quantizers remain unchanged and are not compiled into the standalone crate.

```sh
cargo test --locked
cargo run --locked --example quickstart
```

The API checks dimensions (8–65536, multiple of eight), bit depth, finite values, unit norms within 1e-4, fit sample count and a fit-cell budget of 32 million. Only normalized base vectors are supported. Queries can be arbitrary finite f32 vectors. The library uses f64 scoring and a prepared query tied by lifetime to its model. It checks code width and reserved code bits. Model imports check the canonical levels, finite values, anchor norms and angle bounds. It contains no unsafe code or third-party dependencies. Process-level OOM and adversarial resource consumption remain outside its guarantees.

## Version 1 format

The standalone envelope adds a 16-byte header to the adapter's no-debias model payload: ASCII DYAD (4), version=1 (1), bit depth (1), unit flag=1 (1), reserved zero (1), dimension (u32 LE), payload length (u32 LE). Reject unknown versions, flags, dimensions or lengths. Code records are unframed and require the matching model. The two unused high bits of the final packed direction byte at b=4 must be zero. Codes do not carry a model identifier; applications must bind them to an externally authenticated model and manage container integrity. This is format validation, not cryptographic authentication.

The standalone variant uses a numerically stable Householder vector near +e1, precomputed reflectors, immutable parsed models, reusable prepared queries and stops Lloyd fitting when assignments stabilize. It limits initialization retries. Model size in standalone reports must include the 16-byte header. Floating-point changes may alter codes; no bit-exact equivalence or speedup relative to the adapter is claimed. Cross-platform contract tests passed on Linux, Windows and macOS with Rust 1.85 at revision `31b157a`; fresh comparative benchmarks remain required.

The tests cover randomized inputs across seven dimensions and three seeds, both bit depths, serialization, truncation, mutations, nonfinite data, unit norm, score equivalence, near-pole inputs and concurrent queries. These contract tests passed on the cited revision; mutation tests are not a full coverage-guided fuzz campaign.
