# Dyadelta

**Adaptive Dyadic-Delta Memory**

A research prototype combining progressive dyadic coordinate cells, local
redistribution of bit precision, and a retained-delta associative predictor
under a fixed persistent-state payload budget.

Dyadelta separates exact resident record lookup, bounded-score geometric
retrieval, and uncertified predictions. It runs locally on CPU without an API
key, external model, or downloaded dataset.

## Quick start

Python 3.11 or 3.12; install a compatible CPU PyTorch build first.

```bash
git clone https://github.com/alfareroelfarero/dyadelta.git
cd dyadelta
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -c constraints/security.txt --upgrade pip setuptools wheel filelock
python -m pip install -c constraints/security.txt --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu"
python -m pip install -c constraints/security.txt .
dyadelta hybrid-demo
```

On macOS, install `torch==2.15.0` from PyPI instead of the CPU wheel index.
macOS is not part of the CI matrix. Security constraints are not a full lockfile.
No environment variables are required. The package is a library, not a server.
The installed CLI prints deterministic JSON and exits nonzero on failure.

## API

```python
from dyadelta import DyadeltaConfig, DyadeltaMemory

memory = DyadeltaMemory(DyadeltaConfig(
    dimension=8, value_dim=2, capacity=16, budget=2048
))
key = [1, 0, 0, 0, 0, 0, 0, 0]
memory.write(17, key, [3, 4])
result = memory.read(key)
assert result is not None and result.certified
assert memory.read_id(17).tolist() == [3, 4]
print(memory.state_bytes)
```

Default reads abstain when no resident key is a strict winner under the score
bounds. Explicit `fallback="approximate"` or `fallback="delta"` opts into an
uncertified answer. Delta predictions have no resident ID or freshness guarantee.

The geometric arena retains two fixed bit planes per coordinate, plus optional
refinement planes. A new write may transfer a refinement plane from a donor
when the uncertainty proxy improves and a local conflict guard passes.
The matrix implements the retained delta rule.

| Component | Role |
|---|---|
| DyadeltaMemory | Integrated numeric memory (alias of HybridMemory) |
| GeometricMemory | Progressive addresses, local precision transfer, score bounds |
| DirectAssociativeMemory | Retained-delta tensor operator |
| LearnedControllerMemoryAdapter | Trainable numeric control |
| HFMemoryBoundary | Optional explicit-state integration |

## Mathematics and evidence

Read [integrated-core specification](docs/INTEGRATED_CORE_MILESTONE.md) and
[geometric contract](docs/GEOMETRIC_CORE.md).

```bash
python benchmarks/hybrid_core_smoke.py
```

This offline synthetic check compares adaptive and non-adaptive modes under
equal numeric payload budgets. It does not establish a general retrieval,
latency, or language-model advantage. Historical experiments of other codecs
are not evidence for this exact hybrid.

## Security and limitations

This is a research release candidate, not a production security boundary.
Only persistent numeric payloads count towards the budget; runtime objects,
scratch space, external models and allocator overhead do not. Score bounds use
FP64 slack, not formally verified directed rounding. No exact arbitrary recall,
secure deletion, multi-tenant isolation, hybrid persistence, concurrent writes,
or GPU acceleration is claimed. Evicted records may leave traces in the matrix.

The direct-state checkpoint API is for trusted inputs only. See [SECURITY.md](SECURITY.md).
Do not pass hostile input or user-controlled configuration to this prototype.

## Develop

```bash
python -m pip install -c constraints/security.txt -e ".[dev,hf]" build twine pip-audit
ruff check src tests benchmarks scripts
python -m pytest -q
dyadelta demo
dyadelta hybrid-demo
python -m build
python -m twine check dist/*
python scripts/check_distribution.py
python -m pip check
python scripts/dependency_audit.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [NOTICE](NOTICE).

## License

Apache License 2.0. See [LICENSE](LICENSE). Release requires confirmation of
rights for the transferred code. Third-party dependencies retain
their licenses. No package is published to PyPI by this repository.
