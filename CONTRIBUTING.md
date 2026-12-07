# Contributing

Use Python 3.11–3.12, an isolated environment, and CPU PyTorch 2.15 or newer.
Install the project with `python -m pip install -c constraints/security.txt -e ".[dev,hf]" pip-audit`.

Run `ruff check src tests benchmarks scripts`, `python -m pytest -q`,
`dyadelta hybrid-demo` and `python benchmarks/hybrid_core_smoke.py`. Run `python scripts/dependency_audit.py`
and `python scripts/check_distribution.py` after building distributions.
Open a focused pull request with tests and an explanation of assumptions.
Do not include local datasets, credentials, personal data or model checkpoints.
Keep negative results and distinguish synthetic checks from comparative evidence.
By contributing, you confirm that you have the right to submit your changes
under the repository license.
