# Initial independent snapshot

This is a curated transfer of the integrated geometric/delta implementation
from the predecessor research project. It includes the numeric kernels,
learned controller, HF boundary contract, direct checkpoint API, independent
reference, synthetic hybrid benchmark, and selected regression tests.

Older quasicrystal, fractal, Penrose, Fibonacci, parallax, native atlas,
external comparison harnesses and archived evidence remain in the predecessor
research archive. They are intentionally not silently relicensed or imported
into this release. The legacy overwrite benchmark test is also kept there.

No old Git commit ancestry, workflow logs, branch archive, tags, or datasets
are included. The new package name is dyadelta; DyadeltaMemory and
DyadeltaConfig are public aliases of the integrated hybrid types.

Release gate: pass this repository's CI, audit dependency versions and licenses,
review the exact snapshot for secrets and third-party rights, sanitize all
new Git author/committer metadata before public visibility, and enable branch
protection and private vulnerability reporting. No public release is asserted.
