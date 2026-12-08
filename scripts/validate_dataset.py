"""Validate a previously formatted, independently identified VIBE file."""
import hashlib
from pathlib import Path

SPECS = {
    "yahoo": ("yahoo-minilm-384-normalized", 384, 677305),
    "imagenet": ("imagenet-clip-512-normalized", 512, 1281167),
    "arxiv": ("arxiv-nomic-768-normalized", 768, 1344643),
}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def validate(path, key, expected):
    import h5py
    import numpy as np
    name, dim, n = SPECS[key]
    if sha(path) != expected:
        raise ValueError("Formatted dataset hash mismatch")
    with h5py.File(path, "r") as f:
        base, query, candidates = (f[k] for k in ("base", "eval", "eval_candidates"))
        if base.shape != (n, dim) or query.ndim != 2 or query.shape[1] != dim or query.shape[0] < 1000:
            raise ValueError("Incorrect full dataset shape")
        if candidates.shape != (query.shape[0], 100) or not np.issubdtype(candidates.dtype, np.integer):
            raise ValueError("Invalid candidate shape or type")
        for i in range(0, len(candidates), 8192):
            c = candidates[i:i+8192]
            if c.min() < 0 or c.max() >= n or np.any(np.diff(np.sort(c, axis=1), axis=1) == 0):
                raise ValueError("Invalid/duplicate candidate ID")
        for matrix in (base, query):
            for i in range(0, len(matrix), 8192):
                v = matrix[i:i+8192].astype(np.float64)
                if not np.isfinite(v).all() or np.max(np.abs(np.linalg.norm(v, axis=1)-1)) > 1e-4:
                    raise ValueError("Normalized embedding contract failed")
        return {"dataset":name,"shapes":{k:list(f[k].shape) for k in ("base","eval","eval_candidates")},
                "formatted_sha256":expected,"numpy":np.__version__,"h5py":h5py.__version__}
