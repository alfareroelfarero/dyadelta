"""Research reference: exact box/ball score support and selective read."""

from __future__ import annotations

import numpy as np


def _validate(lower, upper, p, beta, radius):
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    if lo.ndim != 2 or not len(lo) or hi.shape != lo.shape or p.shape != (lo.shape[1],):
        raise ValueError("use nonempty [keys, coordinates] boxes and a coordinate query")
    if not np.isfinite(lo).all() or not np.isfinite(hi).all() or not np.isfinite(p).all():
        raise ValueError("box and query must be finite")
    if np.any(lo > hi) or not np.isfinite(radius) or not 0 <= radius <= 1:
        raise ValueError("box must be ordered; radius must be in [0, 1]")
    if not np.isfinite(beta) or beta < 0:
        raise ValueError("orthogonal query norm must be finite and nonnegative")
    lo, hi = np.maximum(lo, -radius), np.minimum(hi, radius)
    if np.any(lo > hi):
        raise ValueError("box is infeasible at the given radius")
    n = np.clip(0, lo, hi)
    minimum = np.einsum("ij,ij->i", n, n)
    # Reject even slightly infeasible input; callers may enclose rounded inputs.
    if np.any(minimum > radius**2):
        raise ValueError("box is infeasible at the given radius")
    return lo, hi, p, minimum


def _support_valid(lo, hi, p, beta, radius, minimum, tight):
    # A relative scale keeps the lambda bracket well conditioned for small queries.
    scale = max(beta, float(np.max(np.abs(p), initial=0)))
    if scale == 0:
        return np.zeros(len(lo))
    p = p / scale
    beta = beta / scale
    r2 = radius**2
    corner = np.where(p > 0, hi, np.where(p < 0, lo, np.clip(0, lo, hi)))
    box = corner @ p
    residual = np.sqrt(np.maximum(0, r2 - minimum))
    norm_q = np.sqrt(float(p @ p) + beta**2)
    coarse = np.minimum(box + beta * residual, radius * norm_q)
    slack = 1e-12 * (1 + len(p)) * (1 + norm_q)
    if not tight or radius == 0:
        return (coarse + slack) * scale

    out = coarse.copy()
    corner_norm2 = np.einsum("ij,ij->i", corner, corner)
    if beta == 0:
        done = corner_norm2 <= r2
        out[done] = box[done]
    else:
        done = np.zeros(len(lo), dtype=bool)
    # Near a tangent, the separable bound remains valid and avoids unstable lambda.
    active = np.flatnonzero(~done & (r2 - minimum > 1e-14))
    if active.size:
        lb, ub = lo[active], hi[active]
        left = np.zeros(len(active))
        right = np.ones(len(active))

        def evaluate(lam):
            y = np.clip(p / lam[:, None], lb, ub)
            z = beta / lam
            e = np.einsum("ij,ij->i", y, y) + z*z
            return y, z, e

        for _ in range(1024):
            high = evaluate(right)[2] > r2
            if not np.any(high):
                break
            right[high] *= 2
        else:
            raise ArithmeticError("could not bracket the cell support")
        for _ in range(48):
            mid = (right + left) / 2
            outside = evaluate(mid)[2] > r2
            left = np.where(outside, mid, left)
            right = np.where(outside, right, mid)
        y, z, e = evaluate(right)
        # Dual upper bound at ANY positive lambda, even before full convergence.
        dual = y @ p + beta*z + 0.5 * right * (r2 - e)
        out[active] = np.minimum(out[active], dual)
    # Numeric slack, not a proof of directed floating-point rounding.
    return (out + slack) * scale


def score_intervals(lower, upper, p, beta, radius=1.0, *, tight=True):
    """Enclose dot scores using a shared orthonormal basis; no raw key is needed."""
    lo, hi, p, minimum = _validate(lower, upper, p, beta, radius)
    a = -_support_valid(lo, hi, -p, beta, radius, minimum, tight)
    b = _support_valid(lo, hi, p, beta, radius, minimum, tight)
    return a, b


def strict_winner(lower, upper):
    """Return a certified key index or None; equality is intentionally abstention."""
    lo, hi = np.asarray(lower), np.asarray(upper)
    if lo.ndim != 1 or len(lo) == 0 or lo.shape != hi.shape:
        raise ValueError("provide two nonempty, equal-size score vectors")
    if not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(lo > hi):
        raise ValueError("scores must be finite and lower must not exceed upper")
    i = int(np.argmax(lo))
    rivals = np.arange(len(lo)) != i
    return i if lo[i] > np.max(hi[rivals], initial=-np.inf) else None


def pruned_intervals(lower, upper, p, beta, radius=1.0):
    """Return sound score bounds, refining only possible winners.

    Discarded contenders retain their conservative coarse bounds; therefore
    reported intervals need not equal a full tight solve.
    """
    a, b = score_intervals(lower, upper, p, beta, radius, tight=False)
    if strict_winner(a, b) is not None:
        return a, b, 0
    keep = b >= np.max(a)
    c, d = score_intervals(np.asarray(lower)[keep], np.asarray(upper)[keep], p, beta, radius)
    a[keep] = np.maximum(a[keep], c)
    b[keep] = np.minimum(b[keep], d)
    return a, b, int(np.count_nonzero(keep))


def read_after_pruning(lower, upper, p, beta, radius=1.0):
    """Screen all boxes cheaply, refine only live contenders if needed."""
    a, b, count = pruned_intervals(lower, upper, p, beta, radius)
    return strict_winner(a, b), count
