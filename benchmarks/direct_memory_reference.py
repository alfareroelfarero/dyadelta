"""Independent CPU reference: NumPy float64 and exact rational arithmetic.

No production memory, controller, Torch recurrence or decoder is imported.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

DOUBLE_EPSILON = np.finfo(np.float64).eps


def normalize(raw: np.ndarray, epsilon: float) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.float64)
    return np.array([row / max(math.hypot(*row), epsilon) for row in raw])


def step(state, keys, values, gate, retention, *, epsilon=DOUBLE_EPSILON):
    """Scalar batch loop with independent matrix multiplication and outer product."""
    state = np.asarray(state, dtype=np.float64)
    addresses = normalize(keys, epsilon)
    values = np.asarray(values, dtype=np.float64)
    gates = np.broadcast_to(np.asarray(gate).reshape(-1), (state.shape[0],))
    rhos = np.broadcast_to(np.asarray(retention).reshape(-1), (state.shape[0],))
    output = state.copy()
    for batch, (key, value, weight, rho) in enumerate(zip(addresses, values, gates, rhos)):
        retained = rho * state[batch]
        error = value - retained @ key
        output[batch] = retained + weight * np.outer(error, key) / max(float(key @ key), epsilon)
    return output


def read(state, queries, *, epsilon=DOUBLE_EPSILON):
    return np.stack([matrix @ query for matrix, query in zip(state, normalize(queries, epsilon))])


def rational_write(state, key, value, *, gate=Fraction(1), retention=Fraction(1)):
    """Exact unclamped operator for an explicitly supplied nonzero rational key."""
    energy = sum(component * component for component in key)
    if not energy:
        raise ValueError("rational key must be nonzero")
    retained = [[retention * entry for entry in row] for row in state]
    prediction = [sum(entry * component for entry, component in zip(row, key)) for row in retained]
    return [
        [entry + gate * (target - predicted) * component / energy
         for entry, component in zip(row, key)]
        for row, target, predicted in zip(retained, value, prediction)
    ]


def symbolic_certificates() -> dict[str, bool]:
    """Algebraic identities, with the analytical assumptions stated in the proof note."""
    import sympy as sp

    e, z = sp.symbols("e z", positive=True)
    w, rho, v, p = sp.symbols("w rho v p", real=True)
    current_read = p + w * (v - p) * e / z
    certificates = {
        "clamped_current_key": sp.simplify(v - current_read - (1 - w * e / z) * (v - p)) == 0,
        "full_write_exact_when_unclamped": sp.simplify(current_read.subs({w: 1, z: e}) - v) == 0,
        "partial_write_convex_when_unclamped": sp.simplify(current_read.subs(z, e) - ((1 - w) * p + w * v)) == 0,
        "repeated_key_fixed_point": sp.simplify(w * v / (1 - (1 - w) * rho) -
                                                ((1 - w) * rho * w * v / (1 - (1 - w) * rho) + w * v)) == 0,
    }
    x, y = sp.symbols("x y", real=True)
    key = sp.Matrix([x, y])
    energy = x * x + y * y
    projector = key * key.T / energy
    certificates["rank_one_projector_idempotence"] = sp.simplify(projector * projector - projector) == sp.zeros(2)
    homogeneous = sp.eye(2) - w * projector
    certificates["homogeneous_key_eigenvalue"] = sp.simplify(homogeneous * key - (1 - w) * key) == sp.zeros(2, 1)
    a, b = sp.symbols("a b", real=True)
    correction = (v - (a * x + b * y)) * key / energy
    new = sp.Matrix([a, b]) + correction
    q1, q2 = sp.symbols("q1 q2", real=True)
    query = sp.Matrix([q1, q2])
    certificates["interference_identity"] = sp.simplify(
        (new - sp.Matrix([a, b])).dot(query) - (v - (a * x + b * y)) * key.dot(query) / energy
    ) == 0
    expected_energy = a * a + b * b - (a * x + b * y) ** 2 / energy + v * v / energy
    certificates["full_write_energy_identity"] = sp.simplify((new.T * new)[0] - expected_energy) == 0
    lam, dot = sp.symbols("lam dot", real=True)
    gram = (1 - lam) ** 2 + lam ** 2 + 2 * lam * (1 - lam) * dot
    certificates["complementary_residual_gram"] = sp.simplify(gram - gram.subs(lam, 1 - lam)) == 0
    return certificates
