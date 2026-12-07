"""Fixed-budget geometric key/value memory with progressive certified reads."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .certified_geometry import pruned_intervals, strict_winner

_MAX_BITS = 8


@dataclass(frozen=True)
class GeometricMemoryConfig:
    dimension: int = 64
    value_dim: int = 32
    capacity: int = 128
    budget: int = 32768
    charts: int = 4
    adaptive: bool = True

    def __post_init__(self):
        for x in (self.dimension, self.value_dim, self.capacity, self.budget):
            if type(x) is not int or x <= 0:
                raise ValueError("dimensions, capacity and budget must be positive integers")
        if type(self.charts) is not int or not 0 <= self.charts <= 32767:
            raise ValueError("invalid chart count")
        if type(self.adaptive) is not bool:
            raise ValueError("adaptive must be boolean")
        if self.capacity >= 2**31:
            raise ValueError("capacity exceeds the tag representation")


@dataclass(frozen=True)
class GeometricRead:
    record_id: int
    value: np.ndarray
    certified: bool
    lower: float
    upper: float
    rival_upper: float


@dataclass(frozen=True)
class GeometricWrite:
    row: int
    donor: int | None
    evicted_id: int | None
    address_changed: bool


def _unit(vector, dimension):
    x = np.asarray(vector, dtype=np.float64)
    if x.shape != (dimension,) or not np.isfinite(x).all():
        raise ValueError("invalid key or query")
    scale = np.max(np.abs(x))
    if scale == 0:
        raise ValueError("zero key or query")
    x = x / scale
    return x / np.linalg.norm(x)


class GeometricMemory:
    """CPU reference backend; mutable instance owns a fixed array payload.

    Explicit record IDs avoid fingerprint collisions. A FIFO insertion or a
    value-only overwrite is the only mutation entry point. Query scores concern
    resident original unit keys, not evicted records or semantic labels.
    """

    def __init__(self, config: GeometricMemoryConfig | None = None):
        self.config = c = config or GeometricMemoryConfig()
        d, n = c.dimension, c.capacity
        self.plane_bytes = p = (d + 7) // 8
        # Reject impossible configurations before allocating any large array.
        base_bytes = 8 + n * (8 + 4 * c.value_dim + 2 + 8 + 2 * p) + c.charts * d
        if base_bytes > c.budget:
            raise ValueError("budget cannot hold the configured base records")
        self.cursor = np.zeros(2, dtype="<u4")
        self.ids = np.zeros(n, dtype="<u8")
        self.values = np.zeros((n, c.value_dim), dtype="<f4")
        self.groups = np.full(n, -1, dtype="<i2")
        self.centers = np.zeros((c.charts, d), dtype=np.int8)
        self.ranges = np.ones(n, dtype="<f8")
        self.base = np.zeros((n, 2, p), dtype=np.uint8)
        if self.state_bytes != base_bytes:
            raise AssertionError("base layout accounting mismatch")
        count = min((c.budget - base_bytes) // (p + 5), n * (_MAX_BITS - 2))
        self.planes = np.zeros((count, p), dtype=np.uint8)
        self.owners = np.full(count, -1, dtype="<i4")
        self.levels = np.zeros(count, dtype=np.uint8)

    @property
    def state_bytes(self):
        return sum(a.nbytes for a in vars(self).values() if isinstance(a, np.ndarray))

    @property
    def size(self):
        return int(self.cursor[1])

    @property
    def precision_bits(self) -> tuple[int, ...]:
        """Retained coordinate precision for each live row."""
        return tuple(self._width(j) for j in range(self.size))

    def _center(self, group):
        if group < 0:
            return np.zeros(self.config.dimension)
        return self.centers[group].astype(np.float64) / 127

    def _chart(self, x, row):
        refs = set(map(int, np.delete(self.groups[:self.size], row)
                       if row < self.size else self.groups[:self.size]))
        # A chart is immutable while a different live row references it.
        best, center, span = -1, self._center(-1), 1.0
        for g in sorted(refs - {-1}):
            candidate = self._center(g)
            radius = float(np.max(np.abs(x - candidate)))
            if radius < span:
                best, center, span = g, candidate, radius
        if best == -1 or span > 0.25:
            free = next((g for g in range(self.config.charts) if g not in refs), None)
            if free is not None:
                code = np.clip(np.rint(x * 127), -127, 127).astype(np.int8)
                candidate = code.astype(np.float64) / 127
                radius = float(np.max(np.abs(x - candidate)))
                if radius < span:
                    self.centers[free] = code
                    best, center, span = free, candidate, radius
        # Power-of-two range with a positive floor; never clips the original.
        width = max(2.0**-20, float(2.0 ** np.ceil(np.log2(max(span, 2.0**-20)))))
        return best, center, width

    def _owned(self, row):
        ix = np.flatnonzero(self.owners == row)
        return ix[np.argsort(self.levels[ix])]

    def _width(self, row):
        return 2 + len(self._owned(row))

    def _pack(self, codes, level):
        return np.packbits((codes >> (_MAX_BITS - 1 - level)) & 1, bitorder="little")

    def _prefix(self, row):
        d = self.config.dimension
        owned = self._owned(row)
        code = np.zeros(d, dtype=np.int32)
        for plane in self.base[row]:
            code = 2 * code + np.unpackbits(plane, count=d, bitorder="little")
        for idx in owned:
            code = 2 * code + np.unpackbits(self.planes[idx], count=d, bitorder="little")
        return code, 2 + len(owned)

    def cells(self):
        """Decode only retained prefixes to coordinate boxes in original space."""
        n, d = self.size, self.config.dimension
        lo, hi = np.empty((n, d)), np.empty((n, d))
        for row in range(n):
            code, width = self._prefix(row)
            center = self._center(int(self.groups[row]))
            span = self.ranges[row]
            step = 2 * span / (1 << width)
            lo[row] = center - span + code * step
            hi[row] = lo[row] + step
        # Conservative numerical padding, not directed-rounding arithmetic.
        return lo - 1e-12, hi + 1e-12

    def write(self, record_id: int, key, value):
        if type(record_id) is not int or not 0 <= record_id < 2**64:
            raise ValueError("record_id must be an unsigned 64-bit integer")
        x = _unit(key, self.config.dimension)
        with np.errstate(over="ignore", invalid="ignore"):
            v = np.asarray(value, dtype=np.float32)
        if v.shape != (self.config.value_dim,) or not np.isfinite(v).all():
            raise ValueError("invalid value")
        matches = np.flatnonzero(self.ids[:self.size] == record_id)
        if len(matches):
            row = int(matches[0])
            self.values[row] = v
            return GeometricWrite(row, None, None, False)

        cursor, used = map(int, self.cursor)
        row = cursor
        evicted = int(self.ids[row]) if used == self.config.capacity else None
        group, center, span = self._chart(x, row)
        codes = np.clip(
            np.floor(((x - center) / span + 1) * (1 << (_MAX_BITS - 1))),
            0, (1 << _MAX_BITS) - 1,
        ).astype(np.uint8)
        self.groups[row], self.ranges[row] = group, span
        self.ids[row], self.values[row] = record_id, v
        for level in range(2):
            self.base[row, level] = self._pack(codes, level)
        owned = self._owned(row)
        if used < self.config.capacity:
            quota, extra = divmod(len(self.owners), self.config.capacity)
            count = quota + int(row < extra)
            owned = np.flatnonzero(self.owners < 0)[:count]
        for level, idx in enumerate(owned, start=2):
            self.owners[idx], self.levels[idx] = row, level
            self.planes[idx] = self._pack(codes, level)

        donor = None
        # For a fixed incoming query the box score width is proportional to
        # span / 2**width. Transfer only if receiver shrinkage exceeds donor
        # expansion. This optimizes an uncertainty proxy, not top-1 accuracy.
        width = 2 + len(owned)
        if self.config.adaptive and used == self.config.capacity and width < _MAX_BITS:
            gain = span / (1 << (width + 1))
            candidates = [
                (self.ranges[j] / (1 << self._width(j)), j)
                for j in range(used) if j != row and self._width(j) > 2
            ]
            # Conflict guard: the donor's enlarged cell must still score below
            # the receiver's refined cell on the incoming key. This does not
            # guarantee rankings for other queries or all other competitors.
            next_code = codes.astype(np.int32) >> (_MAX_BITS - width - 1)
            receiver_step = 2 * span / (1 << (width + 1))
            receiver_lo = center - span + next_code * receiver_step
            receiver_lower = float(np.sum(np.minimum(
                x * receiver_lo, x * (receiver_lo + receiver_step)
            )))
            for harm, j in sorted(candidates):
                if gain <= harm:
                    break
                prefix, bits = self._prefix(j)
                donor_center = self._center(int(self.groups[j]))
                donor_span = self.ranges[j]
                donor_step = 2 * donor_span / (1 << (bits - 1))
                donor_lo = donor_center - donor_span + (prefix >> 1) * donor_step
                donor_upper = float(np.sum(np.maximum(
                    x * donor_lo, x * (donor_lo + donor_step)
                )))
                if donor_upper + 1e-10 >= receiver_lower:
                    continue
                idx = self._owned(j)[-1]
                self.owners[idx], self.levels[idx] = row, width
                self.planes[idx] = self._pack(codes, width)
                donor = j
                break
        self.cursor[:] = ((cursor + 1) % self.config.capacity,
                          min(used + 1, self.config.capacity))
        return GeometricWrite(row, donor, evicted, True)

    def read(self, query, *, require_certified: bool = False):
        q = _unit(query, self.config.dimension)
        if not self.size:
            return None
        lo, hi = self.cells()
        lower, upper, _ = pruned_intervals(lo, hi, q, 0.0)
        winner = strict_winner(lower, upper)
        if winner is None:
            if require_certified:
                return None
            winner = int(np.argmax(((lo + hi) / 2) @ q))
            certified = False
        else:
            certified = True
        rival = float(np.max(np.delete(upper, winner), initial=-np.inf))
        return GeometricRead(int(self.ids[winner]), self.values[winner].copy(),
                             certified, float(lower[winner]), float(upper[winner]), rival)

    def read_id(self, record_id: int):
        """Exact resident ID lookup; no geometric inference is involved."""
        if type(record_id) is not int or not 0 <= record_id < 2**64:
            raise ValueError("record_id must be an unsigned 64-bit integer")
        hits = np.flatnonzero(self.ids[:self.size] == record_id)
        return self.values[hits[0]].copy() if len(hits) else None
