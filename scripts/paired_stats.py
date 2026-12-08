#!/usr/bin/env python3
"""Read VQBR v6 and calculate paired query bootstrap intervals.

Tie breaking is ascending candidate position, not upstream ChaCha. Check
boundary ties and agreement with aggregate before attributing results to VQ-Bench.
"""
import argparse
import json
import math
from pathlib import Path
import random
import struct

class Reader:
    def __init__(self, stream, size):
        self.f, self.remaining = stream, size
    def take(self, n):
        if not 0 <= n <= self.remaining:
            raise ValueError('truncated capture')
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError('truncated capture')
        self.remaining -= n
        return b
    def skip(self, n):
        if not 0 <= n <= self.remaining:
            raise ValueError('truncated capture')
        self.f.seek(n, 1)
        self.remaining -= n
    def u32(self): return struct.unpack('<I', self.take(4))[0]
    def u64(self): return struct.unpack('<Q', self.take(8))[0]
    def flag(self):
        b = self.take(1)[0]
        if b not in (0, 1): raise ValueError('bad boolean')
        return b
    def string(self):
        n = self.u32()
        if n > 16384: raise ValueError('oversized string')
        return self.take(n).decode()
    def skip_vector(self, width, expected=None):
        n = self.u32()
        if expected is not None and n != expected: raise ValueError('bad vector width')
        self.skip(n * width)
    def rows(self, n, width, keep):
        if self.u32() != n: raise ValueError('bad row count')
        out = []
        for _ in range(n):
            if self.u32() != width: raise ValueError('bad row width')
            if keep:
                row = struct.unpack(f'<{width}f', self.take(4 * width))
                if not all(map(math.isfinite, row)): raise ValueError('nonfinite score')
                out.append(row)
            else:
                self.skip(4 * width)
        return out

def read_capture(path):
    path = Path(path)
    with path.open('rb') as stream:
        r = Reader(stream, path.stat().st_size)
        if r.take(4) != b'VQBR' or r.u32() != 6: raise ValueError('only VQBR v6 supported')
        name, seed = r.string(), r.u64()
        r.skip_vector(8); r.skip_vector(8)
        nr, nfit, ts, threads, cores = (r.u64() for _ in range(5))
        arch, osname = r.string(), r.string()
        if r.u32() != 1: raise ValueError('one dataset required')
        dataset = r.string()
        dim, nbase, nq, nc = (r.u64() for _ in range(4))
        if not (1 <= dim <= 65536 and 1 <= nq <= 100000 and 1 <= nc <= 10000 and nq*nc <= 2_000_000 and nr <= 100000):
            raise ValueError('capture exceeds analysis bounds')
        if r.u32() != nq: raise ValueError('bad candidate rows')
        for _ in range(nq):
            if r.u32() != nc: raise ValueError('bad candidate width')
            ids = struct.unpack(f'<{nc}I', r.take(nc*4))
            if len(set(ids)) != nc or max(ids) >= nbase: raise ValueError('invalid candidates')
        truth = r.rows(nq, nc, True)
        r.skip_vector(4, nr)
        r.rows(nr, dim, False)
        nm = r.u32()
        if not 1 <= nm <= 128 or nm*nq*nc > 12_000_000: raise ValueError('too many scores')
        methods = {}
        for _ in range(nm):
            label = r.string()
            if label in methods: raise ValueError('duplicate method')
            r.skip(11*8)
            if r.flag(): r.skip(8)
            methods[label] = r.rows(nq, nc, True)
            if r.flag(): r.rows(nr, dim, False)
            if r.flag(): r.string()
        if r.remaining: raise ValueError('unexpected trailing bytes')
    return dict(name=name, seed=seed, dataset=dataset, dim=dim, nbase=nbase, nq=nq, nc=nc, threads=threads, truth=truth, methods=methods)

def top(row, k):
    order = sorted(range(len(row)), key=lambda i: (-row[i], i))
    tied = k < len(row) and row[order[k-1]] == row[order[k]]
    return set(order[:k]), tied

def paired(capture, a, b, k=10, reps=10000, seed=20261208):
    if not 1 <= k <= capture['nc'] or not 100 <= reps <= 100000:
        raise ValueError('invalid k or bootstrap repetitions')
    if a == b: raise ValueError('compare distinct methods')
    delta, ra, rb, ties = [], [], [], 0
    for t, x, y in zip(capture['truth'], capture['methods'][a], capture['methods'][b]):
        tt, ta = top(t, k); xx, tb = top(x, k); yy, tc = top(y, k)
        u, v = len(tt & xx)/k, len(tt & yy)/k
        ra.append(u); rb.append(v); delta.append(u-v); ties += bool(ta or tb or tc)
    n = len(delta)
    rng = random.Random(seed)
    means = sorted(sum(delta[rng.randrange(n)] for _ in range(n))/n for _ in range(reps))
    def quant(p):
        x = p*(len(means)-1); i = int(x); j = min(i+1, len(means)-1)
        return means[i]+(means[j]-means[i])*(x-i)
    return dict(method_a=a, method_b=b, k=k, n_queries=n, recall_a=sum(ra)/n, recall_b=sum(rb)/n, delta=sum(delta)/n, ci95=[quant(.025), quant(.975)], bootstrap_reps=reps, bootstrap_seed=seed, boundary_tie_queries=ties, tie_policy='ascending position; not upstream ChaCha', interpretation='exploratory fixed-dataset paired interval; not independent seed uncertainty')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw', type=Path); p.add_argument('a'); p.add_argument('b')
    p.add_argument('--k', type=int, default=10); p.add_argument('--reps', type=int, default=10000)
    p.add_argument('--aggregate', type=Path, required=True)
    args = p.parse_args()
    c = read_capture(args.raw)
    result = paired(c, args.a, args.b, args.k, args.reps)
    ag = json.loads(args.aggregate.read_text())
    ds = ag['datasets'][0]; m = {x['label']:x for x in ds['methods']}
    if ag['meta']['seed'] != c['seed'] or ds['dataset'] != c['dataset'] or ds['n_eval'] != c['nq'] or ds['n_candidates'] != c['nc'] or ds['dim'] != c['dim'] or ds['n_base'] != c['nbase']:
        raise ValueError('aggregate/capture metadata mismatch')
    official = [m[x]['recalls'][str(args.k)] for x in (args.a, args.b)]
    result['official_aggregate_recall'] = official
    result['aggregate_agreement'] = all(abs(x-y) <= 1e-6 for x,y in zip(official,[result['recall_a'],result['recall_b']]))
    result['official_tie_equivalence_established'] = result['boundary_tie_queries'] == 0 and result['aggregate_agreement']
    if not result['official_tie_equivalence_established']:
        result['warning'] = 'Not an exact upstream per-query interval; exact upstream tiebreak implementation needed.'
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
