"""Randomized check of the tie-order switch of ripser-forest.

ripser-forest orders edges of equal length by increasing index unless
--ties decreasing (Ripser's edge order), --ties random (a hash of the index) or --ties
lexicographic (by the smaller and then the larger vertex) is given. The barcode does not depend
on that choice. On random inputs with many ties (small-integer and
two-valued dissimilarities with zero entries, all distances equal, lattices, circles with
duplicated points, rounded samples of the sphere at 64-bit word boundaries) and on generic point
clouds, in homology dimensions 1 to 4 and with or without a threshold, ripser-forest must give the
float32 barcode of upstream Ripser in all four tie orders. Use the assertion build: it also checks
every cell type and every coboundary stream against a brute-force computation.

Usage: python3 -I check_tie_orders.py RIPSER FOREST [cases] [seed]
"""
import os, re, struct, subprocess, sys, tempfile
import numpy as np

ripser, forest = sys.argv[1:3]
cases = int(sys.argv[3]) if len(sys.argv) > 3 else 120
rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 12112026)
tmp = os.path.join(tempfile.mkdtemp(), 'input.bin')
TIES = ['increasing', 'decreasing', 'random', 'lexicographic']


def f32(x):
    return struct.unpack('f', struct.pack('f', float(x)))[0]


def barcode(out):
    bars, d = [], None
    for line in out.splitlines():
        if 'persistence intervals in dim' in line:
            d = int(line.split()[-1][:-1])
        m = re.search(r'\[([^,]+),([^)]*)\)', line)
        if m and d is not None:
            bars.append((d, f32(m[1]), f32(m[2]) if m[2].strip() else float('inf')))
    return sorted(bars)


def euclidean(P):
    return np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))


def instance(i):
    kind = i % 8
    if kind == 0:                                   # generic point cloud
        n = int(rng.integers(5, 60))
        D = euclidean(rng.normal(size=(n, int(rng.integers(2, 5)))))
    elif kind == 1:                                 # small integers
        n = int(rng.integers(5, 40))
        D = rng.integers(1, 4, (n, n)).astype(float)
    elif kind == 2:                                 # two values
        n = int(rng.integers(5, 32))
        D = np.where(rng.random((n, n)) < 0.6, 1.0, 2.0)
    elif kind == 3:                                 # lattice
        a, b = int(rng.integers(2, 9)), int(rng.integers(2, 9))
        P = np.array([(x, y) for x in range(a) for y in range(b)], float)
        D = euclidean(P[rng.permutation(len(P))])
    elif kind == 4:                                 # circle with duplicated points
        n = int(rng.integers(6, 90))
        t = np.sort(rng.integers(0, max(4, n // 2), n)) * 2 * np.pi / max(4, n // 2)
        D = euclidean(np.stack([np.cos(t), np.sin(t)], 1))
    elif kind == 5:                                 # rounded sphere sample, word boundaries
        n = int(rng.choice([63, 64, 65, 66]))
        P = rng.normal(size=(n, 3))
        D = np.round(euclidean(P / np.linalg.norm(P, axis=1, keepdims=True)), 1)
    elif kind == 6:                                 # zero entries
        n = int(rng.integers(5, 30))
        D = rng.integers(0, 3, (n, n)).astype(float)
    else:                                           # all distances equal
        n = int(rng.integers(4, 12))
        D = np.ones((n, n))
    D = np.tril(D, -1)
    D = D + D.T
    n = len(D)
    dim = int(rng.integers(1, 5)) if n <= 30 else int(rng.integers(1, 4)) if n <= 66 else int(rng.integers(1, 3))
    off = D[np.tril_indices(n, -1)]
    threshold = None if rng.random() < 0.3 else float(np.quantile(off, float(rng.choice([0.15, 0.3, 0.5, 0.8, 1.0]))))
    return D.astype('f'), dim, threshold


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    return p.returncode, p.stdout, p.stderr


runs = 0
for i in range(cases):
    D, dim, threshold = instance(i)
    D[np.tril_indices(len(D), -1)].astype('<f4').tofile(tmp)
    t = ['--threshold', repr(threshold)] if threshold is not None else []
    rc, out, err = run([ripser, '--format', 'binary', '--dim', str(dim)] + t + [tmp])
    if rc:
        sys.exit(f'Ripser failed on case {i}: {err[-1500:]}')
    reference = barcode(out)
    for ties in TIES:
        rc, out, err = run([forest, '--ties', ties, '--format', 'binary', '--dim', str(dim)] + t + [tmp])
        if rc or barcode(out) != reference:
            keep = os.path.abspath(f'tie-order-failure-{i}.bin')
            os.replace(tmp, keep)
            sys.exit(f'FAIL case {i}: --ties {ties}, n={len(D)} dim={dim} threshold={threshold} '
                     f'rc={rc}, input kept at {keep}\n{err[-1500:]}')
        runs += 1
print(f'PASS {cases} random inputs, {runs} runs: ripser-forest gives the barcode of upstream Ripser with '
      f'edges of equal length ordered by increasing index, by decreasing index, by hash and '
      f'lexicographically.')
