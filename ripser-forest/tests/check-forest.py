"""Differential test of ripser-forest against upstream Ripser.

Random inputs: Euclidean point clouds, small-integer dissimilarities with many
ties and zero entries, two-valued complete graphs, lattices and circles with
duplicated points; 5-140 vertices including 64-bit word boundaries; homology
dimensions 1-4; thresholds from the 15th percentile to the enclosing radius.
Complete float32 barcodes must agree exactly. Use the assertion build of
ripser-forest: it also checks every cell type and every coboundary stream
against a brute-force computation.

Usage: python check-forest.py FOREST_BINARY RIPSER_BINARY [cases] [seed]
Extra arguments for ripser-forest (e.g. --horizon 0.01) can be given in FOREST_ARGS,
DIM=k fixes the homology dimension, and KIND=semimetric draws every case as a
random semimetric (independent dissimilarities, uniform on (0, 1], float32).
"""
from pathlib import Path
import os, re, struct, subprocess, sys, tempfile
import numpy as np

forest, ripser = sys.argv[1], sys.argv[2]
cases = int(sys.argv[3]) if len(sys.argv) > 3 else 400
rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 30102026)
tmp = Path(tempfile.mkdtemp()) / 'input.bin'


def f32(s):
    return struct.unpack('f', struct.pack('f', float(s)))[0]


def parse(out):
    result, d = [], None
    for line in out.splitlines():
        if 'persistence intervals in dim' in line:
            d = int(line.split()[-1][:-1])
        m = re.search(r'\[([^,]+),([^)]*)\)', line)
        if m and d is not None:
            result.append((d, f32(m[1]), f32(m[2]) if m[2].strip() else float('inf')))
    return sorted(result)


def euclidean(P):
    return np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))


def instance(i):
    kind = i % 7
    if os.environ.get('KIND') == 'semimetric':
        n = int(rng.integers(5, 140))
        D = 1.0 - rng.random((n, n))
        kind = -1
    elif kind == 0:
        n = int(rng.integers(5, 90))
        D = euclidean(rng.normal(size=(n, int(rng.integers(2, 5)))))
    elif kind == 1:
        n = int(rng.integers(5, 60))
        D = rng.integers(1, 4, (n, n)).astype(float)
    elif kind == 2:
        n = int(rng.integers(5, 50))
        D = np.where(rng.random((n, n)) < 0.6, 1.0, 2.0)
    elif kind == 3:
        a, b = int(rng.integers(2, 10)), int(rng.integers(2, 10))
        P = np.array([(x, y) for x in range(a) for y in range(b)], float)
        D = euclidean(P[rng.permutation(len(P))])
    elif kind == 4:
        n = int(rng.integers(6, 140))
        t = np.sort(rng.integers(0, max(4, n // 2), n)) * 2 * np.pi / max(4, n // 2)
        D = euclidean(np.stack([np.cos(t), np.sin(t)], 1))
    elif kind == 5:
        n = int(rng.choice([63, 64, 65, 66, 127, 128, 129]))
        P = rng.normal(size=(n, 3))
        D = np.round(euclidean(P / np.linalg.norm(P, axis=1, keepdims=True)), 1)
    else:
        n = int(rng.integers(5, 40))
        D = rng.integers(0, 3, (n, n)).astype(float)  # zero dissimilarities
    D = np.tril(D, -1)
    D = D + D.T
    n = len(D)
    dim = int(rng.integers(1, 5)) if n <= 40 else int(rng.integers(1, 4)) if n <= 90 else int(rng.integers(1, 3))
    dim = int(os.environ.get('DIM', dim))
    off = D[np.tril_indices(n, -1)]
    thr = None if rng.random() < 0.3 else float(np.quantile(off, float(rng.choice([0.15, 0.3, 0.5, 0.8, 1.0]))))
    return D.astype('f'), dim, thr


count = 0
for i in range(cases):
    D, dim, thr = instance(i)
    D[np.tril_indices(len(D), -1)].astype('<f4').tofile(tmp)
    args = ['--format', 'binary', '--dim', str(dim)] + (['--threshold', repr(thr)] if thr is not None else []) + [str(tmp)]
    a = subprocess.run([ripser] + args, capture_output=True, text=True, timeout=600)
    b = subprocess.run([forest] + os.environ.get('FOREST_ARGS', '').split() + args, capture_output=True, text=True, timeout=600)
    if a.returncode or b.returncode or parse(a.stdout) != parse(b.stdout):
        keep = Path(f'forest-failure-{i}.bin')
        tmp.replace(keep)
        sys.exit(f'FAIL case {i}: n={len(D)} dim={dim} threshold={thr} rc={a.returncode}/{b.returncode} '
                 f'input kept at {keep.resolve()}\n{b.stderr[-1500:]}')
    count += 1
kinds = ('random semimetrics' if os.environ.get('KIND') == 'semimetric' else
         'point clouds, ties, zero entries, lattices, duplicated points, word boundaries')
dims = f'dimension {os.environ["DIM"]}' if 'DIM' in os.environ else 'dimensions 1-4'
extra = f', ripser-forest {os.environ["FOREST_ARGS"]}' if os.environ.get('FOREST_ARGS') else ''
print(f'PASS {count} random cases: ripser-forest barcodes identical to upstream Ripser ({kinds}, {dims}{extra}).')
