"""Differential test of ripser-forest-sparse against upstream Ripser.

Random inputs: Euclidean point clouds, small-integer dissimilarities with many ties and zero
entries, two-valued complete graphs, lattices, circles with duplicated points and random
dissimilarities; 5 to 140 vertices; homology dimensions 1 to 4. Each input is given in one of
three ways:

  binary       the lower triangle as float32, with a threshold between the 5th percentile of the
               distances and the enclosing radius (both programs: --format binary)
  sparse       a random part of the pairs as lines "i j length", in random order and with either
               vertex first (both programs: --format sparse, no threshold)
  point-cloud  the points as text, with a threshold (both programs: --format point-cloud); only
               for the Euclidean inputs

Complete float32 barcodes must agree exactly. Use the assertion build of ripser-forest-sparse: it
also checks every cell type, every coboundary stream and every step of a sweep against a
brute-force computation.

Usage: python3 -I check-sparse.py SPARSE_BINARY RIPSER_BINARY [cases] [seed]
Extra arguments for ripser-forest-sparse (for example --sweep 0 or --ties random) can be given
in SPARSE_ARGS, DIM=k fixes the homology dimension, and MODE=binary gives every input as a matrix
(the horizon of runs up to dimension 1 needs one).
"""
from pathlib import Path
import os, re, struct, subprocess, sys, tempfile
import numpy as np

sparse, ripser = sys.argv[1], sys.argv[2]
cases = int(sys.argv[3]) if len(sys.argv) > 3 else 400
rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 29112026)
tmp = Path(tempfile.mkdtemp()) / 'input'
extra = os.environ.get('SPARSE_ARGS', '').split()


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
    """distance matrix, points or None"""
    kind = i % 8
    P = None
    if kind == 0:
        n = int(rng.integers(5, 90))
        P = rng.normal(size=(n, int(rng.integers(2, 5))))
        D = euclidean(P)
    elif kind == 1:
        n = int(rng.integers(5, 60))
        D = rng.integers(1, 4, (n, n)).astype(float)
    elif kind == 2:
        n = int(rng.integers(5, 50))
        D = np.where(rng.random((n, n)) < 0.6, 1.0, 2.0)
    elif kind == 3:
        a, b = int(rng.integers(2, 10)), int(rng.integers(2, 10))
        P = np.array([(x, y) for x in range(a) for y in range(b)], float)
        P = P[rng.permutation(len(P))]
        D = euclidean(P)
    elif kind == 4:
        n = int(rng.integers(6, 140))
        t = np.sort(rng.integers(0, max(4, n // 2), n)) * 2 * np.pi / max(4, n // 2)
        D = euclidean(np.stack([np.cos(t), np.sin(t)], 1))
    elif kind == 5:
        n = int(rng.choice([63, 64, 65, 66, 127, 128, 129]))
        Q = rng.normal(size=(n, 3))
        D = np.round(euclidean(Q / np.linalg.norm(Q, axis=1, keepdims=True)), 1)
    elif kind == 6:
        n = int(rng.integers(5, 40))
        D = rng.integers(0, 3, (n, n)).astype(float)  # zero dissimilarities
    else:
        n = int(rng.integers(5, 120))
        D = 1.0 - rng.random((n, n))
    D = np.tril(D, -1)
    return D + D.T, P


count = {'binary': 0, 'sparse': 0, 'point-cloud': 0}
for i in range(cases):
    D, P = instance(i)
    n = len(D)
    dim = int(rng.integers(1, 5)) if n <= 40 else int(rng.integers(1, 4)) if n <= 90 else int(rng.integers(1, 3))
    dim = int(os.environ.get('DIM', dim))
    off = D[np.tril_indices(n, -1)]
    mode = ['binary', 'sparse', 'point-cloud' if P is not None else 'binary'][int(rng.integers(0, 3))]
    mode = os.environ.get('MODE', mode)
    thr = float(np.quantile(off, float(rng.choice([0.05, 0.15, 0.3, 0.5, 0.8, 1.0]))))
    if mode == 'binary':
        off.astype('<f4').tofile(tmp)
        args = ['--format', 'binary', '--dim', str(dim)] + ([] if rng.random() < 0.25 else ['--threshold', repr(thr)])
    elif mode == 'sparse':
        keep = rng.random(len(off)) < float(rng.choice([0.1, 0.3, 0.6, 1.0]))
        if not keep.any():
            keep[0] = True
        ii, jj = np.tril_indices(n, -1)
        lines = []
        for k in rng.permutation(np.flatnonzero(keep)):
            a, b = (ii[k], jj[k]) if rng.random() < 0.5 else (jj[k], ii[k])
            lines.append(f'{a} {b} {np.float32(off[k])!r}\n'.replace('np.float32(', '').replace(')', ''))
        tmp.write_text(''.join(lines))
        args = ['--format', 'sparse', '--dim', str(dim)]
    else:
        np.savetxt(tmp, P)
        args = ['--format', 'point-cloud', '--dim', str(dim), '--threshold', repr(thr)]
    args.append(str(tmp))
    a = subprocess.run([ripser] + args, capture_output=True, text=True, timeout=600)
    b = subprocess.run([sparse] + extra + args, capture_output=True, text=True, timeout=600)
    if a.returncode or b.returncode or parse(a.stdout) != parse(b.stdout):
        keep = Path(f'sparse-failure-{i}.input')
        tmp.replace(keep)
        sys.exit(f'FAIL case {i}: n={n} {" ".join(args[:-1])} rc={a.returncode}/{b.returncode} '
                 f'input kept at {keep.resolve()}\n{b.stderr[-1500:]}')
    count[mode] += 1
dims = f'dimension {os.environ["DIM"]}' if 'DIM' in os.environ else 'dimensions 1-4'
print(f'PASS {sum(count.values())} random cases ({count["binary"]} binary, {count["sparse"]} sparse, '
      f'{count["point-cloud"]} point clouds; {dims}{", " + " ".join(extra) if extra else ""}): '
      f'barcodes identical to upstream Ripser.')
