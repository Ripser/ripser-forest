"""Randomized check of ripser-forest-parallel against ripser-forest.

The two programs must write the same output, byte for byte, whatever the number of threads and
however the work is scheduled: the pairs do not depend on the schedule, and the parallel program
writes them in the order of the columns.

Part 1 runs a stress build on small random inputs with many ties (the inputs of check_sweep.py:
small-integer and two-valued dissimilarities with zero entries, all distances equal, lattices,
circles with duplicated points, rounded samples of the sphere, generic point clouds, a circle
whose class has no death next to many longer edges, and, for long or often colliding columns of
dimension 2, points near a sphere, random dissimilarities and rounded points near the vertices
of an octahedron), in homology dimensions 1 to 4, with or without a threshold, in the four tie
orders and with different horizons. The stress build has assertions (every cell type and every
coboundary stream is compared with a brute-force computation, and so are the steps of the
sweeps and every reduction column of dimensions 1 and 2), hands out columns one or two at a
time and edges three at a time, and uses windows for every column, so that take-overs of
pivots, windows, and columns set aside at the horizon occur on small inputs. Each input is run
with one thread (sequential program), with the parallel reduction on one thread, and with 2, 3,
5 and 8 threads, with windows always, never, or when threads are idle. The sweeps of dimensions
1 and 2 take over at once (--sweep 0), after 2 or 5 streams, at the default, or never; the
setting changes from run to run, so that every way of running meets every setting.

Part 2 runs the optimized build on larger point clouds with 1, 2, 4 and 8 threads.

Usage: python3 -I check_parallel.py FOREST PARALLEL PARALLEL_STRESS [cases] [seed]
"""
import os, subprocess, sys, tempfile
import numpy as np

forest, parallel, stress = sys.argv[1:4]
cases = int(sys.argv[4]) if len(sys.argv) > 4 else 160
rng = np.random.default_rng(int(sys.argv[5]) if len(sys.argv) > 5 else 18112026)
tmp = os.path.join(tempfile.mkdtemp(), 'input.bin')
TIES = ['increasing', 'decreasing', 'random', 'lexicographic']


def euclidean(P):
    return np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))


def instance(i):
    kind = i % 12
    fixed = None
    dim2 = False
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
    elif kind == 7:                                 # all distances equal
        n = int(rng.integers(4, 12))
        D = np.ones((n, n))
    elif kind == 9:                                 # points near a sphere: a class of dimension 2 that lives long
        n = int(rng.integers(14, 70))
        P = rng.normal(size=(n, 3))
        P = P / np.linalg.norm(P, axis=1, keepdims=True) + float(rng.choice([0, 0.03, 0.1])) * rng.normal(size=(n, 3))
        D = euclidean(P)
        if rng.random() < 0.4:
            D = np.round(D, 1)
        dim2 = True
    elif kind == 10:                                # random dissimilarities: many pivots owned by other columns
        n = int(rng.integers(10, 36))
        D = rng.random((n, n))
        dim2 = True
    elif kind == 11:                                # rounded points near the vertices of an octahedron
        n = int(rng.integers(8, 48))
        V = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], float)
        P = V[rng.integers(0, 6, n)] + np.round(0.25 * rng.normal(size=(n, 3)), 1)
        D = euclidean(P)
        dim2 = True
    else:                                           # a circle without death next to longer edges
        # k points on the unit circle with the chords of up to J steps, which do not fill it. A
        # hub is joined by short edges to one of them and to u further points, and these u points
        # are joined to each other by edges longer than the chords, at least as many as all other
        # edges. Every long edge has the hub as a common earlier neighbour, so the horizon stops
        # between the chords and the last long edge: there the class of the circle has no edges
        # beyond the horizon, but other vertices have.
        k, J = int(rng.integers(10, 21)), int(rng.integers(2, 4))
        u = 3
        while u * (u - 1) // 2 < k * J + u + 1:
            u += 1
        u += int(rng.integers(0, 4))
        t = 2 * np.pi * np.arange(k) / k
        side, chord, longer = 2 * np.sin(np.pi / k), 2 * np.sin(np.pi * J / k), 2 * np.sin(np.pi * (J + 1) / k)
        D = np.full((k + 1 + u, k + 1 + u), 10.0)
        D[:k, :k] = euclidean(np.stack([np.cos(t), np.sin(t)], 1))
        D[k, 0] = D[0, k] = 0.6 * side
        D[k, k + 1:] = D[k + 1:, k] = side * rng.uniform(0.3, 0.5, u)
        D[k + 1:, k + 1:] = chord + (longer - chord) * rng.uniform(0.1, 0.9, (u, u))
        order = rng.permutation(k + 1 + u)
        D = D[np.ix_(order, order)]
        fixed = float(chord + 0.95 * (longer - chord))
    D = np.tril(D, -1)
    D = D + D.T
    n = len(D)
    dim = int(rng.integers(1, 5)) if n <= 30 else int(rng.integers(1, 4)) if n <= 66 else int(rng.integers(1, 3))
    off = D[np.tril_indices(n, -1)]
    threshold = None if rng.random() < 0.3 else float(np.quantile(off, float(rng.choice([0.15, 0.3, 0.5, 0.8, 1.0]))))
    if fixed is not None:
        dim, threshold = min(dim, 2), fixed
    if dim2:
        dim = 2 if n > 30 or rng.random() < 0.7 else 3
        if rng.random() < 0.5:
            threshold = None
    return D.astype('f'), dim, threshold


def write(D):
    D[np.tril_indices(len(D), -1)].astype('<f4').tofile(tmp)


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, timeout=1200)
    return p.returncode, p.stdout, p.stderr.decode(errors='replace')


def compare(i, what, args, runs_of, sweeps):
    rc, reference, err = run([forest] + args + [tmp])
    if rc:
        sys.exit(f'ripser-forest failed on {what} {i}: {err[-1500:]}')
    for j, (binary, options) in enumerate(runs_of):
        options = options + sweeps[(i + j) % len(sweeps)]
        rc, out, err = run([binary] + options + args + [tmp])
        if rc or out != reference:
            keep = os.path.abspath(f'parallel-failure-{what}-{i}.bin')
            os.replace(tmp, keep)
            sys.exit(f'FAIL {what} {i}: {os.path.basename(binary)} {" ".join(options + args)} rc={rc}, '
                     f'input kept at {keep}\n{err[-1500:]}')
    return len(runs_of)


runs = 0
for i in range(cases):
    D, dim, threshold = instance(i)
    write(D)
    args = ['--format', 'binary', '--dim', str(dim), '--ties', TIES[(i // 8) % 4]]
    if threshold is not None:
        args += ['--threshold', repr(threshold)]
    # the horizon only matters in dimension 1; a small one moves several times
    horizon = [[], ['--horizon', '0'], ['--horizon', '0.01']][i % 3]
    windows = ['auto', 'always', 'never']
    runs += compare(i, 'case', args, [
        (stress, ['--threads', '1'] + horizon),
        (stress, ['--parallel-path'] + horizon),
        (stress, ['--parallel-path', '--windows', 'always'] + horizon),
        (stress, ['--threads', '2', '--windows', windows[i % 3]] + horizon),
        (stress, ['--threads', '3', '--windows', windows[(i + 1) % 3]] + horizon),
        (stress, ['--threads', '5', '--windows', windows[(i + 2) % 3]] + horizon),
        (stress, ['--threads', '8'] + horizon)],
        [[], ['--sweep', '0'], ['--sweep', '2'], ['--sweep', '5'], ['--sweep', 'never']])

large = 0
for i in range(max(1, cases // 20)):
    kind = i % 6
    if kind == 0 or kind == 4:                      # points near a sphere: one long class in dimension 2 (4: up to the enclosing radius)
        P = rng.normal(size=(int(rng.integers(100, 180) if kind == 0 else rng.integers(70, 120)), 3))
        D, dim = euclidean(P / np.linalg.norm(P, axis=1, keepdims=True) + 0.05 * rng.normal(size=P.shape)), 2
    elif kind == 5:                                 # random dissimilarities in dimension 2
        n = int(rng.integers(50, 90))
        D, dim = rng.random((n, n)), 2
    elif kind == 1:                                 # uniform points in the square: dimension 1 with the horizon
        D, dim = euclidean(rng.random((int(rng.integers(300, 600)), 2))), 1
    elif kind == 2:                                 # points near a circle, in dimension 2
        t = rng.random(int(rng.integers(150, 300))) * 2 * np.pi
        D, dim = euclidean(np.stack([np.cos(t), np.sin(t)], 1) + 0.1 * rng.normal(size=(len(t), 2))), 2
    else:                                           # random dissimilarities: many collisions
        n = int(rng.integers(100, 180))
        D, dim = rng.random((n, n)), 1
    D = np.tril(D, -1)
    D = (D + D.T).astype('f')
    write(D)
    args = ['--format', 'binary', '--dim', str(dim)]
    if kind == 0 or kind == 2:
        args += ['--threshold', repr(float(np.quantile(D[np.tril_indices(len(D), -1)], 0.5)))]
    runs += compare(i, 'large', args, [(parallel, ['--threads', '1']), (parallel, ['--parallel-path']),
                                         (parallel, ['--threads', '2']), (parallel, ['--threads', '4']),
                                         (parallel, ['--threads', '8', '--windows', 'always'])],
                    [[], ['--sweep', '0'], ['--sweep', '8'], ['--sweep', 'never']])
    large += 1

print(f'PASS {cases} small and {large} larger random inputs, {runs} runs: ripser-forest-parallel writes the output '
      f'of ripser-forest with 1 to 8 threads, with and without windows and sweeps, and with the horizon moved in '
      f'stages.')
