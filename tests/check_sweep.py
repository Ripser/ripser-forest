"""Randomized check of the reduction step by step (the sweeps of ripser-forest, dimensions 1 and 2).

A sweep continues the reduction of the same column, so ripser-forest must write the same output,
byte for byte, wherever its sweeps take over, and in particular the output of --sweep never,
which keeps the coboundary streams. The first nine kinds of input are those of check_parallel.py:
small random inputs with many ties (small-integer and two-valued dissimilarities with zero
entries, all distances equal, lattices, circles with duplicated points, rounded samples of the
sphere, generic point clouds, and a circle whose class has no death next to many longer edges,
so that a sweep reaches a horizon beyond which its column has no edges). Three more kinds have
classes of dimension 2 that live long or columns of dimension 2 that collide often: points near
a sphere, random dissimilarities, and points with rounded coordinates near the vertices of an
octahedron. The inputs are run in homology dimensions 1 to 4, with or without a threshold, in the
four tie orders and with three settings of the horizon; a few larger inputs follow. The small
inputs run in the assertion build, which checks by brute force
- in every step of a sweep of dimension 1, whether some triangle of the step has coefficient 1
  in the coboundary of the working column,
- after every step of a sweep of dimension 2 in which the working column has a triangle at a
  vertex of the edge, that every tetrahedron of the step has coefficient 0 (on inputs with at
  most 24 points after every step, and for all steps before the first one of the sweep),
- that every triangle or tetrahedron that a sweep finds with coefficient 1 is critical, and that
  every reduction by an apparent cofacet in a sweep of dimension 2 adds a lower triangle whose
  first child is the tetrahedron with coefficient 1,
- every reduction column of dimensions 1 and 2, found by a sweep or not: its coboundary must be 0
  on every cofacet before its pivot and 1 on the pivot.
Each input is run with the sweep taking over at once (--sweep 0), after 2, 5, 16 and 64 streams,
at the default, and never.

Usage: python3 -I check_sweep.py FOREST FOREST_ASSERT [cases] [seed]
With SWEEP_COUNT set to a build with -DCOUNT_WORK, the counters of the sweeps at --sweep 0 are
summed over the inputs and printed: sweeps2, sweep2_rows, sweep2_rule1, sweep2_collisions and
sweep2_pivots are the sweeps of dimension 2, the rows of coefficients they compute, their
reductions by an apparent cofacet, their additions of reduction columns and their pivots.
"""
import json, os, re, subprocess, sys, tempfile
import numpy as np

forest, forest_assert = sys.argv[1:3]
cases = int(sys.argv[3]) if len(sys.argv) > 3 else 160
rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 18112026)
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


counting = os.environ.get('SWEEP_COUNT')       # a build with -DCOUNT_WORK: sum its counters at --sweep 0
totals, with_rows = {}, 0


def compare(i, what, args, binary, settings):
    global with_rows
    rc, reference, err = run([forest, '--sweep', 'never'] + args + [tmp])
    if rc:
        sys.exit(f'ripser-forest --sweep never failed on {what} {i}: {err[-1500:]}')
    if counting:
        work = json.loads(re.search(r'^WORK (\{.*\})$', run([counting, '--sweep', '0'] + args + [tmp])[2], re.M)[1])
        for k, v in work.items():
            if k.startswith('sweep'):
                totals[k] = totals.get(k, 0) + v
        with_rows += work['sweeps2'] > 0
    for after in settings:
        option = ['--sweep', after] if after else []          # '': the default
        rc, out, err = run([binary] + option + args + [tmp])
        if rc or out != reference:
            keep = os.path.abspath(f'sweep-failure-{what}-{i}.bin')
            os.replace(tmp, keep)
            sys.exit(f'FAIL {what} {i}: {os.path.basename(binary)} {" ".join(option + args)} rc={rc}, '
                     f'input kept at {keep}\n{err[-1500:]}')
    return len(settings)


runs = 0
for i in range(cases):
    D, dim, threshold = instance(i)
    write(D)
    args = ['--format', 'binary', '--dim', str(dim), '--ties', TIES[(i // 8) % 4]]
    if threshold is not None:
        args += ['--threshold', repr(threshold)]
    args += [[], ['--horizon', '0'], ['--horizon', '0.01']][i % 3]
    runs += compare(i, 'case', args, forest_assert, ['0', '2', '5', '16', '64', '', 'never'])

large = 0
for i in range(max(1, cases // 20)):
    kind = i % 6
    if kind == 0 or kind == 4:                      # points near a sphere (4: up to the enclosing radius)
        P = rng.normal(size=(int(rng.integers(100, 180) if kind == 0 else rng.integers(70, 120)), 3))
        D, dim = euclidean(P / np.linalg.norm(P, axis=1, keepdims=True) + 0.05 * rng.normal(size=P.shape)), 2
    elif kind == 5:                                 # random dissimilarities in dimension 2
        n = int(rng.integers(50, 90))
        D, dim = rng.random((n, n)), 2
    elif kind == 1:                                 # uniform points in the square
        D, dim = euclidean(rng.random((int(rng.integers(300, 600)), 2))), 1
    elif kind == 2:                                 # points near a circle: one class that lives long
        t = rng.random(int(rng.integers(150, 300))) * 2 * np.pi
        D, dim = euclidean(np.stack([np.cos(t), np.sin(t)], 1) + 0.1 * rng.normal(size=(len(t), 2))), 1
    else:                                           # random dissimilarities: many pivots owned by other columns
        n = int(rng.integers(100, 180))
        D, dim = rng.random((n, n)), 1
    D = np.tril(D, -1)
    D = (D + D.T).astype('f')
    write(D)
    args = ['--format', 'binary', '--dim', str(dim)]
    if kind == 0:
        args += ['--threshold', repr(float(np.quantile(D[np.tril_indices(len(D), -1)], 0.5)))]
    runs += compare(i, 'large', args, forest, ['0', '8', '', '1024'])
    large += 1

print(f'PASS {cases} small and {large} larger random inputs, {runs} runs: ripser-forest writes the output of '
      f'--sweep never wherever its sweeps take over.')
if counting:
    print(f'counters at --sweep 0, summed over the inputs: {totals}; inputs with sweeps of dimension 2: {with_rows}')
