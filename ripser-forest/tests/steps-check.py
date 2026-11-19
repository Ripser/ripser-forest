"""Brute-force check of the step-by-step reduction in every dimension, on small inputs.

Usage: python3 -I steps-check.py [SEED] [CASES] [DMAX]      (defaults 1, 200, 3)

The inputs have 5 to 9 points: points in the plane or in space, small integers with many equal
lengths, lattice points in a random order, and random dissimilarities. Order: edges by (length,
larger vertex, smaller vertex); a simplex by (rank of its maximal edge, dimension, colexicographic
order). For an edge e = {a, b} the lens consists of the common neighbours of a and b through
earlier edges, the lens graph has the earlier edges between them, and the simplices of the step of
e are e + W for the cliques W of the lens graph. For a clique V let F(V) be the common neighbours
of the vertices of V in the lens graph that lie below all of them (the whole lens if V is empty).
e + V is lower if F(V) is not empty; its children are e + V + {w} for w in F(V), and the first
child, with w = min F(V), is upper. The other simplices e + V with F(V) empty are critical.

Checked for every dimension d = 1, ..., DMAX, with every critical d-simplex as a column, in
decreasing order, and f the working column (a set of d-simplices):
 (a) at the beginning of every step after the first step of the column,
     phi(W) = f(a + W) + f(b + W) is a cocycle of the clique complex of the lens graph;
 (b) the two rules, applied in the step of e to the cliques V of d - 1 lens vertices in
     colexicographic order,
       1. if the first child of e + V has coefficient 1 in the coboundary of f, add e + V to f,
       2. the first w in F(V) whose child e + V + {w} has coefficient 1 after that gives the
          pivot, or the reduction column of the owner of this child is added and the search goes
          on behind w,
     find the pivots of a reduction of all d-simplices with explicit coboundaries; every simplex
     found by rule 2 is critical, and a step that ends without a pivot leaves no coefficient 1.
Checked for every step and every d = 0, ..., DMAX:
 (c) the number of d-simplices of earlier steps with their pivot in the step, plus the number of
     (d+1)-simplices of the step that are paired with a simplex of a later step or unpaired,
     equals the dimension of the reduced cohomology of the clique complex of the lens graph in
     degree d - 1.

The output counts the reduced cohomology classes of (c), the applications of rule 1, the
collisions of rule 2 and those with an owner born in the same step, and the columns and pivots of
each dimension.
"""
import itertools, random, sys

def rank_f2(rows):
    piv = {}
    r = 0
    for x in rows:
        while x:
            h = x.bit_length() - 1
            if h in piv:
                x ^= piv[h]
            else:
                piv[h] = x; r += 1
                break
    return r

def run(D, n, dmax, tot):
    edges = sorted(((D[i][j], j, i) for i in range(n) for j in range(i + 1, n)))
    rank = {(i, j): r for r, (_, j, i) in enumerate(edges)}
    E = [(i, j) for (_, j, i) in edges]
    rk = lambda u, v: rank[(u, v) if u < v else (v, u)]
    def step(s):
        return max(rk(u, v) for u, v in itertools.combinations(s, 2)) if len(s) > 1 else -1
    def key(s):
        return (step(s), len(s), tuple(reversed(s)))
    simp = {k: list(itertools.combinations(range(n), k + 1)) for k in range(dmax + 3)}
    lens = lambda K: [w for w in range(n) if w not in E[K] and rk(E[K][0], w) < K and rk(E[K][1], w) < K]
    adj = lambda K, u, v: rk(u, v) < K
    def F(K, V, A):
        return [x for x in A if x not in V and all(adj(K, x, v) for v in V) and (not V or x < V[0])]
    def kind(s):
        K = step(s)
        A = lens(K)
        W = sorted(v for v in s if v not in E[K])
        if F(K, W, A):
            return 'lower'
        if W and min(F(K, W[1:], A)) == W[0]:
            return 'upper'
        return 'critical'
    # ---- pairs by a reduction with explicit coboundaries, all simplices of each dimension
    pivot = {}
    for d in range(dmax + 2):
        cob = {s: [t for t in simp[d + 1] if set(s) <= set(t)] for s in simp[d]}
        owner, red = {}, {}
        for s in sorted(simp[d], key=key, reverse=True):
            col = set(cob[s])
            while col:
                p = min(col, key=key)
                if p not in owner:
                    owner[p] = s; red[s] = col; pivot[s] = p
                    break
                col ^= red[owner[p]]
    deaths = set(pivot.values())
    # ---- (c) per step: deaths in dimension d and births in dimension d + 1 against the lens
    for K in range(len(E)):
        A = lens(K)
        cl = {k: [W for W in itertools.combinations(A, k + 1)
                  if all(adj(K, u, v) for u, v in itertools.combinations(W, 2))] for k in range(-1, dmax + 1)}
        bd = {}
        for k in range(0, dmax + 1):
            idx = {W: i for i, W in enumerate(cl[k - 1])}
            bd[k] = rank_f2([sum(1 << idx[W[:i] + W[i + 1:]] for i in range(len(W))) for W in cl[k]])
        for d in range(0, dmax + 1):
            k = d - 1
            betti = len(cl[k]) - (bd[k] if k >= 0 else 0) - bd[k + 1]
            dying = sum(1 for s in simp[d] if step(s) < K and s in pivot and step(pivot[s]) == K)
            born = sum(1 for t in simp[d + 1] if step(t) == K and t not in deaths
                       and (t not in pivot or step(pivot[t]) > K))
            assert betti == dying + born, ('lens', K, d, betti, dying, born)
            tot['lens_classes'] += betti
    # ---- (a), (b): step by step
    for d in range(1, dmax + 1):
        crit = [s for s in sorted(simp[d], key=key, reverse=True) if kind(s) == 'critical']
        own, col = {}, {}
        for s0 in crit:
            f = {s0}
            ff = lambda s: tuple(sorted(s)) in f
            coef = lambda s: sum(ff(s[:i] + s[i + 1:]) for i in range(len(s))) % 2
            found = None
            for K in range(step(s0), len(E)):
                a, b = E[K]
                A = lens(K)
                if K > step(s0):
                    phi = lambda W: ff((a,) + W) ^ ff((b,) + W)
                    for X in itertools.combinations(A, d + 1):
                        if all(adj(K, u, v) for u, v in itertools.combinations(X, 2)):
                            assert not sum(phi(X[:i] + X[i + 1:]) for i in range(d + 1)) % 2, 'phi'
                groups = [V for V in itertools.combinations(A, d - 1)
                          if all(adj(K, u, v) for u, v in itertools.combinations(V, 2))]
                for V in sorted(groups, key=lambda V: tuple(reversed(V))):
                    ch = F(K, V, A)
                    if not ch:
                        continue
                    c = lambda w: coef(tuple(sorted((a, b) + V + (w,))))
                    if c(ch[0]):
                        f ^= {tuple(sorted((a, b) + V))}
                        tot['rule1'] += 1
                    for w in ch:
                        if not c(w):
                            continue
                        t = tuple(sorted((a, b) + V + (w,)))
                        assert kind(t) == 'critical', ('not critical', t, kind(t))
                        if t not in own:
                            found = t
                            break
                        tot['collisions'] += 1
                        tot['owner_in_step'] += step(own[t]) == K
                        f ^= col[own[t]]
                        assert not c(w)
                    if found:
                        break
                if found:
                    break
                assert not any(coef(t) for t in simp[d + 1] if step(t) == K), 'step not finished'
            if found:
                own[found] = s0; col[s0] = set(f)
            assert found == pivot.get(s0), ('pivot differs', s0, found, pivot.get(s0))
            tot[f'columns{d}'] += 1
            tot[f'pivots{d}'] += found is not None

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
cases = int(sys.argv[2]) if len(sys.argv) > 2 else 200
dmax = int(sys.argv[3]) if len(sys.argv) > 3 else 3
random.seed(seed)
tot = dict(cases=0, lens_classes=0, rule1=0, collisions=0, owner_in_step=0)
for d in range(1, dmax + 1):
    tot[f'columns{d}'] = tot[f'pivots{d}'] = 0
for case in range(cases):
    n = random.randint(5, 9)
    what = case % 4
    D = [[0] * n for _ in range(n)]
    if what == 0:      # points in the plane or in space
        P = [[random.random() for _ in range(random.choice([2, 3]))] for _ in range(n)]
        D = [[sum((p - q) ** 2 for p, q in zip(P[i], P[j])) ** .5 for j in range(n)] for i in range(n)]
    elif what == 1:    # small integers: many equal lengths
        for i in range(n):
            for j in range(i + 1, n):
                D[i][j] = D[j][i] = random.randint(1, 3)
    elif what == 2:    # lattice points in a random order
        pts = random.sample([(x, y) for x in range(4) for y in range(4)], n)
        D = [[((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) for q in pts] for p in pts]
    else:              # random dissimilarities
        for i in range(n):
            for j in range(i + 1, n):
                D[i][j] = D[j][i] = random.random()
    run(D, n, dmax, tot)
    tot['cases'] += 1
print('PASS', tot)
