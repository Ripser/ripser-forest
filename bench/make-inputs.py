"""Write the inputs of the benchmarks.

Distance matrices (NAME.bin: the lower triangle, row by row, float32), from the files in examples/
or from formulas; Euclidean distances are computed in float64 and stored as float32:

  sphere192      192 points of the sphere (examples/sphere_3_192.lower_distance_matrix)
  o3_1024        1024 points of the orthogonal group O(3) in R^9; also o3_4096 and o3_8192
  cyclooctane    6040 conformations of cyclo-octane in R^24
  rp2_600        600 points of the projective plane
  circle600      600 equally spaced points of the unit circle
  grid32         the 32 x 32 unit lattice, vertex 32 * i + j at (i, j)
  semimetric320  independent dissimilarities, uniform on (0, 1], from SplitMix64 with seed 320

Point clouds (NAME.txt: one point per line, as --format point-cloud reads them):

  clifford_torus_50000   50,000 points of the Clifford torus in R^4, downloaded from
                         github.com/Ripser/ripser-benchmark (commit 9888457)
  clifford_torus_200000  200,000 points of the same torus, with independent uniform angles from
                         numpy's default_rng(200000), written with 7 decimal places

A file is accepted only if its SHA-256 is the one recorded in bench/inputs.json.

Usage: python3 -I bench/make-inputs.py OUTPUT_DIR WORKLOADS.json     (the inputs of these workloads)
"""
import hashlib, io, json, sys, urllib.request
from pathlib import Path
import numpy as np

repo = Path(__file__).resolve().parents[1]
expected = json.loads((repo / 'bench/inputs.json').read_text())
URL = ('https://raw.githubusercontent.com/Ripser/ripser-benchmark/'
       '988845713241b962338f95363b85968e0475c2c2/clifford_torus_50000.points.txt')


def euclidean(P):
    P = np.asarray(P, np.float64)
    rows = []
    for i in range(1, len(P)):
        G = P[:i] - P[i]
        rows.append(np.sqrt((G * G).sum(-1)).astype('<f4'))
    return np.concatenate(rows).tobytes()


def points(path, delimiter=None):
    return euclidean(np.loadtxt(repo / 'examples' / path, delimiter=delimiter, dtype=np.float64))


def lower_matrix(path):
    tokens = (repo / 'examples' / path).read_text().replace(',', ' ').split()
    return np.array([np.float32(float(t)) for t in tokens], '<f4').tobytes()


def circle(n):
    t = 2 * np.pi * np.arange(n) / n
    return euclidean(np.stack([np.cos(t), np.sin(t)], 1))


def semimetric(n):
    count = n * (n - 1) // 2
    k = np.arange(1, count + 1, dtype=np.uint64)
    with np.errstate(over='ignore'):
        x = np.uint64(n) + k * np.uint64(0x9E3779B97F4A7C15)
        z = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    u = (z >> np.uint64(11)).astype(np.float64) * 2.0 ** -53
    return (1.0 - u).astype('<f4').tobytes()


def download():
    with urllib.request.urlopen(URL, timeout=120) as response:
        return response.read()


def torus(n):
    a = np.random.default_rng(n).random((n, 2)) * 2 * np.pi
    text = io.StringIO()
    np.savetxt(text, np.stack([np.cos(a[:, 0]), np.sin(a[:, 0]), np.cos(a[:, 1]), np.sin(a[:, 1])], 1), fmt='%.7f')
    return text.getvalue().encode()


INPUTS = {
    'sphere192.bin': lambda: lower_matrix('sphere_3_192.lower_distance_matrix'),
    'o3_1024.bin': lambda: points('o3_1024.txt'),
    'o3_4096.bin': lambda: points('o3_4096.txt'),
    'o3_8192.bin': lambda: points('o3_8192.txt'),
    'cyclooctane.bin': lambda: points('pointsCycloOctane.csv', ','),
    'rp2_600.bin': lambda: lower_matrix('rp2_600.lower_distance_matrix.csv'),
    'circle600.bin': lambda: circle(600),
    'grid32.bin': lambda: euclidean([(i, j) for i in range(32) for j in range(32)]),
    'semimetric320.bin': lambda: semimetric(320),
    'clifford_torus_50000.txt': download,
    'clifford_torus_200000.txt': lambda: torus(200000),
}

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
workloads = json.loads(Path(sys.argv[2]).read_text())
for name in dict.fromkeys(w[0] + ('.txt' if len(w) > 3 else '.bin') for w in workloads):
    target = out / name
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == expected[name]:
        continue
    data = INPUTS[name]()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected[name]:
        sys.exit(f'{name}: SHA-256 {digest} differs from bench/inputs.json')
    target.write_bytes(data)
    print(f'{name}: {len(data)} bytes written')
