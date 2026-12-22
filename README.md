# ripser-forest

Vietoris–Rips persistence barcodes with coefficients in F2, by Ripser's cohomology algorithm
restricted to the simplices that are not in an apparent pair.

Simplices are ordered by their maximal edge first. Within the simplices of one maximal edge, each
simplex is obtained from its maximal facet by adding a vertex, which arranges them in a forest. The
apparent pairs are the pairs of a simplex and its first child, so a traversal of the forest finds
the columns that are left to reduce without testing single simplices. Coboundaries are generated
lazily in filtration order, and long columns of dimensions 1 and 2 are reduced step by step on rows
of bits. The comments at the beginning of each source file describe the algorithm.

| Program | Input | |
|---|---|---|
| `ripser-forest` | distance matrix | the basic program |
| `ripser-forest-sparse` | distance matrix, list of edges, point cloud | neighbor lists in place of matrices, so that memory follows the number of edges up to the threshold; matrices are added on dense graphs |
| `ripser-forest-parallel` | distance matrix | `ripser-forest` with threads; the output is the same for every number of threads |

Each program is a single C++11 file without dependencies.

## Usage

```sh
make
build/ripser-forest --dim 2 distances.bin
build/ripser-forest-sparse --format point-cloud --dim 2 --threshold 0.15 points.txt
build/ripser-forest-parallel --threads 4 --dim 2 distances.bin
```

| Option | Meaning |
|---|---|
| `--dim K` | compute homology up to dimension K (default 1) |
| `--threshold T` | use the edges of length at most T (default: the enclosing radius) |
| `--format F` | `binary` (default); `ripser-forest-sparse` also reads `lower-distance`, `sparse` and `point-cloud`, as Ripser does |
| `--threads N` | number of threads (`ripser-forest-parallel`) |

The format `binary` is the lower triangle of the distance matrix, row by row, as 32-bit floats. The
barcode is written as by Ripser. The remaining options (`--ties`, `--sweep`, `--horizon`,
`--bit-rows`, `--rank-matrix`) change how the barcode is computed, but not the barcode; they serve
tests and measurements.

The programs run on x86 and ARM processors. They scan rows of the distance ranks with the
vector instructions SSE2 (x86) or NEON (64-bit ARM); on other processors, or when compiled with
`-DNO_SIMD`, they use plain loops instead.

## Tests and benchmarks

`make test` takes about two minutes and compares the programs with upstream Ripser and with each
other on random inputs, using builds with assertions that check the intermediate results by brute
force. The beginning of the `Makefile` lists the longer tests and the benchmarks.

## License

MIT, see [LICENSE](LICENSE).
