#!/usr/bin/env bash
# Build ripser-forest-sparse with the flags used for all benchmarked programs, an assertion
# build that checks every cell type, every coboundary stream and every step of a sweep against
# brute force (small inputs only), and a build that counts operations and prints phase times.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
cxx="${CXX:-g++}"
"$cxx" -std=c++11 -ffp-contract=off -O3 -DNDEBUG ripser-forest-sparse.cpp -o build/ripser-forest-sparse
"$cxx" -std=c++11 -ffp-contract=off -O2 ripser-forest-sparse.cpp -o build/ripser-forest-sparse-assert
"$cxx" -std=c++11 -ffp-contract=off -O3 -DNDEBUG -DCOUNT_WORK -DPHASE_TIMES ripser-forest-sparse.cpp -o build/ripser-forest-sparse-count
