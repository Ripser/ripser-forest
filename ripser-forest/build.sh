#!/usr/bin/env bash
# Build ripser-forest with the flags used for all benchmarked programs, an assertion build that
# checks every cell type and every coboundary stream against brute force (small inputs only),
# and a build that counts operations (the counts do not depend on the assertions).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
cxx="${CXX:-g++}"
"$cxx" -std=c++11 -O3 -DNDEBUG ripser-forest.cpp -o build/ripser-forest
"$cxx" -std=c++11 -O2 ripser-forest.cpp -o build/ripser-forest-assert
"$cxx" -std=c++11 -O2 -DNDEBUG -DCOUNT_WORK ripser-forest.cpp -o build/ripser-forest-count
