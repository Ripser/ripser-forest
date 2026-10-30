#!/usr/bin/env bash
# Build ripser-forest (release and assertion-enabled) with the flags used for all benchmarked programs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
cxx="${CXX:-g++}"
"$cxx" -std=c++11 -O3 -DNDEBUG ripser-forest.cpp -o build/ripser-forest
"$cxx" -std=c++11 -O2 ripser-forest.cpp -o build/ripser-forest-assert
"$cxx" -std=c++11 -O2 -DCOUNT_WORK ripser-forest.cpp -o build/ripser-forest-count
