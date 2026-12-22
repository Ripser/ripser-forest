# make              the three programs, in build/
# make test         randomized checks against upstream Ripser and between the programs
# make test-sparse  more checks of ripser-forest-sparse (about 30 minutes)
# make test-tsan    ripser-forest-parallel under ThreadSanitizer
# make bench-dense  ripser-forest-sparse against ripser-forest on distance matrices without a
#                   threshold (about 3 minutes)
# make bench-sparse ripser-forest-sparse against upstream Ripser and ripser-forest on inputs with a
#                   threshold, up to 200,000 points (about 40 minutes, most of it upstream Ripser)
# make bench-simd   ripser-forest and ripser-forest-sparse against their builds without vector
#                   instructions, on the inputs of bench-dense (about 6 minutes)
# make bench-threads  ripser-forest-parallel with BENCH_THREADS threads against ripser-forest
# The tests and benchmarks need Python 3 with numpy, and download upstream Ripser. The results of a
# benchmark are written to bench/results/<time>-<host>.

ifeq ($(origin CXX),default)
CXX = c++
endif
ifeq ($(origin CC),default)
CC = cc
endif
# Without fused multiply-add, the distances of a point cloud are the same on every processor and in
# every build (as on x86); with it, their last digits depend on the optimizer.
NO_FMA = -ffp-contract=off
CXXFLAGS = -std=c++11 -Wall -O3 -DNDEBUG $(NO_FMA)
ASSERT_FLAGS = -std=c++11 -Wall -O2 $(NO_FMA)

FOREST = ripser-forest/ripser-forest.cpp
PARALLEL = ripser-forest-parallel/ripser-forest-parallel.cpp
SPARSE = ripser-forest-sparse/ripser-forest-sparse.cpp

all: build/ripser-forest build/ripser-forest-parallel build/ripser-forest-sparse

build/ripser-forest: $(FOREST) | build
	$(CXX) $(CXXFLAGS) $< -o $@
build/ripser-forest-parallel: $(PARALLEL) | build
	$(CXX) $(CXXFLAGS) -pthread $< -o $@
build/ripser-forest-sparse: $(SPARSE) | build
	$(CXX) $(CXXFLAGS) $< -o $@
build build/test bench/bin:
	mkdir -p $@

# upstream Ripser at a fixed commit, the reference of the tests and benchmarks
build/upstream/ripser.cpp: tests/fetch-ripser.py
	python3 -I tests/fetch-ripser.py build/upstream


# Tests. The assertion builds check every cell type, every coboundary stream and every step of a
# sweep against brute force.
T = build/test
$(T)/ripser: build/upstream/ripser.cpp tests/precision.hpp | $(T)
	$(CXX) $(CXXFLAGS) -include tests/precision.hpp $< -o $@
$(T)/ripser-forest-assert: $(FOREST) | $(T)
	$(CXX) $(ASSERT_FLAGS) $< -o $@
$(T)/ripser-forest-count: $(FOREST) | $(T)
	$(CXX) $(CXXFLAGS) -DCOUNT_WORK $< -o $@
$(T)/ripser-forest-sparse-assert: $(SPARSE) | $(T)
	$(CXX) $(ASSERT_FLAGS) $< -o $@
# windows, take-overs of pivots and columns set aside at the horizon on small inputs
STRESS = -pthread -DWIN_HEAVY=0 -DWIN_MIN=1 -DCOL_CHUNK=2 -DFWD_CHUNK=3
$(T)/ripser-forest-parallel-stress: $(PARALLEL) | $(T)
	$(CXX) $(ASSERT_FLAGS) $(STRESS) $< -o $@
$(T)/ripser-forest-parallel-tsan: $(PARALLEL) | $(T)
	$(CXX) -std=c++11 -Wall -O1 -g -fsanitize=thread -DNDEBUG $(STRESS) $< -o $@

# ripser-forest-sparse with lists only (small inputs have bit rows by its rules), and with bit rows
# and the rank matrix; SPARSE_FAST is the build without assertions, whose streams skip some
# vertices inside a vector comparison where the assertion build looks at each of them
LISTS = --bit-rows never --rank-matrix never
DENSE = --bit-rows always --rank-matrix always
SPARSE_CHECK = python3 -I ripser-forest-sparse/tests/check-sparse.py $(T)/ripser-forest-sparse-assert $(T)/ripser
SPARSE_FAST = python3 -I ripser-forest-sparse/tests/check-sparse.py build/ripser-forest-sparse $(T)/ripser

test: all $(addprefix $(T)/,ripser ripser-forest-assert ripser-forest-count ripser-forest-parallel-stress ripser-forest-sparse-assert)
	python3 -I ripser-forest/tests/check-forest.py $(T)/ripser-forest-assert $(T)/ripser 300 1
	python3 -I ripser-forest/tests/steps-check.py 1 200 3
	python3 -I tests/check_tie_orders.py $(T)/ripser $(T)/ripser-forest-assert 400 1
	SWEEP_COUNT=$(T)/ripser-forest-count python3 -I tests/check_sweep.py build/ripser-forest $(T)/ripser-forest-assert 800 1
	python3 -I tests/check_parallel.py build/ripser-forest build/ripser-forest-parallel $(T)/ripser-forest-parallel-stress 800 1
	SPARSE_ARGS="$(LISTS)" $(SPARSE_CHECK) 60 1
	$(SPARSE_CHECK) 60 2

test-sparse: build/ripser-forest-sparse $(T)/ripser-forest-sparse-assert $(T)/ripser
	SPARSE_ARGS="$(LISTS)" $(SPARSE_CHECK) 300 1
	SPARSE_ARGS="$(LISTS) --sweep 0" $(SPARSE_CHECK) 150 2
	SPARSE_ARGS="$(LISTS) --sweep never" $(SPARSE_CHECK) 100 3
	SPARSE_ARGS="$(LISTS) --ties random --sweep 3" $(SPARSE_CHECK) 100 4
	SPARSE_ARGS="$(LISTS) --ties decreasing" $(SPARSE_CHECK) 100 5
	SPARSE_ARGS="$(LISTS) --ties lexicographic --sweep 1" DIM=1 $(SPARSE_CHECK) 150 6
	$(SPARSE_CHECK) 200 12
	SPARSE_ARGS="--bit-rows always --rank-matrix always --sweep 0" $(SPARSE_CHECK) 150 7
	SPARSE_ARGS="--bit-rows always --rank-matrix never --sweep 2" $(SPARSE_CHECK) 150 8
	SPARSE_ARGS="--bit-rows always --sweep 0 --ties random" DIM=2 $(SPARSE_CHECK) 150 9
	SPARSE_ARGS="$(DENSE) --sweep never" $(SPARSE_CHECK) 150 15
	SPARSE_ARGS="$(DENSE) --sweep never --ties random" DIM=3 $(SPARSE_CHECK) 100 202
	SPARSE_ARGS="$(DENSE) --sweep never" $(SPARSE_FAST) 300 17
	SPARSE_ARGS="$(DENSE) --sweep 8 --ties decreasing" $(SPARSE_FAST) 300 18
	MODE=binary DIM=1 SPARSE_ARGS="$(DENSE) --horizon 0.3" $(SPARSE_CHECK) 200 10
	MODE=binary DIM=1 SPARSE_ARGS="$(DENSE) --horizon 0.02 --ties random" $(SPARSE_CHECK) 200 11
	MODE=binary DIM=1 SPARSE_ARGS="$(DENSE) --horizon 0.05 --sweep 0 --ties decreasing" $(SPARSE_CHECK) 200 13
	MODE=binary DIM=1 SPARSE_ARGS="$(DENSE) --horizon 0.1 --sweep never --ties lexicographic" $(SPARSE_CHECK) 200 14

test-tsan: build/ripser-forest $(T)/ripser-forest-parallel-tsan
	TSAN_OPTIONS=halt_on_error=1 python3 -I tests/check_parallel.py build/ripser-forest $(T)/ripser-forest-parallel-tsan $(T)/ripser-forest-parallel-tsan 160 1


# Benchmarks. A build NAME-count prints the counters of its work.
B = bench/bin
BENCH_REPS = 3
BENCH_THREADS = 1 2 4 8 16
comma = ,
BENCH_PROGRAMS = $(addprefix $(B)/,ripser-forest ripser-forest-count ripser-forest-parallel ripser-forest-parallel-count ripser-forest-sparse ripser-forest-sparse-count timer)
PLAIN_LOOPS = $(B)/ripser-forest-plain-loops $(B)/ripser-forest-sparse-plain-loops
$(B)/ripser-forest $(B)/ripser-forest-count: $(FOREST) | $(B)
	$(CXX) $(CXXFLAGS) $(if $(findstring -count,$@),-DCOUNT_WORK) $< -o $@
$(B)/ripser-forest-parallel $(B)/ripser-forest-parallel-count: $(PARALLEL) | $(B)
	$(CXX) $(CXXFLAGS) -pthread $(if $(findstring -count,$@),-DCOUNT_WORK) $< -o $@
$(B)/ripser-forest-sparse $(B)/ripser-forest-sparse-count: $(SPARSE) | $(B)
	$(CXX) $(CXXFLAGS) $(if $(findstring -count,$@),-DCOUNT_WORK) $< -o $@
$(B)/ripser-forest-plain-loops: $(FOREST) | $(B)
	$(CXX) $(CXXFLAGS) -DNO_SIMD $< -o $@
$(B)/ripser-forest-sparse-plain-loops: $(SPARSE) | $(B)
	$(CXX) $(CXXFLAGS) -DNO_SIMD $< -o $@
$(B)/ripser-upstream: build/upstream/ripser.cpp tests/precision.hpp | $(B)
	$(CXX) $(CXXFLAGS) -DUSE_ROBINHOOD_HASHMAP -include tests/precision.hpp $< -o $@
$(B)/timer: bench/timer.c | $(B)
	$(CC) -O2 $< -o $@
$(B)/BUILD_INFO: $(BENCH_PROGRAMS)
	{ $(CXX) --version | head -1; echo "$(CXXFLAGS)"; } > $@

bench-dense bench-sparse bench-threads: bench-%: $(BENCH_PROGRAMS) $(B)/BUILD_INFO
	python3 -I bench/make-inputs.py bench/data bench/workloads-$*.json
	python3 -I bench/run.py --programs $(PROGRAMS_$*) --workloads bench/workloads-$*.json --reps $(BENCH_REPS) --count --timeout 3600 --digests
bench-sparse: $(B)/ripser-upstream
bench-simd: $(BENCH_PROGRAMS) $(PLAIN_LOOPS) $(B)/BUILD_INFO
	python3 -I bench/make-inputs.py bench/data bench/workloads-dense.json
	python3 -I bench/run.py --programs $(PROGRAMS_simd) --workloads bench/workloads-dense.json --reps $(BENCH_REPS) --timeout 3600 --digests
PROGRAMS_simd = ripser-forest,ripser-forest-plain-loops,ripser-forest-sparse,ripser-forest-sparse-plain-loops
PROGRAMS_dense = ripser-forest,ripser-forest-sparse
PROGRAMS_sparse = ripser-upstream,ripser-forest,ripser-forest-sparse
PROGRAMS_threads = ripser-forest,$(subst $() $(),$(comma),$(foreach t,$(BENCH_THREADS),ripser-forest-parallel@$(t)))

clean:
	rm -rf build bench/bin

.PHONY: all test test-sparse test-tsan bench-dense bench-sparse bench-threads bench-simd clean
