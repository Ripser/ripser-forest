// Copyright (c) 2026 Ulrich Bauer
// SPDX-License-Identifier: MIT

/*
 ripser-forest-parallel: ripser-forest with threads (F2 coefficients).

 With one thread (the default) this program is ripser-forest: the same code runs
 in the same order. With --threads N, N > 1, the forward pass over the generation
 forest and the reduction run on N threads, and the output is the same, byte for
 byte. The parts are described where they are implemented:

   forward pass       the threads take chunks of edges in increasing order; each
                      keeps its own graph of the earlier edges
   columns            reduced by all threads against a shared table of pivots, in
                      the lock-free scheme of Morozov and Nigmetov (SPAA 2020)
   long columns       their coboundary iterators are advanced by all idle
                      threads at once, in windows of ranks
   sweeps (dim 1, 2)  a thread follows its column edge by edge as ripser-forest
                      does, with bitset matrices and rows of its own
   horizon (dim 1)    fixed while columns are reduced; columns that reach it are
                      set aside and continued after it has moved

 The remainder of this comment is the description of ripser-forest.

 Order. Edges are ranked by (length, CNS index); --ties decreasing, random or
 lexicographic breaks ties between equal lengths differently. A simplex is keyed by
 (rank of its maximal edge, dimension, CNS index); this refines the diameter
 filtration. The step of an edge e consists of e u S with S a clique of
 common neighbours of e through strictly earlier edges. In each step, the
 generation forest adds vertices below the current minimum residual vertex;
 the first child of a node is its apparent cofacet, so every simplex of
 positive dimension is lower (paired with its first child), upper (a first
 child) or critical (any other leaf).

 Reduction. As in Ripser, cohomology columns are reduced dimension by
 dimension in reverse filtration order with clearing, implicitly generated
 coboundaries and stored reduction columns. Only critical cells become
 columns: as in Ripser, a simplex in an apparent pair is not a column, and
 the forest shows which simplices these are (lower cells are the apparent
 facets, upper cells the apparent cofacets). Coboundaries are
 generated lazily, in filtration order, from rank-sorted neighbour lists and
 contain only upper and critical cofacets: a lower cell is positive, so it can
 never be the pivot of a working coboundary, and dropping it from every
 coboundary leaves every pivot unchanged. A pivot that is an upper cell is
 eliminated by adding the coboundary of its apparent facet (reduction by an
 apparent cofacet), as in Ripser. The working
 coboundary is a radix heap of stream heads (keys never decrease within a
 column).

 Dimension 1, step by step. A column of dimension 1 starts with streams, one
 for each simplex added to the working column. When a stream has to be walked
 further and the column has at least 32 streams (--sweep N; --sweep never
 keeps the streams, in dimension 2 as well), the streams are given up, and the
 reduction goes through the edges in order of rank (a sweep). Let f be the
 working column, a set of edges whose coboundary is 0 on all triangles of the
 earlier steps, and let e = {a, b} be the next edge. The triangles of its step
 are e + {w} for the common neighbours w of a and b through earlier edges, in
 increasing order of w.
 - The first of them, with the smallest such w = p, is the apparent cofacet of
   e. Its coefficient in the coboundary of f is f(e) + f(ap) + f(bp). If it is
   1, the reduction by this apparent cofacet adds e to f.
 - The coefficient of e + {w} is then c(w) = f(e) + f(aw) + f(bw). If w and x
   are joined by an earlier edge, then c(w) = c(x), because the coboundary of f
   is 0 on the earlier triangles {a, w, x} and {b, w, x}. Hence the first w
   with c(w) = 1 has no neighbour below it among the common earlier neighbours
   of a and b, and it is not p: the triangle e + {w} is critical. It is the
   pivot unless another column owns it; then the reduction column of that
   column is added to f, and the search goes on behind w.
 f is kept as a bitset matrix (bit w of row v is f(vw)) next to a bitset matrix
 of the earlier edges, whose rows are brought up to date from the neighbour
 lists when they are used. Three bit tests decide whether e joins f, and one
 pass over the rows of a and b in the two matrices tells whether some c(w) is
 1. A step in which f has no edge at a or b needs no work.

 Dimension 2, step by step. The same is done for the columns of dimension 2,
 if at least one pair of vertices in 64 is an edge. There f is a set of
 triangles, and the tetrahedra of the step of e are e + {w, x} for the
 pairs w < x of common earlier neighbours of a and b that are joined by an
 earlier edge, in increasing order of x and then of w. Those with the same x
 are the children of the triangle e + {x} in the generation forest, and
 c(w, x) = f(awx) + f(bwx) + f(abw) + f(abx) is the coefficient of e + {w, x}.
 For every x with children, in increasing order:
 - The first child, with the smallest w, is the apparent cofacet of e + {x}.
   If its coefficient is 1, the reduction by this apparent cofacet adds
   e + {x} to f.
 - If e + {w, x} and e + {w', x} are children of e + {x} and w and w' are
   joined by an earlier edge, then c(w, x) = c(w', x), because the coboundary
   of f is 0 on the earlier tetrahedra {a, w, w', x} and {b, w, w', x} and on
   e + {w, w'}, which comes before both. Hence the first w with c(w, x) = 1
   has no neighbour below it that gives a child of e + {x} as well, and
   e + {w, x} is not the first child: it is critical. It is the pivot unless
   another column owns it; then the reduction column of that column is added
   to f, and the search goes on behind w.
 f is kept as one bitset row for every edge with a triangle of f (bit w of the
 row of {u, v} is f(uvw)), and the coefficients of the children of e + {x}
 are one pass over the rows of {a, x}, {b, x} and e and the rows of a, b and x
 in the matrix of the earlier edges. Only the x with a triangle of f at {a, x}
 or {b, x} are looked at, and all x once f has a triangle at e; a step in
 which f has no triangle at a or b needs no work.

 Horizon (dimension 1). Cohomology only looks at cofacets up to the death of
 each class, and the columns of dimension 1 are the edges without a common
 earlier neighbour (relative neighbourhood graph minus the spanning tree).
 Edges are therefore ranked, listed and classified only up to a horizon (an
 eighth of the edges at first), which moves on demand when a coboundary walk
 or a sweep reaches it. After the reduction, every edge beyond the final
 horizon is shown to have a common earlier neighbour; otherwise its columns
 are included and the dimension is reduced again.
*/

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <utility>
#include <string>
#include <vector>
#include <sys/mman.h>

// The scans of rank rows use SSE2 or NEON (64-bit ARM), four ranks at a time, and on other
// processors, or with NO_SIMD, plain loops that give the same results.
#ifdef __SSE2__
#include <emmintrin.h>  // also for _mm_pause
#elif !defined(NO_SIMD) && defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif !defined(NO_SIMD)
#define NO_SIMD
#endif

// Allocator for large arrays: 2 MiB alignment and transparent huge pages
// (madvise), which cuts first-touch page faults and TLB misses on random rank
// lookups. Without THP support this is an ordinary aligned allocation.
template <class T> struct HugeAlloc {
    typedef T value_type;
    HugeAlloc() {}
    template <class U> HugeAlloc(const HugeAlloc<U>&) {}
    T* allocate(size_t k) {
        const size_t bytes = k * sizeof(T);
        void* ptr = nullptr;
        if (bytes >= (1u << 21)) {
            if (posix_memalign(&ptr, 1u << 21, bytes)) throw std::bad_alloc();
#ifdef MADV_HUGEPAGE
            madvise(ptr, bytes, MADV_HUGEPAGE);
#endif
        } else if (!(ptr = malloc(bytes ? bytes : 1)))
            throw std::bad_alloc();
        return static_cast<T*>(ptr);
    }
    void deallocate(T* q, size_t) { free(q); }
    // resize() default-initialises: no zeroing of arrays that are overwritten anyway
    template <class U> void construct(U* p) { ::new ((void*)p) U; }
    template <class U, class A> void construct(U* p, A&& a) { ::new ((void*)p) U(std::forward<A>(a)); }
    template <class U> bool operator==(const HugeAlloc<U>&) const { return true; }
    template <class U> bool operator!=(const HugeAlloc<U>&) const { return false; }
};
template <class T> using hvec = std::vector<T, HugeAlloc<T>>;

typedef float value_t;
typedef int64_t index_t;
typedef int32_t rank_t;
static const rank_t RINF = std::numeric_limits<int32_t>::max();

// Four ranks at a time: vless(p, k) compares p[0..3] with the four copies of a rank in k = vrank(K),
// and the result is a mask with one lane for each.
#ifndef NO_SIMD
#ifdef __SSE2__
typedef __m128i vranks;
typedef __m128i vmask;
static inline vranks vrank(rank_t K) { return _mm_set1_epi32(K); }
static inline vmask vless(const rank_t* p, vranks k) { return _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)p), k); }
static inline vmask vand(vmask a, vmask b) { return _mm_and_si128(a, b); }
static inline vmask vand_not(vmask a, vmask b) { return _mm_andnot_si128(b, a); }  // a and not b
static inline vmask vor(vmask a, vmask b) { return _mm_or_si128(a, b); }
static inline bool vany(vmask a) { return _mm_movemask_epi8(a) != 0; }
static inline int vbits(vmask a, vmask b) {  // lane i of a to bit i, of b to bit i + 4
    return _mm_movemask_ps(_mm_castsi128_ps(a)) | (_mm_movemask_ps(_mm_castsi128_ps(b)) << 4);
}
#else
typedef int32x4_t vranks;
typedef uint32x4_t vmask;
static inline vranks vrank(rank_t K) { return vdupq_n_s32(K); }
static inline vmask vless(const rank_t* p, vranks k) { return vcltq_s32(vld1q_s32(p), k); }
static inline vmask vand(vmask a, vmask b) { return vandq_u32(a, b); }
static inline vmask vand_not(vmask a, vmask b) { return vbicq_u32(a, b); }  // a and not b
static inline vmask vor(vmask a, vmask b) { return vorrq_u32(a, b); }
static inline bool vany(vmask a) { return vmaxvq_u32(a) != 0; }
static inline int vbits(vmask a, vmask b) {  // lane i of a to bit i, of b to bit i + 4
    static const uint16_t bit[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    return vaddvq_u16(vandq_u16(vcombine_u16(vmovn_u32(a), vmovn_u32(b)), vld1q_u16(bit)));
}
#endif
#endif
static const int MAXV = 8;  // vertices per cofacet: dim_max + 2 <= MAXV
#ifndef WITNESS_CAP
#define WITNESS_CAP 32
#endif
#ifndef PREFIX_RATIO
#define PREFIX_RATIO 4
#endif
static const int MAXSIB = 8;
#ifndef HORIZON_GROWTH
#define HORIZON_GROWTH 2
#endif
#ifndef RADIX_BITS
#define RADIX_BITS 8
#endif
#ifndef MIN_STEPS
#define MIN_STEPS 64
#endif
// Order of edges of equal length (option --ties): 0 by increasing CNS index (the default; the
// colexicographic order of the edges), 1 by decreasing CNS index (Ripser's edge order), 2
// pseudo-randomly, by a hash of the edge and then by increasing CNS index, 3 lexicographically, by
// the smaller and then the larger vertex. Every choice refines the length order, so the barcode
// is the same.
#ifndef TIE_ORDER
#define TIE_ORDER 0
#endif
// Number of streams of a column of dimension 1 or 2 from which the reduction goes on step by step
// (--sweep N; -1: never).
#ifndef SWEEP_AFTER
#define SWEEP_AFTER 32
#endif
// Highest dimension whose columns are reduced step by step (1 or 2).
#ifndef SWEEP_DIM
#define SWEEP_DIM 2
#endif
// Columns of dimension 2 are reduced step by step only if a vertex has on average at least
// SWEEP2_DENSITY neighbours per word of a bitset row, that is, if at least SWEEP2_DENSITY of 64
// pairs of vertices are edges: a step costs whole rows, however few neighbours there are.
#ifndef SWEEP2_DENSITY
#define SWEEP2_DENSITY 1
#endif
static int tie_order = TIE_ORDER;
// hash of an edge, given as (larger vertex << 16 | smaller vertex)
static inline uint32_t tie_hash(uint32_t pair) {
    uint64_t z = pair + 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return (uint32_t)((z ^ (z >> 31)) >> 32);
}
// first walk of a stream re-added at a collision (its head is rarely needed)
#ifndef FIRST_STEPS
#define FIRST_STEPS 4
#endif
// Parallel reduction: columns and edges a thread takes at a time, and the windows of a long
// column: it has windows once it has passed WIN_HEAVY list entries, and a window aims at the
// larger of WIN_MIN entries and (entries passed so far) >> WIN_SHIFT.
#ifndef COL_CHUNK
#define COL_CHUNK 16
#endif
#ifndef FWD_CHUNK
#define FWD_CHUNK 16
#endif
#ifndef WIN_HEAVY
#define WIN_HEAVY 200000
#endif
#ifndef WIN_MIN
#define WIN_MIN 20000
#endif
#ifndef WIN_SHIFT
#define WIN_SHIFT 5
#endif
#ifndef SPIN_MICROSECONDS
#define SPIN_MICROSECONDS 300
#endif

#ifdef COUNT_WORK
#define WORK_FIELDS(X)                                                                                   \
    X(columns) X(streams) X(heads) X(lower_skipped) X(group2_visits) X(group1_scans) X(apparent_reductions) \
    X(collisions) X(readds) X(pairs) X(classify_scans) X(critical_cells) X(emergent) X(stages)          \
    X(suspensions) X(takeovers) X(windows) X(window_streams) X(window_entries) X(lazy_entries)           \
    X(sweeps) X(sweep_steps) X(sweep_touched) X(sweep_half) X(sweep_tests) X(sweep_flips) X(sweep_graph) \
    X(sweeps2) X(sweep2_rows) X(sweep2_rule1) X(sweep2_collisions) X(sweep2_pivots)
struct Work {
#define X(f) unsigned long long f = 0;
    WORK_FIELDS(X)
#undef X
};
static const int MAX_THREADS = 256;
static Work work_threads[MAX_THREADS];
static thread_local Work* tl_work = &work_threads[0];
#define WORK(x) (++tl_work->x)
#define WORK_ADD(x, k) (tl_work->x += (k))
static void print_work() {
    Work s;
#define X(f) \
    for (int i = 0; i < MAX_THREADS; ++i) s.f += work_threads[i].f;
    WORK_FIELDS(X)
#undef X
    fprintf(stderr, "WORK {");
    const char* sep = "";
#define X(f) fprintf(stderr, "%s\"" #f "\":%llu", sep, s.f), sep = ",";
    WORK_FIELDS(X)
#undef X
    fprintf(stderr, "}\n");
}
#else
static const int MAX_THREADS = 256;
#define WORK(x) ((void)0)
#define WORK_ADD(x, k) ((void)0)
#endif

static inline int ctz64(uint64_t x) { return __builtin_ctzll(x); }

struct Binomial {
    std::vector<index_t> t;
    int kmax = 0;
    // returns false if some binomial(i, j), i <= n, j <= k, overflows index_t
    bool init(int n, int k) {
        kmax = k;
        t.assign((size_t)(n + 1) * (k + 1), 0);
        bool ok = true;
        for (int i = 0; i <= n; ++i) {
            t[(size_t)i * (k + 1)] = 1;
            for (int j = 1; j <= std::min(i, k); ++j) {
                const index_t a = t[(size_t)(i - 1) * (k + 1) + j - 1];
                const index_t b = j < i ? t[(size_t)(i - 1) * (k + 1) + j] : 0;
                ok = ok && a <= std::numeric_limits<index_t>::max() - b;
                t[(size_t)i * (k + 1) + j] = ok ? a + b : 0;
            }
        }
        return ok;
    }
    inline index_t operator()(int i, int j) const { return t[(size_t)i * (kmax + 1) + j]; }
};

static inline index_t cns_of(const int32_t* v, int m, const Binomial& B) {
    index_t c = 0;
    for (int k = 0; k < m; ++k) c += B(v[k], k + 1);
    return c;
}

enum CellType : uint8_t { LOWER = 0, UPPER = 1, CRITICAL = 2 };

static inline bool key_less(rank_t a, index_t ac, rank_t b, index_t bc) {
    return a < b || (a == b && ac < bc);
}

// Ripser's output with std::cout.precision(10), written through a buffer
struct Out {
    std::vector<char> buf;
    Out() { buf.reserve(1 << 20); }
    void str(const char* s) { buf.insert(buf.end(), s, s + strlen(s)); }
    void num(value_t x) {
        char t[32];
        int k = snprintf(t, sizeof t, "%.10g", (double)x);
        buf.insert(buf.end(), t, t + k);
    }
    void bar(value_t b, value_t d) {
        str(" [");
        num(b);
        str(",");
        num(d);
        str(")\n");
    }
    void inf(value_t b) {
        str(" [");
        num(b);
        str(", )\n");
    }
    ~Out() {
        fwrite(buf.data(), 1, buf.size(), stdout);
        fflush(stdout);
    }
};
static Out out;

// A fixed team of threads: run(f) calls f(t) on every thread t, the caller being thread 0.
struct Team {
    int T = 1;
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable cv, cv_done;
    const std::function<void(int)>* fn = nullptr;
    unsigned long long gen = 0;
    int pending = 0;
    bool quit = false;
    void start(int threads) {
        T = threads;
        for (int i = 1; i < T; ++i) th.emplace_back([this, i] { loop(i); });
    }
    void loop(int i) {
#ifdef COUNT_WORK
        tl_work = &work_threads[i];
#endif
        unsigned long long seen = 0;
        for (;;) {
            const std::function<void(int)>* f;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || gen != seen; });
                if (quit) return;
                seen = gen;
                f = fn;
            }
            (*f)(i);
            {
                std::lock_guard<std::mutex> lk(mu);
                if (--pending == 0) cv_done.notify_one();
            }
        }
    }
    void run(const std::function<void(int)>& f) {
        if (T == 1) {
            f(0);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            fn = &f;
            pending = T - 1;
            ++gen;
        }
        cv.notify_all();
        f(0);
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] { return pending == 0; });
    }
    ~Team() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
        }
        cv.notify_all();
        for (std::thread& x : th) x.join();
    }
};

struct Engine {
    int n = 0, dim_max = 1, W = 0;
    // threads: with more than one (or with --parallel-path) the forward pass and the reduction run
    // in parallel; with one thread the program is ripser-forest
    int threads = 1;
    bool par = false;
    int win_mode = 1;  // windows of heavy columns: 0 never, 1 when threads are idle, 2 always
    Team* team = nullptr;
    value_t threshold = 0;
    std::vector<value_t> dist;  // compressed lower triangle
    // edges in filtration order
    size_t E = 0;
    hvec<int32_t> elo, ehi;
    hvec<value_t> elen;
    hvec<rank_t> RK;  // n x n rank matrix
    std::vector<uint32_t> nl_off;
    // per vertex, entries (rank << 32 | (partner + 1) << 16 | neighbour) by increasing rank,
    // where partner is the partner of the edge of that rank
    hvec<uint64_t> nl;
    hvec<uint32_t> epos;  // position of edge r in the lists of elo[r] and ehi[r]
    hvec<int32_t> partner;  // per edge: min C_e, or -1
    hvec<uint8_t> mst;
    Binomial B;
    // critical cells by dimension (vertices ascending, rank of the step)
    std::vector<std::vector<int32_t>> crit_v;
    std::vector<std::vector<rank_t>> crit_r;

    inline value_t d(int i, int j) const {
        if (i == j) return 0;
        if (i < j) std::swap(i, j);
        return dist[(size_t)i * (i - 1) / 2 + j];
    }
    inline rank_t rk(int i, int j) const { return RK[(size_t)i * n + j]; }
    inline const rank_t* row(int i) const { return &RK[(size_t)i * n]; }

#ifndef NDEBUG
    // ------------------------------------------------------------------
    // Brute-force reference, used only by assertion builds
    // ------------------------------------------------------------------
    // rank of the maximal edge of the simplex v[0..k-1] (RINF if above the threshold)
    rank_t brute_key(const int32_t* v, int k, int* iu = nullptr, int* iv = nullptr) const {
        rank_t K = -1;
        for (int i = 0; i < k; ++i)
            for (int j = i + 1; j < k; ++j) {
                const rank_t r = rk(v[i], v[j]);
                if (r == RINF) return RINF;
                if (r > K) {
                    K = r;
                    if (iu) *iu = i, *iv = j;
                }
            }
        return K;
    }
    // x is joined by edges of rank < K to every vertex of v[0..k-1] other than skip
    bool brute_adj(int x, const int32_t* v, int k, int skip, rank_t K) const {
        for (int i = 0; i < k; ++i)
            if (v[i] != skip && (v[i] == x || rk(x, v[i]) >= K)) return false;
        return true;
    }
    // type in the generation forest of the simplex with sorted vertices v[0..k-1], k >= 3:
    // lower iff it has a child, upper iff it is the first child of its parent
    CellType brute_type(const int32_t* v, int k) const {
        int iu = -1, iv = -1;
        const rank_t K = brute_key(v, k, &iu, &iv);
        int m = -1;
        for (int i = 0; i < k && m < 0; ++i)
            if (i != iu && i != iv) m = v[i];
        bool child = false, earlier_sibling = false;
        for (int x = 0; x < m; ++x) {
            child = child || brute_adj(x, v, k, -1, K);
            earlier_sibling = earlier_sibling || brute_adj(x, v, k, m, K);
        }
        return child ? LOWER : earlier_sibling ? CRITICAL : UPPER;
    }
    void check_type(int a, int b, int c, CellType t) const {
        int32_t v[3] = {a, b, c};
        std::sort(v, v + 3);
        assert(brute_type(v, 3) == t);
    }
#endif

    // ------------------------------------------------------------------
    // Edges, ranks and rank-sorted neighbour lists, for a prefix of the
    // filtration (the horizon) that is extended on demand
    // ------------------------------------------------------------------
    // Edge lengths are bucketed by value, and the sorted prefix always consists
    // of whole buckets, so it never separates equal lengths. Ranks [0, E) are
    // assigned; an edge beyond the horizon has rank RINF in RK, larger than every
    // assigned rank, until its bucket is sorted.
    size_t Etot = 0;                // edges up to the threshold
    uint32_t bmin = 0;              // bucket of the length key k: (k - bmin) >> bshift
    int bshift = 0, NB = 1, bdone = 0;
    std::vector<uint32_t> bstart;   // number of edges in buckets below b (size NB + 1)
    std::vector<uint32_t> deg_tot, deg_srt;  // degrees: all edges, sorted edges
    bool lazy = false;              // horizon (dimension <= 1 only)
    double horizon0 = 0.125;        // initial horizon, as a fraction of the edges

    // order-preserving uint32 key of a float, and its inverse
    static inline uint32_t fkey(value_t x) {
        uint32_t b;
        std::memcpy(&b, &x, 4);
        return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    }
    static inline value_t fval(uint32_t k) {
        const uint32_t b = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
        value_t x;
        std::memcpy(&x, &b, 4);
        return x;
    }
    inline int bucket_of(uint32_t k) const { return (int)((k - bmin) >> bshift); }

    void init_edges() {
        // degrees and range of the lengths up to the threshold
        std::vector<uint32_t>& deg = deg_tot;
        deg.assign(n, 0);
        uint32_t lo = UINT32_MAX, hi = 0;
        size_t m = 0;
        for (int j = 1; j < n; ++j) {
            const value_t* r = &dist[(size_t)j * (j - 1) / 2];
            uint32_t dj = 0;
            for (int i = 0; i < j; ++i)
                if (r[i] <= threshold) {
                    const uint32_t k = fkey(r[i]);
                    lo = std::min(lo, k);
                    hi = std::max(hi, k);
                    ++deg[i];
                    ++dj;
                }
            deg[j] += dj;
            m += dj;
        }
        Etot = m;
        bmin = m ? lo : 0;
        const uint32_t span = m ? hi - lo : 0;
        bshift = 0;
        while ((span >> bshift) >= (1u << 14)) ++bshift;
        NB = (int)(span >> bshift) + 1;
        bstart.assign(NB + 1, 0);
        if (lazy) {
            for (int j = 1; j < n; ++j) {
                const value_t* r = &dist[(size_t)j * (j - 1) / 2];
                for (int i = 0; i < j; ++i)
                    if (r[i] <= threshold) ++bstart[bucket_of(fkey(r[i])) + 1];
            }
            for (int b = 0; b < NB; ++b) bstart[b + 1] += bstart[b];
        } else
            std::fill(bstart.begin() + 1, bstart.end(), (uint32_t)Etot);
        elo.resize(Etot);
        ehi.resize(Etot);
        elen.resize(Etot);
        partner.resize(Etot);
        mst.resize(Etot);
        nl_off.assign(n + 1, 0);
        deg_srt.assign(n, 0);
        nl.resize(2 * Etot + 64);  // capacity; touched only as far as filled (padding for reads ahead)
        epos.resize(2 * Etot);
        RK.assign((size_t)n * n, RINF);
        E = 0;
        bdone = 0;
        forward_init();
    }

    // sort the buckets [bdone, b1) and append their edges to the filtration
    void extend_to(int b1) {
        if (b1 <= bdone) return;
        const size_t r0 = E, cnt = bstart[b1] - bstart[bdone];
        const uint64_t klo = (uint64_t)bmin + ((uint64_t)bdone << bshift);
        const uint64_t khi = b1 == NB ? (uint64_t)UINT32_MAX + 1 : (uint64_t)bmin + ((uint64_t)b1 << bshift);
        if (cnt) {
            // keys ((length key - klo) << 32 | hi << 16 | lo), generated in CNS order (in
            // decreasing CNS order for --ties decreasing, by lo and then hi for lexicographic)
            hvec<uint64_t> kv(cnt), tv(cnt);
            uint64_t *a = kv.data(), *t = tv.data();
            size_t k = 0;
            if (tie_order == 1) {
                for (int j = n - 1; j >= 1; --j) {
                    const value_t* r = &dist[(size_t)j * (j - 1) / 2];
                    const uint64_t jj = (uint64_t)j << 16;
                    for (int i = j - 1; i >= 0; --i)
                        if (r[i] <= threshold) {
                            const uint64_t x = fkey(r[i]);
                            if (x >= klo && x < khi) a[k++] = ((x - klo) << 32) | jj | (uint32_t)i;
                        }
                }
            } else if (tie_order == 3) {
                for (int i = 0; i < n - 1; ++i)
                    for (int j = i + 1; j < n; ++j) {
                        const value_t y = dist[(size_t)j * (j - 1) / 2 + i];
                        if (y <= threshold) {
                            const uint64_t x = fkey(y);
                            if (x >= klo && x < khi) a[k++] = ((x - klo) << 32) | ((uint64_t)j << 16) | (uint32_t)i;
                        }
                    }
            } else
                for (int j = 1; j < n; ++j) {
                    const value_t* r = &dist[(size_t)j * (j - 1) / 2];
                    const uint64_t jj = (uint64_t)j << 16;
                    for (int i = 0; i < j; ++i)
                        if (r[i] <= threshold) {
                            const uint64_t x = fkey(r[i]);
                            if (x >= klo && x < khi) a[k++] = ((x - klo) << 32) | jj | (uint32_t)i;
                        }
                }
            assert(k == cnt);
            if (tie_order == 2) {
                // stable LSD radix sort on the hash of the edge, before the sort on the length
                const uint32_t R = 1u << RADIX_BITS, M = R - 1;
                std::vector<uint32_t> c(R + 1);
                for (int sh = 0; sh < 32; sh += RADIX_BITS) {
                    std::fill(c.begin(), c.end(), 0);
                    for (size_t q = 0; q < cnt; ++q) ++c[((tie_hash((uint32_t)a[q]) >> sh) & M) + 1];
                    for (uint32_t d = 0; d < R; ++d) c[d + 1] += c[d];
                    for (size_t q = 0; q < cnt; ++q) t[c[(tie_hash((uint32_t)a[q]) >> sh) & M]++] = a[q];
                    std::swap(a, t);
                }
            }
            // stable LSD radix sort on the length offset (ties keep the order of generation)
            uint32_t span = 0;
            for (size_t q = 0; q < cnt; ++q) span = std::max(span, (uint32_t)(a[q] >> 32));
            for (int sh = 32; sh < 64 && (span >> (sh - 32)); sh += RADIX_BITS) {
                const uint32_t R = 1u << RADIX_BITS, M = R - 1;
                std::vector<uint32_t> c(R + 1, 0);
                for (size_t q = 0; q < cnt; ++q) ++c[((a[q] >> sh) & M) + 1];
                if (c[((a[0] >> sh) & M) + 1] == cnt) continue;
                for (uint32_t d = 0; d < R; ++d) c[d + 1] += c[d];
                for (size_t q = 0; q < cnt; ++q) t[c[(a[q] >> sh) & M]++] = a[q];
                std::swap(a, t);
            }
            for (size_t q = 0; q < cnt; ++q) {
                const uint64_t x = a[q];
                elo[r0 + q] = (int)(x & 0xffff);
                ehi[r0 + q] = (int)((x >> 16) & 0xffff);
                elen[r0 + q] = fval((uint32_t)((x >> 32) + klo));
            }
        }
        E = r0 + cnt;
        bdone = b1;
        if (par && dim_max >= 2) forward_parallel(r0, E);
        else forward_edges(r0, E);
        // Ranks, and the lists of the sorted edges, packed: the lists move up
        // in place to make room (from the last vertex down), and positions held
        // by edges and streams move with them.
        std::vector<uint32_t> off(n + 1, 0);
        for (size_t r = r0; r < E; ++r) ++deg_srt[elo[r]], ++deg_srt[ehi[r]];
        for (int v = 0; v < n; ++v) off[v + 1] = off[v] + deg_srt[v];
        std::vector<uint32_t> fill(n), fresh(n);
        for (int v = n - 1; v >= 0; --v) {
            const uint32_t len = nl_off[v + 1] - nl_off[v];
            if (len && off[v] != nl_off[v]) std::memmove(&nl[off[v]], &nl[nl_off[v]], len * sizeof(uint64_t));
            fill[v] = fresh[v] = off[v] + len;
        }
        if (r0) {
            for (size_t r = 0; r < r0; ++r) {
                epos[2 * r] += off[elo[r]] - nl_off[elo[r]];
                epos[2 * r + 1] += off[ehi[r]] - nl_off[ehi[r]];
            }
            for (size_t id = 0; id < npool; ++id)
                for (int i = 0; i < pool[id].q; ++i) pool[id].pos[i] += off[pool[id].v[i]] - nl_off[pool[id].v[i]];
        }
        for (size_t r = r0; r < E; ++r) {
            const int lo = elo[r], hi = ehi[r];
            const uint64_t base = ((uint64_t)r << 32) | ((uint64_t)(uint32_t)(partner[r] + 1) << 16);
            const uint32_t pa = fill[lo]++, pb = fill[hi]++;
            nl[pa] = base | (uint32_t)hi;
            nl[pb] = base | (uint32_t)lo;
            epos[2 * r] = pa;
            epos[2 * r + 1] = pb;
        }
        // ranks row by row from the new list entries (each row stays in cache)
        for (int v = 0; v < n; ++v) {
            rank_t* rv = &RK[(size_t)v * n];
            for (uint32_t q = fresh[v]; q < off[v + 1]; ++q) rv[nl[q] & 0xffff] = (rank_t)(nl[q] >> 32);
        }
        nl_off.swap(off);
    }

    // first bucket boundary with at least the given number of edges below it
    int bucket_for(size_t edges) const {
        return (int)(std::lower_bound(bstart.begin(), bstart.end(), (uint32_t)std::min(edges, Etot)) - bstart.begin());
    }
    // move the horizon: at least double the number of sorted edges
    void extend_horizon() {
        const int b = std::max(bdone + 1, bucket_for((size_t)(HORIZON_GROWTH * E) + 1));
        extend_to(std::min(b, NB));
#ifndef NDEBUG
        dbg_refresh(dbg, pool.data(), npool);
#endif
    }

    // Edges beyond the horizon that are columns of dimension 1: a column has no
    // common earlier neighbour of its endpoints, so it is an edge of the
    // relative neighbourhood graph. Returns the largest bucket holding an edge
    // beyond the horizon without such a neighbour, or -1.
    int columns_beyond() const {
        // pairs of vertices with a common neighbour through sorted edges (all earlier)
        std::vector<uint64_t> cov((size_t)n * W, 0);
        for (int x = 0; x < n; ++x) {
            const uint64_t* gx = &F.g[(size_t)x * W];
            for (int t = F.wlo[x]; t <= F.whi[x]; ++t)
                for (uint64_t bits = gx[t]; bits; bits &= bits - 1) {
                    uint64_t* ci = &cov[(size_t)(t * 64 + ctz64(bits)) * W];
                    for (int u = F.wlo[x]; u <= F.whi[x]; ++u) ci[u] |= gx[u];
                }
        }
        int worst = -1;
        const uint64_t klo = (uint64_t)bmin + ((uint64_t)bdone << bshift);
        for (int j = 1; j < n; ++j) {
            const value_t* r = &dist[(size_t)j * (j - 1) / 2];
            const uint64_t* cj = &cov[(size_t)j * W];
            for (int i = 0; i < j; ++i) {
                const value_t x = r[i];
                if (!(x <= threshold) || (cj[i >> 6] >> (i & 63) & 1)) continue;
                const uint32_t kx = fkey(x);
                if (kx < klo) continue;
                const int bk = bucket_of(kx);
                if (bk <= worst || lune_witness(i, j, x)) continue;
                worst = bk;
            }
        }
        return worst;
    }
    // is there a vertex x with {a, x} and {b, x} both earlier than {a, b} (a < b)?
    bool lune_witness(int a, int b, value_t L) const {
        const index_t c = (index_t)b * (b - 1) / 2 + a;
        const uint32_t hc = tie_hash((uint32_t)b << 16 | (uint32_t)a);
        auto earlier = [&](int u, int v) {
            const value_t x = d(u, v);
            if (x != L) return x < L;
            const int lo = std::min(u, v), hi = std::max(u, v);
            const index_t cuv = (index_t)hi * (hi - 1) / 2 + lo;
            if (tie_order == 1) return cuv > c;
            if (tie_order == 3) return lo != a ? lo < a : hi < b;
            if (tie_order == 2) {
                const uint32_t h = tie_hash((uint32_t)hi << 16 | (uint32_t)lo);
                if (h != hc) return h < hc;
            }
            return cuv < c;
        };
        // sorted neighbours of a (earlier than {a, b}), then of b, then all vertices
        for (int t = F.wlo[a]; t <= F.whi[a]; ++t)
            for (uint64_t bits = F.g[(size_t)a * W + t]; bits; bits &= bits - 1) {
                const int x = t * 64 + ctz64(bits);
                if (earlier(b, x)) return true;
            }
        for (int t = F.wlo[b]; t <= F.whi[b]; ++t)
            for (uint64_t bits = F.g[(size_t)b * W + t]; bits; bits &= bits - 1) {
                const int x = t * 64 + ctz64(bits);
                if (earlier(a, x)) return true;
            }
        for (int x = 0; x < n; ++x)
            if (x != a && x != b && earlier(a, x) && earlier(b, x)) return true;
        return false;
    }

    // set the horizon: all columns and the complete spanning forest inside
    void prepare_edges() {
#ifdef PHASE_TIMES
        auto T = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        double t0 = T();
#define PHASE_MARK(name) do { const double t1 = T(); fprintf(stderr, "PHASE %s %.4f\n", name, t1 - t0); t0 = t1; } while (0)
#else
#define PHASE_MARK(name) do {} while (0)
#endif
        init_edges();
        PHASE_MARK("init");
        if (!lazy) {
            extend_to(NB);
            PHASE_MARK("sort+forward+lists");
            return;
        }
        extend_to(std::max(1, bucket_for((size_t)(horizon0 * Etot))));
        PHASE_MARK("sort+forward+lists");
        // the spanning forest has to be complete for dimension 0; columns of
        // dimension 1 beyond the horizon are ruled out after the reduction
        while (components > 1 && bdone < NB) extend_horizon();
#undef PHASE_MARK
    }

    // the head of a list at position pos: its rank, the horizon E as a lower
    // bound if the list continues beyond the horizon, or RINF
    inline rank_t list_head(int v, uint32_t pos) const {
        if (pos < nl_off[v + 1]) return (rank_t)(nl[pos] >> 32);
        return deg_srt[v] < deg_tot[v] ? (rank_t)E : RINF;
    }

    // first position in the list of v with rank > R (edge R incident to v), or rank >= lb
    inline uint32_t list_start(int v, rank_t R, rank_t lb) const {
        uint32_t from = nl_off[v];
        if ((size_t)R < E && (elo[R] == v || ehi[R] == v)) {
            from = epos[2 * R + (elo[R] == v ? 0 : 1)] + 1;
            if (lb <= R + 1) return from;
        }
        const uint64_t* b = &nl[from];
        const uint64_t* e = &nl[nl_off[v + 1]];
        return (uint32_t)(std::lower_bound(b, e, (uint64_t)lb << 32) - &nl[0]);
    }

    // ------------------------------------------------------------------
    // Dimension 0 and the forward pass over the generation forest
    // ------------------------------------------------------------------
    // State of a forward pass. The sequential pass uses F and writes the critical
    // cells to crit_v and crit_r. In the parallel pass every thread has a state of
    // its own, with its own copy of the graph of earlier edges.
    struct Fwd {
        std::vector<uint64_t> g;        // graph of strictly earlier edges
        std::vector<int32_t> wlo, whi;  // nonzero word range of each row of g
        std::vector<uint64_t> scratch;
        std::vector<int32_t> stack;
        rank_t cur = 0;
        int32_t cur_lo = 0, cur_hi = 0;
        std::vector<std::vector<int32_t>>* out_v = nullptr;  // the critical cells found
        std::vector<std::vector<rank_t>>* out_r = nullptr;
        // parallel pass only
        size_t gpos = 0;  // the edges of ranks [0, gpos) are in g
        std::vector<std::vector<int32_t>> loc_v;
        std::vector<std::vector<rank_t>> loc_r;
        std::vector<size_t> marks;  // per chunk of edges: its first rank, then the sizes of loc_r[2..dim_max]
    };
    Fwd F;
    std::vector<Fwd> FT;

    void record_critical(Fwd& f, int dim, int depth) {
        // vertices: cur_lo, cur_hi and stack[0..depth-1] (decreasing)
        int32_t tmp[MAXV];
        int m = 0, i = 0, j = depth - 1;
        int32_t base[2] = {f.cur_lo, f.cur_hi};
        while (i < 2 && j >= 0) tmp[m++] = base[i] < f.stack[j] ? base[i++] : f.stack[j--];
        while (i < 2) tmp[m++] = base[i++];
        while (j >= 0) tmp[m++] = f.stack[j--];
        (*f.out_v)[dim].insert((*f.out_v)[dim].end(), tmp, tmp + m);
        (*f.out_r)[dim].push_back(f.cur);
        WORK(critical_cells);
    }

    // children of the node stack[0..depth-1]: (depth+2)-simplices
    void walk(Fwd& f, const uint64_t* cand, int wl, int wh, int depth) {
        int first = -1;
        for (int w = wl; w <= wh; ++w)
            if (cand[w]) {
                first = w * 64 + ctz64(cand[w]);
                break;
            }
        if (first < 0) return;
        const int dim = depth + 2;
        if (dim == dim_max) {
            // children adjacent to the first child are lower; test the others
            const uint64_t* gf = &f.g[(size_t)first * W];
            for (int w = first >> 6; w <= wh; ++w) {
                uint64_t att = cand[w] & ~gf[w];
                if (w == (first >> 6)) att &= ~((uint64_t)1 << (first & 63));
                while (att) {
                    const int x = w * 64 + ctz64(att);
                    att &= att - 1;
                    const uint64_t* gx = &f.g[(size_t)x * W];
                    const int cw = x >> 6;
                    bool any = false;
                    for (int t = wl; t < cw && !any; ++t) any = (cand[t] & gx[t]) != 0;
                    if (!any) any = (cand[cw] & gx[cw] & (((uint64_t)1 << (x & 63)) - 1)) != 0;
                    if (!any) {
                        f.stack[depth] = x;
                        record_critical(f, dim, depth + 1);
                    }
                }
            }
            return;
        }
        uint64_t* nxt = &f.scratch[(size_t)(depth + 1) * W];
        for (int w = first >> 6; w <= wh; ++w) {
            uint64_t bits = cand[w];
            if (w == (first >> 6)) bits &= ~((uint64_t)1 << (first & 63));
            while (bits) {
                const int x = w * 64 + ctz64(bits);
                bits &= bits - 1;
                const uint64_t* gx = &f.g[(size_t)x * W];
                const int cw = x >> 6;
                uint64_t any = 0;
                int nl_ = cw + 1, nh = -1;
                for (int t = wl; t <= cw; ++t) {
                    uint64_t v = cand[t] & gx[t];
                    if (t == cw) v &= ((x & 63) ? (((uint64_t)1 << (x & 63)) - 1) : 0);
                    nxt[t] = v;
                    if (v) {
                        any = 1;
                        if (nl_ > t) nl_ = t;
                        nh = t;
                    }
                }
                f.stack[depth] = x;
                if (!any) {
                    record_critical(f, dim, depth + 1);
                    continue;
                }
                walk(f, nxt, nl_, nh, depth + 1);
            }
        }
    }

    std::vector<rank_t> crit_edges;
    std::vector<int32_t> uf;
    int components = 0;

    inline int find(int x) {
        while (uf[x] != x) x = uf[x] = uf[uf[x]];
        return x;
    }
    void forward_init() {
        W = (n + 63) / 64;
        if (!(par && dim_max >= 2)) F.g.assign((size_t)W * n, 0);  // the parallel pass has a graph per thread
        F.wlo.assign(n, W);
        F.whi.assign(n, -1);
        F.scratch.assign((size_t)(dim_max + 2) * W, 0);
        F.stack.assign(dim_max + 2, 0);
        crit_v.assign(dim_max + 2, {});
        crit_r.assign(dim_max + 2, {});
        F.out_v = &crit_v;
        F.out_r = &crit_r;
        uf.resize(n);
        for (int i = 0; i < n; ++i) uf[i] = i;
        components = n;
        out.str("persistence intervals in dim 0:\n");
    }
    // spanning forest, partners and critical cells for the edges of ranks [r0, r1)
    void forward_edges(size_t r0, size_t r1) {
        for (size_t r = r0; r < r1; ++r) {
            const int a = elo[r], b = ehi[r];
            int ra = find(a), rb = find(b);
            mst[r] = 0;
            if (ra != rb) {
                uf[std::max(ra, rb)] = std::min(ra, rb);
                mst[r] = 1;
                --components;
                if (elen[r] != 0) out.bar(0, elen[r]);
            }
            if (dim_max <= 1) {
                const int wl = std::max(F.wlo[a], F.wlo[b]), wh = std::min(F.whi[a], F.whi[b]);
                const uint64_t *ga = &F.g[(size_t)a * W], *gb = &F.g[(size_t)b * W];
                int first = -1;
                for (int t = wl; t <= wh; ++t)
                    if (uint64_t v = ga[t] & gb[t]) {
                        first = t * 64 + ctz64(v);
                        break;
                    }
                partner[r] = first;
                if (first < 0 && !mst[r]) crit_edges.push_back((rank_t)r);
            } else {
                const int wl = std::max(F.wlo[a], F.wlo[b]), wh = std::min(F.whi[a], F.whi[b]);
                uint64_t* C = &F.scratch[0];
                int first = -1, cl = W, ch = -1;
                for (int t = wl; t <= wh; ++t) {
                    uint64_t v = F.g[(size_t)a * W + t] & F.g[(size_t)b * W + t];
                    C[t] = v;
                    if (v) {
                        if (first < 0) first = t * 64 + ctz64(v);
                        if (cl > t) cl = t;
                        ch = t;
                    }
                }
                partner[r] = first;
                if (first < 0) {
                    if (!mst[r]) crit_edges.push_back((rank_t)r);
                } else {
                    F.cur = (rank_t)r;
                    F.cur_lo = a;
                    F.cur_hi = b;
                    walk(F, C, cl, ch, 0);
                }
            }
            F.g[(size_t)a * W + (b >> 6)] |= (uint64_t)1 << (b & 63);
            F.g[(size_t)b * W + (a >> 6)] |= (uint64_t)1 << (a & 63);
            F.wlo[a] = std::min(F.wlo[a], b >> 6);
            F.whi[a] = std::max(F.whi[a], b >> 6);
            F.wlo[b] = std::min(F.wlo[b], a >> 6);
            F.whi[b] = std::max(F.whi[b], a >> 6);
        }
    }

    // ------------------------------------------------------------------
    // Classification of a cofacet
    // ------------------------------------------------------------------
    // any x in [lo, hi) with r0[x], r1[x], r2[x] < K
    static inline bool any3(const rank_t* r0, const rank_t* r1, const rank_t* r2, int lo, int hi,
                            rank_t K) {
        int x = lo;
#ifndef NO_SIMD
        const vranks vK = vrank(K);
        for (; x + 8 <= hi; x += 8) {
            const vmask a0 = vless(r0 + x, vK);
            const vmask a1 = vless(r0 + x + 4, vK);
            const vmask b0 = vless(r1 + x, vK);
            const vmask b1 = vless(r1 + x + 4, vK);
            const vmask c0 = vless(r2 + x, vK);
            const vmask c1 = vless(r2 + x + 4, vK);
            const vmask m = vor(vand(vand(a0, b0), c0), vand(vand(a1, b1), c1));
            if (vany(m)) return true;
        }
#endif
        for (; x < hi; ++x)
            if (r0[x] < K && r1[x] < K && r2[x] < K) return true;
        return false;
    }

    // any x in [lo, hi) with r[k][x] < K for all k < m
    static inline bool any_rows(const rank_t* const* r, int m, int lo, int hi, rank_t K) {
        int x = lo;
#ifndef NO_SIMD
        const vranks vK = vrank(K);
        for (; x + 4 <= hi; x += 4) {
            vmask acc = vless(r[0] + x, vK);
            for (int k = 1; k < m; ++k)
                acc = vand(acc, vless(r[k] + x, vK));
            if (vany(acc)) return true;
        }
#endif
        for (; x < hi; ++x) {
            bool all = true;
            for (int k = 0; k < m && all; ++k) all = r[k][x] < K;
            if (all) return true;
        }
        return false;
    }

    // bit k set iff r0[x+k], r1[x+k], r2[x+k] < K, for k < 8
    static inline int mask8_all3(const rank_t* r0, const rank_t* r1, const rank_t* r2, int x, rank_t K) {
#ifdef NO_SIMD
        int m = 0;
        for (int k = 0; k < 8; ++k) m |= (r0[x + k] < K && r1[x + k] < K && r2[x + k] < K) << k;
        return m;
#else
        const vranks vK = vrank(K);
        const vmask a0 = vless(r0 + x, vK);
        const vmask a1 = vless(r0 + x + 4, vK);
        const vmask b0 = vless(r1 + x, vK);
        const vmask b1 = vless(r1 + x + 4, vK);
        const vmask c0 = vless(r2 + x, vK);
        const vmask c1 = vless(r2 + x + 4, vK);
        const vmask m0 = vand(c0, vand(a0, b0));
        const vmask m1 = vand(c1, vand(a1, b1));
        return vbits(m0, m1);
#endif
    }

    // bit k set iff r0, r1, r2 < K and r3 >= K at x+k, for k < 8
    static inline int mask8_att4(const rank_t* r0, const rank_t* r1, const rank_t* r2, const rank_t* r3,
                                 int x, rank_t K) {
#ifdef NO_SIMD
        int mask = 0;
        for (int k = 0; k < 8; ++k)
            mask |= (r0[x + k] < K && r1[x + k] < K && r2[x + k] < K && r3[x + k] >= K) << k;
        return mask;
#else
        const vranks vK = vrank(K);
        vmask m[2];
        for (int h = 0; h < 2; ++h) {
            const int y = x + 4 * h;
            const vmask a = vless(r0 + y, vK);
            const vmask b = vless(r1 + y, vK);
            const vmask c = vless(r2 + y, vK);
            const vmask d = vless(r3 + y, vK);
            m[h] = vand_not(vand(vand(a, b), c), d);
        }
        return vbits(m[0], m[1]);
#endif
    }

    // bit k set iff r0[x+k] < K, r1[x+k] < K and r2[x+k] >= K, for k < 8
    static inline int mask8_attention(const rank_t* r0, const rank_t* r1, const rank_t* r2, int x,
                                      rank_t K) {
#ifdef NO_SIMD
        int m = 0;
        for (int k = 0; k < 8; ++k) m |= (r0[x + k] < K && r1[x + k] < K && r2[x + k] >= K) << k;
        return m;
#else
        const vranks vK = vrank(K);
        const vmask a0 = vless(r0 + x, vK);
        const vmask a1 = vless(r0 + x + 4, vK);
        const vmask b0 = vless(r1 + x, vK);
        const vmask b1 = vless(r1 + x + 4, vK);
        const vmask c0 = vless(r2 + x, vK);
        const vmask c1 = vless(r2 + x + 4, vK);
        const vmask m0 = vand_not(vand(a0, b0), c0);
        const vmask m1 = vand_not(vand(a1, b1), c1);
        return vbits(m0, m1);
#endif
    }

    // Is there an earlier neighbour x of m (edge rank < K) with lo < x < m that is
    // also an earlier neighbour of the vertices with rows r0, r1 (and r2)?
    // Walk m's rank-sorted neighbours from the nearest outwards: geometric
    // witnesses appear early. Returns 1 (found), 0 (none), -1 (gave up).
    inline int witness_walk(int m, int lo, rank_t K, const rank_t* r0, const rank_t* r1,
                            const rank_t* r2) const {
        const uint64_t* it = &nl[nl_off[m]];
        const uint64_t* e = &nl[nl_off[m + 1]];
        for (int steps = 0; it < e; ++it, ++steps) {
            const uint64_t x = *it;
            if ((rank_t)(x >> 32) >= K) return 0;
            if (steps == WITNESS_CAP) return -1;
            const int w = (int)(x & 0xffff);
            if (w > lo && w < m && r0[w] < K && r1[w] < K && (!r2 || r2[w] < K)) return 1;
        }
        return 0;
    }

    // A cofacet with maximal edge {eu, ev} of rank K and residual vertices
    // res[0] < ... < res[nr-1]; p = partner[K] is the minimal common earlier
    // neighbour of eu and ev. With m = res[0], the cofacet is upper iff no
    // vertex below m is an earlier neighbour of all its vertices except m, and
    // lower iff such a vertex is also an earlier neighbour of m.
    CellType classify(const int32_t* res, int nr, rank_t K, int eu, int ev, int p) const {
        const CellType t = classify_fast(res, nr, K, eu, ev, p);
#ifndef NDEBUG
        int32_t v[MAXV];
        int k = 0;
        for (int i = 0; i < nr; ++i) v[k++] = res[i];
        v[k++] = eu;
        v[k++] = ev;
        std::sort(v, v + k);
        assert(brute_key(v, k) == K && partner[K] == p);
        assert(brute_type(v, k) == t);
#endif
        return t;
    }
    CellType classify_fast(const int32_t* res, int nr, rank_t K, int eu, int ev, int p) const {
        const int m = res[0];
        if (p == m) return UPPER;
        const rank_t* rm = row(m);
        const rank_t *ru = row(eu), *rv = row(ev);
        if (nr == 1) {
            if (rm[p] < K) return LOWER;
            WORK(classify_scans);
            const int f = witness_walk(m, p, K, ru, rv, nullptr);
            if (f >= 0) return f ? LOWER : CRITICAL;
            return any3(ru, rv, rm, p + 1, m, K) ? LOWER : CRITICAL;
        }
        // p < m and p is an earlier neighbour of eu and ev. Rows: eu, ev, the
        // residuals other than m, then m.
        const rank_t* rr[MAXV + 2];
        int nrow = 0;
        rr[nrow++] = ru;
        rr[nrow++] = rv;
        bool pin = true;
        for (int i = 1; i < nr; ++i) {
            rr[nrow] = row(res[i]);
            pin = pin && rr[nrow][p] < K;
            ++nrow;
        }
        if (pin && rm[p] < K) return LOWER;
        WORK(classify_scans);
        if (nr == 2) {
            const int f = witness_walk(m, p, K, ru, rv, rr[2]);
            if (f == 1) return LOWER;
            if (f == 0)  // no witness adjacent to m: upper iff no vertex below m is a common neighbour
                return pin || any_rows(rr, nrow, p + 1, m, K) ? CRITICAL : UPPER;
        }
        // lower iff some x in (p, m) is an earlier neighbour of all vertices
        rr[nrow] = rm;
        if (any_rows(rr, nrow + 1, p + 1, m, K)) return LOWER;
        return pin || any_rows(rr, nrow, p + 1, m, K) ? CRITICAL : UPPER;
    }

    // ------------------------------------------------------------------
    // Lazy coboundary streams (upper and critical cofacets only)
    // ------------------------------------------------------------------
    // The cofacets rho u {w} in the step of rho (key rank R) form group 1;
    // every other cofacet has a maximal edge {v_i, w} of rank K > R and is
    // found in the rank-sorted neighbour list of exactly one vertex v_i.
    // Each list is walked independently and only as far as needed: a list
    // that has not found its next cofacet carries a lower bound (rank, -1).
    struct Stream {
        int32_t v[MAXV];
        int q;
        rank_t R;
        rank_t sK;  // floor: only cofacets with key > (sK, sC)
        index_t sC;
        int32_t g1;  // next group-1 vertex to scan, -1 when done
        int32_t ap;       // apparent partner vertex of rho if rho is lower (else -1)
        int8_t ncs, ics;  // siblings collected from a short prefix (ncs < 0: not used)
        uint16_t cs[MAXSIB];
        rank_t g1K;  // pending group-1 cofacet (RINF: none)
        index_t g1C;
        int32_t g1w;
        uint8_t g1t;
        uint32_t pos[MAXV - 1];
        rank_t cK[MAXV - 1];  // per list: candidate key, or lower bound if cC < 0
        index_t cC[MAXV - 1];
        int32_t cw[MAXV - 1];
        uint8_t ct[MAXV - 1];
        uint16_t st[MAXV - 1];  // per list: minimal entries of the next walk
        rank_t hK;  // stream key: minimum of the above
        index_t hC;
        int8_t hsrc;
    };
    std::vector<Stream> pool;
    size_t npool = 0;

#ifndef NDEBUG
    // Assertion builds compare every stream with its brute-force coboundary:
    // all upper and critical cofacets above the floor, in filtration order.
    struct Expect {
        rank_t K;
        index_t C;
        uint8_t t;
    };
    struct Dbg {
        std::vector<std::vector<Expect>> list;
        std::vector<size_t> pos;
        std::vector<std::pair<rank_t, index_t>> floor;  // last consumed key of each stream
    };
    Dbg dbg;
    void dbg_init(Dbg& d, int id, const int32_t* v, int q, rank_t sK, index_t sC) const {
        if ((int)d.list.size() <= id) d.list.resize(id + 1), d.pos.resize(id + 1), d.floor.resize(id + 1);
        std::vector<Expect>& L = d.list[id];
        L.clear();
        d.pos[id] = 0;
        d.floor[id] = std::make_pair(sK, sC);
        int32_t tau[MAXV];
        for (int w = 0; w < n; ++w) {
            bool in = false;
            for (int i = 0; i < q; ++i) in = in || v[i] == w;
            if (in) continue;
            const index_t c = cns_with(v, q, w, tau);
            const rank_t K = brute_key(tau, q + 1);
            if (K == RINF || !key_less(sK, sC, K, c)) continue;
            const CellType t = brute_type(tau, q + 1);
            if (t != LOWER) L.push_back({K, c, (uint8_t)t});
        }
        std::sort(L.begin(), L.end(), [](const Expect& a, const Expect& b) { return key_less(a.K, a.C, b.K, b.C); });
    }
    // the head of stream id: an exact head is the next expected cofacet, a lower
    // bound does not exceed it, and an exhausted stream has none left
    void dbg_head(const Dbg& d, int id, const Stream& s) const {
        const std::vector<Expect>& L = d.list[id];
        const size_t i = d.pos[id];
        if (s.hK == RINF) assert(i == L.size());
        else if (s.hC < 0) assert(i == L.size() || L[i].K >= s.hK);
        else assert(i < L.size() && L[i].K == s.hK && L[i].C == s.hC);
    }
    void dbg_consume(Dbg& d, int id, const Stream& s, uint8_t t) const {
        dbg_head(d, id, s);
        assert(s.hC >= 0 && d.list[id][d.pos[id]].t == t);
        d.floor[id] = std::make_pair(s.hK, s.hC);
        ++d.pos[id];
    }
    // after the horizon moves, cofacets with newly ranked edges join the expectations
    void dbg_refresh(Dbg& d, const Stream* p, size_t np) const {
        for (size_t id = 0; id < np && id < d.floor.size(); ++id)
            dbg_init(d, (int)id, p[id].v, p[id].q, d.floor[id].first, d.floor[id].second);
    }
#endif

    inline index_t cns_with(const int32_t* v, int q, int32_t w, int32_t* out) const {
        int i = 0, k = 0;
        while (i < q && v[i] < w) out[k++] = v[i++];
        out[k++] = w;
        while (i < q) out[k++] = v[i++];
        return cns_of(out, q + 1, B);
    }

    // group 1 of an edge rho: only siblings that are not earlier neighbours
    // of the partner p can be upper or critical (p itself is upper)
    void scan_group1_edge(Stream& s) {
        const rank_t R = s.R;
        const int a = s.v[0], b = s.v[1], p = partner[R];
        const rank_t *r0 = row(a), *r1 = row(b), *rp = row(p);
        int w = s.g1;
        // the members of C_rho are the earlier neighbours of a (or b): if one of
        // these prefix lists is short, collect the critical siblings from it
        if (w > p && s.ncs < 0) {
            const uint32_t la = epos[2 * R] - nl_off[a], lb = epos[2 * R + 1] - nl_off[b];
            if (std::min(la, lb) * PREFIX_RATIO < (uint32_t)n) {
                const int v = la <= lb ? a : b;
                const rank_t* ro = la <= lb ? r1 : r0;
                const uint64_t* it = &nl[nl_off[v]];
                const uint64_t* e = it + std::min(la, lb);
                int found[MAXSIB];
                int nf = 0;
                bool overflow = false;
                for (; it < e; ++it) {
                    const int x = (int)(*it & 0xffff);
                    if (x <= p || ro[x] >= R || rp[x] < R) continue;
                    int f = witness_walk(x, p, R, r0, r1, nullptr);
                    if (f < 0) f = any3(r0, r1, row(x), p + 1, x, R);
                    if (f) {
                        WORK(lower_skipped);
                        continue;
                    }
                    if (nf == MAXSIB) {
                        overflow = true;
                        break;
                    }
                    found[nf++] = x;
                }
                if (!overflow) {
                    for (int i = 1; i < nf; ++i)
                        for (int j = i; j > 0 && found[j - 1] > found[j]; --j) std::swap(found[j - 1], found[j]);
                    s.ncs = 0;
                    for (int i = 0; i < nf; ++i)
                        if (found[i] >= w) s.cs[s.ncs++] = found[i];
                    s.ics = 0;
                }
            }
        }
        if (s.ncs >= 0) {
            while (s.ics < s.ncs) {
                const int x = s.cs[s.ics++];
                const int32_t x0 = std::min(a, x), x2 = std::max(b, x);
                const int32_t x1 = x < a ? a : (x < b ? x : b);
                const index_t c = B(x0, 1) + B(x1, 2) + B(x2, 3);
                if (key_less(s.sK, s.sC, R, c)) {
                    s.g1 = x + 1;
                    s.g1K = R;
                    s.g1C = c;
                    s.g1w = x;
                    s.g1t = CRITICAL;
                    return;
                }
            }
            s.g1 = -1;
            s.g1K = RINF;
            return;
        }
        if (w <= p) {
            // the partner child itself, if above the floor
            const int32_t x0 = std::min(a, p), x2 = std::max(b, p);
            const int32_t x1 = p < a ? a : (p < b ? p : b);
            const index_t c = B(x0, 1) + B(x1, 2) + B(x2, 3);
            if (key_less(s.sK, s.sC, R, c)) {
                s.g1 = p + 1;
                s.g1K = R;
                s.g1C = c;
                s.g1w = p;
                s.g1t = UPPER;
                return;
            }
            w = p + 1;
        }
        while (w < n) {
            if (w + 8 <= n) {
                const int m = mask8_attention(r0, r1, rp, w, R);
                if (!m) {
                    w += 8;
                    continue;
                }
                w += ctz64((uint64_t)m);
            } else if (!(r0[w] < R && r1[w] < R && rp[w] >= R)) {
                ++w;
                continue;
            }
            // attention sibling: lower iff an element of C between p and w is an earlier neighbour
            int f = witness_walk(w, p, R, r0, r1, nullptr);
            if (f < 0) f = any3(r0, r1, row(w), p + 1, w, R);
            if (!f) {
                const int32_t x0 = std::min(a, w), x2 = std::max(b, w);
                const int32_t x1 = w < a ? a : (w < b ? w : b);
                const index_t c = B(x0, 1) + B(x1, 2) + B(x2, 3);
                if (key_less(s.sK, s.sC, R, c)) {
                    s.g1 = w + 1;
                    s.g1K = R;
                    s.g1C = c;
                    s.g1w = w;
                    s.g1t = CRITICAL;
                    return;
                }
            } else
                WORK(lower_skipped);
            ++w;
        }
        s.g1 = -1;
        s.g1K = RINF;
    }

    void scan_group1(Stream& s) {
        if (s.q == 2) {
            scan_group1_edge(s);
            return;
        }
        int32_t tau[MAXV], rs[MAXV] = {0}, res[MAXV];
        const rank_t R = s.R;
        const int eu = elo[R], ev = ehi[R], p = partner[R];
        int nrs = 0;
        for (int i = 0; i < s.q; ++i)
            if (s.v[i] != eu && s.v[i] != ev) rs[nrs++] = s.v[i];
        const rank_t *r0 = row(eu), *r1 = row(ev), *r2 = row(rs[0]);
        const rank_t* rows[MAXV];
        for (int i = 1; i < nrs; ++i) rows[i] = row(rs[i]);
        // for a lower rho with partner vertex ap, a cofacet rho u {w} with w an
        // earlier neighbour of ap is lower (ap is a witness below its minimal residual)
        const rank_t* ra = s.ap >= 0 ? row(s.ap) : nullptr;
        int w = s.g1;
        // The vertices w of group 1 are earlier neighbours of eu and of ev: if
        // one of these prefix lists is short, take the candidates from it, in
        // increasing order, and classify them lazily as in the scan below
        // (ncs == -1: undecided, -2: scan instead).
        if (s.ncs == -1) {
            s.ncs = -2;
            const uint32_t la = epos[2 * R] - nl_off[eu], lb = epos[2 * R + 1] - nl_off[ev];
            if (std::min(la, lb) * PREFIX_RATIO < (uint32_t)n) {
                const int v = la <= lb ? eu : ev;
                const rank_t* ro = la <= lb ? r1 : r0;
                const uint64_t* it = &nl[nl_off[v]];
                const uint64_t* e = it + std::min(la, lb);
                int found[MAXSIB];
                int nf = 0;
                bool overflow = false;
                for (; it < e; ++it) {
                    const int x = (int)(*it & 0xffff);
                    if (x < w || ro[x] >= R || r2[x] >= R || (ra && ra[x] < R)) continue;
                    bool in = true;
                    for (int i = 1; i < nrs && in; ++i) in = rows[i][x] < R;
                    if (!in) continue;
                    if (nf == MAXSIB) {
                        overflow = true;
                        break;
                    }
                    found[nf++] = x;
                }
                if (!overflow) {
                    for (int i = 1; i < nf; ++i)
                        for (int j = i; j > 0 && found[j - 1] > found[j]; --j) std::swap(found[j - 1], found[j]);
                    s.ncs = (int8_t)nf;
                    s.ics = 0;
                    for (int i = 0; i < nf; ++i) s.cs[i] = (uint16_t)found[i];
                }
            }
        }
        if (s.ncs >= 0) {
            while (s.ics < s.ncs) {
                const int x = s.cs[s.ics++];
                int k = 0, j = 0;
                while (j < nrs && rs[j] < x) res[k++] = rs[j++];
                res[k++] = x;
                while (j < nrs) res[k++] = rs[j++];
                const CellType t = classify(res, nrs + 1, R, eu, ev, p);
                if (t == LOWER) {
                    WORK(lower_skipped);
                    continue;
                }
                const index_t c = cns_with(s.v, s.q, x, tau);
                if (key_less(s.sK, s.sC, R, c)) {
                    s.g1 = x + 1;
                    s.g1K = R;
                    s.g1C = c;
                    s.g1w = x;
                    s.g1t = t;
                    return;
                }
            }
            s.g1 = -1;
            s.g1K = RINF;
            return;
        }
        while (w < n) {
            // next vertex below R in the rows of eu, ev and the first residual
            if (w + 8 <= n) {
                const int m = ra ? mask8_att4(r0, r1, r2, ra, w, R) : mask8_all3(r0, r1, r2, w, R);
                if (!m) {
                    w += 8;
                    continue;
                }
                w += ctz64((uint64_t)m);
            } else if (!(r0[w] < R && r1[w] < R && r2[w] < R && (!ra || ra[w] >= R))) {
                ++w;
                continue;
            }
            bool in = true;
            for (int i = 1; i < nrs && in; ++i) in = rows[i][w] < R;
            if (in) {
                // residuals of rho u {w}: rs with w inserted
                int k = 0, j = 0;
                while (j < nrs && rs[j] < w) res[k++] = rs[j++];
                res[k++] = w;
                while (j < nrs) res[k++] = rs[j++];
                const CellType t = classify(res, nrs + 1, R, eu, ev, p);
                if (t == LOWER) {
                    WORK(lower_skipped);
                } else {
                    const index_t c = cns_with(s.v, s.q, w, tau);
                    if (key_less(s.sK, s.sC, R, c)) {
                        s.g1 = w + 1;
                        s.g1K = R;
                        s.g1C = c;
                        s.g1w = w;
                        s.g1t = t;
                        return;
                    }
                }
            }
            ++w;
        }
        s.g1 = -1;
        s.g1K = RINF;
    }

    // walk list i up to rank bound (at least st[i] entries, which doubles up
    // to MIN_STEPS): find its next upper or critical cofacet, or leave a lower
    // bound; at the horizon, move the horizon if the walk has to continue
    // beyond it
    void refine_list(Stream& s, int i, rank_t bound) {
        const int v = s.v[i];
        {
            const uint32_t pos = s.pos[i], end = nl_off[v + 1];
            const uint32_t m = pos + s.st[i] < end ? pos + s.st[i] : end - 1;
            if (pos < end) bound = std::max(bound, (rank_t)(nl[m] >> 32));
            s.st[i] = (uint16_t)std::min(2 * s.st[i], MIN_STEPS);
        }
        for (;;) {
            if (walk_list(s, i, bound, nl_off[v + 1])) return;
            s.cC[i] = -1;
            if (deg_srt[v] == deg_tot[v]) {
                s.cK[i] = RINF;
                return;
            }
            if (bound < (rank_t)E) {
                s.cK[i] = (rank_t)E;
                return;
            }
            assert(lazy && s.q == 2);
            extend_horizon();
        }
    }
    // walk list i over the sorted entries before end; false if end is reached
    bool walk_list(Stream& s, int i, rank_t bound, const uint32_t end) {
        uint32_t pos = s.pos[i];
        const int v = s.v[i];
        if (s.q == 2) {
            const int o = s.v[1 - i];
            const rank_t* ro = row(o);
            for (; pos < end; ++pos) {
                const uint64_t x = nl[pos];
                const rank_t K = (rank_t)(x >> 32);
                if (K > bound) {
                    s.pos[i] = pos;
                    s.cK[i] = K;
                    s.cC[i] = -1;
                    return true;
                }
                WORK(group2_visits);
                const int w = (int)(x & 0xffff);
                if (ro[w] >= K) continue;  // maximal edge is {o, w}
                const int p = (int)((x >> 16) & 0xffff) - 1;
                assert(p == partner[K]);
                uint8_t t;
                if (p == o)
                    t = UPPER;
                else {
                    if (ro[p] < K) {
                        WORK(lower_skipped);
#ifndef NDEBUG
                        check_type(v, o, w, LOWER);
#endif
                        continue;
                    }
                    WORK(classify_scans);
                    const rank_t *rv = row(v), *rw = row(w);
                    int f = witness_walk(o, p, K, rv, rw, nullptr);
                    if (f < 0) f = any3(ro, rv, rw, p + 1, o, K);
                    if (f) {
                        WORK(lower_skipped);
#ifndef NDEBUG
                        check_type(v, o, w, LOWER);
#endif
                        continue;
                    }
                    t = CRITICAL;
                }
#ifndef NDEBUG
                check_type(v, o, w, (CellType)t);
#endif
                int32_t x0 = s.v[0], x1 = s.v[1], x2 = w;
                if (w < x0) x2 = x1, x1 = x0, x0 = w;
                else if (w < x1) x2 = x1, x1 = w;
                const index_t c = B(x0, 1) + B(x1, 2) + B(x2, 3);
                if (K == s.sK && c <= s.sC) continue;
                s.pos[i] = pos + 1;
                s.cK[i] = K;
                s.cC[i] = c;
                s.cw[i] = w;
                s.ct[i] = t;
                return true;
            }
        } else {
            int32_t tau[MAXV], res[MAXV];
            const rank_t* rows[MAXV];
            for (int j = 0, k = 0; j < s.q; ++j) {
                rows[j] = row(s.v[j]);
                if (j != i) res[k++] = s.v[j];
            }
            for (; pos < end; ++pos) {
                const uint64_t x = nl[pos];
                const rank_t K = (rank_t)(x >> 32);
                if (K > bound) {
                    s.pos[i] = pos;
                    s.cK[i] = K;
                    s.cC[i] = -1;
                    return true;
                }
                WORK(group2_visits);
                const int w = (int)(x & 0xffff);
                bool top = true;
                for (int j = 0; j < s.q && top; ++j)
                    if (j != i) top = rows[j][w] < K;
                if (!top) continue;
                const CellType t = classify(res, s.q - 1, K, v, w, (int)((x >> 16) & 0xffff) - 1);
                if (t == LOWER) {
                    WORK(lower_skipped);
                    continue;
                }
                const index_t c = cns_with(s.v, s.q, w, tau);
                if (K == s.sK && c <= s.sC) continue;
                s.pos[i] = pos + 1;
                s.cK[i] = K;
                s.cC[i] = c;
                s.cw[i] = w;
                s.ct[i] = t;
                return true;
            }
        }
        s.pos[i] = end;
        return false;
    }

    inline void refresh(Stream& s) {
        rank_t hK = s.g1K;
        index_t hC = s.g1C;
        int8_t src = -1;
        for (int i = 0; i < s.q; ++i)
            if (key_less(s.cK[i], s.cC[i], hK, hC)) {
                hK = s.cK[i];
                hC = s.cC[i];
                src = (int8_t)i;
            }
        s.hK = hK;
        s.hC = hC;
        s.hsrc = src;
    }

    // the exact head of s has been used: move past it
    inline void consume(Stream& s) {
        if (s.hsrc < 0) {
            if (s.g1 >= 0) scan_group1(s);
            else s.g1K = RINF;
        } else {
            const int i = s.hsrc;
            s.cK[i] = list_head(s.v[i], s.pos[i]);
            s.cC[i] = -1;
        }
        refresh(s);
    }

    // resolve the lower bounds of s up to rank bound, and not beyond an exact
    // key of s itself
    inline void refine(Stream& s, rank_t bound) {
        for (int i = 0; i < s.q; ++i)
            if (s.cC[i] >= 0) bound = std::min(bound, s.cK[i]);
        bound = std::min(bound, s.g1K);
        if (bound < (rank_t)E) {
            for (int i = 0; i < s.q; ++i)
                if (s.cC[i] < 0 && s.cK[i] != RINF && s.cK[i] <= bound) refine_list(s, i, bound);
        } else {
            // The walk may have to move the horizon: walk the list with the
            // smallest lower bound first, and only as far as the other keys of s.
            for (;;) {
                int lo = -1;
                for (int i = 0; i < s.q; ++i)
                    if (s.cC[i] < 0 && s.cK[i] != RINF && (lo < 0 || s.cK[i] < s.cK[lo])) lo = i;
                if (lo < 0 || s.cK[lo] > bound) break;
                rank_t b = bound;
                for (int i = 0; i < s.q; ++i)
                    if (i != lo) b = std::min(b, s.cK[i]);
                if (s.cK[lo] > b) break;  // an exact key of s comes first
                refine_list(s, lo, b);
            }
        }
        refresh(s);
    }

    // set up s as the stream for the coboundary of rho, restricted to keys >
    // (sK, sC); g1start: first vertex to consider in the step of rho; steps:
    // number of entries of the first walk of each list
    inline void init_stream(Stream& s, const int32_t* v, int q, rank_t R, rank_t sK, index_t sC, int g1start, int ap,
                            int steps) {
        std::memcpy(s.v, v, sizeof(int32_t) * q);
        s.q = q;
        s.R = R;
        s.sK = sK;
        s.sC = sC;
        s.g1K = RINF;
        s.g1C = -1;
        s.ncs = -1;
        s.ap = ap;
        s.g1 = (sK <= R && partner[R] >= 0) ? g1start : -1;
        if (s.g1 >= 0) {
            WORK(group1_scans);
            scan_group1(s);
        }
        const rank_t lb = std::max<rank_t>(sK, R + 1);
        for (int i = 0; i < q; ++i) {
            s.pos[i] = list_start(v[i], R, lb);
            s.cK[i] = list_head(v[i], s.pos[i]);
            s.cC[i] = -1;
            s.st[i] = (uint16_t)steps;
        }
        refresh(s);
    }
    // new stream in the pool; -1 if it has no cofacet above its floor
    int make_stream(const int32_t* v, int q, rank_t R, rank_t sK, index_t sC, int g1start = 0, int ap = -1,
                    int steps = MIN_STEPS) {
        WORK(streams);
        if (npool == pool.size()) pool.emplace_back();
        Stream& s = pool[npool++];
        init_stream(s, v, q, R, sK, sC, g1start, ap, steps);
#ifndef NDEBUG
        dbg_init(dbg, (int)npool - 1, v, q, sK, sC);
        dbg_head(dbg, (int)npool - 1, s);
#endif
        if (s.hK == RINF) {
            --npool;
            return -1;
        }
        return (int)npool - 1;
    }

    struct HeapEntry {
        rank_t K;
        int32_t id;
        index_t C;
    };
    struct HeapCmp {
        bool operator()(const HeapEntry& a, const HeapEntry& b) const { return key_less(b.K, b.C, a.K, a.C); }
    };

    // Priority queue of stream heads: a radix heap on the rank K, since within a
    // column keys are never pushed below the last popped key. Bucket i > 0 holds
    // keys whose highest bit differing from the base `last` is bit i - 1; bucket
    // 0 holds keys equal to it, as a binary heap on the CNS index. Peeking can
    // raise the base above the last popped key; keys pushed below the base go to
    // the small binary heap `low`, which then holds the minimum.
    struct RadixHeap {
        std::vector<HeapEntry> b[33];
        std::vector<HeapEntry> low;
        rank_t last = 0;
        size_t sz = 0;
        static inline int bucket(rank_t k, rank_t last) {
            return k == last ? 0 : 32 - __builtin_clz((uint32_t)(k ^ last));
        }
        void clear() {
            for (int i = 0; i < 33; ++i) b[i].clear();
            low.clear();
            last = 0;
            sz = 0;
        }
        bool empty() const { return sz == 0; }
        size_t size() const { return sz; }
        void push(const HeapEntry& e) {
            if (e.K < last) {
                low.push_back(e);
                std::push_heap(low.begin(), low.end(), HeapCmp());
                ++sz;
                return;
            }
            const int i = bucket(e.K, last);
            b[i].push_back(e);
            if (!i) std::push_heap(b[0].begin(), b[0].end(), HeapCmp());
            ++sz;
        }
        // the minimal entry (non-empty heap)
        const HeapEntry& top() {
            if (!low.empty()) return low.front();
            if (b[0].empty()) {
                int i = 1;
                while (b[i].empty()) ++i;
                rank_t m = b[i][0].K;
                for (const HeapEntry& e : b[i]) m = std::min(m, e.K);
                last = m;
                for (const HeapEntry& e : b[i]) {
                    const int j = bucket(e.K, last);
                    b[j].push_back(e);
                }
                b[i].clear();
                std::make_heap(b[0].begin(), b[0].end(), HeapCmp());
            }
            return b[0].front();
        }
        int pop() {
            if (!low.empty()) {
                std::pop_heap(low.begin(), low.end(), HeapCmp());
                const int id = low.back().id;
                low.pop_back();
                --sz;
                return id;
            }
            top();
            std::pop_heap(b[0].begin(), b[0].end(), HeapCmp());
            const int id = b[0].back().id;
            b[0].pop_back();
            --sz;
            return id;
        }
    };

    // ------------------------------------------------------------------
    // Reduction of one dimension
    // ------------------------------------------------------------------
    struct Hash {
        std::vector<index_t> keys;
        std::vector<int32_t> vals;
        size_t mask = 0, count = 0;
        void init(size_t cap) {
            size_t c = 16;
            while (c < 2 * cap + 16) c <<= 1;
            keys.assign(c, -1);
            vals.assign(c, 0);
            mask = c - 1;
            count = 0;
        }
        static inline size_t h(index_t k) { return (size_t)((uint64_t)k * 0x9E3779B97F4A7C15ull >> 20); }
        int32_t get(index_t k) const {
            for (size_t i = h(k) & mask;; i = (i + 1) & mask) {
                if (keys[i] == k) return vals[i];
                if (keys[i] == -1) return -1;
            }
        }
        void put(index_t k, int32_t v) {
            if (2 * (count + 1) > keys.size()) {
                std::vector<index_t> ok;
                std::vector<int32_t> ov;
                ok.swap(keys);
                ov.swap(vals);
                init(ok.size());
                for (size_t i = 0; i < ok.size(); ++i)
                    if (ok[i] != -1) put(ok[i], ov[i]);
            }
            size_t i = h(k) & mask;
            while (keys[i] != -1 && keys[i] != k) i = (i + 1) & mask;
            if (keys[i] == -1) ++count;
            keys[i] = k;
            vals[i] = v;
        }
    };

    // With the horizon, a column of dimension 1 that appears while the horizon
    // moves invalidates the reduction so far: stop, and reduce again.
    size_t crit_limit = SIZE_MAX;

    // ------------------------------------------------------------------
    // Dimension 1: following a working column edge by edge
    // ------------------------------------------------------------------
    // The working column f of a column of dimension 1 is a set of edges. Suppose that its
    // coboundary is 0 on the triangles of all steps before that of the edge e = {a, b} of rank K,
    // so that f is a cocycle of the clique complex of the earlier edges, and let p be the smallest
    // common earlier neighbour of a and b.
    // 1. The apparent cofacet e + {p} has the coefficient f(e) + f(ap) + f(bp). If it is 1, the
    //    reduction by this apparent cofacet adds e to f. (In the first step of a sweep the streams
    //    may have dealt with some triangles already. Their coefficients are 0 then, and e can be
    //    in f.)
    // 2. The other triangles of the step are e + {w} for the common earlier neighbours w of a and
    //    b, in increasing order of w, with the coefficient c(w) = f(e) + f(aw) + f(bw). If w and x
    //    are joined by an earlier edge, then c(w) = c(x), because the coboundary of f is 0 on the
    //    earlier triangles {a, w, x} and {b, w, x}. So the first w with c(w) = 1 has no neighbour
    //    below it among the common earlier neighbours of a and b, and it is not p: the triangle
    //    e + {w} is critical. It is the pivot of the column unless another column owns it; then
    //    the reduction column of that column is added to f, which leaves the coefficients before
    //    e + {w} as they are, and the search goes on behind w.
    // All edges of f are earlier edges or e, so a step with no edge of f at a or b changes nothing.
    struct Sweep {
        std::vector<uint64_t> F;        // the working column: bit w of row v is set iff {v, w} is in it
        std::vector<int32_t> deg;       // number of edges of the working column at each vertex
        std::vector<int32_t> rows;      // rows of F written in this sweep
        std::vector<uint8_t> inrows;
        // The graph of the earlier edges, row by row and only where it is asked for: row v of G holds
        // the first gcount[v] entries of the neighbour list of v, which is sorted by rank.
        std::vector<uint64_t> G;
        std::vector<uint32_t> gcount;
        std::vector<int32_t> glo, ghi;  // range of the words of row v that have ever been nonzero
#ifndef NDEBUG
        index_t dbg_done = -1;          // first step: the triangles with index <= dbg_done are dealt with
#endif
    };
    long long sweep_after = SWEEP_AFTER;  // streams of a column before the sweep takes over (-1: never)

    // is {u, v} in the working column? (Fu: row u of F)
    static inline bool sweep_has(const uint64_t* Fu, int v) { return ((Fu[v >> 6] >> (v & 63)) & 1) != 0; }
    // add the edge {u, v} to the working column, or remove it
    inline void sweep_flip(Sweep& S, int u, int v) const {
        WORK(sweep_flips);
        uint64_t& x = S.F[(size_t)u * W + (v >> 6)];
        const uint64_t m = (uint64_t)1 << (v & 63);
        x ^= m;
        const int d = (x & m) ? 1 : -1;
        S.deg[u] += d;
        S.deg[v] += d;
        S.F[(size_t)v * W + (u >> 6)] ^= (uint64_t)1 << (u & 63);
        if (!S.inrows[u]) S.inrows[u] = 1, S.rows.push_back(u);
        if (!S.inrows[v]) S.inrows[v] = 1, S.rows.push_back(v);
    }
    // row v of G as the set of the first cnt neighbours in the list of v
    inline const uint64_t* sweep_row(Sweep& S, int v, uint32_t cnt) const {
        uint64_t* row = &S.G[(size_t)v * W];
        uint32_t c = S.gcount[v];
        if (c == cnt) return row;
        const uint64_t* list = &nl[nl_off[v]];
        WORK_ADD(sweep_graph, c < cnt ? cnt - c : c - cnt);
        if (c < cnt) {
            int lo = S.glo[v], hi = S.ghi[v];
            for (; c < cnt; ++c) {
                const int w = (int)(list[c] & 0xffff);
                row[w >> 6] |= (uint64_t)1 << (w & 63);
                lo = std::min(lo, w >> 6);
                hi = std::max(hi, w >> 6);
            }
            S.glo[v] = lo;
            S.ghi[v] = hi;
        } else
            while (c > cnt) {
                const int w = (int)(list[--c] & 0xffff);
                row[w >> 6] &= ~((uint64_t)1 << (w & 63));
            }
        S.gcount[v] = cnt;
        return row;
    }
    // row v of G holds the first cnt neighbours in the list of v, and w is the next one: add it
    inline void sweep_row_next(Sweep& S, int v, int w, uint32_t cnt) const {
        if (S.gcount[v] != cnt) return;
        WORK(sweep_graph);
        S.G[(size_t)v * W + (w >> 6)] |= (uint64_t)1 << (w & 63);
        S.glo[v] = std::min(S.glo[v], w >> 6);
        S.ghi[v] = std::max(S.ghi[v], w >> 6);
        S.gcount[v] = cnt + 1;
    }
    // row x of G as the set of the neighbours of x through edges of rank < K
    inline const uint64_t* sweep_row_at(Sweep& S, int x, rank_t K) const {
        const uint64_t* list = &nl[nl_off[x]];
        const uint32_t deg = nl_off[x + 1] - nl_off[x], c = S.gcount[x];
        if ((c == deg || (rank_t)(list[c] >> 32) >= K) && (c == 0 || (rank_t)(list[c - 1] >> 32) < K))
            return &S.G[(size_t)x * W];
        return sweep_row(S, x, (uint32_t)(std::lower_bound(list, list + deg, (uint64_t)K << 32) - list));
    }
    void sweep_graph_init(Sweep& S) const {
        if (!S.G.empty()) return;
        S.G.assign((size_t)n * W, 0);
        S.gcount.assign(n, 0);
        S.glo.assign(n, W);
        S.ghi.assign(n, -1);
    }
    // f := the simplices of vlist that occur an odd number of times
    void sweep_load(Sweep& S, std::vector<std::pair<index_t, uint32_t>>& vlist, const std::vector<int32_t>& vbuf) const {
        WORK(sweeps);
        sweep_graph_init(S);
        if (S.F.empty()) {
            S.F.assign((size_t)n * W, 0);
            S.deg.assign(n, 0);
            S.inrows.assign(n, 0);
        }
        for (int u : S.rows) {
            std::fill(S.F.begin() + (size_t)u * W, S.F.begin() + (size_t)(u + 1) * W, (uint64_t)0);
            S.deg[u] = 0;
            S.inrows[u] = 0;
        }
        S.rows.clear();
        std::sort(vlist.begin(), vlist.end());
        for (size_t t = 0; t < vlist.size();) {
            size_t u = t;
            while (u < vlist.size() && vlist[u].first == vlist[t].first) ++u;
            if ((u - t) & 1) {
                const uint32_t at = vlist[t].second;
                sweep_flip(S, vbuf[(size_t)at * 2], vbuf[(size_t)at * 2 + 1]);
            }
            t = u;
        }
    }
    // the working column as a list: every edge once
    void sweep_support(const Sweep& S, std::vector<std::pair<index_t, uint32_t>>& vlist, std::vector<int32_t>& vbuf,
                       std::vector<rank_t>& vbufr) const {
        vlist.clear();
        vbuf.clear();
        vbufr.clear();
        for (int u : S.rows) {
            const uint64_t* Fu = &S.F[(size_t)u * W];
            for (int s = u >> 6; s < W; ++s) {
                uint64_t bits = Fu[s];
                if (s == (u >> 6)) bits &= ~(((uint64_t)2 << (u & 63)) - 1);
                for (; bits; bits &= bits - 1) {
                    const int v = s * 64 + ctz64(bits);
                    vlist.push_back({B(u, 1) + B(v, 2), (uint32_t)vbufr.size()});
                    vbuf.push_back(u);
                    vbuf.push_back(v);
                    vbufr.push_back(rk(u, v));
                }
            }
        }
    }
    // Does f have an edge at a vertex with edges beyond the horizon? If not, every triangle that
    // contains an edge of f lies below the horizon, and the coboundary of f is 0.
    bool sweep_open(const Sweep& S) const {
        for (int u : S.rows)
            if (S.deg[u] && deg_srt[u] != deg_tot[u]) return true;
        return false;
    }
    // The step of the edge e = {a, b} of rank K, which has a common earlier neighbour, with an edge
    // of f at a or b: rule 1, and whether c(w) = 1 for some w. The earlier edges at a and at b are
    // the first ca and cb entries of the neighbour lists. first: the first step of a sweep.
    inline bool sweep_step(Sweep& S, rank_t K, uint32_t ca, uint32_t cb, bool first) const {
        const int a = elo[K], b = ehi[K], p = partner[K];
        const uint64_t *Fa = &S.F[(size_t)a * W], *Fb = &S.F[(size_t)b * W];
        bool fe = sweep_has(Fa, b);
        assert(!fe || first);
        (void)first;
        if (fe != (sweep_has(Fa, p) != sweep_has(Fb, p))) {
            WORK(apparent_reductions);
            sweep_flip(S, a, b);
            fe = !fe;
        }
        // If f has no edge at b, then f(e) = 0 and c(w) = f(aw), and the question is whether a
        // neighbour of a in f is an earlier neighbour of b.
        uint64_t any = 0;
        if (!S.deg[b]) {
            WORK(sweep_half);
            const uint64_t* Gb = sweep_row(S, b, cb);
            for (int t = S.glo[b]; t <= S.ghi[b]; ++t) any |= Fa[t] & Gb[t];
        } else if (!S.deg[a]) {
            WORK(sweep_half);
            const uint64_t* Ga = sweep_row(S, a, ca);
            for (int t = S.glo[a]; t <= S.ghi[a]; ++t) any |= Fb[t] & Ga[t];
        } else {
            const uint64_t *Ga = sweep_row(S, a, ca), *Gb = sweep_row(S, b, cb);
            const uint64_t inv = fe ? ~(uint64_t)0 : 0;
            const int wl = std::max(S.glo[a], S.glo[b]), wh = std::min(S.ghi[a], S.ghi[b]);
            for (int t = wl; t <= wh; ++t) any |= Ga[t] & Gb[t] & (Fa[t] ^ Fb[t] ^ inv);
        }
#ifndef NDEBUG
        {
            // the same by the definition, with the earlier edges from the ranks
            bool c = false;
            for (int w = 0; w < n; ++w)
                if (w != a && w != b && rk(a, w) < K && rk(b, w) < K && (fe != (sweep_has(Fa, w) != sweep_has(Fb, w))))
                    c = true;
            assert(c == (any != 0));
        }
#endif
        return any != 0;
    }
    // the first w > after with c(w) = 1 in the step of the edge of rank K, or -1
    inline int sweep_next(Sweep& S, rank_t K, uint32_t ca, uint32_t cb, int after) const {
        const int a = elo[K], b = ehi[K];
        const uint64_t *Fa = &S.F[(size_t)a * W], *Fb = &S.F[(size_t)b * W];
        const uint64_t *Ga = sweep_row(S, a, ca), *Gb = sweep_row(S, b, cb);
        const uint64_t inv = sweep_has(Fa, b) ? ~(uint64_t)0 : 0;
        const int wl = std::max(S.glo[a], S.glo[b]), wh = std::min(S.ghi[a], S.ghi[b]);
        const int ta = after < 0 ? -1 : after >> 6;
        for (int t = std::max(wl, ta); t <= wh; ++t) {
            uint64_t d = Ga[t] & Gb[t] & (Fa[t] ^ Fb[t] ^ inv);
            if (t == ta) d &= ~(((uint64_t)2 << (after & 63)) - 1);
            if (d) return t * 64 + ctz64(d);
        }
        return -1;
    }
    // index of the triangle e + {w} for the edge e of rank K; w is the first vertex with c(w) = 1
    inline index_t sweep_triangle(const Sweep& S, rank_t K, int w, bool first) const {
        WORK(sweep_tests);
        int32_t x0 = elo[K], x1 = ehi[K], x2 = w;
        if (w < x0) x2 = x1, x1 = x0, x0 = w;
        else if (w < x1) x2 = x1, x1 = w;
        const index_t C = B(x0, 1) + B(x1, 2) + B(x2, 3);
#ifndef NDEBUG
        const int32_t tri[3] = {x0, x1, x2};
        assert(brute_key(tri, 3) == K && brute_type(tri, 3) == CRITICAL);
        assert(!first || C > S.dbg_done);
#endif
        (void)S;
        (void)first;
        return C;
    }

    Sweep sw;
    enum SweepResult { SWEEP_PIVOT, SWEEP_NONE, SWEEP_RESTART };
    // Continue the reduction of a column of dimension 1 edge by edge. On entry the working column
    // is given by vlist (simplices with odd multiplicity), and its coboundary is 0 on every
    // triangle whose maximal edge has rank < K0.
    // SWEEP_PIVOT: the pivot is (pK, pC), and vlist, vbuf and vbufr hold the working column, each
    // edge once. SWEEP_NONE: the column has no pivot. SWEEP_RESTART: the horizon moved and new
    // columns appeared (see crit_limit).
    SweepResult sweep_column(rank_t K0, std::vector<std::pair<index_t, uint32_t>>& vlist, std::vector<int32_t>& vbuf,
                             std::vector<rank_t>& vbufr, const Hash& pivots, const std::vector<int32_t>& v_verts,
                             const std::vector<int32_t>& col_vstart, rank_t& pK, index_t& pC) {
        Sweep& S = sw;
        sweep_load(S, vlist, vbuf);
        npool = 0;  // the streams of the column are given up
        for (rank_t K = K0;; ++K) {
            while ((size_t)K == E) {
                if (bdone == NB || !sweep_open(S)) return SWEEP_NONE;
                extend_horizon();
                if (crit_edges.size() > crit_limit) return SWEEP_RESTART;
            }
            const int a = elo[K], b = ehi[K];
            WORK(sweep_steps);
            if (partner[K] < 0 || !(S.deg[a] | S.deg[b])) continue;  // no triangle, or no edge of f at a or b
            WORK(sweep_touched);
            const uint32_t ca = epos[2 * (size_t)K] - nl_off[a], cb = epos[2 * (size_t)K + 1] - nl_off[b];
            if (sweep_step(S, K, ca, cb, K == K0))
                for (int w = -1; (w = sweep_next(S, K, ca, cb, w)) >= 0;) {
                    const index_t C = sweep_triangle(S, K, w, K == K0);
                    const int32_t j = pivots.get(C);
                    if (j < 0) {
                        sweep_support(S, vlist, vbuf, vbufr);
                        pK = K;
                        pC = C;
                        return SWEEP_PIVOT;
                    }
                    WORK(collisions);
                    for (int32_t i = col_vstart[j]; i < col_vstart[j + 1]; ++i)
                        sweep_flip(S, v_verts[(size_t)i * 2], v_verts[(size_t)i * 2 + 1]);
                }
            // from the next step on, e is an earlier edge
            sweep_row_next(S, a, b, ca);
            sweep_row_next(S, b, a, cb);
        }
    }
#ifndef NDEBUG
    // A reduction column of dimension 1 with pivot (pK, pC), as m edges: its coboundary is 0 on
    // every triangle before the pivot and 1 on the pivot, which is critical (brute force over the
    // triangles that contain one of the edges).
    void dbg_check_cocycle(const int32_t* edges, size_t m, rank_t pK, index_t pC) const {
        std::vector<uint8_t> f((size_t)n * n, 0);
        for (size_t i = 0; i < m; ++i) {
            const int u = edges[2 * i], v = edges[2 * i + 1];
            assert(u < v && !f[(size_t)u * n + v]);
            f[(size_t)u * n + v] = f[(size_t)v * n + u] = 1;
        }
        bool pivot_seen = false;
        for (size_t i = 0; i < m; ++i)
            for (int w = 0; w < n; ++w) {
                int32_t tri[3] = {edges[2 * i], edges[2 * i + 1], w};
                if (w == tri[0] || w == tri[1]) continue;
                std::sort(tri, tri + 3);
                const rank_t K = brute_key(tri, 3);
                if (K == RINF) continue;
                const index_t C = cns_of(tri, 3, B);
                const int coefficient = f[(size_t)tri[0] * n + tri[1]] ^ f[(size_t)tri[0] * n + tri[2]] ^
                                        f[(size_t)tri[1] * n + tri[2]];
                if (K == pK && C == pC) {
                    assert(coefficient == 1 && brute_type(tri, 3) == CRITICAL);
                    pivot_seen = true;
                } else
                    assert(!coefficient || key_less(pK, pC, K, C));
            }
        assert(pivot_seen);
    }
#endif

    // ------------------------------------------------------------------
    // Dimension 2: following a working column edge by edge
    // ------------------------------------------------------------------
    // The working column f of a column of dimension 2 is a set of triangles. Suppose that its
    // coboundary is 0 on the tetrahedra of all steps before that of the edge e = {a, b} of rank K.
    // The tetrahedra of the step of e are e + {w, x} for the pairs w < x of common earlier
    // neighbours of a and b that are joined by an earlier edge, in increasing order of x and then of
    // w. Those with the same x are the children of the triangle e + {x} in the generation forest;
    // write low(x) for the set of these w. The coefficient of e + {w, x} in the coboundary of f is
    // c(w, x) = f(awx) + f(bwx) + f(abw) + f(abx). For each x with low(x) not empty, in increasing
    // order:
    // 1. The first child e + {min low(x), x} is the apparent cofacet of e + {x}. If its coefficient
    //    is 1, the reduction by this apparent cofacet adds e + {x} to f. This changes the
    //    coefficients of all children of e + {x} and of no tetrahedron before them.
    // 2. If w and w' in low(x) are joined by an earlier edge, then c(w, x) = c(w', x). Indeed,
    //    c(w, x) + c(w', x) + c(w, w') is the sum of the coboundary of f on the earlier tetrahedra
    //    {a, w, w', x} and {b, w, w', x}, which is 0, and c(w, w') = 0 because e + {w, w'} comes
    //    before the children of e + {x}. So the first w with c(w, x) = 1 has no neighbour below it
    //    in low(x), and it is not min low(x): the tetrahedron e + {w, x} is critical. It is the
    //    pivot of the column unless another column owns it; then the reduction column of that
    //    column is added to f, which leaves the coefficients before e + {w, x} as they are, and the
    //    search goes on behind w.
    // The children of e + {x} all have coefficient 0 unless f has a triangle at the edge {a, x} or
    // {b, x} or at e, and a triangle of f at e is the triangle of the column, was added in the step
    // of e, or was there when the sweep began in this step. So a step with no triangle of f at a or
    // b changes nothing, and in the other steps only these x are looked at.
    //
    // f is kept as one row of bits for every edge with a triangle of f: bit w of the row of {u, v}
    // says whether {u, v, w} is in f, so every triangle has a bit in three rows. The coefficients of
    // the children of e + {x} are then the bits of
    //     (row of {a, x} ^ row of {b, x} ^ row of e ^ f(abx)) & G[a] & G[b] & G[x]
    // below x, with f(abx) extended to a whole word and G as in the sweeps of dimension 1.
    struct Sweep2 {
        std::vector<int32_t> slot;   // per edge, by rank: the number of its row, or -1
        std::vector<uint64_t> T;     // the rows, W words each
        std::vector<int32_t> cnt;    // per row: the number of triangles of f at the edge
        std::vector<rank_t> used;    // the edge of each row
        std::vector<uint64_t> M;     // bit v of row u is set iff f has a triangle at the edge {u, v}
        std::vector<int32_t> mdeg;   // per vertex: the number of edges at it with a triangle of f
        std::vector<uint64_t> L, P;  // per step: the lune, and the vertices x to look at
        std::vector<uint64_t> zero;  // an empty row
#ifndef NDEBUG
        index_t dbg_done = -1;       // first step: the tetrahedra with index <= dbg_done are dealt with
#endif
    };
    inline const uint64_t* sweep2_row(const Sweep2& S, rank_t e) const {
        const int32_t s = S.slot[e];
        return s < 0 ? S.zero.data() : &S.T[(size_t)s * W];
    }
    // add the triangle {p, q, r} to f, or remove it, in the row of its edge {p, q} of rank e
    inline void sweep2_flip_at(Sweep2& S, rank_t e, int p, int q, int r) const {
        int32_t s = S.slot[e];
        if (s < 0) {
            s = (int32_t)S.used.size();
            if ((size_t)(s + 1) * W > S.T.size()) {
                S.T.resize(std::max((size_t)(s + 1) * W, 2 * S.T.size()), 0);
                S.cnt.resize(S.T.size() / W, 0);
            }
            S.slot[e] = s;
            S.used.push_back(e);
        }
        uint64_t& x = S.T[(size_t)s * W + (r >> 6)];
        const uint64_t m = (uint64_t)1 << (r & 63);
        x ^= m;
        if (x & m) {
            if (S.cnt[s]++) return;
        } else if (--S.cnt[s])
            return;
        // the edge has its first triangle of f, or has lost its last one
        S.M[(size_t)p * W + (q >> 6)] ^= (uint64_t)1 << (q & 63);
        S.M[(size_t)q * W + (p >> 6)] ^= (uint64_t)1 << (p & 63);
        const int d = S.cnt[s] ? 1 : -1;
        S.mdeg[p] += d;
        S.mdeg[q] += d;
    }
    // add the triangle {u, v, w} to f, or remove it; euv, euw, evw: the ranks of its edges
    inline void sweep2_flip(Sweep2& S, int u, int v, int w, rank_t euv, rank_t euw, rank_t evw) const {
        WORK(sweep_flips);
        sweep2_flip_at(S, euv, u, v, w);
        sweep2_flip_at(S, euw, u, w, v);
        sweep2_flip_at(S, evw, v, w, u);
    }
    inline void sweep2_flip(Sweep2& S, const int32_t* t) const {
        sweep2_flip(S, t[0], t[1], t[2], rk(t[0], t[1]), rk(t[0], t[2]), rk(t[1], t[2]));
    }
    // f := the simplices of vlist that occur an odd number of times
    void sweep2_load(Sweep& G, Sweep2& S, std::vector<std::pair<index_t, uint32_t>>& vlist,
                     const std::vector<int32_t>& vbuf) const {
        WORK(sweeps);
        WORK(sweeps2);
        assert(!lazy);  // all edges are ranked: the rows are numbered by rank
        sweep_graph_init(G);
        if (S.slot.empty()) {
            S.slot.assign(E, -1);
            S.M.assign((size_t)n * W, 0);
            S.mdeg.assign(n, 0);
            S.L.assign(W, 0);
            S.P.assign(W, 0);
            S.zero.assign(W, 0);
        }
        for (size_t i = 0; i < S.used.size(); ++i) {
            const rank_t e = S.used[i];
            S.slot[e] = -1;
            if (!S.cnt[i]) continue;  // the row is empty
            const int p = elo[e], q = ehi[e];
            S.M[(size_t)p * W + (q >> 6)] &= ~((uint64_t)1 << (q & 63));
            S.M[(size_t)q * W + (p >> 6)] &= ~((uint64_t)1 << (p & 63));
            S.mdeg[p] = S.mdeg[q] = 0;
            std::fill(S.T.begin() + i * W, S.T.begin() + (i + 1) * W, (uint64_t)0);
            S.cnt[i] = 0;
        }
        S.used.clear();
        std::sort(vlist.begin(), vlist.end());
        for (size_t t = 0; t < vlist.size();) {
            size_t u = t;
            while (u < vlist.size() && vlist[u].first == vlist[t].first) ++u;
            if ((u - t) & 1) sweep2_flip(S, &vbuf[(size_t)vlist[t].second * 3]);
            t = u;
        }
    }
    // the working column as a list: every triangle once, from the row of its two smallest vertices
    void sweep2_support(const Sweep2& S, std::vector<std::pair<index_t, uint32_t>>& vlist, std::vector<int32_t>& vbuf,
                        std::vector<rank_t>& vbufr) const {
        vlist.clear();
        vbuf.clear();
        vbufr.clear();
        for (size_t i = 0; i < S.used.size(); ++i) {
            if (!S.cnt[i]) continue;
            const rank_t e = S.used[i];
            const int u = elo[e], v = ehi[e];
            assert(u < v);
            const uint64_t* Tuv = &S.T[i * W];
            const rank_t *ru = row(u), *rv = row(v);
            for (int s = v >> 6; s < W; ++s) {
                uint64_t bits = Tuv[s];
                if (s == (v >> 6)) bits &= ~(((uint64_t)2 << (v & 63)) - 1);
                for (; bits; bits &= bits - 1) {
                    const int w = s * 64 + ctz64(bits);
                    vlist.push_back({B(u, 1) + B(v, 2) + B(w, 3), (uint32_t)vbufr.size()});
                    vbuf.push_back(u);
                    vbuf.push_back(v);
                    vbuf.push_back(w);
                    vbufr.push_back(std::max(e, std::max(ru[w], rv[w])));
                }
            }
        }
    }
    // index of the tetrahedron {a, b, w, x} with a < b and w < x
    inline index_t sweep2_index(int a, int b, int w, int x, int32_t* v) const {
        const int32_t p[2] = {a, b}, r[2] = {w, x};
        int i = 0, j = 0, k = 0;
        while (i < 2 && j < 2) v[k++] = p[i] < r[j] ? p[i++] : r[j++];
        while (i < 2) v[k++] = p[i++];
        while (j < 2) v[k++] = r[j++];
        return B(v[0], 1) + B(v[1], 2) + B(v[2], 3) + B(v[3], 4);
    }
    // The children of the triangle e + {x} in the step of the edge e = {a, b} of rank K: the first
    // w > after in low(x) with c(w, x) = 1, or -1. eax, ebx: the ranks of {a, x} and {b, x}; Gx: the
    // earlier neighbours of x; lo..hi: the words in which low(x) can have vertices. If m is given
    // (with after < 0), *m becomes min low(x), or stays -1 if low(x) is empty.
    inline int sweep2_scan(const Sweep2& S, rank_t K, int x, rank_t eax, rank_t ebx, const uint64_t* Gx, int lo,
                           int hi, int after, int* m) const {
        const uint64_t *Tab = sweep2_row(S, K), *Tax = sweep2_row(S, eax), *Tbx = sweep2_row(S, ebx);
        const uint64_t* L = S.L.data();
        const int xw = x >> 6, aw = after < 0 ? -1 : after >> 6;
        const uint64_t inv = ((Tab[xw] >> (x & 63)) & 1) ? ~(uint64_t)0 : 0;  // f(abx)
        for (int t = std::max(lo, aw); t <= hi; ++t) {
            uint64_t low = L[t] & Gx[t];
            if (t == xw) low &= ((uint64_t)1 << (x & 63)) - 1;
            if (t == aw) low &= ~(((uint64_t)2 << (after & 63)) - 1);
            if (!low) continue;
            if (m && *m < 0) *m = t * 64 + ctz64(low);
            const uint64_t c = (Tax[t] ^ Tbx[t] ^ Tab[t] ^ inv) & low;
            if (c) return t * 64 + ctz64(c);
        }
        return -1;
    }
    // The same while f has no triangle at e: then c(w, x) = f(awx) + f(bwx), and a triangle
    // {a, w, x} or {b, w, x} of f lies in an earlier step, so that w and x are joined by an earlier
    // edge. Hence the w in the lune below x with c(w, x) = 1 are the bits of the rows of {a, x}
    // and {b, x} that differ, and the row of x in G is not needed. Returns the first of them, or -1.
    inline int sweep2_scan_two(const Sweep2& S, int x, rank_t eax, rank_t ebx, int wl, int wh) const {
        const uint64_t *Tax = sweep2_row(S, eax), *Tbx = sweep2_row(S, ebx);
        const uint64_t* L = S.L.data();
        const int xw = x >> 6;
        for (int t = wl; t <= std::min(wh, xw); ++t) {
            uint64_t c = (Tax[t] ^ Tbx[t]) & L[t];
            if (t == xw) c &= ((uint64_t)1 << (x & 63)) - 1;
            if (c) return t * 64 + ctz64(c);
        }
        return -1;
    }
    // is w the smallest vertex of low(x)? (w is in low(x); lo: the first word in which low(x) can
    // have vertices)
    inline bool sweep2_first_child(const Sweep2& S, const uint64_t* Gx, int lo, int w) const {
        const uint64_t* L = S.L.data();
        const int ww = w >> 6;
        for (int t = lo; t < ww; ++t)
            if (L[t] & Gx[t]) return false;
        return !(L[ww] & Gx[ww] & (((uint64_t)1 << (w & 63)) - 1));
    }
#ifndef NDEBUG
    // is the triangle {u, v, w} in f? (All three rows have to agree.)
    bool dbg2_has(const Sweep2& S, int u, int v, int w) const {
        const int32_t x[3] = {u, v, w};
        int bits = 0;
        for (int i = 0; i < 3; ++i) {
            const uint64_t* r = sweep2_row(S, rk(x[i], x[(i + 1) % 3]));
            const int t = x[(i + 2) % 3];
            bits += (int)((r[t >> 6] >> (t & 63)) & 1);
        }
        assert(bits == 0 || bits == 3);
        return bits != 0;
    }
    // the common earlier neighbours of the two vertices of the edge of rank K
    std::vector<int> dbg2_lune(rank_t K) const {
        std::vector<int> A;
        for (int x = 0; x < n; ++x)
            if (x != elo[K] && x != ehi[K] && rk(elo[K], x) < K && rk(ehi[K], x) < K) A.push_back(x);
        return A;
    }
    // every tetrahedron of the step of the edge of rank K has coefficient 0 in the coboundary of f
    // (by the definition, with the earlier edges from the ranks)
    void dbg2_step_done(const Sweep2& S, rank_t K) const {
        const int a = elo[K], b = ehi[K];
        const std::vector<int> A = dbg2_lune(K);
        for (size_t i = 0; i < A.size(); ++i)
            for (size_t j = 0; j < i; ++j)
                if (rk(A[j], A[i]) < K)
                    assert(!(dbg2_has(S, a, A[j], A[i]) ^ dbg2_has(S, b, A[j], A[i]) ^ dbg2_has(S, a, b, A[j]) ^
                             dbg2_has(S, a, b, A[i])));
    }
#endif
    // The step of the edge e = {a, b} of rank K, which has a common earlier neighbour, with a
    // triangle of f at a or b. The earlier edges at a and at b are the first ca and cb entries of
    // the neighbour lists. first: the first step of a sweep. For a critical tetrahedron with
    // coefficient 1, owned(C) is called with its index: it adds the reduction column of the column
    // that owns the tetrahedron to f and returns true, or it returns false if no other column owns
    // it. Returns the index of that tetrahedron, the pivot, in the second case, and -1 if the step
    // ends without one.
    template <class Owned>
    index_t sweep2_step(Sweep& G, Sweep2& S, rank_t K, uint32_t ca, uint32_t cb, bool first, Owned&& owned) const {
        const int a = elo[K], b = ehi[K];
        const uint64_t *Ga = sweep_row(G, a, ca), *Gb = sweep_row(G, b, cb);
        const int wl = std::max(G.glo[a], G.glo[b]), wh = std::min(G.ghi[a], G.ghi[b]);
        uint64_t *L = S.L.data(), *P = S.P.data();
        // does f have a triangle at e?
        auto at_e = [&]() {
            const int32_t s = S.slot[K];
            return s >= 0 && S.cnt[s] != 0;
        };
        bool fe = at_e();
        // the vertices x to look at, in the words from t0 on: those with a triangle of f at {a, x} or
        // {b, x}, and all of the lune if f has a triangle at e
        auto parents = [&](int t0) {
            const uint64_t *Ma = &S.M[(size_t)a * W], *Mb = &S.M[(size_t)b * W];
            if (fe)
                for (int t = t0; t <= wh; ++t) P[t] = L[t];
            else
                for (int t = t0; t <= wh; ++t) P[t] = L[t] & (Ma[t] | Mb[t]);
        };
        {
            const uint64_t *Ma = &S.M[(size_t)a * W], *Mb = &S.M[(size_t)b * W];
            const uint64_t all = fe ? ~(uint64_t)0 : 0;
            uint64_t any = 0;
            for (int t = wl; t <= wh; ++t) {
                L[t] = Ga[t] & Gb[t];
                any |= P[t] = L[t] & (Ma[t] | Mb[t] | all);
            }
            if (!any) return -1;
        }
        const rank_t *ra = row(a), *rb = row(b);
        (void)first;
        for (int t = wl; t <= wh; ++t) {
            uint64_t bits = P[t];
            while (bits) {
                const int x = t * 64 + ctz64(bits);
                bits &= bits - 1;
                const rank_t eax = ra[x], ebx = rb[x];
                WORK(sweep2_rows);
                const uint64_t* Gx;
                int lo, hi, m = -1, w;
                if (!fe) {
                    w = sweep2_scan_two(S, x, eax, ebx, wl, wh);
                    if (w < 0) continue;  // all children of e + {x} have coefficient 0
                    Gx = sweep_row_at(G, x, K);
                    lo = std::max(wl, G.glo[x]), hi = std::min(std::min(wh, G.ghi[x]), t);
                    assert((Gx[w >> 6] >> (w & 63)) & 1);
                    if (sweep2_first_child(S, Gx, lo, w)) m = w;
                } else {
                    Gx = sweep_row_at(G, x, K);
                    lo = std::max(wl, G.glo[x]), hi = std::min(std::min(wh, G.ghi[x]), t);
                    w = sweep2_scan(S, K, x, eax, ebx, Gx, lo, hi, -1, &m);
                    if (w < 0) continue;  // e + {x} has no children, or all of them have coefficient 0
                }
                int32_t tet[4];
                if (w == m) {
                    // rule 1: the first child of e + {x} has coefficient 1
                    WORK(apparent_reductions);
                    WORK(sweep2_rule1);
#ifndef NDEBUG
                    {
                        int32_t tri[3] = {a, b, x};
                        std::sort(tri, tri + 3);
                        const index_t C = sweep2_index(a, b, m, x, tet);
                        assert(brute_key(tri, 3) == K && brute_type(tri, 3) == LOWER);
                        assert(brute_key(tet, 4) == K && brute_type(tet, 4) == UPPER);
                        assert(!first || C > S.dbg_done);
                    }
#endif
                    sweep2_flip(S, a, b, x, K, eax, ebx);
                    w = sweep2_scan(S, K, x, eax, ebx, Gx, lo, hi, m, nullptr);
                }
                while (w >= 0) {
                    // rule 2: e + {w, x} is critical
                    WORK(sweep_tests);
                    const index_t C = sweep2_index(a, b, w, x, tet);
                    assert(brute_key(tet, 4) == K && brute_type(tet, 4) == CRITICAL);
                    assert(!first || C > S.dbg_done);
                    if (!owned(C)) return C;
                    WORK(sweep2_collisions);
                    w = sweep2_scan(S, K, x, eax, ebx, Gx, lo, hi, w, nullptr);
                }
                // f has changed: the vertices to look at behind x
                fe = at_e();
                parents(t);
                bits = P[t] & ~(((uint64_t)2 << (x & 63)) - 1);
            }
        }
        return -1;
    }

    Sweep2 sw2;
    // Continue the reduction of a column of dimension 2 edge by edge. On entry the working column
    // is given by vlist (simplices with odd multiplicity), and its coboundary is 0 on every
    // tetrahedron whose maximal edge has rank < K0.
    // SWEEP_PIVOT: the pivot is (pK, pC), and vlist, vbuf and vbufr hold the working column, each
    // triangle once. SWEEP_NONE: the column has no pivot.
    SweepResult sweep2_column(rank_t K0, std::vector<std::pair<index_t, uint32_t>>& vlist, std::vector<int32_t>& vbuf,
                              std::vector<rank_t>& vbufr, const Hash& pivots, const std::vector<int32_t>& v_verts,
                              const std::vector<int32_t>& col_vstart, rank_t& pK, index_t& pC) {
        Sweep& G = sw;
        Sweep2& S = sw2;
        sweep2_load(G, S, vlist, vbuf);
        npool = 0;  // the streams of the column are given up
#ifndef NDEBUG
        if (n <= 24)
            for (rank_t K = 0; K < K0; ++K) dbg2_step_done(S, K);
#endif
        for (rank_t K = K0; (size_t)K < E; ++K) {
            const int a = elo[K], b = ehi[K];
            WORK(sweep_steps);
            if (partner[K] < 0 || !(S.mdeg[a] | S.mdeg[b])) {  // no tetrahedron, or no triangle of f at a or b
#ifndef NDEBUG
                if (n <= 24) dbg2_step_done(S, K);
#endif
                continue;
            }
            WORK(sweep_touched);
            const uint32_t ca = epos[2 * (size_t)K] - nl_off[a], cb = epos[2 * (size_t)K + 1] - nl_off[b];
            const index_t C = sweep2_step(G, S, K, ca, cb, K == K0, [&](index_t C) {
                const int32_t j = pivots.get(C);
                if (j < 0) return false;
                WORK(collisions);
                for (int32_t i = col_vstart[j]; i < col_vstart[j + 1]; ++i) sweep2_flip(S, &v_verts[(size_t)i * 3]);
                return true;
            });
            if (C >= 0) {
                WORK(sweep2_pivots);
                sweep2_support(S, vlist, vbuf, vbufr);
                pK = K;
                pC = C;
                return SWEEP_PIVOT;
            }
#ifndef NDEBUG
            dbg2_step_done(S, K);
#endif
            // from the next step on, e is an earlier edge
            sweep_row_next(G, a, b, ca);
            sweep_row_next(G, b, a, cb);
        }
        return SWEEP_NONE;
    }
#ifndef NDEBUG
    // A reduction column of dimension 2 with pivot (pK, pC), as m triangles: its coboundary is 0 on
    // every tetrahedron before the pivot and 1 on the pivot, which is critical (brute force over
    // the tetrahedra that contain one of the triangles).
    void dbg_check_cocycle2(const int32_t* tris, size_t m, rank_t pK, index_t pC) const {
        std::vector<index_t> f(m);
        for (size_t i = 0; i < m; ++i) {
            assert(tris[3 * i] < tris[3 * i + 1] && tris[3 * i + 1] < tris[3 * i + 2]);
            f[i] = cns_of(&tris[3 * i], 3, B);
        }
        std::sort(f.begin(), f.end());
        assert(std::adjacent_find(f.begin(), f.end()) == f.end());
        bool pivot_seen = false;
        for (size_t i = 0; i < m; ++i)
            for (int w = 0; w < n; ++w) {
                int32_t tet[4] = {tris[3 * i], tris[3 * i + 1], tris[3 * i + 2], w};
                if (w == tet[0] || w == tet[1] || w == tet[2]) continue;
                std::sort(tet, tet + 4);
                const rank_t K = brute_key(tet, 4);
                if (K == RINF) continue;
                const index_t C = cns_of(tet, 4, B);
                int coefficient = 0;
                for (int k = 0; k < 4; ++k) {
                    int32_t tri[3];
                    for (int i2 = 0, j2 = 0; i2 < 4; ++i2)
                        if (i2 != k) tri[j2++] = tet[i2];
                    coefficient ^= (int)std::binary_search(f.begin(), f.end(), cns_of(tri, 3, B));
                }
                if (K == pK && C == pC) {
                    assert(coefficient == 1 && brute_type(tet, 4) == CRITICAL);
                    pivot_seen = true;
                } else
                    assert(!coefficient || key_less(pK, pC, K, C));
            }
        assert(pivot_seen);
    }
#endif
    // Are the long columns of simplices with q vertices reduced step by step? In dimension 2 only
    // if the graph is dense enough for bitset rows (see SWEEP2_DENSITY).
    bool sweeps_in(int q) const {
        if (sweep_after < 0) return false;
        if (q == 2) return true;
        return q == 3 && SWEEP_DIM >= 2 && (uint64_t)128 * Etot >= (uint64_t)SWEEP2_DENSITY * (uint64_t)n * (uint64_t)n;
    }

    void reduce_dimension(int dim, const std::vector<int32_t>& cv, const std::vector<rank_t>& cr,
                          const Hash& cleared, Hash& pivots) {
        {
            char t[64];
            snprintf(t, sizeof t, "persistence intervals in dim %d:\n", dim);
            out.str(t);
        }
        const int q = dim + 1;
        const size_t ncols = cr.size();
        const bool sweeps = sweeps_in(q);
        // reduction columns of the columns with a pivot: flattened simplices
        std::vector<int32_t> v_verts;
        std::vector<rank_t> v_rank;
        std::vector<int32_t> col_vstart(1, 0);  // stored column c: simplices [col_vstart[c], col_vstart[c+1])
        pivots.init(ncols);
        RadixHeap heap;
        auto hpush = [&](int id) { heap.push({pool[id].hK, id, pool[id].hC}); };
        auto hpop = [&]() { return heap.pop(); };
        std::vector<std::pair<index_t, uint32_t>> vlist;  // (cns, position in vbuf)
        std::vector<int32_t> vbuf;
        std::vector<rank_t> vbufr;
        for (size_t ci = ncols; ci-- > 0;) {
            const int32_t* sv = &cv[ci * q];
            const rank_t sr = cr[ci];
            if (dim >= 2 && cleared.get(cns_of(sv, q, B)) >= 0) continue;
            WORK(columns);
#ifndef NDEBUG
            // columns are critical cells (dimension 1: no common earlier neighbour, not in the MST)
            assert(q == 2 ? partner[sr] < 0 && !mst[sr] : brute_type(sv, q) == CRITICAL);
            assert(q == 2 ? sv[0] == elo[sr] && sv[1] == ehi[sr] : brute_key(sv, q) == sr);
            rank_t lastK = -1;
            index_t lastC = -1;
#endif
            npool = 0;
            heap.clear();
            vbuf.assign(sv, sv + q);
            vbufr.assign(1, sr);
            vlist.clear();
            vlist.push_back({cns_of(sv, q, B), 0});
            int id = make_stream(sv, q, sr, 0, -1);
            if (id >= 0) hpush(id);
            const value_t birth = elen[sr];
            bool first_pivot = true;
            for (;;) {
                // pop the minimal key with odd multiplicity
                bool found = false;
                rank_t pK = 0;
                index_t pC = 0;
                int32_t ptau[MAXV];
                uint8_t ptype = 0;
                while (!heap.empty()) {
                    const int s0 = hpop();
                    Stream& h = pool[s0];
                    if (h.hC < 0) {
                        if (sweeps && (long long)npool >= sweep_after) {
                            // The working column is large and a stream would have to be walked
                            // further: follow the column edge by edge instead. Every key in the
                            // heap has rank at least h.hK, so the coboundary of the working column
                            // is 0 on the cofacets of the earlier steps: on the upper and critical
                            // ones because the streams have passed them, and then on the lower
                            // ones as well, since the first cofacet with coefficient 1 is never
                            // lower.
#ifndef NDEBUG
                            (q == 2 ? sw.dbg_done : sw2.dbg_done) = h.hK == lastK ? lastC : -1;
#endif
                            const SweepResult r =
                                q == 2 ? sweep_column(h.hK, vlist, vbuf, vbufr, pivots, v_verts, col_vstart, pK, pC)
                                       : sweep2_column(h.hK, vlist, vbuf, vbufr, pivots, v_verts, col_vstart, pK, pC);
                            if (r == SWEEP_RESTART) return;
                            heap.clear();
                            if (r == SWEEP_PIVOT) {
                                found = true;
                                ptype = CRITICAL;
                            }
                            break;
                        }
                        // lower bound: walk only as far as the next stream requires
                        const rank_t bound = heap.empty() ? RINF - 1 : heap.top().K;
                        refine(h, bound);
#ifndef NDEBUG
                        dbg_head(dbg, s0, h);
#endif
                        if (h.hK != RINF) hpush(s0);
                        if (crit_edges.size() > crit_limit) return;
                        continue;
                    }
                    pK = h.hK;
                    pC = h.hC;
                    if (h.hsrc < 0) {
                        ptype = h.g1t;
                        cns_with(h.v, h.q, h.g1w, ptau);
                    } else {
                        ptype = h.ct[h.hsrc];
                        cns_with(h.v, h.q, h.cw[h.hsrc], ptau);
                    }
#ifndef NDEBUG
                    // exact heads leave the heap in filtration order
                    assert(key_less(lastK, lastC, pK, pC));
                    lastK = pK;
                    lastC = pC;
                    dbg_consume(dbg, s0, h, ptype);
#endif
                    int parity = 1;
                    WORK(heads);
                    consume(h);
#ifndef NDEBUG
                    dbg_head(dbg, s0, h);
#endif
                    if (h.hK != RINF) hpush(s0);
                    while (!heap.empty() && heap.top().K == pK && heap.top().C == pC) {
                        const int s1 = hpop();
                        parity ^= 1;
                        WORK(heads);
#ifndef NDEBUG
                        dbg_consume(dbg, s1, pool[s1], ptype);
#endif
                        consume(pool[s1]);
#ifndef NDEBUG
                        dbg_head(dbg, s1, pool[s1]);
#endif
                        if (pool[s1].hK != RINF) hpush(s1);
                    }
                    if (parity) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    out.inf(birth);
                    break;
                }
                const int32_t j = pivots.get(pC);
                if (j >= 0) {
                    WORK(collisions);
                    // add the stored reduction column of j; most of these
                    // streams are never popped, so their first walks are short
                    for (int32_t t = col_vstart[j]; t < col_vstart[j + 1]; ++t) {
                        const int32_t* xv = &v_verts[(size_t)t * q];
                        WORK(readds);
                        int nid = make_stream(xv, q, v_rank[t], pK, pC, 0, -1, FIRST_STEPS);
                        if (nid >= 0) hpush(nid);
                        vlist.push_back({cns_of(xv, q, B), (uint32_t)vbufr.size()});
                        vbuf.insert(vbuf.end(), xv, xv + q);
                        vbufr.push_back(v_rank[t]);
                    }
                    first_pivot = false;
                    continue;
                }
                if (ptype == UPPER) {
                    WORK(apparent_reductions);
                    // reduction by an apparent cofacet: add the coboundary of
                    // the apparent facet, which removes the minimal residual vertex
                    const int eu = elo[pK], ev = ehi[pK];
                    int32_t rho[MAXV];
                    int k = 0, mres = -1;
                    for (int i = 0; i < q + 1; ++i) {
                        if (mres < 0 && ptau[i] != eu && ptau[i] != ev) {
                            mres = ptau[i];
                            continue;
                        }
                        rho[k++] = ptau[i];
                    }
#ifndef NDEBUG
                    // the apparent facet: lower, in the step of rank pK, with first child ptau
                    assert(brute_key(rho, q) == pK && brute_type(ptau, q + 1) == UPPER);
                    assert(q == 2 ? partner[pK] == mres : brute_type(rho, q) == LOWER);
#endif
                    int nid = make_stream(rho, q, pK, pK, pC, mres + 1, mres);
                    if (nid >= 0) hpush(nid);
                    vlist.push_back({cns_of(rho, q, B), (uint32_t)vbufr.size()});
                    vbuf.insert(vbuf.end(), rho, rho + q);
                    vbufr.push_back(pK);
                    first_pivot = false;
                    continue;
                }
                // critical, new pivot
                if (first_pivot) WORK(emergent);
                WORK(pairs);
                const value_t death = elen[pK];
                if (death > birth) out.bar(birth, death);
                const int32_t col = (int32_t)col_vstart.size() - 1;
                pivots.put(pC, col);
                // store the reduction column, cancelling pairs
                std::sort(vlist.begin(), vlist.end());
                for (size_t t = 0; t < vlist.size();) {
                    size_t u = t;
                    while (u < vlist.size() && vlist[u].first == vlist[t].first) ++u;
                    if ((u - t) & 1) {
                        const uint32_t p = vlist[t].second;
                        v_verts.insert(v_verts.end(), &vbuf[(size_t)p * q], &vbuf[(size_t)p * q] + q);
                        v_rank.push_back(vbufr[p]);
                    }
                    t = u;
                }
                col_vstart.push_back((int32_t)v_rank.size());
#ifndef NDEBUG
                if (q == 2)
                    dbg_check_cocycle(&v_verts[(size_t)col_vstart[col] * 2],
                                      (size_t)(col_vstart[col + 1] - col_vstart[col]), pK, pC);
                else if (q == 3)
                    dbg_check_cocycle2(&v_verts[(size_t)col_vstart[col] * 3],
                                       (size_t)(col_vstart[col + 1] - col_vstart[col]), pK, pC);
#endif
                break;
            }
        }
    }

    // ------------------------------------------------------------------
    // Parallel forward pass (dim_max >= 2)
    // ------------------------------------------------------------------
    // the edge {a, b} joins the graph of earlier edges
    inline void add_edge(Fwd& f, int a, int b) const {
        f.g[(size_t)a * W + (b >> 6)] |= (uint64_t)1 << (b & 63);
        f.g[(size_t)b * W + (a >> 6)] |= (uint64_t)1 << (a & 63);
        f.wlo[a] = std::min(f.wlo[a], b >> 6);
        f.whi[a] = std::max(f.whi[a], b >> 6);
        f.wlo[b] = std::min(f.wlo[b], a >> 6);
        f.whi[b] = std::max(f.whi[b], a >> 6);
    }
    // partner and critical cells of the edge of rank r, from the graph of the edges before it
    void forward_edge(Fwd& f, size_t r) {
        const int a = elo[r], b = ehi[r];
        const int wl = std::max(f.wlo[a], f.wlo[b]), wh = std::min(f.whi[a], f.whi[b]);
        uint64_t* C = &f.scratch[0];
        int first = -1, cl = W, ch = -1;
        for (int t = wl; t <= wh; ++t) {
            uint64_t v = f.g[(size_t)a * W + t] & f.g[(size_t)b * W + t];
            C[t] = v;
            if (v) {
                if (first < 0) first = t * 64 + ctz64(v);
                if (cl > t) cl = t;
                ch = t;
            }
        }
        partner[r] = first;
        if (first >= 0) {
            f.cur = (rank_t)r;
            f.cur_lo = a;
            f.cur_hi = b;
            walk(f, C, cl, ch, 0);
        }
    }
    // The forward pass for the edges of ranks [r0, r1) with all threads. The
    // spanning forest is built first, in order. The threads then take chunks of
    // edges in increasing order; each thread keeps a graph of its own, to which it
    // adds the edges before a chunk, and collects the critical cells of the chunk,
    // which are joined in the order of the edges afterwards.
    void forward_parallel(size_t r0, size_t r1) {
        for (size_t r = r0; r < r1; ++r) {
            const int a = elo[r], b = ehi[r];
            const int ra = find(a), rb = find(b);
            mst[r] = 0;
            if (ra != rb) {
                uf[std::max(ra, rb)] = std::min(ra, rb);
                mst[r] = 1;
                --components;
                if (elen[r] != 0) out.bar(0, elen[r]);
            }
        }
        if (FT.empty()) FT.resize(threads);
        std::atomic<size_t> next(r0);
        team->run([&](int t) {
            Fwd& f = FT[t];
            if (f.g.empty()) {
                f.g.assign((size_t)W * n, 0);
                f.wlo.assign(n, W);
                f.whi.assign(n, -1);
                f.scratch.assign((size_t)(dim_max + 2) * W, 0);
                f.stack.assign(dim_max + 2, 0);
                f.loc_v.assign(dim_max + 2, {});
                f.loc_r.assign(dim_max + 2, {});
                f.out_v = &f.loc_v;
                f.out_r = &f.loc_r;
            }
            for (;;) {
                const size_t a = next.fetch_add(FWD_CHUNK);
                if (a >= r1) break;
                const size_t b = std::min(a + (size_t)FWD_CHUNK, r1);
                for (size_t r = f.gpos; r < a; ++r) add_edge(f, elo[r], ehi[r]);
                f.marks.push_back(a);
                for (int d = 2; d <= dim_max; ++d) f.marks.push_back(f.loc_r[d].size());
                for (size_t r = a; r < b; ++r) {
                    forward_edge(f, r);
                    add_edge(f, elo[r], ehi[r]);
                }
                f.gpos = b;
            }
        });
        struct Piece {
            size_t first;
            int t;
            size_t k;
        };
        std::vector<Piece> pieces;
        const size_t stride = (size_t)dim_max;  // the first rank of the chunk, and a size for each dimension 2..dim_max
        for (int t = 0; t < threads; ++t)
            for (size_t k = 0; k * stride < FT[t].marks.size(); ++k) pieces.push_back({FT[t].marks[k * stride], t, k});
        std::sort(pieces.begin(), pieces.end(), [](const Piece& x, const Piece& y) { return x.first < y.first; });
        for (const Piece& p : pieces) {
            const Fwd& f = FT[p.t];
            const bool last = (p.k + 1) * stride == f.marks.size();
            for (int d = 2; d <= dim_max; ++d) {
                const size_t b0 = f.marks[p.k * stride + (d - 1)];
                const size_t b1 = last ? f.loc_r[d].size() : f.marks[(p.k + 1) * stride + (d - 1)];
                crit_r[d].insert(crit_r[d].end(), f.loc_r[d].begin() + b0, f.loc_r[d].begin() + b1);
                crit_v[d].insert(crit_v[d].end(), f.loc_v[d].begin() + b0 * (d + 1), f.loc_v[d].begin() + b1 * (d + 1));
            }
        }
        for (Fwd& f : FT) {
            f.marks.clear();
            for (std::vector<int32_t>& v : f.loc_v) v.clear();
            for (std::vector<rank_t>& v : f.loc_r) v.clear();
        }
        for (size_t r = r0; r < r1; ++r)
            if (partner[r] < 0 && !mst[r]) crit_edges.push_back((rank_t)r);
    }

    // columns_beyond with all threads
    int columns_beyond_parallel() {
        std::vector<uint64_t> cov((size_t)n * W, 0);
        std::atomic<int> nexti(0);
        team->run([&](int) {
            for (;;) {
                const int i0 = nexti.fetch_add(16);
                if (i0 >= n) break;
                for (int i = i0; i < std::min(n, i0 + 16); ++i) {
                    // the common neighbours of i with any vertex: the neighbours of its neighbours
                    uint64_t* ci = &cov[(size_t)i * W];
                    const uint64_t* gi = &F.g[(size_t)i * W];
                    for (int t = F.wlo[i]; t <= F.whi[i]; ++t)
                        for (uint64_t bits = gi[t]; bits; bits &= bits - 1) {
                            const int x = t * 64 + ctz64(bits);
                            const uint64_t* gx = &F.g[(size_t)x * W];
                            for (int u = F.wlo[x]; u <= F.whi[x]; ++u) ci[u] |= gx[u];
                        }
                }
            }
        });
        std::atomic<int> worst(-1), nextj(1);
        const uint64_t klo = (uint64_t)bmin + ((uint64_t)bdone << bshift);
        team->run([&](int) {
            for (;;) {
                const int j0 = nextj.fetch_add(8);
                if (j0 >= n) break;
                for (int j = j0; j < std::min(n, j0 + 8); ++j) {
                    const value_t* r = &dist[(size_t)j * (j - 1) / 2];
                    const uint64_t* cj = &cov[(size_t)j * W];
                    for (int i = 0; i < j; ++i) {
                        const value_t x = r[i];
                        if (!(x <= threshold) || (cj[i >> 6] >> (i & 63) & 1)) continue;
                        const uint32_t kx = fkey(x);
                        if (kx < klo) continue;
                        const int bk = bucket_of(kx);
                        if (bk <= worst.load(std::memory_order_relaxed) || lune_witness(i, j, x)) continue;
                        int seen = worst.load();
                        while (seen < bk && !worst.compare_exchange_weak(seen, bk)) {}
                    }
                }
            }
        });
        return worst.load();
    }

    // ------------------------------------------------------------------
    // Parallel reduction of one dimension
    // ------------------------------------------------------------------
    // Columns. The threads take the columns in reverse filtration order, a few at
    // a time, and reduce them as the sequential program does, against a shared
    // table of pivots (Morozov and Nigmetov, Towards lockfree persistent homology,
    // SPAA 2020, doi:10.1145/3350755.3400244). A column that ends with a pivot
    // publishes its reduction column, which is never changed afterwards, and
    // enters the table as the owner of the pivot. If the pivot belongs to a column
    // that comes earlier in the reduction order (a larger index), that column is
    // added. If it belongs to a later column, this column takes the pivot over,
    // and its thread goes on to reduce the displaced column, to which it adds its
    // own. The pairs do not depend on the schedule; they are written in the order
    // of the columns at the end.
    //
    // Windows. Most of the work of a long column is the walk of its coboundary
    // iterators over the neighbour lists. When a column has passed WIN_HEAVY list
    // entries and other threads have run out of columns, its iterators are
    // advanced by all idle threads at once: up to a bound on the rank, every
    // iterator delivers its cofacets into a buffer, and the reduction then
    // continues from the buffers. An iterator created inside a window is walked
    // only up to the bound; the next window continues from there. The bound is
    // chosen so that a window passes about 1/32 of the entries passed so far
    // (WIN_SHIFT), which limits the work lost if the pivot is found before the
    // bound.
    //
    // Sweeps (dimensions 1 and 2). A column with at least sweep_after streams goes
    // on step by step through the edges, as in the sequential program, in bitset
    // matrices and rows that belong to its thread. A triangle or tetrahedron that
    // a sweep finds with coefficient 1 is critical and is treated like a critical
    // pivot of the streams: the column enters the table with it, adds the column
    // of an owner that comes earlier, or takes the pivot over from a later owner
    // and goes on as that column. A sweep stays on its thread; windows are for
    // streams.
    //
    // Horizon (dimension 1). The horizon is fixed while the threads reduce
    // columns. A column whose remaining cofacets all lie beyond the horizon is
    // set aside: the simplices of its working column are kept. When no other
    // column is left, the horizon moves, the new columns (which come first in the
    // reduction order) are reduced, and the columns set aside are continued from
    // the coboundaries of their simplices beyond the old horizon, or by a sweep
    // from the old horizon on if they have at least sweep_after simplices.
    // Nothing is reduced again: a pivot found below the horizon is not affected
    // by later edges.

    static inline void cpu_relax() {
#if defined(__SSE2__)
        _mm_pause();
#elif defined(__aarch64__)
        __asm__ __volatile__("yield");
#endif
    }

    // Pivots of the columns of a dimension, shared by all threads: open
    // addressing, a key is never removed, and the owner of a key changes by
    // compare-and-swap.
    struct PivotTable {
        std::atomic<index_t>* keys = nullptr;
        std::atomic<int32_t>* vals = nullptr;
        size_t mask = 0;
        PivotTable() {}
        PivotTable(const PivotTable&) = delete;
        PivotTable& operator=(const PivotTable&) = delete;
        ~PivotTable() {
            delete[] keys;
            delete[] vals;
        }
        void init(size_t cap) {
            delete[] keys;
            delete[] vals;
            size_t c = 16;
            while (c < 2 * cap + 16) c <<= 1;
            keys = new std::atomic<index_t>[c];
            vals = new std::atomic<int32_t>[c];
            for (size_t i = 0; i < c; ++i) {
                keys[i].store(-1, std::memory_order_relaxed);
                vals[i].store(-1, std::memory_order_relaxed);
            }
            mask = c - 1;
        }
        size_t capacity() const { return mask + 1; }
        void swap(PivotTable& o) {
            std::swap(keys, o.keys);
            std::swap(vals, o.vals);
            std::swap(mask, o.mask);
        }
        static inline size_t h(index_t k) { return (size_t)((uint64_t)k * 0x9E3779B97F4A7C15ull >> 20); }
        // the value of a present key (the store of the value follows the store of the key at once)
        inline int32_t value(size_t i) const {
            int32_t v;
            while ((v = vals[i].load()) < 0) cpu_relax();
            return v;
        }
        // owner of k, or -1
        int32_t find(index_t k) const {
            for (size_t i = h(k) & mask;; i = (i + 1) & mask) {
                const index_t x = keys[i].load();
                if (x == k) return value(i);
                if (x == -1) return -1;
            }
        }
        // enter k with owner v unless k is present; returns -1, or the owner found
        int32_t insert(index_t k, int32_t v) {
            for (size_t i = h(k) & mask;; i = (i + 1) & mask) {
                index_t x = keys[i].load();
                if (x == -1 && keys[i].compare_exchange_strong(x, k)) {
                    vals[i].store(v);
                    return -1;
                }
                if (x == k) return value(i);
            }
        }
        // change the owner of the present key k from a to b
        bool cas(index_t k, int32_t a, int32_t b) {
            for (size_t i = h(k) & mask;; i = (i + 1) & mask)
                if (keys[i].load() == k) return vals[i].compare_exchange_strong(a, b);
        }
        // a larger table with the same entries (no other thread at work)
        void grow(size_t cap) {
            if (2 * cap + 16 <= capacity()) return;
            PivotTable big;
            big.init(cap);
            for (size_t i = 0; i <= mask; ++i)
                if (keys[i].load() != -1) big.insert(keys[i].load(), vals[i].load());
            swap(big);
        }
    };

    // A published reduction column: its pivot and its simplices (step ranks, then
    // vertices). It is written before it is published and never changed.
    struct Rec {
        index_t pC;
        rank_t pK;
        int32_t len;
        rank_t* ranks() { return reinterpret_cast<rank_t*>(this + 1); }
        const rank_t* ranks() const { return reinterpret_cast<const rank_t*>(this + 1); }
        int32_t* verts() { return reinterpret_cast<int32_t*>(ranks() + len); }
        const int32_t* verts() const { return reinterpret_cast<const int32_t*>(ranks() + len); }
    };
    Rec ess_;  // stands for a column without pivot
    // memory for the records of one thread, released when the dimension is done
    struct Arena {
        std::vector<char*> blocks;
        char* cur = nullptr;
        size_t left = 0;
        void* alloc(size_t bytes) {
            bytes = (bytes + 7) & ~(size_t)7;
            if (bytes > left) {
                const size_t sz = std::max(bytes, (size_t)1 << 20);
                cur = static_cast<char*>(malloc(sz));
                if (!cur) throw std::bad_alloc();
                blocks.push_back(cur);
                left = sz;
            }
            void* p = cur;
            cur += bytes;
            left -= bytes;
            return p;
        }
        void clear() {
            for (char* b : blocks) free(b);
            blocks.clear();
            cur = nullptr;
            left = 0;
        }
        ~Arena() { clear(); }
    };

    // a head of a stream found ahead of the reduction, in a window
    struct BufHead {
        index_t C;
        rank_t K;
        uint16_t w;  // the added vertex
        uint8_t t;   // UPPER or CRITICAL
    };
    // the buffered heads of a stream: entries off + i, ..., off + n - 1 of arena[th]
    struct BufRef {
        uint32_t off = 0, n = 0, i = 0, th = 0;
    };

    // working state of the reduction of one column
    struct Col {
        std::vector<Stream> pool;
        size_t npool = 0;
        std::vector<BufRef> bref;
        RadixHeap heap;
        std::vector<std::pair<index_t, uint32_t>> vlist;  // (cns, position in vbuf)
        std::vector<int32_t> vbuf;
        std::vector<rank_t> vbufr;
        int32_t me = -1;  // the column being reduced
        bool first_pivot = true;
        rank_t sweep_from = -1;                     // set aside with a large working column: the rank to go on from by a sweep
        rank_t wB = -1;                             // every stream that is not new has been advanced up to wB
        unsigned long long visits = 0, v_last = 0;  // list entries passed in this column, and when the last window began
        rank_t K_last = 0;                          // rank at which the last window began
        std::vector<std::vector<BufHead>> arena;    // per thread: the heads it found in the windows of this column
#ifdef PHASE_TIMES
        double t_all = 0, t_win = 0;  // time spent on this column, and in its windows
#endif
#ifndef NDEBUG
        Dbg dbg;
        rank_t lastK = -1;
        index_t lastC = -1;
#endif
    };
    // A column set aside at the horizon E: the simplices of its working column, each once. All
    // cofacets of rank below E are dealt with, so the column is continued from the coboundaries of
    // these simplices restricted to ranks from E on.
    struct Parked {
        int32_t me;
        rank_t horizon;
        unsigned long long visits;
        std::vector<int32_t> verts;
        std::vector<rank_t> ranks;
    };

    // The streams of a window: taken in chunks by the thread of the column and by idle threads
    struct Job {
        std::atomic<int> open{0}, active{0};
        std::atomic<size_t> next{0}, done{0};
        std::atomic<unsigned long long> entries{0};
        // set by the owner while the job is closed
        Stream* pool = nullptr;
        BufRef* bref = nullptr;
        const int32_t* ids = nullptr;
        std::vector<BufHead>* arena = nullptr;
        size_t n = 0, chunk = 1;
        rank_t B = 0;
        unsigned long long limit = 0;
    };
    struct Worker {
        int tid = 0;
        Col* col = nullptr;
        std::unique_ptr<Col> owned;
        Arena recs;
        Job job;
        Sweep sweep;    // the matrices of the sweeps of this thread
        Sweep2 sweep2;  // the rows of its sweeps of dimension 2
        std::vector<int32_t> ids, keep;
#ifdef PHASE_TIMES
        // all columns of this thread: time, time in windows; the column with the most time outside windows
        double t_cols = 0, t_wins = 0, top_seq = 0, top_win = 0, t_help = 0;
#endif
        char pad[64];
    };
    std::unique_ptr<Worker[]> workers;
    std::atomic<int> idle{0};  // threads without a column
    // idle threads sleep here after a while; a new window or the end of the columns wakes them
    std::mutex hmu;
    std::condition_variable hcv;
    std::atomic<unsigned> hepoch{0};
    std::atomic<int> hsleep{0};
    void wake_helpers() {
        hepoch.fetch_add(1);
        if (hsleep.load() > 0) {
            std::lock_guard<std::mutex> lk(hmu);
            hcv.notify_all();
        }
    }

    // state of the reduction of a dimension
    struct Dim {
        int q = 0;
        bool sweeps = false;  // long columns are reduced step by step
        const int32_t* cv = nullptr;
        const rank_t* cr = nullptr;
        std::unique_ptr<std::atomic<Rec*>[]> colrec;  // per column: null (not reduced), &ess_, or its record
        PivotTable* pivots = nullptr;
        const PivotTable* cleared = nullptr;
        long long lo = 0;                 // the columns [lo, next) are still to be started
        std::atomic<long long> next{0};
        std::vector<Parked> resume;       // columns set aside at the horizon, to be continued
        std::atomic<size_t> nresume{0};
        std::mutex mu;
        std::vector<Parked> suspended;
        std::atomic<int> busy{0};         // threads still taking columns
    };

    void init_workers() {
        workers.reset(new Worker[threads]);
        for (int t = 0; t < threads; ++t) {
            Worker& w = workers[t];
            w.tid = t;
            w.owned.reset(new Col);
            w.col = w.owned.get();
            w.col->arena.resize(threads);
        }
    }

    int make_stream(Col& c, const int32_t* v, int q, rank_t R, rank_t sK, index_t sC, int g1start = 0, int ap = -1,
                    int steps = MIN_STEPS) {
        WORK(streams);
        if (c.npool == c.pool.size()) {
            c.pool.emplace_back();
            c.bref.emplace_back();
        }
        const int id = (int)c.npool++;
        Stream& s = c.pool[id];
        c.bref[id].n = c.bref[id].i = 0;
        init_stream(s, v, q, R, sK, sC, g1start, ap, steps);
#ifndef NDEBUG
        dbg_init(c.dbg, id, v, q, sK, sC);
        dbg_head(c.dbg, id, s);
#endif
        if (s.hK == RINF) {
            --c.npool;
            return -1;
        }
        return id;
    }
    static inline unsigned long long pos_sum(const Stream& s) {
        unsigned long long x = 0;
        for (int i = 0; i < s.q; ++i) x += s.pos[i];
        return x;
    }
    // type and added vertex of the exact head of stream id
    inline void head_cell(const Col& c, int id, uint8_t& t, int32_t& w) const {
        const Stream& s = c.pool[id];
        const BufRef& b = c.bref[id];
        if (b.i < b.n) {
            const BufHead& e = c.arena[b.th][b.off + b.i];
            t = e.t;
            w = e.w;
        } else if (s.hsrc < 0) {
            t = s.g1t;
            w = s.g1w;
        } else {
            t = s.ct[s.hsrc];
            w = s.cw[s.hsrc];
        }
    }
    // move stream id past its exact head
    inline void next_head(Col& c, int id) {
        Stream& s = c.pool[id];
        BufRef& b = c.bref[id];
        if (b.i < b.n) {
            if (++b.i < b.n) {
                const BufHead& e = c.arena[b.th][b.off + b.i];
                s.hK = e.K;
                s.hC = e.C;
            } else
                refresh(s);
        } else
            consume(s);
    }

    // advance s up to rank B (below the horizon): its heads up to B go to the
    // buffer a of thread th; returns the number of list entries passed
    unsigned long long advance(Stream& s, BufRef& b, rank_t B, std::vector<BufHead>& a, uint32_t th) {
        const unsigned long long p0 = pos_sum(s);
        b.off = (uint32_t)a.size();
        b.th = th;
        b.i = 0;
        for (;;) {
            if (s.hK > B) break;
            if (s.hC < 0) {
                refine(s, B);
                continue;
            }
            BufHead e;
            e.C = s.hC;
            e.K = s.hK;
            if (s.hsrc < 0) {
                e.t = s.g1t;
                e.w = (uint16_t)s.g1w;
            } else {
                e.t = s.ct[s.hsrc];
                e.w = (uint16_t)s.cw[s.hsrc];
            }
            a.push_back(e);
            consume(s);
        }
        b.n = (uint32_t)a.size() - b.off;
        if (b.n) {
            s.hK = a[b.off].K;
            s.hC = a[b.off].C;
        }
        return pos_sum(s) - p0;
    }
    // take chunks of the streams of a window until none is left
    bool work(Job& J, int tid) {
        bool any = false;
        for (;;) {
            const size_t i0 = J.next.fetch_add(J.chunk);
            if (i0 >= J.n) break;
            any = true;
            unsigned long long e = 0;
            const size_t i1 = std::min(J.n, i0 + J.chunk);
            for (size_t i = i0; i < i1; ++i) {
                const int32_t id = J.ids[i];
                e += advance(J.pool[id], J.bref[id], J.B, J.arena[tid], (uint32_t)tid);
            }
            J.done.fetch_add(i1 - i0);
            // far more entries than intended: the remaining streams stay as they are
            if (J.entries.fetch_add(e) + e > J.limit) J.next.store(J.n);
        }
        return any;
    }
    // as refine, for a stream with a lower bound inside the current window of its column: walk
    // the lists up to the bound of the window and not beyond (the next window goes on from there
    // with all threads)
    inline void refine_in_window(Stream& s, rank_t bound) {
        for (int i = 0; i < s.q; ++i)
            if (s.cC[i] >= 0) bound = std::min(bound, s.cK[i]);
        bound = std::min(bound, s.g1K);
        for (int i = 0; i < s.q; ++i)
            if (s.cC[i] < 0 && s.cK[i] != RINF && s.cK[i] <= bound) {
                const int v = s.v[i];
                if (!walk_list(s, i, bound, nl_off[v + 1])) {
                    s.cC[i] = -1;
                    s.cK[i] = deg_srt[v] == deg_tot[v] ? RINF : (rank_t)E;
                }
            }
        refresh(s);
    }
    inline bool want_window(const Col& c) const {
        return c.visits >= WIN_HEAVY && win_mode && (win_mode == 2 || idle.load(std::memory_order_relaxed) > 0);
    }
    // A window of column c, which stands at rank K0: all streams with a head up to the bound are
    // advanced to the bound. If the window turns out to pass far more entries than intended, the
    // remaining streams are left as they are, and the next window follows at once.
    void window(Worker& w, Col& c, rank_t K0, int q) {
        const unsigned long long target = std::max<unsigned long long>(WIN_MIN, c.visits >> WIN_SHIFT);
        // entries per rank: as measured since the last window began, and at least a quarter of what
        // the streams would pass if all their lists were walked
        const double measured = (double)(c.visits - c.v_last) / (double)std::max<rank_t>(1, K0 - c.K_last);
        const double all_lists = (double)c.heap.size() * q * 2.0 / n;
        const double dR = (double)target / std::max(1e-9, std::max(measured, all_lists / 4));
        const rank_t top = (rank_t)E - 1;
        const rank_t Bw = dR >= (double)(top - K0) ? top : K0 + (rank_t)dR;
        c.v_last = c.visits;
        c.K_last = K0;
        std::vector<int32_t>&ids = w.ids, &keep = w.keep;
        ids.clear();
        keep.clear();
        while (!c.heap.empty() && c.heap.top().K <= Bw) {
            const int32_t id = c.heap.pop();
            (c.bref[id].i < c.bref[id].n ? keep : ids).push_back(id);  // streams with buffered heads stay
        }
        Job& J = w.job;
        J.pool = c.pool.data();
        J.bref = c.bref.data();
        J.ids = ids.data();
        J.arena = c.arena.data();
        J.n = ids.size();
        J.B = Bw;
        J.limit = 4 * target;
        J.chunk = std::max<size_t>(1, std::min<size_t>(64, ids.size() / (4 * (size_t)threads)));
        J.next.store(0);
        J.done.store(0);
        J.entries.store(0);
        J.open.store(1);
        wake_helpers();
        work(J, w.tid);
        J.open.store(0);
        for (int spins = 0; J.active.load() != 0; ++spins) {
            if (spins < 1000) cpu_relax();
            else std::this_thread::yield();
        }
        const unsigned long long e = J.entries.load();
        c.visits += e;
        for (int32_t id : keep) c.heap.push({c.pool[id].hK, id, c.pool[id].hC});
        for (int32_t id : ids) {
            const Stream& s = c.pool[id];
            if (s.hK != RINF) c.heap.push({s.hK, id, s.hC});
        }
        // up to wB every stream that is not new has been advanced
        c.wB = J.done.load() == J.n ? Bw : K0 - 1;
        WORK(windows);
        WORK_ADD(window_streams, J.done.load());
        WORK_ADD(window_entries, e);
    }
    // A thread without a column: help with the windows of the others until all columns are done.
    // Between windows it spins for SPIN_MICROSECONDS, then sleeps until the next window is posted.
    void help(Worker& w, Dim& D) {
        typedef std::chrono::steady_clock clock;
        idle.fetch_add(1);
        clock::time_point last = clock::now();
        for (unsigned spins = 0;;) {
            const unsigned e = hepoch.load();
            if (D.busy.load() == 0) break;
            bool did = false;
            for (int t = 0; t < threads; ++t) {
                Job& J = workers[t].job;
                if (!J.open.load()) continue;
                J.active.fetch_add(1);
                if (J.open.load()) did = work(J, w.tid) || did;
                J.active.fetch_sub(1);
            }
            if (did) {
                last = clock::now();
                spins = 0;
                continue;
            }
            cpu_relax();
            if (++spins & 63) continue;
            if (clock::now() - last < std::chrono::microseconds(SPIN_MICROSECONDS)) {
                if (threads > (int)std::thread::hardware_concurrency()) std::this_thread::yield();
                continue;
            }
            std::unique_lock<std::mutex> lk(hmu);
            hsleep.fetch_add(1);
            hcv.wait(lk, [&] { return hepoch.load() != e; });
            hsleep.fetch_sub(1);
            last = clock::now();
        }
        idle.fetch_sub(1);
    }

    // the reduction column of c with pivot (pK, pC), published as the record of column c.me
    Rec* publish(Worker& w, Dim& D, Col& c, rank_t pK, index_t pC) {
        const int q = D.q;
        std::sort(c.vlist.begin(), c.vlist.end());
        int32_t len = 0;
        for (size_t t = 0; t < c.vlist.size();) {
            size_t u = t;
            while (u < c.vlist.size() && c.vlist[u].first == c.vlist[t].first) ++u;
            len += (u - t) & 1;
            t = u;
        }
        Rec* r = static_cast<Rec*>(
            w.recs.alloc(sizeof(Rec) + (size_t)len * sizeof(rank_t) + (size_t)len * q * sizeof(int32_t)));
        r->pC = pC;
        r->pK = pK;
        r->len = len;
        rank_t* rr = r->ranks();
        int32_t* rv = r->verts();
        for (size_t t = 0; t < c.vlist.size();) {
            size_t u = t;
            while (u < c.vlist.size() && c.vlist[u].first == c.vlist[t].first) ++u;
            if ((u - t) & 1) {
                const uint32_t p = c.vlist[t].second;
                std::memcpy(rv, &c.vbuf[(size_t)p * q], sizeof(int32_t) * q);
                rv += q;
                *rr++ = c.vbufr[p];
            }
            t = u;
        }
#ifndef NDEBUG
        if (q == 2) dbg_check_cocycle(r->verts(), (size_t)len, pK, pC);
        else if (q == 3) dbg_check_cocycle2(r->verts(), (size_t)len, pK, pC);
#endif
        D.colrec[c.me].store(r);
        return r;
    }
    // add the reduction column r, restricted to keys > (pK, pC), to the working column
    void add_record(Col& c, int q, const Rec* r, rank_t pK, index_t pC) {
        const rank_t* rr = r->ranks();
        const int32_t* rv = r->verts();
        for (int32_t t = 0; t < r->len; ++t) {
            const int32_t* xv = rv + (size_t)t * q;
            WORK(readds);
            const int nid = make_stream(c, xv, q, rr[t], pK, pC, 0, -1, FIRST_STEPS);
            if (nid >= 0) c.heap.push({c.pool[nid].hK, nid, c.pool[nid].hC});
            c.vlist.push_back({cns_of(xv, q, B), (uint32_t)c.vbufr.size()});
            c.vbuf.insert(c.vbuf.end(), xv, xv + q);
            c.vbufr.push_back(rr[t]);
        }
    }

    // set up the working column for column ci; false if the column is cleared
    bool start_column(Worker& w, Dim& D, size_t ci) {
        const int q = D.q;
        const int32_t* sv = &D.cv[ci * q];
        const rank_t sr = D.cr[ci];
        if (q >= 3 && D.cleared->find(cns_of(sv, q, B)) >= 0) return false;
        WORK(columns);
#ifndef NDEBUG
        assert(q == 2 ? partner[sr] < 0 && !mst[sr] : brute_type(sv, q) == CRITICAL);
        assert(q == 2 ? sv[0] == elo[sr] && sv[1] == ehi[sr] : brute_key(sv, q) == sr);
#endif
        Col& c = *w.col;
        c.npool = 0;
        c.heap.clear();
        c.me = (int32_t)ci;
        c.first_pivot = true;
        c.sweep_from = -1;
        c.wB = -1;
        c.visits = c.v_last = 0;
        c.K_last = sr;
        for (std::vector<BufHead>& a : c.arena) a.clear();
#ifndef NDEBUG
        c.lastK = -1;
        c.lastC = -1;
#endif
        c.vbuf.assign(sv, sv + q);
        c.vbufr.assign(1, sr);
        c.vlist.clear();
        c.vlist.push_back({cns_of(sv, q, B), 0});
        const int id = make_stream(c, sv, q, sr, 0, -1);
        if (id >= 0) c.heap.push({c.pool[id].hK, id, c.pool[id].hC});
        return true;
    }

    enum Status { DONE, SUSPENDED };
    // The working column of w (dimension 1), given by the list of its simplices, goes on step by
    // step from rank K0 in the matrices of the thread; its coboundary is 0 on the triangles of the
    // earlier steps. Returns as run_column does. At the horizon the column has no pivot if no
    // vertex with one of its edges has edges beyond the horizon; otherwise it is set aside, and
    // the list holds its simplices, each once.
    Status sweep_parallel(Worker& w, Dim& D, rank_t K0) {
        Col& c = *w.col;
        Sweep& S = w.sweep;
        PivotTable& PT = *D.pivots;
        const rank_t Eh = (rank_t)E;
        sweep_load(S, c.vlist, c.vbuf);
        c.npool = 0;  // the streams of the column are given up
        c.heap.clear();
        for (rank_t K = K0;; ++K) {
            if (K == Eh) {
                if (bdone == NB || !sweep_open(S)) {
                    D.colrec[c.me].store(&ess_);
                    return DONE;
                }
                sweep_support(S, c.vlist, c.vbuf, c.vbufr);
                return SUSPENDED;
            }
            const int a = elo[K], b = ehi[K];
            WORK(sweep_steps);
            if (partner[K] < 0 || !(S.deg[a] | S.deg[b])) continue;  // no triangle, or no edge of f at a or b
            WORK(sweep_touched);
            const uint32_t ca = epos[2 * (size_t)K] - nl_off[a], cb = epos[2 * (size_t)K + 1] - nl_off[b];
            if (sweep_step(S, K, ca, cb, K == K0))
                for (int x = -1; (x = sweep_next(S, K, ca, cb, x)) >= 0;) {
                    // a critical triangle: the pivot of this column unless another column has it
                    const index_t C = sweep_triangle(S, K, x, K == K0);
                    Rec* mine = nullptr;
                    for (;;) {
                        int32_t o = PT.find(C);
                        if (o < 0) {
                            if (!mine) mine = sweep_publish(w, D, K, C);
                            o = PT.insert(C, c.me);
                            if (o < 0) return DONE;
                        }
                        assert(o != c.me);
                        const Rec* r;
                        if (o > c.me) {
                            // the owner comes earlier in the reduction order: add its column
                            r = D.colrec[o].load();
                            assert(r);
                            if (r == &ess_ || r->pC != C) continue;  // the pivot has been taken over meanwhile
                            WORK(collisions);
                        } else {
                            // the owner comes later: take the pivot over and go on with its column
                            if (!mine) mine = sweep_publish(w, D, K, C);
                            if (!PT.cas(C, o, c.me)) continue;
                            r = D.colrec[o].load();
                            assert(r && r != &ess_ && r->pC == C);
                            WORK(takeovers);
                            c.me = o;
                        }
                        const int32_t* rv = r->verts();
                        for (int32_t t = 0; t < r->len; ++t) sweep_flip(S, rv[(size_t)t * 2], rv[(size_t)t * 2 + 1]);
                        break;
                    }
                }
            // from the next step on, e is an earlier edge
            sweep_row_next(S, a, b, ca);
            sweep_row_next(S, b, a, cb);
        }
    }
    // the working column of the sweep of w, published as the record of its column with pivot (pK, pC)
    Rec* sweep_publish(Worker& w, Dim& D, rank_t pK, index_t pC) {
        Col& c = *w.col;
        if (D.q == 2) sweep_support(w.sweep, c.vlist, c.vbuf, c.vbufr);
        else sweep2_support(w.sweep2, c.vlist, c.vbuf, c.vbufr);
        return publish(w, D, c, pK, pC);
    }
    // The working column of w (dimension 2), given by the list of its simplices, goes on step by
    // step from rank K0 in the rows of the thread; its coboundary is 0 on the tetrahedra of the
    // earlier steps. All edges are ranked in dimension 2, so the column ends with a pivot or
    // without one.
    Status sweep2_parallel(Worker& w, Dim& D, rank_t K0) {
        Col& c = *w.col;
        Sweep& G = w.sweep;
        Sweep2& S = w.sweep2;
        PivotTable& PT = *D.pivots;
        sweep2_load(G, S, c.vlist, c.vbuf);
        c.npool = 0;  // the streams of the column are given up
        c.heap.clear();
#ifndef NDEBUG
        if (n <= 24)
            for (rank_t K = 0; K < K0; ++K) dbg2_step_done(S, K);
#endif
        for (rank_t K = K0; (size_t)K < E; ++K) {
            const int a = elo[K], b = ehi[K];
            WORK(sweep_steps);
            if (partner[K] < 0 || !(S.mdeg[a] | S.mdeg[b])) {  // no tetrahedron, or no triangle of f at a or b
#ifndef NDEBUG
                if (n <= 24) dbg2_step_done(S, K);
#endif
                continue;
            }
            WORK(sweep_touched);
            const uint32_t ca = epos[2 * (size_t)K] - nl_off[a], cb = epos[2 * (size_t)K + 1] - nl_off[b];
            const index_t pC = sweep2_step(G, S, K, ca, cb, K == K0, [&](index_t C) {
                // a critical tetrahedron: the pivot of this column unless another column has it
                Rec* mine = nullptr;
                for (;;) {
                    int32_t o = PT.find(C);
                    if (o < 0) {
                        if (!mine) mine = sweep_publish(w, D, K, C);
                        o = PT.insert(C, c.me);
                        if (o < 0) return false;
                    }
                    assert(o != c.me);
                    const Rec* r;
                    if (o > c.me) {
                        // the owner comes earlier in the reduction order: add its column
                        r = D.colrec[o].load();
                        assert(r);
                        if (r == &ess_ || r->pC != C) continue;  // the pivot has been taken over meanwhile
                        WORK(collisions);
                    } else {
                        // the owner comes later: take the pivot over and go on with its column
                        if (!mine) mine = sweep_publish(w, D, K, C);
                        if (!PT.cas(C, o, c.me)) continue;
                        r = D.colrec[o].load();
                        assert(r && r != &ess_ && r->pC == C);
                        WORK(takeovers);
                        c.me = o;
                    }
                    const int32_t* rv = r->verts();
                    for (int32_t t = 0; t < r->len; ++t) sweep2_flip(S, rv + (size_t)t * 3);
                    return true;
                }
            });
            if (pC >= 0) {
                WORK(sweep2_pivots);
                return DONE;
            }
#ifndef NDEBUG
            dbg2_step_done(S, K);
#endif
            // from the next step on, e is an earlier edge
            sweep_row_next(G, a, b, ca);
            sweep_row_next(G, b, a, cb);
        }
        D.colrec[c.me].store(&ess_);
        return DONE;
    }
    // reduce the working column of w until it has a pivot of its own or none, or
    // until all its remaining cofacets lie beyond the horizon
    Status run_column(Worker& w, Dim& D) {
        Col& c = *w.col;
        const int q = D.q;
        PivotTable& PT = *D.pivots;
        const rank_t Eh = (rank_t)E;  // the horizon does not move while columns are reduced
        if (c.sweep_from >= 0) {
            // set aside at an earlier horizon with a large working column
            const rank_t K0 = c.sweep_from;
            c.sweep_from = -1;
#ifndef NDEBUG
            w.sweep.dbg_done = -1;
#endif
            return sweep_parallel(w, D, K0);
        }
        for (;;) {
            // pop the minimal key with odd multiplicity
            bool found = false;
            rank_t pK = 0;
            index_t pC = 0;
            int32_t ptau[MAXV];
            uint8_t ptype = 0;
            while (!c.heap.empty()) {
                const int s0 = c.heap.pop();
                Stream& h = c.pool[s0];
                if (h.hC < 0) {
                    if (h.hK >= Eh) {
                        // a lower bound at the horizon, and every other key is at least as large
                        c.heap.push({h.hK, s0, h.hC});
                        return SUSPENDED;
                    }
                    if (D.sweeps && (long long)c.npool >= sweep_after) {
                        // The working column is large and a stream would have to be walked
                        // further: follow the column edge by edge instead. Every key in the heap
                        // has rank at least h.hK, so the coboundary of the working column is 0 on
                        // the cofacets of the earlier steps (see reduce_dimension).
#ifndef NDEBUG
                        (q == 2 ? w.sweep.dbg_done : w.sweep2.dbg_done) = h.hK == c.lastK ? c.lastC : -1;
#endif
                        return q == 2 ? sweep_parallel(w, D, h.hK) : sweep2_parallel(w, D, h.hK);
                    }
                    if (h.hK > c.wB && want_window(c)) {
                        c.heap.push({h.hK, s0, h.hC});
#ifdef PHASE_TIMES
                        const double t0 = now();
#endif
                        window(w, c, h.hK, q);
#ifdef PHASE_TIMES
                        c.t_win += now() - t0;
#endif
                        continue;
                    }
                    const unsigned long long p0 = pos_sum(h);
                    if (h.hK <= c.wB)
                        refine_in_window(h, c.wB);
                    else {
                        // lower bound: walk only as far as the next stream requires
                        const rank_t bound = c.heap.empty() ? Eh - 1 : std::min<rank_t>(c.heap.top().K, Eh - 1);
                        refine(h, bound);
                    }
                    const unsigned long long e = pos_sum(h) - p0;
                    c.visits += e;
                    WORK_ADD(lazy_entries, e);
#ifndef NDEBUG
                    dbg_head(c.dbg, s0, h);
#endif
                    if (h.hK != RINF) c.heap.push({h.hK, s0, h.hC});
                    continue;
                }
                pK = h.hK;
                pC = h.hC;
                int32_t pw;
                head_cell(c, s0, ptype, pw);
                cns_with(h.v, h.q, pw, ptau);
#ifndef NDEBUG
                // exact heads leave the heap in filtration order
                assert(key_less(c.lastK, c.lastC, pK, pC));
                c.lastK = pK;
                c.lastC = pC;
                dbg_consume(c.dbg, s0, h, ptype);
#endif
                int parity = 1;
                WORK(heads);
                next_head(c, s0);
#ifndef NDEBUG
                dbg_head(c.dbg, s0, h);
#endif
                if (h.hK != RINF) c.heap.push({h.hK, s0, h.hC});
                while (!c.heap.empty() && c.heap.top().K == pK && c.heap.top().C == pC) {
                    const int s1 = c.heap.pop();
                    parity ^= 1;
                    WORK(heads);
#ifndef NDEBUG
                    dbg_consume(c.dbg, s1, c.pool[s1], ptype);
#endif
                    next_head(c, s1);
#ifndef NDEBUG
                    dbg_head(c.dbg, s1, c.pool[s1]);
#endif
                    if (c.pool[s1].hK != RINF) c.heap.push({c.pool[s1].hK, s1, c.pool[s1].hC});
                }
                if (parity) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                D.colrec[c.me].store(&ess_);
                return DONE;
            }
            if (ptype == UPPER) {
                WORK(apparent_reductions);
                // reduction by an apparent cofacet: add the coboundary of
                // the apparent facet, which removes the minimal residual vertex
                const int eu = elo[pK], ev = ehi[pK];
                int32_t rho[MAXV];
                int k = 0, mres = -1;
                for (int i = 0; i < q + 1; ++i) {
                    if (mres < 0 && ptau[i] != eu && ptau[i] != ev) {
                        mres = ptau[i];
                        continue;
                    }
                    rho[k++] = ptau[i];
                }
#ifndef NDEBUG
                // the apparent facet: lower, in the step of rank pK, with first child ptau
                assert(brute_key(rho, q) == pK && brute_type(ptau, q + 1) == UPPER);
                assert(q == 2 ? partner[pK] == mres : brute_type(rho, q) == LOWER);
#endif
                const int nid = make_stream(c, rho, q, pK, pK, pC, mres + 1, mres);
                if (nid >= 0) c.heap.push({c.pool[nid].hK, nid, c.pool[nid].hC});
                c.vlist.push_back({cns_of(rho, q, B), (uint32_t)c.vbufr.size()});
                c.vbuf.insert(c.vbuf.end(), rho, rho + q);
                c.vbufr.push_back(pK);
                c.first_pivot = false;
                continue;
            }
            // a critical cell: the pivot of this column unless another column has it
            Rec* mine = nullptr;
            for (;;) {
                int32_t o = PT.find(pC);
                if (o < 0) {
                    if (!mine) mine = publish(w, D, c, pK, pC);
                    o = PT.insert(pC, c.me);
                    if (o < 0) {
                        if (c.first_pivot) WORK(emergent);
                        return DONE;
                    }
                }
                assert(o != c.me);
                if (o > c.me) {
                    // the owner comes earlier in the reduction order: add its column
                    const Rec* r = D.colrec[o].load();
                    assert(r);
                    if (r == &ess_ || r->pC != pC) continue;  // the pivot has been taken over meanwhile
                    WORK(collisions);
                    add_record(c, q, r, pK, pC);
                    break;
                }
                // the owner comes later: take the pivot over and go on with its column
                if (!mine) mine = publish(w, D, c, pK, pC);
                if (!PT.cas(pC, o, c.me)) continue;
                const Rec* r = D.colrec[o].load();
                assert(r && r != &ess_ && r->pC == pC);
                WORK(takeovers);
                add_record(c, q, r, pK, pC);
                c.me = o;
                break;
            }
            c.first_pivot = false;
        }
    }
#ifdef PHASE_TIMES
    static double now() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
#endif
    // run the working column of w; at the horizon it is set aside
    void finish_column(Worker& w, Dim& D) {
#ifdef PHASE_TIMES
        const double t0 = now();
        const Status st = run_column(w, D);
        Col& c = *w.col;
        c.t_all += now() - t0;
        if (st == DONE) {
            w.t_wins += c.t_win;
            if (c.t_all - c.t_win > w.top_seq) w.top_seq = c.t_all - c.t_win, w.top_win = c.t_win;
            c.t_all = c.t_win = 0;
            return;
        }
        w.t_wins += c.t_win;
        c.t_all = c.t_win = 0;
#else
        if (run_column(w, D) == DONE) return;
#endif
        WORK(suspensions);
        // set the column aside: keep its simplices, each once, and give up its streams
        Col& s = *w.col;
        const int q = D.q;
        Parked p;
        p.me = s.me;
        p.horizon = (rank_t)E;
        p.visits = s.visits;
        std::sort(s.vlist.begin(), s.vlist.end());
        for (size_t i = 0; i < s.vlist.size();) {
            size_t u = i;
            while (u < s.vlist.size() && s.vlist[u].first == s.vlist[i].first) ++u;
            if ((u - i) & 1) {
                const uint32_t at = s.vlist[i].second;
                p.verts.insert(p.verts.end(), &s.vbuf[(size_t)at * q], &s.vbuf[(size_t)at * q] + q);
                p.ranks.push_back(s.vbufr[at]);
            }
            i = u;
        }
        std::lock_guard<std::mutex> lk(D.mu);
        D.suspended.push_back(std::move(p));
    }
    // continue a column that was set aside at an earlier horizon
    void resume_column(Worker& w, Dim& D, const Parked& p) {
        const int q = D.q;
        Col& c = *w.col;
        c.npool = 0;
        c.heap.clear();
        c.me = p.me;
        c.first_pivot = false;
        c.wB = -1;
        c.visits = c.v_last = p.visits;
        c.K_last = p.horizon;
        for (std::vector<BufHead>& a : c.arena) a.clear();
#ifndef NDEBUG
        c.lastK = p.horizon - 1;
        c.lastC = std::numeric_limits<index_t>::max();
#endif
        c.vbuf = p.verts;
        c.vbufr = p.ranks;
        c.vlist.clear();
        // a large working column of dimension 1 goes on by a sweep, without streams
        const bool sweep = q == 2 && sweep_after >= 0 && (long long)p.ranks.size() >= sweep_after;
        c.sweep_from = sweep ? p.horizon : -1;
        for (size_t i = 0; i < p.ranks.size(); ++i) {
            const int32_t* xv = &p.verts[i * q];
            c.vlist.push_back({cns_of(xv, q, B), (uint32_t)i});
            if (sweep) continue;
            // only cofacets of rank at least p.horizon
            const int id = make_stream(c, xv, q, p.ranks[i], p.horizon - 1, std::numeric_limits<index_t>::max(), 0, -1,
                                       FIRST_STEPS);
            if (id >= 0) c.heap.push({c.pool[id].hK, id, c.pool[id].hC});
        }
    }
    void column_loop(Worker& w, Dim& D) {
        for (;;) {
            // One column at a time towards the end: the last columns are the classes born first,
            // which are often the expensive ones, and no thread should hold several of them.
            const long long chunk =
                std::max<long long>(1, std::min<long long>(COL_CHUNK, (D.next.load() - D.lo) / (64 * threads)));
            const long long hi = D.next.fetch_sub(chunk);
            if (hi <= D.lo) break;
            const long long lo = std::max(D.lo, hi - chunk);
            for (long long ci = hi; ci-- > lo;)
                if (start_column(w, D, (size_t)ci)) finish_column(w, D);
        }
        for (;;) {
            const size_t k = D.nresume.fetch_add(1);
            if (k >= D.resume.size()) break;
            resume_column(w, D, D.resume[k]);
            finish_column(w, D);
        }
    }

    void reduce_parallel(int dim, std::vector<int32_t>& cv, std::vector<rank_t>& cr, const PivotTable& cleared,
                         PivotTable& pivots) {
        {
            char t[64];
            snprintf(t, sizeof t, "persistence intervals in dim %d:\n", dim);
            out.str(t);
        }
        Dim D;
        D.q = dim + 1;
        D.sweeps = sweeps_in(D.q);
        D.pivots = &pivots;
        D.cleared = &cleared;
        size_t ncols = cr.size();
        pivots.init(ncols);
        D.colrec.reset(new std::atomic<Rec*>[ncols + 1]);
        for (size_t i = 0; i < ncols; ++i) D.colrec[i].store(nullptr, std::memory_order_relaxed);
        D.lo = 0;
        D.next.store((long long)ncols);
        const bool horizon = lazy && dim == 1;
        bool certified = !horizon;  // no column beyond the horizon
        for (;;) {
            D.cv = cv.data();
            D.cr = cr.data();
            D.busy.store(threads);
            team->run([&](int t) {
                Worker& w = workers[t];
#ifdef PHASE_TIMES
                const double t0 = now();
#endif
                column_loop(w, D);
                if (D.busy.fetch_sub(1) == 1) wake_helpers();
#ifdef PHASE_TIMES
                const double t1 = now();
                w.t_cols += t1 - t0;
#endif
                help(w, D);
#ifdef PHASE_TIMES
                w.t_help += now() - t1;
#endif
            });
            WORK(stages);
            if (!horizon) break;
            // Dimension 1 with a horizon: move it if columns wait there; otherwise
            // make sure that no column lies beyond it.
            if (D.suspended.empty()) {
                if (certified || bdone == NB) break;
                const int b = columns_beyond_parallel();
                certified = true;
                if (b < 0) break;
                extend_to(b + 1);
                assert(bdone == NB || columns_beyond() < 0);
            } else
                extend_horizon();
            // the columns that appeared come first in the reduction order
            const size_t before = ncols;
            for (size_t i = before; i < crit_edges.size(); ++i) {
                const rank_t r = crit_edges[i];
                cv.push_back(elo[r]);
                cv.push_back(ehi[r]);
                cr.push_back(r);
            }
            ncols = cr.size();
            if (ncols > before) {
                std::unique_ptr<std::atomic<Rec*>[]> grown(new std::atomic<Rec*>[ncols + 1]);
                for (size_t i = 0; i < ncols; ++i)
                    grown[i].store(i < before ? D.colrec[i].load() : nullptr, std::memory_order_relaxed);
                D.colrec.swap(grown);
                pivots.grow(ncols);
            }
            D.lo = (long long)before;
            D.next.store((long long)ncols);
            D.resume.swap(D.suspended);
            D.suspended.clear();
            D.nresume.store(0);
        }
        // the pairs, in the order of the columns
        for (size_t ci = ncols; ci-- > 0;) {
            const Rec* r = D.colrec[ci].load(std::memory_order_relaxed);
            if (!r) continue;
            const value_t birth = elen[cr[ci]];
            if (r == &ess_) {
                out.inf(birth);
                continue;
            }
            WORK(pairs);
            const value_t death = elen[r->pK];
            if (death > birth) out.bar(birth, death);
        }
        for (int t = 0; t < threads; ++t) workers[t].recs.clear();
#ifdef PHASE_TIMES
        {
            // time in columns and in their windows (all threads), the column with the most time
            // outside its windows, and the time of the threads without a column
            double cols = 0, wins = 0, seq = 0, seqwin = 0, hlp = 0;
            for (int t = 0; t < threads; ++t) {
                Worker& w = workers[t];
                cols += w.t_cols;
                wins += w.t_wins;
                hlp += w.t_help;
                if (w.top_seq > seq) seq = w.top_seq, seqwin = w.top_win;
                w.t_cols = w.t_wins = w.top_seq = w.top_win = w.t_help = 0;
            }
            fprintf(stderr, "PAR dim %d: thread time with columns %.4f, of which in windows %.4f; the column with the "
                            "most time outside its windows: %.4f outside, %.4f inside; thread time without a column "
                            "%.4f\n", dim, cols, wins, seq, seqwin, hlp);
        }
#endif
    }

    void compute() {
#ifdef PHASE_TIMES
        auto T = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        double t0 = T();
#endif
        prepare_edges();
        // the spanning forest is complete: essential classes of dimension 0
        for (int c = 0; c < components; ++c) out.inf(0);
        if (!lazy) {
            F.g.clear();
            F.g.shrink_to_fit();
            FT.clear();
            FT.shrink_to_fit();
        }
#ifdef PHASE_TIMES
        double t2 = T();
        fprintf(stderr, "PHASE edges %.4f sorted %zu of %zu\n", t2 - t0, E, Etot);
#endif
        if (par) {
            PivotTable cleared, pivots;
            cleared.init(1);
            init_workers();
            for (int dim = 1; dim <= dim_max; ++dim) {
                if (dim == 1) {
                    std::vector<int32_t> cv;
                    std::vector<rank_t> cr;
                    for (rank_t r : crit_edges) {
                        cv.push_back(elo[r]);
                        cv.push_back(ehi[r]);
                        cr.push_back(r);
                    }
                    reduce_parallel(1, cv, cr, cleared, pivots);
                } else
                    reduce_parallel(dim, crit_v[dim], crit_r[dim], cleared, pivots);
                cleared.swap(pivots);
#ifdef PHASE_TIMES
                fprintf(stderr, "PHASE reduce%d %.4f\n", dim, T() - t2);
                t2 = T();
#endif
            }
#ifdef PHASE_TIMES
            fprintf(stderr, "PHASE final-horizon %zu of %zu\n", E, Etot);
#endif
            return;
        }
        Hash cleared, pivots;
        cleared.init(1);
        for (int dim = 1; dim <= dim_max; ++dim) {
            if (dim == 1) {
                // With the horizon, columns of dimension 1 can appear while it
                // moves during the reduction (the reduction then stops at once),
                // or lie beyond it; in that case all columns are reduced again,
                // in the right order.
                const size_t mark = out.buf.size();
                for (;;) {
                    std::vector<int32_t> cv;
                    std::vector<rank_t> cr;
                    for (rank_t r : crit_edges) {
                        cv.push_back(elo[r]);
                        cv.push_back(ehi[r]);
                        cr.push_back(r);
                    }
                    out.buf.resize(mark);
                    crit_limit = lazy ? crit_edges.size() : SIZE_MAX;
                    reduce_dimension(1, cv, cr, cleared, pivots);
                    crit_limit = SIZE_MAX;
                    if (!lazy) break;
                    if (crit_edges.size() != cr.size()) {
#ifdef PHASE_TIMES
                        fprintf(stderr, "PHASE redo with %zu columns (was %zu, stopped early)\n", crit_edges.size(), cr.size());
#endif
                        continue;
                    }
                    if (bdone < NB) {
#ifdef PHASE_TIMES
                        const double tb = T();
#endif
                        const int b = columns_beyond();
#ifdef PHASE_TIMES
                        fprintf(stderr, "PHASE columns-beyond %.4f (bucket %d, horizon %zu)\n", T() - tb, b, E);
#endif
                        if (b >= 0) extend_to(b + 1);
                        assert(bdone == NB || columns_beyond() < 0);
                    }
                    if (crit_edges.size() == cr.size()) break;
#ifdef PHASE_TIMES
                    fprintf(stderr, "PHASE redo with %zu columns (was %zu)\n", crit_edges.size(), cr.size());
#endif
                }
            } else {
                reduce_dimension(dim, crit_v[dim], crit_r[dim], cleared, pivots);
            }
            std::swap(cleared, pivots);
#ifdef PHASE_TIMES
            fprintf(stderr, "PHASE reduce%d %.4f\n", dim, T() - t2);
            t2 = T();
#endif
        }
#ifdef PHASE_TIMES
        fprintf(stderr, "PHASE final-horizon %zu of %zu\n", E, Etot);
#endif
    }
};

int main(int argc, char** argv) {
    const char* filename = nullptr;
    int dim_max = 1;
    value_t threshold = std::numeric_limits<value_t>::max();
    double horizon = 0.125;  // initial horizon in dimension 1 (fraction of edges; 0: off)
    int threads = 1, win_mode = 1;
    bool parallel_path = false;
    long long sweep = SWEEP_AFTER;  // streams of a column of dimension 1 or 2 before the sweep takes over (-1: never)
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dim") dim_max = atoi(argv[++i]);
        else if (a == "--threads") threads = atoi(argv[++i]);
        else if (a == "--parallel-path") parallel_path = true;  // the parallel reduction also with one thread
        else if (a == "--windows") {
            const std::string o = argv[++i];
            if (o == "never") win_mode = 0;
            else if (o == "auto") win_mode = 1;
            else if (o == "always") win_mode = 2;
            else {
                fprintf(stderr, "--windows takes never, auto or always\n");
                return 1;
            }
        }
        else if (a == "--threshold") threshold = (value_t)atof(argv[++i]);
        else if (a == "--horizon") horizon = atof(argv[++i]);
        else if (a == "--sweep") {
            const std::string o = argv[++i];
            sweep = o == "never" ? -1 : atoll(o.c_str());
        }
        else if (a == "--ties") {
            const std::string o = argv[++i];
            if (o == "increasing") tie_order = 0;
            else if (o == "decreasing") tie_order = 1;
            else if (o == "random") tie_order = 2;
            else if (o == "lexicographic") tie_order = 3;
            else {
                fprintf(stderr, "--ties takes increasing, decreasing, random or lexicographic\n");
                return 1;
            }
        }
        else if (a == "--format") {
            std::string f = argv[++i];
            if (f != "binary") {
                fprintf(stderr, "only --format binary is supported\n");
                return 1;
            }
        } else filename = argv[i];
    }
    if (threads < 1 || threads > MAX_THREADS) {
        fprintf(stderr, "--threads takes a number from 1 to %d\n", MAX_THREADS);
        return 1;
    }
    FILE* in = filename ? fopen(filename, "rb") : stdin;
    if (!in) {
        fprintf(stderr, "cannot open %s\n", filename);
        return 1;
    }
#ifdef PHASE_TIMES
    auto T0 = std::chrono::steady_clock::now();
#endif
    Engine en;
    {
        // the lower triangle of the distance matrix as float32, read in place
        std::vector<value_t>& D = en.dist;
        long bytes = -1;
        if (filename && fseek(in, 0, SEEK_END) == 0 && (bytes = ftell(in)) >= 0 && fseek(in, 0, SEEK_SET) == 0) {
            D.resize((size_t)bytes / sizeof(value_t));
            if (fread(D.data(), sizeof(value_t), D.size(), in) != D.size()) {
                fprintf(stderr, "cannot read %s\n", filename);
                return 1;
            }
        } else {
            std::vector<char> buf;
            char chunk[1 << 16];
            size_t got;
            while ((got = fread(chunk, 1, sizeof chunk, in)) > 0) buf.insert(buf.end(), chunk, chunk + got);
            D.resize(buf.size() / sizeof(value_t));
            std::memcpy(D.data(), buf.data(), D.size() * sizeof(value_t));
        }
        if (filename) fclose(in);
        const size_t m = D.size();
        en.n = (int)((1 + std::sqrt(1.0 + 8.0 * m)) / 2 + 0.5);
        if ((size_t)en.n * (en.n - 1) / 2 != m) {
            fprintf(stderr, "input holds %zu values, which is not a lower triangular matrix\n", m);
            return 1;
        }
    }
    const int n = en.n;
    en.dim_max = std::max(0, std::min(dim_max, n - 2));
    if (n > 65535) {
        fprintf(stderr, "at most 65535 points are supported\n");
        return 1;
    }
    if (en.dim_max + 2 > MAXV) {
        fprintf(stderr, "dimension too large\n");
        return 1;
    }
    if (threshold == std::numeric_limits<value_t>::max()) {
        // enclosing radius: min over i of max over j of d(i, j), in one pass over the triangle
        std::vector<value_t> rmax(n, 0);
        for (int j = 1; j < n; ++j) {
            const value_t* r = &en.dist[(size_t)j * (j - 1) / 2];
            value_t mj = 0;
            for (int i = 0; i < j; ++i) {
                mj = std::max(mj, r[i]);
                rmax[i] = std::max(rmax[i], r[i]);
            }
            rmax[j] = std::max(rmax[j], mj);
        }
        threshold = n ? *std::min_element(rmax.begin(), rmax.end()) : 0;
    }
    en.threshold = threshold;
    en.lazy = en.dim_max <= 1 && horizon > 0;
    en.horizon0 = std::min(1.0, horizon);
    {
        char t[128];
        snprintf(t, sizeof t, "distance matrix with %d points, using threshold at %.10g\n", n, (double)en.threshold);
        out.str(t);
    }
    if (!en.B.init(n, en.dim_max + 2)) {
        fprintf(stderr, "too many simplices: binomial(%d, %d) overflows a 64-bit index\n", n, en.dim_max + 2);
        return 1;
    }
#ifdef PHASE_TIMES
    fprintf(stderr, "PHASE input+radius %.4f\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count());
#endif
    Team team;
    team.start(threads);
    en.team = &team;
    en.threads = threads;
    en.par = threads > 1 || parallel_path;
    en.win_mode = win_mode;
    en.sweep_after = sweep;
    en.compute();
#ifdef COUNT_WORK
    print_work();
#endif
}
