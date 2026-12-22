// Copyright (c) 2026 Ulrich Bauer
// SPDX-License-Identifier: MIT

/*
 ripser-forest-sparse: ripser-forest with data structures that follow the density of the
 graph. The algorithm is that of ../ripser-forest (Ripser's cohomology algorithm restricted to
 the critical cells of the generation forest of the edge-lexicographic order, F2 coefficients).
 On a sparse graph nothing here is indexed by pairs of vertices: memory and time are governed by
 the number of edges up to the threshold and by the degrees of the vertices. On a dense graph
 the program adds rows of bits and a matrix of ranks (last paragraph). Input: a distance matrix,
 a list of edges, or a point cloud, with or without a threshold.

 Order. As in ripser-forest: edges are ranked by (length, CNS index), with --ties decreasing,
 random or lexicographic for other orders of equal lengths. The lune of an edge e = {a, b}
 consists of the common neighbours of a and b through earlier edges, and the step of e of the
 simplices e + S with S a clique of the lune through earlier edges. In the generation forest of
 a step, a simplex gets the children obtained by adding a lune vertex below its smallest vertex
 outside e; the first child is its apparent cofacet. Every simplex of positive dimension is
 lower (it has children, and is paired with the first), upper (a first child) or critical (any
 other leaf). A simplex is named by the rank of its maximal edge and the index of its other
 vertices in the combinatorial number system; the simplices of one dimension are ordered by
 these two numbers.

 Graph. Every vertex has two lists of its edges: by rank, and (for runs above dimension 1) by
 neighbour, where the rank of a pair of vertices is found by binary search.

 Forward pass. The steps are worked off vertex by vertex: for a vertex a, the steps of the
 edges {a, b} with a < b. The neighbours of a are marked with their numbers in the list of a
 (which is in order of rank), and the lune of {a, b} is read off the earlier part of the list
 of b. Its smallest vertex p is the partner of the edge: e + {p} is the apparent cofacet of e.
 The triangle e + {x} is lower if x has an earlier neighbour below it in the lune. Most x are
 joined to p, which a row of the ranks from p to the neighbours of a tells (one pass over the
 list of p, kept while the steps at a are in work); for the others the list of x is walked from
 the nearest neighbour on. The critical triangles are kept for every step, with the ranks of
 their edges. For runs above dimension 2 the forest is walked further with bit sets over the
 lune, filled from such rows. For every critical simplex the pass also notes its first cofacet
 in its own step and whether that cofacet is critical.

 Dimension 1. The coboundary of an edge without its lower triangles is known from the forward
 pass: e is a facet of the upper triangle of every step in which it joins the partner to an end
 of the edge of the step, and of the critical triangles that contain it. These lists are stored
 (two entries per edge with a partner and two per critical triangle), so the coboundary streams
 of dimension 1 read them off. A long column is continued step by step, as in ripser-forest,
 with the working column f as one bit per edge: in the step of e = {a, b} with partner p, rule
 1 says f(e) = f(ap) + f(bp), and by rule 2 the pivot is the first critical triangle e + {w} of
 the step with f(e) + f(aw) + f(bw) = 1 that no column owns. The ranks of {a, p}, {b, p},
 {a, w} and {b, w} are stored, so a step costs a few bit tests.

 Dimensions 2 and higher. If the first cofacet of a column is critical and no column owns it,
 it is the pivot, and the column is done without a coboundary. Otherwise coboundary streams as
 in ripser-forest (upper and critical cofacets only, in filtration order, classified when they
 are needed): a stream first has a lower bound from the ranks of the edges at its vertices;
 when that is reached, the common neighbours of its vertices are collected from their lists and
 sorted by the key of their cofacets, and each is classified when it becomes the head.

 Dense graphs. With E edges on n vertices, the graph of the earlier edges is also kept as n rows
 of n bits if 128 * E >= n * n, and the ranks of all pairs as a matrix if 8 * E >= n * n; each
 is then no larger than the lists it stands next to. With bit rows the forward pass takes the
 edges in order of rank and reads lunes and critical triangles off the rows, dimension 1 is
 reduced with coboundary streams and sweeps on a matrix of bits as in ripser-forest, without
 the critical triangles, and long columns of dimension 2 are continued step by step as well.
 With the rank matrix a stream is that of ripser-forest: the cofacets in the step of its simplex
 come from a scan of rows of the matrix or from a short list, when the stream gets to them, and
 the others from the lists by rank of its vertices, each walked on its own.

 Horizon. Cohomology only looks at cofacets up to the death of each class, and the columns of
 dimension 1 are the edges without a common earlier neighbour outside the spanning forest. A run
 up to dimension 1 on a distance matrix with bit rows and the rank matrix therefore sorts,
 lists and ranks the edges only up to a horizon (an eighth of the edges at first), which moves
 on when a coboundary stream or a sweep reaches it. After the reduction every edge beyond the
 final horizon is shown to have a common earlier neighbour; otherwise the horizon moves behind
 that edge, and the dimension is reduced again.
*/

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <vector>
#include <sys/mman.h>

// The scans of rank rows use SSE2 or NEON (64-bit ARM), four ranks at a time, and on other
// processors, or with NO_SIMD, plain loops that give the same results.
#if !defined(NO_SIMD) && defined(__SSE2__)
#include <emmintrin.h>
#elif !defined(NO_SIMD) && defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif !defined(NO_SIMD)
#define NO_SIMD
#endif

// Allocator for large arrays: 2 MiB alignment and transparent huge pages (madvise).
template <class T> struct HugeAlloc {
    typedef T value_type;
    HugeAlloc() {}
    template <class U> HugeAlloc(const HugeAlloc<U>&) {}
    T* allocate(size_t k) {
        const size_t bytes = k * sizeof(T);
        void* ptr = nullptr;
#ifndef NO_HUGE_PAGES
        if (bytes >= (1u << 21)) {
            if (posix_memalign(&ptr, 1u << 21, bytes)) throw std::bad_alloc();
#ifdef MADV_HUGEPAGE
            madvise(ptr, bytes, MADV_HUGEPAGE);
#endif
        } else
#endif
        if (!(ptr = malloc(bytes ? bytes : 1)))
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
static inline int vbits(vmask a) { return _mm_movemask_ps(_mm_castsi128_ps(a)); }  // lane i to bit i
#else
typedef int32x4_t vranks;
typedef uint32x4_t vmask;
static inline vranks vrank(rank_t K) { return vdupq_n_s32(K); }
static inline vmask vless(const rank_t* p, vranks k) { return vcltq_s32(vld1q_s32(p), k); }
static inline vmask vand(vmask a, vmask b) { return vandq_u32(a, b); }
static inline vmask vand_not(vmask a, vmask b) { return vbicq_u32(a, b); }  // a and not b
static inline int vbits(vmask a) {  // lane i to bit i
    static const uint32_t bit[4] = {1, 2, 4, 8};
    return (int)vaddvq_u32(vandq_u32(a, vld1q_u32(bit)));
}
#endif
#endif
static const int MAXV = 8;  // vertices per cofacet: dim_max + 2 <= MAXV
#ifndef RADIX_BITS
#define RADIX_BITS 8
#endif
// number of nearest neighbours of a vertex among which a neighbour of a cofacet is looked for
// before the rows of the rank matrix are scanned
#ifndef WITNESS_CAP
#define WITNESS_CAP 32
#endif
#ifndef WITNESS_NR
#define WITNESS_NR 2
#endif
// part of the edges up to the first horizon
#ifndef HORIZON
#define HORIZON 0.125
#endif
// a point cloud without a threshold is turned into its distance matrix up to this number of points
#ifndef MATRIX_POINTS
#define MATRIX_POINTS 16384
#endif
// With the rank matrix, the walk of a list by rank passes at least WALK_MIN entries; for a stream
// from a stored reduction column WALK_FIRST at first, and twice as many each time.
#ifndef WALK_MIN
#define WALK_MIN 64
#endif
#ifndef WALK_FIRST
#define WALK_FIRST 4
#endif
// Order of edges of equal length (option --ties): 0 by increasing CNS index (the default), 1 by
// decreasing CNS index, 2 pseudo-randomly, by a hash of the edge and then by increasing CNS
// index, 3 lexicographically, by the smaller and then the larger vertex.
#ifndef TIE_ORDER
#define TIE_ORDER 0
#endif
// A column of dimension 1 is continued step by step once it has SWEEP_AFTER streams and the
// steps that are left up to the last edge number at most SWEEP_STEPS per stream: a sweep costs
// one step per edge, whatever the working column holds, and the streams cost by what it holds.
// --sweep N sweeps from N streams on without the second condition, --sweep never not at all.
#ifndef SWEEP_AFTER
#define SWEEP_AFTER 32
#endif
#ifndef SWEEP_STEPS
#define SWEEP_STEPS 32
#endif
// The own step of a stream takes its candidates from the earlier edges at a vertex of the maximal
// edge, in place of a scan of the rows of the rank matrix, if they number less than 1/PREFIX_RATIO
// of the vertices to scan.
#ifndef PREFIX_RATIO
#define PREFIX_RATIO 4
#endif
// With bit rows a column of dimension 1 is continued step by step from SWEEP_AFTER_BITS streams on,
// and a column of dimension 2 from SWEEP_AFTER_BITS2 streams on (0: as soon as a stream would have
// to be looked at further).
#ifndef SWEEP_AFTER_BITS
#define SWEEP_AFTER_BITS 8
#endif
#ifndef SWEEP_AFTER_BITS2
#define SWEEP_AFTER_BITS2 0
#endif
static int tie_order = TIE_ORDER;
static inline uint32_t tie_hash(uint32_t lo, uint32_t hi) {
    uint64_t z = ((uint64_t)hi << 32 | lo) + 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return (uint32_t)((z ^ (z >> 31)) >> 32);
}

#ifdef COUNT_WORK
#define WORK(x) (++work.x)
#define WORK_ADD(x, k) (work.x += (k))
struct Work {
    unsigned long long columns = 0, streams = 0, heads = 0, lower_skipped = 0, merged = 0, materialized = 0,
                       candidates = 0, apparent_reductions = 0, collisions = 0, readds = 0, pairs = 0,
                       classify_scans = 0, critical_cells = 0, emergent = 0, sweeps = 0, sweep_steps = 0, sweep_tests = 0,
                       sweep_flips = 0, lune_merged = 0, lune_vertices = 0, attention = 0, rows = 0, horizon_moves = 0,
                       horizon_restarts = 0, horizon_beyond = 0;
    ~Work() {
        fprintf(stderr,
                "WORK {\"columns\":%llu,\"streams\":%llu,\"heads\":%llu,\"lower_skipped\":%llu,\"merged\":%llu,"
                "\"materialized\":%llu,\"candidates\":%llu,\"apparent_reductions\":%llu,\"collisions\":%llu,"
                "\"readds\":%llu,\"pairs\":%llu,\"classify_scans\":%llu,\"critical_cells\":%llu,\"emergent\":%llu,\"sweeps\":%llu,"
                "\"sweep_steps\":%llu,\"sweep_tests\":%llu,\"sweep_flips\":%llu,\"lune_merged\":%llu,"
                "\"lune_vertices\":%llu,\"attention\":%llu,\"rows\":%llu,\"horizon_moves\":%llu,"
                "\"horizon_restarts\":%llu,\"horizon_beyond\":%llu}\n",
                columns, streams, heads, lower_skipped, merged, materialized, candidates, apparent_reductions,
                collisions, readds, pairs, classify_scans, critical_cells, emergent, sweeps, sweep_steps, sweep_tests,
                sweep_flips, lune_merged, lune_vertices, attention, rows, horizon_moves, horizon_restarts, horizon_beyond);
    }
} work;
#else
#define WORK(x) ((void)0)
#define WORK_ADD(x, k) ((void)0)
#endif

#ifdef PHASE_TIMES
static double phase_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static double phase_t0 = phase_now();
#define PHASE(name) do { const double t1 = phase_now(); fprintf(stderr, "PHASE %s %.4f\n", name, t1 - phase_t0); phase_t0 = t1; } while (0)
#else
#define PHASE(name) do {} while (0)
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

enum CellType : uint8_t { LOWER = 0, UPPER = 1, CRITICAL = 2 };

static inline bool key_less(rank_t a, index_t ac, rank_t b, index_t bc) {
    return a < b || (a == b && ac < bc);
}

// Ripser's output with std::cout.precision(10), written through a buffer
struct Out {
    std::vector<char> buf;
    float ratio = 1;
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

// an edge of the input: vertices lo < hi and the key of its length
struct RawEdge {
    uint32_t lo, hi, key;
};

struct Engine {
    int n = 0, dim_max = 1;
    value_t threshold = 0;
    // edges in filtration order
    size_t E = 0;
    hvec<int32_t> elo, ehi;
    hvec<value_t> elen;
    // Per vertex v, its neighbours in increasing order: entries (neighbour << 32 | rank of the
    // edge) at [aoff[v], aoff[v + 1]).
    std::vector<uint32_t> aoff;
    hvec<uint64_t> adj;
    // Per vertex, its edges in order of rank, at the same offsets: entries (rank << 32 |
    // neighbour).
    hvec<uint64_t> nl;
    // Per edge: its partner (the smallest vertex of its lune, or -1), the ranks of the edges from
    // its smaller and its larger vertex to the partner, and where its critical triangles begin.
    struct Step {
        rank_t pa, pb;
        int32_t partner;
        uint32_t c2;
    };
    hvec<Step> step;  // E + 1 entries
    // The critical triangles e + {w} of the step of the edge e of rank r, at [step[r].c2,
    // step[r + 1].c2) in increasing order of w: w, the ranks of the edges from the smaller and
    // the larger vertex of e to w, and the first cofacet of the triangle (see NO_FIRST).
    struct Crit2 {
        int32_t w;
        rank_t ra, rb;
        uint32_t first;
    };
    std::vector<Crit2> c2;
    // The first cofacet of a critical simplex sigma: all cofacets in the step of sigma are upper
    // or critical, so the first of them, sigma + {w} with the smallest w, is the first entry of
    // the coboundary of sigma without its lower cofacets. Stored as (w << 1 | 1 if critical), or
    // NO_FIRST if the step holds no cofacet of sigma (or it was not looked for).
    static const uint32_t NO_FIRST = 0xffffffffu;
    // The upper and critical triangles that contain the edge of rank r as an edge other than
    // their maximal one, at [coboff[r], coboff[r + 1]): (rank of the maximal edge << 1 | 1 if
    // critical), in increasing order. Such a triangle is the union of the two edges.
    hvec<uint32_t> coboff;
    hvec<uint32_t> cob;
    std::vector<uint8_t> mst;
    Binomial B;
    // critical cells by dimension (vertices ascending, rank of the step), in filtration order
    std::vector<rank_t> crit_edges;
    std::vector<std::vector<int32_t>> crit_v;
    std::vector<std::vector<rank_t>> crit_r;
    std::vector<std::vector<uint32_t>> crit_f;  // first cofacets
    long long sweep_after = SWEEP_AFTER;
    bool sweep_auto = true;
    int components = 0;      // of the graph
    // Horizon (runs up to dimension 1 on a distance matrix, with bit rows and the rank matrix).
    // Cohomology only looks at cofacets up to the death of each class, so the edges are sorted,
    // ranked, listed and entered into the rows only up to a horizon, which moves on when a
    // coboundary stream or a sweep reaches it. The lengths are put into buckets by their keys, and
    // the sorted part always consists of whole buckets, so that it never separates equal lengths.
    // An edge beyond the horizon has the rank RINF in the rank matrix.
    const value_t* dist = nullptr;  // the lower triangle of the distance matrix
    bool lazy = false;
    double horizon0 = HORIZON;      // the part of the edges up to the first horizon
    size_t Etot = 0;                // edges up to the threshold
    uint32_t bmin = 0;              // bucket of the key k: (k - bmin) >> bshift, within [0, NB)
    int bshift = 0, NB = 1, bdone = 0;
    std::vector<uint32_t> bstart;   // about the number of edges in the buckets below b (NB + 1 entries)
    std::vector<uint32_t> deg_tot;  // number of edges up to the threshold at each vertex
    std::vector<int32_t> uf;        // the components of the graph of the sorted edges
    hvec<int32_t> hpartner;         // the partners of the edges (in place of step, which holds more)
    // the partner of the edge of rank K (for the code that runs with the horizon as well)
    inline int partner_of(rank_t K) const { return lazy ? hpartner[K] : step[K].partner; }
    // A column of dimension 1 that appears while the horizon moves comes before the columns that
    // have been reduced so far: the reduction stops and starts over.
    size_t crit_limit = std::numeric_limits<size_t>::max();
    bool restart = false;
    // Bit rows. If 128 * E >= n * n, that is, if a vertex has one neighbour per word of a row of n
    // bits on average, the graph of the earlier edges is also kept as a matrix of bits
    // (n * n / 8 bytes, which is then no more than the lists by rank).
    // Row v of G holds the first gcount[v] entries of the list of v by rank; glo[v]..ghi[v] are
    // the words that have ever been nonzero.
    // Rank matrix. If 8 * E >= n * n, that is, if at least one pair of points in four is an edge,
    // the ranks of all pairs are also kept in a matrix (4 * n * n bytes, which is then no more
    // than the lists by rank and by neighbour; RINF where there is no edge), and the coboundary
    // streams walk the lists by rank and look the other ranks up.
    int rank_matrix = 0;  // --rank-matrix: 0 by the rule above, 1 always, -1 never
    hvec<rank_t> rmat;
    inline const rank_t* rrow(int v) const { return rmat.data() + (size_t)v * n; }
    int bit_rows = 0;  // --bit-rows: 0 by the rule above, 1 always, -1 never
    bool bits = false, use_matrix = false;
    int W = 0;         // words of a row
    std::vector<uint64_t> G;
    hvec<uint32_t> epos;  // with bit rows: the number of earlier edges at the smaller and at the larger vertex of the edge of rank r
    std::vector<uint32_t> gcount;
    std::vector<int32_t> glo, ghi;

    inline const uint64_t* abegin(int v) const { return adj.data() + aoff[v]; }
    inline const uint64_t* aend(int v) const { return adj.data() + aoff[v + 1]; }
    // first entry of [b, e) with neighbour >= w
    static inline const uint64_t* seek(const uint64_t* b, const uint64_t* e, int w) {
        const uint64_t key = (uint64_t)(uint32_t)w << 32;
        size_t len = (size_t)(e - b);
        if (!len) return b;
        while (len > 1) {
            const size_t half = len >> 1;
            b += b[half - 1] < key ? half : 0;  // no branch
            len -= half;
        }
        return b + (*b < key);
    }
    // rank of the edge {u, w}, looked up in the list of u; RINF if there is none
    inline rank_t rk(int u, int w) const {
        if (!rmat.empty()) return rmat[(size_t)u * n + w];
        const uint64_t* e = aend(u);
        const uint64_t* it = seek(abegin(u), e, w);
        return it < e && (int)(*it >> 32) == w ? (rank_t)(uint32_t)*it : RINF;
    }

#ifndef NDEBUG
    // ------------------------------------------------------------------
    // Brute-force reference, used only by assertion builds
    // ------------------------------------------------------------------
    // rank of the maximal edge of the simplex v[0..k-1] (RINF if it is not a simplex)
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
    // The upper and critical cofacets of the simplex v[0..q-1] with key > (sK, sC), in filtration
    // order: what a coboundary stream has to deliver.
    struct Expect {
        rank_t K;
        index_t C;
        uint8_t t;
    };
    std::vector<Expect> brute_coboundary(const int32_t* v, int q, rank_t sK, index_t sC) const {
        std::vector<Expect> L;
        int32_t tau[MAXV];
        for (int w = 0; w < n; ++w) {
            bool in = false;
            for (int i = 0; i < q; ++i) in = in || v[i] == w;
            if (in) continue;
            with_vertex(v, q, w, tau);
            int iu = 0, iv = 0;
            const rank_t K = brute_key(tau, q + 1, &iu, &iv);
            if (K == RINF) continue;
            const index_t c = res_index(tau, q + 1, tau[iu], tau[iv]);
            if (!key_less(sK, sC, K, c)) continue;
            const CellType t = brute_type(tau, q + 1);
            if (t != LOWER) L.push_back({K, c, (uint8_t)t});
        }
        std::sort(L.begin(), L.end(), [](const Expect& a, const Expect& b) { return key_less(a.K, a.C, b.K, b.C); });
        return L;
    }
    std::vector<std::vector<Expect>> dbg_list;
    std::vector<size_t> dbg_pos;
    std::vector<std::pair<rank_t, index_t>> dbg_floor;  // the last key that each stream has delivered
    void dbg_init(int id, const int32_t* v, int q, rank_t sK, index_t sC) {
        if ((int)dbg_list.size() <= id) dbg_list.resize(id + 1), dbg_pos.resize(id + 1), dbg_floor.resize(id + 1);
        dbg_list[id] = brute_coboundary(v, q, sK, sC);
        dbg_pos[id] = 0;
        dbg_floor[id] = std::make_pair(sK, sC);
    }
    // the head (hK, hC) of stream id: an exact head is the next expected cofacet, a lower bound
    // does not exceed it, and an exhausted stream has none left
    void dbg_head(int id, rank_t hK, index_t hC) const {
        const std::vector<Expect>& L = dbg_list[id];
        const size_t i = dbg_pos[id];
        if (hK == RINF) assert(i == L.size());
        else if (hC < 0) assert(i == L.size() || L[i].K >= hK);
        else assert(i < L.size() && L[i].K == hK && L[i].C == hC);
    }
    void dbg_consume(int id, rank_t hK, index_t hC, uint8_t t) {
        dbg_head(id, hK, hC);
        assert(hC >= 0 && dbg_list[id][dbg_pos[id]].t == t);
        ++dbg_pos[id];
        dbg_floor[id] = std::make_pair(hK, hC);
    }
#endif

    // Keys. A simplex is named by the rank of its maximal edge and the index, in the combinatorial
    // number system, of its other vertices. Within a step this is the order of the simplices of
    // one dimension: two simplices of a step differ only outside their common maximal edge. The
    // indices stay small: a simplex with k vertices needs binomial(n, k - 2).
    inline index_t res_index(const int32_t* v, int k, int eu, int ev) const {
        index_t c = 0;
        for (int i = 0, j = 0; i < k; ++i)
            if (v[i] != eu && v[i] != ev) c += B(v[i], ++j);
        return c;
    }
    // the vertices v[0..q-1] with w inserted
    static inline void with_vertex(const int32_t* v, int q, int32_t w, int32_t* o) {
        int i = 0, k = 0;
        while (i < q && v[i] < w) o[k++] = v[i++];
        o[k++] = w;
        while (i < q) o[k++] = v[i++];
    }

    // ------------------------------------------------------------------
    // Edges in filtration order, and the lists of neighbours
    // ------------------------------------------------------------------
    // raw: the edges up to the threshold, each pair of vertices at most once unless duplicates
    // is set; cns_sorted: they come by increasing hi and then lo
    void sort_raw(std::vector<RawEdge>& raw, bool cns_sorted) const {
        std::vector<RawEdge> tmp;
        // stable counting sort by a vertex
        auto by_vertex = [&](bool hi) {
            std::vector<uint32_t> c(n + 1, 0);
            for (const RawEdge& e : raw) ++c[(hi ? e.hi : e.lo) + 1];
            for (int v = 0; v < n; ++v) c[v + 1] += c[v];
            tmp.resize(raw.size());
            for (const RawEdge& e : raw) tmp[c[hi ? e.hi : e.lo]++] = e;
            raw.swap(tmp);
        };
        // stable LSD radix sort by a 32-bit key
        auto by_key = [&](bool hash) {
            const uint32_t R = 1u << RADIX_BITS, M = R - 1;
            std::vector<uint32_t> c(R + 1);
            tmp.resize(raw.size());
            for (int sh = 0; sh < 32; sh += RADIX_BITS) {
                std::fill(c.begin(), c.end(), 0);
                for (const RawEdge& e : raw) ++c[(((hash ? tie_hash(e.lo, e.hi) : e.key) >> sh) & M) + 1];
                bool one = false;
                for (uint32_t d = 0; d < R; ++d) one = one || c[d + 1] == raw.size();
                if (one) continue;
                for (uint32_t d = 0; d < R; ++d) c[d + 1] += c[d];
                for (const RawEdge& e : raw) tmp[c[((hash ? tie_hash(e.lo, e.hi) : e.key) >> sh) & M]++] = e;
                raw.swap(tmp);
            }
        };
        if (!cns_sorted) {
            bool sorted = true;
            for (size_t i = 1; i < raw.size() && sorted; ++i)
                sorted = raw[i - 1].hi < raw[i].hi || (raw[i - 1].hi == raw[i].hi && raw[i - 1].lo < raw[i].lo);
            if (!sorted) {
                by_vertex(false);
                by_vertex(true);
                // a pair given several times keeps its smallest length
                size_t k = 0;
                for (size_t i = 0; i < raw.size(); ++i) {
                    if (k && raw[k - 1].hi == raw[i].hi && raw[k - 1].lo == raw[i].lo)
                        raw[k - 1].key = std::min(raw[k - 1].key, raw[i].key);
                    else
                        raw[k++] = raw[i];
                }
                raw.resize(k);
            }
        }
        if (tie_order == 1) std::reverse(raw.begin(), raw.end());
        else if (tie_order == 3) by_vertex(false);
        else if (tie_order == 2) by_key(true);
        if (!raw.empty()) by_key(false);
    }
    // bit rows and the rank matrix, by the number of edges
    void choose_structures(size_t edges) {
        bits = bit_rows > 0 || (bit_rows == 0 && (uint64_t)128 * edges >= (uint64_t)n * n);
        // The streams of dimension 1 with bit rows and those above dimension 1 look up ranks: in
        // the rank matrix, or else in the lists by neighbour.
        use_matrix = (dim_max >= 2 || bits) && (rank_matrix > 0 || (rank_matrix == 0 && (uint64_t)8 * edges >= (uint64_t)n * n));
    }
    void set_edges(std::vector<RawEdge>& raw, bool cns_sorted) {
        sort_raw(raw, cns_sorted);
        E = raw.size();
        elo.resize(E);
        ehi.resize(E);
        elen.resize(E);
        aoff.assign(n + 2, 0);
        for (size_t r = 0; r < E; ++r) {
            elo[r] = (int32_t)raw[r].lo;
            ehi[r] = (int32_t)raw[r].hi;
            elen[r] = fval(raw[r].key);
            ++aoff[raw[r].lo + 2];
            ++aoff[raw[r].hi + 2];
        }
        std::vector<RawEdge>().swap(raw);
        // lists: filled in order of rank, then sorted by neighbour
        for (int v = 0; v < n; ++v) aoff[v + 2] += aoff[v + 1];
        choose_structures(E);
#ifdef NDEBUG
        const bool lists = (dim_max >= 2 || bits) && !use_matrix;
#else
        const bool lists = true;
#endif
        if (lists) adj.resize(2 * E + 8);
        nl.resize(2 * E + 8);
        if (bits) epos.resize(2 * E);
        for (size_t r = 0; r < E; ++r) {
            const uint32_t qa = aoff[elo[r] + 1]++, qb = aoff[ehi[r] + 1]++;
            nl[qa] = (uint64_t)r << 32 | (uint32_t)ehi[r];
            nl[qb] = (uint64_t)r << 32 | (uint32_t)elo[r];
            if (bits) epos[2 * r] = qa, epos[2 * r + 1] = qb;
        }
        aoff.pop_back();  // aoff[v + 1] is now the end of the list of v
        if (bits)
            for (size_t r = 0; r < E; ++r) epos[2 * r] -= aoff[elo[r]], epos[2 * r + 1] -= aoff[ehi[r]];
        if (lists) {
            // The lists by neighbour: the vertices w in increasing order hand themselves to their
            // neighbours.
            std::vector<uint32_t> at(aoff.begin(), aoff.end() - 1);
            for (int w = 0; w < n; ++w)
                for (uint32_t q = aoff[w]; q < aoff[w + 1]; ++q)
                    adj[at[(uint32_t)nl[q]]++] = (uint64_t)(uint32_t)w << 32 | (nl[q] >> 32);
        }
    }

    // ------------------------------------------------------------------
    // Horizon: the edges of a distance matrix, sorted bucket by bucket
    // ------------------------------------------------------------------
    // The buckets come from a sample of the lengths: the range of the sample is cut into equal
    // parts, and the first and the last bucket also take the keys outside this range.
    inline int bucket_of(uint32_t k) const {
        return k < bmin ? 0 : (int)std::min<uint32_t>((k - bmin) >> bshift, (uint32_t)NB - 1);
    }
    // the keys of bucket b and the later ones begin here
    inline uint64_t bucket_key(int b) const {
        return b <= 0 ? 0 : b >= NB ? (uint64_t)1 << 32 : (uint64_t)bmin + ((uint64_t)b << bshift);
    }
    // the first bucket boundary with about the given number of edges below it
    int bucket_for(size_t edges) const {
        return (int)(std::lower_bound(bstart.begin(), bstart.end(), (uint32_t)std::min(edges, Etot)) - bstart.begin());
    }
    // Counts the edges up to the threshold. If their graph gets bit rows and the rank matrix, the
    // buckets and the empty structures are set up; otherwise the result is false, and all edges are
    // taken at once (set_edges).
    bool lazy_init() {
        deg_tot.assign(n, 0);
        size_t m = 0;
        for (int j = 1; j < n; ++j) {
            const value_t* r = dist + (size_t)j * (j - 1) / 2;
            uint32_t* deg = deg_tot.data();
            uint32_t dj = 0;
            for (int i = 0; i < j; ++i) {
                const uint32_t in = r[i] <= threshold;
                deg[i] += in;
                dj += in;
            }
            deg_tot[j] += dj;
            m += dj;
        }
        choose_structures(m);
        if (!bits || !use_matrix || n > 65536) return false;  // (extend_to packs a vertex into 16 bits)
        lazy = true;
        Etot = m;
        // buckets: the lengths at regular distances in the matrix
        const size_t pairs = (size_t)n * (n - 1) / 2, stride = pairs / ((size_t)1 << 18) + 1;
        std::vector<uint32_t> sample;
        sample.reserve(pairs / stride + 1);
        for (size_t i = stride / 2; i < pairs; i += stride)
            if (dist[i] <= threshold) sample.push_back(fkey(dist[i]));
        uint32_t lo = 0, hi = 0;
        if (!sample.empty()) {
            lo = *std::min_element(sample.begin(), sample.end());
            hi = *std::max_element(sample.begin(), sample.end());
        }
        bmin = lo;
        bshift = 0;
        while (((hi - lo) >> bshift) >= (1u << 14)) ++bshift;
        NB = (int)((hi - lo) >> bshift) + 1;
        std::vector<uint64_t> cum(NB + 1, 0);
        for (uint32_t k : sample) ++cum[bucket_of(k) + 1];
        for (int b = 0; b < NB; ++b) cum[b + 1] += cum[b];
        bstart.assign(NB + 1, (uint32_t)Etot);
        for (int b = 0; b < NB; ++b) bstart[b] = sample.empty() ? 0 : (uint32_t)(cum[b] * Etot / sample.size());
        // the arrays by edge and the lists have room for all edges and are written up to the horizon
        E = 0;
        bdone = 0;
        elo.resize(Etot);
        ehi.resize(Etot);
        elen.resize(Etot);
        hpartner.resize(Etot);
        epos.resize(2 * Etot);
        nl.resize(2 * Etot + 8);
        aoff.assign(n + 1, 0);
        rmat.resize((size_t)n * n + 8);
        std::fill(rmat.begin(), rmat.end(), RINF);
        W = (n + 63) / 64;
        G.assign((size_t)n * W, 0);
        gcount.assign(n, 0);
        glo.assign(n, W);
        ghi.assign(n, -1);
        uf.resize(n);
        for (int i = 0; i < n; ++i) uf[i] = i;
        components = n;
        return true;
    }
    // stable LSD radix sort of a[0..cnt) by a 32-bit key, with t as the second array; digits in
    // which all keys agree are skipped
    template <class K> static void radix32(uint64_t*& a, uint64_t*& t, size_t cnt, K key) {
        const int bits = 11;
        const uint32_t R = 1u << bits, M = R - 1;
        std::vector<uint32_t> c(R + 1);
        uint32_t all = 0;  // the bits in which the keys differ
        const uint32_t k0 = key(a[0]);
        for (size_t q = 0; q < cnt; ++q) all |= key(a[q]) ^ k0;
        for (int sh = 0; sh < 32; sh += bits) {
            if (!((all >> sh) & M)) continue;
            std::fill(c.begin(), c.end(), 0);
            for (size_t q = 0; q < cnt; ++q) ++c[((key(a[q]) >> sh) & M) + 1];
            for (uint32_t d = 0; d < R; ++d) c[d + 1] += c[d];
            for (size_t q = 0; q < cnt; ++q) t[c[(key(a[q]) >> sh) & M]++] = a[q];
            std::swap(a, t);
        }
    }
    // Sorts the buckets [bdone, b1) and appends their edges: the spanning forest goes on, the lists
    // by rank and the rank matrix receive the edges, and the forward pass gives their partners.
    void extend_to(int b1) {
        if (b1 <= bdone) return;
        const size_t r0 = E, expected = bstart[b1] - bstart[bdone];
        const uint64_t klo = bucket_key(bdone), khi = bucket_key(b1);
        bdone = b1;
        // The edges with keys in [klo, khi) as (key - klo) << 32 | larger vertex << 16 | smaller
        // vertex (the matrix has fewer than 2^16 points), row by row, which is the order of the CNS
        // index. A row is first sifted with comparisons of lengths, which let through at least
        // these edges.
        std::vector<uint64_t> kv, tv;
        kv.reserve(expected + expected / 16 + 1024);
        {
            const value_t flo = klo ? fval((uint32_t)klo) : -std::numeric_limits<value_t>::infinity();
            const value_t fhi = khi >> 32 ? threshold : std::min(threshold, fval((uint32_t)khi));
            std::vector<uint32_t> sift(n + 1);
            for (int j = 1; j < n; ++j) {
                const value_t* r = dist + (size_t)j * (j - 1) / 2;
                size_t k = 0;
                for (int i = 0; i < j; ++i) {
                    sift[k] = (uint32_t)i;
                    k += (r[i] >= flo) & (r[i] <= fhi);
                }
                for (size_t q = 0; q < k; ++q) {
                    const uint32_t i = sift[q];
                    const uint64_t x = fkey(r[i]);
                    if (x >= klo && x < khi) kv.push_back((x - klo) << 32 | (uint64_t)j << 16 | i);
                }
            }
        }
        const size_t cnt = kv.size();
        if (!cnt) return;
        std::vector<uint8_t> tree(cnt, 0);
        {
            tv.resize(cnt);
            uint64_t *a = kv.data(), *t = tv.data();
            // the order of equal lengths, as in sort_raw
            if (tie_order == 1) std::reverse(a, a + cnt);
            else if (tie_order == 3) radix32(a, t, cnt, [](uint64_t x) { return (uint32_t)(x & 0xffff); });
            else if (tie_order == 2)
                radix32(a, t, cnt, [](uint64_t x) { return tie_hash((uint32_t)(x & 0xffff), (uint32_t)(x >> 16 & 0xffff)); });
            radix32(a, t, cnt, [](uint64_t x) { return (uint32_t)(x >> 32); });
            E = r0 + cnt;
            auto find = [&](int x) {
                while (uf[x] != x) x = uf[x] = uf[uf[x]];
                return x;
            };
            for (size_t q = 0; q < cnt; ++q) {
                const size_t r = r0 + q;
                elo[r] = (int32_t)(a[q] & 0xffff);
                ehi[r] = (int32_t)(a[q] >> 16 & 0xffff);
                elen[r] = fval((uint32_t)((a[q] >> 32) + klo));
                if (components > 1) {
                    const int fa = find(elo[r]), fb = find(ehi[r]);
                    if (fa != fb) {
                        uf[std::max(fa, fb)] = std::min(fa, fb);
                        tree[q] = 1;
                        --components;
                        if (elen[r] != 0) out.bar(0, elen[r]);
                    }
                }
            }
            std::vector<uint64_t>().swap(kv);
            std::vector<uint64_t>().swap(tv);
        }
        // the rows of G as they are after the last sorted edge (sweeps leave them at their steps)
        for (int v = 0; v < n; ++v) graph_row(v, aoff[v + 1] - aoff[v]);
        // The lists by rank stay packed: they move up in place to make room, from the last vertex
        // down, and the positions that the streams hold move with them.
        std::vector<uint32_t> off(n + 1, 0), fill(n);
        for (size_t r = r0; r < E; ++r) ++off[elo[r] + 1], ++off[ehi[r] + 1];
        for (int v = 0; v < n; ++v) off[v + 1] += off[v] + (aoff[v + 1] - aoff[v]);
        for (int v = n - 1; v >= 0; --v) {
            const uint32_t len = aoff[v + 1] - aoff[v];
            if (len && off[v] != aoff[v]) std::memmove(&nl[off[v]], &nl[aoff[v]], (size_t)len * sizeof(uint64_t));
            fill[v] = off[v] + len;
        }
        for (size_t id = 0; id < npool; ++id)
            for (int i = 0; i < pool[id].q; ++i) pool[id].pos[i] += off[pool[id].v[i]] - aoff[pool[id].v[i]];
        for (size_t r = r0; r < E; ++r) {
            const int a = elo[r], b = ehi[r];
            const uint32_t pa = fill[a]++, pb = fill[b]++;
            nl[pa] = (uint64_t)r << 32 | (uint32_t)b;
            nl[pb] = (uint64_t)r << 32 | (uint32_t)a;
            epos[2 * r] = pa - off[a];
            epos[2 * r + 1] = pb - off[b];
        }
        // the ranks, row by row from the new list entries
        for (int v = 0; v < n; ++v) {
            rank_t* row = rmat.data() + (size_t)v * n;
            for (uint32_t q = off[v] + (aoff[v + 1] - aoff[v]); q < off[v + 1]; ++q)
                row[(uint32_t)nl[q]] = (rank_t)(nl[q] >> 32);
        }
        aoff.swap(off);
        // The steps of the new edges, as in forward_bits for runs up to dimension 1: the partner is
        // the first common bit of the two rows. An edge without a partner outside the spanning
        // forest is a column.
        for (size_t r = r0; r < E; ++r) {
            const int a = elo[r], b = ehi[r];
            uint64_t *Ga = &G[(size_t)a * W], *Gb = &G[(size_t)b * W];
            int p = -1;
            for (int t = std::max(glo[a], glo[b]), wh = std::min(ghi[a], ghi[b]); t <= wh; ++t)
                if (const uint64_t v = Ga[t] & Gb[t]) {
                    p = t * 64 + ctz64(v);
                    break;
                }
            hpartner[r] = p;
            if (p < 0 && !tree[r - r0]) crit_edges.push_back((rank_t)r);
            Ga[b >> 6] |= (uint64_t)1 << (b & 63);
            Gb[a >> 6] |= (uint64_t)1 << (a & 63);
            glo[a] = std::min(glo[a], b >> 6);
            ghi[a] = std::max(ghi[a], b >> 6);
            glo[b] = std::min(glo[b], a >> 6);
            ghi[b] = std::max(ghi[b], a >> 6);
            ++gcount[a];
            ++gcount[b];
        }
    }
    // moves the horizon: the number of sorted edges at least doubles
    void extend_horizon() {
        WORK(horizon_moves);
        extend_to(std::min(NB, std::max(bdone + 1, bucket_for(2 * E + 1))));
#ifndef NDEBUG
        // cofacets with the new edges join what the streams are expected to deliver
        for (size_t id = 0; id < npool && id < dbg_floor.size(); ++id)
            dbg_init((int)id, pool[id].v, pool[id].q, dbg_floor[id].first, dbg_floor[id].second);
#endif
    }
    // does the vertex have edges beyond the horizon?
    inline bool open_at(int v) const { return aoff[v + 1] - aoff[v] != deg_tot[v]; }
    // Is there a vertex x with {a, x} and {b, x} both before the edge {a, b} beyond the horizon
    // (a < b, kab the key of its length)? The order is that of sort_raw.
    bool lune_witness(int a, int b, uint32_t kab) const {
        const uint32_t hab = tie_order == 2 ? tie_hash((uint32_t)a, (uint32_t)b) : 0;
        auto before = [&](int u, int v) {
            const int lo = std::min(u, v), hi = std::max(u, v);
            const value_t x = dist[(size_t)hi * (hi - 1) / 2 + lo];
            if (!(x <= threshold)) return false;
            const uint32_t k = fkey(x);
            if (k != kab) return k < kab;
            if (tie_order == 1) return hi != b ? hi > b : lo > a;
            if (tie_order == 3) return lo != a ? lo < a : hi < b;
            if (tie_order == 2) {
                const uint32_t h = tie_hash((uint32_t)lo, (uint32_t)hi);
                if (h != hab) return h < hab;
            }
            return hi != b ? hi < b : lo < a;
        };
        // the neighbours of a through sorted edges, which all come before {a, b}, in increasing
        // order (their distances to b are in the row of b up to b); then those of b; then all vertices
        for (int t = glo[a]; t <= ghi[a]; ++t)
            for (uint64_t todo = G[(size_t)a * W + t]; todo; todo &= todo - 1)
                if (before(b, t * 64 + ctz64(todo))) return true;
        for (int t = glo[b]; t <= ghi[b]; ++t)
            for (uint64_t todo = G[(size_t)b * W + t]; todo; todo &= todo - 1)
                if (before(a, t * 64 + ctz64(todo))) return true;
        for (int x = 0; x < n; ++x)
            if (x != a && x != b && before(a, x) && before(b, x)) return true;
        return false;
    }
    // The edges beyond the horizon that are columns of dimension 1: a column has no common earlier
    // neighbour of its two vertices. Returns the last bucket that holds an edge beyond the horizon
    // without such a neighbour, or -1. Most of these edges have a common neighbour through sorted
    // edges already, which a matrix of the pairs with one tells.
    int columns_beyond() {
        for (int v = 0; v < n; ++v) graph_row(v, aoff[v + 1] - aoff[v]);
        std::vector<uint64_t> cov((size_t)n * W, 0);
        for (int x = 0; x < n; ++x) {
            const uint64_t* Gx = &G[(size_t)x * W];
            const int lo = glo[x], hi = ghi[x];
            for (int t = lo; t <= hi; ++t)
                for (uint64_t todo = Gx[t]; todo; todo &= todo - 1) {
                    uint64_t* ci = &cov[(size_t)(t * 64 + ctz64(todo)) * W];
                    for (int u = lo; u <= hi; ++u) ci[u] |= Gx[u];
                }
        }
        int worst = -1;
        const uint64_t klo = bucket_key(bdone);
        for (int j = 1; j < n; ++j) {
            const value_t* r = dist + (size_t)j * (j - 1) / 2;
            const uint64_t* cj = &cov[(size_t)j * W];
            for (int t = 0; t * 64 < j; ++t) {
                uint64_t todo = ~cj[t];
                if (j - t * 64 < 64) todo &= ((uint64_t)1 << (j - t * 64)) - 1;
                for (; todo; todo &= todo - 1) {
                    const int i = t * 64 + ctz64(todo);
                    if (!(r[i] <= threshold)) continue;
                    const uint32_t k = fkey(r[i]);
                    if (k < klo) continue;
                    const int bk = bucket_of(k);
                    if (bk <= worst || lune_witness(i, j, k)) continue;
                    worst = bk;
                }
            }
        }
        return worst;
    }

    // ------------------------------------------------------------------
    // Dimension 0 and the forward pass over the generation forest
    // ------------------------------------------------------------------
    // The steps are worked off vertex by vertex: for a vertex a, the steps of the edges {a, b}
    // with a < b. The lune of such an edge lies in the neighbours of a, so these steps only ask
    // for ranks of pairs of neighbours of a. The neighbours of a are numbered, and for a
    // neighbour x the ranks of the edges from x to the other neighbours of a are written into a
    // row when they are first asked for (one pass over the list of x).
    int D = 2;  // highest dimension of the critical cells that are listed
    rank_t cur = 0;
    int32_t cur_lo = 0, cur_hi = 0;
    // the lune of the step in work, with the ranks of the edges to the two vertices of the edge
    // and the numbers of its vertices among the neighbours of a; sorted above dimension 2
    struct LuneVertex {
        int32_t x;
        rank_t ra, rb;
        uint32_t k;
        bool operator<(const LuneVertex& o) const { return x < o.x; }
    };
    std::vector<LuneVertex> lune;
    int L = 0;
    std::vector<uint32_t> mark;    // mark[w] == number of w among the neighbours of a, plus 1 (0: no neighbour)
    std::vector<int32_t> lrid;     // per neighbour of a: its row in lrows, or -1
    std::vector<rank_t> lrows;     // rows of ranks, da entries each (RINF: no edge)
    uint32_t da = 0, nlrows = 0;
    std::vector<rank_t> stamp;     // stamp[w] == cur + 1 iff w is in the lune
    std::vector<uint64_t> rows, scratch;  // rows: bit j of row i iff x_j and x_i are joined by an earlier edge
    std::vector<uint8_t> built;
    std::vector<int32_t> stack;
    int LW = 0;
    const uint64_t* lmask = nullptr;  // with bit rows: the lune of the step in work
    // critical cells as they are found, with the ranks of their steps; sorted by rank at the end
    struct Found2 {
        rank_t r;
        Crit2 c;
    };
    std::vector<Found2> found2;
    std::vector<std::vector<int32_t>> found_v;
    std::vector<std::vector<rank_t>> found_r;
    std::vector<std::vector<uint32_t>> found_f;

    // the ranks of the edges from x, the neighbour of a with number k, to the neighbours of a
    const rank_t* link_row(int x, uint32_t k) {
        if (lrid[k] >= 0) return &lrows[(size_t)lrid[k] * da];
        lrid[k] = (int32_t)nlrows++;
        if (lrows.size() < (size_t)nlrows * da) lrows.resize(std::max((size_t)nlrows * da, 2 * lrows.size()));
        rank_t* row = &lrows[(size_t)lrid[k] * da];
        std::fill(row, row + da, RINF);
        WORK(rows);
        const uint64_t* it = nl.data() + aoff[x];
        for (const uint64_t* e = nl.data() + aoff[x + 1]; it < e; ++it) {
            const uint32_t y = (uint32_t)*it;
            if (mark[y]) row[mark[y] - 1] = (rank_t)(*it >> 32);
        }
        return row;
    }
    // row i: the positions j with x_j an earlier neighbour of x_i
    const uint64_t* row(int i) {
        if (bits) return &G[(size_t)i * W];  // positions are vertices; the lune is in lmask
        uint64_t* r = &rows[(size_t)i * LW];
        if (built[i]) return r;
        built[i] = 1;
        const rank_t* lr = link_row(lune[i].x, lune[i].k);
        const LuneVertex* lv = lune.data();
        for (int j0 = 0; j0 < L; j0 += 64) {
            uint64_t bits = 0;
            for (int j = j0; j < std::min(L, j0 + 64); ++j) bits |= (uint64_t)(lr[lv[j].k] < cur) << (j - j0);
            r[j0 >> 6] = bits;
        }
        return r;
    }
    // bits below position x of word t of a set
    static inline uint64_t below(uint64_t word, int t, int x) {
        return t < (x >> 6) ? word : t == (x >> 6) ? word & (((uint64_t)1 << (x & 63)) - 1) : 0;
    }
    // The first cofacet of the critical simplex e + {x_i : i in stack[0..depth-1]} (positions
    // decreasing): the first position above the last one whose vertex is joined to all of them.
    // It is critical iff some position below the last one is joined to it and to all but the last
    // one; cand holds the positions below stack[depth-2] that are joined to all but the last one.
    uint32_t first_cofacet(const uint64_t* cand, int depth) {
        const int x = stack[depth - 1];
        const uint64_t* r[MAXV];
        for (int k = 0; k < depth; ++k) r[k] = row(stack[k]);
        for (int t = x >> 6; t < LW; ++t) {
            uint64_t u = r[0][t];
            for (int k = 1; k < depth; ++k) u &= r[k][t];
            if (lmask) u &= lmask[t];
            if (t == (x >> 6)) u &= ~(((uint64_t)2 << (x & 63)) - 1);
            if (!u) continue;
            const int w = t * 64 + ctz64(u);
            const uint64_t* rw = row(w);
            uint64_t sibling = 0;
            for (int s = 0; s <= (x >> 6) && !sibling; ++s) sibling = below(cand[s] & rw[s], s, x);
            return (uint32_t)lune[w].x << 1 | (sibling ? 1 : 0);
        }
        return NO_FIRST;
    }
    // the critical simplex e + {x_i : i in stack[0..depth-1]} (positions decreasing)
    void record_critical(int dim, int depth, uint32_t first) {
        WORK(critical_cells);
        if (dim == 2) {
            const LuneVertex& v = lune[stack[0]];
            found2.push_back({cur, {v.x, v.ra, v.rb, first}});
            return;
        }
        int32_t tmp[MAXV];
        int m = 0, i = 0, j = depth - 1;
        const int32_t base[2] = {cur_lo, cur_hi};
        while (i < 2 && j >= 0) tmp[m++] = base[i] < lune[stack[j]].x ? base[i++] : lune[stack[j--]].x;
        while (i < 2) tmp[m++] = base[i++];
        while (j >= 0) tmp[m++] = lune[stack[j--]].x;
        found_v[dim].insert(found_v[dim].end(), tmp, tmp + m);
        found_r[dim].push_back(cur);
        found_f[dim].push_back(first);
    }
    // children of the node e + {x_i : i in stack[0..depth-1]}: cand holds their positions (not
    // empty), all below stack[depth-1]
    void walk(const uint64_t* cand, int nw, int depth) {
        int first = -1;
        for (int w = 0; w < nw && first < 0; ++w)
            if (cand[w]) first = w * 64 + ctz64(cand[w]);
        const int dim = depth + 2;
        uint64_t* nxt = &scratch[(size_t)(depth + 1) * LW];
        // at the top level, a child that is joined to the first child has a child itself
        const uint64_t* rf = dim == D ? row(first) : nullptr;
        for (int w = first >> 6; w < nw; ++w) {
            uint64_t todo = cand[w];
            if (rf) todo &= ~rf[w];
            if (w == (first >> 6)) todo &= ~((uint64_t)1 << (first & 63));
            while (todo) {
                const int x = w * 64 + ctz64(todo);
                todo &= todo - 1;
                const uint64_t* rx = row(x);
                uint64_t any = 0;
                if (dim == D) {
                    for (int t = 0; t <= w && !any; ++t) any = below(cand[t] & rx[t], t, x);
                } else
                    for (int t = 0; t <= w; ++t) any |= nxt[t] = below(cand[t] & rx[t], t, x);
                if (any && dim == D) continue;  // it has a child
                stack[depth] = x;
                if (!any) record_critical(dim, depth + 1, first_cofacet(cand, depth + 1));
                else walk(nxt, w + 1, depth + 1);
            }
        }
    }
    // the step of the edge of rank cur with partner lune[ip].x, whose lune has at least two vertices
    void forward_step(int ip) {
        if (D == 2) {
            // x is lower if it is joined to the partner; otherwise look for another neighbour
            const rank_t tag = cur + 1;
            const rank_t* lp = link_row(lune[ip].x, lune[ip].k);
            const size_t f0 = found2.size();
            bool stamped = false;
            for (int i = 0; i < L; ++i) {
                if (i == ip || lp[lune[i].k] < cur) continue;
                const int x = lune[i].x;
                if (!stamped) {
                    for (int j = 0; j < L; ++j) stamp[lune[j].x] = tag;
                    stamped = true;
                }
                // The earlier neighbours of x from the nearest on: one in the lune below x makes
                // e + {x} lower (it tends to come early). Otherwise the triangle is critical, and
                // the smallest one in the lune above x gives its first cofacet.
                WORK(attention);
                int w1 = std::numeric_limits<int>::max();
                bool lower = false;
                const uint64_t* it = nl.data() + aoff[x];
                for (const uint64_t* e = nl.data() + aoff[x + 1]; it < e && (rank_t)(*it >> 32) < cur; ++it) {
                    const int w = (int)(uint32_t)*it;
                    if (stamp[w] != tag) continue;
                    if (w < x) {
                        lower = true;
                        break;
                    }
                    w1 = std::min(w1, w);
                }
                if (lower) continue;
                uint32_t first = NO_FIRST;
                if (dim_max >= 2 && w1 != std::numeric_limits<int>::max()) {
                    // e + {x, w1} is critical iff a lune vertex below x is an earlier neighbour of w1
                    bool sibling = false;
                    const uint64_t* jt = nl.data() + aoff[w1];
                    for (const uint64_t* e = nl.data() + aoff[w1 + 1]; jt < e && (rank_t)(*jt >> 32) < cur && !sibling; ++jt) {
                        const int y = (int)(uint32_t)*jt;
                        sibling = y < x && stamp[y] == tag;
                    }
                    first = (uint32_t)w1 << 1 | (sibling ? 1 : 0);
                }
                WORK(critical_cells);
                found2.push_back({cur, {x, lune[i].ra, lune[i].rb, first}});
            }
            if (found2.size() - f0 > 1)
                std::sort(found2.begin() + f0, found2.end(), [](const Found2& u, const Found2& v) { return u.c.w < v.c.w; });
            return;
        }
        std::sort(lune.begin(), lune.begin() + L);
        LW = (L + 63) >> 6;
        if (rows.size() < (size_t)L * LW) rows.resize((size_t)L * LW);
        std::fill(rows.begin(), rows.begin() + (size_t)L * LW, (uint64_t)0);
        built.assign(L, 0);
        if (scratch.size() < (size_t)(D + 2) * LW) scratch.resize((size_t)(D + 2) * LW);
        uint64_t* cand = &scratch[0];
        for (int t = 0; t < LW; ++t) cand[t] = ~(uint64_t)0;
        if (L & 63) cand[LW - 1] = ((uint64_t)1 << (L & 63)) - 1;
        walk(cand, LW, 0);
    }

    // spanning forest, partners and critical cells
    void forward() {
        D = std::max(dim_max, 2);
        mst.assign(E, 0);
        std::vector<int32_t> uf(n);
        for (int i = 0; i < n; ++i) uf[i] = i;
        auto find = [&](int x) {
            while (uf[x] != x) x = uf[x] = uf[uf[x]];
            return x;
        };
        components = n;
        out.str("persistence intervals in dim 0:\n");
        for (size_t r = 0; r < E && components > 1; ++r) {
            const int fa = find(elo[r]), fb = find(ehi[r]);
            if (fa == fb) continue;
            uf[std::max(fa, fb)] = std::min(fa, fb);
            mst[r] = 1;
            --components;
            if (elen[r] != 0) out.bar(0, elen[r]);
        }
        for (int c = 0; c < components; ++c) out.inf(0);
        if (dim_max == 0) return;
        PHASE("spanning forest");

        stack.assign(D + 2, 0);
        crit_v.assign(D + 2, {});
        crit_r.assign(D + 2, {});
        crit_f.assign(D + 2, {});
        found_v.assign(D + 2, {});
        found_r.assign(D + 2, {});
        found_f.assign(D + 2, {});
        step.resize(E + 1);
        if (bits) forward_bits();
        else forward_lists();
        PHASE("steps");
        for (size_t r = 0; r < E; ++r)
            if (step[r].partner < 0 && !mst[r]) crit_edges.push_back((rank_t)r);
        // the critical triangles by step (those of a step are together)
        for (size_t r = 0; r <= E; ++r) step[r].c2 = 0;
        for (const Found2& f : found2) ++step[f.r + 1].c2;
        for (size_t r = 0; r < E; ++r) step[r + 1].c2 += step[r].c2;
        c2.resize(found2.size());
        for (size_t i = 0; i < found2.size();) {
            size_t j = i;
            uint32_t at = step[found2[i].r].c2;
            while (j < found2.size() && found2[j].r == found2[i].r) c2[at++] = found2[j++].c;
            i = j;
        }
        std::vector<Found2>().swap(found2);
        finish_forward();
    }

    // The forward pass with bit rows, edge by edge in order of rank: the rows of the two vertices
    // of an edge then hold the earlier edges, and their common bits are the lune. A run up to
    // dimension 1 only asks for the partner, the first common bit: its dimension 1 is reduced
    // without the critical triangles (see reduce_dimension and sweep1_column).
    void forward_bits() {
        W = (n + 63) / 64;
        G.assign((size_t)n * W, 0);
        gcount.assign(n, 0);
        glo.assign(n, W);
        ghi.assign(n, -1);
        if (scratch.size() < (size_t)(D + 3) * W) scratch.resize((size_t)(D + 3) * W);
        uint64_t* const Lw = &scratch[0];                      // the lune
        uint64_t* const A = &scratch[(size_t)(D + 2) * W];     // lune vertices not known to be lower
        LW = W;
        lmask = Lw;
        lune.resize(n);
        for (int x = 0; x < n; ++x) lune[x] = {x, 0, 0, 0};  // positions in the lune are vertices
        for (size_t r = 0; r < E; ++r) {
            const int a = elo[r], b = ehi[r];
            const uint64_t *Ga = &G[(size_t)a * W], *Gb = &G[(size_t)b * W];
            const int wl = D > 2 ? 0 : std::max(glo[a], glo[b]), wh = D > 2 ? W - 1 : std::min(ghi[a], ghi[b]);
            int p = -1, cl = W, ch = -1;
            if (dim_max < 2) {
                // only the partner is asked for
                for (int t = wl; t <= wh; ++t)
                    if (const uint64_t v = Ga[t] & Gb[t]) {
                        p = t * 64 + ctz64(v);
                        break;
                    }
            } else
                for (int t = wl; t <= wh; ++t) {
                    const uint64_t v = Ga[t] & Gb[t];
                    Lw[t] = v;
                    if (v) {
                        if (p < 0) p = t * 64 + ctz64(v);
                        if (cl > t) cl = t;
                        ch = t;
                    }
                }
            Step& st = step[r];
            st.partner = p;
            st.pa = st.pb = p < 0 ? -1 : 0;
            if (dim_max < 2) {
            } else if (p >= 0 && D > 2) {
                cur = (rank_t)r;
                cur_lo = a;
                cur_hi = b;
                walk(Lw, W, 0);
            } else if (p >= 0) {
                // The triangle e + {x} is lower iff x has an earlier neighbour below it in the lune.
                // The lune vertices joined to the partner are lower; the others are taken in
                // increasing order, and each takes its earlier neighbours above it off the list.
                const uint64_t* Gp = &G[(size_t)p * W];
                uint64_t left = 0;
                for (int t = cl; t <= ch; ++t) left |= A[t] = Lw[t] & ~Gp[t];
                A[p >> 6] &= ~((uint64_t)1 << (p & 63));
                if (left)
                    for (int t = cl; t <= ch; ++t)
                        while (A[t]) {
                            const int x = t * 64 + ctz64(A[t]);
                            const uint64_t* Gx = &G[(size_t)x * W];
                            WORK(attention);
                            uint64_t lower = 0;
                            for (int u = std::max(cl, glo[x]); u < t && !lower; ++u) lower = Lw[u] & Gx[u];
                            if (!lower) lower = Lw[t] & Gx[t] & (((uint64_t)1 << (x & 63)) - 1);
                            A[t] &= A[t] - 1;
                            const int xh = std::min(ch, ghi[x]);
                            for (int u = t; u <= xh; ++u) A[u] &= ~Gx[u];
                            if (lower) continue;
                            uint32_t first = NO_FIRST;
                            if (dim_max >= 2)
                                for (int u = t; u <= xh; ++u) {
                                    uint64_t v = Lw[u] & Gx[u];
                                    if (u == t) v &= ~(((uint64_t)2 << (x & 63)) - 1);
                                    if (!v) continue;
                                    // e + {x, w1} is critical iff a lune vertex below x is an earlier neighbour of w1
                                    const int w1 = u * 64 + ctz64(v);
                                    const uint64_t* Gw = &G[(size_t)w1 * W];
                                    uint64_t sibling = 0;
                                    for (int z = cl; z < t && !sibling; ++z) sibling = Lw[z] & Gw[z];
                                    if (!sibling) sibling = Lw[t] & Gw[t] & (((uint64_t)1 << (x & 63)) - 1);
                                    first = (uint32_t)w1 << 1 | (sibling ? 1 : 0);
                                    break;
                                }
                            WORK(critical_cells);
                            found2.push_back({(rank_t)r, {x, 0, 0, first}});
                        }
            }
            // from the next step on, the edge is an earlier one
            G[(size_t)a * W + (b >> 6)] |= (uint64_t)1 << (b & 63);
            G[(size_t)b * W + (a >> 6)] |= (uint64_t)1 << (a & 63);
            glo[a] = std::min(glo[a], b >> 6);
            ghi[a] = std::max(ghi[a], b >> 6);
            glo[b] = std::min(glo[b], a >> 6);
            ghi[b] = std::max(ghi[b], a >> 6);
            ++gcount[a];
            ++gcount[b];
        }
        lmask = nullptr;
    }

    // The forward pass with lists, vertex by vertex.
    void forward_lists() {
        mark.assign(n, 0);
        stamp.assign(n, 0);
        uint32_t dmax = 0;
        for (int v = 0; v < n; ++v) dmax = std::max(dmax, aoff[v + 1] - aoff[v]);
        lune.resize(dmax + 1);
        lrid.resize(dmax + 1);
        std::vector<uint64_t> scan_entry(dmax + 1);
        std::vector<uint32_t> scan_mark(dmax + 1);
        uint64_t* const sw = scan_entry.data();
        uint32_t* const sm = scan_mark.data();
        const uint32_t* const mk = mark.data();
        // The vertices are taken in the order of a depth-first search that goes to the nearest
        // neighbour not yet taken: the lists that the steps at a vertex read are those of its
        // neighbours, and most of them have just been read for the vertex before.
        std::vector<uint8_t> taken(n, 0);
        std::vector<uint32_t> cursor(n, 0);
        std::vector<int32_t> path;
        int fresh = 0, before = -1;
        for (int count = 0; count < n; ++count) {
            int a = -1;
#ifdef VERTICES_IN_INPUT_ORDER
            a = count;  // for measurements: the vertices as they are numbered
#endif
            while (a < 0 && !path.empty()) {
                const int v = path.back();
                const uint64_t* lv = nl.data() + aoff[v];
                const uint32_t dv = aoff[v + 1] - aoff[v];
                uint32_t c = cursor[v];
                while (c < dv && taken[(uint32_t)lv[c]]) ++c;
                cursor[v] = c;
                if (c < dv) a = (int)(uint32_t)lv[c];
                else path.pop_back();
            }
            if (a < 0) {
                while (taken[fresh]) ++fresh;
                a = fresh;
            }
            taken[a] = 1;
            path.push_back(a);
            const uint64_t* la = nl.data() + aoff[a];
            if (before >= 0) {
                // the marks of the vertex before
                const uint64_t* lz = nl.data() + aoff[before];
                for (uint32_t k = 0; k < da; ++k) mark[(uint32_t)lz[k]] = 0;
            }
            before = a;
            da = aoff[a + 1] - aoff[a];
            // The neighbours of a are numbered in order of rank, so those through edges earlier
            // than the k-th edge at a are the ones with numbers below k.
            for (uint32_t k = 0; k < da; ++k) {
                mark[(uint32_t)la[k]] = k + 1;
                lrid[k] = -1;
            }
            nlrows = 0;
            for (uint32_t k = 0; k < da; ++k) {
                const int b = (int)(uint32_t)la[k];
                if (b < a) continue;
                const rank_t r = (rank_t)(la[k] >> 32);
                // The lune: the neighbours of b through edges earlier than r that are neighbours
                // of a through earlier edges. The list of b is in order of rank and holds the
                // edge of rank r.
                LuneVertex* lv = lune.data();
                int cnt = 0, ip = 0;
                const uint64_t* it = nl.data() + aoff[b];
                for (; (rank_t)(*it >> 32) < r; ++it) {
                    // every entry is written with its mark, and kept if the neighbour is in the
                    // lune, that is, if it is a neighbour of a with a number below k (no branch)
                    const uint64_t e = *it;
                    const uint32_t m = mk[(uint32_t)e] - 1;
                    sw[cnt] = e;
                    sm[cnt] = m;
                    cnt += (int)(m < k);
                }
                for (int i = 0; i < cnt; ++i) {
                    lv[i].x = (int32_t)(uint32_t)sw[i];
                    lv[i].ra = (rank_t)(la[sm[i]] >> 32);
                    lv[i].rb = (rank_t)(sw[i] >> 32);
                    lv[i].k = sm[i];
                    ip = lv[i].x < lv[ip].x ? i : ip;
                }
                WORK_ADD(lune_merged, it - (nl.data() + aoff[b]));
                WORK_ADD(lune_vertices, cnt);
                Step& st = step[r];
                if (!cnt) {
                    st.pa = st.pb = st.partner = -1;
                    continue;
                }
                st.partner = lv[ip].x;
                st.pa = lv[ip].ra;
                st.pb = lv[ip].rb;
                if (cnt == 1) continue;
                L = cnt;
                cur = r;
                cur_lo = a;
                cur_hi = b;
                forward_step(ip);
            }
        }
    }

    // the critical cells in filtration order
    void finish_forward() {
        if (dim_max >= 2) {
            crit_v[2].reserve(3 * c2.size());
            for (size_t r = 0; r < E; ++r)
                for (uint32_t t = step[r].c2; t < step[r + 1].c2; ++t) {
                    const int a = elo[r], b = ehi[r], x = c2[t].w;
                    const int32_t tri[3] = {std::min(a, x), x < a ? a : std::min(b, x), std::max(b, x)};
                    crit_v[2].insert(crit_v[2].end(), tri, tri + 3);
                    crit_r[2].push_back((rank_t)r);
                    crit_f[2].push_back(c2[t].first);
                }
        }
        // the critical cells of the higher dimensions by step (a stable counting sort)
        for (int dim = 3; dim <= dim_max; ++dim) {
            const std::vector<rank_t>& fr = found_r[dim];
            const size_t m = fr.size(), q = dim + 1;
            std::vector<uint32_t> at(E + 1, 0);
            for (size_t i = 0; i < m; ++i) ++at[fr[i] + 1];
            for (size_t r = 0; r < E; ++r) at[r + 1] += at[r];
            crit_v[dim].resize(m * q);
            crit_r[dim].resize(m);
            crit_f[dim].resize(m);
            for (size_t i = 0; i < m; ++i) {
                const uint32_t o = at[fr[i]]++;
                std::memcpy(&crit_v[dim][o * q], &found_v[dim][i * q], q * sizeof(int32_t));
                crit_r[dim][o] = fr[i];
                crit_f[dim][o] = found_f[dim][i];
            }
            std::vector<int32_t>().swap(found_v[dim]);
            std::vector<rank_t>().swap(found_r[dim]);
            std::vector<uint32_t>().swap(found_f[dim]);
        }
        PHASE("sort critical cells");
        std::vector<uint32_t>().swap(mark);
        std::vector<rank_t>().swap(lrows);
        std::vector<rank_t>().swap(stamp);
        std::vector<uint64_t>().swap(rows);
        if (dim_max < 2 && !bits) hvec<uint64_t>().swap(nl);  // the lists serve the streams of the other kind
    }

    // the coboundaries of the edges without their lower triangles and without the triangles of
    // their own steps
    void build_coboundaries() {
        coboff.assign(E + 2, 0);
        for (size_t K = 0; K < E; ++K) {
            if (step[K].pa >= 0) ++coboff[step[K].pa + 2], ++coboff[step[K].pb + 2];
            for (uint32_t t = step[K].c2; t < step[K + 1].c2; ++t) ++coboff[c2[t].ra + 2], ++coboff[c2[t].rb + 2];
        }
        for (size_t r = 0; r < E; ++r) coboff[r + 2] += coboff[r + 1];
        cob.resize(coboff[E + 1] + 1);
        for (size_t K = 0; K < E; ++K) {
            if (step[K].pa >= 0) {
                cob[coboff[step[K].pa + 1]++] = (uint32_t)K << 1;
                cob[coboff[step[K].pb + 1]++] = (uint32_t)K << 1;
            }
            for (uint32_t t = step[K].c2; t < step[K + 1].c2; ++t) {
                cob[coboff[c2[t].ra + 1]++] = (uint32_t)K << 1 | 1;
                cob[coboff[c2[t].rb + 1]++] = (uint32_t)K << 1 | 1;
            }
        }
        coboff.pop_back();
    }

    // ------------------------------------------------------------------
    // Priority queue and hash table (as in ripser-forest)
    // ------------------------------------------------------------------
    struct HeapEntry {
        rank_t K;
        int32_t id;
        index_t C;
    };
    struct HeapCmp {
        bool operator()(const HeapEntry& a, const HeapEntry& b) const { return key_less(b.K, b.C, a.K, a.C); }
    };
    // Priority queue of stream heads: a radix heap on the rank K, since within a column keys are
    // never pushed below the last popped key. Bucket i > 0 holds keys whose highest bit differing
    // from the base `last` is bit i - 1; bucket 0 holds keys equal to it, as a binary heap on the
    // CNS index. Peeking can raise the base above the last popped key; keys pushed below the base
    // go to the small binary heap `low`, which then holds the minimum.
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

    // simplices, by key, with a number each
    struct Hash {
        std::vector<index_t> keys;
        std::vector<rank_t> ranks;  // -1: free
        std::vector<int32_t> vals;
        size_t mask = 0, count = 0;
        void init(size_t cap) {
            size_t c = 16;
            while (c < 2 * cap + 16) c <<= 1;
            keys.assign(c, 0);
            ranks.assign(c, -1);
            vals.assign(c, 0);
            mask = c - 1;
            count = 0;
        }
        static inline size_t h(rank_t r, index_t k) {
            return (size_t)(((uint64_t)k * 0x9E3779B97F4A7C15ull ^ (uint64_t)(uint32_t)r * 0xD6E8FEB86659FD93ull) >> 20);
        }
        int32_t get(rank_t r, index_t k) const {
            for (size_t i = h(r, k) & mask;; i = (i + 1) & mask) {
                if (ranks[i] == r && keys[i] == k) return vals[i];
                if (ranks[i] < 0) return -1;
            }
        }
        void put(rank_t r, index_t k, int32_t v) {
            if (2 * (count + 1) > keys.size()) {
                std::vector<index_t> ok;
                std::vector<rank_t> orr;
                std::vector<int32_t> ov;
                ok.swap(keys);
                orr.swap(ranks);
                ov.swap(vals);
                init(ok.size());
                for (size_t i = 0; i < ok.size(); ++i)
                    if (orr[i] >= 0) put(orr[i], ok[i], ov[i]);
            }
            size_t i = h(r, k) & mask;
            while (ranks[i] >= 0 && !(ranks[i] == r && keys[i] == k)) i = (i + 1) & mask;
            if (ranks[i] < 0) ++count;
            ranks[i] = r;
            keys[i] = k;
            vals[i] = v;
        }
    };

    // ------------------------------------------------------------------
    // Dimension 1: coboundary streams from the stored lists
    // ------------------------------------------------------------------
    // The upper and critical cofacets of the edge of rank R with key > (sK, sC): first those of
    // its own step (the apparent cofacet and the critical triangles of the step), then the
    // entries of its list.
    struct EdgeStream {
        rank_t R, sK;
        index_t sC;
        int32_t a, b;
        int32_t g1;         // own step: -1 before the apparent cofacet, k >= 0 before the k-th critical triangle, -2 done
        uint32_t pos, end;  // the rest of the list
        rank_t hK;          // head (RINF: none)
        index_t hC;
        uint8_t ht;
    };
    std::vector<EdgeStream> epool;
    size_t nepool = 0;

    void edge_stream_next(EdgeStream& s) const {
        const rank_t R = s.R;
        if (s.g1 != -2) {
            if (s.g1 == -1) {
                s.g1 = 0;
                const index_t C = step[R].partner;
                if (key_less(s.sK, s.sC, R, C)) {
                    s.hK = R, s.hC = C, s.ht = UPPER;
                    return;
                }
            }
            while (step[R].c2 + (uint32_t)s.g1 < step[R + 1].c2) {
                const index_t C = c2[step[R].c2 + (uint32_t)s.g1++].w;
                if (key_less(s.sK, s.sC, R, C)) {
                    s.hK = R, s.hC = C, s.ht = CRITICAL;
                    return;
                }
            }
            s.g1 = -2;
        }
        while (s.pos < s.end) {
            const uint32_t x = cob[s.pos++];
            const rank_t K = (rank_t)(x >> 1);
            // the triangle is the union of the two edges; outside its maximal edge it has the
            // vertex of rho that is not on that edge
            const index_t C = (s.a == elo[K] || s.a == ehi[K]) ? s.b : s.a;
            if (K == s.sK && C <= s.sC) continue;
            s.hK = K, s.hC = C, s.ht = (x & 1) ? CRITICAL : UPPER;
            return;
        }
        s.hK = RINF;
    }
    int make_edge_stream(rank_t R, rank_t sK, index_t sC) {
        WORK(streams);
        if (nepool == epool.size()) epool.emplace_back();
        EdgeStream& s = epool[nepool++];
        s.R = R, s.sK = sK, s.sC = sC;
        s.a = elo[R], s.b = ehi[R];
        s.g1 = (sK <= R && step[R].partner >= 0) ? -1 : -2;
        s.pos = coboff[R], s.end = coboff[R + 1];
        if (sK > R) s.pos = (uint32_t)(std::lower_bound(&cob[s.pos], &cob[s.end], (uint32_t)sK << 1) - &cob[0]);
        edge_stream_next(s);
#ifndef NDEBUG
        const int32_t v[2] = {s.a, s.b};
        dbg_init((int)nepool - 1, v, 2, sK, sC);
        dbg_head((int)nepool - 1, s.hK, s.hC);
#endif
        if (s.hK == RINF) {
            --nepool;
            return -1;
        }
        return (int)nepool - 1;
    }

    // ------------------------------------------------------------------
    // Dimension 1: following a working column edge by edge
    // ------------------------------------------------------------------
    // The working column f is a set of edges, one bit per rank. Suppose that its coboundary is 0
    // on the triangles of all steps before that of the edge e = {a, b} of rank K, and let p be
    // the partner of e.
    // 1. The apparent cofacet e + {p} has the coefficient f(e) + f(ap) + f(bp). If it is 1, the
    //    reduction by this apparent cofacet adds e to f. After that, f(e) = f(ap) + f(bp).
    // 2. The first triangle e + {w} of the step with coefficient f(e) + f(aw) + f(bw) = 1 is
    //    critical (see the header of ripser-forest.cpp), so it is enough to look at the critical
    //    triangles of the step, in order. Such a triangle is the pivot unless another column
    //    owns it; then the reduction column of that column is added to f, and the search goes on.
    std::vector<uint64_t> fbits;
    std::vector<rank_t> ftouched;
    inline bool fget(rank_t r) const { return ((fbits[(size_t)r >> 6] >> (r & 63)) & 1) != 0; }
    inline void fflip(rank_t r) {
        WORK(sweep_flips);
        fbits[(size_t)r >> 6] ^= (uint64_t)1 << (r & 63);
        ftouched.push_back(r);
    }
#ifndef NDEBUG
    // every triangle of the step of the edge of rank K has coefficient 0 in the coboundary of f
    void dbg_step_done(rank_t K) const {
        const int a = elo[K], b = ehi[K];
        for (int w = 0; w < n; ++w) {
            if (w == a || w == b) continue;
            const rank_t ra = rk(a, w), rb = rk(b, w);
            if (ra < K && rb < K) assert(!(fget(K) ^ fget(ra) ^ fget(rb)));
        }
    }
#endif
    // Continue the reduction of a column of dimension 1 edge by edge. On entry the working column
    // is given by wl (ranks, with multiplicity), and its coboundary is 0 on every triangle whose
    // maximal edge has rank < K0. Returns true if there is a pivot (pK, pC); wl then holds the
    // working column, each edge once. Returns false if the column has no pivot.
    bool sweep_column(rank_t K0, std::vector<rank_t>& wl, const Hash& pivots, const std::vector<rank_t>& col_ranks,
                      const std::vector<uint32_t>& col_start, rank_t& pK, index_t& pC) {
        WORK(sweeps);
        if (fbits.empty()) fbits.assign((E + 63) / 64 + 1, 0);
        ftouched.clear();
        std::sort(wl.begin(), wl.end());
        for (size_t t = 0; t < wl.size();) {
            size_t u = t;
            while (u < wl.size() && wl[u] == wl[t]) ++u;
            if ((u - t) & 1) fflip(wl[t]);
            t = u;
        }
        const Step* S = step.data();
        for (rank_t K = K0; (size_t)K < E; ++K) {
            WORK(sweep_steps);
            const rank_t x = S[K].pa;
            if (x >= 0 && (fget(x) != fget(S[K].pb)) != fget(K)) {
                WORK(apparent_reductions);
                fflip(K);
            }
            for (uint32_t t = S[K].c2; t < S[K + 1].c2; ++t) {
                if (!(fget(K) ^ fget(c2[t].ra) ^ fget(c2[t].rb))) continue;
                WORK(sweep_tests);
                const index_t C = c2[t].w;
                const int32_t j = pivots.get(K, C);
                if (j < 0) {
                    wl.clear();
                    for (rank_t r : ftouched)
                        if (fget(r)) {
                            wl.push_back(r);
                            fbits[(size_t)r >> 6] &= ~((uint64_t)1 << (r & 63));
                        }
                    pK = K;
                    pC = C;
                    return true;
                }
                WORK(collisions);
                for (uint32_t i = col_start[j]; i < col_start[j + 1]; ++i) fflip(col_ranks[i]);
            }
#ifndef NDEBUG
            dbg_step_done(K);
#endif
        }
        for (rank_t r : ftouched) fbits[(size_t)r >> 6] &= ~((uint64_t)1 << (r & 63));
        return false;
    }
#ifndef NDEBUG
    // A reduction column of dimension 1 with pivot (pK, pC), as m ranks: its coboundary is 0 on
    // every triangle before the pivot and 1 on the pivot, which is critical (brute force over the
    // triangles that contain one of the edges).
    void dbg_check_cocycle(const rank_t* edges, size_t m, rank_t pK, index_t pC) const {
        std::vector<uint8_t> f(E, 0);
        for (size_t i = 0; i < m; ++i) {
            assert(!f[edges[i]]);
            f[edges[i]] = 1;
        }
        bool pivot_seen = false;
        for (size_t i = 0; i < m; ++i)
            for (int w = 0; w < n; ++w) {
                int32_t tri[3] = {elo[edges[i]], ehi[edges[i]], w};
                if (w == tri[0] || w == tri[1]) continue;
                std::sort(tri, tri + 3);
                int iu = 0, iv = 0;
                const rank_t K = brute_key(tri, 3, &iu, &iv);
                if (K == RINF) continue;
                const index_t C = tri[3 - iu - iv];
                const int coefficient = f[rk(tri[0], tri[1])] ^ f[rk(tri[0], tri[2])] ^ f[rk(tri[1], tri[2])];
                if (K == pK && C == pC) {
                    assert(coefficient == 1 && brute_type(tri, 3) == CRITICAL);
                    pivot_seen = true;
                } else
                    assert(!coefficient || key_less(pK, pC, K, C));
            }
        assert(pivot_seen);
    }
#endif

    void reduce_dimension_1(Hash& pivots) {
        out.str("persistence intervals in dim 1:\n");
        const size_t ncols = crit_edges.size();
        pivots.init(ncols);
        std::vector<rank_t> col_ranks;        // reduction columns of the columns with a pivot
        std::vector<uint32_t> col_start(1, 0);
        std::vector<rank_t> wl;               // the working column, with multiplicity
        RadixHeap heap;
        auto hpush = [&](int id) {
            if (id >= 0) heap.push({epool[id].hK, id, epool[id].hC});
        };
        for (size_t ci = ncols; ci-- > 0;) {
            const rank_t R = crit_edges[ci];
            WORK(columns);
            assert(step[R].partner < 0 && !mst[R]);
            const value_t birth = elen[R];
            nepool = 0;
            heap.clear();
            wl.assign(1, R);
            hpush(make_edge_stream(R, 0, -1));
#ifndef NDEBUG
            rank_t lastK = -1;
            index_t lastC = -1;
#endif
            for (;;) {
                bool found = false, swept = false;
                rank_t pK = 0;
                index_t pC = 0;
                uint8_t ptype = 0;
                if (sweep_after >= 0 && (long long)nepool >= sweep_after && !heap.empty() &&
                    (!sweep_auto || (uint64_t)nepool * SWEEP_STEPS >= E - (size_t)heap.top().K)) {
                    // The working column is large: follow it edge by edge instead. Every key in
                    // the heap has rank at least that of the top, so the coboundary of the working
                    // column is 0 on the triangles of the earlier steps: on the upper and critical
                    // ones because the streams have passed them, and then on the lower ones as
                    // well, since the first triangle with coefficient 1 is never lower.
                    found = sweep_column(heap.top().K, wl, pivots, col_ranks, col_start, pK, pC);
                    swept = true;
                    ptype = CRITICAL;
                    heap.clear();
                } else
                    while (!heap.empty()) {
                        const int s0 = heap.pop();
                        EdgeStream& h = epool[s0];
                        pK = h.hK;
                        pC = h.hC;
                        ptype = h.ht;
#ifndef NDEBUG
                        assert(key_less(lastK, lastC, pK, pC));  // heads leave the heap in filtration order
                        lastK = pK;
                        lastC = pC;
                        dbg_consume(s0, pK, pC, ptype);
#endif
                        int parity = 1;
                        WORK(heads);
                        edge_stream_next(h);
#ifndef NDEBUG
                        dbg_head(s0, h.hK, h.hC);
#endif
                        if (h.hK != RINF) hpush(s0);
                        while (!heap.empty() && heap.top().K == pK && heap.top().C == pC) {
                            const int s1 = heap.pop();
                            parity ^= 1;
                            WORK(heads);
#ifndef NDEBUG
                            dbg_consume(s1, pK, pC, ptype);
#endif
                            edge_stream_next(epool[s1]);
#ifndef NDEBUG
                            dbg_head(s1, epool[s1].hK, epool[s1].hC);
#endif
                            if (epool[s1].hK != RINF) hpush(s1);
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
                if (!swept) {
                    const int32_t j = pivots.get(pK, pC);
                    if (j >= 0) {
                        WORK(collisions);
                        for (uint32_t t = col_start[j]; t < col_start[j + 1]; ++t) {
                            WORK(readds);
                            hpush(make_edge_stream(col_ranks[t], pK, pC));
                            wl.push_back(col_ranks[t]);
                        }
                        continue;
                    }
                    if (ptype == UPPER) {
                        // reduction by an apparent cofacet: its apparent facet is the edge of the step
                        WORK(apparent_reductions);
                        hpush(make_edge_stream(pK, pK, pC));
                        wl.push_back(pK);
                        continue;
                    }
                    std::sort(wl.begin(), wl.end());
                    size_t k = 0;
                    for (size_t t = 0; t < wl.size();) {
                        size_t u = t;
                        while (u < wl.size() && wl[u] == wl[t]) ++u;
                        if ((u - t) & 1) wl[k++] = wl[t];
                        t = u;
                    }
                    wl.resize(k);
                }
                // critical: a new pivot
                WORK(pairs);
                const value_t death = elen[pK];
                if (death > birth * out.ratio) out.bar(birth, death);
                pivots.put(pK, pC, (int32_t)col_start.size() - 1);
                col_ranks.insert(col_ranks.end(), wl.begin(), wl.end());
                col_start.push_back((uint32_t)col_ranks.size());
#ifndef NDEBUG
                dbg_check_cocycle(&col_ranks[col_start[col_start.size() - 2]], wl.size(), pK, pC);
#endif
                break;
            }
        }
    }

    // ------------------------------------------------------------------
    // Dimensions 2 and higher: lazy coboundary streams (upper and critical cofacets only)
    // ------------------------------------------------------------------
    // The cofacets rho + {w} of a simplex rho whose maximal edge has rank R: w is a common
    // neighbour of the vertices of rho, and the key of the cofacet has the rank max(R, largest
    // rank of an edge from w to rho). A new stream carries a lower bound for its head: R if the
    // step of rho can hold cofacets above the floor of the stream, and otherwise the first rank
    // above the floor among the edges at the vertices of rho. When the bound is reached, the
    // common neighbours are found from the lists of the vertices. They are kept in increasing
    // order, each with the largest rank of its edges to rho, and those whose cofacets lie above
    // the floor are sorted by rank and then by w, which is the filtration order of the cofacets.
    // A cofacet is classified when it becomes the head.
    struct Stream {
        int32_t v[MAXV];
        int32_t q;
        rank_t R;
        rank_t sK;  // floor: only cofacets with key > (sK, sC)
        index_t sC;
        int32_t ap;          // rho is the apparent facet of rho + {ap}: only w > ap in its step (-1: none)
        uint32_t sbeg, send;  // common neighbours (w << 32 | largest rank) in surv, by increasing w
        uint32_t cur, cend;  // candidates (rank << 32 | w << 3 | i) in cands, where {v[i], w} is the
                             // maximal edge of the cofacet if its rank is above R; cend < cur: not
                             // found yet
        // With the rank matrix: the next vertex to look at in the own step (-1: the step is done),
        // and for the list by rank of every vertex v[i], which is walked on its own: where the walk
        // has got to; the key (cK, cC) of the next cofacet from this list with its vertex and
        // type, or with cC < 0 a lower bound cK for its rank (RINF: none is left); and the
        // number of entries that the next walk passes at least.
        int32_t g1;
        uint32_t pos[MAXV];
        rank_t cK[MAXV];
        index_t cC[MAXV];
        int32_t cw[MAXV];
        uint8_t ct[MAXV];
        uint16_t st[MAXV];
        int8_t hsrc;  // the list that the head comes from
        rank_t hK;           // head: its key, or a lower bound if hC < 0 (RINF: none)
        index_t hC;
        int32_t hw;
        uint8_t ht;
    };
    std::vector<int32_t> own_buf;  // candidates of an own step
    std::vector<Stream> pool;
    size_t npool = 0;
    std::vector<uint64_t> cands, surv;
    size_t ncands = 0, nsurv = 0;  // the parts of cands and surv in use
    // mmark[w] == (tag << 3 | i) << 32 | rank: w is a neighbour of the vertices of rho looked at so
    // far, the largest rank of its edges to them is rank, and that edge goes to v[i]
    std::vector<uint64_t> mmark;
    uint32_t mtag = 1;

    // The common neighbours of the vertices of rho. The lists are taken by increasing length.
    // The neighbours of the first vertex are marked with a tag and the rank of the edge; the
    // list of the i-th vertex raises the tag of the neighbours marked by all lists before it, and
    // the rank to the largest so far. The last list, or the first one with a search in the last
    // if few neighbours are left, gives the common neighbours in increasing order.
    void materialize(Stream& s) {
        WORK(materialized);
        const int q = s.q;
        int32_t u[MAXV], ui[MAXV];
        for (int i = 0; i < q; ++i) {
            int j = i;
            for (; j > 0 && aoff[u[j - 1] + 1] - aoff[u[j - 1]] > aoff[s.v[i] + 1] - aoff[s.v[i]]; --j)
                u[j] = u[j - 1], ui[j] = ui[j - 1];
            u[j] = s.v[i], ui[j] = i;
        }
        if (mtag > (1u << 29) - 2 * MAXV) {
            std::fill(mmark.begin(), mmark.end(), (uint64_t)0);
            mtag = 1;
        }
        const uint32_t base = mtag;
        mtag += q;
        uint64_t* const mm = mmark.data();
        {
            const uint64_t head = ((uint64_t)base << 3 | (uint32_t)ui[0]) << 32;
            for (const uint64_t *x = abegin(u[0]), *e = aend(u[0]); x < e; ++x) mm[*x >> 32] = head | (uint32_t)*x;
        }
        size_t left = aend(u[0]) - abegin(u[0]);
        for (int i = 1; i < q - 1; ++i) {
            left = 0;
            const uint64_t raised = (uint64_t)(base + i) << 35, here = raised | (uint64_t)ui[i] << 32;
            for (const uint64_t *x = abegin(u[i]), *e = aend(u[i]); x < e; ++x) {
                const uint32_t w = (uint32_t)(*x >> 32);
                const uint64_t m = mm[w];
                if ((uint32_t)(m >> 35) != base + i - 1) continue;
                const uint32_t r = (uint32_t)*x;
                mm[w] = r > (uint32_t)m ? here | r : raised | (m & 0x7ffffffffull);
                ++left;
            }
        }
        WORK_ADD(merged, left);
        // room for all that this list can yield
        const size_t room = aend(u[0]) - abegin(u[0]);
        if (surv.size() < nsurv + room) surv.resize(std::max(nsurv + room, 2 * surv.size()));
        if (cands.size() < ncands + room) cands.resize(std::max(ncands + room, 2 * cands.size()));
        uint64_t *sp = surv.data() + nsurv, *cp = cands.data() + ncands;
        s.sbeg = (uint32_t)nsurv;
        s.cur = (uint32_t)ncands;
        const rank_t R = s.R;
        const uint32_t want = base + q - 2;
        const int last = u[q - 1];
        auto emit = [&](uint32_t w, uint64_t m, rank_t rlast) {
            rank_t K = (rank_t)(uint32_t)m;
            uint32_t imax = (uint32_t)(m >> 32) & 7;
            if (rlast > K) K = rlast, imax = (uint32_t)ui[q - 1];
            *sp++ = (uint64_t)w << 32 | (uint32_t)K;
            if (K < R) {
                if (s.sK > R || (int32_t)w <= s.ap) return;
                K = R, imax = 0;
            } else if (K < s.sK)
                return;
            *cp++ = (uint64_t)(uint32_t)K << 32 | (uint64_t)w << 3 | imax;
        };
        if (left * 8 < (size_t)(aend(last) - abegin(last))) {
            for (const uint64_t *x = abegin(u[0]), *e = aend(u[0]); x < e; ++x) {
                const uint32_t w = (uint32_t)(*x >> 32);
                const uint64_t m = mm[w];
                if ((uint32_t)(m >> 35) != want) continue;
                const rank_t r = rk(last, (int)w);
                if (r != RINF) emit(w, m, r);
            }
        } else
            for (const uint64_t *x = abegin(last), *e = aend(last); x < e; ++x) {
                const uint32_t w = (uint32_t)(*x >> 32);
                const uint64_t m = mm[w];
                if ((uint32_t)(m >> 35) == want) emit(w, m, (rank_t)(uint32_t)*x);
            }
        nsurv = sp - surv.data();
        ncands = cp - cands.data();
        s.send = (uint32_t)nsurv;
        s.cend = (uint32_t)ncands;
        WORK_ADD(candidates, s.cend - s.cur);
        if (s.cend - s.cur > 1) std::sort(cands.begin() + s.cur, cands.begin() + s.cend);
    }

    // The type of the cofacet tau = rho + {w} (sorted vertices) with key rank K; its maximal edge
    // is that of rho if K == R, and {v[imax], w} otherwise. Let m be the smallest vertex of tau
    // outside the maximal edge. tau is lower iff some vertex below m is an earlier neighbour of
    // all vertices of tau; such a vertex is a common neighbour y of rho whose largest rank is
    // below K, with {w, y} of rank below K. Otherwise tau is upper iff no vertex below m is an
    // earlier neighbour of all vertices of tau except m.
    CellType classify(const Stream& s, rank_t K, int w, int imax, const int32_t* tau) const {
        const int q = s.q;
        int eu, ev, m;
        if (K == s.R) {
            eu = elo[K], ev = ehi[K];
            m = w;
            for (int i = 0; i < q; ++i)
                if (s.v[i] != eu && s.v[i] != ev) {
                    m = std::min(m, s.v[i]);
                    break;
                }
            // with ap an earlier neighbour of w, the cofacet has the child obtained by adding ap
            if (s.ap >= 0 && rk(w, s.ap) < K) return LOWER;
        } else {
            eu = std::min(s.v[imax], w), ev = std::max(s.v[imax], w);
            m = s.v[imax == 0 ? 1 : 0];
        }
        bool any = false;
        for (const uint64_t *y = &surv[s.sbeg], *e = &surv[s.send]; y < e; ++y) {
            const int x = (int)(*y >> 32);
            if (x >= m) break;
            if ((rank_t)(uint32_t)*y >= K) continue;
            any = true;
            if (rk(w, x) < K) return LOWER;
        }
        if (m == w) return any ? CRITICAL : UPPER;  // tau without m is rho
        const int p = step[K].partner;
        if (p == m) return UPPER;
        WORK(classify_scans);
        // the vertices of tau other than m; is some x with p <= x < m an earlier neighbour of all?
        int32_t us[MAXV + 1];
        int nu = 0;
        us[nu++] = eu;
        us[nu++] = ev;
        bool pin = true;
        for (int i = 0; i <= q; ++i)
            if (tau[i] != eu && tau[i] != ev && tau[i] != m) {
                us[nu++] = tau[i];
                pin = pin && rk(tau[i], p) < K;
            }
        if (pin) return CRITICAL;
        int best = 0;
        for (int i = 1; i < nu; ++i)
            if (aoff[us[i] + 1] - aoff[us[i]] < aoff[us[best] + 1] - aoff[us[best]]) best = i;
        std::swap(us[0], us[best]);
        const uint64_t* e = aend(us[0]);
        for (const uint64_t* it = seek(abegin(us[0]), e, p + 1); it < e; ++it) {
            const int x = (int)(*it >> 32);
            if (x >= m) break;
            if ((rank_t)(uint32_t)*it >= K) continue;
            bool all = true;
            for (int i = 1; i < nu && all; ++i) all = rk(us[i], x) < K;
            if (all) return CRITICAL;
        }
        return UPPER;
    }

    // ---- with the rank matrix ----
    // The vertices y in [lo, hi) with rows[j][y] < K for all j < k, in increasing order: f(y) is
    // called for each, and the scan stops when it returns true.
    template <class F>
    inline void scan_rows(const rank_t* const* rows, int k, int lo, int hi, rank_t K, F&& f, const rank_t* not_in = nullptr) const {
#ifndef NO_SIMD
        const vranks kv = vrank(K);
        for (int y = lo; y < hi; y += 4) {
            vmask m = vless(rows[0] + y, kv);
            for (int j = 1; j < k; ++j)
                m = vand(m, vless(rows[j] + y, kv));
            if (not_in) m = vand_not(m, vless(not_in + y, kv));
            int mask = vbits(m);
            if (y + 4 > hi) mask &= (1 << (hi - y)) - 1;
            for (; mask; mask &= mask - 1)
                if (f(y + __builtin_ctz(mask))) return;
        }
#else
        for (int y = lo; y < hi; ++y) {
            bool all = !not_in || not_in[y] >= K;
            for (int j = 0; j < k && all; ++j) all = rows[j][y] < K;
            if (all && f(y)) return;
        }
#endif
    }
    // The cofacets of rho in its own step: the vertices w that are joined to all vertices of rho
    // by edges earlier than R, in increasing order, at [sbeg, cend) in cands. Those above ap are
    // the candidates.
    // The rank at which the list by rank of v goes on from pos. At the end of the sorted list this
    // is the number E of sorted edges, a lower bound, if v has edges beyond the horizon, and RINF
    // if not.
    inline rank_t list_head(int v, uint32_t pos) const {
        if (pos < aoff[v + 1]) return (rank_t)(nl[pos] >> 32);
        return lazy && open_at(v) ? (rank_t)E : RINF;
    }
    // the head of the stream from its lists: the smallest key, where a lower bound comes before
    // the cofacets of its rank
    inline void refresh(Stream& s) const {
        int src = 0;
        for (int i = 1; i < s.q; ++i)
            if (key_less(s.cK[i], s.cC[i], s.cK[src], s.cC[src])) src = i;
        s.hK = s.cK[src], s.hC = s.cC[src], s.hw = s.cw[src], s.ht = s.ct[src];
        s.hsrc = (int8_t)src;
    }
    // The type of the cofacet with maximal edge {eu, ev} of rank K and the other vertices
    // res[0] < ... < res[nr - 1]. Let m = res[0], and p the partner of the maximal edge, which is
    // at most m. The cofacet is lower iff some vertex below m is joined to all its vertices by
    // edges earlier than K, and otherwise upper iff no vertex below m is joined so to all its
    // vertices except m.
    inline CellType classify_matrix(const int32_t* res, int nr, rank_t K, int eu, int ev) const {
        const int m = res[0], p = partner_of(K);
        if (p == m) return UPPER;
        bool pin = true;  // p is joined to all vertices except m
        for (int i = 1; i < nr; ++i) pin = pin && rrow(res[i])[p] < K;
        if (pin && rrow(m)[p] < K) return LOWER;
        return classify_search(res, nr, K, eu, ev, p, pin);
    }
    // the rest of classify_matrix: p is not joined to all vertices
    CellType classify_search(const int32_t* res, int nr, rank_t K, int eu, int ev, int p, bool pin) const {
        const int m = res[0];
        const rank_t* rows[MAXV];
        int nrows = 0;
        rows[nrows++] = rrow(eu);
        rows[nrows++] = rrow(ev);
        for (int i = 1; i < nr; ++i) rows[nrows++] = rrow(res[i]);
        const rank_t* rm = rrow(m);
        // the earlier neighbours of m from the nearest on, for a while: one that is joined to the
        // other vertices as well tends to come early (up to tetrahedra; above, the scan is shorter)
        if (nr <= WITNESS_NR) {
            const uint64_t* it = nl.data() + aoff[m];
            const uint64_t* const e = nl.data() + aoff[m + 1];
            int left = WITNESS_CAP;
            for (; it < e && (rank_t)(*it >> 32) < K && left; ++it, --left) {
                const int y = (int)(uint32_t)*it;
                if (y <= p || y >= m) continue;
                bool all = true;
                for (int j = 0; j < nrows && all; ++j) all = rows[j][y] < K;
                if (all) return LOWER;
            }
            if (left && pin) return CRITICAL;  // all earlier neighbours of m have been seen
        }
        WORK(classify_scans);
        bool sibling = pin, child = false;
        scan_rows(rows, nrows, p + 1, m, K, [&](int y) {
            sibling = true;
            return child = rm[y] < K;
        });
        return child ? LOWER : sibling ? CRITICAL : UPPER;
    }
    // the index of a simplex in its step: that of its vertices outside the maximal edge
    inline index_t res_index_of(const int32_t* res, int nr) const {
        index_t c = 0;
        for (int i = 0; i < nr; ++i) c += B(res[i], i + 1);
        return c;
    }
#ifndef NDEBUG
    // the vertices res, eu and ev have the key rank K and the type t
    void dbg_check_type(const int32_t* res, int nr, int eu, int ev, rank_t K, CellType t) const {
        int32_t tau[MAXV];
        int k = 0;
        for (int i = 0; i < nr; ++i) tau[k++] = res[i];
        tau[k++] = eu;
        tau[k++] = ev;
        std::sort(tau, tau + k);
        assert(brute_key(tau, k) == K && brute_type(tau, k) == t);
    }
#endif
    // The cofacets rho + {w} in the step of rho, where w is joined to all vertices of rho by edges
    // earlier than R, by increasing w from s.g1 on. They are looked for only when the stream gets
    // to them: the rows of the vertices of rho are scanned up to the first cofacet above the
    // floor that is not lower, which becomes the head. A vertex w that is joined by an earlier
    // edge to a vertex f below it that is joined so to all vertices of rho gives a lower cofacet;
    // f is the vertex ap of a lower rho, or the partner of an edge rho. Returns false if the step
    // has no such cofacet left.
    bool own_next(Stream& s) {
        const int q = s.q;
        const rank_t R = s.R;
        const int eu = elo[R], ev = ehi[R];
        const rank_t* rows[MAXV];
        int32_t rs[MAXV], res[MAXV];
        int nrs = 0;
        for (int i = 0; i < q; ++i) {
            rows[i] = rrow(s.v[i]);
            if (s.v[i] != eu && s.v[i] != ev) rs[nrs++] = s.v[i];
        }
        const int f = s.ap >= 0 ? s.ap : q == 2 ? partner_of(R) : -1;
        const rank_t* rf = f >= 0 ? rrow(f) : nullptr;
        bool found = false;
        // (assertion builds take the vertices joined to f as well, to check that they give lower cofacets)
#ifdef NDEBUG
        const rank_t* const not_in = rf;
#else
        const rank_t* const not_in = nullptr;
#endif
        // w is the next vertex joined to all vertices of rho by earlier edges (and not to f)
        auto take = [&](int w) {
            WORK(candidates);
            // the vertices of rho outside its maximal edge, with w
            int k = 0;
            for (int j = 0; j < nrs; ++j) {
                if (k == j && w < rs[j]) res[k++] = w;
                res[k++] = rs[j];
            }
            if (k == nrs) res[k++] = w;
#ifndef NDEBUG
            if (rf && rf[w] < R) {
                assert(w > f);
                dbg_check_type(res, nrs + 1, eu, ev, R, LOWER);
                return false;
            }
#endif
            const CellType t = classify_matrix(res, nrs + 1, R, eu, ev);
#ifndef NDEBUG
            dbg_check_type(res, nrs + 1, eu, ev, R, t);
#endif
            if (t == LOWER) {
                WORK(lower_skipped);
                return false;
            }
            const index_t C = res_index_of(res, nrs + 1);
            if (R == s.sK && C <= s.sC) return false;
            s.hK = R, s.hC = C, s.hw = w, s.ht = t;
            s.g1 = w + 1;
            return found = true;
        };
        // These vertices are among the earlier neighbours of both vertices of the maximal edge. If
        // one of them has few earlier edges, they are taken from its list and sorted.
        const uint32_t la = epos.empty() ? (uint32_t)n : epos[2 * (size_t)R], lb = epos.empty() ? (uint32_t)n : epos[2 * (size_t)R + 1];
        if ((uint64_t)std::min(la, lb) * PREFIX_RATIO < (uint64_t)(n - s.g1)) {
            const int v = la <= lb ? eu : ev;
            const rank_t* ro = rrow(la <= lb ? ev : eu);
            const rank_t* rr[MAXV];
            for (int j = 0; j < nrs; ++j) rr[j] = rrow(rs[j]);
            own_buf.clear();
            const uint64_t* it = nl.data() + aoff[v];
            for (const uint64_t* const e = it + std::min(la, lb); it < e; ++it) {
                const int x = (int)(uint32_t)*it;
                if (x < s.g1 || ro[x] >= R || (not_in && not_in[x] < R)) continue;
                bool in = true;
                for (int j = 0; j < nrs && in; ++j) in = rr[j][x] < R;
                if (in) own_buf.push_back(x);
            }
            std::sort(own_buf.begin(), own_buf.end());
            for (size_t i = 0; i < own_buf.size() && !take(own_buf[i]); ++i) {
            }
        } else
            scan_rows(rows, q, s.g1, n, R, take, not_in);
        if (!found) s.g1 = -1;
        return found;
    }
    // refine() with the rank matrix: first the own step, then the lists by rank of the vertices of
    // rho. Every list is walked on its own, as far as the bound and not beyond a cofacet that
    // another list of the stream has found; a list that has not found its next cofacet keeps the
    // rank of its next entry as a lower bound.
    void refine_matrix(Stream& s, rank_t bound) {
        if (s.g1 >= 0) {
            if (s.R > bound) {
                s.hK = s.R;
                s.hC = -1;
                return;
            }
            if (own_next(s)) return;
        }
        const int q = s.q;
        for (int i = 0; i < q; ++i)
            if (s.cC[i] >= 0) bound = std::min(bound, s.cK[i]);
        for (int i = 0; i < q; ++i)
            if (s.cC[i] < 0 && s.cK[i] <= bound) switch (q) {
                case 2: walk_list<2>(s, i, bound); break;
                case 3: walk_list<3>(s, i, bound); break;
                case 4: walk_list<4>(s, i, bound); break;
                default: walk_list<0>(s, i, bound);
                }
        refresh(s);
    }
    // The walk of the list by rank of v[i], for a simplex with Q vertices (0: any number), so that
    // the loops over the other vertices unroll. An entry w of rank K gives a cofacet with the
    // maximal edge {v[i], w} iff the ranks from w to the other vertices are below K. The walk ends
    // at the first such cofacet above the floor that is not lower, or beyond the bound; it goes
    // on beyond the bound until it has passed a number of entries (WALK_MIN; for a stream from a
    // stored reduction column WALK_FIRST at first, and twice as many each time), so that a stream
    // does not return to the heap after every few entries.
    template <int Q> void walk_list(Stream& s, int i, rank_t bound) {
        const int q = Q ? Q : s.q;
        const int v = s.v[i];
        uint32_t pos = s.pos[i];
        const uint32_t end = aoff[v + 1];
        if (pos < end) bound = std::max(bound, (rank_t)(nl[std::min(pos + s.st[i], end - 1)] >> 32));
        s.st[i] = (uint16_t)std::min<uint32_t>(2 * s.st[i], WALK_MIN);
        const rank_t* rr[MAXV];
        int32_t res[MAXV];
        for (int j = 0, k = 0; j < q; ++j)
            if (j != i) rr[k] = rrow(s.v[j]), res[k++] = s.v[j];
        for (; pos < end; ++pos) {
            const uint64_t x = nl[pos];
            const rank_t K = (rank_t)(x >> 32);
            if (K > bound) {
                s.pos[i] = pos;
                s.cK[i] = K;
                s.cC[i] = -1;
                return;
            }
            const int w = (int)(uint32_t)x;
            bool cofacet = true;
            for (int j = 0; j < q - 1; ++j) cofacet &= rr[j][w] < K;
            if (!cofacet) continue;
            WORK(candidates);
            const CellType t = classify_matrix(res, q - 1, K, std::min(v, w), std::max(v, w));
#ifndef NDEBUG
            dbg_check_type(res, q - 1, v, w, K, t);
#endif
            if (t == LOWER) {
                WORK(lower_skipped);
                continue;
            }
            const index_t C = res_index_of(res, q - 1);
            if (K == s.sK && C <= s.sC) continue;
            s.pos[i] = pos + 1;
            s.cK[i] = K, s.cC[i] = C, s.cw[i] = w, s.ct[i] = (uint8_t)t;
            return;
        }
        s.pos[i] = end;
        s.cK[i] = list_head(v, end);
        s.cC[i] = -1;
    }

    // The head of s is a lower bound: classify the candidates with rank <= bound until an upper
    // or critical cofacet above the floor is found, which becomes the head; otherwise the rank of
    // the next candidate is the new lower bound.
    void refine(Stream& s, rank_t bound) {
        if (!rmat.empty()) {
            refine_matrix(s, bound);
            return;
        }
        if (s.cend < s.cur) materialize(s);
        const int q = s.q;
        int32_t tau[MAXV];
        while (s.cur < s.cend) {
            const uint64_t x = cands[s.cur];
            const rank_t K = (rank_t)(x >> 32);
            if (K > bound) {
                s.hK = K;
                s.hC = -1;
                return;
            }
            ++s.cur;
            const int w = (int)((uint32_t)x >> 3), imax = (int)(x & 7);
            with_vertex(s.v, q, w, tau);
            const index_t C = K == s.R ? res_index(tau, q + 1, elo[K], ehi[K]) : res_index(s.v, q, s.v[imax], -1);
            if (K == s.sK && C <= s.sC) continue;
            const CellType t = classify(s, K, w, imax, tau);
#ifndef NDEBUG
            assert(brute_key(tau, q + 1) == K && brute_type(tau, q + 1) == t);
#endif
            if (t == LOWER) {
                WORK(lower_skipped);
                continue;
            }
            s.hK = K, s.hC = C, s.hw = w, s.ht = t;
            return;
        }
        s.hK = RINF;
    }
    // the head of s has been used: the next candidate gives a lower bound
    inline void consume(Stream& s) const {
        if (rmat.empty()) {
            s.hC = -1;
            s.hK = s.cur < s.cend ? (rank_t)(cands[s.cur] >> 32) : RINF;
        } else if (s.g1 >= 0) {
            s.hK = s.R;  // the own step goes on
            s.hC = -1;
        } else {
            const int i = s.hsrc;
            s.cK[i] = list_head(s.v[i], s.pos[i]);
            s.cC[i] = -1;
            refresh(s);
        }
    }
    // first rank >= lb among the edges at v
    inline rank_t next_rank(int v, rank_t lb) const {
        const uint64_t* e = nl.data() + aoff[v + 1];
        const uint64_t* it = std::lower_bound(nl.data() + aoff[v], e, (uint64_t)lb << 32);
        return it < e ? (rank_t)(*it >> 32) : RINF;
    }
    // new stream for the coboundary of rho, restricted to keys > (sK, sC)
    int make_stream(const int32_t* v, int q, rank_t R, rank_t sK, index_t sC, int ap = -1) {
        WORK(streams);
        if (npool == pool.size()) pool.emplace_back();
        Stream& s = pool[npool++];
        std::memcpy(s.v, v, sizeof(int32_t) * q);
        s.q = q;
        s.R = R;
        s.sK = sK;
        s.sC = sC;
        s.ap = ap;
        s.cur = 1, s.cend = 0;
        if (!rmat.empty()) {
            s.cur = s.cend = 0;
            // the own step has cofacets only if the maximal edge has a partner, and those of an
            // apparent facet of rho + {ap} that are not lower come after ap
            s.g1 = sK <= R && partner_of(R) >= 0 ? ap + 1 : -1;
            const uint64_t lb = (uint64_t)std::max<rank_t>(sK, R + 1) << 32;
            for (int i = 0; i < q; ++i) {
                s.pos[i] = (uint32_t)(std::lower_bound(nl.data() + aoff[v[i]], nl.data() + aoff[v[i] + 1], lb) - nl.data());
                s.cK[i] = list_head(v[i], s.pos[i]);
                s.cC[i] = -1;
                s.st[i] = sK > R ? WALK_FIRST : WALK_MIN;
            }
            if (s.g1 >= 0) s.hK = R, s.hC = -1;
            else refresh(s);
        } else if (sK <= R && step[R].partner >= 0) {
            materialize(s);
            consume(s);
        } else {
            const rank_t lb = std::max<rank_t>(sK, R + 1);
            rank_t h = RINF;
            for (int i = 0; i < q; ++i) h = std::min(h, next_rank(v[i], lb));
            s.hK = h;
            s.hC = -1;
        }
#ifndef NDEBUG
        dbg_init((int)npool - 1, v, q, sK, sC);
        dbg_head((int)npool - 1, s.hK, s.hC);
#endif
        if (s.hK == RINF) {
            --npool;
            return -1;
        }
        return (int)npool - 1;
    }

    // the working column of a column above dimension 1: simplices with their keys, with multiplicity
    struct Entry {
        rank_t r;
        uint32_t at;  // position in the list of the vertices
        index_t c;
        bool operator<(const Entry& o) const { return r < o.r || (r == o.r && c < o.c); }
    };

    // ------------------------------------------------------------------
    // Dimension 2 with bit rows: following a working column edge by edge
    // ------------------------------------------------------------------
    // As in ripser-forest. The working column f of a column of dimension 2 is a set of triangles.
    // Suppose that its coboundary is 0 on the tetrahedra of all steps before that of the edge
    // e = {a, b} of rank K. The tetrahedra of the step of e are e + {w, x} for the pairs w < x of
    // lune vertices that are joined by an earlier edge, in increasing order of x and then of w.
    // Those with the same x are the children of the triangle e + {x}; write low(x) for the set of
    // these w. The coefficient of e + {w, x} in the coboundary of f is
    // c(w, x) = f(awx) + f(bwx) + f(abw) + f(abx). For each x with low(x) not empty, in increasing
    // order:
    // 1. The first child e + {min low(x), x} is the apparent cofacet of e + {x}. If its coefficient
    //    is 1, the reduction by this apparent cofacet adds e + {x} to f. This changes the
    //    coefficients of all children of e + {x} and of no tetrahedron before them.
    // 2. If w and w' in low(x) are joined by an earlier edge, then c(w, x) = c(w', x). So the first
    //    w with c(w, x) = 1 has no neighbour below it in low(x), and it is not min low(x): the
    //    tetrahedron e + {w, x} is critical. It is the pivot of the column unless another column
    //    owns it; then the reduction column of that column is added to f, and the search goes on
    //    behind w.
    // The children of e + {x} all have coefficient 0 unless f has a triangle at the edge {a, x} or
    // {b, x} or at e. So a step with no triangle of f at a or b changes nothing, and in the other
    // steps only these x are looked at.
    //
    // f is kept as one row of bits for every edge with a triangle of f: bit w of the row of {u, v}
    // says whether {u, v, w} is in f, so every triangle has a bit in three rows. The coefficients of
    // the children of e + {x} are then the bits of
    //     (row of {a, x} ^ row of {b, x} ^ row of e ^ f(abx)) & G[a] & G[b] & G[x]
    // below x, with f(abx) extended to a whole word. The rows of G are brought to the step in work
    // from the lists by rank: row v holds the first gcount[v] entries of the list of v.
    inline const uint64_t* graph_row(int v, uint32_t cnt) {
        uint64_t* row = &G[(size_t)v * W];
        uint32_t c = gcount[v];
        if (c == cnt) return row;
        const uint64_t* list = nl.data() + aoff[v];
        if (c < cnt) {
            int lo = glo[v], hi = ghi[v];
            for (; c < cnt; ++c) {
                const int w = (int)(uint32_t)list[c];
                row[w >> 6] |= (uint64_t)1 << (w & 63);
                lo = std::min(lo, w >> 6);
                hi = std::max(hi, w >> 6);
            }
            glo[v] = lo;
            ghi[v] = hi;
        } else
            while (c > cnt) {
                const int w = (int)(uint32_t)list[--c];
                row[w >> 6] &= ~((uint64_t)1 << (w & 63));
            }
        gcount[v] = cnt;
        return row;
    }
    // row v of G holds the first cnt neighbours in the list of v, and w is the next one: add it
    inline void graph_row_next(int v, int w, uint32_t cnt) {
        if (gcount[v] != cnt) return;
        G[(size_t)v * W + (w >> 6)] |= (uint64_t)1 << (w & 63);
        glo[v] = std::min(glo[v], w >> 6);
        ghi[v] = std::max(ghi[v], w >> 6);
        gcount[v] = cnt + 1;
    }
    // number of the edges at v that are earlier than K
    inline uint32_t earlier_at(int v, rank_t K) const {
        const uint64_t* list = nl.data() + aoff[v];
        return (uint32_t)(std::lower_bound(list, nl.data() + aoff[v + 1], (uint64_t)K << 32) - list);
    }
    // row x of G as the set of the neighbours of x through edges of rank < K
    inline const uint64_t* graph_row_at(int x, rank_t K) {
        const uint64_t* list = nl.data() + aoff[x];
        const uint32_t deg = aoff[x + 1] - aoff[x], c = gcount[x];
        if ((c == deg || (rank_t)(list[c] >> 32) >= K) && (c == 0 || (rank_t)(list[c - 1] >> 32) < K))
            return &G[(size_t)x * W];
        return graph_row(x, earlier_at(x, K));
    }
    // ------------------------------------------------------------------
    // Dimension 1 with bit rows: following a working column edge by edge
    // ------------------------------------------------------------------
    // As in ripser-forest. The working column f is a set of edges, kept as a matrix of bits: bit w
    // of row v of F says whether {v, w} is in f. In the step of e = {a, b} with partner p, rule 1
    // makes f(e) = f(ap) + f(bp), and the triangles e + {w} with coefficient
    // c(w) = f(e) + f(aw) + f(bw) = 1 are the bits of G[a] & G[b] & (F[a] ^ F[b] ^ f(e)), with f(e)
    // extended to a whole word. The first of them is critical (rule 2), so the critical triangles
    // of the step need not be known. All edges of f are earlier edges or e, so a step with no edge
    // of f at a or b changes nothing.
    struct Sweep1 {
        std::vector<uint64_t> F;
        std::vector<int32_t> deg;   // number of edges of f at each vertex
        std::vector<int32_t> rows;  // rows of F written in this sweep
        std::vector<uint8_t> inrows;
    } sw1;
    static inline bool sweep1_has(const uint64_t* Fu, int v) { return ((Fu[v >> 6] >> (v & 63)) & 1) != 0; }
    // add the edge {u, v} to f, or remove it
    inline void sweep1_flip(Sweep1& S, int u, int v) const {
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
    // f := the edges of vlist that occur an odd number of times
    void sweep1_load(Sweep1& S, std::vector<Entry>& vlist, const std::vector<int32_t>& vbuf) const {
        WORK(sweeps);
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
            while (u < vlist.size() && vlist[u].r == vlist[t].r) ++u;
            if ((u - t) & 1) sweep1_flip(S, vbuf[(size_t)vlist[t].at * 2], vbuf[(size_t)vlist[t].at * 2 + 1]);
            t = u;
        }
    }
    // the working column as a list: every edge once
    void sweep1_support(const Sweep1& S, std::vector<Entry>& vlist, std::vector<int32_t>& vbuf) const {
        vlist.clear();
        vbuf.clear();
        for (int u : S.rows) {
            const uint64_t* Fu = &S.F[(size_t)u * W];
            for (int t = u >> 6; t < W; ++t) {
                uint64_t todo = Fu[t];
                if (t == (u >> 6)) todo &= ~(((uint64_t)2 << (u & 63)) - 1);
                for (; todo; todo &= todo - 1) {
                    const int v = t * 64 + ctz64(todo);
                    vlist.push_back({rk(u, v), (uint32_t)(vbuf.size() / 2), 0});
                    vbuf.push_back(u);
                    vbuf.push_back(v);
                }
            }
        }
    }
    // The step of the edge e = {a, b} of rank K, which has a partner, with an edge of f at a or b:
    // rule 1, and whether c(w) = 1 for some w. The earlier edges at a and at b are the first ca and
    // cb entries of the lists by rank.
    inline bool sweep1_step(Sweep1& S, rank_t K, uint32_t ca, uint32_t cb) {
        const int a = elo[K], b = ehi[K], p = partner_of(K);
        const uint64_t *Fa = &S.F[(size_t)a * W], *Fb = &S.F[(size_t)b * W];
        bool fe = sweep1_has(Fa, b);
        if (fe != (sweep1_has(Fa, p) != sweep1_has(Fb, p))) {
            WORK(apparent_reductions);
            sweep1_flip(S, a, b);
            fe = !fe;
        }
        // If f has no edge at b, then f(e) = 0 and c(w) = f(aw), and the question is whether a
        // neighbour of a in f is an earlier neighbour of b.
        uint64_t any = 0;
        if (!S.deg[b]) {
            const uint64_t* Gb = graph_row(b, cb);
            for (int t = glo[b]; t <= ghi[b]; ++t) any |= Fa[t] & Gb[t];
        } else if (!S.deg[a]) {
            const uint64_t* Ga = graph_row(a, ca);
            for (int t = glo[a]; t <= ghi[a]; ++t) any |= Fb[t] & Ga[t];
        } else {
            const uint64_t *Ga = graph_row(a, ca), *Gb = graph_row(b, cb);
            const uint64_t inv = fe ? ~(uint64_t)0 : 0;
            const int wl = std::max(glo[a], glo[b]), wh = std::min(ghi[a], ghi[b]);
            for (int t = wl; t <= wh; ++t) any |= Ga[t] & Gb[t] & (Fa[t] ^ Fb[t] ^ inv);
        }
#ifndef NDEBUG
        {
            // the same by the definition, with the earlier edges from the ranks
            bool c = false;
            for (int w = 0; w < n; ++w)
                if (w != a && w != b && rk(a, w) < K && rk(b, w) < K && (fe != (sweep1_has(Fa, w) != sweep1_has(Fb, w))))
                    c = true;
            assert(c == (any != 0));
        }
#endif
        return any != 0;
    }
    // the first w > after with c(w) = 1 in the step of the edge of rank K, or -1
    inline int sweep1_next(Sweep1& S, rank_t K, uint32_t ca, uint32_t cb, int after) {
        const int a = elo[K], b = ehi[K];
        const uint64_t *Fa = &S.F[(size_t)a * W], *Fb = &S.F[(size_t)b * W];
        const uint64_t *Ga = graph_row(a, ca), *Gb = graph_row(b, cb);
        const uint64_t inv = sweep1_has(Fa, b) ? ~(uint64_t)0 : 0;
        const int wl = std::max(glo[a], glo[b]), wh = std::min(ghi[a], ghi[b]);
        const int ta = after < 0 ? -1 : after >> 6;
        for (int t = std::max(wl, ta); t <= wh; ++t) {
            uint64_t d = Ga[t] & Gb[t] & (Fa[t] ^ Fb[t] ^ inv);
            if (t == ta) d &= ~(((uint64_t)2 << (after & 63)) - 1);
            if (d) return t * 64 + ctz64(d);
        }
        return -1;
    }
    // Continue the reduction of a column of dimension 1 edge by edge. On entry the working column
    // is given by vlist and vbuf (with multiplicity), and its coboundary is 0 on every triangle
    // whose maximal edge has rank < K0. Returns 1 if there is a pivot (pK, pC); vlist and vbuf
    // then hold the working column, each edge once. Returns 0 if the column has no pivot. At the
    // horizon the sweep looks whether some vertex with an edge of f has edges beyond it. If not, no
    // later triangle contains an edge of f, and the column has no pivot. Otherwise the horizon
    // moves; if columns appear, the result is 2, and the reduction of the dimension starts over.
    int sweep1_column(rank_t K0, std::vector<Entry>& vlist, std::vector<int32_t>& vbuf, const Hash& pivots,
                       const std::vector<int32_t>& v_verts, const std::vector<uint32_t>& col_vstart, rank_t& pK,
                       index_t& pC) {
        Sweep1& S = sw1;
        sweep1_load(S, vlist, vbuf);
        for (rank_t K = K0;; ++K) {
            while ((size_t)K == E) {
                bool open = false;
                if (lazy)
                    for (size_t i = 0; i < S.rows.size() && !open; ++i) open = S.deg[S.rows[i]] && open_at(S.rows[i]);
                if (!open) return 0;
                extend_horizon();
                if (crit_edges.size() > crit_limit) return 2;
            }
            const int a = elo[K], b = ehi[K];
            WORK(sweep_steps);
            if (partner_of(K) < 0 || !(S.deg[a] | S.deg[b])) continue;  // no triangle, or no edge of f at a or b
            const uint32_t ca = epos[2 * (size_t)K], cb = epos[2 * (size_t)K + 1];
            if (sweep1_step(S, K, ca, cb))
                for (int w = -1; (w = sweep1_next(S, K, ca, cb, w)) >= 0;) {
                    WORK(sweep_tests);
#ifndef NDEBUG
                    int32_t tri[3] = {a, b, w};
                    std::sort(tri, tri + 3);
                    assert(brute_key(tri, 3) == K && brute_type(tri, 3) == CRITICAL);
#endif
                    const int32_t j = pivots.get(K, w);
                    if (j < 0) {
                        sweep1_support(S, vlist, vbuf);
                        pK = K;
                        pC = w;
                        return 1;
                    }
                    WORK(collisions);
                    for (uint32_t i = col_vstart[j]; i < col_vstart[j + 1]; ++i)
                        sweep1_flip(S, v_verts[(size_t)i * 2], v_verts[(size_t)i * 2 + 1]);
                }
            // from the next step on, e is an earlier edge
            graph_row_next(a, b, ca);
            graph_row_next(b, a, cb);
        }
    }

    struct Sweep2 {
        std::vector<int32_t> slot;   // per edge, by rank: the number of its row, or -1
        std::vector<uint64_t> T;     // the rows, W words each
        std::vector<int32_t> cnt;    // per row: the number of triangles of f at the edge
        std::vector<rank_t> used;    // the edge of each row
        std::vector<uint64_t> M;     // bit v of row u is set iff f has a triangle at the edge {u, v}
        std::vector<int32_t> mdeg;   // per vertex: the number of edges at it with a triangle of f
        std::vector<uint64_t> L, P;  // per step: the lune, and the vertices x to look at
        std::vector<uint64_t> zero;  // an empty row
    } sw2;
    inline const uint64_t* sweep2_row(const Sweep2& S, rank_t e) const {
        const int32_t t = S.slot[e];
        return t < 0 ? S.zero.data() : &S.T[(size_t)t * W];
    }
    // add the triangle {p, q, r} to f, or remove it, in the row of its edge {p, q} of rank e
    inline void sweep2_flip_at(Sweep2& S, rank_t e, int p, int q, int r) const {
        int32_t t = S.slot[e];
        if (t < 0) {
            t = (int32_t)S.used.size();
            if ((size_t)(t + 1) * W > S.T.size()) {
                S.T.resize(std::max((size_t)(t + 1) * W, 2 * S.T.size()), 0);
                S.cnt.resize(S.T.size() / W, 0);
            }
            S.slot[e] = t;
            S.used.push_back(e);
        }
        uint64_t& x = S.T[(size_t)t * W + (r >> 6)];
        const uint64_t m = (uint64_t)1 << (r & 63);
        x ^= m;
        if (x & m) {
            if (S.cnt[t]++) return;
        } else if (--S.cnt[t])
            return;
        // the edge has its first triangle of f, or has lost its last one
        S.M[(size_t)p * W + (q >> 6)] ^= (uint64_t)1 << (q & 63);
        S.M[(size_t)q * W + (p >> 6)] ^= (uint64_t)1 << (p & 63);
        const int d = S.cnt[t] ? 1 : -1;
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
    // f := the triangles of vlist that occur an odd number of times
    void sweep2_load(Sweep2& S, std::vector<Entry>& vlist, const std::vector<int32_t>& vbuf) const {
        WORK(sweeps);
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
            while (u < vlist.size() && vlist[u].r == vlist[t].r && vlist[u].c == vlist[t].c) ++u;
            if ((u - t) & 1) sweep2_flip(S, &vbuf[(size_t)vlist[t].at * 3]);
            t = u;
        }
    }
    // the working column as a list: every triangle once, from the row of its two smallest vertices
    void sweep2_support(const Sweep2& S, std::vector<Entry>& vlist, std::vector<int32_t>& vbuf) const {
        vlist.clear();
        vbuf.clear();
        for (size_t i = 0; i < S.used.size(); ++i) {
            if (!S.cnt[i]) continue;
            const rank_t e = S.used[i];
            const int u = elo[e], v = ehi[e];
            const uint64_t* Tuv = &S.T[i * W];
            for (int t = v >> 6; t < W; ++t) {
                uint64_t todo = Tuv[t];
                if (t == (v >> 6)) todo &= ~(((uint64_t)2 << (v & 63)) - 1);
                for (; todo; todo &= todo - 1) {
                    const int w = t * 64 + ctz64(todo);
                    const rank_t ruw = rk(u, w), rvw = rk(v, w), r = std::max(e, std::max(ruw, rvw));
                    vlist.push_back({r, (uint32_t)(vbuf.size() / 3), (index_t)(r == e ? w : r == ruw ? v : u)});
                    vbuf.push_back(u);
                    vbuf.push_back(v);
                    vbuf.push_back(w);
                }
            }
        }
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
    // the tetrahedron {a, b, w, x} with a < b and w < x: its vertices in increasing order
    static inline void sweep2_tet(int a, int b, int w, int x, int32_t* v) {
        const int32_t p[2] = {a, b}, r[2] = {w, x};
        int i = 0, j = 0, k = 0;
        while (i < 2 && j < 2) v[k++] = p[i] < r[j] ? p[i++] : r[j++];
        while (i < 2) v[k++] = p[i++];
        while (j < 2) v[k++] = r[j++];
    }
#ifndef NDEBUG
    // is the triangle {u, v, w} in f? (All three rows have to agree.)
    bool dbg2_has(const Sweep2& S, int u, int v, int w) const {
        const int32_t x[3] = {u, v, w};
        int have = 0;
        for (int i = 0; i < 3; ++i) {
            const uint64_t* r = sweep2_row(S, rk(x[i], x[(i + 1) % 3]));
            const int t = x[(i + 2) % 3];
            have += (int)((r[t >> 6] >> (t & 63)) & 1);
        }
        assert(have == 0 || have == 3);
        return have != 0;
    }
    // every tetrahedron of the step of the edge of rank K has coefficient 0 in the coboundary of f
    // (by the definition, with the earlier edges from the ranks)
    void dbg2_step_done(const Sweep2& S, rank_t K) const {
        const int a = elo[K], b = ehi[K];
        std::vector<int> A;
        for (int x = 0; x < n; ++x)
            if (x != a && x != b && rk(a, x) < K && rk(b, x) < K) A.push_back(x);
        for (size_t i = 0; i < A.size(); ++i)
            for (size_t j = 0; j < i; ++j)
                if (rk(A[j], A[i]) < K)
                    assert(!(dbg2_has(S, a, A[j], A[i]) ^ dbg2_has(S, b, A[j], A[i]) ^ dbg2_has(S, a, b, A[j]) ^
                             dbg2_has(S, a, b, A[i])));
    }
#endif
    // The step of the edge e = {a, b} of rank K, which has a partner, with a triangle of f at a or
    // b. The earlier edges at a and at b are the first ca and cb entries of the lists by rank. For
    // a critical tetrahedron with coefficient 1, owned(C) is called with its index: it adds the
    // reduction column of the column that owns the tetrahedron to f and returns true, or it
    // returns false if no other column owns it. Returns the index of that tetrahedron, the pivot,
    // in the second case, and -1 if the step ends without one.
    template <class Owned> index_t sweep2_step(Sweep2& S, rank_t K, uint32_t ca, uint32_t cb, Owned&& owned) {
        const int a = elo[K], b = ehi[K];
        const uint64_t *Ga = graph_row(a, ca), *Gb = graph_row(b, cb);
        const int wl = std::max(glo[a], glo[b]), wh = std::min(ghi[a], ghi[b]);
        uint64_t *L = S.L.data(), *P = S.P.data();
        // does f have a triangle at e?
        auto at_e = [&]() {
            const int32_t t = S.slot[K];
            return t >= 0 && S.cnt[t] != 0;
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
        for (int t = wl; t <= wh; ++t) {
            uint64_t todo = P[t];
            while (todo) {
                const int x = t * 64 + ctz64(todo);
                todo &= todo - 1;
                const rank_t eax = rk(a, x), ebx = rk(b, x);
                const uint64_t* Gx;
                int lo, hi, m = -1, w;
                if (!fe) {
                    w = sweep2_scan_two(S, x, eax, ebx, wl, wh);
                    if (w < 0) continue;  // all children of e + {x} have coefficient 0
                    Gx = graph_row_at(x, K);
                    lo = std::max(wl, glo[x]), hi = std::min(std::min(wh, ghi[x]), t);
                    assert((Gx[w >> 6] >> (w & 63)) & 1);
                    if (sweep2_first_child(S, Gx, lo, w)) m = w;
                } else {
                    Gx = graph_row_at(x, K);
                    lo = std::max(wl, glo[x]), hi = std::min(std::min(wh, ghi[x]), t);
                    w = sweep2_scan(S, K, x, eax, ebx, Gx, lo, hi, -1, &m);
                    if (w < 0) continue;  // e + {x} has no children, or all of them have coefficient 0
                }
                int32_t tet[4];
                (void)tet;
                if (w == m) {
                    // rule 1: the first child of e + {x} has coefficient 1
                    WORK(apparent_reductions);
#ifndef NDEBUG
                    {
                        int32_t tri[3] = {a, b, x};
                        std::sort(tri, tri + 3);
                        sweep2_tet(a, b, m, x, tet);
                        assert(brute_key(tri, 3) == K && brute_type(tri, 3) == LOWER);
                        assert(brute_key(tet, 4) == K && brute_type(tet, 4) == UPPER);
                    }
#endif
                    sweep2_flip(S, a, b, x, K, eax, ebx);
                    w = sweep2_scan(S, K, x, eax, ebx, Gx, lo, hi, m, nullptr);
                }
                while (w >= 0) {
                    // rule 2: e + {w, x} is critical
                    WORK(sweep_tests);
#ifndef NDEBUG
                    sweep2_tet(a, b, w, x, tet);
                    assert(brute_key(tet, 4) == K && brute_type(tet, 4) == CRITICAL);
#endif
                    const index_t C = B(w, 1) + B(x, 2);
                    if (!owned(C)) return C;
                    w = sweep2_scan(S, K, x, eax, ebx, Gx, lo, hi, w, nullptr);
                }
                // f has changed: the vertices to look at behind x
                fe = at_e();
                parents(t);
                todo = P[t] & ~(((uint64_t)2 << (x & 63)) - 1);
            }
        }
        return -1;
    }
    // Continue the reduction of a column of dimension 2 edge by edge. On entry the working column
    // is given by vlist and vbuf (with multiplicity), and its coboundary is 0 on every tetrahedron
    // whose maximal edge has rank < K0. Returns true if there is a pivot (pK, pC); vlist and vbuf
    // then hold the working column, each triangle once. Returns false if the column has no pivot.
    bool sweep2_column(rank_t K0, std::vector<Entry>& vlist, std::vector<int32_t>& vbuf, const Hash& pivots,
                       const std::vector<int32_t>& v_verts, const std::vector<uint32_t>& col_vstart, rank_t& pK,
                       index_t& pC) {
        Sweep2& S = sw2;
        sweep2_load(S, vlist, vbuf);
        for (rank_t K = K0; (size_t)K < E; ++K) {
            const int a = elo[K], b = ehi[K];
            WORK(sweep_steps);
            if (step[K].partner < 0 || !(S.mdeg[a] | S.mdeg[b])) {  // no tetrahedron, or no triangle of f at a or b
#ifndef NDEBUG
                if (n <= 24) dbg2_step_done(S, K);
#endif
                continue;
            }
            const uint32_t ca = epos[2 * (size_t)K], cb = epos[2 * (size_t)K + 1];
            const index_t C = sweep2_step(S, K, ca, cb, [&](index_t C) {
                const int32_t j = pivots.get(K, C);
                if (j < 0) return false;
                WORK(collisions);
                for (uint32_t i = col_vstart[j]; i < col_vstart[j + 1]; ++i) sweep2_flip(S, &v_verts[(size_t)i * 3]);
                return true;
            });
            if (C >= 0) {
                sweep2_support(S, vlist, vbuf);
                pK = K;
                pC = C;
                return true;
            }
#ifndef NDEBUG
            dbg2_step_done(S, K);
#endif
            // from the next step on, e is an earlier edge
            graph_row_next(a, b, ca);
            graph_row_next(b, a, cb);
        }
        return false;
    }

#ifndef NDEBUG
    // A reduction column of dimension 2 with pivot (pK, pC), as m triangles: its coboundary is 0
    // on every tetrahedron before the pivot and 1 on the pivot, which is critical.
    void dbg_check_cocycle2(const int32_t* tris, size_t m, rank_t pK, index_t pC) const {
        // (assertion builds are for small inputs: three vertices in one word)
        auto pack = [](const int32_t* t) { return (index_t)t[0] << 42 | (index_t)t[1] << 21 | (index_t)t[2]; };
        std::vector<index_t> f(m);
        for (size_t i = 0; i < m; ++i) f[i] = pack(&tris[3 * i]);
        std::sort(f.begin(), f.end());
        assert(std::adjacent_find(f.begin(), f.end()) == f.end());
        bool pivot_seen = false;
        for (size_t i = 0; i < m; ++i)
            for (int w = 0; w < n; ++w) {
                int32_t tet[4] = {tris[3 * i], tris[3 * i + 1], tris[3 * i + 2], w};
                if (w == tet[0] || w == tet[1] || w == tet[2]) continue;
                std::sort(tet, tet + 4);
                int iu = 0, iv = 0;
                const rank_t K = brute_key(tet, 4, &iu, &iv);
                if (K == RINF) continue;
                const index_t C = res_index(tet, 4, tet[iu], tet[iv]);
                int coefficient = 0;
                for (int k = 0; k < 4; ++k) {
                    int32_t tri[3];
                    for (int i2 = 0, j2 = 0; i2 < 4; ++i2)
                        if (i2 != k) tri[j2++] = tet[i2];
                    coefficient ^= (int)std::binary_search(f.begin(), f.end(), pack(tri));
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

    // The reduction of a dimension with coboundary streams. Dimension 1 comes here with bit rows;
    // with lists it has its stored coboundaries (reduce_dimension_1).
    void reduce_dimension(int dim, const std::vector<int32_t>& cv, const std::vector<rank_t>& cr,
                          const std::vector<uint32_t>& cf, const Hash& cleared, Hash& pivots) {
        {
            char t[64];
            snprintf(t, sizeof t, "persistence intervals in dim %d:\n", dim);
            out.str(t);
        }
        const int q = dim + 1;
        const size_t ncols = cr.size();
        const bool sweeps = q <= 3 && bits && sweep_after >= 0;
        const long long after = !sweep_auto ? sweep_after : q == 2 ? SWEEP_AFTER_BITS : SWEEP_AFTER_BITS2;
        // reduction columns of the columns with a pivot: flattened simplices
        std::vector<int32_t> v_verts;
        std::vector<rank_t> v_rank;
        std::vector<index_t> v_index;
        std::vector<uint32_t> col_vstart(1, 0);  // stored column c: simplices [col_vstart[c], col_vstart[c+1])
        pivots.init(ncols);
        RadixHeap heap;
        auto hpush = [&](int id) {
            if (id >= 0) heap.push({pool[id].hK, id, pool[id].hC});
        };
        std::vector<Entry> vlist;
        std::vector<int32_t> vbuf;
        for (size_t ci = ncols; ci-- > 0;) {
            const int32_t* sv = &cv[ci * q];
            const rank_t sr = cr[ci];
            const int su = elo[sr], sw = ehi[sr];
            const index_t sc = res_index(sv, q, su, sw);
            if (cleared.get(sr, sc) >= 0) continue;
            WORK(columns);
#ifndef NDEBUG
            assert((q == 2 || brute_type(sv, q) == CRITICAL) && brute_key(sv, q) == sr);
            rank_t lastK = -1;
            index_t lastC = -1;
            if (cf[ci] != NO_FIRST) {
                // the first cofacet from the forward pass is the first entry of the coboundary
                const std::vector<Expect> L = brute_coboundary(sv, q, 0, -1);
                int32_t tau[MAXV];
                with_vertex(sv, q, (int32_t)(cf[ci] >> 1), tau);
                assert(!L.empty() && L[0].K == sr && L[0].C == res_index(tau, q + 1, su, sw));
                assert(L[0].t == ((cf[ci] & 1) ? CRITICAL : UPPER));
            }
#endif
#ifndef NO_FIRST_COFACETS  // (for measurements: every column with its coboundary)
            if (cf[ci] != NO_FIRST && (cf[ci] & 1)) {
                // The first cofacet is critical. If no column owns it, it is the pivot, and the
                // reduction column is the simplex alone.
                int32_t tau[MAXV];
                with_vertex(sv, q, (int32_t)(cf[ci] >> 1), tau);
                const index_t C = res_index(tau, q + 1, su, sw);
                if (pivots.get(sr, C) < 0) {
                    WORK(emergent);
                    WORK(pairs);
                    if (elen[sr] > elen[sr] * out.ratio) out.bar(elen[sr], elen[sr]);  // only with --ratio below 1
                    pivots.put(sr, C, (int32_t)col_vstart.size() - 1);
                    v_verts.insert(v_verts.end(), sv, sv + q);
                    v_rank.push_back(sr);
                    v_index.push_back(sc);
                    col_vstart.push_back((uint32_t)v_rank.size());
                    continue;
                }
            }
#endif
            npool = 0;
            ncands = nsurv = 0;
            heap.clear();
            vbuf.assign(sv, sv + q);
            vlist.clear();
            vlist.push_back({sr, 0, sc});
            hpush(make_stream(sv, q, sr, 0, -1));
            const value_t birth = elen[sr];
            for (;;) {
                // pop the minimal key with odd multiplicity
                bool found = false;
                rank_t pK = 0;
                index_t pC = 0;
                int32_t ptau[MAXV];
                uint8_t ptype = 0;
                while (!heap.empty()) {
                    const int s0 = heap.pop();
                    Stream& h = pool[s0];
                    if (h.hC < 0) {
                        if (sweeps && (long long)npool >= after) {
                            // The working column is large and a stream would have to be looked at
                            // further: follow the column edge by edge instead. Every key in the
                            // heap has rank at least h.hK, so the coboundary of the working column
                            // is 0 on the tetrahedra of the earlier steps: on the upper and
                            // critical ones because the streams have passed them, and then on the
                            // lower ones as well, since the first tetrahedron with coefficient 1 is
                            // never lower.
                            const int res = q == 2 ? sweep1_column(h.hK, vlist, vbuf, pivots, v_verts, col_vstart, pK, pC)
                                                   : sweep2_column(h.hK, vlist, vbuf, pivots, v_verts, col_vstart, pK, pC);
                            if (res == 2) {
                                restart = true;
                                return;
                            }
                            found = res == 1;
                            ptype = CRITICAL;
                            heap.clear();
                            break;
                        }
                        if (lazy && (size_t)h.hK == E && bdone < NB) {
                            // The stream is at the horizon, and so are all others in the heap: the
                            // coboundary of the working column is 0 on the triangles of the sorted
                            // edges, and a vertex of the stream has edges beyond the horizon. The
                            // horizon moves, and the bounds of the streams still hold.
                            extend_horizon();
                            if (crit_edges.size() > crit_limit) {
                                restart = true;
                                return;
                            }
                            hpush(s0);
                            continue;
                        }
                        // a lower bound: look only as far as the next stream requires
                        refine(h, heap.empty() ? RINF - 1 : heap.top().K);
#ifndef NDEBUG
                        dbg_head(s0, h.hK, h.hC);
#endif
                        if (h.hK != RINF) hpush(s0);
                        continue;
                    }
                    pK = h.hK;
                    pC = h.hC;
                    ptype = h.ht;
                    with_vertex(h.v, h.q, h.hw, ptau);
#ifndef NDEBUG
                    assert(key_less(lastK, lastC, pK, pC));  // exact heads leave the heap in filtration order
                    lastK = pK;
                    lastC = pC;
                    dbg_consume(s0, pK, pC, ptype);
#endif
                    int parity = 1;
                    WORK(heads);
                    consume(h);
#ifndef NDEBUG
                    dbg_head(s0, h.hK, h.hC);
#endif
                    if (h.hK != RINF) hpush(s0);
                    // the other streams with this head; a stream that has just been used can carry
                    // a lower bound of the same rank, which is resolved first
                    while (!heap.empty() && heap.top().K == pK && (heap.top().C < 0 || heap.top().C == pC)) {
                        const int s1 = heap.pop();
                        if (pool[s1].hC < 0) {
                            refine(pool[s1], pK);
#ifndef NDEBUG
                            dbg_head(s1, pool[s1].hK, pool[s1].hC);
#endif
                            if (pool[s1].hK != RINF) hpush(s1);
                            continue;
                        }
                        parity ^= 1;
                        WORK(heads);
#ifndef NDEBUG
                        dbg_consume(s1, pK, pC, ptype);
#endif
                        consume(pool[s1]);
#ifndef NDEBUG
                        dbg_head(s1, pool[s1].hK, pool[s1].hC);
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
                const int32_t j = pivots.get(pK, pC);
                if (j >= 0) {
                    WORK(collisions);
                    // add the stored reduction column of j
                    for (uint32_t t = col_vstart[j]; t < col_vstart[j + 1]; ++t) {
                        const int32_t* xv = &v_verts[(size_t)t * q];
                        WORK(readds);
                        hpush(make_stream(xv, q, v_rank[t], pK, pC));
                        vlist.push_back({v_rank[t], (uint32_t)(vbuf.size() / q), v_index[t]});
                        vbuf.insert(vbuf.end(), xv, xv + q);
                    }
                    continue;
                }
                if (ptype == UPPER) {
                    WORK(apparent_reductions);
                    // reduction by an apparent cofacet: add the coboundary of the apparent facet,
                    // which lacks the smallest vertex outside the maximal edge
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
                    assert(brute_key(rho, q) == pK && brute_type(ptau, q + 1) == UPPER);
                    assert(q == 2 || brute_type(rho, q) == LOWER);
#endif
                    hpush(make_stream(rho, q, pK, pK, pC, mres));
                    vlist.push_back({pK, (uint32_t)(vbuf.size() / q), res_index(rho, q, eu, ev)});
                    vbuf.insert(vbuf.end(), rho, rho + q);
                    continue;
                }
                // critical: a new pivot
                WORK(pairs);
                const value_t death = elen[pK];
                if (death > birth * out.ratio) out.bar(birth, death);
                const int32_t col = (int32_t)col_vstart.size() - 1;
                pivots.put(pK, pC, col);
                // store the reduction column, cancelling pairs
                std::sort(vlist.begin(), vlist.end());
                for (size_t t = 0; t < vlist.size();) {
                    size_t u = t;
                    while (u < vlist.size() && vlist[u].r == vlist[t].r && vlist[u].c == vlist[t].c) ++u;
                    if ((u - t) & 1) {
                        const uint32_t p = vlist[t].at;
                        v_verts.insert(v_verts.end(), &vbuf[(size_t)p * q], &vbuf[(size_t)p * q] + q);
                        v_rank.push_back(vlist[t].r);
                        v_index.push_back(vlist[t].c);
                    }
                    t = u;
                }
                col_vstart.push_back((uint32_t)v_rank.size());
#ifndef NDEBUG
                if (q == 2)
                    dbg_check_cocycle(&v_rank[col_vstart[col]], (size_t)(col_vstart[col + 1] - col_vstart[col]), pK, pC);
                if (q == 3)
                    dbg_check_cocycle2(&v_verts[(size_t)col_vstart[col] * 3],
                                       (size_t)(col_vstart[col + 1] - col_vstart[col]), pK, pC);
#endif
                break;
            }
        }
    }

    // A run up to dimension 1 with the horizon. The spanning forest has to be complete below the
    // horizon. Columns of dimension 1 can appear while the horizon moves during the reduction,
    // which then stops at once, or lie beyond the horizon after it; in both cases all columns are
    // reduced again.
    void compute_lazy() {
        out.str("persistence intervals in dim 0:\n");
        extend_to(std::max(1, bucket_for((size_t)(horizon0 * (double)Etot))));
        while (components > 1 && bdone < NB) extend_horizon();
        for (int c = 0; c < components; ++c) out.inf(0);
#ifdef PHASE_TIMES
        fprintf(stderr, "PHASE horizon: %zu of %zu edges\n", E, Etot);
#endif
        PHASE("edges up to the horizon");
        Hash cleared, pivots;
        cleared.init(0);
        const size_t mark = out.buf.size();
        for (;;) {
            const std::vector<rank_t> cr(crit_edges);
            std::vector<int32_t> cv(2 * cr.size());
            for (size_t i = 0; i < cr.size(); ++i) cv[2 * i] = elo[cr[i]], cv[2 * i + 1] = ehi[cr[i]];
            out.buf.resize(mark);
            crit_limit = cr.size();
            restart = false;
            reduce_dimension(1, cv, cr, std::vector<uint32_t>(cr.size(), uint32_t(NO_FIRST)), cleared, pivots);
#ifdef PHASE_TIMES
            fprintf(stderr, "PHASE horizon: %zu of %zu edges, %zu columns%s\n", E, Etot, cr.size(), restart ? ", stopped" : "");
#endif
            PHASE("reduce1");
            if (restart) {
                WORK(horizon_restarts);
                continue;
            }
            if (bdone < NB) {
                const int b = columns_beyond();
                if (b >= 0) {
                    WORK(horizon_beyond);
                    extend_to(b + 1);
                }
                assert(bdone == NB || columns_beyond() < 0);
                PHASE("columns beyond the horizon");
            }
            if (crit_edges.size() == cr.size()) break;
        }
        crit_limit = std::numeric_limits<size_t>::max();
    }

    void compute() {
        if (lazy) {
            compute_lazy();
            return;
        }
        forward();
        if (dim_max < 1) return;
        mmark.assign(n, 0);
        if (use_matrix) {
            rmat.resize((size_t)n * n + 8);
            std::fill(rmat.begin(), rmat.end(), RINF);
            for (int v = 0; v < n; ++v) {
                rank_t* row = rmat.data() + (size_t)v * n;
                for (uint32_t k = aoff[v]; k < aoff[v + 1]; ++k) row[(uint32_t)nl[k]] = (rank_t)(nl[k] >> 32);
            }
            PHASE("rank matrix");
        }
        Hash cleared, pivots;
        if (bits) {
            // the columns of dimension 1 as simplices
            std::vector<int32_t> cv(2 * crit_edges.size());
            for (size_t i = 0; i < crit_edges.size(); ++i) cv[2 * i] = elo[crit_edges[i]], cv[2 * i + 1] = ehi[crit_edges[i]];
            cleared.init(0);
            reduce_dimension(1, cv, crit_edges, std::vector<uint32_t>(crit_edges.size(), uint32_t(NO_FIRST)), cleared, pivots);
        } else {
            build_coboundaries();
            PHASE("coboundaries");
            reduce_dimension_1(pivots);
            // the lists of dimension 1 are no longer needed
            hvec<uint32_t>().swap(cob);
            hvec<uint32_t>().swap(coboff);
        }
        PHASE("reduce1");
        if (dim_max < 2) return;
        std::swap(cleared, pivots);
        for (int dim = 2; dim <= dim_max; ++dim) {
            reduce_dimension(dim, crit_v[dim], crit_r[dim], crit_f[dim], cleared, pivots);
            std::swap(cleared, pivots);
#ifdef PHASE_TIMES
            fprintf(stderr, "PHASE reduce%d: columns %zu\n", dim, crit_r[dim].size());
#endif
            PHASE("reduce");
        }
    }
};

// ----------------------------------------------------------------------
// Input
// ----------------------------------------------------------------------
// the whole input; T is char (with a 0 appended) or value_t
template <class V> static bool read_all(const char* filename, V& buf) {
    typedef typename V::value_type T;
    FILE* in = filename ? fopen(filename, "rb") : stdin;
    if (!in) return false;
    const size_t pad = sizeof(T) == 1 ? 1 : 0;
    long bytes = -1;
    if (filename && fseek(in, 0, SEEK_END) == 0 && (bytes = ftell(in)) >= 0 && fseek(in, 0, SEEK_SET) == 0) {
        const size_t m = (size_t)bytes / sizeof(T);
        buf.resize(m + pad);
        if (fread(buf.data(), sizeof(T), m, in) != m) return false;
    } else {
        std::vector<char> raw;
        char chunk[1 << 16];
        size_t got;
        while ((got = fread(chunk, 1, sizeof chunk, in)) > 0) raw.insert(raw.end(), chunk, chunk + got);
        const size_t m = raw.size() / sizeof(T);
        buf.resize(m + pad);
        std::memcpy((void*)buf.data(), raw.data(), m * sizeof(T));
    }
    if (pad) buf.back() = T();
    if (filename) fclose(in);
    return true;
}
static inline bool number_start(char c) { return (c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.'; }

enum Format { BINARY, LOWER_DISTANCE, SPARSE, POINT_CLOUD };

// the edges up to the threshold from the lower triangle of a distance matrix, row by row
// The lower triangle of a distance matrix, row by row: d(i, j) for i < j is D[j * (j - 1) / 2 + i].
// the number of points of m values (-1: m is no triangular number)
static int lower_points(size_t m) {
    const int n = (int)((1 + std::sqrt(1.0 + 8.0 * (double)m)) / 2 + 0.5);
    return (size_t)n * (n - 1) / 2 == m ? n : -1;
}
// enclosing radius: min over i of max over j of d(i, j)
static value_t enclosing_radius(const value_t* D, int n) {
    std::vector<value_t> rmax(n, 0);
    for (int j = 1; j < n; ++j) {
        const value_t* r = D + (size_t)j * (j - 1) / 2;
        value_t mj = 0;
        for (int i = 0; i < j; ++i) {
            mj = std::max(mj, r[i]);
            rmax[i] = std::max(rmax[i], r[i]);
        }
        rmax[j] = std::max(rmax[j], mj);
    }
    return n ? *std::min_element(rmax.begin(), rmax.end()) : 0;
}
// the edges up to the threshold whose keys are below the bound
static void edges_from_lower(const value_t* D, int n, value_t threshold, uint64_t bound, std::vector<RawEdge>& raw) {
    for (int j = 1; j < n; ++j) {
        const value_t* r = D + (size_t)j * (j - 1) / 2;
        for (int i = 0; i < j; ++i)
            if (r[i] <= threshold && fkey(r[i]) < bound) raw.push_back({(uint32_t)i, (uint32_t)j, fkey(r[i])});
    }
}
int main(int argc, char** argv) {
    const char* filename = nullptr;
    int dim_max = 1;
    value_t threshold = std::numeric_limits<value_t>::max();
    long long sweep = SWEEP_AFTER;
    Format format = BINARY;
    double horizon = -1;  // --horizon: the part of the edges up to the first horizon (0: none; -1: the default)
    Engine en;
    bool threshold_given = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool has = i + 1 < argc;
        if (a == "--dim" && has) dim_max = atoi(argv[++i]);
        else if (a == "--threshold" && has) threshold = (value_t)atof(argv[++i]), threshold_given = true;
        else if (a == "--ratio" && has) out.ratio = (float)atof(argv[++i]);
        else if (a == "--horizon" && has) horizon = atof(argv[++i]);
        else if (a == "--sweep" && has) {
            const std::string o = argv[++i];
            sweep = o == "never" ? -1 : atoll(o.c_str());
            en.sweep_auto = false;
        } else if (a == "--bit-rows" && has) {
            const std::string o = argv[++i];
            if (o == "auto") en.bit_rows = 0;
            else if (o == "always") en.bit_rows = 1;
            else if (o == "never") en.bit_rows = -1;
            else {
                fprintf(stderr, "--bit-rows takes auto, always or never\n");
                return 1;
            }
        } else if (a == "--rank-matrix" && has) {
            const std::string o = argv[++i];
            if (o == "auto") en.rank_matrix = 0;
            else if (o == "always") en.rank_matrix = 1;
            else if (o == "never") en.rank_matrix = -1;
            else {
                fprintf(stderr, "--rank-matrix takes auto, always or never\n");
                return 1;
            }
        } else if (a == "--ties" && has) {
            const std::string o = argv[++i];
            if (o == "increasing") tie_order = 0;
            else if (o == "decreasing") tie_order = 1;
            else if (o == "random") tie_order = 2;
            else if (o == "lexicographic") tie_order = 3;
            else {
                fprintf(stderr, "--ties takes increasing, decreasing, random or lexicographic\n");
                return 1;
            }
        } else if (a == "--format" && has) {
            const std::string f = argv[++i];
            if (f == "binary") format = BINARY;
            else if (f == "lower-distance") format = LOWER_DISTANCE;
            else if (f == "sparse") format = SPARSE;
            else if (f == "point-cloud") format = POINT_CLOUD;
            else {
                fprintf(stderr, "--format takes binary, lower-distance, sparse or point-cloud\n");
                return 1;
            }
        } else if (a.size() > 2 && a[0] == '-' && a[1] == '-') {
            fprintf(stderr, "unknown option %s\n", a.c_str());
            return 1;
        } else
            filename = argv[i];
    }
    en.sweep_after = sweep;
    std::vector<RawEdge> raw;
    bool cns_sorted = false;
    int n = 0;
    hvec<value_t> D;      // the lower triangle of the distance matrix, if the input is one
    bool matrix = false;
    if (format == BINARY) {
        if (!read_all(filename, D)) {
            fprintf(stderr, "cannot read %s\n", filename ? filename : "the input");
            return 1;
        }
        matrix = true;
    } else {
        std::vector<char> buf;
        if (!read_all(filename, buf)) {
            fprintf(stderr, "cannot read %s\n", filename ? filename : "the input");
            return 1;
        }
        if (format == LOWER_DISTANCE) {
            for (char* s = buf.data(); *s;) {
                if (!number_start(*s)) {
                    ++s;
                    continue;
                }
                char* e;
                const value_t x = strtof(s, &e);
                if (e == s) {
                    ++s;
                    continue;
                }
                D.push_back(x);
                s = e;
            }
            matrix = true;
        } else if (format == SPARSE) {
            // lines "i j length"; a pair given several times keeps its smallest length
            for (char* s = buf.data(); *s;) {
                char* line_end = s;
                while (*line_end && *line_end != '\n') ++line_end;
                char *e1, *e2, *e3;
                const unsigned long long i = strtoull(s, &e1, 10);
                if (e1 != s && e1 < line_end) {
                    char* t = e1 + 1;
                    const unsigned long long j = strtoull(t, &e2, 10);
                    if (e2 != t && e2 < line_end) {
                        t = e2 + 1;
                        const value_t x = strtof(t, &e3);
                        if (e3 != t) {
                            if (i > 0x7ffffffeull || j > 0x7ffffffeull) {
                                fprintf(stderr, "vertex number too large\n");
                                return 1;
                            }
                            // as in Ripser, a line "i i length" is skipped altogether
                            if (i != j) n = std::max(n, (int)std::max(i, j) + 1);
                            if (i != j && x <= threshold)
                                raw.push_back({(uint32_t)std::min(i, j), (uint32_t)std::max(i, j), fkey(x)});
                        }
                    }
                }
                s = *line_end ? line_end + 1 : line_end;
            }
        } else {
            // points, one per line; Euclidean distances in single precision, as Ripser computes them
            std::vector<value_t> P;
            int d = 0;
            for (char* s = buf.data(); *s;) {
                char* line_end = s;
                while (*line_end && *line_end != '\n') ++line_end;
                int k = 0;
                while (s < line_end) {
                    if (!number_start(*s)) {
                        ++s;
                        continue;
                    }
                    char* e;
                    const value_t x = strtof(s, &e);
                    if (e == s) {
                        ++s;
                        continue;
                    }
                    P.push_back(x);
                    ++k;
                    s = e;
                }
                if (k) {
                    if (!d) d = k;
                    if (k != d) {
                        fprintf(stderr, "the points have different numbers of coordinates\n");
                        return 1;
                    }
                    ++n;
                }
                s = *line_end ? line_end + 1 : line_end;
            }
            std::vector<char>().swap(buf);
            auto dist = [&](int i, int j) {
                const value_t *x = &P[(size_t)i * d], *y = &P[(size_t)j * d];
                value_t acc = 0;
                for (int k = 0; k < d; ++k) acc = acc + (x[k] - y[k]) * (x[k] - y[k]);
                return std::sqrt(acc);
            };
            if (!threshold_given && n <= MATRIX_POINTS) {
                // without a threshold: the distance matrix
                D.resize((size_t)n * (n - 1) / 2);
                value_t* at = D.data();
                for (int j = 1; j < n; ++j)
                    for (int i = 0; i < j; ++i) *at++ = dist(i, j);
                matrix = true;
            } else if (!threshold_given) {
                std::vector<value_t> rmax(n, 0);
                for (int j = 1; j < n; ++j)
                    for (int i = 0; i < j; ++i) {
                        const value_t x = dist(i, j);
                        rmax[i] = std::max(rmax[i], x);
                        rmax[j] = std::max(rmax[j], x);
                    }
                threshold = n ? *std::min_element(rmax.begin(), rmax.end()) : 0;
            }
            if (!matrix) {
            // Pairs within the threshold. A distance in single precision is at least the
            // difference in any one coordinate, so with cells a little wider than the threshold
            // in up to three coordinates (those with the most cells), two points within the
            // threshold lie in the same cell or in adjacent ones.
            const double cell = (double)threshold * (1 + 1e-6) + 1e-300;
            int gc[3] = {-1, -1, -1};
            double gmin[3] = {0, 0, 0}, gw[3] = {1, 1, 1};
            uint64_t gn[3] = {1, 1, 1};
            for (int k = 0; k < d && n; ++k) {
                value_t lo = P[k], hi = P[k];
                for (int i = 1; i < n; ++i) lo = std::min(lo, P[(size_t)i * d + k]), hi = std::max(hi, P[(size_t)i * d + k]);
                const double range = (double)hi - (double)lo;
                if (!std::isfinite(range) || !(threshold >= 0) || !std::isfinite(cell)) continue;
                const double w = std::max(cell, range / (double)(1 << 20));  // at most 2^20 cells
                const uint64_t cells = (uint64_t)(range / w) + 1;
                // keep the three coordinates with the most cells: replace the one with the fewest
                int slot = 0;
                for (int j = 1; j < 3; ++j)
                    if (gn[j] < gn[slot]) slot = j;
                if (cells > gn[slot]) gc[slot] = k, gn[slot] = cells, gmin[slot] = lo, gw[slot] = w;
            }
            auto coordinate = [&](int i, int j) -> uint64_t {
                if (gc[j] < 0 || gn[j] == 1) return 0;
                const double c = std::floor(((double)P[(size_t)i * d + gc[j]] - gmin[j]) / gw[j]);
                return c < 0 ? 0 : c >= (double)gn[j] ? gn[j] - 1 : (uint64_t)c;
            };
            // points by cell
            std::vector<std::pair<uint64_t, int32_t>> order(n);
            for (int i = 0; i < n; ++i)
                order[i] = {(coordinate(i, 0) * gn[1] + coordinate(i, 1)) * gn[2] + coordinate(i, 2), i};
            std::sort(order.begin(), order.end());
            std::vector<uint64_t> keys;
            std::vector<int32_t> start;
            for (int s = 0; s < n; ++s)
                if (!s || order[s].first != order[s - 1].first) keys.push_back(order[s].first), start.push_back(s);
            start.push_back(n);
            auto pairs = [&](int s0, int s1, int t0, int t1) {
                for (int s = s0; s < s1; ++s) {
                    const int i = order[s].second;
                    for (int t = (s0 == t0 ? s + 1 : t0); t < t1; ++t) {
                        const int j = order[t].second;
                        const value_t x = dist(i, j);
                        if (x <= threshold) raw.push_back({(uint32_t)std::min(i, j), (uint32_t)std::max(i, j), fkey(x)});
                    }
                }
            };
            for (size_t c = 0; c < keys.size(); ++c) {
                const uint64_t c2 = keys[c] % gn[2], c1 = keys[c] / gn[2] % gn[1], c0 = keys[c] / gn[2] / gn[1];
                pairs(start[c], start[c + 1], start[c], start[c + 1]);
                // the adjacent cells that come later
                for (int d0 = 0; d0 <= 1; ++d0)
                    for (int d1 = (d0 ? -1 : 0); d1 <= 1; ++d1)
                        for (int d2 = (d0 || d1 ? -1 : 1); d2 <= 1; ++d2) {
                            if (c0 + d0 >= gn[0] || (d1 < 0 && !c1) || c1 + d1 >= gn[1] || (d2 < 0 && !c2) || c2 + d2 >= gn[2]) continue;
                            const uint64_t key = ((c0 + d0) * gn[1] + (c1 + d1)) * gn[2] + (c2 + d2);
                            const size_t o = std::lower_bound(keys.begin() + c + 1, keys.end(), key) - keys.begin();
                            if (o < keys.size() && keys[o] == key) pairs(start[c], start[c + 1], start[o], start[o + 1]);
                        }
            }
            }
        }
    }
    if (matrix) {
        n = lower_points(D.size());
        if (n < 0) {
            fprintf(stderr, "input holds %zu values, which is not a lower triangular matrix\n", D.size());
            return 1;
        }
        if (!threshold_given) threshold = enclosing_radius(D.data(), n);
        cns_sorted = true;
    }
    PHASE("input");
    en.n = n;
    en.dim_max = std::max(0, std::min(dim_max, n - 2));
    en.threshold = threshold;
    if (en.dim_max + 2 > MAXV) {
        fprintf(stderr, "dimension too large\n");
        return 1;
    }
    if (raw.size() >= ((size_t)1 << 30) || D.size() >= ((size_t)1 << 30) || n >= (1 << 29)) {
        fprintf(stderr, "at most 2^30 edges and 2^29 points are supported\n");
        return 1;
    }
    if (!en.B.init(n, std::max(1, en.dim_max))) {
        fprintf(stderr, "too many simplices: binomial(%d, %d) overflows a 64-bit index\n", n, en.dim_max);
        return 1;
    }
    auto header = [&](size_t edges) {
        char t[160];
        if (format == SPARSE && threshold == std::numeric_limits<value_t>::max())
            snprintf(t, sizeof t, "sparse distance matrix with %d points and %zu edges\n", n, edges);
        else
            snprintf(t, sizeof t, "sparse distance matrix with %d points and %zu edges, using threshold at %.10g\n", n, edges,
                     (double)threshold);
        out.str(t);
    };
    // Horizon: a run up to dimension 1 on a distance matrix whose graph gets bit rows and the rank
    // matrix sorts its edges only as far as the reduction needs them (see Engine::lazy_init).
    if (horizon < 0) horizon = HORIZON;
    if (matrix && horizon > 0 && horizon < 1 && en.dim_max == 1) {
        en.dist = D.data();
        en.horizon0 = horizon;
        if (en.lazy_init()) {
            header(en.Etot);
            PHASE("edges");
            en.compute();
            return 0;
        }
    }
    if (matrix) {
        edges_from_lower(D.data(), n, threshold, (uint64_t)1 << 32, raw);
        hvec<value_t>().swap(D);
        PHASE("all edges");
    }
    en.set_edges(raw, cns_sorted);
    header(en.E);
    PHASE("edges");
    en.compute();
}
