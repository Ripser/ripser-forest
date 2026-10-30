/*
 ripser-forest: Ripser's cohomology algorithm restricted to the critical cells
 of the edge-block generation forest (F2 coefficients).

 Order. Edges are ranked by (length, CNS index). A simplex is keyed by
 (rank of its maximal edge, dimension, CNS index); this refines the diameter
 filtration. The block of an edge e consists of e u S with S a clique of
 common neighbours of e through strictly earlier edges. In each block, the
 generation forest adds vertices below the current minimum residual vertex;
 the first child of a node is its apparent cofacet, so every simplex of
 positive dimension is lower (paired with its first child), upper (a first
 child) or critical (any other leaf).

 Reduction. As in Ripser, cohomology columns are reduced dimension by
 dimension in reverse filtration order with clearing, implicitly generated
 coboundaries and stored reduction columns. Only critical cells become
 columns: lower cells are apparent, upper cells are cleared. Coboundaries are
 generated lazily, in filtration order, from rank-sorted neighbour lists and
 contain only upper and critical cofacets: a lower cell is positive, so it can
 never be the pivot of a working coboundary, and dropping it from every
 coboundary leaves every pivot unchanged. An upper pivot is eliminated by
 adding the coboundary of its apparent facet, as in Ripser.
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
#include <vector>
#include <sys/mman.h>
#include <emmintrin.h>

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
    template <class U> bool operator==(const HugeAlloc<U>&) const { return true; }
    template <class U> bool operator!=(const HugeAlloc<U>&) const { return false; }
};
template <class T> using hvec = std::vector<T, HugeAlloc<T>>;

typedef float value_t;
typedef int64_t index_t;
typedef int32_t rank_t;
static const rank_t RINF = std::numeric_limits<int32_t>::max();
static const int MAXV = 8;  // vertices per cofacet: dim_max + 2 <= MAXV
#ifndef WITNESS_CAP
#define WITNESS_CAP 32
#endif
#ifndef PREFIX_RATIO
#define PREFIX_RATIO 4
#endif
static const int MAXSIB = 8;
#ifndef MIN_STEPS
#define MIN_STEPS 64
#endif

#ifdef COUNT_WORK
#define WORK(x) (++work.x)
struct Work {
    unsigned long long columns = 0, streams = 0, heads = 0, lower_skipped = 0, group2_visits = 0,
                       group1_scans = 0, hops = 0, collisions = 0, readds = 0, pairs = 0,
                       classify_scans = 0, critical_cells = 0, emergent = 0;
    ~Work() {
        fprintf(stderr,
                "WORK {\"columns\":%llu,\"streams\":%llu,\"heads\":%llu,\"lower_skipped\":%llu,"
                "\"group2_visits\":%llu,\"group1_scans\":%llu,\"hops\":%llu,\"collisions\":%llu,"
                "\"readds\":%llu,\"pairs\":%llu,\"classify_scans\":%llu,\"critical_cells\":%llu,"
                "\"emergent\":%llu}\n",
                columns, streams, heads, lower_skipped, group2_visits, group1_scans, hops,
                collisions, readds, pairs, classify_scans, critical_cells, emergent);
    }
} work;
#else
#define WORK(x) ((void)0)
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

struct Engine {
    int n = 0, dim_max = 1, W = 0;
    value_t threshold = 0;
    std::vector<value_t> dist;  // compressed lower triangle
    // edges in filtration order
    size_t E = 0;
    std::vector<int32_t> elo, ehi;
    std::vector<value_t> elen;
    hvec<rank_t> RK;  // n x n rank matrix
    std::vector<uint32_t> nl_off;
    // per vertex, entries (rank << 32 | (partner + 1) << 16 | neighbour) by increasing rank,
    // where partner is the partner of the edge of that rank
    hvec<uint64_t> nl;
    hvec<uint32_t> epos;  // position of edge r in the lists of elo[r] and ehi[r]
    std::vector<int32_t> partner;  // per edge: min C_e, or -1
    std::vector<uint8_t> mst;
    Binomial B;
    // critical cells by dimension (vertices ascending, block rank)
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
    // Edges, ranks and rank-sorted neighbour lists
    // ------------------------------------------------------------------
    void sort_edges() {
        // keys (length bits << 32 | hi << 16 | lo), generated in CNS order
        hvec<uint64_t> kv((size_t)n * (n - 1) / 2 + 1), tv;
        uint64_t* keys = kv.data();
        size_t m = 0;
        for (int j = 1; j < n; ++j) {
            const value_t* rowj = &dist[(size_t)j * (j - 1) / 2];
            const uint64_t jj = (uint64_t)j << 16;
            for (int i = 0; i < j; ++i) {
                const value_t x = rowj[i];
                if (x <= threshold) {
                    uint32_t b;
                    std::memcpy(&b, &x, 4);
                    keys[m++] = ((uint64_t)b << 32) | jj | (uint32_t)i;
                }
            }
        }
        // stable LSD radix sort on the 32 length bits (16-bit digits): ties keep CNS order
        {
            tv.resize(m + 1);
            uint64_t* tmp = tv.data();
            std::vector<uint32_t> cnt(65537);
            for (int sh = 32; sh < 64; sh += 16) {
                std::fill(cnt.begin(), cnt.end(), 0);
                for (size_t i = 0; i < m; ++i) ++cnt[((keys[i] >> sh) & 0xffff) + 1];
                if (m && cnt[((keys[0] >> sh) & 0xffff) + 1] == m) continue;
                for (int i = 0; i < 65536; ++i) cnt[i + 1] += cnt[i];
                for (size_t i = 0; i < m; ++i) tmp[cnt[(keys[i] >> sh) & 0xffff]++] = keys[i];
                std::swap(keys, tmp);
            }
        }
        E = m;
        elo.resize(E);
        ehi.resize(E);
        elen.resize(E);
        for (size_t r = 0; r < E; ++r) {
            const uint64_t k = keys[r];
            elo[r] = (int)(k & 0xffff);
            ehi[r] = (int)((k >> 16) & 0xffff);
            const uint32_t b = (uint32_t)(k >> 32);
            std::memcpy(&elen[r], &b, 4);
        }
    }

    // rank matrix and rank-sorted neighbour lists (needs partner)
    void build_lists() {
        RK.assign((size_t)n * n, RINF);
        std::vector<uint32_t> deg(n + 1, 0);
        for (size_t r = 0; r < E; ++r) {
            ++deg[elo[r]];
            ++deg[ehi[r]];
        }
        nl_off.assign(n + 1, 0);
        for (int v = 0; v < n; ++v) nl_off[v + 1] = nl_off[v] + deg[v];
        nl.resize(nl_off[n]);
        epos.resize(2 * E);
        std::vector<uint32_t> fill(nl_off.begin(), nl_off.end() - 1);
        for (size_t r = 0; r < E; ++r) {
            const int lo = elo[r], hi = ehi[r];
            RK[(size_t)lo * n + hi] = RK[(size_t)hi * n + lo] = (rank_t)r;
            const uint64_t base = ((uint64_t)r << 32) | ((uint64_t)(uint32_t)(partner[r] + 1) << 16);
            const uint32_t a = fill[lo]++, b = fill[hi]++;
            nl[a] = base | (uint32_t)hi;
            nl[b] = base | (uint32_t)lo;
            epos[2 * r] = a;
            epos[2 * r + 1] = b;
        }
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
    std::vector<uint64_t> g;          // graph of strictly earlier edges
    std::vector<int32_t> wlo_, whi_;  // nonzero word range of each row of g
    std::vector<uint64_t> scratch;
    std::vector<int32_t> stack;
    rank_t cur = 0;
    int32_t cur_lo = 0, cur_hi = 0;

    void record_critical(int dim, int depth) {
        // vertices: cur_lo, cur_hi and stack[0..depth-1] (decreasing)
        int32_t tmp[MAXV];
        int m = 0, i = 0, j = depth - 1;
        int32_t base[2] = {cur_lo, cur_hi};
        while (i < 2 && j >= 0) tmp[m++] = base[i] < stack[j] ? base[i++] : stack[j--];
        while (i < 2) tmp[m++] = base[i++];
        while (j >= 0) tmp[m++] = stack[j--];
        crit_v[dim].insert(crit_v[dim].end(), tmp, tmp + m);
        crit_r[dim].push_back(cur);
        WORK(critical_cells);
    }

    // children of the node stack[0..depth-1]: (depth+2)-simplices
    void walk(const uint64_t* cand, int wl, int wh, int depth) {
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
            const uint64_t* gf = &g[(size_t)first * W];
            for (int w = first >> 6; w <= wh; ++w) {
                uint64_t att = cand[w] & ~gf[w];
                if (w == (first >> 6)) att &= ~((uint64_t)1 << (first & 63));
                while (att) {
                    const int x = w * 64 + ctz64(att);
                    att &= att - 1;
                    const uint64_t* gx = &g[(size_t)x * W];
                    const int cw = x >> 6;
                    bool any = false;
                    for (int t = wl; t < cw && !any; ++t) any = (cand[t] & gx[t]) != 0;
                    if (!any) any = (cand[cw] & gx[cw] & (((uint64_t)1 << (x & 63)) - 1)) != 0;
                    if (!any) {
                        stack[depth] = x;
                        record_critical(dim, depth + 1);
                    }
                }
            }
            return;
        }
        uint64_t* nxt = &scratch[(size_t)(depth + 1) * W];
        for (int w = first >> 6; w <= wh; ++w) {
            uint64_t bits = cand[w];
            if (w == (first >> 6)) bits &= ~((uint64_t)1 << (first & 63));
            while (bits) {
                const int x = w * 64 + ctz64(bits);
                bits &= bits - 1;
                const uint64_t* gx = &g[(size_t)x * W];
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
                stack[depth] = x;
                if (!any) {
                    record_critical(dim, depth + 1);
                    continue;
                }
                walk(nxt, nl_, nh, depth + 1);
            }
        }
    }

    std::vector<rank_t> crit_edges;

    void forward_pass() {
        W = (n + 63) / 64;
        g.assign((size_t)W * n, 0);
        wlo_.assign(n, W);
        whi_.assign(n, -1);
        scratch.assign((size_t)(dim_max + 2) * W, 0);
        stack.assign(dim_max + 2, 0);
        partner.assign(E, -1);
        mst.assign(E, 0);
        crit_v.assign(dim_max + 2, {});
        crit_r.assign(dim_max + 2, {});
        std::vector<int32_t> uf(n);
        for (int i = 0; i < n; ++i) uf[i] = i;
        auto find = [&](int x) {
            while (uf[x] != x) x = uf[x] = uf[uf[x]];
            return x;
        };
        out.str("persistence intervals in dim 0:\n");
        for (size_t r = 0; r < E; ++r) {
            const int a = elo[r], b = ehi[r];
            int ra = find(a), rb = find(b);
            if (ra != rb) {
                uf[std::max(ra, rb)] = std::min(ra, rb);
                mst[r] = 1;
                if (elen[r] != 0) out.bar(0, elen[r]);
            }
            if (dim_max == 1) {
                const int wl = std::max(wlo_[a], wlo_[b]), wh = std::min(whi_[a], whi_[b]);
                const uint64_t *ga = &g[(size_t)a * W], *gb = &g[(size_t)b * W];
                int first = -1;
                for (int t = wl; t <= wh; ++t)
                    if (uint64_t v = ga[t] & gb[t]) {
                        first = t * 64 + ctz64(v);
                        break;
                    }
                partner[r] = first;
                if (first < 0 && !mst[r]) crit_edges.push_back((rank_t)r);
            } else if (dim_max >= 2) {
                const int wl = std::max(wlo_[a], wlo_[b]), wh = std::min(whi_[a], whi_[b]);
                uint64_t* C = &scratch[0];
                int first = -1, cl = W, ch = -1;
                for (int t = wl; t <= wh; ++t) {
                    uint64_t v = g[(size_t)a * W + t] & g[(size_t)b * W + t];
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
                    cur = (rank_t)r;
                    cur_lo = a;
                    cur_hi = b;
                    walk(C, cl, ch, 0);
                }
            }
            g[(size_t)a * W + (b >> 6)] |= (uint64_t)1 << (b & 63);
            g[(size_t)b * W + (a >> 6)] |= (uint64_t)1 << (a & 63);
            wlo_[a] = std::min(wlo_[a], b >> 6);
            whi_[a] = std::max(whi_[a], b >> 6);
            wlo_[b] = std::min(wlo_[b], a >> 6);
            whi_[b] = std::max(whi_[b], a >> 6);
        }
        for (int v = 0; v < n; ++v)
            if (find(v) == v) out.inf(0);
        g.clear();
        g.shrink_to_fit();
    }

    // ------------------------------------------------------------------
    // Classification of a cofacet
    // ------------------------------------------------------------------
    // any x in [lo, hi) with r0[x], r1[x], r2[x] < K (SSE2)
    static inline bool any3(const rank_t* r0, const rank_t* r1, const rank_t* r2, int lo, int hi,
                            rank_t K) {
        int x = lo;
        const __m128i vK = _mm_set1_epi32(K);
        for (; x + 8 <= hi; x += 8) {
            const __m128i a0 = _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)(r0 + x)), vK);
            const __m128i a1 = _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)(r0 + x + 4)), vK);
            const __m128i b0 = _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)(r1 + x)), vK);
            const __m128i b1 = _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)(r1 + x + 4)), vK);
            const __m128i c0 = _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)(r2 + x)), vK);
            const __m128i c1 = _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)(r2 + x + 4)), vK);
            const __m128i m = _mm_or_si128(_mm_and_si128(_mm_and_si128(a0, b0), c0),
                                           _mm_and_si128(_mm_and_si128(a1, b1), c1));
            if (_mm_movemask_epi8(m)) return true;
        }
        for (; x < hi; ++x)
            if (r0[x] < K && r1[x] < K && r2[x] < K) return true;
        return false;
    }

    // bit k set iff r0[x+k], r1[x+k], r2[x+k] < K, for k < 8 (SSE2)
    static inline int mask8_all3(const rank_t* r0, const rank_t* r1, const rank_t* r2, int x, rank_t K) {
        const __m128i vK = _mm_set1_epi32(K);
        const __m128i a0 = _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)(r0 + x)), vK);
        const __m128i a1 = _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)(r0 + x + 4)), vK);
        const __m128i b0 = _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)(r1 + x)), vK);
        const __m128i b1 = _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)(r1 + x + 4)), vK);
        const __m128i c0 = _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)(r2 + x)), vK);
        const __m128i c1 = _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)(r2 + x + 4)), vK);
        const __m128i m0 = _mm_and_si128(c0, _mm_and_si128(a0, b0));
        const __m128i m1 = _mm_and_si128(c1, _mm_and_si128(a1, b1));
        return _mm_movemask_ps(_mm_castsi128_ps(m0)) | (_mm_movemask_ps(_mm_castsi128_ps(m1)) << 4);
    }

    // bit k set iff r0, r1, r2 < K and r3 >= K at x+k, for k < 8 (SSE2)
    static inline int mask8_att4(const rank_t* r0, const rank_t* r1, const rank_t* r2, const rank_t* r3,
                                 int x, rank_t K) {
        const __m128i vK = _mm_set1_epi32(K);
        __m128i m[2];
        for (int h = 0; h < 2; ++h) {
            const int y = x + 4 * h;
            const __m128i a = _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)(r0 + y)), vK);
            const __m128i b = _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)(r1 + y)), vK);
            const __m128i c = _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)(r2 + y)), vK);
            const __m128i d = _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)(r3 + y)), vK);
            m[h] = _mm_andnot_si128(d, _mm_and_si128(_mm_and_si128(a, b), c));
        }
        return _mm_movemask_ps(_mm_castsi128_ps(m[0])) | (_mm_movemask_ps(_mm_castsi128_ps(m[1])) << 4);
    }

    // bit k set iff r0[x+k] < K, r1[x+k] < K and r2[x+k] >= K, for k < 8 (SSE2)
    static inline int mask8_attention(const rank_t* r0, const rank_t* r1, const rank_t* r2, int x,
                                      rank_t K) {
        const __m128i vK = _mm_set1_epi32(K);
        const __m128i a0 = _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)(r0 + x)), vK);
        const __m128i a1 = _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)(r0 + x + 4)), vK);
        const __m128i b0 = _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)(r1 + x)), vK);
        const __m128i b1 = _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)(r1 + x + 4)), vK);
        const __m128i c0 = _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)(r2 + x)), vK);
        const __m128i c1 = _mm_cmplt_epi32(_mm_loadu_si128((const __m128i*)(r2 + x + 4)), vK);
        const __m128i m0 = _mm_andnot_si128(c0, _mm_and_si128(a0, b0));
        const __m128i m1 = _mm_andnot_si128(c1, _mm_and_si128(a1, b1));
        return _mm_movemask_ps(_mm_castsi128_ps(m0)) | (_mm_movemask_ps(_mm_castsi128_ps(m1)) << 4);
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
        // p < m and p is an earlier neighbour of eu and ev
        const rank_t* rr[MAXV];
        bool pin = true;
        for (int i = 1; i < nr; ++i) {
            rr[i] = row(res[i]);
            pin = pin && rr[i][p] < K;
        }
        if (pin && rm[p] < K) return LOWER;
        WORK(classify_scans);
        bool nonempty = pin;
        if (nr == 2) {
            const rank_t* r1 = rr[1];
            const int f = witness_walk(m, p, K, ru, rv, r1);
            if (f == 1) return LOWER;
            if (f == 0) {
                // no witness adjacent to m: upper iff no vertex below m is a common neighbour
                if (nonempty) return CRITICAL;
                for (int w = p + 1; w < m; ++w)
                    if (ru[w] < K && rv[w] < K && r1[w] < K) return CRITICAL;
                return UPPER;
            }
            // lower iff some x in (p, m) is an earlier neighbour of eu, ev, res[1] and m
            for (int w = p + 1; w < m; ++w) {
                if (ru[w] >= K || rv[w] >= K || r1[w] >= K) continue;
                nonempty = true;
                if (rm[w] < K) return LOWER;
            }
            return nonempty ? CRITICAL : UPPER;
        }
        for (int w = p + 1; w < m; ++w) {
            if (ru[w] >= K || rv[w] >= K) continue;
            bool in = true;
            for (int i = 1; i < nr && in; ++i) in = rr[i][w] < K;
            if (!in) continue;
            nonempty = true;
            if (rm[w] < K) return LOWER;
        }
        return nonempty ? CRITICAL : UPPER;
    }

    // ------------------------------------------------------------------
    // Lazy coboundary streams (upper and critical cofacets only)
    // ------------------------------------------------------------------
    // The cofacets rho u {w} in the block of rho (key rank R) form group 1;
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
        int8_t ncs, ics;  // critical siblings collected from a short prefix (ncs < 0: not used)
        uint16_t cs[MAXSIB];
        rank_t g1K;  // pending group-1 cofacet (RINF: none)
        index_t g1C;
        int32_t g1w;
        uint8_t g1t;
        uint32_t pos[MAXV - 1], end[MAXV - 1];
        rank_t cK[MAXV - 1];  // per list: candidate key, or lower bound if cC < 0
        index_t cC[MAXV - 1];
        int32_t cw[MAXV - 1];
        uint8_t ct[MAXV - 1];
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
    std::vector<std::vector<Expect>> dbg_list;
    std::vector<size_t> dbg_pos;
    void dbg_init(int id, const int32_t* v, int q, rank_t sK, index_t sC) {
        if ((int)dbg_list.size() <= id) dbg_list.resize(id + 1), dbg_pos.resize(id + 1);
        std::vector<Expect>& L = dbg_list[id];
        L.clear();
        dbg_pos[id] = 0;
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
    void dbg_head(int id) const {
        const Stream& s = pool[id];
        const std::vector<Expect>& L = dbg_list[id];
        const size_t i = dbg_pos[id];
        if (s.hK == RINF) assert(i == L.size());
        else if (s.hC < 0) assert(i == L.size() || L[i].K >= s.hK);
        else assert(i < L.size() && L[i].K == s.hK && L[i].C == s.hC);
    }
    void dbg_consume(int id, uint8_t t) {
        dbg_head(id);
        assert(pool[id].hC >= 0 && dbg_list[id][dbg_pos[id]].t == t);
        ++dbg_pos[id];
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

    // walk list i up to rank bound (at least min_steps entries): find its
    // next upper or critical cofacet, or leave a lower bound
    void refine_list(Stream& s, int i, rank_t bound) {
        uint32_t pos = s.pos[i];
        const uint32_t end = s.end[i];
        {
            const uint32_t m = pos + MIN_STEPS < end ? pos + MIN_STEPS : end - 1;
            if (pos < end) bound = std::max(bound, (rank_t)(nl[m] >> 32));
        }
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
                    return;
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
                return;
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
                    return;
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
                return;
            }
        }
        s.pos[i] = end;
        s.cK[i] = RINF;
        s.cC[i] = -1;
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
            s.cK[i] = s.pos[i] < s.end[i] ? (rank_t)(nl[s.pos[i]] >> 32) : RINF;
            s.cC[i] = -1;
        }
        refresh(s);
    }

    // resolve lower bounds of s up to rank bound
    inline void refine(Stream& s, rank_t bound) {
        for (int i = 0; i < s.q; ++i)
            if (s.cC[i] < 0 && s.cK[i] != RINF && s.cK[i] <= bound) refine_list(s, i, bound);
        refresh(s);
    }

    // new stream for the coboundary of rho, restricted to keys > (sK, sC);
    // g1start: first vertex to consider in rho's own block
    int make_stream(const int32_t* v, int q, rank_t R, rank_t sK, index_t sC, int g1start = 0, int ap = -1) {
        WORK(streams);
        if (npool == pool.size()) pool.emplace_back();
        Stream& s = pool[npool++];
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
            s.end[i] = nl_off[v[i] + 1];
            s.cK[i] = s.pos[i] < s.end[i] ? (rank_t)(nl[s.pos[i]] >> 32) : RINF;
            s.cC[i] = -1;
        }
        refresh(s);
#ifndef NDEBUG
        dbg_init((int)npool - 1, v, q, sK, sC);
        dbg_head((int)npool - 1);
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

    void reduce_dimension(int dim, const std::vector<int32_t>& cv, const std::vector<rank_t>& cr,
                          const Hash& cleared, Hash& pivots) {
        {
            char t[64];
            snprintf(t, sizeof t, "persistence intervals in dim %d:\n", dim);
            out.str(t);
        }
        const int q = dim + 1;
        const size_t ncols = cr.size();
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
                        // lower bound: walk only as far as the next stream requires
                        const rank_t bound = heap.empty() ? RINF - 1 : heap.top().K;
                        refine(h, bound);
#ifndef NDEBUG
                        dbg_head(s0);
#endif
                        if (h.hK != RINF) hpush(s0);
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
                    dbg_consume(s0, ptype);
#endif
                    int parity = 1;
                    WORK(heads);
                    consume(h);
#ifndef NDEBUG
                    dbg_head(s0);
#endif
                    if (h.hK != RINF) hpush(s0);
                    while (!heap.empty() && heap.top().K == pK && heap.top().C == pC) {
                        const int s1 = hpop();
                        parity ^= 1;
                        WORK(heads);
#ifndef NDEBUG
                        dbg_consume(s1, ptype);
#endif
                        consume(pool[s1]);
#ifndef NDEBUG
                        dbg_head(s1);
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
                    // add the stored reduction column of j
                    for (int32_t t = col_vstart[j]; t < col_vstart[j + 1]; ++t) {
                        const int32_t* xv = &v_verts[(size_t)t * q];
                        WORK(readds);
                        int nid = make_stream(xv, q, v_rank[t], pK, pC);
                        if (nid >= 0) hpush(nid);
                        vlist.push_back({cns_of(xv, q, B), (uint32_t)vbufr.size()});
                        vbuf.insert(vbuf.end(), xv, xv + q);
                        vbufr.push_back(v_rank[t]);
                    }
                    first_pivot = false;
                    continue;
                }
                if (ptype == UPPER) {
                    WORK(hops);
                    // apparent facet: remove the minimal residual vertex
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
                    // the apparent facet: lower, in block pK, with first child ptau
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
                break;
            }
        }
    }

    void compute() {
#ifdef PHASE_TIMES
        auto T = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        double t0 = T();
        sort_edges();
        double t1 = T();
        forward_pass();
        double t15 = T();
        build_lists();
        double t2 = T();
        fprintf(stderr, "PHASE sort %.4f forward %.4f lists %.4f\n", t1 - t0, t15 - t1, t2 - t15);
#else
        sort_edges();
        forward_pass();
        build_lists();
#endif
        Hash cleared, pivots;
        cleared.init(1);
        for (int dim = 1; dim <= dim_max; ++dim) {
            if (dim == 1) {
                std::vector<int32_t> cv;
                std::vector<rank_t> cr;
                for (rank_t r : crit_edges) {
                    cv.push_back(elo[r]);
                    cv.push_back(ehi[r]);
                    cr.push_back(r);
                }
                reduce_dimension(1, cv, cr, cleared, pivots);
            } else {
                reduce_dimension(dim, crit_v[dim], crit_r[dim], cleared, pivots);
            }
            std::swap(cleared, pivots);
#ifdef PHASE_TIMES
            fprintf(stderr, "PHASE reduce%d %.4f\n", dim, T() - t2);
            t2 = T();
#endif
        }
    }
};

int main(int argc, char** argv) {
    const char* filename = nullptr;
    int dim_max = 1;
    value_t threshold = std::numeric_limits<value_t>::max();
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dim") dim_max = atoi(argv[++i]);
        else if (a == "--threshold") threshold = (value_t)atof(argv[++i]);
        else if (a == "--format") {
            std::string f = argv[++i];
            if (f != "binary") {
                fprintf(stderr, "only --format binary is supported\n");
                return 1;
            }
        } else filename = argv[i];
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
    en.compute();
}
