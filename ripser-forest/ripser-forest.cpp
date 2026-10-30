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
#include <fstream>
#include <iostream>
#include <limits>
#include <queue>
#include <string>
#include <vector>
#include <emmintrin.h>

typedef float value_t;
typedef int64_t index_t;
typedef int32_t rank_t;
static const rank_t RINF = std::numeric_limits<int32_t>::max();
static const int MAXV = 8;  // vertices per cofacet: dim_max + 2 <= MAXV
#ifndef WITNESS_CAP
#define WITNESS_CAP 32
#endif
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
#define WORK(x)
#endif

static inline int ctz64(uint64_t x) { return __builtin_ctzll(x); }

struct Binomial {
    std::vector<index_t> t;
    int kmax = 0;
    void init(int n, int k) {
        kmax = k;
        t.assign((size_t)(n + 1) * (k + 1), 0);
        for (int i = 0; i <= n; ++i) {
            t[(size_t)i * (k + 1)] = 1;
            for (int j = 1; j <= std::min(i, k); ++j)
                t[(size_t)i * (k + 1) + j] =
                    t[(size_t)(i - 1) * (k + 1) + j - 1] + (j < i ? t[(size_t)(i - 1) * (k + 1) + j] : 0);
        }
    }
    inline index_t operator()(int i, int j) const { return t[(size_t)i * (kmax + 1) + j]; }
};

static inline index_t cns_of(const int32_t* v, int m, const Binomial& B) {
    index_t c = 0;
    for (int k = 0; k < m; ++k) c += B(v[k], k + 1);
    return c;
}

enum CellType : uint8_t { LOWER = 0, UPPER = 1, CRITICAL = 2 };

struct Key {
    rank_t K;
    index_t C;
};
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
    std::vector<rank_t> RK;  // n x n rank matrix
    std::vector<uint32_t> nl_off;
    std::vector<uint64_t> nl;  // per vertex, (rank << 32 | neighbour), increasing rank
    std::vector<int32_t> nlp;  // partner of the edge of each entry of nl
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

    // ------------------------------------------------------------------
    // Edges, ranks and rank-sorted neighbour lists
    // ------------------------------------------------------------------
    void build_edges() {
        // keys (length bits << 32 | hi << 16 | lo), generated in CNS order
        std::vector<uint64_t> keys;
        keys.reserve((size_t)n * (n - 1) / 2);
        for (int j = 1; j < n; ++j) {
            const value_t* rowj = &dist[(size_t)j * (j - 1) / 2];
            for (int i = 0; i < j; ++i) {
                const value_t x = rowj[i];
                if (x <= threshold) {
                    uint32_t b;
                    std::memcpy(&b, &x, 4);
                    keys.push_back(((uint64_t)b << 32) | ((uint32_t)j << 16) | (uint32_t)i);
                }
            }
        }
        // stable LSD radix sort on the length bits: ties keep CNS order
        {
            std::vector<uint64_t> tmp(keys.size());
            for (int shift = 32; shift < 64; shift += 16) {
                std::vector<size_t> cnt(65537, 0);
                for (uint64_t x : keys) ++cnt[((x >> shift) & 0xffff) + 1];
                if (!keys.empty() && cnt[((keys[0] >> shift) & 0xffff) + 1] == keys.size()) continue;
                for (int i = 0; i < 65536; ++i) cnt[i + 1] += cnt[i];
                for (uint64_t x : keys) tmp[cnt[(x >> shift) & 0xffff]++] = x;
                keys.swap(tmp);
            }
        }
        E = keys.size();
        elo.resize(E);
        ehi.resize(E);
        elen.resize(E);
        RK.assign((size_t)n * n, RINF);
        std::vector<uint32_t> deg(n + 1, 0);
        for (size_t r = 0; r < E; ++r) {
            const uint64_t k = keys[r];
            const int lo = (int)(k & 0xffff), hi = (int)((k >> 16) & 0xffff);
            const uint32_t b = (uint32_t)(k >> 32);
            std::memcpy(&elen[r], &b, 4);
            elo[r] = lo;
            ehi[r] = hi;
            RK[(size_t)lo * n + hi] = RK[(size_t)hi * n + lo] = (rank_t)r;
            ++deg[lo];
            ++deg[hi];
        }
        nl_off.assign(n + 1, 0);
        for (int v = 0; v < n; ++v) nl_off[v + 1] = nl_off[v] + deg[v];
        nl.resize(nl_off[n]);
        std::vector<uint32_t> fill(nl_off.begin(), nl_off.end() - 1);
        for (size_t r = 0; r < E; ++r) {
            nl[fill[elo[r]]++] = ((uint64_t)r << 32) | (uint32_t)ehi[r];
            nl[fill[ehi[r]]++] = ((uint64_t)r << 32) | (uint32_t)elo[r];
        }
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
        nlp.resize(nl.size());
        for (size_t i = 0; i < nl.size(); ++i) nlp[i] = partner[(size_t)(nl[i] >> 32)];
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
            const int w = (int)(uint32_t)x;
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
        int32_t tau[MAXV], rs[MAXV], res[MAXV];
        const rank_t R = s.R;
        const int eu = elo[R], ev = ehi[R], p = partner[R];
        int nrs = 0;
        for (int i = 0; i < s.q; ++i)
            if (s.v[i] != eu && s.v[i] != ev) rs[nrs++] = s.v[i];
        const rank_t *r0 = row(eu), *r1 = row(ev), *r2 = row(rs[0]);
        const rank_t* rows[MAXV];
        for (int i = 1; i < nrs; ++i) rows[i] = row(rs[i]);
        int w = s.g1;
        while (w < n) {
            // next vertex below R in the rows of eu, ev and the first residual
            if (w + 8 <= n) {
                const int m = mask8_all3(r0, r1, r2, w, R);
                if (!m) {
                    w += 8;
                    continue;
                }
                w += ctz64((uint64_t)m);
            } else if (!(r0[w] < R && r1[w] < R && r2[w] < R)) {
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
                const index_t c = t == LOWER ? 0 : cns_with(s.v, s.q, w, tau);
                if (t != LOWER && key_less(s.sK, s.sC, R, c)) {
                    {
                        s.g1 = w + 1;
                        s.g1K = R;
                        s.g1C = c;
                        s.g1w = w;
                        s.g1t = t;
                        return;
                    }
                    WORK(lower_skipped);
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
                const int w = (int)(uint32_t)x;
                if (ro[w] >= K) continue;  // maximal edge is {o, w}
                const int p = nlp[pos];
                uint8_t t;
                if (p == o)
                    t = UPPER;
                else {
                    if (ro[p] < K) {
                        WORK(lower_skipped);
                        continue;
                    }
                    WORK(classify_scans);
                    const rank_t *rv = row(v), *rw = row(w);
                    int f = witness_walk(o, p, K, rv, rw, nullptr);
                    if (f < 0) f = any3(ro, rv, rw, p + 1, o, K);
                    if (f) {
                        WORK(lower_skipped);
                        continue;
                    }
                    t = CRITICAL;
                }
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
                const int w = (int)(uint32_t)x;
                bool top = true;
                for (int j = 0; j < s.q && top; ++j)
                    if (j != i) top = rows[j][w] < K;
                if (!top) continue;
                const CellType t = classify(res, s.q - 1, K, v, w, nlp[pos]);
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
    int make_stream(const int32_t* v, int q, rank_t R, rank_t sK, index_t sC, int g1start = 0) {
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
        s.g1 = (sK <= R && partner[R] >= 0) ? g1start : -1;
        if (s.g1 >= 0) {
            WORK(group1_scans);
            scan_group1(s);
        }
        const uint64_t lb = (uint64_t)std::max<rank_t>(sK, R + 1) << 32;
        for (int i = 0; i < q; ++i) {
            const uint64_t* b = &nl[nl_off[v[i]]];
            const uint64_t* e = &nl[nl_off[v[i] + 1]];
            s.pos[i] = (uint32_t)(std::lower_bound(b, e, lb) - &nl[0]);
            s.end[i] = nl_off[v[i] + 1];
            s.cK[i] = s.pos[i] < s.end[i] ? (rank_t)(nl[s.pos[i]] >> 32) : RINF;
            s.cC[i] = -1;
        }
        refresh(s);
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
        std::vector<HeapEntry> heap;
        auto hpush = [&](int id) {
            heap.push_back({pool[id].hK, id, pool[id].hC});
            std::push_heap(heap.begin(), heap.end(), HeapCmp());
        };
        auto hpop = [&]() {
            std::pop_heap(heap.begin(), heap.end(), HeapCmp());
            const int id = heap.back().id;
            heap.pop_back();
            return id;
        };
        std::vector<std::pair<index_t, uint32_t>> vlist;  // (cns, position in vbuf)
        std::vector<int32_t> vbuf;
        std::vector<rank_t> vbufr;
        for (size_t ci = ncols; ci-- > 0;) {
            const int32_t* sv = &cv[ci * q];
            const rank_t sr = cr[ci];
            if (dim >= 2 && cleared.get(cns_of(sv, q, B)) >= 0) continue;
            WORK(columns);
            npool = 0;
            heap.clear();
            vbuf.assign(sv, sv + q);
            vbufr.assign(1, sr);
            vlist.clear();
            vlist.push_back({cns_of(sv, q, B), 0});
            int id = make_stream(sv, q, sr, 0, -1);
            if (id >= 0) {
                hpush(id);
            }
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
                        const rank_t bound = heap.empty() ? RINF - 1 : heap.front().K;
                        refine(h, bound);
                        if (h.hK != RINF) {
                            hpush(s0);
                        }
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
                    int parity = 1;
                    WORK(heads);
                    consume(h);
                    if (h.hK != RINF) {
                        hpush(s0);
                    }
                    while (!heap.empty() && heap.front().K == pK && heap.front().C == pC) {
                        const int s1 = hpop();
                        parity ^= 1;
                        WORK(heads);
                        consume(pool[s1]);
                        if (pool[s1].hK != RINF) {
                            hpush(s1);
                        }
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
                        if (nid >= 0) {
                            hpush(nid);
                        }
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
                    int nid = make_stream(rho, q, pK, pK, pC, mres + 1);
                    if (nid >= 0) {
                        hpush(nid);
                    }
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
        build_edges();
        double t1 = T();
        forward_pass();
        double t2 = T();
        fprintf(stderr, "PHASE edges %.4f forward %.4f\n", t1 - t0, t2 - t1);
#else
        build_edges();
        forward_pass();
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
        std::vector<char> buf;
        char chunk[1 << 16];
        size_t got;
        while ((got = fread(chunk, 1, sizeof chunk, in)) > 0) buf.insert(buf.end(), chunk, chunk + got);
        if (filename) fclose(in);
        size_t m = buf.size() / 4;
        en.dist.resize(m);
        std::memcpy(en.dist.data(), buf.data(), m * 4);
        en.n = (int)((1 + std::sqrt(1.0 + 8.0 * m)) / 2 + 0.5);
    }
    const int n = en.n;
    en.dim_max = std::min(dim_max, n - 2);
    if (en.dim_max + 2 > MAXV) {
        fprintf(stderr, "dimension too large\n");
        return 1;
    }
    value_t enclosing = std::numeric_limits<value_t>::infinity(), maxd = 0;
    for (int i = 0; i < n; ++i) {
        value_t r = 0;
        for (int j = 0; j < n; ++j) r = std::max(r, en.d(i, j));
        enclosing = std::min(enclosing, r);
        maxd = std::max(maxd, r);
    }
    en.threshold = threshold == std::numeric_limits<value_t>::max() ? enclosing : threshold;
    {
        char t[128];
        snprintf(t, sizeof t, "distance matrix with %d points, using threshold at %.10g\n", n, (double)en.threshold);
        out.str(t);
    }
    en.B.init(n, en.dim_max + 2);
#ifdef PHASE_TIMES
    fprintf(stderr, "PHASE input+radius %.4f\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count());
#endif
    en.compute();
}
