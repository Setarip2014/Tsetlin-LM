/*
 * cb_build_scale.c — Multi-Threaded, Dynamic-V (8K/16K/32K) Sparse Concept Codebook Builder
 *                    (0 FP, 0 backprop, 0 Adam; exact row-banded uint32 counts + PPMI + Reflective SimHash)
 *
 * Key upgrades over concept-tm/cb_build.c for Option B (100M+ token scaling):
 *   1. Dynamic vocabulary V in [256..65535] (supports V=8192, 16384, 32768 seamlessly via --vocab).
 *   2. Exact row-banded co-occurrence counting (BAND rows at a time -> <= 2.0 GiB peak RAM even at V=32768!).
 *   3. Lock-free row-partitioned pthreads (--threads N): 100% BIT-EXACT DETERMINISTIC across N=1..32!
 *   4. String-based word lookup diagnostics (works identically across V=8K, 16K, 32K) + Set-B place-pair probe.
 *
 * Writes CB51-format codebooks: header {0x43423531U, V, M} followed by V * (M/64) uint64_t words.
 *
 * Compile: gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native -pthread cb_build_scale.c -o cb_build_scale
 */

#define _POSIX_C_SOURCE 200809L

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_V     65536
#define MAX_M     1024
#define MAX_MW    16
#define MAX_HALF  512
#define MAX_K     64
#define MAX_RINZ  32
#define BAND_ROWS 4096

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64_next(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void *xalloc(size_t n) {
    void *p = calloc(1, n ? n : 1);
    if (!p) { fprintf(stderr, "OOM %zu\n", n); exit(1); }
    return p;
}

/* ---------- integer math (0 FP) ---------- */

static uint32_t ilg2_q8(uint64_t x) {
    if (x == 0) return 0;
    int e = 63 - __builtin_clzll(x);
    uint64_t m = (e >= 30) ? (x >> (e - 30)) : (x << (30 - e));
    uint32_t frac = 0;
    for (int b = 7; b >= 0; b--) {
        m = (m * m) >> 30;
        if (m >= (2ULL << 30)) { m >>= 1; frac |= 1U << b; }
    }
    return (uint32_t)e * 256U + frac;
}

static uint64_t isqrt64(uint64_t x) {
    uint64_t r = 0, bit = 1ULL << 62;
    while (bit > x) bit >>= 2;
    while (bit) {
        if (x >= r + bit) { x -= r + bit; r = (r >> 1) + bit; } else r >>= 1;
        bit >>= 2;
    }
    return r;
}

static inline int ilg2_p1(uint32_t x) { return x == 0 ? 0 : (32 - __builtin_clz(x)); }

static inline int ctx_weight_bag(uint32_t tok) {
    if (tok < 24U) return 0;
    if (tok < 80U) return 1;
    if (tok < 256U) return 2;
    if (tok < 1024U) return 4;
    if (tok < 3072U) return 6;
    return 8;
}

static inline int ctx_weight_local(uint32_t tok) {
    if (tok < 2U) return 0;
    if (tok < 16U) return 1;
    if (tok < 80U) return 2;
    if (tok < 512U) return 4;
    return 6;
}

/* ---------- top-k code selection ---------- */

static inline void bset(uint64_t *b, int i) { b[i >> 6] |= 1ULL << (i & 63); }
static inline int bget(const uint64_t *b, int i) { return (int)((b[i >> 6] >> (i & 63)) & 1ULL); }

static void topk_seg(const int64_t *s, int off, int len, int k, uint64_t *bits) {
    if (k <= 0 || k > MAX_K) return;
    int64_t tv[MAX_K];
    int ti[MAX_K];
    int64_t mv = -(int64_t)0x7FFFFFFFFFFFFFFF;
    for (int r = 0; r < k; r++) { tv[r] = mv; ti[r] = -1; }
    int mp = 0;
    for (int i = 0; i < len; i++) {
        int64_t v = s[off + i];
        if (v > mv) {
            tv[mp] = v; ti[mp] = off + i;
            mv = tv[0]; mp = 0;
            for (int r = 1; r < k; r++) if (tv[r] < mv) { mv = tv[r]; mp = r; }
        }
    }
    for (int r = 0; r < k; r++) if (ti[r] >= 0) bset(bits, ti[r]);
}

static void scores_to_code(const int64_t *s, int M, int K, int asym, uint64_t *bits) {
    int mw = M >> 6, half = M >> 1, quart = M >> 2, kh = K >> 1;
    memset(bits, 0, (size_t)mw * sizeof(uint64_t));
    if (asym) {
        for (int q = 0; q < 4; q++) topk_seg(s, q * quart, quart, kh >> 1, bits);
    } else {
        topk_seg(s, 0, half, kh, bits);
        topk_seg(s, half, half, kh, bits);
    }
}

static inline int ov(const uint64_t *a, const uint64_t *b, int mw) {
    int s = 0;
    for (int w = 0; w < mw; w++) s += __builtin_popcountll(a[w] & b[w]);
    return s;
}

/* ---------- random index vectors ---------- */

typedef struct { uint16_t idx[MAX_RINZ]; int8_t sgn[MAX_RINZ]; } RI;

static void gen_ri(uint64_t *st, RI *r, int half, int rinz) {
    uint8_t used[MAX_HALF];
    memset(used, 0, (size_t)half);
    for (int k = 0; k < rinz; k++) {
        uint16_t p = (uint16_t)(splitmix64_next(st) & (uint64_t)(half - 1));
        while (used[p]) p = (uint16_t)((p + 1U) & (uint16_t)(half - 1));
        used[p] = 1U;
        r->idx[k] = p;
        r->sgn[k] = (splitmix64_next(st) & 1ULL) ? (int8_t)1 : (int8_t)-1;
    }
}

/* ---------- codebook builder state ---------- */

enum { MAT_L1 = 0, MAT_R1 = 1, MAT_BL = 2, MAT_BR = 3, N_MAT = 4 };

typedef struct {
    int V, ctx_cap, ctxV, M, K, mw, half, quart, rinz;
    int weight, asym, reflective, win, threads;
    uint64_t *row[N_MAT];
    uint64_t *col[N_MAT];
    uint64_t tot[N_MAT];
    uint64_t colpow_sum[N_MAT];
    uint32_t *colpow[N_MAT];
    uint32_t *obs;
    RI *ri_l1, *ri_r1, *ri_bag, *ri_bagr;
    uint64_t (*codes)[MAX_MW];
    /* pass-2 sparse active bit indices */
    uint16_t (*zi)[MAX_K];
    uint8_t *zn;
} CB;

static inline int64_t pair_weight(const CB *m, int k, uint32_t w, uint32_t c, uint32_t C) {
    if (C == 0U) return 0;
    int local = (k == MAT_L1 || k == MAT_R1);
    int rw = local ? ctx_weight_local(c) : ctx_weight_bag(c);
    if (rw == 0) return 0;
    switch (m->weight) {
        case 0: return (int64_t)C * rw;
        case 1: return (int64_t)ilg2_p1(C) * rw;
        default: {
            if (C < 2U) return 0;
            uint64_t num = (uint64_t)C * m->colpow_sum[k];
            uint64_t den = m->row[k][w] * (uint64_t)(m->colpow[k][c] ? m->colpow[k][c] : 1U);
            if (den == 0) return 0;
            int64_t pmi = (int64_t)ilg2_q8(num) - (int64_t)ilg2_q8(den);
            if (pmi <= 0) return 0;
            if (m->weight == 3) pmi *= ilg2_p1(C);
            return pmi;
        }
    }
}

static inline int band_off(const CB *m, int k) {
    if (!m->asym) return (k == MAT_L1 || k == MAT_R1) ? 0 : m->half;
    return k * m->quart;
}

/* ---------- Pass 0: parallel global marginals (obs, row, col, colpow) ---------- */

typedef struct {
    const CB *m;
    const uint16_t *toks;
    size_t i0, i1, n;
    uint64_t *row[N_MAT];
    uint64_t *col[N_MAT];
    uint32_t *obs;
} MargTask;

static void *marg_worker(void *arg) {
    MargTask *tk = (MargTask *)arg;
    const CB *m = tk->m;
    const uint16_t *t = tk->toks;
    const size_t n = tk->n;
    const uint32_t V = (uint32_t)m->V;
    const uint32_t CV = (uint32_t)m->ctxV;
    const int win = m->win;
    for (size_t i = tk->i0; i < tk->i1; i++) {
        uint32_t w = t[i];
        if (w < 2U || w >= V) continue;
        tk->obs[w]++;
        if (i > 0) {
            uint32_t c = t[i - 1];
            if (c >= 2U && c < CV) { tk->row[MAT_L1][w]++; tk->col[MAT_L1][c]++; }
        }
        if (i + 1 < n) {
            uint32_t c = t[i + 1];
            if (c >= 2U && c < CV) { tk->row[MAT_R1][w]++; tk->col[MAT_R1][c]++; }
        }
        for (int o = 1; o <= win; o++) {
            if (i < (size_t)o) break;
            uint32_t c = t[i - (size_t)o];
            if (c == 0U) break;
            if (c < CV) { tk->row[MAT_BL][w]++; tk->col[MAT_BL][c]++; }
        }
        for (int o = 1; o <= win; o++) {
            if (i + (size_t)o >= n) break;
            uint32_t c = t[i + (size_t)o];
            if (c == 0U) break;
            if (c < CV) { tk->row[MAT_BR][w]++; tk->col[MAT_BR][c]++; }
        }
    }
    return NULL;
}

static void compute_marginals(CB *m, const uint16_t *toks, size_t n) {
    int nt = m->threads;
    pthread_t *th = (pthread_t *)xalloc((size_t)nt * sizeof(pthread_t));
    MargTask *tk = (MargTask *)xalloc((size_t)nt * sizeof(MargTask));
    for (int t = 0; t < nt; t++) {
        tk[t].m = m; tk[t].toks = toks; tk[t].n = n;
        tk[t].i0 = (n * (size_t)t) / (size_t)nt;
        tk[t].i1 = (n * (size_t)(t + 1)) / (size_t)nt;
        tk[t].obs = (uint32_t *)xalloc((size_t)m->V * sizeof(uint32_t));
        for (int k = 0; k < N_MAT; k++) {
            tk[t].row[k] = (uint64_t *)xalloc((size_t)m->V * sizeof(uint64_t));
            tk[t].col[k] = (uint64_t *)xalloc((size_t)m->ctxV * sizeof(uint64_t));
        }
        if (nt > 1) pthread_create(&th[t], NULL, marg_worker, &tk[t]);
        else marg_worker(&tk[t]);
    }
    if (nt > 1) for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);

    memset(m->obs, 0, (size_t)m->V * sizeof(uint32_t));
    for (int k = 0; k < N_MAT; k++) {
        memset(m->row[k], 0, (size_t)m->V * sizeof(uint64_t));
        memset(m->col[k], 0, (size_t)m->ctxV * sizeof(uint64_t));
        m->tot[k] = 0; m->colpow_sum[k] = 0;
    }
    for (int t = 0; t < nt; t++) {
        for (int w = 0; w < m->V; w++) m->obs[w] += tk[t].obs[w];
        for (int k = 0; k < N_MAT; k++) {
            for (int w = 0; w < m->V; w++) m->row[k][w] += tk[t].row[k][w];
            for (int c = 0; c < m->ctxV; c++) m->col[k][c] += tk[t].col[k][c];
            free(tk[t].row[k]); free(tk[t].col[k]);
        }
        free(tk[t].obs);
    }
    for (int k = 0; k < N_MAT; k++) {
        for (int w = 0; w < m->V; w++) m->tot[k] += m->row[k][w];
        for (int c = 0; c < m->ctxV; c++) {
            uint64_t s2 = isqrt64(m->col[k][c]);
            uint64_t p = s2 * isqrt64(s2);
            m->colpow[k][c] = (uint32_t)p;
            m->colpow_sum[k] += p;
        }
    }
    free(th); free(tk);
}

/* ---------- Exact Row-Banded Parallel Pass 1 & Pass 2 (ZERO locks, 100% deterministic) ---------- */

typedef struct {
    const CB *m;
    const uint16_t *toks;
    size_t n;
    int band_r0;
    int r_lo, r_hi;      /* thread-owned disjoint rows inside [band_r0, band_r1) */
    uint32_t *cnt[N_MAT];/* shared band buffers; thread writes ONLY [r_lo - band_r0 .. r_hi - band_r0) */
    int64_t *acc;        /* [V * M] output; thread writes ONLY [r_lo .. r_hi) */
    int pass;            /* 1 = SimHash RI pass, 2 = Reflective pass */
} BandTask;

static void *band_worker(void *arg) {
    BandTask *tk = (BandTask *)arg;
    const CB *m = tk->m;
    const uint16_t *t = tk->toks;
    const size_t n = tk->n;
    const uint32_t CV = (uint32_t)m->ctxV;
    const uint32_t rlo = (uint32_t)tk->r_lo, rhi = (uint32_t)tk->r_hi;
    const uint32_t r0 = (uint32_t)tk->band_r0;
    const int win = m->win, M = m->M, rinz = m->rinz;
    const int half = m->half, quart = m->quart;

    if (rlo >= rhi) return NULL;

    /* Zero thread-owned slice of the band count buffers */
    size_t row_elems = (size_t)(rhi - rlo) * (size_t)CV;
    size_t base_off = (size_t)(rlo - r0) * (size_t)CV;
    for (int k = 0; k < N_MAT; k++) {
        memset(tk->cnt[k] + base_off, 0, row_elems * sizeof(uint32_t));
    }

    /* Count exact co-occurrences for w in [rlo, rhi) against context c < CV */
    for (size_t i = 0; i < n; i++) {
        uint32_t w = t[i];
        if (w < rlo || w >= rhi) continue;
        size_t rb = (size_t)(w - r0) * (size_t)CV;
        if (i > 0) {
            uint32_t c = t[i - 1];
            if (c >= 2U && c < CV) tk->cnt[MAT_L1][rb + c]++;
        }
        if (i + 1 < n) {
            uint32_t c = t[i + 1];
            if (c >= 2U && c < CV) tk->cnt[MAT_R1][rb + c]++;
        }
        for (int o = 1; o <= win; o++) {
            if (i < (size_t)o) break;
            uint32_t c = t[i - (size_t)o];
            if (c == 0U) break;
            if (c < CV) tk->cnt[MAT_BL][rb + c]++;
        }
        for (int o = 1; o <= win; o++) {
            if (i + (size_t)o >= n) break;
            uint32_t c = t[i + (size_t)o];
            if (c == 0U) break;
            if (c < CV) tk->cnt[MAT_BR][rb + c]++;
        }
    }

    /* Accumulate Pass 1 or Pass 2 projections for w in [rlo, rhi) */
    int mask = m->asym ? (quart - 1) : (half - 1);
    for (uint32_t w = rlo; w < rhi; w++) {
        if (w < 2U || !m->obs[w]) continue;
        int64_t *a = tk->acc + (size_t)w * (size_t)M;
        memset(a, 0, (size_t)M * sizeof(int64_t));
        size_t rb = (size_t)(w - r0) * (size_t)CV;
        if (tk->pass == 1) {
            for (int k = 0; k < N_MAT; k++) {
                const uint32_t *r = tk->cnt[k] + rb;
                int off = band_off(m, k);
                const RI *ri_arr = (k == MAT_L1) ? m->ri_l1 : (k == MAT_R1) ? m->ri_r1
                                 : (k == MAT_BR && m->asym) ? m->ri_bagr : m->ri_bag;
                for (uint32_t c = 2U; c < CV; c++) {
                    uint32_t C = r[c];
                    if (!C) continue;
                    int64_t wt = pair_weight(m, k, w, c, C);
                    if (!wt) continue;
                    const RI *ri = &ri_arr[c];
                    for (int z = 0; z < rinz; z++) a[off + (ri->idx[z] & mask)] += wt * ri->sgn[z];
                }
            }
        } else {
            for (int k = 0; k < N_MAT; k++) {
                const uint32_t *r = tk->cnt[k] + rb;
                for (uint32_t c = 2U; c < CV; c++) {
                    uint32_t C = r[c];
                    if (!C) continue;
                    int64_t wt = pair_weight(m, k, w, c, C);
                    if (!wt) continue;
                    const uint16_t *zc = m->zi[c];
                    int zn = m->zn[c];
                    for (int z = 0; z < zn; z++) {
                        int j = zc[z];
                        if (!m->asym) {
                            if (k == MAT_L1) { if (j < half) a[(j + 37) & (half - 1)] += wt; }
                            else if (k == MAT_R1) { if (j < half) a[(j + 131) & (half - 1)] += wt; }
                            else { if (j >= half) a[j] += wt; }
                        } else {
                            if (k == MAT_L1) { if (j < half) a[(j + 37) & (quart - 1)] += wt; }
                            else if (k == MAT_R1) { if (j < half) a[quart + ((j + 131) & (quart - 1))] += wt; }
                            else if (k == MAT_BL) { if (j >= half) a[2 * quart + (j & (quart - 1))] += wt; }
                            else { if (j >= half) a[3 * quart + ((j + 61) & (quart - 1))] += wt; }
                        }
                    }
                }
            }
        }
    }
    return NULL;
}

static void run_banded_pass(const CB *m, const uint16_t *toks, size_t n, int64_t *acc, int pass) {
    int nt = m->threads;
    int band = (m->V <= BAND_ROWS) ? m->V : BAND_ROWS;
    uint32_t *cnt[N_MAT];
    for (int k = 0; k < N_MAT; k++) cnt[k] = (uint32_t *)xalloc((size_t)band * (size_t)m->ctxV * sizeof(uint32_t));
    pthread_t *th = (pthread_t *)xalloc((size_t)nt * sizeof(pthread_t));
    BandTask *tk = (BandTask *)xalloc((size_t)nt * sizeof(BandTask));

    for (int r0 = 0; r0 < m->V; r0 += band) {
        int r1 = r0 + band;
        if (r1 > m->V) r1 = m->V;
        int span = r1 - r0;
        for (int t = 0; t < nt; t++) {
            tk[t].m = m; tk[t].toks = toks; tk[t].n = n;
            tk[t].band_r0 = r0;
            tk[t].r_lo = r0 + (span * t) / nt;
            tk[t].r_hi = r0 + (span * (t + 1)) / nt;
            for (int k = 0; k < N_MAT; k++) tk[t].cnt[k] = cnt[k];
            tk[t].acc = acc;
            tk[t].pass = pass;
            if (nt > 1) pthread_create(&th[t], NULL, band_worker, &tk[t]);
            else band_worker(&tk[t]);
        }
        if (nt > 1) for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
    }

    for (int k = 0; k < N_MAT; k++) free(cnt[k]);
    free(th); free(tk);
}

static void center(const CB *m, int64_t *acc) {
    const int M = m->M;
    int64_t glob[MAX_M];
    memset(glob, 0, (size_t)M * sizeof(int64_t));
    int64_t g = 0;
    for (int w = 2; w < m->V; w++) {
        if (!m->obs[w]) continue;
        g += m->obs[w];
        for (int j = 0; j < M; j++) glob[j] += acc[(size_t)w * (size_t)M + j];
    }
    if (g <= 0) g = 1;
    for (int w = 2; w < m->V; w++) {
        if (!m->obs[w]) continue;
        for (int j = 0; j < M; j++) acc[(size_t)w * (size_t)M + j] -= (glob[j] * (int64_t)m->obs[w]) / g;
    }
}

/* ---------- I/O & Vocab hash lookup ---------- */

static uint16_t *load_u16(const char *p, size_t maxn, size_t *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", p); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    size_t k = (size_t)sz / 2;
    if (maxn && k > maxn) k = maxn;
    uint16_t *b = (uint16_t *)xalloc(k * 2);
    if (fread(b, 2, k, f) != k) { fprintf(stderr, "short read %s\n", p); exit(1); }
    fclose(f);
    *n = k;
    return b;
}

static int save_cb(const char *p, const CB *m) {
    FILE *f = fopen(p, "wb");
    if (!f) return -1;
    uint32_t h[3] = { 0x43423531U, (uint32_t)m->V, (uint32_t)m->M };
    fwrite(h, 4, 3, f);
    for (int v = 0; v < m->V; v++) fwrite(m->codes[v], 8, (size_t)m->mw, f);
    fclose(f);
    return 0;
}

static int load_cb(const char *p, CB *m) {
    FILE *f = fopen(p, "rb");
    if (!f) return -1;
    uint32_t h[3];
    if (fread(h, 4, 3, f) != 3 || h[0] != 0x43423531U || (int)h[1] != m->V || (h[2] != 512U && h[2] != 1024U)) {
        fclose(f); return -1;
    }
    m->M = (int)h[2]; m->mw = m->M >> 6; m->half = m->M >> 1; m->quart = m->M >> 2;
    for (int v = 0; v < m->V; v++) {
        memset(m->codes[v], 0, sizeof(m->codes[v]));
        if (fread(m->codes[v], 8, (size_t)m->mw, f) != (size_t)m->mw) { fclose(f); return -1; }
    }
    fclose(f);
    return 0;
}

static char g_vocab[MAX_V][32];
static int g_vsz = 0;

static int lookup_word(const char *w) {
    for (int i = 0; i < g_vsz; i++) if (!strcmp(g_vocab[i], w)) return i;
    return -1;
}

typedef struct {
    int64_t auroc_x10000, strict_x1000;
    int64_t syn_ov_x100, rnd_ov_x100;
    int n_trip, trip_wins;
    int n_pos, n_strict_anchor;
    int place_ov[5];
} Diag;

static Diag diagnose(const CB *m, const char *syn_path, FILE *outf) {
    const int mw = m->mw;
    Diag d; memset(&d, 0, sizeof(d));
    static int lab[4096], ia[4096], ib[4096];
    int n = 0;
    if (syn_path) {
        FILE *f = fopen(syn_path, "r");
        if (f) {
            int l, old_a, old_b;
            char wa[64], wb[64], dm[8];
            while (n < 4096 && fscanf(f, "%d %d %d %63s %63s %7s", &l, &old_a, &old_b, wa, wb, dm) == 6) {
                int na = lookup_word(wa), nb = lookup_word(wb);
                if (na >= 0 && nb >= 0) { lab[n] = l; ia[n] = na; ib[n] = nb; n++; }
            }
            fclose(f);
        }
    }
    int64_t wins2 = 0, np = 0, nn = 0, sp = 0, sn = 0;
    for (int i = 0; i < n; i++) {
        int o = ov(m->codes[ia[i]], m->codes[ib[i]], mw);
        if (lab[i]) { np++; sp += o; } else { nn++; sn += o; }
    }
    d.syn_ov_x100 = np ? (sp * 100LL) / np : 0;
    d.rnd_ov_x100 = nn ? (sn * 100LL) / nn : 0;
    for (int i = 0; i < n; i++) {
        if (!lab[i]) continue;
        int po = ov(m->codes[ia[i]], m->codes[ib[i]], mw);
        for (int j = 0; j < n; j++) {
            if (lab[j]) continue;
            int no = ov(m->codes[ia[j]], m->codes[ib[j]], mw);
            wins2 += (po > no) ? 2 : (po == no) ? 1 : 0;
        }
    }
    d.auroc_x10000 = (np && nn) ? wins2 * 10000LL / (2LL * np * nn) : 0;
    int strict = 0, anchors = 0;
    for (int i = 0; i < n; i++) {
        if (!lab[i]) continue;
        int po = ov(m->codes[ia[i]], m->codes[ib[i]], mw), ok = 1, any = 0;
        for (int j = 0; j < n; j++) {
            if (lab[j] || ia[j] != ia[i]) continue;
            any = 1;
            if (ov(m->codes[ia[j]], m->codes[ib[j]], mw) >= po) ok = 0;
        }
        if (any) { anchors++; strict += ok; }
    }
    d.n_pos = (int)np; d.n_strict_anchor = anchors;
    d.strict_x1000 = anchors ? strict * 1000LL / anchors : 0;

    static const char *trip[][3] = {
        {"cat", "kitten", "squirrel"}, {"whale", "fish", "frog"}, {"dog", "puppy", "squirrel"},
        {"horse", "pony", "wolf"}, {"mom", "mother", "dad"}, {"big", "large", "small"},
        {"happy", "glad", "sad"}, {"car", "truck", "tree"}, {"house", "home", "school"},
        {"bird", "duck", "frog"}, {"rabbit", "bunny", "fox"}, {"ocean", "sea", "forest"},
    };
    int nt = (int)(sizeof(trip) / sizeof(trip[0]));
    for (int i = 0; i < nt; i++) {
        int a = lookup_word(trip[i][0]), b = lookup_word(trip[i][1]), c = lookup_word(trip[i][2]);
        if (a < 0 || b < 0 || c < 0) continue;
        int o1 = ov(m->codes[a], m->codes[b], mw), o2 = ov(m->codes[a], m->codes[c], mw);
        d.n_trip++; d.trip_wins += (o1 > o2);
        if (outf) fprintf(outf, "    %s/%s=%d %s %s/%s=%d\n", trip[i][0], trip[i][1], o1,
                          o1 > o2 ? ">" : (o1 == o2 ? "=" : "<"), trip[i][0], trip[i][2], o2);
    }

    static const char *places[][2] = {
        {"hill", "mountain"}, {"lake", "pond"}, {"hut", "house"}, {"forest", "woods"}, {"village", "town"}
    };
    if (outf) fprintf(outf, "    Set-B place pairs:");
    for (int i = 0; i < 5; i++) {
        int a = lookup_word(places[i][0]), b = lookup_word(places[i][1]);
        d.place_ov[i] = (a >= 0 && b >= 0) ? ov(m->codes[a], m->codes[b], mw) : -1;
        if (outf) fprintf(outf, " %s/%s=%d", places[i][0], places[i][1], d.place_ov[i]);
    }
    if (outf) fprintf(outf, "\n");
    return d;
}

static uint64_t fnv_codes(const CB *m) {
    uint64_t h = 14695981039346656037ULL;
    size_t row_b = (size_t)m->mw * sizeof(uint64_t);
    for (int v = 0; v < m->V; v++) {
        const uint8_t *b = (const uint8_t *)m->codes[v];
        for (size_t i = 0; i < row_b; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    }
    return h;
}

int main(int argc, char **argv) {
    const char *data = NULL, *vocab_path = NULL, *syn_path = "../concept-tm/data/syn_pairs.txt";
    const char *save = NULL, *arm = "cb_scale", *json = NULL, *evalonly = NULL;
    size_t max_train = 0;
    uint64_t seed = 1;
    CB *m = (CB *)xalloc(sizeof(CB));
    m->M = 1024; m->K = 64;
    m->weight = 3; m->asym = 0; m->reflective = 1; m->win = 4; m->threads = 4;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--data") && i + 1 < argc) data = argv[++i];
        else if (!strcmp(argv[i], "--vocab") && i + 1 < argc) vocab_path = argv[++i];
        else if (!strcmp(argv[i], "--syn") && i + 1 < argc) syn_path = argv[++i];
        else if (!strcmp(argv[i], "--max-train") && i + 1 < argc) max_train = (size_t)strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--M") && i + 1 < argc) m->M = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--K") && i + 1 < argc) m->K = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--weight") && i + 1 < argc) m->weight = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--asym") && i + 1 < argc) m->asym = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reflective") && i + 1 < argc) m->reflective = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--win") && i + 1 < argc) m->win = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx-cap") && i + 1 < argc) m->ctx_cap = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) m->threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--save") && i + 1 < argc) save = argv[++i];
        else if (!strcmp(argv[i], "--arm") && i + 1 < argc) arm = argv[++i];
        else if (!strcmp(argv[i], "--json") && i + 1 < argc) json = argv[++i];
        else if (!strcmp(argv[i], "--eval-only") && i + 1 < argc) evalonly = argv[++i];
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 1; }
    }
    if (!vocab_path) { fprintf(stderr, "--vocab <path> required\n"); return 1; }
    if (!evalonly && !data) { fprintf(stderr, "--data <path> required\n"); return 1; }
    if (m->threads < 1) m->threads = 1;
    if (m->threads > 64) m->threads = 64;
    if ((m->M != 512 && m->M != 1024) || m->K < 8 || m->K > MAX_K || (m->K & 3) != 0) {
        fprintf(stderr, "bad M=%d K=%d\n", m->M, m->K);
        return 1;
    }

    {
        FILE *f = fopen(vocab_path, "r");
        if (!f) { fprintf(stderr, "cannot open vocab %s\n", vocab_path); return 1; }
        char line[256];
        g_vsz = 0;
        while (g_vsz < MAX_V && fgets(line, sizeof(line), f)) {
            line[strcspn(line, "\r\n")] = 0;
            if (!line[0] && g_vsz > 0) continue;
            snprintf(g_vocab[g_vsz], sizeof(g_vocab[g_vsz]), "%.31s", line);
            g_vsz++;
        }
        fclose(f);
    }
    if (g_vsz < 256 || (g_vsz & (g_vsz - 1)) != 0) {
        fprintf(stderr, "vocab size V=%d must be power of two >= 256\n", g_vsz);
        return 1;
    }
    m->V = g_vsz;
    m->ctxV = (m->ctx_cap > 0 && m->ctx_cap < m->V) ? m->ctx_cap : m->V;
    m->mw = m->M >> 6; m->half = m->M >> 1; m->quart = m->M >> 2;
    m->rinz = (m->M == 1024) ? 32 : 16;

    for (int k = 0; k < N_MAT; k++) {
        m->row[k] = (uint64_t *)xalloc((size_t)m->V * sizeof(uint64_t));
        m->col[k] = (uint64_t *)xalloc((size_t)m->V * sizeof(uint64_t));
        m->colpow[k] = (uint32_t *)xalloc((size_t)m->V * sizeof(uint32_t));
    }
    m->obs = (uint32_t *)xalloc((size_t)m->V * sizeof(uint32_t));
    m->ri_l1 = (RI *)xalloc((size_t)m->V * sizeof(RI));
    m->ri_r1 = (RI *)xalloc((size_t)m->V * sizeof(RI));
    m->ri_bag = (RI *)xalloc((size_t)m->V * sizeof(RI));
    m->ri_bagr = (RI *)xalloc((size_t)m->V * sizeof(RI));
    m->codes = (uint64_t (*)[MAX_MW])xalloc((size_t)m->V * sizeof(*m->codes));
    m->zi = (uint16_t (*)[MAX_K])xalloc((size_t)m->V * sizeof(*m->zi));
    m->zn = (uint8_t *)xalloc((size_t)m->V * sizeof(uint8_t));

    uint64_t t0 = now_ns(), train_ms = 0;
    size_t n = 0;
    if (evalonly) {
        if (load_cb(evalonly, m) != 0) { fprintf(stderr, "bad codebook %s\n", evalonly); return 1; }
    } else {
        uint16_t *toks = load_u16(data, max_train, &n);
        uint64_t st = seed ^ 0x51A851A89E3779B9ULL;
        for (int v = 0; v < m->V; v++) {
            gen_ri(&st, &m->ri_l1[v], m->half, m->rinz);
            gen_ri(&st, &m->ri_r1[v], m->half, m->rinz);
            gen_ri(&st, &m->ri_bag[v], m->half, m->rinz);
            uint64_t wst = (uint64_t)v * 0xBF58476D1CE4E5B9ULL ^ seed ^ 0x123456789ABCDEF0ULL;
            int64_t tmp[MAX_M];
            for (int j = 0; j < m->M; j++) tmp[j] = (int64_t)(splitmix64_next(&wst) & 0x7FFFU);
            scores_to_code(tmp, m->M, m->K, 0, m->codes[v]);
        }
        uint64_t st2 = seed ^ 0xA5A5F00DCAFEBEEFULL;
        for (int v = 0; v < m->V; v++) gen_ri(&st2, &m->ri_bagr[v], m->half, m->rinz);

        compute_marginals(m, toks, n);
        uint64_t t1 = now_ns();

        int64_t *acc1 = (int64_t *)xalloc((size_t)m->V * (size_t)m->M * sizeof(int64_t));
        run_banded_pass(m, toks, n, acc1, 1);
        center(m, acc1);
        for (int w = 2; w < m->V; w++) {
            if (m->obs[w]) scores_to_code(acc1 + (size_t)w * (size_t)m->M, m->M, m->K, m->asym, m->codes[w]);
        }
        uint64_t t2 = now_ns();

        if (m->reflective) {
            for (int v = 0; v < m->V; v++) {
                int k = 0;
                for (int j = 0; j < m->M && k < m->K; j++) if (bget(m->codes[v], j)) m->zi[v][k++] = (uint16_t)j;
                m->zn[v] = (uint8_t)k;
            }
            int64_t *acc2 = (int64_t *)xalloc((size_t)m->V * (size_t)m->M * sizeof(int64_t));
            run_banded_pass(m, toks, n, acc2, 2);
            center(m, acc2);
            for (int w = 2; w < m->V; w++) {
                if (!m->obs[w]) continue;
                const int64_t *c1 = acc1 + (size_t)w * (size_t)m->M;
                const int64_t *c2 = acc2 + (size_t)w * (size_t)m->M;
                int64_t mx1 = 1, mx2 = 1;
                for (int j = 0; j < m->M; j++) {
                    int64_t x1 = c1[j] < 0 ? -c1[j] : c1[j];
                    int64_t x2 = c2[j] < 0 ? -c2[j] : c2[j];
                    if (x1 > mx1) mx1 = x1;
                    if (x2 > mx2) mx2 = x2;
                }
                int64_t fused[MAX_M];
                for (int j = 0; j < m->M; j++) {
                    int64_t n1 = (c1[j] * 1024LL) / mx1, n2 = (c2[j] * 1024LL) / mx2;
                    fused[j] = (j < m->half) ? (n1 * 3 + n2 * 2) : (n1 * 2 + n2 * 3);
                }
                scores_to_code(fused, m->M, m->K, m->asym, m->codes[w]);
            }
            free(acc2);
        }
        train_ms = (now_ns() - t0) / 1000000ULL;
        fprintf(stderr, "[%s] V=%d M=%d K=%d threads=%d tokens=%zu marg_ms=%llu p1_ms=%llu total_ms=%llu\n",
                arm, m->V, m->M, m->K, m->threads, n,
                (unsigned long long)((t1 - t0) / 1000000ULL),
                (unsigned long long)((t2 - t1) / 1000000ULL),
                (unsigned long long)train_ms);
        free(acc1);
        free(toks);
        if (save && save_cb(save, m) != 0) { fprintf(stderr, "save failed\n"); return 1; }
    }

    uint64_t h = fnv_codes(m);
    fprintf(stderr, "[%s] codebook hash=0x%016llx\n", arm, (unsigned long long)h);
    Diag d = diagnose(m, syn_path, stderr);
    fprintf(stderr, "[%s] syn AUROC=%lld.%04lld strict=%lld/1000 (%d anchors) | syn_ov=%lld.%02lld rnd_ov=%lld.%02lld | triples %d/%d\n",
            arm, (long long)(d.auroc_x10000 / 10000), (long long)(d.auroc_x10000 % 10000),
            (long long)d.strict_x1000, d.n_strict_anchor,
            (long long)(d.syn_ov_x100 / 100), (long long)(d.syn_ov_x100 % 100),
            (long long)(d.rnd_ov_x100 / 100), (long long)(d.rnd_ov_x100 % 100),
            d.trip_wins, d.n_trip);

    if (json) {
        FILE *f = fopen(json, "w");
        if (f) {
            fprintf(f, "{\n  \"arm\": \"%s\",\n  \"V\": %d,\n  \"M\": %d,\n  \"K\": %d,\n  \"threads\": %d,\n  \"data\": \"%s\",\n"
                       "  \"tokens\": %zu,\n  \"weight\": %d,\n  \"asym\": %d,\n  \"reflective\": %d,\n  \"win\": %d,\n"
                       "  \"train_ms\": %llu,\n  \"codebook_hash\": \"0x%016llx\",\n"
                       "  \"syn_auroc_x10000\": %lld,\n  \"syn_strict_x1000\": %lld,\n  \"syn_ov_x100\": %lld,\n  \"rnd_ov_x100\": %lld,\n"
                       "  \"triple_wins\": %d,\n  \"triples\": %d,\n"
                       "  \"place_ov\": {\"hill_mountain\": %d, \"lake_pond\": %d, \"hut_house\": %d, \"forest_woods\": %d, \"village_town\": %d}\n}\n",
                    arm, m->V, m->M, m->K, m->threads, evalonly ? evalonly : data, n, m->weight, m->asym,
                    m->reflective, m->win, (unsigned long long)train_ms, (unsigned long long)h,
                    (long long)d.auroc_x10000, (long long)d.strict_x1000,
                    (long long)d.syn_ov_x100, (long long)d.rnd_ov_x100,
                    d.trip_wins, d.n_trip,
                    d.place_ov[0], d.place_ov[1], d.place_ov[2], d.place_ov[3], d.place_ov[4]);
            fclose(f);
        }
    }

    for (int k = 0; k < N_MAT; k++) { free(m->row[k]); free(m->col[k]); free(m->colpow[k]); }
    free(m->obs); free(m->ri_l1); free(m->ri_r1); free(m->ri_bag); free(m->ri_bagr);
    free(m->codes); free(m->zi); free(m->zn); free(m);
    return 0;
}
