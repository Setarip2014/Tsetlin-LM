/*
 * cb_build.c — Codebook-Resolution Upgrade for Sparse Concept Bitboards
 *              (0 FP, 0 backprop, 0 Adam; integer-only count matrices + SimHash)
 *
 * Builds CB51-format codebooks (V=8192, M=512 K=32 [64 B/word] or M=1024 K=64 [128 B/word])
 * from explicit integer co-occurrence count matrices:
 *
 *   --M 512|1024 --K 32|64  (default 512 / 32; 1024 / 64 doubles POPCNT SNR margin in 2 cache lines)
 *   --weight 0 : linear count x rank weight   (bit-exactly reproduces concept_tm --mode simhash at M=512)
 *   --weight 1 : sublinear TF damping          (1 + ilog2(count)) x rank weight
 *   --weight 2 : PPMI (Q8 integer log2, context-distribution smoothing c^(3/4) via isqrt)
 *   --weight 3 : PPMI x sublinear count        (damps rare-pair PPMI noise)
 *
 *   --asym 0   : original layout: [0..M/2-1] left-1 + right-1 superposed, [M/2..M-1] symmetric bag
 *   --asym 1   : directional bands: 4 quarters (left-1, right-1, left bag, right bag)
 *
 *   --reflective 1 : 2-hop reflective pass (Pass-2 accumulates neighbours' Pass-1 bits)
 *
 * Compile: gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native cb_build.c -o cb_build
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define V         8192
#define MAX_M     1024
#define MAX_MW    16
#define MAX_HALF  512
#define MAX_K     64
#define MAX_RINZ  32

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

/* ---------- integer math ---------- */

static uint32_t ilog2_q8(uint64_t x) {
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

static inline int ilog2_p1(uint32_t x) { return x == 0 ? 0 : (32 - __builtin_clz(x)); }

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
    int64_t tv[MAX_K]; int ti[MAX_K];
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

/* ---------- model ---------- */

enum { MAT_L1 = 0, MAT_R1 = 1, MAT_BL = 2, MAT_BR = 3, N_MAT = 4 };

typedef struct {
    int M, K, mw, half, quart, rinz;
    int weight, asym, reflective, win;
    uint32_t *cnt[N_MAT];
    uint64_t row[N_MAT][V], col[N_MAT][V], tot[N_MAT];
    uint64_t colpow_sum[N_MAT];
    uint32_t colpow[N_MAT][V];
    uint32_t obs[V];
    RI ri_l1[V], ri_r1[V], ri_bag[V], ri_bagr[V];
    uint64_t codes[V][MAX_MW];
} CB;

static void count_stream(CB *m, const uint16_t *t, size_t n) {
    const int win = m->win;
    for (size_t i = 0; i < n; i++) {
        uint32_t w = t[i];
        if (w < 2U) continue;
        size_t rb = (size_t)w * V;
        if (i > 0 && t[i - 1] >= 2U) m->cnt[MAT_L1][rb + t[i - 1]]++;
        if (i + 1 < n && t[i + 1] >= 2U) m->cnt[MAT_R1][rb + t[i + 1]]++;
        for (int o = 1; o <= win; o++) {
            if (i < (size_t)o) break;
            uint32_t c = t[i - (size_t)o];
            if (c == 0U) break;
            m->cnt[MAT_BL][rb + c]++;
        }
        for (int o = 1; o <= win; o++) {
            if (i + (size_t)o >= n) break;
            uint32_t c = t[i + (size_t)o];
            if (c == 0U) break;
            m->cnt[MAT_BR][rb + c]++;
        }
        m->obs[w]++;
    }
    for (int k = 0; k < N_MAT; k++) {
        m->tot[k] = 0; m->colpow_sum[k] = 0;
        memset(m->row[k], 0, sizeof(m->row[k]));
        memset(m->col[k], 0, sizeof(m->col[k]));
        for (int w = 0; w < V; w++) {
            const uint32_t *r = m->cnt[k] + (size_t)w * V;
            uint64_t s = 0;
            for (int c = 0; c < V; c++) { s += r[c]; m->col[k][c] += r[c]; }
            m->row[k][w] = s; m->tot[k] += s;
        }
        for (int c = 0; c < V; c++) {
            uint64_t s2 = isqrt64(m->col[k][c]);
            uint64_t p = s2 * isqrt64(s2);
            m->colpow[k][c] = (uint32_t)p;
            m->colpow_sum[k] += p;
        }
    }
}

static inline int64_t pair_weight(const CB *m, int k, uint32_t w, uint32_t c, uint32_t C) {
    if (C == 0U) return 0;
    int local = (k == MAT_L1 || k == MAT_R1);
    int rw = local ? ctx_weight_local(c) : ctx_weight_bag(c);
    if (rw == 0) return 0;
    switch (m->weight) {
        case 0: return (int64_t)C * rw;
        case 1: return (int64_t)ilog2_p1(C) * rw;
        default: {
            if (C < 2U) return 0;
            uint64_t num = (uint64_t)C * m->colpow_sum[k];
            uint64_t den = m->row[k][w] * (uint64_t)(m->colpow[k][c] ? m->colpow[k][c] : 1U);
            if (den == 0) return 0;
            int64_t pmi = (int64_t)ilog2_q8(num) - (int64_t)ilog2_q8(den);
            if (pmi <= 0) return 0;
            if (m->weight == 3) pmi *= ilog2_p1(C);
            return pmi;
        }
    }
}

static inline int band_off(const CB *m, int k) {
    if (!m->asym) return (k == MAT_L1 || k == MAT_R1) ? 0 : m->half;
    return k * m->quart;
}

static void pass1(CB *m, int64_t *acc, int64_t *wsum) {
    const int M = m->M, rinz = m->rinz;
    memset(acc, 0, (size_t)V * (size_t)M * sizeof(int64_t));
    memset(wsum, 0, (size_t)V * 2 * sizeof(int64_t));
    for (uint32_t w = 2; w < V; w++) {
        int64_t *a = acc + (size_t)w * (size_t)M;
        for (int k = 0; k < N_MAT; k++) {
            const uint32_t *r = m->cnt[k] + (size_t)w * V;
            int off = band_off(m, k);
            int mask = m->asym ? (m->quart - 1) : (m->half - 1);
            for (uint32_t c = 2; c < V; c++) {
                int64_t wt = pair_weight(m, k, w, c, r[c]);
                if (!wt) continue;
                const RI *ri = (k == MAT_L1) ? &m->ri_l1[c] : (k == MAT_R1) ? &m->ri_r1[c]
                             : (k == MAT_BR && m->asym) ? &m->ri_bagr[c] : &m->ri_bag[c];
                for (int z = 0; z < rinz; z++) a[off + (ri->idx[z] & mask)] += wt * ri->sgn[z];
            }
        }
        wsum[w * 2] = (int64_t)m->obs[w];
    }
}

static void center(const CB *m, int64_t *acc) {
    const int M = m->M;
    static int64_t glob[MAX_M];
    memset(glob, 0, (size_t)M * sizeof(int64_t));
    int64_t g = 0;
    for (int w = 2; w < V; w++) {
        if (!m->obs[w]) continue;
        g += m->obs[w];
        for (int j = 0; j < M; j++) glob[j] += acc[(size_t)w * (size_t)M + j];
    }
    if (g <= 0) g = 1;
    for (int w = 2; w < V; w++) {
        if (!m->obs[w]) continue;
        for (int j = 0; j < M; j++) acc[(size_t)w * (size_t)M + j] -= (glob[j] * (int64_t)m->obs[w]) / g;
    }
}

static void pass2_reflective(CB *m, const int64_t *acc1c) {
    const int M = m->M, K = m->K, half = m->half, quart = m->quart;
    int64_t *acc2 = (int64_t *)xalloc((size_t)V * (size_t)M * sizeof(int64_t));
    static uint16_t zi[V][MAX_K];
    static uint8_t zn[V];
    for (int v = 0; v < V; v++) {
        int k = 0;
        for (int j = 0; j < M && k < K; j++) if (bget(m->codes[v], j)) zi[v][k++] = (uint16_t)j;
        zn[v] = (uint8_t)k;
    }
    for (uint32_t w = 2; w < V; w++) {
        if (!m->obs[w]) continue;
        int64_t *a = acc2 + (size_t)w * (size_t)M;
        for (int k = 0; k < N_MAT; k++) {
            const uint32_t *r = m->cnt[k] + (size_t)w * V;
            for (uint32_t c = 2; c < V; c++) {
                int64_t wt = pair_weight(m, k, w, c, r[c]);
                if (!wt) continue;
                for (int z = 0; z < zn[c]; z++) {
                    int j = zi[c][z];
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
    center(m, acc2);
    for (uint32_t w = 2; w < V; w++) {
        if (!m->obs[w]) continue;
        const int64_t *c1 = acc1c + (size_t)w * (size_t)M;
        const int64_t *c2 = acc2 + (size_t)w * (size_t)M;
        int64_t mx1 = 1, mx2 = 1;
        for (int j = 0; j < M; j++) {
            int64_t x1 = c1[j] < 0 ? -c1[j] : c1[j];
            int64_t x2 = c2[j] < 0 ? -c2[j] : c2[j];
            if (x1 > mx1) mx1 = x1;
            if (x2 > mx2) mx2 = x2;
        }
        int64_t fused[MAX_M];
        for (int j = 0; j < M; j++) {
            int64_t n1 = (c1[j] * 1024LL) / mx1, n2 = (c2[j] * 1024LL) / mx2;
            fused[j] = (j < half) ? (n1 * 3 + n2 * 2) : (n1 * 2 + n2 * 3);
        }
        scores_to_code(fused, M, K, m->asym, m->codes[w]);
    }
    free(acc2);
}

/* ---------- I/O ---------- */

static uint16_t *load_u16(const char *p, size_t maxn, size_t *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", p); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); rewind(f);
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
    uint32_t h[3] = { 0x43423531U, V, (uint32_t)m->M };
    fwrite(h, 4, 3, f);
    for (int v = 0; v < V; v++) fwrite(m->codes[v], 8, (size_t)m->mw, f);
    fclose(f);
    return 0;
}

static int load_cb(const char *p, CB *m) {
    FILE *f = fopen(p, "rb");
    if (!f) return -1;
    uint32_t h[3];
    if (fread(h, 4, 3, f) != 3 || h[0] != 0x43423531U || h[1] != V || (h[2] != 512U && h[2] != 1024U)) {
        fclose(f); return -1;
    }
    m->M = (int)h[2]; m->mw = m->M >> 6; m->half = m->M >> 1; m->quart = m->M >> 2;
    for (int v = 0; v < V; v++) {
        memset(m->codes[v], 0, sizeof(m->codes[v]));
        if (fread(m->codes[v], 8, (size_t)m->mw, f) != (size_t)m->mw) { fclose(f); return -1; }
    }
    fclose(f);
    return 0;
}

/* ---------- integer diagnostics ---------- */

static char g_vocab[V][24];
static int lookup(const char *w) {
    for (int i = 0; i < V; i++) if (!strcmp(g_vocab[i], w)) return i;
    return -1;
}

typedef struct {
    int64_t auroc_x10000, strict_x1000, nn_x1000, cent_x1000;
    int64_t syn_ov_x100, rnd_ov_x100;
    int n_trip, trip_wins;
    int n_pos, n_strict_anchor, n_b;
} Diag;

static Diag diagnose(const CB *m, const char *dd, FILE *outf) {
    const int mw = m->mw;
    Diag d; memset(&d, 0, sizeof(d));
    char p[512];
    snprintf(p, sizeof(p), "%s/syn_pairs.txt", dd);
    FILE *f = fopen(p, "r");
    static int lab[4096], ia[4096], ib[4096];
    int n = 0;
    if (f) {
        char wa[64], wb[64], dm[8];
        while (n < 4096 && fscanf(f, "%d %d %d %63s %63s %7s", &lab[n], &ia[n], &ib[n], wa, wb, dm) == 6) n++;
        fclose(f);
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

    snprintf(p, sizeof(p), "%s/transfer_cats.txt", dd);
    f = fopen(p, "r");
    static int a_id[512], a_cat[512], b_id[512], b_cat[512];
    int na = 0, nb = 0;
    if (f) {
        int cid; char name[64], la[2048], lb[2048];
        while (fscanf(f, "%d %63s %2047s %2047s", &cid, name, la, lb) == 4) {
            for (char *tok = strtok(la, ","); tok; tok = strtok(NULL, ",")) { a_id[na] = atoi(tok); a_cat[na++] = cid; }
            for (char *tok = strtok(lb, ","); tok; tok = strtok(NULL, ",")) { b_id[nb] = atoi(tok); b_cat[nb++] = cid; }
        }
        fclose(f);
    }
    int64_t nn_credit = 0, cent_ok = 0;
    for (int i = 0; i < nb; i++) {
        int best = -1, ties = 0, hit = 0;
        for (int j = 0; j < na; j++) {
            int o = ov(m->codes[b_id[i]], m->codes[a_id[j]], mw);
            if (o > best) { best = o; ties = 1; hit = (a_cat[j] == b_cat[i]); }
            else if (o == best) { ties++; hit += (a_cat[j] == b_cat[i]); }
        }
        nn_credit += ties ? (1000LL * hit) / ties : 0;
        int64_t bs = -1, bc = 1; int bcat = -1;
        for (int c = 0; c < 16; c++) {
            int64_t s = 0, cn = 0;
            for (int j = 0; j < na; j++) if (a_cat[j] == c) { s += ov(m->codes[b_id[i]], m->codes[a_id[j]], mw); cn++; }
            if (!cn) continue;
            if (bcat < 0 || s * bc > bs * cn) { bs = s; bc = cn; bcat = c; }
        }
        cent_ok += (bcat == b_cat[i]);
    }
    d.n_b = nb;
    d.nn_x1000 = nb ? nn_credit / nb : 0;
    d.cent_x1000 = nb ? cent_ok * 1000LL / nb : 0;

    static const char *trip[][3] = {
        {"cat", "kitten", "squirrel"}, {"whale", "fish", "frog"}, {"dog", "puppy", "squirrel"},
        {"horse", "pony", "wolf"}, {"mom", "mother", "dad"}, {"big", "large", "small"},
        {"happy", "glad", "sad"}, {"car", "truck", "tree"}, {"house", "home", "school"},
        {"bird", "duck", "frog"}, {"rabbit", "bunny", "fox"}, {"ocean", "sea", "forest"},
    };
    int nt = (int)(sizeof(trip) / sizeof(trip[0]));
    for (int i = 0; i < nt; i++) {
        int a = lookup(trip[i][0]), b = lookup(trip[i][1]), c = lookup(trip[i][2]);
        if (a < 0 || b < 0 || c < 0) continue;
        int o1 = ov(m->codes[a], m->codes[b], mw), o2 = ov(m->codes[a], m->codes[c], mw);
        d.n_trip++; d.trip_wins += (o1 > o2);
        if (outf) fprintf(outf, "    %s/%s=%d %s %s/%s=%d\n", trip[i][0], trip[i][1], o1,
                          o1 > o2 ? ">" : (o1 == o2 ? "=" : "<"), trip[i][0], trip[i][2], o2);
    }
    return d;
}

static uint64_t fnv_codes(const CB *m) {
    uint64_t h = 14695981039346656037ULL;
    size_t row_b = (size_t)m->mw * sizeof(uint64_t);
    for (int v = 0; v < V; v++) {
        const uint8_t *b = (const uint8_t *)m->codes[v];
        for (size_t i = 0; i < row_b; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    }
    return h;
}

int main(int argc, char **argv) {
    const char *data = "data/train_words.u16", *dd = "data", *save = NULL, *arm = "cb", *json = NULL, *evalonly = NULL;
    size_t max_train = 0;
    uint64_t seed = 1;
    CB *m = (CB *)xalloc(sizeof(CB));
    m->M = 512; m->K = 32;
    m->weight = 0; m->asym = 0; m->reflective = 1; m->win = 4;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--data") && i + 1 < argc) data = argv[++i];
        else if (!strcmp(argv[i], "--eval-dir") && i + 1 < argc) dd = argv[++i];
        else if (!strcmp(argv[i], "--max-train") && i + 1 < argc) max_train = (size_t)strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--M") && i + 1 < argc) m->M = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--K") && i + 1 < argc) m->K = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--weight") && i + 1 < argc) m->weight = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--asym") && i + 1 < argc) m->asym = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reflective") && i + 1 < argc) m->reflective = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--win") && i + 1 < argc) m->win = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--save") && i + 1 < argc) save = argv[++i];
        else if (!strcmp(argv[i], "--arm") && i + 1 < argc) arm = argv[++i];
        else if (!strcmp(argv[i], "--json") && i + 1 < argc) json = argv[++i];
        else if (!strcmp(argv[i], "--eval-only") && i + 1 < argc) evalonly = argv[++i];
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 1; }
    }
    if ((m->M != 512 && m->M != 1024) || m->K < 8 || m->K > MAX_K || (m->K & 3) != 0) {
        fprintf(stderr, "bad M=%d K=%d (M in {512,1024}, K in 8..64 mult of 4)\n", m->M, m->K);
        return 1;
    }
    m->mw = m->M >> 6; m->half = m->M >> 1; m->quart = m->M >> 2;
    m->rinz = (m->M == 1024) ? 32 : 16;

    {
        char p[512];
        snprintf(p, sizeof(p), "%s/vocab.txt", dd);
        FILE *f = fopen(p, "r");
        if (!f) { fprintf(stderr, "no vocab\n"); return 1; }
        char line[256]; int i = 0;
        while (i < V && fgets(line, sizeof(line), f)) {
            line[strcspn(line, "\r\n")] = 0;
            snprintf(g_vocab[i], sizeof(g_vocab[i]), "%.23s", line); i++;
        }
        fclose(f);
    }
    uint64_t t0 = now_ns(), train_ms = 0;
    size_t n = 0;
    if (evalonly) {
        if (load_cb(evalonly, m) != 0) { fprintf(stderr, "bad codebook %s\n", evalonly); return 1; }
    } else {
        uint16_t *toks = load_u16(data, max_train, &n);
        uint64_t st = seed ^ 0x51A851A89E3779B9ULL;
        for (int v = 0; v < V; v++) {
            gen_ri(&st, &m->ri_l1[v], m->half, m->rinz);
            gen_ri(&st, &m->ri_r1[v], m->half, m->rinz);
            gen_ri(&st, &m->ri_bag[v], m->half, m->rinz);
            uint64_t wst = (uint64_t)v * 0xBF58476D1CE4E5B9ULL ^ seed ^ 0x123456789ABCDEF0ULL;
            int64_t tmp[MAX_M];
            for (int j = 0; j < m->M; j++) tmp[j] = (int64_t)(splitmix64_next(&wst) & 0x7FFFU);
            scores_to_code(tmp, m->M, m->K, 0, m->codes[v]);
        }
        uint64_t st2 = seed ^ 0xA5A5F00DCAFEBEEFULL;
        for (int v = 0; v < V; v++) gen_ri(&st2, &m->ri_bagr[v], m->half, m->rinz);
        for (int k = 0; k < N_MAT; k++) m->cnt[k] = (uint32_t *)xalloc((size_t)V * V * sizeof(uint32_t));
        count_stream(m, toks, n);
        uint64_t t1 = now_ns();
        int64_t *acc = (int64_t *)xalloc((size_t)V * (size_t)m->M * sizeof(int64_t));
        int64_t *wsum = (int64_t *)xalloc((size_t)V * 2 * sizeof(int64_t));
        pass1(m, acc, wsum);
        center(m, acc);
        for (int w = 2; w < V; w++) if (m->obs[w]) scores_to_code(acc + (size_t)w * (size_t)m->M, m->M, m->K, m->asym, m->codes[w]);
        if (m->reflective) pass2_reflective(m, acc);
        train_ms = (now_ns() - t0) / 1000000ULL;
        fprintf(stderr, "[%s] M=%d K=%d tokens=%zu count_ms=%llu total_ms=%llu\n", arm, m->M, m->K, n,
                (unsigned long long)((t1 - t0) / 1000000ULL), (unsigned long long)train_ms);
        for (int k = 0; k < N_MAT; k++) free(m->cnt[k]);
        free(acc); free(wsum); free(toks);
        if (save && save_cb(save, m) != 0) { fprintf(stderr, "save failed\n"); return 1; }
    }
    uint64_t h = fnv_codes(m);
    fprintf(stderr, "[%s] codebook hash=0x%016llx\n", arm, (unsigned long long)h);
    Diag d = diagnose(m, dd, stderr);
    fprintf(stderr, "[%s] syn AUROC=%lld.%04lld strict=%lld/1000 (%d anchors) | syn_ov=%lld.%02lld rnd_ov=%lld.%02lld | B->A 1-NN=%lld/1000 centroid=%lld/1000 (%d B words) | triples %d/%d\n",
            arm, (long long)(d.auroc_x10000 / 10000), (long long)(d.auroc_x10000 % 10000),
            (long long)d.strict_x1000, d.n_strict_anchor,
            (long long)(d.syn_ov_x100 / 100), (long long)(d.syn_ov_x100 % 100),
            (long long)(d.rnd_ov_x100 / 100), (long long)(d.rnd_ov_x100 % 100),
            (long long)d.nn_x1000, (long long)d.cent_x1000, d.n_b, d.trip_wins, d.n_trip);
    if (json) {
        FILE *f = fopen(json, "w");
        if (f) {
            fprintf(f, "{\n  \"arm\": \"%s\",\n  \"M\": %d,\n  \"K\": %d,\n  \"data\": \"%s\",\n  \"tokens\": %zu,\n  \"weight\": %d,\n  \"asym\": %d,\n"
                       "  \"reflective\": %d,\n  \"win\": %d,\n  \"train_ms\": %llu,\n  \"codebook_hash\": \"0x%016llx\",\n"
                       "  \"syn_auroc_x10000\": %lld,\n  \"syn_strict_x1000\": %lld,\n  \"syn_ov_x100\": %lld,\n  \"rnd_ov_x100\": %lld,\n"
                       "  \"b2a_1nn_x1000\": %lld,\n  \"b2a_centroid_x1000\": %lld,\n  \"triple_wins\": %d,\n  \"triples\": %d,\n  \"eval_only\": %s\n}\n",
                    arm, m->M, m->K, evalonly ? evalonly : data, n, m->weight, m->asym, m->reflective, m->win,
                    (unsigned long long)train_ms, (unsigned long long)h, (long long)d.auroc_x10000,
                    (long long)d.strict_x1000, (long long)d.syn_ov_x100, (long long)d.rnd_ov_x100,
                    (long long)d.nn_x1000, (long long)d.cent_x1000, d.trip_wins, d.n_trip, evalonly ? "true" : "false");
            fclose(f);
        }
    }
    free(m);
    return 0;
}
