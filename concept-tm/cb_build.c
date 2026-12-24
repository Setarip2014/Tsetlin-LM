/*
 * cb_build.c — Codebook-Resolution Upgrade for the 32-of-512 Concept Bitboards
 *              (0 FP, 0 backprop, 0 Adam; integer-only count matrices + SimHash)
 *
 * Builds CB51-format codebooks (V=8192, M=512, 16+16 split, drop-in for every consumer)
 * from explicit integer co-occurrence count matrices instead of the streaming RI
 * accumulators of concept_tm.c, which makes three weighting families possible:
 *
 *   --weight 0 : linear count x rank weight   (exactly reproduces concept_tm --mode simhash)
 *   --weight 1 : sublinear TF damping          (1 + ilog2(count)) x rank weight
 *   --weight 2 : PPMI (Q8 integer log2, context-distribution smoothing c^(3/4) via isqrt)
 *   --weight 3 : PPMI x sublinear count        (damps rare-pair PPMI noise)
 *
 *   --asym 0   : original layout: [0..255] left-1 + right-1 superposed, [256..511] symmetric bag
 *   --asym 1   : directional bands: [0..127] left-1, [128..255] right-1,
 *                [256..383] left bag, [384..511] right bag (8 bits per quarter, still 16+16)
 *
 *   --reflective 1 : 2-hop reflective pass (Pass-2 accumulates neighbours' Pass-1 bits)
 *
 * Built-in integer diagnostics on concept-tm/data:
 *   syn_pairs AUROC + strict 1-of-5 wins, Set-B -> Set-A 1-NN category accuracy,
 *   centroid 1-of-8 accuracy, and synonym-vs-sibling triples (cat/kitten vs cat/squirrel ...).
 *
 * Compile: gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native cb_build.c -o cb_build
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define V        8192
#define M        512
#define MW       8
#define HALF     256
#define QUART    128
#define K_HALF   16
#define RI_NZ    16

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

/* floor(256 * log2(x)) for x >= 1, by repeated squaring of the Q30 mantissa (pure integer) */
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

/* ---------- top-k code selection (identical semantics to concept_tm.c) ---------- */

static inline void bset(uint64_t *b, int i) { b[i >> 6] |= 1ULL << (i & 63); }
static inline int bget(const uint64_t *b, int i) { return (int)((b[i >> 6] >> (i & 63)) & 1ULL); }

static void topk_seg(const int64_t *s, int off, int len, int k, uint64_t *bits) {
    int64_t tv[32]; int ti[32];
    for (int r = 0; r < k; r++) { tv[r] = -(int64_t)0x7FFFFFFFFFFFFFFF; ti[r] = -1; }
    int64_t mv = tv[0]; int mp = 0;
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

static void scores_to_code(const int64_t *s, int asym, uint64_t *bits) {
    memset(bits, 0, MW * sizeof(uint64_t));
    if (asym) {
        for (int q = 0; q < 4; q++) topk_seg(s, q * QUART, QUART, K_HALF / 2, bits);
    } else {
        topk_seg(s, 0, HALF, K_HALF, bits);
        topk_seg(s, HALF, HALF, K_HALF, bits);
    }
}

static inline int ov(const uint64_t *a, const uint64_t *b) {
    int s = 0;
    for (int w = 0; w < MW; w++) s += __builtin_popcountll(a[w] & b[w]);
    return s;
}

/* ---------- random index vectors (same generator/seed flow as concept_tm.c simhash_init) ---------- */

typedef struct { uint8_t idx[RI_NZ]; int8_t sgn[RI_NZ]; } RI;

static void gen_ri(uint64_t *st, RI *r) {
    uint8_t used[HALF];
    memset(used, 0, sizeof(used));
    for (int k = 0; k < RI_NZ; k++) {
        uint8_t p = (uint8_t)(splitmix64_next(st) & (HALF - 1));
        while (used[p]) p = (uint8_t)((p + 1U) & (HALF - 1));
        used[p] = 1U;
        r->idx[k] = p;
        r->sgn[k] = (splitmix64_next(st) & 1ULL) ? (int8_t)1 : (int8_t)-1;
    }
}

/* ---------- model ---------- */

enum { MAT_L1 = 0, MAT_R1 = 1, MAT_BL = 2, MAT_BR = 3, N_MAT = 4 };

typedef struct {
    int weight, asym, reflective, win;
    uint32_t *cnt[N_MAT];          /* [V*V] pair counts */
    uint64_t row[N_MAT][V], col[N_MAT][V], tot[N_MAT];
    uint64_t colpow_sum[N_MAT];    /* sum_c c^(3/4) */
    uint32_t colpow[N_MAT][V];
    uint32_t obs[V];
    RI ri_l1[V], ri_r1[V], ri_bag[V], ri_bagr[V];
    uint64_t codes[V][MW];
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
            uint64_t p = s2 * isqrt64(s2);              /* c^(1/2) * c^(1/4) = c^(3/4) */
            m->colpow[k][c] = (uint32_t)p;
            m->colpow_sum[k] += p;
        }
    }
}

/* Integer weight of pair count C=(w,c) in matrix k for the selected family. */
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

/* Dimension mapping for each matrix in each layout */
static inline int band_off(int asym, int k) {
    if (!asym) return (k == MAT_L1 || k == MAT_R1) ? 0 : HALF;
    return k * QUART;
}

static void pass1(CB *m, int64_t *acc, int64_t *wsum) {
    memset(acc, 0, (size_t)V * M * sizeof(int64_t));
    memset(wsum, 0, (size_t)V * 2 * sizeof(int64_t));
    for (uint32_t w = 2; w < V; w++) {
        int64_t *a = acc + (size_t)w * M;
        for (int k = 0; k < N_MAT; k++) {
            const uint32_t *r = m->cnt[k] + (size_t)w * V;
            int off = band_off(m->asym, k);
            int mask = m->asym ? (QUART - 1) : (HALF - 1);
            for (uint32_t c = 2; c < V; c++) {
                int64_t wt = pair_weight(m, k, w, c, r[c]);
                if (!wt) continue;
                const RI *ri = (k == MAT_L1) ? &m->ri_l1[c] : (k == MAT_R1) ? &m->ri_r1[c]
                             : (k == MAT_BR && m->asym) ? &m->ri_bagr[c] : &m->ri_bag[c];
                for (int z = 0; z < RI_NZ; z++) a[off + (ri->idx[z] & mask)] += wt * ri->sgn[z];
            }
        }
        wsum[w * 2] = (int64_t)m->obs[w];
    }
}

/* Zero-mean centering in exactly the concept_tm style: a[j] - obs[w] * glob[j] / sum(obs) */
static void center(const CB *m, int64_t *acc) {
    static int64_t glob[M];
    memset(glob, 0, sizeof(glob));
    int64_t g = 0;
    for (int w = 2; w < V; w++) {
        if (!m->obs[w]) continue;
        g += m->obs[w];
        for (int j = 0; j < M; j++) glob[j] += acc[(size_t)w * M + j];
    }
    if (g <= 0) g = 1;
    for (int w = 2; w < V; w++) {
        if (!m->obs[w]) continue;
        for (int j = 0; j < M; j++) acc[(size_t)w * M + j] -= (glob[j] * (int64_t)m->obs[w]) / g;
    }
}

static void pass2_reflective(CB *m, const int64_t *acc1c) {
    int64_t *acc2 = (int64_t *)xalloc((size_t)V * M * sizeof(int64_t));
    static uint16_t zi[V][32];
    static uint8_t zn[V];
    for (int v = 0; v < V; v++) {
        int k = 0;
        for (int j = 0; j < M && k < 32; j++) if (bget(m->codes[v], j)) zi[v][k++] = (uint16_t)j;
        zn[v] = (uint8_t)k;
    }
    for (uint32_t w = 2; w < V; w++) {
        if (!m->obs[w]) continue;
        int64_t *a = acc2 + (size_t)w * M;
        for (int k = 0; k < N_MAT; k++) {
            const uint32_t *r = m->cnt[k] + (size_t)w * V;
            for (uint32_t c = 2; c < V; c++) {
                int64_t wt = pair_weight(m, k, w, c, r[c]);
                if (!wt) continue;
                for (int z = 0; z < zn[c]; z++) {
                    int j = zi[c][z];
                    if (!m->asym) {
                        if (k == MAT_L1) { if (j < HALF) a[(j + 37) & (HALF - 1)] += wt; }
                        else if (k == MAT_R1) { if (j < HALF) a[(j + 131) & (HALF - 1)] += wt; }
                        else { if (j >= HALF) a[j] += wt; }
                    } else {
                        if (k == MAT_L1) { if (j < HALF) a[(j + 37) & (QUART - 1)] += wt; }
                        else if (k == MAT_R1) { if (j < HALF) a[QUART + ((j + 131) & (QUART - 1))] += wt; }
                        else if (k == MAT_BL) { if (j >= HALF) a[2 * QUART + (j & (QUART - 1))] += wt; }
                        else { if (j >= HALF) a[3 * QUART + ((j + 61) & (QUART - 1))] += wt; }
                    }
                }
            }
        }
    }
    center(m, acc2);
    for (uint32_t w = 2; w < V; w++) {
        if (!m->obs[w]) continue;
        const int64_t *c1 = acc1c + (size_t)w * M;
        const int64_t *c2 = acc2 + (size_t)w * M;
        int64_t mx1 = 1, mx2 = 1;
        for (int j = 0; j < M; j++) {
            int64_t x1 = c1[j] < 0 ? -c1[j] : c1[j];
            int64_t x2 = c2[j] < 0 ? -c2[j] : c2[j];
            if (x1 > mx1) mx1 = x1;
            if (x2 > mx2) mx2 = x2;
        }
        int64_t fused[M];
        for (int j = 0; j < M; j++) {
            int64_t n1 = (c1[j] * 1024LL) / mx1, n2 = (c2[j] * 1024LL) / mx2;
            fused[j] = (j < HALF) ? (n1 * 3 + n2 * 2) : (n1 * 2 + n2 * 3);
        }
        scores_to_code(fused, m->asym, m->codes[w]);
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

static int save_cb(const char *p, uint64_t codes[V][MW]) {
    FILE *f = fopen(p, "wb");
    if (!f) return -1;
    uint32_t h[3] = { 0x43423531U, V, M };
    fwrite(h, 4, 3, f);
    fwrite(codes, 8, (size_t)V * MW, f);
    fclose(f);
    return 0;
}

static int load_cb(const char *p, uint64_t codes[V][MW]) {
    FILE *f = fopen(p, "rb");
    if (!f) return -1;
    uint32_t h[3];
    if (fread(h, 4, 3, f) != 3 || h[0] != 0x43423531U || h[1] != V || h[2] != M) { fclose(f); return -1; }
    size_t r = fread(codes, 8, (size_t)V * MW, f);
    fclose(f);
    return r == (size_t)V * MW ? 0 : -1;
}

/* ---------- integer diagnostics ---------- */

static char g_vocab[V][24];
static int lookup(const char *w) {
    for (int i = 0; i < V; i++) if (!strcmp(g_vocab[i], w)) return i;
    return -1;
}

typedef struct {
    int64_t auroc_x10000, strict_x1000, nn_x1000, cent_x1000;
    int n_trip, trip_wins;
    int n_pos, n_strict_anchor, n_b;
} Diag;

static Diag diagnose(uint64_t codes[V][MW], const char *dd, FILE *outf) {
    Diag d; memset(&d, 0, sizeof(d));
    char p[512];
    /* syn_pairs: label idA idB wA wB dom; positives followed by their 4 negatives */
    snprintf(p, sizeof(p), "%s/syn_pairs.txt", dd);
    FILE *f = fopen(p, "r");
    static int lab[4096], ia[4096], ib[4096];
    int n = 0;
    if (f) {
        char wa[64], wb[64], dm[8];
        while (n < 4096 && fscanf(f, "%d %d %d %63s %63s %7s", &lab[n], &ia[n], &ib[n], wa, wb, dm) == 6) n++;
        fclose(f);
    }
    int64_t wins2 = 0, np = 0, nn = 0;
    for (int i = 0; i < n; i++) if (lab[i]) np++; else nn++;
    for (int i = 0; i < n; i++) {
        if (!lab[i]) continue;
        int po = ov(codes[ia[i]], codes[ib[i]]);
        for (int j = 0; j < n; j++) {
            if (lab[j]) continue;
            int no = ov(codes[ia[j]], codes[ib[j]]);
            wins2 += (po > no) ? 2 : (po == no) ? 1 : 0;
        }
    }
    d.auroc_x10000 = (np && nn) ? wins2 * 10000LL / (2LL * np * nn) : 0;
    /* strict: positive beats all negatives sharing its anchor */
    int strict = 0, anchors = 0;
    for (int i = 0; i < n; i++) {
        if (!lab[i]) continue;
        int po = ov(codes[ia[i]], codes[ib[i]]), ok = 1, any = 0;
        for (int j = 0; j < n; j++) {
            if (lab[j] || ia[j] != ia[i]) continue;
            any = 1;
            if (ov(codes[ia[j]], codes[ib[j]]) >= po) ok = 0;
        }
        if (any) { anchors++; strict += ok; }
    }
    d.n_pos = (int)np; d.n_strict_anchor = anchors;
    d.strict_x1000 = anchors ? strict * 1000LL / anchors : 0;

    /* transfer cats: id name A,A,.. B,B,.. ; Set-B word -> nearest Set-A word category (1-NN) */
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
            int o = ov(codes[b_id[i]], codes[a_id[j]]);
            if (o > best) { best = o; ties = 1; hit = (a_cat[j] == b_cat[i]); }
            else if (o == best) { ties++; hit += (a_cat[j] == b_cat[i]); }
        }
        nn_credit += ties ? (1000LL * hit) / ties : 0;
        /* centroid: mean overlap per category, compare by cross-multiplication */
        int64_t bs = -1, bc = 1; int bcat = -1;
        for (int c = 0; c < 16; c++) {
            int64_t s = 0, cn = 0;
            for (int j = 0; j < na; j++) if (a_cat[j] == c) { s += ov(codes[b_id[i]], codes[a_id[j]]); cn++; }
            if (!cn) continue;
            if (bcat < 0 || s * bc > bs * cn) { bs = s; bc = cn; bcat = c; }
        }
        cent_ok += (bcat == b_cat[i]);
    }
    d.n_b = nb;
    d.nn_x1000 = nb ? nn_credit / nb : 0;
    d.cent_x1000 = nb ? cent_ok * 1000LL / nb : 0;

    /* synonym/hyponym vs sibling triples */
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
        int o1 = ov(codes[a], codes[b]), o2 = ov(codes[a], codes[c]);
        d.n_trip++; d.trip_wins += (o1 > o2);
        if (outf) fprintf(outf, "    %s/%s=%d %s %s/%s=%d\n", trip[i][0], trip[i][1], o1,
                          o1 > o2 ? ">" : (o1 == o2 ? "=" : "<"), trip[i][0], trip[i][2], o2);
    }
    return d;
}

static uint64_t fnv(const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

int main(int argc, char **argv) {
    const char *data = "data/train_words.u16", *dd = "data", *save = NULL, *arm = "cb", *json = NULL, *evalonly = NULL;
    size_t max_train = 0;
    uint64_t seed = 1;
    CB *m = (CB *)xalloc(sizeof(CB));
    m->weight = 0; m->asym = 0; m->reflective = 1; m->win = 4;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--data") && i + 1 < argc) data = argv[++i];
        else if (!strcmp(argv[i], "--eval-dir") && i + 1 < argc) dd = argv[++i];
        else if (!strcmp(argv[i], "--max-train") && i + 1 < argc) max_train = (size_t)strtoull(argv[++i], NULL, 10);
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
        if (load_cb(evalonly, m->codes) != 0) { fprintf(stderr, "bad codebook %s\n", evalonly); return 1; }
    } else {
        uint16_t *toks = load_u16(data, max_train, &n);
        uint64_t st = seed ^ 0x51A851A89E3779B9ULL;
        for (int v = 0; v < V; v++) {
            gen_ri(&st, &m->ri_l1[v]); gen_ri(&st, &m->ri_r1[v]); gen_ri(&st, &m->ri_bag[v]);
            uint64_t wst = (uint64_t)v * 0xBF58476D1CE4E5B9ULL ^ seed ^ 0x123456789ABCDEF0ULL;
            int64_t tmp[M];
            for (int j = 0; j < M; j++) tmp[j] = (int64_t)(splitmix64_next(&wst) & 0x7FFFU);
            scores_to_code(tmp, 0, m->codes[v]);
        }
        uint64_t st2 = seed ^ 0xA5A5F00DCAFEBEEFULL;
        for (int v = 0; v < V; v++) gen_ri(&st2, &m->ri_bagr[v]);
        for (int k = 0; k < N_MAT; k++) m->cnt[k] = (uint32_t *)xalloc((size_t)V * V * sizeof(uint32_t));
        count_stream(m, toks, n);
        uint64_t t1 = now_ns();
        int64_t *acc = (int64_t *)xalloc((size_t)V * M * sizeof(int64_t));
        int64_t *wsum = (int64_t *)xalloc((size_t)V * 2 * sizeof(int64_t));
        pass1(m, acc, wsum);
        center(m, acc);
        for (int w = 2; w < V; w++) if (m->obs[w]) scores_to_code(acc + (size_t)w * M, m->asym, m->codes[w]);
        if (m->reflective) pass2_reflective(m, acc);
        train_ms = (now_ns() - t0) / 1000000ULL;
        fprintf(stderr, "[%s] tokens=%zu count_ms=%llu total_ms=%llu\n", arm, n,
                (unsigned long long)((t1 - t0) / 1000000ULL), (unsigned long long)train_ms);
        for (int k = 0; k < N_MAT; k++) free(m->cnt[k]);
        free(acc); free(wsum); free(toks);
        if (save && save_cb(save, m->codes) != 0) { fprintf(stderr, "save failed\n"); return 1; }
    }
    uint64_t h = fnv(m->codes, sizeof(m->codes));
    fprintf(stderr, "[%s] codebook hash=0x%016llx\n", arm, (unsigned long long)h);
    Diag d = diagnose(m->codes, dd, stderr);
    fprintf(stderr, "[%s] syn AUROC=%lld.%04lld strict=%lld/1000 (%d anchors) | B->A 1-NN=%lld/1000 centroid=%lld/1000 (%d B words) | triples %d/%d\n",
            arm, (long long)(d.auroc_x10000 / 10000), (long long)(d.auroc_x10000 % 10000),
            (long long)d.strict_x1000, d.n_strict_anchor, (long long)d.nn_x1000, (long long)d.cent_x1000, d.n_b,
            d.trip_wins, d.n_trip);
    if (json) {
        FILE *f = fopen(json, "w");
        if (f) {
            fprintf(f, "{\n  \"arm\": \"%s\",\n  \"data\": \"%s\",\n  \"tokens\": %zu,\n  \"weight\": %d,\n  \"asym\": %d,\n"
                       "  \"reflective\": %d,\n  \"win\": %d,\n  \"train_ms\": %llu,\n  \"codebook_hash\": \"0x%016llx\",\n"
                       "  \"syn_auroc_x10000\": %lld,\n  \"syn_strict_x1000\": %lld,\n  \"b2a_1nn_x1000\": %lld,\n"
                       "  \"b2a_centroid_x1000\": %lld,\n  \"triple_wins\": %d,\n  \"triples\": %d,\n  \"eval_only\": %s\n}\n",
                    arm, evalonly ? evalonly : data, n, m->weight, m->asym, m->reflective, m->win,
                    (unsigned long long)train_ms, (unsigned long long)h, (long long)d.auroc_x10000,
                    (long long)d.strict_x1000, (long long)d.nn_x1000, (long long)d.cent_x1000,
                    d.trip_wins, d.n_trip, evalonly ? "true" : "false");
            fclose(f);
        }
    }
    free(m);
    return 0;
}
