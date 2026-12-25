/*
 * unified_tm.c — Unified Autoregressive Concept-KV Tsetlin Language Model v2
 *                (0 FP, 0 backprop, 0 Adam, 0 BPTT; bit-exact deterministic)
 *
 * Self-contained pure-integer C99 architecture (< 14.49 MiB, size-matched below the
 * 14.49 MiB FP32 Causal Transformer opponent) welding three verified organs with four
 * surgical upgrades over v1:
 *
 *   1. M=1024, K=64 (128 B = 2 cache lines) Concept Codebooks (auto-detects M=512 or M=1024):
 *        doubles POPCNT SNR margin (+11.34 bits) while preserving PPMI x TF specificity.
 *   2. Organ 1 — Multi-Scale Medium-Range Concept State (filling the t-5..t-64 hole):
 *        O(1) incremental integer bit-histograms over t-4..t-32 (z_med, local discourse/syntax)
 *        and t-33..t-128 (z_doc, paragraph topic/register), feeding concept-tree priors
 *        (MedW, DocW), dense clause planes (PL_MED, PL_DOC), unsupervised register bucketing
 *        (8 balanced concept medoids from z_doc), and content-word skip-bigrams in NC.
 *   3. Organ 2 — Schema-Free Directional KV Attention + Non-Extractive Synthesis (Wall 3):
 *        strictly causal content ring (W=512..2048) with soft density-normalized directional
 *        keys, query-self anti-echo and window-repetition suppression, 2-tick POPCNT chaining
 *        with Inhibition of Return, per-opener Bayesian copy gating (Qhit > Qmiss turns copy ON
 *        for extractive openers and OFF for non-extractive openers), and a dedicated Occam-capped
 *        (max_inc <= 2) Pure-Tsetlin Concept-Clause Synthesis Pool (USynPool + un-polluted Ws)
 *        mapping retrieved raw z_mem0 bits directly to output tree splits.
 *   4. Organ 3 — Dual-Key MoE Tsetlin Generator + log2(W)-Calibrated 3-Scale Cache +
 *        Register-Bucketed Consolidated Continual Learning:
 *        3 cache windows (short=16, med=64, long=W normalized by 512/W + exact presence bits),
 *        space-saving 4-gram + content-skip PAQ mixer, and 8-register concept-medoid bucketing
 *        with full maturity consolidation across bias, NFw/NFb, CW, G, MedW/DocW, NC, clauses,
 *        and KV query heads (0 task IDs, 0 replay).
 *
 * Compile: gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native unified_tm.c -o unified_tm
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define VOCAB_SIZE   8192
#define U_DEPTH      13
#define U_NODES      (VOCAB_SIZE - 1)
#define U_MAX_M      1024
#define U_MAX_MW     16
#define U_MAX_K      64
#define U_NSIG_MAXD  10
#define U_NSIG_NODES ((1 << (U_NSIG_MAXD + 1)) - 1)   /* 2047 nodes (depths 0..10) */
#define U_PLANES     10
#define U_PLANE_W    512
#define U_SLOTS      16
#define U_MAXB       256
#define U_MAXC       512
#define U_MAXW       4096
#define U_KVWIN      4
#define U_QWIN       8
#define U_STOP       24
#define U_HEADS      4
#define U_LVLS       16
#define U_TA_MAX     31
#define U_TA_MIN     (-32)
#define U_LOGIT_MAX  1023
#define U_FRAC       4
#define U_FMAX       (U_LOGIT_MAX << U_FRAC)
#define U_OR_GROUP   11

/* Multi-scale medium-range concept windows (strictly causal t-1..t-32 and t-33..t-128) */
#define U_MED_LO     1
#define U_MED_HI     32
#define U_DOC_HI     128
#define U_HIST_CAP   256
#define U_REGS       8
#define U_DOC_MINW   128

/* Wall-3 learned query engine (256 tagged buckets x 2 clauses x 2 ticks = 1024 clauses) */
#define U_QB         256
#define U_QC         2
#define U_QLIT       8
#define U_QTICKS     2
#define U_QMAXINC    4
#define U_QTA_MAX    63
#define U_QTA_MIN    (-64)

/* Dedicated Occam-capped Concept-Clause Synthesis Pool (256 private buckets x 32 clauses, max_inc <= 2) */
#define U_SYN_B      256
#define U_SYN_C      32
#define U_SYN_LITS   8
#define U_SYN_CAP    2
#define U_WS_LOG     18   /* 262,144 tagged uint16_t cells = 512 KiB collision-proof synthesis weights */

/* Space-saving NC n-gram + uncrowded 2-slot NC_SKIP */
#define U_NG_SLOTS   7    /* 0..3: 1..4-gram, 4: (l1), 5: (l2,l0), 6: (pc,l0) */

enum {
    PL_LAG0 = 0, PL_LAG1, PL_LAG2, PL_LAG3,
    PL_MED, PL_DOC, PL_MEML, PL_MEMQ0, PL_MEMQ1, PL_META
};
enum { HD_L = 0, HD_V = 1, HD_Q0 = 2, HD_Q1 = 3 };

/* ---------- timing, RNG, allocation, bitops (strictly 0 FP) ---------- */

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

static inline uint64_t xorshift64star(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static void *alloc_aligned_zero(size_t align, size_t n) {
    size_t sz = ((n + align - 1) / align) * align;
    if (!sz) sz = align;
    void *p = NULL;
    if (posix_memalign(&p, align, sz) != 0 || !p) { fprintf(stderr, "OOM %zu\n", sz); exit(1); }
    memset(p, 0, sz);
    return p;
}

static uint64_t fnv1a(uint64_t h, const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

static inline int u_pop(int mw, const uint64_t *a) {
    int s = 0;
    for (int w = 0; w < mw; w++) s += __builtin_popcountll(a[w]);
    return s;
}

static inline int u_pop_and(int mw, const uint64_t *a, const uint64_t *b) {
    if (mw == 16) {
        return __builtin_popcountll(a[0] & b[0]) + __builtin_popcountll(a[1] & b[1]) +
               __builtin_popcountll(a[2] & b[2]) + __builtin_popcountll(a[3] & b[3]) +
               __builtin_popcountll(a[4] & b[4]) + __builtin_popcountll(a[5] & b[5]) +
               __builtin_popcountll(a[6] & b[6]) + __builtin_popcountll(a[7] & b[7]) +
               __builtin_popcountll(a[8] & b[8]) + __builtin_popcountll(a[9] & b[9]) +
               __builtin_popcountll(a[10] & b[10]) + __builtin_popcountll(a[11] & b[11]) +
               __builtin_popcountll(a[12] & b[12]) + __builtin_popcountll(a[13] & b[13]) +
               __builtin_popcountll(a[14] & b[14]) + __builtin_popcountll(a[15] & b[15]);
    }
    return __builtin_popcountll(a[0] & b[0]) + __builtin_popcountll(a[1] & b[1]) +
           __builtin_popcountll(a[2] & b[2]) + __builtin_popcountll(a[3] & b[3]) +
           __builtin_popcountll(a[4] & b[4]) + __builtin_popcountll(a[5] & b[5]) +
           __builtin_popcountll(a[6] & b[6]) + __builtin_popcountll(a[7] & b[7]);
}

/* ---------- integer LUTs (strictly 0 FP) ---------- */

static int32_t  U_SIG[2 * (U_LOGIT_MAX + 1)];   /* Q6 base-2 odds -> P(bit=1) in Q12 */
static uint32_t U_CE[4097];                     /* -lg2(p/4096) in Q16 */
static uint8_t  U_WLEN[VOCAB_SIZE];             /* vocab word length + 1 (bytes) */
static uint8_t  U_IDF[VOCAB_SIZE];              /* integer corpus rarity rank in [0..20] */
static int16_t  U_CLO[32][32];                  /* Q6 lg2((2*n1+1)/(2*n0+1)) count odds */

static uint64_t u_isqrt(uint64_t x) {
    uint64_t r = 0, bit = 1ULL << 62;
    while (bit > x) bit >>= 2;
    while (bit) {
        if (x >= r + bit) { x -= r + bit; r = (r >> 1) + bit; } else r >>= 1;
        bit >>= 2;
    }
    return r;
}

static uint32_t u_lg2_q16(uint64_t x) {
    int e = 63 - __builtin_clzll(x);
    uint64_t m = (e >= 30) ? (x >> (e - 30)) : (x << (30 - e));
    uint32_t frac = 0;
    for (int b = 15; b >= 0; b--) {
        m = (m * m) >> 30;
        if (m >= (2ULL << 30)) { m >>= 1; frac |= 1U << b; }
    }
    return ((uint32_t)e << 16) + frac;
}

static void u_init_luts(void) {
    uint64_t r[6];
    uint64_t prev = 2ULL << 30;
    for (int k = 0; k < 6; k++) { r[k] = u_isqrt(prev << 30); prev = r[k]; }
    uint64_t p2[64];
    for (int f = 0; f < 64; f++) {
        uint64_t v = 1ULL << 30;
        for (int k = 0; k < 6; k++) if ((f >> (5 - k)) & 1) v = (v * r[k]) >> 30;
        p2[f] = v;
    }
    for (int x = 0; x <= U_LOGIT_MAX; x++) {
        uint64_t e = ((1ULL << 60) / p2[x & 63]) >> (x >> 6);
        uint64_t p = ((uint64_t)4096 << 30) / ((1ULL << 30) + e);
        if (p < 1) p = 1;
        if (p > 4095) p = 4095;
        U_SIG[U_LOGIT_MAX + 1 + x] = (int32_t)p;
        int32_t pn = 4096 - (int32_t)p;
        if (pn < 1) pn = 1;
        if (x > 0) U_SIG[U_LOGIT_MAX + 1 - x] = pn;
    }
    U_SIG[0] = U_SIG[1];
    U_CE[0] = 12U << 16;
    for (int p = 1; p <= 4096; p++) U_CE[p] = (12U << 16) - u_lg2_q16((uint64_t)p);
    for (int a = 0; a < 32; a++)
        for (int b = 0; b < 32; b++)
            U_CLO[a][b] = (int16_t)(((int32_t)u_lg2_q16((uint64_t)(2 * b + 1)) -
                                     (int32_t)u_lg2_q16((uint64_t)(2 * a + 1))) / 1024);
}

static inline int u_sig(int32_t logit) {
    if (logit > U_LOGIT_MAX) logit = U_LOGIT_MAX;
    if (logit < -U_LOGIT_MAX) logit = -U_LOGIT_MAX;
    return U_SIG[logit + U_LOGIT_MAX + 1];
}

static inline uint64_t u_mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline int u_clamp(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

static inline void u_rotL(int mw, const uint64_t *src, uint64_t *dst, int shift) {
    int ws = (shift >> 6) & (mw - 1);
    int bs = shift & 63;
    for (int w = 0; w < mw; w++) {
        int s1 = (w - ws) & (mw - 1);
        int s2 = (w - ws - 1) & (mw - 1);
        dst[w] = bs ? ((src[s1] << bs) | (src[s2] >> (64 - bs))) : src[s1];
    }
}

static void u_topk_split(int M, int K, const int32_t *sc, uint64_t *out) {
    int mw = M >> 6, half = M >> 1, kh = K >> 1;
    memset(out, 0, (size_t)mw * sizeof(uint64_t));
    for (int h = 0; h < 2; h++) {
        int off = h * half;
        int32_t tv[U_MAX_K];
        int ti[U_MAX_K];
        int32_t mv = -(int32_t)0x3FFFFFFF;
        for (int r = 0; r < kh; r++) { tv[r] = mv; ti[r] = -1; }
        int mp = 0;
        for (int i = 0; i < half; i++) {
            int32_t v = sc[off + i];
            if (v > mv) {
                tv[mp] = v; ti[mp] = off + i;
                mv = tv[0]; mp = 0;
                for (int r = 1; r < kh; r++) if (tv[r] < mv) { mv = tv[r]; mp = r; }
            }
        }
        for (int r = 0; r < kh; r++) if (ti[r] >= 0) out[ti[r] >> 6] |= 1ULL << (ti[r] & 63);
    }
}

/* ---------- configuration ---------- */

typedef struct {
    int use_ctx, use_kv, ticks, W, B, C, wlog, nclog, epochs;
    int consolidate, cons_thresh, cons_min_upd;
    int ta_cap, k_nf, M, rollout_len;
    int ngram, wscale, wstep, bstep, gstep, nfstep, nfw_init, lr_decay, wnorm;
    int cache, short_win, med_win, l_thresh, v_thresh, ctx_tree;
    int syn_scale, syn_step, use_regs, autopsy_t2;
    size_t max_train;
    uint64_t seed;
} UCfg;

/* ---------- file loaders ---------- */

static uint16_t *load_u16_file(const char *path, size_t max_n, size_t *out_n) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    fseek(fp, 0, SEEK_END); long sz = ftell(fp); rewind(fp);
    size_t n = (size_t)sz / 2;
    if (max_n && n > max_n) n = max_n;
    uint16_t *buf = (uint16_t *)malloc(n * 2 + 16);
    if (!buf || fread(buf, 2, n, fp) != n) { fclose(fp); free(buf); return NULL; }
    fclose(fp);
    *out_n = n;
    return buf;
}

static int load_u32_file(const char *path, uint32_t *dst, size_t n) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "cannot open %s\n", path); return -1; }
    size_t r = fread(dst, 4, n, fp);
    fclose(fp);
    return r == n ? 0 : -1;
}

static int load_codebook_auto(const char *path, uint64_t codes[VOCAB_SIZE][U_MAX_MW], int *out_M, int *out_K) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    uint32_t h[3];
    if (fread(h, 4, 3, fp) != 3 || h[0] != 0x43423531U || h[1] != VOCAB_SIZE || (h[2] != 512U && h[2] != 1024U)) {
        fclose(fp); return -1;
    }
    int M = (int)h[2], mw = M >> 6;
    for (int v = 0; v < VOCAB_SIZE; v++) {
        memset(codes[v], 0, sizeof(codes[v]));
        if (fread(codes[v], 8, (size_t)mw, fp) != (size_t)mw) { fclose(fp); return -1; }
    }
    fclose(fp);
    *out_M = M;
    /* detect active K from content words */
    int sumk = 0, cnt = 0;
    for (int v = 24; v < 256; v++) { int p = u_pop(mw, codes[v]); if (p > 0) { sumk += p; cnt++; } }
    *out_K = cnt ? ((sumk + cnt / 2) / cnt) : (M == 1024 ? 64 : 32);
    return 0;
}

/* ---------- concept-sorted vocabulary tree + subtree signatures ---------- */

static uint16_t U_LEAF2W[VOCAB_SIZE];
static uint16_t U_W2LEAF[VOCAB_SIZE];
static uint64_t U_NSIG[U_NSIG_NODES][2][U_MAX_MW];
static char     U_VOC[VOCAB_SIZE][32];

static void u_tree_split(uint16_t *ids, int n, int mw, const uint64_t codes[VOCAB_SIZE][U_MAX_MW]) {
    if (n <= 1) return;
    int p1 = 0;
    for (int i = 1; i < n; i++) if (ids[i] < ids[p1]) p1 = i;
    int p2 = -1, best = 1 << 30;
    for (int i = 0; i < n; i++) {
        if (i == p1) continue;
        int o = u_pop_and(mw, codes[ids[i]], codes[ids[p1]]);
        if (o < best || (o == best && ids[i] < ids[p2])) { best = o; p2 = i; }
    }
    uint16_t a = ids[p1], b = ids[p2];
    int32_t *sc = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    for (int i = 0; i < n; i++)
        sc[i] = u_pop_and(mw, codes[ids[i]], codes[a]) - u_pop_and(mw, codes[ids[i]], codes[b]);
    uint16_t *tmp = (uint16_t *)malloc((size_t)n * sizeof(uint16_t));
    int k = 0;
    for (int s = U_MAX_K; s >= -U_MAX_K; s--)
        for (int i = 0; i < n; i++) if (sc[i] == s) tmp[k++] = ids[i];
    memcpy(ids, tmp, (size_t)n * sizeof(uint16_t));
    free(tmp); free(sc);
    u_tree_split(ids, n / 2, mw, codes);
    u_tree_split(ids + n / 2, n / 2, mw, codes);
}

static void u_subtree_topk(const uint64_t codes[VOCAB_SIZE][U_MAX_MW], int M, int K, int lo, int hi,
                           uint64_t out[U_MAX_MW]) {
    int mw = M >> 6;
    int32_t cnt[U_MAX_M];
    memset(cnt, 0, (size_t)M * sizeof(int32_t));
    for (int l = lo; l < hi; l++) {
        uint16_t w = U_LEAF2W[l];
        for (int ww = 0; ww < mw; ww++) {
            uint64_t bm = codes[w][ww];
            while (bm) {
                int j = (ww << 6) + __builtin_ctzll(bm);
                bm &= bm - 1ULL;
                cnt[j]++;
            }
        }
    }
    memset(out, 0, U_MAX_MW * sizeof(uint64_t));
    uint8_t picked[U_MAX_M];
    memset(picked, 0, (size_t)M);
    for (int k = 0; k < K; k++) {
        int best = -1, bv = -1;
        for (int j = 0; j < M; j++) {
            if (!picked[j] && cnt[j] > bv) { bv = cnt[j]; best = j; }
        }
        if (best < 0 || bv <= 0) break;
        picked[best] = 1;
        out[best >> 6] |= 1ULL << (best & 63);
    }
}

static void u_build_tree(const uint64_t codes[VOCAB_SIZE][U_MAX_MW], int M, int K) {
    int mw = M >> 6;
    for (int v = 0; v < VOCAB_SIZE; v++) U_LEAF2W[v] = (uint16_t)v;
    u_tree_split(U_LEAF2W, VOCAB_SIZE, mw, codes);
    for (int l = 0; l < VOCAB_SIZE; l++) U_W2LEAF[U_LEAF2W[l]] = (uint16_t)l;
    for (int d = 0; d <= U_NSIG_MAXD; d++) {
        int width = 1 << d;
        int span = VOCAB_SIZE >> d;
        int half = span >> 1;
        for (int p = 0; p < width; p++) {
            int n = (1 << d) - 1 + p;
            int lo = p * span;
            u_subtree_topk(codes, M, K, lo, lo + half, U_NSIG[n][0]);
            u_subtree_topk(codes, M, K, lo + half, lo + span, U_NSIG[n][1]);
        }
    }
}

static inline int u_node(int d, uint32_t leaf) { return (1 << d) - 1 + (int)(leaf >> (U_DEPTH - d)); }
static inline int u_bit(int d, uint32_t leaf)  { return (int)((leaf >> (U_DEPTH - 1 - d)) & 1U); }

/* ---------- unsupervised concept-medoid register prototypes (0 task IDs, 0 FP) ---------- */

static void u_build_reg_protos(const uint64_t codes[VOCAB_SIZE][U_MAX_MW], const uint32_t counts[VOCAB_SIZE],
                               int M, int K, uint64_t protos[U_REGS][U_MAX_MW]) {
    int mw = M >> 6;
    /* Select 1024 topical content words (w >= U_DOC_MINW, skipping ultra-generic high-freq words) */
    uint16_t top[1024];
    int nt = 0;
    uint8_t used[VOCAB_SIZE];
    memset(used, 0, sizeof(used));
    for (int k = 0; k < 1024; k++) {
        int best = -1; uint32_t bc = 0;
        for (int v = U_DOC_MINW; v < VOCAB_SIZE; v++) {
            if (!used[v] && counts[v] > bc) { bc = counts[v]; best = v; }
        }
        if (best < 0) break;
        used[best] = 1;
        top[nt++] = (uint16_t)best;
    }
    if (nt < U_REGS) {
        memset(protos, 0, U_REGS * U_MAX_MW * sizeof(uint64_t));
        return;
    }
    /* Deterministic Fisher-Yates shuffle so no register hoards high-frequency words */
    uint64_t st = 0x52454750524F544FULL;
    for (int i = nt - 1; i > 0; i--) {
        int j = (int)(splitmix64_next(&st) % (uint64_t)(i + 1));
        uint16_t tmp = top[i]; top[i] = top[j]; top[j] = tmp;
    }
    /* Deterministic farthest-point seeding over topical vocabulary */
    uint16_t seeds[U_REGS];
    seeds[0] = top[0];
    memcpy(protos[0], codes[seeds[0]], U_MAX_MW * sizeof(uint64_t));
    for (int r = 1; r < U_REGS; r++) {
        int best = -1, best_maxov = 1 << 30;
        for (int i = 0; i < nt; i++) {
            uint16_t w = top[i];
            int dup = 0;
            for (int p = 0; p < r; p++) if (seeds[p] == w) dup = 1;
            if (dup) continue;
            int mo = -1;
            for (int p = 0; p < r; p++) {
                int o = u_pop_and(mw, codes[w], protos[p]);
                if (o > mo) mo = o;
            }
            if (mo < best_maxov) { best_maxov = mo; best = i; }
        }
        seeds[r] = top[best >= 0 ? best : r];
        memcpy(protos[r], codes[seeds[r]], U_MAX_MW * sizeof(uint64_t));
    }
    /* 5 iterations of normalized-lift integer k-medoids (exact P(j|r) - P(j), zero r0 monopoly) */
    int32_t cnt[U_REGS][U_MAX_M], tot[U_MAX_M], diff[U_MAX_M];
    int cap = (nt * 3) / (U_REGS * 2) + 1;   /* gentle 1.5x balance cap */
    for (int it = 0; it < 5; it++) {
        int csz[U_REGS];
        memset(csz, 0, sizeof(csz));
        memset(cnt, 0, sizeof(cnt));
        memset(tot, 0, sizeof(tot));
        for (int i = 0; i < nt; i++) {
            uint16_t w = top[i];
            int br = -1, bo = -1;
            for (int r = 0; r < U_REGS; r++) {
                if (csz[r] >= cap) continue;
                int o = u_pop_and(mw, codes[w], protos[r]);
                if (o > bo) { bo = o; br = r; }
            }
            if (br < 0) br = i % U_REGS;
            csz[br]++;
            for (int ww = 0; ww < mw; ww++) {
                uint64_t bm = codes[w][ww];
                while (bm) {
                    int j = (ww << 6) + __builtin_ctzll(bm);
                    bm &= bm - 1ULL;
                    cnt[br][j]++;
                    tot[j]++;
                }
            }
        }
        for (int r = 0; r < U_REGS; r++) {
            int cr = csz[r] > 0 ? csz[r] : 1;
            for (int j = 0; j < M; j++) diff[j] = cnt[r][j] * nt - tot[j] * cr;
            u_topk_split(M, K, diff, protos[r]);
        }
    }
}

/* ---------- dense OR-pooled concept planes (512-wide, works for M=512 or M=1024) ---------- */

typedef struct {
    int M, mw;
    uint16_t grp_of[U_MAX_M][24];
    uint8_t  n_grp[U_MAX_M];
    uint8_t *dense;
} UDense;

static void u_dense_init(UDense *d, const uint64_t codes[VOCAB_SIZE][U_MAX_MW], int M, uint64_t seed) {
    d->M = M; d->mw = M >> 6;
    memset(d->n_grp, 0, sizeof(d->n_grp));
    uint64_t st = seed ^ 0xD3E5E0F1A2B3C4D5ULL;
    int og = U_OR_GROUP; /* at M=1024, K=64 -> density 64/1024 = 32/512 -> exact same 50% fill! */
    for (int g = 0; g < U_PLANE_W; g++) {
        int got = 0, guard = 0;
        while (got < og && guard++ < 2000) {
            int j = (int)(splitmix64_next(&st) & (uint64_t)(M - 1));
            if (d->n_grp[j] >= 24) continue;
            int dup = 0;
            for (int q = 0; q < d->n_grp[j]; q++) if (d->grp_of[j][q] == g) dup = 1;
            if (dup) continue;
            d->grp_of[j][d->n_grp[j]++] = (uint16_t)g;
            got++;
        }
    }
    d->dense = (uint8_t *)alloc_aligned_zero(64, (size_t)VOCAB_SIZE * U_PLANE_W);
    for (int v = 0; v < VOCAB_SIZE; v++) {
        uint8_t *o = d->dense + (size_t)v * U_PLANE_W;
        for (int w = 0; w < d->mw; w++) {
            uint64_t bm = codes[v][w];
            while (bm) {
                int j = (w << 6) + __builtin_ctzll(bm);
                bm &= bm - 1ULL;
                for (int q = 0; q < d->n_grp[j]; q++) o[d->grp_of[j][q]] = 1U;
            }
        }
    }
}

static void u_dense_of_code(const UDense *d, const uint64_t *code, uint8_t out[U_PLANE_W]) {
    memset(out, 0, U_PLANE_W);
    for (int w = 0; w < d->mw; w++) {
        uint64_t bm = code[w];
        while (bm) {
            int j = (w << 6) + __builtin_ctzll(bm);
            bm &= bm - 1ULL;
            for (int q = 0; q < d->n_grp[j]; q++) out[d->grp_of[j][q]] = 1U;
        }
    }
}

/* ---------- generator clause pools ---------- */

typedef struct {
    int B, C;
    uint16_t *slot;
    int8_t   *ta;
    uint16_t *inc_pos, *inc_neg;
    uint16_t *upd;
    uint8_t  *mature;
} UPool;

static const int U_WT_LOCAL[U_PLANES] = { 320, 190, 100, 60, 180, 90, 25, 15, 10, 10 };
static const int U_WT_MEM[U_PLANES]   = {   0,   0,   0,  0, 220, 160, 60, 380, 120, 60 };

static void u_pool_init(UPool *p, int B, int C, const int plane_on[U_PLANES], uint64_t *st) {
    p->B = B; p->C = C;
    size_t nc = (size_t)B * C;
    p->slot = (uint16_t *)alloc_aligned_zero(64, nc * U_SLOTS * sizeof(uint16_t));
    p->ta = (int8_t *)alloc_aligned_zero(64, nc * 2 * U_SLOTS);
    p->inc_pos = (uint16_t *)alloc_aligned_zero(64, nc * sizeof(uint16_t));
    p->inc_neg = (uint16_t *)alloc_aligned_zero(64, nc * sizeof(uint16_t));
    p->upd = (uint16_t *)alloc_aligned_zero(64, nc * sizeof(uint16_t));
    p->mature = (uint8_t *)alloc_aligned_zero(64, nc);
    int has_mem = plane_on[PL_MEMQ0] || plane_on[PL_MEML] || plane_on[PL_MED];
    for (size_t g = 0; g < nc; g++) {
        int8_t *ta = p->ta + g * 2 * U_SLOTS;
        for (int l = 0; l < 2 * U_SLOTS; l++) ta[l] = -4;
        int cc = (int)(g % (size_t)C);
        if (cc == 0) continue;
        const int *wt = (has_mem && cc > C / 2) ? U_WT_MEM : U_WT_LOCAL;
        int tot = 0;
        for (int q = 0; q < U_PLANES; q++) tot += plane_on[q] ? wt[q] : 0;
        if (tot <= 0) {
            wt = U_WT_LOCAL;
            for (int q = 0; q < U_PLANES; q++) tot += plane_on[q] ? wt[q] : 0;
        }
        for (int l = 0; l < U_SLOTS; l++) {
            int r = (int)(splitmix64_next(st) % (uint64_t)tot), q = 0;
            for (q = 0; q < U_PLANES; q++) {
                int wq = plane_on[q] ? wt[q] : 0;
                if (r < wq) break;
                r -= wq;
            }
            if (q >= U_PLANES) q = PL_LAG0;
            int bit = (q == PL_META) ? (int)(splitmix64_next(st) & 63ULL) : (int)(splitmix64_next(st) & 511ULL);
            p->slot[g * U_SLOTS + (size_t)l] = (uint16_t)((q << 9) | bit);
        }
        int init_lits = (has_mem && cc > C / 2) ? 1 : 3;
        for (int k = 0; k < init_lits; k++) {
            int l = (int)(splitmix64_next(st) & 15ULL);
            int neg = (has_mem && cc > C / 2) ? 0 : (int)(splitmix64_next(st) & 1ULL);
            ta[neg * U_SLOTS + l] = 0;
            ta[(1 - neg) * U_SLOTS + l] = -4;
        }
        uint16_t ip = 0, in = 0;
        for (int l = 0; l < U_SLOTS; l++) {
            if (ta[l] >= 0) ip |= (uint16_t)(1U << l);
            if (ta[U_SLOTS + l] >= 0) in |= (uint16_t)(1U << l);
        }
        p->inc_pos[g] = ip; p->inc_neg[g] = in;
    }
}

/* ---------- Dedicated Occam-Capped Concept-Clause Synthesis Pool (max_inc <= 2) ---------- */

typedef struct {
    uint16_t lit[U_SYN_LITS];    /* raw concept bit indices in [0..M-1] */
    int8_t   ta[U_SYN_LITS];     /* positive-literal TA states (Wall-2 Occam synthesis) */
    uint8_t  inc_mask;           /* included positive literals (popcnt <= 2) */
    uint8_t  mature;
    uint16_t upd;
} USynClause;

typedef struct {
    USynClause *cl;              /* [U_SYN_B * U_SYN_C] */
    uint16_t   *Ws;              /* [1 << U_WS_LOG] tagged [8-bit chk | int8_t weight] = 512 KiB */
} USynPool;

static void usyn_init(USynPool *sp, int M, uint64_t seed) {
    size_t nc = (size_t)U_SYN_B * U_SYN_C;
    sp->cl = (USynClause *)alloc_aligned_zero(64, nc * sizeof(USynClause));
    sp->Ws = (uint16_t *)alloc_aligned_zero(64, ((size_t)1 << U_WS_LOG) * sizeof(uint16_t));
    uint64_t st = seed ^ 0x57E515C1A05EULL;
    for (size_t g = 0; g < nc; g++) {
        for (int l = 0; l < U_SYN_LITS; l++) {
            sp->cl[g].lit[l] = (uint16_t)(splitmix64_next(&st) & (uint64_t)(M - 1));
            sp->cl[g].ta[l] = -4;
        }
        /* Clause 0 per bucket stays always-on as a clean frame prior; others start with 1 positive literal */
        if ((g % U_SYN_C) == 0) {
            sp->cl[g].inc_mask = 0;
        } else {
            int l0 = (int)(splitmix64_next(&st) & (U_SYN_LITS - 1));
            sp->cl[g].ta[l0] = 0;
            sp->cl[g].inc_mask = (uint8_t)(1U << l0);
        }
    }
}

static size_t usyn_bytes(const USynPool *sp) {
    if (!sp->cl) return 0;
    return (size_t)U_SYN_B * U_SYN_C * sizeof(USynClause) + ((size_t)1 << U_WS_LOG) * sizeof(uint16_t);
}

static inline int usyn_ws_get(const uint16_t *Ws, uint32_t idx, uint8_t tag) {
    uint16_t cell = Ws[idx];
    if ((uint8_t)(cell >> 8) != tag) return 0;
    return (int)(int8_t)(cell & 0xFFU);
}

static inline void usyn_ws_upd(uint16_t *Ws, uint32_t idx, uint8_t tag, int dw, uint64_t *rng) {
    (void)rng;
    if (!dw) return;
    uint16_t cell = Ws[idx];
    uint8_t ctag = (uint8_t)(cell >> 8);
    int w = (int)(int8_t)(cell & 0xFFU);
    if (ctag != tag) {
        int aw = w < 0 ? -w : w;
        if (ctag != 0U && aw >= 4) return;   /* consolidated synthesis slot: immune to trailing prose collisions */
        w = 0;
    }
    w = u_clamp(w + dw, -127, 127);
    Ws[idx] = (uint16_t)(((uint16_t)tag << 8) | (uint8_t)(int8_t)w);
}

static inline int usyn_eval(const USynClause *c, const uint64_t *z) {
    uint8_t m = c->inc_mask;
    if (!m) return 1;
    while (m) {
        int l = __builtin_ctz((unsigned)m);
        m &= (uint8_t)(m - 1U);
        uint16_t idx = c->lit[l];
        if (((z[idx >> 6] >> (idx & 63)) & 1ULL) == 0ULL) return 0;
    }
    return 1;
}

/* ---------- Wall-3 learned directional KV query engine (0 FP, M=512 or M=1024) ---------- */

typedef struct {
    uint16_t lit_idx[U_QLIT];
    int8_t   ta_pos[U_QLIT];
    int8_t   ta_neg[U_QLIT];
    uint8_t  n_inc;
    uint16_t pre_idx[4];
    uint8_t  pre_pol[4];
    uint8_t  mature;
    uint16_t upd;
} UKVQClause;

typedef struct {
    int M, mw, total_c;
    UKVQClause *cl;              /* [U_QTICKS * U_QB * U_QC] */
    int8_t  *W_val;              /* [total_c * M] */
    int8_t  *W_rel;              /* [U_QTICKS * U_QB * M] learned directional predicate/relation key */
    int8_t  *W_mode;             /* [total_c * 3]: g_L, g_R, g_val */
    uint32_t q_tag[U_QB];
    uint16_t q_seen[U_QB];
    uint8_t *q_bit_cnt;          /* [U_QB * M] saturating training counter */
    uint64_t q_boiler[U_QB][U_MAX_MW];
} UKVQ;

static void ukvq_rebuild_pre4(UKVQClause *c) {
    int n = 0;
    for (int l = 0; l < U_QLIT; l++) {
        if (c->ta_pos[l] >= 0) {
            if (n < 4) { c->pre_idx[n] = c->lit_idx[l]; c->pre_pol[n] = 1; }
            n++;
        }
        if (c->ta_neg[l] >= 0) {
            if (n < 4) { c->pre_idx[n] = c->lit_idx[l]; c->pre_pol[n] = 0; }
            n++;
        }
    }
    c->n_inc = (uint8_t)n;
}

static inline int ukvq_eval(const UKVQClause *c, const uint64_t *x) {
    int n = c->n_inc;
    if (n == 0) return 1;
    int lim = n < 4 ? n : 4;
    for (int i = 0; i < lim; i++) {
        int b = (int)((x[c->pre_idx[i] >> 6] >> (c->pre_idx[i] & 63)) & 1ULL);
        if (b != (int)c->pre_pol[i]) return 0;
    }
    if (n <= 4) return 1;
    for (int l = 0; l < U_QLIT; l++) {
        int b = (int)((x[c->lit_idx[l] >> 6] >> (c->lit_idx[l] & 63)) & 1ULL);
        if (c->ta_pos[l] >= 0 && !b) return 0;
        if (c->ta_neg[l] >= 0 && b) return 0;
    }
    return 1;
}

static void ukvq_init(UKVQ *q, int M, uint64_t seed) {
    memset(q, 0, sizeof(*q));
    q->M = M; q->mw = M >> 6;
    q->total_c = U_QTICKS * U_QB * U_QC;
    q->cl = (UKVQClause *)alloc_aligned_zero(64, (size_t)q->total_c * sizeof(UKVQClause));
    q->W_val = (int8_t *)alloc_aligned_zero(64, (size_t)U_QTICKS * (size_t)U_QB * (size_t)M);
    q->W_rel = (int8_t *)alloc_aligned_zero(64, (size_t)U_QTICKS * (size_t)U_QB * (size_t)M);
    q->W_mode = (int8_t *)alloc_aligned_zero(64, (size_t)q->total_c * 3);
    q->q_bit_cnt = (uint8_t *)alloc_aligned_zero(64, (size_t)U_QB * (size_t)M);
    uint64_t st = seed ^ 0x4B565155455259ULL;
    for (int c = 0; c < q->total_c; c++) {
        for (int l = 0; l < U_QLIT; l++) {
            q->cl[c].lit_idx[l] = (uint16_t)(splitmix64_next(&st) & (uint64_t)(M - 1));
            q->cl[c].ta_pos[l] = -6;
            q->cl[c].ta_neg[l] = -6;
        }
        if ((c % U_QC) != 0) {
            int l0 = (int)(splitmix64_next(&st) & (U_QLIT - 1));
            q->cl[c].ta_pos[l0] = 0;
        }
        ukvq_rebuild_pre4(&q->cl[c]);
    }
}

static size_t ukvq_bytes(const UKVQ *q) {
    if (!q->cl) return 0;
    return (size_t)q->total_c * (sizeof(UKVQClause) + 3) +
           2 * (size_t)U_QTICKS * (size_t)U_QB * (size_t)q->M +
           sizeof(q->q_tag) + sizeof(q->q_seen) + (size_t)U_QB * (size_t)q->mw * sizeof(uint64_t);
}

/* ---------- Multi-scale sliding concept accumulators (t-1..t-32 & t-33..t-128, O(1) update) ---------- */

typedef struct {
    uint16_t ring[U_HIST_CAP];
    int      head, len;
    uint16_t med_cnt[U_MAX_M];
    uint16_t doc_cnt[U_MAX_M];
    int      med_n, doc_n;
    uint64_t z_med[U_MAX_MW];
    uint64_t z_doc[U_MAX_MW];
    uint16_t p1, p2;            /* two most recent content words (bridging function words) */
    int      reg;               /* current unsupervised register bucket in [0..U_REGS-1] */
} UMedState;

/* ---------- KV memory ring (content-word slots + exact multi-scale count trees) ---------- */

typedef struct {
    int cap, head, n;
    int s_n, m_n, l_n;
    uint16_t tok[U_MAXW];
    uint16_t prev1[U_MAXW], prev2[U_MAXW], prevtok[U_MAXW];
    uint16_t lpop[U_MAXW], rpop[U_MAXW];
    uint8_t  rstop[U_MAXW];
    uint8_t  ln_cnt[U_MAXW], rn_cnt[U_MAXW]; /* same-sentence content neighbors within U_KVWIN */
    int64_t  pos[U_MAXW];
    uint64_t lkey[U_MAXW][U_MAX_MW];
    uint64_t rkey[U_MAXW][U_MAX_MW];
    uint16_t cntW[2 * VOCAB_SIZE];  /* full window W (tf + [512,W) delayed recall) */
    uint16_t cntL[2 * VOCAB_SIZE];  /* fixed base window min(W, 512) (zero W-shift!) */
    uint16_t cntM[2 * VOCAB_SIZE];  /* medium window 64 */
    uint16_t cntS[2 * VOCAB_SIZE];  /* short window 16 */
} URing;

/* ---------- unified model ---------- */

typedef struct {
    UCfg cfg;
    int cb_M, cb_mw, cb_K;
    uint64_t (*codes)[U_MAX_MW];
    uint64_t reg_proto[U_REGS][U_MAX_MW];
    UDense   dense;
    UPool    tab[2];
    int8_t  *W;
    uint16_t *NC;
    uint16_t *NC_SKIP;           /* dedicated 1 MiB (2^19) skip-bigram table: zero 4-gram NC crowding */
    /* Shared base + Register-bucketed residual calibration tables (0 task IDs, full consolidation) */
    int16_t  bias_base[U_NODES];
    uint16_t bias_base_upd[U_NODES];
    int16_t  bias_reg[U_REGS][U_NODES];
    uint16_t bias_upd[U_REGS][U_NODES];
    int16_t  G_base[U_HEADS][2][2][U_LVLS][U_DEPTH];
    uint16_t G_base_upd[U_HEADS][2][2][U_LVLS];
    int16_t  G[U_REGS][U_HEADS][2][2][U_LVLS][U_DEPTH];
    uint16_t G_upd[U_REGS][U_HEADS][2][2][U_LVLS];
    uint8_t  Qhit[U_QTICKS][U_QB][2][U_DEPTH];
    uint8_t  Qmiss[U_QTICKS][U_QB][2][U_DEPTH];
    uint8_t  Qexact_hit[U_QTICKS][U_QB];
    uint8_t  Qexact_tot[U_QTICKS][U_QB];
    uint16_t q_syn_cnt[U_QB];
    int16_t  CW_base[3][U_DEPTH][8][8];
    uint16_t CW_base_upd[3][U_DEPTH][8][8];
    int16_t  CW[U_REGS][3][U_DEPTH][8][8];
    uint16_t CW_upd[U_REGS][3][U_DEPTH][8][8];
    int16_t  NFw_base[6][U_NG_SLOTS][U_DEPTH][8];
    int16_t  NFb_base[6][U_NG_SLOTS][U_DEPTH][8];
    uint16_t NF_base_upd[6][U_NG_SLOTS][U_DEPTH][8];
    int16_t  NFw[U_REGS][6][U_NG_SLOTS][U_DEPTH][8];
    int16_t  NFb[U_REGS][6][U_NG_SLOTS][U_DEPTH][8];
    uint16_t NF_upd[U_REGS][6][U_NG_SLOTS][U_DEPTH][8];
    int16_t  MedW_base[U_DEPTH][33];
    int16_t  DocW_base[U_DEPTH][33];
    uint16_t Med_base_upd[U_DEPTH][33];
    uint16_t Doc_base_upd[U_DEPTH][33];
    int16_t  MedW[U_REGS][U_DEPTH][33];
    int16_t  DocW[U_REGS][U_DEPTH][33];
    uint16_t Med_upd[U_REGS][U_DEPTH][33];
    uint16_t Doc_upd[U_REGS][U_DEPTH][33];
    uint64_t nkey[U_NODES];
    uint8_t  route[VOCAB_SIZE];
    UKVQ     kvq;
    USynPool syn;
    URing    ring;
    UMedState med;
    uint64_t rng;
    int      plane_on[U_PLANES];
    int      lr16;
} UModel;

typedef struct {
    const uint8_t *pl[U_PLANES];
    uint8_t buf_med[U_PLANE_W], buf_doc[U_PLANE_W], buf_meml[U_PLANE_W];
    uint8_t buf_memq0[U_PLANE_W], buf_memq1[U_PLANE_W], buf_meta[U_PLANE_W];
    uint64_t z_med[U_MAX_MW], z_doc[U_MAX_MW], z_mem0[U_MAX_MW];
    int ba, bb, reg;
    int nf;
    uint16_t fired_tab[2 * U_MAXC + 16];
    uint16_t fired_c[2 * U_MAXC + 16];
    uint64_t ck[2 * U_MAXC + 16];
    /* Dedicated Occam-capped synthesis readout (raw z_mem0 bits + Occam-2 clauses -> Ws) */
    int syn_on, syn_b, n_syn;
    uint64_t syn_ck[U_MAX_K + U_SYN_C + 8];
    int16_t  syn_cl[U_MAX_K + U_SYN_C + 8];   /* -1 for raw 1-literal concept bit, >=0 for USynPool clause */
    int cand_ok[U_HEADS];
    uint32_t cand_leaf[U_HEADS];
    uint16_t cand_tok[U_HEADS];
    int lvl[U_HEADS];
    int dir_bit[U_HEADS];
    int l_far;
    int cache_on, med_tree_on, doc_tree_on;
    int nng;
    uint64_t ngk[U_NG_SLOTS];
    /* saved Wall-3 query state */
    int q_valid, q_owned, after_eos, qb;
    uint32_t qtag;
    int64_t q_min_pos;
    uint16_t q_arr[U_QWIN];
    int q_len;
    uint64_t q_work0[U_MAX_MW], q_work1[U_MAX_MW];
    uint64_t x_q[U_QTICKS][U_MAX_MW];
    uint64_t Q_val[U_QTICKS][U_MAX_MW];
    uint64_t Q_rel[U_QTICKS][U_MAX_MW];
    int rel_on[U_QTICKS];
    int g_L[U_QTICKS], g_R[U_QTICKS], g_val[U_QTICKS];
    uint8_t q_fires[U_QTICKS][U_QC];
    int j_slot[U_QTICKS];
} UFwd;

static const uint8_t U_ZERO_PLANE[U_PLANE_W] = { 0 };

static inline uint64_t u_clause_key(int tbl, int b, int c) {
    return u_mix64(((uint64_t)tbl << 40) ^ ((uint64_t)b << 20) ^ (uint64_t)c ^ 0xC1A05EULL);
}

static inline uint32_t u_widx(const UModel *m, uint64_t ck, int n) {
    return (uint32_t)(((ck ^ m->nkey[n]) * 0xD6E8FEB86659FD93ULL) >> (64 - m->cfg.wlog));
}

static inline uint32_t u_wsidx(const UModel *m, uint64_t ck, int n) {
    return (uint32_t)(((ck ^ m->nkey[n]) * 0x9E3779B97F4A7C15ULL) >> (64 - U_WS_LOG));
}

static inline uint8_t u_wstag(const UModel *m, uint64_t ck, int n) {
    uint8_t tg = (uint8_t)(((ck ^ m->nkey[n]) * 0xBF58476D1CE4E5B9ULL) >> 56);
    return tg ? tg : 1U;   /* non-zero 8-bit tag (0 = empty cell) */
}

static inline uint32_t u_nc_idx(const UModel *m, uint64_t key, int n) {
    return (uint32_t)(((key ^ m->nkey[n]) * 0x9FB21C651E98DF25ULL) >> (64 - m->cfg.nclog));
}

#define U_NCSKIP_LOG 19   /* 524,288 cells * 2 B = 1.00 MiB dedicated skip-bigram count table */
static inline uint32_t u_ncskip_idx(const UModel *m, uint64_t key, int n) {
    return (uint32_t)(((key ^ m->nkey[n]) * 0x9FB21C651E98DF25ULL) >> (64 - U_NCSKIP_LOG));
}

static void u_model_init(UModel *m, const UCfg *cfg, uint64_t (*codes)[U_MAX_MW],
                         const uint32_t counts[VOCAB_SIZE], int cb_M, int cb_K) {
    memset(m, 0, sizeof(*m));
    m->cfg = *cfg;
    m->cb_M = cb_M; m->cb_mw = cb_M >> 6; m->cb_K = cb_K;
    m->codes = codes;
    m->rng = cfg->seed ? cfg->seed : 1ULL;
    m->lr16 = 16;
    for (int q = 0; q < U_PLANES; q++) m->plane_on[q] = 1;
    if (!cfg->use_ctx) { m->plane_on[PL_MED] = 0; m->plane_on[PL_DOC] = 0; }
    if (!cfg->use_kv) {
        m->plane_on[PL_MEML] = 0; m->plane_on[PL_MEMQ0] = 0;
        m->plane_on[PL_MEMQ1] = 0;
        if (!cfg->use_ctx) m->plane_on[PL_META] = 0;
    }
    if (cfg->ticks < 2) m->plane_on[PL_MEMQ1] = 0;
    u_build_reg_protos((const uint64_t (*)[U_MAX_MW])codes, counts, cb_M, cb_K, m->reg_proto);
    u_dense_init(&m->dense, (const uint64_t (*)[U_MAX_MW])codes, cb_M, cfg->seed);
    uint64_t st = cfg->seed ^ 0x5EED5EED12345678ULL;
    for (int t = 0; t < 2; t++) u_pool_init(&m->tab[t], cfg->B, cfg->C, m->plane_on, &st);
    m->W = (int8_t *)alloc_aligned_zero(64, (size_t)1 << cfg->wlog);
    for (int o = 0; o < 6; o++)
        for (int k = 0; k < U_NG_SLOTS; k++)
            for (int d = 0; d < U_DEPTH; d++)
                for (int q = 0; q < 8; q++)
                    m->NFw_base[o][k][d][q] = (int16_t)(cfg->nfw_init << U_FRAC);
    m->NC = cfg->nclog ? (uint16_t *)alloc_aligned_zero(64, ((size_t)1 << cfg->nclog) * sizeof(uint16_t)) : NULL;
    m->NC_SKIP = (cfg->nclog && cfg->use_ctx) ? (uint16_t *)alloc_aligned_zero(64, ((size_t)1 << U_NCSKIP_LOG) * sizeof(uint16_t)) : NULL;
    for (int n = 0; n < U_NODES; n++) m->nkey[n] = u_mix64((uint64_t)n * 0x632BE59BD9B4E019ULL ^ cfg->seed);
    int half = cfg->B / 2, lg = 0;
    while ((1 << lg) < half) lg++;
    for (int v = 0; v < VOCAB_SIZE; v++) {
        if (v < half) m->route[v] = (uint8_t)v;
        else m->route[v] = (uint8_t)(half + (int)(U_W2LEAF[v] >> (U_DEPTH - lg)));
    }
    if (cfg->use_kv) {
        ukvq_init(&m->kvq, cb_M, cfg->seed);
        usyn_init(&m->syn, cb_M, cfg->seed);
    }
    m->ring.cap = cfg->W;
}

static size_t u_model_bytes(const UModel *m) {
    size_t nc = (size_t)m->cfg.B * m->cfg.C;
    size_t b = 0;
    b += 2 * nc * 2 * U_SLOTS;                   /* generator TA automata */
    b += 2 * nc * U_SLOTS * sizeof(uint16_t);    /* generator literal slots */
    b += (size_t)1 << m->cfg.wlog;               /* hashed clause weights W */
    if (m->NC) b += ((size_t)1 << m->cfg.nclog) * sizeof(uint16_t);
    if (m->NC_SKIP) b += ((size_t)1 << U_NCSKIP_LOG) * sizeof(uint16_t);
    size_t base_sz = sizeof(m->bias_base) + sizeof(m->G_base) + sizeof(m->CW_base) +
                     sizeof(m->NFw_base) + sizeof(m->NFb_base) + sizeof(m->MedW_base) + sizeof(m->DocW_base);
    b += base_sz;
    if (m->cfg.use_regs) b += U_REGS * base_sz;
    b += sizeof(m->Qhit) + sizeof(m->Qmiss) + sizeof(m->Qexact_hit) + sizeof(m->Qexact_tot) + sizeof(m->q_syn_cnt);
    b += (size_t)VOCAB_SIZE * (size_t)m->cb_mw * sizeof(uint64_t);   /* shared codebook (counted once) */
    if (m->cfg.use_ctx && m->cfg.ctx_tree)
        b += (size_t)U_NSIG_NODES * 2 * (size_t)m->cb_mw * sizeof(uint64_t);
    if (m->cfg.use_regs)
        b += (size_t)U_REGS * (size_t)m->cb_mw * sizeof(uint64_t);
    if (m->cfg.use_kv) {
        b += ukvq_bytes(&m->kvq);
        b += usyn_bytes(&m->syn);
    }
    return b;
}

static uint64_t u_weight_hash(const UModel *m) {
    uint64_t h = 14695981039346656037ULL;
    for (int t = 0; t < 2; t++) {
        size_t nc = (size_t)m->tab[t].B * m->tab[t].C;
        h = fnv1a(h, (const uint8_t *)m->tab[t].ta, nc * 2 * U_SLOTS);
    }
    h = fnv1a(h, (const uint8_t *)m->W, (size_t)1 << m->cfg.wlog);
    h = fnv1a(h, (const uint8_t *)m->bias_base, sizeof(m->bias_base));
    h = fnv1a(h, (const uint8_t *)m->bias_reg, sizeof(m->bias_reg));
    h = fnv1a(h, (const uint8_t *)m->G_base, sizeof(m->G_base));
    h = fnv1a(h, (const uint8_t *)m->G, sizeof(m->G));
    h = fnv1a(h, (const uint8_t *)m->Qhit, sizeof(m->Qhit));
    h = fnv1a(h, (const uint8_t *)m->Qmiss, sizeof(m->Qmiss));
    h = fnv1a(h, (const uint8_t *)m->Qexact_hit, sizeof(m->Qexact_hit));
    h = fnv1a(h, (const uint8_t *)m->Qexact_tot, sizeof(m->Qexact_tot));
    h = fnv1a(h, (const uint8_t *)m->CW_base, sizeof(m->CW_base));
    h = fnv1a(h, (const uint8_t *)m->CW, sizeof(m->CW));
    h = fnv1a(h, (const uint8_t *)m->NFw_base, sizeof(m->NFw_base));
    h = fnv1a(h, (const uint8_t *)m->NFb_base, sizeof(m->NFb_base));
    h = fnv1a(h, (const uint8_t *)m->NFw, sizeof(m->NFw));
    h = fnv1a(h, (const uint8_t *)m->NFb, sizeof(m->NFb));
    h = fnv1a(h, (const uint8_t *)m->MedW_base, sizeof(m->MedW_base));
    h = fnv1a(h, (const uint8_t *)m->DocW_base, sizeof(m->DocW_base));
    h = fnv1a(h, (const uint8_t *)m->MedW, sizeof(m->MedW));
    h = fnv1a(h, (const uint8_t *)m->DocW, sizeof(m->DocW));
    if (m->NC) h = fnv1a(h, (const uint8_t *)m->NC, ((size_t)1 << m->cfg.nclog) * sizeof(uint16_t));
    if (m->NC_SKIP) h = fnv1a(h, (const uint8_t *)m->NC_SKIP, ((size_t)1 << U_NCSKIP_LOG) * sizeof(uint16_t));
    if (m->cfg.use_kv && m->kvq.W_val) {
        h = fnv1a(h, (const uint8_t *)m->kvq.W_val, (size_t)U_QTICKS * (size_t)U_QB * (size_t)m->cb_M);
        h = fnv1a(h, (const uint8_t *)m->kvq.W_rel, (size_t)U_QTICKS * (size_t)U_QB * (size_t)m->cb_M);
        h = fnv1a(h, (const uint8_t *)m->kvq.W_mode, (size_t)m->kvq.total_c * 3);
    }
    if (m->cfg.use_kv && m->syn.Ws) {
        h = fnv1a(h, (const uint8_t *)m->syn.Ws, ((size_t)1 << U_WS_LOG) * sizeof(uint16_t));
    }
    return h;
}

/* ---------- Multi-scale medium-range state ops (O(1) incremental, 0 FP) ---------- */

static void u_med_reset(UMedState *ms) {
    memset(ms, 0, sizeof(*ms));
}

static inline void u_hist_delta(const UModel *m, uint16_t *cnt, uint16_t w, int delta) {
    if (w < U_STOP || w == 1U) return;
    const uint64_t *code = m->codes[w];
    for (int ww = 0; ww < m->cb_mw; ww++) {
        uint64_t bm = code[ww];
        while (bm) {
            int j = (ww << 6) + __builtin_ctzll(bm);
            bm &= bm - 1ULL;
            cnt[j] = (uint16_t)(cnt[j] + delta);
        }
    }
}

static void u_hist_to_bits(int M, int K, const uint16_t *cnt, int n_tok, uint64_t *out) {
    int mw = M >> 6;
    if (n_tok <= 0) { memset(out, 0, (size_t)mw * sizeof(uint64_t)); return; }
    int32_t sc[U_MAX_M];
    for (int j = 0; j < M; j++) sc[j] = (int32_t)cnt[j];
    u_topk_split(M, K, sc, out);
}

static void u_med_push(UModel *m, uint16_t w) {
    UMedState *ms = &m->med;
    if (w >= U_STOP && w != 1U) {
        ms->p2 = ms->p1;
        ms->p1 = w;
    }
    int idx = ms->head;
    ms->ring[idx] = w;
    ms->head = (ms->head + 1) & (U_HIST_CAP - 1);
    if (ms->len < U_HIST_CAP) ms->len++;

    if (ms->len > U_MED_LO) {
        uint16_t win_in = ms->ring[(ms->head - 1 - U_MED_LO) & (U_HIST_CAP - 1)];
        if (win_in >= U_STOP && win_in != 1U) { u_hist_delta(m, ms->med_cnt, win_in, +1); ms->med_n++; }
    }
    if (ms->len > U_MED_HI + 1) {
        uint16_t win_move = ms->ring[(ms->head - 1 - (U_MED_HI + 1)) & (U_HIST_CAP - 1)];
        if (win_move >= U_STOP && win_move != 1U) {
            u_hist_delta(m, ms->med_cnt, win_move, -1); ms->med_n--;
            if (win_move >= U_DOC_MINW) { u_hist_delta(m, ms->doc_cnt, win_move, +1); ms->doc_n++; }
        }
    }
    if (ms->len > U_DOC_HI + 1) {
        uint16_t win_out = ms->ring[(ms->head - 1 - (U_DOC_HI + 1)) & (U_HIST_CAP - 1)];
        if (win_out >= U_DOC_MINW && win_out != 1U) { u_hist_delta(m, ms->doc_cnt, win_out, -1); ms->doc_n--; }
    }

    /* Refresh z_med every 2 tokens and z_doc/register every 4 tokens (amortized < 0.7 us/tok) */
    if ((ms->head & 1) == 0 || ms->med_n <= 4) {
        u_hist_to_bits(m->cb_M, m->cb_K, ms->med_cnt, ms->med_n, ms->z_med);
    }
    if ((ms->head & 3) == 0 || ms->med_n <= 4) {
        u_hist_to_bits(m->cb_M, m->cb_K, ms->doc_cnt, ms->doc_n, ms->z_doc);
        if (m->cfg.use_regs) {
            const uint64_t *src = (ms->doc_n >= 4) ? ms->z_doc : (ms->med_n >= 4 ? ms->z_med : NULL);
            if (src) {
                int br = 0, bo = -1;
                for (int r = 0; r < U_REGS; r++) {
                    int o = u_pop_and(m->cb_mw, src, m->reg_proto[r]);
                    if (o > bo) { bo = o; br = r; }
                }
                ms->reg = br;
            }
        } else {
            ms->reg = 0;
        }
    }
}

/* ---------- KV ring ops (exact multi-scale cache + directional keys) ---------- */

static void u_ring_reset(URing *r) {
    r->head = 0; r->n = 0; r->s_n = 0; r->m_n = 0; r->l_n = 0;
    memset(r->cntW, 0, sizeof(r->cntW));
    memset(r->cntL, 0, sizeof(r->cntL));
    memset(r->cntM, 0, sizeof(r->cntM));
    memset(r->cntS, 0, sizeof(r->cntS));
}

static inline void u_cnt_add(uint16_t *cnt, uint16_t w, int delta) {
    uint32_t leaf = U_W2LEAF[w];
    for (int d = 1; d <= U_DEPTH; d++) {
        int idx = (1 << d) - 1 + (int)(leaf >> (U_DEPTH - d));
        cnt[idx] = (uint16_t)(cnt[idx] + delta);
    }
}

static void u_ring_evict(UModel *m, int64_t t_now) {
    URing *r = &m->ring;
    int base_w = m->cfg.W < 512 ? m->cfg.W : 512;
    while (r->n > 0) {
        int old = (r->head - r->n + 2 * r->cap) % r->cap;
        if (t_now - r->pos[old] < (int64_t)m->cfg.W) break;
        if (r->s_n == r->n) { r->s_n--; if (m->cfg.cache) u_cnt_add(r->cntS, r->tok[old], -1); }
        if (r->m_n == r->n) { r->m_n--; if (m->cfg.cache) u_cnt_add(r->cntM, r->tok[old], -1); }
        if (r->l_n == r->n) { r->l_n--; if (m->cfg.cache) u_cnt_add(r->cntL, r->tok[old], -1); }
        if (m->cfg.cache) u_cnt_add(r->cntW, r->tok[old], -1);
        r->n--;
    }
    while (r->l_n > 0) {
        int old = (r->head - r->l_n + 2 * r->cap) % r->cap;
        if (t_now - r->pos[old] < (int64_t)base_w) break;
        if (r->s_n == r->l_n) { r->s_n--; if (m->cfg.cache) u_cnt_add(r->cntS, r->tok[old], -1); }
        if (r->m_n == r->l_n) { r->m_n--; if (m->cfg.cache) u_cnt_add(r->cntM, r->tok[old], -1); }
        if (m->cfg.cache) u_cnt_add(r->cntL, r->tok[old], -1);
        r->l_n--;
    }
    while (r->m_n > 0) {
        int old = (r->head - r->m_n + 2 * r->cap) % r->cap;
        if (t_now - r->pos[old] < (int64_t)m->cfg.med_win) break;
        if (r->s_n == r->m_n) { r->s_n--; if (m->cfg.cache) u_cnt_add(r->cntS, r->tok[old], -1); }
        if (m->cfg.cache) u_cnt_add(r->cntM, r->tok[old], -1);
        r->m_n--;
    }
    while (r->s_n > 0) {
        int old = (r->head - r->s_n + 2 * r->cap) % r->cap;
        if (t_now - r->pos[old] < (int64_t)m->cfg.short_win) break;
        if (m->cfg.cache) u_cnt_add(r->cntS, r->tok[old], -1);
        r->s_n--;
    }
}

static void u_or_window(const UModel *m, const uint16_t *toks, int64_t lo, int64_t hi, int dir, uint64_t *out) {
    memset(out, 0, (size_t)m->cb_mw * sizeof(uint64_t));
    for (int k = 1; k <= U_KVWIN; k++) {
        int64_t p = lo + (int64_t)dir * k;
        if (dir < 0 && p < hi) break;
        if (dir > 0 && p > hi) break;
        uint16_t w = toks[p];
        if (w == 0U) break;
        if (w >= U_STOP) for (int q = 0; q < m->cb_mw; q++) out[q] |= m->codes[w][q];
    }
}

static void u_prev_content(const uint16_t *toks, int64_t p, int64_t lo_bound, uint16_t *c1, uint16_t *c2) {
    *c1 = 0; *c2 = 0;
    for (int k = 0; k < U_KVWIN && p - k >= lo_bound; k++) {
        uint16_t w = toks[p - k];
        if (w == 0U) break;
        if (w >= U_STOP) { if (!*c1) *c1 = w; else { *c2 = w; break; } }
    }
}

static void u_ring_insert(UModel *m, const uint16_t *toks, int64_t i, int64_t lo_bound) {
    uint16_t w = toks[i];
    if (w < U_STOP || w == 1U) return;
    URing *r = &m->ring;
    if (r->n == r->cap) {
        int old = (r->head - r->n + 2 * r->cap) % r->cap;
        if (r->s_n == r->n) { r->s_n--; if (m->cfg.cache) u_cnt_add(r->cntS, r->tok[old], -1); }
        if (r->m_n == r->n) { r->m_n--; if (m->cfg.cache) u_cnt_add(r->cntM, r->tok[old], -1); }
        if (r->l_n == r->n) { r->l_n--; if (m->cfg.cache) u_cnt_add(r->cntL, r->tok[old], -1); }
        if (m->cfg.cache) u_cnt_add(r->cntW, r->tok[old], -1);
        r->n--;
    }
    int s = r->head;
    r->tok[s] = w;
    r->pos[s] = i;
    r->prevtok[s] = (i - 1 >= lo_bound) ? toks[i - 1] : 0U;
    if (i - 1 >= lo_bound) u_prev_content(toks, i - 1, lo_bound, &r->prev1[s], &r->prev2[s]);
    else { r->prev1[s] = 0; r->prev2[s] = 0; }
    uint8_t lc = 0;
    for (int k = 0; k < r->n && lc < U_KVWIN; k++) {
        int sp = (r->head - 1 - k + 2 * r->cap) % r->cap;
        int64_t dp = i - r->pos[sp];
        if (dp <= 0 || dp > U_KVWIN || r->rstop[sp]) break;
        lc++;
    }
    r->ln_cnt[s] = lc;
    r->rn_cnt[s] = 0;
    u_or_window(m, toks, i, lo_bound, -1, r->lkey[s]);
    r->lpop[s] = (uint16_t)u_pop(m->cb_mw, r->lkey[s]);
    memset(r->rkey[s], 0, (size_t)m->cb_mw * sizeof(uint64_t));
    r->rpop[s] = 0;
    r->rstop[s] = 0;
    r->head = (r->head + 1) % r->cap;
    r->n++; r->l_n++; r->m_n++; r->s_n++;
    if (m->cfg.cache) {
        u_cnt_add(r->cntW, w, +1);
        u_cnt_add(r->cntL, w, +1);
        u_cnt_add(r->cntM, w, +1);
        u_cnt_add(r->cntS, w, +1);
    }
}

static void u_ring_extend_right(UModel *m, uint16_t w, int64_t tn) {
    URing *r = &m->ring;
    for (int k = 0; k < r->n; k++) {
        int s = (r->head - 1 - k + 2 * r->cap) % r->cap;
        int64_t dp = tn - r->pos[s];
        if (dp > U_KVWIN) break;
        if (dp <= 0 || r->rstop[s]) continue;
        if (w == 0U) { r->rstop[s] = 1; continue; }
        if (w >= U_STOP && w != 1U) {
            for (int q = 0; q < m->cb_mw; q++) r->rkey[s][q] |= m->codes[w][q];
            r->rpop[s] = (uint16_t)u_pop(m->cb_mw, r->rkey[s]);
            if (r->rn_cnt[s] < U_KVWIN) r->rn_cnt[s]++;
        }
    }
}

static inline int u_ring_slot(const URing *r, int k) {
    return (r->head - 1 - k + r->cap * 2) % r->cap;
}

static inline int u_qlog(int n) {
    return n <= 2 ? n : (n <= 4 ? 3 : (n <= 8 ? 4 : (n <= 16 ? 5 : (n <= 32 ? 6 : 7))));
}

/* ---------- Wall-3 query extraction & tick evaluation ---------- */

static void u_extract_query(const uint16_t *toks, int64_t t, int64_t lo_bound,
                            uint16_t q_arr[U_QWIN], int *q_len, int64_t *q_min_pos, int *after_eos) {
    *q_len = 0; *after_eos = 0;
    int64_t end = t;
    if (toks[t] != 0U && t - 1 >= lo_bound && toks[t - 1] == 0U) {
        *after_eos = 1; end = t - 2;
    } else if (toks[t] == 0U) {
        end = t - 1;
    }
    if (end < lo_bound) { *q_min_pos = lo_bound; return; }
    int64_t start = end;
    while (start > lo_bound && end - start + 1 < U_QWIN && toks[start - 1] != 0U) start--;
    while (start <= end && toks[start] == 0U) start++;
    int n = 0;
    for (int64_t p = start; p <= end && n < U_QWIN; p++) {
        if (toks[p] != 0U) q_arr[n++] = toks[p];
    }
    *q_len = n;
    *q_min_pos = start;
}

static inline uint64_t u_hash_code(int mw, const uint64_t *c) {
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    for (int w = 0; w < mw; w++)
        h ^= c[w] + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    return u_mix64(h);
}

/* Soft density-normalized directional key overlap (scaled to cb_K: 32 for M=512, 64 for M=1024) */
static inline int ukvq_key_norm(const UModel *m, const uint64_t *q, const uint64_t *k, uint16_t kpop) {
    if (!kpop) return 0;
    int soft = m->cb_K * 3;      /* 96 at M=512 (3 words), 192 at M=1024 (3 words) */
    int base = m->cb_K * 4;      /* 128 at M=512, 256 at M=1024 */
    int denom = ((int)kpop > soft) ? ((int)kpop + m->cb_K) : base;
    return (u_pop_and(m->cb_mw, q, k) * base) / denom;
}

static void ukvq_eval_clauses(const UModel *m, int tick, int qb, const uint64_t *x_q,
                              uint64_t *Q_val, uint64_t *Q_rel, int *rel_on,
                              int *g_L, int *g_R, int *g_val, uint8_t fires[U_QC]) {
    int base_c = (tick * U_QB + qb) * U_QC;
    int32_t vv[U_MAX_M], vr[U_MAX_M];
    int32_t sm[3] = { 0, 0, 0 };
    for (int ci = 0; ci < U_QC; ci++) {
        int c = base_c + ci;
        int f = ukvq_eval(&m->kvq.cl[c], x_q);
        fires[ci] = (uint8_t)f;
        if (!f) continue;
        const int8_t *wm = m->kvq.W_mode + (size_t)c * 3;
        sm[0] += wm[0]; sm[1] += wm[1]; sm[2] += wm[2];
    }
    const int8_t *wv = m->kvq.W_val + (size_t)(tick * U_QB + qb) * (size_t)m->cb_M;
    for (int j = 0; j < m->cb_M; j++) vv[j] = wv[j];
    u_topk_split(m->cb_M, m->cb_K, vv, Q_val);
    const int8_t *wr = m->kvq.W_rel + (size_t)(tick * U_QB + qb) * (size_t)m->cb_M;
    int max_wr = 0;
    for (int j = 0; j < m->cb_M; j++) {
        vr[j] = wr[j];
        if (vr[j] > max_wr) max_wr = vr[j];
    }
    if (m->kvq.q_seen[qb] >= 12U && max_wr >= 6) {
        u_topk_split(m->cb_M, m->cb_K, vr, Q_rel);
        *rel_on = 1;
    } else {
        memset(Q_rel, 0, (size_t)m->cb_mw * sizeof(uint64_t));
        *rel_on = 0;
    }
    int gl = u_clamp(8 + sm[0] / 4, 0, 16);
    int gr = u_clamp(4 + sm[1] / 4, 0, 16);
    int gv = u_clamp(4 + sm[2] / 4, 0, 16);
    if (gl < 8 && gr < 8) {
        if (gr > gl) gr = 8; else gl = 8;
    }
    *g_L = gl; *g_R = gr; *g_val = gv;
}

/* ---------- forward pass ---------- */

static void u_forward(UModel *m, UFwd *f, const uint16_t *toks, int64_t t, int64_t lo_bound) {
    const UCfg *c = &m->cfg;
    uint16_t l0 = toks[t];
    uint16_t l1 = (t - 1 >= lo_bound) ? toks[t - 1] : 0U;
    uint16_t l2 = (t - 2 >= lo_bound) ? toks[t - 2] : 0U;
    uint16_t l3 = (t - 3 >= lo_bound) ? toks[t - 3] : 0U;
    f->pl[PL_LAG0] = m->dense.dense + (size_t)l0 * U_PLANE_W;
    f->pl[PL_LAG1] = m->dense.dense + (size_t)l1 * U_PLANE_W;
    f->pl[PL_LAG2] = m->dense.dense + (size_t)l2 * U_PLANE_W;
    f->pl[PL_LAG3] = m->dense.dense + (size_t)l3 * U_PLANE_W;
    for (int q = PL_MED; q < U_PLANES; q++) f->pl[q] = U_ZERO_PLANE;
    for (int h = 0; h < U_HEADS; h++) {
        f->cand_ok[h] = 0; f->lvl[h] = 0; f->cand_tok[h] = 0; f->cand_leaf[h] = 0; f->dir_bit[h] = 0;
    }
    f->l_far = 0;
    f->q_valid = 0; f->q_owned = 0; f->after_eos = 0; f->q_len = 0; f->j_slot[0] = -1; f->j_slot[1] = -1;
    f->rel_on[0] = 0; f->rel_on[1] = 0;
    f->syn_on = 0; f->n_syn = 0; f->reg = c->use_regs ? m->med.reg : 0;
    memset(f->z_mem0, 0, (size_t)m->cb_mw * sizeof(uint64_t));

    u_extract_query(toks, t, lo_bound, f->q_arr, &f->q_len, &f->q_min_pos, &f->after_eos);

    /* Zero-byte order-aware medium-range syntax bits in PL_META[64..223] (when use_ctx or use_kv) */
    if (c->use_ctx || c->use_kv) {
        memset(f->buf_meta, 0, sizeof(f->buf_meta));
        if (c->use_ctx) {
            int spos = 0;
            for (int k = 0; k < 32 && t - k >= lo_bound; k++) {
                uint16_t wk = toks[t - k];
                if (wk == 0U) break;
                spos++;
                if (k >= 4 && k <= 8 && wk >= 2U && wk < 50U) f->buf_meta[64 + (wk - 2U)] = 1U;
                else if (k >= 9 && k <= 16 && wk >= 2U && wk < 50U) f->buf_meta[112 + (wk - 2U)] = 1U;
                if (k >= 1 && k <= 8 && wk < 24U) f->buf_meta[192 + wk] = 1U;
            }
            for (int k = 0; k < spos && k < 32; k++) f->buf_meta[160 + k] = 1U;
            if (c->use_regs) f->buf_meta[216 + f->reg] = 1U;
        }
        f->pl[PL_META] = f->buf_meta;
    }

    /* Organ 1: Multi-Scale Medium-Range Concept State (t-1..t-32 z_med & t-33..t-128 z_doc) */
    f->med_tree_on = 0; f->doc_tree_on = 0;
    if (c->use_ctx) {
        if (m->med.med_n > 0) {
            memcpy(f->z_med, m->med.z_med, (size_t)m->cb_mw * sizeof(uint64_t));
            u_dense_of_code(&m->dense, f->z_med, f->buf_med);
            f->pl[PL_MED] = f->buf_med;
            f->med_tree_on = c->ctx_tree;
        }
        if (m->med.doc_n > 0) {
            memcpy(f->z_doc, m->med.z_doc, (size_t)m->cb_mw * sizeof(uint64_t));
            u_dense_of_code(&m->dense, f->z_doc, f->buf_doc);
            f->pl[PL_DOC] = f->buf_doc;
            f->doc_tree_on = c->ctx_tree;
        }
    }

    /* Organ 2: Schema-Free Directional KV Attention (Wall 3 + Capped Max-Nbr Q_rel, M=512 or M=1024) */
    if (c->use_kv) {
        const URing *r = &m->ring;
        uint16_t p1, p2;
        u_prev_content(toks, t, lo_bound, &p1, &p2);
        const int mw = m->cb_mw;
        const int k_scale = (m->cb_K >= 48) ? 2 : 1;
        const int l_thr = c->l_thresh * k_scale;
        const int v_thr = c->v_thresh * k_scale;
        const int q_min = (f->after_eos ? 5 : 6) * k_scale;
        const int boiler_thr = (m->cb_K * 13) / 16;
        const int self_thr = (m->cb_K * 5) / 16;
        const int rel_cap = (m->cb_K * 3) / 8;
        const int rel_self_thr = m->cb_K >> 2;
        const int tf_mul = 4 * k_scale;

        /* Run Head Q0 on clause boundaries (after_eos) or established multi-word frames */
        int run_q = (f->q_len >= 1 && r->n > 0 && (f->after_eos || f->q_len >= 2));
        if (run_q) {
            uint16_t q0 = f->q_arr[0];
            uint16_t q1 = (f->q_len > 1) ? f->q_arr[1] : 0U;
            uint64_t qh = u_mix64(u_hash_code(mw, m->codes[q0]) ^ (u_hash_code(mw, m->codes[q1]) * 0x9E3779B97F4A7C15ULL));
            int b0 = (int)(qh & (U_QB - 1));
            int b1 = b0 ^ 1;
            f->qtag = (uint32_t)(qh >> 32) | 1U;
            if (m->kvq.q_tag[b0] == f->qtag) { f->qb = b0; f->q_owned = 1; }
            else if (m->kvq.q_tag[b1] == f->qtag) { f->qb = b1; f->q_owned = 1; }
            else { f->qb = (m->kvq.q_seen[b1] < m->kvq.q_seen[b0]) ? b1 : b0; f->q_owned = 0; }
            int use_boiler = (f->q_owned && m->kvq.q_seen[f->qb] >= 8U);
            memset(f->q_work0, 0, (size_t)mw * sizeof(uint64_t));
            int n_kept = 0;
            for (int i = 0; i < f->q_len; i++) {
                uint16_t w = f->q_arr[i];
                if (w < U_STOP || w == 1U) continue;
                if (use_boiler && u_pop_and(mw, m->codes[w], m->kvq.q_boiler[f->qb]) >= boiler_thr) continue;
                for (int z = 0; z < mw; z++) f->q_work0[z] |= m->codes[w][z];
                n_kept++;
            }
            if (n_kept == 0) {
                for (int i = 0; i < f->q_len; i++) {
                    uint16_t w = f->q_arr[i];
                    if (w < U_STOP || w == 1U) continue;
                    for (int z = 0; z < mw; z++) f->q_work0[z] |= m->codes[w][z];
                    n_kept++;
                }
            }
            if (n_kept > 0) {
                f->q_valid = 1;
                uint64_t r1[U_MAX_MW];
                u_rotL(mw, m->codes[q1], r1, 1);
                for (int z = 0; z < mw; z++) f->x_q[0][z] = m->codes[q0][z] | r1[z];
                if (f->q_owned) {
                    ukvq_eval_clauses(m, 0, f->qb, f->x_q[0], f->Q_val[0], f->Q_rel[0], &f->rel_on[0],
                                      &f->g_L[0], &f->g_R[0], &f->g_val[0], f->q_fires[0]);
                } else {
                    memset(f->Q_val[0], 0, (size_t)mw * sizeof(uint64_t));
                    memset(f->Q_rel[0], 0, (size_t)mw * sizeof(uint64_t));
                    f->rel_on[0] = 0;
                    f->g_L[0] = 8; f->g_R[0] = 4; f->g_val[0] = 0;
                    for (int ci = 0; ci < U_QC; ci++) f->q_fires[0][ci] = (ci == 0);
                }
            }
        }

        /* On clause boundaries (after_eos), precompute single-word overlap ov_q0[k] (and ov_rel0[k] if active)
           once per ring slot so max-over-neighbors eliminates 4-word OR-blur cleanly */
        uint8_t ov_q0[U_MAXW], ov_rel0[U_MAXW];
        int n_win = 0;
        int use_max_q0 = (f->after_eos && f->q_valid);
        int use_rel0 = (use_max_q0 && f->rel_on[0]);
        if (use_max_q0) {
            for (int k = 0; k < r->n; k++) {
                int s = u_ring_slot(r, k);
                if (t - r->pos[s] >= c->W) break;
                const uint64_t *cs = m->codes[r->tok[s]];
                ov_q0[k] = (uint8_t)u_pop_and(mw, f->q_work0, cs);
                if (use_rel0) ov_rel0[k] = (uint8_t)u_pop_and(mw, f->Q_rel[0], cs);
                n_win = k + 1;
            }
        }

        /* Single ring pass for Head L, Head V (from z_med), and Wall-3 Tick 0 (Head Q0) */
        int bestL = -1, lvL = -1, bestV = -1, scV = 0;
        int bestQ0 = -1, scQ0 = -(1 << 29), kwinQ0 = 0, dirQ0 = 0;
        int do_q0 = f->q_valid && (f->after_eos || f->q_owned);
        int rel0_is_R = (f->g_R[0] > f->g_L[0]);
        for (int k = 0; k < r->n; k++) {
            int s = u_ring_slot(r, k);
            int64_t dist = t - r->pos[s];
            if (dist >= c->W) break;
            if (p1 && r->prev1[s] && (dist < 512 || bestL < 0)) {
                int o1 = u_pop_and(mw, m->codes[p1], m->codes[r->prev1[s]]);
                int req = (dist >= 512) ? (l_thr + 4 * k_scale) : l_thr;
                if (o1 >= req) {
                    int o2 = (p2 && r->prev2[s]) ? u_pop_and(mw, m->codes[p2], m->codes[r->prev2[s]]) : 0;
                    int lv = (o1 - l_thr) * 6 / (m->cb_K + 1 - l_thr) +
                             (o2 >= l_thr ? 7 : 0) + (r->prevtok[s] == l0 ? 2 : 0) -
                             (dist >= 512 ? 3 : 0);
                    if (lv < 0) lv = 0;
                    if (lv > U_LVLS - 1) lv = U_LVLS - 1;
                    if (lv > lvL) { lvL = lv; bestL = s; }
                }
            }
            if (f->med_tree_on && dist < 512) {
                int b = u_pop_and(mw, f->z_med, m->codes[r->tok[s]]);
                if (b > scV) { scV = b; bestV = s; }
            }
            if (do_q0 && r->pos[s] < f->q_min_pos) {
                int kL, kR, self_pen = 0, rel_sc = 0;
                if (use_max_q0) {
                    kL = 0;
                    int lc = r->ln_cnt[s];
                    for (int j = 1; j <= lc && k + j < n_win; j++) if ((int)ov_q0[k + j] > kL) kL = (int)ov_q0[k + j];
                    kR = 0;
                    int rc = r->rn_cnt[s];
                    for (int j = 1; j <= rc && k - j >= 0; j++) if ((int)ov_q0[k - j] > kR) kR = (int)ov_q0[k - j];
                    int self_ov = (int)ov_q0[k];
                    if (self_ov > self_thr) self_pen = (self_ov - self_thr) * 10;
                    if (use_rel0) {
                        int kr = 0;
                        if (rel0_is_R) {
                            for (int j = 1; j <= rc && k - j >= 0; j++) if ((int)ov_rel0[k - j] > kr) kr = (int)ov_rel0[k - j];
                        } else {
                            for (int j = 1; j <= lc && k + j < n_win; j++) if ((int)ov_rel0[k + j] > kr) kr = (int)ov_rel0[k + j];
                        }
                        if (kr > rel_cap) kr = rel_cap;
                        int sr = (int)ov_rel0[k];
                        int sr_pen = (sr > rel_self_thr) ? (sr - rel_self_thr) * 8 : 0;
                        int gdom0 = (f->g_L[0] > f->g_R[0]) ? f->g_L[0] : f->g_R[0];
                        int rw0 = (gdom0 >= 12) ? 12 : 4;
                        rel_sc = rw0 * kr - sr_pen;
                    }
                } else {
                    kL = ukvq_key_norm(m, f->q_work0, r->lkey[s], r->lpop[s]);
                    kR = ukvq_key_norm(m, f->q_work0, r->rkey[s], r->rpop[s]);
                }
                int kV = f->g_val[0] ? u_pop_and(mw, f->Q_val[0], m->codes[r->tok[s]]) : 0;
                /* Full penalty for tf>=3 window boilerplate while keeping tf==2 bridge entities at 0 penalty */
                int tf = c->cache ? (int)r->cntW[(1 << U_DEPTH) - 1 + (int)U_W2LEAF[r->tok[s]]] : 1;
                int tf_pen = (tf > 2) ? ((tf > 5 ? 4 : tf - 1) * tf_mul) : 0;
                int sc = f->g_L[0] * kL + f->g_R[0] * kR + rel_sc + f->g_val[0] * kV - tf_pen - self_pen;
                if (sc > scQ0) {
                    scQ0 = sc; bestQ0 = s;
                    kwinQ0 = (kL > kR) ? kL : kR;
                    dirQ0 = (f->g_R[0] * kR > f->g_L[0] * kL) ? 1 : 0;
                }
            }
        }

        if (bestL >= 0) {
            f->cand_ok[HD_L] = 1; f->cand_tok[HD_L] = r->tok[bestL]; f->lvl[HD_L] = lvL;
            f->l_far = (t - r->pos[bestL] >= 512) ? 1 : 0;
            u_dense_of_code(&m->dense, m->codes[r->tok[bestL]], f->buf_meml);
            f->pl[PL_MEML] = f->buf_meml;
            for (int k = 0; k <= lvL; k++) f->buf_meta[k] = 1U;
        }
        if (bestV >= 0 && scV >= v_thr) {
            f->cand_ok[HD_V] = 1; f->cand_tok[HD_V] = r->tok[bestV];
            int lv = (scV - v_thr) / k_scale;
            f->lvl[HD_V] = lv > U_LVLS - 1 ? U_LVLS - 1 : lv;
            for (int k = 0; k <= f->lvl[HD_V]; k++) f->buf_meta[16 + k] = 1U;
        }
        if (bestQ0 >= 0 && kwinQ0 >= q_min) {
            f->j_slot[0] = bestQ0;
            f->cand_ok[HD_Q0] = 1; f->cand_tok[HD_Q0] = r->tok[bestQ0];
            f->dir_bit[HD_Q0] = dirQ0;
            int lv = (kwinQ0 - q_min) / k_scale + (f->rel_on[0] ? 3 : 0);
            if (lv > U_LVLS - 1) lv = U_LVLS - 1;
            f->lvl[HD_Q0] = lv;
            memcpy(f->z_mem0, m->codes[r->tok[bestQ0]], (size_t)mw * sizeof(uint64_t));
            u_dense_of_code(&m->dense, f->z_mem0, f->buf_memq0);
            f->pl[PL_MEMQ0] = f->buf_memq0;
            for (int k = 0; k <= lv && k < 16; k++) f->buf_meta[32 + k] = 1U;
            if (dirQ0) f->buf_meta[52] = 1U;
        }

        /* Wall-3 Tick 1 (Head Q1, multi-hop chaining at clause boundaries with Inhibition of Return + capped max-nbr Q_rel) */
        if (c->ticks >= 2 && f->after_eos && f->q_valid && bestQ0 >= 0) {
            memcpy(f->q_work1, m->codes[r->tok[bestQ0]], (size_t)mw * sizeof(uint64_t));
            uint64_t r3[U_MAX_MW];
            u_rotL(mw, f->q_work1, r3, 3);
            for (int z = 0; z < mw; z++) f->x_q[1][z] = f->x_q[0][z] | r3[z];
            if (f->q_owned) {
                ukvq_eval_clauses(m, 1, f->qb, f->x_q[1], f->Q_val[1], f->Q_rel[1], &f->rel_on[1],
                                  &f->g_L[1], &f->g_R[1], &f->g_val[1], f->q_fires[1]);
            } else {
                memset(f->Q_val[1], 0, (size_t)mw * sizeof(uint64_t));
                memset(f->Q_rel[1], 0, (size_t)mw * sizeof(uint64_t));
                f->rel_on[1] = 0;
                f->g_L[1] = 8; f->g_R[1] = 4; f->g_val[1] = 0;
                for (int ci = 0; ci < U_QC; ci++) f->q_fires[1][ci] = (ci == 0);
            }
            uint8_t ov_q1[U_MAXW], ov_rel1[U_MAXW];
            int use_rel1 = f->rel_on[1];
            for (int k = 0; k < n_win; k++) {
                int s = u_ring_slot(r, k);
                const uint64_t *cs = m->codes[r->tok[s]];
                ov_q1[k] = (uint8_t)u_pop_and(mw, f->q_work1, cs);
                if (use_rel1) ov_rel1[k] = (uint8_t)u_pop_and(mw, f->Q_rel[1], cs);
            }
            int bestQ1 = -1, scQ1 = -(1 << 29), kwinQ1 = 0, dirQ1 = 0;
            int64_t p0 = r->pos[bestQ0];
            int rel1_is_R = (f->g_R[1] > f->g_L[1]);
            for (int k = 0; k < n_win; k++) {
                int s = u_ring_slot(r, k);
                if (r->pos[s] >= f->q_min_pos) continue;
                int64_t dp = r->pos[s] - p0;
                if (dp >= -U_KVWIN && dp <= U_KVWIN) continue;
                int kL = 0, lc = r->ln_cnt[s];
                for (int j = 1; j <= lc && k + j < n_win; j++) if ((int)ov_q1[k + j] > kL) kL = (int)ov_q1[k + j];
                int kR = 0, rc = r->rn_cnt[s];
                for (int j = 1; j <= rc && k - j >= 0; j++) if ((int)ov_q1[k - j] > kR) kR = (int)ov_q1[k - j];
                int kV = f->g_val[1] ? u_pop_and(mw, f->Q_val[1], m->codes[r->tok[s]]) : 0;
                int self_ov = (int)ov_q1[k];
                int self_pen = (self_ov > self_thr) ? (self_ov - self_thr) * 10 : 0;
                int rel_sc = 0;
                if (use_rel1) {
                    int kr = 0;
                    if (rel1_is_R) {
                        for (int j = 1; j <= rc && k - j >= 0; j++) if ((int)ov_rel1[k - j] > kr) kr = (int)ov_rel1[k - j];
                    } else {
                        for (int j = 1; j <= lc && k + j < n_win; j++) if ((int)ov_rel1[k + j] > kr) kr = (int)ov_rel1[k + j];
                    }
                    if (kr > rel_cap) kr = rel_cap;
                    int sr = (int)ov_rel1[k];
                    int sr_pen = (sr > rel_self_thr) ? (sr - rel_self_thr) * 8 : 0;
                    int gdom1 = (f->g_L[1] > f->g_R[1]) ? f->g_L[1] : f->g_R[1];
                    int rw1 = (gdom1 >= 12) ? 12 : 4;
                    rel_sc = rw1 * kr - sr_pen;
                }
                int sc = f->g_L[1] * kL + f->g_R[1] * kR + rel_sc + f->g_val[1] * kV - self_pen;
                if (sc > scQ1) {
                    scQ1 = sc; bestQ1 = s;
                    kwinQ1 = (kL > kR) ? kL : kR;
                    dirQ1 = (f->g_R[1] * kR > f->g_L[1] * kL) ? 1 : 0;
                }
            }
            if (bestQ1 >= 0 && kwinQ1 >= q_min) {
                f->j_slot[1] = bestQ1;
                f->cand_ok[HD_Q1] = 1; f->cand_tok[HD_Q1] = r->tok[bestQ1];
                f->dir_bit[HD_Q1] = dirQ1;
                int lv = (kwinQ1 - q_min) / k_scale + (f->rel_on[1] ? 3 : 0);
                if (lv > U_LVLS - 1) lv = U_LVLS - 1;
                f->lvl[HD_Q1] = lv;
                u_dense_of_code(&m->dense, m->codes[r->tok[bestQ1]], f->buf_memq1);
                f->pl[PL_MEMQ1] = f->buf_memq1;
                f->buf_meta[53] = 1U;
            }
        }

        if (f->cand_ok[HD_L] && f->cand_tok[HD_L] == l0) f->buf_meta[48] = 1U;
        if (f->cand_ok[HD_L] && f->cand_ok[HD_V] && f->cand_tok[HD_L] == f->cand_tok[HD_V]) f->buf_meta[49] = 1U;
        if (f->cand_ok[HD_Q0] && f->cand_ok[HD_V] && f->cand_tok[HD_Q0] == f->cand_tok[HD_V]) f->buf_meta[50] = 1U;
        if (r->n == 0) f->buf_meta[51] = 1U;
        if (f->after_eos) f->buf_meta[54] = 1U;
        for (int h = 0; h < U_HEADS; h++) if (f->cand_ok[h]) f->cand_leaf[h] = U_W2LEAF[f->cand_tok[h]];
    }

    /* Dedicated Tagged Zero-Collision Occam-Capped Concept-Clause Synthesis Pool:
       ONLY active on structured recurring non-extractive query templates (q_seen >= 12,
       online boilerplate >= 1.25*K bits, confirmed non-extractive etot >= 8 && ehit*12 < etot,
       and a genuine Q0 anchor lvl >= 3). Zero hardcoded words, zero schemas. */
    if (c->use_kv && f->after_eos && f->q_valid && f->q_owned && m->kvq.q_seen[f->qb] >= 12U &&
        f->cand_ok[HD_Q0] && f->lvl[HD_Q0] >= 3 && m->syn.cl) {
        int boiler_pop = u_pop(m->cb_mw, m->kvq.q_boiler[f->qb]);
        int etot = m->Qexact_tot[0][f->qb], ehit = m->Qexact_hit[0][f->qb];
        int structured_non_ext = (boiler_pop >= m->cb_K + (m->cb_K >> 2)) && (etot >= 8 && ehit * 12 < etot);
        if (structured_non_ext) {
            f->syn_on = 1;
            f->syn_b = f->qb;   /* 1:1 private bucket (U_SYN_B == U_QB == 256), zero aliasing */
            int ns = 0;
            /* 1-literal Occam-1 clauses: all active raw concept bits of z_mem0 */
            for (int w = 0; w < m->cb_mw; w++) {
                uint64_t bm = f->z_mem0[w];
                while (bm) {
                    int j = (w << 6) + __builtin_ctzll(bm);
                    bm &= bm - 1ULL;
                    f->syn_ck[ns] = u_mix64(0x5A3E00ULL ^ ((uint64_t)f->qb << 11) ^ (uint64_t)j);
                    f->syn_cl[ns] = -1;
                    ns++;
                }
            }
            /* 2-literal Occam-2 Pure-Tsetlin concept clauses from private USynPool[qb] */
            size_t g0 = (size_t)f->syn_b * U_SYN_C;
            for (int cc = 0; cc < U_SYN_C; cc++) {
                if (usyn_eval(&m->syn.cl[g0 + (size_t)cc], f->z_mem0)) {
                    f->syn_ck[ns] = u_mix64(0x57C1A0ULL ^ ((uint64_t)f->qb << 8) ^ (uint64_t)cc);
                    f->syn_cl[ns] = (int16_t)cc;
                    ns++;
                }
            }
            f->n_syn = ns;
        }
    }

    /* Organ 3: Dual-Key MoE routing + clause evaluation */
    f->ba = m->route[l0] % c->B;
    f->bb = (f->after_eos && f->q_valid) ? (f->qb % c->B) : (m->route[l1] % c->B);
    f->nf = 0;
    for (int tb = 0; tb < 2; tb++) {
        const UPool *p = &m->tab[tb];
        int b = tb == 0 ? f->ba : f->bb;
        size_t g0 = (size_t)b * p->C;
        for (int cc = 0; cc < p->C; cc++) {
            size_t g = g0 + (size_t)cc;
            int fire;
            if (cc == 0) fire = 1;
            else {
                uint16_t ip = p->inc_pos[g], in = p->inc_neg[g];
                if ((ip | in) == 0) continue;
                const uint16_t *sl = p->slot + g * U_SLOTS;
                uint32_t xm = 0;
                for (int l = 0; l < U_SLOTS; l++) xm |= (uint32_t)f->pl[sl[l] >> 9][sl[l] & 511U] << l;
                fire = ((xm & ip) == ip) && ((~xm & in) == in);
            }
            if (fire) {
                f->fired_tab[f->nf] = (uint16_t)tb;
                f->fired_c[f->nf] = (uint16_t)cc;
                f->ck[f->nf] = u_clause_key(tb, b, cc);
                f->nf++;
            }
        }
    }

    /* Space-saving 4-gram (NC) + uncrowded 2-slot skip-bigrams (NC_SKIP) */
    f->nng = 0;
    memset(f->ngk, 0, sizeof(f->ngk));
    if (c->ngram > 0) {
        uint64_t h = 0x4E4752414DULL;
        uint16_t lag[4] = { l0, l1, l2, l3 };
        for (int k = 0; k < c->ngram && k < 4; k++) {
            if (t - k < lo_bound) break;
            h = u_mix64(h ^ ((uint64_t)lag[k] << 8) ^ (uint64_t)(k + 1));
            f->ngk[k] = h; f->nng = k + 1;
        }
        f->ngk[4] = (c->ngram >= 2 && t - 1 >= lo_bound) ? u_mix64(0x534B4950ULL ^ ((uint64_t)l1 << 8)) : 0;
        if (c->use_ctx && !f->after_eos) {
            if (c->ngram >= 3 && t - 2 >= lo_bound)
                f->ngk[5] = u_mix64(0x6A415031ULL ^ ((uint64_t)l2 << 16) ^ (uint64_t)l0);
            uint16_t pc = (m->med.p1 == l0) ? m->med.p2 : m->med.p1;
            if (pc && pc != l0 && pc != l1 && pc != l2)
                f->ngk[6] = u_mix64(0xC07E51ULL ^ ((uint64_t)pc << 16) ^ (uint64_t)l0);
        }
    }
    f->cache_on = c->use_kv && c->cache;
}

static inline int u_nc_gather(const UModel *m, const UFwd *f, int n, int n0[U_NG_SLOTS], int n1[U_NG_SLOTS]) {
    int hi = 0;
    for (int k = 0; k < U_NG_SLOTS; k++) {
        n0[k] = 0; n1[k] = 0;
        if (!f->ngk[k]) continue;
        uint16_t cell = (k >= 5 && m->NC_SKIP) ? m->NC_SKIP[u_ncskip_idx(m, f->ngk[k], n)]
                                               : m->NC[u_nc_idx(m, f->ngk[k], n)];
        if ((cell >> 10) == (uint16_t)(f->ngk[k] >> 58)) { n0[k] = (cell >> 5) & 31; n1[k] = cell & 31; }
        if (k < 4 && n0[k] + n1[k] > 0) hi = k + 1;
    }
    return hi;
}

static inline int u_code_delta(const UModel *m, const uint64_t *code, int d, uint32_t prefix, int n) {
    int mw = m->cb_mw, delta;
    if (d <= U_NSIG_MAXD) {
        delta = u_pop_and(mw, code, U_NSIG[n][1]) - u_pop_and(mw, code, U_NSIG[n][0]);
    } else if (d == 11) {
        uint32_t base = prefix << 2;
        int a0 = u_pop_and(mw, code, m->codes[U_LEAF2W[base]]);
        int a1 = u_pop_and(mw, code, m->codes[U_LEAF2W[base + 1]]);
        int b0 = u_pop_and(mw, code, m->codes[U_LEAF2W[base + 2]]);
        int b1 = u_pop_and(mw, code, m->codes[U_LEAF2W[base + 3]]);
        delta = (b0 > b1 ? b0 : b1) - (a0 > a1 ? a0 : a1);
    } else {
        uint32_t base = prefix << 1;
        delta = u_pop_and(mw, code, m->codes[U_LEAF2W[base + 1]]) -
                u_pop_and(mw, code, m->codes[U_LEAF2W[base]]);
    }
    if (m->cb_K >= 48) delta >>= 1;
    return u_clamp(delta, -16, 16) + 16;
}

static inline int32_t u_node_logit(const UModel *m, const UFwd *f, int d, uint32_t prefix) {
    int n = (1 << d) - 1 + (int)prefix;
    /* Dedicated tagged collision-proof Occam-capped synthesis readout (Ws table):
       once calibrated (>= 8 updates), isolated from global prose NC/W drift */
    if (f->syn_on) {
        int32_t s_syn = 0;
        for (int k = 0; k < f->n_syn; k++) {
            int w = usyn_ws_get(m->syn.Ws, u_wsidx(m, f->syn_ck[k], n), u_wstag(m, f->syn_ck[k], n));
            s_syn += (f->syn_cl[k] == 0) ? (w << 2) : w;
        }
        if (m->q_syn_cnt[f->qb] >= 8U) {
            return (m->cfg.syn_scale * s_syn) >> U_FRAC;
        }
    }

    int rg = f->reg, ur = m->cfg.use_regs;
    int32_t s_loc = 0;
    for (int k = 0; k < f->nf; k++) s_loc += m->W[u_widx(m, f->ck[k], n)];
    int32_t fine = (int32_t)m->bias_base[n] + (ur ? (int32_t)m->bias_reg[rg][n] : 0) + m->cfg.wscale * s_loc;

    if (f->syn_on) {
        int32_t s_syn = 0;
        for (int k = 0; k < f->n_syn; k++) {
            int w = usyn_ws_get(m->syn.Ws, u_wsidx(m, f->syn_ck[k], n), u_wstag(m, f->syn_ck[k], n));
            s_syn += (f->syn_cl[k] == 0) ? (w << 2) : w;
        }
        fine += m->cfg.syn_scale * s_syn;
    }

    /* Copy-pointer heads: token-level Qexact gate cleanly preserves Type 0/1 & silences Type 2 bleed */
    for (int h = 0; h < U_HEADS; h++) {
        if (!f->cand_ok[h]) continue;
        if ((f->cand_leaf[h] >> (U_DEPTH - d)) != prefix) continue;
        int g = (int)m->G_base[h][f->after_eos][f->dir_bit[h]][f->lvl[h]][d] +
                (ur ? (int)m->G[rg][h][f->after_eos][f->dir_bit[h]][f->lvl[h]][d] : 0);
        if (h == HD_L && f->l_far) g >>= 1;
        if (h >= HD_Q0 && f->after_eos && f->q_valid && f->q_owned) {
            int tk = h - HD_Q0, db = f->dir_bit[h];
            int etot = m->Qexact_tot[tk][f->qb], ehit = m->Qexact_hit[tk][f->qb];
            if (etot >= 8 && ehit * 12 < etot) continue;   /* non-extractive opener: silence copy pointer */
            if (m->cfg.ticks >= 2) {
                int otk = 1 - tk;
                int otot = m->Qexact_tot[otk][f->qb], ohit = m->Qexact_hit[otk][f->qb];
                if (etot >= 8 && otot >= 8 && ohit * etot >= 2 * ehit * otot && ohit * 6 >= otot) continue;
            }
            int nh = m->Qhit[tk][f->qb][db][d], nm = m->Qmiss[tk][f->qb][db][d];
            if (nh > nm) {
                int clo = (int)U_CLO[nm][nh] << U_FRAC;
                g += (f->lvl[h] >= 4) ? clo : (clo >> 1);
            }
        }
        fine += u_bit(d, f->cand_leaf[h]) ? g : -g;
    }

    /* Medium-range & document concept-tree guidance (t-1..t-32 & t-33..t-128) */
    if (f->med_tree_on) {
        int idx = u_code_delta(m, f->z_med, d, prefix, n);
        fine += (int32_t)m->MedW_base[d][idx] + (ur ? (int32_t)m->MedW[rg][d][idx] : 0);
    }
    if (f->doc_tree_on) {
        int idx = u_code_delta(m, f->z_doc, d, prefix, n);
        fine += (int32_t)m->DocW_base[d][idx] + (ur ? (int32_t)m->DocW[rg][d][idx] : 0);
    }

    /* Space-saving 4-gram + gap-1 + content-skip PAQ mixer */
    if (m->NC && f->nng) {
        int n0[U_NG_SLOTS], n1[U_NG_SLOTS];
        int hi = u_nc_gather(m, f, n, n0, n1);
        for (int k = 0; k < U_NG_SLOTS; k++) {
            if (!f->ngk[k]) continue;
            int cf = u_qlog(n0[k] + n1[k]);
            int32_t fb = (int32_t)m->NFb_base[hi][k][d][cf] + (ur ? (int32_t)m->NFb[rg][hi][k][d][cf] : 0);
            int32_t fw = (int32_t)m->NFw_base[hi][k][d][cf] + (ur ? (int32_t)m->NFw[rg][hi][k][d][cf] : 0);
            fine += fb + ((fw * U_CLO[n0[k]][n1[k]]) >> 6);
        }
    }

    /* Exact multi-scale KV cache attention: cntL stays fixed at min(W,512) -> zero W=2048 shift;
       pure [512,W) delayed-recall hits (cntL==0 && cntW>0) lift lexical nodes (d>=6) by +50% */
    if (f->cache_on) {
        int ch = (1 << (d + 1)) - 1 + 2 * (int)prefix;
        int cL0 = m->ring.cntL[ch], cL1 = m->ring.cntL[ch + 1];
        int a0 = u_qlog(cL0), a1 = u_qlog(cL1);
        int b0 = u_qlog(m->ring.cntM[ch]), b1 = u_qlog(m->ring.cntM[ch + 1]);
        int c0 = u_qlog(m->ring.cntS[ch]), c1 = u_qlog(m->ring.cntS[ch + 1]);
        int32_t cwL = (int32_t)m->CW_base[0][d][a0][a1] + (ur ? (int32_t)m->CW[rg][0][d][a0][a1] : 0);
        if (m->cfg.W > 512 && d >= 6) {
            int u0 = (a0 == 0 && m->ring.cntW[ch] > 0) ? 1 : a0;
            int u1 = (a1 == 0 && m->ring.cntW[ch + 1] > 0) ? 1 : a1;
            if (u0 != a0 || u1 != a1) {
                int32_t cwU = (int32_t)m->CW_base[0][d][u0][u1] + (ur ? (int32_t)m->CW[rg][0][d][u0][u1] : 0);
                cwL += (d >= 10) ? (((cwU - cwL) * 3) >> 2) : ((cwU - cwL) >> 1);
            }
        }
        fine += cwL;
        fine += (int32_t)m->CW_base[1][d][b0][b1] + (ur ? (int32_t)m->CW[rg][1][d][b0][b1] : 0);
        fine += (int32_t)m->CW_base[2][d][c0][c1] + (ur ? (int32_t)m->CW[rg][2][d][c0][c1] : 0);
    }
    return fine >> U_FRAC;
}

static uint32_t u_score(const UModel *m, const UFwd *f, uint16_t target, int32_t err[U_DEPTH]) {
    uint32_t leaf = U_W2LEAF[target];
    uint32_t bits = 0;
    for (int d = 0; d < U_DEPTH; d++) {
        uint32_t prefix = leaf >> (U_DEPTH - d);
        int q = u_sig(u_node_logit(m, f, d, prefix));
        int y = u_bit(d, leaf);
        int pq = y ? q : 4096 - q;
        bits += U_CE[pq];
        if (err) err[d] = y ? (4096 - q) : -q;
    }
    return bits;
}

/* ---------- local zero-backprop learning ---------- */

static inline uint32_t u_rand12(UModel *m) { return (uint32_t)(xorshift64star(&m->rng) >> 52); }

static inline int u_sr(UModel *m, int32_t e, int mult) {
    int64_t x = (int64_t)e * mult * m->lr16;
    int neg = x < 0;
    uint64_t a = (uint64_t)(neg ? -x : x) >> 4;
    int q = (int)(a >> 12);
    if (u_rand12(m) < (uint32_t)(a & 4095U)) q++;
    return neg ? -q : q;
}

/* Fixed-rate stochastic rounding (immune to 6M-token FineWeb lr_decay for sparse after_eos synthesis) */
static inline int u_sr_const(UModel *m, int32_t e, int mult) {
    int64_t x = (int64_t)e * mult;
    int neg = x < 0;
    uint64_t a = (uint64_t)(neg ? -x : x);
    int q = (int)(a >> 12);
    if (u_rand12(m) < (uint32_t)(a & 4095U)) q++;
    return neg ? -q : q;
}

/* Maturity consolidation gate: once upd >= thresh and consolidate==1, update only 1/32 of steps */
static inline int u_cons_skip(UModel *m, uint16_t *upd, uint16_t thresh) {
    if (!m->cfg.consolidate) return 0;
    if (*upd >= thresh && (xorshift64star(&m->rng) & 31ULL) != 0ULL) return 1;
    if (*upd < 65535U) (*upd)++;
    return 0;
}

static void u_refresh_inc(UPool *p, size_t g) {
    const int8_t *ta = p->ta + g * 2 * U_SLOTS;
    uint16_t ip = 0, in = 0;
    for (int l = 0; l < U_SLOTS; l++) {
        if (ta[l] >= 0) ip |= (uint16_t)(1U << l);
        if (ta[U_SLOTS + l] >= 0) in |= (uint16_t)(1U << l);
    }
    p->inc_pos[g] = ip; p->inc_neg[g] = in;
}

static inline int u_ta_mean_included(const UPool *p, size_t g) {
    const int8_t *ta = p->ta + g * 2 * U_SLOTS;
    int s = 0, n = 0;
    for (int l = 0; l < 2 * U_SLOTS; l++) if (ta[l] >= 0) { s += ta[l]; n++; }
    return n ? s / n : 0;
}

static void u_clause_feedback(UModel *m, const UFwd *f, int tb, int b, int cc, int fired, int32_t h) {
    UPool *p = &m->tab[tb];
    size_t g = (size_t)b * p->C + (size_t)cc;
    int8_t *ta = p->ta + g * 2 * U_SLOTS;
    const uint16_t *sl = p->slot + g * U_SLOTS;
    uint32_t ah = (uint32_t)(h < 0 ? -h : h);
    if (ah > 4095U) ah = 4095U;
    if (u_rand12(m) >= ah) return;
    if (m->cfg.consolidate && p->mature[g] && (xorshift64star(&m->rng) & 31ULL) != 0ULL) return;
    uint32_t xm = 0;
    for (int l = 0; l < U_SLOTS; l++) xm |= (uint32_t)f->pl[sl[l] >> 9][sl[l] & 511U] << l;
    int n_inc = __builtin_popcount((uint32_t)p->inc_pos[g]) + __builtin_popcount((uint32_t)p->inc_neg[g]);
    int cap = (cc > p->C / 2) ? 2 : m->cfg.ta_cap;
    if (fired && h > 0) {
        for (int l = 0; l < 2 * U_SLOTS; l++) {
            int lit = (l < U_SLOTS) ? (int)((xm >> l) & 1U) : (int)(((~xm) >> (l - U_SLOTS)) & 1U);
            if (lit) {
                if (ta[l] >= 0) { if (ta[l] < U_TA_MAX && (xorshift64star(&m->rng) & 1ULL)) ta[l]++; }
                else if (n_inc < cap && (xorshift64star(&m->rng) & 7ULL) == 0ULL) { ta[l]++; if (ta[l] >= 0) n_inc++; }
            } else if (ta[l] > U_TA_MIN && (xorshift64star(&m->rng) & 7ULL) == 0ULL) {
                ta[l]--;
            }
        }
    } else if (fired && h < 0) {
        int cand[2 * U_SLOTS], nc = 0;
        for (int l = 0; l < 2 * U_SLOTS; l++) {
            int lit = (l < U_SLOTS) ? (int)((xm >> l) & 1U) : (int)(((~xm) >> (l - U_SLOTS)) & 1U);
            if (!lit && ta[l] < 0) cand[nc++] = l;
        }
        if (nc > 0 && n_inc < cap + (cc > p->C / 2 ? 0 : 2)) {
            int l = cand[xorshift64star(&m->rng) % (uint64_t)nc];
            ta[l] = (int8_t)(ta[l] + 2 > U_TA_MAX ? U_TA_MAX : ta[l] + 2);
        }
    } else if (!fired && h > 0) {
        int cand[2 * U_SLOTS], nc = 0;
        for (int l = 0; l < 2 * U_SLOTS; l++) {
            int lit = (l < U_SLOTS) ? (int)((xm >> l) & 1U) : (int)(((~xm) >> (l - U_SLOTS)) & 1U);
            if (!lit && ta[l] >= 0) cand[nc++] = l;
        }
        if (nc > 0 && n_inc > 1) {
            int l = cand[xorshift64star(&m->rng) % (uint64_t)nc];
            ta[l] = (int8_t)(ta[l] - 2 < U_TA_MIN ? U_TA_MIN : ta[l] - 2);
        }
    }
    u_refresh_inc(p, g);
    if (p->upd[g] < 65535U) p->upd[g]++;
    if (m->cfg.consolidate && !p->mature[g] && p->upd[g] >= (uint16_t)m->cfg.cons_min_upd &&
        u_ta_mean_included(p, g) >= m->cfg.cons_thresh) p->mature[g] = 1U;
}

/* Occam-capped (max_inc <= 2) positive-literal Tsetlin feedback on USynPool */
static void usyn_clause_feedback(UModel *m, const UFwd *f, int cc, int fired, int32_t h) {
    if (cc <= 0) return;
    size_t g = (size_t)f->syn_b * U_SYN_C + (size_t)cc;
    USynClause *cl = &m->syn.cl[g];
    if (m->cfg.consolidate && cl->mature && (xorshift64star(&m->rng) & 31ULL) != 0ULL) return;
    uint32_t ah = (uint32_t)(h < 0 ? -h : h);
    if (ah > 4095U) ah = 4095U;
    if (u_rand12(m) >= ah) return;
    int n_inc = __builtin_popcount((unsigned)cl->inc_mask);
    if (fired && h > 0) {
        for (int l = 0; l < U_SYN_LITS; l++) {
            int b = (int)((f->z_mem0[cl->lit[l] >> 6] >> (cl->lit[l] & 63)) & 1ULL);
            if (b) {
                if (cl->ta[l] >= 0) { if (cl->ta[l] < U_TA_MAX) cl->ta[l]++; }
                else if (n_inc < U_SYN_CAP && (xorshift64star(&m->rng) & 3ULL) == 0ULL) {
                    cl->ta[l]++; if (cl->ta[l] >= 0) n_inc++;
                }
            } else if (cl->ta[l] > U_TA_MIN && (xorshift64star(&m->rng) & 7ULL) == 0ULL) {
                cl->ta[l]--;
            }
        }
    } else if (fired && h < 0 && n_inc < U_SYN_CAP) {
        int cand[U_SYN_LITS], nc = 0;
        for (int l = 0; l < U_SYN_LITS; l++) {
            int b = (int)((f->z_mem0[cl->lit[l] >> 6] >> (cl->lit[l] & 63)) & 1ULL);
            if (!b && cl->ta[l] < 0) cand[nc++] = l;
        }
        if (nc > 0) {
            int l = cand[xorshift64star(&m->rng) % (uint64_t)nc];
            cl->ta[l] = (int8_t)(cl->ta[l] + 2 > U_TA_MAX ? U_TA_MAX : cl->ta[l] + 2);
        }
    } else if (!fired && h > 0 && n_inc > 1) {
        int cand[U_SYN_LITS], nc = 0;
        for (int l = 0; l < U_SYN_LITS; l++) {
            int b = (int)((f->z_mem0[cl->lit[l] >> 6] >> (cl->lit[l] & 63)) & 1ULL);
            if (!b && cl->ta[l] >= 0) cand[nc++] = l;
        }
        if (nc > 0) {
            int l = cand[xorshift64star(&m->rng) % (uint64_t)nc];
            cl->ta[l] = (int8_t)(cl->ta[l] - 2 < U_TA_MIN ? U_TA_MIN : cl->ta[l] - 2);
        }
    }
    uint8_t mask = 0;
    for (int l = 0; l < U_SYN_LITS; l++) if (cl->ta[l] >= 0) mask |= (uint8_t)(1U << l);
    cl->inc_mask = mask;
    if (cl->upd < 65535U) cl->upd++;
    if (m->cfg.consolidate && !cl->mature && cl->upd >= 64U) cl->mature = 1U;
}

/* Wall-3 tagged bucket claim + online boilerplate tracker (0 hardcoded words) */
static int ukvq_claim_and_boiler(UModel *m, int qb, uint32_t qtag, const uint16_t *q_arr, int q_len) {
    UKVQ *q = &m->kvq;
    const int M = m->cb_M, mw = m->cb_mw;
    if (q->q_tag[qb] != qtag) {
        if (q->q_seen[qb] >= 16U) return 0;
        q->q_tag[qb] = qtag;
        q->q_seen[qb] = 0;
        memset(q->q_bit_cnt + (size_t)qb * (size_t)M, 0, (size_t)M);
        memset(q->q_boiler[qb], 0, (size_t)mw * sizeof(uint64_t));
        for (int tk = 0; tk < U_QTICKS; tk++) {
            int base_c = (tk * U_QB + qb) * U_QC;
            memset(q->W_val + (size_t)(tk * U_QB + qb) * (size_t)M, 0, (size_t)M);
            memset(q->W_rel + (size_t)(tk * U_QB + qb) * (size_t)M, 0, (size_t)M);
            memset(q->W_mode + (size_t)base_c * 3, 0, (size_t)U_QC * 3);
            memset(m->Qhit[tk][qb], 0, sizeof(m->Qhit[tk][qb]));
            memset(m->Qmiss[tk][qb], 0, sizeof(m->Qmiss[tk][qb]));
            m->Qexact_hit[tk][qb] = 0;
            m->Qexact_tot[tk][qb] = 0;
        }
        m->q_syn_cnt[qb] = 0;
    }
    if (q->q_seen[qb] >= 200U || (m->cfg.consolidate && q->q_seen[qb] >= 128U)) return 1;
    uint64_t q_or[U_MAX_MW];
    memset(q_or, 0, (size_t)mw * sizeof(uint64_t));
    for (int i = 0; i < q_len; i++) {
        uint16_t w = q_arr[i];
        if (w >= U_STOP && w != 1U) for (int z = 0; z < mw; z++) q_or[z] |= m->codes[w][z];
    }
    q->q_seen[qb]++;
    uint32_t seen = q->q_seen[qb];
    uint32_t thresh = (seen * 9U) / 10U;
    uint8_t *cnt = q->q_bit_cnt + (size_t)qb * (size_t)M;
    memset(q->q_boiler[qb], 0, (size_t)mw * sizeof(uint64_t));
    for (int j = 0; j < M; j++) {
        if ((q_or[j >> 6] >> (j & 63)) & 1ULL) if (cnt[j] < 250U) cnt[j]++;
        if (seen >= 10U && (uint32_t)cnt[j] > thresh) q->q_boiler[qb][j >> 6] |= 1ULL << (j & 63);
    }
    return 1;
}

/* Local first-order zero-backprop update for one Wall-3 query tick (value + directional relation key) */
static void ukvq_train_tick(UModel *m, int tick, int qb, const uint64_t *x_q,
                            const uint64_t *q_work, const uint64_t *Q_val,
                            int gL, int gR, int gV, const uint8_t fires[U_QC], int s_target, int s_pred) {
    const URing *r = &m->ring;
    const int M = m->cb_M, mw = m->cb_mw;
    const uint64_t *v_star = m->codes[r->tok[s_target]];
    int tL = ukvq_key_norm(m, q_work, r->lkey[s_target], r->lpop[s_target]);
    int tR = ukvq_key_norm(m, q_work, r->rkey[s_target], r->rpop[s_target]);
    int tV = u_pop_and(mw, Q_val, v_star);
    int pL = (s_pred >= 0) ? ukvq_key_norm(m, q_work, r->lkey[s_pred], r->lpop[s_pred]) : 0;
    int pR = (s_pred >= 0) ? ukvq_key_norm(m, q_work, r->rkey[s_pred], r->rpop[s_pred]) : 0;
    int pV = (s_pred >= 0) ? u_pop_and(mw, Q_val, m->codes[r->tok[s_pred]]) : 0;
    int sc_t = gL * tL + gR * tR + gV * tV;
    int sc_p = (s_pred >= 0) ? (gL * pL + gR * pR + gV * pV) : 0;
    int margin = (m->cb_K >= 48) ? 48 : 24;
    int mviol = (s_pred != s_target || sc_t <= sc_p + margin);
    int dL = mviol ? ((tL > pL) ? 1 : (tL < pL ? -1 : 0)) : 0;
    int dR = mviol ? ((tR > pR) ? 1 : (tR < pR ? -1 : 0)) : 0;
    int dV = mviol ? ((tV > pV) ? 1 : (tV < pV ? -1 : 0)) : 0;
    int dt = (m->cb_K >= 48) ? 4 : 2;
    if (dL == 0 && dR == 0) { if (tL > tR + dt) { dL = 1; dR = -1; } else if (tR > tL + dt) { dR = 1; dL = -1; } }

    int base_c = (tick * U_QB + qb) * U_QC;
    /* Update learned per-bucket value (W_val) and directional predicate/relation key (W_rel) */
    UKVQClause *cl0 = &m->kvq.cl[base_c];
    if (!(m->cfg.consolidate && cl0->mature && (xorshift64star(&m->rng) & 31ULL) != 0ULL)) {
        size_t boff = (size_t)(tick * U_QB + qb) * (size_t)M;
        int8_t *wv = m->kvq.W_val + boff;
        int8_t *wr = m->kvq.W_rel + boff;
        int rel_is_R = (tR > tL) || (tR == tL && gR > gL);
        const uint64_t *rel_pos = rel_is_R ? r->rkey[s_target] : r->lkey[s_target];
        for (int w = 0; w < mw; w++) {
            uint64_t bm = v_star[w];
            while (bm) {
                int j = (w << 6) + __builtin_ctzll(bm);
                bm &= bm - 1ULL;
                if (wv[j] < 120) wv[j] = (int8_t)(wv[j] + 2);
            }
            bm = rel_pos[w] & ~q_work[w];
            while (bm) {
                int j = (w << 6) + __builtin_ctzll(bm);
                bm &= bm - 1ULL;
                if (wr[j] < 120) wr[j] = (int8_t)(wr[j] + 2);
            }
        }
        if (s_pred >= 0 && s_pred != s_target) {
            const uint64_t *v_neg = m->codes[r->tok[s_pred]];
            const uint64_t *rel_neg = rel_is_R ? r->rkey[s_pred] : r->lkey[s_pred];
            for (int w = 0; w < mw; w++) {
                uint64_t bm = v_neg[w] & ~v_star[w];
                while (bm) {
                    int j = (w << 6) + __builtin_ctzll(bm);
                    bm &= bm - 1ULL;
                    if (wv[j] > -120) wv[j] = (int8_t)(wv[j] - 2);
                }
                bm = rel_neg[w] & ~rel_pos[w];
                while (bm) {
                    int j = (w << 6) + __builtin_ctzll(bm);
                    bm &= bm - 1ULL;
                    if (wr[j] > -120) wr[j] = (int8_t)(wr[j] - 2);
                }
            }
        }
        int n_neg = M / 4;
        for (int k = 0; k < n_neg; k++) {
            int j = (int)(xorshift64star(&m->rng) & (uint64_t)(M - 1));
            if (((v_star[j >> 6] >> (j & 63)) & 1ULL) == 0ULL) {
                if (wv[j] > -120) wv[j]--;
            }
            if ((((rel_pos[j >> 6] & ~q_work[j >> 6]) >> (j & 63)) & 1ULL) == 0ULL) {
                if (wr[j] > -120) wr[j]--;
            }
        }
    }

    for (int ci = 0; ci < U_QC; ci++) {
        if (!fires[ci]) continue;
        int c = base_c + ci;
        UKVQClause *cl = &m->kvq.cl[c];
        if (m->cfg.consolidate && cl->mature && (xorshift64star(&m->rng) & 31ULL) != 0ULL) continue;
        int8_t *wm = m->kvq.W_mode + (size_t)c * 3;
        wm[0] = (int8_t)u_clamp(wm[0] + dL, -64, 64);
        wm[1] = (int8_t)u_clamp(wm[1] + dR, -64, 64);
        wm[2] = (int8_t)u_clamp(wm[2] + dV, -64, 64);
        if (ci > 0) {
            for (int l = 0; l < U_QLIT; l++) {
                int b = (int)((x_q[cl->lit_idx[l] >> 6] >> (cl->lit_idx[l] & 63)) & 1ULL);
                if (b) {
                    if (cl->ta_pos[l] >= 0) { if (cl->ta_pos[l] < U_QTA_MAX) cl->ta_pos[l]++; }
                    else if (cl->n_inc < U_QMAXINC && (xorshift64star(&m->rng) & 7ULL) == 0ULL) cl->ta_pos[l]++;
                    if (cl->ta_neg[l] > U_QTA_MIN && (xorshift64star(&m->rng) & 3ULL) == 0ULL) cl->ta_neg[l]--;
                } else {
                    if (cl->ta_neg[l] >= 0) { if (cl->ta_neg[l] < U_QTA_MAX) cl->ta_neg[l]++; }
                    else if (cl->n_inc < U_QMAXINC && (xorshift64star(&m->rng) & 7ULL) == 0ULL) cl->ta_neg[l]++;
                    if (cl->ta_pos[l] > U_QTA_MIN && (xorshift64star(&m->rng) & 3ULL) == 0ULL) cl->ta_pos[l]--;
                }
            }
            ukvq_rebuild_pre4(cl);
        }
        if (cl->upd < 65535U) cl->upd++;
        if (m->cfg.consolidate && !cl->mature && cl->upd >= 64U) cl->mature = 1U;
    }
}

static void u_learn_kvq(UModel *m, const UFwd *f, uint16_t y, int64_t t) {
    if (!m->cfg.use_kv || !f->q_valid || !f->after_eos) return;
    int owned = (f->q_len >= 2) ? ukvq_claim_and_boiler(m, f->qb, f->qtag, f->q_arr, f->q_len) : f->q_owned;
    if (!owned || y < U_STOP || y == 1U) return;
    const URing *r = &m->ring;
    const int mw = m->cb_mw;
    const int k_scale = (m->cb_K >= 48) ? 2 : 1;
    const int direct_thr = 7 * k_scale;
    const int chain_thr = 6 * k_scale;
    const int self_rej = (m->cb_K * 5) / 16;   /* 10 at K=32, 20 at K=64 */

    /* Single-pass overlap cache ov_q[k] for exact max-neighbor target discovery (0 OR-blur) */
    uint8_t ov_q[U_MAXW];
    int n_win = 0;
    for (int k = 0; k < r->n; k++) {
        int s = u_ring_slot(r, k);
        if (t - r->pos[s] >= m->cfg.W) break;
        ov_q[k] = (uint8_t)u_pop_and(mw, f->q_work0, m->codes[r->tok[s]]);
        n_win = k + 1;
    }

    /* Case A: exact earlier occurrence of y in the ring before the query clause */
    int s_star = -1, k_star = -1, best_direct = -1;
    for (int k = 0; k < n_win; k++) {
        int s = u_ring_slot(r, k);
        if (r->pos[s] >= f->q_min_pos) continue;
        if (r->tok[s] == y) {
            int dm = 0;
            for (int j = 1; j <= r->ln_cnt[s] && k + j < n_win; j++) if ((int)ov_q[k + j] > dm) dm = (int)ov_q[k + j];
            for (int j = 1; j <= r->rn_cnt[s] && k - j >= 0; j++) if ((int)ov_q[k - j] > dm) dm = (int)ov_q[k - j];
            if (dm > best_direct) { best_direct = dm; s_star = s; k_star = k; }
        }
    }
    if (s_star >= 0) {
        int use_chain = 0;
        int s_mid = -1, best_ch = 0, bm_q = 0, bm_s = 0;
        if (m->cfg.ticks >= 2 && best_direct < direct_thr + 14 * k_scale) {
            int64_t ps = r->pos[s_star];
            /* Collect exact neighbor codes around s_star (<= 8 slots, zero OR-blur) */
            uint16_t snbr[2 * U_KVWIN];
            int n_sn = 0;
            for (int j = 1; j <= r->ln_cnt[s_star] && k_star + j < n_win; j++)
                snbr[n_sn++] = r->tok[u_ring_slot(r, k_star + j)];
            for (int j = 1; j <= r->rn_cnt[s_star] && k_star - j >= 0; j++)
                snbr[n_sn++] = r->tok[u_ring_slot(r, k_star - j)];
            for (int k = 0; k < n_win; k++) {
                int s = u_ring_slot(r, k);
                if (r->pos[s] >= f->q_min_pos) continue;
                int64_t dp = r->pos[s] - ps;
                if (dp >= -U_KVWIN && dp <= U_KVWIN) continue;
                int oq = 0;
                for (int j = 1; j <= r->ln_cnt[s] && k + j < n_win; j++) if ((int)ov_q[k + j] > oq) oq = (int)ov_q[k + j];
                for (int j = 1; j <= r->rn_cnt[s] && k - j >= 0; j++) if ((int)ov_q[k - j] > oq) oq = (int)ov_q[k - j];
                if (oq < chain_thr) continue;
                int os = 0;
                const uint64_t *cs = m->codes[r->tok[s]];
                for (int j = 0; j < n_sn; j++) {
                    int o = u_pop_and(mw, cs, m->codes[snbr[j]]);
                    if (o > os) os = o;
                }
                if (os < chain_thr) continue;
                int sc = oq * os;
                if (sc > best_ch) { best_ch = sc; s_mid = s; bm_q = oq; bm_s = os; }
            }
            int ch_min = bm_q < bm_s ? bm_q : bm_s;
            if (s_mid >= 0 && bm_q >= chain_thr && bm_s >= chain_thr &&
                (best_direct < direct_thr || ch_min > best_direct + 2 * k_scale)) {
                use_chain = 1;
            }
        }
        if (use_chain) {
            ukvq_train_tick(m, 0, f->qb, f->x_q[0], f->q_work0, f->Q_val[0],
                            f->g_L[0], f->g_R[0], f->g_val[0], f->q_fires[0], s_mid, f->j_slot[0]);
            uint64_t x1[U_MAX_MW], r3[U_MAX_MW], qv1[U_MAX_MW], qr1[U_MAX_MW];
            u_rotL(mw, m->codes[r->tok[s_mid]], r3, 3);
            for (int z = 0; z < mw; z++) x1[z] = f->x_q[0][z] | r3[z];
            int gL1, gR1, gV1, ro1;
            uint8_t f1[U_QC];
            ukvq_eval_clauses(m, 1, f->qb, x1, qv1, qr1, &ro1, &gL1, &gR1, &gV1, f1);
            ukvq_train_tick(m, 1, f->qb, x1, m->codes[r->tok[s_mid]], qv1, gL1, gR1, gV1, f1, s_star, f->j_slot[1]);
        } else if (best_direct >= direct_thr) {
            ukvq_train_tick(m, 0, f->qb, f->x_q[0], f->q_work0, f->Q_val[0],
                            f->g_L[0], f->g_R[0], f->g_val[0], f->q_fires[0], s_star, f->j_slot[0]);
        }
        return;
    }

    /* Case B (non-extractive semantic anchor discovery — 0 schemas, 0 hardcoded words) */
    int s_sem = -1, best_sc = -(1 << 28);
    for (int k = 0; k < n_win; k++) {
        int s = u_ring_slot(r, k);
        if (r->pos[s] >= f->q_min_pos) continue;
        int dm = 0;
        for (int j = 1; j <= r->ln_cnt[s] && k + j < n_win; j++) if ((int)ov_q[k + j] > dm) dm = (int)ov_q[k + j];
        for (int j = 1; j <= r->rn_cnt[s] && k - j >= 0; j++) if ((int)ov_q[k - j] > dm) dm = (int)ov_q[k - j];
        if (dm < direct_thr) continue;
        int self_ov = (int)ov_q[k];
        if (self_ov >= self_rej) continue;
        int tf = m->cfg.cache ? (int)r->cntW[(1 << U_DEPTH) - 1 + (int)U_W2LEAF[r->tok[s]]] : 1;
        if (tf >= 3) continue;
        int ov_y = u_pop_and(mw, m->codes[r->tok[s]], m->codes[y]);
        int sc = 3 * dm + 4 * ov_y + (int)U_IDF[r->tok[s]] * k_scale - 2 * self_ov;
        if (sc > best_sc) { best_sc = sc; s_sem = s; }
    }
    if (s_sem >= 0) {
        ukvq_train_tick(m, 0, f->qb, f->x_q[0], f->q_work0, f->Q_val[0],
                        f->g_L[0], f->g_R[0], f->g_val[0], f->q_fires[0], s_sem, f->j_slot[0]);
    }
}

static void u_learn(UModel *m, const UFwd *f, uint16_t target, const int32_t err[U_DEPTH], int64_t t) {
    uint32_t leaf = U_W2LEAF[target];
    int rg = f->reg, ur = m->cfg.use_regs;
    int rdiv = m->cfg.consolidate ? 1 : 2;  /* full-speed adaptation in fresh domain registers under consolidate=1 */
    int raw_lv0 = f->lvl[HD_Q0] - (f->rel_on[0] ? 3 : 0);
    int syn_train = f->syn_on && (m->q_syn_cnt[f->qb] < 16U || raw_lv0 >= 3);
    int syn_only = (f->syn_on && m->q_syn_cnt[f->qb] >= 8U);
    int helpful[2 * U_MAXC + 16];
    if (!syn_only) memset(helpful, 0, (size_t)f->nf * sizeof(int));
    int syn_help[U_MAX_K + U_SYN_C + 8];
    if (syn_train) memset(syn_help, 0, (size_t)f->n_syn * sizeof(int));

    /* Update token-level exact-copy statistics once per query encounter (extractive vs synthesis detector) */
    if (m->cfg.use_kv && f->after_eos && f->q_valid && f->q_owned) {
        for (int tk = 0; tk < U_QTICKS; tk++) {
            int h = HD_Q0 + tk;
            if (!f->cand_ok[h]) continue;
            int tot = m->Qexact_tot[tk][f->qb], hit = m->Qexact_hit[tk][f->qb];
            if (!m->cfg.consolidate || tot < 48 || (xorshift64star(&m->rng) & 31ULL) == 0ULL) {
                tot++;
                if (f->cand_tok[h] == target) hit++;
                if (tot >= 120) { tot >>= 1; hit >>= 1; }
                m->Qexact_tot[tk][f->qb] = (uint8_t)tot;
                m->Qexact_hit[tk][f->qb] = (uint8_t)hit;
            }
        }
    }

    for (int d = 0; d < U_DEPTH; d++) {
        int n = u_node(d, leaf);
        int32_t e = err[d];

        /* Dedicated tagged collision-proof synthesis weights Ws (clean high-confidence anchor training) */
        if (f->syn_on) {
            if (syn_train) {
                int skip_syn = (m->cfg.consolidate && f->q_owned && m->kvq.q_seen[f->qb] >= 96U &&
                                (xorshift64star(&m->rng) & 31ULL) != 0ULL);
                int sstep = (m->cfg.syn_step * 128) / (128 + (int)m->q_syn_cnt[f->qb]);
                if (sstep < 3) sstep = 3;
                for (int k = 0; k < f->n_syn; k++) {
                    uint32_t wi = u_wsidx(m, f->syn_ck[k], n);
                    uint8_t  tg = u_wstag(m, f->syn_ck[k], n);
                    int w = usyn_ws_get(m->syn.Ws, wi, tg);
                    syn_help[k] += (w > 0) ? e : (w < 0 ? -e : 0);
                    if (skip_syn) continue;
                    int mult = (f->syn_cl[k] == 0) ? 48 : 24;   /* faster convergence on frame prior cc==0 */
                    int dw = u_sr_const(m, (int32_t)(((int64_t)e * sstep * mult) / (f->n_syn + 8)), 1);
                    if (dw) usyn_ws_upd(m->syn.Ws, wi, tg, dw, &m->rng);
                }
            }
            if (syn_only) continue;
        }

        for (int k = 0; k < f->nf; k++) {
            uint32_t wi = u_widx(m, f->ck[k], n);
            int w = m->W[wi];
            helpful[k] += (w > 0) ? e : (w < 0 ? -e : 0);
            int tb = f->fired_tab[k];
            if (m->cfg.consolidate && tb < 2) {
                size_t g = (size_t)(tb == 0 ? f->ba : f->bb) * m->tab[tb].C + f->fired_c[k];
                if (m->tab[tb].mature[g] && (xorshift64star(&m->rng) & 31ULL) != 0ULL) continue;
            }
            int dw = m->cfg.wnorm ? u_sr(m, (int32_t)(((int64_t)e * m->cfg.wstep * 16) / f->nf), 1)
                                  : u_sr(m, e, m->cfg.wstep);
            if (dw) m->W[wi] = (int8_t)u_clamp(w + dw, -127, 127);
        }

        /* Base (tight lock) + Register-Residual (2048/4096 lock: optimal retention + fresh-register plasticity) */
        if (!u_cons_skip(m, &m->bias_base_upd[n], 128U))
            m->bias_base[n] = (int16_t)u_clamp(m->bias_base[n] + u_sr(m, e, m->cfg.bstep), -U_FMAX, U_FMAX);
        if (ur && !u_cons_skip(m, &m->bias_upd[rg][n], 2048U))
            m->bias_reg[rg][n] = (int16_t)u_clamp(m->bias_reg[rg][n] + u_sr(m, e, m->cfg.bstep / rdiv), -U_FMAX, U_FMAX);

        for (int h = 0; h < U_HEADS; h++) {
            if (!f->cand_ok[h]) continue;
            if ((f->cand_leaf[h] >> (U_DEPTH - d)) != (leaf >> (U_DEPTH - d))) continue;
            int update_g = 1;
            if (h >= HD_Q0 && f->after_eos && f->q_valid && f->q_owned) {
                int tk = h - HD_Q0, db = f->dir_bit[h];
                int etot = m->Qexact_tot[tk][f->qb], ehit = m->Qexact_hit[tk][f->qb];
                if (etot >= 8 && ehit * 12 < etot) update_g = 0;
                if (m->cfg.ticks >= 2) {
                    int otk = 1 - tk;
                    int otot = m->Qexact_tot[otk][f->qb], ohit = m->Qexact_hit[otk][f->qb];
                    if (etot >= 8 && otot >= 8 && ohit * etot >= 2 * ehit * otot && ohit * 6 >= otot) update_g = 0;
                }
                int nh = m->Qhit[tk][f->qb][db][d], nm = m->Qmiss[tk][f->qb][db][d];
                if (!m->cfg.consolidate || nh + nm < 24 || (xorshift64star(&m->rng) & 31ULL) == 0ULL) {
                    if (u_bit(d, f->cand_leaf[h]) == u_bit(d, leaf)) nh++; else nm++;
                    if (nh > 31 || nm > 31) { nh = (nh + 1) >> 1; nm = (nm + 1) >> 1; }
                    m->Qhit[tk][f->qb][db][d] = (uint8_t)nh;
                    m->Qmiss[tk][f->qb][db][d] = (uint8_t)nm;
                }
            }
            if (update_g) {
                int cdir = u_bit(d, f->cand_leaf[h]) ? 1 : -1;
                if (!u_cons_skip(m, &m->G_base_upd[h][f->after_eos][f->dir_bit[h]][f->lvl[h]], 256U)) {
                    int16_t *gp = &m->G_base[h][f->after_eos][f->dir_bit[h]][f->lvl[h]][d];
                    *gp = (int16_t)u_clamp(*gp + cdir * u_sr(m, e, m->cfg.gstep), -U_FMAX, U_FMAX);
                }
                if (ur && !u_cons_skip(m, &m->G_upd[rg][h][f->after_eos][f->dir_bit[h]][f->lvl[h]], 4096U)) {
                    int16_t *gp = &m->G[rg][h][f->after_eos][f->dir_bit[h]][f->lvl[h]][d];
                    *gp = (int16_t)u_clamp(*gp + cdir * u_sr(m, e, m->cfg.gstep / rdiv), -U_FMAX, U_FMAX);
                }
            }
        }

        if (f->med_tree_on) {
            int idx = u_code_delta(m, f->z_med, d, leaf >> (U_DEPTH - d), n);
            if (!u_cons_skip(m, &m->Med_base_upd[d][idx], 256U))
                m->MedW_base[d][idx] = (int16_t)u_clamp(m->MedW_base[d][idx] + u_sr(m, e, m->cfg.gstep), -U_FMAX, U_FMAX);
            if (ur && !u_cons_skip(m, &m->Med_upd[rg][d][idx], 4096U))
                m->MedW[rg][d][idx] = (int16_t)u_clamp(m->MedW[rg][d][idx] + u_sr(m, e, m->cfg.gstep / rdiv), -U_FMAX, U_FMAX);
        }
        if (f->doc_tree_on) {
            int idx = u_code_delta(m, f->z_doc, d, leaf >> (U_DEPTH - d), n);
            if (!u_cons_skip(m, &m->Doc_base_upd[d][idx], 256U))
                m->DocW_base[d][idx] = (int16_t)u_clamp(m->DocW_base[d][idx] + u_sr(m, e, m->cfg.gstep), -U_FMAX, U_FMAX);
            if (ur && !u_cons_skip(m, &m->Doc_upd[rg][d][idx], 4096U))
                m->DocW[rg][d][idx] = (int16_t)u_clamp(m->DocW[rg][d][idx] + u_sr(m, e, m->cfg.gstep / rdiv), -U_FMAX, U_FMAX);
        }

        if (m->NC && f->nng) {
            int y = u_bit(d, leaf);
            int g0[U_NG_SLOTS], g1[U_NG_SLOTS];
            int hi = u_nc_gather(m, f, n, g0, g1);
            for (int k = 0; k < U_NG_SLOTS; k++) {
                if (!f->ngk[k]) continue;
                int n0 = g0[k], n1 = g1[k];
                int cf = u_qlog(n0 + n1);
                if (!u_cons_skip(m, &m->NF_base_upd[hi][k][d][cf], 256U)) {
                    int16_t *fb = &m->NFb_base[hi][k][d][cf], *fw = &m->NFw_base[hi][k][d][cf];
                    *fb = (int16_t)u_clamp(*fb + u_sr(m, e, m->cfg.nfstep), -U_FMAX, U_FMAX);
                    *fw = (int16_t)u_clamp(*fw + u_sr(m, (int32_t)(((int64_t)e * U_CLO[n0][n1]) >> 6), m->cfg.nfstep), -32000, 32000);
                }
                if (ur && !u_cons_skip(m, &m->NF_upd[rg][hi][k][d][cf], 4096U)) {
                    int16_t *fb = &m->NFb[rg][hi][k][d][cf], *fw = &m->NFw[rg][hi][k][d][cf];
                    *fb = (int16_t)u_clamp(*fb + u_sr(m, e, m->cfg.nfstep / rdiv), -U_FMAX, U_FMAX);
                    *fw = (int16_t)u_clamp(*fw + u_sr(m, (int32_t)(((int64_t)e * U_CLO[n0][n1]) >> 6), m->cfg.nfstep / rdiv), -32000, 32000);
                }
                uint16_t *tbl = (k >= 5 && m->NC_SKIP) ? m->NC_SKIP : m->NC;
                uint32_t ci = (k >= 5 && m->NC_SKIP) ? u_ncskip_idx(m, f->ngk[k], n) : u_nc_idx(m, f->ngk[k], n);
                uint16_t cell = tbl[ci], chk = (uint16_t)(f->ngk[k] >> 58);
                if ((cell >> 10) != chk) {
                    int r0 = (cell >> 5) & 31, r1 = cell & 31;
                    int tot = r0 + r1;
                    int diff = (r1 > r0) ? (r1 - r0) : (r0 - r1);
                    if (m->cfg.consolidate) {
                        /* Protect all informative cells (tot>=3 or pure 2:0/0:2); recycle only 1:1 noise & singletons */
                        if (tot >= 3 || (tot == 2 && diff == 2)) continue;
                    } else if (tot > 1) {
                        if ((u_rand12(m) & 3U) == 0U)
                            tbl[ci] = (uint16_t)((cell & 0xFC00U) | ((uint16_t)(r0 >> 1) << 5) | (uint16_t)(r1 >> 1));
                        continue;
                    }
                    n0 = 0; n1 = 0;
                } else if (m->cfg.consolidate && (n0 + n1 >= 16) && (xorshift64star(&m->rng) & 31ULL) != 0ULL) {
                    continue;
                }
                if (y) n1++; else n0++;
                if (n0 > 31 || n1 > 31) { n0 = (n0 + 1) >> 1; n1 = (n1 + 1) >> 1; }
                tbl[ci] = (uint16_t)((chk << 10) | ((uint16_t)n0 << 5) | (uint16_t)n1);
            }
        }

        if (f->cache_on) {
            int ch = (1 << (d + 1)) - 1 + 2 * (int)(leaf >> (U_DEPTH - d));
            int a0 = u_qlog(m->ring.cntL[ch]), a1 = u_qlog(m->ring.cntL[ch + 1]);
            int b0 = u_qlog(m->ring.cntM[ch]), b1 = u_qlog(m->ring.cntM[ch + 1]);
            int c0 = u_qlog(m->ring.cntS[ch]), c1 = u_qlog(m->ring.cntS[ch + 1]);
            if (!u_cons_skip(m, &m->CW_base_upd[0][d][a0][a1], 256U))
                m->CW_base[0][d][a0][a1] = (int16_t)u_clamp(m->CW_base[0][d][a0][a1] + u_sr(m, e, m->cfg.gstep), -U_FMAX, U_FMAX);
            if (!u_cons_skip(m, &m->CW_base_upd[1][d][b0][b1], 256U))
                m->CW_base[1][d][b0][b1] = (int16_t)u_clamp(m->CW_base[1][d][b0][b1] + u_sr(m, e, m->cfg.gstep), -U_FMAX, U_FMAX);
            if (!u_cons_skip(m, &m->CW_base_upd[2][d][c0][c1], 256U))
                m->CW_base[2][d][c0][c1] = (int16_t)u_clamp(m->CW_base[2][d][c0][c1] + u_sr(m, e, m->cfg.gstep), -U_FMAX, U_FMAX);
            if (ur) {
                if (!u_cons_skip(m, &m->CW_upd[rg][0][d][a0][a1], 4096U))
                    m->CW[rg][0][d][a0][a1] = (int16_t)u_clamp(m->CW[rg][0][d][a0][a1] + u_sr(m, e, m->cfg.gstep / rdiv), -U_FMAX, U_FMAX);
                if (!u_cons_skip(m, &m->CW_upd[rg][1][d][b0][b1], 4096U))
                    m->CW[rg][1][d][b0][b1] = (int16_t)u_clamp(m->CW[rg][1][d][b0][b1] + u_sr(m, e, m->cfg.gstep / rdiv), -U_FMAX, U_FMAX);
                if (!u_cons_skip(m, &m->CW_upd[rg][2][d][c0][c1], 4096U))
                    m->CW[rg][2][d][c0][c1] = (int16_t)u_clamp(m->CW[rg][2][d][c0][c1] + u_sr(m, e, m->cfg.gstep / rdiv), -U_FMAX, U_FMAX);
            }
        }
    }

    /* Generator Tsetlin feedback (skipped on isolated synthesis steps) */
    if (!syn_only) {
        for (int k = 0; k < f->nf; k++) {
            int tb = f->fired_tab[k];
            if (tb >= 2 || f->fired_c[k] == 0) continue;
            u_clause_feedback(m, f, tb, tb == 0 ? f->ba : f->bb, f->fired_c[k], 1, helpful[k] / 4);
        }
        for (int tb = 0; tb < 2; tb++) {
            int b = tb == 0 ? f->ba : f->bb;
            for (int s = 0; s < m->cfg.k_nf; s++) {
                int cc = 1 + (int)(xorshift64star(&m->rng) % (uint64_t)(m->cfg.C - 1));
                int already = 0;
                for (int k = 0; k < f->nf; k++) if (f->fired_tab[k] == tb && f->fired_c[k] == cc) { already = 1; break; }
                if (already) continue;
                uint64_t ck = u_clause_key(tb, b, cc);
                int32_t h = 0;
                for (int d = 0; d < U_DEPTH; d++) {
                    int w = m->W[u_widx(m, ck, u_node(d, leaf))];
                    h += (w > 0) ? err[d] : (w < 0 ? -err[d] : (err[d] > 0 ? err[d] : -err[d]) / 4);
                }
                if (h > 0) u_clause_feedback(m, f, tb, b, cc, 0, h / 4);
            }
        }
    }

    /* Occam-capped synthesis Tsetlin clause feedback + Wake-Sleep re-proposal of idle clauses */
    if (syn_train) {
        if (m->q_syn_cnt[f->qb] < 65535U) m->q_syn_cnt[f->qb]++;
        /* Wake-Sleep: seed up to 2 untouched clauses per encounter with real active bits of z_mem0 */
        uint16_t act[U_MAX_K];
        int na = 0;
        for (int w = 0; w < m->cb_mw && na < U_MAX_K; w++) {
            uint64_t bm = f->z_mem0[w];
            while (bm && na < U_MAX_K) {
                act[na++] = (uint16_t)((w << 6) + __builtin_ctzll(bm));
                bm &= bm - 1ULL;
            }
        }
        if (na >= 4) {
            size_t g0 = (size_t)f->syn_b * U_SYN_C;
            int seeded = 0;
            for (int cc = 1; cc < U_SYN_C && seeded < 2; cc++) {
                USynClause *cl = &m->syn.cl[g0 + (size_t)cc];
                if (cl->upd == 0) {
                    for (int l = 0; l < U_SYN_LITS; l++) {
                        cl->lit[l] = act[xorshift64star(&m->rng) % (uint64_t)na];
                        cl->ta[l] = -4;
                    }
                    cl->ta[0] = 0; cl->ta[1] = 0;
                    cl->inc_mask = 3U; /* 2 active concept bits = Occam-2 conjunction */
                    cl->upd = 1U;
                    seeded++;
                }
            }
        }
        for (int k = 0; k < f->n_syn; k++) {
            if (f->syn_cl[k] > 0) usyn_clause_feedback(m, f, f->syn_cl[k], 1, syn_help[k] / 4);
        }
        for (int s = 0; s < 4; s++) {
            int cc = 1 + (int)(xorshift64star(&m->rng) % (uint64_t)(U_SYN_C - 1));
            int already = 0;
            for (int k = 0; k < f->n_syn; k++) if (f->syn_cl[k] == cc) { already = 1; break; }
            if (already) continue;
            uint64_t ck = u_mix64(0x57C1A0ULL ^ ((uint64_t)f->qb << 8) ^ (uint64_t)cc);
            int32_t h = 0;
            for (int d = 0; d < U_DEPTH; d++) {
                int nd = u_node(d, leaf);
                int w = usyn_ws_get(m->syn.Ws, u_wsidx(m, ck, nd), u_wstag(m, ck, nd));
                h += (w > 0) ? err[d] : (w < 0 ? -err[d] : (err[d] > 0 ? err[d] : -err[d]) / 4);
            }
            if (h > 0) usyn_clause_feedback(m, f, cc, 0, h / 4);
        }
    }

    /* Wall-3 local zero-backprop KV query learning */
    u_learn_kvq(m, f, target, t);
}

/* ---------- stream pass ---------- */

typedef struct {
    uint64_t bits_q16, bytes, ntok;
    uint64_t rec_bits_q16, rec_bytes, rec_ntok;
    uint64_t con_bits_q16, con_bytes, con_ntok;
    uint64_t ns;
    uint64_t copy_hit[U_HEADS], copy_ok[U_HEADS];
    uint64_t reg_cnt[U_REGS];
} UStats;

static void u_advance_state(UModel *m, const uint16_t *toks, int64_t t, int64_t lo_bound) {
    if (m->cfg.use_kv) {
        u_ring_extend_right(m, toks[t + 1], t + 1);
        u_ring_insert(m, toks, t + 1, lo_bound);
        u_ring_evict(m, t + 1);
    }
    if (m->cfg.use_ctx || m->cfg.use_regs) u_med_push(m, toks[t + 1]);
}

static void u_reset_stream(UModel *m) {
    u_ring_reset(&m->ring);
    u_med_reset(&m->med);
}

static void u_pass(UModel *m, const uint16_t *toks, size_t n, int train, const uint8_t *vbytes,
                   const uint8_t *vtag, UStats *st) {
    memset(st, 0, sizeof(*st));
    UFwd *f = (UFwd *)alloc_aligned_zero(64, sizeof(UFwd));
    int32_t err[U_DEPTH];
    u_reset_stream(m);
    if (m->cfg.use_ctx || m->cfg.use_regs) u_med_push(m, toks[0]);
    if (m->cfg.use_kv) u_ring_insert(m, toks, 0, 0);
    uint64_t t0 = now_ns();
    for (size_t t = 0; t + 1 < n; t++) {
        uint16_t y = toks[t + 1];
        if (train && m->cfg.lr_decay) m->lr16 = 2 + (int)((14ULL * (uint64_t)(n - 1 - t)) / (uint64_t)(n - 1));
        u_forward(m, f, toks, (int64_t)t, 0);
        uint32_t bits = u_score(m, f, y, train ? err : NULL);
        if (train) u_learn(m, f, y, err, (int64_t)t);
        uint64_t by = vbytes ? vbytes[t + 1] : U_WLEN[y];
        st->bits_q16 += bits; st->bytes += by; st->ntok++;
        st->reg_cnt[f->reg]++;
        if (vtag && (vtag[t + 1] & 1U)) { st->rec_bits_q16 += bits; st->rec_bytes += by; st->rec_ntok++; }
        if (vtag && (vtag[t + 1] & 2U)) { st->con_bits_q16 += bits; st->con_bytes += by; st->con_ntok++; }
        for (int h = 0; h < U_HEADS; h++) if (f->cand_ok[h]) { st->copy_ok[h]++; if (f->cand_tok[h] == y) st->copy_hit[h]++; }
        u_advance_state(m, toks, (int64_t)t, 0);
        if (train && (t & 0xFFFFF) == 0xFFFFF) {
            fprintf(stderr, "  [train] %zu/%zu tok  bpt=%llu.%03llu\n", t + 1, n,
                    (unsigned long long)(st->bits_q16 / 65536 / st->ntok),
                    (unsigned long long)((st->bits_q16 * 1000 / 65536 / st->ntok) % 1000));
        }
    }
    st->ns = now_ns() - t0;
    m->lr16 = 16;
    free(f);
}

static void u_x10000(uint64_t bits_q16, uint64_t den, char *out, size_t sz) {
    if (!den) { snprintf(out, sz, "0.0000"); return; }
    uint64_t v = (bits_q16 * 10000ULL) / (65536ULL * den);
    snprintf(out, sz, "%llu.%04llu", (unsigned long long)(v / 10000), (unsigned long long)(v % 10000));
}

/* ---------- generative evaluation (Set B episodes) ---------- */

typedef struct { int n; uint16_t **prompt; int *plen; uint16_t *ans; uint16_t *type; uint16_t *inctx; } UGen;

static int u_load_gen(const char *path, UGen *g) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    uint32_t hdr[2];
    if (fread(hdr, 4, 2, fp) != 2 || hdr[0] != 0x5547454EU) { fclose(fp); return -1; }
    g->n = (int)hdr[1];
    g->prompt = (uint16_t **)calloc((size_t)g->n, sizeof(uint16_t *));
    g->plen = (int *)calloc((size_t)g->n, sizeof(int));
    g->ans = (uint16_t *)calloc((size_t)g->n, 2);
    g->type = (uint16_t *)calloc((size_t)g->n, 2);
    g->inctx = (uint16_t *)calloc((size_t)g->n, 2);
    for (int i = 0; i < g->n; i++) {
        uint16_t h[4];
        if (fread(h, 2, 4, fp) != 4) { fclose(fp); return -1; }
        g->plen[i] = h[0]; g->ans[i] = h[1]; g->type[i] = h[2]; g->inctx[i] = h[3];
        g->prompt[i] = (uint16_t *)malloc((size_t)h[0] * 2 + 64);
        if (fread(g->prompt[i], 2, h[0], fp) != h[0]) { fclose(fp); return -1; }
    }
    fclose(fp);
    return 0;
}

static void u_full_dist(const UModel *m, const UFwd *f, uint32_t *bits_out) {
    static uint32_t acc[2 * VOCAB_SIZE];
    acc[0] = 0;
    for (int d = 0; d < U_DEPTH; d++) {
        int width = 1 << d;
        for (int p = width - 1; p >= 0; p--) {
            uint32_t base = acc[p];
            int q = u_sig(u_node_logit(m, f, d, (uint32_t)p));
            acc[2 * p] = base + U_CE[4096 - q];
            acc[2 * p + 1] = base + U_CE[q];
        }
    }
    for (int l = 0; l < VOCAB_SIZE; l++) bits_out[U_LEAF2W[l]] = acc[l];
}

static uint16_t u_sample(UModel *m, const UFwd *f, uint32_t *bits) {
    uint32_t prefix = 0, b = 0;
    for (int d = 0; d < U_DEPTH; d++) {
        int q = u_sig(u_node_logit(m, f, d, prefix));
        int y = (int)(u_rand12(m) < (uint32_t)q);
        b += U_CE[y ? q : 4096 - q];
        prefix = (prefix << 1) | (uint32_t)y;
    }
    *bits = b;
    return U_LEAF2W[prefix];
}

typedef struct {
    int n[3], greedy[3], m16[3], cat3[3], top5[3], q0_hit[3], q1_hit[3];
    uint64_t ans_bits_q16[3];
    uint64_t ns;
} UGenStats;

static void u_gen_eval(UModel *m, const UGen *g, UGenStats *gs) {
    memset(gs, 0, sizeof(*gs));
    UFwd *f = (UFwd *)alloc_aligned_zero(64, sizeof(UFwd));
    uint32_t *dist = (uint32_t *)malloc(VOCAB_SIZE * sizeof(uint32_t));
    const uint16_t cats[3] = { 1327, 1204, 1760 };  /* animal, person, vehicle (0-indexed vocab.txt) */
    uint64_t t0 = now_ns();
    uint16_t *buf = (uint16_t *)malloc((size_t)(U_MAXW + 64) * 2);
    int t2_n = 0, t2_hit_subj = 0, t2_cat3_on_subj = 0, t2_hit_waited = 0, t2_hit_pl = 0;
    uint16_t w_waited = 0, w_near = 0;
    if (m->cfg.autopsy_t2) {
        for (int v = 0; v < VOCAB_SIZE; v++) {
            if (!strcmp(U_VOC[v], "waited")) w_waited = (uint16_t)v;
            if (!strcmp(U_VOC[v], "near")) w_near = (uint16_t)v;
        }
    }
    for (int e = 0; e < g->n; e++) {
        const uint16_t *pr = g->prompt[e];
        int L = g->plen[e], ty = g->type[e] > 2 ? 2 : g->type[e];
        memcpy(buf, pr, (size_t)L * 2);
        u_reset_stream(m);
        if (m->cfg.use_ctx || m->cfg.use_regs) u_med_push(m, buf[0]);
        if (m->cfg.use_kv) u_ring_insert(m, buf, 0, 0);
        for (int t = 0; t + 1 < L; t++) u_advance_state(m, buf, t, 0);
        u_forward(m, f, buf, L - 1, 0);
        u_full_dist(m, f, dist);
        uint16_t ans = g->ans[e];
        int best = 2, rank = 0;
        for (int v = 2; v < VOCAB_SIZE; v++) if (dist[v] < dist[best]) best = v;
        for (int v = 2; v < VOCAB_SIZE; v++) if (dist[v] < dist[ans]) rank++;
        gs->n[ty]++;
        gs->greedy[ty] += (best == ans);
        gs->top5[ty] += (rank < 5);
        gs->ans_bits_q16[ty] += dist[ans];
        if (f->cand_ok[HD_Q0] && f->cand_tok[HD_Q0] == ans) gs->q0_hit[ty]++;
        if (f->cand_ok[HD_Q1] && f->cand_tok[HD_Q1] == ans) gs->q1_hit[ty]++;
        if (ty == 2) {
            int bc = 0;
            for (int k = 1; k < 3; k++) if (dist[cats[k]] < dist[cats[bc]]) bc = k;
            int c3 = (cats[bc] == ans);
            gs->cat3[ty] += c3;
            if (m->cfg.autopsy_t2) {
                t2_n++;
                uint16_t f_subj[8], f_pl[8]; int nf = 0;
                for (int i = 1; i + 4 < L - 10 && nf < 8; i++) {
                    if (buf[i+1] == w_waited && buf[i+2] == w_near && buf[i+3] == 2) {
                        f_subj[nf] = buf[i]; f_pl[nf] = buf[i+4]; nf++;
                    }
                }
                /* Ground-truth category lookup purely for diagnostic autopsy logging (never used by model!) */
                static const char *const A_SET[] = { "dog","fish","frog","duck","puppy","whale", NULL };
                static const char *const P_SET[] = { "mom","king","mother","doctor","queen","nurse","professor","scientist", NULL };
                static const char *const V_SET[] = { "boat","bike","ship","bicycle", NULL };
                int qcat = -1, ans_cat = (ans == cats[0]) ? 0 : (ans == cats[1] ? 1 : 2);
                uint16_t qtok = f->cand_ok[HD_Q0] ? f->cand_tok[HD_Q0] : 0;
                for (int i = 0; A_SET[i]; i++) if (!strcmp(U_VOC[qtok], A_SET[i])) qcat = 0;
                for (int i = 0; P_SET[i]; i++) if (!strcmp(U_VOC[qtok], P_SET[i])) qcat = 1;
                for (int i = 0; V_SET[i]; i++) if (!strcmp(U_VOC[qtok], V_SET[i])) qcat = 2;
                int in_facts = 0;
                for (int i = 0; i < nf; i++) if (qtok == f_subj[i]) in_facts = 1;
                if (in_facts && qcat == ans_cat) { t2_hit_subj++; t2_cat3_on_subj += c3; }
                else if (qtok == w_waited) t2_hit_waited++;
                else for (int i = 0; i < nf; i++) if (qtok == f_pl[i]) t2_hit_pl++;
                static int t2_any_fact = 0, t2_syn_match = 0;
                if (t2_n == 1) { t2_any_fact = 0; t2_syn_match = 0; }
                if (in_facts && qcat >= 0) { t2_any_fact++; if (bc == qcat) t2_syn_match++; }
                if (t2_n <= 8) {
                    fprintf(stderr, "  [T2#%d] qb=%d seen=%u g=(%d,%d,%d) lv=%d syn=%d Q0=%s pred=%s(%s) ans=%s c3=%d\n",
                            t2_n, f->qb, m->kvq.q_seen[f->qb], f->g_L[0], f->g_R[0], f->g_val[0],
                            f->lvl[HD_Q0], f->syn_on, U_VOC[qtok], U_VOC[best], U_VOC[cats[bc]], U_VOC[ans], c3);
                }
                if (t2_n == 300) {
                    fprintf(stderr, "  [T2-AUTOPSY] hit_true_subj=%d/300 (cat3_on_hit=%d/%d) | any_fact=%d/300 (syn_given_Q0=%d/%d) waited=%d place=%d\n",
                            t2_hit_subj, t2_cat3_on_subj, t2_hit_subj, t2_any_fact, t2_syn_match, t2_any_fact,
                            t2_hit_waited, t2_hit_pl);
                }
            }
        }
        /* M rollouts with FluencyVeto + BBVeto; majority over survivors */
        uint16_t first[64];
        uint32_t fbits[64];
        int nsurv = 0;
        uint16_t qwords[U_QWIN];
        int nq = 0;
        for (int k = L - 3; k >= 0 && k >= L - 3 - U_QWIN && nq < U_QWIN; k--) {
            if (buf[k] == 0U) break;
            if (buf[k] >= U_STOP) qwords[nq++] = buf[k];
        }
        uint64_t rng_save = m->rng;
        for (int r = 0; r < m->cfg.M && r < 64; r++) {
            uint32_t b0;
            uint16_t tk = u_sample(m, f, &b0);
            int veto = 0;
            if (tk < 2U || tk == buf[L - 1]) veto = 1;
            for (int k = 0; k < nq; k++) if (qwords[k] == tk) veto = 1;
            if (!veto && m->cfg.rollout_len > 1) {
                int LL = L;
                buf[LL] = tk;
                for (int s = 1; s < m->cfg.rollout_len && s < 8; s++) {
                    u_forward(m, f, buf, LL, 0);
                    uint32_t bb;
                    uint16_t nx = u_sample(m, f, &bb);
                    LL++;
                    if (nx == 1U || nx == buf[LL - 1]) { veto = 1; break; }
                    buf[LL] = nx;
                }
                u_forward(m, f, buf, L - 1, 0);
            }
            if (!veto) { first[nsurv] = tk; fbits[nsurv] = b0; nsurv++; }
        }
        m->rng = rng_save;
        if (nsurv > 0) {
            int bi = 0, bc = 0;
            for (int i = 0; i < nsurv; i++) {
                int cnt = 0;
                for (int j = 0; j < nsurv; j++) if (first[j] == first[i]) cnt++;
                if (cnt > bc || (cnt == bc && fbits[i] < fbits[bi])) { bc = cnt; bi = i; }
            }
            if (first[bi] == ans) gs->m16[ty]++;
        }
    }
    gs->ns = now_ns() - t0;
    free(buf); free(dist); free(f);
}

static int u_load_u8(const char *path, uint8_t *dst, size_t n) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    size_t r = fread(dst, 1, n, fp);
    fclose(fp);
    return r == n ? 0 : -1;
}

static void u_print_stats(FILE *fp, const char *tag, const UStats *s) {
    char a[32], b[32], c[32], d[32];
    u_x10000(s->bits_q16, s->bytes, a, sizeof(a));
    u_x10000(s->bits_q16, s->ntok, b, sizeof(b));
    u_x10000(s->rec_bits_q16, s->rec_bytes, c, sizeof(c));
    u_x10000(s->con_bits_q16, s->con_bytes, d, sizeof(d));
    fprintf(fp, "%s BPB=%s bits/tok=%s | delayed-recall BPB=%s (%llu tok) content BPB=%s | %llu.%02llu us/tok | copyL %llu/%llu V %llu/%llu Q0 %llu/%llu Q1 %llu/%llu\n",
            tag, a, b, c, (unsigned long long)s->rec_ntok, d,
            (unsigned long long)(s->ns / 1000 / (s->ntok ? s->ntok : 1)),
            (unsigned long long)((s->ns / 10 / (s->ntok ? s->ntok : 1)) % 100),
            (unsigned long long)s->copy_hit[0], (unsigned long long)s->copy_ok[0],
            (unsigned long long)s->copy_hit[1], (unsigned long long)s->copy_ok[1],
            (unsigned long long)s->copy_hit[2], (unsigned long long)s->copy_ok[2],
            (unsigned long long)s->copy_hit[3], (unsigned long long)s->copy_ok[3]);
}

static void u_json_stats(FILE *fp, const char *key, const UStats *s, int last) {
    fprintf(fp, "  \"%s\": {\"bits_q16\": %llu, \"bytes\": %llu, \"ntok\": %llu, \"bpb_x10000\": %llu, \"bpt_x10000\": %llu, "
                "\"rec_bpb_x10000\": %llu, \"rec_ntok\": %llu, \"content_bpb_x10000\": %llu, \"ns_per_tok\": %llu, "
                "\"copy_hit\": [%llu, %llu, %llu, %llu], \"copy_ok\": [%llu, %llu, %llu, %llu]}%s\n",
            key, (unsigned long long)s->bits_q16, (unsigned long long)s->bytes, (unsigned long long)s->ntok,
            (unsigned long long)(s->bytes ? s->bits_q16 * 10000ULL / (65536ULL * s->bytes) : 0),
            (unsigned long long)(s->ntok ? s->bits_q16 * 10000ULL / (65536ULL * s->ntok) : 0),
            (unsigned long long)(s->rec_bytes ? s->rec_bits_q16 * 10000ULL / (65536ULL * s->rec_bytes) : 0),
            (unsigned long long)s->rec_ntok,
            (unsigned long long)(s->con_bytes ? s->con_bits_q16 * 10000ULL / (65536ULL * s->con_bytes) : 0),
            (unsigned long long)(s->ntok ? s->ns / s->ntok : 0),
            (unsigned long long)s->copy_hit[0], (unsigned long long)s->copy_hit[1],
            (unsigned long long)s->copy_hit[2], (unsigned long long)s->copy_hit[3],
            (unsigned long long)s->copy_ok[0], (unsigned long long)s->copy_ok[1],
            (unsigned long long)s->copy_ok[2], (unsigned long long)s->copy_ok[3],
            last ? "" : ",");
}

int main(int argc, char **argv) {
    const char *train_p = "data/lm_train.u16", *val_p = "data/lm_val.u16", *vbytes_p = "data/lm_val_bytes.u8",
               *vtag_p = "data/lm_val_tag.u8", *cb_p = "../concept-tm/data/cb_wide_m1024_w3_a0.bin",
               *counts_p = "../concept-tm/data/wide_counts.u32", *vocab_p = "../concept-tm/data/vocab.txt",
               *gen_p = NULL, *json_p = NULL, *arm = "unified_v2", *eval_ws = "512";
    const char *dom_tr[3] = { NULL, NULL, NULL }, *dom_va[3] = { NULL, NULL, NULL };
    size_t max_val = 0;
    int gate0 = 0, continual = 0;
    UCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    /* Default size-matched (~14.1 MiB < 14.49 MiB FP32 Transformer) unified v2 config */
    cfg.use_ctx = 1; cfg.use_kv = 1; cfg.ticks = 2; cfg.W = 512;
    cfg.B = 64; cfg.C = 64; cfg.wlog = 20; cfg.nclog = 22;
    cfg.epochs = 1; cfg.consolidate = 0; cfg.cons_thresh = 8; cfg.cons_min_upd = 100;
    cfg.ta_cap = 4; cfg.k_nf = 4; cfg.M = 16; cfg.rollout_len = 3; cfg.seed = 42;
    cfg.ngram = 4; cfg.wscale = 2; cfg.wstep = 2; cfg.bstep = 64; cfg.gstep = 32;
    cfg.nfstep = 16; cfg.nfw_init = 64; cfg.lr_decay = 1; cfg.wnorm = 1;
    cfg.cache = 1; cfg.short_win = 16; cfg.med_win = 64; cfg.l_thresh = 20; cfg.v_thresh = 16; cfg.ctx_tree = 1;
    cfg.syn_scale = 10; cfg.syn_step = 16; cfg.use_regs = 1; cfg.autopsy_t2 = 0;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
#define ARG_S(name, dst) else if (!strcmp(a, name) && v) { dst = v; i++; }
#define ARG_I(name, dst) else if (!strcmp(a, name) && v) { dst = atoi(v); i++; }
        if (0) {}
        ARG_S("--train", train_p) ARG_S("--val", val_p) ARG_S("--val-bytes", vbytes_p) ARG_S("--val-tag", vtag_p)
        ARG_S("--cb", cb_p) ARG_S("--counts", counts_p) ARG_S("--vocab", vocab_p) ARG_S("--gen", gen_p)
        ARG_S("--json", json_p) ARG_S("--arm", arm) ARG_S("--eval-W", eval_ws)
        ARG_S("--domA-train", dom_tr[0]) ARG_S("--domB-train", dom_tr[1]) ARG_S("--domC-train", dom_tr[2])
        ARG_S("--domA-val", dom_va[0]) ARG_S("--domB-val", dom_va[1]) ARG_S("--domC-val", dom_va[2])
        ARG_I("--use-ctx", cfg.use_ctx) ARG_I("--use-kv", cfg.use_kv) ARG_I("--ticks", cfg.ticks) ARG_I("--W", cfg.W)
        ARG_I("--buckets", cfg.B) ARG_I("--clauses", cfg.C) ARG_I("--wlog", cfg.wlog) ARG_I("--nclog", cfg.nclog)
        ARG_I("--epochs", cfg.epochs) ARG_I("--consolidate", cfg.consolidate) ARG_I("--cons-thresh", cfg.cons_thresh)
        ARG_I("--cons-min-upd", cfg.cons_min_upd) ARG_I("--ta-cap", cfg.ta_cap) ARG_I("--k-nf", cfg.k_nf)
        ARG_I("--M", cfg.M) ARG_I("--rollout-len", cfg.rollout_len)
        ARG_I("--continual", continual) ARG_I("--ngram", cfg.ngram) ARG_I("--wscale", cfg.wscale)
        ARG_I("--wstep", cfg.wstep) ARG_I("--bstep", cfg.bstep) ARG_I("--gstep", cfg.gstep)
        ARG_I("--nfstep", cfg.nfstep) ARG_I("--nfw-init", cfg.nfw_init) ARG_I("--lr-decay", cfg.lr_decay)
        ARG_I("--wnorm", cfg.wnorm) ARG_I("--cache", cfg.cache) ARG_I("--short-win", cfg.short_win)
        ARG_I("--med-win", cfg.med_win) ARG_I("--l-thresh", cfg.l_thresh) ARG_I("--v-thresh", cfg.v_thresh)
        ARG_I("--ctx-tree", cfg.ctx_tree) ARG_I("--syn-scale", cfg.syn_scale) ARG_I("--syn-step", cfg.syn_step)
        ARG_I("--use-regs", cfg.use_regs) ARG_I("--autopsy-t2", cfg.autopsy_t2)
        else if (!strcmp(a, "--max-train") && v) { cfg.max_train = (size_t)strtoull(v, NULL, 10); i++; }
        else if (!strcmp(a, "--max-val") && v) { max_val = (size_t)strtoull(v, NULL, 10); i++; }
        else if (!strcmp(a, "--seed") && v) { cfg.seed = strtoull(v, NULL, 10); i++; }
        else if (!strcmp(a, "--gate0")) gate0 = 1;
        else { fprintf(stderr, "Unknown arg %s\n", a); return 1; }
#undef ARG_S
#undef ARG_I
    }
    if (cfg.B < 2 || cfg.B > U_MAXB || cfg.C < 2 || cfg.C > U_MAXC || cfg.W > U_MAXW ||
        cfg.wlog < 16 || cfg.wlog > 28 || (cfg.nclog && (cfg.nclog < 16 || cfg.nclog > 28)) ||
        cfg.ticks < 1 || cfg.ticks > 2 || cfg.ngram < 0 || cfg.ngram > 4 ||
        cfg.l_thresh < 1 || cfg.l_thresh > 32 || cfg.short_win < 2 || cfg.short_win > cfg.med_win || cfg.med_win > cfg.W) {
        fprintf(stderr, "bad config\n"); return 1;
    }
    u_init_luts();
    {
        FILE *fp = fopen(vocab_p, "r");
        if (!fp) { fprintf(stderr, "no vocab\n"); return 1; }
        char line[256]; int k = 0;
        while (k < VOCAB_SIZE && fgets(line, sizeof(line), fp)) {
            size_t L = strcspn(line, "\r\n");
            line[L] = 0;
            snprintf(U_VOC[k], sizeof(U_VOC[k]), "%.31s", line);
            U_WLEN[k++] = (uint8_t)(L + 1 > 255 ? 255 : L + 1);
        }
        fclose(fp);
        U_WLEN[1] = 8;
        U_WLEN[0] = 1;
    }
    uint64_t (*codes)[U_MAX_MW] = (uint64_t (*)[U_MAX_MW])alloc_aligned_zero(64, (size_t)VOCAB_SIZE * U_MAX_MW * 8);
    int cb_M = 512, cb_K = 32;
    if (load_codebook_auto(cb_p, codes, &cb_M, &cb_K) != 0) { fprintf(stderr, "bad codebook %s\n", cb_p); return 1; }
    static uint32_t counts[VOCAB_SIZE];
    if (load_u32_file(counts_p, counts, VOCAB_SIZE) != 0) return 1;
    {
        uint64_t tot = 1;
        for (int v = 0; v < VOCAB_SIZE; v++) tot += counts[v];
        uint32_t ltot = u_lg2_q16(tot) >> 16;
        for (int v = 0; v < VOCAB_SIZE; v++) {
            uint32_t lv = u_lg2_q16((uint64_t)counts[v] + 1ULL) >> 16;
            int idf = (int)ltot - (int)lv;
            U_IDF[v] = (uint8_t)u_clamp(idf, 0, 20);
        }
    }
    u_build_tree((const uint64_t (*)[U_MAX_MW])codes, cb_M, cb_K);

    UModel *m = (UModel *)alloc_aligned_zero(64, sizeof(UModel));
    u_model_init(m, &cfg, codes, counts, cb_M, cb_K);
    fprintf(stderr, "[%s] M=%d K=%d use_ctx=%d use_kv=%d ticks=%d regs=%d cache=%d ngram=%d W=%d B=%d C=%d wlog=%d nclog=%d cons=%d model=%zu bytes\n",
            arm, cb_M, cb_K, cfg.use_ctx, cfg.use_kv, cfg.ticks, cfg.use_regs, cfg.cache, cfg.ngram, cfg.W,
            cfg.B, cfg.C, cfg.wlog, cfg.nclog, cfg.consolidate, u_model_bytes(m));

    FILE *js = json_p ? fopen(json_p, "w") : NULL;
    if (js) fprintf(js, "{\n  \"arm\": \"%s\",\n  \"cb_M\": %d, \"cb_K\": %d, \"use_ctx\": %d, \"use_kv\": %d, \"ticks\": %d, \"use_regs\": %d, "
                        "\"train_W\": %d, \"B\": %d, \"C\": %d, \"wlog\": %d, \"nclog\": %d,\n"
                        "  \"consolidate\": %d, \"model_bytes\": %zu, \"codebook\": \"%s\", \"seed\": %llu,\n",
                    arm, cb_M, cb_K, cfg.use_ctx, cfg.use_kv, cfg.ticks, cfg.use_regs, cfg.W, cfg.B, cfg.C,
                    cfg.wlog, cfg.nclog, cfg.consolidate, u_model_bytes(m), cb_p, (unsigned long long)cfg.seed);

    if (continual) {
        uint16_t *tr[3], *va[3];
        size_t ntr[3], nva[3];
        for (int k = 0; k < 3; k++) {
            if (!dom_tr[k] || !dom_va[k]) { fprintf(stderr, "continual needs --dom{A,B,C}-{train,val}\n"); return 1; }
            tr[k] = load_u16_file(dom_tr[k], cfg.max_train, &ntr[k]);
            va[k] = load_u16_file(dom_va[k], max_val, &nva[k]);
            if (!tr[k] || !va[k]) return 1;
        }
        UStats mat[3][3];
        uint64_t train_ms = 0;
        for (int s = 0; s < 3; s++) {
            uint64_t t0 = now_ns();
            for (int ep = 0; ep < cfg.epochs; ep++) { UStats tmp; u_pass(m, tr[s], ntr[s], 1, NULL, NULL, &tmp); }
            train_ms += (now_ns() - t0) / 1000000ULL;
            for (int d = 0; d < 3; d++) {
                u_pass(m, va[d], nva[d], 0, NULL, NULL, &mat[s][d]);
                char tag[64];
                snprintf(tag, sizeof(tag), "[%s] after %c -> val %c", arm, 'A' + s, 'A' + d);
                u_print_stats(stderr, tag, &mat[s][d]);
                if (s == 2 && cfg.use_regs) {
                    fprintf(stderr, "    regs(%c):", 'A' + d);
                    for (int r = 0; r < U_REGS; r++) fprintf(stderr, " r%d=%llu", r, (unsigned long long)mat[s][d].reg_cnt[r]);
                    fprintf(stderr, "\n");
                }
            }
        }
        if (js) {
            fprintf(js, "  \"train_ms\": %llu,\n  \"continual\": [\n", (unsigned long long)train_ms);
            for (int s = 0; s < 3; s++) {
                fprintf(js, "   [");
                for (int d = 0; d < 3; d++)
                    fprintf(js, "{\"bits_q16\": %llu, \"bytes\": %llu, \"ntok\": %llu, \"bpb_x10000\": %llu, \"bpt_x10000\": %llu}%s",
                            (unsigned long long)mat[s][d].bits_q16, (unsigned long long)mat[s][d].bytes,
                            (unsigned long long)mat[s][d].ntok,
                            (unsigned long long)(mat[s][d].bytes ? mat[s][d].bits_q16 * 10000ULL / (65536ULL * mat[s][d].bytes) : 0),
                            (unsigned long long)(mat[s][d].ntok ? mat[s][d].bits_q16 * 10000ULL / (65536ULL * mat[s][d].ntok) : 0),
                            d < 2 ? ", " : "");
                fprintf(js, "]%s\n", s < 2 ? "," : "");
            }
            fprintf(js, "  ],\n  \"weight_hash\": \"0x%016llx\"\n}\n", (unsigned long long)u_weight_hash(m));
            fclose(js);
        }
        fprintf(stderr, "[%s] WEIGHT_HASH=0x%016llx train_ms=%llu\n", arm, (unsigned long long)u_weight_hash(m), (unsigned long long)train_ms);
        return 0;
    }

    size_t ntr = 0, nva = 0;
    uint16_t *tr = load_u16_file(train_p, cfg.max_train, &ntr);
    uint16_t *va = load_u16_file(val_p, max_val, &nva);
    if (!tr || !va) return 1;
    uint8_t *vb = (uint8_t *)malloc(nva + 1), *vt = (uint8_t *)malloc(nva + 1);
    if (u_load_u8(vbytes_p, vb, nva) != 0) { free(vb); vb = NULL; }
    if (u_load_u8(vtag_p, vt, nva) != 0) { free(vt); vt = NULL; }

    uint64_t train_ms = 0;
    if (!gate0) {
        uint64_t t0 = now_ns();
        for (int ep = 0; ep < cfg.epochs; ep++) {
            UStats st;
            u_pass(m, tr, ntr, 1, NULL, NULL, &st);
            char tag[64];
            snprintf(tag, sizeof(tag), "[%s] train ep%d", arm, ep + 1);
            u_print_stats(stderr, tag, &st);
        }
        train_ms = (now_ns() - t0) / 1000000ULL;
    }
    if (js) fprintf(js, "  \"train_tokens\": %zu, \"train_ms\": %llu,\n", ntr, (unsigned long long)train_ms);

    char wbuf[128];
    snprintf(wbuf, sizeof(wbuf), "%s", eval_ws);
    int first = 1;
    if (js) fprintf(js, "  \"val\": {\n");
    for (char *tk = strtok(wbuf, ","); tk; tk = strtok(NULL, ",")) {
        int We = atoi(tk);
        if (We < 16 || We > U_MAXW) continue;
        m->cfg.W = We; m->ring.cap = We;
        UStats st;
        u_pass(m, va, nva, 0, vb, vt, &st);
        char tag[64], key[32];
        snprintf(tag, sizeof(tag), "[%s] val W=%d", arm, We);
        u_print_stats(stderr, tag, &st);
        snprintf(key, sizeof(key), "W%d", We);
        if (js) { if (!first) fprintf(js, ",\n"); u_json_stats(js, key, &st, 1); }
        first = 0;
    }
    if (js) fprintf(js, "  },\n");
    m->cfg.W = cfg.W; m->ring.cap = cfg.W;

    if (gen_p && !gate0) {
        UGen g;
        if (u_load_gen(gen_p, &g) == 0) {
            m->cfg.W = 1024; m->ring.cap = 1024;
            UGenStats gs;
            u_gen_eval(m, &g, &gs);
            for (int t = 0; t < 3; t++) {
                fprintf(stderr, "[%s] gen type%d n=%d greedy=%d top5=%d M%d-veto=%d cat3=%d q0=%d q1=%d ans_bits=%llu.%02llu\n",
                        arm, t, gs.n[t], gs.greedy[t], gs.top5[t], cfg.M, gs.m16[t], gs.cat3[t],
                        gs.q0_hit[t], gs.q1_hit[t],
                        (unsigned long long)(gs.n[t] ? gs.ans_bits_q16[t] / 65536 / (uint64_t)gs.n[t] : 0),
                        (unsigned long long)(gs.n[t] ? (gs.ans_bits_q16[t] * 100 / 65536 / (uint64_t)gs.n[t]) % 100 : 0));
            }
            if (js) {
                fprintf(js, "  \"gen\": [");
                for (int t = 0; t < 3; t++)
                    fprintf(js, "{\"type\": %d, \"n\": %d, \"greedy\": %d, \"top5\": %d, \"m_veto\": %d, \"cat3\": %d, \"q0_hit\": %d, \"q1_hit\": %d, \"ans_bits_q16\": %llu}%s",
                            t, gs.n[t], gs.greedy[t], gs.top5[t], gs.m16[t], gs.cat3[t], gs.q0_hit[t], gs.q1_hit[t],
                            (unsigned long long)gs.ans_bits_q16[t], t < 2 ? ", " : "");
                fprintf(js, "],\n  \"gen_ms\": %llu,\n", (unsigned long long)(gs.ns / 1000000ULL));
            }
        }
    }
    uint64_t wh = u_weight_hash(m);
    fprintf(stderr, "[%s] WEIGHT_HASH=0x%016llx train_ms=%llu\n", arm, (unsigned long long)wh, (unsigned long long)train_ms);
    if (js) { fprintf(js, "  \"weight_hash\": \"0x%016llx\"\n}\n", (unsigned long long)wh); fclose(js); }
    return 0;
}
