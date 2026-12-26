/*
 * unified_tm_scale.c — Scalable Multi-Threaded Autoregressive Concept-KV Tsetlin LM
 *                      (0 FP, 0 backprop, 0 Adam, 0 BPTT; dynamic V=8K/16K/32K, 14/64/256 MiB)
 *
 * Scales unified-tm v3 cleanly across model capacity, vocabulary size, context length,
 * and CPU cores while preserving strictly 0-FP integer arithmetic:
 *
 *   1. Dynamic Vocabulary & Tree Depth: auto-detects V in {8192, 16384, 32768} (D=13/14/15)
 *      and M in {512, 1024} from the CB51 codebook header.
 *   2. Byte-Matched Scaling Tiers (--tier 14m | 64m | 256m):
 *        - 14m  (~14.2-14.5 MiB): B=64,   C=64,  wlog=20/19, nclog=22, ncskip=19/18, ws=18/17
 *        - 64m  (~62.8 MiB):      B=512,  C=64,  wlog=24,    nclog=24, ncskip=21,    ws=20, extra_skips=1
 *        - 256m (~252.8 MiB):     B=1024, C=128, wlog=26,    nclog=26, ncskip=24,    ws=22, extra_skips=1
 *   3. Cold-DRAM Prefetching & W=4096 Support:
 *        - __builtin_prefetch on W, NC, and NC_SKIP inside u_node_logit and u_score
 *        - Full W up to 4096 for exact cache, delayed recall, and after_eos KV queries
 *        - Dedicated --bench-decode N mode for idle 1-core autoregressive latency measurement
 *   4. Race-Safe Document-Parallel pthreads (--threads N):
 *        - N == 1: exact single-thread deterministic path (exact Gate 0 = D.0000, bit-exact hash)
 *        - N > 1:  document-aligned shards (<eos> boundaries), per-thread private URing/UMedState/UFwd,
 *                  lock-free atomic CAS on NC/NC_SKIP/W/Ws preserving consolidation guards atomically,
 *                  cache-line-padded per-bucket spinlocks on tab[0..1] and kvq/syn buckets, and
 *                  L2-resident thread-local calibration tables with maturity-aware delta sync.
 *
 * Compile: gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native -pthread unified_tm_scale.c -o unified_tm_scale
 */

#define _POSIX_C_SOURCE 200809L

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define U_MAX_V       32768
#define U_MAX_DEPTH   15
#define U_MAX_NODES   (U_MAX_V - 1)
#define U_MAX_M       1024
#define U_MAX_MW      16
#define U_MAX_K       64
#define U_PLANES      10
#define U_PLANE_W     512
#define U_SLOTS       16
#define U_MAXB        2048
#define U_MAXC        512
#define U_MAXW        8192
#define U_KVWIN       4
#define U_QWIN        8
#define U_STOP        24
#define U_HEADS       4
#define U_LVLS        16
#define U_TA_MAX      31
#define U_TA_MIN      (-32)
#define U_LOGIT_MAX   1023
#define U_FRAC        4
#define U_FMAX        (U_LOGIT_MAX << U_FRAC)
#define U_OR_GROUP    11

/* Multi-scale medium-range concept windows (strictly causal t-1..t-32 and t-33..t-128) */
#define U_MED_LO      1
#define U_MED_HI      32
#define U_DOC_HI      128
#define U_HIST_CAP    256
#define U_REGS        8
#define U_DOC_MINW    128

/* Wall-3 learned query engine (256 tagged buckets x 2 clauses x 2 ticks) */
#define U_QB          256
#define U_QC          2
#define U_QLIT        8
#define U_QTICKS      2
#define U_QMAXINC     4
#define U_QTA_MAX     63
#define U_QTA_MIN     (-64)

/* Dedicated Occam-capped Concept-Clause Synthesis Pool */
#define U_SYN_B       256
#define U_SYN_C       32
#define U_SYN_LITS    8
#define U_SYN_CAP     2

/* Space-saving NC n-gram + uncrowded NC_SKIP (up to 9 slots when extra_skips=1) */
#define U_NG_SLOTS    9   /* 0..3: 1..4-gram, 4: (l1), 5: (l2,l0), 6: (pc,l0), 7: (l3,l0), 8: (pfunc,l0) */

enum {
    PL_LAG0 = 0, PL_LAG1, PL_LAG2, PL_LAG3,
    PL_MED, PL_DOC, PL_MEML, PL_MEMQ0, PL_MEMQ1, PL_META
};
enum { HD_L = 0, HD_V = 1, HD_Q0 = 2, HD_Q1 = 3 };

/* Dynamic vocabulary dimensions (set once at startup from CB51 header) */
static int U_V = 8192;
static int U_DEPTH = 13;
static int U_NODES = 8191;
static int U_NSIG_MAXD = 10;
static int U_NSIG_NODES = 2047;

/* ---------- cache-line-padded spinlock for bucket-owned updates ---------- */

typedef struct {
    volatile uint8_t flag;
    uint8_t pad[63];
} USpinLock;

static inline void u_spin_lock(USpinLock *lk) {
    while (__atomic_test_and_set(&lk->flag, __ATOMIC_ACQUIRE)) {
        while (__atomic_load_n(&lk->flag, __ATOMIC_RELAXED)) {
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
        }
    }
}

static inline void u_spin_unlock(USpinLock *lk) {
    __atomic_clear(&lk->flag, __ATOMIC_RELEASE);
}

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

static int32_t  U_SIG[2 * (U_LOGIT_MAX + 1)];
static uint32_t U_CE[4097];
static uint8_t  U_WLEN[U_MAX_V];
static uint8_t  U_IDF[U_MAX_V];
static int16_t  U_CLO[32][32];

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
    int use_ctx, use_kv, ticks, W, B, C, wlog, nclog, ncskip_log, ws_log, epochs;
    int consolidate, cons_thresh, cons_min_upd;
    int ta_cap, k_nf, M, rollout_len;
    int ngram, extra_skips, wscale, wstep, bstep, gstep, nfstep, nfw_init, lr_decay, wnorm;
    int cache, short_win, med_win, l_thresh, v_thresh, ctx_tree;
    int syn_scale, syn_step, use_regs, autopsy_t2, threads, sync_stride;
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

static int peek_codebook_header(const char *path, int *out_V, int *out_M) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    uint32_t h[3];
    if (fread(h, 4, 3, fp) != 3 || h[0] != 0x43423531U ||
        (h[1] != 8192U && h[1] != 16384U && h[1] != 32768U) ||
        (h[2] != 512U && h[2] != 1024U)) {
        fclose(fp); return -1;
    }
    fclose(fp);
    *out_V = (int)h[1];
    *out_M = (int)h[2];
    return 0;
}

static int load_codebook_auto(const char *path, uint64_t (*codes)[U_MAX_MW], int V, int *out_M, int *out_K) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    uint32_t h[3];
    if (fread(h, 4, 3, fp) != 3 || h[0] != 0x43423531U || (int)h[1] != V || (h[2] != 512U && h[2] != 1024U)) {
        fclose(fp); return -1;
    }
    int M = (int)h[2], mw = M >> 6;
    for (int v = 0; v < V; v++) {
        memset(codes[v], 0, U_MAX_MW * sizeof(uint64_t));
        if (fread(codes[v], 8, (size_t)mw, fp) != (size_t)mw) { fclose(fp); return -1; }
    }
    fclose(fp);
    *out_M = M;
    int sumk = 0, cnt = 0;
    for (int v = 24; v < 256 && v < V; v++) { int p = u_pop(mw, codes[v]); if (p > 0) { sumk += p; cnt++; } }
    *out_K = cnt ? ((sumk + cnt / 2) / cnt) : (M == 1024 ? 64 : 32);
    return 0;
}

/* ---------- concept-sorted vocabulary tree + subtree signatures ---------- */

static uint16_t U_LEAF2W[U_MAX_V];
static uint16_t U_W2LEAF[U_MAX_V];
static uint64_t (*U_NSIG)[2][U_MAX_MW] = NULL;
static char     U_VOC[U_MAX_V][32];

static void u_tree_split(uint16_t *ids, int n, int mw, uint64_t (*const codes)[U_MAX_MW]) {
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

static void u_subtree_topk(uint64_t (*const codes)[U_MAX_MW], int M, int K, int lo, int hi,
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

static void u_build_tree(uint64_t (*const codes)[U_MAX_MW], int M, int K) {
    int mw = M >> 6;
    for (int v = 0; v < U_V; v++) U_LEAF2W[v] = (uint16_t)v;
    u_tree_split(U_LEAF2W, U_V, mw, codes);
    for (int l = 0; l < U_V; l++) U_W2LEAF[U_LEAF2W[l]] = (uint16_t)l;
    U_NSIG = (uint64_t (*)[2][U_MAX_MW])alloc_aligned_zero(64, (size_t)U_NSIG_NODES * 2 * U_MAX_MW * sizeof(uint64_t));
    for (int d = 0; d <= U_NSIG_MAXD; d++) {
        int width = 1 << d;
        int span = U_V >> d;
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

static void u_build_reg_protos(uint64_t (*const codes)[U_MAX_MW], const uint32_t *counts,
                               int M, int K, uint64_t protos[U_REGS][U_MAX_MW]) {
    int mw = M >> 6;
    uint16_t top[1024];
    int nt = 0;
    uint8_t used[U_MAX_V];
    memset(used, 0, (size_t)U_V);
    for (int k = 0; k < 1024; k++) {
        int best = -1; uint32_t bc = 0;
        for (int v = U_DOC_MINW; v < U_V; v++) {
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
    uint64_t st = 0x52454750524F544FULL;
    for (int i = nt - 1; i > 0; i--) {
        int j = (int)(splitmix64_next(&st) % (uint64_t)(i + 1));
        uint16_t tmp = top[i]; top[i] = top[j]; top[j] = tmp;
    }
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
    int32_t cnt[U_REGS][U_MAX_M], tot[U_MAX_M], diff[U_MAX_M];
    int cap = (nt * 3) / (U_REGS * 2) + 1;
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

/* ---------- dense OR-pooled concept planes (512-wide) ---------- */

typedef struct {
    int M, mw;
    uint16_t grp_of[U_MAX_M][24];
    uint8_t  n_grp[U_MAX_M];
    uint8_t *dense;
} UDense;

static void u_dense_init(UDense *d, uint64_t (*const codes)[U_MAX_MW], int M, uint64_t seed) {
    d->M = M; d->mw = M >> 6;
    memset(d->n_grp, 0, sizeof(d->n_grp));
    uint64_t st = seed ^ 0xD3E5E0F1A2B3C4D5ULL;
    int og = U_OR_GROUP;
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
    d->dense = (uint8_t *)alloc_aligned_zero(64, (size_t)U_V * U_PLANE_W);
    for (int v = 0; v < U_V; v++) {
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

/* ---------- generator clause pools (bucket-locked for pthreads) ---------- */

typedef struct {
    int B, C;
    uint16_t *slot;
    int8_t   *ta;
    uint16_t *inc_pos, *inc_neg;
    uint16_t *upd;
    uint8_t  *mature;
    USpinLock *locks;
} UPool;

static const int U_WT_LOCAL[U_PLANES] = { 320, 190, 100, 60, 180, 90, 25, 15, 10, 10 };
static const int U_WT_MEM[U_PLANES]   = {   0,   0,   0,  0, 220, 160, 60, 380, 120, 60 };

static void u_pool_init(UPool *p, int B, int C, const int plane_on[U_PLANES], int use_ctx, uint64_t *st) {
    p->B = B; p->C = C;
    size_t nc = (size_t)B * C;
    p->slot = (uint16_t *)alloc_aligned_zero(64, nc * U_SLOTS * sizeof(uint16_t));
    p->ta = (int8_t *)alloc_aligned_zero(64, nc * 2 * U_SLOTS);
    p->inc_pos = (uint16_t *)alloc_aligned_zero(64, nc * sizeof(uint16_t));
    p->inc_neg = (uint16_t *)alloc_aligned_zero(64, nc * sizeof(uint16_t));
    p->upd = (uint16_t *)alloc_aligned_zero(64, nc * sizeof(uint16_t));
    p->mature = (uint8_t *)alloc_aligned_zero(64, nc);
    p->locks = (USpinLock *)alloc_aligned_zero(64, (size_t)B * sizeof(USpinLock));
    int has_mem = plane_on[PL_MEMQ0] || plane_on[PL_MEML] || plane_on[PL_MED];
    uint64_t meta_mask = use_ctx ? 255ULL : 63ULL;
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
            int bit = (q == PL_META) ? (int)(splitmix64_next(st) & meta_mask) : (int)(splitmix64_next(st) & 511ULL);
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

/* ---------- Dedicated Occam-Capped Concept-Clause Synthesis Pool ---------- */

typedef struct {
    uint16_t lit[U_SYN_LITS];
    int8_t   ta[U_SYN_LITS];
    uint8_t  inc_mask;
    uint8_t  mature;
    uint16_t upd;
} USynClause;

typedef struct {
    int ws_log;
    USynClause *cl;
    uint16_t   *Ws;
} USynPool;

static void usyn_init(USynPool *sp, int M, int ws_log, uint64_t seed) {
    sp->ws_log = ws_log;
    size_t nc = (size_t)U_SYN_B * U_SYN_C;
    sp->cl = (USynClause *)alloc_aligned_zero(64, nc * sizeof(USynClause));
    sp->Ws = (uint16_t *)alloc_aligned_zero(64, ((size_t)1 << ws_log) * sizeof(uint16_t));
    uint64_t st = seed ^ 0x57E515C1A05EULL;
    for (size_t g = 0; g < nc; g++) {
        for (int l = 0; l < U_SYN_LITS; l++) {
            sp->cl[g].lit[l] = (uint16_t)(splitmix64_next(&st) & (uint64_t)(M - 1));
            sp->cl[g].ta[l] = -4;
        }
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
    return (size_t)U_SYN_B * U_SYN_C * sizeof(USynClause) + ((size_t)1 << sp->ws_log) * sizeof(uint16_t);
}

static inline int usyn_ws_get(const uint16_t *Ws, uint32_t idx, uint8_t tag) {
    uint16_t cell = __atomic_load_n(&Ws[idx], __ATOMIC_RELAXED);
    if ((uint8_t)(cell >> 8) != tag) return 0;
    return (int)(int8_t)(cell & 0xFFU);
}

static inline void usyn_ws_upd(uint16_t *Ws, uint32_t idx, uint8_t tag, int dw, int mt) {
    if (!dw) return;
    if (!mt) {
        uint16_t cell = Ws[idx];
        uint8_t ctag = (uint8_t)(cell >> 8);
        int w = (int)(int8_t)(cell & 0xFFU);
        if (ctag != tag) {
            int aw = w < 0 ? -w : w;
            if (ctag != 0U && aw >= 4) return;
            w = 0;
        }
        w = u_clamp(w + dw, -127, 127);
        Ws[idx] = (uint16_t)(((uint16_t)tag << 8) | (uint8_t)(int8_t)w);
        return;
    }
    uint16_t old = __atomic_load_n(&Ws[idx], __ATOMIC_RELAXED);
    for (int tries = 0; tries < 4; tries++) {
        uint8_t ctag = (uint8_t)(old >> 8);
        int w = (int)(int8_t)(old & 0xFFU);
        if (ctag != tag) {
            int aw = w < 0 ? -w : w;
            if (ctag != 0U && aw >= 4) return;
            w = 0;
        }
        w = u_clamp(w + dw, -127, 127);
        uint16_t nw = (uint16_t)(((uint16_t)tag << 8) | (uint8_t)(int8_t)w);
        if (__atomic_compare_exchange_n(&Ws[idx], &old, nw, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) break;
    }
}

static inline int usyn_eval(const USynClause *c, const uint64_t *z) {
    uint8_t m = __atomic_load_n(&c->inc_mask, __ATOMIC_ACQUIRE);
    if (!m) return 1;
    while (m) {
        int l = __builtin_ctz((unsigned)m);
        m &= (uint8_t)(m - 1U);
        uint16_t idx = c->lit[l];
        if (((z[idx >> 6] >> (idx & 63)) & 1ULL) == 0ULL) return 0;
    }
    return 1;
}

/* ---------- Wall-3 learned directional KV query engine ---------- */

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
    UKVQClause *cl;
    int8_t  *W_val;
    int8_t  *W_rel;
    int8_t  *W_mode;
    uint32_t q_tag[U_QB];
    uint16_t q_seen[U_QB];
    uint8_t *q_bit_cnt;
    uint64_t q_boiler[U_QB][U_MAX_MW];
    USpinLock *locks;            /* per-qb spinlock covering kvq[qb], Qhit/Qmiss/Qexact[qb], syn.cl[qb] */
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
    q->locks = (USpinLock *)alloc_aligned_zero(64, (size_t)U_QB * sizeof(USpinLock));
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

/* ---------- Per-Thread Stream State (URing + UMedState) ---------- */

typedef struct {
    uint16_t ring[U_HIST_CAP];
    int      head, len;
    uint16_t med_cnt[U_MAX_M];
    uint16_t doc_cnt[U_MAX_M];
    int      med_n, doc_n;
    uint64_t z_med[U_MAX_MW];
    uint64_t z_doc[U_MAX_MW];
    uint16_t p1, p2;
    int      reg;
} UMedState;

typedef struct {
    int cap, head, n;
    int s_n, m_n, l_n;
    uint16_t tok[U_MAXW];
    uint16_t prev1[U_MAXW], prev2[U_MAXW], prevtok[U_MAXW];
    uint16_t lpop[U_MAXW], rpop[U_MAXW];
    uint8_t  rstop[U_MAXW];
    uint8_t  ln_cnt[U_MAXW], rn_cnt[U_MAXW];
    int64_t  pos[U_MAXW];
    uint64_t lkey[U_MAXW][U_MAX_MW];
    uint64_t rkey[U_MAXW][U_MAX_MW];
    uint16_t cntW[2 * U_MAX_V];
    uint16_t cntL[2 * U_MAX_V];
    uint16_t cntM[2 * U_MAX_V];
    uint16_t cntS[2 * U_MAX_V];
} URing;

/* ---------- Calibration Tables (L2-resident; thread-local shadow + delta sync for N > 1) ---------- */

typedef struct {
    int16_t  bias_base[U_MAX_NODES];
    uint16_t bias_base_upd[U_MAX_NODES];
    int16_t  bias_reg[U_REGS][U_MAX_NODES];
    uint16_t bias_upd[U_REGS][U_MAX_NODES];
    int16_t  G_base[U_HEADS][2][2][U_LVLS][U_MAX_DEPTH];
    uint16_t G_base_upd[U_HEADS][2][2][U_LVLS];
    int16_t  G[U_REGS][U_HEADS][2][2][U_LVLS][U_MAX_DEPTH];
    uint16_t G_upd[U_REGS][U_HEADS][2][2][U_LVLS];
    int16_t  CW_base[3][U_MAX_DEPTH][8][8];
    uint16_t CW_base_upd[3][U_MAX_DEPTH][8][8];
    int16_t  CW[U_REGS][3][U_MAX_DEPTH][8][8];
    uint16_t CW_upd[U_REGS][3][U_MAX_DEPTH][8][8];
    int16_t  NFw_base[6][U_NG_SLOTS][U_MAX_DEPTH][8];
    int16_t  NFb_base[6][U_NG_SLOTS][U_MAX_DEPTH][8];
    uint16_t NF_base_upd[6][U_NG_SLOTS][U_MAX_DEPTH][8];
    int16_t  NFw[U_REGS][6][U_NG_SLOTS][U_MAX_DEPTH][8];
    int16_t  NFb[U_REGS][6][U_NG_SLOTS][U_MAX_DEPTH][8];
    uint16_t NF_upd[U_REGS][6][U_NG_SLOTS][U_MAX_DEPTH][8];
    int16_t  MedW_base[U_MAX_DEPTH][33];
    int16_t  DocW_base[U_MAX_DEPTH][33];
    uint16_t Med_base_upd[U_MAX_DEPTH][33];
    uint16_t Doc_base_upd[U_MAX_DEPTH][33];
    int16_t  MedW[U_REGS][U_MAX_DEPTH][33];
    int16_t  DocW[U_REGS][U_MAX_DEPTH][33];
    uint16_t Med_upd[U_REGS][U_MAX_DEPTH][33];
    uint16_t Doc_upd[U_REGS][U_MAX_DEPTH][33];
} UCalib;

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
    uint16_t *NC_SKIP;
    UCalib  *cal;
    pthread_mutex_t cal_mu;
    uint8_t  Qhit[U_QTICKS][U_QB][2][U_MAX_DEPTH];
    uint8_t  Qmiss[U_QTICKS][U_QB][2][U_MAX_DEPTH];
    uint8_t  Qexact_hit[U_QTICKS][U_QB];
    uint8_t  Qexact_tot[U_QTICKS][U_QB];
    uint16_t q_syn_cnt[U_QB];
    uint64_t nkey[U_MAX_NODES];
    uint16_t route[U_MAX_V];
    UKVQ     kvq;
    USynPool syn;
    int      plane_on[U_PLANES];
} UModel;

/* Per-thread execution context */
typedef struct {
    UModel   *m;
    UCalib   *cal;       /* points to m->cal in 1-thread/eval, or private shadow in multi-thread */
    UCalib   *cal_base;  /* snapshot at last sync (multi-thread only) */
    URing    *ring;
    UMedState med;
    uint64_t  rng;
    int       lr16;
    int       mt;        /* 1 when running multi-thread training */
} UWorker;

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
    int syn_on, syn_b, n_syn;
    uint64_t syn_ck[U_MAX_K + U_SYN_C + 8];
    int16_t  syn_cl[U_MAX_K + U_SYN_C + 8];
    int cand_ok[U_HEADS];
    uint32_t cand_leaf[U_HEADS];
    uint16_t cand_tok[U_HEADS];
    int lvl[U_HEADS];
    int dir_bit[U_HEADS];
    int l_far;
    int cache_on, med_tree_on, doc_tree_on;
    int nng;
    uint64_t ngk[U_NG_SLOTS];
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
    return (uint32_t)(((ck ^ m->nkey[n]) * 0x9E3779B97F4A7C15ULL) >> (64 - m->cfg.ws_log));
}

static inline uint8_t u_wstag(const UModel *m, uint64_t ck, int n) {
    uint8_t tg = (uint8_t)(((ck ^ m->nkey[n]) * 0xBF58476D1CE4E5B9ULL) >> 56);
    return tg ? tg : 1U;
}

static inline uint32_t u_nc_idx(const UModel *m, uint64_t key, int n) {
    return (uint32_t)(((key ^ m->nkey[n]) * 0x9FB21C651E98DF25ULL) >> (64 - m->cfg.nclog));
}

static inline uint32_t u_ncskip_idx(const UModel *m, uint64_t key, int n) {
    return (uint32_t)(((key ^ m->nkey[n]) * 0x9FB21C651E98DF25ULL) >> (64 - m->cfg.ncskip_log));
}

/* ---------- model init, byte accounting, weight hash ---------- */

static void u_model_init(UModel *m, const UCfg *cfg, uint64_t (*codes)[U_MAX_MW],
                         const uint32_t *counts, int cb_M, int cb_K) {
    memset(m, 0, sizeof(*m));
    m->cfg = *cfg;
    m->cb_M = cb_M; m->cb_mw = cb_M >> 6; m->cb_K = cb_K;
    m->codes = codes;
    pthread_mutex_init(&m->cal_mu, NULL);
    m->cal = (UCalib *)alloc_aligned_zero(64, sizeof(UCalib));
    for (int q = 0; q < U_PLANES; q++) m->plane_on[q] = 1;
    if (!cfg->use_ctx) { m->plane_on[PL_MED] = 0; m->plane_on[PL_DOC] = 0; }
    if (!cfg->use_kv) {
        m->plane_on[PL_MEML] = 0; m->plane_on[PL_MEMQ0] = 0;
        m->plane_on[PL_MEMQ1] = 0;
        if (!cfg->use_ctx) m->plane_on[PL_META] = 0;
    }
    if (cfg->ticks < 2) m->plane_on[PL_MEMQ1] = 0;
    u_build_reg_protos(codes, counts, cb_M, cb_K, m->reg_proto);
    u_dense_init(&m->dense, codes, cb_M, cfg->seed);
    uint64_t st = cfg->seed ^ 0x5EED5EED12345678ULL;
    for (int t = 0; t < 2; t++) u_pool_init(&m->tab[t], cfg->B, cfg->C, m->plane_on, cfg->use_ctx, &st);
    m->W = (int8_t *)alloc_aligned_zero(64, (size_t)1 << cfg->wlog);
    for (int o = 0; o < 6; o++)
        for (int k = 0; k < U_NG_SLOTS; k++)
            for (int d = 0; d < U_DEPTH; d++)
                for (int q = 0; q < 8; q++)
                    m->cal->NFw_base[o][k][d][q] = (int16_t)(cfg->nfw_init << U_FRAC);
    m->NC = cfg->nclog ? (uint16_t *)alloc_aligned_zero(64, ((size_t)1 << cfg->nclog) * sizeof(uint16_t)) : NULL;
    m->NC_SKIP = (cfg->nclog && cfg->use_ctx && cfg->ncskip_log)
        ? (uint16_t *)alloc_aligned_zero(64, ((size_t)1 << cfg->ncskip_log) * sizeof(uint16_t)) : NULL;
    for (int n = 0; n < U_NODES; n++) m->nkey[n] = u_mix64((uint64_t)n * 0x632BE59BD9B4E019ULL ^ cfg->seed);
    int half = cfg->B / 2, lg = 0;
    while ((1 << lg) < half) lg++;
    for (int v = 0; v < U_V; v++) {
        if (v < half) m->route[v] = (uint16_t)v;
        else m->route[v] = (uint16_t)(half + (int)(U_W2LEAF[v] >> (U_DEPTH - lg)));
    }
    if (cfg->use_kv) {
        ukvq_init(&m->kvq, cb_M, cfg->seed);
        usyn_init(&m->syn, cb_M, cfg->ws_log, cfg->seed);
    }
}

static size_t u_model_bytes(const UModel *m) {
    size_t nc = (size_t)m->cfg.B * (size_t)m->cfg.C;
    size_t b = 0;
    b += 2 * nc * 2 * U_SLOTS;
    b += 2 * nc * U_SLOTS * sizeof(uint16_t);
    b += (size_t)1 << m->cfg.wlog;
    if (m->NC) b += ((size_t)1 << m->cfg.nclog) * sizeof(uint16_t);
    if (m->NC_SKIP) b += ((size_t)1 << m->cfg.ncskip_log) * sizeof(uint16_t);
    int ngs = m->cfg.extra_skips ? U_NG_SLOTS : 7;
    size_t base_sz = (size_t)U_NODES * sizeof(int16_t) +
                     (size_t)U_HEADS * 2 * 2 * U_LVLS * (size_t)U_DEPTH * sizeof(int16_t) +
                     3 * (size_t)U_DEPTH * 8 * 8 * sizeof(int16_t) +
                     2 * 6 * (size_t)ngs * (size_t)U_DEPTH * 8 * sizeof(int16_t) +
                     2 * (size_t)U_DEPTH * 33 * sizeof(int16_t);
    b += base_sz;
    if (m->cfg.use_regs) b += U_REGS * base_sz;
    b += (size_t)U_QTICKS * U_QB * 2 * (size_t)U_DEPTH * 2 +
         sizeof(m->Qexact_hit) + sizeof(m->Qexact_tot) + sizeof(m->q_syn_cnt);
    b += (size_t)U_V * (size_t)m->cb_mw * sizeof(uint64_t);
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
        size_t nc = (size_t)m->tab[t].B * (size_t)m->tab[t].C;
        h = fnv1a(h, (const uint8_t *)m->tab[t].ta, nc * 2 * U_SLOTS);
    }
    h = fnv1a(h, (const uint8_t *)m->W, (size_t)1 << m->cfg.wlog);
    h = fnv1a(h, (const uint8_t *)m->cal->bias_base, (size_t)U_NODES * sizeof(int16_t));
    for (int r = 0; r < U_REGS; r++)
        h = fnv1a(h, (const uint8_t *)m->cal->bias_reg[r], (size_t)U_NODES * sizeof(int16_t));
    h = fnv1a(h, (const uint8_t *)m->cal->G_base, sizeof(m->cal->G_base));
    h = fnv1a(h, (const uint8_t *)m->cal->G, sizeof(m->cal->G));
    h = fnv1a(h, (const uint8_t *)m->Qhit, sizeof(m->Qhit));
    h = fnv1a(h, (const uint8_t *)m->Qmiss, sizeof(m->Qmiss));
    h = fnv1a(h, (const uint8_t *)m->Qexact_hit, sizeof(m->Qexact_hit));
    h = fnv1a(h, (const uint8_t *)m->Qexact_tot, sizeof(m->Qexact_tot));
    h = fnv1a(h, (const uint8_t *)m->cal->CW_base, sizeof(m->cal->CW_base));
    h = fnv1a(h, (const uint8_t *)m->cal->CW, sizeof(m->cal->CW));
    h = fnv1a(h, (const uint8_t *)m->cal->NFw_base, sizeof(m->cal->NFw_base));
    h = fnv1a(h, (const uint8_t *)m->cal->NFb_base, sizeof(m->cal->NFb_base));
    h = fnv1a(h, (const uint8_t *)m->cal->NFw, sizeof(m->cal->NFw));
    h = fnv1a(h, (const uint8_t *)m->cal->NFb, sizeof(m->cal->NFb));
    h = fnv1a(h, (const uint8_t *)m->cal->MedW_base, sizeof(m->cal->MedW_base));
    h = fnv1a(h, (const uint8_t *)m->cal->DocW_base, sizeof(m->cal->DocW_base));
    h = fnv1a(h, (const uint8_t *)m->cal->MedW, sizeof(m->cal->MedW));
    h = fnv1a(h, (const uint8_t *)m->cal->DocW, sizeof(m->cal->DocW));
    if (m->NC) h = fnv1a(h, (const uint8_t *)m->NC, ((size_t)1 << m->cfg.nclog) * sizeof(uint16_t));
    if (m->NC_SKIP) h = fnv1a(h, (const uint8_t *)m->NC_SKIP, ((size_t)1 << m->cfg.ncskip_log) * sizeof(uint16_t));
    if (m->cfg.use_kv && m->kvq.W_val) {
        h = fnv1a(h, (const uint8_t *)m->kvq.W_val, (size_t)U_QTICKS * (size_t)U_QB * (size_t)m->cb_M);
        h = fnv1a(h, (const uint8_t *)m->kvq.W_rel, (size_t)U_QTICKS * (size_t)U_QB * (size_t)m->cb_M);
        h = fnv1a(h, (const uint8_t *)m->kvq.W_mode, (size_t)m->kvq.total_c * 3);
    }
    if (m->cfg.use_kv && m->syn.Ws)
        h = fnv1a(h, (const uint8_t *)m->syn.Ws, ((size_t)1 << m->cfg.ws_log) * sizeof(uint16_t));
    return h;
}

/* ---------- Maturity-Aware Calibration Delta Sync (for --threads > 1) ---------- */

static inline void u_sync_cell(int16_t *gv, uint16_t *gu, int16_t *lv, uint16_t *lu,
                               int16_t *bv, uint16_t *bu, int lo, int hi, int cons, uint16_t thresh, int nt) {
    int32_t d = (int32_t)*lv - (int32_t)*bv;
    int32_t dupd = (int32_t)*lu - (int32_t)*bu;
    if (d != 0 || dupd > 0) {
        int32_t g_old = (int32_t)*gv;
        int32_t drift = g_old - (int32_t)*bv;
        uint32_t gu_old = (uint32_t)*gu;
        int32_t other_upd = (gu_old > (uint32_t)*bu) ? (int32_t)(gu_old - (uint32_t)*bu) : 0;
        int32_t g_new;
        if (cons && *bu < thresh && gu_old >= thresh) {
            /* Another thread crossed the maturity threshold during this stride: damp to 1/32 */
            g_new = g_old + (d / 32);
        } else if (other_upd > 0 && (other_upd + dupd) >= 16) {
            /* Hot cell touched concurrently before uint16 saturation: update-weighted blend */
            int32_t w_loc = dupd > 0 ? dupd : 1;
            g_new = (g_old * other_upd + (int32_t)*lv * w_loc) / (other_upd + w_loc);
        } else if (drift != 0 && gu_old >= 65535U) {
            /* Hot cell touched concurrently after uint16 saturation (100M+ runs): FedAvg blend */
            int32_t denom = nt > 1 ? nt : 2;
            g_new = ((denom - 1) * g_old + (int32_t)*lv) / denom;
        } else {
            /* Rare or uncontended cell: exact additive update */
            g_new = g_old + d;
        }
        *gv = (int16_t)u_clamp(g_new, lo, hi);
        uint32_t nu = gu_old + (uint32_t)(dupd > 0 ? dupd : 0);
        *gu = (uint16_t)(nu > 65535U ? 65535U : nu);
    }
    *lv = *gv; *bv = *gv;
    *lu = *gu; *bu = *gu;
}

static void u_calib_sync(UWorker *wk) {
    UModel *m = wk->m;
    UCalib *g = m->cal, *l = wk->cal, *b = wk->cal_base;
    int cons = m->cfg.consolidate, ur = m->cfg.use_regs, nt = m->cfg.threads;
    int ngs = m->cfg.extra_skips ? U_NG_SLOTS : 7;
    pthread_mutex_lock(&m->cal_mu);
    for (int n = 0; n < U_NODES; n++) {
        u_sync_cell(&g->bias_base[n], &g->bias_base_upd[n], &l->bias_base[n], &l->bias_base_upd[n],
                    &b->bias_base[n], &b->bias_base_upd[n], -U_FMAX, U_FMAX, cons, 128U, nt);
        if (ur) {
            for (int r = 0; r < U_REGS; r++)
                u_sync_cell(&g->bias_reg[r][n], &g->bias_upd[r][n], &l->bias_reg[r][n], &l->bias_upd[r][n],
                            &b->bias_reg[r][n], &b->bias_upd[r][n], -U_FMAX, U_FMAX, cons, 2048U, nt);
        }
    }
    for (int h = 0; h < U_HEADS; h++)
        for (int ae = 0; ae < 2; ae++)
            for (int db = 0; db < 2; db++)
                for (int lv = 0; lv < U_LVLS; lv++) {
                    uint16_t gu0 = g->G_base_upd[h][ae][db][lv], lu0 = l->G_base_upd[h][ae][db][lv], bu0 = b->G_base_upd[h][ae][db][lv];
                    for (int d = 0; d < U_DEPTH; d++) {
                        uint16_t tgu = gu0, tlu = lu0, tbu = bu0;
                        u_sync_cell(&g->G_base[h][ae][db][lv][d], &tgu, &l->G_base[h][ae][db][lv][d], &tlu,
                                    &b->G_base[h][ae][db][lv][d], &tbu, -U_FMAX, U_FMAX, cons, 256U, nt);
                    }
                    uint32_t nu = (uint32_t)gu0 + (uint32_t)(lu0 > bu0 ? lu0 - bu0 : 0);
                    g->G_base_upd[h][ae][db][lv] = l->G_base_upd[h][ae][db][lv] = b->G_base_upd[h][ae][db][lv] =
                        (uint16_t)(nu > 65535U ? 65535U : nu);
                    if (ur) {
                        for (int r = 0; r < U_REGS; r++) {
                            uint16_t rgu = g->G_upd[r][h][ae][db][lv], rlu = l->G_upd[r][h][ae][db][lv], rbu = b->G_upd[r][h][ae][db][lv];
                            for (int d = 0; d < U_DEPTH; d++) {
                                uint16_t tgu = rgu, tlu = rlu, tbu = rbu;
                                u_sync_cell(&g->G[r][h][ae][db][lv][d], &tgu, &l->G[r][h][ae][db][lv][d], &tlu,
                                            &b->G[r][h][ae][db][lv][d], &tbu, -U_FMAX, U_FMAX, cons, 4096U, nt);
                            }
                            uint32_t rnu = (uint32_t)rgu + (uint32_t)(rlu > rbu ? rlu - rbu : 0);
                            g->G_upd[r][h][ae][db][lv] = l->G_upd[r][h][ae][db][lv] = b->G_upd[r][h][ae][db][lv] =
                                (uint16_t)(rnu > 65535U ? 65535U : rnu);
                        }
                    }
                }
    for (int s = 0; s < 3; s++)
        for (int d = 0; d < U_DEPTH; d++)
            for (int a = 0; a < 8; a++)
                for (int c = 0; c < 8; c++) {
                    u_sync_cell(&g->CW_base[s][d][a][c], &g->CW_base_upd[s][d][a][c],
                                &l->CW_base[s][d][a][c], &l->CW_base_upd[s][d][a][c],
                                &b->CW_base[s][d][a][c], &b->CW_base_upd[s][d][a][c], -U_FMAX, U_FMAX, cons, 256U, nt);
                    if (ur) {
                        for (int r = 0; r < U_REGS; r++)
                            u_sync_cell(&g->CW[r][s][d][a][c], &g->CW_upd[r][s][d][a][c],
                                        &l->CW[r][s][d][a][c], &l->CW_upd[r][s][d][a][c],
                                        &b->CW[r][s][d][a][c], &b->CW_upd[r][s][d][a][c], -U_FMAX, U_FMAX, cons, 4096U, nt);
                    }
                }
    for (int o = 0; o < 6; o++)
        for (int k = 0; k < ngs; k++)
            for (int d = 0; d < U_DEPTH; d++)
                for (int q = 0; q < 8; q++) {
                    uint16_t gu0 = g->NF_base_upd[o][k][d][q], lu0 = l->NF_base_upd[o][k][d][q], bu0 = b->NF_base_upd[o][k][d][q];
                    uint16_t t1 = gu0, t2 = lu0, t3 = bu0;
                    u_sync_cell(&g->NFb_base[o][k][d][q], &t1, &l->NFb_base[o][k][d][q], &t2,
                                &b->NFb_base[o][k][d][q], &t3, -U_FMAX, U_FMAX, cons, 256U, nt);
                    t1 = gu0; t2 = lu0; t3 = bu0;
                    u_sync_cell(&g->NFw_base[o][k][d][q], &t1, &l->NFw_base[o][k][d][q], &t2,
                                &b->NFw_base[o][k][d][q], &t3, -32000, 32000, cons, 256U, nt);
                    g->NF_base_upd[o][k][d][q] = l->NF_base_upd[o][k][d][q] = b->NF_base_upd[o][k][d][q] = t1;
                    if (ur) {
                        for (int r = 0; r < U_REGS; r++) {
                            uint16_t rgu = g->NF_upd[r][o][k][d][q], rlu = l->NF_upd[r][o][k][d][q], rbu = b->NF_upd[r][o][k][d][q];
                            uint16_t rt1 = rgu, rt2 = rlu, rt3 = rbu;
                            u_sync_cell(&g->NFb[r][o][k][d][q], &rt1, &l->NFb[r][o][k][d][q], &rt2,
                                        &b->NFb[r][o][k][d][q], &rt3, -U_FMAX, U_FMAX, cons, 4096U, nt);
                            rt1 = rgu; rt2 = rlu; rt3 = rbu;
                            u_sync_cell(&g->NFw[r][o][k][d][q], &rt1, &l->NFw[r][o][k][d][q], &rt2,
                                        &b->NFw[r][o][k][d][q], &rt3, -32000, 32000, cons, 4096U, nt);
                            g->NF_upd[r][o][k][d][q] = l->NF_upd[r][o][k][d][q] = b->NF_upd[r][o][k][d][q] = rt1;
                        }
                    }
                }
    for (int d = 0; d < U_DEPTH; d++)
        for (int idx = 0; idx < 33; idx++) {
            u_sync_cell(&g->MedW_base[d][idx], &g->Med_base_upd[d][idx], &l->MedW_base[d][idx], &l->Med_base_upd[d][idx],
                        &b->MedW_base[d][idx], &b->Med_base_upd[d][idx], -U_FMAX, U_FMAX, cons, 256U, nt);
            u_sync_cell(&g->DocW_base[d][idx], &g->Doc_base_upd[d][idx], &l->DocW_base[d][idx], &l->Doc_base_upd[d][idx],
                        &b->DocW_base[d][idx], &b->Doc_base_upd[d][idx], -U_FMAX, U_FMAX, cons, 256U, nt);
            if (ur) {
                for (int r = 0; r < U_REGS; r++) {
                    u_sync_cell(&g->MedW[r][d][idx], &g->Med_upd[r][d][idx], &l->MedW[r][d][idx], &l->Med_upd[r][d][idx],
                                &b->MedW[r][d][idx], &b->Med_upd[r][d][idx], -U_FMAX, U_FMAX, cons, 4096U, nt);
                    u_sync_cell(&g->DocW[r][d][idx], &g->Doc_upd[r][d][idx], &l->DocW[r][d][idx], &l->Doc_upd[r][d][idx],
                                &b->DocW[r][d][idx], &b->Doc_upd[r][d][idx], -U_FMAX, U_FMAX, cons, 4096U, nt);
                }
            }
        }
    pthread_mutex_unlock(&m->cal_mu);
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

static void u_med_push(UWorker *wk, uint16_t w) {
    const UModel *m = wk->m;
    UMedState *ms = &wk->med;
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

/* ---------- KV ring ops ---------- */

static void u_ring_reset(URing *r) {
    r->head = 0; r->n = 0; r->s_n = 0; r->m_n = 0; r->l_n = 0;
    size_t csz = (size_t)(2 * U_V) * sizeof(uint16_t);
    memset(r->cntW, 0, csz);
    memset(r->cntL, 0, csz);
    memset(r->cntM, 0, csz);
    memset(r->cntS, 0, csz);
}

static inline void u_cnt_add(uint16_t *cnt, uint16_t w, int delta) {
    uint32_t leaf = U_W2LEAF[w];
    for (int d = 1; d <= U_DEPTH; d++) {
        int idx = (1 << d) - 1 + (int)(leaf >> (U_DEPTH - d));
        cnt[idx] = (uint16_t)(cnt[idx] + delta);
    }
}

static void u_ring_evict(UWorker *wk, int64_t t_now) {
    const UModel *m = wk->m;
    URing *r = wk->ring;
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

static void u_ring_insert(UWorker *wk, const uint16_t *toks, int64_t i, int64_t lo_bound) {
    const UModel *m = wk->m;
    uint16_t w = toks[i];
    if (w < U_STOP || w == 1U) return;
    URing *r = wk->ring;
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

static void u_ring_extend_right(UWorker *wk, uint16_t w, int64_t tn) {
    const UModel *m = wk->m;
    URing *r = wk->ring;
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

static inline int ukvq_key_norm(const UModel *m, const uint64_t *q, const uint64_t *k, uint16_t kpop) {
    if (!kpop) return 0;
    int soft = m->cb_K * 3;
    int base = m->cb_K * 4;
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

static void u_forward(UWorker *wk, UFwd *f, const uint16_t *toks, int64_t t, int64_t lo_bound) {
    UModel *m = wk->m;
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
    f->syn_on = 0; f->n_syn = 0; f->reg = c->use_regs ? wk->med.reg : 0;
    memset(f->z_mem0, 0, (size_t)m->cb_mw * sizeof(uint64_t));

    u_extract_query(toks, t, lo_bound, f->q_arr, &f->q_len, &f->q_min_pos, &f->after_eos);

    /* Order-aware medium-range syntax bits in PL_META[64..223] + optional prev function word */
    uint16_t pfunc = 0;
    if (c->use_ctx || c->use_kv) {
        memset(f->buf_meta, 0, sizeof(f->buf_meta));
        if (c->use_ctx) {
            int spos = 0;
            for (int k = 0; k < 32 && t - k >= lo_bound; k++) {
                uint16_t wk_tok = toks[t - k];
                if (wk_tok == 0U) break;
                spos++;
                if (k >= 4 && k <= 8 && wk_tok >= 2U && wk_tok < 50U) {
                    f->buf_meta[64 + (wk_tok - 2U)] = 1U;
                    if (!pfunc) pfunc = wk_tok;
                } else if (k >= 9 && k <= 16 && wk_tok >= 2U && wk_tok < 50U) {
                    f->buf_meta[112 + (wk_tok - 2U)] = 1U;
                    if (!pfunc && k <= 12) pfunc = wk_tok;
                }
                if (k >= 1 && k <= 8 && wk_tok < 24U) f->buf_meta[192 + wk_tok] = 1U;
            }
            for (int k = 0; k < spos && k < 32; k++) f->buf_meta[160 + k] = 1U;
            if (c->use_regs) f->buf_meta[216 + f->reg] = 1U;
        }
        f->pl[PL_META] = f->buf_meta;
    }

    /* Organ 1: Multi-Scale Medium-Range Concept State */
    f->med_tree_on = 0; f->doc_tree_on = 0;
    if (c->use_ctx) {
        if (wk->med.med_n > 0) {
            memcpy(f->z_med, wk->med.z_med, (size_t)m->cb_mw * sizeof(uint64_t));
            u_dense_of_code(&m->dense, f->z_med, f->buf_med);
            f->pl[PL_MED] = f->buf_med;
            f->med_tree_on = c->ctx_tree;
        }
        if (wk->med.doc_n > 0) {
            memcpy(f->z_doc, wk->med.z_doc, (size_t)m->cb_mw * sizeof(uint64_t));
            u_dense_of_code(&m->dense, f->z_doc, f->buf_doc);
            f->pl[PL_DOC] = f->buf_doc;
            f->doc_tree_on = c->ctx_tree;
        }
    }

    /* Organ 2: Schema-Free Directional KV Attention */
    if (c->use_kv) {
        const URing *r = wk->ring;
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

        int run_q = (f->q_len >= 1 && r->n > 0 && (f->after_eos || f->q_len >= 2));
        if (run_q) {
            uint16_t q0 = f->q_arr[0];
            uint16_t q1 = (f->q_len > 1) ? f->q_arr[1] : 0U;
            uint64_t qh = u_mix64(u_hash_code(mw, m->codes[q0]) ^ (u_hash_code(mw, m->codes[q1]) * 0x9E3779B97F4A7C15ULL));
            int b0 = (int)(qh & (U_QB - 1));
            int b1 = b0 ^ 1;
            f->qtag = (uint32_t)(qh >> 32) | 1U;
            uint32_t t0 = __atomic_load_n(&m->kvq.q_tag[b0], __ATOMIC_RELAXED);
            uint32_t t1 = __atomic_load_n(&m->kvq.q_tag[b1], __ATOMIC_RELAXED);
            uint16_t s0 = __atomic_load_n(&m->kvq.q_seen[b0], __ATOMIC_RELAXED);
            uint16_t s1 = __atomic_load_n(&m->kvq.q_seen[b1], __ATOMIC_RELAXED);
            if (t0 == f->qtag) { f->qb = b0; f->q_owned = 1; }
            else if (t1 == f->qtag) { f->qb = b1; f->q_owned = 1; }
            else { f->qb = (s1 < s0) ? b1 : b0; f->q_owned = 0; }
            int use_boiler = (f->q_owned && __atomic_load_n(&m->kvq.q_seen[f->qb], __ATOMIC_RELAXED) >= 8U);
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
                    if (wk->mt) u_spin_lock(&m->kvq.locks[f->qb]);
                    ukvq_eval_clauses(m, 0, f->qb, f->x_q[0], f->Q_val[0], f->Q_rel[0], &f->rel_on[0],
                                      &f->g_L[0], &f->g_R[0], &f->g_val[0], f->q_fires[0]);
                    if (wk->mt) u_spin_unlock(&m->kvq.locks[f->qb]);
                } else {
                    memset(f->Q_val[0], 0, (size_t)mw * sizeof(uint64_t));
                    memset(f->Q_rel[0], 0, (size_t)mw * sizeof(uint64_t));
                    f->rel_on[0] = 0;
                    f->g_L[0] = 8; f->g_R[0] = 4; f->g_val[0] = 0;
                    for (int ci = 0; ci < U_QC; ci++) f->q_fires[0][ci] = (ci == 0);
                }
            }
        }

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

        int bestL = -1, lvL = -1, bestV = -1, scV = 0;
        int bestQ0 = -1, scQ0 = -(1 << 29), kwinQ0 = 0, dirQ0 = 0;
        int do_q0 = f->q_valid && (f->after_eos || f->q_owned);
        int q0_max_dist = f->after_eos ? c->W : (c->W < 512 ? c->W : 512);
        int rel0_is_R = (f->g_R[0] > f->g_L[0]);
        for (int k = 0; k < r->n; k++) {
            int s = u_ring_slot(r, k);
            int64_t dist = t - r->pos[s];
            if (dist >= c->W) break;
            if (dist >= 512 && (!do_q0 || dist >= q0_max_dist) && (bestL >= 0 || !p1)) break;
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
            if (do_q0 && dist < q0_max_dist && r->pos[s] < f->q_min_pos) {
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

        /* Wall-3 Tick 1 (multi-hop chaining at clause boundaries) */
        if (c->ticks >= 2 && f->after_eos && f->q_valid && bestQ0 >= 0) {
            memcpy(f->q_work1, m->codes[r->tok[bestQ0]], (size_t)mw * sizeof(uint64_t));
            uint64_t r3[U_MAX_MW];
            u_rotL(mw, f->q_work1, r3, 3);
            for (int z = 0; z < mw; z++) f->x_q[1][z] = f->x_q[0][z] | r3[z];
            if (f->q_owned) {
                if (wk->mt) u_spin_lock(&m->kvq.locks[f->qb]);
                ukvq_eval_clauses(m, 1, f->qb, f->x_q[1], f->Q_val[1], f->Q_rel[1], &f->rel_on[1],
                                  &f->g_L[1], &f->g_R[1], &f->g_val[1], f->q_fires[1]);
                if (wk->mt) u_spin_unlock(&m->kvq.locks[f->qb]);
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

    /* Dedicated Tagged Zero-Collision Occam-Capped Synthesis Pool */
    if (c->use_kv && f->after_eos && f->q_valid && f->q_owned &&
        __atomic_load_n(&m->kvq.q_seen[f->qb], __ATOMIC_RELAXED) >= 12U &&
        f->cand_ok[HD_Q0] && f->lvl[HD_Q0] >= 3 && m->syn.cl) {
        int boiler_pop = u_pop(m->cb_mw, m->kvq.q_boiler[f->qb]);
        int etot0 = __atomic_load_n(&m->Qexact_tot[0][f->qb], __ATOMIC_RELAXED);
        int ehit0 = __atomic_load_n(&m->Qexact_hit[0][f->qb], __ATOMIC_RELAXED);
        int etot1 = __atomic_load_n(&m->Qexact_tot[1][f->qb], __ATOMIC_RELAXED);
        int ehit1 = __atomic_load_n(&m->Qexact_hit[1][f->qb], __ATOMIC_RELAXED);
        int structured_non_ext = (boiler_pop >= m->cb_K + (m->cb_K >> 2)) &&
                                 (etot0 >= 8 && ehit0 * 12 < etot0) &&
                                 (etot1 < 8 || ehit1 * 12 < etot1);
        if (structured_non_ext) {
            f->syn_on = 1;
            f->syn_b = f->qb;
            int ns = 0;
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
    f->ba = (int)m->route[l0] % c->B;
    f->bb = (f->after_eos && f->q_valid) ? (f->qb % c->B) : ((int)m->route[l1] % c->B);
    f->nf = 0;
    for (int tb = 0; tb < 2; tb++) {
        const UPool *p = &m->tab[tb];
        int b = tb == 0 ? f->ba : f->bb;
        size_t g0 = (size_t)b * (size_t)p->C;
        for (int cc = 0; cc < p->C; cc++) {
            size_t g = g0 + (size_t)cc;
            int fire;
            if (cc == 0) fire = 1;
            else {
                uint16_t ip = __atomic_load_n(&p->inc_pos[g], __ATOMIC_ACQUIRE);
                uint16_t in = __atomic_load_n(&p->inc_neg[g], __ATOMIC_ACQUIRE);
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

    /* Space-saving 4-gram (NC) + uncrowded skip-bigrams (NC_SKIP) */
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
            uint16_t pc = (wk->med.p1 == l0) ? wk->med.p2 : wk->med.p1;
            if (pc && pc != l0 && pc != l1 && pc != l2)
                f->ngk[6] = u_mix64(0xC07E51ULL ^ ((uint64_t)pc << 16) ^ (uint64_t)l0);
            if (c->extra_skips) {
                if (c->ngram >= 4 && t - 3 >= lo_bound)
                    f->ngk[7] = u_mix64(0x7B526142ULL ^ ((uint64_t)l3 << 16) ^ (uint64_t)l0);
                if (pfunc && pfunc != l0 && pfunc != l1)
                    f->ngk[8] = u_mix64(0xF057C101ULL ^ ((uint64_t)pfunc << 16) ^ (uint64_t)l0);
            }
        }
    }
    f->cache_on = c->use_kv && c->cache;
}

static inline int u_nc_gather(const UModel *m, const UFwd *f, int n, int n0[U_NG_SLOTS], int n1[U_NG_SLOTS]) {
    int hi = 0;
    int ngs = m->cfg.extra_skips ? U_NG_SLOTS : 7;
    for (int k = 0; k < ngs; k++) {
        n0[k] = 0; n1[k] = 0;
        if (!f->ngk[k]) continue;
        uint16_t cell = (k >= 5 && m->NC_SKIP)
            ? __atomic_load_n(&m->NC_SKIP[u_ncskip_idx(m, f->ngk[k], n)], __ATOMIC_RELAXED)
            : __atomic_load_n(&m->NC[u_nc_idx(m, f->ngk[k], n)], __ATOMIC_RELAXED);
        if ((cell >> 10) == (uint16_t)(f->ngk[k] >> 58)) { n0[k] = (cell >> 5) & 31; n1[k] = cell & 31; }
        if (k < 4 && n0[k] + n1[k] > 0) hi = k + 1;
    }
    return hi;
}

static inline int u_code_delta(const UModel *m, const uint64_t *code, int d, uint32_t prefix, int n) {
    int mw = m->cb_mw, delta;
    if (d <= U_NSIG_MAXD) {
        delta = u_pop_and(mw, code, U_NSIG[n][1]) - u_pop_and(mw, code, U_NSIG[n][0]);
    } else if (d == U_DEPTH - 2) {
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

static inline void u_prefetch_node(const UModel *m, const UFwd *f, int n) {
    for (int k = 0; k < f->nf; k++)
        __builtin_prefetch(&m->W[u_widx(m, f->ck[k], n)], 0, 0);
    if (m->NC && f->nng) {
        int ngs = m->cfg.extra_skips ? U_NG_SLOTS : 7;
        for (int k = 0; k < ngs; k++) {
            if (!f->ngk[k]) continue;
            if (k >= 5 && m->NC_SKIP)
                __builtin_prefetch(&m->NC_SKIP[u_ncskip_idx(m, f->ngk[k], n)], 0, 0);
            else
                __builtin_prefetch(&m->NC[u_nc_idx(m, f->ngk[k], n)], 0, 0);
        }
    }
}

static inline int32_t u_node_logit(const UWorker *wk, const UFwd *f, int d, uint32_t prefix, int do_pf) {
    const UModel *m = wk->m;
    const UCalib *cal = wk->cal;
    const URing *r = wk->ring;
    int n = (1 << d) - 1 + (int)prefix;
    if (f->syn_on) {
        int32_t s_syn = 0;
        for (int k = 0; k < f->n_syn; k++) {
            int w = usyn_ws_get(m->syn.Ws, u_wsidx(m, f->syn_ck[k], n), u_wstag(m, f->syn_ck[k], n));
            s_syn += (f->syn_cl[k] == 0) ? (w << 2) : w;
        }
        if (__atomic_load_n(&m->q_syn_cnt[f->qb], __ATOMIC_RELAXED) >= 8U) {
            return (m->cfg.syn_scale * s_syn) >> U_FRAC;
        }
    }

    if (do_pf) u_prefetch_node(m, f, n);

    int rg = f->reg, ur = m->cfg.use_regs;
    int32_t s_loc = 0;
    for (int k = 0; k < f->nf; k++)
        s_loc += __atomic_load_n(&m->W[u_widx(m, f->ck[k], n)], __ATOMIC_RELAXED);
    int32_t fine = (int32_t)cal->bias_base[n] + (ur ? (int32_t)cal->bias_reg[rg][n] : 0) + m->cfg.wscale * s_loc;

    if (f->syn_on) {
        int32_t s_syn = 0;
        for (int k = 0; k < f->n_syn; k++) {
            int w = usyn_ws_get(m->syn.Ws, u_wsidx(m, f->syn_ck[k], n), u_wstag(m, f->syn_ck[k], n));
            s_syn += (f->syn_cl[k] == 0) ? (w << 2) : w;
        }
        fine += m->cfg.syn_scale * s_syn;
    }

    for (int h = 0; h < U_HEADS; h++) {
        if (!f->cand_ok[h]) continue;
        if ((f->cand_leaf[h] >> (U_DEPTH - d)) != prefix) continue;
        int g = (int)cal->G_base[h][f->after_eos][f->dir_bit[h]][f->lvl[h]][d] +
                (ur ? (int)cal->G[rg][h][f->after_eos][f->dir_bit[h]][f->lvl[h]][d] : 0);
        if (h == HD_L && f->l_far) g >>= 1;
        if (h >= HD_Q0 && f->after_eos && f->q_valid && f->q_owned) {
            int tk = h - HD_Q0, db = f->dir_bit[h];
            int etot = __atomic_load_n(&m->Qexact_tot[tk][f->qb], __ATOMIC_RELAXED);
            int ehit = __atomic_load_n(&m->Qexact_hit[tk][f->qb], __ATOMIC_RELAXED);
            if (etot >= 8 && ehit * 12 < etot) continue;
            if (m->cfg.ticks >= 2) {
                int otk = 1 - tk;
                int otot = __atomic_load_n(&m->Qexact_tot[otk][f->qb], __ATOMIC_RELAXED);
                int ohit = __atomic_load_n(&m->Qexact_hit[otk][f->qb], __ATOMIC_RELAXED);
                if (etot >= 8 && otot >= 8 && ohit * etot >= 2 * ehit * otot && ohit * 6 >= otot) continue;
            }
            int nh = __atomic_load_n(&m->Qhit[tk][f->qb][db][d], __ATOMIC_RELAXED);
            int nm = __atomic_load_n(&m->Qmiss[tk][f->qb][db][d], __ATOMIC_RELAXED);
            if (nh > nm) {
                int clo = (int)U_CLO[nm][nh] << U_FRAC;
                g += (f->lvl[h] >= 4) ? clo : (clo >> 1);
            }
        }
        fine += u_bit(d, f->cand_leaf[h]) ? g : -g;
    }

    if (f->med_tree_on) {
        int idx = u_code_delta(m, f->z_med, d, prefix, n);
        fine += (int32_t)cal->MedW_base[d][idx] + (ur ? (int32_t)cal->MedW[rg][d][idx] : 0);
    }
    if (f->doc_tree_on) {
        int idx = u_code_delta(m, f->z_doc, d, prefix, n);
        fine += (int32_t)cal->DocW_base[d][idx] + (ur ? (int32_t)cal->DocW[rg][d][idx] : 0);
    }

    if (m->NC && f->nng) {
        int n0[U_NG_SLOTS], n1[U_NG_SLOTS];
        int hi = u_nc_gather(m, f, n, n0, n1);
        int ngs = m->cfg.extra_skips ? U_NG_SLOTS : 7;
        for (int k = 0; k < ngs; k++) {
            if (!f->ngk[k]) continue;
            int cf = u_qlog(n0[k] + n1[k]);
            int32_t fb = (int32_t)cal->NFb_base[hi][k][d][cf] + (ur ? (int32_t)cal->NFb[rg][hi][k][d][cf] : 0);
            int32_t fw = (int32_t)cal->NFw_base[hi][k][d][cf] + (ur ? (int32_t)cal->NFw[rg][hi][k][d][cf] : 0);
            fine += fb + ((fw * U_CLO[n0[k]][n1[k]]) >> 6);
        }
    }

    if (f->cache_on) {
        int ch = (1 << (d + 1)) - 1 + 2 * (int)prefix;
        int cL0 = r->cntL[ch], cL1 = r->cntL[ch + 1];
        int a0 = u_qlog(cL0), a1 = u_qlog(cL1);
        int b0 = u_qlog(r->cntM[ch]), b1 = u_qlog(r->cntM[ch + 1]);
        int c0 = u_qlog(r->cntS[ch]), c1 = u_qlog(r->cntS[ch + 1]);
        int32_t cwL = (int32_t)cal->CW_base[0][d][a0][a1] + (ur ? (int32_t)cal->CW[rg][0][d][a0][a1] : 0);
        if (m->cfg.W > 512 && d >= 6) {
            int u0 = (a0 == 0 && r->cntW[ch] > 0) ? 1 : a0;
            int u1 = (a1 == 0 && r->cntW[ch + 1] > 0) ? 1 : a1;
            if (u0 != a0 || u1 != a1) {
                int32_t cwU = (int32_t)cal->CW_base[0][d][u0][u1] + (ur ? (int32_t)cal->CW[rg][0][d][u0][u1] : 0);
                cwL += (d >= 10) ? (((cwU - cwL) * 3) >> 2) : ((cwU - cwL) >> 1);
            }
        }
        fine += cwL;
        fine += (int32_t)cal->CW_base[1][d][b0][b1] + (ur ? (int32_t)cal->CW[rg][1][d][b0][b1] : 0);
        fine += (int32_t)cal->CW_base[2][d][c0][c1] + (ur ? (int32_t)cal->CW[rg][2][d][c0][c1] : 0);
    }
    return fine >> U_FRAC;
}

static uint32_t u_score(const UWorker *wk, const UFwd *f, uint16_t target, int32_t err[U_MAX_DEPTH]) {
    const UModel *m = wk->m;
    uint32_t leaf = U_W2LEAF[target];
    /* Software prefetch pipeline: issue cold-DRAM prefetches 2 depths ahead along the known target path */
    int pnodes[U_MAX_DEPTH] = { 0 };
    for (int d = 0; d < U_DEPTH; d++) pnodes[d] = u_node(d, leaf);
    if (!f->syn_on && U_DEPTH > 0) {
        u_prefetch_node(m, f, pnodes[0]);
        if (U_DEPTH > 1) u_prefetch_node(m, f, pnodes[1]);
    }
    uint32_t bits = 0;
    for (int d = 0; d < U_DEPTH; d++) {
        if (!f->syn_on && d + 2 < U_DEPTH) u_prefetch_node(m, f, pnodes[d + 2]);
        uint32_t prefix = leaf >> (U_DEPTH - d);
        int q = u_sig(u_node_logit(wk, f, d, prefix, 0));
        int y = u_bit(d, leaf);
        int pq = y ? q : 4096 - q;
        bits += U_CE[pq];
        if (err) err[d] = y ? (4096 - q) : -q;
    }
    return bits;
}

/* ---------- local zero-backprop learning (race-safe for N >= 1) ---------- */

static inline uint32_t u_rand12(UWorker *wk) { return (uint32_t)(xorshift64star(&wk->rng) >> 52); }

static inline int u_sr(UWorker *wk, int32_t e, int mult) {
    int64_t x = (int64_t)e * mult * wk->lr16;
    int neg = x < 0;
    uint64_t a = (uint64_t)(neg ? -x : x) >> 4;
    int q = (int)(a >> 12);
    if (u_rand12(wk) < (uint32_t)(a & 4095U)) q++;
    return neg ? -q : q;
}

static inline int u_sr_const(UWorker *wk, int32_t e, int mult) {
    int64_t x = (int64_t)e * mult;
    int neg = x < 0;
    uint64_t a = (uint64_t)(neg ? -x : x);
    int q = (int)(a >> 12);
    if (u_rand12(wk) < (uint32_t)(a & 4095U)) q++;
    return neg ? -q : q;
}

static inline int u_cons_skip(UWorker *wk, uint16_t *upd, uint16_t thresh) {
    if (wk->m->cfg.consolidate) {
        if (*upd >= thresh && (xorshift64star(&wk->rng) & 31ULL) != 0ULL) return 1;
        if (*upd < 65535U) (*upd)++;
        return 0;
    }
    if (wk->mt && *upd < 65535U) (*upd)++;
    return 0;
}

static inline void u_w_add_atomic(int8_t *W, uint32_t wi, int dw, int mt) {
    if (!dw) return;
    if (!mt) {
        W[wi] = (int8_t)u_clamp((int)W[wi] + dw, -127, 127);
        return;
    }
    int8_t old = __atomic_load_n(&W[wi], __ATOMIC_RELAXED);
    for (int tries = 0; tries < 4; tries++) {
        int8_t nw = (int8_t)u_clamp((int)old + dw, -127, 127);
        if (__atomic_compare_exchange_n(&W[wi], &old, nw, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) break;
    }
}

static inline void u_nc_update_cell(UWorker *wk, uint16_t *tbl, uint32_t ci, uint16_t chk, int y) {
    int cons = wk->m->cfg.consolidate;
    if (!wk->mt) {
        uint16_t cell = tbl[ci];
        int n0 = 0, n1 = 0;
        if ((cell >> 10) != chk) {
            int r0 = (cell >> 5) & 31, r1 = cell & 31;
            int tot = r0 + r1;
            int diff = (r1 > r0) ? (r1 - r0) : (r0 - r1);
            if (cons) {
                if (tot >= 3 || (tot == 2 && diff == 2)) return;
            } else if (tot > 1) {
                if ((u_rand12(wk) & 3U) == 0U)
                    tbl[ci] = (uint16_t)((cell & 0xFC00U) | ((uint16_t)(r0 >> 1) << 5) | (uint16_t)(r1 >> 1));
                return;
            }
        } else {
            n0 = (cell >> 5) & 31; n1 = cell & 31;
            if (cons && (n0 + n1 >= 16) && (xorshift64star(&wk->rng) & 31ULL) != 0ULL) return;
        }
        if (y) n1++; else n0++;
        if (n0 > 31 || n1 > 31) { n0 = (n0 + 1) >> 1; n1 = (n1 + 1) >> 1; }
        tbl[ci] = (uint16_t)((chk << 10) | ((uint16_t)n0 << 5) | (uint16_t)n1);
        return;
    }
    /* Lock-free atomic CAS preserving consolidation & eviction guards exactly */
    uint16_t old = __atomic_load_n(&tbl[ci], __ATOMIC_RELAXED);
    for (int tries = 0; tries < 4; tries++) {
        int n0 = 0, n1 = 0;
        uint16_t nw;
        if ((old >> 10) != chk) {
            int r0 = (old >> 5) & 31, r1 = old & 31;
            int tot = r0 + r1;
            int diff = (r1 > r0) ? (r1 - r0) : (r0 - r1);
            if (cons) {
                if (tot >= 3 || (tot == 2 && diff == 2)) return;
            } else if (tot > 1) {
                if ((u_rand12(wk) & 3U) == 0U) {
                    nw = (uint16_t)((old & 0xFC00U) | ((uint16_t)(r0 >> 1) << 5) | (uint16_t)(r1 >> 1));
                    __atomic_compare_exchange_n(&tbl[ci], &old, nw, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
                }
                return;
            }
        } else {
            n0 = (old >> 5) & 31; n1 = old & 31;
            if (cons && (n0 + n1 >= 16) && (xorshift64star(&wk->rng) & 31ULL) != 0ULL) return;
        }
        if (y) n1++; else n0++;
        if (n0 > 31 || n1 > 31) { n0 = (n0 + 1) >> 1; n1 = (n1 + 1) >> 1; }
        nw = (uint16_t)((chk << 10) | ((uint16_t)n0 << 5) | (uint16_t)n1);
        if (__atomic_compare_exchange_n(&tbl[ci], &old, nw, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) break;
    }
}

static void u_refresh_inc(UPool *p, size_t g) {
    const int8_t *ta = p->ta + g * 2 * U_SLOTS;
    uint16_t ip = 0, in = 0;
    for (int l = 0; l < U_SLOTS; l++) {
        if (ta[l] >= 0) ip |= (uint16_t)(1U << l);
        if (ta[U_SLOTS + l] >= 0) in |= (uint16_t)(1U << l);
    }
    __atomic_store_n(&p->inc_pos[g], ip, __ATOMIC_RELEASE);
    __atomic_store_n(&p->inc_neg[g], in, __ATOMIC_RELEASE);
}

static inline int u_ta_mean_included(const UPool *p, size_t g) {
    const int8_t *ta = p->ta + g * 2 * U_SLOTS;
    int s = 0, n = 0;
    for (int l = 0; l < 2 * U_SLOTS; l++) if (ta[l] >= 0) { s += ta[l]; n++; }
    return n ? s / n : 0;
}

static void u_clause_feedback(UWorker *wk, const UFwd *f, int tb, int b, int cc, int fired, int32_t h) {
    UModel *m = wk->m;
    UPool *p = &m->tab[tb];
    size_t g = (size_t)b * (size_t)p->C + (size_t)cc;
    uint32_t ah = (uint32_t)(h < 0 ? -h : h);
    if (ah > 4095U) ah = 4095U;
    if (u_rand12(wk) >= ah) return;
    if (wk->mt) u_spin_lock(&p->locks[b]);
    if (m->cfg.consolidate && p->mature[g] && (xorshift64star(&wk->rng) & 31ULL) != 0ULL) {
        if (wk->mt) u_spin_unlock(&p->locks[b]);
        return;
    }
    int8_t *ta = p->ta + g * 2 * U_SLOTS;
    const uint16_t *sl = p->slot + g * U_SLOTS;
    uint32_t xm = 0;
    for (int l = 0; l < U_SLOTS; l++) xm |= (uint32_t)f->pl[sl[l] >> 9][sl[l] & 511U] << l;
    int n_inc = __builtin_popcount((uint32_t)p->inc_pos[g]) + __builtin_popcount((uint32_t)p->inc_neg[g]);
    int cap = (cc > p->C / 2) ? 2 : m->cfg.ta_cap;
    if (fired && h > 0) {
        for (int l = 0; l < 2 * U_SLOTS; l++) {
            int lit = (l < U_SLOTS) ? (int)((xm >> l) & 1U) : (int)(((~xm) >> (l - U_SLOTS)) & 1U);
            if (lit) {
                if (ta[l] >= 0) { if (ta[l] < U_TA_MAX && (xorshift64star(&wk->rng) & 1ULL)) ta[l]++; }
                else if (n_inc < cap && (xorshift64star(&wk->rng) & 7ULL) == 0ULL) { ta[l]++; if (ta[l] >= 0) n_inc++; }
            } else if (ta[l] > U_TA_MIN && (xorshift64star(&wk->rng) & 7ULL) == 0ULL) {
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
            int l = cand[xorshift64star(&wk->rng) % (uint64_t)nc];
            ta[l] = (int8_t)(ta[l] + 2 > U_TA_MAX ? U_TA_MAX : ta[l] + 2);
        }
    } else if (!fired && h > 0) {
        int cand[2 * U_SLOTS], nc = 0;
        for (int l = 0; l < 2 * U_SLOTS; l++) {
            int lit = (l < U_SLOTS) ? (int)((xm >> l) & 1U) : (int)(((~xm) >> (l - U_SLOTS)) & 1U);
            if (!lit && ta[l] >= 0) cand[nc++] = l;
        }
        if (nc > 0 && n_inc > 1) {
            int l = cand[xorshift64star(&wk->rng) % (uint64_t)nc];
            ta[l] = (int8_t)(ta[l] - 2 < U_TA_MIN ? U_TA_MIN : ta[l] - 2);
        }
    }
    u_refresh_inc(p, g);
    if (p->upd[g] < 65535U) p->upd[g]++;
    if (m->cfg.consolidate && !p->mature[g] && p->upd[g] >= (uint16_t)m->cfg.cons_min_upd &&
        u_ta_mean_included(p, g) >= m->cfg.cons_thresh) p->mature[g] = 1U;
    if (wk->mt) u_spin_unlock(&p->locks[b]);
}

/* Caller holds kvq.locks[f->syn_b] when wk->mt != 0 */
static void usyn_clause_feedback_locked(UWorker *wk, const UFwd *f, int cc, int fired, int32_t h) {
    UModel *m = wk->m;
    if (cc <= 0) return;
    size_t g = (size_t)f->syn_b * U_SYN_C + (size_t)cc;
    USynClause *cl = &m->syn.cl[g];
    if (m->cfg.consolidate && cl->mature && (xorshift64star(&wk->rng) & 31ULL) != 0ULL) return;
    uint32_t ah = (uint32_t)(h < 0 ? -h : h);
    if (ah > 4095U) ah = 4095U;
    if (u_rand12(wk) >= ah) return;
    int n_inc = __builtin_popcount((unsigned)cl->inc_mask);
    if (fired && h > 0) {
        for (int l = 0; l < U_SYN_LITS; l++) {
            int b = (int)((f->z_mem0[cl->lit[l] >> 6] >> (cl->lit[l] & 63)) & 1ULL);
            if (b) {
                if (cl->ta[l] >= 0) { if (cl->ta[l] < U_TA_MAX) cl->ta[l]++; }
                else if (n_inc < U_SYN_CAP && (xorshift64star(&wk->rng) & 3ULL) == 0ULL) {
                    cl->ta[l]++; if (cl->ta[l] >= 0) n_inc++;
                }
            } else if (cl->ta[l] > U_TA_MIN && (xorshift64star(&wk->rng) & 7ULL) == 0ULL) {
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
            int l = cand[xorshift64star(&wk->rng) % (uint64_t)nc];
            cl->ta[l] = (int8_t)(cl->ta[l] + 2 > U_TA_MAX ? U_TA_MAX : cl->ta[l] + 2);
        }
    } else if (!fired && h > 0 && n_inc > 1) {
        int cand[U_SYN_LITS], nc = 0;
        for (int l = 0; l < U_SYN_LITS; l++) {
            int b = (int)((f->z_mem0[cl->lit[l] >> 6] >> (cl->lit[l] & 63)) & 1ULL);
            if (!b && cl->ta[l] >= 0) cand[nc++] = l;
        }
        if (nc > 0) {
            int l = cand[xorshift64star(&wk->rng) % (uint64_t)nc];
            cl->ta[l] = (int8_t)(cl->ta[l] - 2 < U_TA_MIN ? U_TA_MIN : cl->ta[l] - 2);
        }
    }
    uint8_t mask = 0;
    for (int l = 0; l < U_SYN_LITS; l++) if (cl->ta[l] >= 0) mask |= (uint8_t)(1U << l);
    __atomic_store_n(&cl->inc_mask, mask, __ATOMIC_RELEASE);
    if (cl->upd < 65535U) cl->upd++;
    if (m->cfg.consolidate && !cl->mature && cl->upd >= 64U) cl->mature = 1U;
}

/* Caller holds kvq.locks[qb] when wk->mt != 0 */
static int ukvq_claim_and_boiler_locked(UWorker *wk, int qb, uint32_t qtag, const uint16_t *q_arr, int q_len) {
    UModel *m = wk->m;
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

/* Caller holds kvq.locks[qb] when wk->mt != 0 */
static void ukvq_train_tick_locked(UWorker *wk, int tick, int qb, const uint64_t *x_q,
                                   const uint64_t *q_work, const uint64_t *Q_val,
                                   int gL, int gR, int gV, const uint8_t fires[U_QC], int s_target, int s_pred) {
    UModel *m = wk->m;
    if (m->kvq.q_seen[qb] >= 180U && (xorshift64star(&wk->rng) & 31ULL) != 0ULL) return;
    const URing *r = wk->ring;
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
    UKVQClause *cl0 = &m->kvq.cl[base_c];
    if (!(m->cfg.consolidate && cl0->mature && (xorshift64star(&wk->rng) & 31ULL) != 0ULL)) {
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
            int j = (int)(xorshift64star(&wk->rng) & (uint64_t)(M - 1));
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
        if (m->cfg.consolidate && cl->mature && (xorshift64star(&wk->rng) & 31ULL) != 0ULL) continue;
        int8_t *wm = m->kvq.W_mode + (size_t)c * 3;
        wm[0] = (int8_t)u_clamp(wm[0] + dL, -64, 64);
        wm[1] = (int8_t)u_clamp(wm[1] + dR, -64, 64);
        wm[2] = (int8_t)u_clamp(wm[2] + dV, -64, 64);
        if (ci > 0) {
            for (int l = 0; l < U_QLIT; l++) {
                int b = (int)((x_q[cl->lit_idx[l] >> 6] >> (cl->lit_idx[l] & 63)) & 1ULL);
                if (b) {
                    if (cl->ta_pos[l] >= 0) { if (cl->ta_pos[l] < U_QTA_MAX) cl->ta_pos[l]++; }
                    else if (cl->n_inc < U_QMAXINC && (xorshift64star(&wk->rng) & 7ULL) == 0ULL) cl->ta_pos[l]++;
                    if (cl->ta_neg[l] > U_QTA_MIN && (xorshift64star(&wk->rng) & 3ULL) == 0ULL) cl->ta_neg[l]--;
                } else {
                    if (cl->ta_neg[l] >= 0) { if (cl->ta_neg[l] < U_QTA_MAX) cl->ta_neg[l]++; }
                    else if (cl->n_inc < U_QMAXINC && (xorshift64star(&wk->rng) & 7ULL) == 0ULL) cl->ta_neg[l]++;
                    if (cl->ta_pos[l] > U_QTA_MIN && (xorshift64star(&wk->rng) & 3ULL) == 0ULL) cl->ta_pos[l]--;
                }
            }
            ukvq_rebuild_pre4(cl);
        }
        if (cl->upd < 65535U) cl->upd++;
        if (m->cfg.consolidate && !cl->mature && cl->upd >= 64U) cl->mature = 1U;
    }
}

static void u_learn_kvq(UWorker *wk, const UFwd *f, uint16_t y, int64_t t) {
    UModel *m = wk->m;
    if (!m->cfg.use_kv || !f->q_valid || !f->after_eos) return;
    if (wk->mt) u_spin_lock(&m->kvq.locks[f->qb]);
    int owned = (f->q_len >= 2) ? ukvq_claim_and_boiler_locked(wk, f->qb, f->qtag, f->q_arr, f->q_len) : f->q_owned;
    if (!owned || y < U_STOP || y == 1U) {
        if (wk->mt) u_spin_unlock(&m->kvq.locks[f->qb]);
        return;
    }
    const URing *r = wk->ring;
    const int mw = m->cb_mw;
    const int k_scale = (m->cb_K >= 48) ? 2 : 1;
    const int direct_thr = 7 * k_scale;
    const int chain_thr = 6 * k_scale;
    const int self_rej = (m->cb_K * 5) / 16;

    uint8_t ov_q[U_MAXW];
    int n_win = 0;
    for (int k = 0; k < r->n; k++) {
        int s = u_ring_slot(r, k);
        if (t - r->pos[s] >= m->cfg.W) break;
        ov_q[k] = (uint8_t)u_pop_and(mw, f->q_work0, m->codes[r->tok[s]]);
        n_win = k + 1;
    }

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
            ukvq_train_tick_locked(wk, 0, f->qb, f->x_q[0], f->q_work0, f->Q_val[0],
                                   f->g_L[0], f->g_R[0], f->g_val[0], f->q_fires[0], s_mid, f->j_slot[0]);
            uint64_t x1[U_MAX_MW], r3[U_MAX_MW], qv1[U_MAX_MW], qr1[U_MAX_MW];
            u_rotL(mw, m->codes[r->tok[s_mid]], r3, 3);
            for (int z = 0; z < mw; z++) x1[z] = f->x_q[0][z] | r3[z];
            int gL1, gR1, gV1, ro1;
            uint8_t f1[U_QC];
            ukvq_eval_clauses(m, 1, f->qb, x1, qv1, qr1, &ro1, &gL1, &gR1, &gV1, f1);
            ukvq_train_tick_locked(wk, 1, f->qb, x1, m->codes[r->tok[s_mid]], qv1, gL1, gR1, gV1, f1, s_star, f->j_slot[1]);
        } else if (best_direct >= direct_thr) {
            ukvq_train_tick_locked(wk, 0, f->qb, f->x_q[0], f->q_work0, f->Q_val[0],
                                   f->g_L[0], f->g_R[0], f->g_val[0], f->q_fires[0], s_star, f->j_slot[0]);
        }
        if (wk->mt) u_spin_unlock(&m->kvq.locks[f->qb]);
        return;
    }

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
        ukvq_train_tick_locked(wk, 0, f->qb, f->x_q[0], f->q_work0, f->Q_val[0],
                               f->g_L[0], f->g_R[0], f->g_val[0], f->q_fires[0], s_sem, f->j_slot[0]);
    }
    if (wk->mt) u_spin_unlock(&m->kvq.locks[f->qb]);
}

static void u_learn(UWorker *wk, const UFwd *f, uint16_t target, const int32_t err[U_MAX_DEPTH], int64_t t) {
    UModel *m = wk->m;
    UCalib *cal = wk->cal;
    const URing *r = wk->ring;
    uint32_t leaf = U_W2LEAF[target];
    int rg = f->reg, ur = m->cfg.use_regs;
    int rdiv = m->cfg.consolidate ? 1 : 2;
    int ngs = m->cfg.extra_skips ? U_NG_SLOTS : 7;
    int raw_lv0 = f->lvl[HD_Q0] - (f->rel_on[0] ? 3 : 0);
    uint16_t qsc = f->syn_on ? __atomic_load_n(&m->q_syn_cnt[f->qb], __ATOMIC_RELAXED) : 0U;
    int syn_train = f->syn_on && (qsc < 16U || raw_lv0 >= 3);
    int syn_only = (f->syn_on && qsc >= 8U);
    int helpful[2 * U_MAXC + 16];
    if (!syn_only) memset(helpful, 0, (size_t)f->nf * sizeof(int));
    int syn_help[U_MAX_K + U_SYN_C + 8];
    if (syn_train) memset(syn_help, 0, (size_t)f->n_syn * sizeof(int));

    if (m->cfg.use_kv && f->after_eos && f->q_valid && f->q_owned) {
        if (wk->mt) u_spin_lock(&m->kvq.locks[f->qb]);
        for (int tk = 0; tk < U_QTICKS; tk++) {
            int h = HD_Q0 + tk;
            if (!f->cand_ok[h]) continue;
            int tot = m->Qexact_tot[tk][f->qb], hit = m->Qexact_hit[tk][f->qb];
            if (!m->cfg.consolidate || tot < 48 || (xorshift64star(&wk->rng) & 31ULL) == 0ULL) {
                tot++;
                if (f->cand_tok[h] == target) hit++;
                if (tot >= 120) { tot >>= 1; hit >>= 1; }
                m->Qexact_tot[tk][f->qb] = (uint8_t)tot;
                m->Qexact_hit[tk][f->qb] = (uint8_t)hit;
            }
        }
        if (wk->mt) u_spin_unlock(&m->kvq.locks[f->qb]);
    }

    for (int d = 0; d < U_DEPTH; d++) {
        int n = u_node(d, leaf);
        int32_t e = err[d];

        if (f->syn_on) {
            if (syn_train) {
                int skip_syn = (m->cfg.consolidate && f->q_owned &&
                                __atomic_load_n(&m->kvq.q_seen[f->qb], __ATOMIC_RELAXED) >= 96U &&
                                (xorshift64star(&wk->rng) & 31ULL) != 0ULL);
                int sstep = (m->cfg.syn_step * 128) / (128 + (int)qsc);
                if (sstep < 3) sstep = 3;
                for (int k = 0; k < f->n_syn; k++) {
                    uint32_t wi = u_wsidx(m, f->syn_ck[k], n);
                    uint8_t  tg = u_wstag(m, f->syn_ck[k], n);
                    int w = usyn_ws_get(m->syn.Ws, wi, tg);
                    syn_help[k] += (w > 0) ? e : (w < 0 ? -e : 0);
                    if (skip_syn) continue;
                    int mult = (f->syn_cl[k] == 0) ? 48 : 24;
                    int dw = u_sr_const(wk, (int32_t)(((int64_t)e * sstep * mult) / (f->n_syn + 8)), 1);
                    if (dw) usyn_ws_upd(m->syn.Ws, wi, tg, dw, wk->mt);
                }
            }
            if (syn_only) continue;
        }

        for (int k = 0; k < f->nf; k++) {
            uint32_t wi = u_widx(m, f->ck[k], n);
            int w = __atomic_load_n(&m->W[wi], __ATOMIC_RELAXED);
            helpful[k] += (w > 0) ? e : (w < 0 ? -e : 0);
            int tb = f->fired_tab[k];
            if (m->cfg.consolidate && tb < 2) {
                size_t g = (size_t)(tb == 0 ? f->ba : f->bb) * (size_t)m->tab[tb].C + f->fired_c[k];
                if (__atomic_load_n(&m->tab[tb].mature[g], __ATOMIC_RELAXED) && (xorshift64star(&wk->rng) & 31ULL) != 0ULL) continue;
            }
            int dw = m->cfg.wnorm ? u_sr(wk, (int32_t)(((int64_t)e * m->cfg.wstep * 16) / f->nf), 1)
                                  : u_sr(wk, e, m->cfg.wstep);
            if (dw) u_w_add_atomic(m->W, wi, dw, wk->mt);
        }

        if (!u_cons_skip(wk, &cal->bias_base_upd[n], 128U))
            cal->bias_base[n] = (int16_t)u_clamp(cal->bias_base[n] + u_sr(wk, e, m->cfg.bstep), -U_FMAX, U_FMAX);
        if (ur && !u_cons_skip(wk, &cal->bias_upd[rg][n], 2048U))
            cal->bias_reg[rg][n] = (int16_t)u_clamp(cal->bias_reg[rg][n] + u_sr(wk, e, m->cfg.bstep / rdiv), -U_FMAX, U_FMAX);

        for (int h = 0; h < U_HEADS; h++) {
            if (!f->cand_ok[h]) continue;
            if ((f->cand_leaf[h] >> (U_DEPTH - d)) != (leaf >> (U_DEPTH - d))) continue;
            int update_g = 1;
            if (h >= HD_Q0 && f->after_eos && f->q_valid && f->q_owned) {
                if (wk->mt) u_spin_lock(&m->kvq.locks[f->qb]);
                int tk = h - HD_Q0, db = f->dir_bit[h];
                int etot = m->Qexact_tot[tk][f->qb], ehit = m->Qexact_hit[tk][f->qb];
                if (etot >= 8 && ehit * 12 < etot) update_g = 0;
                if (m->cfg.ticks >= 2) {
                    int otk = 1 - tk;
                    int otot = m->Qexact_tot[otk][f->qb], ohit = m->Qexact_hit[otk][f->qb];
                    if (etot >= 8 && otot >= 8 && ohit * etot >= 2 * ehit * otot && ohit * 6 >= otot) update_g = 0;
                }
                int nh = m->Qhit[tk][f->qb][db][d], nm = m->Qmiss[tk][f->qb][db][d];
                if (!m->cfg.consolidate || nh + nm < 24 || (xorshift64star(&wk->rng) & 31ULL) == 0ULL) {
                    if (u_bit(d, f->cand_leaf[h]) == u_bit(d, leaf)) nh++; else nm++;
                    if (nh > 31 || nm > 31) { nh = (nh + 1) >> 1; nm = (nm + 1) >> 1; }
                    m->Qhit[tk][f->qb][db][d] = (uint8_t)nh;
                    m->Qmiss[tk][f->qb][db][d] = (uint8_t)nm;
                }
                if (wk->mt) u_spin_unlock(&m->kvq.locks[f->qb]);
            }
            if (update_g) {
                int cdir = u_bit(d, f->cand_leaf[h]) ? 1 : -1;
                if (!u_cons_skip(wk, &cal->G_base_upd[h][f->after_eos][f->dir_bit[h]][f->lvl[h]], 256U)) {
                    int16_t *gp = &cal->G_base[h][f->after_eos][f->dir_bit[h]][f->lvl[h]][d];
                    *gp = (int16_t)u_clamp(*gp + cdir * u_sr(wk, e, m->cfg.gstep), -U_FMAX, U_FMAX);
                }
                if (ur && !u_cons_skip(wk, &cal->G_upd[rg][h][f->after_eos][f->dir_bit[h]][f->lvl[h]], 4096U)) {
                    int16_t *gp = &cal->G[rg][h][f->after_eos][f->dir_bit[h]][f->lvl[h]][d];
                    *gp = (int16_t)u_clamp(*gp + cdir * u_sr(wk, e, m->cfg.gstep / rdiv), -U_FMAX, U_FMAX);
                }
            }
        }

        if (f->med_tree_on) {
            int idx = u_code_delta(m, f->z_med, d, leaf >> (U_DEPTH - d), n);
            if (!u_cons_skip(wk, &cal->Med_base_upd[d][idx], 256U))
                cal->MedW_base[d][idx] = (int16_t)u_clamp(cal->MedW_base[d][idx] + u_sr(wk, e, m->cfg.gstep), -U_FMAX, U_FMAX);
            if (ur && !u_cons_skip(wk, &cal->Med_upd[rg][d][idx], 4096U))
                cal->MedW[rg][d][idx] = (int16_t)u_clamp(cal->MedW[rg][d][idx] + u_sr(wk, e, m->cfg.gstep / rdiv), -U_FMAX, U_FMAX);
        }
        if (f->doc_tree_on) {
            int idx = u_code_delta(m, f->z_doc, d, leaf >> (U_DEPTH - d), n);
            if (!u_cons_skip(wk, &cal->Doc_base_upd[d][idx], 256U))
                cal->DocW_base[d][idx] = (int16_t)u_clamp(cal->DocW_base[d][idx] + u_sr(wk, e, m->cfg.gstep), -U_FMAX, U_FMAX);
            if (ur && !u_cons_skip(wk, &cal->Doc_upd[rg][d][idx], 4096U))
                cal->DocW[rg][d][idx] = (int16_t)u_clamp(cal->DocW[rg][d][idx] + u_sr(wk, e, m->cfg.gstep / rdiv), -U_FMAX, U_FMAX);
        }

        if (m->NC && f->nng) {
            int y = u_bit(d, leaf);
            int g0[U_NG_SLOTS], g1[U_NG_SLOTS];
            int hi = u_nc_gather(m, f, n, g0, g1);
            for (int k = 0; k < ngs; k++) {
                if (!f->ngk[k]) continue;
                int n0 = g0[k], n1 = g1[k];
                int cf = u_qlog(n0 + n1);
                if (!u_cons_skip(wk, &cal->NF_base_upd[hi][k][d][cf], 256U)) {
                    int16_t *fb = &cal->NFb_base[hi][k][d][cf], *fw = &cal->NFw_base[hi][k][d][cf];
                    *fb = (int16_t)u_clamp(*fb + u_sr(wk, e, m->cfg.nfstep), -U_FMAX, U_FMAX);
                    *fw = (int16_t)u_clamp(*fw + u_sr(wk, (int32_t)(((int64_t)e * U_CLO[n0][n1]) >> 6), m->cfg.nfstep), -32000, 32000);
                }
                if (ur && !u_cons_skip(wk, &cal->NF_upd[rg][hi][k][d][cf], 4096U)) {
                    int16_t *fb = &cal->NFb[rg][hi][k][d][cf], *fw = &cal->NFw[rg][hi][k][d][cf];
                    *fb = (int16_t)u_clamp(*fb + u_sr(wk, e, m->cfg.nfstep / rdiv), -U_FMAX, U_FMAX);
                    *fw = (int16_t)u_clamp(*fw + u_sr(wk, (int32_t)(((int64_t)e * U_CLO[n0][n1]) >> 6), m->cfg.nfstep / rdiv), -32000, 32000);
                }
                uint16_t *tbl = (k >= 5 && m->NC_SKIP) ? m->NC_SKIP : m->NC;
                uint32_t ci = (k >= 5 && m->NC_SKIP) ? u_ncskip_idx(m, f->ngk[k], n) : u_nc_idx(m, f->ngk[k], n);
                uint16_t chk = (uint16_t)(f->ngk[k] >> 58);
                u_nc_update_cell(wk, tbl, ci, chk, y);
            }
        }

        if (f->cache_on) {
            int ch = (1 << (d + 1)) - 1 + 2 * (int)(leaf >> (U_DEPTH - d));
            int a0 = u_qlog(r->cntL[ch]), a1 = u_qlog(r->cntL[ch + 1]);
            int b0 = u_qlog(r->cntM[ch]), b1 = u_qlog(r->cntM[ch + 1]);
            int c0 = u_qlog(r->cntS[ch]), c1 = u_qlog(r->cntS[ch + 1]);
            if (!u_cons_skip(wk, &cal->CW_base_upd[0][d][a0][a1], 256U))
                cal->CW_base[0][d][a0][a1] = (int16_t)u_clamp(cal->CW_base[0][d][a0][a1] + u_sr(wk, e, m->cfg.gstep), -U_FMAX, U_FMAX);
            if (!u_cons_skip(wk, &cal->CW_base_upd[1][d][b0][b1], 256U))
                cal->CW_base[1][d][b0][b1] = (int16_t)u_clamp(cal->CW_base[1][d][b0][b1] + u_sr(wk, e, m->cfg.gstep), -U_FMAX, U_FMAX);
            if (!u_cons_skip(wk, &cal->CW_base_upd[2][d][c0][c1], 256U))
                cal->CW_base[2][d][c0][c1] = (int16_t)u_clamp(cal->CW_base[2][d][c0][c1] + u_sr(wk, e, m->cfg.gstep), -U_FMAX, U_FMAX);
            if (ur) {
                if (!u_cons_skip(wk, &cal->CW_upd[rg][0][d][a0][a1], 4096U))
                    cal->CW[rg][0][d][a0][a1] = (int16_t)u_clamp(cal->CW[rg][0][d][a0][a1] + u_sr(wk, e, m->cfg.gstep / rdiv), -U_FMAX, U_FMAX);
                if (!u_cons_skip(wk, &cal->CW_upd[rg][1][d][b0][b1], 4096U))
                    cal->CW[rg][1][d][b0][b1] = (int16_t)u_clamp(cal->CW[rg][1][d][b0][b1] + u_sr(wk, e, m->cfg.gstep / rdiv), -U_FMAX, U_FMAX);
                if (!u_cons_skip(wk, &cal->CW_upd[rg][2][d][c0][c1], 4096U))
                    cal->CW[rg][2][d][c0][c1] = (int16_t)u_clamp(cal->CW[rg][2][d][c0][c1] + u_sr(wk, e, m->cfg.gstep / rdiv), -U_FMAX, U_FMAX);
            }
        }
    }

    if (!syn_only) {
        for (int k = 0; k < f->nf; k++) {
            int tb = f->fired_tab[k];
            if (tb >= 2 || f->fired_c[k] == 0) continue;
            u_clause_feedback(wk, f, tb, tb == 0 ? f->ba : f->bb, f->fired_c[k], 1, helpful[k] / 4);
        }
        for (int tb = 0; tb < 2; tb++) {
            int b = tb == 0 ? f->ba : f->bb;
            for (int s = 0; s < m->cfg.k_nf; s++) {
                int cc = 1 + (int)(xorshift64star(&wk->rng) % (uint64_t)(m->cfg.C - 1));
                int already = 0;
                for (int k = 0; k < f->nf; k++) if (f->fired_tab[k] == tb && f->fired_c[k] == cc) { already = 1; break; }
                if (already) continue;
                uint64_t ck = u_clause_key(tb, b, cc);
                int32_t h = 0;
                for (int d = 0; d < U_DEPTH; d++) {
                    int w = __atomic_load_n(&m->W[u_widx(m, ck, u_node(d, leaf))], __ATOMIC_RELAXED);
                    h += (w > 0) ? err[d] : (w < 0 ? -err[d] : (err[d] > 0 ? err[d] : -err[d]) / 4);
                }
                if (h > 0) u_clause_feedback(wk, f, tb, b, cc, 0, h / 4);
            }
        }
    }

    if (syn_train) {
        if (wk->mt) u_spin_lock(&m->kvq.locks[f->qb]);
        if (m->q_syn_cnt[f->qb] < 65535U) m->q_syn_cnt[f->qb]++;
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
                        cl->lit[l] = act[xorshift64star(&wk->rng) % (uint64_t)na];
                        cl->ta[l] = -4;
                    }
                    cl->ta[0] = 0; cl->ta[1] = 0;
                    __atomic_store_n(&cl->inc_mask, 3U, __ATOMIC_RELEASE);
                    cl->upd = 1U;
                    seeded++;
                }
            }
        }
        for (int k = 0; k < f->n_syn; k++) {
            if (f->syn_cl[k] > 0) usyn_clause_feedback_locked(wk, f, f->syn_cl[k], 1, syn_help[k] / 4);
        }
        for (int s = 0; s < 4; s++) {
            int cc = 1 + (int)(xorshift64star(&wk->rng) % (uint64_t)(U_SYN_C - 1));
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
            if (h > 0) usyn_clause_feedback_locked(wk, f, cc, 0, h / 4);
        }
        if (wk->mt) u_spin_unlock(&m->kvq.locks[f->qb]);
    }

    u_learn_kvq(wk, f, target, t);
}

/* ---------- stream pass (1-thread exact deterministic + N-thread race-safe pthreads) ---------- */

typedef struct {
    uint64_t bits_q16, bytes, ntok;
    uint64_t rec_bits_q16, rec_bytes, rec_ntok;
    uint64_t con_bits_q16, con_bytes, con_ntok;
    uint64_t ns;
    uint64_t copy_hit[U_HEADS], copy_ok[U_HEADS];
    uint64_t reg_cnt[U_REGS];
} UStats;

static void u_advance_state(UWorker *wk, const uint16_t *toks, int64_t t, int64_t lo_bound) {
    if (wk->m->cfg.use_kv) {
        u_ring_extend_right(wk, toks[t + 1], t + 1);
        u_ring_insert(wk, toks, t + 1, lo_bound);
        u_ring_evict(wk, t + 1);
    }
    if (wk->m->cfg.use_ctx || wk->m->cfg.use_regs) u_med_push(wk, toks[t + 1]);
}

static void u_reset_worker_stream(UWorker *wk) {
    u_ring_reset(wk->ring);
    u_med_reset(&wk->med);
}

static void u_pass_seq(UModel *m, const uint16_t *toks, size_t n, int train, const uint8_t *vbytes,
                       const uint8_t *vtag, UStats *st) {
    memset(st, 0, sizeof(*st));
    UWorker wk;
    memset(&wk, 0, sizeof(wk));
    wk.m = m;
    wk.cal = m->cal;
    wk.ring = (URing *)alloc_aligned_zero(64, sizeof(URing));
    wk.ring->cap = m->cfg.W;
    wk.rng = m->cfg.seed ? m->cfg.seed : 1ULL;
    wk.lr16 = 16;
    wk.mt = 0;

    UFwd *f = (UFwd *)alloc_aligned_zero(64, sizeof(UFwd));
    int32_t err[U_MAX_DEPTH];
    u_reset_worker_stream(&wk);
    if (m->cfg.use_ctx || m->cfg.use_regs) u_med_push(&wk, toks[0]);
    if (m->cfg.use_kv) u_ring_insert(&wk, toks, 0, 0);
    uint64_t t0 = now_ns();
    for (size_t t = 0; t + 1 < n; t++) {
        uint16_t y = toks[t + 1];
        if (train && m->cfg.lr_decay) wk.lr16 = 2 + (int)((14ULL * (uint64_t)(n - 1 - t)) / (uint64_t)(n - 1));
        u_forward(&wk, f, toks, (int64_t)t, 0);
        uint32_t bits = u_score(&wk, f, y, train ? err : NULL);
        if (train) u_learn(&wk, f, y, err, (int64_t)t);
        uint64_t by = vbytes ? vbytes[t + 1] : U_WLEN[y];
        st->bits_q16 += bits; st->bytes += by; st->ntok++;
        st->reg_cnt[f->reg]++;
        if (vtag && (vtag[t + 1] & 1U)) { st->rec_bits_q16 += bits; st->rec_bytes += by; st->rec_ntok++; }
        if (vtag && (vtag[t + 1] & 2U)) { st->con_bits_q16 += bits; st->con_bytes += by; st->con_ntok++; }
        for (int h = 0; h < U_HEADS; h++) if (f->cand_ok[h]) { st->copy_ok[h]++; if (f->cand_tok[h] == y) st->copy_hit[h]++; }
        u_advance_state(&wk, toks, (int64_t)t, 0);
        if (train && (t & 0xFFFFF) == 0xFFFFF) {
            fprintf(stderr, "  [train 1t] %zu/%zu tok  bpt=%llu.%03llu\n", t + 1, n,
                    (unsigned long long)(st->bits_q16 / 65536 / st->ntok),
                    (unsigned long long)((st->bits_q16 * 1000 / 65536 / st->ntok) % 1000));
        }
    }
    st->ns = now_ns() - t0;
    free(f);
    free(wk.ring);
}

typedef struct {
    UModel *m;
    const uint16_t *toks;
    size_t lo, hi;
    int tid, nthreads;
    UStats st;
} UShardTask;

static void *u_train_shard_worker(void *arg) {
    UShardTask *tk = (UShardTask *)arg;
    UModel *m = tk->m;
    memset(&tk->st, 0, sizeof(tk->st));
    if (tk->hi <= tk->lo + 1) return NULL;

    UWorker wk;
    memset(&wk, 0, sizeof(wk));
    wk.m = m;
    wk.cal = (UCalib *)alloc_aligned_zero(64, sizeof(UCalib));
    wk.cal_base = (UCalib *)alloc_aligned_zero(64, sizeof(UCalib));
    pthread_mutex_lock(&m->cal_mu);
    memcpy(wk.cal, m->cal, sizeof(UCalib));
    memcpy(wk.cal_base, m->cal, sizeof(UCalib));
    pthread_mutex_unlock(&m->cal_mu);
    wk.ring = (URing *)alloc_aligned_zero(64, sizeof(URing));
    wk.ring->cap = m->cfg.W;
    wk.rng = u_mix64((m->cfg.seed ? m->cfg.seed : 1ULL) ^ ((uint64_t)(tk->tid + 1) * 0x9E3779B97F4A7C15ULL));
    if (!wk.rng) wk.rng = 1ULL;
    wk.lr16 = 16;
    wk.mt = 1;

    UFwd *f = (UFwd *)alloc_aligned_zero(64, sizeof(UFwd));
    int32_t err[U_MAX_DEPTH];
    u_reset_worker_stream(&wk);
    const uint16_t *toks = tk->toks;
    size_t lo = tk->lo, hi = tk->hi, span = hi - lo;
    if (m->cfg.use_ctx || m->cfg.use_regs) u_med_push(&wk, toks[lo]);
    if (m->cfg.use_kv) u_ring_insert(&wk, toks, (int64_t)lo, (int64_t)lo);

    size_t base_stride = (size_t)(m->cfg.sync_stride > 0 ? m->cfg.sync_stride : (m->cfg.consolidate ? 512 : 1024));
    size_t next_sync = 64;
    for (size_t i = 0; i + 1 < span; i++) {
        size_t t = lo + i;
        uint16_t y = toks[t + 1];
        if (m->cfg.lr_decay) wk.lr16 = 2 + (int)((14ULL * (uint64_t)(span - 1 - i)) / (uint64_t)(span - 1));
        u_forward(&wk, f, toks, (int64_t)t, (int64_t)lo);
        uint32_t bits = u_score(&wk, f, y, err);
        u_learn(&wk, f, y, err, (int64_t)t);
        tk->st.bits_q16 += bits;
        tk->st.bytes += U_WLEN[y];
        tk->st.ntok++;
        tk->st.reg_cnt[f->reg]++;
        for (int h = 0; h < U_HEADS; h++) if (f->cand_ok[h]) { tk->st.copy_ok[h]++; if (f->cand_tok[h] == y) tk->st.copy_hit[h]++; }
        u_advance_state(&wk, toks, (int64_t)t, (int64_t)lo);
        if (i + 1 >= next_sync) {
            u_calib_sync(&wk);
            if (next_sync < base_stride) next_sync <<= 1;
            else next_sync += base_stride;
        }
        if (tk->tid == 0 && (i & 0xFFFFF) == 0xFFFFF) {
            fprintf(stderr, "  [train %dt] shard0 %zu/%zu tok  bpt=%llu.%03llu\n", tk->nthreads, i + 1, span,
                    (unsigned long long)(tk->st.bits_q16 / 65536 / tk->st.ntok),
                    (unsigned long long)((tk->st.bits_q16 * 1000 / 65536 / tk->st.ntok) % 1000));
        }
    }
    u_calib_sync(&wk);
    free(f);
    free(wk.ring);
    free(wk.cal);
    free(wk.cal_base);
    return NULL;
}

static void u_pass(UModel *m, const uint16_t *toks, size_t n, int train, const uint8_t *vbytes,
                   const uint8_t *vtag, UStats *st) {
    int nt = (train && m->cfg.threads > 1 && n >= 16384) ? m->cfg.threads : 1;
    if (nt <= 1) {
        u_pass_seq(m, toks, n, train, vbytes, vtag, st);
        return;
    }
    memset(st, 0, sizeof(*st));
    UShardTask *tasks = (UShardTask *)calloc((size_t)nt, sizeof(UShardTask));
    pthread_t *ths = (pthread_t *)calloc((size_t)nt, sizeof(pthread_t));
    size_t pos = 0;
    for (int t = 0; t < nt; t++) {
        size_t lo = pos;
        size_t hi = (t == nt - 1) ? n : ((size_t)(t + 1) * n) / (size_t)nt;
        /* Snap shard boundary to next <eos> so documents & Set-A episodes stay intact */
        if (t < nt - 1) {
            size_t lim = hi + 4096;
            if (lim > n) lim = n;
            while (hi < lim && toks[hi] != 0U) hi++;
            if (hi < n && toks[hi] == 0U) hi++;
        }
        if (hi < lo) hi = lo;
        tasks[t].m = m;
        tasks[t].toks = toks;
        tasks[t].lo = lo;
        tasks[t].hi = hi;
        tasks[t].tid = t;
        tasks[t].nthreads = nt;
        pos = hi;
    }
    uint64_t t0 = now_ns();
    for (int t = 0; t < nt; t++) pthread_create(&ths[t], NULL, u_train_shard_worker, &tasks[t]);
    for (int t = 0; t < nt; t++) pthread_join(ths[t], NULL);
    st->ns = now_ns() - t0;
    for (int t = 0; t < nt; t++) {
        st->bits_q16 += tasks[t].st.bits_q16;
        st->bytes += tasks[t].st.bytes;
        st->ntok += tasks[t].st.ntok;
        for (int h = 0; h < U_HEADS; h++) {
            st->copy_hit[h] += tasks[t].st.copy_hit[h];
            st->copy_ok[h] += tasks[t].st.copy_ok[h];
        }
        for (int r = 0; r < U_REGS; r++) st->reg_cnt[r] += tasks[t].st.reg_cnt[r];
    }
    free(ths);
    free(tasks);
}

static void u_x10000(uint64_t bits_q16, uint64_t den, char *out, size_t sz) {
    if (!den) { snprintf(out, sz, "0.0000"); return; }
    uint64_t v = (bits_q16 * 10000ULL) / (65536ULL * den);
    snprintf(out, sz, "%llu.%04llu", (unsigned long long)(v / 10000), (unsigned long long)(v % 10000));
}

/* ---------- generative evaluation (Set B episodes, dynamic vocab IDs) ---------- */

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

static uint16_t u_find_vocab_id(const char *word) {
    for (int v = 0; v < U_V; v++) if (!strcmp(U_VOC[v], word)) return (uint16_t)v;
    return 0;
}

static void u_full_dist(const UWorker *wk, const UFwd *f, uint32_t *bits_out) {
    static uint32_t acc[2 * U_MAX_V];
    acc[0] = 0;
    for (int d = 0; d < U_DEPTH; d++) {
        int width = 1 << d;
        for (int p = width - 1; p >= 0; p--) {
            uint32_t base = acc[p];
            int q = u_sig(u_node_logit(wk, f, d, (uint32_t)p, 0));
            acc[2 * p] = base + U_CE[4096 - q];
            acc[2 * p + 1] = base + U_CE[q];
        }
    }
    for (int l = 0; l < U_V; l++) bits_out[U_LEAF2W[l]] = acc[l];
}

static uint16_t u_sample(UWorker *wk, const UFwd *f, uint32_t *bits) {
    uint32_t prefix = 0, b = 0;
    for (int d = 0; d < U_DEPTH; d++) {
        int q = u_sig(u_node_logit(wk, f, d, prefix, 1));
        int y = (int)(u_rand12(wk) < (uint32_t)q);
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
    UWorker wk;
    memset(&wk, 0, sizeof(wk));
    wk.m = m;
    wk.cal = m->cal;
    wk.ring = (URing *)alloc_aligned_zero(64, sizeof(URing));
    wk.ring->cap = m->cfg.W;
    wk.rng = m->cfg.seed ? m->cfg.seed : 1ULL;
    wk.lr16 = 16;

    UFwd *f = (UFwd *)alloc_aligned_zero(64, sizeof(UFwd));
    uint32_t *dist = (uint32_t *)malloc((size_t)U_V * sizeof(uint32_t));
    uint16_t cats[3] = { u_find_vocab_id("animal"), u_find_vocab_id("person"), u_find_vocab_id("vehicle") };
    uint16_t w_the = u_find_vocab_id("the");
    uint16_t w_waited = u_find_vocab_id("waited");
    uint16_t w_near = u_find_vocab_id("near");
    uint64_t t0 = now_ns();
    uint16_t *buf = (uint16_t *)malloc((size_t)(U_MAXW + 64) * 2);
    int t2_n = 0, t2_hit_subj = 0, t2_cat3_on_subj = 0, t2_hit_waited = 0, t2_hit_pl = 0;
    int t2_any_fact = 0, t2_syn_match = 0;

    for (int e = 0; e < g->n; e++) {
        const uint16_t *pr = g->prompt[e];
        int L = g->plen[e], ty = g->type[e] > 2 ? 2 : g->type[e];
        memcpy(buf, pr, (size_t)L * 2);
        u_reset_worker_stream(&wk);
        if (m->cfg.use_ctx || m->cfg.use_regs) u_med_push(&wk, buf[0]);
        if (m->cfg.use_kv) u_ring_insert(&wk, buf, 0, 0);
        for (int t = 0; t + 1 < L; t++) u_advance_state(&wk, buf, t, 0);
        u_forward(&wk, f, buf, L - 1, 0);
        u_full_dist(&wk, f, dist);
        uint16_t ans = g->ans[e];
        int best = 2, rank = 0;
        for (int v = 2; v < U_V; v++) if (dist[v] < dist[best]) best = v;
        for (int v = 2; v < U_V; v++) if (dist[v] < dist[ans]) rank++;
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
                    if (buf[i + 1] == w_waited && buf[i + 2] == w_near && buf[i + 3] == w_the) {
                        f_subj[nf] = buf[i]; f_pl[nf] = buf[i + 4]; nf++;
                    }
                }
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
                if (in_facts && qcat >= 0) { t2_any_fact++; if (bc == qcat) t2_syn_match++; }
                if (t2_n == 300) {
                    fprintf(stderr, "  [T2-AUTOPSY] hit_true_subj=%d/300 (cat3_on_hit=%d/%d) | any_fact=%d/300 (syn_given_Q0=%d/%d) waited=%d place=%d\n",
                            t2_hit_subj, t2_cat3_on_subj, t2_hit_subj, t2_any_fact, t2_syn_match, t2_any_fact,
                            t2_hit_waited, t2_hit_pl);
                }
            }
        }
        uint16_t first[64];
        uint32_t fbits[64];
        int nsurv = 0;
        uint16_t qwords[U_QWIN];
        int nq = 0;
        for (int k = L - 3; k >= 0 && k >= L - 3 - U_QWIN && nq < U_QWIN; k--) {
            if (buf[k] == 0U) break;
            if (buf[k] >= U_STOP) qwords[nq++] = buf[k];
        }
        uint64_t rng_save = wk.rng;
        for (int r = 0; r < m->cfg.M && r < 64; r++) {
            uint32_t b0;
            uint16_t tk = u_sample(&wk, f, &b0);
            int veto = 0;
            if (tk < 2U || tk == buf[L - 1]) veto = 1;
            for (int k = 0; k < nq; k++) if (qwords[k] == tk) veto = 1;
            if (!veto && m->cfg.rollout_len > 1) {
                int LL = L;
                buf[LL] = tk;
                for (int s = 1; s < m->cfg.rollout_len && s < 8; s++) {
                    u_forward(&wk, f, buf, LL, 0);
                    uint32_t bb;
                    uint16_t nx = u_sample(&wk, f, &bb);
                    LL++;
                    if (nx == 1U || nx == buf[LL - 1]) { veto = 1; break; }
                    buf[LL] = nx;
                }
                u_forward(&wk, f, buf, L - 1, 0);
            }
            if (!veto) { first[nsurv] = tk; fbits[nsurv] = b0; nsurv++; }
        }
        wk.rng = rng_save;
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
    free(buf); free(dist); free(f); free(wk.ring);
}

/* ---------- Idle 1-Core Cold-DRAM Autoregressive Decode Benchmark ---------- */

static void u_bench_decode(UModel *m, const uint16_t *seed_toks, size_t n_seed, int W, int N_steps,
                           uint64_t *out_ns_per_tok) {
    /* Fault & populate W, NC, NC_SKIP with non-zero realistic data if untrained so DRAM pages are live */
    uint64_t st = m->cfg.seed ^ 0xDEADBEEFCAFE0001ULL;
    size_t wsz = (size_t)1 << m->cfg.wlog;
    int any_w = 0;
    for (size_t i = 0; i < 4096 && i < wsz; i += 64) if (m->W[i]) { any_w = 1; break; }
    if (!any_w) {
        for (size_t i = 0; i < wsz; i++) m->W[i] = (int8_t)((int)(splitmix64_next(&st) & 31ULL) - 16);
        if (m->NC) {
            size_t ncsz = (size_t)1 << m->cfg.nclog;
            for (size_t i = 0; i < ncsz; i++) m->NC[i] = (uint16_t)(splitmix64_next(&st) & 0xFFFFU);
        }
        if (m->NC_SKIP) {
            size_t nssz = (size_t)1 << m->cfg.ncskip_log;
            for (size_t i = 0; i < nssz; i++) m->NC_SKIP[i] = (uint16_t)(splitmix64_next(&st) & 0xFFFFU);
        }
    }

    int old_W = m->cfg.W;
    m->cfg.W = W;
    UWorker wk;
    memset(&wk, 0, sizeof(wk));
    wk.m = m;
    wk.cal = m->cal;
    wk.ring = (URing *)alloc_aligned_zero(64, sizeof(URing));
    wk.ring->cap = W;
    wk.rng = m->cfg.seed ^ 0x13579BDF2468ACE0ULL;
    wk.lr16 = 16;

    UFwd *f = (UFwd *)alloc_aligned_zero(64, sizeof(UFwd));
    int warmup = 64;
    size_t pre = (size_t)W + 16;
    size_t total_len = pre + (size_t)warmup + (size_t)N_steps + 16;
    uint16_t *buf = (uint16_t *)alloc_aligned_zero(64, total_len * sizeof(uint16_t));
    for (size_t i = 0; i < pre; i++) {
        if (seed_toks && n_seed > 0) buf[i] = seed_toks[i % n_seed];
        else buf[i] = (uint16_t)(24U + (splitmix64_next(&st) % (uint64_t)(U_V - 24)));
    }
    u_reset_worker_stream(&wk);
    if (m->cfg.use_ctx || m->cfg.use_regs) u_med_push(&wk, buf[0]);
    if (m->cfg.use_kv) u_ring_insert(&wk, buf, 0, 0);
    for (size_t t = 0; t + 1 < pre; t++) u_advance_state(&wk, buf, (int64_t)t, 0);

    uint64_t sink = 0;
    uint64_t t0 = 0;
    size_t cur = pre - 1;
    for (int step = 0; step < warmup + N_steps; step++) {
        if (step == warmup) t0 = now_ns();
        u_forward(&wk, f, buf, (int64_t)cur, 0);
        uint32_t bits = 0;
        uint16_t nx = u_sample(&wk, f, &bits);
        buf[cur + 1] = nx;
        u_advance_state(&wk, buf, (int64_t)cur, 0);
        cur++;
        sink += (uint64_t)nx + bits;
    }
    uint64_t elapsed = now_ns() - t0;
    uint64_t ns_tok = elapsed / (uint64_t)N_steps;
    *out_ns_per_tok = ns_tok;
    fprintf(stderr, "[bench-decode] V=%d M=%d W=%d model=%zu B (%llu.%02llu MiB) | N=%d steps | %llu.%02llu us/tok (sink=%llu)\n",
            U_V, m->cb_M, W, u_model_bytes(m),
            (unsigned long long)(u_model_bytes(m) / 1048576ULL),
            (unsigned long long)((u_model_bytes(m) * 100ULL / 1048576ULL) % 100ULL),
            N_steps,
            (unsigned long long)(ns_tok / 1000ULL), (unsigned long long)((ns_tok / 10ULL) % 100ULL),
            (unsigned long long)(sink & 0xFFFFULL));
    m->cfg.W = old_W;
    free(buf); free(f); free(wk.ring);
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

static void u_apply_tier(UCfg *cfg, const char *tier, int V) {
    if (!strcmp(tier, "14m")) {
        cfg->B = 64; cfg->C = 64; cfg->extra_skips = 0;
        if (V <= 8192) {
            cfg->wlog = 20; cfg->nclog = 22; cfg->ncskip_log = 19; cfg->ws_log = 18;
        } else if (V <= 16384) {
            cfg->wlog = 19; cfg->nclog = 22; cfg->ncskip_log = 18; cfg->ws_log = 17;
        } else {
            cfg->wlog = 19; cfg->nclog = 21; cfg->ncskip_log = 18; cfg->ws_log = 17;
        }
    } else if (!strcmp(tier, "64m")) {
        cfg->B = 512; cfg->C = 64; cfg->wlog = 24; cfg->nclog = 24;
        cfg->ncskip_log = 21; cfg->ws_log = 20; cfg->extra_skips = 1;
    } else if (!strcmp(tier, "256m")) {
        cfg->B = 1024; cfg->C = 128; cfg->wlog = 26; cfg->nclog = 26;
        cfg->ncskip_log = 24; cfg->ws_log = 22; cfg->extra_skips = 1;
    } else {
        fprintf(stderr, "Unknown --tier %s (use 14m, 64m, or 256m)\n", tier);
        exit(1);
    }
}

int main(int argc, char **argv) {
    const char *train_p = "data/v16384/lm_train.u16", *val_p = "data/v16384/lm_val.u16",
               *vbytes_p = "data/v16384/lm_val_bytes.u8", *vtag_p = "data/v16384/lm_val_tag.u8",
               *cb_p = "data/v16384/cb_120m_m1024.bin", *counts_p = "data/v16384/counts.u32",
               *vocab_p = "data/v16384/vocab.txt", *gen_p = NULL, *json_p = NULL,
               *arm = "tm_scale", *eval_ws = "512,2048", *tier = NULL;
    const char *dom_tr[3] = { NULL, NULL, NULL }, *dom_va[3] = { NULL, NULL, NULL };
    const char *dom_vb[3] = { NULL, NULL, NULL };
    size_t max_val = 0;
    int gate0 = 0, continual = 0, bench_decode = 0;

    /* First scan for --cb and --tier so explicit flags can override tier defaults cleanly */
    for (int i = 1; i + 1 < argc; i++) {
        if (!strcmp(argv[i], "--cb")) cb_p = argv[i + 1];
        else if (!strcmp(argv[i], "--tier")) tier = argv[i + 1];
    }
    int hdr_V = 8192, hdr_M = 1024;
    if (peek_codebook_header(cb_p, &hdr_V, &hdr_M) != 0) {
        fprintf(stderr, "bad or missing codebook %s\n", cb_p);
        return 1;
    }
    U_V = hdr_V;
    U_DEPTH = __builtin_ctz((unsigned)U_V);
    U_NODES = U_V - 1;
    U_NSIG_MAXD = U_DEPTH - 3;
    U_NSIG_NODES = (1 << (U_NSIG_MAXD + 1)) - 1;

    UCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.use_ctx = 1; cfg.use_kv = 1; cfg.ticks = 2; cfg.W = 512;
    cfg.B = 64; cfg.C = 64; cfg.wlog = 20; cfg.nclog = 22; cfg.ncskip_log = 19; cfg.ws_log = 18;
    cfg.epochs = 1; cfg.consolidate = 0; cfg.cons_thresh = 8; cfg.cons_min_upd = 100;
    cfg.ta_cap = 4; cfg.k_nf = 4; cfg.M = 16; cfg.rollout_len = 3; cfg.seed = 42;
    cfg.ngram = 4; cfg.extra_skips = 0; cfg.wscale = 2; cfg.wstep = 2; cfg.bstep = 64; cfg.gstep = 32;
    cfg.nfstep = 16; cfg.nfw_init = 64; cfg.lr_decay = 1; cfg.wnorm = 1;
    cfg.cache = 1; cfg.short_win = 16; cfg.med_win = 64; cfg.l_thresh = 20; cfg.v_thresh = 16; cfg.ctx_tree = 1;
    cfg.syn_scale = 10; cfg.syn_step = 16; cfg.use_regs = 1; cfg.autopsy_t2 = 0;
    cfg.threads = 1; cfg.sync_stride = 0;
    if (tier) u_apply_tier(&cfg, tier, U_V);

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
#define ARG_S(name, dst) else if (!strcmp(a, name) && v) { dst = v; i++; }
#define ARG_I(name, dst) else if (!strcmp(a, name) && v) { dst = atoi(v); i++; }
        if (0) {}
        ARG_S("--train", train_p) ARG_S("--val", val_p) ARG_S("--val-bytes", vbytes_p) ARG_S("--val-tag", vtag_p)
        ARG_S("--cb", cb_p) ARG_S("--counts", counts_p) ARG_S("--vocab", vocab_p) ARG_S("--gen", gen_p)
        ARG_S("--json", json_p) ARG_S("--arm", arm) ARG_S("--eval-W", eval_ws) ARG_S("--tier", tier)
        ARG_S("--domA-train", dom_tr[0]) ARG_S("--domB-train", dom_tr[1]) ARG_S("--domC-train", dom_tr[2])
        ARG_S("--domA-val", dom_va[0]) ARG_S("--domB-val", dom_va[1]) ARG_S("--domC-val", dom_va[2])
        ARG_S("--domA-val-bytes", dom_vb[0]) ARG_S("--domB-val-bytes", dom_vb[1]) ARG_S("--domC-val-bytes", dom_vb[2])
        ARG_I("--use-ctx", cfg.use_ctx) ARG_I("--use-kv", cfg.use_kv) ARG_I("--ticks", cfg.ticks) ARG_I("--W", cfg.W)
        ARG_I("--buckets", cfg.B) ARG_I("--clauses", cfg.C) ARG_I("--wlog", cfg.wlog) ARG_I("--nclog", cfg.nclog)
        ARG_I("--ncskiplog", cfg.ncskip_log) ARG_I("--wslog", cfg.ws_log) ARG_I("--extra-skips", cfg.extra_skips)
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
        ARG_I("--threads", cfg.threads) ARG_I("--sync-stride", cfg.sync_stride) ARG_I("--bench-decode", bench_decode)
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
        (cfg.ncskip_log && (cfg.ncskip_log < 16 || cfg.ncskip_log > 27)) ||
        cfg.ws_log < 16 || cfg.ws_log > 26 || cfg.threads < 1 || cfg.threads > 128 ||
        cfg.ticks < 1 || cfg.ticks > 2 || cfg.ngram < 0 || cfg.ngram > 4 ||
        cfg.l_thresh < 1 || cfg.l_thresh > 32 || cfg.short_win < 2 || cfg.short_win > cfg.med_win || cfg.med_win > cfg.W) {
        fprintf(stderr, "bad config\n"); return 1;
    }

    u_init_luts();
    {
        FILE *fp = fopen(vocab_p, "r");
        if (!fp) { fprintf(stderr, "no vocab %s\n", vocab_p); return 1; }
        char line[256]; int k = 0;
        while (k < U_V && fgets(line, sizeof(line), fp)) {
            size_t L = strcspn(line, "\r\n");
            line[L] = 0;
            snprintf(U_VOC[k], sizeof(U_VOC[k]), "%.31s", line);
            U_WLEN[k++] = (uint8_t)(L + 1 > 255 ? 255 : L + 1);
        }
        fclose(fp);
        U_WLEN[1] = 8;
        U_WLEN[0] = 1;
    }
    uint64_t (*codes)[U_MAX_MW] = (uint64_t (*)[U_MAX_MW])alloc_aligned_zero(64, (size_t)U_V * U_MAX_MW * 8);
    int cb_M = 512, cb_K = 32;
    if (load_codebook_auto(cb_p, codes, U_V, &cb_M, &cb_K) != 0) { fprintf(stderr, "bad codebook %s\n", cb_p); return 1; }
    uint32_t *counts = (uint32_t *)alloc_aligned_zero(64, (size_t)U_V * sizeof(uint32_t));
    if (load_u32_file(counts_p, counts, (size_t)U_V) != 0) return 1;
    {
        uint64_t tot = 1;
        for (int v = 0; v < U_V; v++) tot += counts[v];
        uint32_t ltot = u_lg2_q16(tot) >> 16;
        for (int v = 0; v < U_V; v++) {
            uint32_t lv = u_lg2_q16((uint64_t)counts[v] + 1ULL) >> 16;
            U_IDF[v] = (uint8_t)u_clamp((int)ltot - (int)lv, 0, 20);
        }
    }
    u_build_tree((uint64_t (*const)[U_MAX_MW])codes, cb_M, cb_K);

    UModel *m = (UModel *)alloc_aligned_zero(64, sizeof(UModel));
    u_model_init(m, &cfg, codes, counts, cb_M, cb_K);
    free(counts);
    size_t mbytes = u_model_bytes(m);
    fprintf(stderr, "[%s] V=%d D=%d M=%d K=%d tier=%s threads=%d B=%d C=%d wlog=%d nclog=%d ncskip=%d ws=%d xskip=%d cons=%d model=%zu B (%llu.%02llu MiB)\n",
            arm, U_V, U_DEPTH, cb_M, cb_K, tier ? tier : "custom", cfg.threads, cfg.B, cfg.C,
            cfg.wlog, cfg.nclog, cfg.ncskip_log, cfg.ws_log, cfg.extra_skips, cfg.consolidate,
            mbytes, (unsigned long long)(mbytes / 1048576ULL), (unsigned long long)((mbytes * 100ULL / 1048576ULL) % 100ULL));

    if (bench_decode > 0) {
        size_t ns = 0;
        uint16_t *seed_toks = val_p ? load_u16_file(val_p, 65536, &ns) : NULL;
        FILE *js = json_p ? fopen(json_p, "w") : NULL;
        if (js) fprintf(js, "{\n  \"arm\": \"%s\", \"V\": %d, \"cb_M\": %d, \"tier\": \"%s\", \"model_bytes\": %zu, \"decode_ns_per_tok\": {\n",
                        arm, U_V, cb_M, tier ? tier : "custom", mbytes);
        char wbuf[128];
        snprintf(wbuf, sizeof(wbuf), "%s", eval_ws);
        int first = 1;
        for (char *tk = strtok(wbuf, ","); tk; tk = strtok(NULL, ",")) {
            int We = atoi(tk);
            if (We < 16 || We > U_MAXW) continue;
            uint64_t ns_tok = 0;
            u_bench_decode(m, seed_toks, ns, We, bench_decode, &ns_tok);
            if (js) {
                if (!first) fprintf(js, ",\n");
                fprintf(js, "    \"W%d\": %llu", We, (unsigned long long)ns_tok);
            }
            first = 0;
        }
        if (js) { fprintf(js, "\n  }\n}\n"); fclose(js); }
        free(seed_toks);
        return 0;
    }

    FILE *js = json_p ? fopen(json_p, "w") : NULL;
    if (js) fprintf(js, "{\n  \"arm\": \"%s\", \"V\": %d, \"D\": %d, \"cb_M\": %d, \"cb_K\": %d, \"tier\": \"%s\", \"threads\": %d,\n"
                        "  \"use_ctx\": %d, \"use_kv\": %d, \"ticks\": %d, \"use_regs\": %d, \"extra_skips\": %d,\n"
                        "  \"train_W\": %d, \"B\": %d, \"C\": %d, \"wlog\": %d, \"nclog\": %d, \"ncskip_log\": %d, \"ws_log\": %d,\n"
                        "  \"consolidate\": %d, \"model_bytes\": %zu, \"codebook\": \"%s\", \"seed\": %llu,\n",
                    arm, U_V, U_DEPTH, cb_M, cb_K, tier ? tier : "custom", cfg.threads,
                    cfg.use_ctx, cfg.use_kv, cfg.ticks, cfg.use_regs, cfg.extra_skips,
                    cfg.W, cfg.B, cfg.C, cfg.wlog, cfg.nclog, cfg.ncskip_log, cfg.ws_log,
                    cfg.consolidate, mbytes, cb_p, (unsigned long long)cfg.seed);

    if (continual) {
        uint16_t *tr[3], *va[3];
        uint8_t *vb[3] = { NULL, NULL, NULL };
        size_t ntr[3], nva[3];
        for (int k = 0; k < 3; k++) {
            if (!dom_tr[k] || !dom_va[k]) { fprintf(stderr, "continual needs --dom{A,B,C}-{train,val}\n"); return 1; }
            tr[k] = load_u16_file(dom_tr[k], cfg.max_train, &ntr[k]);
            va[k] = load_u16_file(dom_va[k], max_val, &nva[k]);
            if (!tr[k] || !va[k]) return 1;
            if (dom_vb[k]) {
                vb[k] = (uint8_t *)malloc(nva[k] + 1);
                if (u_load_u8(dom_vb[k], vb[k], nva[k]) != 0) { free(vb[k]); vb[k] = NULL; }
            }
        }
        UStats mat[3][3];
        uint64_t train_ms = 0;
        for (int s = 0; s < 3; s++) {
            uint64_t t0 = now_ns();
            for (int ep = 0; ep < cfg.epochs; ep++) { UStats tmp; u_pass(m, tr[s], ntr[s], 1, NULL, NULL, &tmp); }
            train_ms += (now_ns() - t0) / 1000000ULL;
            for (int d = 0; d < 3; d++) {
                u_pass(m, va[d], nva[d], 0, vb[d], NULL, &mat[s][d]);
                char tag[64];
                snprintf(tag, sizeof(tag), "[%s] after %c -> val %c", arm, 'A' + s, 'A' + d);
                u_print_stats(stderr, tag, &mat[s][d]);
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
        m->cfg.W = We;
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
    m->cfg.W = cfg.W;

    if (gen_p && !gate0) {
        UGen g;
        if (u_load_gen(gen_p, &g) == 0) {
            m->cfg.W = 1024;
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
