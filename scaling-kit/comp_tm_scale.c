/*
 * comp_tm_scale.c — Pure-Integer Compositional Semantic-Tree + Sparse MoE Tsetlin LM
 *                   (0 FP, 0 deep backprop, 0 BPTT; dynamic V=8K/16K/32K, 14/64/256 MiB, pthreads)
 *
 * Directly targets the flat data-scaling slope (-0.0096) exposed by unified_tm_scale by replacing
 * disconnected hashed tree lookups and order-blind medium context with a strictly 0-FP compositional core:
 *
 *   1. Shared Factorized int16 Semantic Tree (O(lg2 V) per token):
 *        - SimHash-initialized learned int16 embeddings E[V][D] (Q10 fixed-point, 10-bit fractional precision)
 *        - Shared int16 tree-split hyperplanes U[V-1][D] over the concept-sorted vocabulary tree
 *        - Exact 0-FP Row-Wise Integer AdaGrad (via integer isqrt) so frequent function words and
 *          rare content nouns both converge rapidly across 1M..100M tokens without quantization noise.
 *   2. Ordered Multi-Lag + Multi-Timescale Causal State + Pure-Integer Multi-Head Attention (W_att=64):
 *        - K_LAG=8 exact lag positions (t..t-7) + 4 shift-decayed causal states (tau=2,4,16,64),
 *          each circularly shifted and mixed via L1-resident block-16x16 int16 projections.
 *        - H=4 heads of pure-integer relative-position attention over the last 64 contextual states
 *          using a 0-FP integer base-2 LUT (U_EXP2) and exact online zero-BPTT credit assignment.
 *   3. Ablatable Sparse Non-Linear Compositional Experts (--moe-mode 0 | 1 | 2):
 *        - mode 0: Pure 1-layer compositional semantic tree + integer attention + NC + cache (0 hidden layers)
 *        - mode 1: Pure-Tsetlin binary clauses over sign(h_mid) writing sparse int16 vectors into h_t (0 backprop)
 *        - mode 2: Dual-Key sparsely routed int16 ReLU-Gated MoE experts (SwiGLU-analog, K_act=2 of 64..512)
 *                  with native maturity consolidation (--consolidate 1) for low catastrophic forgetting.
 *   4. Proven Long-Range Organs + Synchronized Barrier FedAvg:
 *        - Space-saving 4-gram + skip-bigram PAQ mixer (NC / NC_SKIP) + 3-scale W=4096 exact cache
 *        - Deadlock-free periodic pthread_barrier_wait FedAvg sync for hot shared matrices (zero 16-thread drift!)
 *
 * Compile: gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native -pthread comp_tm_scale.c -o comp_tm_scale
 */

#define _POSIX_C_SOURCE 200809L

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define C_MAX_V       32768
#define C_MAX_DEPTH   15
#define C_MAX_NODES   (C_MAX_V - 1)
#define C_MAX_M       1024
#define C_MAX_MW      16
#define C_MAX_K       64
#define C_MAX_D       512
#define C_BLK         16
#define C_MAX_NB      (C_MAX_D / C_BLK)
#define C_LAGS        8
#define C_STATES      4
#define C_NSRC        (C_LAGS + C_STATES)
#define C_ATT_H       4
#define C_ATT_W       64
#define C_MAX_DFF     128
#define C_MAX_EXP     1024
#define C_MAXW        8192
#define C_STOP        24
#define C_REGS        8
#define C_DOC_MINW    128
#define C_NG_SLOTS    9
#define C_LOGIT_MAX   1023
#define C_FRAC        4
#define C_FMAX        (C_LOGIT_MAX << C_FRAC)
#define C_HOT_ROWS    256
#define C_ROW_LOCKS   1024
#define C_KACT        3
#define C_MB          256
#define C_MAX_CORE    1024

/* Mode-1 pure-Tsetlin semantic clauses */
#define C_TM_C        64
#define C_TM_LITS     8
#define C_TM_TA_MAX   31
#define C_TM_TA_MIN   (-32)

/* Dynamic vocabulary globals (auto-detected from CB51 header) */
static int C_V = 16384;
static int C_DEPTH = 14;
static int C_NODES = 16383;

/* ---------- cache-line-padded spinlock ---------- */

typedef struct {
    volatile uint8_t flag;
    uint8_t pad[63];
} CSpinLock;

static inline void c_spin_lock(CSpinLock *lk) {
    while (__atomic_test_and_set(&lk->flag, __ATOMIC_ACQUIRE)) {
        while (__atomic_load_n(&lk->flag, __ATOMIC_RELAXED)) {
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
        }
    }
}

static inline void c_spin_unlock(CSpinLock *lk) {
    __atomic_clear(&lk->flag, __ATOMIC_RELEASE);
}

/* ---------- timing, RNG, memory, integer math (strictly 0 FP) ---------- */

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
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static inline uint64_t c_mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static void *alloc_zero64(size_t n) {
    size_t sz = ((n + 63) / 64) * 64;
    if (!sz) sz = 64;
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0 || !p) { fprintf(stderr, "OOM %zu\n", sz); exit(1); }
    memset(p, 0, sz);
    return p;
}

static uint64_t fnv1a(uint64_t h, const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

static inline int32_t c_clamp32(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline int16_t c_clamp16(int32_t v, int32_t lim) {
    if (v > lim) return (int16_t)lim;
    if (v < -lim) return (int16_t)(-lim);
    return (int16_t)v;
}

static inline int c_pop(int mw, const uint64_t *a) {
    int s = 0;
    for (int w = 0; w < mw; w++) s += __builtin_popcountll(a[w]);
    return s;
}

static inline int c_pop_and(int mw, const uint64_t *a, const uint64_t *b) {
    int s = 0;
    for (int w = 0; w < mw; w++) s += __builtin_popcountll(a[w] & b[w]);
    return s;
}

static uint64_t c_isqrt(uint64_t x) {
    uint64_t r = 0, bit = 1ULL << 62;
    while (bit > x) bit >>= 2;
    while (bit) {
        if (x >= r + bit) { x -= r + bit; r = (r >> 1) + bit; } else r >>= 1;
        bit >>= 2;
    }
    return r;
}

static uint32_t c_lg2_q16(uint64_t x) {
    int e = 63 - __builtin_clzll(x);
    uint64_t m = (e >= 30) ? (x >> (e - 30)) : (x << (30 - e));
    uint32_t frac = 0;
    for (int b = 15; b >= 0; b--) {
        m = (m * m) >> 30;
        if (m >= (2ULL << 30)) { m >>= 1; frac |= 1U << b; }
    }
    return ((uint32_t)e << 16) + frac;
}

/* ---------- pure-integer LUTs (0 FP) ---------- */

static int32_t  C_SIG[2 * (C_LOGIT_MAX + 1)];   /* Q6 base-2 odds -> P(1) in Q12 */
static uint32_t C_CE[4097];                     /* -lg2(p/4096) in Q16 */
static uint16_t C_E2[256];                      /* round(16384 * 2^(-d/16)) for d=0..255 */
static uint16_t C_RSQRT[2][128];                /* Q15 inverse-isqrt LUT for 0-FP fast AdamW */
static int16_t  C_CLO[32][32];                  /* Q6 count odds */
static uint8_t  C_WLEN[C_MAX_V];
static char     C_VOC[C_MAX_V][32];
static uint16_t C_LEAF2W[C_MAX_V];
static uint16_t C_W2LEAF[C_MAX_V];

static void c_init_luts(void) {
    uint64_t r[6];
    uint64_t prev = 2ULL << 30;
    for (int k = 0; k < 6; k++) { r[k] = c_isqrt(prev << 30); prev = r[k]; }
    uint64_t p2[64];
    for (int f = 0; f < 64; f++) {
        uint64_t v = 1ULL << 30;
        for (int k = 0; k < 6; k++) if ((f >> (5 - k)) & 1) v = (v * r[k]) >> 30;
        p2[f] = v;
    }
    for (int x = 0; x <= C_LOGIT_MAX; x++) {
        uint64_t e = ((1ULL << 60) / p2[x & 63]) >> (x >> 6);
        uint64_t p = ((uint64_t)4096 << 30) / ((1ULL << 30) + e);
        if (p < 1) p = 1;
        if (p > 4095) p = 4095;
        C_SIG[C_LOGIT_MAX + 1 + x] = (int32_t)p;
        int32_t pn = 4096 - (int32_t)p;
        if (pn < 1) pn = 1;
        if (x > 0) C_SIG[C_LOGIT_MAX + 1 - x] = pn;
    }
    C_SIG[0] = C_SIG[1];
    C_CE[0] = 12U << 16;
    for (int p = 1; p <= 4096; p++) C_CE[p] = (12U << 16) - c_lg2_q16((uint64_t)p);
    for (int d = 0; d < 256; d++) {
        int ip = d >> 4;
        int fp = (d & 15) << 2;   /* d/16 = ip + fp/64 */
        uint64_t v = ((1ULL << 44) / p2[fp]) >> ip;
        if (v > 16384ULL) v = 16384ULL;
        C_E2[d] = (uint16_t)v;
    }
    for (int odd = 0; odd < 2; odd++) {
        for (int mant = 0; mant < 128; mant++) {
            uint64_t rad = (uint64_t)((odd ? 2 : 1) * (128 + mant)) << 25;
            uint64_t sq = c_isqrt(rad);
            uint64_t inv = ((32768ULL << 16) + (sq >> 1)) / sq;
            if (inv > 32768ULL) inv = 32768ULL;
            C_RSQRT[odd][mant] = (uint16_t)inv;
        }
    }
    for (int a = 0; a < 32; a++)
        for (int b = 0; b < 32; b++)
            C_CLO[a][b] = (int16_t)(((int32_t)c_lg2_q16((uint64_t)(2 * b + 1)) -
                                     (int32_t)c_lg2_q16((uint64_t)(2 * a + 1))) / 1024);
}

static inline int c_sig(int32_t logit) {
    if (logit > C_LOGIT_MAX) logit = C_LOGIT_MAX;
    if (logit < -C_LOGIT_MAX) logit = -C_LOGIT_MAX;
    return C_SIG[logit + C_LOGIT_MAX + 1];
}

static inline int c_node(int d, uint32_t leaf) { return (1 << d) - 1 + (int)(leaf >> (C_DEPTH - d)); }
static inline int c_bit(int d, uint32_t leaf)  { return (int)((leaf >> (C_DEPTH - 1 - d)) & 1U); }
static inline int c_qlog(int n) {
    return n <= 2 ? n : (n <= 4 ? 3 : (n <= 8 ? 4 : (n <= 16 ? 5 : (n <= 32 ? 6 : 7))));
}

/* ---------- file loaders & concept-sorted tree ---------- */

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

static int load_u8_file(const char *path, uint8_t *dst, size_t n) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    size_t r = fread(dst, 1, n, fp);
    fclose(fp);
    return r == n ? 0 : -1;
}

static int peek_cb(const char *path, int *out_V, int *out_M) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    uint32_t h[3];
    if (fread(h, 4, 3, fp) != 3 || h[0] != 0x43423531U ||
        (h[1] != 8192U && h[1] != 16384U && h[1] != 32768U) ||
        (h[2] != 512U && h[2] != 1024U)) {
        fclose(fp); return -1;
    }
    fclose(fp);
    *out_V = (int)h[1]; *out_M = (int)h[2];
    return 0;
}

static int load_cb(const char *path, uint64_t (*codes)[C_MAX_MW], int V, int *out_M, int *out_K) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    uint32_t h[3];
    if (fread(h, 4, 3, fp) != 3 || h[0] != 0x43423531U || (int)h[1] != V) { fclose(fp); return -1; }
    int M = (int)h[2], mw = M >> 6;
    for (int v = 0; v < V; v++) {
        memset(codes[v], 0, C_MAX_MW * sizeof(uint64_t));
        if (fread(codes[v], 8, (size_t)mw, fp) != (size_t)mw) { fclose(fp); return -1; }
    }
    fclose(fp);
    *out_M = M;
    int sk = 0, cnt = 0;
    for (int v = 24; v < 256 && v < V; v++) { int p = c_pop(mw, codes[v]); if (p > 0) { sk += p; cnt++; } }
    *out_K = cnt ? ((sk + cnt / 2) / cnt) : (M == 1024 ? 64 : 32);
    return 0;
}

static void c_tree_split(uint16_t *ids, int n, int mw, uint64_t (*const codes)[C_MAX_MW]) {
    if (n <= 1) return;
    int p1 = 0;
    for (int i = 1; i < n; i++) if (ids[i] < ids[p1]) p1 = i;
    int p2 = -1, best = 1 << 30;
    for (int i = 0; i < n; i++) {
        if (i == p1) continue;
        int o = c_pop_and(mw, codes[ids[i]], codes[ids[p1]]);
        if (o < best || (o == best && ids[i] < ids[p2])) { best = o; p2 = i; }
    }
    uint16_t a = ids[p1], b = ids[p2];
    int32_t *sc = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    for (int i = 0; i < n; i++)
        sc[i] = c_pop_and(mw, codes[ids[i]], codes[a]) - c_pop_and(mw, codes[ids[i]], codes[b]);
    uint16_t *tmp = (uint16_t *)malloc((size_t)n * sizeof(uint16_t));
    int k = 0;
    for (int s = C_MAX_K; s >= -C_MAX_K; s--)
        for (int i = 0; i < n; i++) if (sc[i] == s) tmp[k++] = ids[i];
    memcpy(ids, tmp, (size_t)n * sizeof(uint16_t));
    free(tmp); free(sc);
    c_tree_split(ids, n / 2, mw, codes);
    c_tree_split(ids + n / 2, n / 2, mw, codes);
}

static void c_build_tree(uint64_t (*const codes)[C_MAX_MW], int mw) {
    for (int v = 0; v < C_V; v++) C_LEAF2W[v] = (uint16_t)v;
    c_tree_split(C_LEAF2W, C_V, mw, codes);
    for (int l = 0; l < C_V; l++) C_W2LEAF[C_LEAF2W[l]] = (uint16_t)l;
}

/* ---------- configuration ---------- */

typedef struct {
    int D, nb, d_core;         /* semantic dim (mult of 16), core SwiGLU hidden dim */
    int n_exp, d_ff;           /* sparse MoE expert count & hidden dim */
    int moe_mode;              /* 0 = Core+Tree only, 1 = Pure-Tsetlin SemMoE, 2 = IntGate SwiGLU MoE */
    int use_attn;              /* 1 = H=4 W_att=64 pure-integer contextual attention */
    int use_nc, nclog, ncskiplog, use_cache, use_regs;
    int W, short_win, med_win;
    int lr_u, lr_e, lr_proj, lr_moe, lr_attn, bstep, nfstep, gstep, nfw_init;
    int consolidate, cons_row_upd, cons_exp_upd;
    int threads, sync_stride, epochs;
    size_t max_train;
    uint64_t seed;
} CCfg;

/* ---------- Exact 0-FP Odd-Symmetric Element-Wise Integer AdamW (0 DC drift, 4-cycle C_RSQRT LUT!) ---------- */

static inline void c_adamw_elem(int16_t *w, int32_t *m_st, uint32_t *v_st, int32_t g,
                                int32_t lr_q8, int wd_sh, int lim, uint32_t *dith) {
    g = c_clamp32(g, -8191, 8191);
    /* Q2 momentum with exact odd-symmetric 7/8 decay (decays all the way to 0 for both + and -) */
    int32_t pm = *m_st;
    int32_t dm = (pm > 0) ? ((pm + 7) >> 3) : ((pm < 0) ? -(((-pm) + 7) >> 3) : 0);
    int32_t mt = pm - dm + (g << 2);
    *m_st = mt;
    int64_t g64 = (int64_t)g;
    uint64_t g2 = (uint64_t)(g64 * g64);
    uint64_t pv = (uint64_t)(*v_st);
    uint64_t vt = pv - ((pv + 63ULL) >> 6) + g2;
    if (vt > 0xFFFFFFFFULL) vt = 0xFFFFFFFFULL;
    *v_st = (uint32_t)vt;
    uint64_t vt64 = vt + 64ULL;
    int e = 63 - __builtin_clzll(vt64);
    int half = e >> 1;
    int odd = e & 1;
    int mant = (e >= 7) ? (int)((vt64 >> (e - 7)) & 127ULL) : (int)((vt64 << (7 - e)) & 127ULL);
    int64_t num = (int64_t)mt * (int64_t)lr_q8 * (int64_t)C_RSQRT[odd][mant];
    int sh = 17 + half; /* Q2 mt (+2) + Q15 C_RSQRT (+15) + 2^half = exact Q8 step */
    int64_t step_q8 = (num >= 0) ? (num >> sh) : -((-num) >> sh);
    int64_t dec_q8 = 0LL;
    if (wd_sh) {
        int64_t wnum = (int64_t)(*w) * (int64_t)lr_q8;
        dec_q8 = (wnum >= 0) ? (wnum >> wd_sh) : -((-wnum) >> wd_sh);
    }
    *dith += 0x9E3779B9U;
    int32_t dw = (int32_t)((step_q8 - dec_q8 + (int64_t)(*dith >> 24)) >> 8);
    if (dw) *w = c_clamp16((int32_t)(*w) + dw, lim);
}

static inline void c_adamw_flush(int16_t *W, int32_t *G, int32_t *M, uint32_t *V, size_t n,
                                 int mb_cnt, int32_t lr_q8, int wd_sh, int lim, uint64_t *rng) {
    uint32_t dith = (uint32_t)xorshift64star(rng);
    int32_t div = mb_cnt >> 2; /* keep 4x sub-unit precision, invariant to mb_cnt */
    if (div < 1) div = 1;
    for (size_t i = 0; i < n; i++) {
        int32_t g = G[i] / div;
        c_adamw_elem(&W[i], &M[i], &V[i], g, lr_q8, wd_sh, lim, &dith);
        G[i] = 0;
    }
}

/* ---------- Block-16x16 projection helpers (pure int16 -> int32, 0 FP) ---------- */

static inline void blk16_matvec_add(const int16_t *M, const int16_t *x, int32_t *y, int nb, int rot_blk) {
    for (int b = 0; b < nb; b++) {
        int sb = (b + rot_blk) % nb;
        const int16_t *xb = x + sb * C_BLK;
        const int16_t *mb = M + (size_t)b * C_BLK * C_BLK;
        int32_t *yb = y + b * C_BLK;
        for (int r = 0; r < C_BLK; r++) {
            const int16_t *mr = mb + r * C_BLK;
            int32_t s = 0;
            for (int c = 0; c < C_BLK; c++) s += (int32_t)mr[c] * (int32_t)xb[c];
            yb[r] += s >> 10;
        }
    }
}

/* Fast per-token backward to x + int32 gradient accumulation into gM (flushed every C_MB=64 tokens!) */
static inline void blk16_grad_acc(const int16_t *M, int32_t *gM, const int16_t *x,
                                  const int32_t *gy, int32_t *gx, int nb, int rot_blk) {
    for (int b = 0; b < nb; b++) {
        int sb = (b + rot_blk) % nb;
        const int16_t *xb = x + sb * C_BLK;
        const int16_t *mb = M + (size_t)b * C_BLK * C_BLK;
        int32_t *gmb = gM + (size_t)b * C_BLK * C_BLK;
        const int32_t *gb = gy + b * C_BLK;
        int32_t *gxb = gx ? (gx + sb * C_BLK) : NULL;
        for (int r = 0; r < C_BLK; r++) {
            int32_t gr = gb[r];
            if (!gr) continue;
            const int16_t *mr = mb + r * C_BLK;
            int32_t *gmr = gmb + r * C_BLK;
            if (gxb) {
                for (int c = 0; c < C_BLK; c++) gxb[c] += (gr * (int32_t)mr[c]) >> 10;
            }
            for (int c = 0; c < C_BLK; c++) gmr[c] += (gr * (int32_t)xb[c]) >> 10;
        }
    }
}

/* Exact 0-FP integer RMSNorm: scales int32 x[D] -> int16 y[D] with RMS(y) = 512 (0.5 in Q10) */
static inline uint32_t c_rmsnorm32(const int32_t *x, int16_t *y, int D) {
    uint64_t ss = 0;
    for (int j = 0; j < D; j++) {
        int64_t v = x[j];
        ss += (uint64_t)(v * v);
    }
    uint32_t rms = (uint32_t)c_isqrt(ss / (uint64_t)D + 256ULL);
    if (rms < 32U) rms = 32U;
    int64_t sc = (512LL << 12) / (int64_t)rms;
    for (int j = 0; j < D; j++) y[j] = c_clamp16((int32_t)(((int64_t)x[j] * sc) >> 12), 4096);
    return rms;
}

/* Exact tangent-plane Jacobian of RMSNorm (projects out radial drift, prevents weight explosion) */
static inline void c_rmsnorm_bwd(const int16_t *y, uint32_t rms, const int32_t *gy, int32_t *gx, int D) {
    int64_t dot = 0;
    for (int j = 0; j < D; j++) dot += (int64_t)gy[j] * (int64_t)y[j];
    int64_t proj_q9 = (dot / (int64_t)D) >> 9;
    int64_t sc = (512LL << 12) / (int64_t)(rms < 32U ? 32U : rms);
    for (int j = 0; j < D; j++) {
        int64_t tang = (int64_t)gy[j] - ((proj_q9 * (int64_t)y[j]) >> 9);
        gx[j] = c_clamp32((int32_t)((tang * sc) >> 12), -16384, 16384);
    }
}

/* ---------- Mode-1 Pure-Tsetlin Semantic MoE (0 backprop) ---------- */

typedef struct {
    uint16_t lit[C_TM_LITS];
    int8_t   ta_pos[C_TM_LITS];
    int8_t   ta_neg[C_TM_LITS];
    uint8_t  inc_pos, inc_neg;
    uint8_t  mature;
    uint16_t upd;
} CTMClause;

/* ---------- Shared Dense State (synced via exact periodic barrier FedAvg) ---------- */

typedef struct {
    /* Block-16x16 projections for 8 lags + 4 causal states + Monarch mix + Q + O attention */
    int16_t  M_src[C_NSRC][C_MAX_NB * C_BLK * C_BLK];
    int16_t  M_mix[C_MAX_NB * C_BLK * C_BLK];
    int16_t  M_q[C_MAX_NB * C_BLK * C_BLK];
    int16_t  M_o[C_MAX_NB * C_BLK * C_BLK];
    int16_t  rel_bias[C_ATT_H][C_ATT_W];       /* Q4 relative-position attention bias */
    /* Shared L1-resident Pre-Norm Core Residual ReLU MLP (D -> d_core -> D, hit on every token!) */
    int16_t  core_A[C_MAX_CORE * C_MAX_D];
    int16_t  core_bias[C_MAX_CORE];
    int16_t  core_C[C_MAX_CORE * C_MAX_D];
    uint32_t core_upd;
    /* Calibration tables (base + 8 unsupervised registers) */
    int16_t  bias_base[C_MAX_NODES];
    uint16_t bias_base_upd[C_MAX_NODES];
    int16_t  bias_reg[C_REGS][C_MAX_NODES];
    uint16_t bias_reg_upd[C_REGS][C_MAX_NODES];
    int16_t  NFw[6][C_NG_SLOTS][C_MAX_DEPTH][8];
    int16_t  NFb[6][C_NG_SLOTS][C_MAX_DEPTH][8];
    uint16_t NF_upd[6][C_NG_SLOTS][C_MAX_DEPTH][8];
    int16_t  CW[3][C_MAX_DEPTH][8][8];
    uint16_t CW_upd[3][C_MAX_DEPTH][8][8];
    /* Hot rows (0..C_HOT_ROWS-1 = top 256 words & tree depths 0..7) synced cleanly at barrier */
    int16_t  E_hot[C_HOT_ROWS][C_MAX_D];
    int16_t  U_hot[C_HOT_ROWS][C_MAX_D];
    uint32_t E_hot_upd[C_HOT_ROWS];
    uint32_t U_hot_upd[C_HOT_ROWS];
} CSharedDense;

/* ---------- Main Model ---------- */

typedef struct {
    CCfg cfg;
    int cb_M, cb_mw, cb_K;
    uint64_t (*codes)[C_MAX_MW];
    /* Shared int16 embeddings & tree hyperplanes (rows >= C_HOT_ROWS live here; < C_HOT_ROWS mirrored in sd) */
    int16_t  *E;              /* [C_V * D] */
    int16_t  *U;              /* [C_NODES * D] */
    /* Training-only 0-FP element-wise AdamW scratch (NULL during decode / gate0 -> 0 checkpoint bytes!) */
    int32_t  *E_m;            /* [C_V * D] */
    uint32_t *E_v;            /* [C_V * D] */
    int32_t  *U_m;            /* [C_NODES * D] */
    uint32_t *U_v;            /* [C_NODES * D] */
    uint32_t *E_upd;          /* [C_V] visit count for consolidation */
    uint32_t *U_upd;          /* [C_NODES] */
    CSpinLock e_locks[C_ROW_LOCKS];
    CSpinLock u_locks[C_ROW_LOCKS];
    /* Mode-2 Sparse Routed IntGate SwiGLU Experts */
    int16_t  *exp_A;          /* [n_exp * d_ff * D] */
    int16_t  *exp_B;          /* [n_exp * d_ff * D] */
    int16_t  *exp_C;          /* [n_exp * d_ff * D] */
    uint32_t *exp_upd;        /* [n_exp] */
    uint32_t *exp_g2;         /* [n_exp] */
    CSpinLock *exp_locks;     /* [n_exp] */
    /* Mode-1 Pure-Tsetlin Semantic MoE Experts */
    CTMClause *tm_cl;         /* [n_exp * C_TM_C] */
    int16_t   *tm_W;          /* [n_exp * C_TM_C * D] */
    /* Residual n-gram tables */
    uint16_t *NC;
    uint16_t *NC_SKIP;
    uint64_t  nkey[C_MAX_NODES];
    uint16_t  route[C_MAX_V];
    uint64_t  reg_mask[3][C_MAX_MW];
    /* Shared dense synced tables */
    CSharedDense *sd;
} CModel;

/* ---------- Per-Thread Stream, Attention Ring & Mini-Batch AdamW Buffers ---------- */

typedef struct {
    int cap, head, n, s_n, m_n, l_n;
    uint16_t tok[C_MAXW];
    int64_t  pos[C_MAXW];
    uint16_t cntW[2 * C_MAX_V];
    uint16_t cntL[2 * C_MAX_V];
    uint16_t cntM[2 * C_MAX_V];
    uint16_t cntS[2 * C_MAX_V];
    /* L1-resident contextual attention ring (last 64 steps) */
    int att_head, att_len;
    int8_t  att_K[C_ATT_W][C_MAX_D];
    int8_t  att_V[C_ATT_W][C_MAX_D];
    /* Multi-timescale shift-decayed causal states (Q10 in int32 for smooth decay) */
    int32_t st[C_STATES][C_MAX_D];
    /* Frozen-SimHash stationary register accumulator (zero training drift!) */
    int32_t reg_acc[3];
    uint16_t p1, p2;
    int reg;
} CStream;

typedef struct {
    int32_t  *gM_src, *mM_src; uint32_t *vM_src; /* [C_NSRC * nb * 256] */
    int32_t  *gM_mix, *mM_mix; uint32_t *vM_mix; /* [nb * 256] */
    int32_t  *gM_q,   *mM_q;   uint32_t *vM_q;   /* [nb * 256] */
    int32_t  *gM_o,   *mM_o;   uint32_t *vM_o;   /* [nb * 256] */
    int32_t  *gCore_A, *mCore_A; uint32_t *vCore_A; /* [d_core * D] */
    int32_t  *gCore_b, *mCore_b; uint32_t *vCore_b; /* [d_core] */
    int32_t  *gCore_C, *mCore_C; uint32_t *vCore_C; /* [d_core * D] */
    int32_t  *gE_hot,  *mE_hot;  uint32_t *vE_hot;  /* [C_HOT_ROWS * D] */
    int32_t  *gU_hot,  *mU_hot;  uint32_t *vU_hot;  /* [C_HOT_ROWS * D] */
    uint8_t   e_hot_hit[C_HOT_ROWS];
    uint8_t   u_hot_hit[C_HOT_ROWS];
    int       mb_cnt;
} CGradAcc;

typedef struct {
    uint16_t lag[C_LAGS];
    int16_t  e_lag[C_LAGS][C_MAX_D];
    int16_t  s_cur[C_STATES][C_MAX_D];
    int16_t  h_raw[C_MAX_D];
    uint32_t norm_raw;
    int16_t  h_tr[C_MAX_D];
    int16_t  h_lin[C_MAX_D];
    uint32_t norm_lin;
    int16_t  q_att[C_MAX_D];
    int16_t  att_ctx[C_MAX_D];
    uint16_t att_w[C_ATT_H][C_ATT_W];
    int32_t  att_sumw[C_ATT_H];
    int      att_cnt;
    int16_t  h_mid[C_MAX_D];
    uint32_t norm_mid;
    /* Shared Pre-Norm Core ReLU MLP cache */
    int16_t  core_z[C_MAX_CORE];
    int16_t  h_core[C_MAX_D];
    /* Active MoE cache (K_act = 3: lag0, lag1, bigram(lag1, lag0)) */
    int      e_idx[C_KACT];
    int16_t  moe_a[C_KACT][C_MAX_DFF];
    int16_t  moe_b[C_KACT][C_MAX_DFF];
    int16_t  moe_z[C_KACT][C_MAX_DFF];
    uint8_t  tm_fire[C_KACT][C_TM_C];
    int16_t  h_out[C_MAX_D];
    /* N-gram keys */
    int      nng;
    uint64_t ngk[C_NG_SLOTS];
} CFwd;

typedef struct {
    CModel *m;
    CSharedDense *sd;
    CSharedDense *sd_base;
    CStream *st;
    CGradAcc *ga;
    uint64_t rng;
    int lr16;
    int mt;
    int mb_lim;
} CWorker;

/* ---------- Helpers for E/U access (hot vs cold rows) ---------- */

static inline const int16_t *c_get_E(const CWorker *wk, uint16_t v) {
    if (v < C_HOT_ROWS) return wk->sd->E_hot[v];
    return wk->m->E + (size_t)v * (size_t)wk->m->cfg.D;
}

static inline const int16_t *c_get_U(const CWorker *wk, int n) {
    if (n < C_HOT_ROWS) return wk->sd->U_hot[n];
    return wk->m->U + (size_t)n * (size_t)wk->m->cfg.D;
}

static inline uint32_t c_nc_idx(const CModel *m, uint64_t key, int n) {
    return (uint32_t)(((key ^ m->nkey[n]) * 0x9FB21C651E98DF25ULL) >> (64 - m->cfg.nclog));
}

static inline uint32_t c_ncskip_idx(const CModel *m, uint64_t key, int n) {
    return (uint32_t)(((key ^ m->nkey[n]) * 0x9FB21C651E98DF25ULL) >> (64 - m->cfg.ncskiplog));
}

/* ---------- Model Initialization & Byte Accounting ---------- */

static void c_init_model(CModel *m, const CCfg *cfg, uint64_t (*codes)[C_MAX_MW], int cb_M, int cb_K) {
    memset(m, 0, sizeof(*m));
    m->cfg = *cfg;
    m->cb_M = cb_M; m->cb_mw = cb_M >> 6; m->cb_K = cb_K;
    m->codes = codes;
    m->sd = (CSharedDense *)alloc_zero64(sizeof(CSharedDense));

    const int D = cfg->D, nb = cfg->nb;
    m->E = (int16_t *)alloc_zero64((size_t)C_V * (size_t)D * sizeof(int16_t));
    m->U = (int16_t *)alloc_zero64((size_t)C_NODES * (size_t)D * sizeof(int16_t));
    m->E_upd = (uint32_t *)alloc_zero64((size_t)C_V * sizeof(uint32_t));
    m->U_upd = (uint32_t *)alloc_zero64((size_t)C_NODES * sizeof(uint32_t));

    /* SimHash-initialized E[v]: project 1024-bit concept code into Q10 int16 vector so synonyms start aligned! */
    uint64_t st = cfg->seed ^ 0x51A14A54E11B0001ULL;
    uint16_t proj_idx[C_MAX_M][8];
    int8_t   proj_sgn[C_MAX_M][8];
    for (int j = 0; j < cb_M; j++) {
        for (int k = 0; k < 8; k++) {
            proj_idx[j][k] = (uint16_t)(splitmix64_next(&st) % (uint64_t)D);
            proj_sgn[j][k] = (splitmix64_next(&st) & 1ULL) ? 1 : -1;
        }
    }
    int e_sc = (D >= 384) ? 128 : ((D >= 256) ? 104 : 80);
    for (int v = 0; v < C_V; v++) {
        int32_t acc[C_MAX_D];
        memset(acc, 0, (size_t)D * sizeof(int32_t));
        int any = 0;
        for (int w = 0; w < m->cb_mw; w++) {
            uint64_t bm = codes[v][w];
            while (bm) {
                int j = (w << 6) + __builtin_ctzll(bm);
                bm &= bm - 1ULL;
                any = 1;
                for (int k = 0; k < 8; k++) acc[proj_idx[j][k]] += (int32_t)proj_sgn[j][k] * e_sc;
            }
        }
        int16_t *ev = m->E + (size_t)v * (size_t)D;
        if (!any) {
            for (int d = 0; d < D; d++) ev[d] = (int16_t)((int)(splitmix64_next(&st) % 257ULL) - 128);
        } else {
            for (int d = 0; d < D; d++) ev[d] = c_clamp16(acc[d], 1024);
        }
        if (v < C_HOT_ROWS) memcpy(m->sd->E_hot[v], ev, (size_t)D * sizeof(int16_t));
    }

    /* Initialize lag & causal-state block-16x16 projections with decaying diagonal + small off-diag noise */
    static const int diag_init[C_NSRC] = { 768, 512, 384, 256, 192, 160, 128, 96, 384, 256, 192, 128 };
    for (int s = 0; s < C_NSRC; s++) {
        for (int b = 0; b < nb; b++) {
            int16_t *mb = m->sd->M_src[s] + (size_t)b * C_BLK * C_BLK;
            for (int r = 0; r < C_BLK; r++) {
                for (int c = 0; c < C_BLK; c++) {
                    int16_t noise = (int16_t)((int)(splitmix64_next(&st) % 129ULL) - 64);
                    mb[r * C_BLK + c] = (r == c) ? (int16_t)(diag_init[s] + noise) : noise;
                }
            }
        }
    }
    /* Monarch cross-block mix M_mix starts at 0 (clean residual identity!) */
    memset(m->sd->M_mix, 0, sizeof(m->sd->M_mix));

    /* Initialize attention Q/O projections (M_o = 0 for clean residual start!) and ALiBi-style distance decay slopes */
    for (int b = 0; b < nb; b++) {
        int16_t *mq = m->sd->M_q + (size_t)b * C_BLK * C_BLK;
        int16_t *mo = m->sd->M_o + (size_t)b * C_BLK * C_BLK;
        for (int r = 0; r < C_BLK; r++) {
            for (int c = 0; c < C_BLK; c++) {
                mq[r * C_BLK + c] = (r == c) ? 512 : (int16_t)((int)(splitmix64_next(&st) % 65ULL) - 32);
                mo[r * C_BLK + c] = 0;
            }
        }
    }
    static const int slope_q4[C_ATT_H] = { 16, 8, 4, 2 }; /* sharp local -> broad 64-tok head */
    for (int h = 0; h < C_ATT_H; h++)
        for (int i = 0; i < C_ATT_W; i++)
            m->sd->rel_bias[h][i] = (int16_t)(-((i * slope_q4[h]) >> 2));

    /* Initialize Shared Pre-Norm Core Residual ReLU MLP (A ~ 1/isqrt(D), bias=0, C=0 -> exact Gate 0!) */
    if (cfg->d_core > 0) {
        size_t csz = (size_t)cfg->d_core * (size_t)D;
        int lim = (int)(1773ULL / c_isqrt((uint64_t)D));
        if (lim < 32) lim = 32;
        uint64_t span = (uint64_t)(2 * lim + 1);
        for (size_t i = 0; i < csz; i++) {
            m->sd->core_A[i] = (int16_t)((int)(splitmix64_next(&st) % span) - lim);
            m->sd->core_C[i] = 0;
        }
        memset(m->sd->core_bias, 0, (size_t)cfg->d_core * sizeof(int16_t));
    }

    /* MoE experts */
    m->exp_locks = (CSpinLock *)alloc_zero64((size_t)cfg->n_exp * sizeof(CSpinLock));
    m->exp_upd = (uint32_t *)alloc_zero64((size_t)cfg->n_exp * sizeof(uint32_t));
    m->exp_g2 = (uint32_t *)alloc_zero64((size_t)cfg->n_exp * sizeof(uint32_t));
    if (cfg->moe_mode == 2) {
        size_t esz = (size_t)cfg->n_exp * (size_t)cfg->d_ff * (size_t)D;
        m->exp_A = (int16_t *)alloc_zero64(esz * sizeof(int16_t));
        m->exp_B = (int16_t *)alloc_zero64(esz * sizeof(int16_t));
        m->exp_C = (int16_t *)alloc_zero64(esz * sizeof(int16_t));
        int lim = (int)(1773ULL / c_isqrt((uint64_t)D));
        if (lim < 32) lim = 32;
        uint64_t span = (uint64_t)(2 * lim + 1);
        for (size_t i = 0; i < esz; i++) {
            m->exp_A[i] = (int16_t)((int)(splitmix64_next(&st) % span) - lim);
            m->exp_B[i] = (int16_t)((int)(splitmix64_next(&st) % span) - lim);
        }
    } else if (cfg->moe_mode == 1) {
        size_t ncl = (size_t)cfg->n_exp * C_TM_C;
        m->tm_cl = (CTMClause *)alloc_zero64(ncl * sizeof(CTMClause));
        m->tm_W = (int16_t *)alloc_zero64(ncl * (size_t)D * sizeof(int16_t));
        for (size_t g = 0; g < ncl; g++) {
            for (int l = 0; l < C_TM_LITS; l++) {
                m->tm_cl[g].lit[l] = (uint16_t)(splitmix64_next(&st) % (uint64_t)D);
                m->tm_cl[g].ta_pos[l] = -4;
                m->tm_cl[g].ta_neg[l] = -4;
            }
            if ((g % C_TM_C) != 0) {
                int l0 = (int)(splitmix64_next(&st) & (C_TM_LITS - 1));
                if (splitmix64_next(&st) & 1ULL) { m->tm_cl[g].ta_pos[l0] = 0; m->tm_cl[g].inc_pos = (uint8_t)(1U << l0); }
                else { m->tm_cl[g].ta_neg[l0] = 0; m->tm_cl[g].inc_neg = (uint8_t)(1U << l0); }
            }
        }
    }

    /* Residual n-gram PAQ tables & route map */
    for (int o = 0; o < 6; o++)
        for (int k = 0; k < C_NG_SLOTS; k++)
            for (int d = 0; d < C_DEPTH; d++)
                for (int q = 0; q < 8; q++)
                    m->sd->NFw[o][k][d][q] = (int16_t)(cfg->nfw_init << C_FRAC);
    if (cfg->use_nc && cfg->nclog)
        m->NC = (uint16_t *)alloc_zero64(((size_t)1 << cfg->nclog) * sizeof(uint16_t));
    if (cfg->use_nc && cfg->ncskiplog)
        m->NC_SKIP = (uint16_t *)alloc_zero64(((size_t)1 << cfg->ncskiplog) * sizeof(uint16_t));
    for (int n = 0; n < C_NODES; n++) m->nkey[n] = c_mix64((uint64_t)n * 0x632BE59BD9B4E019ULL ^ cfg->seed);

    int half = cfg->n_exp / 2, lg = 0;
    while ((1 << lg) < half) lg++;
    for (int v = 0; v < C_V; v++) {
        if (v < half) m->route[v] = (uint16_t)v;
        else m->route[v] = (uint16_t)(half + (int)(C_W2LEAF[v] >> (C_DEPTH - lg)));
    }
    /* Frozen random 50%-density SimHash masks for 100% stationary unsupervised register routing */
    for (int r = 0; r < 3; r++)
        for (int w = 0; w < m->cb_mw; w++)
            m->reg_mask[r][w] = splitmix64_next(&st);
}

static void c_ensure_adam_cold(CModel *m) {
    const int D = m->cfg.D;
    if (!m->E_m) m->E_m = (int32_t *)alloc_zero64((size_t)C_V * (size_t)D * sizeof(int32_t));
    if (!m->E_v) m->E_v = (uint32_t *)alloc_zero64((size_t)C_V * (size_t)D * sizeof(uint32_t));
    if (!m->U_m) m->U_m = (int32_t *)alloc_zero64((size_t)C_NODES * (size_t)D * sizeof(int32_t));
    if (!m->U_v) m->U_v = (uint32_t *)alloc_zero64((size_t)C_NODES * (size_t)D * sizeof(uint32_t));
}

static CGradAcc *c_grad_alloc(const CCfg *c) {
    CGradAcc *ga = (CGradAcc *)alloc_zero64(sizeof(CGradAcc));
    size_t n_blk = (size_t)c->nb * C_BLK * C_BLK;
    size_t n_src = (size_t)C_NSRC * n_blk;
    size_t n_core = (size_t)(c->d_core > 0 ? c->d_core : 1) * (size_t)c->D;
    size_t n_cb = (size_t)(c->d_core > 0 ? c->d_core : 1);
    size_t n_hot = (size_t)C_HOT_ROWS * (size_t)c->D;
    ga->gM_src = (int32_t *)alloc_zero64(n_src * 4); ga->mM_src = (int32_t *)alloc_zero64(n_src * 4); ga->vM_src = (uint32_t *)alloc_zero64(n_src * 4);
    ga->gM_mix = (int32_t *)alloc_zero64(n_blk * 4); ga->mM_mix = (int32_t *)alloc_zero64(n_blk * 4); ga->vM_mix = (uint32_t *)alloc_zero64(n_blk * 4);
    ga->gM_q   = (int32_t *)alloc_zero64(n_blk * 4); ga->mM_q   = (int32_t *)alloc_zero64(n_blk * 4); ga->vM_q   = (uint32_t *)alloc_zero64(n_blk * 4);
    ga->gM_o   = (int32_t *)alloc_zero64(n_blk * 4); ga->mM_o   = (int32_t *)alloc_zero64(n_blk * 4); ga->vM_o   = (uint32_t *)alloc_zero64(n_blk * 4);
    ga->gCore_A = (int32_t *)alloc_zero64(n_core * 4); ga->mCore_A = (int32_t *)alloc_zero64(n_core * 4); ga->vCore_A = (uint32_t *)alloc_zero64(n_core * 4);
    ga->gCore_b = (int32_t *)alloc_zero64(n_cb * 4);   ga->mCore_b = (int32_t *)alloc_zero64(n_cb * 4);   ga->vCore_b = (uint32_t *)alloc_zero64(n_cb * 4);
    ga->gCore_C = (int32_t *)alloc_zero64(n_core * 4); ga->mCore_C = (int32_t *)alloc_zero64(n_core * 4); ga->vCore_C = (uint32_t *)alloc_zero64(n_core * 4);
    ga->gE_hot = (int32_t *)alloc_zero64(n_hot * 4); ga->mE_hot = (int32_t *)alloc_zero64(n_hot * 4); ga->vE_hot = (uint32_t *)alloc_zero64(n_hot * 4);
    ga->gU_hot = (int32_t *)alloc_zero64(n_hot * 4); ga->mU_hot = (int32_t *)alloc_zero64(n_hot * 4); ga->vU_hot = (uint32_t *)alloc_zero64(n_hot * 4);
    return ga;
}

static void c_grad_free(CGradAcc *ga) {
    if (!ga) return;
    free(ga->gM_src); free(ga->mM_src); free(ga->vM_src);
    free(ga->gM_mix); free(ga->mM_mix); free(ga->vM_mix);
    free(ga->gM_q);   free(ga->mM_q);   free(ga->vM_q);
    free(ga->gM_o);   free(ga->mM_o);   free(ga->vM_o);
    free(ga->gCore_A); free(ga->mCore_A); free(ga->vCore_A);
    free(ga->gCore_b); free(ga->mCore_b); free(ga->vCore_b);
    free(ga->gCore_C); free(ga->mCore_C); free(ga->vCore_C);
    free(ga->gE_hot);  free(ga->mE_hot);  free(ga->vE_hot);
    free(ga->gU_hot);  free(ga->mU_hot);  free(ga->vU_hot);
    free(ga);
}

static size_t c_model_bytes(const CModel *m) {
    const CCfg *c = &m->cfg;
    size_t b = 0;
    b += (size_t)C_V * (size_t)c->D * sizeof(int16_t);
    b += (size_t)C_NODES * (size_t)c->D * sizeof(int16_t);
    b += (size_t)(C_NSRC + 1 + (c->use_attn ? 2 : 0)) * (size_t)c->nb * C_BLK * C_BLK * sizeof(int16_t);
    if (c->use_attn) b += sizeof(m->sd->rel_bias);
    if (c->d_core > 0) b += (2 * (size_t)c->d_core * (size_t)c->D + (size_t)c->d_core) * sizeof(int16_t);
    if (c->moe_mode == 2) b += 3 * (size_t)c->n_exp * (size_t)c->d_ff * (size_t)c->D * sizeof(int16_t);
    else if (c->moe_mode == 1) b += (size_t)c->n_exp * C_TM_C * (sizeof(CTMClause) + (size_t)c->D * sizeof(int16_t));
    if (m->NC) b += ((size_t)1 << c->nclog) * sizeof(uint16_t);
    if (m->NC_SKIP) b += ((size_t)1 << c->ncskiplog) * sizeof(uint16_t);
    b += (size_t)C_NODES * sizeof(int16_t) * (size_t)(c->use_regs ? (1 + C_REGS) : 1);
    b += 2 * 6 * C_NG_SLOTS * (size_t)C_DEPTH * 8 * sizeof(int16_t);
    b += 3 * (size_t)C_DEPTH * 8 * 8 * sizeof(int16_t);
    b += (size_t)C_V * (size_t)m->cb_mw * sizeof(uint64_t);
    return b;
}

static uint64_t c_weight_hash(const CModel *m) {
    uint64_t h = 14695981039346656037ULL;
    const CCfg *c = &m->cfg;
    h = fnv1a(h, (const uint8_t *)m->E, (size_t)C_V * (size_t)c->D * sizeof(int16_t));
    h = fnv1a(h, (const uint8_t *)m->U, (size_t)C_NODES * (size_t)c->D * sizeof(int16_t));
    h = fnv1a(h, (const uint8_t *)m->sd->E_hot, sizeof(m->sd->E_hot));
    h = fnv1a(h, (const uint8_t *)m->sd->U_hot, sizeof(m->sd->U_hot));
    h = fnv1a(h, (const uint8_t *)m->sd->M_src, sizeof(m->sd->M_src));
    h = fnv1a(h, (const uint8_t *)m->sd->M_mix, sizeof(m->sd->M_mix));
    h = fnv1a(h, (const uint8_t *)m->sd->M_q, sizeof(m->sd->M_q));
    h = fnv1a(h, (const uint8_t *)m->sd->M_o, sizeof(m->sd->M_o));
    h = fnv1a(h, (const uint8_t *)m->sd->rel_bias, sizeof(m->sd->rel_bias));
    if (c->d_core > 0) {
        size_t csz = (size_t)c->d_core * (size_t)c->D * sizeof(int16_t);
        h = fnv1a(h, (const uint8_t *)m->sd->core_A, csz);
        h = fnv1a(h, (const uint8_t *)m->sd->core_bias, (size_t)c->d_core * sizeof(int16_t));
        h = fnv1a(h, (const uint8_t *)m->sd->core_C, csz);
    }
    h = fnv1a(h, (const uint8_t *)m->sd->bias_base, (size_t)C_NODES * sizeof(int16_t));
    h = fnv1a(h, (const uint8_t *)m->sd->NFw, sizeof(m->sd->NFw));
    h = fnv1a(h, (const uint8_t *)m->sd->NFb, sizeof(m->sd->NFb));
    h = fnv1a(h, (const uint8_t *)m->sd->CW, sizeof(m->sd->CW));
    if (c->moe_mode == 2 && m->exp_C) {
        size_t esz = (size_t)c->n_exp * (size_t)c->d_ff * (size_t)c->D * sizeof(int16_t);
        h = fnv1a(h, (const uint8_t *)m->exp_A, esz);
        h = fnv1a(h, (const uint8_t *)m->exp_B, esz);
        h = fnv1a(h, (const uint8_t *)m->exp_C, esz);
    } else if (c->moe_mode == 1 && m->tm_W) {
        h = fnv1a(h, (const uint8_t *)m->tm_W, (size_t)c->n_exp * C_TM_C * (size_t)c->D * sizeof(int16_t));
    }
    if (m->NC) h = fnv1a(h, (const uint8_t *)m->NC, ((size_t)1 << c->nclog) * sizeof(uint16_t));
    if (m->NC_SKIP) h = fnv1a(h, (const uint8_t *)m->NC_SKIP, ((size_t)1 << c->ncskiplog) * sizeof(uint16_t));
    return h;
}

/* ---------- Stream Ring + Multi-Timescale Causal State ---------- */

static void c_stream_reset(CStream *s, int W) {
    s->cap = W; s->head = 0; s->n = 0; s->s_n = 0; s->m_n = 0; s->l_n = 0;
    s->att_head = 0; s->att_len = 0; s->p1 = 0; s->p2 = 0; s->reg = 0;
    s->reg_acc[0] = s->reg_acc[1] = s->reg_acc[2] = 0;
    size_t csz = (size_t)(2 * C_V) * sizeof(uint16_t);
    memset(s->cntW, 0, csz);
    memset(s->cntL, 0, csz);
    memset(s->cntM, 0, csz);
    memset(s->cntS, 0, csz);
    memset(s->st, 0, sizeof(s->st));
}

static inline void c_cnt_add(uint16_t *cnt, uint16_t w, int delta) {
    uint32_t leaf = C_W2LEAF[w];
    for (int d = 1; d <= C_DEPTH; d++) {
        int idx = (1 << d) - 1 + (int)(leaf >> (C_DEPTH - d));
        cnt[idx] = (uint16_t)(cnt[idx] + delta);
    }
}

static void c_stream_push(CWorker *wk, uint16_t w, int64_t pos, const int16_t *h_ctx) {
    const CModel *m = wk->m;
    CStream *s = wk->st;
    const int D = m->cfg.D;

    /* Reset fast causal states on <eos> boundary while letting slow doc state decay gently */
    if (w == 0U) {
        memset(s->st[0], 0, (size_t)D * sizeof(int32_t));
        memset(s->st[1], 0, (size_t)D * sizeof(int32_t));
        for (int j = 0; j < D; j++) s->st[2][j] >>= 1;
    } else {
        const int16_t *ew = c_get_E(wk, w);
        static const int sh[C_STATES] = { 1, 2, 4, 6 }; /* tau ~ 2, 4, 16, 64 tokens */
        for (int k = 0; k < C_STATES; k++) {
            int32_t *sk = s->st[k];
            int sk_sh = sh[k];
            for (int j = 0; j < D; j++) sk[j] = sk[j] - (sk[j] >> sk_sh) + ((int32_t)ew[j] << (6 - sk_sh));
        }
    }

    if (w >= C_STOP && w != 1U) { s->p2 = s->p1; s->p1 = w; }

    /* Push into L1-resident contextual attention ring (K = contextual h_lin, V = word E[w]) */
    if (m->cfg.use_attn) {
        const int16_t *ew = c_get_E(wk, w);
        int ah = s->att_head;
        for (int j = 0; j < D; j++) {
            int32_t kv = h_ctx ? (h_ctx[j] >> 4) : (ew[j] >> 4);
            int32_t vv = ew[j] >> 4;
            s->att_K[ah][j] = (int8_t)c_clamp32(kv, -127, 127);
            s->att_V[ah][j] = (int8_t)c_clamp32(vv, -127, 127);
        }
        s->att_head = (ah + 1) & (C_ATT_W - 1);
        if (s->att_len < C_ATT_W) s->att_len++;
    }

    /* Update 3-scale W=4096 exact content cache */
    if (m->cfg.use_cache && w >= C_STOP && w != 1U) {
        if (s->n == s->cap) {
            int old = (s->head - s->n + 2 * s->cap) % s->cap;
            if (s->s_n == s->n) { s->s_n--; c_cnt_add(s->cntS, s->tok[old], -1); }
            if (s->m_n == s->n) { s->m_n--; c_cnt_add(s->cntM, s->tok[old], -1); }
            if (s->l_n == s->n) { s->l_n--; c_cnt_add(s->cntL, s->tok[old], -1); }
            c_cnt_add(s->cntW, s->tok[old], -1);
            s->n--;
        }
        int idx = s->head;
        s->tok[idx] = w; s->pos[idx] = pos;
        s->head = (s->head + 1) % s->cap;
        s->n++; s->l_n++; s->m_n++; s->s_n++;
        c_cnt_add(s->cntW, w, +1);
        c_cnt_add(s->cntL, w, +1);
        c_cnt_add(s->cntM, w, +1);
        c_cnt_add(s->cntS, w, +1);
    }
    if (m->cfg.use_cache) {
        int base_w = m->cfg.W < 512 ? m->cfg.W : 512;
        while (s->n > 0) {
            int old = (s->head - s->n + 2 * s->cap) % s->cap;
            if (pos - s->pos[old] < (int64_t)m->cfg.W) break;
            if (s->s_n == s->n) { s->s_n--; c_cnt_add(s->cntS, s->tok[old], -1); }
            if (s->m_n == s->n) { s->m_n--; c_cnt_add(s->cntM, s->tok[old], -1); }
            if (s->l_n == s->n) { s->l_n--; c_cnt_add(s->cntL, s->tok[old], -1); }
            c_cnt_add(s->cntW, s->tok[old], -1);
            s->n--;
        }
        while (s->l_n > 0) {
            int old = (s->head - s->l_n + 2 * s->cap) % s->cap;
            if (pos - s->pos[old] < (int64_t)base_w) break;
            if (s->s_n == s->l_n) { s->s_n--; c_cnt_add(s->cntS, s->tok[old], -1); }
            if (s->m_n == s->l_n) { s->m_n--; c_cnt_add(s->cntM, s->tok[old], -1); }
            c_cnt_add(s->cntL, s->tok[old], -1);
            s->l_n--;
        }
        while (s->m_n > 0) {
            int old = (s->head - s->m_n + 2 * s->cap) % s->cap;
            if (pos - s->pos[old] < (int64_t)m->cfg.med_win) break;
            if (s->s_n == s->m_n) { s->s_n--; c_cnt_add(s->cntS, s->tok[old], -1); }
            c_cnt_add(s->cntM, s->tok[old], -1);
            s->m_n--;
        }
        while (s->s_n > 0) {
            int old = (s->head - s->s_n + 2 * s->cap) % s->cap;
            if (pos - s->pos[old] < (int64_t)m->cfg.short_win) break;
            c_cnt_add(s->cntS, s->tok[old], -1);
            s->s_n--;
        }
    }
    /* Stationary unsupervised register bucket from frozen SimHash codes (zero training drift!) */
    if (m->cfg.use_regs) {
        if (w >= C_STOP && w != 1U) {
            int half_k = m->cb_K >> 1;
            for (int r = 0; r < 3; r++) {
                int delta = c_pop_and(m->cb_mw, m->codes[w], m->reg_mask[r]) - half_k;
                s->reg_acc[r] = s->reg_acc[r] - (s->reg_acc[r] >> 6) + (delta << 4);
            }
        }
        int r = ((s->reg_acc[0] >= 0) ? 1 : 0) | ((s->reg_acc[1] >= 0) ? 2 : 0) | ((s->reg_acc[2] >= 0) ? 4 : 0);
        s->reg = r & (C_REGS - 1);
    } else {
        s->reg = 0;
    }
}

/* ---------- Forward Pass (0 FP) ---------- */

static void c_forward(CWorker *wk, CFwd *f, const uint16_t *toks, int64_t t, int64_t lo_bound) {
    const CModel *m = wk->m;
    const CCfg *c = &m->cfg;
    const CSharedDense *sd = wk->sd;
    const CStream *s = wk->st;
    const int D = c->D, nb = c->nb;

    /* Stage 1A: Ordered lags (k=0..7) + 4 multi-timescale causal states -> RMSNorm h_raw (RMS=512) */
    int32_t acc[C_MAX_D];
    memset(acc, 0, (size_t)D * sizeof(int32_t));
    for (int k = 0; k < C_LAGS; k++) {
        uint16_t w = (t - k >= lo_bound) ? toks[t - k] : 0U;
        f->lag[k] = w;
        const int16_t *ew = c_get_E(wk, w);
        memcpy(f->e_lag[k], ew, (size_t)D * sizeof(int16_t));
        blk16_matvec_add(sd->M_src[k], f->e_lag[k], acc, nb, k % nb);
    }
    for (int k = 0; k < C_STATES; k++) {
        for (int j = 0; j < D; j++) f->s_cur[k][j] = c_clamp16(s->st[k][j] >> 6, 4096);
        blk16_matvec_add(sd->M_src[C_LAGS + k], f->s_cur[k], acc, nb, (C_LAGS + k) % nb);
    }
    f->norm_raw = c_rmsnorm32(acc, f->h_raw, D);

    /* Stage 1B: Monarch cross-block transpose mixing M_mix + residual -> RMSNorm h_lin (RMS=512) */
    for (int b = 0; b < nb; b++)
        for (int r = 0; r < C_BLK; r++)
            f->h_tr[r * nb + b] = f->h_raw[b * C_BLK + r];
    int32_t mix_tr[C_MAX_D], lin_acc[C_MAX_D];
    memset(mix_tr, 0, (size_t)D * sizeof(int32_t));
    blk16_matvec_add(sd->M_mix, f->h_tr, mix_tr, nb, 0);
    for (int b = 0; b < nb; b++)
        for (int r = 0; r < C_BLK; r++)
            lin_acc[b * C_BLK + r] = (int32_t)f->h_raw[b * C_BLK + r] + mix_tr[r * nb + b];
    f->norm_lin = c_rmsnorm32(lin_acc, f->h_lin, D);

    /* Stage 2: Pure-Integer Multi-Head Contextual Attention over last 64 steps (ALiBi_int + U_EXP2) */
    memcpy(f->h_mid, f->h_lin, (size_t)D * sizeof(int16_t));
    f->norm_mid = 512U;
    f->att_cnt = 0;
    if (c->use_attn && s->att_len > 0) {
        int32_t qa[C_MAX_D];
        memset(qa, 0, (size_t)D * sizeof(int32_t));
        blk16_matvec_add(sd->M_q, f->h_lin, qa, nb, 0);
        for (int j = 0; j < D; j++) f->q_att[j] = c_clamp16(qa[j], 4096);

        int n_att = s->att_len;
        f->att_cnt = n_att;
        int hd = D / C_ATT_H;
        int qk_sh = (hd >= 96) ? 12 : ((hd >= 64) ? 11 : 10);
        int32_t ctx32[C_MAX_D];
        memset(ctx32, 0, (size_t)D * sizeof(int32_t));
        for (int h = 0; h < C_ATT_H; h++) {
            int hoff = h * hd;
            int32_t sc[C_ATT_W];
            int32_t mx = -(1 << 29);
            for (int i = 0; i < n_att; i++) {
                int slot = (s->att_head - 1 - i + C_ATT_W) & (C_ATT_W - 1);
                const int8_t *kk = s->att_K[slot] + hoff;
                int32_t dot = 0;
                for (int j = 0; j < hd; j++) dot += (int32_t)f->q_att[hoff + j] * (int32_t)kk[j];
                int32_t v = (dot >> qk_sh) + (int32_t)sd->rel_bias[h][i];
                sc[i] = v;
                if (v > mx) mx = v;
            }
            int32_t sw = 0;
            for (int i = 0; i < n_att; i++) {
                int32_t diff = mx - sc[i];
                uint16_t wi = (diff >= 255) ? 0U : C_E2[diff];
                f->att_w[h][i] = wi;
                sw += (int32_t)wi;
            }
            if (sw <= 0) sw = 1;
            f->att_sumw[h] = sw;
            for (int i = 0; i < n_att; i++) {
                int32_t wi = (int32_t)f->att_w[h][i];
                if (!wi) continue;
                int slot = (s->att_head - 1 - i + C_ATT_W) & (C_ATT_W - 1);
                const int8_t *vv = s->att_V[slot] + hoff;
                for (int j = 0; j < hd; j++) ctx32[hoff + j] += wi * ((int32_t)vv[j] << 4);
            }
            for (int j = 0; j < hd; j++) f->att_ctx[hoff + j] = c_clamp16(ctx32[hoff + j] / sw, 4096);
        }
        int32_t aout[C_MAX_D];
        for (int j = 0; j < D; j++) aout[j] = (int32_t)f->h_lin[j];
        blk16_matvec_add(sd->M_o, f->att_ctx, aout, nb, 0);
        for (int j = 0; j < D; j++) f->h_mid[j] = c_clamp16(aout[j], 4096);
    }

    /* Stage 3A: Shared L1-Resident Pre-Norm Core Residual ReLU MLP (D -> d_core -> D, 100% dense mixing!) */
    memcpy(f->h_core, f->h_mid, (size_t)D * sizeof(int16_t));
    if (c->d_core > 0) {
        int dc = c->d_core;
        int32_t cacc[C_MAX_D];
        memset(cacc, 0, (size_t)D * sizeof(int32_t));
        for (int r = 0; r < dc; r++) {
            const int16_t *ar = sd->core_A + (size_t)r * (size_t)D;
            int32_t sa = (int32_t)sd->core_bias[r] << 10;
            for (int j = 0; j < D; j++) sa += (int32_t)ar[j] * (int32_t)f->h_mid[j];
            int16_t zv = (sa > 0) ? c_clamp16(sa >> 10, 4096) : 0;
            f->core_z[r] = zv;
            if (zv) {
                const int16_t *cr = sd->core_C + (size_t)r * (size_t)D;
                for (int j = 0; j < D; j++) cacc[j] += ((int32_t)zv * (int32_t)cr[j]) >> 5;
            }
        }
        for (int j = 0; j < D; j++) f->h_core[j] = c_clamp16((int32_t)f->h_mid[j] + (cacc[j] >> 7), 4096);
    }

    /* Stage 3B: Sparse Non-Linear Compositional Experts (K_act=3: lag0, lag1, bigram(lag1,lag0)) */
    memcpy(f->h_out, f->h_core, (size_t)D * sizeof(int16_t));
    f->e_idx[0] = (int)m->route[f->lag[0]] % c->n_exp;
    f->e_idx[1] = (int)m->route[f->lag[1]] % c->n_exp;
    if (f->e_idx[1] == f->e_idx[0]) f->e_idx[1] = (f->e_idx[1] + 1) % c->n_exp;
    f->e_idx[2] = (int)(c_mix64(((uint64_t)m->route[f->lag[1]] << 16) ^ (uint64_t)m->route[f->lag[0]]) % (uint64_t)c->n_exp);
    while (f->e_idx[2] == f->e_idx[0] || f->e_idx[2] == f->e_idx[1]) f->e_idx[2] = (f->e_idx[2] + 1) % c->n_exp;

    if (c->moe_mode == 2) {
        int32_t hout[C_MAX_D];
        for (int j = 0; j < D; j++) hout[j] = (int32_t)f->h_core[j];
        int dff = c->d_ff;
        for (int ei = 0; ei < C_KACT; ei++) {
            int e = f->e_idx[ei];
            size_t base = (size_t)e * (size_t)dff * (size_t)D;
            const int16_t *A = m->exp_A + base;
            const int16_t *B = m->exp_B + base;
            const int16_t *C = m->exp_C + base;
            for (int r = 0; r < dff; r++) {
                const int16_t *ar = A + (size_t)r * (size_t)D;
                const int16_t *br = B + (size_t)r * (size_t)D;
                int32_t sa = 0, sb = 0;
                for (int j = 0; j < D; j++) {
                    int32_t hj = (int32_t)f->h_mid[j];
                    sa += (int32_t)ar[j] * hj;
                    sb += (int32_t)br[j] * hj;
                }
                int16_t av = c_clamp16(sa >> 10, 4096);
                int16_t bv = c_clamp16(sb >> 10, 4096);
                f->moe_a[ei][r] = av;
                f->moe_b[ei][r] = bv;
                int16_t zv = (av > 0) ? c_clamp16(((int32_t)av * (int32_t)bv) >> 9, 4096) : 0;
                f->moe_z[ei][r] = zv;
                if (zv) {
                    const int16_t *cr = C + (size_t)r * (size_t)D;
                    for (int j = 0; j < D; j++) hout[j] += ((int32_t)zv * (int32_t)cr[j]) >> 11;
                }
            }
        }
        for (int j = 0; j < D; j++) f->h_out[j] = c_clamp16(hout[j], 4096);
    } else if (c->moe_mode == 1) {
        int32_t hout[C_MAX_D];
        for (int j = 0; j < D; j++) hout[j] = (int32_t)f->h_core[j];
        for (int ei = 0; ei < C_KACT; ei++) {
            int e = f->e_idx[ei];
            size_t g0 = (size_t)e * C_TM_C;
            for (int cc = 0; cc < C_TM_C; cc++) {
                const CTMClause *cl = &m->tm_cl[g0 + (size_t)cc];
                uint8_t ip = __atomic_load_n(&cl->inc_pos, __ATOMIC_ACQUIRE);
                uint8_t in = __atomic_load_n(&cl->inc_neg, __ATOMIC_ACQUIRE);
                int fire = (cc == 0);
                if (!fire && (ip | in)) {
                    uint8_t xm = 0;
                    for (int l = 0; l < C_TM_LITS; l++)
                        if (f->h_core[cl->lit[l]] >= 0) xm |= (uint8_t)(1U << l);
                    fire = ((xm & ip) == ip) && (((uint8_t)(~xm) & in) == in);
                }
                f->tm_fire[ei][cc] = (uint8_t)fire;
                if (fire) {
                    const int16_t *cw = m->tm_W + (g0 + (size_t)cc) * (size_t)D;
                    for (int j = 0; j < D; j++) hout[j] += cw[j] >> 2;
                }
            }
        }
        for (int j = 0; j < D; j++) f->h_out[j] = c_clamp16(hout[j], 4096);
    }

    /* Stage 4: Residual 4-gram + 5 skip-bigram keys (exact 9-slot PAQ context) */
    f->nng = 0;
    memset(f->ngk, 0, sizeof(f->ngk));
    if (c->use_nc) {
        uint64_t h = 0x4E4752414DULL;
        for (int k = 0; k < 4; k++) {
            if (t - k < lo_bound) break;
            h = c_mix64(h ^ ((uint64_t)f->lag[k] << 8) ^ (uint64_t)(k + 1));
            f->ngk[k] = h; f->nng = k + 1;
        }
        if (t - 1 >= lo_bound) f->ngk[4] = c_mix64(0x534B4950ULL ^ ((uint64_t)f->lag[1] << 8));
        if (t - 2 >= lo_bound) f->ngk[5] = c_mix64(0x6A415031ULL ^ ((uint64_t)f->lag[2] << 16) ^ (uint64_t)f->lag[0]);
        uint16_t pc = (s->p1 == f->lag[0]) ? s->p2 : s->p1;
        if (pc && pc != f->lag[0] && pc != f->lag[1] && pc != f->lag[2])
            f->ngk[6] = c_mix64(0xC07E51ULL ^ ((uint64_t)pc << 16) ^ (uint64_t)f->lag[0]);
        if (t - 2 >= lo_bound) f->ngk[7] = c_mix64(0x534B4952ULL ^ ((uint64_t)f->lag[2] << 8));
        if (t - 3 >= lo_bound) f->ngk[8] = c_mix64(0x6A415033ULL ^ ((uint64_t)f->lag[3] << 16) ^ (uint64_t)f->lag[0]);
    }
}

static inline int c_nc_gather(const CModel *m, const CFwd *f, int n, int n0[C_NG_SLOTS], int n1[C_NG_SLOTS]) {
    int hi = 0;
    for (int k = 0; k < C_NG_SLOTS; k++) {
        n0[k] = 0; n1[k] = 0;
        if (!f->ngk[k]) continue;
        uint16_t cell = (k >= 5 && m->NC_SKIP)
            ? __atomic_load_n(&m->NC_SKIP[c_ncskip_idx(m, f->ngk[k], n)], __ATOMIC_RELAXED)
            : __atomic_load_n(&m->NC[c_nc_idx(m, f->ngk[k], n)], __ATOMIC_RELAXED);
        if ((cell >> 10) == (uint16_t)(f->ngk[k] >> 58)) { n0[k] = (cell >> 5) & 31; n1[k] = cell & 31; }
        if (k < 4 && n0[k] + n1[k] > 0) hi = k + 1;
    }
    return hi;
}

static inline void c_prefetch_node(const CModel *m, const CFwd *f, int n) {
    if (n >= C_HOT_ROWS) __builtin_prefetch(m->U + (size_t)n * (size_t)m->cfg.D, 0, 0);
    if (m->NC && f->nng) {
        for (int k = 0; k < C_NG_SLOTS; k++) {
            if (!f->ngk[k]) continue;
            if (k >= 5 && m->NC_SKIP) __builtin_prefetch(&m->NC_SKIP[c_ncskip_idx(m, f->ngk[k], n)], 0, 0);
            else __builtin_prefetch(&m->NC[c_nc_idx(m, f->ngk[k], n)], 0, 0);
        }
    }
}

static inline int32_t c_node_logit(const CWorker *wk, const CFwd *f, int d, uint32_t prefix, int32_t *out_sem_logit) {
    const CModel *m = wk->m;
    const CSharedDense *sd = wk->sd;
    const CStream *s = wk->st;
    const int D = m->cfg.D;
    int n = (1 << d) - 1 + (int)prefix;

    /* Shared factorized int16 semantic tree dot product (RMS(h_out)=512 -> dot >> 9 = PyTorch nn.Linear gain parity!) */
    const int16_t *un = c_get_U(wk, n);
    int64_t dot = 0;
    for (int j = 0; j < D; j++) dot += (int64_t)f->h_out[j] * (int64_t)un[j];
    int32_t fine = (int32_t)(dot >> 9);
    fine += (int32_t)sd->bias_base[n] + (m->cfg.use_regs ? (int32_t)sd->bias_reg[s->reg][n] : 0);
    if (out_sem_logit) *out_sem_logit = fine >> C_FRAC;

    if (m->NC && f->nng) {
        int n0[C_NG_SLOTS], n1[C_NG_SLOTS];
        int hi = c_nc_gather(m, f, n, n0, n1);
        for (int k = 0; k < C_NG_SLOTS; k++) {
            if (!f->ngk[k]) continue;
            int cf = c_qlog(n0[k] + n1[k]);
            fine += (int32_t)sd->NFb[hi][k][d][cf] + (((int32_t)sd->NFw[hi][k][d][cf] * C_CLO[n0[k]][n1[k]]) >> 6);
        }
    }
    if (m->cfg.use_cache) {
        int ch = (1 << (d + 1)) - 1 + 2 * (int)prefix;
        int a0 = c_qlog(s->cntL[ch]), a1 = c_qlog(s->cntL[ch + 1]);
        int b0 = c_qlog(s->cntM[ch]), b1 = c_qlog(s->cntM[ch + 1]);
        int c0 = c_qlog(s->cntS[ch]), c1 = c_qlog(s->cntS[ch + 1]);
        int32_t cwL = (int32_t)sd->CW[0][d][a0][a1];
        if (m->cfg.W > 512 && d >= 6) {
            int u0 = (a0 == 0 && s->cntW[ch] > 0) ? 1 : a0;
            int u1 = (a1 == 0 && s->cntW[ch + 1] > 0) ? 1 : a1;
            if (u0 != a0 || u1 != a1) {
                int32_t cwU = (int32_t)sd->CW[0][d][u0][u1];
                cwL += (d >= 10) ? (((cwU - cwL) * 3) >> 2) : ((cwU - cwL) >> 1);
            }
        }
        fine += cwL + (int32_t)sd->CW[1][d][b0][b1] + (int32_t)sd->CW[2][d][c0][c1];
    }
    return fine >> C_FRAC;
}

static uint32_t c_score(const CWorker *wk, const CFwd *f, uint16_t target,
                        int32_t err[C_MAX_DEPTH], int32_t err_sem[C_MAX_DEPTH]) {
    const CModel *m = wk->m;
    uint32_t leaf = C_W2LEAF[target];
    int pnodes[C_MAX_DEPTH] = { 0 };
    for (int d = 0; d < C_DEPTH; d++) pnodes[d] = c_node(d, leaf);
    if (C_DEPTH > 0) c_prefetch_node(m, f, pnodes[0]);
    if (C_DEPTH > 1) c_prefetch_node(m, f, pnodes[1]);
    uint32_t bits = 0;
    for (int d = 0; d < C_DEPTH; d++) {
        if (d + 2 < C_DEPTH) c_prefetch_node(m, f, pnodes[d + 2]);
        uint32_t prefix = leaf >> (C_DEPTH - d);
        int32_t sem_logit = 0;
        int q = c_sig(c_node_logit(wk, f, d, prefix, err_sem ? &sem_logit : NULL));
        int y = c_bit(d, leaf);
        int pq = y ? q : 4096 - q;
        bits += C_CE[pq];
        if (err) err[d] = y ? (4096 - q) : -q;
        if (err_sem) {
            int qs = c_sig(sem_logit);
            err_sem[d] = y ? (4096 - qs) : -qs;
        }
    }
    return bits;
}

/* ---------- Pure-Integer Local Learning (0-FP Row-Wise AdaGrad + Consolidation) ---------- */

static inline uint32_t c_rand12(CWorker *wk) { return (uint32_t)(xorshift64star(&wk->rng) >> 52); }

static inline int c_sr(CWorker *wk, int32_t e, int mult) {
    int64_t x = (int64_t)e * mult * wk->lr16;
    int neg = x < 0;
    uint64_t a = (uint64_t)(neg ? -x : x) >> 4;
    int q = (int)(a >> 12);
    if (c_rand12(wk) < (uint32_t)(a & 4095U)) q++;
    return neg ? -q : q;
}

/* 0-FP Row-Wise Integer RMSProp effective step size (Q12 eta; never freezes root nodes across 100M tok!) */
static inline int32_t c_rms_step(uint32_t *g2_ema, int base_lr, int lr16, int32_t g_mag) {
    uint32_t add = (uint32_t)(((int64_t)g_mag * (int64_t)g_mag) >> 8);
    if (add == 0U) add = 1U;
    uint32_t v = *g2_ema;
    v = v - (v >> 9) + add;
    if (v > 0x3FFFFFFFU) v = 0x3FFFFFFFU;
    *g2_ema = v;
    uint32_t denom = (uint32_t)c_isqrt((uint64_t)v + 4096ULL);
    if (denom < 64U) denom = 64U;
    int32_t step = (int32_t)(((int64_t)base_lr * (int64_t)lr16 * 64LL) / (int64_t)denom);
    return step < 1 ? 1 : step;
}

static inline void c_nc_update_cell(CWorker *wk, uint16_t *tbl, uint32_t ci, uint16_t chk, int y) {
    int cons = wk->m->cfg.consolidate;
    if (!wk->mt) {
        uint16_t cell = tbl[ci];
        int n0 = 0, n1 = 0;
        if ((cell >> 10) != chk) {
            int r0 = (cell >> 5) & 31, r1 = cell & 31;
            int tot = r0 + r1, diff = r1 > r0 ? r1 - r0 : r0 - r1;
            if (cons) { if (tot >= 3 || (tot == 2 && diff == 2)) return; }
            else if (tot > 1) {
                if ((c_rand12(wk) & 3U) == 0U)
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
    uint16_t old = __atomic_load_n(&tbl[ci], __ATOMIC_RELAXED);
    for (int tries = 0; tries < 4; tries++) {
        int n0 = 0, n1 = 0;
        uint16_t nw;
        if ((old >> 10) != chk) {
            int r0 = (old >> 5) & 31, r1 = old & 31;
            int tot = r0 + r1, diff = r1 > r0 ? r1 - r0 : r0 - r1;
            if (cons) { if (tot >= 3 || (tot == 2 && diff == 2)) return; }
            else if (tot > 1) {
                if ((c_rand12(wk) & 3U) == 0U) {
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

static inline int c_cons_skip16(CWorker *wk, uint16_t *upd, uint16_t thresh) {
    if (!wk->m->cfg.consolidate) return 0;
    if (*upd >= thresh && (xorshift64star(&wk->rng) & 31ULL) != 0ULL) return 1;
    if (*upd < 65535U) (*upd)++;
    return 0;
}

static void c_flush_mb(CWorker *wk) {
    if (!wk->ga || wk->ga->mb_cnt <= 0) return;
    const CCfg *c = &wk->m->cfg;
    CSharedDense *sd = wk->sd;
    CGradAcc *ga = wk->ga;
    const int D = c->D, nb = c->nb, mb = ga->mb_cnt;
    size_t n_blk = (size_t)nb * C_BLK * C_BLK;
    int damp = (c->consolidate && sd->core_upd >= 1500000U) ? 3 : 0;
    sd->core_upd += (uint32_t)mb;

    int32_t lr_p = (c->lr_proj * wk->lr16) >> (4 + damp);
    int32_t lr_a = (c->lr_attn * wk->lr16) >> (4 + damp);
    int32_t lr_u = (c->lr_u * wk->lr16) >> 4;
    int32_t lr_e = (c->lr_e * wk->lr16) >> 4;
    if (lr_p < 1) lr_p = 1;
    if (lr_a < 1) lr_a = 1;
    if (lr_u < 1) lr_u = 1;
    if (lr_e < 1) lr_e = 1;

    for (int s = 0; s < C_NSRC; s++) {
        size_t off = (size_t)s * n_blk;
        c_adamw_flush(sd->M_src[s], ga->gM_src + off, ga->mM_src + off, ga->vM_src + off, n_blk, mb, lr_p, 14, 4096, &wk->rng);
    }
    c_adamw_flush(sd->M_mix, ga->gM_mix, ga->mM_mix, ga->vM_mix, n_blk, mb, lr_p, 14, 4096, &wk->rng);
    if (c->use_attn) {
        c_adamw_flush(sd->M_o, ga->gM_o, ga->mM_o, ga->vM_o, n_blk, mb, lr_a, 14, 4096, &wk->rng);
        c_adamw_flush(sd->M_q, ga->gM_q, ga->mM_q, ga->vM_q, n_blk, mb, lr_a, 14, 4096, &wk->rng);
    }
    if (c->d_core > 0) {
        size_t csz = (size_t)c->d_core * (size_t)D;
        c_adamw_flush(sd->core_A, ga->gCore_A, ga->mCore_A, ga->vCore_A, csz, mb, lr_p, 14, 4096, &wk->rng);
        c_adamw_flush(sd->core_bias, ga->gCore_b, ga->mCore_b, ga->vCore_b, (size_t)c->d_core, mb, lr_p, 0, 2048, &wk->rng);
        c_adamw_flush(sd->core_C, ga->gCore_C, ga->mCore_C, ga->vCore_C, csz, mb, lr_p, 14, 4096, &wk->rng);
    }
    for (int r = 0; r < C_HOT_ROWS; r++) {
        if (ga->e_hot_hit[r]) {
            int32_t lre = (c->consolidate && sd->E_hot_upd[r] >= (uint32_t)c->cons_row_upd) ? (lr_e >> 3) : lr_e;
            if (lre < 1) lre = 1;
            size_t off = (size_t)r * (size_t)D;
            c_adamw_flush(sd->E_hot[r], ga->gE_hot + off, ga->mE_hot + off, ga->vE_hot + off, (size_t)D, mb, lre, 14, 4096, &wk->rng);
            ga->e_hot_hit[r] = 0;
        }
        if (ga->u_hot_hit[r]) {
            int32_t lru = (c->consolidate && sd->U_hot_upd[r] >= (uint32_t)c->cons_row_upd) ? (lr_u >> 3) : lr_u;
            if (lru < 1) lru = 1;
            size_t off = (size_t)r * (size_t)D;
            c_adamw_flush(sd->U_hot[r], ga->gU_hot + off, ga->mU_hot + off, ga->vU_hot + off, (size_t)D, mb, lru, 14, 8192, &wk->rng);
            ga->u_hot_hit[r] = 0;
        }
    }
    ga->mb_cnt = 0;
}

static void c_learn(CWorker *wk, const CFwd *f, uint16_t target,
                    const int32_t err[C_MAX_DEPTH], const int32_t err_sem[C_MAX_DEPTH]) {
    CModel *m = wk->m;
    const CCfg *c = &m->cfg;
    CSharedDense *sd = wk->sd;
    const CStream *s = wk->st;
    CGradAcc *ga = wk->ga;
    const int D = c->D, nb = c->nb;
    size_t n_blk = (size_t)nb * C_BLK * C_BLK;
    uint32_t leaf = C_W2LEAF[target];
    uint32_t dith = (uint32_t)xorshift64star(&wk->rng);
    int32_t lr_u_cold = (c->lr_u * wk->lr16) >> 4;
    int32_t lr_e_cold = (c->lr_e * wk->lr16) >> 4;
    if (lr_u_cold < 1) lr_u_cold = 1;
    if (lr_e_cold < 1) lr_e_cold = 1;

    /* 1. Decoupled Residual Boosting: Semantic Core+U+E trains on pure err_sem (0 NC gradient stealing!);
       NC & 3-scale Cache combiners train strictly on the joint residual err_full! */
    int32_t g_h[C_MAX_D];
    memset(g_h, 0, (size_t)D * sizeof(int32_t));

    for (int d = 0; d < C_DEPTH; d++) {
        int n = c_node(d, leaf);
        int32_t e_sem = err_sem[d];
        int32_t e_full = err[d];

        /* Update U[n] and accumulate g_h on pure semantic error e_sem */
        if (n < C_HOT_ROWS) {
            const int16_t *un = sd->U_hot[n];
            int32_t *gu = ga->gU_hot + (size_t)n * (size_t)D;
            for (int j = 0; j < D; j++) {
                g_h[j] += (e_sem * (int32_t)un[j]) >> 9;
                gu[j] += (e_sem * (int32_t)f->h_out[j]) >> 10;
            }
            ga->u_hot_hit[n] = 1;
            sd->U_hot_upd[n]++;
        } else {
            int lk = n & (C_ROW_LOCKS - 1);
            if (wk->mt) c_spin_lock(&m->u_locks[lk]);
            size_t off = (size_t)n * (size_t)D;
            int16_t *un = m->U + off;
            for (int j = 0; j < D; j++) g_h[j] += (e_sem * (int32_t)un[j]) >> 9;
            int skip = (c->consolidate && m->U_upd[n] >= (uint32_t)c->cons_row_upd &&
                        (xorshift64star(&wk->rng) & 15ULL) != 0ULL);
            if (!skip) {
                m->U_upd[n]++;
                int32_t *um = m->U_m + off;
                uint32_t *uv = m->U_v + off;
                for (int j = 0; j < D; j++) {
                    int32_t g = (e_sem * (int32_t)f->h_out[j]) >> 10;
                    c_adamw_elem(&un[j], &um[j], &uv[j], g, lr_u_cold, 14, 8192, &dith);
                }
            }
            if (wk->mt) c_spin_unlock(&m->u_locks[lk]);
        }

        if (!c_cons_skip16(wk, &sd->bias_base_upd[n], 128U))
            sd->bias_base[n] = (int16_t)c_clamp32(sd->bias_base[n] + c_sr(wk, e_sem, c->bstep), -C_FMAX, C_FMAX);
        if (c->use_regs && !c_cons_skip16(wk, &sd->bias_reg_upd[s->reg][n], 2048U))
            sd->bias_reg[s->reg][n] = (int16_t)c_clamp32(sd->bias_reg[s->reg][n] + c_sr(wk, e_sem, c->bstep / 2), -C_FMAX, C_FMAX);

        if (m->NC && f->nng) {
            int y = c_bit(d, leaf);
            int g0[C_NG_SLOTS], g1[C_NG_SLOTS];
            int hi = c_nc_gather(m, f, n, g0, g1);
            for (int k = 0; k < C_NG_SLOTS; k++) {
                if (!f->ngk[k]) continue;
                int n0 = g0[k], n1 = g1[k], cf = c_qlog(n0 + n1);
                if (!c_cons_skip16(wk, &sd->NF_upd[hi][k][d][cf], 256U)) {
                    sd->NFb[hi][k][d][cf] = (int16_t)c_clamp32(sd->NFb[hi][k][d][cf] + c_sr(wk, e_full, c->nfstep), -C_FMAX, C_FMAX);
                    sd->NFw[hi][k][d][cf] = (int16_t)c_clamp32(sd->NFw[hi][k][d][cf] + c_sr(wk, (int32_t)(((int64_t)e_full * C_CLO[n0][n1]) >> 6), c->nfstep), -32000, 32000);
                }
                uint16_t *tbl = (k >= 5 && m->NC_SKIP) ? m->NC_SKIP : m->NC;
                uint32_t ci = (k >= 5 && m->NC_SKIP) ? c_ncskip_idx(m, f->ngk[k], n) : c_nc_idx(m, f->ngk[k], n);
                c_nc_update_cell(wk, tbl, ci, (uint16_t)(f->ngk[k] >> 58), y);
            }
        }
        if (c->use_cache) {
            int ch = (1 << (d + 1)) - 1 + 2 * (int)(leaf >> (C_DEPTH - d));
            int a0 = c_qlog(s->cntL[ch]), a1 = c_qlog(s->cntL[ch + 1]);
            int b0 = c_qlog(s->cntM[ch]), b1 = c_qlog(s->cntM[ch + 1]);
            int c0 = c_qlog(s->cntS[ch]), c1 = c_qlog(s->cntS[ch + 1]);
            if (!c_cons_skip16(wk, &sd->CW_upd[0][d][a0][a1], 256U))
                sd->CW[0][d][a0][a1] = (int16_t)c_clamp32(sd->CW[0][d][a0][a1] + c_sr(wk, e_full, c->gstep), -C_FMAX, C_FMAX);
            if (!c_cons_skip16(wk, &sd->CW_upd[1][d][b0][b1], 256U))
                sd->CW[1][d][b0][b1] = (int16_t)c_clamp32(sd->CW[1][d][b0][b1] + c_sr(wk, e_full, c->gstep), -C_FMAX, C_FMAX);
            if (!c_cons_skip16(wk, &sd->CW_upd[2][d][c0][c1], 256U))
                sd->CW[2][d][c0][c1] = (int16_t)c_clamp32(sd->CW[2][d][c0][c1] + c_sr(wk, e_full, c->gstep), -C_FMAX, C_FMAX);
        }
    }

    for (int j = 0; j < D; j++) g_h[j] = c_clamp32(g_h[j], -16384, 16384);

    /* 2. Stage 3B Sparse MoE Expert Update (parallel residual on uncrushed Pre-Norm stream!) */
    int32_t g_mid[C_MAX_D];
    memcpy(g_mid, g_h, (size_t)D * sizeof(int32_t));

    if (c->moe_mode == 2) {
        int dff = c->d_ff;
        for (int ei = 0; ei < C_KACT; ei++) {
            int e = f->e_idx[ei];
            if (wk->mt) c_spin_lock(&m->exp_locks[e]);
            int skip = (c->consolidate && m->exp_upd[e] >= (uint32_t)c->cons_exp_upd &&
                        (xorshift64star(&wk->rng) & 31ULL) != 0ULL);
            size_t base = (size_t)e * (size_t)dff * (size_t)D;
            int16_t *A = m->exp_A + base;
            int16_t *B = m->exp_B + base;
            int16_t *C = m->exp_C + base;
            int32_t stp = 0;
            if (!skip) {
                m->exp_upd[e]++;
                stp = c_rms_step(&m->exp_g2[e], c->lr_moe, wk->lr16, 1024);
            }
            int64_t wd = (int64_t)(stp >> 7);
            for (int r = 0; r < dff; r++) {
                int16_t av = f->moe_a[ei][r];
                if (av <= 0) continue;
                int16_t bv = f->moe_b[ei][r];
                int16_t zv = f->moe_z[ei][r];
                int16_t *cr = C + (size_t)r * (size_t)D;
                int32_t gz_acc = 0;
                for (int j = 0; j < D; j++) gz_acc += (g_h[j] * (int32_t)cr[j]) >> 5;
                int32_t gz = c_clamp32(gz_acc >> 6, -8192, 8192);
                if (!skip && zv) {
                    int64_t sc_c = ((int64_t)stp * (int64_t)zv) >> 11;
                    for (int j = 0; j < D; j++) {
                        dith += 0x9E3779B9U;
                        int32_t dc = (int32_t)((sc_c * (int64_t)g_h[j] - (int64_t)cr[j] * wd + (int64_t)(dith >> 16)) >> 16);
                        if (dc) cr[j] = c_clamp16((int32_t)cr[j] + dc, 4096);
                    }
                }
                int32_t ga_v = c_clamp32((gz * (int32_t)bv) >> 9, -4096, 4096);
                int32_t gb_v = c_clamp32((gz * (int32_t)av) >> 9, -4096, 4096);
                int16_t *ar = A + (size_t)r * (size_t)D;
                int16_t *br = B + (size_t)r * (size_t)D;
                for (int j = 0; j < D; j++) {
                    g_mid[j] += ((ga_v * (int32_t)ar[j]) + (gb_v * (int32_t)br[j])) >> 10;
                }
                if (!skip) {
                    int64_t sa = ((int64_t)ga_v * (int64_t)stp) >> 10;
                    int64_t sb = ((int64_t)gb_v * (int64_t)stp) >> 10;
                    if (sa || sb) {
                        for (int j = 0; j < D; j++) {
                            int64_t hj = (int64_t)f->h_mid[j];
                            if (sa) {
                                dith += 0x9E3779B9U;
                                int32_t da = (int32_t)((sa * hj - (int64_t)ar[j] * wd + (int64_t)(dith >> 16)) >> 16);
                                if (da) ar[j] = c_clamp16((int32_t)ar[j] + da, 4096);
                            }
                            if (sb) {
                                dith += 0x9E3779B9U;
                                int32_t db = (int32_t)((sb * hj - (int64_t)br[j] * wd + (int64_t)(dith >> 16)) >> 16);
                                if (db) br[j] = c_clamp16((int32_t)br[j] + db, 4096);
                            }
                        }
                    }
                }
            }
            if (wk->mt) c_spin_unlock(&m->exp_locks[e]);
        }
    } else if (c->moe_mode == 1) {
        /* Pure-Tsetlin Semantic MoE (0 backprop: TA clauses over sign(h_core) + local vector update) */
        for (int ei = 0; ei < C_KACT; ei++) {
            int e = f->e_idx[ei];
            if (wk->mt) c_spin_lock(&m->exp_locks[e]);
            size_t g0 = (size_t)e * C_TM_C;
            int skip = (c->consolidate && m->exp_upd[e] >= (uint32_t)c->cons_exp_upd &&
                        (xorshift64star(&wk->rng) & 31ULL) != 0ULL);
            if (!skip) m->exp_upd[e]++;
            int32_t stp = skip ? 0 : c_rms_step(&m->exp_g2[e], c->lr_moe, wk->lr16, 1024);
            int64_t wd = (int64_t)(stp >> 7);
            for (int cc = 0; cc < C_TM_C; cc++) {
                CTMClause *cl = &m->tm_cl[g0 + (size_t)cc];
                int16_t *cw = m->tm_W + (g0 + (size_t)cc) * (size_t)D;
                int fired = f->tm_fire[ei][cc];
                int32_t help = 0;
                for (int j = 0; j < D; j++) help += (g_h[j] * (int32_t)cw[j]) >> 12;
                if (fired && !skip && stp) {
                    for (int j = 0; j < D; j++) {
                        dith += 0x9E3779B9U;
                        int32_t dw = (int32_t)(((int64_t)g_h[j] * (int64_t)stp - (int64_t)cw[j] * wd + (int64_t)(dith >> 16)) >> 16);
                        if (dw) cw[j] = c_clamp16((int32_t)cw[j] + dw, 4096);
                    }
                }
                if (cc == 0 || skip) continue;
                int32_t ah = help < 0 ? -help : help;
                if (ah > 4095) ah = 4095;
                if (c_rand12(wk) >= (uint32_t)ah) continue;
                int n_inc = __builtin_popcount((unsigned)cl->inc_pos) + __builtin_popcount((unsigned)cl->inc_neg);
                if (fired && help > 0) {
                    for (int l = 0; l < C_TM_LITS; l++) {
                        int b = f->h_core[cl->lit[l]] >= 0;
                        if (b) {
                            if (cl->ta_pos[l] >= 0) { if (cl->ta_pos[l] < C_TM_TA_MAX) cl->ta_pos[l]++; }
                            else if (n_inc < 4 && (xorshift64star(&wk->rng) & 7ULL) == 0ULL) { cl->ta_pos[l]++; if (cl->ta_pos[l] >= 0) n_inc++; }
                            if (cl->ta_neg[l] > C_TM_TA_MIN && (xorshift64star(&wk->rng) & 7ULL) == 0ULL) cl->ta_neg[l]--;
                        } else {
                            if (cl->ta_neg[l] >= 0) { if (cl->ta_neg[l] < C_TM_TA_MAX) cl->ta_neg[l]++; }
                            else if (n_inc < 4 && (xorshift64star(&wk->rng) & 7ULL) == 0ULL) { cl->ta_neg[l]++; if (cl->ta_neg[l] >= 0) n_inc++; }
                            if (cl->ta_pos[l] > C_TM_TA_MIN && (xorshift64star(&wk->rng) & 7ULL) == 0ULL) cl->ta_pos[l]--;
                        }
                    }
                } else if (fired && help < 0 && n_inc < 4) {
                    int l = (int)(xorshift64star(&wk->rng) & (C_TM_LITS - 1));
                    int b = f->h_core[cl->lit[l]] >= 0;
                    if (!b && cl->ta_pos[l] < 0) cl->ta_pos[l] = (int8_t)c_clamp32(cl->ta_pos[l] + 2, C_TM_TA_MIN, C_TM_TA_MAX);
                    else if (b && cl->ta_neg[l] < 0) cl->ta_neg[l] = (int8_t)c_clamp32(cl->ta_neg[l] + 2, C_TM_TA_MIN, C_TM_TA_MAX);
                } else if (!fired && help > 0 && n_inc > 1) {
                    int l = (int)(xorshift64star(&wk->rng) & (C_TM_LITS - 1));
                    int b = f->h_core[cl->lit[l]] >= 0;
                    if (!b && cl->ta_pos[l] >= 0) cl->ta_pos[l] = (int8_t)c_clamp32(cl->ta_pos[l] - 2, C_TM_TA_MIN, C_TM_TA_MAX);
                    else if (b && cl->ta_neg[l] >= 0) cl->ta_neg[l] = (int8_t)c_clamp32(cl->ta_neg[l] - 2, C_TM_TA_MIN, C_TM_TA_MAX);
                }
                uint8_t ip = 0, in = 0;
                for (int l = 0; l < C_TM_LITS; l++) {
                    if (cl->ta_pos[l] >= 0) ip |= (uint8_t)(1U << l);
                    if (cl->ta_neg[l] >= 0) in |= (uint8_t)(1U << l);
                }
                __atomic_store_n(&cl->inc_pos, ip, __ATOMIC_RELEASE);
                __atomic_store_n(&cl->inc_neg, in, __ATOMIC_RELEASE);
            }
            if (wk->mt) c_spin_unlock(&m->exp_locks[e]);
        }
    }

    /* 3A. Shared Pre-Norm Core Residual ReLU MLP Backward (directly cross-entropy regulated!) */
    if (c->d_core > 0) {
        int dc = c->d_core;
        int32_t g_mid_add[C_MAX_D];
        memset(g_mid_add, 0, (size_t)D * sizeof(int32_t));
        for (int r = 0; r < dc; r++) {
            int16_t zv = f->core_z[r];
            if (zv <= 0) continue;
            size_t roff = (size_t)r * (size_t)D;
            const int16_t *cr = sd->core_C + roff;
            int32_t *gcr = ga->gCore_C + roff;
            int32_t gz_acc = 0;
            for (int j = 0; j < D; j++) {
                gz_acc += (g_h[j] * (int32_t)cr[j]) >> 5;
                gcr[j] += (g_h[j] * (int32_t)zv) >> 11;
            }
            int32_t gz = c_clamp32(gz_acc >> 7, -4096, 4096);
            ga->gCore_b[r] += gz;
            const int16_t *ar = sd->core_A + roff;
            int32_t *gar = ga->gCore_A + roff;
            for (int j = 0; j < D; j++) {
                g_mid_add[j] += (gz * (int32_t)ar[j]) >> 5;
                gar[j] += (gz * (int32_t)f->h_mid[j]) >> 10;
            }
        }
        for (int j = 0; j < D; j++) g_mid[j] = c_clamp32(g_mid[j] + (g_mid_add[j] >> 5), -16384, 16384);
    } else {
        for (int j = 0; j < D; j++) g_mid[j] = c_clamp32(g_mid[j], -16384, 16384);
    }

    /* 3B. Pure-Integer Multi-Head Attention Online Update (ZERO BPTT, Pre-Norm residual!) */
    int32_t g_lin_n[C_MAX_D];
    memcpy(g_lin_n, g_mid, (size_t)D * sizeof(int32_t));
    if (c->use_attn && f->att_cnt > 0) {
        int32_t g_ctx[C_MAX_D];
        memset(g_ctx, 0, (size_t)D * sizeof(int32_t));
        blk16_grad_acc(sd->M_o, ga->gM_o, f->att_ctx, g_mid, g_ctx, nb, 0);
        int hd = D / C_ATT_H;
        int qk_gsh = (hd >= 96) ? 8 : ((hd >= 64) ? 7 : 6);
        int n_att = f->att_cnt;
        int32_t g_q[C_MAX_D];
        memset(g_q, 0, (size_t)D * sizeof(int32_t));
        int32_t rb_stp = (c->lr_attn * wk->lr16) >> 6;
        for (int h = 0; h < C_ATT_H; h++) {
            int hoff = h * hd;
            int32_t sw = f->att_sumw[h];
            for (int i = 0; i < n_att; i++) {
                int32_t wi = (int32_t)f->att_w[h][i];
                if (!wi) continue;
                int slot = (s->att_head - 1 - i + C_ATT_W) & (C_ATT_W - 1);
                const int8_t *vv = s->att_V[slot] + hoff;
                const int8_t *kk = s->att_K[slot] + hoff;
                int32_t dv = 0;
                for (int j = 0; j < hd; j++)
                    dv += (g_ctx[hoff + j] * (((int32_t)vv[j] << 4) - (int32_t)f->att_ctx[hoff + j])) >> 10;
                int32_t dsc = (int32_t)(((int64_t)wi * (int64_t)dv) / (int64_t)sw);
                if (!dsc) continue;
                dith += 0x9E3779B9U;
                int32_t db = (int32_t)(((int64_t)dsc * (int64_t)rb_stp + (int64_t)(dith >> 12)) >> 20);
                if (db) sd->rel_bias[h][i] = c_clamp16((int32_t)sd->rel_bias[h][i] + db, 512);
                for (int j = 0; j < hd; j++) g_q[hoff + j] += (dsc * (int32_t)kk[j]) >> qk_gsh;
            }
        }
        for (int j = 0; j < D; j++) g_q[j] = c_clamp32(g_q[j], -4096, 4096);
        blk16_grad_acc(sd->M_q, ga->gM_q, f->h_lin, g_q, g_lin_n, nb, 0);
        for (int j = 0; j < D; j++) g_lin_n[j] = c_clamp32(g_lin_n[j], -16384, 16384);
    }

    /* 4A. Monarch Cross-Block Mix Backward (h_raw -> h_tr -> M_mix -> h_lin) */
    int32_t g_lin_pre[C_MAX_D], g_mix_tr[C_MAX_D], g_tr[C_MAX_D], g_raw_n[C_MAX_D], g_raw[C_MAX_D];
    c_rmsnorm_bwd(f->h_lin, f->norm_lin, g_lin_n, g_lin_pre, D);
    memcpy(g_raw_n, g_lin_pre, (size_t)D * sizeof(int32_t));
    for (int b = 0; b < nb; b++)
        for (int r = 0; r < C_BLK; r++)
            g_mix_tr[r * nb + b] = g_lin_pre[b * C_BLK + r];
    memset(g_tr, 0, (size_t)D * sizeof(int32_t));
    blk16_grad_acc(sd->M_mix, ga->gM_mix, f->h_tr, g_mix_tr, g_tr, nb, 0);
    for (int b = 0; b < nb; b++)
        for (int r = 0; r < C_BLK; r++)
            g_raw_n[b * C_BLK + r] = c_clamp32(g_raw_n[b * C_BLK + r] + g_tr[r * nb + b], -16384, 16384);
    c_rmsnorm_bwd(f->h_raw, f->norm_raw, g_raw_n, g_raw, D);

    /* 4B. Accumulate Lag & State Projection Grads (B=64) + Update Input Embeddings E[lag[0..7]] */
    for (int k = 0; k < C_STATES; k++)
        blk16_grad_acc(sd->M_src[C_LAGS + k], ga->gM_src + (size_t)(C_LAGS + k) * n_blk, f->s_cur[k], g_raw, NULL, nb, (C_LAGS + k) % nb);

    for (int k = 0; k < C_LAGS; k++) {
        uint16_t w = f->lag[k];
        int32_t g_e[C_MAX_D];
        memset(g_e, 0, (size_t)D * sizeof(int32_t));
        blk16_grad_acc(sd->M_src[k], ga->gM_src + (size_t)k * n_blk, f->e_lag[k], g_raw, g_e, nb, k % nb);
        if (w < C_HOT_ROWS) {
            int32_t *ge = ga->gE_hot + (size_t)w * (size_t)D;
            for (int j = 0; j < D; j++) ge[j] += g_e[j];
            ga->e_hot_hit[w] = 1;
            sd->E_hot_upd[w]++;
        } else {
            int lk = w & (C_ROW_LOCKS - 1);
            if (wk->mt) c_spin_lock(&m->e_locks[lk]);
            int skip = (c->consolidate && m->E_upd[w] >= (uint32_t)c->cons_row_upd &&
                        (xorshift64star(&wk->rng) & 15ULL) != 0ULL);
            if (!skip) {
                m->E_upd[w]++;
                size_t off = (size_t)w * (size_t)D;
                int16_t *ew = m->E + off;
                int32_t *em = m->E_m + off;
                uint32_t *ev = m->E_v + off;
                for (int j = 0; j < D; j++) {
                    c_adamw_elem(&ew[j], &em[j], &ev[j], g_e[j], lr_e_cold, 14, 4096, &dith);
                }
            }
            if (wk->mt) c_spin_unlock(&m->e_locks[lk]);
        }
    }

    if (++ga->mb_cnt >= wk->mb_lim) c_flush_mb(wk);
}

/* ---------- Exact Synchronized Barrier FedAvg (Deadlock-Free, 0 Drift at 16 Cores!) ---------- */

static void c_fedavg_i16(int16_t *g, int16_t *const *locals, size_t n, int nt) {
    for (size_t i = 0; i < n; i++) {
        int32_t s = 0;
        for (int t = 0; t < nt; t++) s += (int32_t)locals[t][i];
        int16_t avg = (int16_t)(s / nt);
        g[i] = avg;
        for (int t = 0; t < nt; t++) locals[t][i] = avg;
    }
}

static void c_fedavg_u16_max(uint16_t *g, uint16_t *const *locals, size_t n, int nt) {
    for (size_t i = 0; i < n; i++) {
        uint32_t base = g[i], add = 0;
        for (int t = 0; t < nt; t++) if (locals[t][i] > base) add += (uint32_t)(locals[t][i] - base);
        uint32_t nu = base + add;
        uint16_t v = (uint16_t)(nu > 65535U ? 65535U : nu);
        g[i] = v;
        for (int t = 0; t < nt; t++) locals[t][i] = v;
    }
}

static void c_fedavg_u32_sum(uint32_t *g, uint32_t *const *locals, size_t n, int nt) {
    for (size_t i = 0; i < n; i++) {
        uint64_t base = g[i], add = 0;
        for (int t = 0; t < nt; t++) if (locals[t][i] > base) add += (uint64_t)(locals[t][i] - base);
        uint64_t nu = base + add;
        uint32_t v = (uint32_t)(nu > 0x3FFFFFFFULL ? 0x3FFFFFFFULL : nu);
        g[i] = v;
        for (int t = 0; t < nt; t++) locals[t][i] = v;
    }
}

/* Rare-cell-preserving sync for bias_base / bias_reg / U_hot / E_hot:
   if only 1 thread changed cell i, take full delta; if >= 2 changed it, average cleanly! */
static void c_fedavg_delta_i16(int16_t *g, int16_t *const *locals, size_t n, int nt, int lo, int hi) {
    for (size_t i = 0; i < n; i++) {
        int32_t base = g[i];
        int nchg = 0;
        int32_t dsum = 0;
        for (int t = 0; t < nt; t++) {
            int32_t d = (int32_t)locals[t][i] - base;
            if (d != 0) { nchg++; dsum += d; }
        }
        if (nchg == 0) continue;
        int32_t nv = base + (nchg == 1 ? dsum : (dsum / nchg));
        int16_t v = (int16_t)c_clamp32(nv, lo, hi);
        g[i] = v;
        for (int t = 0; t < nt; t++) locals[t][i] = v;
    }
}

static void c_sync_all_sd(CModel *m, CSharedDense **sds, int nt) {
    CSharedDense *g = m->sd;
    const int D = m->cfg.D, nb = m->cfg.nb;
    int16_t *lp[128];
    uint16_t *up16[128];
    uint32_t *up32[128];

    size_t n_blk = (size_t)nb * C_BLK * C_BLK;
    for (int s = 0; s < C_NSRC; s++) {
        for (int t = 0; t < nt; t++) lp[t] = sds[t]->M_src[s];
        c_fedavg_i16(g->M_src[s], lp, n_blk, nt);
    }
    for (int t = 0; t < nt; t++) lp[t] = sds[t]->M_mix;
    c_fedavg_i16(g->M_mix, lp, n_blk, nt);

    if (m->cfg.use_attn) {
        for (int t = 0; t < nt; t++) lp[t] = sds[t]->M_q;
        c_fedavg_i16(g->M_q, lp, n_blk, nt);
        for (int t = 0; t < nt; t++) lp[t] = sds[t]->M_o;
        c_fedavg_i16(g->M_o, lp, n_blk, nt);
        for (int t = 0; t < nt; t++) lp[t] = &sds[t]->rel_bias[0][0];
        c_fedavg_i16(&g->rel_bias[0][0], lp, C_ATT_H * C_ATT_W, nt);
    }

    if (m->cfg.d_core > 0) {
        size_t csz = (size_t)m->cfg.d_core * (size_t)D;
        for (int t = 0; t < nt; t++) lp[t] = sds[t]->core_A;
        c_fedavg_i16(g->core_A, lp, csz, nt);
        for (int t = 0; t < nt; t++) lp[t] = sds[t]->core_bias;
        c_fedavg_i16(g->core_bias, lp, (size_t)m->cfg.d_core, nt);
        for (int t = 0; t < nt; t++) lp[t] = sds[t]->core_C;
        c_fedavg_i16(g->core_C, lp, csz, nt);
    }
    for (int t = 0; t < nt; t++) up32[t] = &sds[t]->core_upd;
    c_fedavg_u32_sum(&g->core_upd, up32, 1, nt);

    for (int r = 0; r < C_HOT_ROWS; r++) {
        for (int t = 0; t < nt; t++) lp[t] = sds[t]->E_hot[r];
        c_fedavg_delta_i16(g->E_hot[r], lp, (size_t)D, nt, -4096, 4096);
        for (int t = 0; t < nt; t++) lp[t] = sds[t]->U_hot[r];
        c_fedavg_delta_i16(g->U_hot[r], lp, (size_t)D, nt, -8192, 8192);
    }
    for (int t = 0; t < nt; t++) up32[t] = sds[t]->E_hot_upd;
    c_fedavg_u32_sum(g->E_hot_upd, up32, C_HOT_ROWS, nt);
    for (int t = 0; t < nt; t++) up32[t] = sds[t]->U_hot_upd;
    c_fedavg_u32_sum(g->U_hot_upd, up32, C_HOT_ROWS, nt);

    for (int t = 0; t < nt; t++) lp[t] = sds[t]->bias_base;
    c_fedavg_delta_i16(g->bias_base, lp, (size_t)C_NODES, nt, -C_FMAX, C_FMAX);
    for (int t = 0; t < nt; t++) up16[t] = sds[t]->bias_base_upd;
    c_fedavg_u16_max(g->bias_base_upd, up16, (size_t)C_NODES, nt);
    if (m->cfg.use_regs) {
        for (int r = 0; r < C_REGS; r++) {
            for (int t = 0; t < nt; t++) lp[t] = sds[t]->bias_reg[r];
            c_fedavg_delta_i16(g->bias_reg[r], lp, (size_t)C_NODES, nt, -C_FMAX, C_FMAX);
            for (int t = 0; t < nt; t++) up16[t] = sds[t]->bias_reg_upd[r];
            c_fedavg_u16_max(g->bias_reg_upd[r], up16, (size_t)C_NODES, nt);
        }
    }

    if (m->cfg.use_nc) {
        size_t n_nf = 6 * C_NG_SLOTS * C_MAX_DEPTH * 8;
        for (int t = 0; t < nt; t++) lp[t] = &sds[t]->NFw[0][0][0][0];
        c_fedavg_delta_i16(&g->NFw[0][0][0][0], lp, n_nf, nt, -32000, 32000);
        for (int t = 0; t < nt; t++) lp[t] = &sds[t]->NFb[0][0][0][0];
        c_fedavg_delta_i16(&g->NFb[0][0][0][0], lp, n_nf, nt, -C_FMAX, C_FMAX);
        for (int t = 0; t < nt; t++) up16[t] = &sds[t]->NF_upd[0][0][0][0];
        c_fedavg_u16_max(&g->NF_upd[0][0][0][0], up16, n_nf, nt);
    }

    if (m->cfg.use_cache) {
        size_t n_cw = 3 * C_MAX_DEPTH * 8 * 8;
        for (int t = 0; t < nt; t++) lp[t] = &sds[t]->CW[0][0][0][0];
        c_fedavg_delta_i16(&g->CW[0][0][0][0], lp, n_cw, nt, -C_FMAX, C_FMAX);
        for (int t = 0; t < nt; t++) up16[t] = &sds[t]->CW_upd[0][0][0][0];
        c_fedavg_u16_max(&g->CW_upd[0][0][0][0], up16, n_cw, nt);
    }
}

/* ---------- Stream Pass (1t exact deterministic + Nt deadlock-free barrier FedAvg) ---------- */

typedef struct {
    uint64_t bits_q16, bytes, ntok;
    uint64_t rec_bits_q16, rec_bytes, rec_ntok;
    uint64_t con_bits_q16, con_bytes, con_ntok;
    uint64_t ns;
} CStats;

static void c_pass_seq(CModel *m, const uint16_t *toks, size_t n, int train, const uint8_t *vbytes,
                       const uint8_t *vtag, CStats *st) {
    memset(st, 0, sizeof(*st));
    if (train) c_ensure_adam_cold(m);
    CWorker wk;
    memset(&wk, 0, sizeof(wk));
    wk.m = m; wk.sd = m->sd;
    wk.st = (CStream *)alloc_zero64(sizeof(CStream));
    wk.ga = train ? c_grad_alloc(&m->cfg) : NULL;
    wk.rng = m->cfg.seed ? m->cfg.seed : 1ULL;
    wk.lr16 = 16; wk.mt = 0; wk.mb_lim = C_MB;

    CFwd *f = (CFwd *)alloc_zero64(sizeof(CFwd));
    int32_t err[C_MAX_DEPTH] = { 0 }, err_sem[C_MAX_DEPTH] = { 0 };
    c_stream_reset(wk.st, m->cfg.W);
    c_stream_push(&wk, toks[0], 0, NULL);

    uint64_t t0 = now_ns();
    for (size_t t = 0; t + 1 < n; t++) {
        uint16_t y = toks[t + 1];
        if (train) wk.lr16 = 2 + (int)((14ULL * (uint64_t)(n - 1 - t)) / (uint64_t)(n - 1));
        c_forward(&wk, f, toks, (int64_t)t, 0);
        uint32_t bits = c_score(&wk, f, y, train ? err : NULL, train ? err_sem : NULL);
        if (train) c_learn(&wk, f, y, err, err_sem);
        uint64_t by = vbytes ? vbytes[t + 1] : C_WLEN[y];
        st->bits_q16 += bits; st->bytes += by; st->ntok++;
        if (vtag && (vtag[t + 1] & 1U)) { st->rec_bits_q16 += bits; st->rec_bytes += by; st->rec_ntok++; }
        if (vtag && (vtag[t + 1] & 2U)) { st->con_bits_q16 += bits; st->con_bytes += by; st->con_ntok++; }
        c_stream_push(&wk, y, (int64_t)(t + 1), f->h_lin);
        if (train && (t & 0xFFFFF) == 0xFFFFF) {
            fprintf(stderr, "  [comp 1t] %zu/%zu tok  bpt=%llu.%03llu\n", t + 1, n,
                    (unsigned long long)(st->bits_q16 / 65536 / st->ntok),
                    (unsigned long long)((st->bits_q16 * 1000 / 65536 / st->ntok) % 1000));
        }
    }
    if (train) c_flush_mb(&wk);
    st->ns = now_ns() - t0;
    c_grad_free(wk.ga); free(f); free(wk.st);
}

typedef struct {
    CModel *m;
    const uint16_t *toks;
    size_t lo, hi;
    int tid, nt;
    size_t sync_stride, n_syncs;
    pthread_barrier_t *bar;
    CSharedDense **all_sds;
    CStats st;
} CShardTask;

static void *c_train_shard(void *arg) {
    CShardTask *tk = (CShardTask *)arg;
    CModel *m = tk->m;
    memset(&tk->st, 0, sizeof(tk->st));

    CWorker wk;
    memset(&wk, 0, sizeof(wk));
    wk.m = m;
    wk.sd = tk->all_sds[tk->tid];
    memcpy(wk.sd, m->sd, sizeof(CSharedDense));
    wk.st = (CStream *)alloc_zero64(sizeof(CStream));
    wk.ga = c_grad_alloc(&m->cfg);
    wk.rng = c_mix64((m->cfg.seed ? m->cfg.seed : 1ULL) ^ ((uint64_t)(tk->tid + 1) * 0x9E3779B97F4A7C15ULL));
    if (!wk.rng) wk.rng = 1ULL;
    wk.lr16 = 16; wk.mt = 1;
    wk.mb_lim = C_MB / tk->nt;
    if (wk.mb_lim < 32) wk.mb_lim = 32;

    CFwd *f = (CFwd *)alloc_zero64(sizeof(CFwd));
    int32_t err[C_MAX_DEPTH] = { 0 }, err_sem[C_MAX_DEPTH] = { 0 };
    c_stream_reset(wk.st, m->cfg.W);
    size_t lo = tk->lo, hi = tk->hi, span = (hi > lo) ? (hi - lo) : 0;
    if (span > 0) c_stream_push(&wk, tk->toks[lo], (int64_t)lo, NULL);

    size_t synced = 0;
    size_t next_sync = tk->sync_stride;
    for (size_t i = 0; i + 1 < span; i++) {
        size_t t = lo + i;
        uint16_t y = tk->toks[t + 1];
        wk.lr16 = 2 + (int)((14ULL * (uint64_t)(span - 1 - i)) / (uint64_t)(span - 1));
        c_forward(&wk, f, tk->toks, (int64_t)t, (int64_t)lo);
        uint32_t bits = c_score(&wk, f, y, err, err_sem);
        c_learn(&wk, f, y, err, err_sem);
        tk->st.bits_q16 += bits;
        tk->st.bytes += C_WLEN[y];
        tk->st.ntok++;
        c_stream_push(&wk, y, (int64_t)(t + 1), f->h_lin);

        if (synced < tk->n_syncs && (i + 1) >= next_sync) {
            c_flush_mb(&wk);
            pthread_barrier_wait(tk->bar);
            if (tk->tid == 0) c_sync_all_sd(m, tk->all_sds, tk->nt);
            pthread_barrier_wait(tk->bar);
            synced++;
            next_sync += tk->sync_stride;
        }
        if (tk->tid == 0 && (i & 0xFFFFF) == 0xFFFFF) {
            fprintf(stderr, "  [comp %dt] shard0 %zu/%zu tok  bpt=%llu.%03llu\n", tk->nt, i + 1, span,
                    (unsigned long long)(tk->st.bits_q16 / 65536 / tk->st.ntok),
                    (unsigned long long)((tk->st.bits_q16 * 1000 / 65536 / tk->st.ntok) % 1000));
        }
    }
    c_flush_mb(&wk);
    while (synced < tk->n_syncs) {
        pthread_barrier_wait(tk->bar);
        if (tk->tid == 0) c_sync_all_sd(m, tk->all_sds, tk->nt);
        pthread_barrier_wait(tk->bar);
        synced++;
    }
    /* Final sync */
    pthread_barrier_wait(tk->bar);
    if (tk->tid == 0) c_sync_all_sd(m, tk->all_sds, tk->nt);
    pthread_barrier_wait(tk->bar);

    c_grad_free(wk.ga); free(f); free(wk.st);
    return NULL;
}

static void c_pass(CModel *m, const uint16_t *toks, size_t n, int train, const uint8_t *vbytes,
                   const uint8_t *vtag, CStats *st) {
    if (train) c_ensure_adam_cold(m);
    int nt = (train && m->cfg.threads > 1 && n >= 16384) ? m->cfg.threads : 1;
    if (nt <= 1) { c_pass_seq(m, toks, n, train, vbytes, vtag, st); return; }
    memset(st, 0, sizeof(*st));
    CShardTask *tasks = (CShardTask *)calloc((size_t)nt, sizeof(CShardTask));
    pthread_t *ths = (pthread_t *)calloc((size_t)nt, sizeof(pthread_t));
    CSharedDense **sds = (CSharedDense **)calloc((size_t)nt, sizeof(CSharedDense *));
    pthread_barrier_t bar;
    pthread_barrier_init(&bar, NULL, (unsigned)nt);

    size_t pos = 0, min_span = n;
    for (int t = 0; t < nt; t++) {
        size_t lo = pos;
        size_t hi = (t == nt - 1) ? n : ((size_t)(t + 1) * n) / (size_t)nt;
        if (t < nt - 1) {
            size_t lim = hi + 4096;
            if (lim > n) lim = n;
            while (hi < lim && toks[hi] != 0U) hi++;
            if (hi < n && toks[hi] == 0U) hi++;
        }
        if (hi < lo) hi = lo;
        size_t sp = hi - lo;
        if (sp < min_span) min_span = sp;
        sds[t] = (CSharedDense *)alloc_zero64(sizeof(CSharedDense));
        tasks[t].m = m; tasks[t].toks = toks; tasks[t].lo = lo; tasks[t].hi = hi;
        tasks[t].tid = t; tasks[t].nt = nt; tasks[t].bar = &bar; tasks[t].all_sds = sds;
        pos = hi;
    }
    size_t stride = (size_t)(m->cfg.sync_stride > 0 ? m->cfg.sync_stride : 2048);
    size_t n_syncs = (min_span > stride) ? ((min_span - 1) / stride) : 0;
    for (int t = 0; t < nt; t++) { tasks[t].sync_stride = stride; tasks[t].n_syncs = n_syncs; }

    uint64_t t0 = now_ns();
    for (int t = 0; t < nt; t++) pthread_create(&ths[t], NULL, c_train_shard, &tasks[t]);
    for (int t = 0; t < nt; t++) pthread_join(ths[t], NULL);
    st->ns = now_ns() - t0;

    for (int t = 0; t < nt; t++) {
        st->bits_q16 += tasks[t].st.bits_q16;
        st->bytes += tasks[t].st.bytes;
        st->ntok += tasks[t].st.ntok;
        free(sds[t]);
    }
    pthread_barrier_destroy(&bar);
    free(sds); free(ths); free(tasks);
}

/* ---------- Idle 1-Core Cold-DRAM Autoregressive Decode Benchmark ---------- */

static uint16_t c_sample(CWorker *wk, const CFwd *f, uint32_t *bits) {
    uint32_t prefix = 0, b = 0;
    for (int d = 0; d < C_DEPTH; d++) {
        int n = (1 << d) - 1 + (int)prefix;
        c_prefetch_node(wk->m, f, n);
        int q = c_sig(c_node_logit(wk, f, d, prefix, NULL));
        int y = (int)(c_rand12(wk) < (uint32_t)q);
        b += C_CE[y ? q : 4096 - q];
        prefix = (prefix << 1) | (uint32_t)y;
    }
    *bits = b;
    return C_LEAF2W[prefix];
}

static void c_bench_decode(CModel *m, const uint16_t *seed_toks, size_t n_seed, int W, int N_steps,
                           uint64_t *out_ns) {
    /* Fault cold pages if untrained */
    uint64_t rng = m->cfg.seed ^ 0xCAFEBABE12345678ULL;
    size_t usz = (size_t)C_NODES * (size_t)m->cfg.D;
    if (m->U[0] == 0 && m->U[usz - 1] == 0) {
        for (size_t i = 0; i < usz; i++) m->U[i] = (int16_t)((int)(splitmix64_next(&rng) % 257ULL) - 128);
        if (m->cfg.d_core > 0) {
            size_t csz = (size_t)m->cfg.d_core * (size_t)m->cfg.D;
            for (size_t i = 0; i < csz; i++) m->sd->core_C[i] = (int16_t)((int)(splitmix64_next(&rng) % 129ULL) - 64);
        }
        if (m->exp_C) {
            size_t esz = (size_t)m->cfg.n_exp * (size_t)m->cfg.d_ff * (size_t)m->cfg.D;
            for (size_t i = 0; i < esz; i++) m->exp_C[i] = (int16_t)((int)(splitmix64_next(&rng) % 129ULL) - 64);
        }
        if (m->NC) {
            size_t nsz = (size_t)1 << m->cfg.nclog;
            for (size_t i = 0; i < nsz; i++) m->NC[i] = (uint16_t)(splitmix64_next(&rng) & 0xFFFFU);
        }
    }
    int old_W = m->cfg.W;
    m->cfg.W = W;
    CWorker wk;
    memset(&wk, 0, sizeof(wk));
    wk.m = m; wk.sd = m->sd;
    wk.st = (CStream *)alloc_zero64(sizeof(CStream));
    wk.rng = m->cfg.seed ^ 0x987654321ABCDEF0ULL;
    CFwd *f = (CFwd *)alloc_zero64(sizeof(CFwd));

    int warmup = 64;
    size_t pre = (size_t)W + 16;
    uint16_t *buf = (uint16_t *)alloc_zero64((pre + (size_t)warmup + (size_t)N_steps + 16) * sizeof(uint16_t));
    for (size_t i = 0; i < pre; i++)
        buf[i] = (seed_toks && n_seed) ? seed_toks[i % n_seed] : (uint16_t)(24U + (splitmix64_next(&rng) % (uint64_t)(C_V - 24)));
    c_stream_reset(wk.st, W);
    for (size_t i = 0; i < pre; i++) c_stream_push(&wk, buf[i], (int64_t)i, NULL);

    uint64_t t0 = 0, sink = 0;
    size_t cur = pre - 1;
    for (int step = 0; step < warmup + N_steps; step++) {
        if (step == warmup) t0 = now_ns();
        c_forward(&wk, f, buf, (int64_t)cur, 0);
        uint32_t bits = 0;
        uint16_t nx = c_sample(&wk, f, &bits);
        buf[cur + 1] = nx;
        c_stream_push(&wk, nx, (int64_t)(cur + 1), f->h_lin);
        cur++;
        sink += (uint64_t)nx + bits;
    }
    uint64_t ns_tok = (now_ns() - t0) / (uint64_t)N_steps;
    *out_ns = ns_tok;
    size_t mb = c_model_bytes(m);
    fprintf(stderr, "[comp-bench-decode] V=%d D=%d core=%d moe=%d W=%d model=%zu B (%llu.%02llu MiB) | N=%d | %llu.%02llu us/tok (sink=%llu)\n",
            C_V, m->cfg.D, m->cfg.d_core, m->cfg.moe_mode, W, mb,
            (unsigned long long)(mb / 1048576ULL), (unsigned long long)((mb * 100ULL / 1048576ULL) % 100ULL),
            N_steps, (unsigned long long)(ns_tok / 1000ULL), (unsigned long long)((ns_tok / 10ULL) % 100ULL),
            (unsigned long long)(sink & 0xFFFFULL));
    m->cfg.W = old_W;
    free(buf); free(f); free(wk.st);
}

/* ---------- Reporting & Tier Presets ---------- */

static void c_x10000(uint64_t bits_q16, uint64_t den, char *out, size_t sz) {
    if (!den) { snprintf(out, sz, "0.0000"); return; }
    uint64_t v = (bits_q16 * 10000ULL) / (65536ULL * den);
    snprintf(out, sz, "%llu.%04llu", (unsigned long long)(v / 10000), (unsigned long long)(v % 10000));
}

static void c_print_stats(FILE *fp, const char *tag, const CStats *s) {
    char a[32], b[32], c[32], d[32];
    c_x10000(s->bits_q16, s->bytes, a, sizeof(a));
    c_x10000(s->bits_q16, s->ntok, b, sizeof(b));
    c_x10000(s->rec_bits_q16, s->rec_bytes, c, sizeof(c));
    c_x10000(s->con_bits_q16, s->con_bytes, d, sizeof(d));
    fprintf(fp, "%s BPB=%s bits/tok=%s | delayed-recall=%s (%llu tok) content=%s | %llu.%02llu us/tok\n",
            tag, a, b, c, (unsigned long long)s->rec_ntok, d,
            (unsigned long long)(s->ns / 1000 / (s->ntok ? s->ntok : 1)),
            (unsigned long long)((s->ns / 10 / (s->ntok ? s->ntok : 1)) % 100));
}

static void c_json_stats(FILE *fp, const char *key, const CStats *s, int last) {
    fprintf(fp, "  \"%s\": {\"bits_q16\": %llu, \"bytes\": %llu, \"ntok\": %llu, \"bpb_x10000\": %llu, \"bpt_x10000\": %llu, "
                "\"rec_bpb_x10000\": %llu, \"rec_ntok\": %llu, \"content_bpb_x10000\": %llu, \"ns_per_tok\": %llu}%s\n",
            key, (unsigned long long)s->bits_q16, (unsigned long long)s->bytes, (unsigned long long)s->ntok,
            (unsigned long long)(s->bytes ? s->bits_q16 * 10000ULL / (65536ULL * s->bytes) : 0),
            (unsigned long long)(s->ntok ? s->bits_q16 * 10000ULL / (65536ULL * s->ntok) : 0),
            (unsigned long long)(s->rec_bytes ? s->rec_bits_q16 * 10000ULL / (65536ULL * s->rec_bytes) : 0),
            (unsigned long long)s->rec_ntok,
            (unsigned long long)(s->con_bytes ? s->con_bits_q16 * 10000ULL / (65536ULL * s->con_bytes) : 0),
            (unsigned long long)(s->ntok ? s->ns / s->ntok : 0),
            last ? "" : ",");
}

static void c_apply_tier(CCfg *cfg, const char *tier) {
    if (!strcmp(tier, "14m")) {
        cfg->D = 96; cfg->d_core = 384; cfg->n_exp = 64; cfg->d_ff = 24;
        cfg->nclog = 21; cfg->ncskiplog = 19;
    } else if (!strcmp(tier, "64m")) {
        cfg->D = 256; cfg->d_core = 1024; cfg->n_exp = 256; cfg->d_ff = 64;
        cfg->nclog = 24; cfg->ncskiplog = 22;
    } else if (!strcmp(tier, "256m")) {
        cfg->D = 384; cfg->d_core = 1024; cfg->n_exp = 512; cfg->d_ff = 96;
        cfg->nclog = 26; cfg->ncskiplog = 25;
    } else {
        fprintf(stderr, "Unknown --tier %s (use 14m, 64m, 256m)\n", tier);
        exit(1);
    }
    cfg->nb = cfg->D / C_BLK;
}

int main(int argc, char **argv) {
    const char *train_p = "data/v16384/lm_train.u16", *val_p = "data/v16384/lm_val.u16",
               *vbytes_p = "data/v16384/lm_val_bytes.u8", *vtag_p = "data/v16384/lm_val_tag.u8",
               *cb_p = "data/v16384/cb_120m_ctx8k.bin", *vocab_p = "data/v16384/vocab.txt",
               *json_p = NULL, *arm = "comp_tm", *eval_ws = "512,2048", *tier = "64m";
    const char *dom_tr[3] = { NULL, NULL, NULL }, *dom_va[3] = { NULL, NULL, NULL }, *dom_vb[3] = { NULL, NULL, NULL };
    size_t max_val = 0;
    int gate0 = 0, continual = 0, bench_decode = 0;

    for (int i = 1; i + 1 < argc; i++) {
        if (!strcmp(argv[i], "--cb")) cb_p = argv[i + 1];
        else if (!strcmp(argv[i], "--tier")) tier = argv[i + 1];
    }
    int hdr_V = 16384, hdr_M = 1024;
    if (peek_cb(cb_p, &hdr_V, &hdr_M) != 0) { fprintf(stderr, "bad codebook %s\n", cb_p); return 1; }
    C_V = hdr_V;
    C_DEPTH = __builtin_ctz((unsigned)C_V);
    C_NODES = C_V - 1;

    CCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    c_apply_tier(&cfg, tier);
    cfg.moe_mode = 0; cfg.use_attn = 0; cfg.use_nc = 1; cfg.use_cache = 1; cfg.use_regs = 1;
    cfg.W = 512; cfg.short_win = 16; cfg.med_win = 64;
    cfg.lr_u = 768; cfg.lr_e = 768; cfg.lr_proj = 512; cfg.lr_moe = 384; cfg.lr_attn = 256;
    cfg.bstep = 64; cfg.nfstep = 32; cfg.gstep = 32; cfg.nfw_init = 16;
    cfg.consolidate = 0; cfg.cons_row_upd = 2048; cfg.cons_exp_upd = 4096;
    cfg.threads = 1; cfg.sync_stride = 16384; cfg.epochs = 1; cfg.seed = 42;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = (i + 1 < argc) ? argv[i + 1] : NULL;
#define ARG_S(nm, dst) else if (!strcmp(a, nm) && v) { dst = v; i++; }
#define ARG_I(nm, dst) else if (!strcmp(a, nm) && v) { dst = atoi(v); i++; }
        if (0) {}
        ARG_S("--train", train_p) ARG_S("--val", val_p) ARG_S("--val-bytes", vbytes_p) ARG_S("--val-tag", vtag_p)
        ARG_S("--cb", cb_p) ARG_S("--vocab", vocab_p) ARG_S("--json", json_p) ARG_S("--arm", arm)
        ARG_S("--eval-W", eval_ws) ARG_S("--tier", tier)
        ARG_S("--domA-train", dom_tr[0]) ARG_S("--domB-train", dom_tr[1]) ARG_S("--domC-train", dom_tr[2])
        ARG_S("--domA-val", dom_va[0]) ARG_S("--domB-val", dom_va[1]) ARG_S("--domC-val", dom_va[2])
        ARG_S("--domA-val-bytes", dom_vb[0]) ARG_S("--domB-val-bytes", dom_vb[1]) ARG_S("--domC-val-bytes", dom_vb[2])
        ARG_I("--D", cfg.D) ARG_I("--d-core", cfg.d_core) ARG_I("--n-experts", cfg.n_exp) ARG_I("--d-ff", cfg.d_ff)
        ARG_I("--moe-mode", cfg.moe_mode) ARG_I("--use-attn", cfg.use_attn) ARG_I("--use-nc", cfg.use_nc)
        ARG_I("--nclog", cfg.nclog) ARG_I("--ncskiplog", cfg.ncskiplog) ARG_I("--use-cache", cfg.use_cache)
        ARG_I("--use-regs", cfg.use_regs) ARG_I("--W", cfg.W)
        ARG_I("--lr-u", cfg.lr_u) ARG_I("--lr-e", cfg.lr_e) ARG_I("--lr-proj", cfg.lr_proj)
        ARG_I("--lr-moe", cfg.lr_moe) ARG_I("--lr-attn", cfg.lr_attn)
        ARG_I("--consolidate", cfg.consolidate) ARG_I("--cons-row-upd", cfg.cons_row_upd)
        ARG_I("--cons-expert-upd", cfg.cons_exp_upd) ARG_I("--continual", continual)
        ARG_I("--threads", cfg.threads) ARG_I("--sync-stride", cfg.sync_stride) ARG_I("--epochs", cfg.epochs)
        ARG_I("--bench-decode", bench_decode)
        else if (!strcmp(a, "--max-train") && v) { cfg.max_train = (size_t)strtoull(v, NULL, 10); i++; }
        else if (!strcmp(a, "--max-val") && v) { max_val = (size_t)strtoull(v, NULL, 10); i++; }
        else if (!strcmp(a, "--seed") && v) { cfg.seed = strtoull(v, NULL, 10); i++; }
        else if (!strcmp(a, "--gate0")) gate0 = 1;
        else { fprintf(stderr, "Unknown arg %s\n", a); return 1; }
#undef ARG_S
#undef ARG_I
    }
    if (cfg.D < 32 || cfg.D > C_MAX_D || (cfg.D % C_BLK) != 0 || cfg.d_core < 0 || cfg.d_core > C_MAX_CORE ||
        cfg.n_exp < 4 || cfg.n_exp > C_MAX_EXP || cfg.d_ff < 8 || cfg.d_ff > C_MAX_DFF ||
        cfg.moe_mode < 0 || cfg.moe_mode > 2 || cfg.threads < 1 || cfg.threads > 128) {
        fprintf(stderr, "bad config D=%d d_core=%d n_exp=%d d_ff=%d moe=%d\n", cfg.D, cfg.d_core, cfg.n_exp, cfg.d_ff, cfg.moe_mode);
        return 1;
    }
    cfg.nb = cfg.D / C_BLK;

    c_init_luts();
    {
        FILE *fp = fopen(vocab_p, "r");
        if (!fp) { fprintf(stderr, "no vocab %s\n", vocab_p); return 1; }
        char line[256]; int k = 0;
        while (k < C_V && fgets(line, sizeof(line), fp)) {
            size_t L = strcspn(line, "\r\n");
            line[L] = 0;
            snprintf(C_VOC[k], sizeof(C_VOC[k]), "%.31s", line);
            C_WLEN[k++] = (uint8_t)(L + 1 > 255 ? 255 : L + 1);
        }
        fclose(fp);
        C_WLEN[0] = 1; C_WLEN[1] = 8;
    }
    uint64_t (*codes)[C_MAX_MW] = (uint64_t (*)[C_MAX_MW])alloc_zero64((size_t)C_V * C_MAX_MW * 8);
    int cb_M = 1024, cb_K = 64;
    if (load_cb(cb_p, codes, C_V, &cb_M, &cb_K) != 0) { fprintf(stderr, "bad codebook %s\n", cb_p); return 1; }
    c_build_tree((uint64_t (*const)[C_MAX_MW])codes, cb_M >> 6);

    CModel *m = (CModel *)alloc_zero64(sizeof(CModel));
    c_init_model(m, &cfg, codes, cb_M, cb_K);
    size_t mb = c_model_bytes(m);
    fprintf(stderr, "[%s] V=%d D_tree=%d D_sem=%d d_core=%d moe=%d(E=%d,ff=%d) attn=%d nc=%d(2^%d) cache=%d threads=%d cons=%d model=%zu B (%llu.%02llu MiB)\n",
            arm, C_V, C_DEPTH, cfg.D, cfg.d_core, cfg.moe_mode, cfg.n_exp, cfg.d_ff, cfg.use_attn, cfg.use_nc, cfg.nclog,
            cfg.use_cache, cfg.threads, cfg.consolidate, mb,
            (unsigned long long)(mb / 1048576ULL), (unsigned long long)((mb * 100ULL / 1048576ULL) % 100ULL));

    if (bench_decode > 0) {
        size_t ns = 0;
        uint16_t *seed_toks = val_p ? load_u16_file(val_p, 65536, &ns) : NULL;
        FILE *js = json_p ? fopen(json_p, "w") : NULL;
        if (js) fprintf(js, "{\n  \"arm\": \"%s\", \"V\": %d, \"D\": %d, \"d_core\": %d, \"moe_mode\": %d, \"model_bytes\": %zu, \"decode_ns_per_tok\": {\n",
                        arm, C_V, cfg.D, cfg.d_core, cfg.moe_mode, mb);
        char wbuf[128]; snprintf(wbuf, sizeof(wbuf), "%s", eval_ws);
        int first = 1;
        for (char *tk = strtok(wbuf, ","); tk; tk = strtok(NULL, ",")) {
            int We = atoi(tk);
            if (We < 16 || We > C_MAXW) continue;
            uint64_t ns_tok = 0;
            c_bench_decode(m, seed_toks, ns, We, bench_decode, &ns_tok);
            if (js) { if (!first) fprintf(js, ",\n"); fprintf(js, "    \"W%d\": %llu", We, (unsigned long long)ns_tok); }
            first = 0;
        }
        if (js) { fprintf(js, "\n  }\n}\n"); fclose(js); }
        free(seed_toks);
        return 0;
    }

    FILE *js = json_p ? fopen(json_p, "w") : NULL;
    if (js) fprintf(js, "{\n  \"arm\": \"%s\", \"V\": %d, \"D\": %d, \"d_core\": %d, \"moe_mode\": %d, \"n_exp\": %d, \"d_ff\": %d, \"use_attn\": %d,\n"
                        "  \"use_nc\": %d, \"nclog\": %d, \"use_cache\": %d, \"threads\": %d, \"consolidate\": %d, \"model_bytes\": %zu,\n",
                    arm, C_V, cfg.D, cfg.d_core, cfg.moe_mode, cfg.n_exp, cfg.d_ff, cfg.use_attn, cfg.use_nc, cfg.nclog,
                    cfg.use_cache, cfg.threads, cfg.consolidate, mb);

    if (continual) {
        uint16_t *tr[3], *va[3];
        uint8_t *vb[3] = { NULL, NULL, NULL };
        size_t ntr[3], nva[3];
        for (int k = 0; k < 3; k++) {
            tr[k] = load_u16_file(dom_tr[k], cfg.max_train, &ntr[k]);
            va[k] = load_u16_file(dom_va[k], max_val, &nva[k]);
            if (!tr[k] || !va[k]) return 1;
            if (dom_vb[k]) {
                vb[k] = (uint8_t *)malloc(nva[k] + 1);
                if (load_u8_file(dom_vb[k], vb[k], nva[k]) != 0) { free(vb[k]); vb[k] = NULL; }
            }
        }
        CStats mat[3][3];
        uint64_t train_ms = 0;
        for (int s = 0; s < 3; s++) {
            uint64_t t0 = now_ns();
            for (int ep = 0; ep < cfg.epochs; ep++) { CStats tmp; c_pass(m, tr[s], ntr[s], 1, NULL, NULL, &tmp); }
            train_ms += (now_ns() - t0) / 1000000ULL;
            for (int d = 0; d < 3; d++) {
                c_pass(m, va[d], nva[d], 0, vb[d], NULL, &mat[s][d]);
                char tag[64]; snprintf(tag, sizeof(tag), "[%s] after %c -> val %c", arm, 'A' + s, 'A' + d);
                c_print_stats(stderr, tag, &mat[s][d]);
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
            fprintf(js, "  ],\n  \"weight_hash\": \"0x%016llx\"\n}\n", (unsigned long long)c_weight_hash(m));
            fclose(js);
        }
        fprintf(stderr, "[%s] WEIGHT_HASH=0x%016llx train_ms=%llu\n", arm, (unsigned long long)c_weight_hash(m), (unsigned long long)train_ms);
        return 0;
    }

    size_t ntr = 0, nva = 0;
    uint16_t *tr = load_u16_file(train_p, cfg.max_train, &ntr);
    uint16_t *va = load_u16_file(val_p, max_val, &nva);
    if (!tr || !va) return 1;
    uint8_t *vb = (uint8_t *)malloc(nva + 1), *vt = (uint8_t *)malloc(nva + 1);
    if (load_u8_file(vbytes_p, vb, nva) != 0) { free(vb); vb = NULL; }
    if (load_u8_file(vtag_p, vt, nva) != 0) { free(vt); vt = NULL; }

    uint64_t train_ms = 0;
    if (!gate0) {
        uint64_t t0 = now_ns();
        for (int ep = 0; ep < cfg.epochs; ep++) {
            CStats st;
            c_pass(m, tr, ntr, 1, NULL, NULL, &st);
            char tag[64]; snprintf(tag, sizeof(tag), "[%s] train ep%d", arm, ep + 1);
            c_print_stats(stderr, tag, &st);
        }
        train_ms = (now_ns() - t0) / 1000000ULL;
    }
    if (js) fprintf(js, "  \"train_tokens\": %zu, \"train_ms\": %llu,\n  \"val\": {\n", ntr, (unsigned long long)train_ms);

    char wbuf[128]; snprintf(wbuf, sizeof(wbuf), "%s", eval_ws);
    int first = 1;
    for (char *tk = strtok(wbuf, ","); tk; tk = strtok(NULL, ",")) {
        int We = atoi(tk);
        if (We < 16 || We > C_MAXW) continue;
        m->cfg.W = We;
        CStats st;
        c_pass(m, va, nva, 0, vb, vt, &st);
        char tag[64], key[32];
        snprintf(tag, sizeof(tag), "[%s] val W=%d", arm, We);
        c_print_stats(stderr, tag, &st);
        snprintf(key, sizeof(key), "W%d", We);
        if (js) { if (!first) fprintf(js, ",\n"); c_json_stats(js, key, &st, 1); }
        first = 0;
    }
    uint64_t wh = c_weight_hash(m);
    {
        uint64_t se = 0, su = 0, su0 = 0, sm = 0, smx = 0, so = 0, scr = 0, sc = 0;
        size_t n_e = (size_t)C_V * (size_t)cfg.D, n_u = (size_t)C_NODES * (size_t)cfg.D;
        for (size_t i = 0; i < n_e; i++) se += (uint64_t)((int64_t)m->E[i] * m->E[i]);
        for (size_t i = 0; i < n_u; i++) su += (uint64_t)((int64_t)m->U[i] * m->U[i]);
        for (int j = 0; j < cfg.D; j++) su0 += (uint64_t)((int64_t)m->sd->U_hot[0][j] * m->sd->U_hot[0][j]);
        size_t n_ms = (size_t)cfg.nb * C_BLK * C_BLK;
        for (int s = 0; s < C_NSRC; s++)
            for (size_t i = 0; i < n_ms; i++) sm += (uint64_t)((int64_t)m->sd->M_src[s][i] * m->sd->M_src[s][i]);
        for (size_t i = 0; i < n_ms; i++) {
            smx += (uint64_t)((int64_t)m->sd->M_mix[i] * m->sd->M_mix[i]);
            so += (uint64_t)((int64_t)m->sd->M_o[i] * m->sd->M_o[i]);
        }
        size_t n_cr = (cfg.d_core > 0) ? ((size_t)cfg.d_core * (size_t)cfg.D) : 1;
        if (cfg.d_core > 0)
            for (size_t i = 0; i < n_cr; i++) scr += (uint64_t)((int64_t)m->sd->core_C[i] * m->sd->core_C[i]);
        size_t n_mc = 1;
        if (cfg.moe_mode == 2 && m->exp_C) {
            n_mc = (size_t)cfg.n_exp * (size_t)cfg.d_ff * (size_t)cfg.D;
            for (size_t i = 0; i < n_mc; i++) sc += (uint64_t)((int64_t)m->exp_C[i] * m->exp_C[i]);
        } else if (cfg.moe_mode == 1 && m->tm_W) {
            n_mc = (size_t)cfg.n_exp * C_TM_C * (size_t)cfg.D;
            for (size_t i = 0; i < n_mc; i++) sc += (uint64_t)((int64_t)m->tm_W[i] * m->tm_W[i]);
        }
        fprintf(stderr, "[%s] RMS_W: E=%llu U=%llu U0=%llu Msrc=%llu Mmix=%llu Mo=%llu CoreC=%llu MoE=%llu\n", arm,
                (unsigned long long)c_isqrt(se / n_e), (unsigned long long)c_isqrt(su / n_u),
                (unsigned long long)c_isqrt(su0 / (size_t)cfg.D),
                (unsigned long long)c_isqrt(sm / ((size_t)C_NSRC * n_ms)),
                (unsigned long long)c_isqrt(smx / n_ms), (unsigned long long)c_isqrt(so / n_ms),
                (unsigned long long)c_isqrt(scr / n_cr), (unsigned long long)c_isqrt(sc / n_mc));
    }
    if (js) { fprintf(js, "  },\n  \"weight_hash\": \"0x%016llx\"\n}\n", (unsigned long long)wh); fclose(js); }
    fprintf(stderr, "[%s] WEIGHT_HASH=0x%016llx train_ms=%llu\n", arm, (unsigned long long)wh, (unsigned long long)train_ms);
    return 0;
}
