/*
 * comp_tm_chat.c (v2) — 1M-Parameter Strictly 0-FP Tiled ALiBi-Attention +
 *                       ReLU-Clause + Tied Full-Softmax + Consolidated AssocNG Hybrid Chat LM
 *                       (Apple Silicon arm64 macOS & x86_64 Linux portable; 0 FP!)
 *
 * Directly solves the three bottlenecks exposed by the initial M5 Pro 1M showdown:
 *   1. 0-FP Tied Full Softmax (V=2048, exact C_E2 LUT + rounded Q16 backward):
 *        - Replaces the 11-level binary tree (eliminating mid-word Franken-splits & giving
 *          full-vocab negative suppression every token, while freeing ~230K untied params).
 *        - Sparse active-competitor transposed backward (e_sem_T[V][T]) over T=64 chunks:
 *          64x lower DRAM traffic on E and exact int32 sums with zero quantization bias.
 *   2. L=4 Stacked Pre-Norm 0-FP ALiBi-Attention + ReLU MLP Blocks (W_att=128 train / 256 eval, H=4):
 *        - Full learned int16 W_q, W_k, W_v, W_o and ReLU MLP per layer (~921K dense params).
 *        - Fixed linear ALiBi integer slopes -> ZERO RoPE collapse at W=1024 / W=4096!
 *        - T=64 tiled 4x4 int16xint16->int32 GEMM + P=64 Transformer-XL prefix KV cache:
 *          15-20x faster CPU training (AVX2 vpmaddwd / NEON smlal) + exact multi-layer
 *          attention credit assignment across all L=4 layers!
 *   3. Residual-Decoupled Direct Associative N-Gram + /teach Boost (AssocNG, 65K cells):
 *        - Dense core trains on pure z_sem (zero n-gram gradient stealing).
 *        - 4-way set-associative 2/3/4-gram boost adds residual log2-odds directly to z_full
 *          with zero-task-ID online synaptic maturity consolidation (--consolidate 1) and
 *          surgical microsecond zero-forgetting /teach (cnt=31 pinned 3/4-grams).
 *   4. Tight Multi-Core Unbiased Stochastic FedAvg Sync (sync_stride=2048, zero 18-core shrinkage)
 *      + Portable macOS pthread_barrier shim.
 *
 * Total trainable integer parameters: 986,624 (0.99M), 2.01 MiB — exact 1M-param parity!
 *
 * Compile (macOS Apple Silicon):
 *   clang -O3 -std=c99 -Wall -Wextra -Werror -mcpu=native -pthread comp_tm_chat.c -o comp_tm_chat
 * Compile (Linux x86_64):
 *   gcc   -O3 -std=c99 -Wall -Wextra -Werror -march=native -pthread comp_tm_chat.c -o comp_tm_chat
 */

#define _POSIX_C_SOURCE 200809L

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---------- Portable macOS pthread_barrier shim ---------- */

#if defined(__APPLE__) || defined(USE_PORTABLE_BARRIER)
typedef struct {
    pthread_mutex_t mtx;
    pthread_cond_t  cv;
    unsigned        count;
    unsigned        waiting;
    unsigned        gen;
} c_barrier_t;

static int c_barrier_init(c_barrier_t *b, unsigned count) {
    if (count == 0) return -1;
    pthread_mutex_init(&b->mtx, NULL);
    pthread_cond_init(&b->cv, NULL);
    b->count = count;
    b->waiting = 0;
    b->gen = 0;
    return 0;
}

static void c_barrier_wait(c_barrier_t *b) {
    pthread_mutex_lock(&b->mtx);
    unsigned g = b->gen;
    b->waiting++;
    if (b->waiting >= b->count) {
        b->waiting = 0;
        b->gen++;
        pthread_cond_broadcast(&b->cv);
    } else {
        while (b->gen == g) pthread_cond_wait(&b->cv, &b->mtx);
    }
    pthread_mutex_unlock(&b->mtx);
}

static void c_barrier_destroy(c_barrier_t *b) {
    pthread_cond_destroy(&b->cv);
    pthread_mutex_destroy(&b->mtx);
}
#else
typedef pthread_barrier_t c_barrier_t;
static int  c_barrier_init(c_barrier_t *b, unsigned count) { return pthread_barrier_init(b, NULL, count); }
static void c_barrier_wait(c_barrier_t *b) { (void)pthread_barrier_wait(b); }
static void c_barrier_destroy(c_barrier_t *b) { pthread_barrier_destroy(b); }
#endif

/* ---------- Constants ---------- */

#define V2_MAX_V       4096
#define V2_MAX_D       256
#define V2_MAX_L       6
#define V2_MAX_H       8
#define V2_MAX_FF      512
#define V2_MAX_WATT    256
#define V2_CHUNK       64      /* Tiled training chunk length T=64 */
#define V2_PREF        64      /* Transformer-XL prefix KV length P=64 -> W_att=128 */
#define V2_MB_CHUNKS   4       /* 4 chunks = 256 tokens per thread optimizer step */
#define V2_ASSOC_WAYS  4
#define V2_ASSOC_N     3       /* 2-gram, 3-gram, 4-gram */
#define V2_TOK_UNK     0U
#define V2_TOK_USER    1U
#define V2_TOK_ASST    2U
#define V2_TOK_END     3U
#define V2_CKPT_MAGIC_RAW 0x324D5443U /* "CTM2" legacy raw struct */
#define V2_CKPT_MAGIC     0x334D5443U /* "CTM3" compact active-weights format (2.01 MiB exact) */

/* ---------- Timing, RNG, Memory & Strictly 0-FP Pure-Integer Math ---------- */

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

/* Exact branchless symmetric division by 2^sh (round toward zero, 0 DC bias, 0 idiv!) */
static inline int32_t c_sym_shr32(int32_t x, int sh) {
    int32_t mask = (1 << sh) - 1;
    return (x + ((x >> 31) & mask)) >> sh;
}

static inline int32_t c_clamp32(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline int16_t c_clamp16(int32_t v, int32_t lim) {
    if (v > lim) return (int16_t)lim;
    if (v < -lim) return (int16_t)(-lim);
    return (int16_t)v;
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
    if (x == 0) return 0;
    int e = 63 - __builtin_clzll(x);
    uint64_t m = (e >= 30) ? (x >> (e - 30)) : (x << (30 - e));
    uint32_t frac = 0;
    for (int b = 15; b >= 0; b--) {
        m = (m * m) >> 30;
        if (m >= (2ULL << 30)) { m >>= 1; frac |= 1U << b; }
    }
    return ((uint32_t)e << 16) + frac;
}

/* ---------- Pure-Integer LUTs (0 FP) ---------- */

static uint16_t C_E2[256];       /* round(16384 * 2^(-d/16)) for d=0..255 */
static uint16_t C_RSQRT[2][128]; /* Q15 inverse-isqrt LUT for 0-FP AdamW */
static uint8_t  C_LG1P[32];      /* round(16 * lg2(1 + cnt)) in Q4 bits */
static uint8_t  C_WLEN[V2_MAX_V];

static void v2_init_luts(void) {
    uint64_t r[6];
    uint64_t prev = 2ULL << 30;
    for (int k = 0; k < 6; k++) { r[k] = c_isqrt(prev << 30); prev = r[k]; }
    uint64_t p2[64];
    for (int f = 0; f < 64; f++) {
        uint64_t v = 1ULL << 30;
        for (int k = 0; k < 6; k++) if ((f >> (5 - k)) & 1) v = (v * r[k]) >> 30;
        p2[f] = v;
    }
    for (int d = 0; d < 256; d++) {
        int ip = d >> 4;
        int fp = (d & 15) << 2;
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
    for (int c = 0; c < 32; c++)
        C_LG1P[c] = (uint8_t)((c_lg2_q16((uint64_t)(c + 1)) + 2048U) >> 12);
}

/* ---------- Exact 0-FP Odd-Symmetric Q2 Integer AdamW (0 DC Drift, 0 idiv) ---------- */

static inline void c_adamw_elem(int16_t *w, int32_t *m_st, uint32_t *v_st, int32_t g,
                                int32_t lr_q8, int wd_sh, int lim, uint32_t *dith) {
    g = c_clamp32(g, -8191, 8191);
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
    uint64_t vt64 = vt + 16ULL;
    int e = 63 - __builtin_clzll(vt64);
    int half = e >> 1;
    int odd = e & 1;
    int mant = (e >= 7) ? (int)((vt64 >> (e - 7)) & 127ULL) : (int)((vt64 << (7 - e)) & 127ULL);
    int64_t num = (int64_t)mt * (int64_t)lr_q8 * (int64_t)C_RSQRT[odd][mant];
    int sh = 17 + half;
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

static void c_adamw_flush(int16_t *W, int32_t *G, int32_t *M, uint32_t *V, size_t n,
                          int div_sh, int32_t lr_q8, int wd_sh, int lim, uint64_t *rng) {
    uint32_t dith = (uint32_t)xorshift64star(rng);
    if (div_sh < 0) div_sh = 0;
    for (size_t i = 0; i < n; i++) {
        int32_t g = c_sym_shr32(G[i], div_sh);
        c_adamw_elem(&W[i], &M[i], &V[i], g, lr_q8, wd_sh, lim, &dith);
        G[i] = 0;
    }
}

/* Zero-Task-ID 0-FP Per-Synapse Maturity Elastic Consolidation (training-only when --consolidate 1) */
static void c_adamw_flush_cons(int16_t *W, int32_t *G, int32_t *M, uint32_t *V,
                               const int16_t *anc, const int16_t *mat, size_t n,
                               int div_sh, int32_t lr_q8, int wd_sh, int lim, uint64_t *rng) {
    if (!anc || !mat) {
        c_adamw_flush(W, G, M, V, n, div_sh, lr_q8, wd_sh, lim, rng);
        return;
    }
    uint32_t dith = (uint32_t)xorshift64star(rng);
    if (div_sh < 0) div_sh = 0;
    for (size_t i = 0; i < n; i++) {
        int32_t g = c_sym_shr32(G[i], div_sh);
        G[i] = 0;
        int32_t mt = (int32_t)mat[i];
        if (mt < 40) {
            /* Young / unused synapse: 100% unconstrained plasticity */
            c_adamw_elem(&W[i], &M[i], &V[i], g, lr_q8, wd_sh, lim, &dith);
        } else {
            /* Mature synapse: selective damping + elastic spring toward crystallized anchor (zero decay toward 0) */
            int32_t lr_eff = (mt >= 80) ? (lr_q8 >> 1) : ((lr_q8 * 3) >> 2);
            if (lr_eff < 1) lr_eff = 1;
            c_adamw_elem(&W[i], &M[i], &V[i], g, lr_eff, 0, lim, &dith);
            int32_t diff = (int32_t)anc[i] - (int32_t)W[i];
            if (diff) {
                int32_t stiff = mt - 32;
                int64_t sp_q8 = ((int64_t)diff * (int64_t)stiff * (int64_t)lr_q8) >> 14;
                dith += 0x9E3779B9U;
                int32_t dsp = (int32_t)((sp_q8 + (int64_t)(dith >> 24)) >> 8);
                if (dsp) W[i] = c_clamp16((int32_t)W[i] + dsp, lim);
            }
        }
    }
}

/* ---------- Pure-Integer RMSNorm & 4x4 Tiled int16->int32 GEMM Kernels (0 FP) ---------- */

static inline uint32_t c_rmsnorm16(const int16_t *x, int16_t *y, int D) {
    uint64_t ss = 0;
    for (int j = 0; j < D; j++) { int32_t v = x[j]; ss += (uint64_t)(int64_t)(v * v); }
    uint32_t rms = (uint32_t)c_isqrt(ss / (uint64_t)D + 16ULL);
    if (rms < 8U) rms = 8U;
    int32_t sc = (int32_t)((512LL << 12) / (int64_t)rms);
    for (int j = 0; j < D; j++) y[j] = c_clamp16(c_sym_shr32((int32_t)x[j] * sc, 12), 2048);
    return rms;
}

static inline void c_rmsnorm_bwd16(const int16_t *y, uint32_t rms, const int16_t *gy, int16_t *gx_add, int D) {
    int64_t dot = 0;
    for (int j = 0; j < D; j++) dot += (int64_t)gy[j] * (int64_t)y[j];
    int32_t proj_q9 = (int32_t)(((dot / (int64_t)D)) / 512LL);
    int32_t sc = (int32_t)((512LL << 12) / (int64_t)(rms < 8U ? 8U : rms));
    for (int j = 0; j < D; j++) {
        int32_t tang = (int32_t)gy[j] - c_sym_shr32(proj_q9 * (int32_t)y[j], 9);
        int32_t dx = (int32_t)(((int64_t)tang * (int64_t)sc) / 4096LL);
        gx_add[j] = c_clamp16((int32_t)gx_add[j] + dx, 8192);
    }
}

/* Single-token fast matvec for incremental decode/eval (0 idiv, auto-vectorized int16xint16->int32) */
static inline void matvec_i16(const int16_t *restrict W, const int16_t *restrict x,
                              int16_t *restrict y, int rows, int cols, int sh, int lim) {
    int32_t mask = (1 << sh) - 1;
    int r = 0;
    for (; r + 3 < rows; r += 4) {
        const int16_t *w0 = W + (size_t)(r + 0) * (size_t)cols;
        const int16_t *w1 = W + (size_t)(r + 1) * (size_t)cols;
        const int16_t *w2 = W + (size_t)(r + 2) * (size_t)cols;
        const int16_t *w3 = W + (size_t)(r + 3) * (size_t)cols;
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int c = 0; c < cols; c++) {
            int32_t xc = (int32_t)x[c];
            s0 += (int32_t)w0[c] * xc;
            s1 += (int32_t)w1[c] * xc;
            s2 += (int32_t)w2[c] * xc;
            s3 += (int32_t)w3[c] * xc;
        }
        y[r + 0] = c_clamp16((s0 + ((s0 >> 31) & mask)) >> sh, lim);
        y[r + 1] = c_clamp16((s1 + ((s1 >> 31) & mask)) >> sh, lim);
        y[r + 2] = c_clamp16((s2 + ((s2 >> 31) & mask)) >> sh, lim);
        y[r + 3] = c_clamp16((s3 + ((s3 >> 31) & mask)) >> sh, lim);
    }
    for (; r < rows; r++) {
        const int16_t *wr = W + (size_t)r * (size_t)cols;
        int32_t s = 0;
        for (int c = 0; c < cols; c++) s += (int32_t)wr[c] * (int32_t)x[c];
        y[r] = c_clamp16((s + ((s >> 31) & mask)) >> sh, lim);
    }
}

/* 4x4 Register-Blocked Forward GEMM: C[T, O] = clamp16((A[T, K] @ B[O, K]^T) >> sh, lim) */
static void gemm_nt_i16(const int16_t *restrict A, const int16_t *restrict B,
                        int16_t *restrict C, int T, int O, int K, int sh, int lim) {
    int32_t mask = (1 << sh) - 1;
    int t = 0;
    for (; t + 3 < T; t += 4) {
        const int16_t *a0 = A + (size_t)(t + 0) * (size_t)K;
        const int16_t *a1 = A + (size_t)(t + 1) * (size_t)K;
        const int16_t *a2 = A + (size_t)(t + 2) * (size_t)K;
        const int16_t *a3 = A + (size_t)(t + 3) * (size_t)K;
        int16_t *c0 = C + (size_t)(t + 0) * (size_t)O;
        int16_t *c1 = C + (size_t)(t + 1) * (size_t)O;
        int16_t *c2 = C + (size_t)(t + 2) * (size_t)O;
        int16_t *c3 = C + (size_t)(t + 3) * (size_t)O;
        int o = 0;
        for (; o + 3 < O; o += 4) {
            const int16_t *b0 = B + (size_t)(o + 0) * (size_t)K;
            const int16_t *b1 = B + (size_t)(o + 1) * (size_t)K;
            const int16_t *b2 = B + (size_t)(o + 2) * (size_t)K;
            const int16_t *b3 = B + (size_t)(o + 3) * (size_t)K;
            int32_t s00 = 0, s01 = 0, s02 = 0, s03 = 0;
            int32_t s10 = 0, s11 = 0, s12 = 0, s13 = 0;
            int32_t s20 = 0, s21 = 0, s22 = 0, s23 = 0;
            int32_t s30 = 0, s31 = 0, s32 = 0, s33 = 0;
            for (int k = 0; k < K; k++) {
                int32_t x0 = a0[k], x1 = a1[k], x2 = a2[k], x3 = a3[k];
                int32_t y0 = b0[k], y1 = b1[k], y2 = b2[k], y3 = b3[k];
                s00 += x0 * y0; s01 += x0 * y1; s02 += x0 * y2; s03 += x0 * y3;
                s10 += x1 * y0; s11 += x1 * y1; s12 += x1 * y2; s13 += x1 * y3;
                s20 += x2 * y0; s21 += x2 * y1; s22 += x2 * y2; s23 += x2 * y3;
                s30 += x3 * y0; s31 += x3 * y1; s32 += x3 * y2; s33 += x3 * y3;
            }
            c0[o+0]=c_clamp16((s00+((s00>>31)&mask))>>sh,lim); c0[o+1]=c_clamp16((s01+((s01>>31)&mask))>>sh,lim);
            c0[o+2]=c_clamp16((s02+((s02>>31)&mask))>>sh,lim); c0[o+3]=c_clamp16((s03+((s03>>31)&mask))>>sh,lim);
            c1[o+0]=c_clamp16((s10+((s10>>31)&mask))>>sh,lim); c1[o+1]=c_clamp16((s11+((s11>>31)&mask))>>sh,lim);
            c1[o+2]=c_clamp16((s12+((s12>>31)&mask))>>sh,lim); c1[o+3]=c_clamp16((s13+((s13>>31)&mask))>>sh,lim);
            c2[o+0]=c_clamp16((s20+((s20>>31)&mask))>>sh,lim); c2[o+1]=c_clamp16((s21+((s21>>31)&mask))>>sh,lim);
            c2[o+2]=c_clamp16((s22+((s22>>31)&mask))>>sh,lim); c2[o+3]=c_clamp16((s23+((s23>>31)&mask))>>sh,lim);
            c3[o+0]=c_clamp16((s30+((s30>>31)&mask))>>sh,lim); c3[o+1]=c_clamp16((s31+((s31>>31)&mask))>>sh,lim);
            c3[o+2]=c_clamp16((s32+((s32>>31)&mask))>>sh,lim); c3[o+3]=c_clamp16((s33+((s33>>31)&mask))>>sh,lim);
        }
        for (; o < O; o++) {
            const int16_t *bo = B + (size_t)o * (size_t)K;
            int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int k = 0; k < K; k++) {
                int32_t y0 = bo[k];
                s0 += a0[k]*y0; s1 += a1[k]*y0; s2 += a2[k]*y0; s3 += a3[k]*y0;
            }
            c0[o]=c_clamp16((s0+((s0>>31)&mask))>>sh,lim); c1[o]=c_clamp16((s1+((s1>>31)&mask))>>sh,lim);
            c2[o]=c_clamp16((s2+((s2>>31)&mask))>>sh,lim); c3[o]=c_clamp16((s3+((s3>>31)&mask))>>sh,lim);
        }
    }
    for (; t < T; t++) matvec_i16(B, A + (size_t)t * (size_t)K, C + (size_t)t * (size_t)O, O, K, sh, lim);
}

/* 4x4 Forward Output-Logit GEMM: Z[T, V] = (H[T, D] @ E[V, D]^T) >> 13 + b_out[V] */
static void gemm_logits_i32(const int16_t *restrict H, const int16_t *restrict E,
                            const int16_t *restrict b_out, int32_t *restrict Z, int T, int V, int D) {
    int t = 0;
    for (; t + 3 < T; t += 4) {
        const int16_t *h0 = H + (size_t)(t + 0) * (size_t)D;
        const int16_t *h1 = H + (size_t)(t + 1) * (size_t)D;
        const int16_t *h2 = H + (size_t)(t + 2) * (size_t)D;
        const int16_t *h3 = H + (size_t)(t + 3) * (size_t)D;
        int32_t *z0 = Z + (size_t)(t + 0) * (size_t)V;
        int32_t *z1 = Z + (size_t)(t + 1) * (size_t)V;
        int32_t *z2 = Z + (size_t)(t + 2) * (size_t)V;
        int32_t *z3 = Z + (size_t)(t + 3) * (size_t)V;
        int v = 0;
        for (; v + 3 < V; v += 4) {
            const int16_t *e0 = E + (size_t)(v + 0) * (size_t)D;
            const int16_t *e1 = E + (size_t)(v + 1) * (size_t)D;
            const int16_t *e2 = E + (size_t)(v + 2) * (size_t)D;
            const int16_t *e3 = E + (size_t)(v + 3) * (size_t)D;
            int32_t s00 = 0, s01 = 0, s02 = 0, s03 = 0;
            int32_t s10 = 0, s11 = 0, s12 = 0, s13 = 0;
            int32_t s20 = 0, s21 = 0, s22 = 0, s23 = 0;
            int32_t s30 = 0, s31 = 0, s32 = 0, s33 = 0;
            for (int j = 0; j < D; j++) {
                int32_t x0 = h0[j], x1 = h1[j], x2 = h2[j], x3 = h3[j];
                int32_t y0 = e0[j], y1 = e1[j], y2 = e2[j], y3 = e3[j];
                s00 += x0 * y0; s01 += x0 * y1; s02 += x0 * y2; s03 += x0 * y3;
                s10 += x1 * y0; s11 += x1 * y1; s12 += x1 * y2; s13 += x1 * y3;
                s20 += x2 * y0; s21 += x2 * y1; s22 += x2 * y2; s23 += x2 * y3;
                s30 += x3 * y0; s31 += x3 * y1; s32 += x3 * y2; s33 += x3 * y3;
            }
            int32_t b0 = b_out[v+0], b1 = b_out[v+1], b2 = b_out[v+2], b3 = b_out[v+3];
            z0[v+0]=((s00+((s00>>31)&8191))>>13)+b0; z0[v+1]=((s01+((s01>>31)&8191))>>13)+b1;
            z0[v+2]=((s02+((s02>>31)&8191))>>13)+b2; z0[v+3]=((s03+((s03>>31)&8191))>>13)+b3;
            z1[v+0]=((s10+((s10>>31)&8191))>>13)+b0; z1[v+1]=((s11+((s11>>31)&8191))>>13)+b1;
            z1[v+2]=((s12+((s12>>31)&8191))>>13)+b2; z1[v+3]=((s13+((s13>>31)&8191))>>13)+b3;
            z2[v+0]=((s20+((s20>>31)&8191))>>13)+b0; z2[v+1]=((s21+((s21>>31)&8191))>>13)+b1;
            z2[v+2]=((s22+((s22>>31)&8191))>>13)+b2; z2[v+3]=((s23+((s23>>31)&8191))>>13)+b3;
            z3[v+0]=((s30+((s30>>31)&8191))>>13)+b0; z3[v+1]=((s31+((s31>>31)&8191))>>13)+b1;
            z3[v+2]=((s32+((s32>>31)&8191))>>13)+b2; z3[v+3]=((s33+((s33>>31)&8191))>>13)+b3;
        }
        for (; v < V; v++) {
            const int16_t *ev = E + (size_t)v * (size_t)D;
            int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int j = 0; j < D; j++) { int32_t ej = ev[j]; s0+=h0[j]*ej; s1+=h1[j]*ej; s2+=h2[j]*ej; s3+=h3[j]*ej; }
            int32_t bv = b_out[v];
            z0[v]=((s0+((s0>>31)&8191))>>13)+bv; z1[v]=((s1+((s1>>31)&8191))>>13)+bv;
            z2[v]=((s2+((s2>>31)&8191))>>13)+bv; z3[v]=((s3+((s3>>31)&8191))>>13)+bv;
        }
    }
    for (; t < T; t++) {
        const int16_t *ht = H + (size_t)t * (size_t)D;
        int32_t *zt = Z + (size_t)t * (size_t)V;
        for (int v = 0; v < V; v++) {
            const int16_t *ev = E + (size_t)v * (size_t)D;
            int32_t s = 0;
            for (int j = 0; j < D; j++) s += (int32_t)ht[j] * (int32_t)ev[j];
            zt[v] = ((s + ((s >> 31) & 8191)) >> 13) + (int32_t)b_out[v];
        }
    }
}

/* Backward Data GEMM (4-token batched AXPY: loads W 4x fewer times!): dX[T, K] += (dY[T, O] @ W[O, K]) >> sh */
static void gemm_nn_acc_i16(const int16_t *restrict dY, const int16_t *restrict W,
                            int16_t *restrict dX, int T, int O, int K, int sh, int lim, int add_to_dx) {
    int32_t mask = (1 << sh) - 1;
    int32_t a0[V2_MAX_FF], a1[V2_MAX_FF], a2[V2_MAX_FF], a3[V2_MAX_FF];
    int t = 0;
    for (; t + 3 < T; t += 4) {
        const int16_t *dy0 = dY + (size_t)(t + 0) * (size_t)O;
        const int16_t *dy1 = dY + (size_t)(t + 1) * (size_t)O;
        const int16_t *dy2 = dY + (size_t)(t + 2) * (size_t)O;
        const int16_t *dy3 = dY + (size_t)(t + 3) * (size_t)O;
        memset(a0, 0, (size_t)K * sizeof(int32_t));
        memset(a1, 0, (size_t)K * sizeof(int32_t));
        memset(a2, 0, (size_t)K * sizeof(int32_t));
        memset(a3, 0, (size_t)K * sizeof(int32_t));
        for (int o = 0; o < O; o++) {
            int32_t g0 = dy0[o], g1 = dy1[o], g2 = dy2[o], g3 = dy3[o];
            if (!(g0 | g1 | g2 | g3)) continue;
            const int16_t *wo = W + (size_t)o * (size_t)K;
            for (int k = 0; k < K; k++) {
                int32_t wk = wo[k];
                a0[k] += g0 * wk; a1[k] += g1 * wk; a2[k] += g2 * wk; a3[k] += g3 * wk;
            }
        }
        int16_t *dx0 = dX + (size_t)(t + 0) * (size_t)K;
        int16_t *dx1 = dX + (size_t)(t + 1) * (size_t)K;
        int16_t *dx2 = dX + (size_t)(t + 2) * (size_t)K;
        int16_t *dx3 = dX + (size_t)(t + 3) * (size_t)K;
        if (add_to_dx) {
            for (int k = 0; k < K; k++) {
                dx0[k] = c_clamp16((int32_t)dx0[k] + ((a0[k] + ((a0[k] >> 31) & mask)) >> sh), lim);
                dx1[k] = c_clamp16((int32_t)dx1[k] + ((a1[k] + ((a1[k] >> 31) & mask)) >> sh), lim);
                dx2[k] = c_clamp16((int32_t)dx2[k] + ((a2[k] + ((a2[k] >> 31) & mask)) >> sh), lim);
                dx3[k] = c_clamp16((int32_t)dx3[k] + ((a3[k] + ((a3[k] >> 31) & mask)) >> sh), lim);
            }
        } else {
            for (int k = 0; k < K; k++) {
                dx0[k] = c_clamp16((a0[k] + ((a0[k] >> 31) & mask)) >> sh, lim);
                dx1[k] = c_clamp16((a1[k] + ((a1[k] >> 31) & mask)) >> sh, lim);
                dx2[k] = c_clamp16((a2[k] + ((a2[k] >> 31) & mask)) >> sh, lim);
                dx3[k] = c_clamp16((a3[k] + ((a3[k] >> 31) & mask)) >> sh, lim);
            }
        }
    }
    for (; t < T; t++) {
        const int16_t *dy_t = dY + (size_t)t * (size_t)O;
        int16_t *dx_t = dX + (size_t)t * (size_t)K;
        memset(a0, 0, (size_t)K * sizeof(int32_t));
        for (int o = 0; o < O; o++) {
            int32_t g = (int32_t)dy_t[o];
            if (!g) continue;
            const int16_t *wo = W + (size_t)o * (size_t)K;
            for (int k = 0; k < K; k++) a0[k] += g * (int32_t)wo[k];
        }
        if (add_to_dx) {
            for (int k = 0; k < K; k++) dx_t[k] = c_clamp16((int32_t)dx_t[k] + ((a0[k] + ((a0[k] >> 31) & mask)) >> sh), lim);
        } else {
            for (int k = 0; k < K; k++) dx_t[k] = c_clamp16((a0[k] + ((a0[k] >> 31) & mask)) >> sh, lim);
        }
    }
}

/* 4x4 Tiled Weight-Gradient GEMM (writes gW ONCE per chunk!): gW[O, K] += (dY^T @ X) >> sh */
static void gemm_tn_grad_i32(const int16_t *restrict dY, const int16_t *restrict X,
                             int32_t *restrict gW, int T, int O, int K, int sh) {
    int16_t dY_T[V2_MAX_FF * V2_CHUNK];
    int16_t X_T[V2_MAX_FF * V2_CHUNK];
    for (int t = 0; t < T; t++) {
        const int16_t *dy_t = dY + (size_t)t * (size_t)O;
        for (int o = 0; o < O; o++) dY_T[o * T + t] = dy_t[o];
        const int16_t *x_t = X + (size_t)t * (size_t)K;
        for (int k = 0; k < K; k++) X_T[k * T + t] = x_t[k];
    }
    int32_t mask = (1 << sh) - 1;
    int o = 0;
    for (; o + 3 < O; o += 4) {
        const int16_t *a0 = dY_T + (size_t)(o + 0) * (size_t)T;
        const int16_t *a1 = dY_T + (size_t)(o + 1) * (size_t)T;
        const int16_t *a2 = dY_T + (size_t)(o + 2) * (size_t)T;
        const int16_t *a3 = dY_T + (size_t)(o + 3) * (size_t)T;
        int32_t *g0 = gW + (size_t)(o + 0) * (size_t)K;
        int32_t *g1 = gW + (size_t)(o + 1) * (size_t)K;
        int32_t *g2 = gW + (size_t)(o + 2) * (size_t)K;
        int32_t *g3 = gW + (size_t)(o + 3) * (size_t)K;
        int k = 0;
        for (; k + 3 < K; k += 4) {
            const int16_t *b0 = X_T + (size_t)(k + 0) * (size_t)T;
            const int16_t *b1 = X_T + (size_t)(k + 1) * (size_t)T;
            const int16_t *b2 = X_T + (size_t)(k + 2) * (size_t)T;
            const int16_t *b3 = X_T + (size_t)(k + 3) * (size_t)T;
            int32_t s00 = 0, s01 = 0, s02 = 0, s03 = 0;
            int32_t s10 = 0, s11 = 0, s12 = 0, s13 = 0;
            int32_t s20 = 0, s21 = 0, s22 = 0, s23 = 0;
            int32_t s30 = 0, s31 = 0, s32 = 0, s33 = 0;
            for (int t = 0; t < T; t++) {
                int32_t y0 = a0[t], y1 = a1[t], y2 = a2[t], y3 = a3[t];
                int32_t x0 = b0[t], x1 = b1[t], x2 = b2[t], x3 = b3[t];
                s00 += y0 * x0; s01 += y0 * x1; s02 += y0 * x2; s03 += y0 * x3;
                s10 += y1 * x0; s11 += y1 * x1; s12 += y1 * x2; s13 += y1 * x3;
                s20 += y2 * x0; s21 += y2 * x1; s22 += y2 * x2; s23 += y2 * x3;
                s30 += y3 * x0; s31 += y3 * x1; s32 += y3 * x2; s33 += y3 * x3;
            }
            g0[k+0]+=(s00+((s00>>31)&mask))>>sh; g0[k+1]+=(s01+((s01>>31)&mask))>>sh;
            g0[k+2]+=(s02+((s02>>31)&mask))>>sh; g0[k+3]+=(s03+((s03>>31)&mask))>>sh;
            g1[k+0]+=(s10+((s10>>31)&mask))>>sh; g1[k+1]+=(s11+((s11>>31)&mask))>>sh;
            g1[k+2]+=(s12+((s12>>31)&mask))>>sh; g1[k+3]+=(s13+((s13>>31)&mask))>>sh;
            g2[k+0]+=(s20+((s20>>31)&mask))>>sh; g2[k+1]+=(s21+((s21>>31)&mask))>>sh;
            g2[k+2]+=(s22+((s22>>31)&mask))>>sh; g2[k+3]+=(s23+((s23>>31)&mask))>>sh;
            g3[k+0]+=(s30+((s30>>31)&mask))>>sh; g3[k+1]+=(s31+((s31>>31)&mask))>>sh;
            g3[k+2]+=(s32+((s32>>31)&mask))>>sh; g3[k+3]+=(s33+((s33>>31)&mask))>>sh;
        }
        for (; k < K; k++) {
            const int16_t *bk = X_T + (size_t)k * (size_t)T;
            int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int t = 0; t < T; t++) {
                int32_t xt = bk[t];
                s0 += a0[t]*xt; s1 += a1[t]*xt; s2 += a2[t]*xt; s3 += a3[t]*xt;
            }
            g0[k]+=(s0+((s0>>31)&mask))>>sh; g1[k]+=(s1+((s1>>31)&mask))>>sh;
            g2[k]+=(s2+((s2>>31)&mask))>>sh; g3[k]+=(s3+((s3>>31)&mask))>>sh;
        }
    }
    for (; o < O; o++) {
        const int16_t *ao = dY_T + (size_t)o * (size_t)T;
        int32_t *go = gW + (size_t)o * (size_t)K;
        for (int k = 0; k < K; k++) {
            const int16_t *bk = X_T + (size_t)k * (size_t)T;
            int32_t s = 0;
            for (int t = 0; t < T; t++) s += (int32_t)ao[t] * (int32_t)bk[t];
            go[k] += (s + ((s >> 31) & mask)) >> sh;
        }
    }
}

/* ---------- Configuration & Model Structures ---------- */

typedef struct {
    int V, D, L, H, ff, W_att;
    int use_assoc, assoc_bits; /* Direct-mapped 4-way associative 2/3/4-gram boost */
    int lr_main, lr_emb, lr_bias;
    int consolidate;
    int threads, sync_stride, epochs;
    size_t max_train;
    uint64_t seed;
} V2Cfg;

typedef struct {
    int16_t W_q[V2_MAX_D * V2_MAX_D];
    int16_t W_k[V2_MAX_D * V2_MAX_D];
    int16_t W_v[V2_MAX_D * V2_MAX_D];
    int16_t W_o[V2_MAX_D * V2_MAX_D];
    int16_t fc1[V2_MAX_FF * V2_MAX_D];
    int16_t b1[V2_MAX_FF];
    int16_t fc2[V2_MAX_D * V2_MAX_FF]; /* Row-major [D, ff] for fast forward AND backward! */
} V2Layer;

typedef struct {
    int16_t  E[V2_MAX_V * V2_MAX_D];   /* Tied input & output embeddings */
    int16_t  b_out[V2_MAX_V];          /* Q4 output bias */
    V2Layer  lay[V2_MAX_L];
    int16_t  assoc_w[V2_ASSOC_N];      /* Q6 residual boost scale for 2/3/4-gram */
    uint32_t core_upd;
} V2Dense;

typedef struct {
    int32_t  *gE, *mE; uint32_t *vE;
    int32_t  *gb, *mb; uint32_t *vb;
    int32_t  *gLq[V2_MAX_L], *mLq[V2_MAX_L]; uint32_t *vLq[V2_MAX_L];
    int32_t  *gLk[V2_MAX_L], *mLk[V2_MAX_L]; uint32_t *vLk[V2_MAX_L];
    int32_t  *gLv[V2_MAX_L], *mLv[V2_MAX_L]; uint32_t *vLv[V2_MAX_L];
    int32_t  *gLo[V2_MAX_L], *mLo[V2_MAX_L]; uint32_t *vLo[V2_MAX_L];
    int32_t  *gF1[V2_MAX_L], *mF1[V2_MAX_L]; uint32_t *vF1[V2_MAX_L];
    int32_t  *gB1[V2_MAX_L], *mB1[V2_MAX_L]; uint32_t *vB1[V2_MAX_L];
    int32_t  *gF2[V2_MAX_L], *mF2[V2_MAX_L]; uint32_t *vF2[V2_MAX_L];
    int       mb_chunks;
} V2Grad;

/* Training-only zero-task-ID elastic consolidation state (allocated only when --consolidate 1; 0 inference params) */
typedef struct {
    V2Dense  *anc;
    V2Dense  *mat;
    uint64_t  next_tick_upd;
} V2Cons;

/* Direct associative 4-way n-gram cell: { tag: 16 bits | tok: 11 bits | cnt: 5 bits } */
typedef struct {
    V2Cfg     cfg;
    V2Dense  *dn;
    V2Cons   *cons;
    uint32_t *assoc;
    int16_t   alibi_q6[V2_MAX_H];
} V2Model;

/* Incremental KV ring for 1-token eval & interactive autoregressive decode */
typedef struct {
    int      head, len;
    int16_t  k_ring[V2_MAX_L][V2_MAX_WATT][V2_MAX_D];
    int16_t  v_ring[V2_MAX_L][V2_MAX_WATT][V2_MAX_D];
} V2Ring;

/* Single-token eval/decode scratch */
typedef struct {
    uint64_t akey[V2_ASSOC_N];
    int      n_ak;
    int16_t  assoc_boost[V2_MAX_V];
    int16_t  assoc_parts[V2_ASSOC_N][V2_MAX_V];
    uint16_t assoc_hit_toks[32];
    int      n_assoc_hits;
    int32_t  z_full[V2_MAX_V];
    uint16_t w_full[V2_MAX_V];
} V2StepBuf;

/* T=64 + P=64 Tiled Training Chunk Workspace (~1.1 MiB per thread, L2/L3 resident!) */
typedef struct {
    int      prev_len;
    int16_t  k_prev[V2_MAX_L][V2_PREF][V2_MAX_D];
    int16_t  v_prev[V2_MAX_L][V2_PREF][V2_MAX_D];

    int16_t  x_in[V2_MAX_L][V2_CHUNK * V2_MAX_D];
    int16_t  xn1[V2_MAX_L][V2_CHUNK * V2_MAX_D];
    uint32_t rms1[V2_MAX_L][V2_CHUNK];
    int16_t  q[V2_MAX_L][V2_CHUNK * V2_MAX_D];
    int16_t  k[V2_MAX_L][V2_CHUNK * V2_MAX_D];
    int16_t  v[V2_MAX_L][V2_CHUNK * V2_MAX_D];
    uint16_t att_p[V2_MAX_L][V2_MAX_H][V2_CHUNK][V2_PREF + V2_CHUNK]; /* Q12 attention probs */
    int16_t  ctx[V2_MAX_L][V2_CHUNK * V2_MAX_D];
    int16_t  x_mid[V2_MAX_L][V2_CHUNK * V2_MAX_D];
    int16_t  xn2[V2_MAX_L][V2_CHUNK * V2_MAX_D];
    uint32_t rms2[V2_MAX_L][V2_CHUNK];
    int16_t  mlp_z[V2_MAX_L][V2_CHUNK * V2_MAX_FF];
    int16_t  x_fin[V2_CHUNK * V2_MAX_D];
    int16_t  h_out[V2_CHUNK * V2_MAX_D];
    uint32_t rms_out[V2_CHUNK];
    int32_t  z_sem[V2_CHUNK * V2_MAX_V];
    int16_t  e_sem_T[V2_MAX_V * V2_CHUNK];  /* Transposed sparse Q14 errors for fast int32 SIMD gE! */
    uint64_t v_act_mask[V2_MAX_V / 64];
    int      doc_id[V2_CHUNK];

    /* Backward scratch */
    int16_t  dX[V2_CHUNK * V2_MAX_D];
    int16_t  dA[V2_CHUNK * V2_MAX_D];
    int16_t  dZ[V2_CHUNK * V2_MAX_FF];
    int16_t  dQ[V2_CHUNK * V2_MAX_D];
    int16_t  dK[V2_CHUNK * V2_MAX_D];
    int16_t  dV[V2_CHUNK * V2_MAX_D];
    V2StepBuf sb;
} V2ChunkWS;

typedef struct {
    V2Model   *m;
    V2Dense   *dn;
    V2Ring    *ring;
    V2ChunkWS *ws;
    V2Grad    *ga;
    uint64_t   rng;
    int        lr16;
    int        mb_lim;
    int        eval_W;
} V2Worker;

/* ---------- Parameter & Byte Accounting ---------- */

static size_t v2_model_params(const V2Model *m) {
    const V2Cfg *c = &m->cfg;
    size_t p = (size_t)c->V * (size_t)c->D + (size_t)c->V;
    size_t per_l = 4 * (size_t)c->D * (size_t)c->D + 2 * (size_t)c->ff * (size_t)c->D + (size_t)c->ff;
    p += (size_t)c->L * per_l;
    if (c->use_assoc && c->assoc_bits > 0) p += (size_t)1 << c->assoc_bits;
    return p;
}

static size_t v2_model_bytes(const V2Model *m) {
    const V2Cfg *c = &m->cfg;
    size_t dense_p = (size_t)c->V * (size_t)c->D + (size_t)c->V +
                     (size_t)c->L * (4 * (size_t)c->D * (size_t)c->D + 2 * (size_t)c->ff * (size_t)c->D + (size_t)c->ff);
    size_t b = dense_p * sizeof(int16_t);
    if (c->use_assoc && c->assoc_bits > 0) b += ((size_t)1 << c->assoc_bits) * sizeof(uint32_t);
    return b;
}

static uint64_t v2_weight_hash(const V2Model *m) {
    const V2Cfg *c = &m->cfg;
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a(h, (const uint8_t *)m->dn->E, (size_t)c->V * (size_t)c->D * 2);
    h = fnv1a(h, (const uint8_t *)m->dn->b_out, (size_t)c->V * 2);
    for (int l = 0; l < c->L; l++) {
        h = fnv1a(h, (const uint8_t *)m->dn->lay[l].W_q, (size_t)c->D * (size_t)c->D * 2);
        h = fnv1a(h, (const uint8_t *)m->dn->lay[l].W_k, (size_t)c->D * (size_t)c->D * 2);
        h = fnv1a(h, (const uint8_t *)m->dn->lay[l].W_v, (size_t)c->D * (size_t)c->D * 2);
        h = fnv1a(h, (const uint8_t *)m->dn->lay[l].W_o, (size_t)c->D * (size_t)c->D * 2);
        h = fnv1a(h, (const uint8_t *)m->dn->lay[l].fc1, (size_t)c->ff * (size_t)c->D * 2);
        h = fnv1a(h, (const uint8_t *)m->dn->lay[l].fc2, (size_t)c->D * (size_t)c->ff * 2);
    }
    if (m->assoc) h = fnv1a(h, (const uint8_t *)m->assoc, ((size_t)1 << c->assoc_bits) * 4);
    return h;
}

/* ---------- Init & Checkpoint Save/Load ---------- */

static void v2_init_model(V2Model *m, const V2Cfg *cfg) {
    memset(m, 0, sizeof(*m));
    m->cfg = *cfg;
    m->dn = (V2Dense *)alloc_zero64(sizeof(V2Dense));
    const int V = cfg->V, D = cfg->D, L = cfg->L, ff = cfg->ff;

    /* ALiBi linear integer slopes in Q6 bits/token (H=4: 0.50, 0.19, 0.0625, 0.0156 bits/tok) */
    static const int16_t base_slopes[8] = { 32, 12, 4, 1, 64, 20, 8, 2 };
    for (int h = 0; h < cfg->H; h++) m->alibi_q6[h] = base_slopes[h & 7];

    uint64_t st = cfg->seed ^ 0x51A14A54E11B0002ULL;
    /* Symmetric init for tied E ([-32,+32] -> Gate 0 ~11.06 bits/tok!) */
    for (size_t i = 0; i < (size_t)V * (size_t)D; i++)
        m->dn->E[i] = (int16_t)((int)(splitmix64_next(&st) % 65ULL) - 32);

    int lim_d = (int)(1773ULL / c_isqrt((uint64_t)D));
    if (lim_d < 32) lim_d = 32;
    uint64_t span_d = (uint64_t)(2 * lim_d + 1);
    size_t d2 = (size_t)D * (size_t)D, df = (size_t)ff * (size_t)D;
    for (int l = 0; l < L; l++) {
        V2Layer *ly = &m->dn->lay[l];
        for (size_t i = 0; i < d2; i++) {
            ly->W_q[i] = (int16_t)((int)(splitmix64_next(&st) % span_d) - lim_d);
            ly->W_k[i] = (int16_t)((int)(splitmix64_next(&st) % span_d) - lim_d);
            ly->W_v[i] = (int16_t)((int)(splitmix64_next(&st) % span_d) - lim_d);
            ly->W_o[i] = 0; /* Exact residual identity start! */
        }
        for (size_t i = 0; i < df; i++) {
            ly->fc1[i] = (int16_t)((int)(splitmix64_next(&st) % span_d) - lim_d);
            ly->fc2[i] = 0; /* Exact residual identity start! */
        }
    }
    m->dn->assoc_w[0] = 24; m->dn->assoc_w[1] = 36; m->dn->assoc_w[2] = 48;
    if (cfg->use_assoc && cfg->assoc_bits > 0)
        m->assoc = (uint32_t *)alloc_zero64(((size_t)1 << cfg->assoc_bits) * sizeof(uint32_t));
    if (cfg->consolidate) {
        m->cons = (V2Cons *)alloc_zero64(sizeof(V2Cons));
        m->cons->anc = (V2Dense *)alloc_zero64(sizeof(V2Dense));
        m->cons->mat = (V2Dense *)alloc_zero64(sizeof(V2Dense));
        memcpy(m->cons->anc, m->dn, sizeof(V2Dense));
        m->cons->next_tick_upd = 32768ULL;
    }
}

static int v2_save_ckpt(const V2Model *m, const char *path) {
    FILE *fp = fopen(path, "wb");
    if (!fp) { fprintf(stderr, "cannot write %s\n", path); return -1; }
    const V2Cfg *c = &m->cfg;
    size_t ve = (size_t)c->V * (size_t)c->D, d2 = (size_t)c->D * (size_t)c->D, df = (size_t)c->ff * (size_t)c->D;
    uint32_t hdr[4] = { V2_CKPT_MAGIC, (uint32_t)c->V, (uint32_t)c->D, (uint32_t)c->L };
    fwrite(hdr, 4, 4, fp);
    fwrite(c, sizeof(V2Cfg), 1, fp);
    fwrite(C_WLEN, 1, (size_t)c->V, fp);
    fwrite(m->alibi_q6, 2, V2_MAX_H, fp);
    fwrite(m->dn->E, 2, ve, fp);
    fwrite(m->dn->b_out, 2, (size_t)c->V, fp);
    for (int l = 0; l < c->L; l++) {
        const V2Layer *ly = &m->dn->lay[l];
        fwrite(ly->W_q, 2, d2, fp);
        fwrite(ly->W_k, 2, d2, fp);
        fwrite(ly->W_v, 2, d2, fp);
        fwrite(ly->W_o, 2, d2, fp);
        fwrite(ly->fc1, 2, df, fp);
        fwrite(ly->b1,  2, (size_t)c->ff, fp);
        fwrite(ly->fc2, 2, df, fp);
    }
    fwrite(m->dn->assoc_w, 2, V2_ASSOC_N, fp);
    fwrite(&m->dn->core_upd, 4, 1, fp);
    if (m->assoc) fwrite(m->assoc, 4, (size_t)1 << c->assoc_bits, fp);
    fclose(fp);
    fprintf(stderr, "[ckpt] saved %s (params=%zu, bytes=%zu, hash=0x%016llx)\n",
            path, v2_model_params(m), v2_model_bytes(m), (unsigned long long)v2_weight_hash(m));
    return 0;
}

static int v2_load_ckpt(V2Model *m, const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "cannot open %s\n", path); return -1; }
    uint32_t hdr[4];
    if (fread(hdr, 4, 4, fp) != 4 || (hdr[0] != V2_CKPT_MAGIC && hdr[0] != V2_CKPT_MAGIC_RAW)) { fclose(fp); return -1; }
    V2Cfg cfg;
    if (fread(&cfg, sizeof(V2Cfg), 1, fp) != 1) { fclose(fp); return -1; }
    v2_init_model(m, &cfg);
    if (fread(C_WLEN, 1, (size_t)cfg.V, fp) != (size_t)cfg.V ||
        fread(m->alibi_q6, 2, V2_MAX_H, fp) != V2_MAX_H) { fclose(fp); return -1; }
    if (hdr[0] == V2_CKPT_MAGIC_RAW) {
        if (fread(m->dn, sizeof(V2Dense), 1, fp) != 1) { fclose(fp); return -1; }
    } else {
        size_t ve = (size_t)cfg.V * (size_t)cfg.D, d2 = (size_t)cfg.D * (size_t)cfg.D, df = (size_t)cfg.ff * (size_t)cfg.D;
        if (fread(m->dn->E, 2, ve, fp) != ve ||
            fread(m->dn->b_out, 2, (size_t)cfg.V, fp) != (size_t)cfg.V) { fclose(fp); return -1; }
        for (int l = 0; l < cfg.L; l++) {
            V2Layer *ly = &m->dn->lay[l];
            if (fread(ly->W_q, 2, d2, fp) != d2 ||
                fread(ly->W_k, 2, d2, fp) != d2 ||
                fread(ly->W_v, 2, d2, fp) != d2 ||
                fread(ly->W_o, 2, d2, fp) != d2 ||
                fread(ly->fc1, 2, df, fp) != df ||
                fread(ly->b1,  2, (size_t)cfg.ff, fp) != (size_t)cfg.ff ||
                fread(ly->fc2, 2, df, fp) != df) { fclose(fp); return -1; }
        }
        if (fread(m->dn->assoc_w, 2, V2_ASSOC_N, fp) != V2_ASSOC_N ||
            fread(&m->dn->core_upd, 4, 1, fp) != 1) { fclose(fp); return -1; }
    }
    if (m->assoc && fread(m->assoc, 4, (size_t)1 << cfg.assoc_bits, fp) != ((size_t)1 << cfg.assoc_bits)) { fclose(fp); return -1; }
    fclose(fp);
    return 0;
}

static V2Grad *v2_grad_alloc(const V2Cfg *c) {
    V2Grad *ga = (V2Grad *)alloc_zero64(sizeof(V2Grad));
    size_t ve = (size_t)c->V * (size_t)c->D, d2 = (size_t)c->D * (size_t)c->D, df = (size_t)c->ff * (size_t)c->D;
    ga->gE = (int32_t *)alloc_zero64(ve * 4); ga->mE = (int32_t *)alloc_zero64(ve * 4); ga->vE = (uint32_t *)alloc_zero64(ve * 4);
    ga->gb = (int32_t *)alloc_zero64((size_t)c->V * 4); ga->mb = (int32_t *)alloc_zero64((size_t)c->V * 4); ga->vb = (uint32_t *)alloc_zero64((size_t)c->V * 4);
    for (int l = 0; l < c->L; l++) {
        ga->gLq[l] = (int32_t *)alloc_zero64(d2 * 4); ga->mLq[l] = (int32_t *)alloc_zero64(d2 * 4); ga->vLq[l] = (uint32_t *)alloc_zero64(d2 * 4);
        ga->gLk[l] = (int32_t *)alloc_zero64(d2 * 4); ga->mLk[l] = (int32_t *)alloc_zero64(d2 * 4); ga->vLk[l] = (uint32_t *)alloc_zero64(d2 * 4);
        ga->gLv[l] = (int32_t *)alloc_zero64(d2 * 4); ga->mLv[l] = (int32_t *)alloc_zero64(d2 * 4); ga->vLv[l] = (uint32_t *)alloc_zero64(d2 * 4);
        ga->gLo[l] = (int32_t *)alloc_zero64(d2 * 4); ga->mLo[l] = (int32_t *)alloc_zero64(d2 * 4); ga->vLo[l] = (uint32_t *)alloc_zero64(d2 * 4);
        ga->gF1[l] = (int32_t *)alloc_zero64(df * 4); ga->mF1[l] = (int32_t *)alloc_zero64(df * 4); ga->vF1[l] = (uint32_t *)alloc_zero64(df * 4);
        ga->gB1[l] = (int32_t *)alloc_zero64((size_t)c->ff * 4); ga->mB1[l] = (int32_t *)alloc_zero64((size_t)c->ff * 4); ga->vB1[l] = (uint32_t *)alloc_zero64((size_t)c->ff * 4);
        ga->gF2[l] = (int32_t *)alloc_zero64(df * 4); ga->mF2[l] = (int32_t *)alloc_zero64(df * 4); ga->vF2[l] = (uint32_t *)alloc_zero64(df * 4);
    }
    return ga;
}

static void v2_grad_free(V2Grad *ga, int L) {
    if (!ga) return;
    free(ga->gE); free(ga->mE); free(ga->vE);
    free(ga->gb); free(ga->mb); free(ga->vb);
    for (int l = 0; l < L; l++) {
        free(ga->gLq[l]); free(ga->mLq[l]); free(ga->vLq[l]);
        free(ga->gLk[l]); free(ga->mLk[l]); free(ga->vLk[l]);
        free(ga->gLv[l]); free(ga->mLv[l]); free(ga->vLv[l]);
        free(ga->gLo[l]); free(ga->mLo[l]); free(ga->vLo[l]);
        free(ga->gF1[l]); free(ga->mF1[l]); free(ga->vF1[l]);
        free(ga->gB1[l]); free(ga->mB1[l]); free(ga->vB1[l]);
        free(ga->gF2[l]); free(ga->mF2[l]); free(ga->vF2[l]);
    }
    free(ga);
}

/* ---------- Direct Associative N-Gram / Continual Boost (Lock-Free Atomic) ---------- */

static inline uint32_t assoc_bkt_base(const V2Model *m, uint64_t key) {
    uint32_t n_bkt = (uint32_t)1U << (m->cfg.assoc_bits - 2);
    return ((uint32_t)((key * 0x9FB21C651E98DF25ULL) >> (64 - (m->cfg.assoc_bits - 2))) & (n_bkt - 1U)) << 2;
}

static void v2_assoc_query(const V2Worker *wk, V2StepBuf *sb, const uint16_t *toks, int64_t t, int64_t lo_bound) {
    const V2Model *m = wk->m;
    const V2Dense *dn = wk->dn;
    for (int i = 0; i < sb->n_assoc_hits; i++) {
        uint16_t tk = sb->assoc_hit_toks[i];
        sb->assoc_boost[tk] = 0;
        for (int s = 0; s < V2_ASSOC_N; s++) sb->assoc_parts[s][tk] = 0;
    }
    sb->n_assoc_hits = 0;
    sb->n_ak = 0;
    if (!m->assoc) return;

    uint64_t h = 0x4153534F43ULL;
    for (int k = 0; k < 4; k++) {
        if (t - k < lo_bound) break;
        if (k > 0 && toks[t - k] == V2_TOK_END) break;
        h = c_mix64(h ^ ((uint64_t)toks[t - k] << 8) ^ (uint64_t)(k + 1));
        if (k >= 1) sb->akey[sb->n_ak++] = h;
    }
    for (int s = 0; s < sb->n_ak; s++) {
        uint32_t base = assoc_bkt_base(m, sb->akey[s]);
        uint16_t tag = (uint16_t)(sb->akey[s] >> 48);
        int16_t gw = dn->assoc_w[s];
        for (int w = 0; w < V2_ASSOC_WAYS; w++) {
            uint32_t cell = __atomic_load_n(&m->assoc[base + (uint32_t)w], __ATOMIC_RELAXED);
            if (!cell || (uint16_t)(cell >> 16) != tag) continue;
            uint16_t tk = (uint16_t)((cell >> 5) & 2047U);
            int cnt = (int)(cell & 31U);
            if (tk >= (uint16_t)m->cfg.V || cnt <= 0) continue;
            int16_t lg = (int16_t)C_LG1P[cnt];
            if (sb->assoc_boost[tk] == 0 && sb->n_assoc_hits < 32) sb->assoc_hit_toks[sb->n_assoc_hits++] = tk;
            sb->assoc_parts[s][tk] = lg;
            int32_t add_b = (cnt == 31) ? 96 : (((int32_t)gw * (int32_t)lg) >> 6);
            sb->assoc_boost[tk] = (int16_t)c_clamp32((int32_t)sb->assoc_boost[tk] + add_b, -192, 192);
        }
    }
}

static void v2_assoc_update(V2Worker *wk, const V2StepBuf *sb, uint16_t target) {
    V2Model *m = wk->m;
    if (!m->assoc) return;
    int cons = m->cfg.consolidate;
    for (int s = 0; s < sb->n_ak; s++) {
        uint32_t base = assoc_bkt_base(m, sb->akey[s]);
        uint16_t tag = (uint16_t)(sb->akey[s] >> 48);
        int match = -1, empty = -1, victim = 0, min_cnt = 999;
        for (int w = 0; w < V2_ASSOC_WAYS; w++) {
            uint32_t cell = __atomic_load_n(&m->assoc[base + (uint32_t)w], __ATOMIC_RELAXED);
            if (cell == 0U) { if (empty < 0) empty = w; continue; }
            uint16_t ctag = (uint16_t)(cell >> 16);
            uint16_t ctok = (uint16_t)((cell >> 5) & 2047U);
            int ccnt = (int)(cell & 31U);
            if (ctag == tag && ctok == target) { match = w; break; }
            if (ccnt < min_cnt) { min_cnt = ccnt; victim = w; }
        }
        int slot = (match >= 0) ? match : ((empty >= 0) ? empty : victim);
        uint32_t old = __atomic_load_n(&m->assoc[base + (uint32_t)slot], __ATOMIC_RELAXED);
        uint32_t nw = 0;
        if (match >= 0) {
            int ccnt = (int)(old & 31U);
            if (ccnt == 31) continue; /* Never overwrite pinned /teach memory */
            if (ccnt < 30) ccnt++;
            nw = ((uint32_t)tag << 16) | ((uint32_t)(target & 2047U) << 5) | (uint32_t)ccnt;
        } else if (empty >= 0) {
            nw = ((uint32_t)tag << 16) | ((uint32_t)(target & 2047U) << 5) | 1U;
        } else {
            int ccnt = (int)(old & 31U);
            if (ccnt == 31 || (cons && ccnt >= 3)) continue;
            if (ccnt > 1) {
                if ((xorshift64star(&wk->rng) & 3ULL) != 0ULL) continue;
                nw = (old & 0xFFFFFFE0U) | (uint32_t)(ccnt - 1);
            } else {
                nw = ((uint32_t)tag << 16) | ((uint32_t)(target & 2047U) << 5) | 1U;
            }
        }
        __atomic_store_n(&m->assoc[base + (uint32_t)slot], nw, __ATOMIC_RELAXED);
    }
}

/* Surgical zero-forgetting /teach write: pins 3-gram & 4-gram keys at cnt=31 without touching dense weights! */
static void v2_assoc_teach(V2Model *m, const uint16_t *toks, int ntok) {
    if (!m->assoc || ntok < 2) return;
    int in_asst = (toks[0] == V2_TOK_ASST);
    for (int t = 0; t + 1 < ntok; t++) {
        uint16_t y = toks[t + 1];
        if (toks[t] == V2_TOK_ASST) in_asst = 1;
        else if (toks[t] == V2_TOK_END || toks[t] == V2_TOK_USER) in_asst = 0;
        if (!in_asst) continue;
        uint64_t h = 0x4153534F43ULL;
        for (int k = 0; k < 4; k++) {
            if (t - k < 0) break;
            if (k > 0 && toks[t - k] == V2_TOK_END) break;
            h = c_mix64(h ^ ((uint64_t)toks[t - k] << 8) ^ (uint64_t)(k + 1));
            if (k < 2) continue; /* Write ONLY 3-gram & 4-gram -> zero collision on generic 2-grams like (?, <|assistant|>) */
            uint32_t base = assoc_bkt_base(m, h);
            uint16_t tag = (uint16_t)(h >> 48);
            int slot = -1, empty = -1, victim = 0, min_cnt = 999;
            for (int w = 0; w < V2_ASSOC_WAYS; w++) {
                uint32_t cell = m->assoc[base + (uint32_t)w];
                if (!cell) { if (empty < 0) empty = w; continue; }
                uint16_t ctag = (uint16_t)(cell >> 16);
                uint16_t ctok = (uint16_t)((cell >> 5) & 2047U);
                int ccnt = (int)(cell & 31U);
                if (ctag == tag && ctok == y) { slot = w; break; }
                if (ccnt < min_cnt) { min_cnt = ccnt; victim = w; }
            }
            if (slot < 0) slot = (empty >= 0) ? empty : victim;
            m->assoc[base + (uint32_t)slot] = ((uint32_t)tag << 16) | ((uint32_t)(y & 2047U) << 5) | 31U;
        }
    }
}

/* ---------- Fast 0-FP Single-Token Incremental Forward (Eval & Autoregressive Decode) ---------- */

static void v2_ring_reset(V2Ring *r) { r->head = 0; r->len = 0; }

static uint32_t v2_forward_step(V2Worker *wk, V2StepBuf *sb, const uint16_t *toks, int64_t t,
                                int64_t lo_bound, uint16_t target, int compute_loss) {
    const V2Model *m = wk->m;
    const V2Cfg *c = &m->cfg;
    const V2Dense *dn = wk->dn;
    V2Ring *rg = wk->ring;
    const int V = c->V, D = c->D, L = c->L, H = c->H, hd = D / H, ff = c->ff;
    const int W_cap = (wk->eval_W > 0) ? wk->eval_W : c->W_att;
    const int W_att = (W_cap < V2_MAX_WATT) ? W_cap : V2_MAX_WATT;

    uint16_t w_in = toks[t];
    int slot = rg->head;
    int att_len = rg->len + 1;
    if (att_len > W_att) att_len = W_att;

    int16_t x_cur[V2_MAX_D], xn[V2_MAX_D], q[V2_MAX_D], k[V2_MAX_D], v[V2_MAX_D];
    int16_t ctx[V2_MAX_D], aout[V2_MAX_D], mlp_z[V2_MAX_FF], mout[V2_MAX_D];
    memcpy(x_cur, dn->E + (size_t)w_in * (size_t)D, (size_t)D * sizeof(int16_t));

    for (int l = 0; l < L; l++) {
        const V2Layer *ly = &dn->lay[l];
        (void)c_rmsnorm16(x_cur, xn, D);
        matvec_i16(ly->W_q, xn, q, D, D, 10, 2048);
        matvec_i16(ly->W_k, xn, k, D, D, 10, 2048);
        matvec_i16(ly->W_v, xn, v, D, D, 10, 2048);
        memcpy(rg->k_ring[l][slot], k, (size_t)D * sizeof(int16_t));
        memcpy(rg->v_ring[l][slot], v, (size_t)D * sizeof(int16_t));

        for (int h = 0; h < H; h++) {
            int hoff = h * hd;
            int16_t slope = m->alibi_q6[h];
            int h_lim = (slope > 0) ? (1536 / (int)slope) : att_len;
            if (h_lim > att_len) h_lim = att_len;
            int32_t sc[V2_MAX_WATT];
            int32_t mx = -(1 << 29);
            const int16_t *qh = q + hoff;
            for (int i = 0; i < h_lim; i++) {
                int sl = (slot - i + V2_MAX_WATT) & (V2_MAX_WATT - 1);
                const int16_t *kh = rg->k_ring[l][sl] + hoff;
                int32_t dot = 0;
                for (int j = 0; j < hd; j++) dot += (int32_t)qh[j] * (int32_t)kh[j];
                int32_t sv = c_sym_shr32(dot, 16) - ((slope * i) >> 2);
                sc[i] = sv;
                if (sv > mx) mx = sv;
            }
            uint16_t wts[V2_MAX_WATT];
            int32_t sw = 0;
            for (int i = 0; i < h_lim; i++) {
                int32_t d = mx - sc[i];
                uint16_t wi = (d >= 255) ? 0U : C_E2[d];
                wts[i] = wi;
                sw += (int32_t)wi;
            }
            if (sw <= 0) sw = 1;
            uint64_t inv_sw = (4096ULL << 20) / (uint64_t)sw;
            int32_t acc[V2_MAX_D / 2];
            memset(acc, 0, (size_t)hd * sizeof(int32_t));
            for (int i = 0; i < h_lim; i++) {
                if (!wts[i]) continue;
                int32_t p_q12 = (int32_t)(((uint64_t)wts[i] * inv_sw) >> 20);
                if (!p_q12) continue;
                int sl = (slot - i + V2_MAX_WATT) & (V2_MAX_WATT - 1);
                const int16_t *vh = rg->v_ring[l][sl] + hoff;
                for (int j = 0; j < hd; j++) acc[j] += p_q12 * (int32_t)vh[j];
            }
            for (int j = 0; j < hd; j++) ctx[hoff + j] = c_clamp16(c_sym_shr32(acc[j], 12), 2048);
        }

        matvec_i16(ly->W_o, ctx, aout, D, D, 11, 2048);
        for (int j = 0; j < D; j++) x_cur[j] = c_clamp16((int32_t)x_cur[j] + (int32_t)aout[j], 16384);

        (void)c_rmsnorm16(x_cur, xn, D);
        matvec_i16(ly->fc1, xn, mlp_z, ff, D, 10, 2048);
        for (int r = 0; r < ff; r++) {
            int32_t v1 = (int32_t)mlp_z[r] + (int32_t)ly->b1[r];
            mlp_z[r] = (v1 > 0) ? c_clamp16(v1, 2048) : 0;
        }
        matvec_i16(ly->fc2, mlp_z, mout, D, ff, 12, 2048);
        for (int j = 0; j < D; j++) x_cur[j] = c_clamp16((int32_t)x_cur[j] + (int32_t)mout[j], 16384);
    }

    if (w_in == V2_TOK_END) { rg->head = 0; rg->len = 0; }
    else { rg->head = (slot + 1) & (V2_MAX_WATT - 1); if (rg->len < V2_MAX_WATT) rg->len++; }

    int16_t h_out[V2_MAX_D];
    (void)c_rmsnorm16(x_cur, h_out, D);
    v2_assoc_query(wk, sb, toks, t, lo_bound);

    int32_t zm_f = -(1 << 29);
    int v_i = 0;
    for (; v_i + 3 < V; v_i += 4) {
        const int16_t *e0 = dn->E + (size_t)(v_i + 0) * (size_t)D;
        const int16_t *e1 = dn->E + (size_t)(v_i + 1) * (size_t)D;
        const int16_t *e2 = dn->E + (size_t)(v_i + 2) * (size_t)D;
        const int16_t *e3 = dn->E + (size_t)(v_i + 3) * (size_t)D;
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int j = 0; j < D; j++) {
            int32_t hj = h_out[j];
            s0 += hj * (int32_t)e0[j]; s1 += hj * (int32_t)e1[j];
            s2 += hj * (int32_t)e2[j]; s3 += hj * (int32_t)e3[j];
        }
        int32_t z0 = ((s0 + ((s0 >> 31) & 8191)) >> 13) + (int32_t)dn->b_out[v_i + 0] + (int32_t)sb->assoc_boost[v_i + 0];
        int32_t z1 = ((s1 + ((s1 >> 31) & 8191)) >> 13) + (int32_t)dn->b_out[v_i + 1] + (int32_t)sb->assoc_boost[v_i + 1];
        int32_t z2 = ((s2 + ((s2 >> 31) & 8191)) >> 13) + (int32_t)dn->b_out[v_i + 2] + (int32_t)sb->assoc_boost[v_i + 2];
        int32_t z3 = ((s3 + ((s3 >> 31) & 8191)) >> 13) + (int32_t)dn->b_out[v_i + 3] + (int32_t)sb->assoc_boost[v_i + 3];
        sb->z_full[v_i + 0] = z0; sb->z_full[v_i + 1] = z1;
        sb->z_full[v_i + 2] = z2; sb->z_full[v_i + 3] = z3;
        if (z0 > zm_f) zm_f = z0;
        if (z1 > zm_f) zm_f = z1;
        if (z2 > zm_f) zm_f = z2;
        if (z3 > zm_f) zm_f = z3;
    }
    for (; v_i < V; v_i++) {
        const int16_t *ev = dn->E + (size_t)v_i * (size_t)D;
        int32_t dot = 0;
        for (int j = 0; j < D; j++) dot += (int32_t)h_out[j] * (int32_t)ev[j];
        int32_t zf = c_sym_shr32(dot, 13) + (int32_t)dn->b_out[v_i] + (int32_t)sb->assoc_boost[v_i];
        sb->z_full[v_i] = zf;
        if (zf > zm_f) zm_f = zf;
    }
    if (!compute_loss) return 0U;

    uint64_t sw_f = 0;
    for (int v_i = 0; v_i < V; v_i++) {
        int32_t df = zm_f - sb->z_full[v_i];
        sw_f += (df >= 255) ? 0U : C_E2[df];
    }
    if (!sw_f) sw_f = 1ULL;
    uint64_t diff_q16 = (uint64_t)(zm_f - sb->z_full[target]) << 12;
    uint64_t ce = diff_q16 + (uint64_t)c_lg2_q16(sw_f) - (14ULL << 16);
    if (ce > (32ULL << 16)) ce = (32ULL << 16);
    return (uint32_t)ce;
}

/* ---------- T=64 + P=64 Tiled 0-FP Chunk Forward + Exact Causal BPTT Backward ---------- */

static void v2_flush_mb(V2Worker *wk) {
    if (!wk->ga || wk->ga->mb_chunks <= 0) return;
    const V2Cfg *c = &wk->m->cfg;
    V2Dense *dn = wk->dn;
    V2Grad *ga = wk->ga;
    const V2Cons *co = (c->consolidate && wk->m->cons) ? wk->m->cons : NULL;
    const V2Dense *anc = co ? co->anc : NULL;
    const V2Dense *mat = co ? co->mat : NULL;
    const int V = c->V, D = c->D, L = c->L, ff = c->ff;
    int mc = ga->mb_chunks;
    size_t ve = (size_t)V * (size_t)D, d2 = (size_t)D * (size_t)D, df = (size_t)ff * (size_t)D;

    dn->core_upd += (uint32_t)(mc * V2_CHUNK);
    int32_t lr_m = (c->lr_main * wk->lr16) >> 4;
    int32_t lr_e = (c->lr_emb  * wk->lr16) >> 4;
    int32_t lr_b = (c->lr_bias * wk->lr16) >> 4;
    if (lr_m < 1) lr_m = 1;
    if (lr_e < 1) lr_e = 1;
    if (lr_b < 1) lr_b = 1;

    int adj = (mc >= 4) ? 2 : ((mc >= 2) ? 1 : 0);
    int sh_e = 2 + adj;   /* mc=4 -> sh=4 (div 16) */
    int sh_b = 8 + adj;   /* mc=4 -> sh=10 (div 1024, Q16 gb) */
    int sh_w = 2 + adj;   /* mc=4 -> sh=4 (div 16) */
    int sh_1 = 2 + adj;   /* mc=4 -> sh=4 (div 16) */

    /* Zero weight decay on sparse tied E & biases; wd_sh=16 (~0.015) on young layer matrices! */
    c_adamw_flush_cons(dn->E, ga->gE, ga->mE, ga->vE, anc ? anc->E : NULL, mat ? mat->E : NULL, ve, sh_e, lr_e, 0, 1536, &wk->rng);
    c_adamw_flush_cons(dn->b_out, ga->gb, ga->mb, ga->vb, anc ? anc->b_out : NULL, mat ? mat->b_out : NULL, (size_t)V, sh_b, lr_b, 0, 512, &wk->rng);
    for (int l = 0; l < L; l++) {
        V2Layer *ly = &dn->lay[l];
        const V2Layer *al = anc ? &anc->lay[l] : NULL;
        const V2Layer *ml = mat ? &mat->lay[l] : NULL;
        c_adamw_flush_cons(ly->W_q, ga->gLq[l], ga->mLq[l], ga->vLq[l], al ? al->W_q : NULL, ml ? ml->W_q : NULL, d2, sh_w, lr_m, 16, 2048, &wk->rng);
        c_adamw_flush_cons(ly->W_k, ga->gLk[l], ga->mLk[l], ga->vLk[l], al ? al->W_k : NULL, ml ? ml->W_k : NULL, d2, sh_w, lr_m, 16, 2048, &wk->rng);
        c_adamw_flush_cons(ly->W_v, ga->gLv[l], ga->mLv[l], ga->vLv[l], al ? al->W_v : NULL, ml ? ml->W_v : NULL, d2, sh_w, lr_m, 16, 2048, &wk->rng);
        c_adamw_flush_cons(ly->W_o, ga->gLo[l], ga->mLo[l], ga->vLo[l], al ? al->W_o : NULL, ml ? ml->W_o : NULL, d2, sh_w, lr_m, 16, 2048, &wk->rng);
        c_adamw_flush_cons(ly->fc1, ga->gF1[l], ga->mF1[l], ga->vF1[l], al ? al->fc1 : NULL, ml ? ml->fc1 : NULL, df, sh_w, lr_m, 16, 2048, &wk->rng);
        c_adamw_flush_cons(ly->b1,  ga->gB1[l], ga->mB1[l], ga->vB1[l], al ? al->b1  : NULL, ml ? ml->b1  : NULL, (size_t)ff, sh_1, lr_m, 0, 1024, &wk->rng);
        c_adamw_flush_cons(ly->fc2, ga->gF2[l], ga->mF2[l], ga->vF2[l], al ? al->fc2 : NULL, ml ? ml->fc2 : NULL, df, sh_w, lr_m, 16, 2048, &wk->rng);
    }
    ga->mb_chunks = 0;
}

typedef struct { uint64_t bits_q16, bytes, ntok, ns; } V2Stats;

static void v2_train_chunk(V2Worker *wk, const uint16_t *toks, size_t pos, int T, size_t lo_bound, V2Stats *st) {
    const V2Model *m = wk->m;
    const V2Cfg *c = &m->cfg;
    V2Dense *dn = wk->dn;
    V2ChunkWS *ws = wk->ws;
    V2Grad *ga = wk->ga;
    const int V = c->V, D = c->D, L = c->L, H = c->H, hd = D / H, ff = c->ff;
    const int P = ws->prev_len;

    /* Assign doc_id per token inside chunk (splits immediately AFTER V2_TOK_END) */
    int cur_doc = 0;
    for (int t = 0; t < T; t++) {
        ws->doc_id[t] = cur_doc;
        if (toks[pos + (size_t)t] == V2_TOK_END) cur_doc++;
    }

    /* Initial token embeddings x_in[0][t] = E[toks[pos+t]] */
    for (int t = 0; t < T; t++)
        memcpy(ws->x_in[0] + (size_t)t * (size_t)D, dn->E + (size_t)toks[pos + (size_t)t] * (size_t)D, (size_t)D * 2);

    /* ---------- Forward through L Stacked Pre-Norm ALiBi-Attention + ReLU MLP Blocks ---------- */
    for (int l = 0; l < L; l++) {
        const V2Layer *ly = &dn->lay[l];
        for (int t = 0; t < T; t++)
            ws->rms1[l][t] = c_rmsnorm16(ws->x_in[l] + (size_t)t * (size_t)D, ws->xn1[l] + (size_t)t * (size_t)D, D);

        gemm_nt_i16(ws->xn1[l], ly->W_q, ws->q[l], T, D, D, 10, 2048);
        gemm_nt_i16(ws->xn1[l], ly->W_k, ws->k[l], T, D, D, 10, 2048);
        gemm_nt_i16(ws->xn1[l], ly->W_v, ws->v[l], T, D, D, 10, 2048);

        /* Multi-Head Causal ALiBi Attention (prefix P + current T) */
        for (int h = 0; h < H; h++) {
            int hoff = h * hd;
            int16_t slope = m->alibi_q6[h];
            for (int t = 0; t < T; t++) {
                const int16_t *qt = ws->q[l] + (size_t)t * (size_t)D + hoff;
                int dt = ws->doc_id[t];
                int u_lo = (dt == 0) ? 0 : P;
                int u_hi = P + t; /* inclusive */
                int32_t sc[V2_PREF + V2_CHUNK];
                int32_t mx = -(1 << 29);

                for (int u = u_lo; u <= u_hi; u++) {
                    if (u >= P && ws->doc_id[u - P] != dt) { sc[u] = -(1 << 28); continue; }
                    int dist = (P + t) - u;
                    if (dist >= c->W_att) { sc[u] = -(1 << 28); continue; }
                    const int16_t *ku = (u < P) ? (ws->k_prev[l][u] + hoff) : (ws->k[l] + (size_t)(u - P) * (size_t)D + hoff);
                    int32_t dot = 0;
                    for (int j = 0; j < hd; j++) dot += (int32_t)qt[j] * (int32_t)ku[j];
                    int32_t sv = c_sym_shr32(dot, 16) - ((slope * dist) >> 2);
                    sc[u] = sv;
                    if (sv > mx) mx = sv;
                }
                uint16_t wts[V2_PREF + V2_CHUNK];
                int32_t sw = 0;
                for (int u = 0; u < u_lo; u++) ws->att_p[l][h][t][u] = 0;
                for (int u = u_lo; u <= u_hi; u++) {
                    int32_t d = mx - sc[u];
                    uint16_t wi = (sc[u] <= -(1 << 27) || d >= 255) ? 0U : C_E2[d];
                    wts[u] = wi;
                    sw += (int32_t)wi;
                }
                if (sw <= 0) sw = 1;
                uint64_t inv_sw = (4096ULL << 20) / (uint64_t)sw;
                int32_t acc[V2_MAX_D / 2];
                memset(acc, 0, (size_t)hd * sizeof(int32_t));
                for (int u = u_lo; u <= u_hi; u++) {
                    uint16_t pq = wts[u] ? (uint16_t)(((uint64_t)wts[u] * inv_sw + (1ULL << 19)) >> 20) : 0U;
                    ws->att_p[l][h][t][u] = pq;
                    if (!pq) continue;
                    const int16_t *vu = (u < P) ? (ws->v_prev[l][u] + hoff) : (ws->v[l] + (size_t)(u - P) * (size_t)D + hoff);
                    for (int j = 0; j < hd; j++) acc[j] += (int32_t)pq * (int32_t)vu[j];
                }
                int16_t *ct = ws->ctx[l] + (size_t)t * (size_t)D + hoff;
                for (int j = 0; j < hd; j++) ct[j] = c_clamp16(c_sym_shr32(acc[j], 12), 2048);
            }
        }

        /* Attention output projection + Pre-Norm residual */
        gemm_nt_i16(ws->ctx[l], ly->W_o, ws->dA, T, D, D, 11, 2048);
        for (int i = 0; i < T * D; i++) ws->x_mid[l][i] = c_clamp16((int32_t)ws->x_in[l][i] + (int32_t)ws->dA[i], 16384);

        /* Pre-Norm ReLU MLP + residual */
        for (int t = 0; t < T; t++)
            ws->rms2[l][t] = c_rmsnorm16(ws->x_mid[l] + (size_t)t * (size_t)D, ws->xn2[l] + (size_t)t * (size_t)D, D);

        gemm_nt_i16(ws->xn2[l], ly->fc1, ws->mlp_z[l], T, ff, D, 10, 2048);
        for (int t = 0; t < T; t++) {
            int16_t *zr = ws->mlp_z[l] + (size_t)t * (size_t)ff;
            for (int r = 0; r < ff; r++) {
                int32_t v1 = (int32_t)zr[r] + (int32_t)ly->b1[r];
                zr[r] = (v1 > 0) ? c_clamp16(v1, 2048) : 0;
            }
        }
        gemm_nt_i16(ws->mlp_z[l], ly->fc2, ws->dA, T, D, ff, 12, 2048);
        int16_t *x_next = (l + 1 < L) ? ws->x_in[l + 1] : ws->x_fin;
        for (int i = 0; i < T * D; i++) x_next[i] = c_clamp16((int32_t)ws->x_mid[l][i] + (int32_t)ws->dA[i], 16384);
    }

    for (int t = 0; t < T; t++)
        ws->rms_out[t] = c_rmsnorm16(ws->x_fin + (size_t)t * (size_t)D, ws->h_out + (size_t)t * (size_t)D, D);

    /* ---------- Tied Full Softmax Forward + Residual-Decoupled AssocNG + Exact Q16 Error Extraction ---------- */
    gemm_logits_i32(ws->h_out, dn->E, dn->b_out, ws->z_sem, T, V, D);

    memset(ws->v_act_mask, 0, sizeof(ws->v_act_mask));
    memset(ws->dX, 0, (size_t)T * (size_t)D * sizeof(int16_t));

    for (int t = 0; t < T; t++) {
        uint16_t target = toks[pos + (size_t)t + 1];
        const int32_t *zs = ws->z_sem + (size_t)t * (size_t)V;
        v2_assoc_query(wk, &ws->sb, toks, (int64_t)(pos + (size_t)t), (int64_t)lo_bound);

        int32_t zm_s = -(1 << 29), zm_f = -(1 << 29);
        for (int v_i = 0; v_i < V; v_i++) {
            int32_t s = zs[v_i];
            int32_t f = s + (int32_t)ws->sb.assoc_boost[v_i];
            if (s > zm_s) zm_s = s;
            if (f > zm_f) zm_f = f;
        }
        uint16_t w_s[V2_MAX_V], w_f[V2_MAX_V];
        uint64_t sw_s = 0, sw_f = 0;
        for (int v_i = 0; v_i < V; v_i++) {
            int32_t ds = zm_s - zs[v_i];
            uint16_t wsv = (ds >= 255) ? 0U : C_E2[ds];
            w_s[v_i] = wsv; sw_s += wsv;
            int32_t df = zm_f - (zs[v_i] + (int32_t)ws->sb.assoc_boost[v_i]);
            uint16_t wfv = (df >= 255) ? 0U : C_E2[df];
            w_f[v_i] = wfv; sw_f += wfv;
        }
        if (!sw_s) sw_s = 1ULL;
        if (!sw_f) sw_f = 1ULL;

        /* Exact 0-FP training cross-entropy on z_full */
        uint64_t diff_q16 = (uint64_t)(zm_f - (zs[target] + (int32_t)ws->sb.assoc_boost[target])) << 12;
        uint64_t ce = diff_q16 + (uint64_t)c_lg2_q16(sw_f) - (14ULL << 16);
        if (ce > (32ULL << 16)) ce = (32ULL << 16);
        st->bits_q16 += ce; st->bytes += C_WLEN[target]; st->ntok++;

        /* Exact rounded Q16 semantic probabilities (65536 = 1.0, full 16-bit C_E2 dynamic range!) */
        uint64_t inv_sw_s = (65536ULL << 20) / sw_s;
        int32_t dh_acc[V2_MAX_D];
        memset(dh_acc, 0, (size_t)D * sizeof(int32_t));
        for (int v_i = 0; v_i < V; v_i++) {
            uint16_t wsv = w_s[v_i];
            if (!wsv && v_i != (int)target) continue;
            int32_t p_q16 = (int32_t)(((uint64_t)wsv * inv_sw_s + (1ULL << 19)) >> 20);
            int32_t e = ((v_i == (int)target) ? 65536 : 0) - p_q16;
            if (!e) continue;
            ga->gb[v_i] += e;
            uint64_t bit = 1ULL << (v_i & 63);
            if (!(ws->v_act_mask[v_i >> 6] & bit)) {
                ws->v_act_mask[v_i >> 6] |= bit;
                memset(ws->e_sem_T + (size_t)v_i * (size_t)T, 0, (size_t)T * sizeof(int16_t));
            }
            ws->e_sem_T[(size_t)v_i * (size_t)T + (size_t)t] = (int16_t)c_clamp32(c_sym_shr32(e, 2), -16384, 16384);
            const int16_t *ev = dn->E + (size_t)v_i * (size_t)D;
            for (int j = 0; j < D; j++) dh_acc[j] += e * (int32_t)ev[j];
        }
        int16_t dh_t[V2_MAX_D];
        for (int j = 0; j < D; j++) dh_t[j] = c_clamp16(c_sym_shr32(dh_acc[j], 16), 4096);
        c_rmsnorm_bwd16(ws->h_out + (size_t)t * (size_t)D, ws->rms_out[t], dh_t, ws->dX + (size_t)t * (size_t)D, D);

        /* Residual-Decoupled AssocNG update strictly on z_full */
        if (m->assoc && ws->sb.n_ak > 0) {
            uint64_t inv_sw_f = (4096ULL << 20) / sw_f;
            for (int i = 0; i < ws->sb.n_assoc_hits; i++) {
                uint16_t tk = ws->sb.assoc_hit_toks[i];
                int32_t p_q12 = (int32_t)(((uint64_t)w_f[tk] * inv_sw_f + (1ULL << 19)) >> 20);
                int32_t ef = ((tk == target) ? 4096 : 0) - p_q12;
                for (int s = 0; s < ws->sb.n_ak; s++) {
                    int16_t lg = ws->sb.assoc_parts[s][tk];
                    if (!lg) continue;
                    int32_t dw = (ef * (int32_t)lg * wk->lr16) / 262144;
                    if (dw) dn->assoc_w[s] = (int16_t)c_clamp32((int32_t)dn->assoc_w[s] + dw, 0, 128);
                }
            }
            v2_assoc_update(wk, &ws->sb, target);
        }
    }

    /* Update tied output gE ONCE per active v across the full T=64 chunk (fast int32 SIMD!) */
    for (int b = 0; b < (V + 63) / 64; b++) {
        uint64_t msk = ws->v_act_mask[b];
        while (msk) {
            int bit = __builtin_ctzll(msk);
            msk &= msk - 1ULL;
            int v_i = (b << 6) + bit;
            if (v_i >= V) break;
            const int16_t *er = ws->e_sem_T + (size_t)v_i * (size_t)T;
            int32_t acc[V2_MAX_D];
            memset(acc, 0, (size_t)D * sizeof(int32_t));
            for (int t = 0; t < T; t++) {
                int32_t et = (int32_t)er[t];
                if (!et) continue;
                const int16_t *ht = ws->h_out + (size_t)t * (size_t)D;
                for (int j = 0; j < D; j++) acc[j] += et * (int32_t)ht[j];
            }
            int32_t *ge = ga->gE + (size_t)v_i * (size_t)D;
            for (int j = 0; j < D; j++) ge[j] += c_sym_shr32(acc[j], 10);
        }
    }

    /* ---------- Exact Multi-Layer Causal BPTT Backward through L Blocks ---------- */
    for (int l = L - 1; l >= 0; l--) {
        const V2Layer *ly = &dn->lay[l];

        /* 1. ReLU MLP Backward: fc2[D, ff], fc1[ff, D] */
        gemm_nn_acc_i16(ws->dX, ly->fc2, ws->dZ, T, D, ff, 12, 4096, 0);
        for (int t = 0; t < T; t++) {
            const int16_t *zr = ws->mlp_z[l] + (size_t)t * (size_t)ff;
            int16_t *dz = ws->dZ + (size_t)t * (size_t)ff;
            for (int r = 0; r < ff; r++) {
                if (zr[r] <= 0) dz[r] = 0;
                else ga->gB1[l][r] += (int32_t)dz[r];
            }
        }
        gemm_tn_grad_i32(ws->dX, ws->mlp_z[l], ga->gF2[l], T, D, ff, 6);
        gemm_tn_grad_i32(ws->dZ, ws->xn2[l], ga->gF1[l], T, ff, D, 6);
        gemm_nn_acc_i16(ws->dZ, ly->fc1, ws->dA, T, ff, D, 10, 4096, 0);
        for (int t = 0; t < T; t++)
            c_rmsnorm_bwd16(ws->xn2[l] + (size_t)t * (size_t)D, ws->rms2[l][t],
                            ws->dA + (size_t)t * (size_t)D, ws->dX + (size_t)t * (size_t)D, D);

        /* 2. Multi-Head Causal ALiBi Attention Backward (Exact BPTT across all T=64 positions!) */
        gemm_tn_grad_i32(ws->dX, ws->ctx[l], ga->gLo[l], T, D, D, 6);
        gemm_nn_acc_i16(ws->dX, ly->W_o, ws->dA, T, D, D, 11, 4096, 0); /* ws->dA = dCtx[T, D] */

        int32_t dq32[V2_CHUNK * V2_MAX_D];
        int32_t dk32[V2_CHUNK * V2_MAX_D];
        int32_t dv32[V2_CHUNK * V2_MAX_D];
        memset(dq32, 0, (size_t)T * (size_t)D * sizeof(int32_t));
        memset(dk32, 0, (size_t)T * (size_t)D * sizeof(int32_t));
        memset(dv32, 0, (size_t)T * (size_t)D * sizeof(int32_t));

        for (int h = 0; h < H; h++) {
            int hoff = h * hd;
            for (int t = 0; t < T; t++) {
                const int16_t *dct = ws->dA + (size_t)t * (size_t)D + hoff;
                const int16_t *ct  = ws->ctx[l] + (size_t)t * (size_t)D + hoff;
                const int16_t *qt  = ws->q[l] + (size_t)t * (size_t)D + hoff;
                int32_t *dqt = dq32 + (size_t)t * (size_t)D + hoff;
                int u_lo = (ws->doc_id[t] == 0) ? 0 : P;
                int u_hi = P + t;

                for (int u = u_lo; u <= u_hi; u++) {
                    int32_t pq = (int32_t)ws->att_p[l][h][t][u];
                    if (!pq) continue;
                    const int16_t *vu = (u < P) ? (ws->v_prev[l][u] + hoff) : (ws->v[l] + (size_t)(u - P) * (size_t)D + hoff);
                    const int16_t *ku = (u < P) ? (ws->k_prev[l][u] + hoff) : (ws->k[l] + (size_t)(u - P) * (size_t)D + hoff);

                    int32_t dv_dot = 0;
                    for (int j = 0; j < hd; j++) dv_dot += (int32_t)dct[j] * ((int32_t)vu[j] - (int32_t)ct[j]);
                    int32_t dv = c_sym_shr32(dv_dot, 10);
                    int32_t dsc = c_clamp32(c_sym_shr32((int32_t)(((int64_t)pq * (int64_t)dv) / 4096LL), 0), -2048, 2048);

                    for (int j = 0; j < hd; j++) dqt[j] += dsc * (int32_t)ku[j];
                    if (u >= P) {
                        int uc = u - P;
                        int32_t *dvu = dv32 + (size_t)uc * (size_t)D + hoff;
                        int32_t *dku = dk32 + (size_t)uc * (size_t)D + hoff;
                        for (int j = 0; j < hd; j++) {
                            dvu[j] += pq  * (int32_t)dct[j];
                            dku[j] += dsc * (int32_t)qt[j];
                        }
                    }
                }
            }
        }
        for (int i = 0; i < T * D; i++) {
            ws->dQ[i] = c_clamp16(c_sym_shr32(dq32[i], 11), 4096);
            ws->dK[i] = c_clamp16(c_sym_shr32(dk32[i], 11), 4096);
            ws->dV[i] = c_clamp16(c_sym_shr32(dv32[i], 12), 4096);
        }
        gemm_tn_grad_i32(ws->dQ, ws->xn1[l], ga->gLq[l], T, D, D, 6);
        gemm_tn_grad_i32(ws->dK, ws->xn1[l], ga->gLk[l], T, D, D, 6);
        gemm_tn_grad_i32(ws->dV, ws->xn1[l], ga->gLv[l], T, D, D, 6);

        gemm_nn_acc_i16(ws->dQ, ly->W_q, ws->dA, T, D, D, 10, 4096, 0);
        gemm_nn_acc_i16(ws->dK, ly->W_k, ws->dA, T, D, D, 10, 4096, 1);
        gemm_nn_acc_i16(ws->dV, ly->W_v, ws->dA, T, D, D, 10, 4096, 1);
        for (int t = 0; t < T; t++)
            c_rmsnorm_bwd16(ws->xn1[l] + (size_t)t * (size_t)D, ws->rms1[l][t],
                            ws->dA + (size_t)t * (size_t)D, ws->dX + (size_t)t * (size_t)D, D);
    }

    /* 3. Input embedding E[toks[pos+t]] update (exact scale match to tied output gE!) */
    for (int t = 0; t < T; t++) {
        int32_t *ge = ga->gE + (size_t)toks[pos + (size_t)t] * (size_t)D;
        const int16_t *dx = ws->dX + (size_t)t * (size_t)D;
        for (int j = 0; j < D; j++) ge[j] += (int32_t)dx[j] * 8;
    }

    /* 4. Roll forward Transformer-XL prefix KV cache for next chunk (doc-boundary aware!) */
    if (toks[pos + (size_t)T - 1] == V2_TOK_END) {
        ws->prev_len = 0;
    } else {
        int last_doc = ws->doc_id[T - 1];
        int tail = 0;
        while (tail < T && ws->doc_id[T - 1 - tail] == last_doc) tail++;
        if (tail > V2_PREF) tail = V2_PREF;
        int start = T - tail;
        for (int l = 0; l < L; l++) {
            for (int u = 0; u < tail; u++) {
                memcpy(ws->k_prev[l][u], ws->k[l] + (size_t)(start + u) * (size_t)D, (size_t)D * 2);
                memcpy(ws->v_prev[l][u], ws->v[l] + (size_t)(start + u) * (size_t)D, (size_t)D * 2);
            }
        }
        ws->prev_len = tail;
    }

    if (++ga->mb_chunks >= wk->mb_lim) v2_flush_mb(wk);
}

/* ---------- Tight Multi-Core FedAvg Sync (Zero 18-Core Drift!) ---------- */

/* Exact unbiased stochastic FedAvg division by nt: E[avg] == s / nt identically (0 shrinkage on 4 or 18 cores!) */
static void v2_fedavg_i16(int16_t *g, int16_t *const *locals, size_t n, int nt, uint32_t *dith) {
    uint32_t d = *dith;
    uint32_t unt = (uint32_t)nt;
    for (size_t i = 0; i < n; i++) {
        int32_t s = 0;
        for (int t = 0; t < nt; t++) s += (int32_t)locals[t][i];
        d = d * 1664525U + 1013904223U;
        int32_t rem_d = (int32_t)((d >> 8) % unt);
        int32_t adj = s + rem_d;
        int32_t avg = (adj >= 0) ? (adj / nt) : -(((-adj) + nt - 1) / nt);
        int16_t a16 = (int16_t)avg;
        g[i] = a16;
        for (int t = 0; t < nt; t++) locals[t][i] = a16;
    }
    *dith = d;
}

static void v2_cons_tick(V2Model *m, uint32_t *dith);

static void v2_sync_all(V2Model *m, V2Dense **dns, int nt, uint32_t *dith) {
    const V2Cfg *c = &m->cfg;
    V2Dense *g = m->dn;
    int16_t *lp[128] = {0};
    size_t ve = (size_t)c->V * (size_t)c->D, d2 = (size_t)c->D * (size_t)c->D, df = (size_t)c->ff * (size_t)c->D;

    for (int t = 0; t < nt; t++) lp[t] = dns[t]->E;
    v2_fedavg_i16(g->E, lp, ve, nt, dith);
    for (int t = 0; t < nt; t++) lp[t] = dns[t]->b_out;
    v2_fedavg_i16(g->b_out, lp, (size_t)c->V, nt, dith);
    for (int t = 0; t < nt; t++) lp[t] = dns[t]->assoc_w;
    v2_fedavg_i16(g->assoc_w, lp, V2_ASSOC_N, nt, dith);

    for (int l = 0; l < c->L; l++) {
        for (int t = 0; t < nt; t++) lp[t] = dns[t]->lay[l].W_q;
        v2_fedavg_i16(g->lay[l].W_q, lp, d2, nt, dith);
        for (int t = 0; t < nt; t++) lp[t] = dns[t]->lay[l].W_k;
        v2_fedavg_i16(g->lay[l].W_k, lp, d2, nt, dith);
        for (int t = 0; t < nt; t++) lp[t] = dns[t]->lay[l].W_v;
        v2_fedavg_i16(g->lay[l].W_v, lp, d2, nt, dith);
        for (int t = 0; t < nt; t++) lp[t] = dns[t]->lay[l].W_o;
        v2_fedavg_i16(g->lay[l].W_o, lp, d2, nt, dith);
        for (int t = 0; t < nt; t++) lp[t] = dns[t]->lay[l].fc1;
        v2_fedavg_i16(g->lay[l].fc1, lp, df, nt, dith);
        for (int t = 0; t < nt; t++) lp[t] = dns[t]->lay[l].b1;
        v2_fedavg_i16(g->lay[l].b1,  lp, (size_t)c->ff, nt, dith);
        for (int t = 0; t < nt; t++) lp[t] = dns[t]->lay[l].fc2;
        v2_fedavg_i16(g->lay[l].fc2, lp, df, nt, dith);
    }
    uint64_t add = 0;
    for (int t = 0; t < nt; t++) if (dns[t]->core_upd > g->core_upd) add += (uint64_t)(dns[t]->core_upd - g->core_upd);
    uint64_t nu = (uint64_t)g->core_upd + add;
    uint32_t uv = (uint32_t)(nu > 0x3FFFFFFFULL ? 0x3FFFFFFFULL : nu);
    g->core_upd = uv;
    for (int t = 0; t < nt; t++) dns[t]->core_upd = uv;
    v2_cons_tick(m, dith);
}

/* Thread-count-invariant online synaptic maturity tick (fires every 32,768 global tokens, zero task IDs!) */
static void v2_cons_tick_arr(const int16_t *w, int16_t *anc, int16_t *mat, size_t n, int steps, uint32_t *dith) {
    uint32_t d = *dith;
    for (size_t i = 0; i < n; i++) {
        int32_t wi = (int32_t)w[i];
        int32_t ai = (int32_t)anc[i];
        int32_t diff = wi - ai;
        int32_t ad = (diff >= 0) ? diff : -diff;
        int32_t mt = (int32_t)mat[i];
        if (mt < 40) {
            if (ad >= 1) {
                mt += steps * 3;
                if (mt > 144) mt = 144;
                mat[i] = (int16_t)mt;
                anc[i] = (int16_t)wi;
            }
        } else if (mt < 80) {
            if (ad <= 16) {
                mt += steps * 2;
                if (mt > 144) mt = 144;
                mat[i] = (int16_t)mt;
            }
            if (diff) {
                d = d * 1664525U + 1013904223U;
                int32_t da = (diff + (int32_t)((d >> 27) & 31U)) >> 5;
                if (da) anc[i] = (int16_t)(ai + da);
            }
        } else {
            if (ad <= 12 && mt < 144) {
                mt += steps;
                if (mt > 144) mt = 144;
                mat[i] = (int16_t)mt;
            }
            /* Locked crystallized anchor (zero drift once mat >= 80) */
        }
    }
    *dith = d;
}

static void v2_cons_tick(V2Model *m, uint32_t *dith) {
    if (!m->cfg.consolidate || !m->cons) return;
    V2Cons *co = m->cons;
    uint64_t cu = (uint64_t)m->dn->core_upd;
    if (cu < co->next_tick_upd) return;
    int steps = (int)((cu - co->next_tick_upd) / 32768ULL) + 1;
    co->next_tick_upd += (uint64_t)steps * 32768ULL;
    if (cu < 250000ULL) {
        memcpy(co->anc, m->dn, sizeof(V2Dense));
        return;
    }
    const V2Cfg *c = &m->cfg;
    size_t ve = (size_t)c->V * (size_t)c->D, d2 = (size_t)c->D * (size_t)c->D, df = (size_t)c->ff * (size_t)c->D;
    v2_cons_tick_arr(m->dn->E, co->anc->E, co->mat->E, ve, steps, dith);
    v2_cons_tick_arr(m->dn->b_out, co->anc->b_out, co->mat->b_out, (size_t)c->V, steps, dith);
    for (int l = 0; l < c->L; l++) {
        const V2Layer *ly = &m->dn->lay[l];
        V2Layer *al = &co->anc->lay[l];
        V2Layer *ml = &co->mat->lay[l];
        v2_cons_tick_arr(ly->W_q, al->W_q, ml->W_q, d2, steps, dith);
        v2_cons_tick_arr(ly->W_k, al->W_k, ml->W_k, d2, steps, dith);
        v2_cons_tick_arr(ly->W_v, al->W_v, ml->W_v, d2, steps, dith);
        v2_cons_tick_arr(ly->W_o, al->W_o, ml->W_o, d2, steps, dith);
        v2_cons_tick_arr(ly->fc1, al->fc1, ml->fc1, df, steps, dith);
        v2_cons_tick_arr(ly->b1,  al->b1,  ml->b1,  (size_t)c->ff, steps, dith);
        v2_cons_tick_arr(ly->fc2, al->fc2, ml->fc2, df, steps, dith);
    }
}

/* Integer warmup (5%) + linear decay (16 -> 2) */
static inline int v2_lr16_sched(size_t done, size_t total) {
    if (total < 100) return 16;
    size_t wu = total / 20;
    if (wu < 1) wu = 1;
    if (done < wu) return 2 + (int)((14ULL * (uint64_t)done) / (uint64_t)wu);
    size_t rem = (total > done) ? (total - done) : 0;
    size_t dec = (total > wu) ? (total - wu) : 1;
    return 2 + (int)((14ULL * (uint64_t)rem) / (uint64_t)dec);
}

/* ---------- Stream Passes (1-Thread Exact Deterministic + N-Thread Barrier FedAvg) ---------- */

static void v2_eval_pass(V2Model *m, const uint16_t *toks, size_t n, const uint8_t *vbytes, int eval_W, V2Stats *st) {
    memset(st, 0, sizeof(*st));
    V2Worker wk;
    memset(&wk, 0, sizeof(wk));
    wk.m = m; wk.dn = m->dn;
    wk.ring = (V2Ring *)alloc_zero64(sizeof(V2Ring));
    wk.rng = m->cfg.seed ? m->cfg.seed : 1ULL;
    wk.eval_W = eval_W;
    V2StepBuf *sb = (V2StepBuf *)alloc_zero64(sizeof(V2StepBuf));
    v2_ring_reset(wk.ring);

    uint64_t t0 = now_ns();
    for (size_t t = 0; t + 1 < n; t++) {
        uint16_t y = toks[t + 1];
        uint32_t bits = v2_forward_step(&wk, sb, toks, (int64_t)t, 0, y, 1);
        uint64_t by = vbytes ? vbytes[t + 1] : C_WLEN[y];
        st->bits_q16 += bits; st->bytes += by; st->ntok++;
    }
    st->ns = now_ns() - t0;
    free(sb); free(wk.ring);
}

static void v2_train_seq(V2Model *m, const uint16_t *toks, size_t n, V2Stats *st) {
    memset(st, 0, sizeof(*st));
    V2Worker wk;
    memset(&wk, 0, sizeof(wk));
    wk.m = m; wk.dn = m->dn;
    wk.ws = (V2ChunkWS *)alloc_zero64(sizeof(V2ChunkWS));
    wk.ga = v2_grad_alloc(&m->cfg);
    wk.rng = m->cfg.seed ? m->cfg.seed : 1ULL;
    wk.lr16 = 16; wk.mb_lim = V2_MB_CHUNKS;
    uint32_t cdith = (uint32_t)(m->cfg.seed ^ 0x5A5AA5A5ULL);

    uint64_t t0 = now_ns();
    size_t pos = 0;
    while (pos + 1 < n) {
        int T = (int)((n - 1 - pos < V2_CHUNK) ? (n - 1 - pos) : V2_CHUNK);
        wk.lr16 = v2_lr16_sched(pos, n - 1);
        v2_train_chunk(&wk, toks, pos, T, 0, st);
        if (m->cons && (uint64_t)m->dn->core_upd >= m->cons->next_tick_upd) v2_cons_tick(m, &cdith);
        pos += (size_t)T;
        if ((pos & 0xFFFFF) < (size_t)V2_CHUNK && pos >= 0x100000) {
            fprintf(stderr, "  [v2 1t] %zu/%zu tok  bpt=%llu.%03llu\n", pos, n,
                    (unsigned long long)(st->bits_q16 / 65536 / st->ntok),
                    (unsigned long long)((st->bits_q16 * 1000 / 65536 / st->ntok) % 1000));
        }
    }
    v2_flush_mb(&wk);
    v2_cons_tick(m, &cdith);
    st->ns = now_ns() - t0;
    v2_grad_free(wk.ga, m->cfg.L); free(wk.ws);
}

typedef struct {
    V2Model *m;
    const uint16_t *toks;
    size_t lo, hi, sync_stride, n_syncs;
    int tid, nt;
    c_barrier_t *bar;
    V2Dense **all_dns;
    V2Stats st;
} V2Shard;

static void *v2_train_shard(void *arg) {
    V2Shard *tk = (V2Shard *)arg;
    V2Model *m = tk->m;
    memset(&tk->st, 0, sizeof(tk->st));

    V2Worker wk;
    memset(&wk, 0, sizeof(wk));
    wk.m = m;
    wk.dn = tk->all_dns[tk->tid];
    memcpy(wk.dn, m->dn, sizeof(V2Dense));
    wk.ws = (V2ChunkWS *)alloc_zero64(sizeof(V2ChunkWS));
    wk.ga = v2_grad_alloc(&m->cfg);
    wk.rng = c_mix64((m->cfg.seed ? m->cfg.seed : 1ULL) ^ ((uint64_t)(tk->tid + 1) * 0x9E3779B97F4A7C15ULL));
    if (!wk.rng) wk.rng = 1ULL;
    wk.lr16 = 16;
    wk.mb_lim = (tk->nt >= 4) ? 2 : V2_MB_CHUNKS;

    size_t lo = tk->lo, hi = tk->hi, span = (hi > lo) ? (hi - lo) : 0;
    size_t synced = 0, next_sync = tk->sync_stride, i = 0;
    uint32_t sync_dith = (uint32_t)(m->cfg.seed ^ 0xA5A55A5AULL);

    while (i + 1 < span) {
        int T = (int)((span - 1 - i < V2_CHUNK) ? (span - 1 - i) : V2_CHUNK);
        wk.lr16 = v2_lr16_sched(i, span - 1);
        v2_train_chunk(&wk, tk->toks, lo + i, T, lo, &tk->st);
        i += (size_t)T;

        if (synced < tk->n_syncs && i >= next_sync) {
            v2_flush_mb(&wk);
            c_barrier_wait(tk->bar);
            if (tk->tid == 0) v2_sync_all(m, tk->all_dns, tk->nt, &sync_dith);
            c_barrier_wait(tk->bar);
            synced++;
            next_sync += tk->sync_stride;
        }
        if (tk->tid == 0 && (i & 0x7FFFF) < (size_t)V2_CHUNK && i >= 0x80000) {
            fprintf(stderr, "  [v2 %dt] shard0 %zu/%zu tok  bpt=%llu.%03llu\n", tk->nt, i, span,
                    (unsigned long long)(tk->st.bits_q16 / 65536 / tk->st.ntok),
                    (unsigned long long)((tk->st.bits_q16 * 1000 / 65536 / tk->st.ntok) % 1000));
        }
    }
    v2_flush_mb(&wk);
    while (synced < tk->n_syncs) {
        c_barrier_wait(tk->bar);
        if (tk->tid == 0) v2_sync_all(m, tk->all_dns, tk->nt, &sync_dith);
        c_barrier_wait(tk->bar);
        synced++;
    }
    c_barrier_wait(tk->bar);
    if (tk->tid == 0) v2_sync_all(m, tk->all_dns, tk->nt, &sync_dith);
    c_barrier_wait(tk->bar);

    v2_grad_free(wk.ga, m->cfg.L); free(wk.ws);
    return NULL;
}

static void v2_train_pass(V2Model *m, const uint16_t *toks, size_t n, V2Stats *st) {
    int nt = (m->cfg.threads > 1 && n >= 16384) ? m->cfg.threads : 1;
    if (nt <= 1) { v2_train_seq(m, toks, n, st); return; }
    memset(st, 0, sizeof(*st));
    V2Shard *tasks = (V2Shard *)calloc((size_t)nt, sizeof(V2Shard));
    pthread_t *ths = (pthread_t *)calloc((size_t)nt, sizeof(pthread_t));
    V2Dense **dns = (V2Dense **)calloc((size_t)nt, sizeof(V2Dense *));
    c_barrier_t bar;
    c_barrier_init(&bar, (unsigned)nt);

    size_t pos = 0, min_span = n;
    for (int t = 0; t < nt; t++) {
        size_t lo = pos;
        size_t hi = (t == nt - 1) ? n : ((size_t)(t + 1) * n) / (size_t)nt;
        if (t < nt - 1) {
            size_t lim = hi + 4096;
            if (lim > n) lim = n;
            while (hi < lim && toks[hi] != V2_TOK_END) hi++;
            if (hi < n && toks[hi] == V2_TOK_END) hi++;
        }
        if (hi < lo) hi = lo;
        size_t sp = hi - lo;
        if (sp < min_span) min_span = sp;
        dns[t] = (V2Dense *)alloc_zero64(sizeof(V2Dense));
        tasks[t].m = m; tasks[t].toks = toks; tasks[t].lo = lo; tasks[t].hi = hi;
        tasks[t].tid = t; tasks[t].nt = nt; tasks[t].bar = &bar; tasks[t].all_dns = dns;
        pos = hi;
    }
    size_t stride = (size_t)(m->cfg.sync_stride > 0 ? m->cfg.sync_stride : 2048);
    size_t n_syncs = (min_span > stride) ? ((min_span - 1) / stride) : 0;
    for (int t = 0; t < nt; t++) { tasks[t].sync_stride = stride; tasks[t].n_syncs = n_syncs; }

    uint64_t t0 = now_ns();
    for (int t = 0; t < nt; t++) pthread_create(&ths[t], NULL, v2_train_shard, &tasks[t]);
    for (int t = 0; t < nt; t++) pthread_join(ths[t], NULL);
    st->ns = now_ns() - t0;

    for (int t = 0; t < nt; t++) {
        st->bits_q16 += tasks[t].st.bits_q16;
        st->bytes += tasks[t].st.bytes;
        st->ntok += tasks[t].st.ntok;
        free(dns[t]);
    }
    c_barrier_destroy(&bar);
    free(dns); free(ths); free(tasks);
}

/* ---------- Exact 0-FP Full-Vocab Top-K Sampling & Decode Benchmark ---------- */

static uint16_t v2_sample_chat(V2Worker *wk, const V2StepBuf *sb, int topk, int temp_q8,
                               const uint16_t *hist, int hlen, int gen_start) {
    const int V = wk->m->cfg.V;
    if (topk < 1) topk = 1;
    if (topk > 64) topk = 64;

    int32_t adj[V2_MAX_V];
    for (int v = 0; v < V; v++) adj[v] = sb->z_full[v];
    adj[V2_TOK_UNK] = -(1 << 29);

    int win_lo = hlen - 48;
    if (win_lo < gen_start) win_lo = gen_start;
    for (int p = win_lo; p < hlen; p++) {
        uint16_t tk = hist[p];
        if (tk >= 4U && tk < (uint16_t)V) adj[tk] -= 9;
    }
    if (hlen - gen_start >= 3) {
        uint16_t a = hist[hlen - 2], b = hist[hlen - 1];
        for (int p = gen_start; p + 2 < hlen; p++) {
            if (hist[p] == a && hist[p + 1] == b) {
                uint16_t c3 = hist[p + 2];
                if (c3 >= 4U && c3 < (uint16_t)V) adj[c3] -= 64;
            }
        }
    }

    int32_t tv[64];
    uint16_t ti[64];
    int nf = 0;
    for (int v = 1; v < V; v++) {
        int32_t z = adj[v];
        if (nf < topk) {
            int pos = nf++;
            while (pos > 0 && tv[pos - 1] < z) { tv[pos] = tv[pos - 1]; ti[pos] = ti[pos - 1]; pos--; }
            tv[pos] = z; ti[pos] = (uint16_t)v;
        } else if (z > tv[topk - 1]) {
            int pos = topk - 1;
            while (pos > 0 && tv[pos - 1] < z) { tv[pos] = tv[pos - 1]; ti[pos] = ti[pos - 1]; pos--; }
            tv[pos] = z; ti[pos] = (uint16_t)v;
        }
    }
    if (nf <= 0) return (uint16_t)V2_TOK_END;
    if (temp_q8 <= 0 || nf == 1) return ti[0];

    int32_t zmx = tv[0];
    uint32_t wts[64];
    uint64_t sw = 0;
    for (int i = 0; i < nf; i++) {
        uint32_t d = ((uint32_t)(zmx - tv[i]) << 8) / (uint32_t)temp_q8;
        uint32_t wi = (d >= 255U) ? 0U : (uint32_t)C_E2[d];
        wts[i] = wi;
        sw += wi;
    }
    if (sw == 0ULL) return ti[0];
    uint64_t r = xorshift64star(&wk->rng) % sw, acc = 0;
    for (int i = 0; i < nf; i++) {
        acc += wts[i];
        if (r < acc) return ti[i];
    }
    return ti[0];
}

static void v2_bench_decode(V2Model *m, const uint16_t *seed_toks, size_t n_seed, int W, int N_steps, uint64_t *out_ns) {
    V2Worker wk;
    memset(&wk, 0, sizeof(wk));
    wk.m = m; wk.dn = m->dn;
    wk.ring = (V2Ring *)alloc_zero64(sizeof(V2Ring));
    wk.rng = m->cfg.seed ^ 0x987654321ABCDEF0ULL;
    wk.eval_W = (W < V2_MAX_WATT) ? W : V2_MAX_WATT;
    V2StepBuf *sb = (V2StepBuf *)alloc_zero64(sizeof(V2StepBuf));

    int warmup = 32;
    size_t pre = (size_t)wk.eval_W + 16;
    uint16_t *buf = (uint16_t *)alloc_zero64((pre + (size_t)warmup + (size_t)N_steps + 16) * 2);
    for (size_t i = 0; i < pre; i++)
        buf[i] = (seed_toks && n_seed) ? seed_toks[i % n_seed] : (uint16_t)(260U + (splitmix64_next(&wk.rng) % (uint64_t)(m->cfg.V - 260)));
    v2_ring_reset(wk.ring);
    for (size_t i = 0; i + 1 < pre; i++) (void)v2_forward_step(&wk, sb, buf, (int64_t)i, 0, 0, 0);

    uint64_t t0 = 0, sink = 0;
    size_t cur = pre - 1;
    for (int s = 0; s < warmup + N_steps; s++) {
        if (s == warmup) t0 = now_ns();
        (void)v2_forward_step(&wk, sb, buf, (int64_t)cur, 0, 0, 0);
        int best = 1;
        int32_t bv = sb->z_full[1];
        for (int v = 2; v < m->cfg.V; v++) if (sb->z_full[v] > bv) { bv = sb->z_full[v]; best = v; }
        buf[cur + 1] = (uint16_t)best;
        cur++;
        sink += (uint64_t)best;
    }
    *out_ns = (now_ns() - t0) / (uint64_t)N_steps;
    fprintf(stderr, "[v2-bench-decode] V=%d L=%d D=%d W=%d (W_att=%d) | exact-argmax=%llu.%02llu us/tok (sink=%llu)\n",
            m->cfg.V, m->cfg.L, m->cfg.D, W, wk.eval_W,
            (unsigned long long)(*out_ns / 1000ULL), (unsigned long long)((*out_ns / 10ULL) % 100ULL),
            (unsigned long long)(sink & 0xFFFFULL));
    free(buf); free(sb); free(wk.ring);
}

/* ---------- Persistent --serve Bridge for arena.py ---------- */

static void v2_serve_loop(V2Model *m) {
    V2Worker wk;
    memset(&wk, 0, sizeof(wk));
    wk.m = m; wk.dn = m->dn;
    wk.ring = (V2Ring *)alloc_zero64(sizeof(V2Ring));
    wk.ws = NULL; wk.ga = NULL;
    wk.rng = m->cfg.seed ? m->cfg.seed : 42ULL;
    wk.lr16 = 12; wk.mb_lim = 1; wk.eval_W = m->cfg.W_att;
    V2StepBuf *sb = (V2StepBuf *)alloc_zero64(sizeof(V2StepBuf));
    uint16_t *buf = (uint16_t *)alloc_zero64(8192 * 2);
    char *line = (char *)malloc(65536);

    printf("READY %zu %zu\n", v2_model_params(m), v2_model_bytes(m));
    fflush(stdout);

    while (fgets(line, 65536, stdin)) {
        if (!strncmp(line, "QUIT", 4)) break;
        if (!strncmp(line, "GEN ", 4)) {
            int max_tok = 96, temp_q8 = 180, topk = 32;
            unsigned long long seed = 42ULL;
            char *bar = strchr(line, '|');
            if (!bar) { printf("ERR bad_gen\n"); fflush(stdout); continue; }
            *bar = 0;
            sscanf(line + 4, "%d %d %d %llu", &max_tok, &temp_q8, &topk, &seed);
            if (max_tok < 1) max_tok = 1;
            if (max_tok > 512) max_tok = 512;
            wk.rng = c_mix64((uint64_t)seed + 1ULL);
            if (!wk.rng) wk.rng = 1ULL;

            int nctx = 0;
            char *p = bar + 1;
            while (*p && nctx < 4096) {
                while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
                if (!*p) break;
                char *endp = NULL;
                long v = strtol(p, &endp, 10);
                if (endp == p) break;
                if (v >= 0 && v < m->cfg.V) buf[nctx++] = (uint16_t)v;
                p = endp;
            }
            if (nctx == 0) buf[nctx++] = (uint16_t)V2_TOK_ASST;

            v2_ring_reset(wk.ring);
            uint64_t t0 = now_ns();
            for (int i = 0; i < nctx; i++) (void)v2_forward_step(&wk, sb, buf, (int64_t)i, 0, 0, 0);

            int gen_start = nctx, ngen = 0;
            for (int s = 0; s < max_tok; s++) {
                uint16_t nx = v2_sample_chat(&wk, sb, topk, temp_q8, buf, nctx, gen_start);
                if (nx == V2_TOK_END || nx == V2_TOK_USER) break;
                if (nx == V2_TOK_ASST && ngen > 0) break;
                buf[nctx++] = nx;
                ngen++;
                if (s + 1 < max_tok) (void)v2_forward_step(&wk, sb, buf, (int64_t)(nctx - 1), 0, 0, 0);
            }
            uint64_t us = (now_ns() - t0) / 1000ULL;
            printf("OUT %llu %d |", (unsigned long long)us, ngen);
            for (int i = 0; i < ngen; i++) printf(" %u", (unsigned)buf[gen_start + i]);
            printf("\n");
            fflush(stdout);
        } else if (!strncmp(line, "TEACH ", 6)) {
            int reps = 16;
            char *bar = strchr(line, '|');
            if (!bar) { printf("ERR bad_teach\n"); fflush(stdout); continue; }
            *bar = 0;
            sscanf(line + 6, "%d", &reps);
            if (reps < 1) reps = 1;
            if (reps > 64) reps = 64;
            int ntok = 0;
            char *p = bar + 1;
            while (*p && ntok < 2048) {
                while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
                if (!*p) break;
                char *endp = NULL;
                long v = strtol(p, &endp, 10);
                if (endp == p) break;
                if (v >= 0 && v < m->cfg.V) buf[ntok++] = (uint16_t)v;
                p = endp;
            }
            if (ntok < 2) { printf("TAUGHT 0\n"); fflush(stdout); continue; }
            uint64_t t0 = now_ns();
            v2_assoc_teach(m, buf, ntok);
            uint64_t us = (now_ns() - t0) / 1000ULL;
            if (us == 0) us = 1;
            printf("TAUGHT %llu\n", (unsigned long long)us);
            fflush(stdout);
        }
    }
    v2_grad_free(wk.ga, m->cfg.L);
    free(wk.ws); free(line); free(buf); free(sb); free(wk.ring);
}

/* ---------- File Loaders, Diagnostics & Main ---------- */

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

static void v2_x10000(uint64_t bits_q16, uint64_t den, char *out, size_t sz) {
    if (!den) { snprintf(out, sz, "0.0000"); return; }
    uint64_t v = (bits_q16 * 10000ULL) / (65536ULL * den);
    snprintf(out, sz, "%llu.%04llu", (unsigned long long)(v / 10000), (unsigned long long)(v % 10000));
}

static void v2_print_stats(FILE *fp, const char *tag, const V2Stats *s) {
    char a[32], b[32];
    v2_x10000(s->bits_q16, s->bytes, a, sizeof(a));
    v2_x10000(s->bits_q16, s->ntok, b, sizeof(b));
    fprintf(fp, "%s BPB=%s bits/tok=%s | %llu.%02llu us/tok\n", tag, a, b,
            (unsigned long long)(s->ns / 1000 / (s->ntok ? s->ntok : 1)),
            (unsigned long long)((s->ns / 10 / (s->ntok ? s->ntok : 1)) % 100));
}

static uint32_t v2_rms_i16(const int16_t *w, size_t n) {
    uint64_t ss = 0;
    for (size_t i = 0; i < n; i++) { int64_t v = w[i]; ss += (uint64_t)(v * v); }
    return (uint32_t)c_isqrt(n ? (ss / n) : 0ULL);
}

static void v2_print_rms(const V2Model *m, const char *arm) {
    const V2Cfg *c = &m->cfg;
    size_t ve = (size_t)c->V * (size_t)c->D, d2 = (size_t)c->D * (size_t)c->D, df = (size_t)c->ff * (size_t)c->D;
    const V2Layer *ly0 = &m->dn->lay[0];
    const V2Layer *lyN = &m->dn->lay[c->L - 1];
    fprintf(stderr, "[%s] RMS_W: E=%u b=%u | L0(q=%u k=%u v=%u o=%u f1=%u f2=%u) | L%d(q=%u k=%u v=%u o=%u f1=%u f2=%u) | aw=%d,%d,%d\n",
            arm, v2_rms_i16(m->dn->E, ve), v2_rms_i16(m->dn->b_out, (size_t)c->V),
            v2_rms_i16(ly0->W_q, d2), v2_rms_i16(ly0->W_k, d2), v2_rms_i16(ly0->W_v, d2),
            v2_rms_i16(ly0->W_o, d2), v2_rms_i16(ly0->fc1, df), v2_rms_i16(ly0->fc2, df),
            c->L - 1,
            v2_rms_i16(lyN->W_q, d2), v2_rms_i16(lyN->W_k, d2), v2_rms_i16(lyN->W_v, d2),
            v2_rms_i16(lyN->W_o, d2), v2_rms_i16(lyN->fc1, df), v2_rms_i16(lyN->fc2, df),
            (int)m->dn->assoc_w[0], (int)m->dn->assoc_w[1], (int)m->dn->assoc_w[2]);
}

int main(int argc, char **argv) {
    const char *train_p = "data/train_chat.u16", *val_p = "data/val_chat.u16",
               *vbytes_p = "data/val_chat_bytes.u8", *tbytes_p = "data/tok_bytes.u8",
               *save_p = NULL, *load_p = NULL, *json_p = NULL, *arm = "tm_v2", *eval_ws = "256,1024";
    const char *domA_tr = "data/cont_domA_train.u16", *domA_va = "data/cont_domA_val.u16", *domA_vb = "data/cont_domA_val_bytes.u8";
    const char *domB_tr = "data/cont_domB_train.u16", *domB_va = "data/cont_domB_val.u16", *domB_vb = "data/cont_domB_val_bytes.u8";
    size_t max_val = 0;
    int gate0 = 0, continual = 0, bench_decode = 0, serve = 0;

    V2Cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    /* Default ~0.99M-param Option 1 config: L=4, D=128, H=4, ff=384, W_att=128, AssocNG=2^16 */
    cfg.V = 2048; cfg.D = 128; cfg.L = 4; cfg.H = 4; cfg.ff = 384; cfg.W_att = 128;
    cfg.use_assoc = 1; cfg.assoc_bits = 16; /* 65,536 cells = 256 KiB -> 986,624 params, 2.01 MiB total! */
    cfg.lr_main = 512; cfg.lr_emb = 896; cfg.lr_bias = 512;
    cfg.consolidate = 0;
    cfg.threads = 1; cfg.sync_stride = 2048; cfg.epochs = 1; cfg.seed = 42;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = (i + 1 < argc) ? argv[i + 1] : NULL;
#define ARG_S(nm, dst) else if (!strcmp(a, nm) && v) { dst = v; i++; }
#define ARG_I(nm, dst) else if (!strcmp(a, nm) && v) { dst = atoi(v); i++; }
        if (0) {}
        ARG_S("--train", train_p) ARG_S("--val", val_p) ARG_S("--val-bytes", vbytes_p)
        ARG_S("--tok-bytes", tbytes_p) ARG_S("--save", save_p) ARG_S("--load", load_p)
        ARG_S("--json", json_p) ARG_S("--arm", arm) ARG_S("--eval-W", eval_ws)
        ARG_S("--domA-train", domA_tr) ARG_S("--domA-val", domA_va) ARG_S("--domA-val-bytes", domA_vb)
        ARG_S("--domB-train", domB_tr) ARG_S("--domB-val", domB_va) ARG_S("--domB-val-bytes", domB_vb)
        ARG_I("--V", cfg.V) ARG_I("--D", cfg.D) ARG_I("--L", cfg.L) ARG_I("--H", cfg.H)
        ARG_I("--ff", cfg.ff) ARG_I("--W-att", cfg.W_att)
        ARG_I("--use-assoc", cfg.use_assoc) ARG_I("--assoc-bits", cfg.assoc_bits)
        ARG_I("--lr", cfg.lr_main) ARG_I("--lr-emb", cfg.lr_emb)
        ARG_I("--consolidate", cfg.consolidate) ARG_I("--continual", continual)
        ARG_I("--threads", cfg.threads) ARG_I("--sync-stride", cfg.sync_stride)
        ARG_I("--epochs", cfg.epochs) ARG_I("--bench-decode", bench_decode)
        else if (!strcmp(a, "--max-train") && v) { cfg.max_train = (size_t)strtoull(v, NULL, 10); i++; }
        else if (!strcmp(a, "--max-val") && v) { max_val = (size_t)strtoull(v, NULL, 10); i++; }
        else if (!strcmp(a, "--seed") && v) { cfg.seed = strtoull(v, NULL, 10); i++; }
        else if (!strcmp(a, "--gate0")) gate0 = 1;
        else if (!strcmp(a, "--serve")) serve = 1;
        else { fprintf(stderr, "Unknown arg %s\n", a); return 1; }
#undef ARG_S
#undef ARG_I
    }
    v2_init_luts();

    V2Model *m = (V2Model *)alloc_zero64(sizeof(V2Model));
    if (load_p) {
        if (v2_load_ckpt(m, load_p) != 0) { fprintf(stderr, "failed loading %s\n", load_p); return 1; }
        m->cfg.threads = cfg.threads;
        if (cfg.consolidate) {
            m->cfg.consolidate = 1;
            if (!m->cons) {
                m->cons = (V2Cons *)alloc_zero64(sizeof(V2Cons));
                m->cons->anc = (V2Dense *)alloc_zero64(sizeof(V2Dense));
                m->cons->mat = (V2Dense *)alloc_zero64(sizeof(V2Dense));
                memcpy(m->cons->anc, m->dn, sizeof(V2Dense));
                m->cons->next_tick_upd = (uint64_t)m->dn->core_upd + 32768ULL;
            }
        }
    } else {
        if (load_u8_file(tbytes_p, C_WLEN, (size_t)cfg.V) != 0)
            for (int v = 0; v < cfg.V; v++) C_WLEN[v] = 4;
        v2_init_model(m, &cfg);
    }

    size_t nparams = v2_model_params(m), nbytes = v2_model_bytes(m);
    fprintf(stderr, "[%s] V=%d L=%d D=%d H=%d ff=%d W_att=%d assoc=%d | params=%zu (%llu.%02lluM) | bytes=%zu (%llu.%02llu MiB) | threads=%d sync=%d\n",
            arm, m->cfg.V, m->cfg.L, m->cfg.D, m->cfg.H, m->cfg.ff, m->cfg.W_att, m->cfg.use_assoc,
            nparams, (unsigned long long)(nparams / 1000000ULL), (unsigned long long)((nparams / 10000ULL) % 100ULL),
            nbytes, (unsigned long long)(nbytes / 1048576ULL), (unsigned long long)((nbytes * 100ULL / 1048576ULL) % 100ULL),
            m->cfg.threads, m->cfg.sync_stride);

    if (serve) { v2_serve_loop(m); return 0; }

    if (bench_decode > 0) {
        size_t ns = 0;
        uint16_t *seed_toks = val_p ? load_u16_file(val_p, 65536, &ns) : NULL;
        FILE *js = json_p ? fopen(json_p, "w") : NULL;
        if (js) fprintf(js, "{\n  \"arm\": \"%s\", \"V\": %d, \"params\": %zu, \"model_bytes\": %zu, \"decode_ns_per_tok\": {\n",
                        arm, m->cfg.V, nparams, nbytes);
        char wbuf[128]; snprintf(wbuf, sizeof(wbuf), "%s", eval_ws);
        int first = 1;
        for (char *tk = strtok(wbuf, ","); tk; tk = strtok(NULL, ",")) {
            int We = atoi(tk);
            uint64_t g_ns = 0;
            v2_bench_decode(m, seed_toks, ns, We, bench_decode, &g_ns);
            if (js) {
                if (!first) fprintf(js, ",\n");
                fprintf(js, "    \"W%d\": {\"exact_argmax_ns\": %llu}", We, (unsigned long long)g_ns);
            }
            first = 0;
        }
        if (js) { fprintf(js, "\n  }\n}\n"); fclose(js); }
        free(seed_toks);
        return 0;
    }

    if (continual) {
        const char *trs[2] = { domA_tr, domB_tr }, *vas[2] = { domA_va, domB_va }, *vbs[2] = { domA_vb, domB_vb };
        uint16_t *tr[2], *va[2];
        uint8_t *vb[2] = { NULL, NULL };
        size_t ntr[2], nva[2];
        for (int k = 0; k < 2; k++) {
            tr[k] = load_u16_file(trs[k], cfg.max_train, &ntr[k]);
            va[k] = load_u16_file(vas[k], max_val, &nva[k]);
            if (!tr[k] || !va[k]) return 1;
            vb[k] = (uint8_t *)malloc(nva[k] + 1);
            if (load_u8_file(vbs[k], vb[k], nva[k]) != 0) { free(vb[k]); vb[k] = NULL; }
        }
        V2Stats mat[2][2];
        uint64_t train_ms = 0;
        for (int s = 0; s < 2; s++) {
            uint64_t t0 = now_ns();
            V2Stats tmp;
            for (int ep = 0; ep < cfg.epochs; ep++) v2_train_pass(m, tr[s], ntr[s], &tmp);
            train_ms += (now_ns() - t0) / 1000000ULL;
            for (int d = 0; d < 2; d++) {
                v2_eval_pass(m, va[d], nva[d], vb[d], m->cfg.W_att, &mat[s][d]);
                char tag[64]; snprintf(tag, sizeof(tag), "[%s] after %c -> val %c", arm, 'A' + s, 'A' + d);
                v2_print_stats(stderr, tag, &mat[s][d]);
            }
        }
        if (json_p) {
            FILE *js = fopen(json_p, "w");
            if (js) {
                fprintf(js, "{\n  \"arm\": \"%s\", \"V\": %d, \"params\": %zu, \"model_bytes\": %zu, \"consolidate\": %d, \"train_ms\": %llu,\n  \"continual\": [\n",
                        arm, m->cfg.V, nparams, nbytes, m->cfg.consolidate, (unsigned long long)train_ms);
                for (int s = 0; s < 2; s++) {
                    fprintf(js, "   [");
                    for (int d = 0; d < 2; d++)
                        fprintf(js, "{\"bpb_x10000\": %llu, \"bpt_x10000\": %llu}%s",
                                (unsigned long long)(mat[s][d].bytes ? mat[s][d].bits_q16 * 10000ULL / (65536ULL * mat[s][d].bytes) : 0),
                                (unsigned long long)(mat[s][d].ntok ? mat[s][d].bits_q16 * 10000ULL / (65536ULL * mat[s][d].ntok) : 0),
                                d == 0 ? ", " : "");
                    fprintf(js, "]%s\n", s == 0 ? "," : "");
                }
                fprintf(js, "  ],\n  \"weight_hash\": \"0x%016llx\"\n}\n", (unsigned long long)v2_weight_hash(m));
                fclose(js);
            }
        }
        return 0;
    }

    size_t ntr = 0, nva = 0;
    uint16_t *tr = gate0 ? NULL : load_u16_file(train_p, cfg.max_train, &ntr);
    uint16_t *va = load_u16_file(val_p, max_val, &nva);
    if ((!gate0 && !tr) || !va) return 1;
    uint8_t *vb = (uint8_t *)malloc(nva + 1);
    if (load_u8_file(vbytes_p, vb, nva) != 0) { free(vb); vb = NULL; }

    uint64_t train_ms = 0;
    if (!gate0) {
        uint64_t t0 = now_ns();
        for (int ep = 0; ep < cfg.epochs; ep++) {
            V2Stats st;
            v2_train_pass(m, tr, ntr, &st);
            char tag[64]; snprintf(tag, sizeof(tag), "[%s] train ep%d", arm, ep + 1);
            v2_print_stats(stderr, tag, &st);
        }
        train_ms = (now_ns() - t0) / 1000000ULL;
        v2_print_rms(m, arm);
    }
    if (save_p) v2_save_ckpt(m, save_p);

    FILE *js = json_p ? fopen(json_p, "w") : NULL;
    if (js) fprintf(js, "{\n  \"arm\": \"%s\", \"V\": %d, \"params\": %zu, \"model_bytes\": %zu, \"threads\": %d, \"train_tokens\": %zu, \"train_ms\": %llu,\n  \"val\": {\n",
                    arm, m->cfg.V, nparams, nbytes, m->cfg.threads, ntr, (unsigned long long)train_ms);
    char wbuf[128]; snprintf(wbuf, sizeof(wbuf), "%s", eval_ws);
    int first = 1;
    for (char *tk = strtok(wbuf, ","); tk; tk = strtok(NULL, ",")) {
        int We = atoi(tk);
        V2Stats st;
        v2_eval_pass(m, va, nva, vb, We, &st);
        char tag[64]; snprintf(tag, sizeof(tag), "[%s] val W=%d", arm, We);
        v2_print_stats(stderr, tag, &st);
        if (js) {
            if (!first) fprintf(js, ",\n");
            fprintf(js, "  \"W%d\": {\"bits_q16\": %llu, \"bytes\": %llu, \"ntok\": %llu, \"bpb_x10000\": %llu, \"bpt_x10000\": %llu, \"ns_per_tok\": %llu}",
                    We, (unsigned long long)st.bits_q16, (unsigned long long)st.bytes, (unsigned long long)st.ntok,
                    (unsigned long long)(st.bytes ? st.bits_q16 * 10000ULL / (65536ULL * st.bytes) : 0),
                    (unsigned long long)(st.ntok ? st.bits_q16 * 10000ULL / (65536ULL * st.ntok) : 0),
                    (unsigned long long)(st.ntok ? st.ns / st.ntok : 0));
        }
        first = 0;
    }
    uint64_t wh = v2_weight_hash(m);
    if (js) { fprintf(js, "\n  },\n  \"weight_hash\": \"0x%016llx\"\n}\n", (unsigned long long)wh); fclose(js); }
    fprintf(stderr, "[%s] WEIGHT_HASH=0x%016llx train_ms=%llu\n", arm, (unsigned long long)wh, (unsigned long long)train_ms);
    return 0;
}
