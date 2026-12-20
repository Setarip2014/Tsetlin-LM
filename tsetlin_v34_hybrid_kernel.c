/*
 * tsetlin_v34_hybrid_kernel.c
 *
 * Track A — Pure-Integer, Zero-FP, Zero-BPTT `minGRU -> SemFreq Binary Tree` Hybrid (`v34`).
 *
 * Combines:
 *   1. Stacked `L`-layer `minGRU` state backbone (`L = 1..8`, `H` hidden width,
 *      `int8`, row-scaled packed `int4`, or SIMD-strided `5-trits/byte` ternary weights with
 *      `0 B` unpack RAM, `Q8` gate/candidate LUTs, exact `int8` `[-127, 127]` recurrent state,
 *      optional zero-byte 75/25 1-token channel shift, optional zero-byte variance-preserving
 *      residual skip, and exact integer `Int-RMSNorm` via `isqrt_u32`).
 *   2. Strictly forward-only, within-layer exact diagonal RTRL (`O(H^2)` `int16` eligibility
 *      traces `e_wz`, `e_wh` per layer, zero temporal BPTT) + strictly 1-step local gradient
 *      into `TokEmb[V, H]` + optional same-timestep instantaneous spatial gradient (`spatial_bp`).
 *   3. Depth-banded `O(log V)` `SemFreq` binary-tree readout (`int8`, `int4`, or `5-trits/byte`
 *      ternary with optional per-layer scales; coarse `d < coarse_cut` reads all `L` layers
 *      concatenated `L*H`; fine reads `F*H`) — replacing dense `H x V` softmax with ~9-12 integer
 *      dot products per token.
 *   4. Optional `v33.3`-compatible 4-head POPCNT induction (`H0u/H0b/H1/H2`) + `O(1)` Bayesian
 *      Dirichlet subtree cache (`H3`) added directly onto each internal tree-node logit.
 *   5. Deterministic OpenMP chunk-parallel training: each wave of `batch_chunks` chunks runs
 *      in parallel with private `e_wz/e_wh` traces and gradient accumulators, summed in fixed
 *      chunk order `ci = 0..bc-1` (bit-identical regardless of thread count `T`!) before
 *      pure-integer `L1-Adam` updates (`v28_integer_math.h`) on dirty rows only.
 *   6. Pure-integer streaming eval, standalone single-core greedy decode benchmark, and
 *      `v34_generate_batch_c` (greedy tree walk, exact ancestral, beam-`B` Top-`k` + `nr`).
 *
 * Strictly pure integer: 0 FP instructions in compiled `.so`, 0 FP type keywords.
 *
 * Compile:
 *   gcc -O3 -march=native -fopenmp -Wall -Wextra -Werror -shared -fPIC -I. \
 *       -o /tmp/libtsetlin_v34.so tsetlin_v34_hybrid_kernel.c
 */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX2__) && !defined(V34_FORCE_SCALAR)
#include <immintrin.h>
#elif defined(__ARM_NEON) && !defined(V34_FORCE_SCALAR)
#include <arm_neon.h>
#endif

#include "v28_scaling/v28_integer_math.h"

#define V34_MAX_L        8
#define V34_MAX_H        512
#define V34_MAX_WIN      4096
#define V34_MAX_DEPTH    24
#define V34_MAX_NODES    16384
#define V34_TOPK         4
#define V34_N_HEADS      5     /* 0=H0u, 1=H0b, 2=H1, 3=H2, 4=H3 */
#define V34_W_CAP_Q6     8128  /* 127 * 64 */
#define V34_W_CAP_I4_Q6  14280 /* 255 * 56: full uint8 int4 scale [1..255] */
#define V34_B_CAP_Q6     32768 /* 512 * 64 */
#define V34_SIG_HALF     512
#define V34_LUT_HALF     256
#define V34_MAX_BEAM     32

#if defined(__GNUC__) || defined(__clang__)
#define V34_INLINE   static inline __attribute__((always_inline))
#define V34_NOINLINE static __attribute__((noinline))
#else
#define V34_INLINE   static inline
#define V34_NOINLINE static
#endif

/* -------------------------------------------------------------------------
 * 1. Exact Pure-Integer Primitives (ZERO FP)
 * ------------------------------------------------------------------------- */

static inline uint64_t v34_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t v34_xs64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static inline int8_t v34_clamp_i8(int32_t x) {
    if (x < -127) return (int8_t)-127;
    if (x > 127)  return (int8_t)127;
    return (int8_t)x;
}

static inline int32_t v34_shr8_round(int32_t x) {
    return (x + 128 + (x >> 31)) >> 8;
}

static inline int32_t v34_shr_round(int32_t x, int sh) {
    if (sh <= 0) return x;
    int32_t h = 1 << (sh - 1);
    return (x + h + (x >> 31)) >> sh;
}

static inline int v34_row_bytes_i4(int n) {
    return (n + 1) >> 1;
}

static inline uint32_t v34_q6_to_nibble(int32_t wq6, int32_t denom, int32_t half) {
    int32_t q = (wq6 >= 0) ? ((wq6 + half) / denom) : -((-wq6 + half) / denom);
    if (q < -7) q = -7;
    else if (q > 7) q = 7;
    return (uint32_t)q & 0x0Fu;
}

/* Pack 1 row of Q6 weights into block-32/16 signed int4 ([-7, +7]) + Q3 uint8 scale. */
static inline void v34_pack_row_i4(const int16_t * __restrict__ w_q6, int n, uint8_t * __restrict__ dst_p4, uint8_t *dst_sc) {
    int32_t amax = 0;
    int64_t sum_abs = 0;
    for (int j = 0; j < n; j++) {
        int32_t a = (w_q6[j] < 0) ? -(int32_t)w_q6[j] : (int32_t)w_q6[j];
        if (a > amax) amax = a;
        sum_abs += (int64_t)a;
    }
    int32_t mean_abs = (n > 0) ? (int32_t)((sum_abs + (int64_t)(n >> 1)) / (int64_t)n) : 0;
    int32_t eff = mean_abs * 3;
    if (eff > amax) eff = amax;
    int32_t sc = (eff + 28) / 56; /* eff_i8 * 8 / 7 = eff_q6 / 56, covers [0..127] -> [1..145] <= 255 */
    if (sc < 1) sc = 1;
    else if (sc > 255) sc = 255;
    *dst_sc = (uint8_t)sc;

    int32_t denom = sc << 3;
    int32_t half = sc << 2;
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        uint8_t *pb = dst_p4 + (i >> 1);
        for (int k = 0; k < 16; k++) {
            uint32_t lo = v34_q6_to_nibble((int32_t)w_q6[i + k], denom, half);
            uint32_t hi = v34_q6_to_nibble((int32_t)w_q6[i + 16 + k], denom, half);
            pb[k] = (uint8_t)(lo | (hi << 4));
        }
    }
    for (; i + 16 <= n; i += 16) {
        uint8_t *pb = dst_p4 + (i >> 1);
        for (int k = 0; k < 8; k++) {
            uint32_t lo = v34_q6_to_nibble((int32_t)w_q6[i + k], denom, half);
            uint32_t hi = v34_q6_to_nibble((int32_t)w_q6[i + 8 + k], denom, half);
            pb[k] = (uint8_t)(lo | (hi << 4));
        }
    }
    for (; i < n; i += 2) {
        uint32_t lo = v34_q6_to_nibble((int32_t)w_q6[i], denom, half);
        uint32_t hi = (i + 1 < n) ? v34_q6_to_nibble((int32_t)w_q6[i + 1], denom, half) : 0u;
        dst_p4[i >> 1] = (uint8_t)(lo | (hi << 4));
    }
}

/* Unpack raw signed int4 nibbles ([-7, +7]) in exact block-32/16/tail order. */
static inline void v34_unpack_row_i4_raw(const uint8_t * __restrict__ p, int n, int8_t * __restrict__ dst_q) {
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        const uint8_t *pb = p + (i >> 1);
        for (int k = 0; k < 16; k++) {
            uint32_t u = (uint32_t)pb[k];
            dst_q[i + k]      = (int8_t)((int32_t)((u & 0x0Fu) ^ 8u) - 8);
            dst_q[i + 16 + k] = (int8_t)((int32_t)((u >> 4) ^ 8u) - 8);
        }
    }
    for (; i + 16 <= n; i += 16) {
        const uint8_t *pb = p + (i >> 1);
        for (int k = 0; k < 8; k++) {
            uint32_t u = (uint32_t)pb[k];
            dst_q[i + k]     = (int8_t)((int32_t)((u & 0x0Fu) ^ 8u) - 8);
            dst_q[i + 8 + k] = (int8_t)((int32_t)((u >> 4) ^ 8u) - 8);
        }
    }
    for (; i < n; i += 2) {
        uint32_t u = (uint32_t)p[i >> 1];
        dst_q[i] = (int8_t)((int32_t)((u & 0x0Fu) ^ 8u) - 8);
        if (i + 1 < n) dst_q[i + 1] = (int8_t)((int32_t)((u >> 4) ^ 8u) - 8);
    }
}

/* Unpack packed int4 row + Q3 scale to int8 [-127, 127]. */
static inline void v34_unpack_row_i4_scaled(const uint8_t * __restrict__ p, uint8_t sc_q3, int n, int8_t * __restrict__ dst_i8) {
    v34_unpack_row_i4_raw(p, n, dst_i8);
    int32_t sc = (int32_t)sc_q3;
    for (int j = 0; j < n; j++) {
        dst_i8[j] = v34_clamp_i8(v34_shr_round((int32_t)dst_i8[j] * sc, 3));
    }
}

static inline int v34_row_bytes_t5(int n) {
    return (n + 4) / 5;
}

static inline int v34_row_bytes_mode(int n, int bits) {
    if (bits == 2) return v34_row_bytes_t5(n);
    if (bits == 4) return v34_row_bytes_i4(n);
    return n;
}

static inline uint32_t v34_q6_to_trit_u(int32_t wq6, int32_t thr) {
    if (wq6 >= thr) return 2u;   /* +1 -> 2 */
    if (wq6 <= -thr) return 0u;  /* -1 -> 0 */
    return 1u;                   /*  0 -> 1 */
}

/*
 * Pack 1 row of Q6 weights into SIMD-strided 5-trits-per-byte ternary ({-1, 0, +1}) + Q1 uint8 scale.
 * Layout (exact (n+4)/5 bytes, 0 padding bytes, 0 LUT RAM, 0 shuffles on AVX2/NEON):
 *   - Block-80 (16 bytes): byte k (0..15) stores w[i + s*16 + k] for s = 0..4 in base-3 (0..242).
 *   - Block-40 ( 8 bytes): byte k (0.. 7) stores w[i + s* 8 + k] for s = 0..4 in base-3 (0..242).
 *   - Tail (< 40 elems):   sequential 5-trits-per-byte in base-3.
 * Effective int8 weight = trit * sc_q1 / 2 (covers [0.5 .. 127.5]).
 */
static inline void v34_pack_row_t5(const int16_t * __restrict__ w_q6, int n, uint8_t * __restrict__ dst_t5, uint8_t *dst_sc) {
    int64_t sum_abs = 0;
    for (int j = 0; j < n; j++) {
        int32_t w = (int32_t)w_q6[j];
        sum_abs += (int64_t)((w < 0) ? -w : w);
    }
    int32_t mean_abs = (n > 0) ? (int32_t)((sum_abs + (int64_t)(n >> 1)) / (int64_t)n) : 0;
    int32_t thr = mean_abs >> 1; /* BitNet b1.58: 0.5 * mean(|W|) */
    if (thr < 1) thr = 1;
    int64_t nz_sum = 0;
    int32_t nz_cnt = 0;
    for (int j = 0; j < n; j++) {
        int32_t w = (int32_t)w_q6[j];
        if (w >= thr) {
            nz_sum += (int64_t)w;
            nz_cnt++;
        } else if (w <= -thr) {
            nz_sum -= (int64_t)w;
            nz_cnt++;
        }
    }
    int32_t s_q6 = (nz_cnt > 0) ? (int32_t)((nz_sum + (int64_t)(nz_cnt >> 1)) / (int64_t)nz_cnt) : mean_abs;
    int32_t sc = (s_q6 + 16) >> 5; /* Q6 -> Q1 int8 scale */
    if (sc < 1) sc = 1;
    else if (sc > 255) sc = 255;
    *dst_sc = (uint8_t)sc;

    int i = 0, bo = 0;
    for (; i + 80 <= n; i += 80, bo += 16) {
        uint8_t *pb = dst_t5 + bo;
        for (int k = 0; k < 16; k++) {
            uint32_t b = v34_q6_to_trit_u((int32_t)w_q6[i + k], thr)
                       + v34_q6_to_trit_u((int32_t)w_q6[i + 16 + k], thr) * 3u
                       + v34_q6_to_trit_u((int32_t)w_q6[i + 32 + k], thr) * 9u
                       + v34_q6_to_trit_u((int32_t)w_q6[i + 48 + k], thr) * 27u
                       + v34_q6_to_trit_u((int32_t)w_q6[i + 64 + k], thr) * 81u;
            pb[k] = (uint8_t)b;
        }
    }
    if (i + 40 <= n) {
        uint8_t *pb = dst_t5 + bo;
        for (int k = 0; k < 8; k++) {
            uint32_t b = v34_q6_to_trit_u((int32_t)w_q6[i + k], thr)
                       + v34_q6_to_trit_u((int32_t)w_q6[i + 8 + k], thr) * 3u
                       + v34_q6_to_trit_u((int32_t)w_q6[i + 16 + k], thr) * 9u
                       + v34_q6_to_trit_u((int32_t)w_q6[i + 24 + k], thr) * 27u
                       + v34_q6_to_trit_u((int32_t)w_q6[i + 32 + k], thr) * 81u;
            pb[k] = (uint8_t)b;
        }
        i += 40;
        bo += 8;
    }
    for (; i < n; i += 5, bo++) {
        uint32_t b = 0u, p3 = 1u;
        for (int r = 0; r < 5; r++) {
            uint32_t tr = (i + r < n) ? v34_q6_to_trit_u((int32_t)w_q6[i + r], thr) : 1u;
            b += tr * p3;
            p3 *= 3u;
        }
        dst_t5[bo] = (uint8_t)b;
    }
}

/* Unpack raw signed trits ({-1, 0, +1}) in exact block-80/40/5 order (0 divisions: (q*171)>>9 == q/3). */
V34_NOINLINE void v34_unpack_row_t5_raw(const uint8_t * __restrict__ p, int n, int8_t * __restrict__ dst_t) {
    int i = 0, bo = 0;
    for (; i + 80 <= n; i += 80, bo += 16) {
        const uint8_t *pb = p + bo;
        for (int k = 0; k < 16; k++) {
            uint32_t q0 = (uint32_t)pb[k];
            uint32_t q1 = (q0 * 171u) >> 9; dst_t[i + k]      = (int8_t)((int32_t)(q0 - q1 * 3u) - 1);
            uint32_t q2 = (q1 * 171u) >> 9; dst_t[i + 16 + k] = (int8_t)((int32_t)(q1 - q2 * 3u) - 1);
            uint32_t q3 = (q2 * 171u) >> 9; dst_t[i + 32 + k] = (int8_t)((int32_t)(q2 - q3 * 3u) - 1);
            uint32_t q4 = (q3 * 171u) >> 9; dst_t[i + 48 + k] = (int8_t)((int32_t)(q3 - q4 * 3u) - 1);
            dst_t[i + 64 + k] = (int8_t)((int32_t)q4 - 1);
        }
    }
    if (i + 40 <= n) {
        const uint8_t *pb = p + bo;
        for (int k = 0; k < 8; k++) {
            uint32_t q0 = (uint32_t)pb[k];
            uint32_t q1 = (q0 * 171u) >> 9; dst_t[i + k]      = (int8_t)((int32_t)(q0 - q1 * 3u) - 1);
            uint32_t q2 = (q1 * 171u) >> 9; dst_t[i + 8 + k]  = (int8_t)((int32_t)(q1 - q2 * 3u) - 1);
            uint32_t q3 = (q2 * 171u) >> 9; dst_t[i + 16 + k] = (int8_t)((int32_t)(q2 - q3 * 3u) - 1);
            uint32_t q4 = (q3 * 171u) >> 9; dst_t[i + 24 + k] = (int8_t)((int32_t)(q3 - q4 * 3u) - 1);
            dst_t[i + 32 + k] = (int8_t)((int32_t)q4 - 1);
        }
        i += 40;
        bo += 8;
    }
    for (; i < n; i += 5, bo++) {
        uint32_t q = (uint32_t)p[bo];
        for (int r = 0; r < 5 && i + r < n; r++) {
            uint32_t qn = (q * 171u) >> 9;
            dst_t[i + r] = (int8_t)((int32_t)(q - qn * 3u) - 1);
            q = qn;
        }
    }
}

static inline uint32_t v34_isqrt_u32(uint32_t n) {
    uint32_t res = 0u;
    uint32_t bit = 1u << 30;
    while (bit > n) bit >>= 2;
    while (bit != 0u) {
        if (n >= res + bit) {
            n -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return res;
}

static inline int32_t v34_sig_err_q8(int bit, int32_t v, const uint16_t *sig_lut) {
    int32_t idx = v28_clamp_i32(v, -V34_SIG_HALF, V34_SIG_HALF) + V34_SIG_HALF;
    int32_t p = (int32_t)sig_lut[idx];
    int32_t eq16 = bit ? (65536 - p) : -p;
    return v28_shr_trunc(eq16, 8);
}

static const uint8_t V34_LN_FRAC_Q8[16] = {
    0, 16, 30, 44, 57, 70, 81, 93, 104, 114, 124, 134, 143, 152, 161, 169
};

static inline int32_t v34_ln_q4(uint32_t x) {
    if (x <= 1u) return 0;
    int e = 31 - __builtin_clz(x);
    uint32_t f = (e >= 4) ? ((x >> (e - 4)) & 15u) : ((x << (4 - e)) & 15u);
    int32_t q8 = e * 177 + ((e * 7) >> 4) + (int32_t)V34_LN_FRAC_Q8[f];
    return (q8 + 8) >> 4;
}

V34_INLINE int32_t v34_dot_i8(const int8_t * __restrict__ a, const int8_t * __restrict__ b, int n) {
    int i = 0;
    int32_t s = 0;
#if defined(__AVX2__) && !defined(V34_FORCE_SCALAR)
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    for (; i + 32 <= n; i += 32) {
        __m256i a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(a + i)));
        __m256i b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(b + i)));
        __m256i a1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(a + i + 16)));
        __m256i b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(b + i + 16)));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0, b0));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a1, b1));
    }
    for (; i + 16 <= n; i += 16) {
        __m256i a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(a + i)));
        __m256i b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(b + i)));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0, b0));
    }
    acc0 = _mm256_add_epi32(acc0, acc1);
    __m128i lo = _mm256_castsi256_si128(acc0);
    __m128i hi = _mm256_extracti128_si256(acc0, 1);
    __m128i v = _mm_add_epi32(lo, hi);
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1));
    s = _mm_cvtsi128_si32(v);
#elif defined(__ARM_NEON) && !defined(V34_FORCE_SCALAR)
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
#ifdef __ARM_FEATURE_DOTPROD
    for (; i + 32 <= n; i += 32) {
        acc0 = vdotq_s32(acc0, vld1q_s8(a + i), vld1q_s8(b + i));
        acc1 = vdotq_s32(acc1, vld1q_s8(a + i + 16), vld1q_s8(b + i + 16));
    }
    for (; i + 16 <= n; i += 16) {
        acc0 = vdotq_s32(acc0, vld1q_s8(a + i), vld1q_s8(b + i));
    }
#else
    /* Overflow-free for all int8 including -128: vmull_s8 -> int16 (<=16384), vpadalq_s16 -> int32 */
    for (; i + 16 <= n; i += 16) {
        int8x16_t va = vld1q_s8(a + i);
        int8x16_t vb = vld1q_s8(b + i);
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(va), vget_low_s8(vb)));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_high_s8(va), vget_high_s8(vb)));
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = vpadalq_s16(acc0, vmull_s8(vld1_s8(a + i), vld1_s8(b + i)));
    }
#endif
    acc0 = vaddq_s32(acc0, acc1);
#ifdef __aarch64__
    s = vaddvq_s32(acc0);
#else
    int32x2_t vp = vpadd_s32(vget_low_s32(acc0), vget_high_s32(acc0));
    s = vget_lane_s32(vpadd_s32(vp, vp), 0);
#endif
#endif
    for (; i < n; i++) s += (int32_t)a[i] * (int32_t)b[i];
    return s;
}

/* Bit-exact block-32/16 signed int4 x int8 dot product (0 shuffles on NEON/AVX2, 0 B unpack). */
V34_INLINE int32_t v34_dot_i4_i8(const uint8_t * __restrict__ p, const int8_t * __restrict__ x, int n) {
    int i = 0;
    int32_t s = 0;
#if defined(__AVX2__) && !defined(V34_FORCE_SCALAR)
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    for (; i + 32 <= n; i += 32) {
        __m256i p16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(p + (i >> 1))));
        __m256i wlo = _mm256_srai_epi16(_mm256_slli_epi16(p16, 12), 12);
        __m256i whi = _mm256_srai_epi16(p16, 4);
        __m256i xlo = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(x + i)));
        __m256i xhi = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(x + i + 16)));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(wlo, xlo));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(whi, xhi));
    }
    acc0 = _mm256_add_epi32(acc0, acc1);
    __m128i lo = _mm256_castsi256_si128(acc0);
    __m128i hi = _mm256_extracti128_si256(acc0, 1);
    __m128i v = _mm_add_epi32(lo, hi);
    for (; i + 16 <= n; i += 16) {
        __m128i p16 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(p + (i >> 1))));
        __m128i wlo = _mm_srai_epi16(_mm_slli_epi16(p16, 12), 12);
        __m128i whi = _mm_srai_epi16(p16, 4);
        __m128i xlo = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(x + i)));
        __m128i xhi = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(x + i + 8)));
        v = _mm_add_epi32(v, _mm_madd_epi16(wlo, xlo));
        v = _mm_add_epi32(v, _mm_madd_epi16(whi, xhi));
    }
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1));
    s = _mm_cvtsi128_si32(v);
#elif defined(__ARM_NEON) && !defined(V34_FORCE_SCALAR)
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
#ifdef __ARM_FEATURE_DOTPROD
    for (; i + 32 <= n; i += 32) {
        int8x16_t pk = vld1q_s8((const int8_t *)(p + (i >> 1)));
        int8x16_t wlo = vshrq_n_s8(vshlq_n_s8(pk, 4), 4);
        int8x16_t whi = vshrq_n_s8(pk, 4);
        acc0 = vdotq_s32(acc0, wlo, vld1q_s8(x + i));
        acc1 = vdotq_s32(acc1, whi, vld1q_s8(x + i + 16));
    }
    for (; i + 16 <= n; i += 16) {
        int8x8_t pk = vld1_s8((const int8_t *)(p + (i >> 1)));
        int8x8_t wlo = vshr_n_s8(vshl_n_s8(pk, 4), 4);
        int8x8_t whi = vshr_n_s8(pk, 4);
        acc0 = vdotq_s32(acc0, vcombine_s8(wlo, whi), vld1q_s8(x + i));
    }
#else
    for (; i + 32 <= n; i += 32) {
        int8x16_t pk = vld1q_s8((const int8_t *)(p + (i >> 1)));
        int8x16_t wlo = vshrq_n_s8(vshlq_n_s8(pk, 4), 4);
        int8x16_t whi = vshrq_n_s8(pk, 4);
        int8x16_t x0 = vld1q_s8(x + i);
        int8x16_t x1 = vld1q_s8(x + i + 16);
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(wlo), vget_low_s8(x0)));
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_high_s8(wlo), vget_high_s8(x0)));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_low_s8(whi), vget_low_s8(x1)));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_high_s8(whi), vget_high_s8(x1)));
    }
    for (; i + 16 <= n; i += 16) {
        int8x8_t pk = vld1_s8((const int8_t *)(p + (i >> 1)));
        int8x8_t wlo = vshr_n_s8(vshl_n_s8(pk, 4), 4);
        int8x8_t whi = vshr_n_s8(pk, 4);
        acc0 = vpadalq_s16(acc0, vmull_s8(wlo, vld1_s8(x + i)));
        acc1 = vpadalq_s16(acc1, vmull_s8(whi, vld1_s8(x + i + 8)));
    }
#endif
    acc0 = vaddq_s32(acc0, acc1);
#ifdef __aarch64__
    s = vaddvq_s32(acc0);
#else
    int32x2_t vp = vpadd_s32(vget_low_s32(acc0), vget_high_s32(acc0));
    s = vget_lane_s32(vpadd_s32(vp, vp), 0);
#endif
#else
    for (; i + 32 <= n; i += 32) {
        const uint8_t *pb = p + (i >> 1);
        for (int k = 0; k < 16; k++) {
            uint32_t u = (uint32_t)pb[k];
            int32_t lo = (int32_t)((u & 0x0Fu) ^ 8u) - 8;
            int32_t hi = (int32_t)((u >> 4) ^ 8u) - 8;
            s += lo * (int32_t)x[i + k] + hi * (int32_t)x[i + 16 + k];
        }
    }
    for (; i + 16 <= n; i += 16) {
        const uint8_t *pb = p + (i >> 1);
        for (int k = 0; k < 8; k++) {
            uint32_t u = (uint32_t)pb[k];
            int32_t lo = (int32_t)((u & 0x0Fu) ^ 8u) - 8;
            int32_t hi = (int32_t)((u >> 4) ^ 8u) - 8;
            s += lo * (int32_t)x[i + k] + hi * (int32_t)x[i + 8 + k];
        }
    }
#endif
    for (; i < n; i += 2) {
        uint32_t u = (uint32_t)p[i >> 1];
        int32_t lo = (int32_t)((u & 0x0Fu) ^ 8u) - 8;
        s += lo * (int32_t)x[i];
        if (i + 1 < n) {
            int32_t hi = (int32_t)((u >> 4) ^ 8u) - 8;
            s += hi * (int32_t)x[i + 1];
        }
    }
    return s;
}

/* Bit-exact block-80/40/5 ternary (5 trits/byte) x int8 dot product (0 LUTs, 0 shuffles, 0 B unpack). */
V34_NOINLINE int32_t v34_dot_t5_i8(const uint8_t * __restrict__ p, const int8_t * __restrict__ x, int n) {
    int i = 0, bo = 0;
    int32_t s = 0;
#if defined(__AVX2__) && !defined(V34_FORCE_SCALAR)
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    const __m256i c171 = _mm256_set1_epi16(171);
    const __m256i c3   = _mm256_set1_epi16(3);
    const __m256i c1   = _mm256_set1_epi16(1);
    for (; i + 80 <= n; i += 80, bo += 16) {
        __m256i q0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p + bo)));
        __m256i q1 = _mm256_srli_epi16(_mm256_mullo_epi16(q0, c171), 9);
        __m256i t0 = _mm256_sub_epi16(_mm256_sub_epi16(q0, _mm256_mullo_epi16(q1, c3)), c1);
        __m256i q2 = _mm256_srli_epi16(_mm256_mullo_epi16(q1, c171), 9);
        __m256i t1 = _mm256_sub_epi16(_mm256_sub_epi16(q1, _mm256_mullo_epi16(q2, c3)), c1);
        __m256i q3 = _mm256_srli_epi16(_mm256_mullo_epi16(q2, c171), 9);
        __m256i t2 = _mm256_sub_epi16(_mm256_sub_epi16(q2, _mm256_mullo_epi16(q3, c3)), c1);
        __m256i q4 = _mm256_srli_epi16(_mm256_mullo_epi16(q3, c171), 9);
        __m256i t3 = _mm256_sub_epi16(_mm256_sub_epi16(q3, _mm256_mullo_epi16(q4, c3)), c1);
        __m256i t4 = _mm256_sub_epi16(q4, c1);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(t0, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(x + i)))));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(t1, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(x + i + 16)))));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(t2, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(x + i + 32)))));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(t3, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(x + i + 48)))));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(t4, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(x + i + 64)))));
    }
    acc0 = _mm256_add_epi32(acc0, acc1);
    __m128i v = _mm_add_epi32(_mm256_castsi256_si128(acc0), _mm256_extracti128_si256(acc0, 1));
    if (i + 40 <= n) {
        const __m128i d171 = _mm_set1_epi16(171);
        const __m128i d3   = _mm_set1_epi16(3);
        const __m128i d1   = _mm_set1_epi16(1);
        __m128i q0 = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(p + bo)));
        __m128i q1 = _mm_srli_epi16(_mm_mullo_epi16(q0, d171), 9);
        __m128i t0 = _mm_sub_epi16(_mm_sub_epi16(q0, _mm_mullo_epi16(q1, d3)), d1);
        __m128i q2 = _mm_srli_epi16(_mm_mullo_epi16(q1, d171), 9);
        __m128i t1 = _mm_sub_epi16(_mm_sub_epi16(q1, _mm_mullo_epi16(q2, d3)), d1);
        __m128i q3 = _mm_srli_epi16(_mm_mullo_epi16(q2, d171), 9);
        __m128i t2 = _mm_sub_epi16(_mm_sub_epi16(q2, _mm_mullo_epi16(q3, d3)), d1);
        __m128i q4 = _mm_srli_epi16(_mm_mullo_epi16(q3, d171), 9);
        __m128i t3 = _mm_sub_epi16(_mm_sub_epi16(q3, _mm_mullo_epi16(q4, d3)), d1);
        __m128i t4 = _mm_sub_epi16(q4, d1);
        v = _mm_add_epi32(v, _mm_madd_epi16(t0, _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(x + i)))));
        v = _mm_add_epi32(v, _mm_madd_epi16(t1, _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(x + i + 8)))));
        v = _mm_add_epi32(v, _mm_madd_epi16(t2, _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(x + i + 16)))));
        v = _mm_add_epi32(v, _mm_madd_epi16(t3, _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(x + i + 24)))));
        v = _mm_add_epi32(v, _mm_madd_epi16(t4, _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(x + i + 32)))));
        i += 40;
        bo += 8;
    }
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1));
    s = _mm_cvtsi128_si32(v);
#elif defined(__ARM_NEON) && !defined(V34_FORCE_SCALAR)
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    const int8x16_t c1_16 = vdupq_n_s8(1);
    const int8x8_t  c1_8  = vdup_n_s8(1);
    for (; i + 80 <= n; i += 80, bo += 16) {
        uint8x16_t raw = vld1q_u8(p + bo);
        uint16x8_t q0l = vmovl_u8(vget_low_u8(raw));
        uint16x8_t q0h = vmovl_u8(vget_high_u8(raw));
        uint16x8_t q1l = vshrq_n_u16(vmulq_n_u16(q0l, 171), 9);
        uint16x8_t q1h = vshrq_n_u16(vmulq_n_u16(q0h, 171), 9);
        int8x16_t t0 = vsubq_s8(vcombine_s8(
            vreinterpret_s8_u8(vmovn_u16(vsubq_u16(q0l, vmulq_n_u16(q1l, 3)))),
            vreinterpret_s8_u8(vmovn_u16(vsubq_u16(q0h, vmulq_n_u16(q1h, 3))))), c1_16);
        uint16x8_t q2l = vshrq_n_u16(vmulq_n_u16(q1l, 171), 9);
        uint16x8_t q2h = vshrq_n_u16(vmulq_n_u16(q1h, 171), 9);
        int8x16_t t1 = vsubq_s8(vcombine_s8(
            vreinterpret_s8_u8(vmovn_u16(vsubq_u16(q1l, vmulq_n_u16(q2l, 3)))),
            vreinterpret_s8_u8(vmovn_u16(vsubq_u16(q1h, vmulq_n_u16(q2h, 3))))), c1_16);
        uint16x8_t q3l = vshrq_n_u16(vmulq_n_u16(q2l, 171), 9);
        uint16x8_t q3h = vshrq_n_u16(vmulq_n_u16(q2h, 171), 9);
        int8x16_t t2 = vsubq_s8(vcombine_s8(
            vreinterpret_s8_u8(vmovn_u16(vsubq_u16(q2l, vmulq_n_u16(q3l, 3)))),
            vreinterpret_s8_u8(vmovn_u16(vsubq_u16(q2h, vmulq_n_u16(q3h, 3))))), c1_16);
        uint16x8_t q4l = vshrq_n_u16(vmulq_n_u16(q3l, 171), 9);
        uint16x8_t q4h = vshrq_n_u16(vmulq_n_u16(q3h, 171), 9);
        int8x16_t t3 = vsubq_s8(vcombine_s8(
            vreinterpret_s8_u8(vmovn_u16(vsubq_u16(q3l, vmulq_n_u16(q4l, 3)))),
            vreinterpret_s8_u8(vmovn_u16(vsubq_u16(q3h, vmulq_n_u16(q4h, 3))))), c1_16);
        int8x16_t t4 = vsubq_s8(vcombine_s8(
            vreinterpret_s8_u8(vmovn_u16(q4l)),
            vreinterpret_s8_u8(vmovn_u16(q4h))), c1_16);
#ifdef __ARM_FEATURE_DOTPROD
        acc0 = vdotq_s32(acc0, t0, vld1q_s8(x + i));
        acc1 = vdotq_s32(acc1, t1, vld1q_s8(x + i + 16));
        acc0 = vdotq_s32(acc0, t2, vld1q_s8(x + i + 32));
        acc1 = vdotq_s32(acc1, t3, vld1q_s8(x + i + 48));
        acc0 = vdotq_s32(acc0, t4, vld1q_s8(x + i + 64));
#else
        int8x16_t x0 = vld1q_s8(x + i), x1 = vld1q_s8(x + i + 16), x2 = vld1q_s8(x + i + 32);
        int8x16_t x3 = vld1q_s8(x + i + 48), x4 = vld1q_s8(x + i + 64);
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(t0), vget_low_s8(x0)));
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_high_s8(t0), vget_high_s8(x0)));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_low_s8(t1), vget_low_s8(x1)));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_high_s8(t1), vget_high_s8(x1)));
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(t2), vget_low_s8(x2)));
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_high_s8(t2), vget_high_s8(x2)));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_low_s8(t3), vget_low_s8(x3)));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_high_s8(t3), vget_high_s8(x3)));
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(t4), vget_low_s8(x4)));
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_high_s8(t4), vget_high_s8(x4)));
#endif
    }
    if (i + 40 <= n) {
        uint16x8_t q0 = vmovl_u8(vld1_u8(p + bo));
        uint16x8_t q1 = vshrq_n_u16(vmulq_n_u16(q0, 171), 9);
        int8x8_t t0 = vsub_s8(vreinterpret_s8_u8(vmovn_u16(vsubq_u16(q0, vmulq_n_u16(q1, 3)))), c1_8);
        uint16x8_t q2 = vshrq_n_u16(vmulq_n_u16(q1, 171), 9);
        int8x8_t t1 = vsub_s8(vreinterpret_s8_u8(vmovn_u16(vsubq_u16(q1, vmulq_n_u16(q2, 3)))), c1_8);
        uint16x8_t q3 = vshrq_n_u16(vmulq_n_u16(q2, 171), 9);
        int8x8_t t2 = vsub_s8(vreinterpret_s8_u8(vmovn_u16(vsubq_u16(q2, vmulq_n_u16(q3, 3)))), c1_8);
        uint16x8_t q4 = vshrq_n_u16(vmulq_n_u16(q3, 171), 9);
        int8x8_t t3 = vsub_s8(vreinterpret_s8_u8(vmovn_u16(vsubq_u16(q3, vmulq_n_u16(q4, 3)))), c1_8);
        int8x8_t t4 = vsub_s8(vreinterpret_s8_u8(vmovn_u16(q4)), c1_8);
#ifdef __ARM_FEATURE_DOTPROD
        acc0 = vdotq_s32(acc0, vcombine_s8(t0, t1), vld1q_s8(x + i));
        acc1 = vdotq_s32(acc1, vcombine_s8(t2, t3), vld1q_s8(x + i + 16));
        acc0 = vpadalq_s16(acc0, vmull_s8(t4, vld1_s8(x + i + 32)));
#else
        acc0 = vpadalq_s16(acc0, vmull_s8(t0, vld1_s8(x + i)));
        acc1 = vpadalq_s16(acc1, vmull_s8(t1, vld1_s8(x + i + 8)));
        acc0 = vpadalq_s16(acc0, vmull_s8(t2, vld1_s8(x + i + 16)));
        acc1 = vpadalq_s16(acc1, vmull_s8(t3, vld1_s8(x + i + 24)));
        acc0 = vpadalq_s16(acc0, vmull_s8(t4, vld1_s8(x + i + 32)));
#endif
        i += 40;
        bo += 8;
    }
    acc0 = vaddq_s32(acc0, acc1);
#ifdef __aarch64__
    s = vaddvq_s32(acc0);
#else
    int32x2_t vp = vpadd_s32(vget_low_s32(acc0), vget_high_s32(acc0));
    s = vget_lane_s32(vpadd_s32(vp, vp), 0);
#endif
#else
    for (; i + 80 <= n; i += 80, bo += 16) {
        const uint8_t *pb = p + bo;
        for (int k = 0; k < 16; k++) {
            uint32_t q0 = (uint32_t)pb[k];
            uint32_t q1 = (q0 * 171u) >> 9; int32_t t0 = (int32_t)(q0 - q1 * 3u) - 1;
            uint32_t q2 = (q1 * 171u) >> 9; int32_t t1 = (int32_t)(q1 - q2 * 3u) - 1;
            uint32_t q3 = (q2 * 171u) >> 9; int32_t t2 = (int32_t)(q2 - q3 * 3u) - 1;
            uint32_t q4 = (q3 * 171u) >> 9; int32_t t3 = (int32_t)(q3 - q4 * 3u) - 1;
            int32_t t4 = (int32_t)q4 - 1;
            s += t0 * (int32_t)x[i + k]
               + t1 * (int32_t)x[i + 16 + k]
               + t2 * (int32_t)x[i + 32 + k]
               + t3 * (int32_t)x[i + 48 + k]
               + t4 * (int32_t)x[i + 64 + k];
        }
    }
    if (i + 40 <= n) {
        const uint8_t *pb = p + bo;
        for (int k = 0; k < 8; k++) {
            uint32_t q0 = (uint32_t)pb[k];
            uint32_t q1 = (q0 * 171u) >> 9; int32_t t0 = (int32_t)(q0 - q1 * 3u) - 1;
            uint32_t q2 = (q1 * 171u) >> 9; int32_t t1 = (int32_t)(q1 - q2 * 3u) - 1;
            uint32_t q3 = (q2 * 171u) >> 9; int32_t t2 = (int32_t)(q2 - q3 * 3u) - 1;
            uint32_t q4 = (q3 * 171u) >> 9; int32_t t3 = (int32_t)(q3 - q4 * 3u) - 1;
            int32_t t4 = (int32_t)q4 - 1;
            s += t0 * (int32_t)x[i + k]
               + t1 * (int32_t)x[i + 8 + k]
               + t2 * (int32_t)x[i + 16 + k]
               + t3 * (int32_t)x[i + 24 + k]
               + t4 * (int32_t)x[i + 32 + k];
        }
        i += 40;
        bo += 8;
    }
#endif
    for (; i < n; i += 5, bo++) {
        uint32_t q = (uint32_t)p[bo];
        for (int r = 0; r < 5 && i + r < n; r++) {
            uint32_t qn = (q * 171u) >> 9;
            int32_t tr = (int32_t)(q - qn * 3u) - 1;
            s += tr * (int32_t)x[i + r];
            q = qn;
        }
    }
    return s;
}

/* Return active SIMD int8/int4/t5 dot-product path: 0=scalar, 1=avx2, 2=neon, 3=neon_dotprod */
int32_t v34_simd_mode_c(void) {
#if defined(__AVX2__) && !defined(V34_FORCE_SCALAR)
    return 1;
#elif defined(__ARM_NEON) && !defined(V34_FORCE_SCALAR)
#ifdef __ARM_FEATURE_DOTPROD
    return 3;
#else
    return 2;
#endif
#else
    return 0;
#endif
}

int32_t v34_dot_i8_c(const int8_t *a, const int8_t *b, int32_t n) {
    return v34_dot_i8(a, b, n);
}

int32_t v34_dot_i4_i8_c(const uint8_t *p, const int8_t *x, int32_t n) {
    return v34_dot_i4_i8(p, x, n);
}

int32_t v34_dot_t5_i8_c(const uint8_t *p, const int8_t *x, int32_t n) {
    return v34_dot_t5_i8(p, x, n);
}

void v34_pack_rows_i4_c(
    const int16_t *w_q6, int32_t n_rows, int32_t cols, uint8_t *dst_p4, uint8_t *dst_sc
) {
    int rb = v34_row_bytes_i4(cols);
    for (int32_t r = 0; r < n_rows; r++) {
        v34_pack_row_i4(w_q6 + (size_t)r * cols, cols, dst_p4 + (size_t)r * rb, dst_sc + r);
    }
}

void v34_unpack_rows_i4_c(
    const uint8_t *p4, const uint8_t *sc, int32_t n_rows, int32_t cols, int8_t *dst_i8
) {
    int rb = v34_row_bytes_i4(cols);
    for (int32_t r = 0; r < n_rows; r++) {
        v34_unpack_row_i4_scaled(p4 + (size_t)r * rb, sc[r], cols, dst_i8 + (size_t)r * cols);
    }
}

void v34_pack_rows_t5_c(
    const int16_t *w_q6, int32_t n_rows, int32_t cols, uint8_t *dst_t5, uint8_t *dst_sc
) {
    int rb = v34_row_bytes_t5(cols);
    for (int32_t r = 0; r < n_rows; r++) {
        v34_pack_row_t5(w_q6 + (size_t)r * cols, cols, dst_t5 + (size_t)r * rb, dst_sc + r);
    }
}

void v34_pack_rows_per_layer_c(
    const int16_t *w_q6, int32_t n_rows, int32_t n_ly, int32_t H, int32_t bits,
    uint8_t *dst_pk, uint8_t *dst_sc
) {
    int rb_h = v34_row_bytes_mode(H, bits);
    size_t row_w = (size_t)n_ly * (size_t)H;
    size_t row_b = (size_t)n_ly * (size_t)rb_h;
    for (int32_t r = 0; r < n_rows; r++) {
        const int16_t *src = w_q6 + (size_t)r * row_w;
        uint8_t *dp = dst_pk + (size_t)r * row_b;
        uint8_t *ds = dst_sc + (size_t)r * n_ly;
        if (bits == 2) {
            for (int32_t l = 0; l < n_ly; l++) {
                v34_pack_row_t5(src + (size_t)l * H, H, dp + (size_t)l * rb_h, ds + l);
            }
        } else {
            for (int32_t l = 0; l < n_ly; l++) {
                v34_pack_row_i4(src + (size_t)l * H, H, dp + (size_t)l * rb_h, ds + l);
            }
        }
    }
}

static inline void v34_unpack_row_t5_scaled(const uint8_t * __restrict__ p, uint8_t sc_q1, int n, int8_t * __restrict__ dst_i8) {
    v34_unpack_row_t5_raw(p, n, dst_i8);
    int32_t sc = (int32_t)sc_q1;
    for (int j = 0; j < n; j++) {
        dst_i8[j] = v34_clamp_i8(v34_shr_round((int32_t)dst_i8[j] * sc, 1));
    }
}

void v34_unpack_rows_t5_c(
    const uint8_t *t5, const uint8_t *sc, int32_t n_rows, int32_t cols, int8_t *dst_i8
) {
    int rb = v34_row_bytes_t5(cols);
    for (int32_t r = 0; r < n_rows; r++) {
        v34_unpack_row_t5_scaled(t5 + (size_t)r * rb, sc[r], cols, dst_i8 + (size_t)r * cols);
    }
}

void v34_unpack_rows_per_layer_c(
    const uint8_t *pk, const uint8_t *sc, int32_t n_rows, int32_t n_ly, int32_t H, int32_t bits,
    int8_t *dst_i8
) {
    int rb_h = v34_row_bytes_mode(H, bits);
    size_t row_w = (size_t)n_ly * (size_t)H;
    size_t row_b = (size_t)n_ly * (size_t)rb_h;
    for (int32_t r = 0; r < n_rows; r++) {
        const uint8_t *sp = pk + (size_t)r * row_b;
        const uint8_t *ss = sc + (size_t)r * n_ly;
        int8_t *dst = dst_i8 + (size_t)r * row_w;
        if (bits == 2) {
            for (int32_t l = 0; l < n_ly; l++) {
                v34_unpack_row_t5_scaled(sp + (size_t)l * rb_h, ss[l], H, dst + (size_t)l * H);
            }
        } else {
            for (int32_t l = 0; l < n_ly; l++) {
                v34_unpack_row_i4_scaled(sp + (size_t)l * rb_h, ss[l], H, dst + (size_t)l * H);
            }
        }
    }
}

/* -------------------------------------------------------------------------
 * 2. Lightweight H0-H3 POPCNT Induction & Dirichlet Subtree Cache Context
 * ------------------------------------------------------------------------- */

typedef struct {
    uint16_t ring_tok[V34_MAX_WIN];
    uint64_t ring_c64[V34_MAX_WIN];
    int32_t  ring_len;
    int32_t  ring_pos;
    uint16_t cache_c0[V34_MAX_NODES];
    uint16_t cache_c1[V34_MAX_NODES];
    uint16_t h3_ring[V34_MAX_WIN];
    int32_t  h3_len;
    int32_t  h3_pos;
} V34AttnCtx;

typedef struct {
    uint16_t tok[4][V34_TOPK];
    int16_t  wt[4][V34_TOPK];
    int16_t  sc[4][V34_TOPK];
    uint8_t  cnt[4];
} V34AttnCands;

static inline void v34_attn_reset(V34AttnCtx *st, int n_nodes, int use_h3) {
    st->ring_len = 0;
    st->ring_pos = 0;
    if (use_h3 && (st->h3_len > 0 || st->h3_pos > 0)) {
        memset(st->cache_c0, 0, (size_t)n_nodes * sizeof(uint16_t));
        memset(st->cache_c1, 0, (size_t)n_nodes * sizeof(uint16_t));
    }
    st->h3_len = 0;
    st->h3_pos = 0;
}

static inline void v34_topk_ins(V34AttnCands *ac, int h, uint16_t tok, int16_t sc, int16_t wt) {
    int n = (int)ac->cnt[h];
    for (int k = 0; k < n; k++) {
        if (ac->tok[h][k] == tok) {
            if (sc > ac->sc[h][k]) ac->sc[h][k] = sc;
            int32_t nw = (int32_t)ac->wt[h][k] + (int32_t)wt;
            ac->wt[h][k] = (int16_t)(nw > 512 ? 512 : nw);
            return;
        }
    }
    int pos = n;
    if (n == V34_TOPK) {
        if (sc <= ac->sc[h][V34_TOPK - 1]) return;
        pos = V34_TOPK - 1;
    } else {
        ac->cnt[h] = (uint8_t)(n + 1);
    }
    while (pos > 0 && sc > ac->sc[h][pos - 1]) {
        ac->tok[h][pos] = ac->tok[h][pos - 1];
        ac->sc[h][pos]  = ac->sc[h][pos - 1];
        ac->wt[h][pos]  = ac->wt[h][pos - 1];
        pos--;
    }
    ac->tok[h][pos] = tok;
    ac->sc[h][pos]  = sc;
    ac->wt[h][pos]  = wt;
}

static inline void v34_h3_add(
    V34AttnCtx *st, uint16_t tok, int delta, int MD,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits
) {
    int pl = (int)path_len[tok];
    const int32_t *pn = path_nodes + (size_t)tok * MD;
    const uint8_t *pb = path_bits + (size_t)tok * MD;
    if (delta > 0) {
        for (int d = 0; d < pl; d++) {
            int32_t nd = pn[d];
            if (pb[d]) { if (st->cache_c1[nd] < 65000) st->cache_c1[nd]++; }
            else       { if (st->cache_c0[nd] < 65000) st->cache_c0[nd]++; }
        }
    } else {
        for (int d = 0; d < pl; d++) {
            int32_t nd = pn[d];
            if (pb[d]) { if (st->cache_c1[nd] > 0) st->cache_c1[nd]--; }
            else       { if (st->cache_c0[nd] > 0) st->cache_c0[nd]--; }
        }
    }
}

static inline void v34_attn_push(
    V34AttnCtx *st, uint16_t tok, uint64_t c64,
    int use_h3, int h3_win, int MD,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits
) {
    const int WM = V34_MAX_WIN - 1;
    st->ring_tok[st->ring_pos] = tok;
    st->ring_c64[st->ring_pos] = c64;
    st->ring_pos = (st->ring_pos + 1) & WM;
    if (st->ring_len < V34_MAX_WIN) st->ring_len++;
    if (use_h3 && h3_win > 0) {
        int hw = (h3_win <= V34_MAX_WIN) ? h3_win : V34_MAX_WIN;
        if (st->h3_len >= hw) {
            uint16_t old = st->h3_ring[st->h3_pos];
            v34_h3_add(st, old, -1, MD, path_len, path_nodes, path_bits);
        } else {
            st->h3_len++;
        }
        st->h3_ring[st->h3_pos] = tok;
        st->h3_pos++;
        if (st->h3_pos >= hw) st->h3_pos = 0;
        v34_h3_add(st, tok, +1, MD, path_len, path_nodes, path_bits);
    }
}

static inline void v34_attn_extract(
    const V34AttnCtx *st, int attn_win, int h2_win, int head_mask, V34AttnCands *ac
) {
    ac->cnt[0] = ac->cnt[1] = ac->cnt[2] = ac->cnt[3] = 0;
    if ((head_mask & 7) == 0 || st->ring_len < 3 || attn_win < 3) return;
    const int WM = V34_MAX_WIN - 1;
    int len = st->ring_len, rp = st->ring_pos;
    int i1 = (rp - 1) & WM;
    uint16_t t1 = st->ring_tok[i1], t2 = st->ring_tok[(rp - 2) & WM];
    uint16_t t3 = (len >= 3) ? st->ring_tok[(rp - 3) & WM] : 0;
    uint64_t c1 = st->ring_c64[i1], c2 = st->ring_c64[(rp - 2) & WM];
    int eff_len = (len < attn_win) ? len : attn_win;
    int max_off = eff_len - 2;
    const uint16_t *rt = st->ring_tok;
    const uint64_t *rc = st->ring_c64;
    int do_h1 = (head_mask & 2) != 0;
    int do_h2 = (head_mask & 4) != 0;
    if (head_mask & 3) {
        for (int off = 1; off <= max_off; off++) {
            int p = (rp - 1 - off) & WM;
            if (rt[p] == t1) {
                int pm1 = (p - 1) & WM;
                int pn = (p + 1) & WM;
                int is_big = (rt[pm1] == t2) ? 1 : 0;
                uint16_t cand = rt[pn];
                int16_t rec = (int16_t)(off >> 4);
                if (is_big) {
                    int is_tri = (len >= 4 && off <= eff_len - 3 && rt[(p - 2) & WM] == t3) ? 1 : 0;
                    v34_topk_ins(ac, 1, cand, (int16_t)((is_tri ? 160 : 96) - rec), (int16_t)(is_tri ? 64 : 32));
                } else {
                    v34_topk_ins(ac, 0, cand, (int16_t)(64 - rec), (int16_t)(rec < 4 ? 20 : (rec < 16 ? 14 : 10)));
                }
            } else if (do_h1) {
                int pm1 = (p - 1) & WM;
                if (rt[pm1] == t2) {
                    int d1 = __builtin_popcountll(rc[p] ^ c1);
                    int16_t sc = (int16_t)((64 - d1) * 2 - (off >> 5));
                    int16_t wt = (int16_t)(d1 < 16 ? 28 : (d1 < 28 ? 16 : 8));
                    v34_topk_ins(ac, 2, rt[(p + 1) & WM], sc, wt);
                }
            }
        }
    }
    if (do_h2 && h2_win >= 3) {
        int eff_h2 = (h2_win < eff_len) ? h2_win : eff_len;
        int max_off_h2 = eff_h2 - 2;
        int worst_d = 28;
        for (int off = 1; off <= max_off_h2; off++) {
            int p = (rp - 1 - off) & WM;
            if (rt[p] == t1) continue;
            int d1 = __builtin_popcountll(rc[p] ^ c1);
            if (d1 < 22 && d1 < worst_d) {
                int d = d1 + (__builtin_popcountll(rc[(p - 1) & WM] ^ c2) >> 1);
                if (d < 28) {
                    v34_topk_ins(ac, 3, rt[(p + 1) & WM], (int16_t)((28 - d) * 8 - (off >> 6)), (int16_t)(28 - d));
                    if (ac->cnt[3] == V34_TOPK) {
                        int wd = 28 - (ac->sc[3][V34_TOPK - 1] >> 3);
                        if (wd < worst_d) worst_d = wd;
                    }
                }
            }
        }
    }
}

static inline void v34_head_votes(
    const V34AttnCtx *st, const V34AttnCands *ac, int head_mask,
    int d, int32_t node, int MD,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits,
    const uint8_t *node_p1_q8, int h3_scale, int h3_smooth_q8,
    uint8_t act[4], int32_t hv[V34_N_HEADS]
) {
    hv[0] = hv[1] = hv[2] = hv[3] = hv[4] = 0;
    static const uint8_t HBIT[4] = {1u, 1u, 2u, 4u};
    for (int h = 0; h < 4; h++) {
        uint8_t m = act[h];
        if (!m || !((uint8_t)head_mask & HBIT[h])) continue;
        int32_t pw = 0, nw = 0;
        uint8_t keep = m;
        while (m) {
            int k = __builtin_ctz(m);
            m &= (uint8_t)(m - 1);
            uint16_t ct = ac->tok[h][k];
            if (d < (int)path_len[ct] && path_nodes[(size_t)ct * MD + d] == node) {
                if (path_bits[(size_t)ct * MD + d]) pw += ac->wt[h][k];
                else                                nw += ac->wt[h][k];
            } else {
                keep &= (uint8_t)~(1u << k);
            }
        }
        act[h] = keep;
        if (pw | nw) {
            hv[h] = v28_clamp_i32(v34_ln_q4((uint32_t)(pw + 16)) - v34_ln_q4((uint32_t)(nw + 16)), -64, 64);
        }
    }
    if (head_mask & 8) {
        uint32_t c0 = st->cache_c0[node];
        uint32_t c1 = st->cache_c1[node];
        if (c0 | c1) {
            uint32_t p1 = (uint32_t)node_p1_q8[node];
            uint32_t p0 = 256u - p1;
            uint32_t a1 = (p1 * (uint32_t)h3_smooth_q8) >> 8;
            uint32_t a0 = (p0 * (uint32_t)h3_smooth_q8) >> 8;
            if (a1 < 1u) a1 = 1u;
            if (a0 < 1u) a0 = 1u;
            uint32_t sc = (uint32_t)h3_scale;
            int32_t post = v34_ln_q4(c1 * sc + a1) - v34_ln_q4(c0 * sc + a0);
            int32_t pri  = v34_ln_q4(a1) - v34_ln_q4(a0);
            hv[4] = v28_clamp_i32(post - pri, -64, 64);
        }
    }
}

/* -------------------------------------------------------------------------
 * 3. Shared Model State & Forward Step (minGRU-q8s8 + Int-RMSNorm)
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t V, n_nodes, MD, n_coarse, n_fine;
    int32_t L, H, fine_l0, D_c, D_f;
    int32_t in_rsh, rsh_c, rsh_f;
    int32_t head_mask, attn_win, h2_win, h3_win, h3_scale, h3_smooth_q8;

    /* Eval int8 / int32 weights (NULL when corresponding *_bits == 4) */
    const int8_t  *E_8;       /* [V, H] */
    const int8_t  *Wz_8;      /* [L, H, H] */
    const int8_t  *Wh_8;      /* [L, H, H] */
    const int32_t *bz_8;      /* [L, H] (Q5, b_q6 >> 6) */
    const int32_t *bh_8;      /* [L, H] (Q5, b_q6 >> 6) */
    const int8_t  *gam_8;     /* [L, H] (Q6, ~64) */
    const int8_t  *Wc_8;      /* [n_coarse, D_c] */
    const int32_t *bc_8;      /* [n_coarse] (Q6) */
    const int8_t  *Wf_8;      /* [n_fine, D_f] */
    const int32_t *bf_8;      /* [n_fine] (Q6) */
    const int32_t *wh_8;      /* [5, MD] */

    /* Tree & lookup tables */
    const uint8_t  *node_is_fine; /* [n_nodes] */
    const int32_t  *node_bidx;    /* [n_nodes] */
    const uint8_t  *node_p1_q8;   /* [n_nodes] */
    const uint8_t  *path_len;     /* [V] */
    const int32_t  *path_nodes;   /* [V, MD] */
    const uint8_t  *path_bits;    /* [V, MD] */
    const int32_t  *child_l;      /* [n_nodes] */
    const int32_t  *child_r;      /* [n_nodes] */
    const uint64_t *tok_c64;      /* [V] */
    const uint16_t *sig_q8;       /* [513] Q5 -> 0..256 */
    const int8_t   *tanh_q7;      /* [513] Q5 -> -127..127 */

    /* v34+ / v34++ extensions (appended for clean layout): packed int4/t5 + shift + spatial_bp + resid + per-layer head */
    int32_t w_bits;       /* 8, 4, or 2 (E: int4 when <=4; Wz/Wh: int8/int4/t5) */
    int32_t head_bits;    /* 8, 4, or 2 (Wc, Wf: int8/int4/t5) */
    int32_t use_shift;    /* 0 or 1 (zero-byte 75/25 1-token channel shift) */
    int32_t spatial_bp;   /* 0 or 1 (same-timestep instantaneous cross-layer grad, 0 BPTT) */
    const uint8_t *E_4;   /* [V, rb_i4(H)] */
    const uint8_t *Es;    /* [V] Q3 scale */
    const uint8_t *Wz_4;  /* [L, H, rb_w(H)] */
    const uint8_t *Wzs;   /* [L, H] Q3 (i4) or Q1 (t5) scale */
    const uint8_t *Wh_4;  /* [L, H, rb_w(H)] */
    const uint8_t *Whs;   /* [L, H] Q3 (i4) or Q1 (t5) scale */
    const uint8_t *Wc_4;  /* [n_coarse, rb_c] */
    const uint8_t *Wcs;   /* [n_coarse] or [n_coarse * L] scale */
    const uint8_t *Wf_4;  /* [n_fine, rb_f] */
    const uint8_t *Wfs;   /* [n_fine] or [n_fine * F] scale */
    int32_t use_resid;    /* 0 or 1 (zero-byte variance-preserving skip y_l = clamp(norm(h_l) + y_{l-1}/2) for l>=1) */
    int32_t wc_per_layer; /* 0 or 1 (per-layer packing & scales for Wc/Wf when head_bits <= 4) */
    int32_t i4_cap_q6;    /* Q6 master cap for int4 rows (<=8128 -> sc<=145 default; up to 14280 -> sc<=255) */
} V34EvalView;

V34_NOINLINE uint64_t v34_cell_fwd_eval_i4(
    int H, int rb_w, int sh4,
    const uint8_t * __restrict__ wz4, const uint8_t * __restrict__ wzs,
    const uint8_t * __restrict__ wh4, const uint8_t * __restrict__ whs,
    const int32_t * __restrict__ bz, const int32_t * __restrict__ bh,
    const int8_t * __restrict__ x, const uint16_t * __restrict__ sig_q8,
    const int8_t * __restrict__ tanh_q7, int8_t * __restrict__ hl
) {
    uint64_t ss = 0ULL;
    for (int i = 0; i < H; i++) {
        int32_t ki = bz[i] + v34_shr_round(v34_dot_i4_i8(wz4 + (size_t)i * rb_w, x, H) * (int32_t)wzs[i], sh4);
        int32_t ui = bh[i] + v34_shr_round(v34_dot_i4_i8(wh4 + (size_t)i * rb_w, x, H) * (int32_t)whs[i], sh4);
        int32_t zi = (int32_t)sig_q8[v28_clamp_i32(ki, -V34_LUT_HALF, V34_LUT_HALF) + V34_LUT_HALF];
        int32_t vi = (int32_t)tanh_q7[v28_clamp_i32(ui, -V34_LUT_HALF, V34_LUT_HALF) + V34_LUT_HALF];
        int32_t raw = (256 - zi) * (int32_t)hl[i] + zi * vi;
        int8_t hn = v34_clamp_i8(v34_shr8_round(raw));
        hl[i] = hn;
        ss += (uint64_t)((int32_t)hn * (int32_t)hn);
    }
    return ss;
}

V34_NOINLINE uint64_t v34_cell_fwd_eval_i8(
    int H, int in_rsh,
    const int8_t * __restrict__ wz, const int8_t * __restrict__ wh,
    const int32_t * __restrict__ bz, const int32_t * __restrict__ bh,
    const int8_t * __restrict__ x, const uint16_t * __restrict__ sig_q8,
    const int8_t * __restrict__ tanh_q7, int8_t * __restrict__ hl
) {
    uint64_t ss = 0ULL;
    for (int i = 0; i < H; i++) {
        int32_t ki = bz[i] + v34_shr_round(v34_dot_i8(wz + (size_t)i * H, x, H), in_rsh);
        int32_t ui = bh[i] + v34_shr_round(v34_dot_i8(wh + (size_t)i * H, x, H), in_rsh);
        int32_t zi = (int32_t)sig_q8[v28_clamp_i32(ki, -V34_LUT_HALF, V34_LUT_HALF) + V34_LUT_HALF];
        int32_t vi = (int32_t)tanh_q7[v28_clamp_i32(ui, -V34_LUT_HALF, V34_LUT_HALF) + V34_LUT_HALF];
        int32_t raw = (256 - zi) * (int32_t)hl[i] + zi * vi;
        int8_t hn = v34_clamp_i8(v34_shr8_round(raw));
        hl[i] = hn;
        ss += (uint64_t)((int32_t)hn * (int32_t)hn);
    }
    return ss;
}

V34_NOINLINE uint64_t v34_cell_fwd_eval_t5(
    int H, int rb_w, int sh2,
    const uint8_t * __restrict__ wz2, const uint8_t * __restrict__ wzs,
    const uint8_t * __restrict__ wh2, const uint8_t * __restrict__ whs,
    const int32_t * __restrict__ bz, const int32_t * __restrict__ bh,
    const int8_t * __restrict__ x, const uint16_t * __restrict__ sig_q8,
    const int8_t * __restrict__ tanh_q7, int8_t * __restrict__ hl
) {
    uint64_t ss = 0ULL;
    for (int i = 0; i < H; i++) {
        int32_t ki = bz[i] + v34_shr_round(v34_dot_t5_i8(wz2 + (size_t)i * rb_w, x, H) * (int32_t)wzs[i], sh2);
        int32_t ui = bh[i] + v34_shr_round(v34_dot_t5_i8(wh2 + (size_t)i * rb_w, x, H) * (int32_t)whs[i], sh2);
        int32_t zi = (int32_t)sig_q8[v28_clamp_i32(ki, -V34_LUT_HALF, V34_LUT_HALF) + V34_LUT_HALF];
        int32_t vi = (int32_t)tanh_q7[v28_clamp_i32(ui, -V34_LUT_HALF, V34_LUT_HALF) + V34_LUT_HALF];
        int32_t raw = (256 - zi) * (int32_t)hl[i] + zi * vi;
        int8_t hn = v34_clamp_i8(v34_shr8_round(raw));
        hl[i] = hn;
        ss += (uint64_t)((int32_t)hn * (int32_t)hn);
    }
    return ss;
}

/* Run 1 token through L-layer minGRU + Int-RMSNorm (+ optional zero-byte residual). Writes y_cat[L*H]. */
static inline void v34_mingru_step_eval(
    const V34EvalView *m, uint16_t tok, int8_t *h_st, int8_t *x_prev, int8_t *y_cat
) {
    const int L = m->L, H = m->H, in_rsh = m->in_rsh;
    const int w2 = (m->w_bits == 2);
    const int w4 = (m->w_bits == 4);
    const int e_pk = (w2 || w4);
    const int rb_e = v34_row_bytes_i4(H);
    const int rb_w = v34_row_bytes_mode(H, m->w_bits);
    const int s_cut = m->use_shift ? (H - (H >> 2)) : H;
    int8_t e_tmp[V34_MAX_H];
    int8_t x_mix[V34_MAX_H];
    const int8_t *x_cur;
    if (e_pk) {
        v34_unpack_row_i4_scaled(m->E_4 + (size_t)tok * rb_e, m->Es[tok], H, e_tmp);
        x_cur = e_tmp;
    } else {
        x_cur = m->E_8 + (size_t)tok * H;
    }
    for (int l = 0; l < L; l++) {
        const int8_t *x;
        if (m->use_shift) {
            int8_t *xp = x_prev + (size_t)l * H;
            memcpy(x_mix, x_cur, (size_t)s_cut);
            memcpy(x_mix + s_cut, xp + s_cut, (size_t)(H - s_cut));
            memcpy(xp + s_cut, x_cur + s_cut, (size_t)(H - s_cut));
            x = x_mix;
        } else {
            x = x_cur;
        }
        const int32_t *bz = m->bz_8 + (size_t)l * H;
        const int32_t *bh = m->bh_8 + (size_t)l * H;
        const int8_t  *gm = m->gam_8 + (size_t)l * H;
        int8_t *hl = h_st + (size_t)l * H;
        int8_t *yl = y_cat + (size_t)l * H;
        uint64_t ss;
        if (w4) {
            ss = v34_cell_fwd_eval_i4(
                H, rb_w, in_rsh + 3,
                m->Wz_4 + (size_t)l * H * rb_w, m->Wzs + (size_t)l * H,
                m->Wh_4 + (size_t)l * H * rb_w, m->Whs + (size_t)l * H,
                bz, bh, x, m->sig_q8, m->tanh_q7, hl
            );
        } else if (w2) {
            ss = v34_cell_fwd_eval_t5(
                H, rb_w, in_rsh + 1,
                m->Wz_4 + (size_t)l * H * rb_w, m->Wzs + (size_t)l * H,
                m->Wh_4 + (size_t)l * H * rb_w, m->Whs + (size_t)l * H,
                bz, bh, x, m->sig_q8, m->tanh_q7, hl
            );
        } else {
            ss = v34_cell_fwd_eval_i8(
                H, in_rsh,
                m->Wz_8 + (size_t)l * H * H, m->Wh_8 + (size_t)l * H * H,
                bz, bh, x, m->sig_q8, m->tanh_q7, hl
            );
        }
        uint32_t rms = v34_isqrt_u32((uint32_t)(ss / (uint32_t)H) + 4u);
        if (rms < 2u) rms = 2u;
        if (m->use_resid && l > 0) {
            const int8_t *x_res = y_cat + (size_t)(l - 1) * H;
            for (int i = 0; i < H; i++) {
                int32_t nrm = ((int32_t)hl[i] * (int32_t)gm[i]) / (int32_t)rms;
                yl[i] = v34_clamp_i8(nrm + v28_shr_trunc((int32_t)x_res[i], 1));
            }
        } else {
            for (int i = 0; i < H; i++) {
                yl[i] = v34_clamp_i8(((int32_t)hl[i] * (int32_t)gm[i]) / (int32_t)rms);
            }
        }
        x_cur = yl;
    }
}

/* Compute exact base tree-node logit from Wc or Wf (supports int8, int4, t5, and per-layer scales). */
static inline int32_t v34_head_base_logit(
    const V34EvalView *m, const int8_t *y_cat, int is_fine, int32_t bi
) {
    const int H = m->H;
    const int hb = m->head_bits;
    const int pl_sc = m->wc_per_layer;
    const int8_t  *y   = is_fine ? (y_cat + (size_t)m->fine_l0 * H) : y_cat;
    const int      D   = is_fine ? m->D_f : m->D_c;
    const int      rsh = is_fine ? m->rsh_f : m->rsh_c;
    const int32_t  b   = is_fine ? m->bf_8[bi] : m->bc_8[bi];
    if (hb == 8) {
        const int8_t *w = (is_fine ? m->Wf_8 : m->Wc_8) + (size_t)bi * D;
        return b + v34_shr_round(v34_dot_i8(w, y, D), rsh);
    }
    const uint8_t *wp = is_fine ? m->Wf_4 : m->Wc_4;
    const uint8_t *ws = is_fine ? m->Wfs  : m->Wcs;
    const int sc_sh = (hb == 2) ? 1 : 3;
    if (pl_sc) {
        const int n_ly = D / H;
        const int rb_h = v34_row_bytes_mode(H, hb);
        const uint8_t *wr = wp + (size_t)bi * (size_t)n_ly * (size_t)rb_h;
        const uint8_t *sr = ws + (size_t)bi * (size_t)n_ly;
        int32_t acc = 0;
        if (hb == 2) {
            for (int k = 0; k < n_ly; k++) {
                acc += v34_dot_t5_i8(wr + (size_t)k * rb_h, y + (size_t)k * H, H) * (int32_t)sr[k];
            }
        } else {
            for (int k = 0; k < n_ly; k++) {
                acc += v34_dot_i4_i8(wr + (size_t)k * rb_h, y + (size_t)k * H, H) * (int32_t)sr[k];
            }
        }
        return b + v34_shr_round(acc, rsh + sc_sh);
    }
    const int rb_d = v34_row_bytes_mode(D, hb);
    int32_t dp = (hb == 2)
        ? v34_dot_t5_i8(wp + (size_t)bi * rb_d, y, D)
        : v34_dot_i4_i8(wp + (size_t)bi * rb_d, y, D);
    return b + v34_shr_round(dp * (int32_t)ws[bi], rsh + sc_sh);
}

static inline int32_t v34_score_node_eval(
    const V34EvalView *m, const int8_t *y_cat,
    const V34AttnCtx *actx, const V34AttnCands *ac,
    int d, int32_t node, uint8_t act[4]
) {
    int32_t bi = m->node_bidx[node];
    int32_t v = v34_head_base_logit(m, y_cat, (int)m->node_is_fine[node], bi);
    if (m->head_mask != 0) {
        int32_t hv[V34_N_HEADS];
        v34_head_votes(
            actx, ac, m->head_mask, d, node, m->MD,
            m->path_len, m->path_nodes, m->path_bits,
            m->node_p1_q8, m->h3_scale, m->h3_smooth_q8, act, hv
        );
        for (int h = 0; h < V34_N_HEADS; h++) {
            if (hv[h]) v += v28_shr_trunc(hv[h] * m->wh_8[h * m->MD + d], 4);
        }
    }
    return v28_clamp_i32(v, -V34_SIG_HALF, V34_SIG_HALF);
}

static inline uint16_t v34_greedy_walk(
    const V34EvalView *m, const int8_t *y_cat,
    const V34AttnCtx *actx, const V34AttnCands *ac
) {
    uint8_t act[4];
    for (int h = 0; h < 4; h++) act[h] = (uint8_t)((1u << ac->cnt[h]) - 1u);
    int32_t node = 0;
    for (int d = 0; d < m->MD; d++) {
        int32_t v = v34_score_node_eval(m, y_cat, actx, ac, d, node, act);
        int32_t ch = (v >= 0) ? m->child_r[node] : m->child_l[node];
        if (ch < 0) return (uint16_t)(-(ch + 1));
        node = ch;
    }
    return 0;
}

/* -------------------------------------------------------------------------
 * 4. OpenMP Helper & Deterministic Chunk-Parallel Forward-Only RTRL Trainer
 * ------------------------------------------------------------------------- */

int v34_omp_max_threads_c(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

typedef struct {
    int32_t *A_E;
    int32_t *A_Wz, *A_Wh, *A_bz, *A_bh, *A_gam;
    int32_t *A_Wc, *A_bc, *A_Wf, *A_bf;
    int32_t *A_wh;
    uint8_t *d_E, *d_Wc, *d_Wf;
    int16_t *e_wz, *e_wh; /* [L, H, H] */
    int32_t *e_bz, *e_bh; /* [L, H] */
    V34AttnCtx actx;
} V34Worker;

static void v34_worker_alloc(V34Worker *wk, const V34EvalView *m) {
    memset(wk, 0, sizeof(*wk));
    size_t LH = (size_t)m->L * m->H;
    size_t LHH = LH * m->H;
    wk->A_E   = (int32_t *)calloc((size_t)m->V * m->H, sizeof(int32_t));
    wk->A_Wz  = (int32_t *)calloc(LHH, sizeof(int32_t));
    wk->A_Wh  = (int32_t *)calloc(LHH, sizeof(int32_t));
    wk->A_bz  = (int32_t *)calloc(LH, sizeof(int32_t));
    wk->A_bh  = (int32_t *)calloc(LH, sizeof(int32_t));
    wk->A_gam = (int32_t *)calloc(LH, sizeof(int32_t));
    wk->A_Wc  = (int32_t *)calloc((size_t)m->n_coarse * m->D_c, sizeof(int32_t));
    wk->A_bc  = (int32_t *)calloc((size_t)m->n_coarse, sizeof(int32_t));
    wk->A_Wf  = (int32_t *)calloc((size_t)m->n_fine * m->D_f + 1, sizeof(int32_t));
    wk->A_bf  = (int32_t *)calloc((size_t)m->n_fine + 1, sizeof(int32_t));
    wk->A_wh  = (int32_t *)calloc((size_t)V34_N_HEADS * m->MD, sizeof(int32_t));
    wk->d_E   = (uint8_t *)calloc((size_t)m->V, 1);
    wk->d_Wc  = (uint8_t *)calloc((size_t)m->n_coarse, 1);
    wk->d_Wf  = (uint8_t *)calloc((size_t)m->n_fine + 1, 1);
    wk->e_wz  = (int16_t *)calloc(LHH, sizeof(int16_t));
    wk->e_wh  = (int16_t *)calloc(LHH, sizeof(int16_t));
    wk->e_bz  = (int32_t *)calloc(LH, sizeof(int32_t));
    wk->e_bh  = (int32_t *)calloc(LH, sizeof(int32_t));
}

static void v34_worker_free(V34Worker *wk) {
    free(wk->A_E); free(wk->A_Wz); free(wk->A_Wh); free(wk->A_bz); free(wk->A_bh); free(wk->A_gam);
    free(wk->A_Wc); free(wk->A_bc); free(wk->A_Wf); free(wk->A_bf); free(wk->A_wh);
    free(wk->d_E); free(wk->d_Wc); free(wk->d_Wf);
    free(wk->e_wz); free(wk->e_wh); free(wk->e_bz); free(wk->e_bh);
}

static void v34_worker_zero_accum(V34Worker *wk, const V34EvalView *m) {
    size_t LH = (size_t)m->L * m->H;
    size_t LHH = LH * m->H;
    for (int v = 0; v < m->V; v++) {
        if (wk->d_E[v]) { memset(wk->A_E + (size_t)v * m->H, 0, (size_t)m->H * sizeof(int32_t)); wk->d_E[v] = 0; }
    }
    memset(wk->A_Wz, 0, LHH * sizeof(int32_t));
    memset(wk->A_Wh, 0, LHH * sizeof(int32_t));
    memset(wk->A_bz, 0, LH * sizeof(int32_t));
    memset(wk->A_bh, 0, LH * sizeof(int32_t));
    memset(wk->A_gam, 0, LH * sizeof(int32_t));
    for (int u = 0; u < m->n_coarse; u++) {
        if (wk->d_Wc[u]) { memset(wk->A_Wc + (size_t)u * m->D_c, 0, (size_t)m->D_c * sizeof(int32_t)); wk->A_bc[u] = 0; wk->d_Wc[u] = 0; }
    }
    for (int u = 0; u < m->n_fine; u++) {
        if (wk->d_Wf[u]) { memset(wk->A_Wf + (size_t)u * m->D_f, 0, (size_t)m->D_f * sizeof(int32_t)); wk->A_bf[u] = 0; wk->d_Wf[u] = 0; }
    }
    memset(wk->A_wh, 0, (size_t)V34_N_HEADS * m->MD * sizeof(int32_t));
}

static inline void v34_head_bwd_row(
    const V34EvalView *m, int is_fine, int32_t bi, int32_t err, int sh_dy,
    const int8_t * __restrict__ y, int32_t * __restrict__ aw, int32_t * __restrict__ dy,
    int8_t * __restrict__ q_buf
) {
    const int H = m->H;
    const int D = is_fine ? m->D_f : m->D_c;
    const int hb = m->head_bits;
    if (hb == 8) {
        const int8_t * __restrict__ w = (is_fine ? m->Wf_8 : m->Wc_8) + (size_t)bi * D;
        for (int k = 0; k < D; k++) {
            aw[k] += v28_shr_trunc(err * (int32_t)y[k], 4);
            dy[k] += v28_shr_trunc(err * (int32_t)w[k], sh_dy);
        }
        return;
    }
    const uint8_t *wp = is_fine ? m->Wf_4 : m->Wc_4;
    const uint8_t *ws = is_fine ? m->Wfs  : m->Wcs;
    const int sc_sh = (hb == 2) ? 1 : 3;
    const int sh_d = sh_dy + sc_sh;
    if (m->wc_per_layer) {
        const int n_ly = D / H;
        const int rb_h = v34_row_bytes_mode(H, hb);
        const uint8_t *wr = wp + (size_t)bi * (size_t)n_ly * (size_t)rb_h;
        const uint8_t *sr = ws + (size_t)bi * (size_t)n_ly;
        for (int s = 0; s < n_ly; s++) {
            if (hb == 2) v34_unpack_row_t5_raw(wr + (size_t)s * rb_h, H, q_buf);
            else         v34_unpack_row_i4_raw(wr + (size_t)s * rb_h, H, q_buf);
            int32_t es = err * (int32_t)sr[s];
            const int8_t * __restrict__ ys = y + (size_t)s * H;
            int32_t * __restrict__ aws = aw + (size_t)s * H;
            int32_t * __restrict__ dys = dy + (size_t)s * H;
            for (int j = 0; j < H; j++) {
                aws[j] += v28_shr_trunc(err * (int32_t)ys[j], 4);
                dys[j] += v28_shr_trunc(es * (int32_t)q_buf[j], sh_d);
            }
        }
        return;
    }
    const int rb_d = v34_row_bytes_mode(D, hb);
    if (hb == 2) v34_unpack_row_t5_raw(wp + (size_t)bi * rb_d, D, q_buf);
    else         v34_unpack_row_i4_raw(wp + (size_t)bi * rb_d, D, q_buf);
    int32_t es = err * (int32_t)ws[bi];
    for (int k = 0; k < D; k++) {
        aw[k] += v28_shr_trunc(err * (int32_t)y[k], 4);
        dy[k] += v28_shr_trunc(es * (int32_t)q_buf[k], sh_d);
    }
}

V34_NOINLINE uint64_t v34_cell_fwd_train_i4(
    int H, int rb_w, int sh4_in,
    const uint8_t * __restrict__ wz4, const uint8_t * __restrict__ wzs,
    const uint8_t * __restrict__ wh4, const uint8_t * __restrict__ whs,
    const int32_t * __restrict__ bz, const int32_t * __restrict__ bh,
    const int8_t * __restrict__ x_in, const uint16_t * __restrict__ sig_q8,
    const int8_t * __restrict__ tanh_q7,
    int8_t * __restrict__ hl, int8_t * __restrict__ hp,
    int32_t * __restrict__ zl, int8_t * __restrict__ vl
) {
    uint64_t ss = 0ULL;
    for (int i = 0; i < H; i++) {
        hp[i] = hl[i];
        int32_t ki = bz[i] + v34_shr_round(v34_dot_i4_i8(wz4 + (size_t)i * rb_w, x_in, H) * (int32_t)wzs[i], sh4_in);
        int32_t ui = bh[i] + v34_shr_round(v34_dot_i4_i8(wh4 + (size_t)i * rb_w, x_in, H) * (int32_t)whs[i], sh4_in);
        int32_t zi = (int32_t)sig_q8[v28_clamp_i32(ki, -V34_LUT_HALF, V34_LUT_HALF) + V34_LUT_HALF];
        int8_t  vi = tanh_q7[v28_clamp_i32(ui, -V34_LUT_HALF, V34_LUT_HALF) + V34_LUT_HALF];
        zl[i] = zi;
        vl[i] = vi;
        int32_t raw = (256 - zi) * (int32_t)hp[i] + zi * (int32_t)vi;
        int8_t hn = v34_clamp_i8(v34_shr8_round(raw));
        hl[i] = hn;
        ss += (uint64_t)((int32_t)hn * (int32_t)hn);
    }
    return ss;
}

V34_NOINLINE uint64_t v34_cell_fwd_train_i8(
    int H, int in_rsh,
    const int8_t * __restrict__ wz, const int8_t * __restrict__ wh,
    const int32_t * __restrict__ bz, const int32_t * __restrict__ bh,
    const int8_t * __restrict__ x_in, const uint16_t * __restrict__ sig_q8,
    const int8_t * __restrict__ tanh_q7,
    int8_t * __restrict__ hl, int8_t * __restrict__ hp,
    int32_t * __restrict__ zl, int8_t * __restrict__ vl
) {
    uint64_t ss = 0ULL;
    for (int i = 0; i < H; i++) {
        hp[i] = hl[i];
        int32_t ki = bz[i] + v34_shr_round(v34_dot_i8(wz + (size_t)i * H, x_in, H), in_rsh);
        int32_t ui = bh[i] + v34_shr_round(v34_dot_i8(wh + (size_t)i * H, x_in, H), in_rsh);
        int32_t zi = (int32_t)sig_q8[v28_clamp_i32(ki, -V34_LUT_HALF, V34_LUT_HALF) + V34_LUT_HALF];
        int8_t  vi = tanh_q7[v28_clamp_i32(ui, -V34_LUT_HALF, V34_LUT_HALF) + V34_LUT_HALF];
        zl[i] = zi;
        vl[i] = vi;
        int32_t raw = (256 - zi) * (int32_t)hp[i] + zi * (int32_t)vi;
        int8_t hn = v34_clamp_i8(v34_shr8_round(raw));
        hl[i] = hn;
        ss += (uint64_t)((int32_t)hn * (int32_t)hn);
    }
    return ss;
}

V34_NOINLINE uint64_t v34_cell_fwd_train_t5(
    int H, int rb_w, int sh2_in,
    const uint8_t * __restrict__ wz2, const uint8_t * __restrict__ wzs,
    const uint8_t * __restrict__ wh2, const uint8_t * __restrict__ whs,
    const int32_t * __restrict__ bz, const int32_t * __restrict__ bh,
    const int8_t * __restrict__ x_in, const uint16_t * __restrict__ sig_q8,
    const int8_t * __restrict__ tanh_q7,
    int8_t * __restrict__ hl, int8_t * __restrict__ hp,
    int32_t * __restrict__ zl, int8_t * __restrict__ vl
) {
    uint64_t ss = 0ULL;
    for (int i = 0; i < H; i++) {
        hp[i] = hl[i];
        int32_t ki = bz[i] + v34_shr_round(v34_dot_t5_i8(wz2 + (size_t)i * rb_w, x_in, H) * (int32_t)wzs[i], sh2_in);
        int32_t ui = bh[i] + v34_shr_round(v34_dot_t5_i8(wh2 + (size_t)i * rb_w, x_in, H) * (int32_t)whs[i], sh2_in);
        int32_t zi = (int32_t)sig_q8[v28_clamp_i32(ki, -V34_LUT_HALF, V34_LUT_HALF) + V34_LUT_HALF];
        int8_t  vi = tanh_q7[v28_clamp_i32(ui, -V34_LUT_HALF, V34_LUT_HALF) + V34_LUT_HALF];
        zl[i] = zi;
        vl[i] = vi;
        int32_t raw = (256 - zi) * (int32_t)hp[i] + zi * (int32_t)vi;
        int8_t hn = v34_clamp_i8(v34_shr8_round(raw));
        hl[i] = hn;
        ss += (uint64_t)((int32_t)hn * (int32_t)hn);
    }
    return ss;
}

static void v34_run_chunk(
    const V34EvalView *m, V34Worker *wk,
    const uint16_t *ids, const uint8_t *rst, int32_t N,
    int32_t start, int32_t end, int32_t overlap, int use_rtrl, int update_backbone,
    const uint16_t *sig_lut
) {
    const int L = m->L, H = m->H, MD = m->MD;
    const int use_h3 = (m->head_mask & 8) != 0 && m->h3_win > 0;
    const int w2 = (m->w_bits == 2);
    const int w4 = (m->w_bits == 4);
    const int e_pk = (w2 || w4);
    const int rb_e = v34_row_bytes_i4(H);
    const int rb_w = v34_row_bytes_mode(H, m->w_bits);
    const int s_cut = m->use_shift ? (H - (H >> 2)) : H;
    const int sh2_in = m->in_rsh + 1;
    const int sh4_in = m->in_rsh + 3;
    const int sh_dx  = (m->in_rsh > 7) ? (m->in_rsh - 2) : 5;
    size_t LH = (size_t)L * H;
    size_t LHH = LH * H;

    int8_t h_st[V34_MAX_L * V34_MAX_H];
    int8_t h_prev[V34_MAX_L * V34_MAX_H];
    int8_t x_prev[V34_MAX_L * V34_MAX_H];
    int8_t x_in_buf[V34_MAX_L * V34_MAX_H];
    int8_t y_cat[V34_MAX_L * V34_MAX_H];
    int32_t z_buf[V34_MAX_L * V34_MAX_H];
    int8_t v_buf[V34_MAX_L * V34_MAX_H];
    uint32_t rms_buf[V34_MAX_L];
    int32_t d_y[V34_MAX_L * V34_MAX_H];
    int32_t d_h[V34_MAX_H];
    int32_t d_hat[V34_MAX_H];
    int32_t d_x32[V34_MAX_H];
    int8_t e_tmp[V34_MAX_H];
    int8_t q_head[V34_MAX_L * V34_MAX_H];
    int8_t qz_row[V34_MAX_H];
    int8_t qh_row[V34_MAX_H];

    memset(h_st, 0, LH);
    if (m->use_shift) memset(x_prev, 0, LH);
    if (update_backbone && use_rtrl) {
        memset(wk->e_wz, 0, LHH * sizeof(int16_t));
        memset(wk->e_wh, 0, LHH * sizeof(int16_t));
        memset(wk->e_bz, 0, LH * sizeof(int32_t));
        memset(wk->e_bh, 0, LH * sizeof(int32_t));
    }
    v34_attn_reset(&wk->actx, m->n_nodes, use_h3);

    int32_t warm0 = start - overlap;
    if (warm0 < 0) warm0 = 0;
    /* Respect last reset inside overlap for clean causality */
    for (int32_t p = start; p > warm0; p--) {
        if (rst && rst[p]) { warm0 = p; break; }
    }
    uint16_t prev_tok = 0;
    int has_prev = 0;
    /* Warmup causal context (H0-H3 ring + minGRU state) before `start` */
    for (int32_t p = warm0; p < start; p++) {
        uint16_t tok = ids[p];
        v34_mingru_step_eval(m, tok, h_st, x_prev, y_cat);
        prev_tok = tok;
        has_prev = 1;
        if (m->head_mask != 0) {
            v34_attn_push(&wk->actx, tok, m->tok_c64[tok], use_h3, m->h3_win, MD, m->path_len, m->path_nodes, m->path_bits);
        }
    }

    int32_t lim = (end < N - 1) ? end : (N - 1);
    for (int32_t p = start; p < lim; p++) {
        if (rst && p > warm0 && rst[p]) {
            memset(h_st, 0, LH);
            if (m->use_shift) memset(x_prev, 0, LH);
            has_prev = 0;
            if (update_backbone && use_rtrl) {
                memset(wk->e_wz, 0, LHH * sizeof(int16_t));
                memset(wk->e_wh, 0, LHH * sizeof(int16_t));
                memset(wk->e_bz, 0, LH * sizeof(int32_t));
                memset(wk->e_bh, 0, LH * sizeof(int32_t));
            }
            v34_attn_reset(&wk->actx, m->n_nodes, use_h3);
        }
        uint16_t x_tok = ids[p];
        uint16_t y_tok = ids[p + 1];
        uint16_t cur_prev_tok = prev_tok;
        int cur_has_prev = has_prev;
        prev_tok = x_tok;
        has_prev = 1;

        /* 1. Forward minGRU + Int-RMSNorm (+ optional zero-byte residual) */
        const int8_t *x_cur;
        if (e_pk) {
            v34_unpack_row_i4_scaled(m->E_4 + (size_t)x_tok * rb_e, m->Es[x_tok], H, e_tmp);
            x_cur = e_tmp;
        } else {
            x_cur = m->E_8 + (size_t)x_tok * H;
        }
        for (int l = 0; l < L; l++) {
            const int8_t *x_in;
            if (m->use_shift) {
                int8_t *xd = x_in_buf + (size_t)l * H;
                int8_t *xp = x_prev + (size_t)l * H;
                memcpy(xd, x_cur, (size_t)s_cut);
                memcpy(xd + s_cut, xp + s_cut, (size_t)(H - s_cut));
                memcpy(xp + s_cut, x_cur + s_cut, (size_t)(H - s_cut));
                x_in = xd;
            } else {
                x_in = x_cur;
            }
            const int32_t *bz = m->bz_8 + (size_t)l * H;
            const int32_t *bh = m->bh_8 + (size_t)l * H;
            const int8_t  *gm = m->gam_8 + (size_t)l * H;
            int8_t  *hl = h_st + (size_t)l * H;
            int8_t  *hp = h_prev + (size_t)l * H;
            int8_t  *yl = y_cat + (size_t)l * H;
            int32_t *zl = z_buf + (size_t)l * H;
            int8_t  *vl = v_buf + (size_t)l * H;
            uint64_t ss;
            if (w4) {
                ss = v34_cell_fwd_train_i4(
                    H, rb_w, sh4_in,
                    m->Wz_4 + (size_t)l * H * rb_w, m->Wzs + (size_t)l * H,
                    m->Wh_4 + (size_t)l * H * rb_w, m->Whs + (size_t)l * H,
                    bz, bh, x_in, m->sig_q8, m->tanh_q7, hl, hp, zl, vl
                );
            } else if (w2) {
                ss = v34_cell_fwd_train_t5(
                    H, rb_w, sh2_in,
                    m->Wz_4 + (size_t)l * H * rb_w, m->Wzs + (size_t)l * H,
                    m->Wh_4 + (size_t)l * H * rb_w, m->Whs + (size_t)l * H,
                    bz, bh, x_in, m->sig_q8, m->tanh_q7, hl, hp, zl, vl
                );
            } else {
                ss = v34_cell_fwd_train_i8(
                    H, m->in_rsh,
                    m->Wz_8 + (size_t)l * H * H, m->Wh_8 + (size_t)l * H * H,
                    bz, bh, x_in, m->sig_q8, m->tanh_q7, hl, hp, zl, vl
                );
            }
            uint32_t rms = v34_isqrt_u32((uint32_t)(ss / (uint32_t)H) + 4u);
            if (rms < 2u) rms = 2u;
            rms_buf[l] = rms;
            if (m->use_resid && l > 0) {
                const int8_t *x_res = y_cat + (size_t)(l - 1) * H;
                for (int i = 0; i < H; i++) {
                    int32_t nrm = ((int32_t)hl[i] * (int32_t)gm[i]) / (int32_t)rms;
                    yl[i] = v34_clamp_i8(nrm + v28_shr_trunc((int32_t)x_res[i], 1));
                }
            } else {
                for (int i = 0; i < H; i++) {
                    yl[i] = v34_clamp_i8(((int32_t)hl[i] * (int32_t)gm[i]) / (int32_t)rms);
                }
            }
            x_cur = yl;
        }

        /* 2. Push x_tok into H0-H3 induction context & extract candidates for predicting y_tok */
        V34AttnCands ac;
        ac.cnt[0] = ac.cnt[1] = ac.cnt[2] = ac.cnt[3] = 0;
        if (m->head_mask != 0) {
            v34_attn_push(&wk->actx, x_tok, m->tok_c64[x_tok], use_h3, m->h3_win, MD, m->path_len, m->path_nodes, m->path_bits);
            v34_attn_extract(&wk->actx, m->attn_win, m->h2_win, m->head_mask, &ac);
        }

        /* 3. Walk SemFreq target path (~9-12 nodes), compute Boltzmann err_q8, accumulate tree grads + d_y */
        memset(d_y, 0, LH * sizeof(int32_t));
        uint8_t act[4];
        for (int h = 0; h < 4; h++) act[h] = (uint8_t)((1u << ac.cnt[h]) - 1u);
        int pl = (int)m->path_len[y_tok];
        const int32_t *pn = m->path_nodes + (size_t)y_tok * MD;
        const uint8_t *pb = m->path_bits + (size_t)y_tok * MD;
        for (int d = 0; d < pl; d++) {
            int32_t nd = pn[d];
            int bit = (int)pb[d];
            int32_t bi = m->node_bidx[nd];
            int is_f = (int)m->node_is_fine[nd];
            int32_t logit = v34_head_base_logit(m, y_cat, is_f, bi);
            int32_t hv[V34_N_HEADS];
            hv[0] = hv[1] = hv[2] = hv[3] = hv[4] = 0;
            if (m->head_mask != 0) {
                v34_head_votes(
                    &wk->actx, &ac, m->head_mask, d, nd, MD,
                    m->path_len, m->path_nodes, m->path_bits,
                    m->node_p1_q8, m->h3_scale, m->h3_smooth_q8, act, hv
                );
                for (int h = 0; h < V34_N_HEADS; h++) {
                    if (hv[h]) logit += v28_shr_trunc(hv[h] * m->wh_8[h * MD + d], 4);
                }
            }
            int32_t err = v34_sig_err_q8(bit, logit, sig_lut);
            if (err == 0) continue;
            if (m->head_mask != 0) {
                for (int h = 0; h < V34_N_HEADS; h++) {
                    if (hv[h]) wk->A_wh[h * MD + d] += v28_shr_trunc(err * hv[h], 4);
                }
            }
            if (is_f) {
                const int8_t * __restrict__ yf = y_cat + (size_t)m->fine_l0 * H;
                int32_t * __restrict__ aw = wk->A_Wf + (size_t)bi * m->D_f;
                wk->d_Wf[bi] = 1;
                wk->A_bf[bi] += err;
                if (update_backbone) {
                    int32_t * __restrict__ dyf = d_y + (size_t)m->fine_l0 * H;
                    int dy_f_sh = 6 - (m->rsh_c - m->rsh_f);
                    if (dy_f_sh < 4) dy_f_sh = 4;
                    if (dy_f_sh > 8) dy_f_sh = 8;
                    v34_head_bwd_row(m, 1, bi, err, dy_f_sh, yf, aw, dyf, q_head);
                } else {
                    for (int k = 0; k < m->D_f; k++) aw[k] += v28_shr_trunc(err * (int32_t)yf[k], 4);
                }
            } else {
                int32_t * __restrict__ aw = wk->A_Wc + (size_t)bi * m->D_c;
                wk->d_Wc[bi] = 1;
                wk->A_bc[bi] += err;
                if (update_backbone) {
                    v34_head_bwd_row(m, 0, bi, err, 6, y_cat, aw, d_y, q_head);
                } else {
                    for (int k = 0; k < m->D_c; k++) aw[k] += v28_shr_trunc(err * (int32_t)y_cat[k], 4);
                }
            }
        }

        if (!update_backbone) continue;

        /* 4. Per-layer forward-only diagonal RTRL (+ optional zero-byte resid & spatial_bp, 0 BPTT!) */
        for (int l = L - 1; l >= 0; l--) {
            const int8_t * __restrict__ xl = m->use_shift
                ? (x_in_buf + (size_t)l * H)
                : ((l == 0) ? (e_pk ? e_tmp : (m->E_8 + (size_t)x_tok * H)) : (y_cat + (size_t)(l - 1) * H));
            const int8_t  *hl = h_st + (size_t)l * H;
            const int8_t  *hp = h_prev + (size_t)l * H;
            const int32_t *zl = z_buf + (size_t)l * H;
            const int8_t  *vl = v_buf + (size_t)l * H;
            const int8_t  *gm = m->gam_8 + (size_t)l * H;
            const int32_t *dyl = d_y + (size_t)l * H;
            int32_t rms = (int32_t)rms_buf[l];
            int64_t denom_ms = (int64_t)H * (int64_t)rms * (int64_t)rms;

            /* Instantaneous Int-RMSNorm backward (+ zero-byte residual identity skip into l-1) */
            int64_t dot_dh = 0;
            if (m->use_resid && l > 0) {
                int32_t * __restrict__ dy_prev = d_y + (size_t)(l - 1) * H;
                for (int i = 0; i < H; i++) {
                    int32_t dyi = v28_clamp_i32(dyl[i], -2048, 2048);
                    dy_prev[i] += v28_shr_trunc(dyi, 1);
                    int32_t dh_i = v28_shr_trunc(dyi * (int32_t)gm[i], 6);
                    d_hat[i] = dh_i;
                    dot_dh += (int64_t)dh_i * (int64_t)hl[i];
                    wk->A_gam[(size_t)l * H + i] += (dyi * (int32_t)hl[i]) / rms;
                }
            } else {
                for (int i = 0; i < H; i++) {
                    int32_t dyi = v28_clamp_i32(dyl[i], -2048, 2048);
                    int32_t dh_i = v28_shr_trunc(dyi * (int32_t)gm[i], 6);
                    d_hat[i] = dh_i;
                    dot_dh += (int64_t)dh_i * (int64_t)hl[i];
                    wk->A_gam[(size_t)l * H + i] += (dyi * (int32_t)hl[i]) / rms;
                }
            }
            for (int i = 0; i < H; i++) {
                int64_t num = ((int64_t)d_hat[i] - (dot_dh * (int64_t)hl[i]) / denom_ms) * 64LL;
                d_h[i] = v28_clamp_i32((int32_t)(num / (int64_t)rms), -2048, 2048);
            }

            const int need_dx = (l == 0) || (m->spatial_bp != 0);
            const int lim_j = (l == 0) ? H : s_cut;
            if (need_dx) memset(d_x32, 0, (size_t)lim_j * sizeof(int32_t));
            int16_t *ewz_l = wk->e_wz + (size_t)l * H * H;
            int16_t *ewh_l = wk->e_wh + (size_t)l * H * H;
            int32_t *ebz_l = wk->e_bz + (size_t)l * H;
            int32_t *ebh_l = wk->e_bh + (size_t)l * H;
            int32_t *awz_l = wk->A_Wz + (size_t)l * H * H;
            int32_t *awh_l = wk->A_Wh + (size_t)l * H * H;
            int32_t *abz_l = wk->A_bz + (size_t)l * H;
            int32_t *abh_l = wk->A_bh + (size_t)l * H;
            const int8_t  *wz_l  = e_pk ? NULL : (m->Wz_8 + (size_t)l * H * H);
            const int8_t  *wh_l  = e_pk ? NULL : (m->Wh_8 + (size_t)l * H * H);
            const uint8_t *wz4_l = e_pk ? (m->Wz_4 + (size_t)l * H * rb_w) : NULL;
            const uint8_t *wzs_l = e_pk ? (m->Wzs  + (size_t)l * H)        : NULL;
            const uint8_t *wh4_l = e_pk ? (m->Wh_4 + (size_t)l * H * rb_w) : NULL;
            const uint8_t *whs_l = e_pk ? (m->Whs  + (size_t)l * H)        : NULL;

            for (int i = 0; i < H; i++) {
                int32_t zi = zl[i];
                int32_t omz = 256 - zi;
                int32_t vi = (int32_t)vl[i];
                int32_t hpi = (int32_t)hp[i];
                /* Q9 local derivatives: dh/dk and dh/du (preserves precision on slow-decay units) */
                int32_t dz = v34_shr_round((vi - hpi) * zi * omz, 14);
                int32_t dv = v34_shr_round(zi * (16129 - vi * vi), 13);
                int32_t dhi = d_h[i];

                if (use_rtrl) {
                    int32_t ebzi = v28_clamp_i32(v34_shr8_round(omz * ebz_l[i]) + dz, -16384, 16384);
                    int32_t ebhi = v28_clamp_i32(v34_shr8_round(omz * ebh_l[i]) + dv, -16384, 16384);
                    ebz_l[i] = ebzi;
                    ebh_l[i] = ebhi;
                    abz_l[i] += v28_shr_trunc(dhi * ebzi, 6);
                    abh_l[i] += v28_shr_trunc(dhi * ebhi, 6);

                    int16_t * __restrict__ ez = ewz_l + (size_t)i * H;
                    int16_t * __restrict__ eh = ewh_l + (size_t)i * H;
                    int32_t * __restrict__ az = awz_l + (size_t)i * H;
                    int32_t * __restrict__ ah = awh_l + (size_t)i * H;
                    if (dhi != 0) {
                        for (int j = 0; j < H; j++) {
                            int32_t xj = (int32_t)xl[j];
                            int32_t nz = v34_shr8_round(omz * (int32_t)ez[j]) + v34_shr_round(dz * xj, 5);
                            int32_t nh = v34_shr8_round(omz * (int32_t)eh[j]) + v34_shr_round(dv * xj, 5);
                            if (nz < -16384) nz = -16384; else if (nz > 16384) nz = 16384;
                            if (nh < -16384) nh = -16384; else if (nh > 16384) nh = 16384;
                            ez[j] = (int16_t)nz;
                            eh[j] = (int16_t)nh;
                            az[j] += v28_shr_trunc(dhi * nz, 8);
                            ah[j] += v28_shr_trunc(dhi * nh, 8);
                        }
                    } else {
                        for (int j = 0; j < H; j++) {
                            int32_t xj = (int32_t)xl[j];
                            int32_t nz = v34_shr8_round(omz * (int32_t)ez[j]) + v34_shr_round(dz * xj, 5);
                            int32_t nh = v34_shr8_round(omz * (int32_t)eh[j]) + v34_shr_round(dv * xj, 5);
                            if (nz < -16384) nz = -16384; else if (nz > 16384) nz = 16384;
                            if (nh < -16384) nh = -16384; else if (nh > 16384) nh = 16384;
                            ez[j] = (int16_t)nz;
                            eh[j] = (int16_t)nh;
                        }
                    }
                } else {
                    /* Strict 0-BPTT ablation (no eligibility trace carryover) */
                    abz_l[i] += v28_shr_trunc(dhi * dz, 6);
                    abh_l[i] += v28_shr_trunc(dhi * dv, 6);
                    if (dhi != 0) {
                        int32_t gz = v28_shr_trunc(dhi * dz, 8);
                        int32_t gh = v28_shr_trunc(dhi * dv, 8);
                        int32_t * __restrict__ az = awz_l + (size_t)i * H;
                        int32_t * __restrict__ ah = awh_l + (size_t)i * H;
                        for (int j = 0; j < H; j++) {
                            int32_t xj = (int32_t)xl[j];
                            az[j] += v28_shr_trunc(gz * xj, 5);
                            ah[j] += v28_shr_trunc(gh * xj, 5);
                        }
                    }
                }

                /* Strictly same-timestep (0-BPTT) fast int32 gradient into TokEmb or d_y[l - 1][0..s_cut) */
                if (need_dx && dhi != 0) {
                    int32_t gki = v28_shr_trunc(dhi * dz, 9);
                    int32_t gui = v28_shr_trunc(dhi * dv, 9);
                    if (gki | gui) {
                        if (w2) {
                            int32_t gks = gki * (int32_t)wzs_l[i];
                            int32_t gus = gui * (int32_t)whs_l[i];
                            if (gks) {
                                v34_unpack_row_t5_raw(wz4_l + (size_t)i * rb_w, H, qz_row);
                                for (int j = 0; j < lim_j; j++) d_x32[j] += gks * (int32_t)qz_row[j];
                            }
                            if (gus) {
                                v34_unpack_row_t5_raw(wh4_l + (size_t)i * rb_w, H, qh_row);
                                for (int j = 0; j < lim_j; j++) d_x32[j] += gus * (int32_t)qh_row[j];
                            }
                        } else if (w4) {
                            /* Exact worst-case |sum| <= 2.080e9 (0.969*INT32_MAX) for all H<=512, sc<=255 */
                            int32_t gks = gki * (int32_t)wzs_l[i];
                            int32_t gus = gui * (int32_t)whs_l[i];
                            if (gks) {
                                v34_unpack_row_i4_raw(wz4_l + (size_t)i * rb_w, H, qz_row);
                                for (int j = 0; j < lim_j; j++) d_x32[j] += gks * (int32_t)qz_row[j];
                            }
                            if (gus) {
                                v34_unpack_row_i4_raw(wh4_l + (size_t)i * rb_w, H, qh_row);
                                for (int j = 0; j < lim_j; j++) d_x32[j] += gus * (int32_t)qh_row[j];
                            }
                        } else {
                            const int8_t * __restrict__ wzi = wz_l + (size_t)i * H;
                            const int8_t * __restrict__ whi = wh_l + (size_t)i * H;
                            for (int j = 0; j < lim_j; j++) {
                                d_x32[j] += gki * (int32_t)wzi[j] + gui * (int32_t)whi[j];
                            }
                        }
                    }
                }
            }
            if (l == 0) {
                wk->d_E[x_tok] = 1;
                int32_t * __restrict__ ae = wk->A_E + (size_t)x_tok * H;
                const int sh_e = w2 ? 8 : (w4 ? 10 : 7);
                for (int j = 0; j < s_cut; j++) ae[j] += v28_shr_trunc(d_x32[j], sh_e);
                if (m->use_shift && cur_has_prev) {
                    wk->d_E[cur_prev_tok] = 1;
                    int32_t * __restrict__ aep = wk->A_E + (size_t)cur_prev_tok * H;
                    for (int j = s_cut; j < H; j++) aep[j] += v28_shr_trunc(d_x32[j], sh_e);
                }
            } else if (m->spatial_bp) {
                int32_t * __restrict__ dy_prev = d_y + (size_t)(l - 1) * H;
                const int sh_s = sh_dx + (w2 ? 1 : (w4 ? 3 : 0));
                for (int j = 0; j < s_cut; j++) dy_prev[j] += v28_shr_trunc(d_x32[j], sh_s);
            }
        }
    }
}

static inline void v34_l1adam_sync_i16(
    size_t n, int16_t *w_q6, int8_t *w_8, const int32_t *acc,
    int32_t *m, int32_t *v, int32_t step, int32_t eps, int32_t wd_sh, int32_t cap
) {
    if (step <= 0) return;
    for (size_t i = 0; i < n; i++) {
        v28_l1adam_step_i16(w_q6 + i, acc[i], m + i, v + i, step, eps, wd_sh, cap);
        w_8[i] = (int8_t)v28_q6_to_i8(w_q6[i]);
    }
}

static inline void v34_l1adam_sync_i16_i4_row(
    int cols, int16_t *w_q6, uint8_t *w_4, uint8_t *w_sc, const int32_t *acc,
    int32_t *m, int32_t *v, int32_t step, int32_t eps, int32_t wd_sh, int32_t cap
) {
    if (step <= 0) return;
    for (int i = 0; i < cols; i++) {
        v28_l1adam_step_i16(w_q6 + i, acc[i], m + i, v + i, step, eps, wd_sh, cap);
    }
    v34_pack_row_i4(w_q6, cols, w_4, w_sc);
}

static inline void v34_l1adam_sync_i16_t5_row(
    int cols, int16_t *w_q6, uint8_t *w_2, uint8_t *w_sc, const int32_t *acc,
    int32_t *m, int32_t *v, int32_t step, int32_t eps, int32_t wd_sh, int32_t cap
) {
    if (step <= 0) return;
    for (int i = 0; i < cols; i++) {
        v28_l1adam_step_i16(w_q6 + i, acc[i], m + i, v + i, step, eps, wd_sh, cap);
    }
    v34_pack_row_t5(w_q6, cols, w_2, w_sc);
}

static inline void v34_l1adam_sync_i16_per_layer_row(
    int n_ly, int H, int bits, int16_t *w_q6, uint8_t *w_pk, uint8_t *w_sc,
    const int32_t *acc, int32_t *m, int32_t *v,
    int32_t step, int32_t eps, int32_t wd_sh, int32_t cap
) {
    if (step <= 0) return;
    int cols = n_ly * H;
    for (int i = 0; i < cols; i++) {
        v28_l1adam_step_i16(w_q6 + i, acc[i], m + i, v + i, step, eps, wd_sh, cap);
    }
    int rb_h = v34_row_bytes_mode(H, bits);
    if (bits == 2) {
        for (int l = 0; l < n_ly; l++) {
            v34_pack_row_t5(w_q6 + (size_t)l * H, H, w_pk + (size_t)l * rb_h, w_sc + l);
        }
    } else {
        for (int l = 0; l < n_ly; l++) {
            v34_pack_row_i4(w_q6 + (size_t)l * H, H, w_pk + (size_t)l * rb_h, w_sc + l);
        }
    }
}

static inline void v34_l1adam_sync_i32(
    size_t n, int32_t *b_q6, int32_t *b_8, const int32_t *acc,
    int32_t *m, int32_t *v, int32_t step, int32_t eps, int32_t cap
) {
    if (step <= 0) return;
    for (size_t i = 0; i < n; i++) {
        v28_l1adam_step_i32(b_q6 + i, acc[i], m + i, v + i, step, eps, cap);
        b_8[i] = b_q6[i] >> 6;
    }
}

void v34_train_epoch_c(
    int32_t N, const uint16_t *ids, const uint8_t *rst,
    int32_t n_chunks, const int32_t *chunk_starts, int32_t chunk_len, int32_t overlap,
    int32_t batch_chunks, int32_t n_threads, int32_t use_rtrl,
    int32_t step_cell, int32_t step_emb, int32_t step_tree, int32_t step_head, int32_t wd_sh,
    const V34EvalView *view_const,
    const uint16_t *sig_lut,
    /* Master weights (Q6) + mutable int8 eval mirrors (NULL when corresponding *_bits <= 4) */
    int16_t *E_q6,  int8_t  *E_8,   int32_t *mE,  int32_t *vE,
    int16_t *Wz_q6, int8_t  *Wz_8,  int32_t *mWz, int32_t *vWz,
    int16_t *Wh_q6, int8_t  *Wh_8,  int32_t *mWh, int32_t *vWh,
    int32_t *bz_q6, int32_t *bz_8,  int32_t *mbz, int32_t *vbz,
    int32_t *bh_q6, int32_t *bh_8,  int32_t *mbh, int32_t *vbh,
    int16_t *gm_q6, int8_t  *gm_8,  int32_t *mgm, int32_t *vgm,
    int16_t *Wc_q6, int8_t  *Wc_8,  int32_t *mWc, int32_t *vWc,
    int32_t *bc_q6, int32_t *bc_8,  int32_t *mbc, int32_t *vbc,
    int16_t *Wf_q6, int8_t  *Wf_8,  int32_t *mWf, int32_t *vWf,
    int32_t *bf_q6, int32_t *bf_8,  int32_t *mbf, int32_t *vbf,
    int32_t *wh_q6, int32_t *wh_8,  int32_t *mwh, int32_t *vwh,
    /* Mutable packed int4/t5 eval mirrors + scales (NULL when *_bits == 8) */
    uint8_t *E_4,   uint8_t *Es,
    uint8_t *Wz_4,  uint8_t *Wzs,
    uint8_t *Wh_4,  uint8_t *Whs,
    uint8_t *Wc_4,  uint8_t *Wcs,
    uint8_t *Wf_4,  uint8_t *Wfs
) {
    V34EvalView m = *view_const;
    m.E_8 = E_8; m.Wz_8 = Wz_8; m.Wh_8 = Wh_8; m.bz_8 = bz_8; m.bh_8 = bh_8; m.gam_8 = gm_8;
    m.Wc_8 = Wc_8; m.bc_8 = bc_8; m.Wf_8 = Wf_8; m.bf_8 = bf_8; m.wh_8 = wh_8;
    m.E_4 = E_4; m.Es = Es; m.Wz_4 = Wz_4; m.Wzs = Wzs; m.Wh_4 = Wh_4; m.Whs = Whs;
    m.Wc_4 = Wc_4; m.Wcs = Wcs; m.Wf_4 = Wf_4; m.Wfs = Wfs;

    int T = (n_threads > 0) ? n_threads : 1;
#ifndef _OPENMP
    T = 1;
#endif
    if (T > batch_chunks) T = batch_chunks;
    if (T < 1) T = 1;
    /* Allocate exactly `T` workers (plus 1 shared reduction buffer) */
    V34Worker *wks = (V34Worker *)malloc((size_t)T * sizeof(V34Worker));
    for (int ti = 0; ti < T; ti++) v34_worker_alloc(&wks[ti], &m);
    V34Worker red;
    v34_worker_alloc(&red, &m);

    size_t LH = (size_t)m.L * m.H;
    size_t LHH = LH * m.H;
    int H = m.H;
    const int w2 = (m.w_bits == 2);
    const int w4 = (m.w_bits == 4);
    const int e_pk = (w2 || w4);
    const int hb = m.head_bits;
    const int pl_sc = m.wc_per_layer;
    const int rb_e = v34_row_bytes_i4(H);
    const int rb_w = v34_row_bytes_mode(H, m.w_bits);
    const int n_ly_c = m.L;
    const int n_ly_f = m.D_f / H;
    const int rb_h_head = v34_row_bytes_mode(H, hb);
    const int rb_Dc = pl_sc ? (n_ly_c * rb_h_head) : v34_row_bytes_mode(m.D_c, hb);
    const int rb_Df = pl_sc ? (n_ly_f * rb_h_head) : v34_row_bytes_mode(m.D_f, hb);
    const int update_backbone = (step_cell > 0 || step_emb > 0) ? 1 : 0;
    const int32_t cap_i4 = (m.i4_cap_q6 > V34_W_CAP_Q6)
        ? v28_clamp_i32(m.i4_cap_q6, V34_W_CAP_Q6, V34_W_CAP_I4_Q6)
        : V34_W_CAP_Q6;
    const int32_t cap_head_pl = (hb == 4) ? cap_i4 : V34_W_CAP_Q6;

    for (int32_t c0 = 0; c0 < n_chunks; c0 += batch_chunks) {
        int32_t bc = (c0 + batch_chunks <= n_chunks) ? batch_chunks : (n_chunks - c0);
        for (int ti = 0; ti < T; ti++) v34_worker_zero_accum(&wks[ti], &m);
        v34_worker_zero_accum(&red, &m);

        /* Assign chunks deterministically (static round-robin by ti) so sum over ti=0..T-1 is fixed */
#ifdef _OPENMP
        #pragma omp parallel for schedule(static, 1) num_threads(T) if(T > 1)
#endif
        for (int ti = 0; ti < T; ti++) {
            for (int32_t ci = ti; ci < bc; ci += T) {
                int32_t st = chunk_starts[c0 + ci];
                v34_run_chunk(&m, &wks[ti], ids, rst, N, st, st + chunk_len, overlap, use_rtrl, update_backbone, sig_lut);
            }
        }

        /* Deterministic reduction in fixed worker order ti = 0..T-1 (exact int32 associativity!) */
        for (int ti = 0; ti < T; ti++) {
            V34Worker *w = &wks[ti];
            if (update_backbone) {
                for (size_t k = 0; k < LHH; k++) { red.A_Wz[k] += w->A_Wz[k]; red.A_Wh[k] += w->A_Wh[k]; }
                for (size_t k = 0; k < LH; k++)  { red.A_bz[k] += w->A_bz[k]; red.A_bh[k] += w->A_bh[k]; red.A_gam[k] += w->A_gam[k]; }
                for (int v = 0; v < m.V; v++) {
                    if (w->d_E[v]) {
                        red.d_E[v] = 1;
                        int32_t *dst = red.A_E + (size_t)v * H;
                        const int32_t *src = w->A_E + (size_t)v * H;
                        for (int j = 0; j < H; j++) dst[j] += src[j];
                    }
                }
            }
            for (int k = 0; k < V34_N_HEADS * m.MD; k++) red.A_wh[k] += w->A_wh[k];
            for (int u = 0; u < m.n_coarse; u++) {
                if (w->d_Wc[u]) {
                    red.d_Wc[u] = 1;
                    red.A_bc[u] += w->A_bc[u];
                    int32_t *dst = red.A_Wc + (size_t)u * m.D_c;
                    const int32_t *src = w->A_Wc + (size_t)u * m.D_c;
                    for (int j = 0; j < m.D_c; j++) dst[j] += src[j];
                }
            }
            for (int u = 0; u < m.n_fine; u++) {
                if (w->d_Wf[u]) {
                    red.d_Wf[u] = 1;
                    red.A_bf[u] += w->A_bf[u];
                    int32_t *dst = red.A_Wf + (size_t)u * m.D_f;
                    const int32_t *src = w->A_Wf + (size_t)u * m.D_f;
                    for (int j = 0; j < m.D_f; j++) dst[j] += src[j];
                }
            }
        }

        /* Pure-integer L1-Adam updates (dense backbone + sparse dirty rows for TokEmb & SemFreq) */
        if (step_cell > 0) {
            if (w2) {
                for (size_t r = 0; r < LH; r++) {
                    size_t off = r * (size_t)H;
                    v34_l1adam_sync_i16_t5_row(H, Wz_q6 + off, Wz_4 + r * rb_w, Wzs + r, red.A_Wz + off, mWz + off, vWz + off, step_cell, 64, wd_sh, V34_W_CAP_Q6);
                    v34_l1adam_sync_i16_t5_row(H, Wh_q6 + off, Wh_4 + r * rb_w, Whs + r, red.A_Wh + off, mWh + off, vWh + off, step_cell, 64, wd_sh, V34_W_CAP_Q6);
                }
            } else if (w4) {
                for (size_t r = 0; r < LH; r++) {
                    size_t off = r * (size_t)H;
                    v34_l1adam_sync_i16_i4_row(H, Wz_q6 + off, Wz_4 + r * rb_w, Wzs + r, red.A_Wz + off, mWz + off, vWz + off, step_cell, 64, wd_sh, cap_i4);
                    v34_l1adam_sync_i16_i4_row(H, Wh_q6 + off, Wh_4 + r * rb_w, Whs + r, red.A_Wh + off, mWh + off, vWh + off, step_cell, 64, wd_sh, cap_i4);
                }
            } else {
                v34_l1adam_sync_i16(LHH, Wz_q6, Wz_8, red.A_Wz, mWz, vWz, step_cell, 64, wd_sh, V34_W_CAP_Q6);
                v34_l1adam_sync_i16(LHH, Wh_q6, Wh_8, red.A_Wh, mWh, vWh, step_cell, 64, wd_sh, V34_W_CAP_Q6);
            }
            v34_l1adam_sync_i32(LH, bz_q6, bz_8, red.A_bz, mbz, vbz, step_cell, 64, V34_B_CAP_Q6);
            v34_l1adam_sync_i32(LH, bh_q6, bh_8, red.A_bh, mbh, vbh, step_cell, 64, V34_B_CAP_Q6);
            for (size_t k = 0; k < LH; k++) {
                v28_l1adam_step_i16(gm_q6 + k, red.A_gam[k], mgm + k, vgm + k, step_cell >> 1, 64, 0, V34_W_CAP_Q6);
                int32_t gv = v28_q6_to_i8(gm_q6[k]);
                gm_8[k] = (int8_t)v28_clamp_i32(gv, 8, 127);
            }
        }
        if (step_emb > 0) {
            for (int v = 0; v < m.V; v++) {
                if (!red.d_E[v]) continue;
                size_t off = (size_t)v * H;
                if (e_pk) {
                    v34_l1adam_sync_i16_i4_row(H, E_q6 + off, E_4 + (size_t)v * rb_e, Es + v, red.A_E + off, mE + off, vE + off, step_emb, 64, wd_sh, V34_W_CAP_Q6);
                } else {
                    v34_l1adam_sync_i16((size_t)H, E_q6 + off, E_8 + off, red.A_E + off, mE + off, vE + off, step_emb, 64, wd_sh, V34_W_CAP_Q6);
                }
            }
        }
        if (step_tree > 0) {
            for (int u = 0; u < m.n_coarse; u++) {
                if (!red.d_Wc[u]) continue;
                size_t off = (size_t)u * m.D_c;
                if (hb == 8) {
                    v34_l1adam_sync_i16((size_t)m.D_c, Wc_q6 + off, Wc_8 + off, red.A_Wc + off, mWc + off, vWc + off, step_tree, 64, wd_sh, V34_W_CAP_Q6);
                } else if (pl_sc) {
                    v34_l1adam_sync_i16_per_layer_row(n_ly_c, H, hb, Wc_q6 + off, Wc_4 + (size_t)u * rb_Dc, Wcs + (size_t)u * n_ly_c, red.A_Wc + off, mWc + off, vWc + off, step_tree, 64, wd_sh, cap_head_pl);
                } else if (hb == 2) {
                    v34_l1adam_sync_i16_t5_row(m.D_c, Wc_q6 + off, Wc_4 + (size_t)u * rb_Dc, Wcs + u, red.A_Wc + off, mWc + off, vWc + off, step_tree, 64, wd_sh, V34_W_CAP_Q6);
                } else {
                    v34_l1adam_sync_i16_i4_row(m.D_c, Wc_q6 + off, Wc_4 + (size_t)u * rb_Dc, Wcs + u, red.A_Wc + off, mWc + off, vWc + off, step_tree, 64, wd_sh, cap_i4);
                }
                v34_l1adam_sync_i32(1, bc_q6 + u, bc_8 + u, red.A_bc + u, mbc + u, vbc + u, step_tree, 64, V34_B_CAP_Q6);
            }
            for (int u = 0; u < m.n_fine; u++) {
                if (!red.d_Wf[u]) continue;
                size_t off = (size_t)u * m.D_f;
                if (hb == 8) {
                    v34_l1adam_sync_i16((size_t)m.D_f, Wf_q6 + off, Wf_8 + off, red.A_Wf + off, mWf + off, vWf + off, step_tree, 64, wd_sh, V34_W_CAP_Q6);
                } else if (pl_sc) {
                    v34_l1adam_sync_i16_per_layer_row(n_ly_f, H, hb, Wf_q6 + off, Wf_4 + (size_t)u * rb_Df, Wfs + (size_t)u * n_ly_f, red.A_Wf + off, mWf + off, vWf + off, step_tree, 64, wd_sh, cap_head_pl);
                } else if (hb == 2) {
                    v34_l1adam_sync_i16_t5_row(m.D_f, Wf_q6 + off, Wf_4 + (size_t)u * rb_Df, Wfs + u, red.A_Wf + off, mWf + off, vWf + off, step_tree, 64, wd_sh, V34_W_CAP_Q6);
                } else {
                    v34_l1adam_sync_i16_i4_row(m.D_f, Wf_q6 + off, Wf_4 + (size_t)u * rb_Df, Wfs + u, red.A_Wf + off, mWf + off, vWf + off, step_tree, 64, wd_sh, cap_i4);
                }
                v34_l1adam_sync_i32(1, bf_q6 + u, bf_8 + u, red.A_bf + u, mbf + u, vbf + u, step_tree, 64, V34_B_CAP_Q6);
            }
        }
        if (step_head > 0 && m.head_mask != 0) {
            for (int k = 0; k < V34_N_HEADS * m.MD; k++) {
                v28_l1adam_step_i32(wh_q6 + k, red.A_wh[k], mwh + k, vwh + k, step_head, 16, 16384);
                wh_8[k] = v28_clamp_i32(wh_q6[k] >> 6, 0, 256);
            }
        }
    }

    for (int ti = 0; ti < T; ti++) v34_worker_free(&wks[ti]);
    free(wks);
    v34_worker_free(&red);
}

/* -------------------------------------------------------------------------
 * 5. Streaming Eval, Standalone Greedy Decode Bench & Pure-Int Generation
 * ------------------------------------------------------------------------- */

uint64_t v34_eval_stream_c(
    int32_t N, const uint16_t *ids, const uint8_t *rst,
    const V34EvalView *m, int do_pred,
    int32_t *out_logits, uint16_t *out_preds, uint64_t *timings_ns
) {
    const int L = m->L, H = m->H, MD = m->MD;
    const int use_h3 = (m->head_mask & 8) != 0 && m->h3_win > 0;
    int8_t h_st[V34_MAX_L * V34_MAX_H];
    int8_t x_prev[V34_MAX_L * V34_MAX_H];
    int8_t y_cat[V34_MAX_L * V34_MAX_H];
    memset(h_st, 0, (size_t)L * H);
    if (m->use_shift) memset(x_prev, 0, (size_t)L * H);
    V34AttnCtx *actx = (V34AttnCtx *)calloc(1, sizeof(V34AttnCtx));
    uint64_t t_rnn = 0, t_attn = 0, t_tree = 0;
    uint64_t t_start = v34_now_ns();

    for (int32_t p = 0; p < N - 1; p++) {
        if (rst && p > 0 && rst[p]) {
            memset(h_st, 0, (size_t)L * H);
            if (m->use_shift) memset(x_prev, 0, (size_t)L * H);
            v34_attn_reset(actx, m->n_nodes, use_h3);
        }
        uint16_t x_tok = ids[p];
        uint16_t y_tok = ids[p + 1];
        uint64_t t0 = v34_now_ns();
        v34_mingru_step_eval(m, x_tok, h_st, x_prev, y_cat);
        uint64_t t1 = v34_now_ns();
        V34AttnCands ac;
        ac.cnt[0] = ac.cnt[1] = ac.cnt[2] = ac.cnt[3] = 0;
        if (m->head_mask != 0) {
            v34_attn_push(actx, x_tok, m->tok_c64[x_tok], use_h3, m->h3_win, MD, m->path_len, m->path_nodes, m->path_bits);
            v34_attn_extract(actx, m->attn_win, m->h2_win, m->head_mask, &ac);
        }
        uint64_t t2 = v34_now_ns();
        if (out_logits) {
            uint8_t act[4];
            for (int h = 0; h < 4; h++) act[h] = (uint8_t)((1u << ac.cnt[h]) - 1u);
            int pl = (int)m->path_len[y_tok];
            const int32_t *pn = m->path_nodes + (size_t)y_tok * MD;
            int32_t *lo = out_logits + (size_t)p * MD;
            for (int d = 0; d < pl; d++) lo[d] = v34_score_node_eval(m, y_cat, actx, &ac, d, pn[d], act);
        }
        if (do_pred && out_preds) {
            out_preds[p] = v34_greedy_walk(m, y_cat, actx, &ac);
        }
        uint64_t t3 = v34_now_ns();
        t_rnn += (t1 - t0);
        t_attn += (t2 - t1);
        t_tree += (t3 - t2);
    }
    uint64_t tot = v34_now_ns() - t_start;
    if (timings_ns) { timings_ns[0] = t_rnn; timings_ns[1] = t_attn; timings_ns[2] = t_tree; }
    free(actx);
    return tot;
}

uint64_t v34_bench_greedy_c(
    int32_t N, const uint16_t *ids, const uint8_t *rst,
    const V34EvalView *m, uint16_t *out_preds
) {
    const int L = m->L, H = m->H, MD = m->MD;
    const int use_h3 = (m->head_mask & 8) != 0 && m->h3_win > 0;
    int8_t h_st[V34_MAX_L * V34_MAX_H];
    int8_t x_prev[V34_MAX_L * V34_MAX_H];
    int8_t y_cat[V34_MAX_L * V34_MAX_H];
    memset(h_st, 0, (size_t)L * H);
    if (m->use_shift) memset(x_prev, 0, (size_t)L * H);
    V34AttnCtx *actx = (V34AttnCtx *)calloc(1, sizeof(V34AttnCtx));
    uint64_t t0 = v34_now_ns();
    for (int32_t p = 0; p < N - 1; p++) {
        if (rst && p > 0 && rst[p]) {
            memset(h_st, 0, (size_t)L * H);
            if (m->use_shift) memset(x_prev, 0, (size_t)L * H);
            v34_attn_reset(actx, m->n_nodes, use_h3);
        }
        uint16_t x_tok = ids[p];
        v34_mingru_step_eval(m, x_tok, h_st, x_prev, y_cat);
        V34AttnCands ac;
        ac.cnt[0] = ac.cnt[1] = ac.cnt[2] = ac.cnt[3] = 0;
        if (m->head_mask != 0) {
            v34_attn_push(actx, x_tok, m->tok_c64[x_tok], use_h3, m->h3_win, MD, m->path_len, m->path_nodes, m->path_bits);
            v34_attn_extract(actx, m->attn_win, m->h2_win, m->head_mask, &ac);
        }
        out_preds[p] = v34_greedy_walk(m, y_cat, actx, &ac);
    }
    uint64_t el = v34_now_ns() - t0;
    free(actx);
    return el;
}

typedef struct {
    int32_t node;
    int32_t score;
    uint8_t act[4];
} V34BeamItem;

typedef struct {
    uint16_t tok;
    int32_t  score;
} V34LeafItem;

static inline int v34_is_blocked_ng(const uint16_t *hist, int hlen, uint16_t cand, int nr) {
    if (nr < 2 || hlen < nr - 1) return 0;
    int nm1 = nr - 1;
    const uint16_t *tail = hist + (hlen - nm1);
    for (int i = 0; i <= hlen - nr; i++) {
        if (hist[i + nm1] != cand) continue;
        int eq = 1;
        for (int k = 0; k < nm1; k++) {
            if (hist[i + k] != tail[k]) { eq = 0; break; }
        }
        if (eq) return 1;
    }
    return 0;
}

static inline uint16_t v34_sample_step(
    const V34EvalView *m, const int8_t *y_cat,
    const V34AttnCtx *actx, const V34AttnCands *ac,
    int top_k, int beam_w, int nr, const uint16_t *hist, int hlen,
    const uint16_t *sig_lut, const int16_t *log_sig_lut, const uint16_t *exp_lut_q16,
    uint64_t *rng
) {
    if (top_k == 1 && nr < 2) return v34_greedy_walk(m, y_cat, actx, ac);
    if (top_k == 0) {
        uint8_t act[4];
        for (int h = 0; h < 4; h++) act[h] = (uint8_t)((1u << ac->cnt[h]) - 1u);
        int32_t node = 0;
        for (int d = 0; d < m->MD; d++) {
            int32_t v = v34_score_node_eval(m, y_cat, actx, ac, d, node, act);
            int32_t p = (int32_t)sig_lut[v + V34_SIG_HALF];
            int bit = ((int32_t)(v34_xs64(rng) & 0xFFFFu) < p) ? 1 : 0;
            int32_t ch = bit ? m->child_r[node] : m->child_l[node];
            if (ch < 0) return (uint16_t)(-(ch + 1));
            node = ch;
        }
        return 0;
    }
    int B = (beam_w > V34_MAX_BEAM) ? V34_MAX_BEAM : (beam_w < 1 ? 1 : beam_w);
    V34BeamItem cur[V34_MAX_BEAM], nxt[V34_MAX_BEAM * 2];
    V34LeafItem leaves[V34_MAX_BEAM * V34_MAX_DEPTH];
    int n_cur = 1, n_leaves = 0;
    cur[0].node = 0; cur[0].score = 0;
    for (int h = 0; h < 4; h++) cur[0].act[h] = (uint8_t)((1u << ac->cnt[h]) - 1u);

    for (int d = 0; d < m->MD && n_cur > 0; d++) {
        int n_nxt = 0;
        for (int bi = 0; bi < n_cur; bi++) {
            uint8_t a_copy[4];
            for (int h = 0; h < 4; h++) a_copy[h] = cur[bi].act[h];
            int32_t v = v34_score_node_eval(m, y_cat, actx, ac, d, cur[bi].node, a_copy);
            int32_t lp1 = (int32_t)log_sig_lut[v + V34_SIG_HALF];
            int32_t lp0 = (int32_t)log_sig_lut[-v + V34_SIG_HALF];
            for (int bit = 0; bit < 2; bit++) {
                int32_t ch = bit ? m->child_r[cur[bi].node] : m->child_l[cur[bi].node];
                int32_t sc = cur[bi].score + (bit ? lp1 : lp0);
                if (ch < 0) {
                    if (n_leaves < V34_MAX_BEAM * V34_MAX_DEPTH) {
                        leaves[n_leaves].tok = (uint16_t)(-(ch + 1));
                        leaves[n_leaves].score = sc;
                        n_leaves++;
                    }
                } else {
                    nxt[n_nxt].node = ch; nxt[n_nxt].score = sc;
                    for (int h = 0; h < 4; h++) nxt[n_nxt].act[h] = a_copy[h];
                    n_nxt++;
                }
            }
        }
        /* Partial selection sort of top-B */
        int keep = (n_nxt < B) ? n_nxt : B;
        for (int i = 0; i < keep; i++) {
            int best = i;
            for (int j = i + 1; j < n_nxt; j++) if (nxt[j].score > nxt[best].score) best = j;
            if (best != i) { V34BeamItem tmp = nxt[i]; nxt[i] = nxt[best]; nxt[best] = tmp; }
            cur[i] = nxt[i];
        }
        n_cur = keep;
    }
    if (n_leaves == 0) return 0;
    /* Record raw highest-scoring leaf before mutating scores for all-blocked fallback */
    int raw_best = 0;
    for (int i = 1; i < n_leaves; i++) {
        if (leaves[i].score > leaves[raw_best].score) raw_best = i;
    }
    uint16_t fallback_tok = leaves[raw_best].tok;
    /* Select top-K unblocked leaves across ALL n_leaves (no premature truncation) */
    int want = (top_k < n_leaves) ? top_k : n_leaves;
    if (want > V34_MAX_BEAM * 2) want = V34_MAX_BEAM * 2;
    V34LeafItem pool[V34_MAX_BEAM * 2];
    int K = 0;
    for (int k = 0; k < want; k++) {
        int best = -1;
        for (int i = 0; i < n_leaves; i++) {
            if (leaves[i].score == INT32_MIN) continue;
            if (best >= 0 && leaves[i].score <= leaves[best].score) continue;
            if (v34_is_blocked_ng(hist, hlen, leaves[i].tok, nr)) {
                leaves[i].score = INT32_MIN;
                continue;
            }
            best = i;
        }
        if (best < 0) break;
        pool[K++] = leaves[best];
        leaves[best].score = INT32_MIN;
    }
    if (K == 0) return fallback_tok;
    if (top_k == 1 || K == 1) return pool[0].tok;
    int32_t smax = pool[0].score;
    uint32_t wts[V34_MAX_BEAM * 2], tot = 0u;
    for (int i = 0; i < K; i++) {
        int32_t diff = (smax - pool[i].score) >> 2; /* Q9 -> Q7 (exp_lut step 1/128) */
        if (diff > 1024) diff = 1024;
        if (diff < 0) diff = 0;
        wts[i] = (uint32_t)exp_lut_q16[diff];
        tot += wts[i];
    }
    uint32_t r = (uint32_t)(v34_xs64(rng) % (uint64_t)tot);
    uint32_t acc = 0u;
    for (int i = 0; i < K; i++) {
        acc += wts[i];
        if (r < acc) return pool[i].tok;
    }
    return pool[0].tok;
}

uint64_t v34_generate_batch_c(
    int32_t n_prompts, const uint16_t *p_ids, const int32_t *p_off,
    int32_t gen_len, int32_t top_k, int32_t beam_w, int32_t no_repeat_ngram,
    const V34EvalView *m,
    const uint16_t *sig_lut, const int16_t *log_sig_lut, const uint16_t *exp_lut_q16,
    uint64_t seed, uint16_t *out_ids
) {
    const int L = m->L, H = m->H, MD = m->MD;
    const int use_h3 = (m->head_mask & 8) != 0 && m->h3_win > 0;
    int8_t h_st[V34_MAX_L * V34_MAX_H];
    int8_t x_prev[V34_MAX_L * V34_MAX_H];
    int8_t y_cat[V34_MAX_L * V34_MAX_H];
    V34AttnCtx *actx = (V34AttnCtx *)calloc(1, sizeof(V34AttnCtx));
    uint16_t hist[V34_MAX_WIN];
    uint64_t rng = seed ? seed : 3401ULL;
    uint64_t gen_ns = 0ULL;

    for (int pi = 0; pi < n_prompts; pi++) {
        memset(h_st, 0, (size_t)L * H);
        if (m->use_shift) memset(x_prev, 0, (size_t)L * H);
        v34_attn_reset(actx, m->n_nodes, use_h3);
        int32_t a = p_off[pi], b = p_off[pi + 1];
        int hlen = 0;
        for (int32_t k = a; k < b; k++) {
            uint16_t tok = p_ids[k];
            v34_mingru_step_eval(m, tok, h_st, x_prev, y_cat);
            if (m->head_mask != 0) {
                v34_attn_push(actx, tok, m->tok_c64[tok], use_h3, m->h3_win, MD, m->path_len, m->path_nodes, m->path_bits);
            }
            if (hlen < V34_MAX_WIN) hist[hlen++] = tok;
        }
        uint64_t t0 = v34_now_ns();
        for (int g = 0; g < gen_len; g++) {
            V34AttnCands ac;
            ac.cnt[0] = ac.cnt[1] = ac.cnt[2] = ac.cnt[3] = 0;
            if (m->head_mask != 0) v34_attn_extract(actx, m->attn_win, m->h2_win, m->head_mask, &ac);
            uint16_t nt = v34_sample_step(
                m, y_cat, actx, &ac, top_k, beam_w, no_repeat_ngram,
                hist, hlen, sig_lut, log_sig_lut, exp_lut_q16, &rng
            );
            out_ids[(size_t)pi * gen_len + g] = nt;
            if (hlen < V34_MAX_WIN) hist[hlen++] = nt;
            if (g + 1 < gen_len) {
                v34_mingru_step_eval(m, nt, h_st, x_prev, y_cat);
                if (m->head_mask != 0) {
                    v34_attn_push(actx, nt, m->tok_c64[nt], use_h3, m->h3_win, MD, m->path_len, m->path_nodes, m->path_bits);
                }
            }
        }
        gen_ns += (v34_now_ns() - t0);
    }
    free(actx);
    return gen_ns;
}
