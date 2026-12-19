/*
 * tsetlin_v34_1_kernel.c
 *
 * Track A (v34.1) — Pure-Integer, Zero-FP, Zero-Cross-Layer-BPTT
 * `Packed Ternary/Int4 Gated minGRU + 1-Token Shift -> Tied Int4 2-Level Cluster Head`.
 *
 * Key upgrades over v34 (`tsetlin_v34_hybrid_kernel.c`):
 *   1. Tied `int4` (or `int8`) token embedding + 2-level semantic cluster softmax (`C` clusters
 *      x `M` tokens, `V = C * M`) — eliminates the untied SemFreq output head (`~115-150 KiB`
 *      saved at `<= 298 KiB`, enabling `V = 512 / 1024 / 2048` and wider/deeper backbones).
 *   2. Native packed backbone weights (`w_mode = 2` ternary 5-trits/byte, `4` block-split int4
 *      2-nibbles/byte, or `8` int8) with per-row Q1 `uint8` scales. Eval and greedy decode read
 *      directly from the packed byte arrays (`0 B` unpacked weight RAM).
 *   3. Residual gated `minGRU` block (`L = 1..8`, `D` residual/emb width, `H` recurrent width):
 *      - 50/50 1-token channel shift (`x_t` + `x_{t-1}`)
 *      - `minGRU` recurrence (`z = sig_q8(Wz x + bz)`, `v = tanh_q7(Wh x + bh)`)
 *      - Multiplicative output gate (`out = h * sig_q8(Wo x + bo)`) — zero RTRL trace needed!
 *      - Per-layer projection `proj_l = Wp_l @ IntRMSNorm(out_l)` feeding both the residual
 *        highway `r_{l+1} = r_l + proj_l` and summed readout `u = IntRMSNorm(sum_l proj_l)`.
 *   4. Strictly forward-only within-layer diagonal RTRL (`e_wz`, `e_wh` of shape `[L, H, D]`,
 *      zero cross-layer BPTT) + 1-step local gradient into `TokEmb`, with bit-exact SIMD
 *      (AVX2 & ARM NEON) acceleration on BOTH forward dots AND backward RTRL/outer-product loops.
 *   5. Lightweight `O(1)` `H0-H3` induction / Dirichlet cache directly on cluster & token logits
 *      (no binary-tree overhead), plus `gen_head_mask` decode-time toggle (e.g. `H3`-only decode).
 *
 * Strictly pure integer: 0 FP instructions in compiled `.so`, 0 FP type keywords.
 *
 * Compile:
 *   gcc -O3 -march=native -fopenmp -Wall -Wextra -Werror -shared -fPIC -I. \
 *       -o /tmp/libtsetlin_v34_1.so tsetlin_v34_1_kernel.c
 */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX2__) && !defined(V341_FORCE_SCALAR)
#include <immintrin.h>
#elif defined(__ARM_NEON) && !defined(V341_FORCE_SCALAR)
#include <arm_neon.h>
#endif

#include "v28_scaling/v28_integer_math.h"

#define V341_MAX_L        8
#define V341_MAX_D        512
#define V341_MAX_H        1024
#define V341_MAX_C        128
#define V341_MAX_M        128
#define V341_MAX_V        8192
#define V341_MAX_WIN      4096
#define V341_TOPK         4
#define V341_N_HEADS      5     /* 0=H0u, 1=H0b, 2=H1, 3=H2, 4=H3 */
#define V341_W_CAP_Q6     8128  /* 127 * 64 */
#define V341_B_CAP_Q6     32768 /* 512 * 64 */
#define V341_LUT_HALF     256
#define V341_EXP_MAX      1024  /* Q6 diff 0..1024 (0..16 nats) */
#define V341_LOGIT_CAP    768   /* +-12 nats in Q6 */
#define V341_MAX_BEAM_C   32

/* -------------------------------------------------------------------------
 * 1. Exact Pure-Integer Primitives & Static LUTs (ZERO FP)
 * ------------------------------------------------------------------------- */

static inline uint64_t v341_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t v341_xs64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static inline int8_t v341_clamp_i8(int32_t x) {
    if (x < -127) return (int8_t)-127;
    if (x > 127)  return (int8_t)127;
    return (int8_t)x;
}

static inline int32_t v341_shr8_round(int32_t x) {
    return (x + 128 + (x >> 31)) >> 8;
}

static inline int32_t v341_shr_round(int32_t x, int sh) {
    if (sh <= 0) return x;
    int32_t h = 1 << (sh - 1);
    return (x + h + (x >> 31)) >> sh;
}

static inline uint32_t v341_isqrt_u32(uint32_t n) {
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

static const uint8_t V341_LN_FRAC_Q8[16] = {
    0, 16, 30, 44, 57, 70, 81, 93, 104, 114, 124, 134, 143, 152, 161, 169
};

static inline int32_t v341_ln_q4(uint32_t x) {
    if (x <= 1u) return 0;
    int e = 31 - __builtin_clz(x);
    uint32_t f = (e >= 4) ? ((x >> (e - 4)) & 15u) : ((x << (4 - e)) & 15u);
    int32_t q8 = e * 177 + ((e * 7) >> 4) + (int32_t)V341_LN_FRAC_Q8[f];
    return (q8 + 8) >> 4;
}

/* round(256 * ln(1 + (k + 0.5) / 64)) for k = 0..63 (for Q6 log-softmax) */
static const uint8_t V341_LN1P64_Q8[64] = {
      2,   6,  10,  14,  17,  21,  25,  28,
     32,  36,  39,  43,  46,  50,  53,  57,
     60,  63,  67,  70,  73,  76,  79,  83,
     86,  89,  92,  95,  98, 101, 104, 107,
    110, 113, 115, 118, 121, 124, 127, 129,
    132, 135, 137, 140, 143, 145, 148, 150,
    153, 155, 158, 160, 163, 165, 167, 170,
    172, 174, 177, 179, 181, 184, 186, 188
};

/* Approximate round(64 * ln(S / 65535)) for S >= 65535 (< 0.01 nat error, 0 FP) */
static inline int32_t v341_ln_q6_from_q16(uint32_t S) {
    if (S <= 65535u) return 0;
    int e = 31 - __builtin_clz(S);
    int e_rel = e - 16;
    if (e_rel < 0) return 0;
    uint32_t frac = (S >> (e - 6)) & 63u;
    int32_t q8 = e_rel * 177 + ((e_rel * 114) >> 8) + (int32_t)V341_LN1P64_Q8[frac];
    return (q8 + 2) >> 2;
}

/* 5-trits-per-byte decode table (243 entries, padded to 8 bytes for single 64-bit copy) */
static int8_t V341_T5_LUT[256][8];
static int    V341_T5_READY = 0;

static void v341_ensure_t5_lut(void) {
    if (V341_T5_READY) return;
    memset(V341_T5_LUT, 0, sizeof(V341_T5_LUT));
    for (int b = 0; b < 243; b++) {
        int x = b;
        for (int k = 0; k < 5; k++) {
            V341_T5_LUT[b][k] = (int8_t)((x % 3) - 1);
            x /= 3;
        }
    }
    V341_T5_READY = 1;
}

/* -------------------------------------------------------------------------
 * 2. Bit-Exact SIMD Dot Products, Packed Int4/Ternary Dots & Backward Ops
 * ------------------------------------------------------------------------- */

static inline int32_t v341_dot_i8(const int8_t * __restrict__ a, const int8_t * __restrict__ b, int n) {
    int i = 0;
    int32_t s = 0;
#if defined(__AVX2__) && !defined(V341_FORCE_SCALAR)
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
#elif defined(__ARM_NEON) && !defined(V341_FORCE_SCALAR)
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

/*
 * Native block-split int4 dot product with int8 activation `x` (`n` even).
 * Layout: for every full 32-element block `b`:
 *   byte `p[b/2 + k]` (`k=0..15`) stores `w[b + k]` in low nibble, `w[b + 16 + k]` in high nibble.
 * Tail (`r = n - b < 32`, even): byte `p[b/2 + k]` stores `w[b + 2*k]` (lo), `w[b + 2*k + 1]` (hi).
 * Bit-exact across AVX2, ARM NEON (dotprod & fallback), and scalar!
 */
static inline int32_t v341_dot_i4_i8(const uint8_t * __restrict__ pk, const int8_t * __restrict__ x, int n) {
    int i = 0;
    int32_t s = 0;
#if defined(__AVX2__) && !defined(V341_FORCE_SCALAR)
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    for (; i + 32 <= n; i += 32) {
        __m256i raw = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(pk + (i >> 1))));
        __m256i w0 = _mm256_srai_epi16(_mm256_slli_epi16(raw, 12), 12);
        __m256i w1 = _mm256_srai_epi16(_mm256_slli_epi16(raw, 8), 12);
        __m256i x0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(x + i)));
        __m256i x1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(x + i + 16)));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(w0, x0));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(w1, x1));
    }
    acc0 = _mm256_add_epi32(acc0, acc1);
    __m128i lo = _mm256_castsi256_si128(acc0);
    __m128i hi = _mm256_extracti128_si256(acc0, 1);
    __m128i v = _mm_add_epi32(lo, hi);
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1));
    s = _mm_cvtsi128_si32(v);
#elif defined(__ARM_NEON) && !defined(V341_FORCE_SCALAR)
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    for (; i + 32 <= n; i += 32) {
        int8x16_t raw = vreinterpretq_s8_u8(vld1q_u8(pk + (i >> 1)));
        int8x16_t w0 = vshrq_n_s8(vshlq_n_s8(raw, 4), 4);
        int8x16_t w1 = vshrq_n_s8(raw, 4);
        int8x16_t x0 = vld1q_s8(x + i);
        int8x16_t x1 = vld1q_s8(x + i + 16);
#ifdef __ARM_FEATURE_DOTPROD
        acc0 = vdotq_s32(acc0, w0, x0);
        acc1 = vdotq_s32(acc1, w1, x1);
#else
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(w0), vget_low_s8(x0)));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_high_s8(w0), vget_high_s8(x0)));
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(w1), vget_low_s8(x1)));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_high_s8(w1), vget_high_s8(x1)));
#endif
    }
    acc0 = vaddq_s32(acc0, acc1);
#ifdef __aarch64__
    s = vaddvq_s32(acc0);
#else
    int32x2_t vp = vpadd_s32(vget_low_s32(acc0), vget_high_s32(acc0));
    s = vget_lane_s32(vpadd_s32(vp, vp), 0);
#endif
#else
    for (; i + 32 <= n; i += 32) {
        const uint8_t *p = pk + (i >> 1);
        for (int k = 0; k < 16; k++) {
            uint8_t b = p[k];
            int32_t ul = (int32_t)(b & 0x0Fu);
            int32_t uh = (int32_t)(b >> 4);
            int32_t sl = (ul >= 8) ? (ul - 16) : ul;
            int32_t sh = (uh >= 8) ? (uh - 16) : uh;
            s += sl * (int32_t)x[i + k] + sh * (int32_t)x[i + 16 + k];
        }
    }
#endif
    /* Tail (< 32 elements, interleaved pairs) */
    const uint8_t *pt = pk + (i >> 1);
    int tk = 0;
    for (; i + 1 < n; i += 2, tk++) {
        uint8_t b = pt[tk];
        int32_t ul = (int32_t)(b & 0x0Fu);
        int32_t uh = (int32_t)(b >> 4);
        int32_t sl = (ul >= 8) ? (ul - 16) : ul;
        int32_t sh = (uh >= 8) ? (uh - 16) : uh;
        s += sl * (int32_t)x[i] + sh * (int32_t)x[i + 1];
    }
    return s;
}

static inline int32_t v341_row_bytes(int cols, int w_mode) {
    if (w_mode == 2) return (cols + 4) / 5;
    if (w_mode == 4) return (cols + 1) / 2;
    return cols;
}

static inline void v341_pack_row(const int8_t *q, int cols, int w_mode, uint8_t *out) {
    if (w_mode == 2) {
        int nb = (cols + 4) / 5;
        for (int k = 0; k < nb; k++) {
            int j0 = k * 5;
            int b = 0, p3 = 1;
            for (int r = 0; r < 5; r++) {
                int t = (j0 + r < cols) ? (int)q[j0 + r] : 0;
                if (t < -1) t = -1;
                else if (t > 1) t = 1;
                b += (t + 1) * p3;
                p3 *= 3;
            }
            out[k] = (uint8_t)b;
        }
    } else if (w_mode == 4) {
        int i = 0;
        for (; i + 32 <= cols; i += 32) {
            uint8_t *p = out + (i >> 1);
            for (int k = 0; k < 16; k++) {
                uint8_t lo = (uint8_t)((int32_t)q[i + k] & 0x0F);
                uint8_t hi = (uint8_t)((int32_t)q[i + 16 + k] & 0x0F);
                p[k] = (uint8_t)(lo | (hi << 4));
            }
        }
        uint8_t *pt = out + (i >> 1);
        int tk = 0;
        for (; i + 1 < cols; i += 2, tk++) {
            uint8_t lo = (uint8_t)((int32_t)q[i] & 0x0F);
            uint8_t hi = (uint8_t)((int32_t)q[i + 1] & 0x0F);
            pt[tk] = (uint8_t)(lo | (hi << 4));
        }
    } else {
        memcpy(out, q, (size_t)cols);
    }
}

/* Quantize one Q6 row into `q[cols]` (int8) + `scale_q1` (uint8 in 1..255) */
static inline void v341_quant_row(
    const int16_t *w_q6, int cols, int w_mode, int8_t *q_out, uint8_t *scale_out
) {
    if (w_mode == 2) {
        int64_t sum_abs = 0;
        for (int j = 0; j < cols; j++) {
            int32_t w = (int32_t)w_q6[j];
            sum_abs += (w >= 0) ? w : -w;
        }
        int32_t mean_abs = (int32_t)(sum_abs / (int64_t)cols);
        if (mean_abs < 1) mean_abs = 1;
        int32_t thr = mean_abs >> 1; /* BitNet b1.58: 0.5 * mean(|W|) */
        if (thr < 1) thr = 1;
        int64_t nz_sum = 0;
        int32_t nz_cnt = 0;
        for (int j = 0; j < cols; j++) {
            int32_t w = (int32_t)w_q6[j];
            if (w >= thr) {
                q_out[j] = 1; nz_sum += w; nz_cnt++;
            } else if (w <= -thr) {
                q_out[j] = -1; nz_sum -= w; nz_cnt++;
            } else {
                q_out[j] = 0;
            }
        }
        int32_t s_q6 = (nz_cnt > 0) ? (int32_t)(nz_sum / (int64_t)nz_cnt) : mean_abs;
        int32_t sq1 = (s_q6 + 16) >> 5;
        if (sq1 < 1) sq1 = 1;
        else if (sq1 > 255) sq1 = 255;
        *scale_out = (uint8_t)sq1;
    } else if (w_mode == 4) {
        int32_t amax = 0;
        int64_t sum_abs = 0;
        for (int j = 0; j < cols; j++) {
            int32_t w = (int32_t)w_q6[j];
            int32_t a = (w >= 0) ? w : -w;
            if (a > amax) amax = a;
            sum_abs += a;
        }
        int32_t mean_abs = (int32_t)(sum_abs / (int64_t)cols);
        int32_t clip = mean_abs * 3;
        if (clip < 32 || clip > amax) clip = amax;
        int32_t sq1 = (clip + 16) >> 5;
        if (sq1 < 1) sq1 = 1;
        else if (sq1 > 255) sq1 = 255;
        *scale_out = (uint8_t)sq1;
        int32_t denom = sq1 * 32; /* clip in Q6 ~ sq1 * 32 */
        int32_t half = denom >> 1;
        for (int j = 0; j < cols; j++) {
            int32_t num = (int32_t)w_q6[j] * 7;
            int32_t qv = (num >= 0) ? ((num + half) / denom) : -((-num + half) / denom);
            if (qv < -7) qv = -7;
            else if (qv > 7) qv = 7;
            q_out[j] = (int8_t)qv;
        }
    } else {
        *scale_out = 1u;
        for (int j = 0; j < cols; j++) {
            q_out[j] = (int8_t)v28_q6_to_i8(w_q6[j]);
        }
    }
}

/* Native packed dot product scaled back to int8-equivalent units (0 unpack RAM!) */
static inline int32_t v341_dot_packed_equiv(
    const uint8_t *pack_row, uint8_t scale_q1, const int8_t *x, int cols, int w_mode
) {
    if (w_mode == 4) {
        int32_t raw = v341_dot_i4_i8(pack_row, x, cols);
        return (raw * (int32_t)scale_q1) / 14;
    }
    if (w_mode == 2) {
        int8_t buf[V341_MAX_H + 8];
        int nb = (cols + 4) / 5;
        for (int k = 0; k < nb; k++) memcpy(buf + k * 5, V341_T5_LUT[pack_row[k]], 8);
        int32_t raw = v341_dot_i8(buf, x, cols);
        return (raw * (int32_t)scale_q1) >> 1;
    }
    return v341_dot_i8((const int8_t *)pack_row, x, cols);
}

/* Unpacked quantized dot product (used during training; bit-exact with `v341_dot_packed_equiv`) */
static inline int32_t v341_dot_quant_equiv(
    const int8_t *q_row, uint8_t scale_q1, const int8_t *x, int cols, int w_mode
) {
    int32_t raw = v341_dot_i8(q_row, x, cols);
    if (w_mode == 4) return (raw * (int32_t)scale_q1) / 14;
    if (w_mode == 2) return (raw * (int32_t)scale_q1) >> 1;
    return raw;
}

/* Unpack a single embedding row into int8 activation vector `dst[D]` */
static inline void v341_embed_unpack_row(
    const uint8_t *pack_row, uint8_t scale_q1, int D, int e_mode, int8_t *dst
) {
    if (e_mode == 8) {
        memcpy(dst, pack_row, (size_t)D);
        return;
    }
    int32_t sc = (int32_t)scale_q1;
    int i = 0;
    for (; i + 32 <= D; i += 32) {
        const uint8_t *p = pack_row + (i >> 1);
        for (int k = 0; k < 16; k++) {
            uint8_t b = p[k];
            int32_t ul = (int32_t)(b & 0x0Fu);
            int32_t uh = (int32_t)(b >> 4);
            int32_t sl = (ul >= 8) ? (ul - 16) : ul;
            int32_t sh = (uh >= 8) ? (uh - 16) : uh;
            dst[i + k]      = v341_clamp_i8((sl * sc) / 14);
            dst[i + 16 + k] = v341_clamp_i8((sh * sc) / 14);
        }
    }
    const uint8_t *pt = pack_row + (i >> 1);
    int tk = 0;
    for (; i + 1 < D; i += 2, tk++) {
        uint8_t b = pt[tk];
        int32_t ul = (int32_t)(b & 0x0Fu);
        int32_t uh = (int32_t)(b >> 4);
        int32_t sl = (ul >= 8) ? (ul - 16) : ul;
        int32_t sh = (uh >= 8) ? (uh - 16) : uh;
        dst[i]     = v341_clamp_i8((sl * sc) / 14);
        dst[i + 1] = v341_clamp_i8((sh * sc) / 14);
    }
}

/* Bit-exact SIMD `acc[j] += s * (int32_t)w[j]` */
static inline void v341_axpy_i8_i32(int32_t * __restrict__ acc, const int8_t * __restrict__ w, int n, int32_t s) {
    if (s == 0) return;
    int j = 0;
#if defined(__AVX2__) && !defined(V341_FORCE_SCALAR)
    __m256i vs = _mm256_set1_epi32(s);
    for (; j + 8 <= n; j += 8) {
        __m256i vw = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(w + j)));
        __m256i va = _mm256_loadu_si256((const __m256i *)(acc + j));
        va = _mm256_add_epi32(va, _mm256_mullo_epi32(vw, vs));
        _mm256_storeu_si256((__m256i *)(acc + j), va);
    }
#elif defined(__ARM_NEON) && !defined(V341_FORCE_SCALAR)
    for (; j + 8 <= n; j += 8) {
        int16x8_t w16 = vmovl_s8(vld1_s8(w + j));
        int32x4_t w0 = vmovl_s16(vget_low_s16(w16));
        int32x4_t w1 = vmovl_s16(vget_high_s16(w16));
        vst1q_s32(acc + j,     vmlaq_n_s32(vld1q_s32(acc + j),     w0, s));
        vst1q_s32(acc + j + 4, vmlaq_n_s32(vld1q_s32(acc + j + 4), w1, s));
    }
#endif
    for (; j < n; j++) acc[j] += s * (int32_t)w[j];
}

/* Bit-exact SIMD `acc[j] += v28_shr_trunc(g * (int32_t)x[j], sh)` for sh in {4, 5, 6} */
static inline void v341_outer_add_shr(
    int32_t * __restrict__ acc, const int8_t * __restrict__ x, int n, int32_t g, int sh
) {
    if (g == 0) return;
    int j = 0;
    int32_t mask = (1 << sh) - 1;
    (void)mask;
#if defined(__AVX2__) && !defined(V341_FORCE_SCALAR)
    __m256i vg = _mm256_set1_epi32(g);
    __m256i vm = _mm256_set1_epi32(mask);
    if (sh == 4) {
        for (; j + 8 <= n; j += 8) {
            __m256i vx = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(x + j)));
            __m256i p = _mm256_mullo_epi32(vx, vg);
            __m256i d = _mm256_srai_epi32(_mm256_add_epi32(p, _mm256_and_si256(_mm256_srai_epi32(p, 31), vm)), 4);
            _mm256_storeu_si256((__m256i *)(acc + j), _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(acc + j)), d));
        }
    } else if (sh == 5) {
        for (; j + 8 <= n; j += 8) {
            __m256i vx = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(x + j)));
            __m256i p = _mm256_mullo_epi32(vx, vg);
            __m256i d = _mm256_srai_epi32(_mm256_add_epi32(p, _mm256_and_si256(_mm256_srai_epi32(p, 31), vm)), 5);
            _mm256_storeu_si256((__m256i *)(acc + j), _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(acc + j)), d));
        }
    } else if (sh == 6) {
        for (; j + 8 <= n; j += 8) {
            __m256i vx = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(x + j)));
            __m256i p = _mm256_mullo_epi32(vx, vg);
            __m256i d = _mm256_srai_epi32(_mm256_add_epi32(p, _mm256_and_si256(_mm256_srai_epi32(p, 31), vm)), 6);
            _mm256_storeu_si256((__m256i *)(acc + j), _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(acc + j)), d));
        }
    }
#elif defined(__ARM_NEON) && !defined(V341_FORCE_SCALAR)
    int32x4_t vm = vdupq_n_s32(mask);
    if (sh == 4) {
        for (; j + 8 <= n; j += 8) {
            int16x8_t x16 = vmovl_s8(vld1_s8(x + j));
            int32x4_t p0 = vmulq_n_s32(vmovl_s16(vget_low_s16(x16)), g);
            int32x4_t p1 = vmulq_n_s32(vmovl_s16(vget_high_s16(x16)), g);
            int32x4_t d0 = vshrq_n_s32(vaddq_s32(p0, vandq_s32(vshrq_n_s32(p0, 31), vm)), 4);
            int32x4_t d1 = vshrq_n_s32(vaddq_s32(p1, vandq_s32(vshrq_n_s32(p1, 31), vm)), 4);
            vst1q_s32(acc + j,     vaddq_s32(vld1q_s32(acc + j),     d0));
            vst1q_s32(acc + j + 4, vaddq_s32(vld1q_s32(acc + j + 4), d1));
        }
    } else if (sh == 5) {
        for (; j + 8 <= n; j += 8) {
            int16x8_t x16 = vmovl_s8(vld1_s8(x + j));
            int32x4_t p0 = vmulq_n_s32(vmovl_s16(vget_low_s16(x16)), g);
            int32x4_t p1 = vmulq_n_s32(vmovl_s16(vget_high_s16(x16)), g);
            int32x4_t d0 = vshrq_n_s32(vaddq_s32(p0, vandq_s32(vshrq_n_s32(p0, 31), vm)), 5);
            int32x4_t d1 = vshrq_n_s32(vaddq_s32(p1, vandq_s32(vshrq_n_s32(p1, 31), vm)), 5);
            vst1q_s32(acc + j,     vaddq_s32(vld1q_s32(acc + j),     d0));
            vst1q_s32(acc + j + 4, vaddq_s32(vld1q_s32(acc + j + 4), d1));
        }
    } else if (sh == 6) {
        for (; j + 8 <= n; j += 8) {
            int16x8_t x16 = vmovl_s8(vld1_s8(x + j));
            int32x4_t p0 = vmulq_n_s32(vmovl_s16(vget_low_s16(x16)), g);
            int32x4_t p1 = vmulq_n_s32(vmovl_s16(vget_high_s16(x16)), g);
            int32x4_t d0 = vshrq_n_s32(vaddq_s32(p0, vandq_s32(vshrq_n_s32(p0, 31), vm)), 6);
            int32x4_t d1 = vshrq_n_s32(vaddq_s32(p1, vandq_s32(vshrq_n_s32(p1, 31), vm)), 6);
            vst1q_s32(acc + j,     vaddq_s32(vld1q_s32(acc + j),     d0));
            vst1q_s32(acc + j + 4, vaddq_s32(vld1q_s32(acc + j + 4), d1));
        }
    }
#endif
    for (; j < n; j++) acc[j] += v28_shr_trunc(g * (int32_t)x[j], sh);
}

/*
 * Bit-exact SIMD within-layer diagonal RTRL row update:
 *   nz = clamp(shr8_round(omz * ez[j]) + shr5_round(dz * xl[j]), -16384, 16384)
 *   nh = clamp(shr8_round(omz * eh[j]) + shr5_round(dv * xl[j]), -16384, 16384)
 *   ez[j] = (int16_t)nz; eh[j] = (int16_t)nh;
 *   if (dhi != 0): az[j] += shr8_trunc(dhi * nz); ah[j] += shr8_trunc(dhi * nh);
 */
static inline void v341_rtrl_row_update(
    int16_t * __restrict__ ez, int16_t * __restrict__ eh,
    int32_t * __restrict__ az, int32_t * __restrict__ ah,
    const int8_t * __restrict__ xl, int D,
    int32_t omz, int32_t dz, int32_t dv, int32_t dhi
) {
    int j = 0;
#if defined(__AVX2__) && !defined(V341_FORCE_SCALAR)
    __m256i vomz = _mm256_set1_epi32(omz);
    __m256i vdz  = _mm256_set1_epi32(dz);
    __m256i vdv  = _mm256_set1_epi32(dv);
    __m256i v128 = _mm256_set1_epi32(128);
    __m256i v16  = _mm256_set1_epi32(16);
    __m256i vlo  = _mm256_set1_epi32(-16384);
    __m256i vhi  = _mm256_set1_epi32(16384);
    __m256i vdhi = _mm256_set1_epi32(dhi);
    __m256i v255 = _mm256_set1_epi32(255);
    for (; j + 8 <= D; j += 8) {
        __m256i vx = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(xl + j)));
        __m256i vz = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(ez + j)));
        __m256i vh = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(eh + j)));

        __m256i pz = _mm256_mullo_epi32(vomz, vz);
        __m256i tz = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(pz, v128), _mm256_srai_epi32(pz, 31)), 8);
        __m256i qz = _mm256_mullo_epi32(vdz, vx);
        __m256i iz = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(qz, v16), _mm256_srai_epi32(qz, 31)), 5);
        __m256i nz = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(tz, iz), vlo), vhi);

        __m256i ph = _mm256_mullo_epi32(vomz, vh);
        __m256i th = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(ph, v128), _mm256_srai_epi32(ph, 31)), 8);
        __m256i qh = _mm256_mullo_epi32(vdv, vx);
        __m256i ih = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(qh, v16), _mm256_srai_epi32(qh, 31)), 5);
        __m256i nh = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(th, ih), vlo), vhi);

        __m128i nz16 = _mm_packs_epi32(_mm256_castsi256_si128(nz), _mm256_extracti128_si256(nz, 1));
        __m128i nh16 = _mm_packs_epi32(_mm256_castsi256_si128(nh), _mm256_extracti128_si256(nh, 1));
        _mm_storeu_si128((__m128i *)(ez + j), nz16);
        _mm_storeu_si128((__m128i *)(eh + j), nh16);

        if (dhi != 0) {
            __m256i gz = _mm256_mullo_epi32(vdhi, nz);
            __m256i gh = _mm256_mullo_epi32(vdhi, nh);
            gz = _mm256_srai_epi32(_mm256_add_epi32(gz, _mm256_and_si256(_mm256_srai_epi32(gz, 31), v255)), 8);
            gh = _mm256_srai_epi32(_mm256_add_epi32(gh, _mm256_and_si256(_mm256_srai_epi32(gh, 31), v255)), 8);
            _mm256_storeu_si256((__m256i *)(az + j), _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(az + j)), gz));
            _mm256_storeu_si256((__m256i *)(ah + j), _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(ah + j)), gh));
        }
    }
#elif defined(__ARM_NEON) && !defined(V341_FORCE_SCALAR)
    int32x4_t v128 = vdupq_n_s32(128);
    int32x4_t v16  = vdupq_n_s32(16);
    int32x4_t vlo  = vdupq_n_s32(-16384);
    int32x4_t vhi  = vdupq_n_s32(16384);
    int32x4_t v255 = vdupq_n_s32(255);
    for (; j + 8 <= D; j += 8) {
        int16x8_t x16 = vmovl_s8(vld1_s8(xl + j));
        int32x4_t x0 = vmovl_s16(vget_low_s16(x16));
        int32x4_t x1 = vmovl_s16(vget_high_s16(x16));
        int16x8_t ez16 = vld1q_s16(ez + j);
        int16x8_t eh16 = vld1q_s16(eh + j);

        int32x4_t pz0 = vmulq_n_s32(vmovl_s16(vget_low_s16(ez16)), omz);
        int32x4_t pz1 = vmulq_n_s32(vmovl_s16(vget_high_s16(ez16)), omz);
        int32x4_t tz0 = vshrq_n_s32(vaddq_s32(vaddq_s32(pz0, v128), vshrq_n_s32(pz0, 31)), 8);
        int32x4_t tz1 = vshrq_n_s32(vaddq_s32(vaddq_s32(pz1, v128), vshrq_n_s32(pz1, 31)), 8);
        int32x4_t qz0 = vmulq_n_s32(x0, dz);
        int32x4_t qz1 = vmulq_n_s32(x1, dz);
        int32x4_t iz0 = vshrq_n_s32(vaddq_s32(vaddq_s32(qz0, v16), vshrq_n_s32(qz0, 31)), 5);
        int32x4_t iz1 = vshrq_n_s32(vaddq_s32(vaddq_s32(qz1, v16), vshrq_n_s32(qz1, 31)), 5);
        int32x4_t nz0 = vminq_s32(vmaxq_s32(vaddq_s32(tz0, iz0), vlo), vhi);
        int32x4_t nz1 = vminq_s32(vmaxq_s32(vaddq_s32(tz1, iz1), vlo), vhi);

        int32x4_t ph0 = vmulq_n_s32(vmovl_s16(vget_low_s16(eh16)), omz);
        int32x4_t ph1 = vmulq_n_s32(vmovl_s16(vget_high_s16(eh16)), omz);
        int32x4_t th0 = vshrq_n_s32(vaddq_s32(vaddq_s32(ph0, v128), vshrq_n_s32(ph0, 31)), 8);
        int32x4_t th1 = vshrq_n_s32(vaddq_s32(vaddq_s32(ph1, v128), vshrq_n_s32(ph1, 31)), 8);
        int32x4_t qh0 = vmulq_n_s32(x0, dv);
        int32x4_t qh1 = vmulq_n_s32(x1, dv);
        int32x4_t ih0 = vshrq_n_s32(vaddq_s32(vaddq_s32(qh0, v16), vshrq_n_s32(qh0, 31)), 5);
        int32x4_t ih1 = vshrq_n_s32(vaddq_s32(vaddq_s32(qh1, v16), vshrq_n_s32(qh1, 31)), 5);
        int32x4_t nh0 = vminq_s32(vmaxq_s32(vaddq_s32(th0, ih0), vlo), vhi);
        int32x4_t nh1 = vminq_s32(vmaxq_s32(vaddq_s32(th1, ih1), vlo), vhi);

        vst1q_s16(ez + j, vcombine_s16(vqmovn_s32(nz0), vqmovn_s32(nz1)));
        vst1q_s16(eh + j, vcombine_s16(vqmovn_s32(nh0), vqmovn_s32(nh1)));

        if (dhi != 0) {
            int32x4_t gz0 = vmulq_n_s32(nz0, dhi);
            int32x4_t gz1 = vmulq_n_s32(nz1, dhi);
            int32x4_t gh0 = vmulq_n_s32(nh0, dhi);
            int32x4_t gh1 = vmulq_n_s32(nh1, dhi);
            gz0 = vshrq_n_s32(vaddq_s32(gz0, vandq_s32(vshrq_n_s32(gz0, 31), v255)), 8);
            gz1 = vshrq_n_s32(vaddq_s32(gz1, vandq_s32(vshrq_n_s32(gz1, 31), v255)), 8);
            gh0 = vshrq_n_s32(vaddq_s32(gh0, vandq_s32(vshrq_n_s32(gh0, 31), v255)), 8);
            gh1 = vshrq_n_s32(vaddq_s32(gh1, vandq_s32(vshrq_n_s32(gh1, 31), v255)), 8);
            vst1q_s32(az + j,     vaddq_s32(vld1q_s32(az + j),     gz0));
            vst1q_s32(az + j + 4, vaddq_s32(vld1q_s32(az + j + 4), gz1));
            vst1q_s32(ah + j,     vaddq_s32(vld1q_s32(ah + j),     gh0));
            vst1q_s32(ah + j + 4, vaddq_s32(vld1q_s32(ah + j + 4), gh1));
        }
    }
#endif
    for (; j < D; j++) {
        int32_t xj = (int32_t)xl[j];
        int32_t nz = v341_shr8_round(omz * (int32_t)ez[j]) + v341_shr_round(dz * xj, 5);
        int32_t nh = v341_shr8_round(omz * (int32_t)eh[j]) + v341_shr_round(dv * xj, 5);
        if (nz < -16384) nz = -16384; else if (nz > 16384) nz = 16384;
        if (nh < -16384) nh = -16384; else if (nh > 16384) nh = 16384;
        ez[j] = (int16_t)nz;
        eh[j] = (int16_t)nh;
        if (dhi != 0) {
            az[j] += v28_shr_trunc(dhi * nz, 8);
            ah[j] += v28_shr_trunc(dhi * nh, 8);
        }
    }
}

/* Exposed helpers for verification & Python sync */
int32_t v341_simd_mode_c(void) {
#if defined(__AVX2__) && !defined(V341_FORCE_SCALAR)
    return 1;
#elif defined(__ARM_NEON) && !defined(V341_FORCE_SCALAR)
#ifdef __ARM_FEATURE_DOTPROD
    return 3;
#else
    return 2;
#endif
#else
    return 0;
#endif
}

int v341_omp_max_threads_c(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

int32_t v341_dot_i4_i8_c(const uint8_t *pk, const int8_t *x, int32_t n) {
    return v341_dot_i4_i8(pk, x, n);
}

void v341_quant_pack_matrix_c(
    int32_t rows, int32_t cols, int32_t w_mode,
    const int16_t *w_q6, int8_t *q_out, uint8_t *scale_out, uint8_t *pack_out
) {
    v341_ensure_t5_lut();
    int rb = v341_row_bytes(cols, w_mode);
    for (int r = 0; r < rows; r++) {
        int8_t *qr = q_out + (size_t)r * cols;
        v341_quant_row(w_q6 + (size_t)r * cols, cols, w_mode, qr, scale_out + r);
        if (pack_out) v341_pack_row(qr, cols, w_mode, pack_out + (size_t)r * rb);
    }
}

void v341_pack_matrix_c(
    int32_t rows, int32_t cols, int32_t w_mode,
    const int8_t *q_in, uint8_t *pack_out
) {
    v341_ensure_t5_lut();
    int rb = v341_row_bytes(cols, w_mode);
    for (int r = 0; r < rows; r++) {
        v341_pack_row(q_in + (size_t)r * cols, cols, w_mode, pack_out + (size_t)r * rb);
    }
}

/* -------------------------------------------------------------------------
 * 3. Lightweight O(1) H0-H3 Induction & Cluster/Token Dirichlet Cache
 * ------------------------------------------------------------------------- */

typedef struct {
    uint16_t ring_tok[V341_MAX_WIN];
    uint64_t ring_c64[V341_MAX_WIN];
    int32_t  ring_len;
    int32_t  ring_pos;
    uint16_t cls_cnt[V341_MAX_C];
    uint16_t tok_cnt[V341_MAX_V];
    uint16_t h3_ring[V341_MAX_WIN];
    int32_t  h3_len;
    int32_t  h3_pos;
} V341AttnCtx;

typedef struct {
    uint16_t tok[4][V341_TOPK];
    int16_t  wt[4][V341_TOPK];
    int16_t  sc[4][V341_TOPK];
    uint8_t  cnt[4];
} V341AttnCands;

static inline void v341_attn_reset(V341AttnCtx *st, int C, int V, int use_h3) {
    st->ring_len = 0;
    st->ring_pos = 0;
    if (use_h3 && (st->h3_len > 0 || st->h3_pos > 0)) {
        memset(st->cls_cnt, 0, (size_t)C * sizeof(uint16_t));
        memset(st->tok_cnt, 0, (size_t)V * sizeof(uint16_t));
    }
    st->h3_len = 0;
    st->h3_pos = 0;
}

static inline void v341_topk_ins(V341AttnCands *ac, int h, uint16_t tok, int16_t sc, int16_t wt) {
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
    if (n == V341_TOPK) {
        if (sc <= ac->sc[h][V341_TOPK - 1]) return;
        pos = V341_TOPK - 1;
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

static inline void v341_attn_push(
    V341AttnCtx *st, uint16_t tok, uint64_t c64,
    int head_mask, int h3_win, const uint8_t *tok_cls
) {
    const int WM = V341_MAX_WIN - 1;
    if (head_mask & 7) {
        st->ring_tok[st->ring_pos] = tok;
        st->ring_c64[st->ring_pos] = c64;
        st->ring_pos = (st->ring_pos + 1) & WM;
        if (st->ring_len < V341_MAX_WIN) st->ring_len++;
    }
    if ((head_mask & 8) && h3_win > 0) {
        int hw = (h3_win <= V341_MAX_WIN) ? h3_win : V341_MAX_WIN;
        if (st->h3_len >= hw) {
            uint16_t old = st->h3_ring[st->h3_pos];
            uint8_t oc = tok_cls[old];
            if (st->tok_cnt[old] > 0) st->tok_cnt[old]--;
            if (st->cls_cnt[oc] > 0)  st->cls_cnt[oc]--;
        } else {
            st->h3_len++;
        }
        st->h3_ring[st->h3_pos] = tok;
        st->h3_pos++;
        if (st->h3_pos >= hw) st->h3_pos = 0;
        uint8_t nc = tok_cls[tok];
        if (st->tok_cnt[tok] < 65000u) st->tok_cnt[tok]++;
        if (st->cls_cnt[nc]  < 65000u) st->cls_cnt[nc]++;
    }
}

static inline void v341_attn_extract(
    const V341AttnCtx *st, int attn_win, int h2_win, int head_mask, V341AttnCands *ac
) {
    ac->cnt[0] = ac->cnt[1] = ac->cnt[2] = ac->cnt[3] = 0;
    if ((head_mask & 7) == 0 || st->ring_len < 3 || attn_win < 3) return;
    const int WM = V341_MAX_WIN - 1;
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
                    v341_topk_ins(ac, 1, cand, (int16_t)((is_tri ? 160 : 96) - rec), (int16_t)(is_tri ? 64 : 32));
                } else {
                    v341_topk_ins(ac, 0, cand, (int16_t)(64 - rec), (int16_t)(rec < 4 ? 20 : (rec < 16 ? 14 : 10)));
                }
            } else if (do_h1) {
                int pm1 = (p - 1) & WM;
                if (rt[pm1] == t2) {
                    int d1 = __builtin_popcountll(rc[p] ^ c1);
                    int16_t sc = (int16_t)((64 - d1) * 2 - (off >> 5));
                    int16_t wt = (int16_t)(d1 < 16 ? 28 : (d1 < 28 ? 16 : 8));
                    v341_topk_ins(ac, 2, rt[(p + 1) & WM], sc, wt);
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
                    v341_topk_ins(ac, 3, rt[(p + 1) & WM], (int16_t)((28 - d) * 8 - (off >> 6)), (int16_t)(28 - d));
                    if (ac->cnt[3] == V341_TOPK) {
                        int wd = 28 - (ac->sc[3][V341_TOPK - 1] >> 3);
                        if (wd < worst_d) worst_d = wd;
                    }
                }
            }
        }
    }
}

/* Pure-integer softmax over `K` Q6 logits `z[0..K-1]` -> Q8 probs `p_q8` and exact `sum_exp` */
static inline uint32_t v341_softmax_q8(
    const int32_t *z, int K, const uint16_t *exp_neg_q16,
    int32_t *out_zmax, int32_t *p_q8
) {
    int32_t zm = z[0];
    for (int k = 1; k < K; k++) if (z[k] > zm) zm = z[k];
    *out_zmax = zm;
    uint32_t w[V341_MAX_C > V341_MAX_M ? V341_MAX_C : V341_MAX_M];
    uint32_t S = 0u;
    for (int k = 0; k < K; k++) {
        int32_t d = zm - z[k];
        if (d > V341_EXP_MAX) d = V341_EXP_MAX;
        w[k] = (uint32_t)exp_neg_q16[d];
        S += w[k];
    }
    if (S == 0u) S = 1u;
    if (p_q8) {
        uint32_t half = S >> 1;
        for (int k = 0; k < K; k++) {
            p_q8[k] = (int32_t)(((w[k] << 8) + half) / S);
        }
    }
    return S;
}

/* -------------------------------------------------------------------------
 * 4. Model View & Pure-Integer Packed Inference Forward Step
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t V, C, M;          /* V = C * M */
    int32_t L, D, H;          /* L layers, D emb/res width, H recurrent width */
    int32_t w_mode, e_mode;   /* 2=ternary(5/B), 4=int4(2/B), 8=int8 */
    int32_t use_shift, use_ogate;
    int32_t in_rsh, wp_rsh, rsh_cls, rsh_tok;
    int32_t head_mask, attn_win, h2_win, h3_win, h3_scale, h3_smooth_q8;

    /* Packed inference weights (read directly in eval & decode -> 0 B unpack RAM!) */
    const uint8_t *E_pack;    /* [V, row_bytes(D, e_mode)] */
    const uint8_t *S_E;       /* [V] Q1 scale */
    const int32_t *bt_8;      /* [V] Q6 token bias */

    const int8_t  *Wcls_8;    /* [C, D] int8 cluster head */
    const int32_t *bc_8;      /* [C] Q6 cluster bias */

    const uint8_t *Wz_pack;   /* [L, H, row_bytes(D, w_mode)] */
    const uint8_t *S_Wz;      /* [L, H] */
    const uint8_t *Wh_pack;   /* [L, H, row_bytes(D, w_mode)] */
    const uint8_t *S_Wh;      /* [L, H] */
    const uint8_t *Wo_pack;   /* [L, H, row_bytes(D, w_mode)] */
    const uint8_t *S_Wo;      /* [L, H] */
    const uint8_t *Wp_pack;   /* [L, D, row_bytes(H, w_mode)] */
    const uint8_t *S_Wp;      /* [L, D] */

    const int32_t *bz_8;      /* [L, H] Q5 */
    const int32_t *bh_8;      /* [L, H] Q5 */
    const int32_t *bo_8;      /* [L, H] Q5 */
    const int8_t  *gam_in;    /* [L, D] Q6 */
    const int8_t  *gam_h;     /* [L, H] Q6 */
    const int8_t  *gam_out;   /* [D]    Q6 */

    const int32_t *wh_cls_8;  /* [5] Q4 */
    const int32_t *wh_tok_8;  /* [5] Q4 */

    /* Cluster map & lookup tables */
    const uint8_t  *tok_cls;      /* [V] */
    const uint8_t  *tok_loc;      /* [V] */
    const uint16_t *cls_toks;     /* [C, M] */
    const uint8_t  *cls_p_q8;     /* [C] */
    const uint8_t  *tok_p_q8;     /* [V] */
    const uint64_t *tok_c64;      /* [V] */
    const uint16_t *sig_q8;       /* [513] */
    const int8_t   *tanh_q7;      /* [513] */
    const uint16_t *exp_neg_q16;  /* [1025] */
} V341EvalView;

/* Int-RMSNorm from int32 residual/accum vector `src[n]` -> int8 `dst[n]` */
static inline uint32_t v341_rmsnorm_i32_to_i8(
    const int32_t *src, const int8_t *gm, int n, int8_t *dst
) {
    uint64_t ss = 0ULL;
    for (int i = 0; i < n; i++) {
        int32_t v = v28_clamp_i32(src[i], -4096, 4096);
        ss += (uint64_t)((int64_t)v * (int64_t)v);
    }
    uint32_t rms = v341_isqrt_u32((uint32_t)(ss / (uint32_t)n) + 4u);
    if (rms < 2u) rms = 2u;
    for (int i = 0; i < n; i++) {
        int32_t v = v28_clamp_i32(src[i], -4096, 4096);
        dst[i] = v341_clamp_i8((v * (int32_t)gm[i]) / (int32_t)rms);
    }
    return rms;
}

static inline uint32_t v341_rmsnorm_i8(
    const int8_t *src, const int8_t *gm, int n, int8_t *dst
) {
    uint64_t ss = 0ULL;
    for (int i = 0; i < n; i++) {
        int32_t v = (int32_t)src[i];
        ss += (uint64_t)(v * v);
    }
    uint32_t rms = v341_isqrt_u32((uint32_t)(ss / (uint32_t)n) + 4u);
    if (rms < 2u) rms = 2u;
    for (int i = 0; i < n; i++) {
        dst[i] = v341_clamp_i8(((int32_t)src[i] * (int32_t)gm[i]) / (int32_t)rms);
    }
    return rms;
}

/* Single-token packed forward step. Updates `h_st[L*H]` & `prev_in[L*D]`, writes `u_out[D]`. */
static inline void v341_backbone_step_eval(
    const V341EvalView *m, uint16_t tok, int8_t *h_st, int8_t *prev_in, int8_t *u_out
) {
    const int L = m->L, D = m->D, H = m->H;
    const int rb_D = v341_row_bytes(D, m->w_mode);
    const int rb_H = v341_row_bytes(H, m->w_mode);
    const int rb_E = v341_row_bytes(D, m->e_mode);
    const int half_D = D - (D >> 2); /* 75 pct current x_t, 25 pct lagged x_{t-1} */

    int8_t  x0[V341_MAX_D];
    int32_t res[V341_MAX_D];
    int32_t u_raw[V341_MAX_D];
    int8_t  in_l[V341_MAX_D];
    int8_t  x_mix[V341_MAX_D];
    int8_t  out_l[V341_MAX_H];
    int8_t  y_l[V341_MAX_H];

    v341_embed_unpack_row(m->E_pack + (size_t)tok * rb_E, m->S_E[tok], D, m->e_mode, x0);
    for (int j = 0; j < D; j++) { res[j] = (int32_t)x0[j]; u_raw[j] = 0; }

    for (int l = 0; l < L; l++) {
        if (l == 0) {
            memcpy(in_l, x0, (size_t)D);
        } else {
            v341_rmsnorm_i32_to_i8(res, m->gam_in + (size_t)l * D, D, in_l);
        }
        int8_t *pin = prev_in + (size_t)l * D;
        if (m->use_shift) {
            memcpy(x_mix, in_l, (size_t)half_D);
            memcpy(x_mix + half_D, pin + half_D, (size_t)(D - half_D));
            memcpy(pin, in_l, (size_t)D);
        } else {
            memcpy(x_mix, in_l, (size_t)D);
        }

        const uint8_t *wz = m->Wz_pack + (size_t)l * H * rb_D;
        const uint8_t *sz = m->S_Wz    + (size_t)l * H;
        const uint8_t *wh = m->Wh_pack + (size_t)l * H * rb_D;
        const uint8_t *sh = m->S_Wh    + (size_t)l * H;
        const uint8_t *wo = m->Wo_pack + (size_t)l * H * rb_D;
        const uint8_t *so = m->S_Wo    + (size_t)l * H;
        const uint8_t *wp = m->Wp_pack + (size_t)l * D * rb_H;
        const uint8_t *sp = m->S_Wp    + (size_t)l * D;
        const int32_t *bz = m->bz_8    + (size_t)l * H;
        const int32_t *bh = m->bh_8    + (size_t)l * H;
        const int32_t *bo = m->bo_8    + (size_t)l * H;
        int8_t *hl = h_st + (size_t)l * H;

        for (int i = 0; i < H; i++) {
            int32_t dz_dot = v341_dot_packed_equiv(wz + (size_t)i * rb_D, sz[i], x_mix, D, m->w_mode);
            int32_t dh_dot = v341_dot_packed_equiv(wh + (size_t)i * rb_D, sh[i], x_mix, D, m->w_mode);
            int32_t ki = bz[i] + v341_shr_round(dz_dot, m->in_rsh);
            int32_t ui = bh[i] + v341_shr_round(dh_dot, m->in_rsh);
            int32_t zi = (int32_t)m->sig_q8[v28_clamp_i32(ki, -V341_LUT_HALF, V341_LUT_HALF) + V341_LUT_HALF];
            int32_t vi = (int32_t)m->tanh_q7[v28_clamp_i32(ui, -V341_LUT_HALF, V341_LUT_HALF) + V341_LUT_HALF];
            int8_t hn = v341_clamp_i8(v341_shr8_round((256 - zi) * (int32_t)hl[i] + zi * vi));
            hl[i] = hn;
            if (m->use_ogate) {
                int32_t do_dot = v341_dot_packed_equiv(wo + (size_t)i * rb_D, so[i], x_mix, D, m->w_mode);
                int32_t oi = bo[i] + v341_shr_round(do_dot, m->in_rsh);
                int32_t gi = (int32_t)m->sig_q8[v28_clamp_i32(oi, -V341_LUT_HALF, V341_LUT_HALF) + V341_LUT_HALF];
                out_l[i] = v341_clamp_i8(v341_shr8_round((int32_t)hn * gi));
            } else {
                out_l[i] = hn;
            }
        }
        v341_rmsnorm_i8(out_l, m->gam_h + (size_t)l * H, H, y_l);

        for (int i = 0; i < D; i++) {
            int32_t dp = v341_dot_packed_equiv(wp + (size_t)i * rb_H, sp[i], y_l, H, m->w_mode);
            int32_t pr = v341_shr_round(dp, m->wp_rsh);
            res[i]   += pr;
            u_raw[i] += pr;
        }
    }
    v341_rmsnorm_i32_to_i8(u_raw, m->gam_out, D, u_out);
}

/* Score all `C` clusters (Q6) using `u[D]` + optional H0-H3 induction/cache */
static inline void v341_score_clusters_eval(
    const V341EvalView *m, const int8_t *u,
    const V341AttnCtx *actx, const V341AttnCands *ac, int eff_hm,
    int32_t *z_c
) {
    const int C = m->C, D = m->D;
    for (int c = 0; c < C; c++) {
        z_c[c] = m->bc_8[c] + v341_shr_round(v341_dot_i8(m->Wcls_8 + (size_t)c * D, u, D), m->rsh_cls);
    }
    if (eff_hm & 7) {
        static const uint8_t HBIT[4] = {1u, 1u, 2u, 4u};
        for (int h = 0; h < 4; h++) {
            if (!((uint8_t)eff_hm & HBIT[h]) || ac->cnt[h] == 0) continue;
            int32_t wh = m->wh_cls_8[h];
            if (wh == 0) continue;
            int32_t cw[V341_MAX_C];
            uint8_t touched[V341_TOPK];
            int nt = 0;
            for (int k = 0; k < (int)ac->cnt[h]; k++) {
                uint8_t cc = m->tok_cls[ac->tok[h][k]];
                int seen = 0;
                for (int t = 0; t < nt; t++) if (touched[t] == cc) { seen = 1; break; }
                if (!seen) { touched[nt++] = cc; cw[cc] = 0; }
                cw[cc] += (int32_t)ac->wt[h][k];
            }
            for (int t = 0; t < nt; t++) {
                uint8_t cc = touched[t];
                int32_t hv = v28_clamp_i32(v341_ln_q4((uint32_t)(cw[cc] + 16)) - 44, 0, 64);
                z_c[cc] += v28_shr_trunc(hv * wh, 4);
            }
        }
    }
    if ((eff_hm & 8) && m->wh_cls_8[4] != 0) {
        int32_t wh = m->wh_cls_8[4];
        uint32_t sc = (uint32_t)m->h3_scale;
        uint32_t sm = (uint32_t)m->h3_smooth_q8;
        for (int c = 0; c < C; c++) {
            uint32_t cnt = actx->cls_cnt[c];
            if (cnt == 0u) continue;
            uint32_t a = ((uint32_t)m->cls_p_q8[c] * sm) >> 8;
            if (a < 1u) a = 1u;
            int32_t hv = v28_clamp_i32(v341_ln_q4(cnt * sc + a) - v341_ln_q4(a), 0, 64);
            z_c[c] += v28_shr_trunc(hv * wh, 4);
        }
    }
    for (int c = 0; c < C; c++) z_c[c] = v28_clamp_i32(z_c[c], -V341_LOGIT_CAP, V341_LOGIT_CAP);
}

/* Score all `M` tokens in cluster `c` (Q6) using native packed `E_pack` + optional H0-H3 */
static inline void v341_score_cluster_toks_eval(
    const V341EvalView *m, const int8_t *u, int c,
    const V341AttnCtx *actx, const V341AttnCands *ac, int eff_hm,
    int32_t *z_t
) {
    const int M = m->M, D = m->D;
    const int rb_E = v341_row_bytes(D, m->e_mode);
    const uint16_t *ctoks = m->cls_toks + (size_t)c * M;
    for (int j = 0; j < M; j++) {
        uint16_t tok = ctoks[j];
        int32_t dp = v341_dot_packed_equiv(m->E_pack + (size_t)tok * rb_E, m->S_E[tok], u, D, m->e_mode);
        z_t[j] = m->bt_8[tok] + v341_shr_round(dp, m->rsh_tok);
    }
    if (eff_hm & 7) {
        static const uint8_t HBIT[4] = {1u, 1u, 2u, 4u};
        for (int h = 0; h < 4; h++) {
            if (!((uint8_t)eff_hm & HBIT[h]) || ac->cnt[h] == 0) continue;
            int32_t wh = m->wh_tok_8[h];
            if (wh == 0) continue;
            for (int k = 0; k < (int)ac->cnt[h]; k++) {
                uint16_t tok = ac->tok[h][k];
                if ((int)m->tok_cls[tok] != c) continue;
                int loc = (int)m->tok_loc[tok];
                int32_t hv = v28_clamp_i32(v341_ln_q4((uint32_t)(ac->wt[h][k] + 16)) - 44, 0, 64);
                z_t[loc] += v28_shr_trunc(hv * wh, 4);
            }
        }
    }
    if ((eff_hm & 8) && m->wh_tok_8[4] != 0) {
        int32_t wh = m->wh_tok_8[4];
        uint32_t sc = (uint32_t)m->h3_scale;
        uint32_t sm = (uint32_t)m->h3_smooth_q8;
        for (int j = 0; j < M; j++) {
            uint16_t tok = ctoks[j];
            uint32_t cnt = actx->tok_cnt[tok];
            if (cnt == 0u) continue;
            uint32_t a = ((uint32_t)m->tok_p_q8[tok] * sm) >> 8;
            if (a < 1u) a = 1u;
            int32_t hv = v28_clamp_i32(v341_ln_q4(cnt * sc + a) - v341_ln_q4(a), 0, 64);
            z_t[j] += v28_shr_trunc(hv * wh, 4);
        }
    }
    for (int j = 0; j < M; j++) z_t[j] = v28_clamp_i32(z_t[j], -V341_LOGIT_CAP, V341_LOGIT_CAP);
}

static inline uint16_t v341_greedy_cluster_decode(
    const V341EvalView *m, const int8_t *u,
    const V341AttnCtx *actx, const V341AttnCands *ac, int eff_hm,
    const int32_t *z_c_pre
) {
    int32_t z_c_buf[V341_MAX_C];
    const int32_t *z_c = z_c_pre;
    if (!z_c) {
        v341_score_clusters_eval(m, u, actx, ac, eff_hm, z_c_buf);
        z_c = z_c_buf;
    }
    int best_c = 0;
    for (int c = 1; c < m->C; c++) if (z_c[c] > z_c[best_c]) best_c = c;
    int32_t z_t[V341_MAX_M];
    v341_score_cluster_toks_eval(m, u, best_c, actx, ac, eff_hm, z_t);
    int best_m = 0;
    for (int j = 1; j < m->M; j++) if (z_t[j] > z_t[best_m]) best_m = j;
    return m->cls_toks[(size_t)best_c * m->M + best_m];
}

/* -------------------------------------------------------------------------
 * 5. Deterministic OpenMP Chunk-Parallel Forward-Only RTRL Trainer
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t *A_E, *A_bt;
    int32_t *A_Wcls, *A_bc;
    int32_t *A_Wz, *A_Wh, *A_Wo, *A_Wp;
    int32_t *A_bz, *A_bh, *A_bo;
    int32_t *A_gin, *A_gh, *A_gout;
    int32_t A_wh_cls[V341_N_HEADS];
    int32_t A_wh_tok[V341_N_HEADS];
    uint8_t *d_E;
    int16_t *e_wz, *e_wh; /* [L, H, D] */
    int32_t *e_bz, *e_bh; /* [L, H] */
    V341AttnCtx actx;
} V341Worker;

typedef struct {
    /* Unpacked quantized mirrors (bit-exact with packed weights!) */
    const int8_t  *E_q;    /* [V, D] */
    const uint8_t *S_E;    /* [V] */
    const int32_t *bt_8;   /* [V] */
    const int8_t  *Wcls_8; /* [C, D] */
    const int32_t *bc_8;   /* [C] */
    const int8_t  *Wz_q;   /* [L, H, D] */
    const uint8_t *S_Wz;   /* [L, H] */
    const int8_t  *Wh_q;   /* [L, H, D] */
    const uint8_t *S_Wh;   /* [L, H] */
    const int8_t  *Wo_q;   /* [L, H, D] */
    const uint8_t *S_Wo;   /* [L, H] */
    const int8_t  *Wp_q;   /* [L, D, H] */
    const uint8_t *S_Wp;   /* [L, D] */
    const int32_t *bz_8;
    const int32_t *bh_8;
    const int32_t *bo_8;
    const int8_t  *gam_in;
    const int8_t  *gam_h;
    const int8_t  *gam_out;
    const int32_t *wh_cls_8;
    const int32_t *wh_tok_8;
} V341TrainWeights;

static void v341_worker_alloc(V341Worker *wk, const V341EvalView *m) {
    memset(wk, 0, sizeof(*wk));
    size_t LD  = (size_t)m->L * m->D;
    size_t LH  = (size_t)m->L * m->H;
    size_t LHD = LH * m->D;
    wk->A_E    = (int32_t *)calloc((size_t)m->V * m->D, sizeof(int32_t));
    wk->A_bt   = (int32_t *)calloc((size_t)m->V, sizeof(int32_t));
    wk->A_Wcls = (int32_t *)calloc((size_t)m->C * m->D, sizeof(int32_t));
    wk->A_bc   = (int32_t *)calloc((size_t)m->C, sizeof(int32_t));
    wk->A_Wz   = (int32_t *)calloc(LHD, sizeof(int32_t));
    wk->A_Wh   = (int32_t *)calloc(LHD, sizeof(int32_t));
    wk->A_Wo   = (int32_t *)calloc(LHD, sizeof(int32_t));
    wk->A_Wp   = (int32_t *)calloc(LHD, sizeof(int32_t));
    wk->A_bz   = (int32_t *)calloc(LH, sizeof(int32_t));
    wk->A_bh   = (int32_t *)calloc(LH, sizeof(int32_t));
    wk->A_bo   = (int32_t *)calloc(LH, sizeof(int32_t));
    wk->A_gin  = (int32_t *)calloc(LD, sizeof(int32_t));
    wk->A_gh   = (int32_t *)calloc(LH, sizeof(int32_t));
    wk->A_gout = (int32_t *)calloc((size_t)m->D, sizeof(int32_t));
    wk->d_E    = (uint8_t *)calloc((size_t)m->V, 1);
    wk->e_wz   = (int16_t *)calloc(LHD, sizeof(int16_t));
    wk->e_wh   = (int16_t *)calloc(LHD, sizeof(int16_t));
    wk->e_bz   = (int32_t *)calloc(LH, sizeof(int32_t));
    wk->e_bh   = (int32_t *)calloc(LH, sizeof(int32_t));
}

static void v341_worker_free(V341Worker *wk) {
    free(wk->A_E); free(wk->A_bt); free(wk->A_Wcls); free(wk->A_bc);
    free(wk->A_Wz); free(wk->A_Wh); free(wk->A_Wo); free(wk->A_Wp);
    free(wk->A_bz); free(wk->A_bh); free(wk->A_bo);
    free(wk->A_gin); free(wk->A_gh); free(wk->A_gout);
    free(wk->d_E);
    free(wk->e_wz); free(wk->e_wh); free(wk->e_bz); free(wk->e_bh);
}

static void v341_worker_zero_accum(V341Worker *wk, const V341EvalView *m) {
    size_t LD  = (size_t)m->L * m->D;
    size_t LH  = (size_t)m->L * m->H;
    size_t LHD = LH * m->D;
    for (int v = 0; v < m->V; v++) {
        if (wk->d_E[v]) {
            memset(wk->A_E + (size_t)v * m->D, 0, (size_t)m->D * sizeof(int32_t));
            wk->A_bt[v] = 0;
            wk->d_E[v] = 0;
        }
    }
    memset(wk->A_Wcls, 0, (size_t)m->C * m->D * sizeof(int32_t));
    memset(wk->A_bc,   0, (size_t)m->C * sizeof(int32_t));
    memset(wk->A_Wz,   0, LHD * sizeof(int32_t));
    memset(wk->A_Wh,   0, LHD * sizeof(int32_t));
    memset(wk->A_Wo,   0, LHD * sizeof(int32_t));
    memset(wk->A_Wp,   0, LHD * sizeof(int32_t));
    memset(wk->A_bz,   0, LH * sizeof(int32_t));
    memset(wk->A_bh,   0, LH * sizeof(int32_t));
    memset(wk->A_bo,   0, LH * sizeof(int32_t));
    memset(wk->A_gin,  0, LD * sizeof(int32_t));
    memset(wk->A_gh,   0, LH * sizeof(int32_t));
    memset(wk->A_gout, 0, (size_t)m->D * sizeof(int32_t));
    memset(wk->A_wh_cls, 0, sizeof(wk->A_wh_cls));
    memset(wk->A_wh_tok, 0, sizeof(wk->A_wh_tok));
}

static inline void v341_embed_from_q(
    const int8_t *eq, uint8_t sq1, int D, int e_mode, int8_t *dst
) {
    if (e_mode == 8) {
        memcpy(dst, eq, (size_t)D);
        return;
    }
    int32_t sc = (int32_t)sq1;
    for (int j = 0; j < D; j++) dst[j] = v341_clamp_i8(((int32_t)eq[j] * sc) / 14);
}

static void v341_run_chunk(
    const V341EvalView *m, const V341TrainWeights *tw, V341Worker *wk,
    const uint16_t *ids, const uint8_t *rst, int32_t N,
    int32_t start, int32_t end, int32_t overlap, int use_rtrl, int update_backbone
) {
    const int L = m->L, D = m->D, H = m->H, C = m->C, M = m->M;
    const int half_D = D - (D >> 2); /* 75 pct current x_t, 25 pct lagged x_{t-1} */
    const int use_h3 = (m->head_mask & 8) != 0 && m->h3_win > 0;
    const int div_w = (m->w_mode == 4) ? 14 : ((m->w_mode == 2) ? 2 : 1);
    const size_t LD  = (size_t)L * D;
    const size_t LH  = (size_t)L * H;
    const size_t LHD = LH * D;

    int8_t  h_st[V341_MAX_L * V341_MAX_H];
    int8_t  h_prev[V341_MAX_L * V341_MAX_H];
    int8_t  prev_in[V341_MAX_L * V341_MAX_D];
    int8_t  xmix_buf[V341_MAX_L * V341_MAX_D];
    int32_t z_buf[V341_MAX_L * V341_MAX_H];
    int8_t  v_buf[V341_MAX_L * V341_MAX_H];
    int32_t g_buf[V341_MAX_L * V341_MAX_H];
    int8_t  out_buf[V341_MAX_L * V341_MAX_H];
    int8_t  y_buf[V341_MAX_L * V341_MAX_H];
    uint32_t rms_h[V341_MAX_L];

    int8_t  x0[V341_MAX_D];
    int8_t  in_l[V341_MAX_D];
    int32_t res[V341_MAX_D];
    int32_t u_raw[V341_MAX_D];
    int8_t  u_vec[V341_MAX_D];
    int32_t d_u[V341_MAX_D];
    int32_t d_r[V341_MAX_D];
    int32_t d_hat_d[V341_MAX_D];
    int32_t d_yl[V341_MAX_H];
    int32_t d_hat_h[V341_MAX_H];
    int32_t d_out[V341_MAX_H];
    int32_t d_x0[V341_MAX_D];

    memset(h_st, 0, LH);
    memset(prev_in, 0, LD);
    if (update_backbone && use_rtrl) {
        memset(wk->e_wz, 0, LHD * sizeof(int16_t));
        memset(wk->e_wh, 0, LHD * sizeof(int16_t));
        memset(wk->e_bz, 0, LH * sizeof(int32_t));
        memset(wk->e_bh, 0, LH * sizeof(int32_t));
    }
    v341_attn_reset(&wk->actx, C, m->V, use_h3);

    int32_t warm0 = start - overlap;
    if (warm0 < 0) warm0 = 0;
    for (int32_t p = start; p > warm0; p--) {
        if (rst && rst[p]) { warm0 = p; break; }
    }

    int has_prev = 0;
    uint16_t prev_tok = 0;

    /* Warmup causal context (H0-H3 ring + minGRU state + token-shift prev_in) */
    for (int32_t p = warm0; p < start; p++) {
        uint16_t tok = ids[p];
        v341_embed_from_q(tw->E_q + (size_t)tok * D, tw->S_E[tok], D, m->e_mode, x0);
        for (int j = 0; j < D; j++) res[j] = (int32_t)x0[j];
        for (int l = 0; l < L; l++) {
            if (l == 0) memcpy(in_l, x0, (size_t)D);
            else v341_rmsnorm_i32_to_i8(res, tw->gam_in + (size_t)l * D, D, in_l);
            int8_t *pin = prev_in + (size_t)l * D;
            int8_t *xm  = xmix_buf + (size_t)l * D;
            if (m->use_shift) {
                memcpy(xm, in_l, (size_t)half_D);
                memcpy(xm + half_D, pin + half_D, (size_t)(D - half_D));
                memcpy(pin, in_l, (size_t)D);
            } else {
                memcpy(xm, in_l, (size_t)D);
            }
            const int8_t  *wz = tw->Wz_q + (size_t)l * H * D;
            const uint8_t *sz = tw->S_Wz + (size_t)l * H;
            const int8_t  *wh = tw->Wh_q + (size_t)l * H * D;
            const uint8_t *sh = tw->S_Wh + (size_t)l * H;
            const int8_t  *wo = tw->Wo_q + (size_t)l * H * D;
            const uint8_t *so = tw->S_Wo + (size_t)l * H;
            const int8_t  *wp = tw->Wp_q + (size_t)l * D * H;
            const uint8_t *sp = tw->S_Wp + (size_t)l * D;
            const int32_t *bz = tw->bz_8 + (size_t)l * H;
            const int32_t *bh = tw->bh_8 + (size_t)l * H;
            const int32_t *bo = tw->bo_8 + (size_t)l * H;
            int8_t *hl = h_st + (size_t)l * H;
            int8_t *ol = out_buf + (size_t)l * H;
            int8_t *yl = y_buf + (size_t)l * H;
            for (int i = 0; i < H; i++) {
                int32_t ki = bz[i] + v341_shr_round(v341_dot_quant_equiv(wz + (size_t)i * D, sz[i], xm, D, m->w_mode), m->in_rsh);
                int32_t ui = bh[i] + v341_shr_round(v341_dot_quant_equiv(wh + (size_t)i * D, sh[i], xm, D, m->w_mode), m->in_rsh);
                int32_t zi = (int32_t)m->sig_q8[v28_clamp_i32(ki, -V341_LUT_HALF, V341_LUT_HALF) + V341_LUT_HALF];
                int32_t vi = (int32_t)m->tanh_q7[v28_clamp_i32(ui, -V341_LUT_HALF, V341_LUT_HALF) + V341_LUT_HALF];
                int8_t hn = v341_clamp_i8(v341_shr8_round((256 - zi) * (int32_t)hl[i] + zi * vi));
                hl[i] = hn;
                if (m->use_ogate) {
                    int32_t oi = bo[i] + v341_shr_round(v341_dot_quant_equiv(wo + (size_t)i * D, so[i], xm, D, m->w_mode), m->in_rsh);
                    int32_t gi = (int32_t)m->sig_q8[v28_clamp_i32(oi, -V341_LUT_HALF, V341_LUT_HALF) + V341_LUT_HALF];
                    ol[i] = v341_clamp_i8(v341_shr8_round((int32_t)hn * gi));
                } else {
                    ol[i] = hn;
                }
            }
            v341_rmsnorm_i8(ol, tw->gam_h + (size_t)l * H, H, yl);
            for (int i = 0; i < D; i++) {
                res[i] += v341_shr_round(v341_dot_quant_equiv(wp + (size_t)i * H, sp[i], yl, H, m->w_mode), m->wp_rsh);
            }
        }
        if (m->head_mask != 0) {
            v341_attn_push(&wk->actx, tok, m->tok_c64[tok], m->head_mask, m->h3_win, m->tok_cls);
        }
        prev_tok = tok;
        has_prev = 1;
    }

    int32_t lim = (end < N - 1) ? end : (N - 1);
    for (int32_t p = start; p < lim; p++) {
        if (rst && p > warm0 && rst[p]) {
            memset(h_st, 0, LH);
            memset(prev_in, 0, LD);
            if (update_backbone && use_rtrl) {
                memset(wk->e_wz, 0, LHD * sizeof(int16_t));
                memset(wk->e_wh, 0, LHD * sizeof(int16_t));
                memset(wk->e_bz, 0, LH * sizeof(int32_t));
                memset(wk->e_bh, 0, LH * sizeof(int32_t));
            }
            v341_attn_reset(&wk->actx, C, m->V, use_h3);
            has_prev = 0;
        }
        uint16_t x_tok = ids[p];
        uint16_t y_tok = ids[p + 1];

        /* 1. Forward pass through L residual gated minGRU blocks */
        v341_embed_from_q(tw->E_q + (size_t)x_tok * D, tw->S_E[x_tok], D, m->e_mode, x0);
        for (int j = 0; j < D; j++) { res[j] = (int32_t)x0[j]; u_raw[j] = 0; }

        for (int l = 0; l < L; l++) {
            if (l == 0) memcpy(in_l, x0, (size_t)D);
            else v341_rmsnorm_i32_to_i8(res, tw->gam_in + (size_t)l * D, D, in_l);
            int8_t *pin = prev_in + (size_t)l * D;
            int8_t *xm  = xmix_buf + (size_t)l * D;
            if (m->use_shift) {
                memcpy(xm, in_l, (size_t)half_D);
                memcpy(xm + half_D, pin + half_D, (size_t)(D - half_D));
                memcpy(pin, in_l, (size_t)D);
            } else {
                memcpy(xm, in_l, (size_t)D);
            }

            const int8_t  *wz = tw->Wz_q + (size_t)l * H * D;
            const uint8_t *sz = tw->S_Wz + (size_t)l * H;
            const int8_t  *wh = tw->Wh_q + (size_t)l * H * D;
            const uint8_t *sh = tw->S_Wh + (size_t)l * H;
            const int8_t  *wo = tw->Wo_q + (size_t)l * H * D;
            const uint8_t *so = tw->S_Wo + (size_t)l * H;
            const int8_t  *wp = tw->Wp_q + (size_t)l * D * H;
            const uint8_t *sp = tw->S_Wp + (size_t)l * D;
            const int32_t *bz = tw->bz_8 + (size_t)l * H;
            const int32_t *bh = tw->bh_8 + (size_t)l * H;
            const int32_t *bo = tw->bo_8 + (size_t)l * H;

            int8_t  *hl = h_st + (size_t)l * H;
            int8_t  *hp = h_prev + (size_t)l * H;
            int32_t *zl = z_buf + (size_t)l * H;
            int8_t  *vl = v_buf + (size_t)l * H;
            int32_t *gl = g_buf + (size_t)l * H;
            int8_t  *ol = out_buf + (size_t)l * H;
            int8_t  *yl = y_buf + (size_t)l * H;

            for (int i = 0; i < H; i++) {
                hp[i] = hl[i];
                int32_t ki = bz[i] + v341_shr_round(v341_dot_quant_equiv(wz + (size_t)i * D, sz[i], xm, D, m->w_mode), m->in_rsh);
                int32_t ui = bh[i] + v341_shr_round(v341_dot_quant_equiv(wh + (size_t)i * D, sh[i], xm, D, m->w_mode), m->in_rsh);
                int32_t zi = (int32_t)m->sig_q8[v28_clamp_i32(ki, -V341_LUT_HALF, V341_LUT_HALF) + V341_LUT_HALF];
                int8_t  vi = m->tanh_q7[v28_clamp_i32(ui, -V341_LUT_HALF, V341_LUT_HALF) + V341_LUT_HALF];
                zl[i] = zi;
                vl[i] = vi;
                int8_t hn = v341_clamp_i8(v341_shr8_round((256 - zi) * (int32_t)hp[i] + zi * (int32_t)vi));
                hl[i] = hn;
                if (m->use_ogate) {
                    int32_t oi = bo[i] + v341_shr_round(v341_dot_quant_equiv(wo + (size_t)i * D, so[i], xm, D, m->w_mode), m->in_rsh);
                    int32_t gi = (int32_t)m->sig_q8[v28_clamp_i32(oi, -V341_LUT_HALF, V341_LUT_HALF) + V341_LUT_HALF];
                    gl[i] = gi;
                    ol[i] = v341_clamp_i8(v341_shr8_round((int32_t)hn * gi));
                } else {
                    gl[i] = 256;
                    ol[i] = hn;
                }
            }
            rms_h[l] = v341_rmsnorm_i8(ol, tw->gam_h + (size_t)l * H, H, yl);
            for (int i = 0; i < D; i++) {
                int32_t pr = v341_shr_round(v341_dot_quant_equiv(wp + (size_t)i * H, sp[i], yl, H, m->w_mode), m->wp_rsh);
                res[i]   += pr;
                u_raw[i] += pr;
            }
        }
        uint32_t rms_out = v341_rmsnorm_i32_to_i8(u_raw, tw->gam_out, D, u_vec);

        /* 2. Push x_tok into H0-H3 induction/cache & extract candidates */
        V341AttnCands ac;
        ac.cnt[0] = ac.cnt[1] = ac.cnt[2] = ac.cnt[3] = 0;
        if (m->head_mask != 0) {
            v341_attn_push(&wk->actx, x_tok, m->tok_c64[x_tok], m->head_mask, m->h3_win, m->tok_cls);
            v341_attn_extract(&wk->actx, m->attn_win, m->h2_win, m->head_mask, &ac);
        }

        /* 3. Two-level semantic cluster softmax (Cluster + Tied Within-Cluster) */
        int c_tgt = (int)m->tok_cls[y_tok];
        int m_tgt = (int)m->tok_loc[y_tok];
        int32_t z_c[V341_MAX_C], p_c[V341_MAX_C];
        int32_t z_t[V341_MAX_M], p_t[V341_MAX_M];
        int32_t hv_c_h3[V341_MAX_C];
        int32_t hv_t_h3[V341_MAX_M];

        /* 3a. Cluster logits + head votes */
        for (int c = 0; c < C; c++) {
            z_c[c] = tw->bc_8[c] + v341_shr_round(v341_dot_i8(tw->Wcls_8 + (size_t)c * D, u_vec, D), m->rsh_cls);
        }
        uint8_t c_touch[4][V341_TOPK];
        int32_t c_hv[4][V341_TOPK];
        int c_nt[4] = {0, 0, 0, 0};
        if (m->head_mask & 7) {
            static const uint8_t HBIT[4] = {1u, 1u, 2u, 4u};
            for (int h = 0; h < 4; h++) {
                if (!((uint8_t)m->head_mask & HBIT[h]) || ac.cnt[h] == 0) continue;
                int32_t cw[V341_MAX_C];
                int nt = 0;
                for (int k = 0; k < (int)ac.cnt[h]; k++) {
                    uint8_t cc = m->tok_cls[ac.tok[h][k]];
                    int seen = 0;
                    for (int t = 0; t < nt; t++) if (c_touch[h][t] == cc) { seen = 1; break; }
                    if (!seen) { c_touch[h][nt++] = cc; cw[cc] = 0; }
                    cw[cc] += (int32_t)ac.wt[h][k];
                }
                c_nt[h] = nt;
                int32_t wh = tw->wh_cls_8[h];
                for (int t = 0; t < nt; t++) {
                    uint8_t cc = c_touch[h][t];
                    int32_t hv = v28_clamp_i32(v341_ln_q4((uint32_t)(cw[cc] + 16)) - 44, 0, 64);
                    c_hv[h][t] = hv;
                    if (wh != 0) z_c[cc] += v28_shr_trunc(hv * wh, 4);
                }
            }
        }
        if (m->head_mask & 8) {
            int32_t wh = tw->wh_cls_8[4];
            uint32_t sc = (uint32_t)m->h3_scale;
            uint32_t sm = (uint32_t)m->h3_smooth_q8;
            for (int c = 0; c < C; c++) {
                uint32_t cnt = wk->actx.cls_cnt[c];
                if (cnt == 0u) { hv_c_h3[c] = 0; continue; }
                uint32_t a = ((uint32_t)m->cls_p_q8[c] * sm) >> 8;
                if (a < 1u) a = 1u;
                int32_t hv = v28_clamp_i32(v341_ln_q4(cnt * sc + a) - v341_ln_q4(a), 0, 64);
                hv_c_h3[c] = hv;
                if (wh != 0) z_c[c] += v28_shr_trunc(hv * wh, 4);
            }
        }
        for (int c = 0; c < C; c++) z_c[c] = v28_clamp_i32(z_c[c], -V341_LOGIT_CAP, V341_LOGIT_CAP);
        int32_t zc_max;
        v341_softmax_q8(z_c, C, m->exp_neg_q16, &zc_max, p_c);

        /* 3b. Within-cluster tied token logits + head votes */
        const uint16_t *ctoks = m->cls_toks + (size_t)c_tgt * M;
        for (int j = 0; j < M; j++) {
            uint16_t tok = ctoks[j];
            int32_t dp = v341_dot_quant_equiv(tw->E_q + (size_t)tok * D, tw->S_E[tok], u_vec, D, m->e_mode);
            z_t[j] = tw->bt_8[tok] + v341_shr_round(dp, m->rsh_tok);
        }
        if (m->head_mask & 7) {
            static const uint8_t HBIT[4] = {1u, 1u, 2u, 4u};
            for (int h = 0; h < 4; h++) {
                if (!((uint8_t)m->head_mask & HBIT[h]) || ac.cnt[h] == 0) continue;
                int32_t wh = tw->wh_tok_8[h];
                if (wh == 0) continue;
                for (int k = 0; k < (int)ac.cnt[h]; k++) {
                    uint16_t tok = ac.tok[h][k];
                    if ((int)m->tok_cls[tok] != c_tgt) continue;
                    int loc = (int)m->tok_loc[tok];
                    int32_t hv = v28_clamp_i32(v341_ln_q4((uint32_t)(ac.wt[h][k] + 16)) - 44, 0, 64);
                    z_t[loc] += v28_shr_trunc(hv * wh, 4);
                }
            }
        }
        if (m->head_mask & 8) {
            int32_t wh = tw->wh_tok_8[4];
            uint32_t sc = (uint32_t)m->h3_scale;
            uint32_t sm = (uint32_t)m->h3_smooth_q8;
            for (int j = 0; j < M; j++) {
                uint16_t tok = ctoks[j];
                uint32_t cnt = wk->actx.tok_cnt[tok];
                if (cnt == 0u) { hv_t_h3[j] = 0; continue; }
                uint32_t a = ((uint32_t)m->tok_p_q8[tok] * sm) >> 8;
                if (a < 1u) a = 1u;
                int32_t hv = v28_clamp_i32(v341_ln_q4(cnt * sc + a) - v341_ln_q4(a), 0, 64);
                hv_t_h3[j] = hv;
                if (wh != 0) z_t[j] += v28_shr_trunc(hv * wh, 4);
            }
        }
        for (int j = 0; j < M; j++) z_t[j] = v28_clamp_i32(z_t[j], -V341_LOGIT_CAP, V341_LOGIT_CAP);
        int32_t zt_max;
        v341_softmax_q8(z_t, M, m->exp_neg_q16, &zt_max, p_t);

        /* 3c. Accumulate head, cluster, tied-embedding gradients + d_u */
        memset(d_u, 0, (size_t)D * sizeof(int32_t));
        int32_t err_c[V341_MAX_C];
        for (int c = 0; c < C; c++) {
            int32_t ec = ((c == c_tgt) ? 256 : 0) - p_c[c];
            err_c[c] = ec;
            if (ec == 0) continue;
            wk->A_bc[c] += ec;
            v341_outer_add_shr(wk->A_Wcls + (size_t)c * D, u_vec, D, ec, 4);
            if (update_backbone) {
                v341_outer_add_shr(d_u, tw->Wcls_8 + (size_t)c * D, D, ec, 6);
            }
        }
        if (m->head_mask & 7) {
            static const uint8_t HBIT[4] = {1u, 1u, 2u, 4u};
            for (int h = 0; h < 4; h++) {
                if (!((uint8_t)m->head_mask & HBIT[h])) continue;
                for (int t = 0; t < c_nt[h]; t++) {
                    wk->A_wh_cls[h] += v28_shr_trunc(err_c[c_touch[h][t]] * c_hv[h][t], 4);
                }
            }
        }
        if (m->head_mask & 8) {
            for (int c = 0; c < C; c++) {
                if (hv_c_h3[c]) wk->A_wh_cls[4] += v28_shr_trunc(err_c[c] * hv_c_h3[c], 4);
            }
        }

        int32_t err_t[V341_MAX_M];
        const int div_e = (m->e_mode == 4) ? 14 : 1;
        const int dsh_tok = m->rsh_tok - m->rsh_cls;
        for (int j = 0; j < M; j++) {
            int32_t et = ((j == m_tgt) ? 256 : 0) - p_t[j];
            err_t[j] = et;
            if (et == 0) continue;
            uint16_t tok = ctoks[j];
            wk->d_E[tok] = 1;
            wk->A_bt[tok] += et;
            v341_outer_add_shr(wk->A_E + (size_t)tok * D, u_vec, D, et, 4);
            if (update_backbone) {
                int32_t g_m = (div_e == 1) ? et : ((et * (int32_t)tw->S_E[tok]) / div_e);
                if (dsh_tok > 0) g_m = v28_shr_trunc(g_m, dsh_tok);
                else if (dsh_tok < 0) g_m <<= (-dsh_tok);
                v341_outer_add_shr(d_u, tw->E_q + (size_t)tok * D, D, g_m, 6);
            }
        }
        if (m->head_mask & 7) {
            static const uint8_t HBIT[4] = {1u, 1u, 2u, 4u};
            for (int h = 0; h < 4; h++) {
                if (!((uint8_t)m->head_mask & HBIT[h]) || ac.cnt[h] == 0) continue;
                for (int k = 0; k < (int)ac.cnt[h]; k++) {
                    uint16_t tok = ac.tok[h][k];
                    if ((int)m->tok_cls[tok] != c_tgt) continue;
                    int loc = (int)m->tok_loc[tok];
                    int32_t hv = v28_clamp_i32(v341_ln_q4((uint32_t)(ac.wt[h][k] + 16)) - 44, 0, 64);
                    wk->A_wh_tok[h] += v28_shr_trunc(err_t[loc] * hv, 4);
                }
            }
        }
        if (m->head_mask & 8) {
            for (int j = 0; j < M; j++) {
                if (hv_t_h3[j]) wk->A_wh_tok[4] += v28_shr_trunc(err_t[j] * hv_t_h3[j], 4);
            }
        }

        if (!update_backbone) { prev_tok = x_tok; has_prev = 1; continue; }

        /* 4. Instantaneous Int-RMSNorm backward on `u_vec = IntRMSNorm(u_raw, gam_out)` -> `d_r[D]` */
        int32_t rmo = (int32_t)rms_out;
        int64_t denom_o = (int64_t)D * (int64_t)rmo * (int64_t)rmo;
        int64_t dot_do = 0;
        for (int i = 0; i < D; i++) {
            int32_t dui = v28_clamp_i32(d_u[i], -2048, 2048);
            int32_t ur  = v28_clamp_i32(u_raw[i], -4096, 4096);
            int32_t dhi = v28_shr_trunc(dui * (int32_t)tw->gam_out[i], 6);
            d_hat_d[i] = dhi;
            dot_do += (int64_t)dhi * (int64_t)ur;
            wk->A_gout[i] += (dui * ur) / rmo;
        }
        for (int i = 0; i < D; i++) {
            int32_t ur = v28_clamp_i32(u_raw[i], -4096, 4096);
            int64_t num = ((int64_t)d_hat_d[i] - (dot_do * (int64_t)ur) / denom_o) * 64LL;
            d_r[i] = v28_clamp_i32((int32_t)(num / (int64_t)rmo), -2048, 2048);
        }

        /* 5. Per-layer strictly within-layer forward-only diagonal RTRL (0 cross-layer BPTT!) */
        for (int l = 0; l < L; l++) {
            const int8_t  *xm = xmix_buf + (size_t)l * D;
            const int8_t  *hl = h_st     + (size_t)l * H;
            const int8_t  *hp = h_prev   + (size_t)l * H;
            const int32_t *zl = z_buf    + (size_t)l * H;
            const int8_t  *vl = v_buf    + (size_t)l * H;
            const int32_t *gl = g_buf    + (size_t)l * H;
            const int8_t  *ol = out_buf  + (size_t)l * H;
            const int8_t  *yl = y_buf    + (size_t)l * H;
            const int8_t  *gh = tw->gam_h + (size_t)l * H;

            const int8_t  *wz_l = tw->Wz_q + (size_t)l * H * D;
            const uint8_t *sz_l = tw->S_Wz + (size_t)l * H;
            const int8_t  *wh_l = tw->Wh_q + (size_t)l * H * D;
            const uint8_t *sh_l = tw->S_Wh + (size_t)l * H;
            const int8_t  *wo_l = tw->Wo_q + (size_t)l * H * D;
            const uint8_t *so_l = tw->S_Wo + (size_t)l * H;
            const int8_t  *wp_l = tw->Wp_q + (size_t)l * D * H;
            const uint8_t *sp_l = tw->S_Wp + (size_t)l * D;

            int32_t *awp_l = wk->A_Wp + (size_t)l * D * H;
            int32_t *awo_l = wk->A_Wo + (size_t)l * H * D;
            int32_t *awz_l = wk->A_Wz + (size_t)l * H * D;
            int32_t *awh_l = wk->A_Wh + (size_t)l * H * D;
            int32_t *abo_l = wk->A_bo + (size_t)l * H;
            int32_t *abz_l = wk->A_bz + (size_t)l * H;
            int32_t *abh_l = wk->A_bh + (size_t)l * H;
            int32_t *agh_l = wk->A_gh + (size_t)l * H;

            /* 5a. Wp[l] instantaneous grad + transpose `d_yl = Wp[l]^T @ d_r` */
            memset(d_yl, 0, (size_t)H * sizeof(int32_t));
            for (int i = 0; i < D; i++) {
                int32_t dri = d_r[i];
                if (dri == 0) continue;
                v341_outer_add_shr(awp_l + (size_t)i * H, yl, H, dri, 6);
                int32_t dr_s = (div_w == 1) ? dri : ((dri * (int32_t)sp_l[i]) / div_w);
                v341_axpy_i8_i32(d_yl, wp_l + (size_t)i * H, H, dr_s);
            }

            /* 5b. Int-RMSNorm backward on `y_l = IntRMSNorm(out_l, gam_h[l])` -> `d_out[H]` */
            int32_t rmh = (int32_t)rms_h[l];
            int64_t denom_h = (int64_t)H * (int64_t)rmh * (int64_t)rmh;
            int64_t dot_dh = 0;
            for (int i = 0; i < H; i++) {
                int32_t dyi = v28_clamp_i32(v28_shr_trunc(d_yl[i], 8), -2048, 2048);
                int32_t dhi = v28_shr_trunc(dyi * (int32_t)gh[i], 6);
                d_hat_h[i] = dhi;
                dot_dh += (int64_t)dhi * (int64_t)ol[i];
                agh_l[i] += (dyi * (int32_t)ol[i]) / rmh;
            }
            for (int i = 0; i < H; i++) {
                int64_t num = ((int64_t)d_hat_h[i] - (dot_dh * (int64_t)ol[i]) / denom_h) * 64LL;
                d_out[i] = v28_clamp_i32((int32_t)(num / (int64_t)rmh), -2048, 2048);
            }

            /* 5c. Output gate `Wo` (0 trace!) + within-layer diagonal RTRL on `Wz, Wh` */
            if (l == 0) memset(d_x0, 0, (size_t)D * sizeof(int32_t));
            int16_t *ewz_l = wk->e_wz + (size_t)l * H * D;
            int16_t *ewh_l = wk->e_wh + (size_t)l * H * D;
            int32_t *ebz_l = wk->e_bz + (size_t)l * H;
            int32_t *ebh_l = wk->e_bh + (size_t)l * H;

            for (int i = 0; i < H; i++) {
                int32_t doi_tot = d_out[i];
                int32_t dhi = doi_tot;
                int32_t go_in = 0;
                if (m->use_ogate) {
                    int32_t gi = gl[i];
                    dhi = v28_shr_trunc(doi_tot * gi, 8);
                    if (doi_tot != 0) {
                        int32_t do_sig = v341_shr_round((int32_t)hl[i] * gi * (256 - gi), 14);
                        abo_l[i] += v28_shr_trunc(doi_tot * do_sig, 6);
                        int32_t go_w = v28_shr_trunc(doi_tot * do_sig, 8);
                        if (go_w != 0) v341_outer_add_shr(awo_l + (size_t)i * D, xm, D, go_w, 5);
                        go_in = v28_shr_trunc(doi_tot * do_sig, 9);
                    }
                }

                int32_t zi  = zl[i];
                int32_t omz = 256 - zi;
                int32_t vi  = (int32_t)vl[i];
                int32_t hpi = (int32_t)hp[i];
                int32_t dz  = v341_shr_round((vi - hpi) * zi * omz, 14);
                int32_t dv  = v341_shr_round(zi * (16129 - vi * vi), 13);

                if (use_rtrl) {
                    int32_t ebzi = v28_clamp_i32(v341_shr8_round(omz * ebz_l[i]) + dz, -16384, 16384);
                    int32_t ebhi = v28_clamp_i32(v341_shr8_round(omz * ebh_l[i]) + dv, -16384, 16384);
                    ebz_l[i] = ebzi;
                    ebh_l[i] = ebhi;
                    abz_l[i] += v28_shr_trunc(dhi * ebzi, 6);
                    abh_l[i] += v28_shr_trunc(dhi * ebhi, 6);
                    v341_rtrl_row_update(
                        ewz_l + (size_t)i * D, ewh_l + (size_t)i * D,
                        awz_l + (size_t)i * D, awh_l + (size_t)i * D,
                        xm, D, omz, dz, dv, dhi
                    );
                } else {
                    abz_l[i] += v28_shr_trunc(dhi * dz, 6);
                    abh_l[i] += v28_shr_trunc(dhi * dv, 6);
                    if (dhi != 0) {
                        v341_outer_add_shr(awz_l + (size_t)i * D, xm, D, v28_shr_trunc(dhi * dz, 8), 5);
                        v341_outer_add_shr(awh_l + (size_t)i * D, xm, D, v28_shr_trunc(dhi * dv, 8), 5);
                    }
                }

                /* Strictly 1-step (0-BPTT) local input gradient into TokEmb (l == 0 only) */
                if (l == 0 && (dhi != 0 || go_in != 0)) {
                    int32_t gki = v28_shr_trunc(dhi * dz, 9);
                    int32_t gui = v28_shr_trunc(dhi * dv, 9);
                    if (gki != 0) {
                        int32_t s = (div_w == 1) ? gki : ((gki * (int32_t)sz_l[i]) / div_w);
                        v341_axpy_i8_i32(d_x0, wz_l + (size_t)i * D, D, s);
                    }
                    if (gui != 0) {
                        int32_t s = (div_w == 1) ? gui : ((gui * (int32_t)sh_l[i]) / div_w);
                        v341_axpy_i8_i32(d_x0, wh_l + (size_t)i * D, D, s);
                    }
                    if (go_in != 0) {
                        int32_t s = (div_w == 1) ? go_in : ((go_in * (int32_t)so_l[i]) / div_w);
                        v341_axpy_i8_i32(d_x0, wo_l + (size_t)i * D, D, s);
                    }
                }
            }
            if (l == 0) {
                if (m->use_shift) {
                    wk->d_E[x_tok] = 1;
                    int32_t *ae = wk->A_E + (size_t)x_tok * D;
                    for (int j = 0; j < half_D; j++) ae[j] += v28_shr_trunc(d_x0[j], 7);
                    if (has_prev) {
                        wk->d_E[prev_tok] = 1;
                        int32_t *aep = wk->A_E + (size_t)prev_tok * D;
                        for (int j = half_D; j < D; j++) aep[j] += v28_shr_trunc(d_x0[j], 7);
                    }
                } else {
                    wk->d_E[x_tok] = 1;
                    int32_t *ae = wk->A_E + (size_t)x_tok * D;
                    for (int j = 0; j < D; j++) ae[j] += v28_shr_trunc(d_x0[j], 7);
                }
            }
        }
        prev_tok = x_tok;
        has_prev = 1;
    }
}

static inline void v341_l1adam_quant_mat(
    int rows, int cols, int w_mode,
    int16_t *w_q6, int8_t *w_q, uint8_t *w_s,
    const int32_t *acc, int32_t *mom, int32_t *vrms,
    int32_t step, int32_t eps, int32_t wd_sh, int32_t cap
) {
    if (step <= 0) return;
    for (int r = 0; r < rows; r++) {
        size_t off = (size_t)r * cols;
        for (int c = 0; c < cols; c++) {
            v28_l1adam_step_i16(w_q6 + off + c, acc[off + c], mom + off + c, vrms + off + c, step, eps, wd_sh, cap);
        }
        v341_quant_row(w_q6 + off, cols, w_mode, w_q + off, w_s + r);
    }
}

static inline void v341_l1adam_i8_mat(
    size_t n, int16_t *w_q6, int8_t *w_8, const int32_t *acc,
    int32_t *mom, int32_t *vrms, int32_t step, int32_t eps, int32_t wd_sh, int32_t cap
) {
    if (step <= 0) return;
    for (size_t i = 0; i < n; i++) {
        v28_l1adam_step_i16(w_q6 + i, acc[i], mom + i, vrms + i, step, eps, wd_sh, cap);
        w_8[i] = (int8_t)v28_q6_to_i8(w_q6[i]);
    }
}

static inline void v341_l1adam_i32_vec(
    size_t n, int32_t *b_q6, int32_t *b_8, const int32_t *acc,
    int32_t *mom, int32_t *vrms, int32_t step, int32_t eps, int32_t cap
) {
    if (step <= 0) return;
    for (size_t i = 0; i < n; i++) {
        v28_l1adam_step_i32(b_q6 + i, acc[i], mom + i, vrms + i, step, eps, cap);
        b_8[i] = b_q6[i] >> 6;
    }
}

void v341_train_epoch_c(
    int32_t N, const uint16_t *ids, const uint8_t *rst,
    int32_t n_chunks, const int32_t *chunk_starts, int32_t chunk_len, int32_t overlap,
    int32_t batch_chunks, int32_t n_threads, int32_t use_rtrl,
    int32_t step_cell, int32_t step_emb, int32_t step_cls, int32_t step_head, int32_t wd_sh,
    const V341EvalView *view_const,
    /* Master Q6 weights, unpacked quantized mirrors, scales, and L1-Adam state */
    int16_t *E_q6,    int8_t *E_q,    uint8_t *S_E,  int32_t *mE,    int32_t *vE,
    int32_t *bt_q6,   int32_t *bt_8,                 int32_t *mbt,   int32_t *vbt,
    int16_t *Wcls_q6, int8_t *Wcls_8,                int32_t *mWcls, int32_t *vWcls,
    int32_t *bc_q6,   int32_t *bc_8,                 int32_t *mbc,   int32_t *vbc,
    int16_t *Wz_q6,   int8_t *Wz_q,   uint8_t *S_Wz, int32_t *mWz,   int32_t *vWz,
    int16_t *Wh_q6,   int8_t *Wh_q,   uint8_t *S_Wh, int32_t *mWh,   int32_t *vWh,
    int16_t *Wo_q6,   int8_t *Wo_q,   uint8_t *S_Wo, int32_t *mWo,   int32_t *vWo,
    int16_t *Wp_q6,   int8_t *Wp_q,   uint8_t *S_Wp, int32_t *mWp,   int32_t *vWp,
    int32_t *bz_q6,   int32_t *bz_8,                 int32_t *mbz,   int32_t *vbz,
    int32_t *bh_q6,   int32_t *bh_8,                 int32_t *mbh,   int32_t *vbh,
    int32_t *bo_q6,   int32_t *bo_8,                 int32_t *mbo,   int32_t *vbo,
    int16_t *gin_q6,  int8_t *gin_8,                 int32_t *mgin,  int32_t *vgin,
    int16_t *gh_q6,   int8_t *gh_8,                  int32_t *mgh,   int32_t *vgh,
    int16_t *gout_q6, int8_t *gout_8,                int32_t *mgout, int32_t *vgout,
    int32_t *whc_q6,  int32_t *whc_8,                int32_t *mwhc,  int32_t *vwhc,
    int32_t *wht_q6,  int32_t *wht_8,                int32_t *mwht,  int32_t *vwht
) {
    v341_ensure_t5_lut();
    V341EvalView m = *view_const;
    V341TrainWeights tw;
    tw.E_q = E_q; tw.S_E = S_E; tw.bt_8 = bt_8;
    tw.Wcls_8 = Wcls_8; tw.bc_8 = bc_8;
    tw.Wz_q = Wz_q; tw.S_Wz = S_Wz;
    tw.Wh_q = Wh_q; tw.S_Wh = S_Wh;
    tw.Wo_q = Wo_q; tw.S_Wo = S_Wo;
    tw.Wp_q = Wp_q; tw.S_Wp = S_Wp;
    tw.bz_8 = bz_8; tw.bh_8 = bh_8; tw.bo_8 = bo_8;
    tw.gam_in = gin_8; tw.gam_h = gh_8; tw.gam_out = gout_8;
    tw.wh_cls_8 = whc_8; tw.wh_tok_8 = wht_8;

    int T = (n_threads > 0) ? n_threads : 1;
#ifndef _OPENMP
    T = 1;
#endif
    if (T > batch_chunks) T = batch_chunks;
    if (T < 1) T = 1;

    V341Worker *wks = (V341Worker *)malloc((size_t)T * sizeof(V341Worker));
    for (int ti = 0; ti < T; ti++) v341_worker_alloc(&wks[ti], &m);
    V341Worker red;
    v341_worker_alloc(&red, &m);

    const size_t LD  = (size_t)m.L * m.D;
    const size_t LH  = (size_t)m.L * m.H;
    const size_t LHD = LH * m.D;
    const int D = m.D;
    const int update_backbone = (step_cell > 0 || step_emb > 0) ? 1 : 0;

    for (int32_t c0 = 0; c0 < n_chunks; c0 += batch_chunks) {
        int32_t bc = (c0 + batch_chunks <= n_chunks) ? batch_chunks : (n_chunks - c0);
        for (int ti = 0; ti < T; ti++) v341_worker_zero_accum(&wks[ti], &m);
        v341_worker_zero_accum(&red, &m);

        #pragma omp parallel for schedule(static, 1) num_threads(T) if(T > 1)
        for (int ti = 0; ti < T; ti++) {
            for (int32_t ci = ti; ci < bc; ci += T) {
                int32_t st = chunk_starts[c0 + ci];
                v341_run_chunk(&m, &tw, &wks[ti], ids, rst, N, st, st + chunk_len, overlap, use_rtrl, update_backbone);
            }
        }

        /* Deterministic reduction in fixed worker order ti = 0..T-1 */
        for (int ti = 0; ti < T; ti++) {
            V341Worker *w = &wks[ti];
            for (int v = 0; v < m.V; v++) {
                if (w->d_E[v]) {
                    red.d_E[v] = 1;
                    red.A_bt[v] += w->A_bt[v];
                    int32_t *dst = red.A_E + (size_t)v * D;
                    const int32_t *src = w->A_E + (size_t)v * D;
                    for (int j = 0; j < D; j++) dst[j] += src[j];
                }
            }
            for (size_t k = 0; k < (size_t)m.C * D; k++) red.A_Wcls[k] += w->A_Wcls[k];
            for (int c = 0; c < m.C; c++) red.A_bc[c] += w->A_bc[c];
            for (int h = 0; h < V341_N_HEADS; h++) {
                red.A_wh_cls[h] += w->A_wh_cls[h];
                red.A_wh_tok[h] += w->A_wh_tok[h];
            }
            if (update_backbone) {
                for (size_t k = 0; k < LHD; k++) {
                    red.A_Wz[k] += w->A_Wz[k];
                    red.A_Wh[k] += w->A_Wh[k];
                    red.A_Wp[k] += w->A_Wp[k];
                }
                if (m.use_ogate) {
                    for (size_t k = 0; k < LHD; k++) red.A_Wo[k] += w->A_Wo[k];
                    for (size_t k = 0; k < LH;  k++) red.A_bo[k] += w->A_bo[k];
                }
                for (size_t k = 0; k < LH; k++) {
                    red.A_bz[k] += w->A_bz[k];
                    red.A_bh[k] += w->A_bh[k];
                    red.A_gh[k] += w->A_gh[k];
                }
                for (size_t k = 0; k < LD; k++) red.A_gin[k] += w->A_gin[k];
                for (int j = 0; j < D; j++) red.A_gout[j] += w->A_gout[j];
            }
        }

        /* Pure-integer L1-Adam updates + immediate per-row re-quantization */
        if (step_cell > 0) {
            v341_l1adam_quant_mat(m.L * m.H, m.D, m.w_mode, Wz_q6, Wz_q, S_Wz, red.A_Wz, mWz, vWz, step_cell, 64, wd_sh, V341_W_CAP_Q6);
            v341_l1adam_quant_mat(m.L * m.H, m.D, m.w_mode, Wh_q6, Wh_q, S_Wh, red.A_Wh, mWh, vWh, step_cell, 64, wd_sh, V341_W_CAP_Q6);
            if (m.use_ogate) {
                v341_l1adam_quant_mat(m.L * m.H, m.D, m.w_mode, Wo_q6, Wo_q, S_Wo, red.A_Wo, mWo, vWo, step_cell, 64, wd_sh, V341_W_CAP_Q6);
                v341_l1adam_i32_vec(LH, bo_q6, bo_8, red.A_bo, mbo, vbo, step_cell, 64, V341_B_CAP_Q6);
            }
            v341_l1adam_quant_mat(m.L * m.D, m.H, m.w_mode, Wp_q6, Wp_q, S_Wp, red.A_Wp, mWp, vWp, step_cell, 64, wd_sh, V341_W_CAP_Q6);
            v341_l1adam_i32_vec(LH, bz_q6, bz_8, red.A_bz, mbz, vbz, step_cell, 64, V341_B_CAP_Q6);
            v341_l1adam_i32_vec(LH, bh_q6, bh_8, red.A_bh, mbh, vbh, step_cell, 64, V341_B_CAP_Q6);
            int32_t g_step = step_cell >> 1;
            if (g_step < 2) g_step = 2;
            for (size_t k = 0; k < LH; k++) {
                v28_l1adam_step_i16(gh_q6 + k, red.A_gh[k], mgh + k, vgh + k, g_step, 64, 0, V341_W_CAP_Q6);
                gh_8[k] = (int8_t)v28_clamp_i32(v28_q6_to_i8(gh_q6[k]), 8, 127);
            }
            for (int j = 0; j < D; j++) {
                v28_l1adam_step_i16(gout_q6 + j, red.A_gout[j], mgout + j, vgout + j, g_step, 64, 0, V341_W_CAP_Q6);
                gout_8[j] = (int8_t)v28_clamp_i32(v28_q6_to_i8(gout_q6[j]), 8, 127);
            }
            (void)gin_q6; (void)mgin; (void)vgin; /* gin_8 kept constant 64 (0 cross-layer BPTT) */
        }
        if (step_emb > 0) {
            for (int v = 0; v < m.V; v++) {
                if (!red.d_E[v]) continue;
                size_t off = (size_t)v * D;
                for (int j = 0; j < D; j++) {
                    v28_l1adam_step_i16(E_q6 + off + j, red.A_E[off + j], mE + off + j, vE + off + j, step_emb, 64, wd_sh, V341_W_CAP_Q6);
                }
                v341_quant_row(E_q6 + off, D, m.e_mode, E_q + off, S_E + v);
                v28_l1adam_step_i32(bt_q6 + v, red.A_bt[v], mbt + v, vbt + v, step_emb, 64, V341_B_CAP_Q6);
                bt_8[v] = bt_q6[v] >> 6;
            }
        }
        if (step_cls > 0) {
            v341_l1adam_i8_mat((size_t)m.C * D, Wcls_q6, Wcls_8, red.A_Wcls, mWcls, vWcls, step_cls, 64, wd_sh, V341_W_CAP_Q6);
            v341_l1adam_i32_vec((size_t)m.C, bc_q6, bc_8, red.A_bc, mbc, vbc, step_cls, 64, V341_B_CAP_Q6);
        }
        if (step_head > 0 && m.head_mask != 0) {
            for (int h = 0; h < V341_N_HEADS; h++) {
                v28_l1adam_step_i32(whc_q6 + h, red.A_wh_cls[h], mwhc + h, vwhc + h, step_head, 16, 16384);
                whc_8[h] = v28_clamp_i32(whc_q6[h] >> 6, 0, 256);
                v28_l1adam_step_i32(wht_q6 + h, red.A_wh_tok[h], mwht + h, vwht + h, step_head, 16, 16384);
                wht_8[h] = v28_clamp_i32(wht_q6[h] >> 6, 0, 256);
            }
        }
    }

    for (int ti = 0; ti < T; ti++) v341_worker_free(&wks[ti]);
    free(wks);
    v341_worker_free(&red);
}

/* -------------------------------------------------------------------------
 * 6. Native-Packed Streaming Eval, Standalone Greedy Bench & Generation
 * ------------------------------------------------------------------------- */

uint64_t v341_eval_stream_c(
    int32_t N, const uint16_t *ids, const uint8_t *rst,
    const V341EvalView *m, int do_pred,
    int32_t *out_zc, int32_t *out_zt, uint16_t *out_preds, uint64_t *timings_ns
) {
    v341_ensure_t5_lut();
    const int L = m->L, D = m->D, H = m->H, C = m->C, M = m->M;
    const int use_h3 = (m->head_mask & 8) != 0 && m->h3_win > 0;
    int8_t h_st[V341_MAX_L * V341_MAX_H];
    int8_t prev_in[V341_MAX_L * V341_MAX_D];
    int8_t u_vec[V341_MAX_D];
    memset(h_st, 0, (size_t)L * H);
    memset(prev_in, 0, (size_t)L * D);
    V341AttnCtx *actx = (V341AttnCtx *)calloc(1, sizeof(V341AttnCtx));
    uint64_t t_rnn = 0, t_attn = 0, t_head = 0;
    uint64_t t_start = v341_now_ns();

    for (int32_t p = 0; p < N - 1; p++) {
        if (rst && p > 0 && rst[p]) {
            memset(h_st, 0, (size_t)L * H);
            memset(prev_in, 0, (size_t)L * D);
            v341_attn_reset(actx, C, m->V, use_h3);
        }
        uint16_t x_tok = ids[p];
        uint16_t y_tok = ids[p + 1];
        uint64_t t0 = v341_now_ns();
        v341_backbone_step_eval(m, x_tok, h_st, prev_in, u_vec);
        uint64_t t1 = v341_now_ns();
        V341AttnCands ac;
        ac.cnt[0] = ac.cnt[1] = ac.cnt[2] = ac.cnt[3] = 0;
        if (m->head_mask != 0) {
            v341_attn_push(actx, x_tok, m->tok_c64[x_tok], m->head_mask, m->h3_win, m->tok_cls);
            v341_attn_extract(actx, m->attn_win, m->h2_win, m->head_mask, &ac);
        }
        uint64_t t2 = v341_now_ns();
        int32_t zc_buf[V341_MAX_C];
        int32_t *zc_dst = out_zc ? (out_zc + (size_t)p * C) : zc_buf;
        v341_score_clusters_eval(m, u_vec, actx, &ac, m->head_mask, zc_dst);
        if (out_zt) {
            int c_tgt = (int)m->tok_cls[y_tok];
            v341_score_cluster_toks_eval(m, u_vec, c_tgt, actx, &ac, m->head_mask, out_zt + (size_t)p * M);
        }
        if (do_pred && out_preds) {
            out_preds[p] = v341_greedy_cluster_decode(m, u_vec, actx, &ac, m->head_mask, zc_dst);
        }
        uint64_t t3 = v341_now_ns();
        t_rnn  += (t1 - t0);
        t_attn += (t2 - t1);
        t_head += (t3 - t2);
    }
    uint64_t tot = v341_now_ns() - t_start;
    if (timings_ns) { timings_ns[0] = t_rnn; timings_ns[1] = t_attn; timings_ns[2] = t_head; }
    free(actx);
    return tot;
}

uint64_t v341_bench_greedy_c(
    int32_t N, const uint16_t *ids, const uint8_t *rst,
    const V341EvalView *m, uint16_t *out_preds
) {
    v341_ensure_t5_lut();
    const int L = m->L, D = m->D, H = m->H, C = m->C;
    const int use_h3 = (m->head_mask & 8) != 0 && m->h3_win > 0;
    int8_t h_st[V341_MAX_L * V341_MAX_H];
    int8_t prev_in[V341_MAX_L * V341_MAX_D];
    int8_t u_vec[V341_MAX_D];
    memset(h_st, 0, (size_t)L * H);
    memset(prev_in, 0, (size_t)L * D);
    V341AttnCtx *actx = (V341AttnCtx *)calloc(1, sizeof(V341AttnCtx));
    uint64_t t0 = v341_now_ns();
    for (int32_t p = 0; p < N - 1; p++) {
        if (rst && p > 0 && rst[p]) {
            memset(h_st, 0, (size_t)L * H);
            memset(prev_in, 0, (size_t)L * D);
            v341_attn_reset(actx, C, m->V, use_h3);
        }
        uint16_t x_tok = ids[p];
        v341_backbone_step_eval(m, x_tok, h_st, prev_in, u_vec);
        V341AttnCands ac;
        ac.cnt[0] = ac.cnt[1] = ac.cnt[2] = ac.cnt[3] = 0;
        if (m->head_mask != 0) {
            v341_attn_push(actx, x_tok, m->tok_c64[x_tok], m->head_mask, m->h3_win, m->tok_cls);
            v341_attn_extract(actx, m->attn_win, m->h2_win, m->head_mask, &ac);
        }
        out_preds[p] = v341_greedy_cluster_decode(m, u_vec, actx, &ac, m->head_mask, NULL);
    }
    uint64_t el = v341_now_ns() - t0;
    free(actx);
    return el;
}

typedef struct {
    uint16_t tok;
    int32_t  score;
} V341LeafItem;

static inline int v341_is_blocked_ng(const uint16_t *hist, int hlen, uint16_t cand, int nr) {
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

static inline uint16_t v341_sample_step(
    const V341EvalView *m, const int8_t *u,
    const V341AttnCtx *actx, const V341AttnCands *ac, int eff_hm,
    int top_k, int beam_c, int nr, const uint16_t *hist, int hlen, uint64_t *rng
) {
    int32_t z_c[V341_MAX_C];
    v341_score_clusters_eval(m, u, actx, ac, eff_hm, z_c);

    if (top_k == 1 && nr < 2) {
        return v341_greedy_cluster_decode(m, u, actx, ac, eff_hm, z_c);
    }

    int32_t zc_max;
    uint32_t Sc = v341_softmax_q8(z_c, m->C, m->exp_neg_q16, &zc_max, NULL);

    if (top_k == 0) {
        /* Exact ancestral 2-level sampling in O(C + M) */
        uint32_t rc = (uint32_t)(v341_xs64(rng) % (uint64_t)Sc);
        uint32_t acc = 0u;
        int chosen_c = m->C - 1;
        for (int c = 0; c < m->C; c++) {
            int32_t d = zc_max - z_c[c];
            if (d > V341_EXP_MAX) d = V341_EXP_MAX;
            acc += (uint32_t)m->exp_neg_q16[d];
            if (rc < acc) { chosen_c = c; break; }
        }
        int32_t z_t[V341_MAX_M];
        v341_score_cluster_toks_eval(m, u, chosen_c, actx, ac, eff_hm, z_t);
        int32_t zt_max;
        uint32_t St = v341_softmax_q8(z_t, m->M, m->exp_neg_q16, &zt_max, NULL);
        uint32_t rt = (uint32_t)(v341_xs64(rng) % (uint64_t)St);
        acc = 0u;
        int chosen_m = m->M - 1;
        for (int j = 0; j < m->M; j++) {
            int32_t d = zt_max - z_t[j];
            if (d > V341_EXP_MAX) d = V341_EXP_MAX;
            acc += (uint32_t)m->exp_neg_q16[d];
            if (rt < acc) { chosen_m = j; break; }
        }
        return m->cls_toks[(size_t)chosen_c * m->M + chosen_m];
    }

    /* Multi-cluster beam (top-B clusters -> exact Q6 joint log-prob -> top-k + nr) */
    int B = (beam_c > m->C) ? m->C : (beam_c < 1 ? 1 : beam_c);
    if (B > V341_MAX_BEAM_C) B = V341_MAX_BEAM_C;
    int top_c[V341_MAX_BEAM_C];
    uint8_t used[V341_MAX_C];
    memset(used, 0, sizeof(used));
    for (int bi = 0; bi < B; bi++) {
        int best = -1;
        for (int c = 0; c < m->C; c++) {
            if (used[c]) continue;
            if (best < 0 || z_c[c] > z_c[best]) best = c;
        }
        top_c[bi] = best;
        used[best] = 1;
    }

    int32_t ln_Sc = v341_ln_q6_from_q16(Sc);
    V341LeafItem leaves[V341_MAX_BEAM_C * V341_MAX_M];
    int n_leaves = 0;
    for (int bi = 0; bi < B; bi++) {
        int c = top_c[bi];
        int32_t logp_c = (z_c[c] - zc_max) - ln_Sc;
        int32_t z_t[V341_MAX_M];
        v341_score_cluster_toks_eval(m, u, c, actx, ac, eff_hm, z_t);
        int32_t zt_max;
        uint32_t St = v341_softmax_q8(z_t, m->M, m->exp_neg_q16, &zt_max, NULL);
        int32_t ln_St = v341_ln_q6_from_q16(St);
        const uint16_t *ctoks = m->cls_toks + (size_t)c * m->M;
        for (int j = 0; j < m->M; j++) {
            leaves[n_leaves].tok = ctoks[j];
            leaves[n_leaves].score = logp_c + (z_t[j] - zt_max) - ln_St;
            n_leaves++;
        }
    }

    int raw_best = 0;
    for (int i = 1; i < n_leaves; i++) {
        if (leaves[i].score > leaves[raw_best].score) raw_best = i;
    }
    uint16_t fallback_tok = leaves[raw_best].tok;

    int want = (top_k < n_leaves) ? top_k : n_leaves;
    if (want > 64) want = 64;
    V341LeafItem pool[64];
    int K = 0;
    for (int k = 0; k < want; k++) {
        int best = -1;
        for (int i = 0; i < n_leaves; i++) {
            if (leaves[i].score == INT32_MIN) continue;
            if (best >= 0 && leaves[i].score <= leaves[best].score) continue;
            if (v341_is_blocked_ng(hist, hlen, leaves[i].tok, nr)) {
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
    uint32_t wts[64], tot = 0u;
    for (int i = 0; i < K; i++) {
        int32_t diff = smax - pool[i].score; /* already Q6 (step 1/64) */
        if (diff > V341_EXP_MAX) diff = V341_EXP_MAX;
        if (diff < 0) diff = 0;
        wts[i] = (uint32_t)m->exp_neg_q16[diff];
        tot += wts[i];
    }
    if (tot == 0u) return pool[0].tok;
    uint32_t r = (uint32_t)(v341_xs64(rng) % (uint64_t)tot);
    uint32_t acc = 0u;
    for (int i = 0; i < K; i++) {
        acc += wts[i];
        if (r < acc) return pool[i].tok;
    }
    return pool[0].tok;
}

uint64_t v341_generate_batch_c(
    int32_t n_prompts, const uint16_t *p_ids, const int32_t *p_off,
    int32_t gen_len, int32_t top_k, int32_t beam_c, int32_t no_repeat_ngram,
    int32_t gen_head_mask,
    const V341EvalView *m, uint64_t seed, uint16_t *out_ids
) {
    v341_ensure_t5_lut();
    const int L = m->L, D = m->D, H = m->H, C = m->C;
    const int eff_hm = (gen_head_mask < 0) ? m->head_mask : (m->head_mask & gen_head_mask);
    const int use_h3 = (eff_hm & 8) != 0 && m->h3_win > 0;
    int8_t h_st[V341_MAX_L * V341_MAX_H];
    int8_t prev_in[V341_MAX_L * V341_MAX_D];
    int8_t u_vec[V341_MAX_D];
    V341AttnCtx *actx = (V341AttnCtx *)calloc(1, sizeof(V341AttnCtx));
    uint16_t hist[V341_MAX_WIN];
    uint64_t rng = seed ? seed : 34101ULL;
    uint64_t gen_ns = 0ULL;

    for (int pi = 0; pi < n_prompts; pi++) {
        memset(h_st, 0, (size_t)L * H);
        memset(prev_in, 0, (size_t)L * D);
        v341_attn_reset(actx, C, m->V, use_h3);
        int32_t a = p_off[pi], b = p_off[pi + 1];
        int hlen = 0;
        for (int32_t k = a; k < b; k++) {
            uint16_t tok = p_ids[k];
            v341_backbone_step_eval(m, tok, h_st, prev_in, u_vec);
            if (eff_hm != 0) {
                v341_attn_push(actx, tok, m->tok_c64[tok], eff_hm, m->h3_win, m->tok_cls);
            }
            if (hlen < V341_MAX_WIN) hist[hlen++] = tok;
        }
        uint64_t t0 = v341_now_ns();
        for (int g = 0; g < gen_len; g++) {
            V341AttnCands ac;
            ac.cnt[0] = ac.cnt[1] = ac.cnt[2] = ac.cnt[3] = 0;
            if (eff_hm != 0) v341_attn_extract(actx, m->attn_win, m->h2_win, eff_hm, &ac);
            uint16_t nt = v341_sample_step(
                m, u_vec, actx, &ac, eff_hm, top_k, beam_c, no_repeat_ngram,
                hist, hlen, &rng
            );
            out_ids[(size_t)pi * gen_len + g] = nt;
            if (hlen < V341_MAX_WIN) hist[hlen++] = nt;
            if (g + 1 < gen_len) {
                v341_backbone_step_eval(m, nt, h_st, prev_in, u_vec);
                if (eff_hm != 0) {
                    v341_attn_push(actx, nt, m->tok_c64[nt], eff_hm, m->h3_win, m->tok_cls);
                }
            }
        }
        gen_ns += (v341_now_ns() - t0);
    }
    free(actx);
    return gen_ns;
}
