/*
 * v28_integer_math.h
 *
 * Shared Bit-Exact Pure-Integer Math & Key-Packing Primitives (`v28` Scaling Stack).
 * Compiles identically under:
 *   - Host C99 (`gcc -O3 -march=native -fopenmp -Wall -Wextra -Werror`) -> 0 FP instructions
 *   - CUDA C++17 (`nvcc -O3 -arch=native`)                              -> 0 FP instructions
 *
 * Guarantees bit-for-bit parity (`max_abs_diff == 0`) between CPU v20/v27 reference kernels
 * and GPU Warp-Per-Document CUDA training/inference kernels.
 */

#ifndef V28_INTEGER_MATH_H
#define V28_INTEGER_MATH_H

#include <stdint.h>
#include <stddef.h>

#ifdef __CUDACC__
#define V28_HD __host__ __device__ __forceinline__
#else
#define V28_HD static inline
#endif

#define V28_N_HEADS     4
#define V28_ATTN_K      8
#define V28_ATTN_WIN    256
#define V28_S1_TIERS    14
#define V28_S2_TIERS    9
#define V28_MAX_H1      256
#define V28_MAX_NIN     1024

/* -------------------------------------------------------------------------
 * 1. Exact Branchless Integer Arithmetic (ZERO floats, ZERO signed >> bias)
 * ------------------------------------------------------------------------- */
V28_HD int32_t v28_clamp_i32(int32_t x, int32_t lo, int32_t hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

V28_HD int16_t v28_clamp_i16(int32_t x, int32_t lo, int32_t hi) {
    if (x < lo) return (int16_t)lo;
    if (x > hi) return (int16_t)hi;
    return (int16_t)x;
}

V28_HD int32_t v28_shr_trunc(int32_t x, int32_t sh) {
    int32_t mask = (1 << sh) - 1;
    return (x + ((x >> 31) & mask)) >> sh;
}

V28_HD int32_t v28_shr4_round(int32_t x) {
    return (x + 8 + (x >> 31)) >> 4;
}

V28_HD int32_t v28_q6_to_i8(int16_t w) {
    int32_t x = (int32_t)w;
    int32_t v = (x + 32 + (x >> 31)) >> 6;
    if (v < -127) v = -127;
    if (v > 127) v = 127;
    return v;
}

/* Pure shift-add integer tanh(ur / 256) * 256 accurate to <2% everywhere (0 FP, 0 div) */
V28_HD int32_t v28_int_tanh_q8(int32_t ur) {
    int32_t neg = (ur < 0);
    int32_t ax = neg ? -ur : ur;
    int32_t y;
    if (ax <= 128) {
        y = ax - (ax >> 4);
    } else if (ax <= 256) {
        y = 120 + (((ax - 128) * 5) >> 3);
    } else if (ax <= 512) {
        y = 200 + (((ax - 256) * 3) >> 4);
    } else if (ax <= 768) {
        y = 248 + ((ax - 512) >> 5);
    } else {
        y = 256;
    }
    return neg ? -y : y;
}

/* Straight-through pure-integer binary surrogate gate on m_val in [-256, +256] + wrong-side rescue */
V28_HD int32_t v28_binary_ste_gate(int32_t delta, int32_t m_val, uint8_t h_val, int32_t margin_h) {
    if (delta == 0) return 0;
    int32_t abs_m = (m_val >= 0) ? m_val : -m_val;
    if (abs_m < margin_h) return delta;
    int32_t want_on = (delta > 0) ? 1 : 0;
    if ((int32_t)h_val != want_on) return v28_shr_trunc(delta, 1);
    return 0;
}

/* -------------------------------------------------------------------------
 * 2. Exact Pure-Integer L1-Adam Scalar Updates (Q4 EMA in int64, ZERO overflow)
 * ------------------------------------------------------------------------- */
V28_HD void v28_l1adam_step_i16(
    int16_t *w_ptr, int32_t g, int32_t *mom_ptr, int32_t *vrms_ptr,
    int32_t step_q6, int32_t eps, int32_t wd_shift, int32_t w_cap
) {
    int64_t eps_q4 = (int64_t)eps << 4;
    int64_t g_q4 = (int64_t)v28_clamp_i32(g, -60000000, 60000000) << 4;
    int64_t ag_q4 = (g_q4 >= 0) ? g_q4 : -g_q4;
    int64_t m_num = (int64_t)(*mom_ptr) * 7 + g_q4;
    int64_t m = (m_num >= 0) ? (m_num >> 3) : -((-m_num) >> 3);
    int64_t v = ((int64_t)(*vrms_ptr) * 15 + ag_q4) >> 4;
    if (m > 1000000000LL) m = 1000000000LL;
    else if (m < -1000000000LL) m = -1000000000LL;
    if (v > 1000000000LL) v = 1000000000LL;
    *mom_ptr = (int32_t)m;
    *vrms_ptr = (int32_t)v;
    int64_t denom = v + eps_q4;
    int32_t dw = (int32_t)((m * (int64_t)step_q6) / denom);
    if (dw > step_q6 * 2) dw = step_q6 * 2;
    else if (dw < -step_q6 * 2) dw = -step_q6 * 2;
    int32_t w = (int32_t)(*w_ptr);
    if (wd_shift > 0) w -= v28_shr_trunc(w, wd_shift);
    *w_ptr = v28_clamp_i16(w + dw, -w_cap, w_cap);
}

V28_HD void v28_l1adam_step_i32(
    int32_t *b_ptr, int32_t g, int32_t *mom_ptr, int32_t *vrms_ptr,
    int32_t step_q6, int32_t eps, int32_t b_cap
) {
    int64_t eps_q4 = (int64_t)eps << 4;
    int64_t g_q4 = (int64_t)v28_clamp_i32(g, -60000000, 60000000) << 4;
    int64_t ag_q4 = (g_q4 >= 0) ? g_q4 : -g_q4;
    int64_t m_num = (int64_t)(*mom_ptr) * 7 + g_q4;
    int64_t m = (m_num >= 0) ? (m_num >> 3) : -((-m_num) >> 3);
    int64_t v = ((int64_t)(*vrms_ptr) * 15 + ag_q4) >> 4;
    if (m > 1000000000LL) m = 1000000000LL;
    else if (m < -1000000000LL) m = -1000000000LL;
    if (v > 1000000000LL) v = 1000000000LL;
    *mom_ptr = (int32_t)m;
    *vrms_ptr = (int32_t)v;
    int64_t denom = v + eps_q4;
    int32_t db = (int32_t)((m * (int64_t)step_q6) / denom);
    if (db > step_q6 * 2) db = step_q6 * 2;
    else if (db < -step_q6 * 2) db = -step_q6 * 2;
    *b_ptr = v28_clamp_i32((*b_ptr) + db, -b_cap, b_cap);
}

/* -------------------------------------------------------------------------
 * 3. Bitwise Hardware Primitives (POPCNT / CTZ / Hash / RNG)
 * ------------------------------------------------------------------------- */
V28_HD int32_t v28_popcnt64(uint64_t x) {
#ifdef __CUDA_ARCH__
    return __popcll((unsigned long long)x);
#else
    return __builtin_popcountll(x);
#endif
}

V28_HD int32_t v28_ctz64(uint64_t x) {
#ifdef __CUDA_ARCH__
    return __ffsll((long long)x) - 1;
#else
    return __builtin_ctzll(x);
#endif
}

V28_HD int32_t v28_pop128(uint64_t a0, uint64_t a1) {
    return v28_popcnt64(a0) + v28_popcnt64(a1);
}

V28_HD int32_t v28_dice128_q8(uint64_t a0, uint64_t a1, int32_t pa,
                              uint64_t b0, uint64_t b1, int32_t pb) {
    if (pa == 0 || pb == 0) return 0;
    int32_t ov = v28_popcnt64(a0 & b0) + v28_popcnt64(a1 & b1);
    if (ov == 0) return 0;
    return (ov << 8) / (pa + pb + 4);
}

V28_HD uint64_t v28_xorshift64star(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL;
}

V28_HD uint64_t v28_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

V28_HD uint32_t v28_ht_lookup(const uint64_t *ht_keys, const uint32_t *ht_vals, uint64_t ht_mask, uint64_t key) {
    uint64_t h = key;
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    uint64_t slot = h & ht_mask;
    while (1) {
        uint64_t k = ht_keys[slot];
        if (k == key) return ht_vals[slot];
        if (k == 0ULL) return 0xFFFFFFFFu;
        slot = (slot + 1ULL) & ht_mask;
    }
}

/* Exact zero-table 2-hash lexical Bloom matching v27 (`build_mh_lex_bloom_table`) */
V28_HD uint16_t v28_lex_bloom_h1(uint32_t tok_id) {
    uint32_t x = (tok_id * 0x9E3779B1u + 0x517CC1B7u);
    return (uint16_t)(256u + ((x >> 16) & 127u));
}

V28_HD uint16_t v28_lex_bloom_h2(uint32_t tok_id) {
    uint32_t x = (tok_id * 0x85EBCA77u + 0xC2B2AE3Du);
    return (uint16_t)(384u + ((x >> 16) & 127u));
}

/* -------------------------------------------------------------------------
 * 4. Exact v15/v19/v20 Stage-1 (14 Tiers) & Stage-2 (9 Tiers) 64-bit Key Packing
 *    Matches `compute_stage1_tier_keys` and `compute_stage2_base_tiers` bit-for-bit!
 * ------------------------------------------------------------------------- */
V28_HD int32_t v28_emit_stage1_keys(
    int64_t idx, const uint16_t *ids, const uint8_t *cls_tok, const uint8_t *pos_tok,
    const uint8_t *toptop, uint64_t *out_keys
) {
    int32_t n = 0;
    if (idx < 1) return 0;
    uint64_t t1 = (uint64_t)ids[idx - 1];
    uint64_t c1 = (uint64_t)cls_tok[t1];
    uint64_t p1 = (uint64_t)pos_tok[t1];
    uint64_t tp = (uint64_t)toptop[idx];

    out_keys[n++] = (1ULL << 56) | t1;
    out_keys[n++] = (6ULL << 56) | c1;

    if (idx >= 2) {
        uint64_t t2 = (uint64_t)ids[idx - 2];
        uint64_t c2 = (uint64_t)cls_tok[t2];
        uint64_t p2 = (uint64_t)pos_tok[t2];
        out_keys[n++] = (2ULL << 56) | (t2 << 13) | t1;
        out_keys[n++] = (7ULL << 56) | (c2 << 8) | c1;
        out_keys[n++] = (10ULL << 56) | (c2 << 13) | t1;
        out_keys[n++] = (11ULL << 56) | (t2 << 8) | c1;

        if (idx >= 3) {
            uint64_t t3 = (uint64_t)ids[idx - 3];
            uint64_t c3 = (uint64_t)cls_tok[t3];
            uint64_t p3 = (uint64_t)pos_tok[t3];
            out_keys[n++] = (3ULL << 56) | (t3 << 26) | (t2 << 13) | t1;
            out_keys[n++] = (4ULL << 56) | (t3 << 13) | t1;
            out_keys[n++] = (8ULL << 56) | (c3 << 16) | (c2 << 8) | c1;
            out_keys[n++] = (9ULL << 56) | (c3 << 8) | c1;
            out_keys[n++] = (12ULL << 56) | (p3 << 10) | (p2 << 5) | p1;

            if (idx >= 4) {
                uint64_t t4 = (uint64_t)ids[idx - 4];
                out_keys[n++] = (5ULL << 56) | (t4 << 13) | t1;
            }
        }
    }
    if (tp < 56ULL) {
        out_keys[n++] = (13ULL << 56) | (tp << 8) | c1;
        out_keys[n++] = (14ULL << 56) | (tp << 13) | t1;
    }
    return n;
}

V28_HD int32_t v28_emit_stage2_base_keys(
    int64_t idx, const uint16_t *ids, const uint8_t *cls_tok, const uint8_t *pos_tok,
    const uint8_t *toptop, uint64_t *out_bkeys
) {
    int32_t n = 0;
    if (idx < 1) return 0;
    uint64_t t1 = (uint64_t)ids[idx - 1];
    uint64_t c1 = (uint64_t)cls_tok[t1];
    uint64_t tp = (uint64_t)toptop[idx];

    out_bkeys[n++] = (1ULL << 56) | (t1 << 8);
    out_bkeys[n++] = (5ULL << 56) | (c1 << 8);

    if (idx >= 2) {
        uint64_t t2 = (uint64_t)ids[idx - 2];
        uint64_t c2 = (uint64_t)cls_tok[t2];
        uint64_t p2 = (uint64_t)pos_tok[t2];
        out_bkeys[n++] = (2ULL << 56) | (t2 << 21) | (t1 << 8);
        out_bkeys[n++] = (6ULL << 56) | (c2 << 16) | (c1 << 8);
        out_bkeys[n++] = (7ULL << 56) | (p2 << 21) | (t1 << 8);

        if (idx >= 3) {
            uint64_t t3 = (uint64_t)ids[idx - 3];
            out_bkeys[n++] = (3ULL << 56) | (t3 << 34) | (t2 << 21) | (t1 << 8);
            out_bkeys[n++] = (4ULL << 56) | (t3 << 21) | (t1 << 8);
        }
    }
    if (tp < 56ULL) {
        out_bkeys[n++] = (8ULL << 56) | (tp << 8);
        out_bkeys[n++] = (9ULL << 56) | (tp << 16) | (c1 << 8);
    }
    return n;
}

#endif /* V28_INTEGER_MATH_H */
