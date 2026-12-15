/*
 * v30_delta_mem.h
 *
 * Shared Bit-Exact Pure-Integer Multi-Head Bipolar-Delta Fast-Weight Memory (`v30`).
 * Supports H_mem in {0, 4, 8, 16} heads of 32x32 int16 matrices (0 / 8 / 16 / 32 KB SRAM).
 *
 * Compiles identically under:
 *   - Host C99 (`gcc -O3 -march=native -fopenmp -Wall -Wextra -Werror`) -> 0 FP instructions
 *   - CUDA C++17 (`nvcc -O3 -arch=...`)                                 -> 0 FP instructions
 *
 * Key mathematical upgrades over v29's 4-head binary memory:
 *   1. Up to 16 diverse heads (unigram/bigram/trigram/skip-bigram/concept-bigram/
 *      learned multi-timescale & deep-layer states) across 5 timescales (15/16 .. 255/256).
 *   2. 4 independent zero-supervision balanced 16-bit codebooks (cb = h & 3) reducing
 *      associative codebook crosstalk by up to 4x at ZERO extra SRAM.
 *   3. Continuous-confidence signed int4 recall `r_q4 in [-7, +7]` with pure add/sub
 *      16-bit bipolar dot-product scoring (0 multiplies, 0 floats, calibrated uncertainty).
 *   4. Exact delta overwrite rule `S_t = gamma*S_{t-1} + beta*(v_t - S_{t-1}k_t)*k_t^T`
 *      with ablatable `delta_overwrite` switch (1 = Delta-Rule, 0 = Additive Hebbian control).
 */

#ifndef V30_DELTA_MEM_H
#define V30_DELTA_MEM_H

#include "v28_integer_math.h"

#define V30_MAX_MEM_H 16
#define V30_MEM_D     32
#define V30_MEM_CB    4

V28_HD uint32_t v30_rotl32(uint32_t x, int32_t r) {
    return (x << r) | (x >> (32 - r));
}

V28_HD int32_t v30_mem_decay_mode(int32_t h) {
    /* 0: 15/16, 1: 31/32, 2: 63/64, 3: 127/128, 4: 255/256 */
    static const int8_t DECAY_MODES[V30_MAX_MEM_H] = {
        0, 1, 2, 1,
        3, 3, 2, 2,
        2, 2, 3, 3,
        4, 4, 3, 3
    };
    return (int32_t)DECAY_MODES[h & 15];
}

V28_HD int32_t v30_mem_beta_sh(int32_t h) {
    /* 1 => beta = 1/2, 2 => beta = 1/4 */
    static const int8_t BETA_SH[V30_MAX_MEM_H] = {
        1, 1, 1, 2,
        2, 1, 2, 2,
        1, 2, 1, 2,
        2, 1, 2, 2
    };
    return (int32_t)BETA_SH[h & 15];
}

V28_HD int16_t v30_apply_decay(int16_t val, int32_t mode) {
    int32_t v = (int32_t)val;
    if (mode == 0) return (int16_t)v28_shr4_round(v * 15);
    if (mode == 1) return (int16_t)(v - v28_shr_trunc(v, 5));
    if (mode == 2) return (int16_t)(v - v28_shr_trunc(v, 6));
    if (mode == 3) return (int16_t)(v - v28_shr_trunc(v, 7));
    return (int16_t)(v - v28_shr_trunc(v, 8));
}

/*
 * Build 32-bit packed key bitmask `key_bits[h]` for head `h in 0..n_mem_heads-1`.
 * Bit j == 1 => bipolar +1; bit j == 0 => bipolar -1.
 */
V28_HD uint32_t v30_build_head_key_u32(
    int32_t h,
    uint32_t k1, uint32_t k2, uint32_t k3,
    uint32_t kc1, uint32_t kc2,
    const int8_t *s_l0,
    const int8_t *s_top,
    int32_t n_layers,
    int32_t H
) {
    switch (h) {
        case 0:  return k1;
        case 1:  return k1 ^ v30_rotl32(k2, 7);
        case 2:  return k1 ^ v30_rotl32(k2, 7) ^ v30_rotl32(k3, 15);
        case 4:  return k1;
        case 5:  return k1 ^ v30_rotl32(k2, 11);
        case 6:  return kc1 ^ v30_rotl32(kc2, 9);
        case 8:  return k1 ^ v30_rotl32(k3, 13);
        case 9:  return k2 ^ v30_rotl32(k3, 17);
        case 10: return k1 ^ v30_rotl32(kc2, 5);
        case 12: return k1;
        case 13: return k1 ^ v30_rotl32(k2, 19);
        default: {
            /* Learned compositional state keys (32-latch slices across timescales & depth) */
            const int8_t *src = s_l0;
            int32_t off = 0;
            if (h == 3) {
                off = 0;
            } else if (h == 7) {
                off = (H >= 128) ? (H / 4) : 32;
            } else if (h == 11) {
                off = (H >= 192) ? (H / 2) : 64;
            } else if (h == 14) {
                off = (H >= 256) ? ((H * 3) / 4) : 96;
            } else { /* h == 15 */
                if (n_layers >= 2 && s_top != NULL) {
                    src = s_top;
                    off = 0;
                } else {
                    off = (H >= 256) ? (H - 32) : 0;
                }
            }
            uint32_t bits = 0u;
            for (int32_t j = 0; j < 32; j++) {
                if (src[off + j] >= 0) bits |= (1u << j);
            }
            return bits;
        }
    }
}

/* Pure add/sub 16-bit bipolar dot product in [-112, +112] (0 multiplies, 0 floats!) */
V28_HD int32_t v30_bipolar_dot16(const int8_t *r16, uint16_t code16) {
    int32_t acc = 0;
    for (int32_t i = 0; i < 16; i++) {
        acc += ((code16 >> i) & 1u) ? (int32_t)r16[i] : -(int32_t)r16[i];
    }
    return acc;
}

/* Read one 32x32 head: returns active mask (bit 0 = wrd non-zero, bit 1 = cls non-zero) */
V28_HD uint32_t v30_delta_head_read(
    const int16_t *S_h,  /* [32 * 32] */
    uint32_t key_u32,
    int8_t *r_q4_out     /* [32] in [-7, +7] */
) {
    uint32_t active = 0u;
    for (int32_t i = 0; i < 32; i++) {
        const int16_t *row = S_h + i * 32;
        int32_t acc = 0;
        for (int32_t j = 0; j < 32; j++) {
            acc += ((key_u32 >> j) & 1u) ? (int32_t)row[j] : -(int32_t)row[j];
        }
        int32_t pred = v28_shr_trunc(acc, 5);
        int32_t rq = v28_clamp_i32(v28_shr_trunc(pred, 5), -7, 7);
        r_q4_out[i] = (int8_t)rq;
        if (rq != 0) active |= (i < 16) ? 1u : 2u;
    }
    return active;
}

/*
 * Exact Delta-Rule Overwrite / Hybrid Soft-Delta / Hebbian control update for one 32x32 head:
 *   delta_mode == 0 : Pure decayed superposition (Hebbian control)
 *   delta_mode == 1 : Hard Delta-Rule overwrite `target - pred` (best for 1-to-1 binding)
 *   delta_mode == 2 : Hybrid Soft-Delta (stronger overwrite on specific n-gram keys H1,2,5,8,9,10,13;
 *                     soft distributional delta `target - pred/4` on broad unigram/concept/state keys)
 */
V28_HD void v30_delta_head_write(
    int16_t *S_h,        /* [32 * 32] */
    uint32_t key_u32,
    uint32_t val_u32,
    int32_t head_idx,
    int32_t delta_mode
) {
    int32_t dmode = v30_mem_decay_mode(head_idx);
    int32_t bsh = v30_mem_beta_sh(head_idx);
    int32_t is_specific = (head_idx == 1 || head_idx == 2 || head_idx == 5 ||
                           head_idx == 8 || head_idx == 9 || head_idx == 10 || head_idx == 13);
    for (int32_t i = 0; i < 32; i++) {
        int16_t *row = S_h + i * 32;
        int32_t acc = 0;
        for (int32_t j = 0; j < 32; j++) {
            int16_t dv = v30_apply_decay(row[j], dmode);
            row[j] = dv;
            acc += ((key_u32 >> j) & 1u) ? (int32_t)dv : -(int32_t)dv;
        }
        int32_t pred = v28_shr_trunc(acc, 5);
        int32_t target = ((val_u32 >> i) & 1u) ? 256 : -256;
        int32_t d;
        if (delta_mode == 0) {
            d = v28_shr_trunc(target, bsh + 1);
        } else if (delta_mode == 1) {
            d = v28_shr_trunc(target - pred, bsh);
        } else {
            int32_t sub = is_specific ? v28_shr_trunc(pred, 1) : v28_shr_trunc(pred, 2);
            d = v28_shr_trunc(target - sub, bsh + 1);
        }
        if (d != 0) {
            for (int32_t j = 0; j < 32; j++) {
                int32_t nv = (int32_t)row[j] + (((key_u32 >> j) & 1u) ? d : -d);
                row[j] = v28_clamp_i16(nv, -2048, 2048);
            }
        }
    }
}

#endif /* V30_DELTA_MEM_H */
