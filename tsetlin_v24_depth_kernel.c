/*
 * tsetlin_v24_depth_kernel.c — Pure-C99 Zero-Float Stacked Boolean Depth (L1 -> L2) Kernel.
 *
 * ZERO floats, ZERO doubles, ZERO backpropagation, ZERO libm anywhere in the binary.
 * Compiled with -O3 -march=native -shared -fPIC -Wall -Wextra -Werror and audited via objdump -d.
 *
 * Implements:
 *   1. Exact Frozen Layer-1 (v19 sparse int8 CSR or dense int8) forward pass emitting:
 *        - Full contextual logits s1_cls[256] (bit-exact with libtsetlin_v19.so)
 *        - Non-local contextual + Pass-2 split logits s1_ctx[256] (local t1/c1/t2,t1 stripped)
 *        - Pure Pass-2 surprise-split logits s1_p2[256]
 *        - 256-bit top-K bitmasks (mask_full, mask_ctx, mask_p2)
 *        - Causal predictive-coding surprise & local-vs-contextual conflict dynamics
 *        - Stage-2 true-class logits & top-2 local winners (w1_top, w2_top)
 *   2. Pure-integer Popcount K-hot Latent Encoder (128 bits wide, K=8 active bits/step, 2.75 KB)
 *      + 48-step Rolling Clause-Level Latent State Z_roll[t] (80 channels, top-6 active).
 *   3. Unified Pure-Integer Q16 EXP_LUT Boltzmann Residual Trainer & Sparse CSR Recalibrator
 *      shared symmetrically by BOTH:
 *        - Vertical Stacked L2 (strictly reading L1 latent codes z[t..t-4] + Z_roll[t])
 *        - Flat Surface-Residual Control (reading surface tokens/MH/doc clauses)
 *   4. Strictly Causal End-to-End L1 -> L2 Evaluation & Live Autoregressive Rollout Generator
 *      (computing L1 -> latent bits -> Z_roll -> L2 -> top-6 Stage-2 live with zero future peek!).
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>

static inline uint64_t xorshift64star(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL;
}

static inline int16_t clamp_i16(int32_t x, int32_t lo, int32_t hi) {
    if (x < lo) return (int16_t)lo;
    if (x > hi) return (int16_t)hi;
    return (int16_t)x;
}

static inline int32_t clamp_i32(int32_t x, int32_t lo, int32_t hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline int32_t popcnt64(uint64_t x) {
    return (int32_t)__builtin_popcountll(x);
}

static inline uint64_t hash64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

static inline uint32_t ht_lookup(
    const uint64_t *ht_keys, const uint32_t *ht_vals, uint64_t ht_mask, uint64_t key
) {
    if (ht_keys == NULL || ht_mask == 0ULL) return 0xFFFFFFFFu;
    uint64_t slot = hash64(key) & ht_mask;
    while (1) {
        uint64_t k = ht_keys[slot];
        if (k == key) return ht_vals[slot];
        if (k == 0ULL) return 0xFFFFFFFFu;
        slot = (slot + 1ULL) & ht_mask;
    }
}

void build_ht_v24(
    int32_t n_items, const uint64_t *keys,
    uint64_t *ht_keys, uint32_t *ht_vals, uint64_t ht_mask
) {
    for (int32_t i = 0; i < n_items; i++) {
        uint64_t k = keys[i];
        uint64_t slot = hash64(k) & ht_mask;
        while (ht_keys[slot] != 0ULL) slot = (slot + 1ULL) & ht_mask;
        ht_keys[slot] = k;
        ht_vals[slot] = (uint32_t)i;
    }
}

void apply_l1_shrink_v24(int16_t *arr, uint64_t n, int32_t l1) {
    if (l1 <= 0) return;
    for (uint64_t i = 0; i < n; i++) {
        int32_t v = arr[i];
        if (v > l1) arr[i] = (int16_t)(v - l1);
        else if (v < -l1) arr[i] = (int16_t)(v + l1);
        else arr[i] = 0;
    }
}

void quantize_i16_to_i8_v24(const int16_t *src, int8_t *dst, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
        int32_t v = src[i];
        int32_t q = (v >= 0) ? ((v + 2) / 4) : ((v - 2) / 4);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        dst[i] = (int8_t)q;
    }
}

/* ======================================================================================
 * 1. BITMASK, TOP-K, AND DYNAMIC L2 STAGE-2 KEY HELPERS (100% PURE INTEGER)
 * ====================================================================================== */

static inline void topk_bitmask_256(
    const int32_t *sc, int32_t K, int require_pos,
    uint64_t out_mask[4], uint8_t top4_out[4], int32_t *out_s0, int32_t *out_s1
) {
    int32_t best_s[24];
    int32_t best_c[24];
    int32_t kcap = (K > 24) ? 24 : K;
    for (int32_t i = 0; i < kcap; i++) {
        best_s[i] = -1000000000;
        best_c[i] = -1;
    }
    for (int32_t c = 0; c < 256; c++) {
        int32_t s = sc[c];
        if (require_pos && s <= 0) continue;
        if (s <= best_s[kcap - 1]) continue;
        int32_t pos = kcap - 1;
        while (pos > 0 && s > best_s[pos - 1]) {
            best_s[pos] = best_s[pos - 1];
            best_c[pos] = best_c[pos - 1];
            pos--;
        }
        best_s[pos] = s;
        best_c[pos] = c;
    }
    out_mask[0] = out_mask[1] = out_mask[2] = out_mask[3] = 0ULL;
    for (int32_t i = 0; i < kcap; i++) {
        int32_t c = best_c[i];
        if (c >= 0) out_mask[c >> 6] |= (1ULL << (c & 63));
    }
    if (top4_out != NULL) {
        for (int32_t i = 0; i < 4; i++) top4_out[i] = (best_c[i] >= 0) ? (uint8_t)best_c[i] : 0u;
    }
    if (out_s0 != NULL) *out_s0 = best_s[0];
    if (out_s1 != NULL) *out_s1 = (kcap > 1) ? best_s[1] : best_s[0];
}

static inline void top2_local_wrd(const int32_t *sc, int32_t Mc, uint8_t *w1_out, uint8_t *w2_out) {
    int32_t b0 = -1000000000, b1 = -1000000000;
    int32_t i0 = 0, i1 = 0;
    for (int32_t m = 0; m < Mc; m++) {
        int32_t s = sc[m];
        if (s > b0) {
            b1 = b0; i1 = i0;
            b0 = s; i0 = m;
        } else if (s > b1) {
            b1 = s; i1 = m;
        }
    }
    *w1_out = (uint8_t)i0;
    *w2_out = (uint8_t)((Mc > 1) ? i1 : i0);
}

static inline uint16_t compute_surp_cbits(
    const int32_t *sc, int32_t M, int32_t y_idx,
    const int32_t *exp_lut, int32_t exp_lut_len,
    const uint16_t *log2_q16_lut
) {
    int32_t lut_max = exp_lut_len - 1;
    int32_t smax = sc[0];
    for (int32_t i = 1; i < M; i++) if (sc[i] > smax) smax = sc[i];
    uint64_t tot = 0ULL;
    for (int32_t i = 0; i < M; i++) {
        int32_t g = smax - sc[i];
        if (g > lut_max) g = lut_max;
        tot += (uint64_t)(uint32_t)exp_lut[g];
    }
    if (tot == 0ULL) return 1600u;
    int32_t gy = smax - sc[y_idx];
    if (gy > lut_max) gy = lut_max;
    uint64_t py_q16 = (((uint64_t)(uint32_t)exp_lut[gy]) << 16) / tot;
    if (py_q16 > 65535ULL) py_q16 = 65535ULL;
    return log2_q16_lut[py_q16];
}

static inline int32_t gather_mh_rows_v24(
    int32_t idx, const uint16_t *ids, const uint8_t *mh_bits, uint16_t *out_rows
) {
    int32_t cnt = 0;
    if (idx >= 1) {
        const uint8_t *m1 = mh_bits + (size_t)ids[idx - 1] * 8u;
        for (int k = 0; k < 8; k++) out_rows[cnt++] = (uint16_t)m1[k];
    }
    if (idx >= 2) {
        const uint8_t *m2 = mh_bits + (size_t)ids[idx - 2] * 8u;
        for (int k = 0; k < 8; k++) out_rows[cnt++] = (uint16_t)(256u + (uint16_t)m2[k]);
    }
    if (idx >= 3) {
        const uint8_t *m3 = mh_bits + (size_t)ids[idx - 3] * 8u + 4u;
        for (int k = 0; k < 4; k++) {
            uint8_t b = m3[k];
            if (b >= 128u) out_rows[cnt++] = (uint16_t)(512u + (uint16_t)(b - 128u));
        }
    }
    return cnt;
}

/* Pure-integer Popcount top-2 match against 32 prototypes (proto: 32 x 4 uint64) */
static inline void match_proto32_top2(
    const uint64_t mask[4], const uint64_t *protos, uint8_t offset,
    uint8_t *b0_out, uint8_t *b1_out
) {
    int32_t s0 = -1, s1 = -1;
    int32_t i0 = 0, i1 = 1;
    for (int32_t k = 0; k < 32; k++) {
        const uint64_t *p = protos + (size_t)k * 4u;
        int32_t ov = popcnt64(mask[0] & p[0]) + popcnt64(mask[1] & p[1])
                   + popcnt64(mask[2] & p[2]) + popcnt64(mask[3] & p[3]);
        if (ov > s0) {
            s1 = s0; i1 = i0;
            s0 = ov; i0 = k;
        } else if (ov > s1) {
            s1 = ov; i1 = k;
        }
    }
    *b0_out = (uint8_t)(offset + i0);
    *b1_out = (uint8_t)(offset + i1);
}

static inline uint8_t match_proto15_top1(
    const uint64_t mask[4], const uint64_t *protos, uint8_t offset
) {
    if ((mask[0] | mask[1] | mask[2] | mask[3]) == 0ULL) return (uint8_t)(offset + 15u);
    int32_t s0 = -1, i0 = 0;
    for (int32_t k = 0; k < 15; k++) {
        const uint64_t *p = protos + (size_t)k * 4u;
        int32_t ov = popcnt64(mask[0] & p[0]) + popcnt64(mask[1] & p[1])
                   + popcnt64(mask[2] & p[2]) + popcnt64(mask[3] & p[3]);
        if (ov > s0) { s0 = ov; i0 = k; }
    }
    return (uint8_t)(offset + i0);
}

/* Compute exact dynamic L2 Stage-2 base keys (bits 0..7 zero for `| ck`) from L1 latent state + w1/w2 */
static inline int32_t build_dyn_wtop_bkeys(
    uint8_t w1, uint8_t w2, uint8_t dyn1, uint8_t zA0, uint8_t zB0,
    uint8_t zA0_prev, uint8_t rtop0, int32_t mode_mask, uint64_t out_bkeys[6]
) {
    int32_t cnt = 0;
    uint64_t u_w1 = (uint64_t)(w1 & 63u);
    uint64_t u_w2 = (uint64_t)(w2 & 63u);
    uint64_t u_d1 = (uint64_t)(dyn1 & 15u);
    uint64_t u_za = (uint64_t)(zA0 & 31u);
    uint64_t u_zb = (uint64_t)((zB0 - 32u) & 31u);
    /* Group 1 (Same-Step Stage-2 Winner Interactions) */
    out_bkeys[cnt++] = (41ULL << 56) | (u_w1 << 14) | (u_w2 << 8);
    out_bkeys[cnt++] = (42ULL << 56) | (u_w1 << 14) | (u_d1 << 8);
    out_bkeys[cnt++] = (43ULL << 56) | (u_w1 << 14) | (u_za << 8);
    out_bkeys[cnt++] = (44ULL << 56) | (u_w1 << 14) | (u_zb << 8);
    /* Group 2 (Temporal Stage-2 Winner x Prev Latent) */
    if ((mode_mask & 2) && zA0_prev < 32u) {
        out_bkeys[cnt++] = (45ULL << 56) | (u_w1 << 14) | ((uint64_t)(zA0_prev & 31u) << 8);
    }
    /* Group 3 (Rolling Clause-Level Latent x Stage-2 Winner) */
    if ((mode_mask & 4) && rtop0 < 80u) {
        out_bkeys[cnt++] = (46ULL << 56) | (u_w1 << 15) | ((uint64_t)rtop0 << 8);
    }
    return cnt;
}

/* ======================================================================================
 * 2. FROZEN LAYER-1 PASS & BITMASK / LATENT-STAT EXTRACTION (BIT-EXACT WITH v19!)
 * ====================================================================================== */

void extract_l1_pass_and_masks_c(
    int32_t         N,
    int32_t         V,
    int32_t         C_cls,
    int32_t         K_cls_max,
    int32_t         K_wrd_max,
    int32_t         K_p2c_max,
    int32_t         K_p2w_max,
    int32_t         E_max,
    int32_t         is_sparse,
    int32_t         has_p2,
    const uint16_t *ids,
    const uint8_t  *mh_bits,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const uint8_t  *cid_is_local,  /* [n_C_cls]: 1 if Tier in {1,2,6}, else 0 */
    const uint32_t *cls_cids,
    const uint8_t  *cls_ccnt,
    const uint32_t *wrd_true_cids,
    const uint8_t  *wrd_true_ccnt,
    const uint32_t *p2c_cids,
    const uint8_t  *p2c_ccnt,
    const uint32_t *p2w_true_cids,
    const uint8_t  *p2w_true_ccnt,
    const uint8_t  *st_bits,
    const uint8_t  *st_cnt,
    const uint16_t *e_tok,
    const uint8_t  *e_ch,
    const uint8_t  *e_cnt,
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
    const uint16_t *log2_q16_lut,
    /* Dense int8 L1 */
    const int8_t   *W_cls_i8,
    const int8_t   *W_mh1_i8,
    const int8_t   *W_cls_st_i8,
    const int8_t   *W_p2_cls_i8,
    const int8_t   *W_wrd_i8,
    const uint64_t *wrd_row_off,
    const int8_t   *W_mh2_i8,
    const int8_t   *W_wrd_st_i8,
    const int8_t   *W_p2_wrd_i8,
    const uint64_t *p2w_row_off,
    /* Sparse CSR int8 L1 */
    const uint32_t *c_rp,   const uint8_t *c_ci,   const int8_t *c_vi8,
    const uint32_t *mh1_rp, const uint8_t *mh1_ci, const int8_t *mh1_vi8,
    const uint32_t *cs_rp,  const uint8_t *cs_ci,  const int8_t *cs_vi8,
    const uint32_t *p2c_rp, const uint8_t *p2c_ci, const int8_t *p2c_vi8,
    const uint32_t *w_rp,   const uint8_t *w_ci,   const int8_t *w_vi8,
    const uint32_t *mh2_rp, const uint8_t *mh2_ci, const int8_t *mh2_vi8,
    const uint32_t *ws_rp,  const uint8_t *ws_ci,  const int8_t *ws_vi8,
    const uint32_t *p2w_rp, const uint8_t *p2w_ci, const int8_t *p2w_vi8,
    const int32_t  *bias_cls,
    const int32_t  *w_echo_cls,
    const int32_t  *bias_wrd,
    const int32_t  *w_echo_wrd,
    /* Outputs */
    int16_t        *out_base_cls,   /* [N * 256] (nullable if only masks wanted) */
    int16_t        *out_base_wrd,   /* [total_wrd] (nullable) */
    const uint32_t *out_wrd_off,    /* [N + 1] */
    uint16_t       *out_surp1,      /* [N] */
    uint16_t       *out_surp2,      /* [N] */
    uint64_t       *out_mask_full,  /* [N * 4] */
    uint64_t       *out_mask_ctx,   /* [N * 4] */
    uint64_t       *out_mask_p2,    /* [N * 4] */
    uint8_t        *out_p_top,      /* [N * 4] -> p1, p2, q1, q2 */
    uint8_t        *out_dyn,        /* [N * 2] -> dyn1, dyn2 */
    uint8_t        *out_w_top       /* [N * 2] -> w1_top, w2_top on true class */
) {
    int32_t sc_c[256], sc_ctx[256], sc_p2[256], prev_sc_c[256];
    int32_t sc_w[256];
    uint16_t mh_rows[24];
    uint8_t surp_hist = 0u;
    memset(prev_sc_c, 0, sizeof(prev_sc_c));

    for (int32_t idx = 0; idx < N; idx++) {
        uint16_t y_tok = ids[idx];
        int32_t y_c = (int32_t)tok_to_cls[y_tok];
        int32_t y_m = (int32_t)tok_to_loc[y_tok];
        uint16_t true_coff = cls_off[y_c];
        int32_t true_Mc = (int32_t)(cls_off[y_c + 1] - true_coff);

        /* Causal predictive-coding surprise on ids[idx - 1] using prev_sc_c (strictly <= idx-1!) */
        uint8_t prev_surp_bin = 0u;
        if (idx >= 2) {
            int32_t c_prev = (int32_t)tok_to_cls[ids[idx - 1]];
            int32_t s_prev = prev_sc_c[c_prev];
            int32_t rank = 0;
            for (int32_t c = 0; c < C_cls; c++) if (prev_sc_c[c] > s_prev) rank++;
            if (rank == 0) prev_surp_bin = 0u;
            else if (rank <= 3) prev_surp_bin = 1u;
            else if (rank <= 15) prev_surp_bin = 2u;
            else prev_surp_bin = 3u;
            surp_hist = (uint8_t)(((surp_hist << 1) | ((rank >= 4) ? 1u : 0u)) & 0x0Fu);
        } else {
            surp_hist = 0u;
        }
        uint8_t streak = (uint8_t)popcnt64((uint64_t)surp_hist);
        if (streak > 3u) streak = 3u;

        if (idx == 0) {
            memcpy(sc_c, bias_cls, (size_t)C_cls * sizeof(int32_t));
            memset(sc_ctx, 0, (size_t)C_cls * sizeof(int32_t));
            memset(sc_p2, 0, (size_t)C_cls * sizeof(int32_t));
            if (out_base_cls != NULL) {
                int16_t *dst = out_base_cls;
                for (int32_t c = 0; c < C_cls; c++) dst[c] = clamp_i16(sc_c[c], -32000, 32000);
            }
            if (out_base_wrd != NULL) {
                int16_t *dw = out_base_wrd + out_wrd_off[0];
                for (int32_t m = 0; m < true_Mc; m++) dw[m] = (true_Mc == 1) ? 0 : clamp_i16(bias_wrd[true_coff + m], -32000, 32000);
            }
            out_surp1[0] = 0u;
            out_surp2[0] = 0u;
            uint8_t p4[4]; int32_t s0, s1;
            topk_bitmask_256(sc_c, 24, 0, out_mask_full, p4, &s0, &s1);
            memset(out_mask_ctx, 0, 4u * sizeof(uint64_t));
            memset(out_mask_p2, 0, 4u * sizeof(uint64_t));
            out_p_top[0] = p4[0]; out_p_top[1] = p4[1]; out_p_top[2] = p4[0]; out_p_top[3] = p4[1];
            out_dyn[0] = 0u; out_dyn[1] = 0u;
            out_w_top[0] = 0u; out_w_top[1] = 0u;
            memcpy(prev_sc_c, sc_c, (size_t)C_cls * sizeof(int32_t));
            continue;
        }

        int32_t n_mh = gather_mh_rows_v24(idx, ids, mh_bits, mh_rows);
        uint8_t sc = st_cnt[idx];
        const uint8_t *sbits = st_bits + (size_t)idx * 12u;
        uint8_t ec = e_cnt[idx];
        const uint16_t *et = e_tok + (size_t)idx * (size_t)E_max;
        const uint8_t  *ech = e_ch + (size_t)idx * (size_t)E_max;

        memcpy(sc_c, bias_cls, (size_t)C_cls * sizeof(int32_t));
        memset(sc_ctx, 0, (size_t)C_cls * sizeof(int32_t));
        memset(sc_p2, 0, (size_t)C_cls * sizeof(int32_t));

        uint8_t kc = cls_ccnt[idx];
        const uint32_t *crow = cls_cids + (size_t)idx * (size_t)K_cls_max;
        uint8_t kp2c = (has_p2 && p2c_ccnt != NULL) ? p2c_ccnt[idx] : 0u;
        const uint32_t *p2row = (kp2c > 0) ? (p2c_cids + (size_t)idx * (size_t)K_p2c_max) : NULL;

        if (!is_sparse) {
            for (uint8_t j = 0; j < kc; j++) {
                uint32_t cid = crow[j];
                const int8_t *wrow = W_cls_i8 + (size_t)cid * (size_t)C_cls;
                if (cid_is_local[cid]) {
                    for (int32_t c = 0; c < C_cls; c++) sc_c[c] += ((int32_t)wrow[c]) << 2;
                } else {
                    for (int32_t c = 0; c < C_cls; c++) {
                        int32_t v = ((int32_t)wrow[c]) << 2;
                        sc_c[c] += v; sc_ctx[c] += v;
                    }
                }
            }
            for (int32_t j = 0; j < n_mh; j++) {
                const int8_t *mrow = W_mh1_i8 + (size_t)mh_rows[j] * (size_t)C_cls;
                for (int32_t c = 0; c < C_cls; c++) { int32_t v = (int32_t)mrow[c]; sc_c[c] += v; sc_ctx[c] += v; }
            }
            for (uint8_t j = 0; j < sc; j++) {
                const int8_t *srow = W_cls_st_i8 + (size_t)sbits[j] * (size_t)C_cls;
                for (int32_t c = 0; c < C_cls; c++) { int32_t v = ((int32_t)srow[c]) << 1; sc_c[c] += v; sc_ctx[c] += v; }
            }
            for (uint8_t j = 0; j < kp2c; j++) {
                const int8_t *wrow = W_p2_cls_i8 + (size_t)p2row[j] * (size_t)C_cls;
                for (int32_t c = 0; c < C_cls; c++) { int32_t v = ((int32_t)wrow[c]) << 1; sc_c[c] += v; sc_ctx[c] += v; sc_p2[c] += v; }
            }
        } else {
            for (uint8_t j = 0; j < kc; j++) {
                uint32_t cid = crow[j];
                if (cid_is_local[cid]) {
                    for (uint32_t p = c_rp[cid], p1 = c_rp[cid + 1]; p < p1; p++)
                        sc_c[c_ci[p]] += ((int32_t)c_vi8[p]) << 2;
                } else {
                    for (uint32_t p = c_rp[cid], p1 = c_rp[cid + 1]; p < p1; p++) {
                        uint8_t col = c_ci[p];
                        int32_t v = ((int32_t)c_vi8[p]) << 2;
                        sc_c[col] += v; sc_ctx[col] += v;
                    }
                }
            }
            for (int32_t j = 0; j < n_mh; j++) {
                uint32_t mid = mh_rows[j];
                for (uint32_t p = mh1_rp[mid], p1 = mh1_rp[mid + 1]; p < p1; p++) {
                    uint8_t col = mh1_ci[p];
                    int32_t v = (int32_t)mh1_vi8[p];
                    sc_c[col] += v; sc_ctx[col] += v;
                }
            }
            for (uint8_t j = 0; j < sc; j++) {
                uint32_t sb = sbits[j];
                for (uint32_t p = cs_rp[sb], p1 = cs_rp[sb + 1]; p < p1; p++) {
                    uint8_t col = cs_ci[p];
                    int32_t v = ((int32_t)cs_vi8[p]) << 1;
                    sc_c[col] += v; sc_ctx[col] += v;
                }
            }
            for (uint8_t j = 0; j < kp2c; j++) {
                uint32_t pid = p2row[j];
                for (uint32_t p = p2c_rp[pid], p1 = p2c_rp[pid + 1]; p < p1; p++) {
                    uint8_t col = p2c_ci[p];
                    int32_t v = ((int32_t)p2c_vi8[p]) << 1;
                    sc_c[col] += v; sc_ctx[col] += v; sc_p2[col] += v;
                }
            }
        }

        uint8_t cls_seen_ch[32], cls_e_list[32];
        int32_t n_cls_e = 0;
        for (uint8_t j = 0; j < ec; j++) {
            uint8_t cc = tok_to_cls[et[j]], ch = ech[j];
            int found = 0;
            for (int32_t u = 0; u < n_cls_e; u++) {
                if (cls_e_list[u] == cc) { if (ch < cls_seen_ch[u]) cls_seen_ch[u] = ch; found = 1; break; }
            }
            if (!found && n_cls_e < 32) { cls_e_list[n_cls_e] = cc; cls_seen_ch[n_cls_e] = ch; n_cls_e++; }
        }
        for (int32_t u = 0; u < n_cls_e; u++) {
            int32_t v = w_echo_cls[cls_seen_ch[u]];
            sc_c[cls_e_list[u]] += v;
            sc_ctx[cls_e_list[u]] += v;
        }

        if (out_base_cls != NULL) {
            int16_t *dst = out_base_cls + (size_t)idx * (size_t)C_cls;
            for (int32_t c = 0; c < C_cls; c++) dst[c] = clamp_i16(sc_c[c], -32000, 32000);
        }
        out_surp1[idx] = compute_surp_cbits(sc_c, C_cls, y_c, exp_lut, exp_lut_len, log2_q16_lut);

        uint8_t p4[4], q4[4];
        int32_t s0 = 0, s1 = 0, qs0 = 0, qs1 = 0;
        topk_bitmask_256(sc_c,   24, 0, out_mask_full + (size_t)idx * 4u, p4, &s0, &s1);
        topk_bitmask_256(sc_ctx, 24, 0, out_mask_ctx  + (size_t)idx * 4u, q4, &qs0, &qs1);
        topk_bitmask_256(sc_p2,  16, 1, out_mask_p2   + (size_t)idx * 4u, NULL, NULL, NULL);

        int32_t margin = s0 - s1;
        uint8_t margin_bin = (margin < 48) ? 0u : ((margin < 128) ? 1u : ((margin < 256) ? 2u : 3u));
        uint8_t conflict_bin = 3u;
        if (p4[0] == q4[0]) conflict_bin = 0u;
        else if (p4[0] == q4[1] || p4[0] == q4[2] || p4[0] == q4[3]) conflict_bin = 1u;
        else if (q4[0] == p4[1] || q4[0] == p4[2] || q4[0] == p4[3]) conflict_bin = 2u;

        uint8_t *pt = out_p_top + (size_t)idx * 4u;
        pt[0] = p4[0]; pt[1] = p4[1]; pt[2] = q4[0]; pt[3] = q4[1];
        uint8_t *dy = out_dyn + (size_t)idx * 2u;
        dy[0] = (uint8_t)((prev_surp_bin << 2) | margin_bin);
        dy[1] = (uint8_t)((conflict_bin << 2) | streak);

        memcpy(prev_sc_c, sc_c, (size_t)C_cls * sizeof(int32_t));

        /* Stage 2 true-class score */
        uint8_t *wt = out_w_top + (size_t)idx * 2u;
        if (true_Mc == 1) {
            if (out_base_wrd != NULL) out_base_wrd[out_wrd_off[idx]] = 0;
            out_surp2[idx] = 0u;
            wt[0] = 0u; wt[1] = 0u;
        } else {
            memcpy(sc_w, bias_wrd + true_coff, (size_t)true_Mc * sizeof(int32_t));
            uint8_t kw = wrd_true_ccnt[idx];
            const uint32_t *wrow_ids = wrd_true_cids + (size_t)idx * (size_t)K_wrd_max;
            for (uint8_t j = 0; j < kw; j++) {
                uint32_t wid = wrow_ids[j];
                if (!is_sparse) {
                    const int8_t *rptr = W_wrd_i8 + wrd_row_off[wid];
                    for (int32_t m = 0; m < true_Mc; m++) sc_w[m] += ((int32_t)rptr[m]) << 2;
                } else {
                    for (uint32_t p = w_rp[wid], p1 = w_rp[wid + 1]; p < p1; p++) sc_w[w_ci[p]] += ((int32_t)w_vi8[p]) << 2;
                }
            }
            for (int32_t j = 0; j < n_mh; j++) {
                if (!is_sparse) {
                    const int8_t *mrow = W_mh2_i8 + (size_t)mh_rows[j] * (size_t)V + true_coff;
                    for (int32_t m = 0; m < true_Mc; m++) sc_w[m] += (int32_t)mrow[m];
                } else {
                    uint32_t mrow_id = (uint32_t)mh_rows[j] * (uint32_t)C_cls + (uint32_t)y_c;
                    for (uint32_t p = mh2_rp[mrow_id], p1 = mh2_rp[mrow_id + 1]; p < p1; p++) sc_w[mh2_ci[p]] += (int32_t)mh2_vi8[p];
                }
            }
            for (uint8_t j = 0; j < sc; j++) {
                if (!is_sparse) {
                    const int8_t *srow = W_wrd_st_i8 + (size_t)sbits[j] * (size_t)V + true_coff;
                    for (int32_t m = 0; m < true_Mc; m++) sc_w[m] += ((int32_t)srow[m]) << 1;
                } else {
                    uint32_t srow_id = (uint32_t)sbits[j] * (uint32_t)C_cls + (uint32_t)y_c;
                    for (uint32_t p = ws_rp[srow_id], p1 = ws_rp[srow_id + 1]; p < p1; p++) sc_w[ws_ci[p]] += ((int32_t)ws_vi8[p]) << 1;
                }
            }
            uint8_t kp2w = (has_p2 && p2w_true_ccnt != NULL) ? p2w_true_ccnt[idx] : 0u;
            const uint32_t *p2w_ids = (kp2w > 0) ? (p2w_true_cids + (size_t)idx * (size_t)K_p2w_max) : NULL;
            for (uint8_t j = 0; j < kp2w; j++) {
                uint32_t pid = p2w_ids[j];
                if (!is_sparse) {
                    const int8_t *rptr = W_p2_wrd_i8 + p2w_row_off[pid];
                    for (int32_t m = 0; m < true_Mc; m++) sc_w[m] += ((int32_t)rptr[m]) << 1;
                } else {
                    for (uint32_t p = p2w_rp[pid], p1 = p2w_rp[pid + 1]; p < p1; p++) sc_w[p2w_ci[p]] += ((int32_t)p2w_vi8[p]) << 1;
                }
            }
            for (uint8_t j = 0; j < ec; j++) {
                if ((int32_t)tok_to_cls[et[j]] == y_c) sc_w[tok_to_loc[et[j]]] += w_echo_wrd[ech[j]];
            }
            if (out_base_wrd != NULL) {
                int16_t *dw = out_base_wrd + out_wrd_off[idx];
                for (int32_t m = 0; m < true_Mc; m++) dw[m] = clamp_i16(sc_w[m], -32000, 32000);
            }
            out_surp2[idx] = compute_surp_cbits(sc_w, true_Mc, y_m, exp_lut, exp_lut_len, log2_q16_lut);
            top2_local_wrd(sc_w, true_Mc, &wt[0], &wt[1]);
        }
    }
}

/* ======================================================================================
 * 3. PURE-INTEGER POPCOUNT 128-BIT K-HOT LATENT ENCODER + 48-STEP ROLLING LATENT STATE
 * ====================================================================================== */

void encode_l1_latents_and_roll_c(
    int32_t         N,
    const uint64_t *mask_full,    /* [N * 4] */
    const uint64_t *mask_ctx,     /* [N * 4] */
    const uint64_t *mask_p2,      /* [N * 4] */
    const uint8_t  *p_top,        /* [N * 4] -> p1, p2, q1, q2 */
    const uint8_t  *dyn,          /* [N * 2] -> dyn1, dyn2 */
    const uint64_t *proto_A,      /* [32 * 4] */
    const uint64_t *proto_B,      /* [32 * 4] */
    const uint64_t *proto_Dsplit, /* [15 * 4] */
    const uint8_t  *macro_role16, /* [256] -> 0..15 */
    uint8_t        *out_z,        /* [N * 8] -> 8 active bits in 0..127 */
    uint8_t        *out_z_roll,   /* [N * 6] -> up to 6 active rolling bits in 0..79 */
    uint8_t        *out_z_rcnt,   /* [N] */
    uint8_t        *out_z_rtop    /* [N * 2] -> top-2 rolling bits (80 = none) */
) {
    uint8_t ring[48][5];
    memset(ring, 255, sizeof(ring));
    int16_t cnt[80];
    memset(cnt, 0, sizeof(cnt));

    for (int32_t t = 0; t < N; t++) {
        uint8_t *zt = out_z + (size_t)t * 8u;
        const uint8_t *pt = p_top + (size_t)t * 4u;
        const uint8_t *dy = dyn + (size_t)t * 2u;

        /* 1. Compute rolling state Z_roll[t] from STRICTLY past z[t-48..t-1] */
        uint8_t *rr = out_z_roll + (size_t)t * 6u;
        uint8_t *rt = out_z_rtop + (size_t)t * 2u;
        int32_t best_b[6] = {-1, -1, -1, -1, -1, -1};
        int32_t best_c[6] = {1, 1, 1, 1, 1, 1}; /* require count >= 2 */
        for (int32_t b = 0; b < 80; b++) {
            int32_t c = cnt[b];
            if (c <= best_c[5]) continue;
            int32_t pos = 5;
            while (pos > 0 && c > best_c[pos - 1]) {
                best_c[pos] = best_c[pos - 1];
                best_b[pos] = best_b[pos - 1];
                pos--;
            }
            best_c[pos] = c;
            best_b[pos] = b;
        }
        uint8_t rcnt = 0u;
        for (int32_t k = 0; k < 6; k++) {
            if (best_b[k] >= 0) rr[rcnt++] = (uint8_t)best_b[k];
        }
        out_z_rcnt[t] = rcnt;
        rt[0] = (best_b[0] >= 0) ? (uint8_t)best_b[0] : 80u;
        rt[1] = (best_b[1] >= 0) ? (uint8_t)best_b[1] : 80u;

        /* 2. Emit 8-hot 128-bit L1 latent code z[t] */
        match_proto32_top2(mask_full + (size_t)t * 4u, proto_A, 0u, &zt[0], &zt[1]);
        match_proto32_top2(mask_ctx  + (size_t)t * 4u, proto_B, 32u, &zt[2], &zt[3]);
        zt[4] = (uint8_t)(64u + (dy[0] & 15u));
        zt[5] = (uint8_t)(80u + (dy[1] & 15u));
        zt[6] = (uint8_t)(96u + (macro_role16[pt[0]] & 15u));
        zt[7] = match_proto15_top1(mask_p2 + (size_t)t * 4u, proto_Dsplit, 112u);

        /* 3. Push z[t] semantic/contextual/split bits into 48-step ring for t+1..t+48 */
        int32_t slot = t % 48;
        for (int32_t k = 0; k < 5; k++) {
            uint8_t ob = ring[slot][k];
            if (ob < 80u && cnt[ob] > 0) cnt[ob]--;
        }
        uint8_t nb[5];
        nb[0] = zt[0]; /* 0..31 */
        nb[1] = zt[1]; /* 0..31 */
        nb[2] = zt[2]; /* 32..63 */
        nb[3] = zt[3]; /* 32..63 */
        nb[4] = (zt[7] < 127u) ? (uint8_t)(64u + (zt[7] - 112u)) : 255u; /* 64..78 */
        for (int32_t k = 0; k < 5; k++) {
            ring[slot][k] = nb[k];
            if (nb[k] < 80u) cnt[nb[k]]++;
        }
    }
}

/* Gather L2 positional + rolling latent row IDs into [0..591] respecting mode_mask */
static inline int32_t gather_l2_pos_rows(
    int32_t idx, int32_t mode_mask,
    const uint8_t *z_all, const uint8_t *z_roll, const uint8_t *z_rcnt,
    uint16_t *out_rows
) {
    if (z_all == NULL || (mode_mask & 7) == 0) return 0;
    int32_t cnt = 0;
    /* Current z[t] -> rows 0..127 */
    if (mode_mask & 1) {
        const uint8_t *z0 = z_all + (size_t)idx * 8u;
        for (int k = 0; k < 8; k++) out_rows[cnt++] = (uint16_t)z0[k];
    }

    if (mode_mask & 2) {
        if (idx >= 1) {
            const uint8_t *z1 = z_all + (size_t)(idx - 1) * 8u;
            for (int k = 0; k < 8; k++) out_rows[cnt++] = (uint16_t)(128u + z1[k]);
        }
        if (idx >= 2) {
            const uint8_t *z2 = z_all + (size_t)(idx - 2) * 8u;
            for (int k = 0; k < 8; k++) out_rows[cnt++] = (uint16_t)(256u + z2[k]);
        }
        if (idx >= 3) {
            const uint8_t *z3 = z_all + (size_t)(idx - 3) * 8u;
            for (int k = 0; k < 4; k++) out_rows[cnt++] = (uint16_t)(384u + z3[k]); /* Subspace A+B: 0..63 */
        }
        if (idx >= 4) {
            const uint8_t *z4 = z_all + (size_t)(idx - 4) * 8u;
            for (int k = 0; k < 4; k++) out_rows[cnt++] = (uint16_t)(448u + z4[k]); /* Subspace A+B: 0..63 */
        }
    }
    if (mode_mask & 4) {
        uint8_t rc = z_rcnt[idx];
        const uint8_t *rr = z_roll + (size_t)idx * 6u;
        for (uint8_t k = 0; k < rc; k++) out_rows[cnt++] = (uint16_t)(512u + rr[k]);
    }
    return cnt;
}

/* Gather Flat Surface-Residual dense rows into [0..772] (640 MH + 133 Doc State) */
static inline int32_t gather_flat_pos_rows(
    int32_t idx, const uint16_t *ids, const uint8_t *mh_bits,
    const uint8_t *st_bits, const uint8_t *st_cnt, uint16_t *out_rows
) {
    int32_t cnt = gather_mh_rows_v24(idx, ids, mh_bits, out_rows);
    uint8_t sc = st_cnt[idx];
    const uint8_t *sb = st_bits + (size_t)idx * 12u;
    for (uint8_t k = 0; k < sc; k++) out_rows[cnt++] = (uint16_t)(640u + sb[k]);
    return cnt;
}

/* ======================================================================================
 * 4. SYMMETRIC PURE-INTEGER BOLTZMANN RESIDUAL TRAINER (USED BY BOTH L2 & FLAT CONTROL!)
 * ====================================================================================== */

void train_residual_dense_epoch_c(
    int32_t         N,
    int32_t         V,
    int32_t         C_cls,
    int32_t         K_c1_max,
    int32_t         K_c2_max,
    int32_t         use_base_l1,   /* 1 = residual on Frozen L1, 0 = Pure L2-Only */
    int32_t         is_flat_ctrl,  /* 0 = Vertical L2 latents, 1 = Flat Surface Control */
    int32_t         mode_mask,     /* L2 only: 1=SameStep, 3=Temporal, 7=Full */
    const uint32_t *perm,
    const uint16_t *ids,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    /* Base Frozen L1 int16 caches (nullable if use_base_l1 == 0) */
    const int16_t  *base_cls,      /* [N * 256] */
    const int16_t  *base_wrd,      /* [total_wrd] */
    const uint32_t *base_wrd_off,  /* [N + 1] */
    /* Latent inputs (if is_flat_ctrl == 0) */
    const uint8_t  *z_all,         /* [N * 8] */
    const uint8_t  *z_roll,        /* [N * 6] */
    const uint8_t  *z_rcnt,        /* [N] */
    /* Surface inputs (if is_flat_ctrl == 1) */
    const uint8_t  *mh_bits,
    const uint8_t  *st_bits,
    const uint8_t  *st_cnt,
    /* Recruited conjunction IDs */
    const uint32_t *c1_cids,       /* [N * K_c1_max] */
    const uint8_t  *c1_ccnt,       /* [N] */
    const uint32_t *c2_cids,       /* [N * K_c2_max] */
    const uint8_t  *c2_ccnt,       /* [N] */
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
    /* Trainable int16 weights */
    int16_t        *W_pos1,        /* [n_pos * 256] (0.25x scale -> >> 2) */
    int16_t        *W_c1,          /* [n_C1 * 256]  (0.50x scale -> >> 1) */
    int32_t        *bias_cls_res,  /* [256] (updated only if update_bias != 0) */
    int16_t        *W_pos2,        /* [n_pos * V]   (0.25x scale -> >> 2) */
    int16_t        *W_c2,          /* [total_c2]    (0.50x scale -> >> 1) */
    const uint64_t *c2_row_off,    /* [n_C2 + 1] */
    int32_t        *bias_wrd_res,  /* [V] */
    int32_t         update_bias,
    int32_t         step_pos,
    int32_t         step_c1,
    int32_t         step_c2,
    int32_t         w_clamp,
    uint64_t        seed
) {
    int32_t sc_cls[256], pos_acc[256], c_acc[256], q_cls[256], neg_cls[256];
    int32_t sc_wrd[256], q_wrd[256], neg_wrd[256];
    uint16_t prows[64];
    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;
    int32_t lut_max = exp_lut_len - 1;
    int32_t pos_sh  = (mode_mask & 16) ? 3 : 2;
    int32_t conj_sh = (mode_mask & 16) ? 2 : 1;

    for (int32_t si = 0; si < N; si++) {
        int32_t idx = (int32_t)perm[si];
        if (idx == 0) continue;

        uint16_t y_tok = ids[idx];
        int32_t y_c = (int32_t)tok_to_cls[y_tok];
        int32_t y_m = (int32_t)tok_to_loc[y_tok];
        uint16_t c_off = cls_off[y_c];
        int32_t M_c = (int32_t)(cls_off[y_c + 1] - c_off);

        int32_t n_pos = is_flat_ctrl
            ? gather_flat_pos_rows(idx, ids, mh_bits, st_bits, st_cnt, prows)
            : gather_l2_pos_rows(idx, mode_mask, z_all, z_roll, z_rcnt, prows);

        /* ==================== STAGE 1 ==================== */
        if (use_base_l1) {
            const int16_t *bc = base_cls + (size_t)idx * (size_t)C_cls;
            for (int32_t c = 0; c < C_cls; c++) sc_cls[c] = (int32_t)bc[c] + bias_cls_res[c];
        } else {
            memcpy(sc_cls, bias_cls_res, (size_t)C_cls * sizeof(int32_t));
        }

        if (n_pos > 0) {
            memset(pos_acc, 0, (size_t)C_cls * sizeof(int32_t));
            for (int32_t j = 0; j < n_pos; j++) {
                const int16_t *wrow = W_pos1 + (size_t)prows[j] * (size_t)C_cls;
                for (int32_t c = 0; c < C_cls; c++) pos_acc[c] += (int32_t)wrow[c];
            }
            for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += (pos_acc[c] >> pos_sh);
        }

        uint8_t kc1 = (c1_ccnt != NULL) ? c1_ccnt[idx] : 0u;
        const uint32_t *c1row = (kc1 > 0) ? (c1_cids + (size_t)idx * (size_t)K_c1_max) : NULL;
        if (kc1 > 0) {
            memset(c_acc, 0, (size_t)C_cls * sizeof(int32_t));
            for (uint8_t j = 0; j < kc1; j++) {
                const int16_t *wrow = W_c1 + (size_t)c1row[j] * (size_t)C_cls;
                for (int32_t c = 0; c < C_cls; c++) c_acc[c] += (int32_t)wrow[c];
            }
            for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += (c_acc[c] >> conj_sh);
        }

        int32_t s_max = sc_cls[0];
        for (int32_t c = 1; c < C_cls; c++) if (sc_cls[c] > s_max) s_max = sc_cls[c];
        uint64_t tot = 0ULL;
        for (int32_t c = 0; c < C_cls; c++) {
            int32_t g = s_max - sc_cls[c]; if (g > lut_max) g = lut_max;
            q_cls[c] = exp_lut[g]; tot += (uint64_t)q_cls[c];
        }
        if (tot > 0ULL) {
            int32_t n_neg = 0; int do_pos = 0; int32_t c = 0;
            while (c < C_cls) {
                uint64_t r64 = xorshift64star(&rng);
                int32_t lim = (c + 4 <= C_cls) ? (c + 4) : C_cls;
                for (; c < lim; c++) {
                    uint64_t r16 = r64 & 65535ULL; r64 >>= 16;
                    uint64_t lhs = r16 * tot, rhs = ((uint64_t)(uint32_t)q_cls[c]) << 16;
                    if (c == y_c) { if (lhs >= rhs) do_pos = 1; }
                    else if (lhs < rhs) { neg_cls[n_neg++] = c; }
                }
            }
            if (do_pos || n_neg > 0) {
                if (update_bias) {
                    if (do_pos) bias_cls_res[y_c] = clamp_i32(bias_cls_res[y_c] + step_pos, -1024, 1024);
                    for (int32_t ni = 0; ni < n_neg; ni++) {
                        int32_t c0 = neg_cls[ni];
                        bias_cls_res[c0] = clamp_i32(bias_cls_res[c0] - step_pos, -1024, 1024);
                    }
                }
                if (step_pos > 0) {
                    for (int32_t j = 0; j < n_pos; j++) {
                        int16_t *wrow = W_pos1 + (size_t)prows[j] * (size_t)C_cls;
                        if (do_pos) wrow[y_c] = clamp_i16((int32_t)wrow[y_c] + step_pos, -w_clamp, w_clamp);
                        for (int32_t ni = 0; ni < n_neg; ni++) {
                            int32_t c0 = neg_cls[ni];
                            wrow[c0] = clamp_i16((int32_t)wrow[c0] - step_pos, -w_clamp, w_clamp);
                        }
                    }
                }
                if (step_c1 > 0 && kc1 > 0) {
                    for (uint8_t j = 0; j < kc1; j++) {
                        int16_t *wrow = W_c1 + (size_t)c1row[j] * (size_t)C_cls;
                        if (do_pos) wrow[y_c] = clamp_i16((int32_t)wrow[y_c] + step_c1, -w_clamp, w_clamp);
                        for (int32_t ni = 0; ni < n_neg; ni++) {
                            int32_t c0 = neg_cls[ni];
                            wrow[c0] = clamp_i16((int32_t)wrow[c0] - step_c1, -w_clamp, w_clamp);
                        }
                    }
                }
            }
        }

        /* ==================== STAGE 2 ==================== */
        if (M_c <= 1) continue;
        if (use_base_l1) {
            const int16_t *bw = base_wrd + base_wrd_off[idx];
            for (int32_t m = 0; m < M_c; m++) sc_wrd[m] = (int32_t)bw[m] + bias_wrd_res[c_off + m];
        } else {
            memcpy(sc_wrd, bias_wrd_res + c_off, (size_t)M_c * sizeof(int32_t));
        }

        if (n_pos > 0) {
            memset(pos_acc, 0, (size_t)M_c * sizeof(int32_t));
            for (int32_t j = 0; j < n_pos; j++) {
                const int16_t *mrow = W_pos2 + (size_t)prows[j] * (size_t)V + c_off;
                for (int32_t m = 0; m < M_c; m++) pos_acc[m] += (int32_t)mrow[m];
            }
            for (int32_t m = 0; m < M_c; m++) sc_wrd[m] += (pos_acc[m] >> pos_sh);
        }

        uint8_t kc2 = (c2_ccnt != NULL) ? c2_ccnt[idx] : 0u;
        const uint32_t *c2row = (kc2 > 0) ? (c2_cids + (size_t)idx * (size_t)K_c2_max) : NULL;
        if (kc2 > 0) {
            memset(c_acc, 0, (size_t)M_c * sizeof(int32_t));
            for (uint8_t j = 0; j < kc2; j++) {
                const int16_t *rptr = W_c2 + c2_row_off[c2row[j]];
                for (int32_t m = 0; m < M_c; m++) c_acc[m] += (int32_t)rptr[m];
            }
            for (int32_t m = 0; m < M_c; m++) sc_wrd[m] += (c_acc[m] >> conj_sh);
        }

        int32_t wm_max = sc_wrd[0];
        for (int32_t m = 1; m < M_c; m++) if (sc_wrd[m] > wm_max) wm_max = sc_wrd[m];
        uint64_t wtot = 0ULL;
        for (int32_t m = 0; m < M_c; m++) {
            int32_t g = wm_max - sc_wrd[m]; if (g > lut_max) g = lut_max;
            q_wrd[m] = exp_lut[g]; wtot += (uint64_t)q_wrd[m];
        }
        if (wtot == 0ULL) continue;

        int32_t wn_neg = 0; int w_do_pos = 0; int32_t m = 0;
        while (m < M_c) {
            uint64_t r64 = xorshift64star(&rng);
            int32_t lim = (m + 4 <= M_c) ? (m + 4) : M_c;
            for (; m < lim; m++) {
                uint64_t r16 = r64 & 65535ULL; r64 >>= 16;
                uint64_t lhs = r16 * wtot, rhs = ((uint64_t)(uint32_t)q_wrd[m]) << 16;
                if (m == y_m) { if (lhs >= rhs) w_do_pos = 1; }
                else if (lhs < rhs) { neg_wrd[wn_neg++] = m; }
            }
        }
        if (!w_do_pos && wn_neg == 0) continue;
        if (update_bias) {
            if (w_do_pos) bias_wrd_res[c_off + y_m] = clamp_i32(bias_wrd_res[c_off + y_m] + step_pos, -1024, 1024);
            for (int32_t ni = 0; ni < wn_neg; ni++) {
                int32_t m0 = neg_wrd[ni];
                bias_wrd_res[c_off + m0] = clamp_i32(bias_wrd_res[c_off + m0] - step_pos, -1024, 1024);
            }
        }
        if (step_pos > 0) {
            for (int32_t j = 0; j < n_pos; j++) {
                int16_t *mrow = W_pos2 + (size_t)prows[j] * (size_t)V + c_off;
                if (w_do_pos) mrow[y_m] = clamp_i16((int32_t)mrow[y_m] + step_pos, -w_clamp, w_clamp);
                for (int32_t ni = 0; ni < wn_neg; ni++) {
                    int32_t m0 = neg_wrd[ni];
                    mrow[m0] = clamp_i16((int32_t)mrow[m0] - step_pos, -w_clamp, w_clamp);
                }
            }
        }
        if (step_c2 > 0 && kc2 > 0) {
            for (uint8_t j = 0; j < kc2; j++) {
                int16_t *rptr = W_c2 + c2_row_off[c2row[j]];
                if (w_do_pos) rptr[y_m] = clamp_i16((int32_t)rptr[y_m] + step_c2, -w_clamp, w_clamp);
                for (int32_t ni = 0; ni < wn_neg; ni++) {
                    int32_t m0 = neg_wrd[ni];
                    rptr[m0] = clamp_i16((int32_t)rptr[m0] - step_c2, -w_clamp, w_clamp);
                }
            }
        }
    }
}

/* ======================================================================================
 * 5. SPARSE CSR MASKED RECALIBRATION (L2 OR FLAT SURFACE CONTROL; FROZEN L1 UNTOUCHED!)
 * ====================================================================================== */

void recalib_residual_sparse_epoch_c(
    int32_t         N,
    int32_t         C_cls,
    int32_t         K_c1_max,
    int32_t         K_c2_max,
    int32_t         use_base_l1,
    int32_t         is_flat_ctrl,
    int32_t         mode_mask,
    const uint32_t *perm,
    const uint16_t *ids,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const int16_t  *base_cls,
    const int16_t  *base_wrd,
    const uint32_t *base_wrd_off,
    const uint8_t  *z_all,
    const uint8_t  *z_roll,
    const uint8_t  *z_rcnt,
    const uint8_t  *mh_bits,
    const uint8_t  *st_bits,
    const uint8_t  *st_cnt,
    const uint32_t *c1_cids,
    const uint8_t  *c1_ccnt,
    const uint32_t *c2_cids,
    const uint8_t  *c2_ccnt,
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
    /* Sparse CSR int16 (quantized /4 at end -> exact <<0 for pos, <<1 for conj!) */
    const uint32_t *p1_rp, const uint8_t *p1_ci, int16_t *p1_val,
    const uint32_t *c1_rp, const uint8_t *c1_ci, int16_t *c1_val,
    int32_t        *bias_cls_res,
    const uint32_t *p2_rp, const uint8_t *p2_ci, int16_t *p2_val,
    const uint32_t *c2_rp, const uint8_t *c2_ci, int16_t *c2_val,
    int32_t        *bias_wrd_res,
    int32_t         update_bias,
    int32_t         step_pos,
    int32_t         step_c1,
    int32_t         step_c2,
    int32_t         w_clamp,
    uint64_t        seed
) {
    int32_t sc_cls[256], pos_acc[256], c_acc[256], q_cls[256], neg_cls[256];
    uint8_t neg_cls_f[256];
    memset(neg_cls_f, 0, sizeof(neg_cls_f));
    int32_t sc_wrd[256], q_wrd[256], neg_wrd[256];
    uint8_t neg_wrd_f[256];
    memset(neg_wrd_f, 0, sizeof(neg_wrd_f));
    uint16_t prows[64];
    uint64_t rng = seed ? seed : 0x517cc1b727220a95ULL;
    int32_t lut_max = exp_lut_len - 1;
    int32_t pos_sh  = (mode_mask & 16) ? 3 : 2;
    int32_t conj_sh = (mode_mask & 16) ? 2 : 1;

    for (int32_t si = 0; si < N; si++) {
        int32_t idx = (int32_t)perm[si];
        if (idx == 0) continue;

        uint16_t y_tok = ids[idx];
        int32_t y_c = (int32_t)tok_to_cls[y_tok];
        int32_t y_m = (int32_t)tok_to_loc[y_tok];
        uint16_t c_off = cls_off[y_c];
        int32_t M_c = (int32_t)(cls_off[y_c + 1] - c_off);

        int32_t n_pos = is_flat_ctrl
            ? gather_flat_pos_rows(idx, ids, mh_bits, st_bits, st_cnt, prows)
            : gather_l2_pos_rows(idx, mode_mask, z_all, z_roll, z_rcnt, prows);

        /* Stage 1 */
        if (use_base_l1) {
            const int16_t *bc = base_cls + (size_t)idx * (size_t)C_cls;
            for (int32_t c = 0; c < C_cls; c++) sc_cls[c] = (int32_t)bc[c] + bias_cls_res[c];
        } else {
            memcpy(sc_cls, bias_cls_res, (size_t)C_cls * sizeof(int32_t));
        }

        if (n_pos > 0) {
            memset(pos_acc, 0, (size_t)C_cls * sizeof(int32_t));
            for (int32_t j = 0; j < n_pos; j++) {
                uint32_t pr = prows[j];
                for (uint32_t p = p1_rp[pr], p1 = p1_rp[pr + 1]; p < p1; p++) pos_acc[p1_ci[p]] += (int32_t)p1_val[p];
            }
            for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += (pos_acc[c] >> pos_sh);
        }

        uint8_t kc1 = (c1_ccnt != NULL) ? c1_ccnt[idx] : 0u;
        const uint32_t *c1row = (kc1 > 0) ? (c1_cids + (size_t)idx * (size_t)K_c1_max) : NULL;
        if (kc1 > 0) {
            memset(c_acc, 0, (size_t)C_cls * sizeof(int32_t));
            for (uint8_t j = 0; j < kc1; j++) {
                uint32_t cid = c1row[j];
                for (uint32_t p = c1_rp[cid], p1 = c1_rp[cid + 1]; p < p1; p++) c_acc[c1_ci[p]] += (int32_t)c1_val[p];
            }
            for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += (c_acc[c] >> conj_sh);
        }

        int32_t s_max = sc_cls[0];
        for (int32_t c = 1; c < C_cls; c++) if (sc_cls[c] > s_max) s_max = sc_cls[c];
        uint64_t tot = 0ULL;
        for (int32_t c = 0; c < C_cls; c++) {
            int32_t g = s_max - sc_cls[c]; if (g > lut_max) g = lut_max;
            q_cls[c] = exp_lut[g]; tot += (uint64_t)q_cls[c];
        }
        if (tot > 0ULL) {
            int32_t n_neg = 0; int do_pos = 0; int32_t c = 0;
            while (c < C_cls) {
                uint64_t r64 = xorshift64star(&rng);
                int32_t lim = (c + 4 <= C_cls) ? (c + 4) : C_cls;
                for (; c < lim; c++) {
                    uint64_t r16 = r64 & 65535ULL; r64 >>= 16;
                    uint64_t lhs = r16 * tot, rhs = ((uint64_t)(uint32_t)q_cls[c]) << 16;
                    if (c == y_c) { if (lhs >= rhs) do_pos = 1; }
                    else if (lhs < rhs) { neg_cls[n_neg++] = c; neg_cls_f[c] = 1; }
                }
            }
            if (do_pos || n_neg > 0) {
                if (update_bias) {
                    if (do_pos) bias_cls_res[y_c] = clamp_i32(bias_cls_res[y_c] + step_pos, -1024, 1024);
                    for (int32_t ni = 0; ni < n_neg; ni++) bias_cls_res[neg_cls[ni]] = clamp_i32(bias_cls_res[neg_cls[ni]] - step_pos, -1024, 1024);
                }
                if (step_pos > 0) {
                    for (int32_t j = 0; j < n_pos; j++) {
                        uint32_t pr = prows[j];
                        for (uint32_t p = p1_rp[pr], p1 = p1_rp[pr + 1]; p < p1; p++) {
                            int32_t col = (int32_t)p1_ci[p];
                            if (do_pos && col == y_c) p1_val[p] = clamp_i16((int32_t)p1_val[p] + step_pos, -w_clamp, w_clamp);
                            else if (neg_cls_f[col]) p1_val[p] = clamp_i16((int32_t)p1_val[p] - step_pos, -w_clamp, w_clamp);
                        }
                    }
                }
                if (step_c1 > 0 && kc1 > 0) {
                    for (uint8_t j = 0; j < kc1; j++) {
                        uint32_t cid = c1row[j];
                        for (uint32_t p = c1_rp[cid], p1 = c1_rp[cid + 1]; p < p1; p++) {
                            int32_t col = (int32_t)c1_ci[p];
                            if (do_pos && col == y_c) c1_val[p] = clamp_i16((int32_t)c1_val[p] + step_c1, -w_clamp, w_clamp);
                            else if (neg_cls_f[col]) c1_val[p] = clamp_i16((int32_t)c1_val[p] - step_c1, -w_clamp, w_clamp);
                        }
                    }
                }
                for (int32_t ni = 0; ni < n_neg; ni++) neg_cls_f[neg_cls[ni]] = 0;
            }
        }

        /* Stage 2 */
        if (M_c <= 1) continue;
        if (use_base_l1) {
            const int16_t *bw = base_wrd + base_wrd_off[idx];
            for (int32_t m = 0; m < M_c; m++) sc_wrd[m] = (int32_t)bw[m] + bias_wrd_res[c_off + m];
        } else {
            memcpy(sc_wrd, bias_wrd_res + c_off, (size_t)M_c * sizeof(int32_t));
        }

        if (n_pos > 0) {
            memset(pos_acc, 0, (size_t)M_c * sizeof(int32_t));
            for (int32_t j = 0; j < n_pos; j++) {
                uint32_t prow_id = (uint32_t)prows[j] * (uint32_t)C_cls + (uint32_t)y_c;
                for (uint32_t p = p2_rp[prow_id], p1 = p2_rp[prow_id + 1]; p < p1; p++) pos_acc[p2_ci[p]] += (int32_t)p2_val[p];
            }
            for (int32_t m = 0; m < M_c; m++) sc_wrd[m] += (pos_acc[m] >> pos_sh);
        }

        uint8_t kc2 = (c2_ccnt != NULL) ? c2_ccnt[idx] : 0u;
        const uint32_t *c2row = (kc2 > 0) ? (c2_cids + (size_t)idx * (size_t)K_c2_max) : NULL;
        if (kc2 > 0) {
            memset(c_acc, 0, (size_t)M_c * sizeof(int32_t));
            for (uint8_t j = 0; j < kc2; j++) {
                uint32_t cid = c2row[j];
                for (uint32_t p = c2_rp[cid], p1 = c2_rp[cid + 1]; p < p1; p++) c_acc[c2_ci[p]] += (int32_t)c2_val[p];
            }
            for (int32_t m = 0; m < M_c; m++) sc_wrd[m] += (c_acc[m] >> conj_sh);
        }

        int32_t wm_max = sc_wrd[0];
        for (int32_t m = 1; m < M_c; m++) if (sc_wrd[m] > wm_max) wm_max = sc_wrd[m];
        uint64_t wtot = 0ULL;
        for (int32_t m = 0; m < M_c; m++) {
            int32_t g = wm_max - sc_wrd[m]; if (g > lut_max) g = lut_max;
            q_wrd[m] = exp_lut[g]; wtot += (uint64_t)q_wrd[m];
        }
        if (wtot == 0ULL) continue;

        int32_t wn_neg = 0; int w_do_pos = 0; int32_t m = 0;
        while (m < M_c) {
            uint64_t r64 = xorshift64star(&rng);
            int32_t lim = (m + 4 <= M_c) ? (m + 4) : M_c;
            for (; m < lim; m++) {
                uint64_t r16 = r64 & 65535ULL; r64 >>= 16;
                uint64_t lhs = r16 * wtot, rhs = ((uint64_t)(uint32_t)q_wrd[m]) << 16;
                if (m == y_m) { if (lhs >= rhs) w_do_pos = 1; }
                else if (lhs < rhs) { neg_wrd[wn_neg++] = m; neg_wrd_f[m] = 1; }
            }
        }
        if (!w_do_pos && wn_neg == 0) continue;
        if (update_bias) {
            if (w_do_pos) bias_wrd_res[c_off + y_m] = clamp_i32(bias_wrd_res[c_off + y_m] + step_pos, -1024, 1024);
            for (int32_t ni = 0; ni < wn_neg; ni++) bias_wrd_res[c_off + neg_wrd[ni]] = clamp_i32(bias_wrd_res[c_off + neg_wrd[ni]] - step_pos, -1024, 1024);
        }
        if (step_pos > 0) {
            for (int32_t j = 0; j < n_pos; j++) {
                uint32_t prow_id = (uint32_t)prows[j] * (uint32_t)C_cls + (uint32_t)y_c;
                for (uint32_t p = p2_rp[prow_id], p1 = p2_rp[prow_id + 1]; p < p1; p++) {
                    int32_t col = (int32_t)p2_ci[p];
                    if (w_do_pos && col == y_m) p2_val[p] = clamp_i16((int32_t)p2_val[p] + step_pos, -w_clamp, w_clamp);
                    else if (neg_wrd_f[col]) p2_val[p] = clamp_i16((int32_t)p2_val[p] - step_pos, -w_clamp, w_clamp);
                }
            }
        }
        if (step_c2 > 0 && kc2 > 0) {
            for (uint8_t j = 0; j < kc2; j++) {
                uint32_t cid = c2row[j];
                for (uint32_t p = c2_rp[cid], p1 = c2_rp[cid + 1]; p < p1; p++) {
                    int32_t col = (int32_t)c2_ci[p];
                    if (w_do_pos && col == y_m) c2_val[p] = clamp_i16((int32_t)c2_val[p] + step_c2, -w_clamp, w_clamp);
                    else if (neg_wrd_f[col]) c2_val[p] = clamp_i16((int32_t)c2_val[p] - step_c2, -w_clamp, w_clamp);
                }
            }
        }
        for (int32_t ni = 0; ni < wn_neg; ni++) neg_wrd_f[neg_wrd[ni]] = 0;
    }
}

/* ======================================================================================
 * 6. STRICTLY CAUSAL END-TO-END L1 + RESIDUAL (L2 OR FLAT-CTRL) EVALUATION
 * ====================================================================================== */

/* Helper: evaluate Frozen L1 Stage-2 for ANY candidate class ck (strictly causal!) */
static inline void eval_l1_stage2_for_class(
    int32_t idx, int32_t ck, int32_t Mc, uint16_t coff, int32_t V, int32_t C_cls,
    int32_t l1_is_sparse, int32_t l1_has_p2,
    int32_t n_mh, const uint16_t *mh_rows,
    uint8_t sc, const uint8_t *sbits,
    uint8_t ec, const uint16_t *et, const uint8_t *ech,
    const uint8_t *tok_to_cls, const uint8_t *tok_to_loc,
    uint8_t n_base, const uint64_t *bkeys,
    const uint64_t *ht_keys, const uint32_t *ht_vals, uint64_t ht_mask,
    uint8_t n_base2, const uint64_t *bkeys2,
    const uint64_t *ht2_keys, const uint32_t *ht2_vals, uint64_t ht2_mask,
    const int8_t *W_wrd_i8, const uint64_t *wrd_row_off,
    const int8_t *W_mh2_i8, const int8_t *W_wrd_st_i8,
    const int8_t *W_p2_wrd_i8, const uint64_t *p2w_row_off,
    const uint32_t *w_rp, const uint8_t *w_ci, const int8_t *w_vi8,
    const uint32_t *mh2_rp, const uint8_t *mh2_ci, const int8_t *mh2_vi8,
    const uint32_t *ws_rp, const uint8_t *ws_ci, const int8_t *ws_vi8,
    const uint32_t *p2w_rp, const uint8_t *p2w_ci, const int8_t *p2w_vi8,
    const int32_t *bias_wrd, const int32_t *w_echo_wrd,
    int32_t *sc_wrd
) {
    (void)idx;
    memcpy(sc_wrd, bias_wrd + coff, (size_t)Mc * sizeof(int32_t));
    for (uint8_t j = 0; j < n_base; j++) {
        uint32_t wid = ht_lookup(ht_keys, ht_vals, ht_mask, bkeys[j] | (uint64_t)(uint8_t)ck);
        if (wid == 0xFFFFFFFFu) continue;
        if (!l1_is_sparse) {
            const int8_t *rptr = W_wrd_i8 + wrd_row_off[wid];
            for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)rptr[m]) << 2;
        } else {
            for (uint32_t p = w_rp[wid], p1 = w_rp[wid + 1]; p < p1; p++) sc_wrd[w_ci[p]] += ((int32_t)w_vi8[p]) << 2;
        }
    }
    for (int32_t j = 0; j < n_mh; j++) {
        if (!l1_is_sparse) {
            const int8_t *mrow = W_mh2_i8 + (size_t)mh_rows[j] * (size_t)V + coff;
            for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += (int32_t)mrow[m];
        } else {
            uint32_t mrow_id = (uint32_t)mh_rows[j] * (uint32_t)C_cls + (uint32_t)ck;
            for (uint32_t p = mh2_rp[mrow_id], p1 = mh2_rp[mrow_id + 1]; p < p1; p++) sc_wrd[mh2_ci[p]] += (int32_t)mh2_vi8[p];
        }
    }
    for (uint8_t j = 0; j < sc; j++) {
        if (!l1_is_sparse) {
            const int8_t *srow = W_wrd_st_i8 + (size_t)sbits[j] * (size_t)V + coff;
            for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)srow[m]) << 1;
        } else {
            uint32_t srow_id = (uint32_t)sbits[j] * (uint32_t)C_cls + (uint32_t)ck;
            for (uint32_t p = ws_rp[srow_id], p1 = ws_rp[srow_id + 1]; p < p1; p++) sc_wrd[ws_ci[p]] += ((int32_t)ws_vi8[p]) << 1;
        }
    }
    if (l1_has_p2) {
        for (uint8_t j = 0; j < n_base2; j++) {
            uint32_t pid = ht_lookup(ht2_keys, ht2_vals, ht2_mask, bkeys2[j] | (uint64_t)(uint8_t)ck);
            if (pid == 0xFFFFFFFFu) continue;
            if (!l1_is_sparse) {
                const int8_t *rptr = W_p2_wrd_i8 + p2w_row_off[pid];
                for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)rptr[m]) << 1;
            } else {
                for (uint32_t p = p2w_rp[pid], p1 = p2w_rp[pid + 1]; p < p1; p++) sc_wrd[p2w_ci[p]] += ((int32_t)p2w_vi8[p]) << 1;
            }
        }
    }
    for (uint8_t j = 0; j < ec; j++) {
        if ((int32_t)tok_to_cls[et[j]] == ck) sc_wrd[tok_to_loc[et[j]]] += w_echo_wrd[ech[j]];
    }
}

/* Helper: add Residual (L2 or Flat-Ctrl) Stage-2 logits for class ck */
static inline void add_res_stage2_for_class(
    int32_t ck, int32_t Mc, uint16_t coff, int32_t V, int32_t C_cls,
    int32_t res_is_sparse, int32_t half_scale, int32_t n_pos, const uint16_t *prows,
    uint8_t n_bkeys, const uint64_t *bkeys,
    int32_t n_dyn_bk, const uint64_t *dyn_bkeys,
    const uint64_t *ht_res_k, const uint32_t *ht_res_v, uint64_t ht_res_mask,
    const int8_t *W_pos2_i8, const int8_t *W_c2_i8, const uint64_t *c2_row_off,
    const uint32_t *p2_rp, const uint8_t *p2_ci, const int8_t *p2_vi8,
    const uint32_t *c2_rp, const uint8_t *c2_ci, const int8_t *c2_vi8,
    const int32_t *bias_wrd_res,
    int32_t *sc_wrd
) {
    int32_t pos_acc[256];
    int32_t conj_lsh = half_scale ? 0 : 1;
    for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += bias_wrd_res[coff + m];
    if (n_pos > 0) {
        if (half_scale) {
            memset(pos_acc, 0, (size_t)Mc * sizeof(int32_t));
            for (int32_t j = 0; j < n_pos; j++) {
                if (!res_is_sparse) {
                    const int8_t *mrow = W_pos2_i8 + (size_t)prows[j] * (size_t)V + coff;
                    for (int32_t m = 0; m < Mc; m++) pos_acc[m] += (int32_t)mrow[m];
                } else {
                    uint32_t prow_id = (uint32_t)prows[j] * (uint32_t)C_cls + (uint32_t)ck;
                    for (uint32_t p = p2_rp[prow_id], p1 = p2_rp[prow_id + 1]; p < p1; p++) pos_acc[p2_ci[p]] += (int32_t)p2_vi8[p];
                }
            }
            for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += (pos_acc[m] >> 1);
        } else {
            for (int32_t j = 0; j < n_pos; j++) {
                if (!res_is_sparse) {
                    const int8_t *mrow = W_pos2_i8 + (size_t)prows[j] * (size_t)V + coff;
                    for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += (int32_t)mrow[m];
                } else {
                    uint32_t prow_id = (uint32_t)prows[j] * (uint32_t)C_cls + (uint32_t)ck;
                    for (uint32_t p = p2_rp[prow_id], p1 = p2_rp[prow_id + 1]; p < p1; p++) sc_wrd[p2_ci[p]] += (int32_t)p2_vi8[p];
                }
            }
        }
    }
    for (uint8_t j = 0; j < n_bkeys; j++) {
        uint32_t cid = ht_lookup(ht_res_k, ht_res_v, ht_res_mask, bkeys[j] | (uint64_t)(uint8_t)ck);
        if (cid == 0xFFFFFFFFu) continue;
        if (!res_is_sparse) {
            const int8_t *rptr = W_c2_i8 + c2_row_off[cid];
            for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)rptr[m]) << conj_lsh;
        } else {
            for (uint32_t p = c2_rp[cid], p1 = c2_rp[cid + 1]; p < p1; p++) sc_wrd[c2_ci[p]] += ((int32_t)c2_vi8[p]) << conj_lsh;
        }
    }
    for (int32_t j = 0; j < n_dyn_bk; j++) {
        uint32_t cid = ht_lookup(ht_res_k, ht_res_v, ht_res_mask, dyn_bkeys[j] | (uint64_t)(uint8_t)ck);
        if (cid == 0xFFFFFFFFu) continue;
        if (!res_is_sparse) {
            const int8_t *rptr = W_c2_i8 + c2_row_off[cid];
            for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)rptr[m]) << conj_lsh;
        } else {
            for (uint32_t p = c2_rp[cid], p1 = c2_rp[cid + 1]; p < p1; p++) sc_wrd[c2_ci[p]] += ((int32_t)c2_vi8[p]) << conj_lsh;
        }
    }
}

void eval_v24_causal_c(
    int32_t         N,
    int32_t         V,
    int32_t         C_cls,
    int32_t         K_cls_max,
    int32_t         K_wrd_max,
    int32_t         K_p2c_max,
    int32_t         K_p2w_max,
    int32_t         E_max,
    int32_t         K_c1_max,
    int32_t         K_c2_max,
    int32_t         l1_is_sparse,
    int32_t         l1_has_p2,
    int32_t         res_is_sparse,
    int32_t         use_base_l1,
    int32_t         is_flat_ctrl,
    int32_t         mode_mask,
    int32_t         use_dyn_wtop,  /* 1 for L2 models with S2-T1..T9 w1_top keys */
    const uint16_t *ids,
    const uint8_t  *mh_bits,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const uint16_t *cls_members,
    /* L1 clause indices & HTs */
    const uint32_t *cls_cids,      const uint8_t *cls_ccnt,
    const uint64_t *wrd_bkeys,     const uint8_t *wrd_bcnt,
    const uint64_t *ht1_k,         const uint32_t *ht1_v, uint64_t ht1_mask,
    const uint32_t *p2c_cids,      const uint8_t *p2c_ccnt,
    const uint64_t *p2w_bkeys,     const uint8_t *p2w_bcnt,
    const uint64_t *ht2_k,         const uint32_t *ht2_v, uint64_t ht2_mask,
    const uint8_t  *st_bits,       const uint8_t *st_cnt,
    const uint16_t *e_tok,         const uint8_t *e_ch, const uint8_t *e_cnt,
    /* L2 latent stream (if is_flat_ctrl == 0) */
    const uint8_t  *z_all,         const uint8_t *z_roll, const uint8_t *z_rcnt,
    const uint8_t  *z_rtop,        const uint8_t *dyn_all,
    /* Residual Stage-1/2 clause indices & Stage-2 HT */
    const uint32_t *c1_cids,       const uint8_t *c1_ccnt,
    const uint64_t *c2_bkeys,      const uint8_t *c2_bcnt,
    const uint64_t *ht_res_k,      const uint32_t *ht_res_v, uint64_t ht_res_mask,
    const int32_t  *exp_lut,       int32_t exp_lut_len,
    /* L1 dense & sparse int8 weights */
    const int8_t   *W_cls_i8,      const int8_t *W_mh1_i8, const int8_t *W_cls_st_i8, const int8_t *W_p2_cls_i8,
    const int8_t   *W_wrd_i8,      const uint64_t *wrd_row_off,
    const int8_t   *W_mh2_i8,      const int8_t *W_wrd_st_i8,
    const int8_t   *W_p2_wrd_i8,   const uint64_t *p2w_row_off,
    const uint32_t *c_rp,   const uint8_t *c_ci,   const int8_t *c_vi8,
    const uint32_t *mh1_rp, const uint8_t *mh1_ci, const int8_t *mh1_vi8,
    const uint32_t *cs_rp,  const uint8_t *cs_ci,  const int8_t *cs_vi8,
    const uint32_t *p2c_rp, const uint8_t *p2c_ci, const int8_t *p2c_vi8,
    const uint32_t *w_rp,   const uint8_t *w_ci,   const int8_t *w_vi8,
    const uint32_t *mh2_rp, const uint8_t *mh2_ci, const int8_t *mh2_vi8,
    const uint32_t *ws_rp,  const uint8_t *ws_ci,  const int8_t *ws_vi8,
    const uint32_t *p2w_rp, const uint8_t *p2w_ci, const int8_t *p2w_vi8,
    const int32_t  *bias_cls,      const int32_t *w_echo_cls,
    const int32_t  *bias_wrd,      const int32_t *w_echo_wrd,
    /* Residual dense & sparse int8 weights */
    const int8_t   *W_pos1_i8,     const int8_t *W_c1_i8,
    const int8_t   *W_pos2_i8,     const int8_t *W_c2_i8, const uint64_t *c2_row_off,
    const uint32_t *p1_rp,  const uint8_t *p1_ci,  const int8_t *p1_vi8,
    const uint32_t *c1_rp,  const uint8_t *c1_ci,  const int8_t *c1_vi8,
    const uint32_t *p2_rp,  const uint8_t *p2_ci,  const int8_t *p2_vi8,
    const uint32_t *c2_rp,  const uint8_t *c2_ci,  const int8_t *c2_vi8,
    const int32_t  *bias_cls_res,  const int32_t *bias_wrd_res,
    /* Outputs */
    int32_t        *out_cls_scores,
    int32_t        *out_wrd_scores,
    const uint32_t *out_wrd_off,
    int32_t        *out_top1_cnt,
    int32_t        *out_top3_cnt,
    uint64_t       *out_decode_ns
) {
    int32_t top1 = 0, top3 = 0;
    uint64_t total_ns = 0ULL;
    int32_t lut_max = exp_lut_len - 1;
    uint16_t mh_rows[24];
    uint16_t prows[64];
    int32_t sc_wrd[256], l1_wrd_tmp[256];

    for (int32_t idx = 0; idx < N; idx++) {
        uint16_t y_tok = ids[idx];
        int32_t y_c = (int32_t)tok_to_cls[y_tok];
        uint16_t true_coff = cls_off[y_c];
        int32_t true_Mc = (int32_t)(cls_off[y_c + 1] - true_coff);
        int32_t *sc_c = out_cls_scores + (size_t)idx * (size_t)C_cls;

        if (idx == 0) {
            for (int32_t c = 0; c < C_cls; c++) sc_c[c] = (use_base_l1 ? bias_cls[c] : 0) + bias_cls_res[c];
            int32_t *out_w = out_wrd_scores + out_wrd_off[0];
            for (int32_t m = 0; m < true_Mc; m++) out_w[m] = (true_Mc == 1) ? 0 : ((use_base_l1 ? bias_wrd[true_coff + m] : 0) + bias_wrd_res[true_coff + m]);
            continue;
        }

        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);

        int32_t n_mh = gather_mh_rows_v24(idx, ids, mh_bits, mh_rows);
        uint8_t sc = st_cnt[idx];
        const uint8_t *sbits = st_bits + (size_t)idx * 12u;
        uint8_t ec = e_cnt[idx];
        const uint16_t *et = e_tok + (size_t)idx * (size_t)E_max;
        const uint8_t  *ech = e_ch + (size_t)idx * (size_t)E_max;

        /* 1. Stage-1 Frozen L1 */
        if (use_base_l1) {
            memcpy(sc_c, bias_cls, (size_t)C_cls * sizeof(int32_t));
            uint8_t kc = cls_ccnt[idx];
            const uint32_t *crow = cls_cids + (size_t)idx * (size_t)K_cls_max;
            uint8_t kp2c = (l1_has_p2 && p2c_ccnt != NULL) ? p2c_ccnt[idx] : 0u;
            const uint32_t *p2row = (kp2c > 0) ? (p2c_cids + (size_t)idx * (size_t)K_p2c_max) : NULL;
            if (!l1_is_sparse) {
                for (uint8_t j = 0; j < kc; j++) {
                    const int8_t *wrow = W_cls_i8 + (size_t)crow[j] * (size_t)C_cls;
                    for (int32_t c = 0; c < C_cls; c++) sc_c[c] += ((int32_t)wrow[c]) << 2;
                }
                for (int32_t j = 0; j < n_mh; j++) {
                    const int8_t *mrow = W_mh1_i8 + (size_t)mh_rows[j] * (size_t)C_cls;
                    for (int32_t c = 0; c < C_cls; c++) sc_c[c] += (int32_t)mrow[c];
                }
                for (uint8_t j = 0; j < sc; j++) {
                    const int8_t *srow = W_cls_st_i8 + (size_t)sbits[j] * (size_t)C_cls;
                    for (int32_t c = 0; c < C_cls; c++) sc_c[c] += ((int32_t)srow[c]) << 1;
                }
                for (uint8_t j = 0; j < kp2c; j++) {
                    const int8_t *wrow = W_p2_cls_i8 + (size_t)p2row[j] * (size_t)C_cls;
                    for (int32_t c = 0; c < C_cls; c++) sc_c[c] += ((int32_t)wrow[c]) << 1;
                }
            } else {
                for (uint8_t j = 0; j < kc; j++) {
                    uint32_t cid = crow[j];
                    for (uint32_t p = c_rp[cid], p1 = c_rp[cid + 1]; p < p1; p++) sc_c[c_ci[p]] += ((int32_t)c_vi8[p]) << 2;
                }
                for (int32_t j = 0; j < n_mh; j++) {
                    uint32_t mid = mh_rows[j];
                    for (uint32_t p = mh1_rp[mid], p1 = mh1_rp[mid + 1]; p < p1; p++) sc_c[mh1_ci[p]] += (int32_t)mh1_vi8[p];
                }
                for (uint8_t j = 0; j < sc; j++) {
                    uint32_t sb = sbits[j];
                    for (uint32_t p = cs_rp[sb], p1 = cs_rp[sb + 1]; p < p1; p++) sc_c[cs_ci[p]] += ((int32_t)cs_vi8[p]) << 1;
                }
                for (uint8_t j = 0; j < kp2c; j++) {
                    uint32_t pid = p2row[j];
                    for (uint32_t p = p2c_rp[pid], p1 = p2c_rp[pid + 1]; p < p1; p++) sc_c[p2c_ci[p]] += ((int32_t)p2c_vi8[p]) << 1;
                }
            }
            uint8_t cls_seen_ch[32], cls_e_list[32];
            int32_t n_cls_e = 0;
            for (uint8_t j = 0; j < ec; j++) {
                uint8_t cc = tok_to_cls[et[j]], ch = ech[j];
                int found = 0;
                for (int32_t u = 0; u < n_cls_e; u++) {
                    if (cls_e_list[u] == cc) { if (ch < cls_seen_ch[u]) cls_seen_ch[u] = ch; found = 1; break; }
                }
                if (!found && n_cls_e < 32) { cls_e_list[n_cls_e] = cc; cls_seen_ch[n_cls_e] = ch; n_cls_e++; }
            }
            for (int32_t u = 0; u < n_cls_e; u++) sc_c[cls_e_list[u]] += w_echo_cls[cls_seen_ch[u]];
        } else {
            memset(sc_c, 0, (size_t)C_cls * sizeof(int32_t));
        }

        /* 2. Stage-1 Residual (Vertical L2 or Flat Surface Control) */
        for (int32_t c = 0; c < C_cls; c++) sc_c[c] += bias_cls_res[c];
        int32_t half_scale = (mode_mask & 16) ? 1 : 0;
        int32_t conj_lsh = half_scale ? 0 : 1;
        int32_t n_pos = is_flat_ctrl
            ? gather_flat_pos_rows(idx, ids, mh_bits, st_bits, st_cnt, prows)
            : gather_l2_pos_rows(idx, mode_mask, z_all, z_roll, z_rcnt, prows);

        uint8_t kc1 = (c1_ccnt != NULL) ? c1_ccnt[idx] : 0u;
        const uint32_t *c1row = (kc1 > 0) ? (c1_cids + (size_t)idx * (size_t)K_c1_max) : NULL;

        if (!res_is_sparse) {
            if (half_scale && n_pos > 0) {
                int32_t pacc[256]; memset(pacc, 0, (size_t)C_cls * sizeof(int32_t));
                for (int32_t j = 0; j < n_pos; j++) {
                    const int8_t *wrow = W_pos1_i8 + (size_t)prows[j] * (size_t)C_cls;
                    for (int32_t c = 0; c < C_cls; c++) pacc[c] += (int32_t)wrow[c];
                }
                for (int32_t c = 0; c < C_cls; c++) sc_c[c] += (pacc[c] >> 1);
            } else {
                for (int32_t j = 0; j < n_pos; j++) {
                    const int8_t *wrow = W_pos1_i8 + (size_t)prows[j] * (size_t)C_cls;
                    for (int32_t c = 0; c < C_cls; c++) sc_c[c] += (int32_t)wrow[c];
                }
            }
            for (uint8_t j = 0; j < kc1; j++) {
                const int8_t *wrow = W_c1_i8 + (size_t)c1row[j] * (size_t)C_cls;
                for (int32_t c = 0; c < C_cls; c++) sc_c[c] += ((int32_t)wrow[c]) << conj_lsh;
            }
        } else {
            if (half_scale && n_pos > 0) {
                int32_t pacc[256]; memset(pacc, 0, (size_t)C_cls * sizeof(int32_t));
                for (int32_t j = 0; j < n_pos; j++) {
                    uint32_t pr = prows[j];
                    for (uint32_t p = p1_rp[pr], p1 = p1_rp[pr + 1]; p < p1; p++) pacc[p1_ci[p]] += (int32_t)p1_vi8[p];
                }
                for (int32_t c = 0; c < C_cls; c++) sc_c[c] += (pacc[c] >> 1);
            } else {
                for (int32_t j = 0; j < n_pos; j++) {
                    uint32_t pr = prows[j];
                    for (uint32_t p = p1_rp[pr], p1 = p1_rp[pr + 1]; p < p1; p++) sc_c[p1_ci[p]] += (int32_t)p1_vi8[p];
                }
            }
            for (uint8_t j = 0; j < kc1; j++) {
                uint32_t cid = c1row[j];
                for (uint32_t p = c1_rp[cid], p1 = c1_rp[cid + 1]; p < p1; p++) sc_c[c1_ci[p]] += ((int32_t)c1_vi8[p]) << conj_lsh;
            }
        }

        /* 3. Causal Top-6 Class Selection & Stage-2 Decoding */
        int32_t top_c[6] = {-1, -1, -1, -1, -1, -1};
        int32_t top_s[6] = {-1000000000, -1000000000, -1000000000, -1000000000, -1000000000, -1000000000};
        for (int32_t c = 0; c < C_cls; c++) {
            int32_t s = sc_c[c];
            if (s <= top_s[5]) continue;
            int pos = 5;
            while (pos > 0 && s > top_s[pos - 1]) { top_s[pos] = top_s[pos - 1]; top_c[pos] = top_c[pos - 1]; pos--; }
            top_s[pos] = s; top_c[pos] = c;
        }
        int32_t c_max_s = top_s[0];

        uint64_t best_p[3] = {0ULL, 0ULL, 0ULL};
        uint16_t best_tok[3] = {0, 0, 0};
        uint8_t n_b1 = wrd_bcnt[idx];
        const uint64_t *bk1 = wrd_bkeys + (size_t)idx * (size_t)K_wrd_max;
        uint8_t n_b2 = (l1_has_p2 && p2w_bcnt != NULL) ? p2w_bcnt[idx] : 0u;
        const uint64_t *bk2 = (n_b2 > 0) ? (p2w_bkeys + (size_t)idx * (size_t)K_p2w_max) : NULL;
        uint8_t n_bres = (c2_bcnt != NULL) ? c2_bcnt[idx] : 0u;
        const uint64_t *bkres = (n_bres > 0) ? (c2_bkeys + (size_t)idx * (size_t)K_c2_max) : NULL;

        uint8_t zA0 = (!is_flat_ctrl && z_all != NULL) ? z_all[(size_t)idx * 8u + 0u] : 0u;
        uint8_t zB0 = (!is_flat_ctrl && z_all != NULL) ? z_all[(size_t)idx * 8u + 2u] : 32u;
        uint8_t zA0_prev = (!is_flat_ctrl && z_all != NULL && idx >= 1) ? z_all[(size_t)(idx - 1) * 8u + 0u] : 255u;
        uint8_t rtop0 = (!is_flat_ctrl && z_rtop != NULL) ? z_rtop[(size_t)idx * 2u + 0u] : 80u;
        uint8_t dyn1 = (!is_flat_ctrl && dyn_all != NULL) ? dyn_all[(size_t)idx * 2u + 0u] : 0u;

        for (int k = 0; k < 6; k++) {
            int32_t ck = top_c[k];
            if (ck < 0) continue;
            int32_t cg = c_max_s - top_s[k];
            if (cg > lut_max) continue;
            uint64_t p_cls_q = (uint64_t)(uint32_t)exp_lut[cg];
            if (p_cls_q == 0ULL) continue;

            uint16_t coff = cls_off[ck];
            int32_t Mc = (int32_t)(cls_off[ck + 1] - coff);
            if (Mc == 1) {
                uint64_t jp = p_cls_q << 16;
                uint16_t tok_id = cls_members[coff];
                if (jp > best_p[2]) {
                    if (jp > best_p[0]) { best_p[2]=best_p[1]; best_tok[2]=best_tok[1]; best_p[1]=best_p[0]; best_tok[1]=best_tok[0]; best_p[0]=jp; best_tok[0]=tok_id; }
                    else if (jp > best_p[1]) { best_p[2]=best_p[1]; best_tok[2]=best_tok[1]; best_p[1]=jp; best_tok[1]=tok_id; }
                    else { best_p[2]=jp; best_tok[2]=tok_id; }
                }
                continue;
            }

            uint64_t dyn_bkeys[6];
            int32_t n_dyn_bk = 0;
            if (use_base_l1 || use_dyn_wtop) {
                eval_l1_stage2_for_class(
                    idx, ck, Mc, coff, V, C_cls, l1_is_sparse, l1_has_p2,
                    n_mh, mh_rows, sc, sbits, ec, et, ech, tok_to_cls, tok_to_loc,
                    n_b1, bk1, ht1_k, ht1_v, ht1_mask, n_b2, bk2, ht2_k, ht2_v, ht2_mask,
                    W_wrd_i8, wrd_row_off, W_mh2_i8, W_wrd_st_i8, W_p2_wrd_i8, p2w_row_off,
                    w_rp, w_ci, w_vi8, mh2_rp, mh2_ci, mh2_vi8, ws_rp, ws_ci, ws_vi8, p2w_rp, p2w_ci, p2w_vi8,
                    bias_wrd, w_echo_wrd, l1_wrd_tmp
                );
                if (use_dyn_wtop) {
                    uint8_t w1 = 0u, w2 = 0u;
                    top2_local_wrd(l1_wrd_tmp, Mc, &w1, &w2);
                    n_dyn_bk = build_dyn_wtop_bkeys(w1, w2, dyn1, zA0, zB0, zA0_prev, rtop0, mode_mask, dyn_bkeys);
                }
                if (use_base_l1) memcpy(sc_wrd, l1_wrd_tmp, (size_t)Mc * sizeof(int32_t));
                else memset(sc_wrd, 0, (size_t)Mc * sizeof(int32_t));
            } else {
                memset(sc_wrd, 0, (size_t)Mc * sizeof(int32_t));
            }

            add_res_stage2_for_class(
                ck, Mc, coff, V, C_cls, res_is_sparse, half_scale, n_pos, prows,
                n_bres, bkres, n_dyn_bk, dyn_bkeys, ht_res_k, ht_res_v, ht_res_mask,
                W_pos2_i8, W_c2_i8, c2_row_off, p2_rp, p2_ci, p2_vi8, c2_rp, c2_ci, c2_vi8,
                bias_wrd_res, sc_wrd
            );

            int32_t wm_max = sc_wrd[0];
            for (int32_t m = 1; m < Mc; m++) if (sc_wrd[m] > wm_max) wm_max = sc_wrd[m];
            uint64_t wtot = 0ULL;
            int32_t q_loc[256];
            for (int32_t m = 0; m < Mc; m++) {
                int32_t g = wm_max - sc_wrd[m]; if (g > lut_max) g = lut_max;
                q_loc[m] = exp_lut[g]; wtot += (uint64_t)q_loc[m];
            }
            if (wtot == 0ULL) continue;
            for (int32_t m = 0; m < Mc; m++) {
                uint64_t jp = (p_cls_q * (((uint64_t)(uint32_t)q_loc[m]) << 16)) / wtot;
                if (jp > best_p[2]) {
                    uint16_t tok_id = cls_members[coff + m];
                    if (jp > best_p[0]) { best_p[2]=best_p[1]; best_tok[2]=best_tok[1]; best_p[1]=best_p[0]; best_tok[1]=best_tok[0]; best_p[0]=jp; best_tok[0]=tok_id; }
                    else if (jp > best_p[1]) { best_p[2]=best_p[1]; best_tok[2]=best_tok[1]; best_p[1]=jp; best_tok[1]=tok_id; }
                    else { best_p[2]=jp; best_tok[2]=tok_id; }
                }
            }
        }

        clock_gettime(CLOCK_MONOTONIC, &t1);
        total_ns += (uint64_t)(t1.tv_sec - t0.tv_sec) * 1000000000ULL + (uint64_t)(t1.tv_nsec - t0.tv_nsec);

        if (best_tok[0] == y_tok) { top1++; top3++; }
        else if (best_tok[1] == y_tok || best_tok[2] == y_tok) { top3++; }

        /* 4. Exact Stage-2 logits for true class y_c (for lossless chain-rule BPB!) */
        int32_t *out_w = out_wrd_scores + out_wrd_off[idx];
        if (true_Mc == 1) {
            out_w[0] = 0;
        } else {
            uint64_t dyn_bkeys[6];
            int32_t n_dyn_bk = 0;
            if (use_base_l1 || use_dyn_wtop) {
                eval_l1_stage2_for_class(
                    idx, y_c, true_Mc, true_coff, V, C_cls, l1_is_sparse, l1_has_p2,
                    n_mh, mh_rows, sc, sbits, ec, et, ech, tok_to_cls, tok_to_loc,
                    n_b1, bk1, ht1_k, ht1_v, ht1_mask, n_b2, bk2, ht2_k, ht2_v, ht2_mask,
                    W_wrd_i8, wrd_row_off, W_mh2_i8, W_wrd_st_i8, W_p2_wrd_i8, p2w_row_off,
                    w_rp, w_ci, w_vi8, mh2_rp, mh2_ci, mh2_vi8, ws_rp, ws_ci, ws_vi8, p2w_rp, p2w_ci, p2w_vi8,
                    bias_wrd, w_echo_wrd, l1_wrd_tmp
                );
                if (use_dyn_wtop) {
                    uint8_t w1 = 0u, w2 = 0u;
                    top2_local_wrd(l1_wrd_tmp, true_Mc, &w1, &w2);
                    n_dyn_bk = build_dyn_wtop_bkeys(w1, w2, dyn1, zA0, zB0, zA0_prev, rtop0, mode_mask, dyn_bkeys);
                }
                if (use_base_l1) memcpy(out_w, l1_wrd_tmp, (size_t)true_Mc * sizeof(int32_t));
                else memset(out_w, 0, (size_t)true_Mc * sizeof(int32_t));
            } else {
                memset(out_w, 0, (size_t)true_Mc * sizeof(int32_t));
            }
            add_res_stage2_for_class(
                y_c, true_Mc, true_coff, V, C_cls, res_is_sparse, half_scale, n_pos, prows,
                n_bres, bkres, n_dyn_bk, dyn_bkeys, ht_res_k, ht_res_v, ht_res_mask,
                W_pos2_i8, W_c2_i8, c2_row_off, p2_rp, p2_ci, p2_vi8, c2_rp, c2_ci, c2_vi8,
                bias_wrd_res, out_w
            );
        }
    }

    *out_top1_cnt = top1;
    *out_top3_cnt = top3;
    *out_decode_ns = total_ns;
}

/* ======================================================================================
 * 7. LIVE AUTOREGRESSIVE STEP-BY-STEP ROLLOUT KERNEL (FLAT L1 vs STACKED L1 -> L2!)
 *    100% online causal: runs L1 -> emits z[t] & Z_roll[t] -> runs L2 -> samples next tok!
 * ====================================================================================== */

static inline int32_t lookup_l1_cls_live(
    int32_t idx, const uint16_t *seq, const uint8_t *cls_tok, const uint8_t *pos_tok, uint8_t toptop,
    const uint64_t *ht_cls_k, const uint32_t *ht_cls_v, uint64_t ht_cls_mask,
    uint32_t out_cids[16]
) {
    int32_t cnt = 0;
    if (idx < 1) return 0;
    uint64_t t1 = seq[idx - 1], c1 = cls_tok[t1], p1 = pos_tok[t1];
    uint64_t keys[14];
    int32_t nk = 0;
    keys[nk++] = (1ULL << 56) | t1;
    keys[nk++] = (6ULL << 56) | c1;
    if (toptop < 56u) {
        keys[nk++] = (13ULL << 56) | ((uint64_t)toptop << 8) | c1;
        keys[nk++] = (14ULL << 56) | ((uint64_t)toptop << 13) | t1;
    }
    if (idx >= 2) {
        uint64_t t2 = seq[idx - 2], c2 = cls_tok[t2];
        keys[nk++] = (2ULL << 56) | (t2 << 13) | t1;
        keys[nk++] = (7ULL << 56) | (c2 << 8) | c1;
        keys[nk++] = (10ULL << 56) | (c2 << 13) | t1;
        keys[nk++] = (11ULL << 56) | (t2 << 8) | c1;
        if (idx >= 3) {
            uint64_t t3 = seq[idx - 3], c3 = cls_tok[t3], p2 = pos_tok[t2], p3 = pos_tok[t3];
            keys[nk++] = (3ULL << 56) | (t3 << 26) | (t2 << 13) | t1;
            keys[nk++] = (4ULL << 56) | (t3 << 13) | t1;
            keys[nk++] = (8ULL << 56) | (c3 << 16) | (c2 << 8) | c1;
            keys[nk++] = (9ULL << 56) | (c3 << 8) | c1;
            keys[nk++] = (12ULL << 56) | (p3 << 10) | (p2 << 5) | p1;
            if (idx >= 4) {
                uint64_t t4 = seq[idx - 4];
                keys[nk++] = (5ULL << 56) | (t4 << 13) | t1;
            }
        }
    }
    for (int32_t i = 0; i < nk; i++) {
        uint32_t cid = ht_lookup(ht_cls_k, ht_cls_v, ht_cls_mask, keys[i]);
        if (cid != 0xFFFFFFFFu) out_cids[cnt++] = cid;
    }
    return cnt;
}

static inline int32_t lookup_l1_p2c_live(
    int32_t idx, const uint16_t *seq, const uint8_t *cls_tok, const uint8_t *mh_bits,
    uint8_t dt0, uint8_t dt1,
    const uint64_t *ht_p2c_k, const uint32_t *ht_p2c_v, uint64_t ht_p2c_mask,
    uint32_t out_p2c[20]
) {
    int32_t cnt = 0;
    if (idx < 1 || ht_p2c_k == NULL) return 0;
    uint64_t t1 = seq[idx - 1], c1 = cls_tok[t1];
    const uint8_t *m1 = mh_bits + (size_t)t1 * 8u;
    uint64_t keys[20];
    int32_t nk = 0;
    /* Exact v19 _s1_ctx_tiers order (23..28) first, then bitpairs lag 2 (21) & lag 3 (22), cap 8! */
    if (dt0 < 128u) keys[nk++] = (23ULL << 56) | ((uint64_t)dt0 << 13) | t1;
    if (dt1 < 128u) keys[nk++] = (24ULL << 56) | ((uint64_t)dt1 << 13) | t1;
    if (idx >= 2) {
        uint64_t t2 = seq[idx - 2];
        const uint8_t *m2 = mh_bits + (size_t)t2 * 8u;
        uint64_t s2 = (uint64_t)(m2[4] - 128u);
        keys[nk++] = (25ULL << 56) | (s2 << 13) | t1;
        if (idx >= 3) {
            uint64_t t3 = seq[idx - 3];
            const uint8_t *m3 = mh_bits + (size_t)t3 * 8u;
            uint64_t s3 = (uint64_t)(m3[4] - 128u);
            keys[nk++] = (26ULL << 56) | (s3 << 13) | t1;
        }
    }
    if (dt0 < 128u) keys[nk++] = (27ULL << 56) | ((uint64_t)dt0 << 8) | c1;
    if (idx >= 4) {
        uint64_t t2 = seq[idx - 2], t3 = seq[idx - 3], t4 = seq[idx - 4];
        keys[nk++] = (28ULL << 56) | (t4 << 39) | (t3 << 26) | (t2 << 13) | t1;
    }
    if (idx >= 2) {
        const uint8_t *m2 = mh_bits + (size_t)seq[idx - 2] * 8u;
        const uint8_t a[2] = { m2[0], m2[4] };
        const uint8_t b[2] = { m1[0], m1[4] };
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                keys[nk++] = (21ULL << 56) | ((uint64_t)a[i] << 8) | (uint64_t)b[j];
    }
    if (idx >= 3) {
        const uint8_t *m3 = mh_bits + (size_t)seq[idx - 3] * 8u;
        const uint8_t a3[2] = { m3[0], m3[4] };
        const uint8_t b[2] = { m1[0], m1[4] };
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                keys[nk++] = (22ULL << 56) | ((uint64_t)a3[i] << 8) | (uint64_t)b[j];
    }
    for (int32_t i = 0; i < nk && cnt < 8; i++) {
        uint32_t cid = ht_lookup(ht_p2c_k, ht_p2c_v, ht_p2c_mask, keys[i]);
        if (cid == 0xFFFFFFFFu) continue;
        int dup = 0;
        for (int32_t u = 0; u < cnt; u++) if (out_p2c[u] == cid) { dup = 1; break; }
        if (!dup) out_p2c[cnt++] = cid;
    }
    return cnt;
}

static inline int32_t build_l1_wrd_bkeys_live(
    int32_t idx, const uint16_t *seq, const uint8_t *cls_tok, const uint8_t *pos_tok, uint8_t toptop,
    uint64_t out_bk[12]
) {
    /* Exact v15 compute_stage2_base_tiers (9 tiers: 1..9) */
    int32_t nk = 0;
    if (idx < 1) return 0;
    uint64_t t1 = seq[idx - 1], c1 = cls_tok[t1];
    out_bk[nk++] = (1ULL << 56) | (t1 << 8);
    out_bk[nk++] = (5ULL << 56) | (c1 << 8);
    if (toptop < 56u) {
        out_bk[nk++] = (8ULL << 56) | ((uint64_t)toptop << 8);
        out_bk[nk++] = (9ULL << 56) | ((uint64_t)toptop << 16) | (c1 << 8);
    }
    if (idx >= 2) {
        uint64_t t2 = seq[idx - 2], c2 = cls_tok[t2], p2 = pos_tok[t2];
        out_bk[nk++] = (2ULL << 56) | (t2 << 21) | (t1 << 8);
        out_bk[nk++] = (6ULL << 56) | (c2 << 16) | (c1 << 8);
        out_bk[nk++] = (7ULL << 56) | (p2 << 21) | (t1 << 8);
        if (idx >= 3) {
            uint64_t t3 = seq[idx - 3];
            out_bk[nk++] = (3ULL << 56) | (t3 << 34) | (t2 << 21) | (t1 << 8);
            out_bk[nk++] = (4ULL << 56) | (t3 << 21) | (t1 << 8);
        }
    }
    return nk;
}

static inline int32_t build_l1_p2w_bkeys_live(
    int32_t idx, const uint16_t *seq, const uint8_t *cls_tok, const uint8_t *mh_bits,
    uint8_t dt0, uint8_t dt1, uint64_t out_bk[8]
) {
    /* Exact v19 _s2_split_tiers (6 tiers: 31..36) */
    (void)cls_tok;
    int32_t nk = 0;
    if (idx < 1) return 0;
    uint64_t t1 = seq[idx - 1];
    uint64_t s1 = (uint64_t)(mh_bits[(size_t)t1 * 8u + 4u] - 128u);
    if (dt0 < 128u) out_bk[nk++] = (31ULL << 56) | ((uint64_t)dt0 << 21) | (t1 << 8);
    if (dt1 < 128u) out_bk[nk++] = (32ULL << 56) | ((uint64_t)dt1 << 21) | (t1 << 8);
    if (idx >= 2) {
        uint64_t t2 = seq[idx - 2];
        uint64_t s2 = (uint64_t)(mh_bits[(size_t)t2 * 8u + 4u] - 128u);
        out_bk[nk++] = (33ULL << 56) | (s2 << 21) | (t1 << 8);
        if (dt0 < 128u) out_bk[nk++] = (34ULL << 56) | ((uint64_t)dt0 << 34) | (t2 << 21) | (t1 << 8);
        out_bk[nk++] = (35ULL << 56) | (s2 << 15) | (s1 << 8);
        if (idx >= 4) {
            uint64_t t3 = seq[idx - 3], t4 = seq[idx - 4];
            out_bk[nk++] = (36ULL << 56) | ((t4 & 0x7FFULL) << 47) | (t3 << 34) | (t2 << 21) | (t1 << 8);
        }
    }
    return nk;
}

/* Build L2 Stage-1 & static Stage-2 conjunction keys strictly from L1 latent stream! */
static inline int32_t lookup_l2_c1_live(
    int32_t t, int32_t mode_mask,
    const uint8_t *z_hist, const uint8_t *p_hist, const uint8_t *dyn_hist, const uint8_t *rtop_hist,
    const uint64_t *ht_c1_k, const uint32_t *ht_c1_v, uint64_t ht_c1_mask,
    uint32_t out_c1[24]
) {
    if (ht_c1_k == NULL) return 0;
    const uint8_t *z0 = z_hist + (size_t)t * 8u;
    const uint8_t *p0 = p_hist + (size_t)t * 4u;
    const uint8_t *d0 = dyn_hist + (size_t)t * 2u;
    const uint8_t *rt = rtop_hist + (size_t)t * 2u;

    uint64_t p1 = p0[0], p2 = p0[1], q1 = p0[2];
    uint64_t d1 = d0[0] & 15u, d2 = d0[1] & 15u;
    uint64_t za0 = z0[0], za1 = z0[1], zb0 = (uint64_t)(z0[2] - 32u);
    uint64_t role0 = (uint64_t)(z0[6] - 96u), spl0 = (uint64_t)(z0[7] - 112u);

    uint64_t keys[24];
    int32_t nk = 0;
    /* Group 1: Same-step */
    keys[nk++] = (1ULL << 56) | (p1 << 8) | p2;
    keys[nk++] = (2ULL << 56) | (p1 << 8) | q1;
    keys[nk++] = (3ULL << 56) | (p1 << 4) | d1;
    keys[nk++] = (4ULL << 56) | (p1 << 4) | d2;
    keys[nk++] = (5ULL << 56) | (za0 << 5) | zb0;
    keys[nk++] = (6ULL << 56) | (za0 << 9) | (za1 << 4) | spl0;

    /* Group 2: Temporal */
    if (mode_mask & 2) {
        if (t >= 1) {
            const uint8_t *z_1 = z_hist + (size_t)(t - 1) * 8u;
            const uint8_t *p_1 = p_hist + (size_t)(t - 1) * 4u;
            uint64_t za_1 = z_1[0], zb_1 = (uint64_t)(z_1[2] - 32u), p1_1 = p_1[0];
            uint64_t psb = (d0[0] >> 2) & 3u;
            keys[nk++] = (7ULL << 56) | (za_1 << 5) | za0;
            keys[nk++] = (8ULL << 56) | (zb_1 << 5) | zb0;
            keys[nk++] = (13ULL << 56) | (p1_1 << 8) | p1;
            keys[nk++] = (15ULL << 56) | (p1_1 << 10) | (psb << 8) | p1;
            if (t >= 2) {
                const uint8_t *z_2 = z_hist + (size_t)(t - 2) * 8u;
                const uint8_t *p_2 = p_hist + (size_t)(t - 2) * 4u;
                uint64_t za_2 = z_2[0], zb_2 = (uint64_t)(z_2[2] - 32u), p1_2 = p_2[0];
                keys[nk++] = (9ULL << 56) | (za_2 << 10) | (za_1 << 5) | za0;
                keys[nk++] = (10ULL << 56) | (zb_2 << 10) | (zb_1 << 5) | zb0;
                keys[nk++] = (11ULL << 56) | (za_2 << 5) | za0;
                keys[nk++] = (14ULL << 56) | (p1_2 << 16) | (p1_1 << 8) | p1;
                if (t >= 3) {
                    const uint8_t *z_3 = z_hist + (size_t)(t - 3) * 8u;
                    uint64_t za_3 = z_3[0];
                    uint64_t r_1 = (uint64_t)(z_1[6] - 96u), r_2 = (uint64_t)(z_2[6] - 96u), r_3 = (uint64_t)(z_3[6] - 96u);
                    keys[nk++] = (12ULL << 56) | (za_3 << 5) | za0;
                    keys[nk++] = (16ULL << 56) | (r_3 << 12) | (r_2 << 8) | (r_1 << 4) | role0;
                }
            }
        }
    }
    /* Group 3: Rolling Clause-Level Latent Discourse */
    if (mode_mask & 4) {
        if (rt[0] < 80u) {
            keys[nk++] = (17ULL << 56) | ((uint64_t)rt[0] << 5) | za0;
            keys[nk++] = (18ULL << 56) | ((uint64_t)rt[0] << 8) | p1;
            keys[nk++] = (19ULL << 56) | ((uint64_t)rt[0] << 5) | zb0;
            if (rt[1] < 80u) {
                keys[nk++] = (20ULL << 56) | ((uint64_t)rt[1] << 5) | za0;
                keys[nk++] = (21ULL << 56) | ((uint64_t)rt[0] << 11) | ((uint64_t)rt[1] << 4) | role0;
            }
        }
    }
    int32_t cnt = 0;
    for (int32_t i = 0; i < nk && cnt < 24; i++) {
        uint32_t cid = ht_lookup(ht_c1_k, ht_c1_v, ht_c1_mask, keys[i]);
        if (cid != 0xFFFFFFFFu) out_c1[cnt++] = cid;
    }
    return cnt;
}

static inline int32_t build_l2_static_c2_bkeys_live(
    int32_t t, int32_t mode_mask,
    const uint8_t *z_hist, const uint8_t *p_hist, const uint8_t *rtop_hist,
    uint64_t out_bk[8]
) {
    int32_t nk = 0;
    const uint8_t *z0 = z_hist + (size_t)t * 8u;
    const uint8_t *p0 = p_hist + (size_t)t * 4u;
    const uint8_t *rt = rtop_hist + (size_t)t * 2u;
    uint64_t za0 = z0[0], zb0 = (uint64_t)(z0[2] - 32u), p1 = p0[0];
    if (mode_mask & 2) {
        if (t >= 1) {
            const uint8_t *z_1 = z_hist + (size_t)(t - 1) * 8u;
            const uint8_t *p_1 = p_hist + (size_t)(t - 1) * 4u;
            uint64_t za_1 = z_1[0], zb_1 = (uint64_t)(z_1[2] - 32u), p1_1 = p_1[0];
            out_bk[nk++] = (47ULL << 56) | (za_1 << 13) | (za0 << 8);
            out_bk[nk++] = (48ULL << 56) | (zb_1 << 13) | (zb0 << 8);
            out_bk[nk++] = (49ULL << 56) | (p1_1 << 16) | (p1 << 8);
            if (t >= 2) {
                uint64_t za_2 = z_hist[(size_t)(t - 2) * 8u + 0u];
                out_bk[nk++] = (50ULL << 56) | (za_2 << 18) | (za_1 << 13) | (za0 << 8);
            }
        }
    }
    if ((mode_mask & 4) && rt[0] < 80u) {
        out_bk[nk++] = (51ULL << 56) | ((uint64_t)rt[0] << 13) | (za0 << 8);
    }
    return nk;
}

/* Online rollout generator for a SINGLE prompt: supports Flat L1 (has_l2=0) OR Stacked L1 -> L2 (has_l2=1) */
void generate_rollout_v24_c(
    int32_t         prompt_len,
    int32_t         max_new,
    int32_t         top_k,         /* 1 = greedy, >1 = pure-int EXP_LUT top-K */
    int32_t         has_l2,        /* 0 = Flat L1 only, 1 = Stacked L1 -> L2 */
    int32_t         mode_mask,
    int32_t         V,
    int32_t         C_cls,
    uint16_t        nl_id,
    const uint16_t *prompt_ids,
    const uint8_t  *mh_bits,
    const uint8_t  *is_glue,
    const uint8_t  *pos_tok,
    const uint8_t  *topic_tok,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const uint16_t *cls_members,
    const uint16_t *parity_toks,
    const uint8_t  *rare_tok,
    const uint8_t  *cid_is_local,
    /* L1 HTs */
    const uint64_t *ht_cls_k, const uint32_t *ht_cls_v, uint64_t ht_cls_mask,
    const uint64_t *ht_p2c_k, const uint32_t *ht_p2c_v, uint64_t ht_p2c_mask,
    const uint64_t *ht1_k,    const uint32_t *ht1_v,    uint64_t ht1_mask,
    const uint64_t *ht2_k,    const uint32_t *ht2_v,    uint64_t ht2_mask,
    /* L1 Sparse CSR int8 weights */
    const uint32_t *c_rp,   const uint8_t *c_ci,   const int8_t *c_vi8,
    const uint32_t *mh1_rp, const uint8_t *mh1_ci, const int8_t *mh1_vi8,
    const uint32_t *cs_rp,  const uint8_t *cs_ci,  const int8_t *cs_vi8,
    const uint32_t *p2c_rp, const uint8_t *p2c_ci, const int8_t *p2c_vi8,
    const uint32_t *w_rp,   const uint8_t *w_ci,   const int8_t *w_vi8,
    const uint32_t *mh2_rp, const uint8_t *mh2_ci, const int8_t *mh2_vi8,
    const uint32_t *ws_rp,  const uint8_t *ws_ci,  const int8_t *ws_vi8,
    const uint32_t *p2w_rp, const uint8_t *p2w_ci, const int8_t *p2w_vi8,
    const int32_t  *bias_cls, const int32_t *w_echo_cls,
    const int32_t  *bias_wrd, const int32_t *w_echo_wrd,
    /* L2 Codebooks + HTs + Sparse CSR int8 weights (nullable if has_l2 == 0) */
    const uint64_t *proto_A, const uint64_t *proto_B, const uint64_t *proto_Dsplit, const uint8_t *macro_role16,
    const uint64_t *ht_l2c1_k, const uint32_t *ht_l2c1_v, uint64_t ht_l2c1_mask,
    const uint64_t *ht_l2c2_k, const uint32_t *ht_l2c2_v, uint64_t ht_l2c2_mask,
    const uint32_t *p1_rp,  const uint8_t *p1_ci,  const int8_t *p1_vi8,
    const uint32_t *c1_rp,  const uint8_t *c1_ci,  const int8_t *c1_vi8,
    const uint32_t *p2_rp,  const uint8_t *p2_ci,  const int8_t *p2_vi8,
    const uint32_t *c2_rp,  const uint8_t *c2_ci,  const int8_t *c2_vi8,
    const int32_t  *bias_cls_res, const int32_t *bias_wrd_res,
    const int32_t  *exp_lut, int32_t exp_lut_len,
    uint64_t        seed,
    uint16_t       *out_seq /* [prompt_len + max_new] */
) {
    int32_t max_L = prompt_len + max_new;
    if (max_L > 512) max_L = 512;
    uint16_t seq[512];
    for (int32_t i = 0; i < prompt_len; i++) seq[i] = prompt_ids[i];

    /* Persistent L1 state */
    uint8_t ring_sem[96][4]; memset(ring_sem, 255, sizeof(ring_sem));
    int16_t sem_cnt[128];    memset(sem_cnt, 0, sizeof(sem_cnt));
    uint8_t ring_top[64];    memset(ring_top, 56, sizeof(ring_top));
    int16_t top_cnt[56];     memset(top_cnt, 0, sizeof(top_cnt));
    uint8_t par[3] = {0, 0, 0};
    int32_t since_nl = 0;

    /* Persistent L2 latent history & 48-step rolling clause state */
    uint8_t z_hist[512 * 8];
    uint8_t p_hist[512 * 4];
    uint8_t dyn_hist[512 * 2];
    uint8_t z_roll[512 * 6];
    uint8_t z_rcnt[512];
    uint8_t rtop_hist[512 * 2];
    uint8_t ring_z[48][5];   memset(ring_z, 255, sizeof(ring_z));
    int16_t z_cnt[80];       memset(z_cnt, 0, sizeof(z_cnt));

    int32_t prev_sc_c[256];  memset(prev_sc_c, 0, sizeof(prev_sc_c));
    uint8_t surp_hist = 0u;
    uint64_t rng = seed ? seed : 0x243f6a8885a308d3ULL;
    int32_t lut_max = exp_lut_len - 1;

    /* Run online from t = 0 .. prompt_len + max_new - 1:
     * For t < prompt_len, seq[t] is already known (teacher-force latent state warmup!).
     * For t >= prompt_len, sample seq[t] causally from seq[0..t-1]! */
    for (int32_t t = 0; t < max_L; t++) {
        uint8_t st_bits[12]; uint8_t sc = 0u;
        uint8_t dt0 = 128u, dt1 = 128u, toptop = 56u;
        uint16_t et[16]; uint8_t ech[16]; uint8_t ec = 0u;

        if (t > 0) {
            uint16_t prev = seq[t - 1];
            if (prev == nl_id) { since_nl = 0; par[0] = par[1] = par[2] = 0; }
            else since_nl++;
            for (int pi = 0; pi < 3; pi++) {
                if (parity_toks[pi] != 65535u && prev == parity_toks[pi]) par[pi] ^= 1u;
            }
            int tslot = (t - 1) & 63;
            uint8_t old_tp = ring_top[tslot];
            if (old_tp < 56u && top_cnt[old_tp] > 0) top_cnt[old_tp]--;
            uint8_t new_tp = topic_tok[prev];
            ring_top[tslot] = new_tp;
            if (new_tp < 56u) top_cnt[new_tp]++;
            int tb0 = -1, tc0 = 1;
            for (int b = 0; b < 56; b++) if (top_cnt[b] > tc0) { tc0 = top_cnt[b]; tb0 = b; }
            toptop = (tb0 >= 0) ? (uint8_t)tb0 : 56u;

            int slot = (t - 1) % 96;
            for (int k = 0; k < 4; k++) {
                uint8_t ob = ring_sem[slot][k];
                if (ob < 128u && sem_cnt[ob] > 0) sem_cnt[ob]--;
            }
            if (!is_glue[prev]) {
                const uint8_t *mb = mh_bits + (size_t)prev * 8u + 4u;
                for (int k = 0; k < 4; k++) {
                    uint8_t b = mb[k];
                    if (b >= 128u) { uint8_t sb = (uint8_t)(b - 128u); ring_sem[slot][k] = sb; sem_cnt[sb]++; }
                    else ring_sem[slot][k] = 255u;
                }
            } else {
                for (int k = 0; k < 4; k++) ring_sem[slot][k] = 255u;
            }
            int best_b[6] = {-1, -1, -1, -1, -1, -1};
            int best_c[6] = {1, 1, 1, 1, 1, 1};
            for (int b = 0; b < 128; b++) {
                int c = sem_cnt[b];
                if (c <= best_c[5]) continue;
                int pos = 5;
                while (pos > 0 && c > best_c[pos - 1]) { best_c[pos]=best_c[pos-1]; best_b[pos]=best_b[pos-1]; pos--; }
                best_c[pos] = c; best_b[pos] = b;
            }
            for (int k = 0; k < 6; k++) if (best_b[k] >= 0) st_bits[sc++] = (uint8_t)best_b[k];
            dt0 = (best_b[0] >= 0) ? (uint8_t)best_b[0] : 128u;
            dt1 = (best_b[1] >= 0) ? (uint8_t)best_b[1] : 128u;
            if (par[0]) st_bits[sc++] = 128u;
            if (par[1]) st_bits[sc++] = 129u;
            if (par[2]) st_bits[sc++] = 130u;
            if (since_nl >= 10) st_bits[sc++] = 131u;
            if (since_nl >= 36) st_bits[sc++] = 132u;

            /* 512-tok dynamic cache */
            uint16_t used_tok[16];
            uint16_t t1 = seq[t - 1];
            uint16_t t2 = (t >= 2) ? seq[t - 2] : 65535u;
            uint16_t t3 = (t >= 3) ? seq[t - 3] : 65535u;
            uint8_t p2 = (t >= 2) ? pos_tok[t2] : 255u;
            uint8_t c2 = (t >= 2) ? tok_to_cls[t2] : 255u;
            int32_t win_lo = (t > 512) ? (t - 512) : 0;
            int32_t sem_lo = (t > 256) ? (t - 256) : 0;
            int32_t rare_lo = (t > 384) ? (t - 384) : 0;
            for (int32_t p = t - 2; p >= win_lo && ec < 6; p--) {
                if (seq[p] != t1) continue;
                uint8_t ch = 255u;
                if (p >= 2 && seq[p - 1] == t2 && seq[p - 2] == t3) ch = 0u;
                else if (p >= 1 && seq[p - 1] == t2) ch = 1u;
                else if (p >= 1 && p >= sem_lo && tok_to_cls[seq[p - 1]] == c2) ch = 2u;
                else if (p >= 1 && p >= sem_lo && pos_tok[seq[p - 1]] == p2) ch = 3u;
                if (ch == 255u) continue;
                uint16_t cand = seq[p + 1];
                int dup = 0; for (uint8_t u = 0; u < ec; u++) if (used_tok[u] == cand) { dup = 1; break; }
                if (!dup) { used_tok[ec] = cand; et[ec] = cand; ech[ec] = ch; ec++; }
            }
            for (int32_t p = t - 1; p >= rare_lo && ec < 16; p--) {
                uint16_t cand = seq[p];
                if (!rare_tok[cand]) continue;
                int dup = 0; for (uint8_t u = 0; u < ec; u++) if (used_tok[u] == cand) { dup = 1; break; }
                if (!dup) { used_tok[ec] = cand; et[ec] = cand; ech[ec] = 4u; ec++; }
            }
        }

        /* Compute L1 Stage-1 logits (needed at every t when has_l2=1, or at t>=prompt_len when has_l2=0) */
        int32_t sc_c[256], sc_ctx[256], sc_p2[256];
        uint16_t mh_rows[24];
        int32_t n_mh = 0;

        if (has_l2 || t >= prompt_len) {
            uint8_t prev_surp_bin = 0u;
            if (t >= 2) {
                int32_t c_prev = (int32_t)tok_to_cls[seq[t - 1]];
                int32_t s_prev = prev_sc_c[c_prev];
                int32_t rank = 0;
                for (int32_t c = 0; c < C_cls; c++) if (prev_sc_c[c] > s_prev) rank++;
                if (rank == 0) prev_surp_bin = 0u;
                else if (rank <= 3) prev_surp_bin = 1u;
                else if (rank <= 15) prev_surp_bin = 2u;
                else prev_surp_bin = 3u;
                surp_hist = (uint8_t)(((surp_hist << 1) | ((rank >= 4) ? 1u : 0u)) & 0x0Fu);
            }
            uint8_t streak = (uint8_t)popcnt64((uint64_t)surp_hist);
            if (streak > 3u) streak = 3u;

            memcpy(sc_c, bias_cls, (size_t)C_cls * sizeof(int32_t));
            memset(sc_ctx, 0, (size_t)C_cls * sizeof(int32_t));
            memset(sc_p2, 0, (size_t)C_cls * sizeof(int32_t));

            if (t > 0) {
                n_mh = gather_mh_rows_v24(t, seq, mh_bits, mh_rows);
                uint32_t cids[16];
                int32_t kc = lookup_l1_cls_live(t, seq, tok_to_cls, pos_tok, toptop, ht_cls_k, ht_cls_v, ht_cls_mask, cids);
                for (int32_t j = 0; j < kc; j++) {
                    uint32_t cid = cids[j];
                    if (cid_is_local[cid]) {
                        for (uint32_t p = c_rp[cid], p1 = c_rp[cid + 1]; p < p1; p++) sc_c[c_ci[p]] += ((int32_t)c_vi8[p]) << 2;
                    } else {
                        for (uint32_t p = c_rp[cid], p1 = c_rp[cid + 1]; p < p1; p++) {
                            uint8_t col = c_ci[p]; int32_t v = ((int32_t)c_vi8[p]) << 2;
                            sc_c[col] += v; sc_ctx[col] += v;
                        }
                    }
                }
                for (int32_t j = 0; j < n_mh; j++) {
                    uint32_t mid = mh_rows[j];
                    for (uint32_t p = mh1_rp[mid], p1 = mh1_rp[mid + 1]; p < p1; p++) {
                        uint8_t col = mh1_ci[p]; int32_t v = (int32_t)mh1_vi8[p];
                        sc_c[col] += v; sc_ctx[col] += v;
                    }
                }
                for (uint8_t j = 0; j < sc; j++) {
                    uint32_t sb = st_bits[j];
                    for (uint32_t p = cs_rp[sb], p1 = cs_rp[sb + 1]; p < p1; p++) {
                        uint8_t col = cs_ci[p]; int32_t v = ((int32_t)cs_vi8[p]) << 1;
                        sc_c[col] += v; sc_ctx[col] += v;
                    }
                }
                uint32_t p2ids[20];
                int32_t kp2 = lookup_l1_p2c_live(t, seq, tok_to_cls, mh_bits, dt0, dt1, ht_p2c_k, ht_p2c_v, ht_p2c_mask, p2ids);
                for (int32_t j = 0; j < kp2; j++) {
                    uint32_t pid = p2ids[j];
                    for (uint32_t p = p2c_rp[pid], p1 = p2c_rp[pid + 1]; p < p1; p++) {
                        uint8_t col = p2c_ci[p]; int32_t v = ((int32_t)p2c_vi8[p]) << 1;
                        sc_c[col] += v; sc_ctx[col] += v; sc_p2[col] += v;
                    }
                }
                uint8_t cls_seen_ch[16], cls_e_list[16]; int32_t n_cls_e = 0;
                for (uint8_t j = 0; j < ec; j++) {
                    uint8_t cc = tok_to_cls[et[j]], ch = ech[j];
                    int found = 0;
                    for (int32_t u = 0; u < n_cls_e; u++) {
                        if (cls_e_list[u] == cc) { if (ch < cls_seen_ch[u]) cls_seen_ch[u] = ch; found = 1; break; }
                    }
                    if (!found && n_cls_e < 16) { cls_e_list[n_cls_e] = cc; cls_seen_ch[n_cls_e] = ch; n_cls_e++; }
                }
                for (int32_t u = 0; u < n_cls_e; u++) {
                    int32_t v = w_echo_cls[cls_seen_ch[u]];
                    sc_c[cls_e_list[u]] += v; sc_ctx[cls_e_list[u]] += v;
                }
            }
            memcpy(prev_sc_c, sc_c, (size_t)C_cls * sizeof(int32_t));

            if (has_l2) {
                /* Compute Z_roll[t] from strictly past ring_z */
                uint8_t *rr = z_roll + (size_t)t * 6u;
                uint8_t *rt = rtop_hist + (size_t)t * 2u;
                int32_t bb[6] = {-1,-1,-1,-1,-1,-1}, bc[6] = {1,1,1,1,1,1};
                for (int32_t b = 0; b < 80; b++) {
                    int32_t c = z_cnt[b];
                    if (c <= bc[5]) continue;
                    int32_t pos = 5;
                    while (pos > 0 && c > bc[pos - 1]) { bc[pos]=bc[pos-1]; bb[pos]=bb[pos-1]; pos--; }
                    bc[pos] = c; bb[pos] = b;
                }
                uint8_t rc = 0u;
                for (int32_t k = 0; k < 6; k++) if (bb[k] >= 0) rr[rc++] = (uint8_t)bb[k];
                z_rcnt[t] = rc;
                rt[0] = (bb[0] >= 0) ? (uint8_t)bb[0] : 80u;
                rt[1] = (bb[1] >= 0) ? (uint8_t)bb[1] : 80u;

                /* Emit 8-hot L1 latent code z[t] */
                uint64_t mf[4], mc[4], mp2[4];
                uint8_t p4[4], q4[4]; int32_t s0=0, s1=0, qs0=0, qs1=0;
                topk_bitmask_256(sc_c,   24, 0, mf,  p4, &s0, &s1);
                topk_bitmask_256(sc_ctx, 24, 0, mc,  q4, &qs0, &qs1);
                topk_bitmask_256(sc_p2,  16, 1, mp2, NULL, NULL, NULL);
                int32_t margin = s0 - s1;
                uint8_t mbin = (margin < 48) ? 0u : ((margin < 128) ? 1u : ((margin < 256) ? 2u : 3u));
                uint8_t cbin = 3u;
                if (p4[0] == q4[0]) cbin = 0u;
                else if (p4[0]==q4[1] || p4[0]==q4[2] || p4[0]==q4[3]) cbin = 1u;
                else if (q4[0]==p4[1] || q4[0]==p4[2] || q4[0]==p4[3]) cbin = 2u;

                uint8_t *pt = p_hist + (size_t)t * 4u;
                pt[0] = p4[0]; pt[1] = p4[1]; pt[2] = q4[0]; pt[3] = q4[1];
                uint8_t *dy = dyn_hist + (size_t)t * 2u;
                dy[0] = (uint8_t)((prev_surp_bin << 2) | mbin);
                dy[1] = (uint8_t)((cbin << 2) | streak);

                uint8_t *zt = z_hist + (size_t)t * 8u;
                match_proto32_top2(mf, proto_A, 0u, &zt[0], &zt[1]);
                match_proto32_top2(mc, proto_B, 32u, &zt[2], &zt[3]);
                zt[4] = (uint8_t)(64u + (dy[0] & 15u));
                zt[5] = (uint8_t)(80u + (dy[1] & 15u));
                zt[6] = (uint8_t)(96u + (macro_role16[pt[0]] & 15u));
                zt[7] = match_proto15_top1(mp2, proto_Dsplit, 112u);

                /* Push z[t] into rolling ring for t+1..t+48 */
                int32_t zslot = t % 48;
                for (int32_t k = 0; k < 5; k++) {
                    uint8_t ob = ring_z[zslot][k];
                    if (ob < 80u && z_cnt[ob] > 0) z_cnt[ob]--;
                }
                uint8_t nb[5] = { zt[0], zt[1], zt[2], zt[3], (zt[7] < 127u) ? (uint8_t)(64u + (zt[7] - 112u)) : 255u };
                for (int32_t k = 0; k < 5; k++) {
                    ring_z[zslot][k] = nb[k];
                    if (nb[k] < 80u) z_cnt[nb[k]]++;
                }
            }
        }

        if (t < prompt_len) continue; /* Warmup step done */

        /* Add L2 Stage-1 residual if has_l2 */
        uint16_t prows[64];
        int32_t n_pos = 0;
        int32_t half_scale = (mode_mask & 16) ? 1 : 0;
        int32_t conj_lsh = half_scale ? 0 : 1;
        if (has_l2) {
            for (int32_t c = 0; c < C_cls; c++) sc_c[c] += bias_cls_res[c];
            n_pos = gather_l2_pos_rows(t, mode_mask, z_hist, z_roll, z_rcnt, prows);
            if (half_scale && n_pos > 0) {
                int32_t pacc[256]; memset(pacc, 0, (size_t)C_cls * sizeof(int32_t));
                for (int32_t j = 0; j < n_pos; j++) {
                    uint32_t pr = prows[j];
                    for (uint32_t p = p1_rp[pr], p1 = p1_rp[pr + 1]; p < p1; p++) pacc[p1_ci[p]] += (int32_t)p1_vi8[p];
                }
                for (int32_t c = 0; c < C_cls; c++) sc_c[c] += (pacc[c] >> 1);
            } else {
                for (int32_t j = 0; j < n_pos; j++) {
                    uint32_t pr = prows[j];
                    for (uint32_t p = p1_rp[pr], p1 = p1_rp[pr + 1]; p < p1; p++) sc_c[p1_ci[p]] += (int32_t)p1_vi8[p];
                }
            }
            uint32_t l2c1[24];
            int32_t kl2 = lookup_l2_c1_live(t, mode_mask, z_hist, p_hist, dyn_hist, rtop_hist, ht_l2c1_k, ht_l2c1_v, ht_l2c1_mask, l2c1);
            for (int32_t j = 0; j < kl2; j++) {
                uint32_t cid = l2c1[j];
                for (uint32_t p = c1_rp[cid], p1 = c1_rp[cid + 1]; p < p1; p++) sc_c[c1_ci[p]] += ((int32_t)c1_vi8[p]) << conj_lsh;
            }
        }

        /* Top-6 Stage-1 -> Stage-2 joint token probabilities */
        int32_t top_c[6] = {-1,-1,-1,-1,-1,-1};
        int32_t top_s[6] = {-1000000000,-1000000000,-1000000000,-1000000000,-1000000000,-1000000000};
        for (int32_t c = 0; c < C_cls; c++) {
            int32_t s = sc_c[c];
            if (s <= top_s[5]) continue;
            int pos = 5;
            while (pos > 0 && s > top_s[pos - 1]) { top_s[pos]=top_s[pos-1]; top_c[pos]=top_c[pos-1]; pos--; }
            top_s[pos] = s; top_c[pos] = c;
        }
        int32_t c_max_s = top_s[0];

        uint64_t bk1[12], bk2[8], bk_l2s[8];
        int32_t nb1 = build_l1_wrd_bkeys_live(t, seq, tok_to_cls, pos_tok, toptop, bk1);
        int32_t nb2 = build_l1_p2w_bkeys_live(t, seq, tok_to_cls, mh_bits, dt0, dt1, bk2);
        int32_t nbl2s = has_l2 ? build_l2_static_c2_bkeys_live(t, mode_mask, z_hist, p_hist, rtop_hist, bk_l2s) : 0;

        uint64_t cand_p[16]; uint16_t cand_tok[16];
        int32_t n_cand = 0;
        int32_t kcap = (top_k > 1 && top_k <= 16) ? top_k : 4;

        for (int k = 0; k < 6; k++) {
            int32_t ck = top_c[k];
            if (ck < 0) continue;
            int32_t cg = c_max_s - top_s[k];
            if (cg > lut_max) continue;
            uint64_t p_cls_q = (uint64_t)(uint32_t)exp_lut[cg];
            if (p_cls_q == 0ULL) continue;

            uint16_t coff = cls_off[ck];
            int32_t Mc = (int32_t)(cls_off[ck + 1] - coff);
            if (Mc == 1) {
                uint64_t jp = p_cls_q << 16;
                uint16_t tok_id = cls_members[coff];
                /* mild 3-gram no-repeat guard for K>1 (identical across Flat & Stacked!) */
                if (top_k > 1 && t >= 3) {
                    for (int32_t b = (t > 48 ? t - 48 : 0); b <= t - 3; b++) {
                        if (seq[b] == seq[t - 2] && seq[b + 1] == seq[t - 1] && seq[b + 2] == tok_id) { jp >>= 6; break; }
                    }
                }
                int pos = n_cand;
                if (pos < kcap) n_cand++;
                else if (jp <= cand_p[kcap - 1]) continue;
                else pos = kcap - 1;
                while (pos > 0 && jp > cand_p[pos - 1]) { cand_p[pos]=cand_p[pos-1]; cand_tok[pos]=cand_tok[pos-1]; pos--; }
                cand_p[pos] = jp; cand_tok[pos] = tok_id;
                continue;
            }

            int32_t sc_wrd[256];
            eval_l1_stage2_for_class(
                t, ck, Mc, coff, V, C_cls, 1, 1,
                n_mh, mh_rows, sc, st_bits, ec, et, ech, tok_to_cls, tok_to_loc,
                (uint8_t)nb1, bk1, ht1_k, ht1_v, ht1_mask, (uint8_t)nb2, bk2, ht2_k, ht2_v, ht2_mask,
                NULL, NULL, NULL, NULL, NULL, NULL,
                w_rp, w_ci, w_vi8, mh2_rp, mh2_ci, mh2_vi8, ws_rp, ws_ci, ws_vi8, p2w_rp, p2w_ci, p2w_vi8,
                bias_wrd, w_echo_wrd, sc_wrd
            );
            if (has_l2) {
                uint8_t w1 = 0u, w2 = 0u;
                top2_local_wrd(sc_wrd, Mc, &w1, &w2);
                uint64_t dyn_bk[6];
                int32_t ndyn = build_dyn_wtop_bkeys(
                    w1, w2, dyn_hist[(size_t)t * 2u], z_hist[(size_t)t * 8u + 0u], z_hist[(size_t)t * 8u + 2u],
                    (t >= 1) ? z_hist[(size_t)(t - 1) * 8u + 0u] : 255u,
                    rtop_hist[(size_t)t * 2u], mode_mask, dyn_bk
                );
                add_res_stage2_for_class(
                    ck, Mc, coff, V, C_cls, 1, half_scale, n_pos, prows,
                    (uint8_t)nbl2s, bk_l2s, ndyn, dyn_bk, ht_l2c2_k, ht_l2c2_v, ht_l2c2_mask,
                    NULL, NULL, NULL, p2_rp, p2_ci, p2_vi8, c2_rp, c2_ci, c2_vi8,
                    bias_wrd_res, sc_wrd
                );
            }

            int32_t wm_max = sc_wrd[0];
            for (int32_t m = 1; m < Mc; m++) if (sc_wrd[m] > wm_max) wm_max = sc_wrd[m];
            uint64_t wtot = 0ULL;
            int32_t q_loc[256];
            for (int32_t m = 0; m < Mc; m++) {
                int32_t g = wm_max - sc_wrd[m]; if (g > lut_max) g = lut_max;
                q_loc[m] = exp_lut[g]; wtot += (uint64_t)q_loc[m];
            }
            if (wtot == 0ULL) continue;
            for (int32_t m = 0; m < Mc; m++) {
                uint64_t jp = (p_cls_q * (((uint64_t)(uint32_t)q_loc[m]) << 16)) / wtot;
                uint16_t tok_id = cls_members[coff + m];
                if (top_k > 1 && t >= 3) {
                    for (int32_t b = (t > 48 ? t - 48 : 0); b <= t - 3; b++) {
                        if (seq[b] == seq[t - 2] && seq[b + 1] == seq[t - 1] && seq[b + 2] == tok_id) { jp >>= 6; break; }
                    }
                }
                int pos = n_cand;
                if (pos < kcap) n_cand++;
                else if (jp <= cand_p[kcap - 1]) continue;
                else pos = kcap - 1;
                while (pos > 0 && jp > cand_p[pos - 1]) { cand_p[pos]=cand_p[pos-1]; cand_tok[pos]=cand_tok[pos-1]; pos--; }
                cand_p[pos] = jp; cand_tok[pos] = tok_id;
            }
        }

        uint16_t chosen = (n_cand > 0) ? cand_tok[0] : 0u;
        if (top_k > 1 && n_cand > 1) {
            uint64_t sum_p = 0ULL;
            for (int32_t i = 0; i < n_cand; i++) sum_p += cand_p[i];
            if (sum_p > 0ULL) {
                uint64_t r = xorshift64star(&rng) % sum_p;
                uint64_t acc = 0ULL;
                for (int32_t i = 0; i < n_cand; i++) {
                    acc += cand_p[i];
                    if (r < acc) { chosen = cand_tok[i]; break; }
                }
            }
        }
        seq[t] = chosen;
    }

    for (int32_t i = 0; i < max_L; i++) out_seq[i] = seq[i];
}
