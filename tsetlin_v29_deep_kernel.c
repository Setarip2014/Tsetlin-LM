/*
 * tsetlin_v29_deep_kernel.c
 *
 * Pure-Integer, Zero-Float, Zero-BPTT Deep Compositional Tsetlin Architecture (`v29`):
 *   Deterministic per-thread AVX2 accumulation (ZERO atomics in inner loops!).
 *   Four cleanly ablatable architectural upgrades:
 *     1. `use_tok_emb`   : Collision-free learned per-token int8 embeddings `W1_tok_u[V, H1]`
 *                          + per-token 4-bank retention gates `W1_tok_gb[V, 4]` alongside
 *                          shared unsupervised `v19` multi-hot codes `W1_mh_u/g[256, H1]`.
 *     2. `use_delta_mem` : 4-head 32x32 (`8 KB` SRAM) Zero-Float Bipolar Fast-Weight Delta-Rule
 *                          Associative Memory:
 *                            - H0: Exact unigram key `tok_key[x_{t-1}]` (decay 14/16)
 *                            - H1: Exact bigram XOR key `tok_key[x_{t-1}] * tok_key2[x_{t-2}]` (decay 15/16)
 *                            - H2: Learned fast Bank-0 key `s1[0..31]` (decay 31/32)
 *                            - H3: Learned medium Bank-2 key `s1[128..159]` (decay 63/64)
 *                          Binds `key -> val_code[y_tok]` (16b class code + 16b word code),
 *                          providing BOTH direct 1-cycle XNOR-POPCNT Stage-1/Stage-2 induction
 *                          (`w_mem_cls[4]`, `w_mem_wrd[4]`) AND 128 recalled bits into Layer-2!
 *     3. `H2 > 0`        : Layer-2 Cross-Bank Gated SwiGLU-Boolean Composition (`H2 = 256|512`)
 *                          mixing all 4 L1 banks + 128 fast-weight recall bits, with selectable
 *                          activation bandwidth:
 *                            - `l2_act_mode == 0`: Ternary `{-1, 0, +1}` (add/sub only, 0 multiplies)
 *                            - `l2_act_mode == 1`: Gated `int4` `{-7..+7}` pure-integer SwiGLU
 *                          Trained via exact local `Int-TP` (`L2 -> L1`) + `Int-eProp` (ZERO BPTT!).
 *     4. `solo_mode`     : Run standalone with zero `v20` n-gram clauses (`base_cls = base_wrd = NULL`).
 *
 * Audit target: 0 floating-point instructions under
 *   `gcc -O3 -march=native -fopenmp -Wall -Wextra -Werror -shared -fPIC`.
 */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>

#define V29_MAX_H1   256
#define V29_MAX_H2   512
#define V29_MAX_Z    384   /* 256 (L1) + 128 (4x32 Bipolar-Delta recall) */
#define V29_MEM_H    4
#define V29_MEM_D    32
#define V29_MEM_DIM  128   /* 4 * 32 */
#define V29_MAX_V    8192
#define V29_MAX_T    2

static inline int32_t clamp_i32(int32_t x, int32_t lo, int32_t hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline int16_t clamp_i16(int32_t x, int32_t lo, int32_t hi) {
    if (x < lo) return (int16_t)lo;
    if (x > hi) return (int16_t)hi;
    return (int16_t)x;
}

static inline int32_t shr_trunc(int32_t x, int32_t sh) {
    if (sh <= 0) return x;
    int32_t mask = (1 << sh) - 1;
    return (x + ((x >> 31) & mask)) >> sh;
}

static inline int32_t shr4_round(int32_t x) {
    return (x + 8 + (x >> 31)) >> 4;
}

static inline int32_t q6_to_i8(int16_t w) {
    int32_t x = (int32_t)w;
    int32_t v = (x + 32 + (x >> 31)) >> 6;
    if (v < -127) v = -127;
    if (v > 127) v = 127;
    return v;
}

static inline int32_t int_tanh_q8(int32_t ur) {
    int32_t neg = (ur < 0);
    int32_t ax = neg ? -ur : ur;
    int32_t y;
    if (ax <= 128)      y = ax - (ax >> 4);
    else if (ax <= 256) y = 120 + (((ax - 128) * 5) >> 3);
    else if (ax <= 512) y = 200 + (((ax - 256) * 3) >> 4);
    else if (ax <= 768) y = 248 + ((ax - 512) >> 5);
    else                y = 256;
    return neg ? -y : y;
}

static inline int32_t binary_ste_gate(int32_t delta, int32_t m_val, uint8_t h_val, int32_t margin_h) {
    if (delta == 0) return 0;
    int32_t abs_m = (m_val >= 0) ? m_val : -m_val;
    if (abs_m < margin_h) return delta;
    int32_t want_on = (delta > 0) ? 1 : 0;
    if ((int32_t)h_val != want_on) return shr_trunc(delta, 1);
    return 0;
}

static inline void int_boltzmann_q16(
    const int32_t *scores, int32_t n, const int32_t *exp_lut, int32_t lut_len, int32_t *probs_q16
) {
    int32_t smax = scores[0];
    for (int32_t i = 1; i < n; i++) if (scores[i] > smax) smax = scores[i];
    int32_t lmax = lut_len - 1;
    uint64_t tot = 0ULL;
    for (int32_t i = 0; i < n; i++) {
        int32_t g = smax - scores[i];
        if (g > lmax) g = lmax;
        int32_t q = exp_lut[g];
        probs_q16[i] = q;
        tot += (uint64_t)(uint32_t)q;
    }
    if (tot == 0ULL) tot = 1ULL;
    for (int32_t i = 0; i < n; i++) {
        probs_q16[i] = (int32_t)((((uint64_t)(uint32_t)probs_q16[i]) << 16) / tot);
    }
}

static inline void l1adam_i16(
    int64_t n, int16_t *W, int8_t *W_i8, int32_t *acc, int32_t *mom, int32_t *vrms,
    int32_t step_q6, int32_t eps, int32_t wd_shift, int32_t w_cap
) {
    if (step_q6 <= 0) {
        memset(acc, 0, (size_t)n * sizeof(int32_t));
        return;
    }
    int64_t eps_q4 = (int64_t)eps << 4;
    for (int64_t i = 0; i < n; i++) {
        int32_t g = acc[i];
        acc[i] = 0;
        int64_t g_q4 = (int64_t)clamp_i32(g, -60000000, 60000000) << 4;
        int64_t ag_q4 = (g_q4 >= 0) ? g_q4 : -g_q4;
        int64_t m_num = (int64_t)mom[i] * 7 + g_q4;
        int64_t m = (m_num >= 0) ? (m_num >> 3) : -((-m_num) >> 3);
        int64_t v = ((int64_t)vrms[i] * 15 + ag_q4) >> 4;
        if (m >  1000000000LL) m =  1000000000LL;
        else if (m < -1000000000LL) m = -1000000000LL;
        if (v >  1000000000LL) v =  1000000000LL;
        mom[i] = (int32_t)m;
        vrms[i] = (int32_t)v;
        int64_t denom = v + eps_q4;
        int32_t dw = (int32_t)((m * (int64_t)step_q6) / denom);
        if (dw > step_q6 * 2) dw = step_q6 * 2;
        else if (dw < -step_q6 * 2) dw = -step_q6 * 2;
        int32_t wv = (int32_t)W[i];
        if (wd_shift > 0) wv -= shr_trunc(wv, wd_shift);
        W[i] = clamp_i16(wv + dw, -w_cap, w_cap);
        if (W_i8 != NULL) W_i8[i] = (int8_t)q6_to_i8(W[i]);
    }
}

static inline void l1adam_i32(
    int64_t n, int32_t *B, int32_t *B_eff, int32_t eff_rsh,
    int32_t *acc, int32_t *mom, int32_t *vrms,
    int32_t step_q6, int32_t eps, int32_t b_cap
) {
    if (step_q6 <= 0) {
        memset(acc, 0, (size_t)n * sizeof(int32_t));
        return;
    }
    int64_t eps_q4 = (int64_t)eps << 4;
    for (int64_t i = 0; i < n; i++) {
        int32_t g = acc[i];
        acc[i] = 0;
        int64_t g_q4 = (int64_t)clamp_i32(g, -60000000, 60000000) << 4;
        int64_t ag_q4 = (g_q4 >= 0) ? g_q4 : -g_q4;
        int64_t m_num = (int64_t)mom[i] * 7 + g_q4;
        int64_t m = (m_num >= 0) ? (m_num >> 3) : -((-m_num) >> 3);
        int64_t v = ((int64_t)vrms[i] * 15 + ag_q4) >> 4;
        if (m >  1000000000LL) m =  1000000000LL;
        else if (m < -1000000000LL) m = -1000000000LL;
        if (v >  1000000000LL) v =  1000000000LL;
        mom[i] = (int32_t)m;
        vrms[i] = (int32_t)v;
        int64_t denom = v + eps_q4;
        int32_t db = (int32_t)((m * (int64_t)step_q6) / denom);
        if (db > step_q6 * 2) db = step_q6 * 2;
        else if (db < -step_q6 * 2) db = -step_q6 * 2;
        B[i] = clamp_i32(B[i] + db, -b_cap, b_cap);
        if (B_eff != NULL) B_eff[i] = shr_trunc(B[i], eff_rsh);
    }
}

/* -------------------------------------------------------------------------
 * Zero-Float 4-Head 32x32 Bipolar Fast-Weight Delta-Rule Memory (8 KB SRAM)
 *   Head 0: exact unigram key  (x_{t-1})                  decay 14/16, beta 1/2
 *   Head 1: exact bigram XOR   (x_{t-1} XOR rot(x_{t-2})) decay 15/16, beta 1/2
 *   Head 2: learned fast state (s1[0..31])                decay 31/32, beta 1/4
 *   Head 3: learned doc state  (s1[128..159])             decay 63/64, beta 1/4
 *   Value : 32-bit bipolar code [16b word_code | 16b cls_code]
 * ------------------------------------------------------------------------- */
static inline void build_delta_keys(
    uint32_t k_t1, uint32_t k_t2, const int8_t *s1, int8_t keys[V29_MEM_H][V29_MEM_D]
) {
    uint32_t k0 = k_t1;
    uint32_t k1 = k_t1 ^ ((k_t2 << 7) | (k_t2 >> 25));
    for (int j = 0; j < V29_MEM_D; j++) {
        keys[0][j] = ((k0 >> j) & 1u) ? 1 : -1;
        keys[1][j] = ((k1 >> j) & 1u) ? 1 : -1;
        keys[2][j] = (s1[j] >= 0) ? 1 : -1;
        keys[3][j] = (s1[128 + j] >= 0) ? 1 : -1;
    }
}

static inline void bipolar_delta_read(
    const int16_t S[V29_MEM_H][V29_MEM_D][V29_MEM_D],
    const int8_t keys[V29_MEM_H][V29_MEM_D],
    int8_t   *r_mem,      /* [128] in {-1, 0, +1} */
    uint32_t *r_val_u32,  /* [4] packed sign bits */
    uint32_t *r_msk_u32   /* [4] packed active bits (|acc| > 512) */
) {
    for (int h = 0; h < V29_MEM_H; h++) {
        const int8_t *q = keys[h];
        int8_t *out = r_mem + h * V29_MEM_D;
        uint32_t rv = 0u, rm = 0u;
        for (int i = 0; i < V29_MEM_D; i++) {
            const int16_t *row = S[h][i];
            int32_t acc = 0;
            for (int j = 0; j < V29_MEM_D; j++) {
                acc += (q[j] > 0) ? (int32_t)row[j] : -(int32_t)row[j];
            }
            if (acc > 512) {
                out[i] = 1;
                rv |= (1u << i);
                rm |= (1u << i);
            } else if (acc < -512) {
                out[i] = -1;
                rm |= (1u << i);
            } else {
                out[i] = 0;
            }
        }
        r_val_u32[h] = rv;
        r_msk_u32[h] = rm;
    }
}

static inline void bipolar_delta_write(
    int16_t S[V29_MEM_H][V29_MEM_D][V29_MEM_D],
    const int8_t keys[V29_MEM_H][V29_MEM_D],
    uint32_t val_u32
) {
    static const int32_t BETA_SH[V29_MEM_H] = {1, 1, 2, 2};
    for (int h = 0; h < V29_MEM_H; h++) {
        const int8_t *k = keys[h];
        int32_t bsh = BETA_SH[h];
        for (int i = 0; i < V29_MEM_D; i++) {
            int16_t *row = S[h][i];
            if (h == 0) {
                for (int j = 0; j < V29_MEM_D; j++) row[j] = (int16_t)shr4_round((int32_t)row[j] * 14);
            } else if (h == 1) {
                for (int j = 0; j < V29_MEM_D; j++) row[j] = (int16_t)shr4_round((int32_t)row[j] * 15);
            } else if (h == 2) {
                for (int j = 0; j < V29_MEM_D; j++) row[j] = (int16_t)((int32_t)row[j] - shr_trunc((int32_t)row[j], 5));
            } else {
                for (int j = 0; j < V29_MEM_D; j++) row[j] = (int16_t)((int32_t)row[j] - shr_trunc((int32_t)row[j], 6));
            }
            int32_t pred = 0;
            for (int j = 0; j < V29_MEM_D; j++) {
                pred += (k[j] > 0) ? (int32_t)row[j] : -(int32_t)row[j];
            }
            pred = shr_trunc(pred, 5);
            int32_t target = ((val_u32 >> i) & 1u) ? 256 : -256;
            int32_t d = shr_trunc(target - pred, bsh);
            if (d != 0) {
                for (int j = 0; j < V29_MEM_D; j++) {
                    int32_t nv = (int32_t)row[j] + ((k[j] > 0) ? d : -d);
                    row[j] = clamp_i16(nv, -2048, 2048);
                }
            }
        }
    }
}

/* 16-bit masked XNOR-POPCNT match in [-16, +16] (0 if mask == 0) */
static inline int32_t xnor16_score(uint32_t rv16, uint32_t rm16, uint16_t target16) {
    if (rm16 == 0u) return 0;
    uint32_t xnor = (~(rv16 ^ (uint32_t)target16)) & rm16;
    int32_t m_cnt = __builtin_popcount(rm16);
    int32_t hit   = __builtin_popcount(xnor);
    return (hit << 1) - m_cnt;
}

/* -------------------------------------------------------------------------
 * 1. v29 TRAINING EPOCH (PURE INTEGER, ZERO FLOATS, ZERO BPTT, DETERMINISTIC!)
 * ------------------------------------------------------------------------- */
void train_v29_deep_epoch_c(
    int32_t         n_chunks,
    const int32_t  *chunk_off,
    const int32_t  *chunk_order,
    const uint16_t *ids,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const uint64_t *wrd_off,
    const int16_t  *base_cls,        /* NULL if solo_mode==1 */
    const int16_t  *base_wrd,        /* NULL if solo_mode==1 or H_s2==0 */
    const uint16_t *feat_table,      /* [V * K_in] v19 MH (+ optional Lex) */
    const uint32_t *tok_key_u32,     /* [V] 32-bit exact key hash */
    const uint32_t *tok_val_u32,     /* [V] [31..16]=cls16, [15..0]=wrd16 */
    const uint16_t *cls_val_u16,     /* [256] class 16-bit value code */
    const uint16_t *wrd_val_u16,     /* [V] in-class packed word 16-bit value code (cls-ordered!) */
    int32_t         K_in,
    int32_t         N_in,            /* 256 (MH) or 512 (MH+Lex) */
    int32_t         V_cls,           /* 256 */
    int32_t         V_wrd,           /* 8192 */
    int32_t         H1,              /* 256 (4 x 64) */
    int32_t         H2,              /* 0, 256, or 512 */
    int32_t         H1_s2,           /* 64 (Bank 3 -> Stage 2) */
    int32_t         H2_s2,           /* 0..H2 (L2 -> Stage 2) */
    int32_t         use_tok_emb,     /* 1 = collision-free W1_tok_u[V, H1] + W1_tok_gb[V, 4] */
    int32_t         use_delta_mem,   /* 1 = 4x32x32 Bipolar-Delta fast-weight memory */
    int32_t         l2_act_mode,     /* 0 = Ternary {-1,0,+1}, 1 = Gated int4 {-7..+7} */
    int32_t         solo_mode,       /* 1 = standalone (ignore base_cls/base_wrd) */
    /* Shifts & Hyperparameters */
    int32_t         in_u_sh,
    int32_t         in_g_rsh,
    int32_t         rec_u_sh,
    int32_t         rec_g_rsh,
    int32_t         out_cls_rsh,
    int32_t         out_wrd_rsh,
    int32_t         l2_in_rsh,
    int32_t         l2_out_cls_rsh,
    int32_t         l2_out_wrd_rsh,
    int32_t         s2_cred_rsh,
    int32_t         batch_chunks,
    int32_t         step_cls,
    int32_t         step_wrd,
    int32_t         step_w1,
    int32_t         step_g1,
    int32_t         step_tok,
    int32_t         step_l2,
    int32_t         margin_h,
    int32_t         wd_shift,
    int32_t         wd_shift_wrd,
    const int32_t  *exp_lut,
    int32_t         lut_len,
    /* Trainable Weights */
    int16_t *W1_u_in,  int16_t *W1_g_in,  int16_t *W1_u_rec, int16_t *W1_g_rec,
    int32_t *b1_u,     int32_t *b1_g,
    int16_t *W1_tok_u, int16_t *W1_tok_gb,
    int16_t *W2_u,     int16_t *W2_g,
    int32_t *b2_u,     int32_t *b2_g,
    int16_t *W_s1_cls, int32_t *b_cls,
    int16_t *W_l2_cls,
    int16_t *W_s1_wrd, int32_t *b_wrd,
    int16_t *W_l2_wrd,
    int16_t *W_mem_cls, int16_t *W_mem_wrd, /* [4], [4] direct XNOR-POPCNT readout weights */
    /* Optimizer M buffers */
    int32_t *M1_ui, int32_t *M1_gi, int32_t *M1_ur, int32_t *M1_gr, int32_t *Mb1_u, int32_t *Mb1_g,
    int32_t *M_toku, int32_t *M_tokgb,
    int32_t *M2_u, int32_t *M2_g, int32_t *Mb2_u, int32_t *Mb2_g,
    int32_t *M_s1c, int32_t *Mb_c, int32_t *M_l2c,
    int32_t *M_s1w, int32_t *Mb_w, int32_t *M_l2w,
    int32_t *M_memc, int32_t *M_memw,
    /* Optimizer V buffers */
    int32_t *V1_ui, int32_t *V1_gi, int32_t *V1_ur, int32_t *V1_gr, int32_t *Vb1_u, int32_t *Vb1_g,
    int32_t *V_toku, int32_t *V_tokgb,
    int32_t *V2_u, int32_t *V2_g, int32_t *Vb2_u, int32_t *Vb2_g,
    int32_t *V_s1c, int32_t *Vb_c, int32_t *V_l2c,
    int32_t *V_s1w, int32_t *Vb_w, int32_t *V_l2w,
    int32_t *V_memc, int32_t *V_memw
) {
    const int32_t n_groups = 4;
    const int32_t Hg = H1 / n_groups;
    const int32_t s1_s2_off = H1 - H1_s2;
    const int32_t has_l2 = (H2 > 0 && W2_u != NULL && W2_g != NULL);
    const int32_t D_z = H1 + (use_delta_mem ? V29_MEM_DIM : 0);
    const int32_t has_s2 = ((H1_s2 > 0 || (has_l2 && H2_s2 > 0) || use_delta_mem) && b_wrd != NULL);
    if (batch_chunks < 1) batch_chunks = 16;

    const size_t sz_in    = (size_t)N_in * (size_t)H1;
    const size_t sz_rec   = (size_t)H1 * (size_t)Hg;
    const size_t sz_toku  = use_tok_emb ? ((size_t)V_wrd * (size_t)H1) : 1u;
    const size_t sz_tokgb = use_tok_emb ? ((size_t)V_wrd * 4u) : 1u;
    const size_t sz_l2    = has_l2 ? ((size_t)D_z * (size_t)H2) : 1u;
    const size_t sz_s1c   = (size_t)H1 * (size_t)V_cls;
    const size_t sz_l2c   = has_l2 ? ((size_t)H2 * (size_t)V_cls) : 1u;
    const size_t sz_s1w   = (H1_s2 > 0) ? ((size_t)H1_s2 * (size_t)V_wrd) : 1u;
    const size_t sz_l2w   = (has_l2 && H2_s2 > 0) ? ((size_t)H2_s2 * (size_t)V_wrd) : 1u;

    /* Quantized int8 shadows + shifted bias caches */
    int8_t *W1ui8  = (int8_t *)malloc(sz_in);
    int8_t *W1gi8  = (int8_t *)malloc(sz_in);
    int8_t *W1ur8  = (int8_t *)malloc(sz_rec);
    int8_t *W1gr8  = (int8_t *)malloc(sz_rec);
    int8_t *Wtoku8 = (int8_t *)malloc(sz_toku);
    int8_t *Wtokg8 = (int8_t *)malloc(sz_tokgb);
    int8_t *W2u8   = (int8_t *)malloc(sz_l2);
    int8_t *W2g8   = (int8_t *)malloc(sz_l2);
    int8_t *Ws1c8  = (int8_t *)malloc(sz_s1c);
    int8_t *Wl2c8  = (int8_t *)malloc(sz_l2c);
    int8_t *Ws1w8  = (int8_t *)malloc(sz_s1w);
    int8_t *Wl2w8  = (int8_t *)malloc(sz_l2w);
    int8_t  Wmc8[4] = {0, 0, 0, 0}, Wmw8[4] = {0, 0, 0, 0};

    int32_t *b1u_e = (int32_t *)malloc((size_t)H1 * sizeof(int32_t));
    int32_t *b1g_e = (int32_t *)malloc((size_t)H1 * sizeof(int32_t));
    int32_t *b2u_e = (int32_t *)malloc((size_t)(has_l2 ? H2 : 1) * sizeof(int32_t));
    int32_t *b2g_e = (int32_t *)malloc((size_t)(has_l2 ? H2 : 1) * sizeof(int32_t));
    int32_t *bc_e  = (int32_t *)malloc((size_t)V_cls * sizeof(int32_t));
    int32_t *bw_e  = (int32_t *)malloc((size_t)V_wrd * sizeof(int32_t));

    for (size_t i = 0; i < sz_in;  i++) { W1ui8[i] = (int8_t)q6_to_i8(W1_u_in[i]); W1gi8[i] = (int8_t)q6_to_i8(W1_g_in[i]); }
    for (size_t i = 0; i < sz_rec; i++) { W1ur8[i] = (int8_t)q6_to_i8(W1_u_rec[i]); W1gr8[i] = (int8_t)q6_to_i8(W1_g_rec[i]); }
    for (int32_t j = 0; j < H1; j++) { b1u_e[j] = shr_trunc(b1_u[j], 5); b1g_e[j] = shr_trunc(b1_g[j], 6); }
    for (size_t i = 0; i < sz_s1c; i++) Ws1c8[i] = (int8_t)q6_to_i8(W_s1_cls[i]);
    for (int32_t c = 0; c < V_cls; c++) bc_e[c] = shr_trunc(b_cls[c], 5);
    if (use_tok_emb) {
        for (size_t i = 0; i < sz_toku;  i++) Wtoku8[i] = (int8_t)q6_to_i8(W1_tok_u[i]);
        for (size_t i = 0; i < sz_tokgb; i++) Wtokg8[i] = (int8_t)q6_to_i8(W1_tok_gb[i]);
    }
    if (has_l2) {
        for (size_t i = 0; i < sz_l2;  i++) { W2u8[i] = (int8_t)q6_to_i8(W2_u[i]); W2g8[i] = (int8_t)q6_to_i8(W2_g[i]); }
        for (int32_t q = 0; q < H2; q++) { b2u_e[q] = shr_trunc(b2_u[q], 5); b2g_e[q] = shr_trunc(b2_g[q], 5); }
        for (size_t i = 0; i < sz_l2c; i++) Wl2c8[i] = (int8_t)q6_to_i8(W_l2_cls[i]);
        if (H2_s2 > 0) for (size_t i = 0; i < sz_l2w; i++) Wl2w8[i] = (int8_t)q6_to_i8(W_l2_wrd[i]);
    }
    if (has_s2) {
        for (int32_t v = 0; v < V_wrd; v++) bw_e[v] = shr_trunc(b_wrd[v], 5);
        if (H1_s2 > 0) for (size_t i = 0; i < sz_s1w; i++) Ws1w8[i] = (int8_t)q6_to_i8(W_s1_wrd[i]);
    }
    if (use_delta_mem && W_mem_cls && W_mem_wrd) {
        for (int h = 0; h < 4; h++) { Wmc8[h] = (int8_t)q6_to_i8(W_mem_cls[h]); Wmw8[h] = (int8_t)q6_to_i8(W_mem_wrd[h]); }
    }

    /* Per-thread local accumulators & traces (MAX_T = 2 -> ZERO atomics, 100% AVX2 & deterministic!) */
    int32_t *t_A1ui[V29_MAX_T], *t_A1gi[V29_MAX_T], *t_A1ur[V29_MAX_T], *t_A1gr[V29_MAX_T];
    int32_t *t_Ab1u[V29_MAX_T], *t_Ab1g[V29_MAX_T], *t_Atoku[V29_MAX_T], *t_Atokgb[V29_MAX_T];
    int32_t *t_A2u[V29_MAX_T],  *t_A2g[V29_MAX_T],  *t_Ab2u[V29_MAX_T], *t_Ab2g[V29_MAX_T];
    int32_t *t_As1c[V29_MAX_T], *t_Abc[V29_MAX_T],  *t_Al2c[V29_MAX_T];
    int32_t *t_As1w[V29_MAX_T], *t_Abw[V29_MAX_T],  *t_Al2w[V29_MAX_T];
    int32_t  t_Amemc[V29_MAX_T][4], t_Amemw[V29_MAX_T][4];
    int16_t *t_e1ui[V29_MAX_T], *t_e1gi[V29_MAX_T], *t_e1ur[V29_MAX_T], *t_e1gr[V29_MAX_T];
    int16_t *t_etoku[V29_MAX_T], *t_etokgb[V29_MAX_T];
    uint8_t *t_cvis[V29_MAX_T], *t_tvis[V29_MAX_T];
    uint8_t *t_sflag[V29_MAX_T], *t_tflag[V29_MAX_T];
    int32_t *t_slist[V29_MAX_T], *t_tlist[V29_MAX_T];

    for (int th = 0; th < V29_MAX_T; th++) {
        t_A1ui[th]   = (int32_t *)calloc(sz_in, sizeof(int32_t));
        t_A1gi[th]   = (int32_t *)calloc(sz_in, sizeof(int32_t));
        t_A1ur[th]   = (int32_t *)calloc(sz_rec, sizeof(int32_t));
        t_A1gr[th]   = (int32_t *)calloc(sz_rec, sizeof(int32_t));
        t_Ab1u[th]   = (int32_t *)calloc((size_t)H1, sizeof(int32_t));
        t_Ab1g[th]   = (int32_t *)calloc((size_t)H1, sizeof(int32_t));
        t_Atoku[th]  = (int32_t *)calloc(sz_toku, sizeof(int32_t));
        t_Atokgb[th] = (int32_t *)calloc(sz_tokgb, sizeof(int32_t));
        t_A2u[th]    = (int32_t *)calloc(sz_l2, sizeof(int32_t));
        t_A2g[th]    = (int32_t *)calloc(sz_l2, sizeof(int32_t));
        t_Ab2u[th]   = (int32_t *)calloc((size_t)(has_l2 ? H2 : 1), sizeof(int32_t));
        t_Ab2g[th]   = (int32_t *)calloc((size_t)(has_l2 ? H2 : 1), sizeof(int32_t));
        t_As1c[th]   = (int32_t *)calloc(sz_s1c, sizeof(int32_t));
        t_Abc[th]    = (int32_t *)calloc((size_t)V_cls, sizeof(int32_t));
        t_Al2c[th]   = (int32_t *)calloc(sz_l2c, sizeof(int32_t));
        t_As1w[th]   = (int32_t *)calloc(sz_s1w, sizeof(int32_t));
        t_Abw[th]    = (int32_t *)calloc((size_t)V_wrd, sizeof(int32_t));
        t_Al2w[th]   = (int32_t *)calloc(sz_l2w, sizeof(int32_t));
        memset(t_Amemc[th], 0, sizeof(t_Amemc[th]));
        memset(t_Amemw[th], 0, sizeof(t_Amemw[th]));
        t_e1ui[th]   = (int16_t *)calloc(sz_in, sizeof(int16_t));
        t_e1gi[th]   = (int16_t *)calloc(sz_in, sizeof(int16_t));
        t_e1ur[th]   = (int16_t *)calloc(sz_rec, sizeof(int16_t));
        t_e1gr[th]   = (int16_t *)calloc(sz_rec, sizeof(int16_t));
        t_etoku[th]  = (int16_t *)calloc(sz_toku, sizeof(int16_t));
        t_etokgb[th] = (int16_t *)calloc(sz_tokgb, sizeof(int16_t));
        t_cvis[th]   = (uint8_t *)calloc((size_t)V_cls, 1);
        t_tvis[th]   = (uint8_t *)calloc((size_t)V_wrd, 1);
        t_sflag[th]  = (uint8_t *)calloc((size_t)N_in, 1);
        t_slist[th]  = (int32_t *)malloc((size_t)N_in * sizeof(int32_t));
        t_tflag[th]  = (uint8_t *)calloc((size_t)V_wrd, 1);
        t_tlist[th]  = (int32_t *)malloc((size_t)V_wrd * sizeof(int32_t));
    }

    const int32_t l2_int4 = (l2_act_mode & 1);
    const int32_t l1_int4 = ((l2_act_mode >> 1) & 1);
    const int32_t l2_back_rsh = (H2 <= 256) ? 8 : 9;
    const int32_t eff_rec_u_sh   = rec_u_sh - (l1_int4 ? 2 : 0);
    const int32_t eff_rec_g_rsh  = rec_g_rsh + (l1_int4 ? 2 : 0);
    const int32_t eff_out_cls_rsh = out_cls_rsh + (l1_int4 ? 2 : 0);
    const int32_t eff_out_wrd_rsh = out_wrd_rsh + (l1_int4 ? 2 : 0);
    const int32_t eff_l2_in_rsh  = l2_in_rsh + (l1_int4 ? 2 : 0);
    const int32_t eff_l2_cls_rsh = l2_out_cls_rsh + (l2_int4 ? 2 : 0);
    const int32_t eff_l2_wrd_rsh = l2_out_wrd_rsh + (l2_int4 ? 2 : 0);

    for (int32_t b0 = 0; b0 < n_chunks; b0 += batch_chunks) {
        int32_t nb = n_chunks - b0;
        if (nb > batch_chunks) nb = batch_chunks;
        int32_t n_th = (nb >= 2) ? V29_MAX_T : 1;

        #pragma omp parallel for num_threads(2) schedule(static, 1)
        for (int32_t th = 0; th < n_th; th++) {
            int32_t *A1_ui   = t_A1ui[th],  *A1_gi   = t_A1gi[th];
            int32_t *A1_ur   = t_A1ur[th],  *A1_gr   = t_A1gr[th];
            int32_t *Ab1_u   = t_Ab1u[th],  *Ab1_g   = t_Ab1g[th];
            int32_t *A_toku  = t_Atoku[th], *A_tokgb = t_Atokgb[th];
            int32_t *A2_u    = t_A2u[th],   *A2_g    = t_A2g[th];
            int32_t *Ab2_u   = t_Ab2u[th],  *Ab2_g   = t_Ab2g[th];
            int32_t *A_s1c   = t_As1c[th],  *Ab_c    = t_Abc[th], *A_l2c = t_Al2c[th];
            int32_t *A_s1w   = t_As1w[th],  *Ab_w    = t_Abw[th], *A_l2w = t_Al2w[th];
            int32_t *A_memc  = t_Amemc[th], *A_memw  = t_Amemw[th];
            int16_t *e1_ui   = t_e1ui[th],  *e1_gi   = t_e1gi[th];
            int16_t *e1_ur   = t_e1ur[th],  *e1_gr   = t_e1gr[th];
            int16_t *e_toku  = t_etoku[th], *e_tokgb = t_etokgb[th];
            uint8_t *cvis    = t_cvis[th],  *tvis    = t_tvis[th];
            uint8_t *sflag   = t_sflag[th], *tflag   = t_tflag[th];
            int32_t *slist   = t_slist[th], *tlist   = t_tlist[th];

            int32_t m1[V29_MAX_H1], u1_sum[V29_MAX_H1], a1_sum[V29_MAX_H1];
            int32_t in_u[V29_MAX_H1], in_g[V29_MAX_H1], alpha1[V29_MAX_H1];
            int32_t ud1[V29_MAX_H1], gd1[V29_MAX_H1], d1[V29_MAX_H1];
            int16_t eb1_u[V29_MAX_H1], eb1_g[V29_MAX_H1];
            uint8_t h1[V29_MAX_H1];
            int8_t  s1[V29_MAX_H1], s1_prev[V29_MAX_H1];
            int8_t  z_in[V29_MAX_Z];
            int16_t S_mem[V29_MEM_H][V29_MEM_D][V29_MEM_D];
            int8_t  dkeys[V29_MEM_H][V29_MEM_D];
            uint32_t rv_u32[4], rm_u32[4];

            int32_t u2[V29_MAX_H2], g2[V29_MAX_H2], u2_d[V29_MAX_H2], d2_u[V29_MAX_H2], d2_g[V29_MAX_H2];
            int8_t  p2[V29_MAX_H2], h2[V29_MAX_H2];
            uint8_t m2[V29_MAX_H2];

            int32_t sc_c[256], pr_c[256], err_c[256];
            int32_t sc_w[128], pr_w[128], err_w[128];
            int32_t act_in[32];

            for (int32_t bi = th; bi < nb; bi += n_th) {
                int32_t cid = chunk_order[b0 + bi];
                int32_t s0 = chunk_off[cid], s1_end = chunk_off[cid + 1];
                if (s1_end - s0 < 2) continue;

                memset(m1, 0, sizeof(m1));
                memset(h1, 0, sizeof(h1));
                memset(s1, 0, sizeof(s1));
                memset(eb1_u, 0, sizeof(eb1_u));
                memset(eb1_g, 0, sizeof(eb1_g));
                if (use_delta_mem) memset(S_mem, 0, sizeof(S_mem));
                int32_t n_seen = 0, n_tseen = 0, rec_act = 0;

                for (int32_t t = s0 + 1; t < s1_end; t++) {
                    memcpy(s1_prev, s1, (size_t)H1);
                    uint16_t x_tok = ids[t - 1];
                    uint16_t x_t2  = (t - 2 >= s0) ? ids[t - 2] : 0u;
                    int32_t nin = 0;
                    const uint16_t *ft = feat_table + (size_t)x_tok * (size_t)K_in;
                    for (int32_t k = 0; k < K_in; k++) {
                        uint16_t fid = ft[k];
                        if (fid != 0xFFFFu && (int32_t)fid < N_in) act_in[nin++] = (int32_t)fid;
                    }

                    /* --- 1. L1 Block-Diagonal 4x64 Forward --- */
                    memset(u1_sum, 0, (size_t)H1 * sizeof(int32_t));
                    memset(a1_sum, 0, (size_t)H1 * sizeof(int32_t));
                    if (rec_act) {
                        if (!l1_int4) {
                            for (int32_t g = 0; g < n_groups; g++) {
                                int32_t base = g * Hg;
                                int32_t *ud = u1_sum + base, *ad = a1_sum + base;
                                for (int32_t k = 0; k < Hg; k++) {
                                    int32_t src = base + k;
                                    const int8_t *wu = W1ur8 + (size_t)src * (size_t)Hg;
                                    const int8_t *wg = W1gr8 + (size_t)src * (size_t)Hg;
                                    if (s1_prev[src] > 0) {
                                        for (int32_t j = 0; j < Hg; j++) { ud[j] += (int32_t)wu[j]; ad[j] += (int32_t)wg[j]; }
                                    } else {
                                        for (int32_t j = 0; j < Hg; j++) { ud[j] -= (int32_t)wu[j]; ad[j] -= (int32_t)wg[j]; }
                                    }
                                }
                            }
                        } else {
                            for (int32_t g = 0; g < n_groups; g++) {
                                int32_t base = g * Hg;
                                int32_t *ud = u1_sum + base, *ad = a1_sum + base;
                                for (int32_t k = 0; k < Hg; k++) {
                                    int32_t src = base + k;
                                    int32_t sp = (int32_t)s1_prev[src];
                                    if (sp == 0) continue;
                                    const int8_t *wu = W1ur8 + (size_t)src * (size_t)Hg;
                                    const int8_t *wg = W1gr8 + (size_t)src * (size_t)Hg;
                                    for (int32_t j = 0; j < Hg; j++) { ud[j] += sp * (int32_t)wu[j]; ad[j] += sp * (int32_t)wg[j]; }
                                }
                            }
                        }
                    }
                    memset(in_u, 0, (size_t)H1 * sizeof(int32_t));
                    memset(in_g, 0, (size_t)H1 * sizeof(int32_t));
                    for (int32_t a = 0; a < nin; a++) {
                        int32_t f = act_in[a];
                        const int8_t *wu = W1ui8 + (size_t)f * (size_t)H1;
                        const int8_t *wg = W1gi8 + (size_t)f * (size_t)H1;
                        for (int32_t j = 0; j < H1; j++) { in_u[j] += (int32_t)wu[j]; in_g[j] += (int32_t)wg[j]; }
                    }
                    if (use_tok_emb) {
                        const int8_t *wtu = Wtoku8 + (size_t)x_tok * (size_t)H1;
                        const int8_t *wtg = Wtokg8 + (size_t)x_tok * 4u;
                        for (int32_t j = 0; j < H1; j++) {
                            in_u[j] += ((int32_t)wtu[j]) << 1;
                            in_g[j] += (int32_t)wtg[j >> 6];
                        }
                    }

                    for (int32_t j = 0; j < H1; j++) {
                        int32_t ru = (eff_rec_u_sh >= 0) ? (u1_sum[j] << eff_rec_u_sh) : shr_trunc(u1_sum[j], -eff_rec_u_sh);
                        int32_t ur = b1u_e[j] + ru + (in_u[j] << in_u_sh);
                        int32_t ar = b1g_e[j] + shr_trunc(a1_sum[j], eff_rec_g_rsh) + (in_g_rsh > 0 ? shr_trunc(in_g[j], in_g_rsh) : in_g[j]);
                        int32_t u  = int_tanh_q8(ur);
                        int32_t al = clamp_i32((ar + 64) >> 3, 0, 16);
                        int32_t mp = m1[j];
                        alpha1[j] = al;
                        int32_t ud = 256 - ((u * u) >> 8); if (ud < 8) ud = 8;
                        ud1[j] = ((16 - al) * ud) >> 4;
                        int32_t ad = al * (16 - al); if (ar > -112 && ar < 112 && ad < 8) ad = 8;
                        gd1[j] = clamp_i32(shr_trunc((mp - u) * ad, 7), -256, 256);
                        int32_t mn = shr4_round(al * mp + (16 - al) * u);
                        m1[j] = mn;
                        h1[j] = (mn > 0) ? 1u : 0u;
                        if (!l1_int4) {
                            s1[j] = (mn > 0) ? 1 : -1;
                        } else {
                            /* Sparse signed int4 in [-7, +7], exact 0 when |mn| < 32 (zero background noise!) */
                            s1[j] = (int8_t)clamp_i32(shr_trunc(mn, 5), -7, 7);
                        }
                    }

                    /* --- 2. Forward-Only Q12 Int-eProp L1 Traces --- */
                    for (int32_t s = 0; s < n_seen; s++) {
                        int32_t f = slist[s];
                        int16_t *eu = e1_ui + (size_t)f * (size_t)H1;
                        int16_t *eg = e1_gi + (size_t)f * (size_t)H1;
                        for (int32_t j = 0; j < H1; j++) {
                            int32_t al = alpha1[j];
                            eu[j] = (int16_t)shr4_round((int32_t)eu[j] * al);
                            eg[j] = (int16_t)shr4_round((int32_t)eg[j] * al);
                        }
                    }
                    if (use_tok_emb) {
                        for (int32_t s = 0; s < n_tseen; s++) {
                            int32_t tk = tlist[s];
                            int16_t *eu = e_toku + (size_t)tk * (size_t)H1;
                            for (int32_t j = 0; j < H1; j++) eu[j] = (int16_t)shr4_round((int32_t)eu[j] * alpha1[j]);
                            int16_t *egb = e_tokgb + (size_t)tk * 4u;
                            for (int32_t g = 0; g < 4; g++) egb[g] = (int16_t)shr4_round((int32_t)egb[g] * alpha1[g * 64 + 32]);
                        }
                    }
                    if (rec_act) {
                        if (!l1_int4) {
                            for (int32_t g = 0; g < n_groups; g++) {
                                int32_t base = g * Hg;
                                for (int32_t k = 0; k < Hg; k++) {
                                    int32_t src = base + k;
                                    int16_t *eu = e1_ur + (size_t)src * (size_t)Hg;
                                    int16_t *eg = e1_gr + (size_t)src * (size_t)Hg;
                                    if (s1_prev[src] > 0) {
                                        for (int32_t j = 0; j < Hg; j++) {
                                            int32_t al = alpha1[base + j];
                                            eu[j] = clamp_i16(shr4_round((int32_t)eu[j] * al) + (ud1[base + j] << 3), -16384, 16384);
                                            eg[j] = clamp_i16(shr4_round((int32_t)eg[j] * al) + (gd1[base + j] << 3), -16384, 16384);
                                        }
                                    } else {
                                        for (int32_t j = 0; j < Hg; j++) {
                                            int32_t al = alpha1[base + j];
                                            eu[j] = clamp_i16(shr4_round((int32_t)eu[j] * al) - (ud1[base + j] << 3), -16384, 16384);
                                            eg[j] = clamp_i16(shr4_round((int32_t)eg[j] * al) - (gd1[base + j] << 3), -16384, 16384);
                                        }
                                    }
                                }
                            }
                        } else {
                            for (int32_t g = 0; g < n_groups; g++) {
                                int32_t base = g * Hg;
                                for (int32_t k = 0; k < Hg; k++) {
                                    int32_t src = base + k;
                                    int32_t sp = (int32_t)s1_prev[src];
                                    int16_t *eu = e1_ur + (size_t)src * (size_t)Hg;
                                    int16_t *eg = e1_gr + (size_t)src * (size_t)Hg;
                                    for (int32_t j = 0; j < Hg; j++) {
                                        int32_t al = alpha1[base + j];
                                        eu[j] = clamp_i16(shr4_round((int32_t)eu[j] * al) + sp * (ud1[base + j] << 1), -16384, 16384);
                                        eg[j] = clamp_i16(shr4_round((int32_t)eg[j] * al) + sp * (gd1[base + j] << 1), -16384, 16384);
                                    }
                                }
                            }
                        }
                    }
                    for (int32_t j = 0; j < H1; j++) {
                        int32_t al = alpha1[j];
                        eb1_u[j] = clamp_i16(shr4_round((int32_t)eb1_u[j] * al) + (ud1[j] << 4), -16384, 16384);
                        eb1_g[j] = clamp_i16(shr4_round((int32_t)eb1_g[j] * al) + (gd1[j] << 4), -16384, 16384);
                    }
                    for (int32_t a = 0; a < nin; a++) {
                        int32_t f = act_in[a];
                        if (!sflag[f]) { sflag[f] = 1u; slist[n_seen++] = f; }
                        int16_t *eu = e1_ui + (size_t)f * (size_t)H1;
                        int16_t *eg = e1_gi + (size_t)f * (size_t)H1;
                        for (int32_t j = 0; j < H1; j++) {
                            eu[j] = clamp_i16((int32_t)eu[j] + (ud1[j] << 4), -16384, 16384);
                            eg[j] = clamp_i16((int32_t)eg[j] + (gd1[j] << 4), -16384, 16384);
                        }
                    }
                    if (use_tok_emb) {
                        if (!tflag[x_tok]) { tflag[x_tok] = 1u; tlist[n_tseen++] = (int32_t)x_tok; }
                        tvis[x_tok] = 1u;
                        int16_t *eu = e_toku + (size_t)x_tok * (size_t)H1;
                        for (int32_t j = 0; j < H1; j++) eu[j] = clamp_i16((int32_t)eu[j] + (ud1[j] << 4), -16384, 16384);
                        int16_t *egb = e_tokgb + (size_t)x_tok * 4u;
                        for (int32_t g = 0; g < 4; g++) {
                            int32_t gs = 0;
                            for (int32_t k = 0; k < 64; k++) gs += gd1[g * 64 + k];
                            egb[g] = clamp_i16((int32_t)egb[g] + shr_trunc(gs, 2), -16384, 16384);
                        }
                    }
                    rec_act = 1;

                    /* --- 3. Causal Bipolar-Delta Fast-Weight Memory Read (BEFORE seeing ids[t]) --- */
                    memcpy(z_in, s1, (size_t)H1);
                    if (use_delta_mem && tok_key_u32 != NULL) {
                        build_delta_keys(tok_key_u32[x_tok], tok_key_u32[x_t2], s1, dkeys);
                        bipolar_delta_read(S_mem, dkeys, z_in + H1, rv_u32, rm_u32);
                        if (l1_int4) {
                            for (int32_t k = 0; k < V29_MEM_DIM; k++) z_in[H1 + k] = (int8_t)(z_in[H1 + k] * 4);
                        }
                    }

                    /* --- 4. Layer-2 Cross-Bank Gated SwiGLU-Boolean Composition --- */
                    if (has_l2) {
                        memset(u2, 0, (size_t)H2 * sizeof(int32_t));
                        memset(g2, 0, (size_t)H2 * sizeof(int32_t));
                        if (!l1_int4) {
                            for (int32_t k = 0; k < D_z; k++) {
                                int8_t zk = z_in[k];
                                if (zk == 0) continue;
                                const int8_t *wu = W2u8 + (size_t)k * (size_t)H2;
                                const int8_t *wg = W2g8 + (size_t)k * (size_t)H2;
                                if (zk > 0) { for (int32_t q = 0; q < H2; q++) { u2[q] += (int32_t)wu[q]; g2[q] += (int32_t)wg[q]; } }
                                else        { for (int32_t q = 0; q < H2; q++) { u2[q] -= (int32_t)wu[q]; g2[q] -= (int32_t)wg[q]; } }
                            }
                        } else {
                            for (int32_t k = 0; k < D_z; k++) {
                                int32_t zk = (int32_t)z_in[k];
                                if (zk == 0) continue;
                                const int8_t *wu = W2u8 + (size_t)k * (size_t)H2;
                                const int8_t *wg = W2g8 + (size_t)k * (size_t)H2;
                                for (int32_t q = 0; q < H2; q++) { u2[q] += zk * (int32_t)wu[q]; g2[q] += zk * (int32_t)wg[q]; }
                            }
                        }
                        if (!l2_int4) {
                            for (int32_t q = 0; q < H2; q++) {
                                u2[q] = clamp_i32(b2u_e[q] + shr_trunc(u2[q], eff_l2_in_rsh), -512, 512);
                                g2[q] = clamp_i32(b2g_e[q] + shr_trunc(g2[q], eff_l2_in_rsh), -512, 512);
                                p2[q] = (u2[q] > 0) ? 1 : -1;
                                m2[q] = (g2[q] > 0) ? 1u : 0u;
                                h2[q] = m2[q] ? p2[q] : 0;
                            }
                        } else {
                            for (int32_t q = 0; q < H2; q++) {
                                int32_t uv = clamp_i32(b2u_e[q] + shr_trunc(u2[q], eff_l2_in_rsh), -768, 768);
                                int32_t gv = clamp_i32(b2g_e[q] + shr_trunc(g2[q], eff_l2_in_rsh), -512, 512);
                                int32_t ut = int_tanh_q8(uv);
                                int32_t uq = clamp_i32(shr_trunc(ut, 5), -7, 7);
                                int32_t ud = 256 - ((ut * ut) >> 8);
                                if (ud < 16) ud = 16;
                                u2[q]   = uv;
                                g2[q]   = gv;
                                u2_d[q] = ud;
                                p2[q]   = (int8_t)uq;
                                m2[q]   = (gv > 0) ? 1u : 0u;
                                h2[q]   = m2[q] ? (int8_t)uq : 0;
                            }
                        }
                    }

                    /* --- 5. Stage-1 Readout (Skip L1 + Compositional L2 + Direct Delta-Mem XNOR) --- */
                    uint16_t y_tok = ids[t];
                    int32_t y_c = (int32_t)tok_to_cls[y_tok];
                    int32_t y_m = (int32_t)tok_to_loc[y_tok];

                    memset(sc_c, 0, (size_t)V_cls * sizeof(int32_t));
                    if (!l1_int4) {
                        for (int32_t k = 0; k < H1; k++) {
                            const int8_t *wo = Ws1c8 + (size_t)k * (size_t)V_cls;
                            if (s1[k] > 0) { for (int32_t c = 0; c < V_cls; c++) sc_c[c] += (int32_t)wo[c]; }
                            else           { for (int32_t c = 0; c < V_cls; c++) sc_c[c] -= (int32_t)wo[c]; }
                        }
                    } else {
                        for (int32_t k = 0; k < H1; k++) {
                            int32_t sk = (int32_t)s1[k];
                            if (sk == 0) continue;
                            const int8_t *wo = Ws1c8 + (size_t)k * (size_t)V_cls;
                            for (int32_t c = 0; c < V_cls; c++) sc_c[c] += sk * (int32_t)wo[c];
                        }
                    }
                    if (eff_out_cls_rsh > 0) for (int32_t c = 0; c < V_cls; c++) sc_c[c] = shr_trunc(sc_c[c], eff_out_cls_rsh);

                    if (has_l2) {
                        int32_t l2_c[256];
                        memset(l2_c, 0, (size_t)V_cls * sizeof(int32_t));
                        if (!l2_int4) {
                            for (int32_t q = 0; q < H2; q++) {
                                int8_t hq = h2[q];
                                if (hq == 0) continue;
                                const int8_t *wo = Wl2c8 + (size_t)q * (size_t)V_cls;
                                if (hq > 0) { for (int32_t c = 0; c < V_cls; c++) l2_c[c] += (int32_t)wo[c]; }
                                else        { for (int32_t c = 0; c < V_cls; c++) l2_c[c] -= (int32_t)wo[c]; }
                            }
                        } else {
                            for (int32_t q = 0; q < H2; q++) {
                                int32_t hq = (int32_t)h2[q];
                                if (hq == 0) continue;
                                const int8_t *wo = Wl2c8 + (size_t)q * (size_t)V_cls;
                                for (int32_t c = 0; c < V_cls; c++) l2_c[c] += hq * (int32_t)wo[c];
                            }
                        }
                        if (eff_l2_cls_rsh > 0) for (int32_t c = 0; c < V_cls; c++) sc_c[c] += shr_trunc(l2_c[c], eff_l2_cls_rsh);
                        else                    for (int32_t c = 0; c < V_cls; c++) sc_c[c] += l2_c[c];
                    }

                    int8_t mem_cs[4][256];
                    if (use_delta_mem && cls_val_u16 != NULL) {
                        for (int h = 0; h < 4; h++) {
                            uint32_t rv16 = rv_u32[h] >> 16;
                            uint32_t rm16 = rm_u32[h] >> 16;
                            int32_t wmh = (int32_t)Wmc8[h];
                            if (rm16 == 0u) {
                                memset(mem_cs[h], 0, (size_t)V_cls);
                            } else {
                                for (int32_t c = 0; c < V_cls; c++) {
                                    int32_t sc = xnor16_score(rv16, rm16, cls_val_u16[c]);
                                    mem_cs[h][c] = (int8_t)sc;
                                    if (wmh != 0) sc_c[c] += shr_trunc(wmh * sc, 2);
                                }
                            }
                        }
                    }

                    if (!solo_mode && base_cls != NULL) {
                        const int16_t *bc = base_cls + (size_t)t * (size_t)V_cls;
                        for (int32_t c = 0; c < V_cls; c++) sc_c[c] += (int32_t)bc[c] + bc_e[c];
                    } else {
                        for (int32_t c = 0; c < V_cls; c++) sc_c[c] += bc_e[c];
                    }
                    int_boltzmann_q16(sc_c, V_cls, exp_lut, lut_len, pr_c);
                    for (int32_t c = 0; c < V_cls; c++) err_c[c] = shr4_round(((c == y_c) ? 65536 : 0) - pr_c[c]);

                    for (int32_t c = 0; c < V_cls; c++) Ab_c[c] += err_c[c];
                    if (!l1_int4) {
                        for (int32_t k = 0; k < H1; k++) {
                            int32_t *ao = A_s1c + (size_t)k * (size_t)V_cls;
                            if (s1[k] > 0) { for (int32_t c = 0; c < V_cls; c++) ao[c] += err_c[c]; }
                            else           { for (int32_t c = 0; c < V_cls; c++) ao[c] -= err_c[c]; }
                        }
                    } else {
                        for (int32_t k = 0; k < H1; k++) {
                            int32_t sk = (int32_t)s1[k];
                            if (sk == 0) continue;
                            int32_t *ao = A_s1c + (size_t)k * (size_t)V_cls;
                            for (int32_t c = 0; c < V_cls; c++) ao[c] += shr_trunc(sk * err_c[c], 2);
                        }
                    }
                    if (has_l2) {
                        if (!l2_int4) {
                            for (int32_t q = 0; q < H2; q++) {
                                int8_t hq = h2[q];
                                if (hq == 0) continue;
                                int32_t *ao = A_l2c + (size_t)q * (size_t)V_cls;
                                if (hq > 0) { for (int32_t c = 0; c < V_cls; c++) ao[c] += err_c[c]; }
                                else        { for (int32_t c = 0; c < V_cls; c++) ao[c] -= err_c[c]; }
                            }
                        } else {
                            for (int32_t q = 0; q < H2; q++) {
                                int32_t hq = (int32_t)h2[q];
                                if (hq == 0) continue;
                                int32_t *ao = A_l2c + (size_t)q * (size_t)V_cls;
                                for (int32_t c = 0; c < V_cls; c++) ao[c] += shr_trunc(hq * err_c[c], 2);
                            }
                        }
                    }
                    if (use_delta_mem && cls_val_u16 != NULL) {
                        for (int h = 0; h < 4; h++) {
                            if ((rm_u32[h] >> 16) == 0u) continue;
                            int32_t g = 0;
                            for (int32_t c = 0; c < V_cls; c++) g += err_c[c] * (int32_t)mem_cs[h][c];
                            A_memc[h] += shr_trunc(g, 3);
                        }
                    }

                    /* --- 6. Stage-2 Within-Class Readout (L1 Bank 3 + Full L2 + Direct Delta-Mem XNOR) --- */
                    uint16_t coff = cls_off[y_c];
                    int32_t Mc = (int32_t)(cls_off[y_c + 1] - coff);
                    int32_t do_s2 = (has_s2 && Mc > 1 && Mc <= 128);
                    if (do_s2) {
                        cvis[y_c] = 1u;
                        memset(sc_w, 0, (size_t)Mc * sizeof(int32_t));
                        if (H1_s2 > 0) {
                            if (!l1_int4) {
                                for (int32_t k = 0; k < H1_s2; k++) {
                                    const int8_t *ww = Ws1w8 + (size_t)k * (size_t)V_wrd + coff;
                                    if (s1[s1_s2_off + k] > 0) { for (int32_t m = 0; m < Mc; m++) sc_w[m] += (int32_t)ww[m]; }
                                    else                       { for (int32_t m = 0; m < Mc; m++) sc_w[m] -= (int32_t)ww[m]; }
                                }
                            } else {
                                for (int32_t k = 0; k < H1_s2; k++) {
                                    int32_t sk = (int32_t)s1[s1_s2_off + k];
                                    if (sk == 0) continue;
                                    const int8_t *ww = Ws1w8 + (size_t)k * (size_t)V_wrd + coff;
                                    for (int32_t m = 0; m < Mc; m++) sc_w[m] += sk * (int32_t)ww[m];
                                }
                            }
                            if (eff_out_wrd_rsh > 0) for (int32_t m = 0; m < Mc; m++) sc_w[m] = shr_trunc(sc_w[m], eff_out_wrd_rsh);
                        }
                        if (has_l2 && H2_s2 > 0) {
                            int32_t l2_w[128];
                            memset(l2_w, 0, (size_t)Mc * sizeof(int32_t));
                            if (!l2_int4) {
                                for (int32_t q = 0; q < H2_s2; q++) {
                                    int8_t hq = h2[q];
                                    if (hq == 0) continue;
                                    const int8_t *ww = Wl2w8 + (size_t)q * (size_t)V_wrd + coff;
                                    if (hq > 0) { for (int32_t m = 0; m < Mc; m++) l2_w[m] += (int32_t)ww[m]; }
                                    else        { for (int32_t m = 0; m < Mc; m++) l2_w[m] -= (int32_t)ww[m]; }
                                }
                            } else {
                                for (int32_t q = 0; q < H2_s2; q++) {
                                    int32_t hq = (int32_t)h2[q];
                                    if (hq == 0) continue;
                                    const int8_t *ww = Wl2w8 + (size_t)q * (size_t)V_wrd + coff;
                                    for (int32_t m = 0; m < Mc; m++) l2_w[m] += hq * (int32_t)ww[m];
                                }
                            }
                            if (eff_l2_wrd_rsh > 0) for (int32_t m = 0; m < Mc; m++) sc_w[m] += shr_trunc(l2_w[m], eff_l2_wrd_rsh);
                            else                    for (int32_t m = 0; m < Mc; m++) sc_w[m] += l2_w[m];
                        }
                        int8_t mem_ws[4][128];
                        if (use_delta_mem && wrd_val_u16 != NULL) {
                            const uint16_t *wv = wrd_val_u16 + coff;
                            for (int h = 0; h < 4; h++) {
                                uint32_t rv16 = rv_u32[h] & 0xFFFFu;
                                uint32_t rm16 = rm_u32[h] & 0xFFFFu;
                                int32_t wmh = (int32_t)Wmw8[h];
                                if (rm16 == 0u) {
                                    memset(mem_ws[h], 0, (size_t)Mc);
                                } else {
                                    for (int32_t m = 0; m < Mc; m++) {
                                        int32_t sc = xnor16_score(rv16, rm16, wv[m]);
                                        mem_ws[h][m] = (int8_t)sc;
                                        if (wmh != 0) sc_w[m] += shr_trunc(wmh * sc, 2);
                                    }
                                }
                            }
                        }
                        if (!solo_mode && base_wrd != NULL) {
                            const int16_t *bw = base_wrd + wrd_off[t];
                            for (int32_t m = 0; m < Mc; m++) sc_w[m] += (int32_t)bw[m] + bw_e[coff + m];
                        } else {
                            for (int32_t m = 0; m < Mc; m++) sc_w[m] += bw_e[coff + m];
                        }
                        int_boltzmann_q16(sc_w, Mc, exp_lut, lut_len, pr_w);
                        for (int32_t m = 0; m < Mc; m++) err_w[m] = shr4_round(((m == y_m) ? 65536 : 0) - pr_w[m]);

                        int32_t *abw = Ab_w + coff;
                        for (int32_t m = 0; m < Mc; m++) abw[m] += err_w[m];
                        if (H1_s2 > 0) {
                            if (!l1_int4) {
                                for (int32_t k = 0; k < H1_s2; k++) {
                                    int32_t *aw = A_s1w + (size_t)k * (size_t)V_wrd + coff;
                                    if (s1[s1_s2_off + k] > 0) { for (int32_t m = 0; m < Mc; m++) aw[m] += err_w[m]; }
                                    else                       { for (int32_t m = 0; m < Mc; m++) aw[m] -= err_w[m]; }
                                }
                            } else {
                                for (int32_t k = 0; k < H1_s2; k++) {
                                    int32_t sk = (int32_t)s1[s1_s2_off + k];
                                    if (sk == 0) continue;
                                    int32_t *aw = A_s1w + (size_t)k * (size_t)V_wrd + coff;
                                    for (int32_t m = 0; m < Mc; m++) aw[m] += shr_trunc(sk * err_w[m], 2);
                                }
                            }
                        }
                        if (has_l2 && H2_s2 > 0) {
                            if (!l2_int4) {
                                for (int32_t q = 0; q < H2_s2; q++) {
                                    int8_t hq = h2[q];
                                    if (hq == 0) continue;
                                    int32_t *aw = A_l2w + (size_t)q * (size_t)V_wrd + coff;
                                    if (hq > 0) { for (int32_t m = 0; m < Mc; m++) aw[m] += err_w[m]; }
                                    else        { for (int32_t m = 0; m < Mc; m++) aw[m] -= err_w[m]; }
                                }
                            } else {
                                for (int32_t q = 0; q < H2_s2; q++) {
                                    int32_t hq = (int32_t)h2[q];
                                    if (hq == 0) continue;
                                    int32_t *aw = A_l2w + (size_t)q * (size_t)V_wrd + coff;
                                    for (int32_t m = 0; m < Mc; m++) aw[m] += shr_trunc(hq * err_w[m], 2);
                                }
                            }
                        }
                        if (use_delta_mem && wrd_val_u16 != NULL) {
                            for (int h = 0; h < 4; h++) {
                                if ((rm_u32[h] & 0xFFFFu) == 0u) continue;
                                int32_t g = 0;
                                for (int32_t m = 0; m < Mc; m++) g += err_w[m] * (int32_t)mem_ws[h][m];
                                A_memw[h] += shr_trunc(g, 3);
                            }
                        }
                    }

                    /* --- 7. Top-Down Local Int-TP Credit: Readout -> L2 SwiGLU -> L1 Int-eProp --- */
                    if (has_l2) {
                        for (int32_t q = 0; q < H2; q++) {
                            const int8_t *woc = Wl2c8 + (size_t)q * (size_t)V_cls;
                            int32_t ac = 0;
                            for (int32_t c = 0; c < V_cls; c++) ac += err_c[c] * (int32_t)woc[c];
                            int32_t dr = shr_trunc(ac, 7);
                            if (do_s2 && q < H2_s2) {
                                const int8_t *wow = Wl2w8 + (size_t)q * (size_t)V_wrd + coff;
                                int32_t aw = 0;
                                for (int32_t m = 0; m < Mc; m++) aw += err_w[m] * (int32_t)wow[m];
                                dr += shr_trunc(aw, s2_cred_rsh);
                            }
                            dr = clamp_i32(dr, -1024, 1024);
                            if (!l2_int4) {
                                d2_u[q] = m2[q] ? binary_ste_gate(dr, u2[q], (uint8_t)(u2[q] > 0), margin_h) : 0;
                                int32_t dg_raw = (p2[q] > 0) ? dr : -dr;
                                d2_g[q] = binary_ste_gate(dg_raw, g2[q], m2[q], margin_h);
                            } else {
                                d2_u[q] = m2[q] ? shr_trunc(dr * u2_d[q], 8) : 0;
                                int32_t dg_raw = shr_trunc(dr * (int32_t)p2[q], 2);
                                d2_g[q] = binary_ste_gate(dg_raw, g2[q], m2[q], margin_h);
                            }
                            Ab2_u[q] += d2_u[q];
                            Ab2_g[q] += d2_g[q];
                        }
                        if (!l1_int4) {
                            for (int32_t k = 0; k < D_z; k++) {
                                int8_t zk = z_in[k];
                                if (zk == 0) continue;
                                int32_t *au = A2_u + (size_t)k * (size_t)H2;
                                int32_t *ag = A2_g + (size_t)k * (size_t)H2;
                                if (zk > 0) { for (int32_t q = 0; q < H2; q++) { au[q] += d2_u[q]; ag[q] += d2_g[q]; } }
                                else        { for (int32_t q = 0; q < H2; q++) { au[q] -= d2_u[q]; ag[q] -= d2_g[q]; } }
                            }
                        } else {
                            for (int32_t k = 0; k < D_z; k++) {
                                int32_t zk = (int32_t)z_in[k];
                                if (zk == 0) continue;
                                int32_t *au = A2_u + (size_t)k * (size_t)H2;
                                int32_t *ag = A2_g + (size_t)k * (size_t)H2;
                                for (int32_t q = 0; q < H2; q++) {
                                    au[q] += shr_trunc(zk * d2_u[q], 2);
                                    ag[q] += shr_trunc(zk * d2_g[q], 2);
                                }
                            }
                        }
                    }

                    /* L1 Credit = Direct Skip Int-TP + Top-Down L2->L1 Int-TP */
                    for (int32_t j = 0; j < H1; j++) {
                        const int8_t *woc = Ws1c8 + (size_t)j * (size_t)V_cls;
                        int32_t ac = 0;
                        for (int32_t c = 0; c < V_cls; c++) ac += err_c[c] * (int32_t)woc[c];
                        int32_t acc = shr_trunc(ac, 7);
                        if (do_s2 && H1_s2 > 0 && j >= s1_s2_off) {
                            const int8_t *wow = Ws1w8 + (size_t)(j - s1_s2_off) * (size_t)V_wrd + coff;
                            int32_t aw = 0;
                            for (int32_t m = 0; m < Mc; m++) aw += err_w[m] * (int32_t)wow[m];
                            acc += shr_trunc(aw, s2_cred_rsh);
                        }
                        if (has_l2) {
                            const int8_t *w2u = W2u8 + (size_t)j * (size_t)H2;
                            const int8_t *w2g = W2g8 + (size_t)j * (size_t)H2;
                            int32_t al2 = 0;
                            for (int32_t q = 0; q < H2; q++) {
                                al2 += d2_u[q] * (int32_t)w2u[q] + d2_g[q] * (int32_t)w2g[q];
                            }
                            acc += shr_trunc(al2, l2_back_rsh);
                        }
                        int32_t clp = clamp_i32(acc, -1024, 1024);
                        if (!l1_int4) {
                            d1[j] = binary_ste_gate(clp, m1[j], h1[j], margin_h);
                        } else {
                            /* Exact smooth linear Int-eProp credit (ZERO binary STE cliff!) */
                            int32_t mv = m1[j];
                            if ((mv >= 224 && clp > 0) || (mv <= -224 && clp < 0)) d1[j] = 0;
                            else                                                   d1[j] = clp;
                        }
                    }

                    /* Accumulate L1 Int-eProp Gradients (PURE AVX2, ZERO ATOMICS!) */
                    for (int32_t j = 0; j < H1; j++) {
                        int32_t dj = d1[j];
                        if (dj == 0) continue;
                        Ab1_u[j] += shr_trunc(dj * (int32_t)eb1_u[j], 6);
                        Ab1_g[j] += shr_trunc(dj * (int32_t)eb1_g[j], 6);
                    }
                    for (int32_t s = 0; s < n_seen; s++) {
                        int32_t f = slist[s];
                        int32_t *au = A1_ui + (size_t)f * (size_t)H1;
                        int32_t *ag = A1_gi + (size_t)f * (size_t)H1;
                        const int16_t *eu = e1_ui + (size_t)f * (size_t)H1;
                        const int16_t *eg = e1_gi + (size_t)f * (size_t)H1;
                        for (int32_t j = 0; j < H1; j++) {
                            int32_t dj = d1[j];
                            au[j] += shr_trunc(dj * (int32_t)eu[j], 6);
                            ag[j] += shr_trunc(dj * (int32_t)eg[j], 6);
                        }
                    }
                    if (use_tok_emb) {
                        int32_t d1_bank[4];
                        for (int32_t g = 0; g < 4; g++) {
                            int32_t s_d = 0;
                            for (int32_t k = 0; k < 64; k++) s_d += d1[g * 64 + k];
                            d1_bank[g] = shr_trunc(s_d, 4);
                        }
                        for (int32_t s = 0; s < n_tseen; s++) {
                            int32_t tk = tlist[s];
                            int32_t *au = A_toku + (size_t)tk * (size_t)H1;
                            const int16_t *eu = e_toku + (size_t)tk * (size_t)H1;
                            for (int32_t j = 0; j < H1; j++) au[j] += shr_trunc(d1[j] * (int32_t)eu[j], 6);
                            int32_t *agb = A_tokgb + (size_t)tk * 4u;
                            const int16_t *egb = e_tokgb + (size_t)tk * 4u;
                            for (int32_t g = 0; g < 4; g++) agb[g] += shr_trunc(d1_bank[g] * (int32_t)egb[g], 6);
                        }
                    }
                    for (int32_t g = 0; g < n_groups; g++) {
                        int32_t base = g * Hg;
                        for (int32_t k = 0; k < Hg; k++) {
                            int32_t src = base + k;
                            int32_t *au = A1_ur + (size_t)src * (size_t)Hg;
                            int32_t *ag = A1_gr + (size_t)src * (size_t)Hg;
                            const int16_t *eu = e1_ur + (size_t)src * (size_t)Hg;
                            const int16_t *eg = e1_gr + (size_t)src * (size_t)Hg;
                            for (int32_t j = 0; j < Hg; j++) {
                                int32_t dj = d1[base + j];
                                au[j] += shr_trunc(dj * (int32_t)eu[j], 6);
                                ag[j] += shr_trunc(dj * (int32_t)eg[j], 6);
                            }
                        }
                    }

                    /* --- 8. Causal Bipolar-Delta Write (AFTER scoring ids[t]!) --- */
                    if (use_delta_mem && tok_val_u32 != NULL) {
                        bipolar_delta_write(S_mem, dkeys, tok_val_u32[y_tok]);
                    }
                }

                /* Sparse O(chunk_len) trace cleanup */
                for (int32_t s = 0; s < n_seen; s++) {
                    int32_t f = slist[s];
                    memset(e1_ui + (size_t)f * (size_t)H1, 0, (size_t)H1 * sizeof(int16_t));
                    memset(e1_gi + (size_t)f * (size_t)H1, 0, (size_t)H1 * sizeof(int16_t));
                    sflag[f] = 0u;
                }
                if (use_tok_emb) {
                    for (int32_t s = 0; s < n_tseen; s++) {
                        int32_t tk = tlist[s];
                        memset(e_toku + (size_t)tk * (size_t)H1, 0, (size_t)H1 * sizeof(int16_t));
                        memset(e_tokgb + (size_t)tk * 4u, 0, 4u * sizeof(int16_t));
                        tflag[tk] = 0u;
                    }
                }
                memset(e1_ur, 0, sz_rec * sizeof(int16_t));
                memset(e1_gr, 0, sz_rec * sizeof(int16_t));
            }
        }

        /* --- Deterministic Thread Reduction into Thread-0 Accumulators --- */
        if (n_th == 2) {
            for (size_t i = 0; i < sz_in;  i++) { t_A1ui[0][i] += t_A1ui[1][i]; t_A1ui[1][i] = 0; t_A1gi[0][i] += t_A1gi[1][i]; t_A1gi[1][i] = 0; }
            for (size_t i = 0; i < sz_rec; i++) { t_A1ur[0][i] += t_A1ur[1][i]; t_A1ur[1][i] = 0; t_A1gr[0][i] += t_A1gr[1][i]; t_A1gr[1][i] = 0; }
            for (int32_t j = 0; j < H1; j++)    { t_Ab1u[0][j] += t_Ab1u[1][j]; t_Ab1u[1][j] = 0; t_Ab1g[0][j] += t_Ab1g[1][j]; t_Ab1g[1][j] = 0; }
            for (size_t i = 0; i < sz_s1c; i++) { t_As1c[0][i] += t_As1c[1][i]; t_As1c[1][i] = 0; }
            for (int32_t c = 0; c < V_cls; c++) { t_Abc[0][c]  += t_Abc[1][c];  t_Abc[1][c]  = 0; }
            if (has_l2) {
                for (size_t i = 0; i < sz_l2;  i++) { t_A2u[0][i]  += t_A2u[1][i];  t_A2u[1][i]  = 0; t_A2g[0][i] += t_A2g[1][i]; t_A2g[1][i] = 0; }
                for (int32_t q = 0; q < H2; q++)    { t_Ab2u[0][q] += t_Ab2u[1][q]; t_Ab2u[1][q] = 0; t_Ab2g[0][q] += t_Ab2g[1][q]; t_Ab2g[1][q] = 0; }
                for (size_t i = 0; i < sz_l2c; i++) { t_Al2c[0][i] += t_Al2c[1][i]; t_Al2c[1][i] = 0; }
            }
            if (use_delta_mem) {
                for (int h = 0; h < 4; h++) {
                    t_Amemc[0][h] += t_Amemc[1][h]; t_Amemc[1][h] = 0;
                    t_Amemw[0][h] += t_Amemw[1][h]; t_Amemw[1][h] = 0;
                }
            }
        }

        /* --- Pure-Integer Mini-Batch L1-Adam + Shadow Refresh --- */
        l1adam_i16((int64_t)sz_s1c, W_s1_cls, Ws1c8, t_As1c[0], M_s1c, V_s1c, step_cls, 64, wd_shift, 8128);
        l1adam_i32((int64_t)V_cls,  b_cls,    bc_e, 5, t_Abc[0], Mb_c, Vb_c, step_cls, 64, 32768);
        l1adam_i16((int64_t)sz_in,  W1_u_in,  W1ui8, t_A1ui[0], M1_ui, V1_ui, step_w1, 8, wd_shift, 8128);
        l1adam_i16((int64_t)sz_rec, W1_u_rec, W1ur8, t_A1ur[0], M1_ur, V1_ur, step_w1, 8, wd_shift, 8128);
        l1adam_i32((int64_t)H1,     b1_u,     b1u_e, 5, t_Ab1u[0], Mb1_u, Vb1_u, step_w1 >> 1, 8, 16384);
        l1adam_i16((int64_t)sz_in,  W1_g_in,  W1gi8, t_A1gi[0], M1_gi, V1_gi, step_g1, 8, wd_shift, 8128);
        l1adam_i16((int64_t)sz_rec, W1_g_rec, W1gr8, t_A1gr[0], M1_gr, V1_gr, step_g1, 8, wd_shift, 8128);
        l1adam_i32((int64_t)H1,     b1_g,     b1g_e, 6, t_Ab1g[0], Mb1_g, Vb1_g, step_g1, 8, 8192);

        if (use_tok_emb) {
            for (int32_t tk = 0; tk < V_wrd; tk++) {
                uint8_t v0 = t_tvis[0][tk], v1 = (n_th == 2) ? t_tvis[1][tk] : 0u;
                if (!(v0 | v1)) continue;
                t_tvis[0][tk] = 0u;
                if (n_th == 2) t_tvis[1][tk] = 0u;
                size_t off = (size_t)tk * (size_t)H1;
                size_t goff = (size_t)tk * 4u;
                if (v1) {
                    for (int32_t j = 0; j < H1; j++) { t_Atoku[0][off + j] += t_Atoku[1][off + j]; t_Atoku[1][off + j] = 0; }
                    for (int32_t g = 0; g < 4; g++)  { t_Atokgb[0][goff + g] += t_Atokgb[1][goff + g]; t_Atokgb[1][goff + g] = 0; }
                }
                l1adam_i16((int64_t)H1, W1_tok_u + off, Wtoku8 + off, t_Atoku[0] + off, M_toku + off, V_toku + off, step_tok, 16, wd_shift, 8128);
                l1adam_i16(4, W1_tok_gb + goff, Wtokg8 + goff, t_Atokgb[0] + goff, M_tokgb + goff, V_tokgb + goff, step_g1, 16, wd_shift, 4096);
            }
        }
        if (has_l2) {
            l1adam_i16((int64_t)sz_l2,  W2_u,     W2u8,  t_A2u[0],  M2_u,  V2_u,  step_l2, 16, wd_shift, 8128);
            l1adam_i16((int64_t)sz_l2,  W2_g,     W2g8,  t_A2g[0],  M2_g,  V2_g,  step_l2, 16, wd_shift, 8128);
            l1adam_i32((int64_t)H2,     b2_u,     b2u_e, 5, t_Ab2u[0], Mb2_u, Vb2_u, step_l2 >> 1, 16, 16384);
            l1adam_i32((int64_t)H2,     b2_g,     b2g_e, 5, t_Ab2g[0], Mb2_g, Vb2_g, step_l2 >> 1, 16, 16384);
            l1adam_i16((int64_t)sz_l2c, W_l2_cls, Wl2c8, t_Al2c[0], M_l2c, V_l2c, step_cls, 64, wd_shift, 8128);
        }
        if (use_delta_mem && W_mem_cls && W_mem_wrd) {
            l1adam_i16(4, W_mem_cls, Wmc8, t_Amemc[0], M_memc, V_memc, step_cls * 4, 8, 0, 8128);
            l1adam_i16(4, W_mem_wrd, Wmw8, t_Amemw[0], M_memw, V_memw, (step_wrd > 0 ? step_wrd : step_cls) * 4, 8, 0, 8128);
            for (int h = 0; h < 4; h++) {
                if (W_mem_cls[h] < 0) { W_mem_cls[h] = 0; Wmc8[h] = 0; }
                if (W_mem_wrd[h] < 0) { W_mem_wrd[h] = 0; Wmw8[h] = 0; }
            }
        }
        if (has_s2) {
            for (int32_t c = 0; c < V_cls; c++) {
                uint8_t v0 = t_cvis[0][c], v1 = (n_th == 2) ? t_cvis[1][c] : 0u;
                if (!(v0 | v1)) continue;
                t_cvis[0][c] = 0u;
                if (n_th == 2) t_cvis[1][c] = 0u;
                uint16_t coff = cls_off[c];
                int32_t Mc = (int32_t)(cls_off[c + 1] - coff);
                if (Mc <= 1) continue;
                if (v1) {
                    for (int32_t m = 0; m < Mc; m++) { t_Abw[0][coff + m] += t_Abw[1][coff + m]; t_Abw[1][coff + m] = 0; }
                }
                l1adam_i32((int64_t)Mc, b_wrd + coff, bw_e + coff, 5, t_Abw[0] + coff, Mb_w + coff, Vb_w + coff, step_wrd, 96, 32768);
                if (H1_s2 > 0) {
                    for (int32_t k = 0; k < H1_s2; k++) {
                        size_t ro = (size_t)k * (size_t)V_wrd + coff;
                        if (v1) {
                            for (int32_t m = 0; m < Mc; m++) { t_As1w[0][ro + m] += t_As1w[1][ro + m]; t_As1w[1][ro + m] = 0; }
                        }
                        l1adam_i16((int64_t)Mc, W_s1_wrd + ro, Ws1w8 + ro, t_As1w[0] + ro, M_s1w + ro, V_s1w + ro, step_wrd, 96, wd_shift_wrd, 8128);
                    }
                }
                if (has_l2 && H2_s2 > 0) {
                    for (int32_t q = 0; q < H2_s2; q++) {
                        size_t ro = (size_t)q * (size_t)V_wrd + coff;
                        if (v1) {
                            for (int32_t m = 0; m < Mc; m++) { t_Al2w[0][ro + m] += t_Al2w[1][ro + m]; t_Al2w[1][ro + m] = 0; }
                        }
                        l1adam_i16((int64_t)Mc, W_l2_wrd + ro, Wl2w8 + ro, t_Al2w[0] + ro, M_l2w + ro, V_l2w + ro, step_wrd, 96, wd_shift_wrd, 8128);
                    }
                }
            }
        }
    }

    for (int th = 0; th < V29_MAX_T; th++) {
        free(t_A1ui[th]); free(t_A1gi[th]); free(t_A1ur[th]); free(t_A1gr[th]);
        free(t_Ab1u[th]); free(t_Ab1g[th]); free(t_Atoku[th]); free(t_Atokgb[th]);
        free(t_A2u[th]);  free(t_A2g[th]);  free(t_Ab2u[th]); free(t_Ab2g[th]);
        free(t_As1c[th]); free(t_Abc[th]);  free(t_Al2c[th]);
        free(t_As1w[th]); free(t_Abw[th]);  free(t_Al2w[th]);
        free(t_e1ui[th]); free(t_e1gi[th]); free(t_e1ur[th]); free(t_e1gr[th]);
        free(t_etoku[th]); free(t_etokgb[th]);
        free(t_cvis[th]); free(t_tvis[th]); free(t_sflag[th]); free(t_slist[th]);
        free(t_tflag[th]); free(t_tlist[th]);
    }
    free(W1ui8); free(W1gi8); free(W1ur8); free(W1gr8); free(Wtoku8); free(Wtokg8);
    free(W2u8); free(W2g8); free(Ws1c8); free(Wl2c8); free(Ws1w8); free(Wl2w8);
    free(b1u_e); free(b1g_e); free(b2u_e); free(b2g_e); free(bc_e); free(bw_e);
}

/* -------------------------------------------------------------------------
 * 2. BIT-EXACT INT8 CAUSAL STREAM EVALUATION (RETURNS DELTA LOGITS + TIMING)
 * ------------------------------------------------------------------------- */
void eval_v29_int8_stream_c(
    int32_t         N,
    const uint16_t *ids,
    const uint8_t  *reset_mask,
    const uint16_t *feat_table,
    const uint32_t *tok_key_u32,
    const uint32_t *tok_val_u32,
    const uint16_t *cls_val_u16,
    const uint16_t *wrd_val_u16,
    const uint8_t  *tok_to_cls,
    const uint16_t *cls_off,
    const uint64_t *wrd_off,
    int32_t         K_in,
    int32_t         N_in,
    int32_t         V_cls,
    int32_t         V_wrd,
    int32_t         H1,
    int32_t         H2,
    int32_t         H1_s2,
    int32_t         H2_s2,
    int32_t         use_tok_emb,
    int32_t         use_delta_mem,
    int32_t         l2_act_mode,
    int32_t         in_u_sh,
    int32_t         in_g_rsh,
    int32_t         rec_u_sh,
    int32_t         rec_g_rsh,
    int32_t         out_cls_rsh,
    int32_t         out_wrd_rsh,
    int32_t         l2_in_rsh,
    int32_t         l2_out_cls_rsh,
    int32_t         l2_out_wrd_rsh,
    const int8_t   *W1ui8, const int8_t *W1gi8, const int8_t *W1ur8, const int8_t *W1gr8,
    const int32_t  *b1_u,  const int32_t *b1_g,
    const int8_t   *Wtoku8, const int8_t *Wtokg8,
    const int8_t   *W2u8,  const int8_t *W2g8, const int32_t *b2_u, const int32_t *b2_g,
    const int8_t   *Ws1c8, const int32_t *b_cls, const int8_t *Wl2c8,
    const int8_t   *Ws1w8, const int32_t *b_wrd, const int8_t *Wl2w8,
    const int8_t   *Wmc8,  const int8_t *Wmw8,
    int32_t        *out_dc,
    int32_t        *out_dw,
    uint64_t       *out_elapsed_ns
) {
    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    const int32_t n_groups = 4;
    const int32_t Hg = H1 / n_groups;
    const int32_t s1_s2_off = H1 - H1_s2;
    const int32_t has_l2 = (H2 > 0 && W2u8 != NULL && W2g8 != NULL);
    const int32_t D_z = H1 + (use_delta_mem ? V29_MEM_DIM : 0);
    const int32_t l2_int4 = (l2_act_mode & 1);
    const int32_t l1_int4 = ((l2_act_mode >> 1) & 1);
    const int32_t eff_rec_u_sh    = rec_u_sh - (l1_int4 ? 2 : 0);
    const int32_t eff_rec_g_rsh   = rec_g_rsh + (l1_int4 ? 2 : 0);
    const int32_t eff_out_cls_rsh = out_cls_rsh + (l1_int4 ? 2 : 0);
    const int32_t eff_out_wrd_rsh = out_wrd_rsh + (l1_int4 ? 2 : 0);
    const int32_t eff_l2_in_rsh   = l2_in_rsh + (l1_int4 ? 2 : 0);
    const int32_t eff_l2_cls_rsh  = l2_out_cls_rsh + (l2_int4 ? 2 : 0);
    const int32_t eff_l2_wrd_rsh  = l2_out_wrd_rsh + (l2_int4 ? 2 : 0);

    int32_t b1u_e[V29_MAX_H1], b1g_e[V29_MAX_H1], b2u_e[V29_MAX_H2], b2g_e[V29_MAX_H2], bc_e[256];
    for (int32_t j = 0; j < H1; j++) { b1u_e[j] = shr_trunc(b1_u[j], 5); b1g_e[j] = shr_trunc(b1_g[j], 6); }
    for (int32_t c = 0; c < V_cls; c++) bc_e[c] = shr_trunc(b_cls[c], 5);
    if (has_l2) for (int32_t q = 0; q < H2; q++) { b2u_e[q] = shr_trunc(b2_u[q], 5); b2g_e[q] = shr_trunc(b2_g[q], 5); }
    int32_t *bw_e = (int32_t *)malloc((size_t)V_wrd * sizeof(int32_t));
    for (int32_t v = 0; v < V_wrd; v++) bw_e[v] = shr_trunc(b_wrd[v], 5);

    int32_t m1[V29_MAX_H1], u1_sum[V29_MAX_H1], a1_sum[V29_MAX_H1], in_u[V29_MAX_H1], in_g[V29_MAX_H1];
    int8_t  s1[V29_MAX_H1], s1_prev[V29_MAX_H1], z_in[V29_MAX_Z], h2[V29_MAX_H2];
    int32_t u2[V29_MAX_H2], g2[V29_MAX_H2];
    int16_t S_mem[V29_MEM_H][V29_MEM_D][V29_MEM_D];
    int8_t  dkeys[V29_MEM_H][V29_MEM_D];
    uint32_t rv_u32[4], rm_u32[4];

    memset(m1, 0, sizeof(m1));
    memset(s1, 0, sizeof(s1));
    if (use_delta_mem) memset(S_mem, 0, sizeof(S_mem));
    int32_t rec_act = 0;
    int32_t seg_start = 0;

    for (int32_t t = 1; t < N; t++) {
        if (reset_mask != NULL && reset_mask[t]) {
            memset(m1, 0, sizeof(m1));
            memset(s1, 0, sizeof(s1));
            if (use_delta_mem) memset(S_mem, 0, sizeof(S_mem));
            rec_act = 0;
            seg_start = t - 1;
        }
        memcpy(s1_prev, s1, (size_t)H1);
        uint16_t x_tok = ids[t - 1];
        uint16_t x_t2  = (t - 2 >= seg_start) ? ids[t - 2] : 0u;
        const uint16_t *ft = feat_table + (size_t)x_tok * (size_t)K_in;

        memset(u1_sum, 0, (size_t)H1 * sizeof(int32_t));
        memset(a1_sum, 0, (size_t)H1 * sizeof(int32_t));
        if (rec_act) {
            if (!l1_int4) {
                for (int32_t g = 0; g < n_groups; g++) {
                    int32_t base = g * Hg;
                    int32_t *ud = u1_sum + base, *ad = a1_sum + base;
                    for (int32_t k = 0; k < Hg; k++) {
                        int32_t src = base + k;
                        const int8_t *wu = W1ur8 + (size_t)src * (size_t)Hg;
                        const int8_t *wg = W1gr8 + (size_t)src * (size_t)Hg;
                        if (s1_prev[src] > 0) {
                            for (int32_t j = 0; j < Hg; j++) { ud[j] += (int32_t)wu[j]; ad[j] += (int32_t)wg[j]; }
                        } else {
                            for (int32_t j = 0; j < Hg; j++) { ud[j] -= (int32_t)wu[j]; ad[j] -= (int32_t)wg[j]; }
                        }
                    }
                }
            } else {
                for (int32_t g = 0; g < n_groups; g++) {
                    int32_t base = g * Hg;
                    int32_t *ud = u1_sum + base, *ad = a1_sum + base;
                    for (int32_t k = 0; k < Hg; k++) {
                        int32_t src = base + k;
                        int32_t sp = (int32_t)s1_prev[src];
                        if (sp == 0) continue;
                        const int8_t *wu = W1ur8 + (size_t)src * (size_t)Hg;
                        const int8_t *wg = W1gr8 + (size_t)src * (size_t)Hg;
                        for (int32_t j = 0; j < Hg; j++) { ud[j] += sp * (int32_t)wu[j]; ad[j] += sp * (int32_t)wg[j]; }
                    }
                }
            }
        }
        memset(in_u, 0, (size_t)H1 * sizeof(int32_t));
        memset(in_g, 0, (size_t)H1 * sizeof(int32_t));
        for (int32_t k = 0; k < K_in; k++) {
            uint16_t fid = ft[k];
            if (fid == 0xFFFFu || (int32_t)fid >= N_in) continue;
            const int8_t *wu = W1ui8 + (size_t)fid * (size_t)H1;
            const int8_t *wg = W1gi8 + (size_t)fid * (size_t)H1;
            for (int32_t j = 0; j < H1; j++) { in_u[j] += (int32_t)wu[j]; in_g[j] += (int32_t)wg[j]; }
        }
        if (use_tok_emb) {
            const int8_t *wtu = Wtoku8 + (size_t)x_tok * (size_t)H1;
            const int8_t *wtg = Wtokg8 + (size_t)x_tok * 4u;
            for (int32_t j = 0; j < H1; j++) {
                in_u[j] += ((int32_t)wtu[j]) << 1;
                in_g[j] += (int32_t)wtg[j >> 6];
            }
        }
        for (int32_t j = 0; j < H1; j++) {
            int32_t ru = (eff_rec_u_sh >= 0) ? (u1_sum[j] << eff_rec_u_sh) : shr_trunc(u1_sum[j], -eff_rec_u_sh);
            int32_t ur = b1u_e[j] + ru + (in_u[j] << in_u_sh);
            int32_t ar = b1g_e[j] + shr_trunc(a1_sum[j], eff_rec_g_rsh) + (in_g_rsh > 0 ? shr_trunc(in_g[j], in_g_rsh) : in_g[j]);
            int32_t u = int_tanh_q8(ur);
            int32_t al = clamp_i32((ar + 64) >> 3, 0, 16);
            m1[j] = shr4_round(al * m1[j] + (16 - al) * u);
            if (!l1_int4) {
                s1[j] = (m1[j] > 0) ? 1 : -1;
            } else {
                s1[j] = (int8_t)clamp_i32(shr_trunc(m1[j], 5), -7, 7);
            }
        }
        rec_act = 1;

        memcpy(z_in, s1, (size_t)H1);
        if (use_delta_mem && tok_key_u32 != NULL) {
            build_delta_keys(tok_key_u32[x_tok], tok_key_u32[x_t2], s1, dkeys);
            bipolar_delta_read(S_mem, dkeys, z_in + H1, rv_u32, rm_u32);
            if (l1_int4) {
                for (int32_t k = 0; k < V29_MEM_DIM; k++) z_in[H1 + k] = (int8_t)(z_in[H1 + k] * 4);
            }
        }

        if (has_l2) {
            memset(u2, 0, (size_t)H2 * sizeof(int32_t));
            memset(g2, 0, (size_t)H2 * sizeof(int32_t));
            if (!l1_int4) {
                for (int32_t k = 0; k < D_z; k++) {
                    int8_t zk = z_in[k];
                    if (zk == 0) continue;
                    const int8_t *wu = W2u8 + (size_t)k * (size_t)H2;
                    const int8_t *wg = W2g8 + (size_t)k * (size_t)H2;
                    if (zk > 0) { for (int32_t q = 0; q < H2; q++) { u2[q] += (int32_t)wu[q]; g2[q] += (int32_t)wg[q]; } }
                    else        { for (int32_t q = 0; q < H2; q++) { u2[q] -= (int32_t)wu[q]; g2[q] -= (int32_t)wg[q]; } }
                }
            } else {
                for (int32_t k = 0; k < D_z; k++) {
                    int32_t zk = (int32_t)z_in[k];
                    if (zk == 0) continue;
                    const int8_t *wu = W2u8 + (size_t)k * (size_t)H2;
                    const int8_t *wg = W2g8 + (size_t)k * (size_t)H2;
                    for (int32_t q = 0; q < H2; q++) { u2[q] += zk * (int32_t)wu[q]; g2[q] += zk * (int32_t)wg[q]; }
                }
            }
            if (!l2_int4) {
                for (int32_t q = 0; q < H2; q++) {
                    int32_t uv = clamp_i32(b2u_e[q] + shr_trunc(u2[q], eff_l2_in_rsh), -512, 512);
                    int32_t gv = clamp_i32(b2g_e[q] + shr_trunc(g2[q], eff_l2_in_rsh), -512, 512);
                    h2[q] = (gv > 0) ? ((uv > 0) ? 1 : -1) : 0;
                }
            } else {
                for (int32_t q = 0; q < H2; q++) {
                    int32_t uv = clamp_i32(b2u_e[q] + shr_trunc(u2[q], eff_l2_in_rsh), -768, 768);
                    int32_t gv = clamp_i32(b2g_e[q] + shr_trunc(g2[q], eff_l2_in_rsh), -512, 512);
                    int32_t uq = clamp_i32(shr_trunc(int_tanh_q8(uv), 5), -7, 7);
                    h2[q] = (gv > 0) ? (int8_t)uq : 0;
                }
            }
        }

        int32_t *dc = out_dc + (size_t)t * (size_t)V_cls;
        memset(dc, 0, (size_t)V_cls * sizeof(int32_t));
        if (!l1_int4) {
            for (int32_t k = 0; k < H1; k++) {
                const int8_t *wo = Ws1c8 + (size_t)k * (size_t)V_cls;
                if (s1[k] > 0) { for (int32_t c = 0; c < V_cls; c++) dc[c] += (int32_t)wo[c]; }
                else           { for (int32_t c = 0; c < V_cls; c++) dc[c] -= (int32_t)wo[c]; }
            }
        } else {
            for (int32_t k = 0; k < H1; k++) {
                int32_t sk = (int32_t)s1[k];
                if (sk == 0) continue;
                const int8_t *wo = Ws1c8 + (size_t)k * (size_t)V_cls;
                for (int32_t c = 0; c < V_cls; c++) dc[c] += sk * (int32_t)wo[c];
            }
        }
        if (eff_out_cls_rsh > 0) for (int32_t c = 0; c < V_cls; c++) dc[c] = shr_trunc(dc[c], eff_out_cls_rsh);
        if (has_l2) {
            int32_t l2_c[256];
            memset(l2_c, 0, (size_t)V_cls * sizeof(int32_t));
            if (!l2_int4) {
                for (int32_t q = 0; q < H2; q++) {
                    int8_t hq = h2[q];
                    if (hq == 0) continue;
                    const int8_t *wo = Wl2c8 + (size_t)q * (size_t)V_cls;
                    if (hq > 0) { for (int32_t c = 0; c < V_cls; c++) l2_c[c] += (int32_t)wo[c]; }
                    else        { for (int32_t c = 0; c < V_cls; c++) l2_c[c] -= (int32_t)wo[c]; }
                }
            } else {
                for (int32_t q = 0; q < H2; q++) {
                    int32_t hq = (int32_t)h2[q];
                    if (hq == 0) continue;
                    const int8_t *wo = Wl2c8 + (size_t)q * (size_t)V_cls;
                    for (int32_t c = 0; c < V_cls; c++) l2_c[c] += hq * (int32_t)wo[c];
                }
            }
            if (eff_l2_cls_rsh > 0) for (int32_t c = 0; c < V_cls; c++) dc[c] += shr_trunc(l2_c[c], eff_l2_cls_rsh);
            else                    for (int32_t c = 0; c < V_cls; c++) dc[c] += l2_c[c];
        }
        if (use_delta_mem && cls_val_u16 != NULL && Wmc8 != NULL) {
            for (int h = 0; h < 4; h++) {
                int32_t wmh = (int32_t)Wmc8[h];
                uint32_t rv16 = rv_u32[h] >> 16, rm16 = rm_u32[h] >> 16;
                if (wmh == 0 || rm16 == 0u) continue;
                for (int32_t c = 0; c < V_cls; c++) dc[c] += shr_trunc(wmh * xnor16_score(rv16, rm16, cls_val_u16[c]), 2);
            }
        }
        for (int32_t c = 0; c < V_cls; c++) dc[c] += bc_e[c];

        uint16_t y_tok = ids[t];
        int32_t y_c = (int32_t)tok_to_cls[y_tok];
        uint16_t coff = cls_off[y_c];
        int32_t Mc = (int32_t)(cls_off[y_c + 1] - coff);
        if (out_dw != NULL && Mc > 1 && Mc <= 128) {
            int32_t *dw = out_dw + wrd_off[t];
            memset(dw, 0, (size_t)Mc * sizeof(int32_t));
            if (H1_s2 > 0) {
                if (!l1_int4) {
                    for (int32_t k = 0; k < H1_s2; k++) {
                        const int8_t *ww = Ws1w8 + (size_t)k * (size_t)V_wrd + coff;
                        if (s1[s1_s2_off + k] > 0) { for (int32_t m = 0; m < Mc; m++) dw[m] += (int32_t)ww[m]; }
                        else                       { for (int32_t m = 0; m < Mc; m++) dw[m] -= (int32_t)ww[m]; }
                    }
                } else {
                    for (int32_t k = 0; k < H1_s2; k++) {
                        int32_t sk = (int32_t)s1[s1_s2_off + k];
                        if (sk == 0) continue;
                        const int8_t *ww = Ws1w8 + (size_t)k * (size_t)V_wrd + coff;
                        for (int32_t m = 0; m < Mc; m++) dw[m] += sk * (int32_t)ww[m];
                    }
                }
                if (eff_out_wrd_rsh > 0) for (int32_t m = 0; m < Mc; m++) dw[m] = shr_trunc(dw[m], eff_out_wrd_rsh);
            }
            if (has_l2 && H2_s2 > 0) {
                int32_t l2_w[128];
                memset(l2_w, 0, (size_t)Mc * sizeof(int32_t));
                if (!l2_int4) {
                    for (int32_t q = 0; q < H2_s2; q++) {
                        int8_t hq = h2[q];
                        if (hq == 0) continue;
                        const int8_t *ww = Wl2w8 + (size_t)q * (size_t)V_wrd + coff;
                        if (hq > 0) { for (int32_t m = 0; m < Mc; m++) l2_w[m] += (int32_t)ww[m]; }
                        else        { for (int32_t m = 0; m < Mc; m++) l2_w[m] -= (int32_t)ww[m]; }
                    }
                } else {
                    for (int32_t q = 0; q < H2_s2; q++) {
                        int32_t hq = (int32_t)h2[q];
                        if (hq == 0) continue;
                        const int8_t *ww = Wl2w8 + (size_t)q * (size_t)V_wrd + coff;
                        for (int32_t m = 0; m < Mc; m++) l2_w[m] += hq * (int32_t)ww[m];
                    }
                }
                if (eff_l2_wrd_rsh > 0) for (int32_t m = 0; m < Mc; m++) dw[m] += shr_trunc(l2_w[m], eff_l2_wrd_rsh);
                else                    for (int32_t m = 0; m < Mc; m++) dw[m] += l2_w[m];
            }
            if (use_delta_mem && wrd_val_u16 != NULL && Wmw8 != NULL) {
                const uint16_t *wv = wrd_val_u16 + coff;
                for (int h = 0; h < 4; h++) {
                    int32_t wmh = (int32_t)Wmw8[h];
                    uint32_t rv16 = rv_u32[h] & 0xFFFFu, rm16 = rm_u32[h] & 0xFFFFu;
                    if (wmh == 0 || rm16 == 0u) continue;
                    for (int32_t m = 0; m < Mc; m++) dw[m] += shr_trunc(wmh * xnor16_score(rv16, rm16, wv[m]), 2);
                }
            }
            for (int32_t m = 0; m < Mc; m++) dw[m] += bw_e[coff + m];
        }

        if (use_delta_mem && tok_val_u32 != NULL) {
            bipolar_delta_write(S_mem, dkeys, tok_val_u32[y_tok]);
        }
    }
    free(bw_e);

    clock_gettime(CLOCK_MONOTONIC, &ts1);
    int64_t ns = (int64_t)(ts1.tv_sec - ts0.tv_sec) * 1000000000LL + (int64_t)(ts1.tv_nsec - ts0.tv_nsec);
    if (out_elapsed_ns) *out_elapsed_ns = (ns > 0) ? (uint64_t)ns : 0ULL;
}
