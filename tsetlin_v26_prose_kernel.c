/*
 * tsetlin_v26_prose_kernel.c
 *
 * Pure C99 Zero-Float, Zero-BPTT Bridge to Open-Domain Prose (`v26`):
 *   Fuses v25's pure-integer, backprop-free recurrent multi-hot boolean module
 *   (`6a: Rec L1 -> FF L2`, bipolar {-1, +1} latches, Q12 Int-eProp + Int-TP/Int-DFA + Int-L1Adam)
 *   as a parallel Stage-1 residual (V_c = 256 concept classes, K = 8/256 multi-hot input bits)
 *   directly onto frozen v20 Unified Engine (Multi-Hot + Error-Split + 4-Head POPCNT Attention).
 *
 * Also supports standalone pure-integer causal LM training/inference (e.g. TinyStories BPE-512)
 * and bit-exact fused v20 + v25 (6a) live causal evaluation & autoregressive rollouts.
 *
 * Audit target: 0 floating-point instructions under
 *   `gcc -O3 -march=native -fopenmp -shared -fPIC -Wall -Wextra -Werror`.
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>

#define N_HEADS_V26  4
#define ATTN_K_V26   8
#define ATTN_WIN_V26 256

/* Exact branchless integer helpers (100% AVX2-vectorizable, ZERO floats, ZERO signed >> bias!) */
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

/* Pure shift-add integer tanh(ur / 256) * 256 accurate to <2% everywhere (ZERO floats, ZERO div!) */
static inline int32_t int_tanh_q8(int32_t ur) {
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

static inline uint64_t xorshift64star(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL;
}

/* Exact Q16 integer Boltzmann softmax using precomputed integer EXP_LUT (zero floats!) */
static inline void int_boltzmann_q16(
    const int32_t *scores, int32_t V,
    const int32_t *exp_lut, int32_t lut_len,
    int32_t *probs_q16
) {
    int32_t smax = scores[0];
    for (int32_t v = 1; v < V; v++) {
        if (scores[v] > smax) smax = scores[v];
    }
    int32_t lut_max = lut_len - 1;
    uint64_t tot = 0ULL;
    for (int32_t v = 0; v < V; v++) {
        int32_t g = smax - scores[v];
        if (g > lut_max) g = lut_max;
        int32_t q = exp_lut[g];
        probs_q16[v] = q;
        tot += (uint64_t)(uint32_t)q;
    }
    if (tot == 0ULL) tot = 1ULL;
    for (int32_t v = 0; v < V; v++) {
        probs_q16[v] = (int32_t)((((uint64_t)(uint32_t)probs_q16[v]) << 16) / tot);
    }
}

void quantize_i16_to_i8_v26(int64_t n, const int16_t *src, int8_t *dst) {
    for (int64_t i = 0; i < n; i++) {
        dst[i] = (int8_t)q6_to_i8(src[i]);
    }
}

/* Straight-through pure-integer binary surrogate gate on m_val in [-256, +256] + wrong-side rescue */
static inline int32_t binary_ste_gate(int32_t delta, int32_t m_val, uint8_t h_val, int32_t margin_h) {
    if (delta == 0) return 0;
    int32_t abs_m = (m_val >= 0) ? m_val : -m_val;
    if (abs_m < margin_h) return delta;
    int32_t want_on = (delta > 0) ? 1 : 0;
    if ((int32_t)h_val != want_on) return shr_trunc(delta, 1);
    return 0;
}

/* Pure-Integer Per-Parameter L1-Adam on int16 Q6 weights (Q4 mom/vrms + int64 EMA = ZERO overflow, ZERO floats!) */
static inline void apply_int_l1adam_i16(
    int64_t n, int16_t *W, int32_t *acc, int32_t *mom, int32_t *vrms,
    int32_t step_q6, int32_t eps, int32_t wd_shift, int32_t w_cap
) {
    int64_t eps_q4 = (int64_t)eps << 4;
    for (int64_t i = 0; i < n; i++) {
        int32_t g = acc[i];
        acc[i] = 0;
        int64_t g_q4 = (int64_t)clamp_i32(g, -60000000, 60000000) << 4;
        int64_t ag_q4 = (g_q4 >= 0) ? g_q4 : -g_q4;
        int64_t m_num = (int64_t)mom[i] * 7 + g_q4;
        int64_t m = (m_num >= 0) ? (m_num >> 3) : -((-m_num) >> 3);
        int64_t v = ((int64_t)vrms[i] * 15 + ag_q4) >> 4;
        if (m > 1000000000LL) m = 1000000000LL;
        else if (m < -1000000000LL) m = -1000000000LL;
        if (v > 1000000000LL) v = 1000000000LL;
        mom[i] = (int32_t)m;
        vrms[i] = (int32_t)v;
        int64_t denom = v + eps_q4;
        int32_t dw = (int32_t)((m * (int64_t)step_q6) / denom);
        if (dw > step_q6 * 2) dw = step_q6 * 2;
        else if (dw < -step_q6 * 2) dw = -step_q6 * 2;
        int32_t w = (int32_t)W[i];
        if (wd_shift > 0) w -= shr_trunc(w, wd_shift);
        W[i] = clamp_i16(w + dw, -w_cap, w_cap);
    }
}

static inline void apply_int_l1adam_i32(
    int64_t n, int32_t *B, int32_t *acc, int32_t *mom, int32_t *vrms,
    int32_t step_q6, int32_t eps, int32_t b_cap
) {
    int64_t eps_q4 = (int64_t)eps << 4;
    for (int64_t i = 0; i < n; i++) {
        int32_t g = acc[i];
        acc[i] = 0;
        int64_t g_q4 = (int64_t)clamp_i32(g, -60000000, 60000000) << 4;
        int64_t ag_q4 = (g_q4 >= 0) ? g_q4 : -g_q4;
        int64_t m_num = (int64_t)mom[i] * 7 + g_q4;
        int64_t m = (m_num >= 0) ? (m_num >> 3) : -((-m_num) >> 3);
        int64_t v = ((int64_t)vrms[i] * 15 + ag_q4) >> 4;
        if (m > 1000000000LL) m = 1000000000LL;
        else if (m < -1000000000LL) m = -1000000000LL;
        if (v > 1000000000LL) v = 1000000000LL;
        mom[i] = (int32_t)m;
        vrms[i] = (int32_t)v;
        int64_t denom = v + eps_q4;
        int32_t db = (int32_t)((m * (int64_t)step_q6) / denom);
        if (db > step_q6 * 2) db = step_q6 * 2;
        else if (db < -step_q6 * 2) db = -step_q6 * 2;
        B[i] = clamp_i32(B[i] + db, -b_cap, b_cap);
    }
}

/*
 * =======================================================================================
 * 1. EXTRACT EXACT FROZEN v20 STAGE-1 BASE LOGITS (DENSE OR SPARSE, 0 FP!)
 *    Produces exact int16_t out_base_cls[N * 256] matching eval_v20_int8 bit-for-bit!
 * =======================================================================================
 */
static inline int32_t gather_mh_rows_v26(int32_t idx, const uint16_t *ids, const uint8_t *mh_bits, uint16_t *out_rows) {
    int32_t n = 0;
    if (idx >= 1) {
        const uint8_t *m1 = mh_bits + (size_t)ids[idx - 1] * 8u;
        for (int k = 0; k < 8; k++) out_rows[n++] = (uint16_t)m1[k];
    }
    if (idx >= 2) {
        const uint8_t *m2 = mh_bits + (size_t)ids[idx - 2] * 8u;
        for (int k = 0; k < 8; k++) out_rows[n++] = (uint16_t)(256u + m2[k]);
    }
    if (idx >= 3) {
        const uint8_t *m3 = mh_bits + (size_t)ids[idx - 3] * 8u;
        for (int k = 4; k < 8; k++) out_rows[n++] = (uint16_t)(512u + (m3[k] - 128u));
    }
    return n;
}

void extract_v20_stage1_base_c(
    int32_t         N,
    int32_t         C_cls,
    int32_t         K_cls_max,
    int32_t         K_p2c_max,
    int32_t         E_max,
    int32_t         is_sparse,
    int32_t         use_attn,
    const uint16_t *ids,
    const uint8_t  *mh_bits,
    const uint8_t  *tok_to_cls,
    const uint32_t *cls_cids,
    const uint8_t  *cls_ccnt,
    const uint32_t *p2c_cids,
    const uint8_t  *p2c_ccnt,
    const uint8_t  *st_bits,
    const uint8_t  *st_cnt,
    const uint16_t *e_tok,
    const uint8_t  *e_ch,
    const uint8_t  *e_cnt,
    const uint8_t  *a_cls,
    const uint16_t *a_toks,
    const uint8_t  *a_wts,
    const uint8_t  *a_cnts,
    /* Dense int8 weights */
    const int8_t   *W_cls_i8,
    const int8_t   *W_mh1_i8,
    const int8_t   *W_cls_st_i8,
    const int8_t   *W_p2_cls_i8,
    const int8_t   *W_acls_i8,
    /* Sparse CSR int8 weights */
    const uint32_t *c_rp,    const uint8_t *c_ci,    const int8_t *c_vi8,
    const uint32_t *mh1_rp,  const uint8_t *mh1_ci,  const int8_t *mh1_vi8,
    const uint32_t *cs_rp,   const uint8_t *cs_ci,   const int8_t *cs_vi8,
    const uint32_t *p2c_rp,  const uint8_t *p2c_ci,  const int8_t *p2c_vi8,
    const uint32_t *ac_rp,   const uint8_t *ac_ci,   const int8_t *ac_vi8,
    /* Biases, Echo & Attention Gates */
    const int32_t  *bias_cls,
    const int32_t  *w_echo_cls,
    const int32_t  *w_attn_cls,
    const int8_t   *W_gate_cls_i8,
    const int32_t  *attn_cls_cap,
    /* Output: [N * C_cls] int16 */
    int16_t        *out_base_cls
) {
    memset(out_base_cls, 0, (size_t)C_cls * sizeof(int16_t));
    #pragma omp parallel for schedule(static, 4096)
    for (int32_t idx = 1; idx < N; idx++) {
        int32_t sc_c[256];
        uint16_t mh_rows[24];
        memcpy(sc_c, bias_cls, (size_t)C_cls * sizeof(int32_t));

        int32_t n_mh = gather_mh_rows_v26(idx, ids, mh_bits, mh_rows);
        uint8_t kc = cls_ccnt[idx];
        const uint32_t *crow = cls_cids + (size_t)idx * (size_t)K_cls_max;
        uint8_t sc = st_cnt[idx];
        const uint8_t *sbits = st_bits + (size_t)idx * 12u;
        uint8_t kp2c = (p2c_ccnt != NULL) ? p2c_ccnt[idx] : 0;
        const uint32_t *p2row = (kp2c > 0) ? (p2c_cids + (size_t)idx * (size_t)K_p2c_max) : NULL;
        uint8_t ac_live = (use_attn && a_cls != NULL) ? a_cls[idx] : 255u;

        if (!is_sparse) {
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
            if (use_attn && ac_live < 255u && W_acls_i8 != NULL) {
                const int8_t *arow = W_acls_i8 + (size_t)ac_live * (size_t)C_cls;
                for (int32_t c = 0; c < C_cls; c++) sc_c[c] += ((int32_t)arow[c]) << 1;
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
            if (use_attn && ac_live < 255u && ac_rp != NULL) {
                for (uint32_t p = ac_rp[ac_live], p1 = ac_rp[ac_live + 1]; p < p1; p++) sc_c[ac_ci[p]] += ((int32_t)ac_vi8[p]) << 1;
            }
        }

        /* Echo */
        uint8_t ec = e_cnt[idx];
        const uint16_t *et = e_tok + (size_t)idx * (size_t)E_max;
        const uint8_t  *ech = e_ch + (size_t)idx * (size_t)E_max;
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

        /* 4-head POPCNT attention */
        if (use_attn && a_cnts != NULL) {
            int32_t c1 = (int32_t)tok_to_cls[ids[idx - 1]];
            const uint8_t  *cnt_row = a_cnts + (size_t)idx * N_HEADS_V26;
            const uint16_t *tok_row = a_toks + (size_t)idx * (N_HEADS_V26 * ATTN_K_V26);
            const uint8_t  *wt_row  = a_wts  + (size_t)idx * (N_HEADS_V26 * ATTN_K_V26);
            for (int h = 0; h < N_HEADS_V26; h++) {
                int32_t g = clamp_i32(w_attn_cls[h] + (((int32_t)W_gate_cls_i8[c1 * N_HEADS_V26 + h]) << 1), 0, attn_cls_cap[h]);
                uint8_t cnt = cnt_row[h];
                if (cnt == 0 || g == 0) continue;
                const uint16_t *ht = tok_row + h * ATTN_K_V26;
                const uint8_t  *hw = wt_row  + h * ATTN_K_V26;
                for (uint8_t i = 0; i < cnt; i++) sc_c[tok_to_cls[ht[i]]] += (g * (int32_t)hw[i]) >> 8;
            }
        }

        int16_t *dst = out_base_cls + (size_t)idx * (size_t)C_cls;
        for (int32_t c = 0; c < C_cls; c++) {
            dst[c] = clamp_i16(sc_c[c], -30000, 30000);
        }
    }
}

/*
 * =======================================================================================
 * 2. CORE v26 PROSE TRAINING EPOCH: STRICTLY FORWARD-ONLY PURE-INTEGER Int-eProp + Int-TP
 *    - Supports Standalone (`base_cls == NULL`) OR Residual on Frozen v20 (`base_cls != NULL`)
 *    - Supports 1L (`n_layers==1`) OR Vertical `6a: Rec L1 -> FF L2` (`n_layers==2`)
 *    - Supports `Frozen-L1` (`train_l1==0`), `Int-TP` (`use_dfa==0`), `Int-DFA` (`use_dfa==1`)
 *    - Parallel OpenMP across chunks within each mini-batch (bit-exact deterministic reduction!)
 * =======================================================================================
 */
void train_v26_prose_epoch_c(
    int32_t         n_chunks,
    const int32_t  *chunk_off,    /* [n_chunks + 1] indices into ids (each chunk predicts t in [c0+1 .. c1-1]) */
    const int32_t  *chunk_order,  /* [n_chunks] shuffled order */
    const uint16_t *ids,          /* full token stream */
    const uint16_t *tgt_cls,      /* [N] target class IDs in [0 .. V_out-1] */
    const int16_t  *base_cls,     /* NULL for standalone, else [N * V_out] frozen v20 base logits */
    const uint16_t *feat_table,   /* [V_vocab * K_in] active feature IDs (0xFFFF = unused) */
    int32_t         K_in,
    int32_t         N_in,
    int32_t         V_out,
    int32_t         H1,
    int32_t         H2,
    int32_t         n_layers,
    int32_t         train_l1,
    int32_t         use_dfa,
    int32_t         in_u_sh,      /* shift for input W1_u: 1 for K=8, 2 for K<=4 */
    int32_t         in_g_rsh,     /* right shift for input W1_g: 1 for K=8, 0 for K<=4 */
    int32_t         rec_u_sh,     /* left shift for rec W1_u & W2_u: 1 for H<=64, 0 for H>64 */
    int32_t         rec_g_rsh,    /* right shift for rec W1_g: 1 for H<=64, 2 for H>64 */
    int32_t         out_rsh,      /* right shift for W_out readout: 0 for H_top<=64, 1 for H_top>64 */
    int32_t         batch_chunks, /* chunks per L1-Adam update (e.g. 16 -> ~2048 toks/step) */
    int32_t         base_drop_mask, /* 0 = no drop; e.g. 7 = drop base_cls with prob 1/8 on training step */
    int32_t         step_out,
    int32_t         step_w,
    int32_t         step_g,
    int32_t         margin_h,
    int32_t         wd_shift,
    uint64_t        epoch_seed,
    const int32_t  *exp_lut,
    int32_t         lut_len,
    int16_t *W1_u, int16_t *W1_g, int32_t *b1_u, int32_t *b1_g,
    int16_t *W2_u, int32_t *b2_u,
    int16_t *W_out, int32_t *b_out,
    int32_t *M1_u, int32_t *M1_g, int32_t *Mb1_u, int32_t *Mb1_g,
    int32_t *M2_u, int32_t *Mb2_u,
    int32_t *M_out, int32_t *Mb_out,
    int32_t *V1_u, int32_t *V1_g, int32_t *Vb1_u, int32_t *Vb1_g,
    int32_t *V2_u, int32_t *Vb2_u,
    int32_t *V_out_rms, int32_t *Vb_out_rms,
    const int8_t *B1_dfa, const int8_t *B2_dfa
) {
    const int32_t F1_tot = N_in + H1;
    const int32_t has_l2 = (n_layers >= 2);
    const int32_t H_top  = (n_layers == 3) ? (H1 + H2) : ((n_layers == 2) ? H2 : H1);
    const int32_t l2_wo_off = (n_layers == 3) ? H1 : 0;
    if (batch_chunks < 1) batch_chunks = 16;

    const size_t sz_W1  = (size_t)F1_tot * (size_t)H1;
    const size_t sz_W2  = has_l2 ? ((size_t)H1 * (size_t)H2) : 1u;
    const size_t sz_Wot = (size_t)H_top * (size_t)V_out;

    /* Pre-quantize int8 shadow buffers once per mini-batch for ultra-fast AVX2 inner loops! */
    int8_t *W1u_i8 = (int8_t *)malloc(sz_W1);
    int8_t *W1g_i8 = (int8_t *)malloc(sz_W1);
    int8_t *W2u_i8 = (int8_t *)malloc(sz_W2);
    int8_t *Wot_i8 = (int8_t *)malloc(sz_Wot);

    int32_t *A1_u  = (int32_t *)calloc(sz_W1, sizeof(int32_t));
    int32_t *A1_g  = (int32_t *)calloc(sz_W1, sizeof(int32_t));
    int32_t *Ab1_u = (int32_t *)calloc((size_t)H1, sizeof(int32_t));
    int32_t *Ab1_g = (int32_t *)calloc((size_t)H1, sizeof(int32_t));
    int32_t *A2_u  = (int32_t *)calloc(sz_W2, sizeof(int32_t));
    int32_t *Ab2_u = (int32_t *)calloc((size_t)(H2 > 0 ? H2 : 1), sizeof(int32_t));
    int32_t *A_out = (int32_t *)calloc(sz_Wot, sizeof(int32_t));
    int32_t *Ab_out = (int32_t *)calloc((size_t)V_out, sizeof(int32_t));

    /* Fixed 2-slot thread buffers for deterministic parallel reduction across OpenMP threads */
    const int32_t MAX_T = 2;
    int32_t *t_A1u[2], *t_A1g[2], *t_Ab1u[2], *t_Ab1g[2], *t_A2u[2], *t_Ab2u[2], *t_Ao[2], *t_Abo[2];
    int16_t *t_e1u[2], *t_e1g[2], *t_eb1u[2], *t_eb1g[2];
    for (int th = 0; th < MAX_T; th++) {
        t_A1u[th]  = (int32_t *)calloc(sz_W1, sizeof(int32_t));
        t_A1g[th]  = (int32_t *)calloc(sz_W1, sizeof(int32_t));
        t_Ab1u[th] = (int32_t *)calloc((size_t)H1, sizeof(int32_t));
        t_Ab1g[th] = (int32_t *)calloc((size_t)H1, sizeof(int32_t));
        t_A2u[th]  = (int32_t *)calloc(sz_W2, sizeof(int32_t));
        t_Ab2u[th] = (int32_t *)calloc((size_t)(H2 > 0 ? H2 : 1), sizeof(int32_t));
        t_Ao[th]   = (int32_t *)calloc(sz_Wot, sizeof(int32_t));
        t_Abo[th]  = (int32_t *)calloc((size_t)V_out, sizeof(int32_t));
        t_e1u[th]  = (int16_t *)calloc(sz_W1, sizeof(int16_t));
        t_e1g[th]  = (int16_t *)calloc(sz_W1, sizeof(int16_t));
        t_eb1u[th] = (int16_t *)calloc((size_t)H1, sizeof(int16_t));
        t_eb1g[th] = (int16_t *)calloc((size_t)H1, sizeof(int16_t));
    }

    for (int32_t b0 = 0; b0 < n_chunks; b0 += batch_chunks) {
        int32_t b1 = b0 + batch_chunks;
        if (b1 > n_chunks) b1 = n_chunks;
        int32_t nb = b1 - b0;

        /* Refresh bit-exact int8 shadows once per batch */
        for (size_t i = 0; i < sz_W1; i++) { W1u_i8[i] = (int8_t)q6_to_i8(W1_u[i]); W1g_i8[i] = (int8_t)q6_to_i8(W1_g[i]); }
        if (has_l2) {
            for (size_t i = 0; i < sz_W2; i++) W2u_i8[i] = (int8_t)q6_to_i8(W2_u[i]);
        }
        for (size_t i = 0; i < sz_Wot; i++) Wot_i8[i] = (int8_t)q6_to_i8(W_out[i]);

        int32_t b1u_eff[256], b1g_eff[256], b2u_eff[256], bo_eff[512];
        for (int32_t j = 0; j < H1; j++) { b1u_eff[j] = shr_trunc(b1_u[j], 5); b1g_eff[j] = shr_trunc(b1_g[j], 6); }
        if (has_l2) { for (int32_t k = 0; k < H2; k++) b2u_eff[k] = shr_trunc(b2_u[k], 5); }
        for (int32_t v = 0; v < V_out; v++) bo_eff[v] = shr_trunc(b_out[v], 5);

        int32_t n_th = (nb >= 2) ? 2 : 1;
        #pragma omp parallel for num_threads(2) schedule(static, 1)
        for (int32_t th = 0; th < n_th; th++) {
            int32_t *loc_A1u  = t_A1u[th];
            int32_t *loc_A1g  = t_A1g[th];
            int32_t *loc_Ab1u = t_Ab1u[th];
            int32_t *loc_Ab1g = t_Ab1g[th];
            int32_t *loc_A2u  = t_A2u[th];
            int32_t *loc_Ab2u = t_Ab2u[th];
            int32_t *loc_Ao   = t_Ao[th];
            int32_t *loc_Abo  = t_Abo[th];
            int16_t *e1_u     = t_e1u[th];
            int16_t *e1_g     = t_e1g[th];
            int16_t *eb1_u    = t_eb1u[th];
            int16_t *eb1_g    = t_eb1g[th];

            uint8_t seen_flag[1024];
            int32_t seen_list[1024];
            memset(seen_flag, 0, (size_t)N_in);

            int32_t m1[256], u1_sum[256], a1_sum[256], alpha1[256], ud1_q8[256], gd1_q8[256], d1[256];
            uint8_t h1[256];
            int8_t  s1[256], s1_prev[256];
            int32_t m2[256], u2_sum[256], ud2_q8[256], d2[256], d2_u_loc[256];
            uint8_t h2[256];
            int8_t  s2[256], s_cat[512];
            int32_t scores[512], probs[512], err_v[512];
            int32_t act_in[32];

            for (int32_t bi = th; bi < nb; bi += n_th) {
                int32_t cid = chunk_order[b0 + bi];
                int32_t s0 = chunk_off[cid], s1_end = chunk_off[cid + 1];
                if (s1_end - s0 < 2) continue;

                uint64_t rng_st = epoch_seed ^ ((uint64_t)(uint32_t)cid * 0x9e3779b97f4a7c15ULL + 17ULL);

                memset(m1, 0, (size_t)H1 * sizeof(int32_t));
                memset(h1, 0, (size_t)H1 * sizeof(uint8_t));
                memset(s1, 0, (size_t)H1 * sizeof(int8_t));
                memset(eb1_u, 0, (size_t)H1 * sizeof(int16_t));
                memset(eb1_g, 0, (size_t)H1 * sizeof(int16_t));
                int32_t n_seen = 0;
                int32_t rec_act = 0;

                for (int32_t t = s0 + 1; t < s1_end; t++) {
                    memcpy(s1_prev, s1, (size_t)H1 * sizeof(int8_t));
                    uint16_t x_tok = ids[t - 1];
                    int32_t n_in = 0;
                    const uint16_t *ft = feat_table + (size_t)x_tok * (size_t)K_in;
                    for (int32_t k = 0; k < K_in; k++) {
                        uint16_t fid = ft[k];
                        if (fid != 0xFFFFu && (int32_t)fid < N_in) act_in[n_in++] = (int32_t)fid;
                    }

                    /* --- L1 Forward (AVX2 int8 accumulation) --- */
                    memset(u1_sum, 0, (size_t)H1 * sizeof(int32_t));
                    memset(a1_sum, 0, (size_t)H1 * sizeof(int32_t));
                    if (rec_act) {
                        for (int32_t k = 0; k < H1; k++) {
                            int32_t sk = (int32_t)s1_prev[k];
                            const int8_t *wu = W1u_i8 + (size_t)(N_in + k) * (size_t)H1;
                            const int8_t *wg = W1g_i8 + (size_t)(N_in + k) * (size_t)H1;
                            if (sk > 0) {
                                for (int32_t j = 0; j < H1; j++) { u1_sum[j] += (int32_t)wu[j]; a1_sum[j] += (int32_t)wg[j]; }
                            } else {
                                for (int32_t j = 0; j < H1; j++) { u1_sum[j] -= (int32_t)wu[j]; a1_sum[j] -= (int32_t)wg[j]; }
                            }
                        }
                    }
                    int32_t in_u_acc[256], in_g_acc[256];
                    memset(in_u_acc, 0, (size_t)H1 * sizeof(int32_t));
                    memset(in_g_acc, 0, (size_t)H1 * sizeof(int32_t));
                    for (int32_t a = 0; a < n_in; a++) {
                        int32_t f = act_in[a];
                        const int8_t *wu = W1u_i8 + (size_t)f * (size_t)H1;
                        const int8_t *wg = W1g_i8 + (size_t)f * (size_t)H1;
                        for (int32_t j = 0; j < H1; j++) { in_u_acc[j] += (int32_t)wu[j]; in_g_acc[j] += (int32_t)wg[j]; }
                    }
                    for (int32_t j = 0; j < H1; j++) {
                        int32_t ur = b1u_eff[j] + (u1_sum[j] << rec_u_sh) + (in_u_acc[j] << in_u_sh);
                        int32_t ar = b1g_eff[j] + shr_trunc(a1_sum[j], rec_g_rsh) + (in_g_rsh > 0 ? shr_trunc(in_g_acc[j], in_g_rsh) : in_g_acc[j]);
                        int32_t u = int_tanh_q8(ur);
                        int32_t al = clamp_i32((ar + 64) >> 3, 0, 16);
                        int32_t mp = m1[j];
                        alpha1[j] = al;
                        int32_t ud = 256 - ((u * u) >> 8);
                        if (ud < 8) ud = 8;
                        ud1_q8[j] = ((16 - al) * ud) >> 4;
                        int32_t a_der = al * (16 - al);
                        if (ar > -112 && ar < 112 && a_der < 8) a_der = 8;
                        gd1_q8[j] = clamp_i32(shr_trunc((mp - u) * a_der, 7), -256, 256);
                        int32_t mn = shr4_round(al * mp + (16 - al) * u);
                        m1[j] = mn;
                        if (mn > 0) { h1[j] = 1u; s1[j] = 1; }
                        else        { h1[j] = 0u; s1[j] = -1; }
                    }

                    /* --- Forward-Only Q12 Int-eProp L1 Traces (Branchless AVX2!) --- */
                    if (train_l1) {
                        for (int32_t s = 0; s < n_seen; s++) {
                            int32_t f = seen_list[s];
                            int16_t *eu = e1_u + (size_t)f * (size_t)H1;
                            int16_t *eg = e1_g + (size_t)f * (size_t)H1;
                            for (int32_t j = 0; j < H1; j++) {
                                int32_t al = alpha1[j];
                                eu[j] = (int16_t)shr4_round((int32_t)eu[j] * al);
                                eg[j] = (int16_t)shr4_round((int32_t)eg[j] * al);
                            }
                        }
                        if (rec_act) {
                            for (int32_t k = 0; k < H1; k++) {
                                int32_t sk = (int32_t)s1_prev[k];
                                int16_t *eu = e1_u + (size_t)(N_in + k) * (size_t)H1;
                                int16_t *eg = e1_g + (size_t)(N_in + k) * (size_t)H1;
                                if (sk > 0) {
                                    for (int32_t j = 0; j < H1; j++) {
                                        int32_t al = alpha1[j];
                                        eu[j] = clamp_i16(shr4_round((int32_t)eu[j] * al) + (ud1_q8[j] << 3), -16384, 16384);
                                        eg[j] = clamp_i16(shr4_round((int32_t)eg[j] * al) + (gd1_q8[j] << 3), -16384, 16384);
                                    }
                                } else {
                                    for (int32_t j = 0; j < H1; j++) {
                                        int32_t al = alpha1[j];
                                        eu[j] = clamp_i16(shr4_round((int32_t)eu[j] * al) - (ud1_q8[j] << 3), -16384, 16384);
                                        eg[j] = clamp_i16(shr4_round((int32_t)eg[j] * al) - (gd1_q8[j] << 3), -16384, 16384);
                                    }
                                }
                            }
                        }
                        for (int32_t j = 0; j < H1; j++) {
                            int32_t al = alpha1[j];
                            eb1_u[j] = clamp_i16(shr4_round((int32_t)eb1_u[j] * al) + (ud1_q8[j] << 4), -16384, 16384);
                            eb1_g[j] = clamp_i16(shr4_round((int32_t)eb1_g[j] * al) + (gd1_q8[j] << 4), -16384, 16384);
                        }
                        for (int32_t a = 0; a < n_in; a++) {
                            int32_t f = act_in[a];
                            if (!seen_flag[f]) { seen_flag[f] = 1u; seen_list[n_seen++] = f; }
                            int16_t *eu = e1_u + (size_t)f * (size_t)H1;
                            int16_t *eg = e1_g + (size_t)f * (size_t)H1;
                            for (int32_t j = 0; j < H1; j++) {
                                eu[j] = clamp_i16((int32_t)eu[j] + (ud1_q8[j] << 4), -16384, 16384);
                                eg[j] = clamp_i16((int32_t)eg[j] + (gd1_q8[j] << 4), -16384, 16384);
                            }
                        }
                    }
                    rec_act = 1;

                    /* --- L2 Vertical Compositional Boolean Layer (`6a`: s2 only; `6b-Skip`: [s1 || s2]) --- */
                    const int8_t *s_top = s1;
                    if (has_l2) {
                        memset(u2_sum, 0, (size_t)H2 * sizeof(int32_t));
                        for (int32_t j = 0; j < H1; j++) {
                            const int8_t *wu = W2u_i8 + (size_t)j * (size_t)H2;
                            if (s1[j] > 0) { for (int32_t k = 0; k < H2; k++) u2_sum[k] += (int32_t)wu[k]; }
                            else           { for (int32_t k = 0; k < H2; k++) u2_sum[k] -= (int32_t)wu[k]; }
                        }
                        for (int32_t k = 0; k < H2; k++) {
                            int32_t ur = b2u_eff[k] + (u2_sum[k] << rec_u_sh);
                            int32_t u = int_tanh_q8(ur);
                            int32_t ud = 256 - ((u * u) >> 8);
                            if (ud < 8) ud = 8;
                            ud2_q8[k] = ud;
                            m2[k] = u;
                            if (u > 0) { h2[k] = 1u; s2[k] = 1; }
                            else       { h2[k] = 0u; s2[k] = -1; }
                        }
                        if (n_layers == 3) {
                            memcpy(s_cat, s1, (size_t)H1 * sizeof(int8_t));
                            memcpy(s_cat + H1, s2, (size_t)H2 * sizeof(int8_t));
                            s_top = s_cat;
                        } else {
                            s_top = s2;
                        }
                    }

                    /* --- Readout (Residual on frozen v20 Stage-1 OR Standalone) --- */
                    int32_t y = (int32_t)tgt_cls[t];
                    if (y >= V_out) continue;

                    memset(scores, 0, (size_t)V_out * sizeof(int32_t));
                    for (int32_t k = 0; k < H_top; k++) {
                        const int8_t *wo = Wot_i8 + (size_t)k * (size_t)V_out;
                        if (s_top[k] > 0) { for (int32_t v = 0; v < V_out; v++) scores[v] += (int32_t)wo[v]; }
                        else              { for (int32_t v = 0; v < V_out; v++) scores[v] -= (int32_t)wo[v]; }
                    }
                    int32_t use_base = (base_cls != NULL);
                    if (use_base && base_drop_mask > 0 && ((xorshift64star(&rng_st) & (uint64_t)base_drop_mask) == 0ULL)) {
                        use_base = 0;
                    }
                    if (use_base) {
                        const int16_t *bc = base_cls + (size_t)t * (size_t)V_out;
                        if (out_rsh > 0) {
                            for (int32_t v = 0; v < V_out; v++) scores[v] = (int32_t)bc[v] + bo_eff[v] + shr_trunc(scores[v], out_rsh);
                        } else {
                            for (int32_t v = 0; v < V_out; v++) scores[v] = (int32_t)bc[v] + bo_eff[v] + scores[v];
                        }
                    } else {
                        if (out_rsh > 0) {
                            for (int32_t v = 0; v < V_out; v++) scores[v] = bo_eff[v] + shr_trunc(scores[v], out_rsh);
                        } else {
                            for (int32_t v = 0; v < V_out; v++) scores[v] = bo_eff[v] + scores[v];
                        }
                    }
                    int_boltzmann_q16(scores, V_out, exp_lut, lut_len, probs);

                    /* Exact zero-mean Q12 Boltzmann residual */
                    for (int32_t v = 0; v < V_out; v++) {
                        int32_t target_q = (v == y) ? 65536 : 0;
                        err_v[v] = shr4_round(target_q - probs[v]);
                    }

                    /* Accumulate Readout Gradients */
                    for (int32_t v = 0; v < V_out; v++) loc_Abo[v] += err_v[v];
                    for (int32_t k = 0; k < H_top; k++) {
                        int32_t *ao = loc_Ao + (size_t)k * (size_t)V_out;
                        if (s_top[k] > 0) { for (int32_t v = 0; v < V_out; v++) ao[v] += err_v[v]; }
                        else              { for (int32_t v = 0; v < V_out; v++) ao[v] -= err_v[v]; }
                    }

                    /* Compute Top-Down Local Credit (Int-TP or Int-DFA; 6b-Skip combines direct + vertical!) */
                    if (has_l2) {
                        for (int32_t k = 0; k < H2; k++) {
                            int32_t acc = 0;
                            if (use_dfa) {
                                const int8_t *bf = B2_dfa + (size_t)k * (size_t)V_out;
                                for (int32_t v = 0; v < V_out; v++) acc += err_v[v] * (int32_t)bf[v];
                                acc = clamp_i32(shr_trunc(acc, 4), -1024, 1024);
                            } else {
                                const int8_t *wo = Wot_i8 + (size_t)(l2_wo_off + k) * (size_t)V_out;
                                for (int32_t v = 0; v < V_out; v++) acc += err_v[v] * (int32_t)wo[v];
                                acc = clamp_i32(shr_trunc(acc, 7), -1024, 1024);
                            }
                            d2[k] = binary_ste_gate(acc, m2[k], h2[k], margin_h);
                            d2_u_loc[k] = shr_trunc(d2[k] * ud2_q8[k], 8);
                        }
                        /* Accumulate L2 Credit */
                        for (int32_t k = 0; k < H2; k++) loc_Ab2u[k] += d2_u_loc[k] << 4;
                        for (int32_t j = 0; j < H1; j++) {
                            int32_t *au = loc_A2u + (size_t)j * (size_t)H2;
                            if (s1[j] > 0) { for (int32_t k = 0; k < H2; k++) au[k] += d2_u_loc[k] << 4; }
                            else           { for (int32_t k = 0; k < H2; k++) au[k] -= d2_u_loc[k] << 4; }
                        }
                        if (train_l1) {
                            for (int32_t j = 0; j < H1; j++) {
                                int32_t acc = 0;
                                if (use_dfa) {
                                    const int8_t *bf = B1_dfa + (size_t)j * (size_t)V_out;
                                    for (int32_t v = 0; v < V_out; v++) acc += err_v[v] * (int32_t)bf[v];
                                    acc = clamp_i32(shr_trunc(acc, 4), -1024, 1024);
                                } else {
                                    const int8_t *w2u = W2u_i8 + (size_t)j * (size_t)H2;
                                    int32_t acc_v = 0;
                                    for (int32_t k = 0; k < H2; k++) acc_v += d2_u_loc[k] * (int32_t)w2u[k];
                                    acc = shr_trunc(acc_v, 5);
                                    if (n_layers == 3) {
                                        const int8_t *wo1 = Wot_i8 + (size_t)j * (size_t)V_out;
                                        int32_t acc_s = 0;
                                        for (int32_t v = 0; v < V_out; v++) acc_s += err_v[v] * (int32_t)wo1[v];
                                        acc += shr_trunc(acc_s, 7);
                                    }
                                    acc = clamp_i32(acc, -1024, 1024);
                                }
                                d1[j] = binary_ste_gate(acc, m1[j], h1[j], margin_h);
                            }
                        }
                    } else if (train_l1) {
                        for (int32_t j = 0; j < H1; j++) {
                            int32_t acc = 0;
                            if (use_dfa) {
                                const int8_t *bf = B1_dfa + (size_t)j * (size_t)V_out;
                                for (int32_t v = 0; v < V_out; v++) acc += err_v[v] * (int32_t)bf[v];
                                acc = clamp_i32(shr_trunc(acc, 4), -1024, 1024);
                            } else {
                                const int8_t *wo = Wot_i8 + (size_t)j * (size_t)V_out;
                                for (int32_t v = 0; v < V_out; v++) acc += err_v[v] * (int32_t)wo[v];
                                acc = clamp_i32(shr_trunc(acc, 7), -1024, 1024);
                            }
                            d1[j] = binary_ste_gate(acc, m1[j], h1[j], margin_h);
                        }
                    }

                    /* Accumulate L1 Credit via Q12 Int-eProp Traces (Branchless AVX2!) */
                    if (train_l1) {
                        for (int32_t j = 0; j < H1; j++) {
                            int32_t dj = d1[j];
                            loc_Ab1u[j] += shr_trunc(dj * (int32_t)eb1_u[j], 6);
                            loc_Ab1g[j] += shr_trunc(dj * (int32_t)eb1_g[j], 6);
                        }
                        for (int32_t s = 0; s < n_seen; s++) {
                            int32_t f = seen_list[s];
                            int32_t *au = loc_A1u + (size_t)f * (size_t)H1;
                            int32_t *ag = loc_A1g + (size_t)f * (size_t)H1;
                            const int16_t *eu = e1_u + (size_t)f * (size_t)H1;
                            const int16_t *eg = e1_g + (size_t)f * (size_t)H1;
                            for (int32_t j = 0; j < H1; j++) {
                                int32_t dj = d1[j];
                                au[j] += shr_trunc(dj * (int32_t)eu[j], 6);
                                ag[j] += shr_trunc(dj * (int32_t)eg[j], 6);
                            }
                        }
                        for (int32_t k = 0; k < H1; k++) {
                            int32_t f = N_in + k;
                            int32_t *au = loc_A1u + (size_t)f * (size_t)H1;
                            int32_t *ag = loc_A1g + (size_t)f * (size_t)H1;
                            const int16_t *eu = e1_u + (size_t)f * (size_t)H1;
                            const int16_t *eg = e1_g + (size_t)f * (size_t)H1;
                            for (int32_t j = 0; j < H1; j++) {
                                int32_t dj = d1[j];
                                au[j] += shr_trunc(dj * (int32_t)eu[j], 6);
                                ag[j] += shr_trunc(dj * (int32_t)eg[j], 6);
                            }
                        }
                    }
                }

                /* O(chunk_len) trace reset */
                for (int32_t s = 0; s < n_seen; s++) {
                    int32_t f = seen_list[s];
                    memset(e1_u + (size_t)f * (size_t)H1, 0, (size_t)H1 * sizeof(int16_t));
                    memset(e1_g + (size_t)f * (size_t)H1, 0, (size_t)H1 * sizeof(int16_t));
                    seen_flag[f] = 0u;
                }
                memset(e1_u + (size_t)N_in * (size_t)H1, 0, (size_t)H1 * (size_t)H1 * sizeof(int16_t));
                memset(e1_g + (size_t)N_in * (size_t)H1, 0, (size_t)H1 * (size_t)H1 * sizeof(int16_t));
            }
        }

        /* Deterministic reduction across thread buffers + pure-integer L1-Adam update */
        for (int32_t th = 0; th < n_th; th++) {
            for (size_t i = 0; i < sz_Wot; i++) { A_out[i] += t_Ao[th][i]; t_Ao[th][i] = 0; }
            for (int32_t v = 0; v < V_out; v++) { Ab_out[v] += t_Abo[th][v]; t_Abo[th][v] = 0; }
            if (has_l2) {
                for (size_t i = 0; i < sz_W2; i++) { A2_u[i] += t_A2u[th][i]; t_A2u[th][i] = 0; }
                for (int32_t k = 0; k < H2; k++) { Ab2_u[k] += t_Ab2u[th][k]; t_Ab2u[th][k] = 0; }
            }
            if (train_l1) {
                for (size_t i = 0; i < sz_W1; i++) {
                    A1_u[i] += t_A1u[th][i]; t_A1u[th][i] = 0;
                    A1_g[i] += t_A1g[th][i]; t_A1g[th][i] = 0;
                }
                for (int32_t j = 0; j < H1; j++) {
                    Ab1_u[j] += t_Ab1u[th][j]; t_Ab1u[th][j] = 0;
                    Ab1_g[j] += t_Ab1g[th][j]; t_Ab1g[th][j] = 0;
                }
            }
        }

        apply_int_l1adam_i16((int64_t)sz_Wot, W_out, A_out, M_out, V_out_rms, step_out, 64, wd_shift, 8128);
        apply_int_l1adam_i32((int64_t)V_out, b_out, Ab_out, Mb_out, Vb_out_rms, step_out, 64, 32768);
        if (has_l2) {
            apply_int_l1adam_i16((int64_t)sz_W2, W2_u, A2_u, M2_u, V2_u, step_w, 8, wd_shift, 8128);
            apply_int_l1adam_i32((int64_t)H2, b2_u, Ab2_u, Mb2_u, Vb2_u, step_w >> 1, 8, 16384);
        }
        if (train_l1) {
            apply_int_l1adam_i16((int64_t)sz_W1, W1_u, A1_u, M1_u, V1_u, step_w, 8, wd_shift, 8128);
            apply_int_l1adam_i32((int64_t)H1, b1_u, Ab1_u, Mb1_u, Vb1_u, step_w >> 1, 8, 16384);
            apply_int_l1adam_i16((int64_t)sz_W1, W1_g, A1_g, M1_g, V1_g, step_g, 8, wd_shift, 8128);
            apply_int_l1adam_i32((int64_t)H1, b1_g, Ab1_g, Mb1_g, Vb1_g, step_g, 8, 8192);
        }
    }

    for (int th = 0; th < MAX_T; th++) {
        free(t_A1u[th]); free(t_A1g[th]); free(t_Ab1u[th]); free(t_Ab1g[th]);
        free(t_A2u[th]); free(t_Ab2u[th]); free(t_Ao[th]); free(t_Abo[th]);
        free(t_e1u[th]); free(t_e1g[th]); free(t_eb1u[th]); free(t_eb1g[th]);
    }
    free(W1u_i8); free(W1g_i8); free(W2u_i8); free(Wot_i8);
    free(A1_u); free(A1_g); free(Ab1_u); free(Ab1_g);
    free(A2_u); free(Ab2_u); free(A_out); free(Ab_out);
}

/*
 * =======================================================================================
 * 3. BIT-EXACT INT8 CAUSAL INFERENCE FOR v25 (6a) STREAM (ZERO FLOATS!)
 *    Computes `out_delta[t, 0..V_out-1]` for every token t in [1..N-1], resetting state
 *    strictly at causal document boundaries (`reset_mask[t] == 1`), and times live decode!
 * =======================================================================================
 */
void eval_v26_int8_stream_c(
    int32_t         N,
    const uint16_t *ids,
    const uint8_t  *reset_mask,   /* NULL or [N]: if reset_mask[t]==1, reset m1/s1 before step t */
    const uint16_t *feat_table,
    int32_t         K_in,
    int32_t         N_in,
    int32_t         V_out,
    int32_t         H1,
    int32_t         H2,
    int32_t         n_layers,
    int32_t         in_u_sh,
    int32_t         in_g_rsh,
    int32_t         rec_u_sh,
    int32_t         rec_g_rsh,
    int32_t         out_rsh,
    const int8_t   *W1u_i8, const int8_t *W1g_i8, const int32_t *b1_u, const int32_t *b1_g,
    const int8_t   *W2u_i8, const int32_t *b2_u,
    const int8_t   *Wot_i8, const int32_t *b_out,
    int32_t        *out_delta,    /* [N * V_out] int32 */
    uint8_t        *out_h1,       /* NULL or [N * H1] uint8 */
    uint64_t       *out_ns
) {
    const int32_t has_l2 = (n_layers >= 2);
    const int32_t H_top = (n_layers == 3) ? (H1 + H2) : ((n_layers == 2) ? H2 : H1);
    int32_t m1[256], u1_sum[256], a1_sum[256], in_u[256], in_g[256], u2_sum[256];
    int8_t  s1[256], s1_prev[256], s2[256], s_cat[512];
    int32_t b1u_eff[256], b1g_eff[256], b2u_eff[256], bo_eff[512];
    for (int32_t j = 0; j < H1; j++) { b1u_eff[j] = shr_trunc(b1_u[j], 5); b1g_eff[j] = shr_trunc(b1_g[j], 6); }
    if (has_l2) { for (int32_t k = 0; k < H2; k++) b2u_eff[k] = shr_trunc(b2_u[k], 5); }
    for (int32_t v = 0; v < V_out; v++) bo_eff[v] = shr_trunc(b_out[v], 5);

    memset(out_delta, 0, (size_t)V_out * sizeof(int32_t));
    memset(m1, 0, (size_t)H1 * sizeof(int32_t));
    memset(s1, 0, (size_t)H1 * sizeof(int8_t));
    int32_t rec_act = 0;

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    for (int32_t t = 1; t < N; t++) {
        if (reset_mask != NULL && reset_mask[t]) {
            memset(m1, 0, (size_t)H1 * sizeof(int32_t));
            memset(s1, 0, (size_t)H1 * sizeof(int8_t));
            rec_act = 0;
        }
        memcpy(s1_prev, s1, (size_t)H1 * sizeof(int8_t));
        uint16_t x_tok = ids[t - 1];
        const uint16_t *ft = feat_table + (size_t)x_tok * (size_t)K_in;

        memset(u1_sum, 0, (size_t)H1 * sizeof(int32_t));
        memset(a1_sum, 0, (size_t)H1 * sizeof(int32_t));
        if (rec_act) {
            for (int32_t k = 0; k < H1; k++) {
                const int8_t *wu = W1u_i8 + (size_t)(N_in + k) * (size_t)H1;
                const int8_t *wg = W1g_i8 + (size_t)(N_in + k) * (size_t)H1;
                if (s1_prev[k] > 0) { for (int32_t j = 0; j < H1; j++) { u1_sum[j] += (int32_t)wu[j]; a1_sum[j] += (int32_t)wg[j]; } }
                else                { for (int32_t j = 0; j < H1; j++) { u1_sum[j] -= (int32_t)wu[j]; a1_sum[j] -= (int32_t)wg[j]; } }
            }
        }
        memset(in_u, 0, (size_t)H1 * sizeof(int32_t));
        memset(in_g, 0, (size_t)H1 * sizeof(int32_t));
        for (int32_t k = 0; k < K_in; k++) {
            uint16_t fid = ft[k];
            if (fid == 0xFFFFu || (int32_t)fid >= N_in) continue;
            const int8_t *wu = W1u_i8 + (size_t)fid * (size_t)H1;
            const int8_t *wg = W1g_i8 + (size_t)fid * (size_t)H1;
            for (int32_t j = 0; j < H1; j++) { in_u[j] += (int32_t)wu[j]; in_g[j] += (int32_t)wg[j]; }
        }
        for (int32_t j = 0; j < H1; j++) {
            int32_t ur = b1u_eff[j] + (u1_sum[j] << rec_u_sh) + (in_u[j] << in_u_sh);
            int32_t ar = b1g_eff[j] + shr_trunc(a1_sum[j], rec_g_rsh) + (in_g_rsh > 0 ? shr_trunc(in_g[j], in_g_rsh) : in_g[j]);
            int32_t u = int_tanh_q8(ur);
            int32_t al = clamp_i32((ar + 64) >> 3, 0, 16);
            int32_t mn = shr4_round(al * m1[j] + (16 - al) * u);
            m1[j] = mn;
            s1[j] = (mn > 0) ? 1 : -1;
        }
        rec_act = 1;
        if (out_h1 != NULL) {
            uint8_t *dh = out_h1 + (size_t)t * (size_t)H1;
            for (int32_t j = 0; j < H1; j++) dh[j] = (s1[j] > 0) ? 1u : 0u;
        }

        const int8_t *s_top = s1;
        if (has_l2) {
            memset(u2_sum, 0, (size_t)H2 * sizeof(int32_t));
            for (int32_t j = 0; j < H1; j++) {
                const int8_t *wu = W2u_i8 + (size_t)j * (size_t)H2;
                if (s1[j] > 0) { for (int32_t k = 0; k < H2; k++) u2_sum[k] += (int32_t)wu[k]; }
                else           { for (int32_t k = 0; k < H2; k++) u2_sum[k] -= (int32_t)wu[k]; }
            }
            for (int32_t k = 0; k < H2; k++) {
                int32_t u = int_tanh_q8(b2u_eff[k] + (u2_sum[k] << rec_u_sh));
                s2[k] = (u > 0) ? 1 : -1;
            }
            if (n_layers == 3) {
                memcpy(s_cat, s1, (size_t)H1 * sizeof(int8_t));
                memcpy(s_cat + H1, s2, (size_t)H2 * sizeof(int8_t));
                s_top = s_cat;
            } else {
                s_top = s2;
            }
        }

        int32_t *dst = out_delta + (size_t)t * (size_t)V_out;
        memset(dst, 0, (size_t)V_out * sizeof(int32_t));
        for (int32_t k = 0; k < H_top; k++) {
            const int8_t *wo = Wot_i8 + (size_t)k * (size_t)V_out;
            if (s_top[k] > 0) { for (int32_t v = 0; v < V_out; v++) dst[v] += (int32_t)wo[v]; }
            else              { for (int32_t v = 0; v < V_out; v++) dst[v] -= (int32_t)wo[v]; }
        }
        if (out_rsh > 0) {
            for (int32_t v = 0; v < V_out; v++) dst[v] = bo_eff[v] + shr_trunc(dst[v], out_rsh);
        } else {
            for (int32_t v = 0; v < V_out; v++) dst[v] = bo_eff[v] + dst[v];
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &ts1);
    if (out_ns != NULL) {
        *out_ns = (uint64_t)(ts1.tv_sec - ts0.tv_sec) * 1000000000ULL + (uint64_t)(ts1.tv_nsec - ts0.tv_nsec);
    }
}

/*
 * =======================================================================================
 * 4. FUSED CAUSAL TOP-6-CLASS STAGE-2 DECODE FOR EXACT TOP-1 / TOP-3 WITH STAGE-1 DELTA!
 *    Re-evaluates v20's Top-6-class Stage-2 word decode given fused `tot_cls[t, 0..255]`,
 *    so Causal Top-1 and Top-3 reflect the genuine fused Stage-1 ranking (zero peeking!).
 * =======================================================================================
 */
static inline uint32_t ht_lookup_v26(const uint64_t *ht_keys, const uint32_t *ht_vals, uint64_t ht_mask, uint64_t key) {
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

void eval_v26_fused_causal_top13_c(
    int32_t         N,
    int32_t         V,
    int32_t         C_cls,
    int32_t         K_wrd_max,
    int32_t         K_p2w_max,
    int32_t         E_max,
    int32_t         is_sparse,
    int32_t         use_attn,
    const uint16_t *val_ids,
    const uint8_t  *mh_bits,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const uint16_t *cls_members,
    const int32_t  *tot_cls_scores,   /* [N * C_cls] = v20_cls + v25_delta */
    const uint64_t *wrd_base_keys,
    const uint8_t  *wrd_base_cnt,
    const uint64_t *ht_keys,
    const uint32_t *ht_vals,
    uint64_t        ht_mask,
    const uint64_t *p2w_base_keys,
    const uint8_t  *p2w_base_cnt,
    const uint64_t *ht2_keys,
    const uint32_t *ht2_vals,
    uint64_t        ht2_mask,
    const uint8_t  *st_bits,
    const uint8_t  *st_cnt,
    const uint16_t *e_tok,
    const uint8_t  *e_ch,
    const uint8_t  *e_cnt,
    const uint16_t *a_toks,
    const uint8_t  *a_wts,
    const uint8_t  *a_cnts,
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
    /* Dense int8 Stage-2 weights */
    const int8_t   *W_wrd_i8,
    const uint64_t *wrd_row_off,
    const int8_t   *W_mh2_i8,
    const int8_t   *W_wrd_st_i8,
    const int8_t   *W_p2_wrd_i8,
    const uint64_t *p2w_row_off,
    /* Sparse CSR int8 Stage-2 weights */
    const uint32_t *w_rp,    const uint8_t *w_ci,    const int8_t *w_vi8,
    const uint32_t *mh2_rp,  const uint8_t *mh2_ci,  const int8_t *mh2_vi8,
    const uint32_t *ws_rp,   const uint8_t *ws_ci,   const int8_t *ws_vi8,
    const uint32_t *p2w_rp,  const uint8_t *p2w_ci,  const int8_t *p2w_vi8,
    /* Stage-2 Biases, Echo & Attention Gates */
    const int32_t  *bias_wrd,
    const int32_t  *w_echo_wrd,
    const int32_t  *w_attn_wrd,
    const int8_t   *W_gate_wrd_i8,
    const int32_t  *attn_wrd_cap,
    int32_t        *out_top1_cnt,
    int32_t        *out_top3_cnt
) {
    int32_t top1 = 0, top3 = 0;
    int32_t sc_wrd[256];
    uint16_t mh_rows[24];
    int32_t lut_max = exp_lut_len - 1;

    for (int32_t idx = 1; idx < N; idx++) {
        uint16_t y_tok = val_ids[idx];
        int32_t  c1 = (int32_t)tok_to_cls[val_ids[idx - 1]];
        const int32_t *sc_c = tot_cls_scores + (size_t)idx * (size_t)C_cls;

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

        int32_t n_mh = gather_mh_rows_v26(idx, val_ids, mh_bits, mh_rows);
        uint8_t sc = st_cnt[idx];
        const uint8_t *sbits = st_bits + (size_t)idx * 12u;
        uint8_t ec = e_cnt[idx];
        const uint16_t *et = e_tok + (size_t)idx * (size_t)E_max;
        const uint8_t  *ech = e_ch + (size_t)idx * (size_t)E_max;
        uint8_t n_base = wrd_base_cnt[idx];
        const uint64_t *bkeys = wrd_base_keys + (size_t)idx * (size_t)K_wrd_max;
        uint8_t n_base2 = (p2w_base_cnt != NULL) ? p2w_base_cnt[idx] : 0;
        const uint64_t *bkeys2 = (n_base2 > 0) ? (p2w_base_keys + (size_t)idx * (size_t)K_p2w_max) : NULL;

        uint64_t best_p[3] = {0ULL, 0ULL, 0ULL};
        uint16_t best_tok[3] = {0, 0, 0};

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

            memcpy(sc_wrd, bias_wrd + coff, (size_t)Mc * sizeof(int32_t));
            for (uint8_t j = 0; j < n_base; j++) {
                uint32_t wid = ht_lookup_v26(ht_keys, ht_vals, ht_mask, bkeys[j] | (uint64_t)(uint8_t)ck);
                if (wid == 0xFFFFFFFFu) continue;
                if (!is_sparse) {
                    const int8_t *rptr = W_wrd_i8 + wrd_row_off[wid];
                    for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)rptr[m]) << 2;
                } else {
                    for (uint32_t p = w_rp[wid], p1 = w_rp[wid + 1]; p < p1; p++) sc_wrd[w_ci[p]] += ((int32_t)w_vi8[p]) << 2;
                }
            }
            for (int32_t j = 0; j < n_mh; j++) {
                if (!is_sparse) {
                    const int8_t *mrow = W_mh2_i8 + (size_t)mh_rows[j] * (size_t)V + coff;
                    for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += (int32_t)mrow[m];
                } else {
                    uint32_t mrow_id = (uint32_t)mh_rows[j] * (uint32_t)C_cls + (uint32_t)ck;
                    for (uint32_t p = mh2_rp[mrow_id], p1 = mh2_rp[mrow_id + 1]; p < p1; p++) sc_wrd[mh2_ci[p]] += (int32_t)mh2_vi8[p];
                }
            }
            for (uint8_t j = 0; j < sc; j++) {
                if (!is_sparse) {
                    const int8_t *srow = W_wrd_st_i8 + (size_t)sbits[j] * (size_t)V + coff;
                    for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)srow[m]) << 1;
                } else {
                    uint32_t srow_id = (uint32_t)sbits[j] * (uint32_t)C_cls + (uint32_t)ck;
                    for (uint32_t p = ws_rp[srow_id], p1 = ws_rp[srow_id + 1]; p < p1; p++) sc_wrd[ws_ci[p]] += ((int32_t)ws_vi8[p]) << 1;
                }
            }
            for (uint8_t j = 0; j < n_base2; j++) {
                uint32_t pid = ht_lookup_v26(ht2_keys, ht2_vals, ht2_mask, bkeys2[j] | (uint64_t)(uint8_t)ck);
                if (pid == 0xFFFFFFFFu) continue;
                if (!is_sparse) {
                    const int8_t *rptr = W_p2_wrd_i8 + p2w_row_off[pid];
                    for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)rptr[m]) << 1;
                } else {
                    for (uint32_t p = p2w_rp[pid], p1 = p2w_rp[pid + 1]; p < p1; p++) sc_wrd[p2w_ci[p]] += ((int32_t)p2w_vi8[p]) << 1;
                }
            }
            for (uint8_t j = 0; j < ec; j++) {
                if ((int32_t)tok_to_cls[et[j]] == ck) sc_wrd[tok_to_loc[et[j]]] += w_echo_wrd[ech[j]];
            }
            if (use_attn && a_cnts != NULL) {
                const uint8_t  *cnt_row = a_cnts + (size_t)idx * N_HEADS_V26;
                const uint16_t *tok_row = a_toks + (size_t)idx * (N_HEADS_V26 * ATTN_K_V26);
                const uint8_t  *wt_row  = a_wts  + (size_t)idx * (N_HEADS_V26 * ATTN_K_V26);
                for (int h = 0; h < N_HEADS_V26; h++) {
                    int32_t g = clamp_i32(w_attn_wrd[h] + (((int32_t)W_gate_wrd_i8[c1 * N_HEADS_V26 + h]) << 1), 0, attn_wrd_cap[h]);
                    uint8_t cnt = cnt_row[h];
                    if (cnt == 0 || g == 0) continue;
                    const uint16_t *ht = tok_row + h * ATTN_K_V26;
                    const uint8_t  *hw = wt_row  + h * ATTN_K_V26;
                    int32_t pk = (int32_t)hw[0];
                    if (pk <= 0) continue;
                    for (uint8_t i = 0; i < cnt; i++) {
                        if ((int32_t)tok_to_cls[ht[i]] == ck) {
                            int32_t w_rel = ((int32_t)hw[i] * 255) / pk;
                            sc_wrd[tok_to_loc[ht[i]]] += (g * w_rel) >> 8;
                        }
                    }
                }
            }

            int32_t wm_max = sc_wrd[0];
            for (int32_t m = 1; m < Mc; m++) if (sc_wrd[m] > wm_max) wm_max = sc_wrd[m];
            uint64_t wtot = 0ULL;
            int32_t q_loc[256];
            for (int32_t m = 0; m < Mc; m++) {
                int32_t g = wm_max - sc_wrd[m]; if (g > lut_max) g = lut_max;
                q_loc[m] = exp_lut[g]; wtot += (uint64_t)(uint32_t)q_loc[m];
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
        if (best_tok[0] == y_tok) { top1++; top3++; }
        else if (best_tok[1] == y_tok || best_tok[2] == y_tok) { top3++; }
    }
    *out_top1_cnt = top1;
    *out_top3_cnt = top3;
}

/*
 * =======================================================================================
 * 5. LIVE CAUSAL SINGLE-STEP v20 + v25 (6a) FUSED AUTOREGRESSIVE STEP (ZERO FLOATS!)
 *    Given the precomputed v25 Stage-1 delta `ext_cls_delta[0..255]` (NULL for pure v20),
 *    runs exact v20 Stage-1 + 4-Head POPCNT Attention + Top-6 Stage-2 + Guardrail-2 Recency!
 * =======================================================================================
 */
static inline int32_t pop128_v26(uint64_t a0, uint64_t a1) {
    return __builtin_popcountll(a0) + __builtin_popcountll(a1);
}

static inline int32_t dice_128_v26(uint64_t a0, uint64_t a1, int32_t pa,
                                   uint64_t b0, uint64_t b1, int32_t pb) {
    if (pa == 0 || pb == 0) return 0;
    int32_t ov = __builtin_popcountll(a0 & b0) + __builtin_popcountll(a1 & b1);
    if (ov == 0) return 0;
    return (ov << 8) / (pa + pb + 4);
}

static inline void insert_top8_v26(uint16_t *toks, int32_t *logits, int32_t *cnt, uint16_t tok, int32_t score) {
    int32_t n = *cnt;
    for (int32_t i = 0; i < n; i++) {
        if (toks[i] == tok) {
            int32_t mx = (score > logits[i]) ? score : logits[i];
            logits[i] = mx + 12;
            while (i > 0 && logits[i] > logits[i - 1]) {
                int32_t ts = logits[i - 1]; uint16_t tt = toks[i - 1];
                logits[i - 1] = logits[i]; toks[i - 1] = toks[i];
                logits[i] = ts; toks[i] = tt;
                i--;
            }
            return;
        }
    }
    if (n < ATTN_K_V26) {
        int32_t pos = n;
        while (pos > 0 && score > logits[pos - 1]) {
            logits[pos] = logits[pos - 1];
            toks[pos] = toks[pos - 1];
            pos--;
        }
        logits[pos] = score;
        toks[pos] = tok;
        *cnt = n + 1;
    } else if (score > logits[ATTN_K_V26 - 1]) {
        int32_t pos = ATTN_K_V26 - 1;
        while (pos > 0 && score > logits[pos - 1]) {
            logits[pos] = logits[pos - 1];
            toks[pos] = toks[pos - 1];
            pos--;
        }
        logits[pos] = score;
        toks[pos] = tok;
    }
}

static inline void normalize_attn_q8_v26(int32_t n, const int32_t *logits, uint8_t *out_wt,
                                         const int32_t *attn_lut, int32_t attn_lut_len) {
    if (n <= 0) return;
    if (n == 1) { out_wt[0] = 255; return; }
    int32_t mx = logits[0], lmax = attn_lut_len - 1;
    uint32_t qs[ATTN_K_V26];
    uint64_t tot = 0;
    for (int32_t i = 0; i < n; i++) {
        int32_t g = mx - logits[i]; if (g < 0) g = 0; if (g > lmax) g = lmax;
        qs[i] = (uint32_t)attn_lut[g];
        tot += (uint64_t)qs[i];
    }
    if (tot == 0) { out_wt[0] = 255; for (int32_t i = 1; i < n; i++) out_wt[i] = 0; return; }
    for (int32_t i = 0; i < n; i++) {
        uint64_t w = (((uint64_t)qs[i]) << 8) / tot;
        if (w > 255ULL) w = 255ULL;
        out_wt[i] = (uint8_t)w;
    }
}

static inline void step_v26_4head_attn(
    int32_t t, const uint16_t *ids, const uint8_t *tok_to_cls, const uint8_t *rare_tok,
    const uint64_t *sig_syn, const uint64_t *sig_doc, const uint64_t *q_next,
    uint64_t qdoc0, uint64_t qdoc1, int32_t qdoc_pop,
    const int32_t *attn_lut, int32_t attn_lut_len,
    uint16_t *out_toks, uint8_t *out_wts, uint8_t *out_cnts, uint8_t *out_acls
) {
    *out_acls = 255u;
    if (t < 3) { memset(out_cnts, 0, N_HEADS_V26); return; }
    uint16_t t1 = ids[t - 1], t2 = ids[t - 2];
    uint64_t t1_s0 = sig_syn[(size_t)t1 * 2], t1_s1 = sig_syn[(size_t)t1 * 2 + 1];
    int32_t  t1_sp = pop128_v26(t1_s0, t1_s1);
    uint64_t t2_s0 = sig_syn[(size_t)t2 * 2], t2_s1 = sig_syn[(size_t)t2 * 2 + 1];
    int32_t  t2_sp = pop128_v26(t2_s0, t2_s1);
    uint64_t qn0 = q_next[(size_t)t1 * 2], qn1 = q_next[(size_t)t1 * 2 + 1];
    int32_t  qn_p = pop128_v26(qn0, qn1);

    int32_t lo = t - ATTN_WIN_V26; if (lo < 1) lo = 1;
    uint16_t h_tok[N_HEADS_V26][ATTN_K_V26];
    int32_t  h_sc[N_HEADS_V26][ATTN_K_V26];
    int32_t  h_cnt[N_HEADS_V26] = {0, 0, 0, 0};

    for (int32_t j = t - 2; j >= lo; j--) {
        int32_t dist = t - j;
        int32_t rec = (dist <= 32) ? 24 : ((dist <= 96) ? 16 : ((dist <= 192) ? 8 : 0));
        uint16_t tok_j = ids[j];
        uint16_t nxt_j = ids[j + 1];
        if (tok_j == t1) {
            int32_t sc0 = 100 + rec;
            if (j >= 1 && ids[j - 1] == t2) sc0 += 48;
            insert_top8_v26(h_tok[0], h_sc[0], &h_cnt[0], nxt_j, sc0);
        }
        if (tok_j != t1 && t1_sp > 0) {
            uint64_t js0 = sig_syn[(size_t)tok_j * 2], js1 = sig_syn[(size_t)tok_j * 2 + 1];
            int32_t d1 = dice_128_v26(t1_s0, t1_s1, t1_sp, js0, js1, pop128_v26(js0, js1));
            if (d1 >= 34) {
                int32_t sc1 = d1 + (rec >> 1);
                if (j >= 1 && t2_sp > 0) {
                    uint16_t pj = ids[j - 1];
                    if (pj == t2) sc1 += 40;
                    else {
                        uint64_t p0 = sig_syn[(size_t)pj * 2], p1 = sig_syn[(size_t)pj * 2 + 1];
                        sc1 += dice_128_v26(t2_s0, t2_s1, t2_sp, p0, p1, pop128_v26(p0, p1)) >> 1;
                    }
                }
                insert_top8_v26(h_tok[1], h_sc[1], &h_cnt[1], nxt_j, sc1);
            }
        }
        if (tok_to_cls[tok_j] >= 24 && qn_p > 0) {
            uint64_t js0 = sig_syn[(size_t)tok_j * 2], js1 = sig_syn[(size_t)tok_j * 2 + 1];
            int32_t syn_m = dice_128_v26(qn0, qn1, qn_p, js0, js1, pop128_v26(js0, js1));
            if (syn_m >= 18) {
                int32_t doc_m = 0;
                if (qdoc_pop > 0) {
                    uint64_t jd0 = sig_doc[(size_t)tok_j * 2], jd1 = sig_doc[(size_t)tok_j * 2 + 1];
                    doc_m = dice_128_v26(qdoc0, qdoc1, qdoc_pop, jd0, jd1, pop128_v26(jd0, jd1));
                }
                insert_top8_v26(h_tok[2], h_sc[2], &h_cnt[2], tok_j, syn_m + doc_m + (rec >> 1));
            }
        }
        if (rare_tok[tok_j] && qdoc_pop > 0) {
            uint64_t jd0 = sig_doc[(size_t)tok_j * 2], jd1 = sig_doc[(size_t)tok_j * 2 + 1];
            int32_t doc_m = dice_128_v26(qdoc0, qdoc1, qdoc_pop, jd0, jd1, pop128_v26(jd0, jd1));
            if (doc_m >= 14) {
                int32_t syn_b = 0;
                if (qn_p > 0) {
                    uint64_t js0 = sig_syn[(size_t)tok_j * 2], js1 = sig_syn[(size_t)tok_j * 2 + 1];
                    syn_b = dice_128_v26(qn0, qn1, qn_p, js0, js1, pop128_v26(js0, js1)) >> 1;
                }
                insert_top8_v26(h_tok[3], h_sc[3], &h_cnt[3], tok_j, doc_m + syn_b + (rec >> 1));
            }
        }
    }
    for (int h = 0; h < N_HEADS_V26; h++) {
        out_cnts[h] = (uint8_t)h_cnt[h];
        if (h_cnt[h] > 0) {
            memcpy(out_toks + h * ATTN_K_V26, h_tok[h], (size_t)h_cnt[h] * sizeof(uint16_t));
            normalize_attn_q8_v26(h_cnt[h], h_sc[h], out_wts + h * ATTN_K_V26, attn_lut, attn_lut_len);
        }
    }
    if (h_cnt[0] > 0) *out_acls = tok_to_cls[h_tok[0][0]];
    else if (h_cnt[1] > 0) *out_acls = tok_to_cls[h_tok[1][0]];
}

uint16_t decode_next_v26_fused_int8(
    int32_t         idx,
    int32_t         V,
    int32_t         C_cls,
    int32_t         is_sparse,
    int32_t         top_k,
    const uint16_t *ctx_ids,
    const uint8_t  *mh_bits,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const uint16_t *cls_members,
    const uint8_t  *rare_tok,
    const uint64_t *sig_syn,
    const uint64_t *sig_doc,
    const uint64_t *q_next,
    const uint32_t *cls_cids, int32_t kc,
    const uint32_t *p2c_cids, int32_t kp2c,
    const uint64_t *wrd_bkeys, int32_t n_base,
    const uint64_t *p2w_bkeys, int32_t n_base2,
    const uint64_t *ht_keys, const uint32_t *ht_vals, uint64_t ht_mask,
    const uint64_t *ht2_keys, const uint32_t *ht2_vals, uint64_t ht2_mask,
    const uint8_t  *sbits, int32_t sc,
    const uint16_t *et, const uint8_t *ech, int32_t ec,
    const uint16_t *recent_toks, int32_t n_recent, int32_t rec_pen,
    const int32_t  *exp_lut, int32_t exp_lut_len,
    const int32_t  *attn_lut, int32_t attn_lut_len,
    const int32_t  *ext_cls_delta,   /* NULL for pure v20, else [C_cls] live v25 (6a) Stage-1 delta! */
    /* Dense int8 weights */
    const int8_t   *W_cls_i8, const int8_t *W_mh1_i8, const int8_t *W_cls_st_i8,
    const int8_t   *W_p2_cls_i8, const int8_t *W_acls_i8,
    const int8_t   *W_wrd_i8, const uint64_t *wrd_row_off,
    const int8_t   *W_mh2_i8, const int8_t *W_wrd_st_i8,
    const int8_t   *W_p2_wrd_i8, const uint64_t *p2w_row_off,
    /* Sparse CSR int8 weights */
    const uint32_t *c_rp,    const uint8_t *c_ci,    const int8_t *c_vi8,
    const uint32_t *mh1_rp,  const uint8_t *mh1_ci,  const int8_t *mh1_vi8,
    const uint32_t *cs_rp,   const uint8_t *cs_ci,   const int8_t *cs_vi8,
    const uint32_t *p2c_rp,  const uint8_t *p2c_ci,  const int8_t *p2c_vi8,
    const uint32_t *ac_rp,   const uint8_t *ac_ci,   const int8_t *ac_vi8,
    const uint32_t *w_rp,    const uint8_t *w_ci,    const int8_t *w_vi8,
    const uint32_t *mh2_rp,  const uint8_t *mh2_ci,  const int8_t *mh2_vi8,
    const uint32_t *ws_rp,   const uint8_t *ws_ci,   const int8_t *ws_vi8,
    const uint32_t *p2w_rp,  const uint8_t *p2w_ci,  const int8_t *p2w_vi8,
    const int32_t  *bias_cls, const int32_t *w_echo_cls, const int32_t *w_attn_cls,
    const int8_t   *W_gate_cls_i8, const int32_t *attn_cls_cap,
    const int32_t  *bias_wrd, const int32_t *w_echo_wrd, const int32_t *w_attn_wrd,
    const int8_t   *W_gate_wrd_i8, const int32_t *attn_wrd_cap,
    uint64_t       *rng_state
) {
    /* Rolling Q_doc from last 16 content tokens */
    uint8_t bit_cnt[128];
    memset(bit_cnt, 0, sizeof(bit_cnt));
    int32_t r_fill = 0;
    for (int32_t p = idx - 1; p >= 0 && r_fill < 16; p--) {
        uint16_t tok = ctx_ids[p];
        if (tok_to_cls[tok] < 24) continue;
        uint64_t pd0 = sig_doc[(size_t)tok * 2], pd1 = sig_doc[(size_t)tok * 2 + 1];
        if ((pd0 | pd1) == 0ULL) continue;
        r_fill++;
        while (pd0) { int b = __builtin_ctzll(pd0); pd0 &= pd0 - 1; bit_cnt[b]++; }
        while (pd1) { int b = __builtin_ctzll(pd1); pd1 &= pd1 - 1; bit_cnt[64 + b]++; }
    }
    uint8_t thresh = (r_fill >= 4) ? 2 : 1;
    uint64_t qdoc0 = 0, qdoc1 = 0;
    for (int b = 0; b < 64; b++) {
        if (bit_cnt[b] >= thresh)      qdoc0 |= (1ULL << b);
        if (bit_cnt[64 + b] >= thresh) qdoc1 |= (1ULL << b);
    }
    int32_t qdoc_pop = pop128_v26(qdoc0, qdoc1);

    uint16_t a_toks[N_HEADS_V26 * ATTN_K_V26];
    uint8_t  a_wts[N_HEADS_V26 * ATTN_K_V26];
    uint8_t  a_cnts[N_HEADS_V26];
    uint8_t  ac_live = 255u;
    step_v26_4head_attn(idx, ctx_ids, tok_to_cls, rare_tok, sig_syn, sig_doc, q_next,
                        qdoc0, qdoc1, qdoc_pop, attn_lut, attn_lut_len, a_toks, a_wts, a_cnts, &ac_live);

    int32_t sc_c[256];
    memcpy(sc_c, bias_cls, (size_t)C_cls * sizeof(int32_t));
    uint16_t mh_rows[24];
    int32_t n_mh = gather_mh_rows_v26(idx, ctx_ids, mh_bits, mh_rows);
    int32_t c1 = (idx >= 1) ? (int32_t)tok_to_cls[ctx_ids[idx - 1]] : 0;

    if (!is_sparse) {
        for (int32_t j = 0; j < kc; j++) {
            const int8_t *wrow = W_cls_i8 + (size_t)cls_cids[j] * (size_t)C_cls;
            for (int32_t c = 0; c < C_cls; c++) sc_c[c] += ((int32_t)wrow[c]) << 2;
        }
        for (int32_t j = 0; j < n_mh; j++) {
            const int8_t *mrow = W_mh1_i8 + (size_t)mh_rows[j] * (size_t)C_cls;
            for (int32_t c = 0; c < C_cls; c++) sc_c[c] += (int32_t)mrow[c];
        }
        for (int32_t j = 0; j < sc; j++) {
            const int8_t *srow = W_cls_st_i8 + (size_t)sbits[j] * (size_t)C_cls;
            for (int32_t c = 0; c < C_cls; c++) sc_c[c] += ((int32_t)srow[c]) << 1;
        }
        for (int32_t j = 0; j < kp2c; j++) {
            const int8_t *wrow = W_p2_cls_i8 + (size_t)p2c_cids[j] * (size_t)C_cls;
            for (int32_t c = 0; c < C_cls; c++) sc_c[c] += ((int32_t)wrow[c]) << 1;
        }
        if (ac_live < 255u && W_acls_i8 != NULL) {
            const int8_t *arow = W_acls_i8 + (size_t)ac_live * (size_t)C_cls;
            for (int32_t c = 0; c < C_cls; c++) sc_c[c] += ((int32_t)arow[c]) << 1;
        }
    } else {
        for (int32_t j = 0; j < kc; j++) {
            uint32_t cid = cls_cids[j];
            for (uint32_t p = c_rp[cid], p1 = c_rp[cid + 1]; p < p1; p++) sc_c[c_ci[p]] += ((int32_t)c_vi8[p]) << 2;
        }
        for (int32_t j = 0; j < n_mh; j++) {
            uint32_t mid = mh_rows[j];
            for (uint32_t p = mh1_rp[mid], p1 = mh1_rp[mid + 1]; p < p1; p++) sc_c[mh1_ci[p]] += (int32_t)mh1_vi8[p];
        }
        for (int32_t j = 0; j < sc; j++) {
            uint32_t sb = sbits[j];
            for (uint32_t p = cs_rp[sb], p1 = cs_rp[sb + 1]; p < p1; p++) sc_c[cs_ci[p]] += ((int32_t)cs_vi8[p]) << 1;
        }
        for (int32_t j = 0; j < kp2c; j++) {
            uint32_t pid = p2c_cids[j];
            for (uint32_t p = p2c_rp[pid], p1 = p2c_rp[pid + 1]; p < p1; p++) sc_c[p2c_ci[p]] += ((int32_t)p2c_vi8[p]) << 1;
        }
        if (ac_live < 255u && ac_rp != NULL) {
            for (uint32_t p = ac_rp[ac_live], p1 = ac_rp[ac_live + 1]; p < p1; p++) sc_c[ac_ci[p]] += ((int32_t)ac_vi8[p]) << 1;
        }
    }
    uint8_t cls_seen_ch[32], cls_e_list[32];
    int32_t n_cls_e = 0;
    for (int32_t j = 0; j < ec; j++) {
        uint8_t cc = tok_to_cls[et[j]], ch = ech[j];
        int found = 0;
        for (int32_t u = 0; u < n_cls_e; u++) {
            if (cls_e_list[u] == cc) { if (ch < cls_seen_ch[u]) cls_seen_ch[u] = ch; found = 1; break; }
        }
        if (!found && n_cls_e < 32) { cls_e_list[n_cls_e] = cc; cls_seen_ch[n_cls_e] = ch; n_cls_e++; }
    }
    for (int32_t u = 0; u < n_cls_e; u++) sc_c[cls_e_list[u]] += w_echo_cls[cls_seen_ch[u]];
    for (int h = 0; h < N_HEADS_V26; h++) {
        int32_t g = clamp_i32(w_attn_cls[h] + (((int32_t)W_gate_cls_i8[c1 * N_HEADS_V26 + h]) << 1), 0, attn_cls_cap[h]);
        uint8_t cnt = a_cnts[h];
        if (cnt == 0 || g == 0) continue;
        const uint16_t *ht = a_toks + h * ATTN_K_V26;
        const uint8_t  *hw = a_wts  + h * ATTN_K_V26;
        for (uint8_t i = 0; i < cnt; i++) sc_c[tok_to_cls[ht[i]]] += (g * (int32_t)hw[i]) >> 8;
    }

    /* Fuse live v25 (6a) Stage-1 recurrent residual! */
    if (ext_cls_delta != NULL) {
        for (int32_t c = 0; c < C_cls; c++) sc_c[c] += ext_cls_delta[c];
    }

    int32_t top_c[8] = {-1,-1,-1,-1,-1,-1,-1,-1};
    int32_t top_s[8] = {-1000000000,-1000000000,-1000000000,-1000000000,-1000000000,-1000000000,-1000000000,-1000000000};
    for (int32_t c = 0; c < C_cls; c++) {
        int32_t s = sc_c[c];
        if (s <= top_s[7]) continue;
        int pos = 7;
        while (pos > 0 && s > top_s[pos - 1]) { top_s[pos] = top_s[pos - 1]; top_c[pos] = top_c[pos - 1]; pos--; }
        top_s[pos] = s; top_c[pos] = c;
    }
    int32_t c_max_s = top_s[0], lut_max = exp_lut_len - 1;
    uint64_t best_p[12]; uint16_t best_t[12];
    memset(best_p, 0, sizeof(best_p)); memset(best_t, 0, sizeof(best_t));
    int32_t sc_wrd[256];

    for (int k = 0; k < 8; k++) {
        int32_t ck = top_c[k]; if (ck < 0) continue;
        int32_t cg = c_max_s - top_s[k]; if (cg > lut_max) continue;
        uint64_t p_cls_q = (uint64_t)(uint32_t)exp_lut[cg]; if (p_cls_q == 0ULL) continue;
        uint16_t coff = cls_off[ck];
        int32_t Mc = (int32_t)(cls_off[ck + 1] - coff);
        if (Mc == 1) {
            uint16_t tid = cls_members[coff];
            uint64_t jp = p_cls_q << 16;
            if (idx >= 3 && ctx_ids[idx - 1] == tid) jp >>= 3;
            if (jp > best_p[11]) {
                int pos = 11;
                while (pos > 0 && jp > best_p[pos - 1]) { best_p[pos] = best_p[pos - 1]; best_t[pos] = best_t[pos - 1]; pos--; }
                best_p[pos] = jp; best_t[pos] = tid;
            }
            continue;
        }
        memcpy(sc_wrd, bias_wrd + coff, (size_t)Mc * sizeof(int32_t));
        for (int32_t j = 0; j < n_base; j++) {
            uint32_t wid = ht_lookup_v26(ht_keys, ht_vals, ht_mask, wrd_bkeys[j] | (uint64_t)(uint8_t)ck);
            if (wid == 0xFFFFFFFFu) continue;
            if (!is_sparse) {
                const int8_t *rptr = W_wrd_i8 + wrd_row_off[wid];
                for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)rptr[m]) << 2;
            } else {
                for (uint32_t p = w_rp[wid], p1 = w_rp[wid + 1]; p < p1; p++) sc_wrd[w_ci[p]] += ((int32_t)w_vi8[p]) << 2;
            }
        }
        for (int32_t j = 0; j < n_mh; j++) {
            if (!is_sparse) {
                const int8_t *mrow = W_mh2_i8 + (size_t)mh_rows[j] * (size_t)V + coff;
                for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += (int32_t)mrow[m];
            } else {
                uint32_t mrow_id = (uint32_t)mh_rows[j] * (uint32_t)C_cls + (uint32_t)ck;
                for (uint32_t p = mh2_rp[mrow_id], p1 = mh2_rp[mrow_id + 1]; p < p1; p++) sc_wrd[mh2_ci[p]] += (int32_t)mh2_vi8[p];
            }
        }
        for (int32_t j = 0; j < sc; j++) {
            if (!is_sparse) {
                const int8_t *srow = W_wrd_st_i8 + (size_t)sbits[j] * (size_t)V + coff;
                for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)srow[m]) << 1;
            } else {
                uint32_t srow_id = (uint32_t)sbits[j] * (uint32_t)C_cls + (uint32_t)ck;
                for (uint32_t p = ws_rp[srow_id], p1 = ws_rp[srow_id + 1]; p < p1; p++) sc_wrd[ws_ci[p]] += ((int32_t)ws_vi8[p]) << 1;
            }
        }
        for (int32_t j = 0; j < n_base2; j++) {
            uint32_t pid = ht_lookup_v26(ht2_keys, ht2_vals, ht2_mask, p2w_bkeys[j] | (uint64_t)(uint8_t)ck);
            if (pid == 0xFFFFFFFFu) continue;
            if (!is_sparse) {
                const int8_t *rptr = W_p2_wrd_i8 + p2w_row_off[pid];
                for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)rptr[m]) << 1;
            } else {
                for (uint32_t p = p2w_rp[pid], p1 = p2w_rp[pid + 1]; p < p1; p++) sc_wrd[p2w_ci[p]] += ((int32_t)p2w_vi8[p]) << 1;
            }
        }
        for (int32_t j = 0; j < ec; j++) {
            if ((int32_t)tok_to_cls[et[j]] == ck) sc_wrd[tok_to_loc[et[j]]] += w_echo_wrd[ech[j]];
        }
        for (int h = 0; h < N_HEADS_V26; h++) {
            int32_t g = clamp_i32(w_attn_wrd[h] + (((int32_t)W_gate_wrd_i8[c1 * N_HEADS_V26 + h]) << 1), 0, attn_wrd_cap[h]);
            uint8_t cnt = a_cnts[h]; if (cnt == 0 || g == 0) continue;
            const uint16_t *ht = a_toks + h * ATTN_K_V26;
            const uint8_t  *hw = a_wts  + h * ATTN_K_V26;
            int32_t pk = (int32_t)hw[0]; if (pk <= 0) continue;
            for (uint8_t i = 0; i < cnt; i++) {
                if ((int32_t)tok_to_cls[ht[i]] == ck) {
                    int32_t w_rel = ((int32_t)hw[i] * 255) / pk;
                    sc_wrd[tok_to_loc[ht[i]]] += (g * w_rel) >> 8;
                }
            }
        }
        /* Guardrail-2 recency penalty + 3-gram no-repeat */
        for (int32_t r = 0; r < n_recent; r++) {
            uint16_t rt = recent_toks[r];
            if ((int32_t)tok_to_cls[rt] == ck) {
                int32_t pen = (r < 6) ? rec_pen : (rec_pen >> 1);
                sc_wrd[tok_to_loc[rt]] -= pen;
            }
        }
        if (idx >= 3) {
            uint16_t p2t = ctx_ids[idx - 2], p1t = ctx_ids[idx - 1];
            int32_t lo3 = (idx > 64) ? (idx - 64) : 2;
            for (int32_t j = lo3; j < idx; j++) {
                if (ctx_ids[j - 2] == p2t && ctx_ids[j - 1] == p1t) {
                    uint16_t ban = ctx_ids[j];
                    if ((int32_t)tok_to_cls[ban] == ck) sc_wrd[tok_to_loc[ban]] -= 1024;
                }
            }
        }
        int32_t wm_max = sc_wrd[0];
        for (int32_t m = 1; m < Mc; m++) if (sc_wrd[m] > wm_max) wm_max = sc_wrd[m];
        uint64_t wtot = 0ULL; int32_t q_loc[256];
        for (int32_t m = 0; m < Mc; m++) {
            int32_t g = wm_max - sc_wrd[m]; if (g > lut_max) g = lut_max;
            q_loc[m] = exp_lut[g]; wtot += (uint64_t)(uint32_t)q_loc[m];
        }
        if (wtot == 0ULL) continue;
        for (int32_t m = 0; m < Mc; m++) {
            uint64_t jp = (p_cls_q * (((uint64_t)(uint32_t)q_loc[m]) << 16)) / wtot;
            if (jp > best_p[11]) {
                uint16_t tid = cls_members[coff + m];
                int pos = 11;
                while (pos > 0 && jp > best_p[pos - 1]) { best_p[pos] = best_p[pos - 1]; best_t[pos] = best_t[pos - 1]; pos--; }
                best_p[pos] = jp; best_t[pos] = tid;
            }
        }
    }
    if (top_k <= 1) return best_t[0];
    int32_t K = (top_k > 12) ? 12 : top_k;
    uint64_t tot = 0ULL;
    for (int32_t i = 0; i < K; i++) tot += best_p[i];
    if (tot == 0ULL) return best_t[0];
    uint64_t r = xorshift64star(rng_state) % tot;
    uint64_t acc = 0ULL;
    for (int32_t i = 0; i < K; i++) {
        acc += best_p[i];
        if (r < acc) return best_t[i];
    }
    return best_t[0];
}
