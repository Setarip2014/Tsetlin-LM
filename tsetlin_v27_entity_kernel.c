/*
 * tsetlin_v27_entity_kernel.c
 *
 * Pure C99 Zero-Float, Zero-BPTT Joint Stage-1 + Stage-2 Recurrent Entity Steering (`v27`):
 *   Closes the Stage-2 entity/topic drift gap exposed in `v26` while preserving 100% pure-integer
 *   execution (0 FP instructions, 0 BPTT, strict equal-byte accounting on WikiText-2 V = 8,192).
 *
 * Architectural Innovations in `v27`:
 *   1. Block-Diagonal Multi-Timescale Recurrent Banks (`H1 = 256`, `G = 4` banks of `Hg = 64`
 *      bipolar {-1, +1} latches): doubles recurrent bit capacity (128 -> 256) at identical
 *      recurrent compute (`4 * 64^2 = 16,384` ops = `128^2`) and 16 KB/matrix recurrent footprint!
 *   2. Joint Stage-1 (`W_out_cls: [H1, 256]`) + Stage-2 Within-Class Entity Readout
 *      (`W_out_wrd: [H_s2, V]` in class-contiguous slot order `[coff .. coff + Mc - 1]`,
 *      reading the slow/multi-timescale latches `s1[H1 - H_s2 .. H1 - 1]`):
 *      - Factorized Stage-2 Boltzmann softmax over only `Mc <= 80` words inside true class `y_c`
 *        during training (~1% compute overhead!) and Top-6/Top-8 classes during causal inference.
 *      - Sparse class-triggered pure-integer L1-Adam on `W_out_wrd` so unvisited rare entity
 *        classes NEVER suffer phantom weight decay on batches where they did not appear!
 *   3. Joint Stage-1 + Stage-2 `Int-TP` Credit into `L1` + Q12 Forward-Only `Int-eProp`:
 *      - Latches `0 .. H1-H_s2-1` specialize purely on Stage-1 syntax/clause scope (`err_cls`).
 *      - Latches `H1-H_s2 .. H1-1` receive BOTH Stage-1 credit AND direct Stage-2 within-class
 *        entity credit (`W_out_wrd[k, coff..coff+Mc-1] . err_wrd`) via `Int-TP`, driving slow
 *        bipolar latches to lock onto persistent domain topics and entities!
 *   4. Optional Zero-Table 2-Hash Lexical Entity Bloom (`N_in = 512`, `K_in = 10` = `K=8` MH +
 *      `2` deterministic non-glue lexical hashes) alongside Pure-MH (`N_in = 256`, `K_in = 8`).
 *
 * Audit target: 0 floating-point instructions under
 *   `gcc -O3 -march=native -fopenmp -shared -fPIC -Wall -Wextra -Werror`.
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>

#define N_HEADS_V27  4
#define ATTN_K_V27   8
#define ATTN_WIN_V27 256
#define MAX_H1_V27   256
#define MAX_NIN_V27  1024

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

void quantize_i16_to_i8_v27(int64_t n, const int16_t *src, int8_t *dst) {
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

/* Pure-Integer Per-Parameter L1-Adam on int16 Q6 weights (Q4 mom/vrms + int64 EMA = ZERO overflow!) */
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
 * 1. EXTRACT EXACT FROZEN v20 STAGE-1 + STAGE-2 BASE LOGITS (DENSE OR SPARSE, 0 FP!)
 *    Matches `eval_v20_int8` bit-for-bit on BOTH Stage-1 `out_base_cls[N, 256]` AND
 *    Stage-2 within-true-class `out_base_wrd[wrd_off[N]]`!
 * =======================================================================================
 */
static inline int32_t gather_mh_rows_v27(int32_t idx, const uint16_t *ids, const uint8_t *mh_bits, uint16_t *out_rows) {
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

void extract_v20_stage12_base_c(
    int32_t         N,
    int32_t         V,
    int32_t         C_cls,
    int32_t         K_cls_max,
    int32_t         K_wrd_max,
    int32_t         K_p2c_max,
    int32_t         K_p2w_max,
    int32_t         E_max,
    int32_t         is_sparse,
    int32_t         use_attn,
    const uint16_t *ids,
    const uint8_t  *mh_bits,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const uint64_t *wrd_off,        /* [N + 1] prefix sum of cls_sizes[y_c[t]] */
    const uint32_t *cls_cids,
    const uint8_t  *cls_ccnt,
    const uint32_t *wrd_cids,
    const uint8_t  *wrd_ccnt,
    const uint32_t *p2c_cids,
    const uint8_t  *p2c_ccnt,
    const uint32_t *p2w_cids,
    const uint8_t  *p2w_ccnt,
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
    const int8_t   *W_wrd_i8,
    const uint64_t *wrd_row_off,
    const int8_t   *W_mh2_i8,
    const int8_t   *W_wrd_st_i8,
    const int8_t   *W_p2_wrd_i8,
    const uint64_t *p2w_row_off,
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
    /* Biases, Echo & Attention Gates */
    const int32_t  *bias_cls,
    const int32_t  *w_echo_cls,
    const int32_t  *w_attn_cls,
    const int8_t   *W_gate_cls_i8,
    const int32_t  *attn_cls_cap,
    const int32_t  *bias_wrd,
    const int32_t  *w_echo_wrd,
    const int32_t  *w_attn_wrd,
    const int8_t   *W_gate_wrd_i8,
    const int32_t  *attn_wrd_cap,
    /* Outputs */
    int16_t        *out_base_cls,   /* [N * C_cls] int16 */
    int16_t        *out_base_wrd    /* [wrd_off[N]] int16 */
) {
    memset(out_base_cls, 0, (size_t)C_cls * sizeof(int16_t));
    if (wrd_off[1] > wrd_off[0]) {
        memset(out_base_wrd + wrd_off[0], 0, (size_t)(wrd_off[1] - wrd_off[0]) * sizeof(int16_t));
    }

    #pragma omp parallel for schedule(static, 4096)
    for (int32_t idx = 1; idx < N; idx++) {
        int32_t sc_c[256];
        int32_t sc_wrd[256];
        uint16_t mh_rows[24];
        memcpy(sc_c, bias_cls, (size_t)C_cls * sizeof(int32_t));

        int32_t n_mh = gather_mh_rows_v27(idx, ids, mh_bits, mh_rows);
        uint8_t kc = cls_ccnt[idx];
        const uint32_t *crow = cls_cids + (size_t)idx * (size_t)K_cls_max;
        uint8_t sc = st_cnt[idx];
        const uint8_t *sbits = st_bits + (size_t)idx * 12u;
        uint8_t kp2c = (p2c_ccnt != NULL) ? p2c_ccnt[idx] : 0;
        const uint32_t *p2row = (kp2c > 0) ? (p2c_cids + (size_t)idx * (size_t)K_p2c_max) : NULL;
        uint8_t ac_live = (use_attn && a_cls != NULL) ? a_cls[idx] : 255u;

        /* --- Stage 1 Base --- */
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

        /* Stage-1 Echo */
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

        /* Stage-1 4-head POPCNT attention */
        int32_t c1 = (int32_t)tok_to_cls[ids[idx - 1]];
        if (use_attn && a_cnts != NULL) {
            const uint8_t  *cnt_row = a_cnts + (size_t)idx * N_HEADS_V27;
            const uint16_t *tok_row = a_toks + (size_t)idx * (N_HEADS_V27 * ATTN_K_V27);
            const uint8_t  *wt_row  = a_wts  + (size_t)idx * (N_HEADS_V27 * ATTN_K_V27);
            for (int h = 0; h < N_HEADS_V27; h++) {
                int32_t g = clamp_i32(w_attn_cls[h] + (((int32_t)W_gate_cls_i8[c1 * N_HEADS_V27 + h]) << 1), 0, attn_cls_cap[h]);
                uint8_t cnt = cnt_row[h];
                if (cnt == 0 || g == 0) continue;
                const uint16_t *ht = tok_row + h * ATTN_K_V27;
                const uint8_t  *hw = wt_row  + h * ATTN_K_V27;
                for (uint8_t i = 0; i < cnt; i++) sc_c[tok_to_cls[ht[i]]] += (g * (int32_t)hw[i]) >> 8;
            }
        }

        int16_t *dst_c = out_base_cls + (size_t)idx * (size_t)C_cls;
        for (int32_t c = 0; c < C_cls; c++) dst_c[c] = clamp_i16(sc_c[c], -30000, 30000);

        /* --- Stage 2 Within-True-Class Base --- */
        int32_t y_c = (int32_t)tok_to_cls[ids[idx]];
        uint16_t coff = cls_off[y_c];
        int32_t Mc = (int32_t)(cls_off[y_c + 1] - coff);
        int16_t *dst_w = out_base_wrd + wrd_off[idx];
        if (Mc <= 1) {
            if (Mc == 1) dst_w[0] = 0;
            continue;
        }

        memcpy(sc_wrd, bias_wrd + coff, (size_t)Mc * sizeof(int32_t));
        uint8_t kw = wrd_ccnt[idx];
        const uint32_t *wrow = wrd_cids + (size_t)idx * (size_t)K_wrd_max;
        uint8_t kp2w = (p2w_ccnt != NULL) ? p2w_ccnt[idx] : 0;
        const uint32_t *p2wrow = (kp2w > 0) ? (p2w_cids + (size_t)idx * (size_t)K_p2w_max) : NULL;

        if (!is_sparse) {
            for (uint8_t j = 0; j < kw; j++) {
                const int8_t *rptr = W_wrd_i8 + wrd_row_off[wrow[j]];
                for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)rptr[m]) << 2;
            }
            for (int32_t j = 0; j < n_mh; j++) {
                const int8_t *mrow = W_mh2_i8 + (size_t)mh_rows[j] * (size_t)V + coff;
                for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += (int32_t)mrow[m];
            }
            for (uint8_t j = 0; j < sc; j++) {
                const int8_t *srow = W_wrd_st_i8 + (size_t)sbits[j] * (size_t)V + coff;
                for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)srow[m]) << 1;
            }
            for (uint8_t j = 0; j < kp2w; j++) {
                const int8_t *rptr = W_p2_wrd_i8 + p2w_row_off[p2wrow[j]];
                for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)rptr[m]) << 1;
            }
        } else {
            for (uint8_t j = 0; j < kw; j++) {
                uint32_t wid = wrow[j];
                for (uint32_t p = w_rp[wid], p1 = w_rp[wid + 1]; p < p1; p++) sc_wrd[w_ci[p]] += ((int32_t)w_vi8[p]) << 2;
            }
            for (int32_t j = 0; j < n_mh; j++) {
                uint32_t mrow_id = (uint32_t)mh_rows[j] * (uint32_t)C_cls + (uint32_t)y_c;
                for (uint32_t p = mh2_rp[mrow_id], p1 = mh2_rp[mrow_id + 1]; p < p1; p++) sc_wrd[mh2_ci[p]] += (int32_t)mh2_vi8[p];
            }
            for (uint8_t j = 0; j < sc; j++) {
                uint32_t srow_id = (uint32_t)sbits[j] * (uint32_t)C_cls + (uint32_t)y_c;
                for (uint32_t p = ws_rp[srow_id], p1 = ws_rp[srow_id + 1]; p < p1; p++) sc_wrd[ws_ci[p]] += ((int32_t)ws_vi8[p]) << 1;
            }
            for (uint8_t j = 0; j < kp2w; j++) {
                uint32_t pid = p2wrow[j];
                for (uint32_t p = p2w_rp[pid], p1 = p2w_rp[pid + 1]; p < p1; p++) sc_wrd[p2w_ci[p]] += ((int32_t)p2w_vi8[p]) << 1;
            }
        }

        /* Stage-2 Echo */
        for (uint8_t j = 0; j < ec; j++) {
            if ((int32_t)tok_to_cls[et[j]] == y_c) sc_wrd[tok_to_loc[et[j]]] += w_echo_wrd[ech[j]];
        }
        /* Stage-2 4-head POPCNT attention */
        if (use_attn && a_cnts != NULL) {
            const uint8_t  *cnt_row = a_cnts + (size_t)idx * N_HEADS_V27;
            const uint16_t *tok_row = a_toks + (size_t)idx * (N_HEADS_V27 * ATTN_K_V27);
            const uint8_t  *wt_row  = a_wts  + (size_t)idx * (N_HEADS_V27 * ATTN_K_V27);
            for (int h = 0; h < N_HEADS_V27; h++) {
                int32_t g = clamp_i32(w_attn_wrd[h] + (((int32_t)W_gate_wrd_i8[c1 * N_HEADS_V27 + h]) << 1), 0, attn_wrd_cap[h]);
                uint8_t cnt = cnt_row[h];
                if (cnt == 0 || g == 0) continue;
                const uint16_t *ht = tok_row + h * ATTN_K_V27;
                const uint8_t  *hw = wt_row  + h * ATTN_K_V27;
                int32_t pk = (int32_t)hw[0];
                if (pk <= 0) continue;
                for (uint8_t i = 0; i < cnt; i++) {
                    if ((int32_t)tok_to_cls[ht[i]] == y_c) {
                        int32_t w_rel = ((int32_t)hw[i] * 255) / pk;
                        sc_wrd[tok_to_loc[ht[i]]] += (g * w_rel) >> 8;
                    }
                }
            }
        }

        for (int32_t m = 0; m < Mc; m++) dst_w[m] = clamp_i16(sc_wrd[m], -30000, 30000);
    }
}

/*
 * =======================================================================================
 * 2. CORE v27 JOINT STAGE-1 + STAGE-2 TRAINING EPOCH (0 FP, 0 BPTT, BLOCK-RECURRENT!)
 *    - Block-diagonal recurrent L1: `n_groups` in {1, 2, 4}, `Hg = H1 / n_groups`
 *    - `W1_u_in` / `W1_g_in`: `[N_in, H1]`
 *    - `W1_u_rec` / `W1_g_rec`: `[H1, Hg]` (row `g*Hg + k` connects to `g*Hg + 0..Hg-1`)
 *    - Stage-1 readout: `W_out_cls [H1, V_cls]`, `b_out_cls [V_cls]`
 *    - Stage-2 readout (if `H_s2 > 0`): `W_out_wrd [H_s2, V_wrd]`, `b_out_wrd [V_wrd]`
 *      reading `s1[H1 - H_s2 .. H1 - 1]` and updating ONLY visited classes per batch!
 *    - Joint `Int-TP` credit: `s1[H1 - H_s2 .. H1 - 1]` receives Stage-1 + Stage-2 credit!
 * =======================================================================================
 */
void train_v27_joint_epoch_c(
    int32_t         n_chunks,
    const int32_t  *chunk_off,
    const int32_t  *chunk_order,
    const uint16_t *ids,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,        /* [V_cls + 1] */
    const uint64_t *wrd_off,        /* [N + 1] */
    const int16_t  *base_cls,       /* [N * V_cls] frozen v20 Stage-1 logits */
    const int16_t  *base_wrd,       /* NULL if H_s2==0, else [wrd_off[N]] frozen v20 Stage-2 logits */
    const uint16_t *feat_table,     /* [V_wrd * K_in] active feature IDs (0xFFFF = unused) */
    int32_t         K_in,
    int32_t         N_in,
    int32_t         V_cls,
    int32_t         V_wrd,
    int32_t         H1,
    int32_t         n_groups,
    int32_t         H_s2,           /* 0 = Stage-1 only; else reads s1[H1 - H_s2 .. H1 - 1] */
    int32_t         train_l1,
    int32_t         in_u_sh,
    int32_t         in_g_rsh,
    int32_t         rec_u_sh,
    int32_t         rec_g_rsh,
    int32_t         out_cls_rsh,
    int32_t         out_wrd_rsh,
    int32_t         s2_cred_rsh,    /* 6 = 2x Stage-2 credit on s2 latches, 7 = 1x */
    int32_t         batch_chunks,
    int32_t         step_cls,
    int32_t         step_wrd,
    int32_t         step_w,
    int32_t         step_g,
    int32_t         margin_h,
    int32_t         wd_shift,
    int32_t         wd_shift_wrd,
    const int32_t  *exp_lut,
    int32_t         lut_len,
    /* Trainable Q6 int16 / int32 parameters */
    int16_t *W1_u_in,  int16_t *W1_g_in,
    int16_t *W1_u_rec, int16_t *W1_g_rec,
    int32_t *b1_u,     int32_t *b1_g,
    int16_t *W_out_cls, int32_t *b_out_cls,
    int16_t *W_out_wrd, int32_t *b_out_wrd,
    /* Pure-integer L1-Adam Momentum */
    int32_t *M1_u_in,  int32_t *M1_g_in,
    int32_t *M1_u_rec, int32_t *M1_g_rec,
    int32_t *Mb1_u,    int32_t *Mb1_g,
    int32_t *M_cls,    int32_t *Mb_cls,
    int32_t *M_wrd,    int32_t *Mb_wrd,
    /* Pure-integer L1-Adam VRMS */
    int32_t *V1_u_in,  int32_t *V1_g_in,
    int32_t *V1_u_rec, int32_t *V1_g_rec,
    int32_t *Vb1_u,    int32_t *Vb1_g,
    int32_t *V_cls_rms, int32_t *Vb_cls_rms,
    int32_t *V_wrd_rms, int32_t *Vb_wrd_rms
) {
    const int32_t Hg = H1 / n_groups;
    const int32_t s2_off = H1 - H_s2;
    const int32_t has_s2 = (H_s2 > 0 && W_out_wrd != NULL && base_wrd != NULL);
    if (batch_chunks < 1) batch_chunks = 16;

    const size_t sz_in  = (size_t)N_in * (size_t)H1;
    const size_t sz_rec = (size_t)H1 * (size_t)Hg;
    const size_t sz_cls = (size_t)H1 * (size_t)V_cls;
    const size_t sz_wrd = has_s2 ? ((size_t)H_s2 * (size_t)V_wrd) : 1u;

    int8_t *W1ui_i8 = (int8_t *)malloc(sz_in);
    int8_t *W1gi_i8 = (int8_t *)malloc(sz_in);
    int8_t *W1ur_i8 = (int8_t *)malloc(sz_rec);
    int8_t *W1gr_i8 = (int8_t *)malloc(sz_rec);
    int8_t *Wcls_i8 = (int8_t *)malloc(sz_cls);
    int8_t *Wwrd_i8 = (int8_t *)malloc(sz_wrd);
    if (has_s2) {
        for (size_t i = 0; i < sz_wrd; i++) Wwrd_i8[i] = (int8_t)q6_to_i8(W_out_wrd[i]);
    }

    int32_t *A1_ui = (int32_t *)calloc(sz_in, sizeof(int32_t));
    int32_t *A1_gi = (int32_t *)calloc(sz_in, sizeof(int32_t));
    int32_t *A1_ur = (int32_t *)calloc(sz_rec, sizeof(int32_t));
    int32_t *A1_gr = (int32_t *)calloc(sz_rec, sizeof(int32_t));
    int32_t *Ab1_u = (int32_t *)calloc((size_t)H1, sizeof(int32_t));
    int32_t *Ab1_g = (int32_t *)calloc((size_t)H1, sizeof(int32_t));
    int32_t *A_cls = (int32_t *)calloc(sz_cls, sizeof(int32_t));
    int32_t *Ab_cls = (int32_t *)calloc((size_t)V_cls, sizeof(int32_t));
    int32_t *A_wrd = (int32_t *)calloc(sz_wrd, sizeof(int32_t));
    int32_t *Ab_wrd = (int32_t *)calloc((size_t)(has_s2 ? V_wrd : 1), sizeof(int32_t));

    const int32_t MAX_T = 2;
    int32_t *t_A1ui[2], *t_A1gi[2], *t_A1ur[2], *t_A1gr[2], *t_Ab1u[2], *t_Ab1g[2];
    int32_t *t_Acls[2], *t_Abcls[2], *t_Awrd[2], *t_Abwrd[2];
    int16_t *t_e1ui[2], *t_e1gi[2], *t_e1ur[2], *t_e1gr[2], *t_eb1u[2], *t_eb1g[2];
    uint8_t  t_vis[2][256];

    for (int th = 0; th < MAX_T; th++) {
        t_A1ui[th]  = (int32_t *)calloc(sz_in, sizeof(int32_t));
        t_A1gi[th]  = (int32_t *)calloc(sz_in, sizeof(int32_t));
        t_A1ur[th]  = (int32_t *)calloc(sz_rec, sizeof(int32_t));
        t_A1gr[th]  = (int32_t *)calloc(sz_rec, sizeof(int32_t));
        t_Ab1u[th]  = (int32_t *)calloc((size_t)H1, sizeof(int32_t));
        t_Ab1g[th]  = (int32_t *)calloc((size_t)H1, sizeof(int32_t));
        t_Acls[th]  = (int32_t *)calloc(sz_cls, sizeof(int32_t));
        t_Abcls[th] = (int32_t *)calloc((size_t)V_cls, sizeof(int32_t));
        t_Awrd[th]  = (int32_t *)calloc(sz_wrd, sizeof(int32_t));
        t_Abwrd[th] = (int32_t *)calloc((size_t)(has_s2 ? V_wrd : 1), sizeof(int32_t));
        t_e1ui[th]  = (int16_t *)calloc(sz_in, sizeof(int16_t));
        t_e1gi[th]  = (int16_t *)calloc(sz_in, sizeof(int16_t));
        t_e1ur[th]  = (int16_t *)calloc(sz_rec, sizeof(int16_t));
        t_e1gr[th]  = (int16_t *)calloc(sz_rec, sizeof(int16_t));
        t_eb1u[th]  = (int16_t *)calloc((size_t)H1, sizeof(int16_t));
        t_eb1g[th]  = (int16_t *)calloc((size_t)H1, sizeof(int16_t));
        memset(t_vis[th], 0, 256);
    }

    int32_t *bw_eff = (int32_t *)calloc((size_t)(has_s2 ? V_wrd : 1), sizeof(int32_t));
    if (has_s2) {
        for (int32_t v = 0; v < V_wrd; v++) bw_eff[v] = shr_trunc(b_out_wrd[v], 5);
    }

    for (int32_t b0 = 0; b0 < n_chunks; b0 += batch_chunks) {
        int32_t b1 = b0 + batch_chunks;
        if (b1 > n_chunks) b1 = n_chunks;
        int32_t nb = b1 - b0;

        /* Refresh bit-exact int8 shadows once per batch (Wwrd_i8 refreshed sparsely below!) */
        for (size_t i = 0; i < sz_in;  i++) { W1ui_i8[i] = (int8_t)q6_to_i8(W1_u_in[i]);  W1gi_i8[i] = (int8_t)q6_to_i8(W1_g_in[i]); }
        for (size_t i = 0; i < sz_rec; i++) { W1ur_i8[i] = (int8_t)q6_to_i8(W1_u_rec[i]); W1gr_i8[i] = (int8_t)q6_to_i8(W1_g_rec[i]); }
        for (size_t i = 0; i < sz_cls; i++) Wcls_i8[i] = (int8_t)q6_to_i8(W_out_cls[i]);

        int32_t b1u_eff[MAX_H1_V27], b1g_eff[MAX_H1_V27], bc_eff[256];
        for (int32_t j = 0; j < H1; j++)    { b1u_eff[j] = shr_trunc(b1_u[j], 5); b1g_eff[j] = shr_trunc(b1_g[j], 6); }
        for (int32_t c = 0; c < V_cls; c++) { bc_eff[c]  = shr_trunc(b_out_cls[c], 5); }

        int32_t n_th = (nb >= 2) ? 2 : 1;
        #pragma omp parallel for num_threads(2) schedule(static, 1)
        for (int32_t th = 0; th < n_th; th++) {
            int32_t *loc_A1ui  = t_A1ui[th];
            int32_t *loc_A1gi  = t_A1gi[th];
            int32_t *loc_A1ur  = t_A1ur[th];
            int32_t *loc_A1gr  = t_A1gr[th];
            int32_t *loc_Ab1u  = t_Ab1u[th];
            int32_t *loc_Ab1g  = t_Ab1g[th];
            int32_t *loc_Acls  = t_Acls[th];
            int32_t *loc_Abcls = t_Abcls[th];
            int32_t *loc_Awrd  = t_Awrd[th];
            int32_t *loc_Abwrd = t_Abwrd[th];
            int16_t *e1_ui     = t_e1ui[th];
            int16_t *e1_gi     = t_e1gi[th];
            int16_t *e1_ur     = t_e1ur[th];
            int16_t *e1_gr     = t_e1gr[th];
            int16_t *eb1_u     = t_eb1u[th];
            int16_t *eb1_g     = t_eb1g[th];
            uint8_t *loc_vis   = t_vis[th];

            uint8_t seen_flag[MAX_NIN_V27];
            int32_t seen_list[MAX_NIN_V27];
            memset(seen_flag, 0, (size_t)N_in);

            int32_t m1[MAX_H1_V27], u1_sum[MAX_H1_V27], a1_sum[MAX_H1_V27];
            int32_t in_u_acc[MAX_H1_V27], in_g_acc[MAX_H1_V27];
            int32_t alpha1[MAX_H1_V27], ud1_q8[MAX_H1_V27], gd1_q8[MAX_H1_V27], d1[MAX_H1_V27];
            uint8_t h1[MAX_H1_V27];
            int8_t  s1[MAX_H1_V27], s1_prev[MAX_H1_V27];
            int32_t sc_c[256], pr_c[256], err_c[256];
            int32_t sc_w[256], pr_w[256], err_w[256];
            int32_t act_in[32];

            for (int32_t bi = th; bi < nb; bi += n_th) {
                int32_t cid = chunk_order[b0 + bi];
                int32_t s0 = chunk_off[cid], s1_end = chunk_off[cid + 1];
                if (s1_end - s0 < 2) continue;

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

                    /* --- L1 Block-Diagonal Recurrent Forward (AVX2 int8!) --- */
                    memset(u1_sum, 0, (size_t)H1 * sizeof(int32_t));
                    memset(a1_sum, 0, (size_t)H1 * sizeof(int32_t));
                    if (rec_act) {
                        for (int32_t g = 0; g < n_groups; g++) {
                            int32_t base = g * Hg;
                            int32_t *u_dst = u1_sum + base;
                            int32_t *a_dst = a1_sum + base;
                            for (int32_t k = 0; k < Hg; k++) {
                                int32_t src = base + k;
                                const int8_t *wu = W1ur_i8 + (size_t)src * (size_t)Hg;
                                const int8_t *wg = W1gr_i8 + (size_t)src * (size_t)Hg;
                                if (s1_prev[src] > 0) {
                                    for (int32_t j = 0; j < Hg; j++) { u_dst[j] += (int32_t)wu[j]; a_dst[j] += (int32_t)wg[j]; }
                                } else {
                                    for (int32_t j = 0; j < Hg; j++) { u_dst[j] -= (int32_t)wu[j]; a_dst[j] -= (int32_t)wg[j]; }
                                }
                            }
                        }
                    }

                    memset(in_u_acc, 0, (size_t)H1 * sizeof(int32_t));
                    memset(in_g_acc, 0, (size_t)H1 * sizeof(int32_t));
                    for (int32_t a = 0; a < n_in; a++) {
                        int32_t f = act_in[a];
                        const int8_t *wu = W1ui_i8 + (size_t)f * (size_t)H1;
                        const int8_t *wg = W1gi_i8 + (size_t)f * (size_t)H1;
                        for (int32_t j = 0; j < H1; j++) { in_u_acc[j] += (int32_t)wu[j]; in_g_acc[j] += (int32_t)wg[j]; }
                    }

                    for (int32_t j = 0; j < H1; j++) {
                        int32_t r_u = (rec_u_sh >= 0) ? (u1_sum[j] << rec_u_sh) : shr_trunc(u1_sum[j], -rec_u_sh);
                        int32_t ur = b1u_eff[j] + r_u + (in_u_acc[j] << in_u_sh);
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

                    /* --- Forward-Only Q12 Int-eProp L1 Traces --- */
                    if (train_l1) {
                        for (int32_t s = 0; s < n_seen; s++) {
                            int32_t f = seen_list[s];
                            int16_t *eu = e1_ui + (size_t)f * (size_t)H1;
                            int16_t *eg = e1_gi + (size_t)f * (size_t)H1;
                            for (int32_t j = 0; j < H1; j++) {
                                int32_t al = alpha1[j];
                                eu[j] = (int16_t)shr4_round((int32_t)eu[j] * al);
                                eg[j] = (int16_t)shr4_round((int32_t)eg[j] * al);
                            }
                        }
                        if (rec_act) {
                            for (int32_t g = 0; g < n_groups; g++) {
                                int32_t base = g * Hg;
                                for (int32_t k = 0; k < Hg; k++) {
                                    int32_t src = base + k;
                                    int16_t *eu = e1_ur + (size_t)src * (size_t)Hg;
                                    int16_t *eg = e1_gr + (size_t)src * (size_t)Hg;
                                    if (s1_prev[src] > 0) {
                                        for (int32_t j = 0; j < Hg; j++) {
                                            int32_t al = alpha1[base + j];
                                            eu[j] = clamp_i16(shr4_round((int32_t)eu[j] * al) + (ud1_q8[base + j] << 3), -16384, 16384);
                                            eg[j] = clamp_i16(shr4_round((int32_t)eg[j] * al) + (gd1_q8[base + j] << 3), -16384, 16384);
                                        }
                                    } else {
                                        for (int32_t j = 0; j < Hg; j++) {
                                            int32_t al = alpha1[base + j];
                                            eu[j] = clamp_i16(shr4_round((int32_t)eu[j] * al) - (ud1_q8[base + j] << 3), -16384, 16384);
                                            eg[j] = clamp_i16(shr4_round((int32_t)eg[j] * al) - (gd1_q8[base + j] << 3), -16384, 16384);
                                        }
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
                            int16_t *eu = e1_ui + (size_t)f * (size_t)H1;
                            int16_t *eg = e1_gi + (size_t)f * (size_t)H1;
                            for (int32_t j = 0; j < H1; j++) {
                                eu[j] = clamp_i16((int32_t)eu[j] + (ud1_q8[j] << 4), -16384, 16384);
                                eg[j] = clamp_i16((int32_t)eg[j] + (gd1_q8[j] << 4), -16384, 16384);
                            }
                        }
                    }
                    rec_act = 1;

                    /* --- STAGE-1 RESIDUAL READOUT ON FROZEN v20 --- */
                    uint16_t y_tok = ids[t];
                    int32_t y_c = (int32_t)tok_to_cls[y_tok];
                    int32_t y_m = (int32_t)tok_to_loc[y_tok];

                    memset(sc_c, 0, (size_t)V_cls * sizeof(int32_t));
                    for (int32_t k = 0; k < H1; k++) {
                        const int8_t *wo = Wcls_i8 + (size_t)k * (size_t)V_cls;
                        if (s1[k] > 0) { for (int32_t c = 0; c < V_cls; c++) sc_c[c] += (int32_t)wo[c]; }
                        else           { for (int32_t c = 0; c < V_cls; c++) sc_c[c] -= (int32_t)wo[c]; }
                    }
                    const int16_t *bc = base_cls + (size_t)t * (size_t)V_cls;
                    if (out_cls_rsh > 0) {
                        for (int32_t c = 0; c < V_cls; c++) sc_c[c] = (int32_t)bc[c] + bc_eff[c] + shr_trunc(sc_c[c], out_cls_rsh);
                    } else {
                        for (int32_t c = 0; c < V_cls; c++) sc_c[c] = (int32_t)bc[c] + bc_eff[c] + sc_c[c];
                    }
                    int_boltzmann_q16(sc_c, V_cls, exp_lut, lut_len, pr_c);

                    for (int32_t c = 0; c < V_cls; c++) {
                        int32_t target_q = (c == y_c) ? 65536 : 0;
                        err_c[c] = shr4_round(target_q - pr_c[c]);
                    }

                    /* Accumulate Stage-1 Readout Gradients */
                    for (int32_t c = 0; c < V_cls; c++) loc_Abcls[c] += err_c[c];
                    for (int32_t k = 0; k < H1; k++) {
                        int32_t *ao = loc_Acls + (size_t)k * (size_t)V_cls;
                        if (s1[k] > 0) { for (int32_t c = 0; c < V_cls; c++) ao[c] += err_c[c]; }
                        else           { for (int32_t c = 0; c < V_cls; c++) ao[c] -= err_c[c]; }
                    }

                    /* --- STAGE-2 WITHIN-CLASS ENTITY READOUT ON FROZEN v20 --- */
                    uint16_t coff = cls_off[y_c];
                    int32_t Mc = (int32_t)(cls_off[y_c + 1] - coff);
                    int32_t do_s2 = (has_s2 && Mc > 1);
                    if (do_s2) {
                        loc_vis[y_c] = 1u;
                        memset(sc_w, 0, (size_t)Mc * sizeof(int32_t));
                        for (int32_t k = 0; k < H_s2; k++) {
                            const int8_t *ww = Wwrd_i8 + (size_t)k * (size_t)V_wrd + coff;
                            if (s1[s2_off + k] > 0) { for (int32_t m = 0; m < Mc; m++) sc_w[m] += (int32_t)ww[m]; }
                            else                    { for (int32_t m = 0; m < Mc; m++) sc_w[m] -= (int32_t)ww[m]; }
                        }
                        const int16_t *bw = base_wrd + wrd_off[t];
                        const int32_t *bwe = bw_eff + coff;
                        if (out_wrd_rsh > 0) {
                            for (int32_t m = 0; m < Mc; m++) sc_w[m] = (int32_t)bw[m] + bwe[m] + shr_trunc(sc_w[m], out_wrd_rsh);
                        } else {
                            for (int32_t m = 0; m < Mc; m++) sc_w[m] = (int32_t)bw[m] + bwe[m] + sc_w[m];
                        }
                        int_boltzmann_q16(sc_w, Mc, exp_lut, lut_len, pr_w);
                        for (int32_t m = 0; m < Mc; m++) {
                            int32_t target_q = (m == y_m) ? 65536 : 0;
                            err_w[m] = shr4_round(target_q - pr_w[m]);
                        }
                        int32_t *abw = loc_Abwrd + coff;
                        for (int32_t m = 0; m < Mc; m++) abw[m] += err_w[m];
                        for (int32_t k = 0; k < H_s2; k++) {
                            int32_t *aw = loc_Awrd + (size_t)k * (size_t)V_wrd + coff;
                            if (s1[s2_off + k] > 0) { for (int32_t m = 0; m < Mc; m++) aw[m] += err_w[m]; }
                            else                    { for (int32_t m = 0; m < Mc; m++) aw[m] -= err_w[m]; }
                        }
                    }

                    /* --- JOINT STAGE-1 + STAGE-2 TOP-DOWN Int-TP CREDIT INTO L1 --- */
                    if (train_l1) {
                        for (int32_t j = 0; j < H1; j++) {
                            const int8_t *wo_c = Wcls_i8 + (size_t)j * (size_t)V_cls;
                            int32_t acc_c = 0;
                            for (int32_t c = 0; c < V_cls; c++) acc_c += err_c[c] * (int32_t)wo_c[c];
                            int32_t acc = shr_trunc(acc_c, 7);
                            if (do_s2 && j >= s2_off) {
                                const int8_t *wo_w = Wwrd_i8 + (size_t)(j - s2_off) * (size_t)V_wrd + coff;
                                int32_t acc_w = 0;
                                for (int32_t m = 0; m < Mc; m++) acc_w += err_w[m] * (int32_t)wo_w[m];
                                acc += shr_trunc(acc_w, s2_cred_rsh);
                            }
                            acc = clamp_i32(acc, -1024, 1024);
                            d1[j] = binary_ste_gate(acc, m1[j], h1[j], margin_h);
                        }

                        /* Accumulate L1 Credit via Q12 Int-eProp Traces */
                        for (int32_t j = 0; j < H1; j++) {
                            int32_t dj = d1[j];
                            loc_Ab1u[j] += shr_trunc(dj * (int32_t)eb1_u[j], 6);
                            loc_Ab1g[j] += shr_trunc(dj * (int32_t)eb1_g[j], 6);
                        }
                        for (int32_t s = 0; s < n_seen; s++) {
                            int32_t f = seen_list[s];
                            int32_t *au = loc_A1ui + (size_t)f * (size_t)H1;
                            int32_t *ag = loc_A1gi + (size_t)f * (size_t)H1;
                            const int16_t *eu = e1_ui + (size_t)f * (size_t)H1;
                            const int16_t *eg = e1_gi + (size_t)f * (size_t)H1;
                            for (int32_t j = 0; j < H1; j++) {
                                int32_t dj = d1[j];
                                au[j] += shr_trunc(dj * (int32_t)eu[j], 6);
                                ag[j] += shr_trunc(dj * (int32_t)eg[j], 6);
                            }
                        }
                        for (int32_t g = 0; g < n_groups; g++) {
                            int32_t base = g * Hg;
                            for (int32_t k = 0; k < Hg; k++) {
                                int32_t src = base + k;
                                int32_t *au = loc_A1ur + (size_t)src * (size_t)Hg;
                                int32_t *ag = loc_A1gr + (size_t)src * (size_t)Hg;
                                const int16_t *eu = e1_ur + (size_t)src * (size_t)Hg;
                                const int16_t *eg = e1_gr + (size_t)src * (size_t)Hg;
                                for (int32_t j = 0; j < Hg; j++) {
                                    int32_t dj = d1[base + j];
                                    au[j] += shr_trunc(dj * (int32_t)eu[j], 6);
                                    ag[j] += shr_trunc(dj * (int32_t)eg[j], 6);
                                }
                            }
                        }
                    }
                }

                /* O(chunk_len) trace reset */
                for (int32_t s = 0; s < n_seen; s++) {
                    int32_t f = seen_list[s];
                    memset(e1_ui + (size_t)f * (size_t)H1, 0, (size_t)H1 * sizeof(int16_t));
                    memset(e1_gi + (size_t)f * (size_t)H1, 0, (size_t)H1 * sizeof(int16_t));
                    seen_flag[f] = 0u;
                }
                memset(e1_ur, 0, sz_rec * sizeof(int16_t));
                memset(e1_gr, 0, sz_rec * sizeof(int16_t));
            }
        }

        /* Deterministic reduction across threads + L1-Adam */
        for (int32_t th = 0; th < n_th; th++) {
            for (size_t i = 0; i < sz_cls; i++) { A_cls[i] += t_Acls[th][i]; t_Acls[th][i] = 0; }
            for (int32_t c = 0; c < V_cls; c++) { Ab_cls[c] += t_Abcls[th][c]; t_Abcls[th][c] = 0; }
            if (train_l1) {
                for (size_t i = 0; i < sz_in; i++) {
                    A1_ui[i] += t_A1ui[th][i]; t_A1ui[th][i] = 0;
                    A1_gi[i] += t_A1gi[th][i]; t_A1gi[th][i] = 0;
                }
                for (size_t i = 0; i < sz_rec; i++) {
                    A1_ur[i] += t_A1ur[th][i]; t_A1ur[th][i] = 0;
                    A1_gr[i] += t_A1gr[th][i]; t_A1gr[th][i] = 0;
                }
                for (int32_t j = 0; j < H1; j++) {
                    Ab1_u[j] += t_Ab1u[th][j]; t_Ab1u[th][j] = 0;
                    Ab1_g[j] += t_Ab1g[th][j]; t_Ab1g[th][j] = 0;
                }
            }
        }

        apply_int_l1adam_i16((int64_t)sz_cls, W_out_cls, A_cls, M_cls, V_cls_rms, step_cls, 64, wd_shift, 8128);
        apply_int_l1adam_i32((int64_t)V_cls, b_out_cls, Ab_cls, Mb_cls, Vb_cls_rms, step_cls, 64, 32768);
        if (train_l1) {
            apply_int_l1adam_i16((int64_t)sz_in,  W1_u_in,  A1_ui, M1_u_in,  V1_u_in,  step_w, 8, wd_shift, 8128);
            apply_int_l1adam_i16((int64_t)sz_rec, W1_u_rec, A1_ur, M1_u_rec, V1_u_rec, step_w, 8, wd_shift, 8128);
            apply_int_l1adam_i32((int64_t)H1,     b1_u,     Ab1_u, Mb1_u,    Vb1_u,    step_w >> 1, 8, 16384);
            apply_int_l1adam_i16((int64_t)sz_in,  W1_g_in,  A1_gi, M1_g_in,  V1_g_in,  step_g, 8, wd_shift, 8128);
            apply_int_l1adam_i16((int64_t)sz_rec, W1_g_rec, A1_gr, M1_g_rec, V1_g_rec, step_g, 8, wd_shift, 8128);
            apply_int_l1adam_i32((int64_t)H1,     b1_g,     Ab1_g, Mb1_g,    Vb1_g,    step_g, 8, 8192);
        }

        /* Sparse class-triggered L1-Adam for Stage-2 `W_out_wrd` (ZERO phantom decay on unvisited classes!) */
        if (has_s2) {
            uint8_t vis_any[256];
            for (int32_t c = 0; c < V_cls; c++) {
                uint8_t v = 0u;
                for (int32_t th = 0; th < n_th; th++) { v |= t_vis[th][c]; t_vis[th][c] = 0u; }
                vis_any[c] = v;
            }
            for (int32_t c = 0; c < V_cls; c++) {
                if (!vis_any[c]) continue;
                uint16_t coff = cls_off[c];
                int32_t Mc = (int32_t)(cls_off[c + 1] - coff);
                if (Mc <= 1) continue;
                for (int32_t th = 0; th < n_th; th++) {
                    int32_t *tb = t_Abwrd[th] + coff;
                    for (int32_t m = 0; m < Mc; m++) { Ab_wrd[coff + m] += tb[m]; tb[m] = 0; }
                }
                apply_int_l1adam_i32((int64_t)Mc, b_out_wrd + coff, Ab_wrd + coff, Mb_wrd + coff, Vb_wrd_rms + coff, step_wrd, 96, 32768);
                for (int32_t m = 0; m < Mc; m++) bw_eff[coff + m] = shr_trunc(b_out_wrd[coff + m], 5);

                for (int32_t k = 0; k < H_s2; k++) {
                    size_t row_off = (size_t)k * (size_t)V_wrd + coff;
                    int32_t *ar = A_wrd + row_off;
                    for (int32_t th = 0; th < n_th; th++) {
                        int32_t *tr = t_Awrd[th] + row_off;
                        for (int32_t m = 0; m < Mc; m++) { ar[m] += tr[m]; tr[m] = 0; }
                    }
                    apply_int_l1adam_i16((int64_t)Mc, W_out_wrd + row_off, ar, M_wrd + row_off, V_wrd_rms + row_off, step_wrd, 96, wd_shift_wrd, 8128);
                    const int16_t *ws = W_out_wrd + row_off;
                    int8_t *wd = Wwrd_i8 + row_off;
                    for (int32_t m = 0; m < Mc; m++) wd[m] = (int8_t)q6_to_i8(ws[m]);
                }
            }
        }
    }

    for (int th = 0; th < MAX_T; th++) {
        free(t_A1ui[th]); free(t_A1gi[th]); free(t_A1ur[th]); free(t_A1gr[th]);
        free(t_Ab1u[th]); free(t_Ab1g[th]); free(t_Acls[th]); free(t_Abcls[th]);
        free(t_Awrd[th]); free(t_Abwrd[th]);
        free(t_e1ui[th]); free(t_e1gi[th]); free(t_e1ur[th]); free(t_e1gr[th]);
        free(t_eb1u[th]); free(t_eb1g[th]);
    }
    free(bw_eff);
    free(W1ui_i8); free(W1gi_i8); free(W1ur_i8); free(W1gr_i8); free(Wcls_i8); free(Wwrd_i8);
    free(A1_ui); free(A1_gi); free(A1_ur); free(A1_gr); free(Ab1_u); free(Ab1_g);
    free(A_cls); free(Ab_cls); free(A_wrd); free(Ab_wrd);
}

/*
 * =======================================================================================
 * 3. BIT-EXACT INT8 CAUSAL STREAM INFERENCE FOR v27 (STAGE-1 + STAGE-2 DELTAS + s1 LOG!)
 * =======================================================================================
 */
void eval_v27_int8_stream_c(
    int32_t         N,
    const uint16_t *ids,
    const uint8_t  *reset_mask,
    const uint16_t *feat_table,
    const uint8_t  *tok_to_cls,
    const uint16_t *cls_off,
    const uint32_t *wrd_off,        /* NULL if out_delta_wrd==NULL, else [N + 1] uint32 */
    int32_t         K_in,
    int32_t         N_in,
    int32_t         V_cls,
    int32_t         V_wrd,
    int32_t         H1,
    int32_t         n_groups,
    int32_t         H_s2,
    int32_t         in_u_sh,
    int32_t         in_g_rsh,
    int32_t         rec_u_sh,
    int32_t         rec_g_rsh,
    int32_t         out_cls_rsh,
    int32_t         out_wrd_rsh,
    const int8_t   *W1ui_i8,  const int8_t *W1gi_i8,
    const int8_t   *W1ur_i8,  const int8_t *W1gr_i8,
    const int32_t  *b1_u,     const int32_t *b1_g,
    const int8_t   *Wcls_i8,  const int32_t *b_out_cls,
    const int8_t   *Wwrd_i8,  const int32_t *b_out_wrd,
    int32_t        *out_delta_cls,  /* [N * V_cls] int32 */
    int32_t        *out_delta_wrd,  /* NULL or [wrd_off[N]] int32 */
    int8_t         *out_s1,         /* NULL or [N * H1] int8 {-1, +1} */
    uint64_t       *out_l1_s1_ns
) {
    const int32_t Hg = H1 / n_groups;
    const int32_t s2_off = H1 - H_s2;
    int32_t m1[MAX_H1_V27], u1_sum[MAX_H1_V27], a1_sum[MAX_H1_V27], in_u[MAX_H1_V27], in_g[MAX_H1_V27];
    int8_t  s1[MAX_H1_V27], s1_prev[MAX_H1_V27];
    int32_t b1u_eff[MAX_H1_V27], b1g_eff[MAX_H1_V27], bc_eff[256];
    for (int32_t j = 0; j < H1; j++)    { b1u_eff[j] = shr_trunc(b1_u[j], 5); b1g_eff[j] = shr_trunc(b1_g[j], 6); }
    for (int32_t c = 0; c < V_cls; c++) { bc_eff[c]  = shr_trunc(b_out_cls[c], 5); }

    memset(out_delta_cls, 0, (size_t)V_cls * sizeof(int32_t));
    if (out_delta_wrd != NULL && wrd_off != NULL && wrd_off[1] > wrd_off[0]) {
        memset(out_delta_wrd + wrd_off[0], 0, (size_t)(wrd_off[1] - wrd_off[0]) * sizeof(int32_t));
    }
    if (out_s1 != NULL) memset(out_s1, 0, (size_t)H1 * sizeof(int8_t));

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
            for (int32_t g = 0; g < n_groups; g++) {
                int32_t base = g * Hg;
                int32_t *u_dst = u1_sum + base;
                int32_t *a_dst = a1_sum + base;
                for (int32_t k = 0; k < Hg; k++) {
                    int32_t src = base + k;
                    const int8_t *wu = W1ur_i8 + (size_t)src * (size_t)Hg;
                    const int8_t *wg = W1gr_i8 + (size_t)src * (size_t)Hg;
                    if (s1_prev[src] > 0) {
                        for (int32_t j = 0; j < Hg; j++) { u_dst[j] += (int32_t)wu[j]; a_dst[j] += (int32_t)wg[j]; }
                    } else {
                        for (int32_t j = 0; j < Hg; j++) { u_dst[j] -= (int32_t)wu[j]; a_dst[j] -= (int32_t)wg[j]; }
                    }
                }
            }
        }
        memset(in_u, 0, (size_t)H1 * sizeof(int32_t));
        memset(in_g, 0, (size_t)H1 * sizeof(int32_t));
        for (int32_t k = 0; k < K_in; k++) {
            uint16_t fid = ft[k];
            if (fid == 0xFFFFu || (int32_t)fid >= N_in) continue;
            const int8_t *wu = W1ui_i8 + (size_t)fid * (size_t)H1;
            const int8_t *wg = W1gi_i8 + (size_t)fid * (size_t)H1;
            for (int32_t j = 0; j < H1; j++) { in_u[j] += (int32_t)wu[j]; in_g[j] += (int32_t)wg[j]; }
        }
        for (int32_t j = 0; j < H1; j++) {
            int32_t r_u = (rec_u_sh >= 0) ? (u1_sum[j] << rec_u_sh) : shr_trunc(u1_sum[j], -rec_u_sh);
            int32_t ur = b1u_eff[j] + r_u + (in_u[j] << in_u_sh);
            int32_t ar = b1g_eff[j] + shr_trunc(a1_sum[j], rec_g_rsh) + (in_g_rsh > 0 ? shr_trunc(in_g[j], in_g_rsh) : in_g[j]);
            int32_t u = int_tanh_q8(ur);
            int32_t al = clamp_i32((ar + 64) >> 3, 0, 16);
            int32_t mn = shr4_round(al * m1[j] + (16 - al) * u);
            m1[j] = mn;
            s1[j] = (mn > 0) ? 1 : -1;
        }
        rec_act = 1;
        if (out_s1 != NULL) {
            memcpy(out_s1 + (size_t)t * (size_t)H1, s1, (size_t)H1 * sizeof(int8_t));
        }

        int32_t *dst_c = out_delta_cls + (size_t)t * (size_t)V_cls;
        memset(dst_c, 0, (size_t)V_cls * sizeof(int32_t));
        for (int32_t k = 0; k < H1; k++) {
            const int8_t *wo = Wcls_i8 + (size_t)k * (size_t)V_cls;
            if (s1[k] > 0) { for (int32_t c = 0; c < V_cls; c++) dst_c[c] += (int32_t)wo[c]; }
            else           { for (int32_t c = 0; c < V_cls; c++) dst_c[c] -= (int32_t)wo[c]; }
        }
        if (out_cls_rsh > 0) {
            for (int32_t c = 0; c < V_cls; c++) dst_c[c] = bc_eff[c] + shr_trunc(dst_c[c], out_cls_rsh);
        } else {
            for (int32_t c = 0; c < V_cls; c++) dst_c[c] = bc_eff[c] + dst_c[c];
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &ts1);
    if (out_l1_s1_ns != NULL) {
        *out_l1_s1_ns = (uint64_t)(ts1.tv_sec - ts0.tv_sec) * 1000000000ULL + (uint64_t)(ts1.tv_nsec - ts0.tv_nsec);
    }

    /* Stage-2 true-class delta for exact chain-rule BPB (uses saved s1; causal Top-6 timing is measured below!) */
    if (out_delta_wrd != NULL && wrd_off != NULL && H_s2 > 0 && Wwrd_i8 != NULL && out_s1 != NULL) {
        for (int32_t t = 1; t < N; t++) {
            int32_t y_c = (int32_t)tok_to_cls[ids[t]];
            uint16_t coff = cls_off[y_c];
            int32_t Mc = (int32_t)(cls_off[y_c + 1] - coff);
            int32_t *dst_w = out_delta_wrd + wrd_off[t];
            if (Mc <= 1) {
                if (Mc == 1) dst_w[0] = 0;
                continue;
            }
            memset(dst_w, 0, (size_t)Mc * sizeof(int32_t));
            const int8_t *s1_s2 = out_s1 + (size_t)t * (size_t)H1 + s2_off;
            for (int32_t k = 0; k < H_s2; k++) {
                const int8_t *ww = Wwrd_i8 + (size_t)k * (size_t)V_wrd + coff;
                if (s1_s2[k] > 0) { for (int32_t m = 0; m < Mc; m++) dst_w[m] += (int32_t)ww[m]; }
                else              { for (int32_t m = 0; m < Mc; m++) dst_w[m] -= (int32_t)ww[m]; }
            }
            if (out_wrd_rsh > 0) {
                for (int32_t m = 0; m < Mc; m++) dst_w[m] = shr_trunc(b_out_wrd[coff + m], 5) + shr_trunc(dst_w[m], out_wrd_rsh);
            } else {
                for (int32_t m = 0; m < Mc; m++) dst_w[m] = shr_trunc(b_out_wrd[coff + m], 5) + dst_w[m];
            }
        }
    }
}

/*
 * =======================================================================================
 * 4. FUSED CAUSAL TOP-6-CLASS STAGE-2 DECODE WITH JOINT v27 STAGE-1 + STAGE-2 STEERING!
 *    Measures exact incremental `out_s2_ns` for v27 Stage-2 steering across Top-6 classes!
 * =======================================================================================
 */
static inline uint32_t ht_lookup_v27(const uint64_t *ht_keys, const uint32_t *ht_vals, uint64_t ht_mask, uint64_t key) {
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

void eval_v27_fused_causal_top13_c(
    int32_t         N,
    int32_t         V,
    int32_t         C_cls,
    int32_t         K_wrd_max,
    int32_t         K_p2w_max,
    int32_t         E_max,
    int32_t         is_sparse,
    int32_t         use_attn,
    int32_t         H1,
    int32_t         H_s2,
    int32_t         out_wrd_rsh,
    const uint16_t *val_ids,
    const uint8_t  *mh_bits,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const uint16_t *cls_members,
    const int32_t  *tot_cls_scores,
    const int8_t   *s1_stream,      /* NULL if H_s2==0, else [N * H1] int8 */
    const int8_t   *Wwrd_i8,        /* NULL if H_s2==0, else [H_s2 * V] int8 */
    const int32_t  *b_out_wrd,      /* NULL if H_s2==0, else [V] int32 */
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
    int32_t        *out_top3_cnt,
    uint64_t       *out_s2_ns
) {
    int32_t top1 = 0, top3 = 0;
    int32_t sc_wrd[256], dw_buf[256];
    uint16_t mh_rows[24];
    int32_t lut_max = exp_lut_len - 1;
    const int32_t s2_off = H1 - H_s2;
    const int32_t has_s2 = (H_s2 > 0 && s1_stream != NULL && Wwrd_i8 != NULL && b_out_wrd != NULL);
    uint64_t s2_ns = 0ULL;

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

        int32_t n_mh = gather_mh_rows_v27(idx, val_ids, mh_bits, mh_rows);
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
                uint32_t wid = ht_lookup_v27(ht_keys, ht_vals, ht_mask, bkeys[j] | (uint64_t)(uint8_t)ck);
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
                uint32_t pid = ht_lookup_v27(ht2_keys, ht2_vals, ht2_mask, bkeys2[j] | (uint64_t)(uint8_t)ck);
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
                const uint8_t  *cnt_row = a_cnts + (size_t)idx * N_HEADS_V27;
                const uint16_t *tok_row = a_toks + (size_t)idx * (N_HEADS_V27 * ATTN_K_V27);
                const uint8_t  *wt_row  = a_wts  + (size_t)idx * (N_HEADS_V27 * ATTN_K_V27);
                for (int h = 0; h < N_HEADS_V27; h++) {
                    int32_t g = clamp_i32(w_attn_wrd[h] + (((int32_t)W_gate_wrd_i8[c1 * N_HEADS_V27 + h]) << 1), 0, attn_wrd_cap[h]);
                    uint8_t cnt = cnt_row[h];
                    if (cnt == 0 || g == 0) continue;
                    const uint16_t *ht = tok_row + h * ATTN_K_V27;
                    const uint8_t  *hw = wt_row  + h * ATTN_K_V27;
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

            /* --- Fuse v27 Stage-2 Within-Class Recurrent Entity Steering (timed!) --- */
            if (has_s2) {
                struct timespec a0, a1;
                clock_gettime(CLOCK_MONOTONIC, &a0);
                memset(dw_buf, 0, (size_t)Mc * sizeof(int32_t));
                const int8_t *s1_s2 = s1_stream + (size_t)idx * (size_t)H1 + s2_off;
                for (int32_t j = 0; j < H_s2; j++) {
                    const int8_t *ww = Wwrd_i8 + (size_t)j * (size_t)V + coff;
                    if (s1_s2[j] > 0) { for (int32_t m = 0; m < Mc; m++) dw_buf[m] += (int32_t)ww[m]; }
                    else              { for (int32_t m = 0; m < Mc; m++) dw_buf[m] -= (int32_t)ww[m]; }
                }
                if (out_wrd_rsh > 0) {
                    for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += shr_trunc(b_out_wrd[coff + m], 5) + shr_trunc(dw_buf[m], out_wrd_rsh);
                } else {
                    for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += shr_trunc(b_out_wrd[coff + m], 5) + dw_buf[m];
                }
                clock_gettime(CLOCK_MONOTONIC, &a1);
                s2_ns += (uint64_t)(a1.tv_sec - a0.tv_sec) * 1000000000ULL + (uint64_t)(a1.tv_nsec - a0.tv_nsec);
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
    if (out_s2_ns != NULL) *out_s2_ns = s2_ns;
}

/*
 * =======================================================================================
 * 5. LIVE CAUSAL SINGLE-STEP v20 + v27 JOINT STAGE-1 + STAGE-2 AUTOREGRESSIVE STEP!
 * =======================================================================================
 */
static inline int32_t pop128_v27(uint64_t a0, uint64_t a1) {
    return __builtin_popcountll(a0) + __builtin_popcountll(a1);
}

static inline int32_t dice_128_v27(uint64_t a0, uint64_t a1, int32_t pa,
                                   uint64_t b0, uint64_t b1, int32_t pb) {
    if (pa == 0 || pb == 0) return 0;
    int32_t ov = __builtin_popcountll(a0 & b0) + __builtin_popcountll(a1 & b1);
    if (ov == 0) return 0;
    return (ov << 8) / (pa + pb + 4);
}

static inline void insert_top8_v27(uint16_t *toks, int32_t *logits, int32_t *cnt, uint16_t tok, int32_t score) {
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
    if (n < ATTN_K_V27) {
        int32_t pos = n;
        while (pos > 0 && score > logits[pos - 1]) {
            logits[pos] = logits[pos - 1];
            toks[pos] = toks[pos - 1];
            pos--;
        }
        logits[pos] = score;
        toks[pos] = tok;
        *cnt = n + 1;
    } else if (score > logits[ATTN_K_V27 - 1]) {
        int32_t pos = ATTN_K_V27 - 1;
        while (pos > 0 && score > logits[pos - 1]) {
            logits[pos] = logits[pos - 1];
            toks[pos] = toks[pos - 1];
            pos--;
        }
        logits[pos] = score;
        toks[pos] = tok;
    }
}

static inline void normalize_attn_q8_v27(int32_t n, const int32_t *logits, uint8_t *out_wt,
                                         const int32_t *attn_lut, int32_t attn_lut_len) {
    if (n <= 0) return;
    if (n == 1) { out_wt[0] = 255; return; }
    int32_t mx = logits[0], lmax = attn_lut_len - 1;
    uint32_t qs[ATTN_K_V27];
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

static inline void step_v27_4head_attn(
    int32_t t, const uint16_t *ids, const uint8_t *tok_to_cls, const uint8_t *rare_tok,
    const uint64_t *sig_syn, const uint64_t *sig_doc, const uint64_t *q_next,
    uint64_t qdoc0, uint64_t qdoc1, int32_t qdoc_pop,
    const int32_t *attn_lut, int32_t attn_lut_len,
    uint16_t *out_toks, uint8_t *out_wts, uint8_t *out_cnts, uint8_t *out_acls
) {
    *out_acls = 255u;
    if (t < 3) { memset(out_cnts, 0, N_HEADS_V27); return; }
    uint16_t t1 = ids[t - 1], t2 = ids[t - 2];
    uint64_t t1_s0 = sig_syn[(size_t)t1 * 2], t1_s1 = sig_syn[(size_t)t1 * 2 + 1];
    int32_t  t1_sp = pop128_v27(t1_s0, t1_s1);
    uint64_t t2_s0 = sig_syn[(size_t)t2 * 2], t2_s1 = sig_syn[(size_t)t2 * 2 + 1];
    int32_t  t2_sp = pop128_v27(t2_s0, t2_s1);
    uint64_t qn0 = q_next[(size_t)t1 * 2], qn1 = q_next[(size_t)t1 * 2 + 1];
    int32_t  qn_p = pop128_v27(qn0, qn1);

    int32_t lo = t - ATTN_WIN_V27; if (lo < 1) lo = 1;
    uint16_t h_tok[N_HEADS_V27][ATTN_K_V27];
    int32_t  h_sc[N_HEADS_V27][ATTN_K_V27];
    int32_t  h_cnt[N_HEADS_V27] = {0, 0, 0, 0};

    for (int32_t j = t - 2; j >= lo; j--) {
        int32_t dist = t - j;
        int32_t rec = (dist <= 32) ? 24 : ((dist <= 96) ? 16 : ((dist <= 192) ? 8 : 0));
        uint16_t tok_j = ids[j];
        uint16_t nxt_j = ids[j + 1];
        if (tok_j == t1) {
            int32_t sc0 = 100 + rec;
            if (j >= 1 && ids[j - 1] == t2) sc0 += 48;
            insert_top8_v27(h_tok[0], h_sc[0], &h_cnt[0], nxt_j, sc0);
        }
        if (tok_j != t1 && t1_sp > 0) {
            uint64_t js0 = sig_syn[(size_t)tok_j * 2], js1 = sig_syn[(size_t)tok_j * 2 + 1];
            int32_t d1 = dice_128_v27(t1_s0, t1_s1, t1_sp, js0, js1, pop128_v27(js0, js1));
            if (d1 >= 34) {
                int32_t sc1 = d1 + (rec >> 1);
                if (j >= 1 && t2_sp > 0) {
                    uint16_t pj = ids[j - 1];
                    if (pj == t2) sc1 += 40;
                    else {
                        uint64_t p0 = sig_syn[(size_t)pj * 2], p1 = sig_syn[(size_t)pj * 2 + 1];
                        sc1 += dice_128_v27(t2_s0, t2_s1, t2_sp, p0, p1, pop128_v27(p0, p1)) >> 1;
                    }
                }
                insert_top8_v27(h_tok[1], h_sc[1], &h_cnt[1], nxt_j, sc1);
            }
        }
        if (tok_to_cls[tok_j] >= 24 && qn_p > 0) {
            uint64_t js0 = sig_syn[(size_t)tok_j * 2], js1 = sig_syn[(size_t)tok_j * 2 + 1];
            int32_t syn_m = dice_128_v27(qn0, qn1, qn_p, js0, js1, pop128_v27(js0, js1));
            if (syn_m >= 18) {
                int32_t doc_m = 0;
                if (qdoc_pop > 0) {
                    uint64_t jd0 = sig_doc[(size_t)tok_j * 2], jd1 = sig_doc[(size_t)tok_j * 2 + 1];
                    doc_m = dice_128_v27(qdoc0, qdoc1, qdoc_pop, jd0, jd1, pop128_v27(jd0, jd1));
                }
                insert_top8_v27(h_tok[2], h_sc[2], &h_cnt[2], tok_j, syn_m + doc_m + (rec >> 1));
            }
        }
        if (rare_tok[tok_j] && qdoc_pop > 0) {
            uint64_t jd0 = sig_doc[(size_t)tok_j * 2], jd1 = sig_doc[(size_t)tok_j * 2 + 1];
            int32_t doc_m = dice_128_v27(qdoc0, qdoc1, qdoc_pop, jd0, jd1, pop128_v27(jd0, jd1));
            if (doc_m >= 14) {
                int32_t syn_b = 0;
                if (qn_p > 0) {
                    uint64_t js0 = sig_syn[(size_t)tok_j * 2], js1 = sig_syn[(size_t)tok_j * 2 + 1];
                    syn_b = dice_128_v27(qn0, qn1, qn_p, js0, js1, pop128_v27(js0, js1)) >> 1;
                }
                insert_top8_v27(h_tok[3], h_sc[3], &h_cnt[3], tok_j, doc_m + syn_b + (rec >> 1));
            }
        }
    }
    for (int h = 0; h < N_HEADS_V27; h++) {
        out_cnts[h] = (uint8_t)h_cnt[h];
        if (h_cnt[h] > 0) {
            memcpy(out_toks + h * ATTN_K_V27, h_tok[h], (size_t)h_cnt[h] * sizeof(uint16_t));
            normalize_attn_q8_v27(h_cnt[h], h_sc[h], out_wts + h * ATTN_K_V27, attn_lut, attn_lut_len);
        }
    }
    if (h_cnt[0] > 0) *out_acls = tok_to_cls[h_tok[0][0]];
    else if (h_cnt[1] > 0) *out_acls = tok_to_cls[h_tok[1][0]];
}

uint16_t decode_next_v27_fused_int8(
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
    const int32_t  *ext_cls_delta,   /* NULL for pure v20, else [C_cls] */
    const int8_t   *ext_s1_s2,       /* NULL if H_s2==0, else [H_s2] live bipolar s1 latches */
    const int8_t   *Wwrd_i8,         /* NULL if H_s2==0, else [H_s2 * V] */
    const int32_t  *b_out_wrd,       /* NULL if H_s2==0, else [V] */
    int32_t         H_s2,
    int32_t         out_wrd_rsh,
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
    int32_t qdoc_pop = pop128_v27(qdoc0, qdoc1);

    uint16_t a_toks[N_HEADS_V27 * ATTN_K_V27];
    uint8_t  a_wts[N_HEADS_V27 * ATTN_K_V27];
    uint8_t  a_cnts[N_HEADS_V27];
    uint8_t  ac_live = 255u;
    step_v27_4head_attn(idx, ctx_ids, tok_to_cls, rare_tok, sig_syn, sig_doc, q_next,
                        qdoc0, qdoc1, qdoc_pop, attn_lut, attn_lut_len, a_toks, a_wts, a_cnts, &ac_live);

    int32_t sc_c[256];
    memcpy(sc_c, bias_cls, (size_t)C_cls * sizeof(int32_t));
    uint16_t mh_rows[24];
    int32_t n_mh = gather_mh_rows_v27(idx, ctx_ids, mh_bits, mh_rows);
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
    for (int h = 0; h < N_HEADS_V27; h++) {
        int32_t g = clamp_i32(w_attn_cls[h] + (((int32_t)W_gate_cls_i8[c1 * N_HEADS_V27 + h]) << 1), 0, attn_cls_cap[h]);
        uint8_t cnt = a_cnts[h];
        if (cnt == 0 || g == 0) continue;
        const uint16_t *ht = a_toks + h * ATTN_K_V27;
        const uint8_t  *hw = a_wts  + h * ATTN_K_V27;
        for (uint8_t i = 0; i < cnt; i++) sc_c[tok_to_cls[ht[i]]] += (g * (int32_t)hw[i]) >> 8;
    }

    /* Fuse live v27 Stage-1 recurrent residual */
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
    int32_t sc_wrd[256], dw_buf[256];
    const int32_t has_s2 = (H_s2 > 0 && ext_s1_s2 != NULL && Wwrd_i8 != NULL && b_out_wrd != NULL);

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
            uint32_t wid = ht_lookup_v27(ht_keys, ht_vals, ht_mask, wrd_bkeys[j] | (uint64_t)(uint8_t)ck);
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
            uint32_t pid = ht_lookup_v27(ht2_keys, ht2_vals, ht2_mask, p2w_bkeys[j] | (uint64_t)(uint8_t)ck);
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
        for (int h = 0; h < N_HEADS_V27; h++) {
            int32_t g = clamp_i32(w_attn_wrd[h] + (((int32_t)W_gate_wrd_i8[c1 * N_HEADS_V27 + h]) << 1), 0, attn_wrd_cap[h]);
            uint8_t cnt = a_cnts[h]; if (cnt == 0 || g == 0) continue;
            const uint16_t *ht = a_toks + h * ATTN_K_V27;
            const uint8_t  *hw = a_wts  + h * ATTN_K_V27;
            int32_t pk = (int32_t)hw[0]; if (pk <= 0) continue;
            for (uint8_t i = 0; i < cnt; i++) {
                if ((int32_t)tok_to_cls[ht[i]] == ck) {
                    int32_t w_rel = ((int32_t)hw[i] * 255) / pk;
                    sc_wrd[tok_to_loc[ht[i]]] += (g * w_rel) >> 8;
                }
            }
        }

        /* Fuse live v27 Stage-2 Within-Class Recurrent Entity Steering! */
        if (has_s2) {
            memset(dw_buf, 0, (size_t)Mc * sizeof(int32_t));
            for (int32_t j = 0; j < H_s2; j++) {
                const int8_t *ww = Wwrd_i8 + (size_t)j * (size_t)V + coff;
                if (ext_s1_s2[j] > 0) { for (int32_t m = 0; m < Mc; m++) dw_buf[m] += (int32_t)ww[m]; }
                else                  { for (int32_t m = 0; m < Mc; m++) dw_buf[m] -= (int32_t)ww[m]; }
            }
            if (out_wrd_rsh > 0) {
                for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += shr_trunc(b_out_wrd[coff + m], 5) + shr_trunc(dw_buf[m], out_wrd_rsh);
            } else {
                for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += shr_trunc(b_out_wrd[coff + m], 5) + dw_buf[m];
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
        uint64_t wtot = 0ULL;
        int32_t q_loc[256];
        for (int32_t m = 0; m < Mc; m++) {
            int32_t g = wm_max - sc_wrd[m]; if (g > lut_max) g = lut_max;
            q_loc[m] = exp_lut[g]; wtot += (uint64_t)(uint32_t)q_loc[m];
        }
        if (wtot == 0ULL) continue;
        for (int32_t m = 0; m < Mc; m++) {
            uint64_t jp = (p_cls_q * (((uint64_t)(uint32_t)q_loc[m]) << 16)) / wtot;
            if (jp > best_p[11]) {
                uint16_t tok_id = cls_members[coff + m];
                int pos = 11;
                while (pos > 0 && jp > best_p[pos - 1]) { best_p[pos] = best_p[pos - 1]; best_t[pos] = best_t[pos - 1]; pos--; }
                best_p[pos] = jp; best_t[pos] = tok_id;
            }
        }
    }

    if (top_k <= 1 || best_p[1] == 0ULL) return best_t[0];
    int32_t K = (top_k < 12) ? top_k : 12;
    uint64_t tot = 0ULL;
    uint64_t w[12];
    for (int32_t i = 0; i < K; i++) {
        uint64_t p = best_p[i] >> 12;
        w[i] = p * p;
        tot += w[i];
    }
    if (tot == 0ULL) return best_t[0];
    uint64_t r = xorshift64star(rng_state) % tot;
    uint64_t acc = 0ULL;
    for (int32_t i = 0; i < K; i++) {
        acc += w[i];
        if (r < acc) return best_t[i];
    }
    return best_t[0];
}
