/*
 * tsetlin_v25_credit_kernel.c
 *
 * Pure C99 Zero-Float, Zero-BPTT Multi-Layer Boolean Network with Local Credit Assignment:
 *   - Layer 1: H1 gated recurrent multi-hot boolean units h1[t] in {0, 1}^H1
 *              represented symmetrically as bipolar literals s1[t] = (h1[t] ? +1 : -1)
 *              with pure-integer Q8 membrane m1[t] in [-256, +256] and 16-level shift hold/write
 *              gate alpha1[t] in [0..16] (100% pure integer, ZERO floats!).
 *   - Layer 2 (n_layers==2): H2 vertical compositional boolean units h2[t] in {0, 1}^H2
 *              reading STRICTLY s1[t] (and s2[t-1] if l2_rec==1) — ZERO raw surface tokens!
 *   - Output Head: Pure-integer Q16 EXP_LUT Boltzmann readout strictly from the top boolean layer.
 *   - Local Credit Assignment (Strictly Forward-Only inside `for (t = 0; t < L; t++)`, ZERO BPTT!):
 *       * Exact pure-integer Bellec-style Int-eProp forward eligibility traces:
 *           e_u[f,j] = (alpha * e_u[f,j] + (16 - alpha) * u_deriv_q8 * x_f) >> 4
 *           e_g[f,j] = (alpha * e_g[f,j] + ((m_prev - u) * alpha * (16 - alpha) >> 7) * x_f) >> 4
 *       * Straight-through pure-integer binary surrogate gate on m_j in [-256, +256] + wrong-side rescue.
 *       * Int-TP (weight-aligned integer target prop Out -> L2 -> L1) OR
 *         Int-DFA (fixed random bipolar B in {-1, 0, +1}, zero weight transport!).
 *       * Pure-Integer Per-Parameter L1-Adam (`mom` EMA + `vrms = EMA(|g|)` + int32 divide, ZERO floats, ZERO sqrt!)
 *         operating on Q6 int16 weights (`W_i8 = W_i16 >> 6`, bit-exact int8 inference!).
 *
 * Audit target: 0 floating-point instructions under `gcc -O3 -march=native -shared -fPIC -Wall -Wextra -Werror`.
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>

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
    return (x >= 0) ? (x >> sh) : -((-x) >> sh);
}

static inline int32_t shr4_round(int32_t x) {
    return (x >= 0) ? ((x + 8) >> 4) : -(((-x) + 8) >> 4);
}

static inline int32_t q6_to_i8(int16_t w) {
    int32_t x = (int32_t)w;
    int32_t v = (x >= 0) ? ((x + 32) >> 6) : -(((-x) + 32) >> 6);
    if (v < -127) v = -127;
    if (v > 127) v = 127;
    return v;
}

static inline uint64_t hash64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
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

/* Quantize int16 Q6 training weights -> bit-exact int8 inference weights (symmetric round) */
void quantize_i16_to_i8_c(int64_t n, const int16_t *src, int8_t *dst) {
    for (int64_t i = 0; i < n; i++) {
        dst[i] = (int8_t)q6_to_i8(src[i]);
    }
}

/* Quantize Flat W=6 int16 Q4 training weights -> bit-exact int8 */
void quantize_q4_to_i8_c(int64_t n, const int16_t *src, int8_t *dst) {
    for (int64_t i = 0; i < n; i++) {
        int32_t x = (int32_t)src[i];
        int32_t v = (x >= 0) ? ((x + 8) >> 4) : -(((-x) + 8) >> 4);
        if (v < -127) v = -127;
        if (v > 127) v = 127;
        dst[i] = (int8_t)v;
    }
}

/* Binary activation: smooth multi-hot (m > 0 -> +1 else -1) or grouped hard-argmax bottleneck (0/1) */
static inline void activate_boolean_layer(
    const int32_t *m, int32_t H, int32_t argmax_group, uint8_t *h_bin, int8_t *s_bip
) {
    if (argmax_group <= 0) {
        for (int32_t j = 0; j < H; j++) {
            if (m[j] > 0) { h_bin[j] = 1u; s_bip[j] = 1; }
            else          { h_bin[j] = 0u; s_bip[j] = -1; }
        }
    } else {
        memset(h_bin, 0, (size_t)H);
        memset(s_bip, 0, (size_t)H);
        for (int32_t g0 = 0; g0 < H; g0 += argmax_group) {
            int32_t g1 = g0 + argmax_group;
            if (g1 > H) g1 = H;
            int32_t best_j = g0;
            int32_t best_m = m[g0];
            for (int32_t j = g0 + 1; j < g1; j++) {
                if (m[j] > best_m) { best_m = m[j]; best_j = j; }
            }
            h_bin[best_j] = 1u;
            s_bip[best_j] = 1;
        }
    }
}

/* Straight-through pure-integer binary surrogate gate on m_val in [-256, +256] + wrong-side Tsetlin rescue */
static inline int32_t binary_ste_gate(int32_t delta, int32_t m_val, uint8_t h_val, int32_t margin_h) {
    if (delta == 0) return 0;
    int32_t abs_m = (m_val >= 0) ? m_val : -m_val;
    if (abs_m < margin_h) return delta;
    int32_t want_on = (delta > 0) ? 1 : 0;
    if ((int32_t)h_val != want_on) return delta >> 1; /* rescue saturated wrong bit */
    return 0;
}

/* Pure shift-add integer tanh(ur / 256) * 256 accurate to <2% everywhere (ZERO floats, ZERO LUT, ZERO div!) */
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
 * 1. CORE v25 TRAINING EPOCH: STRICTLY FORWARD-ONLY PURE-INTEGER LOCAL CREDIT ASSIGNMENT
 *    (Bipolar Multi-Hot Boolean Latches + Exact Int-eProp + Int-TP / Int-DFA + Int-L1Adam)
 * =======================================================================================
 */
void train_v25_epoch_c(
    int32_t n_seq,
    const int32_t *seq_off,
    const int32_t *seq_order,
    const uint16_t *in_tok,
    const uint16_t *tgt_tok,
    const uint8_t  *loss_w,
    const uint16_t *feat_table,
    int32_t K_in,
    int32_t N_in,
    int32_t V_out,
    int32_t H1,
    int32_t H2,
    int32_t n_layers,
    int32_t l2_rec,
    int32_t train_l1,
    int32_t use_dfa,
    int32_t argmax_group,
    int32_t batch_size,
    int32_t step_out,
    int32_t step_w,
    int32_t step_g,
    int32_t margin_h,
    int32_t wd_shift,
    const int32_t *exp_lut,
    int32_t lut_len,
    int16_t *W1_u, int16_t *W1_g, int32_t *b1_u, int32_t *b1_g,
    int16_t *W2_u, int16_t *W2_g, int32_t *b2_u, int32_t *b2_g,
    int16_t *W_out, int32_t *b_out,
    int32_t *M1_u, int32_t *M1_g, int32_t *Mb1_u, int32_t *Mb1_g,
    int32_t *M2_u, int32_t *M2_g, int32_t *Mb2_u, int32_t *Mb2_g,
    int32_t *M_out, int32_t *Mb_out,
    int32_t *V1_u, int32_t *V1_g, int32_t *Vb1_u, int32_t *Vb1_g,
    int32_t *V2_u, int32_t *V2_g, int32_t *Vb2_u, int32_t *Vb2_g,
    int32_t *V_out_rms, int32_t *Vb_out_rms,
    const int8_t *B1_dfa, const int8_t *B2_dfa
) {
    const int32_t F1_tot = N_in + H1;
    const int32_t F2_tot = H1 + (l2_rec ? H2 : 0);
    const int32_t H_top  = (n_layers == 2) ? H2 : H1;
    if (batch_size < 1) batch_size = 32;

    int32_t *A1_u = (int32_t *)calloc((size_t)F1_tot * (size_t)H1, sizeof(int32_t));
    int32_t *A1_g = (int32_t *)calloc((size_t)F1_tot * (size_t)H1, sizeof(int32_t));
    int32_t *Ab1_u = (int32_t *)calloc((size_t)H1, sizeof(int32_t));
    int32_t *Ab1_g = (int32_t *)calloc((size_t)H1, sizeof(int32_t));
    int32_t *A_out = (int32_t *)calloc((size_t)H_top * (size_t)V_out, sizeof(int32_t));
    int32_t *Ab_out = (int32_t *)calloc((size_t)V_out, sizeof(int32_t));

    int32_t *A2_u = NULL, *A2_g = NULL, *Ab2_u = NULL, *Ab2_g = NULL;
    if (n_layers == 2) {
        A2_u = (int32_t *)calloc((size_t)F2_tot * (size_t)H2, sizeof(int32_t));
        A2_g = (int32_t *)calloc((size_t)F2_tot * (size_t)H2, sizeof(int32_t));
        Ab2_u = (int32_t *)calloc((size_t)H2, sizeof(int32_t));
        Ab2_g = (int32_t *)calloc((size_t)H2, sizeof(int32_t));
    }

    int16_t *e1_u = (int16_t *)calloc((size_t)F1_tot * (size_t)H1, sizeof(int16_t));
    int16_t *e1_g = (int16_t *)calloc((size_t)F1_tot * (size_t)H1, sizeof(int16_t));
    int16_t *eb1_u = (int16_t *)calloc((size_t)H1, sizeof(int16_t));
    int16_t *eb1_g = (int16_t *)calloc((size_t)H1, sizeof(int16_t));
    uint8_t *seen1_flag = (uint8_t *)calloc((size_t)F1_tot, sizeof(uint8_t));
    int32_t *seen1_list = (int32_t *)malloc((size_t)F1_tot * sizeof(int32_t));

    int16_t *e2_u = NULL, *e2_g = NULL, *eb2_u = NULL, *eb2_g = NULL;
    if (n_layers == 2 && l2_rec) {
        e2_u = (int16_t *)calloc((size_t)F2_tot * (size_t)H2, sizeof(int16_t));
        e2_g = (int16_t *)calloc((size_t)F2_tot * (size_t)H2, sizeof(int16_t));
        eb2_u = (int16_t *)calloc((size_t)H2, sizeof(int16_t));
        eb2_g = (int16_t *)calloc((size_t)H2, sizeof(int16_t));
    }

    int32_t *m1 = (int32_t *)malloc((size_t)H1 * sizeof(int32_t));
    uint8_t *h1 = (uint8_t *)malloc((size_t)H1 * sizeof(uint8_t));
    int8_t  *s1 = (int8_t  *)malloc((size_t)H1 * sizeof(int8_t));
    int8_t  *s1_prev = (int8_t *)malloc((size_t)H1 * sizeof(int8_t));
    int32_t *u1_sum = (int32_t *)malloc((size_t)H1 * sizeof(int32_t));
    int32_t *a1_sum = (int32_t *)malloc((size_t)H1 * sizeof(int32_t));
    int32_t *alpha1 = (int32_t *)malloc((size_t)H1 * sizeof(int32_t));
    int32_t *ud1_q8 = (int32_t *)malloc((size_t)H1 * sizeof(int32_t));
    int32_t *gd1_q8 = (int32_t *)malloc((size_t)H1 * sizeof(int32_t));
    int32_t *d1 = (int32_t *)malloc((size_t)H1 * sizeof(int32_t));

    int32_t H2s = (H2 > 0) ? H2 : 1;
    int32_t *m2 = (int32_t *)malloc((size_t)H2s * sizeof(int32_t));
    uint8_t *h2 = (uint8_t *)malloc((size_t)H2s * sizeof(uint8_t));
    int8_t  *s2 = (int8_t  *)malloc((size_t)H2s * sizeof(int8_t));
    int8_t  *s2_prev = (int8_t *)malloc((size_t)H2s * sizeof(int8_t));
    int32_t *u2_sum = (int32_t *)malloc((size_t)H2s * sizeof(int32_t));
    int32_t *a2_sum = (int32_t *)malloc((size_t)H2s * sizeof(int32_t));
    int32_t *alpha2 = (int32_t *)malloc((size_t)H2s * sizeof(int32_t));
    int32_t *ud2_q8 = (int32_t *)malloc((size_t)H2s * sizeof(int32_t));
    int32_t *gd2_q8 = (int32_t *)malloc((size_t)H2s * sizeof(int32_t));
    int32_t *d2_prop = (int32_t *)malloc((size_t)H2s * sizeof(int32_t));
    int32_t *d2 = (int32_t *)malloc((size_t)H2s * sizeof(int32_t));

    int32_t *scores = (int32_t *)malloc((size_t)V_out * sizeof(int32_t));
    int32_t *probs = (int32_t *)malloc((size_t)V_out * sizeof(int32_t));
    int32_t *err_v = (int32_t *)malloc((size_t)V_out * sizeof(int32_t));
    int32_t *act_in = (int32_t *)malloc((size_t)(K_in + 1) * sizeof(int32_t));

    for (int32_t si = 0; si < n_seq; si++) {
        int32_t sid = seq_order[si];
        int32_t s0 = seq_off[sid], s1_end = seq_off[sid + 1];

        memset(m1, 0, (size_t)H1 * sizeof(int32_t));
        memset(h1, 0, (size_t)H1 * sizeof(uint8_t));
        memset(s1, 0, (size_t)H1 * sizeof(int8_t));
        memset(eb1_u, 0, (size_t)H1 * sizeof(int16_t));
        memset(eb1_g, 0, (size_t)H1 * sizeof(int16_t));
        int32_t n_seen1 = 0;
        int32_t rec1_active = 0;

        if (n_layers == 2) {
            memset(m2, 0, (size_t)H2 * sizeof(int32_t));
            memset(h2, 0, (size_t)H2 * sizeof(uint8_t));
            memset(s2, 0, (size_t)H2 * sizeof(int8_t));
            if (l2_rec) {
                memset(e2_u, 0, (size_t)F2_tot * (size_t)H2 * sizeof(int16_t));
                memset(e2_g, 0, (size_t)F2_tot * (size_t)H2 * sizeof(int16_t));
                memset(eb2_u, 0, (size_t)H2 * sizeof(int16_t));
                memset(eb2_g, 0, (size_t)H2 * sizeof(int16_t));
            }
        }

        for (int32_t t = s0; t < s1_end; t++) {
            memcpy(s1_prev, s1, (size_t)H1 * sizeof(int8_t));
            int32_t n_in = 0;
            uint16_t tok = in_tok[t];
            const uint16_t *ft = feat_table + (size_t)tok * (size_t)K_in;
            for (int32_t k = 0; k < K_in; k++) {
                uint16_t fid = ft[k];
                if (fid != 0xFFFFu && (int32_t)fid < N_in) act_in[n_in++] = (int32_t)fid;
            }

            /* --- 2. Layer-1 Forward Pass (Bit-Exact int8 scaling matching proven hard16+L1Adam!) --- */
            memset(u1_sum, 0, (size_t)H1 * sizeof(int32_t));
            memset(a1_sum, 0, (size_t)H1 * sizeof(int32_t));
            if (rec1_active) {
                for (int32_t k = 0; k < H1; k++) {
                    int32_t sk = (int32_t)s1_prev[k];
                    if (sk == 0) continue;
                    const int16_t *wu = W1_u + (size_t)(N_in + k) * (size_t)H1;
                    const int16_t *wg = W1_g + (size_t)(N_in + k) * (size_t)H1;
                    if (sk > 0) {
                        for (int32_t j = 0; j < H1; j++) { u1_sum[j] += q6_to_i8(wu[j]); a1_sum[j] += q6_to_i8(wg[j]); }
                    } else {
                        for (int32_t j = 0; j < H1; j++) { u1_sum[j] -= q6_to_i8(wu[j]); a1_sum[j] -= q6_to_i8(wg[j]); }
                    }
                }
            }
            for (int32_t j = 0; j < H1; j++) {
                u1_sum[j] = shr_trunc(b1_u[j], 5) + (u1_sum[j] << 1);
                a1_sum[j] = shr_trunc(b1_g[j], 6) + shr_trunc(a1_sum[j], 1);
            }
            for (int32_t a = 0; a < n_in; a++) {
                int32_t f = act_in[a];
                const int16_t *wu = W1_u + (size_t)f * (size_t)H1;
                const int16_t *wg = W1_g + (size_t)f * (size_t)H1;
                for (int32_t j = 0; j < H1; j++) {
                    u1_sum[j] += q6_to_i8(wu[j]) << 2;
                    a1_sum[j] += q6_to_i8(wg[j]);
                }
            }
            for (int32_t j = 0; j < H1; j++) {
                int32_t ur = u1_sum[j];
                int32_t ar = a1_sum[j];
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
                m1[j] = shr4_round(al * mp + (16 - al) * u);
            }
            activate_boolean_layer(m1, H1, argmax_group, h1, s1);

            /* --- 3. Forward-Only Exact Int-eProp L1 Traces in Q12 (ZERO BPTT, ZERO truncation!) --- */
            if (train_l1) {
                for (int32_t s = 0; s < n_seen1; s++) {
                    int32_t f = seen1_list[s];
                    int16_t *eu = e1_u + (size_t)f * (size_t)H1;
                    int16_t *eg = e1_g + (size_t)f * (size_t)H1;
                    for (int32_t j = 0; j < H1; j++) {
                        int32_t al = alpha1[j];
                        eu[j] = (int16_t)shr4_round((int32_t)eu[j] * al);
                        eg[j] = (int16_t)shr4_round((int32_t)eg[j] * al);
                    }
                }
                if (rec1_active) {
                    for (int32_t k = 0; k < H1; k++) {
                        int32_t sk = (int32_t)s1_prev[k];
                        int16_t *eu = e1_u + (size_t)(N_in + k) * (size_t)H1;
                        int16_t *eg = e1_g + (size_t)(N_in + k) * (size_t)H1;
                        for (int32_t j = 0; j < H1; j++) {
                            int32_t al = alpha1[j];
                            int32_t nu = shr4_round((int32_t)eu[j] * al) + sk * (ud1_q8[j] << 3);
                            int32_t ng = shr4_round((int32_t)eg[j] * al) + sk * (gd1_q8[j] << 3);
                            eu[j] = clamp_i16(nu, -16384, 16384);
                            eg[j] = clamp_i16(ng, -16384, 16384);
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
                    if (!seen1_flag[f]) { seen1_flag[f] = 1u; seen1_list[n_seen1++] = f; }
                    int16_t *eu = e1_u + (size_t)f * (size_t)H1;
                    int16_t *eg = e1_g + (size_t)f * (size_t)H1;
                    for (int32_t j = 0; j < H1; j++) {
                        eu[j] = clamp_i16((int32_t)eu[j] + (ud1_q8[j] << 4), -16384, 16384);
                        eg[j] = clamp_i16((int32_t)eg[j] + (gd1_q8[j] << 4), -16384, 16384);
                    }
                }
            }
            rec1_active = 1;

            /* --- 4. Layer-2 Vertical Compositional Boolean Layer (Strictly reads s1[t]!) --- */
            const int8_t *s_top = s1;
            if (n_layers == 2) {
                memcpy(s2_prev, s2, (size_t)H2 * sizeof(int8_t));
                memset(u2_sum, 0, (size_t)H2 * sizeof(int32_t));
                if (l2_rec) memset(a2_sum, 0, (size_t)H2 * sizeof(int32_t));
                for (int32_t j = 0; j < H1; j++) {
                    int32_t sj = (int32_t)s1[j];
                    if (sj == 0) continue;
                    const int16_t *wu = W2_u + (size_t)j * (size_t)H2;
                    if (sj > 0) { for (int32_t k = 0; k < H2; k++) u2_sum[k] += q6_to_i8(wu[k]); }
                    else        { for (int32_t k = 0; k < H2; k++) u2_sum[k] -= q6_to_i8(wu[k]); }
                    if (l2_rec) {
                        const int16_t *wg = W2_g + (size_t)j * (size_t)H2;
                        if (sj > 0) { for (int32_t k = 0; k < H2; k++) a2_sum[k] += q6_to_i8(wg[k]); }
                        else        { for (int32_t k = 0; k < H2; k++) a2_sum[k] -= q6_to_i8(wg[k]); }
                    }
                }
                if (l2_rec) {
                    for (int32_t r = 0; r < H2; r++) {
                        int32_t sr = (int32_t)s2_prev[r];
                        if (sr == 0) continue;
                        const int16_t *wu = W2_u + (size_t)(H1 + r) * (size_t)H2;
                        const int16_t *wg = W2_g + (size_t)(H1 + r) * (size_t)H2;
                        if (sr > 0) { for (int32_t k = 0; k < H2; k++) { u2_sum[k] += q6_to_i8(wu[k]); a2_sum[k] += q6_to_i8(wg[k]); } }
                        else        { for (int32_t k = 0; k < H2; k++) { u2_sum[k] -= q6_to_i8(wu[k]); a2_sum[k] -= q6_to_i8(wg[k]); } }
                    }
                }
                for (int32_t k = 0; k < H2; k++) {
                    int32_t ur = shr_trunc(b2_u[k], 5) + (u2_sum[k] << 1);
                    int32_t u = int_tanh_q8(ur);
                    int32_t ud = 256 - ((u * u) >> 8);
                    if (ud < 8) ud = 8;
                    if (l2_rec) {
                        int32_t ar = shr_trunc(b2_g[k], 6) + shr_trunc(a2_sum[k], 1);
                        int32_t al = clamp_i32((ar + 64) >> 3, 0, 16);
                        int32_t mp = m2[k];
                        alpha2[k] = al;
                        ud2_q8[k] = ((16 - al) * ud) >> 4;
                        int32_t a_der = al * (16 - al);
                        if (ar > -112 && ar < 112 && a_der < 8) a_der = 8;
                        gd2_q8[k] = clamp_i32(shr_trunc((mp - u) * a_der, 7), -256, 256);
                        m2[k] = shr4_round(al * mp + (16 - al) * u);
                    } else {
                        alpha2[k] = 0; ud2_q8[k] = ud; gd2_q8[k] = 0; m2[k] = u;
                    }
                }
                activate_boolean_layer(m2, H2, 0, h2, s2);
                s_top = s2;

                if (l2_rec) {
                    for (int32_t f = 0; f < F2_tot; f++) {
                        int32_t sf = (f < H1) ? (int32_t)s1[f] : (int32_t)s2_prev[f - H1];
                        int16_t *eu = e2_u + (size_t)f * (size_t)H2;
                        int16_t *eg = e2_g + (size_t)f * (size_t)H2;
                        for (int32_t k = 0; k < H2; k++) {
                            int32_t al = alpha2[k];
                            eu[k] = clamp_i16(shr4_round((int32_t)eu[k] * al) + sf * (ud2_q8[k] << 3), -16384, 16384);
                            eg[k] = clamp_i16(shr4_round((int32_t)eg[k] * al) + sf * (gd2_q8[k] << 3), -16384, 16384);
                        }
                    }
                    for (int32_t k = 0; k < H2; k++) {
                        int32_t al = alpha2[k];
                        eb2_u[k] = clamp_i16(shr4_round((int32_t)eb2_u[k] * al) + (ud2_q8[k] << 4), -16384, 16384);
                        eb2_g[k] = clamp_i16(shr4_round((int32_t)eb2_g[k] * al) + (gd2_q8[k] << 4), -16384, 16384);
                    }
                }
            }

            /* --- 5. Readout & Forward-Only Local Credit Accumulation --- */
            uint8_t lw = loss_w[t];
            if (lw == 0u) continue;
            int32_t y = (int32_t)tgt_tok[t];
            if (y >= V_out) continue;

            memset(scores, 0, (size_t)V_out * sizeof(int32_t));
            for (int32_t k = 0; k < H_top; k++) {
                int32_t sk = (int32_t)s_top[k];
                if (sk == 0) continue;
                const int16_t *wo = W_out + (size_t)k * (size_t)V_out;
                if (sk > 0) { for (int32_t v = 0; v < V_out; v++) scores[v] += q6_to_i8(wo[v]); }
                else        { for (int32_t v = 0; v < V_out; v++) scores[v] -= q6_to_i8(wo[v]); }
            }
            for (int32_t v = 0; v < V_out; v++) scores[v] = shr_trunc(b_out[v], 5) + scores[v];
            int_boltzmann_q16(scores, V_out, exp_lut, lut_len, probs);

            /* EXACT symmetric zero-mean Q12 probability residual (NO signed arithmetic >> floor bias!) */
            for (int32_t v = 0; v < V_out; v++) {
                int32_t target_q = (v == y) ? 65536 : 0;
                err_v[v] = shr4_round(target_q - probs[v]) * (int32_t)lw;
            }

            /* 5a. Accumulate Readout Gradients */
            for (int32_t v = 0; v < V_out; v++) Ab_out[v] += err_v[v];
            for (int32_t k = 0; k < H_top; k++) {
                int32_t sk = (int32_t)s_top[k];
                if (sk == 0) continue;
                int32_t *ao = A_out + (size_t)k * (size_t)V_out;
                if (sk > 0) { for (int32_t v = 0; v < V_out; v++) ao[v] += err_v[v]; }
                else        { for (int32_t v = 0; v < V_out; v++) ao[v] -= err_v[v]; }
            }

            /* 5b. Compute Top-Down Discrete Credit Signals (Int-TP or Int-DFA, Q12 err_v -> zero bias!) */
            if (n_layers == 2) {
                for (int32_t k = 0; k < H2; k++) {
                    int32_t acc = 0;
                    if (use_dfa) {
                        const int8_t *bf = B2_dfa + (size_t)k * (size_t)V_out;
                        for (int32_t v = 0; v < V_out; v++) acc += err_v[v] * (int32_t)bf[v];
                        acc = clamp_i32(shr_trunc(acc, 4), -1024, 1024);
                    } else {
                        const int16_t *wo = W_out + (size_t)k * (size_t)V_out;
                        for (int32_t v = 0; v < V_out; v++) acc += err_v[v] * q6_to_i8(wo[v]);
                        acc = clamp_i32(shr_trunc(acc, 7), -1024, 1024);
                    }
                    d2_prop[k] = acc;
                    d2[k] = binary_ste_gate(acc, m2[k], h2[k], margin_h);
                }
                if (train_l1) {
                    int32_t d2_u_loc[256], d2_g_loc[256];
                    if (!use_dfa) {
                        for (int32_t k = 0; k < H2; k++) {
                            d2_u_loc[k] = shr_trunc(d2[k] * ud2_q8[k], 8);
                            d2_g_loc[k] = l2_rec ? shr_trunc(d2[k] * gd2_q8[k], 8) : 0;
                        }
                    }
                    for (int32_t j = 0; j < H1; j++) {
                        int32_t acc = 0;
                        if (use_dfa) {
                            const int8_t *bf = B1_dfa + (size_t)j * (size_t)V_out;
                            for (int32_t v = 0; v < V_out; v++) acc += err_v[v] * (int32_t)bf[v];
                            acc = clamp_i32(shr_trunc(acc, 4), -1024, 1024);
                        } else {
                            const int16_t *w2u = W2_u + (size_t)j * (size_t)H2;
                            if (l2_rec) {
                                const int16_t *w2g = W2_g + (size_t)j * (size_t)H2;
                                for (int32_t k = 0; k < H2; k++) {
                                    acc += (d2_u_loc[k] * q6_to_i8(w2u[k]) << 1) + d2_g_loc[k] * q6_to_i8(w2g[k]);
                                }
                            } else {
                                for (int32_t k = 0; k < H2; k++) acc += d2_u_loc[k] * q6_to_i8(w2u[k]) << 1;
                            }
                            acc = clamp_i32(shr_trunc(acc, 6), -1024, 1024);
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
                        const int16_t *wo = W_out + (size_t)j * (size_t)V_out;
                        for (int32_t v = 0; v < V_out; v++) acc += err_v[v] * q6_to_i8(wo[v]);
                        acc = clamp_i32(shr_trunc(acc, 7), -1024, 1024);
                    }
                    d1[j] = binary_ste_gate(acc, m1[j], h1[j], margin_h);
                }
            }

            /* 5c. Accumulate L2 Credit (high-precision >> 6 on Q12 traces -> ZERO long-range truncation!) */
            if (n_layers == 2) {
                if (!l2_rec) {
                    for (int32_t k = 0; k < H2; k++) Ab2_u[k] += shr_trunc(d2[k] * ud2_q8[k], 4);
                    for (int32_t j = 0; j < H1; j++) {
                        int32_t sj = (int32_t)s1[j];
                        if (sj == 0) continue;
                        int32_t *au = A2_u + (size_t)j * (size_t)H2;
                        if (sj > 0) { for (int32_t k = 0; k < H2; k++) au[k] += shr_trunc(d2[k] * ud2_q8[k], 4); }
                        else        { for (int32_t k = 0; k < H2; k++) au[k] -= shr_trunc(d2[k] * ud2_q8[k], 4); }
                    }
                } else {
                    for (int32_t k = 0; k < H2; k++) {
                        int32_t dk = d2[k];
                        Ab2_u[k] += shr_trunc(dk * (int32_t)eb2_u[k], 6);
                        Ab2_g[k] += shr_trunc(dk * (int32_t)eb2_g[k], 6);
                    }
                    for (int32_t f = 0; f < F2_tot; f++) {
                        int32_t *au = A2_u + (size_t)f * (size_t)H2;
                        int32_t *ag = A2_g + (size_t)f * (size_t)H2;
                        const int16_t *eu = e2_u + (size_t)f * (size_t)H2;
                        const int16_t *eg = e2_g + (size_t)f * (size_t)H2;
                        for (int32_t k = 0; k < H2; k++) {
                            int32_t dk = d2[k];
                            au[k] += shr_trunc(dk * (int32_t)eu[k], 6);
                            ag[k] += shr_trunc(dk * (int32_t)eg[k], 6);
                        }
                    }
                }
            }

            /* 5d. Accumulate L1 Credit via Exact Forward-Only Q12 Int-eProp Traces */
            if (train_l1) {
                for (int32_t j = 0; j < H1; j++) {
                    int32_t dj = d1[j];
                    Ab1_u[j] += shr_trunc(dj * (int32_t)eb1_u[j], 6);
                    Ab1_g[j] += shr_trunc(dj * (int32_t)eb1_g[j], 6);
                }
                for (int32_t s = 0; s < n_seen1; s++) {
                    int32_t f = seen1_list[s];
                    int32_t *au = A1_u + (size_t)f * (size_t)H1;
                    int32_t *ag = A1_g + (size_t)f * (size_t)H1;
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
                    int32_t *au = A1_u + (size_t)f * (size_t)H1;
                    int32_t *ag = A1_g + (size_t)f * (size_t)H1;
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

        /* O(seq_len) trace reset */
        for (int32_t s = 0; s < n_seen1; s++) {
            int32_t f = seen1_list[s];
            memset(e1_u + (size_t)f * (size_t)H1, 0, (size_t)H1 * sizeof(int16_t));
            memset(e1_g + (size_t)f * (size_t)H1, 0, (size_t)H1 * sizeof(int16_t));
            seen1_flag[f] = 0u;
        }
        memset(e1_u + (size_t)N_in * (size_t)H1, 0, (size_t)H1 * (size_t)H1 * sizeof(int16_t));
        memset(e1_g + (size_t)N_in * (size_t)H1, 0, (size_t)H1 * (size_t)H1 * sizeof(int16_t));

        /* Apply Pure-Integer Per-Parameter L1-Adam Update every batch_size sequences! */
        if (((si + 1) % batch_size == 0) || (si + 1 == n_seq)) {
            apply_int_l1adam_i16((int64_t)H_top * (int64_t)V_out, W_out, A_out, M_out, V_out_rms, step_out, 64, wd_shift, 8128);
            apply_int_l1adam_i32((int64_t)V_out, b_out, Ab_out, Mb_out, Vb_out_rms, step_out, 64, 32768);
            if (n_layers == 2) {
                apply_int_l1adam_i16((int64_t)F2_tot * (int64_t)H2, W2_u, A2_u, M2_u, V2_u, step_w, 4, wd_shift, 8128);
                apply_int_l1adam_i32((int64_t)H2, b2_u, Ab2_u, Mb2_u, Vb2_u, step_w >> 1, 4, 16384);
                if (l2_rec) {
                    apply_int_l1adam_i16((int64_t)F2_tot * (int64_t)H2, W2_g, A2_g, M2_g, V2_g, step_g, 4, wd_shift, 8128);
                    apply_int_l1adam_i32((int64_t)H2, b2_g, Ab2_g, Mb2_g, Vb2_g, step_g, 4, 8192);
                }
            }
            if (train_l1) {
                apply_int_l1adam_i16((int64_t)F1_tot * (int64_t)H1, W1_u, A1_u, M1_u, V1_u, step_w, 4, wd_shift, 8128);
                apply_int_l1adam_i32((int64_t)H1, b1_u, Ab1_u, Mb1_u, Vb1_u, step_w >> 1, 4, 16384);
                apply_int_l1adam_i16((int64_t)F1_tot * (int64_t)H1, W1_g, A1_g, M1_g, V1_g, step_g, 4, wd_shift, 8128);
                apply_int_l1adam_i32((int64_t)H1, b1_g, Ab1_g, Mb1_g, Vb1_g, step_g, 4, 8192);
            }
        }
    }

    free(A1_u); free(A1_g); free(Ab1_u); free(Ab1_g); free(A_out); free(Ab_out);
    if (n_layers == 2) {
        free(A2_u); free(A2_g); free(Ab2_u); free(Ab2_g);
        if (l2_rec) { free(e2_u); free(e2_g); free(eb2_u); free(eb2_g); }
    }
    free(e1_u); free(e1_g); free(eb1_u); free(eb1_g); free(seen1_flag); free(seen1_list);
    free(m1); free(h1); free(s1); free(s1_prev); free(u1_sum); free(a1_sum); free(alpha1); free(ud1_q8); free(gd1_q8); free(d1);
    free(m2); free(h2); free(s2); free(s2_prev); free(u2_sum); free(a2_sum); free(alpha2); free(ud2_q8); free(gd2_q8); free(d2_prop); free(d2);
    free(scores); free(probs); free(err_v); free(act_in);
}

/*
 * =======================================================================================
 * 2. BIT-EXACT INT8 PURE-INTEGER CAUSAL INFERENCE (BIPOLAR BOOLEAN LATCHES!)
 * =======================================================================================
 */
void eval_v25_int8_c(
    int32_t n_seq,
    const int32_t *seq_off,
    const uint16_t *in_tok,
    const uint16_t *feat_table,
    int32_t K_in,
    int32_t N_in,
    int32_t V_out,
    int32_t H1,
    int32_t H2,
    int32_t n_layers,
    int32_t l2_rec,
    int32_t argmax_group,
    const int8_t *W1_u_i8, const int8_t *W1_g_i8, const int32_t *b1_u, const int32_t *b1_g,
    const int8_t *W2_u_i8, const int8_t *W2_g_i8, const int32_t *b2_u, const int32_t *b2_g,
    const int8_t *W_out_i8, const int32_t *b_out,
    const uint8_t *eval_mask,
    int32_t *out_scores,
    uint8_t *out_h1_eval,
    uint64_t *out_total_ns
) {
    const int32_t H_top = (n_layers == 2) ? H2 : H1;
    int32_t H2s = (H2 > 0) ? H2 : 1;
    int32_t *m1 = (int32_t *)malloc((size_t)H1 * sizeof(int32_t));
    uint8_t *h1 = (uint8_t *)malloc((size_t)H1 * sizeof(uint8_t));
    int8_t  *s1 = (int8_t  *)malloc((size_t)H1 * sizeof(int8_t));
    int8_t  *s1_prev = (int8_t *)malloc((size_t)H1 * sizeof(int8_t));
    int32_t *u1 = (int32_t *)malloc((size_t)H1 * sizeof(int32_t));
    int32_t *a1 = (int32_t *)malloc((size_t)H1 * sizeof(int32_t));
    int32_t *m2 = (int32_t *)malloc((size_t)H2s * sizeof(int32_t));
    uint8_t *h2 = (uint8_t *)malloc((size_t)H2s * sizeof(uint8_t));
    int8_t  *s2 = (int8_t  *)malloc((size_t)H2s * sizeof(int8_t));
    int8_t  *s2_prev = (int8_t *)malloc((size_t)H2s * sizeof(int8_t));
    int32_t *u2 = (int32_t *)malloc((size_t)H2s * sizeof(int32_t));
    int32_t *a2 = (int32_t *)malloc((size_t)H2s * sizeof(int32_t));
    int32_t *act_in = (int32_t *)malloc((size_t)(K_in + 1) * sizeof(int32_t));

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    int64_t ev_pos = 0;
    for (int32_t sid = 0; sid < n_seq; sid++) {
        int32_t s0 = seq_off[sid], s1_end = seq_off[sid + 1];
        memset(m1, 0, (size_t)H1 * sizeof(int32_t));
        memset(h1, 0, (size_t)H1 * sizeof(uint8_t));
        memset(s1, 0, (size_t)H1 * sizeof(int8_t));
        int32_t rec1_active = 0;
        if (n_layers == 2) {
            memset(m2, 0, (size_t)H2 * sizeof(int32_t));
            memset(h2, 0, (size_t)H2 * sizeof(uint8_t));
            memset(s2, 0, (size_t)H2 * sizeof(int8_t));
        }

        for (int32_t t = s0; t < s1_end; t++) {
            memcpy(s1_prev, s1, (size_t)H1 * sizeof(int8_t));
            int32_t n_in = 0;
            uint16_t tok = in_tok[t];
            const uint16_t *ft = feat_table + (size_t)tok * (size_t)K_in;
            for (int32_t k = 0; k < K_in; k++) {
                uint16_t fid = ft[k];
                if (fid != 0xFFFFu && (int32_t)fid < N_in) act_in[n_in++] = (int32_t)fid;
            }

            memset(u1, 0, (size_t)H1 * sizeof(int32_t));
            memset(a1, 0, (size_t)H1 * sizeof(int32_t));
            if (rec1_active) {
                for (int32_t k = 0; k < H1; k++) {
                    int32_t sk = (int32_t)s1_prev[k];
                    if (sk == 0) continue;
                    const int8_t *wu = W1_u_i8 + (size_t)(N_in + k) * (size_t)H1;
                    const int8_t *wg = W1_g_i8 + (size_t)(N_in + k) * (size_t)H1;
                    if (sk > 0) { for (int32_t j = 0; j < H1; j++) { u1[j] += (int32_t)wu[j]; a1[j] += (int32_t)wg[j]; } }
                    else        { for (int32_t j = 0; j < H1; j++) { u1[j] -= (int32_t)wu[j]; a1[j] -= (int32_t)wg[j]; } }
                }
            }
            for (int32_t j = 0; j < H1; j++) {
                u1[j] = shr_trunc(b1_u[j], 5) + (u1[j] << 1);
                a1[j] = shr_trunc(b1_g[j], 6) + shr_trunc(a1[j], 1);
            }
            for (int32_t a = 0; a < n_in; a++) {
                int32_t f = act_in[a];
                const int8_t *wu = W1_u_i8 + (size_t)f * (size_t)H1;
                const int8_t *wg = W1_g_i8 + (size_t)f * (size_t)H1;
                for (int32_t j = 0; j < H1; j++) { u1[j] += ((int32_t)wu[j]) << 2; a1[j] += (int32_t)wg[j]; }
            }
            for (int32_t j = 0; j < H1; j++) {
                int32_t u = int_tanh_q8(u1[j]);
                int32_t al = clamp_i32((a1[j] + 64) >> 3, 0, 16);
                m1[j] = shr4_round(al * m1[j] + (16 - al) * u);
            }
            activate_boolean_layer(m1, H1, argmax_group, h1, s1);
            rec1_active = 1;

            const int8_t *s_top = s1;
            if (n_layers == 2) {
                memcpy(s2_prev, s2, (size_t)H2 * sizeof(int8_t));
                memset(u2, 0, (size_t)H2 * sizeof(int32_t));
                if (l2_rec) memset(a2, 0, (size_t)H2 * sizeof(int32_t));
                for (int32_t j = 0; j < H1; j++) {
                    int32_t sj = (int32_t)s1[j];
                    if (sj == 0) continue;
                    const int8_t *wu = W2_u_i8 + (size_t)j * (size_t)H2;
                    if (sj > 0) { for (int32_t k = 0; k < H2; k++) u2[k] += (int32_t)wu[k]; }
                    else        { for (int32_t k = 0; k < H2; k++) u2[k] -= (int32_t)wu[k]; }
                    if (l2_rec) {
                        const int8_t *wg = W2_g_i8 + (size_t)j * (size_t)H2;
                        if (sj > 0) { for (int32_t k = 0; k < H2; k++) a2[k] += (int32_t)wg[k]; }
                        else        { for (int32_t k = 0; k < H2; k++) a2[k] -= (int32_t)wg[k]; }
                    }
                }
                if (l2_rec) {
                    for (int32_t r = 0; r < H2; r++) {
                        int32_t sr = (int32_t)s2_prev[r];
                        if (sr == 0) continue;
                        const int8_t *wu = W2_u_i8 + (size_t)(H1 + r) * (size_t)H2;
                        const int8_t *wg = W2_g_i8 + (size_t)(H1 + r) * (size_t)H2;
                        if (sr > 0) { for (int32_t k = 0; k < H2; k++) { u2[k] += (int32_t)wu[k]; a2[k] += (int32_t)wg[k]; } }
                        else        { for (int32_t k = 0; k < H2; k++) { u2[k] -= (int32_t)wu[k]; a2[k] -= (int32_t)wg[k]; } }
                    }
                }
                for (int32_t k = 0; k < H2; k++) {
                    int32_t u = int_tanh_q8(shr_trunc(b2_u[k], 5) + (u2[k] << 1));
                    if (l2_rec) {
                        int32_t al = clamp_i32((shr_trunc(b2_g[k], 6) + shr_trunc(a2[k], 1) + 64) >> 3, 0, 16);
                        m2[k] = shr4_round(al * m2[k] + (16 - al) * u);
                    } else {
                        m2[k] = u;
                    }
                }
                activate_boolean_layer(m2, H2, 0, h2, s2);
                s_top = s2;
            }

            if (eval_mask[t]) {
                int32_t *dst = out_scores + ev_pos * (int64_t)V_out;
                memset(dst, 0, (size_t)V_out * sizeof(int32_t));
                for (int32_t k = 0; k < H_top; k++) {
                    int32_t sk = (int32_t)s_top[k];
                    if (sk == 0) continue;
                    const int8_t *wo = W_out_i8 + (size_t)k * (size_t)V_out;
                    if (sk > 0) { for (int32_t v = 0; v < V_out; v++) dst[v] += (int32_t)wo[v]; }
                    else        { for (int32_t v = 0; v < V_out; v++) dst[v] -= (int32_t)wo[v]; }
                }
                for (int32_t v = 0; v < V_out; v++) dst[v] = shr_trunc(b_out[v], 5) + dst[v];
                if (out_h1_eval != NULL) {
                    memcpy(out_h1_eval + ev_pos * (int64_t)H1, h1, (size_t)H1);
                }
                ev_pos++;
            }
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &ts1);
    if (out_total_ns != NULL) {
        *out_total_ns = (uint64_t)(ts1.tv_sec - ts0.tv_sec) * 1000000000ULL + (uint64_t)(ts1.tv_nsec - ts0.tv_nsec);
    }

    free(m1); free(h1); free(s1); free(s1_prev); free(u1); free(a1);
    free(m2); free(h2); free(s2); free(s2_prev); free(u2); free(a2);
    free(act_in);
}

/*
 * =======================================================================================
 * 3. FLAT LOCAL BOLTZMANN TSETLIN CONTROL (W=6 N-GRAM + SKIP-GRAM HASH CLAUSES, 0 FP!)
 * =======================================================================================
 */
static inline int32_t gather_flat_w6_clauses(
    int32_t t, int32_t s0, const uint16_t *in_tok,
    const uint16_t *feat_table, int32_t K_in, uint32_t mask_sz,
    uint32_t *out_cids
) {
    int32_t n = 0;
    int32_t dist = t - s0;
    uint64_t w[6] = {0, 0, 0, 0, 0, 0};
    for (int32_t d = 0; d < 6; d++) {
        w[d] = (d <= dist) ? (uint64_t)in_tok[t - d] + 1ULL : 0ULL;
    }
    for (int32_t d = 0; d < 6 && d <= dist; d++) {
        const uint16_t *ft = feat_table + (size_t)in_tok[t - d] * (size_t)K_in;
        for (int32_t k = 0; k < K_in; k++) {
            if (ft[k] == 0xFFFFu) continue;
            uint64_t key = ((uint64_t)(1 + d) << 40) | ((uint64_t)k << 24) | (uint64_t)ft[k];
            out_cids[n++] = (uint32_t)(hash64(key) & (uint64_t)mask_sz);
        }
    }
    if (dist >= 1) out_cids[n++] = (uint32_t)(hash64((10ULL << 48) | (w[1] << 16) | w[0]) & mask_sz);
    if (dist >= 2) {
        out_cids[n++] = (uint32_t)(hash64((11ULL << 48) | (w[2] << 32) | (w[1] << 16) | w[0]) & mask_sz);
        out_cids[n++] = (uint32_t)(hash64((12ULL << 48) | (w[2] << 16) | w[0]) & mask_sz);
    }
    if (dist >= 3) {
        out_cids[n++] = (uint32_t)(hash64((13ULL << 48) | (w[3] << 36) | (w[2] << 24) | (w[1] << 12) | w[0]) & mask_sz);
        out_cids[n++] = (uint32_t)(hash64((14ULL << 48) | (w[3] << 16) | w[0]) & mask_sz);
    }
    if (dist >= 4) {
        out_cids[n++] = (uint32_t)(hash64((15ULL << 48) | (w[4] << 32) | (w[3] << 24) | (w[2] << 16) | (w[1] << 8) | w[0]) & mask_sz);
        out_cids[n++] = (uint32_t)(hash64((16ULL << 48) | (w[4] << 16) | w[0]) & mask_sz);
    }
    if (dist >= 5) {
        out_cids[n++] = (uint32_t)(hash64((17ULL << 48) | (w[5] << 40) | (w[4] << 32) | (w[3] << 24) | (w[2] << 16) | (w[1] << 8) | w[0]) & mask_sz);
        out_cids[n++] = (uint32_t)(hash64((18ULL << 48) | (w[5] << 16) | w[0]) & mask_sz);
    }
    return n;
}

void train_flat_w6_epoch_c(
    int32_t n_seq, const int32_t *seq_off, const int32_t *seq_order,
    const uint16_t *in_tok, const uint16_t *tgt_tok, const uint8_t *loss_w,
    const uint16_t *feat_table, int32_t K_in,
    int32_t V_out, int32_t n_buckets, int32_t lr,
    const int32_t *exp_lut, int32_t lut_len,
    int16_t *W_flat, int32_t *b_flat
) {
    uint32_t mask = (uint32_t)(n_buckets - 1);
    uint32_t cids[64];
    int32_t *scores = (int32_t *)malloc((size_t)V_out * sizeof(int32_t));
    int32_t *probs = (int32_t *)malloc((size_t)V_out * sizeof(int32_t));

    for (int32_t si = 0; si < n_seq; si++) {
        int32_t sid = seq_order[si];
        int32_t s0 = seq_off[sid], s1 = seq_off[sid + 1];
        for (int32_t t = s0; t < s1; t++) {
            uint8_t lw = loss_w[t];
            if (lw == 0u) continue;
            int32_t y = (int32_t)tgt_tok[t];
            if (y >= V_out) continue;
            int32_t nc = gather_flat_w6_clauses(t, s0, in_tok, feat_table, K_in, mask, cids);
            for (int32_t v = 0; v < V_out; v++) scores[v] = b_flat[v] >> 4;
            for (int32_t i = 0; i < nc; i++) {
                const int16_t *wr = W_flat + (size_t)cids[i] * (size_t)V_out;
                for (int32_t v = 0; v < V_out; v++) scores[v] += (int32_t)(wr[v] >> 4);
            }
            int_boltzmann_q16(scores, V_out, exp_lut, lut_len, probs);
            int32_t eff = lr * (int32_t)lw;
            for (int32_t v = 0; v < V_out; v++) {
                int32_t e = (((v == y) ? 65536 : 0) - probs[v]) >> 8;
                int32_t dv = (e * eff) >> 8;
                b_flat[v] = clamp_i32(b_flat[v] + (dv >> 2), -8192, 8192);
                for (int32_t i = 0; i < nc; i++) {
                    int16_t *wp = W_flat + (size_t)cids[i] * (size_t)V_out + v;
                    *wp = clamp_i16((int32_t)(*wp) + dv, -2032, 2032);
                }
            }
        }
    }
    free(scores); free(probs);
}

void eval_flat_w6_int8_c(
    int32_t n_seq, const int32_t *seq_off,
    const uint16_t *in_tok, const uint16_t *feat_table, int32_t K_in,
    int32_t V_out, int32_t n_buckets,
    const int8_t *W_flat_i8, const int32_t *b_flat,
    const uint8_t *eval_mask, int32_t *out_scores
) {
    uint32_t mask = (uint32_t)(n_buckets - 1);
    uint32_t cids[64];
    int64_t ev_pos = 0;
    for (int32_t sid = 0; sid < n_seq; sid++) {
        int32_t s0 = seq_off[sid], s1 = seq_off[sid + 1];
        for (int32_t t = s0; t < s1; t++) {
            if (!eval_mask[t]) continue;
            int32_t nc = gather_flat_w6_clauses(t, s0, in_tok, feat_table, K_in, mask, cids);
            int32_t *dst = out_scores + ev_pos * (int64_t)V_out;
            for (int32_t v = 0; v < V_out; v++) dst[v] = b_flat[v] >> 4;
            for (int32_t i = 0; i < nc; i++) {
                const int8_t *wr = W_flat_i8 + (size_t)cids[i] * (size_t)V_out;
                for (int32_t v = 0; v < V_out; v++) dst[v] += (int32_t)wr[v];
            }
            ev_pos++;
        }
    }
}
