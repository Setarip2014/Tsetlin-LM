/*
 * tsetlin_v15_factorized_kernel.c — Pure-C99 Zero-Float 2-Level Factorized Concept Boltzmann Tsetlin-LM
 *
 * ZERO floats, ZERO doubles, ZERO backpropagation, ZERO libm inside training or inference.
 * Implements exact lossless 2-level chain-rule factorization over V=8,192 whole words:
 *     P(w | ctx) = P_concept(c | ctx) * P_word(m | c, ctx)
 * where c = tok_to_class[w] in [0..255] and m = tok_to_local[w] in [0..M_c-1] (M_c <= 96).
 *
 * Key properties:
 *  - Stage 1 (Concept): 256-way pure-integer Q16 EXP_LUT Boltzmann over whole-word semantic concepts.
 *  - Stage 2 (Word):    Partitioned ragged specialist banks per concept class (avg M_c = 32 words!).
 *  - Sparse int8 storage uses 1-byte uint8 column IDs for BOTH Stage 1 (<=256) and Stage 2 (<=96),
 *    costing only 2 bytes/weight instead of 3 bytes/weight (+50% more weights per MB!).
 *  - Includes exact O(1) open-addressing uint64->uint32 hash lookup for genuine end-to-end
 *    causal top-4-class decoding without peeking at y_pos.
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

void apply_l1_shrink_i16(int16_t *arr, uint64_t n, int32_t l1) {
    if (l1 <= 0) return;
    for (uint64_t i = 0; i < n; i++) {
        int32_t v = arr[i];
        if (v > l1) arr[i] = (int16_t)(v - l1);
        else if (v < -l1) arr[i] = (int16_t)(v + l1);
        else arr[i] = 0;
    }
}

void quantize_i16_to_i8(const int16_t *src, int8_t *dst, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
        int32_t v = src[i];
        int32_t q = (v >= 0) ? ((v + 2) / 4) : ((v - 2) / 4);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        dst[i] = (int8_t)q;
    }
}

/* ======================================================================================
 * 1. FAST PURE-C99 ROLLING PARAGRAPH SEMANTIC-TOPIC & 512-TOKEN ARTICLE CACHE EXTRACTOR
 * ====================================================================================== */

void extract_v15_state_and_cache(
    int32_t         N,
    int32_t         E_max,
    const uint16_t *ids,
    const uint8_t  *pos_tok,      /* [V] -> 0..31 */
    const uint8_t  *topic_tok,    /* [V] -> 0..55 (56 = glue/ignore) */
    const uint8_t  *cls_tok,      /* [V] -> 0..255 */
    const uint16_t *parity_toks,  /* [3] -> balanced delimiter IDs or 65535 */
    const uint8_t  *rare_tok,     /* [V] -> 0/1 */
    uint16_t        nl_id,
    uint64_t       *out_smask,    /* [N] -> 56 topic bits + 3 parity + 2 pos = 61 bits */
    uint8_t        *out_toptop,   /* [N] -> dominant topic 0..55 (56 = none) */
    uint16_t       *out_etok,     /* [N * E_max] -> cached candidate whole-word token IDs */
    uint8_t        *out_ech,      /* [N * E_max] -> cache channel 0..4 */
    uint8_t        *out_ecnt      /* [N] */
) {
    uint8_t ring_top[64];
    memset(ring_top, 56, sizeof(ring_top));
    int16_t top_cnt[56];
    memset(top_cnt, 0, sizeof(top_cnt));

    uint8_t par[3] = {0, 0, 0};
    int32_t since_nl = 0;
    uint16_t used_tok[32];

    for (int32_t t = 0; t < N; t++) {
        if (t == 0) {
            out_smask[0] = 0;
            out_toptop[0] = 56;
            out_ecnt[0] = 0;
            continue;
        }

        uint16_t prev = ids[t - 1];
        if (prev == nl_id) {
            since_nl = 0;
            par[0] = par[1] = par[2] = 0;
        } else {
            since_nl++;
        }
        for (int pi = 0; pi < 3; pi++) {
            if (parity_toks[pi] != 65535u && prev == parity_toks[pi]) par[pi] ^= 1u;
        }

        /* Rolling 64-token whole-word semantic topic histogram */
        int slot = (t - 1) & 63;
        uint8_t old_tp = ring_top[slot];
        if (old_tp < 56 && top_cnt[old_tp] > 0) top_cnt[old_tp]--;
        uint8_t new_tp = topic_tok[prev];
        ring_top[slot] = new_tp;
        if (new_tp < 56) top_cnt[new_tp]++;

        int best_b[4] = {-1, -1, -1, -1};
        int best_c[4] = {1, 1, 1, 1};
        for (int b = 0; b < 56; b++) {
            int c = top_cnt[b];
            if (c <= best_c[3]) continue;
            int pos = 3;
            while (pos > 0 && c > best_c[pos - 1]) {
                best_c[pos] = best_c[pos - 1];
                best_b[pos] = best_b[pos - 1];
                pos--;
            }
            best_c[pos] = c;
            best_b[pos] = b;
        }

        uint64_t sm = 0;
        for (int k = 0; k < 4; k++) {
            if (best_b[k] >= 0) sm |= (1ULL << best_b[k]);
        }
        out_toptop[t] = (best_b[0] >= 0) ? (uint8_t)best_b[0] : 56u;

        if (par[0]) sm |= (1ULL << 56);
        if (par[1]) sm |= (1ULL << 57);
        if (par[2]) sm |= (1ULL << 58);
        if (since_nl >= 10) sm |= (1ULL << 59);
        if (since_nl >= 36) sm |= (1ULL << 60);
        out_smask[t] = sm;

        /* 512-token whole-word dynamic article cache (spans ~2,100 bytes = ~2-3 paragraphs!) */
        uint16_t *et_row = out_etok + (size_t)t * (size_t)E_max;
        uint8_t  *ec_row = out_ech  + (size_t)t * (size_t)E_max;
        int32_t ec = 0;

        uint16_t t1 = ids[t - 1];
        uint16_t t2 = (t >= 2) ? ids[t - 2] : 65535u;
        uint16_t t3 = (t >= 3) ? ids[t - 3] : 65535u;
        uint8_t  p2 = (t >= 2) ? pos_tok[t2] : 255u;
        uint8_t  c2 = (t >= 2) ? cls_tok[t2] : 255u;

        int32_t win_lo  = (t > 512) ? (t - 512) : 0;
        int32_t sem_lo  = (t > 256) ? (t - 256) : 0;
        int32_t rare_lo = (t > 384) ? (t - 384) : 0;

        /* Pass 1: exact 3/2-gram + concept/POS-role matches (up to 6 contextual echoes) */
        int32_t ctx_cap = (E_max > 6) ? 6 : E_max;
        for (int32_t p = t - 2; p >= win_lo && ec < ctx_cap; p--) {
            if (ids[p] != t1) continue;
            uint8_t ch = 255u;
            if (p >= 2 && ids[p - 1] == t2 && ids[p - 2] == t3) {
                ch = 0u; /* exact 3-word match (~12+ chars!) */
            } else if (p >= 1 && ids[p - 1] == t2) {
                ch = 1u; /* exact 2-word match */
            } else if (p >= 1 && p >= sem_lo && cls_tok[ids[p - 1]] == c2) {
                ch = 2u; /* concept-role match (SEM[-2], tok[-1]) */
            } else if (p >= 1 && p >= sem_lo && pos_tok[ids[p - 1]] == p2) {
                ch = 3u; /* POS-role match (POS[-2], tok[-1]) */
            }
            if (ch == 255u) continue;
            uint16_t cand = ids[p + 1];
            int dup = 0;
            for (int32_t u = 0; u < ec; u++) {
                if (used_tok[u] == cand) { dup = 1; break; }
            }
            if (!dup) {
                used_tok[ec] = cand;
                et_row[ec] = cand;
                ec_row[ec] = ch;
                ec++;
            }
        }

        /* Pass 2: dynamic rare whole-word entity unigram cache (channel 4) */
        for (int32_t p = t - 1; p >= rare_lo && ec < E_max; p--) {
            uint16_t cand = ids[p];
            if (!rare_tok[cand]) continue;
            int dup = 0;
            for (int32_t u = 0; u < ec; u++) {
                if (used_tok[u] == cand) { dup = 1; break; }
            }
            if (!dup) {
                used_tok[ec] = cand;
                et_row[ec] = cand;
                ec_row[ec] = 4u;
                ec++;
            }
        }
        out_ecnt[t] = (uint8_t)ec;
    }
}

/* ======================================================================================
 * 2. STAGE 1 (256-WAY CONCEPT) & STAGE 2 (RAGGED WORD-IN-CLASS) DENSE TRAINING EPOCH
 * ====================================================================================== */

void train_epoch_factorized_dense(
    int32_t         N,
    int32_t         V,
    int32_t         C_cls,       /* 256 */
    int32_t         n_S,         /* 64 */
    int32_t         K_cls_max,
    int32_t         K_wrd_max,
    int32_t         E_max,
    const uint32_t *perm,
    const uint16_t *y_arr,        /* [N] -> true token ID 0..V-1 */
    const uint8_t  *tok_to_cls,   /* [V] -> 0..255 */
    const uint8_t  *tok_to_loc,   /* [V] -> 0..M_c-1 */
    const uint16_t *cls_off,      /* [C_cls + 1] -> offset in 0..V */
    const uint32_t *cls_cids,     /* [N * K_cls_max] */
    const uint8_t  *cls_ccnt,     /* [N] */
    const uint32_t *wrd_cids,     /* [N * K_wrd_max] -> specialist clause IDs for y's class */
    const uint8_t  *wrd_ccnt,     /* [N] */
    const uint64_t *wrd_row_off,  /* [n_C_wrd + 1] -> offset in W_wrd */
    const uint64_t *s_mask,       /* [N] */
    const uint16_t *e_tok,        /* [N * E_max] */
    const uint8_t  *e_ch,         /* [N * E_max] */
    const uint8_t  *e_cnt,        /* [N] */
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
    /* Stage 1 mutable parameters */
    int16_t        *W_cls,        /* [n_C_cls * C_cls] */
    int16_t        *W_cls_st,     /* [n_S * C_cls] */
    int32_t        *bias_cls,     /* [C_cls] */
    int32_t        *w_echo_cls,   /* [5] */
    const int32_t  *echo_cls_cap, /* [5] */
    /* Stage 2 mutable parameters */
    int16_t        *W_wrd,        /* [total_wrd_cells] */
    int16_t        *W_wrd_st,     /* [n_S * V] */
    int32_t        *bias_wrd,     /* [V] */
    int32_t        *w_echo_wrd,   /* [5] */
    const int32_t  *echo_wrd_cap, /* [5] */
    /* Hyperparams */
    int32_t         step_cls,
    int32_t         step_wrd,
    int32_t         st_step,
    int32_t         echo_step,
    int32_t         w_clamp,
    uint64_t        seed
) {
    int32_t sc_cls[256], q_cls[256], neg_cls[256];
    uint8_t neg_cls_f[256];
    memset(neg_cls_f, 0, sizeof(neg_cls_f));

    int32_t sc_wrd[256], q_wrd[256], neg_wrd[256];
    uint8_t neg_wrd_f[256];
    memset(neg_wrd_f, 0, sizeof(neg_wrd_f));

    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;
    int32_t lut_max = exp_lut_len - 1;
    (void)n_S;

    for (int32_t si = 0; si < N; si++) {
        uint32_t idx = perm[si];
        uint16_t y_tok = y_arr[idx];
        int32_t y_c = (int32_t)tok_to_cls[y_tok];
        int32_t y_m = (int32_t)tok_to_loc[y_tok];
        uint16_t c_off = cls_off[y_c];
        int32_t M_c = (int32_t)(cls_off[y_c + 1] - c_off);

        uint64_t sm = s_mask[idx];
        uint8_t ec = e_cnt[idx];
        const uint16_t *et = e_tok + (size_t)idx * (size_t)E_max;
        const uint8_t  *ech = e_ch + (size_t)idx * (size_t)E_max;

        /* ==================== STAGE 1: 256-WAY CONCEPT CLASS ==================== */
        memcpy(sc_cls, bias_cls, (size_t)C_cls * sizeof(int32_t));
        uint8_t kc = cls_ccnt[idx];
        const uint32_t *crow = cls_cids + (size_t)idx * (size_t)K_cls_max;
        for (uint8_t j = 0; j < kc; j++) {
            const int16_t *wrow = W_cls + (size_t)crow[j] * (size_t)C_cls;
            for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += (int32_t)wrow[c];
        }
        if (sm) {
            uint64_t tmp = sm;
            while (tmp) {
                int b = __builtin_ctzll(tmp);
                tmp &= tmp - 1;
                const int16_t *srow = W_cls_st + (size_t)b * (size_t)C_cls;
                for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += (int32_t)srow[c];
            }
        }
        /* Concept-level article cache: take strongest channel per unique concept class */
        uint8_t cls_seen_ch[256];
        uint8_t cls_e_list[32];
        int32_t n_cls_e = 0;
        for (uint8_t j = 0; j < ec; j++) {
            uint8_t cc = tok_to_cls[et[j]];
            uint8_t ch = ech[j];
            int found = 0;
            for (int32_t u = 0; u < n_cls_e; u++) {
                if (cls_e_list[u] == cc) {
                    if (ch < cls_seen_ch[u]) cls_seen_ch[u] = ch;
                    found = 1;
                    break;
                }
            }
            if (!found && n_cls_e < 32) {
                cls_e_list[n_cls_e] = cc;
                cls_seen_ch[n_cls_e] = ch;
                n_cls_e++;
            }
        }
        for (int32_t u = 0; u < n_cls_e; u++) {
            sc_cls[cls_e_list[u]] += w_echo_cls[cls_seen_ch[u]];
        }

        int32_t s_max = sc_cls[0];
        for (int32_t c = 1; c < C_cls; c++) if (sc_cls[c] > s_max) s_max = sc_cls[c];
        uint64_t tot = 0;
        for (int32_t c = 0; c < C_cls; c++) {
            int32_t g = s_max - sc_cls[c];
            if (g > lut_max) g = lut_max;
            int32_t qv = exp_lut[g];
            q_cls[c] = qv;
            tot += (uint64_t)qv;
        }
        if (tot > 0) {
            int32_t n_neg = 0;
            int do_pos = 0;
            int32_t c = 0;
            while (c < C_cls) {
                uint64_t r64 = xorshift64star(&rng);
                int32_t lim = (c + 4 <= C_cls) ? (c + 4) : C_cls;
                for (; c < lim; c++) {
                    uint64_t r16 = r64 & 65535ULL;
                    r64 >>= 16;
                    uint64_t lhs = r16 * tot;
                    uint64_t rhs = ((uint64_t)(uint32_t)q_cls[c]) << 16;
                    if (c == y_c) {
                        if (lhs >= rhs) do_pos = 1;
                    } else if (lhs < rhs) {
                        neg_cls[n_neg++] = c;
                        neg_cls_f[c] = 1;
                    }
                }
            }
            if (do_pos || n_neg > 0) {
                if (do_pos) bias_cls[y_c] = clamp_i32(bias_cls[y_c] + step_cls, -1024, 1024);
                for (int32_t ni = 0; ni < n_neg; ni++) {
                    int32_t c0 = neg_cls[ni];
                    bias_cls[c0] = clamp_i32(bias_cls[c0] - step_cls, -1024, 1024);
                }
                for (uint8_t j = 0; j < kc; j++) {
                    int16_t *wrow = W_cls + (size_t)crow[j] * (size_t)C_cls;
                    if (do_pos) wrow[y_c] = clamp_i16((int32_t)wrow[y_c] + step_cls, -w_clamp, w_clamp);
                    for (int32_t ni = 0; ni < n_neg; ni++) {
                        int32_t c0 = neg_cls[ni];
                        wrow[c0] = clamp_i16((int32_t)wrow[c0] - step_cls, -w_clamp, w_clamp);
                    }
                }
                if (sm && st_step > 0) {
                    uint64_t tmp = sm;
                    while (tmp) {
                        int b = __builtin_ctzll(tmp);
                        tmp &= tmp - 1;
                        int16_t *srow = W_cls_st + (size_t)b * (size_t)C_cls;
                        if (do_pos) srow[y_c] = clamp_i16((int32_t)srow[y_c] + st_step, -w_clamp, w_clamp);
                        for (int32_t ni = 0; ni < n_neg; ni++) {
                            int32_t c0 = neg_cls[ni];
                            srow[c0] = clamp_i16((int32_t)srow[c0] - st_step, -w_clamp, w_clamp);
                        }
                    }
                }
                if (n_cls_e > 0 && echo_step > 0) {
                    for (int32_t u = 0; u < n_cls_e; u++) {
                        int32_t cc = (int32_t)cls_e_list[u];
                        uint8_t ch = cls_seen_ch[u];
                        if (do_pos && cc == y_c) {
                            w_echo_cls[ch] = clamp_i32(w_echo_cls[ch] + echo_step, 0, echo_cls_cap[ch]);
                        } else if (neg_cls_f[cc]) {
                            w_echo_cls[ch] = clamp_i32(w_echo_cls[ch] - echo_step, 0, echo_cls_cap[ch]);
                        }
                    }
                }
                for (int32_t ni = 0; ni < n_neg; ni++) neg_cls_f[neg_cls[ni]] = 0;
            }
        }

        /* ==================== STAGE 2: M_c-WAY WORD SPECIALIST ==================== */
        if (M_c <= 1) continue; /* Singleton class: deterministic P(m=0 | c) = 1.0! */

        memcpy(sc_wrd, bias_wrd + c_off, (size_t)M_c * sizeof(int32_t));
        uint8_t kw = wrd_ccnt[idx];
        const uint32_t *wrow_ids = wrd_cids + (size_t)idx * (size_t)K_wrd_max;
        for (uint8_t j = 0; j < kw; j++) {
            const int16_t *rptr = W_wrd + wrd_row_off[wrow_ids[j]];
            for (int32_t m = 0; m < M_c; m++) sc_wrd[m] += (int32_t)rptr[m];
        }
        if (sm) {
            uint64_t tmp = sm;
            while (tmp) {
                int b = __builtin_ctzll(tmp);
                tmp &= tmp - 1;
                const int16_t *srow = W_wrd_st + (size_t)b * (size_t)V + c_off;
                for (int32_t m = 0; m < M_c; m++) sc_wrd[m] += (int32_t)srow[m];
            }
        }
        for (uint8_t j = 0; j < ec; j++) {
            if ((int32_t)tok_to_cls[et[j]] == y_c) {
                sc_wrd[tok_to_loc[et[j]]] += w_echo_wrd[ech[j]];
            }
        }

        int32_t wm_max = sc_wrd[0];
        for (int32_t m = 1; m < M_c; m++) if (sc_wrd[m] > wm_max) wm_max = sc_wrd[m];
        uint64_t wtot = 0;
        for (int32_t m = 0; m < M_c; m++) {
            int32_t g = wm_max - sc_wrd[m];
            if (g > lut_max) g = lut_max;
            int32_t qv = exp_lut[g];
            q_wrd[m] = qv;
            wtot += (uint64_t)qv;
        }
        if (wtot == 0) continue;

        int32_t wn_neg = 0;
        int w_do_pos = 0;
        int32_t m = 0;
        while (m < M_c) {
            uint64_t r64 = xorshift64star(&rng);
            int32_t lim = (m + 4 <= M_c) ? (m + 4) : M_c;
            for (; m < lim; m++) {
                uint64_t r16 = r64 & 65535ULL;
                r64 >>= 16;
                uint64_t lhs = r16 * wtot;
                uint64_t rhs = ((uint64_t)(uint32_t)q_wrd[m]) << 16;
                if (m == y_m) {
                    if (lhs >= rhs) w_do_pos = 1;
                } else if (lhs < rhs) {
                    neg_wrd[wn_neg++] = m;
                    neg_wrd_f[m] = 1;
                }
            }
        }
        if (!w_do_pos && wn_neg == 0) continue;

        if (w_do_pos) bias_wrd[c_off + y_m] = clamp_i32(bias_wrd[c_off + y_m] + step_wrd, -1024, 1024);
        for (int32_t ni = 0; ni < wn_neg; ni++) {
            int32_t m0 = neg_wrd[ni];
            bias_wrd[c_off + m0] = clamp_i32(bias_wrd[c_off + m0] - step_wrd, -1024, 1024);
        }
        for (uint8_t j = 0; j < kw; j++) {
            int16_t *rptr = W_wrd + wrd_row_off[wrow_ids[j]];
            if (w_do_pos) rptr[y_m] = clamp_i16((int32_t)rptr[y_m] + step_wrd, -w_clamp, w_clamp);
            for (int32_t ni = 0; ni < wn_neg; ni++) {
                int32_t m0 = neg_wrd[ni];
                rptr[m0] = clamp_i16((int32_t)rptr[m0] - step_wrd, -w_clamp, w_clamp);
            }
        }
        if (sm && st_step > 0) {
            uint64_t tmp = sm;
            while (tmp) {
                int b = __builtin_ctzll(tmp);
                tmp &= tmp - 1;
                int16_t *srow = W_wrd_st + (size_t)b * (size_t)V + c_off;
                if (w_do_pos) srow[y_m] = clamp_i16((int32_t)srow[y_m] + st_step, -w_clamp, w_clamp);
                for (int32_t ni = 0; ni < wn_neg; ni++) {
                    int32_t m0 = neg_wrd[ni];
                    srow[m0] = clamp_i16((int32_t)srow[m0] - st_step, -w_clamp, w_clamp);
                }
            }
        }
        if (ec > 0 && echo_step > 0) {
            for (uint8_t j = 0; j < ec; j++) {
                if ((int32_t)tok_to_cls[et[j]] != y_c) continue;
                int32_t ml = (int32_t)tok_to_loc[et[j]];
                uint8_t ch = ech[j];
                if (w_do_pos && ml == y_m) {
                    w_echo_wrd[ch] = clamp_i32(w_echo_wrd[ch] + echo_step, 0, echo_wrd_cap[ch]);
                } else if (neg_wrd_f[ml]) {
                    w_echo_wrd[ch] = clamp_i32(w_echo_wrd[ch] - echo_step, 0, echo_wrd_cap[ch]);
                }
            }
        }
        for (int32_t ni = 0; ni < wn_neg; ni++) neg_wrd_f[neg_wrd[ni]] = 0;
    }
}

/* ======================================================================================
 * 3. SPARSE CSR MASKED RECALIBRATION (2-BYTE/WEIGHT UINT8-COL + INT8-VAL TOPOLOGY!)
 * ====================================================================================== */

void recalib_epoch_factorized_sparse(
    int32_t         N,
    int32_t         C_cls,
    int32_t         K_cls_max,
    int32_t         K_wrd_max,
    int32_t         E_max,
    const uint32_t *perm,
    const uint16_t *y_arr,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const uint32_t *cls_cids,
    const uint8_t  *cls_ccnt,
    const uint32_t *wrd_cids,
    const uint8_t  *wrd_ccnt,
    const uint64_t *s_mask,
    const uint16_t *e_tok,
    const uint8_t  *e_ch,
    const uint8_t  *e_cnt,
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
    /* Stage 1 CSR (uint8 col!) */
    const uint32_t *c_rp, const uint8_t *c_ci, int16_t *c_val,
    const uint32_t *cs_rp, const uint8_t *cs_ci, int16_t *cs_val,
    int32_t        *bias_cls, int32_t *w_echo_cls, const int32_t *echo_cls_cap,
    /* Stage 2 CSR (uint8 local col!) */
    const uint32_t *w_rp, const uint8_t *w_ci, int16_t *w_val,
    const uint32_t *ws_rp, const uint8_t *ws_ci, int16_t *ws_val, /* indexed by (b * C_cls + c) */
    int32_t        *bias_wrd, int32_t *w_echo_wrd, const int32_t *echo_wrd_cap,
    int32_t         step_cls, int32_t step_wrd, int32_t st_step, int32_t echo_step,
    int32_t         w_clamp, uint64_t seed
) {
    int32_t sc_cls[256], q_cls[256], neg_cls[256];
    uint8_t neg_cls_f[256];
    memset(neg_cls_f, 0, sizeof(neg_cls_f));

    int32_t sc_wrd[256], q_wrd[256], neg_wrd[256];
    uint8_t neg_wrd_f[256];
    memset(neg_wrd_f, 0, sizeof(neg_wrd_f));

    uint64_t rng = seed ? seed : 0x517cc1b727220a95ULL;
    int32_t lut_max = exp_lut_len - 1;

    for (int32_t si = 0; si < N; si++) {
        uint32_t idx = perm[si];
        uint16_t y_tok = y_arr[idx];
        int32_t y_c = (int32_t)tok_to_cls[y_tok];
        int32_t y_m = (int32_t)tok_to_loc[y_tok];
        uint16_t c_off = cls_off[y_c];
        int32_t M_c = (int32_t)(cls_off[y_c + 1] - c_off);

        uint64_t sm = s_mask[idx];
        uint8_t ec = e_cnt[idx];
        const uint16_t *et = e_tok + (size_t)idx * (size_t)E_max;
        const uint8_t  *ech = e_ch + (size_t)idx * (size_t)E_max;

        /* Stage 1 sparse score */
        memcpy(sc_cls, bias_cls, (size_t)C_cls * sizeof(int32_t));
        uint8_t kc = cls_ccnt[idx];
        const uint32_t *crow = cls_cids + (size_t)idx * (size_t)K_cls_max;
        for (uint8_t j = 0; j < kc; j++) {
            uint32_t cid = crow[j];
            for (uint32_t p = c_rp[cid], p1 = c_rp[cid + 1]; p < p1; p++) sc_cls[c_ci[p]] += (int32_t)c_val[p];
        }
        if (sm) {
            uint64_t tmp = sm;
            while (tmp) {
                int b = __builtin_ctzll(tmp);
                tmp &= tmp - 1;
                for (uint32_t p = cs_rp[b], p1 = cs_rp[b + 1]; p < p1; p++) sc_cls[cs_ci[p]] += (int32_t)cs_val[p];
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
        for (int32_t u = 0; u < n_cls_e; u++) sc_cls[cls_e_list[u]] += w_echo_cls[cls_seen_ch[u]];

        int32_t s_max = sc_cls[0];
        for (int32_t c = 1; c < C_cls; c++) if (sc_cls[c] > s_max) s_max = sc_cls[c];
        uint64_t tot = 0;
        for (int32_t c = 0; c < C_cls; c++) {
            int32_t g = s_max - sc_cls[c]; if (g > lut_max) g = lut_max;
            q_cls[c] = exp_lut[g]; tot += (uint64_t)q_cls[c];
        }
        if (tot > 0) {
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
                if (do_pos) bias_cls[y_c] = clamp_i32(bias_cls[y_c] + step_cls, -1024, 1024);
                for (int32_t ni = 0; ni < n_neg; ni++) bias_cls[neg_cls[ni]] = clamp_i32(bias_cls[neg_cls[ni]] - step_cls, -1024, 1024);
                for (uint8_t j = 0; j < kc; j++) {
                    uint32_t cid = crow[j];
                    for (uint32_t p = c_rp[cid], p1 = c_rp[cid + 1]; p < p1; p++) {
                        int32_t col = (int32_t)c_ci[p];
                        if (do_pos && col == y_c) c_val[p] = clamp_i16((int32_t)c_val[p] + step_cls, -w_clamp, w_clamp);
                        else if (neg_cls_f[col]) c_val[p] = clamp_i16((int32_t)c_val[p] - step_cls, -w_clamp, w_clamp);
                    }
                }
                if (sm && st_step > 0) {
                    uint64_t tmp = sm;
                    while (tmp) {
                        int b = __builtin_ctzll(tmp); tmp &= tmp - 1;
                        for (uint32_t p = cs_rp[b], p1 = cs_rp[b + 1]; p < p1; p++) {
                            int32_t col = (int32_t)cs_ci[p];
                            if (do_pos && col == y_c) cs_val[p] = clamp_i16((int32_t)cs_val[p] + st_step, -w_clamp, w_clamp);
                            else if (neg_cls_f[col]) cs_val[p] = clamp_i16((int32_t)cs_val[p] - st_step, -w_clamp, w_clamp);
                        }
                    }
                }
                if (n_cls_e > 0 && echo_step > 0) {
                    for (int32_t u = 0; u < n_cls_e; u++) {
                        int32_t cc = (int32_t)cls_e_list[u]; uint8_t ch = cls_seen_ch[u];
                        if (do_pos && cc == y_c) w_echo_cls[ch] = clamp_i32(w_echo_cls[ch] + echo_step, 0, echo_cls_cap[ch]);
                        else if (neg_cls_f[cc]) w_echo_cls[ch] = clamp_i32(w_echo_cls[ch] - echo_step, 0, echo_cls_cap[ch]);
                    }
                }
                for (int32_t ni = 0; ni < n_neg; ni++) neg_cls_f[neg_cls[ni]] = 0;
            }
        }

        /* Stage 2 sparse score & update */
        if (M_c <= 1) continue;
        memcpy(sc_wrd, bias_wrd + c_off, (size_t)M_c * sizeof(int32_t));
        uint8_t kw = wrd_ccnt[idx];
        const uint32_t *wrow_ids = wrd_cids + (size_t)idx * (size_t)K_wrd_max;
        for (uint8_t j = 0; j < kw; j++) {
            uint32_t wid = wrow_ids[j];
            for (uint32_t p = w_rp[wid], p1 = w_rp[wid + 1]; p < p1; p++) sc_wrd[w_ci[p]] += (int32_t)w_val[p];
        }
        if (sm) {
            uint64_t tmp = sm;
            while (tmp) {
                int b = __builtin_ctzll(tmp); tmp &= tmp - 1;
                uint32_t srow_id = (uint32_t)b * (uint32_t)C_cls + (uint32_t)y_c;
                for (uint32_t p = ws_rp[srow_id], p1 = ws_rp[srow_id + 1]; p < p1; p++) sc_wrd[ws_ci[p]] += (int32_t)ws_val[p];
            }
        }
        for (uint8_t j = 0; j < ec; j++) {
            if ((int32_t)tok_to_cls[et[j]] == y_c) sc_wrd[tok_to_loc[et[j]]] += w_echo_wrd[ech[j]];
        }

        int32_t wm_max = sc_wrd[0];
        for (int32_t m = 1; m < M_c; m++) if (sc_wrd[m] > wm_max) wm_max = sc_wrd[m];
        uint64_t wtot = 0;
        for (int32_t m = 0; m < M_c; m++) {
            int32_t g = wm_max - sc_wrd[m]; if (g > lut_max) g = lut_max;
            q_wrd[m] = exp_lut[g]; wtot += (uint64_t)q_wrd[m];
        }
        if (wtot == 0) continue;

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

        if (w_do_pos) bias_wrd[c_off + y_m] = clamp_i32(bias_wrd[c_off + y_m] + step_wrd, -1024, 1024);
        for (int32_t ni = 0; ni < wn_neg; ni++) bias_wrd[c_off + neg_wrd[ni]] = clamp_i32(bias_wrd[c_off + neg_wrd[ni]] - step_wrd, -1024, 1024);
        for (uint8_t j = 0; j < kw; j++) {
            uint32_t wid = wrow_ids[j];
            for (uint32_t p = w_rp[wid], p1 = w_rp[wid + 1]; p < p1; p++) {
                int32_t col = (int32_t)w_ci[p];
                if (w_do_pos && col == y_m) w_val[p] = clamp_i16((int32_t)w_val[p] + step_wrd, -w_clamp, w_clamp);
                else if (neg_wrd_f[col]) w_val[p] = clamp_i16((int32_t)w_val[p] - step_wrd, -w_clamp, w_clamp);
            }
        }
        if (sm && st_step > 0) {
            uint64_t tmp = sm;
            while (tmp) {
                int b = __builtin_ctzll(tmp); tmp &= tmp - 1;
                uint32_t srow_id = (uint32_t)b * (uint32_t)C_cls + (uint32_t)y_c;
                for (uint32_t p = ws_rp[srow_id], p1 = ws_rp[srow_id + 1]; p < p1; p++) {
                    int32_t col = (int32_t)ws_ci[p];
                    if (w_do_pos && col == y_m) ws_val[p] = clamp_i16((int32_t)ws_val[p] + st_step, -w_clamp, w_clamp);
                    else if (neg_wrd_f[col]) ws_val[p] = clamp_i16((int32_t)ws_val[p] - st_step, -w_clamp, w_clamp);
                }
            }
        }
        if (ec > 0 && echo_step > 0) {
            for (uint8_t j = 0; j < ec; j++) {
                if ((int32_t)tok_to_cls[et[j]] != y_c) continue;
                int32_t ml = (int32_t)tok_to_loc[et[j]]; uint8_t ch = ech[j];
                if (w_do_pos && ml == y_m) w_echo_wrd[ch] = clamp_i32(w_echo_wrd[ch] + echo_step, 0, echo_wrd_cap[ch]);
                else if (neg_wrd_f[ml]) w_echo_wrd[ch] = clamp_i32(w_echo_wrd[ch] - echo_step, 0, echo_wrd_cap[ch]);
            }
        }
        for (int32_t ni = 0; ni < wn_neg; ni++) neg_wrd_f[neg_wrd[ni]] = 0;
    }
}

/* ======================================================================================
 * 4. BIT-EXACT INT8 EVALUATION (EXACT CHAIN-RULE BPB + GENUINE CAUSAL TOP-4 DECODE!)
 * ====================================================================================== */

/* Fast open-addressing hash lookup for Stage-2 specialist key -> wrd_cid (zero peeks at y_pos!) */
static inline uint32_t ht_lookup(const uint64_t *ht_keys, const uint32_t *ht_vals, uint64_t ht_mask, uint64_t key) {
    /* Mix key with splitmix64 finalizer */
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

void build_hash_table_c(
    int32_t         n_entries,
    const uint64_t *keys,
    const uint32_t *vals,
    uint64_t       *ht_keys,
    uint32_t       *ht_vals,
    uint64_t        ht_size
) {
    uint64_t ht_mask = ht_size - 1ULL;
    memset(ht_keys, 0, (size_t)ht_size * sizeof(uint64_t));
    for (int32_t i = 0; i < n_entries; i++) {
        uint64_t key = keys[i];
        if (key == 0ULL) continue;
        uint64_t h = key;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        h *= 0x94d049bb133111ebULL;
        h ^= h >> 31;
        uint64_t slot = h & ht_mask;
        while (ht_keys[slot] != 0ULL) {
            slot = (slot + 1ULL) & ht_mask;
        }
        ht_keys[slot] = key;
        ht_vals[slot] = vals[i];
    }
}

/*
 * Scores both Stage 1 (exact 256-way scores for BPB) and Stage 2 (exact M_c-way scores for true class
 * BPB), AND ALSO performs genuine causal end-to-end decoding (NEVER peeking at y_pos!) using Top-6
 * candidate concept classes + hash lookup for Stage-2 clauses to compute exact Top-1 / Top-3 word
 * accuracy AND true bare-C single-token decode latency over V=8,192 whole words!
 *
 * is_sparse == 0 -> uses W_cls_i8/W_cls_st_i8/W_wrd_i8/W_wrd_st_i8 dense arrays
 * is_sparse == 1 -> uses CSR uint8-col + int8-val sparse arrays
 */
void eval_factorized_int8(
    int32_t         N,
    int32_t         V,
    int32_t         C_cls,
    int32_t         K_cls_max,
    int32_t         K_wrd_max,
    int32_t         E_max,
    int32_t         is_sparse,
    const uint16_t *val_ids,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const uint16_t *cls_members,   /* [V] -> inverse map (cls_off[c] + m) -> token ID */
    const uint32_t *cls_cids,
    const uint8_t  *cls_ccnt,
    const uint32_t *wrd_true_cids, /* [N * K_wrd_max] -> true-class specialist cids (for exact BPB) */
    const uint8_t  *wrd_true_ccnt,
    const uint64_t *wrd_base_keys, /* [N * K_wrd_max] -> context keys WITHOUT class_id (packed in low 8 bits!) */
    const uint8_t  *wrd_base_cnt,
    const uint64_t *ht_keys,       /* open-addressing hash table for (base_key | c) -> wrd_cid */
    const uint32_t *ht_vals,
    uint64_t        ht_mask,
    const uint64_t *s_mask,
    const uint16_t *e_tok,
    const uint8_t  *e_ch,
    const uint8_t  *e_cnt,
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
    /* Dense int8 pointers (used when is_sparse == 0) */
    const int8_t   *W_cls_i8,
    const int8_t   *W_cls_st_i8,
    const int8_t   *W_wrd_i8,
    const uint64_t *wrd_row_off,
    const int8_t   *W_wrd_st_i8,
    /* Sparse int8 CSR pointers (used when is_sparse == 1) */
    const uint32_t *c_rp,  const uint8_t *c_ci,  const int8_t *c_vi8,
    const uint32_t *cs_rp, const uint8_t *cs_ci, const int8_t *cs_vi8,
    const uint32_t *w_rp,  const uint8_t *w_ci,  const int8_t *w_vi8,
    const uint32_t *ws_rp, const uint8_t *ws_ci, const int8_t *ws_vi8,
    /* Shared bias & echo */
    const int32_t  *bias_cls,
    const int32_t  *w_echo_cls,
    const int32_t  *bias_wrd,
    const int32_t  *w_echo_wrd,
    /* Outputs */
    int32_t        *out_cls_scores, /* [N * C_cls] */
    int32_t        *out_wrd_scores, /* [sum M_{c_true}] flat ragged */
    const uint32_t *out_wrd_off,    /* [N + 1] */
    int32_t        *out_top1_cnt,
    int32_t        *out_top3_cnt,
    uint64_t       *out_decode_ns   /* genuine causal V=8,192 decode latency (zero peeking!) */
) {
    int32_t top1 = 0, top3 = 0;
    int32_t sc_wrd[256];
    int32_t lut_max = exp_lut_len - 1;
    uint64_t total_decode_ns = 0;

    for (int32_t idx = 1; idx < N; idx++) {
        uint16_t y_tok = val_ids[idx];
        int32_t y_c = (int32_t)tok_to_cls[y_tok];
        uint16_t true_coff = cls_off[y_c];
        int32_t true_Mc = (int32_t)(cls_off[y_c + 1] - true_coff);

        uint64_t sm = s_mask[idx];
        uint8_t ec = e_cnt[idx];
        const uint16_t *et = e_tok + (size_t)idx * (size_t)E_max;
        const uint8_t  *ech = e_ch + (size_t)idx * (size_t)E_max;

        /* ---------- Start genuine causal decode timer ---------- */
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);

        /* 1. Stage 1: score all 256 concept classes */
        int32_t *sc_c = out_cls_scores + (size_t)idx * (size_t)C_cls;
        memcpy(sc_c, bias_cls, (size_t)C_cls * sizeof(int32_t));
        uint8_t kc = cls_ccnt[idx];
        const uint32_t *crow = cls_cids + (size_t)idx * (size_t)K_cls_max;

        if (!is_sparse) {
            for (uint8_t j = 0; j < kc; j++) {
                const int8_t *wrow = W_cls_i8 + (size_t)crow[j] * (size_t)C_cls;
                for (int32_t c = 0; c < C_cls; c++) sc_c[c] += ((int32_t)wrow[c]) << 2;
            }
            if (sm) {
                uint64_t tmp = sm;
                while (tmp) {
                    int b = __builtin_ctzll(tmp); tmp &= tmp - 1;
                    const int8_t *srow = W_cls_st_i8 + (size_t)b * (size_t)C_cls;
                    for (int32_t c = 0; c < C_cls; c++) sc_c[c] += ((int32_t)srow[c]) << 2;
                }
            }
        } else {
            for (uint8_t j = 0; j < kc; j++) {
                uint32_t cid = crow[j];
                for (uint32_t p = c_rp[cid], p1 = c_rp[cid + 1]; p < p1; p++) sc_c[c_ci[p]] += ((int32_t)c_vi8[p]) << 2;
            }
            if (sm) {
                uint64_t tmp = sm;
                while (tmp) {
                    int b = __builtin_ctzll(tmp); tmp &= tmp - 1;
                    for (uint32_t p = cs_rp[b], p1 = cs_rp[b + 1]; p < p1; p++) sc_c[cs_ci[p]] += ((int32_t)cs_vi8[p]) << 2;
                }
            }
        }
        /* Concept cache */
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

        /* 2. Causal Top-6 concept class selection (pure integer, zero peeking at y_pos!) */
        int32_t top_c[6] = {-1, -1, -1, -1, -1, -1};
        int32_t top_s[6] = {-1000000000, -1000000000, -1000000000, -1000000000, -1000000000, -1000000000};
        for (int32_t c = 0; c < C_cls; c++) {
            int32_t s = sc_c[c];
            if (s <= top_s[5]) continue;
            int pos = 5;
            while (pos > 0 && s > top_s[pos - 1]) {
                top_s[pos] = top_s[pos - 1];
                top_c[pos] = top_c[pos - 1];
                pos--;
            }
            top_s[pos] = s;
            top_c[pos] = c;
        }
        int32_t c_max_s = top_s[0];

        /* 3. Score Stage 2 across Top-6 causal concept classes -> exact pure-integer joint Q16 ranking! */
        uint64_t best_p[3] = {0ULL, 0ULL, 0ULL};
        uint16_t best_tok[3] = {0, 0, 0};
        uint8_t n_base = wrd_base_cnt[idx];
        const uint64_t *bkeys = wrd_base_keys + (size_t)idx * (size_t)K_wrd_max;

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
                /* Singleton class: conditional prob = 1.0 (65536 Q16) */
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
                uint32_t wid = ht_lookup(ht_keys, ht_vals, ht_mask, bkeys[j] | (uint64_t)(uint8_t)ck);
                if (wid == 0xFFFFFFFFu) continue;
                if (!is_sparse) {
                    const int8_t *rptr = W_wrd_i8 + wrd_row_off[wid];
                    for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)rptr[m]) << 2;
                } else {
                    for (uint32_t p = w_rp[wid], p1 = w_rp[wid + 1]; p < p1; p++) sc_wrd[w_ci[p]] += ((int32_t)w_vi8[p]) << 2;
                }
            }
            if (sm) {
                uint64_t tmp = sm;
                while (tmp) {
                    int b = __builtin_ctzll(tmp); tmp &= tmp - 1;
                    if (!is_sparse) {
                        const int8_t *srow = W_wrd_st_i8 + (size_t)b * (size_t)V + coff;
                        for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)srow[m]) << 2;
                    } else {
                        uint32_t srow_id = (uint32_t)b * (uint32_t)C_cls + (uint32_t)ck;
                        for (uint32_t p = ws_rp[srow_id], p1 = ws_rp[srow_id + 1]; p < p1; p++) sc_wrd[ws_ci[p]] += ((int32_t)ws_vi8[p]) << 2;
                    }
                }
            }
            for (uint8_t j = 0; j < ec; j++) {
                if ((int32_t)tok_to_cls[et[j]] == ck) sc_wrd[tok_to_loc[et[j]]] += w_echo_wrd[ech[j]];
            }

            /* Pure-integer normalized conditional Q16 probability inside class ck */
            int32_t wm_max = sc_wrd[0];
            for (int32_t m = 1; m < Mc; m++) if (sc_wrd[m] > wm_max) wm_max = sc_wrd[m];
            uint64_t wtot = 0;
            int32_t q_loc[256];
            for (int32_t m = 0; m < Mc; m++) {
                int32_t g = wm_max - sc_wrd[m]; if (g > lut_max) g = lut_max;
                q_loc[m] = exp_lut[g];
                wtot += (uint64_t)q_loc[m];
            }
            if (wtot == 0) continue;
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
        total_decode_ns += (uint64_t)(t1.tv_sec - t0.tv_sec) * 1000000000ULL + (uint64_t)(t1.tv_nsec - t0.tv_nsec);
        /* ---------- End genuine causal decode timer ---------- */

        if (best_tok[0] == y_tok) { top1++; top3++; }
        else if (best_tok[1] == y_tok || best_tok[2] == y_tok) { top3++; }

        /* 4. Exact Stage-2 scores for true class y_c (for exact chain-rule lossless BPB!) */
        int32_t *out_w = out_wrd_scores + out_wrd_off[idx];
        if (true_Mc == 1) {
            out_w[0] = 0;
        } else {
            memcpy(out_w, bias_wrd + true_coff, (size_t)true_Mc * sizeof(int32_t));
            uint8_t kw = wrd_true_ccnt[idx];
            const uint32_t *wrow_ids = wrd_true_cids + (size_t)idx * (size_t)K_wrd_max;
            for (uint8_t j = 0; j < kw; j++) {
                uint32_t wid = wrow_ids[j];
                if (!is_sparse) {
                    const int8_t *rptr = W_wrd_i8 + wrd_row_off[wid];
                    for (int32_t m = 0; m < true_Mc; m++) out_w[m] += ((int32_t)rptr[m]) << 2;
                } else {
                    for (uint32_t p = w_rp[wid], p1 = w_rp[wid + 1]; p < p1; p++) out_w[w_ci[p]] += ((int32_t)w_vi8[p]) << 2;
                }
            }
            if (sm) {
                uint64_t tmp = sm;
                while (tmp) {
                    int b = __builtin_ctzll(tmp); tmp &= tmp - 1;
                    if (!is_sparse) {
                        const int8_t *srow = W_wrd_st_i8 + (size_t)b * (size_t)V + true_coff;
                        for (int32_t m = 0; m < true_Mc; m++) out_w[m] += ((int32_t)srow[m]) << 2;
                    } else {
                        uint32_t srow_id = (uint32_t)b * (uint32_t)C_cls + (uint32_t)y_c;
                        for (uint32_t p = ws_rp[srow_id], p1 = ws_rp[srow_id + 1]; p < p1; p++) out_w[ws_ci[p]] += ((int32_t)ws_vi8[p]) << 2;
                    }
                }
            }
            for (uint8_t j = 0; j < ec; j++) {
                if ((int32_t)tok_to_cls[et[j]] == y_c) out_w[tok_to_loc[et[j]]] += w_echo_wrd[ech[j]];
            }
        }
    }

    *out_top1_cnt = top1;
    *out_top3_cnt = top3;
    *out_decode_ns = total_decode_ns;
}

/*
 * Pure-integer single-token causal top-8 candidate decoder for zero-float live prose generation.
 * Applies optional integer recency penalty to recently generated tokens (excluding top-16 glue).
 */
void decode_next_causal_int8(
    int32_t         V,
    int32_t         C_cls,
    int32_t         is_sparse,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const uint16_t *cls_members,
    const uint32_t *cls_cids,
    int32_t         kc,
    const uint64_t *bkeys,
    int32_t         n_base,
    const uint64_t *ht_keys,
    const uint32_t *ht_vals,
    uint64_t        ht_mask,
    uint64_t        sm,
    const uint16_t *et,
    const uint8_t  *ech,
    int32_t         ec,
    const uint16_t *recent_toks,
    int32_t         n_recent,
    int32_t         recency_pen,
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
    const int8_t   *W_cls_i8,
    const int8_t   *W_cls_st_i8,
    const int8_t   *W_wrd_i8,
    const uint64_t *wrd_row_off,
    const int8_t   *W_wrd_st_i8,
    const uint32_t *c_rp,  const uint8_t *c_ci,  const int8_t *c_vi8,
    const uint32_t *cs_rp, const uint8_t *cs_ci, const int8_t *cs_vi8,
    const uint32_t *w_rp,  const uint8_t *w_ci,  const int8_t *w_vi8,
    const uint32_t *ws_rp, const uint8_t *ws_ci, const int8_t *ws_vi8,
    const int32_t  *bias_cls,
    const int32_t  *w_echo_cls,
    const int32_t  *bias_wrd,
    const int32_t  *w_echo_wrd,
    uint16_t       *out_toks,  /* [8] */
    uint64_t       *out_probs  /* [8] */
) {
    int32_t sc_c[256], sc_wrd[256], q_loc[256];
    int32_t lut_max = exp_lut_len - 1;
    memcpy(sc_c, bias_cls, (size_t)C_cls * sizeof(int32_t));

    if (!is_sparse) {
        for (int32_t j = 0; j < kc; j++) {
            const int8_t *wrow = W_cls_i8 + (size_t)cls_cids[j] * (size_t)C_cls;
            for (int32_t c = 0; c < C_cls; c++) sc_c[c] += ((int32_t)wrow[c]) << 2;
        }
        if (sm) {
            uint64_t tmp = sm;
            while (tmp) {
                int b = __builtin_ctzll(tmp); tmp &= tmp - 1;
                const int8_t *srow = W_cls_st_i8 + (size_t)b * (size_t)C_cls;
                for (int32_t c = 0; c < C_cls; c++) sc_c[c] += ((int32_t)srow[c]) << 2;
            }
        }
    } else {
        for (int32_t j = 0; j < kc; j++) {
            uint32_t cid = cls_cids[j];
            for (uint32_t p = c_rp[cid], p1 = c_rp[cid + 1]; p < p1; p++) sc_c[c_ci[p]] += ((int32_t)c_vi8[p]) << 2;
        }
        if (sm) {
            uint64_t tmp = sm;
            while (tmp) {
                int b = __builtin_ctzll(tmp); tmp &= tmp - 1;
                for (uint32_t p = cs_rp[b], p1 = cs_rp[b + 1]; p < p1; p++) sc_c[cs_ci[p]] += ((int32_t)cs_vi8[p]) << 2;
            }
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

    int32_t top_c[8] = {-1,-1,-1,-1,-1,-1,-1,-1};
    int32_t top_s[8] = {-1000000000,-1000000000,-1000000000,-1000000000,-1000000000,-1000000000,-1000000000,-1000000000};
    for (int32_t c = 0; c < C_cls; c++) {
        int32_t s = sc_c[c];
        if (s <= top_s[7]) continue;
        int pos = 7;
        while (pos > 0 && s > top_s[pos - 1]) {
            top_s[pos] = top_s[pos - 1]; top_c[pos] = top_c[pos - 1]; pos--;
        }
        top_s[pos] = s; top_c[pos] = c;
    }
    int32_t c_max_s = top_s[0];

    for (int i = 0; i < 8; i++) { out_toks[i] = 0; out_probs[i] = 0ULL; }

    for (int k = 0; k < 8; k++) {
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
            if (jp > out_probs[7]) {
                int pos = 7;
                while (pos > 0 && jp > out_probs[pos - 1]) {
                    out_probs[pos] = out_probs[pos - 1]; out_toks[pos] = out_toks[pos - 1]; pos--;
                }
                out_probs[pos] = jp; out_toks[pos] = tok_id;
            }
            continue;
        }
        memcpy(sc_wrd, bias_wrd + coff, (size_t)Mc * sizeof(int32_t));
        for (int32_t j = 0; j < n_base; j++) {
            uint32_t wid = ht_lookup(ht_keys, ht_vals, ht_mask, bkeys[j] | (uint64_t)(uint8_t)ck);
            if (wid == 0xFFFFFFFFu) continue;
            if (!is_sparse) {
                const int8_t *rptr = W_wrd_i8 + wrd_row_off[wid];
                for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)rptr[m]) << 2;
            } else {
                for (uint32_t p = w_rp[wid], p1 = w_rp[wid + 1]; p < p1; p++) sc_wrd[w_ci[p]] += ((int32_t)w_vi8[p]) << 2;
            }
        }
        if (sm) {
            uint64_t tmp = sm;
            while (tmp) {
                int b = __builtin_ctzll(tmp); tmp &= tmp - 1;
                if (!is_sparse) {
                    const int8_t *srow = W_wrd_st_i8 + (size_t)b * (size_t)V + coff;
                    for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)srow[m]) << 2;
                } else {
                    uint32_t srow_id = (uint32_t)b * (uint32_t)C_cls + (uint32_t)ck;
                    for (uint32_t p = ws_rp[srow_id], p1 = ws_rp[srow_id + 1]; p < p1; p++) sc_wrd[ws_ci[p]] += ((int32_t)ws_vi8[p]) << 2;
                }
            }
        }
        for (int32_t j = 0; j < ec; j++) {
            if ((int32_t)tok_to_cls[et[j]] == ck) sc_wrd[tok_to_loc[et[j]]] += w_echo_wrd[ech[j]];
        }
        if (recency_pen > 0) {
            for (int32_t r = 0; r < n_recent; r++) {
                uint16_t rt = recent_toks[r];
                if ((int32_t)tok_to_cls[rt] == ck) sc_wrd[tok_to_loc[rt]] -= recency_pen;
            }
        }
        int32_t wm_max = sc_wrd[0];
        for (int32_t m = 1; m < Mc; m++) if (sc_wrd[m] > wm_max) wm_max = sc_wrd[m];
        uint64_t wtot = 0;
        for (int32_t m = 0; m < Mc; m++) {
            int32_t g = wm_max - sc_wrd[m]; if (g > lut_max) g = lut_max;
            q_loc[m] = exp_lut[g]; wtot += (uint64_t)q_loc[m];
        }
        if (wtot == 0) continue;
        for (int32_t m = 0; m < Mc; m++) {
            uint64_t jp = (p_cls_q * (((uint64_t)(uint32_t)q_loc[m]) << 16)) / wtot;
            if (jp > out_probs[7]) {
                uint16_t tok_id = cls_members[coff + m];
                int pos = 7;
                while (pos > 0 && jp > out_probs[pos - 1]) {
                    out_probs[pos] = out_probs[pos - 1]; out_toks[pos] = out_toks[pos - 1]; pos--;
                }
                out_probs[pos] = jp; out_toks[pos] = tok_id;
            }
        }
    }
}
