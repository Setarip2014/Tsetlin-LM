/*
 * tsetlin_v14_kernel.c — Pure-C99 Zero-Float Integer Boltzmann Tsetlin-LM Kernel
 *
 * ZERO floats, ZERO doubles, ZERO backpropagation, ZERO libm inside training or inference.
 * Implements exact Q16 EXP_LUT Boltzmann Tsetlin feedback (identical math to v11/v12/v13)
 * with exact multiplication-based probability comparison (zero divisions in the V-loop),
 * dense int16 training, integer L1 shrinkage, and compact CSR int8 sparse recalibration + eval.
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

void quantize_i16_to_i8(const int16_t *src, int8_t *dst, uint64_t n, int32_t shift_div) {
    /* Round-to-nearest integer quantization from [-508, +508] to [-127, +127] (shift_div=4). */
    int32_t half = shift_div / 2;
    for (uint64_t i = 0; i < n; i++) {
        int32_t v = src[i];
        int32_t q = (v >= 0) ? ((v + half) / shift_div) : ((v - half) / shift_div);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        dst[i] = (int8_t)q;
    }
}

void train_epoch_dense(
    int32_t N,
    int32_t V,
    int32_t n_C,
    int32_t n_S,
    int32_t n_E,
    int32_t K_max,
    int32_t E_max,
    const uint32_t *perm,
    const uint32_t *c_ids,
    const uint8_t  *c_cnt,
    const uint64_t *s_mask,
    const uint16_t *e_tok,
    const uint8_t  *e_ch,
    const uint8_t  *e_cnt,
    const uint16_t *y_arr,
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
    int16_t        *W,
    int16_t        *W_st,
    int32_t        *bias,
    int32_t        *w_echo,
    const int32_t  *echo_cap,
    int32_t         step_sz,
    int32_t         st_step,
    int32_t         echo_step,
    int32_t         w_clamp,
    uint64_t        seed
) {
    int32_t *scores = (int32_t *)malloc((size_t)V * sizeof(int32_t));
    int32_t *q_arr  = (int32_t *)malloc((size_t)V * sizeof(int32_t));
    int32_t *neg_cols = (int32_t *)malloc((size_t)V * sizeof(int32_t));
    uint8_t *neg_flag = (uint8_t *)calloc((size_t)V, 1);
    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;
    int32_t lut_max = exp_lut_len - 1;
    (void)n_C;
    (void)n_S;
    (void)n_E;

    for (int32_t si = 0; si < N; si++) {
        uint32_t idx = perm[si];
        int32_t y_pos = (int32_t)y_arr[idx];

        /* 1. Accumulate pure-integer scores */
        memcpy(scores, bias, (size_t)V * sizeof(int32_t));

        uint8_t kc = c_cnt[idx];
        const uint32_t *c_row = c_ids + (size_t)idx * (size_t)K_max;
        for (uint8_t j = 0; j < kc; j++) {
            const int16_t *wrow = W + (size_t)c_row[j] * (size_t)V;
            for (int32_t v = 0; v < V; v++) {
                scores[v] += (int32_t)wrow[v];
            }
        }

        uint64_t sm = s_mask[idx];
        if (sm) {
            uint64_t tmp = sm;
            while (tmp) {
                int b = __builtin_ctzll(tmp);
                tmp &= tmp - 1;
                const int16_t *srow = W_st + (size_t)b * (size_t)V;
                for (int32_t v = 0; v < V; v++) {
                    scores[v] += (int32_t)srow[v];
                }
            }
        }

        uint8_t ec = e_cnt[idx];
        const uint16_t *et = e_tok + (size_t)idx * (size_t)E_max;
        const uint8_t  *ech = e_ch + (size_t)idx * (size_t)E_max;
        for (uint8_t j = 0; j < ec; j++) {
            scores[et[j]] += w_echo[ech[j]];
        }

        /* 2. Exact Q16 Boltzmann LUT sampling (zero floats, zero divisions!) */
        int32_t s_max = scores[0];
        for (int32_t v = 1; v < V; v++) {
            if (scores[v] > s_max) s_max = scores[v];
        }
        uint64_t tot = 0;
        for (int32_t v = 0; v < V; v++) {
            int32_t g = s_max - scores[v];
            if (g > lut_max) g = lut_max;
            int32_t qv = exp_lut[g];
            q_arr[v] = qv;
            tot += (uint64_t)qv;
        }
        if (tot == 0) continue;

        /* Sample positive & negative classes using 16-bit uniforms packed 4 per uint64 */
        int32_t n_neg = 0;
        int do_pos = 0;
        int32_t v = 0;
        while (v < V) {
            uint64_t r64 = xorshift64star(&rng);
            int32_t lim = (v + 4 <= V) ? (v + 4) : V;
            for (; v < lim; v++) {
                uint64_t r16 = r64 & 65535ULL;
                r64 >>= 16;
                uint64_t lhs = r16 * tot;
                uint64_t rhs = ((uint64_t)(uint32_t)q_arr[v]) << 16;
                if (v == y_pos) {
                    if (lhs >= rhs) do_pos = 1;
                } else {
                    if (lhs < rhs) {
                        neg_cols[n_neg++] = v;
                        neg_flag[v] = 1;
                    }
                }
            }
        }

        if (!do_pos && n_neg == 0) continue;

        /* 3. Pure-integer Boltzmann Tsetlin updates */
        if (do_pos) {
            bias[y_pos] = clamp_i32(bias[y_pos] + step_sz, -1024, 1024);
        }
        for (int32_t ni = 0; ni < n_neg; ni++) {
            int32_t c0 = neg_cols[ni];
            bias[c0] = clamp_i32(bias[c0] - step_sz, -1024, 1024);
        }

        for (uint8_t j = 0; j < kc; j++) {
            int16_t *wrow = W + (size_t)c_row[j] * (size_t)V;
            if (do_pos) {
                wrow[y_pos] = clamp_i16((int32_t)wrow[y_pos] + step_sz, -w_clamp, w_clamp);
            }
            for (int32_t ni = 0; ni < n_neg; ni++) {
                int32_t c0 = neg_cols[ni];
                wrow[c0] = clamp_i16((int32_t)wrow[c0] - step_sz, -w_clamp, w_clamp);
            }
        }

        if (sm && st_step > 0) {
            uint64_t tmp = sm;
            while (tmp) {
                int b = __builtin_ctzll(tmp);
                tmp &= tmp - 1;
                int16_t *srow = W_st + (size_t)b * (size_t)V;
                if (do_pos) {
                    srow[y_pos] = clamp_i16((int32_t)srow[y_pos] + st_step, -w_clamp, w_clamp);
                }
                for (int32_t ni = 0; ni < n_neg; ni++) {
                    int32_t c0 = neg_cols[ni];
                    srow[c0] = clamp_i16((int32_t)srow[c0] - st_step, -w_clamp, w_clamp);
                }
            }
        }

        if (ec > 0 && echo_step > 0) {
            for (uint8_t j = 0; j < ec; j++) {
                int32_t tk = (int32_t)et[j];
                uint8_t ch = ech[j];
                if (do_pos && tk == y_pos) {
                    w_echo[ch] = clamp_i32(w_echo[ch] + echo_step, 0, echo_cap[ch]);
                } else if (neg_flag[tk]) {
                    w_echo[ch] = clamp_i32(w_echo[ch] - echo_step, 0, echo_cap[ch]);
                }
            }
        }

        for (int32_t ni = 0; ni < n_neg; ni++) {
            neg_flag[neg_cols[ni]] = 0;
        }
    }

    free(scores);
    free(q_arr);
    free(neg_cols);
    free(neg_flag);
}

/*
 * Sparse CSR pure-integer masked recalibration (updates ONLY surviving pruned weights!).
 * Values stored in int16_t (scaled by 4 relative to int8_t, clamped to [-508, +508]).
 */
void recalib_epoch_sparse(
    int32_t N,
    int32_t V,
    int32_t K_max,
    int32_t E_max,
    const uint32_t *perm,
    const uint32_t *c_ids,
    const uint8_t  *c_cnt,
    const uint64_t *s_mask,
    const uint16_t *e_tok,
    const uint8_t  *e_ch,
    const uint8_t  *e_cnt,
    const uint16_t *y_arr,
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
    const uint32_t *w_row_ptr,
    const uint16_t *w_col_idx,
    int16_t        *w_val,
    const uint32_t *st_row_ptr,
    const uint16_t *st_col_idx,
    int16_t        *st_val,
    int32_t        *bias,
    int32_t        *w_echo,
    const int32_t  *echo_cap,
    int32_t         step_sz,
    int32_t         st_step,
    int32_t         echo_step,
    int32_t         w_clamp,
    uint64_t        seed
) {
    int32_t *scores   = (int32_t *)malloc((size_t)V * sizeof(int32_t));
    int32_t *q_arr    = (int32_t *)malloc((size_t)V * sizeof(int32_t));
    int32_t *neg_cols = (int32_t *)malloc((size_t)V * sizeof(int32_t));
    uint8_t *neg_flag = (uint8_t *)calloc((size_t)V, 1);
    uint64_t rng = seed ? seed : 0x517cc1b727220a95ULL;
    int32_t lut_max = exp_lut_len - 1;

    for (int32_t si = 0; si < N; si++) {
        uint32_t idx = perm[si];
        int32_t y_pos = (int32_t)y_arr[idx];

        memcpy(scores, bias, (size_t)V * sizeof(int32_t));

        uint8_t kc = c_cnt[idx];
        const uint32_t *c_row = c_ids + (size_t)idx * (size_t)K_max;
        for (uint8_t j = 0; j < kc; j++) {
            uint32_t cid = c_row[j];
            uint32_t p0 = w_row_ptr[cid], p1 = w_row_ptr[cid + 1];
            for (uint32_t p = p0; p < p1; p++) {
                scores[w_col_idx[p]] += (int32_t)w_val[p];
            }
        }

        uint64_t sm = s_mask[idx];
        if (sm) {
            uint64_t tmp = sm;
            while (tmp) {
                int b = __builtin_ctzll(tmp);
                tmp &= tmp - 1;
                uint32_t p0 = st_row_ptr[b], p1 = st_row_ptr[b + 1];
                for (uint32_t p = p0; p < p1; p++) {
                    scores[st_col_idx[p]] += (int32_t)st_val[p];
                }
            }
        }

        uint8_t ec = e_cnt[idx];
        const uint16_t *et = e_tok + (size_t)idx * (size_t)E_max;
        const uint8_t  *ech = e_ch + (size_t)idx * (size_t)E_max;
        for (uint8_t j = 0; j < ec; j++) {
            scores[et[j]] += w_echo[ech[j]];
        }

        int32_t s_max = scores[0];
        for (int32_t v = 1; v < V; v++) {
            if (scores[v] > s_max) s_max = scores[v];
        }
        uint64_t tot = 0;
        for (int32_t v = 0; v < V; v++) {
            int32_t g = s_max - scores[v];
            if (g > lut_max) g = lut_max;
            int32_t qv = exp_lut[g];
            q_arr[v] = qv;
            tot += (uint64_t)qv;
        }
        if (tot == 0) continue;

        int32_t n_neg = 0;
        int do_pos = 0;
        int32_t v = 0;
        while (v < V) {
            uint64_t r64 = xorshift64star(&rng);
            int32_t lim = (v + 4 <= V) ? (v + 4) : V;
            for (; v < lim; v++) {
                uint64_t r16 = r64 & 65535ULL;
                r64 >>= 16;
                uint64_t lhs = r16 * tot;
                uint64_t rhs = ((uint64_t)(uint32_t)q_arr[v]) << 16;
                if (v == y_pos) {
                    if (lhs >= rhs) do_pos = 1;
                } else {
                    if (lhs < rhs) {
                        neg_cols[n_neg++] = v;
                        neg_flag[v] = 1;
                    }
                }
            }
        }

        if (!do_pos && n_neg == 0) continue;

        if (do_pos) bias[y_pos] = clamp_i32(bias[y_pos] + step_sz, -1024, 1024);
        for (int32_t ni = 0; ni < n_neg; ni++) {
            int32_t c0 = neg_cols[ni];
            bias[c0] = clamp_i32(bias[c0] - step_sz, -1024, 1024);
        }

        for (uint8_t j = 0; j < kc; j++) {
            uint32_t cid = c_row[j];
            uint32_t p0 = w_row_ptr[cid], p1 = w_row_ptr[cid + 1];
            for (uint32_t p = p0; p < p1; p++) {
                int32_t col = (int32_t)w_col_idx[p];
                if (do_pos && col == y_pos) {
                    w_val[p] = clamp_i16((int32_t)w_val[p] + step_sz, -w_clamp, w_clamp);
                } else if (neg_flag[col]) {
                    w_val[p] = clamp_i16((int32_t)w_val[p] - step_sz, -w_clamp, w_clamp);
                }
            }
        }

        if (sm && st_step > 0) {
            uint64_t tmp = sm;
            while (tmp) {
                int b = __builtin_ctzll(tmp);
                tmp &= tmp - 1;
                uint32_t p0 = st_row_ptr[b], p1 = st_row_ptr[b + 1];
                for (uint32_t p = p0; p < p1; p++) {
                    int32_t col = (int32_t)st_col_idx[p];
                    if (do_pos && col == y_pos) {
                        st_val[p] = clamp_i16((int32_t)st_val[p] + st_step, -w_clamp, w_clamp);
                    } else if (neg_flag[col]) {
                        st_val[p] = clamp_i16((int32_t)st_val[p] - st_step, -w_clamp, w_clamp);
                    }
                }
            }
        }

        if (ec > 0 && echo_step > 0) {
            for (uint8_t j = 0; j < ec; j++) {
                int32_t tk = (int32_t)et[j];
                uint8_t ch = ech[j];
                if (do_pos && tk == y_pos) {
                    w_echo[ch] = clamp_i32(w_echo[ch] + echo_step, 0, echo_cap[ch]);
                } else if (neg_flag[tk]) {
                    w_echo[ch] = clamp_i32(w_echo[ch] - echo_step, 0, echo_cap[ch]);
                }
            }
        }

        for (int32_t ni = 0; ni < n_neg; ni++) {
            neg_flag[neg_cols[ni]] = 0;
        }
    }

    free(scores);
    free(q_arr);
    free(neg_cols);
    free(neg_flag);
}

/*
 * Bit-exact int8 sparse inference across N evaluation steps.
 * Returns total elapsed nanoseconds via *elapsed_ns_out for exact bare-C single-token latency.
 * Outputs pure-int32 scores[N * V] (using bit-exact (int32_t)val_i8 << 2).
 */
void score_sparse_int8(
    int32_t N,
    int32_t V,
    int32_t K_max,
    int32_t E_max,
    const uint32_t *c_ids,
    const uint8_t  *c_cnt,
    const uint64_t *s_mask,
    const uint16_t *e_tok,
    const uint8_t  *e_ch,
    const uint8_t  *e_cnt,
    const uint32_t *w_row_ptr,
    const uint16_t *w_col_idx,
    const int8_t   *w_val_i8,
    const uint32_t *st_row_ptr,
    const uint16_t *st_col_idx,
    const int8_t   *st_val_i8,
    const int32_t  *bias,
    const int32_t  *w_echo,
    int32_t        *out_scores,
    uint64_t       *elapsed_ns_out
) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    for (int32_t idx = 0; idx < N; idx++) {
        int32_t *sc = out_scores + (size_t)idx * (size_t)V;
        memcpy(sc, bias, (size_t)V * sizeof(int32_t));

        uint8_t kc = c_cnt[idx];
        const uint32_t *c_row = c_ids + (size_t)idx * (size_t)K_max;
        for (uint8_t j = 0; j < kc; j++) {
            uint32_t cid = c_row[j];
            uint32_t p0 = w_row_ptr[cid], p1 = w_row_ptr[cid + 1];
            for (uint32_t p = p0; p < p1; p++) {
                sc[w_col_idx[p]] += ((int32_t)w_val_i8[p]) << 2;
            }
        }

        uint64_t sm = s_mask[idx];
        if (sm) {
            uint64_t tmp = sm;
            while (tmp) {
                int b = __builtin_ctzll(tmp);
                tmp &= tmp - 1;
                uint32_t p0 = st_row_ptr[b], p1 = st_row_ptr[b + 1];
                for (uint32_t p = p0; p < p1; p++) {
                    sc[st_col_idx[p]] += ((int32_t)st_val_i8[p]) << 2;
                }
            }
        }

        uint8_t ec = e_cnt[idx];
        const uint16_t *et = e_tok + (size_t)idx * (size_t)E_max;
        const uint8_t  *ech = e_ch + (size_t)idx * (size_t)E_max;
        for (uint8_t j = 0; j < ec; j++) {
            sc[et[j]] += w_echo[ech[j]];
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    *elapsed_ns_out = (uint64_t)(t1.tv_sec - t0.tv_sec) * 1000000000ULL + (uint64_t)(t1.tv_nsec - t0.tv_nsec);
}

void score_dense_int8(
    int32_t N,
    int32_t V,
    int32_t K_max,
    int32_t E_max,
    const uint32_t *c_ids,
    const uint8_t  *c_cnt,
    const uint64_t *s_mask,
    const uint16_t *e_tok,
    const uint8_t  *e_ch,
    const uint8_t  *e_cnt,
    const int8_t   *W_i8,
    const int8_t   *W_st_i8,
    const int32_t  *bias,
    const int32_t  *w_echo,
    int32_t        *out_scores,
    uint64_t       *elapsed_ns_out
) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    for (int32_t idx = 0; idx < N; idx++) {
        int32_t *sc = out_scores + (size_t)idx * (size_t)V;
        memcpy(sc, bias, (size_t)V * sizeof(int32_t));

        uint8_t kc = c_cnt[idx];
        const uint32_t *c_row = c_ids + (size_t)idx * (size_t)K_max;
        for (uint8_t j = 0; j < kc; j++) {
            const int8_t *wrow = W_i8 + (size_t)c_row[j] * (size_t)V;
            for (int32_t v = 0; v < V; v++) {
                sc[v] += ((int32_t)wrow[v]) << 2;
            }
        }

        uint64_t sm = s_mask[idx];
        if (sm) {
            uint64_t tmp = sm;
            while (tmp) {
                int b = __builtin_ctzll(tmp);
                tmp &= tmp - 1;
                const int8_t *srow = W_st_i8 + (size_t)b * (size_t)V;
                for (int32_t v = 0; v < V; v++) {
                    sc[v] += ((int32_t)srow[v]) << 2;
                }
            }
        }

        uint8_t ec = e_cnt[idx];
        const uint16_t *et = e_tok + (size_t)idx * (size_t)E_max;
        const uint8_t  *ech = e_ch + (size_t)idx * (size_t)E_max;
        for (uint8_t j = 0; j < ec; j++) {
            sc[et[j]] += w_echo[ech[j]];
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    *elapsed_ns_out = (uint64_t)(t1.tv_sec - t0.tv_sec) * 1000000000ULL + (uint64_t)(t1.tv_nsec - t0.tv_nsec);
}

/*
 * Fast pure-C99 rolling state/topic fingerprint + 5-channel dynamic article cache extractor.
 * Runs in <0.5s over 4.1M WikiText-2 tokens. ZERO floats, ZERO hardcoded English words.
 *
 * arch_mode == 0 (v12_flat):
 *   - 16-bit unsupervised discourse latch state (bits 0..13 TTL=28 latches, bits 14..15 line pos)
 *   - 4-channel rolling article echo (ch 0=4-gram, 1=3-gram, 2=2-gram, 4=rare unigram)
 * arch_mode == 1 (v14_semantic):
 *   - 64-bit rolling semantic topic register: bits 0..47 = top-4 active SEM_COARSE domains in last
 *     64 tokens (count >= 2); bits 48..50 = auto-discovered structural parity; bits 51..52 = line pos
 *   - 5-channel rolling article cache (ch 0=4-gram, 1=3-gram, 2=2-gram, 3=POS-role, 4=rare unigram)
 */
void extract_state_and_echo_c(
    int32_t         N,
    int32_t         V,
    int32_t         arch_mode,
    int32_t         E_max,
    const uint16_t *ids,
    const uint8_t  *pos_tok,     /* [V] -> 0..31 */
    const uint8_t  *sem_c_tok,   /* [V] -> 0..47 (48 = none/stop) */
    const uint8_t  *latch_tok,   /* [V] -> 0..13 or 255 (v12_flat) */
    const uint16_t *parity_toks, /* [3] -> auto-discovered parity token IDs (or 65535) */
    const uint8_t  *rare_tok,    /* [V] -> 0/1 */
    uint16_t        nl_id,
    uint64_t       *out_smask,   /* [N] */
    uint8_t        *out_toptop,  /* [N] */
    uint16_t       *out_etok,    /* [N * E_max] */
    uint8_t        *out_ech,     /* [N * E_max] */
    uint8_t        *out_ecnt     /* [N] */
) {
    (void)V;
    int16_t ttl[14];
    memset(ttl, 0, sizeof(ttl));

    uint8_t ring_sem[64];
    memset(ring_sem, 48, sizeof(ring_sem));
    int16_t topic_cnt[48];
    memset(topic_cnt, 0, sizeof(topic_cnt));

    uint8_t par[3] = {0, 0, 0};
    int32_t since_nl = 0;
    uint16_t used_tok[32];

    for (int32_t t = 0; t < N; t++) {
        if (t == 0) {
            out_smask[0] = 0;
            out_toptop[0] = (arch_mode == 1) ? 48 : 16;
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
            if (parity_toks[pi] != 65535u && prev == parity_toks[pi]) {
                par[pi] ^= 1u;
            }
        }

        uint64_t sm = 0;
        uint8_t top_id = (arch_mode == 1) ? 48 : 16;

        if (arch_mode == 0) {
            for (int b = 0; b < 14; b++) {
                if (ttl[b] > 0) ttl[b]--;
            }
            uint8_t lb = latch_tok[prev];
            if (lb < 14) ttl[lb] = 28;
            if (parity_toks[0] != 65535u && par[0]) sm |= 1ULL;
            int16_t best_ttl = 0;
            for (int b = 0; b < 14; b++) {
                if (ttl[b] > 0) {
                    sm |= (1ULL << b);
                    if (ttl[b] > best_ttl) {
                        best_ttl = ttl[b];
                        top_id = (uint8_t)b;
                    }
                }
            }
            if (since_nl >= 12) sm |= (1ULL << 14);
            if (since_nl >= 48) sm |= (1ULL << 15);
        } else {
            int slot = (t - 1) & 63;
            uint8_t old_sc = ring_sem[slot];
            if (old_sc < 48 && topic_cnt[old_sc] > 0) topic_cnt[old_sc]--;
            uint8_t new_sc = sem_c_tok[prev];
            ring_sem[slot] = new_sc;
            if (new_sc < 48) topic_cnt[new_sc]++;

            int best_b[4] = {-1, -1, -1, -1};
            int best_c[4] = {1, 1, 1, 1};
            for (int b = 0; b < 48; b++) {
                int c = topic_cnt[b];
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
            for (int k = 0; k < 4; k++) {
                if (best_b[k] >= 0) sm |= (1ULL << best_b[k]);
            }
            if (best_b[0] >= 0) top_id = (uint8_t)best_b[0];

            if (par[0]) sm |= (1ULL << 48);
            if (par[1]) sm |= (1ULL << 49);
            if (par[2]) sm |= (1ULL << 50);
            if (since_nl >= 12) sm |= (1ULL << 51);
            if (since_nl >= 48) sm |= (1ULL << 52);
        }

        out_smask[t] = sm;
        out_toptop[t] = top_id;

        uint16_t *et_row = out_etok + (size_t)t * (size_t)E_max;
        uint8_t  *ec_row = out_ech  + (size_t)t * (size_t)E_max;
        int32_t ec = 0;

        uint16_t t1 = ids[t - 1];
        uint16_t t2 = (t >= 2) ? ids[t - 2] : 65535u;
        uint16_t t3 = (t >= 3) ? ids[t - 3] : 65535u;
        uint16_t t4 = (t >= 4) ? ids[t - 4] : 65535u;
        uint8_t  p2 = (t >= 2) ? pos_tok[t2] : 255u;

        int32_t win_lo  = (t > 256) ? (t - 256) : 0;
        int32_t pos_lo  = (t > 128) ? (t - 128) : 0;
        int32_t rare_lo = (t > 192) ? (t - 192) : 0;

        int32_t ctx_cap = (E_max > 6) ? 6 : E_max;
        for (int32_t p = t - 2; p >= win_lo && ec < ctx_cap; p--) {
            if (ids[p] != t1) continue;
            uint8_t ch = 255u;
            if (p >= 3 && ids[p - 1] == t2 && ids[p - 2] == t3 && ids[p - 3] == t4) {
                ch = 0u;
            } else if (p >= 2 && ids[p - 1] == t2 && ids[p - 2] == t3) {
                ch = 1u;
            } else if (p >= 1 && ids[p - 1] == t2) {
                ch = 2u;
            } else if (arch_mode == 1 && p >= 1 && p >= pos_lo && pos_tok[ids[p - 1]] == p2) {
                ch = 3u;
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
