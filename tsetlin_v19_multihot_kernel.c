/*
 * tsetlin_v19_multihot_kernel.c — Pure-C99 Zero-Float Multi-Hot Distributed Bit-Code &
 * Error-Driven Concept-Splitting Boltzmann Tsetlin-LM (V = 8,192).
 *
 * ZERO floats, ZERO doubles, ZERO backpropagation, ZERO libm inside training, surprise audit,
 * error-driven splitting, or causal inference.
 *
 * Pure-Integer Variance-Normalized Scaling (bit-exact between int16 training & int8 eval!):
 *   - Anchored lexical/concept clauses (W_cls, W_wrd):   1.00x scale -> int16 (+0), int8 (<< 2)
 *   - Multi-Hot Doc State (W_cls_st, W_wrd_st, ~8 active): 0.50x scale -> int16 (>> 1), int8 (<< 1)
 *   - Pass-2 Error-Split Residuals (W_p2_cls, W_p2_wrd): 0.50x scale -> int16 (>> 1), int8 (<< 1)
 *   - Multi-Hot Positional Bit-Banks (W_mh1, W_mh2, 20 active): 0.25x scale -> int16 (>> 2), int8 (<< 0)
 * This prevents multi-row variance inflation and gives distributed bits quarter-integer precision!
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
 * 1. PURE-C99 MULTI-HOT 128-BIT ROLLING DOCUMENT STATE & 512-TOKEN ARTICLE CACHE
 * ====================================================================================== */

void extract_v19_multihot_state_and_cache(
    int32_t         N,
    int32_t         E_max,
    const uint16_t *ids,
    const uint8_t  *pos_tok,
    const uint8_t  *topic_tok,    /* [V] -> 0..55 (56=ignore) for exact v15 Tier 13-14 parity! */
    const uint8_t  *cls_tok,
    const uint8_t  *mh_bits,
    const uint8_t  *is_glue,
    const uint16_t *parity_toks,
    const uint8_t  *rare_tok,
    uint16_t        nl_id,
    uint8_t        *out_st_bits,  /* [N * 12] -> active state bit IDs in 0..132 */
    uint8_t        *out_st_cnt,   /* [N] */
    uint8_t        *out_doc_top,  /* [N * 2] -> top-2 multi-hot doc sem bits (0..127, 128=none) */
    uint8_t        *out_toptop,   /* [N] -> v15 dominant 56-topic ID (0..55, 56=none) */
    uint16_t       *out_etok,
    uint8_t        *out_ech,
    uint8_t        *out_ecnt
) {
    uint8_t ring_sem[96][4];
    memset(ring_sem, 255, sizeof(ring_sem));
    int16_t sem_cnt[128];
    memset(sem_cnt, 0, sizeof(sem_cnt));

    uint8_t ring_top[64];
    memset(ring_top, 56, sizeof(ring_top));
    int16_t top_cnt[56];
    memset(top_cnt, 0, sizeof(top_cnt));

    uint8_t par[3] = {0, 0, 0};
    int32_t since_nl = 0;
    uint16_t used_tok[32];

    for (int32_t t = 0; t < N; t++) {
        uint8_t *st_row = out_st_bits + (size_t)t * 12u;
        uint8_t *dt_row = out_doc_top + (size_t)t * 2u;
        if (t == 0) {
            out_st_cnt[0] = 0;
            dt_row[0] = 128u;
            dt_row[1] = 128u;
            out_toptop[0] = 56u;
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

        /* Exact v15 64-token dominant topic for Tiers 13-14 parity */
        int tslot = (t - 1) & 63;
        uint8_t old_tp = ring_top[tslot];
        if (old_tp < 56u && top_cnt[old_tp] > 0) top_cnt[old_tp]--;
        uint8_t new_tp = topic_tok[prev];
        ring_top[tslot] = new_tp;
        if (new_tp < 56u) top_cnt[new_tp]++;
        int tb0 = -1, tc0 = 1;
        for (int b = 0; b < 56; b++) {
            if (top_cnt[b] > tc0) { tc0 = top_cnt[b]; tb0 = b; }
        }
        out_toptop[t] = (tb0 >= 0) ? (uint8_t)tb0 : 56u;

        /* 96-token multi-hot 128-bit semantic prototype histogram */
        int slot = (t - 1) % 96;
        for (int k = 0; k < 4; k++) {
            uint8_t old_b = ring_sem[slot][k];
            if (old_b < 128u && sem_cnt[old_b] > 0) sem_cnt[old_b]--;
        }
        if (!is_glue[prev]) {
            const uint8_t *mb = mh_bits + (size_t)prev * 8u + 4u;
            for (int k = 0; k < 4; k++) {
                uint8_t b = mb[k];
                if (b >= 128u) {
                    uint8_t sb = (uint8_t)(b - 128u);
                    ring_sem[slot][k] = sb;
                    sem_cnt[sb]++;
                } else {
                    ring_sem[slot][k] = 255u;
                }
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
            while (pos > 0 && c > best_c[pos - 1]) {
                best_c[pos] = best_c[pos - 1];
                best_b[pos] = best_b[pos - 1];
                pos--;
            }
            best_c[pos] = c;
            best_b[pos] = b;
        }

        uint8_t scnt = 0;
        for (int k = 0; k < 6; k++) {
            if (best_b[k] >= 0) st_row[scnt++] = (uint8_t)best_b[k];
        }
        dt_row[0] = (best_b[0] >= 0) ? (uint8_t)best_b[0] : 128u;
        dt_row[1] = (best_b[1] >= 0) ? (uint8_t)best_b[1] : 128u;
        if (par[0]) st_row[scnt++] = 128u;
        if (par[1]) st_row[scnt++] = 129u;
        if (par[2]) st_row[scnt++] = 130u;
        if (since_nl >= 10) st_row[scnt++] = 131u;
        if (since_nl >= 36) st_row[scnt++] = 132u;
        out_st_cnt[t] = scnt;

        /* 512-token dynamic article cache */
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

        int32_t ctx_cap = (E_max > 6) ? 6 : E_max;
        for (int32_t p = t - 2; p >= win_lo && ec < ctx_cap; p--) {
            if (ids[p] != t1) continue;
            uint8_t ch = 255u;
            if (p >= 2 && ids[p - 1] == t2 && ids[p - 2] == t3) ch = 0u;
            else if (p >= 1 && ids[p - 1] == t2) ch = 1u;
            else if (p >= 1 && p >= sem_lo && cls_tok[ids[p - 1]] == c2) ch = 2u;
            else if (p >= 1 && p >= sem_lo && pos_tok[ids[p - 1]] == p2) ch = 3u;
            if (ch == 255u) continue;
            uint16_t cand = ids[p + 1];
            int dup = 0;
            for (int32_t u = 0; u < ec; u++) { if (used_tok[u] == cand) { dup = 1; break; } }
            if (!dup) { used_tok[ec] = cand; et_row[ec] = cand; ec_row[ec] = ch; ec++; }
        }
        for (int32_t p = t - 1; p >= rare_lo && ec < E_max; p--) {
            uint16_t cand = ids[p];
            if (!rare_tok[cand]) continue;
            int dup = 0;
            for (int32_t u = 0; u < ec; u++) { if (used_tok[u] == cand) { dup = 1; break; } }
            if (!dup) { used_tok[ec] = cand; et_row[ec] = cand; ec_row[ec] = 4u; ec++; }
        }
        out_ecnt[t] = (uint8_t)ec;
    }
}

static inline int32_t gather_mh_rows(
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

/* ======================================================================================
 * 2. HASH TABLE HELPERS
 * ====================================================================================== */

static inline uint32_t ht_lookup(const uint64_t *ht_keys, const uint32_t *ht_vals, uint64_t ht_mask, uint64_t key) {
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
        while (ht_keys[slot] != 0ULL) slot = (slot + 1ULL) & ht_mask;
        ht_keys[slot] = key;
        ht_vals[slot] = vals[i];
    }
}

/* ======================================================================================
 * 3. PASS 1: VARIANCE-NORMALIZED MULTI-HOT DISTRIBUTED BIT-CODE TRAINING EPOCH
 * ====================================================================================== */

void train_epoch_v19_pass1(
    int32_t         N,
    int32_t         V,
    int32_t         C_cls,
    int32_t         K_cls_max,
    int32_t         K_wrd_max,
    int32_t         E_max,
    const uint32_t *perm,
    const uint16_t *ids,
    const uint8_t  *mh_bits,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const uint32_t *cls_cids,
    const uint8_t  *cls_ccnt,
    const uint32_t *wrd_cids,
    const uint8_t  *wrd_ccnt,
    const uint64_t *wrd_row_off,
    const uint8_t  *st_bits,
    const uint8_t  *st_cnt,
    const uint16_t *e_tok,
    const uint8_t  *e_ch,
    const uint8_t  *e_cnt,
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
    int16_t        *W_cls,
    int16_t        *W_mh1,
    int16_t        *W_cls_st,
    int32_t        *bias_cls,
    int32_t        *w_echo_cls,
    const int32_t  *echo_cls_cap,
    int16_t        *W_wrd,
    int16_t        *W_mh2,
    int16_t        *W_wrd_st,
    int32_t        *bias_wrd,
    int32_t        *w_echo_wrd,
    const int32_t  *echo_wrd_cap,
    int32_t         step_cls,
    int32_t         step_wrd,
    int32_t         mh_step,
    int32_t         st_step,
    int32_t         echo_step,
    int32_t         w_clamp,
    uint64_t        seed
) {
    int32_t sc_cls[256], mh_acc[256], st_acc[256], q_cls[256], neg_cls[256];
    uint8_t neg_cls_f[256];
    memset(neg_cls_f, 0, sizeof(neg_cls_f));

    int32_t sc_wrd[256], q_wrd[256], neg_wrd[256];
    uint8_t neg_wrd_f[256];
    memset(neg_wrd_f, 0, sizeof(neg_wrd_f));

    uint16_t mh_rows[24];
    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;
    int32_t lut_max = exp_lut_len - 1;

    for (int32_t si = 0; si < N; si++) {
        int32_t idx = (int32_t)perm[si];
        if (idx == 0) continue;
        uint16_t y_tok = ids[idx];
        int32_t y_c = (int32_t)tok_to_cls[y_tok];
        int32_t y_m = (int32_t)tok_to_loc[y_tok];
        uint16_t c_off = cls_off[y_c];
        int32_t M_c = (int32_t)(cls_off[y_c + 1] - c_off);

        int32_t n_mh = gather_mh_rows(idx, ids, mh_bits, mh_rows);
        uint8_t sc = st_cnt[idx];
        const uint8_t *sbits = st_bits + (size_t)idx * 12u;
        uint8_t ec = e_cnt[idx];
        const uint16_t *et = e_tok + (size_t)idx * (size_t)E_max;
        const uint8_t  *ech = e_ch + (size_t)idx * (size_t)E_max;

        /* ==================== STAGE 1 ==================== */
        memcpy(sc_cls, bias_cls, (size_t)C_cls * sizeof(int32_t));
        uint8_t kc = cls_ccnt[idx];
        const uint32_t *crow = cls_cids + (size_t)idx * (size_t)K_cls_max;
        for (uint8_t j = 0; j < kc; j++) {
            const int16_t *wrow = W_cls + (size_t)crow[j] * (size_t)C_cls;
            for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += (int32_t)wrow[c];
        }
        if (n_mh > 0) {
            memset(mh_acc, 0, (size_t)C_cls * sizeof(int32_t));
            for (int32_t j = 0; j < n_mh; j++) {
                const int16_t *mrow = W_mh1 + (size_t)mh_rows[j] * (size_t)C_cls;
                for (int32_t c = 0; c < C_cls; c++) mh_acc[c] += (int32_t)mrow[c];
            }
            for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += (mh_acc[c] >> 2);
        }
        if (sc > 0) {
            memset(st_acc, 0, (size_t)C_cls * sizeof(int32_t));
            for (uint8_t j = 0; j < sc; j++) {
                const int16_t *srow = W_cls_st + (size_t)sbits[j] * (size_t)C_cls;
                for (int32_t c = 0; c < C_cls; c++) st_acc[c] += (int32_t)srow[c];
            }
            for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += (st_acc[c] >> 1);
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
                    int16_t *wrow = W_cls + (size_t)crow[j] * (size_t)C_cls;
                    if (do_pos) wrow[y_c] = clamp_i16((int32_t)wrow[y_c] + step_cls, -w_clamp, w_clamp);
                    for (int32_t ni = 0; ni < n_neg; ni++) { int32_t c0 = neg_cls[ni]; wrow[c0] = clamp_i16((int32_t)wrow[c0] - step_cls, -w_clamp, w_clamp); }
                }
                if (mh_step > 0) {
                    for (int32_t j = 0; j < n_mh; j++) {
                        int16_t *mrow = W_mh1 + (size_t)mh_rows[j] * (size_t)C_cls;
                        if (do_pos) mrow[y_c] = clamp_i16((int32_t)mrow[y_c] + mh_step, -w_clamp, w_clamp);
                        for (int32_t ni = 0; ni < n_neg; ni++) { int32_t c0 = neg_cls[ni]; mrow[c0] = clamp_i16((int32_t)mrow[c0] - mh_step, -w_clamp, w_clamp); }
                    }
                }
                if (st_step > 0) {
                    for (uint8_t j = 0; j < sc; j++) {
                        int16_t *srow = W_cls_st + (size_t)sbits[j] * (size_t)C_cls;
                        if (do_pos) srow[y_c] = clamp_i16((int32_t)srow[y_c] + st_step, -w_clamp, w_clamp);
                        for (int32_t ni = 0; ni < n_neg; ni++) { int32_t c0 = neg_cls[ni]; srow[c0] = clamp_i16((int32_t)srow[c0] - st_step, -w_clamp, w_clamp); }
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

        /* ==================== STAGE 2 ==================== */
        if (M_c <= 1) continue;
        memcpy(sc_wrd, bias_wrd + c_off, (size_t)M_c * sizeof(int32_t));
        uint8_t kw = wrd_ccnt[idx];
        const uint32_t *wrow_ids = wrd_cids + (size_t)idx * (size_t)K_wrd_max;
        for (uint8_t j = 0; j < kw; j++) {
            const int16_t *rptr = W_wrd + wrd_row_off[wrow_ids[j]];
            for (int32_t m = 0; m < M_c; m++) sc_wrd[m] += (int32_t)rptr[m];
        }
        if (n_mh > 0) {
            memset(mh_acc, 0, (size_t)M_c * sizeof(int32_t));
            for (int32_t j = 0; j < n_mh; j++) {
                const int16_t *mrow = W_mh2 + (size_t)mh_rows[j] * (size_t)V + c_off;
                for (int32_t m = 0; m < M_c; m++) mh_acc[m] += (int32_t)mrow[m];
            }
            for (int32_t m = 0; m < M_c; m++) sc_wrd[m] += (mh_acc[m] >> 2);
        }
        if (sc > 0) {
            memset(st_acc, 0, (size_t)M_c * sizeof(int32_t));
            for (uint8_t j = 0; j < sc; j++) {
                const int16_t *srow = W_wrd_st + (size_t)sbits[j] * (size_t)V + c_off;
                for (int32_t m = 0; m < M_c; m++) st_acc[m] += (int32_t)srow[m];
            }
            for (int32_t m = 0; m < M_c; m++) sc_wrd[m] += (st_acc[m] >> 1);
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
            int16_t *rptr = W_wrd + wrd_row_off[wrow_ids[j]];
            if (w_do_pos) rptr[y_m] = clamp_i16((int32_t)rptr[y_m] + step_wrd, -w_clamp, w_clamp);
            for (int32_t ni = 0; ni < wn_neg; ni++) { int32_t m0 = neg_wrd[ni]; rptr[m0] = clamp_i16((int32_t)rptr[m0] - step_wrd, -w_clamp, w_clamp); }
        }
        if (mh_step > 0) {
            for (int32_t j = 0; j < n_mh; j++) {
                int16_t *mrow = W_mh2 + (size_t)mh_rows[j] * (size_t)V + c_off;
                if (w_do_pos) mrow[y_m] = clamp_i16((int32_t)mrow[y_m] + mh_step, -w_clamp, w_clamp);
                for (int32_t ni = 0; ni < wn_neg; ni++) { int32_t m0 = neg_wrd[ni]; mrow[m0] = clamp_i16((int32_t)mrow[m0] - mh_step, -w_clamp, w_clamp); }
            }
        }
        if (st_step > 0) {
            for (uint8_t j = 0; j < sc; j++) {
                int16_t *srow = W_wrd_st + (size_t)sbits[j] * (size_t)V + c_off;
                if (w_do_pos) srow[y_m] = clamp_i16((int32_t)srow[y_m] + st_step, -w_clamp, w_clamp);
                for (int32_t ni = 0; ni < wn_neg; ni++) { int32_t m0 = neg_wrd[ni]; srow[m0] = clamp_i16((int32_t)srow[m0] - st_step, -w_clamp, w_clamp); }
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
 * 4. FROZEN PASS-1 PURE-INTEGER BOLTZMANN SURPRISE AUDIT (BIT-EXACT INT8 SCALING!)
 * ====================================================================================== */

void audit_v19_pass1_surprise(
    int32_t         N,
    int32_t         V,
    int32_t         C_cls,
    int32_t         K_cls_max,
    int32_t         K_wrd_max,
    int32_t         E_max,
    const uint16_t *ids,
    const uint8_t  *mh_bits,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const uint32_t *cls_cids,
    const uint8_t  *cls_ccnt,
    const uint32_t *wrd_cids,
    const uint8_t  *wrd_ccnt,
    const uint64_t *wrd_row_off,
    const uint8_t  *st_bits,
    const uint8_t  *st_cnt,
    const uint16_t *e_tok,
    const uint8_t  *e_ch,
    const uint8_t  *e_cnt,
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
    const uint16_t *log2_q16_lut,
    const int8_t   *W_cls_i8,
    const int8_t   *W_mh1_i8,
    const int8_t   *W_cls_st_i8,
    const int32_t  *bias_cls,
    const int32_t  *w_echo_cls,
    const int8_t   *W_wrd_i8,
    const int8_t   *W_mh2_i8,
    const int8_t   *W_wrd_st_i8,
    const int32_t  *bias_wrd,
    const int32_t  *w_echo_wrd,
    uint16_t       *out_surp1,
    uint16_t       *out_surp2
) {
    int32_t sc_cls[256], sc_wrd[256];
    uint16_t mh_rows[24];
    int32_t lut_max = exp_lut_len - 1;
    out_surp1[0] = 0;
    out_surp2[0] = 0;

    for (int32_t idx = 1; idx < N; idx++) {
        uint16_t y_tok = ids[idx];
        int32_t y_c = (int32_t)tok_to_cls[y_tok];
        int32_t y_m = (int32_t)tok_to_loc[y_tok];
        uint16_t c_off = cls_off[y_c];
        int32_t M_c = (int32_t)(cls_off[y_c + 1] - c_off);

        int32_t n_mh = gather_mh_rows(idx, ids, mh_bits, mh_rows);
        uint8_t sc = st_cnt[idx];
        const uint8_t *sbits = st_bits + (size_t)idx * 12u;
        uint8_t ec = e_cnt[idx];
        const uint16_t *et = e_tok + (size_t)idx * (size_t)E_max;
        const uint8_t  *ech = e_ch + (size_t)idx * (size_t)E_max;

        /* Stage 1 frozen int8 score: W_cls(<<2) + W_mh1(<<0) + W_cls_st(<<1) */
        memcpy(sc_cls, bias_cls, (size_t)C_cls * sizeof(int32_t));
        uint8_t kc = cls_ccnt[idx];
        const uint32_t *crow = cls_cids + (size_t)idx * (size_t)K_cls_max;
        for (uint8_t j = 0; j < kc; j++) {
            const int8_t *wrow = W_cls_i8 + (size_t)crow[j] * (size_t)C_cls;
            for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += ((int32_t)wrow[c]) << 2;
        }
        for (int32_t j = 0; j < n_mh; j++) {
            const int8_t *mrow = W_mh1_i8 + (size_t)mh_rows[j] * (size_t)C_cls;
            for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += (int32_t)mrow[c];
        }
        for (uint8_t j = 0; j < sc; j++) {
            const int8_t *srow = W_cls_st_i8 + (size_t)sbits[j] * (size_t)C_cls;
            for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += ((int32_t)srow[c]) << 1;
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
        int32_t q_y = 0;
        for (int32_t c = 0; c < C_cls; c++) {
            int32_t g = s_max - sc_cls[c]; if (g > lut_max) g = lut_max;
            int32_t qv = exp_lut[g];
            if (c == y_c) q_y = qv;
            tot += (uint64_t)qv;
        }
        uint32_t p1_q16 = (tot > 0) ? (uint32_t)((((uint64_t)(uint32_t)q_y) << 16) / tot) : 0u;
        if (p1_q16 > 65536u) p1_q16 = 65536u;
        out_surp1[idx] = log2_q16_lut[p1_q16];

        if (M_c <= 1) { out_surp2[idx] = 0; continue; }
        memcpy(sc_wrd, bias_wrd + c_off, (size_t)M_c * sizeof(int32_t));
        uint8_t kw = wrd_ccnt[idx];
        const uint32_t *wrow_ids = wrd_cids + (size_t)idx * (size_t)K_wrd_max;
        for (uint8_t j = 0; j < kw; j++) {
            const int8_t *rptr = W_wrd_i8 + wrd_row_off[wrow_ids[j]];
            for (int32_t m = 0; m < M_c; m++) sc_wrd[m] += ((int32_t)rptr[m]) << 2;
        }
        for (int32_t j = 0; j < n_mh; j++) {
            const int8_t *mrow = W_mh2_i8 + (size_t)mh_rows[j] * (size_t)V + c_off;
            for (int32_t m = 0; m < M_c; m++) sc_wrd[m] += (int32_t)mrow[m];
        }
        for (uint8_t j = 0; j < sc; j++) {
            const int8_t *srow = W_wrd_st_i8 + (size_t)sbits[j] * (size_t)V + c_off;
            for (int32_t m = 0; m < M_c; m++) sc_wrd[m] += ((int32_t)srow[m]) << 1;
        }
        for (uint8_t j = 0; j < ec; j++) {
            if ((int32_t)tok_to_cls[et[j]] == y_c) sc_wrd[tok_to_loc[et[j]]] += w_echo_wrd[ech[j]];
        }
        int32_t wm_max = sc_wrd[0];
        for (int32_t m = 1; m < M_c; m++) if (sc_wrd[m] > wm_max) wm_max = sc_wrd[m];
        uint64_t wtot = 0;
        int32_t wq_y = 0;
        for (int32_t m = 0; m < M_c; m++) {
            int32_t g = wm_max - sc_wrd[m]; if (g > lut_max) g = lut_max;
            int32_t qv = exp_lut[g];
            if (m == y_m) wq_y = qv;
            wtot += (uint64_t)qv;
        }
        uint32_t p2_q16 = (wtot > 0) ? (uint32_t)((((uint64_t)(uint32_t)wq_y) << 16) / wtot) : 0u;
        if (p2_q16 > 65536u) p2_q16 = 65536u;
        out_surp2[idx] = log2_q16_lut[p2_q16];
    }
}

/* ======================================================================================
 * 5. PASS 2: ERROR-DRIVEN RESIDUAL BOLTZMANN TRAINING (0.5x SCALED RESIDUAL ON FROZEN P1!)
 * ====================================================================================== */

void train_epoch_v19_pass2_residual(
    int32_t         N,
    int32_t         V,
    int32_t         C_cls,
    int32_t         K_cls_max,
    int32_t         K_wrd_max,
    int32_t         K_p2c_max,
    int32_t         K_p2w_max,
    int32_t         E_max,
    const uint32_t *perm,
    const uint16_t *ids,
    const uint8_t  *mh_bits,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const uint32_t *cls_cids,
    const uint8_t  *cls_ccnt,
    const uint32_t *wrd_cids,
    const uint8_t  *wrd_ccnt,
    const uint64_t *wrd_row_off,
    const uint32_t *p2c_cids,
    const uint8_t  *p2c_ccnt,
    const uint32_t *p2w_cids,
    const uint8_t  *p2w_ccnt,
    const uint64_t *p2w_row_off,
    const uint8_t  *st_bits,
    const uint8_t  *st_cnt,
    const uint16_t *e_tok,
    const uint8_t  *e_ch,
    const uint8_t  *e_cnt,
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
    const int8_t   *W_cls_i8,
    const int8_t   *W_mh1_i8,
    const int8_t   *W_cls_st_i8,
    const int32_t  *bias_cls,
    const int32_t  *w_echo_cls,
    const int8_t   *W_wrd_i8,
    const int8_t   *W_mh2_i8,
    const int8_t   *W_wrd_st_i8,
    const int32_t  *bias_wrd,
    const int32_t  *w_echo_wrd,
    int16_t        *W_p2_cls,
    int16_t        *W_p2_wrd,
    int32_t         step_p2c,
    int32_t         step_p2w,
    int32_t         w_clamp,
    uint64_t        seed
) {
    int32_t sc_cls[256], p2_acc[256], q_cls[256], neg_cls[256];
    int32_t sc_wrd[256], q_wrd[256], neg_wrd[256];
    uint16_t mh_rows[24];
    uint64_t rng = seed ? seed : 0xd1b54a32d192ed03ULL;
    int32_t lut_max = exp_lut_len - 1;

    for (int32_t si = 0; si < N; si++) {
        int32_t idx = (int32_t)perm[si];
        if (idx == 0) continue;

        uint8_t kp2c = p2c_ccnt[idx];
        uint8_t kp2w = p2w_ccnt[idx];
        if (kp2c == 0 && kp2w == 0) continue;

        uint16_t y_tok = ids[idx];
        int32_t y_c = (int32_t)tok_to_cls[y_tok];
        int32_t y_m = (int32_t)tok_to_loc[y_tok];
        uint16_t c_off = cls_off[y_c];
        int32_t M_c = (int32_t)(cls_off[y_c + 1] - c_off);

        int32_t n_mh = gather_mh_rows(idx, ids, mh_bits, mh_rows);
        uint8_t sc = st_cnt[idx];
        const uint8_t *sbits = st_bits + (size_t)idx * 12u;
        uint8_t ec = e_cnt[idx];
        const uint16_t *et = e_tok + (size_t)idx * (size_t)E_max;
        const uint8_t  *ech = e_ch + (size_t)idx * (size_t)E_max;

        /* ==================== STAGE 1 ==================== */
        if (kp2c > 0) {
            memcpy(sc_cls, bias_cls, (size_t)C_cls * sizeof(int32_t));
            uint8_t kc = cls_ccnt[idx];
            const uint32_t *crow = cls_cids + (size_t)idx * (size_t)K_cls_max;
            for (uint8_t j = 0; j < kc; j++) {
                const int8_t *wrow = W_cls_i8 + (size_t)crow[j] * (size_t)C_cls;
                for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += ((int32_t)wrow[c]) << 2;
            }
            for (int32_t j = 0; j < n_mh; j++) {
                const int8_t *mrow = W_mh1_i8 + (size_t)mh_rows[j] * (size_t)C_cls;
                for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += (int32_t)mrow[c];
            }
            for (uint8_t j = 0; j < sc; j++) {
                const int8_t *srow = W_cls_st_i8 + (size_t)sbits[j] * (size_t)C_cls;
                for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += ((int32_t)srow[c]) << 1;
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

            memset(p2_acc, 0, (size_t)C_cls * sizeof(int32_t));
            const uint32_t *p2row = p2c_cids + (size_t)idx * (size_t)K_p2c_max;
            for (uint8_t j = 0; j < kp2c; j++) {
                const int16_t *wrow = W_p2_cls + (size_t)p2row[j] * (size_t)C_cls;
                for (int32_t c = 0; c < C_cls; c++) p2_acc[c] += (int32_t)wrow[c];
            }
            for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += (p2_acc[c] >> 1);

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
                        else if (lhs < rhs) { neg_cls[n_neg++] = c; }
                    }
                }
                if (do_pos || n_neg > 0) {
                    for (uint8_t j = 0; j < kp2c; j++) {
                        int16_t *wrow = W_p2_cls + (size_t)p2row[j] * (size_t)C_cls;
                        if (do_pos) wrow[y_c] = clamp_i16((int32_t)wrow[y_c] + step_p2c, -w_clamp, w_clamp);
                        for (int32_t ni = 0; ni < n_neg; ni++) { int32_t c0 = neg_cls[ni]; wrow[c0] = clamp_i16((int32_t)wrow[c0] - step_p2c, -w_clamp, w_clamp); }
                    }
                }
            }
        }

        /* ==================== STAGE 2 ==================== */
        if (M_c <= 1 || kp2w == 0) continue;
        memcpy(sc_wrd, bias_wrd + c_off, (size_t)M_c * sizeof(int32_t));
        uint8_t kw = wrd_ccnt[idx];
        const uint32_t *wrow_ids = wrd_cids + (size_t)idx * (size_t)K_wrd_max;
        for (uint8_t j = 0; j < kw; j++) {
            const int8_t *rptr = W_wrd_i8 + wrd_row_off[wrow_ids[j]];
            for (int32_t m = 0; m < M_c; m++) sc_wrd[m] += ((int32_t)rptr[m]) << 2;
        }
        for (int32_t j = 0; j < n_mh; j++) {
            const int8_t *mrow = W_mh2_i8 + (size_t)mh_rows[j] * (size_t)V + c_off;
            for (int32_t m = 0; m < M_c; m++) sc_wrd[m] += (int32_t)mrow[m];
        }
        for (uint8_t j = 0; j < sc; j++) {
            const int8_t *srow = W_wrd_st_i8 + (size_t)sbits[j] * (size_t)V + c_off;
            for (int32_t m = 0; m < M_c; m++) sc_wrd[m] += ((int32_t)srow[m]) << 1;
        }
        for (uint8_t j = 0; j < ec; j++) {
            if ((int32_t)tok_to_cls[et[j]] == y_c) sc_wrd[tok_to_loc[et[j]]] += w_echo_wrd[ech[j]];
        }

        memset(p2_acc, 0, (size_t)M_c * sizeof(int32_t));
        const uint32_t *p2w_ids = p2w_cids + (size_t)idx * (size_t)K_p2w_max;
        for (uint8_t j = 0; j < kp2w; j++) {
            const int16_t *rptr = W_p2_wrd + p2w_row_off[p2w_ids[j]];
            for (int32_t m = 0; m < M_c; m++) p2_acc[m] += (int32_t)rptr[m];
        }
        for (int32_t m = 0; m < M_c; m++) sc_wrd[m] += (p2_acc[m] >> 1);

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
                else if (lhs < rhs) { neg_wrd[wn_neg++] = m; }
            }
        }
        if (!w_do_pos && wn_neg == 0) continue;
        for (uint8_t j = 0; j < kp2w; j++) {
            int16_t *rptr = W_p2_wrd + p2w_row_off[p2w_ids[j]];
            if (w_do_pos) rptr[y_m] = clamp_i16((int32_t)rptr[y_m] + step_p2w, -w_clamp, w_clamp);
            for (int32_t ni = 0; ni < wn_neg; ni++) { int32_t m0 = neg_wrd[ni]; rptr[m0] = clamp_i16((int32_t)rptr[m0] - step_p2w, -w_clamp, w_clamp); }
        }
    }
}

/* ======================================================================================
 * 6. JOINT SPARSE CSR MASKED RECALIBRATION (BIT-EXACT SHIFT SCALING!)
 * ====================================================================================== */

void recalib_epoch_v19_sparse(
    int32_t         N,
    int32_t         C_cls,
    int32_t         K_cls_max,
    int32_t         K_wrd_max,
    int32_t         K_p2c_max,
    int32_t         K_p2w_max,
    int32_t         E_max,
    const uint32_t *perm,
    const uint16_t *ids,
    const uint8_t  *mh_bits,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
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
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
    const uint32_t *c_rp,   const uint8_t *c_ci,   int16_t *c_val,
    const uint32_t *mh1_rp, const uint8_t *mh1_ci, int16_t *mh1_val,
    const uint32_t *cs_rp,  const uint8_t *cs_ci,  int16_t *cs_val,
    const uint32_t *p2c_rp, const uint8_t *p2c_ci, int16_t *p2c_val,
    int32_t        *bias_cls, int32_t *w_echo_cls, const int32_t *echo_cls_cap,
    const uint32_t *w_rp,   const uint8_t *w_ci,   int16_t *w_val,
    const uint32_t *mh2_rp, const uint8_t *mh2_ci, int16_t *mh2_val,
    const uint32_t *ws_rp,  const uint8_t *ws_ci,  int16_t *ws_val,
    const uint32_t *p2w_rp, const uint8_t *p2w_ci, int16_t *p2w_val,
    int32_t        *bias_wrd, int32_t *w_echo_wrd, const int32_t *echo_wrd_cap,
    int32_t         step_cls, int32_t step_wrd, int32_t mh_step, int32_t st_step, int32_t echo_step,
    int32_t         w_clamp, uint64_t seed
) {
    int32_t sc_cls[256], mh_acc[256], st_acc[256], p2_acc[256], q_cls[256], neg_cls[256];
    uint8_t neg_cls_f[256];
    memset(neg_cls_f, 0, sizeof(neg_cls_f));

    int32_t sc_wrd[256], q_wrd[256], neg_wrd[256];
    uint8_t neg_wrd_f[256];
    memset(neg_wrd_f, 0, sizeof(neg_wrd_f));

    uint16_t mh_rows[24];
    uint64_t rng = seed ? seed : 0x517cc1b727220a95ULL;
    int32_t lut_max = exp_lut_len - 1;

    for (int32_t si = 0; si < N; si++) {
        int32_t idx = (int32_t)perm[si];
        if (idx == 0) continue;
        uint16_t y_tok = ids[idx];
        int32_t y_c = (int32_t)tok_to_cls[y_tok];
        int32_t y_m = (int32_t)tok_to_loc[y_tok];
        uint16_t c_off = cls_off[y_c];
        int32_t M_c = (int32_t)(cls_off[y_c + 1] - c_off);

        int32_t n_mh = gather_mh_rows(idx, ids, mh_bits, mh_rows);
        uint8_t sc = st_cnt[idx];
        const uint8_t *sbits = st_bits + (size_t)idx * 12u;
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
        if (n_mh > 0) {
            memset(mh_acc, 0, (size_t)C_cls * sizeof(int32_t));
            for (int32_t j = 0; j < n_mh; j++) {
                uint32_t mid = mh_rows[j];
                for (uint32_t p = mh1_rp[mid], p1 = mh1_rp[mid + 1]; p < p1; p++) mh_acc[mh1_ci[p]] += (int32_t)mh1_val[p];
            }
            for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += (mh_acc[c] >> 2);
        }
        if (sc > 0) {
            memset(st_acc, 0, (size_t)C_cls * sizeof(int32_t));
            for (uint8_t j = 0; j < sc; j++) {
                uint32_t sb = sbits[j];
                for (uint32_t p = cs_rp[sb], p1 = cs_rp[sb + 1]; p < p1; p++) st_acc[cs_ci[p]] += (int32_t)cs_val[p];
            }
            for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += (st_acc[c] >> 1);
        }
        uint8_t kp2c = (p2c_ccnt != NULL) ? p2c_ccnt[idx] : 0;
        const uint32_t *p2row = (kp2c > 0) ? (p2c_cids + (size_t)idx * (size_t)K_p2c_max) : NULL;
        if (kp2c > 0) {
            memset(p2_acc, 0, (size_t)C_cls * sizeof(int32_t));
            for (uint8_t j = 0; j < kp2c; j++) {
                uint32_t pid = p2row[j];
                for (uint32_t p = p2c_rp[pid], p1 = p2c_rp[pid + 1]; p < p1; p++) p2_acc[p2c_ci[p]] += (int32_t)p2c_val[p];
            }
            for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += (p2_acc[c] >> 1);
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
                if (mh_step > 0) {
                    for (int32_t j = 0; j < n_mh; j++) {
                        uint32_t mid = mh_rows[j];
                        for (uint32_t p = mh1_rp[mid], p1 = mh1_rp[mid + 1]; p < p1; p++) {
                            int32_t col = (int32_t)mh1_ci[p];
                            if (do_pos && col == y_c) mh1_val[p] = clamp_i16((int32_t)mh1_val[p] + mh_step, -w_clamp, w_clamp);
                            else if (neg_cls_f[col]) mh1_val[p] = clamp_i16((int32_t)mh1_val[p] - mh_step, -w_clamp, w_clamp);
                        }
                    }
                }
                if (st_step > 0) {
                    for (uint8_t j = 0; j < sc; j++) {
                        uint32_t sb = sbits[j];
                        for (uint32_t p = cs_rp[sb], p1 = cs_rp[sb + 1]; p < p1; p++) {
                            int32_t col = (int32_t)cs_ci[p];
                            if (do_pos && col == y_c) cs_val[p] = clamp_i16((int32_t)cs_val[p] + st_step, -w_clamp, w_clamp);
                            else if (neg_cls_f[col]) cs_val[p] = clamp_i16((int32_t)cs_val[p] - st_step, -w_clamp, w_clamp);
                        }
                    }
                }
                for (uint8_t j = 0; j < kp2c; j++) {
                    uint32_t pid = p2row[j];
                    for (uint32_t p = p2c_rp[pid], p1 = p2c_rp[pid + 1]; p < p1; p++) {
                        int32_t col = (int32_t)p2c_ci[p];
                        if (do_pos && col == y_c) p2c_val[p] = clamp_i16((int32_t)p2c_val[p] + step_cls, -w_clamp, w_clamp);
                        else if (neg_cls_f[col]) p2c_val[p] = clamp_i16((int32_t)p2c_val[p] - step_cls, -w_clamp, w_clamp);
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
        if (n_mh > 0) {
            memset(mh_acc, 0, (size_t)M_c * sizeof(int32_t));
            for (int32_t j = 0; j < n_mh; j++) {
                uint32_t mrow_id = (uint32_t)mh_rows[j] * (uint32_t)C_cls + (uint32_t)y_c;
                for (uint32_t p = mh2_rp[mrow_id], p1 = mh2_rp[mrow_id + 1]; p < p1; p++) mh_acc[mh2_ci[p]] += (int32_t)mh2_val[p];
            }
            for (int32_t m = 0; m < M_c; m++) sc_wrd[m] += (mh_acc[m] >> 2);
        }
        if (sc > 0) {
            memset(st_acc, 0, (size_t)M_c * sizeof(int32_t));
            for (uint8_t j = 0; j < sc; j++) {
                uint32_t srow_id = (uint32_t)sbits[j] * (uint32_t)C_cls + (uint32_t)y_c;
                for (uint32_t p = ws_rp[srow_id], p1 = ws_rp[srow_id + 1]; p < p1; p++) st_acc[ws_ci[p]] += (int32_t)ws_val[p];
            }
            for (int32_t m = 0; m < M_c; m++) sc_wrd[m] += (st_acc[m] >> 1);
        }
        uint8_t kp2w = (p2w_ccnt != NULL) ? p2w_ccnt[idx] : 0;
        const uint32_t *p2w_ids = (kp2w > 0) ? (p2w_cids + (size_t)idx * (size_t)K_p2w_max) : NULL;
        if (kp2w > 0) {
            memset(p2_acc, 0, (size_t)M_c * sizeof(int32_t));
            for (uint8_t j = 0; j < kp2w; j++) {
                uint32_t pid = p2w_ids[j];
                for (uint32_t p = p2w_rp[pid], p1 = p2w_rp[pid + 1]; p < p1; p++) p2_acc[p2w_ci[p]] += (int32_t)p2w_val[p];
            }
            for (int32_t m = 0; m < M_c; m++) sc_wrd[m] += (p2_acc[m] >> 1);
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
        if (mh_step > 0) {
            for (int32_t j = 0; j < n_mh; j++) {
                uint32_t mrow_id = (uint32_t)mh_rows[j] * (uint32_t)C_cls + (uint32_t)y_c;
                for (uint32_t p = mh2_rp[mrow_id], p1 = mh2_rp[mrow_id + 1]; p < p1; p++) {
                    int32_t col = (int32_t)mh2_ci[p];
                    if (w_do_pos && col == y_m) mh2_val[p] = clamp_i16((int32_t)mh2_val[p] + mh_step, -w_clamp, w_clamp);
                    else if (neg_wrd_f[col]) mh2_val[p] = clamp_i16((int32_t)mh2_val[p] - mh_step, -w_clamp, w_clamp);
                }
            }
        }
        if (st_step > 0) {
            for (uint8_t j = 0; j < sc; j++) {
                uint32_t srow_id = (uint32_t)sbits[j] * (uint32_t)C_cls + (uint32_t)y_c;
                for (uint32_t p = ws_rp[srow_id], p1 = ws_rp[srow_id + 1]; p < p1; p++) {
                    int32_t col = (int32_t)ws_ci[p];
                    if (w_do_pos && col == y_m) ws_val[p] = clamp_i16((int32_t)ws_val[p] + st_step, -w_clamp, w_clamp);
                    else if (neg_wrd_f[col]) ws_val[p] = clamp_i16((int32_t)ws_val[p] - st_step, -w_clamp, w_clamp);
                }
            }
        }
        for (uint8_t j = 0; j < kp2w; j++) {
            uint32_t pid = p2w_ids[j];
            for (uint32_t p = p2w_rp[pid], p1 = p2w_rp[pid + 1]; p < p1; p++) {
                int32_t col = (int32_t)p2w_ci[p];
                if (w_do_pos && col == y_m) p2w_val[p] = clamp_i16((int32_t)p2w_val[p] + step_wrd, -w_clamp, w_clamp);
                else if (neg_wrd_f[col]) p2w_val[p] = clamp_i16((int32_t)p2w_val[p] - step_wrd, -w_clamp, w_clamp);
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
 * 7. BIT-EXACT INT8 EVALUATION (W_cls<<2, W_st<<1, W_p2<<1, W_mh<<0!)
 * ====================================================================================== */

void eval_v19_int8(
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
    const uint16_t *val_ids,
    const uint8_t  *mh_bits,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const uint16_t *cls_members,
    const uint32_t *cls_cids,
    const uint8_t  *cls_ccnt,
    const uint32_t *wrd_true_cids,
    const uint8_t  *wrd_true_ccnt,
    const uint64_t *wrd_base_keys,
    const uint8_t  *wrd_base_cnt,
    const uint64_t *ht_keys,
    const uint32_t *ht_vals,
    uint64_t        ht_mask,
    const uint32_t *p2c_cids,
    const uint8_t  *p2c_ccnt,
    const uint32_t *p2w_true_cids,
    const uint8_t  *p2w_true_ccnt,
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
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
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
    int32_t        *out_cls_scores,
    int32_t        *out_wrd_scores,
    const uint32_t *out_wrd_off,
    int32_t        *out_top1_cnt,
    int32_t        *out_top3_cnt,
    uint64_t       *out_decode_ns
) {
    int32_t top1 = 0, top3 = 0;
    int32_t sc_wrd[256];
    uint16_t mh_rows[24];
    int32_t lut_max = exp_lut_len - 1;
    uint64_t total_decode_ns = 0;

    for (int32_t idx = 1; idx < N; idx++) {
        uint16_t y_tok = val_ids[idx];
        int32_t y_c = (int32_t)tok_to_cls[y_tok];
        uint16_t true_coff = cls_off[y_c];
        int32_t true_Mc = (int32_t)(cls_off[y_c + 1] - true_coff);

        uint8_t sc = st_cnt[idx];
        const uint8_t *sbits = st_bits + (size_t)idx * 12u;
        uint8_t ec = e_cnt[idx];
        const uint16_t *et = e_tok + (size_t)idx * (size_t)E_max;
        const uint8_t  *ech = e_ch + (size_t)idx * (size_t)E_max;

        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);

        int32_t n_mh = gather_mh_rows(idx, val_ids, mh_bits, mh_rows);

        int32_t *sc_c = out_cls_scores + (size_t)idx * (size_t)C_cls;
        memcpy(sc_c, bias_cls, (size_t)C_cls * sizeof(int32_t));
        uint8_t kc = cls_ccnt[idx];
        const uint32_t *crow = cls_cids + (size_t)idx * (size_t)K_cls_max;
        uint8_t kp2c = (has_p2 && p2c_ccnt != NULL) ? p2c_ccnt[idx] : 0;
        const uint32_t *p2row = (kp2c > 0) ? (p2c_cids + (size_t)idx * (size_t)K_p2c_max) : NULL;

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
        uint8_t n_base = wrd_base_cnt[idx];
        const uint64_t *bkeys = wrd_base_keys + (size_t)idx * (size_t)K_wrd_max;
        uint8_t n_base2 = (has_p2 && p2w_base_cnt != NULL) ? p2w_base_cnt[idx] : 0;
        const uint64_t *bkeys2 = (n_base2 > 0) ? (p2w_base_keys + (size_t)idx * (size_t)K_p2w_max) : NULL;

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
                uint32_t wid = ht_lookup(ht_keys, ht_vals, ht_mask, bkeys[j] | (uint64_t)(uint8_t)ck);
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
                uint32_t pid = ht_lookup(ht2_keys, ht2_vals, ht2_mask, bkeys2[j] | (uint64_t)(uint8_t)ck);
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

            int32_t wm_max = sc_wrd[0];
            for (int32_t m = 1; m < Mc; m++) if (sc_wrd[m] > wm_max) wm_max = sc_wrd[m];
            uint64_t wtot = 0;
            int32_t q_loc[256];
            for (int32_t m = 0; m < Mc; m++) {
                int32_t g = wm_max - sc_wrd[m]; if (g > lut_max) g = lut_max;
                q_loc[m] = exp_lut[g]; wtot += (uint64_t)q_loc[m];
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

        if (best_tok[0] == y_tok) { top1++; top3++; }
        else if (best_tok[1] == y_tok || best_tok[2] == y_tok) { top3++; }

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
            for (int32_t j = 0; j < n_mh; j++) {
                if (!is_sparse) {
                    const int8_t *mrow = W_mh2_i8 + (size_t)mh_rows[j] * (size_t)V + true_coff;
                    for (int32_t m = 0; m < true_Mc; m++) out_w[m] += (int32_t)mrow[m];
                } else {
                    uint32_t mrow_id = (uint32_t)mh_rows[j] * (uint32_t)C_cls + (uint32_t)y_c;
                    for (uint32_t p = mh2_rp[mrow_id], p1 = mh2_rp[mrow_id + 1]; p < p1; p++) out_w[mh2_ci[p]] += (int32_t)mh2_vi8[p];
                }
            }
            for (uint8_t j = 0; j < sc; j++) {
                if (!is_sparse) {
                    const int8_t *srow = W_wrd_st_i8 + (size_t)sbits[j] * (size_t)V + true_coff;
                    for (int32_t m = 0; m < true_Mc; m++) out_w[m] += ((int32_t)srow[m]) << 1;
                } else {
                    uint32_t srow_id = (uint32_t)sbits[j] * (uint32_t)C_cls + (uint32_t)y_c;
                    for (uint32_t p = ws_rp[srow_id], p1 = ws_rp[srow_id + 1]; p < p1; p++) out_w[ws_ci[p]] += ((int32_t)ws_vi8[p]) << 1;
                }
            }
            uint8_t kp2w = (has_p2 && p2w_true_ccnt != NULL) ? p2w_true_ccnt[idx] : 0;
            const uint32_t *p2w_ids = (kp2w > 0) ? (p2w_true_cids + (size_t)idx * (size_t)K_p2w_max) : NULL;
            for (uint8_t j = 0; j < kp2w; j++) {
                uint32_t pid = p2w_ids[j];
                if (!is_sparse) {
                    const int8_t *rptr = W_p2_wrd_i8 + p2w_row_off[pid];
                    for (int32_t m = 0; m < true_Mc; m++) out_w[m] += ((int32_t)rptr[m]) << 1;
                } else {
                    for (uint32_t p = p2w_rp[pid], p1 = p2w_rp[pid + 1]; p < p1; p++) out_w[p2w_ci[p]] += ((int32_t)p2w_vi8[p]) << 1;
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

/* ======================================================================================
 * 8. FAST C99 SURPRISE-WEIGHTED BIT-CONJUNCTION RECRUITMENT (HIGH-SUPPORT & SPARSE!)
 * ====================================================================================== */

void accum_surprise_bitpairs_c(
    int32_t         N,
    const uint16_t *ids,
    const uint8_t  *mh_bits,
    const uint16_t *surp1,
    uint16_t        surp_thresh,
    int32_t         lag,
    uint64_t       *out_mass,
    uint32_t       *out_hits
) {
    memset(out_mass, 0, 65536u * sizeof(uint64_t));
    memset(out_hits, 0, 65536u * sizeof(uint32_t));
    for (int32_t t = lag; t < N; t++) {
        uint16_t s = surp1[t];
        if (s < surp_thresh) continue;
        const uint8_t *m1 = mh_bits + (size_t)ids[t - 1] * 8u;
        const uint8_t *mL = mh_bits + (size_t)ids[t - lag] * 8u;
        /* Crisp 2x2 sharpest cross-attribute conjunctions: top-1 left-syn (0) & top-1 sem (4) */
        const uint8_t a[2] = { mL[0], mL[4] };
        const uint8_t b[2] = { m1[0], m1[4] };
        uint64_t sw = (uint64_t)s;
        for (int i = 0; i < 2; i++) {
            uint32_t base = ((uint32_t)a[i]) << 8;
            for (int j = 0; j < 2; j++) {
                uint32_t code = base | (uint32_t)b[j];
                out_mass[code] += sw;
                out_hits[code] += 1u;
            }
        }
    }
}

void map_bitpairs_to_cids_c(
    int32_t         N,
    int32_t         K_p2c_max,
    const uint16_t *ids,
    const uint8_t  *mh_bits,
    int32_t         lag,
    const uint32_t *pair_to_cid,
    uint32_t       *p2c_cids,
    uint8_t        *p2c_ccnt
) {
    for (int32_t t = lag; t < N; t++) {
        uint8_t cnt = p2c_ccnt[t];
        if ((int32_t)cnt >= K_p2c_max) continue;
        uint32_t *row = p2c_cids + (size_t)t * (size_t)K_p2c_max;
        const uint8_t *m1 = mh_bits + (size_t)ids[t - 1] * 8u;
        const uint8_t *mL = mh_bits + (size_t)ids[t - lag] * 8u;
        const uint8_t a[2] = { mL[0], mL[4] };
        const uint8_t b[2] = { m1[0], m1[4] };
        for (int i = 0; i < 2 && (int32_t)cnt < K_p2c_max; i++) {
            uint32_t base = ((uint32_t)a[i]) << 8;
            for (int j = 0; j < 2 && (int32_t)cnt < K_p2c_max; j++) {
                uint32_t cid = pair_to_cid[base | (uint32_t)b[j]];
                if (cid == 0xFFFFFFFFu) continue;
                int dup = 0;
                for (uint8_t u = 0; u < cnt; u++) { if (row[u] == cid) { dup = 1; break; } }
                if (!dup) row[cnt++] = cid;
            }
        }
        p2c_ccnt[t] = cnt;
    }
}
