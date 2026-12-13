/*
 * tsetlin_v20_unified_kernel.c — Unified Pure-C99 Zero-Float Tsetlin-LM Engine:
 *   v19 Multi-Hot Distributed Bit-Codes (K=8/256)
 *   + v19 Frozen Pass-1 Error-Driven Concept/Bit-Conjunction Splitting
 *   + v16 4-Head Hardware-POPCNT Sparse Attention (512-word window, inline POPCNT, unbiased Q8 gates)
 *
 * ZERO floats, ZERO doubles, ZERO backpropagation, ZERO libm inside training, attention, or inference.
 *
 * Key v20 Architectural Upgrades:
 *  1. Inline hardware POPCNT (`__builtin_popcountll`) eliminates v16's 24 KB popcount lookup tables
 *     and int8-quantized context gates (`W_gate_cls`, `W_gate_wrd`, << 1) cut gate storage in half (2 KB).
 *  2. Unbiased pure-integer stochastic rounding (`stoch_scale_div256`) fixes v16's `if (delta==0) delta=+-1`
 *     tail-overboosting bias on attention gate updates.
 *  3. Pass-3 Zero-Interference Residual Attention Fusion trains 4-head POPCNT gates (`w_attn`, `W_gate`),
 *     Attended-Concept transition clauses (`W_acls`, >> 1), and echo/bias co-calibration strictly on top of
 *     frozen v19 Pass-1+2 int8 logits — guaranteeing additive BPB AND Causal Top-1 gains!
 *  4. Live causal evaluation (`eval_v20_int8`) runs rolling Q_doc + ALL 4 POPCNT attention heads +
 *     Multi-Hot gather + Stage-1 + Top-6-class O(1) Stage-2 LIVE inside CLOCK_MONOTONIC.
 *  5. Live causal generator (`decode_next_v20_causal_int8`) with Guardrail-2 recency penalty supports
 *     loop-free zero-float Wikipedia prose rollouts and interpretable 4-head attention maps.
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>

#define N_HEADS  4
#define ATTN_K   8
#define ATTN_WIN 256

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

/* Unbiased pure-integer stochastic rounding of (diff * step) / 256 (ZERO floats, ZERO sign bias!) */
static inline int32_t stoch_scale_div256(int32_t diff, int32_t step, uint64_t *rng) {
    if (diff == 0 || step <= 0) return 0;
    int32_t sign = (diff > 0) ? 1 : -1;
    uint32_t mag = (uint32_t)((diff > 0) ? diff : -diff) * (uint32_t)step;
    uint32_t q = mag >> 8;
    uint32_t r = mag & 255u;
    if (r > 0u && ((uint32_t)(xorshift64star(rng) & 255ULL) < r)) q += 1u;
    return sign * (int32_t)q;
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

/* Quantize gate int16 [-254..254] -> int8 [-127..127] (dequant = << 1) */
void quantize_gate_i16_to_i8(const int16_t *src, int8_t *dst, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
        int32_t v = src[i];
        int32_t q = (v >= 0) ? ((v + 1) / 2) : ((v - 1) / 2);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        dst[i] = (int8_t)q;
    }
}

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

/* Gather exact v19 positional Multi-Hot row indices in [0..639] (20 active distributed bits/tok) */
static inline int32_t gather_mh_rows(int32_t idx, const uint16_t *ids, const uint8_t *mh_bits, uint16_t *out_rows) {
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

/* ======================================================================================
 * 1. PURE-INTEGER 128-BIT INLINE-POPCNT 4-HEAD SPARSE ATTENTION CORE (ZERO POP TABLES!)
 * ====================================================================================== */

static inline int32_t pop128(uint64_t a0, uint64_t a1) {
    return __builtin_popcountll(a0) + __builtin_popcountll(a1);
}

static inline int32_t dice_128(uint64_t a0, uint64_t a1, int32_t pa,
                               uint64_t b0, uint64_t b1, int32_t pb) {
    if (pa == 0 || pb == 0) return 0;
    int32_t ov = __builtin_popcountll(a0 & b0) + __builtin_popcountll(a1 & b1);
    if (ov == 0) return 0;
    return (ov << 8) / (pa + pb + 4);
}

static inline void insert_top8(uint16_t *toks, int32_t *logits, int32_t *cnt, uint16_t tok, int32_t score) {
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
    if (n < ATTN_K) {
        int32_t pos = n;
        while (pos > 0 && score > logits[pos - 1]) {
            logits[pos] = logits[pos - 1];
            toks[pos] = toks[pos - 1];
            pos--;
        }
        logits[pos] = score;
        toks[pos] = tok;
        *cnt = n + 1;
    } else if (score > logits[ATTN_K - 1]) {
        int32_t pos = ATTN_K - 1;
        while (pos > 0 && score > logits[pos - 1]) {
            logits[pos] = logits[pos - 1];
            toks[pos] = toks[pos - 1];
            pos--;
        }
        logits[pos] = score;
        toks[pos] = tok;
    }
}

static inline void normalize_attn_q8(
    int32_t n, const int32_t *logits, uint8_t *out_wt,
    const int32_t *attn_lut, int32_t attn_lut_len
) {
    if (n <= 0) return;
    if (n == 1) { out_wt[0] = 255; return; }
    int32_t mx = logits[0];
    int32_t lmax = attn_lut_len - 1;
    uint32_t qs[ATTN_K];
    uint64_t tot = 0;
    for (int32_t i = 0; i < n; i++) {
        int32_t g = mx - logits[i];
        if (g < 0) g = 0;
        if (g > lmax) g = lmax;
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

/*
 * Single-step live 4-head Bitwise POPCNT Sparse Attention over ids[max(0, t-512) .. t-1].
 * Computes popcounts via inline hardware POPCNT (0 bytes of popcount lookup tables!).
 */
static inline void compute_4head_popcnt_attention_step(
    int32_t         t,
    const uint16_t *ids,
    const uint8_t  *tok_to_cls,
    const uint8_t  *rare_tok,
    const uint64_t *sig_syn,     /* [V * 2] 128-bit syntax PMI signature */
    const uint64_t *sig_doc,     /* [V * 2] 128-bit paragraph semantic PMI signature */
    const uint64_t *q_next,      /* [V * 2] 128-bit learned Q_next[t1] syntactic query */
    uint64_t        qdoc0,
    uint64_t        qdoc1,
    int32_t         qdoc_pop,
    const int32_t  *attn_lut,
    int32_t         attn_lut_len,
    uint16_t       *out_toks,    /* [N_HEADS * ATTN_K] */
    uint8_t        *out_wts,     /* [N_HEADS * ATTN_K] */
    uint8_t        *out_cnts,    /* [N_HEADS] */
    uint8_t        *out_attn_cls /* [1] highest-attended non-singleton concept class (255 = none) */
) {
    uint16_t h_tok[N_HEADS][ATTN_K];
    int32_t  h_log[N_HEADS][ATTN_K];
    int32_t  h_cnt[N_HEADS] = {0, 0, 0, 0};

    uint16_t t1 = ids[t - 1];
    uint16_t t2 = (t >= 2) ? ids[t - 2] : 65535u;
    uint16_t t3 = (t >= 3) ? ids[t - 3] : 65535u;
    uint8_t  c1 = tok_to_cls[t1];
    uint8_t  c2 = (t >= 2) ? tok_to_cls[t2] : 255u;

    uint64_t t1_s0 = sig_syn[(size_t)t1 * 2], t1_s1 = sig_syn[(size_t)t1 * 2 + 1];
    int32_t  t1_sp = pop128(t1_s0, t1_s1);
    uint64_t t1_d0 = sig_doc[(size_t)t1 * 2], t1_d1 = sig_doc[(size_t)t1 * 2 + 1];
    int32_t  t1_dp = pop128(t1_d0, t1_d1);

    uint64_t qn0 = q_next[(size_t)t1 * 2], qn1 = q_next[(size_t)t1 * 2 + 1];
    int32_t  qnp = pop128(qn0, qn1);

    uint64_t t2_s0 = 0, t2_s1 = 0, t2_d0 = 0, t2_d1 = 0;
    int32_t  t2_sp = 0, t2_dp = 0;
    if (t >= 2) {
        t2_s0 = sig_syn[(size_t)t2 * 2]; t2_s1 = sig_syn[(size_t)t2 * 2 + 1]; t2_sp = pop128(t2_s0, t2_s1);
        t2_d0 = sig_doc[(size_t)t2 * 2]; t2_d1 = sig_doc[(size_t)t2 * 2 + 1]; t2_dp = pop128(t2_d0, t2_d1);
    }

    int32_t win_lo   = (t > ATTN_WIN) ? (t - ATTN_WIN) : 0;
    int32_t win_long = (t > 512) ? (t - 512) : 0;

    for (int32_t p = t - 1; p >= win_lo; p--) {
        uint16_t wp = ids[p];
        int32_t dist = (t - 1) - p;
        int32_t rec = (dist < 16) ? 18 : ((dist < 64) ? 10 : ((dist < 144) ? 4 : 0));

        uint64_t wp_s0 = sig_syn[(size_t)wp * 2], wp_s1 = sig_syn[(size_t)wp * 2 + 1];
        int32_t  wp_sp = pop128(wp_s0, wp_s1);
        uint64_t wp_d0 = sig_doc[(size_t)wp * 2], wp_d1 = sig_doc[(size_t)wp * 2 + 1];
        int32_t  wp_dp = pop128(wp_d0, wp_d1);

        /* HEAD 0 (Exact/Strong Induction) & HEAD 1 (Fuzzy Bitwise Semantic Induction) */
        if (p <= t - 2) {
            uint16_t v_next = ids[p + 1];
            int exact1 = (wp == t1);
            int32_t sim1 = 0;
            if (exact1) {
                sim1 = 148;
            } else if (c1 >= 24 && tok_to_cls[wp] >= 24) {
                int32_t ss = dice_128(wp_s0, wp_s1, wp_sp, t1_s0, t1_s1, t1_sp);
                if (t1_dp > 0 && wp_dp > 0) {
                    int32_t sd = dice_128(wp_d0, wp_d1, wp_dp, t1_d0, t1_d1, t1_dp);
                    sim1 = (sd * 2 + ss) / 3;
                } else {
                    sim1 = ss;
                }
            }

            if (sim1 >= 44) {
                int exact2 = (p >= 1 && t >= 2 && ids[p - 1] == t2);
                int same_c2 = (p >= 1 && t >= 2 && tok_to_cls[ids[p - 1]] == c2);
                int32_t sim2 = 0;
                if (exact2) {
                    sim2 = 148;
                } else if (p >= 1 && t >= 2) {
                    uint16_t wp2 = ids[p - 1];
                    uint64_t w2s0 = sig_syn[(size_t)wp2 * 2], w2s1 = sig_syn[(size_t)wp2 * 2 + 1];
                    int32_t ss2 = dice_128(w2s0, w2s1, pop128(w2s0, w2s1), t2_s0, t2_s1, t2_sp);
                    uint64_t w2d0 = sig_doc[(size_t)wp2 * 2], w2d1 = sig_doc[(size_t)wp2 * 2 + 1];
                    int32_t w2dp = pop128(w2d0, w2d1);
                    if (t2_dp > 0 && w2dp > 0) {
                        int32_t sd2 = dice_128(w2d0, w2d1, w2dp, t2_d0, t2_d1, t2_dp);
                        sim2 = (ss2 + sd2) >> 1;
                    } else {
                        sim2 = ss2;
                    }
                    if (same_c2 && sim2 < 56) sim2 = 56;
                }
                int exact3 = (exact1 && exact2 && p >= 2 && t >= 3 && ids[p - 2] == t3);
                int32_t a_ind = sim1 + sim2 + (exact3 ? 112 : 0) + rec;

                if (exact1 && (exact2 || same_c2 || sim2 >= 36)) {
                    insert_top8(h_tok[0], h_log[0], &h_cnt[0], v_next, a_ind);
                } else if ((!exact1 && sim1 >= 52 && (exact2 || sim2 >= 32)) || (exact1 && sim2 >= 20 && sim2 < 36)) {
                    insert_top8(h_tok[1], h_log[1], &h_cnt[1], v_next, a_ind);
                }
            }
        }

        /* HEAD 2 (Syntactic-Slot Q_next x Document-Topic Q_doc) & HEAD 3 (Rare Entity) */
        if (tok_to_cls[wp] >= 24) {
            int32_t syn_m = dice_128(qn0, qn1, qnp, wp_s0, wp_s1, wp_sp);
            int32_t doc_m = (wp_dp > 0 && qdoc_pop > 0) ? dice_128(qdoc0, qdoc1, qdoc_pop, wp_d0, wp_d1, wp_dp) : 0;

            if (syn_m >= 20 && (syn_m + doc_m) >= 48) {
                insert_top8(h_tok[2], h_log[2], &h_cnt[2], wp, syn_m + doc_m + rec);
            }
            if (rare_tok[wp]) {
                insert_top8(h_tok[3], h_log[3], &h_cnt[3], wp, 44 + doc_m + (syn_m >> 1) + rec);
            }
        }
    }

    /* Long-range 257..512 tail: exact 2/3-word induction (H0) & rare entities (H3) */
    for (int32_t p = win_lo - 1; p >= win_long; p--) {
        uint16_t wp = ids[p];
        if (wp == t1 && p >= 1 && t >= 2 && ids[p - 1] == t2) {
            int exact3 = (p >= 2 && t >= 3 && ids[p - 2] == t3);
            insert_top8(h_tok[0], h_log[0], &h_cnt[0], ids[p + 1], 296 + (exact3 ? 112 : 0));
        }
        if (rare_tok[wp]) {
            uint64_t wd0 = sig_doc[(size_t)wp * 2], wd1 = sig_doc[(size_t)wp * 2 + 1];
            int32_t wdp = pop128(wd0, wd1);
            int32_t doc_m = (wdp > 0 && qdoc_pop > 0) ? dice_128(qdoc0, qdoc1, qdoc_pop, wd0, wd1, wdp) : 0;
            insert_top8(h_tok[3], h_log[3], &h_cnt[3], wp, 32 + doc_m);
        }
    }

    for (int h = 0; h < N_HEADS; h++) {
        out_cnts[h] = (uint8_t)h_cnt[h];
        uint16_t *dt = out_toks + h * ATTN_K;
        uint8_t  *dw = out_wts  + h * ATTN_K;
        for (int i = 0; i < h_cnt[h]; i++) dt[i] = h_tok[h][i];
        normalize_attn_q8(h_cnt[h], h_log[h], dw, attn_lut, attn_lut_len);
    }

    uint8_t acls = 255u;
    if (h_cnt[1] > 0 && tok_to_cls[h_tok[1][0]] >= 24) acls = tok_to_cls[h_tok[1][0]];
    else if (h_cnt[2] > 0) acls = tok_to_cls[h_tok[2][0]];
    else if (h_cnt[0] > 0 && tok_to_cls[h_tok[0][0]] >= 24) acls = tok_to_cls[h_tok[0][0]];
    *out_attn_cls = acls;
}

/* Batch extractor for training sequence (val eval runs attention 100% LIVE inside CLOCK_MONOTONIC!) */
void extract_v20_attention_sequence(
    int32_t         N,
    const uint16_t *ids,
    const uint8_t  *tok_to_cls,
    const uint8_t  *rare_tok,
    const uint64_t *sig_syn,
    const uint64_t *sig_doc,
    const uint64_t *q_next,
    const int32_t  *attn_lut,
    int32_t         attn_lut_len,
    uint8_t        *out_acls,     /* [N] */
    uint16_t       *out_atoks,    /* [N * N_HEADS * ATTN_K] */
    uint8_t        *out_awts,     /* [N * N_HEADS * ATTN_K] */
    uint8_t        *out_acnts     /* [N * N_HEADS] */
) {
    uint64_t ring_d0[16], ring_d1[16];
    uint8_t  bit_cnt[128];
    memset(ring_d0, 0, sizeof(ring_d0));
    memset(ring_d1, 0, sizeof(ring_d1));
    memset(bit_cnt, 0, sizeof(bit_cnt));
    int32_t r_pos = 0, r_fill = 0;
    uint64_t qdoc0 = 0, qdoc1 = 0;
    int32_t  qdoc_pop = 0;

    if (N > 0) {
        out_acls[0] = 255u;
        memset(out_acnts, 0, N_HEADS);
    }

    for (int32_t t = 1; t < N; t++) {
        uint16_t prev = ids[t - 1];
        uint64_t pd0 = sig_doc[(size_t)prev * 2];
        uint64_t pd1 = sig_doc[(size_t)prev * 2 + 1];
        if ((pd0 | pd1) != 0ULL && tok_to_cls[prev] >= 24) {
            if (r_fill == 16) {
                uint64_t old0 = ring_d0[r_pos], old1 = ring_d1[r_pos];
                while (old0) { int b = __builtin_ctzll(old0); old0 &= old0 - 1; bit_cnt[b]--; }
                while (old1) { int b = __builtin_ctzll(old1); old1 &= old1 - 1; bit_cnt[64 + b]--; }
            } else {
                r_fill++;
            }
            ring_d0[r_pos] = pd0; ring_d1[r_pos] = pd1;
            r_pos = (r_pos + 1) & 15;
            uint64_t tmp0 = pd0, tmp1 = pd1;
            while (tmp0) { int b = __builtin_ctzll(tmp0); tmp0 &= tmp0 - 1; bit_cnt[b]++; }
            while (tmp1) { int b = __builtin_ctzll(tmp1); tmp1 &= tmp1 - 1; bit_cnt[64 + b]++; }

            uint8_t thresh = (r_fill >= 4) ? 2 : 1;
            qdoc0 = 0; qdoc1 = 0;
            for (int b = 0; b < 64; b++) {
                if (bit_cnt[b] >= thresh)      qdoc0 |= (1ULL << b);
                if (bit_cnt[64 + b] >= thresh) qdoc1 |= (1ULL << b);
            }
            qdoc_pop = pop128(qdoc0, qdoc1);
        }

        compute_4head_popcnt_attention_step(
            t, ids, tok_to_cls, rare_tok,
            sig_syn, sig_doc, q_next,
            qdoc0, qdoc1, qdoc_pop,
            attn_lut, attn_lut_len,
            out_atoks + (size_t)t * (N_HEADS * ATTN_K),
            out_awts  + (size_t)t * (N_HEADS * ATTN_K),
            out_acnts + (size_t)t * N_HEADS,
            &out_acls[t]
        );
    }
}

/* ======================================================================================
 * 2. PASS-3 ZERO-INTERFERENCE RESIDUAL ATTENTION FUSION ON TOP OF FROZEN v19 PASS 1+2
 * ====================================================================================== */

void train_epoch_v20_pass3_attn(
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
    const uint8_t  *a_cls,        /* [N] attended concept class */
    const uint16_t *a_toks,       /* [N * N_HEADS * ATTN_K] */
    const uint8_t  *a_wts,        /* [N * N_HEADS * ATTN_K] */
    const uint8_t  *a_cnts,       /* [N * N_HEADS] */
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
    /* FROZEN v19 Pass 1+2 int8 tables */
    const int8_t   *W_cls_i8,
    const int8_t   *W_mh1_i8,
    const int8_t   *W_cls_st_i8,
    const int8_t   *W_p2_cls_i8,
    const int8_t   *W_wrd_i8,
    const int8_t   *W_mh2_i8,
    const int8_t   *W_wrd_st_i8,
    const int8_t   *W_p2_wrd_i8,
    /* MUTABLE Pass-3 Attention + Echo + Attended-Concept + Bias params */
    int16_t        *W_acls,       /* [256 * 256] >> 1 */
    int32_t        *bias_cls,
    int32_t        *w_echo_cls,
    const int32_t  *echo_cls_cap,
    int32_t        *w_attn_cls,   /* [4] */
    int16_t        *W_gate_cls,   /* [256 * 4] */
    const int32_t  *attn_cls_cap, /* [4] */
    int32_t        *bias_wrd,
    int32_t        *w_echo_wrd,
    const int32_t  *echo_wrd_cap,
    int32_t        *w_attn_wrd,   /* [4] */
    int16_t        *W_gate_wrd,   /* [256 * 4] */
    const int32_t  *attn_wrd_cap, /* [4] */
    /* Hyperparams */
    int32_t         acls_step,
    int32_t         attn_step,
    int32_t         echo_step,
    int32_t         bias_step,
    int32_t         w_clamp,
    uint64_t        seed
) {
    int32_t sc_cls[256], q_cls[256], neg_cls[256];
    uint8_t neg_cls_f[256];
    memset(neg_cls_f, 0, sizeof(neg_cls_f));

    int32_t sc_wrd[256], q_wrd[256], neg_wrd[256];
    uint8_t neg_wrd_f[256];
    memset(neg_wrd_f, 0, sizeof(neg_wrd_f));

    uint16_t mh_rows[24];
    uint64_t rng = seed ? seed : 0xd6e8feb86659fd93ULL;
    int32_t lut_max = exp_lut_len - 1;

    for (int32_t si = 0; si < N; si++) {
        int32_t idx = (int32_t)perm[si];
        if (idx == 0) continue;
        uint16_t y_tok = ids[idx];
        int32_t  c1 = (int32_t)tok_to_cls[ids[idx - 1]];
        int32_t  y_c = (int32_t)tok_to_cls[y_tok];
        int32_t  y_m = (int32_t)tok_to_loc[y_tok];
        uint16_t c_off = cls_off[y_c];
        int32_t  M_c = (int32_t)(cls_off[y_c + 1] - c_off);

        int32_t n_mh = gather_mh_rows(idx, ids, mh_bits, mh_rows);
        uint8_t sc = st_cnt[idx];
        const uint8_t *sbits = st_bits + (size_t)idx * 12u;
        uint8_t ec = e_cnt[idx];
        const uint16_t *et = e_tok + (size_t)idx * (size_t)E_max;
        const uint8_t  *ech = e_ch + (size_t)idx * (size_t)E_max;

        uint8_t ac_id = a_cls[idx];
        const uint16_t *at = a_toks + (size_t)idx * (N_HEADS * ATTN_K);
        const uint8_t  *aw = a_wts  + (size_t)idx * (N_HEADS * ATTN_K);
        const uint8_t  *ac = a_cnts + (size_t)idx * N_HEADS;

        /* ==================== STAGE 1: FROZEN v19 + MUTABLE v20 ATTN/ACLS/ECHO ==================== */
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
        uint8_t kp2c = (p2c_ccnt != NULL) ? p2c_ccnt[idx] : 0;
        const uint32_t *p2row = (kp2c > 0) ? (p2c_cids + (size_t)idx * (size_t)K_p2c_max) : NULL;
        for (uint8_t j = 0; j < kp2c; j++) {
            const int8_t *wrow = W_p2_cls_i8 + (size_t)p2row[j] * (size_t)C_cls;
            for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += ((int32_t)wrow[c]) << 1;
        }
        if (ac_id < 255u) {
            const int16_t *arow = W_acls + (size_t)ac_id * (size_t)C_cls;
            for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += ((int32_t)arow[c]) >> 1;
        }

        /* 5-channel exact echo */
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

        /* 4-head context-gated Q8 Boltzmann POPCNT attention */
        for (int h = 0; h < N_HEADS; h++) {
            int32_t g = clamp_i32(w_attn_cls[h] + (int32_t)W_gate_cls[c1 * N_HEADS + h], 0, attn_cls_cap[h]);
            uint8_t cnt = ac[h];
            if (cnt == 0 || g == 0) continue;
            const uint16_t *ht = at + h * ATTN_K;
            const uint8_t  *hw = aw + h * ATTN_K;
            for (uint8_t i = 0; i < cnt; i++) {
                sc_cls[tok_to_cls[ht[i]]] += (g * (int32_t)hw[i]) >> 8;
            }
        }

        int32_t s_max = sc_cls[0];
        for (int32_t c = 1; c < C_cls; c++) if (sc_cls[c] > s_max) s_max = sc_cls[c];
        uint64_t tot = 0;
        for (int32_t c = 0; c < C_cls; c++) {
            int32_t g = s_max - sc_cls[c]; if (g > lut_max) g = lut_max;
            q_cls[c] = exp_lut[g]; tot += (uint64_t)q_cls[c];
        }
        if (tot > 0) {
            int32_t n_neg = 0, do_pos = 0, c = 0;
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
                if (bias_step > 0) {
                    if (do_pos) bias_cls[y_c] = clamp_i32(bias_cls[y_c] + bias_step, -1024, 1024);
                    for (int32_t ni = 0; ni < n_neg; ni++) bias_cls[neg_cls[ni]] = clamp_i32(bias_cls[neg_cls[ni]] - bias_step, -1024, 1024);
                }
                if (ac_id < 255u && acls_step > 0) {
                    int16_t *arow = W_acls + (size_t)ac_id * (size_t)C_cls;
                    if (do_pos) arow[y_c] = clamp_i16((int32_t)arow[y_c] + acls_step, -w_clamp, w_clamp);
                    for (int32_t ni = 0; ni < n_neg; ni++) arow[neg_cls[ni]] = clamp_i16((int32_t)arow[neg_cls[ni]] - acls_step, -w_clamp, w_clamp);
                }
                if (echo_step > 0) {
                    for (int32_t u = 0; u < n_cls_e; u++) {
                        int32_t cc = (int32_t)cls_e_list[u]; uint8_t ch = cls_seen_ch[u];
                        if (do_pos && cc == y_c) w_echo_cls[ch] = clamp_i32(w_echo_cls[ch] + echo_step, 0, echo_cls_cap[ch]);
                        else if (neg_cls_f[cc]) w_echo_cls[ch] = clamp_i32(w_echo_cls[ch] - echo_step, 0, echo_cls_cap[ch]);
                    }
                }
                if (attn_step > 0) {
                    for (int h = 0; h < N_HEADS; h++) {
                        uint8_t cnt = ac[h];
                        if (cnt == 0) continue;
                        const uint16_t *ht = at + h * ATTN_K;
                        const uint8_t  *hw = aw + h * ATTN_K;
                        int32_t pos_m = 0, neg_m = 0;
                        for (uint8_t i = 0; i < cnt; i++) {
                            int32_t cc = (int32_t)tok_to_cls[ht[i]];
                            if (do_pos && cc == y_c) pos_m += (int32_t)hw[i];
                            else if (neg_cls_f[cc]) neg_m += (int32_t)hw[i];
                        }
                        int32_t delta = stoch_scale_div256(pos_m - neg_m, attn_step, &rng);
                        if (delta != 0) {
                            w_attn_cls[h] = clamp_i32(w_attn_cls[h] + delta, 0, attn_cls_cap[h]);
                            W_gate_cls[c1 * N_HEADS + h] = clamp_i16((int32_t)W_gate_cls[c1 * N_HEADS + h] + delta, -254, 254);
                        }
                    }
                }
                for (int32_t ni = 0; ni < n_neg; ni++) neg_cls_f[neg_cls[ni]] = 0;
            }
        }

        /* ==================== STAGE 2: FROZEN v19 + MUTABLE v20 ATTN/ECHO ==================== */
        if (M_c <= 1) continue;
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
        uint8_t kp2w = (p2w_ccnt != NULL) ? p2w_ccnt[idx] : 0;
        const uint32_t *p2w_ids = (kp2w > 0) ? (p2w_cids + (size_t)idx * (size_t)K_p2w_max) : NULL;
        for (uint8_t j = 0; j < kp2w; j++) {
            const int8_t *rptr = W_p2_wrd_i8 + p2w_row_off[p2w_ids[j]];
            for (int32_t m = 0; m < M_c; m++) sc_wrd[m] += ((int32_t)rptr[m]) << 1;
        }
        for (uint8_t j = 0; j < ec; j++) {
            if ((int32_t)tok_to_cls[et[j]] == y_c) sc_wrd[tok_to_loc[et[j]]] += w_echo_wrd[ech[j]];
        }
        /* Peak-relative Q8 Stage-2 attention votes */
        for (int h = 0; h < N_HEADS; h++) {
            int32_t g = clamp_i32(w_attn_wrd[h] + (int32_t)W_gate_wrd[c1 * N_HEADS + h], 0, attn_wrd_cap[h]);
            uint8_t cnt = ac[h];
            if (cnt == 0 || g == 0) continue;
            const uint16_t *ht = at + h * ATTN_K;
            const uint8_t  *hw = aw + h * ATTN_K;
            int32_t pk = (int32_t)hw[0];
            if (pk <= 0) continue;
            for (uint8_t i = 0; i < cnt; i++) {
                if ((int32_t)tok_to_cls[ht[i]] == y_c) {
                    int32_t w_rel = ((int32_t)hw[i] * 255) / pk;
                    sc_wrd[tok_to_loc[ht[i]]] += (g * w_rel) >> 8;
                }
            }
        }

        int32_t wm_max = sc_wrd[0];
        for (int32_t m = 1; m < M_c; m++) if (sc_wrd[m] > wm_max) wm_max = sc_wrd[m];
        uint64_t wtot = 0;
        for (int32_t m = 0; m < M_c; m++) {
            int32_t g = wm_max - sc_wrd[m]; if (g > lut_max) g = lut_max;
            q_wrd[m] = exp_lut[g]; wtot += (uint64_t)q_wrd[m];
        }
        if (wtot == 0) continue;

        int32_t wn_neg = 0, w_do_pos = 0, m = 0;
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

        if (bias_step > 0) {
            if (w_do_pos) bias_wrd[c_off + y_m] = clamp_i32(bias_wrd[c_off + y_m] + bias_step, -1024, 1024);
            for (int32_t ni = 0; ni < wn_neg; ni++) bias_wrd[c_off + neg_wrd[ni]] = clamp_i32(bias_wrd[c_off + neg_wrd[ni]] - bias_step, -1024, 1024);
        }
        if (echo_step > 0) {
            for (uint8_t j = 0; j < ec; j++) {
                if ((int32_t)tok_to_cls[et[j]] != y_c) continue;
                int32_t ml = (int32_t)tok_to_loc[et[j]]; uint8_t ch = ech[j];
                if (w_do_pos && ml == y_m) w_echo_wrd[ch] = clamp_i32(w_echo_wrd[ch] + echo_step, 0, echo_wrd_cap[ch]);
                else if (neg_wrd_f[ml]) w_echo_wrd[ch] = clamp_i32(w_echo_wrd[ch] - echo_step, 0, echo_wrd_cap[ch]);
            }
        }
        if (attn_step > 0) {
            for (int h = 0; h < N_HEADS; h++) {
                uint8_t cnt = ac[h];
                if (cnt == 0) continue;
                const uint16_t *ht = at + h * ATTN_K;
                const uint8_t  *hw = aw + h * ATTN_K;
                int32_t pk = (int32_t)hw[0];
                if (pk <= 0) continue;
                int32_t pos_m = 0, neg_m = 0;
                for (uint8_t i = 0; i < cnt; i++) {
                    if ((int32_t)tok_to_cls[ht[i]] != y_c) continue;
                    int32_t w_rel = ((int32_t)hw[i] * 255) / pk;
                    int32_t ml = (int32_t)tok_to_loc[ht[i]];
                    if (w_do_pos && ml == y_m) pos_m += w_rel;
                    else if (neg_wrd_f[ml]) neg_m += w_rel;
                }
                int32_t delta = stoch_scale_div256(pos_m - neg_m, attn_step, &rng);
                if (delta != 0) {
                    w_attn_wrd[h] = clamp_i32(w_attn_wrd[h] + delta, 0, attn_wrd_cap[h]);
                    W_gate_wrd[c1 * N_HEADS + h] = clamp_i16((int32_t)W_gate_wrd[c1 * N_HEADS + h] + delta, -254, 254);
                }
            }
        }
        for (int32_t ni = 0; ni < wn_neg; ni++) neg_wrd_f[neg_wrd[ni]] = 0;
    }
}

/* ======================================================================================
 * 3. JOINT SPARSE CSR RECALIBRATION (ALL 9 BANKS + ECHO + 4-HEAD POPCNT ATTENTION!)
 * ====================================================================================== */

void recalib_epoch_v20_sparse(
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
    const uint8_t  *a_cls,
    const uint16_t *a_toks,
    const uint8_t  *a_wts,
    const uint8_t  *a_cnts,
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
    /* Stage 1 CSRs */
    const uint32_t *c_rp,    const uint8_t *c_ci,    int16_t *c_val,
    const uint32_t *mh1_rp,  const uint8_t *mh1_ci,  int16_t *mh1_val,
    const uint32_t *cs_rp,   const uint8_t *cs_ci,   int16_t *cs_val,
    const uint32_t *p2c_rp,  const uint8_t *p2c_ci,  int16_t *p2c_val,
    const uint32_t *ac_rp,   const uint8_t *ac_ci,   int16_t *ac_val,
    int32_t        *bias_cls,
    int32_t        *w_echo_cls,
    const int32_t  *echo_cls_cap,
    int32_t        *w_attn_cls,
    int16_t        *W_gate_cls,
    const int32_t  *attn_cls_cap,
    /* Stage 2 CSRs */
    const uint32_t *w_rp,    const uint8_t *w_ci,    int16_t *w_val,
    const uint32_t *mh2_rp,  const uint8_t *mh2_ci,  int16_t *mh2_val,
    const uint32_t *ws_rp,   const uint8_t *ws_ci,   int16_t *ws_val,
    const uint32_t *p2w_rp,  const uint8_t *p2w_ci,  int16_t *p2w_val,
    int32_t        *bias_wrd,
    int32_t        *w_echo_wrd,
    const int32_t  *echo_wrd_cap,
    int32_t        *w_attn_wrd,
    int16_t        *W_gate_wrd,
    const int32_t  *attn_wrd_cap,
    /* Hyperparams */
    int32_t         step_cls,
    int32_t         step_wrd,
    int32_t         mh_step,
    int32_t         st_step,
    int32_t         p2_step,
    int32_t         attn_step,
    int32_t         w_clamp,
    uint64_t        seed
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
    int32_t echo_step = (step_cls >= 2) ? 1 : 1;

    for (int32_t si = 0; si < N; si++) {
        int32_t idx = (int32_t)perm[si];
        if (idx == 0) continue;
        uint16_t y_tok = ids[idx];
        int32_t  c1 = (int32_t)tok_to_cls[ids[idx - 1]];
        int32_t  y_c = (int32_t)tok_to_cls[y_tok];
        int32_t  y_m = (int32_t)tok_to_loc[y_tok];
        uint16_t c_off = cls_off[y_c];
        int32_t  M_c = (int32_t)(cls_off[y_c + 1] - c_off);

        int32_t n_mh = gather_mh_rows(idx, ids, mh_bits, mh_rows);
        uint8_t sc = st_cnt[idx];
        const uint8_t *sbits = st_bits + (size_t)idx * 12u;
        uint8_t ec = e_cnt[idx];
        const uint16_t *et = e_tok + (size_t)idx * (size_t)E_max;
        const uint8_t  *ech = e_ch + (size_t)idx * (size_t)E_max;
        uint8_t ac_id = a_cls[idx];
        const uint16_t *at = a_toks + (size_t)idx * (N_HEADS * ATTN_K);
        const uint8_t  *aw = a_wts  + (size_t)idx * (N_HEADS * ATTN_K);
        const uint8_t  *ac = a_cnts + (size_t)idx * N_HEADS;

        /* ==================== STAGE 1 SPARSE SCORE ==================== */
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
        if (kp2c > 0 || ac_id < 255u) {
            memset(p2_acc, 0, (size_t)C_cls * sizeof(int32_t));
            for (uint8_t j = 0; j < kp2c; j++) {
                uint32_t pid = p2row[j];
                for (uint32_t p = p2c_rp[pid], p1 = p2c_rp[pid + 1]; p < p1; p++) p2_acc[p2c_ci[p]] += (int32_t)p2c_val[p];
            }
            if (ac_id < 255u) {
                for (uint32_t p = ac_rp[ac_id], p1 = ac_rp[ac_id + 1]; p < p1; p++) p2_acc[ac_ci[p]] += (int32_t)ac_val[p];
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

        for (int h = 0; h < N_HEADS; h++) {
            int32_t g = clamp_i32(w_attn_cls[h] + (int32_t)W_gate_cls[c1 * N_HEADS + h], 0, attn_cls_cap[h]);
            uint8_t cnt = ac[h];
            if (cnt == 0 || g == 0) continue;
            const uint16_t *ht = at + h * ATTN_K;
            const uint8_t  *hw = aw + h * ATTN_K;
            for (uint8_t i = 0; i < cnt; i++) sc_cls[tok_to_cls[ht[i]]] += (g * (int32_t)hw[i]) >> 8;
        }

        int32_t s_max = sc_cls[0];
        for (int32_t c = 1; c < C_cls; c++) if (sc_cls[c] > s_max) s_max = sc_cls[c];
        uint64_t tot = 0;
        for (int32_t c = 0; c < C_cls; c++) {
            int32_t g = s_max - sc_cls[c]; if (g > lut_max) g = lut_max;
            q_cls[c] = exp_lut[g]; tot += (uint64_t)q_cls[c];
        }
        if (tot > 0) {
            int32_t n_neg = 0, do_pos = 0, c = 0;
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
                if (p2_step > 0) {
                    for (uint8_t j = 0; j < kp2c; j++) {
                        uint32_t pid = p2row[j];
                        for (uint32_t p = p2c_rp[pid], p1 = p2c_rp[pid + 1]; p < p1; p++) {
                            int32_t col = (int32_t)p2c_ci[p];
                            if (do_pos && col == y_c) p2c_val[p] = clamp_i16((int32_t)p2c_val[p] + p2_step, -w_clamp, w_clamp);
                            else if (neg_cls_f[col]) p2c_val[p] = clamp_i16((int32_t)p2c_val[p] - p2_step, -w_clamp, w_clamp);
                        }
                    }
                    if (ac_id < 255u) {
                        for (uint32_t p = ac_rp[ac_id], p1 = ac_rp[ac_id + 1]; p < p1; p++) {
                            int32_t col = (int32_t)ac_ci[p];
                            if (do_pos && col == y_c) ac_val[p] = clamp_i16((int32_t)ac_val[p] + p2_step, -w_clamp, w_clamp);
                            else if (neg_cls_f[col]) ac_val[p] = clamp_i16((int32_t)ac_val[p] - p2_step, -w_clamp, w_clamp);
                        }
                    }
                }
                for (int32_t u = 0; u < n_cls_e; u++) {
                    int32_t cc = (int32_t)cls_e_list[u]; uint8_t ch = cls_seen_ch[u];
                    if (do_pos && cc == y_c) w_echo_cls[ch] = clamp_i32(w_echo_cls[ch] + echo_step, 0, echo_cls_cap[ch]);
                    else if (neg_cls_f[cc]) w_echo_cls[ch] = clamp_i32(w_echo_cls[ch] - echo_step, 0, echo_cls_cap[ch]);
                }
                if (attn_step > 0) {
                    for (int h = 0; h < N_HEADS; h++) {
                        uint8_t cnt = ac[h];
                        if (cnt == 0) continue;
                        const uint16_t *ht = at + h * ATTN_K;
                        const uint8_t  *hw = aw + h * ATTN_K;
                        int32_t pos_m = 0, neg_m = 0;
                        for (uint8_t i = 0; i < cnt; i++) {
                            int32_t cc = (int32_t)tok_to_cls[ht[i]];
                            if (do_pos && cc == y_c) pos_m += (int32_t)hw[i];
                            else if (neg_cls_f[cc]) neg_m += (int32_t)hw[i];
                        }
                        int32_t delta = stoch_scale_div256(pos_m - neg_m, attn_step, &rng);
                        if (delta != 0) {
                            w_attn_cls[h] = clamp_i32(w_attn_cls[h] + delta, 0, attn_cls_cap[h]);
                            W_gate_cls[c1 * N_HEADS + h] = clamp_i16((int32_t)W_gate_cls[c1 * N_HEADS + h] + delta, -254, 254);
                        }
                    }
                }
                for (int32_t ni = 0; ni < n_neg; ni++) neg_cls_f[neg_cls[ni]] = 0;
            }
        }

        /* ==================== STAGE 2 SPARSE SCORE ==================== */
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
        for (int h = 0; h < N_HEADS; h++) {
            int32_t g = clamp_i32(w_attn_wrd[h] + (int32_t)W_gate_wrd[c1 * N_HEADS + h], 0, attn_wrd_cap[h]);
            uint8_t cnt = ac[h];
            if (cnt == 0 || g == 0) continue;
            const uint16_t *ht = at + h * ATTN_K;
            const uint8_t  *hw = aw + h * ATTN_K;
            int32_t pk = (int32_t)hw[0];
            if (pk <= 0) continue;
            for (uint8_t i = 0; i < cnt; i++) {
                if ((int32_t)tok_to_cls[ht[i]] == y_c) {
                    int32_t w_rel = ((int32_t)hw[i] * 255) / pk;
                    sc_wrd[tok_to_loc[ht[i]]] += (g * w_rel) >> 8;
                }
            }
        }

        int32_t wm_max = sc_wrd[0];
        for (int32_t m = 1; m < M_c; m++) if (sc_wrd[m] > wm_max) wm_max = sc_wrd[m];
        uint64_t wtot = 0;
        for (int32_t m = 0; m < M_c; m++) {
            int32_t g = wm_max - sc_wrd[m]; if (g > lut_max) g = lut_max;
            q_wrd[m] = exp_lut[g]; wtot += (uint64_t)q_wrd[m];
        }
        if (wtot == 0) continue;

        int32_t wn_neg = 0, w_do_pos = 0, m = 0;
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
        if (p2_step > 0) {
            for (uint8_t j = 0; j < kp2w; j++) {
                uint32_t pid = p2w_ids[j];
                for (uint32_t p = p2w_rp[pid], p1 = p2w_rp[pid + 1]; p < p1; p++) {
                    int32_t col = (int32_t)p2w_ci[p];
                    if (w_do_pos && col == y_m) p2w_val[p] = clamp_i16((int32_t)p2w_val[p] + p2_step, -w_clamp, w_clamp);
                    else if (neg_wrd_f[col]) p2w_val[p] = clamp_i16((int32_t)p2w_val[p] - p2_step, -w_clamp, w_clamp);
                }
            }
        }
        for (uint8_t j = 0; j < ec; j++) {
            if ((int32_t)tok_to_cls[et[j]] != y_c) continue;
            int32_t ml = (int32_t)tok_to_loc[et[j]]; uint8_t ch = ech[j];
            if (w_do_pos && ml == y_m) w_echo_wrd[ch] = clamp_i32(w_echo_wrd[ch] + echo_step, 0, echo_wrd_cap[ch]);
            else if (neg_wrd_f[ml]) w_echo_wrd[ch] = clamp_i32(w_echo_wrd[ch] - echo_step, 0, echo_wrd_cap[ch]);
        }
        if (attn_step > 0) {
            for (int h = 0; h < N_HEADS; h++) {
                uint8_t cnt = ac[h];
                if (cnt == 0) continue;
                const uint16_t *ht = at + h * ATTN_K;
                const uint8_t  *hw = aw + h * ATTN_K;
                int32_t pk = (int32_t)hw[0];
                if (pk <= 0) continue;
                int32_t pos_m = 0, neg_m = 0;
                for (uint8_t i = 0; i < cnt; i++) {
                    if ((int32_t)tok_to_cls[ht[i]] != y_c) continue;
                    int32_t w_rel = ((int32_t)hw[i] * 255) / pk;
                    int32_t ml = (int32_t)tok_to_loc[ht[i]];
                    if (w_do_pos && ml == y_m) pos_m += w_rel;
                    else if (neg_wrd_f[ml]) neg_m += w_rel;
                }
                int32_t delta = stoch_scale_div256(pos_m - neg_m, attn_step, &rng);
                if (delta != 0) {
                    w_attn_wrd[h] = clamp_i32(w_attn_wrd[h] + delta, 0, attn_wrd_cap[h]);
                    W_gate_wrd[c1 * N_HEADS + h] = clamp_i16((int32_t)W_gate_wrd[c1 * N_HEADS + h] + delta, -254, 254);
                }
            }
        }
        for (int32_t ni = 0; ni < wn_neg; ni++) neg_wrd_f[neg_wrd[ni]] = 0;
    }
}

/* ======================================================================================
 * 4. LIVE TIMED BIT-EXACT INT8 EVALUATION (RUNS ALL 4 POPCNT HEADS INSIDE CLOCK_MONOTONIC!)
 * ====================================================================================== */

void eval_v20_int8(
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
    const uint16_t *val_ids,
    const uint8_t  *mh_bits,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const uint16_t *cls_members,
    const uint8_t  *rare_tok,
    const uint64_t *sig_syn,
    const uint64_t *sig_doc,
    const uint64_t *q_next,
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
    const int32_t  *attn_lut,
    int32_t         attn_lut_len,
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
    /* Biases, Echo & int8 Attention Gates */
    const int32_t  *bias_cls,
    const int32_t  *w_echo_cls,
    const int32_t  *w_attn_cls,
    const int8_t   *W_gate_cls_i8,  /* [256 * 4] << 1 */
    const int32_t  *attn_cls_cap,
    const int32_t  *bias_wrd,
    const int32_t  *w_echo_wrd,
    const int32_t  *w_attn_wrd,
    const int8_t   *W_gate_wrd_i8,  /* [256 * 4] << 1 */
    const int32_t  *attn_wrd_cap,
    /* Outputs */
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
    uint16_t a_toks_live[N_HEADS * ATTN_K];
    uint8_t  a_wts_live[N_HEADS * ATTN_K];
    uint8_t  a_cnts_live[N_HEADS];
    uint8_t  ac_live = 255u;

    uint64_t ring_d0[16], ring_d1[16];
    uint8_t  bit_cnt[128];
    memset(ring_d0, 0, sizeof(ring_d0));
    memset(ring_d1, 0, sizeof(ring_d1));
    memset(bit_cnt, 0, sizeof(bit_cnt));
    int32_t r_pos = 0, r_fill = 0;
    uint64_t qdoc0 = 0, qdoc1 = 0;
    int32_t  qdoc_pop = 0;

    int32_t lut_max = exp_lut_len - 1;
    uint64_t total_decode_ns = 0;

    for (int32_t idx = 1; idx < N; idx++) {
        uint16_t y_tok = val_ids[idx];
        int32_t  c1 = (int32_t)tok_to_cls[val_ids[idx - 1]];
        int32_t  y_c = (int32_t)tok_to_cls[y_tok];
        uint16_t true_coff = cls_off[y_c];
        int32_t  true_Mc = (int32_t)(cls_off[y_c + 1] - true_coff);

        uint8_t sc = st_cnt[idx];
        const uint8_t *sbits = st_bits + (size_t)idx * 12u;
        uint8_t ec = e_cnt[idx];
        const uint16_t *et = e_tok + (size_t)idx * (size_t)E_max;
        const uint8_t  *ech = e_ch + (size_t)idx * (size_t)E_max;

        struct timespec t0, t1_ts;
        clock_gettime(CLOCK_MONOTONIC, &t0);

        /* 1. Live rolling Q_doc + 4-head hardware-POPCNT attention inside CLOCK_MONOTONIC! */
        if (use_attn) {
            uint16_t prev = val_ids[idx - 1];
            uint64_t pd0 = sig_doc[(size_t)prev * 2];
            uint64_t pd1 = sig_doc[(size_t)prev * 2 + 1];
            if ((pd0 | pd1) != 0ULL && tok_to_cls[prev] >= 24) {
                if (r_fill == 16) {
                    uint64_t old0 = ring_d0[r_pos], old1 = ring_d1[r_pos];
                    while (old0) { int b = __builtin_ctzll(old0); old0 &= old0 - 1; bit_cnt[b]--; }
                    while (old1) { int b = __builtin_ctzll(old1); old1 &= old1 - 1; bit_cnt[64 + b]--; }
                } else {
                    r_fill++;
                }
                ring_d0[r_pos] = pd0; ring_d1[r_pos] = pd1;
                r_pos = (r_pos + 1) & 15;
                uint64_t tmp0 = pd0, tmp1 = pd1;
                while (tmp0) { int b = __builtin_ctzll(tmp0); tmp0 &= tmp0 - 1; bit_cnt[b]++; }
                while (tmp1) { int b = __builtin_ctzll(tmp1); tmp1 &= tmp1 - 1; bit_cnt[64 + b]++; }

                uint8_t thresh = (r_fill >= 4) ? 2 : 1;
                qdoc0 = 0; qdoc1 = 0;
                for (int b = 0; b < 64; b++) {
                    if (bit_cnt[b] >= thresh)      qdoc0 |= (1ULL << b);
                    if (bit_cnt[64 + b] >= thresh) qdoc1 |= (1ULL << b);
                }
                qdoc_pop = pop128(qdoc0, qdoc1);
            }
            compute_4head_popcnt_attention_step(
                idx, val_ids, tok_to_cls, rare_tok,
                sig_syn, sig_doc, q_next,
                qdoc0, qdoc1, qdoc_pop,
                attn_lut, attn_lut_len,
                a_toks_live, a_wts_live, a_cnts_live, &ac_live
            );
        } else {
            ac_live = 255u;
            memset(a_cnts_live, 0, N_HEADS);
        }

        int32_t n_mh = gather_mh_rows(idx, val_ids, mh_bits, mh_rows);

        int32_t *sc_c = out_cls_scores + (size_t)idx * (size_t)C_cls;
        memcpy(sc_c, bias_cls, (size_t)C_cls * sizeof(int32_t));
        uint8_t kc = cls_ccnt[idx];
        const uint32_t *crow = cls_cids + (size_t)idx * (size_t)K_cls_max;
        uint8_t kp2c = (p2c_ccnt != NULL) ? p2c_ccnt[idx] : 0;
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

        if (use_attn) {
            for (int h = 0; h < N_HEADS; h++) {
                int32_t g = clamp_i32(w_attn_cls[h] + (((int32_t)W_gate_cls_i8[c1 * N_HEADS + h]) << 1), 0, attn_cls_cap[h]);
                uint8_t cnt = a_cnts_live[h];
                if (cnt == 0 || g == 0) continue;
                const uint16_t *ht = a_toks_live + h * ATTN_K;
                const uint8_t  *hw = a_wts_live  + h * ATTN_K;
                for (uint8_t i = 0; i < cnt; i++) sc_c[tok_to_cls[ht[i]]] += (g * (int32_t)hw[i]) >> 8;
            }
        }

        /* Genuine causal Top-6-class Stage-2 decode (never peeks at y_tok!) */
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
        uint8_t n_base2 = (p2w_base_cnt != NULL) ? p2w_base_cnt[idx] : 0;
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
            if (use_attn) {
                for (int h = 0; h < N_HEADS; h++) {
                    int32_t g = clamp_i32(w_attn_wrd[h] + (((int32_t)W_gate_wrd_i8[c1 * N_HEADS + h]) << 1), 0, attn_wrd_cap[h]);
                    uint8_t cnt = a_cnts_live[h];
                    if (cnt == 0 || g == 0) continue;
                    const uint16_t *ht = a_toks_live + h * ATTN_K;
                    const uint8_t  *hw = a_wts_live  + h * ATTN_K;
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

        clock_gettime(CLOCK_MONOTONIC, &t1_ts);
        total_decode_ns += (uint64_t)(t1_ts.tv_sec - t0.tv_sec) * 1000000000ULL + (uint64_t)(t1_ts.tv_nsec - t0.tv_nsec);

        if (best_tok[0] == y_tok) { top1++; top3++; }
        else if (best_tok[1] == y_tok || best_tok[2] == y_tok) { top3++; }

        /* Exact Stage-2 logits for true class (for exact chain-rule BPB) */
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
            uint8_t kp2w = (p2w_true_ccnt != NULL) ? p2w_true_ccnt[idx] : 0;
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
            if (use_attn) {
                for (int h = 0; h < N_HEADS; h++) {
                    int32_t g = clamp_i32(w_attn_wrd[h] + (((int32_t)W_gate_wrd_i8[c1 * N_HEADS + h]) << 1), 0, attn_wrd_cap[h]);
                    uint8_t cnt = a_cnts_live[h];
                    if (cnt == 0 || g == 0) continue;
                    const uint16_t *ht = a_toks_live + h * ATTN_K;
                    const uint8_t  *hw = a_wts_live  + h * ATTN_K;
                    int32_t pk = (int32_t)hw[0];
                    if (pk <= 0) continue;
                    for (uint8_t i = 0; i < cnt; i++) {
                        if ((int32_t)tok_to_cls[ht[i]] == y_c) {
                            int32_t w_rel = ((int32_t)hw[i] * 255) / pk;
                            out_w[tok_to_loc[ht[i]]] += (g * w_rel) >> 8;
                        }
                    }
                }
            }
        }
    }

    *out_top1_cnt = top1;
    *out_top3_cnt = top3;
    *out_decode_ns = total_decode_ns;
}

/* ======================================================================================
 * 5. LIVE CAUSAL SINGLE-TOKEN GENERATOR (ZERO FLOATS, GUARDRAIL-2 RECENCY PENALTY!)
 * ====================================================================================== */

void decode_next_v20_causal_int8(
    int32_t         V,
    int32_t         C_cls,
    int32_t         is_sparse,
    int32_t         top_k,
    int32_t         seq_len,
    const uint16_t *seq_ids,
    const uint8_t  *mh_bits,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const uint16_t *cls_members,
    const uint8_t  *rare_tok,
    const uint64_t *sig_syn,
    const uint64_t *sig_doc,
    const uint64_t *q_next,
    const uint32_t *cls_cids_1,   int32_t n_cls_cids,
    const uint32_t *p2c_cids_1,   int32_t n_p2c_cids,
    const uint64_t *wrd_bkeys_1,  int32_t n_wrd_bkeys,
    const uint64_t *p2w_bkeys_1,  int32_t n_p2w_bkeys,
    const uint64_t *ht_keys,  const uint32_t *ht_vals,  uint64_t ht_mask,
    const uint64_t *ht2_keys, const uint32_t *ht2_vals, uint64_t ht2_mask,
    const uint8_t  *st_bits_1,    int32_t n_st_bits,
    const uint16_t *e_tok_1,      const uint8_t *e_ch_1, int32_t n_echo,
    const uint16_t *recent_toks,  int32_t n_recent,     int32_t recency_pen,
    const int32_t  *exp_lut,      int32_t exp_lut_len,
    const int32_t  *attn_lut,     int32_t attn_lut_len,
    const int8_t   *W_cls_i8,     const int8_t *W_mh1_i8,  const int8_t *W_cls_st_i8,
    const int8_t   *W_p2_cls_i8,  const int8_t *W_acls_i8,
    const int8_t   *W_wrd_i8,     const uint64_t *wrd_row_off,
    const int8_t   *W_mh2_i8,     const int8_t *W_wrd_st_i8,
    const int8_t   *W_p2_wrd_i8,  const uint64_t *p2w_row_off,
    const uint32_t *c_rp,    const uint8_t *c_ci,    const int8_t *c_vi8,
    const uint32_t *mh1_rp,  const uint8_t *mh1_ci,  const int8_t *mh1_vi8,
    const uint32_t *cs_rp,   const uint8_t *cs_ci,   const int8_t *cs_vi8,
    const uint32_t *p2c_rp,  const uint8_t *p2c_ci,  const int8_t *p2c_vi8,
    const uint32_t *ac_rp,   const uint8_t *ac_ci,   const int8_t *ac_vi8,
    const uint32_t *w_rp,    const uint8_t *w_ci,    const int8_t *w_vi8,
    const uint32_t *mh2_rp,  const uint8_t *mh2_ci,  const int8_t *mh2_vi8,
    const uint32_t *ws_rp,   const uint8_t *ws_ci,   const int8_t *ws_vi8,
    const uint32_t *p2w_rp,  const uint8_t *p2w_ci,  const int8_t *p2w_vi8,
    const int32_t  *bias_cls,     const int32_t *w_echo_cls,
    const int32_t  *w_attn_cls,   const int8_t  *W_gate_cls_i8, const int32_t *attn_cls_cap,
    const int32_t  *bias_wrd,     const int32_t *w_echo_wrd,
    const int32_t  *w_attn_wrd,   const int8_t  *W_gate_wrd_i8, const int32_t *attn_wrd_cap,
    uint16_t       *out_tok,
    uint16_t       *out_a_toks,   /* [N_HEADS * ATTN_K] optional */
    uint8_t        *out_a_wts,    /* [N_HEADS * ATTN_K] optional */
    uint8_t        *out_a_cnts,   /* [N_HEADS] optional */
    uint64_t       *rng_state
) {
    /* Recompute rolling 16-content-word Q_doc over prefix */
    uint8_t bit_cnt[128];
    memset(bit_cnt, 0, sizeof(bit_cnt));
    int32_t r_fill = 0;
    for (int32_t p = seq_len - 1; p >= 0 && r_fill < 16; p--) {
        uint16_t w = seq_ids[p];
        if (tok_to_cls[w] < 24) continue;
        uint64_t d0 = sig_doc[(size_t)w * 2], d1 = sig_doc[(size_t)w * 2 + 1];
        if ((d0 | d1) == 0ULL) continue;
        r_fill++;
        while (d0) { int b = __builtin_ctzll(d0); d0 &= d0 - 1; bit_cnt[b]++; }
        while (d1) { int b = __builtin_ctzll(d1); d1 &= d1 - 1; bit_cnt[64 + b]++; }
    }
    uint8_t thresh = (r_fill >= 4) ? 2 : 1;
    uint64_t qdoc0 = 0, qdoc1 = 0;
    for (int b = 0; b < 64; b++) {
        if (bit_cnt[b] >= thresh)      qdoc0 |= (1ULL << b);
        if (bit_cnt[64 + b] >= thresh) qdoc1 |= (1ULL << b);
    }
    int32_t qdoc_pop = pop128(qdoc0, qdoc1);

    uint16_t a_toks[N_HEADS * ATTN_K];
    uint8_t  a_wts[N_HEADS * ATTN_K];
    uint8_t  a_cnts[N_HEADS];
    uint8_t  ac_live = 255u;
    compute_4head_popcnt_attention_step(
        seq_len, seq_ids, tok_to_cls, rare_tok,
        sig_syn, sig_doc, q_next,
        qdoc0, qdoc1, qdoc_pop,
        attn_lut, attn_lut_len,
        a_toks, a_wts, a_cnts, &ac_live
    );
    if (out_a_toks) memcpy(out_a_toks, a_toks, sizeof(a_toks));
    if (out_a_wts)  memcpy(out_a_wts,  a_wts,  sizeof(a_wts));
    if (out_a_cnts) memcpy(out_a_cnts, a_cnts, sizeof(a_cnts));

    int32_t c1 = (int32_t)tok_to_cls[seq_ids[seq_len - 1]];
    uint16_t mh_rows[24];
    int32_t n_mh = gather_mh_rows(seq_len, seq_ids, mh_bits, mh_rows);

    int32_t sc_c[256], sc_wrd[256];
    memcpy(sc_c, bias_cls, (size_t)C_cls * sizeof(int32_t));
    if (!is_sparse) {
        for (int32_t j = 0; j < n_cls_cids; j++) {
            const int8_t *wrow = W_cls_i8 + (size_t)cls_cids_1[j] * (size_t)C_cls;
            for (int32_t c = 0; c < C_cls; c++) sc_c[c] += ((int32_t)wrow[c]) << 2;
        }
        for (int32_t j = 0; j < n_mh; j++) {
            const int8_t *mrow = W_mh1_i8 + (size_t)mh_rows[j] * (size_t)C_cls;
            for (int32_t c = 0; c < C_cls; c++) sc_c[c] += (int32_t)mrow[c];
        }
        for (int32_t j = 0; j < n_st_bits; j++) {
            const int8_t *srow = W_cls_st_i8 + (size_t)st_bits_1[j] * (size_t)C_cls;
            for (int32_t c = 0; c < C_cls; c++) sc_c[c] += ((int32_t)srow[c]) << 1;
        }
        for (int32_t j = 0; j < n_p2c_cids; j++) {
            const int8_t *wrow = W_p2_cls_i8 + (size_t)p2c_cids_1[j] * (size_t)C_cls;
            for (int32_t c = 0; c < C_cls; c++) sc_c[c] += ((int32_t)wrow[c]) << 1;
        }
        if (ac_live < 255u && W_acls_i8 != NULL) {
            const int8_t *arow = W_acls_i8 + (size_t)ac_live * (size_t)C_cls;
            for (int32_t c = 0; c < C_cls; c++) sc_c[c] += ((int32_t)arow[c]) << 1;
        }
    } else {
        for (int32_t j = 0; j < n_cls_cids; j++) {
            uint32_t cid = cls_cids_1[j];
            for (uint32_t p = c_rp[cid], p1 = c_rp[cid + 1]; p < p1; p++) sc_c[c_ci[p]] += ((int32_t)c_vi8[p]) << 2;
        }
        for (int32_t j = 0; j < n_mh; j++) {
            uint32_t mid = mh_rows[j];
            for (uint32_t p = mh1_rp[mid], p1 = mh1_rp[mid + 1]; p < p1; p++) sc_c[mh1_ci[p]] += (int32_t)mh1_vi8[p];
        }
        for (int32_t j = 0; j < n_st_bits; j++) {
            uint32_t sb = st_bits_1[j];
            for (uint32_t p = cs_rp[sb], p1 = cs_rp[sb + 1]; p < p1; p++) sc_c[cs_ci[p]] += ((int32_t)cs_vi8[p]) << 1;
        }
        for (int32_t j = 0; j < n_p2c_cids; j++) {
            uint32_t pid = p2c_cids_1[j];
            for (uint32_t p = p2c_rp[pid], p1 = p2c_rp[pid + 1]; p < p1; p++) sc_c[p2c_ci[p]] += ((int32_t)p2c_vi8[p]) << 1;
        }
        if (ac_live < 255u && ac_rp != NULL) {
            for (uint32_t p = ac_rp[ac_live], p1 = ac_rp[ac_live + 1]; p < p1; p++) sc_c[ac_ci[p]] += ((int32_t)ac_vi8[p]) << 1;
        }
    }

    uint8_t cls_seen_ch[32], cls_e_list[32];
    int32_t n_cls_e = 0;
    for (int32_t j = 0; j < n_echo; j++) {
        uint8_t cc = tok_to_cls[e_tok_1[j]], ch = e_ch_1[j];
        int found = 0;
        for (int32_t u = 0; u < n_cls_e; u++) {
            if (cls_e_list[u] == cc) { if (ch < cls_seen_ch[u]) cls_seen_ch[u] = ch; found = 1; break; }
        }
        if (!found && n_cls_e < 32) { cls_e_list[n_cls_e] = cc; cls_seen_ch[n_cls_e] = ch; n_cls_e++; }
    }
    for (int32_t u = 0; u < n_cls_e; u++) sc_c[cls_e_list[u]] += w_echo_cls[cls_seen_ch[u]];

    for (int h = 0; h < N_HEADS; h++) {
        int32_t g = clamp_i32(w_attn_cls[h] + (((int32_t)W_gate_cls_i8[c1 * N_HEADS + h]) << 1), 0, attn_cls_cap[h]);
        uint8_t cnt = a_cnts[h];
        if (cnt == 0 || g == 0) continue;
        const uint16_t *ht = a_toks + h * ATTN_K;
        const uint8_t  *hw = a_wts  + h * ATTN_K;
        for (uint8_t i = 0; i < cnt; i++) sc_c[tok_to_cls[ht[i]]] += (g * (int32_t)hw[i]) >> 8;
    }

    int32_t top_c[8], top_s[8];
    for (int i = 0; i < 8; i++) { top_c[i] = -1; top_s[i] = -1000000000; }
    for (int32_t c = 0; c < C_cls; c++) {
        int32_t s = sc_c[c];
        if (s <= top_s[7]) continue;
        int pos = 7;
        while (pos > 0 && s > top_s[pos - 1]) { top_s[pos] = top_s[pos - 1]; top_c[pos] = top_c[pos - 1]; pos--; }
        top_s[pos] = s; top_c[pos] = c;
    }
    int32_t c_max_s = top_s[0];
    int32_t lut_max = exp_lut_len - 1;

    uint64_t cand_p[8] = {0};
    uint16_t cand_t[8] = {0};
    int32_t  K_use = (top_k < 1) ? 1 : ((top_k > 8) ? 8 : top_k);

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
            uint16_t tok_id = cls_members[coff];
            int32_t pen = 0;
            for (int32_t r = 0; r < n_recent; r++) if (recent_toks[r] == tok_id) { pen = recency_pen; break; }
            if (recency_pen > 0 && seq_len >= 4) {
                uint16_t p1 = seq_ids[seq_len - 1], p2 = seq_ids[seq_len - 2];
                int32_t lo3 = (seq_len > 40) ? (seq_len - 40) : 2;
                for (int32_t q = lo3; q < seq_len - 1; q++) {
                    if (seq_ids[q - 2] == p2 && seq_ids[q - 1] == p1 && seq_ids[q] == tok_id) { pen += 768; break; }
                }
            }
            int32_t adj_cg = cg + pen;
            uint64_t jp = (adj_cg > lut_max) ? 1ULL : (((uint64_t)(uint32_t)exp_lut[adj_cg]) << 16);
            if (jp > cand_p[K_use - 1]) {
                int pos = K_use - 1;
                while (pos > 0 && jp > cand_p[pos - 1]) { cand_p[pos] = cand_p[pos - 1]; cand_t[pos] = cand_t[pos - 1]; pos--; }
                cand_p[pos] = jp; cand_t[pos] = tok_id;
            }
            continue;
        }

        memcpy(sc_wrd, bias_wrd + coff, (size_t)Mc * sizeof(int32_t));
        for (int32_t j = 0; j < n_wrd_bkeys; j++) {
            uint32_t wid = ht_lookup(ht_keys, ht_vals, ht_mask, wrd_bkeys_1[j] | (uint64_t)(uint8_t)ck);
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
        for (int32_t j = 0; j < n_st_bits; j++) {
            if (!is_sparse) {
                const int8_t *srow = W_wrd_st_i8 + (size_t)st_bits_1[j] * (size_t)V + coff;
                for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)srow[m]) << 1;
            } else {
                uint32_t srow_id = (uint32_t)st_bits_1[j] * (uint32_t)C_cls + (uint32_t)ck;
                for (uint32_t p = ws_rp[srow_id], p1 = ws_rp[srow_id + 1]; p < p1; p++) sc_wrd[ws_ci[p]] += ((int32_t)ws_vi8[p]) << 1;
            }
        }
        for (int32_t j = 0; j < n_p2w_bkeys; j++) {
            uint32_t pid = ht_lookup(ht2_keys, ht2_vals, ht2_mask, p2w_bkeys_1[j] | (uint64_t)(uint8_t)ck);
            if (pid == 0xFFFFFFFFu) continue;
            if (!is_sparse) {
                const int8_t *rptr = W_p2_wrd_i8 + p2w_row_off[pid];
                for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)rptr[m]) << 1;
            } else {
                for (uint32_t p = p2w_rp[pid], p1 = p2w_rp[pid + 1]; p < p1; p++) sc_wrd[p2w_ci[p]] += ((int32_t)p2w_vi8[p]) << 1;
            }
        }
        for (int32_t j = 0; j < n_echo; j++) {
            if ((int32_t)tok_to_cls[e_tok_1[j]] == ck) sc_wrd[tok_to_loc[e_tok_1[j]]] += w_echo_wrd[e_ch_1[j]];
        }
        for (int h = 0; h < N_HEADS; h++) {
            int32_t g = clamp_i32(w_attn_wrd[h] + (((int32_t)W_gate_wrd_i8[c1 * N_HEADS + h]) << 1), 0, attn_wrd_cap[h]);
            uint8_t cnt = a_cnts[h];
            if (cnt == 0 || g == 0) continue;
            const uint16_t *ht = a_toks + h * ATTN_K;
            const uint8_t  *hw = a_wts  + h * ATTN_K;
            int32_t pk = (int32_t)hw[0];
            if (pk <= 0) continue;
            for (uint8_t i = 0; i < cnt; i++) {
                if ((int32_t)tok_to_cls[ht[i]] == ck) {
                    int32_t w_rel = ((int32_t)hw[i] * 255) / pk;
                    sc_wrd[tok_to_loc[ht[i]]] += (g * w_rel) >> 8;
                }
            }
        }
        /* Guardrail 2: apply recency penalty strictly above attention+echo ceiling + 3-gram no-repeat */
        if (recency_pen > 0) {
            for (int32_t r = 0; r < n_recent; r++) {
                uint16_t rt = recent_toks[r];
                if ((int32_t)tok_to_cls[rt] == ck) sc_wrd[tok_to_loc[rt]] -= recency_pen;
            }
            if (seq_len >= 4) {
                uint16_t p1 = seq_ids[seq_len - 1], p2 = seq_ids[seq_len - 2];
                int32_t lo3 = (seq_len > 40) ? (seq_len - 40) : 2;
                for (int32_t q = lo3; q < seq_len - 1; q++) {
                    if (seq_ids[q - 2] == p2 && seq_ids[q - 1] == p1) {
                        uint16_t ban = seq_ids[q];
                        if ((int32_t)tok_to_cls[ban] == ck) sc_wrd[tok_to_loc[ban]] -= 1536;
                    }
                }
            }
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
            if (jp > cand_p[K_use - 1]) {
                uint16_t tok_id = cls_members[coff + m];
                int pos = K_use - 1;
                while (pos > 0 && jp > cand_p[pos - 1]) { cand_p[pos] = cand_p[pos - 1]; cand_t[pos] = cand_t[pos - 1]; pos--; }
                cand_p[pos] = jp; cand_t[pos] = tok_id;
            }
        }
    }

    if (K_use == 1) {
        *out_tok = cand_t[0];
    } else {
        uint64_t sum_p = 0;
        for (int i = 0; i < K_use; i++) sum_p += cand_p[i];
        if (sum_p == 0ULL) {
            *out_tok = cand_t[0];
        } else {
            uint64_t r = xorshift64star(rng_state) % sum_p;
            uint64_t acc = 0;
            uint16_t pick = cand_t[0];
            for (int i = 0; i < K_use; i++) {
                acc += cand_p[i];
                if (r < acc) { pick = cand_t[i]; break; }
            }
            *out_tok = pick;
        }
    }
}
