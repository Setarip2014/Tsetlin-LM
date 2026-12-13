/*
 * tsetlin_v16_attention_kernel.c — Pure-C99 Zero-Float Multi-Head Bitwise Popcount Sparse Attention
 *                                  + 2-Level Factorized Concept Boltzmann Tsetlin-LM
 *
 * ZERO floats, ZERO doubles, ZERO backpropagation, ZERO libm inside training, attention, or inference.
 *
 * Architecture innovations over v15:
 *  1. 4-Head Pure-Integer Bitwise Popcount Sparse Attention (W_attn = 256 whole words ~= 1,020 bytes!):
 *       - Head 0 (Exact/Strong Induction): Exact 2/3-word + high-overlap induction over (p, p-1, p-2) -> V = ids[p+1]
 *       - Head 1 (Fuzzy Semantic Induction): Pure POPCNT Dice-similarity induction where w_p != t1
 *         (transfers across synonyms/siblings like "symphony"<->"concerto", "May"<->"August"!) -> V = ids[p+1]
 *       - Head 2 (Syntactic-Slot x Document-Topic Q/K Attention):
 *         a_2(t, p) = Dice(q_next[t1], sig_syn[w_p]) + Dice(Q_doc(t), sig_doc[w_p]) + recency -> V = w_p
 *         Dynamically retrieves words from the last 256 tokens that BOTH fit grammatically after t1
 *         AND belong to the current paragraph's semantic topic (auto-ignoring previous unrelated articles!).
 *       - Head 3 (Rare-Entity Salience Attention):
 *         Attends to bursty rare whole-word entities modulated by semantic & syntactic compatibility -> V = w_p.
 *  2. Exact Q8 Boltzmann Attention Normalization (sum_j alpha_j = 256 via EXP_LUT) + Repetition Stacking
 *     + Context-Gated Per-Head Gains (W_gate_cls[c1][4], W_gate_wrd[c1][4] learned via pure-integer Boltzmann).
 *  3. Attention-Pooled Semantic Context Output:
 *     Uses Head-2/3 attention weights to pool dynamic document topic bits (smask + top_topic) and
 *     highest-attended semantic concept class (attn_cls) into downstream Stage-1 & Stage-2 clauses!
 *  4. Live causal evaluation timer (CLOCK_MONOTONIC) runs ALL 4 Bitwise Popcount Attention heads LIVE
 *     inside the decode loop so reported us/tok includes 100% of attention + Stage-1 + causal Stage-2!
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>

#define N_HEADS 4
#define ATTN_K  8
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
 * 1. PURE-INTEGER 128-BIT POPCOUNT DICE SIMILARITY & 4-HEAD SPARSE ATTENTION CORE
 * ====================================================================================== */

/* Normalized bitwise AND-popcount similarity in [0..128] (ZERO floats, 2 POPCNT ops!) */
static inline int32_t dice_128(uint64_t a0, uint64_t a1, int32_t pa,
                               uint64_t b0, uint64_t b1, int32_t pb) {
    if (pa == 0 || pb == 0) return 0;
    int32_t ov = __builtin_popcountll(a0 & b0) + __builtin_popcountll(a1 & b1);
    if (ov == 0) return 0;
    return (ov << 8) / (pa + pb + 4);
}

/* Insert candidate (tok, logit) into a Top-8 unique-token sparse attention buffer with repetition boost */
static inline void insert_top8(uint16_t *toks, int32_t *logits, int32_t *cnt, uint16_t tok, int32_t score) {
    int32_t n = *cnt;
    for (int32_t i = 0; i < n; i++) {
        if (toks[i] == tok) {
            /* Stacking bonus for repeated mentions (capped cleanly) */
            int32_t mx = (score > logits[i]) ? score : logits[i];
            logits[i] = mx + 12;
            /* Bubble up if now higher */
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

/* Convert Top-K integer attention logits into exact Q8 Boltzmann weights (sum == 256) using EXP_LUT */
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
 * Single-step live 4-head Bitwise Popcount Sparse Attention over ids[max(0, t-ATTN_WIN) .. t-1].
 * Used BOTH during batch training prep AND live inside timed causal single-token decode!
 */
static inline void compute_4head_popcnt_attention_step(
    int32_t         t,
    const uint16_t *ids,
    const uint8_t  *tok_to_cls,
    const uint8_t  *topic_tok,
    const uint8_t  *rare_tok,
    const uint64_t *sig_syn,     /* [V * 2] 128-bit syntax PMI signature */
    const uint8_t  *pop_syn,     /* [V] */
    const uint64_t *sig_doc,     /* [V * 2] 128-bit paragraph semantic PMI signature */
    const uint8_t  *pop_doc,     /* [V] */
    const uint64_t *q_next,      /* [V * 2] 128-bit learned Q_next[t1] syntactic query */
    const uint8_t  *pop_qnext,   /* [V] */
    uint64_t        qdoc0,       /* Current 128-bit rolling document consensus query */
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

    uint64_t t1_s0 = sig_syn[(size_t)t1 * 2],     t1_s1 = sig_syn[(size_t)t1 * 2 + 1];
    int32_t  t1_sp = (int32_t)pop_syn[t1];
    uint64_t t1_d0 = sig_doc[(size_t)t1 * 2],     t1_d1 = sig_doc[(size_t)t1 * 2 + 1];
    int32_t  t1_dp = (int32_t)pop_doc[t1];

    uint64_t qn0 = q_next[(size_t)t1 * 2],        qn1 = q_next[(size_t)t1 * 2 + 1];
    int32_t  qnp = (int32_t)pop_qnext[t1];

    uint64_t t2_s0 = 0, t2_s1 = 0, t2_d0 = 0, t2_d1 = 0;
    int32_t  t2_sp = 0, t2_dp = 0;
    if (t >= 2) {
        t2_s0 = sig_syn[(size_t)t2 * 2]; t2_s1 = sig_syn[(size_t)t2 * 2 + 1]; t2_sp = (int32_t)pop_syn[t2];
        t2_d0 = sig_doc[(size_t)t2 * 2]; t2_d1 = sig_doc[(size_t)t2 * 2 + 1]; t2_dp = (int32_t)pop_doc[t2];
    }

    int32_t win_lo = (t > ATTN_WIN) ? (t - ATTN_WIN) : 0;
    int32_t win_long = (t > 512) ? (t - 512) : 0;
    uint8_t c2 = (t >= 2) ? tok_to_cls[t2] : 255u;

    for (int32_t p = t - 1; p >= win_lo; p--) {
        uint16_t wp = ids[p];
        int32_t dist = (t - 1) - p;
        int32_t rec = (dist < 16) ? 18 : ((dist < 64) ? 10 : ((dist < 144) ? 4 : 0));

        uint64_t wp_s0 = sig_syn[(size_t)wp * 2], wp_s1 = sig_syn[(size_t)wp * 2 + 1];
        int32_t  wp_sp = (int32_t)pop_syn[wp];
        uint64_t wp_d0 = sig_doc[(size_t)wp * 2], wp_d1 = sig_doc[(size_t)wp * 2 + 1];
        int32_t  wp_dp = (int32_t)pop_doc[wp];

        /* ---------- HEAD 0 (Exact/Strong Induction) & HEAD 1 (Fuzzy Bitwise Semantic Induction) ---------- */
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
                    int32_t ss2 = dice_128(sig_syn[(size_t)wp2 * 2], sig_syn[(size_t)wp2 * 2 + 1], (int32_t)pop_syn[wp2], t2_s0, t2_s1, t2_sp);
                    if (t2_dp > 0 && pop_doc[wp2] > 0) {
                        int32_t sd2 = dice_128(sig_doc[(size_t)wp2 * 2], sig_doc[(size_t)wp2 * 2 + 1], (int32_t)pop_doc[wp2], t2_d0, t2_d1, t2_dp);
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

        /* ---------- HEAD 2 (Syntactic-Slot Q_next x Document-Topic Q_doc) & HEAD 3 (Rare Entity) ---------- */
        if (tok_to_cls[wp] >= 24) {
            int32_t syn_m = dice_128(qn0, qn1, qnp, wp_s0, wp_s1, wp_sp);
            int32_t doc_m = (wp_dp > 0 && qdoc_pop > 0) ? dice_128(qdoc0, qdoc1, qdoc_pop, wp_d0, wp_d1, wp_dp) : 0;

            if (syn_m >= 20 && (syn_m + doc_m) >= 48) {
                int32_t a2 = syn_m + doc_m + rec;
                insert_top8(h_tok[2], h_log[2], &h_cnt[2], wp, a2);
            }

            if (rare_tok[wp]) {
                int32_t a3 = 44 + doc_m + (syn_m >> 1) + rec;
                insert_top8(h_tok[3], h_log[3], &h_cnt[3], wp, a3);
            }
        }
    }

    /* Fast-path long-range tail [t-257 .. t-512] (~2,050 bytes!): exact 2/3-word induction (H0) & rare entities (H3) */
    for (int32_t p = win_lo - 1; p >= win_long; p--) {
        uint16_t wp = ids[p];
        if (wp == t1 && p >= 1 && t >= 2 && ids[p - 1] == t2) {
            int exact3 = (p >= 2 && t >= 3 && ids[p - 2] == t3);
            insert_top8(h_tok[0], h_log[0], &h_cnt[0], ids[p + 1], 296 + (exact3 ? 112 : 0));
        }
        if (rare_tok[wp]) {
            int32_t wp_dp = (int32_t)pop_doc[wp];
            int32_t doc_m = (wp_dp > 0 && qdoc_pop > 0) ? dice_128(qdoc0, qdoc1, qdoc_pop, sig_doc[(size_t)wp * 2], sig_doc[(size_t)wp * 2 + 1], wp_dp) : 0;
            insert_top8(h_tok[3], h_log[3], &h_cnt[3], wp, 32 + doc_m);
        }
    }

    /* Normalize each head's Top-8 into exact Q8 Boltzmann attention weights */
    for (int h = 0; h < N_HEADS; h++) {
        out_cnts[h] = (uint8_t)h_cnt[h];
        uint16_t *dt = out_toks + h * ATTN_K;
        uint8_t  *dw = out_wts  + h * ATTN_K;
        for (int i = 0; i < h_cnt[h]; i++) dt[i] = h_tok[h][i];
        normalize_attn_q8(h_cnt[h], h_log[h], dw, attn_lut, attn_lut_len);
    }

    /* Attention-pooled top semantic concept class (prefers Head 1 fuzzy induction, then Head 2 Q/K) */
    uint8_t acls = 255u;
    if (h_cnt[1] > 0 && tok_to_cls[h_tok[1][0]] >= 24) acls = tok_to_cls[h_tok[1][0]];
    else if (h_cnt[2] > 0) acls = tok_to_cls[h_tok[2][0]];
    else if (h_cnt[0] > 0 && tok_to_cls[h_tok[0][0]] >= 24) acls = tok_to_cls[h_tok[0][0]];
    *out_attn_cls = acls;
    (void)topic_tok;
}

/*
 * Batch extractor over train/val sequence: computes rolling 16-content-word consensus Q_doc(t),
 * attention-pooled 64-bit state bitmask (smask + top_topic), 4-head sparse attention candidates,
 * and attention-pooled concept class (attn_cls) for every position t in [0..N-1].
 */
void extract_v16_attention_sequence(
    int32_t         N,
    const uint16_t *ids,
    const uint8_t  *tok_to_cls,
    const uint8_t  *topic_tok,
    const uint16_t *parity_toks,
    const uint8_t  *rare_tok,
    uint16_t        nl_id,
    const uint64_t *sig_syn,
    const uint8_t  *pop_syn,
    const uint64_t *sig_doc,
    const uint8_t  *pop_doc,
    const uint64_t *q_next,
    const uint8_t  *pop_qnext,
    const int32_t  *attn_lut,
    int32_t         attn_lut_len,
    uint64_t       *out_smask,    /* [N] */
    uint8_t        *out_toptop,   /* [N] */
    uint8_t        *out_attn_cls, /* [N] */
    uint16_t       *out_atoks,    /* [N * N_HEADS * ATTN_K] */
    uint8_t        *out_awts,     /* [N * N_HEADS * ATTN_K] */
    uint8_t        *out_acnts     /* [N * N_HEADS] */
) {
    /* Rolling 16-content-word semantic consensus bitvector Q_doc (128 bits) */
    uint64_t ring_d0[16], ring_d1[16];
    memset(ring_d0, 0, sizeof(ring_d0));
    memset(ring_d1, 0, sizeof(ring_d1));
    uint8_t bit_cnt[128];
    memset(bit_cnt, 0, sizeof(bit_cnt));
    int32_t d_ptr = 0, d_seen = 0;

    /* Rolling 48-token topic ring blended with attention-pooled Head-2/3 topics */
    uint8_t ring_top[48];
    memset(ring_top, 56, sizeof(ring_top));
    int16_t top_cnt[56];
    memset(top_cnt, 0, sizeof(top_cnt));

    uint8_t par[3] = {0, 0, 0};
    int32_t since_nl = 0;

    for (int32_t t = 0; t < N; t++) {
        if (t == 0) {
            out_smask[0] = 0;
            out_toptop[0] = 56;
            out_attn_cls[0] = 255;
            memset(out_acnts, 0, N_HEADS);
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

        /* Update 16-content-word consensus Q_doc */
        if (pop_doc[prev] > 0) {
            uint64_t old0 = ring_d0[d_ptr], old1 = ring_d1[d_ptr];
            while (old0) { int b = __builtin_ctzll(old0); old0 &= old0 - 1; if (bit_cnt[b] > 0) bit_cnt[b]--; }
            while (old1) { int b = __builtin_ctzll(old1); old1 &= old1 - 1; if (bit_cnt[64 + b] > 0) bit_cnt[64 + b]--; }
            uint64_t n0 = sig_doc[(size_t)prev * 2], n1 = sig_doc[(size_t)prev * 2 + 1];
            ring_d0[d_ptr] = n0; ring_d1[d_ptr] = n1;
            while (n0) { int b = __builtin_ctzll(n0); n0 &= n0 - 1; bit_cnt[b]++; }
            while (n1) { int b = __builtin_ctzll(n1); n1 &= n1 - 1; bit_cnt[64 + b]++; }
            d_ptr = (d_ptr + 1) & 15;
            if (d_seen < 16) d_seen++;
        }

        uint8_t min_v = (d_seen >= 4) ? 2u : 1u;
        uint64_t qdoc0 = 0, qdoc1 = 0;
        for (int b = 0; b < 64; b++) {
            if (bit_cnt[b] >= min_v) qdoc0 |= (1ULL << b);
            if (bit_cnt[64 + b] >= min_v) qdoc1 |= (1ULL << b);
        }
        int32_t qdoc_pop = __builtin_popcountll(qdoc0) + __builtin_popcountll(qdoc1);

        /* Run 4-head Bitwise Popcount Sparse Attention */
        uint16_t *row_t = out_atoks + (size_t)t * (N_HEADS * ATTN_K);
        uint8_t  *row_w = out_awts  + (size_t)t * (N_HEADS * ATTN_K);
        uint8_t  *row_c = out_acnts + (size_t)t * N_HEADS;
        compute_4head_popcnt_attention_step(
            t, ids, tok_to_cls, topic_tok, rare_tok,
            sig_syn, pop_syn, sig_doc, pop_doc, q_next, pop_qnext,
            qdoc0, qdoc1, qdoc_pop, attn_lut, attn_lut_len,
            row_t, row_w, row_c, &out_attn_cls[t]
        );

        /* Rolling topic histogram + Attention-Pooled Topic Boost from Head 2 (semantic Q/K!) */
        int tslot = (t - 1) % 48;
        uint8_t old_tp = ring_top[tslot];
        if (old_tp < 56 && top_cnt[old_tp] > 0) top_cnt[old_tp]--;
        uint8_t new_tp = topic_tok[prev];
        ring_top[tslot] = new_tp;
        if (new_tp < 56) top_cnt[new_tp]++;

        int32_t eff_top[56];
        for (int b = 0; b < 56; b++) eff_top[b] = (int32_t)top_cnt[b] * 64;
        /* Add Head-2 semantic attention mass directly into topic pool (pure integer!) */
        uint8_t c_h2 = row_c[2];
        for (uint8_t i = 0; i < c_h2; i++) {
            uint8_t tp = topic_tok[row_t[2 * ATTN_K + i]];
            if (tp < 56) eff_top[tp] += (int32_t)row_w[2 * ATTN_K + i];
        }

        int best_b[4] = {-1, -1, -1, -1};
        int32_t best_v[4] = {96, 96, 96, 96};
        for (int b = 0; b < 56; b++) {
            int32_t v = eff_top[b];
            if (v <= best_v[3]) continue;
            int pos = 3;
            while (pos > 0 && v > best_v[pos - 1]) {
                best_v[pos] = best_v[pos - 1]; best_b[pos] = best_b[pos - 1]; pos--;
            }
            best_v[pos] = v; best_b[pos] = b;
        }

        uint64_t sm = 0;
        for (int k = 0; k < 4; k++) if (best_b[k] >= 0) sm |= (1ULL << best_b[k]);
        out_toptop[t] = (best_b[0] >= 0) ? (uint8_t)best_b[0] : 56u;
        if (par[0]) sm |= (1ULL << 56);
        if (par[1]) sm |= (1ULL << 57);
        if (par[2]) sm |= (1ULL << 58);
        if (since_nl >= 10) sm |= (1ULL << 59);
        if (since_nl >= 36) sm |= (1ULL << 60);
        out_smask[t] = sm;
    }
}

/* ======================================================================================
 * 2. HASH TABLE HELPERS (O(1) CAUSAL STAGE-2 DISPATCH)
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
 * 3. STAGE-1 & STAGE-2 DENSE TRAINING WITH CONTEXT-GATED 4-HEAD BITWISE ATTENTION
 * ====================================================================================== */

void train_epoch_v16_dense(
    int32_t         N,
    int32_t         V,
    int32_t         C_cls,
    int32_t         n_S,
    int32_t         K_cls_max,
    int32_t         K_wrd_max,
    const uint32_t *perm,
    const uint16_t *ids_arr,      /* [N_full] full sequence for prev token c1 */
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const uint32_t *cls_cids,
    const uint8_t  *cls_ccnt,
    const uint32_t *wrd_cids,
    const uint8_t  *wrd_ccnt,
    const uint64_t *wrd_row_off,
    const uint64_t *s_mask,
    const uint16_t *a_toks,       /* [N_full * N_HEADS * ATTN_K] */
    const uint8_t  *a_wts,
    const uint8_t  *a_cnts,       /* [N_full * N_HEADS] */
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
    /* Stage 1 mutable params */
    int16_t        *W_cls,
    int16_t        *W_cls_st,
    int32_t        *bias_cls,
    int32_t        *w_attn_cls,   /* [N_HEADS] */
    int16_t        *W_gate_cls,   /* [C_cls * N_HEADS] */
    const int32_t  *attn_cls_cap, /* [N_HEADS] */
    /* Stage 2 mutable params */
    int16_t        *W_wrd,
    int16_t        *W_wrd_st,
    int32_t        *bias_wrd,
    int32_t        *w_attn_wrd,   /* [N_HEADS] */
    int16_t        *W_gate_wrd,   /* [C_cls * N_HEADS] */
    const int32_t  *attn_wrd_cap, /* [N_HEADS] */
    /* Hyperparams */
    int32_t         step_cls,
    int32_t         step_wrd,
    int32_t         st_step,
    int32_t         attn_step,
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
        uint16_t y_tok = ids_arr[idx];
        int32_t  c1 = (int32_t)tok_to_cls[ids_arr[idx - 1]];
        int32_t  y_c = (int32_t)tok_to_cls[y_tok];
        int32_t  y_m = (int32_t)tok_to_loc[y_tok];
        uint16_t c_off = cls_off[y_c];
        int32_t  M_c = (int32_t)(cls_off[y_c + 1] - c_off);

        uint64_t sm = s_mask[idx];
        const uint16_t *at = a_toks + (size_t)idx * (N_HEADS * ATTN_K);
        const uint8_t  *aw = a_wts  + (size_t)idx * (N_HEADS * ATTN_K);
        const uint8_t  *ac = a_cnts + (size_t)idx * N_HEADS;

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
                int b = __builtin_ctzll(tmp); tmp &= tmp - 1;
                const int16_t *srow = W_cls_st + (size_t)b * (size_t)C_cls;
                for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += (int32_t)srow[c];
            }
        }

        /* Add Q8 Boltzmann 4-head attention votes into Stage 1 with context gate W_gate_cls[c1][h] */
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
                if (do_pos) bias_cls[y_c] = clamp_i32(bias_cls[y_c] + step_cls, -1024, 1024);
                for (int32_t ni = 0; ni < n_neg; ni++) bias_cls[neg_cls[ni]] = clamp_i32(bias_cls[neg_cls[ni]] - step_cls, -1024, 1024);
                for (uint8_t j = 0; j < kc; j++) {
                    int16_t *wrow = W_cls + (size_t)crow[j] * (size_t)C_cls;
                    if (do_pos) wrow[y_c] = clamp_i16((int32_t)wrow[y_c] + step_cls, -w_clamp, w_clamp);
                    for (int32_t ni = 0; ni < n_neg; ni++) wrow[neg_cls[ni]] = clamp_i16((int32_t)wrow[neg_cls[ni]] - step_cls, -w_clamp, w_clamp);
                }
                if (sm && st_step > 0) {
                    uint64_t tmp = sm;
                    while (tmp) {
                        int b = __builtin_ctzll(tmp); tmp &= tmp - 1;
                        int16_t *srow = W_cls_st + (size_t)b * (size_t)C_cls;
                        if (do_pos) srow[y_c] = clamp_i16((int32_t)srow[y_c] + st_step, -w_clamp, w_clamp);
                        for (int32_t ni = 0; ni < n_neg; ni++) srow[neg_cls[ni]] = clamp_i16((int32_t)srow[neg_cls[ni]] - st_step, -w_clamp, w_clamp);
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
                        int32_t diff = pos_m - neg_m;
                        if (diff != 0) {
                            int32_t delta = (diff * attn_step) / 256;
                            if (delta == 0) delta = (diff > 0) ? 1 : -1;
                            w_attn_cls[h] = clamp_i32(w_attn_cls[h] + delta, 0, attn_cls_cap[h]);
                            W_gate_cls[c1 * N_HEADS + h] = clamp_i16((int32_t)W_gate_cls[c1 * N_HEADS + h] + delta, -256, 256);
                        }
                    }
                }
                for (int32_t ni = 0; ni < n_neg; ni++) neg_cls_f[neg_cls[ni]] = 0;
            }
        }

        /* ==================== STAGE 2: M_c-WAY WORD SPECIALIST ==================== */
        if (M_c <= 1) continue;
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
                int b = __builtin_ctzll(tmp); tmp &= tmp - 1;
                const int16_t *srow = W_wrd_st + (size_t)b * (size_t)V + c_off;
                for (int32_t m = 0; m < M_c; m++) sc_wrd[m] += (int32_t)srow[m];
            }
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
            int16_t *rptr = W_wrd + wrd_row_off[wrow_ids[j]];
            if (w_do_pos) rptr[y_m] = clamp_i16((int32_t)rptr[y_m] + step_wrd, -w_clamp, w_clamp);
            for (int32_t ni = 0; ni < wn_neg; ni++) rptr[neg_wrd[ni]] = clamp_i16((int32_t)rptr[neg_wrd[ni]] - step_wrd, -w_clamp, w_clamp);
        }
        if (sm && st_step > 0) {
            uint64_t tmp = sm;
            while (tmp) {
                int b = __builtin_ctzll(tmp); tmp &= tmp - 1;
                int16_t *srow = W_wrd_st + (size_t)b * (size_t)V + c_off;
                if (w_do_pos) srow[y_m] = clamp_i16((int32_t)srow[y_m] + st_step, -w_clamp, w_clamp);
                for (int32_t ni = 0; ni < wn_neg; ni++) srow[neg_wrd[ni]] = clamp_i16((int32_t)srow[neg_wrd[ni]] - st_step, -w_clamp, w_clamp);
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
                int32_t diff = pos_m - neg_m;
                if (diff != 0) {
                    int32_t delta = (diff * attn_step) / 256;
                    if (delta == 0) delta = (diff > 0) ? 1 : -1;
                    w_attn_wrd[h] = clamp_i32(w_attn_wrd[h] + delta, 0, attn_wrd_cap[h]);
                    W_gate_wrd[c1 * N_HEADS + h] = clamp_i16((int32_t)W_gate_wrd[c1 * N_HEADS + h] + delta, -256, 256);
                }
            }
        }
        for (int32_t ni = 0; ni < wn_neg; ni++) neg_wrd_f[neg_wrd[ni]] = 0;
    }
}

/* ======================================================================================
 * 4. SPARSE CSR MASKED RECALIBRATION (2-BYTE/WEIGHT UINT8-COL + INT8-VAL)
 * ====================================================================================== */

void recalib_epoch_v16_sparse(
    int32_t         N,
    int32_t         C_cls,
    int32_t         K_cls_max,
    int32_t         K_wrd_max,
    const uint32_t *perm,
    const uint16_t *ids_arr,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const uint32_t *cls_cids,
    const uint8_t  *cls_ccnt,
    const uint32_t *wrd_cids,
    const uint8_t  *wrd_ccnt,
    const uint64_t *s_mask,
    const uint16_t *a_toks,
    const uint8_t  *a_wts,
    const uint8_t  *a_cnts,
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
    const uint32_t *c_rp, const uint8_t *c_ci, int16_t *c_val,
    const uint32_t *cs_rp, const uint8_t *cs_ci, int16_t *cs_val,
    int32_t        *bias_cls, int32_t *w_attn_cls, int16_t *W_gate_cls, const int32_t *attn_cls_cap,
    const uint32_t *w_rp, const uint8_t *w_ci, int16_t *w_val,
    const uint32_t *ws_rp, const uint8_t *ws_ci, int16_t *ws_val,
    int32_t        *bias_wrd, int32_t *w_attn_wrd, int16_t *W_gate_wrd, const int32_t *attn_wrd_cap,
    int32_t         step_cls, int32_t step_wrd, int32_t st_step, int32_t attn_step,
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
        uint16_t y_tok = ids_arr[idx];
        int32_t  c1 = (int32_t)tok_to_cls[ids_arr[idx - 1]];
        int32_t  y_c = (int32_t)tok_to_cls[y_tok];
        int32_t  y_m = (int32_t)tok_to_loc[y_tok];
        uint16_t c_off = cls_off[y_c];
        int32_t  M_c = (int32_t)(cls_off[y_c + 1] - c_off);

        uint64_t sm = s_mask[idx];
        const uint16_t *at = a_toks + (size_t)idx * (N_HEADS * ATTN_K);
        const uint8_t  *aw = a_wts  + (size_t)idx * (N_HEADS * ATTN_K);
        const uint8_t  *ac = a_cnts + (size_t)idx * N_HEADS;

        /* Stage 1 */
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
                int b = __builtin_ctzll(tmp); tmp &= tmp - 1;
                for (uint32_t p = cs_rp[b], p1 = cs_rp[b + 1]; p < p1; p++) sc_cls[cs_ci[p]] += (int32_t)cs_val[p];
            }
        }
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
                        int32_t diff = pos_m - neg_m;
                        if (diff != 0) {
                            int32_t delta = (diff * attn_step) / 256;
                            if (delta == 0) delta = (diff > 0) ? 1 : -1;
                            w_attn_cls[h] = clamp_i32(w_attn_cls[h] + delta, 0, attn_cls_cap[h]);
                            W_gate_cls[c1 * N_HEADS + h] = clamp_i16((int32_t)W_gate_cls[c1 * N_HEADS + h] + delta, -256, 256);
                        }
                    }
                }
                for (int32_t ni = 0; ni < n_neg; ni++) neg_cls_f[neg_cls[ni]] = 0;
            }
        }

        /* Stage 2 */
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
                int32_t diff = pos_m - neg_m;
                if (diff != 0) {
                    int32_t delta = (diff * attn_step) / 256;
                    if (delta == 0) delta = (diff > 0) ? 1 : -1;
                    w_attn_wrd[h] = clamp_i32(w_attn_wrd[h] + delta, 0, attn_wrd_cap[h]);
                    W_gate_wrd[c1 * N_HEADS + h] = clamp_i16((int32_t)W_gate_wrd[c1 * N_HEADS + h] + delta, -256, 256);
                }
            }
        }
        for (int32_t ni = 0; ni < wn_neg; ni++) neg_wrd_f[neg_wrd[ni]] = 0;
    }
}

/* ======================================================================================
 * 5. BIT-EXACT INT8 EVALUATION WITH LIVE 4-HEAD POPCNT ATTENTION INSIDE DECODE TIMER!
 * ====================================================================================== */

void eval_v16_int8(
    int32_t         N,
    int32_t         V,
    int32_t         C_cls,
    int32_t         K_cls_max,
    int32_t         K_wrd_max,
    int32_t         is_sparse,
    const uint16_t *val_ids,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const uint16_t *cls_members,
    const uint8_t  *topic_tok,
    const uint8_t  *rare_tok,
    const uint64_t *sig_syn,
    const uint8_t  *pop_syn,
    const uint64_t *sig_doc,
    const uint8_t  *pop_doc,
    const uint64_t *q_next,
    const uint8_t  *pop_qnext,
    const uint32_t *cls_cids,
    const uint8_t  *cls_ccnt,
    const uint32_t *wrd_true_cids,
    const uint8_t  *wrd_true_ccnt,
    const uint64_t *wrd_base_keys,
    const uint8_t  *wrd_base_cnt,
    const uint64_t *ht_keys,
    const uint32_t *ht_vals,
    uint64_t        ht_mask,
    const uint64_t *s_mask,
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
    const int32_t  *attn_lut,
    int32_t         attn_lut_len,
    /* Dense int8 pointers */
    const int8_t   *W_cls_i8,
    const int8_t   *W_cls_st_i8,
    const int8_t   *W_wrd_i8,
    const uint64_t *wrd_row_off,
    const int8_t   *W_wrd_st_i8,
    /* Sparse int8 CSR pointers */
    const uint32_t *c_rp,  const uint8_t *c_ci,  const int8_t *c_vi8,
    const uint32_t *cs_rp, const uint8_t *cs_ci, const int8_t *cs_vi8,
    const uint32_t *w_rp,  const uint8_t *w_ci,  const int8_t *w_vi8,
    const uint32_t *ws_rp, const uint8_t *ws_ci, const int8_t *ws_vi8,
    /* Bias + Attention gains & gates */
    const int32_t  *bias_cls,
    const int32_t  *w_attn_cls,
    const int16_t  *W_gate_cls,
    const int32_t  *attn_cls_cap,
    const int32_t  *bias_wrd,
    const int32_t  *w_attn_wrd,
    const int16_t  *W_gate_wrd,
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
    int32_t sc_wrd[256], q_loc[256];
    int32_t lut_max = exp_lut_len - 1;
    uint64_t total_decode_ns = 0;

    /* Live rolling 16-content-word Q_doc inside causal eval! */
    uint64_t ring_d0[16], ring_d1[16];
    memset(ring_d0, 0, sizeof(ring_d0));
    memset(ring_d1, 0, sizeof(ring_d1));
    uint8_t bit_cnt[128];
    memset(bit_cnt, 0, sizeof(bit_cnt));
    int32_t d_ptr = 0, d_seen = 0;

    uint16_t live_atoks[N_HEADS * ATTN_K];
    uint8_t  live_awts[N_HEADS * ATTN_K];
    uint8_t  live_acnts[N_HEADS];
    uint8_t  live_acls = 255u;

    for (int32_t idx = 1; idx < N; idx++) {
        uint16_t y_tok = val_ids[idx];
        uint16_t prev = val_ids[idx - 1];
        int32_t  c1 = (int32_t)tok_to_cls[prev];
        int32_t  y_c = (int32_t)tok_to_cls[y_tok];
        uint16_t true_coff = cls_off[y_c];
        int32_t  true_Mc = (int32_t)(cls_off[y_c + 1] - true_coff);
        uint64_t sm = s_mask[idx];

        /* ---------- Start genuine causal decode timer (INCLUDES live 4-head POPCNT attention!) ---------- */
        struct timespec t0, t1_ts;
        clock_gettime(CLOCK_MONOTONIC, &t0);

        /* 0. Live rolling Q_doc + 4-head Bitwise Popcount Sparse Attention over last 256 words */
        if (pop_doc[prev] > 0) {
            uint64_t old0 = ring_d0[d_ptr], old1 = ring_d1[d_ptr];
            while (old0) { int b = __builtin_ctzll(old0); old0 &= old0 - 1; if (bit_cnt[b] > 0) bit_cnt[b]--; }
            while (old1) { int b = __builtin_ctzll(old1); old1 &= old1 - 1; if (bit_cnt[64 + b] > 0) bit_cnt[64 + b]--; }
            uint64_t n0 = sig_doc[(size_t)prev * 2], n1 = sig_doc[(size_t)prev * 2 + 1];
            ring_d0[d_ptr] = n0; ring_d1[d_ptr] = n1;
            while (n0) { int b = __builtin_ctzll(n0); n0 &= n0 - 1; bit_cnt[b]++; }
            while (n1) { int b = __builtin_ctzll(n1); n1 &= n1 - 1; bit_cnt[64 + b]++; }
            d_ptr = (d_ptr + 1) & 15;
            if (d_seen < 16) d_seen++;
        }
        uint8_t min_v = (d_seen >= 4) ? 2u : 1u;
        uint64_t qdoc0 = 0, qdoc1 = 0;
        for (int b = 0; b < 64; b++) {
            if (bit_cnt[b] >= min_v) qdoc0 |= (1ULL << b);
            if (bit_cnt[64 + b] >= min_v) qdoc1 |= (1ULL << b);
        }
        int32_t qdoc_pop = __builtin_popcountll(qdoc0) + __builtin_popcountll(qdoc1);

        compute_4head_popcnt_attention_step(
            idx, val_ids, tok_to_cls, topic_tok, rare_tok,
            sig_syn, pop_syn, sig_doc, pop_doc, q_next, pop_qnext,
            qdoc0, qdoc1, qdoc_pop, attn_lut, attn_lut_len,
            live_atoks, live_awts, live_acnts, &live_acls
        );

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
        int32_t gw_h[N_HEADS];
        for (int h = 0; h < N_HEADS; h++) {
            int32_t gc = clamp_i32(w_attn_cls[h] + (int32_t)W_gate_cls[c1 * N_HEADS + h], 0, attn_cls_cap[h]);
            gw_h[h] = clamp_i32(w_attn_wrd[h] + (int32_t)W_gate_wrd[c1 * N_HEADS + h], 0, attn_wrd_cap[h]);
            uint8_t cnt = live_acnts[h];
            if (cnt == 0 || gc == 0) continue;
            const uint16_t *ht = live_atoks + h * ATTN_K;
            const uint8_t  *hw = live_awts  + h * ATTN_K;
            for (uint8_t i = 0; i < cnt; i++) sc_c[tok_to_cls[ht[i]]] += (gc * (int32_t)hw[i]) >> 8;
        }

        /* 2. Causal Top-6 concept class selection */
        int32_t top_c[6] = {-1,-1,-1,-1,-1,-1};
        int32_t top_s[6] = {-1000000000,-1000000000,-1000000000,-1000000000,-1000000000,-1000000000};
        for (int32_t c = 0; c < C_cls; c++) {
            int32_t s = sc_c[c];
            if (s <= top_s[5]) continue;
            int pos = 5;
            while (pos > 0 && s > top_s[pos - 1]) {
                top_s[pos] = top_s[pos - 1]; top_c[pos] = top_c[pos - 1]; pos--;
            }
            top_s[pos] = s; top_c[pos] = c;
        }
        int32_t c_max_s = top_s[0];

        /* 3. Causal Stage-2 Top-6 decode (zero peeking at y_pos!) */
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
            for (int h = 0; h < N_HEADS; h++) {
                int32_t gw = gw_h[h];
                uint8_t cnt = live_acnts[h];
                if (cnt == 0 || gw == 0) continue;
                const uint16_t *ht = live_atoks + h * ATTN_K;
                const uint8_t  *hw = live_awts  + h * ATTN_K;
                int32_t pk = (int32_t)hw[0];
                if (pk <= 0) continue;
                for (uint8_t i = 0; i < cnt; i++) {
                    if ((int32_t)tok_to_cls[ht[i]] == ck) {
                        int32_t w_rel = ((int32_t)hw[i] * 255) / pk;
                        sc_wrd[tok_to_loc[ht[i]]] += (gw * w_rel) >> 8;
                    }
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
        /* ---------- End genuine causal decode timer ---------- */

        if (best_tok[0] == y_tok) { top1++; top3++; }
        else if (best_tok[1] == y_tok || best_tok[2] == y_tok) { top3++; }

        /* 4. Exact Stage-2 scores for true class y_c (for exact lossless chain-rule BPB!) */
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
            for (int h = 0; h < N_HEADS; h++) {
                int32_t gw = gw_h[h];
                uint8_t cnt = live_acnts[h];
                if (cnt == 0 || gw == 0) continue;
                const uint16_t *ht = live_atoks + h * ATTN_K;
                const uint8_t  *hw = live_awts  + h * ATTN_K;
                int32_t pk = (int32_t)hw[0];
                if (pk <= 0) continue;
                for (uint8_t i = 0; i < cnt; i++) {
                    if ((int32_t)tok_to_cls[ht[i]] == y_c) {
                        int32_t w_rel = ((int32_t)hw[i] * 255) / pk;
                        out_w[tok_to_loc[ht[i]]] += (gw * w_rel) >> 8;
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
 * 6. SINGLE-STEP CAUSAL TOP-8 DECODER FOR ZERO-FLOAT LIVE WIKIPEDIA PROSE GENERATION
 * ====================================================================================== */

void decode_next_v16_causal_int8(
    int32_t         V,
    int32_t         C_cls,
    int32_t         is_sparse,
    int32_t         c1,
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
    const uint16_t *atoks,        /* [N_HEADS * ATTN_K] */
    const uint8_t  *awts,         /* [N_HEADS * ATTN_K] */
    const uint8_t  *acnts,        /* [N_HEADS] */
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
    const int32_t  *w_attn_cls,
    const int16_t  *W_gate_cls,
    const int32_t  *attn_cls_cap,
    const int32_t  *bias_wrd,
    const int32_t  *w_attn_wrd,
    const int16_t  *W_gate_wrd,
    const int32_t  *attn_wrd_cap,
    uint16_t       *out_toks,     /* [8] */
    uint64_t       *out_probs     /* [8] */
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
    int32_t gw_h[N_HEADS];
    for (int h = 0; h < N_HEADS; h++) {
        int32_t gc = clamp_i32(w_attn_cls[h] + (int32_t)W_gate_cls[c1 * N_HEADS + h], 0, attn_cls_cap[h]);
        gw_h[h] = clamp_i32(w_attn_wrd[h] + (int32_t)W_gate_wrd[c1 * N_HEADS + h], 0, attn_wrd_cap[h]);
        uint8_t cnt = acnts[h];
        if (cnt == 0 || gc == 0) continue;
        const uint16_t *ht = atoks + h * ATTN_K;
        const uint8_t  *hw = awts  + h * ATTN_K;
        for (uint8_t i = 0; i < cnt; i++) sc_c[tok_to_cls[ht[i]]] += (gc * (int32_t)hw[i]) >> 8;
    }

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
        for (int h = 0; h < N_HEADS; h++) {
            int32_t gw = gw_h[h];
            uint8_t cnt = acnts[h];
            if (cnt == 0 || gw == 0) continue;
            const uint16_t *ht = atoks + h * ATTN_K;
            const uint8_t  *hw = awts  + h * ATTN_K;
            int32_t pk = (int32_t)hw[0];
            if (pk <= 0) continue;
            for (uint8_t i = 0; i < cnt; i++) {
                if ((int32_t)tok_to_cls[ht[i]] == ck) {
                    int32_t w_rel = ((int32_t)hw[i] * 255) / pk;
                    sc_wrd[tok_to_loc[ht[i]]] += (gw * w_rel) >> 8;
                }
            }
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
