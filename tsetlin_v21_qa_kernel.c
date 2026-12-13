/*
 * tsetlin_v21_qa_kernel.c — Pure-C99 Zero-Float Pass-4 Modular Grounded Q&A & Multi-Turn Chat Kernel
 *
 * Strictly additive modular Pass-4 overlay (~680 KB int8 total) on top of the 100% FROZEN v20 Backbone:
 *   1. Pure-Integer Multi-Turn Focus-CAM + 4-Signal Hardware-POPCNT Evidence Retriever:
 *        - Case-folded corpus-IDF exact overlap (`lower_id[V]`, zero dictionaries)
 *        - 4-byte lowercase prefix stem overlap (`prefix4[V]`, zero lemmatizer)
 *        - Contiguous bigram & tight-window proximity match bonus
 *        - Frozen v20 128-bit hardware-POPCNT (`__builtin_popcountll`) semantic paraphrase alignment
 *        - Multi-Turn Focus-CAM (`focus_toks[16]` + progressive story cursor + Turn-0 early prior)
 *   2. Pass-4A Pure-Integer Boltzmann Multi-Hot Role-CAM (Span-Start, Span-End/Length) WITH
 *      Learned Frozen-v20 Surprise-Transition Features (`W_q0_v20[64, 64]` — zero heuristic offsets!).
 *   3. Pass-4B Frozen-Pass-4A Error-Driven Conjunction Splitting (`LOG2_Q16_LUT` surprise audit).
 *   4. Pass-4C Pure-Integer Joint Span Boltzmann Reranker over Top-24 whole-word candidate spans
 *      using span-level clause/punctuation coherence, query-overlap ratio, anchor-side alignment,
 *      entity shape coherence, and Frozen-v20 boundary/interior cohesion profiles!
 *   5. Decoupled Pure-Integer Mode/Polar Classifier (Extractive vs Polar, then Yes vs No) using
 *      query-to-evidence high-IDF match ratio, missing-IDF signal, and 100% data-learned evidence
 *      negation/affirmation token weights (`W_polar_tok[V]`) — ZERO hardcoded word lists!
 *
 * ZERO floats, ZERO doubles, ZERO backpropagation, ZERO libm (0 FP instructions verified by objdump).
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>

#define MAX_SENTS      48
#define MAX_CAND      128
#define MAX_SPAN_LEN   16
#define MAX_FOCUS      16
#define TOP_SPANS      24
#define N_Q0           64
#define N_Q01         128
#define N_CTX_TOK     129
#define N_CLS         256
#define N_MH          256
#define N_SHAPE       256
#define N_ALIGN       256
#define N_QHEAD        64
#define N_CROLE        64
#define N_V20_PROF     64
#define N_SP_F1       256   /* (inq_frac:2, punct_flag:2, shape_coh:2, adj_q:2) */
#define N_SP_F2       256   /* (len_bkt:3, sent_rank:1, same_clause:1, anchor_side:2, prev_ans:1) */
#define N_SP_V20       64   /* (start_surp_hi:2, int_coh_hi:2, end_brk_hi:2) */
#define N_MODES         3   /* 0=Extractive, 1=Yes, 2=No */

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

static inline int32_t popcnt128_and(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) {
    return __builtin_popcountll(a0 & b0) + __builtin_popcountll(a1 & b1);
}

static inline int32_t split_ht_lookup(
    const uint64_t *ht_keys, const uint32_t *ht_vals, uint64_t ht_mask, uint64_t key
) {
    if (ht_mask == 0ULL || key == 0ULL) return -1;
    uint64_t h = key;
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    uint64_t slot = h & ht_mask;
    while (1) {
        uint64_t k = ht_keys[slot];
        if (k == key) return (int32_t)ht_vals[slot];
        if (k == 0ULL) return -1;
        slot = (slot + 1ULL) & ht_mask;
    }
}

void build_split_ht_v21(
    uint32_t n_keys, const uint64_t *keys,
    uint64_t *ht_keys, uint32_t *ht_vals, uint64_t ht_mask
) {
    for (uint32_t i = 0; i < n_keys; i++) {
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
        ht_vals[slot] = i;
    }
}

void quantize_i16_to_i8_v21(const int16_t *src, int8_t *dst, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
        int32_t v = src[i];
        int32_t q = (v >= 0) ? ((v + 2) / 4) : ((v - 2) / 4);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        dst[i] = (int8_t)q;
    }
}

void apply_l1_shrink_v21(int16_t *arr, uint64_t n, int32_t l1) {
    if (l1 <= 0) return;
    for (uint64_t i = 0; i < n; i++) {
        int32_t v = arr[i];
        if (v > l1) arr[i] = (int16_t)(v - l1);
        else if (v < -l1) arr[i] = (int16_t)(v + l1);
        else arr[i] = 0;
    }
}

static inline void boltzmann_probs_q16(
    const int32_t *scores, int32_t n,
    const int32_t *exp_lut, int32_t lut_len,
    uint32_t *probs_q16
) {
    int32_t mx = scores[0];
    for (int32_t i = 1; i < n; i++) {
        if (scores[i] > mx) mx = scores[i];
    }
    uint64_t sum = 0;
    for (int32_t i = 0; i < n; i++) {
        int32_t d = mx - scores[i];
        if (d < 0) d = 0;
        if (d >= lut_len) d = lut_len - 1;
        uint32_t w = (uint32_t)exp_lut[d];
        probs_q16[i] = w;
        sum += (uint64_t)w;
    }
    if (sum == 0ULL) sum = 1ULL;
    for (int32_t i = 0; i < n; i++) {
        uint64_t p = (((uint64_t)probs_q16[i]) << 16) / sum;
        if (p > 65536ULL) p = 65536ULL;
        probs_q16[i] = (uint32_t)p;
    }
}

/* ======================================================================================
 * 1. PURE-INTEGER MULTI-TURN FOCUS-CAM + 4-SIGNAL HARDWARE-POPCNT EVIDENCE RETRIEVER
 * ====================================================================================== */

/*
 * Scores every sentence in a passage against current question + Multi-Turn Focus-CAM (`use_focus=1`)
 * and ALSO outputs `out_q_match_pct` (0..7) & `out_q_miss_idf` (0..7) for the best sentence
 * to power the decoupled zero-word-list Yes/No Polarity classifier!
 */
void score_sentences_v21(
    int32_t n_sents, const int32_t *sent_off,
    const uint16_t *ctx_ids,
    const uint16_t *q_ids, int32_t q_len,
    const uint16_t *focus_ids, int32_t focus_len, int32_t last_sent_idx, int32_t turn_idx, int32_t use_focus,
    const uint8_t *idf_q8, const uint16_t *lower_id, const uint32_t *prefix4,
    const uint64_t *sig_doc,
    int32_t *out_scores, int32_t *out_s0, int32_t *out_s1, int32_t *out_sc0, int32_t *out_sc1,
    int32_t *out_q_match_bkt, int32_t *out_q_miss_bkt
) {
    uint16_t q_low[40], q_raw[40];
    uint32_t q_pre[40];
    uint8_t  q_idf[40];
    int32_t  q_n = 0;
    int32_t  q_content_idf = 0;

    for (int32_t i = 0; i < q_len && q_n < 40; i++) {
        uint16_t w = q_ids[i];
        uint16_t lw = lower_id[w];
        uint8_t idf = idf_q8[w];
        if (idf < 35) continue;
        int dup = 0;
        for (int32_t j = 0; j < q_n; j++) {
            if (q_low[j] == lw) { dup = 1; break; }
        }
        if (dup) continue;
        q_raw[q_n] = w;
        q_low[q_n] = lw;
        q_pre[q_n] = prefix4[w];
        q_idf[q_n] = idf;
        if (idf >= 95) q_content_idf += (int32_t)idf;
        q_n++;
    }

    uint16_t f_low[MAX_FOCUS];
    uint32_t f_pre[MAX_FOCUS];
    uint8_t  f_idf[MAX_FOCUS];
    int32_t  f_n = 0;
    if (use_focus && focus_len > 0) {
        for (int32_t i = 0; i < focus_len && f_n < MAX_FOCUS; i++) {
            uint16_t w = focus_ids[i];
            uint16_t lw = lower_id[w];
            uint8_t idf = idf_q8[w];
            if (idf < 85) continue;
            int dup = 0;
            for (int32_t j = 0; j < q_n; j++) if (q_low[j] == lw) { dup = 1; break; }
            for (int32_t j = 0; !dup && j < f_n; j++) if (f_low[j] == lw) { dup = 1; break; }
            if (dup) continue;
            f_low[f_n] = lw;
            f_pre[f_n] = prefix4[w];
            f_idf[f_n] = idf;
            f_n++;
        }
    }

    int32_t focus_scale_q8 = 0;
    if (use_focus && last_sent_idx >= 0) {
        if (q_content_idf < 200) focus_scale_q8 = 256;
        else if (q_content_idf < 420) focus_scale_q8 = 192;
        else if (q_content_idf < 700) focus_scale_q8 = 128;
        else focus_scale_q8 = 64;
    }

    int32_t best0 = 0, best1 = -1;
    int32_t sc0 = -1000000, sc1 = -1000000;
    int32_t best0_m_idf = 0, best0_miss_max = 0;

    for (int32_t s = 0; s < n_sents; s++) {
        int32_t a = sent_off[s];
        int32_t b = sent_off[s + 1];
        int32_t slen = b - a;
        if (slen <= 0) {
            out_scores[s] = -10000;
            continue;
        }

        int32_t score = 0;
        int32_t match_pos[40];
        int32_t n_matched = 0;
        int32_t matched_c_idf = 0;
        int32_t max_miss_idf = 0;

        for (int32_t qi = 0; qi < q_n; qi++) {
            uint16_t ql = q_low[qi];
            uint32_t qp = q_pre[qi];
            int32_t  qidf = (int32_t)q_idf[qi];
            int32_t  exact_pos = -1, stem_pos = -1, best_pop = 0;
            uint64_t qd0 = sig_doc[(uint32_t)q_raw[qi] * 2u];
            uint64_t qd1 = sig_doc[(uint32_t)q_raw[qi] * 2u + 1u];

            for (int32_t p = a; p < b; p++) {
                uint16_t cw = ctx_ids[p];
                if (lower_id[cw] == ql) { exact_pos = p; break; }
                if (stem_pos < 0 && qp != 0u && prefix4[cw] == qp && qidf >= 85) stem_pos = p;
                if (qidf >= 95 && idf_q8[cw] >= 95) {
                    int32_t pc = popcnt128_and(qd0, qd1, sig_doc[(uint32_t)cw * 2u], sig_doc[(uint32_t)cw * 2u + 1u]);
                    if (pc > best_pop) best_pop = pc;
                }
            }

            if (exact_pos >= 0) {
                score += qidf * 2;
                if (qidf >= 75) match_pos[n_matched++] = exact_pos;
                if (qidf >= 95) matched_c_idf += qidf;
            } else if (stem_pos >= 0) {
                score += (qidf * 3) >> 1;
                if (qidf >= 75) match_pos[n_matched++] = stem_pos;
                if (qidf >= 95) matched_c_idf += (qidf * 3) >> 2;
            } else if (best_pop >= 16) {
                score += (qidf * (best_pop - 12)) >> 4;
                if (qidf >= 95 && best_pop >= 22) matched_c_idf += qidf >> 1;
                else if (qidf >= 95 && qidf > max_miss_idf) max_miss_idf = qidf;
            } else {
                if (qidf >= 95 && qidf > max_miss_idf) max_miss_idf = qidf;
            }
        }

        /* Contiguous Bigram & Proximity Bonus */
        for (int32_t i = 0; i < n_matched; i++) {
            for (int32_t j = i + 1; j < n_matched; j++) {
                int32_t d = match_pos[i] - match_pos[j];
                if (d < 0) d = -d;
                if (d <= 2) score += 140;
                else if (d <= 6) score += 65;
            }
        }

        /* Multi-Turn Focus-CAM + Progressive Narrative Cursor (CoQA!) */
        if (use_focus) {
            if (turn_idx == 0 && n_sents >= 6) {
                /* Multi-turn stories naturally open on early sentences */
                if (s == 0) score += 150;
                else if (s == 1) score += 105;
                else if (s == 2) score += 65;
                else if (s == 3) score += 35;
            } else if (focus_scale_q8 > 0) {
                int32_t f_score = 0;
                for (int32_t fi = 0; fi < f_n; fi++) {
                    uint16_t fl = f_low[fi];
                    uint32_t fp = f_pre[fi];
                    int32_t  fidf = (int32_t)f_idf[fi];
                    int hit = 0;
                    for (int32_t p = a; p < b; p++) {
                        uint16_t cw = ctx_ids[p];
                        if (lower_id[cw] == fl) { hit = 2; break; }
                        if (fp != 0u && prefix4[cw] == fp) hit = 1;
                    }
                    if (hit == 2) f_score += fidf;
                    else if (hit == 1) f_score += (fidf * 3) >> 2;
                }
                /* Progressive narrative cursor: CoQA questions walk forward through the passage! */
                int32_t ds = s - last_sent_idx;
                if (ds == 0)      f_score += 290;
                else if (ds == 1) f_score += 250;
                else if (ds == 2) f_score += 140;
                else if (ds == 3) f_score += 75;
                else if (ds == -1) f_score += 110;
                else if (ds == -2) f_score += 40;
                score += (f_score * focus_scale_q8) >> 8;
            }
        }

        if (slen > 32) score -= (slen - 32) * 3;

        out_scores[s] = score;
        if (score > sc0) {
            sc1 = sc0; best1 = best0;
            sc0 = score; best0 = s;
            best0_m_idf = matched_c_idf;
            best0_miss_max = max_miss_idf;
        } else if (score > sc1) {
            sc1 = score; best1 = s;
        }
    }

    if (best1 >= 0 && (sc1 <= 0 || sc1 * 100 < sc0 * 45)) {
        best1 = -1;
        sc1 = 0;
    }
    *out_s0 = best0;
    *out_s1 = best1;
    *out_sc0 = sc0;
    *out_sc1 = sc1;

    /* Quantize Q-to-Sentence match ratio (0..7) and max missing IDF (0..7) purely in int32 */
    int32_t pct = (q_content_idf > 0) ? ((best0_m_idf * 7) / q_content_idf) : 4;
    *out_q_match_bkt = clamp_i32(pct, 0, 7);
    *out_q_miss_bkt  = clamp_i32(best0_miss_max >> 5, 0, 7);
}

/* ======================================================================================
 * 2. COMPACT PER-CANDIDATE FEATURE EXTRACTOR (INCLUDING FROZEN v20 SURPRISE PROFILE!)
 * ====================================================================================== */

typedef struct {
    uint16_t tok;          /* BPE-8192 token ID */
    uint8_t  cls;          /* frozen v15 concept class (0..255) */
    uint8_t  l1_cls;       /* left-1 concept class */
    uint8_t  r1_cls;       /* right-1 concept class */
    uint8_t  l1_tok;       /* left-1 top-128 context token (0..128) */
    uint8_t  r1_tok;       /* right-1 top-128 context token (0..128) */
    uint8_t  shape;        /* 8-bit ASCII byte shape (0..255) */
    uint8_t  align_idx;    /* packed (in_q:2, dist_near:4, sent_rank:1, prev_ans:1) -> 0..255 */
    uint8_t  align2_idx;   /* packed (lr_inq:4, dist_best_bkt:3, qdens_hi:1) -> 0..255 */
    uint8_t  qhead_idx;    /* packed (pop_doc_bkt:3, pop_syn_bkt:2, mh_ov_bkt:1) -> 0..63 */
    uint8_t  crole_idx;    /* packed (in_q:2, subword_cont:1, next_subword:1, sent_rank:1, same_clause:1) -> 0..63 */
    uint8_t  v20_prof;     /* packed (v20_surp_bkt[p]:3, v20_surp_bkt[p+1]:3) -> 0..63 */
    uint8_t  sent_slot;    /* 0 = Rank-0 sentence, 1 = Rank-1 sentence */
    uint8_t  in_q;         /* 0=none, 1=exact, 2=stem, 3=popcnt */
    uint8_t  subword_cont; /* 1 if continuation subword without leading space */
    uint8_t  next_subword; /* 1 if next token is continuation subword */
    uint8_t  same_clause;  /* 1 if no internal punctuation separates p from best_q_anchor */
    uint8_t  anchor_side;  /* 0=no_anchor, 1=left_of_best, 2=at_best, 3=right_of_best */
    uint8_t  prev_ans;     /* 1 if token appeared in prior turn's answer */
} CandFeatV21;

static inline uint8_t bucket_signed_dist(int32_t d) {
    if (d <= -100) return 0;
    if (d <= -6)   return 1;
    if (d == -5 || d == -4) return 2;
    if (d == -3)   return 3;
    if (d == -2)   return 4;
    if (d == -1)   return 5;
    if (d == 0)    return 6;
    if (d == 1)    return 7;
    if (d == 2)    return 8;
    if (d == 3)    return 9;
    if (d == 4 || d == 5) return 10;
    if (d <= 9)    return 11;
    return 12;
}

static inline uint8_t bucket_dist3(int32_t d) {
    if (d <= -100) return 0;
    if (d <= -4)   return 1;
    if (d <= -1)   return 2;
    if (d == 0)    return 3;
    if (d <= 2)    return 4;
    if (d <= 5)    return 5;
    if (d <= 10)   return 6;
    return 7;
}

int32_t extract_cand_feats_v21(
    const uint16_t *ctx_ids, int32_t ctx_len,
    const int32_t *sent_off, int32_t s0, int32_t s1,
    const uint16_t *q_ids, int32_t q_len, uint16_t q_head_tok,
    const uint16_t *prev_ans_ids, int32_t prev_ans_len,
    const uint8_t *v20_surp_bkt, /* optional [ctx_len] values in 0..7 (NULL -> 4 neutral) */
    const uint8_t *tok_to_cls, const uint8_t *mh_bits,
    const uint8_t *idf_q8, const uint8_t *char_shape,
    const uint16_t *lower_id, const uint32_t *prefix4,
    const uint8_t *ctx_tok_map,
    const uint64_t *sig_syn, const uint64_t *sig_doc,
    CandFeatV21 *out_feats, int32_t *out_orig_pos
) {
    uint16_t q_low[48], q_raw[48];
    uint32_t q_pre[48];
    uint8_t  q_idf[48];
    int32_t  qn = 0;
    for (int32_t i = 0; i < q_len && qn < 48; i++) {
        uint16_t w = q_ids[i];
        if (idf_q8[w] < 35) continue;
        q_raw[qn] = w;
        q_low[qn] = lower_id[w];
        q_pre[qn] = prefix4[w];
        q_idf[qn] = idf_q8[w];
        qn++;
    }

    uint16_t pa_low[16];
    int32_t pan = 0;
    for (int32_t i = 0; i < prev_ans_len && pan < 16; i++) {
        uint16_t w = prev_ans_ids[i];
        if (idf_q8[w] >= 60) pa_low[pan++] = lower_id[w];
    }

    uint64_t qhd0 = sig_doc[(uint32_t)q_head_tok * 2u];
    uint64_t qhd1 = sig_doc[(uint32_t)q_head_tok * 2u + 1u];
    uint64_t qhs0 = sig_syn[(uint32_t)q_head_tok * 2u];
    uint64_t qhs1 = sig_syn[(uint32_t)q_head_tok * 2u + 1u];
    const uint8_t *qh_mh = mh_bits + (size_t)q_head_tok * 8u;

    int32_t n_cand = 0;
    int32_t sents[2] = { s0, s1 };

    for (int32_t si = 0; si < 2; si++) {
        int32_t s = sents[si];
        if (s < 0) continue;
        int32_t a = sent_off[s];
        int32_t b = sent_off[s + 1];
        if (a < 0) a = 0;
        if (b > ctx_len) b = ctx_len;
        int32_t slen = b - a;
        if (slen <= 0) continue;
        if (n_cand + slen > MAX_CAND) slen = MAX_CAND - n_cand;
        if (slen <= 0) break;

        uint8_t pos_inq[MAX_CAND], pos_midf[MAX_CAND], clause_id[MAX_CAND];
        int32_t best_anchor = -1, best_anchor_idf = -1;
        uint8_t cur_cl = 0;

        for (int32_t k = 0; k < slen; k++) {
            uint16_t cw = ctx_ids[a + k];
            clause_id[k] = cur_cl;
            if ((char_shape[cw] & 16) != 0) cur_cl++; /* unsupervised punctuation clause break */

            uint16_t clw = lower_id[cw];
            uint32_t cpre = prefix4[cw];
            uint8_t  cidf = idf_q8[cw];
            uint8_t  inq = 0, midf = 0;

            for (int32_t qi = 0; qi < qn; qi++) {
                if (q_low[qi] == clw) {
                    inq = 1;
                    if (q_idf[qi] > midf) midf = q_idf[qi];
                    break;
                }
                if (inq == 0 && cpre != 0u && q_pre[qi] == cpre && cidf >= 85) {
                    inq = 2;
                    if (q_idf[qi] > midf) midf = q_idf[qi];
                }
            }
            if (inq == 0 && cidf >= 100) {
                uint64_t cd0 = sig_doc[(uint32_t)cw * 2u];
                uint64_t cd1 = sig_doc[(uint32_t)cw * 2u + 1u];
                for (int32_t qi = 0; qi < qn; qi++) {
                    if (q_idf[qi] >= 100) {
                        int32_t pc = popcnt128_and(cd0, cd1, sig_doc[(uint32_t)q_raw[qi] * 2u], sig_doc[(uint32_t)q_raw[qi] * 2u + 1u]);
                        if (pc >= 24) { inq = 3; midf = (uint8_t)(q_idf[qi] >> 1); break; }
                    }
                }
            }
            pos_inq[k] = inq;
            pos_midf[k] = midf;
            if ((inq == 1 || inq == 2) && (int32_t)midf > best_anchor_idf) {
                best_anchor_idf = (int32_t)midf;
                best_anchor = k;
            }
        }

        for (int32_t k = 0; k < slen; k++) {
            int32_t gp = a + k;
            uint16_t cw = ctx_ids[gp];
            CandFeatV21 *cf = &out_feats[n_cand];
            out_orig_pos[n_cand] = gp;

            cf->tok = cw;
            cf->cls = tok_to_cls[cw];
            cf->l1_cls = (k > 0) ? tok_to_cls[ctx_ids[gp - 1]] : 0u;
            cf->r1_cls = (k + 1 < slen) ? tok_to_cls[ctx_ids[gp + 1]] : 0u;
            cf->l1_tok = (k > 0) ? ctx_tok_map[ctx_ids[gp - 1]] : 128u;
            cf->r1_tok = (k + 1 < slen) ? ctx_tok_map[ctx_ids[gp + 1]] : 128u;
            cf->shape = char_shape[cw];
            cf->sent_slot = (uint8_t)si;
            cf->in_q = pos_inq[k];
            cf->subword_cont = (cf->shape >> 5) & 1u;
            cf->next_subword = (k + 1 < slen) ? ((char_shape[ctx_ids[gp + 1]] >> 5) & 1u) : 0u;
            cf->same_clause  = (best_anchor >= 0 && clause_id[k] == clause_id[best_anchor]) ? 1u : 0u;
            if (best_anchor < 0) cf->anchor_side = 0u;
            else if (k < best_anchor) cf->anchor_side = 1u;
            else if (k == best_anchor) cf->anchor_side = 2u;
            else cf->anchor_side = 3u;

            uint8_t vs_cur = (v20_surp_bkt != NULL) ? (v20_surp_bkt[gp] & 7u) : 4u;
            uint8_t vs_nxt = (v20_surp_bkt != NULL && gp + 1 < ctx_len) ? (v20_surp_bkt[gp + 1] & 7u) : 4u;
            cf->v20_prof = (uint8_t)((vs_cur << 3) | vs_nxt);

            int32_t d_near = -1000, abs_near = 1000, qdens = 0;
            for (int32_t j = 0; j < slen; j++) {
                if ((pos_inq[j] == 1 || pos_inq[j] == 2) && pos_midf[j] >= 70) {
                    int32_t diff = k - j;
                    int32_t ad = (diff >= 0) ? diff : -diff;
                    if (ad < abs_near) { abs_near = ad; d_near = diff; }
                    if (ad >= 1 && ad <= 5) qdens += (int32_t)pos_midf[j];
                }
            }
            int32_t d_best = (best_anchor >= 0) ? (k - best_anchor) : -1000;

            uint8_t in_pa = 0;
            if (pan > 0) {
                uint16_t clw = lower_id[cw];
                for (int32_t pi = 0; pi < pan; pi++) {
                    if (pa_low[pi] == clw) { in_pa = 1; break; }
                }
            }
            cf->prev_ans = in_pa;

            uint8_t dn_bkt = bucket_signed_dist(d_near);
            if (dn_bkt > 15) dn_bkt = 15;
            cf->align_idx = (uint8_t)(((cf->in_q & 3u) << 6) | ((dn_bkt & 15u) << 2) | ((uint8_t)si << 1) | in_pa);

            uint8_t lr_mask = 0;
            if (k >= 2 && (pos_inq[k - 2] == 1 || pos_inq[k - 2] == 2)) lr_mask |= 1u;
            if (k >= 1 && (pos_inq[k - 1] == 1 || pos_inq[k - 1] == 2)) lr_mask |= 2u;
            if (k + 1 < slen && (pos_inq[k + 1] == 1 || pos_inq[k + 1] == 2)) lr_mask |= 4u;
            if (k + 2 < slen && (pos_inq[k + 2] == 1 || pos_inq[k + 2] == 2)) lr_mask |= 8u;
            uint8_t db_bkt = bucket_dist3(d_best);
            uint8_t qd_hi = (qdens >= 240) ? 1u : 0u;
            cf->align2_idx = (uint8_t)((lr_mask << 4) | (db_bkt << 1) | qd_hi);

            int32_t pc_doc = popcnt128_and(qhd0, qhd1, sig_doc[(uint32_t)cw * 2u], sig_doc[(uint32_t)cw * 2u + 1u]);
            int32_t pc_syn = popcnt128_and(qhs0, qhs1, sig_syn[(uint32_t)cw * 2u], sig_syn[(uint32_t)cw * 2u + 1u]);
            const uint8_t *cmh = mh_bits + (size_t)cw * 8u;
            int32_t mhov = 0;
            for (int32_t m = 0; m < 8; m++) {
                uint8_t b1 = qh_mh[m];
                for (int32_t m2 = 0; m2 < 8; m2++) if (b1 == cmh[m2]) { mhov++; break; }
            }
            uint8_t pd_b = (uint8_t)clamp_i32(pc_doc >> 3, 0, 7);
            uint8_t ps_b = (uint8_t)clamp_i32(pc_syn >> 4, 0, 3);
            uint8_t mh_b = (mhov >= 2) ? 1u : 0u;
            cf->qhead_idx = (uint8_t)((pd_b << 3) | (ps_b << 1) | mh_b);

            cf->crole_idx = (uint8_t)(((cf->in_q & 3u) << 4) | (cf->subword_cont << 3) | (cf->next_subword << 2) | ((uint8_t)si << 1) | cf->same_clause);

            n_cand++;
        }
    }
    return n_cand;
}

static inline void pack_p4b_keys(uint8_t q0, uint8_t q01, const CandFeatV21 *cf, uint64_t out_k[4]) {
    out_k[0] = (1ULL << 56) | ((uint64_t)q0 << 24)  | ((uint64_t)cf->shape << 16)  | ((uint64_t)cf->l1_tok << 8)    | (uint64_t)cf->align_idx;
    out_k[1] = (2ULL << 56) | ((uint64_t)q01 << 24) | ((uint64_t)cf->shape << 16)  | ((uint64_t)cf->align_idx << 8) | (uint64_t)cf->qhead_idx;
    out_k[2] = (3ULL << 56) | ((uint64_t)q0 << 24)  | ((uint64_t)cf->l1_cls << 16) | ((uint64_t)cf->r1_cls << 8)    | (uint64_t)cf->crole_idx;
    out_k[3] = (4ULL << 56) | ((uint64_t)q0 << 24)  | ((uint64_t)cf->cls << 16)    | ((uint64_t)cf->align2_idx << 8)| (uint64_t)cf->r1_tok;
}

/* ======================================================================================
 * 3. SPAN-LEVEL FEATURE PACKER FOR PASS-4C JOINT SPAN BOLTZMANN RERANKER
 * ====================================================================================== */

typedef struct {
    int32_t s, e;
    int32_t base_sc;
    uint8_t f1;    /* 0..255 */
    uint8_t f2;    /* 0..255 */
    uint8_t fv20;  /* 0..63 */
} SpanCandV21;

static inline void extract_span_feats(
    const CandFeatV21 *feats, int32_t nc, int32_t s, int32_t e,
    uint8_t *out_f1, uint8_t *out_f2, uint8_t *out_fv20
) {
    int32_t len = e - s + 1;
    int32_t n_inq = 0, n_punct = 0, n_upper = 0, n_dig = 0, n_pa = 0;
    int32_t int_surp_sum = 0, int_cnt = 0;

    for (int32_t k = s; k <= e; k++) {
        if (feats[k].in_q == 1 || feats[k].in_q == 2) n_inq++;
        if (feats[k].shape & 16) n_punct++;
        if (feats[k].shape & 2)  n_upper++;
        if (feats[k].shape & 4)  n_dig++;
        if (feats[k].prev_ans)   n_pa++;
        if (k > s) {
            int_surp_sum += (int32_t)((feats[k].v20_prof >> 3) & 7u);
            int_cnt++;
        }
    }

    uint8_t inq_b = (n_inq == 0) ? 0u : ((n_inq == len) ? 3u : ((n_inq * 2 >= len) ? 2u : 1u));
    uint8_t pnc_b = (n_punct == 0) ? 0u : ((n_punct == 1 && len >= 3) ? 1u : ((n_punct == len) ? 3u : 2u));
    uint8_t shp_b = (n_dig > 0) ? 3u : ((n_upper == len) ? 2u : ((feats[s].shape & 2) ? 1u : 0u));
    uint8_t adj_l = (s > 0 && feats[s - 1].sent_slot == feats[s].sent_slot && (feats[s - 1].in_q == 1 || feats[s - 1].in_q == 2)) ? 1u : 0u;
    uint8_t adj_r = (e + 1 < nc && feats[e + 1].sent_slot == feats[e].sent_slot && (feats[e + 1].in_q == 1 || feats[e + 1].in_q == 2)) ? 1u : 0u;
    uint8_t adj_b = (uint8_t)((adj_l << 1) | adj_r);
    *out_f1 = (uint8_t)((inq_b << 6) | (pnc_b << 4) | (shp_b << 2) | adj_b);

    uint8_t len_b = (len == 1) ? 0u : ((len == 2) ? 1u : ((len == 3) ? 2u : ((len <= 5) ? 3u : ((len <= 8) ? 4u : ((len <= 11) ? 5u : 6u)))));
    uint8_t s_r   = feats[s].sent_slot & 1u;
    uint8_t sc_b  = feats[s].same_clause & 1u;
    uint8_t as_b  = feats[s].anchor_side & 3u;
    uint8_t pa_b  = (n_pa == len) ? 1u : 0u;
    *out_f2 = (uint8_t)((len_b << 5) | (s_r << 4) | (sc_b << 3) | (as_b << 1) | pa_b);

    /* Frozen v20 span boundary/interior profile (0..63):
       start token surprise (0..3) | avg interior continuation surprise (0..3) | post-end break surprise (0..3) */
    uint8_t st_v  = ((feats[s].v20_prof >> 3) & 7u) >> 1; /* 0..3 */
    uint8_t in_v  = (int_cnt > 0) ? (uint8_t)clamp_i32((int_surp_sum / int_cnt) >> 1, 0, 3) : 1u;
    uint8_t en_v  = (feats[e].v20_prof & 7u) >> 1;        /* 0..3 */
    *out_fv20 = (uint8_t)((st_v << 4) | (in_v << 2) | en_v);
}

/* ======================================================================================
 * 4. PASS-4A / PASS-4B / PASS-4C PURE-INTEGER BOLTZMANN SCORING & TRAINING
 * ====================================================================================== */

typedef struct {
    int16_t *W_q0_cls;    /* [64, 256]  */
    int16_t *W_q0_mh;     /* [64, 256]  */
    int16_t *W_q0_l1;     /* [64, 256]  */
    int16_t *W_q0_r1;     /* [64, 256]  */
    int16_t *W_q0_shape;  /* [64, 256]  */
    int16_t *W_q01_cls;   /* [128, 256] */
    int16_t *W_q01_shape; /* [128, 256] */
    int16_t *W_q0_align;  /* [64, 256]  */
    int16_t *W_q0_align2; /* [64, 256]  */
    int16_t *W_q0_l1tok;  /* [64, 129]  */
    int16_t *W_q0_r1tok;  /* [64, 129]  */
    int16_t *W_q0_qhead;  /* [64, 64]   */
    int16_t *W_cand_role; /* [256, 64]  */
    int16_t *W_q0_v20;    /* [64, 64]   <- Learned Frozen v20 Surprise Profile! */
    int16_t *W_p4b;
} HeadW16;

typedef struct {
    const int8_t *W_q0_cls;
    const int8_t *W_q0_mh;
    const int8_t *W_q0_l1;
    const int8_t *W_q0_r1;
    const int8_t *W_q0_shape;
    const int8_t *W_q01_cls;
    const int8_t *W_q01_shape;
    const int8_t *W_q0_align;
    const int8_t *W_q0_align2;
    const int8_t *W_q0_l1tok;
    const int8_t *W_q0_r1tok;
    const int8_t *W_q0_qhead;
    const int8_t *W_cand_role;
    const int8_t *W_q0_v20;
    const int8_t *W_p4b;
} HeadW8;

static inline int32_t score_cand_i16(
    const HeadW16 *w, uint8_t q0, uint8_t q01, const CandFeatV21 *cf, const uint8_t *mh_bits, int32_t use_v20
) {
    int32_t s = 0;
    s += w->W_q0_cls[(int32_t)q0 * N_CLS + cf->cls];
    int32_t smh = 0;
    const uint8_t *mhb = mh_bits + (size_t)cf->tok * 8u;
    const int16_t *row_mh = w->W_q0_mh + (int32_t)q0 * N_MH;
    for (int32_t m = 0; m < 8; m++) smh += row_mh[mhb[m]];
    s += (smh >> 2);
    s += w->W_q0_l1[(int32_t)q0 * N_CLS + cf->l1_cls];
    s += w->W_q0_r1[(int32_t)q0 * N_CLS + cf->r1_cls];
    s += w->W_q0_shape[(int32_t)q0 * N_SHAPE + cf->shape];
    s += w->W_q01_cls[(int32_t)q01 * N_CLS + cf->cls];
    s += w->W_q01_shape[(int32_t)q01 * N_SHAPE + cf->shape];
    s += w->W_q0_align[(int32_t)q0 * N_ALIGN + cf->align_idx];
    s += w->W_q0_align2[(int32_t)q0 * N_ALIGN + cf->align2_idx];
    s += w->W_q0_l1tok[(int32_t)q0 * N_CTX_TOK + cf->l1_tok];
    s += w->W_q0_r1tok[(int32_t)q0 * N_CTX_TOK + cf->r1_tok];
    s += w->W_q0_qhead[(int32_t)q0 * N_QHEAD + cf->qhead_idx];
    s += w->W_cand_role[(int32_t)cf->cls * N_CROLE + cf->crole_idx];
    if (use_v20) s += w->W_q0_v20[(int32_t)q0 * N_V20_PROF + cf->v20_prof];
    return s;
}

static inline int32_t score_cand_i8(
    const HeadW8 *w, uint8_t q0, uint8_t q01, const CandFeatV21 *cf, const uint8_t *mh_bits,
    const uint64_t *p4b_ht_keys, const uint32_t *p4b_ht_vals, uint64_t p4b_ht_mask,
    int32_t use_p4b, int32_t use_v20
) {
    int32_t s = 0;
    s += ((int32_t)w->W_q0_cls[(int32_t)q0 * N_CLS + cf->cls]) << 2;
    int32_t smh = 0;
    const uint8_t *mhb = mh_bits + (size_t)cf->tok * 8u;
    const int8_t *row_mh = w->W_q0_mh + (int32_t)q0 * N_MH;
    for (int32_t m = 0; m < 8; m++) smh += (int32_t)row_mh[mhb[m]];
    s += smh;
    s += ((int32_t)w->W_q0_l1[(int32_t)q0 * N_CLS + cf->l1_cls]) << 2;
    s += ((int32_t)w->W_q0_r1[(int32_t)q0 * N_CLS + cf->r1_cls]) << 2;
    s += ((int32_t)w->W_q0_shape[(int32_t)q0 * N_SHAPE + cf->shape]) << 2;
    s += ((int32_t)w->W_q01_cls[(int32_t)q01 * N_CLS + cf->cls]) << 2;
    s += ((int32_t)w->W_q01_shape[(int32_t)q01 * N_SHAPE + cf->shape]) << 2;
    s += ((int32_t)w->W_q0_align[(int32_t)q0 * N_ALIGN + cf->align_idx]) << 2;
    s += ((int32_t)w->W_q0_align2[(int32_t)q0 * N_ALIGN + cf->align2_idx]) << 2;
    s += ((int32_t)w->W_q0_l1tok[(int32_t)q0 * N_CTX_TOK + cf->l1_tok]) << 2;
    s += ((int32_t)w->W_q0_r1tok[(int32_t)q0 * N_CTX_TOK + cf->r1_tok]) << 2;
    s += ((int32_t)w->W_q0_qhead[(int32_t)q0 * N_QHEAD + cf->qhead_idx]) << 2;
    s += ((int32_t)w->W_cand_role[(int32_t)cf->cls * N_CROLE + cf->crole_idx]) << 2;
    if (use_v20) s += ((int32_t)w->W_q0_v20[(int32_t)q0 * N_V20_PROF + cf->v20_prof]) << 2;

    if (use_p4b && w->W_p4b != NULL && p4b_ht_mask != 0ULL) {
        uint64_t ks[4];
        pack_p4b_keys(q0, q01, cf, ks);
        for (int32_t j = 0; j < 4; j++) {
            int32_t idx = split_ht_lookup(p4b_ht_keys, p4b_ht_vals, p4b_ht_mask, ks[j]);
            if (idx >= 0) s += ((int32_t)w->W_p4b[idx]) << 1;
        }
    }
    return s;
}

static inline void update_cand_p4a(
    HeadW16 *w, uint8_t q0, uint8_t q01, const CandFeatV21 *cf, const uint8_t *mh_bits,
    int32_t delta, int32_t w_clamp, int32_t use_v20
) {
    int32_t i;
    i = (int32_t)q0 * N_CLS + cf->cls;              w->W_q0_cls[i]    = clamp_i16(w->W_q0_cls[i] + delta, -w_clamp, w_clamp);
    int32_t dmh = (delta >= 0) ? ((delta + 1) >> 1) : -(((-delta) + 1) >> 1);
    const uint8_t *mhb = mh_bits + (size_t)cf->tok * 8u;
    int16_t *row_mh = w->W_q0_mh + (int32_t)q0 * N_MH;
    for (int32_t m = 0; m < 8; m++) row_mh[mhb[m]] = clamp_i16(row_mh[mhb[m]] + dmh, -w_clamp, w_clamp);
    i = (int32_t)q0 * N_CLS + cf->l1_cls;           w->W_q0_l1[i]     = clamp_i16(w->W_q0_l1[i] + delta, -w_clamp, w_clamp);
    i = (int32_t)q0 * N_CLS + cf->r1_cls;           w->W_q0_r1[i]     = clamp_i16(w->W_q0_r1[i] + delta, -w_clamp, w_clamp);
    i = (int32_t)q0 * N_SHAPE + cf->shape;          w->W_q0_shape[i]  = clamp_i16(w->W_q0_shape[i] + delta, -w_clamp, w_clamp);
    i = (int32_t)q01 * N_CLS + cf->cls;             w->W_q01_cls[i]   = clamp_i16(w->W_q01_cls[i] + delta, -w_clamp, w_clamp);
    i = (int32_t)q01 * N_SHAPE + cf->shape;         w->W_q01_shape[i] = clamp_i16(w->W_q01_shape[i] + delta, -w_clamp, w_clamp);
    i = (int32_t)q0 * N_ALIGN + cf->align_idx;      w->W_q0_align[i]  = clamp_i16(w->W_q0_align[i] + delta, -w_clamp, w_clamp);
    i = (int32_t)q0 * N_ALIGN + cf->align2_idx;     w->W_q0_align2[i] = clamp_i16(w->W_q0_align2[i] + delta, -w_clamp, w_clamp);
    i = (int32_t)q0 * N_CTX_TOK + cf->l1_tok;       w->W_q0_l1tok[i]  = clamp_i16(w->W_q0_l1tok[i] + delta, -w_clamp, w_clamp);
    i = (int32_t)q0 * N_CTX_TOK + cf->r1_tok;       w->W_q0_r1tok[i]  = clamp_i16(w->W_q0_r1tok[i] + delta, -w_clamp, w_clamp);
    i = (int32_t)q0 * N_QHEAD + cf->qhead_idx;      w->W_q0_qhead[i]  = clamp_i16(w->W_q0_qhead[i] + delta, -w_clamp, w_clamp);
    i = (int32_t)cf->cls * N_CROLE + cf->crole_idx; w->W_cand_role[i] = clamp_i16(w->W_cand_role[i] + delta, -w_clamp, w_clamp);
    if (use_v20) {
        i = (int32_t)q0 * N_V20_PROF + cf->v20_prof; w->W_q0_v20[i]   = clamp_i16(w->W_q0_v20[i] + delta, -w_clamp, w_clamp);
    }
}

static inline void update_cand_p4b(
    int16_t *W_p4b, uint8_t q0, uint8_t q01, const CandFeatV21 *cf,
    const uint64_t *p4b_ht_keys, const uint32_t *p4b_ht_vals, uint64_t p4b_ht_mask,
    int32_t delta, int32_t w_clamp
) {
    uint64_t ks[4];
    pack_p4b_keys(q0, q01, cf, ks);
    for (int32_t j = 0; j < 4; j++) {
        int32_t idx = split_ht_lookup(p4b_ht_keys, p4b_ht_vals, p4b_ht_mask, ks[j]);
        if (idx >= 0) W_p4b[idx] = clamp_i16(W_p4b[idx] + delta, -w_clamp, w_clamp);
    }
}

/*
 * Pass-4A Epoch:
 *   - Span Start & End Boltzmann training (all extractive turns)
 *   - Decoupled Mode/Polar training STRICTLY on CoQA turns (`ex_is_coqa[ei] == 1`)!
 *     Stage 1: Binary Polar vs Extractive (`W_mode_q0[64,2]`, `W_mode_q01[128,2]`, `W_mode_ctx[32,2]`, `bias_pol[2]`)
 *     Stage 2: Conditional Yes vs No (`W_yn_q0[64,2]`, `W_yn_match[64,2]`, `W_polar_tok[V,2]`, `W_polar_cls[256,2]`, `bias_yn[2]`)
 *       using `(q_match_bkt:3, q_miss_bkt:3)` -> `0..63` + learned evidence polarity tokens!
 */
void train_epoch_v21_pass4a(
    int32_t n_ex, const uint32_t *perm,
    const uint8_t *ex_q0, const uint8_t *ex_q01, const uint8_t *ex_mode_tgt, const uint8_t *ex_mode_ctx,
    const uint8_t *ex_is_coqa, const uint8_t *ex_yn_ctx, /* (q_match:3 << 3) | q_miss:3 */
    const int32_t *ex_cand_off, const CandFeatV21 *all_feats,
    const int16_t *ex_gold_s, const int16_t *ex_gold_e,
    const uint8_t *mh_bits,
    const int32_t *exp_lut, int32_t lut_len,
    /* Start head (14 tables) */
    int16_t *ws_q0_cls, int16_t *ws_q0_mh, int16_t *ws_q0_l1, int16_t *ws_q0_r1, int16_t *ws_q0_shape,
    int16_t *ws_q01_cls, int16_t *ws_q01_shape, int16_t *ws_q0_align, int16_t *ws_q0_align2,
    int16_t *ws_q0_l1tok, int16_t *ws_q0_r1tok, int16_t *ws_q0_qhead, int16_t *ws_cand_role, int16_t *ws_q0_v20,
    /* End head (14 tables) */
    int16_t *we_q0_cls, int16_t *we_q0_mh, int16_t *we_q0_l1, int16_t *we_q0_r1, int16_t *we_q0_shape,
    int16_t *we_q01_cls, int16_t *we_q01_shape, int16_t *we_q0_align, int16_t *we_q0_align2,
    int16_t *we_q0_l1tok, int16_t *we_q0_r1tok, int16_t *we_q0_qhead, int16_t *we_cand_role, int16_t *we_q0_v20,
    int16_t *W_len,
    /* Decoupled Polarity Head */
    int16_t *W_pol_q0, int16_t *W_pol_q01, int16_t *W_pol_ctx, int32_t *bias_pol, /* [*, 2]: 0=Ext, 1=Polar */
    int16_t *W_yn_q0, int16_t *W_yn_ctx, int16_t *W_polar_tok, int16_t *W_polar_cls, int32_t *bias_yn, /* [*, 2]: 0=Yes, 1=No */
    int32_t step_span, int32_t step_mode, int32_t w_clamp, int32_t use_v20, uint64_t seed
) {
    HeadW16 ws = { ws_q0_cls, ws_q0_mh, ws_q0_l1, ws_q0_r1, ws_q0_shape, ws_q01_cls, ws_q01_shape,
                   ws_q0_align, ws_q0_align2, ws_q0_l1tok, ws_q0_r1tok, ws_q0_qhead, ws_cand_role, ws_q0_v20, NULL };
    HeadW16 we = { we_q0_cls, we_q0_mh, we_q0_l1, we_q0_r1, we_q0_shape, we_q01_cls, we_q01_shape,
                   we_q0_align, we_q0_align2, we_q0_l1tok, we_q0_r1tok, we_q0_qhead, we_cand_role, we_q0_v20, NULL };

    uint64_t rng = seed ? seed : 21001ULL;
    int32_t  scores[MAX_CAND];
    uint32_t probs[MAX_CAND];

    for (int32_t pi = 0; pi < n_ex; pi++) {
        int32_t ei = (int32_t)perm[pi];
        uint8_t q0  = ex_q0[ei];
        uint8_t q01 = ex_q01[ei];
        uint8_t ym  = ex_mode_tgt[ei];
        uint8_t mc  = ex_mode_ctx[ei];
        uint8_t ync = ex_yn_ctx[ei];
        int32_t c0  = ex_cand_off[ei], c1 = ex_cand_off[ei + 1], nc = c1 - c0;
        if (nc <= 0) continue;
        if (nc > MAX_CAND) nc = MAX_CAND;
        const CandFeatV21 *feats = all_feats + c0;

        /* --- 1. Decoupled Mode & Polarity (trained strictly on CoQA multi-turn distribution!) --- */
        if (ex_is_coqa[ei]) {
            int32_t y_pol = (ym != 0) ? 1 : 0;
            int32_t ps2[2];
            for (int32_t m = 0; m < 2; m++) {
                ps2[m] = bias_pol[m]
                       + W_pol_q0[(int32_t)q0 * 2 + m]
                       + W_pol_q01[(int32_t)q01 * 2 + m]
                       + W_pol_ctx[(int32_t)mc * 2 + m];
            }
            uint32_t pp2[2];
            boltzmann_probs_q16(ps2, 2, exp_lut, lut_len, pp2);
            for (int32_t m = 0; m < 2; m++) {
                int32_t d = 0;
                if (m == y_pol) {
                    if ((uint32_t)(xorshift64star(&rng) & 65535ULL) < (65536u - pp2[m])) d = step_mode;
                } else {
                    if ((uint32_t)(xorshift64star(&rng) & 65535ULL) < pp2[m]) d = -step_mode;
                }
                if (d == 0) continue;
                bias_pol[m] = clamp_i32(bias_pol[m] + d, -512, 512);
                int32_t i0 = (int32_t)q0 * 2 + m;  W_pol_q0[i0]  = clamp_i16(W_pol_q0[i0] + d, -w_clamp, w_clamp);
                int32_t i1 = (int32_t)q01 * 2 + m; W_pol_q01[i1] = clamp_i16(W_pol_q01[i1] + d, -w_clamp, w_clamp);
                int32_t i2 = (int32_t)mc * 2 + m;  W_pol_ctx[i2] = clamp_i16(W_pol_ctx[i2] + d, -w_clamp, w_clamp);
            }

            /* Conditional Yes (0) vs No (1) trained strictly on genuine polar turns! */
            if (ym == 1 || ym == 2) {
                int32_t y_yn = (ym == 2) ? 1 : 0;
                int32_t ys2[2];
                for (int32_t m = 0; m < 2; m++) {
                    int32_t v = bias_yn[m]
                              + W_yn_q0[(int32_t)q0 * 2 + m]
                              + W_yn_ctx[(int32_t)ync * 2 + m];
                    int32_t pt = 0, pc = 0, sn0 = 0;
                    for (int32_t k = 0; k < nc; k++) {
                        if (feats[k].sent_slot != 0) break;
                        pt += W_polar_tok[(int32_t)feats[k].tok * 2 + m];
                        pc += W_polar_cls[(int32_t)feats[k].cls * 2 + m];
                        sn0++;
                    }
                    if (sn0 > 0) v += (pt >> 2) + (pc >> 4);
                    ys2[m] = v;
                }
                uint32_t yp2[2];
                boltzmann_probs_q16(ys2, 2, exp_lut, lut_len, yp2);
                for (int32_t m = 0; m < 2; m++) {
                    int32_t d = 0;
                    if (m == y_yn) {
                        if ((uint32_t)(xorshift64star(&rng) & 65535ULL) < (65536u - yp2[m])) d = step_mode;
                    } else {
                        if ((uint32_t)(xorshift64star(&rng) & 65535ULL) < yp2[m]) d = -step_mode;
                    }
                    if (d == 0) continue;
                    bias_yn[m] = clamp_i32(bias_yn[m] + d, -512, 512);
                    int32_t i0 = (int32_t)q0 * 2 + m;  W_yn_q0[i0]  = clamp_i16(W_yn_q0[i0] + d, -w_clamp, w_clamp);
                    int32_t i1 = (int32_t)ync * 2 + m; W_yn_ctx[i1] = clamp_i16(W_yn_ctx[i1] + d, -w_clamp, w_clamp);
                    int32_t dp = (d > 0) ? ((d + 1) >> 1) : -(((-d) + 1) >> 1);
                    for (int32_t k = 0; k < nc; k++) {
                        if (feats[k].sent_slot != 0) break;
                        int32_t it = (int32_t)feats[k].tok * 2 + m;
                        int32_t ic = (int32_t)feats[k].cls * 2 + m;
                        W_polar_tok[it] = clamp_i16(W_polar_tok[it] + dp, -w_clamp, w_clamp);
                        W_polar_cls[ic] = clamp_i16(W_polar_cls[ic] + (dp > 0 ? 1 : -1), -w_clamp, w_clamp);
                    }
                }
            }
        }

        /* --- 2. Extractive Span-Start & Span-End Role-CAM --- */
        int32_t gs = (int32_t)ex_gold_s[ei], ge = (int32_t)ex_gold_e[ei];
        if (ym != 0 || gs < 0 || ge < gs || ge >= nc) continue;

        for (int32_t k = 0; k < nc; k++) scores[k] = score_cand_i16(&ws, q0, q01, &feats[k], mh_bits, use_v20);
        boltzmann_probs_q16(scores, nc, exp_lut, lut_len, probs);

        if ((uint32_t)(xorshift64star(&rng) & 65535ULL) < (65536u - probs[gs])) {
            update_cand_p4a(&ws, q0, q01, &feats[gs], mh_bits, step_span, w_clamp, use_v20);
        }
        for (int32_t k = 0; k < nc; k++) {
            if (k == gs) continue;
            if ((uint32_t)(xorshift64star(&rng) & 65535ULL) < probs[k]) {
                update_cand_p4a(&ws, q0, q01, &feats[k], mh_bits, -step_span, w_clamp, use_v20);
            }
        }

        int32_t e_hi = gs + MAX_SPAN_LEN;
        if (e_hi > nc) e_hi = nc;
        uint8_t sslot = feats[gs].sent_slot;
        while (e_hi > gs + 1 && feats[e_hi - 1].sent_slot != sslot) e_hi--;
        int32_t ne = e_hi - gs, ge_rel = ge - gs;
        if (ne > 1 && ge_rel >= 0 && ge_rel < ne) {
            for (int32_t j = 0; j < ne; j++) {
                scores[j] = score_cand_i16(&we, q0, q01, &feats[gs + j], mh_bits, use_v20)
                          + W_len[(int32_t)q0 * MAX_SPAN_LEN + j];
            }
            boltzmann_probs_q16(scores, ne, exp_lut, lut_len, probs);
            if ((uint32_t)(xorshift64star(&rng) & 65535ULL) < (65536u - probs[ge_rel])) {
                update_cand_p4a(&we, q0, q01, &feats[ge], mh_bits, step_span, w_clamp, use_v20);
                int32_t li = (int32_t)q0 * MAX_SPAN_LEN + ge_rel;
                W_len[li] = clamp_i16(W_len[li] + step_span, -w_clamp, w_clamp);
            }
            for (int32_t j = 0; j < ne; j++) {
                if (j == ge_rel) continue;
                if ((uint32_t)(xorshift64star(&rng) & 65535ULL) < probs[j]) {
                    update_cand_p4a(&we, q0, q01, &feats[gs + j], mh_bits, -step_span, w_clamp, use_v20);
                    int32_t li = (int32_t)q0 * MAX_SPAN_LEN + j;
                    W_len[li] = clamp_i16(W_len[li] - step_span, -w_clamp, w_clamp);
                }
            }
        }
    }
}

/* Pass-4B Surprise Audit on Frozen Pass-4A int8 */
void audit_pass4a_surprise_v21(
    int32_t n_ex,
    const uint8_t *ex_q0, const uint8_t *ex_q01, const uint8_t *ex_mode_tgt,
    const int32_t *ex_cand_off, const CandFeatV21 *all_feats,
    const int16_t *ex_gold_s, const int16_t *ex_gold_e,
    const uint8_t *mh_bits,
    const int32_t *exp_lut, int32_t lut_len, const int32_t *log2_q16_lut,
    const int8_t *ws_q0_cls, const int8_t *ws_q0_mh, const int8_t *ws_q0_l1, const int8_t *ws_q0_r1, const int8_t *ws_q0_shape,
    const int8_t *ws_q01_cls, const int8_t *ws_q01_shape, const int8_t *ws_q0_align, const int8_t *ws_q0_align2,
    const int8_t *ws_q0_l1tok, const int8_t *ws_q0_r1tok, const int8_t *ws_q0_qhead, const int8_t *ws_cand_role, const int8_t *ws_q0_v20,
    const int8_t *we_q0_cls, const int8_t *we_q0_mh, const int8_t *we_q0_l1, const int8_t *we_q0_r1, const int8_t *we_q0_shape,
    const int8_t *we_q01_cls, const int8_t *we_q01_shape, const int8_t *we_q0_align, const int8_t *we_q0_align2,
    const int8_t *we_q0_l1tok, const int8_t *we_q0_r1tok, const int8_t *we_q0_qhead, const int8_t *we_cand_role, const int8_t *we_q0_v20,
    const int8_t *W_len_i8, int32_t use_v20,
    int32_t *out_s_surp, int16_t *out_s_wrong, int32_t *out_e_surp, int16_t *out_e_wrong
) {
    HeadW8 ws = { ws_q0_cls, ws_q0_mh, ws_q0_l1, ws_q0_r1, ws_q0_shape, ws_q01_cls, ws_q01_shape,
                  ws_q0_align, ws_q0_align2, ws_q0_l1tok, ws_q0_r1tok, ws_q0_qhead, ws_cand_role, ws_q0_v20, NULL };
    HeadW8 we = { we_q0_cls, we_q0_mh, we_q0_l1, we_q0_r1, we_q0_shape, we_q01_cls, we_q01_shape,
                  we_q0_align, we_q0_align2, we_q0_l1tok, we_q0_r1tok, we_q0_qhead, we_cand_role, we_q0_v20, NULL };
    int32_t  scores[MAX_CAND];
    uint32_t probs[MAX_CAND];

    for (int32_t ei = 0; ei < n_ex; ei++) {
        out_s_surp[ei] = 0; out_s_wrong[ei] = -1;
        out_e_surp[ei] = 0; out_e_wrong[ei] = -1;
        if (ex_mode_tgt[ei] != 0) continue;
        int32_t c0 = ex_cand_off[ei], c1 = ex_cand_off[ei + 1], nc = c1 - c0;
        if (nc > MAX_CAND) nc = MAX_CAND;
        int32_t gs = (int32_t)ex_gold_s[ei], ge = (int32_t)ex_gold_e[ei];
        if (nc <= 1 || gs < 0 || ge < gs || ge >= nc) continue;
        const CandFeatV21 *feats = all_feats + c0;
        uint8_t q0 = ex_q0[ei], q01 = ex_q01[ei];

        int32_t best_k = 0, best_sc = -1000000;
        for (int32_t k = 0; k < nc; k++) {
            scores[k] = score_cand_i8(&ws, q0, q01, &feats[k], mh_bits, NULL, NULL, 0ULL, 0, use_v20);
            if (scores[k] > best_sc) { best_sc = scores[k]; best_k = k; }
        }
        boltzmann_probs_q16(scores, nc, exp_lut, lut_len, probs);
        uint32_t ps = probs[gs]; if (ps > 65536u) ps = 65536u;
        out_s_surp[ei] = log2_q16_lut[ps];
        out_s_wrong[ei] = (best_k != gs) ? (int16_t)best_k : -1;

        int32_t e_hi = gs + MAX_SPAN_LEN;
        if (e_hi > nc) e_hi = nc;
        uint8_t sslot = feats[gs].sent_slot;
        while (e_hi > gs + 1 && feats[e_hi - 1].sent_slot != sslot) e_hi--;
        int32_t ne = e_hi - gs, ge_rel = ge - gs;
        if (ne > 1 && ge_rel >= 0 && ge_rel < ne) {
            int32_t be_k = 0, be_sc = -1000000;
            for (int32_t j = 0; j < ne; j++) {
                scores[j] = score_cand_i8(&we, q0, q01, &feats[gs + j], mh_bits, NULL, NULL, 0ULL, 0, use_v20)
                          + (((int32_t)W_len_i8[(int32_t)q0 * MAX_SPAN_LEN + j]) << 2);
                if (scores[j] > be_sc) { be_sc = scores[j]; be_k = j; }
            }
            boltzmann_probs_q16(scores, ne, exp_lut, lut_len, probs);
            uint32_t pe = probs[ge_rel]; if (pe > 65536u) pe = 65536u;
            out_e_surp[ei] = log2_q16_lut[pe];
            out_e_wrong[ei] = (be_k != ge_rel) ? (int16_t)(gs + be_k) : -1;
        }
    }
}

/* Pass-4B Residual Error-Driven Conjunction Training on Frozen Pass-4A int8 */
void train_epoch_v21_pass4b(
    int32_t n_ex, const uint32_t *perm,
    const uint8_t *ex_q0, const uint8_t *ex_q01, const uint8_t *ex_mode_tgt,
    const int32_t *ex_cand_off, const CandFeatV21 *all_feats,
    const int16_t *ex_gold_s, const int16_t *ex_gold_e,
    const uint8_t *mh_bits,
    const int32_t *exp_lut, int32_t lut_len,
    const int8_t *ws_q0_cls, const int8_t *ws_q0_mh, const int8_t *ws_q0_l1, const int8_t *ws_q0_r1, const int8_t *ws_q0_shape,
    const int8_t *ws_q01_cls, const int8_t *ws_q01_shape, const int8_t *ws_q0_align, const int8_t *ws_q0_align2,
    const int8_t *ws_q0_l1tok, const int8_t *ws_q0_r1tok, const int8_t *ws_q0_qhead, const int8_t *ws_cand_role, const int8_t *ws_q0_v20,
    const int8_t *we_q0_cls, const int8_t *we_q0_mh, const int8_t *we_q0_l1, const int8_t *we_q0_r1, const int8_t *we_q0_shape,
    const int8_t *we_q01_cls, const int8_t *we_q01_shape, const int8_t *we_q0_align, const int8_t *we_q0_align2,
    const int8_t *we_q0_l1tok, const int8_t *we_q0_r1tok, const int8_t *we_q0_qhead, const int8_t *we_cand_role, const int8_t *we_q0_v20,
    const int8_t *W_len_i8,
    const uint64_t *p4b_s_keys, const uint32_t *p4b_s_vals, uint64_t p4b_s_mask, int16_t *W_p4b_s,
    const uint64_t *p4b_e_keys, const uint32_t *p4b_e_vals, uint64_t p4b_e_mask, int16_t *W_p4b_e,
    int32_t step_p4b, int32_t w_clamp, int32_t use_v20, uint64_t seed
) {
    HeadW8 ws = { ws_q0_cls, ws_q0_mh, ws_q0_l1, ws_q0_r1, ws_q0_shape, ws_q01_cls, ws_q01_shape,
                  ws_q0_align, ws_q0_align2, ws_q0_l1tok, ws_q0_r1tok, ws_q0_qhead, ws_cand_role, ws_q0_v20, NULL };
    HeadW8 we = { we_q0_cls, we_q0_mh, we_q0_l1, we_q0_r1, we_q0_shape, we_q01_cls, we_q01_shape,
                  we_q0_align, we_q0_align2, we_q0_l1tok, we_q0_r1tok, we_q0_qhead, we_cand_role, we_q0_v20, NULL };
    uint64_t rng = seed ? seed : 21444ULL;
    int32_t  scores[MAX_CAND];
    uint32_t probs[MAX_CAND];

    for (int32_t pi = 0; pi < n_ex; pi++) {
        int32_t ei = (int32_t)perm[pi];
        if (ex_mode_tgt[ei] != 0) continue;
        int32_t c0 = ex_cand_off[ei], c1 = ex_cand_off[ei + 1], nc = c1 - c0;
        if (nc > MAX_CAND) nc = MAX_CAND;
        int32_t gs = (int32_t)ex_gold_s[ei], ge = (int32_t)ex_gold_e[ei];
        if (nc <= 1 || gs < 0 || ge < gs || ge >= nc) continue;
        const CandFeatV21 *feats = all_feats + c0;
        uint8_t q0 = ex_q0[ei], q01 = ex_q01[ei];

        for (int32_t k = 0; k < nc; k++) {
            int32_t sc = score_cand_i8(&ws, q0, q01, &feats[k], mh_bits, NULL, NULL, 0ULL, 0, use_v20);
            uint64_t ks[4];
            pack_p4b_keys(q0, q01, &feats[k], ks);
            for (int32_t j = 0; j < 4; j++) {
                int32_t idx = split_ht_lookup(p4b_s_keys, p4b_s_vals, p4b_s_mask, ks[j]);
                if (idx >= 0) sc += (W_p4b_s[idx] >> 1);
            }
            scores[k] = sc;
        }
        boltzmann_probs_q16(scores, nc, exp_lut, lut_len, probs);
        if ((uint32_t)(xorshift64star(&rng) & 65535ULL) < (65536u - probs[gs])) {
            update_cand_p4b(W_p4b_s, q0, q01, &feats[gs], p4b_s_keys, p4b_s_vals, p4b_s_mask, step_p4b, w_clamp);
        }
        for (int32_t k = 0; k < nc; k++) {
            if (k == gs) continue;
            if ((uint32_t)(xorshift64star(&rng) & 65535ULL) < probs[k]) {
                update_cand_p4b(W_p4b_s, q0, q01, &feats[k], p4b_s_keys, p4b_s_vals, p4b_s_mask, -step_p4b, w_clamp);
            }
        }

        int32_t e_hi = gs + MAX_SPAN_LEN;
        if (e_hi > nc) e_hi = nc;
        uint8_t sslot = feats[gs].sent_slot;
        while (e_hi > gs + 1 && feats[e_hi - 1].sent_slot != sslot) e_hi--;
        int32_t ne = e_hi - gs, ge_rel = ge - gs;
        if (ne > 1 && ge_rel >= 0 && ge_rel < ne) {
            for (int32_t j = 0; j < ne; j++) {
                int32_t sc = score_cand_i8(&we, q0, q01, &feats[gs + j], mh_bits, NULL, NULL, 0ULL, 0, use_v20)
                           + (((int32_t)W_len_i8[(int32_t)q0 * MAX_SPAN_LEN + j]) << 2);
                uint64_t ks[4];
                pack_p4b_keys(q0, q01, &feats[gs + j], ks);
                for (int32_t h = 0; h < 4; h++) {
                    int32_t idx = split_ht_lookup(p4b_e_keys, p4b_e_vals, p4b_e_mask, ks[h]);
                    if (idx >= 0) sc += (W_p4b_e[idx] >> 1);
                }
                scores[j] = sc;
            }
            boltzmann_probs_q16(scores, ne, exp_lut, lut_len, probs);
            if ((uint32_t)(xorshift64star(&rng) & 65535ULL) < (65536u - probs[ge_rel])) {
                update_cand_p4b(W_p4b_e, q0, q01, &feats[ge], p4b_e_keys, p4b_e_vals, p4b_e_mask, step_p4b, w_clamp);
            }
            for (int32_t j = 0; j < ne; j++) {
                if (j == ge_rel) continue;
                if ((uint32_t)(xorshift64star(&rng) & 65535ULL) < probs[j]) {
                    update_cand_p4b(W_p4b_e, q0, q01, &feats[gs + j], p4b_e_keys, p4b_e_vals, p4b_e_mask, -step_p4b, w_clamp);
                }
            }
        }
    }
}

/* Helper: collect Top-K candidate spans `[s..e]` ranked by frozen Pass-4A+4B base score */
static inline int32_t gather_top_spans(
    int32_t nc, uint8_t q0, const CandFeatV21 *feats,
    const int32_t *s_sc, const int32_t *e_sc, const int8_t *W_len_i8,
    SpanCandV21 *out_sp, int32_t max_k
) {
    int32_t n_sp = 0;
    for (int32_t s = 0; s < nc; s++) {
        int32_t pen_s = feats[s].subword_cont ? -320 : 0;
        uint8_t sslot = feats[s].sent_slot;
        int32_t e_hi = s + MAX_SPAN_LEN;
        if (e_hi > nc) e_hi = nc;
        for (int32_t e = s; e < e_hi; e++) {
            if (feats[e].sent_slot != sslot) break;
            int32_t pen_e = feats[e].next_subword ? -320 : 0;
            int32_t bsc = s_sc[s] + e_sc[e]
                        + (((int32_t)W_len_i8[(int32_t)q0 * MAX_SPAN_LEN + (e - s)]) << 2)
                        + pen_s + pen_e;
            if (n_sp < max_k) {
                int32_t pos = n_sp++;
                while (pos > 0 && out_sp[pos - 1].base_sc < bsc) {
                    out_sp[pos] = out_sp[pos - 1];
                    pos--;
                }
                out_sp[pos].s = s; out_sp[pos].e = e; out_sp[pos].base_sc = bsc;
            } else if (bsc > out_sp[max_k - 1].base_sc) {
                int32_t pos = max_k - 1;
                while (pos > 0 && out_sp[pos - 1].base_sc < bsc) {
                    out_sp[pos] = out_sp[pos - 1];
                    pos--;
                }
                out_sp[pos].s = s; out_sp[pos].e = e; out_sp[pos].base_sc = bsc;
            }
        }
    }
    for (int32_t i = 0; i < n_sp; i++) {
        extract_span_feats(feats, nc, out_sp[i].s, out_sp[i].e, &out_sp[i].f1, &out_sp[i].f2, &out_sp[i].fv20);
    }
    return n_sp;
}

/*
 * Pass-4C Pure-Integer Joint Span Boltzmann Reranker (STRICTLY on top of Frozen Pass-4A+4B int8!):
 * Trains compact span-level tables:
 *   - `W_sp_f1[64, 256]` (16 KB): q0 x (inq_frac, punct_flag, shape_coh, adj_q)
 *   - `W_sp_f2[64, 256]` (16 KB): q0 x (len_bkt, sent_rank, same_clause, anchor_side, prev_ans)
 *   - `W_sp_v20[64, 64]` ( 4 KB): q0 x Frozen-v20 (start_surp, interior_cohesion, end_break) profile!
 */
void train_epoch_v21_pass4c_span(
    int32_t n_ex, const uint32_t *perm,
    const uint8_t *ex_q0, const uint8_t *ex_q01, const uint8_t *ex_mode_tgt,
    const int32_t *ex_cand_off, const CandFeatV21 *all_feats,
    const int16_t *ex_gold_s, const int16_t *ex_gold_e,
    const uint8_t *mh_bits,
    const int32_t *exp_lut, int32_t lut_len,
    const int8_t *ws_q0_cls, const int8_t *ws_q0_mh, const int8_t *ws_q0_l1, const int8_t *ws_q0_r1, const int8_t *ws_q0_shape,
    const int8_t *ws_q01_cls, const int8_t *ws_q01_shape, const int8_t *ws_q0_align, const int8_t *ws_q0_align2,
    const int8_t *ws_q0_l1tok, const int8_t *ws_q0_r1tok, const int8_t *ws_q0_qhead, const int8_t *ws_cand_role, const int8_t *ws_q0_v20,
    const uint64_t *p4b_s_keys, const uint32_t *p4b_s_vals, uint64_t p4b_s_mask, const int8_t *W_p4b_s_i8,
    const int8_t *we_q0_cls, const int8_t *we_q0_mh, const int8_t *we_q0_l1, const int8_t *we_q0_r1, const int8_t *we_q0_shape,
    const int8_t *we_q01_cls, const int8_t *we_q01_shape, const int8_t *we_q0_align, const int8_t *we_q0_align2,
    const int8_t *we_q0_l1tok, const int8_t *we_q0_r1tok, const int8_t *we_q0_qhead, const int8_t *we_cand_role, const int8_t *we_q0_v20,
    const uint64_t *p4b_e_keys, const uint32_t *p4b_e_vals, uint64_t p4b_e_mask, const int8_t *W_p4b_e_i8,
    const int8_t *W_len_i8,
    int16_t *W_sp_f1, int16_t *W_sp_f2, int16_t *W_sp_v20,
    int32_t step_sp, int32_t w_clamp, int32_t use_v20, uint64_t seed
) {
    HeadW8 ws = { ws_q0_cls, ws_q0_mh, ws_q0_l1, ws_q0_r1, ws_q0_shape, ws_q01_cls, ws_q01_shape,
                  ws_q0_align, ws_q0_align2, ws_q0_l1tok, ws_q0_r1tok, ws_q0_qhead, ws_cand_role, ws_q0_v20, W_p4b_s_i8 };
    HeadW8 we = { we_q0_cls, we_q0_mh, we_q0_l1, we_q0_r1, we_q0_shape, we_q01_cls, we_q01_shape,
                  we_q0_align, we_q0_align2, we_q0_l1tok, we_q0_r1tok, we_q0_qhead, we_cand_role, we_q0_v20, W_p4b_e_i8 };
    uint64_t rng = seed ? seed : 21999ULL;
    int32_t  s_sc[MAX_CAND], e_sc[MAX_CAND];
    SpanCandV21 sps[TOP_SPANS + 1];
    int32_t  sp_scores[TOP_SPANS + 1];
    uint32_t sp_probs[TOP_SPANS + 1];

    for (int32_t pi = 0; pi < n_ex; pi++) {
        int32_t ei = (int32_t)perm[pi];
        if (ex_mode_tgt[ei] != 0) continue;
        int32_t c0 = ex_cand_off[ei], c1 = ex_cand_off[ei + 1], nc = c1 - c0;
        if (nc > MAX_CAND) nc = MAX_CAND;
        int32_t gs = (int32_t)ex_gold_s[ei], ge = (int32_t)ex_gold_e[ei];
        if (nc <= 1 || gs < 0 || ge < gs || ge >= nc || (ge - gs) >= MAX_SPAN_LEN) continue;
        const CandFeatV21 *feats = all_feats + c0;
        uint8_t q0 = ex_q0[ei], q01 = ex_q01[ei];

        for (int32_t k = 0; k < nc; k++) {
            s_sc[k] = score_cand_i8(&ws, q0, q01, &feats[k], mh_bits, p4b_s_keys, p4b_s_vals, p4b_s_mask, 1, use_v20);
            e_sc[k] = score_cand_i8(&we, q0, q01, &feats[k], mh_bits, p4b_e_keys, p4b_e_vals, p4b_e_mask, 1, use_v20);
        }

        int32_t n_sp = gather_top_spans(nc, q0, feats, s_sc, e_sc, W_len_i8, sps, TOP_SPANS);
        int32_t gold_idx = -1;
        for (int32_t i = 0; i < n_sp; i++) {
            if (sps[i].s == gs && sps[i].e == ge) { gold_idx = i; break; }
        }
        if (gold_idx < 0) {
            /* Inject gold span so Pass-4C always gets contrastive positive vs hard-negative top spans */
            int32_t pen_s = feats[gs].subword_cont ? -320 : 0;
            int32_t pen_e = feats[ge].next_subword ? -320 : 0;
            sps[n_sp].s = gs; sps[n_sp].e = ge;
            sps[n_sp].base_sc = s_sc[gs] + e_sc[ge] + (((int32_t)W_len_i8[(int32_t)q0 * MAX_SPAN_LEN + (ge - gs)]) << 2) + pen_s + pen_e;
            extract_span_feats(feats, nc, gs, ge, &sps[n_sp].f1, &sps[n_sp].f2, &sps[n_sp].fv20);
            gold_idx = n_sp++;
        }

        for (int32_t i = 0; i < n_sp; i++) {
            int32_t sc = (sps[i].base_sc >> 1)
                       + W_sp_f1[(int32_t)q0 * N_SP_F1 + sps[i].f1]
                       + W_sp_f2[(int32_t)q0 * N_SP_F2 + sps[i].f2];
            if (use_v20) sc += W_sp_v20[(int32_t)q0 * N_SP_V20 + sps[i].fv20];
            sp_scores[i] = sc;
        }
        boltzmann_probs_q16(sp_scores, n_sp, exp_lut, lut_len, sp_probs);

        if ((uint32_t)(xorshift64star(&rng) & 65535ULL) < (65536u - sp_probs[gold_idx])) {
            int32_t i1 = (int32_t)q0 * N_SP_F1 + sps[gold_idx].f1;  W_sp_f1[i1] = clamp_i16(W_sp_f1[i1] + step_sp, -w_clamp, w_clamp);
            int32_t i2 = (int32_t)q0 * N_SP_F2 + sps[gold_idx].f2;  W_sp_f2[i2] = clamp_i16(W_sp_f2[i2] + step_sp, -w_clamp, w_clamp);
            if (use_v20) {
                int32_t i3 = (int32_t)q0 * N_SP_V20 + sps[gold_idx].fv20; W_sp_v20[i3] = clamp_i16(W_sp_v20[i3] + step_sp, -w_clamp, w_clamp);
            }
        }
        for (int32_t i = 0; i < n_sp; i++) {
            if (i == gold_idx) continue;
            if ((uint32_t)(xorshift64star(&rng) & 65535ULL) < sp_probs[i]) {
                int32_t i1 = (int32_t)q0 * N_SP_F1 + sps[i].f1;  W_sp_f1[i1] = clamp_i16(W_sp_f1[i1] - step_sp, -w_clamp, w_clamp);
                int32_t i2 = (int32_t)q0 * N_SP_F2 + sps[i].f2;  W_sp_f2[i2] = clamp_i16(W_sp_f2[i2] - step_sp, -w_clamp, w_clamp);
                if (use_v20) {
                    int32_t i3 = (int32_t)q0 * N_SP_V20 + sps[i].fv20; W_sp_v20[i3] = clamp_i16(W_sp_v20[i3] - step_sp, -w_clamp, w_clamp);
                }
            }
        }
    }
}

/* ======================================================================================
 * 5. BIT-EXACT INT8 INFERENCE (PASS-4A + 4B + 4C + LEARNED FROZEN-v20 FUSION!)
 * ====================================================================================== */

void infer_turn_v21_int8(
    uint8_t q0, uint8_t q01, uint8_t mc, uint8_t ync, int32_t nc,
    const CandFeatV21 *feats, const uint8_t *mh_bits,
    const int8_t *ws_q0_cls, const int8_t *ws_q0_mh, const int8_t *ws_q0_l1, const int8_t *ws_q0_r1, const int8_t *ws_q0_shape,
    const int8_t *ws_q01_cls, const int8_t *ws_q01_shape, const int8_t *ws_q0_align, const int8_t *ws_q0_align2,
    const int8_t *ws_q0_l1tok, const int8_t *ws_q0_r1tok, const int8_t *ws_q0_qhead, const int8_t *ws_cand_role, const int8_t *ws_q0_v20,
    const uint64_t *p4b_s_keys, const uint32_t *p4b_s_vals, uint64_t p4b_s_mask, const int8_t *W_p4b_s_i8,
    const int8_t *we_q0_cls, const int8_t *we_q0_mh, const int8_t *we_q0_l1, const int8_t *we_q0_r1, const int8_t *we_q0_shape,
    const int8_t *we_q01_cls, const int8_t *we_q01_shape, const int8_t *we_q0_align, const int8_t *we_q0_align2,
    const int8_t *we_q0_l1tok, const int8_t *we_q0_r1tok, const int8_t *we_q0_qhead, const int8_t *we_cand_role, const int8_t *we_q0_v20,
    const uint64_t *p4b_e_keys, const uint32_t *p4b_e_vals, uint64_t p4b_e_mask, const int8_t *W_p4b_e_i8,
    const int8_t *W_len_i8,
    const int8_t *W_sp_f1_i8, const int8_t *W_sp_f2_i8, const int8_t *W_sp_v20_i8,
    const int8_t *W_pol_q0_i8, const int8_t *W_pol_q01_i8, const int8_t *W_pol_ctx_i8, const int32_t *bias_pol,
    const int8_t *W_yn_q0_i8, const int8_t *W_yn_ctx_i8, const int8_t *W_polar_tok_i8, const int8_t *W_polar_cls_i8, const int32_t *bias_yn,
    int32_t use_p4b, int32_t use_p4c, int32_t use_v20, int32_t allow_polar,
    int32_t *out_pred_mode, int32_t *out_pred_s, int32_t *out_pred_e,
    int32_t *out_s_scores, int32_t *out_e_scores,
    uint64_t *out_ns
) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    HeadW8 ws = { ws_q0_cls, ws_q0_mh, ws_q0_l1, ws_q0_r1, ws_q0_shape, ws_q01_cls, ws_q01_shape,
                  ws_q0_align, ws_q0_align2, ws_q0_l1tok, ws_q0_r1tok, ws_q0_qhead, ws_cand_role, ws_q0_v20, W_p4b_s_i8 };
    HeadW8 we = { we_q0_cls, we_q0_mh, we_q0_l1, we_q0_r1, we_q0_shape, we_q01_cls, we_q01_shape,
                  we_q0_align, we_q0_align2, we_q0_l1tok, we_q0_r1tok, we_q0_qhead, we_cand_role, we_q0_v20, W_p4b_e_i8 };

    if (nc > MAX_CAND) nc = MAX_CAND;

    /* 1. Decoupled Mode & Polarity */
    int32_t pred_m = 0;
    if (allow_polar) {
        int32_t ps0 = bias_pol[0] + (((int32_t)W_pol_q0_i8[(int32_t)q0 * 2 + 0]) << 2)
                    + (((int32_t)W_pol_q01_i8[(int32_t)q01 * 2 + 0]) << 2)
                    + (((int32_t)W_pol_ctx_i8[(int32_t)mc * 2 + 0]) << 2);
        int32_t ps1 = bias_pol[1] + (((int32_t)W_pol_q0_i8[(int32_t)q0 * 2 + 1]) << 2)
                    + (((int32_t)W_pol_q01_i8[(int32_t)q01 * 2 + 1]) << 2)
                    + (((int32_t)W_pol_ctx_i8[(int32_t)mc * 2 + 1]) << 2);
        if (ps1 > ps0) {
            int32_t ys[2];
            for (int32_t m = 0; m < 2; m++) {
                int32_t v = bias_yn[m]
                          + (((int32_t)W_yn_q0_i8[(int32_t)q0 * 2 + m]) << 2)
                          + (((int32_t)W_yn_ctx_i8[(int32_t)ync * 2 + m]) << 2);
                int32_t pt = 0, pc = 0, sn0 = 0;
                for (int32_t k = 0; k < nc; k++) {
                    if (feats[k].sent_slot != 0) break;
                    pt += ((int32_t)W_polar_tok_i8[(int32_t)feats[k].tok * 2 + m]) << 2;
                    pc += ((int32_t)W_polar_cls_i8[(int32_t)feats[k].cls * 2 + m]) << 2;
                    sn0++;
                }
                if (sn0 > 0) v += (pt >> 2) + (pc >> 4);
                ys[m] = v;
            }
            pred_m = (ys[1] > ys[0]) ? 2 : 1;
        }
    }
    *out_pred_mode = pred_m;

    /* 2. Pass-4A + 4B Candidate Start/End Scores */
    for (int32_t k = 0; k < nc; k++) {
        out_s_scores[k] = score_cand_i8(&ws, q0, q01, &feats[k], mh_bits, p4b_s_keys, p4b_s_vals, p4b_s_mask, use_p4b, use_v20);
        out_e_scores[k] = score_cand_i8(&we, q0, q01, &feats[k], mh_bits, p4b_e_keys, p4b_e_vals, p4b_e_mask, use_p4b, use_v20);
    }

    /* 3. Top-24 Joint Span Reranking (Pass-4C) */
    SpanCandV21 sps[TOP_SPANS];
    int32_t n_sp = gather_top_spans(nc, q0, feats, out_s_scores, out_e_scores, W_len_i8, sps, TOP_SPANS);
    int32_t best_s = (n_sp > 0) ? sps[0].s : 0;
    int32_t best_e = (n_sp > 0) ? sps[0].e : 0;

    if (use_p4c && n_sp > 0) {
        int32_t best_sc = -100000000;
        for (int32_t i = 0; i < n_sp; i++) {
            int32_t sc = (sps[i].base_sc >> 1)
                       + (((int32_t)W_sp_f1_i8[(int32_t)q0 * N_SP_F1 + sps[i].f1]) << 2)
                       + (((int32_t)W_sp_f2_i8[(int32_t)q0 * N_SP_F2 + sps[i].f2]) << 2);
            if (use_v20) sc += (((int32_t)W_sp_v20_i8[(int32_t)q0 * N_SP_V20 + sps[i].fv20]) << 2);
            if (sc > best_sc) {
                best_sc = sc;
                best_s = sps[i].s;
                best_e = sps[i].e;
            }
        }
    }

    *out_pred_s = best_s;
    *out_pred_e = best_e;

    clock_gettime(CLOCK_MONOTONIC, &t1);
    *out_ns = (uint64_t)(t1.tv_sec - t0.tv_sec) * 1000000000ULL + (uint64_t)(t1.tv_nsec - t0.tv_nsec);
}
