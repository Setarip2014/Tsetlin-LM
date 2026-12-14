/*
 * tsetlin_v22_nli_kernel.c — Pure-C99 Zero-Float Pass-4D Semantic Entailment & Contradiction Engine
 *
 * Directly attacks Wall #1 (v21's 52% Yes/No Polarity Ceiling) using ONLY pure-integer boolean logic:
 *   1. Unsupervised WT103 Skip-2 Contrast Graph (`cg_ht`, O(1) lookup, ZERO dictionaries):
 *        OR-pooled 128-bit POPCNT Dice (>=0.52) + bidirectional skip-2 symmetry cleanly separates
 *        mutually exclusive antonyms/co-hyponyms (`north<->south`, `east<->west`, `male<->female`,
 *        `black<->white`, `inside<->outside`, `more<->less`, `two<->three`) from both collocations
 *        (`hall<->fame`, `mexico<->gulf`) and synonyms (`begin<->start`, `large<->big`).
 *   2. Pure-Integer Boolean XOR, Subset Monotonicity & 5-Tier Alignment Engine (`featurize_one_pair`):
 *        - Exact Boolean XOR token sets: `H_only (H \ P)`, `P_only (P \ H)`, `BOTH (H ∩ P)`
 *        - True Bigram XOR (`H_bg \ P_bg`, `P_bg \ H_bg`), Verbatim Matched Bigrams (`H_bg ∩ P_bg`),
 *          and XOR Trigrams (`H_tg \ P_tg`)
 *        - 5-tier aligned `(h_i, p_j)` substitutions + frozen-v20 128-bit `POPCNT` min/mean support
 *          + subset monotonicity (`unaligned_h` vs `unaligned_p`) + pure-integer numeric relation
 *          + matched-anchor content word-order inversion count
 *   3. Pass-4D-1A/1B Pure-Integer Q16 EXP_LUT Boltzmann NLI Core (ZERO floats, ZERO backprop):
 *        - Unbiased stochastic integer step halving + L1 shrinkage (prevents high-card memorization)
 *        - Frozen-4D-1A `LOG2_Q16_LUT` surprise audit -> Error-Driven Conjunction Splitting (`Pass-4D-1B`)
 *   4. Pass-4D-2 Modular QA-Polarity Adapter strictly atop FROZEN Pass-4D-1 `int8`:
 *        - Consumes ALL THREE frozen NLI integer logits `(sc_E, sc_N, sc_C)` — unlocking both
 *          Contradiction (`E-C`) AND Unsupported/Neutral (`E-N`) signals for BoolQ & CoQA Yes/No
 *          with ZERO interference on NLI (`0.00%` drift) and ZERO interference on v20 (`+0.000` BPB)!
 *
 * ZERO floats, ZERO doubles, ZERO backpropagation, ZERO libm (0 FP instructions verified by objdump).
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>

#define MAX_TOK_PAIR   64
#define MAX_SUBS       16
#define MAX_CROSS      24
#define MAX_BG         48
#define MAX_BGB        32
#define MAX_TGH        32
#define MAX_P4DB_K     40
#define N_CLS_NLI       3   /* 0=Entailment/Yes, 1=Neutral, 2=Contradiction/No */
#define BG_MASK     32767u  /* 32,768 buckets */
#define SUB_MASK    32767u  /* 32,768 buckets for aligned (h, p) pairs */
#define CRS_MASK    32767u  /* 32,768 buckets for cross (h_only, p_only) pairs */
#define SCLS_MASK    8191u  /*  8,192 buckets for (h_cls, p_cls, tier) */
#define N_GLOB1       512
#define N_GLOB2       512
#define N_GLOB3       256
#define N_GLOB4       512
#define N_SUB_TIER     64
#define N_Q0_QA        64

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

static inline uint64_t mix64(uint64_t k) {
    k ^= k >> 30;
    k *= 0xbf58476d1ce4e5b9ULL;
    k ^= k >> 27;
    k *= 0x94d049bb133111ebULL;
    k ^= k >> 31;
    return k;
}

/* Unbiased stochastic integer halving (exact expectation = delta / 2 even at delta = +-1!) */
static inline int32_t stoch_half(int32_t delta, uint64_t *rng) {
    int32_t mag = (delta >= 0) ? delta : -delta;
    int32_t h = mag >> 1;
    if ((mag & 1) && (xorshift64star(rng) & 1ULL)) h += 1;
    return (delta >= 0) ? h : -h;
}

/* Open-addressing lookup for WT103 Unsupervised Contrast Graph (returns uint8 strength 0..7) */
static inline uint8_t cg_lookup(
    const uint32_t *cg_keys, const uint8_t *cg_vals, uint32_t cg_mask, uint16_t l1, uint16_t l2
) {
    if (cg_mask == 0u || l1 == l2) return 0u;
    uint32_t lo = (l1 < l2) ? l1 : l2;
    uint32_t hi = (l1 < l2) ? l2 : l1;
    uint32_t key = (lo << 16) | hi;
    if (key == 0u) return 0u;
    uint32_t h = key;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    uint32_t slot = h & cg_mask;
    while (1) {
        uint32_t k = cg_keys[slot];
        if (k == key) return cg_vals[slot];
        if (k == 0u) return 0u;
        slot = (slot + 1u) & cg_mask;
    }
}

void build_cg_ht_v22(
    uint32_t n_pairs, const uint32_t *keys, const uint8_t *vals,
    uint32_t *ht_keys, uint8_t *ht_vals, uint32_t ht_mask
) {
    for (uint32_t i = 0; i < n_pairs; i++) {
        uint32_t key = keys[i];
        if (key == 0u) continue;
        uint32_t h = key;
        h ^= h >> 16;
        h *= 0x7feb352du;
        h ^= h >> 15;
        h *= 0x846ca68bu;
        h ^= h >> 16;
        uint32_t slot = h & ht_mask;
        while (ht_keys[slot] != 0u && ht_keys[slot] != key) {
            slot = (slot + 1u) & ht_mask;
        }
        ht_keys[slot] = key;
        ht_vals[slot] = vals[i];
    }
}

/* Open-addressing lookup for Pass-4D-B Error-Driven Conjunction Splits */
static inline int32_t p4db_lookup(
    const uint64_t *ht_keys, const uint32_t *ht_vals, uint64_t ht_mask, uint64_t key
) {
    if (ht_mask == 0ULL || key == 0ULL) return -1;
    uint64_t slot = mix64(key) & ht_mask;
    while (1) {
        uint64_t k = ht_keys[slot];
        if (k == key) return (int32_t)ht_vals[slot];
        if (k == 0ULL) return -1;
        slot = (slot + 1ULL) & ht_mask;
    }
}

void build_p4db_ht_v22(
    uint32_t n_keys, const uint64_t *keys,
    uint64_t *ht_keys, uint32_t *ht_vals, uint64_t ht_mask
) {
    for (uint32_t i = 0; i < n_keys; i++) {
        uint64_t key = keys[i];
        if (key == 0ULL) continue;
        uint64_t slot = mix64(key) & ht_mask;
        while (ht_keys[slot] != 0ULL && ht_keys[slot] != key) {
            slot = (slot + 1ULL) & ht_mask;
        }
        ht_keys[slot] = key;
        ht_vals[slot] = i;
    }
}

void quantize_i16_to_i8_v22(const int16_t *src, int8_t *dst, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
        int32_t v = src[i];
        int32_t q = (v >= 0) ? ((v + 2) / 4) : ((v - 2) / 4);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        dst[i] = (int8_t)q;
    }
}

void apply_l1_shrink_v22(int16_t *arr, uint64_t n, int32_t l1) {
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
    for (int32_t i = 1; i < n; i++) if (scores[i] > mx) mx = scores[i];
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
 * 1. COMPACT PRE-EXTRACTED NLI PAIR STRUCT (FOR ULTRA-FAST MULTI-EPOCH C99 TRAINING!)
 * ====================================================================================== */

typedef struct {
    uint16_t h_only[MAX_TOK_PAIR];
    uint16_t p_only[MAX_TOK_PAIR];
    uint16_t both_tok[MAX_TOK_PAIR];
    uint16_t bg_h[MAX_BG];
    uint16_t bg_p[MAX_BG];
    uint16_t bg_both[MAX_BGB];
    uint16_t tg_h[MAX_TGH];
    uint16_t sub_hash[MAX_SUBS];
    uint16_t sub_cls_h[MAX_SUBS];
    uint8_t  sub_tier[MAX_SUBS];
    uint16_t crs_hash[MAX_CROSS];
    uint64_t p4db_keys[MAX_P4DB_K];
    uint16_t glob1;   /* 0..511 */
    uint16_t glob2;   /* 0..511 */
    uint16_t glob3;   /* 0..255 */
    uint16_t glob4;   /* 0..511: subset monotonicity (unaligned_p), min/avg POPCNT, num_rel! */
    uint16_t cg_h0;   /* strongest firing WT103 Contrast-Graph H lower_id (for zero-shot audit) */
    uint16_t cg_p0;   /* strongest firing WT103 Contrast-Graph P lower_id (for zero-shot audit) */
    uint8_t  n_ho, n_po, n_bo;
    uint8_t  n_bgh, n_bgp, n_bgb, n_tgh;
    uint8_t  n_sub, n_crs, n_p4k;
    uint8_t  cg_hits; /* count of unsupervised WT103 Contrast-Graph antonym alignments */
    uint8_t  max_cg;  /* max contrast strength 0..7 */
    uint8_t  label;   /* 0=Entail/Yes, 1=Neutral, 2=Contradict/No */
    uint8_t  is_bin;  /* 1 if binary (0 vs 2 only), 0 if 3-way NLI */
} PairFeatV22;

uint32_t sizeof_pair_feat_v22(void) {
    return (uint32_t)sizeof(PairFeatV22);
}

/*
 * Pure-integer local anchor-window focus for long QA passages (BoolQ / CoQA):
 * Given a retrieved passage span p_ids[0..p_len) and question h_ids[0..h_len), selects the
 * highest-IDF anchor-centered window of at most `win_max` tokens so P_only zeroes in on the
 * exact clause answering the question (e.g. "runs west-east") rather than background noise!
 */
int32_t extract_local_qa_window_v22(
    const uint16_t *p_ids, int32_t p_len,
    const uint16_t *h_ids, int32_t h_len,
    int32_t win_max,
    const uint8_t *idf_q8, const uint8_t *char_shape, const uint16_t *lower_id,
    const uint32_t *cg_keys, const uint8_t *cg_vals, uint32_t cg_mask,
    uint16_t *out_p
) {
    if (p_len <= win_max) {
        memcpy(out_p, p_ids, (size_t)p_len * sizeof(uint16_t));
        return p_len;
    }
    int32_t best_pos = 0, best_sc = -1;
    int32_t half_w = win_max >> 1;
    for (int32_t j = 0; j < p_len; j++) {
        uint16_t pw = p_ids[j];
        if ((char_shape[pw] & 48) != 0 || idf_q8[pw] < 145) continue;
        uint16_t pl = lower_id[pw];
        int32_t sc = 0;
        for (int32_t i = 0; i < h_len; i++) {
            uint16_t hw = h_ids[i];
            if ((char_shape[hw] & 48) != 0 || idf_q8[hw] < 145) continue;
            uint16_t hl = lower_id[hw];
            if (pl == hl) {
                sc += (int32_t)idf_q8[pw];
            } else if (cg_mask != 0u && cg_lookup(cg_keys, cg_vals, cg_mask, hl, pl) > 0) {
                sc += (int32_t)idf_q8[pw] * 2;
            }
        }
        if (sc > best_sc) { best_sc = sc; best_pos = j; }
    }
    int32_t st = best_pos - half_w;
    if (st < 0) st = 0;
    if (st + win_max > p_len) st = p_len - win_max;
    memcpy(out_p, p_ids + st, (size_t)win_max * sizeof(uint16_t));
    return win_max;
}

static inline void featurize_one_pair(
    const uint16_t *p_ids, int32_t p_len,
    const uint16_t *h_ids, int32_t h_len,
    uint8_t label, uint8_t is_bin, uint8_t task_id, int32_t use_cg,
    const uint8_t *tok_to_cls, const uint8_t *idf_q8, const uint8_t *char_shape,
    const uint16_t *lower_id, const uint32_t *prefix4, const int32_t *tok_num,
    const uint64_t *sig_syn, const uint64_t *sig_doc,
    const uint32_t *cg_keys, const uint8_t *cg_vals, uint32_t cg_mask,
    PairFeatV22 *out
) {
    memset(out, 0, sizeof(PairFeatV22));
    out->label  = label;
    out->is_bin = is_bin;

    if (p_len > 128) p_len = 128;
    if (h_len > 64)  h_len = 64;

    uint16_t pl[128], hl[64];
    uint32_t pp[128], hp[64];
    uint8_t  pi_idf[128], hi_idf[64];
    uint8_t  psh_arr[128], hsh_arr[64];
    uint8_t  p_matched[128], h_matched[64];
    int16_t  h_match_ppos[64];

    int32_t p_nums[16], h_nums[16], n_pnum = 0, n_hnum = 0;
    for (int32_t j = 0; j < p_len; j++) {
        uint16_t w = p_ids[j];
        pl[j] = lower_id[w]; pp[j] = prefix4[w]; pi_idf[j] = idf_q8[w]; psh_arr[j] = char_shape[w];
        p_matched[j] = 0;
        if (tok_num[w] >= 0 && n_pnum < 16) p_nums[n_pnum++] = tok_num[w];
    }
    for (int32_t i = 0; i < h_len; i++) {
        uint16_t w = h_ids[i];
        hl[i] = lower_id[w]; hp[i] = prefix4[w]; hi_idf[i] = idf_q8[w]; hsh_arr[i] = char_shape[w];
        h_matched[i] = 0;
        h_match_ppos[i] = -1;
        if (tok_num[w] >= 0 && n_hnum < 16) h_nums[n_hnum++] = tok_num[w];
    }

    /* Pure-integer numeric relation (0=none, 1=equal_match, 2=h<p, 3=h>p) */
    int32_t num_rel = 0;
    if (n_hnum > 0 && n_pnum > 0) {
        int32_t eq = 0, lt = 0, gt = 0;
        for (int32_t i = 0; i < n_hnum; i++) {
            for (int32_t j = 0; j < n_pnum; j++) {
                if (h_nums[i] == p_nums[j]) eq = 1;
                else if (h_nums[i] < p_nums[j]) lt = 1;
                else gt = 1;
            }
        }
        if (eq && !lt && !gt) num_rel = 1;
        else if (lt && !eq) num_rel = 2;
        else if (gt && !eq) num_rel = 3;
        else num_rel = 1;
    }

    /* 1. Exact & 4-Byte Prefix Stem Matching */
    int32_t h_content_idf = 0, h_exact_idf = 0, h_syn_idf = 0;
    int32_t unaligned_h = 0, unaligned_p = 0, max_unaligned_idf = 0;

    for (int32_t i = 0; i < h_len; i++) {
        if ((hsh_arr[i] & 16) != 0) continue;
        int32_t idf = (int32_t)hi_idf[i];
        int32_t is_content = (idf >= 145 && (hsh_arr[i] & 32) == 0);
        if (is_content) h_content_idf += idf;

        int32_t hit = -1;
        for (int32_t j = 0; j < p_len; j++) {
            if (pl[j] == hl[i]) { hit = j; break; }
        }
        if (hit >= 0) {
            h_matched[i] = 1;
            p_matched[hit] = 1;
            h_match_ppos[i] = (int16_t)hit;
            if (is_content) h_exact_idf += idf;
            for (int32_t j = hit + 1; j < p_len; j++) if (pl[j] == hl[i]) p_matched[j] = 1;
        } else if (hp[i] != 0u && idf >= 165 && (hsh_arr[i] & 32) == 0) {
            for (int32_t j = 0; j < p_len; j++) {
                if (pp[j] == hp[i] && pi_idf[j] >= 165 && (psh_arr[j] & 32) == 0) {
                    hit = j; break;
                }
            }
            if (hit >= 0) {
                h_matched[i] = 2;
                p_matched[hit] = 2;
                h_match_ppos[i] = (int16_t)hit;
                if (is_content) h_exact_idf += (idf * 3) >> 2;
            }
        }
    }

    /* 2. Matched-Anchor Word-Order Inversion Count (content anchors only: idf >= 155) */
    int32_t inv_cnt = 0;
    int32_t m_ppos[32], n_mp = 0;
    for (int32_t i = 0; i < h_len && n_mp < 32; i++) {
        if (h_match_ppos[i] >= 0 && hi_idf[i] >= 155 && (hsh_arr[i] & 32) == 0) {
            m_ppos[n_mp++] = (int32_t)h_match_ppos[i];
        }
    }
    for (int32_t i = 0; i < n_mp; i++) {
        for (int32_t j = i + 1; j < n_mp; j++) {
            if (m_ppos[i] > m_ppos[j]) inv_cnt++;
        }
    }

    /* 3. Boolean XOR Token Sets: H_only (H\P), P_only (P\H), BOTH (H∩P) */
    uint16_t ho_raw[MAX_TOK_PAIR], po_raw[MAX_TOK_PAIR];
    uint8_t  ho_pos[MAX_TOK_PAIR], po_pos[MAX_TOK_PAIR];

    for (int32_t i = 0; i < h_len; i++) {
        if ((hsh_arr[i] & 16) != 0) continue;
        uint16_t lw = hl[i];
        if (h_matched[i] > 0) {
            int dup = 0;
            for (int32_t k = 0; k < out->n_bo; k++) if (out->both_tok[k] == lw) { dup = 1; break; }
            if (!dup && out->n_bo < MAX_TOK_PAIR) out->both_tok[out->n_bo++] = lw;
        } else {
            int dup = 0;
            for (int32_t k = 0; k < out->n_ho; k++) if (out->h_only[k] == lw) { dup = 1; break; }
            if (!dup && out->n_ho < MAX_TOK_PAIR) {
                ho_raw[out->n_ho] = h_ids[i];
                ho_pos[out->n_ho] = (uint8_t)i;
                out->h_only[out->n_ho++] = lw;
            }
        }
    }
    for (int32_t j = 0; j < p_len; j++) {
        if ((psh_arr[j] & 16) != 0) continue;
        if (p_matched[j] > 0) continue;
        if ((psh_arr[j] & 32) == 0 && pi_idf[j] >= 165) unaligned_p++;
        uint16_t lw = pl[j];
        int dup = 0;
        for (int32_t k = 0; k < out->n_po; k++) if (out->p_only[k] == lw) { dup = 1; break; }
        if (!dup && out->n_po < MAX_TOK_PAIR) {
            po_raw[out->n_po] = p_ids[j];
            po_pos[out->n_po] = (uint8_t)j;
            out->p_only[out->n_po++] = lw;
        }
    }

    /* 4. True Boolean XOR Bigrams (H_bg\P_bg, P_bg\H_bg), Matched Bigrams (H_bg∩P_bg), & H XOR Trigrams! */
    int32_t h_bg_tot = 0, h_bg_hit = 0;
    for (int32_t i = 0; i + 1 < h_len; i++) {
        if ((hsh_arr[i] & 16) || (hsh_arr[i + 1] & 16)) continue;
        h_bg_tot++;
        int found = 0;
        if (h_matched[i] > 0 && h_matched[i + 1] > 0) {
            for (int32_t j = 0; j + 1 < p_len; j++) {
                if (pl[j] == hl[i] && pl[j + 1] == hl[i + 1]) { found = 1; break; }
            }
        }
        uint64_t bk = ((uint64_t)hl[i] << 16) | (uint64_t)hl[i + 1];
        uint64_t mh = mix64(bk);
        uint16_t bh = (uint16_t)((mh & BG_MASK) | ((mh & 0x10000ULL) ? 0x8000u : 0u));
        if (found) {
            h_bg_hit++;
            if (out->n_bgb < MAX_BGB) out->bg_both[out->n_bgb++] = bh;
        } else if (out->n_bgh < MAX_BG) {
            out->bg_h[out->n_bgh++] = bh;
        }
    }
    for (int32_t j = 0; j + 1 < p_len && out->n_bgp < MAX_BG; j++) {
        if ((psh_arr[j] & 16) || (psh_arr[j + 1] & 16)) continue;
        int found = 0;
        if (p_matched[j] > 0 && p_matched[j + 1] > 0) {
            for (int32_t i = 0; i + 1 < h_len; i++) {
                if (hl[i] == pl[j] && hl[i + 1] == pl[j + 1]) { found = 1; break; }
            }
        }
        if (!found) {
            uint64_t bk = ((uint64_t)pl[j] << 16) | (uint64_t)pl[j + 1];
            uint64_t mh = mix64(bk);
            out->bg_p[out->n_bgp++] = (uint16_t)((mh & BG_MASK) | ((mh & 0x10000ULL) ? 0x8000u : 0u));
        }
    }
    for (int32_t i = 0; i + 2 < h_len && out->n_tgh < MAX_TGH; i++) {
        if ((hsh_arr[i] & 16) || (hsh_arr[i + 1] & 16) || (hsh_arr[i + 2] & 16)) continue;
        if (h_matched[i] == 0 || h_matched[i + 1] == 0 || h_matched[i + 2] == 0) {
            uint64_t tk = (7ULL << 48) | ((uint64_t)hl[i] << 32) | ((uint64_t)hl[i + 1] << 16) | (uint64_t)hl[i + 2];
            uint64_t mh = mix64(tk);
            out->tg_h[out->n_tgh++] = (uint16_t)((mh & BG_MASK) | ((mh & 0x10000ULL) ? 0x8000u : 0u));
        }
    }

    /* 5. 5-Tier Aligned Substitution Discovery + Distributional POPCNT Min/Mean Support! */
    int32_t cg_hits = 0, max_cg = 0, num_clash = 0, ent_clash = 0, same_slot_cnt = 0;
    int32_t min_align_pop = 999, sum_align_pop = 0, cnt_align_h = 0;

    for (int32_t i = 0; i < h_len; i++) {
        if ((hsh_arr[i] & 48) != 0 || hi_idf[i] < 155) continue;
        cnt_align_h++;
        if (h_matched[i] > 0) {
            sum_align_pop += 40;
            if (40 < min_align_pop) min_align_pop = 40;
        }
    }

    for (int32_t a = 0; a < out->n_ho; a++) {
        uint16_t hw = ho_raw[a];
        uint16_t hlw = out->h_only[a];
        int32_t  hi = (int32_t)ho_pos[a];
        int32_t  hidf = (int32_t)idf_q8[hw];
        uint8_t  hsh = char_shape[hw];
        if ((hsh & 32) != 0 || hidf < 105) continue;

        uint64_t hs0 = sig_syn[(uint32_t)hw * 2u], hs1 = sig_syn[(uint32_t)hw * 2u + 1u];
        uint64_t hd0 = sig_doc[(uint32_t)hw * 2u], hd1 = sig_doc[(uint32_t)hw * 2u + 1u];

        int32_t best_b = -1, best_sc = 0, max_pop_p = 0;
        uint8_t best_tier = 0, best_cg = 0, best_ss = 0;

        for (int32_t b = 0; b < out->n_po; b++) {
            uint16_t pw = po_raw[b];
            uint16_t plw = out->p_only[b];
            if (plw == hlw) continue;
            uint8_t  psh = char_shape[pw];
            int32_t  pidf = (int32_t)idf_q8[pw];
            if ((psh & 32) != 0 || pidf < 105) continue;
            int32_t  pj = (int32_t)po_pos[b];

            uint8_t ss = 0;
            if (hi > 0 && pj > 0 && hl[hi - 1] == pl[pj - 1]) ss = 1;
            if (hi + 1 < h_len && pj + 1 < p_len && hl[hi + 1] == pl[pj + 1]) ss = 1;

            uint8_t cgs = use_cg ? cg_lookup(cg_keys, cg_vals, cg_mask, hlw, plw) : 0u;
            int32_t syn_p = popcnt128_and(hs0, hs1, sig_syn[(uint32_t)pw * 2u], sig_syn[(uint32_t)pw * 2u + 1u]);
            int32_t doc_p = popcnt128_and(hd0, hd1, sig_doc[(uint32_t)pw * 2u], sig_doc[(uint32_t)pw * 2u + 1u]);
            if (cgs == 0 && (syn_p + doc_p) > max_pop_p) max_pop_p = syn_p + doc_p;

            uint8_t tier = 0;
            int32_t sc = 0;
            if (cgs > 0) {
                tier = 1;
                sc = 400 + (int32_t)cgs * 40 + syn_p * 4 + (ss ? 120 : 0);
            } else if (hidf >= 145 && pidf >= 145) {
                if ((hsh & 4) && (psh & 4)) {
                    tier = 2;
                    sc = 360 + (ss ? 120 : 0);
                } else if ((hsh & 2) && (psh & 2) && (ss || syn_p >= 10)) {
                    tier = 3;
                    sc = 280 + syn_p * 5 + (ss ? 120 : 0);
                } else if (syn_p + doc_p >= 24 || (ss && syn_p >= 9)) {
                    tier = 4;
                    sc = 180 + (syn_p + doc_p) * 5 + (ss ? 100 : 0);
                } else if (ss && hidf >= 165 && pidf >= 165) {
                    tier = 5;
                    sc = 160 + syn_p * 3;
                }
            }

            if (sc > best_sc) {
                best_sc = sc; best_b = b;
                best_tier = tier; best_cg = cgs; best_ss = ss;
            }
        }

        if (hidf >= 155) {
            int32_t mp = (max_pop_p > 40) ? 40 : max_pop_p;
            sum_align_pop += mp;
            if (mp < min_align_pop) min_align_pop = mp;
        }

        if (best_b >= 0) {
            uint16_t pw = po_raw[best_b];
            uint16_t plw = out->p_only[best_b];
            if (best_tier == 1) {
                cg_hits++;
                if ((int32_t)best_cg > max_cg) {
                    max_cg = (int32_t)best_cg;
                    out->cg_h0 = hlw;
                    out->cg_p0 = plw;
                }
            } else if (best_tier == 2) num_clash++;
            else if (best_tier == 3) ent_clash++;
            else if (best_tier == 4 && hidf >= 145) h_syn_idf += (hidf * 3) >> 2;
            if (best_ss) same_slot_cnt++;

            if (out->n_sub < MAX_SUBS) {
                uint64_t pk = (1ULL << 48) | ((uint64_t)hlw << 16) | (uint64_t)plw;
                uint64_t ck = (2ULL << 48) | ((uint64_t)tok_to_cls[hw] << 16) | ((uint64_t)tok_to_cls[pw] << 8) | (uint64_t)best_tier;
                uint8_t  ti = (uint8_t)(((best_tier & 7u) << 3) | ((best_cg >= 4 ? 1u : 0u) << 2) | (best_ss << 1) | (best_cg > 0 ? 1u : 0u));
                uint64_t mpk = mix64(pk);
                out->sub_hash[out->n_sub]  = (uint16_t)((mpk & SUB_MASK) | ((mpk & 0x10000ULL) ? 0x8000u : 0u));
                out->sub_cls_h[out->n_sub] = (uint16_t)(mix64(ck) & SCLS_MASK);
                out->sub_tier[out->n_sub]  = ti;
                out->n_sub++;
                if (out->n_p4k < MAX_P4DB_K) {
                    /* Tag 1: Exact collision-free aligned substitution conjunction (hlw, plw, tier) */
                    out->p4db_keys[out->n_p4k++] = (1ULL << 56) | ((uint64_t)hlw << 24) | ((uint64_t)plw << 8) | (uint64_t)ti;
                }
            }
        } else if (hidf >= 165) {
            unaligned_h++;
            if (hidf > max_unaligned_idf) max_unaligned_idf = hidf;
        }
    }

    /* 6. Cross-Sentence Balanced High-IDF + Mid-IDF (H_only x P_only) Pairs */
    uint16_t h_sel[6], p_sel[4];
    int32_t  nhi = 0, npi = 0;
    uint8_t  h_used[MAX_TOK_PAIR] = {0}, p_used[MAX_TOK_PAIR] = {0};

    for (int32_t pick = 0; pick < 4 && nhi < 6; pick++) {
        int32_t bi = -1, bv = 154;
        for (int32_t a = 0; a < out->n_ho; a++) {
            if (h_used[a] || (char_shape[ho_raw[a]] & 32)) continue;
            if ((int32_t)idf_q8[ho_raw[a]] > bv) { bv = (int32_t)idf_q8[ho_raw[a]]; bi = a; }
        }
        if (bi < 0) break;
        h_used[bi] = 1; h_sel[nhi++] = out->h_only[bi];
    }
    for (int32_t pick = 0; pick < 2 && nhi < 6; pick++) {
        int32_t bi = -1, bv = 216;
        for (int32_t a = 0; a < out->n_ho; a++) {
            if (h_used[a] || (char_shape[ho_raw[a]] & 32)) continue;
            int32_t v = (int32_t)idf_q8[ho_raw[a]];
            if (v >= 155 && v < bv) { bv = v; bi = a; }
        }
        if (bi < 0) break;
        h_used[bi] = 1; h_sel[nhi++] = out->h_only[bi];
    }
    for (int32_t pick = 0; pick < 2 && npi < 4; pick++) {
        int32_t bi = -1, bv = 154;
        for (int32_t b = 0; b < out->n_po; b++) {
            if (p_used[b] || (char_shape[po_raw[b]] & 32)) continue;
            if ((int32_t)idf_q8[po_raw[b]] > bv) { bv = (int32_t)idf_q8[po_raw[b]]; bi = b; }
        }
        if (bi < 0) break;
        p_used[bi] = 1; p_sel[npi++] = out->p_only[bi];
    }
    for (int32_t pick = 0; pick < 2 && npi < 4; pick++) {
        int32_t bi = -1, bv = 216;
        for (int32_t b = 0; b < out->n_po; b++) {
            if (p_used[b] || (char_shape[po_raw[b]] & 32)) continue;
            int32_t v = (int32_t)idf_q8[po_raw[b]];
            if (v >= 155 && v < bv) { bv = v; bi = b; }
        }
        if (bi < 0) break;
        p_used[bi] = 1; p_sel[npi++] = out->p_only[bi];
    }

    for (int32_t i = 0; i < nhi; i++) {
        for (int32_t j = 0; j < npi && out->n_crs < MAX_CROSS; j++) {
            uint64_t ck = (3ULL << 48) | ((uint64_t)h_sel[i] << 16) | (uint64_t)p_sel[j];
            uint64_t mck = mix64(ck);
            out->crs_hash[out->n_crs++] = (uint16_t)((mck & CRS_MASK) | ((mck & 0x10000ULL) ? 0x8000u : 0u));
            /* Tag 2: Exact collision-free (h_sel x p_sel) cross-sentence conjunction! */
            if (out->n_p4k < MAX_P4DB_K) {
                uint8_t cgs = use_cg ? cg_lookup(cg_keys, cg_vals, cg_mask, h_sel[i], p_sel[j]) : 0u;
                out->p4db_keys[out->n_p4k++] = (2ULL << 56) | ((uint64_t)h_sel[i] << 24) | ((uint64_t)p_sel[j] << 8) | (uint64_t)cgs;
            }
        }
    }

    /* 7. Pack Global Pure-Integer Structural Alignment + Subset Monotonicity Signatures */
    int32_t ex_cov = (h_content_idf > 0) ? clamp_i32((h_exact_idf * 7) / h_content_idf, 0, 7) : 4;
    int32_t sy_cov = (h_content_idf > 0) ? clamp_i32((h_syn_idf * 3) / h_content_idf, 0, 3) : 0;
    int32_t un_bkt = (unaligned_h == 0) ? 0 : ((unaligned_h == 1) ? 1 : ((unaligned_h <= 3) ? 2 : 3));
    int32_t cg_bkt = (cg_hits == 0) ? 0 : ((cg_hits == 1) ? 1 : ((cg_hits == 2) ? 2 : 3));
    out->glob1 = (uint16_t)((ex_cov << 6) | (sy_cov << 4) | (un_bkt << 2) | cg_bkt);

    int32_t nc_b = clamp_i32(num_clash, 0, 3);
    int32_t ec_b = clamp_i32(ent_clash, 0, 3);
    int32_t ss_b = clamp_i32(same_slot_cnt, 0, 3);
    int32_t iv_b = (inv_cnt == 0) ? 0 : ((inv_cnt == 1) ? 1 : ((inv_cnt <= 3) ? 2 : 3));
    int32_t lr_b = (h_len * 2 > p_len) ? 1 : 0;
    out->glob2 = (uint16_t)((nc_b << 7) | (ec_b << 5) | (ss_b << 3) | (iv_b << 1) | lr_b);

    int32_t mc_b = clamp_i32(max_cg, 0, 7);
    int32_t bg_c = (h_bg_tot > 0) ? clamp_i32((h_bg_hit * 3) / h_bg_tot, 0, 3) : 1;
    int32_t mu_b = (max_unaligned_idf == 0) ? 0 : ((max_unaligned_idf < 200) ? 1 : ((max_unaligned_idf < 235) ? 2 : 3));
    out->glob3 = (uint16_t)((mc_b << 5) | (bg_c << 3) | (mu_b << 1) | (task_id & 1u));

    int32_t up_b  = (unaligned_p == 0) ? 0 : ((unaligned_p <= 2) ? 1 : ((unaligned_p <= 5) ? 2 : 3));
    int32_t mn_a  = (cnt_align_h == 0 || min_align_pop == 999) ? 3 : ((min_align_pop < 10) ? 0 : ((min_align_pop < 22) ? 1 : ((min_align_pop < 38) ? 2 : 3)));
    int32_t av_p  = (cnt_align_h > 0) ? (sum_align_pop / cnt_align_h) : 20;
    int32_t av_a  = (av_p < 14) ? 0 : ((av_p < 24) ? 1 : ((av_p < 34) ? 2 : 3));
    int32_t sl_b  = (h_len >= p_len) ? 1 : 0;
    out->glob4 = (uint16_t)((up_b << 7) | (mn_a << 5) | (av_a << 3) | ((num_rel & 3) << 1) | sl_b);

    out->cg_hits = (uint8_t)clamp_i32(cg_hits, 0, 255);
    out->max_cg  = (uint8_t)clamp_i32(max_cg, 0, 7);

    /* Non-linear Pass-4D-B high-order conjunctions (impossible for additive Pass-4D-A!): */
    /* Tag 3: Exact structural interaction (glob1 x glob4 subset-monotonicity & clash state) */
    if (out->n_p4k < MAX_P4DB_K) {
        out->p4db_keys[out->n_p4k++] = (3ULL << 56) | ((uint64_t)out->glob1 << 16) | (uint64_t)out->glob4;
    }
    /* Tag 4: Double-Negation / Contrast-Flip XOR Conjunction: mid-IDF operator in H\P or P\H x (cg_hit|num_clash|ex_cov) */
    uint8_t flip_ctx = (uint8_t)(((cg_hits > 0 ? 1u : 0u) << 3) | ((num_clash > 0 ? 1u : 0u) << 2) | ((ex_cov >= 5 ? 1u : 0u) << 1) | (un_bkt == 0 ? 1u : 0u));
    if (cg_hits > 0 || num_clash > 0 || ex_cov >= 5) {
        for (int32_t a = 0; a < out->n_ho && out->n_p4k < MAX_P4DB_K; a++) {
            int32_t v = (int32_t)idf_q8[ho_raw[a]];
            if (v >= 145 && v <= 230 && (char_shape[ho_raw[a]] & 32) == 0) {
                out->p4db_keys[out->n_p4k++] = (4ULL << 56) | ((uint64_t)out->h_only[a] << 8) | (uint64_t)flip_ctx;
            }
        }
        for (int32_t b = 0; b < out->n_po && out->n_p4k < MAX_P4DB_K; b++) {
            int32_t v = (int32_t)idf_q8[po_raw[b]];
            if (v >= 145 && v <= 230 && (char_shape[po_raw[b]] & 32) == 0) {
                out->p4db_keys[out->n_p4k++] = (5ULL << 56) | ((uint64_t)out->p_only[b] << 8) | (uint64_t)flip_ctx;
            }
        }
    }
    /* Tag 6: Non-adjacent pairwise H_only x H_only co-occurrence (captures "not ... only", "no ... at all") */
    for (int32_t i = 0; i < nhi && out->n_p4k < MAX_P4DB_K; i++) {
        for (int32_t j = i + 1; j < nhi && out->n_p4k < MAX_P4DB_K; j++) {
            uint16_t lo = (h_sel[i] < h_sel[j]) ? h_sel[i] : h_sel[j];
            uint16_t hi = (h_sel[i] < h_sel[j]) ? h_sel[j] : h_sel[i];
            out->p4db_keys[out->n_p4k++] = (6ULL << 56) | ((uint64_t)lo << 16) | (uint64_t)hi;
        }
    }
}

void featurize_batch_v22(
    int32_t n_pairs,
    const uint16_t *p_flat, const int32_t *p_off,
    const uint16_t *h_flat, const int32_t *h_off,
    const uint8_t *labels, const uint8_t *is_bin, const uint8_t *task_ids, int32_t use_cg,
    const uint8_t *tok_to_cls, const uint8_t *idf_q8, const uint8_t *char_shape,
    const uint16_t *lower_id, const uint32_t *prefix4, const int32_t *tok_num,
    const uint64_t *sig_syn, const uint64_t *sig_doc,
    const uint32_t *cg_keys, const uint8_t *cg_vals, uint32_t cg_mask,
    PairFeatV22 *out_pairs
) {
    for (int32_t i = 0; i < n_pairs; i++) {
        int32_t pa = p_off[i], pb = p_off[i + 1];
        int32_t ha = h_off[i], hb = h_off[i + 1];
        featurize_one_pair(
            p_flat + pa, pb - pa, h_flat + ha, hb - ha,
            labels[i], is_bin[i], task_ids[i], use_cg,
            tok_to_cls, idf_q8, char_shape, lower_id, prefix4, tok_num, sig_syn, sig_doc,
            cg_keys, cg_vals, cg_mask, &out_pairs[i]
        );
    }
}

/* ======================================================================================
 * 2. PASS-4D-1A & PASS-4D-1B PURE-INTEGER BOLTZMANN NLI CORE (ZERO FLOATS, ZERO BACKPROP)
 * ====================================================================================== */

typedef struct {
    int16_t *W_ho;      /* [V_low, 3] */
    int16_t *W_po;      /* [V_low, 3] */
    int16_t *W_bo;      /* [V_low, 3] */
    int16_t *W_bgh;     /* [32768, 3] */
    int16_t *W_bgp;     /* [32768, 3] */
    int16_t *W_bgb;     /* [32768, 3] */
    int16_t *W_tgh;     /* [32768, 3] */
    int16_t *W_sub;     /* [32768, 3] */
    int16_t *W_scls;    /* [ 8192, 3] */
    int16_t *W_stier;   /* [   64, 3] */
    int16_t *W_crs;     /* [32768, 3] */
    int16_t *W_g1;      /* [  512, 3] */
    int16_t *W_g2;      /* [  512, 3] */
    int16_t *W_g3;      /* [  256, 3] */
    int16_t *W_g4;      /* [  512, 3] */
    int32_t *bias;      /* [3] */
} NliW16;

typedef struct {
    const int8_t  *W_ho;
    const int8_t  *W_po;
    const int8_t  *W_bo;
    const int8_t  *W_bgh;
    const int8_t  *W_bgp;
    const int8_t  *W_bgb;
    const int8_t  *W_tgh;
    const int8_t  *W_sub;
    const int8_t  *W_scls;
    const int8_t  *W_stier;
    const int8_t  *W_crs;
    const int8_t  *W_g1;
    const int8_t  *W_g2;
    const int8_t  *W_g3;
    const int8_t  *W_g4;
    const int32_t *bias;
} NliW8;

static inline void score_pair_i16(const NliW16 *w, const PairFeatV22 *pf, int32_t mode_flags, int32_t out_sc[3]) {
    int32_t use_bg = mode_flags & 1;
    int32_t use_al = (mode_flags >> 1) & 1;
    int32_t use_cr = (mode_flags >> 2) & 1;

    for (int32_t c = 0; c < 3; c++) {
        int32_t s = w->bias[c]
                  + w->W_g1[(int32_t)pf->glob1 * 3 + c]
                  + w->W_g2[(int32_t)pf->glob2 * 3 + c]
                  + w->W_g3[(int32_t)pf->glob3 * 3 + c]
                  + w->W_g4[(int32_t)pf->glob4 * 3 + c];
        int32_t sho = 0, spo = 0, sbo = 0;
        for (int32_t i = 0; i < pf->n_ho; i++) sho += w->W_ho[(int32_t)pf->h_only[i] * 3 + c];
        for (int32_t i = 0; i < pf->n_po; i++) spo += w->W_po[(int32_t)pf->p_only[i] * 3 + c];
        for (int32_t i = 0; i < pf->n_bo; i++) sbo += w->W_bo[(int32_t)pf->both_tok[i] * 3 + c];
        s += (sho >> 1) + (spo >> 2) + (sbo >> 2);

        if (use_bg) {
            int32_t sbh = 0, sbp = 0, sbb = 0, sth = 0;
            for (int32_t i = 0; i < pf->n_bgh; i++) { uint16_t v = pf->bg_h[i];    int32_t t = w->W_bgh[(int32_t)(v & BG_MASK) * 3 + c]; sbh += (v & 0x8000u) ? -t : t; }
            for (int32_t i = 0; i < pf->n_bgp; i++) { uint16_t v = pf->bg_p[i];    int32_t t = w->W_bgp[(int32_t)(v & BG_MASK) * 3 + c]; sbp += (v & 0x8000u) ? -t : t; }
            for (int32_t i = 0; i < pf->n_bgb; i++) { uint16_t v = pf->bg_both[i]; int32_t t = w->W_bgb[(int32_t)(v & BG_MASK) * 3 + c]; sbb += (v & 0x8000u) ? -t : t; }
            for (int32_t i = 0; i < pf->n_tgh; i++) { uint16_t v = pf->tg_h[i];    int32_t t = w->W_tgh[(int32_t)(v & BG_MASK) * 3 + c]; sth += (v & 0x8000u) ? -t : t; }
            s += (sbh >> 2) + (sbp >> 2) + (sbb >> 2) + (sth >> 2);
        }
        if (use_al) {
            int32_t ssub = 0, scls = 0, st = 0;
            for (int32_t i = 0; i < pf->n_sub; i++) {
                uint16_t v = pf->sub_hash[i];
                int32_t t  = w->W_sub[(int32_t)(v & SUB_MASK) * 3 + c];
                ssub += (v & 0x8000u) ? -t : t;
                scls += w->W_scls[(int32_t)pf->sub_cls_h[i] * 3 + c];
                st   += w->W_stier[(int32_t)pf->sub_tier[i] * 3 + c];
            }
            s += (ssub >> 1) + (scls >> 2) + (st >> 1);
        }
        if (use_cr) {
            int32_t scr = 0;
            for (int32_t i = 0; i < pf->n_crs; i++) { uint16_t v = pf->crs_hash[i]; int32_t t = w->W_crs[(int32_t)(v & CRS_MASK) * 3 + c]; scr += (v & 0x8000u) ? -t : t; }
            s += (scr >> 2);
        }
        out_sc[c] = s;
    }
}

static inline void score_pair_i8(
    const NliW8 *w, const PairFeatV22 *pf, int32_t mode_flags,
    const uint64_t *p4b_hk, const uint32_t *p4b_hv, uint64_t p4b_hm, const int8_t *W_p4b_i8, int32_t use_p4b,
    int32_t out_sc[3]
) {
    int32_t use_bg = mode_flags & 1;
    int32_t use_al = (mode_flags >> 1) & 1;
    int32_t use_cr = (mode_flags >> 2) & 1;

    for (int32_t c = 0; c < 3; c++) {
        int32_t s = w->bias[c]
                  + (((int32_t)w->W_g1[(int32_t)pf->glob1 * 3 + c]) << 2)
                  + (((int32_t)w->W_g2[(int32_t)pf->glob2 * 3 + c]) << 2)
                  + (((int32_t)w->W_g3[(int32_t)pf->glob3 * 3 + c]) << 2)
                  + (((int32_t)w->W_g4[(int32_t)pf->glob4 * 3 + c]) << 2);
        int32_t sho = 0, spo = 0, sbo = 0;
        for (int32_t i = 0; i < pf->n_ho; i++) sho += (int32_t)w->W_ho[(int32_t)pf->h_only[i] * 3 + c];
        for (int32_t i = 0; i < pf->n_po; i++) spo += (int32_t)w->W_po[(int32_t)pf->p_only[i] * 3 + c];
        for (int32_t i = 0; i < pf->n_bo; i++) sbo += (int32_t)w->W_bo[(int32_t)pf->both_tok[i] * 3 + c];
        s += (sho << 1) + spo + sbo;

        if (use_bg) {
            int32_t sbh = 0, sbp = 0, sbb = 0, sth = 0;
            for (int32_t i = 0; i < pf->n_bgh; i++) { uint16_t v = pf->bg_h[i];    int32_t t = (int32_t)w->W_bgh[(int32_t)(v & BG_MASK) * 3 + c]; sbh += (v & 0x8000u) ? -t : t; }
            for (int32_t i = 0; i < pf->n_bgp; i++) { uint16_t v = pf->bg_p[i];    int32_t t = (int32_t)w->W_bgp[(int32_t)(v & BG_MASK) * 3 + c]; sbp += (v & 0x8000u) ? -t : t; }
            for (int32_t i = 0; i < pf->n_bgb; i++) { uint16_t v = pf->bg_both[i]; int32_t t = (int32_t)w->W_bgb[(int32_t)(v & BG_MASK) * 3 + c]; sbb += (v & 0x8000u) ? -t : t; }
            for (int32_t i = 0; i < pf->n_tgh; i++) { uint16_t v = pf->tg_h[i];    int32_t t = (int32_t)w->W_tgh[(int32_t)(v & BG_MASK) * 3 + c]; sth += (v & 0x8000u) ? -t : t; }
            s += sbh + sbp + sbb + sth;
        }
        if (use_al) {
            int32_t ssub = 0, scls = 0, st = 0;
            for (int32_t i = 0; i < pf->n_sub; i++) {
                uint16_t v = pf->sub_hash[i];
                int32_t t  = (int32_t)w->W_sub[(int32_t)(v & SUB_MASK) * 3 + c];
                ssub += (v & 0x8000u) ? -t : t;
                scls += (int32_t)w->W_scls[(int32_t)pf->sub_cls_h[i] * 3 + c];
                st   += (int32_t)w->W_stier[(int32_t)pf->sub_tier[i] * 3 + c];
            }
            s += (ssub << 1) + scls + (st << 1);
        }
        if (use_cr) {
            int32_t scr = 0;
            for (int32_t i = 0; i < pf->n_crs; i++) { uint16_t v = pf->crs_hash[i]; int32_t t = (int32_t)w->W_crs[(int32_t)(v & CRS_MASK) * 3 + c]; scr += (v & 0x8000u) ? -t : t; }
            s += scr;
        }
        out_sc[c] = s;
    }

    if (use_p4b && W_p4b_i8 != NULL && p4b_hm != 0ULL) {
        for (int32_t k = 0; k < pf->n_p4k; k++) {
            int32_t idx = p4db_lookup(p4b_hk, p4b_hv, p4b_hm, pf->p4db_keys[k]);
            if (idx >= 0) {
                for (int32_t c = 0; c < 3; c++) out_sc[c] += (int32_t)W_p4b_i8[idx * 3 + c];
            }
        }
    }
}

void train_epoch_v22_pass4da(
    int32_t n_pairs, const uint32_t *perm, const PairFeatV22 *pairs,
    const int32_t *exp_lut, int32_t lut_len, int32_t mode_flags,
    int16_t *W_ho, int16_t *W_po, int16_t *W_bo,
    int16_t *W_bgh, int16_t *W_bgp, int16_t *W_bgb, int16_t *W_tgh,
    int16_t *W_sub, int16_t *W_scls, int16_t *W_stier, int16_t *W_crs,
    int16_t *W_g1, int16_t *W_g2, int16_t *W_g3, int16_t *W_g4, int32_t *bias,
    int32_t step, int32_t w_clamp, uint64_t seed
) {
    NliW16 w = { W_ho, W_po, W_bo, W_bgh, W_bgp, W_bgb, W_tgh, W_sub, W_scls, W_stier, W_crs, W_g1, W_g2, W_g3, W_g4, bias };
    uint64_t rng = seed ? seed : 22001ULL;
    int32_t use_bg = mode_flags & 1;
    int32_t use_al = (mode_flags >> 1) & 1;
    int32_t use_cr = (mode_flags >> 2) & 1;

    for (int32_t pi = 0; pi < n_pairs; pi++) {
        const PairFeatV22 *pf = &pairs[perm[pi]];
        int32_t sc[3];
        score_pair_i16(&w, pf, mode_flags, sc);

        int32_t  active_c[3], active_sc[3];
        uint32_t probs[3];
        int32_t  n_act = 0;
        if (pf->is_bin) {
            active_c[0] = 0; active_sc[0] = sc[0];
            active_c[1] = 2; active_sc[1] = sc[2];
            n_act = 2;
        } else {
            active_c[0] = 0; active_sc[0] = sc[0];
            active_c[1] = 1; active_sc[1] = sc[1];
            active_c[2] = 2; active_sc[2] = sc[2];
            n_act = 3;
        }
        boltzmann_probs_q16(active_sc, n_act, exp_lut, lut_len, probs);

        for (int32_t a = 0; a < n_act; a++) {
            int32_t c = active_c[a];
            int32_t delta = 0;
            if (c == (int32_t)pf->label) {
                if ((uint32_t)(xorshift64star(&rng) & 65535ULL) < (65536u - probs[a])) delta = step;
            } else {
                if ((uint32_t)(xorshift64star(&rng) & 65535ULL) < probs[a]) delta = -step;
            }
            if (delta == 0) continue;

            int32_t dh = stoch_half(delta, &rng);
            int32_t dq = stoch_half(dh, &rng);
            w.bias[c] = clamp_i32(w.bias[c] + dh, -512, 512);
            int32_t i1 = (int32_t)pf->glob1 * 3 + c; w.W_g1[i1] = clamp_i16(w.W_g1[i1] + delta, -w_clamp, w_clamp);
            int32_t i2 = (int32_t)pf->glob2 * 3 + c; w.W_g2[i2] = clamp_i16(w.W_g2[i2] + delta, -w_clamp, w_clamp);
            int32_t i3 = (int32_t)pf->glob3 * 3 + c; w.W_g3[i3] = clamp_i16(w.W_g3[i3] + delta, -w_clamp, w_clamp);
            int32_t i4 = (int32_t)pf->glob4 * 3 + c; w.W_g4[i4] = clamp_i16(w.W_g4[i4] + delta, -w_clamp, w_clamp);

            for (int32_t i = 0; i < pf->n_ho; i++) {
                int32_t idx = (int32_t)pf->h_only[i] * 3 + c;
                w.W_ho[idx] = clamp_i16(w.W_ho[idx] + delta, -w_clamp, w_clamp);
            }
            if (dh != 0) {
                for (int32_t i = 0; i < pf->n_po; i++) {
                    int32_t idx = (int32_t)pf->p_only[i] * 3 + c;
                    w.W_po[idx] = clamp_i16(w.W_po[idx] + dh, -w_clamp, w_clamp);
                }
                for (int32_t i = 0; i < pf->n_bo; i++) {
                    int32_t idx = (int32_t)pf->both_tok[i] * 3 + c;
                    w.W_bo[idx] = clamp_i16(w.W_bo[idx] + dh, -w_clamp, w_clamp);
                }
            }
            if (use_bg && dh != 0) {
                for (int32_t i = 0; i < pf->n_bgh; i++) {
                    uint16_t v = pf->bg_h[i]; int32_t idx = (int32_t)(v & BG_MASK) * 3 + c;
                    w.W_bgh[idx] = clamp_i16(w.W_bgh[idx] + ((v & 0x8000u) ? -dh : dh), -w_clamp, w_clamp);
                }
                for (int32_t i = 0; i < pf->n_bgp; i++) {
                    uint16_t v = pf->bg_p[i]; int32_t idx = (int32_t)(v & BG_MASK) * 3 + c;
                    w.W_bgp[idx] = clamp_i16(w.W_bgp[idx] + ((v & 0x8000u) ? -dh : dh), -w_clamp, w_clamp);
                }
                for (int32_t i = 0; i < pf->n_bgb; i++) {
                    uint16_t v = pf->bg_both[i]; int32_t idx = (int32_t)(v & BG_MASK) * 3 + c;
                    w.W_bgb[idx] = clamp_i16(w.W_bgb[idx] + ((v & 0x8000u) ? -dh : dh), -w_clamp, w_clamp);
                }
                if (dq != 0) {
                    for (int32_t i = 0; i < pf->n_tgh; i++) {
                        uint16_t v = pf->tg_h[i]; int32_t idx = (int32_t)(v & BG_MASK) * 3 + c;
                        w.W_tgh[idx] = clamp_i16(w.W_tgh[idx] + ((v & 0x8000u) ? -dq : dq), -w_clamp, w_clamp);
                    }
                }
            }
            if (use_al) {
                for (int32_t i = 0; i < pf->n_sub; i++) {
                    uint16_t v = pf->sub_hash[i]; int32_t i_s = (int32_t)(v & SUB_MASK) * 3 + c;
                    w.W_sub[i_s]   = clamp_i16(w.W_sub[i_s] + ((v & 0x8000u) ? -dh : dh), -w_clamp, w_clamp);
                    int32_t i_c = (int32_t)pf->sub_cls_h[i] * 3 + c; w.W_scls[i_c]  = clamp_i16(w.W_scls[i_c] + dh, -w_clamp, w_clamp);
                    int32_t i_t = (int32_t)pf->sub_tier[i] * 3 + c;  w.W_stier[i_t] = clamp_i16(w.W_stier[i_t] + delta, -w_clamp, w_clamp);
                }
            }
            if (use_cr && dq != 0) {
                for (int32_t i = 0; i < pf->n_crs; i++) {
                    uint16_t v = pf->crs_hash[i]; int32_t idx = (int32_t)(v & CRS_MASK) * 3 + c;
                    w.W_crs[idx] = clamp_i16(w.W_crs[idx] + ((v & 0x8000u) ? -dq : dq), -w_clamp, w_clamp);
                }
            }
        }
    }
}

void audit_pass4da_surprise_v22(
    int32_t n_pairs, const PairFeatV22 *pairs,
    const int32_t *exp_lut, int32_t lut_len, const int32_t *log2_q16_lut, int32_t mode_flags,
    const int8_t *W_ho, const int8_t *W_po, const int8_t *W_bo,
    const int8_t *W_bgh, const int8_t *W_bgp, const int8_t *W_bgb, const int8_t *W_tgh,
    const int8_t *W_sub, const int8_t *W_scls, const int8_t *W_stier, const int8_t *W_crs,
    const int8_t *W_g1, const int8_t *W_g2, const int8_t *W_g3, const int8_t *W_g4, const int32_t *bias,
    int32_t *out_surp, uint8_t *out_wrong
) {
    NliW8 w = { W_ho, W_po, W_bo, W_bgh, W_bgp, W_bgb, W_tgh, W_sub, W_scls, W_stier, W_crs, W_g1, W_g2, W_g3, W_g4, bias };
    for (int32_t i = 0; i < n_pairs; i++) {
        const PairFeatV22 *pf = &pairs[i];
        int32_t sc[3];
        score_pair_i8(&w, pf, mode_flags, NULL, NULL, 0ULL, NULL, 0, sc);
        int32_t act_sc[3]; uint32_t probs[3];
        int32_t tgt_pos = 0, n_act = 3, pred = 0;
        if (pf->is_bin) {
            act_sc[0] = sc[0]; act_sc[1] = sc[2]; n_act = 2;
            tgt_pos = (pf->label == 2) ? 1 : 0;
            pred = (sc[2] > sc[0]) ? 2 : 0;
        } else {
            act_sc[0] = sc[0]; act_sc[1] = sc[1]; act_sc[2] = sc[2]; n_act = 3;
            tgt_pos = (int32_t)pf->label;
            pred = (sc[1] > sc[0]) ? 1 : 0;
            if (sc[2] > sc[pred]) pred = 2;
        }
        boltzmann_probs_q16(act_sc, n_act, exp_lut, lut_len, probs);
        uint32_t pt = probs[tgt_pos]; if (pt > 65536u) pt = 65536u;
        out_surp[i]  = log2_q16_lut[pt];
        out_wrong[i] = (pred != (int32_t)pf->label) ? 1u : 0u;
    }
}

void train_epoch_v22_pass4db(
    int32_t n_pairs, const uint32_t *perm, const PairFeatV22 *pairs,
    const int32_t *exp_lut, int32_t lut_len, int32_t mode_flags,
    const int8_t *W_ho, const int8_t *W_po, const int8_t *W_bo,
    const int8_t *W_bgh, const int8_t *W_bgp, const int8_t *W_bgb, const int8_t *W_tgh,
    const int8_t *W_sub, const int8_t *W_scls, const int8_t *W_stier, const int8_t *W_crs,
    const int8_t *W_g1, const int8_t *W_g2, const int8_t *W_g3, const int8_t *W_g4, const int32_t *bias,
    const uint64_t *p4b_hk, const uint32_t *p4b_hv, uint64_t p4b_hm, int16_t *W_p4b,
    int32_t step, int32_t w_clamp, uint64_t seed
) {
    NliW8 w = { W_ho, W_po, W_bo, W_bgh, W_bgp, W_bgb, W_tgh, W_sub, W_scls, W_stier, W_crs, W_g1, W_g2, W_g3, W_g4, bias };
    uint64_t rng = seed ? seed : 22444ULL;

    for (int32_t pi = 0; pi < n_pairs; pi++) {
        const PairFeatV22 *pf = &pairs[perm[pi]];
        int32_t sc[3];
        score_pair_i8(&w, pf, mode_flags, NULL, NULL, 0ULL, NULL, 0, sc);

        int32_t active_idx[MAX_P4DB_K];
        int32_t n_hit = 0;
        for (int32_t k = 0; k < pf->n_p4k; k++) {
            int32_t idx = p4db_lookup(p4b_hk, p4b_hv, p4b_hm, pf->p4db_keys[k]);
            if (idx >= 0) {
                active_idx[n_hit++] = idx;
                for (int32_t c = 0; c < 3; c++) sc[c] += (W_p4b[idx * 3 + c] >> 2);
            }
        }
        if (n_hit == 0) continue;

        int32_t act_c[3], act_sc[3]; uint32_t probs[3];
        int32_t n_act = 0;
        if (pf->is_bin) {
            act_c[0] = 0; act_sc[0] = sc[0]; act_c[1] = 2; act_sc[1] = sc[2]; n_act = 2;
        } else {
            act_c[0] = 0; act_sc[0] = sc[0]; act_c[1] = 1; act_sc[1] = sc[1]; act_c[2] = 2; act_sc[2] = sc[2]; n_act = 3;
        }
        boltzmann_probs_q16(act_sc, n_act, exp_lut, lut_len, probs);

        for (int32_t a = 0; a < n_act; a++) {
            int32_t c = act_c[a];
            int32_t delta = 0;
            if (c == (int32_t)pf->label) {
                if ((uint32_t)(xorshift64star(&rng) & 65535ULL) < (65536u - probs[a])) delta = step;
            } else {
                if ((uint32_t)(xorshift64star(&rng) & 65535ULL) < probs[a]) delta = -step;
            }
            if (delta == 0) continue;
            for (int32_t h = 0; h < n_hit; h++) {
                int32_t wi = active_idx[h] * 3 + c;
                W_p4b[wi] = clamp_i16(W_p4b[wi] + delta, -w_clamp, w_clamp);
            }
        }
    }
}

void eval_batch_v22_int8(
    int32_t n_pairs, const PairFeatV22 *pairs, int32_t mode_flags,
    const int8_t *W_ho, const int8_t *W_po, const int8_t *W_bo,
    const int8_t *W_bgh, const int8_t *W_bgp, const int8_t *W_bgb, const int8_t *W_tgh,
    const int8_t *W_sub, const int8_t *W_scls, const int8_t *W_stier, const int8_t *W_crs,
    const int8_t *W_g1, const int8_t *W_g2, const int8_t *W_g3, const int8_t *W_g4, const int32_t *bias,
    const uint64_t *p4b_hk, const uint32_t *p4b_hv, uint64_t p4b_hm, const int8_t *W_p4b_i8, int32_t use_p4b,
    int32_t *out_scores,
    uint64_t *out_ns
) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    NliW8 w = { W_ho, W_po, W_bo, W_bgh, W_bgp, W_bgb, W_tgh, W_sub, W_scls, W_stier, W_crs, W_g1, W_g2, W_g3, W_g4, bias };
    for (int32_t i = 0; i < n_pairs; i++) {
        score_pair_i8(&w, &pairs[i], mode_flags, p4b_hk, p4b_hv, p4b_hm, W_p4b_i8, use_p4b, &out_scores[i * 3]);
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    *out_ns = (uint64_t)(t1.tv_sec - t0.tv_sec) * 1000000000ULL + (uint64_t)(t1.tv_nsec - t0.tv_nsec);
}

/* ======================================================================================
 * 3. PASS-4D-2 MODULAR QA-POLARITY ADAPTER STRICTLY ATOP FROZEN PASS-4D-1 INT8!
 *    Compact, well-regularized bins (W_ec[16], W_en[16], W_2d[64], W_q0[128]) consuming
 *    ALL THREE frozen NLI scores (sc_E, sc_N, sc_C) -> unlocks Entail vs (Contradict U Neutral)
 *    for BoolQ & CoQA Yes/No with ZERO NLI drift and ZERO WT103 drift!
 * ====================================================================================== */

static inline void qa_nli_bins(const int32_t sc[3], uint8_t q0, uint8_t dom, int32_t *b_ec, int32_t *b_en, int32_t *b_2d, int32_t *b_q0) {
    int32_t dec = clamp_i32((sc[0] - sc[2] + 512) >> 6, 0, 15);
    int32_t den = clamp_i32((sc[0] - sc[1] + 512) >> 6, 0, 15);
    *b_ec = dec;
    *b_en = den;
    *b_2d = ((dec >> 1) << 3) | (den >> 1); /* 0..63 */
    *b_q0 = (((int32_t)(q0 & 63u)) << 1) | (dom & 1u); /* 0..127: compact starter x domain */
}

void train_epoch_v22_qa_adapter(
    int32_t n_pairs, const uint32_t *perm, const PairFeatV22 *pairs,
    const int32_t *nli_sc, const uint8_t *q0_ids, const uint8_t *dom_ids,
    const int32_t *exp_lut, int32_t lut_len,
    int16_t *W_ec,   /* [16, 2] */
    int16_t *W_en,   /* [16, 2] */
    int16_t *W_2d,   /* [64, 2] */
    int16_t *W_q0,   /* [128, 2] */
    int16_t *W_g1,   /* [512, 2] */
    int16_t *W_g2,   /* [512, 2] */
    int16_t *W_g4,   /* [512, 2] */
    int16_t *W_ho,   /* [V_low, 2] */
    int16_t *W_po,   /* [V_low, 2] */
    int16_t *W_bo,   /* [V_low, 2] */
    int16_t *W_bgh,  /* [32768, 2] */
    int16_t *W_stier,/* [64, 2] */
    int32_t *bias,   /* [2] */
    int32_t step, int32_t w_clamp, uint64_t seed
) {
    uint64_t rng = seed ? seed : 22991ULL;
    for (int32_t pi = 0; pi < n_pairs; pi++) {
        uint32_t id = perm[pi];
        const PairFeatV22 *pf = &pairs[id];
        int32_t bec, ben, b2d, bq0;
        qa_nli_bins(&nli_sc[id * 3], q0_ids[id], dom_ids[id], &bec, &ben, &b2d, &bq0);

        int32_t sc[2];
        for (int32_t c = 0; c < 2; c++) {
            int32_t s = bias[c]
                      + (W_ec[bec * 2 + c] >> 1) + (W_en[ben * 2 + c] >> 1)
                      + (W_2d[b2d * 2 + c] >> 2) + (W_q0[bq0 * 2 + c] >> 1)
                      + (W_g1[(int32_t)pf->glob1 * 2 + c] >> 1)
                      + (W_g2[(int32_t)pf->glob2 * 2 + c] >> 1)
                      + (W_g4[(int32_t)pf->glob4 * 2 + c] >> 1);
            int32_t sho = 0, spo = 0, sbo = 0, sbh = 0, st = 0;
            for (int32_t i = 0; i < pf->n_ho;  i++) sho += W_ho[(int32_t)pf->h_only[i] * 2 + c];
            for (int32_t i = 0; i < pf->n_po;  i++) spo += W_po[(int32_t)pf->p_only[i] * 2 + c];
            for (int32_t i = 0; i < pf->n_bo;  i++) sbo += W_bo[(int32_t)pf->both_tok[i] * 2 + c];
            for (int32_t i = 0; i < pf->n_bgh; i++) { uint16_t v = pf->bg_h[i]; int32_t t = W_bgh[(int32_t)(v & BG_MASK) * 2 + c]; sbh += (v & 0x8000u) ? -t : t; }
            for (int32_t i = 0; i < pf->n_sub; i++) st  += W_stier[(int32_t)pf->sub_tier[i] * 2 + c];
            s += (sho >> 2) + (spo >> 2) + (sbo >> 2) + (sbh >> 2) + (st >> 1);
            sc[c] = s;
        }
        uint32_t probs[2];
        boltzmann_probs_q16(sc, 2, exp_lut, lut_len, probs);
        int32_t tgt = (pf->label == 0) ? 0 : 1;

        for (int32_t c = 0; c < 2; c++) {
            int32_t delta = 0;
            if (c == tgt) {
                if ((uint32_t)(xorshift64star(&rng) & 65535ULL) < (65536u - probs[c])) delta = step;
            } else {
                if ((uint32_t)(xorshift64star(&rng) & 65535ULL) < probs[c]) delta = -step;
            }
            if (delta == 0) continue;
            int32_t dh = stoch_half(delta, &rng);
            bias[c] = clamp_i32(bias[c] + dh, -512, 512);
            W_ec[bec * 2 + c]  = clamp_i16(W_ec[bec * 2 + c]  + delta, -w_clamp, w_clamp);
            W_en[ben * 2 + c]  = clamp_i16(W_en[ben * 2 + c]  + delta, -w_clamp, w_clamp);
            W_2d[b2d * 2 + c]  = clamp_i16(W_2d[b2d * 2 + c]  + dh,    -w_clamp, w_clamp);
            W_q0[bq0 * 2 + c]  = clamp_i16(W_q0[bq0 * 2 + c]  + delta, -w_clamp, w_clamp);
            if (dh != 0) {
                W_g1[(int32_t)pf->glob1 * 2 + c] = clamp_i16(W_g1[(int32_t)pf->glob1 * 2 + c] + dh, -w_clamp, w_clamp);
                W_g2[(int32_t)pf->glob2 * 2 + c] = clamp_i16(W_g2[(int32_t)pf->glob2 * 2 + c] + dh, -w_clamp, w_clamp);
                W_g4[(int32_t)pf->glob4 * 2 + c] = clamp_i16(W_g4[(int32_t)pf->glob4 * 2 + c] + dh, -w_clamp, w_clamp);
                for (int32_t i = 0; i < pf->n_ho;  i++) { int32_t ix = (int32_t)pf->h_only[i] * 2 + c;   W_ho[ix]    = clamp_i16(W_ho[ix] + dh, -w_clamp, w_clamp); }
                for (int32_t i = 0; i < pf->n_po;  i++) { int32_t ix = (int32_t)pf->p_only[i] * 2 + c;   W_po[ix]    = clamp_i16(W_po[ix] + dh, -w_clamp, w_clamp); }
                for (int32_t i = 0; i < pf->n_bo;  i++) { int32_t ix = (int32_t)pf->both_tok[i] * 2 + c; W_bo[ix]    = clamp_i16(W_bo[ix] + dh, -w_clamp, w_clamp); }
                for (int32_t i = 0; i < pf->n_bgh; i++) { uint16_t v = pf->bg_h[i]; int32_t ix = (int32_t)(v & BG_MASK) * 2 + c; W_bgh[ix] = clamp_i16(W_bgh[ix] + ((v & 0x8000u) ? -dh : dh), -w_clamp, w_clamp); }
                for (int32_t i = 0; i < pf->n_sub; i++) { int32_t ix = (int32_t)pf->sub_tier[i] * 2 + c; W_stier[ix] = clamp_i16(W_stier[ix] + delta, -w_clamp, w_clamp); }
            }
        }
    }
}

void eval_batch_v22_qa_adapter_int8(
    int32_t n_pairs, const PairFeatV22 *pairs,
    const int32_t *nli_sc, const uint8_t *q0_ids, const uint8_t *dom_ids,
    const int8_t *W_ec, const int8_t *W_en, const int8_t *W_2d, const int8_t *W_q0,
    const int8_t *W_g1, const int8_t *W_g2, const int8_t *W_g4,
    const int8_t *W_ho, const int8_t *W_po, const int8_t *W_bo, const int8_t *W_bgh, const int8_t *W_stier,
    const int32_t *bias,
    int32_t *out_sc2,
    uint64_t *out_ns
) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    for (int32_t id = 0; id < n_pairs; id++) {
        const PairFeatV22 *pf = &pairs[id];
        int32_t bec, ben, b2d, bq0;
        qa_nli_bins(&nli_sc[id * 3], q0_ids[id], dom_ids[id], &bec, &ben, &b2d, &bq0);
        for (int32_t c = 0; c < 2; c++) {
            int32_t s = bias[c]
                      + (((int32_t)W_ec[bec * 2 + c]) << 1)
                      + (((int32_t)W_en[ben * 2 + c]) << 1)
                      + ((int32_t)W_2d[b2d * 2 + c])
                      + (((int32_t)W_q0[bq0 * 2 + c]) << 1)
                      + (((int32_t)W_g1[(int32_t)pf->glob1 * 2 + c]) << 1)
                      + (((int32_t)W_g2[(int32_t)pf->glob2 * 2 + c]) << 1)
                      + (((int32_t)W_g4[(int32_t)pf->glob4 * 2 + c]) << 1);
            int32_t sho = 0, spo = 0, sbo = 0, sbh = 0, st = 0;
            for (int32_t i = 0; i < pf->n_ho;  i++) sho += (int32_t)W_ho[(int32_t)pf->h_only[i] * 2 + c];
            for (int32_t i = 0; i < pf->n_po;  i++) spo += (int32_t)W_po[(int32_t)pf->p_only[i] * 2 + c];
            for (int32_t i = 0; i < pf->n_bo;  i++) sbo += (int32_t)W_bo[(int32_t)pf->both_tok[i] * 2 + c];
            for (int32_t i = 0; i < pf->n_bgh; i++) { uint16_t v = pf->bg_h[i]; int32_t t = (int32_t)W_bgh[(int32_t)(v & BG_MASK) * 2 + c]; sbh += (v & 0x8000u) ? -t : t; }
            for (int32_t i = 0; i < pf->n_sub; i++) st  += (int32_t)W_stier[(int32_t)pf->sub_tier[i] * 2 + c];
            s += sho + spo + sbo + sbh + (st << 1);
            out_sc2[id * 2 + c] = s;
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    *out_ns = (uint64_t)(t1.tv_sec - t0.tv_sec) * 1000000000ULL + (uint64_t)(t1.tv_nsec - t0.tv_nsec);
}
