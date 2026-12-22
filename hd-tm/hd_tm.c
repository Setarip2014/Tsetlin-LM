/*
 * hd_tm.c — Pure-Integer, Pure-Tsetlin High-Dimensional Language Model (HD-TM v0)
 *
 * Hard invariants:
 *   - Zero FP arithmetic anywhere in this file.
 *   - Pure Tsetlin TA state counters in [-127, +127] (>= 0 INCLUDE, < 0 EXCLUDE)
 *     updated strictly via stochastic Type I / Type II / non-firing feedback.
 *   - Dense int4 node-to-clause vote weights W[511][512] packed 2 weights/byte
 *     in [-7, +7], updated strictly via local +1/-1 agreement steps.
 *   - Learned footprint = 512*64 (32,768 B) + 511*256 (130,816 B) = 163,584 B
 *     (~160 KiB), strictly invariant across D in {256, 1024, 2048, 4096}.
 *   - Exact cross-entropy scoring: pq = (y == 1) ? q : (4096 - q).
 *   - Bit-exact determinism from fixed 64-bit seed.
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "hd_luts.h"

#define VOCAB_SIZE   512
#define TREE_DEPTH   9
#define NUM_NODES    511
#define NUM_CLAUSES  512
#define CLAUSE_L     32
#define THRESH_T     64
#define MAX_DIM      4096

/* ---------- Deterministic PRNGs ---------- */

static inline uint64_t splitmix64_next(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint64_t xorshift64star(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 0x2545F4914F6CDD1DULL;
}

/* 8-bit bitmask -> 8 byte lane flags (0x00 or 0x01) for branchless 32-TA updates */
static uint64_t BIT_UNPACK8[256];

static void init_bit_unpack8(void) {
    for (int m = 0; m < 256; m++) {
        uint64_t v = 0ULL;
        for (int b = 0; b < 8; b++) {
            if ((m >> b) & 1) v |= (1ULL << (b * 8));
        }
        BIT_UNPACK8[m] = v;
    }
}

static inline void unpack32_to_bytes(uint32_t mask, uint8_t out[32]) {
    uint64_t w0 = BIT_UNPACK8[mask & 0xFFU];
    uint64_t w1 = BIT_UNPACK8[(mask >> 8) & 0xFFU];
    uint64_t w2 = BIT_UNPACK8[(mask >> 16) & 0xFFU];
    uint64_t w3 = BIT_UNPACK8[(mask >> 24) & 0xFFU];
    memcpy(out + 0,  &w0, 8);
    memcpy(out + 8,  &w1, 8);
    memcpy(out + 16, &w2, 8);
    memcpy(out + 24, &w3, 8);
}

/* ---------- Tree Structure ---------- */

typedef struct {
    uint16_t path_nodes[VOCAB_SIZE][TREE_DEPTH];
    uint8_t  path_bits[VOCAB_SIZE][TREE_DEPTH];
    int32_t  child_l[NUM_NODES];
    int32_t  child_r[NUM_NODES];
} SemFreqTree;

static int load_tree(const char *path, SemFreqTree *tr) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open tree file %s\n", path);
        return -1;
    }
    uint32_t hdr[3];
    if (fread(hdr, sizeof(uint32_t), 3, f) != 3) {
        fclose(f);
        return -1;
    }
    if (hdr[0] != 0x54524539U || hdr[1] != VOCAB_SIZE || hdr[2] != TREE_DEPTH) {
        fprintf(stderr, "ERROR: invalid tree header\n");
        fclose(f);
        return -1;
    }
    if (fread(tr->path_nodes, sizeof(uint16_t), VOCAB_SIZE * TREE_DEPTH, f) != VOCAB_SIZE * TREE_DEPTH ||
        fread(tr->path_bits,  sizeof(uint8_t),  VOCAB_SIZE * TREE_DEPTH, f) != VOCAB_SIZE * TREE_DEPTH ||
        fread(tr->child_l,    sizeof(int32_t),  NUM_NODES, f) != NUM_NODES ||
        fread(tr->child_r,    sizeof(int32_t),  NUM_NODES, f) != NUM_NODES) {
        fclose(f);
        return -1;
    }
    fclose(f);
    return 0;
}

static uint16_t *load_u16_tokens(const char *path, size_t max_toks, size_t *out_n) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open token file %s\n", path);
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz <= 0 || (sz & 1L) != 0) {
        fclose(f);
        return NULL;
    }
    rewind(f);
    size_t n = (size_t)sz / sizeof(uint16_t);
    if (max_toks > 0 && n > max_toks) n = max_toks;
    uint16_t *buf = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!buf) {
        fclose(f);
        return NULL;
    }
    if (fread(buf, sizeof(uint16_t), n, f) != n) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_n = n;
    return buf;
}

/* ---------- Model State & Config ---------- */

typedef struct {
    int dim;           /* D in {256, 1024, 2048, 4096} */
    int tol;           /* Soft-AND mismatch tolerance in {0, 1, 2} */
    int decay_sh;      /* Single-scale decay shift (default 2) */
    int multi_scale;   /* 0 = single-scale, 1 = half fast(1) + half slow(4) */
    int sig_mode;      /* 0 = div16, 1 = div12, 2 = div20 */
    int vote_mode;     /* 0 = (vote * vscale) / max(1, nfires + vreg), 1 = vote >> vshift */
    int vscale;        /* Default 8 */
    int vreg;          /* Default 0 */
    int vshift;        /* Default 3 (used when vote_mode == 1) */
    int k_mem;         /* Type I excluded matching literal mem prob = 2^-k_mem (default 2 -> 1/4) */
    int k_fgt;         /* Type I mismatch literal forget prob = 2^-k_fgt (default 1 -> 1/2) */
    int k_t2;          /* Type II excluded 0-literal inc prob = 2^-k_t2 (default 2 -> 1/4) */
    int k_nf;          /* !fires weaken prob = 2^-k_nf (default 2 -> 1/4) */
    int w_shift;       /* Extra right shift on W+TA outer p_upd gate (default 0) */
    int ta_shift;      /* Extra stochastic 2^-ta_shift gate on TA step rate (default 0) */
    int max_lit;       /* Optional max active literals per clause (default 32 = unlimited) */
    int eos_id;        /* Story boundary token ID (default 2, -1 disables reset) */
    int epochs;
    size_t train_tokens;
    uint64_t seed;
    int eval_untrained;
    int bench_decode_k; /* If > 0, populate k random literals/clause before decode benchmark */
} Config;

typedef struct {
    /* Deterministic startup RAM tables (NOT counted as learned parameters) */
    uint64_t *hv_bits;                      /* [VOCAB_SIZE * (D / 64)] */
    int8_t   *hv_sgn;                       /* [VOCAB_SIZE * D], values +16 / -16 */
    uint16_t  clause_idx[NUM_CLAUSES][CLAUSE_L]; /* Sparse L=32 covered indices in [0, D-1] */

    /* Learned parameters: EXACTLY 32,768 + 130,816 = 163,584 bytes for all D */
    int8_t   ta_pos[NUM_CLAUSES][CLAUSE_L] __attribute__((aligned(32))); /* 16,384 B */
    int8_t   ta_neg[NUM_CLAUSES][CLAUSE_L] __attribute__((aligned(32))); /* 16,384 B */
    uint8_t  w_pack[NUM_NODES][NUM_CLAUSES / 2]; /* 130,816 B, 2 int4 weights/byte */

    /* Derived caches synced strictly with ta_pos / ta_neg (zero extra learned state) */
    uint32_t inc_pos[NUM_CLAUSES];
    uint32_t inc_neg[NUM_CLAUSES];
    uint16_t act_lit[NUM_CLAUSES][CLAUSE_L]; /* packed (bit_idx << 1) | want_bit */
    uint8_t  n_act[NUM_CLAUSES];

    /* Runtime context state */
    int16_t  acc[MAX_DIM] __attribute__((aligned(32)));
    uint64_t x_hd[MAX_DIM / 64];
    uint8_t  x_bit[MAX_DIM] __attribute__((aligned(32)));
    int      rot;
} HDModel;

/* ---------- Helpers for Packed int4 Weights [-7, +7] ---------- */

static inline int get_w(const HDModel *m, int node, int clause) {
    uint8_t byte = m->w_pack[node][clause >> 1];
    int nib = (clause & 1) ? (int)(byte >> 4) : (int)(byte & 0x0FU);
    return nib - 8;
}

static inline void set_w(HDModel *m, int node, int clause, int val) {
    if (val < -7) val = -7;
    if (val > 7) val = 7;
    uint8_t nib = (uint8_t)(val + 8);
    uint8_t *p = &m->w_pack[node][clause >> 1];
    if (clause & 1) {
        *p = (uint8_t)((*p & 0x0FU) | (nib << 4));
    } else {
        *p = (uint8_t)((*p & 0xF0U) | nib);
    }
}

static inline uint16_t sigl_lut(int vv, int sig_mode) {
    int idx = vv + 64;
    if (idx < 0) idx = 0;
    if (idx > 128) idx = 128;
    if (sig_mode == 1) return SIG_LUT_12[idx];
    if (sig_mode == 2) return SIG_LUT_20[idx];
    if (sig_mode == 3) return SIG_LUT_24[idx];
    if (sig_mode == 4) return SIG_LUT_28[idx];
    return SIG_LUT_16[idx];
}

static inline int scale_vote(int vote, int nfires, const Config *cfg) {
    int vv;
    if (cfg->vote_mode == 1) {
        vv = vote >> cfg->vshift;
    } else {
        int denom = nfires + cfg->vreg;
        if (denom < 1) denom = 1;
        vv = (vote * cfg->vscale) / denom;
    }
    if (vv < -THRESH_T) vv = -THRESH_T;
    if (vv > THRESH_T) vv = THRESH_T;
    return vv;
}

static inline void rebuild_act_lit(HDModel *m, int c) {
    uint32_t ip = m->inc_pos[c];
    uint32_t in = m->inc_neg[c];
    uint32_t active = ip | in;
    int k = 0;
    while (active) {
        int l = __builtin_ctz(active);
        active &= active - 1U;
        uint16_t bit_idx = m->clause_idx[c][l];
        uint16_t want = (uint16_t)((ip >> l) & 1U);
        m->act_lit[c][k++] = (uint16_t)((bit_idx << 1) | want);
    }
    m->n_act[c] = (uint8_t)k;
}

/* ---------- Initialization ---------- */

static void sort_u16_32(uint16_t *a) {
    for (int i = 1; i < CLAUSE_L; i++) {
        uint16_t key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) {
            a[j + 1] = a[j];
            j--;
        }
        a[j + 1] = key;
    }
}

static void model_init(HDModel *m, const Config *cfg) {
    int D = cfg->dim;
    int words = D >> 6;
    m->hv_bits = (uint64_t *)malloc((size_t)VOCAB_SIZE * (size_t)words * sizeof(uint64_t));
    m->hv_sgn  = (int8_t *)malloc((size_t)VOCAB_SIZE * (size_t)D * sizeof(int8_t));
    if (!m->hv_bits || !m->hv_sgn) {
        fprintf(stderr, "ERROR: OOM allocating hypervectors\n");
        exit(1);
    }

    /* Deterministic token hypervectors via SplitMix64 */
    uint64_t hv_st = cfg->seed ^ 0xA5A5A5A55A5A5A5AULL;
    for (int v = 0; v < VOCAB_SIZE; v++) {
        uint64_t *wb = m->hv_bits + (size_t)v * (size_t)words;
        int8_t   *sb = m->hv_sgn  + (size_t)v * (size_t)D;
        for (int w = 0; w < words; w++) {
            uint64_t bits = splitmix64_next(&hv_st);
            wb[w] = bits;
            for (int b = 0; b < 64; b++) {
                sb[(w << 6) + b] = ((bits >> b) & 1ULL) ? (int8_t)16 : (int8_t)-16;
            }
        }
    }

    /* Deterministic sparse L=32 distinct bit coverage per clause via SplitMix64 */
    uint64_t cov_st = cfg->seed ^ 0x3C6EF372FE94F82BULL;
    uint32_t mask = (uint32_t)(D - 1);
    for (int c = 0; c < NUM_CLAUSES; c++) {
        for (int l = 0; l < CLAUSE_L; l++) {
            uint16_t cand;
            for (;;) {
                cand = (uint16_t)(splitmix64_next(&cov_st) & mask);
                int dup = 0;
                for (int j = 0; j < l; j++) {
                    if (m->clause_idx[c][j] == cand) {
                        dup = 1;
                        break;
                    }
                }
                if (!dup) break;
            }
            m->clause_idx[c][l] = cand;
        }
        sort_u16_32(m->clause_idx[c]);
    }

    /* Learned TA states initialized at -1 (EXCLUDE boundary) */
    memset(m->ta_pos, (int)(int8_t)-1, sizeof(m->ta_pos));
    memset(m->ta_neg, (int)(int8_t)-1, sizeof(m->ta_neg));
    memset(m->inc_pos, 0, sizeof(m->inc_pos));
    memset(m->inc_neg, 0, sizeof(m->inc_neg));
    memset(m->n_act, 0, sizeof(m->n_act));

    /* Learned int4 weights initialized to 0 (encoded as nibble 8 -> 0x88 per byte) */
    memset(m->w_pack, 0x88, sizeof(m->w_pack));

    /* Context zeroed */
    memset(m->acc, 0, sizeof(m->acc));
    memset(m->x_hd, 0, sizeof(m->x_hd));
    memset(m->x_bit, 0, sizeof(m->x_bit));
    m->rot = 0;
}

static void model_free(HDModel *m) {
    free(m->hv_bits);
    free(m->hv_sgn);
}

static void model_reset_ctx(HDModel *m, int D) {
    memset(m->acc, 0, (size_t)D * sizeof(int16_t));
    memset(m->x_bit, 0, (size_t)D * sizeof(uint8_t));
    memset(m->x_hd, 0, (size_t)(D >> 6) * sizeof(uint64_t));
    m->rot = 0;
}

/* ---------- O(1) Cyclic Permutation + Leaky Integer Bundling ---------- */

static inline void bundle_segment(
    int16_t * __restrict acc_ptr,
    const int8_t * __restrict hs_ptr,
    uint8_t * __restrict xb_ptr,
    int len,
    int decay_sh
) {
    for (int i = 0; i < len; i++) {
        int16_t a = acc_ptr[i];
        a = (int16_t)(a - (a >> decay_sh) + (int16_t)hs_ptr[i]);
        acc_ptr[i] = a;
        xb_ptr[i] = (uint8_t)(a >= 0);
    }
}

static inline void bundle_token(HDModel *m, uint16_t tok, const Config *cfg) {
    int D = cfg->dim;
    if (cfg->eos_id >= 0 && (int)tok == cfg->eos_id) {
        memset(m->acc, 0, (size_t)D * sizeof(int16_t));
        m->rot = 0;
    }
    const int8_t *hs = m->hv_sgn + (size_t)tok * (size_t)D;

    if (!cfg->multi_scale) {
        int rot = (m->rot + 1) & (D - 1);
        m->rot = rot;
        int tail = D - rot;
        bundle_segment(m->acc + rot, hs,        m->x_bit,        tail, cfg->decay_sh);
        bundle_segment(m->acc,       hs + tail, m->x_bit + tail, rot,  cfg->decay_sh);
    } else {
        /* Independent D/2 rings so fast(decay_sh=1) and slow(decay_sh=4) never mix */
        int H = D >> 1;
        int rot = (m->rot + 1) & (H - 1);
        m->rot = rot;
        int tail = H - rot;
        bundle_segment(m->acc + rot,     hs,            m->x_bit,            tail, 1);
        bundle_segment(m->acc,           hs + tail,     m->x_bit + tail,     rot,  1);
        bundle_segment(m->acc + H + rot, hs + H,        m->x_bit + H,        tail, 4);
        bundle_segment(m->acc + H,       hs + H + tail, m->x_bit + H + tail, rot,  4);
    }
}

/* ---------- Fast Compact Sparse Coalesced Clause Evaluation ---------- */

static inline int eval_clauses(
    const HDModel *m,
    int tol,
    uint16_t * __restrict fired,
    uint16_t * __restrict unfired,
    int *out_nunfired
) {
    const uint8_t * __restrict xb = m->x_bit;
    int nf = 0;
    int nu = 0;
    for (int c = 0; c < NUM_CLAUSES; c++) {
        int na = (int)m->n_act[c];
        const uint16_t * __restrict al = m->act_lit[c];
        int mism = 0;
        for (int j = 0; j < na; j++) {
            uint16_t e = al[j];
            mism += (int)(xb[e >> 1] ^ (uint8_t)(e & 1U));
        }
        if (mism <= tol) {
            fired[nf++] = (uint16_t)c;
        } else if (unfired) {
            unfired[nu++] = (uint16_t)c;
        }
    }
    if (out_nunfired) *out_nunfired = nu;
    return nf;
}

/* ---------- Branchless Pure-Integer Stochastic TA Feedback ---------- */

static inline uint32_t rand_mask_pow2(uint64_t *rng, int k) {
    if (k <= 0) return 0xFFFFFFFFU;
    if (k == 1) return (uint32_t)xorshift64star(rng);
    if (k == 2) {
        uint64_t r = xorshift64star(rng);
        return (uint32_t)(r & (r >> 32));
    }
    uint64_t r1 = xorshift64star(rng);
    uint32_t m = (uint32_t)(r1 & (r1 >> 32));
    for (int i = 2; i < k; i++) {
        m &= (uint32_t)xorshift64star(rng);
    }
    return m;
}

static inline uint32_t gather_clause_bits(const HDModel *m, int c) {
    const uint16_t * __restrict idx = m->clause_idx[c];
    const uint8_t  * __restrict xb  = m->x_bit;
    uint32_t bits = 0U;
    for (int l = 0; l < CLAUSE_L; l++) {
        bits |= ((uint32_t)xb[idx[l]]) << l;
    }
    return bits;
}

/* Branchless 32-lane saturating int8_t delta update */
static inline uint32_t apply_ta_delta(int8_t * __restrict ta, uint32_t inc_m, uint32_t dec_m) {
    uint8_t ib[32] __attribute__((aligned(32)));
    uint8_t db[32] __attribute__((aligned(32)));
    unpack32_to_bytes(inc_m, ib);
    unpack32_to_bytes(dec_m, db);
    for (int l = 0; l < 32; l++) {
        int v = (int)ta[l] + (int)ib[l] - (int)db[l];
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        ta[l] = (int8_t)v;
    }
    uint32_t new_inc = 0U;
    for (int l = 0; l < 32; l++) {
        new_inc |= ((uint32_t)(ta[l] >= 0)) << l;
    }
    return new_inc;
}

/* Type I feedback (clause fired & agreed with target branch dir) */
static inline void ta_type1(HDModel *m, int c, uint32_t cbits, const Config *cfg, uint64_t *rng) {
    uint32_t ip = m->inc_pos[c];
    uint32_t in = m->inc_neg[c];

    uint64_t r_ret = xorshift64star(rng);
    uint32_t m_ret = (uint32_t)(r_ret | (r_ret >> 32)); /* 3/4 retention for active matching */
    uint32_t m_mem = ((int)m->n_act[c] < cfg->max_lit) ? rand_mask_pow2(rng, cfg->k_mem) : 0U;
    uint32_t m_fgt = rand_mask_pow2(rng, cfg->k_fgt);

    uint32_t both_exc = (~ip) & (~in);
    uint32_t pos_inc = cbits & ((ip & m_ret) | (both_exc & m_mem));
    uint32_t pos_dec = (~cbits) & m_fgt;
    uint32_t neg_inc = (~cbits) & ((in & m_ret) | (both_exc & m_mem));
    uint32_t neg_dec = cbits & m_fgt;

    uint32_t new_ip = (pos_inc | pos_dec) ? apply_ta_delta(m->ta_pos[c], pos_inc, pos_dec) : ip;
    uint32_t new_in = (neg_inc | neg_dec) ? apply_ta_delta(m->ta_neg[c], neg_inc, neg_dec) : in;

    if (new_ip != ip || new_in != in) {
        m->inc_pos[c] = new_ip;
        m->inc_neg[c] = new_in;
        rebuild_act_lit(m, c);
    }
}

/* Type II feedback (clause fired & disagreed with target branch dir) */
static inline void ta_type2(HDModel *m, int c, uint32_t cbits, const Config *cfg, uint64_t *rng) {
    if ((int)m->n_act[c] >= cfg->max_lit) return;
    uint32_t ip = m->inc_pos[c];
    uint32_t in = m->inc_neg[c];
    uint32_t m_t2 = rand_mask_pow2(rng, cfg->k_t2);
    uint32_t both_exc = (~ip) & (~in) & m_t2;

    uint32_t pos_inc = (~cbits) & both_exc;
    uint32_t neg_inc = cbits & both_exc;

    uint32_t new_ip = pos_inc ? apply_ta_delta(m->ta_pos[c], pos_inc, 0U) : ip;
    uint32_t new_in = neg_inc ? apply_ta_delta(m->ta_neg[c], neg_inc, 0U) : in;

    if (new_ip != ip || new_in != in) {
        m->inc_pos[c] = new_ip;
        m->inc_neg[c] = new_in;
        rebuild_act_lit(m, c);
    }
}

/* !fires TA weakening (called only after 1/8 extra gate) */
static inline void ta_weaken_unfired(HDModel *m, int c, const Config *cfg, uint64_t *rng) {
    uint32_t ip = m->inc_pos[c];
    uint32_t in = m->inc_neg[c];
    uint32_t m_p = rand_mask_pow2(rng, cfg->k_nf);
    uint32_t m_n = rand_mask_pow2(rng, cfg->k_nf);

    uint32_t new_ip = m_p ? apply_ta_delta(m->ta_pos[c], 0U, m_p) : ip;
    uint32_t new_in = m_n ? apply_ta_delta(m->ta_neg[c], 0U, m_n) : in;

    if (new_ip != ip || new_in != in) {
        m->inc_pos[c] = new_ip;
        m->inc_neg[c] = new_in;
        rebuild_act_lit(m, c);
    }
}

/* ---------- Training Loop ---------- */

static void train_epoch(
    HDModel *m,
    const SemFreqTree *tr,
    const uint16_t *tokens,
    size_t n_toks,
    const Config *cfg,
    uint64_t *rng
) {
    if (n_toks < 2) return;
    model_reset_ctx(m, cfg->dim);
    bundle_token(m, tokens[0], cfg);

    uint16_t fired[NUM_CLAUSES];
    uint16_t unfired[NUM_CLAUSES];
    uint32_t cbits_cache[NUM_CLAUSES];
    uint8_t  cbits_valid[NUM_CLAUSES];

    const uint64_t gate_mask_fire   = (uint64_t)((2 * THRESH_T) << cfg->w_shift) - 1ULL;
    const uint64_t ta_gate_mask     = (cfg->ta_shift > 0) ? ((1ULL << cfg->ta_shift) - 1ULL) : 0ULL;
    const uint64_t gate_mask_unfire = (uint64_t)((2 * THRESH_T * 8) << (cfg->w_shift + cfg->ta_shift)) - 1ULL;

    for (size_t t = 1; t < n_toks; t++) {
        uint16_t tgt = tokens[t];
        int nunfired = 0;
        int nfires = eval_clauses(m, cfg->tol, fired, unfired, &nunfired);

        for (int i = 0; i < nfires; i++) {
            cbits_valid[fired[i]] = 0;
        }

        const uint16_t *pnodes = tr->path_nodes[tgt];
        const uint8_t  *pbits  = tr->path_bits[tgt];

        for (int d = 0; d < TREE_DEPTH; d++) {
            int node = (int)pnodes[d];
            int y    = (int)pbits[d];
            int dir  = y ? 1 : -1;

            int vote = 0;
            const uint8_t *wrow = m->w_pack[node];
            for (int i = 0; i < nfires; i++) {
                int c = (int)fired[i];
                uint8_t byte = wrow[c >> 1];
                int nib = (c & 1) ? (int)(byte >> 4) : (int)(byte & 0x0FU);
                vote += (nib - 8);
            }

            int vv = scale_vote(vote, nfires, cfg);
            int p_upd = (y == 1) ? (THRESH_T - vv) : (THRESH_T + vv);
            if (p_upd <= 0) continue;

            /* 1. Update firing clauses */
            for (int i = 0; i < nfires; i++) {
                uint64_t rg = xorshift64star(rng);
                if ((rg & gate_mask_fire) >= (uint64_t)p_upd) continue;
                int c = (int)fired[i];
                int w = get_w(m, node, c);
                if (w == 0) {
                    set_w(m, node, c, dir);
                } else if ((w > 0 && dir > 0) || (w < 0 && dir < 0)) {
                    set_w(m, node, c, w + dir);
                    if (ta_gate_mask == 0ULL || (((rg >> 24) & ta_gate_mask) == 0ULL)) {
                        if (!cbits_valid[c]) {
                            cbits_cache[c] = gather_clause_bits(m, c);
                            cbits_valid[c] = 1;
                        }
                        ta_type1(m, c, cbits_cache[c], cfg, rng);
                    }
                } else {
                    set_w(m, node, c, w + dir);
                    if (ta_gate_mask == 0ULL || (((rg >> 24) & ta_gate_mask) == 0ULL)) {
                        if (!cbits_valid[c]) {
                            cbits_cache[c] = gather_clause_bits(m, c);
                            cbits_valid[c] = 1;
                        }
                        ta_type2(m, c, cbits_cache[c], cfg, rng);
                    }
                }
            }

            /* 2. !fires TA weakening with extra 1/8 gate (no change to W) */
            if (cfg->w_shift == 0 && cfg->ta_shift == 0) {
                int i = 0;
                while (i + 6 <= nunfired) {
                    uint64_t r = xorshift64star(rng);
                    if ((r & 1023ULL) < (uint64_t)p_upd) ta_weaken_unfired(m, (int)unfired[i],     cfg, rng);
                    if (((r >> 10) & 1023ULL) < (uint64_t)p_upd) ta_weaken_unfired(m, (int)unfired[i + 1], cfg, rng);
                    if (((r >> 20) & 1023ULL) < (uint64_t)p_upd) ta_weaken_unfired(m, (int)unfired[i + 2], cfg, rng);
                    if (((r >> 30) & 1023ULL) < (uint64_t)p_upd) ta_weaken_unfired(m, (int)unfired[i + 3], cfg, rng);
                    if (((r >> 40) & 1023ULL) < (uint64_t)p_upd) ta_weaken_unfired(m, (int)unfired[i + 4], cfg, rng);
                    if (((r >> 50) & 1023ULL) < (uint64_t)p_upd) ta_weaken_unfired(m, (int)unfired[i + 5], cfg, rng);
                    i += 6;
                }
                while (i < nunfired) {
                    if ((xorshift64star(rng) & 1023ULL) < (uint64_t)p_upd) {
                        ta_weaken_unfired(m, (int)unfired[i], cfg, rng);
                    }
                    i++;
                }
            } else {
                int i = 0;
                /* Pack 4 draws of up to 16 bits per xorshift64* when gate_mask_unfire < 65536 */
                if (gate_mask_unfire < 65536ULL) {
                    while (i + 4 <= nunfired) {
                        uint64_t r = xorshift64star(rng);
                        if ((r & gate_mask_unfire) < (uint64_t)p_upd) ta_weaken_unfired(m, (int)unfired[i],     cfg, rng);
                        if (((r >> 16) & gate_mask_unfire) < (uint64_t)p_upd) ta_weaken_unfired(m, (int)unfired[i + 1], cfg, rng);
                        if (((r >> 32) & gate_mask_unfire) < (uint64_t)p_upd) ta_weaken_unfired(m, (int)unfired[i + 2], cfg, rng);
                        if (((r >> 48) & gate_mask_unfire) < (uint64_t)p_upd) ta_weaken_unfired(m, (int)unfired[i + 3], cfg, rng);
                        i += 4;
                    }
                }
                while (i < nunfired) {
                    if ((xorshift64star(rng) & gate_mask_unfire) < (uint64_t)p_upd) {
                        ta_weaken_unfired(m, (int)unfired[i], cfg, rng);
                    }
                    i++;
                }
            }
        }

        bundle_token(m, tgt, cfg);
    }
}

/* ---------- Exact Cross-Entropy Evaluation Stream ---------- */

typedef struct {
    uint64_t loss_q32;
    uint64_t pred_tokens;
    uint64_t fire_sum;
    uint64_t decode_ns;
} EvalResult;

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static EvalResult eval_stream(
    HDModel *m,
    const SemFreqTree *tr,
    const uint16_t *tokens,
    size_t n_toks,
    const Config *cfg
) {
    EvalResult res;
    res.loss_q32 = 0ULL;
    res.pred_tokens = (n_toks > 1) ? (uint64_t)(n_toks - 1) : 0ULL;
    res.fire_sum = 0ULL;
    res.decode_ns = 0ULL;
    if (n_toks < 2) return res;

    model_reset_ctx(m, cfg->dim);
    bundle_token(m, tokens[0], cfg);

    uint16_t fired[NUM_CLAUSES];
    uint64_t t0 = now_ns();

    for (size_t t = 1; t < n_toks; t++) {
        uint16_t tgt = tokens[t];
        int nfires = eval_clauses(m, cfg->tol, fired, NULL, NULL);
        res.fire_sum += (uint64_t)nfires;

        const uint16_t *pnodes = tr->path_nodes[tgt];
        const uint8_t  *pbits  = tr->path_bits[tgt];

        for (int d = 0; d < TREE_DEPTH; d++) {
            int node = (int)pnodes[d];
            int y    = (int)pbits[d];

            int vote = 0;
            const uint8_t *wrow = m->w_pack[node];
            for (int i = 0; i < nfires; i++) {
                int c = (int)fired[i];
                uint8_t byte = wrow[c >> 1];
                int nib = (c & 1) ? (int)(byte >> 4) : (int)(byte & 0x0FU);
                vote += (nib - 8);
            }

            int vv = scale_vote(vote, nfires, cfg);
            int q  = (int)sigl_lut(vv, cfg->sig_mode);
            /* CRITICAL: Ground-truth branch probability ONLY. Never max(q, 4096 - q). */
            int pq = (y == 1) ? q : (4096 - q);
            res.loss_q32 += NLL_Q32_LUT[pq];
        }

        bundle_token(m, tgt, cfg);
    }

    res.decode_ns = now_ns() - t0;
    return res;
}

/* ---------- Diagnostics & Determinism Hash ---------- */

static uint64_t hash_bytes_fnv1a(uint64_t h, const uint8_t *buf, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)buf[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t compute_weight_hash(const HDModel *m) {
    uint64_t h = 14695981039346656037ULL;
    h = hash_bytes_fnv1a(h, (const uint8_t *)m->ta_pos, sizeof(m->ta_pos));
    h = hash_bytes_fnv1a(h, (const uint8_t *)m->ta_neg, sizeof(m->ta_neg));
    h = hash_bytes_fnv1a(h, (const uint8_t *)m->w_pack, sizeof(m->w_pack));
    return h;
}

static void compute_ta_stats(const HDModel *m, uint64_t *out_polar_sum, uint64_t *out_inc_total) {
    uint64_t psum = 0ULL;
    uint64_t inc  = 0ULL;
    for (int c = 0; c < NUM_CLAUSES; c++) {
        for (int l = 0; l < CLAUSE_L; l++) {
            int p = (int)m->ta_pos[c][l];
            int n = (int)m->ta_neg[c][l];
            psum += (uint64_t)(p < 0 ? -p : p);
            psum += (uint64_t)(n < 0 ? -n : n);
            if (p >= 0) inc++;
            if (n >= 0) inc++;
        }
    }
    *out_polar_sum = psum;
    *out_inc_total = inc;
}

static void populate_synthetic_literals(HDModel *m, int k_per_clause, uint64_t seed) {
    uint64_t st = seed ^ 0x123456789ABCDEF0ULL;
    for (int c = 0; c < NUM_CLAUSES; c++) {
        uint32_t ip = 0U, in = 0U;
        for (int j = 0; j < k_per_clause && j < CLAUSE_L; j++) {
            uint64_t r = splitmix64_next(&st);
            int l = (int)(r & 31ULL);
            if (((ip | in) >> l) & 1U) continue;
            if ((r >> 8) & 1ULL) {
                m->ta_pos[c][l] = 64;
                ip |= (1U << l);
            } else {
                m->ta_neg[c][l] = 64;
                in |= (1U << l);
            }
        }
        m->inc_pos[c] = ip;
        m->inc_neg[c] = in;
        rebuild_act_lit(m, c);
    }
}

/* ---------- CLI Entry Point ---------- */

int main(int argc, char **argv) {
    init_bit_unpack8();

    Config cfg;
    cfg.dim = 1024;
    cfg.tol = 1;
    cfg.decay_sh = 2;
    cfg.multi_scale = 0;
    cfg.sig_mode = 0;
    cfg.vote_mode = 0;
    cfg.vscale = 8;
    cfg.vreg = 0;
    cfg.vshift = 3;
    cfg.k_mem = 2;
    cfg.k_fgt = 1;
    cfg.k_t2 = 2;
    cfg.k_nf = 2;
    cfg.w_shift = 0;
    cfg.ta_shift = 0;
    cfg.max_lit = 32;
    cfg.eos_id = 2;
    cfg.epochs = 1;
    cfg.train_tokens = 300000;
    cfg.seed = 42ULL;
    cfg.eval_untrained = 0;
    cfg.bench_decode_k = 0;

    const char *train_path = "data/train_bpe512.u16";
    const char *val_path   = "data/val_bpe512.u16";
    const char *tree_path  = "data/semfreq_tree.bin";
    const char *arm_name   = "hd_run";
    uint64_t val_bytes     = 276519ULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--arm") == 0 && i + 1 < argc) arm_name = argv[++i];
        else if (strcmp(argv[i], "--dim") == 0 && i + 1 < argc) cfg.dim = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tol") == 0 && i + 1 < argc) cfg.tol = atoi(argv[++i]);
        else if (strcmp(argv[i], "--decay-sh") == 0 && i + 1 < argc) cfg.decay_sh = atoi(argv[++i]);
        else if (strcmp(argv[i], "--multi-scale") == 0 && i + 1 < argc) cfg.multi_scale = atoi(argv[++i]);
        else if (strcmp(argv[i], "--sig-mode") == 0 && i + 1 < argc) cfg.sig_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vote-mode") == 0 && i + 1 < argc) cfg.vote_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vscale") == 0 && i + 1 < argc) cfg.vscale = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vreg") == 0 && i + 1 < argc) cfg.vreg = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vshift") == 0 && i + 1 < argc) cfg.vshift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-mem") == 0 && i + 1 < argc) cfg.k_mem = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-fgt") == 0 && i + 1 < argc) cfg.k_fgt = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-t2") == 0 && i + 1 < argc) cfg.k_t2 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-nf") == 0 && i + 1 < argc) cfg.k_nf = atoi(argv[++i]);
        else if (strcmp(argv[i], "--w-shift") == 0 && i + 1 < argc) cfg.w_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ta-shift") == 0 && i + 1 < argc) cfg.ta_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-lit") == 0 && i + 1 < argc) cfg.max_lit = atoi(argv[++i]);
        else if (strcmp(argv[i], "--eos-id") == 0 && i + 1 < argc) cfg.eos_id = atoi(argv[++i]);
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) cfg.epochs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--train-tokens") == 0 && i + 1 < argc) cfg.train_tokens = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) cfg.seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--train") == 0 && i + 1 < argc) train_path = argv[++i];
        else if (strcmp(argv[i], "--val") == 0 && i + 1 < argc) val_path = argv[++i];
        else if (strcmp(argv[i], "--tree") == 0 && i + 1 < argc) tree_path = argv[++i];
        else if (strcmp(argv[i], "--val-bytes") == 0 && i + 1 < argc) val_bytes = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--eval-untrained") == 0) cfg.eval_untrained = 1;
        else if (strcmp(argv[i], "--bench-decode-k") == 0 && i + 1 < argc) cfg.bench_decode_k = atoi(argv[++i]);
        else {
            fprintf(stderr, "Unknown arg: %s\n", argv[i]);
            return 1;
        }
    }

    if (cfg.dim != 256 && cfg.dim != 1024 && cfg.dim != 2048 && cfg.dim != 4096) {
        fprintf(stderr, "ERROR: --dim must be in {256, 1024, 2048, 4096}\n");
        return 1;
    }

    SemFreqTree tree;
    if (load_tree(tree_path, &tree) != 0) return 1;

    size_t n_val = 0;
    uint16_t *val_toks = load_u16_tokens(val_path, 0, &n_val);
    if (!val_toks) return 1;

    size_t n_train = 0;
    uint16_t *train_toks = NULL;
    if (!cfg.eval_untrained && cfg.epochs > 0) {
        train_toks = load_u16_tokens(train_path, cfg.train_tokens, &n_train);
        if (!train_toks) {
            free(val_toks);
            return 1;
        }
    }

    HDModel *model = (HDModel *)calloc(1, sizeof(HDModel));
    if (!model) {
        fprintf(stderr, "ERROR: OOM allocating model\n");
        return 1;
    }
    model_init(model, &cfg);

    if (cfg.bench_decode_k > 0) {
        populate_synthetic_literals(model, cfg.bench_decode_k, cfg.seed);
    }

    uint64_t train_ms = 0ULL;
    if (!cfg.eval_untrained && cfg.epochs > 0) {
        uint64_t rng = cfg.seed ? cfg.seed : 1ULL;
        uint64_t t_start = now_ns();
        for (int ep = 1; ep <= cfg.epochs; ep++) {
            train_epoch(model, &tree, train_toks, n_train, &cfg, &rng);
            EvalResult ep_ev = eval_stream(model, &tree, val_toks, n_val, &cfg);
            uint64_t q_int  = ep_ev.loss_q32 >> 32;
            uint64_t q_frac = ep_ev.loss_q32 & 0xFFFFFFFFULL;
            uint64_t scaled = (q_int * 10000ULL) + ((q_frac * 10000ULL) >> 32);
            uint64_t ep_bpb_x10000 = scaled / val_bytes;
            uint64_t fire_x100 = (ep_ev.fire_sum * 10000ULL) / (ep_ev.pred_tokens * (uint64_t)NUM_CLAUSES);
            uint64_t psum = 0ULL, inct = 0ULL;
            compute_ta_stats(model, &psum, &inct);
            uint64_t polar_x100 = (psum * 100ULL) / (uint64_t)(NUM_CLAUSES * CLAUSE_L * 2);
            fprintf(stderr, "[%s ep %d/%d] val_bpb=%llu.%04llu fire=%llu.%02llu%% polar=%llu.%02llu avg_inc=%llu.%02llu\n",
                    arm_name, ep, cfg.epochs,
                    (unsigned long long)(ep_bpb_x10000 / 10000ULL),
                    (unsigned long long)(ep_bpb_x10000 % 10000ULL),
                    (unsigned long long)(fire_x100 / 100ULL),
                    (unsigned long long)(fire_x100 % 100ULL),
                    (unsigned long long)(polar_x100 / 100ULL),
                    (unsigned long long)(polar_x100 % 100ULL),
                    (unsigned long long)((inct * 100ULL / NUM_CLAUSES) / 100ULL),
                    (unsigned long long)((inct * 100ULL / NUM_CLAUSES) % 100ULL));
        }
        train_ms = (now_ns() - t_start) / 1000000ULL;
    }

    EvalResult ev = eval_stream(model, &tree, val_toks, n_val, &cfg);
    uint64_t polar_sum = 0ULL, inc_total = 0ULL;
    compute_ta_stats(model, &polar_sum, &inc_total);
    uint64_t whash = compute_weight_hash(model);

    size_t model_bytes = sizeof(model->ta_pos) + sizeof(model->ta_neg) + sizeof(model->w_pack);

    printf("ARM=%s\n", arm_name);
    printf("D=%d\n", cfg.dim);
    printf("C=%d\n", NUM_CLAUSES);
    printf("L=%d\n", CLAUSE_L);
    printf("TOL=%d\n", cfg.tol);
    printf("DECAY_SH=%d\n", cfg.decay_sh);
    printf("MULTI_SCALE=%d\n", cfg.multi_scale);
    printf("SIG_MODE=%d\n", cfg.sig_mode);
    printf("VOTE_MODE=%d\n", cfg.vote_mode);
    printf("VSCALE=%d\n", cfg.vscale);
    printf("VREG=%d\n", cfg.vreg);
    printf("VSHIFT=%d\n", cfg.vshift);
    printf("SEED=%llu\n", (unsigned long long)cfg.seed);
    printf("TRAIN_TOKENS=%llu\n", (unsigned long long)n_train);
    printf("EPOCHS=%d\n", cfg.epochs);
    printf("MODEL_BYTES=%llu\n", (unsigned long long)model_bytes);
    printf("LOSS_Q32=%llu\n", (unsigned long long)ev.loss_q32);
    printf("VAL_PRED_TOKENS=%llu\n", (unsigned long long)ev.pred_tokens);
    printf("VAL_BYTES=%llu\n", (unsigned long long)val_bytes);
    printf("FIRE_SUM=%llu\n", (unsigned long long)ev.fire_sum);
    printf("FIRE_DEN=%llu\n", (unsigned long long)(ev.pred_tokens * (uint64_t)NUM_CLAUSES));
    printf("POLAR_SUM=%llu\n", (unsigned long long)polar_sum);
    printf("POLAR_DEN=%llu\n", (unsigned long long)(NUM_CLAUSES * CLAUSE_L * 2));
    printf("INC_TOTAL=%llu\n", (unsigned long long)inc_total);
    printf("DECODE_NS=%llu\n", (unsigned long long)ev.decode_ns);
    printf("TRAIN_MS=%llu\n", (unsigned long long)train_ms);
    printf("WEIGHT_HASH=0x%016llx\n", (unsigned long long)whash);

    model_free(model);
    free(model);
    free(val_toks);
    free(train_toks);
    return 0;
}
