/*
 * hd_tm_v2.c — Pure-Integer, Pure-Tsetlin High-Dimensional LM (HD-TM v2)
 *
 * Structural upgrades over v1 (0 FP, 0 BPTT, 0 backprop, 0 Adam, <= 298 KiB):
 *   1. Crisp unbundled multi-lag channels + optional slow bundle (--ctx-mode):
 *        - lag0:      Channel A = exact HV[tok_{t-1}] (all C=2048 clauses)
 *        - 2lag:      Bank 0 = Ch A (Lag-0); Bank 1 = Ch A + Ch B (rot1 Lag-1)
 *        - 2lag_slow: Bank 0 = Ch A; Bank 1 = Ch A + Ch B; Bank 2 = Ch A + Slow (decay_sh=4)
 *        - 3lag:      Bank 0 = Ch A; Bank 1 = Ch A + Ch B; Bank 2 = Ch A + Ch C (rot2 Lag-2)
 *   2. Depth-banded int4 node weights (C = 2048 inside 293,888 B = 287.00 KiB):
 *        - TA states (C=2048, L=16):           65,536 B ( 64.00 KiB)
 *        - Coarse nodes (d0..6, 127 x 2048):  130,048 B (127.00 KiB)
 *        - Fine nodes   (d7..8, 384 x  512):   98,304 B ( 96.00 KiB)
 *        - Total learned footprint:           293,888 B (287.00 KiB <= 298 KiB)
 *   3. Exact cross-entropy scoring: pq = (y == 1) ? q : (4096 - q).
 *   4. Bayesian shrinkage vote calibration: vv = (vote * vmul) / (vreg + nfires).
 *   5. 4-literal branchless tol=0 prefilter for <= 15 us/tok 1-core decode.
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "hd_luts.h"

#define VOCAB_SIZE     512
#define TREE_DEPTH     9
#define NUM_NODES      511
#define NUM_COARSE     127
#define NUM_FINE       384
#define NUM_CLAUSES    2048
#define FINE_CLAUSES   512
#define CLAUSE_L       16
#define THRESH_T       64
#define MAX_DIM        4096
#define ROW_STRIDE     (MAX_DIM + 16)
#define SENTINEL_IDX   MAX_DIM
#define TARGET_BYTES   293888ULL
#define MAX_BUDGET_B   (298ULL * 1024ULL)

/* Context modes */
#define CTX_LAG0       0
#define CTX_2LAG       1
#define CTX_2LAG_SLOW  2
#define CTX_3LAG       3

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

static uint64_t BIT_UNPACK8[256];

static void init_tables(void) {
    for (int m = 0; m < 256; m++) {
        uint64_t v = 0ULL;
        for (int b = 0; b < 8; b++) {
            if ((m >> b) & 1) v |= (1ULL << (b * 8));
        }
        BIT_UNPACK8[m] = v;
    }
}

static inline void unpack16_to_bytes(uint32_t mask, uint8_t out[16]) {
    uint64_t w0 = BIT_UNPACK8[mask & 0xFFU];
    uint64_t w1 = BIT_UNPACK8[(mask >> 8) & 0xFFU];
    memcpy(out + 0, &w0, 8);
    memcpy(out + 8, &w1, 8);
}

/* ---------- Tree Structure & Depth-Band Mapping ---------- */

typedef struct {
    uint16_t path_nodes[VOCAB_SIZE][TREE_DEPTH];
    uint8_t  path_bits[VOCAB_SIZE][TREE_DEPTH];
    int32_t  child_l[NUM_NODES];
    int32_t  child_r[NUM_NODES];
    /* Derived depth-band routing tables (not learned weights) */
    uint8_t  node_depth[NUM_NODES];
    uint8_t  node_is_coarse[NUM_NODES];
    uint16_t node_slot[NUM_NODES]; /* 0..126 for coarse, 0..383 for fine */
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

    memset(tr->node_depth, 0xFF, sizeof(tr->node_depth));
    for (int tok = 0; tok < VOCAB_SIZE; tok++) {
        for (int d = 0; d < TREE_DEPTH; d++) {
            uint16_t n = tr->path_nodes[tok][d];
            if (n >= NUM_NODES) {
                fprintf(stderr, "ERROR: node id out of range\n");
                return -1;
            }
            if (tr->node_depth[n] != 0xFFU && tr->node_depth[n] != (uint8_t)d) {
                fprintf(stderr, "ERROR: inconsistent node depth\n");
                return -1;
            }
            tr->node_depth[n] = (uint8_t)d;
        }
    }

    uint16_t c_cnt = 0, f_cnt = 0;
    for (int n = 0; n < NUM_NODES; n++) {
        if (tr->node_depth[n] <= 6U) {
            tr->node_is_coarse[n] = 1U;
            tr->node_slot[n] = c_cnt++;
        } else {
            tr->node_is_coarse[n] = 0U;
            tr->node_slot[n] = f_cnt++;
        }
    }
    if (c_cnt != NUM_COARSE || f_cnt != NUM_FINE) {
        fprintf(stderr, "ERROR: depth-band count mismatch coarse=%u fine=%u\n", c_cnt, f_cnt);
        return -1;
    }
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

/* ---------- Config & Model ---------- */

typedef struct {
    int dim;         /* D in {256, 1024, 2048, 4096} */
    int ctx_mode;    /* 0=lag0, 1=2lag, 2=2lag_slow, 3=3lag */
    int b0;          /* Bank 0 count (pure Lag-0) */
    int b1;          /* Bank 1 count (8 Lag-0 + 8 Lag-1) */
    int b2;          /* Bank 2 count (8 Lag-0 + 8 Ch C) */
    int tol;         /* Soft-AND mismatch tolerance (default 0) */
    int slow_sh;     /* Slow bundle decay shift for 2lag_slow (default 4) */
    int sig_mode;    /* 0=div16, 1=div12, 2=div20, 3=div24, 4=div28 */
    int vmul;        /* Shrinkage numerator multiplier (default 16) */
    int vreg;        /* Shrinkage denominator offset (default 4) */
    int vmul_fine;   /* Optional fine-node vmul (<=0 uses vmul) */
    int vreg_fine;   /* Optional fine-node vreg (<0 uses vreg) */
    int vote_mode;   /* 0=shrinkage (vote*vmul)/(vreg+nf), 1=additive (vote*vmul)>>4 */
    int q_gate;      /* 0=linear T+-vv, 1=calibrated Q12 |y-q| Bernoulli-Tsetlin gate */
    int b1_shift;    /* Extra left-shift on non-Bank-0 clause votes (0 or 1) */
    /* TA specificity parameters */
    int k_mem_crisp; /* Crisp channels (A, B, rot2 C): default 1 (1/2) */
    int k_fgt_crisp; /* Default 2 (1/4) */
    int k_t2_crisp;  /* Default 1 (1/2) */
    int k_mem_slow;  /* Slow bundle channel C in 2lag_slow: default 3 (1/8) */
    int k_fgt_slow;  /* Default 1 (1/2) */
    int k_t2_slow;   /* Default 2 (1/4) */
    int k_nf0;       /* !fires weaken prob = 2^-k_nf for Bank 0 (default 6) */
    int k_nf1;       /* !fires weaken prob = 2^-k_nf for Bank 1 (default 6) */
    int k_nf2;       /* !fires weaken prob = 2^-k_nf for Bank 2 (default 6) */
    int w_shift;     /* Stochastic outer gate shift (default 2) */
    int ta_shift;    /* Extra stochastic TA shift (default 3) */
    int w_anneal;    /* 1: increment w_shift and ta_shift by +1 each epoch */
    int ta_cap0;     /* Lateral inhibition cap for Bank 0 Type I (0=off) */
    int ta_cap1;     /* Lateral inhibition cap for Bank 1/2 Type I (0=off) */
    int eos_id;      /* Story reset token ID (default 2) */
    int epochs;
    size_t train_tokens;
    uint64_t seed;
    int eval_untrained;
    int bench_decode_k;
} Config;

typedef struct {
    int D;
    int b0;
    int b1;
    int b2;

    /* Deterministic startup hypervector tables (RAM only, NOT learned weights) */
    uint8_t *hv_bit0;  /* [VOCAB_SIZE * ROW_STRIDE], 0/1, col SENTINEL_IDX == 0 */
    uint8_t *hv_bit1;  /* [VOCAB_SIZE * ROW_STRIDE], rot1(HV[v]) */
    uint8_t *hv_bit2;  /* [VOCAB_SIZE * ROW_STRIDE], rot2(HV[v]) */
    int8_t  *hv_sgn;   /* [VOCAB_SIZE * D], +16/-16 for slow bundle (2lag_slow) */

    /* Sparse clause coverage: for Bank 1/2, l in [0..7] -> Ch A, l in [8..15] -> Ch B/C */
    uint16_t clause_idx[NUM_CLAUSES][CLAUSE_L];
    uint16_t crisp_mask[NUM_CLAUSES]; /* 16-bit mask: 1 = crisp channel, 0 = slow bundle */
    uint8_t  clause_bank[NUM_CLAUSES]; /* 0, 1, or 2 */

    /* Learned parameters: EXACTLY 65,536 + 130,048 + 98,304 = 293,888 B (287.00 KiB) */
    int8_t   ta_pos[NUM_CLAUSES][CLAUSE_L] __attribute__((aligned(32))); /* 32,768 B */
    int8_t   ta_neg[NUM_CLAUSES][CLAUSE_L] __attribute__((aligned(32))); /* 32,768 B */
    uint8_t  w_coarse[NUM_COARSE][NUM_CLAUSES / 2];                      /* 130,048 B */
    uint8_t  w_fine[NUM_FINE][FINE_CLAUSES / 2];                         /*  98,304 B */

    /* Derived active-literal caches synced strictly with ta_pos / ta_neg */
    uint16_t inc_pos[NUM_CLAUSES];
    uint16_t inc_neg[NUM_CLAUSES];
    /* Ultra-compact 16 KiB L1-resident 4-literal prefilter (8 bytes/clause, 8 clauses/cache line) */
    uint16_t pre4[NUM_CLAUSES][4] __attribute__((aligned(32)));
    uint16_t act_a[NUM_CLAUSES][CLAUSE_L];
    uint16_t act_b[NUM_CLAUSES][8];
    uint8_t  n_act_a[NUM_CLAUSES];
    uint8_t  n_act_b[NUM_CLAUSES];

    /* Runtime unbundled multi-lag + optional slow bundle state */
    uint16_t tok_lag0;
    uint16_t tok_lag1;
    uint16_t tok_lag2;
    int16_t  acc_slow[MAX_DIM] __attribute__((aligned(32)));
    uint8_t  x_slow[ROW_STRIDE] __attribute__((aligned(32)));
    int      rot_slow;
} HDModel;

/* ---------- Packed int4 Helpers ---------- */

static inline int get_w_row(const uint8_t *row, int c) {
    uint8_t byte = row[c >> 1];
    int nib = (c & 1) ? (int)(byte >> 4) : (int)(byte & 0x0FU);
    return nib - 8;
}

static inline int step_w_row(uint8_t *row, int c, int dir) {
    uint8_t *bp = &row[c >> 1];
    int old_v = ((c & 1) ? (int)(*bp >> 4) : (int)(*bp & 0x0FU)) - 8;
    int new_v = old_v + dir;
    if (new_v < -7) new_v = -7;
    if (new_v >  7) new_v =  7;
    uint8_t nib = (uint8_t)(new_v + 8);
    if (c & 1) *bp = (uint8_t)((*bp & 0x0FU) | (nib << 4));
    else       *bp = (uint8_t)((*bp & 0xF0U) | nib);
    return old_v;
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

static inline int scale_vote(int vote, int nfires, int vmul, int vreg, int vote_mode) {
    int vv;
    if (vote_mode == 1) {
        vv = (vote * vmul) >> 4;
    } else {
        int denom = vreg + nfires;
        if (denom < 1) denom = 1;
        vv = (vote * vmul) / denom;
    }
    if (vv < -THRESH_T) vv = -THRESH_T;
    if (vv >  THRESH_T) vv =  THRESH_T;
    return vv;
}

static inline void rebuild_act_lit(HDModel *m, int c) {
    uint32_t ip = (uint32_t)m->inc_pos[c];
    uint32_t in = (uint32_t)m->inc_neg[c];
    uint32_t active = ip | in;
    uint8_t bank = m->clause_bank[c];
    uint16_t pad = (uint16_t)(SENTINEL_IDX << 1);

    if (bank == 0U) {
        int ka = 0;
        while (active) {
            int l = __builtin_ctz(active);
            active &= active - 1U;
            uint16_t bit_idx = m->clause_idx[c][l];
            uint16_t want = (uint16_t)((ip >> l) & 1U);
            m->act_a[c][ka++] = (uint16_t)((bit_idx << 1) | want);
        }
        m->n_act_a[c] = (uint8_t)ka;
        m->n_act_b[c] = 0U;
        for (int j = 0; j < 4; j++) m->pre4[c][j] = (j < ka) ? m->act_a[c][j] : pad;
    } else {
        int ka = 0, kb = 0;
        uint32_t act_lo = active & 0x00FFU;
        uint32_t act_hi = active >> 8;
        while (act_lo) {
            int l = __builtin_ctz(act_lo);
            act_lo &= act_lo - 1U;
            uint16_t bit_idx = m->clause_idx[c][l];
            uint16_t want = (uint16_t)((ip >> l) & 1U);
            m->act_a[c][ka++] = (uint16_t)((bit_idx << 1) | want);
        }
        while (act_hi) {
            int h = __builtin_ctz(act_hi);
            act_hi &= act_hi - 1U;
            int l = h + 8;
            uint16_t bit_idx = m->clause_idx[c][l];
            uint16_t want = (uint16_t)((ip >> l) & 1U);
            m->act_b[c][kb++] = (uint16_t)((bit_idx << 1) | want);
        }
        m->n_act_a[c] = (uint8_t)ka;
        m->n_act_b[c] = (uint8_t)kb;
        m->pre4[c][0] = (0 < ka) ? m->act_a[c][0] : pad;
        m->pre4[c][1] = (1 < ka) ? m->act_a[c][1] : pad;
        m->pre4[c][2] = (0 < kb) ? m->act_b[c][0] : pad;
        m->pre4[c][3] = (1 < kb) ? m->act_b[c][1] : pad;
    }
}

/* ---------- Initialization ---------- */

static void sort_u16_range(uint16_t *a, int n) {
    for (int i = 1; i < n; i++) {
        uint16_t key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) {
            a[j + 1] = a[j];
            j--;
        }
        a[j + 1] = key;
    }
}

static void sample_distinct(uint16_t *dst, int n, uint32_t mask, uint64_t *st) {
    for (int l = 0; l < n; l++) {
        uint16_t cand;
        for (;;) {
            cand = (uint16_t)(splitmix64_next(st) & mask);
            int dup = 0;
            for (int j = 0; j < l; j++) {
                if (dst[j] == cand) {
                    dup = 1;
                    break;
                }
            }
            if (!dup) break;
        }
        dst[l] = cand;
    }
    sort_u16_range(dst, n);
}

static void model_init(HDModel *m, const Config *cfg) {
    int D = cfg->dim;
    m->D = D;
    m->b0 = cfg->b0;
    m->b1 = cfg->b1;
    m->b2 = cfg->b2;

    size_t learned_bytes = sizeof(m->ta_pos) + sizeof(m->ta_neg)
                         + sizeof(m->w_coarse) + sizeof(m->w_fine);
    if (learned_bytes != TARGET_BYTES || learned_bytes > MAX_BUDGET_B) {
        fprintf(stderr, "ERROR: footprint mismatch %zu != %llu\n",
                learned_bytes, (unsigned long long)TARGET_BYTES);
        exit(1);
    }

    m->hv_bit0 = (uint8_t *)calloc((size_t)VOCAB_SIZE * ROW_STRIDE, sizeof(uint8_t));
    m->hv_bit1 = (uint8_t *)calloc((size_t)VOCAB_SIZE * ROW_STRIDE, sizeof(uint8_t));
    m->hv_bit2 = (uint8_t *)calloc((size_t)VOCAB_SIZE * ROW_STRIDE, sizeof(uint8_t));
    m->hv_sgn  = (int8_t *)malloc((size_t)VOCAB_SIZE * (size_t)D * sizeof(int8_t));
    if (!m->hv_bit0 || !m->hv_bit1 || !m->hv_bit2 || !m->hv_sgn) {
        fprintf(stderr, "ERROR: OOM allocating hypervectors\n");
        exit(1);
    }

    /* Deterministic D-bit token hypervectors via SplitMix64 + exact rot1/rot2 views */
    uint64_t hv_st = cfg->seed ^ 0xA5A5A5A55A5A5A5AULL;
    int words = D >> 6;
    for (int v = 0; v < VOCAB_SIZE; v++) {
        uint8_t *r0 = m->hv_bit0 + (size_t)v * ROW_STRIDE;
        uint8_t *r1 = m->hv_bit1 + (size_t)v * ROW_STRIDE;
        uint8_t *r2 = m->hv_bit2 + (size_t)v * ROW_STRIDE;
        int8_t  *sg = m->hv_sgn  + (size_t)v * (size_t)D;
        for (int w = 0; w < words; w++) {
            uint64_t bits = splitmix64_next(&hv_st);
            for (int b = 0; b < 64; b++) {
                int idx = (w << 6) + b;
                uint8_t bit = (uint8_t)((bits >> b) & 1ULL);
                r0[idx] = bit;
                sg[idx] = bit ? (int8_t)16 : (int8_t)-16;
            }
        }
        /* Cyclic permutation rot1 and rot2 */
        for (int i = 0; i < D; i++) {
            r1[i] = r0[(i + 1) & (D - 1)];
            r2[i] = r0[(i + 2) & (D - 1)];
        }
        r0[SENTINEL_IDX] = 0U;
        r1[SENTINEL_IDX] = 0U;
        r2[SENTINEL_IDX] = 0U;
    }

    /* Clause bank coverage via SplitMix64 */
    uint64_t cov_st = cfg->seed ^ 0x3C6EF372FE94F82BULL;
    uint32_t dmask = (uint32_t)(D - 1);
    int b0_end = cfg->b0;
    int b1_end = cfg->b0 + cfg->b1;

    for (int c = 0; c < NUM_CLAUSES; c++) {
        if (c < b0_end) {
            /* Bank 0: 16 literals from Channel A (Lag-0) */
            m->clause_bank[c] = 0U;
            sample_distinct(m->clause_idx[c], CLAUSE_L, dmask, &cov_st);
            m->crisp_mask[c] = 0xFFFFU;
        } else if (c < b1_end) {
            /* Bank 1: 8 literals from Ch A (Lag-0) + 8 literals from Ch B (Lag-1) */
            m->clause_bank[c] = 1U;
            sample_distinct(m->clause_idx[c],     8, dmask, &cov_st);
            sample_distinct(m->clause_idx[c] + 8, 8, dmask, &cov_st);
            m->crisp_mask[c] = 0xFFFFU;
        } else {
            /* Bank 2: 8 literals from Ch A (Lag-0) + 8 literals from Ch C (Lag-2 or Slow) */
            m->clause_bank[c] = 2U;
            sample_distinct(m->clause_idx[c],     8, dmask, &cov_st);
            sample_distinct(m->clause_idx[c] + 8, 8, dmask, &cov_st);
            m->crisp_mask[c] = (cfg->ctx_mode == CTX_2LAG_SLOW) ? 0x00FFU : 0xFFFFU;
        }
    }

    /* TA states initialized to -1 (EXCLUDE boundary) */
    memset(m->ta_pos, (int)(int8_t)-1, sizeof(m->ta_pos));
    memset(m->ta_neg, (int)(int8_t)-1, sizeof(m->ta_neg));
    memset(m->inc_pos, 0, sizeof(m->inc_pos));
    memset(m->inc_neg, 0, sizeof(m->inc_neg));
    for (int c = 0; c < NUM_CLAUSES; c++) {
        rebuild_act_lit(m, c);
    }

    /* Packed int4 weights initialized to 0 (0x88) */
    memset(m->w_coarse, 0x88, sizeof(m->w_coarse));
    memset(m->w_fine,   0x88, sizeof(m->w_fine));

    memset(m->acc_slow, 0, sizeof(m->acc_slow));
    memset(m->x_slow,   0, sizeof(m->x_slow));
    m->rot_slow = 0;
    m->tok_lag0 = (uint16_t)(cfg->eos_id >= 0 ? cfg->eos_id : 0);
    m->tok_lag1 = m->tok_lag0;
    m->tok_lag2 = m->tok_lag0;
}

static void model_free(HDModel *m) {
    free(m->hv_bit0);
    free(m->hv_bit1);
    free(m->hv_bit2);
    free(m->hv_sgn);
}

static void model_reset_ctx(HDModel *m, const Config *cfg) {
    uint16_t rst = (uint16_t)(cfg->eos_id >= 0 ? cfg->eos_id : 0);
    m->tok_lag0 = rst;
    m->tok_lag1 = rst;
    m->tok_lag2 = rst;
    if (cfg->ctx_mode == CTX_2LAG_SLOW) {
        memset(m->acc_slow, 0, (size_t)cfg->dim * sizeof(int16_t));
        memset(m->x_slow, 0, sizeof(m->x_slow));
        m->rot_slow = 0;
    }
}

/* ---------- O(1) Context Update (Unbundled Multi-Lag + Optional Slow Ring) ---------- */

static inline void bundle_slow_seg(
    int16_t * __restrict acc_ptr,
    const int8_t * __restrict hs_ptr,
    uint8_t * __restrict xb_ptr,
    int len,
    int sh
) {
    for (int i = 0; i < len; i++) {
        int16_t a = acc_ptr[i];
        a = (int16_t)(a - (a >> sh) + (int16_t)hs_ptr[i]);
        acc_ptr[i] = a;
        xb_ptr[i] = (uint8_t)(a >= 0);
    }
}

static inline void advance_ctx(HDModel *m, uint16_t tok, const Config *cfg) {
    if (cfg->eos_id >= 0 && (int)tok == cfg->eos_id) {
        m->tok_lag2 = tok;
        m->tok_lag1 = tok;
        m->tok_lag0 = tok;
        if (cfg->ctx_mode == CTX_2LAG_SLOW) {
            memset(m->acc_slow, 0, (size_t)cfg->dim * sizeof(int16_t));
            m->rot_slow = 0;
        }
    } else {
        m->tok_lag2 = m->tok_lag1;
        m->tok_lag1 = m->tok_lag0;
        m->tok_lag0 = tok;
    }

    if (cfg->ctx_mode == CTX_2LAG_SLOW) {
        int D = cfg->dim;
        int rot = (m->rot_slow + 1) & (D - 1);
        m->rot_slow = rot;
        int tail = D - rot;
        const int8_t *hs = m->hv_sgn + (size_t)tok * (size_t)D;
        bundle_slow_seg(m->acc_slow + rot, hs,        m->x_slow,        tail, cfg->slow_sh);
        bundle_slow_seg(m->acc_slow,       hs + tail, m->x_slow + tail, rot,  cfg->slow_sh);
        m->x_slow[SENTINEL_IDX] = 0U;
    }
}

/* ---------- Ultra-Fast Multi-Bank Clause Evaluation ---------- */

static inline void eval_bank_single(
    const HDModel *m,
    const uint8_t * __restrict ch_a,
    int c_start,
    int c_end,
    int tol,
    uint16_t * __restrict fired,
    int *p_nf,
    int *p_nf_fine
) {
    int nf = *p_nf, nff = *p_nf_fine;
    if (tol == 0) {
        for (int c = c_start; c < c_end; c++) {
            const uint16_t * __restrict p = m->pre4[c];
            uint32_t e0 = p[0], e1 = p[1], e2 = p[2], e3 = p[3];
            uint32_t m4 = ((uint32_t)ch_a[e0 >> 1] ^ (e0 & 1U))
                        | ((uint32_t)ch_a[e1 >> 1] ^ (e1 & 1U))
                        | ((uint32_t)ch_a[e2 >> 1] ^ (e2 & 1U))
                        | ((uint32_t)ch_a[e3 >> 1] ^ (e3 & 1U));
            if (m4 != 0U) continue;
            const uint16_t * __restrict aa = m->act_a[c];
            int na = (int)m->n_act_a[c];
            uint32_t mism = 0U;
            for (int j = 4; j < na; j++) {
                uint32_t e = aa[j];
                mism |= ((uint32_t)ch_a[e >> 1] ^ (e & 1U));
            }
            if (mism == 0U) {
                fired[nf++] = (uint16_t)c;
                if (c < FINE_CLAUSES) nff = nf;
            }
        }
    } else {
        for (int c = c_start; c < c_end; c++) {
            int na = (int)m->n_act_a[c];
            const uint16_t * __restrict aa = m->act_a[c];
            int mism = 0;
            for (int j = 0; j < na; j++) {
                uint32_t e = aa[j];
                mism += (int)((uint32_t)ch_a[e >> 1] ^ (e & 1U));
            }
            if (mism <= tol) {
                fired[nf++] = (uint16_t)c;
                if (c < FINE_CLAUSES) nff = nf;
            }
        }
    }
    *p_nf = nf; *p_nf_fine = nff;
}

static inline void eval_bank_pair(
    const HDModel *m,
    const uint8_t * __restrict ch_a,
    const uint8_t * __restrict ch_b,
    int c_start,
    int c_end,
    int tol,
    uint16_t * __restrict fired,
    int *p_nf,
    int *p_nf_fine
) {
    int nf = *p_nf, nff = *p_nf_fine;
    if (tol == 0) {
        for (int c = c_start; c < c_end; c++) {
            const uint16_t * __restrict p = m->pre4[c];
            uint32_t a0 = p[0], a1 = p[1], b0 = p[2], b1 = p[3];
            uint32_t m4 = ((uint32_t)ch_a[a0 >> 1] ^ (a0 & 1U))
                        | ((uint32_t)ch_a[a1 >> 1] ^ (a1 & 1U))
                        | ((uint32_t)ch_b[b0 >> 1] ^ (b0 & 1U))
                        | ((uint32_t)ch_b[b1 >> 1] ^ (b1 & 1U));
            if (m4 != 0U) continue;
            const uint16_t * __restrict aa = m->act_a[c];
            const uint16_t * __restrict ab = m->act_b[c];
            int na = (int)m->n_act_a[c];
            int nb = (int)m->n_act_b[c];
            uint32_t mism = 0U;
            for (int j = 2; j < na; j++) {
                uint32_t e = aa[j];
                mism |= ((uint32_t)ch_a[e >> 1] ^ (e & 1U));
            }
            for (int j = 2; j < nb; j++) {
                uint32_t e = ab[j];
                mism |= ((uint32_t)ch_b[e >> 1] ^ (e & 1U));
            }
            if (mism == 0U) {
                fired[nf++] = (uint16_t)c;
                if (c < FINE_CLAUSES) nff = nf;
            }
        }
    } else {
        for (int c = c_start; c < c_end; c++) {
            int na = (int)m->n_act_a[c];
            int nb = (int)m->n_act_b[c];
            const uint16_t * __restrict aa = m->act_a[c];
            const uint16_t * __restrict ab = m->act_b[c];
            int mism = 0;
            for (int j = 0; j < na; j++) {
                uint32_t e = aa[j];
                mism += (int)((uint32_t)ch_a[e >> 1] ^ (e & 1U));
            }
            for (int j = 0; j < nb; j++) {
                uint32_t e = ab[j];
                mism += (int)((uint32_t)ch_b[e >> 1] ^ (e & 1U));
            }
            if (mism <= tol) {
                fired[nf++] = (uint16_t)c;
                if (c < FINE_CLAUSES) nff = nf;
            }
        }
    }
    *p_nf = nf; *p_nf_fine = nff;
}

static inline int eval_clauses(
    const HDModel *m,
    const Config *cfg,
    uint16_t * __restrict fired,
    int *out_nf_fine,
    int out_bank_nf[3]
) {
    const uint8_t *ch_a = m->hv_bit0 + (size_t)m->tok_lag0 * ROW_STRIDE;
    const uint8_t *ch_b = m->hv_bit1 + (size_t)m->tok_lag1 * ROW_STRIDE;
    const uint8_t *ch_c = (cfg->ctx_mode == CTX_2LAG_SLOW)
                        ? m->x_slow
                        : (m->hv_bit2 + (size_t)m->tok_lag2 * ROW_STRIDE);

    int nf = 0, nff = 0;
    int b0_end = m->b0;
    int b1_end = m->b0 + m->b1;

    if (b0_end > 0) {
        eval_bank_single(m, ch_a, 0, b0_end, cfg->tol, fired, &nf, &nff);
    }
    int nf0 = nf;
    if (b1_end > b0_end) {
        eval_bank_pair(m, ch_a, ch_b, b0_end, b1_end, cfg->tol, fired, &nf, &nff);
    }
    int nf1 = nf - nf0;
    if (NUM_CLAUSES > b1_end) {
        eval_bank_pair(m, ch_a, ch_c, b1_end, NUM_CLAUSES, cfg->tol, fired, &nf, &nff);
    }
    int nf2 = nf - nf0 - nf1;

    if (out_nf_fine) *out_nf_fine = nff;
    if (out_bank_nf) {
        out_bank_nf[0] = nf0;
        out_bank_nf[1] = nf1;
        out_bank_nf[2] = nf2;
    }
    return nf;
}

/* ---------- Branchless 16-Lane Stochastic TA Feedback ---------- */

static inline uint32_t rand_mask16_pow2(uint64_t *rng, int k) {
    if (k <= 0) return 0xFFFFU;
    uint64_t r = xorshift64star(rng);
    if (k == 1) return (uint32_t)(r & 0xFFFFU);
    if (k == 2) return (uint32_t)((r & (r >> 16)) & 0xFFFFU);
    if (k == 3) return (uint32_t)((r & (r >> 16) & (r >> 32)) & 0xFFFFU);
    uint32_t m = (uint32_t)((r & (r >> 16) & (r >> 32) & (r >> 48)) & 0xFFFFU);
    for (int i = 4; i < k; i++) {
        uint64_t r2 = xorshift64star(rng);
        m &= (uint32_t)(r2 & 0xFFFFU);
        if (i + 1 < k) { m &= (uint32_t)((r2 >> 16) & 0xFFFFU); i++; }
        if (i + 1 < k) { m &= (uint32_t)((r2 >> 32) & 0xFFFFU); i++; }
        if (i + 1 < k) { m &= (uint32_t)((r2 >> 48) & 0xFFFFU); i++; }
    }
    return m;
}

static inline uint32_t gather_clause_bits(const HDModel *m, int c, const Config *cfg) {
    const uint16_t * __restrict idx = m->clause_idx[c];
    const uint8_t *ch_a = m->hv_bit0 + (size_t)m->tok_lag0 * ROW_STRIDE;
    uint8_t bank = m->clause_bank[c];
    uint32_t bits = 0U;

    if (bank == 0U) {
        for (int l = 0; l < 16; l++) {
            bits |= ((uint32_t)ch_a[idx[l]]) << l;
        }
        return bits;
    }
    const uint8_t *ch_other = (bank == 1U)
        ? (m->hv_bit1 + (size_t)m->tok_lag1 * ROW_STRIDE)
        : ((cfg->ctx_mode == CTX_2LAG_SLOW) ? m->x_slow : (m->hv_bit2 + (size_t)m->tok_lag2 * ROW_STRIDE));

    for (int l = 0; l < 8; l++) {
        bits |= ((uint32_t)ch_a[idx[l]]) << l;
    }
    for (int l = 8; l < 16; l++) {
        bits |= ((uint32_t)ch_other[idx[l]]) << l;
    }
    return bits;
}

static inline uint16_t apply_ta_delta16(int8_t * __restrict ta, uint32_t inc_m, uint32_t dec_m) {
    uint8_t ib[16] __attribute__((aligned(16)));
    uint8_t db[16] __attribute__((aligned(16)));
    unpack16_to_bytes(inc_m, ib);
    unpack16_to_bytes(dec_m, db);
    for (int l = 0; l < 16; l++) {
        int v = (int)ta[l] + (int)ib[l] - (int)db[l];
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        ta[l] = (int8_t)v;
    }
    uint32_t new_inc = 0U;
    for (int l = 0; l < 16; l++) {
        new_inc |= ((uint32_t)(ta[l] >= 0)) << l;
    }
    return (uint16_t)new_inc;
}

static inline void ta_type1(HDModel *m, int c, uint32_t cbits, const Config *cfg, uint64_t *rng) {
    uint32_t ip = (uint32_t)m->inc_pos[c];
    uint32_t in = (uint32_t)m->inc_neg[c];
    uint32_t cm = (uint32_t)m->crisp_mask[c];
    uint32_t sm = (~cm) & 0xFFFFU;

    uint64_t r_ret = xorshift64star(rng);
    uint32_t m_ret = (uint32_t)((r_ret | (r_ret >> 16)) & 0xFFFFU); /* 3/4 retention */

    uint32_t m_mem = cm & rand_mask16_pow2(rng, cfg->k_mem_crisp);
    uint32_t m_fgt = cm & rand_mask16_pow2(rng, cfg->k_fgt_crisp);
    if (sm) {
        m_mem |= sm & rand_mask16_pow2(rng, cfg->k_mem_slow);
        m_fgt |= sm & rand_mask16_pow2(rng, cfg->k_fgt_slow);
    }

    uint32_t both_exc = (~ip) & (~in) & 0xFFFFU;
    uint32_t ncbits   = (~cbits) & 0xFFFFU;
    uint32_t pos_inc = cbits  & ((ip & m_ret) | (both_exc & m_mem));
    uint32_t pos_dec = ncbits & m_fgt;
    uint32_t neg_inc = ncbits & ((in & m_ret) | (both_exc & m_mem));
    uint32_t neg_dec = cbits  & m_fgt;

    uint16_t new_ip = (pos_inc | pos_dec) ? apply_ta_delta16(m->ta_pos[c], pos_inc, pos_dec) : (uint16_t)ip;
    uint16_t new_in = (neg_inc | neg_dec) ? apply_ta_delta16(m->ta_neg[c], neg_inc, neg_dec) : (uint16_t)in;

    if (new_ip != (uint16_t)ip || new_in != (uint16_t)in) {
        m->inc_pos[c] = new_ip;
        m->inc_neg[c] = new_in;
        rebuild_act_lit(m, c);
    }
}

static inline void ta_type2(HDModel *m, int c, uint32_t cbits, const Config *cfg, uint64_t *rng) {
    uint32_t ip = (uint32_t)m->inc_pos[c];
    uint32_t in = (uint32_t)m->inc_neg[c];
    uint32_t cm = (uint32_t)m->crisp_mask[c];
    uint32_t sm = (~cm) & 0xFFFFU;

    uint32_t m_t2 = cm & rand_mask16_pow2(rng, cfg->k_t2_crisp);
    if (sm) m_t2 |= sm & rand_mask16_pow2(rng, cfg->k_t2_slow);

    uint32_t both_exc = (~ip) & (~in) & m_t2;
    uint32_t pos_inc = ((~cbits) & 0xFFFFU) & both_exc;
    uint32_t neg_inc = cbits & both_exc;

    uint16_t new_ip = pos_inc ? apply_ta_delta16(m->ta_pos[c], pos_inc, 0U) : (uint16_t)ip;
    uint16_t new_in = neg_inc ? apply_ta_delta16(m->ta_neg[c], neg_inc, 0U) : (uint16_t)in;

    if (new_ip != (uint16_t)ip || new_in != (uint16_t)in) {
        m->inc_pos[c] = new_ip;
        m->inc_neg[c] = new_in;
        rebuild_act_lit(m, c);
    }
}

static inline void ta_weaken_unfired(HDModel *m, int c, const Config *cfg, uint64_t *rng) {
    uint8_t bank = m->clause_bank[c];
    int knf = (bank == 0U) ? cfg->k_nf0 : ((bank == 1U) ? cfg->k_nf1 : cfg->k_nf2);
    uint32_t m_p = rand_mask16_pow2(rng, knf);
    uint32_t m_n = rand_mask16_pow2(rng, knf);

    uint16_t ip = m->inc_pos[c];
    uint16_t in = m->inc_neg[c];
    uint16_t new_ip = m_p ? apply_ta_delta16(m->ta_pos[c], 0U, m_p) : ip;
    uint16_t new_in = m_n ? apply_ta_delta16(m->ta_neg[c], 0U, m_n) : in;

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
    model_reset_ctx(m, cfg);
    advance_ctx(m, tokens[0], cfg);

    uint16_t fired[NUM_CLAUSES];
    uint8_t  is_fired[NUM_CLAUSES];
    uint32_t cbits_cache[NUM_CLAUSES];
    uint8_t  cbits_valid[NUM_CLAUSES];
    memset(is_fired, 0, sizeof(is_fired));

    const int q_gate = cfg->q_gate;
    const uint64_t base_denom     = q_gate ? 4096ULL : (uint64_t)(2 * THRESH_T);
    const uint64_t gate_mask_fire = (base_denom << cfg->w_shift) - 1ULL;
    const uint64_t ta_gate_mask   = (cfg->ta_shift > 0) ? ((1ULL << cfg->ta_shift) - 1ULL) : 0ULL;
    /* !fires total shift: base_bits (7 or 12) + 1/8 gate (3) + w_shift + ta_shift */
    const int unfire_total_sh     = (q_gate ? 15 : 10) + cfg->w_shift + cfg->ta_shift;
    const uint64_t unfire_mod_m   = (1ULL << unfire_total_sh) - 1ULL;
    const int vmul_f = (cfg->vmul_fine > 0) ? cfg->vmul_fine : cfg->vmul;
    const int vreg_f = (cfg->vreg_fine >= 0) ? cfg->vreg_fine : cfg->vreg;
    const int b0_end = m->b0;
    const int b1_sh  = cfg->b1_shift;
    const int ta_cap0 = cfg->ta_cap0;
    const int ta_cap1 = cfg->ta_cap1;

    for (size_t t = 1; t < n_toks; t++) {
        uint16_t tgt = tokens[t];
        int nf_fine = 0;
        int nf_bk[3] = {0, 0, 0};
        int nfires = eval_clauses(m, cfg, fired, &nf_fine, nf_bk);

        for (int i = 0; i < nfires; i++) {
            uint16_t c = fired[i];
            is_fired[c] = 1U;
            cbits_valid[c] = 0U;
        }

        const uint16_t *pnodes = tr->path_nodes[tgt];
        const uint8_t  *pbits  = tr->path_bits[tgt];

        for (int d = 0; d < TREE_DEPTH; d++) {
            int node = (int)pnodes[d];
            int y    = (int)pbits[d];
            int dir  = y ? 1 : -1;
            int is_coarse = (int)tr->node_is_coarse[node];
            int slot = (int)tr->node_slot[node];

            uint8_t *wrow = is_coarse ? m->w_coarse[slot] : m->w_fine[slot];
            int nf_use    = is_coarse ? nfires : nf_fine;
            int pool_n    = is_coarse ? NUM_CLAUSES : FINE_CLAUSES;
            uint32_t pool_mask = (uint32_t)(pool_n - 1);

            int vote = 0;
            if (b1_sh == 0) {
                for (int i = 0; i < nf_use; i++) {
                    int c = (int)fired[i];
                    vote += (int)((wrow[c >> 1] >> ((c & 1) << 2)) & 0x0FU);
                }
                vote -= (nf_use << 3);
            } else {
                for (int i = 0; i < nf_use; i++) {
                    int c = (int)fired[i];
                    int w = get_w_row(wrow, c);
                    vote += (c >= b0_end) ? (w << b1_sh) : w;
                }
            }

            int vv = is_coarse
                   ? scale_vote(vote, nf_use, cfg->vmul, cfg->vreg, cfg->vote_mode)
                   : scale_vote(vote, nf_use, vmul_f, vreg_f, cfg->vote_mode);
            int p_upd;
            if (q_gate) {
                int q = (int)sigl_lut(vv, cfg->sig_mode);
                p_upd = (y == 1) ? (4096 - q) : q;
            } else {
                p_upd = (y == 1) ? (THRESH_T - vv) : (THRESH_T + vv);
            }
            if (p_upd <= 0) continue;

            /* 1. Firing clauses */
            for (int i = 0; i < nf_use; i++) {
                uint64_t rg = xorshift64star(rng);
                if ((rg & gate_mask_fire) >= (uint64_t)p_upd) continue;
                int c = (int)fired[i];
                int old_w = step_w_row(wrow, c, dir);
                if (old_w == 0) continue; /* Recruited from 0 -> dir */
                if (ta_gate_mask == 0ULL || (((rg >> 24) & ta_gate_mask) == 0ULL)) {
                    if ((old_w > 0 && dir > 0) || (old_w < 0 && dir < 0)) {
                        int bk  = (int)m->clause_bank[c];
                        int cap = (bk == 0) ? ta_cap0 : ta_cap1;
                        int nfb = nf_bk[bk];
                        if (cap <= 0 || nfb <= cap || ((int)((rg >> 32) % (uint64_t)nfb) < cap)) {
                            if (!cbits_valid[c]) {
                                cbits_cache[c] = gather_clause_bits(m, c, cfg);
                                cbits_valid[c] = 1U;
                            }
                            ta_type1(m, c, cbits_cache[c], cfg, rng);
                        }
                    } else {
                        if (!cbits_valid[c]) {
                            cbits_cache[c] = gather_clause_bits(m, c, cfg);
                            cbits_valid[c] = 1U;
                        }
                        ta_type2(m, c, cbits_cache[c], cfg, rng);
                    }
                }
            }

            /* 2. Exact O(k) randomized !fires weakening: E[hits] = pool_n * p_upd / 2^unfire_total_sh */
            uint64_t prod = (uint64_t)pool_n * (uint64_t)p_upd;
            uint64_t r_k  = xorshift64star(rng) & unfire_mod_m;
            int k_trials  = (int)((prod + r_k) >> unfire_total_sh);
            for (int j = 0; j < k_trials; j++) {
                int c = (int)(xorshift64star(rng) & pool_mask);
                if (!is_fired[c]) {
                    ta_weaken_unfired(m, c, cfg, rng);
                }
            }
        }

        for (int i = 0; i < nfires; i++) {
            is_fired[fired[i]] = 0U;
        }
        advance_ctx(m, tgt, cfg);
    }
}

/* ---------- Exact Cross-Entropy Evaluation Stream ---------- */

typedef struct {
    uint64_t loss_q32;
    uint64_t coarse_loss_q32;
    uint64_t fine_loss_q32;
    uint64_t pred_tokens;
    uint64_t fire_sum;
    uint64_t fire_fine_sum;
    uint64_t bank_fire[3];
    uint64_t decode_ns;
    uint64_t bkt_cnt[5];  /* coarse nfires: 0, 1..3, 4..15, 16..63, 64+ */
    uint64_t bkt_loss[5];
    uint64_t fine_zero_cnt;
} EvalResult;

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline const uint16_t *get_sig_lut(int sig_mode) {
    if (sig_mode == 1) return SIG_LUT_12;
    if (sig_mode == 2) return SIG_LUT_20;
    if (sig_mode == 3) return SIG_LUT_24;
    if (sig_mode == 4) return SIG_LUT_28;
    return SIG_LUT_16;
}

static EvalResult eval_stream(
    HDModel *m,
    const SemFreqTree *tr,
    const uint16_t *tokens,
    size_t n_toks,
    const Config *cfg
) {
    EvalResult res;
    memset(&res, 0, sizeof(res));
    res.pred_tokens = (n_toks > 1) ? (uint64_t)(n_toks - 1) : 0ULL;
    if (n_toks < 2) return res;

    model_reset_ctx(m, cfg);
    advance_ctx(m, tokens[0], cfg);

    uint16_t fired[NUM_CLAUSES];
    const int vmul_c = cfg->vmul;
    const int vreg_c = cfg->vreg;
    const int vmul_f = (cfg->vmul_fine > 0) ? cfg->vmul_fine : cfg->vmul;
    const int vreg_f = (cfg->vreg_fine >= 0) ? cfg->vreg_fine : cfg->vreg;
    const int vmode  = cfg->vote_mode;
    const uint16_t * __restrict sig_lut = get_sig_lut(cfg->sig_mode);
    uint64_t t0 = now_ns();

    for (size_t t = 1; t < n_toks; t++) {
        uint16_t tgt = tokens[t];
        int nf_fine = 0;
        int nf_bk[3] = {0, 0, 0};
        int nfires = eval_clauses(m, cfg, fired, &nf_fine, nf_bk);
        res.fire_sum += (uint64_t)nfires;
        res.fire_fine_sum += (uint64_t)nf_fine;
        if (nf_fine == 0) res.fine_zero_cnt++;
        res.bank_fire[0] += (uint64_t)nf_bk[0];
        res.bank_fire[1] += (uint64_t)nf_bk[1];
        res.bank_fire[2] += (uint64_t)nf_bk[2];

        int bkt = (nfires == 0) ? 0 : ((nfires <= 3) ? 1 : ((nfires <= 15) ? 2 : ((nfires <= 63) ? 3 : 4)));
        res.bkt_cnt[bkt]++;

        const uint16_t *pnodes = tr->path_nodes[tgt];
        const uint8_t  *pbits  = tr->path_bits[tgt];
        uint64_t c_loss = 0ULL;
        uint64_t f_loss = 0ULL;
        int denom_c = vreg_c + nfires;
        if (denom_c < 1) denom_c = 1;
        int denom_f = vreg_f + nf_fine;
        if (denom_f < 1) denom_f = 1;
        int bias_c = nfires << 3;
        int bias_f = nf_fine << 3;

        /* Coarse nodes: depths 0..6 */
        for (int d = 0; d <= 6; d++) {
            int slot = (int)tr->node_slot[pnodes[d]];
            int y    = (int)pbits[d];
            const uint8_t * __restrict wrow = m->w_coarse[slot];
            int vote = 0;
            for (int i = 0; i < nfires; i++) {
                int c = (int)fired[i];
                vote += (int)((wrow[c >> 1] >> ((c & 1) << 2)) & 0x0FU);
            }
            vote -= bias_c;
            int vv = (vmode == 1) ? ((vote * vmul_c) >> 4) : ((vote * vmul_c) / denom_c);
            if (vv < -THRESH_T) vv = -THRESH_T;
            if (vv >  THRESH_T) vv =  THRESH_T;
            int q  = (int)sig_lut[vv + 64];
            /* CRITICAL: Ground-truth branch probability ONLY. Never max(q, 4096 - q). */
            int pq = (y == 1) ? q : (4096 - q);
            c_loss += NLL_Q32_LUT[pq];
        }

        /* Fine nodes: depths 7..8 */
        for (int d = 7; d < TREE_DEPTH; d++) {
            int slot = (int)tr->node_slot[pnodes[d]];
            int y    = (int)pbits[d];
            const uint8_t * __restrict wrow = m->w_fine[slot];
            int vote = 0;
            for (int i = 0; i < nf_fine; i++) {
                int c = (int)fired[i];
                vote += (int)((wrow[c >> 1] >> ((c & 1) << 2)) & 0x0FU);
            }
            vote -= bias_f;
            int vv = (vmode == 1) ? ((vote * vmul_f) >> 4) : ((vote * vmul_f) / denom_f);
            if (vv < -THRESH_T) vv = -THRESH_T;
            if (vv >  THRESH_T) vv =  THRESH_T;
            int q  = (int)sig_lut[vv + 64];
            /* CRITICAL: Ground-truth branch probability ONLY. Never max(q, 4096 - q). */
            int pq = (y == 1) ? q : (4096 - q);
            f_loss += NLL_Q32_LUT[pq];
        }

        uint64_t tok_loss = c_loss + f_loss;
        res.coarse_loss_q32 += c_loss;
        res.fine_loss_q32   += f_loss;
        res.loss_q32        += tok_loss;
        res.bkt_loss[bkt]   += tok_loss;

        advance_ctx(m, tgt, cfg);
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
    h = hash_bytes_fnv1a(h, (const uint8_t *)m->ta_pos,   sizeof(m->ta_pos));
    h = hash_bytes_fnv1a(h, (const uint8_t *)m->ta_neg,   sizeof(m->ta_neg));
    h = hash_bytes_fnv1a(h, (const uint8_t *)m->w_coarse, sizeof(m->w_coarse));
    h = hash_bytes_fnv1a(h, (const uint8_t *)m->w_fine,   sizeof(m->w_fine));
    return h;
}

static void compute_ta_stats(
    const HDModel *m,
    uint64_t *out_polar_sum,
    uint64_t *out_inc_total,
    uint64_t out_bank_inc[3],
    uint64_t *out_b1_ch0_inc,
    uint64_t *out_b1_ch1_inc
) {
    uint64_t psum = 0ULL, inc = 0ULL, b1c0 = 0ULL, b1c1 = 0ULL;
    out_bank_inc[0] = out_bank_inc[1] = out_bank_inc[2] = 0ULL;
    for (int c = 0; c < NUM_CLAUSES; c++) {
        uint8_t bk = m->clause_bank[c];
        for (int l = 0; l < CLAUSE_L; l++) {
            int p = (int)m->ta_pos[c][l];
            int n = (int)m->ta_neg[c][l];
            psum += (uint64_t)(p < 0 ? -p : p);
            psum += (uint64_t)(n < 0 ? -n : n);
            int add = (p >= 0 ? 1 : 0) + (n >= 0 ? 1 : 0);
            if (add) {
                inc += (uint64_t)add;
                out_bank_inc[bk] += (uint64_t)add;
                if (bk == 1U) {
                    if (l < 8) b1c0 += (uint64_t)add;
                    else       b1c1 += (uint64_t)add;
                }
            }
        }
    }
    *out_polar_sum  = psum;
    *out_inc_total  = inc;
    *out_b1_ch0_inc = b1c0;
    *out_b1_ch1_inc = b1c1;
}

static void populate_synthetic_literals(HDModel *m, int k_per_clause, uint64_t seed) {
    uint64_t st = seed ^ 0x123456789ABCDEF0ULL;
    for (int c = 0; c < NUM_CLAUSES; c++) {
        uint16_t ip = 0U, in = 0U;
        for (int j = 0; j < k_per_clause && j < CLAUSE_L; j++) {
            uint64_t r = splitmix64_next(&st);
            int l = (int)(r & 15ULL);
            if (((ip | in) >> l) & 1U) continue;
            if ((r >> 8) & 1ULL) {
                m->ta_pos[c][l] = 64;
                ip |= (uint16_t)(1U << l);
            } else {
                m->ta_neg[c][l] = 64;
                in |= (uint16_t)(1U << l);
            }
        }
        m->inc_pos[c] = ip;
        m->inc_neg[c] = in;
        rebuild_act_lit(m, c);
    }
}

/* ---------- CLI Entry Point ---------- */

int main(int argc, char **argv) {
    init_tables();

    Config cfg;
    cfg.dim = 4096;
    cfg.ctx_mode = CTX_2LAG;
    cfg.b0 = -1;
    cfg.b1 = -1;
    cfg.b2 = -1;
    cfg.tol = 0;
    cfg.slow_sh = 4;
    cfg.sig_mode = 0; /* SIG_LUT_16 */
    cfg.vmul = 16;
    cfg.vreg = 4;
    cfg.vmul_fine = 0;
    cfg.vreg_fine = -1;
    cfg.vote_mode = 0;
    cfg.q_gate = 0;
    cfg.b1_shift = 0;
    cfg.k_mem_crisp = 1;
    cfg.k_fgt_crisp = 2;
    cfg.k_t2_crisp  = 1;
    cfg.k_mem_slow  = 3;
    cfg.k_fgt_slow  = 1;
    cfg.k_t2_slow   = 2;
    cfg.k_nf0 = 6;
    cfg.k_nf1 = 6;
    cfg.k_nf2 = 6;
    cfg.w_shift  = 2;
    cfg.ta_shift = 3;
    cfg.w_anneal = 0;
    cfg.ta_cap0  = 0;
    cfg.ta_cap1  = 0;
    cfg.eos_id   = 2;
    cfg.epochs   = 1;
    cfg.train_tokens = 300000;
    cfg.seed     = 42ULL;
    cfg.eval_untrained = 0;
    cfg.bench_decode_k = 0;

    const char *train_path = "data/train_bpe512.u16";
    const char *val_path   = "data/val_bpe512.u16";
    const char *tree_path  = "data/semfreq_tree.bin";
    const char *arm_name   = "hd_v2_run";
    uint64_t val_bytes     = 276519ULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--arm") == 0 && i + 1 < argc) arm_name = argv[++i];
        else if (strcmp(argv[i], "--dim") == 0 && i + 1 < argc) cfg.dim = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ctx-mode") == 0 && i + 1 < argc) {
            const char *s = argv[++i];
            if (strcmp(s, "lag0") == 0)           cfg.ctx_mode = CTX_LAG0;
            else if (strcmp(s, "2lag") == 0)      cfg.ctx_mode = CTX_2LAG;
            else if (strcmp(s, "2lag_slow") == 0) cfg.ctx_mode = CTX_2LAG_SLOW;
            else if (strcmp(s, "3lag") == 0)      cfg.ctx_mode = CTX_3LAG;
            else { fprintf(stderr, "Unknown --ctx-mode: %s\n", s); return 1; }
        }
        else if (strcmp(argv[i], "--b0") == 0 && i + 1 < argc) cfg.b0 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--b1") == 0 && i + 1 < argc) cfg.b1 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--b2") == 0 && i + 1 < argc) cfg.b2 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tol") == 0 && i + 1 < argc) cfg.tol = atoi(argv[++i]);
        else if (strcmp(argv[i], "--slow-sh") == 0 && i + 1 < argc) cfg.slow_sh = atoi(argv[++i]);
        else if (strcmp(argv[i], "--sig-mode") == 0 && i + 1 < argc) cfg.sig_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vmul") == 0 && i + 1 < argc) cfg.vmul = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vreg") == 0 && i + 1 < argc) cfg.vreg = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vmul-fine") == 0 && i + 1 < argc) cfg.vmul_fine = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vreg-fine") == 0 && i + 1 < argc) cfg.vreg_fine = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vote-mode") == 0 && i + 1 < argc) cfg.vote_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--q-gate") == 0 && i + 1 < argc) cfg.q_gate = atoi(argv[++i]);
        else if (strcmp(argv[i], "--b1-shift") == 0 && i + 1 < argc) cfg.b1_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-mem-crisp") == 0 && i + 1 < argc) cfg.k_mem_crisp = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-fgt-crisp") == 0 && i + 1 < argc) cfg.k_fgt_crisp = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-t2-crisp") == 0 && i + 1 < argc) cfg.k_t2_crisp = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-mem-slow") == 0 && i + 1 < argc) cfg.k_mem_slow = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-fgt-slow") == 0 && i + 1 < argc) cfg.k_fgt_slow = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-t2-slow") == 0 && i + 1 < argc) cfg.k_t2_slow = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-nf") == 0 && i + 1 < argc) {
            int k = atoi(argv[++i]);
            cfg.k_nf0 = cfg.k_nf1 = cfg.k_nf2 = k;
        }
        else if (strcmp(argv[i], "--k-nf0") == 0 && i + 1 < argc) cfg.k_nf0 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-nf1") == 0 && i + 1 < argc) cfg.k_nf1 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-nf2") == 0 && i + 1 < argc) cfg.k_nf2 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--w-shift") == 0 && i + 1 < argc) cfg.w_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ta-shift") == 0 && i + 1 < argc) cfg.ta_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--w-anneal") == 0 && i + 1 < argc) cfg.w_anneal = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ta-cap0") == 0 && i + 1 < argc) cfg.ta_cap0 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ta-cap1") == 0 && i + 1 < argc) cfg.ta_cap1 = atoi(argv[++i]);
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

    /* Resolve default bank split by ctx_mode if not specified */
    if (cfg.b0 < 0 && cfg.b1 < 0 && cfg.b2 < 0) {
        if (cfg.ctx_mode == CTX_LAG0) {
            cfg.b0 = 2048; cfg.b1 = 0; cfg.b2 = 0;
        } else if (cfg.ctx_mode == CTX_2LAG) {
            cfg.b0 = 512; cfg.b1 = 1536; cfg.b2 = 0;
        } else {
            cfg.b0 = 512; cfg.b1 = 1024; cfg.b2 = 512;
        }
    }
    if (cfg.b0 < 0 || cfg.b1 < 0 || cfg.b2 < 0 || (cfg.b0 + cfg.b1 + cfg.b2) != NUM_CLAUSES) {
        fprintf(stderr, "ERROR: b0+b1+b2 must equal %d (got %d+%d+%d)\n",
                NUM_CLAUSES, cfg.b0, cfg.b1, cfg.b2);
        return 1;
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

    void *p_model = NULL;
    if (posix_memalign(&p_model, 32, sizeof(HDModel)) != 0 || !p_model) {
        fprintf(stderr, "ERROR: OOM allocating model\n");
        return 1;
    }
    HDModel *model = (HDModel *)p_model;
    memset(model, 0, sizeof(HDModel));
    model_init(model, &cfg);

    if (cfg.bench_decode_k > 0) {
        populate_synthetic_literals(model, cfg.bench_decode_k, cfg.seed);
    }

    uint64_t train_ms = 0ULL;
    if (!cfg.eval_untrained && cfg.epochs > 0) {
        uint64_t rng = cfg.seed ? cfg.seed : 1ULL;
        uint64_t t_start = now_ns();
        for (int ep = 1; ep <= cfg.epochs; ep++) {
            Config ep_cfg = cfg;
            if (cfg.w_anneal > 0 && ep > 1) {
                ep_cfg.w_shift  = cfg.w_shift  + (ep - 1);
                ep_cfg.ta_shift = cfg.ta_shift + (ep - 1);
            }
            train_epoch(model, &tree, train_toks, n_train, &ep_cfg, &rng);
            EvalResult ep_ev = eval_stream(model, &tree, val_toks, n_val, &cfg);
            uint64_t qi = ep_ev.loss_q32 >> 32;
            uint64_t qf = ep_ev.loss_q32 & 0xFFFFFFFFULL;
            uint64_t bpb_x10000 = ((qi * 10000ULL) + ((qf * 10000ULL) >> 32)) / val_bytes;
            uint64_t cqi = ep_ev.coarse_loss_q32 >> 32, cqf = ep_ev.coarse_loss_q32 & 0xFFFFFFFFULL;
            uint64_t cbpb = ((cqi * 10000ULL) + ((cqf * 10000ULL) >> 32)) / val_bytes;
            uint64_t fqi = ep_ev.fine_loss_q32 >> 32, fqf = ep_ev.fine_loss_q32 & 0xFFFFFFFFULL;
            uint64_t fbpb = ((fqi * 10000ULL) + ((fqf * 10000ULL) >> 32)) / val_bytes;
            uint64_t fire_x100 = (ep_ev.fire_sum * 10000ULL) / (ep_ev.pred_tokens * (uint64_t)NUM_CLAUSES);
            uint64_t psum = 0ULL, inct = 0ULL, binc[3], b1c0 = 0ULL, b1c1 = 0ULL;
            compute_ta_stats(model, &psum, &inct, binc, &b1c0, &b1c1);
            uint64_t polar_x100 = (psum * 100ULL) / (uint64_t)(NUM_CLAUSES * CLAUSE_L * 2);
            fprintf(stderr, "[%s ep %d/%d] val_bpb=%llu.%04llu (d0..6=%llu.%04llu d7..8=%llu.%04llu) fire=%llu.%02llu%% polar=%llu.%02llu avg_inc=%llu.%02llu\n",
                    arm_name, ep, cfg.epochs,
                    (unsigned long long)(bpb_x10000 / 10000ULL),
                    (unsigned long long)(bpb_x10000 % 10000ULL),
                    (unsigned long long)(cbpb / 10000ULL),
                    (unsigned long long)(cbpb % 10000ULL),
                    (unsigned long long)(fbpb / 10000ULL),
                    (unsigned long long)(fbpb % 10000ULL),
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
    {
        static const char *bnames[5] = {"0", "1..3", "4..15", "16..63", "64+"};
        fprintf(stderr, "[nfires diag]");
        for (int b = 0; b < 5; b++) {
            uint64_t cnt = ev.bkt_cnt[b];
            uint64_t bpt_x100 = 0ULL;
            if (cnt > 0ULL) {
                uint64_t qi = ev.bkt_loss[b] >> 32;
                uint64_t qf = ev.bkt_loss[b] & 0xFFFFFFFFULL;
                bpt_x100 = ((qi * 100ULL) + ((qf * 100ULL) >> 32)) / cnt;
            }
            fprintf(stderr, " [%s]:%llu(%llu.%02llubpt)",
                    bnames[b], (unsigned long long)cnt,
                    (unsigned long long)(bpt_x100 / 100ULL),
                    (unsigned long long)(bpt_x100 % 100ULL));
        }
        fprintf(stderr, " fine_zero=%llu\n", (unsigned long long)ev.fine_zero_cnt);
    }

    uint64_t polar_sum = 0ULL, inc_total = 0ULL, bank_inc[3], b1_ch0 = 0ULL, b1_ch1 = 0ULL;
    compute_ta_stats(model, &polar_sum, &inc_total, bank_inc, &b1_ch0, &b1_ch1);
    uint64_t whash = compute_weight_hash(model);

    size_t ta_bytes = sizeof(model->ta_pos) + sizeof(model->ta_neg);
    size_t wc_bytes = sizeof(model->w_coarse);
    size_t wf_bytes = sizeof(model->w_fine);
    size_t model_bytes = ta_bytes + wc_bytes + wf_bytes;

    const char *ctx_name = (cfg.ctx_mode == CTX_LAG0) ? "lag0"
                         : ((cfg.ctx_mode == CTX_2LAG) ? "2lag"
                         : ((cfg.ctx_mode == CTX_2LAG_SLOW) ? "2lag_slow" : "3lag"));

    printf("ARM=%s\n", arm_name);
    printf("CTX_MODE=%s\n", ctx_name);
    printf("D=%d\n", cfg.dim);
    printf("C=%d\n", NUM_CLAUSES);
    printf("C_FINE=%d\n", FINE_CLAUSES);
    printf("L=%d\n", CLAUSE_L);
    printf("B0=%d\n", cfg.b0);
    printf("B1=%d\n", cfg.b1);
    printf("B2=%d\n", cfg.b2);
    printf("TOL=%d\n", cfg.tol);
    printf("SIG_MODE=%d\n", cfg.sig_mode);
    printf("VMUL=%d\n", cfg.vmul);
    printf("VREG=%d\n", cfg.vreg);
    printf("SEED=%llu\n", (unsigned long long)cfg.seed);
    printf("TRAIN_TOKENS=%llu\n", (unsigned long long)n_train);
    printf("EPOCHS=%d\n", cfg.epochs);
    printf("TA_BYTES=%llu\n", (unsigned long long)ta_bytes);
    printf("W_COARSE_BYTES=%llu\n", (unsigned long long)wc_bytes);
    printf("W_FINE_BYTES=%llu\n", (unsigned long long)wf_bytes);
    printf("MODEL_BYTES=%llu\n", (unsigned long long)model_bytes);
    printf("LOSS_Q32=%llu\n", (unsigned long long)ev.loss_q32);
    printf("COARSE_LOSS_Q32=%llu\n", (unsigned long long)ev.coarse_loss_q32);
    printf("FINE_LOSS_Q32=%llu\n", (unsigned long long)ev.fine_loss_q32);
    printf("VAL_PRED_TOKENS=%llu\n", (unsigned long long)ev.pred_tokens);
    printf("VAL_BYTES=%llu\n", (unsigned long long)val_bytes);
    printf("FIRE_SUM=%llu\n", (unsigned long long)ev.fire_sum);
    printf("FIRE_FINE_SUM=%llu\n", (unsigned long long)ev.fire_fine_sum);
    printf("FIRE_DEN=%llu\n", (unsigned long long)(ev.pred_tokens * (uint64_t)NUM_CLAUSES));
    printf("BANK0_FIRE=%llu\n", (unsigned long long)ev.bank_fire[0]);
    printf("BANK1_FIRE=%llu\n", (unsigned long long)ev.bank_fire[1]);
    printf("BANK2_FIRE=%llu\n", (unsigned long long)ev.bank_fire[2]);
    printf("FINE_ZERO_CNT=%llu\n", (unsigned long long)ev.fine_zero_cnt);
    printf("POLAR_SUM=%llu\n", (unsigned long long)polar_sum);
    printf("POLAR_DEN=%llu\n", (unsigned long long)(NUM_CLAUSES * CLAUSE_L * 2));
    printf("INC_TOTAL=%llu\n", (unsigned long long)inc_total);
    printf("BANK0_INC=%llu\n", (unsigned long long)bank_inc[0]);
    printf("BANK1_INC=%llu\n", (unsigned long long)bank_inc[1]);
    printf("BANK2_INC=%llu\n", (unsigned long long)bank_inc[2]);
    printf("B1_CH0_INC=%llu\n", (unsigned long long)b1_ch0);
    printf("B1_CH1_INC=%llu\n", (unsigned long long)b1_ch1);
    printf("DECODE_NS=%llu\n", (unsigned long long)ev.decode_ns);
    printf("TRAIN_MS=%llu\n", (unsigned long long)train_ms);
    printf("WEIGHT_HASH=0x%016llx\n", (unsigned long long)whash);

    model_free(model);
    free(model);
    free(val_toks);
    free(train_toks);
    return 0;
}
