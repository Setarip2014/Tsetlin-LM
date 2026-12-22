/*
 * hd_tm_v4.c — Pure-Integer, Pure-Tsetlin High-Dimensional LM (HD-TM v4)
 *
 * Architectural upgrades over verified hd_tm_v3.c (0 FP, 0 BPTT, 0 backprop, 0 Adam):
 *   1. Bitwise MoE Routing (--buckets B, B in {1, 4, 8, 16}):
 *        - Partitions model into B disjoint expert buckets, each with C_active = 2048
 *          clauses (C_fine = 512) and depth-banded int4 weights (287.00 KiB / bucket).
 *        - O(1) balanced frequency-striped routing: b = tok_rank[tok_lag0] & (B - 1).
 *        - Evaluates and updates ONLY the active bucket b -> ~14-16 us/tok decode
 *          even at B = 16 (C_total = 32,768, 4.48 MiB).
 *   2. True 4-Gram + Long-Range Context (--ctx-mode 4gram_slow | 4lag | 2lag):
 *        - 4gram_slow:
 *            Bank 0 (512,  coarse+fine): 8 Lag-0 + 8 Lag-1 (crisp trigram base)
 *            Bank 1 (1024, coarse):      6 Lag-0 + 5 Lag-1 + 5 Lag-2 (true 4-grams)
 *            Bank 2 (512,  coarse):      8 Lag-0 + 8 Slow Bundle (decay_sh = 4)
 *        - 4lag: same Bank 0 & Bank 1, Bank 2 = 8 Lag-0 + 8 Lag-3 (rot3).
 *        - 2lag: v3 layout (Bank 0 = 16 Lag-0, Bank 1 = 8 Lag-0 + 8 Lag-1).
 *   3. Upgraded 4-Head Bitwise Induction (H1..H4, 36 learned int8 bytes):
 *        - Exact 1/2/3/4-gram story-scoped W=1024 O(1) suffix match with exact
 *          subtree gating (path_nodes[v_cand][d] == node) and Q12 residual updates.
 *   4. Exact Cross-Entropy Scoring: pq = (y == 1) ? q : (4096 - q).
 *   5. Bit-Exact Determinism & Binary Checkpoint Save/Resume.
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
#define C_ACTIVE       2048
#define C_FINE         512
#define CLAUSE_L       16
#define THRESH_T       64
#define MAX_DIM        4096
#define ROW_STRIDE     (MAX_DIM + 16)
#define SENTINEL_IDX   MAX_DIM

/* Context modes */
#define CTX_2LAG       0
#define CTX_4GRAM_SLOW 1
#define CTX_4LAG       2

/* Per-bank channel kinds */
#define BK_SINGLE_A    0  /* 16 Ch A (Lag-0) */
#define BK_PAIR_AB     1  /*  8 Ch A + 8 Ch B (Lag-1) */
#define BK_TRIPLE_ABC  2  /*  6 Ch A + 5 Ch B + 5 Ch C (Lag-2) */
#define BK_PAIR_ASLOW  3  /*  8 Ch A + 8 Slow Bundle */
#define BK_PAIR_AD     4  /*  8 Ch A + 8 Ch D (Lag-3) */

/* 4-head induction sidecar constants (RAM lookup tables, 0 learned token-table bytes) */
#define IND_HEADS      4
#define IND_HT_SIZE    8192
#define IND_HT_MASK    (IND_HT_SIZE - 1)
#define IND_MAX_WIN    2048
#define CKPT_MAGIC     0x48445434U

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

static void *alloc_aligned_zero(size_t align, size_t bytes) {
    void *p = NULL;
    if (bytes == 0) bytes = align;
    if (posix_memalign(&p, align, bytes) != 0 || !p) {
        fprintf(stderr, "ERROR: OOM allocating %zu bytes\n", bytes);
        exit(1);
    }
    memset(p, 0, bytes);
    return p;
}

/* ---------- Tree & Token Rank Loaders ---------- */

typedef struct {
    uint16_t path_nodes[VOCAB_SIZE][TREE_DEPTH];
    uint8_t  path_bits[VOCAB_SIZE][TREE_DEPTH];
    int32_t  child_l[NUM_NODES];
    int32_t  child_r[NUM_NODES];
    uint8_t  node_depth[NUM_NODES];
    uint8_t  node_is_coarse[NUM_NODES];
    uint16_t node_slot[NUM_NODES]; /* 0..126 coarse, 0..383 fine */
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

static int load_tok_rank(const char *path, uint16_t tok_rank[VOCAB_SIZE]) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open tok_rank file %s\n", path);
        return -1;
    }
    if (fread(tok_rank, sizeof(uint16_t), VOCAB_SIZE, f) != VOCAB_SIZE) {
        fclose(f);
        fprintf(stderr, "ERROR: short read on tok_rank %s\n", path);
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

/* ---------- Config & Routed Expert Bucket Structures ---------- */

typedef struct {
    int dim;               /* D in {256, 1024, 2048, 4096} */
    int buckets;           /* B in {1, 4, 8, 16} */
    int ctx_mode;          /* 0=2lag, 1=4gram_slow, 2=4lag */
    int b0;                /* Bank 0 count per bucket */
    int b1;                /* Bank 1 count per bucket */
    int b2;                /* Bank 2 count per bucket */
    int b0_pure_lag0;      /* Optional ablation: 1 forces Bank 0 to pure 16-bit Lag-0 */
    int tol;               /* Soft-AND mismatch tolerance (default 0) */
    int slow_sh;           /* Slow bundle decay shift (default 4) */
    int sig_mode;          /* 0=div16, 1=div12, 2=div20, 3=div24, 4=div28 */
    int vmul;              /* Shrinkage numerator multiplier (coarse) */
    int vreg;              /* Shrinkage denominator offset (coarse) */
    int vmul_fine;         /* Fine-node vmul (<=0 uses vmul) */
    int vreg_fine;         /* Fine-node vreg (<0 uses vreg) */
    int vote_mode;         /* 0=shrinkage, 1=additive */
    int q_gate;            /* 0=linear T+-vv, 1=calibrated Q12 |y-q| gate */
    int induct;            /* 0=off, 1=enable 4-head bitwise induction (+36 B) */
    int ind_win;           /* Ring buffer window (power of 2, default 1024) */
    int ind_shift;         /* Extra right-shift on induction wh gate (default 5) */
    int k_mem_crisp;       /* Crisp channels TA mem shift (default 1) */
    int k_fgt_crisp;       /* Crisp channels TA fgt shift (default 2) */
    int k_t2_crisp;        /* Crisp channels TA Type II shift (default 1) */
    int k_mem_slow;        /* Slow channel TA mem shift (default 3) */
    int k_fgt_slow;        /* Slow channel TA fgt shift (default 1) */
    int k_t2_slow;         /* Slow channel TA Type II shift (default 2) */
    int k_nf0;             /* !fires weaken prob = 2^-k_nf for Bank 0 */
    int k_nf1;             /* !fires weaken prob = 2^-k_nf for Bank 1 */
    int k_nf2;             /* !fires weaken prob = 2^-k_nf for Bank 2 */
    int w_shift;           /* Stochastic outer gate shift (default 1) */
    int ta_shift;          /* Extra stochastic TA shift (default 2) */
    int w_anneal;          /* 1: increment w_shift and ta_shift by +1 each epoch */
    int max_w_shift;       /* Cap on annealed w_shift (default 5) */
    int ta_cap0;           /* Lateral inhibition cap for Bank 0 Type I (0=off) */
    int ta_cap1;           /* Lateral inhibition cap for Bank 1 Type I (0=off) */
    int ta_cap2;           /* Lateral inhibition cap for Bank 2 Type I (0=off) */
    int eos_id;            /* Story reset token ID (default 2) */
    int epochs;            /* Total target epoch index (inclusive) */
    int start_epoch;       /* Starting epoch (1 unless resuming checkpoint) */
    size_t train_tokens;
    uint64_t seed;
    int eval_untrained;
    int bench_decode_k;
} Config;

typedef struct {
    /* Deterministic sparse clause coverage */
    uint16_t clause_idx[C_ACTIVE][CLAUSE_L];
    uint16_t crisp_mask[C_ACTIVE];
    uint8_t  clause_bank[C_ACTIVE];

    /* Learned parameters per bucket: EXACTLY 293,888 B (287.00 KiB) */
    int8_t   ta_pos[C_ACTIVE][CLAUSE_L] __attribute__((aligned(32))); /*  32,768 B */
    int8_t   ta_neg[C_ACTIVE][CLAUSE_L] __attribute__((aligned(32))); /*  32,768 B */
    uint8_t  w_coarse[NUM_COARSE][C_ACTIVE / 2];                      /* 130,048 B */
    uint8_t  w_fine[NUM_FINE][C_FINE / 2];                            /*  98,304 B */

    /* Derived active-literal caches synced strictly with ta_pos / ta_neg */
    uint16_t inc_pos[C_ACTIVE];
    uint16_t inc_neg[C_ACTIVE];
    uint16_t pre4[C_ACTIVE][4] __attribute__((aligned(32))); /* 16 KiB L1-resident */
    uint16_t act_a[C_ACTIVE][CLAUSE_L];
    uint16_t act_b[C_ACTIVE][8];
    uint16_t act_c[C_ACTIVE][8];
    uint8_t  n_act_a[C_ACTIVE];
    uint8_t  n_act_b[C_ACTIVE];
    uint8_t  n_act_c[C_ACTIVE];
} ExpertBucket;

typedef struct {
    int D;
    int B;
    int b0;
    int b1;
    int b2;
    int bank_kind[3];
    int use_slow;
    int induct;
    int ind_win;
    uint32_t ind_wmask;

    /* Frequency-striped routing table (read-only, derived from train set) */
    uint16_t tok_rank[VOCAB_SIZE];
    uint8_t  tok_bucket[VOCAB_SIZE]; /* precomputed tok_rank[v] & (B - 1) */

    /* Deterministic startup hypervector tables (RAM only, NOT learned weights) */
    uint8_t *hv_bit0; /* HV[v] */
    uint8_t *hv_bit1; /* rot1(HV[v]) */
    uint8_t *hv_bit2; /* rot2(HV[v]) */
    uint8_t *hv_bit3; /* rot3(HV[v]) */
    int8_t  *hv_sgn;  /* +16 / -16 for slow bundle */

    /* B disjoint expert buckets */
    ExpertBucket *eb;

    /* Shared learned 4-head induction gate weights: 36 B [0..64] */
    int8_t wh[IND_HEADS][TREE_DEPTH];

    /* Runtime unbundled multi-lag + optional slow bundle state */
    uint16_t tok_lag0;
    uint16_t tok_lag1;
    uint16_t tok_lag2;
    uint16_t tok_lag3;
    int16_t  acc_slow[MAX_DIM] __attribute__((aligned(32)));
    uint8_t  x_slow[ROW_STRIDE] __attribute__((aligned(32)));
    int      rot_slow;

    /* Runtime O(1) story-scoped 4-head bitwise induction sidecar (RAM only) */
    uint32_t story_gen;
    uint32_t story_len;
    uint16_t ind_hist[IND_MAX_WIN];
    uint32_t h1_pos[VOCAB_SIZE];
    uint32_t h1_gen[VOCAB_SIZE];
    uint32_t h2_pos[IND_HT_SIZE];
    uint32_t h2_gen[IND_HT_SIZE];
    uint32_t h3_pos[IND_HT_SIZE];
    uint32_t h3_gen[IND_HT_SIZE];
    uint32_t h4_pos[IND_HT_SIZE];
    uint32_t h4_gen[IND_HT_SIZE];
} HDModel;

/* ---------- Packed int4 & Sigmoid Helpers ---------- */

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

static inline const uint16_t *get_sig_lut(int sig_mode) {
    if (sig_mode == 1) return SIG_LUT_12;
    if (sig_mode == 2) return SIG_LUT_20;
    if (sig_mode == 3) return SIG_LUT_24;
    if (sig_mode == 4) return SIG_LUT_28;
    return SIG_LUT_16;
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

static inline void rebuild_act_lit(const HDModel *m, ExpertBucket *eb, int c) {
    uint32_t ip = (uint32_t)eb->inc_pos[c];
    uint32_t in = (uint32_t)eb->inc_neg[c];
    uint32_t active = ip | in;
    int kind = m->bank_kind[eb->clause_bank[c]];
    uint16_t pad = (uint16_t)(SENTINEL_IDX << 1);

    if (kind == BK_SINGLE_A) {
        int ka = 0;
        while (active) {
            int l = __builtin_ctz(active);
            active &= active - 1U;
            uint16_t bit_idx = eb->clause_idx[c][l];
            uint16_t want = (uint16_t)((ip >> l) & 1U);
            eb->act_a[c][ka++] = (uint16_t)((bit_idx << 1) | want);
        }
        eb->n_act_a[c] = (uint8_t)ka;
        eb->n_act_b[c] = 0U;
        eb->n_act_c[c] = 0U;
        for (int j = 0; j < 4; j++) eb->pre4[c][j] = (j < ka) ? eb->act_a[c][j] : pad;
    } else if (kind == BK_TRIPLE_ABC) {
        int ka = 0, kb = 0, kc = 0;
        uint32_t m_a = active & 0x003FU;          /* bits 0..5 (6 bits Lag-0) */
        uint32_t m_b = (active >> 6) & 0x001FU;   /* bits 6..10 (5 bits Lag-1) */
        uint32_t m_c = (active >> 11) & 0x001FU;  /* bits 11..15 (5 bits Lag-2) */
        while (m_a) {
            int l = __builtin_ctz(m_a);
            m_a &= m_a - 1U;
            uint16_t bit_idx = eb->clause_idx[c][l];
            uint16_t want = (uint16_t)((ip >> l) & 1U);
            eb->act_a[c][ka++] = (uint16_t)((bit_idx << 1) | want);
        }
        while (m_b) {
            int h = __builtin_ctz(m_b);
            m_b &= m_b - 1U;
            int l = h + 6;
            uint16_t bit_idx = eb->clause_idx[c][l];
            uint16_t want = (uint16_t)((ip >> l) & 1U);
            eb->act_b[c][kb++] = (uint16_t)((bit_idx << 1) | want);
        }
        while (m_c) {
            int h = __builtin_ctz(m_c);
            m_c &= m_c - 1U;
            int l = h + 11;
            uint16_t bit_idx = eb->clause_idx[c][l];
            uint16_t want = (uint16_t)((ip >> l) & 1U);
            eb->act_c[c][kc++] = (uint16_t)((bit_idx << 1) | want);
        }
        eb->n_act_a[c] = (uint8_t)ka;
        eb->n_act_b[c] = (uint8_t)kb;
        eb->n_act_c[c] = (uint8_t)kc;
        eb->pre4[c][0] = (0 < ka) ? eb->act_a[c][0] : pad;
        eb->pre4[c][1] = (1 < ka) ? eb->act_a[c][1] : pad;
        eb->pre4[c][2] = (0 < kb) ? eb->act_b[c][0] : pad;
        eb->pre4[c][3] = (0 < kc) ? eb->act_c[c][0] : pad;
    } else {
        /* Pair: BK_PAIR_AB, BK_PAIR_ASLOW, BK_PAIR_AD (8 bits Ch A + 8 bits Ch other) */
        int ka = 0, kb = 0;
        uint32_t act_lo = active & 0x00FFU;
        uint32_t act_hi = active >> 8;
        while (act_lo) {
            int l = __builtin_ctz(act_lo);
            act_lo &= act_lo - 1U;
            uint16_t bit_idx = eb->clause_idx[c][l];
            uint16_t want = (uint16_t)((ip >> l) & 1U);
            eb->act_a[c][ka++] = (uint16_t)((bit_idx << 1) | want);
        }
        while (act_hi) {
            int h = __builtin_ctz(act_hi);
            act_hi &= act_hi - 1U;
            int l = h + 8;
            uint16_t bit_idx = eb->clause_idx[c][l];
            uint16_t want = (uint16_t)((ip >> l) & 1U);
            eb->act_b[c][kb++] = (uint16_t)((bit_idx << 1) | want);
        }
        eb->n_act_a[c] = (uint8_t)ka;
        eb->n_act_b[c] = (uint8_t)kb;
        eb->n_act_c[c] = 0U;
        eb->pre4[c][0] = (0 < ka) ? eb->act_a[c][0] : pad;
        eb->pre4[c][1] = (1 < ka) ? eb->act_a[c][1] : pad;
        eb->pre4[c][2] = (0 < kb) ? eb->act_b[c][0] : pad;
        eb->pre4[c][3] = (1 < kb) ? eb->act_b[c][1] : pad;
    }
}

static void rebuild_all_caches(HDModel *m) {
    for (int b = 0; b < m->B; b++) {
        ExpertBucket *eb = &m->eb[b];
        for (int c = 0; c < C_ACTIVE; c++) {
            uint16_t ip = 0U, in = 0U;
            for (int l = 0; l < CLAUSE_L; l++) {
                if (eb->ta_pos[c][l] >= 0) ip |= (uint16_t)(1U << l);
                if (eb->ta_neg[c][l] >= 0) in |= (uint16_t)(1U << l);
            }
            eb->inc_pos[c] = ip;
            eb->inc_neg[c] = in;
            rebuild_act_lit(m, eb, c);
        }
    }
}

/* ---------- Footprint Accounting ---------- */

static size_t model_ta_bytes(const HDModel *m) {
    return (size_t)m->B * (size_t)C_ACTIVE * CLAUSE_L * 2ULL;
}

static size_t model_w_coarse_bytes(const HDModel *m) {
    return (size_t)m->B * (size_t)NUM_COARSE * (size_t)(C_ACTIVE / 2);
}

static size_t model_w_fine_bytes(const HDModel *m) {
    return (size_t)m->B * (size_t)NUM_FINE * (size_t)(C_FINE / 2);
}

static size_t model_induct_bytes(const HDModel *m) {
    return m->induct ? (size_t)(IND_HEADS * TREE_DEPTH) : 0ULL;
}

static size_t model_total_bytes(const HDModel *m) {
    return model_ta_bytes(m) + model_w_coarse_bytes(m) + model_w_fine_bytes(m) + model_induct_bytes(m);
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

static void model_init(HDModel *m, const Config *cfg, const uint16_t tok_rank[VOCAB_SIZE]) {
    int D = cfg->dim;
    int B = cfg->buckets;

    m->D = D;
    m->B = B;
    m->b0 = cfg->b0;
    m->b1 = cfg->b1;
    m->b2 = cfg->b2;
    m->induct = cfg->induct;
    m->ind_win = cfg->ind_win;
    m->ind_wmask = (uint32_t)(cfg->ind_win - 1);

    if (cfg->ctx_mode == CTX_2LAG) {
        m->bank_kind[0] = BK_SINGLE_A;
        m->bank_kind[1] = BK_PAIR_AB;
        m->bank_kind[2] = BK_PAIR_AB;
        m->use_slow = 0;
    } else if (cfg->ctx_mode == CTX_4GRAM_SLOW) {
        m->bank_kind[0] = cfg->b0_pure_lag0 ? BK_SINGLE_A : BK_PAIR_AB;
        m->bank_kind[1] = BK_TRIPLE_ABC;
        m->bank_kind[2] = BK_PAIR_ASLOW;
        m->use_slow = (cfg->b2 > 0) ? 1 : 0;
    } else { /* CTX_4LAG */
        m->bank_kind[0] = cfg->b0_pure_lag0 ? BK_SINGLE_A : BK_PAIR_AB;
        m->bank_kind[1] = BK_TRIPLE_ABC;
        m->bank_kind[2] = BK_PAIR_AD;
        m->use_slow = 0;
    }

    uint32_t bmask = (uint32_t)(B - 1);
    for (int v = 0; v < VOCAB_SIZE; v++) {
        m->tok_rank[v] = tok_rank[v];
        m->tok_bucket[v] = (uint8_t)(tok_rank[v] & bmask);
    }

    m->hv_bit0 = (uint8_t *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * ROW_STRIDE);
    m->hv_bit1 = (uint8_t *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * ROW_STRIDE);
    m->hv_bit2 = (uint8_t *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * ROW_STRIDE);
    m->hv_bit3 = (uint8_t *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * ROW_STRIDE);
    m->hv_sgn  = (int8_t  *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * (size_t)D);
    m->eb      = (ExpertBucket *)alloc_aligned_zero(32, (size_t)B * sizeof(ExpertBucket));

    /* Deterministic D-bit token hypervectors via SplitMix64 + exact rot1/rot2/rot3 views */
    uint64_t hv_st = cfg->seed ^ 0xA5A5A5A55A5A5A5AULL;
    int words = D >> 6;
    for (int v = 0; v < VOCAB_SIZE; v++) {
        uint8_t *r0 = m->hv_bit0 + (size_t)v * ROW_STRIDE;
        uint8_t *r1 = m->hv_bit1 + (size_t)v * ROW_STRIDE;
        uint8_t *r2 = m->hv_bit2 + (size_t)v * ROW_STRIDE;
        uint8_t *r3 = m->hv_bit3 + (size_t)v * ROW_STRIDE;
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
        for (int i = 0; i < D; i++) {
            r1[i] = r0[(i + 1) & (D - 1)];
            r2[i] = r0[(i + 2) & (D - 1)];
            r3[i] = r0[(i + 3) & (D - 1)];
        }
        r0[SENTINEL_IDX] = 0U;
        r1[SENTINEL_IDX] = 0U;
        r2[SENTINEL_IDX] = 0U;
        r3[SENTINEL_IDX] = 0U;
    }

    /* Clause bank coverage for each of the B disjoint buckets */
    uint64_t cov_st = cfg->seed ^ 0x3C6EF372FE94F82BULL;
    uint32_t dmask = (uint32_t)(D - 1);
    int b0_end = cfg->b0;
    int b1_end = cfg->b0 + cfg->b1;

    for (int b = 0; b < B; b++) {
        ExpertBucket *eb = &m->eb[b];
        for (int c = 0; c < C_ACTIVE; c++) {
            uint8_t bk = (c < b0_end) ? 0U : ((c < b1_end) ? 1U : 2U);
            eb->clause_bank[c] = bk;
            int kind = m->bank_kind[bk];
            if (kind == BK_SINGLE_A) {
                sample_distinct(eb->clause_idx[c], CLAUSE_L, dmask, &cov_st);
                eb->crisp_mask[c] = 0xFFFFU;
            } else if (kind == BK_TRIPLE_ABC) {
                sample_distinct(eb->clause_idx[c],      6, dmask, &cov_st);
                sample_distinct(eb->clause_idx[c] + 6,  5, dmask, &cov_st);
                sample_distinct(eb->clause_idx[c] + 11, 5, dmask, &cov_st);
                eb->crisp_mask[c] = 0xFFFFU;
            } else {
                sample_distinct(eb->clause_idx[c],     8, dmask, &cov_st);
                sample_distinct(eb->clause_idx[c] + 8, 8, dmask, &cov_st);
                eb->crisp_mask[c] = (kind == BK_PAIR_ASLOW) ? 0x00FFU : 0xFFFFU;
            }
        }
        memset(eb->ta_pos, (int)(int8_t)-1, sizeof(eb->ta_pos));
        memset(eb->ta_neg, (int)(int8_t)-1, sizeof(eb->ta_neg));
        memset(eb->w_coarse, 0x88, sizeof(eb->w_coarse));
        memset(eb->w_fine,   0x88, sizeof(eb->w_fine));
        for (int c = 0; c < C_ACTIVE; c++) {
            rebuild_act_lit(m, eb, c);
        }
    }

    memset(m->wh,       0, sizeof(m->wh));
    memset(m->acc_slow, 0, sizeof(m->acc_slow));
    memset(m->x_slow,   0, sizeof(m->x_slow));
    m->rot_slow  = 0;
    m->story_gen = 1U;
    m->story_len = 0U;
    memset(m->h1_gen, 0, sizeof(m->h1_gen));
    memset(m->h2_gen, 0, sizeof(m->h2_gen));
    memset(m->h3_gen, 0, sizeof(m->h3_gen));
    memset(m->h4_gen, 0, sizeof(m->h4_gen));

    uint16_t rst = (uint16_t)(cfg->eos_id >= 0 ? cfg->eos_id : 0);
    m->tok_lag0 = rst;
    m->tok_lag1 = rst;
    m->tok_lag2 = rst;
    m->tok_lag3 = rst;
}

static void model_free(HDModel *m) {
    free(m->hv_bit0);
    free(m->hv_bit1);
    free(m->hv_bit2);
    free(m->hv_bit3);
    free(m->hv_sgn);
    free(m->eb);
}

/* ---------- Bit-Exact Binary Checkpoint Save / Load ---------- */

static int save_checkpoint(const char *path, const HDModel *m, uint64_t rng, int last_ep) {
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open checkpoint %s for write\n", path);
        return -1;
    }
    uint64_t hdr[7];
    hdr[0] = (uint64_t)CKPT_MAGIC;
    hdr[1] = (uint64_t)m->B;
    hdr[2] = (uint64_t)C_ACTIVE;
    hdr[3] = (uint64_t)C_FINE;
    hdr[4] = (uint64_t)m->induct;
    hdr[5] = (uint64_t)last_ep;
    hdr[6] = rng;
    if (fwrite(hdr, sizeof(uint64_t), 7, f) != 7) {
        fclose(f);
        return -1;
    }
    for (int b = 0; b < m->B; b++) {
        const ExpertBucket *eb = &m->eb[b];
        if (fwrite(eb->ta_pos,   1, sizeof(eb->ta_pos),   f) != sizeof(eb->ta_pos) ||
            fwrite(eb->ta_neg,   1, sizeof(eb->ta_neg),   f) != sizeof(eb->ta_neg) ||
            fwrite(eb->w_coarse, 1, sizeof(eb->w_coarse), f) != sizeof(eb->w_coarse) ||
            fwrite(eb->w_fine,   1, sizeof(eb->w_fine),   f) != sizeof(eb->w_fine)) {
            fclose(f);
            return -1;
        }
    }
    if (fwrite(m->wh, 1, sizeof(m->wh), f) != sizeof(m->wh)) {
        fclose(f);
        return -1;
    }
    fclose(f);
    return 0;
}

static int load_checkpoint(const char *path, HDModel *m, uint64_t *out_rng, int *out_last_ep) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open checkpoint %s for read\n", path);
        return -1;
    }
    uint64_t hdr[7];
    if (fread(hdr, sizeof(uint64_t), 7, f) != 7) {
        fclose(f);
        return -1;
    }
    if (hdr[0] != (uint64_t)CKPT_MAGIC || (int)hdr[1] != m->B ||
        (int)hdr[2] != C_ACTIVE || (int)hdr[3] != C_FINE) {
        fprintf(stderr, "ERROR: checkpoint header mismatch\n");
        fclose(f);
        return -1;
    }
    for (int b = 0; b < m->B; b++) {
        ExpertBucket *eb = &m->eb[b];
        if (fread(eb->ta_pos,   1, sizeof(eb->ta_pos),   f) != sizeof(eb->ta_pos) ||
            fread(eb->ta_neg,   1, sizeof(eb->ta_neg),   f) != sizeof(eb->ta_neg) ||
            fread(eb->w_coarse, 1, sizeof(eb->w_coarse), f) != sizeof(eb->w_coarse) ||
            fread(eb->w_fine,   1, sizeof(eb->w_fine),   f) != sizeof(eb->w_fine)) {
            fclose(f);
            return -1;
        }
    }
    if (fread(m->wh, 1, sizeof(m->wh), f) != sizeof(m->wh)) {
        fclose(f);
        return -1;
    }
    fclose(f);
    *out_last_ep = (int)hdr[5];
    *out_rng = hdr[6];
    rebuild_all_caches(m);
    return 0;
}

/* ---------- O(1) Context & 4-Head Bitwise Induction Sidecar ---------- */

static inline uint32_t ind_hash2(uint16_t a, uint16_t b) {
    uint32_t k = ((uint32_t)a << 9) | (uint32_t)b;
    return ((k * 2654435761U) >> 19) & IND_HT_MASK;
}

static inline uint32_t ind_hash3(uint16_t a, uint16_t b, uint16_t c) {
    uint32_t k = ((uint32_t)a << 18) | ((uint32_t)b << 9) | (uint32_t)c;
    return ((k * 2654435761U) >> 19) & IND_HT_MASK;
}

static inline uint32_t ind_hash4(uint16_t a, uint16_t b, uint16_t c, uint16_t d) {
    uint64_t k = ((uint64_t)a << 27) | ((uint64_t)b << 18) | ((uint64_t)c << 9) | (uint64_t)d;
    k ^= k >> 30;
    k *= 0xBF58476D1CE4E5B9ULL;
    k ^= k >> 27;
    return (uint32_t)(k & (uint64_t)IND_HT_MASK);
}

static inline void ind_reset_story(HDModel *m) {
    m->story_gen++;
    if (m->story_gen == 0U) {
        memset(m->h1_gen, 0, sizeof(m->h1_gen));
        memset(m->h2_gen, 0, sizeof(m->h2_gen));
        memset(m->h3_gen, 0, sizeof(m->h3_gen));
        memset(m->h4_gen, 0, sizeof(m->h4_gen));
        m->story_gen = 1U;
    }
    m->story_len = 0U;
}

static void model_reset_ctx(HDModel *m, const Config *cfg) {
    uint16_t rst = (uint16_t)(cfg->eos_id >= 0 ? cfg->eos_id : 0);
    m->tok_lag0 = rst;
    m->tok_lag1 = rst;
    m->tok_lag2 = rst;
    m->tok_lag3 = rst;
    if (m->use_slow) {
        memset(m->acc_slow, 0, (size_t)cfg->dim * sizeof(int16_t));
        memset(m->x_slow, 0, sizeof(m->x_slow));
        m->rot_slow = 0;
    }
    if (m->induct) {
        ind_reset_story(m);
    }
}

static inline void ind_lookup(const HDModel *m, int cand[IND_HEADS]) {
    cand[0] = -1;
    cand[1] = -1;
    cand[2] = -1;
    cand[3] = -1;
    uint32_t slen = m->story_len;
    if (slen < 2U) return;

    uint32_t gen = m->story_gen;
    uint32_t wm  = m->ind_wmask;
    uint32_t win = (uint32_t)m->ind_win;
    uint16_t l0  = m->tok_lag0;

    /* H1: exact 1-gram match */
    if (m->h1_gen[l0] == gen) {
        uint32_t p = m->h1_pos[l0];
        if (p >= 1U && (slen - p) <= (win - 1U) && m->ind_hist[(p - 1U) & wm] == l0) {
            cand[0] = (int)m->ind_hist[p & wm];
        }
    }
    if (slen < 3U) return;

    /* H2: exact 2-gram match */
    uint16_t l1 = m->tok_lag1;
    uint32_t s2 = ind_hash2(l1, l0);
    if (m->h2_gen[s2] == gen) {
        uint32_t p = m->h2_pos[s2];
        if (p >= 2U && (slen - p) <= (win - 2U) &&
            m->ind_hist[(p - 1U) & wm] == l0 &&
            m->ind_hist[(p - 2U) & wm] == l1) {
            cand[1] = (int)m->ind_hist[p & wm];
        }
    }
    if (slen < 4U) return;

    /* H3: exact 3-gram match */
    uint16_t l2 = m->tok_lag2;
    uint32_t s3 = ind_hash3(l2, l1, l0);
    if (m->h3_gen[s3] == gen) {
        uint32_t p = m->h3_pos[s3];
        if (p >= 3U && (slen - p) <= (win - 3U) &&
            m->ind_hist[(p - 1U) & wm] == l0 &&
            m->ind_hist[(p - 2U) & wm] == l1 &&
            m->ind_hist[(p - 3U) & wm] == l2) {
            cand[2] = (int)m->ind_hist[p & wm];
        }
    }
    if (slen < 5U) return;

    /* H4: exact 4-gram match */
    uint16_t l3 = m->tok_lag3;
    uint32_t s4 = ind_hash4(l3, l2, l1, l0);
    if (m->h4_gen[s4] == gen) {
        uint32_t p = m->h4_pos[s4];
        if (p >= 4U && (slen - p) <= (win - 4U) &&
            m->ind_hist[(p - 1U) & wm] == l0 &&
            m->ind_hist[(p - 2U) & wm] == l1 &&
            m->ind_hist[(p - 3U) & wm] == l2 &&
            m->ind_hist[(p - 4U) & wm] == l3) {
            cand[3] = (int)m->ind_hist[p & wm];
        }
    }
}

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
        m->tok_lag3 = tok;
        m->tok_lag2 = tok;
        m->tok_lag1 = tok;
        m->tok_lag0 = tok;
        if (m->use_slow) {
            memset(m->acc_slow, 0, (size_t)cfg->dim * sizeof(int16_t));
            m->rot_slow = 0;
        }
        if (m->induct) {
            ind_reset_story(m);
        }
    } else {
        if (m->induct) {
            uint32_t slen = m->story_len;
            uint32_t gen  = m->story_gen;
            if (slen >= 1U) {
                m->h1_pos[m->tok_lag0] = slen;
                m->h1_gen[m->tok_lag0] = gen;
            }
            if (slen >= 2U) {
                uint32_t s2 = ind_hash2(m->tok_lag1, m->tok_lag0);
                m->h2_pos[s2] = slen;
                m->h2_gen[s2] = gen;
            }
            if (slen >= 3U) {
                uint32_t s3 = ind_hash3(m->tok_lag2, m->tok_lag1, m->tok_lag0);
                m->h3_pos[s3] = slen;
                m->h3_gen[s3] = gen;
            }
            if (slen >= 4U) {
                uint32_t s4 = ind_hash4(m->tok_lag3, m->tok_lag2, m->tok_lag1, m->tok_lag0);
                m->h4_pos[s4] = slen;
                m->h4_gen[s4] = gen;
            }
            m->ind_hist[slen & m->ind_wmask] = tok;
            m->story_len = slen + 1U;
        }
        m->tok_lag3 = m->tok_lag2;
        m->tok_lag2 = m->tok_lag1;
        m->tok_lag1 = m->tok_lag0;
        m->tok_lag0 = tok;
    }

    if (m->use_slow) {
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

/* ---------- Ultra-Fast Active-Bucket Clause Evaluation ---------- */

static inline void eval_bank_single(
    const ExpertBucket *eb,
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
            const uint16_t * __restrict p = eb->pre4[c];
            uint32_t e0 = p[0], e1 = p[1], e2 = p[2], e3 = p[3];
            uint32_t m4 = ((uint32_t)ch_a[e0 >> 1] ^ (e0 & 1U))
                        | ((uint32_t)ch_a[e1 >> 1] ^ (e1 & 1U))
                        | ((uint32_t)ch_a[e2 >> 1] ^ (e2 & 1U))
                        | ((uint32_t)ch_a[e3 >> 1] ^ (e3 & 1U));
            if (m4 != 0U) continue;
            const uint16_t * __restrict aa = eb->act_a[c];
            int na = (int)eb->n_act_a[c];
            uint32_t mism = 0U;
            for (int j = 4; j < na; j++) {
                uint32_t e = aa[j];
                mism |= ((uint32_t)ch_a[e >> 1] ^ (e & 1U));
            }
            if (mism == 0U) {
                fired[nf++] = (uint16_t)c;
                if (c < C_FINE) nff = nf;
            }
        }
    } else {
        for (int c = c_start; c < c_end; c++) {
            int na = (int)eb->n_act_a[c];
            const uint16_t * __restrict aa = eb->act_a[c];
            int mism = 0;
            for (int j = 0; j < na; j++) {
                uint32_t e = aa[j];
                mism += (int)((uint32_t)ch_a[e >> 1] ^ (e & 1U));
            }
            if (mism <= tol) {
                fired[nf++] = (uint16_t)c;
                if (c < C_FINE) nff = nf;
            }
        }
    }
    *p_nf = nf; *p_nf_fine = nff;
}

static inline void eval_bank_pair(
    const ExpertBucket *eb,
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
            const uint16_t * __restrict p = eb->pre4[c];
            uint32_t a0 = p[0], a1 = p[1], b0 = p[2], b1 = p[3];
            uint32_t m4 = ((uint32_t)ch_a[a0 >> 1] ^ (a0 & 1U))
                        | ((uint32_t)ch_a[a1 >> 1] ^ (a1 & 1U))
                        | ((uint32_t)ch_b[b0 >> 1] ^ (b0 & 1U))
                        | ((uint32_t)ch_b[b1 >> 1] ^ (b1 & 1U));
            if (m4 != 0U) continue;
            const uint16_t * __restrict aa = eb->act_a[c];
            const uint16_t * __restrict ab = eb->act_b[c];
            int na = (int)eb->n_act_a[c];
            int nb = (int)eb->n_act_b[c];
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
                if (c < C_FINE) nff = nf;
            }
        }
    } else {
        for (int c = c_start; c < c_end; c++) {
            int na = (int)eb->n_act_a[c];
            int nb = (int)eb->n_act_b[c];
            const uint16_t * __restrict aa = eb->act_a[c];
            const uint16_t * __restrict ab = eb->act_b[c];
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
                if (c < C_FINE) nff = nf;
            }
        }
    }
    *p_nf = nf; *p_nf_fine = nff;
}

static inline void eval_bank_triple(
    const ExpertBucket *eb,
    const uint8_t * __restrict ch_a,
    const uint8_t * __restrict ch_b,
    const uint8_t * __restrict ch_c,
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
            const uint16_t * __restrict p = eb->pre4[c];
            uint32_t a0 = p[0], a1 = p[1], b0 = p[2], c0 = p[3];
            uint32_t m4 = ((uint32_t)ch_a[a0 >> 1] ^ (a0 & 1U))
                        | ((uint32_t)ch_a[a1 >> 1] ^ (a1 & 1U))
                        | ((uint32_t)ch_b[b0 >> 1] ^ (b0 & 1U))
                        | ((uint32_t)ch_c[c0 >> 1] ^ (c0 & 1U));
            if (m4 != 0U) continue;
            const uint16_t * __restrict aa = eb->act_a[c];
            const uint16_t * __restrict ab = eb->act_b[c];
            const uint16_t * __restrict ac = eb->act_c[c];
            int na = (int)eb->n_act_a[c];
            int nb = (int)eb->n_act_b[c];
            int nc = (int)eb->n_act_c[c];
            uint32_t mism = 0U;
            for (int j = 2; j < na; j++) {
                uint32_t e = aa[j];
                mism |= ((uint32_t)ch_a[e >> 1] ^ (e & 1U));
            }
            for (int j = 1; j < nb; j++) {
                uint32_t e = ab[j];
                mism |= ((uint32_t)ch_b[e >> 1] ^ (e & 1U));
            }
            for (int j = 1; j < nc; j++) {
                uint32_t e = ac[j];
                mism |= ((uint32_t)ch_c[e >> 1] ^ (e & 1U));
            }
            if (mism == 0U) {
                fired[nf++] = (uint16_t)c;
                if (c < C_FINE) nff = nf;
            }
        }
    } else {
        for (int c = c_start; c < c_end; c++) {
            int na = (int)eb->n_act_a[c];
            int nb = (int)eb->n_act_b[c];
            int nc = (int)eb->n_act_c[c];
            const uint16_t * __restrict aa = eb->act_a[c];
            const uint16_t * __restrict ab = eb->act_b[c];
            const uint16_t * __restrict ac = eb->act_c[c];
            int mism = 0;
            for (int j = 0; j < na; j++) {
                uint32_t e = aa[j];
                mism += (int)((uint32_t)ch_a[e >> 1] ^ (e & 1U));
            }
            for (int j = 0; j < nb; j++) {
                uint32_t e = ab[j];
                mism += (int)((uint32_t)ch_b[e >> 1] ^ (e & 1U));
            }
            for (int j = 0; j < nc; j++) {
                uint32_t e = ac[j];
                mism += (int)((uint32_t)ch_c[e >> 1] ^ (e & 1U));
            }
            if (mism <= tol) {
                fired[nf++] = (uint16_t)c;
                if (c < C_FINE) nff = nf;
            }
        }
    }
    *p_nf = nf; *p_nf_fine = nff;
}

static inline void eval_bank_dispatch(
    const ExpertBucket *eb,
    int kind,
    const uint8_t *ch_a,
    const uint8_t *ch_b,
    const uint8_t *ch_c,
    const uint8_t *ch_d,
    const uint8_t *ch_slow,
    int c_start,
    int c_end,
    int tol,
    uint16_t * __restrict fired,
    int *p_nf,
    int *p_nf_fine
) {
    if (c_end <= c_start) return;
    if (kind == BK_SINGLE_A) {
        eval_bank_single(eb, ch_a, c_start, c_end, tol, fired, p_nf, p_nf_fine);
    } else if (kind == BK_PAIR_AB) {
        eval_bank_pair(eb, ch_a, ch_b, c_start, c_end, tol, fired, p_nf, p_nf_fine);
    } else if (kind == BK_TRIPLE_ABC) {
        eval_bank_triple(eb, ch_a, ch_b, ch_c, c_start, c_end, tol, fired, p_nf, p_nf_fine);
    } else if (kind == BK_PAIR_ASLOW) {
        eval_bank_pair(eb, ch_a, ch_slow, c_start, c_end, tol, fired, p_nf, p_nf_fine);
    } else {
        eval_bank_pair(eb, ch_a, ch_d, c_start, c_end, tol, fired, p_nf, p_nf_fine);
    }
}

static inline int eval_bucket_clauses(
    const HDModel *m,
    const ExpertBucket *eb,
    const Config *cfg,
    uint16_t * __restrict fired,
    int *out_nf_fine,
    int out_bank_nf[3]
) {
    const uint8_t *ch_a = m->hv_bit0 + (size_t)m->tok_lag0 * ROW_STRIDE;
    const uint8_t *ch_b = m->hv_bit1 + (size_t)m->tok_lag1 * ROW_STRIDE;
    const uint8_t *ch_c = m->hv_bit2 + (size_t)m->tok_lag2 * ROW_STRIDE;
    const uint8_t *ch_d = m->hv_bit3 + (size_t)m->tok_lag3 * ROW_STRIDE;
    const uint8_t *ch_s = m->x_slow;

    int nf = 0, nff = 0;
    int b0_end = m->b0;
    int b1_end = m->b0 + m->b1;

    eval_bank_dispatch(eb, m->bank_kind[0], ch_a, ch_b, ch_c, ch_d, ch_s, 0,      b0_end,   cfg->tol, fired, &nf, &nff);
    int nf0 = nf;
    eval_bank_dispatch(eb, m->bank_kind[1], ch_a, ch_b, ch_c, ch_d, ch_s, b0_end, b1_end,   cfg->tol, fired, &nf, &nff);
    int nf1 = nf - nf0;
    eval_bank_dispatch(eb, m->bank_kind[2], ch_a, ch_b, ch_c, ch_d, ch_s, b1_end, C_ACTIVE, cfg->tol, fired, &nf, &nff);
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

static inline uint32_t gather_clause_bits(const HDModel *m, const ExpertBucket *eb, int c) {
    const uint16_t * __restrict idx = eb->clause_idx[c];
    const uint8_t *ch_a = m->hv_bit0 + (size_t)m->tok_lag0 * ROW_STRIDE;
    int kind = m->bank_kind[eb->clause_bank[c]];
    uint32_t bits = 0U;

    if (kind == BK_SINGLE_A) {
        for (int l = 0; l < 16; l++) bits |= ((uint32_t)ch_a[idx[l]]) << l;
        return bits;
    }
    if (kind == BK_TRIPLE_ABC) {
        const uint8_t *ch_b = m->hv_bit1 + (size_t)m->tok_lag1 * ROW_STRIDE;
        const uint8_t *ch_c = m->hv_bit2 + (size_t)m->tok_lag2 * ROW_STRIDE;
        for (int l = 0;  l < 6;  l++) bits |= ((uint32_t)ch_a[idx[l]]) << l;
        for (int l = 6;  l < 11; l++) bits |= ((uint32_t)ch_b[idx[l]]) << l;
        for (int l = 11; l < 16; l++) bits |= ((uint32_t)ch_c[idx[l]]) << l;
        return bits;
    }
    const uint8_t *ch_other = (kind == BK_PAIR_AB)
        ? (m->hv_bit1 + (size_t)m->tok_lag1 * ROW_STRIDE)
        : ((kind == BK_PAIR_ASLOW) ? m->x_slow : (m->hv_bit3 + (size_t)m->tok_lag3 * ROW_STRIDE));
    for (int l = 0; l < 8;  l++) bits |= ((uint32_t)ch_a[idx[l]]) << l;
    for (int l = 8; l < 16; l++) bits |= ((uint32_t)ch_other[idx[l]]) << l;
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

static inline void ta_type1(const HDModel *m, ExpertBucket *eb, int c, uint32_t cbits, const Config *cfg, uint64_t *rng) {
    uint32_t ip = (uint32_t)eb->inc_pos[c];
    uint32_t in = (uint32_t)eb->inc_neg[c];
    uint32_t cm = (uint32_t)eb->crisp_mask[c];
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

    uint16_t new_ip = (pos_inc | pos_dec) ? apply_ta_delta16(eb->ta_pos[c], pos_inc, pos_dec) : (uint16_t)ip;
    uint16_t new_in = (neg_inc | neg_dec) ? apply_ta_delta16(eb->ta_neg[c], neg_inc, neg_dec) : (uint16_t)in;

    if (new_ip != (uint16_t)ip || new_in != (uint16_t)in) {
        eb->inc_pos[c] = new_ip;
        eb->inc_neg[c] = new_in;
        rebuild_act_lit(m, eb, c);
    }
}

static inline void ta_type2(const HDModel *m, ExpertBucket *eb, int c, uint32_t cbits, const Config *cfg, uint64_t *rng) {
    uint32_t ip = (uint32_t)eb->inc_pos[c];
    uint32_t in = (uint32_t)eb->inc_neg[c];
    uint32_t cm = (uint32_t)eb->crisp_mask[c];
    uint32_t sm = (~cm) & 0xFFFFU;

    uint32_t m_t2 = cm & rand_mask16_pow2(rng, cfg->k_t2_crisp);
    if (sm) m_t2 |= sm & rand_mask16_pow2(rng, cfg->k_t2_slow);

    uint32_t both_exc = (~ip) & (~in) & m_t2;
    uint32_t pos_inc = ((~cbits) & 0xFFFFU) & both_exc;
    uint32_t neg_inc = cbits & both_exc;

    uint16_t new_ip = pos_inc ? apply_ta_delta16(eb->ta_pos[c], pos_inc, 0U) : (uint16_t)ip;
    uint16_t new_in = neg_inc ? apply_ta_delta16(eb->ta_neg[c], neg_inc, 0U) : (uint16_t)in;

    if (new_ip != (uint16_t)ip || new_in != (uint16_t)in) {
        eb->inc_pos[c] = new_ip;
        eb->inc_neg[c] = new_in;
        rebuild_act_lit(m, eb, c);
    }
}

static inline void ta_weaken_unfired(const HDModel *m, ExpertBucket *eb, int c, const Config *cfg, uint64_t *rng) {
    uint8_t bank = eb->clause_bank[c];
    int knf = (bank == 0U) ? cfg->k_nf0 : ((bank == 1U) ? cfg->k_nf1 : cfg->k_nf2);
    uint32_t m_p = rand_mask16_pow2(rng, knf);
    uint32_t m_n = rand_mask16_pow2(rng, knf);

    uint16_t ip = eb->inc_pos[c];
    uint16_t in = eb->inc_neg[c];
    uint16_t new_ip = m_p ? apply_ta_delta16(eb->ta_pos[c], 0U, m_p) : ip;
    uint16_t new_in = m_n ? apply_ta_delta16(eb->ta_neg[c], 0U, m_n) : in;

    if (new_ip != ip || new_in != in) {
        eb->inc_pos[c] = new_ip;
        eb->inc_neg[c] = new_in;
        rebuild_act_lit(m, eb, c);
    }
}

/* ---------- Training Loop (Active-Bucket Bitwise MoE) ---------- */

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

    uint16_t fired[C_ACTIVE];
    uint8_t  is_fired[C_ACTIVE];
    uint32_t cbits_cache[C_ACTIVE];
    uint8_t  cbits_valid[C_ACTIVE];
    memset(is_fired, 0, sizeof(is_fired));

    const int q_gate = cfg->q_gate;
    const uint64_t base_denom     = q_gate ? 4096ULL : (uint64_t)(2 * THRESH_T);
    const uint64_t gate_mask_fire = (base_denom << cfg->w_shift) - 1ULL;
    const uint64_t ind_gate_mask  = (base_denom << (cfg->w_shift + cfg->ind_shift)) - 1ULL;
    const uint64_t ta_gate_mask   = (cfg->ta_shift > 0) ? ((1ULL << cfg->ta_shift) - 1ULL) : 0ULL;
    const int unfire_total_sh     = (q_gate ? 15 : 10) + cfg->w_shift + cfg->ta_shift;
    const uint64_t unfire_mod_m   = (1ULL << unfire_total_sh) - 1ULL;
    const int vmul_f = (cfg->vmul_fine > 0) ? cfg->vmul_fine : cfg->vmul;
    const int vreg_f = (cfg->vreg_fine >= 0) ? cfg->vreg_fine : cfg->vreg;
    const int ta_cap0 = cfg->ta_cap0;
    const int ta_cap1 = cfg->ta_cap1;
    const int ta_cap2 = cfg->ta_cap2;
    const int use_ind = m->induct;
    const uint16_t * __restrict sig_lut = get_sig_lut(cfg->sig_mode);

    for (size_t t = 1; t < n_toks; t++) {
        uint16_t tgt = tokens[t];
        int b = (int)m->tok_bucket[m->tok_lag0];
        ExpertBucket *eb = &m->eb[b];

        int nf_fine = 0;
        int nf_bk[3] = {0, 0, 0};
        int nfires = eval_bucket_clauses(m, eb, cfg, fired, &nf_fine, nf_bk);

        int ind_cand[IND_HEADS] = {-1, -1, -1, -1};
        if (use_ind) {
            ind_lookup(m, ind_cand);
        }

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

            uint8_t *wrow = is_coarse ? eb->w_coarse[slot] : eb->w_fine[slot];
            int nf_use    = is_coarse ? nfires : nf_fine;
            int pool_n    = is_coarse ? C_ACTIVE : C_FINE;
            uint32_t pool_mask = (uint32_t)(pool_n - 1);

            int vote = 0;
            for (int i = 0; i < nf_use; i++) {
                int c = (int)fired[i];
                vote += (int)((wrow[c >> 1] >> ((c & 1) << 2)) & 0x0FU);
            }
            vote -= (nf_use << 3);

            int vv = is_coarse
                   ? scale_vote(vote, nf_use, cfg->vmul, cfg->vreg, cfg->vote_mode)
                   : scale_vote(vote, nf_use, vmul_f, vreg_f, cfg->vote_mode);

            int ind_active[IND_HEADS] = {0, 0, 0, 0};
            int ind_bit[IND_HEADS]    = {0, 0, 0, 0};
            if (use_ind) {
                for (int h = 0; h < IND_HEADS; h++) {
                    int vc = ind_cand[h];
                    if (vc >= 0 && (int)tr->path_nodes[vc][d] == node) {
                        int yb = (int)tr->path_bits[vc][d];
                        ind_active[h] = 1;
                        ind_bit[h] = yb;
                        int wh = (int)m->wh[h][d];
                        vv += yb ? wh : -wh;
                    }
                }
                if (vv < -THRESH_T) vv = -THRESH_T;
                if (vv >  THRESH_T) vv =  THRESH_T;
            }

            int p_upd;
            if (q_gate) {
                int q = (int)sig_lut[vv + 64];
                p_upd = (y == 1) ? (4096 - q) : q;
            } else {
                p_upd = (y == 1) ? (THRESH_T - vv) : (THRESH_T + vv);
            }
            if (p_upd <= 0) continue;

            /* 0. Shared 4-head induction gate weights wh[h][d] in [0..64] */
            if (use_ind) {
                for (int h = 0; h < IND_HEADS; h++) {
                    if (!ind_active[h]) continue;
                    uint64_t ri = xorshift64star(rng);
                    if ((ri & ind_gate_mask) < (uint64_t)p_upd) {
                        int delta = (ind_bit[h] == y) ? 1 : -1;
                        int nw = (int)m->wh[h][d] + delta;
                        if (nw < 0) nw = 0;
                        if (nw > 64) nw = 64;
                        m->wh[h][d] = (int8_t)nw;
                    }
                }
            }

            /* 1. Firing clauses in active bucket b */
            for (int i = 0; i < nf_use; i++) {
                uint64_t rg = xorshift64star(rng);
                if ((rg & gate_mask_fire) >= (uint64_t)p_upd) continue;
                int c = (int)fired[i];
                int old_w = step_w_row(wrow, c, dir);
                if (old_w == 0) continue; /* Recruited from 0 -> dir */
                if (ta_gate_mask == 0ULL || (((rg >> 24) & ta_gate_mask) == 0ULL)) {
                    if ((old_w > 0 && dir > 0) || (old_w < 0 && dir < 0)) {
                        int bk  = (int)eb->clause_bank[c];
                        int cap = (bk == 0) ? ta_cap0 : ((bk == 1) ? ta_cap1 : ta_cap2);
                        int nfb = nf_bk[bk];
                        if (cap <= 0 || nfb <= cap || ((int)((rg >> 32) % (uint64_t)nfb) < cap)) {
                            if (!cbits_valid[c]) {
                                cbits_cache[c] = gather_clause_bits(m, eb, c);
                                cbits_valid[c] = 1U;
                            }
                            ta_type1(m, eb, c, cbits_cache[c], cfg, rng);
                        }
                    } else {
                        if (!cbits_valid[c]) {
                            cbits_cache[c] = gather_clause_bits(m, eb, c);
                            cbits_valid[c] = 1U;
                        }
                        ta_type2(m, eb, c, cbits_cache[c], cfg, rng);
                    }
                }
            }

            /* 2. Exact O(k) randomized !fires weakening in active bucket b */
            uint64_t prod = (uint64_t)pool_n * (uint64_t)p_upd;
            uint64_t r_k  = xorshift64star(rng) & unfire_mod_m;
            int k_trials  = (int)((prod + r_k) >> unfire_total_sh);
            for (int j = 0; j < k_trials; j++) {
                int c = (int)(xorshift64star(rng) & pool_mask);
                if (!is_fired[c]) {
                    ta_weaken_unfired(m, eb, c, cfg, rng);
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
    uint64_t ind_match_cnt[IND_HEADS];
    uint64_t ind_hit_cnt[IND_HEADS];
    uint64_t decode_ns;
    uint64_t bkt_cnt[5];
    uint64_t bkt_loss[5];
    uint64_t fine_zero_cnt;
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
    memset(&res, 0, sizeof(res));
    res.pred_tokens = (n_toks > 1) ? (uint64_t)(n_toks - 1) : 0ULL;
    if (n_toks < 2) return res;

    model_reset_ctx(m, cfg);
    advance_ctx(m, tokens[0], cfg);

    uint16_t fired[C_ACTIVE];
    const int vmul_c = cfg->vmul;
    const int vreg_c = cfg->vreg;
    const int vmul_f = (cfg->vmul_fine > 0) ? cfg->vmul_fine : cfg->vmul;
    const int vreg_f = (cfg->vreg_fine >= 0) ? cfg->vreg_fine : cfg->vreg;
    const int vmode  = cfg->vote_mode;
    const int use_ind = m->induct;
    const uint16_t * __restrict sig_lut = get_sig_lut(cfg->sig_mode);
    uint64_t t0 = now_ns();

    for (size_t t = 1; t < n_toks; t++) {
        uint16_t tgt = tokens[t];
        int b = (int)m->tok_bucket[m->tok_lag0];
        const ExpertBucket *eb = &m->eb[b];

        int nf_fine = 0;
        int nf_bk[3] = {0, 0, 0};
        int nfires = eval_bucket_clauses(m, eb, cfg, fired, &nf_fine, nf_bk);
        res.fire_sum += (uint64_t)nfires;
        res.fire_fine_sum += (uint64_t)nf_fine;
        if (nf_fine == 0) res.fine_zero_cnt++;
        res.bank_fire[0] += (uint64_t)nf_bk[0];
        res.bank_fire[1] += (uint64_t)nf_bk[1];
        res.bank_fire[2] += (uint64_t)nf_bk[2];

        int ind_cand[IND_HEADS] = {-1, -1, -1, -1};
        if (use_ind) {
            ind_lookup(m, ind_cand);
            for (int h = 0; h < IND_HEADS; h++) {
                if (ind_cand[h] >= 0) {
                    res.ind_match_cnt[h]++;
                    if (ind_cand[h] == (int)tgt) res.ind_hit_cnt[h]++;
                }
            }
        }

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
            int node = (int)pnodes[d];
            int slot = (int)tr->node_slot[node];
            int y    = (int)pbits[d];
            const uint8_t * __restrict wrow = eb->w_coarse[slot];
            int vote = 0;
            for (int i = 0; i < nfires; i++) {
                int c = (int)fired[i];
                vote += (int)((wrow[c >> 1] >> ((c & 1) << 2)) & 0x0FU);
            }
            vote -= bias_c;
            int vv = (vmode == 1) ? ((vote * vmul_c) >> 4) : ((vote * vmul_c) / denom_c);
            if (vv < -THRESH_T) vv = -THRESH_T;
            if (vv >  THRESH_T) vv =  THRESH_T;
            if (use_ind) {
                for (int h = 0; h < IND_HEADS; h++) {
                    int vc = ind_cand[h];
                    if (vc >= 0 && (int)tr->path_nodes[vc][d] == node) {
                        int wh = (int)m->wh[h][d];
                        vv += tr->path_bits[vc][d] ? wh : -wh;
                    }
                }
                if (vv < -THRESH_T) vv = -THRESH_T;
                if (vv >  THRESH_T) vv =  THRESH_T;
            }
            int q  = (int)sig_lut[vv + 64];
            /* CRITICAL: Ground-truth branch probability ONLY. Never max(q, 4096 - q). */
            int pq = (y == 1) ? q : (4096 - q);
            c_loss += NLL_Q32_LUT[pq];
        }

        /* Fine nodes: depths 7..8 */
        for (int d = 7; d < TREE_DEPTH; d++) {
            int node = (int)pnodes[d];
            int slot = (int)tr->node_slot[node];
            int y    = (int)pbits[d];
            const uint8_t * __restrict wrow = eb->w_fine[slot];
            int vote = 0;
            for (int i = 0; i < nf_fine; i++) {
                int c = (int)fired[i];
                vote += (int)((wrow[c >> 1] >> ((c & 1) << 2)) & 0x0FU);
            }
            vote -= bias_f;
            int vv = (vmode == 1) ? ((vote * vmul_f) >> 4) : ((vote * vmul_f) / denom_f);
            if (vv < -THRESH_T) vv = -THRESH_T;
            if (vv >  THRESH_T) vv =  THRESH_T;
            if (use_ind) {
                for (int h = 0; h < IND_HEADS; h++) {
                    int vc = ind_cand[h];
                    if (vc >= 0 && (int)tr->path_nodes[vc][d] == node) {
                        int wh = (int)m->wh[h][d];
                        vv += tr->path_bits[vc][d] ? wh : -wh;
                    }
                }
                if (vv < -THRESH_T) vv = -THRESH_T;
                if (vv >  THRESH_T) vv =  THRESH_T;
            }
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
    for (int b = 0; b < m->B; b++) {
        const ExpertBucket *eb = &m->eb[b];
        h = hash_bytes_fnv1a(h, (const uint8_t *)eb->ta_pos,   sizeof(eb->ta_pos));
        h = hash_bytes_fnv1a(h, (const uint8_t *)eb->ta_neg,   sizeof(eb->ta_neg));
        h = hash_bytes_fnv1a(h, (const uint8_t *)eb->w_coarse, sizeof(eb->w_coarse));
        h = hash_bytes_fnv1a(h, (const uint8_t *)eb->w_fine,   sizeof(eb->w_fine));
    }
    if (m->induct) {
        h = hash_bytes_fnv1a(h, (const uint8_t *)m->wh, sizeof(m->wh));
    }
    return h;
}

static void compute_ta_stats(
    const HDModel *m,
    uint64_t *out_polar_sum,
    uint64_t *out_inc_total,
    uint64_t out_bank_inc[3],
    uint64_t out_b1_ch[3]
) {
    uint64_t psum = 0ULL, inc = 0ULL;
    out_bank_inc[0] = out_bank_inc[1] = out_bank_inc[2] = 0ULL;
    out_b1_ch[0] = out_b1_ch[1] = out_b1_ch[2] = 0ULL;
    int b1_triple = (m->bank_kind[1] == BK_TRIPLE_ABC);

    for (int b = 0; b < m->B; b++) {
        const ExpertBucket *eb = &m->eb[b];
        for (int c = 0; c < C_ACTIVE; c++) {
            uint8_t bk = eb->clause_bank[c];
            for (int l = 0; l < CLAUSE_L; l++) {
                int p = (int)eb->ta_pos[c][l];
                int n = (int)eb->ta_neg[c][l];
                psum += (uint64_t)(p < 0 ? -p : p);
                psum += (uint64_t)(n < 0 ? -n : n);
                int add = (p >= 0 ? 1 : 0) + (n >= 0 ? 1 : 0);
                if (add) {
                    inc += (uint64_t)add;
                    out_bank_inc[bk] += (uint64_t)add;
                    if (bk == 1U) {
                        if (b1_triple) {
                            if (l < 6)       out_b1_ch[0] += (uint64_t)add;
                            else if (l < 11) out_b1_ch[1] += (uint64_t)add;
                            else             out_b1_ch[2] += (uint64_t)add;
                        } else {
                            if (l < 8) out_b1_ch[0] += (uint64_t)add;
                            else       out_b1_ch[1] += (uint64_t)add;
                        }
                    }
                }
            }
        }
    }
    *out_polar_sum = psum;
    *out_inc_total = inc;
}

static void populate_synthetic_literals(HDModel *m, int k_per_clause, uint64_t seed) {
    uint64_t st = seed ^ 0x123456789ABCDEF0ULL;
    for (int b = 0; b < m->B; b++) {
        ExpertBucket *eb = &m->eb[b];
        for (int c = 0; c < C_ACTIVE; c++) {
            uint16_t ip = 0U, in = 0U;
            for (int j = 0; j < k_per_clause && j < CLAUSE_L; j++) {
                uint64_t r = splitmix64_next(&st);
                int l = (int)(r & 15ULL);
                if (((ip | in) >> l) & 1U) continue;
                if ((r >> 8) & 1ULL) {
                    eb->ta_pos[c][l] = 64;
                    ip |= (uint16_t)(1U << l);
                } else {
                    eb->ta_neg[c][l] = 64;
                    in |= (uint16_t)(1U << l);
                }
            }
            eb->inc_pos[c] = ip;
            eb->inc_neg[c] = in;
            rebuild_act_lit(m, eb, c);
        }
    }
}

/* ---------- CLI Entry Point ---------- */

int main(int argc, char **argv) {
    init_tables();

    Config cfg;
    cfg.dim = 4096;
    cfg.buckets = 4;
    cfg.ctx_mode = CTX_4GRAM_SLOW;
    cfg.b0 = -1;
    cfg.b1 = -1;
    cfg.b2 = -1;
    cfg.b0_pure_lag0 = 0;
    cfg.tol = 0;
    cfg.slow_sh = 4;
    cfg.sig_mode = 1; /* SIG_LUT_12 */
    cfg.vmul = 16;
    cfg.vreg = 4;
    cfg.vmul_fine = 18;
    cfg.vreg_fine = 2;
    cfg.vote_mode = 0;
    cfg.q_gate = 1;
    cfg.induct = 1;
    cfg.ind_win = 1024;
    cfg.ind_shift = 5;
    cfg.k_mem_crisp = 1;
    cfg.k_fgt_crisp = 2;
    cfg.k_t2_crisp  = 1;
    cfg.k_mem_slow  = 3;
    cfg.k_fgt_slow  = 1;
    cfg.k_t2_slow   = 2;
    cfg.k_nf0 = 6;
    cfg.k_nf1 = 8;
    cfg.k_nf2 = 8;
    cfg.w_shift  = 1;
    cfg.ta_shift = 1;
    cfg.w_anneal = 1;
    cfg.max_w_shift = 5;
    cfg.ta_cap0  = 4;
    cfg.ta_cap1  = 8;
    cfg.ta_cap2  = 4;
    cfg.eos_id   = 2;
    cfg.epochs   = 1;
    cfg.start_epoch = 1;
    cfg.train_tokens = 300000;
    cfg.seed     = 42ULL;
    cfg.eval_untrained = 0;
    cfg.bench_decode_k = 0;

    const char *train_path = "data/train_bpe512.u16";
    const char *val_path   = "data/val_bpe512.u16";
    const char *tree_path  = "data/semfreq_tree.bin";
    const char *rank_path  = "data/tok_rank.u16";
    const char *arm_name   = "hd_v4_run";
    const char *load_ckpt  = NULL;
    const char *save_ckpt  = NULL;
    uint64_t val_bytes     = 276519ULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--arm") == 0 && i + 1 < argc) arm_name = argv[++i];
        else if (strcmp(argv[i], "--dim") == 0 && i + 1 < argc) cfg.dim = atoi(argv[++i]);
        else if (strcmp(argv[i], "--buckets") == 0 && i + 1 < argc) cfg.buckets = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ctx-mode") == 0 && i + 1 < argc) {
            const char *s = argv[++i];
            if (strcmp(s, "2lag") == 0)            cfg.ctx_mode = CTX_2LAG;
            else if (strcmp(s, "4gram_slow") == 0) cfg.ctx_mode = CTX_4GRAM_SLOW;
            else if (strcmp(s, "4lag") == 0)       cfg.ctx_mode = CTX_4LAG;
            else { fprintf(stderr, "Unknown --ctx-mode: %s\n", s); return 1; }
        }
        else if (strcmp(argv[i], "--b0") == 0 && i + 1 < argc) cfg.b0 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--b1") == 0 && i + 1 < argc) cfg.b1 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--b2") == 0 && i + 1 < argc) cfg.b2 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--b0-pure-lag0") == 0 && i + 1 < argc) cfg.b0_pure_lag0 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tol") == 0 && i + 1 < argc) cfg.tol = atoi(argv[++i]);
        else if (strcmp(argv[i], "--slow-sh") == 0 && i + 1 < argc) cfg.slow_sh = atoi(argv[++i]);
        else if (strcmp(argv[i], "--sig-mode") == 0 && i + 1 < argc) cfg.sig_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vmul") == 0 && i + 1 < argc) cfg.vmul = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vreg") == 0 && i + 1 < argc) cfg.vreg = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vmul-fine") == 0 && i + 1 < argc) cfg.vmul_fine = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vreg-fine") == 0 && i + 1 < argc) cfg.vreg_fine = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vote-mode") == 0 && i + 1 < argc) cfg.vote_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--q-gate") == 0 && i + 1 < argc) cfg.q_gate = atoi(argv[++i]);
        else if (strcmp(argv[i], "--induct") == 0 && i + 1 < argc) cfg.induct = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ind-win") == 0 && i + 1 < argc) cfg.ind_win = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ind-shift") == 0 && i + 1 < argc) cfg.ind_shift = atoi(argv[++i]);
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
        else if (strcmp(argv[i], "--max-w-shift") == 0 && i + 1 < argc) cfg.max_w_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ta-cap0") == 0 && i + 1 < argc) cfg.ta_cap0 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ta-cap1") == 0 && i + 1 < argc) cfg.ta_cap1 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ta-cap2") == 0 && i + 1 < argc) cfg.ta_cap2 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--eos-id") == 0 && i + 1 < argc) cfg.eos_id = atoi(argv[++i]);
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) cfg.epochs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--start-epoch") == 0 && i + 1 < argc) cfg.start_epoch = atoi(argv[++i]);
        else if (strcmp(argv[i], "--train-tokens") == 0 && i + 1 < argc) cfg.train_tokens = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) cfg.seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--train") == 0 && i + 1 < argc) train_path = argv[++i];
        else if (strcmp(argv[i], "--val") == 0 && i + 1 < argc) val_path = argv[++i];
        else if (strcmp(argv[i], "--tree") == 0 && i + 1 < argc) tree_path = argv[++i];
        else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) rank_path = argv[++i];
        else if (strcmp(argv[i], "--val-bytes") == 0 && i + 1 < argc) val_bytes = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--eval-untrained") == 0) cfg.eval_untrained = 1;
        else if (strcmp(argv[i], "--bench-decode-k") == 0 && i + 1 < argc) cfg.bench_decode_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--load-ckpt") == 0 && i + 1 < argc) load_ckpt = argv[++i];
        else if (strcmp(argv[i], "--save-ckpt") == 0 && i + 1 < argc) save_ckpt = argv[++i];
        else {
            fprintf(stderr, "Unknown arg: %s\n", argv[i]);
            return 1;
        }
    }

    if (cfg.buckets != 1 && cfg.buckets != 4 && cfg.buckets != 8 &&
        cfg.buckets != 16 && cfg.buckets != 32 && cfg.buckets != 64) {
        fprintf(stderr, "ERROR: --buckets must be in {1, 4, 8, 16, 32, 64}\n");
        return 1;
    }
    if ((cfg.ind_win & (cfg.ind_win - 1)) != 0 || cfg.ind_win < 64 || cfg.ind_win > IND_MAX_WIN) {
        fprintf(stderr, "ERROR: --ind-win must be a power of 2 in [64, %d]\n", IND_MAX_WIN);
        return 1;
    }
    if (cfg.b0 < 0 && cfg.b1 < 0 && cfg.b2 < 0) {
        if (cfg.ctx_mode == CTX_2LAG) {
            cfg.b0 = 512; cfg.b1 = 1536; cfg.b2 = 0;
        } else {
            cfg.b0 = 512; cfg.b1 = 1024; cfg.b2 = 512;
        }
    }
    if (cfg.b0 < 0 || cfg.b1 < 0 || cfg.b2 < 0 || (cfg.b0 + cfg.b1 + cfg.b2) != C_ACTIVE) {
        fprintf(stderr, "ERROR: b0+b1+b2 must equal %d (got %d+%d+%d)\n",
                C_ACTIVE, cfg.b0, cfg.b1, cfg.b2);
        return 1;
    }
    if (cfg.dim != 256 && cfg.dim != 1024 && cfg.dim != 2048 && cfg.dim != 4096) {
        fprintf(stderr, "ERROR: --dim must be in {256, 1024, 2048, 4096}\n");
        return 1;
    }

    SemFreqTree tree;
    if (load_tree(tree_path, &tree) != 0) return 1;

    uint16_t tok_rank[VOCAB_SIZE];
    if (load_tok_rank(rank_path, tok_rank) != 0) return 1;

    size_t n_val = 0;
    uint16_t *val_toks = load_u16_tokens(val_path, 0, &n_val);
    if (!val_toks) return 1;

    size_t n_train = 0;
    uint16_t *train_toks = NULL;
    if (!cfg.eval_untrained && cfg.epochs >= cfg.start_epoch) {
        train_toks = load_u16_tokens(train_path, cfg.train_tokens, &n_train);
        if (!train_toks) {
            free(val_toks);
            return 1;
        }
    }

    HDModel *model = (HDModel *)alloc_aligned_zero(32, sizeof(HDModel));
    model_init(model, &cfg, tok_rank);

    uint64_t rng = cfg.seed ? cfg.seed : 1ULL;
    if (load_ckpt != NULL) {
        int loaded_ep = 0;
        if (load_checkpoint(load_ckpt, model, &rng, &loaded_ep) != 0) {
            model_free(model);
            free(model);
            free(val_toks);
            free(train_toks);
            return 1;
        }
        if (cfg.start_epoch <= loaded_ep) cfg.start_epoch = loaded_ep + 1;
    }

    if (cfg.bench_decode_k > 0) {
        populate_synthetic_literals(model, cfg.bench_decode_k, cfg.seed);
    }

    uint64_t train_ms = 0ULL;
    if (!cfg.eval_untrained && cfg.epochs >= cfg.start_epoch) {
        uint64_t t_start = now_ns();
        for (int ep = cfg.start_epoch; ep <= cfg.epochs; ep++) {
            Config ep_cfg = cfg;
            if (cfg.w_anneal > 0 && ep > 1) {
                int ws = cfg.w_shift + (ep - 1);
                if (cfg.max_w_shift > 0 && ws > cfg.max_w_shift) ws = cfg.max_w_shift;
                ep_cfg.w_shift  = ws;
                ep_cfg.ta_shift = cfg.ta_shift + (ep - 1);
                if (ep_cfg.ta_shift > 7) ep_cfg.ta_shift = 7;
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
            uint64_t fire_x100 = (ep_ev.fire_sum * 10000ULL) / (ep_ev.pred_tokens * (uint64_t)C_ACTIVE);
            uint64_t psum = 0ULL, inct = 0ULL, binc[3], b1ch[3];
            compute_ta_stats(model, &psum, &inct, binc, b1ch);
            uint64_t c_tot = (uint64_t)model->B * (uint64_t)C_ACTIVE;
            uint64_t polar_x100 = (psum * 100ULL) / (c_tot * (uint64_t)(CLAUSE_L * 2));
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
                    (unsigned long long)((inct * 100ULL / c_tot) / 100ULL),
                    (unsigned long long)((inct * 100ULL / c_tot) % 100ULL));
        }
        train_ms = (now_ns() - t_start) / 1000000ULL;
        if (save_ckpt != NULL) {
            if (save_checkpoint(save_ckpt, model, rng, cfg.epochs) != 0) {
                model_free(model);
                free(model);
                free(val_toks);
                free(train_toks);
                return 1;
            }
        }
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

    if (model->induct) {
        fprintf(stderr, "[induct diag] H1=%llu/%llu H2=%llu/%llu H3=%llu/%llu H4=%llu/%llu | wh:",
                (unsigned long long)ev.ind_hit_cnt[0], (unsigned long long)ev.ind_match_cnt[0],
                (unsigned long long)ev.ind_hit_cnt[1], (unsigned long long)ev.ind_match_cnt[1],
                (unsigned long long)ev.ind_hit_cnt[2], (unsigned long long)ev.ind_match_cnt[2],
                (unsigned long long)ev.ind_hit_cnt[3], (unsigned long long)ev.ind_match_cnt[3]);
        for (int h = 0; h < IND_HEADS; h++) {
            fprintf(stderr, " H%d=[", h + 1);
            for (int d = 0; d < TREE_DEPTH; d++) {
                fprintf(stderr, "%s%d", d ? "," : "", (int)model->wh[h][d]);
            }
            fprintf(stderr, "]");
        }
        fprintf(stderr, "\n");
    }

    uint64_t polar_sum = 0ULL, inc_total = 0ULL, bank_inc[3], b1_ch[3];
    compute_ta_stats(model, &polar_sum, &inc_total, bank_inc, b1_ch);
    uint64_t whash = compute_weight_hash(model);

    size_t ta_bytes  = model_ta_bytes(model);
    size_t wc_bytes  = model_w_coarse_bytes(model);
    size_t wf_bytes  = model_w_fine_bytes(model);
    size_t ind_bytes = model_induct_bytes(model);
    size_t model_bytes = model_total_bytes(model);
    uint64_t c_total = (uint64_t)model->B * (uint64_t)C_ACTIVE;

    const char *ctx_name = (cfg.ctx_mode == CTX_2LAG) ? "2lag"
                         : ((cfg.ctx_mode == CTX_4GRAM_SLOW) ? "4gram_slow" : "4lag");

    printf("ARM=%s\n", arm_name);
    printf("CTX_MODE=%s\n", ctx_name);
    printf("D=%d\n", cfg.dim);
    printf("BUCKETS=%d\n", model->B);
    printf("C_ACTIVE=%d\n", C_ACTIVE);
    printf("C_TOTAL=%llu\n", (unsigned long long)c_total);
    printf("C_FINE=%d\n", C_FINE);
    printf("L=%d\n", CLAUSE_L);
    printf("B0=%d\n", cfg.b0);
    printf("B1=%d\n", cfg.b1);
    printf("B2=%d\n", cfg.b2);
    printf("B0_PURE_LAG0=%d\n", cfg.b0_pure_lag0);
    printf("TOL=%d\n", cfg.tol);
    printf("INDUCT=%d\n", model->induct);
    printf("IND_WIN=%d\n", model->ind_win);
    printf("SIG_MODE=%d\n", cfg.sig_mode);
    printf("VMUL=%d\n", cfg.vmul);
    printf("VREG=%d\n", cfg.vreg);
    printf("SEED=%llu\n", (unsigned long long)cfg.seed);
    printf("TRAIN_TOKENS=%llu\n", (unsigned long long)n_train);
    printf("EPOCHS=%d\n", cfg.epochs);
    printf("TA_BYTES=%llu\n", (unsigned long long)ta_bytes);
    printf("W_COARSE_BYTES=%llu\n", (unsigned long long)wc_bytes);
    printf("W_FINE_BYTES=%llu\n", (unsigned long long)wf_bytes);
    printf("IND_BYTES=%llu\n", (unsigned long long)ind_bytes);
    printf("MODEL_BYTES=%llu\n", (unsigned long long)model_bytes);
    printf("LOSS_Q32=%llu\n", (unsigned long long)ev.loss_q32);
    printf("COARSE_LOSS_Q32=%llu\n", (unsigned long long)ev.coarse_loss_q32);
    printf("FINE_LOSS_Q32=%llu\n", (unsigned long long)ev.fine_loss_q32);
    printf("VAL_PRED_TOKENS=%llu\n", (unsigned long long)ev.pred_tokens);
    printf("VAL_BYTES=%llu\n", (unsigned long long)val_bytes);
    printf("FIRE_SUM=%llu\n", (unsigned long long)ev.fire_sum);
    printf("FIRE_FINE_SUM=%llu\n", (unsigned long long)ev.fire_fine_sum);
    printf("FIRE_DEN=%llu\n", (unsigned long long)(ev.pred_tokens * (uint64_t)C_ACTIVE));
    printf("BANK0_FIRE=%llu\n", (unsigned long long)ev.bank_fire[0]);
    printf("BANK1_FIRE=%llu\n", (unsigned long long)ev.bank_fire[1]);
    printf("BANK2_FIRE=%llu\n", (unsigned long long)ev.bank_fire[2]);
    printf("FINE_ZERO_CNT=%llu\n", (unsigned long long)ev.fine_zero_cnt);
    printf("POLAR_SUM=%llu\n", (unsigned long long)polar_sum);
    printf("POLAR_DEN=%llu\n", (unsigned long long)(c_total * (uint64_t)(CLAUSE_L * 2)));
    printf("INC_TOTAL=%llu\n", (unsigned long long)inc_total);
    printf("BANK0_INC=%llu\n", (unsigned long long)bank_inc[0]);
    printf("BANK1_INC=%llu\n", (unsigned long long)bank_inc[1]);
    printf("BANK2_INC=%llu\n", (unsigned long long)bank_inc[2]);
    printf("B1_CH0_INC=%llu\n", (unsigned long long)b1_ch[0]);
    printf("B1_CH1_INC=%llu\n", (unsigned long long)b1_ch[1]);
    printf("B1_CH2_INC=%llu\n", (unsigned long long)b1_ch[2]);
    for (int h = 0; h < IND_HEADS; h++) {
        printf("IND_MATCH_%d=%llu\n", h, (unsigned long long)ev.ind_match_cnt[h]);
        printf("IND_HIT_%d=%llu\n",   h, (unsigned long long)ev.ind_hit_cnt[h]);
    }
    for (int h = 0; h < IND_HEADS; h++) {
        printf("WH_H%d=", h + 1);
        for (int d = 0; d < TREE_DEPTH; d++) {
            printf("%s%d", d ? "," : "", (int)model->wh[h][d]);
        }
        printf("\n");
    }
    printf("DECODE_NS=%llu\n", (unsigned long long)ev.decode_ns);
    printf("TRAIN_MS=%llu\n", (unsigned long long)train_ms);
    printf("WEIGHT_HASH=0x%016llx\n", (unsigned long long)whash);

    model_free(model);
    free(model);
    free(val_toks);
    free(train_toks);
    return 0;
}
