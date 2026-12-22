/*
 * hd_tm_v7_dfa.c — HD-TM v7: Pure-Integer Direct Feedback Alignment (DFA)
 *                  Hidden-Layer Tsetlin Language Model
 *
 * Hard Constraints (Non-Negotiable):
 *   1. ZERO floating point (no FP types, no FP math, 0 FP CPU instructions).
 *   2. Pure Tsetlin / pure integer local learning only (0 BPTT, 0 backprop,
 *      0 weight transport, 0 Adam, 0 shadow weights).
 *   3. True cross-entropy scoring: pq = (y == 1) ? q : (4096 - q).
 *   4. Bit-exact determinism & bit-exact checkpoint save/resume.
 *
 * Architecture:
 *   Layer 1 (DFA Hidden Bit Layer, ZERO SemFreq tree):
 *     - Outputs H in {64, 128} binary hidden bits h_cur[0..H-1], plus
 *       h_prev[0..H-1] and decaying hidden concept EMA h_ema[0..H-1].
 *     - Dedicated clauses per hidden bit j (zero cross-bit TA interference):
 *       B_h Lag-0 routed buckets (C_h = 1024) + 1 shared bucket (C_hs = 768).
 *       Each clause stores 32 B TA states + 1 B int8 vote weight = 33 B.
 *       Total L1 footprint (B_h=4): 4864 * 33 = 160,512 B (156.75 KiB).
 *     - Trained strictly via pure-integer Direct Feedback Alignment:
 *       Layer 2's 9-node Q12 residual errors e_d = (y_d ? 4096 : 0) - q_d are
 *       projected onto h[0..H-1] via a fixed random {-1, +1} integer matrix
 *       B[idx][j] using ONLY integer additions and subtractions (0 multiplies).
 *       The sign of each projected error is the binary target y_h[j] in {0,1},
 *       gated jointly by error magnitude and Tsetlin margin.
 *
 *   Layer 2 (Dual-Key SemFreq Tree Predictor, B=16, d0..4 int8):
 *     - 32 half-buckets * 162,816 B = 5,210,112 B + 36 B H1..H4 induction.
 *     - Combined learned footprint: 5,370,660 B (5.1219 MiB <= 5.1241 MiB).
 *     - Supports three skip modes (--dfa-skip-mode):
 *       0 (lag0)  : L2 reads ONLY [raw Lag-0 || h_cur || h_prev || h_ema],
 *                   table_b routed by hidden bits h_cur[0..3] (zero raw Lag-1/2).
 *       1 (4gram) : L2 Bank 0 = Lag0+Lag1, Bank 1 = Lag0+Lag1+Lag2,
 *                   Bank 2 = Lag0 + h_cur + h_ema (replaces noisy slow bundle).
 *       2 (hybrid): L2 Bank 0 = Lag0+Lag1+h_cur, Bank 1 = 4-gram,
 *                   Bank 2 = Lag0+h_cur+h_ema.
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "hd_luts.h"

#define VOCAB_SIZE       512
#define TREE_DEPTH       9
#define NUM_NODES        511
#define NUM_COARSE       127  /* depths 0..6 */
#define NUM_TOP          31   /* depths 0..4 */
#define NUM_MID          96   /* depths 5..6 */
#define NUM_FINE         384  /* depths 7..8 */
#define C_FULL           2048
#define C_HALF           1024
#define C_FINE_FULL      512
#define C_FINE_HALF      256
#define CLAUSE_L         16
#define THRESH_T         64
#define MAX_DIM          4096
#define ROW_STRIDE       (MAX_DIM + 16)
#define SENTINEL_IDX     MAX_DIM
#define MAX_H            128
#define H_BUF_LEN        (3 * MAX_H)
#define H_SENTINEL       H_BUF_LEN
#define H_BUF_STRIDE     (H_BUF_LEN + 32)
#define L1_H_SHARED_C    768
#define L1_H_ROUTED_C    1024
#define MAX_L1_H_C       2048

/* DFA skip modes for Layer 2 */
#define DFA_SKIP_LAG0    0
#define DFA_SKIP_4GRAM   1
#define DFA_SKIP_HYBRID  2

/* Bank channel kinds */
#define BK_SINGLE_A      0  /* 16 Ch A */
#define BK_PAIR_AB       1  /*  8 Ch A + 8 Ch B */
#define BK_TRIPLE_ABC    2  /*  6 Ch A + 5 Ch B + 5 Ch C */
#define BK_PAIR_ASLOW    3  /*  8 Ch A + 8 Slow */
#define BK_PAIR_AH       4  /*  8 Ch A + 8 h_cur */
#define BK_TRIPLE_AHP    5  /*  6 Ch A + 5 h_cur + 5 h_prev */
#define BK_PAIR_HHEMA    6  /*  8 h_cur + 8 h_ema */
#define BK_TRIPLE_AHEMA  7  /*  6 Ch A + 5 h_cur + 5 h_ema */
#define BK_TRIPLE_ABH    8  /*  6 Ch A + 5 Ch B + 5 h_cur */

/* 4-head induction sidecar constants */
#define IND_HEADS        4
#define IND_HT_SIZE      8192
#define IND_HT_MASK      (IND_HT_SIZE - 1)
#define IND_MAX_WIN      2048
#define CKPT_MAGIC       0x48445438U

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

static void *alloc_aligned_zero(size_t align, size_t nbytes) {
    void *ptr = NULL;
    size_t sz = ((nbytes + align - 1ULL) / align) * align;
    if (sz == 0) sz = align;
    if (posix_memalign(&ptr, align, sz) != 0 || !ptr) {
        fprintf(stderr, "OOM allocating %zu bytes\n", nbytes);
        exit(1);
    }
    memset(ptr, 0, sz);
    return ptr;
}

static inline uint32_t ind_hash2(uint16_t a, uint16_t b) {
    uint32_t x = ((uint32_t)a << 10) ^ (uint32_t)b;
    return ((x * 2654435761U) >> 19) & IND_HT_MASK;
}

static inline uint32_t ind_hash3(uint16_t a, uint16_t b, uint16_t c) {
    uint32_t x = ((uint32_t)a << 18) ^ ((uint32_t)b << 9) ^ (uint32_t)c;
    return ((x * 2246822519U) >> 19) & IND_HT_MASK;
}

static inline uint32_t ind_hash4(uint16_t a, uint16_t b, uint16_t c, uint16_t d) {
    uint32_t x = ((uint32_t)a * 1315423911U) ^ ((uint32_t)b * 2654435761U) ^
                 ((uint32_t)c * 2246822519U) ^ (uint32_t)d;
    return ((x * 3266489917U) >> 19) & IND_HT_MASK;
}

/* ---------- SemFreq 9-Level Tree ---------- */

typedef struct {
    uint16_t path_nodes[VOCAB_SIZE][TREE_DEPTH];
    uint8_t  path_bits[VOCAB_SIZE][TREE_DEPTH];
    int32_t  child_l[NUM_NODES];
    int32_t  child_r[NUM_NODES];
    uint8_t  node_depth[NUM_NODES];
    uint8_t  node_is_coarse[NUM_NODES];
    uint8_t  node_band[NUM_NODES];
    uint16_t node_slot[NUM_NODES];
    uint16_t node_band_slot[NUM_NODES];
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
            if (n >= NUM_NODES) return -1;
            if (tr->node_depth[n] != 0xFFU && tr->node_depth[n] != (uint8_t)d) return -1;
            tr->node_depth[n] = (uint8_t)d;
        }
    }

    uint16_t c_cnt = 0, t_cnt = 0, m_cnt = 0, f_cnt = 0;
    for (int n = 0; n < NUM_NODES; n++) {
        if (tr->node_depth[n] <= 4U) {
            tr->node_is_coarse[n] = 1U;
            tr->node_slot[n] = c_cnt++;
            tr->node_band[n] = 0U;
            tr->node_band_slot[n] = t_cnt++;
        } else if (tr->node_depth[n] <= 6U) {
            tr->node_is_coarse[n] = 1U;
            tr->node_slot[n] = c_cnt++;
            tr->node_band[n] = 1U;
            tr->node_band_slot[n] = m_cnt++;
        } else {
            tr->node_is_coarse[n] = 0U;
            tr->node_slot[n] = f_cnt;
            tr->node_band[n] = 2U;
            tr->node_band_slot[n] = f_cnt++;
        }
    }
    if (c_cnt != NUM_COARSE || t_cnt != NUM_TOP || m_cnt != NUM_MID || f_cnt != NUM_FINE) {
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
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0 || (sz & 1L) != 0) { fclose(f); return NULL; }
    rewind(f);
    size_t n = (size_t)sz / sizeof(uint16_t);
    if (max_toks > 0 && n > max_toks) n = max_toks;
    uint16_t *buf = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, sizeof(uint16_t), n, f) != n) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_n = n;
    return buf;
}

/* ---------- Config & Model Structures ---------- */

typedef struct {
    int dim;                 /* D = 4096 */
    int buckets;             /* L2 B in {1, 4, 8, 16, 32, 64} (default 16) */
    int dual_key;            /* L2 dual-key (default 1) */
    int top_i8;              /* L2 top d0..4 int8 (default 1) */
    int top_wmax;            /* L2 top int8 clamp (default 31) */
    int b0, b1, b2;          /* L2 full-pool bank split (default 512/1280/256) */
    int tol;                 /* L2 mismatch tolerance (default 0) */
    int slow_sh;             /* L1 raw slow bundle shift (default 4) */

    /* Layer 1 DFA Hidden Bit Layer */
    int dfa_h;               /* Number of hidden bits H in {64, 128} (default 64) */
    int dfa_b1;              /* Routed L1 buckets in {0, 4} (default 4 -> 4*1024 + 768 = 160,512 B) */
    int dfa_skip_mode;       /* 0=lag0 only, 1=4gram+h, 2=hybrid */
    int dfa_b_mode;          /* 0=depth B[9][H], 1=node B[511][H] (default 1) */
    int dfa_err_sh;          /* Shift on |proj| to [0..64] (default 7 -> 8192 maps to 64) */
    int dfa_homeo;           /* 1=homeostatic anti-collapse balance nudge (default 1) */
    int dfa_homeo_sh;        /* Shift for homeostatic nudge (default 5 -> bal*32) */
    int h_ema_sh;            /* Decay shift for hidden concept EMA h_ema (default 3) */
    int h_wmax;              /* L1 int8 clause weight clamp (default 15) */
    int h_vmul;              /* L1 hidden vote vmul (default 16) */
    int h_vreg;              /* L1 hidden vote vreg (default 2) */
    int h_k_nf;              /* L1 hidden !fires weakening shift (default 3 -> ~8-12% fire) */
    int h_w_shift;           /* L1 weight update shift (default 0) */
    int h_ta_shift;          /* L1 TA update shift (default 0) */
    int h_ta_cap;            /* L1 lateral inhibition cap per bit (default 3) */
    int h_k_mem;             /* L1 crisp TA mem shift (default 1) */
    int h_k_fgt;             /* L1 crisp TA fgt shift (default 2) */
    int h_k_t2;              /* L1 crisp TA t2 shift (default 1) */
    int h_tol;               /* L1 mismatch tolerance (default 0) */
    int dfa_freeze_l1;       /* 1=random untrained L1 control (no DFA updates to L1) */

    /* Layer 2 readout, induction & optimization */
    int sig_mode;
    int vmul, vreg;
    int vmul_top, vreg_top;
    int vmul_fine, vreg_fine;
    int induct;
    int ind_win;
    int ind_shift;
    int k_mem_crisp, k_fgt_crisp, k_t2_crisp;
    int k_mem_slow,  k_fgt_slow,  k_t2_slow;
    int k_nf0, k_nf1, k_nf2;
    int w_shift;
    int top_w_shift_delta;
    int ta_shift;
    int w_anneal;
    int ta_anneal;
    int max_w_shift;
    int max_ta_shift;
    int ta_cap0, ta_cap1, ta_cap2;
    int half_cap_scale;
    int eos_id;
    int epochs;
    int start_epoch;
    size_t train_tokens;
    uint64_t seed;
    int eval_untrained;
    int bench_decode_k;
    int run_no_h_ablation;
} Config;

typedef struct {
    uint16_t act_a[CLAUSE_L];
    uint16_t act_b[8];
    uint16_t act_c[8];
    uint8_t  n_act_a;
    uint8_t  n_act_b;
    uint8_t  n_act_c;
    uint8_t  pad0;
} ClauseAct;

/* Layer 1 Dedicated Hidden-Bit Tsetlin Pool (33 B per clause: 32 B TA + 1 B int8 weight) */
typedef struct {
    int num_buckets;
    int C;
    int H;
    int c_per_h;
    int b0_end;
    int b1_end;
    int sentinel_idx;

    /* Deterministic clause layout (0 learned bytes) */
    uint16_t  bit_cidx[MAX_H][32];
    uint16_t  *clause_idx;  /* [num_buckets * C * CLAUSE_L] */
    uint16_t  *crisp_mask;  /* [num_buckets * C] */
    uint8_t   *clause_kind; /* [num_buckets * C]: BK_PAIR_AB / BK_TRIPLE_ABC / BK_PAIR_ASLOW */
    uint8_t   *clause_bit;  /* [num_buckets * C]: owning hidden bit j in [0..H-1] */

    /* Learned parameters (strictly accounted in model_l1_bytes) */
    int8_t    *ta_pos;      /* [num_buckets * C * CLAUSE_L] */
    int8_t    *ta_neg;      /* [num_buckets * C * CLAUSE_L] */
    int8_t    *w_h;         /* [num_buckets * C], range [-h_wmax, +h_wmax] */

    /* Derived active-literal caches synced strictly with ta_pos / ta_neg */
    uint16_t  *inc_pos;
    uint16_t  *inc_neg;
    uint16_t  *pre4;
    ClauseAct *act;
} HiddenPool;

/* Layer 2 SemFreq Tree PoolTable (exact v5/v6 byte layout) */
typedef struct {
    int num_buckets;
    int C;
    int C_fine;
    int b0, b1, b2;
    int bank_kind[3];
    int top_i8;
    int sentinel_idx;
    int k_nf[3];
    int ta_cap[3];
    int k_mem_hi, k_fgt_hi, k_t2_hi;
    int k_mem_lo, k_fgt_lo, k_t2_lo;

    uint16_t  *clause_idx;
    uint16_t  *crisp_mask;
    uint8_t   *clause_bank;

    int8_t    *ta_pos;
    int8_t    *ta_neg;
    uint8_t   *w_coarse;
    int8_t    *w_top;
    uint8_t   *w_mid;
    uint8_t   *w_fine;

    uint16_t  *inc_pos;
    uint16_t  *inc_neg;
    uint16_t  *pre4;
    ClauseAct *act;
} PoolTable;

typedef struct {
    int D;
    int B;
    int dual_key;
    int top_i8;
    int top_wmax;
    int dfa_h;
    int dfa_b1;
    int dfa_skip_mode;
    int induct;
    int ind_win;
    uint32_t ind_wmask;

    /* Read-only train-frequency routing tables */
    uint16_t tok_rank[VOCAB_SIZE];
    uint8_t  tok_bucket[VOCAB_SIZE];
    uint8_t  tok_h_bucket[VOCAB_SIZE];

    /* Deterministic startup HVs (0 learned bytes) */
    uint8_t *hv_bit0;
    uint8_t *hv_bit1;
    uint8_t *hv_bit2;
    int8_t  *hv_sgn;

    /* Fixed random {-1, +1} DFA feedback matrices (0 learned bytes) */
    int8_t  dfa_B_depth[TREE_DEPTH][MAX_H];
    int8_t  dfa_B_node[NUM_NODES][MAX_H];

    /* Layer 1 DFA Hidden Bit Pools */
    HiddenPool h_shared; /* Always active: 1 bucket * 768 clauses = 25,344 B */
    HiddenPool h_routed; /* Active iff dfa_b1 > 0: 4 buckets * 1024 clauses = 135,168 B */

    /* Layer 2 SemFreq Tree Pools */
    PoolTable table_a;
    PoolTable table_b;

    /* 4-head induction weights: 36 B */
    int8_t wh[IND_HEADS][TREE_DEPTH];

    /* Runtime Layer 1 raw context state */
    uint16_t tok_lag0, tok_lag1, tok_lag2, tok_lag3;
    int16_t  acc_slow[MAX_DIM] __attribute__((aligned(32)));
    uint8_t  x_slow[ROW_STRIDE] __attribute__((aligned(32)));
    int      rot_slow;

    /* Runtime Hidden Bit state (0 learned bytes, reset on eos_id) */
    uint8_t  x_h_cur[ROW_STRIDE]  __attribute__((aligned(32))); /* only [0..H-1] used + [SENTINEL_IDX]=0 */
    uint8_t  x_h_prev[ROW_STRIDE] __attribute__((aligned(32)));
    uint8_t  x_h_ema[ROW_STRIDE]  __attribute__((aligned(32)));
    int16_t  acc_h_ema[MAX_H];
    int16_t  h_bal[MAX_H];       /* Training-only homeostatic balance tracker (0 learned bytes) */
    uint32_t h_bal_steps;

    /* Runtime O(1) story-scoped 4-head induction sidecar */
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
} DFAModel;

/* ---------- Helpers ---------- */

static inline int step_w_i4_row(uint8_t *row, int c, int dir) {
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

static inline int step_w_i8_row(int8_t *row, int c, int dir, int wmax) {
    int old_v = (int)row[c];
    int new_v = old_v + dir;
    if (new_v < -wmax) new_v = -wmax;
    if (new_v >  wmax) new_v =  wmax;
    row[c] = (int8_t)new_v;
    return old_v;
}

static inline const uint16_t *get_sig_lut(int sig_mode) {
    if (sig_mode == 1) return SIG_LUT_12;
    if (sig_mode == 2) return SIG_LUT_20;
    if (sig_mode == 3) return SIG_LUT_24;
    if (sig_mode == 4) return SIG_LUT_28;
    return SIG_LUT_16;
}

static inline int scale_vote(int vote, int nfires, int vmul, int vreg, int clamp_lim) {
    int denom = vreg + nfires;
    if (denom < 1) denom = 1;
    int vv = (vote * vmul) / denom;
    if (vv < -clamp_lim) vv = -clamp_lim;
    if (vv >  clamp_lim) vv =  clamp_lim;
    return vv;
}

static inline int kind_is_triple(int kind) {
    return (kind == BK_TRIPLE_ABC || kind == BK_TRIPLE_AHP ||
            kind == BK_TRIPLE_AHEMA || kind == BK_TRIPLE_ABH);
}

static inline void rebuild_act_generic(
    const uint16_t *cidx,
    int kind,
    uint16_t ip,
    uint16_t in,
    int sentinel_idx,
    uint16_t *p4,
    ClauseAct *ca
) {
    uint32_t active = (uint32_t)(ip | in);
    uint16_t pad = (uint16_t)(sentinel_idx << 1);

    if (kind == BK_SINGLE_A) {
        int ka = 0;
        while (active) {
            int l = __builtin_ctz(active);
            active &= active - 1U;
            uint16_t want = (uint16_t)((ip >> l) & 1U);
            ca->act_a[ka++] = (uint16_t)((cidx[l] << 1) | want);
        }
        ca->n_act_a = (uint8_t)ka;
        ca->n_act_b = 0U;
        ca->n_act_c = 0U;
        for (int j = 0; j < 4; j++) p4[j] = (j < ka) ? ca->act_a[j] : pad;
    } else if (kind_is_triple(kind)) {
        int ka = 0, kb = 0, kc = 0;
        uint32_t m_a = active & 0x003FU;
        uint32_t m_b = (active >> 6) & 0x001FU;
        uint32_t m_c = (active >> 11) & 0x001FU;
        while (m_a) {
            int l = __builtin_ctz(m_a);
            m_a &= m_a - 1U;
            uint16_t want = (uint16_t)((ip >> l) & 1U);
            ca->act_a[ka++] = (uint16_t)((cidx[l] << 1) | want);
        }
        while (m_b) {
            int h = __builtin_ctz(m_b);
            m_b &= m_b - 1U;
            int l = h + 6;
            uint16_t want = (uint16_t)((ip >> l) & 1U);
            ca->act_b[kb++] = (uint16_t)((cidx[l] << 1) | want);
        }
        while (m_c) {
            int h = __builtin_ctz(m_c);
            m_c &= m_c - 1U;
            int l = h + 11;
            uint16_t want = (uint16_t)((ip >> l) & 1U);
            ca->act_c[kc++] = (uint16_t)((cidx[l] << 1) | want);
        }
        ca->n_act_a = (uint8_t)ka;
        ca->n_act_b = (uint8_t)kb;
        ca->n_act_c = (uint8_t)kc;
        p4[0] = (0 < ka) ? ca->act_a[0] : pad;
        p4[1] = (1 < ka) ? ca->act_a[1] : pad;
        p4[2] = (0 < kb) ? ca->act_b[0] : pad;
        p4[3] = (0 < kc) ? ca->act_c[0] : pad;
    } else {
        int ka = 0, kb = 0;
        uint32_t act_lo = active & 0x00FFU;
        uint32_t act_hi = active >> 8;
        while (act_lo) {
            int l = __builtin_ctz(act_lo);
            act_lo &= act_lo - 1U;
            uint16_t want = (uint16_t)((ip >> l) & 1U);
            ca->act_a[ka++] = (uint16_t)((cidx[l] << 1) | want);
        }
        while (act_hi) {
            int h = __builtin_ctz(act_hi);
            act_hi &= act_hi - 1U;
            int l = h + 8;
            uint16_t want = (uint16_t)((ip >> l) & 1U);
            ca->act_b[kb++] = (uint16_t)((cidx[l] << 1) | want);
        }
        ca->n_act_a = (uint8_t)ka;
        ca->n_act_b = (uint8_t)kb;
        ca->n_act_c = 0U;
        p4[0] = (0 < ka) ? ca->act_a[0] : pad;
        p4[1] = (1 < ka) ? ca->act_a[1] : pad;
        p4[2] = (0 < kb) ? ca->act_b[0] : pad;
        p4[3] = (1 < kb) ? ca->act_b[1] : pad;
    }
}

static inline void rebuild_act_pool(PoolTable *pt, size_t gid) {
    rebuild_act_generic(
        pt->clause_idx + gid * CLAUSE_L,
        pt->bank_kind[pt->clause_bank[gid]],
        pt->inc_pos[gid], pt->inc_neg[gid],
        pt->sentinel_idx,
        pt->pre4 + gid * 4ULL,
        &pt->act[gid]
    );
}

static inline void rebuild_act_hidden(HiddenPool *hp, size_t gid) {
    rebuild_act_generic(
        hp->clause_idx + gid * CLAUSE_L,
        (int)hp->clause_kind[gid],
        hp->inc_pos[gid], hp->inc_neg[gid],
        hp->sentinel_idx,
        hp->pre4 + gid * 4ULL,
        &hp->act[gid]
    );
}

static inline void unpack16_to_bytes(uint32_t mask16, uint8_t out[16]) {
    for (int l = 0; l < 16; l++) {
        out[l] = (uint8_t)((mask16 >> l) & 1U);
    }
}

/* ---------- Footprint Accounting (Strict) ---------- */

static size_t hidden_pool_bytes(const HiddenPool *hp) {
    size_t tot_c = (size_t)hp->num_buckets * (size_t)hp->C;
    size_t ta_b  = tot_c * (size_t)(CLAUSE_L * 2);
    size_t w_b   = tot_c;
    return ta_b + w_b;
}

static size_t pool_total_bytes(const PoolTable *pt) {
    size_t ta_b = (size_t)pt->num_buckets * (size_t)pt->C * (size_t)(CLAUSE_L * 2);
    size_t wc_b = pt->top_i8
                ? ((size_t)pt->num_buckets * NUM_TOP * (size_t)pt->C +
                   (size_t)pt->num_buckets * NUM_MID * (size_t)(pt->C / 2))
                : ((size_t)pt->num_buckets * NUM_COARSE * (size_t)(pt->C / 2));
    size_t wf_b = (size_t)pt->num_buckets * NUM_FINE * (size_t)(pt->C_fine / 2);
    return ta_b + wc_b + wf_b;
}

static size_t model_l1_bytes(const DFAModel *m) {
    size_t s = hidden_pool_bytes(&m->h_shared);
    if (m->dfa_b1 > 0) s += hidden_pool_bytes(&m->h_routed);
    return s;
}

static size_t model_l2_bytes(const DFAModel *m) {
    size_t s = pool_total_bytes(&m->table_a);
    if (m->dual_key) s += pool_total_bytes(&m->table_b);
    return s;
}

static size_t model_induct_bytes(const DFAModel *m) {
    return m->induct ? (size_t)(IND_HEADS * TREE_DEPTH) : 0ULL;
}

static size_t model_total_bytes(const DFAModel *m) {
    return model_l1_bytes(m) + model_l2_bytes(m) + model_induct_bytes(m);
}

/* ---------- Initialization & Free ---------- */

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
                if (dst[j] == cand) { dup = 1; break; }
            }
            if (!dup) break;
        }
        dst[l] = cand;
    }
    sort_u16_range(dst, n);
}

static void hidden_pool_init(
    HiddenPool *hp,
    int num_buckets,
    int C,
    int H,
    uint32_t dmask,
    uint64_t *cov_st
) {
    memset(hp, 0, sizeof(*hp));
    hp->num_buckets = num_buckets;
    hp->C = C;
    hp->H = H;
    hp->c_per_h = C / H;
    hp->sentinel_idx = SENTINEL_IDX;

    size_t tot_c = (size_t)num_buckets * (size_t)C;
    hp->clause_idx  = (uint16_t  *)alloc_aligned_zero(32, tot_c * CLAUSE_L * sizeof(uint16_t));
    hp->crisp_mask  = (uint16_t  *)alloc_aligned_zero(32, tot_c * sizeof(uint16_t));
    hp->clause_kind = (uint8_t   *)alloc_aligned_zero(32, tot_c * sizeof(uint8_t));
    hp->clause_bit  = (uint8_t   *)alloc_aligned_zero(32, tot_c * sizeof(uint8_t));

    hp->ta_pos      = (int8_t    *)alloc_aligned_zero(32, tot_c * CLAUSE_L * sizeof(int8_t));
    hp->ta_neg      = (int8_t    *)alloc_aligned_zero(32, tot_c * CLAUSE_L * sizeof(int8_t));
    hp->w_h         = (int8_t    *)alloc_aligned_zero(32, tot_c * sizeof(int8_t));

    hp->inc_pos     = (uint16_t  *)alloc_aligned_zero(32, tot_c * sizeof(uint16_t));
    hp->inc_neg     = (uint16_t  *)alloc_aligned_zero(32, tot_c * sizeof(uint16_t));
    hp->pre4        = (uint16_t  *)alloc_aligned_zero(32, tot_c * 4ULL * sizeof(uint16_t));
    hp->act         = (ClauseAct *)alloc_aligned_zero(32, tot_c * sizeof(ClauseAct));

    int cph = hp->c_per_h;
    int q0 = cph / 4;          /* 25%: Lag-0 + Lag-1 */
    int q1 = cph / 2;          /* 50%: Lag-0 + Lag-1 + Lag-2 */
    int q2 = cph - q0 - q1;    /* 25%: Lag-0 + Slow Bundle */
    hp->b0_end = H * q0;
    hp->b1_end = H * (q0 + q1);

    int bit_pos[MAX_H];
    memset(bit_pos, 0, sizeof(bit_pos));
    for (int c = 0; c < hp->b0_end; c++) {
        int j = c / q0;
        hp->bit_cidx[j][bit_pos[j]++] = (uint16_t)c;
    }
    for (int c = hp->b0_end; c < hp->b1_end; c++) {
        int j = (c - hp->b0_end) / q1;
        hp->bit_cidx[j][bit_pos[j]++] = (uint16_t)c;
    }
    for (int c = hp->b1_end; c < C; c++) {
        int j = (c - hp->b1_end) / q2;
        hp->bit_cidx[j][bit_pos[j]++] = (uint16_t)c;
    }

    for (int b = 0; b < num_buckets; b++) {
        size_t base = (size_t)b * (size_t)C;
        for (int c = 0; c < C; c++) {
            size_t gid = base + (size_t)c;
            uint16_t *cidx = hp->clause_idx + gid * CLAUSE_L;
            if (c < hp->b0_end) {
                hp->clause_bit[gid] = (uint8_t)(c / q0);
                hp->clause_kind[gid] = BK_PAIR_AB;
                sample_distinct(cidx,     8, dmask, cov_st);
                sample_distinct(cidx + 8, 8, dmask, cov_st);
                hp->crisp_mask[gid] = 0xFFFFU;
            } else if (c < hp->b1_end) {
                hp->clause_bit[gid] = (uint8_t)((c - hp->b0_end) / q1);
                hp->clause_kind[gid] = BK_TRIPLE_ABC;
                sample_distinct(cidx,      6, dmask, cov_st);
                sample_distinct(cidx + 6,  5, dmask, cov_st);
                sample_distinct(cidx + 11, 5, dmask, cov_st);
                hp->crisp_mask[gid] = 0xFFFFU;
            } else {
                hp->clause_bit[gid] = (uint8_t)((c - hp->b1_end) / q2);
                hp->clause_kind[gid] = BK_PAIR_ASLOW;
                sample_distinct(cidx,     8, dmask, cov_st);
                sample_distinct(cidx + 8, 8, dmask, cov_st);
                hp->crisp_mask[gid] = 0x00FFU;
            }
        }
    }

    memset(hp->ta_pos, (int)(int8_t)-1, tot_c * CLAUSE_L);
    memset(hp->ta_neg, (int)(int8_t)-1, tot_c * CLAUSE_L);
    memset(hp->w_h, 0, tot_c);
    for (size_t gid = 0; gid < tot_c; gid++) {
        rebuild_act_hidden(hp, gid);
    }
}

static void hidden_pool_free(HiddenPool *hp) {
    free(hp->clause_idx);
    free(hp->crisp_mask);
    free(hp->clause_kind);
    free(hp->clause_bit);
    free(hp->ta_pos);
    free(hp->ta_neg);
    free(hp->w_h);
    free(hp->inc_pos);
    free(hp->inc_neg);
    free(hp->pre4);
    free(hp->act);
    memset(hp, 0, sizeof(*hp));
}

static void pool_init(
    PoolTable *pt,
    int num_buckets,
    int C,
    int C_fine,
    int b0, int b1, int b2,
    const int bank_kind[3],
    int top_i8,
    const int k_nf[3],
    const int ta_cap[3],
    int k_mem_hi, int k_fgt_hi, int k_t2_hi,
    int k_mem_lo, int k_fgt_lo, int k_t2_lo,
    uint32_t dmask,
    uint32_t hmask,
    uint64_t *cov_st
) {
    memset(pt, 0, sizeof(*pt));
    pt->num_buckets = num_buckets;
    pt->C = C;
    pt->C_fine = C_fine;
    pt->b0 = b0; pt->b1 = b1; pt->b2 = b2;
    pt->top_i8 = top_i8;
    pt->sentinel_idx = SENTINEL_IDX;
    pt->k_mem_hi = k_mem_hi; pt->k_fgt_hi = k_fgt_hi; pt->k_t2_hi = k_t2_hi;
    pt->k_mem_lo = k_mem_lo; pt->k_fgt_lo = k_fgt_lo; pt->k_t2_lo = k_t2_lo;
    for (int k = 0; k < 3; k++) {
        pt->bank_kind[k] = bank_kind[k];
        pt->k_nf[k] = k_nf[k];
        pt->ta_cap[k] = ta_cap[k];
    }

    size_t tot_c = (size_t)num_buckets * (size_t)C;
    pt->clause_idx  = (uint16_t  *)alloc_aligned_zero(32, tot_c * CLAUSE_L * sizeof(uint16_t));
    pt->crisp_mask  = (uint16_t  *)alloc_aligned_zero(32, tot_c * sizeof(uint16_t));
    pt->clause_bank = (uint8_t   *)alloc_aligned_zero(32, tot_c * sizeof(uint8_t));

    pt->ta_pos      = (int8_t    *)alloc_aligned_zero(32, tot_c * CLAUSE_L * sizeof(int8_t));
    pt->ta_neg      = (int8_t    *)alloc_aligned_zero(32, tot_c * CLAUSE_L * sizeof(int8_t));
    if (top_i8) {
        pt->w_top   = (int8_t    *)alloc_aligned_zero(32, (size_t)num_buckets * NUM_TOP * (size_t)C);
        pt->w_mid   = (uint8_t   *)alloc_aligned_zero(32, (size_t)num_buckets * NUM_MID * (size_t)(C / 2));
        memset(pt->w_mid, 0x88, (size_t)num_buckets * NUM_MID * (size_t)(C / 2));
    } else {
        pt->w_coarse = (uint8_t  *)alloc_aligned_zero(32, (size_t)num_buckets * NUM_COARSE * (size_t)(C / 2));
        memset(pt->w_coarse, 0x88, (size_t)num_buckets * NUM_COARSE * (size_t)(C / 2));
    }
    pt->w_fine      = (uint8_t   *)alloc_aligned_zero(32, (size_t)num_buckets * NUM_FINE * (size_t)(C_fine / 2));
    memset(pt->w_fine, 0x88, (size_t)num_buckets * NUM_FINE * (size_t)(C_fine / 2));

    pt->inc_pos     = (uint16_t  *)alloc_aligned_zero(32, tot_c * sizeof(uint16_t));
    pt->inc_neg     = (uint16_t  *)alloc_aligned_zero(32, tot_c * sizeof(uint16_t));
    pt->pre4        = (uint16_t  *)alloc_aligned_zero(32, tot_c * 4ULL * sizeof(uint16_t));
    pt->act         = (ClauseAct *)alloc_aligned_zero(32, tot_c * sizeof(ClauseAct));

    int b0_end = b0;
    int b1_end = b0 + b1;
    for (int b = 0; b < num_buckets; b++) {
        size_t base = (size_t)b * (size_t)C;
        for (int c = 0; c < C; c++) {
            size_t gid = base + (size_t)c;
            uint8_t bk = (c < b0_end) ? 0U : ((c < b1_end) ? 1U : 2U);
            pt->clause_bank[gid] = bk;
            int kind = pt->bank_kind[bk];
            uint16_t *cidx = pt->clause_idx + gid * CLAUSE_L;

            if (kind == BK_PAIR_AB) {
                sample_distinct(cidx,     8, dmask, cov_st);
                sample_distinct(cidx + 8, 8, dmask, cov_st);
                pt->crisp_mask[gid] = 0xFFFFU;
            } else if (kind == BK_TRIPLE_ABC) {
                sample_distinct(cidx,      6, dmask, cov_st);
                sample_distinct(cidx + 6,  5, dmask, cov_st);
                sample_distinct(cidx + 11, 5, dmask, cov_st);
                pt->crisp_mask[gid] = 0xFFFFU;
            } else if (kind == BK_PAIR_AH) {
                sample_distinct(cidx,     8, dmask, cov_st);
                sample_distinct(cidx + 8, 8, hmask, cov_st);
                pt->crisp_mask[gid] = 0xFFFFU;
            } else if (kind == BK_TRIPLE_AHP) {
                sample_distinct(cidx,      6, dmask, cov_st);
                sample_distinct(cidx + 6,  5, hmask, cov_st);
                sample_distinct(cidx + 11, 5, hmask, cov_st);
                pt->crisp_mask[gid] = 0xFFFFU;
            } else if (kind == BK_PAIR_HHEMA) {
                sample_distinct(cidx,     8, hmask, cov_st);
                sample_distinct(cidx + 8, 8, hmask, cov_st);
                pt->crisp_mask[gid] = 0x00FFU;
            } else if (kind == BK_TRIPLE_AHEMA) {
                sample_distinct(cidx,      6, dmask, cov_st);
                sample_distinct(cidx + 6,  5, hmask, cov_st);
                sample_distinct(cidx + 11, 5, hmask, cov_st);
                pt->crisp_mask[gid] = 0x07FFU;
            } else if (kind == BK_TRIPLE_ABH) {
                sample_distinct(cidx,      6, dmask, cov_st);
                sample_distinct(cidx + 6,  5, dmask, cov_st);
                sample_distinct(cidx + 11, 5, hmask, cov_st);
                pt->crisp_mask[gid] = 0xFFFFU;
            } else {
                sample_distinct(cidx,     8, dmask, cov_st);
                sample_distinct(cidx + 8, 8, dmask, cov_st);
                pt->crisp_mask[gid] = 0x00FFU;
            }
        }
    }

    memset(pt->ta_pos, (int)(int8_t)-1, tot_c * CLAUSE_L);
    memset(pt->ta_neg, (int)(int8_t)-1, tot_c * CLAUSE_L);
    for (size_t gid = 0; gid < tot_c; gid++) {
        rebuild_act_pool(pt, gid);
    }
}

static void pool_free(PoolTable *pt) {
    free(pt->clause_idx);
    free(pt->crisp_mask);
    free(pt->clause_bank);
    free(pt->ta_pos);
    free(pt->ta_neg);
    free(pt->w_coarse);
    free(pt->w_top);
    free(pt->w_mid);
    free(pt->w_fine);
    free(pt->inc_pos);
    free(pt->inc_neg);
    free(pt->pre4);
    free(pt->act);
    memset(pt, 0, sizeof(*pt));
}

static inline int scale_half_cap(int cap, int do_scale) {
    if (cap <= 0 || !do_scale) return cap;
    return (cap + 1) / 2;
}

static void model_init(DFAModel *m, const Config *cfg, const uint16_t tok_rank[VOCAB_SIZE]) {
    int D = cfg->dim;
    int B = cfg->buckets;
    int H = cfg->dfa_h;

    m->D = D;
    m->B = B;
    m->dual_key = cfg->dual_key;
    m->top_i8 = cfg->top_i8;
    m->top_wmax = cfg->top_wmax;
    m->dfa_h = H;
    m->dfa_b1 = cfg->dfa_b1;
    m->dfa_skip_mode = cfg->dfa_skip_mode;
    m->induct = cfg->induct;
    m->ind_win = cfg->ind_win;
    m->ind_wmask = (uint32_t)(cfg->ind_win - 1);

    uint32_t bmask = (uint32_t)(B - 1);
    uint32_t hbmask = (cfg->dfa_b1 > 0) ? (uint32_t)(cfg->dfa_b1 - 1) : 0U;
    for (int v = 0; v < VOCAB_SIZE; v++) {
        m->tok_rank[v] = tok_rank[v];
        m->tok_bucket[v] = (uint8_t)(tok_rank[v] & bmask);
        m->tok_h_bucket[v] = (uint8_t)(tok_rank[v] & hbmask);
    }

    /* Deterministic token hypervectors (0 learned bytes) */
    m->hv_bit0 = (uint8_t *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * ROW_STRIDE);
    m->hv_bit1 = (uint8_t *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * ROW_STRIDE);
    m->hv_bit2 = (uint8_t *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * ROW_STRIDE);
    m->hv_sgn  = (int8_t  *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * (size_t)D);

    uint64_t hv_st = cfg->seed ^ 0xA5A5A5A55A5A5A5AULL;
    int n_words = D >> 6;
    for (int v = 0; v < VOCAB_SIZE; v++) {
        uint8_t *b0 = m->hv_bit0 + (size_t)v * ROW_STRIDE;
        uint8_t *b1 = m->hv_bit1 + (size_t)v * ROW_STRIDE;
        uint8_t *b2 = m->hv_bit2 + (size_t)v * ROW_STRIDE;
        int8_t  *hs = m->hv_sgn  + (size_t)v * (size_t)D;
        for (int w = 0; w < n_words; w++) {
            uint64_t bits = splitmix64_next(&hv_st);
            for (int b = 0; b < 64; b++) {
                int i = (w << 6) + b;
                uint8_t bit = (uint8_t)((bits >> b) & 1ULL);
                b0[i] = bit;
                hs[i] = bit ? (int8_t)16 : (int8_t)-16;
            }
        }
        b0[SENTINEL_IDX] = 0U;
        for (int i = 0; i < D; i++) {
            b1[i] = b0[(i - 1) & (D - 1)];
            b2[i] = b0[(i - 2) & (D - 1)];
        }
        b1[SENTINEL_IDX] = 0U;
        b2[SENTINEL_IDX] = 0U;
    }

    /* Fixed random balanced {-1, +1} DFA feedback matrices (0 learned bytes) */
    uint64_t dfa_st = cfg->seed ^ 0x6A09E667F3BCC908ULL;
    for (int d = 0; d < TREE_DEPTH; d++) {
        for (int j = 0; j < H; j++) {
            m->dfa_B_depth[d][j] = (splitmix64_next(&dfa_st) & 1ULL) ? (int8_t)1 : (int8_t)-1;
        }
    }
    for (int n = 0; n < NUM_NODES; n++) {
        for (int j = 0; j < H; j++) {
            m->dfa_B_node[n][j] = (splitmix64_next(&dfa_st) & 1ULL) ? (int8_t)1 : (int8_t)-1;
        }
    }
    /* Ensure root node (n=0) has an exact 50/50 split of +1 / -1 across H */
    for (int j = 0; j < H; j++) {
        m->dfa_B_node[0][j]  = (j & 1) ? (int8_t)1 : (int8_t)-1;
        m->dfa_B_depth[0][j] = (j & 1) ? (int8_t)1 : (int8_t)-1;
    }

    /* Initialize Layer 1 DFA Hidden Bit Pools */
    uint64_t l1_cov = cfg->seed ^ 0xBB67AE8584CAA73BULL;
    uint32_t dmask = (uint32_t)(D - 1);
    uint32_t hmask = (uint32_t)(H - 1);
    hidden_pool_init(&m->h_shared, 1, L1_H_SHARED_C, H, dmask, &l1_cov);
    if (cfg->dfa_b1 > 0) {
        hidden_pool_init(&m->h_routed, cfg->dfa_b1, L1_H_ROUTED_C, H, dmask, &l1_cov);
    }

    /* Initialize Layer 2 SemFreq Tree Pools */
    int l2_bkind[3];
    if (cfg->dfa_skip_mode == DFA_SKIP_LAG0) {
        l2_bkind[0] = BK_PAIR_AH;      /* Bank 0 (coarse+fine): 8 Lag-0 + 8 h_cur */
        l2_bkind[1] = BK_TRIPLE_AHP;   /* Bank 1 (coarse): 6 Lag-0 + 5 h_cur + 5 h_prev */
        l2_bkind[2] = BK_PAIR_HHEMA;   /* Bank 2 (coarse): 8 h_cur + 8 h_ema (pure hidden!) */
    } else if (cfg->dfa_skip_mode == DFA_SKIP_4GRAM) {
        l2_bkind[0] = BK_PAIR_AB;      /* Bank 0 (coarse+fine): 8 Lag-0 + 8 Lag-1 */
        l2_bkind[1] = BK_TRIPLE_ABC;   /* Bank 1 (coarse): 6 Lag-0 + 5 Lag-1 + 5 Lag-2 */
        l2_bkind[2] = BK_TRIPLE_AHEMA; /* Bank 2 (coarse): 6 Lag-0 + 5 h_cur + 5 h_ema */
    } else {
        l2_bkind[0] = BK_TRIPLE_ABH;   /* Bank 0 (coarse+fine): 6 Lag-0 + 5 Lag-1 + 5 h_cur */
        l2_bkind[1] = BK_TRIPLE_ABC;   /* Bank 1 (coarse): 6 Lag-0 + 5 Lag-1 + 5 Lag-2 */
        l2_bkind[2] = BK_TRIPLE_AHEMA; /* Bank 2 (coarse): 6 Lag-0 + 5 h_cur + 5 h_ema */
    }

    uint64_t l2_cov = cfg->seed ^ 0x3C6EF372FE94F82BULL;
    int knf_r[3] = {cfg->k_nf0, cfg->k_nf1, cfg->k_nf2};
    int cap_full[3] = {cfg->ta_cap0, cfg->ta_cap1, cfg->ta_cap2};
    int cap_half[3] = {
        scale_half_cap(cfg->ta_cap0, cfg->half_cap_scale),
        scale_half_cap(cfg->ta_cap1, cfg->half_cap_scale),
        scale_half_cap(cfg->ta_cap2, cfg->half_cap_scale)
    };

    if (!cfg->dual_key) {
        pool_init(&m->table_a, B, C_FULL, C_FINE_FULL,
                  cfg->b0, cfg->b1, cfg->b2, l2_bkind,
                  cfg->top_i8, knf_r, cap_full,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  cfg->k_mem_slow,  cfg->k_fgt_slow,  cfg->k_t2_slow,
                  dmask, hmask, &l2_cov);
    } else {
        int hb0 = cfg->b0 / 2;
        int hb1 = cfg->b1 / 2;
        int hb2 = C_HALF - hb0 - hb1;
        pool_init(&m->table_a, B, C_HALF, C_FINE_HALF,
                  hb0, hb1, hb2, l2_bkind,
                  cfg->top_i8, knf_r, cap_half,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  cfg->k_mem_slow,  cfg->k_fgt_slow,  cfg->k_t2_slow,
                  dmask, hmask, &l2_cov);
        pool_init(&m->table_b, B, C_HALF, C_FINE_HALF,
                  hb0, hb1, hb2, l2_bkind,
                  cfg->top_i8, knf_r, cap_half,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  cfg->k_mem_slow,  cfg->k_fgt_slow,  cfg->k_t2_slow,
                  dmask, hmask, &l2_cov);
    }

    memset(m->wh, 0, sizeof(m->wh));
    memset(m->acc_slow, 0, sizeof(m->acc_slow));
    memset(m->x_slow, 0, sizeof(m->x_slow));
    memset(m->x_h_cur, 0, sizeof(m->x_h_cur));
    memset(m->x_h_prev, 0, sizeof(m->x_h_prev));
    memset(m->x_h_ema, 0, sizeof(m->x_h_ema));
    memset(m->acc_h_ema, 0, sizeof(m->acc_h_ema));
    memset(m->h_bal, 0, sizeof(m->h_bal));
    m->h_bal_steps = 0U;
    m->rot_slow = 0;
    m->story_gen = 1U;
    m->story_len = 0U;
    memset(m->h1_gen, 0, sizeof(m->h1_gen));
    memset(m->h2_gen, 0, sizeof(m->h2_gen));
    memset(m->h3_gen, 0, sizeof(m->h3_gen));
    memset(m->h4_gen, 0, sizeof(m->h4_gen));

    uint16_t rst = (uint16_t)(cfg->eos_id >= 0 ? cfg->eos_id : 0);
    m->tok_lag0 = m->tok_lag1 = m->tok_lag2 = m->tok_lag3 = rst;
}

static void model_free(DFAModel *m) {
    free(m->hv_bit0);
    free(m->hv_bit1);
    free(m->hv_bit2);
    free(m->hv_sgn);
    hidden_pool_free(&m->h_shared);
    if (m->dfa_b1 > 0) hidden_pool_free(&m->h_routed);
    pool_free(&m->table_a);
    if (m->dual_key) pool_free(&m->table_b);
}

/* ---------- Bit-Exact Checkpoint Save & Load ---------- */

static int write_hidden_ckpt(FILE *f, const HiddenPool *hp) {
    size_t tot_c = (size_t)hp->num_buckets * (size_t)hp->C;
    size_t ta_b  = tot_c * CLAUSE_L;
    if (fwrite(hp->ta_pos, 1, ta_b, f) != ta_b) return -1;
    if (fwrite(hp->ta_neg, 1, ta_b, f) != ta_b) return -1;
    if (fwrite(hp->w_h,    1, tot_c, f) != tot_c) return -1;
    return 0;
}

static int read_hidden_ckpt(FILE *f, HiddenPool *hp) {
    size_t tot_c = (size_t)hp->num_buckets * (size_t)hp->C;
    size_t ta_b  = tot_c * CLAUSE_L;
    if (fread(hp->ta_pos, 1, ta_b, f) != ta_b) return -1;
    if (fread(hp->ta_neg, 1, ta_b, f) != ta_b) return -1;
    if (fread(hp->w_h,    1, tot_c, f) != tot_c) return -1;
    for (size_t gid = 0; gid < tot_c; gid++) {
        uint16_t ip = 0U, in = 0U;
        const int8_t *tp = hp->ta_pos + gid * CLAUSE_L;
        const int8_t *tn = hp->ta_neg + gid * CLAUSE_L;
        for (int l = 0; l < CLAUSE_L; l++) {
            if (tp[l] >= 0) ip |= (uint16_t)(1U << l);
            if (tn[l] >= 0) in |= (uint16_t)(1U << l);
        }
        hp->inc_pos[gid] = ip;
        hp->inc_neg[gid] = in;
        rebuild_act_hidden(hp, gid);
    }
    return 0;
}

static int write_pool_ckpt(FILE *f, const PoolTable *pt) {
    size_t ta_b = (size_t)pt->num_buckets * (size_t)pt->C * CLAUSE_L;
    if (fwrite(pt->ta_pos, 1, ta_b, f) != ta_b) return -1;
    if (fwrite(pt->ta_neg, 1, ta_b, f) != ta_b) return -1;
    if (pt->top_i8) {
        size_t wt_b = (size_t)pt->num_buckets * NUM_TOP * (size_t)pt->C;
        size_t wm_b = (size_t)pt->num_buckets * NUM_MID * (size_t)(pt->C / 2);
        if (fwrite(pt->w_top, 1, wt_b, f) != wt_b) return -1;
        if (fwrite(pt->w_mid, 1, wm_b, f) != wm_b) return -1;
    } else {
        size_t wc_b = (size_t)pt->num_buckets * NUM_COARSE * (size_t)(pt->C / 2);
        if (fwrite(pt->w_coarse, 1, wc_b, f) != wc_b) return -1;
    }
    size_t wf_b = (size_t)pt->num_buckets * NUM_FINE * (size_t)(pt->C_fine / 2);
    if (fwrite(pt->w_fine, 1, wf_b, f) != wf_b) return -1;
    return 0;
}

static int read_pool_ckpt(FILE *f, PoolTable *pt) {
    size_t tot_c = (size_t)pt->num_buckets * (size_t)pt->C;
    size_t ta_b  = tot_c * CLAUSE_L;
    if (fread(pt->ta_pos, 1, ta_b, f) != ta_b) return -1;
    if (fread(pt->ta_neg, 1, ta_b, f) != ta_b) return -1;
    if (pt->top_i8) {
        size_t wt_b = (size_t)pt->num_buckets * NUM_TOP * (size_t)pt->C;
        size_t wm_b = (size_t)pt->num_buckets * NUM_MID * (size_t)(pt->C / 2);
        if (fread(pt->w_top, 1, wt_b, f) != wt_b) return -1;
        if (fread(pt->w_mid, 1, wm_b, f) != wm_b) return -1;
    } else {
        size_t wc_b = (size_t)pt->num_buckets * NUM_COARSE * (size_t)(pt->C / 2);
        if (fread(pt->w_coarse, 1, wc_b, f) != wc_b) return -1;
    }
    size_t wf_b = (size_t)pt->num_buckets * NUM_FINE * (size_t)(pt->C_fine / 2);
    if (fread(pt->w_fine, 1, wf_b, f) != wf_b) return -1;
    for (size_t gid = 0; gid < tot_c; gid++) {
        uint16_t ip = 0U, in = 0U;
        const int8_t *tp = pt->ta_pos + gid * CLAUSE_L;
        const int8_t *tn = pt->ta_neg + gid * CLAUSE_L;
        for (int l = 0; l < CLAUSE_L; l++) {
            if (tp[l] >= 0) ip |= (uint16_t)(1U << l);
            if (tn[l] >= 0) in |= (uint16_t)(1U << l);
        }
        pt->inc_pos[gid] = ip;
        pt->inc_neg[gid] = in;
        rebuild_act_pool(pt, gid);
    }
    return 0;
}

static int save_checkpoint(const char *path, const DFAModel *m, uint64_t rng, int last_ep) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t hdr[10] = {
        CKPT_MAGIC, (uint32_t)m->B, (uint32_t)m->dual_key, (uint32_t)m->top_i8,
        (uint32_t)m->dfa_h, (uint32_t)m->dfa_b1, (uint32_t)m->dfa_skip_mode,
        (uint32_t)m->induct, (uint32_t)last_ep, 0U
    };
    if (fwrite(hdr, sizeof(uint32_t), 10, f) != 10) { fclose(f); return -1; }
    if (fwrite(&rng, sizeof(uint64_t), 1, f) != 1) { fclose(f); return -1; }
    if (fwrite(m->h_bal, sizeof(int16_t), MAX_H, f) != MAX_H) { fclose(f); return -1; }
    if (fwrite(&m->h_bal_steps, sizeof(uint32_t), 1, f) != 1) { fclose(f); return -1; }
    if (write_hidden_ckpt(f, &m->h_shared) != 0) { fclose(f); return -1; }
    if (m->dfa_b1 > 0 && write_hidden_ckpt(f, &m->h_routed) != 0) { fclose(f); return -1; }
    if (write_pool_ckpt(f, &m->table_a) != 0) { fclose(f); return -1; }
    if (m->dual_key && write_pool_ckpt(f, &m->table_b) != 0) { fclose(f); return -1; }
    if (fwrite(m->wh, 1, sizeof(m->wh), f) != sizeof(m->wh)) { fclose(f); return -1; }
    fclose(f);
    return 0;
}

static int load_checkpoint(const char *path, DFAModel *m, uint64_t *out_rng, int *out_last_ep) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t hdr[10];
    if (fread(hdr, sizeof(uint32_t), 10, f) != 10) { fclose(f); return -1; }
    if (hdr[0] != CKPT_MAGIC || hdr[1] != (uint32_t)m->B || hdr[2] != (uint32_t)m->dual_key ||
        hdr[3] != (uint32_t)m->top_i8 || hdr[4] != (uint32_t)m->dfa_h ||
        hdr[5] != (uint32_t)m->dfa_b1 || hdr[6] != (uint32_t)m->dfa_skip_mode ||
        hdr[7] != (uint32_t)m->induct) {
        fprintf(stderr, "ERROR: DFA checkpoint mismatch\n");
        fclose(f);
        return -1;
    }
    uint64_t rng = 0ULL;
    if (fread(&rng, sizeof(uint64_t), 1, f) != 1) { fclose(f); return -1; }
    if (fread(m->h_bal, sizeof(int16_t), MAX_H, f) != MAX_H) { fclose(f); return -1; }
    if (fread(&m->h_bal_steps, sizeof(uint32_t), 1, f) != 1) { fclose(f); return -1; }
    if (read_hidden_ckpt(f, &m->h_shared) != 0) { fclose(f); return -1; }
    if (m->dfa_b1 > 0 && read_hidden_ckpt(f, &m->h_routed) != 0) { fclose(f); return -1; }
    if (read_pool_ckpt(f, &m->table_a) != 0) { fclose(f); return -1; }
    if (m->dual_key && read_pool_ckpt(f, &m->table_b) != 0) { fclose(f); return -1; }
    if (fread(m->wh, 1, sizeof(m->wh), f) != sizeof(m->wh)) { fclose(f); return -1; }
    fclose(f);
    *out_rng = rng;
    *out_last_ep = (int)hdr[8];
    return 0;
}

/* ---------- Context, Induction & Hidden State Reset / Advance ---------- */

static inline void ind_reset_story(DFAModel *m) {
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

static inline void reset_hidden_state(DFAModel *m) {
    memset(m->x_h_cur,  0, (size_t)m->dfa_h);
    memset(m->x_h_prev, 0, (size_t)m->dfa_h);
    memset(m->x_h_ema,  0, (size_t)m->dfa_h);
    memset(m->acc_h_ema, 0, (size_t)m->dfa_h * sizeof(int16_t));
    m->x_h_cur[SENTINEL_IDX]  = 0U;
    m->x_h_prev[SENTINEL_IDX] = 0U;
    m->x_h_ema[SENTINEL_IDX]  = 0U;
}

static void model_reset_ctx(DFAModel *m, const Config *cfg) {
    uint16_t rst = (uint16_t)(cfg->eos_id >= 0 ? cfg->eos_id : 0);
    m->tok_lag0 = m->tok_lag1 = m->tok_lag2 = m->tok_lag3 = rst;
    memset(m->acc_slow, 0, (size_t)cfg->dim * sizeof(int16_t));
    memset(m->x_slow, 0, sizeof(m->x_slow));
    m->rot_slow = 0;
    reset_hidden_state(m);
    if (m->induct) ind_reset_story(m);
}

static inline void ind_lookup(const DFAModel *m, int cand[IND_HEADS]) {
    cand[0] = cand[1] = cand[2] = cand[3] = -1;
    uint32_t slen = m->story_len;
    if (slen < 2U) return;

    uint32_t gen = m->story_gen;
    uint32_t wm  = m->ind_wmask;
    uint32_t win = (uint32_t)m->ind_win;
    uint16_t l0  = m->tok_lag0;

    if (m->h1_gen[l0] == gen) {
        uint32_t p = m->h1_pos[l0];
        if (p >= 1U && (slen - p) <= (win - 1U) && m->ind_hist[(p - 1U) & wm] == l0) {
            cand[0] = (int)m->ind_hist[p & wm];
        }
    }
    if (slen < 3U) return;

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

static inline void advance_ctx(DFAModel *m, uint16_t tok, const Config *cfg) {
    if (cfg->eos_id >= 0 && (int)tok == cfg->eos_id) {
        m->tok_lag3 = m->tok_lag2 = m->tok_lag1 = m->tok_lag0 = tok;
        memset(m->acc_slow, 0, (size_t)cfg->dim * sizeof(int16_t));
        m->rot_slow = 0;
        reset_hidden_state(m);
        if (m->induct) ind_reset_story(m);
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

    int D = cfg->dim;
    int rot = (m->rot_slow + 1) & (D - 1);
    m->rot_slow = rot;
    int tail = D - rot;
    const int8_t *hs = m->hv_sgn + (size_t)tok * (size_t)D;
    bundle_slow_seg(m->acc_slow + rot, hs,        m->x_slow,        tail, cfg->slow_sh);
    bundle_slow_seg(m->acc_slow,       hs + tail, m->x_slow + tail, rot,  cfg->slow_sh);
    m->x_slow[SENTINEL_IDX] = 0U;
}

/* ---------- Ultra-Fast Contiguous-Pre4 Clause Evaluation ---------- */

static inline void eval_hidden_pair_range(
    const uint16_t * __restrict pre4_b,
    const ClauseAct * __restrict act_b,
    const uint8_t * __restrict bit_b,
    const int8_t * __restrict w_b,
    const uint8_t * __restrict ch_a,
    const uint8_t * __restrict ch_b,
    int c_start, int c_end, int tol,
    uint16_t * __restrict fired, int *p_nf,
    int vote_h[MAX_H], int nf_h[MAX_H]
) {
    int nf = *p_nf;
    if (tol == 0) {
        for (int c = c_start; c < c_end; c++) {
            const uint16_t *p = pre4_b + ((size_t)c << 2);
            uint32_t e0 = p[0], e1 = p[1], e2 = p[2], e3 = p[3];
            if ((ch_a[e0 >> 1] ^ (e0 & 1U)) |
                (ch_a[e1 >> 1] ^ (e1 & 1U)) |
                (ch_b[e2 >> 1] ^ (e2 & 1U)) |
                (ch_b[e3 >> 1] ^ (e3 & 1U))) {
                continue;
            }
            const ClauseAct *ca = &act_b[c];
            int na = (int)ca->n_act_a;
            int nb = (int)ca->n_act_b;
            int ok = 1;
            for (int k = 2; k < na; k++) {
                uint32_t e = ca->act_a[k];
                if ((ch_a[e >> 1] ^ (e & 1U)) != 0U) { ok = 0; break; }
            }
            if (!ok) continue;
            for (int k = 2; k < nb; k++) {
                uint32_t e = ca->act_b[k];
                if ((ch_b[e >> 1] ^ (e & 1U)) != 0U) { ok = 0; break; }
            }
            if (ok) {
                fired[nf++] = (uint16_t)c;
                int j = (int)bit_b[c];
                vote_h[j] += (int)w_b[c];
                nf_h[j]++;
            }
        }
    } else {
        for (int c = c_start; c < c_end; c++) {
            const ClauseAct *ca = &act_b[c];
            int m = 0, na = (int)ca->n_act_a, nb = (int)ca->n_act_b;
            for (int k = 0; k < na; k++) {
                uint32_t e = ca->act_a[k];
                m += (int)(ch_a[e >> 1] ^ (e & 1U));
                if (m > tol) break;
            }
            if (m > tol) continue;
            for (int k = 0; k < nb; k++) {
                uint32_t e = ca->act_b[k];
                m += (int)(ch_b[e >> 1] ^ (e & 1U));
                if (m > tol) break;
            }
            if (m <= tol) {
                fired[nf++] = (uint16_t)c;
                int j = (int)bit_b[c];
                vote_h[j] += (int)w_b[c];
                nf_h[j]++;
            }
        }
    }
    *p_nf = nf;
}

static inline void eval_hidden_triple_range(
    const uint16_t * __restrict pre4_b,
    const ClauseAct * __restrict act_b,
    const uint8_t * __restrict bit_b,
    const int8_t * __restrict w_b,
    const uint8_t * __restrict ch_a,
    const uint8_t * __restrict ch_b,
    const uint8_t * __restrict ch_c,
    int c_start, int c_end, int tol,
    uint16_t * __restrict fired, int *p_nf,
    int vote_h[MAX_H], int nf_h[MAX_H]
) {
    int nf = *p_nf;
    if (tol == 0) {
        for (int c = c_start; c < c_end; c++) {
            const uint16_t *p = pre4_b + ((size_t)c << 2);
            uint32_t e0 = p[0], e1 = p[1], e2 = p[2], e3 = p[3];
            if ((ch_a[e0 >> 1] ^ (e0 & 1U)) |
                (ch_a[e1 >> 1] ^ (e1 & 1U)) |
                (ch_b[e2 >> 1] ^ (e2 & 1U)) |
                (ch_c[e3 >> 1] ^ (e3 & 1U))) {
                continue;
            }
            const ClauseAct *ca = &act_b[c];
            int na = (int)ca->n_act_a, nb = (int)ca->n_act_b, nc = (int)ca->n_act_c;
            int ok = 1;
            for (int k = 2; k < na; k++) {
                uint32_t e = ca->act_a[k];
                if ((ch_a[e >> 1] ^ (e & 1U)) != 0U) { ok = 0; break; }
            }
            if (!ok) continue;
            for (int k = 1; k < nb; k++) {
                uint32_t e = ca->act_b[k];
                if ((ch_b[e >> 1] ^ (e & 1U)) != 0U) { ok = 0; break; }
            }
            if (!ok) continue;
            for (int k = 1; k < nc; k++) {
                uint32_t e = ca->act_c[k];
                if ((ch_c[e >> 1] ^ (e & 1U)) != 0U) { ok = 0; break; }
            }
            if (ok) {
                fired[nf++] = (uint16_t)c;
                int j = (int)bit_b[c];
                vote_h[j] += (int)w_b[c];
                nf_h[j]++;
            }
        }
    } else {
        for (int c = c_start; c < c_end; c++) {
            const ClauseAct *ca = &act_b[c];
            int m = 0, na = (int)ca->n_act_a, nb = (int)ca->n_act_b, nc = (int)ca->n_act_c;
            for (int k = 0; k < na; k++) {
                uint32_t e = ca->act_a[k];
                m += (int)(ch_a[e >> 1] ^ (e & 1U));
                if (m > tol) break;
            }
            if (m > tol) continue;
            for (int k = 0; k < nb; k++) {
                uint32_t e = ca->act_b[k];
                m += (int)(ch_b[e >> 1] ^ (e & 1U));
                if (m > tol) break;
            }
            if (m > tol) continue;
            for (int k = 0; k < nc; k++) {
                uint32_t e = ca->act_c[k];
                m += (int)(ch_c[e >> 1] ^ (e & 1U));
                if (m > tol) break;
            }
            if (m <= tol) {
                fired[nf++] = (uint16_t)c;
                int j = (int)bit_b[c];
                vote_h[j] += (int)w_b[c];
                nf_h[j]++;
            }
        }
    }
    *p_nf = nf;
}

static inline int eval_hidden_pool(
    const DFAModel *m,
    const HiddenPool *hp,
    int bucket,
    int tol,
    uint16_t * __restrict fired,
    int vote_h[MAX_H],
    int nf_h[MAX_H]
) {
    const uint8_t *ch_a = m->hv_bit0 + (size_t)m->tok_lag0 * ROW_STRIDE;
    const uint8_t *ch_b = m->hv_bit1 + (size_t)m->tok_lag1 * ROW_STRIDE;
    const uint8_t *ch_c = m->hv_bit2 + (size_t)m->tok_lag2 * ROW_STRIDE;
    const uint8_t *ch_s = m->x_slow;

    size_t base = (size_t)bucket * (size_t)hp->C;
    const uint16_t  * __restrict pre4_b = hp->pre4 + base * 4ULL;
    const ClauseAct * __restrict act_b  = hp->act + base;
    const uint8_t   * __restrict bit_b  = hp->clause_bit + base;
    const int8_t    * __restrict w_b    = hp->w_h + base;

    int nf = 0;
    eval_hidden_pair_range(pre4_b, act_b, bit_b, w_b, ch_a, ch_b, 0, hp->b0_end, tol, fired, &nf, vote_h, nf_h);
    eval_hidden_triple_range(pre4_b, act_b, bit_b, w_b, ch_a, ch_b, ch_c, hp->b0_end, hp->b1_end, tol, fired, &nf, vote_h, nf_h);
    eval_hidden_pair_range(pre4_b, act_b, bit_b, w_b, ch_a, ch_s, hp->b1_end, hp->C, tol, fired, &nf, vote_h, nf_h);
    return nf;
}

static inline void eval_l2_bank(
    const PoolTable *pt,
    int bucket,
    int c_start, int c_end,
    int kind,
    const uint8_t *ch_a,
    const uint8_t *ch_b,
    const uint8_t *ch_c,
    const uint8_t *ch_h,
    const uint8_t *ch_hp,
    const uint8_t *ch_hema,
    int tol,
    uint16_t * __restrict fired,
    int *p_nf,
    int *p_nff
) {
    size_t base = (size_t)bucket * (size_t)pt->C;
    const uint16_t  * __restrict pre4_b = pt->pre4 + base * 4ULL;
    const ClauseAct * __restrict act_b  = pt->act + base;
    int nf = *p_nf, nff = *p_nff;
    int c_fine = pt->C_fine;

    const uint8_t * __restrict a1 = ch_a;
    const uint8_t * __restrict a2 = ch_b;
    const uint8_t * __restrict a3 = ch_c;
    int is_tri = 0;
    if (kind == BK_PAIR_AB) {
        a1 = ch_a; a2 = ch_b;
    } else if (kind == BK_TRIPLE_ABC) {
        a1 = ch_a; a2 = ch_b; a3 = ch_c; is_tri = 1;
    } else if (kind == BK_PAIR_AH) {
        a1 = ch_a; a2 = ch_h;
    } else if (kind == BK_TRIPLE_AHP) {
        a1 = ch_a; a2 = ch_h; a3 = ch_hp; is_tri = 1;
    } else if (kind == BK_PAIR_HHEMA) {
        a1 = ch_h; a2 = ch_hema;
    } else if (kind == BK_TRIPLE_AHEMA) {
        a1 = ch_a; a2 = ch_h; a3 = ch_hema; is_tri = 1;
    } else if (kind == BK_TRIPLE_ABH) {
        a1 = ch_a; a2 = ch_b; a3 = ch_h; is_tri = 1;
    }

    if (tol == 0) {
        if (is_tri) {
            for (int c = c_start; c < c_end; c++) {
                const uint16_t *p = pre4_b + ((size_t)c << 2);
                uint32_t e0 = p[0], e1 = p[1], e2 = p[2], e3 = p[3];
                if ((a1[e0 >> 1] ^ (e0 & 1U)) |
                    (a1[e1 >> 1] ^ (e1 & 1U)) |
                    (a2[e2 >> 1] ^ (e2 & 1U)) |
                    (a3[e3 >> 1] ^ (e3 & 1U))) {
                    continue;
                }
                const ClauseAct *ca = &act_b[c];
                int na = (int)ca->n_act_a, nb = (int)ca->n_act_b, nc = (int)ca->n_act_c;
                int ok = 1;
                for (int k = 2; k < na; k++) {
                    uint32_t e = ca->act_a[k];
                    if ((a1[e >> 1] ^ (e & 1U)) != 0U) { ok = 0; break; }
                }
                if (!ok) continue;
                for (int k = 1; k < nb; k++) {
                    uint32_t e = ca->act_b[k];
                    if ((a2[e >> 1] ^ (e & 1U)) != 0U) { ok = 0; break; }
                }
                if (!ok) continue;
                for (int k = 1; k < nc; k++) {
                    uint32_t e = ca->act_c[k];
                    if ((a3[e >> 1] ^ (e & 1U)) != 0U) { ok = 0; break; }
                }
                if (ok) {
                    fired[nf++] = (uint16_t)c;
                    if (c < c_fine) nff++;
                }
            }
        } else {
            for (int c = c_start; c < c_end; c++) {
                const uint16_t *p = pre4_b + ((size_t)c << 2);
                uint32_t e0 = p[0], e1 = p[1], e2 = p[2], e3 = p[3];
                if ((a1[e0 >> 1] ^ (e0 & 1U)) |
                    (a1[e1 >> 1] ^ (e1 & 1U)) |
                    (a2[e2 >> 1] ^ (e2 & 1U)) |
                    (a2[e3 >> 1] ^ (e3 & 1U))) {
                    continue;
                }
                const ClauseAct *ca = &act_b[c];
                int na = (int)ca->n_act_a, nb = (int)ca->n_act_b;
                int ok = 1;
                for (int k = 2; k < na; k++) {
                    uint32_t e = ca->act_a[k];
                    if ((a1[e >> 1] ^ (e & 1U)) != 0U) { ok = 0; break; }
                }
                if (!ok) continue;
                for (int k = 2; k < nb; k++) {
                    uint32_t e = ca->act_b[k];
                    if ((a2[e >> 1] ^ (e & 1U)) != 0U) { ok = 0; break; }
                }
                if (ok) {
                    fired[nf++] = (uint16_t)c;
                    if (c < c_fine) nff++;
                }
            }
        }
    } else {
        for (int c = c_start; c < c_end; c++) {
            const ClauseAct *ca = &act_b[c];
            int m = 0, na = (int)ca->n_act_a, nb = (int)ca->n_act_b, nc = (int)ca->n_act_c;
            for (int k = 0; k < na; k++) {
                uint32_t e = ca->act_a[k];
                m += (int)(a1[e >> 1] ^ (e & 1U));
                if (m > tol) break;
            }
            if (m > tol) continue;
            for (int k = 0; k < nb; k++) {
                uint32_t e = ca->act_b[k];
                m += (int)(a2[e >> 1] ^ (e & 1U));
                if (m > tol) break;
            }
            if (m > tol) continue;
            if (is_tri) {
                for (int k = 0; k < nc; k++) {
                    uint32_t e = ca->act_c[k];
                    m += (int)(a3[e >> 1] ^ (e & 1U));
                    if (m > tol) break;
                }
            }
            if (m <= tol) {
                fired[nf++] = (uint16_t)c;
                if (c < c_fine) nff++;
            }
        }
    }
    *p_nf = nf;
    *p_nff = nff;
}

static inline int eval_l2_pool(
    const DFAModel *m,
    const PoolTable *pt,
    int bucket,
    int tol,
    uint16_t * __restrict fired,
    int *out_nf_fine,
    int out_bank_nf[3]
) {
    const uint8_t *ch_a    = m->hv_bit0 + (size_t)m->tok_lag0 * ROW_STRIDE;
    const uint8_t *ch_b    = m->hv_bit1 + (size_t)m->tok_lag1 * ROW_STRIDE;
    const uint8_t *ch_c    = m->hv_bit2 + (size_t)m->tok_lag2 * ROW_STRIDE;
    const uint8_t *ch_h    = m->x_h_cur;
    const uint8_t *ch_hp   = m->x_h_prev;
    const uint8_t *ch_hema = m->x_h_ema;

    int nf = 0, nff = 0;
    int s0 = 0, s1 = pt->b0, s2 = pt->b0 + pt->b1, s3 = pt->C;

    int b0_pre = nf;
    if (s1 > s0) eval_l2_bank(pt, bucket, s0, s1, pt->bank_kind[0], ch_a, ch_b, ch_c, ch_h, ch_hp, ch_hema, tol, fired, &nf, &nff);
    int b1_pre = nf;
    if (s2 > s1) eval_l2_bank(pt, bucket, s1, s2, pt->bank_kind[1], ch_a, ch_b, ch_c, ch_h, ch_hp, ch_hema, tol, fired, &nf, &nff);
    int b2_pre = nf;
    if (s3 > s2) eval_l2_bank(pt, bucket, s2, s3, pt->bank_kind[2], ch_a, ch_b, ch_c, ch_h, ch_hp, ch_hema, tol, fired, &nf, &nff);

    if (out_bank_nf) {
        out_bank_nf[0] = b1_pre - b0_pre;
        out_bank_nf[1] = b2_pre - b1_pre;
        out_bank_nf[2] = nf - b2_pre;
    }
    *out_nf_fine = nff;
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

static inline uint32_t gather_hidden_bits(const DFAModel *m, const HiddenPool *hp, size_t gid) {
    const uint8_t *ch_a = m->hv_bit0 + (size_t)m->tok_lag0 * ROW_STRIDE;
    const uint8_t *ch_b = m->hv_bit1 + (size_t)m->tok_lag1 * ROW_STRIDE;
    const uint8_t *ch_c = m->hv_bit2 + (size_t)m->tok_lag2 * ROW_STRIDE;
    const uint8_t *ch_s = m->x_slow;
    const uint16_t *idx = hp->clause_idx + gid * CLAUSE_L;
    int kind = (int)hp->clause_kind[gid];
    uint32_t bits = 0U;
    if (kind == BK_TRIPLE_ABC) {
        for (int l = 0;  l < 6;  l++) bits |= ((uint32_t)ch_a[idx[l]]) << l;
        for (int l = 6;  l < 11; l++) bits |= ((uint32_t)ch_b[idx[l]]) << l;
        for (int l = 11; l < 16; l++) bits |= ((uint32_t)ch_c[idx[l]]) << l;
        return bits;
    }
    const uint8_t *ch2 = (kind == BK_PAIR_AB) ? ch_b : ch_s;
    for (int l = 0; l < 8;  l++) bits |= ((uint32_t)ch_a[idx[l]]) << l;
    for (int l = 8; l < 16; l++) bits |= ((uint32_t)ch2[idx[l]]) << l;
    return bits;
}

static inline uint32_t gather_l2_bits(const DFAModel *m, const PoolTable *pt, size_t gid) {
    const uint8_t *ch_a    = m->hv_bit0 + (size_t)m->tok_lag0 * ROW_STRIDE;
    const uint8_t *ch_b    = m->hv_bit1 + (size_t)m->tok_lag1 * ROW_STRIDE;
    const uint8_t *ch_c    = m->hv_bit2 + (size_t)m->tok_lag2 * ROW_STRIDE;
    const uint8_t *ch_h    = m->x_h_cur;
    const uint8_t *ch_hp   = m->x_h_prev;
    const uint8_t *ch_hema = m->x_h_ema;
    const uint16_t *idx = pt->clause_idx + gid * CLAUSE_L;
    int kind = pt->bank_kind[pt->clause_bank[gid]];
    uint32_t bits = 0U;

    const uint8_t *a1 = ch_a, *a2 = ch_b, *a3 = ch_c;
    int is_tri = 0;
    if (kind == BK_PAIR_AB) {
        a1 = ch_a; a2 = ch_b;
    } else if (kind == BK_TRIPLE_ABC) {
        a1 = ch_a; a2 = ch_b; a3 = ch_c; is_tri = 1;
    } else if (kind == BK_PAIR_AH) {
        a1 = ch_a; a2 = ch_h;
    } else if (kind == BK_TRIPLE_AHP) {
        a1 = ch_a; a2 = ch_h; a3 = ch_hp; is_tri = 1;
    } else if (kind == BK_PAIR_HHEMA) {
        a1 = ch_h; a2 = ch_hema;
    } else if (kind == BK_TRIPLE_AHEMA) {
        a1 = ch_a; a2 = ch_h; a3 = ch_hema; is_tri = 1;
    } else if (kind == BK_TRIPLE_ABH) {
        a1 = ch_a; a2 = ch_b; a3 = ch_h; is_tri = 1;
    }

    if (is_tri) {
        for (int l = 0;  l < 6;  l++) bits |= ((uint32_t)a1[idx[l]]) << l;
        for (int l = 6;  l < 11; l++) bits |= ((uint32_t)a2[idx[l]]) << l;
        for (int l = 11; l < 16; l++) bits |= ((uint32_t)a3[idx[l]]) << l;
        return bits;
    }
    for (int l = 0; l < 8;  l++) bits |= ((uint32_t)a1[idx[l]]) << l;
    for (int l = 8; l < 16; l++) bits |= ((uint32_t)a2[idx[l]]) << l;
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
    uint32_t m = 0U;
    for (int l = 0; l < 16; l++) {
        m |= ((uint32_t)(ta[l] >= 0)) << l;
    }
    return (uint16_t)m;
}

static inline void ta_type1_generic(
    int8_t *tp, int8_t *tn, uint16_t *p_ip, uint16_t *p_in,
    uint32_t xbits, uint32_t cm,
    int k_mem_hi, int k_fgt_hi, int k_mem_lo, int k_fgt_lo,
    uint64_t *rng,
    int *changed_out
) {
    uint32_t not_x = (~xbits) & 0xFFFFU;
    uint32_t m_mem = (rand_mask16_pow2(rng, k_mem_hi) & cm) |
                     (rand_mask16_pow2(rng, k_mem_lo) & ((~cm) & 0xFFFFU));
    uint32_t m_fgt = (rand_mask16_pow2(rng, k_fgt_hi) & cm) |
                     (rand_mask16_pow2(rng, k_fgt_lo) & ((~cm) & 0xFFFFU));
    uint16_t old_ip = *p_ip, old_in = *p_in;
    uint16_t new_ip = apply_ta_delta16(tp, xbits & m_mem, not_x & m_fgt);
    uint16_t new_in = apply_ta_delta16(tn, not_x & m_mem, xbits & m_fgt);
    if (new_ip != old_ip || new_in != old_in) {
        *p_ip = new_ip;
        *p_in = new_in;
        *changed_out = 1;
    } else {
        *changed_out = 0;
    }
}

static inline void ta_type2_generic(
    int8_t *tp, int8_t *tn, uint16_t *p_ip, uint16_t *p_in,
    uint32_t xbits, uint32_t cm,
    int k_t2_hi, int k_t2_lo,
    uint64_t *rng,
    int *changed_out
) {
    uint32_t sm = (~cm) & 0xFFFFU;
    uint32_t m_t2 = cm ? (cm & rand_mask16_pow2(rng, k_t2_hi)) : 0U;
    if (sm) m_t2 |= sm & rand_mask16_pow2(rng, k_t2_lo);
    uint32_t old_ip = (uint32_t)(*p_ip);
    uint32_t old_in = (uint32_t)(*p_in);
    uint32_t both_exc = (~old_ip) & (~old_in) & m_t2;
    uint32_t pos_inc = ((~xbits) & 0xFFFFU) & both_exc;
    uint32_t neg_inc = xbits & both_exc;
    uint16_t new_ip = pos_inc ? apply_ta_delta16(tp, pos_inc, 0U) : (uint16_t)old_ip;
    uint16_t new_in = neg_inc ? apply_ta_delta16(tn, neg_inc, 0U) : (uint16_t)old_in;
    if (new_ip != (uint16_t)old_ip || new_in != (uint16_t)old_in) {
        *p_ip = new_ip;
        *p_in = new_in;
        *changed_out = 1;
    } else {
        *changed_out = 0;
    }
}

static inline void ta_weaken_knf(
    int8_t *tp, int8_t *tn, uint16_t *p_ip, uint16_t *p_in,
    int knf,
    uint64_t *rng,
    int *changed_out
) {
    uint32_t m_p = rand_mask16_pow2(rng, knf);
    uint32_t m_n = rand_mask16_pow2(rng, knf);
    uint16_t old_ip = *p_ip, old_in = *p_in;
    uint16_t new_ip = m_p ? apply_ta_delta16(tp, 0U, m_p) : old_ip;
    uint16_t new_in = m_n ? apply_ta_delta16(tn, 0U, m_n) : old_in;
    if (new_ip != old_ip || new_in != old_in) {
        *p_ip = new_ip;
        *p_in = new_in;
        *changed_out = 1;
    } else {
        *changed_out = 0;
    }
}

/* ---------- Layer 2 Vote Sum & Local Update ---------- */

static inline int sum_pool_vote_node(
    const PoolTable *pt,
    int bucket,
    int band,
    int slot_coarse,
    int slot_band,
    const uint16_t * __restrict fired,
    int nf_use
) {
    if (nf_use <= 0) return 0;
    int vote = 0;
    if (band == 2) {
        const uint8_t * __restrict wrow =
            pt->w_fine + ((size_t)bucket * NUM_FINE + (size_t)slot_band) * (size_t)(pt->C_fine >> 1);
        for (int i = 0; i < nf_use; i++) {
            int c = (int)fired[i];
            vote += (int)((wrow[c >> 1] >> ((c & 1) << 2)) & 0x0FU);
        }
        return vote - (nf_use << 3);
    }
    if (pt->top_i8) {
        if (band == 0) {
            const int8_t * __restrict wrow =
                pt->w_top + ((size_t)bucket * NUM_TOP + (size_t)slot_band) * (size_t)pt->C;
            for (int i = 0; i < nf_use; i++) {
                vote += (int)wrow[fired[i]];
            }
            return vote;
        }
        const uint8_t * __restrict wrow =
            pt->w_mid + ((size_t)bucket * NUM_MID + (size_t)slot_band) * (size_t)(pt->C >> 1);
        for (int i = 0; i < nf_use; i++) {
            int c = (int)fired[i];
            vote += (int)((wrow[c >> 1] >> ((c & 1) << 2)) & 0x0FU);
        }
        return vote - (nf_use << 3);
    }
    const uint8_t * __restrict wrow =
        pt->w_coarse + ((size_t)bucket * NUM_COARSE + (size_t)slot_coarse) * (size_t)(pt->C >> 1);
    for (int i = 0; i < nf_use; i++) {
        int c = (int)fired[i];
        vote += (int)((wrow[c >> 1] >> ((c & 1) << 2)) & 0x0FU);
    }
    return vote - (nf_use << 3);
}

static inline void update_l2_pool_at_node(
    const DFAModel *m,
    PoolTable *pt,
    int bucket,
    int band,
    int slot_c,
    int slot_b,
    int dir,
    int p_upd,
    int top_wmax,
    uint64_t gmask,
    uint64_t tmask,
    int ush,
    uint64_t umod,
    const uint16_t *fired,
    int nf_use,
    const int nfb[3],
    const uint8_t *is_fired,
    uint32_t *cbits_cache,
    uint8_t *cvalid_cache,
    uint64_t *rng
) {
    if (p_upd <= 0) return;
    size_t bbase  = (size_t)bucket * (size_t)pt->C;
    int is_coarse = (band != 2);
    int pool_n    = is_coarse ? pt->C : pt->C_fine;
    uint32_t pool_mask = (uint32_t)(pool_n - 1);

    int use_i8 = (band == 0 && pt->top_i8);
    int8_t  *wrow_i8 = NULL;
    uint8_t *wrow_i4 = NULL;
    if (use_i8) {
        wrow_i8 = pt->w_top + ((size_t)bucket * NUM_TOP + (size_t)slot_b) * (size_t)pt->C;
    } else if (band == 2) {
        wrow_i4 = pt->w_fine + ((size_t)bucket * NUM_FINE + (size_t)slot_b) * (size_t)(pt->C_fine >> 1);
    } else if (pt->top_i8) {
        wrow_i4 = pt->w_mid + ((size_t)bucket * NUM_MID + (size_t)slot_b) * (size_t)(pt->C >> 1);
    } else {
        wrow_i4 = pt->w_coarse + ((size_t)bucket * NUM_COARSE + (size_t)slot_c) * (size_t)(pt->C >> 1);
    }

    for (int i = 0; i < nf_use; i++) {
        uint64_t rg = xorshift64star(rng);
        if ((rg & gmask) >= (uint64_t)p_upd) continue;
        int c = (int)fired[i];
        int old_w = use_i8 ? step_w_i8_row(wrow_i8, c, dir, top_wmax)
                           : step_w_i4_row(wrow_i4, c, dir);
        if (old_w == 0) continue;
        if (tmask == 0ULL || (((rg >> 24) & tmask) == 0ULL)) {
            size_t gid = bbase + (size_t)c;
            if ((old_w > 0 && dir > 0) || (old_w < 0 && dir < 0)) {
                int bk  = (int)pt->clause_bank[gid];
                int cap = pt->ta_cap[bk];
                int nfi = nfb[bk];
                if (cap <= 0 || nfi <= cap || ((int)((rg >> 32) % (uint64_t)nfi) < cap)) {
                    if (!cvalid_cache[c]) {
                        cbits_cache[c] = gather_l2_bits(m, pt, gid);
                        cvalid_cache[c] = 1U;
                    }
                    int changed = 0;
                    ta_type1_generic(pt->ta_pos + gid * CLAUSE_L, pt->ta_neg + gid * CLAUSE_L,
                                     &pt->inc_pos[gid], &pt->inc_neg[gid],
                                     cbits_cache[c], (uint32_t)pt->crisp_mask[gid],
                                     pt->k_mem_hi, pt->k_fgt_hi, pt->k_mem_lo, pt->k_fgt_lo,
                                     rng, &changed);
                    if (changed) rebuild_act_pool(pt, gid);
                }
            } else {
                if (!cvalid_cache[c]) {
                    cbits_cache[c] = gather_l2_bits(m, pt, gid);
                    cvalid_cache[c] = 1U;
                }
                int changed = 0;
                ta_type2_generic(pt->ta_pos + gid * CLAUSE_L, pt->ta_neg + gid * CLAUSE_L,
                                 &pt->inc_pos[gid], &pt->inc_neg[gid],
                                 cbits_cache[c], (uint32_t)pt->crisp_mask[gid],
                                 pt->k_t2_hi, pt->k_t2_lo,
                                 rng, &changed);
                if (changed) rebuild_act_pool(pt, gid);
            }
        }
    }

    uint64_t prod = (uint64_t)pool_n * (uint64_t)p_upd;
    uint64_t r_k  = xorshift64star(rng) & umod;
    int k_trials  = (int)((prod + r_k) >> ush);
    for (int j = 0; j < k_trials; j++) {
        int c = (int)(xorshift64star(rng) & pool_mask);
        if (!is_fired[c]) {
            size_t gid = bbase + (size_t)c;
            int knf = pt->k_nf[pt->clause_bank[gid]];
            int changed = 0;
            ta_weaken_knf(pt->ta_pos + gid * CLAUSE_L, pt->ta_neg + gid * CLAUSE_L,
                          &pt->inc_pos[gid], &pt->inc_neg[gid],
                          knf, rng, &changed);
            if (changed) rebuild_act_pool(pt, gid);
        }
    }
}

/* ---------- Layer 1 DFA Update (Pure-Integer, Zero Backprop, Zero Multiplies in B*e) ---------- */

static inline void update_hidden_pool_dfa(
    const DFAModel *m,
    HiddenPool *hp,
    int bucket,
    const int y_h[MAX_H],
    const int p_h[MAX_H],
    const int nf_h_tot[MAX_H],
    const uint16_t *fired,
    int nf_pool,
    const uint8_t *is_fired,
    uint64_t gmask_h,
    uint64_t tmask_h,
    int h_wmax,
    int h_k_nf,
    int h_ta_cap,
    int h_ta_shift,
    int k_mem_hi, int k_fgt_hi, int k_t2_hi,
    int k_mem_lo, int k_fgt_lo, int k_t2_lo,
    uint64_t *rng
) {
    size_t bbase = (size_t)bucket * (size_t)hp->C;

    /* 1. Update firing clauses strictly against their owning hidden bit j */
    for (int i = 0; i < nf_pool; i++) {
        int c = (int)fired[i];
        size_t gid = bbase + (size_t)c;
        int j = (int)hp->clause_bit[gid];
        int pj = p_h[j];
        if (pj <= 0) continue;

        uint64_t r = xorshift64star(rng);
        int do_w  = ((r & gmask_h) < (uint64_t)pj);
        int do_ta = (((r >> 24) & tmask_h) < (uint64_t)pj);
        if (!do_w && !do_ta) continue;

        int dir = y_h[j] ? 1 : -1;
        int old_w = (int)hp->w_h[gid];
        if (do_w) {
            int nw = old_w + dir;
            if (nw < -h_wmax) nw = -h_wmax;
            if (nw >  h_wmax) nw =  h_wmax;
            hp->w_h[gid] = (int8_t)nw;
        }
        if (old_w == 0) continue;
        if (do_ta) {
            int changed = 0;
            if (((old_w > 0) ? 1 : -1) == dir) {
                int nfj = nf_h_tot[j];
                if (h_ta_cap <= 0 || nfj <= h_ta_cap || ((int)((r >> 32) % (uint64_t)nfj) < h_ta_cap)) {
                    uint32_t xbits = gather_hidden_bits(m, hp, gid);
                    ta_type1_generic(hp->ta_pos + gid * CLAUSE_L, hp->ta_neg + gid * CLAUSE_L,
                                     &hp->inc_pos[gid], &hp->inc_neg[gid],
                                     xbits, (uint32_t)hp->crisp_mask[gid],
                                     k_mem_hi, k_fgt_hi, k_mem_lo, k_fgt_lo,
                                     rng, &changed);
                }
            } else {
                uint32_t xbits = gather_hidden_bits(m, hp, gid);
                ta_type2_generic(hp->ta_pos + gid * CLAUSE_L, hp->ta_neg + gid * CLAUSE_L,
                                 &hp->inc_pos[gid], &hp->inc_neg[gid],
                                 xbits, (uint32_t)hp->crisp_mask[gid],
                                 k_t2_hi, k_t2_lo,
                                 rng, &changed);
            }
            if (changed) rebuild_act_hidden(hp, gid);
        }
    }

    /* 2. Stochastic !fires weakening per hidden bit j */
    int H = hp->H;
    int cph = hp->c_per_h;
    int ush = 15 + h_ta_shift;
    uint64_t umod = (1ULL << ush) - 1ULL;
    for (int j = 0; j < H; j++) {
        int pj = p_h[j];
        if (pj <= 0) continue;
        uint64_t prod = (uint64_t)cph * (uint64_t)pj;
        uint64_t r_k  = xorshift64star(rng) & umod;
        int n_samp = (int)((prod + r_k) >> ush);
        for (int s = 0; s < n_samp; s++) {
            int k = (int)(xorshift64star(rng) % (uint64_t)cph);
            int c = (int)hp->bit_cidx[j][k];
            if (!is_fired[c]) {
                size_t gid = bbase + (size_t)c;
                int changed = 0;
                ta_weaken_knf(hp->ta_pos + gid * CLAUSE_L, hp->ta_neg + gid * CLAUSE_L,
                              &hp->inc_pos[gid], &hp->inc_neg[gid],
                              h_k_nf, rng, &changed);
                if (changed) rebuild_act_hidden(hp, gid);
            }
        }
    }
}

/* ---------- Layer 1 Forward Pass (Hidden Bits h_cur, h_prev, h_ema) ---------- */

static inline void forward_hidden_layer(
    DFAModel *m,
    const Config *cfg,
    int ablate_h,
    int *out_hbkt,
    uint16_t fired_sh[MAX_L1_H_C],
    int *out_nf_sh,
    uint16_t fired_rt[MAX_L1_H_C],
    int *out_nf_rt,
    int vote_h[MAX_H],
    int nf_h[MAX_H],
    int vv_h[MAX_H]
) {
    int H = m->dfa_h;
    memset(vote_h, 0, (size_t)H * sizeof(int));
    memset(nf_h,   0, (size_t)H * sizeof(int));

    int nf_sh = eval_hidden_pool(m, &m->h_shared, 0, cfg->h_tol, fired_sh, vote_h, nf_h);
    int hbkt = 0, nf_rt = 0;
    if (m->dfa_b1 > 0) {
        hbkt = (int)m->tok_h_bucket[m->tok_lag0];
        nf_rt = eval_hidden_pool(m, &m->h_routed, hbkt, cfg->h_tol, fired_rt, vote_h, nf_h);
    }
    *out_hbkt = hbkt;
    *out_nf_sh = nf_sh;
    *out_nf_rt = nf_rt;

    /* Shift previous hidden bits -> x_h_prev */
    memcpy(m->x_h_prev, m->x_h_cur, (size_t)H);
    m->x_h_prev[SENTINEL_IDX] = 0U;

    int ema_sh = cfg->h_ema_sh;
    for (int j = 0; j < H; j++) {
        int vv = scale_vote(vote_h[j], nf_h[j], cfg->h_vmul, cfg->h_vreg, THRESH_T);
        vv_h[j] = vv;
        uint8_t hb = (vote_h[j] > 0) ? 1U : 0U;
        if (ablate_h) {
            m->x_h_cur[j]  = 0U;
            m->x_h_prev[j] = 0U;
            m->x_h_ema[j]  = 0U;
        } else {
            m->x_h_cur[j] = hb;
            int16_t a = m->acc_h_ema[j];
            a = (int16_t)(a - (a >> ema_sh) + (hb ? (int16_t)16 : (int16_t)-16));
            m->acc_h_ema[j] = a;
            m->x_h_ema[j] = (uint8_t)(a >= 0);
        }
    }
    m->x_h_cur[SENTINEL_IDX] = 0U;
    m->x_h_ema[SENTINEL_IDX] = 0U;
}

/* ---------- Training Epoch (Joint Forward + Local L2 + Pure-Integer DFA L1) ---------- */

static void train_epoch(
    DFAModel *m,
    const SemFreqTree *tr,
    const uint16_t *tokens,
    size_t n_toks,
    const Config *cfg,
    uint64_t *rng
) {
    model_reset_ctx(m, cfg);
    advance_ctx(m, tokens[0], cfg);

    int H = m->dfa_h;
    PoolTable *l2_pools[2] = {&m->table_a, &m->table_b};
    int n_l2 = m->dual_key ? 2 : 1;

    uint16_t fired_h_sh[MAX_L1_H_C], fired_h_rt[MAX_L1_H_C];
    uint8_t  is_f_h_sh[MAX_L1_H_C], is_f_h_rt[MAX_L1_H_C];
    memset(is_f_h_sh, 0, sizeof(is_f_h_sh));
    memset(is_f_h_rt, 0, sizeof(is_f_h_rt));

    uint16_t fired_l2[2][C_FULL];
    uint8_t  is_f_l2[2][C_FULL];
    uint32_t cbits_l2[2][C_FULL];
    uint8_t  cvalid_l2[2][C_FULL];
    memset(is_f_l2, 0, sizeof(is_f_l2));

    uint64_t gmask_l2[3], umod_l2[3];
    int ush_l2[3];
    int ts_l2 = cfg->ta_shift;
    if (ts_l2 < 0) ts_l2 = 0;
    uint64_t tmask_l2 = (ts_l2 > 0) ? ((1ULL << ts_l2) - 1ULL) : 0ULL;
    for (int band = 0; band < 3; band++) {
        int ws = cfg->w_shift + ((band == 0 && m->top_i8) ? cfg->top_w_shift_delta : 0);
        if (ws < 0) ws = 0;
        gmask_l2[band] = (4096ULL << ws) - 1ULL;
        int ush = 15 + ws + ts_l2;
        ush_l2[band]  = ush;
        umod_l2[band] = (1ULL << ush) - 1ULL;
    }

    int ws_h = cfg->h_w_shift;
    if (ws_h < 0) ws_h = 0;
    int ts_h = cfg->h_ta_shift;
    if (ts_h < 0) ts_h = 0;
    uint64_t gmask_h = (4096ULL << ws_h) - 1ULL;
    uint64_t tmask_h = (4096ULL << ts_h) - 1ULL;

    const uint64_t ind_gate_mask = (1ULL << (12 + cfg->ind_shift)) - 1ULL;
    const int top_wmax = m->top_wmax;
    const int vmul_m  = cfg->vmul;
    const int vreg_m  = cfg->vreg;
    const int vmul_t  = (cfg->vmul_top > 0) ? cfg->vmul_top : vmul_m;
    const int vreg_t  = (cfg->vreg_top >= 0) ? cfg->vreg_top : vreg_m;
    const int vmul_f  = (cfg->vmul_fine > 0) ? cfg->vmul_fine : vmul_m;
    const int vreg_f  = (cfg->vreg_fine >= 0) ? cfg->vreg_fine : vreg_m;
    const int use_ind = m->induct;
    const uint16_t * __restrict sig_lut = get_sig_lut(cfg->sig_mode);

    for (size_t t = 1; t < n_toks; t++) {
        uint16_t tgt = tokens[t];

        /* 1. Forward Layer 1 (Hidden Bit Layer h[0..H-1]) */
        int hbkt = 0, nf_sh = 0, nf_rt = 0;
        int vote_h[MAX_H], nf_h[MAX_H], vv_h[MAX_H];
        forward_hidden_layer(m, cfg, 0, &hbkt, fired_h_sh, &nf_sh, fired_h_rt, &nf_rt,
                             vote_h, nf_h, vv_h);
        for (int i = 0; i < nf_sh; i++) is_f_h_sh[fired_h_sh[i]] = 1U;
        for (int i = 0; i < nf_rt; i++) is_f_h_rt[fired_h_rt[i]] = 1U;

        /* Update training-only homeostatic balance tracker */
        if (cfg->dfa_homeo) {
            for (int j = 0; j < H; j++) {
                int b = (int)m->h_bal[j] + (m->x_h_cur[j] ? 1 : -1);
                if (b >  64) b =  64;
                if (b < -64) b = -64;
                m->h_bal[j] = (int16_t)b;
            }
            m->h_bal_steps++;
            if ((m->h_bal_steps & 63U) == 0U) {
                for (int j = 0; j < H; j++) m->h_bal[j] = (int16_t)(m->h_bal[j] - (m->h_bal[j] >> 3));
            }
        }

        /* 2. Forward Layer 2 (Dual-Key SemFreq Tree Predictor) */
        int bkt_l2[2];
        int nf_l2_p[2], nff_l2_p[2], nfb_l2_p[2][3];
        int nf_l2_tot = 0, nff_l2_tot = 0;

        bkt_l2[0] = (int)m->tok_bucket[m->tok_lag0];
        nf_l2_p[0] = eval_l2_pool(m, l2_pools[0], bkt_l2[0], cfg->tol, fired_l2[0], &nff_l2_p[0], nfb_l2_p[0]);
        nf_l2_tot += nf_l2_p[0];
        nff_l2_tot += nff_l2_p[0];

        if (m->dual_key) {
            int b1;
            if (m->dfa_skip_mode == DFA_SKIP_LAG0) {
                /* Route table_b strictly via hidden bits (zero raw Lag-1 leak!) */
                uint32_t hkey = (uint32_t)m->x_h_cur[0] |
                                ((uint32_t)m->x_h_cur[1] << 1) |
                                ((uint32_t)m->x_h_cur[2] << 2) |
                                ((uint32_t)m->x_h_cur[3] << 3) |
                                ((uint32_t)m->x_h_cur[4] << 4) |
                                ((uint32_t)m->x_h_cur[5] << 5);
                b1 = (int)(hkey & (uint32_t)(m->B - 1));
            } else {
                b1 = (int)m->tok_bucket[m->tok_lag1];
            }
            bkt_l2[1] = b1;
            nf_l2_p[1] = eval_l2_pool(m, l2_pools[1], b1, cfg->tol, fired_l2[1], &nff_l2_p[1], nfb_l2_p[1]);
            nf_l2_tot += nf_l2_p[1];
            nff_l2_tot += nff_l2_p[1];
        }

        for (int p = 0; p < n_l2; p++) {
            for (int i = 0; i < nf_l2_p[p]; i++) {
                uint16_t c = fired_l2[p][i];
                is_f_l2[p][c] = 1U;
                cvalid_l2[p][c] = 0U;
            }
        }

        int ind_cand[IND_HEADS] = {-1, -1, -1, -1};
        if (use_ind) ind_lookup(m, ind_cand);

        /* 3. SemFreq Tree Readout + Local L2 Update + Record 9 Q12 Residual Errors e[0..8] */
        const uint16_t *pnodes = tr->path_nodes[tgt];
        const uint8_t  *pbits  = tr->path_bits[tgt];
        int e_q12[TREE_DEPTH];

        for (int d = 0; d < TREE_DEPTH; d++) {
            int node   = (int)pnodes[d];
            int y      = (int)pbits[d];
            int dir    = y ? 1 : -1;
            int band   = (int)tr->node_band[node];
            int slot_c = (int)tr->node_slot[node];
            int slot_b = (int)tr->node_band_slot[node];
            int is_coarse = (band != 2);

            int vmul_d  = (band == 0) ? vmul_t : ((band == 1) ? vmul_m : vmul_f);
            int vreg_d  = (band == 0) ? vreg_t : ((band == 1) ? vreg_m : vreg_f);
            int vote_l2 = 0;
            for (int p = 0; p < n_l2; p++) {
                int nfu = is_coarse ? nf_l2_p[p] : nff_l2_p[p];
                vote_l2 += sum_pool_vote_node(l2_pools[p], bkt_l2[p], band, slot_c, slot_b, fired_l2[p], nfu);
            }
            int nf2_use = is_coarse ? nf_l2_tot : nff_l2_tot;
            int vv_l2   = scale_vote(vote_l2, nf2_use, vmul_d, vreg_d, THRESH_T);

            int vv_ind = 0;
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
                        vv_ind += yb ? wh : -wh;
                    }
                }
            }

            int vv_tot = vv_l2 + vv_ind;
            if (vv_tot < -THRESH_T) vv_tot = -THRESH_T;
            if (vv_tot >  THRESH_T) vv_tot =  THRESH_T;

            int q_tot = (int)sig_lut[vv_tot + 64];
            /* Signed Q12 residual error in [-4095, +4095] for DFA projection */
            e_q12[d] = (y ? 4096 : 0) - q_tot;
            int p_upd = (y == 1) ? (4096 - q_tot) : q_tot;

            if (use_ind && p_upd > 0) {
                for (int h = 0; h < IND_HEADS; h++) {
                    if (!ind_active[h]) continue;
                    uint64_t ri = xorshift64star(rng);
                    if ((ri & ind_gate_mask) < (uint64_t)p_upd) {
                        int nw = (int)m->wh[h][d] + ((ind_bit[h] == y) ? 1 : -1);
                        if (nw < 0) nw = 0;
                        if (nw > 64) nw = 64;
                        m->wh[h][d] = (int8_t)nw;
                    }
                }
            }

            if (p_upd > 0) {
                for (int p = 0; p < n_l2; p++) {
                    int nfu = is_coarse ? nf_l2_p[p] : nff_l2_p[p];
                    update_l2_pool_at_node(m, l2_pools[p], bkt_l2[p], band, slot_c, slot_b,
                                           dir, p_upd, top_wmax,
                                           gmask_l2[band], tmask_l2, ush_l2[band], umod_l2[band],
                                           fired_l2[p], nfu, nfb_l2_p[p],
                                           is_f_l2[p], cbits_l2[p], cvalid_l2[p], rng);
                }
            }
        }

        /* 4. Pure-Integer Direct Feedback Alignment (DFA) Update for Layer 1 h[0..H-1] */
        if (!cfg->dfa_freeze_l1) {
            int y_h[MAX_H];
            int p_h[MAX_H];
            const int err_sh = cfg->dfa_err_sh;
            const int homeo_sh = cfg->dfa_homeo_sh;
            for (int j = 0; j < H; j++) {
                int proj = 0;
                if (cfg->dfa_b_mode == 0) {
                    for (int d = 0; d < TREE_DEPTH; d++) {
                        proj += (m->dfa_B_depth[d][j] > 0) ? e_q12[d] : -e_q12[d];
                    }
                } else {
                    for (int d = 0; d < TREE_DEPTH; d++) {
                        int n = (int)pnodes[d];
                        proj += (m->dfa_B_node[n][j] > 0) ? e_q12[d] : -e_q12[d];
                    }
                }
                if (cfg->dfa_homeo) {
                    proj -= ((int)m->h_bal[j]) << homeo_sh;
                }
                if (proj == 0) {
                    y_h[j] = 0;
                    p_h[j] = 0;
                    continue;
                }
                int yj = (proj > 0) ? 1 : 0;
                int ap = (proj > 0) ? proj : -proj;
                int mag = ap >> err_sh;
                if (mag > 64) mag = 64;
                int p_margin = yj ? (THRESH_T - vv_h[j]) : (THRESH_T + vv_h[j]);
                if (p_margin < 0) p_margin = 0;
                y_h[j] = yj;
                p_h[j] = (p_margin * mag) >> 1; /* Q12 in [0..4096] */
            }

            update_hidden_pool_dfa(m, &m->h_shared, 0, y_h, p_h, nf_h,
                                   fired_h_sh, nf_sh, is_f_h_sh,
                                   gmask_h, tmask_h, cfg->h_wmax, cfg->h_k_nf,
                                   cfg->h_ta_cap, ts_h,
                                   cfg->h_k_mem, cfg->h_k_fgt, cfg->h_k_t2,
                                   cfg->k_mem_slow, cfg->k_fgt_slow, cfg->k_t2_slow,
                                   rng);
            if (m->dfa_b1 > 0) {
                update_hidden_pool_dfa(m, &m->h_routed, hbkt, y_h, p_h, nf_h,
                                       fired_h_rt, nf_rt, is_f_h_rt,
                                       gmask_h, tmask_h, cfg->h_wmax, cfg->h_k_nf,
                                       cfg->h_ta_cap, ts_h,
                                       cfg->h_k_mem, cfg->h_k_fgt, cfg->h_k_t2,
                                       cfg->k_mem_slow, cfg->k_fgt_slow, cfg->k_t2_slow,
                                       rng);
            }
        }

        for (int i = 0; i < nf_sh; i++) is_f_h_sh[fired_h_sh[i]] = 0U;
        for (int i = 0; i < nf_rt; i++) is_f_h_rt[fired_h_rt[i]] = 0U;
        for (int p = 0; p < n_l2; p++) {
            for (int i = 0; i < nf_l2_p[p]; i++) is_f_l2[p][fired_l2[p][i]] = 0U;
        }
        advance_ctx(m, tgt, cfg);
    }
}

/* ---------- Exact Cross-Entropy Evaluation Stream ---------- */

typedef struct {
    uint64_t loss_q32;
    uint64_t top_loss_q32;
    uint64_t mid_loss_q32;
    uint64_t coarse_loss_q32;
    uint64_t fine_loss_q32;
    uint64_t pred_tokens;
    uint64_t fire_l1_sum;
    uint64_t fire_l2_sum;
    uint64_t l2_bank_fire[3];
    uint64_t h_ones_cnt[MAX_H];
    uint64_t h_zero_vote_cnt;
    uint64_t fine_zero_cnt;
    uint64_t decode_ns;
} EvalResult;

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static EvalResult eval_stream(
    DFAModel *m,
    const SemFreqTree *tr,
    const uint16_t *tokens,
    size_t n_toks,
    const Config *cfg,
    int ablate_h
) {
    EvalResult res;
    memset(&res, 0, sizeof(res));
    model_reset_ctx(m, cfg);
    advance_ctx(m, tokens[0], cfg);

    int H = m->dfa_h;
    PoolTable *l2_pools[2] = {&m->table_a, &m->table_b};
    int n_l2 = m->dual_key ? 2 : 1;

    uint16_t fired_h_sh[MAX_L1_H_C], fired_h_rt[MAX_L1_H_C];
    uint16_t fired_l2[2][C_FULL];

    const int vmul_m  = cfg->vmul;
    const int vreg_m  = cfg->vreg;
    const int vmul_t  = (cfg->vmul_top > 0) ? cfg->vmul_top : vmul_m;
    const int vreg_t  = (cfg->vreg_top >= 0) ? cfg->vreg_top : vreg_m;
    const int vmul_f  = (cfg->vmul_fine > 0) ? cfg->vmul_fine : vmul_m;
    const int vreg_f  = (cfg->vreg_fine >= 0) ? cfg->vreg_fine : vreg_m;
    const int use_ind = m->induct;
    const uint16_t * __restrict sig_lut = get_sig_lut(cfg->sig_mode);

    uint64_t t0 = now_ns();

    for (size_t t = 1; t < n_toks; t++) {
        uint16_t tgt = tokens[t];

        int hbkt = 0, nf_sh = 0, nf_rt = 0;
        int vote_h[MAX_H], nf_h[MAX_H], vv_h[MAX_H];
        forward_hidden_layer(m, cfg, ablate_h, &hbkt, fired_h_sh, &nf_sh, fired_h_rt, &nf_rt,
                             vote_h, nf_h, vv_h);
        res.fire_l1_sum += (uint64_t)(nf_sh + nf_rt);
        if (!ablate_h) {
            for (int j = 0; j < H; j++) {
                res.h_ones_cnt[j] += (uint64_t)m->x_h_cur[j];
                if (nf_h[j] == 0) res.h_zero_vote_cnt++;
            }
        }

        int bkt_l2[2];
        int nf_l2_p[2], nff_l2_p[2], nfb_l2_p[2][3];
        int nf_l2 = 0, nff_l2 = 0;

        bkt_l2[0] = (int)m->tok_bucket[m->tok_lag0];
        nf_l2_p[0] = eval_l2_pool(m, l2_pools[0], bkt_l2[0], cfg->tol, fired_l2[0], &nff_l2_p[0], nfb_l2_p[0]);
        nf_l2 += nf_l2_p[0];
        nff_l2 += nff_l2_p[0];
        res.l2_bank_fire[0] += (uint64_t)nfb_l2_p[0][0];
        res.l2_bank_fire[1] += (uint64_t)nfb_l2_p[0][1];
        res.l2_bank_fire[2] += (uint64_t)nfb_l2_p[0][2];

        if (m->dual_key) {
            int b1;
            if (m->dfa_skip_mode == DFA_SKIP_LAG0) {
                uint32_t hkey = (uint32_t)m->x_h_cur[0] |
                                ((uint32_t)m->x_h_cur[1] << 1) |
                                ((uint32_t)m->x_h_cur[2] << 2) |
                                ((uint32_t)m->x_h_cur[3] << 3) |
                                ((uint32_t)m->x_h_cur[4] << 4) |
                                ((uint32_t)m->x_h_cur[5] << 5);
                b1 = (int)(hkey & (uint32_t)(m->B - 1));
            } else {
                b1 = (int)m->tok_bucket[m->tok_lag1];
            }
            bkt_l2[1] = b1;
            nf_l2_p[1] = eval_l2_pool(m, l2_pools[1], b1, cfg->tol, fired_l2[1], &nff_l2_p[1], nfb_l2_p[1]);
            nf_l2 += nf_l2_p[1];
            nff_l2 += nff_l2_p[1];
            res.l2_bank_fire[0] += (uint64_t)nfb_l2_p[1][0];
            res.l2_bank_fire[1] += (uint64_t)nfb_l2_p[1][1];
            res.l2_bank_fire[2] += (uint64_t)nfb_l2_p[1][2];
        }
        res.fire_l2_sum += (uint64_t)nf_l2;
        if (nff_l2 == 0) res.fine_zero_cnt++;

        int ind_cand[IND_HEADS] = {-1, -1, -1, -1};
        if (use_ind) ind_lookup(m, ind_cand);

        const uint16_t *pnodes = tr->path_nodes[tgt];
        const uint8_t  *pbits  = tr->path_bits[tgt];
        uint64_t t_loss = 0ULL, m_loss = 0ULL, f_loss = 0ULL;

        for (int d = 0; d < TREE_DEPTH; d++) {
            int node   = (int)pnodes[d];
            int y      = (int)pbits[d];
            int band   = (int)tr->node_band[node];
            int slot_c = (int)tr->node_slot[node];
            int slot_b = (int)tr->node_band_slot[node];
            int is_coarse = (band != 2);

            int vmul_d  = (band == 0) ? vmul_t : ((band == 1) ? vmul_m : vmul_f);
            int vreg_d  = (band == 0) ? vreg_t : ((band == 1) ? vreg_m : vreg_f);
            int vote_l2 = 0;
            for (int p = 0; p < n_l2; p++) {
                int nfu = is_coarse ? nf_l2_p[p] : nff_l2_p[p];
                vote_l2 += sum_pool_vote_node(l2_pools[p], bkt_l2[p], band, slot_c, slot_b, fired_l2[p], nfu);
            }
            int nf2_use = is_coarse ? nf_l2 : nff_l2;
            int vv_l2   = scale_vote(vote_l2, nf2_use, vmul_d, vreg_d, THRESH_T);

            int vv_ind = 0;
            if (use_ind) {
                for (int h = 0; h < IND_HEADS; h++) {
                    int vc = ind_cand[h];
                    if (vc >= 0 && (int)tr->path_nodes[vc][d] == node) {
                        int wh = (int)m->wh[h][d];
                        vv_ind += tr->path_bits[vc][d] ? wh : -wh;
                    }
                }
            }

            int vv_tot = vv_l2 + vv_ind;
            if (vv_tot < -THRESH_T) vv_tot = -THRESH_T;
            if (vv_tot >  THRESH_T) vv_tot =  THRESH_T;

            /* CRITICAL: Ground-truth branch probability ONLY. Never max(q, 4096 - q). */
            int q_tot  = (int)sig_lut[vv_tot + 64];
            int pq_tot = (y == 1) ? q_tot : (4096 - q_tot);
            uint64_t nll_tot = NLL_Q32_LUT[pq_tot];

            if (band == 0)      t_loss += nll_tot;
            else if (band == 1) m_loss += nll_tot;
            else                f_loss += nll_tot;
        }

        res.top_loss_q32    += t_loss;
        res.mid_loss_q32    += m_loss;
        res.coarse_loss_q32 += (t_loss + m_loss);
        res.fine_loss_q32   += f_loss;
        res.loss_q32        += (t_loss + m_loss + f_loss);
        res.pred_tokens++;

        advance_ctx(m, tgt, cfg);
    }

    res.decode_ns = now_ns() - t0;
    return res;
}

/* ---------- Weight Hash, Stats & Synthetic Decode Benchmark ---------- */

static uint64_t hash_bytes_fnv1a(uint64_t h, const uint8_t *buf, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)buf[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t hash_hidden_fnv1a(uint64_t h, const HiddenPool *hp) {
    size_t tot_c = (size_t)hp->num_buckets * (size_t)hp->C;
    h = hash_bytes_fnv1a(h, (const uint8_t *)hp->ta_pos, tot_c * CLAUSE_L);
    h = hash_bytes_fnv1a(h, (const uint8_t *)hp->ta_neg, tot_c * CLAUSE_L);
    h = hash_bytes_fnv1a(h, (const uint8_t *)hp->w_h, tot_c);
    return h;
}

static uint64_t hash_pool_fnv1a(uint64_t h, const PoolTable *pt) {
    size_t ta_half = (size_t)pt->num_buckets * (size_t)pt->C * CLAUSE_L;
    h = hash_bytes_fnv1a(h, (const uint8_t *)pt->ta_pos, ta_half);
    h = hash_bytes_fnv1a(h, (const uint8_t *)pt->ta_neg, ta_half);
    if (pt->top_i8) {
        h = hash_bytes_fnv1a(h, (const uint8_t *)pt->w_top, (size_t)pt->num_buckets * NUM_TOP * (size_t)pt->C);
        h = hash_bytes_fnv1a(h, pt->w_mid, (size_t)pt->num_buckets * NUM_MID * (size_t)(pt->C / 2));
    } else {
        h = hash_bytes_fnv1a(h, pt->w_coarse, (size_t)pt->num_buckets * NUM_COARSE * (size_t)(pt->C / 2));
    }
    h = hash_bytes_fnv1a(h, pt->w_fine, (size_t)pt->num_buckets * NUM_FINE * (size_t)(pt->C_fine / 2));
    return h;
}

static uint64_t compute_weight_hash(const DFAModel *m) {
    uint64_t h = 14695981039346656037ULL;
    h = hash_hidden_fnv1a(h, &m->h_shared);
    if (m->dfa_b1 > 0) h = hash_hidden_fnv1a(h, &m->h_routed);
    h = hash_pool_fnv1a(h, &m->table_a);
    if (m->dual_key) h = hash_pool_fnv1a(h, &m->table_b);
    if (m->induct) h = hash_bytes_fnv1a(h, (const uint8_t *)m->wh, sizeof(m->wh));
    return h;
}

typedef struct {
    uint64_t l1_polar_sum, l1_polar_den, l1_inc, l1_c_tot;
    uint64_t l2_polar_sum, l2_polar_den, l2_inc, l2_c_tot;
} TAStats;

static void accum_hidden_stats(const HiddenPool *hp, uint64_t *psum_out, uint64_t *pden_out,
                               uint64_t *inc_out, uint64_t *ctot_out) {
    size_t tot_c = (size_t)hp->num_buckets * (size_t)hp->C;
    uint64_t psum = 0ULL, inc = 0ULL;
    for (size_t gid = 0; gid < tot_c; gid++) {
        const int8_t *tp = hp->ta_pos + gid * CLAUSE_L;
        const int8_t *tn = hp->ta_neg + gid * CLAUSE_L;
        for (int l = 0; l < CLAUSE_L; l++) {
            int p = (int)tp[l], n = (int)tn[l];
            psum += (uint64_t)(p < 0 ? -p : p) + (uint64_t)(n < 0 ? -n : n);
            inc  += (uint64_t)((p >= 0 ? 1 : 0) + (n >= 0 ? 1 : 0));
        }
    }
    *psum_out += psum;
    *pden_out += (uint64_t)tot_c * (uint64_t)(CLAUSE_L * 2);
    *inc_out  += inc;
    *ctot_out += (uint64_t)tot_c;
}

static void accum_pool_stats(const PoolTable *pt, uint64_t *psum_out, uint64_t *pden_out,
                             uint64_t *inc_out, uint64_t *ctot_out) {
    size_t tot_c = (size_t)pt->num_buckets * (size_t)pt->C;
    uint64_t psum = 0ULL, inc = 0ULL;
    for (size_t gid = 0; gid < tot_c; gid++) {
        const int8_t *tp = pt->ta_pos + gid * CLAUSE_L;
        const int8_t *tn = pt->ta_neg + gid * CLAUSE_L;
        for (int l = 0; l < CLAUSE_L; l++) {
            int p = (int)tp[l], n = (int)tn[l];
            psum += (uint64_t)(p < 0 ? -p : p) + (uint64_t)(n < 0 ? -n : n);
            inc  += (uint64_t)((p >= 0 ? 1 : 0) + (n >= 0 ? 1 : 0));
        }
    }
    *psum_out += psum;
    *pden_out += (uint64_t)tot_c * (uint64_t)(CLAUSE_L * 2);
    *inc_out  += inc;
    *ctot_out += (uint64_t)tot_c;
}

static TAStats compute_ta_stats(const DFAModel *m) {
    TAStats st;
    memset(&st, 0, sizeof(st));
    accum_hidden_stats(&m->h_shared, &st.l1_polar_sum, &st.l1_polar_den, &st.l1_inc, &st.l1_c_tot);
    if (m->dfa_b1 > 0) accum_hidden_stats(&m->h_routed, &st.l1_polar_sum, &st.l1_polar_den, &st.l1_inc, &st.l1_c_tot);
    accum_pool_stats(&m->table_a, &st.l2_polar_sum, &st.l2_polar_den, &st.l2_inc, &st.l2_c_tot);
    if (m->dual_key) accum_pool_stats(&m->table_b, &st.l2_polar_sum, &st.l2_polar_den, &st.l2_inc, &st.l2_c_tot);
    return st;
}

static void populate_hidden_synthetic(HiddenPool *hp, int k_per_clause, uint64_t *st) {
    size_t tot_c = (size_t)hp->num_buckets * (size_t)hp->C;
    for (size_t gid = 0; gid < tot_c; gid++) {
        int8_t *tp = hp->ta_pos + gid * CLAUSE_L;
        int8_t *tn = hp->ta_neg + gid * CLAUSE_L;
        uint16_t ip = 0U, in = 0U;
        for (int j = 0; j < k_per_clause && j < CLAUSE_L; j++) {
            uint64_t r = splitmix64_next(st);
            int l = (int)(r & 15ULL);
            if (((ip | in) >> l) & 1U) continue;
            if ((r >> 8) & 1ULL) { tp[l] = 64; ip |= (uint16_t)(1U << l); }
            else                 { tn[l] = 64; in |= (uint16_t)(1U << l); }
        }
        hp->inc_pos[gid] = ip;
        hp->inc_neg[gid] = in;
        hp->w_h[gid] = (gid & 1ULL) ? (int8_t)3 : (int8_t)-3;
        rebuild_act_hidden(hp, gid);
    }
}

static void populate_pool_synthetic(PoolTable *pt, int k_per_clause, uint64_t *st) {
    size_t tot_c = (size_t)pt->num_buckets * (size_t)pt->C;
    for (size_t gid = 0; gid < tot_c; gid++) {
        int8_t *tp = pt->ta_pos + gid * CLAUSE_L;
        int8_t *tn = pt->ta_neg + gid * CLAUSE_L;
        uint16_t ip = 0U, in = 0U;
        for (int j = 0; j < k_per_clause && j < CLAUSE_L; j++) {
            uint64_t r = splitmix64_next(st);
            int l = (int)(r & 15ULL);
            if (((ip | in) >> l) & 1U) continue;
            if ((r >> 8) & 1ULL) { tp[l] = 64; ip |= (uint16_t)(1U << l); }
            else                 { tn[l] = 64; in |= (uint16_t)(1U << l); }
        }
        pt->inc_pos[gid] = ip;
        pt->inc_neg[gid] = in;
        rebuild_act_pool(pt, gid);
    }
}

/* ---------- Main ---------- */

int main(int argc, char **argv) {
    Config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.dim = 4096;
    cfg.buckets = 16;
    cfg.dual_key = 1;
    cfg.top_i8 = 1;
    cfg.top_wmax = 31;
    cfg.b0 = 512; cfg.b1 = 1280; cfg.b2 = 256;
    cfg.tol = 0;
    cfg.slow_sh = 4;

    /* Layer 1 DFA Hidden Bit defaults */
    cfg.dfa_h = 64;
    cfg.dfa_b1 = 4;
    cfg.dfa_skip_mode = DFA_SKIP_4GRAM;
    cfg.dfa_b_mode = 1;
    cfg.dfa_err_sh = 7;
    cfg.dfa_homeo = 1;
    cfg.dfa_homeo_sh = 5;
    cfg.h_ema_sh = 3;
    cfg.h_wmax = 15;
    cfg.h_vmul = 16;
    cfg.h_vreg = 2;
    cfg.h_k_nf = 3;
    cfg.h_w_shift = 0;
    cfg.h_ta_shift = 0;
    cfg.h_ta_cap = 3;
    cfg.h_k_mem = 1;
    cfg.h_k_fgt = 2;
    cfg.h_k_t2 = 1;
    cfg.h_tol = 0;
    cfg.dfa_freeze_l1 = 0;

    cfg.sig_mode = 1;
    cfg.vmul = 16; cfg.vreg = 4;
    cfg.vmul_top = 8; cfg.vreg_top = 4;
    cfg.vmul_fine = 18; cfg.vreg_fine = 2;
    cfg.induct = 1;
    cfg.ind_win = 1024;
    cfg.ind_shift = 5;
    cfg.k_mem_crisp = 1; cfg.k_fgt_crisp = 2; cfg.k_t2_crisp = 1;
    cfg.k_mem_slow  = 3; cfg.k_fgt_slow  = 1; cfg.k_t2_slow  = 2;
    cfg.k_nf0 = 7; cfg.k_nf1 = 9; cfg.k_nf2 = 9;
    cfg.w_shift = 0;
    cfg.top_w_shift_delta = -1;
    cfg.ta_shift = 0;
    cfg.w_anneal = 1;
    cfg.ta_anneal = 1;
    cfg.max_w_shift = 5;
    cfg.max_ta_shift = 7;
    cfg.ta_cap0 = 4; cfg.ta_cap1 = 8; cfg.ta_cap2 = 3;
    cfg.half_cap_scale = 1;
    cfg.eos_id = 2;
    cfg.epochs = 1;
    cfg.start_epoch = 1;
    cfg.train_tokens = 600000;
    cfg.seed = 42ULL;
    cfg.run_no_h_ablation = 1;

    const char *train_path = "data/train_bpe512.u16";
    const char *val_path   = "data/val_bpe512.u16";
    const char *tree_path  = "data/semfreq_tree.bin";
    const char *rank_path  = "data/tok_rank.u16";
    const char *arm_name   = "hd_v7_dfa_run";
    const char *load_ckpt  = NULL;
    const char *save_ckpt  = NULL;
    uint64_t val_bytes     = 276519ULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--arm") == 0 && i + 1 < argc) arm_name = argv[++i];
        else if (strcmp(argv[i], "--dim") == 0 && i + 1 < argc) cfg.dim = atoi(argv[++i]);
        else if (strcmp(argv[i], "--buckets") == 0 && i + 1 < argc) cfg.buckets = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dual-key") == 0 && i + 1 < argc) cfg.dual_key = atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-i8") == 0 && i + 1 < argc) cfg.top_i8 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-wmax") == 0 && i + 1 < argc) cfg.top_wmax = atoi(argv[++i]);
        else if (strcmp(argv[i], "--b0") == 0 && i + 1 < argc) cfg.b0 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--b1") == 0 && i + 1 < argc) cfg.b1 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--b2") == 0 && i + 1 < argc) cfg.b2 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tol") == 0 && i + 1 < argc) cfg.tol = atoi(argv[++i]);
        else if (strcmp(argv[i], "--slow-sh") == 0 && i + 1 < argc) cfg.slow_sh = atoi(argv[++i]);
        /* DFA CLI flags */
        else if (strcmp(argv[i], "--dfa-h") == 0 && i + 1 < argc) cfg.dfa_h = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dfa-b1") == 0 && i + 1 < argc) cfg.dfa_b1 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dfa-skip-mode") == 0 && i + 1 < argc) {
            const char *s = argv[++i];
            if (strcmp(s, "lag0") == 0)        cfg.dfa_skip_mode = DFA_SKIP_LAG0;
            else if (strcmp(s, "4gram") == 0)  cfg.dfa_skip_mode = DFA_SKIP_4GRAM;
            else if (strcmp(s, "hybrid") == 0) cfg.dfa_skip_mode = DFA_SKIP_HYBRID;
            else { fprintf(stderr, "Unknown --dfa-skip-mode: %s\n", s); return 1; }
        }
        else if (strcmp(argv[i], "--dfa-b-mode") == 0 && i + 1 < argc) cfg.dfa_b_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dfa-err-sh") == 0 && i + 1 < argc) cfg.dfa_err_sh = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dfa-homeo") == 0 && i + 1 < argc) cfg.dfa_homeo = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dfa-homeo-sh") == 0 && i + 1 < argc) cfg.dfa_homeo_sh = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h-ema-sh") == 0 && i + 1 < argc) cfg.h_ema_sh = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h-wmax") == 0 && i + 1 < argc) cfg.h_wmax = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h-vmul") == 0 && i + 1 < argc) cfg.h_vmul = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h-vreg") == 0 && i + 1 < argc) cfg.h_vreg = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h-k-nf") == 0 && i + 1 < argc) cfg.h_k_nf = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h-w-shift") == 0 && i + 1 < argc) cfg.h_w_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h-ta-shift") == 0 && i + 1 < argc) cfg.h_ta_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h-ta-cap") == 0 && i + 1 < argc) cfg.h_ta_cap = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h-tol") == 0 && i + 1 < argc) cfg.h_tol = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dfa-freeze-l1") == 0 && i + 1 < argc) cfg.dfa_freeze_l1 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--run-no-h-ablation") == 0 && i + 1 < argc) cfg.run_no_h_ablation = atoi(argv[++i]);
        /* Shared CLI flags */
        else if (strcmp(argv[i], "--sig-mode") == 0 && i + 1 < argc) cfg.sig_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vmul") == 0 && i + 1 < argc) cfg.vmul = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vreg") == 0 && i + 1 < argc) cfg.vreg = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vmul-top") == 0 && i + 1 < argc) cfg.vmul_top = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vreg-top") == 0 && i + 1 < argc) cfg.vreg_top = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vmul-fine") == 0 && i + 1 < argc) cfg.vmul_fine = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vreg-fine") == 0 && i + 1 < argc) cfg.vreg_fine = atoi(argv[++i]);
        else if (strcmp(argv[i], "--induct") == 0 && i + 1 < argc) cfg.induct = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ind-win") == 0 && i + 1 < argc) cfg.ind_win = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ind-shift") == 0 && i + 1 < argc) cfg.ind_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-nf0") == 0 && i + 1 < argc) cfg.k_nf0 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-nf1") == 0 && i + 1 < argc) cfg.k_nf1 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-nf2") == 0 && i + 1 < argc) cfg.k_nf2 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--w-shift") == 0 && i + 1 < argc) cfg.w_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-w-shift-delta") == 0 && i + 1 < argc) cfg.top_w_shift_delta = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ta-shift") == 0 && i + 1 < argc) cfg.ta_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--w-anneal") == 0 && i + 1 < argc) cfg.w_anneal = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ta-anneal") == 0 && i + 1 < argc) cfg.ta_anneal = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-w-shift") == 0 && i + 1 < argc) cfg.max_w_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-ta-shift") == 0 && i + 1 < argc) cfg.max_ta_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ta-cap0") == 0 && i + 1 < argc) cfg.ta_cap0 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ta-cap1") == 0 && i + 1 < argc) cfg.ta_cap1 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ta-cap2") == 0 && i + 1 < argc) cfg.ta_cap2 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--half-cap-scale") == 0 && i + 1 < argc) cfg.half_cap_scale = atoi(argv[++i]);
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

    if (cfg.dfa_h != 64 && cfg.dfa_h != 128) {
        fprintf(stderr, "ERROR: --dfa-h must be 64 or 128\n");
        return 1;
    }
    if (cfg.dfa_b1 != 0 && cfg.dfa_b1 != 4) {
        fprintf(stderr, "ERROR: --dfa-b1 must be 0 or 4\n");
        return 1;
    }
    if ((cfg.b0 + cfg.b1 + cfg.b2) != C_FULL) {
        fprintf(stderr, "ERROR: b0+b1+b2 must equal %d\n", C_FULL);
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
        if (!train_toks) { free(val_toks); return 1; }
    }

    DFAModel *model = (DFAModel *)alloc_aligned_zero(32, sizeof(DFAModel));
    model_init(model, &cfg, tok_rank);

    uint64_t rng = cfg.seed ? cfg.seed : 1ULL;
    if (load_ckpt != NULL) {
        int loaded_ep = 0;
        if (load_checkpoint(load_ckpt, model, &rng, &loaded_ep) != 0) {
            model_free(model); free(model); free(val_toks); free(train_toks);
            return 1;
        }
        if (cfg.start_epoch <= loaded_ep) cfg.start_epoch = loaded_ep + 1;
    }

    if (cfg.bench_decode_k > 0) {
        uint64_t sst = cfg.seed ^ 0x123456789ABCDEF0ULL;
        populate_hidden_synthetic(&model->h_shared, cfg.bench_decode_k / 2 > 0 ? cfg.bench_decode_k / 2 : 4, &sst);
        if (model->dfa_b1 > 0) {
            populate_hidden_synthetic(&model->h_routed, cfg.bench_decode_k / 2 > 0 ? cfg.bench_decode_k / 2 : 4, &sst);
        }
        populate_pool_synthetic(&model->table_a, cfg.bench_decode_k, &sst);
        if (model->dual_key) populate_pool_synthetic(&model->table_b, cfg.bench_decode_k, &sst);
    }

    int c_l1_act = L1_H_SHARED_C + (model->dfa_b1 > 0 ? L1_H_ROUTED_C : 0);
    int c_l2_act = C_FULL;

    uint64_t train_ms = 0ULL;
    if (!cfg.eval_untrained && cfg.epochs >= cfg.start_epoch) {
        uint64_t t_start = now_ns();
        for (int ep = cfg.start_epoch; ep <= cfg.epochs; ep++) {
            Config ep_cfg = cfg;
            if (cfg.w_anneal > 0 && ep > 1) {
                int ws = cfg.w_shift + (ep - 1);
                if (cfg.max_w_shift > 0 && ws > cfg.max_w_shift) ws = cfg.max_w_shift;
                ep_cfg.w_shift = ws;
                int hws = cfg.h_w_shift + (ep - 1);
                if (cfg.max_w_shift > 0 && hws > cfg.max_w_shift) hws = cfg.max_w_shift;
                ep_cfg.h_w_shift = hws;
            }
            if (cfg.ta_anneal > 0 && cfg.w_anneal > 0 && ep > 1) {
                int ts = cfg.ta_shift + (ep - 1);
                if (cfg.max_ta_shift > 0 && ts > cfg.max_ta_shift) ts = cfg.max_ta_shift;
                ep_cfg.ta_shift = ts;
                int hts = cfg.h_ta_shift + (ep - 1);
                if (cfg.max_ta_shift > 0 && hts > cfg.max_ta_shift) hts = cfg.max_ta_shift;
                ep_cfg.h_ta_shift = hts;
            }
            train_epoch(model, &tree, train_toks, n_train, &ep_cfg, &rng);
            EvalResult ev = eval_stream(model, &tree, val_toks, n_val, &cfg, 0);

            uint64_t bpb  = (((ev.loss_q32 >> 32) * 10000ULL) + (((ev.loss_q32 & 0xFFFFFFFFULL) * 10000ULL) >> 32)) / val_bytes;
            uint64_t cbpb = (((ev.coarse_loss_q32 >> 32) * 10000ULL) + (((ev.coarse_loss_q32 & 0xFFFFFFFFULL) * 10000ULL) >> 32)) / val_bytes;
            uint64_t fbpb = (((ev.fine_loss_q32 >> 32) * 10000ULL) + (((ev.fine_loss_q32 & 0xFFFFFFFFULL) * 10000ULL) >> 32)) / val_bytes;
            uint64_t f1_x100 = (ev.fire_l1_sum * 10000ULL) / (ev.pred_tokens * (uint64_t)c_l1_act);
            uint64_t f2_x100 = (ev.fire_l2_sum * 10000ULL) / (ev.pred_tokens * (uint64_t)c_l2_act);
            TAStats st = compute_ta_stats(model);
            uint64_t p1 = (st.l1_polar_sum * 100ULL) / st.l1_polar_den;
            uint64_t p2 = (st.l2_polar_sum * 100ULL) / st.l2_polar_den;

            uint64_t ent_sum = 0ULL;
            int dead_bits = 0;
            for (int j = 0; j < model->dfa_h; j++) {
                uint64_t ones = ev.h_ones_cnt[j];
                uint64_t zeros = ev.pred_tokens - ones;
                uint64_t mn = (ones < zeros) ? ones : zeros;
                ent_sum += (mn * 20000ULL) / ev.pred_tokens;
                if (mn * 100ULL < ev.pred_tokens) dead_bits++;
            }
            uint64_t ent_x100 = ent_sum / (uint64_t)model->dfa_h;

            fprintf(stderr, "[%s ep %d/%d] val_bpb=%llu.%04llu (d0..6=%llu.%04llu d7..8=%llu.%04llu) f1=%llu.%02llu%% f2=%llu.%02llu%% H_ent=%llu.%02llu%% dead=%d/%d pol1=%llu.%02llu pol2=%llu.%02llu\n",
                    arm_name, ep, cfg.epochs,
                    (unsigned long long)(bpb / 10000ULL), (unsigned long long)(bpb % 10000ULL),
                    (unsigned long long)(cbpb / 10000ULL), (unsigned long long)(cbpb % 10000ULL),
                    (unsigned long long)(fbpb / 10000ULL), (unsigned long long)(fbpb % 10000ULL),
                    (unsigned long long)(f1_x100 / 100ULL), (unsigned long long)(f1_x100 % 100ULL),
                    (unsigned long long)(f2_x100 / 100ULL), (unsigned long long)(f2_x100 % 100ULL),
                    (unsigned long long)(ent_x100 / 100ULL), (unsigned long long)(ent_x100 % 100ULL),
                    dead_bits, model->dfa_h,
                    (unsigned long long)(p1 / 100ULL), (unsigned long long)(p1 % 100ULL),
                    (unsigned long long)(p2 / 100ULL), (unsigned long long)(p2 % 100ULL));
        }
        train_ms = (now_ns() - t_start) / 1000000ULL;
        if (save_ckpt != NULL) {
            if (save_checkpoint(save_ckpt, model, rng, cfg.epochs) != 0) {
                model_free(model); free(model); free(val_toks); free(train_toks);
                return 1;
            }
        }
    }

    EvalResult ev = eval_stream(model, &tree, val_toks, n_val, &cfg, 0);
    uint64_t no_h_loss_q32 = ev.loss_q32;
    if (!cfg.eval_untrained && cfg.bench_decode_k == 0 && cfg.run_no_h_ablation) {
        EvalResult ev_noh = eval_stream(model, &tree, val_toks, n_val, &cfg, 1);
        no_h_loss_q32 = ev_noh.loss_q32;
    }

    uint64_t ent_sum = 0ULL;
    int dead_bits = 0;
    for (int j = 0; j < model->dfa_h; j++) {
        uint64_t ones = ev.h_ones_cnt[j];
        uint64_t zeros = ev.pred_tokens - ones;
        uint64_t mn = (ones < zeros) ? ones : zeros;
        ent_sum += (mn * 20000ULL) / ev.pred_tokens;
        if (mn * 100ULL < ev.pred_tokens) dead_bits++;
    }
    uint64_t ent_x100 = ent_sum / (uint64_t)model->dfa_h;
    uint64_t h_zvote_x100 = (ev.h_zero_vote_cnt * 10000ULL) / (ev.pred_tokens * (uint64_t)model->dfa_h);

    TAStats st = compute_ta_stats(model);
    uint64_t whash = compute_weight_hash(model);

    size_t l1_bytes  = model_l1_bytes(model);
    size_t l2_bytes  = model_l2_bytes(model);
    size_t ind_bytes = model_induct_bytes(model);
    size_t tot_bytes = model_total_bytes(model);

    printf("ARM=%s\n", arm_name);
    printf("D=%d\n", cfg.dim);
    printf("BUCKETS=%d\n", model->B);
    printf("DUAL_KEY=%d\n", model->dual_key);
    printf("TOP_I8=%d\n", model->top_i8);
    printf("DFA_H=%d\n", model->dfa_h);
    printf("DFA_B1=%d\n", model->dfa_b1);
    printf("DFA_SKIP_MODE=%d\n", model->dfa_skip_mode);
    printf("DFA_B_MODE=%d\n", cfg.dfa_b_mode);
    printf("DFA_ERR_SH=%d\n", cfg.dfa_err_sh);
    printf("DFA_HOMEO=%d\n", cfg.dfa_homeo);
    printf("DFA_FREEZE_L1=%d\n", cfg.dfa_freeze_l1);
    printf("C_L1_ACTIVE=%d\n", c_l1_act);
    printf("C_L2_ACTIVE=%d\n", c_l2_act);
    printf("C_TOTAL=%llu\n", (unsigned long long)(st.l1_c_tot + st.l2_c_tot));
    printf("INDUCT=%d\n", model->induct);
    printf("SEED=%llu\n", (unsigned long long)cfg.seed);
    printf("TRAIN_TOKENS=%llu\n", (unsigned long long)n_train);
    printf("EPOCHS=%d\n", cfg.epochs);
    printf("L1_BYTES=%llu\n", (unsigned long long)l1_bytes);
    printf("L2_BYTES=%llu\n", (unsigned long long)l2_bytes);
    printf("IND_BYTES=%llu\n", (unsigned long long)ind_bytes);
    printf("MODEL_BYTES=%llu\n", (unsigned long long)tot_bytes);
    printf("LOSS_Q32=%llu\n", (unsigned long long)ev.loss_q32);
    printf("NO_H_LOSS_Q32=%llu\n", (unsigned long long)no_h_loss_q32);
    printf("TOP_LOSS_Q32=%llu\n", (unsigned long long)ev.top_loss_q32);
    printf("MID_LOSS_Q32=%llu\n", (unsigned long long)ev.mid_loss_q32);
    printf("COARSE_LOSS_Q32=%llu\n", (unsigned long long)ev.coarse_loss_q32);
    printf("FINE_LOSS_Q32=%llu\n", (unsigned long long)ev.fine_loss_q32);
    printf("VAL_PRED_TOKENS=%llu\n", (unsigned long long)ev.pred_tokens);
    printf("VAL_BYTES=%llu\n", (unsigned long long)val_bytes);
    printf("FIRE_L1_SUM=%llu\n", (unsigned long long)ev.fire_l1_sum);
    printf("FIRE_L1_DEN=%llu\n", (unsigned long long)(ev.pred_tokens * (uint64_t)c_l1_act));
    printf("FIRE_L2_SUM=%llu\n", (unsigned long long)ev.fire_l2_sum);
    printf("FIRE_L2_DEN=%llu\n", (unsigned long long)(ev.pred_tokens * (uint64_t)c_l2_act));
    printf("L2_B0_FIRE=%llu\n", (unsigned long long)ev.l2_bank_fire[0]);
    printf("L2_B1_FIRE=%llu\n", (unsigned long long)ev.l2_bank_fire[1]);
    printf("L2_B2_FIRE=%llu\n", (unsigned long long)ev.l2_bank_fire[2]);
    printf("H_ENT_PCT_X100=%llu\n", (unsigned long long)ent_x100);
    printf("H_DEAD_BITS=%d\n", dead_bits);
    printf("H_ZERO_VOTE_X100=%llu\n", (unsigned long long)h_zvote_x100);
    printf("FINE_ZERO_CNT=%llu\n", (unsigned long long)ev.fine_zero_cnt);
    printf("L1_POLAR_SUM=%llu\n", (unsigned long long)st.l1_polar_sum);
    printf("L1_POLAR_DEN=%llu\n", (unsigned long long)st.l1_polar_den);
    printf("L2_POLAR_SUM=%llu\n", (unsigned long long)st.l2_polar_sum);
    printf("L2_POLAR_DEN=%llu\n", (unsigned long long)st.l2_polar_den);
    printf("L1_INC=%llu\n", (unsigned long long)st.l1_inc);
    printf("L1_C_TOT=%llu\n", (unsigned long long)st.l1_c_tot);
    printf("L2_INC=%llu\n", (unsigned long long)st.l2_inc);
    printf("L2_C_TOT=%llu\n", (unsigned long long)st.l2_c_tot);
    printf("DECODE_NS=%llu\n", (unsigned long long)ev.decode_ns);
    printf("TRAIN_MS=%llu\n", (unsigned long long)train_ms);
    printf("WEIGHT_HASH=0x%016llx\n", (unsigned long long)whash);

    model_free(model);
    free(model);
    free(val_toks);
    free(train_toks);
    return 0;
}
