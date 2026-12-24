/*
 * deep_tm_lm_cf.c — Deep Multi-Layer Pure-Tsetlin Language Model with Exact 1-Bit
 *                   Counterfactual Credit Assignment (miss == 0 / miss == 1)
 *
 * Hard Constraints (Non-Negotiable):
 *   1. ZERO FP (0 FP types, 0 FP math, 0 FP CPU instructions).
 *   2. Pure Tsetlin / pure integer local learning only (0 BPTT, 0 backprop, 0 Adam).
 *   3. True cross-entropy scoring: pq = (y == 1) ? q : (4096 - q).
 *   4. Bit-exact determinism & bit-exact checkpoint save/resume.
 *
 * Capabilities:
 *   - Credit modes (--credit cf | dfa | none):
 *       cf   : Exact miss == 0 / miss == 1 counterfactual credit assignment
 *              + Top-K sparse hidden-bit gating + homeostatic balance.
 *       dfa  : Fixed random {-1, +1} integer DFA control (v7_dfa parity).
 *       none : Frozen random hidden layer control.
 *   - Arbitrary 2-Layer or 3-Layer stack (--depth 2 | 3):
 *       depth=2: raw -> L1 (h1) -> L2 (SemFreq Tree)
 *       depth=3: raw -> L1 (h1) -> L2_mid (h2) -> L3 (SemFreq Tree)
 *                with exact recursive miss 0/1 back-projection L3 -> L2_mid -> L1.
 *   - Configurable capacity split (--h-b1, --h-c-routed, --h-c-shared, --buckets):
 *       Supports both 97/3 (v7_dfa parity, 5.12 MiB) and 50/50 (2.61 MiB L1 + 2.48 MiB L2).
 *   - Skip modes (--skip-mode lag0 | 4gram | hybrid | dual_h).
 *   - Native TA-depth consolidation (--consolidate 0 | 1) + 3-domain continual eval.
 *
 * Compile:
 *   gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native deep_tm_lm_cf.c -o deep_tm_lm_cf
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../hd-tm/hd_luts.h"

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
#define MAX_L1_H_C       2048
#define MAX_CPH          32

/* Credit assignment modes */
#define CREDIT_NONE      0
#define CREDIT_DFA       1
#define CREDIT_CF        2

/* Output layer skip modes */
#define SKIP_LAG0        0  /* L2 reads ONLY [raw Lag-0 || h_cur || h_prev || h_ema] */
#define SKIP_4GRAM       1  /* L2 Bank0=AB, Bank1=ABC, Bank2=A+h_cur+h_ema */
#define SKIP_HYBRID      2  /* L2 Bank0=A+B+h_cur, Bank1=ABC, Bank2=A+h_cur+h_ema */
#define SKIP_DUAL_H      3  /* table_a=4gram(AB/ABC/AHEMA), table_b=hidden(AH/AHP/HHEMA) */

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
#define BK_PAIR_HHP      9  /*  8 h_cur + 8 h_prev (for 3L mid layer) */
#define BK_TRIPLE_HHPEM 10  /*  6 h_cur + 5 h_prev + 5 h_ema (for 3L mid layer) */

/* 4-head induction sidecar constants */
#define IND_HEADS        4
#define IND_HT_SIZE      8192
#define IND_HT_MASK      (IND_HT_SIZE - 1)
#define IND_MAX_WIN      2048
#define CKPT_MAGIC       0x43465431U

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

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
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
    if (!f) { fprintf(stderr, "ERROR: cannot open tree file %s\n", path); return -1; }
    uint32_t hdr[3];
    if (fread(hdr, sizeof(uint32_t), 3, f) != 3) { fclose(f); return -1; }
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
    if (c_cnt != NUM_COARSE || t_cnt != NUM_TOP || m_cnt != NUM_MID || f_cnt != NUM_FINE) return -1;
    return 0;
}

static int load_tok_rank(const char *path, uint16_t tok_rank[VOCAB_SIZE]) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open tok_rank file %s\n", path); return -1; }
    if (fread(tok_rank, sizeof(uint16_t), VOCAB_SIZE, f) != VOCAB_SIZE) { fclose(f); return -1; }
    fclose(f);
    return 0;
}

static uint16_t *load_u16_tokens(const char *path, size_t max_toks, size_t *out_n) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open token file %s\n", path); return NULL; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0 || (sz & 1L) != 0) { fclose(f); return NULL; }
    rewind(f);
    size_t n = (size_t)sz / sizeof(uint16_t);
    if (max_toks > 0 && n > max_toks) n = max_toks;
    uint16_t *buf = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, sizeof(uint16_t), n, f) != n) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *out_n = n;
    return buf;
}

/* ---------- Config & Model Structures ---------- */

typedef struct {
    int dim;
    int depth;               /* 2 or 3 */
    int credit_mode;         /* CREDIT_CF / CREDIT_DFA / CREDIT_NONE */
    int skip_mode;           /* SKIP_LAG0 / SKIP_4GRAM / SKIP_HYBRID / SKIP_DUAL_H */

    /* Output Layer (L2 or L3) */
    int buckets;             /* B in {1, 4, 8, 16, 32, 64} */
    int dual_key;            /* 1 = two B-bucket half-tables */
    int top_i8;              /* 1 = d0..4 int8 weights */
    int top_wmax;            /* clamp for d0..4 int8 */
    int b0, b1, b2;          /* Output full-pool bank split (sum = 2048) */
    int tol;
    int slow_sh;

    /* Hidden Layer 1 (and optional Middle Layer 2 when depth=3) */
    int h_bits;              /* H in {64, 128} */
    int h_b1;                /* Routed L1 buckets in {0, 4, 8, 16, 32, 64} */
    int h_c_shared;          /* L1 shared clauses (e.g. 768 or 1024) */
    int h_c_routed;          /* L1 routed clauses/bucket (e.g. 1024 or 1280) */
    int m_b1;                /* Routed L2_mid buckets when depth=3 (e.g. 4 or 16) */
    int m_c_shared;          /* L2_mid shared clauses (e.g. 512) */
    int m_c_routed;          /* L2_mid routed clauses/bucket (e.g. 512 or 1024) */

    /* Counterfactual & DFA credit hyperparameters */
    int cf_topk;             /* Top-K flip bits (0 = all positive sens bits) */
    int cf_topk_hold;        /* Top-Kh hold bits (0 = none, -1 = half of topk) */
    int cf_err_sh;           /* Right shift on |sens| -> [1..64] (default 6) */
    int cf_use_near;         /* 1 = include miss==1 near-miss credit (default 1) */
    int dfa_err_sh;          /* DFA projection shift (default 7) */
    int homeo;               /* 1 = homeostatic anti-collapse nudge */
    int homeo_sh;            /* Shift for homeostatic balance nudge */
    int h_ema_sh;
    int h_wmax;
    int h_vmul, h_vreg;
    int h_k_nf;
    int h_w_shift, h_ta_shift;
    int h_ta_cap;
    int h_k_mem, h_k_fgt, h_k_t2;
    int h_tol;
    int consolidate;         /* 1 = native TA-depth inertia for continual learning */

    /* Output readout & training */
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
    size_t train_offset;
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

typedef struct {
    int num_buckets;
    int C;
    int H;
    int c_per_h;
    int b0_end;
    int b1_end;
    int is_mid;      /* 0 = raw context input; 1 = h1_cur/prev/ema input */
    int sentinel_idx;

    uint16_t  bit_cidx[MAX_H][MAX_CPH];
    uint16_t  *clause_idx;
    uint16_t  *crisp_mask;
    uint8_t   *clause_kind;
    uint8_t   *clause_bit;

    int8_t    *ta_pos;
    int8_t    *ta_neg;
    int8_t    *w_h;

    uint16_t  *inc_pos;
    uint16_t  *inc_neg;
    uint16_t  *pre4;
    ClauseAct *act;
} HiddenPool;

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
    int depth;
    int B;
    int dual_key;
    int top_i8;
    int top_wmax;
    int h_bits;
    int h_b1;
    int m_b1;
    int skip_mode;
    int induct;
    int ind_win;
    uint32_t ind_wmask;

    uint16_t tok_rank[VOCAB_SIZE];
    uint8_t  tok_bucket[VOCAB_SIZE];
    uint8_t  tok_h_bucket[VOCAB_SIZE];

    uint8_t *hv_bit0;
    uint8_t *hv_bit1;
    uint8_t *hv_bit2;
    int8_t  *hv_sgn;

    /* Fixed random DFA feedback matrix (used ONLY when --credit dfa) */
    int8_t  dfa_B_node[NUM_NODES][MAX_H];
    int8_t  dfa_B_node2[NUM_NODES][MAX_H];

    /* Layer 1 Hidden Bit Pools */
    HiddenPool h1_shared;
    HiddenPool h1_routed;

    /* Optional Layer 2 Middle Hidden Bit Pools (depth == 3) */
    HiddenPool h2_shared;
    HiddenPool h2_routed;

    /* Output Layer SemFreq Tree Pools */
    PoolTable table_a;
    PoolTable table_b;

    /* 4-head induction weights: 36 B */
    int8_t wh[IND_HEADS][TREE_DEPTH];

    /* Runtime Layer 1 raw context state */
    uint16_t tok_lag0, tok_lag1, tok_lag2, tok_lag3;
    int16_t  acc_slow[MAX_DIM] __attribute__((aligned(32)));
    uint8_t  x_slow[ROW_STRIDE] __attribute__((aligned(32)));
    int      rot_slow;

    /* Runtime Hidden States (L1 and optional L2) */
    uint8_t  x_h1_cur[ROW_STRIDE]  __attribute__((aligned(32)));
    uint8_t  x_h1_prev[ROW_STRIDE] __attribute__((aligned(32)));
    uint8_t  x_h1_ema[ROW_STRIDE]  __attribute__((aligned(32)));
    int16_t  acc_h1_ema[MAX_H];
    int16_t  h1_bal[MAX_H];
    uint32_t h1_bal_steps;

    uint8_t  x_h2_cur[ROW_STRIDE]  __attribute__((aligned(32)));
    uint8_t  x_h2_prev[ROW_STRIDE] __attribute__((aligned(32)));
    uint8_t  x_h2_ema[ROW_STRIDE]  __attribute__((aligned(32)));
    int16_t  acc_h2_ema[MAX_H];
    int16_t  h2_bal[MAX_H];
    uint32_t h2_bal_steps;

    /* Runtime 4-head induction sidecar */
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

    /* CF Diagnostics (0 learned bytes) */
    uint64_t stat_cf_m0_hits;
    uint64_t stat_cf_m1_hits;
    uint64_t stat_cf_flips;
    uint64_t stat_cf_holds;
    uint64_t stat_cf_steps;
} CFModel;

/* ---------- Helpers ---------- */

static inline int read_w_i4_row(const uint8_t *row, int c) {
    return (int)((row[c >> 1] >> ((c & 1) << 2)) & 0x0FU) - 8;
}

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
            kind == BK_TRIPLE_AHEMA || kind == BK_TRIPLE_ABH ||
            kind == BK_TRIPLE_HHPEM);
}

/* Which slot (1=a1, 2=a2, 3=a3, 0=none) reads the active current hidden vector h_cur? */
static inline int kind_hcur_slot(int kind) {
    if (kind == BK_PAIR_AH)      return 2;
    if (kind == BK_TRIPLE_AHP)   return 2;
    if (kind == BK_PAIR_HHEMA)   return 1;
    if (kind == BK_TRIPLE_AHEMA) return 2;
    if (kind == BK_TRIPLE_ABH)   return 3;
    if (kind == BK_PAIR_HHP)     return 1;
    if (kind == BK_TRIPLE_HHPEM) return 1;
    return 0;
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
    for (int l = 0; l < 16; l++) out[l] = (uint8_t)((mask16 >> l) & 1U);
}

/* ---------- Footprint Accounting (Strict) ---------- */

static size_t hidden_pool_bytes(const HiddenPool *hp) {
    size_t tot_c = (size_t)hp->num_buckets * (size_t)hp->C;
    return tot_c * (size_t)(CLAUSE_L * 2 + 1);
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

static size_t model_l1_bytes(const CFModel *m) {
    size_t s = hidden_pool_bytes(&m->h1_shared);
    if (m->h_b1 > 0) s += hidden_pool_bytes(&m->h1_routed);
    if (m->depth == 3) {
        s += hidden_pool_bytes(&m->h2_shared);
        if (m->m_b1 > 0) s += hidden_pool_bytes(&m->h2_routed);
    }
    return s;
}

static size_t model_l2_bytes(const CFModel *m) {
    size_t s = pool_total_bytes(&m->table_a);
    if (m->dual_key) s += pool_total_bytes(&m->table_b);
    return s;
}

static size_t model_induct_bytes(const CFModel *m) {
    return m->induct ? (size_t)(IND_HEADS * TREE_DEPTH) : 0ULL;
}

static size_t model_total_bytes(const CFModel *m) {
    return model_l1_bytes(m) + model_l2_bytes(m) + model_induct_bytes(m);
}

/* ---------- Initialization & Free ---------- */

static void sort_u16_range(uint16_t *a, int n) {
    for (int i = 1; i < n; i++) {
        uint16_t key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) { a[j + 1] = a[j]; j--; }
        a[j + 1] = key;
    }
}

static void sample_distinct(uint16_t *dst, int n, uint32_t mask, uint64_t *st) {
    for (int l = 0; l < n; l++) {
        uint16_t cand;
        for (;;) {
            cand = (uint16_t)(splitmix64_next(st) & mask);
            int dup = 0;
            for (int j = 0; j < l; j++) { if (dst[j] == cand) { dup = 1; break; } }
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
    int is_mid,
    uint32_t in_mask,
    uint64_t *cov_st
) {
    memset(hp, 0, sizeof(*hp));
    hp->num_buckets = num_buckets;
    hp->C = C;
    hp->H = H;
    hp->c_per_h = C / H;
    hp->is_mid = is_mid;
    hp->sentinel_idx = SENTINEL_IDX;
    if (hp->c_per_h < 4 || hp->c_per_h > MAX_CPH || (hp->c_per_h * H) != C) {
        fprintf(stderr, "ERROR: HiddenPool C=%d must be multiple of H=%d with c_per_h in [4..%d]\n",
                C, H, MAX_CPH);
        exit(1);
    }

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
    int q0 = cph / 4;
    int q1 = cph / 2;
    int q2 = cph - q0 - q1;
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
                hp->clause_bit[gid]  = (uint8_t)(c / q0);
                hp->clause_kind[gid] = is_mid ? BK_PAIR_HHP : BK_PAIR_AB;
                sample_distinct(cidx,     8, in_mask, cov_st);
                sample_distinct(cidx + 8, 8, in_mask, cov_st);
                hp->crisp_mask[gid] = 0xFFFFU;
            } else if (c < hp->b1_end) {
                hp->clause_bit[gid]  = (uint8_t)((c - hp->b0_end) / q1);
                hp->clause_kind[gid] = is_mid ? BK_TRIPLE_HHPEM : BK_TRIPLE_ABC;
                sample_distinct(cidx,      6, in_mask, cov_st);
                sample_distinct(cidx + 6,  5, in_mask, cov_st);
                sample_distinct(cidx + 11, 5, in_mask, cov_st);
                hp->crisp_mask[gid] = is_mid ? 0x07FFU : 0xFFFFU;
            } else {
                hp->clause_bit[gid]  = (uint8_t)((c - hp->b1_end) / q2);
                hp->clause_kind[gid] = is_mid ? BK_PAIR_HHEMA : BK_PAIR_ASLOW;
                sample_distinct(cidx,     8, in_mask, cov_st);
                sample_distinct(cidx + 8, 8, in_mask, cov_st);
                hp->crisp_mask[gid] = 0x00FFU;
            }
        }
    }

    memset(hp->ta_pos, (int)(int8_t)-1, tot_c * CLAUSE_L);
    memset(hp->ta_neg, (int)(int8_t)-1, tot_c * CLAUSE_L);
    memset(hp->w_h, 0, tot_c);
    for (size_t gid = 0; gid < tot_c; gid++) rebuild_act_hidden(hp, gid);
}

static void hidden_pool_free(HiddenPool *hp) {
    free(hp->clause_idx); free(hp->crisp_mask); free(hp->clause_kind); free(hp->clause_bit);
    free(hp->ta_pos); free(hp->ta_neg); free(hp->w_h);
    free(hp->inc_pos); free(hp->inc_neg); free(hp->pre4); free(hp->act);
    memset(hp, 0, sizeof(*hp));
}

static void pool_init(
    PoolTable *pt,
    int num_buckets, int C, int C_fine,
    int b0, int b1, int b2,
    const int bank_kind[3],
    int top_i8,
    const int k_nf[3], const int ta_cap[3],
    int k_mem_hi, int k_fgt_hi, int k_t2_hi,
    int k_mem_lo, int k_fgt_lo, int k_t2_lo,
    uint32_t dmask, uint32_t hmask, uint64_t *cov_st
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

    int b0_end = b0, b1_end = b0 + b1;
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
    for (size_t gid = 0; gid < tot_c; gid++) rebuild_act_pool(pt, gid);
}

static void pool_free(PoolTable *pt) {
    free(pt->clause_idx); free(pt->crisp_mask); free(pt->clause_bank);
    free(pt->ta_pos); free(pt->ta_neg);
    free(pt->w_coarse); free(pt->w_top); free(pt->w_mid); free(pt->w_fine);
    free(pt->inc_pos); free(pt->inc_neg); free(pt->pre4); free(pt->act);
    memset(pt, 0, sizeof(*pt));
}

static inline int scale_half_cap(int cap, int do_scale) {
    if (cap <= 0 || !do_scale) return cap;
    return (cap + 1) / 2;
}

static void model_init(CFModel *m, const Config *cfg, const uint16_t tok_rank[VOCAB_SIZE]) {
    memset(m, 0, sizeof(*m));
    int D = cfg->dim;
    int B = cfg->buckets;
    int H = cfg->h_bits;

    m->D = D;
    m->depth = cfg->depth;
    m->B = B;
    m->dual_key = cfg->dual_key;
    m->top_i8 = cfg->top_i8;
    m->top_wmax = cfg->top_wmax;
    m->h_bits = H;
    m->h_b1 = cfg->h_b1;
    m->m_b1 = cfg->m_b1;
    m->skip_mode = cfg->skip_mode;
    m->induct = cfg->induct;
    m->ind_win = cfg->ind_win;
    m->ind_wmask = (uint32_t)(cfg->ind_win - 1);

    uint32_t bmask  = (uint32_t)(B - 1);
    uint32_t hbmask = (cfg->h_b1 > 0) ? (uint32_t)(cfg->h_b1 - 1) : 0U;
    for (int v = 0; v < VOCAB_SIZE; v++) {
        m->tok_rank[v] = tok_rank[v];
        m->tok_bucket[v] = (uint8_t)(tok_rank[v] & bmask);
        m->tok_h_bucket[v] = (uint8_t)(tok_rank[v] & hbmask);
    }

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

    /* Fixed random DFA matrices (used ONLY when --credit dfa) */
    uint64_t dfa_st = cfg->seed ^ 0x6A09E667F3BCC908ULL;
    for (int n = 0; n < NUM_NODES; n++) {
        for (int j = 0; j < H; j++) {
            m->dfa_B_node[n][j]  = (splitmix64_next(&dfa_st) & 1ULL) ? (int8_t)1 : (int8_t)-1;
            m->dfa_B_node2[n][j] = (splitmix64_next(&dfa_st) & 1ULL) ? (int8_t)1 : (int8_t)-1;
        }
    }
    for (int j = 0; j < H; j++) {
        m->dfa_B_node[0][j]  = (j & 1) ? (int8_t)1 : (int8_t)-1;
        m->dfa_B_node2[0][j] = (j & 1) ? (int8_t)-1 : (int8_t)1;
    }

    uint64_t l1_cov = cfg->seed ^ 0xBB67AE8584CAA73BULL;
    uint32_t dmask = (uint32_t)(D - 1);
    uint32_t hmask = (uint32_t)(H - 1);
    hidden_pool_init(&m->h1_shared, 1, cfg->h_c_shared, H, 0, dmask, &l1_cov);
    if (cfg->h_b1 > 0) {
        hidden_pool_init(&m->h1_routed, cfg->h_b1, cfg->h_c_routed, H, 0, dmask, &l1_cov);
    }

    if (cfg->depth == 3) {
        uint64_t m_cov = cfg->seed ^ 0x510E527FADE682D1ULL;
        hidden_pool_init(&m->h2_shared, 1, cfg->m_c_shared, H, 1, hmask, &m_cov);
        if (cfg->m_b1 > 0) {
            hidden_pool_init(&m->h2_routed, cfg->m_b1, cfg->m_c_routed, H, 1, hmask, &m_cov);
        }
    }

    int bk_a[3], bk_b[3];
    if (cfg->skip_mode == SKIP_LAG0) {
        bk_a[0] = BK_PAIR_AH;      bk_a[1] = BK_TRIPLE_AHP;  bk_a[2] = BK_PAIR_HHEMA;
        bk_b[0] = BK_PAIR_AH;      bk_b[1] = BK_TRIPLE_AHP;  bk_b[2] = BK_PAIR_HHEMA;
    } else if (cfg->skip_mode == SKIP_4GRAM) {
        bk_a[0] = BK_PAIR_AB;      bk_a[1] = BK_TRIPLE_ABC;  bk_a[2] = BK_TRIPLE_AHEMA;
        bk_b[0] = BK_PAIR_AB;      bk_b[1] = BK_TRIPLE_ABC;  bk_b[2] = BK_TRIPLE_AHEMA;
    } else if (cfg->skip_mode == SKIP_HYBRID) {
        bk_a[0] = BK_TRIPLE_ABH;   bk_a[1] = BK_TRIPLE_ABC;  bk_a[2] = BK_TRIPLE_AHEMA;
        bk_b[0] = BK_TRIPLE_ABH;   bk_b[1] = BK_TRIPLE_ABC;  bk_b[2] = BK_TRIPLE_AHEMA;
    } else {
        /* SKIP_DUAL_H: table_a = full 4-gram; table_b = full hidden-conditioned */
        bk_a[0] = BK_PAIR_AB;      bk_a[1] = BK_TRIPLE_ABC;  bk_a[2] = BK_TRIPLE_AHEMA;
        bk_b[0] = BK_PAIR_AH;      bk_b[1] = BK_TRIPLE_AHP;  bk_b[2] = BK_PAIR_HHEMA;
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
                  cfg->b0, cfg->b1, cfg->b2, bk_a,
                  cfg->top_i8, knf_r, cap_full,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  cfg->k_mem_slow,  cfg->k_fgt_slow,  cfg->k_t2_slow,
                  dmask, hmask, &l2_cov);
    } else {
        int hb0 = cfg->b0 / 2;
        int hb1 = cfg->b1 / 2;
        int hb2 = C_HALF - hb0 - hb1;
        pool_init(&m->table_a, B, C_HALF, C_FINE_HALF,
                  hb0, hb1, hb2, bk_a,
                  cfg->top_i8, knf_r, cap_half,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  cfg->k_mem_slow,  cfg->k_fgt_slow,  cfg->k_t2_slow,
                  dmask, hmask, &l2_cov);
        pool_init(&m->table_b, B, C_HALF, C_FINE_HALF,
                  hb0, hb1, hb2, bk_b,
                  cfg->top_i8, knf_r, cap_half,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  cfg->k_mem_slow,  cfg->k_fgt_slow,  cfg->k_t2_slow,
                  dmask, hmask, &l2_cov);
    }

    m->story_gen = 1U;
    uint16_t rst = (uint16_t)(cfg->eos_id >= 0 ? cfg->eos_id : 0);
    m->tok_lag0 = m->tok_lag1 = m->tok_lag2 = m->tok_lag3 = rst;
}

static void model_free(CFModel *m) {
    free(m->hv_bit0); free(m->hv_bit1); free(m->hv_bit2); free(m->hv_sgn);
    hidden_pool_free(&m->h1_shared);
    if (m->h_b1 > 0) hidden_pool_free(&m->h1_routed);
    if (m->depth == 3) {
        hidden_pool_free(&m->h2_shared);
        if (m->m_b1 > 0) hidden_pool_free(&m->h2_routed);
    }
    pool_free(&m->table_a);
    if (m->dual_key) pool_free(&m->table_b);
}

/* ---------- Context, Induction & Hidden State Reset / Advance ---------- */

static inline void ind_reset_story(CFModel *m) {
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

static inline void reset_hidden_state(CFModel *m) {
    memset(m->x_h1_cur,  0, (size_t)m->h_bits);
    memset(m->x_h1_prev, 0, (size_t)m->h_bits);
    memset(m->x_h1_ema,  0, (size_t)m->h_bits);
    memset(m->acc_h1_ema, 0, (size_t)m->h_bits * sizeof(int16_t));
    m->x_h1_cur[SENTINEL_IDX] = m->x_h1_prev[SENTINEL_IDX] = m->x_h1_ema[SENTINEL_IDX] = 0U;

    memset(m->x_h2_cur,  0, (size_t)m->h_bits);
    memset(m->x_h2_prev, 0, (size_t)m->h_bits);
    memset(m->x_h2_ema,  0, (size_t)m->h_bits);
    memset(m->acc_h2_ema, 0, (size_t)m->h_bits * sizeof(int16_t));
    m->x_h2_cur[SENTINEL_IDX] = m->x_h2_prev[SENTINEL_IDX] = m->x_h2_ema[SENTINEL_IDX] = 0U;
}

static void model_reset_ctx(CFModel *m, const Config *cfg) {
    uint16_t rst = (uint16_t)(cfg->eos_id >= 0 ? cfg->eos_id : 0);
    m->tok_lag0 = m->tok_lag1 = m->tok_lag2 = m->tok_lag3 = rst;
    memset(m->acc_slow, 0, (size_t)cfg->dim * sizeof(int16_t));
    memset(m->x_slow, 0, sizeof(m->x_slow));
    m->rot_slow = 0;
    reset_hidden_state(m);
    if (m->induct) ind_reset_story(m);
}

static inline void ind_lookup(const CFModel *m, int cand[IND_HEADS]) {
    cand[0] = cand[1] = cand[2] = cand[3] = -1;
    uint32_t slen = m->story_len;
    if (slen < 2U) return;
    uint32_t gen = m->story_gen, wm = m->ind_wmask, win = (uint32_t)m->ind_win;
    uint16_t l0 = m->tok_lag0;

    if (m->h1_gen[l0] == gen) {
        uint32_t p = m->h1_pos[l0];
        if (p >= 1U && (slen - p) <= (win - 1U) && m->ind_hist[(p - 1U) & wm] == l0)
            cand[0] = (int)m->ind_hist[p & wm];
    }
    if (slen < 3U) return;
    uint16_t l1 = m->tok_lag1;
    uint32_t s2 = ind_hash2(l1, l0);
    if (m->h2_gen[s2] == gen) {
        uint32_t p = m->h2_pos[s2];
        if (p >= 2U && (slen - p) <= (win - 2U) &&
            m->ind_hist[(p - 1U) & wm] == l0 && m->ind_hist[(p - 2U) & wm] == l1)
            cand[1] = (int)m->ind_hist[p & wm];
    }
    if (slen < 4U) return;
    uint16_t l2 = m->tok_lag2;
    uint32_t s3 = ind_hash3(l2, l1, l0);
    if (m->h3_gen[s3] == gen) {
        uint32_t p = m->h3_pos[s3];
        if (p >= 3U && (slen - p) <= (win - 3U) &&
            m->ind_hist[(p - 1U) & wm] == l0 && m->ind_hist[(p - 2U) & wm] == l1 &&
            m->ind_hist[(p - 3U) & wm] == l2)
            cand[2] = (int)m->ind_hist[p & wm];
    }
    if (slen < 5U) return;
    uint16_t l3 = m->tok_lag3;
    uint32_t s4 = ind_hash4(l3, l2, l1, l0);
    if (m->h4_gen[s4] == gen) {
        uint32_t p = m->h4_pos[s4];
        if (p >= 4U && (slen - p) <= (win - 4U) &&
            m->ind_hist[(p - 1U) & wm] == l0 && m->ind_hist[(p - 2U) & wm] == l1 &&
            m->ind_hist[(p - 3U) & wm] == l2 && m->ind_hist[(p - 4U) & wm] == l3)
            cand[3] = (int)m->ind_hist[p & wm];
    }
}

static inline void bundle_slow_seg(
    int16_t * __restrict acc_ptr, const int8_t * __restrict hs_ptr,
    uint8_t * __restrict xb_ptr, int len, int sh
) {
    for (int i = 0; i < len; i++) {
        int16_t a = acc_ptr[i];
        a = (int16_t)(a - (a >> sh) + (int16_t)hs_ptr[i]);
        acc_ptr[i] = a;
        xb_ptr[i] = (uint8_t)(a >= 0);
    }
}

static inline void advance_ctx(CFModel *m, uint16_t tok, const Config *cfg) {
    if (cfg->eos_id >= 0 && (int)tok == cfg->eos_id) {
        m->tok_lag3 = m->tok_lag2 = m->tok_lag1 = m->tok_lag0 = tok;
        memset(m->acc_slow, 0, (size_t)cfg->dim * sizeof(int16_t));
        m->rot_slow = 0;
        reset_hidden_state(m);
        if (m->induct) ind_reset_story(m);
    } else {
        if (m->induct) {
            uint32_t slen = m->story_len, gen = m->story_gen;
            if (slen >= 1U) { m->h1_pos[m->tok_lag0] = slen; m->h1_gen[m->tok_lag0] = gen; }
            if (slen >= 2U) { uint32_t s2 = ind_hash2(m->tok_lag1, m->tok_lag0); m->h2_pos[s2] = slen; m->h2_gen[s2] = gen; }
            if (slen >= 3U) { uint32_t s3 = ind_hash3(m->tok_lag2, m->tok_lag1, m->tok_lag0); m->h3_pos[s3] = slen; m->h3_gen[s3] = gen; }
            if (slen >= 4U) { uint32_t s4 = ind_hash4(m->tok_lag3, m->tok_lag2, m->tok_lag1, m->tok_lag0); m->h4_pos[s4] = slen; m->h4_gen[s4] = gen; }
            m->ind_hist[slen & m->ind_wmask] = tok;
            m->story_len = slen + 1U;
        }
        m->tok_lag3 = m->tok_lag2; m->tok_lag2 = m->tok_lag1;
        m->tok_lag1 = m->tok_lag0; m->tok_lag0 = tok;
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

/* ---------- Fast Inference Evaluation (Zero Near-Miss Overhead!) ---------- */

static inline void eval_hidden_pair_fast(
    const uint16_t * __restrict pre4_b, const ClauseAct * __restrict act_b,
    const uint8_t * __restrict bit_b, const int8_t * __restrict w_b,
    const uint8_t * __restrict ch_a, const uint8_t * __restrict ch_b,
    int c_start, int c_end,
    uint16_t * __restrict fired, int *p_nf, int vote_h[MAX_H], int nf_h[MAX_H]
) {
    int nf = *p_nf;
    for (int c = c_start; c < c_end; c++) {
        const uint16_t *p = pre4_b + ((size_t)c << 2);
        uint32_t e0 = p[0], e1 = p[1], e2 = p[2], e3 = p[3];
        if ((ch_a[e0 >> 1] ^ (e0 & 1U)) | (ch_a[e1 >> 1] ^ (e1 & 1U)) |
            (ch_b[e2 >> 1] ^ (e2 & 1U)) | (ch_b[e3 >> 1] ^ (e3 & 1U))) continue;
        const ClauseAct *ca = &act_b[c];
        int na = (int)ca->n_act_a, nb = (int)ca->n_act_b, ok = 1;
        for (int k = 2; k < na; k++) { uint32_t e = ca->act_a[k]; if (ch_a[e >> 1] ^ (e & 1U)) { ok = 0; break; } }
        if (!ok) continue;
        for (int k = 2; k < nb; k++) { uint32_t e = ca->act_b[k]; if (ch_b[e >> 1] ^ (e & 1U)) { ok = 0; break; } }
        if (ok) {
            fired[nf++] = (uint16_t)c;
            int j = (int)bit_b[c];
            vote_h[j] += (int)w_b[c];
            nf_h[j]++;
        }
    }
    *p_nf = nf;
}

static inline void eval_hidden_triple_fast(
    const uint16_t * __restrict pre4_b, const ClauseAct * __restrict act_b,
    const uint8_t * __restrict bit_b, const int8_t * __restrict w_b,
    const uint8_t * __restrict ch_a, const uint8_t * __restrict ch_b, const uint8_t * __restrict ch_c,
    int c_start, int c_end,
    uint16_t * __restrict fired, int *p_nf, int vote_h[MAX_H], int nf_h[MAX_H]
) {
    int nf = *p_nf;
    for (int c = c_start; c < c_end; c++) {
        const uint16_t *p = pre4_b + ((size_t)c << 2);
        uint32_t e0 = p[0], e1 = p[1], e2 = p[2], e3 = p[3];
        if ((ch_a[e0 >> 1] ^ (e0 & 1U)) | (ch_a[e1 >> 1] ^ (e1 & 1U)) |
            (ch_b[e2 >> 1] ^ (e2 & 1U)) | (ch_c[e3 >> 1] ^ (e3 & 1U))) continue;
        const ClauseAct *ca = &act_b[c];
        int na = (int)ca->n_act_a, nb = (int)ca->n_act_b, nc = (int)ca->n_act_c, ok = 1;
        for (int k = 2; k < na; k++) { uint32_t e = ca->act_a[k]; if (ch_a[e >> 1] ^ (e & 1U)) { ok = 0; break; } }
        if (!ok) continue;
        for (int k = 1; k < nb; k++) { uint32_t e = ca->act_b[k]; if (ch_b[e >> 1] ^ (e & 1U)) { ok = 0; break; } }
        if (!ok) continue;
        for (int k = 1; k < nc; k++) { uint32_t e = ca->act_c[k]; if (ch_c[e >> 1] ^ (e & 1U)) { ok = 0; break; } }
        if (ok) {
            fired[nf++] = (uint16_t)c;
            int j = (int)bit_b[c];
            vote_h[j] += (int)w_b[c];
            nf_h[j]++;
        }
    }
    *p_nf = nf;
}

static inline int eval_hidden_pool_fast(
    const CFModel *m, const HiddenPool *hp, int bucket,
    uint16_t * __restrict fired, int vote_h[MAX_H], int nf_h[MAX_H]
) {
    const uint8_t *ch_a = hp->is_mid ? m->x_h1_cur  : (m->hv_bit0 + (size_t)m->tok_lag0 * ROW_STRIDE);
    const uint8_t *ch_b = hp->is_mid ? m->x_h1_prev : (m->hv_bit1 + (size_t)m->tok_lag1 * ROW_STRIDE);
    const uint8_t *ch_c = hp->is_mid ? m->x_h1_ema  : (m->hv_bit2 + (size_t)m->tok_lag2 * ROW_STRIDE);
    const uint8_t *ch_s = hp->is_mid ? m->x_h1_ema  : m->x_slow;

    size_t base = (size_t)bucket * (size_t)hp->C;
    const uint16_t  *pre4_b = hp->pre4 + base * 4ULL;
    const ClauseAct *act_b  = hp->act + base;
    const uint8_t   *bit_b  = hp->clause_bit + base;
    const int8_t    *w_b    = hp->w_h + base;

    int nf = 0;
    eval_hidden_pair_fast(pre4_b, act_b, bit_b, w_b, ch_a, ch_b, 0, hp->b0_end, fired, &nf, vote_h, nf_h);
    eval_hidden_triple_fast(pre4_b, act_b, bit_b, w_b, ch_a, ch_b, ch_c, hp->b0_end, hp->b1_end, fired, &nf, vote_h, nf_h);
    eval_hidden_pair_fast(pre4_b, act_b, bit_b, w_b, ch_a, ch_s, hp->b1_end, hp->C, fired, &nf, vote_h, nf_h);
    return nf;
}

/*
 * Training-only Middle Layer evaluation that ALSO records exact miss == 1 near-misses
 * on x_h1_cur (slot a1 in all mid-layer banks: BK_PAIR_HHP, BK_TRIPLE_HHPEM, BK_PAIR_HHEMA)!
 */
static inline int eval_mid_pool_cf(
    const CFModel *m, const HiddenPool *hp, int bucket,
    uint16_t * __restrict fired, int vote_h[MAX_H], int nf_h[MAX_H],
    uint16_t * __restrict near_c, uint8_t * __restrict near_j, int *p_nn
) {
    const uint8_t *ch_a = m->x_h1_cur;
    const uint8_t *ch_b = m->x_h1_prev;
    const uint8_t *ch_c = m->x_h1_ema;

    size_t base = (size_t)bucket * (size_t)hp->C;
    const ClauseAct *act_b = hp->act + base;
    const uint8_t   *bit_b = hp->clause_bit + base;
    const int8_t    *w_b   = hp->w_h + base;

    int nf = 0, nn = *p_nn;
    for (int c = 0; c < hp->C; c++) {
        const ClauseAct *ca = &act_b[c];
        int kind = (int)hp->clause_kind[base + (size_t)c];
        int na = (int)ca->n_act_a, nb = (int)ca->n_act_b, nc = (int)ca->n_act_c;
        const uint8_t *bptr = (kind == BK_PAIR_HHEMA) ? ch_c : ch_b;
        int ok = 1;
        for (int k = 0; k < nb; k++) { uint32_t e = ca->act_b[k]; if (bptr[e >> 1] ^ (e & 1U)) { ok = 0; break; } }
        if (!ok) continue;
        if (kind == BK_TRIPLE_HHPEM) {
            for (int k = 0; k < nc; k++) { uint32_t e = ca->act_c[k]; if (ch_c[e >> 1] ^ (e & 1U)) { ok = 0; break; } }
            if (!ok) continue;
        }
        int mh = 0, sj = 0;
        for (int k = 0; k < na; k++) {
            uint32_t e = ca->act_a[k];
            if (ch_a[e >> 1] ^ (e & 1U)) {
                mh++;
                if (mh == 1) sj = (int)(e >> 1);
                else break;
            }
        }
        if (mh == 0) {
            fired[nf++] = (uint16_t)c;
            int j = (int)bit_b[c];
            vote_h[j] += (int)w_b[c];
            nf_h[j]++;
        } else if (mh == 1) {
            near_c[nn] = (uint16_t)c;
            near_j[nn] = (uint8_t)sj;
            nn++;
        }
    }
    *p_nn = nn;
    return nf;
}

static inline void select_bank_ptrs(
    int kind,
    const uint8_t *ch_a, const uint8_t *ch_b, const uint8_t *ch_c,
    const uint8_t *ch_h, const uint8_t *ch_hp, const uint8_t *ch_hema,
    const uint8_t **out_a1, const uint8_t **out_a2, const uint8_t **out_a3, int *out_tri
) {
    *out_a1 = ch_a; *out_a2 = ch_b; *out_a3 = ch_c; *out_tri = 0;
    if (kind == BK_PAIR_AB)          { *out_a1 = ch_a; *out_a2 = ch_b; }
    else if (kind == BK_TRIPLE_ABC)  { *out_a1 = ch_a; *out_a2 = ch_b; *out_a3 = ch_c; *out_tri = 1; }
    else if (kind == BK_PAIR_AH)     { *out_a1 = ch_a; *out_a2 = ch_h; }
    else if (kind == BK_TRIPLE_AHP)  { *out_a1 = ch_a; *out_a2 = ch_h; *out_a3 = ch_hp; *out_tri = 1; }
    else if (kind == BK_PAIR_HHEMA)  { *out_a1 = ch_h; *out_a2 = ch_hema; }
    else if (kind == BK_TRIPLE_AHEMA){ *out_a1 = ch_a; *out_a2 = ch_h; *out_a3 = ch_hema; *out_tri = 1; }
    else if (kind == BK_TRIPLE_ABH)  { *out_a1 = ch_a; *out_a2 = ch_b; *out_a3 = ch_h; *out_tri = 1; }
}

/* Fast inference-time Output Layer bank evaluation (exact tol=0 pre4) */
static inline void eval_l2_bank_fast(
    const PoolTable *pt, int bucket, int c_start, int c_end, int kind,
    const uint8_t *ch_a, const uint8_t *ch_b, const uint8_t *ch_c,
    const uint8_t *ch_h, const uint8_t *ch_hp, const uint8_t *ch_hema,
    uint16_t * __restrict fired, int *p_nf, int *p_nff
) {
    size_t base = (size_t)bucket * (size_t)pt->C;
    const uint16_t  * __restrict pre4_b = pt->pre4 + base * 4ULL;
    const ClauseAct * __restrict act_b  = pt->act + base;
    int nf = *p_nf, nff = *p_nff, c_fine = pt->C_fine;

    const uint8_t *a1, *a2, *a3;
    int is_tri;
    select_bank_ptrs(kind, ch_a, ch_b, ch_c, ch_h, ch_hp, ch_hema, &a1, &a2, &a3, &is_tri);

    if (is_tri) {
        for (int c = c_start; c < c_end; c++) {
            const uint16_t *p = pre4_b + ((size_t)c << 2);
            uint32_t e0 = p[0], e1 = p[1], e2 = p[2], e3 = p[3];
            if ((a1[e0 >> 1] ^ (e0 & 1U)) | (a1[e1 >> 1] ^ (e1 & 1U)) |
                (a2[e2 >> 1] ^ (e2 & 1U)) | (a3[e3 >> 1] ^ (e3 & 1U))) continue;
            const ClauseAct *ca = &act_b[c];
            int na = (int)ca->n_act_a, nb = (int)ca->n_act_b, nc = (int)ca->n_act_c, ok = 1;
            for (int k = 2; k < na; k++) { uint32_t e = ca->act_a[k]; if (a1[e >> 1] ^ (e & 1U)) { ok = 0; break; } }
            if (!ok) continue;
            for (int k = 1; k < nb; k++) { uint32_t e = ca->act_b[k]; if (a2[e >> 1] ^ (e & 1U)) { ok = 0; break; } }
            if (!ok) continue;
            for (int k = 1; k < nc; k++) { uint32_t e = ca->act_c[k]; if (a3[e >> 1] ^ (e & 1U)) { ok = 0; break; } }
            if (ok) { fired[nf++] = (uint16_t)c; if (c < c_fine) nff++; }
        }
    } else {
        for (int c = c_start; c < c_end; c++) {
            const uint16_t *p = pre4_b + ((size_t)c << 2);
            uint32_t e0 = p[0], e1 = p[1], e2 = p[2], e3 = p[3];
            if ((a1[e0 >> 1] ^ (e0 & 1U)) | (a1[e1 >> 1] ^ (e1 & 1U)) |
                (a2[e2 >> 1] ^ (e2 & 1U)) | (a2[e3 >> 1] ^ (e3 & 1U))) continue;
            const ClauseAct *ca = &act_b[c];
            int na = (int)ca->n_act_a, nb = (int)ca->n_act_b, ok = 1;
            for (int k = 2; k < na; k++) { uint32_t e = ca->act_a[k]; if (a1[e >> 1] ^ (e & 1U)) { ok = 0; break; } }
            if (!ok) continue;
            for (int k = 2; k < nb; k++) { uint32_t e = ca->act_b[k]; if (a2[e >> 1] ^ (e & 1U)) { ok = 0; break; } }
            if (ok) { fired[nf++] = (uint16_t)c; if (c < c_fine) nff++; }
        }
    }
    *p_nf = nf; *p_nff = nff;
}

/*
 * Training-time Output Layer bank evaluation WITH exact miss == 0 / miss == 1
 * tracking on the active top hidden vector h_cur!
 * Non-h_cur literals are checked first with immediate early-exit (~90%+ rejection),
 * then h_cur literals track mh == 0 (fired) vs mh == 1 (sole_j near-miss).
 */
static inline void eval_l2_bank_cf(
    const PoolTable *pt, int bucket, int c_start, int c_end, int kind,
    const uint8_t *ch_a, const uint8_t *ch_b, const uint8_t *ch_c,
    const uint8_t *ch_h, const uint8_t *ch_hp, const uint8_t *ch_hema,
    int track_near,
    uint16_t * __restrict fired, int *p_nf, int *p_nff,
    uint16_t * __restrict near_c, uint8_t * __restrict near_j, int *p_nn
) {
    int hslot = kind_hcur_slot(kind);
    if (!track_near || hslot == 0) {
        eval_l2_bank_fast(pt, bucket, c_start, c_end, kind,
                          ch_a, ch_b, ch_c, ch_h, ch_hp, ch_hema, fired, p_nf, p_nff);
        return;
    }

    size_t base = (size_t)bucket * (size_t)pt->C;
    const uint16_t  * __restrict pre4_b = pt->pre4 + base * 4ULL;
    const ClauseAct * __restrict act_b  = pt->act + base;
    int nf = *p_nf, nff = *p_nff, nn = *p_nn, c_fine = pt->C_fine;

    const uint8_t *a1, *a2, *a3;
    int is_tri;
    select_bank_ptrs(kind, ch_a, ch_b, ch_c, ch_h, ch_hp, ch_hema, &a1, &a2, &a3, &is_tri);

    for (int c = c_start; c < c_end; c++) {
        /* 0. Ultra-fast L1-resident pre4 rejection on strictly NON-h_cur literals (bit-exact!) */
        const uint16_t *p = pre4_b + ((size_t)c << 2);
        if (hslot == 3) {
            /* Triple ABH: p[0], p[1] in a1 (Lag-0), p[2] in a2 (Lag-1) — all non-h_cur! */
            uint32_t e0 = p[0], e1 = p[1], e2 = p[2];
            if ((a1[e0 >> 1] ^ (e0 & 1U)) | (a1[e1 >> 1] ^ (e1 & 1U)) | (a2[e2 >> 1] ^ (e2 & 1U))) continue;
        } else if (hslot == 2) {
            if (is_tri) {
                /* Triple AHP/AHEMA: p[0], p[1] in a1 (Lag-0), p[3] in a3 (h_prev/h_ema) — all non-h_cur! */
                uint32_t e0 = p[0], e1 = p[1], e3 = p[3];
                if ((a1[e0 >> 1] ^ (e0 & 1U)) | (a1[e1 >> 1] ^ (e1 & 1U)) | (a3[e3 >> 1] ^ (e3 & 1U))) continue;
            } else {
                /* Pair AH: p[0], p[1] in a1 (Lag-0) — both non-h_cur! */
                uint32_t e0 = p[0], e1 = p[1];
                if ((a1[e0 >> 1] ^ (e0 & 1U)) | (a1[e1 >> 1] ^ (e1 & 1U))) continue;
            }
        } else if (hslot == 1 && !is_tri) {
            /* Pair HHEMA: p[2], p[3] in a2 (h_ema) — both non-h_cur! */
            uint32_t e2 = p[2], e3 = p[3];
            if ((a2[e2 >> 1] ^ (e2 & 1U)) | (a2[e3 >> 1] ^ (e3 & 1U))) continue;
        }

        const ClauseAct *ca = &act_b[c];
        int na = (int)ca->n_act_a, nb = (int)ca->n_act_b, nc = (int)ca->n_act_c;

        /* 1. Check remaining NON-h_cur literals */
        int ok = 1;
        if (hslot != 1) {
            for (int k = 2; k < na; k++) { uint32_t e = ca->act_a[k]; if (a1[e >> 1] ^ (e & 1U)) { ok = 0; break; } }
            if (!ok) continue;
        }
        if (hslot != 2) {
            int k0 = (hslot == 3) ? 1 : ((hslot == 1 && !is_tri) ? 2 : 0);
            for (int k = k0; k < nb; k++) { uint32_t e = ca->act_b[k]; if (a2[e >> 1] ^ (e & 1U)) { ok = 0; break; } }
            if (!ok) continue;
        }
        if (is_tri && hslot != 3) {
            int k0 = (hslot == 2) ? 1 : 0;
            for (int k = k0; k < nc; k++) { uint32_t e = ca->act_c[k]; if (a3[e >> 1] ^ (e & 1U)) { ok = 0; break; } }
            if (!ok) continue;
        }

        /* 2. Scan the h_cur slot to distinguish miss == 0 vs exact miss == 1 (sole_j) */
        const uint16_t *h_arr = (hslot == 1) ? ca->act_a : ((hslot == 2) ? ca->act_b : ca->act_c);
        int hn = (hslot == 1) ? na : ((hslot == 2) ? nb : nc);
        int mh = 0, sj = 0;
        for (int k = 0; k < hn; k++) {
            uint32_t e = h_arr[k];
            if (ch_h[e >> 1] ^ (e & 1U)) {
                mh++;
                if (mh == 1) sj = (int)(e >> 1);
                else break;
            }
        }
        if (mh == 0) {
            fired[nf++] = (uint16_t)c;
            if (c < c_fine) nff++;
        } else if (mh == 1) {
            near_c[nn] = (uint16_t)c;
            near_j[nn] = (uint8_t)sj;
            nn++;
        }
    }

    *p_nf = nf; *p_nff = nff; *p_nn = nn;
}

static inline int eval_l2_pool(
    const CFModel *m, const PoolTable *pt, int bucket, int track_near,
    uint16_t * __restrict fired, int *out_nf_fine, int out_bank_nf[3],
    uint16_t * __restrict near_c, uint8_t * __restrict near_j, int *out_nn
) {
    const uint8_t *ch_a    = m->hv_bit0 + (size_t)m->tok_lag0 * ROW_STRIDE;
    const uint8_t *ch_b    = m->hv_bit1 + (size_t)m->tok_lag1 * ROW_STRIDE;
    const uint8_t *ch_c    = m->hv_bit2 + (size_t)m->tok_lag2 * ROW_STRIDE;
    const uint8_t *ch_h    = (m->depth == 3) ? m->x_h2_cur  : m->x_h1_cur;
    const uint8_t *ch_hp   = (m->depth == 3) ? m->x_h2_prev : m->x_h1_prev;
    const uint8_t *ch_hema = (m->depth == 3) ? m->x_h2_ema  : m->x_h1_ema;

    int nf = 0, nff = 0, nn = 0;
    int s0 = 0, s1 = pt->b0, s2 = pt->b0 + pt->b1, s3 = pt->C;

    int b0_pre = nf;
    if (s1 > s0) eval_l2_bank_cf(pt, bucket, s0, s1, pt->bank_kind[0], ch_a, ch_b, ch_c, ch_h, ch_hp, ch_hema, track_near, fired, &nf, &nff, near_c, near_j, &nn);
    int b1_pre = nf;
    if (s2 > s1) eval_l2_bank_cf(pt, bucket, s1, s2, pt->bank_kind[1], ch_a, ch_b, ch_c, ch_h, ch_hp, ch_hema, track_near, fired, &nf, &nff, near_c, near_j, &nn);
    int b2_pre = nf;
    if (s3 > s2) eval_l2_bank_cf(pt, bucket, s2, s3, pt->bank_kind[2], ch_a, ch_b, ch_c, ch_h, ch_hp, ch_hema, track_near, fired, &nf, &nff, near_c, near_j, &nn);

    if (out_bank_nf) {
        out_bank_nf[0] = b1_pre - b0_pre;
        out_bank_nf[1] = b2_pre - b1_pre;
        out_bank_nf[2] = nf - b2_pre;
    }
    *out_nf_fine = nff;
    if (out_nn) *out_nn = nn;
    return nf;
}

/* ---------- Exact 1-Bit Counterfactual Back-Projection (Output Tree -> Hidden Bits) ---------- */

static inline void backproject_pool_cf(
    const PoolTable *pt,
    int bucket,
    const SemFreqTree *tr,
    const uint16_t pnodes[TREE_DEPTH],
    const int e_q12[TREE_DEPTH],
    const uint16_t *fired,
    int nf,
    const uint16_t *near_c,
    const uint8_t *near_j,
    int nn,
    int use_near,
    int32_t sens_out[MAX_H],
    uint64_t *m0_hits,
    uint64_t *m1_hits
) {
    size_t bbase = (size_t)bucket * (size_t)pt->C;
    const ClauseAct *act_b = pt->act + bbase;
    int c_fine = pt->C_fine;
    int top_i8 = pt->top_i8;
    int C = pt->C;

    /* Precompute the 9 visited tree-node weight row pointers ONCE per token */
    const int8_t  *row_i8[TREE_DEPTH];
    const uint8_t *row_i4[TREE_DEPTH];
    int32_t e_sh[TREE_DEPTH];
    uint8_t is_fine_d[TREE_DEPTH];
    uint8_t is_i8_d[TREE_DEPTH];

    size_t b_top = (size_t)bucket * NUM_TOP;
    size_t b_mid = (size_t)bucket * NUM_MID;
    size_t b_crs = (size_t)bucket * NUM_COARSE;
    size_t b_fin = (size_t)bucket * NUM_FINE;

    for (int d = 0; d < TREE_DEPTH; d++) {
        int node = (int)pnodes[d];
        int band = (int)tr->node_band[node];
        e_sh[d] = (int32_t)(e_q12[d] >> 5);
        is_fine_d[d] = (uint8_t)(band == 2);
        is_i8_d[d]   = (uint8_t)(band == 0 && top_i8);
        row_i8[d] = NULL;
        row_i4[d] = NULL;
        if (band == 2) {
            row_i4[d] = pt->w_fine + (b_fin + (size_t)tr->node_band_slot[node]) * (size_t)(c_fine >> 1);
        } else if (top_i8) {
            if (band == 0) row_i8[d] = pt->w_top + (b_top + (size_t)tr->node_band_slot[node]) * (size_t)C;
            else           row_i4[d] = pt->w_mid + (b_mid + (size_t)tr->node_band_slot[node]) * (size_t)(C >> 1);
        } else {
            row_i4[d] = pt->w_coarse + (b_crs + (size_t)tr->node_slot[node]) * (size_t)(C >> 1);
        }
    }

    /* 1. miss == 0 (fired clauses reading h_cur) */
    for (int i = 0; i < nf; i++) {
        int c = (int)fired[i];
        int kind = pt->bank_kind[pt->clause_bank[bbase + (size_t)c]];
        int hslot = kind_hcur_slot(kind);
        if (hslot == 0) continue;
        const ClauseAct *ca = &act_b[c];
        const uint16_t *h_arr = (hslot == 1) ? ca->act_a : ((hslot == 2) ? ca->act_b : ca->act_c);
        int hn = (hslot == 1) ? (int)ca->n_act_a : ((hslot == 2) ? (int)ca->n_act_b : (int)ca->n_act_c);
        if (hn == 0) continue;
        int32_t g = 0;
        int c_byte = c >> 1, c_sh = (c & 1) << 2;
        for (int d = 0; d < TREE_DEPTH; d++) {
            if (is_fine_d[d] && c >= c_fine) continue;
            int w = is_i8_d[d] ? (int)row_i8[d][c] : ((int)((row_i4[d][c_byte] >> c_sh) & 0x0FU) - 8);
            g += e_sh[d] * w;
        }
        if (g == 0) continue;
        for (int k = 0; k < hn; k++) sens_out[(int)(h_arr[k] >> 1)] -= g;
        (*m0_hits)++;
    }

    /* 2. miss == 1 (near-miss clauses blocked solely by h_cur[sole_j]) */
    if (use_near) {
        for (int i = 0; i < nn; i++) {
            int c = (int)near_c[i];
            int32_t g = 0;
            int c_byte = c >> 1, c_sh = (c & 1) << 2;
            for (int d = 0; d < TREE_DEPTH; d++) {
                if (is_fine_d[d] && c >= c_fine) continue;
                int w = is_i8_d[d] ? (int)row_i8[d][c] : ((int)((row_i4[d][c_byte] >> c_sh) & 0x0FU) - 8);
                g += e_sh[d] * w;
            }
            if (g == 0) continue;
            sens_out[(int)near_j[i]] += g;
            (*m1_hits)++;
        }
    }
}

/* Exact recursive miss 0/1 back-projection through Middle Layer 2 -> Layer 1 (for depth == 3) */
static inline void backproject_mid_cf(
    const HiddenPool *hp,
    int bucket,
    const int32_t e_h2[MAX_H],
    const uint16_t *fired,
    int nf,
    const uint16_t *near_c,
    const uint8_t *near_j,
    int nn,
    int use_near,
    int32_t sens_h1[MAX_H]
) {
    size_t bbase = (size_t)bucket * (size_t)hp->C;
    const ClauseAct *act_b = hp->act + bbase;
    const uint8_t   *bit_b = hp->clause_bit + bbase;
    const int8_t    *w_b   = hp->w_h + bbase;

    for (int i = 0; i < nf; i++) {
        int c = (int)fired[i];
        int o = (int)bit_b[c];
        int32_t eo = e_h2[o];
        if (eo == 0) continue;
        int32_t g = eo * (int32_t)w_b[c];
        if (g == 0) continue;
        const ClauseAct *ca = &act_b[c];
        int na = (int)ca->n_act_a;
        for (int k = 0; k < na; k++) {
            sens_h1[(int)(ca->act_a[k] >> 1)] -= g;
        }
    }
    if (use_near) {
        for (int i = 0; i < nn; i++) {
            int c = (int)near_c[i];
            int o = (int)bit_b[c];
            int32_t eo = e_h2[o];
            if (eo == 0) continue;
            int32_t g = eo * (int32_t)w_b[c];
            if (g == 0) continue;
            sens_h1[(int)near_j[i]] += g;
        }
    }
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

static inline uint32_t gather_hidden_bits(const CFModel *m, const HiddenPool *hp, size_t gid) {
    const uint8_t *ch_a = hp->is_mid ? m->x_h1_cur  : (m->hv_bit0 + (size_t)m->tok_lag0 * ROW_STRIDE);
    const uint8_t *ch_b = hp->is_mid ? m->x_h1_prev : (m->hv_bit1 + (size_t)m->tok_lag1 * ROW_STRIDE);
    const uint8_t *ch_c = hp->is_mid ? m->x_h1_ema  : (m->hv_bit2 + (size_t)m->tok_lag2 * ROW_STRIDE);
    const uint8_t *ch_s = hp->is_mid ? m->x_h1_ema  : m->x_slow;
    const uint16_t *idx = hp->clause_idx + gid * CLAUSE_L;
    int kind = (int)hp->clause_kind[gid];
    uint32_t bits = 0U;
    if (kind == BK_TRIPLE_ABC || kind == BK_TRIPLE_HHPEM) {
        for (int l = 0;  l < 6;  l++) bits |= ((uint32_t)ch_a[idx[l]]) << l;
        for (int l = 6;  l < 11; l++) bits |= ((uint32_t)ch_b[idx[l]]) << l;
        for (int l = 11; l < 16; l++) bits |= ((uint32_t)ch_c[idx[l]]) << l;
        return bits;
    }
    const uint8_t *ch2 = (kind == BK_PAIR_AB || kind == BK_PAIR_HHP) ? ch_b : ch_s;
    for (int l = 0; l < 8;  l++) bits |= ((uint32_t)ch_a[idx[l]]) << l;
    for (int l = 8; l < 16; l++) bits |= ((uint32_t)ch2[idx[l]]) << l;
    return bits;
}

static inline uint32_t gather_l2_bits(const CFModel *m, const PoolTable *pt, size_t gid) {
    const uint8_t *ch_a    = m->hv_bit0 + (size_t)m->tok_lag0 * ROW_STRIDE;
    const uint8_t *ch_b    = m->hv_bit1 + (size_t)m->tok_lag1 * ROW_STRIDE;
    const uint8_t *ch_c    = m->hv_bit2 + (size_t)m->tok_lag2 * ROW_STRIDE;
    const uint8_t *ch_h    = (m->depth == 3) ? m->x_h2_cur  : m->x_h1_cur;
    const uint8_t *ch_hp   = (m->depth == 3) ? m->x_h2_prev : m->x_h1_prev;
    const uint8_t *ch_hema = (m->depth == 3) ? m->x_h2_ema  : m->x_h1_ema;
    const uint16_t *idx = pt->clause_idx + gid * CLAUSE_L;
    int kind = pt->bank_kind[pt->clause_bank[gid]];
    const uint8_t *a1, *a2, *a3;
    int is_tri;
    select_bank_ptrs(kind, ch_a, ch_b, ch_c, ch_h, ch_hp, ch_hema, &a1, &a2, &a3, &is_tri);

    uint32_t bits = 0U;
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

static inline int clause_is_consolidated(const int8_t *tp, const int8_t *tn, uint64_t *rng) {
    int sum = 0;
    for (int l = 0; l < CLAUSE_L; l++) {
        int a = tp[l] < 0 ? -(int)tp[l] : (int)tp[l];
        int b = tn[l] < 0 ? -(int)tn[l] : (int)tn[l];
        sum += a + b;
    }
    return (sum >= (96 * 32)) && ((xorshift64star(rng) & 15ULL) != 0ULL);
}

static inline uint16_t apply_ta_delta16(int8_t * __restrict ta, uint32_t inc_m, uint32_t dec_m) {
    uint8_t ib[16] __attribute__((aligned(16)));
    uint8_t db[16] __attribute__((aligned(16)));
    unpack16_to_bytes(inc_m, ib);
    unpack16_to_bytes(dec_m, db);
    for (int l = 0; l < 16; l++) {
        int v = (int)ta[l] + (int)ib[l] - (int)db[l];
        if (v >  127) v =  127;
        if (v < -127) v = -127;
        ta[l] = (int8_t)v;
    }
    uint32_t m = 0U;
    for (int l = 0; l < 16; l++) m |= ((uint32_t)(ta[l] >= 0)) << l;
    return (uint16_t)m;
}

static inline void ta_type1_generic(
    int8_t *tp, int8_t *tn, uint16_t *p_ip, uint16_t *p_in,
    uint32_t xbits, uint32_t cm,
    int k_mem_hi, int k_fgt_hi, int k_mem_lo, int k_fgt_lo,
    uint64_t *rng, int *changed_out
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
        *p_ip = new_ip; *p_in = new_in; *changed_out = 1;
    } else *changed_out = 0;
}

static inline void ta_type2_generic(
    int8_t *tp, int8_t *tn, uint16_t *p_ip, uint16_t *p_in,
    uint32_t xbits, uint32_t cm, int k_t2_hi, int k_t2_lo,
    uint64_t *rng, int *changed_out
) {
    uint32_t sm = (~cm) & 0xFFFFU;
    uint32_t m_t2 = cm ? (cm & rand_mask16_pow2(rng, k_t2_hi)) : 0U;
    if (sm) m_t2 |= sm & rand_mask16_pow2(rng, k_t2_lo);
    uint32_t old_ip = (uint32_t)(*p_ip), old_in = (uint32_t)(*p_in);
    uint32_t both_exc = (~old_ip) & (~old_in) & m_t2;
    uint32_t pos_inc = ((~xbits) & 0xFFFFU) & both_exc;
    uint32_t neg_inc = xbits & both_exc;
    uint16_t new_ip = pos_inc ? apply_ta_delta16(tp, pos_inc, 0U) : (uint16_t)old_ip;
    uint16_t new_in = neg_inc ? apply_ta_delta16(tn, neg_inc, 0U) : (uint16_t)old_in;
    if (new_ip != (uint16_t)old_ip || new_in != (uint16_t)old_in) {
        *p_ip = new_ip; *p_in = new_in; *changed_out = 1;
    } else *changed_out = 0;
}

static inline void ta_weaken_knf(
    int8_t *tp, int8_t *tn, uint16_t *p_ip, uint16_t *p_in,
    int knf, uint64_t *rng, int *changed_out
) {
    uint32_t m_p = rand_mask16_pow2(rng, knf);
    uint32_t m_n = rand_mask16_pow2(rng, knf);
    uint16_t old_ip = *p_ip, old_in = *p_in;
    uint16_t new_ip = m_p ? apply_ta_delta16(tp, 0U, m_p) : old_ip;
    uint16_t new_in = m_n ? apply_ta_delta16(tn, 0U, m_n) : old_in;
    if (new_ip != old_ip || new_in != old_in) {
        *p_ip = new_ip; *p_in = new_in; *changed_out = 1;
    } else *changed_out = 0;
}

/* ---------- Output Layer Vote Sum & Local Update ---------- */

static inline int sum_pool_vote_node(
    const PoolTable *pt, int bucket, int band, int slot_coarse, int slot_band,
    const uint16_t * __restrict fired, int nf_use
) {
    if (nf_use <= 0) return 0;
    int vote = 0;
    if (band == 2) {
        const uint8_t *wrow = pt->w_fine + ((size_t)bucket * NUM_FINE + (size_t)slot_band) * (size_t)(pt->C_fine >> 1);
        for (int i = 0; i < nf_use; i++) { int c = (int)fired[i]; vote += (int)((wrow[c >> 1] >> ((c & 1) << 2)) & 0x0FU); }
        return vote - (nf_use << 3);
    }
    if (pt->top_i8) {
        if (band == 0) {
            const int8_t *wrow = pt->w_top + ((size_t)bucket * NUM_TOP + (size_t)slot_band) * (size_t)pt->C;
            for (int i = 0; i < nf_use; i++) vote += (int)wrow[fired[i]];
            return vote;
        }
        const uint8_t *wrow = pt->w_mid + ((size_t)bucket * NUM_MID + (size_t)slot_band) * (size_t)(pt->C >> 1);
        for (int i = 0; i < nf_use; i++) { int c = (int)fired[i]; vote += (int)((wrow[c >> 1] >> ((c & 1) << 2)) & 0x0FU); }
        return vote - (nf_use << 3);
    }
    const uint8_t *wrow = pt->w_coarse + ((size_t)bucket * NUM_COARSE + (size_t)slot_coarse) * (size_t)(pt->C >> 1);
    for (int i = 0; i < nf_use; i++) { int c = (int)fired[i]; vote += (int)((wrow[c >> 1] >> ((c & 1) << 2)) & 0x0FU); }
    return vote - (nf_use << 3);
}

static inline void update_l2_pool_at_node(
    const CFModel *m, PoolTable *pt, int bucket, int band, int slot_c, int slot_b,
    int dir, int p_upd, int top_wmax, int consolidate,
    uint64_t gmask, uint64_t tmask, int ush, uint64_t umod,
    const uint16_t *fired, int nf_use, const int nfb[3],
    const uint8_t *is_fired, uint32_t *cbits_cache, uint8_t *cvalid_cache, uint64_t *rng
) {
    if (p_upd <= 0) return;
    size_t bbase = (size_t)bucket * (size_t)pt->C;
    int is_coarse = (band != 2);
    int pool_n = is_coarse ? pt->C : pt->C_fine;
    uint32_t pool_mask = (uint32_t)(pool_n - 1);

    int use_i8 = (band == 0 && pt->top_i8);
    int8_t  *wrow_i8 = NULL;
    uint8_t *wrow_i4 = NULL;
    if (use_i8)         wrow_i8 = pt->w_top + ((size_t)bucket * NUM_TOP + (size_t)slot_b) * (size_t)pt->C;
    else if (band == 2) wrow_i4 = pt->w_fine + ((size_t)bucket * NUM_FINE + (size_t)slot_b) * (size_t)(pt->C_fine >> 1);
    else if (pt->top_i8)wrow_i4 = pt->w_mid + ((size_t)bucket * NUM_MID + (size_t)slot_b) * (size_t)(pt->C >> 1);
    else                wrow_i4 = pt->w_coarse + ((size_t)bucket * NUM_COARSE + (size_t)slot_c) * (size_t)(pt->C >> 1);

    for (int i = 0; i < nf_use; i++) {
        uint64_t rg = xorshift64star(rng);
        if ((rg & gmask) >= (uint64_t)p_upd) continue;
        int c = (int)fired[i];
        size_t gid = bbase + (size_t)c;
        if (consolidate && clause_is_consolidated(pt->ta_pos + gid * CLAUSE_L, pt->ta_neg + gid * CLAUSE_L, rng)) continue;
        int old_w = use_i8 ? step_w_i8_row(wrow_i8, c, dir, top_wmax) : step_w_i4_row(wrow_i4, c, dir);
        if (old_w == 0) continue;
        if (tmask == 0ULL || (((rg >> 24) & tmask) == 0ULL)) {
            if ((old_w > 0 && dir > 0) || (old_w < 0 && dir < 0)) {
                int bk = (int)pt->clause_bank[gid];
                int cap = pt->ta_cap[bk], nfi = nfb[bk];
                if (cap <= 0 || nfi <= cap || ((int)((rg >> 32) % (uint64_t)nfi) < cap)) {
                    if (!cvalid_cache[c]) { cbits_cache[c] = gather_l2_bits(m, pt, gid); cvalid_cache[c] = 1U; }
                    int changed = 0;
                    ta_type1_generic(pt->ta_pos + gid * CLAUSE_L, pt->ta_neg + gid * CLAUSE_L,
                                     &pt->inc_pos[gid], &pt->inc_neg[gid],
                                     cbits_cache[c], (uint32_t)pt->crisp_mask[gid],
                                     pt->k_mem_hi, pt->k_fgt_hi, pt->k_mem_lo, pt->k_fgt_lo, rng, &changed);
                    if (changed) rebuild_act_pool(pt, gid);
                }
            } else {
                if (!cvalid_cache[c]) { cbits_cache[c] = gather_l2_bits(m, pt, gid); cvalid_cache[c] = 1U; }
                int changed = 0;
                ta_type2_generic(pt->ta_pos + gid * CLAUSE_L, pt->ta_neg + gid * CLAUSE_L,
                                 &pt->inc_pos[gid], &pt->inc_neg[gid],
                                 cbits_cache[c], (uint32_t)pt->crisp_mask[gid],
                                 pt->k_t2_hi, pt->k_t2_lo, rng, &changed);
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
            if (consolidate && clause_is_consolidated(pt->ta_pos + gid * CLAUSE_L, pt->ta_neg + gid * CLAUSE_L, rng)) continue;
            int knf = pt->k_nf[pt->clause_bank[gid]];
            int changed = 0;
            ta_weaken_knf(pt->ta_pos + gid * CLAUSE_L, pt->ta_neg + gid * CLAUSE_L,
                          &pt->inc_pos[gid], &pt->inc_neg[gid], knf, rng, &changed);
            if (changed) rebuild_act_pool(pt, gid);
        }
    }
}

static inline void update_hidden_pool(
    const CFModel *m, HiddenPool *hp, int bucket,
    const int y_h[MAX_H], const int p_h[MAX_H], const int nf_h_tot[MAX_H],
    const uint16_t *fired, int nf_pool, const uint8_t *is_fired,
    uint64_t gmask_h, uint64_t tmask_h,
    int h_wmax, int h_k_nf, int h_ta_cap, int h_ta_shift, int consolidate,
    int k_mem_hi, int k_fgt_hi, int k_t2_hi, int k_mem_lo, int k_fgt_lo, int k_t2_lo,
    uint64_t *rng
) {
    size_t bbase = (size_t)bucket * (size_t)hp->C;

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
        if (consolidate && clause_is_consolidated(hp->ta_pos + gid * CLAUSE_L, hp->ta_neg + gid * CLAUSE_L, rng)) continue;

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
                                     k_mem_hi, k_fgt_hi, k_mem_lo, k_fgt_lo, rng, &changed);
                }
            } else {
                uint32_t xbits = gather_hidden_bits(m, hp, gid);
                ta_type2_generic(hp->ta_pos + gid * CLAUSE_L, hp->ta_neg + gid * CLAUSE_L,
                                 &hp->inc_pos[gid], &hp->inc_neg[gid],
                                 xbits, (uint32_t)hp->crisp_mask[gid],
                                 k_t2_hi, k_t2_lo, rng, &changed);
            }
            if (changed) rebuild_act_hidden(hp, gid);
        }
    }

    int H = hp->H, cph = hp->c_per_h;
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
                if (consolidate && clause_is_consolidated(hp->ta_pos + gid * CLAUSE_L, hp->ta_neg + gid * CLAUSE_L, rng)) continue;
                int changed = 0;
                ta_weaken_knf(hp->ta_pos + gid * CLAUSE_L, hp->ta_neg + gid * CLAUSE_L,
                              &hp->inc_pos[gid], &hp->inc_neg[gid], h_k_nf, rng, &changed);
                if (changed) rebuild_act_hidden(hp, gid);
            }
        }
    }
}

/* Convert counterfactual sensitivity sens[0..H-1] into Top-K sparse Tsetlin bit targets (y_h, p_h) */
static inline void sens_to_targets(
    int H,
    const uint8_t *h_cur,
    const int vv_h[MAX_H],
    const int16_t h_bal[MAX_H],
    const int32_t sens[MAX_H],
    const Config *cfg,
    int y_h[MAX_H],
    int p_h[MAX_H],
    uint64_t *flips_out,
    uint64_t *holds_out
) {
    memset(y_h, 0, (size_t)H * sizeof(int));
    memset(p_h, 0, (size_t)H * sizeof(int));

    int32_t adj[MAX_H];
    int err_sh = cfg->cf_err_sh;
    int homeo_sh = cfg->homeo_sh;
    for (int j = 0; j < H; j++) {
        int32_t s = sens[j];
        if (cfg->homeo) {
            /* Balance nudge: if bit is overly 1 (bal>0) and currently 1, prefer flip (+); if overly 0 and 0, prefer flip (+) */
            int32_t b = ((int32_t)h_bal[j]) << homeo_sh;
            s += h_cur[j] ? b : -b;
        }
        adj[j] = s;
    }

    int K = cfg->cf_topk;
    int Kh = (cfg->cf_topk_hold >= 0) ? cfg->cf_topk_hold : ((K > 0) ? (K >> 1) : 0);

    if (K <= 0) {
        /* Dense CF mode: every bit with nonzero adjusted sensitivity updates proportionally */
        for (int j = 0; j < H; j++) {
            int32_t s = adj[j];
            if (s == 0) continue;
            int flip = (s > 0);
            int yj = flip ? (1 - (int)h_cur[j]) : (int)h_cur[j];
            int32_t ap = flip ? s : -s;
            int mag = (int)(ap >> err_sh);
            if (mag < 1) mag = 1;
            if (mag > 64) mag = 64;
            int p_margin = yj ? (THRESH_T - vv_h[j]) : (THRESH_T + vv_h[j]);
            if (p_margin < 0) p_margin = 0;
            y_h[j] = yj;
            p_h[j] = (p_margin * mag) >> 1;
            if (flip) (*flips_out)++; else (*holds_out)++;
        }
        return;
    }

    uint8_t picked[MAX_H];
    memset(picked, 0, (size_t)H);
    if (K > H) K = H;

    /* 1. Top-K highest-leverage FLIP targets (adj[j] > 0) */
    for (int t = 0; t < K; t++) {
        int best_j = -1;
        int32_t best_s = 0;
        for (int j = 0; j < H; j++) {
            if (picked[j]) continue;
            if (adj[j] > best_s) { best_s = adj[j]; best_j = j; }
        }
        if (best_j < 0) break;
        picked[best_j] = 1U;
        int yj = 1 - (int)h_cur[best_j];
        int mag = (int)(best_s >> err_sh);
        if (mag < 2) mag = 2;
        if (mag > 64) mag = 64;
        int p_margin = yj ? (THRESH_T - vv_h[best_j]) : (THRESH_T + vv_h[best_j]);
        if (p_margin < 0) p_margin = 0;
        y_h[best_j] = yj;
        p_h[best_j] = (p_margin * mag) >> 1;
        (*flips_out)++;
    }

    /* 2. Top-Kh highest-leverage HOLD targets (adj[j] < 0) */
    for (int t = 0; t < Kh; t++) {
        int best_j = -1;
        int32_t best_s = 0;
        for (int j = 0; j < H; j++) {
            if (picked[j]) continue;
            if (adj[j] < best_s) { best_s = adj[j]; best_j = j; }
        }
        if (best_j < 0) break;
        picked[best_j] = 1U;
        int yj = (int)h_cur[best_j];
        int mag = (int)((-best_s) >> err_sh);
        if (mag < 2) mag = 2;
        if (mag > 64) mag = 64;
        int p_margin = yj ? (THRESH_T - vv_h[best_j]) : (THRESH_T + vv_h[best_j]);
        if (p_margin < 0) p_margin = 0;
        y_h[best_j] = yj;
        p_h[best_j] = (p_margin * mag) >> 1;
        (*holds_out)++;
    }
}

/* ---------- Forward Hidden Stack (1 or 2 Hidden Layers) ---------- */

static inline void finalize_hidden_bits(
    int H, int ema_sh, int h_vmul, int h_vreg, int ablate_h,
    const int vote_h[MAX_H], const int nf_h[MAX_H],
    uint8_t *x_cur, uint8_t *x_prev, uint8_t *x_ema, int16_t *acc_ema,
    int vv_h[MAX_H]
) {
    memcpy(x_prev, x_cur, (size_t)H);
    x_prev[SENTINEL_IDX] = 0U;
    for (int j = 0; j < H; j++) {
        vv_h[j] = scale_vote(vote_h[j], nf_h[j], h_vmul, h_vreg, THRESH_T);
        uint8_t hb = (vote_h[j] > 0) ? 1U : 0U;
        if (ablate_h) {
            x_cur[j] = x_prev[j] = x_ema[j] = 0U;
        } else {
            x_cur[j] = hb;
            int16_t a = acc_ema[j];
            a = (int16_t)(a - (a >> ema_sh) + (hb ? (int16_t)16 : (int16_t)-16));
            acc_ema[j] = a;
            x_ema[j] = (uint8_t)(a >= 0);
        }
    }
    x_cur[SENTINEL_IDX] = x_ema[SENTINEL_IDX] = 0U;
}

static inline void update_homeo(int H, const uint8_t *x_cur, int16_t bal[MAX_H], uint32_t *steps) {
    for (int j = 0; j < H; j++) {
        int b = (int)bal[j] + (x_cur[j] ? 1 : -1);
        if (b >  64) b =  64;
        if (b < -64) b = -64;
        bal[j] = (int16_t)b;
    }
    (*steps)++;
    if (((*steps) & 63U) == 0U) {
        for (int j = 0; j < H; j++) bal[j] = (int16_t)(bal[j] - (bal[j] >> 3));
    }
}

static inline int route_table_b(const CFModel *m) {
    const uint8_t *h = (m->depth == 3) ? m->x_h2_cur : m->x_h1_cur;
    if (m->skip_mode == SKIP_LAG0 || m->skip_mode == SKIP_DUAL_H) {
        uint32_t hkey = (uint32_t)h[0] | ((uint32_t)h[1] << 1) | ((uint32_t)h[2] << 2) |
                        ((uint32_t)h[3] << 3) | ((uint32_t)h[4] << 4) | ((uint32_t)h[5] << 5);
        return (int)(hkey & (uint32_t)(m->B - 1));
    }
    return (int)m->tok_bucket[m->tok_lag1];
}

/* ---------- Training Epoch ---------- */

static void train_epoch(
    CFModel *m, const SemFreqTree *tr, const uint16_t *tokens, size_t n_toks,
    const Config *cfg, uint64_t *rng
) {
    model_reset_ctx(m, cfg);
    advance_ctx(m, tokens[0], cfg);

    int H = m->h_bits;
    int D = m->depth;
    PoolTable *l2_pools[2] = {&m->table_a, &m->table_b};
    int n_l2 = m->dual_key ? 2 : 1;
    int track_cf = (cfg->credit_mode == CREDIT_CF);

    uint16_t fired_h1_sh[MAX_L1_H_C], fired_h1_rt[MAX_L1_H_C];
    uint8_t  is_f_h1_sh[MAX_L1_H_C],  is_f_h1_rt[MAX_L1_H_C];
    uint16_t fired_h2_sh[MAX_L1_H_C], fired_h2_rt[MAX_L1_H_C];
    uint8_t  is_f_h2_sh[MAX_L1_H_C],  is_f_h2_rt[MAX_L1_H_C];
    uint16_t near_h2_sh_c[MAX_L1_H_C], near_h2_rt_c[MAX_L1_H_C];
    uint8_t  near_h2_sh_j[MAX_L1_H_C], near_h2_rt_j[MAX_L1_H_C];
    memset(is_f_h1_sh, 0, sizeof(is_f_h1_sh)); memset(is_f_h1_rt, 0, sizeof(is_f_h1_rt));
    memset(is_f_h2_sh, 0, sizeof(is_f_h2_sh)); memset(is_f_h2_rt, 0, sizeof(is_f_h2_rt));

    uint16_t fired_l2[2][C_FULL];
    uint8_t  is_f_l2[2][C_FULL];
    uint32_t cbits_l2[2][C_FULL];
    uint8_t  cvalid_l2[2][C_FULL];
    uint16_t near_l2_c[2][C_FULL];
    uint8_t  near_l2_j[2][C_FULL];
    memset(is_f_l2, 0, sizeof(is_f_l2));

    uint64_t gmask_l2[3], umod_l2[3];
    int ush_l2[3];
    int ts_l2 = cfg->ta_shift > 0 ? cfg->ta_shift : 0;
    uint64_t tmask_l2 = (ts_l2 > 0) ? ((1ULL << ts_l2) - 1ULL) : 0ULL;
    for (int band = 0; band < 3; band++) {
        int ws = cfg->w_shift + ((band == 0 && m->top_i8) ? cfg->top_w_shift_delta : 0);
        if (ws < 0) ws = 0;
        gmask_l2[band] = (4096ULL << ws) - 1ULL;
        int ush = 15 + ws + ts_l2;
        ush_l2[band]  = ush;
        umod_l2[band] = (1ULL << ush) - 1ULL;
    }

    int ws_h = cfg->h_w_shift > 0 ? cfg->h_w_shift : 0;
    int ts_h = cfg->h_ta_shift > 0 ? cfg->h_ta_shift : 0;
    uint64_t gmask_h = (4096ULL << ws_h) - 1ULL;
    uint64_t tmask_h = (4096ULL << ts_h) - 1ULL;

    const uint64_t ind_gate_mask = (1ULL << (12 + cfg->ind_shift)) - 1ULL;
    const int top_wmax = m->top_wmax;
    const int vmul_m = cfg->vmul, vreg_m = cfg->vreg;
    const int vmul_t = (cfg->vmul_top > 0) ? cfg->vmul_top : vmul_m;
    const int vreg_t = (cfg->vreg_top >= 0) ? cfg->vreg_top : vreg_m;
    const int vmul_f = (cfg->vmul_fine > 0) ? cfg->vmul_fine : vmul_m;
    const int vreg_f = (cfg->vreg_fine >= 0) ? cfg->vreg_fine : vreg_m;
    const int use_ind = m->induct;
    const uint16_t * __restrict sig_lut = get_sig_lut(cfg->sig_mode);

    for (size_t t = 1; t < n_toks; t++) {
        uint16_t tgt = tokens[t];

        /* 1. Forward Layer 1 (raw -> h1) */
        int vote_h1[MAX_H], nf_h1[MAX_H], vv_h1[MAX_H];
        memset(vote_h1, 0, (size_t)H * sizeof(int));
        memset(nf_h1,   0, (size_t)H * sizeof(int));
        int nf_h1_sh = eval_hidden_pool_fast(m, &m->h1_shared, 0, fired_h1_sh, vote_h1, nf_h1);
        int hbkt1 = 0, nf_h1_rt = 0;
        if (m->h_b1 > 0) {
            hbkt1 = (int)m->tok_h_bucket[m->tok_lag0];
            nf_h1_rt = eval_hidden_pool_fast(m, &m->h1_routed, hbkt1, fired_h1_rt, vote_h1, nf_h1);
        }
        finalize_hidden_bits(H, cfg->h_ema_sh, cfg->h_vmul, cfg->h_vreg, 0,
                             vote_h1, nf_h1, m->x_h1_cur, m->x_h1_prev, m->x_h1_ema, m->acc_h1_ema, vv_h1);
        for (int i = 0; i < nf_h1_sh; i++) is_f_h1_sh[fired_h1_sh[i]] = 1U;
        for (int i = 0; i < nf_h1_rt; i++) is_f_h1_rt[fired_h1_rt[i]] = 1U;
        if (cfg->homeo) update_homeo(H, m->x_h1_cur, m->h1_bal, &m->h1_bal_steps);

        /* 1b. Optional Middle Layer 2 (h1 -> h2 when depth == 3) */
        int vote_h2[MAX_H], nf_h2[MAX_H], vv_h2[MAX_H];
        int hbkt2 = 0, nf_h2_sh = 0, nf_h2_rt = 0, nn_h2_sh = 0, nn_h2_rt = 0;
        if (D == 3) {
            memset(vote_h2, 0, (size_t)H * sizeof(int));
            memset(nf_h2,   0, (size_t)H * sizeof(int));
            if (track_cf) {
                nf_h2_sh = eval_mid_pool_cf(m, &m->h2_shared, 0, fired_h2_sh, vote_h2, nf_h2, near_h2_sh_c, near_h2_sh_j, &nn_h2_sh);
            } else {
                nf_h2_sh = eval_hidden_pool_fast(m, &m->h2_shared, 0, fired_h2_sh, vote_h2, nf_h2);
            }
            if (m->m_b1 > 0) {
                uint32_t hk = (uint32_t)m->x_h1_cur[0] | ((uint32_t)m->x_h1_cur[1] << 1) |
                              ((uint32_t)m->x_h1_cur[2] << 2) | ((uint32_t)m->x_h1_cur[3] << 3) |
                              ((uint32_t)m->x_h1_cur[4] << 4) | ((uint32_t)m->x_h1_cur[5] << 5);
                hbkt2 = (int)(hk & (uint32_t)(m->m_b1 - 1));
                if (track_cf) {
                    nf_h2_rt = eval_mid_pool_cf(m, &m->h2_routed, hbkt2, fired_h2_rt, vote_h2, nf_h2, near_h2_rt_c, near_h2_rt_j, &nn_h2_rt);
                } else {
                    nf_h2_rt = eval_hidden_pool_fast(m, &m->h2_routed, hbkt2, fired_h2_rt, vote_h2, nf_h2);
                }
            }
            finalize_hidden_bits(H, cfg->h_ema_sh, cfg->h_vmul, cfg->h_vreg, 0,
                                 vote_h2, nf_h2, m->x_h2_cur, m->x_h2_prev, m->x_h2_ema, m->acc_h2_ema, vv_h2);
            for (int i = 0; i < nf_h2_sh; i++) is_f_h2_sh[fired_h2_sh[i]] = 1U;
            for (int i = 0; i < nf_h2_rt; i++) is_f_h2_rt[fired_h2_rt[i]] = 1U;
            if (cfg->homeo) update_homeo(H, m->x_h2_cur, m->h2_bal, &m->h2_bal_steps);
        }

        /* 2. Forward Output Layer (SemFreq Tree Predictor + miss 0/1 tracking when CF) */
        int bkt_l2[2], nf_l2_p[2], nff_l2_p[2], nfb_l2_p[2][3], nn_l2_p[2] = {0, 0};
        int nf_l2_tot = 0, nff_l2_tot = 0;

        bkt_l2[0] = (int)m->tok_bucket[m->tok_lag0];
        nf_l2_p[0] = eval_l2_pool(m, l2_pools[0], bkt_l2[0], track_cf && cfg->cf_use_near,
                                  fired_l2[0], &nff_l2_p[0], nfb_l2_p[0], near_l2_c[0], near_l2_j[0], &nn_l2_p[0]);
        nf_l2_tot += nf_l2_p[0]; nff_l2_tot += nff_l2_p[0];

        if (m->dual_key) {
            bkt_l2[1] = route_table_b(m);
            nf_l2_p[1] = eval_l2_pool(m, l2_pools[1], bkt_l2[1], track_cf && cfg->cf_use_near,
                                      fired_l2[1], &nff_l2_p[1], nfb_l2_p[1], near_l2_c[1], near_l2_j[1], &nn_l2_p[1]);
            nf_l2_tot += nf_l2_p[1]; nff_l2_tot += nff_l2_p[1];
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

        /* 3. Tree Readout + Local Output Update + Exact 9-Level Q12 Residuals e_q12[0..8] */
        const uint16_t *pnodes = tr->path_nodes[tgt];
        const uint8_t  *pbits  = tr->path_bits[tgt];
        int e_q12[TREE_DEPTH];

        for (int d = 0; d < TREE_DEPTH; d++) {
            int node = (int)pnodes[d], y = (int)pbits[d], dir = y ? 1 : -1;
            int band = (int)tr->node_band[node], slot_c = (int)tr->node_slot[node], slot_b = (int)tr->node_band_slot[node];
            int is_coarse = (band != 2);
            int vmul_d = (band == 0) ? vmul_t : ((band == 1) ? vmul_m : vmul_f);
            int vreg_d = (band == 0) ? vreg_t : ((band == 1) ? vreg_m : vreg_f);

            int vote_l2 = 0;
            for (int p = 0; p < n_l2; p++) {
                int nfu = is_coarse ? nf_l2_p[p] : nff_l2_p[p];
                vote_l2 += sum_pool_vote_node(l2_pools[p], bkt_l2[p], band, slot_c, slot_b, fired_l2[p], nfu);
            }
            int vv_l2 = scale_vote(vote_l2, is_coarse ? nf_l2_tot : nff_l2_tot, vmul_d, vreg_d, THRESH_T);

            int vv_ind = 0, ind_active[IND_HEADS] = {0, 0, 0, 0}, ind_bit[IND_HEADS] = {0, 0, 0, 0};
            if (use_ind) {
                for (int h = 0; h < IND_HEADS; h++) {
                    int vc = ind_cand[h];
                    if (vc >= 0 && (int)tr->path_nodes[vc][d] == node) {
                        int yb = (int)tr->path_bits[vc][d];
                        ind_active[h] = 1; ind_bit[h] = yb;
                        vv_ind += yb ? (int)m->wh[h][d] : -(int)m->wh[h][d];
                    }
                }
            }

            int vv_tot = vv_l2 + vv_ind;
            if (vv_tot < -THRESH_T) vv_tot = -THRESH_T;
            if (vv_tot >  THRESH_T) vv_tot =  THRESH_T;
            int q_tot = (int)sig_lut[vv_tot + 64];
            e_q12[d] = (y ? 4096 : 0) - q_tot;
            int p_upd = (y == 1) ? (4096 - q_tot) : q_tot;

            if (use_ind && p_upd > 0) {
                for (int h = 0; h < IND_HEADS; h++) {
                    if (!ind_active[h]) continue;
                    if ((xorshift64star(rng) & ind_gate_mask) < (uint64_t)p_upd) {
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
                                           dir, p_upd, top_wmax, cfg->consolidate,
                                           gmask_l2[band], tmask_l2, ush_l2[band], umod_l2[band],
                                           fired_l2[p], nfu, nfb_l2_p[p],
                                           is_f_l2[p], cbits_l2[p], cvalid_l2[p], rng);
                }
            }
        }

        /* 4. Credit Assignment to Hidden Layers (Exact miss 0/1 CF OR Integer DFA Control) */
        if (cfg->credit_mode == CREDIT_CF) {
            m->stat_cf_steps++;
            int32_t sens_top[MAX_H];
            memset(sens_top, 0, (size_t)H * sizeof(int32_t));
            for (int p = 0; p < n_l2; p++) {
                backproject_pool_cf(l2_pools[p], bkt_l2[p], tr, pnodes, e_q12,
                                    fired_l2[p], nf_l2_p[p], near_l2_c[p], near_l2_j[p], nn_l2_p[p],
                                    cfg->cf_use_near, sens_top, &m->stat_cf_m0_hits, &m->stat_cf_m1_hits);
            }

            if (D == 2) {
                int y_h1[MAX_H], p_h1[MAX_H];
                sens_to_targets(H, m->x_h1_cur, vv_h1, m->h1_bal, sens_top, cfg, y_h1, p_h1,
                                &m->stat_cf_flips, &m->stat_cf_holds);
                update_hidden_pool(m, &m->h1_shared, 0, y_h1, p_h1, nf_h1,
                                   fired_h1_sh, nf_h1_sh, is_f_h1_sh,
                                   gmask_h, tmask_h, cfg->h_wmax, cfg->h_k_nf, cfg->h_ta_cap, ts_h, cfg->consolidate,
                                   cfg->h_k_mem, cfg->h_k_fgt, cfg->h_k_t2, cfg->k_mem_slow, cfg->k_fgt_slow, cfg->k_t2_slow, rng);
                if (m->h_b1 > 0) {
                    update_hidden_pool(m, &m->h1_routed, hbkt1, y_h1, p_h1, nf_h1,
                                       fired_h1_rt, nf_h1_rt, is_f_h1_rt,
                                       gmask_h, tmask_h, cfg->h_wmax, cfg->h_k_nf, cfg->h_ta_cap, ts_h, cfg->consolidate,
                                       cfg->h_k_mem, cfg->h_k_fgt, cfg->h_k_t2, cfg->k_mem_slow, cfg->k_fgt_slow, cfg->k_t2_slow, rng);
                }
            } else {
                /* depth == 3: Exact recursive CF L3 -> L2_mid -> L1 */
                int32_t e_h2[MAX_H], sens_h1[MAX_H];
                memset(sens_h1, 0, (size_t)H * sizeof(int32_t));
                for (int j = 0; j < H; j++) {
                    int32_t s = sens_top[j] >> 3;
                    if (s >  128) s =  128;
                    if (s < -128) s = -128;
                    e_h2[j] = (m->x_h2_cur[j] == 0U) ? s : -s;
                }
                backproject_mid_cf(&m->h2_shared, 0, e_h2, fired_h2_sh, nf_h2_sh,
                                   near_h2_sh_c, near_h2_sh_j, nn_h2_sh, cfg->cf_use_near, sens_h1);
                if (m->m_b1 > 0) {
                    backproject_mid_cf(&m->h2_routed, hbkt2, e_h2, fired_h2_rt, nf_h2_rt,
                                       near_h2_rt_c, near_h2_rt_j, nn_h2_rt, cfg->cf_use_near, sens_h1);
                }

                /* Update Middle Layer 2 */
                int y_h2[MAX_H], p_h2[MAX_H];
                sens_to_targets(H, m->x_h2_cur, vv_h2, m->h2_bal, sens_top, cfg, y_h2, p_h2,
                                &m->stat_cf_flips, &m->stat_cf_holds);
                update_hidden_pool(m, &m->h2_shared, 0, y_h2, p_h2, nf_h2,
                                   fired_h2_sh, nf_h2_sh, is_f_h2_sh,
                                   gmask_h, tmask_h, cfg->h_wmax, cfg->h_k_nf, cfg->h_ta_cap, ts_h, cfg->consolidate,
                                   cfg->h_k_mem, cfg->h_k_fgt, cfg->h_k_t2, cfg->k_mem_slow, cfg->k_fgt_slow, cfg->k_t2_slow, rng);
                if (m->m_b1 > 0) {
                    update_hidden_pool(m, &m->h2_routed, hbkt2, y_h2, p_h2, nf_h2,
                                       fired_h2_rt, nf_h2_rt, is_f_h2_rt,
                                       gmask_h, tmask_h, cfg->h_wmax, cfg->h_k_nf, cfg->h_ta_cap, ts_h, cfg->consolidate,
                                       cfg->h_k_mem, cfg->h_k_fgt, cfg->h_k_t2, cfg->k_mem_slow, cfg->k_fgt_slow, cfg->k_t2_slow, rng);
                }

                /* Update Layer 1 from recursively back-projected sens_h1 */
                int y_h1[MAX_H], p_h1[MAX_H];
                sens_to_targets(H, m->x_h1_cur, vv_h1, m->h1_bal, sens_h1, cfg, y_h1, p_h1,
                                &m->stat_cf_flips, &m->stat_cf_holds);
                update_hidden_pool(m, &m->h1_shared, 0, y_h1, p_h1, nf_h1,
                                   fired_h1_sh, nf_h1_sh, is_f_h1_sh,
                                   gmask_h, tmask_h, cfg->h_wmax, cfg->h_k_nf, cfg->h_ta_cap, ts_h, cfg->consolidate,
                                   cfg->h_k_mem, cfg->h_k_fgt, cfg->h_k_t2, cfg->k_mem_slow, cfg->k_fgt_slow, cfg->k_t2_slow, rng);
                if (m->h_b1 > 0) {
                    update_hidden_pool(m, &m->h1_routed, hbkt1, y_h1, p_h1, nf_h1,
                                       fired_h1_rt, nf_h1_rt, is_f_h1_rt,
                                       gmask_h, tmask_h, cfg->h_wmax, cfg->h_k_nf, cfg->h_ta_cap, ts_h, cfg->consolidate,
                                       cfg->h_k_mem, cfg->h_k_fgt, cfg->h_k_t2, cfg->k_mem_slow, cfg->k_fgt_slow, cfg->k_t2_slow, rng);
                }
            }
        } else if (cfg->credit_mode == CREDIT_DFA) {
            int y_h1[MAX_H], p_h1[MAX_H];
            for (int j = 0; j < H; j++) {
                int proj = 0;
                for (int d = 0; d < TREE_DEPTH; d++) {
                    int n = (int)pnodes[d];
                    proj += (m->dfa_B_node[n][j] > 0) ? e_q12[d] : -e_q12[d];
                }
                if (cfg->homeo) proj -= ((int)m->h1_bal[j]) << cfg->homeo_sh;
                if (proj == 0) { y_h1[j] = 0; p_h1[j] = 0; continue; }
                int yj = (proj > 0) ? 1 : 0;
                int ap = (proj > 0) ? proj : -proj;
                int mag = ap >> cfg->dfa_err_sh;
                if (mag > 64) mag = 64;
                int pm = yj ? (THRESH_T - vv_h1[j]) : (THRESH_T + vv_h1[j]);
                if (pm < 0) pm = 0;
                y_h1[j] = yj; p_h1[j] = (pm * mag) >> 1;
            }
            update_hidden_pool(m, &m->h1_shared, 0, y_h1, p_h1, nf_h1,
                               fired_h1_sh, nf_h1_sh, is_f_h1_sh,
                               gmask_h, tmask_h, cfg->h_wmax, cfg->h_k_nf, cfg->h_ta_cap, ts_h, cfg->consolidate,
                               cfg->h_k_mem, cfg->h_k_fgt, cfg->h_k_t2, cfg->k_mem_slow, cfg->k_fgt_slow, cfg->k_t2_slow, rng);
            if (m->h_b1 > 0) {
                update_hidden_pool(m, &m->h1_routed, hbkt1, y_h1, p_h1, nf_h1,
                                   fired_h1_rt, nf_h1_rt, is_f_h1_rt,
                                   gmask_h, tmask_h, cfg->h_wmax, cfg->h_k_nf, cfg->h_ta_cap, ts_h, cfg->consolidate,
                                   cfg->h_k_mem, cfg->h_k_fgt, cfg->h_k_t2, cfg->k_mem_slow, cfg->k_fgt_slow, cfg->k_t2_slow, rng);
            }
            if (D == 3) {
                int y_h2[MAX_H], p_h2[MAX_H];
                for (int j = 0; j < H; j++) {
                    int proj = 0;
                    for (int d = 0; d < TREE_DEPTH; d++) {
                        int n = (int)pnodes[d];
                        proj += (m->dfa_B_node2[n][j] > 0) ? e_q12[d] : -e_q12[d];
                    }
                    if (cfg->homeo) proj -= ((int)m->h2_bal[j]) << cfg->homeo_sh;
                    if (proj == 0) { y_h2[j] = 0; p_h2[j] = 0; continue; }
                    int yj = (proj > 0) ? 1 : 0;
                    int ap = (proj > 0) ? proj : -proj;
                    int mag = ap >> cfg->dfa_err_sh;
                    if (mag > 64) mag = 64;
                    int pm = yj ? (THRESH_T - vv_h2[j]) : (THRESH_T + vv_h2[j]);
                    if (pm < 0) pm = 0;
                    y_h2[j] = yj; p_h2[j] = (pm * mag) >> 1;
                }
                update_hidden_pool(m, &m->h2_shared, 0, y_h2, p_h2, nf_h2,
                                   fired_h2_sh, nf_h2_sh, is_f_h2_sh,
                                   gmask_h, tmask_h, cfg->h_wmax, cfg->h_k_nf, cfg->h_ta_cap, ts_h, cfg->consolidate,
                                   cfg->h_k_mem, cfg->h_k_fgt, cfg->h_k_t2, cfg->k_mem_slow, cfg->k_fgt_slow, cfg->k_t2_slow, rng);
                if (m->m_b1 > 0) {
                    update_hidden_pool(m, &m->h2_routed, hbkt2, y_h2, p_h2, nf_h2,
                                       fired_h2_rt, nf_h2_rt, is_f_h2_rt,
                                       gmask_h, tmask_h, cfg->h_wmax, cfg->h_k_nf, cfg->h_ta_cap, ts_h, cfg->consolidate,
                                       cfg->h_k_mem, cfg->h_k_fgt, cfg->h_k_t2, cfg->k_mem_slow, cfg->k_fgt_slow, cfg->k_t2_slow, rng);
                }
            }
        }

        for (int i = 0; i < nf_h1_sh; i++) is_f_h1_sh[fired_h1_sh[i]] = 0U;
        for (int i = 0; i < nf_h1_rt; i++) is_f_h1_rt[fired_h1_rt[i]] = 0U;
        if (D == 3) {
            for (int i = 0; i < nf_h2_sh; i++) is_f_h2_sh[fired_h2_sh[i]] = 0U;
            for (int i = 0; i < nf_h2_rt; i++) is_f_h2_rt[fired_h2_rt[i]] = 0U;
        }
        for (int p = 0; p < n_l2; p++) {
            for (int i = 0; i < nf_l2_p[p]; i++) is_f_l2[p][fired_l2[p][i]] = 0U;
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
    uint64_t fire_l1_sum;
    uint64_t fire_l2_sum;
    uint64_t h_ones_cnt[MAX_H];
    uint64_t decode_ns;
} EvalResult;

static EvalResult eval_stream(
    CFModel *m, const SemFreqTree *tr, const uint16_t *tokens, size_t n_toks,
    const Config *cfg, int ablate_h
) {
    EvalResult res;
    memset(&res, 0, sizeof(res));
    model_reset_ctx(m, cfg);
    advance_ctx(m, tokens[0], cfg);

    int H = m->h_bits, D = m->depth;
    PoolTable *l2_pools[2] = {&m->table_a, &m->table_b};
    int n_l2 = m->dual_key ? 2 : 1;

    uint16_t fired_h1_sh[MAX_L1_H_C], fired_h1_rt[MAX_L1_H_C];
    uint16_t fired_h2_sh[MAX_L1_H_C], fired_h2_rt[MAX_L1_H_C];
    uint16_t fired_l2[2][C_FULL];

    const int vmul_m = cfg->vmul, vreg_m = cfg->vreg;
    const int vmul_t = (cfg->vmul_top > 0) ? cfg->vmul_top : vmul_m;
    const int vreg_t = (cfg->vreg_top >= 0) ? cfg->vreg_top : vreg_m;
    const int vmul_f = (cfg->vmul_fine > 0) ? cfg->vmul_fine : vmul_m;
    const int vreg_f = (cfg->vreg_fine >= 0) ? cfg->vreg_fine : vreg_m;
    const int use_ind = m->induct;
    const uint16_t * __restrict sig_lut = get_sig_lut(cfg->sig_mode);

    uint64_t t0 = now_ns();
    for (size_t t = 1; t < n_toks; t++) {
        uint16_t tgt = tokens[t];

        int vote_h1[MAX_H], nf_h1[MAX_H], vv_h1[MAX_H];
        memset(vote_h1, 0, (size_t)H * sizeof(int));
        memset(nf_h1,   0, (size_t)H * sizeof(int));
        int nf1 = eval_hidden_pool_fast(m, &m->h1_shared, 0, fired_h1_sh, vote_h1, nf_h1);
        if (m->h_b1 > 0) nf1 += eval_hidden_pool_fast(m, &m->h1_routed, (int)m->tok_h_bucket[m->tok_lag0], fired_h1_rt, vote_h1, nf_h1);
        finalize_hidden_bits(H, cfg->h_ema_sh, cfg->h_vmul, cfg->h_vreg, ablate_h,
                             vote_h1, nf_h1, m->x_h1_cur, m->x_h1_prev, m->x_h1_ema, m->acc_h1_ema, vv_h1);

        if (D == 3) {
            int vote_h2[MAX_H], nf_h2[MAX_H], vv_h2[MAX_H];
            memset(vote_h2, 0, (size_t)H * sizeof(int));
            memset(nf_h2,   0, (size_t)H * sizeof(int));
            nf1 += eval_hidden_pool_fast(m, &m->h2_shared, 0, fired_h2_sh, vote_h2, nf_h2);
            if (m->m_b1 > 0) {
                uint32_t hk = (uint32_t)m->x_h1_cur[0] | ((uint32_t)m->x_h1_cur[1] << 1) |
                              ((uint32_t)m->x_h1_cur[2] << 2) | ((uint32_t)m->x_h1_cur[3] << 3) |
                              ((uint32_t)m->x_h1_cur[4] << 4) | ((uint32_t)m->x_h1_cur[5] << 5);
                nf1 += eval_hidden_pool_fast(m, &m->h2_routed, (int)(hk & (uint32_t)(m->m_b1 - 1)), fired_h2_rt, vote_h2, nf_h2);
            }
            finalize_hidden_bits(H, cfg->h_ema_sh, cfg->h_vmul, cfg->h_vreg, ablate_h,
                                 vote_h2, nf_h2, m->x_h2_cur, m->x_h2_prev, m->x_h2_ema, m->acc_h2_ema, vv_h2);
        }
        res.fire_l1_sum += (uint64_t)nf1;
        if (!ablate_h) {
            const uint8_t *htop = (D == 3) ? m->x_h2_cur : m->x_h1_cur;
            for (int j = 0; j < H; j++) res.h_ones_cnt[j] += (uint64_t)htop[j];
        }

        int bkt_l2[2], nf_l2_p[2], nff_l2_p[2];
        int nf_l2 = 0, nff_l2 = 0;
        bkt_l2[0] = (int)m->tok_bucket[m->tok_lag0];
        nf_l2_p[0] = eval_l2_pool(m, l2_pools[0], bkt_l2[0], 0, fired_l2[0], &nff_l2_p[0], NULL, NULL, NULL, NULL);
        nf_l2 += nf_l2_p[0]; nff_l2 += nff_l2_p[0];
        if (m->dual_key) {
            bkt_l2[1] = route_table_b(m);
            nf_l2_p[1] = eval_l2_pool(m, l2_pools[1], bkt_l2[1], 0, fired_l2[1], &nff_l2_p[1], NULL, NULL, NULL, NULL);
            nf_l2 += nf_l2_p[1]; nff_l2 += nff_l2_p[1];
        }
        res.fire_l2_sum += (uint64_t)nf_l2;

        int ind_cand[IND_HEADS] = {-1, -1, -1, -1};
        if (use_ind) ind_lookup(m, ind_cand);

        const uint16_t *pnodes = tr->path_nodes[tgt];
        const uint8_t  *pbits  = tr->path_bits[tgt];
        uint64_t c_loss = 0ULL, f_loss = 0ULL;

        for (int d = 0; d < TREE_DEPTH; d++) {
            int node = (int)pnodes[d], y = (int)pbits[d];
            int band = (int)tr->node_band[node], slot_c = (int)tr->node_slot[node], slot_b = (int)tr->node_band_slot[node];
            int is_coarse = (band != 2);
            int vmul_d = (band == 0) ? vmul_t : ((band == 1) ? vmul_m : vmul_f);
            int vreg_d = (band == 0) ? vreg_t : ((band == 1) ? vreg_m : vreg_f);

            int vote_l2 = 0;
            for (int p = 0; p < n_l2; p++) {
                int nfu = is_coarse ? nf_l2_p[p] : nff_l2_p[p];
                vote_l2 += sum_pool_vote_node(l2_pools[p], bkt_l2[p], band, slot_c, slot_b, fired_l2[p], nfu);
            }
            int vv_l2 = scale_vote(vote_l2, is_coarse ? nf_l2 : nff_l2, vmul_d, vreg_d, THRESH_T);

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
            int q_tot = (int)sig_lut[vv_tot + 64];
            int pq = (y == 1) ? q_tot : (4096 - q_tot);
            uint64_t nll = NLL_Q32_LUT[pq];
            if (is_coarse) c_loss += nll; else f_loss += nll;
        }
        res.coarse_loss_q32 += c_loss;
        res.fine_loss_q32   += f_loss;
        res.loss_q32        += (c_loss + f_loss);
        res.pred_tokens++;
        advance_ctx(m, tgt, cfg);
    }
    res.decode_ns = now_ns() - t0;
    return res;
}

/* ---------- Weight Hash, Stats & Synthetic Decode Benchmark ---------- */

static uint64_t hash_bytes_fnv1a(uint64_t h, const uint8_t *buf, size_t n) {
    for (size_t i = 0; i < n; i++) { h ^= (uint64_t)buf[i]; h *= 1099511628211ULL; }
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

static uint64_t compute_weight_hash(const CFModel *m) {
    uint64_t h = 14695981039346656037ULL;
    h = hash_hidden_fnv1a(h, &m->h1_shared);
    if (m->h_b1 > 0) h = hash_hidden_fnv1a(h, &m->h1_routed);
    if (m->depth == 3) {
        h = hash_hidden_fnv1a(h, &m->h2_shared);
        if (m->m_b1 > 0) h = hash_hidden_fnv1a(h, &m->h2_routed);
    }
    h = hash_pool_fnv1a(h, &m->table_a);
    if (m->dual_key) h = hash_pool_fnv1a(h, &m->table_b);
    if (m->induct) h = hash_bytes_fnv1a(h, (const uint8_t *)m->wh, sizeof(m->wh));
    return h;
}

typedef struct {
    uint64_t l1_polar_sum, l1_polar_den, l1_inc, l1_c_tot;
    uint64_t l2_polar_sum, l2_polar_den, l2_inc, l2_c_tot;
} TAStats;

static void accum_hidden_stats(const HiddenPool *hp, uint64_t *ps, uint64_t *pd, uint64_t *inc, uint64_t *ct) {
    size_t tot_c = (size_t)hp->num_buckets * (size_t)hp->C;
    uint64_t psum = 0ULL, inc_s = 0ULL;
    for (size_t gid = 0; gid < tot_c; gid++) {
        const int8_t *tp = hp->ta_pos + gid * CLAUSE_L;
        const int8_t *tn = hp->ta_neg + gid * CLAUSE_L;
        for (int l = 0; l < CLAUSE_L; l++) {
            int p = (int)tp[l], n = (int)tn[l];
            psum  += (uint64_t)(p < 0 ? -p : p) + (uint64_t)(n < 0 ? -n : n);
            inc_s += (uint64_t)((p >= 0 ? 1 : 0) + (n >= 0 ? 1 : 0));
        }
    }
    *ps += psum; *pd += (uint64_t)tot_c * 32ULL; *inc += inc_s; *ct += (uint64_t)tot_c;
}

static void accum_pool_stats(const PoolTable *pt, uint64_t *ps, uint64_t *pd, uint64_t *inc, uint64_t *ct) {
    size_t tot_c = (size_t)pt->num_buckets * (size_t)pt->C;
    uint64_t psum = 0ULL, inc_s = 0ULL;
    for (size_t gid = 0; gid < tot_c; gid++) {
        const int8_t *tp = pt->ta_pos + gid * CLAUSE_L;
        const int8_t *tn = pt->ta_neg + gid * CLAUSE_L;
        for (int l = 0; l < CLAUSE_L; l++) {
            int p = (int)tp[l], n = (int)tn[l];
            psum  += (uint64_t)(p < 0 ? -p : p) + (uint64_t)(n < 0 ? -n : n);
            inc_s += (uint64_t)((p >= 0 ? 1 : 0) + (n >= 0 ? 1 : 0));
        }
    }
    *ps += psum; *pd += (uint64_t)tot_c * 32ULL; *inc += inc_s; *ct += (uint64_t)tot_c;
}

static TAStats compute_ta_stats(const CFModel *m) {
    TAStats st;
    memset(&st, 0, sizeof(st));
    accum_hidden_stats(&m->h1_shared, &st.l1_polar_sum, &st.l1_polar_den, &st.l1_inc, &st.l1_c_tot);
    if (m->h_b1 > 0) accum_hidden_stats(&m->h1_routed, &st.l1_polar_sum, &st.l1_polar_den, &st.l1_inc, &st.l1_c_tot);
    if (m->depth == 3) {
        accum_hidden_stats(&m->h2_shared, &st.l1_polar_sum, &st.l1_polar_den, &st.l1_inc, &st.l1_c_tot);
        if (m->m_b1 > 0) accum_hidden_stats(&m->h2_routed, &st.l1_polar_sum, &st.l1_polar_den, &st.l1_inc, &st.l1_c_tot);
    }
    accum_pool_stats(&m->table_a, &st.l2_polar_sum, &st.l2_polar_den, &st.l2_inc, &st.l2_c_tot);
    if (m->dual_key) accum_pool_stats(&m->table_b, &st.l2_polar_sum, &st.l2_polar_den, &st.l2_inc, &st.l2_c_tot);
    return st;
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

static int save_checkpoint(const char *path, const CFModel *m, uint64_t rng, int last_ep) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t hdr[10] = {
        CKPT_MAGIC, (uint32_t)m->depth, (uint32_t)m->B, (uint32_t)m->dual_key,
        (uint32_t)m->top_i8, (uint32_t)m->h_bits, (uint32_t)m->h_b1, (uint32_t)m->skip_mode,
        (uint32_t)last_ep, (uint32_t)m->m_b1
    };
    if (fwrite(hdr, sizeof(uint32_t), 10, f) != 10) { fclose(f); return -1; }
    if (fwrite(&rng, sizeof(uint64_t), 1, f) != 1) { fclose(f); return -1; }
    if (fwrite(m->h1_bal, sizeof(int16_t), MAX_H, f) != MAX_H) { fclose(f); return -1; }
    if (fwrite(&m->h1_bal_steps, sizeof(uint32_t), 1, f) != 1) { fclose(f); return -1; }
    if (fwrite(m->h2_bal, sizeof(int16_t), MAX_H, f) != MAX_H) { fclose(f); return -1; }
    if (fwrite(&m->h2_bal_steps, sizeof(uint32_t), 1, f) != 1) { fclose(f); return -1; }
    if (write_hidden_ckpt(f, &m->h1_shared) != 0) { fclose(f); return -1; }
    if (m->h_b1 > 0 && write_hidden_ckpt(f, &m->h1_routed) != 0) { fclose(f); return -1; }
    if (m->depth == 3) {
        if (write_hidden_ckpt(f, &m->h2_shared) != 0) { fclose(f); return -1; }
        if (m->m_b1 > 0 && write_hidden_ckpt(f, &m->h2_routed) != 0) { fclose(f); return -1; }
    }
    if (write_pool_ckpt(f, &m->table_a) != 0) { fclose(f); return -1; }
    if (m->dual_key && write_pool_ckpt(f, &m->table_b) != 0) { fclose(f); return -1; }
    if (fwrite(m->wh, 1, sizeof(m->wh), f) != sizeof(m->wh)) { fclose(f); return -1; }
    fclose(f);
    return 0;
}

static int load_checkpoint(const char *path, CFModel *m, uint64_t *out_rng, int *out_last_ep) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t hdr[10];
    if (fread(hdr, sizeof(uint32_t), 10, f) != 10) { fclose(f); return -1; }
    if (hdr[0] != CKPT_MAGIC || hdr[1] != (uint32_t)m->depth || hdr[2] != (uint32_t)m->B ||
        hdr[3] != (uint32_t)m->dual_key || hdr[4] != (uint32_t)m->top_i8 ||
        hdr[5] != (uint32_t)m->h_bits || hdr[6] != (uint32_t)m->h_b1 ||
        hdr[7] != (uint32_t)m->skip_mode || hdr[9] != (uint32_t)m->m_b1) {
        fprintf(stderr, "ERROR: CF checkpoint mismatch\n");
        fclose(f);
        return -1;
    }
    uint64_t rng = 0ULL;
    if (fread(&rng, sizeof(uint64_t), 1, f) != 1) { fclose(f); return -1; }
    if (fread(m->h1_bal, sizeof(int16_t), MAX_H, f) != MAX_H) { fclose(f); return -1; }
    if (fread(&m->h1_bal_steps, sizeof(uint32_t), 1, f) != 1) { fclose(f); return -1; }
    if (fread(m->h2_bal, sizeof(int16_t), MAX_H, f) != MAX_H) { fclose(f); return -1; }
    if (fread(&m->h2_bal_steps, sizeof(uint32_t), 1, f) != 1) { fclose(f); return -1; }
    if (read_hidden_ckpt(f, &m->h1_shared) != 0) { fclose(f); return -1; }
    if (m->h_b1 > 0 && read_hidden_ckpt(f, &m->h1_routed) != 0) { fclose(f); return -1; }
    if (m->depth == 3) {
        if (read_hidden_ckpt(f, &m->h2_shared) != 0) { fclose(f); return -1; }
        if (m->m_b1 > 0 && read_hidden_ckpt(f, &m->h2_routed) != 0) { fclose(f); return -1; }
    }
    if (read_pool_ckpt(f, &m->table_a) != 0) { fclose(f); return -1; }
    if (m->dual_key && read_pool_ckpt(f, &m->table_b) != 0) { fclose(f); return -1; }
    if (fread(m->wh, 1, sizeof(m->wh), f) != sizeof(m->wh)) { fclose(f); return -1; }
    fclose(f);
    *out_rng = rng;
    *out_last_ep = (int)hdr[8];
    return 0;
}

/* ---------- Main ---------- */

int main(int argc, char **argv) {
    Config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.dim = 4096;
    cfg.depth = 2;
    cfg.credit_mode = CREDIT_CF;
    cfg.skip_mode = SKIP_4GRAM;
    cfg.buckets = 16;
    cfg.dual_key = 1;
    cfg.top_i8 = 1;
    cfg.top_wmax = 31;
    cfg.b0 = 512; cfg.b1 = 1280; cfg.b2 = 256;
    cfg.tol = 0;
    cfg.slow_sh = 4;

    cfg.h_bits = 64;
    cfg.h_b1 = 4;
    cfg.h_c_shared = 768;
    cfg.h_c_routed = 1024;
    cfg.m_b1 = 4;
    cfg.m_c_shared = 512;
    cfg.m_c_routed = 512;

    cfg.cf_topk = 16;
    cfg.cf_topk_hold = 8;
    cfg.cf_err_sh = 6;
    cfg.cf_use_near = 1;
    cfg.dfa_err_sh = 7;
    cfg.homeo = 1;
    cfg.homeo_sh = 5;
    cfg.h_ema_sh = 3;
    cfg.h_wmax = 15;
    cfg.h_vmul = 16; cfg.h_vreg = 2;
    cfg.h_k_nf = 3;
    cfg.h_w_shift = 0; cfg.h_ta_shift = 0;
    cfg.h_ta_cap = 3;
    cfg.h_k_mem = 1; cfg.h_k_fgt = 2; cfg.h_k_t2 = 1;
    cfg.h_tol = 0;
    cfg.consolidate = 0;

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
    cfg.w_shift = 0; cfg.top_w_shift_delta = -1; cfg.ta_shift = 0;
    cfg.w_anneal = 1; cfg.ta_anneal = 1;
    cfg.max_w_shift = 5; cfg.max_ta_shift = 7;
    cfg.ta_cap0 = 4; cfg.ta_cap1 = 8; cfg.ta_cap2 = 3;
    cfg.half_cap_scale = 1;
    cfg.eos_id = 2;
    cfg.epochs = 1;
    cfg.start_epoch = 1;
    cfg.train_tokens = 600000;
    cfg.train_offset = 0;
    cfg.seed = 42ULL;
    cfg.run_no_h_ablation = 1;

    const char *train_path = "../hd-tm/data/train_bpe512.u16";
    const char *val_path   = "../hd-tm/data/val_bpe512.u16";
    const char *tree_path  = "../hd-tm/data/semfreq_tree.bin";
    const char *rank_path  = "../hd-tm/data/tok_rank.u16";
    const char *arm_name   = "deep_lm_cf";
    const char *load_ckpt  = NULL;
    const char *save_ckpt  = NULL;
    int start_ep_set       = 0;
    uint64_t val_bytes     = 276519ULL;
    const char *tr_dom[3]  = {NULL, NULL, NULL};
    const char *va_dom[3]  = {NULL, NULL, NULL};
    uint64_t    vb_dom[3]  = {0ULL, 0ULL, 0ULL};

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--arm") == 0 && i + 1 < argc) arm_name = argv[++i];
        else if (strcmp(argv[i], "--depth") == 0 && i + 1 < argc) cfg.depth = atoi(argv[++i]);
        else if (strcmp(argv[i], "--credit") == 0 && i + 1 < argc) {
            const char *c = argv[++i];
            if (strcmp(c, "cf") == 0) cfg.credit_mode = CREDIT_CF;
            else if (strcmp(c, "dfa") == 0) cfg.credit_mode = CREDIT_DFA;
            else if (strcmp(c, "none") == 0) cfg.credit_mode = CREDIT_NONE;
            else { fprintf(stderr, "Unknown --credit: %s\n", c); return 1; }
        } else if (strcmp(argv[i], "--skip-mode") == 0 && i + 1 < argc) {
            const char *s = argv[++i];
            if (strcmp(s, "lag0") == 0) cfg.skip_mode = SKIP_LAG0;
            else if (strcmp(s, "4gram") == 0) cfg.skip_mode = SKIP_4GRAM;
            else if (strcmp(s, "hybrid") == 0) cfg.skip_mode = SKIP_HYBRID;
            else if (strcmp(s, "dual_h") == 0) cfg.skip_mode = SKIP_DUAL_H;
            else { fprintf(stderr, "Unknown --skip-mode: %s\n", s); return 1; }
        }
        else if (strcmp(argv[i], "--buckets") == 0 && i + 1 < argc) cfg.buckets = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dual-key") == 0 && i + 1 < argc) cfg.dual_key = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h-bits") == 0 && i + 1 < argc) cfg.h_bits = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h-b1") == 0 && i + 1 < argc) cfg.h_b1 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h-c-shared") == 0 && i + 1 < argc) cfg.h_c_shared = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h-c-routed") == 0 && i + 1 < argc) cfg.h_c_routed = atoi(argv[++i]);
        else if (strcmp(argv[i], "--m-b1") == 0 && i + 1 < argc) cfg.m_b1 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--m-c-shared") == 0 && i + 1 < argc) cfg.m_c_shared = atoi(argv[++i]);
        else if (strcmp(argv[i], "--m-c-routed") == 0 && i + 1 < argc) cfg.m_c_routed = atoi(argv[++i]);
        else if (strcmp(argv[i], "--cf-topk") == 0 && i + 1 < argc) cfg.cf_topk = atoi(argv[++i]);
        else if (strcmp(argv[i], "--cf-topk-hold") == 0 && i + 1 < argc) cfg.cf_topk_hold = atoi(argv[++i]);
        else if (strcmp(argv[i], "--cf-err-sh") == 0 && i + 1 < argc) cfg.cf_err_sh = atoi(argv[++i]);
        else if (strcmp(argv[i], "--cf-use-near") == 0 && i + 1 < argc) cfg.cf_use_near = atoi(argv[++i]);
        else if (strcmp(argv[i], "--homeo") == 0 && i + 1 < argc) cfg.homeo = atoi(argv[++i]);
        else if (strcmp(argv[i], "--homeo-sh") == 0 && i + 1 < argc) cfg.homeo_sh = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h-k-nf") == 0 && i + 1 < argc) cfg.h_k_nf = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h-ta-cap") == 0 && i + 1 < argc) cfg.h_ta_cap = atoi(argv[++i]);
        else if (strcmp(argv[i], "--induct") == 0 && i + 1 < argc) cfg.induct = atoi(argv[++i]);
        else if (strcmp(argv[i], "--consolidate") == 0 && i + 1 < argc) cfg.consolidate = atoi(argv[++i]);
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) cfg.epochs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--start-epoch") == 0 && i + 1 < argc) { cfg.start_epoch = atoi(argv[++i]); start_ep_set = 1; }
        else if (strcmp(argv[i], "--load-ckpt") == 0 && i + 1 < argc) load_ckpt = argv[++i];
        else if (strcmp(argv[i], "--save-ckpt") == 0 && i + 1 < argc) save_ckpt = argv[++i];
        else if (strcmp(argv[i], "--train-tokens") == 0 && i + 1 < argc) cfg.train_tokens = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--train-offset") == 0 && i + 1 < argc) cfg.train_offset = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) cfg.seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--train") == 0 && i + 1 < argc) train_path = argv[++i];
        else if (strcmp(argv[i], "--val") == 0 && i + 1 < argc) val_path = argv[++i];
        else if (strcmp(argv[i], "--tree") == 0 && i + 1 < argc) tree_path = argv[++i];
        else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) rank_path = argv[++i];
        else if (strcmp(argv[i], "--val-bytes") == 0 && i + 1 < argc) val_bytes = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--train-a") == 0 && i + 1 < argc) tr_dom[0] = argv[++i];
        else if (strcmp(argv[i], "--train-b") == 0 && i + 1 < argc) tr_dom[1] = argv[++i];
        else if (strcmp(argv[i], "--train-c") == 0 && i + 1 < argc) tr_dom[2] = argv[++i];
        else if (strcmp(argv[i], "--val-a") == 0 && i + 1 < argc) va_dom[0] = argv[++i];
        else if (strcmp(argv[i], "--val-b") == 0 && i + 1 < argc) va_dom[1] = argv[++i];
        else if (strcmp(argv[i], "--val-c") == 0 && i + 1 < argc) va_dom[2] = argv[++i];
        else if (strcmp(argv[i], "--vbytes-a") == 0 && i + 1 < argc) vb_dom[0] = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--vbytes-b") == 0 && i + 1 < argc) vb_dom[1] = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--vbytes-c") == 0 && i + 1 < argc) vb_dom[2] = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--eval-untrained") == 0) cfg.eval_untrained = 1;
        else if (strcmp(argv[i], "--run-no-h-ablation") == 0 && i + 1 < argc) cfg.run_no_h_ablation = atoi(argv[++i]);
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }

    if (cfg.depth != 2 && cfg.depth != 3) { fprintf(stderr, "ERROR: --depth must be 2 or 3\n"); return 1; }

    SemFreqTree tree;
    if (load_tree(tree_path, &tree) != 0) return 1;
    uint16_t tok_rank[VOCAB_SIZE];
    if (load_tok_rank(rank_path, tok_rank) != 0) return 1;

    CFModel *model = (CFModel *)alloc_aligned_zero(32, sizeof(CFModel));
    model_init(model, &cfg, tok_rank);
    uint64_t rng = cfg.seed ? cfg.seed : 1ULL;
    if (load_ckpt != NULL) {
        int loaded_ep = 0;
        if (load_checkpoint(load_ckpt, model, &rng, &loaded_ep) != 0) {
            model_free(model); free(model); return 1;
        }
        if (!start_ep_set && cfg.start_epoch <= loaded_ep) cfg.start_epoch = loaded_ep + 1;
    }

    /* 3-Domain Continual Learning Mode (A -> B -> C, ZERO replay buffer!) */
    if (tr_dom[0] && tr_dom[1] && tr_dom[2] && va_dom[0] && va_dom[1] && va_dom[2]) {
        uint16_t *tr_t[3], *va_t[3];
        size_t n_tr[3], n_va[3];
        for (int k = 0; k < 3; k++) {
            tr_t[k] = load_u16_tokens(tr_dom[k], cfg.train_tokens, &n_tr[k]);
            va_t[k] = load_u16_tokens(va_dom[k], 0, &n_va[k]);
            if (!tr_t[k] || !va_t[k]) return 1;
        }
        uint64_t bpb_x10000[3][3];
        uint64_t t_start = now_ns();
        for (int stage = 0; stage < 3; stage++) {
            for (int ep = 1; ep <= cfg.epochs; ep++) {
                Config ep_cfg = cfg;
                if (cfg.w_anneal > 0 && ep > 1) {
                    int ws = cfg.w_shift + (ep - 1);
                    if (cfg.max_w_shift > 0 && ws > cfg.max_w_shift) ws = cfg.max_w_shift;
                    ep_cfg.w_shift = ws;
                    ep_cfg.h_w_shift = ws;
                }
                train_epoch(model, &tree, tr_t[stage], n_tr[stage], &ep_cfg, &rng);
            }
            for (int d = 0; d < 3; d++) {
                EvalResult evd = eval_stream(model, &tree, va_t[d], n_va[d], &cfg, 0);
                bpb_x10000[stage][d] = (((evd.loss_q32 >> 32) * 10000ULL) + (((evd.loss_q32 & 0xFFFFFFFFULL) * 10000ULL) >> 32)) / vb_dom[d];
            }
            fprintf(stderr, "[%s stage %d] A=%llu.%04llu B=%llu.%04llu C=%llu.%04llu\n",
                    arm_name, stage + 1,
                    (unsigned long long)(bpb_x10000[stage][0] / 10000ULL), (unsigned long long)(bpb_x10000[stage][0] % 10000ULL),
                    (unsigned long long)(bpb_x10000[stage][1] / 10000ULL), (unsigned long long)(bpb_x10000[stage][1] % 10000ULL),
                    (unsigned long long)(bpb_x10000[stage][2] / 10000ULL), (unsigned long long)(bpb_x10000[stage][2] % 10000ULL));
        }
        uint64_t train_ms = (now_ns() - t_start) / 1000000ULL;
        EvalResult ev0 = eval_stream(model, &tree, va_t[0], n_va[0], &cfg, 0);
        printf("ARM=%s\n", arm_name);
        printf("CONSOLIDATE=%d\n", cfg.consolidate);
        printf("MODEL_BYTES=%llu\n", (unsigned long long)model_total_bytes(model));
        printf("A_AFTER_A_X10000=%llu\n", (unsigned long long)bpb_x10000[0][0]);
        printf("A_AFTER_B_X10000=%llu\n", (unsigned long long)bpb_x10000[1][0]);
        printf("B_AFTER_B_X10000=%llu\n", (unsigned long long)bpb_x10000[1][1]);
        printf("A_AFTER_C_X10000=%llu\n", (unsigned long long)bpb_x10000[2][0]);
        printf("B_AFTER_C_X10000=%llu\n", (unsigned long long)bpb_x10000[2][1]);
        printf("C_AFTER_C_X10000=%llu\n", (unsigned long long)bpb_x10000[2][2]);
        printf("AVG_FINAL_X10000=%llu\n", (unsigned long long)((bpb_x10000[2][0] + bpb_x10000[2][1] + bpb_x10000[2][2]) / 3ULL));
        printf("FORGET_A_X10000=%lld\n",  (long long)((int64_t)bpb_x10000[2][0] - (int64_t)bpb_x10000[0][0]));
        printf("DECODE_NS=%llu\n",        (unsigned long long)ev0.decode_ns);
        printf("VAL_PRED_TOKENS=%llu\n",  (unsigned long long)ev0.pred_tokens);
        printf("TRAIN_MS=%llu\n",         (unsigned long long)train_ms);
        for (int k = 0; k < 3; k++) { free(tr_t[k]); free(va_t[k]); }
        model_free(model); free(model);
        return 0;
    }

    size_t n_val = 0;
    uint16_t *val_toks = load_u16_tokens(val_path, 0, &n_val);
    if (!val_toks) { model_free(model); free(model); return 1; }

    size_t n_train_all = 0;
    uint16_t *train_buf = NULL;
    const uint16_t *train_toks = NULL;
    size_t n_train = 0;
    if (!cfg.eval_untrained && cfg.epochs >= cfg.start_epoch) {
        train_buf = load_u16_tokens(train_path, cfg.train_offset + cfg.train_tokens, &n_train_all);
        if (!train_buf || n_train_all <= cfg.train_offset + 1) { free(val_toks); free(train_buf); model_free(model); free(model); return 1; }
        train_toks = train_buf + cfg.train_offset;
        n_train = n_train_all - cfg.train_offset;
        if (cfg.train_tokens > 0 && n_train > cfg.train_tokens) n_train = cfg.train_tokens;
    }

    int c_l1_act = cfg.h_c_shared + (model->h_b1 > 0 ? cfg.h_c_routed : 0) +
                   (model->depth == 3 ? (cfg.m_c_shared + (model->m_b1 > 0 ? cfg.m_c_routed : 0)) : 0);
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
            uint64_t bpb = (((ev.loss_q32 >> 32) * 10000ULL) + (((ev.loss_q32 & 0xFFFFFFFFULL) * 10000ULL) >> 32)) / val_bytes;
            fprintf(stderr, "[%s ep %d/%d] val_bpb=%llu.%04llu cf_m0=%llu cf_m1=%llu flips=%llu\n",
                    arm_name, ep, cfg.epochs,
                    (unsigned long long)(bpb / 10000ULL), (unsigned long long)(bpb % 10000ULL),
                    (unsigned long long)model->stat_cf_m0_hits, (unsigned long long)model->stat_cf_m1_hits,
                    (unsigned long long)model->stat_cf_flips);
        }
        train_ms = (now_ns() - t_start) / 1000000ULL;
        if (save_ckpt != NULL) {
            if (save_checkpoint(save_ckpt, model, rng, cfg.epochs) != 0) {
                fprintf(stderr, "ERROR: save_checkpoint failed\n");
                model_free(model); free(model); free(val_toks); free(train_buf); return 1;
            }
        }
    }

    EvalResult ev = eval_stream(model, &tree, val_toks, n_val, &cfg, 0);
    uint64_t no_h_loss_q32 = ev.loss_q32;
    if (!cfg.eval_untrained && cfg.run_no_h_ablation) {
        EvalResult ev_noh = eval_stream(model, &tree, val_toks, n_val, &cfg, 1);
        no_h_loss_q32 = ev_noh.loss_q32;
    }

    uint64_t ent_sum = 0ULL;
    int dead_bits = 0;
    for (int j = 0; j < model->h_bits; j++) {
        uint64_t ones = ev.h_ones_cnt[j], zeros = ev.pred_tokens - ones;
        uint64_t mn = (ones < zeros) ? ones : zeros;
        ent_sum += (mn * 20000ULL) / ev.pred_tokens;
        if (mn * 100ULL < ev.pred_tokens) dead_bits++;
    }
    uint64_t ent_x100 = ent_sum / (uint64_t)model->h_bits;
    TAStats st = compute_ta_stats(model);
    uint64_t whash = compute_weight_hash(model);

    printf("ARM=%s\n", arm_name);
    printf("DEPTH=%d\n", model->depth);
    printf("CREDIT=%s\n", cfg.credit_mode == CREDIT_CF ? "cf" : (cfg.credit_mode == CREDIT_DFA ? "dfa" : "none"));
    printf("SKIP_MODE=%d\n", model->skip_mode);
    printf("BUCKETS=%d\n", model->B);
    printf("H_BITS=%d\n", model->h_bits);
    printf("H_B1=%d\n", model->h_b1);
    printf("L1_BYTES=%llu\n", (unsigned long long)model_l1_bytes(model));
    printf("L2_BYTES=%llu\n", (unsigned long long)model_l2_bytes(model));
    printf("IND_BYTES=%llu\n", (unsigned long long)model_induct_bytes(model));
    printf("MODEL_BYTES=%llu\n", (unsigned long long)model_total_bytes(model));
    printf("LOSS_Q32=%llu\n", (unsigned long long)ev.loss_q32);
    printf("NO_H_LOSS_Q32=%llu\n", (unsigned long long)no_h_loss_q32);
    printf("COARSE_LOSS_Q32=%llu\n", (unsigned long long)ev.coarse_loss_q32);
    printf("FINE_LOSS_Q32=%llu\n", (unsigned long long)ev.fine_loss_q32);
    printf("VAL_PRED_TOKENS=%llu\n", (unsigned long long)ev.pred_tokens);
    printf("VAL_BYTES=%llu\n", (unsigned long long)val_bytes);
    printf("FIRE_L1_SUM=%llu\n", (unsigned long long)ev.fire_l1_sum);
    printf("FIRE_L1_DEN=%llu\n", (unsigned long long)(ev.pred_tokens * (uint64_t)c_l1_act));
    printf("FIRE_L2_SUM=%llu\n", (unsigned long long)ev.fire_l2_sum);
    printf("FIRE_L2_DEN=%llu\n", (unsigned long long)(ev.pred_tokens * (uint64_t)c_l2_act));
    printf("H_ENT_PCT_X100=%llu\n", (unsigned long long)ent_x100);
    printf("H_DEAD_BITS=%d\n", dead_bits);
    printf("L1_POLAR_SUM=%llu\n", (unsigned long long)st.l1_polar_sum);
    printf("L1_POLAR_DEN=%llu\n", (unsigned long long)st.l1_polar_den);
    printf("L2_POLAR_SUM=%llu\n", (unsigned long long)st.l2_polar_sum);
    printf("L2_POLAR_DEN=%llu\n", (unsigned long long)st.l2_polar_den);
    printf("CF_M0_HITS=%llu\n", (unsigned long long)model->stat_cf_m0_hits);
    printf("CF_M1_HITS=%llu\n", (unsigned long long)model->stat_cf_m1_hits);
    printf("CF_FLIPS=%llu\n", (unsigned long long)model->stat_cf_flips);
    printf("CF_HOLDS=%llu\n", (unsigned long long)model->stat_cf_holds);
    printf("DECODE_NS=%llu\n", (unsigned long long)ev.decode_ns);
    printf("TRAIN_MS=%llu\n", (unsigned long long)train_ms);
    printf("WEIGHT_HASH=0x%016llx\n", (unsigned long long)whash);

    model_free(model);
    free(model);
    free(val_toks);
    free(train_buf);
    return 0;
}
