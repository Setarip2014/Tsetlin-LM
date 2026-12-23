/*
 * hd_tm_v9.c — Blackboard-Native 2-Layer Pure-Integer Tsetlin LM (HD-TM v9)
 *
 * Strictly 100% Pure-Integer, Pure-Tsetlin (0 FP, 0 BPTT, 0 backprop, 0 Adam):
 *   Extends verified HD-TM v8 (dual-key Lag-0/Lag-1 MoE + Crisp L2 + W=512 POPCNT)
 *   with a strictly causal streaming Open-Slot Entity Blackboard (StreamEntityBB,
 *   ~560 B RAM, 0 lookahead) wired natively into BOTH:
 *     1. Layer 2 Crisp Feature Vector x_crisp[3456]:
 *          +64 zero-noise BB metadata/agreement/conflict bits (CRISP_BB_META)
 *          +3x256 unbundled active entity HVs (BB_PRIM/CONT, BB_REC, BB_ROLE/PRON)
 *     2. Context-Gated Active-Entity Copy & Suppression Pointers (504 learned int8 B):
 *          7 heads (BB_CONT, BB_PRIM, BB_REC, BB_SEC, BB_ROLE, BB_PRON, BB_SUPPRESS)
 *          x 8 syntactic context buckets x 9 SemFreq tree depths, learned strictly
 *          online via the joint Q12 residual gate.
 *   True Cross-Entropy Scoring: pq = (y == 1) ? q : (4096 - q).
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "hd_luts.h"
#include "stream_bb512.h"

#define VOCAB_SIZE       512
#define TREE_DEPTH       9
#define NUM_NODES        511
#define NUM_TOP          31   /* depths 0..4 */
#define NUM_MID          96   /* depths 5..6 */
#define NUM_COARSE       127  /* depths 0..6 */
#define NUM_FINE         384  /* depths 7..8 */
#define C_FULL           2048
#define C_HALF           1024
#define C_QUARTER        512
#define C_FINE_FULL      512
#define C_FINE_HALF      256
#define C_FINE_QUARTER   128
#define CLAUSE_L         16
#define THRESH_T         64
#define MAX_DIM          4096
#define ROW_STRIDE       (MAX_DIM + 16)
#define SENTINEL_IDX     MAX_DIM
#define MAX_L1_POOLS     3
#define MAX_L2_BUCKETS   64

/* Layer 2 deterministic hypervector projection constants (0 learned bytes) */
#define L2_MAX_DIM       2048
#define L2_ROW_STRIDE    (L2_MAX_DIM + 16)
#define L2_SENTINEL_IDX  L2_MAX_DIM
#define L1_HV_BASIS      2048 /* Deterministic SplitMix64 bipolar basis rows */
#define L1_HV_MASK       (L1_HV_BASIS - 1)

/* Layer 2 Crisp Unbundled Interface + POPCNT + Entity Blackboard flat buffer (0 learned bytes) */
#define CRISP_THERM_OFF     0
#define CRISP_THERM_LEN     32
#define CRISP_BLOOM_S_OFF   32
#define CRISP_BLOOM_S_LEN   256
#define CRISP_BLOOM_L_OFF   288
#define CRISP_BLOOM_L_LEN   512
#define CRISP_PRED_OFF      800
#define CRISP_PRED_LEN      512
#define CRISP_SLOT4_OFF     1312
#define CRISP_SLOT4_LEN     512
#define CRISP_RET_TOK_OFF   1824
#define CRISP_RET_TOK_LEN   512
#define CRISP_RET_EP_OFF    2336
#define CRISP_RET_EP_LEN    256
#define CRISP_RET_META_OFF  2592
#define CRISP_RET_META_LEN  32
#define CRISP_BB_META_OFF   2624
#define CRISP_BB_META_LEN   64
#define CRISP_BB_PRIM_OFF   2688
#define CRISP_BB_PRIM_LEN   256
#define CRISP_BB_REC_OFF    2944
#define CRISP_BB_REC_LEN    256
#define CRISP_BB_ROLE_OFF   3200
#define CRISP_BB_ROLE_LEN   256
#define CRISP_DIM           3456
#define CRISP_SENTINEL      CRISP_DIM
#define CRISP_ROW_STRIDE    3488
#define BLOOM_MAX_WIN_S     32
#define BLOOM_MAX_WIN_L     64
#define BLOOM_MAX_FIRES     64

/* Layer 2 routing key modes */
#define L2_ROUTE_LAG0       0
#define L2_ROUTE_D03        1
#define L2_ROUTE_VPRED      2
#define L2_ROUTE_RET        3

/* Story-scoped W=512 POPCNT Conceptual Retrieval constants */
#define RET_HEADS           3   /* 0=R_pred (L1 state+clauses), 1=R_ep (W=8 Bloom), 2=R_joint */
#define RET_MAX_WIN         512
#define RET_WIN_MASK        (RET_MAX_WIN - 1)
#define RET_TOPK            8

/* Context modes for Layer 1 */
#define CTX_2LAG         0
#define CTX_4GRAM_SLOW   1
#define CTX_4LAG         2

/* Per-bank channel kinds (shared across L1 and L2) */
#define BK_SINGLE_A      0  /* 16 Ch A */
#define BK_PAIR_AB       1  /*  8 Ch A + 8 Ch B */
#define BK_TRIPLE_ABC    2  /*  6 Ch A + 5 Ch B + 5 Ch C */
#define BK_PAIR_ASLOW    3  /*  8 Ch A + 8 Slow / Concept */
#define BK_PAIR_AD       4  /*  8 Ch A + 8 Ch D */
#define BK_SINGLE_SLOW   5  /* 16 Slow / Concept */

/* 4-head induction sidecar constants */
#define IND_HEADS        4
#define IND_HT_SIZE      8192
#define IND_HT_MASK      (IND_HT_SIZE - 1)
#define IND_MAX_WIN      2048
#define CKPT_MAGIC       0x48445439U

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
    uint8_t  node_band[NUM_NODES];      /* 0=top(d0..4), 1=mid(d5..6), 2=fine(d7..8) */
    uint16_t node_slot[NUM_NODES];      /* 0..126 coarse, 0..383 fine */
    uint16_t node_band_slot[NUM_NODES]; /* 0..30 top, 0..95 mid, 0..383 fine */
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
        fprintf(stderr, "ERROR: band count mismatch top=%u mid=%u coarse=%u fine=%u\n",
                t_cnt, m_cnt, c_cnt, f_cnt);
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

/* ---------- Config & Unified PoolTable Structures ---------- */

typedef struct {
    /* Layer 1 (exact v5) */
    int dim;                 /* D in {256, 1024, 2048, 4096} */
    int buckets;             /* B_L1 in {1, 4, 8, 16, 32, 64} */
    int shared_trunk;        /* 0=off, 1=add always-on C=1024 L1 raw-token trunk */
    int trunk_additive;      /* 0=joint shrinkage with L1 (v5), 1=additive logit control (v6) */
    int dual_key;            /* 0=single Lag-0 C=2048, 1=dual Lag-0 C=1024 + Lag-1 C=1024 */
    int top_i8;              /* 0=int4 all d0..8, 1=int8 d0..4 + int4 d5..8 */
    int trunk_top_i8;        /* -1=follow top_i8, 0=int4, 1=int8 */
    int top_wmax;            /* Clamp magnitude for d0..4 int8 weights (default 31) */
    int ctx_mode;            /* 0=2lag, 1=4gram_slow, 2=4lag */
    int b0, b1, b2;          /* L1 bank split for C=2048 (halved for C=1024) */
    int tol;                 /* L1 Soft-AND mismatch tolerance (default 0) */
    int slow_sh;             /* L1 slow bundle decay shift (default 4) */

    /* Layer 2 (Boolean Critic + Concept Ring Buffer) */
    int l2_buckets;          /* 0=off (1-Layer v5), 1=global L2, 4/8/16/32/64=routed L2 */
    int l2_clauses;          /* C_L2 per bucket: 1024 or 2048 (default 1024) */
    int l2_dim;              /* D2 in {512, 1024, 2048} (default 1024) */
    int l2_top_i8;           /* -1=follow top_i8, 0=int4, 1=int8 d0..4 */
    int l2_b0, l2_b1, l2_b2; /* L2 bank split (-1=auto 25%/50%/25%) */
    int l2_b2_pure_concept;  /* 0: Bank 2 = L1_cur + L1_prev; 1: Bank 2 = 16 pure concept */
    int l2_tol;              /* L2 mismatch tolerance (default 0; supports 0/1/2) */
    int concept_sh;          /* Concept Ring Buffer decay shift (default 3 -> ~8-16 tok) */
    int concept_perm;        /* 0=unpermuted position-invariant concept bag, 1=cyclic rot */
    int l2_combine;          /* 0=additive logits vv_L1 + vv_L2; 1=raw vote sum before shrink */
    int l1_loss_mode;        /* 0=L1 updates on standalone q_L1, L2 on joint q_tot; 1=both joint */
    int l2_start_ep;         /* Epoch when L2 starts training & voting (default 1) */
    int l2_vmul;             /* L2 shrinkage vmul mid/fine (-1=auto 16) */
    int l2_vreg;             /* L2 shrinkage vreg (-1=auto 4) */
    int l2_vmul_top;         /* L2 shrinkage vmul top d0..4 (-1=auto follow vmul_top) */
    int l2_vmul_fine;        /* L2 shrinkage vmul fine d7..8 (-1=auto 18) */
    int l2_vreg_fine;        /* L2 shrinkage vreg fine d7..8 (-1=auto 2) */
    int l2_max_vv;           /* Clamp on |vv_L2| in additive mode (default 48) */
    int l2_k_nf0;            /* L2 !fires k_nf Bank 0 (default 6) */
    int l2_k_nf1;            /* L2 !fires k_nf Bank 1 (default 8) */
    int l2_k_nf2;            /* L2 !fires k_nf Bank 2 (default 8) */
    int l2_ta_cap0;          /* L2 lateral inhibition cap Bank 0 (default 3) */
    int l2_ta_cap1;          /* L2 lateral inhibition cap Bank 1 (default 6) */
    int l2_ta_cap2;          /* L2 lateral inhibition cap Bank 2 (default 3) */
    int l2_w_shift_delta;    /* Additive delta to w_shift for L2 (default 0) */
    int l2_ta_shift_delta;   /* Additive delta to ta_shift for L2 (default 0) */
    int l2_k_mem_cur;        /* L2 x_l1_cur/prev TA mem shift (default 2) */
    int l2_k_fgt_cur;        /* L2 x_l1_cur/prev TA fgt shift (default 2) */
    int l2_k_t2_cur;         /* L2 x_l1_cur/prev TA Type II shift (default 1) */
    int l2_k_mem_con;        /* L2 x_concept TA mem shift (default 3) */
    int l2_k_fgt_con;        /* L2 x_concept TA fgt shift (default 1) */
    int l2_k_t2_con;         /* L2 x_concept TA Type II shift (default 2) */
    int l2_concept_src;      /* 0=binarized L1 firing set, 1=L1 firing + raw token mix */
    int l2_iface;            /* 0=v6 concept bag, 1=v7/v8 Crisp Unbundled Interface */
    int l2_route;            /* 0=lag0, 1=d0..3 path, 2=v_pred, 3=ret_tok */
    size_t l2_warmup_toks;   /* Optional epoch-1 warmup tokens before L2 activates */
    int crisp_skip_lag0;     /* 0=slot4 is HV[v_pred_prev], 1=slot4 is raw HV[tok_lag0] */
    int crisp_use_ind;       /* 0=pure L1 greedy walk, 1=L1+Induction greedy walk */
    int bloom_ws;            /* Short Bloom OR window (default 8, <= 32) */
    int bloom_wl;            /* Long Bloom OR window (default 32, <= 64) */
    int bloom_k;             /* Bloom hash bits per firing clause (default 1) */

    /* Story-scoped W=512 POPCNT Conceptual Retrieval */
    int popcnt_ret;          /* 0=off, 1=enable W=512 POPCNT conceptual retrieval */
    int ret_win;             /* Retrieval window <= 512 (default 512) */
    int ret_vote;            /* 0=x_crisp features only, 1=+54B Top-8/Top-1 tree votes */
    int ret_feat_mode;       /* 0=CRISP_RET_EP uses ep_bloom[e1], 1=HV[tok[e1]][0..255] */
    int ret_thr_p;           /* Score threshold for R_pred (default 44) */
    int ret_thr_e;           /* Score threshold for R_ep (default 10) */
    int ret_thr_j;           /* Score threshold for R_joint (default 50) */
    int ret_reg;             /* Bayesian shrinkage reg for Top-8 POPCNT vote (default 16) */
    int ret_shift;           /* Extra shift on POPCNT pointer weight gate (default 5) */
    int ret_max_vv;          /* Clamp on |vv_ret| (default 32) */

    /* Blackboard-Native Open-Slot Entity Integration (HD-TM v9) */
    int bb_native;           /* 0=off (exact v8), 1=StreamEntityBB into L2 x_crisp */
    int bb_vote;             /* 0=L2 features only, 1=+504B context-gated BB copy/suppress pointers */
    int bb_shift;            /* Extra shift on BB pointer weight gate (default 3) */
    int bb_max_vv;           /* Clamp on |vv_bb| (default 40) */

    /* Shared readout, induction & optimization schedule */
    int sig_mode;            /* 1=SIG_LUT_12 */
    int vmul;                /* L1 mid vmul (default 16) */
    int vreg;                /* L1 vreg (default 4) */
    int vmul_top;            /* L1 top d0..4 vmul (<=0 uses vmul; default 8 when top_i8=1) */
    int vreg_top;            /* L1 top d0..4 vreg (<0 uses vreg) */
    int vmul_fine;           /* L1 fine d7..8 vmul (default 18) */
    int vreg_fine;           /* L1 fine d7..8 vreg (default 2) */
    int q_gate;              /* 1=calibrated Q12 |y-q| gate */
    int induct;              /* 1=enable 4-head bitwise induction (+36 B) */
    int ind_win;             /* Ring buffer window (default 1024) */
    int ind_shift;           /* Extra shift on induction wh gate (default 5) */
    int k_mem_crisp;         /* L1 crisp TA mem shift (default 1) */
    int k_fgt_crisp;         /* L1 crisp TA fgt shift (default 2) */
    int k_t2_crisp;          /* L1 crisp TA Type II shift (default 1) */
    int k_mem_slow;          /* L1 slow TA mem shift (default 3) */
    int k_fgt_slow;          /* L1 slow TA fgt shift (default 1) */
    int k_t2_slow;           /* L1 slow TA Type II shift (default 2) */
    int k_nf0, k_nf1, k_nf2; /* L1 routed !fires k_nf */
    int trunk_k_nf0, trunk_k_nf1, trunk_k_nf2;
    int w_shift;             /* Outer gate shift (default 0 for B>=16) */
    int top_w_shift_delta;   /* Delta to w_shift on d0..4 when top_i8=1 (default -1) */
    int trunk_w_shift_delta; /* Delta to w_shift on L1 shared trunk (default 1) */
    int ta_shift;            /* Extra TA shift (default 0 for B>=16) */
    int trunk_ta_shift_delta;/* Delta to ta_shift on L1 shared trunk (default 1) */
    int w_anneal;            /* 1: increment w_shift each epoch */
    int ta_anneal;           /* 1: increment ta_shift each epoch */
    int max_w_shift;         /* Cap on annealed w_shift (default 5) */
    int max_ta_shift;        /* Cap on annealed ta_shift (default 7) */
    int ta_cap0, ta_cap1, ta_cap2;
    int half_cap_scale;      /* 1: ceil(cap/2) for C=1024 pools */
    int eos_id;              /* Story reset token ID (default 2) */
    int epochs;
    int start_epoch;
    size_t train_tokens;
    uint64_t seed;
    int eval_untrained;
    int bench_decode_k;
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
    int C_fine;
    int b0, b1, b2;
    int bank_kind[3];
    int top_i8;
    int role;        /* 0=L1 routed, 1=L1 trunk, 2=L2 critic */
    int sentinel_idx;
    int k_nf[3];
    int ta_cap[3];
    int k_mem_hi, k_fgt_hi, k_t2_hi; /* Crisp / L1_cur channel rates */
    int k_mem_lo, k_fgt_lo, k_t2_lo; /* Slow / Concept channel rates */

    /* Deterministic sparse clause coverage (not learned) */
    uint16_t  *clause_idx;  /* [num_buckets * C * CLAUSE_L] */
    uint16_t  *crisp_mask;  /* [num_buckets * C] */
    uint8_t   *clause_bank; /* [num_buckets * C] */

    /* Learned parameters (strictly accounted in model_total_bytes) */
    int8_t    *ta_pos;      /* [num_buckets * C * CLAUSE_L] */
    int8_t    *ta_neg;      /* [num_buckets * C * CLAUSE_L] */
    uint8_t   *w_coarse;    /* top_i8==0: [num_buckets * NUM_COARSE * (C / 2)] */
    int8_t    *w_top;       /* top_i8==1: [num_buckets * NUM_TOP    * C] */
    uint8_t   *w_mid;       /* top_i8==1: [num_buckets * NUM_MID    * (C / 2)] */
    uint8_t   *w_fine;      /* [num_buckets * NUM_FINE * (C_fine / 2)] */

    /* Derived active-literal caches synced strictly with ta_pos / ta_neg */
    uint16_t  *inc_pos;     /* [num_buckets * C] */
    uint16_t  *inc_neg;     /* [num_buckets * C] */
    uint16_t  *pre4;        /* [num_buckets * C * 4] contiguous */
    ClauseAct *act;         /* [num_buckets * C] */
} PoolTable;

typedef struct {
    int D;
    int B;
    int shared_trunk;
    int dual_key;
    int top_i8;
    int trunk_top_i8;
    int top_wmax;
    int use_slow;
    int l2_buckets;
    int l2_clauses;
    int l2_dim;
    int l2_top_i8;
    int l2_iface;
    int l2_route;
    int popcnt_ret;
    int ret_win;
    int ret_vote;
    int bb_native;
    int bb_vote;
    int induct;
    int ind_win;
    uint32_t ind_wmask;

    /* Read-only train-frequency routing tables & fast LUTs */
    uint16_t tok_rank[VOCAB_SIZE];
    uint8_t  tok_bucket[VOCAB_SIZE];    /* tok_rank[v] % B */
    uint8_t  tok_l2_bucket[VOCAB_SIZE]; /* tok_rank[v] % B_L2 */
    uint8_t  tok_d02[VOCAB_SIZE];       /* 3-bit SemFreq d0..2 subtree id */
    uint32_t hv_lo32[VOCAB_SIZE];       /* Packed low 32 bits of hv_bit0[v] */

    /* Deterministic startup hypervector tables (RAM only, 0 learned bytes) */
    uint8_t *hv_bit0;
    uint8_t *hv_bit1;
    uint8_t *hv_bit2;
    uint8_t *hv_bit3;
    int8_t  *hv_sgn;

    /* Deterministic L1-clause -> D2 bipolar basis (RAM only, 0 learned bytes) */
    int8_t  *l1_hv_sgn; /* [L1_HV_BASIS * l2_dim], values +1 / -1 */

    /* Layer 1 pools */
    PoolTable trunk;    /* Active iff shared_trunk == 1 */
    PoolTable table_a;  /* Always active (Lag-0 router) */
    PoolTable table_b;  /* Active iff dual_key == 1 (Lag-1 router) */

    /* Layer 2 pool */
    PoolTable layer2;   /* Active iff l2_buckets > 0 */

    /* Shared 4-head induction gate weights: 36 B [0..64] */
    int8_t wh[IND_HEADS][TREE_DEPTH];

    /* POPCNT Conceptual Retrieval pointer weights: 54 B [0..64] when ret_vote==1 */
    int8_t ret_wh[RET_HEADS][TREE_DEPTH];
    int8_t ret_top1_wh[RET_HEADS][TREE_DEPTH];

    /* Blackboard-Native Context-Gated Copy/Suppression Pointer Weights: 504 B when bb_native && bb_vote */
    int8_t bb_wh[BB_HEADS][BB_CTX_BUCKETS][TREE_DEPTH];

    /* Runtime Layer 1 context state (everything from tok_lag0 onward is snapshotted in CtxSnap!) */
    uint16_t tok_lag0, tok_lag1, tok_lag2, tok_lag3;
    StreamEntityBB sbb;
    int16_t  acc_slow[MAX_DIM] __attribute__((aligned(32)));
    uint8_t  x_slow[ROW_STRIDE] __attribute__((aligned(32)));
    int      rot_slow;

    /* Runtime Layer 2 concept state (RAM only, reset on eos_id) */
    uint8_t  x_l1_cur[L2_ROW_STRIDE]  __attribute__((aligned(32)));
    uint8_t  x_l1_prev[L2_ROW_STRIDE] __attribute__((aligned(32)));
    int16_t  acc_concept[L2_MAX_DIM]  __attribute__((aligned(32)));
    uint8_t  x_concept[L2_ROW_STRIDE] __attribute__((aligned(32)));
    int      rot_concept;

    /* Runtime Layer 2 Crisp Unbundled Interface state (RAM only, 0 learned bytes) */
    uint8_t  x_crisp[CRISP_ROW_STRIDE] __attribute__((aligned(32)));
    uint16_t v_pred_prev;
    int      bloom_s_pos;
    int      bloom_l_pos;
    int      bloom_s_ones;
    int      bloom_l_ones;
    uint64_t bloom_s_bits[4];
    uint16_t bloom_s_cnt[CRISP_BLOOM_S_LEN];
    uint16_t bloom_l_cnt[CRISP_BLOOM_L_LEN];
    uint8_t  bloom_s_len[BLOOM_MAX_WIN_S];
    uint8_t  bloom_l_len[BLOOM_MAX_WIN_L];
    uint16_t bloom_s_ids[BLOOM_MAX_WIN_S][BLOOM_MAX_FIRES];
    uint16_t bloom_l_ids[BLOOM_MAX_WIN_L][BLOOM_MAX_FIRES];

    /* Runtime story-scoped W=512 POPCNT Conceptual Retrieval ring (0 learned bytes) */
    uint32_t ret_total;
    int      ret_pos;
    uint64_t ret_pred_sig[RET_MAX_WIN]     __attribute__((aligned(32)));
    uint64_t ret_cls_sig[RET_MAX_WIN]      __attribute__((aligned(32)));
    uint64_t ret_ep_bloom[RET_MAX_WIN][4]  __attribute__((aligned(32)));
    uint16_t ret_tok[RET_MAX_WIN];
    uint16_t ret_ep_pop[RET_MAX_WIN];
    uint8_t  ret_cls_pop[RET_MAX_WIN];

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
} HDModel;

/* ---------- Weight Step & Sigmoid Helpers ---------- */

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

/* ---------- Active-Literal Cache Management ---------- */

static inline void rebuild_act_lit(PoolTable *pt, size_t gid) {
    uint32_t ip = (uint32_t)pt->inc_pos[gid];
    uint32_t in = (uint32_t)pt->inc_neg[gid];
    uint32_t active = ip | in;
    int kind = pt->bank_kind[pt->clause_bank[gid]];
    const uint16_t *cidx = pt->clause_idx + gid * CLAUSE_L;
    uint16_t *p4 = pt->pre4 + gid * 4ULL;
    ClauseAct *ca = &pt->act[gid];
    uint16_t pad = (uint16_t)(pt->sentinel_idx << 1);

    if (kind == BK_SINGLE_A || kind == BK_SINGLE_SLOW) {
        int ka = 0;
        while (active) {
            int l = __builtin_ctz(active);
            active &= active - 1U;
            uint16_t bit_idx = cidx[l];
            uint16_t want = (uint16_t)((ip >> l) & 1U);
            ca->act_a[ka++] = (uint16_t)((bit_idx << 1) | want);
        }
        ca->n_act_a = (uint8_t)ka;
        ca->n_act_b = 0U;
        ca->n_act_c = 0U;
        for (int j = 0; j < 4; j++) p4[j] = (j < ka) ? ca->act_a[j] : pad;
    } else if (kind == BK_TRIPLE_ABC) {
        int ka = 0, kb = 0, kc = 0;
        uint32_t m_a = active & 0x003FU;
        uint32_t m_b = (active >> 6) & 0x001FU;
        uint32_t m_c = (active >> 11) & 0x001FU;
        while (m_a) {
            int l = __builtin_ctz(m_a);
            m_a &= m_a - 1U;
            uint16_t bit_idx = cidx[l];
            uint16_t want = (uint16_t)((ip >> l) & 1U);
            ca->act_a[ka++] = (uint16_t)((bit_idx << 1) | want);
        }
        while (m_b) {
            int h = __builtin_ctz(m_b);
            m_b &= m_b - 1U;
            int l = h + 6;
            uint16_t bit_idx = cidx[l];
            uint16_t want = (uint16_t)((ip >> l) & 1U);
            ca->act_b[kb++] = (uint16_t)((bit_idx << 1) | want);
        }
        while (m_c) {
            int h = __builtin_ctz(m_c);
            m_c &= m_c - 1U;
            int l = h + 11;
            uint16_t bit_idx = cidx[l];
            uint16_t want = (uint16_t)((ip >> l) & 1U);
            ca->act_c[kc++] = (uint16_t)((bit_idx << 1) | want);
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
            uint16_t bit_idx = cidx[l];
            uint16_t want = (uint16_t)((ip >> l) & 1U);
            ca->act_a[ka++] = (uint16_t)((bit_idx << 1) | want);
        }
        while (act_hi) {
            int h = __builtin_ctz(act_hi);
            act_hi &= act_hi - 1U;
            int l = h + 8;
            uint16_t bit_idx = cidx[l];
            uint16_t want = (uint16_t)((ip >> l) & 1U);
            ca->act_b[kb++] = (uint16_t)((bit_idx << 1) | want);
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

static void rebuild_pool_caches(PoolTable *pt) {
    size_t total = (size_t)pt->num_buckets * (size_t)pt->C;
    for (size_t gid = 0; gid < total; gid++) {
        const int8_t *tp = pt->ta_pos + gid * CLAUSE_L;
        const int8_t *tn = pt->ta_neg + gid * CLAUSE_L;
        uint16_t ip = 0U, in = 0U;
        for (int l = 0; l < CLAUSE_L; l++) {
            if (tp[l] >= 0) ip |= (uint16_t)(1U << l);
            if (tn[l] >= 0) in |= (uint16_t)(1U << l);
        }
        pt->inc_pos[gid] = ip;
        pt->inc_neg[gid] = in;
        rebuild_act_lit(pt, gid);
    }
}

static void rebuild_all_caches(HDModel *m) {
    if (m->shared_trunk) rebuild_pool_caches(&m->trunk);
    rebuild_pool_caches(&m->table_a);
    if (m->dual_key)     rebuild_pool_caches(&m->table_b);
    if (m->l2_buckets > 0) rebuild_pool_caches(&m->layer2);
}

/* ---------- Footprint Accounting ---------- */

static size_t pool_ta_bytes(const PoolTable *pt) {
    return (size_t)pt->num_buckets * (size_t)pt->C * CLAUSE_L * 2ULL;
}

static size_t pool_w_top_bytes(const PoolTable *pt) {
    return pt->top_i8 ? ((size_t)pt->num_buckets * (size_t)NUM_TOP * (size_t)pt->C) : 0ULL;
}

static size_t pool_w_mid_bytes(const PoolTable *pt) {
    return pt->top_i8
        ? ((size_t)pt->num_buckets * (size_t)NUM_MID * (size_t)(pt->C / 2))
        : ((size_t)pt->num_buckets * (size_t)NUM_COARSE * (size_t)(pt->C / 2));
}

static size_t pool_w_coarse_bytes(const PoolTable *pt) {
    return pool_w_top_bytes(pt) + pool_w_mid_bytes(pt);
}

static size_t pool_w_fine_bytes(const PoolTable *pt) {
    return (size_t)pt->num_buckets * (size_t)NUM_FINE * (size_t)(pt->C_fine / 2);
}

static size_t pool_total_bytes(const PoolTable *pt) {
    return pool_ta_bytes(pt) + pool_w_coarse_bytes(pt) + pool_w_fine_bytes(pt);
}

static size_t model_l1_bytes(const HDModel *m) {
    size_t s = pool_total_bytes(&m->table_a);
    if (m->dual_key)     s += pool_total_bytes(&m->table_b);
    if (m->shared_trunk) s += pool_total_bytes(&m->trunk);
    return s;
}

static size_t model_l2_bytes(const HDModel *m) {
    return (m->l2_buckets > 0) ? pool_total_bytes(&m->layer2) : 0ULL;
}

static size_t model_induct_bytes(const HDModel *m) {
    return m->induct ? (size_t)(IND_HEADS * TREE_DEPTH) : 0ULL;
}

static size_t model_ret_bytes(const HDModel *m) {
    return (m->popcnt_ret && m->ret_vote) ? (size_t)(2 * RET_HEADS * TREE_DEPTH) : 0ULL;
}

static size_t model_bb_bytes(const HDModel *m) {
    return (m->bb_native && m->bb_vote) ? (size_t)(BB_HEADS * BB_CTX_BUCKETS * TREE_DEPTH) : 0ULL;
}

static size_t model_total_bytes(const HDModel *m) {
    return model_l1_bytes(m) + model_l2_bytes(m) + model_induct_bytes(m) + model_ret_bytes(m) + model_bb_bytes(m);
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

static void sample_distinct_range(uint16_t *dst, int n, uint32_t offset, uint32_t span_mask, uint64_t *st) {
    for (int l = 0; l < n; l++) {
        uint16_t cand;
        for (;;) {
            cand = (uint16_t)(offset + (splitmix64_next(st) & span_mask));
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
}

static void pool_init(
    PoolTable *pt,
    int num_buckets,
    int C,
    int C_fine,
    int b0,
    int b1,
    int b2,
    const int bank_kind[3],
    int top_i8,
    int role,
    int sentinel_idx,
    const int k_nf[3],
    const int ta_cap[3],
    int k_mem_hi, int k_fgt_hi, int k_t2_hi,
    int k_mem_lo, int k_fgt_lo, int k_t2_lo,
    uint32_t dmask,
    uint64_t *cov_st
) {
    memset(pt, 0, sizeof(*pt));
    pt->num_buckets = num_buckets;
    pt->C = C;
    pt->C_fine = C_fine;
    pt->b0 = b0;
    pt->b1 = b1;
    pt->b2 = b2;
    pt->top_i8 = top_i8;
    pt->role = role;
    pt->sentinel_idx = sentinel_idx;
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
            if (kind == BK_SINGLE_A) {
                sample_distinct(cidx, CLAUSE_L, dmask, cov_st);
                pt->crisp_mask[gid] = 0xFFFFU;
            } else if (kind == BK_SINGLE_SLOW) {
                sample_distinct(cidx, CLAUSE_L, dmask, cov_st);
                pt->crisp_mask[gid] = 0x0000U;
            } else if (kind == BK_TRIPLE_ABC) {
                sample_distinct(cidx,      6, dmask, cov_st);
                sample_distinct(cidx + 6,  5, dmask, cov_st);
                sample_distinct(cidx + 11, 5, dmask, cov_st);
                /* In L2, channel C (bits 11..15) is x_concept (slow channel) */
                pt->crisp_mask[gid] = (role == 2) ? 0x07FFU : 0xFFFFU;
            } else {
                sample_distinct(cidx,     8, dmask, cov_st);
                sample_distinct(cidx + 8, 8, dmask, cov_st);
                pt->crisp_mask[gid] = (kind == BK_PAIR_ASLOW) ? 0x00FFU : 0xFFFFU;
            }
        }
    }

    memset(pt->ta_pos, (int)(int8_t)-1, tot_c * CLAUSE_L);
    memset(pt->ta_neg, (int)(int8_t)-1, tot_c * CLAUSE_L);
    for (size_t gid = 0; gid < tot_c; gid++) {
        rebuild_act_lit(pt, gid);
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

static void model_init(HDModel *m, const Config *cfg, const SemFreqTree *tr, const uint16_t tok_rank[VOCAB_SIZE]) {
    int D = cfg->dim;
    int B = cfg->buckets;

    m->D = D;
    m->B = B;
    m->shared_trunk = cfg->shared_trunk;
    m->dual_key = cfg->dual_key;
    m->top_i8 = cfg->top_i8;
    m->trunk_top_i8 = (cfg->trunk_top_i8 >= 0) ? cfg->trunk_top_i8 : cfg->top_i8;
    m->top_wmax = cfg->top_wmax;
    m->l2_buckets = cfg->l2_buckets;
    m->l2_clauses = cfg->l2_clauses;
    m->l2_dim = cfg->l2_dim;
    m->l2_top_i8 = (cfg->l2_top_i8 >= 0) ? cfg->l2_top_i8 : cfg->top_i8;
    m->l2_iface = cfg->l2_iface;
    m->l2_route = cfg->l2_route;
    m->popcnt_ret = cfg->popcnt_ret;
    m->ret_win = cfg->ret_win;
    m->ret_vote = cfg->ret_vote;
    m->bb_native = cfg->bb_native;
    m->bb_vote = cfg->bb_vote;
    m->induct = cfg->induct;
    m->ind_win = cfg->ind_win;
    m->ind_wmask = (uint32_t)(cfg->ind_win - 1);

    int l1_bkind[3];
    if (cfg->ctx_mode == CTX_2LAG) {
        l1_bkind[0] = BK_SINGLE_A;
        l1_bkind[1] = BK_PAIR_AB;
        l1_bkind[2] = BK_PAIR_AB;
        m->use_slow = 0;
    } else if (cfg->ctx_mode == CTX_4GRAM_SLOW) {
        l1_bkind[0] = BK_PAIR_AB;
        l1_bkind[1] = BK_TRIPLE_ABC;
        l1_bkind[2] = BK_PAIR_ASLOW;
        m->use_slow = (cfg->b2 > 0) ? 1 : 0;
    } else {
        l1_bkind[0] = BK_PAIR_AB;
        l1_bkind[1] = BK_TRIPLE_ABC;
        l1_bkind[2] = BK_PAIR_AD;
        m->use_slow = 0;
    }

    for (int v = 0; v < VOCAB_SIZE; v++) {
        m->tok_rank[v] = tok_rank[v];
        m->tok_bucket[v] = (uint8_t)(tok_rank[v] % (uint32_t)B);
        m->tok_l2_bucket[v] = (cfg->l2_buckets > 0) ? (uint8_t)(tok_rank[v] % (uint32_t)cfg->l2_buckets) : 0U;
        m->tok_d02[v] = (uint8_t)((tr->path_bits[v][0] << 2) | (tr->path_bits[v][1] << 1) | tr->path_bits[v][2]);
    }

    m->hv_bit0 = (uint8_t *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * ROW_STRIDE);
    m->hv_bit1 = (uint8_t *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * ROW_STRIDE);
    m->hv_bit2 = (uint8_t *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * ROW_STRIDE);
    m->hv_bit3 = (uint8_t *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * ROW_STRIDE);
    m->hv_sgn  = (int8_t  *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * (size_t)D);

    /* Deterministic D-bit token hypervectors via SplitMix64 */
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
            if (w == 0) m->hv_lo32[v] = (uint32_t)(bits & 0xFFFFFFFFULL);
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

    /* Deterministic L1 firing-ID -> D2 bipolar basis (0 learned bytes) */
    if (cfg->l2_buckets > 0) {
        int D2 = cfg->l2_dim;
        int w2 = D2 >> 6;
        m->l1_hv_sgn = (int8_t *)alloc_aligned_zero(32, (size_t)L1_HV_BASIS * (size_t)D2);
        uint64_t l2hv_st = cfg->seed ^ 0x6A09E667F3BCC908ULL;
        for (int r = 0; r < L1_HV_BASIS; r++) {
            int8_t *dst = m->l1_hv_sgn + (size_t)r * (size_t)D2;
            for (int w = 0; w < w2; w++) {
                uint64_t bits = splitmix64_next(&l2hv_st);
                for (int b = 0; b < 64; b++) {
                    dst[(w << 6) + b] = ((bits >> b) & 1ULL) ? (int8_t)1 : (int8_t)-1;
                }
            }
        }
    }

    uint64_t cov_st = cfg->seed ^ 0x3C6EF372FE94F82BULL;
    uint32_t dmask = (uint32_t)(D - 1);

    int knf_r[3] = {cfg->k_nf0, cfg->k_nf1, cfg->k_nf2};
    int cap_full[3] = {cfg->ta_cap0, cfg->ta_cap1, cfg->ta_cap2};
    int cap_half[3] = {
        scale_half_cap(cfg->ta_cap0, cfg->half_cap_scale),
        scale_half_cap(cfg->ta_cap1, cfg->half_cap_scale),
        scale_half_cap(cfg->ta_cap2, cfg->half_cap_scale)
    };

    if (!cfg->dual_key) {
        pool_init(&m->table_a, B, C_FULL, C_FINE_FULL,
                  cfg->b0, cfg->b1, cfg->b2, l1_bkind,
                  cfg->top_i8, 0, SENTINEL_IDX, knf_r, cap_full,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  cfg->k_mem_slow,  cfg->k_fgt_slow,  cfg->k_t2_slow,
                  dmask, &cov_st);
    } else {
        int hb0 = cfg->b0 / 2;
        int hb1 = cfg->b1 / 2;
        int hb2 = C_HALF - hb0 - hb1;
        pool_init(&m->table_a, B, C_HALF, C_FINE_HALF,
                  hb0, hb1, hb2, l1_bkind,
                  cfg->top_i8, 0, SENTINEL_IDX, knf_r, cap_half,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  cfg->k_mem_slow,  cfg->k_fgt_slow,  cfg->k_t2_slow,
                  dmask, &cov_st);
        pool_init(&m->table_b, B, C_HALF, C_FINE_HALF,
                  hb0, hb1, hb2, l1_bkind,
                  cfg->top_i8, 0, SENTINEL_IDX, knf_r, cap_half,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  cfg->k_mem_slow,  cfg->k_fgt_slow,  cfg->k_t2_slow,
                  dmask, &cov_st);
    }

    if (cfg->shared_trunk) {
        int tb0 = cfg->b0 / 2;
        int tb1 = cfg->b1 / 2;
        int tb2 = C_HALF - tb0 - tb1;
        int knf_t[3] = {
            (cfg->trunk_k_nf0 >= 0) ? cfg->trunk_k_nf0 : cfg->k_nf0,
            (cfg->trunk_k_nf1 >= 0) ? cfg->trunk_k_nf1 : cfg->k_nf1,
            (cfg->trunk_k_nf2 >= 0) ? cfg->trunk_k_nf2 : cfg->k_nf2
        };
        uint64_t trunk_cov = cfg->seed ^ 0x9E3779B97F4A7C15ULL ^ 0xD1B54A32D192ED03ULL;
        pool_init(&m->trunk, 1, C_HALF, C_FINE_HALF,
                  tb0, tb1, tb2, l1_bkind,
                  m->trunk_top_i8, 1, SENTINEL_IDX, knf_t, cap_half,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  cfg->k_mem_slow,  cfg->k_fgt_slow,  cfg->k_t2_slow,
                  dmask, &trunk_cov);
    }

    if (cfg->l2_buckets > 0) {
        int C2 = cfg->l2_clauses;
        int C2_fine = C2 / 4;
        int lb0 = (cfg->l2_b0 >= 0) ? cfg->l2_b0 : (C2 / 4);
        int lb1 = (cfg->l2_b1 >= 0) ? cfg->l2_b1 : (C2 / 2);
        int lb2 = (cfg->l2_b2 >= 0) ? cfg->l2_b2 : (C2 - lb0 - lb1);
        int knf_2[3] = {cfg->l2_k_nf0, cfg->l2_k_nf1, cfg->l2_k_nf2};
        int cap_2[3] = {cfg->l2_ta_cap0, cfg->l2_ta_cap1, cfg->l2_ta_cap2};
        uint64_t l2_cov = cfg->seed ^ 0xBB67AE8584CAA73BULL;

        if (cfg->l2_iface == 1) {
            int l2_bkind[3] = {BK_SINGLE_A, BK_SINGLE_A, BK_SINGLE_A};
            pool_init(&m->layer2, cfg->l2_buckets, C2, C2_fine,
                      lb0, lb1, lb2, l2_bkind,
                      m->l2_top_i8, 2, CRISP_SENTINEL, knf_2, cap_2,
                      cfg->l2_k_mem_cur, cfg->l2_k_fgt_cur, cfg->l2_k_t2_cur,
                      cfg->l2_k_mem_cur, cfg->l2_k_fgt_cur, cfg->l2_k_t2_cur,
                      255U, &l2_cov);
            /* Overwrite with structured zero-noise sub-range coverage over x_crisp */
            uint64_t crisp_cov = cfg->seed ^ 0x510E527FADE682D1ULL;
            int b0_end = lb0;
            int b1_end = lb0 + lb1;
            for (int b = 0; b < cfg->l2_buckets; b++) {
                size_t base = (size_t)b * (size_t)C2;
                for (int c = 0; c < C2; c++) {
                    size_t gid = base + (size_t)c;
                    uint16_t *cidx = m->layer2.clause_idx + gid * CLAUSE_L;
                    if (!cfg->popcnt_ret) {
                        if (c < b0_end) {
                            /* Bank 0 (coarse + fine): 6 therm + 5 HV[v_pred] + 5 bloom_s(W=8) */
                            sample_distinct_range(cidx,      6, CRISP_THERM_OFF,   CRISP_THERM_LEN - 1U,   &crisp_cov);
                            sample_distinct_range(cidx + 6,  5, CRISP_PRED_OFF,    CRISP_PRED_LEN - 1U,    &crisp_cov);
                            sample_distinct_range(cidx + 11, 5, CRISP_BLOOM_S_OFF, CRISP_BLOOM_S_LEN - 1U, &crisp_cov);
                        } else if (c < b1_end) {
                            /* Bank 1 (coarse): 4 therm + 6 bloom_s + 6 HV[v_pred] (even) or slot4 (odd) */
                            sample_distinct_range(cidx,      4, CRISP_THERM_OFF,   CRISP_THERM_LEN - 1U,   &crisp_cov);
                            sample_distinct_range(cidx + 4,  6, CRISP_BLOOM_S_OFF, CRISP_BLOOM_S_LEN - 1U, &crisp_cov);
                            uint32_t hv_off = ((c & 1) == 0) ? CRISP_PRED_OFF : CRISP_SLOT4_OFF;
                            sample_distinct_range(cidx + 10, 6, hv_off,            CRISP_PRED_LEN - 1U,    &crisp_cov);
                        } else {
                            /* Bank 2 (coarse): 4 therm + 6 bloom_s(W=8) + 6 bloom_l(W=32) */
                            sample_distinct_range(cidx,      4, CRISP_THERM_OFF,   CRISP_THERM_LEN - 1U,   &crisp_cov);
                            sample_distinct_range(cidx + 4,  6, CRISP_BLOOM_S_OFF, CRISP_BLOOM_S_LEN - 1U, &crisp_cov);
                            sample_distinct_range(cidx + 10, 6, CRISP_BLOOM_L_OFF, CRISP_BLOOM_L_LEN - 1U, &crisp_cov);
                        }
                    } else if (cfg->bb_native) {
                        if (c < b0_end) {
                            int tm = c % 3;
                            if (tm == 0) {
                                /* Bank 0 (coarse+fine) 1/3: L1 therm + HV[v_pred] + bloom_s */
                                sample_distinct_range(cidx,      5, CRISP_THERM_OFF,    CRISP_THERM_LEN - 1U,    &crisp_cov);
                                sample_distinct_range(cidx + 5,  5, CRISP_PRED_OFF,     CRISP_PRED_LEN - 1U,     &crisp_cov);
                                sample_distinct_range(cidx + 10, 6, CRISP_BLOOM_S_OFF,  CRISP_BLOOM_S_LEN - 1U,  &crisp_cov);
                            } else if (tm == 1) {
                                /* Bank 0 (coarse+fine) 1/3: L1 therm + HV[v_pred] + HV[v_ret] + ret_meta */
                                sample_distinct_range(cidx,      4, CRISP_THERM_OFF,    CRISP_THERM_LEN - 1U,    &crisp_cov);
                                sample_distinct_range(cidx + 4,  4, CRISP_PRED_OFF,     CRISP_PRED_LEN - 1U,     &crisp_cov);
                                sample_distinct_range(cidx + 8,  5, CRISP_RET_TOK_OFF,  CRISP_RET_TOK_LEN - 1U,  &crisp_cov);
                                sample_distinct_range(cidx + 13, 3, CRISP_RET_META_OFF, CRISP_RET_META_LEN - 1U, &crisp_cov);
                            } else {
                                /* Bank 0 (coarse+fine) 1/3: Blackboard-Native (BB_META + HV[v_pred] + HV[BB_PRIM] + HV[BB_REC/ROLE]) */
                                sample_distinct_range(cidx,      4, CRISP_BB_META_OFF,  CRISP_BB_META_LEN - 1U,  &crisp_cov);
                                sample_distinct_range(cidx + 4,  4, CRISP_PRED_OFF,     CRISP_PRED_LEN - 1U,     &crisp_cov);
                                sample_distinct_range(cidx + 8,  4, CRISP_BB_PRIM_OFF,  CRISP_BB_PRIM_LEN - 1U,  &crisp_cov);
                                uint32_t boff = ((c & 1) == 0) ? CRISP_BB_REC_OFF : CRISP_BB_ROLE_OFF;
                                sample_distinct_range(cidx + 12, 4, boff,               CRISP_BB_REC_LEN - 1U,   &crisp_cov);
                            }
                        } else if (c < b1_end) {
                            int qm = c & 3;
                            if (qm == 0) {
                                sample_distinct_range(cidx,      4, CRISP_THERM_OFF,    CRISP_THERM_LEN - 1U,    &crisp_cov);
                                sample_distinct_range(cidx + 4,  6, CRISP_BLOOM_S_OFF,  CRISP_BLOOM_S_LEN - 1U,  &crisp_cov);
                                sample_distinct_range(cidx + 10, 6, CRISP_PRED_OFF,     CRISP_PRED_LEN - 1U,     &crisp_cov);
                            } else if (qm == 1) {
                                sample_distinct_range(cidx,      4, CRISP_THERM_OFF,    CRISP_THERM_LEN - 1U,    &crisp_cov);
                                sample_distinct_range(cidx + 4,  6, CRISP_BLOOM_S_OFF,  CRISP_BLOOM_S_LEN - 1U,  &crisp_cov);
                                sample_distinct_range(cidx + 10, 6, CRISP_SLOT4_OFF,    CRISP_SLOT4_LEN - 1U,    &crisp_cov);
                            } else if (qm == 2) {
                                sample_distinct_range(cidx,      4, CRISP_THERM_OFF,    CRISP_THERM_LEN - 1U,    &crisp_cov);
                                sample_distinct_range(cidx + 4,  4, CRISP_RET_META_OFF, CRISP_RET_META_LEN - 1U, &crisp_cov);
                                sample_distinct_range(cidx + 8,  8, CRISP_RET_TOK_OFF,  CRISP_RET_TOK_LEN - 1U,  &crisp_cov);
                            } else {
                                /* Bank 1 1/4: Dedicated Blackboard-Native Entity/Gender/Grounding Critic! */
                                sample_distinct_range(cidx,      5, CRISP_BB_META_OFF,  CRISP_BB_META_LEN - 1U,  &crisp_cov);
                                sample_distinct_range(cidx + 5,  4, CRISP_PRED_OFF,     CRISP_PRED_LEN - 1U,     &crisp_cov);
                                sample_distinct_range(cidx + 9,  4, CRISP_BB_PRIM_OFF,  CRISP_BB_PRIM_LEN - 1U,  &crisp_cov);
                                uint32_t boff = (((c >> 2) & 1) == 0) ? CRISP_BB_REC_OFF : CRISP_BB_ROLE_OFF;
                                sample_distinct_range(cidx + 13, 3, boff,               CRISP_BB_REC_LEN - 1U,   &crisp_cov);
                            }
                        } else {
                            if ((c & 1) == 0) {
                                /* Bank 2 even: 4 therm + 6 bloom_l(W=32) + 6 ret_ep(W=512) */
                                sample_distinct_range(cidx,      4, CRISP_THERM_OFF,    CRISP_THERM_LEN - 1U,    &crisp_cov);
                                sample_distinct_range(cidx + 4,  6, CRISP_BLOOM_L_OFF,  CRISP_BLOOM_L_LEN - 1U,  &crisp_cov);
                                sample_distinct_range(cidx + 10, 6, CRISP_RET_EP_OFF,   CRISP_RET_EP_LEN - 1U,   &crisp_cov);
                            } else {
                                /* Bank 2 odd: Blackboard-Native long-range narrative entity state! */
                                sample_distinct_range(cidx,      4, CRISP_BB_META_OFF,  CRISP_BB_META_LEN - 1U,  &crisp_cov);
                                sample_distinct_range(cidx + 4,  6, CRISP_BLOOM_S_OFF,  CRISP_BLOOM_S_LEN - 1U,  &crisp_cov);
                                sample_distinct_range(cidx + 10, 6, CRISP_BB_PRIM_OFF,  CRISP_BB_PRIM_LEN - 1U,  &crisp_cov);
                            }
                        }
                    } else {
                        if (c < b0_end) {
                            if ((c & 1) == 0) {
                                /* Bank 0 even (coarse+fine): 5 therm + 5 HV[v_pred] + 6 bloom_s */
                                sample_distinct_range(cidx,      5, CRISP_THERM_OFF,    CRISP_THERM_LEN - 1U,    &crisp_cov);
                                sample_distinct_range(cidx + 5,  5, CRISP_PRED_OFF,     CRISP_PRED_LEN - 1U,     &crisp_cov);
                                sample_distinct_range(cidx + 10, 6, CRISP_BLOOM_S_OFF,  CRISP_BLOOM_S_LEN - 1U,  &crisp_cov);
                            } else {
                                /* Bank 0 odd (coarse+fine): 4 therm + 4 HV[v_pred] + 5 HV[v_ret] + 3 ret_meta */
                                sample_distinct_range(cidx,      4, CRISP_THERM_OFF,    CRISP_THERM_LEN - 1U,    &crisp_cov);
                                sample_distinct_range(cidx + 4,  4, CRISP_PRED_OFF,     CRISP_PRED_LEN - 1U,     &crisp_cov);
                                sample_distinct_range(cidx + 8,  5, CRISP_RET_TOK_OFF,  CRISP_RET_TOK_LEN - 1U,  &crisp_cov);
                                sample_distinct_range(cidx + 13, 3, CRISP_RET_META_OFF, CRISP_RET_META_LEN - 1U, &crisp_cov);
                            }
                        } else if (c < b1_end) {
                            int qm = c & 3;
                            if (qm == 0) {
                                sample_distinct_range(cidx,      4, CRISP_THERM_OFF,    CRISP_THERM_LEN - 1U,    &crisp_cov);
                                sample_distinct_range(cidx + 4,  6, CRISP_BLOOM_S_OFF,  CRISP_BLOOM_S_LEN - 1U,  &crisp_cov);
                                sample_distinct_range(cidx + 10, 6, CRISP_PRED_OFF,     CRISP_PRED_LEN - 1U,     &crisp_cov);
                            } else if (qm == 1) {
                                sample_distinct_range(cidx,      4, CRISP_THERM_OFF,    CRISP_THERM_LEN - 1U,    &crisp_cov);
                                sample_distinct_range(cidx + 4,  6, CRISP_BLOOM_S_OFF,  CRISP_BLOOM_S_LEN - 1U,  &crisp_cov);
                                sample_distinct_range(cidx + 10, 6, CRISP_SLOT4_OFF,    CRISP_SLOT4_LEN - 1U,    &crisp_cov);
                            } else if (qm == 2) {
                                sample_distinct_range(cidx,      4, CRISP_THERM_OFF,    CRISP_THERM_LEN - 1U,    &crisp_cov);
                                sample_distinct_range(cidx + 4,  4, CRISP_RET_META_OFF, CRISP_RET_META_LEN - 1U, &crisp_cov);
                                sample_distinct_range(cidx + 8,  8, CRISP_RET_TOK_OFF,  CRISP_RET_TOK_LEN - 1U,  &crisp_cov);
                            } else {
                                sample_distinct_range(cidx,      4, CRISP_RET_META_OFF, CRISP_RET_META_LEN - 1U, &crisp_cov);
                                sample_distinct_range(cidx + 4,  6, CRISP_PRED_OFF,     CRISP_PRED_LEN - 1U,     &crisp_cov);
                                sample_distinct_range(cidx + 10, 6, CRISP_RET_TOK_OFF,  CRISP_RET_TOK_LEN - 1U,  &crisp_cov);
                            }
                        } else {
                            if ((c & 1) == 0) {
                                /* Bank 2 even: 4 therm + 6 bloom_l(W=32) + 6 ret_ep(W=512) */
                                sample_distinct_range(cidx,      4, CRISP_THERM_OFF,    CRISP_THERM_LEN - 1U,    &crisp_cov);
                                sample_distinct_range(cidx + 4,  6, CRISP_BLOOM_L_OFF,  CRISP_BLOOM_L_LEN - 1U,  &crisp_cov);
                                sample_distinct_range(cidx + 10, 6, CRISP_RET_EP_OFF,   CRISP_RET_EP_LEN - 1U,   &crisp_cov);
                            } else {
                                /* Bank 2 odd: 4 ret_meta + 6 bloom_s(W=8) + 6 ret_ep(W=512) */
                                sample_distinct_range(cidx,      4, CRISP_RET_META_OFF, CRISP_RET_META_LEN - 1U, &crisp_cov);
                                sample_distinct_range(cidx + 4,  6, CRISP_BLOOM_S_OFF,  CRISP_BLOOM_S_LEN - 1U,  &crisp_cov);
                                sample_distinct_range(cidx + 10, 6, CRISP_RET_EP_OFF,   CRISP_RET_EP_LEN - 1U,   &crisp_cov);
                            }
                        }
                    }
                    sort_u16_range(cidx, CLAUSE_L);
                    m->layer2.crisp_mask[gid] = 0xFFFFU;
                    rebuild_act_lit(&m->layer2, gid);
                }
            }
        } else {
            int l2_bkind[3];
            l2_bkind[0] = BK_PAIR_ASLOW;  /* Bank 0 (coarse+fine): 8 x_l1_cur + 8 x_concept */
            l2_bkind[1] = BK_TRIPLE_ABC;  /* Bank 1 (coarse): 6 x_l1_cur + 5 x_l1_prev + 5 x_concept */
            l2_bkind[2] = cfg->l2_b2_pure_concept ? BK_SINGLE_SLOW : BK_PAIR_AB;
            uint32_t d2mask = (uint32_t)(cfg->l2_dim - 1);
            pool_init(&m->layer2, cfg->l2_buckets, C2, C2_fine,
                      lb0, lb1, lb2, l2_bkind,
                      m->l2_top_i8, 2, L2_SENTINEL_IDX, knf_2, cap_2,
                      cfg->l2_k_mem_cur, cfg->l2_k_fgt_cur, cfg->l2_k_t2_cur,
                      cfg->l2_k_mem_con, cfg->l2_k_fgt_con, cfg->l2_k_t2_con,
                      d2mask, &l2_cov);
        }
    }

    memset(m->wh, 0, sizeof(m->wh));
    memset(m->ret_wh, 0, sizeof(m->ret_wh));
    memset(m->ret_top1_wh, 0, sizeof(m->ret_top1_wh));
    memset(m->bb_wh, 0, sizeof(m->bb_wh));
    sbb_reset(&m->sbb);
    memset(m->acc_slow, 0, sizeof(m->acc_slow));
    memset(m->x_slow, 0, sizeof(m->x_slow));
    memset(m->x_l1_cur, 0, sizeof(m->x_l1_cur));
    memset(m->x_l1_prev, 0, sizeof(m->x_l1_prev));
    memset(m->acc_concept, 0, sizeof(m->acc_concept));
    memset(m->x_concept, 0, sizeof(m->x_concept));
    memset(m->x_crisp, 0, sizeof(m->x_crisp));
    memset(m->bloom_s_bits, 0, sizeof(m->bloom_s_bits));
    memset(m->bloom_s_cnt, 0, sizeof(m->bloom_s_cnt));
    memset(m->bloom_l_cnt, 0, sizeof(m->bloom_l_cnt));
    memset(m->bloom_s_len, 0, sizeof(m->bloom_s_len));
    memset(m->bloom_l_len, 0, sizeof(m->bloom_l_len));
    m->bloom_s_pos = 0;
    m->bloom_l_pos = 0;
    m->bloom_s_ones = 0;
    m->bloom_l_ones = 0;
    m->ret_total = 0U;
    m->ret_pos = 0;
    m->rot_slow = 0;
    m->rot_concept = 0;
    m->story_gen = 1U;
    m->story_len = 0U;
    memset(m->h1_gen, 0, sizeof(m->h1_gen));
    memset(m->h2_gen, 0, sizeof(m->h2_gen));
    memset(m->h3_gen, 0, sizeof(m->h3_gen));
    memset(m->h4_gen, 0, sizeof(m->h4_gen));

    uint16_t rst = (uint16_t)(cfg->eos_id >= 0 ? cfg->eos_id : 0);
    m->tok_lag0 = m->tok_lag1 = m->tok_lag2 = m->tok_lag3 = rst;
    m->v_pred_prev = rst;
}

static void model_free(HDModel *m) {
    free(m->hv_bit0);
    free(m->hv_bit1);
    free(m->hv_bit2);
    free(m->hv_bit3);
    free(m->hv_sgn);
    free(m->l1_hv_sgn);
    if (m->shared_trunk)   pool_free(&m->trunk);
    pool_free(&m->table_a);
    if (m->dual_key)       pool_free(&m->table_b);
    if (m->l2_buckets > 0) pool_free(&m->layer2);
}

/* ---------- Bit-Exact Binary Checkpoint Save / Load ---------- */

static int write_pool_ckpt(FILE *f, const PoolTable *pt) {
    size_t ta_half = (size_t)pt->num_buckets * (size_t)pt->C * CLAUSE_L;
    if (fwrite(pt->ta_pos, 1, ta_half, f) != ta_half ||
        fwrite(pt->ta_neg, 1, ta_half, f) != ta_half) {
        return -1;
    }
    if (pt->top_i8) {
        size_t wt = (size_t)pt->num_buckets * NUM_TOP * (size_t)pt->C;
        size_t wm = (size_t)pt->num_buckets * NUM_MID * (size_t)(pt->C / 2);
        if (fwrite(pt->w_top, 1, wt, f) != wt ||
            fwrite(pt->w_mid, 1, wm, f) != wm) {
            return -1;
        }
    } else {
        size_t wc = (size_t)pt->num_buckets * NUM_COARSE * (size_t)(pt->C / 2);
        if (fwrite(pt->w_coarse, 1, wc, f) != wc) return -1;
    }
    size_t wf = (size_t)pt->num_buckets * NUM_FINE * (size_t)(pt->C_fine / 2);
    if (fwrite(pt->w_fine, 1, wf, f) != wf) return -1;
    return 0;
}

static int read_pool_ckpt(FILE *f, PoolTable *pt) {
    size_t ta_half = (size_t)pt->num_buckets * (size_t)pt->C * CLAUSE_L;
    if (fread(pt->ta_pos, 1, ta_half, f) != ta_half ||
        fread(pt->ta_neg, 1, ta_half, f) != ta_half) {
        return -1;
    }
    if (pt->top_i8) {
        size_t wt = (size_t)pt->num_buckets * NUM_TOP * (size_t)pt->C;
        size_t wm = (size_t)pt->num_buckets * NUM_MID * (size_t)(pt->C / 2);
        if (fread(pt->w_top, 1, wt, f) != wt ||
            fread(pt->w_mid, 1, wm, f) != wm) {
            return -1;
        }
    } else {
        size_t wc = (size_t)pt->num_buckets * NUM_COARSE * (size_t)(pt->C / 2);
        if (fread(pt->w_coarse, 1, wc, f) != wc) return -1;
    }
    size_t wf = (size_t)pt->num_buckets * NUM_FINE * (size_t)(pt->C_fine / 2);
    if (fread(pt->w_fine, 1, wf, f) != wf) return -1;
    return 0;
}

static int save_checkpoint(const char *path, const HDModel *m, uint64_t rng, int last_ep) {
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open checkpoint %s for write\n", path);
        return -1;
    }
    uint64_t hdr[16];
    hdr[0]  = (uint64_t)CKPT_MAGIC;
    hdr[1]  = (uint64_t)m->B;
    hdr[2]  = (uint64_t)m->shared_trunk;
    hdr[3]  = (uint64_t)m->dual_key;
    hdr[4]  = (uint64_t)m->top_i8;
    hdr[5]  = (uint64_t)m->trunk_top_i8;
    hdr[6]  = (uint64_t)m->l2_buckets;
    hdr[7]  = (uint64_t)m->l2_clauses;
    hdr[8]  = (uint64_t)m->l2_dim;
    hdr[9]  = (uint64_t)m->l2_top_i8;
    hdr[10] = (uint64_t)m->top_wmax;
    hdr[11] = (uint64_t)m->induct;
    hdr[12] = (uint64_t)m->l2_route;
    hdr[13] = (uint64_t)((m->popcnt_ret << 1) | (m->ret_vote & 1) | ((m->bb_native & 1) << 2) | ((m->bb_vote & 1) << 3));
    hdr[14] = (uint64_t)last_ep;
    hdr[15] = rng;
    if (fwrite(hdr, sizeof(uint64_t), 16, f) != 16) {
        fclose(f);
        return -1;
    }
    if (m->shared_trunk   && write_pool_ckpt(f, &m->trunk)   != 0) { fclose(f); return -1; }
    if (write_pool_ckpt(f, &m->table_a) != 0)                      { fclose(f); return -1; }
    if (m->dual_key       && write_pool_ckpt(f, &m->table_b) != 0) { fclose(f); return -1; }
    if (m->l2_buckets > 0 && write_pool_ckpt(f, &m->layer2)  != 0) { fclose(f); return -1; }
    if (fwrite(m->wh, 1, sizeof(m->wh), f) != sizeof(m->wh))       { fclose(f); return -1; }
    if (fwrite(m->ret_wh, 1, sizeof(m->ret_wh), f) != sizeof(m->ret_wh)) { fclose(f); return -1; }
    if (fwrite(m->ret_top1_wh, 1, sizeof(m->ret_top1_wh), f) != sizeof(m->ret_top1_wh)) { fclose(f); return -1; }
    if (fwrite(m->bb_wh, 1, sizeof(m->bb_wh), f) != sizeof(m->bb_wh)) { fclose(f); return -1; }
    fclose(f);
    return 0;
}

static int load_checkpoint(const char *path, HDModel *m, uint64_t *out_rng, int *out_last_ep) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open checkpoint %s for read\n", path);
        return -1;
    }
    uint64_t hdr[16];
    if (fread(hdr, sizeof(uint64_t), 16, f) != 16) {
        fclose(f);
        return -1;
    }
    uint64_t exp_flags = (uint64_t)((m->popcnt_ret << 1) | (m->ret_vote & 1) | ((m->bb_native & 1) << 2) | ((m->bb_vote & 1) << 3));
    if (hdr[0] != (uint64_t)CKPT_MAGIC ||
        (int)hdr[1] != m->B ||
        (int)hdr[2] != m->shared_trunk ||
        (int)hdr[3] != m->dual_key ||
        (int)hdr[4] != m->top_i8 ||
        (int)hdr[5] != m->trunk_top_i8 ||
        (int)hdr[6] != m->l2_buckets ||
        (int)hdr[7] != m->l2_clauses ||
        (int)hdr[8] != m->l2_dim ||
        (int)hdr[9] != m->l2_top_i8 ||
        (int)hdr[12] != m->l2_route ||
        hdr[13] != exp_flags) {
        fprintf(stderr, "ERROR: checkpoint header mismatch\n");
        fclose(f);
        return -1;
    }
    if (m->shared_trunk   && read_pool_ckpt(f, &m->trunk)   != 0) { fclose(f); return -1; }
    if (read_pool_ckpt(f, &m->table_a) != 0)                      { fclose(f); return -1; }
    if (m->dual_key       && read_pool_ckpt(f, &m->table_b) != 0) { fclose(f); return -1; }
    if (m->l2_buckets > 0 && read_pool_ckpt(f, &m->layer2)  != 0) { fclose(f); return -1; }
    if (fread(m->wh, 1, sizeof(m->wh), f) != sizeof(m->wh))       { fclose(f); return -1; }
    if (fread(m->ret_wh, 1, sizeof(m->ret_wh), f) != sizeof(m->ret_wh)) { fclose(f); return -1; }
    if (fread(m->ret_top1_wh, 1, sizeof(m->ret_top1_wh), f) != sizeof(m->ret_top1_wh)) { fclose(f); return -1; }
    if (fread(m->bb_wh, 1, sizeof(m->bb_wh), f) != sizeof(m->bb_wh)) { fclose(f); return -1; }
    fclose(f);
    *out_last_ep = (int)hdr[14];
    *out_rng = hdr[15];
    rebuild_all_caches(m);
    return 0;
}

/* ---------- O(1) Context, Induction & Concept Ring Buffer ---------- */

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

static inline void reset_l2_concept(HDModel *m) {
    m->ret_total = 0U;
    m->ret_pos = 0;
    if (m->l2_buckets > 0 || m->popcnt_ret) {
        if (m->l2_iface == 1) {
            memset(m->x_crisp, 0, sizeof(m->x_crisp));
            memset(m->bloom_s_bits, 0, sizeof(m->bloom_s_bits));
            memset(m->bloom_s_cnt, 0, sizeof(m->bloom_s_cnt));
            memset(m->bloom_l_cnt, 0, sizeof(m->bloom_l_cnt));
            memset(m->bloom_s_len, 0, sizeof(m->bloom_s_len));
            memset(m->bloom_l_len, 0, sizeof(m->bloom_l_len));
            m->bloom_s_pos = 0;
            m->bloom_l_pos = 0;
            m->bloom_s_ones = 0;
            m->bloom_l_ones = 0;
            m->v_pred_prev = m->tok_lag0;
        } else {
            memset(m->x_l1_cur, 0, sizeof(m->x_l1_cur));
            memset(m->x_l1_prev, 0, sizeof(m->x_l1_prev));
            memset(m->acc_concept, 0, (size_t)m->l2_dim * sizeof(int16_t));
            memset(m->x_concept, 0, sizeof(m->x_concept));
            m->rot_concept = 0;
        }
    }
}

static void model_reset_ctx(HDModel *m, const Config *cfg) {
    uint16_t rst = (uint16_t)(cfg->eos_id >= 0 ? cfg->eos_id : 0);
    m->tok_lag0 = m->tok_lag1 = m->tok_lag2 = m->tok_lag3 = rst;
    if (m->bb_native) {
        sbb_reset(&m->sbb);
    }
    if (m->use_slow) {
        memset(m->acc_slow, 0, (size_t)cfg->dim * sizeof(int16_t));
        memset(m->x_slow, 0, sizeof(m->x_slow));
        m->rot_slow = 0;
    }
    reset_l2_concept(m);
    if (m->induct) {
        ind_reset_story(m);
    }
}

static inline void ind_lookup(const HDModel *m, int cand[IND_HEADS]) {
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

static inline void advance_ctx(HDModel *m, uint16_t tok, const Config *cfg) {
    if (m->bb_native) {
        sbb_advance(&m->sbb, tok, cfg->eos_id);
    }
    if (cfg->eos_id >= 0 && (int)tok == cfg->eos_id) {
        m->tok_lag3 = m->tok_lag2 = m->tok_lag1 = m->tok_lag0 = tok;
        if (m->use_slow) {
            memset(m->acc_slow, 0, (size_t)cfg->dim * sizeof(int16_t));
            m->rot_slow = 0;
        }
        reset_l2_concept(m);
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

/*
 * Project Layer 1's active firing clause IDs into x_l1_cur[D2] and update
 * the decaying int16_t Concept Ring Buffer acc_concept[D2] -> x_concept[D2].
 * Entirely pure-integer (0 FP), AVX2-friendly (~0.25 us/tok at D2=1024).
 */
static inline void project_l1_and_bundle_concept(
    HDModel *m,
    int n_l1_pools,
    const int bkt_id[MAX_L1_POOLS],
    const uint16_t fired[MAX_L1_POOLS][C_FULL],
    const int nf_p[MAX_L1_POOLS],
    const Config *cfg
) {
    int D2 = m->l2_dim;
    int16_t cur_sum[L2_MAX_DIM] __attribute__((aligned(32)));
    memset(cur_sum, 0, (size_t)D2 * sizeof(int16_t));

    /* Shift previous step's L1 firing HV -> x_l1_prev */
    memcpy(m->x_l1_prev, m->x_l1_cur, (size_t)D2);
    m->x_l1_prev[L2_SENTINEL_IDX] = 0U;

    /* Superpose bipolar basis hypervectors of all firing L1 clauses */
    uint32_t gid_xor = 0x9E3779B9U;
    int total_added = 0;
    for (int p = 0; p < n_l1_pools; p++) {
        uint32_t pool_salt = (uint32_t)(p * 1000003U + (uint32_t)bkt_id[p] * 4099U);
        int nfp = nf_p[p];
        if (nfp > 64) nfp = 64;
        for (int i = 0; i < nfp; i++) {
            uint32_t gid = pool_salt + (uint32_t)fired[p][i];
            uint32_t h = ((gid * 2654435761U) >> 21) & L1_HV_MASK;
            gid_xor ^= (gid * 2246822519U);
            const int8_t * __restrict row = m->l1_hv_sgn + (size_t)h * (size_t)D2;
            for (int j = 0; j < D2; j++) {
                cur_sum[j] = (int16_t)(cur_sum[j] + (int16_t)row[j]);
            }
            total_added++;
        }
    }

    /* Optional token-identity tie-in when l2_concept_src == 1 */
    if (cfg->l2_concept_src == 1) {
        const uint8_t *trow = m->hv_bit0 + (size_t)m->tok_lag0 * ROW_STRIDE;
        for (int j = 0; j < D2; j++) {
            cur_sum[j] = (int16_t)(cur_sum[j] + (trow[j] ? 2 : -2));
        }
    }

    /* Binarize current L1 firing-set HV (deterministic 50/50 tie-break) + build signed concept delta */
    int8_t con_step[L2_MAX_DIM] __attribute__((aligned(32)));
    uint8_t * __restrict xc = m->x_l1_cur;
    if (total_added > 0 || cfg->l2_concept_src == 1) {
        for (int j = 0; j < D2; j++) {
            int16_t s = cur_sum[j];
            if (s > 0) {
                xc[j] = 1U;
                con_step[j] = 16;
            } else if (s < 0) {
                xc[j] = 0U;
                con_step[j] = -16;
            } else {
                xc[j] = (uint8_t)((gid_xor >> (j & 31)) & 1U);
                con_step[j] = 0;
            }
        }
    } else {
        memset(xc, 0, (size_t)D2);
        memset(con_step, 0, (size_t)D2);
    }
    xc[L2_SENTINEL_IDX] = 0U;

    /* Update decaying Concept Ring Buffer (unpermuted bag or cyclic perm) */
    int sh = cfg->concept_sh;
    if (!cfg->concept_perm) {
        bundle_slow_seg(m->acc_concept, con_step, m->x_concept, D2, sh);
    } else {
        int rot = (m->rot_concept + 1) & (D2 - 1);
        m->rot_concept = rot;
        int tail = D2 - rot;
        bundle_slow_seg(m->acc_concept + rot, con_step,        m->x_concept,        tail, sh);
        bundle_slow_seg(m->acc_concept,       con_step + tail, m->x_concept + tail, rot,  sh);
    }
    m->x_concept[L2_SENTINEL_IDX] = 0U;
}

/* ---------- Ultra-Fast Contiguous-Pre4 Clause Evaluation ---------- */

static inline void eval_bank_single(
    const uint16_t * __restrict pre4_b,
    const ClauseAct * __restrict act_b,
    const uint8_t * __restrict ch_a,
    int c_start,
    int c_end,
    int c_fine,
    int tol,
    uint16_t * __restrict fired,
    int *p_nf,
    int *p_nf_fine
) {
    int nf = *p_nf, nff = *p_nf_fine;
    if (tol == 0) {
        for (int c = c_start; c < c_end; c++) {
            const uint16_t * __restrict p = pre4_b + ((size_t)c << 2);
            uint32_t e0 = p[0], e1 = p[1], e2 = p[2], e3 = p[3];
            uint32_t m4 = ((uint32_t)ch_a[e0 >> 1] ^ (e0 & 1U))
                        | ((uint32_t)ch_a[e1 >> 1] ^ (e1 & 1U))
                        | ((uint32_t)ch_a[e2 >> 1] ^ (e2 & 1U))
                        | ((uint32_t)ch_a[e3 >> 1] ^ (e3 & 1U));
            if (m4 != 0U) continue;
            const ClauseAct *ca = &act_b[c];
            int na = (int)ca->n_act_a;
            uint32_t mism = 0U;
            for (int j = 4; j < na; j++) {
                uint32_t e = ca->act_a[j];
                mism |= ((uint32_t)ch_a[e >> 1] ^ (e & 1U));
            }
            if (mism == 0U) {
                fired[nf++] = (uint16_t)c;
                if (c < c_fine) nff = nf;
            }
        }
    } else {
        for (int c = c_start; c < c_end; c++) {
            const ClauseAct *ca = &act_b[c];
            int na = (int)ca->n_act_a;
            int mism = 0;
            for (int j = 0; j < na; j++) {
                uint32_t e = ca->act_a[j];
                mism += (int)((uint32_t)ch_a[e >> 1] ^ (e & 1U));
            }
            if (mism <= tol) {
                fired[nf++] = (uint16_t)c;
                if (c < c_fine) nff = nf;
            }
        }
    }
    *p_nf = nf; *p_nf_fine = nff;
}

static inline void eval_bank_pair(
    const uint16_t * __restrict pre4_b,
    const ClauseAct * __restrict act_b,
    const uint8_t * __restrict ch_a,
    const uint8_t * __restrict ch_b,
    int c_start,
    int c_end,
    int c_fine,
    int tol,
    uint16_t * __restrict fired,
    int *p_nf,
    int *p_nf_fine
) {
    int nf = *p_nf, nff = *p_nf_fine;
    if (tol == 0) {
        for (int c = c_start; c < c_end; c++) {
            const uint16_t * __restrict p = pre4_b + ((size_t)c << 2);
            uint32_t a0 = p[0], a1 = p[1], b0 = p[2], b1 = p[3];
            uint32_t m4 = ((uint32_t)ch_a[a0 >> 1] ^ (a0 & 1U))
                        | ((uint32_t)ch_a[a1 >> 1] ^ (a1 & 1U))
                        | ((uint32_t)ch_b[b0 >> 1] ^ (b0 & 1U))
                        | ((uint32_t)ch_b[b1 >> 1] ^ (b1 & 1U));
            if (m4 != 0U) continue;
            const ClauseAct *ca = &act_b[c];
            int na = (int)ca->n_act_a;
            int nb = (int)ca->n_act_b;
            uint32_t mism = 0U;
            for (int j = 2; j < na; j++) {
                uint32_t e = ca->act_a[j];
                mism |= ((uint32_t)ch_a[e >> 1] ^ (e & 1U));
            }
            for (int j = 2; j < nb; j++) {
                uint32_t e = ca->act_b[j];
                mism |= ((uint32_t)ch_b[e >> 1] ^ (e & 1U));
            }
            if (mism == 0U) {
                fired[nf++] = (uint16_t)c;
                if (c < c_fine) nff = nf;
            }
        }
    } else {
        for (int c = c_start; c < c_end; c++) {
            const ClauseAct *ca = &act_b[c];
            int na = (int)ca->n_act_a;
            int nb = (int)ca->n_act_b;
            int mism = 0;
            for (int j = 0; j < na; j++) {
                uint32_t e = ca->act_a[j];
                mism += (int)((uint32_t)ch_a[e >> 1] ^ (e & 1U));
            }
            for (int j = 0; j < nb; j++) {
                uint32_t e = ca->act_b[j];
                mism += (int)((uint32_t)ch_b[e >> 1] ^ (e & 1U));
            }
            if (mism <= tol) {
                fired[nf++] = (uint16_t)c;
                if (c < c_fine) nff = nf;
            }
        }
    }
    *p_nf = nf; *p_nf_fine = nff;
}

static inline void eval_bank_triple(
    const uint16_t * __restrict pre4_b,
    const ClauseAct * __restrict act_b,
    const uint8_t * __restrict ch_a,
    const uint8_t * __restrict ch_b,
    const uint8_t * __restrict ch_c,
    int c_start,
    int c_end,
    int c_fine,
    int tol,
    uint16_t * __restrict fired,
    int *p_nf,
    int *p_nf_fine
) {
    int nf = *p_nf, nff = *p_nf_fine;
    if (tol == 0) {
        for (int c = c_start; c < c_end; c++) {
            const uint16_t * __restrict p = pre4_b + ((size_t)c << 2);
            uint32_t a0 = p[0], a1 = p[1], b0 = p[2], c0 = p[3];
            uint32_t m4 = ((uint32_t)ch_a[a0 >> 1] ^ (a0 & 1U))
                        | ((uint32_t)ch_a[a1 >> 1] ^ (a1 & 1U))
                        | ((uint32_t)ch_b[b0 >> 1] ^ (b0 & 1U))
                        | ((uint32_t)ch_c[c0 >> 1] ^ (c0 & 1U));
            if (m4 != 0U) continue;
            const ClauseAct *ca = &act_b[c];
            int na = (int)ca->n_act_a;
            int nb = (int)ca->n_act_b;
            int nc = (int)ca->n_act_c;
            uint32_t mism = 0U;
            for (int j = 2; j < na; j++) {
                uint32_t e = ca->act_a[j];
                mism |= ((uint32_t)ch_a[e >> 1] ^ (e & 1U));
            }
            for (int j = 1; j < nb; j++) {
                uint32_t e = ca->act_b[j];
                mism |= ((uint32_t)ch_b[e >> 1] ^ (e & 1U));
            }
            for (int j = 1; j < nc; j++) {
                uint32_t e = ca->act_c[j];
                mism |= ((uint32_t)ch_c[e >> 1] ^ (e & 1U));
            }
            if (mism == 0U) {
                fired[nf++] = (uint16_t)c;
                if (c < c_fine) nff = nf;
            }
        }
    } else {
        for (int c = c_start; c < c_end; c++) {
            const ClauseAct *ca = &act_b[c];
            int na = (int)ca->n_act_a;
            int nb = (int)ca->n_act_b;
            int nc = (int)ca->n_act_c;
            int mism = 0;
            for (int j = 0; j < na; j++) {
                uint32_t e = ca->act_a[j];
                mism += (int)((uint32_t)ch_a[e >> 1] ^ (e & 1U));
            }
            for (int j = 0; j < nb; j++) {
                uint32_t e = ca->act_b[j];
                mism += (int)((uint32_t)ch_b[e >> 1] ^ (e & 1U));
            }
            for (int j = 0; j < nc; j++) {
                uint32_t e = ca->act_c[j];
                mism += (int)((uint32_t)ch_c[e >> 1] ^ (e & 1U));
            }
            if (mism <= tol) {
                fired[nf++] = (uint16_t)c;
                if (c < c_fine) nff = nf;
            }
        }
    }
    *p_nf = nf; *p_nf_fine = nff;
}

static inline void eval_bank_dispatch(
    const uint16_t *pre4_b,
    const ClauseAct *act_b,
    int kind,
    const uint8_t *ch_a,
    const uint8_t *ch_b,
    const uint8_t *ch_c,
    const uint8_t *ch_d,
    const uint8_t *ch_slow,
    int c_start,
    int c_end,
    int c_fine,
    int tol,
    uint16_t * __restrict fired,
    int *p_nf,
    int *p_nf_fine
) {
    if (c_end <= c_start) return;
    if (kind == BK_SINGLE_A) {
        eval_bank_single(pre4_b, act_b, ch_a, c_start, c_end, c_fine, tol, fired, p_nf, p_nf_fine);
    } else if (kind == BK_SINGLE_SLOW) {
        eval_bank_single(pre4_b, act_b, ch_slow, c_start, c_end, c_fine, tol, fired, p_nf, p_nf_fine);
    } else if (kind == BK_PAIR_AB) {
        eval_bank_pair(pre4_b, act_b, ch_a, ch_b, c_start, c_end, c_fine, tol, fired, p_nf, p_nf_fine);
    } else if (kind == BK_TRIPLE_ABC) {
        eval_bank_triple(pre4_b, act_b, ch_a, ch_b, ch_c, c_start, c_end, c_fine, tol, fired, p_nf, p_nf_fine);
    } else if (kind == BK_PAIR_ASLOW) {
        eval_bank_pair(pre4_b, act_b, ch_a, ch_slow, c_start, c_end, c_fine, tol, fired, p_nf, p_nf_fine);
    } else {
        eval_bank_pair(pre4_b, act_b, ch_a, ch_d, c_start, c_end, c_fine, tol, fired, p_nf, p_nf_fine);
    }
}

static inline int eval_pool_with_channels(
    const PoolTable *pt,
    int bucket,
    const uint8_t *ch_a,
    const uint8_t *ch_b,
    const uint8_t *ch_c,
    const uint8_t *ch_d,
    const uint8_t *ch_s,
    int tol,
    uint16_t * __restrict fired,
    int *out_nf_fine,
    int out_bank_nf[3]
) {
    size_t base = (size_t)bucket * (size_t)pt->C;
    const uint16_t *pre4_b = pt->pre4 + base * 4ULL;
    const ClauseAct *act_b = pt->act  + base;

    int nf = 0, nff = 0;
    int b0_end = pt->b0;
    int b1_end = pt->b0 + pt->b1;

    eval_bank_dispatch(pre4_b, act_b, pt->bank_kind[0], ch_a, ch_b, ch_c, ch_d, ch_s, 0,      b0_end, pt->C_fine, tol, fired, &nf, &nff);
    int nf0 = nf;
    eval_bank_dispatch(pre4_b, act_b, pt->bank_kind[1], ch_a, ch_b, ch_c, ch_d, ch_s, b0_end, b1_end, pt->C_fine, tol, fired, &nf, &nff);
    int nf1 = nf - nf0;
    eval_bank_dispatch(pre4_b, act_b, pt->bank_kind[2], ch_a, ch_b, ch_c, ch_d, ch_s, b1_end, pt->C,  pt->C_fine, tol, fired, &nf, &nff);
    int nf2 = nf - nf0 - nf1;

    if (out_nf_fine) *out_nf_fine = nff;
    if (out_bank_nf) {
        out_bank_nf[0] = nf0;
        out_bank_nf[1] = nf1;
        out_bank_nf[2] = nf2;
    }
    return nf;
}

static inline int eval_l1_pool(
    const HDModel *m,
    const PoolTable *pt,
    int bucket,
    int tol,
    uint16_t * __restrict fired,
    int *out_nf_fine,
    int out_bank_nf[3]
) {
    const uint8_t *ch_a = m->hv_bit0 + (size_t)m->tok_lag0 * ROW_STRIDE;
    const uint8_t *ch_b = m->hv_bit1 + (size_t)m->tok_lag1 * ROW_STRIDE;
    const uint8_t *ch_c = m->hv_bit2 + (size_t)m->tok_lag2 * ROW_STRIDE;
    const uint8_t *ch_d = m->hv_bit3 + (size_t)m->tok_lag3 * ROW_STRIDE;
    const uint8_t *ch_s = m->x_slow;
    return eval_pool_with_channels(pt, bucket, ch_a, ch_b, ch_c, ch_d, ch_s, tol, fired, out_nf_fine, out_bank_nf);
}

static inline int eval_l2_pool(
    const HDModel *m,
    int bucket,
    int tol,
    uint16_t * __restrict fired,
    int *out_nf_fine,
    int out_bank_nf[3]
) {
    if (m->l2_iface == 1) {
        return eval_pool_with_channels(&m->layer2, bucket,
                                       m->x_crisp, m->x_crisp, m->x_crisp,
                                       m->x_crisp, m->x_crisp,
                                       tol, fired, out_nf_fine, out_bank_nf);
    }
    return eval_pool_with_channels(&m->layer2, bucket,
                                   m->x_l1_cur, m->x_l1_prev, m->x_concept,
                                   m->x_concept, m->x_concept,
                                   tol, fired, out_nf_fine, out_bank_nf);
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

static inline uint32_t gather_clause_bits_channels(
    const PoolTable *pt,
    size_t gid,
    const uint8_t *ch_a,
    const uint8_t *ch_b,
    const uint8_t *ch_c,
    const uint8_t *ch_d,
    const uint8_t *ch_s
) {
    const uint16_t * __restrict idx = pt->clause_idx + gid * CLAUSE_L;
    int kind = pt->bank_kind[pt->clause_bank[gid]];
    uint32_t bits = 0U;

    if (kind == BK_SINGLE_A) {
        for (int l = 0; l < 16; l++) bits |= ((uint32_t)ch_a[idx[l]]) << l;
        return bits;
    }
    if (kind == BK_SINGLE_SLOW) {
        for (int l = 0; l < 16; l++) bits |= ((uint32_t)ch_s[idx[l]]) << l;
        return bits;
    }
    if (kind == BK_TRIPLE_ABC) {
        for (int l = 0;  l < 6;  l++) bits |= ((uint32_t)ch_a[idx[l]]) << l;
        for (int l = 6;  l < 11; l++) bits |= ((uint32_t)ch_b[idx[l]]) << l;
        for (int l = 11; l < 16; l++) bits |= ((uint32_t)ch_c[idx[l]]) << l;
        return bits;
    }
    const uint8_t *ch_other = (kind == BK_PAIR_AB) ? ch_b : ((kind == BK_PAIR_ASLOW) ? ch_s : ch_d);
    for (int l = 0; l < 8;  l++) bits |= ((uint32_t)ch_a[idx[l]]) << l;
    for (int l = 8; l < 16; l++) bits |= ((uint32_t)ch_other[idx[l]]) << l;
    return bits;
}

static inline uint32_t gather_clause_bits(const HDModel *m, const PoolTable *pt, size_t gid) {
    if (pt->role == 2) {
        if (m->l2_iface == 1) {
            return gather_clause_bits_channels(pt, gid,
                                               m->x_crisp, m->x_crisp, m->x_crisp,
                                               m->x_crisp, m->x_crisp);
        }
        return gather_clause_bits_channels(pt, gid,
                                           m->x_l1_cur, m->x_l1_prev, m->x_concept,
                                           m->x_concept, m->x_concept);
    }
    const uint8_t *ch_a = m->hv_bit0 + (size_t)m->tok_lag0 * ROW_STRIDE;
    const uint8_t *ch_b = m->hv_bit1 + (size_t)m->tok_lag1 * ROW_STRIDE;
    const uint8_t *ch_c = m->hv_bit2 + (size_t)m->tok_lag2 * ROW_STRIDE;
    const uint8_t *ch_d = m->hv_bit3 + (size_t)m->tok_lag3 * ROW_STRIDE;
    return gather_clause_bits_channels(pt, gid, ch_a, ch_b, ch_c, ch_d, m->x_slow);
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

static inline void ta_type1(PoolTable *pt, size_t gid, uint32_t cbits, uint64_t *rng) {
    uint32_t ip = (uint32_t)pt->inc_pos[gid];
    uint32_t in = (uint32_t)pt->inc_neg[gid];
    uint32_t cm = (uint32_t)pt->crisp_mask[gid];
    uint32_t sm = (~cm) & 0xFFFFU;

    uint64_t r_ret = xorshift64star(rng);
    uint32_t m_ret = (uint32_t)((r_ret | (r_ret >> 16)) & 0xFFFFU);

    uint32_t m_mem = cm ? (cm & rand_mask16_pow2(rng, pt->k_mem_hi)) : 0U;
    uint32_t m_fgt = cm ? (cm & rand_mask16_pow2(rng, pt->k_fgt_hi)) : 0U;
    if (sm) {
        m_mem |= sm & rand_mask16_pow2(rng, pt->k_mem_lo);
        m_fgt |= sm & rand_mask16_pow2(rng, pt->k_fgt_lo);
    }

    uint32_t both_exc = (~ip) & (~in) & 0xFFFFU;
    uint32_t ncbits   = (~cbits) & 0xFFFFU;
    uint32_t pos_inc = cbits  & ((ip & m_ret) | (both_exc & m_mem));
    uint32_t pos_dec = ncbits & m_fgt;
    uint32_t neg_inc = ncbits & ((in & m_ret) | (both_exc & m_mem));
    uint32_t neg_dec = cbits  & m_fgt;

    int8_t *tp = pt->ta_pos + gid * CLAUSE_L;
    int8_t *tn = pt->ta_neg + gid * CLAUSE_L;
    uint16_t new_ip = (pos_inc | pos_dec) ? apply_ta_delta16(tp, pos_inc, pos_dec) : (uint16_t)ip;
    uint16_t new_in = (neg_inc | neg_dec) ? apply_ta_delta16(tn, neg_inc, neg_dec) : (uint16_t)in;

    if (new_ip != (uint16_t)ip || new_in != (uint16_t)in) {
        pt->inc_pos[gid] = new_ip;
        pt->inc_neg[gid] = new_in;
        rebuild_act_lit(pt, gid);
    }
}

static inline void ta_type2(PoolTable *pt, size_t gid, uint32_t cbits, uint64_t *rng) {
    uint32_t ip = (uint32_t)pt->inc_pos[gid];
    uint32_t in = (uint32_t)pt->inc_neg[gid];
    uint32_t cm = (uint32_t)pt->crisp_mask[gid];
    uint32_t sm = (~cm) & 0xFFFFU;

    uint32_t m_t2 = cm ? (cm & rand_mask16_pow2(rng, pt->k_t2_hi)) : 0U;
    if (sm) m_t2 |= sm & rand_mask16_pow2(rng, pt->k_t2_lo);

    uint32_t both_exc = (~ip) & (~in) & m_t2;
    uint32_t pos_inc = ((~cbits) & 0xFFFFU) & both_exc;
    uint32_t neg_inc = cbits & both_exc;

    int8_t *tp = pt->ta_pos + gid * CLAUSE_L;
    int8_t *tn = pt->ta_neg + gid * CLAUSE_L;
    uint16_t new_ip = pos_inc ? apply_ta_delta16(tp, pos_inc, 0U) : (uint16_t)ip;
    uint16_t new_in = neg_inc ? apply_ta_delta16(tn, neg_inc, 0U) : (uint16_t)in;

    if (new_ip != (uint16_t)ip || new_in != (uint16_t)in) {
        pt->inc_pos[gid] = new_ip;
        pt->inc_neg[gid] = new_in;
        rebuild_act_lit(pt, gid);
    }
}

static inline void ta_weaken_unfired(PoolTable *pt, size_t gid, uint64_t *rng) {
    uint8_t bank = pt->clause_bank[gid];
    int knf = pt->k_nf[bank];
    uint32_t m_p = rand_mask16_pow2(rng, knf);
    uint32_t m_n = rand_mask16_pow2(rng, knf);

    uint16_t ip = pt->inc_pos[gid];
    uint16_t in = pt->inc_neg[gid];
    int8_t *tp = pt->ta_pos + gid * CLAUSE_L;
    int8_t *tn = pt->ta_neg + gid * CLAUSE_L;
    uint16_t new_ip = m_p ? apply_ta_delta16(tp, 0U, m_p) : ip;
    uint16_t new_in = m_n ? apply_ta_delta16(tn, 0U, m_n) : in;

    if (new_ip != ip || new_in != in) {
        pt->inc_pos[gid] = new_ip;
        pt->inc_neg[gid] = new_in;
        rebuild_act_lit(pt, gid);
    }
}

/* ---------- Per-Pool Vote & Update Helpers ---------- */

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

/*
 * Build zero-noise Crisp Unbundled Interface x_crisp[CRISP_DIM]:
 *   [0..31]      : 28 exact thermometer bits for L1 d0..6 + d7/d8 + 2 meta bits
 *   [32..287]    : 256-bit exact sliding OR-Bloom mask over last bloom_ws tokens
 *   [288..799]   : 512-bit exact sliding OR-Bloom mask over last bloom_wl tokens
 *   [800..1311]  : Unbundled HV[v_pred] of L1's causal top-1 predicted token
 *   [1312..1823] : Unbundled HV[v_pred_prev] (pure L1) or HV[tok_lag0] (skip)
 *   [1824..2335] : Unbundled HV[v_ret] of top W=512 POPCNT retrieved token (when enabled)
 *   [2336..2591] : Retrieved earlier W=8 episode Bloom / HV[v_ret_ep] (when enabled)
 *   [2592..2623] : 32 POPCNT match-quality, recency & agreement thermometer bits
 * Strictly causal (never reads target token). Also caches L1 greedy-path votes.
 */
static inline int build_crisp_l2_features(
    HDModel *m,
    const SemFreqTree *tr,
    PoolTable *l1_pools[MAX_L1_POOLS],
    int n_l1,
    const int bkt_l1[MAX_L1_POOLS],
    const uint16_t fired_l1[MAX_L1_POOLS][C_FULL],
    const int nf_l1_p[MAX_L1_POOLS],
    const int nff_l1_p[MAX_L1_POOLS],
    int nf_l1_tot,
    int nff_l1_tot,
    const int ind_cand[IND_HEADS],
    const uint16_t *sig_lut,
    int vmul_t, int vreg_t,
    int vmul_m, int vreg_m,
    int vmul_f, int vreg_f,
    int l2_vmul_t, int l2_vmul_m, int l2_vmul_f,
    int l2_vreg_m, int l2_vreg_f, int l2_max_vv,
    const Config *cfg,
    uint16_t walk_nodes[TREE_DEPTH],
    int walk_vote_l1[TREE_DEPTH],
    int *out_pred_path4,
    uint64_t *out_q_pred_sig,
    uint64_t *out_q_cls_sig,
    uint8_t *out_q_cls_pop
) {
    /* 1. Causal 9-step greedy L1 tree walk -> thermometer bits + d0..3 path + top-1 v_pred */
    int node = 0;
    int min_abs_vv = THRESH_T;
    int pred_path4 = 0;
    uint32_t therm_bits = 0U;
    for (int d = 0; d < TREE_DEPTH; d++) {
        walk_nodes[d] = (uint16_t)node;
        int band   = (int)tr->node_band[node];
        int slot_c = (int)tr->node_slot[node];
        int slot_b = (int)tr->node_band_slot[node];
        int is_coarse = (band != 2);

        int vmul_d = (band == 0) ? vmul_t : ((band == 1) ? vmul_m : vmul_f);
        int vreg_d = (band == 0) ? vreg_t : ((band == 1) ? vreg_m : vreg_f);
        int vv_w = 0;
        if (m->shared_trunk && cfg->trunk_additive) {
            int nfu_tr = is_coarse ? nf_l1_p[0] : nff_l1_p[0];
            int v_tr   = sum_pool_vote_node(l1_pools[0], bkt_l1[0], band, slot_c, slot_b, fired_l1[0], nfu_tr);
            int vote_rt = 0, nf_rt = 0;
            for (int p = 1; p < n_l1; p++) {
                int nfu = is_coarse ? nf_l1_p[p] : nff_l1_p[p];
                vote_rt += sum_pool_vote_node(l1_pools[p], bkt_l1[p], band, slot_c, slot_b, fired_l1[p], nfu);
                nf_rt += nfu;
            }
            walk_vote_l1[d] = vote_rt;
            int vv_rt = scale_vote(vote_rt, nf_rt, vmul_d, vreg_d, THRESH_T);
            int vm2 = (band == 0) ? l2_vmul_t : ((band == 1) ? l2_vmul_m : l2_vmul_f);
            int vr2 = (band == 2) ? l2_vreg_f : l2_vreg_m;
            int vv_tr = (nfu_tr > 0) ? scale_vote(v_tr, nfu_tr, vm2, vr2, l2_max_vv) : 0;
            vv_w = vv_rt + vv_tr;
            if (vv_w < -THRESH_T) vv_w = -THRESH_T;
            if (vv_w >  THRESH_T) vv_w =  THRESH_T;
        } else {
            int vote_l1 = 0;
            for (int p = 0; p < n_l1; p++) {
                int nfu = is_coarse ? nf_l1_p[p] : nff_l1_p[p];
                vote_l1 += sum_pool_vote_node(l1_pools[p], bkt_l1[p], band, slot_c, slot_b, fired_l1[p], nfu);
            }
            walk_vote_l1[d] = vote_l1;
            int nf1_use = is_coarse ? nf_l1_tot : nff_l1_tot;
            vv_w = scale_vote(vote_l1, nf1_use, vmul_d, vreg_d, THRESH_T);
        }

        if (cfg->crisp_use_ind && m->induct) {
            int vv_ind = 0;
            for (int h = 0; h < IND_HEADS; h++) {
                int vc = ind_cand[h];
                if (vc >= 0 && (int)tr->path_nodes[vc][d] == node) {
                    int wh = (int)m->wh[h][d];
                    vv_ind += tr->path_bits[vc][d] ? wh : -wh;
                }
            }
            vv_w += vv_ind;
            if (vv_w < -THRESH_T) vv_w = -THRESH_T;
            if (vv_w >  THRESH_T) vv_w =  THRESH_T;
        }

        int q_w = (int)sig_lut[vv_w + 64];
        if (d < 7) {
            uint8_t b0 = (uint8_t)(q_w >= 819);
            uint8_t b1 = (uint8_t)(q_w >= 1638);
            uint8_t b2 = (uint8_t)(q_w >= 2458);
            uint8_t b3 = (uint8_t)(q_w >= 3277);
            m->x_crisp[CRISP_THERM_OFF + 4 * d + 0] = b0;
            m->x_crisp[CRISP_THERM_OFF + 4 * d + 1] = b1;
            m->x_crisp[CRISP_THERM_OFF + 4 * d + 2] = b2;
            m->x_crisp[CRISP_THERM_OFF + 4 * d + 3] = b3;
            therm_bits |= ((uint32_t)b0 << (4 * d + 0))
                        | ((uint32_t)b1 << (4 * d + 1))
                        | ((uint32_t)b2 << (4 * d + 2))
                        | ((uint32_t)b3 << (4 * d + 3));
            int av = (vv_w < 0) ? -vv_w : vv_w;
            if (av < min_abs_vv) min_abs_vv = av;
        } else if (d == 7) {
            uint8_t b7 = (uint8_t)(q_w >= 2048);
            m->x_crisp[CRISP_THERM_OFF + 28] = b7;
            therm_bits |= ((uint32_t)b7 << 28);
        } else {
            uint8_t b8 = (uint8_t)(q_w >= 2048);
            m->x_crisp[CRISP_THERM_OFF + 29] = b8;
            therm_bits |= ((uint32_t)b8 << 29);
        }

        int step_bit = (vv_w >= 0) ? 1 : 0;
        if (d < 4) pred_path4 = (pred_path4 << 1) | step_bit;
        node = step_bit ? tr->child_r[node] : tr->child_l[node];
    }
    int v_pred = (node < 0) ? (-(node + 1)) : 0;
    if (v_pred < 0 || v_pred >= VOCAB_SIZE) v_pred = 0;
    uint8_t m30 = (uint8_t)(min_abs_vv < 12);
    uint8_t m31 = (uint8_t)(nf_l1_tot >= 8);
    m->x_crisp[CRISP_THERM_OFF + 30] = m30;
    m->x_crisp[CRISP_THERM_OFF + 31] = m31;
    therm_bits |= ((uint32_t)m30 << 30) | ((uint32_t)m31 << 31);

    /* 2. Exact sliding-window OR-Bloom filters (short W_s with O(1) packed bits + long W_l) */
    int sp = m->bloom_s_pos;
    int old_ns = (int)m->bloom_s_len[sp];
    uint16_t *s_slot = m->bloom_s_ids[sp];
    for (int i = 0; i < old_ns; i++) {
        uint16_t id = s_slot[i];
        uint16_t c = --m->bloom_s_cnt[id];
        if (c == 0U) {
            m->x_crisp[CRISP_BLOOM_S_OFF + id] = 0U;
            m->bloom_s_bits[id >> 6] &= ~(1ULL << (id & 63));
            m->bloom_s_ones--;
        }
    }

    int lp = m->bloom_l_pos;
    int old_nl = (int)m->bloom_l_len[lp];
    uint16_t *l_slot = m->bloom_l_ids[lp];
    for (int i = 0; i < old_nl; i++) {
        uint16_t id = l_slot[i];
        uint16_t c = --m->bloom_l_cnt[id];
        if (c == 0U) {
            m->x_crisp[CRISP_BLOOM_L_OFF + id] = 0U;
            m->bloom_l_ones--;
        }
    }

    int ns = 0, nl = 0;
    int bk_hashes = (cfg->bloom_k >= 2) ? 2 : 1;
    uint64_t q_cls_sig = 0ULL;
    for (int p = 0; p < n_l1; p++) {
        uint32_t pool_salt = (uint32_t)(p * 1000003U + (uint32_t)bkt_l1[p] * 4099U);
        int nfp = nf_l1_p[p];
        for (int i = 0; i < nfp && ns < BLOOM_MAX_FIRES; i++) {
            uint32_t gid = pool_salt + (uint32_t)fired_l1[p][i];
            uint32_t h1 = gid * 2654435761U;
            q_cls_sig |= (1ULL << (h1 >> 26));
            uint16_t id_s = (uint16_t)((h1 >> 24) & (CRISP_BLOOM_S_LEN - 1U));
            if (m->bloom_s_cnt[id_s] == 0U) {
                m->x_crisp[CRISP_BLOOM_S_OFF + id_s] = 1U;
                m->bloom_s_bits[id_s >> 6] |= (1ULL << (id_s & 63));
                m->bloom_s_ones++;
            }
            m->bloom_s_cnt[id_s]++;
            s_slot[ns++] = id_s;

            if (nl < BLOOM_MAX_FIRES) {
                uint16_t id_l = (uint16_t)(((gid * 2246822519U) >> 23) & (CRISP_BLOOM_L_LEN - 1U));
                if (m->bloom_l_cnt[id_l] == 0U) {
                    m->x_crisp[CRISP_BLOOM_L_OFF + id_l] = 1U;
                    m->bloom_l_ones++;
                }
                m->bloom_l_cnt[id_l]++;
                l_slot[nl++] = id_l;
            }

            if (bk_hashes == 2 && ns < BLOOM_MAX_FIRES) {
                uint16_t id_s2 = (uint16_t)(((gid * 3266489917U) >> 24) & (CRISP_BLOOM_S_LEN - 1U));
                if (m->bloom_s_cnt[id_s2] == 0U) {
                    m->x_crisp[CRISP_BLOOM_S_OFF + id_s2] = 1U;
                    m->bloom_s_bits[id_s2 >> 6] |= (1ULL << (id_s2 & 63));
                    m->bloom_s_ones++;
                }
                m->bloom_s_cnt[id_s2]++;
                s_slot[ns++] = id_s2;

                if (nl < BLOOM_MAX_FIRES) {
                    uint16_t id_l2 = (uint16_t)(((gid * 668265263U) >> 23) & (CRISP_BLOOM_L_LEN - 1U));
                    if (m->bloom_l_cnt[id_l2] == 0U) {
                        m->x_crisp[CRISP_BLOOM_L_OFF + id_l2] = 1U;
                        m->bloom_l_ones++;
                    }
                    m->bloom_l_cnt[id_l2]++;
                    l_slot[nl++] = id_l2;
                }
            }
        }
    }
    m->bloom_s_len[sp] = (uint8_t)ns;
    m->bloom_l_len[lp] = (uint8_t)nl;
    m->bloom_s_pos = (sp + 1) & (cfg->bloom_ws - 1);
    m->bloom_l_pos = (lp + 1) & (cfg->bloom_wl - 1);

    /* 3. Unbundled crisp HVs: HV[v_pred] and slot4 (HV[v_pred_prev] or HV[tok_lag0]) */
    const uint8_t *hv_pred = m->hv_bit0 + (size_t)v_pred * ROW_STRIDE;
    memcpy(m->x_crisp + CRISP_PRED_OFF, hv_pred, CRISP_PRED_LEN);

    uint16_t slot4_tok = cfg->crisp_skip_lag0 ? m->tok_lag0 : m->v_pred_prev;
    const uint8_t *hv_s4 = m->hv_bit0 + (size_t)slot4_tok * ROW_STRIDE;
    memcpy(m->x_crisp + CRISP_SLOT4_OFF, hv_s4, CRISP_SLOT4_LEN);

    m->x_crisp[CRISP_SENTINEL] = 0U;
    m->v_pred_prev = (uint16_t)v_pred;

    if (out_pred_path4) *out_pred_path4 = pred_path4;
    if (out_q_pred_sig) *out_q_pred_sig = ((uint64_t)m->hv_lo32[v_pred] << 32) | (uint64_t)therm_bits;
    if (out_q_cls_sig)  *out_q_cls_sig  = q_cls_sig;
    if (out_q_cls_pop)  *out_q_cls_pop  = (uint8_t)__builtin_popcountll(q_cls_sig);
    return v_pred;
}

/* ---------- Story-Scoped W=512 Pure-Integer POPCNT Conceptual Retrieval ---------- */

typedef struct {
    int n[RET_HEADS];
    uint16_t tok[RET_HEADS][RET_TOPK];
    uint16_t w[RET_HEADS][RET_TOPK];
    int16_t  best_score[RET_HEADS];
    int16_t  top1_tok[RET_HEADS];
    int16_t  top2_tok[RET_HEADS];
    int16_t  best_idx[RET_HEADS];
    uint16_t best_age[RET_HEADS];
    int      primary_tok;
    int      primary_age;
} RetResult;

typedef struct {
    int count;
    int min_slot;
    int16_t  min_score;
    uint16_t min_age;
    int16_t  scores[RET_TOPK];
    uint16_t ages[RET_TOPK];
    uint16_t toks[RET_TOPK];
    uint16_t idxs[RET_TOPK];
} TopKHeap;

static inline void topk_init(TopKHeap *h, int16_t thr) {
    h->count = 0;
    h->min_slot = 0;
    h->min_score = thr;
    h->min_age = 0xFFFFU;
}

/* Deterministic score-then-recency Top-K insertion (invariant to ring wrap-around) */
static inline void topk_push(TopKHeap *h, int16_t sc, uint16_t age, uint16_t tok, uint16_t idx) {
    if (h->count < RET_TOPK) {
        int k = h->count++;
        h->scores[k] = sc;
        h->ages[k]   = age;
        h->toks[k]   = tok;
        h->idxs[k]   = idx;
        if (h->count == RET_TOPK) {
            int ms = 0;
            for (int i = 1; i < RET_TOPK; i++) {
                if (h->scores[i] < h->scores[ms] ||
                    (h->scores[i] == h->scores[ms] && h->ages[i] > h->ages[ms])) {
                    ms = i;
                }
            }
            h->min_slot  = ms;
            h->min_score = h->scores[ms];
            h->min_age   = h->ages[ms];
        }
        return;
    }
    if (sc < h->min_score || (sc == h->min_score && age >= h->min_age)) return;
    int ms = h->min_slot;
    h->scores[ms] = sc;
    h->ages[ms]   = age;
    h->toks[ms]   = tok;
    h->idxs[ms]   = idx;
    int nms = 0;
    for (int i = 1; i < RET_TOPK; i++) {
        if (h->scores[i] < h->scores[nms] ||
            (h->scores[i] == h->scores[nms] && h->ages[i] > h->ages[nms])) {
            nms = i;
        }
    }
    h->min_slot  = nms;
    h->min_score = h->scores[nms];
    h->min_age   = h->ages[nms];
}

static inline void topk_finalize(const TopKHeap *h, int head, int thr, RetResult *out) {
    int n = h->count;
    out->n[head] = n;
    out->best_score[head] = (int16_t)thr;
    out->top1_tok[head]   = -1;
    out->top2_tok[head]   = -1;
    out->best_idx[head]   = -1;
    out->best_age[head]   = 0U;
    if (n <= 0) return;

    int b1 = -1, b2 = -1;
    for (int i = 0; i < n; i++) {
        int exc = (int)h->scores[i] - thr;
        if (exc < 1) exc = 1;
        int ww = 1 + ((exc * exc) >> 3);
        if (ww > 255) ww = 255;
        out->tok[head][i] = h->toks[i];
        out->w[head][i]   = (uint16_t)ww;
        if (b1 < 0 || h->scores[i] > h->scores[b1] ||
            (h->scores[i] == h->scores[b1] && h->ages[i] < h->ages[b1])) {
            b2 = b1;
            b1 = i;
        } else if (b2 < 0 || h->scores[i] > h->scores[b2] ||
                   (h->scores[i] == h->scores[b2] && h->ages[i] < h->ages[b2])) {
            b2 = i;
        }
    }
    out->best_score[head] = h->scores[b1];
    out->top1_tok[head]   = (int16_t)h->toks[b1];
    out->best_idx[head]   = (int16_t)h->idxs[b1];
    out->best_age[head]   = h->ages[b1];
    if (b2 >= 0) out->top2_tok[head] = (int16_t)h->toks[b2];
}

static inline void unpack256_bits_to_bytes(const uint64_t w[4], uint8_t *dst) {
    for (int wi = 0; wi < 4; wi++) {
        uint64_t v = w[wi];
        for (int b = 0; b < 8; b++) {
            uint64_t u = BIT_UNPACK8[(v >> (b * 8)) & 0xFFU];
            memcpy(dst + wi * 64 + b * 8, &u, 8);
        }
    }
}

static inline void popcnt_retrieve(
    HDModel *m,
    uint64_t q_pred_sig,
    uint64_t q_cls_sig,
    const uint64_t q_ep[4],
    int v_pred,
    const int ind_cand[IND_HEADS],
    const Config *cfg,
    RetResult *out
) {
    int thr_p = cfg->ret_thr_p;
    int thr_e = cfg->ret_thr_e;
    int thr_j = cfg->ret_thr_j;

    TopKHeap hp, he, hj;
    topk_init(&hp, (int16_t)thr_p);
    topk_init(&he, (int16_t)thr_e);
    topk_init(&hj, (int16_t)thr_j);

    int n_scan = (m->ret_total < (uint32_t)RET_MAX_WIN) ? (int)m->ret_total : RET_MAX_WIN;
    int ret_win = cfg->ret_win;
    int bloom_ws = cfg->bloom_ws;
    uint32_t pos_m1 = (uint32_t)(m->ret_pos - 1);
    uint64_t qe0 = q_ep[0], qe1 = q_ep[1], qe2 = q_ep[2], qe3 = q_ep[3];

    if (n_scan >= 2) {
        const uint64_t * __restrict rp = m->ret_pred_sig;
        const uint64_t * __restrict rc = m->ret_cls_sig;
        const uint8_t  * __restrict rcp = m->ret_cls_pop;
        const uint16_t * __restrict rep = m->ret_ep_pop;
        const uint16_t * __restrict rtok = m->ret_tok;
        for (int idx = 0; idx < n_scan; idx++) {
            int age = (int)(((pos_m1 - (uint32_t)idx) & (uint32_t)RET_WIN_MASK) + 1U);
            if (age < 2 || age > ret_win) continue;
            int s_pred = 64 - __builtin_popcountll(q_pred_sig ^ rp[idx])
                       + (__builtin_popcountll(q_cls_sig & rc[idx]) << 2)
                       - (int)rcp[idx];
            if (s_pred > (int)hp.min_score || (s_pred == (int)hp.min_score && (uint16_t)age < hp.min_age)) {
                topk_push(&hp, (int16_t)s_pred, (uint16_t)age, rtok[idx], (uint16_t)idx);
            }
            if (age > bloom_ws) {
                const uint64_t *ep = m->ret_ep_bloom[idx];
                int inter = __builtin_popcountll(qe0 & ep[0])
                          + __builtin_popcountll(qe1 & ep[1])
                          + __builtin_popcountll(qe2 & ep[2])
                          + __builtin_popcountll(qe3 & ep[3]);
                int s_ep = (inter << 2) - (int)rep[idx];
                if (s_ep > (int)he.min_score || (s_ep == (int)he.min_score && (uint16_t)age < he.min_age)) {
                    topk_push(&he, (int16_t)s_ep, (uint16_t)age, rtok[idx], (uint16_t)idx);
                }
                int s_joint = s_pred + (s_ep >> 1);
                if (s_joint > (int)hj.min_score || (s_joint == (int)hj.min_score && (uint16_t)age < hj.min_age)) {
                    topk_push(&hj, (int16_t)s_joint, (uint16_t)age, rtok[idx], (uint16_t)idx);
                }
            }
        }
    }

    topk_finalize(&hp, 0, thr_p, out);
    topk_finalize(&he, 1, thr_e, out);
    topk_finalize(&hj, 2, thr_j, out);

    int prim_tok = (out->top1_tok[2] >= 0) ? (int)out->top1_tok[2] : (int)out->top1_tok[0];
    int prim_age = (out->top1_tok[2] >= 0) ? (int)out->best_age[2] : (int)out->best_age[0];
    out->primary_tok = prim_tok;
    out->primary_age = prim_age;

    /* Inject zero-noise retrieved features into x_crisp for Layer 2 Tsetlin clauses */
    if (prim_tok >= 0) {
        const uint8_t *hv_r = m->hv_bit0 + (size_t)prim_tok * ROW_STRIDE;
        memcpy(m->x_crisp + CRISP_RET_TOK_OFF, hv_r, CRISP_RET_TOK_LEN);
    } else {
        memset(m->x_crisp + CRISP_RET_TOK_OFF, 0, CRISP_RET_TOK_LEN);
    }

    if (out->best_idx[1] >= 0) {
        if (cfg->ret_feat_mode == 1) {
            const uint8_t *hv_e = m->hv_bit0 + (size_t)out->top1_tok[1] * ROW_STRIDE;
            memcpy(m->x_crisp + CRISP_RET_EP_OFF, hv_e, CRISP_RET_EP_LEN);
        } else {
            unpack256_bits_to_bytes(m->ret_ep_bloom[out->best_idx[1]], m->x_crisp + CRISP_RET_EP_OFF);
        }
    } else {
        memset(m->x_crisp + CRISP_RET_EP_OFF, 0, CRISP_RET_EP_LEN);
    }

    uint8_t *rm = m->x_crisp + CRISP_RET_META_OFF;
    int ep0 = (out->top1_tok[0] >= 0) ? ((int)out->best_score[0] - thr_p) : 0;
    int ep1 = (out->top1_tok[1] >= 0) ? ((int)out->best_score[1] - thr_e) : 0;
    int ep2 = (out->top1_tok[2] >= 0) ? ((int)out->best_score[2] - thr_j) : 0;

    rm[0]  = (uint8_t)(ep0 >= 1);
    rm[1]  = (uint8_t)(ep0 >= 8);
    rm[2]  = (uint8_t)(ep0 >= 16);
    rm[3]  = (uint8_t)(ep0 >= 28);
    rm[4]  = (uint8_t)(ep1 >= 1);
    rm[5]  = (uint8_t)(ep1 >= 8);
    rm[6]  = (uint8_t)(ep1 >= 16);
    rm[7]  = (uint8_t)(ep1 >= 28);
    rm[8]  = (uint8_t)(ep2 >= 1);
    rm[9]  = (uint8_t)(ep2 >= 8);
    rm[10] = (uint8_t)(ep2 >= 16);
    rm[11] = (uint8_t)(ep2 >= 28);

    rm[12] = (uint8_t)(prim_tok >= 0 && prim_age <= 16);
    rm[13] = (uint8_t)(prim_tok >= 0 && prim_age <= 64);
    rm[14] = (uint8_t)(prim_tok >= 0 && prim_age <= 192);
    rm[15] = (uint8_t)(prim_tok >= 0 && prim_age <= 512);

    int e_age = (int)out->best_age[1];
    int e_ok  = (out->top1_tok[1] >= 0);
    rm[16] = (uint8_t)(e_ok && e_age <= 32);
    rm[17] = (uint8_t)(e_ok && e_age <= 96);
    rm[18] = (uint8_t)(e_ok && e_age <= 224);
    rm[19] = (uint8_t)(e_ok && e_age <= 512);

    int t0 = (int)out->top1_tok[0];
    int t1 = (int)out->top1_tok[1];
    int t2 = (int)out->top1_tok[2];
    uint8_t vp_d02 = m->tok_d02[v_pred];
    rm[20] = (uint8_t)(t0 == v_pred);
    rm[21] = (uint8_t)(t1 == v_pred);
    rm[22] = (uint8_t)(t2 == v_pred);
    rm[23] = (uint8_t)(t0 >= 0 && m->tok_d02[t0] == vp_d02);
    rm[24] = (uint8_t)(t1 >= 0 && m->tok_d02[t1] == vp_d02);
    rm[25] = (uint8_t)(t2 >= 0 && m->tok_d02[t2] == vp_d02);
    rm[26] = (uint8_t)(t0 >= 0 && t0 == (int)out->top2_tok[0]);
    rm[27] = (uint8_t)(t1 >= 0 && t1 == (int)out->top2_tok[1]);
    rm[28] = (uint8_t)(t2 >= 0 && t2 == (int)out->top2_tok[2]);
    rm[29] = (uint8_t)(t2 >= 0 && t2 == t0);
    rm[30] = (uint8_t)(t2 >= 0 && t2 == t1);
    int ind_eq = (prim_tok >= 0) &&
                 (prim_tok == ind_cand[0] || prim_tok == ind_cand[1] ||
                  prim_tok == ind_cand[2] || prim_tok == ind_cand[3]);
    rm[31] = (uint8_t)ind_eq;
    m->x_crisp[CRISP_SENTINEL] = 0U;
}

static inline void popcnt_push_story(
    HDModel *m,
    uint64_t q_pred_sig,
    uint64_t q_cls_sig,
    uint8_t q_cls_pop,
    uint16_t tgt,
    const Config *cfg
) {
    if (cfg->eos_id >= 0 && (int)tgt == cfg->eos_id) return;
    int pos = m->ret_pos;
    m->ret_pred_sig[pos] = q_pred_sig;
    m->ret_cls_sig[pos]  = q_cls_sig;
    m->ret_cls_pop[pos]  = q_cls_pop;
    m->ret_ep_bloom[pos][0] = m->bloom_s_bits[0];
    m->ret_ep_bloom[pos][1] = m->bloom_s_bits[1];
    m->ret_ep_bloom[pos][2] = m->bloom_s_bits[2];
    m->ret_ep_bloom[pos][3] = m->bloom_s_bits[3];
    m->ret_ep_pop[pos]   = (uint16_t)m->bloom_s_ones;
    m->ret_tok[pos]      = tgt;
    m->ret_pos = (pos + 1) & RET_WIN_MASK;
    m->ret_total++;
}

static inline void populate_bb_crisp_features(
    HDModel *m,
    int v_pred,
    const int ind_cand[IND_HEADS],
    BBQueryOut *bb_out
) {
    sbb_query(&m->sbb, m->tok_lag0, v_pred, ind_cand, bb_out);
    memcpy(m->x_crisp + CRISP_BB_META_OFF, bb_out->meta_bits, CRISP_BB_META_LEN);

    int ptok = (bb_out->cand[0] >= 0) ? bb_out->cand[0] : bb_out->prim_tok;
    if (ptok >= 0 && ptok < VOCAB_SIZE) {
        memcpy(m->x_crisp + CRISP_BB_PRIM_OFF, m->hv_bit0 + (size_t)ptok * ROW_STRIDE, CRISP_BB_PRIM_LEN);
    } else {
        memset(m->x_crisp + CRISP_BB_PRIM_OFF, 0, CRISP_BB_PRIM_LEN);
    }

    int rtok = (bb_out->rec_tok >= 0) ? bb_out->rec_tok : bb_out->cand[3];
    if (rtok >= 0 && rtok < VOCAB_SIZE) {
        memcpy(m->x_crisp + CRISP_BB_REC_OFF, m->hv_bit0 + (size_t)rtok * ROW_STRIDE, CRISP_BB_REC_LEN);
    } else {
        memset(m->x_crisp + CRISP_BB_REC_OFF, 0, CRISP_BB_REC_LEN);
    }

    int ltok = (bb_out->role_tok >= 0) ? bb_out->role_tok : bb_out->cand[5];
    if (ltok >= 0 && ltok < VOCAB_SIZE) {
        memcpy(m->x_crisp + CRISP_BB_ROLE_OFF, m->hv_bit0 + (size_t)ltok * ROW_STRIDE, CRISP_BB_ROLE_LEN);
    } else {
        memset(m->x_crisp + CRISP_BB_ROLE_OFF, 0, CRISP_BB_ROLE_LEN);
    }
    m->x_crisp[CRISP_SENTINEL] = 0U;
}

static inline int compute_bb_node_vv(
    const HDModel *m,
    const SemFreqTree *tr,
    const BBQueryOut *bb_out,
    int d,
    int node,
    int bb_max_vv,
    int out_act[BB_HEADS],
    int out_bit[BB_HEADS]
) {
    int vv = 0;
    int ctx = bb_out->ctx_bucket;
    for (int h = 0; h < BB_HEADS; h++) {
        if (out_act) out_act[h] = 0;
        if (out_bit) out_bit[h] = 0;
        int vc = bb_out->cand[h];
        if (vc >= 0 && (int)tr->path_nodes[vc][d] == node) {
            int yb = (int)tr->path_bits[vc][d];
            if (out_act) out_act[h] = 1;
            if (out_bit) out_bit[h] = yb;
            int wh = (int)m->bb_wh[h][ctx][d];
            vv += yb ? wh : -wh;
        }
    }
    if (vv < -bb_max_vv) vv = -bb_max_vv;
    if (vv >  bb_max_vv) vv =  bb_max_vv;
    return vv;
}

static inline int select_l2_bucket(
    const HDModel *m,
    int pred_path4,
    int v_pred,
    int ret_primary_tok
) {
    int nb = m->l2_buckets;
    if (nb <= 1) return 0;
    if (m->l2_route == L2_ROUTE_D03) {
        if (nb == 16) return pred_path4;
        if (nb == 8)  return pred_path4 >> 1;
        if (nb == 4)  return pred_path4 >> 2;
        return pred_path4 % nb;
    }
    if (m->l2_route == L2_ROUTE_VPRED) {
        return (int)m->tok_l2_bucket[v_pred];
    }
    if (m->l2_route == L2_ROUTE_RET) {
        int tk = (ret_primary_tok >= 0) ? ret_primary_tok : v_pred;
        return (int)m->tok_l2_bucket[tk];
    }
    return (int)m->tok_l2_bucket[m->tok_lag0];
}

static inline void update_pool_at_node(
    const HDModel *m,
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
    int nfu,
    const int nf_bk[3],
    const uint8_t *is_fired,
    uint32_t *cbits_cache,
    uint8_t *cbits_valid,
    uint64_t *rng
) {
    if (p_upd <= 0) return;
    size_t base = (size_t)bucket * (size_t)pt->C;
    int is_coarse = (band != 2);
    int pool_n = is_coarse ? pt->C : pt->C_fine;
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

    for (int i = 0; i < nfu; i++) {
        uint64_t rg = xorshift64star(rng);
        if ((rg & gmask) >= (uint64_t)p_upd) continue;
        int c = (int)fired[i];
        int old_w = use_i8 ? step_w_i8_row(wrow_i8, c, dir, top_wmax)
                           : step_w_i4_row(wrow_i4, c, dir);
        if (old_w == 0) continue;
        if (tmask == 0ULL || (((rg >> 24) & tmask) == 0ULL)) {
            size_t gid = base + (size_t)c;
            if ((old_w > 0 && dir > 0) || (old_w < 0 && dir < 0)) {
                int bk  = (int)pt->clause_bank[gid];
                int cap = pt->ta_cap[bk];
                int nfb = nf_bk[bk];
                if (cap <= 0 || nfb <= cap || ((int)((rg >> 32) % (uint64_t)nfb) < cap)) {
                    if (!cbits_valid[c]) {
                        cbits_cache[c] = gather_clause_bits(m, pt, gid);
                        cbits_valid[c] = 1U;
                    }
                    ta_type1(pt, gid, cbits_cache[c], rng);
                }
            } else {
                if (!cbits_valid[c]) {
                    cbits_cache[c] = gather_clause_bits(m, pt, gid);
                    cbits_valid[c] = 1U;
                }
                ta_type2(pt, gid, cbits_cache[c], rng);
            }
        }
    }

    uint64_t prod = (uint64_t)pool_n * (uint64_t)p_upd;
    uint64_t r_k  = xorshift64star(rng) & umod;
    int k_trials  = (int)((prod + r_k) >> ush);
    for (int j = 0; j < k_trials; j++) {
        int c = (int)(xorshift64star(rng) & pool_mask);
        if (!is_fired[c]) {
            ta_weaken_unfired(pt, base + (size_t)c, rng);
        }
    }
}

/* ---------- 2-Layer Residual-Boosted Training Loop (Routed L2 + W=512 POPCNT) ---------- */

static void train_epoch(
    HDModel *m,
    const SemFreqTree *tr,
    const uint16_t *tokens,
    size_t n_toks,
    const Config *cfg,
    int cur_ep,
    uint64_t *rng
) {
    if (n_toks < 2) return;
    model_reset_ctx(m, cfg);
    advance_ctx(m, tokens[0], cfg);

    PoolTable *l1_pools[MAX_L1_POOLS];
    int n_l1 = 0;
    if (m->shared_trunk) l1_pools[n_l1++] = &m->trunk;
    l1_pools[n_l1++] = &m->table_a;
    if (m->dual_key)     l1_pools[n_l1++] = &m->table_b;

    int l2_active = (m->l2_buckets > 0 && cur_ep >= cfg->l2_start_ep) ? 1 : 0;
    int use_ret = m->popcnt_ret;
    int use_ret_vote = (m->popcnt_ret && m->ret_vote) ? 1 : 0;
    int use_bb = m->bb_native;
    int use_bb_vote = (m->bb_native && m->bb_vote) ? 1 : 0;
    int track_crisp = (m->l2_buckets > 0 || m->popcnt_ret || use_bb) ? 1 : 0;

    uint16_t fired_l1[MAX_L1_POOLS][C_FULL];
    uint8_t  is_fired_l1[MAX_L1_POOLS][C_FULL];
    uint32_t cbits_l1[MAX_L1_POOLS][C_FULL];
    uint8_t  cvalid_l1[MAX_L1_POOLS][C_FULL];
    memset(is_fired_l1, 0, sizeof(is_fired_l1));

    uint16_t fired_l2[C_FULL];
    uint8_t  is_fired_l2[C_FULL];
    uint32_t cbits_l2[C_FULL];
    uint8_t  cvalid_l2[C_FULL];
    memset(is_fired_l2, 0, sizeof(is_fired_l2));

    const uint64_t base_denom = 4096ULL;
    const uint64_t ind_gate_mask = (base_denom << (cfg->w_shift + cfg->ind_shift)) - 1ULL;
    const uint64_t ret_gate_mask = (base_denom << (cfg->w_shift + cfg->ret_shift)) - 1ULL;
    const uint64_t bb_gate_mask  = (base_denom << (cfg->w_shift + cfg->bb_shift)) - 1ULL;

    const int vmul_m  = cfg->vmul;
    const int vreg_m  = cfg->vreg;
    const int vmul_t  = (cfg->vmul_top  > 0) ? cfg->vmul_top  : cfg->vmul;
    const int vreg_t  = (cfg->vreg_top >= 0) ? cfg->vreg_top  : cfg->vreg;
    const int vmul_f  = (cfg->vmul_fine > 0) ? cfg->vmul_fine : cfg->vmul;
    const int vreg_f  = (cfg->vreg_fine >= 0) ? cfg->vreg_fine : cfg->vreg;

    const int l2_vmul_m = (cfg->l2_vmul > 0) ? cfg->l2_vmul : cfg->vmul;
    const int l2_vreg_m = (cfg->l2_vreg >= 0) ? cfg->l2_vreg : cfg->vreg;
    const int l2_vmul_t = (cfg->l2_vmul_top > 0) ? cfg->l2_vmul_top : vmul_t;
    const int l2_vmul_f = (cfg->l2_vmul_fine > 0) ? cfg->l2_vmul_fine : vmul_f;
    const int l2_vreg_f = (cfg->l2_vreg_fine >= 0) ? cfg->l2_vreg_fine : vreg_f;
    const int l2_max_vv = cfg->l2_max_vv;

    const int ret_reg    = cfg->ret_reg;
    const int ret_max_vv = cfg->ret_max_vv;
    const int bb_max_vv  = cfg->bb_max_vv;
    const int top_wmax   = cfg->top_wmax;
    const int use_ind    = m->induct;
    const int l2_combine = cfg->l2_combine;
    const int l1_loss_mode = cfg->l1_loss_mode;
    const uint16_t * __restrict sig_lut = get_sig_lut(cfg->sig_mode);

    /* Per-pool gate masks for L1 */
    uint64_t gmask_l1[MAX_L1_POOLS][3];
    uint64_t tmask_l1[MAX_L1_POOLS];
    int      ush_l1[MAX_L1_POOLS][3];
    uint64_t umod_l1[MAX_L1_POOLS][3];
    for (int p = 0; p < n_l1; p++) {
        int ws_base = cfg->w_shift + ((l1_pools[p]->role == 1) ? cfg->trunk_w_shift_delta : 0);
        int ts_base = cfg->ta_shift + ((l1_pools[p]->role == 1) ? cfg->trunk_ta_shift_delta : 0);
        if (ws_base < 0) ws_base = 0;
        if (ts_base < 0) ts_base = 0;
        tmask_l1[p] = (ts_base > 0) ? ((1ULL << ts_base) - 1ULL) : 0ULL;
        for (int band = 0; band < 3; band++) {
            int ws = ws_base + ((band == 0 && l1_pools[p]->top_i8) ? cfg->top_w_shift_delta : 0);
            if (ws < 0) ws = 0;
            gmask_l1[p][band] = (base_denom << ws) - 1ULL;
            int ush = 15 + ws + ts_base;
            ush_l1[p][band] = ush;
            umod_l1[p][band] = (1ULL << ush) - 1ULL;
        }
    }

    /* Gate masks for L2 */
    uint64_t gmask_l2[3] = {0, 0, 0};
    uint64_t tmask_l2 = 0;
    int      ush_l2[3] = {15, 15, 15};
    uint64_t umod_l2[3] = {0, 0, 0};
    if (l2_active) {
        int ws2 = cfg->w_shift + cfg->l2_w_shift_delta;
        int ts2 = cfg->ta_shift + cfg->l2_ta_shift_delta;
        if (ws2 < 0) ws2 = 0;
        if (ts2 < 0) ts2 = 0;
        tmask_l2 = (ts2 > 0) ? ((1ULL << ts2) - 1ULL) : 0ULL;
        for (int band = 0; band < 3; band++) {
            int ws = ws2 + ((band == 0 && m->layer2.top_i8) ? cfg->top_w_shift_delta : 0);
            if (ws < 0) ws = 0;
            gmask_l2[band] = (base_denom << ws) - 1ULL;
            int ush = 15 + ws + ts2;
            ush_l2[band] = ush;
            umod_l2[band] = (1ULL << ush) - 1ULL;
        }
    }

    for (size_t t = 1; t < n_toks; t++) {
        uint16_t tgt = tokens[t];
        int bkt_l1[MAX_L1_POOLS];
        int nf_l1_p[MAX_L1_POOLS];
        int nff_l1_p[MAX_L1_POOLS];
        int nfb_l1_p[MAX_L1_POOLS][3];
        int nf_l1_tot = 0, nff_l1_tot = 0;

        int pi = 0;
        if (m->shared_trunk) {
            bkt_l1[pi] = 0;
            nf_l1_p[pi] = eval_l1_pool(m, l1_pools[pi], 0, cfg->tol, fired_l1[pi], &nff_l1_p[pi], nfb_l1_p[pi]);
            nf_l1_tot += nf_l1_p[pi];
            nff_l1_tot += nff_l1_p[pi];
            pi++;
        }
        {
            int b0 = (int)m->tok_bucket[m->tok_lag0];
            bkt_l1[pi] = b0;
            nf_l1_p[pi] = eval_l1_pool(m, l1_pools[pi], b0, cfg->tol, fired_l1[pi], &nff_l1_p[pi], nfb_l1_p[pi]);
            nf_l1_tot += nf_l1_p[pi];
            nff_l1_tot += nff_l1_p[pi];
            pi++;
        }
        if (m->dual_key) {
            int b1 = (int)m->tok_bucket[m->tok_lag1];
            bkt_l1[pi] = b1;
            nf_l1_p[pi] = eval_l1_pool(m, l1_pools[pi], b1, cfg->tol, fired_l1[pi], &nff_l1_p[pi], nfb_l1_p[pi]);
            nf_l1_tot += nf_l1_p[pi];
            nff_l1_tot += nff_l1_p[pi];
            pi++;
        }

        int ind_cand[IND_HEADS] = {-1, -1, -1, -1};
        if (use_ind) {
            ind_lookup(m, ind_cand);
        }

        /* Layer 1 -> Layer 2 Crisp Interface, W=512 POPCNT Retrieval, Entity Blackboard & Routed Layer 2 */
        int bkt_l2 = 0, nf_l2 = 0, nff_l2 = 0;
        int nfb_l2[3] = {0, 0, 0};
        uint16_t walk_nodes[TREE_DEPTH];
        int walk_vote_l1[TREE_DEPTH];
        int walk_valid = 0;
        int v_pred = 0;
        int pred_path4 = 0;
        uint64_t q_pred_sig = 0ULL;
        uint64_t q_cls_sig = 0ULL;
        uint8_t  q_cls_pop = 0U;
        RetResult ret_out;
        ret_out.primary_tok = -1;
        ret_out.primary_age = 0;
        BBQueryOut bb_out;
        bb_out.ctx_bucket = 7;

        if (track_crisp) {
            if (m->l2_iface == 1) {
                v_pred = build_crisp_l2_features(
                    m, tr, l1_pools, n_l1, bkt_l1, fired_l1, nf_l1_p, nff_l1_p,
                    nf_l1_tot, nff_l1_tot, ind_cand, sig_lut,
                    vmul_t, vreg_t, vmul_m, vreg_m, vmul_f, vreg_f,
                    l2_vmul_t, l2_vmul_m, l2_vmul_f, l2_vreg_m, l2_vreg_f, l2_max_vv,
                    cfg, walk_nodes, walk_vote_l1,
                    &pred_path4, &q_pred_sig, &q_cls_sig, &q_cls_pop
                );
                walk_valid = 1;
                if (use_ret) {
                    popcnt_retrieve(m, q_pred_sig, q_cls_sig, m->bloom_s_bits, v_pred, ind_cand, cfg, &ret_out);
                }
                if (use_bb) {
                    populate_bb_crisp_features(m, v_pred, ind_cand, &bb_out);
                }
            } else {
                project_l1_and_bundle_concept(m, n_l1, bkt_l1, fired_l1, nf_l1_p, cfg);
            }
        }

        int step_l2_on = (l2_active && !(cur_ep == 1 && t < cfg->l2_warmup_toks)) ? 1 : 0;
        if (step_l2_on) {
            bkt_l2 = select_l2_bucket(m, pred_path4, v_pred, ret_out.primary_tok);
            nf_l2 = eval_l2_pool(m, bkt_l2, cfg->l2_tol, fired_l2, &nff_l2, nfb_l2);
            for (int i = 0; i < nf_l2; i++) {
                uint16_t c = fired_l2[i];
                is_fired_l2[c] = 1U;
                cvalid_l2[c] = 0U;
            }
        }

        for (int p = 0; p < n_l1; p++) {
            int nfp = nf_l1_p[p];
            for (int i = 0; i < nfp; i++) {
                uint16_t c = fired_l1[p][i];
                is_fired_l1[p][c] = 1U;
                cvalid_l1[p][c] = 0U;
            }
        }

        const uint16_t *pnodes = tr->path_nodes[tgt];
        const uint8_t  *pbits  = tr->path_bits[tgt];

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
            int vote_l1 = 0;
            int nf1_use = 0;
            int vv_l1   = 0;
            if (m->shared_trunk && cfg->trunk_additive) {
                int nfu_tr = is_coarse ? nf_l1_p[0] : nff_l1_p[0];
                int v_tr   = sum_pool_vote_node(l1_pools[0], bkt_l1[0], band, slot_c, slot_b, fired_l1[0], nfu_tr);
                for (int p = 1; p < n_l1; p++) {
                    int nfu = is_coarse ? nf_l1_p[p] : nff_l1_p[p];
                    vote_l1 += sum_pool_vote_node(l1_pools[p], bkt_l1[p], band, slot_c, slot_b, fired_l1[p], nfu);
                    nf1_use += nfu;
                }
                int vv_rt = scale_vote(vote_l1, nf1_use, vmul_d, vreg_d, THRESH_T);
                int vm2 = (band == 0) ? l2_vmul_t : ((band == 1) ? l2_vmul_m : l2_vmul_f);
                int vr2 = (band == 2) ? l2_vreg_f : l2_vreg_m;
                int vv_tr = (nfu_tr > 0) ? scale_vote(v_tr, nfu_tr, vm2, vr2, l2_max_vv) : 0;
                vv_l1 = vv_rt + vv_tr;
                if (vv_l1 < -THRESH_T) vv_l1 = -THRESH_T;
                if (vv_l1 >  THRESH_T) vv_l1 =  THRESH_T;
            } else {
                if (walk_valid && (int)walk_nodes[d] == node) {
                    vote_l1 = walk_vote_l1[d];
                } else {
                    for (int p = 0; p < n_l1; p++) {
                        int nfu = is_coarse ? nf_l1_p[p] : nff_l1_p[p];
                        vote_l1 += sum_pool_vote_node(l1_pools[p], bkt_l1[p], band, slot_c, slot_b, fired_l1[p], nfu);
                    }
                }
                nf1_use = is_coarse ? nf_l1_tot : nff_l1_tot;
                vv_l1   = scale_vote(vote_l1, nf1_use, vmul_d, vreg_d, THRESH_T);
            }

            /* 4-head bitwise induction logit */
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

            /* W=512 POPCNT Conceptual Retrieval Top-8 + Top-1 subtree-gated logit */
            int vv_ret = 0;
            int ret_sw[RET_HEADS]    = {0, 0, 0};
            int ret_tw[RET_HEADS]    = {0, 0, 0};
            int ret_t1_act[RET_HEADS]= {0, 0, 0};
            int ret_t1_bit[RET_HEADS]= {0, 0, 0};
            if (use_ret_vote) {
                for (int h = 0; h < RET_HEADS; h++) {
                    int nh = ret_out.n[h];
                    if (nh <= 0) continue;
                    int sw = 0, tw = 0;
                    for (int k = 0; k < nh; k++) {
                        int vc = (int)ret_out.tok[h][k];
                        if ((int)tr->path_nodes[vc][d] == node) {
                            int wk = (int)ret_out.w[h][k];
                            tw += wk;
                            sw += tr->path_bits[vc][d] ? wk : -wk;
                        }
                    }
                    ret_sw[h] = sw;
                    ret_tw[h] = tw;
                    if (tw > 0) {
                        vv_ret += (sw * (int)m->ret_wh[h][d]) / (tw + ret_reg);
                    }
                    int t1 = (int)ret_out.top1_tok[h];
                    if (t1 >= 0 && (int)tr->path_nodes[t1][d] == node) {
                        int yb = (int)tr->path_bits[t1][d];
                        ret_t1_act[h] = 1;
                        ret_t1_bit[h] = yb;
                        int wt = (int)m->ret_top1_wh[h][d];
                        vv_ret += yb ? wt : -wt;
                    }
                }
                if (vv_ret < -ret_max_vv) vv_ret = -ret_max_vv;
                if (vv_ret >  ret_max_vv) vv_ret =  ret_max_vv;
            }

            /* Blackboard-Native 7-head context-gated active-entity copy & suppression logit */
            int vv_bb = 0;
            int bb_act[BB_HEADS] = {0, 0, 0, 0, 0, 0, 0};
            int bb_bit[BB_HEADS] = {0, 0, 0, 0, 0, 0, 0};
            if (use_bb_vote) {
                vv_bb = compute_bb_node_vv(m, tr, &bb_out, d, node, bb_max_vv, bb_act, bb_bit);
            }

            /* Standalone L1 + Induction logit */
            int vv_l1_ind = vv_l1 + vv_ind;
            if (vv_l1_ind < -THRESH_T) vv_l1_ind = -THRESH_T;
            if (vv_l1_ind >  THRESH_T) vv_l1_ind =  THRESH_T;

            /* Layer 2 critic contribution + Retrieval + Entity Blackboard */
            int vv_tot = vv_l1 + vv_ind + vv_ret + vv_bb;
            int nf2_use = is_coarse ? nf_l2 : nff_l2;
            if (step_l2_on) {
                int vote_l2 = sum_pool_vote_node(&m->layer2, bkt_l2, band, slot_c, slot_b, fired_l2, nf2_use);
                if (l2_combine == 0) {
                    int vm2 = (band == 0) ? l2_vmul_t : ((band == 1) ? l2_vmul_m : l2_vmul_f);
                    int vr2 = (band == 2) ? l2_vreg_f : l2_vreg_m;
                    int vv_l2 = (nf2_use > 0) ? scale_vote(vote_l2, nf2_use, vm2, vr2, l2_max_vv) : 0;
                    vv_tot = vv_l1 + vv_l2 + vv_ind + vv_ret + vv_bb;
                } else {
                    int vv_sum = scale_vote(vote_l1 + vote_l2, nf1_use + nf2_use, vmul_d, vreg_d, THRESH_T);
                    vv_tot = vv_sum + vv_ind + vv_ret + vv_bb;
                }
            }
            if (vv_tot < -THRESH_T) vv_tot = -THRESH_T;
            if (vv_tot >  THRESH_T) vv_tot =  THRESH_T;

            int q_tot = (int)sig_lut[vv_tot + 64];
            int p_upd_joint = (y == 1) ? (4096 - q_tot) : q_tot;
            int p_upd_l1 = p_upd_joint;
            if ((step_l2_on || use_ret_vote || use_bb_vote) && l1_loss_mode == 0) {
                int q_l1 = (int)sig_lut[vv_l1_ind + 64];
                p_upd_l1 = (y == 1) ? (4096 - q_l1) : q_l1;
            }

            /* 0a. Update 4-head induction weights with Stage-1 L1 residual */
            if (use_ind && p_upd_l1 > 0) {
                for (int h = 0; h < IND_HEADS; h++) {
                    if (!ind_active[h]) continue;
                    uint64_t ri = xorshift64star(rng);
                    if ((ri & ind_gate_mask) < (uint64_t)p_upd_l1) {
                        int delta = (ind_bit[h] == y) ? 1 : -1;
                        int nw = (int)m->wh[h][d] + delta;
                        if (nw < 0) nw = 0;
                        if (nw > 64) nw = 64;
                        m->wh[h][d] = (int8_t)nw;
                    }
                }
            }

            /* 0b. Update POPCNT retrieval pointer weights on joint residual error */
            if (use_ret_vote && p_upd_joint > 0) {
                for (int h = 0; h < RET_HEADS; h++) {
                    if (ret_sw[h] != 0) {
                        int sw = ret_sw[h];
                        int abs_sw = (sw < 0) ? -sw : sw;
                        int p_eff = (p_upd_joint * abs_sw) / (ret_tw[h] + ret_reg);
                        if (p_eff > 0) {
                            uint64_t rr = xorshift64star(rng);
                            if ((rr & ret_gate_mask) < (uint64_t)p_eff) {
                                int pred_b = (sw > 0) ? 1 : 0;
                                int nw = (int)m->ret_wh[h][d] + ((pred_b == y) ? 1 : -1);
                                if (nw < 0) nw = 0;
                                if (nw > 64) nw = 64;
                                m->ret_wh[h][d] = (int8_t)nw;
                            }
                        }
                    }
                    if (ret_t1_act[h]) {
                        uint64_t rr = xorshift64star(rng);
                        if ((rr & ret_gate_mask) < (uint64_t)p_upd_joint) {
                            int nw = (int)m->ret_top1_wh[h][d] + ((ret_t1_bit[h] == y) ? 1 : -1);
                            if (nw < 0) nw = 0;
                            if (nw > 64) nw = 64;
                            m->ret_top1_wh[h][d] = (int8_t)nw;
                        }
                    }
                }
            }

            /* 0c. Update Entity Blackboard context-gated copy & suppression pointer weights */
            if (use_bb_vote && p_upd_joint > 0) {
                int bctx = bb_out.ctx_bucket;
                for (int h = 0; h < BB_HEADS; h++) {
                    if (!bb_act[h]) continue;
                    uint64_t rb = xorshift64star(rng);
                    if ((rb & bb_gate_mask) < (uint64_t)p_upd_joint) {
                        int delta = (bb_bit[h] == y) ? 1 : -1;
                        int nw = (int)m->bb_wh[h][bctx][d] + delta;
                        if (h == 6) {
                            /* BB_SUPPRESS is strictly an anti-pointer [-64, 0] */
                            if (nw < -64) nw = -64;
                            if (nw > 0)   nw = 0;
                        } else {
                            if (nw < 0)  nw = 0;
                            if (nw > 64) nw = 64;
                        }
                        m->bb_wh[h][bctx][d] = (int8_t)nw;
                    }
                }
            }

            /* 1. Update Layer 1 pools */
            if (p_upd_l1 > 0) {
                for (int p = 0; p < n_l1; p++) {
                    int nfu = is_coarse ? nf_l1_p[p] : nff_l1_p[p];
                    update_pool_at_node(m, l1_pools[p], bkt_l1[p], band, slot_c, slot_b,
                                        dir, p_upd_l1, top_wmax,
                                        gmask_l1[p][band], tmask_l1[p], ush_l1[p][band], umod_l1[p][band],
                                        fired_l1[p], nfu, nfb_l1_p[p],
                                        is_fired_l1[p], cbits_l1[p], cvalid_l1[p], rng);
                }
            }

            /* 2. Update Layer 2 critic strictly on joint Q12 residual error */
            if (step_l2_on && p_upd_joint > 0) {
                update_pool_at_node(m, &m->layer2, bkt_l2, band, slot_c, slot_b,
                                    dir, p_upd_joint, top_wmax,
                                    gmask_l2[band], tmask_l2, ush_l2[band], umod_l2[band],
                                    fired_l2, nf2_use, nfb_l2,
                                    is_fired_l2, cbits_l2, cvalid_l2, rng);
            }
        }

        for (int p = 0; p < n_l1; p++) {
            int nfp = nf_l1_p[p];
            for (int i = 0; i < nfp; i++) {
                is_fired_l1[p][fired_l1[p][i]] = 0U;
            }
        }
        if (step_l2_on) {
            for (int i = 0; i < nf_l2; i++) {
                is_fired_l2[fired_l2[i]] = 0U;
            }
        }

        /* Strictly causal push: store pre-tgt L1 state paired with revealed tgt token */
        if (use_ret && m->l2_iface == 1) {
            popcnt_push_story(m, q_pred_sig, q_cls_sig, q_cls_pop, tgt, cfg);
        }
        advance_ctx(m, tgt, cfg);
    }
}

/* ---------- Exact Cross-Entropy Evaluation Stream (L1, L1+Ret, Joint) ---------- */

typedef struct {
    uint64_t loss_q32;
    uint64_t l1_only_loss_q32;
    uint64_t l1_ret_loss_q32;
    uint64_t l1_bb_loss_q32;
    uint64_t top_loss_q32;
    uint64_t mid_loss_q32;
    uint64_t coarse_loss_q32;
    uint64_t fine_loss_q32;
    uint64_t l1_top_loss_q32;
    uint64_t l1_mid_loss_q32;
    uint64_t l1_fine_loss_q32;
    uint64_t pred_tokens;
    uint64_t fire_l1_sum;
    uint64_t fire_l1_fine_sum;
    uint64_t fire_l2_sum;
    uint64_t fire_l2_fine_sum;
    uint64_t l2_bank_fire[3];
    uint64_t l2_abs_vv_sum;
    uint64_t ret_abs_vv_sum;
    uint64_t bb_abs_vv_sum;
    uint64_t ind_match_cnt[IND_HEADS];
    uint64_t ind_hit_cnt[IND_HEADS];
    uint64_t ret_match_cnt[RET_HEADS];
    uint64_t ret_top1_hit_cnt[RET_HEADS];
    uint64_t ret_topk_hit_cnt[RET_HEADS];
    int64_t  ret_score_sum[RET_HEADS];
    uint64_t ret_age_sum[RET_HEADS];
    uint64_t bb_match_cnt[BB_HEADS];
    uint64_t bb_hit_cnt[BB_HEADS];
    uint64_t bb_ungr_cnt;
    uint64_t bb_gclash_cnt;
    uint64_t l2_bkt_hits[MAX_L2_BUCKETS];
    uint64_t decode_ns;
    uint64_t fine_zero_cnt;
    uint64_t l2_zero_cnt;
    uint64_t l1_top1_hits;
    uint64_t bloom_s_fill_sum;
    uint64_t bloom_l_fill_sum;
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
    const Config *cfg,
    int use_l2_vote
) {
    EvalResult res;
    memset(&res, 0, sizeof(res));
    res.pred_tokens = (n_toks > 1) ? (uint64_t)(n_toks - 1) : 0ULL;
    if (n_toks < 2) return res;

    model_reset_ctx(m, cfg);
    advance_ctx(m, tokens[0], cfg);

    PoolTable *l1_pools[MAX_L1_POOLS];
    int n_l1 = 0;
    if (m->shared_trunk) l1_pools[n_l1++] = &m->trunk;
    l1_pools[n_l1++] = &m->table_a;
    if (m->dual_key)     l1_pools[n_l1++] = &m->table_b;

    int l2_on = (m->l2_buckets > 0 && use_l2_vote) ? 1 : 0;
    int use_ret = m->popcnt_ret;
    int use_ret_vote = (m->popcnt_ret && m->ret_vote) ? 1 : 0;
    int use_bb = m->bb_native;
    int use_bb_vote = (m->bb_native && m->bb_vote) ? 1 : 0;
    int track_crisp = (l2_on || use_ret || use_bb) ? 1 : 0;

    uint16_t fired_l1[MAX_L1_POOLS][C_FULL];
    uint16_t fired_l2[C_FULL];

    const int vmul_m  = cfg->vmul;
    const int vreg_m  = cfg->vreg;
    const int vmul_t  = (cfg->vmul_top  > 0) ? cfg->vmul_top  : cfg->vmul;
    const int vreg_t  = (cfg->vreg_top >= 0) ? cfg->vreg_top  : cfg->vreg;
    const int vmul_f  = (cfg->vmul_fine > 0) ? cfg->vmul_fine : cfg->vmul;
    const int vreg_f  = (cfg->vreg_fine >= 0) ? cfg->vreg_fine : cfg->vreg;

    const int l2_vmul_m = (cfg->l2_vmul > 0) ? cfg->l2_vmul : cfg->vmul;
    const int l2_vreg_m = (cfg->l2_vreg >= 0) ? cfg->l2_vreg : cfg->vreg;
    const int l2_vmul_t = (cfg->l2_vmul_top > 0) ? cfg->l2_vmul_top : vmul_t;
    const int l2_vmul_f = (cfg->l2_vmul_fine > 0) ? cfg->l2_vmul_fine : vmul_f;
    const int l2_vreg_f = (cfg->l2_vreg_fine >= 0) ? cfg->l2_vreg_fine : vreg_f;
    const int l2_max_vv = cfg->l2_max_vv;
    const int l2_combine = cfg->l2_combine;
    const int ret_reg    = cfg->ret_reg;
    const int ret_max_vv = cfg->ret_max_vv;
    const int bb_max_vv  = cfg->bb_max_vv;
    const int use_ind = m->induct;
    const uint16_t * __restrict sig_lut = get_sig_lut(cfg->sig_mode);

    uint64_t t0 = now_ns();

    for (size_t t = 1; t < n_toks; t++) {
        uint16_t tgt = tokens[t];
        int bkt_l1[MAX_L1_POOLS];
        int nf_l1_p[MAX_L1_POOLS];
        int nff_l1_p[MAX_L1_POOLS];
        int nf_l1 = 0, nff_l1 = 0;

        int pi = 0;
        if (m->shared_trunk) {
            bkt_l1[pi] = 0;
            nf_l1_p[pi] = eval_l1_pool(m, l1_pools[pi], 0, cfg->tol, fired_l1[pi], &nff_l1_p[pi], NULL);
            nf_l1 += nf_l1_p[pi];
            nff_l1 += nff_l1_p[pi];
            pi++;
        }
        {
            int b0 = (int)m->tok_bucket[m->tok_lag0];
            bkt_l1[pi] = b0;
            nf_l1_p[pi] = eval_l1_pool(m, l1_pools[pi], b0, cfg->tol, fired_l1[pi], &nff_l1_p[pi], NULL);
            nf_l1 += nf_l1_p[pi];
            nff_l1 += nff_l1_p[pi];
            pi++;
        }
        if (m->dual_key) {
            int b1 = (int)m->tok_bucket[m->tok_lag1];
            bkt_l1[pi] = b1;
            nf_l1_p[pi] = eval_l1_pool(m, l1_pools[pi], b1, cfg->tol, fired_l1[pi], &nff_l1_p[pi], NULL);
            nf_l1 += nf_l1_p[pi];
            nff_l1 += nff_l1_p[pi];
            pi++;
        }
        res.fire_l1_sum += (uint64_t)nf_l1;
        res.fire_l1_fine_sum += (uint64_t)nff_l1;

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

        int bkt_l2 = 0, nf_l2 = 0, nff_l2 = 0;
        int nfb_l2[3] = {0, 0, 0};
        uint16_t walk_nodes[TREE_DEPTH];
        int walk_vote_l1[TREE_DEPTH];
        int walk_valid = 0;
        int v_pred = 0;
        int pred_path4 = 0;
        uint64_t q_pred_sig = 0ULL;
        uint64_t q_cls_sig = 0ULL;
        uint8_t  q_cls_pop = 0U;
        RetResult ret_out;
        ret_out.primary_tok = -1;
        ret_out.primary_age = 0;
        BBQueryOut bb_out;
        bb_out.ctx_bucket = 7;

        if (track_crisp) {
            if (m->l2_iface == 1) {
                v_pred = build_crisp_l2_features(
                    m, tr, l1_pools, n_l1, bkt_l1, fired_l1, nf_l1_p, nff_l1_p,
                    nf_l1, nff_l1, ind_cand, sig_lut,
                    vmul_t, vreg_t, vmul_m, vreg_m, vmul_f, vreg_f,
                    l2_vmul_t, l2_vmul_m, l2_vmul_f, l2_vreg_m, l2_vreg_f, l2_max_vv,
                    cfg, walk_nodes, walk_vote_l1,
                    &pred_path4, &q_pred_sig, &q_cls_sig, &q_cls_pop
                );
                walk_valid = 1;
                if (v_pred == (int)tgt) res.l1_top1_hits++;
                res.bloom_s_fill_sum += (uint64_t)m->bloom_s_ones;
                res.bloom_l_fill_sum += (uint64_t)m->bloom_l_ones;
                if (use_ret) {
                    popcnt_retrieve(m, q_pred_sig, q_cls_sig, m->bloom_s_bits, v_pred, ind_cand, cfg, &ret_out);
                    for (int h = 0; h < RET_HEADS; h++) {
                        if (ret_out.n[h] > 0) {
                            res.ret_match_cnt[h]++;
                            res.ret_score_sum[h] += (int64_t)ret_out.best_score[h];
                            res.ret_age_sum[h]   += (uint64_t)ret_out.best_age[h];
                            if ((int)ret_out.top1_tok[h] == (int)tgt) res.ret_top1_hit_cnt[h]++;
                            for (int k = 0; k < ret_out.n[h]; k++) {
                                if (ret_out.tok[h][k] == tgt) {
                                    res.ret_topk_hit_cnt[h]++;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (use_bb) {
                    populate_bb_crisp_features(m, v_pred, ind_cand, &bb_out);
                    if (bb_out.vpred_ungr) res.bb_ungr_cnt++;
                    if (bb_out.vpred_gclash) res.bb_gclash_cnt++;
                    for (int h = 0; h < BB_HEADS; h++) {
                        if (bb_out.cand[h] >= 0) {
                            res.bb_match_cnt[h]++;
                            if (bb_out.cand[h] == (int)tgt) res.bb_hit_cnt[h]++;
                        }
                    }
                }
            } else {
                project_l1_and_bundle_concept(m, n_l1, bkt_l1, fired_l1, nf_l1_p, cfg);
            }
        }
        if (l2_on) {
            bkt_l2 = select_l2_bucket(m, pred_path4, v_pred, ret_out.primary_tok);
            if (bkt_l2 >= 0 && bkt_l2 < MAX_L2_BUCKETS) res.l2_bkt_hits[bkt_l2]++;
            nf_l2 = eval_l2_pool(m, bkt_l2, cfg->l2_tol, fired_l2, &nff_l2, nfb_l2);
            res.fire_l2_sum += (uint64_t)nf_l2;
            res.fire_l2_fine_sum += (uint64_t)nff_l2;
            res.l2_bank_fire[0] += (uint64_t)nfb_l2[0];
            res.l2_bank_fire[1] += (uint64_t)nfb_l2[1];
            res.l2_bank_fire[2] += (uint64_t)nfb_l2[2];
            if (nf_l2 == 0) res.l2_zero_cnt++;
        }
        if ((nff_l1 + nff_l2) == 0) res.fine_zero_cnt++;

        const uint16_t *pnodes = tr->path_nodes[tgt];
        const uint8_t  *pbits  = tr->path_bits[tgt];

        uint64_t t_loss = 0ULL, m_loss = 0ULL, f_loss = 0ULL;
        uint64_t l1_t_loss = 0ULL, l1_m_loss = 0ULL, l1_f_loss = 0ULL;
        uint64_t l1_ret_loss = 0ULL, l1_bb_loss = 0ULL;

        for (int d = 0; d < TREE_DEPTH; d++) {
            int node   = (int)pnodes[d];
            int y      = (int)pbits[d];
            int band   = (int)tr->node_band[node];
            int slot_c = (int)tr->node_slot[node];
            int slot_b = (int)tr->node_band_slot[node];
            int is_coarse = (band != 2);

            int vmul_d  = (band == 0) ? vmul_t : ((band == 1) ? vmul_m : vmul_f);
            int vreg_d  = (band == 0) ? vreg_t : ((band == 1) ? vreg_m : vreg_f);
            int vote_l1 = 0;
            int nf1_use = 0;
            int vv_l1   = 0;
            if (m->shared_trunk && cfg->trunk_additive) {
                int nfu_tr = is_coarse ? nf_l1_p[0] : nff_l1_p[0];
                int v_tr   = sum_pool_vote_node(l1_pools[0], bkt_l1[0], band, slot_c, slot_b, fired_l1[0], nfu_tr);
                for (int p = 1; p < n_l1; p++) {
                    int nfu = is_coarse ? nf_l1_p[p] : nff_l1_p[p];
                    vote_l1 += sum_pool_vote_node(l1_pools[p], bkt_l1[p], band, slot_c, slot_b, fired_l1[p], nfu);
                    nf1_use += nfu;
                }
                int vv_rt = scale_vote(vote_l1, nf1_use, vmul_d, vreg_d, THRESH_T);
                int vm2 = (band == 0) ? l2_vmul_t : ((band == 1) ? l2_vmul_m : l2_vmul_f);
                int vr2 = (band == 2) ? l2_vreg_f : l2_vreg_m;
                int vv_tr = (nfu_tr > 0) ? scale_vote(v_tr, nfu_tr, vm2, vr2, l2_max_vv) : 0;
                vv_l1 = vv_rt + vv_tr;
                if (vv_l1 < -THRESH_T) vv_l1 = -THRESH_T;
                if (vv_l1 >  THRESH_T) vv_l1 =  THRESH_T;
            } else {
                if (walk_valid && (int)walk_nodes[d] == node) {
                    vote_l1 = walk_vote_l1[d];
                } else {
                    for (int p = 0; p < n_l1; p++) {
                        int nfu = is_coarse ? nf_l1_p[p] : nff_l1_p[p];
                        vote_l1 += sum_pool_vote_node(l1_pools[p], bkt_l1[p], band, slot_c, slot_b, fired_l1[p], nfu);
                    }
                }
                nf1_use = is_coarse ? nf_l1 : nff_l1;
                vv_l1   = scale_vote(vote_l1, nf1_use, vmul_d, vreg_d, THRESH_T);
            }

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

            int vv_ret = 0;
            if (use_ret_vote) {
                for (int h = 0; h < RET_HEADS; h++) {
                    int nh = ret_out.n[h];
                    if (nh <= 0) continue;
                    int sw = 0, tw = 0;
                    for (int k = 0; k < nh; k++) {
                        int vc = (int)ret_out.tok[h][k];
                        if ((int)tr->path_nodes[vc][d] == node) {
                            int wk = (int)ret_out.w[h][k];
                            tw += wk;
                            sw += tr->path_bits[vc][d] ? wk : -wk;
                        }
                    }
                    if (tw > 0) {
                        vv_ret += (sw * (int)m->ret_wh[h][d]) / (tw + ret_reg);
                    }
                    int t1 = (int)ret_out.top1_tok[h];
                    if (t1 >= 0 && (int)tr->path_nodes[t1][d] == node) {
                        int wt = (int)m->ret_top1_wh[h][d];
                        vv_ret += tr->path_bits[t1][d] ? wt : -wt;
                    }
                }
                if (vv_ret < -ret_max_vv) vv_ret = -ret_max_vv;
                if (vv_ret >  ret_max_vv) vv_ret =  ret_max_vv;
                res.ret_abs_vv_sum += (uint64_t)(vv_ret < 0 ? -vv_ret : vv_ret);
            }

            int vv_bb = 0;
            if (use_bb_vote) {
                vv_bb = compute_bb_node_vv(m, tr, &bb_out, d, node, bb_max_vv, NULL, NULL);
                res.bb_abs_vv_sum += (uint64_t)(vv_bb < 0 ? -vv_bb : vv_bb);
            }

            int vv_l1_ind = vv_l1 + vv_ind;
            if (vv_l1_ind < -THRESH_T) vv_l1_ind = -THRESH_T;
            if (vv_l1_ind >  THRESH_T) vv_l1_ind =  THRESH_T;

            int vv_l1_ret = vv_l1 + vv_ind + vv_ret;
            if (vv_l1_ret < -THRESH_T) vv_l1_ret = -THRESH_T;
            if (vv_l1_ret >  THRESH_T) vv_l1_ret =  THRESH_T;

            int vv_l1_bb = vv_l1 + vv_ind + vv_ret + vv_bb;
            if (vv_l1_bb < -THRESH_T) vv_l1_bb = -THRESH_T;
            if (vv_l1_bb >  THRESH_T) vv_l1_bb =  THRESH_T;

            int vv_tot = vv_l1_bb;
            if (l2_on) {
                int nf2_use = is_coarse ? nf_l2 : nff_l2;
                int vote_l2 = sum_pool_vote_node(&m->layer2, bkt_l2, band, slot_c, slot_b, fired_l2, nf2_use);
                if (l2_combine == 0) {
                    int vm2 = (band == 0) ? l2_vmul_t : ((band == 1) ? l2_vmul_m : l2_vmul_f);
                    int vr2 = (band == 2) ? l2_vreg_f : l2_vreg_m;
                    int vv_l2 = (nf2_use > 0) ? scale_vote(vote_l2, nf2_use, vm2, vr2, l2_max_vv) : 0;
                    res.l2_abs_vv_sum += (uint64_t)(vv_l2 < 0 ? -vv_l2 : vv_l2);
                    vv_tot = vv_l1 + vv_l2 + vv_ind + vv_ret + vv_bb;
                } else {
                    int vv_sum = scale_vote(vote_l1 + vote_l2, nf1_use + nf2_use, vmul_d, vreg_d, THRESH_T);
                    int diff = vv_sum - vv_l1;
                    res.l2_abs_vv_sum += (uint64_t)(diff < 0 ? -diff : diff);
                    vv_tot = vv_sum + vv_ind + vv_ret + vv_bb;
                }
                if (vv_tot < -THRESH_T) vv_tot = -THRESH_T;
                if (vv_tot >  THRESH_T) vv_tot =  THRESH_T;
            }

            /* CRITICAL: Ground-truth branch probability ONLY. Never max(q, 4096 - q). */
            int q_tot  = (int)sig_lut[vv_tot + 64];
            int pq_tot = (y == 1) ? q_tot : (4096 - q_tot);
            uint64_t nll_tot = NLL_Q32_LUT[pq_tot];

            int q_l1   = (int)sig_lut[vv_l1_ind + 64];
            int pq_l1  = (y == 1) ? q_l1 : (4096 - q_l1);
            uint64_t nll_l1 = NLL_Q32_LUT[pq_l1];

            int q_ret  = (int)sig_lut[vv_l1_ret + 64];
            int pq_ret = (y == 1) ? q_ret : (4096 - q_ret);
            l1_ret_loss += NLL_Q32_LUT[pq_ret];

            int q_bb   = (int)sig_lut[vv_l1_bb + 64];
            int pq_bb  = (y == 1) ? q_bb : (4096 - q_bb);
            l1_bb_loss += NLL_Q32_LUT[pq_bb];

            if (band == 0) {
                t_loss += nll_tot;
                l1_t_loss += nll_l1;
            } else if (band == 1) {
                m_loss += nll_tot;
                l1_m_loss += nll_l1;
            } else {
                f_loss += nll_tot;
                l1_f_loss += nll_l1;
            }
        }

        res.top_loss_q32      += t_loss;
        res.mid_loss_q32      += m_loss;
        res.coarse_loss_q32   += (t_loss + m_loss);
        res.fine_loss_q32     += f_loss;
        res.loss_q32          += (t_loss + m_loss + f_loss);
        res.l1_top_loss_q32   += l1_t_loss;
        res.l1_mid_loss_q32   += l1_m_loss;
        res.l1_fine_loss_q32  += l1_f_loss;
        res.l1_only_loss_q32  += (l1_t_loss + l1_m_loss + l1_f_loss);
        res.l1_ret_loss_q32   += l1_ret_loss;
        res.l1_bb_loss_q32    += l1_bb_loss;

        if (use_ret && m->l2_iface == 1) {
            popcnt_push_story(m, q_pred_sig, q_cls_sig, q_cls_pop, tgt, cfg);
        }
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

static uint64_t compute_weight_hash(const HDModel *m) {
    uint64_t h = 14695981039346656037ULL;
    if (m->shared_trunk)   h = hash_pool_fnv1a(h, &m->trunk);
    h = hash_pool_fnv1a(h, &m->table_a);
    if (m->dual_key)       h = hash_pool_fnv1a(h, &m->table_b);
    if (m->l2_buckets > 0) h = hash_pool_fnv1a(h, &m->layer2);
    if (m->induct) {
        h = hash_bytes_fnv1a(h, (const uint8_t *)m->wh, sizeof(m->wh));
    }
    if (m->popcnt_ret && m->ret_vote) {
        h = hash_bytes_fnv1a(h, (const uint8_t *)m->ret_wh, sizeof(m->ret_wh));
        h = hash_bytes_fnv1a(h, (const uint8_t *)m->ret_top1_wh, sizeof(m->ret_top1_wh));
    }
    if (m->bb_native && m->bb_vote) {
        h = hash_bytes_fnv1a(h, (const uint8_t *)m->bb_wh, sizeof(m->bb_wh));
    }
    return h;
}

typedef struct {
    uint64_t l1_polar_sum, l1_polar_den, l1_inc, l1_c_tot;
    uint64_t l2_polar_sum, l2_polar_den, l2_inc, l2_c_tot;
    uint64_t l2_bank_inc[3];
} TAStats;

static void accum_pool_stats(const PoolTable *pt, uint64_t *psum_out, uint64_t *pden_out,
                             uint64_t *inc_out, uint64_t *ctot_out, uint64_t binc[3]) {
    size_t tot_c = (size_t)pt->num_buckets * (size_t)pt->C;
    uint64_t psum = 0ULL, inc = 0ULL;
    for (size_t gid = 0; gid < tot_c; gid++) {
        uint8_t bk = pt->clause_bank[gid];
        const int8_t *tp = pt->ta_pos + gid * CLAUSE_L;
        const int8_t *tn = pt->ta_neg + gid * CLAUSE_L;
        for (int l = 0; l < CLAUSE_L; l++) {
            int p = (int)tp[l];
            int n = (int)tn[l];
            psum += (uint64_t)(p < 0 ? -p : p);
            psum += (uint64_t)(n < 0 ? -n : n);
            int add = (p >= 0 ? 1 : 0) + (n >= 0 ? 1 : 0);
            if (add) {
                inc += (uint64_t)add;
                if (binc) binc[bk] += (uint64_t)add;
            }
        }
    }
    *psum_out += psum;
    *pden_out += (uint64_t)tot_c * (uint64_t)(CLAUSE_L * 2);
    *inc_out  += inc;
    *ctot_out += (uint64_t)tot_c;
}

static TAStats compute_ta_stats(const HDModel *m) {
    TAStats st;
    memset(&st, 0, sizeof(st));
    if (m->shared_trunk) accum_pool_stats(&m->trunk, &st.l1_polar_sum, &st.l1_polar_den, &st.l1_inc, &st.l1_c_tot, NULL);
    accum_pool_stats(&m->table_a, &st.l1_polar_sum, &st.l1_polar_den, &st.l1_inc, &st.l1_c_tot, NULL);
    if (m->dual_key)     accum_pool_stats(&m->table_b, &st.l1_polar_sum, &st.l1_polar_den, &st.l1_inc, &st.l1_c_tot, NULL);
    if (m->l2_buckets > 0) {
        accum_pool_stats(&m->layer2, &st.l2_polar_sum, &st.l2_polar_den, &st.l2_inc, &st.l2_c_tot, st.l2_bank_inc);
    }
    return st;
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
            if ((r >> 8) & 1ULL) {
                tp[l] = 64;
                ip |= (uint16_t)(1U << l);
            } else {
                tn[l] = 64;
                in |= (uint16_t)(1U << l);
            }
        }
        pt->inc_pos[gid] = ip;
        pt->inc_neg[gid] = in;
        rebuild_act_lit(pt, gid);
    }
}

static void populate_synthetic_literals(HDModel *m, int k_per_clause, uint64_t seed) {
    uint64_t st = seed ^ 0x123456789ABCDEF0ULL;
    if (m->shared_trunk)   populate_pool_synthetic(&m->trunk,   k_per_clause, &st);
    populate_pool_synthetic(&m->table_a, k_per_clause, &st);
    if (m->dual_key)       populate_pool_synthetic(&m->table_b, k_per_clause, &st);
    if (m->l2_buckets > 0) populate_pool_synthetic(&m->layer2,  k_per_clause, &st);
}

/* ---------- CLI Entry Point ---------- */

int main(int argc, char **argv) {
    init_tables();

    Config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.dim = 4096;
    cfg.buckets = 16;
    cfg.shared_trunk = 0;
    cfg.dual_key = 1;
    cfg.top_i8 = 1;
    cfg.trunk_top_i8 = -1;
    cfg.top_wmax = 31;
    cfg.ctx_mode = CTX_4GRAM_SLOW;
    cfg.b0 = -1; cfg.b1 = -1; cfg.b2 = -1;
    cfg.tol = 0;
    cfg.slow_sh = 4;

    /* Layer 2 defaults */
    cfg.l2_buckets = 1;
    cfg.l2_clauses = C_HALF;
    cfg.l2_dim = 1024;
    cfg.l2_top_i8 = -1;
    cfg.l2_b0 = -1; cfg.l2_b1 = -1; cfg.l2_b2 = -1;
    cfg.l2_b2_pure_concept = 0;
    cfg.l2_tol = 0;
    cfg.concept_sh = 3;
    cfg.concept_perm = 0;
    cfg.l2_combine = 0;
    cfg.l1_loss_mode = 0;
    cfg.l2_start_ep = 1;
    cfg.l2_vmul = -1;
    cfg.l2_vreg = -1;
    cfg.l2_vmul_top = -1;
    cfg.l2_vmul_fine = -1;
    cfg.l2_vreg_fine = -1;
    cfg.l2_max_vv = 48;
    cfg.l2_k_nf0 = 6;
    cfg.l2_k_nf1 = 8;
    cfg.l2_k_nf2 = 8;
    cfg.l2_ta_cap0 = 3;
    cfg.l2_ta_cap1 = 6;
    cfg.l2_ta_cap2 = 3;
    cfg.l2_w_shift_delta = 0;
    cfg.l2_ta_shift_delta = 0;
    cfg.l2_k_mem_cur = 1;
    cfg.l2_k_fgt_cur = 2;
    cfg.l2_k_t2_cur  = 1;
    cfg.l2_k_mem_con = 3;
    cfg.l2_k_fgt_con = 1;
    cfg.l2_k_t2_con  = 2;
    cfg.l2_concept_src = 0;
    cfg.l2_iface = 1;
    cfg.l2_route = L2_ROUTE_D03;
    cfg.l2_warmup_toks = 0;
    cfg.crisp_skip_lag0 = 0;
    cfg.crisp_use_ind = 1;
    cfg.bloom_ws = 8;
    cfg.bloom_wl = 32;
    cfg.bloom_k = 1;

    cfg.popcnt_ret = 0;
    cfg.ret_win = RET_MAX_WIN;
    cfg.ret_vote = 1;
    cfg.ret_feat_mode = 0;
    cfg.ret_thr_p = 44;
    cfg.ret_thr_e = 10;
    cfg.ret_thr_j = 50;
    cfg.ret_reg = 16;
    cfg.ret_shift = 5;
    cfg.ret_max_vv = 32;

    cfg.bb_native = 1;
    cfg.bb_vote = 1;
    cfg.bb_shift = 3;
    cfg.bb_max_vv = 40;

    cfg.sig_mode = 1; /* SIG_LUT_12 */
    cfg.vmul = 16;
    cfg.vreg = 4;
    cfg.vmul_top = 8;
    cfg.vreg_top = 4;
    cfg.vmul_fine = 18;
    cfg.vreg_fine = 2;
    cfg.q_gate = 1;
    cfg.induct = 1;
    cfg.ind_win = 1024;
    cfg.ind_shift = 5;
    cfg.k_mem_crisp = 1; cfg.k_fgt_crisp = 2; cfg.k_t2_crisp = 1;
    cfg.k_mem_slow  = 3; cfg.k_fgt_slow  = 1; cfg.k_t2_slow  = 2;
    cfg.k_nf0 = 7; cfg.k_nf1 = 9; cfg.k_nf2 = 9;
    cfg.trunk_k_nf0 = -1; cfg.trunk_k_nf1 = -1; cfg.trunk_k_nf2 = -1;
    cfg.w_shift = 0;
    cfg.top_w_shift_delta = -1;
    cfg.trunk_w_shift_delta = 1;
    cfg.ta_shift = 0;
    cfg.trunk_ta_shift_delta = 1;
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

    const char *train_path = "data/train_bpe512.u16";
    const char *val_path   = "data/val_bpe512.u16";
    const char *tree_path  = "data/semfreq_tree.bin";
    const char *rank_path  = "data/tok_rank.u16";
    const char *arm_name   = "hd_v9_run";
    const char *load_ckpt  = NULL;
    const char *save_ckpt  = NULL;
    uint64_t val_bytes     = 276519ULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--arm") == 0 && i + 1 < argc) arm_name = argv[++i];
        else if (strcmp(argv[i], "--dim") == 0 && i + 1 < argc) cfg.dim = atoi(argv[++i]);
        else if (strcmp(argv[i], "--buckets") == 0 && i + 1 < argc) cfg.buckets = atoi(argv[++i]);
        else if (strcmp(argv[i], "--shared-trunk") == 0 && i + 1 < argc) cfg.shared_trunk = atoi(argv[++i]);
        else if (strcmp(argv[i], "--trunk-additive") == 0 && i + 1 < argc) cfg.trunk_additive = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dual-key") == 0 && i + 1 < argc) cfg.dual_key = atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-i8") == 0 && i + 1 < argc) cfg.top_i8 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--trunk-top-i8") == 0 && i + 1 < argc) cfg.trunk_top_i8 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-wmax") == 0 && i + 1 < argc) cfg.top_wmax = atoi(argv[++i]);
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
        else if (strcmp(argv[i], "--tol") == 0 && i + 1 < argc) cfg.tol = atoi(argv[++i]);
        else if (strcmp(argv[i], "--slow-sh") == 0 && i + 1 < argc) cfg.slow_sh = atoi(argv[++i]);
        /* Layer 2 CLI flags */
        else if (strcmp(argv[i], "--l2-buckets") == 0 && i + 1 < argc) cfg.l2_buckets = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-clauses") == 0 && i + 1 < argc) cfg.l2_clauses = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-dim") == 0 && i + 1 < argc) cfg.l2_dim = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-top-i8") == 0 && i + 1 < argc) cfg.l2_top_i8 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-b0") == 0 && i + 1 < argc) cfg.l2_b0 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-b1") == 0 && i + 1 < argc) cfg.l2_b1 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-b2") == 0 && i + 1 < argc) cfg.l2_b2 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-b2-pure-concept") == 0 && i + 1 < argc) cfg.l2_b2_pure_concept = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-tol") == 0 && i + 1 < argc) cfg.l2_tol = atoi(argv[++i]);
        else if (strcmp(argv[i], "--concept-sh") == 0 && i + 1 < argc) cfg.concept_sh = atoi(argv[++i]);
        else if (strcmp(argv[i], "--concept-perm") == 0 && i + 1 < argc) cfg.concept_perm = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-combine") == 0 && i + 1 < argc) cfg.l2_combine = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l1-loss-mode") == 0 && i + 1 < argc) cfg.l1_loss_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-start-ep") == 0 && i + 1 < argc) cfg.l2_start_ep = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-vmul") == 0 && i + 1 < argc) cfg.l2_vmul = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-vreg") == 0 && i + 1 < argc) cfg.l2_vreg = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-vmul-top") == 0 && i + 1 < argc) cfg.l2_vmul_top = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-vmul-fine") == 0 && i + 1 < argc) cfg.l2_vmul_fine = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-vreg-fine") == 0 && i + 1 < argc) cfg.l2_vreg_fine = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-max-vv") == 0 && i + 1 < argc) cfg.l2_max_vv = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-k-nf0") == 0 && i + 1 < argc) cfg.l2_k_nf0 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-k-nf1") == 0 && i + 1 < argc) cfg.l2_k_nf1 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-k-nf2") == 0 && i + 1 < argc) cfg.l2_k_nf2 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-ta-cap0") == 0 && i + 1 < argc) cfg.l2_ta_cap0 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-ta-cap1") == 0 && i + 1 < argc) cfg.l2_ta_cap1 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-ta-cap2") == 0 && i + 1 < argc) cfg.l2_ta_cap2 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-w-shift-delta") == 0 && i + 1 < argc) cfg.l2_w_shift_delta = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-ta-shift-delta") == 0 && i + 1 < argc) cfg.l2_ta_shift_delta = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-k-mem-cur") == 0 && i + 1 < argc) cfg.l2_k_mem_cur = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-k-fgt-cur") == 0 && i + 1 < argc) cfg.l2_k_fgt_cur = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-k-t2-cur") == 0 && i + 1 < argc) cfg.l2_k_t2_cur = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-k-mem-con") == 0 && i + 1 < argc) cfg.l2_k_mem_con = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-k-fgt-con") == 0 && i + 1 < argc) cfg.l2_k_fgt_con = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-k-t2-con") == 0 && i + 1 < argc) cfg.l2_k_t2_con = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-concept-src") == 0 && i + 1 < argc) cfg.l2_concept_src = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-iface") == 0 && i + 1 < argc) cfg.l2_iface = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-route") == 0 && i + 1 < argc) {
            const char *s = argv[++i];
            if (strcmp(s, "lag0") == 0 || strcmp(s, "0") == 0)       cfg.l2_route = L2_ROUTE_LAG0;
            else if (strcmp(s, "d03") == 0 || strcmp(s, "1") == 0)   cfg.l2_route = L2_ROUTE_D03;
            else if (strcmp(s, "vpred") == 0 || strcmp(s, "2") == 0) cfg.l2_route = L2_ROUTE_VPRED;
            else if (strcmp(s, "ret") == 0 || strcmp(s, "3") == 0)   cfg.l2_route = L2_ROUTE_RET;
            else { fprintf(stderr, "Unknown --l2-route: %s\n", s); return 1; }
        }
        else if (strcmp(argv[i], "--l2-warmup-toks") == 0 && i + 1 < argc) cfg.l2_warmup_toks = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--crisp-skip-lag0") == 0 && i + 1 < argc) cfg.crisp_skip_lag0 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--crisp-use-ind") == 0 && i + 1 < argc) cfg.crisp_use_ind = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bloom-ws") == 0 && i + 1 < argc) cfg.bloom_ws = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bloom-wl") == 0 && i + 1 < argc) cfg.bloom_wl = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bloom-k") == 0 && i + 1 < argc) cfg.bloom_k = atoi(argv[++i]);
        /* POPCNT Conceptual Retrieval CLI flags */
        else if (strcmp(argv[i], "--popcnt-ret") == 0 && i + 1 < argc) cfg.popcnt_ret = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ret-win") == 0 && i + 1 < argc) cfg.ret_win = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ret-vote") == 0 && i + 1 < argc) cfg.ret_vote = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ret-feat-mode") == 0 && i + 1 < argc) cfg.ret_feat_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ret-thr-p") == 0 && i + 1 < argc) cfg.ret_thr_p = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ret-thr-e") == 0 && i + 1 < argc) cfg.ret_thr_e = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ret-thr-j") == 0 && i + 1 < argc) cfg.ret_thr_j = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ret-reg") == 0 && i + 1 < argc) cfg.ret_reg = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ret-shift") == 0 && i + 1 < argc) cfg.ret_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ret-max-vv") == 0 && i + 1 < argc) cfg.ret_max_vv = atoi(argv[++i]);
        /* Blackboard-Native Entity CLI flags */
        else if (strcmp(argv[i], "--bb-native") == 0 && i + 1 < argc) cfg.bb_native = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bb-vote") == 0 && i + 1 < argc) cfg.bb_vote = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bb-shift") == 0 && i + 1 < argc) cfg.bb_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bb-max-vv") == 0 && i + 1 < argc) cfg.bb_max_vv = atoi(argv[++i]);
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
        else if (strcmp(argv[i], "--trunk-k-nf0") == 0 && i + 1 < argc) cfg.trunk_k_nf0 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--trunk-k-nf1") == 0 && i + 1 < argc) cfg.trunk_k_nf1 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--trunk-k-nf2") == 0 && i + 1 < argc) cfg.trunk_k_nf2 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--w-shift") == 0 && i + 1 < argc) cfg.w_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-w-shift-delta") == 0 && i + 1 < argc) cfg.top_w_shift_delta = atoi(argv[++i]);
        else if (strcmp(argv[i], "--trunk-w-shift-delta") == 0 && i + 1 < argc) cfg.trunk_w_shift_delta = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ta-shift") == 0 && i + 1 < argc) cfg.ta_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--trunk-ta-shift-delta") == 0 && i + 1 < argc) cfg.trunk_ta_shift_delta = atoi(argv[++i]);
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

    if (cfg.buckets < 1 || cfg.buckets > 64) {
        fprintf(stderr, "ERROR: --buckets must be in [1, 64]\n");
        return 1;
    }
    if (cfg.l2_buckets < 0 || cfg.l2_buckets > MAX_L2_BUCKETS) {
        fprintf(stderr, "ERROR: --l2-buckets must be in [0, %d]\n", MAX_L2_BUCKETS);
        return 1;
    }
    if (cfg.l2_clauses != C_QUARTER && cfg.l2_clauses != C_HALF && cfg.l2_clauses != C_FULL) {
        fprintf(stderr, "ERROR: --l2-clauses must be 512, 1024, or 2048\n");
        return 1;
    }
    if (cfg.l2_dim != 512 && cfg.l2_dim != 1024 && cfg.l2_dim != 2048) {
        fprintf(stderr, "ERROR: --l2-dim must be in {512, 1024, 2048}\n");
        return 1;
    }
    if (cfg.ret_win < 16 || cfg.ret_win > RET_MAX_WIN) {
        fprintf(stderr, "ERROR: --ret-win must be in [16, %d]\n", RET_MAX_WIN);
        return 1;
    }
    if (cfg.bloom_ws < 1 || cfg.bloom_ws > BLOOM_MAX_WIN_S || (cfg.bloom_ws & (cfg.bloom_ws - 1)) != 0) {
        fprintf(stderr, "ERROR: --bloom-ws must be power of 2 in [1, %d]\n", BLOOM_MAX_WIN_S);
        return 1;
    }
    if (cfg.bloom_wl < 1 || cfg.bloom_wl > BLOOM_MAX_WIN_L || (cfg.bloom_wl & (cfg.bloom_wl - 1)) != 0) {
        fprintf(stderr, "ERROR: --bloom-wl must be power of 2 in [1, %d]\n", BLOOM_MAX_WIN_L);
        return 1;
    }
    if (cfg.b0 < 0 && cfg.b1 < 0 && cfg.b2 < 0) {
        if (cfg.ctx_mode == CTX_2LAG) {
            cfg.b0 = 512; cfg.b1 = 1536; cfg.b2 = 0;
        } else {
            cfg.b0 = 512; cfg.b1 = 1280; cfg.b2 = 256;
        }
    }
    if (cfg.b0 < 0 || cfg.b1 < 0 || cfg.b2 < 0 || (cfg.b0 + cfg.b1 + cfg.b2) != C_FULL) {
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
        if (!train_toks) {
            free(val_toks);
            return 1;
        }
    }

    HDModel *model = (HDModel *)alloc_aligned_zero(32, sizeof(HDModel));
    model_init(model, &cfg, &tree, tok_rank);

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

    int c_l1_act = C_FULL + (model->shared_trunk ? C_HALF : 0);
    int c_l2_act = (model->l2_buckets > 0) ? model->l2_clauses : 0;

    uint64_t train_ms = 0ULL;
    if (!cfg.eval_untrained && cfg.epochs >= cfg.start_epoch) {
        uint64_t t_start = now_ns();
        for (int ep = cfg.start_epoch; ep <= cfg.epochs; ep++) {
            Config ep_cfg = cfg;
            if (cfg.w_anneal > 0 && ep > 1) {
                int ws = cfg.w_shift + (ep - 1);
                if (cfg.max_w_shift > 0 && ws > cfg.max_w_shift) ws = cfg.max_w_shift;
                ep_cfg.w_shift = ws;
            }
            if (cfg.ta_anneal > 0 && cfg.w_anneal > 0 && ep > 1) {
                int ts = cfg.ta_shift + (ep - 1);
                if (cfg.max_ta_shift > 0 && ts > cfg.max_ta_shift) ts = cfg.max_ta_shift;
                ep_cfg.ta_shift = ts;
            }
            train_epoch(model, &tree, train_toks, n_train, &ep_cfg, ep, &rng);
            int l2_eval_on = (model->l2_buckets > 0 && ep >= cfg.l2_start_ep) ? 1 : 0;
            EvalResult ev = eval_stream(model, &tree, val_toks, n_val, &cfg, l2_eval_on);

            uint64_t bpb  = (((ev.loss_q32 >> 32) * 10000ULL) + (((ev.loss_q32 & 0xFFFFFFFFULL) * 10000ULL) >> 32)) / val_bytes;
            uint64_t lbpb = (((ev.l1_only_loss_q32 >> 32) * 10000ULL) + (((ev.l1_only_loss_q32 & 0xFFFFFFFFULL) * 10000ULL) >> 32)) / val_bytes;
            uint64_t rbpb = (((ev.l1_ret_loss_q32 >> 32) * 10000ULL) + (((ev.l1_ret_loss_q32 & 0xFFFFFFFFULL) * 10000ULL) >> 32)) / val_bytes;
            uint64_t bbpb = (((ev.l1_bb_loss_q32 >> 32) * 10000ULL) + (((ev.l1_bb_loss_q32 & 0xFFFFFFFFULL) * 10000ULL) >> 32)) / val_bytes;
            uint64_t cbpb = (((ev.coarse_loss_q32 >> 32) * 10000ULL) + (((ev.coarse_loss_q32 & 0xFFFFFFFFULL) * 10000ULL) >> 32)) / val_bytes;
            uint64_t fbpb = (((ev.fine_loss_q32 >> 32) * 10000ULL) + (((ev.fine_loss_q32 & 0xFFFFFFFFULL) * 10000ULL) >> 32)) / val_bytes;
            uint64_t f1_x100 = (ev.fire_l1_sum * 10000ULL) / (ev.pred_tokens * (uint64_t)c_l1_act);
            uint64_t f2_x100 = (l2_eval_on && c_l2_act > 0)
                             ? ((ev.fire_l2_sum * 10000ULL) / (ev.pred_tokens * (uint64_t)c_l2_act)) : 0ULL;
            TAStats st = compute_ta_stats(model);
            uint64_t p1 = (st.l1_polar_sum * 100ULL) / st.l1_polar_den;
            uint64_t p2 = st.l2_polar_den ? ((st.l2_polar_sum * 100ULL) / st.l2_polar_den) : 0ULL;
            int64_t dbb  = (int64_t)bbpb - (int64_t)rbpb;
            int64_t dl2  = (int64_t)bpb  - (int64_t)bbpb;
            char bsgn = (dbb < 0) ? '-' : '+';
            char dsgn = (dl2 < 0) ? '-' : '+';
            uint64_t adbb = (uint64_t)(dbb < 0 ? -dbb : dbb);
            uint64_t adl2 = (uint64_t)(dl2 < 0 ? -dl2 : dl2);
            fprintf(stderr, "[%s ep %d/%d] val_bpb=%llu.%04llu (L1=%llu.%04llu BB_d=%c%llu.%04llu L2_d=%c%llu.%04llu | d0..6=%llu.%04llu d7..8=%llu.%04llu) f1=%llu.%02llu%% f2=%llu.%02llu%% pol1=%llu.%02llu pol2=%llu.%02llu\n",
                    arm_name, ep, cfg.epochs,
                    (unsigned long long)(bpb / 10000ULL), (unsigned long long)(bpb % 10000ULL),
                    (unsigned long long)(lbpb / 10000ULL), (unsigned long long)(lbpb % 10000ULL),
                    bsgn, (unsigned long long)(adbb / 10000ULL), (unsigned long long)(adbb % 10000ULL),
                    dsgn, (unsigned long long)(adl2 / 10000ULL), (unsigned long long)(adl2 % 10000ULL),
                    (unsigned long long)(cbpb / 10000ULL), (unsigned long long)(cbpb % 10000ULL),
                    (unsigned long long)(fbpb / 10000ULL), (unsigned long long)(fbpb % 10000ULL),
                    (unsigned long long)(f1_x100 / 100ULL), (unsigned long long)(f1_x100 % 100ULL),
                    (unsigned long long)(f2_x100 / 100ULL), (unsigned long long)(f2_x100 % 100ULL),
                    (unsigned long long)(p1 / 100ULL), (unsigned long long)(p1 % 100ULL),
                    (unsigned long long)(p2 / 100ULL), (unsigned long long)(p2 % 100ULL));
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

    int final_l2_on = (model->l2_buckets > 0 && (cfg.eval_untrained || cfg.epochs == 0 || cfg.epochs >= cfg.l2_start_ep)) ? 1 : 0;
    EvalResult ev = eval_stream(model, &tree, val_toks, n_val, &cfg, final_l2_on);

    if (model->popcnt_ret) {
        fprintf(stderr, "[popcnt diag] R_pred=%llu/%llu(k8=%llu) R_ep=%llu/%llu(k8=%llu) R_joint=%llu/%llu(k8=%llu)",
                (unsigned long long)ev.ret_top1_hit_cnt[0], (unsigned long long)ev.ret_match_cnt[0], (unsigned long long)ev.ret_topk_hit_cnt[0],
                (unsigned long long)ev.ret_top1_hit_cnt[1], (unsigned long long)ev.ret_match_cnt[1], (unsigned long long)ev.ret_topk_hit_cnt[1],
                (unsigned long long)ev.ret_top1_hit_cnt[2], (unsigned long long)ev.ret_match_cnt[2], (unsigned long long)ev.ret_topk_hit_cnt[2]);
        if (model->ret_vote) {
            fprintf(stderr, " | ret_wh: P=[");
            for (int d = 0; d < TREE_DEPTH; d++) fprintf(stderr, "%s%d", d ? "," : "", (int)model->ret_wh[0][d]);
            fprintf(stderr, "] E=[");
            for (int d = 0; d < TREE_DEPTH; d++) fprintf(stderr, "%s%d", d ? "," : "", (int)model->ret_wh[1][d]);
            fprintf(stderr, "] J=[");
            for (int d = 0; d < TREE_DEPTH; d++) fprintf(stderr, "%s%d", d ? "," : "", (int)model->ret_wh[2][d]);
            fprintf(stderr, "] t1J=[");
            for (int d = 0; d < TREE_DEPTH; d++) fprintf(stderr, "%s%d", d ? "," : "", (int)model->ret_top1_wh[2][d]);
            fprintf(stderr, "]");
        }
        fprintf(stderr, "\n");
    }

    if (model->bb_native) {
        static const char *bb_hname[BB_HEADS] = {"CONT", "PRIM", "REC", "SEC", "ROLE", "PRON", "SUPP"};
        fprintf(stderr, "[bb diag] ungr=%llu gclash=%llu | hits:",
                (unsigned long long)ev.bb_ungr_cnt, (unsigned long long)ev.bb_gclash_cnt);
        for (int h = 0; h < BB_HEADS; h++) {
            fprintf(stderr, " %s=%llu/%llu", bb_hname[h],
                    (unsigned long long)ev.bb_hit_cnt[h], (unsigned long long)ev.bb_match_cnt[h]);
        }
        fprintf(stderr, "\n");
        if (model->bb_vote) {
            fprintf(stderr, "[bb_wh summary] max|w| per head across 8 ctx:");
            for (int h = 0; h < BB_HEADS; h++) {
                int best_w = 0, best_c = 0;
                for (int c = 0; c < BB_CTX_BUCKETS; c++) {
                    for (int d = 0; d < TREE_DEPTH; d++) {
                        int w = (int)model->bb_wh[h][c][d];
                        int aw = (w < 0) ? -w : w;
                        int ab = (best_w < 0) ? -best_w : best_w;
                        if (aw > ab) { best_w = w; best_c = c; }
                    }
                }
                fprintf(stderr, " %s=%d(c%d)", bb_hname[h], best_w, best_c);
            }
            fprintf(stderr, "\n");
        }
    }

    uint64_t l2_bkt_min = 0ULL, l2_bkt_max = 0ULL;
    if (final_l2_on && model->l2_buckets > 0) {
        l2_bkt_min = ev.l2_bkt_hits[0];
        l2_bkt_max = ev.l2_bkt_hits[0];
        for (int b = 1; b < model->l2_buckets; b++) {
            if (ev.l2_bkt_hits[b] < l2_bkt_min) l2_bkt_min = ev.l2_bkt_hits[b];
            if (ev.l2_bkt_hits[b] > l2_bkt_max) l2_bkt_max = ev.l2_bkt_hits[b];
        }
    }

    TAStats st = compute_ta_stats(model);
    uint64_t whash = compute_weight_hash(model);

    size_t l1_bytes  = model_l1_bytes(model);
    size_t l2_bytes  = model_l2_bytes(model);
    size_t ind_bytes = model_induct_bytes(model);
    size_t ret_bytes = model_ret_bytes(model);
    size_t bb_bytes  = model_bb_bytes(model);
    size_t tot_bytes = model_total_bytes(model);

    printf("ARM=%s\n", arm_name);
    printf("D=%d\n", cfg.dim);
    printf("L2_DIM=%d\n", cfg.l2_dim);
    printf("L2_IFACE=%d\n", model->l2_iface);
    printf("L2_ROUTE=%d\n", model->l2_route);
    printf("POPCNT_RET=%d\n", model->popcnt_ret);
    printf("RET_WIN=%d\n", model->ret_win);
    printf("RET_VOTE=%d\n", model->ret_vote);
    printf("BB_NATIVE=%d\n", model->bb_native);
    printf("BB_VOTE=%d\n", model->bb_vote);
    printf("CRISP_SKIP_LAG0=%d\n", cfg.crisp_skip_lag0);
    printf("CRISP_USE_IND=%d\n", cfg.crisp_use_ind);
    printf("BLOOM_WS=%d\n", cfg.bloom_ws);
    printf("BLOOM_WL=%d\n", cfg.bloom_wl);
    printf("BLOOM_K=%d\n", cfg.bloom_k);
    printf("BUCKETS=%d\n", model->B);
    printf("SHARED_TRUNK=%d\n", model->shared_trunk);
    printf("DUAL_KEY=%d\n", model->dual_key);
    printf("TOP_I8=%d\n", model->top_i8);
    printf("L2_BUCKETS=%d\n", model->l2_buckets);
    printf("L2_CLAUSES=%d\n", c_l2_act);
    printf("L2_TOP_I8=%d\n", model->l2_top_i8);
    printf("L2_COMBINE=%d\n", cfg.l2_combine);
    printf("L1_LOSS_MODE=%d\n", cfg.l1_loss_mode);
    printf("CONCEPT_SH=%d\n", cfg.concept_sh);
    printf("CONCEPT_PERM=%d\n", cfg.concept_perm);
    printf("L2_TOL=%d\n", cfg.l2_tol);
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
    printf("RET_BYTES=%llu\n", (unsigned long long)ret_bytes);
    printf("BB_BYTES=%llu\n", (unsigned long long)bb_bytes);
    printf("MODEL_BYTES=%llu\n", (unsigned long long)tot_bytes);
    printf("LOSS_Q32=%llu\n", (unsigned long long)ev.loss_q32);
    printf("L1_ONLY_LOSS_Q32=%llu\n", (unsigned long long)ev.l1_only_loss_q32);
    printf("L1_RET_LOSS_Q32=%llu\n", (unsigned long long)ev.l1_ret_loss_q32);
    printf("L1_BB_LOSS_Q32=%llu\n", (unsigned long long)ev.l1_bb_loss_q32);
    printf("TOP_LOSS_Q32=%llu\n", (unsigned long long)ev.top_loss_q32);
    printf("MID_LOSS_Q32=%llu\n", (unsigned long long)ev.mid_loss_q32);
    printf("COARSE_LOSS_Q32=%llu\n", (unsigned long long)ev.coarse_loss_q32);
    printf("FINE_LOSS_Q32=%llu\n", (unsigned long long)ev.fine_loss_q32);
    printf("L1_TOP_LOSS_Q32=%llu\n", (unsigned long long)ev.l1_top_loss_q32);
    printf("L1_MID_LOSS_Q32=%llu\n", (unsigned long long)ev.l1_mid_loss_q32);
    printf("L1_FINE_LOSS_Q32=%llu\n", (unsigned long long)ev.l1_fine_loss_q32);
    printf("VAL_PRED_TOKENS=%llu\n", (unsigned long long)ev.pred_tokens);
    printf("VAL_BYTES=%llu\n", (unsigned long long)val_bytes);
    printf("FIRE_L1_SUM=%llu\n", (unsigned long long)ev.fire_l1_sum);
    printf("FIRE_L1_DEN=%llu\n", (unsigned long long)(ev.pred_tokens * (uint64_t)c_l1_act));
    printf("FIRE_L2_SUM=%llu\n", (unsigned long long)ev.fire_l2_sum);
    printf("FIRE_L2_DEN=%llu\n", (unsigned long long)(ev.pred_tokens * (uint64_t)(c_l2_act > 0 ? c_l2_act : 1)));
    printf("L2_B0_FIRE=%llu\n", (unsigned long long)ev.l2_bank_fire[0]);
    printf("L2_B1_FIRE=%llu\n", (unsigned long long)ev.l2_bank_fire[1]);
    printf("L2_B2_FIRE=%llu\n", (unsigned long long)ev.l2_bank_fire[2]);
    printf("L2_B0=%d\n", (model->l2_buckets > 0) ? model->layer2.b0 : 0);
    printf("L2_B1=%d\n", (model->l2_buckets > 0) ? model->layer2.b1 : 0);
    printf("L2_B2=%d\n", (model->l2_buckets > 0) ? model->layer2.b2 : 0);
    printf("L2_BKT_MIN=%llu\n", (unsigned long long)l2_bkt_min);
    printf("L2_BKT_MAX=%llu\n", (unsigned long long)l2_bkt_max);
    printf("L2_ABS_VV_SUM=%llu\n", (unsigned long long)ev.l2_abs_vv_sum);
    printf("RET_ABS_VV_SUM=%llu\n", (unsigned long long)ev.ret_abs_vv_sum);
    printf("BB_ABS_VV_SUM=%llu\n", (unsigned long long)ev.bb_abs_vv_sum);
    for (int h = 0; h < RET_HEADS; h++) {
        printf("RET_MATCH_%d=%llu\n", h, (unsigned long long)ev.ret_match_cnt[h]);
        printf("RET_TOP1_%d=%llu\n", h, (unsigned long long)ev.ret_top1_hit_cnt[h]);
        printf("RET_TOPK_%d=%llu\n", h, (unsigned long long)ev.ret_topk_hit_cnt[h]);
        printf("RET_SCORE_%d=%lld\n", h, (long long)ev.ret_score_sum[h]);
        printf("RET_AGE_%d=%llu\n", h, (unsigned long long)ev.ret_age_sum[h]);
    }
    for (int h = 0; h < BB_HEADS; h++) {
        printf("BB_MATCH_%d=%llu\n", h, (unsigned long long)ev.bb_match_cnt[h]);
        printf("BB_HIT_%d=%llu\n", h, (unsigned long long)ev.bb_hit_cnt[h]);
    }
    printf("BB_UNGR_CNT=%llu\n", (unsigned long long)ev.bb_ungr_cnt);
    printf("BB_GCLASH_CNT=%llu\n", (unsigned long long)ev.bb_gclash_cnt);
    printf("L2_ZERO_CNT=%llu\n", (unsigned long long)ev.l2_zero_cnt);
    printf("FINE_ZERO_CNT=%llu\n", (unsigned long long)ev.fine_zero_cnt);
    printf("L1_TOP1_HITS=%llu\n", (unsigned long long)ev.l1_top1_hits);
    printf("BLOOM_S_FILL_SUM=%llu\n", (unsigned long long)ev.bloom_s_fill_sum);
    printf("BLOOM_L_FILL_SUM=%llu\n", (unsigned long long)ev.bloom_l_fill_sum);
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
