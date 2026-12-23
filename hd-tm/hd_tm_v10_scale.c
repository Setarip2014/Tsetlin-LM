/*
 * hd_tm_v10_scale.c — Vocab-Scaled (V=512..8192) + 3-Tier Factored Leaf Pools
 *                     + Blackboard-Native + Multi-Core Deterministic Bucket-Sharded
 *                     Pure-Integer Tsetlin Language Model (HD-TM v10)
 *
 * Strictly 100% Pure-Integer, Pure-Tsetlin (0 FP, 0 BPTT, 0 backprop, 0 Adam):
 *   1. Dynamic Vocabulary & SemFreq Binary Tree:
 *        Supports V in {512, 4096, 8192} (exact depth D_tree in {9, 12, 13}).
 *        Uses 4-byte cyclically padded hv_bit0[V][D+32] so Lag-0..3 share 1 HV table
 *        (4x less RAM and 4x higher L2/L3 cache residency at V=8192).
 *   2. 3-Tier Depth-Banded + Factored Shared Leaf Pool Architecture:
 *        - Tier 0 (d0..4, 31 nodes):  Routed dual-key int8 [-31..+31] over C=1024 clauses
 *        - Tier 1 (d5..6, 96 nodes):  Routed dual-key int4 [-7..+7]   over C=1024 clauses
 *        - Tier 2 (d7..8, 384 nodes): Routed dual-key int4 [-7..+7]   over C_fine=256 clauses
 *        - Tier 3 (d9..D-1, 0/3584/7680 leaf nodes): Factored Shared Leaf Pool
 *          (B_leaf buckets x C_leaf=512 Bank-0+1 crisp Lag-0/1/2 clauses, packed int4 +
 *           per-leaf int8 base prior bias -> 6.87 MiB total at V=8192 vs 36.6 MiB naive!).
 *   3. Generalized Vocab-Agnostic StreamEntityBB (stream_bb_dyn.h) + H1..H4 Induction:
 *        Operates across ALL tree depths 0..D_tree-1 (so single-token proper names and
 *        role nouns at V=4096/8192 are directly targeted across all 12-13 bits).
 *   4. Multi-Core Deterministic Bucket-Sharded Training (-pthread, --threads T):
 *        Micro-batched Two-Phase execution over story-aligned shards:
 *          Phase 1: Parallel read-only forward eval + pre-gathered clause bits into
 *                   per-owner queues Q[owner][producer] (owner = bucket % T).
 *          Phase 2: Parallel owner-exclusive apply (thread tid owns buckets b % T == tid
 *                   for table_a/table_b, disjoint clause slice [c_lo, c_hi) for leaf_pool,
 *                   and leaf_bias slots slot % T == tid) in fixed producer order 0..T-1.
 *        ZERO locks, ZERO atomics, ZERO data races, 100% bit-exact deterministic for any T!
 *   5. True Cross-Entropy Scoring: pq = (y == 1) ? q : (4096 - q).
 */

#define _POSIX_C_SOURCE 200809L

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "hd_luts.h"
#include "stream_bb_dyn.h"

#define MAX_VOCAB        8192
#define MAX_DEPTH        13
#define MAX_NODES        (MAX_VOCAB - 1)
#define NUM_TOP          31   /* depths 0..4 */
#define NUM_MID          96   /* depths 5..6 */
#define NUM_COARSE       127  /* depths 0..6 */
#define NUM_FINE         384  /* depths 7..8 */
#define MAX_LEAF_NODES   (MAX_NODES - 511)
#define MAX_LEAF_DEPTHS  4    /* depths 9..12 */

#define C_FULL           2048
#define C_HALF           1024
#define C_FINE_FULL      512
#define C_FINE_HALF      256
#define CLAUSE_L         16
#define THRESH_T         64
#define MAX_DIM          4096
#define ROW_STRIDE       (MAX_DIM + 32)
#define SENTINEL_IDX     (MAX_DIM + 8)

#define CTX_2LAG         0
#define CTX_4GRAM_SLOW   1
#define CTX_4LAG         2

#define BK_SINGLE_A      0
#define BK_PAIR_AB       1
#define BK_TRIPLE_ABC    2
#define BK_PAIR_ASLOW    3
#define BK_PAIR_AD       4

#define IND_HEADS        4
#define IND_HT_SIZE      8192
#define IND_HT_MASK      (IND_HT_SIZE - 1)
#define IND_MAX_WIN      2048

#define MAX_THREADS      16
#define MAX_BATCH_TOKS   1024
#define MAX_EV_FIRES     64

#define TREE_MAGIC       0x54524539U
#define CKPT_MAGIC       0x4844543AU

/* ---------- Deterministic PRNGs & Bit Helpers ---------- */

static inline uint64_t splitmix64_next(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint64_t splitmix64_mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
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

static inline const uint16_t *get_sig_lut(int sig_mode) {
    if (sig_mode == 1) return SIG_LUT_12;
    if (sig_mode == 2) return SIG_LUT_20;
    return SIG_LUT_16;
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

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* ---------- Dynamic SemFreq Binary Tree (V in {512, 4096, 8192}) ---------- */

typedef struct {
    int       vocab_size;
    int       depth;
    int       num_nodes;
    int       num_leaf;        /* 0 for V=512, 3584 for V=4096, 7680 for V=8192 */
    uint16_t *path_nodes;      /* [V * depth] */
    uint8_t  *path_bits;       /* [V * depth] */
    int32_t  *child_l;         /* [num_nodes] */
    int32_t  *child_r;         /* [num_nodes] */
    uint8_t  *node_depth;      /* [num_nodes] */
    uint8_t  *node_band;       /* 0=top(d0..4), 1=mid(d5..6), 2=fine(d7..8), 3=leaf(d9..D-1) */
    uint16_t *node_band_slot;  /* 0..30 top, 0..95 mid, 0..383 fine, 0..num_leaf-1 leaf */
} DynTree;

static int load_dyn_tree(const char *path, DynTree *tr) {
    memset(tr, 0, sizeof(*tr));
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
    if (hdr[0] != TREE_MAGIC || hdr[1] < 512 || hdr[1] > MAX_VOCAB ||
        hdr[2] < 9 || hdr[2] > MAX_DEPTH || (1U << hdr[2]) != hdr[1]) {
        fprintf(stderr, "ERROR: invalid tree header magic=0x%08x V=%u depth=%u\n", hdr[0], hdr[1], hdr[2]);
        fclose(f);
        return -1;
    }
    tr->vocab_size = (int)hdr[1];
    tr->depth      = (int)hdr[2];
    tr->num_nodes  = tr->vocab_size - 1;
    tr->num_leaf   = (tr->num_nodes > 511) ? (tr->num_nodes - 511) : 0;

    size_t vd = (size_t)tr->vocab_size * (size_t)tr->depth;
    size_t nn = (size_t)tr->num_nodes;
    tr->path_nodes     = (uint16_t *)malloc(vd * sizeof(uint16_t));
    tr->path_bits      = (uint8_t  *)malloc(vd * sizeof(uint8_t));
    tr->child_l        = (int32_t  *)malloc(nn * sizeof(int32_t));
    tr->child_r        = (int32_t  *)malloc(nn * sizeof(int32_t));
    tr->node_depth     = (uint8_t  *)malloc(nn);
    tr->node_band      = (uint8_t  *)malloc(nn);
    tr->node_band_slot = (uint16_t *)malloc(nn * sizeof(uint16_t));
    if (!tr->path_nodes || !tr->path_bits || !tr->child_l || !tr->child_r ||
        !tr->node_depth || !tr->node_band || !tr->node_band_slot) {
        fclose(f);
        return -1;
    }

    int ok = 1;
    if (fread(tr->path_nodes, sizeof(uint16_t), vd, f) != vd) ok = 0;
    if (fread(tr->path_bits,  sizeof(uint8_t),  vd, f) != vd) ok = 0;
    if (fread(tr->child_l,    sizeof(int32_t),  nn, f) != nn) ok = 0;
    if (fread(tr->child_r,    sizeof(int32_t),  nn, f) != nn) ok = 0;
    fclose(f);
    if (!ok) return -1;

    memset(tr->node_depth, 0xFF, nn);
    for (int tok = 0; tok < tr->vocab_size; tok++) {
        for (int d = 0; d < tr->depth; d++) {
            uint16_t n = tr->path_nodes[(size_t)tok * (size_t)tr->depth + (size_t)d];
            if (n >= (uint16_t)tr->num_nodes) return -1;
            if (tr->node_depth[n] != 0xFFU && tr->node_depth[n] != (uint8_t)d) return -1;
            tr->node_depth[n] = (uint8_t)d;
        }
    }

    uint16_t t_cnt = 0, m_cnt = 0, f_cnt = 0, l_cnt = 0;
    for (int n = 0; n < tr->num_nodes; n++) {
        uint8_t d = tr->node_depth[n];
        if (d <= 4U) {
            tr->node_band[n] = 0U;
            tr->node_band_slot[n] = t_cnt++;
        } else if (d <= 6U) {
            tr->node_band[n] = 1U;
            tr->node_band_slot[n] = m_cnt++;
        } else if (d <= 8U) {
            tr->node_band[n] = 2U;
            tr->node_band_slot[n] = f_cnt++;
        } else {
            tr->node_band[n] = 3U;
            tr->node_band_slot[n] = l_cnt++;
        }
    }
    if (t_cnt != NUM_TOP || m_cnt != NUM_MID || f_cnt != NUM_FINE || (int)l_cnt != tr->num_leaf) {
        fprintf(stderr, "ERROR: band counts top=%u mid=%u fine=%u leaf=%u (want %d)\n",
                t_cnt, m_cnt, f_cnt, l_cnt, tr->num_leaf);
        return -1;
    }
    return 0;
}

static void free_dyn_tree(DynTree *tr) {
    free(tr->path_nodes);
    free(tr->path_bits);
    free(tr->child_l);
    free(tr->child_r);
    free(tr->node_depth);
    free(tr->node_band);
    free(tr->node_band_slot);
    memset(tr, 0, sizeof(*tr));
}

static uint16_t *load_u16_file(const char *path, size_t max_items, size_t *out_n) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open %s\n", path);
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0 || (sz & 1L) != 0) { fclose(f); return NULL; }
    rewind(f);
    size_t n = (size_t)sz / sizeof(uint16_t);
    if (max_items > 0 && n > max_items) n = max_items;
    uint16_t *buf = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, sizeof(uint16_t), n, f) != n) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *out_n = n;
    return buf;
}

/* ---------- Config & Pool Structures ---------- */

typedef struct {
    int dim;
    int buckets;
    int dual_key;
    int top_i8;
    int top_wmax;
    int ctx_mode;
    int b0, b1, b2;
    int tol;
    int slow_sh;

    /* Factored Leaf Pool (d9..D-1) */
    int leaf_buckets;     /* Default 1 shared factored leaf pool (power of 2) */
    int leaf_clauses;     /* Default 512 (multiple of 32 for cache-line thread slices) */
    int leaf_vmul;        /* Default 18 */
    int leaf_vreg;        /* Default 2 */
    int leaf_k_nf0;       /* Default 6 */
    int leaf_k_nf1;       /* Default 8 */
    int leaf_ta_cap0;     /* Default 4 */
    int leaf_ta_cap1;     /* Default 6 */
    int leaf_w_shift_d;   /* Default 0 */
    int leaf_bias_shift;  /* Default 1 (extra shift on per-leaf prior bias) */

    /* Induction + Vocab-Agnostic Entity Blackboard */
    int induct;
    int ind_win;
    int ind_shift;
    int bb_native;
    int bb_shift;
    int bb_max_vv;

    /* Shared readout & learning schedule */
    int sig_mode;
    int vmul, vreg;
    int vmul_top, vreg_top;
    int vmul_fine, vreg_fine;
    int k_mem_crisp, k_fgt_crisp, k_t2_crisp;
    int k_mem_slow,  k_fgt_slow,  k_t2_slow;
    int k_nf0, k_nf1, k_nf2;
    int w_shift, top_w_shift_delta, ta_shift;
    int w_anneal, ta_anneal, max_w_shift, max_ta_shift;
    int ta_cap0, ta_cap1, ta_cap2;
    int half_cap_scale;

    /* Multi-core bucket-sharded training */
    int threads;          /* T in [1, 16] */
    int shards;           /* Logical shards (>= threads; default == threads; set 16 to test 16-shard contention) */
    int batch_toks;       /* Micro-batch tokens per shard (default 256) */
    int sync_mode;        /* 0=shard (bit-exact 2-phase), 1=online (T=1 only) */

    int eos_id;
    int epochs;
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
    int num_leaf;    /* >0 only for leaf_pool */
    int b0, b1, b2;
    int bank_kind[3];
    int top_i8;
    int is_leaf_pool;
    int k_nf[3];
    int ta_cap[3];
    int k_mem_hi, k_fgt_hi, k_t2_hi;
    int k_mem_lo, k_fgt_lo, k_t2_lo;

    uint16_t  *c_idx;
    uint8_t   *clause_bank;
    int8_t    *ta_pos;
    int8_t    *ta_neg;
    uint16_t  *inc_pos;
    uint16_t  *inc_neg;
    uint16_t  *pre4;
    ClauseAct *act;

    /* L1 weights (is_leaf_pool == 0) */
    int8_t    *w_top;     /* [B * 31 * C] if top_i8 */
    uint8_t   *w_mid;     /* [B * 96 * (C/2)] if top_i8 */
    uint8_t   *w_coarse;  /* [B * 127 * (C/2)] if !top_i8 */
    uint8_t   *w_fine;    /* [B * 384 * (C_fine/2)] */

    /* Factored Leaf weights (is_leaf_pool == 1) */
    uint8_t   *w_leaf;    /* [B_leaf * num_leaf * (C/2)] */
    int8_t    *leaf_bias; /* [num_leaf] */
} PoolTable;

typedef struct {
    int vocab_size;
    int depth;
    int dim;
    int B;
    int dual_key;
    int top_i8;
    int has_leaf;
    int leaf_buckets;
    int induct;
    int bb_native;

    /* Shared read-only hypervectors (single table, 4-byte cyclic wrap padding!) */
    uint8_t  *hv_bit0;       /* [V * ROW_STRIDE] */
    int16_t  *hv_bip0;       /* [V * MAX_DIM] */
    uint16_t *tok_bucket;    /* [V] -> [0..B-1] */
    uint16_t *tok_leaf_bkt;  /* [V] -> [0..B_leaf-1] */

    PoolTable table_a;
    PoolTable table_b;
    PoolTable leaf_pool;

    /* Global pointer tables (tiny: 52 B + 728 B = 780 B at V=8192) */
    int8_t wh[IND_HEADS][MAX_DEPTH];
    int8_t bb_wh[DBB_HEADS][DBB_CTX_BUCKETS][MAX_DEPTH];
} HDModel;

/* Thread-local causal stream state (zero shared mutable context across threads!) */
typedef struct {
    uint16_t tok_lag0, tok_lag1, tok_lag2, tok_lag3;
    int      slow_rot;
    int16_t  acc_slow[MAX_DIM];
    uint8_t  x_slow[ROW_STRIDE];

    uint16_t ind_ring[IND_MAX_WIN];
    int32_t  ind_ht[IND_HT_SIZE];
    int      ind_pos;
    uint32_t ind_total;
    uint32_t ind_story_start;

    DynEntityBB bb;
    uint64_t rng;
} ThreadCtx;

/* ---------- Pool Initialization, Pre4 & Memory Accounting ---------- */

static inline void rebuild_act_lit(PoolTable *pt, size_t gid) {
    uint16_t ip = pt->inc_pos[gid];
    uint16_t in = pt->inc_neg[gid];
    const uint16_t *idx = pt->c_idx + gid * CLAUSE_L;
    int bk = (int)pt->clause_bank[gid];
    int kind = pt->bank_kind[bk];

    ClauseAct *ca = &pt->act[gid];
    uint16_t *p4 = pt->pre4 + gid * 4ULL;
    p4[0] = (uint16_t)SENTINEL_IDX;
    p4[1] = (uint16_t)SENTINEL_IDX;
    p4[2] = (uint16_t)SENTINEL_IDX;
    p4[3] = (uint16_t)SENTINEL_IDX;

    /* Contradictory literal (both pos and neg included) can never fire */
    if ((ip & in) != 0U) {
        p4[0] = (uint16_t)(SENTINEL_IDX | 0x8000U);
        ca->n_act_a = 0; ca->n_act_b = 0; ca->n_act_c = 0;
        return;
    }

    int na = 0, nb = 0, nc = 0;
    uint32_t mask = (uint32_t)(ip | in);
    while (mask) {
        int l = __builtin_ctz(mask);
        mask &= mask - 1U;
        /* Bit 15 stores desired bit value: 1 for positive literal, 0 for negated literal */
        uint16_t enc = (uint16_t)(idx[l] | (((ip >> l) & 1U) << 15));
        if (kind == BK_SINGLE_A) {
            ca->act_a[na++] = enc;
        } else if (kind == BK_TRIPLE_ABC) {
            if (l < 6)       ca->act_a[na++] = enc;
            else if (l < 11) ca->act_b[nb++] = enc;
            else             ca->act_c[nc++] = enc;
        } else {
            if (l < 8) ca->act_a[na++] = enc;
            else       ca->act_b[nb++] = enc;
        }
    }
    ca->n_act_a = (uint8_t)na;
    ca->n_act_b = (uint8_t)nb;
    ca->n_act_c = (uint8_t)nc;

    if (kind == BK_SINGLE_A) {
        for (int j = 0; j < na && j < 4; j++) p4[j] = ca->act_a[j];
    } else if (kind == BK_TRIPLE_ABC) {
        if (na > 0) p4[0] = ca->act_a[0];
        if (na > 1) p4[1] = ca->act_a[1];
        if (nb > 0) p4[2] = ca->act_b[0];
        if (nc > 0) p4[3] = ca->act_c[0];
    } else {
        if (na > 0) p4[0] = ca->act_a[0];
        if (na > 1) p4[1] = ca->act_a[1];
        if (nb > 0) p4[2] = ca->act_b[0];
        if (nb > 1) p4[3] = ca->act_b[1];
    }
}

static void init_pool(
    PoolTable *pt,
    int num_buckets,
    int C,
    int C_fine,
    int num_leaf,
    int b0, int b1, int b2,
    const int bank_kind[3],
    int top_i8,
    int is_leaf_pool,
    const int k_nf[3],
    const int ta_cap[3],
    int dim,
    int k_mem_hi, int k_fgt_hi, int k_t2_hi,
    int k_mem_lo, int k_fgt_lo, int k_t2_lo,
    uint64_t seed_salt
) {
    memset(pt, 0, sizeof(*pt));
    pt->num_buckets = num_buckets;
    pt->C           = C;
    pt->C_fine      = C_fine;
    pt->num_leaf    = num_leaf;
    pt->b0 = b0; pt->b1 = b1; pt->b2 = b2;
    for (int i = 0; i < 3; i++) {
        pt->bank_kind[i] = bank_kind[i];
        pt->k_nf[i]      = k_nf[i];
        pt->ta_cap[i]    = ta_cap[i];
    }
    pt->top_i8       = top_i8;
    pt->is_leaf_pool = is_leaf_pool;
    pt->k_mem_hi = k_mem_hi; pt->k_fgt_hi = k_fgt_hi; pt->k_t2_hi = k_t2_hi;
    pt->k_mem_lo = k_mem_lo; pt->k_fgt_lo = k_fgt_lo; pt->k_t2_lo = k_t2_lo;

    size_t tot_c = (size_t)num_buckets * (size_t)C;
    pt->c_idx       = (uint16_t  *)alloc_aligned_zero(64, tot_c * CLAUSE_L * sizeof(uint16_t));
    pt->clause_bank = (uint8_t   *)alloc_aligned_zero(64, tot_c);
    pt->ta_pos      = (int8_t    *)alloc_aligned_zero(64, tot_c * CLAUSE_L);
    pt->ta_neg      = (int8_t    *)alloc_aligned_zero(64, tot_c * CLAUSE_L);
    pt->inc_pos     = (uint16_t  *)alloc_aligned_zero(64, tot_c * sizeof(uint16_t));
    pt->inc_neg     = (uint16_t  *)alloc_aligned_zero(64, tot_c * sizeof(uint16_t));
    pt->pre4        = (uint16_t  *)alloc_aligned_zero(64, tot_c * 4ULL * sizeof(uint16_t));
    pt->act         = (ClauseAct *)alloc_aligned_zero(64, tot_c * sizeof(ClauseAct));

    if (is_leaf_pool) {
        pt->w_leaf    = (uint8_t *)alloc_aligned_zero(64, (size_t)num_buckets * (size_t)num_leaf * (size_t)(C / 2));
        pt->leaf_bias = (int8_t  *)alloc_aligned_zero(64, (size_t)num_leaf);
    } else {
        if (top_i8) {
            pt->w_top = (int8_t  *)alloc_aligned_zero(64, (size_t)num_buckets * NUM_TOP * (size_t)C);
            pt->w_mid = (uint8_t *)alloc_aligned_zero(64, (size_t)num_buckets * NUM_MID * (size_t)(C / 2));
        } else {
            pt->w_coarse = (uint8_t *)alloc_aligned_zero(64, (size_t)num_buckets * NUM_COARSE * (size_t)(C / 2));
        }
        pt->w_fine = (uint8_t *)alloc_aligned_zero(64, (size_t)num_buckets * NUM_FINE * (size_t)(C_fine / 2));
    }

    uint64_t sm = seed_salt;
    uint32_t dmask = (uint32_t)(dim - 1);
    for (int b = 0; b < num_buckets; b++) {
        for (int c = 0; c < C; c++) {
            size_t gid = (size_t)b * (size_t)C + (size_t)c;
            int bk = (c < b0) ? 0 : ((c < b0 + b1) ? 1 : 2);
            pt->clause_bank[gid] = (uint8_t)bk;
            uint16_t *ci = pt->c_idx + gid * CLAUSE_L;
            int8_t   *tp = pt->ta_pos + gid * CLAUSE_L;
            int8_t   *tn = pt->ta_neg + gid * CLAUSE_L;
            for (int l = 0; l < CLAUSE_L; l++) {
                uint16_t cand;
                for (;;) {
                    cand = (uint16_t)(splitmix64_next(&sm) & dmask);
                    int dup = 0;
                    for (int j = 0; j < l; j++) {
                        if (ci[j] == cand) { dup = 1; break; }
                    }
                    if (!dup) break;
                }
                ci[l] = cand;
                tp[l] = -1;
                tn[l] = -1;
            }
            rebuild_act_lit(pt, gid);
        }
    }
}

static void free_pool(PoolTable *pt) {
    free(pt->c_idx);
    free(pt->clause_bank);
    free(pt->ta_pos);
    free(pt->ta_neg);
    free(pt->inc_pos);
    free(pt->inc_neg);
    free(pt->pre4);
    free(pt->act);
    free(pt->w_top);
    free(pt->w_mid);
    free(pt->w_coarse);
    free(pt->w_fine);
    free(pt->w_leaf);
    free(pt->leaf_bias);
    memset(pt, 0, sizeof(*pt));
}

static size_t pool_learned_bytes(const PoolTable *pt) {
    if (pt->num_buckets <= 0 || pt->C <= 0) return 0;
    size_t ta = (size_t)pt->num_buckets * (size_t)pt->C * (size_t)(CLAUSE_L * 2);
    if (pt->is_leaf_pool) {
        return ta + (size_t)pt->num_buckets * (size_t)pt->num_leaf * (size_t)(pt->C / 2) + (size_t)pt->num_leaf;
    }
    size_t wc = pt->top_i8
        ? ((size_t)pt->num_buckets * NUM_TOP * (size_t)pt->C +
           (size_t)pt->num_buckets * NUM_MID * (size_t)(pt->C / 2))
        : ((size_t)pt->num_buckets * NUM_COARSE * (size_t)(pt->C / 2));
    size_t wf = (size_t)pt->num_buckets * NUM_FINE * (size_t)(pt->C_fine / 2);
    return ta + wc + wf;
}

static size_t model_l1_bytes(const HDModel *m) {
    size_t b = pool_learned_bytes(&m->table_a);
    if (m->dual_key) b += pool_learned_bytes(&m->table_b);
    return b;
}

static size_t model_leaf_bytes(const HDModel *m) {
    return m->has_leaf ? pool_learned_bytes(&m->leaf_pool) : 0;
}

static size_t model_induct_bytes(const HDModel *m) {
    return m->induct ? ((size_t)IND_HEADS * (size_t)m->depth) : 0;
}

static size_t model_bb_bytes(const HDModel *m) {
    return m->bb_native ? ((size_t)DBB_HEADS * (size_t)DBB_CTX_BUCKETS * (size_t)m->depth) : 0;
}

static size_t model_total_bytes(const HDModel *m) {
    return model_l1_bytes(m) + model_leaf_bytes(m) + model_induct_bytes(m) + model_bb_bytes(m);
}

static void model_init(HDModel *m, const Config *cfg, const DynTree *tr, const uint16_t *tok_rank) {
    memset(m, 0, sizeof(*m));
    m->vocab_size   = tr->vocab_size;
    m->depth        = tr->depth;
    m->dim          = cfg->dim;
    m->B            = cfg->buckets;
    m->dual_key     = cfg->dual_key;
    m->top_i8       = cfg->top_i8;
    m->has_leaf     = (tr->num_leaf > 0) ? 1 : 0;
    m->leaf_buckets = cfg->leaf_buckets;
    m->induct       = cfg->induct;
    m->bb_native    = cfg->bb_native;

    m->hv_bit0      = (uint8_t  *)alloc_aligned_zero(64, (size_t)m->vocab_size * ROW_STRIDE);
    m->hv_bip0      = (int16_t  *)alloc_aligned_zero(64, (size_t)m->vocab_size * MAX_DIM * sizeof(int16_t));
    m->tok_bucket   = (uint16_t *)alloc_aligned_zero(64, (size_t)m->vocab_size * sizeof(uint16_t));
    m->tok_leaf_bkt = (uint16_t *)alloc_aligned_zero(64, (size_t)m->vocab_size * sizeof(uint16_t));

    /* Deterministic SplitMix64 hypervectors with 4-byte cyclic wrap for zero-copy rot1/2/3 */
    uint64_t sm = 0x51A7F00DCAFEBABEULL ^ (uint64_t)cfg->dim;
    for (int v = 0; v < m->vocab_size; v++) {
        uint8_t *b0 = m->hv_bit0 + (size_t)v * ROW_STRIDE;
        int16_t *p0 = m->hv_bip0 + (size_t)v * MAX_DIM;
        for (int w = 0; w < cfg->dim / 64; w++) {
            uint64_t word = splitmix64_next(&sm);
            for (int bit = 0; bit < 64; bit++) {
                int i = (w << 6) + bit;
                uint8_t bv = (uint8_t)((word >> bit) & 1ULL);
                b0[i] = bv;
                p0[i] = bv ? 16 : -16;
            }
        }
        /* Cyclic wrap padding for rot1/rot2/rot3; sentinel bytes [dim+4..dim+31] stay 0 */
        for (int r = 0; r < 4; r++) b0[cfg->dim + r] = b0[r];
        m->tok_bucket[v]   = (uint16_t)(tok_rank[v] & (uint16_t)(cfg->buckets - 1));
        m->tok_leaf_bkt[v] = (uint16_t)(tok_rank[v] & (uint16_t)(cfg->leaf_buckets - 1));
    }

    int bk_l1[3];
    if (cfg->ctx_mode == CTX_2LAG) {
        bk_l1[0] = BK_SINGLE_A; bk_l1[1] = BK_PAIR_AB; bk_l1[2] = BK_SINGLE_A;
    } else if (cfg->ctx_mode == CTX_4GRAM_SLOW) {
        bk_l1[0] = BK_PAIR_AB; bk_l1[1] = BK_TRIPLE_ABC; bk_l1[2] = BK_PAIR_ASLOW;
    } else {
        bk_l1[0] = BK_PAIR_AB; bk_l1[1] = BK_TRIPLE_ABC; bk_l1[2] = BK_PAIR_AD;
    }

    int k_nf_l1[3] = {cfg->k_nf0, cfg->k_nf1, cfg->k_nf2};
    int cap_l1[3]  = {cfg->ta_cap0, cfg->ta_cap1, cfg->ta_cap2};

    if (cfg->dual_key) {
        int hb0 = cfg->b0 / 2, hb1 = cfg->b1 / 2, hb2 = C_HALF - hb0 - hb1;
        int hcap[3];
        for (int i = 0; i < 3; i++) {
            hcap[i] = (cfg->half_cap_scale && cap_l1[i] > 0) ? ((cap_l1[i] + 1) / 2) : cap_l1[i];
        }
        init_pool(&m->table_a, cfg->buckets, C_HALF, C_FINE_HALF, 0, hb0, hb1, hb2, bk_l1,
                  cfg->top_i8, 0, k_nf_l1, hcap, cfg->dim,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  cfg->k_mem_slow,  cfg->k_fgt_slow,  cfg->k_t2_slow,
                  0xA1B2C3D4E5F60718ULL ^ ((uint64_t)cfg->dim << 16));
        init_pool(&m->table_b, cfg->buckets, C_HALF, C_FINE_HALF, 0, hb0, hb1, hb2, bk_l1,
                  cfg->top_i8, 0, k_nf_l1, hcap, cfg->dim,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  cfg->k_mem_slow,  cfg->k_fgt_slow,  cfg->k_t2_slow,
                  0xB2C3D4E5F6071829ULL ^ ((uint64_t)cfg->dim << 16));
    } else {
        init_pool(&m->table_a, cfg->buckets, C_FULL, C_FINE_FULL, 0, cfg->b0, cfg->b1, cfg->b2, bk_l1,
                  cfg->top_i8, 0, k_nf_l1, cap_l1, cfg->dim,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  cfg->k_mem_slow,  cfg->k_fgt_slow,  cfg->k_t2_slow,
                  0xA1B2C3D4E5F60718ULL ^ ((uint64_t)cfg->dim << 16));
    }

    if (m->has_leaf) {
        int bk_lf[3] = {BK_PAIR_AB, BK_TRIPLE_ABC, BK_PAIR_AB};
        int lb0 = cfg->leaf_clauses / 2;
        int lb1 = cfg->leaf_clauses - lb0;
        int k_nf_lf[3] = {cfg->leaf_k_nf0, cfg->leaf_k_nf1, cfg->leaf_k_nf1};
        int cap_lf[3]  = {cfg->leaf_ta_cap0, cfg->leaf_ta_cap1, cfg->leaf_ta_cap1};
        init_pool(&m->leaf_pool, cfg->leaf_buckets, cfg->leaf_clauses, cfg->leaf_clauses, tr->num_leaf,
                  lb0, lb1, 0, bk_lf, 0, 1, k_nf_lf, cap_lf, cfg->dim,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  0xC3D4E5F60718293AULL ^ ((uint64_t)cfg->dim << 16) ^ (uint64_t)tr->vocab_size);
    }
}

static void model_free(HDModel *m) {
    free(m->hv_bit0);
    free(m->hv_bip0);
    free(m->tok_bucket);
    free(m->tok_leaf_bkt);
    free_pool(&m->table_a);
    if (m->dual_key) free_pool(&m->table_b);
    if (m->has_leaf) free_pool(&m->leaf_pool);
    memset(m, 0, sizeof(*m));
}

/* ---------- Thread-Local Context, Slow Bundle, 4-Head Induction & EntityBB ---------- */

static inline uint32_t ind_hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7FEB352DU;
    x ^= x >> 15;
    x *= 0x846CA68BU;
    x ^= x >> 16;
    return x;
}

static void ctx_reset(ThreadCtx *tc, const Config *cfg, const MorphTable *mt) {
    uint16_t e = (cfg->eos_id >= 0) ? (uint16_t)cfg->eos_id : 2U;
    tc->tok_lag0 = e;
    tc->tok_lag1 = e;
    tc->tok_lag2 = e;
    tc->tok_lag3 = e;
    tc->slow_rot = 0;
    memset(tc->acc_slow, 0, sizeof(tc->acc_slow));
    memset(tc->x_slow, 0, sizeof(tc->x_slow));
    tc->ind_pos = 0;
    tc->ind_total = 0;
    tc->ind_story_start = 0;
    for (int i = 0; i < IND_HT_SIZE; i++) tc->ind_ht[i] = -1;
    if (mt && cfg->bb_native) dbb_reset(&tc->bb, cfg->eos_id);
}

static inline void ctx_advance(ThreadCtx *tc, const HDModel *m, const Config *cfg, const MorphTable *mt, uint16_t tok) {
    if (cfg->eos_id >= 0 && (int)tok == cfg->eos_id) {
        tc->tok_lag0 = tok;
        tc->tok_lag1 = tok;
        tc->tok_lag2 = tok;
        tc->tok_lag3 = tok;
        tc->slow_rot = 0;
        memset(tc->acc_slow, 0, (size_t)m->dim * sizeof(int16_t));
        memset(tc->x_slow, 0, ROW_STRIDE);
        tc->ind_story_start = tc->ind_total;
        if (m->bb_native && mt) dbb_reset(&tc->bb, cfg->eos_id);
        return;
    }

    if (m->induct && tc->ind_total >= tc->ind_story_start + 1U) {
        uint32_t prev_pos = tc->ind_total - 1U;
        uint32_t story_len = tc->ind_total - tc->ind_story_start;
        uint32_t k1 = (uint32_t)tc->tok_lag0 | (1U << 28);
        tc->ind_ht[ind_hash32(k1) & IND_HT_MASK] = (int32_t)prev_pos;
        if (story_len >= 2U) {
            uint32_t k2 = ((uint32_t)tc->tok_lag0) ^ ((uint32_t)tc->tok_lag1 << 13) ^ (2U << 28);
            tc->ind_ht[ind_hash32(k2) & IND_HT_MASK] = (int32_t)prev_pos;
        }
        if (story_len >= 3U) {
            uint32_t k3 = ((uint32_t)tc->tok_lag0) ^ ((uint32_t)tc->tok_lag1 << 10) ^
                          ((uint32_t)tc->tok_lag2 << 20) ^ (3U << 28);
            tc->ind_ht[ind_hash32(k3) & IND_HT_MASK] = (int32_t)prev_pos;
        }
        if (story_len >= 4U) {
            uint32_t k4 = ((uint32_t)tc->tok_lag0) ^ ((uint32_t)tc->tok_lag1 << 8) ^
                          ((uint32_t)tc->tok_lag2 << 16) ^ ((uint32_t)tc->tok_lag3 << 24);
            tc->ind_ht[ind_hash32(k4) & IND_HT_MASK] = (int32_t)prev_pos;
        }
    }

    tc->ind_ring[tc->ind_pos] = tok;
    tc->ind_pos = (tc->ind_pos + 1) & (IND_MAX_WIN - 1);
    tc->ind_total++;

    tc->tok_lag3 = tc->tok_lag2;
    tc->tok_lag2 = tc->tok_lag1;
    tc->tok_lag1 = tc->tok_lag0;
    tc->tok_lag0 = tok;

    if (cfg->ctx_mode == CTX_4GRAM_SLOW) {
        int D = m->dim;
        int rot = (tc->slow_rot + 1) & (D - 1);
        tc->slow_rot = rot;
        int16_t * __restrict acc = tc->acc_slow;
        const int16_t * __restrict bip = m->hv_bip0 + (size_t)tok * MAX_DIM;
        uint8_t * __restrict xs = tc->x_slow;
        int sh = cfg->slow_sh;
        int n1 = D - rot;
        for (int i = 0; i < n1; i++) {
            int16_t a = acc[i + rot];
            a = (int16_t)(a - (a >> sh) + bip[i]);
            acc[i + rot] = a;
            xs[i] = (uint8_t)(a >= 0);
        }
        for (int i = n1; i < D; i++) {
            int16_t a = acc[i - n1];
            a = (int16_t)(a - (a >> sh) + bip[i]);
            acc[i - n1] = a;
            xs[i] = (uint8_t)(a >= 0);
        }
        xs[SENTINEL_IDX] = 0U;
    }

    if (m->bb_native && mt) {
        dbb_advance(&tc->bb, mt, tok);
    }
}

static inline void ctx_ind_lookup(const ThreadCtx *tc, const Config *cfg, int out[IND_HEADS]) {
    out[0] = -1; out[1] = -1; out[2] = -1; out[3] = -1;
    uint32_t story_len = tc->ind_total - tc->ind_story_start;
    if (story_len < 2U) return;
    uint32_t cur_pos = tc->ind_total - 1U;
    uint32_t win = (uint32_t)cfg->ind_win;
    uint32_t min_p = tc->ind_story_start;
    if (cur_pos > win && (cur_pos - win) > min_p) min_p = cur_pos - win;

    const uint16_t *ring = tc->ind_ring;
    const uint32_t rmask = (uint32_t)(IND_MAX_WIN - 1);
    uint16_t l0 = tc->tok_lag0, l1 = tc->tok_lag1, l2 = tc->tok_lag2, l3 = tc->tok_lag3;

    {
        uint32_t k1 = (uint32_t)l0 | (1U << 28);
        int32_t p = tc->ind_ht[ind_hash32(k1) & IND_HT_MASK];
        if (p >= (int32_t)min_p && (uint32_t)p < cur_pos) {
            if (ring[(uint32_t)p & rmask] == l0) out[0] = (int)ring[((uint32_t)p + 1U) & rmask];
        }
    }
    if (story_len >= 3U) {
        uint32_t k2 = ((uint32_t)l0) ^ ((uint32_t)l1 << 13) ^ (2U << 28);
        int32_t p = tc->ind_ht[ind_hash32(k2) & IND_HT_MASK];
        if (p >= (int32_t)(min_p + 1U) && (uint32_t)p < cur_pos) {
            if (ring[(uint32_t)p & rmask] == l0 && ring[((uint32_t)p - 1U) & rmask] == l1) {
                out[1] = (int)ring[((uint32_t)p + 1U) & rmask];
            }
        }
    }
    if (story_len >= 4U) {
        uint32_t k3 = ((uint32_t)l0) ^ ((uint32_t)l1 << 10) ^ ((uint32_t)l2 << 20) ^ (3U << 28);
        int32_t p = tc->ind_ht[ind_hash32(k3) & IND_HT_MASK];
        if (p >= (int32_t)(min_p + 2U) && (uint32_t)p < cur_pos) {
            if (ring[(uint32_t)p & rmask] == l0 &&
                ring[((uint32_t)p - 1U) & rmask] == l1 &&
                ring[((uint32_t)p - 2U) & rmask] == l2) {
                out[2] = (int)ring[((uint32_t)p + 1U) & rmask];
            }
        }
    }
    if (story_len >= 5U) {
        uint32_t k4 = ((uint32_t)l0) ^ ((uint32_t)l1 << 8) ^ ((uint32_t)l2 << 16) ^ ((uint32_t)l3 << 24);
        int32_t p = tc->ind_ht[ind_hash32(k4) & IND_HT_MASK];
        if (p >= (int32_t)(min_p + 3U) && (uint32_t)p < cur_pos) {
            if (ring[(uint32_t)p & rmask] == l0 &&
                ring[((uint32_t)p - 1U) & rmask] == l1 &&
                ring[((uint32_t)p - 2U) & rmask] == l2 &&
                ring[((uint32_t)p - 3U) & rmask] == l3) {
                out[3] = (int)ring[((uint32_t)p + 1U) & rmask];
            }
        }
    }
}

/* ---------- Clause Evaluation (Pre4 Branchless Prefilter) ---------- */

static inline void eval_bank_pair(
    const uint16_t * __restrict pre4_b,
    const ClauseAct * __restrict act_b,
    const uint8_t * __restrict ch_a,
    const uint8_t * __restrict ch_b,
    int c_start, int c_end, int c_fine,
    uint16_t * __restrict fired,
    int *p_nf, int *p_nff
) {
    int nf = *p_nf, nff = *p_nff;
    for (int c = c_start; c < c_end; c++) {
        const uint16_t *p4 = pre4_b + (size_t)c * 4ULL;
        uint16_t e0 = p4[0], e1 = p4[1], e2 = p4[2], e3 = p4[3];
        if ((ch_a[e0 & 0x7FFFU] ^ (e0 >> 15)) |
            (ch_a[e1 & 0x7FFFU] ^ (e1 >> 15)) |
            (ch_b[e2 & 0x7FFFU] ^ (e2 >> 15)) |
            (ch_b[e3 & 0x7FFFU] ^ (e3 >> 15))) {
            continue;
        }
        const ClauseAct *ca = &act_b[c];
        int na = (int)ca->n_act_a;
        int ok = 1;
        for (int j = 2; j < na; j++) {
            uint16_t e = ca->act_a[j];
            if (ch_a[e & 0x7FFFU] != (uint8_t)(e >> 15)) { ok = 0; break; }
        }
        if (!ok) continue;
        int nb = (int)ca->n_act_b;
        for (int j = 2; j < nb; j++) {
            uint16_t e = ca->act_b[j];
            if (ch_b[e & 0x7FFFU] != (uint8_t)(e >> 15)) { ok = 0; break; }
        }
        if (ok) {
            fired[nf++] = (uint16_t)c;
            if (c < c_fine) nff++;
        }
    }
    *p_nf = nf; *p_nff = nff;
}

static inline void eval_bank_triple(
    const uint16_t * __restrict pre4_b,
    const ClauseAct * __restrict act_b,
    const uint8_t * __restrict ch_a,
    const uint8_t * __restrict ch_b,
    const uint8_t * __restrict ch_c,
    int c_start, int c_end, int c_fine,
    uint16_t * __restrict fired,
    int *p_nf, int *p_nff
) {
    int nf = *p_nf, nff = *p_nff;
    for (int c = c_start; c < c_end; c++) {
        const uint16_t *p4 = pre4_b + (size_t)c * 4ULL;
        uint16_t e0 = p4[0], e1 = p4[1], e2 = p4[2], e3 = p4[3];
        if ((ch_a[e0 & 0x7FFFU] ^ (e0 >> 15)) |
            (ch_a[e1 & 0x7FFFU] ^ (e1 >> 15)) |
            (ch_b[e2 & 0x7FFFU] ^ (e2 >> 15)) |
            (ch_c[e3 & 0x7FFFU] ^ (e3 >> 15))) {
            continue;
        }
        const ClauseAct *ca = &act_b[c];
        int na = (int)ca->n_act_a;
        int ok = 1;
        for (int j = 2; j < na; j++) {
            uint16_t e = ca->act_a[j];
            if (ch_a[e & 0x7FFFU] != (uint8_t)(e >> 15)) { ok = 0; break; }
        }
        if (!ok) continue;
        int nb = (int)ca->n_act_b;
        for (int j = 1; j < nb; j++) {
            uint16_t e = ca->act_b[j];
            if (ch_b[e & 0x7FFFU] != (uint8_t)(e >> 15)) { ok = 0; break; }
        }
        if (!ok) continue;
        int nc = (int)ca->n_act_c;
        for (int j = 1; j < nc; j++) {
            uint16_t e = ca->act_c[j];
            if (ch_c[e & 0x7FFFU] != (uint8_t)(e >> 15)) { ok = 0; break; }
        }
        if (ok) {
            fired[nf++] = (uint16_t)c;
            if (c < c_fine) nff++;
        }
    }
    *p_nf = nf; *p_nff = nff;
}

static inline void eval_bank_single(
    const uint16_t * __restrict pre4_b,
    const ClauseAct * __restrict act_b,
    const uint8_t * __restrict ch_a,
    int c_start, int c_end, int c_fine,
    uint16_t * __restrict fired,
    int *p_nf, int *p_nff
) {
    int nf = *p_nf, nff = *p_nff;
    for (int c = c_start; c < c_end; c++) {
        const uint16_t *p4 = pre4_b + (size_t)c * 4ULL;
        uint16_t e0 = p4[0], e1 = p4[1], e2 = p4[2], e3 = p4[3];
        if ((ch_a[e0 & 0x7FFFU] ^ (e0 >> 15)) |
            (ch_a[e1 & 0x7FFFU] ^ (e1 >> 15)) |
            (ch_a[e2 & 0x7FFFU] ^ (e2 >> 15)) |
            (ch_a[e3 & 0x7FFFU] ^ (e3 >> 15))) {
            continue;
        }
        const ClauseAct *ca = &act_b[c];
        int na = (int)ca->n_act_a;
        int ok = 1;
        for (int j = 4; j < na; j++) {
            uint16_t e = ca->act_a[j];
            if (ch_a[e & 0x7FFFU] != (uint8_t)(e >> 15)) { ok = 0; break; }
        }
        if (ok) {
            fired[nf++] = (uint16_t)c;
            if (c < c_fine) nff++;
        }
    }
    *p_nf = nf; *p_nff = nff;
}

static inline int eval_pool_ctx(
    const HDModel *m,
    const ThreadCtx *tc,
    const PoolTable *pt,
    int bucket,
    uint16_t * __restrict fired,
    int *out_nff,
    int out_nbk[3]
) {
    const uint8_t *ch_a = m->hv_bit0 + (size_t)tc->tok_lag0 * ROW_STRIDE;
    const uint8_t *ch_b = m->hv_bit0 + (size_t)tc->tok_lag1 * ROW_STRIDE + 1;
    const uint8_t *ch_c = m->hv_bit0 + (size_t)tc->tok_lag2 * ROW_STRIDE + 2;
    const uint8_t *ch_d = m->hv_bit0 + (size_t)tc->tok_lag3 * ROW_STRIDE + 3;
    const uint8_t *ch_s = tc->x_slow;

    size_t base = (size_t)bucket * (size_t)pt->C;
    const uint16_t *pre4_b = pt->pre4 + base * 4ULL;
    const ClauseAct *act_b = pt->act  + base;

    int nf = 0, nff = 0;
    int ends[3] = {pt->b0, pt->b0 + pt->b1, pt->C};
    int prev = 0;
    for (int bk = 0; bk < 3; bk++) {
        int nf_before = nf;
        int end = ends[bk];
        if (end > prev) {
            int k = pt->bank_kind[bk];
            if (k == BK_SINGLE_A)      eval_bank_single(pre4_b, act_b, ch_a, prev, end, pt->C_fine, fired, &nf, &nff);
            else if (k == BK_PAIR_AB)  eval_bank_pair(pre4_b, act_b, ch_a, ch_b, prev, end, pt->C_fine, fired, &nf, &nff);
            else if (k == BK_TRIPLE_ABC) eval_bank_triple(pre4_b, act_b, ch_a, ch_b, ch_c, prev, end, pt->C_fine, fired, &nf, &nff);
            else if (k == BK_PAIR_ASLOW) eval_bank_pair(pre4_b, act_b, ch_a, ch_s, prev, end, pt->C_fine, fired, &nf, &nff);
            else                       eval_bank_pair(pre4_b, act_b, ch_a, ch_d, prev, end, pt->C_fine, fired, &nf, &nff);
        }
        if (out_nbk) out_nbk[bk] = nf - nf_before;
        prev = end;
    }
    if (out_nff) *out_nff = nff;
    return nf;
}

static inline uint16_t gather_cbits_ctx(
    const HDModel *m,
    const ThreadCtx *tc,
    const PoolTable *pt,
    size_t gid
) {
    const uint8_t *ch_a = m->hv_bit0 + (size_t)tc->tok_lag0 * ROW_STRIDE;
    const uint8_t *ch_b = m->hv_bit0 + (size_t)tc->tok_lag1 * ROW_STRIDE + 1;
    const uint8_t *ch_c = m->hv_bit0 + (size_t)tc->tok_lag2 * ROW_STRIDE + 2;
    const uint8_t *ch_d = m->hv_bit0 + (size_t)tc->tok_lag3 * ROW_STRIDE + 3;
    const uint8_t *ch_s = tc->x_slow;

    const uint16_t *idx = pt->c_idx + gid * CLAUSE_L;
    int kind = pt->bank_kind[pt->clause_bank[gid]];
    uint32_t bits = 0U;
    if (kind == BK_SINGLE_A) {
        for (int l = 0; l < 16; l++) bits |= ((uint32_t)ch_a[idx[l]] << l);
    } else if (kind == BK_PAIR_AB) {
        for (int l = 0; l < 8; l++)  bits |= ((uint32_t)ch_a[idx[l]] << l);
        for (int l = 8; l < 16; l++) bits |= ((uint32_t)ch_b[idx[l]] << l);
    } else if (kind == BK_TRIPLE_ABC) {
        for (int l = 0; l < 6; l++)  bits |= ((uint32_t)ch_a[idx[l]] << l);
        for (int l = 6; l < 11; l++) bits |= ((uint32_t)ch_b[idx[l]] << l);
        for (int l = 11; l < 16; l++) bits |= ((uint32_t)ch_c[idx[l]] << l);
    } else if (kind == BK_PAIR_ASLOW) {
        for (int l = 0; l < 8; l++)  bits |= ((uint32_t)ch_a[idx[l]] << l);
        for (int l = 8; l < 16; l++) bits |= ((uint32_t)ch_s[idx[l]] << l);
    } else {
        for (int l = 0; l < 8; l++)  bits |= ((uint32_t)ch_a[idx[l]] << l);
        for (int l = 8; l < 16; l++) bits |= ((uint32_t)ch_d[idx[l]] << l);
    }
    return (uint16_t)bits;
}

/* ---------- Weight Readout, Calibration & Branchless TA Feedback ---------- */

static inline int sum_i4_row(const uint8_t * __restrict row, const uint16_t * __restrict fired, int nfu) {
    int sum = 0;
    for (int i = 0; i < nfu; i++) {
        int c = (int)fired[i];
        uint8_t byte = row[c >> 1];
        int nib = (c & 1) ? (int)((byte >> 4) & 0x0FU) : (int)(byte & 0x0FU);
        sum += (nib >= 8) ? (nib - 16) : nib;
    }
    return sum;
}

static inline int sum_i8_row(const int8_t * __restrict row, const uint16_t * __restrict fired, int nfu) {
    int sum = 0;
    for (int i = 0; i < nfu; i++) sum += (int)row[fired[i]];
    return sum;
}

static inline int sum_pool_node(
    const PoolTable *pt,
    int bucket,
    int band,
    int slot_b,
    const uint16_t * __restrict fired,
    int nfu
) {
    if (nfu <= 0) return 0;
    if (pt->is_leaf_pool) {
        const uint8_t *row = pt->w_leaf + ((size_t)bucket * (size_t)pt->num_leaf + (size_t)slot_b) * (size_t)(pt->C >> 1);
        return sum_i4_row(row, fired, nfu);
    }
    if (band == 0 && pt->top_i8) {
        const int8_t *row = pt->w_top + ((size_t)bucket * NUM_TOP + (size_t)slot_b) * (size_t)pt->C;
        return sum_i8_row(row, fired, nfu);
    }
    if (band == 1 && pt->top_i8) {
        const uint8_t *row = pt->w_mid + ((size_t)bucket * NUM_MID + (size_t)slot_b) * (size_t)(pt->C >> 1);
        return sum_i4_row(row, fired, nfu);
    }
    if (band == 2) {
        const uint8_t *row = pt->w_fine + ((size_t)bucket * NUM_FINE + (size_t)slot_b) * (size_t)(pt->C_fine >> 1);
        return sum_i4_row(row, fired, nfu);
    }
    int slot_c = (band == 0) ? slot_b : (NUM_TOP + slot_b);
    const uint8_t *row = pt->w_coarse + ((size_t)bucket * NUM_COARSE + (size_t)slot_c) * (size_t)(pt->C >> 1);
    return sum_i4_row(row, fired, nfu);
}

static inline int scale_vote(int vote, int nf, int vmul, int vreg, int vmax) {
    int vv = (vote * vmul) / (vreg + nf);
    if (vv < -vmax) vv = -vmax;
    if (vv >  vmax) vv =  vmax;
    return vv;
}

static inline int step_w_i4_row(uint8_t *row, int c, int dir) {
    uint8_t *p = row + (c >> 1);
    uint8_t byte = *p;
    int old_w, nw;
    if (c & 1) {
        int nib = (int)((byte >> 4) & 0x0FU);
        old_w = (nib >= 8) ? (nib - 16) : nib;
        nw = old_w + dir;
        if (nw < -7) nw = -7;
        if (nw >  7) nw =  7;
        *p = (uint8_t)((byte & 0x0FU) | (((uint8_t)nw & 0x0FU) << 4));
    } else {
        int nib = (int)(byte & 0x0FU);
        old_w = (nib >= 8) ? (nib - 16) : nib;
        nw = old_w + dir;
        if (nw < -7) nw = -7;
        if (nw >  7) nw =  7;
        *p = (uint8_t)((byte & 0xF0U) | ((uint8_t)nw & 0x0FU));
    }
    return old_w;
}

static inline int step_w_i8_row(int8_t *row, int c, int dir, int wmax) {
    int old_w = (int)row[c];
    int nw = old_w + dir;
    if (nw < -wmax) nw = -wmax;
    if (nw >  wmax) nw =  wmax;
    row[c] = (int8_t)nw;
    return old_w;
}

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
    uint32_t new_inc = 0U;
    for (int l = 0; l < 16; l++) {
        new_inc |= ((uint32_t)(ta[l] >= 0)) << l;
    }
    return (uint16_t)new_inc;
}

static inline void ta_type1(PoolTable *pt, size_t gid, uint32_t cbits, uint64_t *rng) {
    uint32_t ip = (uint32_t)pt->inc_pos[gid];
    uint32_t in = (uint32_t)pt->inc_neg[gid];
    int bk = (int)pt->clause_bank[gid];
    int kind = pt->bank_kind[bk];

    uint64_t r_ret = xorshift64star(rng);
    uint32_t m_ret = (uint32_t)((r_ret | (r_ret >> 16)) & 0xFFFFU);

    uint32_t m_mem = rand_mask16_pow2(rng, pt->k_mem_hi);
    uint32_t m_fgt = rand_mask16_pow2(rng, pt->k_fgt_hi);
    if (kind == BK_PAIR_ASLOW) {
        m_mem = (m_mem & 0x00FFU) | (rand_mask16_pow2(rng, pt->k_mem_lo) & 0xFF00U);
        m_fgt = (m_fgt & 0x00FFU) | (rand_mask16_pow2(rng, pt->k_fgt_lo) & 0xFF00U);
    }

    uint32_t both_exc = (~ip) & (~in) & 0xFFFFU;
    uint32_t ncbits   = (~cbits) & 0xFFFFU;
    uint32_t pos_inc  = cbits  & ((ip & m_ret) | (both_exc & m_mem));
    uint32_t pos_dec  = ncbits & m_fgt;
    uint32_t neg_inc  = ncbits & ((in & m_ret) | (both_exc & m_mem));
    uint32_t neg_dec  = cbits  & m_fgt;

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
    int bk = (int)pt->clause_bank[gid];
    int kind = pt->bank_kind[bk];

    uint32_t m_t2 = rand_mask16_pow2(rng, pt->k_t2_hi);
    if (kind == BK_PAIR_ASLOW) {
        m_t2 = (m_t2 & 0x00FFU) | (rand_mask16_pow2(rng, pt->k_t2_lo) & 0xFF00U);
    }

    uint32_t both_exc = (~ip) & (~in) & m_t2;
    uint32_t pos_inc  = ((~cbits) & 0xFFFFU) & both_exc;
    uint32_t neg_inc  = cbits & both_exc;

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
    int bk = (int)pt->clause_bank[gid];
    int knf = pt->k_nf[bk];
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

/* ---------- Fast Greedy L1+Leaf Draft Walk (Produces v_pred for EntityBB + Caches Path Votes) ---------- */

static inline int greedy_draft_walk(
    const HDModel *m,
    const DynTree *tr,
    int b0, int b1, int b_lf,
    const uint16_t *fired_a, int nf_a, int nff_a,
    const uint16_t *fired_b, int nf_b, int nff_b,
    const uint16_t *fired_lf, int nf_lf,
    const int ind_cand[IND_HEADS],
    const Config *cfg,
    uint16_t walk_nodes[MAX_DEPTH],
    int walk_vote[MAX_DEPTH]
) {
    int node = 0;
    const int vmul_t = (cfg->vmul_top > 0) ? cfg->vmul_top : cfg->vmul;
    const int vreg_t = (cfg->vreg_top >= 0) ? cfg->vreg_top : cfg->vreg;
    const int vmul_m = cfg->vmul, vreg_m = cfg->vreg;
    const int vmul_f = (cfg->vmul_fine > 0) ? cfg->vmul_fine : cfg->vmul;
    const int vreg_f = (cfg->vreg_fine >= 0) ? cfg->vreg_fine : cfg->vreg;
    const int nf_tot  = nf_a + (m->dual_key ? nf_b : 0);
    const int nff_tot = nff_a + (m->dual_key ? nff_b : 0);
    const int D_tree  = tr->depth;

    for (int d = 0; d < D_tree; d++) {
        walk_nodes[d] = (uint16_t)node;
        int band = (int)tr->node_band[node];
        int slot = (int)tr->node_band_slot[node];
        int vote = 0, vv = 0;

        if (band < 3) {
            int is_c = (band != 2);
            int nfa_u = is_c ? nf_a : nff_a;
            vote = sum_pool_node(&m->table_a, b0, band, slot, fired_a, nfa_u);
            if (m->dual_key) {
                int nfb_u = is_c ? nf_b : nff_b;
                vote += sum_pool_node(&m->table_b, b1, band, slot, fired_b, nfb_u);
            }
            int vm = (band == 0) ? vmul_t : ((band == 1) ? vmul_m : vmul_f);
            int vr = (band == 0) ? vreg_t : ((band == 1) ? vreg_m : vreg_f);
            vv = scale_vote(vote, is_c ? nf_tot : nff_tot, vm, vr, THRESH_T);
        } else {
            vote = sum_pool_node(&m->leaf_pool, b_lf, 3, slot, fired_lf, nf_lf);
            vv = (int)m->leaf_pool.leaf_bias[slot] + scale_vote(vote, nf_lf, cfg->leaf_vmul, cfg->leaf_vreg, THRESH_T);
        }
        walk_vote[d] = vote;

        if (m->induct) {
            for (int h = 0; h < IND_HEADS; h++) {
                int vc = ind_cand[h];
                if (vc >= 0 && (int)tr->path_nodes[(size_t)vc * (size_t)D_tree + (size_t)d] == node) {
                    int wh = (int)m->wh[h][d];
                    vv += tr->path_bits[(size_t)vc * (size_t)D_tree + (size_t)d] ? wh : -wh;
                }
            }
        }
        int bit = (vv >= 0) ? 1 : 0;
        int32_t nxt = bit ? tr->child_r[node] : tr->child_l[node];
        if (nxt < 0) return -(nxt + 1);
        node = (int)nxt;
    }
    return 0;
}

static inline int compute_dbb_node_vv(
    const HDModel *m,
    const DynTree *tr,
    const DynBBQuery *bbq,
    int d, int node, int bb_max_vv,
    int out_act[DBB_HEADS], int out_bit[DBB_HEADS]
) {
    int vv = 0;
    int ctx = bbq->ctx_bucket;
    int D_tree = tr->depth;
    for (int h = 0; h < DBB_HEADS; h++) {
        if (out_act) out_act[h] = 0;
        if (out_bit) out_bit[h] = 0;
        int vc = bbq->cand[h];
        if (vc >= 0 && (int)tr->path_nodes[(size_t)vc * (size_t)D_tree + (size_t)d] == node) {
            int yb = (int)tr->path_bits[(size_t)vc * (size_t)D_tree + (size_t)d];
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

/* ---------- Multi-Core Deterministic Bucket-Sharded Training Structures ---------- */

typedef struct {
    uint16_t bucket;
    uint16_t tgt;
    uint16_t n_fired;
    uint16_t n_fired_fine;
    uint16_t nf_bk[3];
    uint16_t p_upd[9];       /* depths 0..8 */
    uint32_t fire_off;       /* offset into fire_c / fire_cbits arena */
    uint64_t ev_rng;
} L1Event;

typedef struct {
    uint16_t bucket;
    uint16_t tgt;
    uint16_t n_fired;
    uint16_t nf_bk[3];
    uint16_t p_upd[MAX_LEAF_DEPTHS]; /* depths 9..D-1 */
    uint32_t fire_off;
    uint64_t ev_rng;
} LeafEvent;

typedef struct {
    L1Event  *ev;
    uint16_t *fire_c;
    uint16_t *fire_cbits;
    int       n_ev;
    int       cap_ev;
    uint32_t  n_fire;
    uint32_t  cap_fire;
} L1Queue;

typedef struct {
    LeafEvent *ev;
    uint16_t  *fire_c;
    uint16_t  *fire_cbits;
    int        n_ev;
    int        cap_ev;
    uint32_t   n_fire;
    uint32_t   cap_fire;
} LeafQueue;

static void l1q_init(L1Queue *q, int max_ev) {
    q->cap_ev = max_ev;
    q->cap_fire = (uint32_t)max_ev * 32U;
    q->ev = (L1Event *)alloc_aligned_zero(64, (size_t)max_ev * sizeof(L1Event));
    q->fire_c = (uint16_t *)alloc_aligned_zero(64, (size_t)q->cap_fire * sizeof(uint16_t));
    q->fire_cbits = (uint16_t *)alloc_aligned_zero(64, (size_t)q->cap_fire * sizeof(uint16_t));
    q->n_ev = 0; q->n_fire = 0;
}

static inline void l1q_ensure_fire(L1Queue *q, uint32_t add) {
    uint32_t need = q->n_fire + add;
    if (need <= q->cap_fire) return;
    uint32_t ncap = q->cap_fire ? q->cap_fire : 4096U;
    while (ncap < need) ncap <<= 1;
    q->fire_c     = (uint16_t *)realloc(q->fire_c,     (size_t)ncap * sizeof(uint16_t));
    q->fire_cbits = (uint16_t *)realloc(q->fire_cbits, (size_t)ncap * sizeof(uint16_t));
    if (!q->fire_c || !q->fire_cbits) { fprintf(stderr, "ERROR: OOM growing L1Queue\n"); exit(1); }
    q->cap_fire = ncap;
}

static void l1q_free(L1Queue *q) {
    free(q->ev); free(q->fire_c); free(q->fire_cbits);
    memset(q, 0, sizeof(*q));
}

static void lfq_init(LeafQueue *q, int max_ev) {
    q->cap_ev = max_ev;
    q->cap_fire = (uint32_t)max_ev * 32U;
    q->ev = (LeafEvent *)alloc_aligned_zero(64, (size_t)max_ev * sizeof(LeafEvent));
    q->fire_c = (uint16_t *)alloc_aligned_zero(64, (size_t)q->cap_fire * sizeof(uint16_t));
    q->fire_cbits = (uint16_t *)alloc_aligned_zero(64, (size_t)q->cap_fire * sizeof(uint16_t));
    q->n_ev = 0; q->n_fire = 0;
}

static inline void lfq_ensure_fire(LeafQueue *q, uint32_t add) {
    uint32_t need = q->n_fire + add;
    if (need <= q->cap_fire) return;
    uint32_t ncap = q->cap_fire ? q->cap_fire : 4096U;
    while (ncap < need) ncap <<= 1;
    q->fire_c     = (uint16_t *)realloc(q->fire_c,     (size_t)ncap * sizeof(uint16_t));
    q->fire_cbits = (uint16_t *)realloc(q->fire_cbits, (size_t)ncap * sizeof(uint16_t));
    if (!q->fire_c || !q->fire_cbits) { fprintf(stderr, "ERROR: OOM growing LeafQueue\n"); exit(1); }
    q->cap_fire = ncap;
}

static void lfq_free(LeafQueue *q) {
    free(q->ev); free(q->fire_c); free(q->fire_cbits);
    memset(q, 0, sizeof(*q));
}

typedef struct {
    HDModel          *m;
    const DynTree    *tr;
    const MorphTable *mt;
    const uint16_t   *tokens;
    const Config     *cfg;
    const uint16_t   *sig_lut;
    int               n_threads;
    int               n_shards;
    int               batch_toks;

    /* Precomputed epoch gate masks */
    uint64_t gmask_l1[3];
    uint64_t tmask_l1;
    int      ush_l1[3];
    uint64_t umod_l1[3];
    uint64_t gmask_lf;
    uint64_t tmask_lf;
    int      ush_lf;
    uint64_t umod_lf;
    uint64_t lbias_gmask;
    uint64_t ind_gmask;
    uint64_t bb_gmask;

    /* Per-shard token ranges and contexts (up to MAX_THREADS) */
    size_t    sh_start[MAX_THREADS];
    size_t    sh_end[MAX_THREADS];
    size_t    sh_cur[MAX_THREADS];
    ThreadCtx sh_ctx[MAX_THREADS];

    /* Owner-sharded queues: [owner_tid][producer_shard] */
    L1Queue   q_a[MAX_THREADS][MAX_THREADS];
    L1Queue   q_b[MAX_THREADS][MAX_THREADS];
    LeafQueue q_leaf[MAX_THREADS];

    /* Thread-local pointer delta accumulators (merged deterministically by tid 0) */
    int16_t   d_wh[MAX_THREADS][IND_HEADS][MAX_DEPTH];
    int16_t   d_bb_wh[MAX_THREADS][DBB_HEADS][DBB_CTX_BUCKETS][MAX_DEPTH];

    pthread_barrier_t bar1;
    pthread_barrier_t bar2;
    int               max_rounds;
} EpochSync;

typedef struct {
    EpochSync *es;
    int        tid;
} WorkerArg;

static inline void apply_l1_event(
    PoolTable *pt,
    const DynTree *tr,
    const EpochSync *es,
    const L1Event *ev,
    const uint16_t *fire_c,
    const uint16_t *fire_cbits,
    uint8_t is_fired[C_FULL]
) {
    int bkt = (int)ev->bucket;
    int n_fired = (int)ev->n_fired;
    int n_fine  = (int)ev->n_fired_fine;
    const uint16_t *fc = fire_c + ev->fire_off;
    const uint16_t *fb = fire_cbits + ev->fire_off;
    for (int i = 0; i < n_fired; i++) is_fired[fc[i]] = 1U;

    size_t base = (size_t)bkt * (size_t)pt->C;
    int D_tree = tr->depth;
    const uint16_t *pnodes = tr->path_nodes + (size_t)ev->tgt * (size_t)D_tree;
    const uint8_t  *pbits  = tr->path_bits  + (size_t)ev->tgt * (size_t)D_tree;
    uint64_t rng = ev->ev_rng;
    int top_wmax = es->cfg->top_wmax;
    uint64_t tmask = es->tmask_l1;

    for (int d = 0; d < 9; d++) {
        int p_upd = (int)ev->p_upd[d];
        if (p_upd <= 0) continue;
        int node   = (int)pnodes[d];
        int dir    = pbits[d] ? 1 : -1;
        int band   = (int)tr->node_band[node];
        int slot_b = (int)tr->node_band_slot[node];
        int is_c   = (band != 2);
        int nfu    = is_c ? n_fired : n_fine;
        int pool_n = is_c ? pt->C : pt->C_fine;
        uint32_t pool_mask = (uint32_t)(pool_n - 1);
        uint64_t gmask = es->gmask_l1[band];
        int ush = es->ush_l1[band];
        uint64_t umod = es->umod_l1[band];

        int use_i8 = (band == 0 && pt->top_i8);
        int8_t  *wrow_i8 = NULL;
        uint8_t *wrow_i4 = NULL;
        if (use_i8) {
            wrow_i8 = pt->w_top + ((size_t)bkt * NUM_TOP + (size_t)slot_b) * (size_t)pt->C;
        } else if (band == 2) {
            wrow_i4 = pt->w_fine + ((size_t)bkt * NUM_FINE + (size_t)slot_b) * (size_t)(pt->C_fine >> 1);
        } else if (pt->top_i8) {
            wrow_i4 = pt->w_mid + ((size_t)bkt * NUM_MID + (size_t)slot_b) * (size_t)(pt->C >> 1);
        } else {
            int slot_c = (band == 0) ? slot_b : (NUM_TOP + slot_b);
            wrow_i4 = pt->w_coarse + ((size_t)bkt * NUM_COARSE + (size_t)slot_c) * (size_t)(pt->C >> 1);
        }

        for (int i = 0; i < nfu; i++) {
            uint64_t rg = xorshift64star(&rng);
            if ((rg & gmask) >= (uint64_t)p_upd) continue;
            int c = (int)fc[i];
            int old_w = use_i8 ? step_w_i8_row(wrow_i8, c, dir, top_wmax)
                               : step_w_i4_row(wrow_i4, c, dir);
            if (old_w == 0) continue;
            if (tmask == 0ULL || (((rg >> 24) & tmask) == 0ULL)) {
                size_t gid = base + (size_t)c;
                if ((old_w > 0 && dir > 0) || (old_w < 0 && dir < 0)) {
                    int bk  = (int)pt->clause_bank[gid];
                    int cap = pt->ta_cap[bk];
                    int nfb = (int)ev->nf_bk[bk];
                    if (cap <= 0 || nfb <= cap || ((int)((rg >> 32) % (uint64_t)nfb) < cap)) {
                        ta_type1(pt, gid, (uint32_t)fb[i], &rng);
                    }
                } else {
                    ta_type2(pt, gid, (uint32_t)fb[i], &rng);
                }
            }
        }

        uint64_t prod = (uint64_t)pool_n * (uint64_t)p_upd;
        uint64_t r_k  = xorshift64star(&rng) & umod;
        int k_trials  = (int)((prod + r_k) >> ush);
        for (int j = 0; j < k_trials; j++) {
            int c = (int)(xorshift64star(&rng) & pool_mask);
            if (!is_fired[c]) ta_weaken_unfired(pt, base + (size_t)c, &rng);
        }
    }

    for (int i = 0; i < n_fired; i++) is_fired[fc[i]] = 0U;
}

static inline void apply_leaf_event_slice(
    PoolTable *pt,
    const DynTree *tr,
    const EpochSync *es,
    const LeafEvent *ev,
    const uint16_t *fire_c,
    const uint16_t *fire_cbits,
    int tid,
    int n_threads,
    uint8_t is_fired[C_FULL]
) {
    int C = pt->C;
    int chunk = C / n_threads;
    int c_lo = tid * chunk;
    int c_hi = c_lo + chunk;
    uint32_t chunk_mask = (uint32_t)(chunk - 1);

    int bkt = (int)ev->bucket;
    int n_fired = (int)ev->n_fired;
    const uint16_t *fc = fire_c + ev->fire_off;
    const uint16_t *fb = fire_cbits + ev->fire_off;
    for (int i = 0; i < n_fired; i++) {
        int c = (int)fc[i];
        if (c >= c_lo && c < c_hi) is_fired[c] = 1U;
    }

    size_t base = (size_t)bkt * (size_t)C;
    int D_tree = tr->depth;
    int n_ld = D_tree - 9;
    const uint16_t *pnodes = tr->path_nodes + (size_t)ev->tgt * (size_t)D_tree + 9;
    const uint8_t  *pbits  = tr->path_bits  + (size_t)ev->tgt * (size_t)D_tree + 9;
    uint64_t rng = splitmix64_mix(ev->ev_rng ^ ((uint64_t)(tid + 1) * 0x9E3779B97F4A7C15ULL));
    uint64_t gmask = es->gmask_lf;
    uint64_t tmask = es->tmask_lf;
    int ush = es->ush_lf;
    uint64_t umod = es->umod_lf;
    uint64_t lbg = es->lbias_gmask;

    for (int ld = 0; ld < n_ld; ld++) {
        int p_upd = (int)ev->p_upd[ld];
        if (p_upd <= 0) continue;
        int node   = (int)pnodes[ld];
        int dir    = pbits[ld] ? 1 : -1;
        int slot_b = (int)tr->node_band_slot[node];

        /* Owner-exclusive per-leaf prior bias update (slot_b % T == tid) */
        if ((slot_b % n_threads) == tid) {
            uint64_t rb = xorshift64star(&rng);
            if ((rb & lbg) < (uint64_t)p_upd) {
                int nb = (int)pt->leaf_bias[slot_b] + dir;
                if (nb < -48) nb = -48;
                if (nb >  48) nb =  48;
                pt->leaf_bias[slot_b] = (int8_t)nb;
            }
        }

        /* Owner-exclusive clause slice [c_lo, c_hi) -> disjoint w_leaf byte range & TA range! */
        uint8_t *wrow = pt->w_leaf + ((size_t)bkt * (size_t)pt->num_leaf + (size_t)slot_b) * (size_t)(C >> 1);
        for (int i = 0; i < n_fired; i++) {
            int c = (int)fc[i];
            if (c < c_lo || c >= c_hi) continue;
            uint64_t rg = xorshift64star(&rng);
            if ((rg & gmask) >= (uint64_t)p_upd) continue;
            int old_w = step_w_i4_row(wrow, c, dir);
            if (old_w == 0) continue;
            if (tmask == 0ULL || (((rg >> 24) & tmask) == 0ULL)) {
                size_t gid = base + (size_t)c;
                if ((old_w > 0 && dir > 0) || (old_w < 0 && dir < 0)) {
                    int bk  = (int)pt->clause_bank[gid];
                    int cap = pt->ta_cap[bk];
                    int nfb = (int)ev->nf_bk[bk];
                    if (cap <= 0 || nfb <= cap || ((int)((rg >> 32) % (uint64_t)nfb) < cap)) {
                        ta_type1(pt, gid, (uint32_t)fb[i], &rng);
                    }
                } else {
                    ta_type2(pt, gid, (uint32_t)fb[i], &rng);
                }
            }
        }

        /* Unfired weakening strictly within this thread's owned clause slice [c_lo, c_hi) */
        uint64_t prod = (uint64_t)chunk * (uint64_t)p_upd;
        uint64_t r_k  = xorshift64star(&rng) & umod;
        int k_trials  = (int)((prod + r_k) >> ush);
        for (int j = 0; j < k_trials; j++) {
            int c = c_lo + (int)(xorshift64star(&rng) & chunk_mask);
            if (!is_fired[c]) ta_weaken_unfired(pt, base + (size_t)c, &rng);
        }
    }

    for (int i = 0; i < n_fired; i++) {
        int c = (int)fc[i];
        if (c >= c_lo && c < c_hi) is_fired[c] = 0U;
    }
}

static void run_phase1_shard(EpochSync *es, int sh) {
    HDModel *m = es->m;
    const DynTree *tr = es->tr;
    const MorphTable *mt = es->mt;
    const Config *cfg = es->cfg;
    const uint16_t *sig_lut = es->sig_lut;
    ThreadCtx *tc = &es->sh_ctx[sh];
    int T = es->n_threads;

    /* Reset producer sh's outgoing queues and pointer deltas */
    for (int own = 0; own < T; own++) {
        es->q_a[own][sh].n_ev = 0; es->q_a[own][sh].n_fire = 0;
        if (m->dual_key) {
            es->q_b[own][sh].n_ev = 0; es->q_b[own][sh].n_fire = 0;
        }
    }
    if (m->has_leaf) {
        es->q_leaf[sh].n_ev = 0; es->q_leaf[sh].n_fire = 0;
    }
    memset(es->d_wh[sh], 0, sizeof(es->d_wh[sh]));
    memset(es->d_bb_wh[sh], 0, sizeof(es->d_bb_wh[sh]));

    size_t pos = es->sh_cur[sh];
    size_t end = es->sh_end[sh];
    if (pos >= end) return;
    size_t lim = pos + (size_t)es->batch_toks;
    if (lim > end) lim = end;

    uint16_t fired_a[C_FULL], fired_b[C_FULL], fired_lf[C_FULL];
    uint16_t walk_nodes[MAX_DEPTH];
    int      walk_vote[MAX_DEPTH];

    const int vmul_t = (cfg->vmul_top > 0) ? cfg->vmul_top : cfg->vmul;
    const int vreg_t = (cfg->vreg_top >= 0) ? cfg->vreg_top : cfg->vreg;
    const int vmul_m = cfg->vmul, vreg_m = cfg->vreg;
    const int vmul_f = (cfg->vmul_fine > 0) ? cfg->vmul_fine : cfg->vmul;
    const int vreg_f = (cfg->vreg_fine >= 0) ? cfg->vreg_fine : cfg->vreg;
    const int D_tree = tr->depth;
    const uint64_t ind_gm = es->ind_gmask;
    const uint64_t bb_gm  = es->bb_gmask;

    for (; pos < lim; pos++) {
        uint16_t tgt = es->tokens[pos];
        int b0 = (int)m->tok_bucket[tc->tok_lag0];
        int nff_a = 0, nfb_a[3] = {0, 0, 0};
        int nf_a = eval_pool_ctx(m, tc, &m->table_a, b0, fired_a, &nff_a, nfb_a);

        int b1 = 0, nf_b = 0, nff_b = 0, nfb_b[3] = {0, 0, 0};
        if (m->dual_key) {
            b1 = (int)m->tok_bucket[tc->tok_lag1];
            nf_b = eval_pool_ctx(m, tc, &m->table_b, b1, fired_b, &nff_b, nfb_b);
        }

        int b_lf = 0, nf_lf = 0, nfb_lf[3] = {0, 0, 0};
        if (m->has_leaf) {
            b_lf = (int)m->tok_leaf_bkt[tc->tok_lag0];
            nf_lf = eval_pool_ctx(m, tc, &m->leaf_pool, b_lf, fired_lf, NULL, nfb_lf);
        }

        int ind_cand[IND_HEADS] = {-1, -1, -1, -1};
        if (m->induct) ctx_ind_lookup(tc, cfg, ind_cand);

        int walk_valid = 0;
        DynBBQuery bbq;
        bbq.ctx_bucket = 7;
        if (m->bb_native && mt) {
            int v_pred = greedy_draft_walk(m, tr, b0, b1, b_lf,
                                           fired_a, nf_a, nff_a, fired_b, nf_b, nff_b,
                                           fired_lf, nf_lf, ind_cand, cfg, walk_nodes, walk_vote);
            walk_valid = 1;
            dbb_query(&tc->bb, mt, tc->tok_lag0, v_pred, &bbq);
        }

        const uint16_t *pnodes = tr->path_nodes + (size_t)tgt * (size_t)D_tree;
        const uint8_t  *pbits  = tr->path_bits  + (size_t)tgt * (size_t)D_tree;
        int nf_tot = nf_a + nf_b;
        int nff_tot = nff_a + nff_b;

        uint16_t p_upd_all[MAX_DEPTH];
        for (int d = 0; d < D_tree; d++) {
            int node   = (int)pnodes[d];
            int y      = (int)pbits[d];
            int band   = (int)tr->node_band[node];
            int slot_b = (int)tr->node_band_slot[node];
            int vv_base = 0;

            if (band < 3) {
                int is_c = (band != 2);
                int vote = 0;
                if (walk_valid && (int)walk_nodes[d] == node) {
                    vote = walk_vote[d];
                } else {
                    vote = sum_pool_node(&m->table_a, b0, band, slot_b, fired_a, is_c ? nf_a : nff_a);
                    if (m->dual_key) {
                        vote += sum_pool_node(&m->table_b, b1, band, slot_b, fired_b, is_c ? nf_b : nff_b);
                    }
                }
                int vm = (band == 0) ? vmul_t : ((band == 1) ? vmul_m : vmul_f);
                int vr = (band == 0) ? vreg_t : ((band == 1) ? vreg_m : vreg_f);
                vv_base = scale_vote(vote, is_c ? nf_tot : nff_tot, vm, vr, THRESH_T);
            } else {
                int vote = (walk_valid && (int)walk_nodes[d] == node)
                    ? walk_vote[d]
                    : sum_pool_node(&m->leaf_pool, b_lf, 3, slot_b, fired_lf, nf_lf);
                vv_base = (int)m->leaf_pool.leaf_bias[slot_b]
                        + scale_vote(vote, nf_lf, cfg->leaf_vmul, cfg->leaf_vreg, THRESH_T);
            }

            int vv_ind = 0;
            int ind_act[IND_HEADS] = {0, 0, 0, 0};
            int ind_bit[IND_HEADS] = {0, 0, 0, 0};
            if (m->induct) {
                for (int h = 0; h < IND_HEADS; h++) {
                    int vc = ind_cand[h];
                    if (vc >= 0 && (int)tr->path_nodes[(size_t)vc * (size_t)D_tree + (size_t)d] == node) {
                        int yb = (int)tr->path_bits[(size_t)vc * (size_t)D_tree + (size_t)d];
                        ind_act[h] = 1; ind_bit[h] = yb;
                        int wh = (int)m->wh[h][d];
                        vv_ind += yb ? wh : -wh;
                    }
                }
            }

            int vv_bb = 0;
            int bb_act[DBB_HEADS] = {0, 0, 0, 0, 0, 0, 0};
            int bb_bit[DBB_HEADS] = {0, 0, 0, 0, 0, 0, 0};
            if (m->bb_native && mt) {
                vv_bb = compute_dbb_node_vv(m, tr, &bbq, d, node, cfg->bb_max_vv, bb_act, bb_bit);
            }

            int vv_tot = vv_base + vv_ind + vv_bb;
            if (vv_tot < -THRESH_T) vv_tot = -THRESH_T;
            if (vv_tot >  THRESH_T) vv_tot =  THRESH_T;

            int q_tot = (int)sig_lut[vv_tot + 64];
            int p_upd = (y == 1) ? (4096 - q_tot) : q_tot;
            p_upd_all[d] = (uint16_t)p_upd;

            /* Local delta accumulation for tiny global pointer weights */
            if (m->induct && p_upd > 0) {
                for (int h = 0; h < IND_HEADS; h++) {
                    if (!ind_act[h]) continue;
                    if ((xorshift64star(&tc->rng) & ind_gm) < (uint64_t)p_upd) {
                        es->d_wh[sh][h][d] += (int16_t)((ind_bit[h] == y) ? 1 : -1);
                    }
                }
            }
            if (m->bb_native && mt && p_upd > 0) {
                int bctx = bbq.ctx_bucket;
                for (int h = 0; h < DBB_HEADS; h++) {
                    if (!bb_act[h]) continue;
                    if ((xorshift64star(&tc->rng) & bb_gm) < (uint64_t)p_upd) {
                        es->d_bb_wh[sh][h][bctx][d] += (int16_t)((bb_bit[h] == y) ? 1 : -1);
                    }
                }
            }
        }

        /* Enqueue table_a event into owner queue (b0 % T) with pre-gathered clause bits */
        {
            int own = b0 % T;
            L1Queue *q = &es->q_a[own][sh];
            if (q->n_ev < q->cap_ev) {
                l1q_ensure_fire(q, (uint32_t)nf_a);
                L1Event *ev = &q->ev[q->n_ev++];
                ev->bucket = (uint16_t)b0;
                ev->tgt = tgt;
                ev->n_fired = (uint16_t)nf_a;
                ev->n_fired_fine = (uint16_t)nff_a;
                ev->nf_bk[0] = (uint16_t)nfb_a[0];
                ev->nf_bk[1] = (uint16_t)nfb_a[1];
                ev->nf_bk[2] = (uint16_t)nfb_a[2];
                for (int d = 0; d < 9; d++) ev->p_upd[d] = p_upd_all[d];
                ev->fire_off = q->n_fire;
                ev->ev_rng = xorshift64star(&tc->rng) | 1ULL;
                size_t base = (size_t)b0 * (size_t)m->table_a.C;
                for (int i = 0; i < nf_a; i++) {
                    uint16_t c = fired_a[i];
                    q->fire_c[q->n_fire] = c;
                    q->fire_cbits[q->n_fire] = gather_cbits_ctx(m, tc, &m->table_a, base + (size_t)c);
                    q->n_fire++;
                }
            }
        }

        /* Enqueue table_b event into owner queue (b1 % T) */
        if (m->dual_key) {
            int own = b1 % T;
            L1Queue *q = &es->q_b[own][sh];
            if (q->n_ev < q->cap_ev) {
                l1q_ensure_fire(q, (uint32_t)nf_b);
                L1Event *ev = &q->ev[q->n_ev++];
                ev->bucket = (uint16_t)b1;
                ev->tgt = tgt;
                ev->n_fired = (uint16_t)nf_b;
                ev->n_fired_fine = (uint16_t)nff_b;
                ev->nf_bk[0] = (uint16_t)nfb_b[0];
                ev->nf_bk[1] = (uint16_t)nfb_b[1];
                ev->nf_bk[2] = (uint16_t)nfb_b[2];
                for (int d = 0; d < 9; d++) ev->p_upd[d] = p_upd_all[d];
                ev->fire_off = q->n_fire;
                ev->ev_rng = xorshift64star(&tc->rng) | 1ULL;
                size_t base = (size_t)b1 * (size_t)m->table_b.C;
                for (int i = 0; i < nf_b; i++) {
                    uint16_t c = fired_b[i];
                    q->fire_c[q->n_fire] = c;
                    q->fire_cbits[q->n_fire] = gather_cbits_ctx(m, tc, &m->table_b, base + (size_t)c);
                    q->n_fire++;
                }
            }
        }

        /* Enqueue leaf_pool event into producer queue q_leaf[sh] */
        if (m->has_leaf) {
            LeafQueue *q = &es->q_leaf[sh];
            if (q->n_ev < q->cap_ev) {
                lfq_ensure_fire(q, (uint32_t)nf_lf);
                LeafEvent *ev = &q->ev[q->n_ev++];
                ev->bucket = (uint16_t)b_lf;
                ev->tgt = tgt;
                ev->n_fired = (uint16_t)nf_lf;
                ev->nf_bk[0] = (uint16_t)nfb_lf[0];
                ev->nf_bk[1] = (uint16_t)nfb_lf[1];
                ev->nf_bk[2] = (uint16_t)nfb_lf[2];
                for (int ld = 0; ld < D_tree - 9; ld++) ev->p_upd[ld] = p_upd_all[9 + ld];
                ev->fire_off = q->n_fire;
                ev->ev_rng = xorshift64star(&tc->rng) | 1ULL;
                size_t base = (size_t)b_lf * (size_t)m->leaf_pool.C;
                for (int i = 0; i < nf_lf; i++) {
                    uint16_t c = fired_lf[i];
                    q->fire_c[q->n_fire] = c;
                    q->fire_cbits[q->n_fire] = gather_cbits_ctx(m, tc, &m->leaf_pool, base + (size_t)c);
                    q->n_fire++;
                }
            }
        }

        ctx_advance(tc, m, cfg, mt, tgt);
    }

    es->sh_cur[sh] = pos;
}

static void run_phase2_owner(EpochSync *es, int tid, uint8_t is_fired[C_FULL]) {
    HDModel *m = es->m;
    const DynTree *tr = es->tr;
    int S = es->n_shards;
    int T = es->n_threads;

    /* Drain table_a queues owned by tid in strict deterministic producer order 0..S-1 */
    for (int sh = 0; sh < S; sh++) {
        const L1Queue *q = &es->q_a[tid][sh];
        for (int i = 0; i < q->n_ev; i++) {
            apply_l1_event(&m->table_a, tr, es, &q->ev[i], q->fire_c, q->fire_cbits, is_fired);
        }
    }

    /* Drain table_b queues owned by tid in strict deterministic producer order 0..S-1 */
    if (m->dual_key) {
        for (int sh = 0; sh < S; sh++) {
            const L1Queue *q = &es->q_b[tid][sh];
            for (int i = 0; i < q->n_ev; i++) {
                apply_l1_event(&m->table_b, tr, es, &q->ev[i], q->fire_c, q->fire_cbits, is_fired);
            }
        }
    }

    /* Drain leaf_pool clause slice [c_lo, c_hi) & leaf_bias slots (slot % T == tid) */
    if (m->has_leaf) {
        for (int sh = 0; sh < S; sh++) {
            const LeafQueue *q = &es->q_leaf[sh];
            for (int i = 0; i < q->n_ev; i++) {
                apply_leaf_event_slice(&m->leaf_pool, tr, es, &q->ev[i], q->fire_c, q->fire_cbits,
                                       tid, T, is_fired);
            }
        }
    }

    /* Thread 0 deterministically merges tiny global pointer deltas (52 B + 728 B) */
    if (tid == 0) {
        int D_tree = tr->depth;
        if (m->induct) {
            for (int sh = 0; sh < S; sh++) {
                for (int h = 0; h < IND_HEADS; h++) {
                    for (int d = 0; d < D_tree; d++) {
                        int delta = (int)es->d_wh[sh][h][d];
                        if (delta == 0) continue;
                        int nw = (int)m->wh[h][d] + delta;
                        if (nw < 0) nw = 0;
                        if (nw > 64) nw = 64;
                        m->wh[h][d] = (int8_t)nw;
                    }
                }
            }
        }
        if (m->bb_native) {
            for (int sh = 0; sh < S; sh++) {
                for (int h = 0; h < DBB_HEADS; h++) {
                    for (int c = 0; c < DBB_CTX_BUCKETS; c++) {
                        for (int d = 0; d < D_tree; d++) {
                            int delta = (int)es->d_bb_wh[sh][h][c][d];
                            if (delta == 0) continue;
                            int nw = (int)m->bb_wh[h][c][d] + delta;
                            if (h == 6) {
                                if (nw < -64) nw = -64;
                                if (nw > 0)   nw = 0;
                            } else {
                                if (nw < 0)  nw = 0;
                                if (nw > 64) nw = 64;
                            }
                            m->bb_wh[h][c][d] = (int8_t)nw;
                        }
                    }
                }
            }
        }
    }
}

static void *worker_thread_fn(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    EpochSync *es = wa->es;
    int tid = wa->tid;
    int T = es->n_threads;
    int S = es->n_shards;
    uint8_t is_fired[C_FULL];
    memset(is_fired, 0, sizeof(is_fired));

    for (int r = 0; r < es->max_rounds; r++) {
        /* Phase 1: Parallel read-only forward pass over assigned shards (sh % T == tid) */
        for (int sh = tid; sh < S; sh += T) {
            run_phase1_shard(es, sh);
        }
        if (T > 1) pthread_barrier_wait(&es->bar1);

        /* Phase 2: Parallel owner-exclusive apply over owned buckets & leaf clause slice */
        run_phase2_owner(es, tid, is_fired);
        if (T > 1) pthread_barrier_wait(&es->bar2);
    }
    return NULL;
}

static void train_epoch_sharded(
    HDModel *m,
    const DynTree *tr,
    const MorphTable *mt,
    const uint16_t *tokens,
    size_t n_toks,
    const Config *cfg,
    int ep,
    uint64_t *rng_seed
) {
    if (n_toks < 2) return;
    int T = cfg->threads;
    int S = (cfg->shards >= T) ? cfg->shards : T;
    if (T < 1) T = 1;
    if (T > MAX_THREADS) T = MAX_THREADS;
    if (S > MAX_THREADS) S = MAX_THREADS;

    EpochSync *es = (EpochSync *)alloc_aligned_zero(64, sizeof(EpochSync));
    es->m = m;
    es->tr = tr;
    es->mt = mt;
    es->tokens = tokens;
    es->cfg = cfg;
    es->sig_lut = get_sig_lut(cfg->sig_mode);
    es->n_threads = T;
    es->n_shards  = S;
    es->batch_toks = cfg->batch_toks;

    const uint64_t base_denom = 4096ULL;
    es->tmask_l1 = (cfg->ta_shift > 0) ? ((1ULL << cfg->ta_shift) - 1ULL) : 0ULL;
    for (int band = 0; band < 3; band++) {
        int ws = cfg->w_shift + ((band == 0 && m->top_i8) ? cfg->top_w_shift_delta : 0);
        if (ws < 0) ws = 0;
        es->gmask_l1[band] = (base_denom << ws) - 1ULL;
        int ush = 15 + ws + cfg->ta_shift;
        es->ush_l1[band]  = ush;
        es->umod_l1[band] = (1ULL << ush) - 1ULL;
    }
    {
        int ws_lf = cfg->w_shift + cfg->leaf_w_shift_d;
        if (ws_lf < 0) ws_lf = 0;
        es->gmask_lf    = (base_denom << ws_lf) - 1ULL;
        es->tmask_lf    = es->tmask_l1;
        es->ush_lf      = 15 + ws_lf + cfg->ta_shift;
        es->umod_lf     = (1ULL << es->ush_lf) - 1ULL;
        es->lbias_gmask = (base_denom << (ws_lf + cfg->leaf_bias_shift)) - 1ULL;
    }
    es->ind_gmask = (base_denom << (cfg->w_shift + cfg->ind_shift)) - 1ULL;
    es->bb_gmask  = (base_denom << (cfg->w_shift + cfg->bb_shift)) - 1ULL;

    /* Partition tokens into S story-aligned shards snapping to EOS boundaries */
    size_t prev_cut = 0;
    size_t max_sh_len = 0;
    for (int sh = 0; sh < S; sh++) {
        size_t s_begin = prev_cut;
        size_t s_end;
        if (sh == S - 1) {
            s_end = n_toks;
        } else {
            size_t target = ((size_t)(sh + 1) * n_toks) / (size_t)S;
            if (target < s_begin) target = s_begin;
            while (target < n_toks && (int)tokens[target] != cfg->eos_id) target++;
            if (target < n_toks) target++; /* Include trailing EOS in previous shard */
            s_end = target;
        }
        prev_cut = s_end;
        es->sh_start[sh] = s_begin;
        es->sh_end[sh]   = s_end;
        ctx_reset(&es->sh_ctx[sh], cfg, mt);
        es->sh_ctx[sh].rng = splitmix64_mix((*rng_seed) ^ ((uint64_t)ep * 0xBF58476D1CE4E5B9ULL) ^ ((uint64_t)(sh + 1) * 0x9E3779B97F4A7C15ULL)) | 1ULL;
        if (s_begin < s_end) {
            ctx_advance(&es->sh_ctx[sh], m, cfg, mt, tokens[s_begin]);
            es->sh_cur[sh] = s_begin + 1;
            size_t len = s_end - (s_begin + 1);
            if (len > max_sh_len) max_sh_len = len;
        } else {
            es->sh_cur[sh] = s_end;
        }
    }
    *rng_seed = splitmix64_mix(*rng_seed + (uint64_t)ep);

    es->max_rounds = (int)((max_sh_len + (size_t)cfg->batch_toks - 1) / (size_t)cfg->batch_toks);

    for (int own = 0; own < T; own++) {
        for (int sh = 0; sh < S; sh++) {
            l1q_init(&es->q_a[own][sh], cfg->batch_toks);
            if (m->dual_key) l1q_init(&es->q_b[own][sh], cfg->batch_toks);
        }
    }
    if (m->has_leaf) {
        for (int sh = 0; sh < S; sh++) lfq_init(&es->q_leaf[sh], cfg->batch_toks);
    }

    if (T == 1) {
        WorkerArg wa = {es, 0};
        worker_thread_fn(&wa);
    } else {
        pthread_barrier_init(&es->bar1, NULL, (unsigned)T);
        pthread_barrier_init(&es->bar2, NULL, (unsigned)T);
        pthread_t threads[MAX_THREADS];
        WorkerArg wargs[MAX_THREADS];
        for (int t = 1; t < T; t++) {
            wargs[t].es = es;
            wargs[t].tid = t;
            if (pthread_create(&threads[t], NULL, worker_thread_fn, &wargs[t]) != 0) {
                fprintf(stderr, "ERROR: pthread_create failed\n");
                exit(1);
            }
        }
        wargs[0].es = es; wargs[0].tid = 0;
        worker_thread_fn(&wargs[0]);
        for (int t = 1; t < T; t++) pthread_join(threads[t], NULL);
        pthread_barrier_destroy(&es->bar1);
        pthread_barrier_destroy(&es->bar2);
    }

    for (int own = 0; own < T; own++) {
        for (int sh = 0; sh < S; sh++) {
            l1q_free(&es->q_a[own][sh]);
            if (m->dual_key) l1q_free(&es->q_b[own][sh]);
        }
    }
    if (m->has_leaf) {
        for (int sh = 0; sh < S; sh++) lfq_free(&es->q_leaf[sh]);
    }
    free(es);
}

/* ---------- Exact True Cross-Entropy Evaluation Stream ---------- */

typedef struct {
    uint64_t loss_q32;
    uint64_t top_loss_q32;
    uint64_t mid_loss_q32;
    uint64_t fine_loss_q32;
    uint64_t leaf_loss_q32;
    uint64_t pred_tokens;
    uint64_t fire_l1_sum;
    uint64_t fire_leaf_sum;
    uint64_t bb_abs_vv_sum;
    uint64_t bb_match_cnt[DBB_HEADS];
    uint64_t bb_hit_cnt[DBB_HEADS];
    uint64_t decode_ns;
} EvalResult;

static EvalResult eval_stream(
    const HDModel *m,
    const DynTree *tr,
    const MorphTable *mt,
    const uint16_t *tokens,
    size_t n_toks,
    const Config *cfg
) {
    EvalResult res;
    memset(&res, 0, sizeof(res));
    res.pred_tokens = (n_toks > 1) ? (uint64_t)(n_toks - 1) : 0ULL;
    if (n_toks < 2) return res;

    ThreadCtx *tc = (ThreadCtx *)alloc_aligned_zero(64, sizeof(ThreadCtx));
    ctx_reset(tc, cfg, mt);
    ctx_advance(tc, m, cfg, mt, tokens[0]);

    uint16_t fired_a[C_FULL], fired_b[C_FULL], fired_lf[C_FULL];
    uint16_t walk_nodes[MAX_DEPTH];
    int      walk_vote[MAX_DEPTH];

    const int vmul_t = (cfg->vmul_top > 0) ? cfg->vmul_top : cfg->vmul;
    const int vreg_t = (cfg->vreg_top >= 0) ? cfg->vreg_top : cfg->vreg;
    const int vmul_m = cfg->vmul, vreg_m = cfg->vreg;
    const int vmul_f = (cfg->vmul_fine > 0) ? cfg->vmul_fine : cfg->vmul;
    const int vreg_f = (cfg->vreg_fine >= 0) ? cfg->vreg_fine : cfg->vreg;
    const int D_tree = tr->depth;
    const uint16_t * __restrict sig_lut = get_sig_lut(cfg->sig_mode);

    uint64_t t0 = now_ns();
    for (size_t t = 1; t < n_toks; t++) {
        uint16_t tgt = tokens[t];
        int b0 = (int)m->tok_bucket[tc->tok_lag0];
        int nff_a = 0;
        int nf_a = eval_pool_ctx(m, tc, &m->table_a, b0, fired_a, &nff_a, NULL);

        int b1 = 0, nf_b = 0, nff_b = 0;
        if (m->dual_key) {
            b1 = (int)m->tok_bucket[tc->tok_lag1];
            nf_b = eval_pool_ctx(m, tc, &m->table_b, b1, fired_b, &nff_b, NULL);
        }

        int b_lf = 0, nf_lf = 0;
        if (m->has_leaf) {
            b_lf = (int)m->tok_leaf_bkt[tc->tok_lag0];
            nf_lf = eval_pool_ctx(m, tc, &m->leaf_pool, b_lf, fired_lf, NULL, NULL);
        }

        res.fire_l1_sum   += (uint64_t)(nf_a + nf_b);
        res.fire_leaf_sum += (uint64_t)nf_lf;

        int ind_cand[IND_HEADS] = {-1, -1, -1, -1};
        if (m->induct) ctx_ind_lookup(tc, cfg, ind_cand);

        int walk_valid = 0;
        DynBBQuery bbq;
        bbq.ctx_bucket = 7;
        if (m->bb_native && mt) {
            int v_pred = greedy_draft_walk(m, tr, b0, b1, b_lf,
                                           fired_a, nf_a, nff_a, fired_b, nf_b, nff_b,
                                           fired_lf, nf_lf, ind_cand, cfg, walk_nodes, walk_vote);
            walk_valid = 1;
            dbb_query(&tc->bb, mt, tc->tok_lag0, v_pred, &bbq);
            for (int h = 0; h < DBB_HEADS; h++) {
                if (bbq.cand[h] >= 0) {
                    res.bb_match_cnt[h]++;
                    if (bbq.cand[h] == (int)tgt) res.bb_hit_cnt[h]++;
                }
            }
        }

        const uint16_t *pnodes = tr->path_nodes + (size_t)tgt * (size_t)D_tree;
        const uint8_t  *pbits  = tr->path_bits  + (size_t)tgt * (size_t)D_tree;
        int nf_tot = nf_a + nf_b;
        int nff_tot = nff_a + nff_b;

        for (int d = 0; d < D_tree; d++) {
            int node   = (int)pnodes[d];
            int y      = (int)pbits[d];
            int band   = (int)tr->node_band[node];
            int slot_b = (int)tr->node_band_slot[node];
            int vv_base = 0;

            if (band < 3) {
                int is_c = (band != 2);
                int vote = 0;
                if (walk_valid && (int)walk_nodes[d] == node) {
                    vote = walk_vote[d];
                } else {
                    vote = sum_pool_node(&m->table_a, b0, band, slot_b, fired_a, is_c ? nf_a : nff_a);
                    if (m->dual_key) {
                        vote += sum_pool_node(&m->table_b, b1, band, slot_b, fired_b, is_c ? nf_b : nff_b);
                    }
                }
                int vm = (band == 0) ? vmul_t : ((band == 1) ? vmul_m : vmul_f);
                int vr = (band == 0) ? vreg_t : ((band == 1) ? vreg_m : vreg_f);
                vv_base = scale_vote(vote, is_c ? nf_tot : nff_tot, vm, vr, THRESH_T);
            } else {
                int vote = (walk_valid && (int)walk_nodes[d] == node)
                    ? walk_vote[d]
                    : sum_pool_node(&m->leaf_pool, b_lf, 3, slot_b, fired_lf, nf_lf);
                vv_base = (int)m->leaf_pool.leaf_bias[slot_b]
                        + scale_vote(vote, nf_lf, cfg->leaf_vmul, cfg->leaf_vreg, THRESH_T);
            }

            int vv_ind = 0;
            if (m->induct) {
                for (int h = 0; h < IND_HEADS; h++) {
                    int vc = ind_cand[h];
                    if (vc >= 0 && (int)tr->path_nodes[(size_t)vc * (size_t)D_tree + (size_t)d] == node) {
                        int wh = (int)m->wh[h][d];
                        vv_ind += tr->path_bits[(size_t)vc * (size_t)D_tree + (size_t)d] ? wh : -wh;
                    }
                }
            }

            int vv_bb = 0;
            if (m->bb_native && mt) {
                vv_bb = compute_dbb_node_vv(m, tr, &bbq, d, node, cfg->bb_max_vv, NULL, NULL);
                res.bb_abs_vv_sum += (uint64_t)(vv_bb < 0 ? -vv_bb : vv_bb);
            }

            int vv_tot = vv_base + vv_ind + vv_bb;
            if (vv_tot < -THRESH_T) vv_tot = -THRESH_T;
            if (vv_tot >  THRESH_T) vv_tot =  THRESH_T;

            /* CRITICAL: Ground-truth branch probability ONLY. Never max(q, 4096 - q). */
            int q  = (int)sig_lut[vv_tot + 64];
            int pq = (y == 1) ? q : (4096 - q);
            uint64_t nll = NLL_Q32_LUT[pq];
            res.loss_q32 += nll;
            if (band == 0)      res.top_loss_q32  += nll;
            else if (band == 1) res.mid_loss_q32  += nll;
            else if (band == 2) res.fine_loss_q32 += nll;
            else                res.leaf_loss_q32 += nll;
        }

        ctx_advance(tc, m, cfg, mt, tgt);
    }
    res.decode_ns = now_ns() - t0;
    free(tc);
    return res;
}

/* ---------- Diagnostics, Synthetic Decode Bench & Weight Hash ---------- */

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
    if (pt->is_leaf_pool) {
        h = hash_bytes_fnv1a(h, pt->w_leaf, (size_t)pt->num_buckets * (size_t)pt->num_leaf * (size_t)(pt->C / 2));
        h = hash_bytes_fnv1a(h, (const uint8_t *)pt->leaf_bias, (size_t)pt->num_leaf);
    } else {
        if (pt->top_i8) {
            h = hash_bytes_fnv1a(h, (const uint8_t *)pt->w_top, (size_t)pt->num_buckets * NUM_TOP * (size_t)pt->C);
            h = hash_bytes_fnv1a(h, pt->w_mid, (size_t)pt->num_buckets * NUM_MID * (size_t)(pt->C / 2));
        } else {
            h = hash_bytes_fnv1a(h, pt->w_coarse, (size_t)pt->num_buckets * NUM_COARSE * (size_t)(pt->C / 2));
        }
        h = hash_bytes_fnv1a(h, pt->w_fine, (size_t)pt->num_buckets * NUM_FINE * (size_t)(pt->C_fine / 2));
    }
    return h;
}

static uint64_t compute_weight_hash(const HDModel *m) {
    uint64_t h = 14695981039346656037ULL;
    h = hash_pool_fnv1a(h, &m->table_a);
    if (m->dual_key) h = hash_pool_fnv1a(h, &m->table_b);
    if (m->has_leaf) h = hash_pool_fnv1a(h, &m->leaf_pool);
    if (m->induct)   h = hash_bytes_fnv1a(h, (const uint8_t *)m->wh, sizeof(m->wh));
    if (m->bb_native) h = hash_bytes_fnv1a(h, (const uint8_t *)m->bb_wh, sizeof(m->bb_wh));
    return h;
}

static void accum_pool_polar(const PoolTable *pt, uint64_t *psum, uint64_t *pden, uint64_t *inc, uint64_t *ctot) {
    size_t tot_c = (size_t)pt->num_buckets * (size_t)pt->C;
    uint64_t ps = 0, ic = 0;
    for (size_t gid = 0; gid < tot_c; gid++) {
        const int8_t *tp = pt->ta_pos + gid * CLAUSE_L;
        const int8_t *tn = pt->ta_neg + gid * CLAUSE_L;
        for (int l = 0; l < CLAUSE_L; l++) {
            int p = (int)tp[l], n = (int)tn[l];
            ps += (uint64_t)(p < 0 ? -p : p) + (uint64_t)(n < 0 ? -n : n);
            if (p >= 0) ic++;
            if (n >= 0) ic++;
        }
    }
    *psum += ps;
    *pden += (uint64_t)tot_c * (uint64_t)(CLAUSE_L * 2);
    *inc  += ic;
    *ctot += (uint64_t)tot_c;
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
        rebuild_act_lit(pt, gid);
    }
}

/* ---------- CLI Entry Point ---------- */

int main(int argc, char **argv) {
    init_tables();

    Config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.dim = 4096;
    cfg.buckets = 16;
    cfg.dual_key = 1;
    cfg.top_i8 = 1;
    cfg.top_wmax = 31;
    cfg.ctx_mode = CTX_4GRAM_SLOW;
    cfg.b0 = 512; cfg.b1 = 1280; cfg.b2 = 256;
    cfg.tol = 0;
    cfg.slow_sh = 4;

    cfg.leaf_buckets = 1;
    cfg.leaf_clauses = 512;
    cfg.leaf_vmul = 18;
    cfg.leaf_vreg = 2;
    cfg.leaf_k_nf0 = 6;
    cfg.leaf_k_nf1 = 8;
    cfg.leaf_ta_cap0 = 4;
    cfg.leaf_ta_cap1 = 6;
    cfg.leaf_w_shift_d = 0;
    cfg.leaf_bias_shift = 1;

    cfg.induct = 1;
    cfg.ind_win = 1024;
    cfg.ind_shift = 5;
    cfg.bb_native = 1;
    cfg.bb_shift = 2;
    cfg.bb_max_vv = 40;

    cfg.sig_mode = 1;
    cfg.vmul = 16; cfg.vreg = 4;
    cfg.vmul_top = 8; cfg.vreg_top = 4;
    cfg.vmul_fine = 18; cfg.vreg_fine = 2;
    cfg.k_mem_crisp = 1; cfg.k_fgt_crisp = 2; cfg.k_t2_crisp = 1;
    cfg.k_mem_slow  = 3; cfg.k_fgt_slow  = 1; cfg.k_t2_slow  = 2;
    cfg.k_nf0 = 7; cfg.k_nf1 = 9; cfg.k_nf2 = 9;
    cfg.w_shift = 0; cfg.top_w_shift_delta = -1; cfg.ta_shift = 0;
    cfg.w_anneal = 1; cfg.ta_anneal = 1;
    cfg.max_w_shift = 5; cfg.max_ta_shift = 7;
    cfg.ta_cap0 = 4; cfg.ta_cap1 = 8; cfg.ta_cap2 = 3;
    cfg.half_cap_scale = 1;

    cfg.threads = 1;
    cfg.shards = 0;
    cfg.batch_toks = 256;
    cfg.sync_mode = 0;

    cfg.eos_id = 2;
    cfg.epochs = 1;
    cfg.train_tokens = 0;
    cfg.seed = 42ULL;

    const char *train_path = "data/train_bpe512.u16";
    const char *val_path   = "data/val_bpe512.u16";
    const char *tree_path  = "data/semfreq_tree.bin";
    const char *rank_path  = "data/tok_rank.u16";
    const char *morph_path = "data/morph_v512.bin";
    const char *arm_name   = "v10_run";
    uint64_t val_bytes     = 276519ULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--arm") == 0 && i + 1 < argc) arm_name = argv[++i];
        else if (strcmp(argv[i], "--dim") == 0 && i + 1 < argc) cfg.dim = atoi(argv[++i]);
        else if (strcmp(argv[i], "--buckets") == 0 && i + 1 < argc) cfg.buckets = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dual-key") == 0 && i + 1 < argc) cfg.dual_key = atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-i8") == 0 && i + 1 < argc) cfg.top_i8 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-wmax") == 0 && i + 1 < argc) cfg.top_wmax = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ctx-mode") == 0 && i + 1 < argc) {
            const char *s = argv[++i];
            if (strcmp(s, "2lag") == 0)            cfg.ctx_mode = CTX_2LAG;
            else if (strcmp(s, "4gram_slow") == 0) cfg.ctx_mode = CTX_4GRAM_SLOW;
            else if (strcmp(s, "4lag") == 0)       cfg.ctx_mode = CTX_4LAG;
            else { fprintf(stderr, "Unknown --ctx-mode: %s\n", s); return 1; }
        }
        else if (strcmp(argv[i], "--leaf-buckets") == 0 && i + 1 < argc) cfg.leaf_buckets = atoi(argv[++i]);
        else if (strcmp(argv[i], "--leaf-clauses") == 0 && i + 1 < argc) cfg.leaf_clauses = atoi(argv[++i]);
        else if (strcmp(argv[i], "--leaf-vmul") == 0 && i + 1 < argc) cfg.leaf_vmul = atoi(argv[++i]);
        else if (strcmp(argv[i], "--leaf-vreg") == 0 && i + 1 < argc) cfg.leaf_vreg = atoi(argv[++i]);
        else if (strcmp(argv[i], "--leaf-k-nf0") == 0 && i + 1 < argc) cfg.leaf_k_nf0 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--leaf-k-nf1") == 0 && i + 1 < argc) cfg.leaf_k_nf1 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--leaf-bias-shift") == 0 && i + 1 < argc) cfg.leaf_bias_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--induct") == 0 && i + 1 < argc) cfg.induct = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ind-shift") == 0 && i + 1 < argc) cfg.ind_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bb-native") == 0 && i + 1 < argc) cfg.bb_native = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bb-shift") == 0 && i + 1 < argc) cfg.bb_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bb-max-vv") == 0 && i + 1 < argc) cfg.bb_max_vv = atoi(argv[++i]);
        else if (strcmp(argv[i], "--w-shift") == 0 && i + 1 < argc) cfg.w_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ta-shift") == 0 && i + 1 < argc) cfg.ta_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--w-anneal") == 0 && i + 1 < argc) cfg.w_anneal = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) cfg.threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--shards") == 0 && i + 1 < argc) cfg.shards = atoi(argv[++i]);
        else if (strcmp(argv[i], "--batch-toks") == 0 && i + 1 < argc) cfg.batch_toks = atoi(argv[++i]);
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) cfg.epochs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--train-tokens") == 0 && i + 1 < argc) cfg.train_tokens = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) cfg.seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--train") == 0 && i + 1 < argc) train_path = argv[++i];
        else if (strcmp(argv[i], "--val") == 0 && i + 1 < argc) val_path = argv[++i];
        else if (strcmp(argv[i], "--tree") == 0 && i + 1 < argc) tree_path = argv[++i];
        else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) rank_path = argv[++i];
        else if (strcmp(argv[i], "--morph") == 0 && i + 1 < argc) morph_path = argv[++i];
        else if (strcmp(argv[i], "--val-bytes") == 0 && i + 1 < argc) val_bytes = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--eval-untrained") == 0) cfg.eval_untrained = 1;
        else if (strcmp(argv[i], "--bench-decode-k") == 0 && i + 1 < argc) cfg.bench_decode_k = atoi(argv[++i]);
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }

    if (cfg.threads < 1 || cfg.threads > MAX_THREADS || (cfg.threads & (cfg.threads - 1)) != 0) {
        fprintf(stderr, "ERROR: --threads must be power of 2 in [1, %d]\n", MAX_THREADS);
        return 1;
    }
    if (cfg.shards <= 0) cfg.shards = cfg.threads;
    if (cfg.shards < cfg.threads || cfg.shards > MAX_THREADS) {
        fprintf(stderr, "ERROR: --shards must be in [threads, %d]\n", MAX_THREADS);
        return 1;
    }
    if (cfg.batch_toks < 1 || cfg.batch_toks > MAX_BATCH_TOKS) {
        fprintf(stderr, "ERROR: --batch-toks must be in [1, %d]\n", MAX_BATCH_TOKS);
        return 1;
    }
    if (cfg.leaf_clauses < 64 || cfg.leaf_clauses > C_FULL || (cfg.leaf_clauses & (cfg.leaf_clauses - 1)) != 0) {
        fprintf(stderr, "ERROR: --leaf-clauses must be power of 2 in [64, %d]\n", C_FULL);
        return 1;
    }

    DynTree tree;
    if (load_dyn_tree(tree_path, &tree) != 0) return 1;

    size_t n_rank = 0;
    uint16_t *tok_rank = load_u16_file(rank_path, 0, &n_rank);
    if (!tok_rank || (int)n_rank != tree.vocab_size) {
        fprintf(stderr, "ERROR: tok_rank size mismatch (%zu vs %d)\n", n_rank, tree.vocab_size);
        return 1;
    }

    MorphTable mt;
    int have_mt = 0;
    if (cfg.bb_native) {
        if (load_morph_table(morph_path, tree.vocab_size, &mt) != 0) return 1;
        have_mt = 1;
    }

    size_t n_val = 0;
    uint16_t *val_toks = load_u16_file(val_path, 0, &n_val);
    if (!val_toks) return 1;

    size_t n_train = 0;
    uint16_t *train_toks = NULL;
    if (!cfg.eval_untrained && cfg.epochs >= 1) {
        train_toks = load_u16_file(train_path, cfg.train_tokens, &n_train);
        if (!train_toks) return 1;
    }

    HDModel *model = (HDModel *)alloc_aligned_zero(64, sizeof(HDModel));
    model_init(model, &cfg, &tree, tok_rank);

    if (cfg.bench_decode_k > 0) {
        uint64_t st = cfg.seed ^ 0x123456789ABCDEF0ULL;
        populate_pool_synthetic(&model->table_a, cfg.bench_decode_k, &st);
        if (model->dual_key) populate_pool_synthetic(&model->table_b, cfg.bench_decode_k, &st);
        if (model->has_leaf) populate_pool_synthetic(&model->leaf_pool, cfg.bench_decode_k, &st);
    }

    uint64_t rng_seed = cfg.seed ? cfg.seed : 1ULL;
    uint64_t train_ns_pure = 0ULL;

    if (!cfg.eval_untrained && cfg.epochs >= 1) {
        for (int ep = 1; ep <= cfg.epochs; ep++) {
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
            uint64_t ts0 = now_ns();
            train_epoch_sharded(model, &tree, have_mt ? &mt : NULL, train_toks, n_train, &ep_cfg, ep, &rng_seed);
            uint64_t ep_ns = now_ns() - ts0;
            train_ns_pure += ep_ns;

            EvalResult ev = eval_stream(model, &tree, have_mt ? &mt : NULL, val_toks, n_val, &cfg);
            uint64_t bpb  = (((ev.loss_q32 >> 32) * 10000ULL) + (((ev.loss_q32 & 0xFFFFFFFFULL) * 10000ULL) >> 32)) / val_bytes;
            uint64_t cbpb = ((((ev.top_loss_q32 + ev.mid_loss_q32) >> 32) * 10000ULL) + ((((ev.top_loss_q32 + ev.mid_loss_q32) & 0xFFFFFFFFULL) * 10000ULL) >> 32)) / val_bytes;
            uint64_t fbpb = (((ev.fine_loss_q32 >> 32) * 10000ULL) + (((ev.fine_loss_q32 & 0xFFFFFFFFULL) * 10000ULL) >> 32)) / val_bytes;
            uint64_t lbpb = (((ev.leaf_loss_q32 >> 32) * 10000ULL) + (((ev.leaf_loss_q32 & 0xFFFFFFFFULL) * 10000ULL) >> 32)) / val_bytes;
            uint64_t ktps = (ep_ns > 0) ? ((uint64_t)n_train * 1000000ULL / ep_ns) : 0ULL;
            fprintf(stderr, "[%s V=%d T=%d S=%d ep %d/%d] val_bpb=%llu.%04llu (d0..6=%llu.%04llu d7..8=%llu.%04llu d9..=%llu.%04llu) ep_ms=%llu (%llu ktok/s)\n",
                    arm_name, tree.vocab_size, cfg.threads, cfg.shards, ep, cfg.epochs,
                    (unsigned long long)(bpb / 10000ULL), (unsigned long long)(bpb % 10000ULL),
                    (unsigned long long)(cbpb / 10000ULL), (unsigned long long)(cbpb % 10000ULL),
                    (unsigned long long)(fbpb / 10000ULL), (unsigned long long)(fbpb % 10000ULL),
                    (unsigned long long)(lbpb / 10000ULL), (unsigned long long)(lbpb % 10000ULL),
                    (unsigned long long)(ep_ns / 1000000ULL), (unsigned long long)ktps);
        }
    }

    EvalResult ev = eval_stream(model, &tree, have_mt ? &mt : NULL, val_toks, n_val, &cfg);
    uint64_t whash = compute_weight_hash(model);
    uint64_t l1_ps = 0, l1_pd = 0, l1_ic = 0, l1_ct = 0;
    accum_pool_polar(&model->table_a, &l1_ps, &l1_pd, &l1_ic, &l1_ct);
    if (model->dual_key) accum_pool_polar(&model->table_b, &l1_ps, &l1_pd, &l1_ic, &l1_ct);
    uint64_t lf_ps = 0, lf_pd = 0, lf_ic = 0, lf_ct = 0;
    if (model->has_leaf) accum_pool_polar(&model->leaf_pool, &lf_ps, &lf_pd, &lf_ic, &lf_ct);

    printf("ARM=%s\n", arm_name);
    printf("VOCAB_SIZE=%d\n", tree.vocab_size);
    printf("TREE_DEPTH=%d\n", tree.depth);
    printf("NUM_LEAF_NODES=%d\n", tree.num_leaf);
    printf("D=%d\n", cfg.dim);
    printf("BUCKETS=%d\n", cfg.buckets);
    printf("LEAF_BUCKETS=%d\n", model->has_leaf ? cfg.leaf_buckets : 0);
    printf("LEAF_CLAUSES=%d\n", model->has_leaf ? cfg.leaf_clauses : 0);
    printf("THREADS=%d\n", cfg.threads);
    printf("SHARDS=%d\n", cfg.shards);
    printf("BATCH_TOKS=%d\n", cfg.batch_toks);
    printf("BB_NATIVE=%d\n", cfg.bb_native);
    printf("INDUCT=%d\n", cfg.induct);
    printf("TRAIN_TOKENS=%llu\n", (unsigned long long)n_train);
    printf("EPOCHS=%d\n", cfg.epochs);
    printf("L1_BYTES=%llu\n", (unsigned long long)model_l1_bytes(model));
    printf("LEAF_BYTES=%llu\n", (unsigned long long)model_leaf_bytes(model));
    printf("IND_BYTES=%llu\n", (unsigned long long)model_induct_bytes(model));
    printf("BB_BYTES=%llu\n", (unsigned long long)model_bb_bytes(model));
    printf("MODEL_BYTES=%llu\n", (unsigned long long)model_total_bytes(model));
    printf("LOSS_Q32=%llu\n", (unsigned long long)ev.loss_q32);
    printf("TOP_LOSS_Q32=%llu\n", (unsigned long long)ev.top_loss_q32);
    printf("MID_LOSS_Q32=%llu\n", (unsigned long long)ev.mid_loss_q32);
    printf("FINE_LOSS_Q32=%llu\n", (unsigned long long)ev.fine_loss_q32);
    printf("LEAF_LOSS_Q32=%llu\n", (unsigned long long)ev.leaf_loss_q32);
    printf("VAL_PRED_TOKENS=%llu\n", (unsigned long long)ev.pred_tokens);
    printf("VAL_BYTES=%llu\n", (unsigned long long)val_bytes);
    printf("FIRE_L1_SUM=%llu\n", (unsigned long long)ev.fire_l1_sum);
    printf("FIRE_L1_DEN=%llu\n", (unsigned long long)(ev.pred_tokens * (uint64_t)C_FULL));
    printf("FIRE_LEAF_SUM=%llu\n", (unsigned long long)ev.fire_leaf_sum);
    printf("FIRE_LEAF_DEN=%llu\n", (unsigned long long)(ev.pred_tokens * (uint64_t)(model->has_leaf ? cfg.leaf_clauses : 1)));
    printf("L1_POLAR_SUM=%llu\n", (unsigned long long)l1_ps);
    printf("L1_POLAR_DEN=%llu\n", (unsigned long long)(l1_pd ? l1_pd : 1ULL));
    printf("LEAF_POLAR_SUM=%llu\n", (unsigned long long)lf_ps);
    printf("LEAF_POLAR_DEN=%llu\n", (unsigned long long)(lf_pd ? lf_pd : 1ULL));
    printf("BB_ABS_VV_SUM=%llu\n", (unsigned long long)ev.bb_abs_vv_sum);
    for (int h = 0; h < DBB_HEADS; h++) {
        printf("BB_MATCH_%d=%llu\n", h, (unsigned long long)ev.bb_match_cnt[h]);
        printf("BB_HIT_%d=%llu\n", h, (unsigned long long)ev.bb_hit_cnt[h]);
    }
    printf("DECODE_NS=%llu\n", (unsigned long long)ev.decode_ns);
    printf("TRAIN_PURE_MS=%llu\n", (unsigned long long)(train_ns_pure / 1000000ULL));
    printf("WEIGHT_HASH=0x%016llx\n", (unsigned long long)whash);

    model_free(model);
    free(model);
    free(val_toks);
    free(train_toks);
    free(tok_rank);
    if (have_mt) free_morph_table(&mt);
    free_dyn_tree(&tree);
    return 0;
}
