/*
 * hd_tm_chat.c — Unified V=8192 Pure-Integer, Pure-Tsetlin Conversational &
 *                Reasoning Language Model Engine (HD-TM v11 / Alien-Chat)
 *
 * Strictly 100% Pure-Integer, Pure-Tsetlin (0 FP, 0 BPTT, 0 backprop, 0 Adam):
 *   1. Dual-Key Frequency-Striped MoE L1 (B=16..512, C_half=1024, d0..4 int8, d5..8 int4)
 *   2. Always-On Additive Shared Base Trunk (--shared-trunk 1, C=1024, 159 KiB)
 *   3. 3-Tier Factored Shared Leaf Pool (d9..12, 7680 nodes, B_leaf=1, C_leaf=512, 1.90 MiB)
 *   4. Layer 2 Crisp Critic + W=512 POPCNT Conceptual Retrieval + Live EntityBB & Chat-Role
 *      state bits (--l2 1 --popcnt 1, C_l2=1024, 159 KiB)
 *   5. Vocab-Agnostic StreamEntityBB (stream_bb_dyn.h, 728 B) + 4-Head Induction (52 B)
 *      across all 13 tree depths (d0..12)
 *   6. Two-Phase Deterministic Multi-Core Bucket-Sharded Training (-pthread, 0 locks/atomics)
 *   7. Portable Checkpointing (--save-ckpt / --load-ckpt, verified FNV-1a WEIGHT_HASH)
 *      + Resumable Chunk Training (--train-offset / --train-tokens / --start-epoch)
 *   8. Library Mode (#define HD_TM_CHAT_LIB) for interactive alien_chat.c with O(1)
 *      context cloning, exact pure-integer tree sampling, and NLL scoring.
 *   9. True Cross-Entropy Scoring: pq = (y == 1) ? q : (4096 - q).
 */

#define _POSIX_C_SOURCE 200809L

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../hd-tm/hd_luts.h"
#include "../hd-tm/stream_bb_dyn.h"
#include "bpe_codec.h"

#define MAX_VOCAB         8192
#define MAX_DEPTH         13
#define MAX_NODES         (MAX_VOCAB - 1)
#define NUM_TOP           31    /* depths 0..4 */
#define NUM_MID           96    /* depths 5..6 */
#define NUM_COARSE        127   /* depths 0..6 */
#define NUM_FINE          384   /* depths 7..8 */
#define MAX_LEAF_NODES    (MAX_NODES - 511)
#define MAX_LEAF_DEPTHS   4     /* depths 9..12 */

#define C_FULL            2048
#define C_HALF            1024
#define C_FINE_FULL       512
#define C_FINE_HALF       256
#define CLAUSE_L          16
#define THRESH_T          64
#define MAX_DIM           4096
#define ROW_STRIDE        (MAX_DIM + 32)
#define SENTINEL_IDX      (MAX_DIM + 12)

/* Layer 2 Zero-Noise Crisp Unbundled Interface + POPCNT + EntityBB + Chat-Role + Topic HV */
#define CRISP_THERM_OFF    0
#define CRISP_THERM_LEN    32
#define CRISP_BLOOM_S_OFF  32
#define CRISP_BLOOM_S_LEN  256
#define CRISP_BLOOM_L_OFF  288
#define CRISP_BLOOM_L_LEN  512
#define CRISP_PRED_OFF     800
#define CRISP_PRED_LEN     512
#define CRISP_LAG0_OFF     1312
#define CRISP_LAG0_LEN     512
#define CRISP_RET_TOK_OFF  1824
#define CRISP_RET_TOK_LEN  512
#define CRISP_RET_EP_OFF   2336
#define CRISP_RET_EP_LEN   256
#define CRISP_RET_META_OFF 2592
#define CRISP_RET_META_LEN 32
#define CRISP_BB_META_OFF  2624
#define CRISP_BB_META_LEN  64
#define CRISP_BB_PRIM_OFF  2688
#define CRISP_BB_PRIM_LEN  256
#define CRISP_BB_REC_OFF   2944
#define CRISP_BB_REC_LEN   256
#define CRISP_BB_ROLE_OFF  3200
#define CRISP_BB_ROLE_LEN  256
#define CRISP_TOPIC_OFF    3456
#define CRISP_TOPIC_LEN    256
#define CRISP_DIM          3712
#define CRISP_SENTINEL     3712
#define CRISP_ROW_STRIDE   3776

#define BLOOM_WIN_S        8
#define BLOOM_WIN_L        32
#define BLOOM_MAX_FIRES    64

#define RET_MAX_WIN        512
#define RET_WIN_MASK       (RET_MAX_WIN - 1)

#define CTX_2LAG           0
#define CTX_4GRAM_SLOW     1
#define CTX_4LAG           2

#define BK_SINGLE_A        0
#define BK_PAIR_AB         1
#define BK_TRIPLE_ABC      2
#define BK_PAIR_ASLOW      3
#define BK_PAIR_AD         4
#define BK_PAIR_ATOPIC     5

#define IND_HEADS          4
#define IND_HT_SIZE        8192
#define IND_HT_MASK        (IND_HT_SIZE - 1)
#define IND_MAX_WIN        2048

/* v12 Prompt-Keyword Copy & Relevance Sidecar (624 B learned int8) */
#define PKW_SLOTS          8
#define PKW_HEADS          6
#define PKW_CTX            8

#define MAX_THREADS        16
#define MAX_BATCH_TOKS     1024
#define MAX_EV_FIRES       64

#define TREE_MAGIC         0x54524539U
#define CKPT_MAGIC         0x48445432U /* "HDT2" (v12 with topic_route/topic_bank2/prompt_bank flags) */

/* Special chat role token defaults (matching prep_chat_corpus.py) */
#define CHAT_ROLE_NONE     0
#define CHAT_ROLE_USER     1
#define CHAT_ROLE_THOUGHT  2
#define CHAT_ROLE_ASST     3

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

static uint64_t CHAT_BIT_UNPACK8[256];
static int CHAT_TABLES_INIT = 0;

static void chat_init_tables(void) {
    if (CHAT_TABLES_INIT) return;
    for (int m = 0; m < 256; m++) {
        uint64_t v = 0ULL;
        for (int b = 0; b < 8; b++) {
            if ((m >> b) & 1) v |= (1ULL << (b * 8));
        }
        CHAT_BIT_UNPACK8[m] = v;
    }
    CHAT_TABLES_INIT = 1;
}

static inline const uint16_t *chat_get_sig_lut(int sig_mode) {
    if (sig_mode == 1) return SIG_LUT_12;
    if (sig_mode == 2) return SIG_LUT_20;
    return SIG_LUT_16;
}

static inline void chat_unpack16_to_bytes(uint32_t mask, uint8_t out[16]) {
    uint64_t w0 = CHAT_BIT_UNPACK8[mask & 0xFFU];
    uint64_t w1 = CHAT_BIT_UNPACK8[(mask >> 8) & 0xFFU];
    memcpy(out + 0, &w0, 8);
    memcpy(out + 8, &w1, 8);
}

#ifdef _WIN32
#include <malloc.h>
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

static void *chat_alloc_aligned_zero(size_t align, size_t bytes) {
    void *p = NULL;
    if (bytes == 0) bytes = align;
#ifdef _WIN32
    p = _aligned_malloc(bytes, align);
    if (!p) {
        fprintf(stderr, "ERROR: OOM allocating %zu bytes\n", bytes);
        exit(1);
    }
#else
    if (posix_memalign(&p, align, bytes) != 0 || !p) {
        fprintf(stderr, "ERROR: OOM allocating %zu bytes\n", bytes);
        exit(1);
    }
#endif
    memset(p, 0, bytes);
    return p;
}

static void chat_free_aligned(void *p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

static uint64_t chat_now_ns(void) {
#ifdef _WIN32
    LARGE_INTEGER q, f;
    QueryPerformanceCounter(&q);
    QueryPerformanceFrequency(&f);
    uint64_t t = (uint64_t)q.QuadPart;
    uint64_t d = (uint64_t)(f.QuadPart ? f.QuadPart : 1);
    return (t / d) * 1000000000ULL + ((t % d) * 1000000000ULL) / d;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

#ifdef __APPLE__
typedef struct {
    pthread_mutex_t mtx;
    pthread_cond_t  cv;
    unsigned        count;
    unsigned        target;
    unsigned        epoch;
} chat_barrier_t;

static inline int chat_barrier_init(chat_barrier_t *b, unsigned n) {
    pthread_mutex_init(&b->mtx, NULL);
    pthread_cond_init(&b->cv, NULL);
    b->count = 0U; b->target = n; b->epoch = 0U;
    return 0;
}
static inline void chat_barrier_wait(chat_barrier_t *b) {
    pthread_mutex_lock(&b->mtx);
    unsigned ep = b->epoch;
    if (++b->count >= b->target) {
        b->count = 0U;
        b->epoch++;
        pthread_cond_broadcast(&b->cv);
    } else {
        while (ep == b->epoch) pthread_cond_wait(&b->cv, &b->mtx);
    }
    pthread_mutex_unlock(&b->mtx);
}
static inline void chat_barrier_destroy(chat_barrier_t *b) {
    pthread_mutex_destroy(&b->mtx);
    pthread_cond_destroy(&b->cv);
}
#else
typedef pthread_barrier_t chat_barrier_t;
static inline int  chat_barrier_init(chat_barrier_t *b, unsigned n) { return pthread_barrier_init(b, NULL, n); }
static inline void chat_barrier_wait(chat_barrier_t *b) { pthread_barrier_wait(b); }
static inline void chat_barrier_destroy(chat_barrier_t *b) { pthread_barrier_destroy(b); }
#endif

/* ---------- Dynamic SemFreq Binary Tree (V in {512, 4096, 8192}) ---------- */

typedef struct {
    int       vocab_size;
    int       depth;
    int       num_nodes;
    int       num_leaf;
    uint16_t *path_nodes;
    uint8_t  *path_bits;
    int32_t  *child_l;
    int32_t  *child_r;
    uint8_t  *node_depth;
    uint8_t  *node_band;       /* 0=top(d0..4), 1=mid(d5..6), 2=fine(d7..8), 3=leaf(d9..D-1) */
    uint16_t *node_band_slot;
} DynTree;

static int load_dyn_tree(const char *path, DynTree *tr) {
    memset(tr, 0, sizeof(*tr));
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open tree %s\n", path); return -1; }
    uint32_t hdr[3];
    if (fread(hdr, sizeof(uint32_t), 3, f) != 3 || hdr[0] != TREE_MAGIC) {
        fprintf(stderr, "ERROR: invalid tree header in %s\n", path);
        fclose(f); return -1;
    }
    int V = (int)hdr[1];
    int D = (int)hdr[2];
    if (V < 512 || V > MAX_VOCAB || D < 9 || D > MAX_DEPTH || (1 << D) != V) {
        fprintf(stderr, "ERROR: unsupported tree V=%d D=%d\n", V, D);
        fclose(f); return -1;
    }
    tr->vocab_size = V;
    tr->depth = D;
    tr->num_nodes = V - 1;
    tr->num_leaf = (V > 512) ? (tr->num_nodes - 511) : 0;

    tr->path_nodes     = (uint16_t *)malloc((size_t)V * (size_t)D * sizeof(uint16_t));
    tr->path_bits      = (uint8_t  *)malloc((size_t)V * (size_t)D * sizeof(uint8_t));
    tr->child_l        = (int32_t  *)malloc((size_t)tr->num_nodes * sizeof(int32_t));
    tr->child_r        = (int32_t  *)malloc((size_t)tr->num_nodes * sizeof(int32_t));
    tr->node_depth     = (uint8_t  *)malloc((size_t)tr->num_nodes * sizeof(uint8_t));
    tr->node_band      = (uint8_t  *)malloc((size_t)tr->num_nodes * sizeof(uint8_t));
    tr->node_band_slot = (uint16_t *)malloc((size_t)tr->num_nodes * sizeof(uint16_t));

    if (fread(tr->path_nodes, sizeof(uint16_t), (size_t)V * (size_t)D, f) != (size_t)V * (size_t)D ||
        fread(tr->path_bits,  sizeof(uint8_t),  (size_t)V * (size_t)D, f) != (size_t)V * (size_t)D ||
        fread(tr->child_l,    sizeof(int32_t),  (size_t)tr->num_nodes, f) != (size_t)tr->num_nodes ||
        fread(tr->child_r,    sizeof(int32_t),  (size_t)tr->num_nodes, f) != (size_t)tr->num_nodes) {
        fprintf(stderr, "ERROR: truncated tree file %s\n", path);
        fclose(f); return -1;
    }
    fclose(f);

    memset(tr->node_depth, 0xFF, (size_t)tr->num_nodes);
    for (int v = 0; v < V; v++) {
        for (int d = 0; d < D; d++) {
            uint16_t n = tr->path_nodes[(size_t)v * (size_t)D + (size_t)d];
            tr->node_depth[n] = (uint8_t)d;
        }
    }
    uint16_t top_i = 0, mid_i = 0, fine_i = 0, leaf_i = 0;
    for (int n = 0; n < tr->num_nodes; n++) {
        int d = (int)tr->node_depth[n];
        if (d <= 4)      { tr->node_band[n] = 0; tr->node_band_slot[n] = top_i++; }
        else if (d <= 6) { tr->node_band[n] = 1; tr->node_band_slot[n] = mid_i++; }
        else if (d <= 8) { tr->node_band[n] = 2; tr->node_band_slot[n] = fine_i++; }
        else             { tr->node_band[n] = 3; tr->node_band_slot[n] = leaf_i++; }
    }
    if (top_i != NUM_TOP || mid_i != NUM_MID || fine_i != NUM_FINE || (int)leaf_i != tr->num_leaf) {
        fprintf(stderr, "ERROR: tree band count mismatch (%u/%u/%u/%u)\n", top_i, mid_i, fine_i, leaf_i);
        return -1;
    }
    return 0;
}

static void free_dyn_tree(DynTree *tr) {
    free(tr->path_nodes); free(tr->path_bits);
    free(tr->child_l); free(tr->child_r);
    free(tr->node_depth); free(tr->node_band); free(tr->node_band_slot);
    memset(tr, 0, sizeof(*tr));
}

static uint16_t *load_u16_slice(const char *path, size_t offset_toks, size_t max_tokens, size_t *out_n) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    if (fsz <= 0) { fclose(f); return NULL; }
    size_t total = (size_t)(fsz / 2);
    if (offset_toks >= total) {
        fprintf(stderr, "ERROR: offset %zu >= total %zu in %s\n", offset_toks, total, path);
        fclose(f); return NULL;
    }
    size_t avail = total - offset_toks;
    size_t n = (max_tokens > 0 && max_tokens < avail) ? max_tokens : avail;
    fseek(f, (long)(offset_toks * sizeof(uint16_t)), SEEK_SET);
    uint16_t *buf = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!buf || fread(buf, sizeof(uint16_t), n, f) != n) {
        fprintf(stderr, "ERROR: read failed on %s\n", path);
        free(buf); fclose(f); return NULL;
    }
    fclose(f);
    *out_n = n;
    return buf;
}

/* ---------- Config & Model Structures ---------- */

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

    /* Shared always-on base trunk */
    int shared_trunk;
    int trunk_vmul_t, trunk_vmul_m, trunk_vmul_f;
    int trunk_vreg_m, trunk_vreg_f;
    int trunk_max_vv;

    /* Factored leaf pool (d9..D-1) */
    int leaf_buckets;
    int leaf_clauses;
    int leaf_vmul;
    int leaf_vreg;
    int leaf_k_nf0, leaf_k_nf1;
    int leaf_ta_cap0, leaf_ta_cap1;
    int leaf_w_shift_d;
    int leaf_bias_shift;

    /* Layer 2 Crisp Critic + W=512 POPCNT Retrieval */
    int use_l2;
    int popcnt_ret;
    int l2_clauses;
    int l2_vmul_t, l2_vmul_m, l2_vmul_f;
    int l2_vreg_m, l2_vreg_f;
    int l2_max_vv;
    int l2_k_nf0, l2_k_nf1, l2_k_nf2;
    int l2_ta_cap0, l2_ta_cap1, l2_ta_cap2;
    int l2_w_shift_d;

    /* Bitwise induction, Dynamic EntityBB & v12 Topic Routing / PromptBank */
    int induct;
    int ind_win;
    int ind_shift;
    int bb_native;
    int bb_shift;
    int bb_max_vv;
    int topic_route;
    int topic_bank2;
    int prompt_bank;
    int pkw_shift;
    int pkw_max_vv;
    int topic_clauses;
    int topic_vmul, topic_vreg, topic_max_vv;
    int turn0_vmul, turn0_vreg, turn0_max_vv;
    int topic_w_shift_d;
    int turn0_w_shift_d;
    int chat_v14;

    /* Chat special token IDs */
    int bos_id;
    int eos_id;
    int user_id;
    int thought_id;
    int asst_id;
    int end_id;
    int nl_id;

    /* Learning & vote scaling */
    int sig_mode;
    int vmul, vreg;
    int vmul_top, vreg_top;
    int vmul_fine, vreg_fine;
    int k_mem_crisp, k_fgt_crisp, k_t2_crisp;
    int k_mem_slow, k_fgt_slow, k_t2_slow;
    int k_nf0, k_nf1, k_nf2;
    int w_shift, top_w_shift_delta, ta_shift;
    int w_anneal, ta_anneal;
    int max_w_shift, max_ta_shift;
    int ta_cap0, ta_cap1, ta_cap2;
    int half_cap_scale;

    /* Multi-core sharded training */
    int threads;
    int shards;
    int batch_toks;

    int epochs;
    int start_epoch;
    size_t train_offset;
    size_t train_tokens;
    uint64_t seed;
    int eval_untrained;
    int bench_decode_k;
} Config;

static void chat_config_defaults(Config *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->dim = 4096;
    cfg->buckets = 128;
    cfg->dual_key = 1;
    cfg->top_i8 = 1;
    cfg->top_wmax = 31;
    cfg->ctx_mode = CTX_4GRAM_SLOW;
    cfg->b0 = 512; cfg->b1 = 1280; cfg->b2 = 256;
    cfg->tol = 0;
    cfg->slow_sh = 4;

    cfg->shared_trunk = 1;
    cfg->trunk_vmul_t = 4; cfg->trunk_vmul_m = 6; cfg->trunk_vmul_f = 6;
    cfg->trunk_vreg_m = 6; cfg->trunk_vreg_f = 4;
    cfg->trunk_max_vv = 20;

    cfg->leaf_buckets = 1;
    cfg->leaf_clauses = 512;
    cfg->leaf_vmul = 18;
    cfg->leaf_vreg = 2;
    cfg->leaf_k_nf0 = 6;
    cfg->leaf_k_nf1 = 8;
    cfg->leaf_ta_cap0 = 4;
    cfg->leaf_ta_cap1 = 6;
    cfg->leaf_w_shift_d = 0;
    cfg->leaf_bias_shift = 1;

    cfg->use_l2 = 1;
    cfg->popcnt_ret = 1;
    cfg->l2_clauses = 1024;
    cfg->l2_vmul_t = 4; cfg->l2_vmul_m = 8; cfg->l2_vmul_f = 8;
    cfg->l2_vreg_m = 8; cfg->l2_vreg_f = 4;
    cfg->l2_max_vv = 24;
    cfg->l2_k_nf0 = 6; cfg->l2_k_nf1 = 8; cfg->l2_k_nf2 = 8;
    cfg->l2_ta_cap0 = 4; cfg->l2_ta_cap1 = 6; cfg->l2_ta_cap2 = 4;
    cfg->l2_w_shift_d = 0;

    cfg->induct = 1;
    cfg->ind_win = 1024;
    cfg->ind_shift = 5;
    cfg->bb_native = 1;
    cfg->bb_shift = 2;
    cfg->bb_max_vv = 40;
    cfg->topic_route = 1;
    cfg->topic_bank2 = 1;
    cfg->prompt_bank = 1;
    cfg->pkw_shift = 7;
    cfg->pkw_max_vv = 16;
    cfg->topic_clauses = 0;
    cfg->topic_vmul = 6;  cfg->topic_vreg = 6; cfg->topic_max_vv = 18;
    cfg->turn0_vmul = 10; cfg->turn0_vreg = 4; cfg->turn0_max_vv = 28;
    cfg->topic_w_shift_d = 1;
    cfg->turn0_w_shift_d = 0;
    cfg->chat_v14 = 0;

    cfg->bos_id = 1;
    cfg->eos_id = 2;
    cfg->user_id = 3;
    cfg->thought_id = 4;
    cfg->asst_id = 5;
    cfg->end_id = 6;
    cfg->nl_id = 17; /* <0x0A> in byte-fallback BPE-8192 (auto-overridden if needed) */

    cfg->sig_mode = 1;
    cfg->vmul = 16; cfg->vreg = 4;
    cfg->vmul_top = 8; cfg->vreg_top = 4;
    cfg->vmul_fine = 18; cfg->vreg_fine = 2;
    cfg->k_mem_crisp = 1; cfg->k_fgt_crisp = 2; cfg->k_t2_crisp = 1;
    cfg->k_mem_slow  = 3; cfg->k_fgt_slow  = 1; cfg->k_t2_slow  = 2;
    cfg->k_nf0 = 7; cfg->k_nf1 = 9; cfg->k_nf2 = 9;
    cfg->w_shift = 0; cfg->top_w_shift_delta = -1; cfg->ta_shift = 0;
    cfg->w_anneal = 1; cfg->ta_anneal = 1;
    cfg->max_w_shift = 5; cfg->max_ta_shift = 7;
    cfg->ta_cap0 = 4; cfg->ta_cap1 = 8; cfg->ta_cap2 = 3;
    cfg->half_cap_scale = 1;

    cfg->threads = 4;
    cfg->shards = 4;
    cfg->batch_toks = 128;

    cfg->epochs = 1;
    cfg->start_epoch = 1;
    cfg->train_offset = 0;
    cfg->train_tokens = 0;
    cfg->seed = 42ULL;
}

typedef struct {
    uint8_t  n_act_a;
    uint8_t  n_act_b;
    uint8_t  n_act_c;
    uint8_t  pad0;
    uint16_t act_a[CLAUSE_L];
    uint16_t act_b[8];
    uint16_t act_c[6];
} ClauseAct;

typedef struct {
    int       num_buckets;
    int       C;
    int       C_fine;
    int       b0_end, b1_end;
    int       bank_kind[3];
    int       top_i8;
    int       is_leaf_pool;
    int       num_leaf;
    int       sentinel_idx;
    int       k_nf[3];
    int       ta_cap[3];
    int       k_mem_hi, k_fgt_hi, k_t2_hi;
    int       k_mem_lo, k_fgt_lo, k_t2_lo;

    uint16_t *clause_idx;
    uint8_t  *clause_bank;
    uint16_t *crisp_mask;

    int8_t   *ta_pos;
    int8_t   *ta_neg;
    uint16_t *inc_pos;
    uint16_t *inc_neg;
    uint16_t *pre4;
    ClauseAct *act;

    /* Standard L1/Trunk/L2 weight bands (d0..8) */
    int8_t   *w_top;      /* [B * NUM_TOP * C] */
    uint8_t  *w_mid;      /* [B * NUM_MID * (C/2)] */
    uint8_t  *w_coarse;   /* [B * NUM_COARSE * (C/2)] */
    uint8_t  *w_fine;     /* [B * NUM_FINE * (C_fine/2)] */

    /* Factored leaf pool weights (d9..D-1) */
    uint8_t  *w_leaf;     /* [B_leaf * num_leaf * (C/2)] */
    int8_t   *leaf_bias;  /* [num_leaf] */
} PoolTable;

#define TOPIC_ROW_BYTES 256  /* 512 int4 slots covering d0..8 (511 nodes) */
#define TURN0_ROW_BYTES 64   /* 128 int4 slots covering d0..6 (127 coarse nodes) */
#define MAX_KW_ACT      (PKW_SLOTS + 1)

typedef struct {
    int        vocab_size;
    int        tree_depth;
    int        num_leaf;
    int        D;
    int        B;
    int        dual_key;
    int        top_i8;
    int        top_wmax;
    int        shared_trunk;
    int        use_l2;
    int        popcnt_ret;
    int        use_slow;
    int        has_leaf;
    int        leaf_buckets;
    int        leaf_clauses;
    int        l2_clauses;
    int        induct;
    int        ind_win;
    uint32_t   ind_wmask;
    int        bb_native;
    int        topic_route;
    int        topic_bank2;
    int        prompt_bank;
    int        topic_clauses;
    int        chat_v14;
    const BPECodec *bc;   /* non-owning codec ref for case-insensitive word tracking */

    uint16_t  *tok_rank;
    uint16_t  *tok_bucket;
    uint16_t  *tok_leaf_bucket;

    uint8_t   *hv_bit0;   /* [V * ROW_STRIDE] cyclically padded */
    int8_t    *hv_sgn;    /* [V * D] */
    uint32_t  *hv_lo32;   /* [V] */

    PoolTable  table_a;
    PoolTable  table_b;
    PoolTable  trunk;
    PoolTable  leaf_pool;
    PoolTable  layer2;

    /* v12.2 Sparse Keyword Tsetlin Layers (2.00 MiB general topic + 0.50 MiB user->asst turn0) */
    uint8_t   *w_topic;   /* [V * TOPIC_ROW_BYTES] int4 [-7..+7] */
    uint8_t   *w_turn0;   /* [V * TURN0_ROW_BYTES] int4 [-7..+7] */

    int8_t     wh[IND_HEADS][MAX_DEPTH];
    int8_t     bb_wh[DBB_HEADS][DBB_CTX_BUCKETS][MAX_DEPTH];
    int8_t     pkw_wh[PKW_HEADS][PKW_CTX][MAX_DEPTH];
} HDModel;

/* Clean flat hook for v14b Bit-Packed POPCNT Associative Memory (0 pointers -> O(1) memcpy) */
#define USER_MAX_WORDS 32
#define ASSOC_TOPK     3
#define ASSOC_MAX_TOK  64
#define ASSOC_HEADS    4

typedef struct {
    uint8_t  active;
    uint8_t  n_hits;
    uint8_t  best_sim;    /* 0..255 POPCNT overlap score */
    uint8_t  is_learned;  /* 1 if top hit came from live /learn */
    uint8_t  boost_max;   /* integer vote ceiling (default 28, learned 48) */
    uint16_t hit_len[ASSOC_TOPK];
    uint16_t hit_sim[ASSOC_TOPK];
    uint16_t hit_toks[ASSOC_TOPK][ASSOC_MAX_TOK];
} AssocContext;

/*
 * Completely self-contained per-stream / per-thread runtime context.
 * Zero pointers inside -> O(1) cloning via plain memcpy for rollout tree search!
 */
typedef struct {
    uint16_t tok_lag0, tok_lag1, tok_lag2, tok_lag3;
    DynEntityBB sbb;

    /* Chat turn / role & v12/v14 causal content/topic registers (0 learned bytes) */
    uint8_t  chat_role;       /* 0=none, 1=user, 2=thought, 3=assistant */
    uint8_t  prev_turn_role;  /* role immediately preceding current turn (USER vs THOUGHT!) */
    uint16_t turn_toks;
    uint8_t  prev_is_nl;
    uint8_t  prev_is_qmark;
    uint16_t user_intent_tok; /* 1st salient word of latest <|user|> turn */
    uint16_t user_top_tok;    /* highest-IDF salient word of latest <|user|> turn */
    uint16_t user_top_rank;
    uint16_t user_top2_tok;   /* 2nd highest-IDF salient word of latest <|user|> turn */
    uint16_t user_top2_rank;
    uint16_t sal_lag0;        /* most recent salient word anywhere in doc */
    uint16_t sal_lag1;        /* 2nd most recent salient word anywhere in doc */

    /* v14a Case-Insensitive BPE-Split-Invariant User Word Reconstructor (0 learned bytes) */
    char     cur_word[32];
    uint8_t  cur_word_len;
    uint8_t  user_nwords;
    uint8_t  user_w0_is_greet;
    uint16_t user_words[USER_MAX_WORDS];
    uint16_t user_intent_canon;
    uint16_t user_top_canon;
    uint16_t user_top_canon_rank;
    uint16_t user_top2_canon;
    uint16_t user_top2_canon_rank;

    /* v14b POPCNT Associative Memory Hook (inactive when assoc.active == 0) */
    AssocContext assoc;

    /* v12 Prompt-Keyword Bank (top-8 highest-IDF unique salient words from user turn / doc) */
    uint16_t pkw_tok[PKW_SLOTS];
    uint16_t pkw_rank[PKW_SLOTS];
    uint16_t pkw_next[PKW_SLOTS];
    uint8_t  pkw_used[PKW_SLOTS];
    uint8_t  pkw_n;

    /* Slow leaky bundle (used only when topic_bank2 == 0) */
    int16_t  acc_slow[MAX_DIM] __attribute__((aligned(32)));
    uint8_t  x_slow[ROW_STRIDE] __attribute__((aligned(32)));
    int      rot_slow;

    /* Layer 2 Zero-Noise Crisp Interface + sliding OR-Blooms */
    uint8_t  x_crisp[CRISP_ROW_STRIDE] __attribute__((aligned(32)));
    int      bloom_s_pos;
    int      bloom_l_pos;
    int      bloom_s_ones;
    int      bloom_l_ones;
    uint64_t bloom_s_bits[4];
    uint16_t bloom_s_cnt[CRISP_BLOOM_S_LEN];
    uint16_t bloom_l_cnt[CRISP_BLOOM_L_LEN];
    uint8_t  bloom_s_len[BLOOM_WIN_S];
    uint8_t  bloom_l_len[BLOOM_WIN_L];
    uint16_t bloom_s_ids[BLOOM_WIN_S][BLOOM_MAX_FIRES];
    uint16_t bloom_l_ids[BLOOM_WIN_L][BLOOM_MAX_FIRES];

    /* Story/doc-scoped W=512 POPCNT Conceptual Retrieval ring */
    uint32_t ret_total;
    int      ret_pos;
    uint64_t ret_pred_sig[RET_MAX_WIN]     __attribute__((aligned(32)));
    uint64_t ret_cls_sig[RET_MAX_WIN]      __attribute__((aligned(32)));
    uint64_t ret_ep_bloom[RET_MAX_WIN][4]  __attribute__((aligned(32)));
    uint16_t ret_tok[RET_MAX_WIN];
    uint16_t ret_ep_pop[RET_MAX_WIN];
    uint8_t  ret_cls_pop[RET_MAX_WIN];
    /* Cached current step signatures pushed into POPCNT ring on ctx_advance */
    uint64_t cur_pred_sig;
    uint64_t cur_cls_sig;
    uint8_t  cur_cls_pop;

    /* O(1) doc-scoped 4-head induction sidecar */
    uint32_t story_gen;
    uint32_t story_len;
    uint16_t ind_hist[IND_MAX_WIN];
    uint32_t h1_pos[MAX_VOCAB];
    uint32_t h1_gen[MAX_VOCAB];
    uint32_t h2_pos[IND_HT_SIZE];
    uint32_t h2_gen[IND_HT_SIZE];
    uint32_t h3_pos[IND_HT_SIZE];
    uint32_t h3_gen[IND_HT_SIZE];
    uint32_t h4_pos[IND_HT_SIZE];
    uint32_t h4_gen[IND_HT_SIZE];

    uint64_t rng;
} ThreadCtx;

/* ---------- Active-Literal Cache & Pool Initialization ---------- */

static inline int chat_scale_half_cap(int cap, int scale) {
    if (cap <= 0) return 0;
    if (!scale) return cap;
    int h = (cap + 1) >> 1;
    return (h < 1) ? 1 : h;
}

static inline void rebuild_act_lit(PoolTable *pt, size_t gid) {
    uint32_t ip = (uint32_t)pt->inc_pos[gid];
    uint32_t in = (uint32_t)pt->inc_neg[gid];
    uint32_t active = ip | in;
    int kind = pt->bank_kind[pt->clause_bank[gid]];
    const uint16_t *cidx = pt->clause_idx + gid * CLAUSE_L;
    uint16_t *p4 = pt->pre4 + gid * 4ULL;
    ClauseAct *ca = &pt->act[gid];
    uint16_t pad = (uint16_t)(pt->sentinel_idx << 1);

    if (kind == BK_SINGLE_A) {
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
            int l = __builtin_ctz(m_a); m_a &= m_a - 1U;
            ca->act_a[ka++] = (uint16_t)((cidx[l] << 1) | ((ip >> l) & 1U));
        }
        while (m_b) {
            int h = __builtin_ctz(m_b); m_b &= m_b - 1U;
            int l = h + 6;
            ca->act_b[kb++] = (uint16_t)((cidx[l] << 1) | ((ip >> l) & 1U));
        }
        while (m_c) {
            int h = __builtin_ctz(m_c); m_c &= m_c - 1U;
            int l = h + 11;
            ca->act_c[kc++] = (uint16_t)((cidx[l] << 1) | ((ip >> l) & 1U));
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
            int l = __builtin_ctz(act_lo); act_lo &= act_lo - 1U;
            ca->act_a[ka++] = (uint16_t)((cidx[l] << 1) | ((ip >> l) & 1U));
        }
        while (act_hi) {
            int h = __builtin_ctz(act_hi); act_hi &= act_hi - 1U;
            int l = h + 8;
            ca->act_b[kb++] = (uint16_t)((cidx[l] << 1) | ((ip >> l) & 1U));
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

static void sample_distinct_bits(uint16_t *dst, int n, uint32_t dmask, uint64_t *st) {
    for (int i = 0; i < n; i++) {
        for (;;) {
            uint16_t v = (uint16_t)(splitmix64_next(st) & (uint64_t)dmask);
            int dup = 0;
            for (int j = 0; j < i; j++) if (dst[j] == v) { dup = 1; break; }
            if (!dup) { dst[i] = v; break; }
        }
    }
}

static void sample_distinct_range(uint16_t *dst, int n, uint32_t offset, uint32_t mask, uint64_t *st) {
    for (int i = 0; i < n; i++) {
        for (;;) {
            uint16_t v = (uint16_t)(offset + (uint32_t)(splitmix64_next(st) & (uint64_t)mask));
            int dup = 0;
            for (int j = 0; j < i; j++) if (dst[j] == v) { dup = 1; break; }
            if (!dup) { dst[i] = v; break; }
        }
    }
}

static void pool_init(
    PoolTable *pt,
    int num_buckets, int C, int C_fine,
    int b0, int b1, int b2,
    const int bank_kind[3],
    int top_i8, int is_leaf_pool, int num_leaf, int sentinel_idx,
    const int k_nf[3], const int ta_cap[3],
    int k_mem_hi, int k_fgt_hi, int k_t2_hi,
    int k_mem_lo, int k_fgt_lo, int k_t2_lo,
    uint32_t dmask, uint64_t *cov_st
) {
    (void)b2;
    memset(pt, 0, sizeof(*pt));
    pt->num_buckets = num_buckets;
    pt->C = C;
    pt->C_fine = C_fine;
    pt->b0_end = b0;
    pt->b1_end = b0 + b1;
    pt->top_i8 = top_i8;
    pt->is_leaf_pool = is_leaf_pool;
    pt->num_leaf = num_leaf;
    pt->sentinel_idx = sentinel_idx;
    for (int k = 0; k < 3; k++) {
        pt->bank_kind[k] = bank_kind[k];
        pt->k_nf[k] = k_nf[k];
        pt->ta_cap[k] = ta_cap[k];
    }
    pt->k_mem_hi = k_mem_hi; pt->k_fgt_hi = k_fgt_hi; pt->k_t2_hi = k_t2_hi;
    pt->k_mem_lo = k_mem_lo; pt->k_fgt_lo = k_fgt_lo; pt->k_t2_lo = k_t2_lo;

    size_t tot_c = (size_t)num_buckets * (size_t)C;
    pt->clause_idx  = (uint16_t *)chat_alloc_aligned_zero(32, tot_c * CLAUSE_L * sizeof(uint16_t));
    pt->clause_bank = (uint8_t  *)chat_alloc_aligned_zero(32, tot_c);
    pt->crisp_mask  = (uint16_t *)chat_alloc_aligned_zero(32, tot_c * sizeof(uint16_t));
    pt->ta_pos      = (int8_t   *)chat_alloc_aligned_zero(32, tot_c * CLAUSE_L);
    pt->ta_neg      = (int8_t   *)chat_alloc_aligned_zero(32, tot_c * CLAUSE_L);
    pt->inc_pos     = (uint16_t *)chat_alloc_aligned_zero(32, tot_c * sizeof(uint16_t));
    pt->inc_neg     = (uint16_t *)chat_alloc_aligned_zero(32, tot_c * sizeof(uint16_t));
    pt->pre4        = (uint16_t *)chat_alloc_aligned_zero(32, tot_c * 4ULL * sizeof(uint16_t));
    pt->act         = (ClauseAct *)chat_alloc_aligned_zero(32, tot_c * sizeof(ClauseAct));

    memset(pt->ta_pos, (int8_t)-1, tot_c * CLAUSE_L);
    memset(pt->ta_neg, (int8_t)-1, tot_c * CLAUSE_L);

    if (is_leaf_pool) {
        size_t wlb = (size_t)num_buckets * (size_t)num_leaf * (size_t)(C >> 1);
        pt->w_leaf = (uint8_t *)chat_alloc_aligned_zero(64, wlb);
        memset(pt->w_leaf, 0x88, wlb);
        pt->leaf_bias = (int8_t *)chat_alloc_aligned_zero(64, (size_t)num_leaf);
    } else {
        if (top_i8) {
            pt->w_top = (int8_t *)chat_alloc_aligned_zero(64, (size_t)num_buckets * NUM_TOP * (size_t)C);
            size_t mb = (size_t)num_buckets * NUM_MID * (size_t)(C >> 1);
            pt->w_mid = (uint8_t *)chat_alloc_aligned_zero(64, mb);
            memset(pt->w_mid, 0x88, mb);
        } else {
            size_t cb = (size_t)num_buckets * NUM_COARSE * (size_t)(C >> 1);
            pt->w_coarse = (uint8_t *)chat_alloc_aligned_zero(64, cb);
            memset(pt->w_coarse, 0x88, cb);
        }
        size_t fb = (size_t)num_buckets * NUM_FINE * (size_t)(C_fine >> 1);
        pt->w_fine = (uint8_t *)chat_alloc_aligned_zero(64, fb);
        memset(pt->w_fine, 0x88, fb);
    }

    for (int b = 0; b < num_buckets; b++) {
        for (int c = 0; c < C; c++) {
            size_t gid = (size_t)b * (size_t)C + (size_t)c;
            uint8_t bk = (c < pt->b0_end) ? 0U : ((c < pt->b1_end) ? 1U : 2U);
            pt->clause_bank[gid] = bk;
            int kind = bank_kind[bk];
            uint16_t *ci = pt->clause_idx + gid * CLAUSE_L;
            if (kind == BK_SINGLE_A) {
                sample_distinct_bits(ci, CLAUSE_L, dmask, cov_st);
                pt->crisp_mask[gid] = 0xFFFFU;
            } else if (kind == BK_TRIPLE_ABC) {
                sample_distinct_bits(ci + 0,  6, dmask, cov_st);
                sample_distinct_bits(ci + 6,  5, dmask, cov_st);
                sample_distinct_bits(ci + 11, 5, dmask, cov_st);
                pt->crisp_mask[gid] = 0xFFFFU;
            } else if (kind == BK_PAIR_ASLOW) {
                sample_distinct_bits(ci + 0, 8, dmask, cov_st);
                sample_distinct_bits(ci + 8, 8, dmask, cov_st);
                pt->crisp_mask[gid] = 0x00FFU;
            } else {
                sample_distinct_bits(ci + 0, 8, dmask, cov_st);
                sample_distinct_bits(ci + 8, 8, dmask, cov_st);
                pt->crisp_mask[gid] = 0xFFFFU;
            }
            rebuild_act_lit(pt, gid);
        }
    }
}

static void pool_free(PoolTable *pt) {
    chat_free_aligned(pt->clause_idx); chat_free_aligned(pt->clause_bank); chat_free_aligned(pt->crisp_mask);
    chat_free_aligned(pt->ta_pos); chat_free_aligned(pt->ta_neg);
    chat_free_aligned(pt->inc_pos); chat_free_aligned(pt->inc_neg);
    chat_free_aligned(pt->pre4); chat_free_aligned(pt->act);
    chat_free_aligned(pt->w_top); chat_free_aligned(pt->w_mid); chat_free_aligned(pt->w_coarse); chat_free_aligned(pt->w_fine);
    chat_free_aligned(pt->w_leaf); chat_free_aligned(pt->leaf_bias);
    memset(pt, 0, sizeof(*pt));
}

static size_t pool_learned_bytes(const PoolTable *pt) {
    size_t ta = (size_t)pt->num_buckets * (size_t)pt->C * CLAUSE_L * 2ULL;
    if (pt->is_leaf_pool) {
        return ta + (size_t)pt->num_buckets * (size_t)pt->num_leaf * (size_t)(pt->C >> 1) + (size_t)pt->num_leaf;
    }
    size_t wc = pt->top_i8
        ? ((size_t)pt->num_buckets * NUM_TOP * (size_t)pt->C + (size_t)pt->num_buckets * NUM_MID * (size_t)(pt->C >> 1))
        : ((size_t)pt->num_buckets * NUM_COARSE * (size_t)(pt->C >> 1));
    size_t wf = (size_t)pt->num_buckets * NUM_FINE * (size_t)(pt->C_fine >> 1);
    return ta + wc + wf;
}

static size_t model_l1_bytes(const HDModel *m) {
    return pool_learned_bytes(&m->table_a) + (m->dual_key ? pool_learned_bytes(&m->table_b) : 0ULL);
}
static size_t model_trunk_bytes(const HDModel *m) {
    return m->shared_trunk ? pool_learned_bytes(&m->trunk) : 0ULL;
}
static size_t model_leaf_bytes(const HDModel *m) {
    return m->has_leaf ? pool_learned_bytes(&m->leaf_pool) : 0ULL;
}
static size_t model_l2_bytes(const HDModel *m) {
    return m->use_l2 ? pool_learned_bytes(&m->layer2) : 0ULL;
}
static size_t model_induct_bytes(const HDModel *m) {
    return m->induct ? (size_t)(IND_HEADS * m->tree_depth) : 0ULL;
}
static size_t model_bb_bytes(const HDModel *m) {
    return m->bb_native ? (size_t)(DBB_HEADS * DBB_CTX_BUCKETS * m->tree_depth) : 0ULL;
}
static size_t model_pkw_bytes(const HDModel *m) {
    return m->prompt_bank ? (size_t)(PKW_HEADS * PKW_CTX * m->tree_depth) : 0ULL;
}
static size_t model_topic_bytes(const HDModel *m) {
    return m->topic_clauses ? ((size_t)m->vocab_size * (TOPIC_ROW_BYTES + TURN0_ROW_BYTES)) : 0ULL;
}
static size_t model_total_bytes(const HDModel *m) {
    return model_l1_bytes(m) + model_trunk_bytes(m) + model_leaf_bytes(m)
         + model_l2_bytes(m) + model_induct_bytes(m) + model_bb_bytes(m)
         + model_pkw_bytes(m) + model_topic_bytes(m);
}

static void model_init(HDModel *m, const Config *cfg, const DynTree *tr, const uint16_t *tok_rank) {
    memset(m, 0, sizeof(*m));
    int V = tr->vocab_size;
    int D = cfg->dim;
    int B = cfg->buckets;

    m->vocab_size    = V;
    m->tree_depth    = tr->depth;
    m->num_leaf      = tr->num_leaf;
    m->D             = D;
    m->B             = B;
    m->dual_key      = cfg->dual_key;
    m->top_i8        = cfg->top_i8;
    m->top_wmax      = cfg->top_wmax;
    m->shared_trunk  = cfg->shared_trunk;
    m->use_l2        = cfg->use_l2;
    m->popcnt_ret    = (cfg->use_l2 && cfg->popcnt_ret) ? 1 : 0;
    m->has_leaf      = (tr->num_leaf > 0) ? 1 : 0;
    m->leaf_buckets  = cfg->leaf_buckets;
    m->leaf_clauses  = cfg->leaf_clauses;
    m->l2_clauses    = cfg->l2_clauses;
    m->induct        = cfg->induct;
    m->ind_win       = cfg->ind_win;
    m->ind_wmask     = (uint32_t)(cfg->ind_win - 1);
    m->bb_native     = cfg->bb_native;
    m->topic_route   = cfg->topic_route;
    m->topic_bank2   = cfg->topic_bank2;
    m->prompt_bank   = cfg->prompt_bank;
    m->topic_clauses = cfg->topic_clauses;
    m->chat_v14      = cfg->chat_v14;

    int l1_bkind[3];
    if (cfg->ctx_mode == CTX_2LAG) {
        l1_bkind[0] = BK_SINGLE_A; l1_bkind[1] = BK_PAIR_AB; l1_bkind[2] = BK_PAIR_AB;
        m->use_slow = 0;
    } else if (cfg->ctx_mode == CTX_4GRAM_SLOW) {
        l1_bkind[0] = BK_PAIR_AB;
        l1_bkind[1] = BK_TRIPLE_ABC;
        if (cfg->topic_bank2) {
            l1_bkind[2] = BK_PAIR_ATOPIC;
            m->use_slow = 0;
        } else {
            l1_bkind[2] = BK_PAIR_ASLOW;
            m->use_slow = (cfg->b2 > 0) ? 1 : 0;
        }
    } else {
        l1_bkind[0] = BK_PAIR_AB; l1_bkind[1] = BK_TRIPLE_ABC; l1_bkind[2] = BK_PAIR_AD;
        m->use_slow = 0;
    }

    m->tok_rank        = (uint16_t *)chat_alloc_aligned_zero(32, (size_t)V * sizeof(uint16_t));
    m->tok_bucket      = (uint16_t *)chat_alloc_aligned_zero(32, (size_t)V * sizeof(uint16_t));
    m->tok_leaf_bucket = (uint16_t *)chat_alloc_aligned_zero(32, (size_t)V * sizeof(uint16_t));
    for (int v = 0; v < V; v++) {
        m->tok_rank[v]        = tok_rank[v];
        m->tok_bucket[v]      = (uint16_t)(tok_rank[v] % (uint32_t)B);
        m->tok_leaf_bucket[v] = (uint16_t)(tok_rank[v] % (uint32_t)cfg->leaf_buckets);
    }

    m->hv_bit0 = (uint8_t  *)chat_alloc_aligned_zero(64, (size_t)V * ROW_STRIDE);
    m->hv_sgn  = (int8_t   *)chat_alloc_aligned_zero(64, (size_t)V * (size_t)D);
    m->hv_lo32 = (uint32_t *)chat_alloc_aligned_zero(64, (size_t)V * sizeof(uint32_t));
    uint64_t hv_st = cfg->seed ^ 0xA5A5A5A55A5A5A5AULL;
    int words = D >> 6;
    for (int v = 0; v < V; v++) {
        uint8_t *r0 = m->hv_bit0 + (size_t)v * ROW_STRIDE;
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
        for (int pad = 0; pad < 8; pad++) r0[D + pad] = r0[pad];
        for (int s = 0; s < 8; s++) r0[SENTINEL_IDX + s] = 0U;
    }

    uint64_t cov_st = cfg->seed ^ 0x3C6EF372FE94F82BULL;
    uint32_t dmask = (uint32_t)(D - 1);
    int knf_r[3]    = {cfg->k_nf0, cfg->k_nf1, cfg->k_nf2};
    int cap_full[3] = {cfg->ta_cap0, cfg->ta_cap1, cfg->ta_cap2};
    int cap_half[3] = {
        chat_scale_half_cap(cfg->ta_cap0, cfg->half_cap_scale),
        chat_scale_half_cap(cfg->ta_cap1, cfg->half_cap_scale),
        chat_scale_half_cap(cfg->ta_cap2, cfg->half_cap_scale)
    };

    if (!cfg->dual_key) {
        pool_init(&m->table_a, B, C_FULL, C_FINE_FULL,
                  cfg->b0, cfg->b1, cfg->b2, l1_bkind,
                  cfg->top_i8, 0, 0, SENTINEL_IDX, knf_r, cap_full,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  cfg->k_mem_slow,  cfg->k_fgt_slow,  cfg->k_t2_slow,
                  dmask, &cov_st);
    } else {
        int hb0 = cfg->b0 / 2;
        int hb1 = cfg->b1 / 2;
        int hb2 = C_HALF - hb0 - hb1;
        pool_init(&m->table_a, B, C_HALF, C_FINE_HALF,
                  hb0, hb1, hb2, l1_bkind,
                  cfg->top_i8, 0, 0, SENTINEL_IDX, knf_r, cap_half,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  cfg->k_mem_slow,  cfg->k_fgt_slow,  cfg->k_t2_slow,
                  dmask, &cov_st);
        pool_init(&m->table_b, B, C_HALF, C_FINE_HALF,
                  hb0, hb1, hb2, l1_bkind,
                  cfg->top_i8, 0, 0, SENTINEL_IDX, knf_r, cap_half,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  cfg->k_mem_slow,  cfg->k_fgt_slow,  cfg->k_t2_slow,
                  dmask, &cov_st);
    }

    if (m->shared_trunk) {
        int tb0 = cfg->b0 / 2;
        int tb1 = cfg->b1 / 2;
        int tb2 = C_HALF - tb0 - tb1;
        uint64_t tr_cov = cfg->seed ^ 0x9E3779B97F4A7C15ULL ^ 0xD1B54A32D192ED03ULL;
        pool_init(&m->trunk, 1, C_HALF, C_FINE_HALF,
                  tb0, tb1, tb2, l1_bkind,
                  cfg->top_i8, 0, 0, SENTINEL_IDX, knf_r, cap_half,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  cfg->k_mem_slow,  cfg->k_fgt_slow,  cfg->k_t2_slow,
                  dmask, &tr_cov);
    }

    if (m->has_leaf) {
        int lc = cfg->leaf_clauses;
        int lb0 = lc / 2;
        int lb1 = lc - lb0;
        int lf_bkind[3] = {BK_PAIR_AB, BK_TRIPLE_ABC, BK_PAIR_AB};
        int lf_knf[3]   = {cfg->leaf_k_nf0, cfg->leaf_k_nf1, cfg->leaf_k_nf1};
        int lf_cap[3]   = {cfg->leaf_ta_cap0, cfg->leaf_ta_cap1, cfg->leaf_ta_cap1};
        uint64_t lf_cov = cfg->seed ^ 0x7F4A7C159E3779B9ULL;
        pool_init(&m->leaf_pool, cfg->leaf_buckets, lc, lc,
                  lb0, lb1, 0, lf_bkind,
                  0, 1, tr->num_leaf, SENTINEL_IDX, lf_knf, lf_cap,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  dmask, &lf_cov);
    }

    if (m->use_l2) {
        int C2 = cfg->l2_clauses;
        int C2_fine = C2 / 4;
        int lb0 = C2 / 4;
        int lb1 = C2 / 2;
        int lb2 = C2 - lb0 - lb1;
        int l2_bkind[3] = {BK_SINGLE_A, BK_SINGLE_A, BK_SINGLE_A};
        int l2_knf[3]   = {cfg->l2_k_nf0, cfg->l2_k_nf1, cfg->l2_k_nf2};
        int l2_cap[3]   = {cfg->l2_ta_cap0, cfg->l2_ta_cap1, cfg->l2_ta_cap2};
        uint64_t l2_cov = cfg->seed ^ 0xBB67AE8584CAA73BULL;
        pool_init(&m->layer2, 1, C2, C2_fine,
                  lb0, lb1, lb2, l2_bkind,
                  cfg->top_i8, 0, 0, CRISP_SENTINEL, l2_knf, l2_cap,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  cfg->k_mem_crisp, cfg->k_fgt_crisp, cfg->k_t2_crisp,
                  255U, &l2_cov);

        /* Structured zero-noise coverage over x_crisp[CRISP_DIM] */
        uint64_t cc = cfg->seed ^ 0x510E527FADE682D1ULL;
        for (int c = 0; c < C2; c++) {
            uint16_t *ci = m->layer2.clause_idx + (size_t)c * CLAUSE_L;
            if (c < lb0) {
                int tm = c & 3;
                if (tm == 0) {
                    sample_distinct_range(ci,      5, CRISP_THERM_OFF,    CRISP_THERM_LEN - 1U,    &cc);
                    sample_distinct_range(ci + 5,  5, CRISP_PRED_OFF,     CRISP_PRED_LEN - 1U,     &cc);
                    sample_distinct_range(ci + 10, 6, CRISP_BLOOM_S_OFF,  CRISP_BLOOM_S_LEN - 1U,  &cc);
                } else if (tm == 1 && m->popcnt_ret) {
                    sample_distinct_range(ci,      4, CRISP_THERM_OFF,    CRISP_THERM_LEN - 1U,    &cc);
                    sample_distinct_range(ci + 4,  4, CRISP_PRED_OFF,     CRISP_PRED_LEN - 1U,     &cc);
                    sample_distinct_range(ci + 8,  5, CRISP_RET_TOK_OFF,  CRISP_RET_TOK_LEN - 1U,  &cc);
                    sample_distinct_range(ci + 13, 3, CRISP_RET_META_OFF, CRISP_RET_META_LEN - 1U, &cc);
                } else if (tm == 3 && m->topic_route) {
                    sample_distinct_range(ci,      4, CRISP_BB_META_OFF,  CRISP_BB_META_LEN - 1U,  &cc);
                    sample_distinct_range(ci + 4,  4, CRISP_THERM_OFF,    CRISP_THERM_LEN - 1U,    &cc);
                    sample_distinct_range(ci + 8,  4, CRISP_PRED_OFF,     CRISP_PRED_LEN - 1U,     &cc);
                    sample_distinct_range(ci + 12, 4, CRISP_TOPIC_OFF,    CRISP_TOPIC_LEN - 1U,    &cc);
                } else {
                    sample_distinct_range(ci,      4, CRISP_BB_META_OFF,  CRISP_BB_META_LEN - 1U,  &cc);
                    sample_distinct_range(ci + 4,  4, CRISP_PRED_OFF,     CRISP_PRED_LEN - 1U,     &cc);
                    sample_distinct_range(ci + 8,  4, CRISP_BB_PRIM_OFF,  CRISP_BB_PRIM_LEN - 1U,  &cc);
                    uint32_t boff = ((c & 1) == 0) ? CRISP_BB_REC_OFF : CRISP_BB_ROLE_OFF;
                    sample_distinct_range(ci + 12, 4, boff,               CRISP_BB_REC_LEN - 1U,   &cc);
                }
            } else if (c < lb0 + lb1) {
                int qm = c & 3;
                if (qm == 0) {
                    sample_distinct_range(ci,      4, CRISP_THERM_OFF,    CRISP_THERM_LEN - 1U,    &cc);
                    sample_distinct_range(ci + 4,  6, CRISP_BLOOM_S_OFF,  CRISP_BLOOM_S_LEN - 1U,  &cc);
                    sample_distinct_range(ci + 10, 6, CRISP_PRED_OFF,     CRISP_PRED_LEN - 1U,     &cc);
                } else if (qm == 1) {
                    sample_distinct_range(ci,      4, CRISP_THERM_OFF,    CRISP_THERM_LEN - 1U,    &cc);
                    sample_distinct_range(ci + 4,  6, CRISP_BLOOM_S_OFF,  CRISP_BLOOM_S_LEN - 1U,  &cc);
                    sample_distinct_range(ci + 10, 6, CRISP_LAG0_OFF,     CRISP_LAG0_LEN - 1U,     &cc);
                } else if (qm == 2 && m->popcnt_ret) {
                    sample_distinct_range(ci,      4, CRISP_THERM_OFF,    CRISP_THERM_LEN - 1U,    &cc);
                    sample_distinct_range(ci + 4,  4, CRISP_RET_META_OFF, CRISP_RET_META_LEN - 1U, &cc);
                    sample_distinct_range(ci + 8,  8, CRISP_RET_TOK_OFF,  CRISP_RET_TOK_LEN - 1U,  &cc);
                } else if (m->topic_route && (((c >> 2) & 1) == 1)) {
                    sample_distinct_range(ci,      5, CRISP_BB_META_OFF,  CRISP_BB_META_LEN - 1U,  &cc);
                    sample_distinct_range(ci + 5,  4, CRISP_PRED_OFF,     CRISP_PRED_LEN - 1U,     &cc);
                    sample_distinct_range(ci + 9,  7, CRISP_TOPIC_OFF,    CRISP_TOPIC_LEN - 1U,    &cc);
                } else {
                    sample_distinct_range(ci,      5, CRISP_BB_META_OFF,  CRISP_BB_META_LEN - 1U,  &cc);
                    sample_distinct_range(ci + 5,  4, CRISP_PRED_OFF,     CRISP_PRED_LEN - 1U,     &cc);
                    sample_distinct_range(ci + 9,  4, CRISP_BB_PRIM_OFF,  CRISP_BB_PRIM_LEN - 1U,  &cc);
                    uint32_t boff = (((c >> 2) & 1) == 0) ? CRISP_BB_REC_OFF : CRISP_BB_ROLE_OFF;
                    sample_distinct_range(ci + 13, 3, boff,               CRISP_BB_REC_LEN - 1U,   &cc);
                }
            } else {
                if ((c & 1) == 0 && m->popcnt_ret) {
                    sample_distinct_range(ci,      4, CRISP_THERM_OFF,    CRISP_THERM_LEN - 1U,    &cc);
                    sample_distinct_range(ci + 4,  6, CRISP_BLOOM_L_OFF,  CRISP_BLOOM_L_LEN - 1U,  &cc);
                    sample_distinct_range(ci + 10, 6, CRISP_RET_EP_OFF,   CRISP_RET_EP_LEN - 1U,   &cc);
                } else if (m->topic_route && ((c & 2) != 0)) {
                    sample_distinct_range(ci,      4, CRISP_BB_META_OFF,  CRISP_BB_META_LEN - 1U,  &cc);
                    sample_distinct_range(ci + 4,  6, CRISP_BLOOM_L_OFF,  CRISP_BLOOM_L_LEN - 1U,  &cc);
                    sample_distinct_range(ci + 10, 6, CRISP_TOPIC_OFF,    CRISP_TOPIC_LEN - 1U,    &cc);
                } else {
                    sample_distinct_range(ci,      4, CRISP_BB_META_OFF,  CRISP_BB_META_LEN - 1U,  &cc);
                    sample_distinct_range(ci + 4,  6, CRISP_BLOOM_L_OFF,  CRISP_BLOOM_L_LEN - 1U,  &cc);
                    sample_distinct_range(ci + 10, 6, CRISP_BB_PRIM_OFF,  CRISP_BB_PRIM_LEN - 1U,  &cc);
                }
            }
            rebuild_act_lit(&m->layer2, (size_t)c);
        }
    }

    if (m->topic_clauses) {
        size_t tb = (size_t)V * TOPIC_ROW_BYTES;
        size_t t0b = (size_t)V * TURN0_ROW_BYTES;
        m->w_topic = (uint8_t *)chat_alloc_aligned_zero(64, tb);
        m->w_turn0 = (uint8_t *)chat_alloc_aligned_zero(64, t0b);
        memset(m->w_topic, 0x88, tb);
        memset(m->w_turn0, 0x88, t0b);
    }
}

static void model_free(HDModel *m) {
    chat_free_aligned(m->tok_rank); chat_free_aligned(m->tok_bucket); chat_free_aligned(m->tok_leaf_bucket);
    chat_free_aligned(m->hv_bit0); chat_free_aligned(m->hv_sgn); chat_free_aligned(m->hv_lo32);
    pool_free(&m->table_a);
    if (m->dual_key)     pool_free(&m->table_b);
    if (m->shared_trunk) pool_free(&m->trunk);
    if (m->has_leaf)     pool_free(&m->leaf_pool);
    if (m->use_l2)       pool_free(&m->layer2);
    chat_free_aligned(m->w_topic); chat_free_aligned(m->w_turn0);
    memset(m, 0, sizeof(*m));
}

/* ---------- Weight Hashing & Portable Checkpointing ---------- */

static uint64_t hash_bytes_fnv1a(uint64_t h, const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t hash_pool_fnv1a(uint64_t h, const PoolTable *pt) {
    size_t tot_c = (size_t)pt->num_buckets * (size_t)pt->C;
    h = hash_bytes_fnv1a(h, (const uint8_t *)pt->ta_pos, tot_c * CLAUSE_L);
    h = hash_bytes_fnv1a(h, (const uint8_t *)pt->ta_neg, tot_c * CLAUSE_L);
    if (pt->is_leaf_pool) {
        h = hash_bytes_fnv1a(h, pt->w_leaf, (size_t)pt->num_buckets * (size_t)pt->num_leaf * (size_t)(pt->C >> 1));
        h = hash_bytes_fnv1a(h, (const uint8_t *)pt->leaf_bias, (size_t)pt->num_leaf);
    } else {
        if (pt->top_i8) {
            h = hash_bytes_fnv1a(h, (const uint8_t *)pt->w_top, (size_t)pt->num_buckets * NUM_TOP * (size_t)pt->C);
            h = hash_bytes_fnv1a(h, pt->w_mid, (size_t)pt->num_buckets * NUM_MID * (size_t)(pt->C >> 1));
        } else {
            h = hash_bytes_fnv1a(h, pt->w_coarse, (size_t)pt->num_buckets * NUM_COARSE * (size_t)(pt->C >> 1));
        }
        h = hash_bytes_fnv1a(h, pt->w_fine, (size_t)pt->num_buckets * NUM_FINE * (size_t)(pt->C_fine >> 1));
    }
    return h;
}

static uint64_t compute_weight_hash(const HDModel *m) {
    uint64_t h = 14695981039346656037ULL;
    h = hash_pool_fnv1a(h, &m->table_a);
    if (m->dual_key)      h = hash_pool_fnv1a(h, &m->table_b);
    if (m->shared_trunk)  h = hash_pool_fnv1a(h, &m->trunk);
    if (m->has_leaf)      h = hash_pool_fnv1a(h, &m->leaf_pool);
    if (m->use_l2)        h = hash_pool_fnv1a(h, &m->layer2);
    if (m->topic_clauses) {
        h = hash_bytes_fnv1a(h, m->w_topic, (size_t)m->vocab_size * TOPIC_ROW_BYTES);
        h = hash_bytes_fnv1a(h, m->w_turn0, (size_t)m->vocab_size * TURN0_ROW_BYTES);
    }
    if (m->induct)        h = hash_bytes_fnv1a(h, (const uint8_t *)m->wh, sizeof(m->wh));
    if (m->bb_native)     h = hash_bytes_fnv1a(h, (const uint8_t *)m->bb_wh, sizeof(m->bb_wh));
    if (m->prompt_bank)   h = hash_bytes_fnv1a(h, (const uint8_t *)m->pkw_wh, sizeof(m->pkw_wh));
    return h;
}

static int write_pool_ckpt(FILE *f, const PoolTable *pt) {
    size_t tot_c = (size_t)pt->num_buckets * (size_t)pt->C;
    if (fwrite(pt->ta_pos, 1, tot_c * CLAUSE_L, f) != tot_c * CLAUSE_L) return -1;
    if (fwrite(pt->ta_neg, 1, tot_c * CLAUSE_L, f) != tot_c * CLAUSE_L) return -1;
    if (pt->is_leaf_pool) {
        size_t wlb = (size_t)pt->num_buckets * (size_t)pt->num_leaf * (size_t)(pt->C >> 1);
        if (fwrite(pt->w_leaf, 1, wlb, f) != wlb) return -1;
        if (fwrite(pt->leaf_bias, 1, (size_t)pt->num_leaf, f) != (size_t)pt->num_leaf) return -1;
    } else {
        if (pt->top_i8) {
            size_t tb = (size_t)pt->num_buckets * NUM_TOP * (size_t)pt->C;
            size_t mb = (size_t)pt->num_buckets * NUM_MID * (size_t)(pt->C >> 1);
            if (fwrite(pt->w_top, 1, tb, f) != tb) return -1;
            if (fwrite(pt->w_mid, 1, mb, f) != mb) return -1;
        } else {
            size_t cb = (size_t)pt->num_buckets * NUM_COARSE * (size_t)(pt->C >> 1);
            if (fwrite(pt->w_coarse, 1, cb, f) != cb) return -1;
        }
        size_t fb = (size_t)pt->num_buckets * NUM_FINE * (size_t)(pt->C_fine >> 1);
        if (fwrite(pt->w_fine, 1, fb, f) != fb) return -1;
    }
    return 0;
}

static int read_pool_ckpt(FILE *f, PoolTable *pt) {
    size_t tot_c = (size_t)pt->num_buckets * (size_t)pt->C;
    if (fread(pt->ta_pos, 1, tot_c * CLAUSE_L, f) != tot_c * CLAUSE_L) return -1;
    if (fread(pt->ta_neg, 1, tot_c * CLAUSE_L, f) != tot_c * CLAUSE_L) return -1;
    if (pt->is_leaf_pool) {
        size_t wlb = (size_t)pt->num_buckets * (size_t)pt->num_leaf * (size_t)(pt->C >> 1);
        if (fread(pt->w_leaf, 1, wlb, f) != wlb) return -1;
        if (fread(pt->leaf_bias, 1, (size_t)pt->num_leaf, f) != (size_t)pt->num_leaf) return -1;
    } else {
        if (pt->top_i8) {
            size_t tb = (size_t)pt->num_buckets * NUM_TOP * (size_t)pt->C;
            size_t mb = (size_t)pt->num_buckets * NUM_MID * (size_t)(pt->C >> 1);
            if (fread(pt->w_top, 1, tb, f) != tb) return -1;
            if (fread(pt->w_mid, 1, mb, f) != mb) return -1;
        } else {
            size_t cb = (size_t)pt->num_buckets * NUM_COARSE * (size_t)(pt->C >> 1);
            if (fread(pt->w_coarse, 1, cb, f) != cb) return -1;
        }
        size_t fb = (size_t)pt->num_buckets * NUM_FINE * (size_t)(pt->C_fine >> 1);
        if (fread(pt->w_fine, 1, fb, f) != fb) return -1;
    }
    return 0;
}

static inline uint64_t chat_ckpt_flags(const HDModel *m) {
    return (uint64_t)((m->popcnt_ret & 1)
         | ((m->induct & 1) << 1)
         | ((m->bb_native & 1) << 2)
         | ((m->topic_route & 1) << 3)
         | ((m->topic_bank2 & 1) << 4)
         | ((m->prompt_bank & 1) << 5)
         | ((m->topic_clauses & 1) << 6)
         | ((m->chat_v14 & 1) << 7));
}

static __attribute__((unused)) int peek_chat_ckpt_flags(const char *path, uint64_t *out_flags) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint64_t hdr[16];
    size_t got = fread(hdr, sizeof(uint64_t), 16, f);
    fclose(f);
    if (got != 16 || hdr[0] != (uint64_t)CKPT_MAGIC) return -1;
    if (out_flags) *out_flags = hdr[12];
    return 0;
}

static __attribute__((unused)) int save_chat_ckpt(const char *path, const HDModel *m, uint64_t rng_seed, int last_ep) {
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "ERROR: cannot open ckpt %s for write\n", path); return -1; }
    uint64_t whash = compute_weight_hash(m);
    uint64_t hdr[16];
    memset(hdr, 0, sizeof(hdr));
    hdr[0]  = (uint64_t)CKPT_MAGIC;
    hdr[1]  = (uint64_t)m->vocab_size;
    hdr[2]  = (uint64_t)m->D;
    hdr[3]  = (uint64_t)m->B;
    hdr[4]  = (uint64_t)m->dual_key;
    hdr[5]  = (uint64_t)m->top_i8;
    hdr[6]  = (uint64_t)m->shared_trunk;
    hdr[7]  = (uint64_t)m->has_leaf;
    hdr[8]  = (uint64_t)m->leaf_buckets;
    hdr[9]  = (uint64_t)m->leaf_clauses;
    hdr[10] = (uint64_t)m->use_l2;
    hdr[11] = (uint64_t)m->l2_clauses;
    hdr[12] = chat_ckpt_flags(m);
    hdr[13] = (uint64_t)last_ep;
    hdr[14] = rng_seed;
    hdr[15] = whash;
    if (fwrite(hdr, sizeof(uint64_t), 16, f) != 16) { fclose(f); return -1; }
    if (write_pool_ckpt(f, &m->table_a) != 0)                      { fclose(f); return -1; }
    if (m->dual_key     && write_pool_ckpt(f, &m->table_b)   != 0) { fclose(f); return -1; }
    if (m->shared_trunk && write_pool_ckpt(f, &m->trunk)     != 0) { fclose(f); return -1; }
    if (m->has_leaf     && write_pool_ckpt(f, &m->leaf_pool) != 0) { fclose(f); return -1; }
    if (m->use_l2       && write_pool_ckpt(f, &m->layer2)    != 0) { fclose(f); return -1; }
    if (m->topic_clauses) {
        size_t tb = (size_t)m->vocab_size * TOPIC_ROW_BYTES;
        size_t t0b = (size_t)m->vocab_size * TURN0_ROW_BYTES;
        if (fwrite(m->w_topic, 1, tb, f) != tb)   { fclose(f); return -1; }
        if (fwrite(m->w_turn0, 1, t0b, f) != t0b) { fclose(f); return -1; }
    }
    if (fwrite(m->wh,     1, sizeof(m->wh),     f) != sizeof(m->wh))     { fclose(f); return -1; }
    if (fwrite(m->bb_wh,  1, sizeof(m->bb_wh),  f) != sizeof(m->bb_wh))  { fclose(f); return -1; }
    if (fwrite(m->pkw_wh, 1, sizeof(m->pkw_wh), f) != sizeof(m->pkw_wh)) { fclose(f); return -1; }
    fclose(f);
    return 0;
}

static int load_chat_ckpt(const char *path, HDModel *m, uint64_t *out_rng, int *out_last_ep) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open ckpt %s for read\n", path); return -1; }
    uint64_t hdr[16];
    if (fread(hdr, sizeof(uint64_t), 16, f) != 16) { fclose(f); return -1; }
    uint64_t want_flags = chat_ckpt_flags(m);
    if (hdr[0] != (uint64_t)CKPT_MAGIC ||
        (int)hdr[1] != m->vocab_size ||
        (int)hdr[2] != m->D ||
        (int)hdr[3] != m->B ||
        (int)hdr[4] != m->dual_key ||
        (int)hdr[5] != m->top_i8 ||
        (int)hdr[6] != m->shared_trunk ||
        (int)hdr[7] != m->has_leaf ||
        (int)hdr[8] != m->leaf_buckets ||
        (int)hdr[9] != m->leaf_clauses ||
        (int)hdr[10] != m->use_l2 ||
        (int)hdr[11] != m->l2_clauses ||
        hdr[12] != want_flags) {
        fprintf(stderr, "ERROR: ckpt header mismatch in %s\n", path);
        fclose(f); return -1;
    }
    if (read_pool_ckpt(f, &m->table_a) != 0)                      { fclose(f); return -1; }
    if (m->dual_key     && read_pool_ckpt(f, &m->table_b)   != 0) { fclose(f); return -1; }
    if (m->shared_trunk && read_pool_ckpt(f, &m->trunk)     != 0) { fclose(f); return -1; }
    if (m->has_leaf     && read_pool_ckpt(f, &m->leaf_pool) != 0) { fclose(f); return -1; }
    if (m->use_l2       && read_pool_ckpt(f, &m->layer2)    != 0) { fclose(f); return -1; }
    if (m->topic_clauses) {
        size_t tb = (size_t)m->vocab_size * TOPIC_ROW_BYTES;
        size_t t0b = (size_t)m->vocab_size * TURN0_ROW_BYTES;
        if (fread(m->w_topic, 1, tb, f) != tb)   { fclose(f); return -1; }
        if (fread(m->w_turn0, 1, t0b, f) != t0b) { fclose(f); return -1; }
    }
    if (fread(m->wh,     1, sizeof(m->wh),     f) != sizeof(m->wh))     { fclose(f); return -1; }
    if (fread(m->bb_wh,  1, sizeof(m->bb_wh),  f) != sizeof(m->bb_wh))  { fclose(f); return -1; }
    if (fread(m->pkw_wh, 1, sizeof(m->pkw_wh), f) != sizeof(m->pkw_wh)) { fclose(f); return -1; }
    fclose(f);

    rebuild_pool_caches(&m->table_a);
    if (m->dual_key)     rebuild_pool_caches(&m->table_b);
    if (m->shared_trunk) rebuild_pool_caches(&m->trunk);
    if (m->has_leaf)     rebuild_pool_caches(&m->leaf_pool);
    if (m->use_l2)       rebuild_pool_caches(&m->layer2);

    uint64_t got_hash = compute_weight_hash(m);
    if (got_hash != hdr[15]) {
        fprintf(stderr, "ERROR: ckpt hash mismatch (file=0x%016llx got=0x%016llx)\n",
                (unsigned long long)hdr[15], (unsigned long long)got_hash);
        return -1;
    }
    if (out_last_ep) *out_last_ep = (int)hdr[13];
    if (out_rng)     *out_rng     = hdr[14];
    return 0;
}

/* ---------- Context State, Induction & Slow Bundler ---------- */

static inline uint32_t ind_hash2(uint16_t a, uint16_t b) {
    uint64_t k = ((uint64_t)a << 16) | (uint64_t)b;
    k = (k ^ (k >> 30)) * 0xBF58476D1CE4E5B9ULL;
    return (uint32_t)((k ^ (k >> 27)) & (uint64_t)IND_HT_MASK);
}
static inline uint32_t ind_hash3(uint16_t a, uint16_t b, uint16_t c) {
    uint64_t k = ((uint64_t)a << 32) | ((uint64_t)b << 16) | (uint64_t)c;
    k = (k ^ (k >> 30)) * 0xBF58476D1CE4E5B9ULL;
    return (uint32_t)((k ^ (k >> 27)) & (uint64_t)IND_HT_MASK);
}
static inline uint32_t ind_hash4(uint16_t a, uint16_t b, uint16_t c, uint16_t d) {
    uint64_t k = ((uint64_t)a << 48) | ((uint64_t)b << 32) | ((uint64_t)c << 16) | (uint64_t)d;
    k = (k ^ (k >> 30)) * 0x94D049BB133111EBULL;
    return (uint32_t)((k ^ (k >> 27)) & (uint64_t)IND_HT_MASK);
}

static inline void ctx_reset_doc_l2(ThreadCtx *tc) {
    tc->ret_total = 0U;
    tc->ret_pos = 0;
    memset(tc->x_crisp, 0, sizeof(tc->x_crisp));
    memset(tc->bloom_s_bits, 0, sizeof(tc->bloom_s_bits));
    memset(tc->bloom_s_cnt, 0, sizeof(tc->bloom_s_cnt));
    memset(tc->bloom_l_cnt, 0, sizeof(tc->bloom_l_cnt));
    memset(tc->bloom_s_len, 0, sizeof(tc->bloom_s_len));
    memset(tc->bloom_l_len, 0, sizeof(tc->bloom_l_len));
    tc->bloom_s_pos = 0;
    tc->bloom_l_pos = 0;
    tc->bloom_s_ones = 0;
    tc->bloom_l_ones = 0;
    tc->cur_pred_sig = 0ULL;
    tc->cur_cls_sig = 0ULL;
    tc->cur_cls_pop = 0U;
}

static inline int chat_is_salient(const HDModel *m, const MorphTable *mt, uint16_t tok) {
    if ((int)tok < 263) return 0;
    if ((int)m->tok_rank[tok] < 120) return 0;
    if (mt) {
        uint32_t fl = mt->flags[tok];
        if (fl & (TF_PUNCT | TF_BARE_SPACE)) return 0;
        if (!(fl & (TF_STARTS_WORD | TF_FULL_WORD | TF_CAP_RAW))) return 0;
    }
    return 1;
}

static inline void pkw_insert_tok(ThreadCtx *tc, uint16_t tok, uint16_t rank, uint16_t rst) {
    for (int i = 0; i < (int)tc->pkw_n; i++) {
        if (tc->pkw_tok[i] == tok) return;
    }
    int n = (int)tc->pkw_n;
    if (n < PKW_SLOTS) {
        int pos = n;
        while (pos > 0 && rank > tc->pkw_rank[pos - 1]) {
            tc->pkw_tok[pos]  = tc->pkw_tok[pos - 1];
            tc->pkw_rank[pos] = tc->pkw_rank[pos - 1];
            tc->pkw_next[pos] = tc->pkw_next[pos - 1];
            tc->pkw_used[pos] = tc->pkw_used[pos - 1];
            pos--;
        }
        tc->pkw_tok[pos]  = tok;
        tc->pkw_rank[pos] = rank;
        tc->pkw_next[pos] = rst;
        tc->pkw_used[pos] = 0U;
        tc->pkw_n = (uint8_t)(n + 1);
    } else if (rank > tc->pkw_rank[PKW_SLOTS - 1]) {
        int pos = PKW_SLOTS - 1;
        while (pos > 0 && rank > tc->pkw_rank[pos - 1]) {
            tc->pkw_tok[pos]  = tc->pkw_tok[pos - 1];
            tc->pkw_rank[pos] = tc->pkw_rank[pos - 1];
            tc->pkw_next[pos] = tc->pkw_next[pos - 1];
            tc->pkw_used[pos] = tc->pkw_used[pos - 1];
            pos--;
        }
        tc->pkw_tok[pos]  = tok;
        tc->pkw_rank[pos] = rank;
        tc->pkw_next[pos] = rst;
        tc->pkw_used[pos] = 0U;
    }
}

static inline void chat_v14_reset_user_words(ThreadCtx *tc, uint16_t rst) {
    tc->cur_word_len = 0U;
    tc->user_nwords = 0U;
    tc->user_w0_is_greet = 0U;
    tc->user_intent_canon = rst;
    tc->user_top_canon = rst;
    tc->user_top_canon_rank = 0U;
    tc->user_top2_canon = rst;
    tc->user_top2_canon_rank = 0U;
    tc->assoc.active = 0U;
    tc->assoc.n_hits = 0U;
    tc->assoc.best_sim = 0U;
    tc->assoc.is_learned = 0U;
}

static inline int chat_v14_word_eq(const char *w, int len, const char *lit) {
    int i = 0;
    while (i < len && lit[i] != '\0') {
        if (w[i] != lit[i]) return 0;
        i++;
    }
    return (i == len && lit[i] == '\0');
}

static inline void chat_v14_commit_word(ThreadCtx *tc, const HDModel *m, const Config *cfg) {
    int len = (int)tc->cur_word_len;
    tc->cur_word_len = 0U;
    if (len <= 0 || !m->bc) return;
    uint16_t rst = (uint16_t)(cfg->eos_id >= 0 ? cfg->eos_id : 0);

    uint8_t buf[40];
    buf[0] = 0xE2U; buf[1] = 0x96U; buf[2] = 0x81U;
    for (int i = 0; i < len; i++) buf[3 + i] = (uint8_t)tc->cur_word[i];
    int tid = bpe_lookup(m->bc, buf, len + 3);
    if (tid < 0 && buf[3] >= 'a' && buf[3] <= 'z') {
        buf[3] = (uint8_t)(buf[3] & ~0x20U);
        tid = bpe_lookup(m->bc, buf, len + 3);
        buf[3] = (uint8_t)tc->cur_word[0];
    }
    if (tid < 0) tid = bpe_lookup(m->bc, buf + 3, len);
    if (tid < 0 && buf[3] >= 'a' && buf[3] <= 'z') {
        buf[3] = (uint8_t)(buf[3] & ~0x20U);
        tid = bpe_lookup(m->bc, buf + 3, len);
        buf[3] = (uint8_t)tc->cur_word[0];
    }
    uint16_t cid;
    if (tid >= 0 && tid < m->vocab_size) {
        cid = (uint16_t)tid;
    } else {
        uint64_t h = bpe_fnv1a_bytes(buf + 3, len);
        int span = m->vocab_size - 263;
        cid = (uint16_t)(263 + (int)(h % (uint64_t)(span > 1 ? span : 1)));
    }

    if (tc->user_nwords < USER_MAX_WORDS) {
        tc->user_words[tc->user_nwords++] = cid;
    }

    int is_greet = (chat_v14_word_eq(tc->cur_word, len, "hi") ||
                    chat_v14_word_eq(tc->cur_word, len, "hello") ||
                    chat_v14_word_eq(tc->cur_word, len, "hey") ||
                    chat_v14_word_eq(tc->cur_word, len, "howdy"));
    int is_act = (chat_v14_word_eq(tc->cur_word, len, "who") ||
                  chat_v14_word_eq(tc->cur_word, len, "what") ||
                  chat_v14_word_eq(tc->cur_word, len, "how") ||
                  chat_v14_word_eq(tc->cur_word, len, "why") ||
                  chat_v14_word_eq(tc->cur_word, len, "where") ||
                  chat_v14_word_eq(tc->cur_word, len, "when") ||
                  chat_v14_word_eq(tc->cur_word, len, "can") ||
                  chat_v14_word_eq(tc->cur_word, len, "could") ||
                  chat_v14_word_eq(tc->cur_word, len, "explain") ||
                  chat_v14_word_eq(tc->cur_word, len, "tell") ||
                  chat_v14_word_eq(tc->cur_word, len, "write") ||
                  chat_v14_word_eq(tc->cur_word, len, "do") ||
                  chat_v14_word_eq(tc->cur_word, len, "are"));

    if (tc->user_nwords == 1U) {
        tc->user_intent_canon = cid;
        tc->user_w0_is_greet = (uint8_t)is_greet;
    } else if (tc->user_w0_is_greet && tc->user_nwords <= 4U && is_act) {
        tc->user_intent_canon = cid;
        tc->user_w0_is_greet = 0U;
    }

    uint16_t rk = m->tok_rank[cid];
    if (len >= 2 && (rk >= 55U || tc->user_top_canon == rst)) {
        uint16_t eff_rk = (is_greet || is_act) ? (uint16_t)(rk < 60U ? rk : 60U) : rk;
        if (tc->user_top_canon == rst || eff_rk > tc->user_top_canon_rank) {
            if (tc->user_top_canon != rst && tc->user_top_canon != cid) {
                tc->user_top2_canon      = tc->user_top_canon;
                tc->user_top2_canon_rank = tc->user_top_canon_rank;
            }
            tc->user_top_canon      = cid;
            tc->user_top_canon_rank = eff_rk;
        } else if (cid != tc->user_top_canon && eff_rk > tc->user_top2_canon_rank) {
            tc->user_top2_canon      = cid;
            tc->user_top2_canon_rank = eff_rk;
        }
        if (len >= 3 && rk >= 55U && tid >= 0 && tid < m->vocab_size) {
            pkw_insert_tok(tc, cid, rk, rst);
        }
    }
}

static inline void chat_v14_feed_tok(ThreadCtx *tc, const HDModel *m, const Config *cfg, uint16_t tok) {
    if (!m->bc || (int)tok >= (int)m->bc->V) return;
    uint8_t pt = m->bc->piece_type[tok];
    if (pt == 3U) {
        uint8_t b = (uint8_t)(tok - m->bc->byte_base_id);
        if ((b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z') || (b >= '0' && b <= '9')) {
            if (tc->cur_word_len < 31U) {
                tc->cur_word[tc->cur_word_len++] = (char)((b >= 'A' && b <= 'Z') ? (b | 0x20U) : b);
            }
        } else {
            if (tc->cur_word_len > 0U) chat_v14_commit_word(tc, m, cfg);
        }
        return;
    }
    if (pt != 0U) {
        if (tc->cur_word_len > 0U) chat_v14_commit_word(tc, m, cfg);
        return;
    }
    const uint8_t *p = m->bc->pool + m->bc->piece_off[tok];
    int plen = (int)m->bc->piece_len[tok];
    int i = 0;
    while (i < plen) {
        if (i + 2 < plen && p[i] == 0xE2U && p[i + 1] == 0x96U && p[i + 2] == 0x81U) {
            if (tc->cur_word_len > 0U) chat_v14_commit_word(tc, m, cfg);
            i += 3;
            continue;
        }
        uint8_t c = p[i++];
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            if (tc->cur_word_len < 31U) {
                tc->cur_word[tc->cur_word_len++] = (char)((c >= 'A' && c <= 'Z') ? (c | 0x20U) : c);
            }
        } else {
            if (tc->cur_word_len > 0U) chat_v14_commit_word(tc, m, cfg);
        }
    }
}

static inline void ctx_reset_story(ThreadCtx *tc, const HDModel *m, const Config *cfg) {
    uint16_t rst = (uint16_t)(cfg->eos_id >= 0 ? cfg->eos_id : 0);
    tc->tok_lag0 = tc->tok_lag1 = tc->tok_lag2 = tc->tok_lag3 = rst;
    tc->chat_role = CHAT_ROLE_NONE;
    tc->prev_turn_role = CHAT_ROLE_NONE;
    tc->turn_toks = 0U;
    tc->prev_is_nl = 0U;
    tc->prev_is_qmark = 0U;
    tc->user_intent_tok = rst;
    tc->user_top_tok    = rst;
    tc->user_top_rank   = 0U;
    tc->user_top2_tok   = rst;
    tc->user_top2_rank  = 0U;
    tc->sal_lag0 = rst;
    tc->sal_lag1 = rst;
    chat_v14_reset_user_words(tc, rst);
    tc->pkw_n = 0U;
    for (int i = 0; i < PKW_SLOTS; i++) {
        tc->pkw_tok[i]  = rst;
        tc->pkw_rank[i] = 0U;
        tc->pkw_next[i] = rst;
        tc->pkw_used[i] = 0U;
    }
    if (m->bb_native) dbb_reset(&tc->sbb, cfg->eos_id);
    if (m->use_slow) {
        memset(tc->acc_slow, 0, (size_t)cfg->dim * sizeof(int16_t));
        memset(tc->x_slow, 0, sizeof(tc->x_slow));
        tc->rot_slow = 0;
    }
    if (m->use_l2) ctx_reset_doc_l2(tc);
    if (m->induct) {
        tc->story_gen++;
        if (tc->story_gen == 0U) {
            memset(tc->h1_gen, 0, sizeof(tc->h1_gen));
            memset(tc->h2_gen, 0, sizeof(tc->h2_gen));
            memset(tc->h3_gen, 0, sizeof(tc->h3_gen));
            memset(tc->h4_gen, 0, sizeof(tc->h4_gen));
            tc->story_gen = 1U;
        }
        tc->story_len = 0U;
    }
}

static inline void ctx_init(ThreadCtx *tc, const HDModel *m, const Config *cfg, uint64_t seed) {
    memset(tc, 0, sizeof(*tc));
    tc->rng = seed ? seed : 1ULL;
    tc->story_gen = 1U;
    ctx_reset_story(tc, m, cfg);
}

static inline void ind_lookup_ctx(const ThreadCtx *tc, const HDModel *m, int cand[IND_HEADS]) {
    cand[0] = cand[1] = cand[2] = cand[3] = -1;
    uint32_t slen = tc->story_len;
    if (slen < 2U) return;
    uint32_t gen = tc->story_gen;
    uint32_t wm  = m->ind_wmask;
    uint32_t win = (uint32_t)m->ind_win;
    uint16_t l0  = tc->tok_lag0;

    if (tc->h1_gen[l0] == gen) {
        uint32_t p = tc->h1_pos[l0];
        if (p >= 1U && (slen - p) <= (win - 1U) && tc->ind_hist[(p - 1U) & wm] == l0)
            cand[0] = (int)tc->ind_hist[p & wm];
    }
    if (slen < 3U) return;
    uint16_t l1 = tc->tok_lag1;
    uint32_t s2 = ind_hash2(l1, l0);
    if (tc->h2_gen[s2] == gen) {
        uint32_t p = tc->h2_pos[s2];
        if (p >= 2U && (slen - p) <= (win - 2U) &&
            tc->ind_hist[(p - 1U) & wm] == l0 && tc->ind_hist[(p - 2U) & wm] == l1)
            cand[1] = (int)tc->ind_hist[p & wm];
    }
    if (slen < 4U) return;
    uint16_t l2 = tc->tok_lag2;
    uint32_t s3 = ind_hash3(l2, l1, l0);
    if (tc->h3_gen[s3] == gen) {
        uint32_t p = tc->h3_pos[s3];
        if (p >= 3U && (slen - p) <= (win - 3U) &&
            tc->ind_hist[(p - 1U) & wm] == l0 && tc->ind_hist[(p - 2U) & wm] == l1 &&
            tc->ind_hist[(p - 3U) & wm] == l2)
            cand[2] = (int)tc->ind_hist[p & wm];
    }
    if (slen < 5U) return;
    uint16_t l3 = tc->tok_lag3;
    uint32_t s4 = ind_hash4(l3, l2, l1, l0);
    if (tc->h4_gen[s4] == gen) {
        uint32_t p = tc->h4_pos[s4];
        if (p >= 4U && (slen - p) <= (win - 4U) &&
            tc->ind_hist[(p - 1U) & wm] == l0 && tc->ind_hist[(p - 2U) & wm] == l1 &&
            tc->ind_hist[(p - 3U) & wm] == l2 && tc->ind_hist[(p - 4U) & wm] == l3)
            cand[3] = (int)tc->ind_hist[p & wm];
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

static inline void ctx_advance(
    ThreadCtx *tc,
    const HDModel *m,
    const Config *cfg,
    const MorphTable *mt,
    uint16_t tok
) {
    uint16_t rst = (uint16_t)(cfg->eos_id >= 0 ? cfg->eos_id : 0);

    /* Push current step's POPCNT retrieval entry BEFORE advancing past tok! */
    if (m->popcnt_ret && !(cfg->eos_id >= 0 && (int)tok == cfg->eos_id)) {
        int rp = tc->ret_pos;
        tc->ret_pred_sig[rp] = tc->cur_pred_sig;
        tc->ret_cls_sig[rp]  = tc->cur_cls_sig;
        tc->ret_cls_pop[rp]  = tc->cur_cls_pop;
        tc->ret_ep_bloom[rp][0] = tc->bloom_s_bits[0];
        tc->ret_ep_bloom[rp][1] = tc->bloom_s_bits[1];
        tc->ret_ep_bloom[rp][2] = tc->bloom_s_bits[2];
        tc->ret_ep_bloom[rp][3] = tc->bloom_s_bits[3];
        tc->ret_ep_pop[rp] = (uint16_t)tc->bloom_s_ones;
        tc->ret_tok[rp]    = tok;
        tc->ret_pos = (rp + 1) & RET_WIN_MASK;
        tc->ret_total++;
    }

    if (m->bb_native && mt) dbb_advance(&tc->sbb, mt, tok);

    if (cfg->eos_id >= 0 && (int)tok == cfg->eos_id) {
        ctx_reset_story(tc, m, cfg);
    } else {
        uint8_t old_role = tc->chat_role;
        /* Track chat turn role, provenance (USER vs THOUGHT!), & v12/v14 topic/prompt registers */
        if ((int)tok == cfg->user_id) {
            tc->prev_turn_role  = tc->chat_role;
            tc->chat_role       = CHAT_ROLE_USER;
            tc->turn_toks       = 0U;
            tc->user_intent_tok = rst;
            tc->user_top_tok    = rst;
            tc->user_top_rank   = 0U;
            tc->user_top2_tok   = rst;
            tc->user_top2_rank  = 0U;
            tc->pkw_n           = 0U;
            chat_v14_reset_user_words(tc, rst);
        } else if ((int)tok == cfg->thought_id) {
            if (tc->cur_word_len > 0U) chat_v14_commit_word(tc, m, cfg);
            tc->prev_turn_role = tc->chat_role;
            tc->chat_role      = CHAT_ROLE_THOUGHT;
            tc->turn_toks      = 0U;
        } else if ((int)tok == cfg->asst_id) {
            if (tc->cur_word_len > 0U) chat_v14_commit_word(tc, m, cfg);
            if (tc->user_top_canon == rst) tc->user_top_canon = tc->user_intent_canon;
            tc->prev_turn_role = tc->chat_role;
            tc->chat_role      = CHAT_ROLE_ASST;
            tc->turn_toks      = 0U;
            for (int i = 0; i < (int)tc->pkw_n; i++) tc->pkw_used[i] = 0U;
        } else if ((int)tok == cfg->end_id) {
            if (tc->cur_word_len > 0U) chat_v14_commit_word(tc, m, cfg);
            tc->prev_turn_role = tc->chat_role;
            tc->chat_role      = CHAT_ROLE_NONE;
            tc->turn_toks      = 0U;
            tc->assoc.active   = 0U;
        } else {
            if (tc->turn_toks < 65000U) tc->turn_toks++;

            if (tc->chat_role == CHAT_ROLE_USER && m->bc) {
                chat_v14_feed_tok(tc, m, cfg, tok);
            }

            /* Record continuation after any tracked prompt/doc keyword */
            if ((int)tok >= 7 && (int)tok != cfg->nl_id &&
                (tc->chat_role == CHAT_ROLE_USER || tc->chat_role == CHAT_ROLE_NONE)) {
                for (int i = 0; i < (int)tc->pkw_n; i++) {
                    if (tc->pkw_tok[i] == tc->tok_lag0) {
                        tc->pkw_next[i] = tok;
                        break;
                    }
                }
            }

            /* Mark prompt keyword as addressed during assistant reply */
            if (tc->chat_role == CHAT_ROLE_ASST) {
                for (int i = 0; i < (int)tc->pkw_n; i++) {
                    if (tc->pkw_tok[i] == tok) {
                        tc->pkw_used[i] = 1U;
                        break;
                    }
                }
            }

            /* Capture opening speech-act token of <|user|> turn (Hello/Hi/How/Explain/Tell/What) */
            if (tc->chat_role == CHAT_ROLE_USER && tc->user_intent_tok == rst && (int)tok >= 263) {
                uint32_t fl = mt ? mt->flags[tok] : TF_FULL_WORD;
                if (tc->turn_toks == 1U && (fl & TF_FULL_WORD)) {
                    tc->user_intent_tok = tok;
                } else if (tc->turn_toks == 2U && !(fl & (TF_STARTS_WORD | TF_PUNCT | TF_BARE_SPACE))) {
                    /* Continuation piece of 1st word right after <|user|>, e.g., H+ow, T+ell, E+xpl */
                    tc->user_intent_tok = tok;
                }
            }

            /* Salient content word tracking (zero hardcoded English word lists) */
            if (chat_is_salient(m, mt, tok)) {
                uint16_t rk = m->tok_rank[tok];
                if (tok != tc->sal_lag0) {
                    tc->sal_lag1 = tc->sal_lag0;
                    tc->sal_lag0 = tok;
                }
                if (tc->chat_role == CHAT_ROLE_USER) {
                    if (tc->user_intent_tok == rst) tc->user_intent_tok = tok;
                    if (rk > tc->user_top_rank) {
                        if (tc->user_top_tok != rst && tc->user_top_tok != tok) {
                            tc->user_top2_tok  = tc->user_top_tok;
                            tc->user_top2_rank = tc->user_top_rank;
                        }
                        tc->user_top_tok  = tok;
                        tc->user_top_rank = rk;
                    } else if (tok != tc->user_top_tok && rk > tc->user_top2_rank) {
                        tc->user_top2_tok  = tok;
                        tc->user_top2_rank = rk;
                    }
                    pkw_insert_tok(tc, tok, rk, rst);
                } else if (tc->chat_role == CHAT_ROLE_NONE) {
                    pkw_insert_tok(tc, tok, rk, rst);
                }
            }
        }

        tc->prev_is_nl = ((int)tok == cfg->nl_id) ? 1U : 0U;
        tc->prev_is_qmark = (mt && mt->sp[SP_QMARK] >= 0 && (int)tok == mt->sp[SP_QMARK]) ? 1U : 0U;

        if (m->induct) {
            /* v14a Hygiene: restrict H1..H4 indexing strictly to non-assistant spans (user prompts persist across turns, assistant replies never echo) */
            int allow_index = (!m->chat_v14 || (old_role != CHAT_ROLE_ASST && tc->chat_role != CHAT_ROLE_ASST));
            uint32_t slen = tc->story_len;
            uint32_t gen  = tc->story_gen;
            if (allow_index) {
                if (slen >= 1U) { tc->h1_pos[tc->tok_lag0] = slen; tc->h1_gen[tc->tok_lag0] = gen; }
                if (slen >= 2U) { uint32_t s2 = ind_hash2(tc->tok_lag1, tc->tok_lag0); tc->h2_pos[s2] = slen; tc->h2_gen[s2] = gen; }
                if (slen >= 3U) { uint32_t s3 = ind_hash3(tc->tok_lag2, tc->tok_lag1, tc->tok_lag0); tc->h3_pos[s3] = slen; tc->h3_gen[s3] = gen; }
                if (slen >= 4U) { uint32_t s4 = ind_hash4(tc->tok_lag3, tc->tok_lag2, tc->tok_lag1, tc->tok_lag0); tc->h4_pos[s4] = slen; tc->h4_gen[s4] = gen; }
            }
            tc->ind_hist[slen & m->ind_wmask] = tok;
            tc->story_len = slen + 1U;
        }
        tc->tok_lag3 = tc->tok_lag2;
        tc->tok_lag2 = tc->tok_lag1;
        tc->tok_lag1 = tc->tok_lag0;
        tc->tok_lag0 = tok;
    }

    if (m->use_slow) {
        int D = cfg->dim;
        int rot = (tc->rot_slow + 1) & (D - 1);
        tc->rot_slow = rot;
        int tail = D - rot;
        const int8_t *hs = m->hv_sgn + (size_t)tok * (size_t)D;
        bundle_slow_seg(tc->acc_slow + rot, hs,        tc->x_slow,        tail, cfg->slow_sh);
        bundle_slow_seg(tc->acc_slow,       hs + tail, tc->x_slow + tail, rot,  cfg->slow_sh);
        tc->x_slow[SENTINEL_IDX] = 0U;
    }
}

/* ---------- Ultra-Fast Contiguous-Pre4 Clause Evaluation ---------- */

static inline void eval_bank_single(
    const uint16_t * __restrict pre4_b,
    const ClauseAct * __restrict act_b,
    const uint8_t * __restrict ch_a,
    int c_start, int c_end, int c_fine,
    uint16_t * __restrict fired, int *p_nf, int *p_nf_fine
) {
    int nf = *p_nf, nff = *p_nf_fine;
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
    *p_nf = nf; *p_nf_fine = nff;
}

static inline void eval_bank_pair(
    const uint16_t * __restrict pre4_b,
    const ClauseAct * __restrict act_b,
    const uint8_t * __restrict ch_a,
    const uint8_t * __restrict ch_b,
    int c_start, int c_end, int c_fine,
    uint16_t * __restrict fired, int *p_nf, int *p_nf_fine
) {
    int nf = *p_nf, nff = *p_nf_fine;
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
        for (int j = 2; j < na; j++) { uint32_t e = ca->act_a[j]; mism |= ((uint32_t)ch_a[e >> 1] ^ (e & 1U)); }
        for (int j = 2; j < nb; j++) { uint32_t e = ca->act_b[j]; mism |= ((uint32_t)ch_b[e >> 1] ^ (e & 1U)); }
        if (mism == 0U) {
            fired[nf++] = (uint16_t)c;
            if (c < c_fine) nff = nf;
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
    int c_start, int c_end, int c_fine,
    uint16_t * __restrict fired, int *p_nf, int *p_nf_fine
) {
    int nf = *p_nf, nff = *p_nf_fine;
    for (int c = c_start; c < c_end; c++) {
        const uint16_t * __restrict p = pre4_b + ((size_t)c << 2);
        uint32_t a0 = p[0], a1 = p[1], b0 = p[2], c0 = p[3];
        uint32_t m4 = ((uint32_t)ch_a[a0 >> 1] ^ (a0 & 1U))
                    | ((uint32_t)ch_a[a1 >> 1] ^ (a1 & 1U))
                    | ((uint32_t)ch_b[b0 >> 1] ^ (b0 & 1U))
                    | ((uint32_t)ch_c[c0 >> 1] ^ (c0 & 1U));
        if (m4 != 0U) continue;
        const ClauseAct *ca = &act_b[c];
        int na = (int)ca->n_act_a, nb = (int)ca->n_act_b, nc = (int)ca->n_act_c;
        uint32_t mism = 0U;
        for (int j = 2; j < na; j++) { uint32_t e = ca->act_a[j]; mism |= ((uint32_t)ch_a[e >> 1] ^ (e & 1U)); }
        for (int j = 1; j < nb; j++) { uint32_t e = ca->act_b[j]; mism |= ((uint32_t)ch_b[e >> 1] ^ (e & 1U)); }
        for (int j = 1; j < nc; j++) { uint32_t e = ca->act_c[j]; mism |= ((uint32_t)ch_c[e >> 1] ^ (e & 1U)); }
        if (mism == 0U) {
            fired[nf++] = (uint16_t)c;
            if (c < c_fine) nff = nf;
        }
    }
    *p_nf = nf; *p_nf_fine = nff;
}

static inline void eval_pool_bucket(
    const PoolTable *pt,
    int bucket,
    const uint8_t *ch_a,
    const uint8_t *ch_b,
    const uint8_t *ch_c,
    const uint8_t *ch_d,
    const uint8_t *ch_slow,
    const uint8_t *ch_topic,
    uint16_t *fired,
    int *out_nf,
    int *out_nff,
    int nf_bk[3]
) {
    size_t base = (size_t)bucket * (size_t)pt->C;
    const uint16_t *pre4_b = pt->pre4 + base * 4ULL;
    const ClauseAct *act_b = pt->act + base;
    int nf = 0, nff = 0;
    int starts[3] = {0, pt->b0_end, pt->b1_end};
    int ends[3]   = {pt->b0_end, pt->b1_end, pt->C};

    for (int bk = 0; bk < 3; bk++) {
        int pre_nf = nf;
        if (ends[bk] > starts[bk]) {
            int kind = pt->bank_kind[bk];
            if (kind == BK_SINGLE_A) {
                eval_bank_single(pre4_b, act_b, ch_a, starts[bk], ends[bk], pt->C_fine, fired, &nf, &nff);
            } else if (kind == BK_PAIR_AB) {
                eval_bank_pair(pre4_b, act_b, ch_a, ch_b, starts[bk], ends[bk], pt->C_fine, fired, &nf, &nff);
            } else if (kind == BK_TRIPLE_ABC) {
                eval_bank_triple(pre4_b, act_b, ch_a, ch_b, ch_c, starts[bk], ends[bk], pt->C_fine, fired, &nf, &nff);
            } else if (kind == BK_PAIR_ASLOW) {
                eval_bank_pair(pre4_b, act_b, ch_a, ch_slow, starts[bk], ends[bk], pt->C_fine, fired, &nf, &nff);
            } else if (kind == BK_PAIR_ATOPIC) {
                eval_bank_pair(pre4_b, act_b, ch_a, ch_topic, starts[bk], ends[bk], pt->C_fine, fired, &nf, &nff);
            } else {
                eval_bank_pair(pre4_b, act_b, ch_a, ch_d, starts[bk], ends[bk], pt->C_fine, fired, &nf, &nff);
            }
        }
        nf_bk[bk] = nf - pre_nf;
    }
    *out_nf = nf;
    *out_nff = nff;
}

static inline uint16_t gather_crisp_cbits(const uint8_t *x_crisp, const PoolTable *pt, size_t gid) {
    const uint16_t *ci = pt->clause_idx + gid * CLAUSE_L;
    uint32_t bits = 0U;
    for (int l = 0; l < 16; l++) bits |= ((uint32_t)x_crisp[ci[l]] << l);
    return (uint16_t)bits;
}

/* ---------- Vote Readout & Scaling Helpers ---------- */

static inline int scale_vote(int vote, int nfires, int vmul, int vreg, int clamp_lim) {
    int denom = vreg + nfires;
    if (denom < 1) denom = 1;
    int vv = (vote * vmul) / denom;
    if (vv < -clamp_lim) vv = -clamp_lim;
    if (vv >  clamp_lim) vv =  clamp_lim;
    return vv;
}

static inline int sum_pool_vote_d08(
    const PoolTable *pt, int bucket, int band, int slot_b,
    const uint16_t * __restrict fired, int nf_use
) {
    if (nf_use <= 0) return 0;
    int vote = 0;
    if (band == 2) {
        const uint8_t * __restrict wrow =
            pt->w_fine + ((size_t)bucket * NUM_FINE + (size_t)slot_b) * (size_t)(pt->C_fine >> 1);
        for (int i = 0; i < nf_use; i++) {
            int c = (int)fired[i];
            vote += (int)((wrow[c >> 1] >> ((c & 1) << 2)) & 0x0FU);
        }
        return vote - (nf_use << 3);
    }
    if (pt->top_i8) {
        if (band == 0) {
            const int8_t * __restrict wrow =
                pt->w_top + ((size_t)bucket * NUM_TOP + (size_t)slot_b) * (size_t)pt->C;
            for (int i = 0; i < nf_use; i++) vote += (int)wrow[fired[i]];
            return vote;
        }
        const uint8_t * __restrict wrow =
            pt->w_mid + ((size_t)bucket * NUM_MID + (size_t)slot_b) * (size_t)(pt->C >> 1);
        for (int i = 0; i < nf_use; i++) {
            int c = (int)fired[i];
            vote += (int)((wrow[c >> 1] >> ((c & 1) << 2)) & 0x0FU);
        }
        return vote - (nf_use << 3);
    }
    int slot_c = (band == 0) ? slot_b : (NUM_TOP + slot_b);
    const uint8_t * __restrict wrow =
        pt->w_coarse + ((size_t)bucket * NUM_COARSE + (size_t)slot_c) * (size_t)(pt->C >> 1);
    for (int i = 0; i < nf_use; i++) {
        int c = (int)fired[i];
        vote += (int)((wrow[c >> 1] >> ((c & 1) << 2)) & 0x0FU);
    }
    return vote - (nf_use << 3);
}

static inline int sum_leaf_vote(
    const PoolTable *pt, int bucket, int slot_b,
    const uint16_t * __restrict fired, int nf_use
) {
    if (nf_use <= 0) return 0;
    const uint8_t * __restrict wrow =
        pt->w_leaf + ((size_t)bucket * (size_t)pt->num_leaf + (size_t)slot_b) * (size_t)(pt->C >> 1);
    int vote = 0;
    for (int i = 0; i < nf_use; i++) {
        int c = (int)fired[i];
        vote += (int)((wrow[c >> 1] >> ((c & 1) << 2)) & 0x0FU);
    }
    return vote - (nf_use << 3);
}

static inline int tree_d08_slot(const DynTree *tr, int node) {
    int band = (int)tr->node_band[node];
    int sb   = (int)tr->node_band_slot[node];
    if (band == 0) return sb;
    if (band == 1) return NUM_TOP + sb;
    return NUM_COARSE + sb;
}

static inline int sum_topic_row_vote(
    const uint8_t *w_base, size_t row_bytes, int slot,
    const uint16_t * __restrict kw_act, int n_kw
) {
    int byte_off = slot >> 1;
    int shift = (slot & 1) << 2;
    int vote = 0;
    for (int k = 0; k < n_kw; k++) {
        const uint8_t *row = w_base + (size_t)kw_act[k] * row_bytes;
        vote += (int)((row[byte_off] >> shift) & 0x0FU);
    }
    return vote - (n_kw << 3);
}

/* ---------- Full Forward Step (Shared by Train, Eval & Interactive Chat) ---------- */

typedef struct {
    int b0, b1, b_lf;
    uint16_t eff_a, eff_b, eff_c, eff_d, topic_tok;
    uint16_t kw_act[MAX_KW_ACT];
    int n_kw_act;
    int is_user_turn0;
    uint16_t fired_a[C_FULL];
    uint16_t fired_b[C_HALF];
    uint16_t fired_tr[C_HALF];
    uint16_t fired_lf[C_FULL];
    uint16_t fired_l2[C_HALF];
    int nf_a, nff_a, nfb_a[3];
    int nf_b, nff_b, nfb_b[3];
    int nf_tr, nff_tr, nfb_tr[3];
    int nf_lf, nff_lf, nfb_lf[3];
    int nf_l2, nff_l2, nfb_l2[3];
    int ind_cand[IND_HEADS];
    int pkw_cand[PKW_HEADS];
    int pkw_cb;
    int assoc_cand[ASSOC_HEADS];
    int assoc_wt[ASSOC_HEADS];
    int assoc_n;
    DynBBQuery bbq;
    int v_pred;
} ChatStep;

static inline uint16_t gather_cbits_step(
    const HDModel *m,
    const ThreadCtx *tc,
    const ChatStep *st,
    const PoolTable *pt,
    size_t gid
) {
    const uint8_t *ch_a = m->hv_bit0 + (size_t)st->eff_a * ROW_STRIDE;
    const uint8_t *ch_b = m->hv_bit0 + (size_t)st->eff_b * ROW_STRIDE + 1;
    const uint8_t *ch_c = m->hv_bit0 + (size_t)st->eff_c * ROW_STRIDE + 2;
    const uint8_t *ch_d = m->hv_bit0 + (size_t)st->eff_d * ROW_STRIDE + 3;
    const uint8_t *ch_s = tc->x_slow;
    const uint8_t *ch_t = m->hv_bit0 + (size_t)st->topic_tok * ROW_STRIDE + 4;

    int kind = pt->bank_kind[pt->clause_bank[gid]];
    const uint16_t *ci = pt->clause_idx + gid * CLAUSE_L;
    uint32_t bits = 0U;
    if (kind == BK_SINGLE_A) {
        for (int l = 0; l < 16; l++) bits |= ((uint32_t)ch_a[ci[l]] << l);
    } else if (kind == BK_TRIPLE_ABC) {
        for (int l = 0; l < 6;  l++) bits |= ((uint32_t)ch_a[ci[l]] << l);
        for (int l = 6; l < 11; l++) bits |= ((uint32_t)ch_b[ci[l]] << l);
        for (int l = 11; l < 16; l++) bits |= ((uint32_t)ch_c[ci[l]] << l);
    } else if (kind == BK_PAIR_ASLOW) {
        for (int l = 0; l < 8;  l++) bits |= ((uint32_t)ch_a[ci[l]] << l);
        for (int l = 8; l < 16; l++) bits |= ((uint32_t)ch_s[ci[l]] << l);
    } else if (kind == BK_PAIR_ATOPIC) {
        for (int l = 0; l < 8;  l++) bits |= ((uint32_t)ch_a[ci[l]] << l);
        for (int l = 8; l < 16; l++) bits |= ((uint32_t)ch_t[ci[l]] << l);
    } else if (kind == BK_PAIR_AD) {
        for (int l = 0; l < 8;  l++) bits |= ((uint32_t)ch_a[ci[l]] << l);
        for (int l = 8; l < 16; l++) bits |= ((uint32_t)ch_d[ci[l]] << l);
    } else {
        for (int l = 0; l < 8;  l++) bits |= ((uint32_t)ch_a[ci[l]] << l);
        for (int l = 8; l < 16; l++) bits |= ((uint32_t)ch_b[ci[l]] << l);
    }
    return (uint16_t)bits;
}

static inline void chat_resolve_routing(
    const HDModel *m,
    const Config *cfg,
    const MorphTable *mt,
    const ThreadCtx *tc,
    ChatStep *st
) {
    (void)mt;
    uint16_t rst = (uint16_t)(cfg->eos_id >= 0 ? cfg->eos_id : 0);
    uint16_t l0 = tc->tok_lag0, l1 = tc->tok_lag1, l2 = tc->tok_lag2, l3 = tc->tok_lag3;

    /* Compute active causal topic anchor across all domains */
    uint16_t topic = rst;
    if (tc->chat_role == CHAT_ROLE_ASST && tc->prev_turn_role == CHAT_ROLE_THOUGHT) {
        topic = (uint16_t)cfg->thought_id;
    } else if (m->chat_v14 && tc->chat_role == CHAT_ROLE_ASST && tc->user_top_canon != rst) {
        topic = tc->user_top_canon;
    } else if ((tc->chat_role == CHAT_ROLE_ASST || tc->chat_role == CHAT_ROLE_THOUGHT) &&
               tc->user_top_tok != rst) {
        topic = tc->user_top_tok;
    } else if (tc->sal_lag0 != rst && tc->sal_lag0 != l0) {
        topic = tc->sal_lag0;
    } else if (tc->sal_lag1 != rst) {
        topic = tc->sal_lag1;
    } else {
        topic = tc->sal_lag0;
    }

    st->eff_a = l0;
    st->eff_b = l1;
    st->eff_c = l2;
    st->eff_d = l3;
    st->topic_tok = topic;

    if (!m->topic_route) {
        st->b0 = (int)m->tok_bucket[l0];
        st->b1 = (int)m->tok_bucket[l1];
        st->b_lf = (int)m->tok_leaf_bucket[l0];
        return;
    }

    /*
     * v14a Zero-Starvation Case-Insensitive Turn-0/Turn-1 Routing:
     *  - At <|assistant|> after <|user|>: keeps Table A and Leaf concentrated on
     *    bucket(<|assistant|>) (100% of chat turns share fluent opening clauses!),
     *    while routing Table B + eff_b by canonical lowercase intent word (hi/Hello/
     *    who/what/how/why/can/explain...) and anchoring Bank 2 topic_tok on canonical
     *    highest-IDF subject word. Makes "hi" == "Hi!" and "hello" == "Hello!" identical
     *    without scattering Turn-0 into 128x128 starved bucket pairs!
     *  - At Turn 1 (l1 == <|assistant|>): keeps Table B concentrated on <|assistant|>
     *    while feeding canonical intent into eff_c and canonical topic into topic_tok.
     */
    if (m->chat_v14) {
        if ((int)l0 == cfg->asst_id) {
            if (tc->prev_turn_role == CHAT_ROLE_THOUGHT) {
                st->eff_b = (uint16_t)cfg->thought_id;
                st->eff_c = (tc->sal_lag0 != rst) ? tc->sal_lag0 : l2;
                st->b0 = (int)m->tok_bucket[cfg->thought_id];
                st->b1 = (int)m->tok_bucket[st->eff_c];
                st->b_lf = (int)m->tok_leaf_bucket[l0];
            } else {
                uint16_t u_int  = (tc->user_intent_canon != rst) ? tc->user_intent_canon : (uint16_t)cfg->user_id;
                uint16_t u_top  = (tc->user_top_canon    != rst) ? tc->user_top_canon    : u_int;
                st->eff_b = u_int;
                st->eff_c = u_top;
                st->eff_d = (uint16_t)cfg->user_id;
                st->topic_tok = u_top;
                st->b0 = (int)m->tok_bucket[l0];
                st->b1 = (int)m->tok_bucket[u_int];
                st->b_lf = (int)m->tok_leaf_bucket[l0];
            }
            return;
        }
        if ((int)l1 == cfg->asst_id) {
            if (tc->prev_turn_role == CHAT_ROLE_THOUGHT) {
                st->eff_c = (uint16_t)cfg->thought_id;
                st->b0 = (int)m->tok_bucket[l0];
                st->b1 = (int)m->tok_bucket[cfg->thought_id];
                st->b_lf = (int)m->tok_leaf_bucket[l0];
            } else {
                uint16_t u_int = (tc->user_intent_canon != rst) ? tc->user_intent_canon : (uint16_t)cfg->user_id;
                uint16_t u_top = (tc->user_top_canon    != rst) ? tc->user_top_canon    : u_int;
                st->eff_c = u_int;
                st->eff_d = u_top;
                st->topic_tok = u_top;
                st->b0 = (int)m->tok_bucket[l0];
                st->b1 = (int)m->tok_bucket[l1];
                st->b_lf = (int)m->tok_leaf_bucket[l0];
            }
            return;
        }
    }

    /* v12.2 / v13 Clean Low-Entropy Turn-Provenance Routing (legacy compatibility) */
    if ((int)l0 == cfg->asst_id) {
        if (tc->prev_turn_role == CHAT_ROLE_THOUGHT) {
            st->eff_b = (uint16_t)cfg->thought_id;
            st->eff_c = (tc->sal_lag0 != rst) ? tc->sal_lag0 : l2;
            st->b0 = (int)m->tok_bucket[cfg->thought_id];
            st->b1 = (int)m->tok_bucket[st->eff_c];
        } else {
            st->eff_b = (uint16_t)cfg->user_id;
            st->eff_c = l2;
            st->b0 = (int)m->tok_bucket[l0];
            st->b1 = (int)m->tok_bucket[l2];
        }
        st->b_lf = (int)m->tok_leaf_bucket[l0];
    } else if ((int)l0 == cfg->thought_id) {
        st->eff_b = (uint16_t)cfg->user_id;
        st->eff_c = l2;
        st->b0 = (int)m->tok_bucket[l0];
        st->b1 = (int)m->tok_bucket[l2];
        st->b_lf = (int)m->tok_leaf_bucket[l0];
    } else if ((int)l1 == cfg->asst_id) {
        int from_th = (tc->prev_turn_role == CHAT_ROLE_THOUGHT);
        st->eff_c = from_th ? (uint16_t)cfg->thought_id : (uint16_t)cfg->user_id;
        st->b0 = (int)m->tok_bucket[l0];
        st->b1 = from_th ? (int)m->tok_bucket[cfg->thought_id] : (int)m->tok_bucket[l1];
        st->b_lf = (int)m->tok_leaf_bucket[l0];
    } else if ((int)l1 == cfg->thought_id) {
        st->eff_c = (uint16_t)cfg->user_id;
        st->b0 = (int)m->tok_bucket[l0];
        st->b1 = (int)m->tok_bucket[l1];
        st->b_lf = (int)m->tok_leaf_bucket[l0];
    } else {
        st->b0 = (int)m->tok_bucket[l0];
        st->b1 = (int)m->tok_bucket[l1];
        st->b_lf = (int)m->tok_leaf_bucket[l0];
    }
}

static inline void pkw_lookup_ctx(
    const ThreadCtx *tc,
    const HDModel *m,
    const Config *cfg,
    const MorphTable *mt,
    int cand[PKW_HEADS],
    int *out_cb
) {
    for (int h = 0; h < PKW_HEADS; h++) cand[h] = -1;
    if (tc->chat_role == CHAT_ROLE_NONE) {
        *out_cb = 7;
        return;
    }
    uint16_t rst = (uint16_t)(cfg->eos_id >= 0 ? cfg->eos_id : 0);
    uint16_t l0 = tc->tok_lag0;

    int after_cue = 0;
    if (mt) {
        if ((mt->sp[SP_A] >= 0 && (int)l0 == mt->sp[SP_A]) ||
            (mt->sp[SP_AN] >= 0 && (int)l0 == mt->sp[SP_AN]) ||
            (mt->sp[SP_THE] >= 0 && (int)l0 == mt->sp[SP_THE]) ||
            (mt->sp[SP_THE_CAP] >= 0 && (int)l0 == mt->sp[SP_THE_CAP]) ||
            (mt->sp[SP_TO] >= 0 && (int)l0 == mt->sp[SP_TO]) ||
            (mt->sp[SP_WITH] >= 0 && (int)l0 == mt->sp[SP_WITH]) ||
            (mt->sp[SP_NAMED] >= 0 && (int)l0 == mt->sp[SP_NAMED]) ||
            (mt->sp[SP_CALLED] >= 0 && (int)l0 == mt->sp[SP_CALLED])) {
            after_cue = 1;
        } else if ((int)l0 >= 263 && m->tok_rank[l0] >= 4U && m->tok_rank[l0] <= 36U &&
                   !(mt->flags[l0] & TF_PUNCT)) {
            after_cue = 1;
        }
    }

    /* Domain-isolated cb 0..7 so synthetic <|user|> entity repeats never bleed into edu/story */
    int cb = 7;
    if (tc->chat_role == CHAT_ROLE_ASST) {
        if (tc->prev_turn_role == CHAT_ROLE_THOUGHT) cb = 3;
        else if (tc->turn_toks < 4U)                 cb = 0;
        else if (after_cue)                          cb = 1;
        else                                         cb = 2;
    } else if (tc->chat_role == CHAT_ROLE_THOUGHT) {
        cb = 4;
    } else if (tc->chat_role == CHAT_ROLE_USER) {
        cb = 5;
    } else {
        cb = after_cue ? 6 : 7;
    }
    *out_cb = cb;

    int n = (int)tc->pkw_n;
    if (n <= 0) return;

    /* 6 strictly disjoint heads (zero duplicate-counting!) */
    if (tc->chat_role == CHAT_ROLE_ASST) {
        int nu = 0;
        int first_used = -1;
        for (int i = 0; i < n; i++) {
            if (!tc->pkw_used[i]) {
                if (nu < 4) cand[nu++] = (int)tc->pkw_tok[i];
            } else if (first_used < 0) {
                first_used = (int)tc->pkw_tok[i];
            }
        }
        cand[4] = first_used;
    } else {
        for (int h = 0; h < 5 && h < n; h++) cand[h] = (int)tc->pkw_tok[h];
    }

    /* Head 5: Prompt bigram continuation after a matched prompt keyword (else unused slot 5) */
    int matched_next = -1;
    for (int i = 0; i < n; i++) {
        if (tc->pkw_tok[i] == l0 && tc->pkw_next[i] != rst) {
            matched_next = (int)tc->pkw_next[i];
            break;
        }
    }
    if (matched_next >= 0) cand[5] = matched_next;
    else if (n > 5)        cand[5] = (int)tc->pkw_tok[5];
}

static inline int chat_l1_node_vv(
    const HDModel *m,
    const DynTree *tr,
    const Config *cfg,
    const ChatStep *st,
    int node,
    int d
) {
    int band = (int)tr->node_band[node];
    int slot_b = (int)tr->node_band_slot[node];
    int vv = 0;

    if (band == 3) {
        int vote = sum_leaf_vote(&m->leaf_pool, st->b_lf, slot_b, st->fired_lf, st->nf_lf);
        int vv_c = scale_vote(vote, st->nf_lf, cfg->leaf_vmul, cfg->leaf_vreg, THRESH_T);
        vv = vv_c + (int)m->leaf_pool.leaf_bias[slot_b];
    } else {
        int is_c = (band != 2);
        int nfa = is_c ? st->nf_a : st->nff_a;
        int vote = sum_pool_vote_d08(&m->table_a, st->b0, band, slot_b, st->fired_a, nfa);
        int nf_tot = nfa;
        if (m->dual_key) {
            int nfb = is_c ? st->nf_b : st->nff_b;
            vote += sum_pool_vote_d08(&m->table_b, st->b1, band, slot_b, st->fired_b, nfb);
            nf_tot += nfb;
        }
        int vmul_d = (band == 0) ? cfg->vmul_top : ((band == 1) ? cfg->vmul : cfg->vmul_fine);
        int vreg_d = (band == 0) ? cfg->vreg_top : ((band == 1) ? cfg->vreg : cfg->vreg_fine);
        vv = scale_vote(vote, nf_tot, vmul_d, vreg_d, THRESH_T);

        /* Additive damped always-on shared base trunk */
        if (m->shared_trunk) {
            int nftr = is_c ? st->nf_tr : st->nff_tr;
            if (nftr > 0) {
                int v_tr = sum_pool_vote_d08(&m->trunk, 0, band, slot_b, st->fired_tr, nftr);
                int vm_tr = (band == 0) ? cfg->trunk_vmul_t : ((band == 1) ? cfg->trunk_vmul_m : cfg->trunk_vmul_f);
                int vr_tr = (band == 2) ? cfg->trunk_vreg_f : cfg->trunk_vreg_m;
                vv += scale_vote(v_tr, nftr, vm_tr, vr_tr, cfg->trunk_max_vv);
            }
        }
    }

    /* 4-head subtree-gated induction */
    if (m->induct) {
        int D_tree = tr->depth;
        for (int h = 0; h < IND_HEADS; h++) {
            int vc = st->ind_cand[h];
            if (vc >= 0 && (int)tr->path_nodes[(size_t)vc * (size_t)D_tree + (size_t)d] == node) {
                int w = (int)m->wh[h][d];
                vv += tr->path_bits[(size_t)vc * (size_t)D_tree + (size_t)d] ? w : -w;
            }
        }
    }
    if (vv < -THRESH_T) vv = -THRESH_T;
    if (vv >  THRESH_T) vv =  THRESH_T;
    return vv;
}

static inline int chat_add_bb_l2_vv(
    const HDModel *m,
    const DynTree *tr,
    const Config *cfg,
    const ChatStep *st,
    int node,
    int d,
    int vv_l1
) {
    int vv = vv_l1;
    int D_tree = tr->depth;

    /* Dynamic StreamEntityBB subtree-gated pointers (all depths d0..D-1) */
    if (m->bb_native) {
        int vv_bb = 0;
        int cb = st->bbq.ctx_bucket;
        for (int h = 0; h < DBB_HEADS; h++) {
            int vc = st->bbq.cand[h];
            if (vc >= 0 && (int)tr->path_nodes[(size_t)vc * (size_t)D_tree + (size_t)d] == node) {
                int w = (int)m->bb_wh[h][cb][d];
                vv_bb += tr->path_bits[(size_t)vc * (size_t)D_tree + (size_t)d] ? w : -w;
            }
        }
        if (vv_bb < -cfg->bb_max_vv) vv_bb = -cfg->bb_max_vv;
        if (vv_bb >  cfg->bb_max_vv) vv_bb =  cfg->bb_max_vv;
        vv += vv_bb;
    }

    /* v12 Prompt-Keyword Copy & Relevance subtree-gated pointers (all depths d0..D-1) */
    if (m->prompt_bank) {
        int vv_pk = 0;
        int cb = st->pkw_cb;
        for (int h = 0; h < PKW_HEADS; h++) {
            int vc = st->pkw_cand[h];
            if (vc >= 0 && (int)tr->path_nodes[(size_t)vc * (size_t)D_tree + (size_t)d] == node) {
                int w = (int)m->pkw_wh[h][cb][d];
                if (w > 0) vv_pk += tr->path_bits[(size_t)vc * (size_t)D_tree + (size_t)d] ? w : -w;
            }
        }
        if (vv_pk < -cfg->pkw_max_vv) vv_pk = -cfg->pkw_max_vv;
        if (vv_pk >  cfg->pkw_max_vv) vv_pk =  cfg->pkw_max_vv;
        vv += vv_pk;
    }

    /* v12.2 Sparse Keyword Tsetlin Layers (w_topic d0..8 + w_turn0 d0..6) */
    if (m->topic_clauses && st->n_kw_act > 0 && d < 9) {
        int slot = tree_d08_slot(tr, node);
        int v_top = sum_topic_row_vote(m->w_topic, TOPIC_ROW_BYTES, slot, st->kw_act, st->n_kw_act);
        vv += scale_vote(v_top, st->n_kw_act, cfg->topic_vmul, cfg->topic_vreg, cfg->topic_max_vv);
        if (st->is_user_turn0 && d < 7) {
            int v_t0 = sum_topic_row_vote(m->w_turn0, TURN0_ROW_BYTES, slot, st->kw_act, st->n_kw_act);
            vv += scale_vote(v_t0, st->n_kw_act, cfg->turn0_vmul, cfg->turn0_vreg, cfg->turn0_max_vv);
        }
    }

    /* Layer 2 Crisp Critic additive residual (d0..8) */
    if (m->use_l2 && d < 9) {
        int band = (int)tr->node_band[node];
        int slot_b = (int)tr->node_band_slot[node];
        int nfu = (band != 2) ? st->nf_l2 : st->nff_l2;
        if (nfu > 0) {
            int v2 = sum_pool_vote_d08(&m->layer2, 0, band, slot_b, st->fired_l2, nfu);
            int vm2 = (band == 0) ? cfg->l2_vmul_t : ((band == 1) ? cfg->l2_vmul_m : cfg->l2_vmul_f);
            int vr2 = (band == 2) ? cfg->l2_vreg_f : cfg->l2_vreg_m;
            vv += scale_vote(v2, nfu, vm2, vr2, cfg->l2_max_vv);
        }
    }

    /* v14b Bit-Packed POPCNT Associative Memory subtree-gated pointers (0 overhead in v14a!) */
    if (st->assoc_n > 0) {
        int vv_as = 0;
        for (int h = 0; h < st->assoc_n; h++) {
            int vc = st->assoc_cand[h];
            if (vc >= 0 && (int)tr->path_nodes[(size_t)vc * (size_t)D_tree + (size_t)d] == node) {
                int w = st->assoc_wt[h];
                vv_as += tr->path_bits[(size_t)vc * (size_t)D_tree + (size_t)d] ? w : -w;
            }
        }
        if (vv_as < -96) vv_as = -96;
        if (vv_as >  96) vv_as =  96;
        vv += vv_as;
    }

    if (vv < -THRESH_T) vv = -THRESH_T;
    if (vv >  THRESH_T) vv =  THRESH_T;
    return vv;
}

static inline void chat_assoc_match(
    const ThreadCtx *tc,
    const Config *cfg,
    ChatStep *st
) {
    st->assoc_n = 0;
    if (!tc->assoc.active || tc->assoc.n_hits == 0U || tc->chat_role != CHAT_ROLE_ASST) return;

    int nh = (int)tc->assoc.n_hits;
    if (nh > ASSOC_TOPK) nh = ASSOC_TOPK;
    int bmax = (int)tc->assoc.boost_max;
    if (bmax <= 0) bmax = 36;

    uint16_t l0 = tc->tok_lag0, l1 = tc->tok_lag1, l2 = tc->tok_lag2;
    int ttok = (int)tc->turn_toks;

    for (int k = 0; k < nh; k++) {
        int hlen = (int)tc->assoc.hit_len[k];
        if (hlen <= 0) continue;
        int sim = (int)tc->assoc.hit_sim[k];
        int base_w = (bmax * sim) / 255;
        if (base_w <= 2) continue;

        int cand = -1;
        int wt = 0;
        if (ttok == 0) {
            cand = (int)tc->assoc.hit_toks[k][0];
            wt = base_w;
        } else {
            /* Longest exact suffix match (exact prefix -> 3-gram -> 2-gram -> 1-gram at ttok<=2) */
            const uint16_t *ht = tc->assoc.hit_toks[k];
            int best_ord = 0;
            int best_pref = 0;
            for (int j = 0; j < hlen; j++) {
                if (ht[j] != l0) continue;
                int ord = 1;
                if (ttok >= 2 && j >= 1 && ht[j - 1] == l1) {
                    ord = 2;
                    if (ttok >= 3 && j >= 2 && ht[j - 2] == l2) ord = 3;
                }
                if (ord == 1 && ttok > 2) continue;
                int is_pref = (j == ttok - 1) ? 1 : 0;
                if (ord > best_ord || (ord == best_ord && is_pref >= best_pref)) {
                    best_ord = ord;
                    best_pref = is_pref;
                    if (j + 1 < hlen) {
                        cand = (int)ht[j + 1];
                    } else if ((ord >= 2 || (is_pref && ttok == hlen)) && (tc->assoc.is_learned || k == 0)) {
                        cand = cfg->end_id;
                    }
                }
            }
            if (cand >= 0) {
                if (best_ord >= 3 || (best_pref && best_ord >= 2)) wt = base_w;
                else if (best_pref && ttok == 1)                   wt = (base_w * 7) >> 3;
                else if (best_ord == 2)                            wt = (base_w * 3) >> 2;
                else                                               wt = base_w >> 1;
            }
        }

        if (cand >= 0 && wt > 0) {
            int found = 0;
            for (int i = 0; i < st->assoc_n; i++) {
                if (st->assoc_cand[i] == cand) {
                    if (wt > st->assoc_wt[i]) st->assoc_wt[i] = wt;
                    found = 1;
                    break;
                }
            }
            if (!found && st->assoc_n < ASSOC_HEADS) {
                st->assoc_cand[st->assoc_n] = cand;
                st->assoc_wt[st->assoc_n]   = wt;
                st->assoc_n++;
            }
        }
    }
}

static inline int chat_full_node_vv(
    const HDModel *m,
    const DynTree *tr,
    const Config *cfg,
    const ChatStep *st,
    int node,
    int d
) {
    int vv_l1 = chat_l1_node_vv(m, tr, cfg, st, node, d);
    return chat_add_bb_l2_vv(m, tr, cfg, st, node, d, vv_l1);
}

static inline void chat_eval_step(
    const HDModel *m,
    const DynTree *tr,
    const Config *cfg,
    const MorphTable *mt,
    ThreadCtx *tc,
    ChatStep *st
) {
    const uint16_t *sig_lut = chat_get_sig_lut(cfg->sig_mode);

    chat_resolve_routing(m, cfg, mt, tc, st);
    chat_assoc_match(tc, cfg, st);

    st->n_kw_act = 0;
    st->is_user_turn0 = (tc->chat_role == CHAT_ROLE_ASST &&
                         tc->prev_turn_role == CHAT_ROLE_USER &&
                         tc->turn_toks < 4U) ? 1 : 0;
    if (m->topic_clauses) {
        uint16_t rst = (uint16_t)(cfg->eos_id >= 0 ? cfg->eos_id : 0);
        int nk = 0;
        int np = (int)tc->pkw_n;
        for (int i = 0; i < np && nk < PKW_SLOTS; i++) {
            uint16_t tk = tc->pkw_tok[i];
            if (tk != rst && (int)tk < m->vocab_size) st->kw_act[nk++] = tk;
        }
        if (tc->chat_role == CHAT_ROLE_ASST && tc->prev_turn_role == CHAT_ROLE_USER &&
            tc->user_intent_tok != rst && (int)tc->user_intent_tok < m->vocab_size) {
            int dup = 0;
            for (int i = 0; i < nk; i++) {
                if (st->kw_act[i] == tc->user_intent_tok) { dup = 1; break; }
            }
            if (!dup && nk < MAX_KW_ACT) st->kw_act[nk++] = tc->user_intent_tok;
        }
        st->n_kw_act = nk;
    }

    const uint8_t *ch_a = m->hv_bit0 + (size_t)st->eff_a * ROW_STRIDE;
    const uint8_t *ch_b = m->hv_bit0 + (size_t)st->eff_b * ROW_STRIDE + 1;
    const uint8_t *ch_c = m->hv_bit0 + (size_t)st->eff_c * ROW_STRIDE + 2;
    const uint8_t *ch_d = m->hv_bit0 + (size_t)st->eff_d * ROW_STRIDE + 3;
    const uint8_t *ch_s = tc->x_slow;
    const uint8_t *ch_t = m->hv_bit0 + (size_t)st->topic_tok * ROW_STRIDE + 4;

    /* 1. Evaluate L1 routed MoE + Shared Trunk + Factored Leaf Pool */
    eval_pool_bucket(&m->table_a, st->b0, ch_a, ch_b, ch_c, ch_d, ch_s, ch_t,
                     st->fired_a, &st->nf_a, &st->nff_a, st->nfb_a);
    st->nf_b = st->nff_b = 0; st->nfb_b[0] = st->nfb_b[1] = st->nfb_b[2] = 0;
    if (m->dual_key) {
        eval_pool_bucket(&m->table_b, st->b1, ch_a, ch_b, ch_c, ch_d, ch_s, ch_t,
                         st->fired_b, &st->nf_b, &st->nff_b, st->nfb_b);
    }
    st->nf_tr = st->nff_tr = 0; st->nfb_tr[0] = st->nfb_tr[1] = st->nfb_tr[2] = 0;
    if (m->shared_trunk) {
        eval_pool_bucket(&m->trunk, 0, ch_a, ch_b, ch_c, ch_d, ch_s, ch_t,
                         st->fired_tr, &st->nf_tr, &st->nff_tr, st->nfb_tr);
    }
    st->nf_lf = st->nff_lf = 0; st->nfb_lf[0] = st->nfb_lf[1] = st->nfb_lf[2] = 0;
    if (m->has_leaf) {
        eval_pool_bucket(&m->leaf_pool, st->b_lf, ch_a, ch_b, ch_c, ch_d, ch_s, ch_t,
                         st->fired_lf, &st->nf_lf, &st->nff_lf, st->nfb_lf);
    }

    if (m->induct) ind_lookup_ctx(tc, m, st->ind_cand);
    else           st->ind_cand[0] = st->ind_cand[1] = st->ind_cand[2] = st->ind_cand[3] = -1;

    if (m->prompt_bank) pkw_lookup_ctx(tc, m, cfg, mt, st->pkw_cand, &st->pkw_cb);
    else { for (int h = 0; h < PKW_HEADS; h++) st->pkw_cand[h] = -1; st->pkw_cb = 0; }

    /* 2. Causal full-depth greedy L1 walk -> top-1 v_pred + thermometer bits */
    int node = 0;
    int D_tree = tr->depth;
    int min_abs_vv = THRESH_T;
    uint32_t therm_bits = 0U;
    for (int d = 0; d < D_tree; d++) {
        int vv = chat_l1_node_vv(m, tr, cfg, st, node, d);
        if (m->use_l2 && d < 9) {
            int q_w = (int)sig_lut[vv + 64];
            if (d < 7) {
                uint8_t b0 = (uint8_t)(q_w >= 819);
                uint8_t b1 = (uint8_t)(q_w >= 1638);
                uint8_t b2 = (uint8_t)(q_w >= 2458);
                uint8_t b3 = (uint8_t)(q_w >= 3277);
                tc->x_crisp[CRISP_THERM_OFF + 4 * d + 0] = b0;
                tc->x_crisp[CRISP_THERM_OFF + 4 * d + 1] = b1;
                tc->x_crisp[CRISP_THERM_OFF + 4 * d + 2] = b2;
                tc->x_crisp[CRISP_THERM_OFF + 4 * d + 3] = b3;
                therm_bits |= ((uint32_t)b0 << (4 * d + 0)) | ((uint32_t)b1 << (4 * d + 1))
                            | ((uint32_t)b2 << (4 * d + 2)) | ((uint32_t)b3 << (4 * d + 3));
                int av = (vv < 0) ? -vv : vv;
                if (av < min_abs_vv) min_abs_vv = av;
            } else if (d == 7) {
                uint8_t b7 = (uint8_t)(q_w >= 2048);
                tc->x_crisp[CRISP_THERM_OFF + 28] = b7;
                therm_bits |= ((uint32_t)b7 << 28);
            } else {
                uint8_t b8 = (uint8_t)(q_w >= 2048);
                tc->x_crisp[CRISP_THERM_OFF + 29] = b8;
                therm_bits |= ((uint32_t)b8 << 29);
            }
        }
        node = (vv >= 0) ? tr->child_r[node] : tr->child_l[node];
    }
    int v_pred = (node < 0) ? (-(node + 1)) : 0;
    if (v_pred < 0 || v_pred >= m->vocab_size) v_pred = 0;
    st->v_pred = v_pred;

    /* 3. Dynamic StreamEntityBB pointer query (causal, uses v_pred) */
    memset(&st->bbq, 0, sizeof(st->bbq));
    for (int h = 0; h < DBB_HEADS; h++) st->bbq.cand[h] = -1;
    if (m->bb_native && mt) {
        dbb_query(&tc->sbb, mt, tc->tok_lag0, v_pred, &st->bbq);
    }

    /* 4. Layer 2 Zero-Noise Crisp Features + W=512 POPCNT Retrieval + Eval */
    st->nf_l2 = st->nff_l2 = 0; st->nfb_l2[0] = st->nfb_l2[1] = st->nfb_l2[2] = 0;
    if (m->use_l2) {
        int nf_l1_tot = st->nf_a + st->nf_b + st->nf_tr;
        uint8_t m30 = (uint8_t)(min_abs_vv < 12);
        uint8_t m31 = (uint8_t)(nf_l1_tot >= 8);
        tc->x_crisp[CRISP_THERM_OFF + 30] = m30;
        tc->x_crisp[CRISP_THERM_OFF + 31] = m31;
        therm_bits |= ((uint32_t)m30 << 30) | ((uint32_t)m31 << 31);

        /* Sliding OR-Bloom eviction + insertion */
        int sp = tc->bloom_s_pos;
        for (int i = 0; i < (int)tc->bloom_s_len[sp]; i++) {
            uint16_t id = tc->bloom_s_ids[sp][i];
            if (--tc->bloom_s_cnt[id] == 0U) {
                tc->x_crisp[CRISP_BLOOM_S_OFF + id] = 0U;
                tc->bloom_s_bits[id >> 6] &= ~(1ULL << (id & 63));
                tc->bloom_s_ones--;
            }
        }
        int lp = tc->bloom_l_pos;
        for (int i = 0; i < (int)tc->bloom_l_len[lp]; i++) {
            uint16_t id = tc->bloom_l_ids[lp][i];
            if (--tc->bloom_l_cnt[id] == 0U) {
                tc->x_crisp[CRISP_BLOOM_L_OFF + id] = 0U;
                tc->bloom_l_ones--;
            }
        }

        int ns = 0, nl = 0;
        uint64_t q_cls_sig = 0ULL;
        const uint16_t *f_arr[3] = { st->fired_a, st->fired_b, st->fired_tr };
        const int f_cnt[3] = { st->nf_a, st->nf_b, st->nf_tr };
        const int f_bkt[3] = { st->b0, st->b1, 0 };
        for (int p = 0; p < 3; p++) {
            uint32_t psalt = (uint32_t)(p * 1000003U + (uint32_t)f_bkt[p] * 4099U);
            for (int i = 0; i < f_cnt[p] && ns < BLOOM_MAX_FIRES; i++) {
                uint32_t gid = psalt + (uint32_t)f_arr[p][i];
                uint32_t h1 = gid * 2654435761U;
                q_cls_sig |= (1ULL << (h1 >> 26));
                uint16_t id_s = (uint16_t)((h1 >> 24) & (CRISP_BLOOM_S_LEN - 1U));
                if (tc->bloom_s_cnt[id_s] == 0U) {
                    tc->x_crisp[CRISP_BLOOM_S_OFF + id_s] = 1U;
                    tc->bloom_s_bits[id_s >> 6] |= (1ULL << (id_s & 63));
                    tc->bloom_s_ones++;
                }
                tc->bloom_s_cnt[id_s]++;
                tc->bloom_s_ids[sp][ns++] = id_s;

                if (nl < BLOOM_MAX_FIRES) {
                    uint16_t id_l = (uint16_t)(((gid * 2246822519U) >> 23) & (CRISP_BLOOM_L_LEN - 1U));
                    if (tc->bloom_l_cnt[id_l] == 0U) {
                        tc->x_crisp[CRISP_BLOOM_L_OFF + id_l] = 1U;
                        tc->bloom_l_ones++;
                    }
                    tc->bloom_l_cnt[id_l]++;
                    tc->bloom_l_ids[lp][nl++] = id_l;
                }
            }
        }
        tc->bloom_s_len[sp] = (uint8_t)ns;
        tc->bloom_l_len[lp] = (uint8_t)nl;
        tc->bloom_s_pos = (sp + 1) & (BLOOM_WIN_S - 1);
        tc->bloom_l_pos = (lp + 1) & (BLOOM_WIN_L - 1);

        /* HV[v_pred] and HV[tok_lag0] */
        memcpy(tc->x_crisp + CRISP_PRED_OFF, m->hv_bit0 + (size_t)v_pred * ROW_STRIDE, CRISP_PRED_LEN);
        memcpy(tc->x_crisp + CRISP_LAG0_OFF, ch_a, CRISP_LAG0_LEN);

        /* W=512 POPCNT Conceptual Retrieval */
        uint64_t q_pred_sig = ((uint64_t)m->hv_lo32[v_pred] << 32) | (uint64_t)therm_bits;
        uint8_t q_cls_pop = (uint8_t)__builtin_popcountll(q_cls_sig);
        tc->cur_pred_sig = q_pred_sig;
        tc->cur_cls_sig  = q_cls_sig;
        tc->cur_cls_pop  = q_cls_pop;

        if (m->popcnt_ret) {
            uint32_t avail = tc->ret_total;
            if (avail > RET_MAX_WIN) avail = RET_MAX_WIN;
            int best_idx = -1, best_sc = 0, best_age = 0;
            int best_ep_idx = -1, best_ep_sc = 0;
            uint64_t qb0 = tc->bloom_s_bits[0], qb1 = tc->bloom_s_bits[1];
            uint64_t qb2 = tc->bloom_s_bits[2], qb3 = tc->bloom_s_bits[3];
            int qep_pop = tc->bloom_s_ones;

            for (uint32_t age = 1U; age <= avail; age++) {
                int idx = (tc->ret_pos - (int)age) & RET_WIN_MASK;
                int p_sim = 64 - __builtin_popcountll(q_pred_sig ^ tc->ret_pred_sig[idx]);
                int c_ov  = __builtin_popcountll(q_cls_sig & tc->ret_cls_sig[idx]);
                int sc = p_sim + (c_ov << 2);
                if (sc > best_sc) { best_sc = sc; best_idx = idx; best_age = (int)age; }
                if (age >= 8U && qep_pop > 0) {
                    int ep_ov = __builtin_popcountll(qb0 & tc->ret_ep_bloom[idx][0])
                              + __builtin_popcountll(qb1 & tc->ret_ep_bloom[idx][1])
                              + __builtin_popcountll(qb2 & tc->ret_ep_bloom[idx][2])
                              + __builtin_popcountll(qb3 & tc->ret_ep_bloom[idx][3]);
                    if (ep_ov > best_ep_sc) { best_ep_sc = ep_ov; best_ep_idx = idx; }
                }
            }
            if (best_idx >= 0 && best_sc >= 46) {
                uint16_t vr = tc->ret_tok[best_idx];
                memcpy(tc->x_crisp + CRISP_RET_TOK_OFF, m->hv_bit0 + (size_t)vr * ROW_STRIDE, CRISP_RET_TOK_LEN);
            } else {
                memset(tc->x_crisp + CRISP_RET_TOK_OFF, 0, CRISP_RET_TOK_LEN);
            }
            if (best_ep_idx >= 0 && best_ep_sc >= 4) {
                uint8_t *dst = tc->x_crisp + CRISP_RET_EP_OFF;
                for (int w = 0; w < 4; w++) {
                    uint64_t bits = tc->ret_ep_bloom[best_ep_idx][w];
                    for (int b = 0; b < 64; b++) dst[(w << 6) + b] = (uint8_t)((bits >> b) & 1ULL);
                }
            } else {
                memset(tc->x_crisp + CRISP_RET_EP_OFF, 0, CRISP_RET_EP_LEN);
            }
            uint8_t *rm = tc->x_crisp + CRISP_RET_META_OFF;
            memset(rm, 0, CRISP_RET_META_LEN);
            rm[0] = (uint8_t)(best_idx >= 0 && best_sc >= 46);
            rm[1] = (uint8_t)(best_sc >= 54);
            rm[2] = (uint8_t)(best_sc >= 62);
            rm[3] = (uint8_t)(best_sc >= 72);
            rm[4] = (uint8_t)(best_age > 0 && best_age <= 16);
            rm[5] = (uint8_t)(best_age > 16 && best_age <= 64);
            rm[6] = (uint8_t)(best_age > 64 && best_age <= 192);
            rm[7] = (uint8_t)(best_age > 192);
            rm[8] = (uint8_t)(best_ep_idx >= 0 && best_ep_sc >= 4);
            rm[9] = (uint8_t)(best_ep_sc >= 8);
            rm[10] = (uint8_t)(best_ep_sc >= 14);
            rm[11] = (uint8_t)(best_idx >= 0 && best_ep_idx >= 0 && tc->ret_tok[best_idx] == tc->ret_tok[best_ep_idx]);
            rm[12] = (uint8_t)(best_idx >= 0 && (int)tc->ret_tok[best_idx] == v_pred);
            rm[13] = (uint8_t)(avail >= 16U);
            rm[14] = (uint8_t)(avail >= 64U);
            rm[15] = (uint8_t)(avail >= 256U);
        }

        /* Live EntityBB + Chat-Role + Turn-Provenance Meta Bits (64 bits) + Entity/Topic HVs */
        uint8_t *bm = tc->x_crisp + CRISP_BB_META_OFF;
        memset(bm, 0, CRISP_BB_META_LEN);
        if (m->bb_native) {
            const DynEntityBB *bb = &tc->sbb;
            bm[0] = (uint8_t)(bb->n_named >= 1);
            bm[1] = (uint8_t)(bb->n_named >= 2);
            bm[2] = (uint8_t)(bb->n_role >= 1);
            bm[3] = (uint8_t)((bb->gender_mask & 3U) == 1U);
            bm[4] = (uint8_t)((bb->gender_mask & 3U) == 2U);
            bm[5] = (uint8_t)((bb->gender_mask & 4U) != 0U);
            bm[6] = (uint8_t)(st->bbq.cand[0] >= 0);
            bm[7] = (uint8_t)(st->bbq.vpred_ungr != 0);
            bm[8] = (uint8_t)(st->bbq.vpred_gclash != 0);
            bm[9 + (st->bbq.ctx_bucket & 7)] = 1U;
            bm[17] = (uint8_t)(bb->pos >= 16U);
            bm[18] = (uint8_t)(bb->pos >= 48U);
            bm[19] = (uint8_t)(bb->pos >= 128U);
            for (int h = 0; h < DBB_HEADS; h++) {
                bm[20 + h] = (uint8_t)(st->bbq.cand[h] >= 0);
                bm[27 + h] = (uint8_t)(st->bbq.cand[h] >= 0 && st->bbq.cand[h] == v_pred);
            }
            if (st->bbq.cand[1] >= 0)
                memcpy(tc->x_crisp + CRISP_BB_PRIM_OFF, m->hv_bit0 + (size_t)st->bbq.cand[1] * ROW_STRIDE, CRISP_BB_PRIM_LEN);
            else memset(tc->x_crisp + CRISP_BB_PRIM_OFF, 0, CRISP_BB_PRIM_LEN);
            int rec_t = (st->bbq.cand[0] >= 0) ? st->bbq.cand[0] : st->bbq.cand[2];
            if (rec_t >= 0)
                memcpy(tc->x_crisp + CRISP_BB_REC_OFF, m->hv_bit0 + (size_t)rec_t * ROW_STRIDE, CRISP_BB_REC_LEN);
            else memset(tc->x_crisp + CRISP_BB_REC_OFF, 0, CRISP_BB_REC_LEN);
            if (st->bbq.cand[4] >= 0)
                memcpy(tc->x_crisp + CRISP_BB_ROLE_OFF, m->hv_bit0 + (size_t)st->bbq.cand[4] * ROW_STRIDE, CRISP_BB_ROLE_LEN);
            else memset(tc->x_crisp + CRISP_BB_ROLE_OFF, 0, CRISP_BB_ROLE_LEN);
        }
        /* Chat-Role & v12 Turn-Provenance / PromptBank crisp bits [48..63] */
        bm[48] = (uint8_t)(tc->chat_role == CHAT_ROLE_USER);
        bm[49] = (uint8_t)(tc->chat_role == CHAT_ROLE_THOUGHT);
        bm[50] = (uint8_t)(tc->chat_role == CHAT_ROLE_ASST);
        bm[51] = (uint8_t)(tc->turn_toks >= 4U);
        bm[52] = (uint8_t)(tc->turn_toks >= 16U);
        bm[53] = (uint8_t)(tc->turn_toks >= 48U);
        bm[54] = tc->prev_is_nl;
        bm[55] = tc->prev_is_qmark;
        bm[56] = (uint8_t)(tc->prev_turn_role == CHAT_ROLE_THOUGHT);
        bm[57] = (uint8_t)(tc->prev_turn_role == CHAT_ROLE_USER);
        bm[58] = (uint8_t)(tc->turn_toks == 0U);
        bm[59] = (uint8_t)(tc->turn_toks >= 1U && tc->turn_toks <= 3U);
        bm[60] = (uint8_t)(tc->pkw_n >= 1U);
        bm[61] = (uint8_t)(tc->pkw_n >= 3U);
        bm[62] = (uint8_t)(st->pkw_cand[4] >= 0);
        {
            uint8_t vp_in_pkw = 0U;
            for (int i = 0; i < (int)tc->pkw_n; i++) {
                if ((int)tc->pkw_tok[i] == v_pred) { vp_in_pkw = 1U; break; }
            }
            bm[63] = vp_in_pkw;
        }
        /* Active crisp Topic HV (256 bits) */
        if (m->topic_route && (int)st->topic_tok != cfg->eos_id) {
            memcpy(tc->x_crisp + CRISP_TOPIC_OFF, m->hv_bit0 + (size_t)st->topic_tok * ROW_STRIDE, CRISP_TOPIC_LEN);
        } else {
            memset(tc->x_crisp + CRISP_TOPIC_OFF, 0, CRISP_TOPIC_LEN);
        }
        tc->x_crisp[CRISP_SENTINEL] = 0U;

        /* Evaluate Layer 2 crisp clauses (exact-AND tol=0) */
        eval_pool_bucket(&m->layer2, 0, tc->x_crisp, tc->x_crisp, tc->x_crisp, tc->x_crisp, tc->x_crisp, tc->x_crisp,
                         st->fired_l2, &st->nf_l2, &st->nff_l2, st->nfb_l2);
    }
}

/* ---------- Pure-Integer Inference / Generation Helpers (for alien_chat.c) ---------- */

static inline int chat_node_q(
    const HDModel *m, const DynTree *tr, const Config *cfg, const ChatStep *st, int node, int d
) {
    const uint16_t *sig_lut = chat_get_sig_lut(cfg->sig_mode);
    int vv = chat_full_node_vv(m, tr, cfg, st, node, d);
    return (int)sig_lut[vv + 64];
}

/* Exact Q12 cross-entropy NLL (bits/token * 4096) of candidate token tok under current ChatStep */
static inline uint64_t chat_token_nll_q32(
    const HDModel *m, const DynTree *tr, const Config *cfg, const ChatStep *st, uint16_t tok
) {
    const uint16_t *sig_lut = chat_get_sig_lut(cfg->sig_mode);
    int D_tree = tr->depth;
    const uint16_t *pn = tr->path_nodes + (size_t)tok * (size_t)D_tree;
    const uint8_t  *pb = tr->path_bits  + (size_t)tok * (size_t)D_tree;
    uint64_t loss = 0ULL;
    for (int d = 0; d < D_tree; d++) {
        int vv = chat_full_node_vv(m, tr, cfg, st, (int)pn[d], d);
        int q = (int)sig_lut[vv + 64];
        int pq = pb[d] ? q : (4096 - q);
        loss += (uint64_t)NLL_Q32_LUT[pq];
    }
    return loss;
}

static inline uint16_t chat_greedy_token(
    const HDModel *m, const DynTree *tr, const Config *cfg, const ChatStep *st, uint64_t *out_nll_q32
) {
    const uint16_t *sig_lut = chat_get_sig_lut(cfg->sig_mode);
    int node = 0;
    uint64_t nll = 0ULL;
    for (int d = 0; d < tr->depth; d++) {
        int vv = chat_full_node_vv(m, tr, cfg, st, node, d);
        int q = (int)sig_lut[vv + 64];
        int bit = (vv >= 0) ? 1 : 0;
        int pq = bit ? q : (4096 - q);
        nll += (uint64_t)NLL_Q32_LUT[pq];
        node = bit ? tr->child_r[node] : tr->child_l[node];
    }
    if (out_nll_q32) *out_nll_q32 = nll;
    int tok = (node < 0) ? (-(node + 1)) : 0;
    return (uint16_t)((tok >= 0 && tok < m->vocab_size) ? tok : 0);
}

/*
 * Pure-integer temperature-scaled ancestral tree sampling (0 FP):
 * inv_temp_q4 = 16 -> T=1.0; 20 -> T=0.8 (sharper); 24 -> T=0.67; 32 -> T=0.5.
 * min_q_clip prevents extreme low-probability garbage branches (e.g., min_q_clip=160 ~ 4%).
 */
static inline uint16_t chat_sample_token(
    const HDModel *m, const DynTree *tr, const Config *cfg, const ChatStep *st,
    int inv_temp_q4, int min_q_clip, uint64_t *rng, uint64_t *out_nll_q32
) {
    const uint16_t *sig_lut = chat_get_sig_lut(cfg->sig_mode);
    int node = 0;
    uint64_t nll = 0ULL;
    for (int d = 0; d < tr->depth; d++) {
        int vv = chat_full_node_vv(m, tr, cfg, st, node, d);
        int q_true = (int)sig_lut[vv + 64];

        /* Temperature-scaled vote in pure integer */
        int vv_t = (vv * inv_temp_q4) >> 4;
        if (vv_t < -64) vv_t = -64;
        if (vv_t >  64) vv_t =  64;
        int q_samp = (int)sig_lut[vv_t + 64];
        if (min_q_clip > 0) {
            if (q_samp < min_q_clip) q_samp = 0;
            else if (q_samp > 4096 - min_q_clip) q_samp = 4096;
        }
        int r = (int)(xorshift64star(rng) & 4095ULL);
        int bit = (r < q_samp) ? 1 : 0;
        int pq = bit ? q_true : (4096 - q_true);
        nll += (uint64_t)NLL_Q32_LUT[pq];
        node = bit ? tr->child_r[node] : tr->child_l[node];
    }
    if (out_nll_q32) *out_nll_q32 = nll;
    int tok = (node < 0) ? (-(node + 1)) : 0;
    return (uint16_t)((tok >= 0 && tok < m->vocab_size) ? tok : 0);
}

/*
 * Exact Pure-Integer Top-K Tree Beam Search over all V=8192 leaves (0 FP):
 * Tracks exact Q32 NLL (ascending) and Q32 probability mass p = (p * pq) >> 12
 * down all tree depths, returning the true top-K tokens sorted by highest P(v).
 * Eliminates the depth-by-depth greedy/ancestral trap into rare-subword subtrees.
 */
#define BEAM_MAX_K 24

static inline int chat_topk_beam(
    const HDModel *m, const DynTree *tr, const Config *cfg, const ChatStep *st,
    int K, uint16_t *out_tok, uint64_t *out_nll, uint64_t *out_prob
) {
    if (K < 1) K = 1;
    if (K > BEAM_MAX_K) K = BEAM_MAX_K;
    const uint16_t *sig_lut = chat_get_sig_lut(cfg->sig_mode);

    int32_t  cur_nd[BEAM_MAX_K];
    uint64_t cur_nll[BEAM_MAX_K];
    uint64_t cur_pr[BEAM_MAX_K];
    int cur_n = 1;
    cur_nd[0]  = 0;
    cur_nll[0] = 0ULL;
    cur_pr[0]  = (1ULL << 32);

    int32_t  nxt_nd[BEAM_MAX_K * 2];
    uint64_t nxt_nll[BEAM_MAX_K * 2];
    uint64_t nxt_pr[BEAM_MAX_K * 2];

    int D_tree = tr->depth;
    for (int d = 0; d < D_tree; d++) {
        int nn = 0;
        for (int i = 0; i < cur_n; i++) {
            int nd = cur_nd[i];
            if (nd < 0) {
                nxt_nd[nn]  = nd;
                nxt_nll[nn] = cur_nll[i];
                nxt_pr[nn]  = cur_pr[i];
                nn++;
                continue;
            }
            int vv = chat_full_node_vv(m, tr, cfg, st, nd, d);
            int q = (int)sig_lut[vv + 64];
            int pql = 4096 - q;
            int pqr = q;

            nxt_nd[nn]  = tr->child_l[nd];
            nxt_nll[nn] = cur_nll[i] + (uint64_t)NLL_Q32_LUT[pql];
            nxt_pr[nn]  = (cur_pr[i] * (uint64_t)pql) >> 12;
            nn++;

            nxt_nd[nn]  = tr->child_r[nd];
            nxt_nll[nn] = cur_nll[i] + (uint64_t)NLL_Q32_LUT[pqr];
            nxt_pr[nn]  = (cur_pr[i] * (uint64_t)pqr) >> 12;
            nn++;
        }
        /* Partial selection sort of smallest K NLLs (highest exact probabilities) */
        int keep = (nn < K) ? nn : K;
        for (int a = 0; a < keep; a++) {
            int best = a;
            uint64_t bn = nxt_nll[a];
            for (int b = a + 1; b < nn; b++) {
                if (nxt_nll[b] < bn) { bn = nxt_nll[b]; best = b; }
            }
            if (best != a) {
                int32_t  tn = nxt_nd[a];  nxt_nd[a]  = nxt_nd[best];  nxt_nd[best]  = tn;
                uint64_t tl = nxt_nll[a]; nxt_nll[a] = nxt_nll[best]; nxt_nll[best] = tl;
                uint64_t tp = nxt_pr[a];  nxt_pr[a]  = nxt_pr[best];  nxt_pr[best]  = tp;
            }
            cur_nd[a]  = nxt_nd[a];
            cur_nll[a] = nxt_nll[a];
            cur_pr[a]  = nxt_pr[a];
        }
        cur_n = keep;
    }

    int out_n = 0;
    for (int i = 0; i < cur_n; i++) {
        int tok = (cur_nd[i] < 0) ? (-(cur_nd[i] + 1)) : 0;
        if (tok < 0 || tok >= m->vocab_size) tok = 0;
        out_tok[out_n]  = (uint16_t)tok;
        out_nll[out_n]  = cur_nll[i];
        out_prob[out_n] = cur_pr[i];
        out_n++;
    }
    return out_n;
}

static inline uint16_t chat_beam_greedy_token(
    const HDModel *m, const DynTree *tr, const Config *cfg, const ChatStep *st,
    int beam_k, uint64_t *out_nll_q32
) {
    uint16_t toks[BEAM_MAX_K];
    uint64_t nlls[BEAM_MAX_K], probs[BEAM_MAX_K];
    int n = chat_topk_beam(m, tr, cfg, st, beam_k, toks, nlls, probs);
    if (n <= 0) { if (out_nll_q32) *out_nll_q32 = 0ULL; return 0U; }
    if (out_nll_q32) *out_nll_q32 = nlls[0];
    return toks[0];
}

/*
 * Pure-integer Top-K + Min-P sampling over exact Q32 beam probabilities (0 FP):
 *  - minp_sh = 4 keeps tokens with P(v) >= P_max / 16 (min-p = 0.0625).
 *  - sharp_sq = 1 squares probabilities (exact T = 0.5); 0 uses raw P (T = 1.0).
 */
static inline uint16_t chat_beam_sample_token(
    const HDModel *m, const DynTree *tr, const Config *cfg, const ChatStep *st,
    int beam_k, int minp_sh, int sharp_sq, uint64_t *rng, uint64_t *out_nll_q32
) {
    uint16_t toks[BEAM_MAX_K];
    uint64_t nlls[BEAM_MAX_K], probs[BEAM_MAX_K];
    int n = chat_topk_beam(m, tr, cfg, st, beam_k, toks, nlls, probs);
    if (n <= 0) { if (out_nll_q32) *out_nll_q32 = 0ULL; return 0U; }

    uint64_t p_thresh = (minp_sh > 0) ? (probs[0] >> minp_sh) : 0ULL;
    uint64_t w[BEAM_MAX_K];
    uint64_t sum_w = 0ULL;
    int k_use = 0;
    for (int i = 0; i < n; i++) {
        if (i > 0 && probs[i] < p_thresh) break;
        uint64_t p = probs[i];
        uint64_t wi;
        if (sharp_sq) {
            uint64_t ps = p >> 1;
            wi = (ps * ps) >> 30;
        } else {
            wi = p;
        }
        if (wi == 0ULL) wi = 1ULL;
        w[k_use++] = wi;
        sum_w += wi;
    }
    if (k_use <= 1 || sum_w == 0ULL) {
        if (out_nll_q32) *out_nll_q32 = nlls[0];
        return toks[0];
    }
    uint64_t r = xorshift64star(rng) % sum_w;
    uint64_t acc = 0ULL;
    int pick = 0;
    for (int i = 0; i < k_use; i++) {
        acc += w[i];
        if (r < acc) { pick = i; break; }
    }
    if (out_nll_q32) *out_nll_q32 = nlls[pick];
    return toks[pick];
}

/* ---------- Pure-Integer Tsetlin TA Updates (Exact v9 Branchless Rule) ---------- */

static inline uint32_t rand_mask16_pow2(uint64_t *rng, int k) {
    if (k <= 0) return 0xFFFFU;
    uint64_t r = xorshift64star(rng);
    if (k == 1) return (uint32_t)(r & 0xFFFFU);
    if (k == 2) return (uint32_t)(r & (r >> 16) & 0xFFFFU);
    if (k == 3) return (uint32_t)(r & (r >> 16) & (r >> 32) & 0xFFFFU);
    uint32_t m = (uint32_t)(r & (r >> 16) & (r >> 32) & (r >> 48) & 0xFFFFU);
    if (k == 4) return m;
    int rem = k - 4;
    while (rem >= 4 && m) {
        uint64_t r2 = xorshift64star(rng);
        m &= (uint32_t)(r2 & (r2 >> 16) & (r2 >> 32) & (r2 >> 48) & 0xFFFFU);
        rem -= 4;
    }
    if (rem > 0 && m) {
        uint64_t r2 = xorshift64star(rng);
        for (int i = 0; i < rem; i++) m &= (uint32_t)((r2 >> (i * 16)) & 0xFFFFU);
    }
    return m;
}

static inline uint16_t apply_ta_delta16(int8_t * __restrict ta, uint32_t inc_m, uint32_t dec_m) {
    uint8_t ib[16], db[16];
    chat_unpack16_to_bytes(inc_m, ib);
    chat_unpack16_to_bytes(dec_m, db);
    uint16_t new_inc = 0U;
    for (int l = 0; l < 16; l++) {
        int s = (int)ta[l] + (int)ib[l] - (int)db[l];
        if (s >  127) s =  127;
        if (s < -127) s = -127;
        ta[l] = (int8_t)s;
        new_inc |= (uint16_t)((((uint32_t)(~s)) >> 31) << l);
    }
    return new_inc;
}

static inline void ta_type1(PoolTable *pt, size_t gid, uint32_t cbits, uint64_t *rng) {
    uint32_t ip = (uint32_t)pt->inc_pos[gid];
    uint32_t in = (uint32_t)pt->inc_neg[gid];
    uint32_t cm = (uint32_t)pt->crisp_mask[gid];
    uint32_t sm = (~cm) & 0xFFFFU;

    uint32_t m_mem = cm ? (cm & rand_mask16_pow2(rng, pt->k_mem_hi)) : 0U;
    uint32_t m_fgt = cm ? (cm & rand_mask16_pow2(rng, pt->k_fgt_hi)) : 0U;
    if (sm) {
        m_mem |= sm & rand_mask16_pow2(rng, pt->k_mem_lo);
        m_fgt |= sm & rand_mask16_pow2(rng, pt->k_fgt_lo);
    }

    uint64_t rr = xorshift64star(rng);
    uint32_t m_ret = (uint32_t)((rr | (rr >> 16)) & 0xFFFFU);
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
    int knf = pt->k_nf[pt->clause_bank[gid]];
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

/* ---------- Two-Phase Deterministic Multi-Core Bucket-Sharded Training ---------- */

typedef struct {
    uint16_t bucket;
    uint16_t tgt;
    uint16_t n_fired;
    uint16_t n_fired_fine;
    uint16_t nf_bk[3];
    uint16_t p_upd[9];
    uint32_t fire_off;
    uint64_t ev_rng;
} L1Event;

typedef struct {
    uint16_t bucket;
    uint16_t tgt;
    uint16_t n_fired;
    uint16_t nf_bk[3];
    uint16_t p_upd[MAX_LEAF_DEPTHS];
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

static void l1q_init(L1Queue *q, int cap_ev) {
    q->cap_ev   = cap_ev;
    q->cap_fire = (uint32_t)cap_ev * MAX_EV_FIRES;
    q->ev         = (L1Event  *)chat_alloc_aligned_zero(64, (size_t)cap_ev * sizeof(L1Event));
    q->fire_c     = (uint16_t *)calloc((size_t)q->cap_fire, sizeof(uint16_t));
    q->fire_cbits = (uint16_t *)calloc((size_t)q->cap_fire, sizeof(uint16_t));
    q->n_ev = 0; q->n_fire = 0U;
}

static inline void l1q_ensure_fire(L1Queue *q, uint32_t add) {
    if (q->n_fire + add <= q->cap_fire) return;
    uint32_t ncap = q->cap_fire ? q->cap_fire : 1024U;
    while (ncap < q->n_fire + add) ncap <<= 1;
    q->fire_c     = (uint16_t *)realloc(q->fire_c,     (size_t)ncap * sizeof(uint16_t));
    q->fire_cbits = (uint16_t *)realloc(q->fire_cbits, (size_t)ncap * sizeof(uint16_t));
    q->cap_fire = ncap;
}

static void l1q_free(L1Queue *q) {
    chat_free_aligned(q->ev); free(q->fire_c); free(q->fire_cbits);
    memset(q, 0, sizeof(*q));
}

static void lfq_init(LeafQueue *q, int cap_ev) {
    q->cap_ev   = cap_ev;
    q->cap_fire = (uint32_t)cap_ev * MAX_EV_FIRES;
    q->ev         = (LeafEvent *)chat_alloc_aligned_zero(64, (size_t)cap_ev * sizeof(LeafEvent));
    q->fire_c     = (uint16_t  *)calloc((size_t)q->cap_fire, sizeof(uint16_t));
    q->fire_cbits = (uint16_t  *)calloc((size_t)q->cap_fire, sizeof(uint16_t));
    q->n_ev = 0; q->n_fire = 0U;
}

static inline void lfq_ensure_fire(LeafQueue *q, uint32_t add) {
    if (q->n_fire + add <= q->cap_fire) return;
    uint32_t ncap = q->cap_fire ? q->cap_fire : 1024U;
    while (ncap < q->n_fire + add) ncap <<= 1;
    q->fire_c     = (uint16_t *)realloc(q->fire_c,     (size_t)ncap * sizeof(uint16_t));
    q->fire_cbits = (uint16_t *)realloc(q->fire_cbits, (size_t)ncap * sizeof(uint16_t));
    q->cap_fire = ncap;
}

static void lfq_free(LeafQueue *q) {
    chat_free_aligned(q->ev); free(q->fire_c); free(q->fire_cbits);
    memset(q, 0, sizeof(*q));
}

typedef struct {
    uint16_t tgt;
    uint8_t  n_kw;
    uint8_t  is_turn0;
    uint16_t kw[MAX_KW_ACT];
    uint16_t p_upd[9];
    uint64_t ev_rng;
} TopicEvent;

typedef struct {
    TopicEvent *ev;
    int         n_ev;
    int         cap_ev;
} TopicQueue;

static void topq_init(TopicQueue *q, int cap_ev) {
    q->cap_ev = cap_ev;
    q->ev = (TopicEvent *)chat_alloc_aligned_zero(64, (size_t)cap_ev * sizeof(TopicEvent));
    q->n_ev = 0;
}

static void topq_free(TopicQueue *q) {
    chat_free_aligned(q->ev);
    memset(q, 0, sizeof(*q));
}

typedef struct {
    HDModel         *m;
    const DynTree   *tr;
    const MorphTable *mt;
    const Config    *cfg;
    const uint16_t  *tokens;
    const uint16_t  *sig_lut;
    int              n_threads;
    int              n_shards;
    int              batch_toks;
    int              max_rounds;

    size_t           sh_start[MAX_THREADS];
    size_t           sh_end[MAX_THREADS];
    size_t           sh_cur[MAX_THREADS];
    ThreadCtx       *sh_ctx;

    uint64_t         gmask_l1[3], tmask_l1;
    int              ush_l1[3];
    uint64_t         umod_l1[3];
    uint64_t         gmask_l2[3], tmask_l2;
    int              ush_l2[3];
    uint64_t         umod_l2[3];
    uint64_t         gmask_lf, tmask_lf, umod_lf, lbias_gmask;
    int              ush_lf;
    uint64_t         ind_gmask, bb_gmask, pkw_gmask;
    uint64_t         topic_gmask, turn0_gmask;

    /* Per-owner bucket queues Q[owner][producer_shard] for table_a & table_b */
    L1Queue          q_a[MAX_THREADS][MAX_THREADS];
    L1Queue          q_b[MAX_THREADS][MAX_THREADS];
    /* Per-producer queues for slice-owned shared pools (trunk, leaf, l2, topic) */
    L1Queue          q_tr[MAX_THREADS];
    LeafQueue        q_leaf[MAX_THREADS];
    L1Queue          q_l2[MAX_THREADS];
    TopicQueue       q_top[MAX_THREADS];

    /* Tiny per-shard pointer delta accumulators merged by thread 0 in fixed shard order */
    int16_t          d_wh[MAX_THREADS][IND_HEADS][MAX_DEPTH];
    int16_t          d_bb_wh[MAX_THREADS][DBB_HEADS][DBB_CTX_BUCKETS][MAX_DEPTH];
    int16_t          d_pkw_wh[MAX_THREADS][PKW_HEADS][PKW_CTX][MAX_DEPTH];

    chat_barrier_t   bar1;
    chat_barrier_t   bar2;
} EpochSync;

typedef struct {
    EpochSync *es;
    int        tid;
} WorkerArg;

static inline void apply_l1_event(
    PoolTable *pt, const DynTree *tr, const EpochSync *es,
    const L1Event *ev, const uint16_t *fire_c, const uint16_t *fire_cbits,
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
        if (use_i8)      wrow_i8 = pt->w_top + ((size_t)bkt * NUM_TOP + (size_t)slot_b) * (size_t)pt->C;
        else if (band == 2) wrow_i4 = pt->w_fine + ((size_t)bkt * NUM_FINE + (size_t)slot_b) * (size_t)(pt->C_fine >> 1);
        else if (pt->top_i8) wrow_i4 = pt->w_mid + ((size_t)bkt * NUM_MID + (size_t)slot_b) * (size_t)(pt->C >> 1);
        else {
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

/*
 * Strictly disjoint clause-slice Phase-2 apply for shared single-bucket d0..8 pools (trunk & layer2):
 *   - Fine+Coarse owned slice: [f_lo, f_hi)   where f_chunk = C_fine / T (e.g. 64 clauses)
 *   - Coarse-only owned slice: [hi_lo, hi_hi) where hi_chunk = (C - C_fine) / T (e.g. 192 clauses)
 * Total owned per thread = C / T = 256 clauses; ZERO overlap in TA states or int4/int8 weights across threads!
 */
static inline void apply_shared_d08_slice(
    PoolTable *pt, const DynTree *tr, const EpochSync *es,
    const L1Event *ev, const uint16_t *fire_c, const uint16_t *fire_cbits,
    const uint64_t gmask_band[3], uint64_t tmask, const int ush_band[3], const uint64_t umod_band[3],
    int tid, int n_threads, uint8_t is_fired[C_FULL]
) {
    int C = pt->C;
    int Cf = pt->C_fine;
    int c_chunk  = C / n_threads;
    int f_chunk  = Cf / n_threads;
    int hi_chunk = (C - Cf) / n_threads;
    int f_lo  = tid * f_chunk,           f_hi  = f_lo + f_chunk;
    int hi_lo = Cf + tid * hi_chunk,     hi_hi = hi_lo + hi_chunk;
    uint32_t c_mask = (uint32_t)(c_chunk - 1);
    uint32_t f_mask = (uint32_t)(f_chunk - 1);

    int n_fired = (int)ev->n_fired;
    int n_fine  = (int)ev->n_fired_fine;
    const uint16_t *fc = fire_c + ev->fire_off;
    const uint16_t *fb = fire_cbits + ev->fire_off;
    for (int i = 0; i < n_fired; i++) {
        int c = (int)fc[i];
        if ((c >= f_lo && c < f_hi) || (c >= hi_lo && c < hi_hi)) is_fired[c] = 1U;
    }

    int D_tree = tr->depth;
    const uint16_t *pnodes = tr->path_nodes + (size_t)ev->tgt * (size_t)D_tree;
    const uint8_t  *pbits  = tr->path_bits  + (size_t)ev->tgt * (size_t)D_tree;
    uint64_t rng = splitmix64_mix(ev->ev_rng ^ ((uint64_t)(tid + 1) * 0x9E3779B97F4A7C15ULL));
    int top_wmax = es->cfg->top_wmax;

    for (int d = 0; d < 9; d++) {
        int p_upd = (int)ev->p_upd[d];
        if (p_upd <= 0) continue;
        int node   = (int)pnodes[d];
        int dir    = pbits[d] ? 1 : -1;
        int band   = (int)tr->node_band[node];
        int slot_b = (int)tr->node_band_slot[node];
        int is_c   = (band != 2);
        int chunk  = is_c ? c_chunk : f_chunk;
        int nfu    = is_c ? n_fired : n_fine;
        uint64_t gmask = gmask_band[band];
        int ush = ush_band[band];
        uint64_t umod = umod_band[band];

        int use_i8 = (band == 0 && pt->top_i8);
        int8_t  *wrow_i8 = NULL;
        uint8_t *wrow_i4 = NULL;
        if (use_i8)      wrow_i8 = pt->w_top + (size_t)slot_b * (size_t)C;
        else if (band == 2) wrow_i4 = pt->w_fine + (size_t)slot_b * (size_t)(Cf >> 1);
        else if (pt->top_i8) wrow_i4 = pt->w_mid + (size_t)slot_b * (size_t)(C >> 1);
        else {
            int slot_c = (band == 0) ? slot_b : (NUM_TOP + slot_b);
            wrow_i4 = pt->w_coarse + (size_t)slot_c * (size_t)(C >> 1);
        }

        for (int i = 0; i < nfu; i++) {
            int c = (int)fc[i];
            int owned = is_c ? ((c >= f_lo && c < f_hi) || (c >= hi_lo && c < hi_hi))
                             : (c >= f_lo && c < f_hi);
            if (!owned) continue;
            uint64_t rg = xorshift64star(&rng);
            if ((rg & gmask) >= (uint64_t)p_upd) continue;
            int old_w = use_i8 ? step_w_i8_row(wrow_i8, c, dir, top_wmax)
                               : step_w_i4_row(wrow_i4, c, dir);
            if (old_w == 0) continue;
            if (tmask == 0ULL || (((rg >> 24) & tmask) == 0ULL)) {
                size_t gid = (size_t)c;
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

        uint64_t prod = (uint64_t)chunk * (uint64_t)p_upd;
        uint64_t r_k  = xorshift64star(&rng) & umod;
        int k_trials  = (int)((prod + r_k) >> ush);
        if (is_c) {
            for (int j = 0; j < k_trials; j++) {
                int idx = (int)(xorshift64star(&rng) & c_mask);
                int c = (idx < f_chunk) ? (f_lo + idx) : (hi_lo + (idx - f_chunk));
                if (!is_fired[c]) ta_weaken_unfired(pt, (size_t)c, &rng);
            }
        } else {
            for (int j = 0; j < k_trials; j++) {
                int c = f_lo + (int)(xorshift64star(&rng) & f_mask);
                if (!is_fired[c]) ta_weaken_unfired(pt, (size_t)c, &rng);
            }
        }
    }

    for (int i = 0; i < n_fired; i++) {
        int c = (int)fc[i];
        if ((c >= f_lo && c < f_hi) || (c >= hi_lo && c < hi_hi)) is_fired[c] = 0U;
    }
}

static inline void apply_leaf_event_slice(
    PoolTable *pt, const DynTree *tr, const EpochSync *es,
    const LeafEvent *ev, const uint16_t *fire_c, const uint16_t *fire_cbits,
    int tid, int n_threads, uint8_t is_fired[C_FULL]
) {
    int C = pt->C;
    int chunk = C / n_threads;
    int c_lo = tid * chunk, c_hi = c_lo + chunk;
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
    uint64_t rng = splitmix64_mix(ev->ev_rng ^ ((uint64_t)(tid + 1) * 0xBF58476D1CE4E5B9ULL));

    for (int ld = 0; ld < n_ld; ld++) {
        int p_upd = (int)ev->p_upd[ld];
        if (p_upd <= 0) continue;
        int node   = (int)pnodes[ld];
        int dir    = pbits[ld] ? 1 : -1;
        int slot_b = (int)tr->node_band_slot[node];

        if ((slot_b % n_threads) == tid) {
            uint64_t rb = xorshift64star(&rng);
            if ((rb & es->lbias_gmask) < (uint64_t)p_upd) {
                int nb = (int)pt->leaf_bias[slot_b] + dir;
                if (nb < -48) nb = -48;
                if (nb >  48) nb =  48;
                pt->leaf_bias[slot_b] = (int8_t)nb;
            }
        }

        uint8_t *wrow = pt->w_leaf + ((size_t)bkt * (size_t)pt->num_leaf + (size_t)slot_b) * (size_t)(C >> 1);
        for (int i = 0; i < n_fired; i++) {
            int c = (int)fc[i];
            if (c < c_lo || c >= c_hi) continue;
            uint64_t rg = xorshift64star(&rng);
            if ((rg & es->gmask_lf) >= (uint64_t)p_upd) continue;
            int old_w = step_w_i4_row(wrow, c, dir);
            if (old_w == 0) continue;
            if (es->tmask_lf == 0ULL || (((rg >> 24) & es->tmask_lf) == 0ULL)) {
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

        uint64_t prod = (uint64_t)chunk * (uint64_t)p_upd;
        uint64_t r_k  = xorshift64star(&rng) & es->umod_lf;
        int k_trials  = (int)((prod + r_k) >> es->ush_lf);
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

static inline void apply_topic_event_owner(
    HDModel *m, const DynTree *tr, const EpochSync *es,
    const TopicEvent *ev, int tid, int n_threads
) {
    int n_kw = (int)ev->n_kw;
    int any = 0;
    for (int k = 0; k < n_kw; k++) {
        if (((int)ev->kw[k] % n_threads) == tid) { any = 1; break; }
    }
    if (!any) return;

    int D_tree = tr->depth;
    const uint16_t *pnodes = tr->path_nodes + (size_t)ev->tgt * (size_t)D_tree;
    const uint8_t  *pbits  = tr->path_bits  + (size_t)ev->tgt * (size_t)D_tree;
    uint64_t rng = splitmix64_mix(ev->ev_rng ^ ((uint64_t)(tid + 1) * 0x94D049BB133111EBULL));
    uint64_t tgmask = es->topic_gmask;
    uint64_t t0mask = es->turn0_gmask;
    int is_t0 = (int)ev->is_turn0;

    for (int d = 0; d < 9; d++) {
        int p_upd = (int)ev->p_upd[d];
        if (p_upd <= 0) continue;
        int node = (int)pnodes[d];
        int slot = tree_d08_slot(tr, node);
        int dir  = pbits[d] ? 1 : -1;
        for (int k = 0; k < n_kw; k++) {
            uint16_t u = ev->kw[k];
            if (((int)u % n_threads) != tid) continue;
            uint64_t rg = xorshift64star(&rng);
            if ((rg & tgmask) < (uint64_t)p_upd) {
                step_w_i4_row(m->w_topic + (size_t)u * TOPIC_ROW_BYTES, slot, dir);
            }
            if (is_t0 && d < 7) {
                uint64_t r0 = xorshift64star(&rng);
                if ((r0 & t0mask) < (uint64_t)p_upd) {
                    step_w_i4_row(m->w_turn0 + (size_t)u * TURN0_ROW_BYTES, slot, dir);
                }
            }
        }
    }
}

static void run_phase1_shard(EpochSync *es, int sh) {
    const HDModel *m = es->m;
    const DynTree *tr = es->tr;
    const MorphTable *mt = es->mt;
    const Config *cfg = es->cfg;
    const uint16_t *sig_lut = es->sig_lut;
    ThreadCtx *tc = &es->sh_ctx[sh];
    int T = es->n_threads;

    for (int own = 0; own < T; own++) {
        es->q_a[own][sh].n_ev = 0; es->q_a[own][sh].n_fire = 0U;
        if (m->dual_key) { es->q_b[own][sh].n_ev = 0; es->q_b[own][sh].n_fire = 0U; }
    }
    if (m->shared_trunk)  { es->q_tr[sh].n_ev = 0;   es->q_tr[sh].n_fire = 0U; }
    if (m->has_leaf)      { es->q_leaf[sh].n_ev = 0; es->q_leaf[sh].n_fire = 0U; }
    if (m->use_l2)        { es->q_l2[sh].n_ev = 0;   es->q_l2[sh].n_fire = 0U; }
    if (m->topic_clauses) { es->q_top[sh].n_ev = 0; }
    memset(es->d_wh[sh],     0, sizeof(es->d_wh[sh]));
    memset(es->d_bb_wh[sh],  0, sizeof(es->d_bb_wh[sh]));
    memset(es->d_pkw_wh[sh], 0, sizeof(es->d_pkw_wh[sh]));

    size_t pos = es->sh_cur[sh];
    size_t end = es->sh_end[sh];
    if (pos >= end) return;
    size_t limit = pos + (size_t)es->batch_toks;
    if (limit > end) limit = end;

    int D_tree = tr->depth;
    ChatStep st;

    for (; pos < limit; pos++) {
        uint16_t tgt = es->tokens[pos];
        chat_eval_step(m, tr, cfg, mt, tc, &st);

        const uint16_t *pnodes = tr->path_nodes + (size_t)tgt * (size_t)D_tree;
        const uint8_t  *pbits  = tr->path_bits  + (size_t)tgt * (size_t)D_tree;

        uint16_t p_upd_l1[MAX_DEPTH];
        uint16_t p_upd_l2[9];
        for (int d = 0; d < D_tree; d++) {
            int node = (int)pnodes[d];
            int y = (int)pbits[d];
            /* L1 (+ trunk + induct + BB + PromptBank) probability */
            int vv_l1 = chat_l1_node_vv(m, tr, cfg, &st, node, d);
            int vv_tot = chat_add_bb_l2_vv(m, tr, cfg, &st, node, d, vv_l1);
            int q1 = (int)sig_lut[vv_l1 + 64];
            int qt = (int)sig_lut[vv_tot + 64];
            int pu1 = y ? (4096 - q1) : q1;
            int put = y ? (4096 - qt) : qt;
            p_upd_l1[d] = (uint16_t)pu1;
            if (d < 9) p_upd_l2[d] = (uint16_t)put;

            int dir = y ? 1 : -1;
            if (m->induct && pu1 > 0) {
                for (int h = 0; h < IND_HEADS; h++) {
                    int vc = st.ind_cand[h];
                    if (vc >= 0 && (int)tr->path_nodes[(size_t)vc * (size_t)D_tree + (size_t)d] == node) {
                        uint64_t ri = xorshift64star(&tc->rng);
                        if ((ri & es->ind_gmask) < (uint64_t)pu1) {
                            int agree = ((int)tr->path_bits[(size_t)vc * (size_t)D_tree + (size_t)d] == y) ? 1 : -1;
                            es->d_wh[sh][h][d] = (int16_t)(es->d_wh[sh][h][d] + agree);
                        }
                    }
                }
            }
            if (m->bb_native && put > 0) {
                int cb = st.bbq.ctx_bucket;
                for (int h = 0; h < DBB_HEADS; h++) {
                    int vc = st.bbq.cand[h];
                    if (vc >= 0 && (int)tr->path_nodes[(size_t)vc * (size_t)D_tree + (size_t)d] == node) {
                        uint64_t rb = xorshift64star(&tc->rng);
                        if ((rb & es->bb_gmask) < (uint64_t)put) {
                            int cdir = tr->path_bits[(size_t)vc * (size_t)D_tree + (size_t)d] ? 1 : -1;
                            int agree = (cdir == dir) ? 1 : -1;
                            es->d_bb_wh[sh][h][cb][d] = (int16_t)(es->d_bb_wh[sh][h][cb][d] + agree);
                        }
                    }
                }
            }
            if (m->prompt_bank && put > 0) {
                int cb = st.pkw_cb;
                for (int h = 0; h < PKW_HEADS; h++) {
                    int vc = st.pkw_cand[h];
                    if (vc >= 0 && (int)tr->path_nodes[(size_t)vc * (size_t)D_tree + (size_t)d] == node) {
                        uint64_t rp = xorshift64star(&tc->rng);
                        if ((rp & es->pkw_gmask) < (uint64_t)put) {
                            int cdir = tr->path_bits[(size_t)vc * (size_t)D_tree + (size_t)d] ? 1 : -1;
                            int agree = (cdir == dir) ? 1 : -1;
                            es->d_pkw_wh[sh][h][cb][d] = (int16_t)(es->d_pkw_wh[sh][h][cb][d] + agree);
                        }
                    }
                }
            }
        }

        /* Enqueue table_a -> owner (b0 % T) */
        {
            L1Queue *q = &es->q_a[st.b0 % T][sh];
            if (q->n_ev < q->cap_ev) {
                l1q_ensure_fire(q, (uint32_t)st.nf_a);
                L1Event *ev = &q->ev[q->n_ev++];
                ev->bucket = (uint16_t)st.b0; ev->tgt = tgt;
                ev->n_fired = (uint16_t)st.nf_a; ev->n_fired_fine = (uint16_t)st.nff_a;
                ev->nf_bk[0] = (uint16_t)st.nfb_a[0]; ev->nf_bk[1] = (uint16_t)st.nfb_a[1]; ev->nf_bk[2] = (uint16_t)st.nfb_a[2];
                for (int d = 0; d < 9; d++) ev->p_upd[d] = p_upd_l1[d];
                ev->fire_off = q->n_fire;
                ev->ev_rng = xorshift64star(&tc->rng) | 1ULL;
                size_t base = (size_t)st.b0 * (size_t)m->table_a.C;
                for (int i = 0; i < st.nf_a; i++) {
                    uint16_t c = st.fired_a[i];
                    q->fire_c[q->n_fire] = c;
                    q->fire_cbits[q->n_fire] = gather_cbits_step(m, tc, &st, &m->table_a, base + (size_t)c);
                    q->n_fire++;
                }
            }
        }

        /* Enqueue table_b -> owner (b1 % T) */
        if (m->dual_key) {
            L1Queue *q = &es->q_b[st.b1 % T][sh];
            if (q->n_ev < q->cap_ev) {
                l1q_ensure_fire(q, (uint32_t)st.nf_b);
                L1Event *ev = &q->ev[q->n_ev++];
                ev->bucket = (uint16_t)st.b1; ev->tgt = tgt;
                ev->n_fired = (uint16_t)st.nf_b; ev->n_fired_fine = (uint16_t)st.nff_b;
                ev->nf_bk[0] = (uint16_t)st.nfb_b[0]; ev->nf_bk[1] = (uint16_t)st.nfb_b[1]; ev->nf_bk[2] = (uint16_t)st.nfb_b[2];
                for (int d = 0; d < 9; d++) ev->p_upd[d] = p_upd_l1[d];
                ev->fire_off = q->n_fire;
                ev->ev_rng = xorshift64star(&tc->rng) | 1ULL;
                size_t base = (size_t)st.b1 * (size_t)m->table_b.C;
                for (int i = 0; i < st.nf_b; i++) {
                    uint16_t c = st.fired_b[i];
                    q->fire_c[q->n_fire] = c;
                    q->fire_cbits[q->n_fire] = gather_cbits_step(m, tc, &st, &m->table_b, base + (size_t)c);
                    q->n_fire++;
                }
            }
        }

        /* Enqueue shared base trunk -> slice-owned queue q_tr[sh] */
        if (m->shared_trunk) {
            L1Queue *q = &es->q_tr[sh];
            if (q->n_ev < q->cap_ev) {
                l1q_ensure_fire(q, (uint32_t)st.nf_tr);
                L1Event *ev = &q->ev[q->n_ev++];
                ev->bucket = 0U; ev->tgt = tgt;
                ev->n_fired = (uint16_t)st.nf_tr; ev->n_fired_fine = (uint16_t)st.nff_tr;
                ev->nf_bk[0] = (uint16_t)st.nfb_tr[0]; ev->nf_bk[1] = (uint16_t)st.nfb_tr[1]; ev->nf_bk[2] = (uint16_t)st.nfb_tr[2];
                for (int d = 0; d < 9; d++) ev->p_upd[d] = p_upd_l1[d];
                ev->fire_off = q->n_fire;
                ev->ev_rng = xorshift64star(&tc->rng) | 1ULL;
                for (int i = 0; i < st.nf_tr; i++) {
                    uint16_t c = st.fired_tr[i];
                    q->fire_c[q->n_fire] = c;
                    q->fire_cbits[q->n_fire] = gather_cbits_step(m, tc, &st, &m->trunk, (size_t)c);
                    q->n_fire++;
                }
            }
        }

        /* Enqueue factored leaf pool -> slice-owned queue q_leaf[sh] */
        if (m->has_leaf) {
            LeafQueue *q = &es->q_leaf[sh];
            if (q->n_ev < q->cap_ev) {
                lfq_ensure_fire(q, (uint32_t)st.nf_lf);
                LeafEvent *ev = &q->ev[q->n_ev++];
                ev->bucket = (uint16_t)st.b_lf; ev->tgt = tgt;
                ev->n_fired = (uint16_t)st.nf_lf;
                ev->nf_bk[0] = (uint16_t)st.nfb_lf[0]; ev->nf_bk[1] = (uint16_t)st.nfb_lf[1]; ev->nf_bk[2] = (uint16_t)st.nfb_lf[2];
                for (int ld = 0; ld < D_tree - 9; ld++) ev->p_upd[ld] = p_upd_l1[9 + ld];
                ev->fire_off = q->n_fire;
                ev->ev_rng = xorshift64star(&tc->rng) | 1ULL;
                size_t base = (size_t)st.b_lf * (size_t)m->leaf_pool.C;
                for (int i = 0; i < st.nf_lf; i++) {
                    uint16_t c = st.fired_lf[i];
                    q->fire_c[q->n_fire] = c;
                    q->fire_cbits[q->n_fire] = gather_cbits_step(m, tc, &st, &m->leaf_pool, base + (size_t)c);
                    q->n_fire++;
                }
            }
        }

        /* Enqueue Layer 2 crisp critic -> slice-owned queue q_l2[sh] (joint residual p_upd_l2!) */
        if (m->use_l2) {
            L1Queue *q = &es->q_l2[sh];
            if (q->n_ev < q->cap_ev) {
                l1q_ensure_fire(q, (uint32_t)st.nf_l2);
                L1Event *ev = &q->ev[q->n_ev++];
                ev->bucket = 0U; ev->tgt = tgt;
                ev->n_fired = (uint16_t)st.nf_l2; ev->n_fired_fine = (uint16_t)st.nff_l2;
                ev->nf_bk[0] = (uint16_t)st.nfb_l2[0]; ev->nf_bk[1] = (uint16_t)st.nfb_l2[1]; ev->nf_bk[2] = (uint16_t)st.nfb_l2[2];
                for (int d = 0; d < 9; d++) ev->p_upd[d] = p_upd_l2[d];
                ev->fire_off = q->n_fire;
                ev->ev_rng = xorshift64star(&tc->rng) | 1ULL;
                for (int i = 0; i < st.nf_l2; i++) {
                    uint16_t c = st.fired_l2[i];
                    q->fire_c[q->n_fire] = c;
                    q->fire_cbits[q->n_fire] = gather_crisp_cbits(tc->x_crisp, &m->layer2, (size_t)c);
                    q->n_fire++;
                }
            }
        }

        /* Enqueue Sparse Keyword Tsetlin events -> tid-owned queue q_top[sh] (joint residual p_upd_l2!) */
        if (m->topic_clauses && st.n_kw_act > 0) {
            TopicQueue *q = &es->q_top[sh];
            if (q->n_ev < q->cap_ev) {
                TopicEvent *ev = &q->ev[q->n_ev++];
                ev->tgt = tgt;
                ev->n_kw = (uint8_t)st.n_kw_act;
                ev->is_turn0 = (uint8_t)st.is_user_turn0;
                for (int k = 0; k < st.n_kw_act; k++) ev->kw[k] = st.kw_act[k];
                for (int d = 0; d < 9; d++) ev->p_upd[d] = p_upd_l2[d];
                ev->ev_rng = xorshift64star(&tc->rng) | 1ULL;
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

    for (int sh = 0; sh < S; sh++) {
        const L1Queue *q = &es->q_a[tid][sh];
        for (int i = 0; i < q->n_ev; i++)
            apply_l1_event(&m->table_a, tr, es, &q->ev[i], q->fire_c, q->fire_cbits, is_fired);
    }
    if (m->dual_key) {
        for (int sh = 0; sh < S; sh++) {
            const L1Queue *q = &es->q_b[tid][sh];
            for (int i = 0; i < q->n_ev; i++)
                apply_l1_event(&m->table_b, tr, es, &q->ev[i], q->fire_c, q->fire_cbits, is_fired);
        }
    }
    if (m->shared_trunk) {
        for (int sh = 0; sh < S; sh++) {
            const L1Queue *q = &es->q_tr[sh];
            for (int i = 0; i < q->n_ev; i++)
                apply_shared_d08_slice(&m->trunk, tr, es, &q->ev[i], q->fire_c, q->fire_cbits,
                                       es->gmask_l1, es->tmask_l1, es->ush_l1, es->umod_l1,
                                       tid, T, is_fired);
        }
    }
    if (m->has_leaf) {
        for (int sh = 0; sh < S; sh++) {
            const LeafQueue *q = &es->q_leaf[sh];
            for (int i = 0; i < q->n_ev; i++)
                apply_leaf_event_slice(&m->leaf_pool, tr, es, &q->ev[i], q->fire_c, q->fire_cbits,
                                       tid, T, is_fired);
        }
    }
    if (m->use_l2) {
        for (int sh = 0; sh < S; sh++) {
            const L1Queue *q = &es->q_l2[sh];
            for (int i = 0; i < q->n_ev; i++)
                apply_shared_d08_slice(&m->layer2, tr, es, &q->ev[i], q->fire_c, q->fire_cbits,
                                       es->gmask_l2, es->tmask_l2, es->ush_l2, es->umod_l2,
                                       tid, T, is_fired);
        }
    }
    if (m->topic_clauses) {
        for (int sh = 0; sh < S; sh++) {
            const TopicQueue *q = &es->q_top[sh];
            for (int i = 0; i < q->n_ev; i++)
                apply_topic_event_owner(m, tr, es, &q->ev[i], tid, T);
        }
    }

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
        if (m->prompt_bank) {
            for (int sh = 0; sh < S; sh++) {
                for (int h = 0; h < PKW_HEADS; h++) {
                    for (int c = 0; c < PKW_CTX; c++) {
                        for (int d = 0; d < D_tree; d++) {
                            int delta = (int)es->d_pkw_wh[sh][h][c][d];
                            if (delta == 0) continue;
                            int nw = (int)m->pkw_wh[h][c][d] + delta;
                            if (nw < -6) nw = -6;
                            if (nw > 16) nw = 16;
                            m->pkw_wh[h][c][d] = (int8_t)nw;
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
        for (int sh = tid; sh < S; sh += T) run_phase1_shard(es, sh);
        if (T > 1) chat_barrier_wait(&es->bar1);
        run_phase2_owner(es, tid, is_fired);
        if (T > 1) chat_barrier_wait(&es->bar2);
    }
    return NULL;
}

static __attribute__((unused)) void train_epoch_sharded(
    HDModel *m, const DynTree *tr, const MorphTable *mt,
    const uint16_t *tokens, size_t n_toks, const Config *cfg, int ep, uint64_t *rng_seed
) {
    if (n_toks < 2) return;
    int T = cfg->threads;
    int S = (cfg->shards >= T) ? cfg->shards : T;
    int bt = cfg->batch_toks;

    EpochSync *es = (EpochSync *)chat_alloc_aligned_zero(64, sizeof(EpochSync));
    es->m = m; es->tr = tr; es->mt = mt; es->cfg = cfg;
    es->tokens = tokens; es->sig_lut = chat_get_sig_lut(cfg->sig_mode);
    es->n_threads = T; es->n_shards = S; es->batch_toks = bt;

    int ws_base = cfg->w_shift;
    int ws_top = ws_base + (cfg->top_i8 ? cfg->top_w_shift_delta : 0);
    if (ws_top < 0) ws_top = 0;
    int ts_base = cfg->ta_shift;
    int ws_arr[3] = {ws_top, ws_base, ws_base};
    for (int b = 0; b < 3; b++) {
        es->gmask_l1[b] = (1ULL << (12 + ws_arr[b])) - 1ULL;
        es->ush_l1[b]   = 15 + ws_arr[b] + ts_base;
        es->umod_l1[b]  = (1ULL << es->ush_l1[b]) - 1ULL;
    }
    es->tmask_l1 = (ts_base > 0) ? ((1ULL << ts_base) - 1ULL) : 0ULL;

    int l2_ws = ws_base + cfg->l2_w_shift_d;
    if (l2_ws < 0) l2_ws = 0;
    int l2_ws_top = l2_ws + (cfg->top_i8 ? cfg->top_w_shift_delta : 0);
    if (l2_ws_top < 0) l2_ws_top = 0;
    int l2_arr[3] = {l2_ws_top, l2_ws, l2_ws};
    for (int b = 0; b < 3; b++) {
        es->gmask_l2[b] = (1ULL << (12 + l2_arr[b])) - 1ULL;
        es->ush_l2[b]   = 15 + l2_arr[b] + ts_base;
        es->umod_l2[b]  = (1ULL << es->ush_l2[b]) - 1ULL;
    }
    es->tmask_l2 = es->tmask_l1;

    int lf_ws = ws_base + cfg->leaf_w_shift_d;
    if (lf_ws < 0) lf_ws = 0;
    es->gmask_lf    = (1ULL << (12 + lf_ws)) - 1ULL;
    es->tmask_lf    = es->tmask_l1;
    es->ush_lf      = 15 + lf_ws + ts_base;
    es->umod_lf     = (1ULL << es->ush_lf) - 1ULL;
    es->lbias_gmask = (1ULL << (12 + lf_ws + cfg->leaf_bias_shift)) - 1ULL;

    es->ind_gmask   = (1ULL << (12 + cfg->ind_shift)) - 1ULL;
    es->bb_gmask    = (1ULL << (12 + cfg->bb_shift))  - 1ULL;
    es->pkw_gmask   = (1ULL << (12 + cfg->pkw_shift)) - 1ULL;

    int top_ws = ws_base + cfg->topic_w_shift_d;
    if (top_ws < 0) top_ws = 0;
    int t0_ws = ws_base + cfg->turn0_w_shift_d;
    if (t0_ws < 0) t0_ws = 0;
    es->topic_gmask = (1ULL << (12 + top_ws)) - 1ULL;
    es->turn0_gmask = (1ULL << (12 + t0_ws))  - 1ULL;

    /* Partition corpus into S doc-aligned shards */
    es->sh_ctx = (ThreadCtx *)chat_alloc_aligned_zero(64, (size_t)S * sizeof(ThreadCtx));
    size_t max_len = 0;
    for (int sh = 0; sh < S; sh++) {
        size_t s0 = (size_t)sh * n_toks / (size_t)S;
        size_t s1 = (size_t)(sh + 1) * n_toks / (size_t)S;
        if (sh > 0 && cfg->eos_id >= 0) {
            while (s0 < s1 && (int)tokens[s0] != cfg->eos_id) s0++;
            if (s0 < s1) s0++;
        }
        if (sh < S - 1 && cfg->eos_id >= 0) {
            size_t e = s1;
            while (e < n_toks && (int)tokens[e] != cfg->eos_id) e++;
            if (e < n_toks) e++;
            s1 = e;
        }
        if (s0 >= s1) { s0 = s1; }
        es->sh_start[sh] = s0;
        es->sh_end[sh]   = s1;
        es->sh_cur[sh]   = s0;

        uint64_t sh_seed = splitmix64_mix(*rng_seed ^ ((uint64_t)(ep * 131 + sh + 1) * 0x9E3779B97F4A7C15ULL));
        ctx_init(&es->sh_ctx[sh], m, cfg, sh_seed);
        if (s0 < s1) {
            ctx_advance(&es->sh_ctx[sh], m, cfg, mt, tokens[s0]);
            es->sh_cur[sh] = s0 + 1;
        }
        size_t len = (s1 > es->sh_cur[sh]) ? (s1 - es->sh_cur[sh]) : 0;
        if (len > max_len) max_len = len;
    }
    *rng_seed = splitmix64_mix(*rng_seed ^ (uint64_t)ep ^ 0xD1B54A32D192ED03ULL);
    es->max_rounds = (int)((max_len + (size_t)bt - 1) / (size_t)bt);

    for (int own = 0; own < T; own++) {
        for (int sh = 0; sh < S; sh++) {
            l1q_init(&es->q_a[own][sh], bt);
            if (m->dual_key) l1q_init(&es->q_b[own][sh], bt);
        }
    }
    for (int sh = 0; sh < S; sh++) {
        if (m->shared_trunk)  l1q_init(&es->q_tr[sh], bt);
        if (m->has_leaf)      lfq_init(&es->q_leaf[sh], bt);
        if (m->use_l2)        l1q_init(&es->q_l2[sh], bt);
        if (m->topic_clauses) topq_init(&es->q_top[sh], bt);
    }

    if (T == 1) {
        WorkerArg wa = {es, 0};
        worker_thread_fn(&wa);
    } else {
        chat_barrier_init(&es->bar1, (unsigned)T);
        chat_barrier_init(&es->bar2, (unsigned)T);
        pthread_t threads[MAX_THREADS];
        WorkerArg args[MAX_THREADS];
        for (int t = 0; t < T; t++) {
            args[t].es = es; args[t].tid = t;
            pthread_create(&threads[t], NULL, worker_thread_fn, &args[t]);
        }
        for (int t = 0; t < T; t++) pthread_join(threads[t], NULL);
        chat_barrier_destroy(&es->bar1);
        chat_barrier_destroy(&es->bar2);
    }

    for (int own = 0; own < T; own++) {
        for (int sh = 0; sh < S; sh++) {
            l1q_free(&es->q_a[own][sh]);
            if (m->dual_key) l1q_free(&es->q_b[own][sh]);
        }
    }
    for (int sh = 0; sh < S; sh++) {
        if (m->shared_trunk)  l1q_free(&es->q_tr[sh]);
        if (m->has_leaf)      lfq_free(&es->q_leaf[sh]);
        if (m->use_l2)        l1q_free(&es->q_l2[sh]);
        if (m->topic_clauses) topq_free(&es->q_top[sh]);
    }
    chat_free_aligned(es->sh_ctx);
    chat_free_aligned(es);
}

/* ---------- Exact Cross-Entropy Evaluation (pq = (y == 1) ? q : (4096 - q)) ---------- */

typedef struct {
    uint64_t loss_q32;
    uint64_t l1_only_loss_q32;
    uint64_t top_loss_q32;
    uint64_t mid_loss_q32;
    uint64_t fine_loss_q32;
    uint64_t leaf_loss_q32;
    uint64_t turn0_loss_q32;
    uint64_t turn0_tokens;
    uint64_t pred_tokens;
    uint64_t fire_l1_sum;
    uint64_t fire_tr_sum;
    uint64_t fire_leaf_sum;
    uint64_t fire_l2_sum;
    uint64_t decode_ns;
} EvalResult;

static __attribute__((unused)) EvalResult eval_stream(
    const HDModel *m, const DynTree *tr, const MorphTable *mt,
    const uint16_t *tokens, size_t n_toks, const Config *cfg
) {
    EvalResult res;
    memset(&res, 0, sizeof(res));
    if (n_toks < 2) return res;

    const uint16_t *sig_lut = chat_get_sig_lut(cfg->sig_mode);
    ThreadCtx *tc = (ThreadCtx *)chat_alloc_aligned_zero(64, sizeof(ThreadCtx));
    ctx_init(tc, m, cfg, 1ULL);
    ctx_advance(tc, m, cfg, mt, tokens[0]);

    int D_tree = tr->depth;
    ChatStep st;
    uint64_t t0 = chat_now_ns();
    for (size_t t = 1; t < n_toks; t++) {
        uint16_t tgt = tokens[t];
        int is_turn0 = (tc->chat_role == CHAT_ROLE_ASST &&
                        tc->prev_turn_role == CHAT_ROLE_USER &&
                        tc->turn_toks < 8U);
        chat_eval_step(m, tr, cfg, mt, tc, &st);
        res.fire_l1_sum   += (uint64_t)(st.nf_a + st.nf_b);
        res.fire_tr_sum   += (uint64_t)st.nf_tr;
        res.fire_leaf_sum += (uint64_t)st.nf_lf;
        res.fire_l2_sum   += (uint64_t)st.nf_l2;

        const uint16_t *pn = tr->path_nodes + (size_t)tgt * (size_t)D_tree;
        const uint8_t  *pb = tr->path_bits  + (size_t)tgt * (size_t)D_tree;
        uint64_t tok_nll = 0ULL;
        for (int d = 0; d < D_tree; d++) {
            int node = (int)pn[d];
            int y = (int)pb[d];
            int vv1 = chat_l1_node_vv(m, tr, cfg, &st, node, d);
            int q1 = (int)sig_lut[vv1 + 64];
            int pq1 = (y == 1) ? q1 : (4096 - q1);
            res.l1_only_loss_q32 += (uint64_t)NLL_Q32_LUT[pq1];

            int vv = chat_add_bb_l2_vv(m, tr, cfg, &st, node, d, vv1);
            int q = (int)sig_lut[vv + 64];
            int pq = (y == 1) ? q : (4096 - q);
            uint64_t nll = (uint64_t)NLL_Q32_LUT[pq];
            res.loss_q32 += nll;
            tok_nll += nll;
            if (d <= 4)      res.top_loss_q32  += nll;
            else if (d <= 6) res.mid_loss_q32  += nll;
            else if (d <= 8) res.fine_loss_q32 += nll;
            else             res.leaf_loss_q32 += nll;
        }
        if (is_turn0) {
            res.turn0_loss_q32 += tok_nll;
            res.turn0_tokens++;
        }
        ctx_advance(tc, m, cfg, mt, tgt);
    }
    res.decode_ns = chat_now_ns() - t0;
    res.pred_tokens = (uint64_t)(n_toks - 1);
    chat_free_aligned(tc);
    return res;
}

static __attribute__((unused)) void accum_pool_polar(const PoolTable *pt, uint64_t *psum, uint64_t *pden) {
    size_t tot_c = (size_t)pt->num_buckets * (size_t)pt->C;
    uint64_t ps = 0;
    for (size_t gid = 0; gid < tot_c; gid++) {
        const int8_t *tp = pt->ta_pos + gid * CLAUSE_L;
        const int8_t *tn = pt->ta_neg + gid * CLAUSE_L;
        for (int l = 0; l < CLAUSE_L; l++) {
            int p = (int)tp[l], n = (int)tn[l];
            ps += (uint64_t)(p < 0 ? -p : p) + (uint64_t)(n < 0 ? -n : n);
        }
    }
    *psum += ps;
    *pden += (uint64_t)tot_c * (uint64_t)(CLAUSE_L * 2);
}

#ifndef HD_TM_CHAT_LIB

int main(int argc, char **argv) {
    chat_init_tables();

    Config cfg;
    chat_config_defaults(&cfg);

    const char *train_path = "data/train_chat50m.u16";
    const char *val_path   = "data/val_mix.u16";
    const char *tree_path  = "data/semfreq_tree_chat8192.bin";
    const char *rank_path  = "data/tok_rank_chat8192.u16";
    const char *morph_path = "data/morph_chat8192.bin";
    const char *codec_path = "data/bpe8192_codec.bin";
    const char *load_ckpt  = NULL;
    const char *save_ckpt  = NULL;
    const char *arm_name   = "chat_run";
    uint64_t val_bytes     = 800000ULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--arm") == 0 && i + 1 < argc) arm_name = argv[++i];
        else if (strcmp(argv[i], "--dim") == 0 && i + 1 < argc) cfg.dim = atoi(argv[++i]);
        else if (strcmp(argv[i], "--buckets") == 0 && i + 1 < argc) cfg.buckets = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dual-key") == 0 && i + 1 < argc) cfg.dual_key = atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-i8") == 0 && i + 1 < argc) cfg.top_i8 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--shared-trunk") == 0 && i + 1 < argc) cfg.shared_trunk = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2") == 0 && i + 1 < argc) cfg.use_l2 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--popcnt") == 0 && i + 1 < argc) cfg.popcnt_ret = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-clauses") == 0 && i + 1 < argc) cfg.l2_clauses = atoi(argv[++i]);
        else if (strcmp(argv[i], "--leaf-buckets") == 0 && i + 1 < argc) cfg.leaf_buckets = atoi(argv[++i]);
        else if (strcmp(argv[i], "--leaf-clauses") == 0 && i + 1 < argc) cfg.leaf_clauses = atoi(argv[++i]);
        else if (strcmp(argv[i], "--induct") == 0 && i + 1 < argc) cfg.induct = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bb-native") == 0 && i + 1 < argc) cfg.bb_native = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bb-shift") == 0 && i + 1 < argc) cfg.bb_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--topic-route") == 0 && i + 1 < argc) cfg.topic_route = atoi(argv[++i]);
        else if (strcmp(argv[i], "--topic-bank2") == 0 && i + 1 < argc) cfg.topic_bank2 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prompt-bank") == 0 && i + 1 < argc) cfg.prompt_bank = atoi(argv[++i]);
        else if (strcmp(argv[i], "--pkw-shift") == 0 && i + 1 < argc) cfg.pkw_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--topic-clauses") == 0 && i + 1 < argc) cfg.topic_clauses = atoi(argv[++i]);
        else if (strcmp(argv[i], "--chat-v14") == 0 && i + 1 < argc) cfg.chat_v14 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--topic-w-shift-d") == 0 && i + 1 < argc) cfg.topic_w_shift_d = atoi(argv[++i]);
        else if (strcmp(argv[i], "--turn0-w-shift-d") == 0 && i + 1 < argc) cfg.turn0_w_shift_d = atoi(argv[++i]);
        else if (strcmp(argv[i], "--w-shift") == 0 && i + 1 < argc) cfg.w_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ta-shift") == 0 && i + 1 < argc) cfg.ta_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--w-anneal") == 0 && i + 1 < argc) cfg.w_anneal = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) cfg.threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--shards") == 0 && i + 1 < argc) cfg.shards = atoi(argv[++i]);
        else if (strcmp(argv[i], "--batch-toks") == 0 && i + 1 < argc) cfg.batch_toks = atoi(argv[++i]);
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) cfg.epochs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--start-epoch") == 0 && i + 1 < argc) cfg.start_epoch = atoi(argv[++i]);
        else if (strcmp(argv[i], "--train-offset") == 0 && i + 1 < argc) cfg.train_offset = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--train-tokens") == 0 && i + 1 < argc) cfg.train_tokens = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) cfg.seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--train") == 0 && i + 1 < argc) train_path = argv[++i];
        else if (strcmp(argv[i], "--val") == 0 && i + 1 < argc) val_path = argv[++i];
        else if (strcmp(argv[i], "--tree") == 0 && i + 1 < argc) tree_path = argv[++i];
        else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) rank_path = argv[++i];
        else if (strcmp(argv[i], "--morph") == 0 && i + 1 < argc) morph_path = argv[++i];
        else if (strcmp(argv[i], "--codec") == 0 && i + 1 < argc) codec_path = argv[++i];
        else if (strcmp(argv[i], "--val-bytes") == 0 && i + 1 < argc) val_bytes = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--nl-id") == 0 && i + 1 < argc) cfg.nl_id = atoi(argv[++i]);
        else if (strcmp(argv[i], "--load-ckpt") == 0 && i + 1 < argc) load_ckpt = argv[++i];
        else if (strcmp(argv[i], "--save-ckpt") == 0 && i + 1 < argc) save_ckpt = argv[++i];
        else if (strcmp(argv[i], "--eval-untrained") == 0) cfg.eval_untrained = 1;
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }

    if (cfg.shards < cfg.threads) cfg.shards = cfg.threads;

    DynTree tree;
    if (load_dyn_tree(tree_path, &tree) != 0) return 1;
    size_t n_rank = 0;
    uint16_t *tok_rank = load_u16_slice(rank_path, 0, 0, &n_rank);
    if (!tok_rank || (int)n_rank != tree.vocab_size) return 1;

    MorphTable mt;
    int have_mt = 0;
    if (cfg.bb_native || cfg.topic_route || cfg.prompt_bank || cfg.topic_clauses) {
        if (load_morph_table(morph_path, tree.vocab_size, &mt) != 0) return 1;
        have_mt = 1;
    }

    BPECodec bc;
    int have_bc = 0;
    if (cfg.chat_v14) {
        if (bpe_codec_load(&bc, codec_path) != 0) {
            fprintf(stderr, "ERROR: cannot load BPE codec %s for --chat-v14\n", codec_path);
            return 1;
        }
        have_bc = 1;
    }

    size_t n_val = 0;
    uint16_t *val_toks = load_u16_slice(val_path, 0, 0, &n_val);
    if (!val_toks) return 1;

    size_t n_train = 0;
    uint16_t *train_toks = NULL;
    if (!cfg.eval_untrained && cfg.epochs >= 1) {
        train_toks = load_u16_slice(train_path, cfg.train_offset, cfg.train_tokens, &n_train);
        if (!train_toks) return 1;
    }

    HDModel *model = (HDModel *)chat_alloc_aligned_zero(64, sizeof(HDModel));
    model_init(model, &cfg, &tree, tok_rank);
    if (have_bc) model->bc = &bc;

    uint64_t rng_seed = cfg.seed ? cfg.seed : 1ULL;
    int last_ep = cfg.start_epoch - 1;
    if (load_ckpt) {
        int ck_ep = 0;
        if (load_chat_ckpt(load_ckpt, model, &rng_seed, &ck_ep) != 0) return 1;
        if (cfg.start_epoch == 1 && ck_ep > 0) last_ep = ck_ep;
    }

    uint64_t train_ns_pure = 0ULL;
    if (!cfg.eval_untrained && cfg.epochs >= 1) {
        for (int e = 0; e < cfg.epochs; e++) {
            int ep = cfg.start_epoch + e;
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
            uint64_t ts0 = chat_now_ns();
            train_epoch_sharded(model, &tree, have_mt ? &mt : NULL, train_toks, n_train, &ep_cfg, ep, &rng_seed);
            uint64_t ep_ns = chat_now_ns() - ts0;
            train_ns_pure += ep_ns;
            last_ep = ep;

            uint64_t ktps = (ep_ns > 0) ? ((uint64_t)n_train * 1000000ULL / ep_ns) : 0ULL;
            fprintf(stderr, "[%s V=%d B=%d T=%d ep=%d off=%zu toks=%zu] ep_ms=%llu (%llu ktok/s)\n",
                    arm_name, tree.vocab_size, cfg.buckets, cfg.threads, ep,
                    cfg.train_offset, n_train,
                    (unsigned long long)(ep_ns / 1000000ULL), (unsigned long long)ktps);
        }
    }

    if (save_ckpt) {
        if (save_chat_ckpt(save_ckpt, model, rng_seed, last_ep) != 0) return 1;
    }

    EvalResult ev = eval_stream(model, &tree, have_mt ? &mt : NULL, val_toks, n_val, &cfg);
    uint64_t whash = compute_weight_hash(model);

    uint64_t l1_ps = 0, l1_pd = 0, tr_ps = 0, tr_pd = 0, lf_ps = 0, lf_pd = 0, l2_ps = 0, l2_pd = 0;
    accum_pool_polar(&model->table_a, &l1_ps, &l1_pd);
    if (model->dual_key)     accum_pool_polar(&model->table_b,   &l1_ps, &l1_pd);
    if (model->shared_trunk) accum_pool_polar(&model->trunk,     &tr_ps, &tr_pd);
    if (model->has_leaf)     accum_pool_polar(&model->leaf_pool, &lf_ps, &lf_pd);
    if (model->use_l2)       accum_pool_polar(&model->layer2,    &l2_ps, &l2_pd);

    printf("ARM=%s\n", arm_name);
    printf("VOCAB_SIZE=%d\n", tree.vocab_size);
    printf("TREE_DEPTH=%d\n", tree.depth);
    printf("BUCKETS=%d\n", cfg.buckets);
    printf("SHARED_TRUNK=%d\n", cfg.shared_trunk);
    printf("USE_L2=%d\n", cfg.use_l2);
    printf("POPCNT=%d\n", model->popcnt_ret);
    printf("BB_NATIVE=%d\n", cfg.bb_native);
    printf("TOPIC_ROUTE=%d\n", cfg.topic_route);
    printf("TOPIC_BANK2=%d\n", cfg.topic_bank2);
    printf("PROMPT_BANK=%d\n", cfg.prompt_bank);
    printf("TOPIC_CLAUSES=%d\n", cfg.topic_clauses);
    printf("CHAT_V14=%d\n", cfg.chat_v14);
    printf("THREADS=%d\n", cfg.threads);
    printf("TRAIN_TOKENS=%llu\n", (unsigned long long)n_train);
    printf("EPOCHS=%d\n", cfg.epochs);
    printf("L1_BYTES=%llu\n", (unsigned long long)model_l1_bytes(model));
    printf("TRUNK_BYTES=%llu\n", (unsigned long long)model_trunk_bytes(model));
    printf("LEAF_BYTES=%llu\n", (unsigned long long)model_leaf_bytes(model));
    printf("L2_BYTES=%llu\n", (unsigned long long)model_l2_bytes(model));
    printf("IND_BYTES=%llu\n", (unsigned long long)model_induct_bytes(model));
    printf("BB_BYTES=%llu\n", (unsigned long long)model_bb_bytes(model));
    printf("PKW_BYTES=%llu\n", (unsigned long long)model_pkw_bytes(model));
    printf("TOPIC_BYTES=%llu\n", (unsigned long long)model_topic_bytes(model));
    printf("MODEL_BYTES=%llu\n", (unsigned long long)model_total_bytes(model));
    printf("LOSS_Q32=%llu\n", (unsigned long long)ev.loss_q32);
    printf("L1_ONLY_LOSS_Q32=%llu\n", (unsigned long long)ev.l1_only_loss_q32);
    printf("TOP_LOSS_Q32=%llu\n", (unsigned long long)ev.top_loss_q32);
    printf("MID_LOSS_Q32=%llu\n", (unsigned long long)ev.mid_loss_q32);
    printf("FINE_LOSS_Q32=%llu\n", (unsigned long long)ev.fine_loss_q32);
    printf("LEAF_LOSS_Q32=%llu\n", (unsigned long long)ev.leaf_loss_q32);
    printf("TURN0_LOSS_Q32=%llu\n", (unsigned long long)ev.turn0_loss_q32);
    printf("TURN0_TOKENS=%llu\n", (unsigned long long)ev.turn0_tokens);
    printf("VAL_PRED_TOKENS=%llu\n", (unsigned long long)ev.pred_tokens);
    printf("VAL_BYTES=%llu\n", (unsigned long long)val_bytes);
    printf("FIRE_L1_SUM=%llu\n", (unsigned long long)ev.fire_l1_sum);
    printf("FIRE_L1_DEN=%llu\n", (unsigned long long)(ev.pred_tokens * (uint64_t)C_FULL));
    printf("FIRE_TR_SUM=%llu\n", (unsigned long long)ev.fire_tr_sum);
    printf("FIRE_TR_DEN=%llu\n", (unsigned long long)(ev.pred_tokens * (uint64_t)C_HALF));
    printf("FIRE_LEAF_SUM=%llu\n", (unsigned long long)ev.fire_leaf_sum);
    printf("FIRE_LEAF_DEN=%llu\n", (unsigned long long)(ev.pred_tokens * (uint64_t)(model->has_leaf ? cfg.leaf_clauses : 1)));
    printf("FIRE_L2_SUM=%llu\n", (unsigned long long)ev.fire_l2_sum);
    printf("FIRE_L2_DEN=%llu\n", (unsigned long long)(ev.pred_tokens * (uint64_t)(model->use_l2 ? cfg.l2_clauses : 1)));
    printf("L1_POLAR_SUM=%llu\n", (unsigned long long)l1_ps);
    printf("L1_POLAR_DEN=%llu\n", (unsigned long long)(l1_pd ? l1_pd : 1ULL));
    printf("TRUNK_POLAR_SUM=%llu\n", (unsigned long long)tr_ps);
    printf("TRUNK_POLAR_DEN=%llu\n", (unsigned long long)(tr_pd ? tr_pd : 1ULL));
    printf("LEAF_POLAR_SUM=%llu\n", (unsigned long long)lf_ps);
    printf("LEAF_POLAR_DEN=%llu\n", (unsigned long long)(lf_pd ? lf_pd : 1ULL));
    printf("L2_POLAR_SUM=%llu\n", (unsigned long long)l2_ps);
    printf("L2_POLAR_DEN=%llu\n", (unsigned long long)(l2_pd ? l2_pd : 1ULL));
    printf("DECODE_NS=%llu\n", (unsigned long long)ev.decode_ns);
    printf("TRAIN_PURE_MS=%llu\n", (unsigned long long)(train_ns_pure / 1000000ULL));
    printf("WEIGHT_HASH=0x%016llx\n", (unsigned long long)whash);

    model_free(model); chat_free_aligned(model);
    free(val_toks); free(train_toks); free(tok_rank);
    if (have_bc) bpe_codec_free(&bc);
    if (have_mt) free_morph_table(&mt);
    free_dyn_tree(&tree);
    return 0;
}

#endif /* HD_TM_CHAT_LIB */
