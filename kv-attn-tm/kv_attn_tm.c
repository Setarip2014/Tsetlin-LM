/*
 * kv_attn_tm.c — Wall 3: Schema-Free Pure-Integer vpopcntq Key-Value Attention
 *                        over Sparse Concept Bitboards (0 FP, 0 Backprop, 0 Adam)
 *
 * Architecture:
 *   1. Schema-Free KV Ring Buffer (W = 512..2048):
 *      For every content slot i in ctx[0..W-1]:
 *        Value[i] = z_static[ctx[i]]                                     (64 B, 512b)
 *        Key[i]   = OR_{left WIN} z_static[j] | rotL1(OR_{right WIN} z_static[j])  (64 B, 512b)
 *      Zero entity schemas, zero POS tags, zero hardcoded predicates.
 *   2. Concept-Routed Multi-Head Pure-Tsetlin Query Engine (H = 4 heads):
 *      - Pure-integer k-medoids on z_static builds concept routing table z_bkt[V] (0 task IDs).
 *      - Each head has Occam-capped L=16 pre4 tol=0 clauses reading query + working-memory bits,
 *        producing:
 *          Q_exp_h  (64 B learned Key expansion mask)
 *          Q_val_h  (64 B learned Value type/role filter mask)
 *          g_L, g_R, g_exp, g_val (4 learned integer attention gains in [0..16])
 *   3. Microsecond Hardware POPCNT Scan (__builtin_popcountll, 0 FP):
 *      Scans ALL W slots unconditionally (no slot skipping in latency benchmarks).
 *      Winner-take-all retrieval updates working memory z_mem across K = 1..4 internal ticks.
 *   4. Local First-Order Zero-Backprop Training:
 *      - Final tick target slot: i_star[K-1] = argmax_i POPCNT(Value[i], z_target).
 *      - Multi-hop bridge slots (K >= 2): schema-free backward POPCNT chaining (0 bridge labels!).
 *      - Local Bayesian Tsetlin updates on W_val, W_key, W_mode, and TA states + maturity consolidation.
 *
 * Built-in Controls:
 *   --mode kv_tm        : Full vpopcntq KV Attention over cb_simhash2_10m.bin
 *   --mode raw_hv       : Same engine with random orthogonal 32/512 hypervectors (null control)
 *   --mode surface_copy : Exact-token surface word matching control (H1..H4 analog)
 *
 * STRICT 0-FP GUARANTEE: Zero floating-point types, math calls, or CPU instructions.
 *
 * Compile:
 *   gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native kv_attn_tm.c -o kv_attn_tm
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define VOCAB_SIZE     8192
#define CONCEPT_M      512
#define CONCEPT_WORDS  8
#define CONCEPT_HALF   256
#define CONCEPT_K_HALF 16
#define CLAUSE_L       16
#define MAX_HEADS      4
#define MAX_BUCKETS    64
#define MAX_W          2048
#define Q_MAX          8
#define STOP_ID        21
#define KV_WIN         6
#define TA_CLAMP       127
#define W_CLAMP        63
#define MAX_TICKS      4
#define MAGIC_CB51     0x43423531U
#define MAGIC_W3EP     0x57334550U

#define MODE_KV_TM        0
#define MODE_RAW_HV       1
#define MODE_SURFACE_COPY 2

/* ---------- Pure-Integer Timing & PRNG ---------- */

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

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
    return x * 2685821657736338717ULL;
}

static void *xalloc(size_t nbytes) {
    void *p = NULL;
    size_t sz = ((nbytes + 31ULL) / 32ULL) * 32ULL;
    if (sz == 0) sz = 32;
    if (posix_memalign(&p, 32, sz) != 0 || !p) {
        fprintf(stderr, "OOM requesting %zu bytes\n", nbytes);
        exit(1);
    }
    memset(p, 0, sz);
    return p;
}

/* ---------- 512-Bit Bitboard Primitives (Pure Integer + Hardware POPCNT) ---------- */

static inline int bit512_get(const uint64_t b[CONCEPT_WORDS], int idx) {
    return (int)((b[idx >> 6] >> (idx & 63)) & 1ULL);
}

static inline void bit512_set(uint64_t b[CONCEPT_WORDS], int idx) {
    b[idx >> 6] |= (1ULL << (idx & 63));
}

static inline void bit512_zero(uint64_t b[CONCEPT_WORDS]) {
    for (int w = 0; w < CONCEPT_WORDS; w++) b[w] = 0ULL;
}

static inline void bit512_copy(uint64_t dst[CONCEPT_WORDS], const uint64_t src[CONCEPT_WORDS]) {
    for (int w = 0; w < CONCEPT_WORDS; w++) dst[w] = src[w];
}

static inline void bit512_or(uint64_t dst[CONCEPT_WORDS], const uint64_t src[CONCEPT_WORDS]) {
    for (int w = 0; w < CONCEPT_WORDS; w++) dst[w] |= src[w];
}

static inline void bit512_rotL(const uint64_t src[CONCEPT_WORDS], uint64_t dst[CONCEPT_WORDS], int sh) {
    int rsh = 64 - sh;
    for (int w = 0; w < CONCEPT_WORDS; w++) {
        uint64_t prev = src[(w - 1) & 7];
        dst[w] = (src[w] << sh) | (prev >> rsh);
    }
}

static inline int popcnt512_and(const uint64_t a[CONCEPT_WORDS], const uint64_t b[CONCEPT_WORDS]) {
    int s = 0;
    s += __builtin_popcountll(a[0] & b[0]);
    s += __builtin_popcountll(a[1] & b[1]);
    s += __builtin_popcountll(a[2] & b[2]);
    s += __builtin_popcountll(a[3] & b[3]);
    s += __builtin_popcountll(a[4] & b[4]);
    s += __builtin_popcountll(a[5] & b[5]);
    s += __builtin_popcountll(a[6] & b[6]);
    s += __builtin_popcountll(a[7] & b[7]);
    return s;
}

static inline int popcnt512_bits(const uint64_t a[CONCEPT_WORDS]) {
    int s = 0;
    for (int w = 0; w < CONCEPT_WORDS; w++) s += __builtin_popcountll(a[w]);
    return s;
}

static void select_topk_i32_seg(const int32_t *scores, int offset, int len, int k, uint64_t out[CONCEPT_WORDS]) {
    int32_t top_v[32];
    int     top_i[32];
    for (int r = 0; r < k; r++) { top_v[r] = -2147483647; top_i[r] = -1; }
    int32_t min_v = -2147483647;
    int min_p = 0;
    for (int i = 0; i < len; i++) {
        int32_t v = scores[offset + i];
        if (v > min_v) {
            top_v[min_p] = v;
            top_i[min_p] = offset + i;
            min_v = top_v[0];
            min_p = 0;
            for (int r = 1; r < k; r++) {
                if (top_v[r] < min_v) { min_v = top_v[r]; min_p = r; }
            }
        }
    }
    for (int r = 0; r < k; r++) {
        if (top_i[r] >= 0) bit512_set(out, top_i[r]);
    }
}

static void i32_votes_to_split_code(const int32_t votes[CONCEPT_M], uint64_t out[CONCEPT_WORDS]) {
    bit512_zero(out);
    select_topk_i32_seg(votes, 0,            CONCEPT_HALF, CONCEPT_K_HALF, out);
    select_topk_i32_seg(votes, CONCEPT_HALF, CONCEPT_HALF, CONCEPT_K_HALF, out);
}

/* ---------- Codebook & Pure-Integer K-Medoids Concept Routing ---------- */

static int load_codebook(const char *path, uint64_t codes[VOCAB_SIZE][CONCEPT_WORDS]) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open codebook %s\n", path); return -1; }
    uint32_t hdr[3];
    if (fread(hdr, sizeof(uint32_t), 3, f) != 3 ||
        hdr[0] != MAGIC_CB51 || hdr[1] != VOCAB_SIZE || hdr[2] != CONCEPT_M) {
        fprintf(stderr, "ERROR: bad codebook header in %s\n", path);
        fclose(f);
        return -1;
    }
    if (fread(codes, sizeof(uint64_t), (size_t)VOCAB_SIZE * CONCEPT_WORDS, f) !=
        (size_t)VOCAB_SIZE * CONCEPT_WORDS) {
        fclose(f);
        return -1;
    }
    fclose(f);
    return 0;
}

static void gen_raw_hv_codebook(uint64_t codes[VOCAB_SIZE][CONCEPT_WORDS], uint64_t seed) {
    uint64_t st = seed ^ 0x4856524157353132ULL;
    for (int v = 0; v < VOCAB_SIZE; v++) {
        bit512_zero(codes[v]);
        /* 16 bits in [0..255] + 16 bits in [256..511] (exact density parity with cb_simhash2) */
        for (int seg = 0; seg < 2; seg++) {
            int placed = 0;
            while (placed < CONCEPT_K_HALF) {
                int b = seg * CONCEPT_HALF + (int)(splitmix64_next(&st) & 255ULL);
                if (!bit512_get(codes[v], b)) {
                    bit512_set(codes[v], b);
                    placed++;
                }
            }
        }
    }
}

/* Pure-integer balanced farthest-point medoids over z_static -> z_bkt[V] in [0..n_med-1] */
static void build_concept_routing(const uint64_t codes[VOCAB_SIZE][CONCEPT_WORDS],
                                  uint8_t z_bkt[VOCAB_SIZE], int n_med) {
    int med_id[64];
    int best_sim[VOCAB_SIZE];
    for (int v = 0; v < VOCAB_SIZE; v++) best_sim[v] = -1;
    /* Deterministic first medoid: first frequent content word */
    med_id[0] = 64;
    for (int m = 1; m < n_med; m++) {
        int prev = med_id[m - 1];
        int far_v = 2;
        int far_sim = 1000;
        for (int v = 2; v < 2048; v++) {
            int ov = popcnt512_and(codes[v], codes[prev]);
            if (ov > best_sim[v]) best_sim[v] = ov;
            if (best_sim[v] < far_sim) {
                far_sim = best_sim[v];
                far_v = v;
            }
        }
        med_id[m] = far_v;
    }
    for (int v = 0; v < VOCAB_SIZE; v++) {
        int best_m = 0;
        int best_ov = -1;
        for (int m = 0; m < n_med; m++) {
            int ov = popcnt512_and(codes[v], codes[med_id[m]]);
            if (ov > best_ov) { best_ov = ov; best_m = m; }
        }
        z_bkt[v] = (uint8_t)best_m;
    }
}

/* ---------- Episode Dataset Loader (.w3bin) ---------- */

typedef struct {
    uint32_t  n_ep;
    uint32_t  W;
    uint32_t  Q_max;
    uint16_t *ctx;        /* [n_ep * W] */
    uint16_t *qry;        /* [n_ep * Q_max] */
    uint16_t *q_len;      /* [n_ep] */
    uint16_t *target_tok; /* [n_ep] */
    uint16_t *target_pos; /* [n_ep] — diagnostics only, NEVER read during train/infer! */
    uint16_t *q_type;     /* [n_ep] — diagnostics only, NEVER read during train/infer! */
} EpisodeSet;

static int load_episodes(const char *path, EpisodeSet *ds) {
    memset(ds, 0, sizeof(*ds));
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open episodes %s\n", path); return -1; }
    uint32_t hdr[4];
    if (fread(hdr, sizeof(uint32_t), 4, f) != 4 || hdr[0] != MAGIC_W3EP || hdr[2] > MAX_W || hdr[3] != Q_MAX) {
        fprintf(stderr, "ERROR: invalid w3bin header in %s\n", path);
        fclose(f);
        return -1;
    }
    ds->n_ep  = hdr[1];
    ds->W     = hdr[2];
    ds->Q_max = hdr[3];
    ds->ctx        = (uint16_t *)xalloc((size_t)ds->n_ep * ds->W * sizeof(uint16_t));
    ds->qry        = (uint16_t *)xalloc((size_t)ds->n_ep * Q_MAX * sizeof(uint16_t));
    ds->q_len      = (uint16_t *)xalloc((size_t)ds->n_ep * sizeof(uint16_t));
    ds->target_tok = (uint16_t *)xalloc((size_t)ds->n_ep * sizeof(uint16_t));
    ds->target_pos = (uint16_t *)xalloc((size_t)ds->n_ep * sizeof(uint16_t));
    ds->q_type     = (uint16_t *)xalloc((size_t)ds->n_ep * sizeof(uint16_t));

    for (uint32_t e = 0; e < ds->n_ep; e++) {
        uint16_t meta[4];
        if (fread(ds->ctx + (size_t)e * ds->W, sizeof(uint16_t), ds->W, f) != ds->W ||
            fread(ds->qry + (size_t)e * Q_MAX, sizeof(uint16_t), Q_MAX, f) != Q_MAX ||
            fread(meta, sizeof(uint16_t), 4, f) != 4) {
            fprintf(stderr, "ERROR: truncated episode %u in %s\n", e, path);
            fclose(f);
            return -1;
        }
        ds->q_len[e]      = meta[0];
        ds->target_tok[e] = meta[1];
        ds->target_pos[e] = meta[2];
        ds->q_type[e]     = meta[3];
    }
    fclose(f);
    return 0;
}

static void free_episodes(EpisodeSet *ds) {
    free(ds->ctx); free(ds->qry); free(ds->q_len);
    free(ds->target_tok); free(ds->target_pos); free(ds->q_type);
    memset(ds, 0, sizeof(*ds));
}

/* ---------- Schema-Free KV Ring Buffer (64 B Key + 64 B Value per slot) ---------- */

typedef struct {
    int       W;
    uint16_t  tok[MAX_W];
    uint16_t  sent_id[MAX_W];
    uint64_t  key[MAX_W][CONCEPT_WORDS]; /* 64 B: left_or | rotL1(right_or) */
    uint64_t  val[MAX_W][CONCEPT_WORDS]; /* 64 B: z_static[tok[i]] */
} KVRing;

static void build_kv_ring(KVRing *ring, const uint16_t *ctx, int W,
                          const uint64_t codes[VOCAB_SIZE][CONCEPT_WORDS]) {
    ring->W = W;
    uint16_t sid = 0;
    for (int i = 0; i < W; i++) {
        uint16_t t = ctx[i];
        ring->tok[i] = t;
        if (t == 0) sid++;
        ring->sent_id[i] = sid;
        bit512_zero(ring->key[i]);
        if (t >= STOP_ID && t < VOCAB_SIZE) {
            bit512_copy(ring->val[i], codes[t]);
        } else {
            bit512_zero(ring->val[i]);
        }
    }

    /* Schema-free local directional Key pooling:
     *   left_or  = OR_{j in [i-KV_WIN..i-1], same span, content} z_static[ctx[j]]
     *   right_or = OR_{j in [i+1..i+KV_WIN], same span, content} z_static[ctx[j]]
     *   key[i]   = left_or | rotL1(right_or)
     * Online streaming equivalent: O(KV_WIN) bitwise ORs per token! */
    for (int i = 0; i < W; i++) {
        uint16_t ti = ctx[i];
        if (ti < STOP_ID || ti >= VOCAB_SIZE) continue;
        uint64_t left_or[CONCEPT_WORDS];
        uint64_t right_or[CONCEPT_WORDS];
        uint64_t right_rot[CONCEPT_WORDS];
        bit512_zero(left_or);
        bit512_zero(right_or);
        for (int off = 1; off <= KV_WIN; off++) {
            int j = i - off;
            if (j < 0 || ctx[j] == 0) break;
            if (ctx[j] >= STOP_ID && ctx[j] < VOCAB_SIZE) bit512_or(left_or, codes[ctx[j]]);
        }
        for (int off = 1; off <= KV_WIN; off++) {
            int j = i + off;
            if (j >= W || ctx[j] == 0) break;
            if (ctx[j] >= STOP_ID && ctx[j] < VOCAB_SIZE) bit512_or(right_or, codes[ctx[j]]);
        }
        bit512_rotL(right_or, right_rot, 1);
        for (int w = 0; w < CONCEPT_WORDS; w++) {
            ring->key[i][w] = left_or[w] | right_rot[w];
        }
    }
}

/* ---------- Multi-Head Concept-Routed Pure-Tsetlin Query Engine ---------- */

typedef struct {
    uint16_t lit_idx[CLAUSE_L];   /* bit indices in [0..511] covered by this clause */
    int8_t   ta_pos[CLAUSE_L];    /* [-127..+127], >= 0 means INCLUDE positive literal */
    int8_t   ta_neg[CLAUSE_L];    /* [-127..+127], >= 0 means INCLUDE negated literal */
    /* Pre-extracted up to 4 active literals for branchless L1 pre4 tol=0 prefilter */
    uint8_t  n_inc;
    uint16_t pre_idx[4];
    uint8_t  pre_pol[4];          /* 1 = positive, 0 = negated */
    uint8_t  consolidated;        /* 1 = matured & frozen against catastrophic forgetting */
    uint16_t updates;             /* update counter for maturity gate */
} Clause;

typedef struct {
    int      n_buckets;
    int      n_heads;
    int      c_per_head;
    int      total_clauses;
    int      max_inc;
    int      consolidate;
    int      cons_thresh;
    int      cons_min_upd;

    Clause  *clauses;             /* [total_clauses] */
    int8_t  *W_key;               /* [total_clauses * CONCEPT_M] */
    int8_t  *W_val;               /* [total_clauses * CONCEPT_M] */
    int8_t  *W_mode;              /* [total_clauses * 4]: g_L, g_R, g_exp, g_val */

    /* Online learned query-frame boilerplate masks (pure integer, 0 hardcoded words!) */
    uint32_t q_seen[MAX_BUCKETS];
    uint32_t q_bit_cnt[MAX_BUCKETS][CONCEPT_M];
    uint64_t q_boiler[MAX_BUCKETS][CONCEPT_WORDS];

    uint64_t codes[VOCAB_SIZE][CONCEPT_WORDS];
    uint8_t  z_bkt[VOCAB_SIZE];
    uint64_t rng;
} KVAttnTM;

static void clause_rebuild_pre4(Clause *cl) {
    int n = 0;
    for (int l = 0; l < CLAUSE_L; l++) {
        if (cl->ta_pos[l] >= 0) {
            if (n < 4) { cl->pre_idx[n] = cl->lit_idx[l]; cl->pre_pol[n] = 1; }
            n++;
        }
        if (cl->ta_neg[l] >= 0) {
            if (n < 4) { cl->pre_idx[n] = cl->lit_idx[l]; cl->pre_pol[n] = 0; }
            n++;
        }
    }
    cl->n_inc = (uint8_t)(n > 255 ? 255 : n);
}

static inline int clause_eval_tol0(const Clause *cl, const uint64_t x[CONCEPT_WORDS]) {
    int ni = (int)cl->n_inc;
    if (ni == 0) return 1;
    int m4 = ni < 4 ? ni : 4;
    for (int p = 0; p < m4; p++) {
        int b = bit512_get(x, (int)cl->pre_idx[p]);
        if (b != (int)cl->pre_pol[p]) return 0;
    }
    if (ni <= 4) return 1;
    for (int l = 0; l < CLAUSE_L; l++) {
        int b = bit512_get(x, (int)cl->lit_idx[l]);
        if (cl->ta_pos[l] >= 0 && !b) return 0;
        if (cl->ta_neg[l] >= 0 &&  b) return 0;
    }
    return 1;
}

static void kvtm_init(KVAttnTM *m, int n_buckets, int n_heads, int c_per_head,
                      int max_inc, int consolidate, int cons_thresh, int cons_min_upd,
                      uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->n_buckets     = n_buckets;
    m->n_heads       = n_heads;
    m->c_per_head    = c_per_head;
    m->total_clauses = n_buckets * n_heads * c_per_head;
    m->max_inc       = max_inc;
    m->consolidate   = consolidate;
    m->cons_thresh   = cons_thresh;
    m->cons_min_upd  = cons_min_upd;
    m->rng           = seed ^ 0x57334B56544D3031ULL;

    m->clauses = (Clause *)xalloc((size_t)m->total_clauses * sizeof(Clause));
    m->W_key   = (int8_t *)xalloc((size_t)m->total_clauses * CONCEPT_M);
    m->W_val   = (int8_t *)xalloc((size_t)m->total_clauses * CONCEPT_M);
    m->W_mode  = (int8_t *)xalloc((size_t)m->total_clauses * 4);

    uint64_t st = seed ^ 0xA5A5F0F012345678ULL;
    for (int c = 0; c < m->total_clauses; c++) {
        Clause *cl = &m->clauses[c];
        /* Sample L=16 distinct bit positions in [0..511] (8 in seg0, 8 in seg1) */
        for (int seg = 0; seg < 2; seg++) {
            for (int k = 0; k < CLAUSE_L / 2; k++) {
                int slot = seg * (CLAUSE_L / 2) + k;
                int cand;
                for (;;) {
                    cand = seg * CONCEPT_HALF + (int)(splitmix64_next(&st) & 255ULL);
                    int dup = 0;
                    for (int prev = seg * (CLAUSE_L / 2); prev < slot; prev++) {
                        if ((int)cl->lit_idx[prev] == cand) { dup = 1; break; }
                    }
                    if (!dup) break;
                }
                cl->lit_idx[slot] = (uint16_t)cand;
                /* Slight negative init so clauses start broad and specialize cleanly */
                cl->ta_pos[slot] = (int8_t)(-2 - (int)(splitmix64_next(&st) & 3ULL));
                cl->ta_neg[slot] = (int8_t)(-4 - (int)(splitmix64_next(&st) & 3ULL));
            }
        }
        clause_rebuild_pre4(cl);
        /* Neutral small symmetric initial mode weights (learned purely from data!) */
        m->W_mode[c * 4 + 0] = 4; /* g_L */
        m->W_mode[c * 4 + 1] = 4; /* g_R */
        m->W_mode[c * 4 + 2] = 2; /* g_exp */
        m->W_mode[c * 4 + 3] = 4; /* g_val */
    }
}

static void kvtm_free(KVAttnTM *m) {
    free(m->clauses); free(m->W_key); free(m->W_val); free(m->W_mode);
    memset(m, 0, sizeof(*m));
}

static size_t kvtm_footprint_bytes(const KVAttnTM *m) {
    size_t ta   = (size_t)m->total_clauses * (size_t)(CLAUSE_L * 2);
    size_t wk   = (size_t)m->total_clauses * CONCEPT_M;
    size_t wv   = (size_t)m->total_clauses * CONCEPT_M;
    size_t wm   = (size_t)m->total_clauses * 4;
    size_t qb   = (size_t)m->n_buckets * CONCEPT_WORDS * sizeof(uint64_t);
    size_t cb   = (size_t)VOCAB_SIZE * CONCEPT_WORDS * sizeof(uint64_t);
    return ta + wk + wv + wm + qb + cb;
}

static uint64_t kvtm_weight_hash(const KVAttnTM *m) {
    uint64_t h = 14695981039346656037ULL;
    for (int c = 0; c < m->total_clauses; c++) {
        for (int l = 0; l < CLAUSE_L; l++) {
            h ^= (uint64_t)(uint8_t)m->clauses[c].ta_pos[l]; h *= 1099511628211ULL;
            h ^= (uint64_t)(uint8_t)m->clauses[c].ta_neg[l]; h *= 1099511628211ULL;
        }
    }
    size_t nk = (size_t)m->total_clauses * CONCEPT_M;
    for (size_t i = 0; i < nk; i++) {
        h ^= (uint64_t)(uint8_t)m->W_key[i]; h *= 1099511628211ULL;
        h ^= (uint64_t)(uint8_t)m->W_val[i]; h *= 1099511628211ULL;
    }
    for (int i = 0; i < m->total_clauses * 4; i++) {
        h ^= (uint64_t)(uint8_t)m->W_mode[i]; h *= 1099511628211ULL;
    }
    for (int b = 0; b < m->n_buckets; b++) {
        for (int w = 0; w < CONCEPT_WORDS; w++) {
            h ^= m->q_boiler[b][w]; h *= 1099511628211ULL;
        }
    }
    return h;
}

/* ---------- Pure-Integer Forward Tick & Retrieval ---------- */

typedef struct {
    uint64_t Q_exp[MAX_HEADS][CONCEPT_WORDS];
    uint64_t Q_val[MAX_HEADS][CONCEPT_WORDS];
    int32_t  v_key[MAX_HEADS][CONCEPT_M];
    int32_t  v_val[MAX_HEADS][CONCEPT_M];
    int      g_L[MAX_HEADS], g_R[MAX_HEADS], g_exp[MAX_HEADS], g_val[MAX_HEADS];
    int      nfires[MAX_HEADS];
    uint8_t  fires[MAX_HEADS][64];
    int      bkt;
    int      best_slot;
    int      best_score;
    int32_t  slot_scores[MAX_W];
    int16_t  sL_arr[MAX_W];
    int16_t  sR_arr[MAX_W];
    int16_t  se_arr[MAX_HEADS][MAX_W];
    int16_t  sv_arr[MAX_HEADS][MAX_W];
} TickState;

static inline uint64_t hash_code512(const uint64_t c[CONCEPT_WORDS]) {
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    for (int w = 0; w < CONCEPT_WORDS; w++) {
        h ^= c[w] + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    }
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}

static inline int compute_query_bucket(const KVAttnTM *m, const uint16_t *qry, int q_len, int tick) {
    uint16_t q0 = (q_len > 0 && qry[0] < VOCAB_SIZE) ? qry[0] : 0;
    uint16_t q1 = (q_len > 1 && qry[1] < VOCAB_SIZE) ? qry[1] : 0;
    /* Pure unsupervised concept routing via k-medoids z_bkt + concept-bitboard hash (0 task IDs, 0 raw IDs!) */
    uint64_t h0 = hash_code512(m->codes[q0]);
    uint64_t h1 = hash_code512(m->codes[q1]);
    uint64_t h  = ((uint64_t)m->z_bkt[q0] << 16) ^ ((uint64_t)m->z_bkt[q1] << 8)
                ^ h0 ^ (h1 * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)tick * 0x517CC1B727220A95ULL);
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
    return (int)((h ^ (h >> 31)) & (uint64_t)(m->n_buckets - 1));
}

static void update_query_boiler(KVAttnTM *m, int bkt, const uint16_t *qry, int q_len) {
    /* Consolidate query boilerplate once bucket has matured (prevents continual drift) */
    if (m->consolidate && m->q_seen[bkt] >= 128U) return;
    uint64_t q_or[CONCEPT_WORDS];
    bit512_zero(q_or);
    for (int p = 0; p < q_len; p++) {
        uint16_t t = qry[p];
        if (t >= STOP_ID && t < VOCAB_SIZE) bit512_or(q_or, m->codes[t]);
    }
    m->q_seen[bkt]++;
    uint32_t seen = m->q_seen[bkt];
    /* Strict > 90% bit frequency: captures ONLY constant query-frame words, NEVER category bits! */
    uint32_t thresh = (seen * 9U) / 10U;
    bit512_zero(m->q_boiler[bkt]);
    for (int j = 0; j < CONCEPT_M; j++) {
        if (bit512_get(q_or, j)) m->q_bit_cnt[bkt][j]++;
        if (seen >= 16U && m->q_bit_cnt[bkt][j] > thresh) {
            bit512_set(m->q_boiler[bkt], j);
        }
    }
}

static void build_clean_query_content(const KVAttnTM *m, int bkt0,
                                      const uint16_t *qry, int q_len,
                                      uint64_t out[CONCEPT_WORDS]) {
    bit512_zero(out);
    int use_boiler = (m->q_seen[bkt0] >= 16U) ? 1 : 0;
    int kept = 0;
    for (int p = 0; p < q_len; p++) {
        uint16_t t = qry[p];
        if (t < STOP_ID || t >= VOCAB_SIZE) continue;
        /* Only filter tokens whose bits are >= 26/32 inside the >90%-constant query frame */
        if (use_boiler && popcnt512_and(m->codes[t], m->q_boiler[bkt0]) >= 26) continue;
        bit512_or(out, m->codes[t]);
        kept++;
    }
    if (kept == 0) {
        for (int p = 0; p < q_len; p++) {
            uint16_t t = qry[p];
            if (t >= STOP_ID && t < VOCAB_SIZE) bit512_or(out, m->codes[t]);
        }
    }
}

static void build_tick_query_input(const KVAttnTM *m, const uint16_t *qry, int q_len,
                                   int tick, const uint64_t z_mem[CONCEPT_WORDS],
                                   uint64_t x_q[CONCEPT_WORDS],
                                   uint64_t q_work_L[CONCEPT_WORDS],
                                   uint64_t q_work_R[CONCEPT_WORDS]) {
    /* Tsetlin input x_q: opening query cue (q[0] | rotL1(q[1])) + on tick>=1 rotL3(z_mem) */
    bit512_zero(x_q);
    if (q_len > 0 && qry[0] < VOCAB_SIZE) bit512_or(x_q, m->codes[qry[0]]);
    if (q_len > 1 && qry[1] < VOCAB_SIZE) {
        uint64_t r1[CONCEPT_WORDS];
        bit512_rotL(m->codes[qry[1]], r1, 1);
        bit512_or(x_q, r1);
    }
    if (tick > 0) {
        uint64_t r3[CONCEPT_WORDS];
        bit512_rotL(z_mem, r3, 3);
        bit512_or(x_q, r3);
    }

    /* Active content bitboard q_work_L:
     *   tick == 0: boilerplate-filtered query content tokens (100% learned online!)
     *   tick >= 1: z_mem retrieved from previous tick! */
    if (tick == 0) {
        int bkt0 = compute_query_bucket(m, qry, q_len, 0);
        build_clean_query_content(m, bkt0, qry, q_len, q_work_L);
    } else {
        bit512_copy(q_work_L, z_mem);
    }
    bit512_rotL(q_work_L, q_work_R, 1);
}

/* Execute one full KV-attention tick:
 *   1. Concept-routed Multi-Head Pure-Tsetlin clause evaluation -> Q_exp_h, Q_val_h, g_L..g_val
 *   2. Unconditional W-slot hardware POPCNT scan (0 FP, 0 slot skipping in latency loop)
 *   3. Winner-take-all slot selection (with Inhibition of Return across prior ticks when n_vis > 0) */
static void kvtm_forward_tick(const KVAttnTM *m, const KVRing *ring,
                              const uint16_t *qry, int q_len, int tick,
                              const uint64_t z_mem[CONCEPT_WORDS],
                              const uint16_t visited_sids[MAX_TICKS], int n_vis,
                              TickState *ts, int record_detail) {
    uint64_t x_q[CONCEPT_WORDS], q_work_L[CONCEPT_WORDS], q_work_R[CONCEPT_WORDS];
    build_tick_query_input(m, qry, q_len, tick, z_mem, x_q, q_work_L, q_work_R);

    int bkt = compute_query_bucket(m, qry, q_len, tick);
    ts->bkt = bkt;
    int H = m->n_heads;
    int C = m->c_per_head;

    int tot_gL = 0, tot_gR = 0;
    for (int h = 0; h < H; h++) {
        int base_c = (bkt * H + h) * C;
        int32_t *vk = ts->v_key[h];
        int32_t *vv = ts->v_val[h];
        memset(vk, 0, CONCEPT_M * sizeof(int32_t));
        memset(vv, 0, CONCEPT_M * sizeof(int32_t));
        int32_t sum_m[4] = {0, 0, 0, 0};
        int nf = 0;

        for (int ci = 0; ci < C; ci++) {
            int c = base_c + ci;
            int f = clause_eval_tol0(&m->clauses[c], x_q);
            ts->fires[h][ci] = (uint8_t)f;
            if (!f) continue;
            nf++;
            const int8_t *wk = m->W_key + (size_t)c * CONCEPT_M;
            const int8_t *wv = m->W_val + (size_t)c * CONCEPT_M;
            for (int j = 0; j < CONCEPT_M; j++) {
                vk[j] += (int32_t)wk[j];
                vv[j] += (int32_t)wv[j];
            }
            const int8_t *wm = m->W_mode + (size_t)c * 4;
            sum_m[0] += (int32_t)wm[0];
            sum_m[1] += (int32_t)wm[1];
            sum_m[2] += (int32_t)wm[2];
            sum_m[3] += (int32_t)wm[3];
        }
        ts->nfires[h] = nf;

        /* Normalize integer gains into [0..32] */
        int denom = (nf > 0) ? (nf * 2) : 2;
        int gL = (sum_m[0] > 0) ? (sum_m[0] / denom) : 0;
        int gR = (sum_m[1] > 0) ? (sum_m[1] / denom) : 0;
        int ge = (sum_m[2] > 0) ? (sum_m[2] / denom) : 0;
        int gv = (sum_m[3] > 0) ? (sum_m[3] / denom) : 0;
        if (gL > 32) gL = 32;
        if (gR > 32) gR = 32;
        if (ge > 32) ge = 32;
        if (gv > 32) gv = 32;
        ts->g_L[h] = gL; ts->g_R[h] = gR; ts->g_exp[h] = ge; ts->g_val[h] = gv;
        tot_gL += gL;
        tot_gR += gR;

        i32_votes_to_split_code(vk, ts->Q_exp[h]);
        i32_votes_to_split_code(vv, ts->Q_val[h]);
    }

    /* Full unconditional W-slot hardware POPCNT scan (0 FP, 0 skipping) */
    int W = ring->W;
    int best_i = 0;
    int best_sc = -2147483647;

    if (!record_detail) {
        const int g_e0 = ts->g_exp[0], g_v0 = ts->g_val[0];
        const int g_e1 = (H > 1) ? ts->g_exp[1] : 0, g_v1 = (H > 1) ? ts->g_val[1] : 0;
        const int g_e2 = (H > 2) ? ts->g_exp[2] : 0, g_v2 = (H > 2) ? ts->g_val[2] : 0;
        const int g_e3 = (H > 3) ? ts->g_exp[3] : 0, g_v3 = (H > 3) ? ts->g_val[3] : 0;

        for (int i = 0; i < W; i++) {
            const uint64_t *ki = ring->key[i];
            const uint64_t *vi = ring->val[i];
            int sc = tot_gL * popcnt512_and(q_work_L, ki)
                   + tot_gR * popcnt512_and(q_work_R, ki)
                   + g_e0   * popcnt512_and(ts->Q_exp[0], ki)
                   + g_v0   * popcnt512_and(ts->Q_val[0], vi);
            if (H > 1) {
                sc += g_e1 * popcnt512_and(ts->Q_exp[1], ki)
                    + g_v1 * popcnt512_and(ts->Q_val[1], vi);
            }
            if (H > 2) {
                sc += g_e2 * popcnt512_and(ts->Q_exp[2], ki)
                    + g_v2 * popcnt512_and(ts->Q_val[2], vi);
            }
            if (H > 3) {
                sc += g_e3 * popcnt512_and(ts->Q_exp[3], ki)
                    + g_v3 * popcnt512_and(ts->Q_val[3], vi);
            }
            /* Inhibition of Return (multi-tick only): suppress already-visited <eos> spans */
            if (n_vis > 0) {
                uint16_t sid = ring->sent_id[i];
                for (int u = 0; u < n_vis; u++) {
                    if (sid == visited_sids[u]) { sc = -1000000; break; }
                }
            }
            if (sc > best_sc) {
                best_sc = sc;
                best_i = i;
            }
        }
    } else {
        for (int i = 0; i < W; i++) {
            const uint64_t *ki = ring->key[i];
            const uint64_t *vi = ring->val[i];
            int sL = popcnt512_and(q_work_L, ki);
            int sR = popcnt512_and(q_work_R, ki);
            ts->sL_arr[i] = (int16_t)sL;
            ts->sR_arr[i] = (int16_t)sR;
            int sc = tot_gL * sL + tot_gR * sR;
            for (int h = 0; h < H; h++) {
                int se = popcnt512_and(ts->Q_exp[h], ki);
                int sv = popcnt512_and(ts->Q_val[h], vi);
                ts->se_arr[h][i] = (int16_t)se;
                ts->sv_arr[h][i] = (int16_t)sv;
                sc += ts->g_exp[h] * se + ts->g_val[h] * sv;
            }
            if (n_vis > 0) {
                uint16_t sid = ring->sent_id[i];
                for (int u = 0; u < n_vis; u++) {
                    if (sid == visited_sids[u]) { sc = -1000000; break; }
                }
            }
            ts->slot_scores[i] = sc;
            if (sc > best_sc) {
                best_sc = sc;
                best_i = i;
            }
        }
    }
    ts->best_slot  = best_i;
    ts->best_score = best_sc;
}

/* ---------- Schema-Free Local Target Slot Discovery (0 Bridge Labels, 0 Backprop!) ---------- */

static inline int sym_popcnt_val_to_key(const uint64_t val[CONCEPT_WORDS],
                                        const uint64_t key[CONCEPT_WORDS]) {
    int s0 = popcnt512_and(val, key);
    uint64_t vr[CONCEPT_WORDS];
    bit512_rotL(val, vr, 1);
    int s1 = popcnt512_and(vr, key);
    return (s0 > s1) ? s0 : s1;
}

static void discover_local_targets(const KVAttnTM *m, const KVRing *ring,
                                   const uint16_t *qry, int q_len, uint16_t target_tok,
                                   int K, int i_star[MAX_TICKS]) {
    int W = ring->W;
    const uint64_t *z_tgt = m->codes[target_tok];

    /* Final tick: exact local target slot i* = argmax_i POPCNT(Value[i], z_target) */
    int best_last = 0;
    int best_ov = -1;
    for (int i = 0; i < W; i++) {
        if (ring->tok[i] < STOP_ID) continue;
        int ov = popcnt512_and(ring->val[i], z_tgt);
        if (ov > best_ov) { best_ov = ov; best_last = i; }
    }
    i_star[K - 1] = best_last;
    if (K == 1) return;

    /* Per-context token frequency tf[i]: downweights repeated boilerplate verbs/preps (0 schemas!) */
    uint8_t slot_tf[MAX_W];
    for (int i = 0; i < W; i++) {
        uint16_t ti = ring->tok[i];
        if (ti < STOP_ID) { slot_tf[i] = 255; continue; }
        int cnt = 0;
        for (int j = 0; j < W; j++) if (ring->tok[j] == ti) cnt++;
        slot_tf[i] = (uint8_t)(cnt > 15 ? 15 : cnt);
    }

    /* Clean Tick-0 query content bitboard + rotL1 */
    uint64_t qw0[CONCEPT_WORDS], qw0_r[CONCEPT_WORDS];
    int bkt0 = compute_query_bucket(m, qry, q_len, 0);
    build_clean_query_content(m, bkt0, qry, q_len, qw0);
    bit512_rotL(qw0, qw0_r, 1);

    uint16_t sid_final = ring->sent_id[best_last];

    if (K == 2) {
        int best_j = 0;
        int best_sc = -1;
        for (int j = 0; j < W; j++) {
            if (ring->tok[j] < STOP_ID) continue;
            if (ring->sent_id[j] == sid_final) continue;
            int bo = sym_popcnt_val_to_key(ring->val[j], ring->key[best_last]);
            int b0 = popcnt512_and(qw0,   ring->key[j]);
            int b1 = popcnt512_and(qw0_r, ring->key[j]);
            int bi = (b0 > b1) ? b0 : b1;
            int tf = (int)slot_tf[j];
            /* TF-IDF product score: requires BOTH strong query->bridge AND bridge->final! */
            int sc = (bo * bi * 8) / (tf * tf);
            if (sc > best_sc) { best_sc = sc; best_j = j; }
        }
        i_star[0] = best_j;
        return;
    }

    /* K == 3: exact 2-bridge TF-IDF product backward chaining via Top-24 Tick-0 anchors */
    int cand_idx[24], cand_bi[24];
    for (int r = 0; r < 24; r++) { cand_idx[r] = -1; cand_bi[r] = -1; }
    for (int j = 0; j < W; j++) {
        if (ring->tok[j] < STOP_ID || ring->sent_id[j] == sid_final) continue;
        int b0 = popcnt512_and(qw0,   ring->key[j]);
        int b1 = popcnt512_and(qw0_r, ring->key[j]);
        int bi = (b0 > b1) ? b0 : b1;
        int tf = (int)slot_tf[j];
        int bi_idf = (bi * 16) / (tf * tf);
        int min_p = 0;
        for (int r = 1; r < 24; r++) if (cand_bi[r] < cand_bi[min_p]) min_p = r;
        if (bi_idf > cand_bi[min_p]) { cand_bi[min_p] = bi_idf; cand_idx[min_p] = j; }
    }

    if (K == 3) {
        int best_j1 = 0, best_j0 = 0;
        int64_t best_tot = -1;
        for (int j1 = 0; j1 < W; j1++) {
            if (ring->tok[j1] < STOP_ID || ring->sent_id[j1] == sid_final) continue;
            int tf1 = (int)slot_tf[j1];
            int bo2 = sym_popcnt_val_to_key(ring->val[j1], ring->key[best_last]);
            if (bo2 < 5) continue;
            int best_m = -1;
            int64_t best_sub = -1;
            for (int r = 0; r < 24; r++) {
                int j0 = cand_idx[r];
                if (j0 < 0 || ring->sent_id[j0] == ring->sent_id[j1]) continue;
                int bo1 = sym_popcnt_val_to_key(ring->val[j0], ring->key[j1]);
                int64_t sub = (int64_t)bo1 * (int64_t)cand_bi[r];
                if (sub > best_sub) { best_sub = sub; best_m = j0; }
            }
            if (best_m >= 0) {
                int64_t tot = ((int64_t)bo2 * best_sub) / (int64_t)(tf1 * tf1);
                if (tot > best_tot) { best_tot = tot; best_j1 = j1; best_j0 = best_m; }
            }
        }
        i_star[0] = best_j0;
        i_star[1] = best_j1;
    } else {
        /* K == 4 fallback: chain greedily backward with TF-IDF penalty */
        for (int t = K - 2; t >= 0; t--) {
            uint16_t sid_next = ring->sent_id[i_star[t + 1]];
            int best_j = 0, best_sc = -1;
            for (int j = 0; j < W; j++) {
                if (ring->tok[j] < STOP_ID || ring->sent_id[j] == sid_next) continue;
                int bo = sym_popcnt_val_to_key(ring->val[j], ring->key[i_star[t + 1]]);
                int tf = (int)slot_tf[j];
                int sc = (bo * 16) / (tf * tf);
                if (t == 0) {
                    int b0 = popcnt512_and(qw0, ring->key[j]);
                    int b1 = popcnt512_and(qw0_r, ring->key[j]);
                    int bi = (b0 > b1) ? b0 : b1;
                    sc = (bo * bi * 8) / (tf * tf);
                }
                if (sc > best_sc) { best_sc = sc; best_j = j; }
            }
            i_star[t] = best_j;
        }
    }
}

/* ---------- Pure-Integer Local Tsetlin Update (0 FP, 0 Backprop) ---------- */

static inline int8_t clamp_i8(int v, int lo, int hi) {
    if (v < lo) return (int8_t)lo;
    if (v > hi) return (int8_t)hi;
    return (int8_t)v;
}

static void kvtm_update_clause_ta(Clause *cl, const uint64_t x[CONCEPT_WORDS],
                                  int type1, int max_inc, uint64_t *rng) {
    if (cl->consolidated) return;
    if (type1) {
        /* Type I: reinforce matching literals up to Occam cap max_inc */
        int cur_inc = (int)cl->n_inc;
        for (int l = 0; l < CLAUSE_L; l++) {
            int b = bit512_get(x, (int)cl->lit_idx[l]);
            uint64_t r = xorshift64star(rng);
            if (b) {
                if (cl->ta_pos[l] < 0) {
                    if (cur_inc < max_inc && (r & 3ULL) == 0ULL) {
                        cl->ta_pos[l]++;
                        if (cl->ta_pos[l] >= 0) cur_inc++;
                    }
                } else if (cl->ta_pos[l] < TA_CLAMP && (r & 1ULL) == 0ULL) {
                    cl->ta_pos[l]++;
                }
                if (cl->ta_neg[l] > -TA_CLAMP && (r & 7ULL) == 0ULL) {
                    cl->ta_neg[l]--;
                }
            } else {
                /* Sparse x_q (~10% active bits): mostly include positive cues, rarely negated */
                if (cl->ta_neg[l] < 0) {
                    if (cur_inc < max_inc && (r & 31ULL) == 0ULL) {
                        cl->ta_neg[l]++;
                        if (cl->ta_neg[l] >= 0) cur_inc++;
                    }
                } else if (cl->ta_neg[l] < TA_CLAMP && (r & 3ULL) == 0ULL) {
                    cl->ta_neg[l]++;
                }
                if (cl->ta_pos[l] > -TA_CLAMP && (r & 7ULL) == 0ULL) {
                    cl->ta_pos[l]--;
                }
            }
        }
    } else {
        /* Type II: combat false firing by pushing an excluded false literal toward INCLUDE */
        int cur_inc = (int)cl->n_inc;
        for (int l = 0; l < CLAUSE_L; l++) {
            int b = bit512_get(x, (int)cl->lit_idx[l]);
            uint64_t r = xorshift64star(rng);
            if (!b) {
                if (cl->ta_pos[l] < 0 && cur_inc < max_inc && (r & 3ULL) == 0ULL) {
                    cl->ta_pos[l]++;
                    if (cl->ta_pos[l] >= 0) cur_inc++;
                }
            } else {
                if (cl->ta_neg[l] < 0 && cur_inc < max_inc && (r & 7ULL) == 0ULL) {
                    cl->ta_neg[l]++;
                    if (cl->ta_neg[l] >= 0) cur_inc++;
                }
            }
        }
    }
    clause_rebuild_pre4(cl);
    if (cl->updates < 65000) cl->updates++;
}

static void kvtm_check_consolidation(KVAttnTM *m, Clause *cl) {
    if (!m->consolidate || cl->consolidated) return;
    if ((int)cl->updates < m->cons_min_upd) return;
    int sum_abs = 0;
    for (int l = 0; l < CLAUSE_L; l++) {
        int vp = cl->ta_pos[l]; if (vp < 0) vp = -vp;
        int vn = cl->ta_neg[l]; if (vn < 0) vn = -vn;
        sum_abs += vp + vn;
    }
    int mean_abs = sum_abs / (CLAUSE_L * 2);
    if (mean_abs >= m->cons_thresh) {
        cl->consolidated = 1;
    }
}

static void kvtm_train_episode(KVAttnTM *m, const KVRing *ring,
                               const uint16_t *qry, int q_len, uint16_t target_tok,
                               int K, int teacher_force, TickState *ts) {
    int bkt0 = compute_query_bucket(m, qry, q_len, 0);
    update_query_boiler(m, bkt0, qry, q_len);

    int i_star[MAX_TICKS];
    discover_local_targets(m, ring, qry, q_len, target_tok, K, i_star);

    uint64_t z_mem[CONCEPT_WORDS];
    bit512_zero(z_mem);
    uint16_t visited_sids[MAX_TICKS];
    int n_vis = 0;
    int H = m->n_heads;
    int C = m->c_per_head;
    int W = ring->W;
    const int T_MARG = 64;

    for (int t = 0; t < K; t++) {
        uint64_t x_q[CONCEPT_WORDS], q_work_L[CONCEPT_WORDS], q_work_R[CONCEPT_WORDS];
        build_tick_query_input(m, qry, q_len, t, z_mem, x_q, q_work_L, q_work_R);
        kvtm_forward_tick(m, ring, qry, q_len, t, z_mem, visited_sids, n_vis, ts, 1);

        int ist = i_star[t];
        const uint64_t *key_star = ring->key[ist];
        const uint64_t *val_star = ring->val[ist];
        int sc_star = ts->slot_scores[ist];

        /* Find hardest negative slot i_neg != i* (same-token duplicates & visited spans excluded) */
        int ineg = -1;
        int sc_neg = -2147483647;
        for (int i = 0; i < W; i++) {
            if (i == ist || ring->tok[i] < STOP_ID) continue;
            if (ring->tok[i] == ring->tok[ist]) continue;
            if (ts->slot_scores[i] > sc_neg) {
                sc_neg = ts->slot_scores[i];
                ineg = i;
            }
        }
        if (ineg < 0) ineg = (ist == 0) ? 1 : 0;

        int margin_viol = (sc_star <= sc_neg + 256) ? 1 : 0;
        int dL = (int)ts->sL_arr[ist] - (int)ts->sL_arr[ineg];
        int dR = (int)ts->sR_arr[ist] - (int)ts->sR_arr[ineg];
        const uint64_t *val_neg = ring->val[ineg];

        int bkt = ts->bkt;
        for (int h = 0; h < H; h++) {
            int base_c = (bkt * H + h) * C;
            int nf = ts->nfires[h];
            int de = (int)ts->se_arr[h][ist] - (int)ts->se_arr[h][ineg];
            int dv = (int)ts->sv_arr[h][ist] - (int)ts->sv_arr[h][ineg];

            /* 1. Mode gain weights W_mode (pure-integer margin agreement between i* and i_neg) */
            if (margin_viol && nf > 0) {
                for (int ci = 0; ci < C; ci++) {
                    if (!ts->fires[h][ci]) continue;
                    int c = base_c + ci;
                    if (m->clauses[c].consolidated) continue;
                    int8_t *wm = m->W_mode + (size_t)c * 4;
                    if (dL > 0) wm[0] = clamp_i8((int)wm[0] + 1, 0, W_CLAMP);
                    else if (dL < 0) wm[0] = clamp_i8((int)wm[0] - 1, 0, W_CLAMP);
                    if (dR > 0) wm[1] = clamp_i8((int)wm[1] + 1, 0, W_CLAMP);
                    else if (dR < 0) wm[1] = clamp_i8((int)wm[1] - 1, 0, W_CLAMP);
                    if (de > 0) wm[2] = clamp_i8((int)wm[2] + 1, 0, W_CLAMP);
                    else if (de < 0) wm[2] = clamp_i8((int)wm[2] - 1, 0, W_CLAMP);
                    if (dv > 0) wm[3] = clamp_i8((int)wm[3] + 1, 0, W_CLAMP);
                    else if (dv < 0) wm[3] = clamp_i8((int)wm[3] - 1, 0, W_CLAMP);
                }
            }

            /* 2. Exact 8:1 Bayesian Tsetlin update on W_val (toward val_star, away from val_neg) */
            if (nf > 0) {
                int v_shift = (nf >= 16) ? 2 : (nf >= 8) ? 1 : 0;
                for (int j = 0; j < CONCEPT_M; j++) {
                    int yv = bit512_get(val_star, j);
                    int vn = bit512_get(val_neg, j);
                    /* Always update positives + hard-neg bits; sample random negatives 1/8 */
                    if (!yv && !(margin_viol && vn)) {
                        if ((xorshift64star(&m->rng) & 7ULL) != 0ULL) continue;
                    }
                    int32_t v = ts->v_val[h][j] >> v_shift;
                    if (v > T_MARG) v = T_MARG;
                    if (v < -T_MARG) v = -T_MARG;
                    int p_upd = yv ? (T_MARG - v) : (T_MARG + v);
                    if (p_upd <= 0) continue;
                    if ((int)(xorshift64star(&m->rng) & 127ULL) >= p_upd) continue;
                    int step = yv ? +1 : -1;
                    for (int ci = 0; ci < C; ci++) {
                        if (!ts->fires[h][ci]) continue;
                        int c = base_c + ci;
                        if (m->clauses[c].consolidated) continue;
                        int8_t *w = &m->W_val[(size_t)c * CONCEPT_M + j];
                        *w = clamp_i8((int)(*w) + step, -W_CLAMP, W_CLAMP);
                    }
                }

                /* 3. Exact 4:1 Bayesian Tsetlin update on W_key (toward key_star) */
                for (int j = 0; j < CONCEPT_M; j++) {
                    int yk = bit512_get(key_star, j);
                    if (!yk && (xorshift64star(&m->rng) & 3ULL) != 0ULL) continue;
                    int32_t v = ts->v_key[h][j] >> v_shift;
                    if (v > T_MARG) v = T_MARG;
                    if (v < -T_MARG) v = -T_MARG;
                    int p_upd = yk ? (T_MARG - v) : (T_MARG + v);
                    if (p_upd <= 0) continue;
                    if ((int)(xorshift64star(&m->rng) & 127ULL) >= p_upd) continue;
                    int step = yk ? +1 : -1;
                    for (int ci = 0; ci < C; ci++) {
                        if (!ts->fires[h][ci]) continue;
                        int c = base_c + ci;
                        if (m->clauses[c].consolidated) continue;
                        int8_t *w = &m->W_key[(size_t)c * CONCEPT_M + j];
                        *w = clamp_i8((int)(*w) + step, -W_CLAMP, W_CLAMP);
                    }
                }
            }

            /* 4. Pure Tsetlin Type I / Type II TA updates with lateral inhibition & consolidation */
            int target_nf = (C / 2 > 4) ? (C / 2) : 4;
            for (int ci = 0; ci < C; ci++) {
                int c = base_c + ci;
                Clause *cl = &m->clauses[c];
                if (cl->consolidated) continue;
                int f = (int)ts->fires[h][ci];
                if (f) {
                    if (margin_viol && nf > target_nf && (xorshift64star(&m->rng) & 3ULL) == 0ULL) {
                        kvtm_update_clause_ta(cl, x_q, 0, m->max_inc, &m->rng);
                    } else if ((xorshift64star(&m->rng) & 1ULL) == 0ULL) {
                        kvtm_update_clause_ta(cl, x_q, 1, m->max_inc, &m->rng);
                    }
                    kvtm_check_consolidation(m, cl);
                } else {
                    if (nf < target_nf && (xorshift64star(&m->rng) & 7ULL) == 0ULL) {
                        for (int l = 0; l < CLAUSE_L; l++) {
                            int b = bit512_get(x_q, (int)cl->lit_idx[l]);
                            if (cl->ta_pos[l] >= 0 && !b && cl->ta_pos[l] > -TA_CLAMP) cl->ta_pos[l]--;
                            if (cl->ta_neg[l] >= 0 &&  b && cl->ta_neg[l] > -TA_CLAMP) cl->ta_neg[l]--;
                        }
                        clause_rebuild_pre4(cl);
                    }
                }
            }
        }

        /* Advance working memory z_mem & Inhibition of Return for next tick */
        if (t + 1 < K) {
            int next_src = teacher_force ? ist : ts->best_slot;
            bit512_copy(z_mem, ring->val[next_src]);
            visited_sids[n_vis++] = ring->sent_id[next_src];
        }
    }
}

/* ---------- Exact Surface Copy Control (--mode surface_copy, H1..H4 analog) ---------- */

static uint16_t eval_surface_copy_episode(const uint16_t *ctx, int W,
                                          const uint16_t *qry, int q_len) {
    /* Look for exact content-token matches (tok >= STOP_ID) of any query word in ctx,
     * and return the nearest neighboring content word inside the same <eos> span.
     * Represents raw-token H1..H4 / exact-surface POPCNT copy attention. */
    int best_slot = -1;
    int best_hits = 0;
    for (int i = 0; i < W; i++) {
        uint16_t ti = ctx[i];
        if (ti < STOP_ID) continue;
        int hits = 0;
        for (int off = -KV_WIN; off <= KV_WIN; off++) {
            if (off == 0) continue;
            int j = i + off;
            if (j < 0 || j >= W || ctx[j] == 0) continue;
            int crossed = 0;
            int step = (off > 0) ? 1 : -1;
            for (int p = i + step; p != j; p += step) {
                if (ctx[p] == 0) { crossed = 1; break; }
            }
            if (crossed) continue;
            for (int q = 0; q < q_len; q++) {
                if (qry[q] >= STOP_ID && ctx[j] == qry[q]) { hits++; break; }
            }
        }
        if (hits > best_hits) { best_hits = hits; best_slot = i; }
    }
    if (best_slot < 0) {
        for (int i = 0; i < W; i++) if (ctx[i] >= STOP_ID) return ctx[i];
        return 0;
    }
    return ctx[best_slot];
}

/* ---------- Evaluation & Latency Benchmarking (Pure Integer) ---------- */

typedef struct {
    int64_t exact_pct_x100;   /* e.g. 9250 = 92.50% */
    int64_t ov_x100;          /* mean POPCNT(z_pred, z_tgt) * 100 (out of 3200) */
    int64_t lat_ns_total;     /* mean ns per episode (ring build + K ticks) */
    int64_t lat_ns_scan;      /* mean ns per episode (K ticks KV scan only, apples-to-apples KV cache!) */
    int64_t n_ep;
    int64_t n_correct;
    int64_t per_type_ok[8];
    int64_t per_type_n[8];
} EvalStats;

static void eval_dataset(const KVAttnTM *m, const EpisodeSet *ds, int mode, int K,
                         EvalStats *out, int bench_reps) {
    memset(out, 0, sizeof(*out));
    out->n_ep = (int64_t)ds->n_ep;
    KVRing *ring = (KVRing *)xalloc(sizeof(KVRing));
    TickState *ts = (TickState *)xalloc(sizeof(TickState));

    int64_t sum_ov = 0;
    uint64_t tot_ns = 0;
    uint64_t scan_ns = 0;

    for (uint32_t e = 0; e < ds->n_ep; e++) {
        const uint16_t *ctx = ds->ctx + (size_t)e * ds->W;
        const uint16_t *qry = ds->qry + (size_t)e * Q_MAX;
        int q_len = (int)ds->q_len[e];
        uint16_t tgt = ds->target_tok[e];
        uint16_t qt  = ds->q_type[e];

        uint16_t pred_tok = 0;
        uint64_t t0 = now_ns();
        if (mode == MODE_SURFACE_COPY) {
            uint64_t ts0 = now_ns();
            for (int r = 0; r < bench_reps; r++) {
                pred_tok = eval_surface_copy_episode(ctx, (int)ds->W, qry, q_len);
            }
            uint64_t ts1 = now_ns();
            scan_ns += (ts1 - ts0) / (uint64_t)bench_reps;
            tot_ns  += (ts1 - t0)  / (uint64_t)bench_reps;
        } else {
            build_kv_ring(ring, ctx, (int)ds->W, m->codes);
            uint64_t ts0 = now_ns();
            for (int r = 0; r < bench_reps; r++) {
                uint64_t z_mem[CONCEPT_WORDS];
                bit512_zero(z_mem);
                uint16_t visited_sids[MAX_TICKS];
                int n_vis = 0;
                for (int t = 0; t < K; t++) {
                    kvtm_forward_tick(m, ring, qry, q_len, t, z_mem, visited_sids, n_vis, ts, 0);
                    bit512_copy(z_mem, ring->val[ts->best_slot]);
                    visited_sids[n_vis++] = ring->sent_id[ts->best_slot];
                }
                pred_tok = ring->tok[ts->best_slot];
            }
            uint64_t ts1 = now_ns();
            uint64_t per_scan = (ts1 - ts0) / (uint64_t)bench_reps;
            uint64_t build_t  = ts0 - t0;
            scan_ns += per_scan;
            tot_ns  += build_t + per_scan;
        }

        int ok = (pred_tok == tgt) ? 1 : 0;
        out->n_correct += ok;
        if (qt < 8) { out->per_type_n[qt]++; out->per_type_ok[qt] += ok; }
        if (pred_tok < VOCAB_SIZE && tgt < VOCAB_SIZE) {
            sum_ov += popcnt512_and(m->codes[pred_tok], m->codes[tgt]);
        }
    }

    if (ds->n_ep > 0) {
        out->exact_pct_x100 = (out->n_correct * 10000LL) / (int64_t)ds->n_ep;
        out->ov_x100        = (sum_ov * 100LL) / (int64_t)ds->n_ep;
        out->lat_ns_total   = (int64_t)(tot_ns  / ds->n_ep);
        out->lat_ns_scan    = (int64_t)(scan_ns / ds->n_ep);
    }
    free(ring);
    free(ts);
}

static void kvtm_diag_stats(const KVAttnTM *m, int64_t *polar_x100, int64_t *cons_pct_x100, int64_t *inc_x100) {
    int64_t sum_abs = 0, n_cons = 0, sum_inc = 0;
    for (int c = 0; c < m->total_clauses; c++) {
        const Clause *cl = &m->clauses[c];
        if (cl->consolidated) n_cons++;
        sum_inc += cl->n_inc;
        for (int l = 0; l < CLAUSE_L; l++) {
            int vp = cl->ta_pos[l]; if (vp < 0) vp = -vp;
            int vn = cl->ta_neg[l]; if (vn < 0) vn = -vn;
            sum_abs += vp + vn;
        }
    }
    *polar_x100    = (sum_abs * 100LL) / ((int64_t)m->total_clauses * CLAUSE_L * 2);
    *cons_pct_x100 = (n_cons  * 10000LL) / (int64_t)m->total_clauses;
    *inc_x100      = (sum_inc * 100LL) / (int64_t)m->total_clauses;
}

static void print_eval_line(const char *tag, const EvalStats *st) {
    printf("EVAL %s ACC=%lld.%02lld%% (%lld/%lld) OV=%lld.%02lld/32 SCAN_US=%lld.%02lld TOT_US=%lld.%02lld\n",
           tag,
           (long long)(st->exact_pct_x100 / 100), (long long)(st->exact_pct_x100 % 100),
           (long long)st->n_correct, (long long)st->n_ep,
           (long long)(st->ov_x100 / 100), (long long)(st->ov_x100 % 100),
           (long long)(st->lat_ns_scan  / 1000), (long long)((st->lat_ns_scan  % 1000) / 10),
           (long long)(st->lat_ns_total / 1000), (long long)((st->lat_ns_total % 1000) / 10));
    /* Per-type breakdown */
    int any = 0;
    for (int q = 0; q < 8; q++) if (st->per_type_n[q] > 0) any = 1;
    if (any) {
        printf("  BY_TYPE %s:", tag);
        for (int q = 0; q < 8; q++) {
            if (st->per_type_n[q] > 0) {
                int64_t p = (st->per_type_ok[q] * 1000LL) / st->per_type_n[q];
                printf(" t%d=%lld.%lld%%", q, (long long)(p / 10), (long long)(p % 10));
            }
        }
        printf("\n");
    }
}

static void train_epochs(KVAttnTM *m, const EpisodeSet *ds, int epochs, int K,
                         const char *label) {
    KVRing *ring = (KVRing *)xalloc(sizeof(KVRing));
    TickState *ts = (TickState *)xalloc(sizeof(TickState));
    uint32_t *order = (uint32_t *)xalloc((size_t)ds->n_ep * sizeof(uint32_t));
    for (uint32_t i = 0; i < ds->n_ep; i++) order[i] = i;

    for (int ep = 0; ep < epochs; ep++) {
        /* Deterministic Fisher-Yates shuffle */
        for (uint32_t i = ds->n_ep - 1; i > 0; i--) {
            uint32_t j = (uint32_t)(xorshift64star(&m->rng) % (uint64_t)(i + 1));
            uint32_t tmp = order[i]; order[i] = order[j]; order[j] = tmp;
        }
        /* Teacher-force intermediate bridge ticks for first half of epochs, then free-run! */
        int tf = (K > 1 && ep < (epochs + 1) / 2) ? 1 : 0;
        for (uint32_t idx = 0; idx < ds->n_ep; idx++) {
            uint32_t e = order[idx];
            const uint16_t *ctx = ds->ctx + (size_t)e * ds->W;
            const uint16_t *qry = ds->qry + (size_t)e * Q_MAX;
            build_kv_ring(ring, ctx, (int)ds->W, m->codes);
            kvtm_train_episode(m, ring, qry, (int)ds->q_len[e], ds->target_tok[e], K, tf, ts);
        }
        int64_t pol, cons, inc;
        kvtm_diag_stats(m, &pol, &cons, &inc);
        printf("TRAIN %s ep=%d/%d tf=%d POLAR=%lld.%02lld INC=%lld.%02lld CONS=%lld.%02lld%%\n",
               label, ep + 1, epochs, tf,
               (long long)(pol / 100), (long long)(pol % 100),
               (long long)(inc / 100), (long long)(inc % 100),
               (long long)(cons / 100), (long long)(cons % 100));
    }

    free(ring);
    free(ts);
    free(order);
}

/* ---------- Main CLI ---------- */

int main(int argc, char **argv) {
    const char *cb_path       = "concept-tm/data/cb_simhash2_10m.bin";
    const char *train_path    = NULL;
    const char *val_path      = NULL;
    const char *test_path     = NULL;
    const char *test2_path    = NULL;
    const char *domA_tr = NULL, *domA_te = NULL;
    const char *domB_tr = NULL, *domB_te = NULL;
    const char *domC_tr = NULL, *domC_te = NULL;
    const char *mode_str      = "kv_tm";
    const char *json_out      = NULL;

    int n_buckets    = 32;
    int n_heads      = 4;
    int c_per_head   = 24;
    int max_inc      = 6;
    int epochs       = 4;
    int K_ticks      = 1;
    int consolidate  = 0;
    int cons_thresh  = 18;
    int cons_min_upd = 40;
    int bench_reps   = 5;
    uint64_t seed    = 42;

    for (int i = 1; i < argc; i++) {
        if      (!strcmp(argv[i], "--cb")           && i + 1 < argc) cb_path      = argv[++i];
        else if (!strcmp(argv[i], "--mode")         && i + 1 < argc) mode_str     = argv[++i];
        else if (!strcmp(argv[i], "--train")        && i + 1 < argc) train_path   = argv[++i];
        else if (!strcmp(argv[i], "--val")          && i + 1 < argc) val_path     = argv[++i];
        else if (!strcmp(argv[i], "--test")         && i + 1 < argc) test_path    = argv[++i];
        else if (!strcmp(argv[i], "--test2")        && i + 1 < argc) test2_path   = argv[++i];
        else if (!strcmp(argv[i], "--domA-train")   && i + 1 < argc) domA_tr      = argv[++i];
        else if (!strcmp(argv[i], "--domA-test")    && i + 1 < argc) domA_te      = argv[++i];
        else if (!strcmp(argv[i], "--domB-train")   && i + 1 < argc) domB_tr      = argv[++i];
        else if (!strcmp(argv[i], "--domB-test")    && i + 1 < argc) domB_te      = argv[++i];
        else if (!strcmp(argv[i], "--domC-train")   && i + 1 < argc) domC_tr      = argv[++i];
        else if (!strcmp(argv[i], "--domC-test")    && i + 1 < argc) domC_te      = argv[++i];
        else if (!strcmp(argv[i], "--buckets")      && i + 1 < argc) n_buckets    = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--heads")        && i + 1 < argc) n_heads      = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--clauses")      && i + 1 < argc) c_per_head   = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-inc")      && i + 1 < argc) max_inc      = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--epochs")       && i + 1 < argc) epochs       = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ticks")        && i + 1 < argc) K_ticks      = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--consolidate")  && i + 1 < argc) consolidate  = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cons-thresh")  && i + 1 < argc) cons_thresh  = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cons-min-upd") && i + 1 < argc) cons_min_upd = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bench-reps")   && i + 1 < argc) bench_reps   = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed")         && i + 1 < argc) seed         = (uint64_t)atoll(argv[++i]);
        else if (!strcmp(argv[i], "--json")         && i + 1 < argc) json_out     = argv[++i];
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }

    int mode = MODE_KV_TM;
    if (!strcmp(mode_str, "raw_hv")) mode = MODE_RAW_HV;
    else if (!strcmp(mode_str, "surface_copy")) mode = MODE_SURFACE_COPY;
    else if (strcmp(mode_str, "kv_tm") != 0) { fprintf(stderr, "Bad --mode %s\n", mode_str); return 1; }
    if (n_heads < 1 || n_heads > MAX_HEADS || c_per_head < 1 || c_per_head > 64 ||
        K_ticks < 1 || K_ticks > MAX_TICKS || (n_buckets & (n_buckets - 1)) != 0 || n_buckets > MAX_BUCKETS) {
        fprintf(stderr, "Invalid hyperparameters\n");
        return 1;
    }

    KVAttnTM *m = (KVAttnTM *)xalloc(sizeof(KVAttnTM));
    kvtm_init(m, n_buckets, n_heads, c_per_head, max_inc, consolidate, cons_thresh, cons_min_upd, seed);

    if (mode == MODE_RAW_HV) {
        gen_raw_hv_codebook(m->codes, seed);
    } else {
        if (load_codebook(cb_path, m->codes) != 0) return 1;
    }
    build_concept_routing(m->codes, m->z_bkt, 32);

    size_t fp_bytes = kvtm_footprint_bytes(m);
    int64_t mib_x100 = (int64_t)((fp_bytes * 100ULL) / 1048576ULL);
    printf("CONFIG mode=%s B=%d H=%d C=%d totC=%d K=%d epochs=%d cons=%d(th=%d,u=%d) FOOTPRINT=%zuB(%lld.%02lldMiB) seed=%llu\n",
           mode_str, n_buckets, n_heads, c_per_head, m->total_clauses, K_ticks, epochs,
           consolidate, cons_thresh, cons_min_upd, fp_bytes,
           (long long)(mib_x100 / 100), (long long)(mib_x100 % 100), (unsigned long long)seed);

    uint64_t t_start = now_ns();
    uint64_t train_ns = 0;

    /* Continual A -> B -> C mode */
    if (domA_tr && domB_tr && domC_tr) {
        EpisodeSet trA, teA, trB, teB, trC, teC;
        if (load_episodes(domA_tr, &trA) || load_episodes(domA_te, &teA) ||
            load_episodes(domB_tr, &trB) || load_episodes(domB_te, &teB) ||
            load_episodes(domC_tr, &trC) || load_episodes(domC_te, &teC)) return 1;

        EvalStats a_at_a, a_at_b, b_at_b, a_at_c, b_at_c, c_at_c;
        uint64_t tt0 = now_ns();
        if (mode != MODE_SURFACE_COPY) train_epochs(m, &trA, epochs, K_ticks, "DomA");
        train_ns += now_ns() - tt0;
        eval_dataset(m, &teA, mode, K_ticks, &a_at_a, bench_reps);
        print_eval_line("A@A", &a_at_a);

        tt0 = now_ns();
        if (mode != MODE_SURFACE_COPY) train_epochs(m, &trB, epochs, K_ticks, "DomB");
        train_ns += now_ns() - tt0;
        eval_dataset(m, &teA, mode, K_ticks, &a_at_b, 1);
        eval_dataset(m, &teB, mode, K_ticks, &b_at_b, bench_reps);
        print_eval_line("A@B", &a_at_b);
        print_eval_line("B@B", &b_at_b);

        tt0 = now_ns();
        if (mode != MODE_SURFACE_COPY) train_epochs(m, &trC, epochs, K_ticks, "DomC");
        train_ns += now_ns() - tt0;
        eval_dataset(m, &teA, mode, K_ticks, &a_at_c, bench_reps);
        eval_dataset(m, &teB, mode, K_ticks, &b_at_c, 1);
        eval_dataset(m, &teC, mode, K_ticks, &c_at_c, bench_reps);
        print_eval_line("A@C", &a_at_c);
        print_eval_line("B@C", &b_at_c);
        print_eval_line("C@C", &c_at_c);

        int64_t fgt_a = a_at_a.exact_pct_x100 - a_at_c.exact_pct_x100;
        int64_t fgt_b = b_at_b.exact_pct_x100 - b_at_c.exact_pct_x100;
        int64_t avg3  = (a_at_c.exact_pct_x100 + b_at_c.exact_pct_x100 + c_at_c.exact_pct_x100) / 3;
        int64_t pol, cons, inc;
        kvtm_diag_stats(m, &pol, &cons, &inc);
        uint64_t wh = kvtm_weight_hash(m);
        int64_t tr_ms = (int64_t)(train_ns / 1000000ULL);

        printf("CONTINUAL_SUMMARY AVG3=%lld.%02lld%% FGT_A=%s%lld.%02lld%% FGT_B=%s%lld.%02lld%% CONS=%lld.%02lld%% TRAIN_MS=%lld WEIGHT_HASH=0x%016llx\n",
               (long long)(avg3 / 100), (long long)(avg3 % 100),
               (fgt_a < 0) ? "-" : "+", (long long)((fgt_a < 0 ? -fgt_a : fgt_a) / 100), (long long)((fgt_a < 0 ? -fgt_a : fgt_a) % 100),
               (fgt_b < 0) ? "-" : "+", (long long)((fgt_b < 0 ? -fgt_b : fgt_b) / 100), (long long)((fgt_b < 0 ? -fgt_b : fgt_b) % 100),
               (long long)(cons / 100), (long long)(cons % 100),
               (long long)tr_ms, (unsigned long long)wh);

        if (json_out) {
            FILE *jf = fopen(json_out, "w");
            if (jf) {
                fprintf(jf,
                    "{\n"
                    "  \"mode\": \"%s\", \"B\": %d, \"H\": %d, \"C\": %d, \"K\": %d, \"epochs\": %d,\n"
                    "  \"consolidate\": %d, \"cons_thresh\": %d, \"footprint_bytes\": %zu,\n"
                    "  \"train_ms\": %lld, \"polar_x100\": %lld, \"cons_pct_x100\": %lld,\n"
                    "  \"A_at_A\": %lld, \"A_at_B\": %lld, \"B_at_B\": %lld,\n"
                    "  \"A_at_C\": %lld, \"B_at_C\": %lld, \"C_at_C\": %lld,\n"
                    "  \"avg3_x100\": %lld, \"fgt_A_x100\": %lld, \"fgt_B_x100\": %lld,\n"
                    "  \"scan_ns\": %lld, \"tot_ns\": %lld, \"weight_hash\": \"0x%016llx\"\n"
                    "}\n",
                    mode_str, n_buckets, n_heads, c_per_head, K_ticks, epochs,
                    consolidate, cons_thresh, fp_bytes,
                    (long long)tr_ms, (long long)pol, (long long)cons,
                    (long long)a_at_a.exact_pct_x100, (long long)a_at_b.exact_pct_x100, (long long)b_at_b.exact_pct_x100,
                    (long long)a_at_c.exact_pct_x100, (long long)b_at_c.exact_pct_x100, (long long)c_at_c.exact_pct_x100,
                    (long long)avg3, (long long)fgt_a, (long long)fgt_b,
                    (long long)a_at_c.lat_ns_scan, (long long)a_at_c.lat_ns_total, (unsigned long long)wh);
                fclose(jf);
            }
        }
        free_episodes(&trA); free_episodes(&teA);
        free_episodes(&trB); free_episodes(&teB);
        free_episodes(&trC); free_episodes(&teC);
    } else {
        /* Standard Train + Eval mode (Task 1 & Task 2) */
        if (train_path && mode != MODE_SURFACE_COPY) {
            EpisodeSet tr;
            if (load_episodes(train_path, &tr)) return 1;
            uint64_t tt0 = now_ns();
            train_epochs(m, &tr, epochs, K_ticks, "TrainA");
            train_ns = now_ns() - tt0;
            free_episodes(&tr);
        }
        EvalStats st_val, st_test, st_test2;
        memset(&st_val, 0, sizeof(st_val));
        memset(&st_test, 0, sizeof(st_test));
        memset(&st_test2, 0, sizeof(st_test2));

        if (val_path) {
            EpisodeSet ds;
            if (load_episodes(val_path, &ds)) return 1;
            eval_dataset(m, &ds, mode, K_ticks, &st_val, 1);
            print_eval_line("VAL_A", &st_val);
            free_episodes(&ds);
        }
        if (test_path) {
            EpisodeSet ds;
            if (load_episodes(test_path, &ds)) return 1;
            eval_dataset(m, &ds, mode, K_ticks, &st_test, bench_reps);
            print_eval_line("TEST_B", &st_test);
            free_episodes(&ds);
        }
        if (test2_path) {
            EpisodeSet ds;
            if (load_episodes(test2_path, &ds)) return 1;
            eval_dataset(m, &ds, mode, K_ticks, &st_test2, bench_reps);
            print_eval_line("TEST_B2", &st_test2);
            free_episodes(&ds);
        }

        int64_t pol, cons, inc;
        kvtm_diag_stats(m, &pol, &cons, &inc);
        uint64_t wh = kvtm_weight_hash(m);
        int64_t tr_ms = (int64_t)(train_ns / 1000000ULL);
        int64_t all_ms = (int64_t)((now_ns() - t_start) / 1000000ULL);
        printf("SUMMARY TRAIN_MS=%lld ALL_MS=%lld POLAR=%lld.%02lld INC=%lld.%02lld WEIGHT_HASH=0x%016llx\n",
               (long long)tr_ms, (long long)all_ms,
               (long long)(pol / 100), (long long)(pol % 100),
               (long long)(inc / 100), (long long)(inc % 100),
               (unsigned long long)wh);

        if (json_out) {
            FILE *jf = fopen(json_out, "w");
            if (jf) {
                fprintf(jf,
                    "{\n"
                    "  \"mode\": \"%s\", \"B\": %d, \"H\": %d, \"C\": %d, \"K\": %d, \"epochs\": %d,\n"
                    "  \"footprint_bytes\": %zu, \"train_ms\": %lld, \"polar_x100\": %lld, \"inc_x100\": %lld,\n"
                    "  \"val_acc_x100\": %lld, \"val_ov_x100\": %lld,\n"
                    "  \"test_acc_x100\": %lld, \"test_ov_x100\": %lld, \"test_scan_ns\": %lld, \"test_tot_ns\": %lld,\n"
                    "  \"test2_acc_x100\": %lld, \"test2_ov_x100\": %lld, \"test2_scan_ns\": %lld, \"test2_tot_ns\": %lld,\n"
                    "  \"weight_hash\": \"0x%016llx\"\n"
                    "}\n",
                    mode_str, n_buckets, n_heads, c_per_head, K_ticks, epochs,
                    fp_bytes, (long long)tr_ms, (long long)pol, (long long)inc,
                    (long long)st_val.exact_pct_x100, (long long)st_val.ov_x100,
                    (long long)st_test.exact_pct_x100, (long long)st_test.ov_x100,
                    (long long)st_test.lat_ns_scan, (long long)st_test.lat_ns_total,
                    (long long)st_test2.exact_pct_x100, (long long)st_test2.ov_x100,
                    (long long)st_test2.lat_ns_scan, (long long)st_test2.lat_ns_total,
                    (unsigned long long)wh);
                fclose(jf);
            }
        }
    }

    kvtm_free(m);
    free(m);
    return 0;
}
