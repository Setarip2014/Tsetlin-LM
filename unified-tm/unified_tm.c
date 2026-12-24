/*
 * unified_tm.c — Unified Autoregressive Concept-KV Tsetlin Language Model
 *                (0 FP, 0 backprop, 0 Adam, 0 BPTT; bit-exact deterministic)
 *
 * Three verified C99 organs welded into ONE autoregressive word-8192 generator (~13.9 MiB,
 * size-matched below the 14.49 MiB FP32 Causal Transformer opponent):
 *
 *   1. tm_ctx (Wall 2.5, reused verbatim from concept-tm/concept_tm.c, causal + concept-routed):
 *        continuously predicts z_ctx (32-of-512 concept bitboard of the NEXT word) from
 *        (x_t, x_t-1, x_t-2, slow topic bundle). Guides the concept-sorted output tree via
 *        per-node concept signatures U_NSIG, drives Head V, and feeds dense plane PL_CTX.
 *   2. Schema-Free Directional KV Attention (Wall 3 lineage, strictly causal, W = 512..2048):
 *        ring of content-word slots with directional left/right context keys (lkey, rkey),
 *        immediate predecessor ids, and dual-window incremental count-trees (long W, short 64).
 *        - Head L : local semantic induction (slot predecessor vs current clause content).
 *        - Head V : contextual concept pointer (z_ctx vs slot value codes).
 *        - Head Q0 / Q1 (--ticks 1..2): concept-routed Pure-Tsetlin multi-tick query engine
 *          with online learned boilerplate filtering (0 hardcoded words), learned directional
 *          gains (g_L, g_R, g_val) + Value filter Q_val, hardware POPCNT scan over the full
 *          ring, Inhibition of Return across ticks, and local first-order zero-backprop
 *          training (direct match, backward POPCNT chaining, and non-extractive semantic match).
 *   3. Dual-Key MoE Tsetlin Generator (hd-tm lineage):
 *        two routed clause tables (Table A keyed by x_t, Table B keyed by x_t-1 or prior clause
 *        cue at sentence boundaries) reading dense OR-pooled planes of
 *        [lag0..lag3 || z_ctx || z_mem(L, V, Q0, Q1) || meta], combined with space-saving
 *        4-gram count-state cells, dual-window KV cache attention, concept-tree prior from
 *        z_ctx, and directional copy gates on the 13-depth concept-sorted vocabulary tree.
 *        End-to-end maturity consolidation (--consolidate 1) protects all three organs jointly
 *        with zero task IDs and zero replay buffers.
 *
 * Compile: gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native unified_tm.c -o unified_tm
 */

#define CONCEPT_TM_NO_MAIN
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../concept-tm/concept_tm.c"

#define U_DEPTH      13
#define U_NODES      (VOCAB_SIZE - 1)
#define U_NSIG_MAXD  10
#define U_NSIG_NODES ((1 << (U_NSIG_MAXD + 1)) - 1)   /* 2047 nodes (depths 0..10) */
#define U_PLANES     10
#define U_PLANE_W    512
#define U_SLOTS      16
#define U_MAXB       256
#define U_MAXC       512
#define U_MAXW       4096
#define U_KVWIN      4
#define U_QWIN       8
#define U_STOP       24
#define U_HEADS      4
#define U_LVLS       16
#define U_TA_MAX     31
#define U_TA_MIN     (-32)
#define U_LOGIT_MAX  1023
#define U_FRAC       4
#define U_FMAX       (U_LOGIT_MAX << U_FRAC)
#define U_OR_GROUP   11

/* Wall-3 learned query engine geometry (512 tagged buckets x 2 clauses x 2 ticks = 2048 clauses, ~1.1 MiB) */
#define U_QB         512
#define U_QC         2
#define U_QLIT       8
#define U_QTICKS     2
#define U_QMAXINC    4
#define U_QTA_MAX    63
#define U_QTA_MIN    (-64)

enum {
    PL_LAG0 = 0, PL_LAG1, PL_LAG2, PL_LAG3,
    PL_CTX, PL_MEML, PL_MEMV, PL_MEMQ0, PL_MEMQ1, PL_META
};
enum { HD_L = 0, HD_V = 1, HD_Q0 = 2, HD_Q1 = 3 };

/* ---------- integer LUTs (strictly 0 FP) ---------- */

static int32_t  U_SIG[2 * (U_LOGIT_MAX + 1)];   /* Q6 base-2 odds -> P(bit=1) in Q12 */
static uint32_t U_CE[4097];                     /* -lg2(p/4096) in Q16 */
static uint8_t  U_WLEN[VOCAB_SIZE];             /* vocab word length + 1 (bytes) */
static uint8_t  U_IDF[VOCAB_SIZE];              /* integer corpus rarity rank in [0..20] */
static int16_t  U_CLO[32][32];                  /* Q6 lg2((2*n1+1)/(2*n0+1)) count odds */

static uint64_t u_isqrt(uint64_t x) {
    uint64_t r = 0, bit = 1ULL << 62;
    while (bit > x) bit >>= 2;
    while (bit) {
        if (x >= r + bit) { x -= r + bit; r = (r >> 1) + bit; } else r >>= 1;
        bit >>= 2;
    }
    return r;
}

static uint32_t u_lg2_q16(uint64_t x) {
    int e = 63 - __builtin_clzll(x);
    uint64_t m = (e >= 30) ? (x >> (e - 30)) : (x << (30 - e));
    uint32_t frac = 0;
    for (int b = 15; b >= 0; b--) {
        m = (m * m) >> 30;
        if (m >= (2ULL << 30)) { m >>= 1; frac |= 1U << b; }
    }
    return ((uint32_t)e << 16) + frac;
}

static void u_init_luts(void) {
    /* r[k] = 2^(1/2^(k+1)) in Q30 via repeated integer square roots */
    uint64_t r[6];
    uint64_t prev = 2ULL << 30;
    for (int k = 0; k < 6; k++) { r[k] = u_isqrt(prev << 30); prev = r[k]; }
    uint64_t p2[64];
    for (int f = 0; f < 64; f++) {
        uint64_t v = 1ULL << 30;
        for (int k = 0; k < 6; k++) if ((f >> (5 - k)) & 1) v = (v * r[k]) >> 30;
        p2[f] = v;
    }
    for (int x = 0; x <= U_LOGIT_MAX; x++) {
        uint64_t e = ((1ULL << 60) / p2[x & 63]) >> (x >> 6);
        uint64_t p = ((uint64_t)4096 << 30) / ((1ULL << 30) + e);
        if (p < 1) p = 1;
        if (p > 4095) p = 4095;
        U_SIG[U_LOGIT_MAX + 1 + x] = (int32_t)p;
        int32_t pn = 4096 - (int32_t)p;
        if (pn < 1) pn = 1;
        if (x > 0) U_SIG[U_LOGIT_MAX + 1 - x] = pn;
    }
    U_SIG[0] = U_SIG[1];
    U_CE[0] = 12U << 16;
    for (int p = 1; p <= 4096; p++) U_CE[p] = (12U << 16) - u_lg2_q16((uint64_t)p);
    for (int a = 0; a < 32; a++)
        for (int b = 0; b < 32; b++)
            U_CLO[a][b] = (int16_t)(((int32_t)u_lg2_q16((uint64_t)(2 * b + 1)) -
                                     (int32_t)u_lg2_q16((uint64_t)(2 * a + 1))) / 1024);
}

static inline int u_sig(int32_t logit) {
    if (logit > U_LOGIT_MAX) logit = U_LOGIT_MAX;
    if (logit < -U_LOGIT_MAX) logit = -U_LOGIT_MAX;
    return U_SIG[logit + U_LOGIT_MAX + 1];
}

static inline uint64_t u_mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline int u_clamp(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

static inline void u_rotL(const uint64_t src[CONCEPT_WORDS], uint64_t dst[CONCEPT_WORDS], int shift) {
    int ws = (shift >> 6) & 7;
    int bs = shift & 63;
    for (int w = 0; w < CONCEPT_WORDS; w++) {
        int s1 = (w - ws) & 7;
        int s2 = (w - ws - 1) & 7;
        dst[w] = bs ? ((src[s1] << bs) | (src[s2] >> (64 - bs))) : src[s1];
    }
}

/* ---------- configuration ---------- */

typedef struct {
    int use_ctx, use_kv, ticks, W, B, C, wlog, nclog, epochs;
    int consolidate, cons_thresh, cons_min_upd;
    int ta_cap, k_nf, M, rollout_len;
    int ngram, wscale, wstep, bstep, gstep, nfstep, nfw_init, lr_decay, wnorm;
    int cache, short_win, l_thresh, v_thresh, ctx_tree;
    size_t max_train;
    uint64_t seed;
    int ctx_B, ctx_C, ctx_cons_thresh;
} UCfg;

/* ---------- concept-sorted vocabulary tree + subtree concept signatures ---------- */

static uint16_t U_LEAF2W[VOCAB_SIZE];
static uint16_t U_W2LEAF[VOCAB_SIZE];
static uint64_t U_NSIG[U_NSIG_NODES][2][CONCEPT_WORDS];

static void u_tree_split(uint16_t *ids, int n, const uint64_t codes[VOCAB_SIZE][CONCEPT_WORDS]) {
    if (n <= 1) return;
    int p1 = 0;
    for (int i = 1; i < n; i++) if (ids[i] < ids[p1]) p1 = i;
    int p2 = -1, best = 1 << 30;
    for (int i = 0; i < n; i++) {
        if (i == p1) continue;
        int o = popcnt512_and(codes[ids[i]], codes[ids[p1]]);
        if (o < best || (o == best && ids[i] < ids[p2])) { best = o; p2 = i; }
    }
    uint16_t a = ids[p1], b = ids[p2];
    int32_t *sc = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    for (int i = 0; i < n; i++)
        sc[i] = popcnt512_and(codes[ids[i]], codes[a]) - popcnt512_and(codes[ids[i]], codes[b]);
    uint16_t *tmp = (uint16_t *)malloc((size_t)n * sizeof(uint16_t));
    int k = 0;
    for (int s = 32; s >= -32; s--)
        for (int i = 0; i < n; i++) if (sc[i] == s) tmp[k++] = ids[i];
    memcpy(ids, tmp, (size_t)n * sizeof(uint16_t));
    free(tmp); free(sc);
    u_tree_split(ids, n / 2, codes);
    u_tree_split(ids + n / 2, n / 2, codes);
}

static void u_subtree_top32(const uint64_t codes[VOCAB_SIZE][CONCEPT_WORDS], int lo, int hi,
                            uint64_t out[CONCEPT_WORDS]) {
    int32_t cnt[CONCEPT_M];
    memset(cnt, 0, sizeof(cnt));
    for (int l = lo; l < hi; l++) {
        uint16_t w = U_LEAF2W[l];
        for (int ww = 0; ww < CONCEPT_WORDS; ww++) {
            uint64_t m = codes[w][ww];
            while (m) {
                int j = (ww << 6) + __builtin_ctzll(m);
                m &= m - 1ULL;
                cnt[j]++;
            }
        }
    }
    memset(out, 0, CONCEPT_WORDS * sizeof(uint64_t));
    uint8_t picked[CONCEPT_M];
    memset(picked, 0, sizeof(picked));
    for (int k = 0; k < CONCEPT_K; k++) {
        int best = -1, bv = -1;
        for (int j = 0; j < CONCEPT_M; j++) {
            if (!picked[j] && cnt[j] > bv) { bv = cnt[j]; best = j; }
        }
        if (best < 0 || bv <= 0) break;
        picked[best] = 1;
        out[best >> 6] |= 1ULL << (best & 63);
    }
}

static void u_build_tree(const uint64_t codes[VOCAB_SIZE][CONCEPT_WORDS]) {
    for (int v = 0; v < VOCAB_SIZE; v++) U_LEAF2W[v] = (uint16_t)v;
    u_tree_split(U_LEAF2W, VOCAB_SIZE, codes);
    for (int l = 0; l < VOCAB_SIZE; l++) U_W2LEAF[U_LEAF2W[l]] = (uint16_t)l;
    for (int d = 0; d <= U_NSIG_MAXD; d++) {
        int width = 1 << d;
        int span = VOCAB_SIZE >> d;
        int half = span >> 1;
        for (int p = 0; p < width; p++) {
            int n = (1 << d) - 1 + p;
            int lo = p * span;
            u_subtree_top32(codes, lo, lo + half, U_NSIG[n][0]);
            u_subtree_top32(codes, lo + half, lo + span, U_NSIG[n][1]);
        }
    }
}

static inline int u_node(int d, uint32_t leaf) { return (1 << d) - 1 + (int)(leaf >> (U_DEPTH - d)); }
static inline int u_bit(int d, uint32_t leaf) { return (int)((leaf >> (U_DEPTH - 1 - d)) & 1U); }

/* ---------- dense OR-pooled concept planes ---------- */

typedef struct {
    uint16_t grp_of[CONCEPT_M][24];
    uint8_t  n_grp[CONCEPT_M];
    uint8_t *dense;
} UDense;

static void u_dense_init(UDense *d, const uint64_t codes[VOCAB_SIZE][CONCEPT_WORDS], uint64_t seed) {
    memset(d->n_grp, 0, sizeof(d->n_grp));
    uint64_t st = seed ^ 0xD3E5E0F1A2B3C4D5ULL;
    for (int g = 0; g < U_PLANE_W; g++) {
        int got = 0, guard = 0;
        while (got < U_OR_GROUP && guard++ < 1000) {
            int j = (int)(splitmix64_next(&st) & (CONCEPT_M - 1));
            if (d->n_grp[j] >= 24) continue;
            int dup = 0;
            for (int q = 0; q < d->n_grp[j]; q++) if (d->grp_of[j][q] == g) dup = 1;
            if (dup) continue;
            d->grp_of[j][d->n_grp[j]++] = (uint16_t)g;
            got++;
        }
    }
    d->dense = (uint8_t *)alloc_aligned_zero(64, (size_t)VOCAB_SIZE * U_PLANE_W);
    for (int v = 0; v < VOCAB_SIZE; v++) {
        uint8_t *o = d->dense + (size_t)v * U_PLANE_W;
        for (int w = 0; w < CONCEPT_WORDS; w++) {
            uint64_t m = codes[v][w];
            while (m) {
                int j = (w << 6) + __builtin_ctzll(m);
                m &= m - 1ULL;
                for (int q = 0; q < d->n_grp[j]; q++) o[d->grp_of[j][q]] = 1U;
            }
        }
    }
}

static void u_dense_of_code(const UDense *d, const uint64_t code[CONCEPT_WORDS], uint8_t out[U_PLANE_W]) {
    memset(out, 0, U_PLANE_W);
    for (int w = 0; w < CONCEPT_WORDS; w++) {
        uint64_t m = code[w];
        while (m) {
            int j = (w << 6) + __builtin_ctzll(m);
            m &= m - 1ULL;
            for (int q = 0; q < d->n_grp[j]; q++) out[d->grp_of[j][q]] = 1U;
        }
    }
}

/* ---------- generator clause pools ---------- */

typedef struct {
    int B, C;
    uint16_t *slot;
    int8_t   *ta;
    uint16_t *inc_pos, *inc_neg;
    uint16_t *upd;
    uint8_t  *mature;
} UPool;

static const int U_WT_LOCAL[U_PLANES] = { 340, 200, 100, 60, 180, 40, 30, 30, 10, 10 };
static const int U_WT_MEM[U_PLANES]   = {   0,   0,   0,  0, 140, 80, 60, 500, 160, 60 };

static void u_pool_init(UPool *p, int B, int C, const int plane_on[U_PLANES], uint64_t *st) {
    p->B = B; p->C = C;
    size_t nc = (size_t)B * C;
    p->slot = (uint16_t *)alloc_aligned_zero(64, nc * U_SLOTS * sizeof(uint16_t));
    p->ta = (int8_t *)alloc_aligned_zero(64, nc * 2 * U_SLOTS);
    p->inc_pos = (uint16_t *)alloc_aligned_zero(64, nc * sizeof(uint16_t));
    p->inc_neg = (uint16_t *)alloc_aligned_zero(64, nc * sizeof(uint16_t));
    p->upd = (uint16_t *)alloc_aligned_zero(64, nc * sizeof(uint16_t));
    p->mature = (uint8_t *)alloc_aligned_zero(64, nc);
    int has_mem = plane_on[PL_MEMQ0] || plane_on[PL_MEML] || plane_on[PL_CTX];
    for (size_t g = 0; g < nc; g++) {
        int8_t *ta = p->ta + g * 2 * U_SLOTS;
        for (int l = 0; l < 2 * U_SLOTS; l++) ta[l] = -4;
        int cc = (int)(g % (size_t)C);
        if (cc == 0) continue;
        const int *wt = (has_mem && cc > C / 2) ? U_WT_MEM : U_WT_LOCAL;
        int tot = 0;
        for (int q = 0; q < U_PLANES; q++) tot += plane_on[q] ? wt[q] : 0;
        if (tot <= 0) {
            wt = U_WT_LOCAL;
            for (int q = 0; q < U_PLANES; q++) tot += plane_on[q] ? wt[q] : 0;
        }
        for (int l = 0; l < U_SLOTS; l++) {
            int r = (int)(splitmix64_next(st) % (uint64_t)tot), q = 0;
            for (q = 0; q < U_PLANES; q++) {
                int wq = plane_on[q] ? wt[q] : 0;
                if (r < wq) break;
                r -= wq;
            }
            if (q >= U_PLANES) q = PL_LAG0;
            int bit = (q == PL_META) ? (int)(splitmix64_next(st) & 63ULL) : (int)(splitmix64_next(st) & 511ULL);
            p->slot[g * U_SLOTS + (size_t)l] = (uint16_t)((q << 9) | bit);
        }
        int init_lits = (has_mem && cc > C / 2) ? 1 : 3;
        for (int k = 0; k < init_lits; k++) {
            int l = (int)(splitmix64_next(st) & 15ULL);
            int neg = (has_mem && cc > C / 2) ? 0 : (int)(splitmix64_next(st) & 1ULL);
            ta[neg * U_SLOTS + l] = 0;
            ta[(1 - neg) * U_SLOTS + l] = -4;
        }
        uint16_t ip = 0, in = 0;
        for (int l = 0; l < U_SLOTS; l++) {
            if (ta[l] >= 0) ip |= (uint16_t)(1U << l);
            if (ta[U_SLOTS + l] >= 0) in |= (uint16_t)(1U << l);
        }
        p->inc_pos[g] = ip; p->inc_neg[g] = in;
    }
}

/* ---------- Wall-3 learned directional KV query engine (0 FP) ---------- */

typedef struct {
    uint16_t lit_idx[U_QLIT];
    int8_t   ta_pos[U_QLIT];
    int8_t   ta_neg[U_QLIT];
    uint8_t  n_inc;
    uint16_t pre_idx[4];
    uint8_t  pre_pol[4];
    uint8_t  mature;
    uint16_t upd;
} UKVQClause;

typedef struct {
    int total_c;
    UKVQClause *cl;          /* [U_QTICKS * U_QB * U_QC] */
    int8_t *W_val;           /* [total_c * CONCEPT_M] */
    int8_t *W_mode;          /* [total_c * 3]: g_L, g_R, g_val */
    uint32_t q_tag[U_QB];
    uint16_t q_seen[U_QB];
    uint8_t *q_bit_cnt;      /* [U_QB * CONCEPT_M] saturating training counter */
    uint64_t q_boiler[U_QB][CONCEPT_WORDS];
} UKVQ;

static void ukvq_rebuild_pre4(UKVQClause *c) {
    int n = 0;
    for (int l = 0; l < U_QLIT; l++) {
        if (c->ta_pos[l] >= 0) {
            if (n < 4) { c->pre_idx[n] = c->lit_idx[l]; c->pre_pol[n] = 1; }
            n++;
        }
        if (c->ta_neg[l] >= 0) {
            if (n < 4) { c->pre_idx[n] = c->lit_idx[l]; c->pre_pol[n] = 0; }
            n++;
        }
    }
    c->n_inc = (uint8_t)n;
}

static inline int ukvq_eval(const UKVQClause *c, const uint64_t x[CONCEPT_WORDS]) {
    int n = c->n_inc;
    if (n == 0) return 1;
    int lim = n < 4 ? n : 4;
    for (int i = 0; i < lim; i++) {
        int b = (int)((x[c->pre_idx[i] >> 6] >> (c->pre_idx[i] & 63)) & 1ULL);
        if (b != (int)c->pre_pol[i]) return 0;
    }
    if (n <= 4) return 1;
    for (int l = 0; l < U_QLIT; l++) {
        int b = (int)((x[c->lit_idx[l] >> 6] >> (c->lit_idx[l] & 63)) & 1ULL);
        if (c->ta_pos[l] >= 0 && !b) return 0;
        if (c->ta_neg[l] >= 0 && b) return 0;
    }
    return 1;
}

static void ukvq_init(UKVQ *q, uint64_t seed) {
    memset(q, 0, sizeof(*q));
    q->total_c = U_QTICKS * U_QB * U_QC;
    q->cl = (UKVQClause *)alloc_aligned_zero(64, (size_t)q->total_c * sizeof(UKVQClause));
    q->W_val = (int8_t *)alloc_aligned_zero(64, (size_t)q->total_c * CONCEPT_M);
    q->W_mode = (int8_t *)alloc_aligned_zero(64, (size_t)q->total_c * 3);
    q->q_bit_cnt = (uint8_t *)alloc_aligned_zero(64, (size_t)U_QB * CONCEPT_M);
    uint64_t st = seed ^ 0x4B565155455259ULL;
    for (int c = 0; c < q->total_c; c++) {
        for (int l = 0; l < U_QLIT; l++) {
            q->cl[c].lit_idx[l] = (uint16_t)(splitmix64_next(&st) & (CONCEPT_M - 1));
            q->cl[c].ta_pos[l] = -6;
            q->cl[c].ta_neg[l] = -6;
        }
        /* clause 0 of every (tick, bucket) stays always-on as a clean default anchor */
        if ((c % U_QC) != 0) {
            int l0 = (int)(splitmix64_next(&st) & (U_QLIT - 1));
            q->cl[c].ta_pos[l0] = 0;
        }
        ukvq_rebuild_pre4(&q->cl[c]);
    }
}

static size_t ukvq_bytes(const UKVQ *q) {
    return (size_t)q->total_c * (sizeof(UKVQClause) + CONCEPT_M + 3) +
           sizeof(q->q_tag) + sizeof(q->q_seen) + sizeof(q->q_boiler);
}

/* ---------- KV memory ring (content-word slots, strictly causal) ---------- */

typedef struct {
    int cap, head, n;
    int s_n;
    uint16_t tok[U_MAXW];
    uint16_t prev1[U_MAXW], prev2[U_MAXW], prevtok[U_MAXW];
    uint16_t lpop[U_MAXW], rpop[U_MAXW];
    uint8_t  rstop[U_MAXW];
    int64_t  pos[U_MAXW];
    uint64_t lkey[U_MAXW][CONCEPT_WORDS];
    uint64_t rkey[U_MAXW][CONCEPT_WORDS];
    uint16_t cntL[2 * VOCAB_SIZE];
    uint16_t cntS[2 * VOCAB_SIZE];
} URing;

/* ---------- unified model ---------- */

typedef struct {
    UCfg cfg;
    uint64_t (*codes)[CONCEPT_WORDS];
    UDense dense;
    UPool tab[2];
    int8_t  *W;
    uint16_t *NC;
    int16_t  bias[U_NODES];
    uint16_t bias_upd[U_NODES];
    int16_t  G[U_HEADS][2][2][U_LVLS][U_DEPTH];
    uint8_t  Qhit[U_QTICKS][U_QB][2][U_DEPTH];   /* Bayesian per-bucket copy-pointer hits (26 KiB) */
    uint8_t  Qmiss[U_QTICKS][U_QB][2][U_DEPTH];  /* Bayesian per-bucket copy-pointer misses (26 KiB) */
    int16_t  CW[2][U_DEPTH][8][8];
    int16_t  NFw[6][6][U_DEPTH][8];
    int16_t  NFb[6][6][U_DEPTH][8];
    int16_t  CtxW[U_DEPTH][33];
    int16_t  MemW[2][U_DEPTH][33];             /* concept-tree readout from retrieved z_mem0 (1.7 KiB) */
    uint64_t nkey[U_NODES];
    uint8_t  route[VOCAB_SIZE];
    TMContextEncoder *ctx;
    UKVQ     kvq;
    URing    ring;
    uint64_t rng;
    int      plane_on[U_PLANES];
    int      lr16;
} UModel;

typedef struct {
    const uint8_t *pl[U_PLANES];
    uint8_t buf_ctx[U_PLANE_W], buf_meml[U_PLANE_W], buf_memv[U_PLANE_W];
    uint8_t buf_memq0[U_PLANE_W], buf_memq1[U_PLANE_W], buf_meta[U_PLANE_W];
    uint64_t z_ctx[CONCEPT_WORDS];
    uint64_t z_mem0[CONCEPT_WORDS];
    int ba, bb;
    int nf;
    uint16_t fired_tab[2 * U_MAXC + 8];
    uint16_t fired_c[2 * U_MAXC + 8];
    uint64_t ck[2 * U_MAXC + 8];
    int cand_ok[U_HEADS];
    uint32_t cand_leaf[U_HEADS];
    uint16_t cand_tok[U_HEADS];
    int lvl[U_HEADS];
    int dir_bit[U_HEADS];
    int cache_on, ctx_tree_on, mem_tree_on;
    int nng;
    uint64_t ngk[6];
    /* saved Wall-3 query state for local zero-backprop training */
    int q_valid, q_owned, after_eos, qb;
    uint32_t qtag;
    int64_t q_min_pos;
    uint16_t q_arr[U_QWIN];
    int q_len;
    uint64_t q_work0[CONCEPT_WORDS], q_work1[CONCEPT_WORDS];
    uint64_t x_q[U_QTICKS][CONCEPT_WORDS];
    uint64_t Q_val[U_QTICKS][CONCEPT_WORDS];
    int g_L[U_QTICKS], g_R[U_QTICKS], g_val[U_QTICKS];
    uint8_t q_fires[U_QTICKS][U_QC];
    int j_slot[U_QTICKS];
} UFwd;

static const uint8_t U_ZERO_PLANE[U_PLANE_W] = { 0 };

static inline uint64_t u_clause_key(int tbl, int b, int c) {
    return u_mix64(((uint64_t)tbl << 40) ^ ((uint64_t)b << 20) ^ (uint64_t)c ^ 0xC1A05EULL);
}

static inline uint32_t u_widx(const UModel *m, uint64_t ck, int n) {
    return (uint32_t)(((ck ^ m->nkey[n]) * 0xD6E8FEB86659FD93ULL) >> (64 - m->cfg.wlog));
}

static inline uint32_t u_nc_idx(const UModel *m, uint64_t key, int n) {
    return (uint32_t)(((key ^ m->nkey[n]) * 0x9FB21C651E98DF25ULL) >> (64 - m->cfg.nclog));
}

static void u_model_init(UModel *m, const UCfg *cfg, uint64_t (*codes)[CONCEPT_WORDS]) {
    memset(m, 0, sizeof(*m));
    m->cfg = *cfg;
    m->codes = codes;
    m->rng = cfg->seed ? cfg->seed : 1ULL;
    m->lr16 = 16;
    for (int q = 0; q < U_PLANES; q++) m->plane_on[q] = 1;
    if (!cfg->use_ctx) { m->plane_on[PL_CTX] = 0; m->plane_on[PL_MEMV] = 0; }
    if (!cfg->use_kv) {
        m->plane_on[PL_MEML] = 0; m->plane_on[PL_MEMV] = 0;
        m->plane_on[PL_MEMQ0] = 0; m->plane_on[PL_MEMQ1] = 0; m->plane_on[PL_META] = 0;
    }
    if (cfg->ticks < 2) m->plane_on[PL_MEMQ1] = 0;
    u_dense_init(&m->dense, (const uint64_t (*)[CONCEPT_WORDS])codes, cfg->seed);
    uint64_t st = cfg->seed ^ 0x5EED5EED12345678ULL;
    for (int t = 0; t < 2; t++) u_pool_init(&m->tab[t], cfg->B, cfg->C, m->plane_on, &st);
    m->W = (int8_t *)alloc_aligned_zero(64, (size_t)1 << cfg->wlog);
    for (int o = 0; o < 6; o++)
        for (int k = 0; k < 6; k++)
            for (int d = 0; d < U_DEPTH; d++)
                for (int q = 0; q < 8; q++)
                    m->NFw[o][k][d][q] = (int16_t)(cfg->nfw_init << U_FRAC);
    m->NC = cfg->nclog ? (uint16_t *)alloc_aligned_zero(64, ((size_t)1 << cfg->nclog) * sizeof(uint16_t)) : NULL;
    for (int n = 0; n < U_NODES; n++) m->nkey[n] = u_mix64((uint64_t)n * 0x632BE59BD9B4E019ULL ^ cfg->seed);
    int half = cfg->B / 2, lg = 0;
    while ((1 << lg) < half) lg++;
    for (int v = 0; v < VOCAB_SIZE; v++) {
        if (v < half) m->route[v] = (uint8_t)v;
        else m->route[v] = (uint8_t)(half + (int)(U_W2LEAF[v] >> (U_DEPTH - lg)));
    }
    if (cfg->use_kv) ukvq_init(&m->kvq, cfg->seed);
    m->ring.cap = cfg->W;
}

static size_t u_model_bytes(const UModel *m) {
    size_t nc = (size_t)m->cfg.B * m->cfg.C;
    size_t b = 0;
    b += 2 * nc * 2 * U_SLOTS;                 /* generator TA automata */
    b += 2 * nc * U_SLOTS * sizeof(uint16_t);  /* generator literal slots */
    b += (size_t)1 << m->cfg.wlog;             /* hashed clause weights */
    b += sizeof(m->bias) + sizeof(m->G) + sizeof(m->Qhit) + sizeof(m->Qmiss) + sizeof(m->CW) + sizeof(m->NFw) + sizeof(m->NFb) + sizeof(m->CtxW) + sizeof(m->MemW);
    if (m->NC) b += ((size_t)1 << m->cfg.nclog) * sizeof(uint16_t);
    b += (size_t)VOCAB_SIZE * CONCEPT_WORDS * sizeof(uint64_t);  /* shared codebook (counted once) */
    if (m->cfg.use_ctx && m->cfg.ctx_tree) b += sizeof(U_NSIG);  /* concept-tree node signatures */
    if (m->cfg.use_kv) b += ukvq_bytes(&m->kvq);                 /* Wall-3 learned query engine */
    if (m->ctx) {
        size_t cb = (size_t)VOCAB_SIZE * CONCEPT_WORDS * sizeof(uint64_t);
        size_t ctxb = tm_ctx_model_bytes(m->ctx);
        b += (ctxb > cb) ? (ctxb - cb) : ctxb;                   /* deduct duplicate shared codebook */
    }
    return b;
}

static uint64_t u_weight_hash(const UModel *m) {
    uint64_t h = 14695981039346656037ULL;
    for (int t = 0; t < 2; t++) {
        size_t nc = (size_t)m->tab[t].B * m->tab[t].C;
        h = fnv1a(h, (const uint8_t *)m->tab[t].ta, nc * 2 * U_SLOTS);
    }
    h = fnv1a(h, (const uint8_t *)m->W, (size_t)1 << m->cfg.wlog);
    h = fnv1a(h, (const uint8_t *)m->bias, sizeof(m->bias));
    h = fnv1a(h, (const uint8_t *)m->G, sizeof(m->G));
    h = fnv1a(h, (const uint8_t *)m->Qhit, sizeof(m->Qhit));
    h = fnv1a(h, (const uint8_t *)m->Qmiss, sizeof(m->Qmiss));
    h = fnv1a(h, (const uint8_t *)m->CW, sizeof(m->CW));
    h = fnv1a(h, (const uint8_t *)m->NFw, sizeof(m->NFw));
    h = fnv1a(h, (const uint8_t *)m->NFb, sizeof(m->NFb));
    h = fnv1a(h, (const uint8_t *)m->CtxW, sizeof(m->CtxW));
    h = fnv1a(h, (const uint8_t *)m->MemW, sizeof(m->MemW));
    if (m->NC) h = fnv1a(h, (const uint8_t *)m->NC, ((size_t)1 << m->cfg.nclog) * sizeof(uint16_t));
    if (m->cfg.use_kv && m->kvq.W_val) {
        h = fnv1a(h, (const uint8_t *)m->kvq.W_val, (size_t)m->kvq.total_c * CONCEPT_M);
        h = fnv1a(h, (const uint8_t *)m->kvq.W_mode, (size_t)m->kvq.total_c * 3);
    }
    return h;
}

/* ---------- KV ring ops ---------- */

static void u_ring_reset(URing *r) {
    r->head = 0; r->n = 0; r->s_n = 0;
    memset(r->cntL, 0, sizeof(r->cntL));
    memset(r->cntS, 0, sizeof(r->cntS));
}

static inline void u_cnt_add(uint16_t *cnt, uint16_t w, int delta) {
    uint32_t leaf = U_W2LEAF[w];
    for (int d = 1; d <= U_DEPTH; d++) {
        int idx = (1 << d) - 1 + (int)(leaf >> (U_DEPTH - d));
        cnt[idx] = (uint16_t)(cnt[idx] + delta);
    }
}

static void u_ring_evict(UModel *m, int64_t t_now) {
    URing *r = &m->ring;
    while (r->n > 0) {
        int old = (r->head - r->n + 2 * r->cap) % r->cap;
        if (t_now - r->pos[old] < (int64_t)m->cfg.W) break;
        if (r->s_n == r->n) { r->s_n--; if (m->cfg.cache) u_cnt_add(r->cntS, r->tok[old], -1); }
        if (m->cfg.cache) u_cnt_add(r->cntL, r->tok[old], -1);
        r->n--;
    }
    while (r->s_n > 0) {
        int old = (r->head - r->s_n + 2 * r->cap) % r->cap;
        if (t_now - r->pos[old] < (int64_t)m->cfg.short_win) break;
        if (m->cfg.cache) u_cnt_add(r->cntS, r->tok[old], -1);
        r->s_n--;
    }
}

static void u_or_window(const UModel *m, const uint16_t *toks, int64_t lo, int64_t hi, int dir, uint64_t out[CONCEPT_WORDS]) {
    memset(out, 0, CONCEPT_WORDS * sizeof(uint64_t));
    for (int k = 1; k <= U_KVWIN; k++) {
        int64_t p = lo + (int64_t)dir * k;
        if (dir < 0 && p < hi) break;
        if (dir > 0 && p > hi) break;
        uint16_t w = toks[p];
        if (w == 0U) break;
        if (w >= U_STOP) for (int q = 0; q < CONCEPT_WORDS; q++) out[q] |= m->codes[w][q];
    }
}

static void u_prev_content(const uint16_t *toks, int64_t p, int64_t lo_bound, uint16_t *c1, uint16_t *c2) {
    *c1 = 0; *c2 = 0;
    for (int k = 0; k < U_KVWIN && p - k >= lo_bound; k++) {
        uint16_t w = toks[p - k];
        if (w == 0U) break;
        if (w >= U_STOP) { if (!*c1) *c1 = w; else { *c2 = w; break; } }
    }
}

static inline uint16_t u_pop512(const uint64_t a[CONCEPT_WORDS]) {
    int s = 0;
    for (int w = 0; w < CONCEPT_WORDS; w++) s += __builtin_popcountll(a[w]);
    return (uint16_t)s;
}

static void u_ring_insert(UModel *m, const uint16_t *toks, int64_t i, int64_t lo_bound) {
    uint16_t w = toks[i];
    if (w < U_STOP || w == 1U) return;
    URing *r = &m->ring;
    if (r->n == r->cap) {
        int old = (r->head - r->n + 2 * r->cap) % r->cap;
        if (r->s_n == r->n) { r->s_n--; if (m->cfg.cache) u_cnt_add(r->cntS, r->tok[old], -1); }
        if (m->cfg.cache) u_cnt_add(r->cntL, r->tok[old], -1);
        r->n--;
    }
    int s = r->head;
    r->tok[s] = w;
    r->pos[s] = i;
    r->prevtok[s] = (i - 1 >= lo_bound) ? toks[i - 1] : 0U;
    if (i - 1 >= lo_bound) u_prev_content(toks, i - 1, lo_bound, &r->prev1[s], &r->prev2[s]);
    else { r->prev1[s] = 0; r->prev2[s] = 0; }
    u_or_window(m, toks, i, lo_bound, -1, r->lkey[s]);
    r->lpop[s] = u_pop512(r->lkey[s]);
    memset(r->rkey[s], 0, sizeof(r->rkey[s]));
    r->rpop[s] = 0;
    r->rstop[s] = 0;
    r->head = (r->head + 1) % r->cap;
    r->n++;
    r->s_n++;
    if (m->cfg.cache) { u_cnt_add(r->cntL, w, +1); u_cnt_add(r->cntS, w, +1); }
}

static void u_ring_extend_right(UModel *m, uint16_t w, int64_t tn) {
    URing *r = &m->ring;
    for (int k = 0; k < r->n; k++) {
        int s = (r->head - 1 - k + 2 * r->cap) % r->cap;
        int64_t dp = tn - r->pos[s];
        if (dp > U_KVWIN) break;
        if (dp <= 0 || r->rstop[s]) continue;
        if (w == 0U) { r->rstop[s] = 1; continue; }
        if (w >= U_STOP) {
            for (int q = 0; q < CONCEPT_WORDS; q++) r->rkey[s][q] |= m->codes[w][q];
            r->rpop[s] = u_pop512(r->rkey[s]);
        }
    }
}

static inline int u_ring_slot(const URing *r, int k) {
    return (r->head - 1 - k + r->cap * 2) % r->cap;
}

static inline int u_qlog(int n) {
    return n <= 2 ? n : (n <= 4 ? 3 : (n <= 8 ? 4 : (n <= 16 ? 5 : (n <= 32 ? 6 : 7))));
}

/* ---------- Wall-3 query extraction & tick evaluation ---------- */

static void u_extract_query(const uint16_t *toks, int64_t t, int64_t lo_bound,
                            uint16_t q_arr[U_QWIN], int *q_len, int64_t *q_min_pos, int *after_eos) {
    *q_len = 0; *after_eos = 0;
    int64_t end = t;
    if (toks[t] != 0U && t - 1 >= lo_bound && toks[t - 1] == 0U) {
        *after_eos = 1; end = t - 2;
    } else if (toks[t] == 0U) {
        end = t - 1;
    }
    if (end < lo_bound) { *q_min_pos = lo_bound; return; }
    int64_t start = end;
    while (start > lo_bound && end - start + 1 < U_QWIN && toks[start - 1] != 0U) start--;
    while (start <= end && toks[start] == 0U) start++;
    int n = 0;
    for (int64_t p = start; p <= end && n < U_QWIN; p++) {
        if (toks[p] != 0U) q_arr[n++] = toks[p];
    }
    *q_len = n;
    *q_min_pos = start;
}

static inline uint64_t u_hash512(const uint64_t c[CONCEPT_WORDS]) {
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    for (int w = 0; w < CONCEPT_WORDS; w++)
        h ^= c[w] + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    return u_mix64(h);
}

static inline int ukvq_key_norm(const uint64_t q[CONCEPT_WORDS], const uint64_t k[CONCEPT_WORDS], uint16_t kpop) {
    if (!kpop) return 0;
    int denom = (kpop > 96U) ? ((int)kpop + 32) : 128;
    return (popcnt512_and(q, k) * 128) / denom;
}

static void ukvq_eval_clauses(const UModel *m, int tick, int qb, const uint64_t x_q[CONCEPT_WORDS],
                              uint64_t Q_val[CONCEPT_WORDS], int *g_L, int *g_R, int *g_val,
                              uint8_t fires[U_QC]) {
    int base_c = (tick * U_QB + qb) * U_QC;
    int32_t vv[CONCEPT_M];
    memset(vv, 0, sizeof(vv));
    int32_t sm[3] = { 0, 0, 0 };
    for (int ci = 0; ci < U_QC; ci++) {
        int c = base_c + ci;
        int f = ukvq_eval(&m->kvq.cl[c], x_q);
        fires[ci] = (uint8_t)f;
        if (!f) continue;
        const int8_t *wv = m->kvq.W_val + (size_t)c * CONCEPT_M;
        for (int j = 0; j < CONCEPT_M; j++) vv[j] += wv[j];
        const int8_t *wm = m->kvq.W_mode + (size_t)c * 3;
        sm[0] += wm[0]; sm[1] += wm[1]; sm[2] += wm[2];
    }
    scores_to_code_split(vv, Q_val);
    *g_L   = u_clamp(8 + sm[0] / 4, 2, 16);
    *g_R   = u_clamp(4 + sm[1] / 4, 0, 16);
    *g_val = u_clamp(4 + sm[2] / 4, 0, 16);
}

/* ---------- forward pass ---------- */

static void u_forward(UModel *m, UFwd *f, const uint16_t *toks, int64_t t, int64_t lo_bound) {
    const UCfg *c = &m->cfg;
    uint16_t l0 = toks[t];
    uint16_t l1 = (t - 1 >= lo_bound) ? toks[t - 1] : 0U;
    uint16_t l2 = (t - 2 >= lo_bound) ? toks[t - 2] : 0U;
    uint16_t l3 = (t - 3 >= lo_bound) ? toks[t - 3] : 0U;
    f->pl[PL_LAG0] = m->dense.dense + (size_t)l0 * U_PLANE_W;
    f->pl[PL_LAG1] = m->dense.dense + (size_t)l1 * U_PLANE_W;
    f->pl[PL_LAG2] = m->dense.dense + (size_t)l2 * U_PLANE_W;
    f->pl[PL_LAG3] = m->dense.dense + (size_t)l3 * U_PLANE_W;
    for (int q = PL_CTX; q < U_PLANES; q++) f->pl[q] = U_ZERO_PLANE;
    memset(f->z_ctx, 0, sizeof(f->z_ctx));
    for (int h = 0; h < U_HEADS; h++) {
        f->cand_ok[h] = 0; f->lvl[h] = 0; f->cand_tok[h] = 0; f->cand_leaf[h] = 0; f->dir_bit[h] = 0;
    }
    f->q_valid = 0; f->q_owned = 0; f->after_eos = 0; f->q_len = 0; f->j_slot[0] = -1; f->j_slot[1] = -1;
    memset(f->z_mem0, 0, sizeof(f->z_mem0));

    /* extract clause context (used both by Table B at sentence starts and by Wall-3 Head Q) */
    u_extract_query(toks, t, lo_bound, f->q_arr, &f->q_len, &f->q_min_pos, &f->after_eos);

    /* Organ 1: tm_ctx (Wall 2.5 causal concept state z_ctx) */
    if (c->use_ctx && m->ctx) {
        uint16_t f_tr[MAX_C_POOL], f_a[MAX_C_POOL], f_b[MAX_C_POOL];
        int nf_tr, nf_a, nf_b, ba, bb;
        int32_t vote[CONCEPT_M];
        tm_ctx_predict_votes(m->ctx, l0, l1, l2, 0U, 0U, vote, f_tr, &nf_tr, f_a, &nf_a, &ba, f_b, &nf_b, &bb);
        scores_to_code_split(vote, f->z_ctx);
        u_dense_of_code(&m->dense, f->z_ctx, f->buf_ctx);
        f->pl[PL_CTX] = f->buf_ctx;
    }

    /* Organ 2: Schema-Free Directional KV Attention (Wall 3) */
    if (c->use_kv) {
        const URing *r = &m->ring;
        uint16_t p1, p2;
        u_prev_content(toks, t, lo_bound, &p1, &p2);

        /* Prepare Wall-3 2-way associative tagged query bucket and boilerplate-filtered q_work0 */
        int run_q = (f->q_len >= 1 && r->n > 0);
        if (run_q) {
            uint16_t q0 = f->q_arr[0];
            uint16_t q1 = (f->q_len > 1) ? f->q_arr[1] : 0U;
            uint64_t qh = u_mix64(u_hash512(m->codes[q0]) ^ (u_hash512(m->codes[q1]) * 0x9E3779B97F4A7C15ULL));
            int b0 = (int)(qh & (U_QB - 1));
            int b1 = b0 ^ 1;
            f->qtag = (uint32_t)(qh >> 32) | 1U;
            if (m->kvq.q_tag[b0] == f->qtag) { f->qb = b0; f->q_owned = 1; }
            else if (m->kvq.q_tag[b1] == f->qtag) { f->qb = b1; f->q_owned = 1; }
            else { f->qb = (m->kvq.q_seen[b1] < m->kvq.q_seen[b0]) ? b1 : b0; f->q_owned = 0; }
            int use_boiler = (f->q_owned && m->kvq.q_seen[f->qb] >= 8U);
            memset(f->q_work0, 0, sizeof(f->q_work0));
            int n_kept = 0;
            for (int i = 0; i < f->q_len; i++) {
                uint16_t w = f->q_arr[i];
                if (w < U_STOP || w == 1U) continue;
                if (use_boiler && popcnt512_and(m->codes[w], m->kvq.q_boiler[f->qb]) >= 26) continue;
                for (int z = 0; z < CONCEPT_WORDS; z++) f->q_work0[z] |= m->codes[w][z];
                n_kept++;
            }
            if (n_kept == 0) {
                for (int i = 0; i < f->q_len; i++) {
                    uint16_t w = f->q_arr[i];
                    if (w < U_STOP || w == 1U) continue;
                    for (int z = 0; z < CONCEPT_WORDS; z++) f->q_work0[z] |= m->codes[w][z];
                    n_kept++;
                }
            }
            if (n_kept > 0) {
                f->q_valid = 1;
                uint64_t r1[CONCEPT_WORDS];
                u_rotL(m->codes[q1], r1, 1);
                for (int z = 0; z < CONCEPT_WORDS; z++) f->x_q[0][z] = m->codes[q0][z] | r1[z];
                if (f->q_owned) {
                    ukvq_eval_clauses(m, 0, f->qb, f->x_q[0], f->Q_val[0], &f->g_L[0], &f->g_R[0], &f->g_val[0], f->q_fires[0]);
                } else {
                    memset(f->Q_val[0], 0, sizeof(f->Q_val[0]));
                    f->g_L[0] = 8; f->g_R[0] = 4; f->g_val[0] = 0;
                    for (int ci = 0; ci < U_QC; ci++) f->q_fires[0][ci] = (ci == 0);
                }
            }
        }

        /* Single ring pass for Head L, Head V, and Wall-3 Tick 0 (Head Q0) */
        int bestL = -1, lvL = -1, bestV = -1, scV = 0;
        int bestQ0 = -1, scQ0 = -1, kwinQ0 = 0, dirQ0 = 0;
        for (int k = 0; k < r->n; k++) {
            int s = u_ring_slot(r, k);
            if (t - r->pos[s] >= c->W) break;
            if (p1 && r->prev1[s]) {
                int o1 = popcnt512_and(m->codes[p1], m->codes[r->prev1[s]]);
                if (o1 >= c->l_thresh) {
                    int o2 = (p2 && r->prev2[s]) ? popcnt512_and(m->codes[p2], m->codes[r->prev2[s]]) : 0;
                    int lv = (o1 - c->l_thresh) * 6 / (33 - c->l_thresh) +
                             (o2 >= c->l_thresh ? 7 : 0) + (r->prevtok[s] == l0 ? 2 : 0);
                    if (lv > U_LVLS - 1) lv = U_LVLS - 1;
                    if (lv > lvL) { lvL = lv; bestL = s; }
                }
            }
            if (c->use_ctx) {
                int b = popcnt512_and(f->z_ctx, m->codes[r->tok[s]]);
                if (b > scV) { scV = b; bestV = s; }
            }
            if (f->q_valid && r->pos[s] < f->q_min_pos) {
                int kL = ukvq_key_norm(f->q_work0, r->lkey[s], r->lpop[s]);
                int kR = ukvq_key_norm(f->q_work0, r->rkey[s], r->rpop[s]);
                int kV = popcnt512_and(f->Q_val[0], m->codes[r->tok[s]]);
                int tf = c->cache ? (int)r->cntL[(1 << U_DEPTH) - 1 + (int)U_W2LEAF[r->tok[s]]] : 1;
                int tf_pen = (tf > 1) ? ((tf > 5 ? 4 : tf - 1) * 4) : 0;
                int sc = f->g_L[0] * kL + f->g_R[0] * kR + f->g_val[0] * kV - tf_pen;
                if (sc > scQ0) {
                    scQ0 = sc; bestQ0 = s;
                    kwinQ0 = (kL > kR) ? kL : kR;
                    dirQ0 = (f->g_R[0] * kR > f->g_L[0] * kL) ? 1 : 0;
                }
            }
        }

        memset(f->buf_meta, 0, sizeof(f->buf_meta));
        if (bestL >= 0) {
            f->cand_ok[HD_L] = 1; f->cand_tok[HD_L] = r->tok[bestL]; f->lvl[HD_L] = lvL;
            u_dense_of_code(&m->dense, m->codes[r->tok[bestL]], f->buf_meml);
            f->pl[PL_MEML] = f->buf_meml;
            for (int k = 0; k <= lvL; k++) f->buf_meta[k] = 1U;
        }
        if (bestV >= 0 && scV >= c->v_thresh) {
            f->cand_ok[HD_V] = 1; f->cand_tok[HD_V] = r->tok[bestV];
            f->lvl[HD_V] = (scV - c->v_thresh) > U_LVLS - 1 ? U_LVLS - 1 : (scV - c->v_thresh);
            u_dense_of_code(&m->dense, m->codes[r->tok[bestV]], f->buf_memv);
            f->pl[PL_MEMV] = f->buf_memv;
            for (int k = 0; k <= f->lvl[HD_V]; k++) f->buf_meta[16 + k] = 1U;
        }
        if (bestQ0 >= 0 && kwinQ0 >= 6) {
            f->j_slot[0] = bestQ0;
            f->cand_ok[HD_Q0] = 1; f->cand_tok[HD_Q0] = r->tok[bestQ0];
            f->dir_bit[HD_Q0] = dirQ0;
            int lv = (kwinQ0 - 6) > U_LVLS - 1 ? U_LVLS - 1 : (kwinQ0 - 6);
            f->lvl[HD_Q0] = lv;
            memcpy(f->z_mem0, m->codes[r->tok[bestQ0]], sizeof(f->z_mem0));
            u_dense_of_code(&m->dense, f->z_mem0, f->buf_memq0);
            f->pl[PL_MEMQ0] = f->buf_memq0;
            for (int k = 0; k <= lv && k < 16; k++) f->buf_meta[32 + k] = 1U;
            if (dirQ0) f->buf_meta[52] = 1U;
        }

        /* Wall-3 Tick 1 (Head Q1, multi-hop chaining with Inhibition of Return) */
        if (c->ticks >= 2 && f->q_valid && bestQ0 >= 0) {
            memcpy(f->q_work1, m->codes[r->tok[bestQ0]], sizeof(f->q_work1));
            uint64_t r3[CONCEPT_WORDS];
            u_rotL(f->q_work1, r3, 3);
            for (int z = 0; z < CONCEPT_WORDS; z++) f->x_q[1][z] = f->x_q[0][z] | r3[z];
            if (f->q_owned) {
                ukvq_eval_clauses(m, 1, f->qb, f->x_q[1], f->Q_val[1], &f->g_L[1], &f->g_R[1], &f->g_val[1], f->q_fires[1]);
            } else {
                memset(f->Q_val[1], 0, sizeof(f->Q_val[1]));
                f->g_L[1] = 8; f->g_R[1] = 4; f->g_val[1] = 0;
                for (int ci = 0; ci < U_QC; ci++) f->q_fires[1][ci] = (ci == 0);
            }
            int bestQ1 = -1, scQ1 = -1, kwinQ1 = 0, dirQ1 = 0;
            int64_t p0 = r->pos[bestQ0];
            for (int k = 0; k < r->n; k++) {
                int s = u_ring_slot(r, k);
                if (t - r->pos[s] >= c->W) break;
                if (r->pos[s] >= f->q_min_pos) continue;
                int64_t dp = r->pos[s] - p0;
                if (dp >= -U_KVWIN && dp <= U_KVWIN) continue;   /* Inhibition of Return */
                int kL = ukvq_key_norm(f->q_work1, r->lkey[s], r->lpop[s]);
                int kR = ukvq_key_norm(f->q_work1, r->rkey[s], r->rpop[s]);
                int kV = popcnt512_and(f->Q_val[1], m->codes[r->tok[s]]);
                int tf = c->cache ? (int)r->cntL[(1 << U_DEPTH) - 1 + (int)U_W2LEAF[r->tok[s]]] : 1;
                int tf_pen = (tf > 1) ? ((tf > 5 ? 4 : tf - 1) * 4) : 0;
                int sc = f->g_L[1] * kL + f->g_R[1] * kR + f->g_val[1] * kV - tf_pen;
                if (sc > scQ1) {
                    scQ1 = sc; bestQ1 = s;
                    kwinQ1 = (kL > kR) ? kL : kR;
                    dirQ1 = (f->g_R[1] * kR > f->g_L[1] * kL) ? 1 : 0;
                }
            }
            if (bestQ1 >= 0 && kwinQ1 >= 6) {
                f->j_slot[1] = bestQ1;
                f->cand_ok[HD_Q1] = 1; f->cand_tok[HD_Q1] = r->tok[bestQ1];
                f->dir_bit[HD_Q1] = dirQ1;
                int lv = (kwinQ1 - 6) > U_LVLS - 1 ? U_LVLS - 1 : (kwinQ1 - 6);
                f->lvl[HD_Q1] = lv;
                u_dense_of_code(&m->dense, m->codes[r->tok[bestQ1]], f->buf_memq1);
                f->pl[PL_MEMQ1] = f->buf_memq1;
                f->buf_meta[53] = 1U;
            }
        }

        if (f->cand_ok[HD_L] && f->cand_tok[HD_L] == l0) f->buf_meta[48] = 1U;
        if (f->cand_ok[HD_L] && f->cand_ok[HD_V] && f->cand_tok[HD_L] == f->cand_tok[HD_V]) f->buf_meta[49] = 1U;
        if (f->cand_ok[HD_Q0] && f->cand_ok[HD_V] && f->cand_tok[HD_Q0] == f->cand_tok[HD_V]) f->buf_meta[50] = 1U;
        if (r->n == 0) f->buf_meta[51] = 1U;
        if (f->after_eos) f->buf_meta[54] = 1U;
        f->pl[PL_META] = f->buf_meta;
        for (int h = 0; h < U_HEADS; h++) if (f->cand_ok[h]) f->cand_leaf[h] = U_W2LEAF[f->cand_tok[h]];
    }

    /* Organ 3: Dual-Key MoE routing + clause evaluation */
    f->ba = m->route[l0] % c->B;
    f->bb = (f->after_eos && f->q_valid) ? (f->qb % c->B) : (m->route[l1] % c->B);
    f->nf = 0;
    for (int tb = 0; tb < 2; tb++) {
        const UPool *p = &m->tab[tb];
        int b = tb == 0 ? f->ba : f->bb;
        size_t g0 = (size_t)b * p->C;
        for (int cc = 0; cc < p->C; cc++) {
            size_t g = g0 + (size_t)cc;
            int fire;
            if (cc == 0) fire = 1;
            else {
                uint16_t ip = p->inc_pos[g], in = p->inc_neg[g];
                if ((ip | in) == 0) continue;
                const uint16_t *sl = p->slot + g * U_SLOTS;
                uint32_t xm = 0;
                for (int l = 0; l < U_SLOTS; l++) xm |= (uint32_t)f->pl[sl[l] >> 9][sl[l] & 511U] << l;
                fire = ((xm & ip) == ip) && ((~xm & in) == in);
            }
            if (fire) {
                f->fired_tab[f->nf] = (uint16_t)tb;
                f->fired_c[f->nf] = (uint16_t)cc;
                f->ck[f->nf] = u_clause_key(tb, b, cc);
                f->nf++;
            }
        }
    }
    if (c->use_kv && f->after_eos && f->cand_ok[HD_Q0] && f->q_valid) {
        for (int w = 0; w < CONCEPT_WORDS; w++) {
            uint64_t bm = f->z_mem0[w];
            while (bm) {
                int j = (w << 6) + __builtin_ctzll(bm);
                bm &= bm - 1ULL;
                f->fired_tab[f->nf] = 2;
                f->fired_c[f->nf] = (uint16_t)(c->C + 1);
                f->ck[f->nf] = u_mix64(0x5A3E00ULL ^ ((uint64_t)f->qb << 10) ^ (uint64_t)j);
                f->nf++;
            }
        }
    }
    f->nng = 0;
    if (c->ngram > 0) {
        uint64_t h = 0x4E4752414DULL;
        uint16_t lag[4] = { l0, l1, l2, l3 };
        for (int k = 0; k < c->ngram && k < 4; k++) {
            if (t - k < lo_bound) break;
            h = u_mix64(h ^ ((uint64_t)lag[k] << 8) ^ (uint64_t)(k + 1));
            f->ngk[k] = h; f->nng = k + 1;
        }
        for (int k = f->nng; k < 4; k++) f->ngk[k] = 0;
        f->ngk[4] = (c->ngram >= 2 && t - 1 >= lo_bound) ? u_mix64(0x534B4950ULL ^ ((uint64_t)l1 << 8)) : 0;
    }
    f->cache_on = c->use_kv && c->cache;
    f->ctx_tree_on = c->use_ctx && c->ctx_tree && (m->ctx != NULL);
    f->mem_tree_on = c->use_kv && c->ctx_tree && f->cand_ok[HD_Q0] && f->after_eos;
}

static inline int u_nc_gather(const UModel *m, const UFwd *f, int n, int n0[5], int n1[5]) {
    int hi = 0;
    for (int k = 0; k < 5; k++) {
        n0[k] = 0; n1[k] = 0;
        if (!f->ngk[k]) continue;
        uint16_t cell = m->NC[u_nc_idx(m, f->ngk[k], n)];
        if ((cell >> 10) == (uint16_t)(f->ngk[k] >> 58)) { n0[k] = (cell >> 5) & 31; n1[k] = cell & 31; }
        if (k < 4 && n0[k] + n1[k] > 0) hi = k + 1;
    }
    return hi;
}

static inline int u_code_delta(const UModel *m, const uint64_t code[CONCEPT_WORDS], int d, uint32_t prefix, int n) {
    int delta;
    if (d <= U_NSIG_MAXD) {
        delta = popcnt512_and(code, U_NSIG[n][1]) - popcnt512_and(code, U_NSIG[n][0]);
    } else if (d == 11) {
        uint32_t base = prefix << 2;
        int a0 = popcnt512_and(code, m->codes[U_LEAF2W[base]]);
        int a1 = popcnt512_and(code, m->codes[U_LEAF2W[base + 1]]);
        int b0 = popcnt512_and(code, m->codes[U_LEAF2W[base + 2]]);
        int b1 = popcnt512_and(code, m->codes[U_LEAF2W[base + 3]]);
        delta = (b0 > b1 ? b0 : b1) - (a0 > a1 ? a0 : a1);
    } else {
        uint32_t base = prefix << 1;
        delta = popcnt512_and(code, m->codes[U_LEAF2W[base + 1]]) -
                popcnt512_and(code, m->codes[U_LEAF2W[base]]);
    }
    return u_clamp(delta, -16, 16) + 16;
}

static inline int32_t u_node_logit(const UModel *m, const UFwd *f, int d, uint32_t prefix) {
    int n = (1 << d) - 1 + (int)prefix;
    int32_t s_loc = 0, s_mem = 0;
    int half_c = m->cfg.C / 2;
    for (int k = 0; k < f->nf; k++) {
        int32_t w = m->W[u_widx(m, f->ck[k], n)];
        if (f->fired_c[k] > half_c && f->after_eos) s_mem += w;
        else s_loc += w;
    }
    int32_t fine = (int32_t)m->bias[n] + m->cfg.wscale * s_loc + (m->cfg.wscale * 4) * s_mem;
    for (int h = 0; h < U_HEADS; h++) {
        if (!f->cand_ok[h]) continue;
        if ((f->cand_leaf[h] >> (U_DEPTH - d)) != prefix) continue;
        int g = m->G[h][f->after_eos][f->dir_bit[h]][f->lvl[h]][d];
        if (h >= HD_Q0 && f->after_eos && f->q_valid && f->q_owned) {
            int tk = h - HD_Q0, db = f->dir_bit[h];
            int nh = m->Qhit[tk][f->qb][db][d], nm = m->Qmiss[tk][f->qb][db][d];
            if (nh > nm) {
                int clo = (int)U_CLO[nm][nh] << U_FRAC;
                g += (f->lvl[h] >= 4) ? clo : (clo >> 1);
            }
        }
        fine += u_bit(d, f->cand_leaf[h]) ? g : -g;
    }
    if (f->ctx_tree_on) {
        fine += m->CtxW[d][u_code_delta(m, f->z_ctx, d, prefix, n)];
    }
    if (f->mem_tree_on) {
        fine += m->MemW[f->dir_bit[HD_Q0]][d][u_code_delta(m, f->z_mem0, d, prefix, n)];
    }
    if (m->NC && f->nng) {
        int n0[5], n1[5];
        int hi = u_nc_gather(m, f, n, n0, n1);
        for (int k = 0; k < 5; k++) {
            if (!f->ngk[k]) continue;
            int cf = u_qlog(n0[k] + n1[k]);
            fine += m->NFb[hi][k][d][cf] + ((m->NFw[hi][k][d][cf] * U_CLO[n0[k]][n1[k]]) >> 6);
        }
    }
    if (f->cache_on) {
        int ch = (1 << (d + 1)) - 1 + 2 * (int)prefix;
        fine += m->CW[0][d][u_qlog(m->ring.cntL[ch])][u_qlog(m->ring.cntL[ch + 1])];
        fine += m->CW[1][d][u_qlog(m->ring.cntS[ch])][u_qlog(m->ring.cntS[ch + 1])];
    }
    return fine >> U_FRAC;
}

static uint32_t u_score(const UModel *m, const UFwd *f, uint16_t target, int32_t err[U_DEPTH]) {
    uint32_t leaf = U_W2LEAF[target];
    uint32_t bits = 0;
    for (int d = 0; d < U_DEPTH; d++) {
        uint32_t prefix = leaf >> (U_DEPTH - d);
        int q = u_sig(u_node_logit(m, f, d, prefix));
        int y = u_bit(d, leaf);
        int pq = y ? q : 4096 - q;
        bits += U_CE[pq];
        if (err) err[d] = y ? (4096 - q) : -q;
    }
    return bits;
}

/* ---------- local zero-backprop learning ---------- */

static inline uint32_t u_rand12(UModel *m) { return (uint32_t)(xorshift64star(&m->rng) >> 52); }

static inline int u_sr(UModel *m, int32_t e, int mult) {
    int64_t x = (int64_t)e * mult * m->lr16;
    int neg = x < 0;
    uint64_t a = (uint64_t)(neg ? -x : x) >> 4;
    int q = (int)(a >> 12);
    if (u_rand12(m) < (uint32_t)(a & 4095U)) q++;
    return neg ? -q : q;
}

static void u_refresh_inc(UPool *p, size_t g) {
    const int8_t *ta = p->ta + g * 2 * U_SLOTS;
    uint16_t ip = 0, in = 0;
    for (int l = 0; l < U_SLOTS; l++) {
        if (ta[l] >= 0) ip |= (uint16_t)(1U << l);
        if (ta[U_SLOTS + l] >= 0) in |= (uint16_t)(1U << l);
    }
    p->inc_pos[g] = ip; p->inc_neg[g] = in;
}

static inline int u_ta_mean_included(const UPool *p, size_t g) {
    const int8_t *ta = p->ta + g * 2 * U_SLOTS;
    int s = 0, n = 0;
    for (int l = 0; l < 2 * U_SLOTS; l++) if (ta[l] >= 0) { s += ta[l]; n++; }
    return n ? s / n : 0;
}

static void u_clause_feedback(UModel *m, const UFwd *f, int tb, int b, int cc, int fired, int32_t h) {
    UPool *p = &m->tab[tb];
    size_t g = (size_t)b * p->C + (size_t)cc;
    int8_t *ta = p->ta + g * 2 * U_SLOTS;
    const uint16_t *sl = p->slot + g * U_SLOTS;
    uint32_t ah = (uint32_t)(h < 0 ? -h : h);
    if (ah > 4095U) ah = 4095U;
    if (u_rand12(m) >= ah) return;
    if (m->cfg.consolidate && p->mature[g] && (xorshift64star(&m->rng) & 15ULL) != 0ULL) return;
    uint32_t xm = 0;
    for (int l = 0; l < U_SLOTS; l++) xm |= (uint32_t)f->pl[sl[l] >> 9][sl[l] & 511U] << l;
    int n_inc = __builtin_popcount((uint32_t)p->inc_pos[g]) + __builtin_popcount((uint32_t)p->inc_neg[g]);
    int cap = (cc > p->C / 2) ? 2 : m->cfg.ta_cap;
    if (fired && h > 0) {
        for (int l = 0; l < 2 * U_SLOTS; l++) {
            int lit = (l < U_SLOTS) ? (int)((xm >> l) & 1U) : (int)(((~xm) >> (l - U_SLOTS)) & 1U);
            if (lit) {
                if (ta[l] >= 0) { if (ta[l] < U_TA_MAX && (xorshift64star(&m->rng) & 1ULL)) ta[l]++; }
                else if (n_inc < cap && (xorshift64star(&m->rng) & 7ULL) == 0ULL) { ta[l]++; if (ta[l] >= 0) n_inc++; }
            } else if (ta[l] > U_TA_MIN && (xorshift64star(&m->rng) & 7ULL) == 0ULL) {
                ta[l]--;
            }
        }
    } else if (fired && h < 0) {
        int cand[2 * U_SLOTS], nc = 0;
        for (int l = 0; l < 2 * U_SLOTS; l++) {
            int lit = (l < U_SLOTS) ? (int)((xm >> l) & 1U) : (int)(((~xm) >> (l - U_SLOTS)) & 1U);
            if (!lit && ta[l] < 0) cand[nc++] = l;
        }
        if (nc > 0 && n_inc < cap + (cc > p->C / 2 ? 0 : 2)) {
            int l = cand[xorshift64star(&m->rng) % (uint64_t)nc];
            ta[l] = (int8_t)(ta[l] + 2 > U_TA_MAX ? U_TA_MAX : ta[l] + 2);
        }
    } else if (!fired && h > 0) {
        int cand[2 * U_SLOTS], nc = 0;
        for (int l = 0; l < 2 * U_SLOTS; l++) {
            int lit = (l < U_SLOTS) ? (int)((xm >> l) & 1U) : (int)(((~xm) >> (l - U_SLOTS)) & 1U);
            if (!lit && ta[l] >= 0) cand[nc++] = l;
        }
        if (nc > 0 && n_inc > 1) {
            int l = cand[xorshift64star(&m->rng) % (uint64_t)nc];
            ta[l] = (int8_t)(ta[l] - 2 < U_TA_MIN ? U_TA_MIN : ta[l] - 2);
        }
    }
    u_refresh_inc(p, g);
    if (p->upd[g] < 65535U) p->upd[g]++;
    if (m->cfg.consolidate && !p->mature[g] && p->upd[g] >= (uint16_t)m->cfg.cons_min_upd &&
        u_ta_mean_included(p, g) >= m->cfg.cons_thresh) p->mature[g] = 1U;
}

/* Wall-3 tagged bucket claim + online boilerplate tracker (512 direct-mapped opener frames, 0 hardcoded words) */
static int ukvq_claim_and_boiler(UModel *m, int qb, uint32_t qtag, const uint16_t *q_arr, int q_len) {
    UKVQ *q = &m->kvq;
    if (q->q_tag[qb] != qtag) {
        if (q->q_seen[qb] >= 16U) return 0;   /* established frame keeps its bucket cleanly */
        q->q_tag[qb] = qtag;
        q->q_seen[qb] = 0;
        memset(q->q_bit_cnt + (size_t)qb * CONCEPT_M, 0, CONCEPT_M);
        memset(q->q_boiler[qb], 0, sizeof(q->q_boiler[qb]));
        /* clear previous short-lived occupant's query weights and copy-pointer counts */
        for (int tk = 0; tk < U_QTICKS; tk++) {
            int base_c = (tk * U_QB + qb) * U_QC;
            memset(q->W_val + (size_t)base_c * CONCEPT_M, 0, (size_t)U_QC * CONCEPT_M);
            memset(q->W_mode + (size_t)base_c * 3, 0, (size_t)U_QC * 3);
            memset(m->Qhit[tk][qb], 0, sizeof(m->Qhit[tk][qb]));
            memset(m->Qmiss[tk][qb], 0, sizeof(m->Qmiss[tk][qb]));
        }
    }
    if (q->q_seen[qb] >= 200U || (m->cfg.consolidate && q->q_seen[qb] >= 128U)) return 1;
    uint64_t q_or[CONCEPT_WORDS];
    memset(q_or, 0, sizeof(q_or));
    for (int i = 0; i < q_len; i++) {
        uint16_t w = q_arr[i];
        if (w >= U_STOP && w != 1U) for (int z = 0; z < CONCEPT_WORDS; z++) q_or[z] |= m->codes[w][z];
    }
    q->q_seen[qb]++;
    uint32_t seen = q->q_seen[qb];
    uint32_t thresh = (seen * 9U) / 10U;
    uint8_t *cnt = q->q_bit_cnt + (size_t)qb * CONCEPT_M;
    memset(q->q_boiler[qb], 0, sizeof(q->q_boiler[qb]));
    for (int j = 0; j < CONCEPT_M; j++) {
        if ((q_or[j >> 6] >> (j & 63)) & 1ULL) if (cnt[j] < 250U) cnt[j]++;
        if (seen >= 10U && (uint32_t)cnt[j] > thresh) q->q_boiler[qb][j >> 6] |= 1ULL << (j & 63);
    }
    return 1;
}

/* Local first-order zero-backprop update for one Wall-3 query tick */
static void ukvq_train_tick(UModel *m, int tick, int qb, const uint64_t x_q[CONCEPT_WORDS],
                            const uint64_t q_work[CONCEPT_WORDS], const uint64_t Q_val[CONCEPT_WORDS],
                            int gL, int gR, int gV, const uint8_t fires[U_QC], int s_target, int s_pred) {
    const URing *r = &m->ring;
    const uint64_t *v_star = m->codes[r->tok[s_target]];
    int tL = ukvq_key_norm(q_work, r->lkey[s_target], r->lpop[s_target]);
    int tR = ukvq_key_norm(q_work, r->rkey[s_target], r->rpop[s_target]);
    int tV = popcnt512_and(Q_val, v_star);
    int pL = (s_pred >= 0) ? ukvq_key_norm(q_work, r->lkey[s_pred], r->lpop[s_pred]) : 0;
    int pR = (s_pred >= 0) ? ukvq_key_norm(q_work, r->rkey[s_pred], r->rpop[s_pred]) : 0;
    int pV = (s_pred >= 0) ? popcnt512_and(Q_val, m->codes[r->tok[s_pred]]) : 0;
    int sc_t = gL * tL + gR * tR + gV * tV;
    int sc_p = (s_pred >= 0) ? (gL * pL + gR * pR + gV * pV) : 0;
    int mviol = (s_pred != s_target || sc_t <= sc_p + 24);
    int dL = mviol ? ((tL > pL) ? 1 : (tL < pL ? -1 : 0)) : 0;
    int dR = mviol ? ((tR > pR) ? 1 : (tR < pR ? -1 : 0)) : 0;
    int dV = mviol ? ((tV > pV) ? 1 : (tV < pV ? -1 : 0)) : 0;
    if (dL == 0 && dR == 0) { if (tL > tR + 2) dL = 1; else if (tR > tL + 2) dR = 1; }

    int base_c = (tick * U_QB + qb) * U_QC;
    for (int ci = 0; ci < U_QC; ci++) {
        if (!fires[ci]) continue;
        int c = base_c + ci;
        UKVQClause *cl = &m->kvq.cl[c];
        if (m->cfg.consolidate && cl->mature && (xorshift64star(&m->rng) & 15ULL) != 0ULL) continue;
        int8_t *wv = m->kvq.W_val + (size_t)c * CONCEPT_M;
        for (int w = 0; w < CONCEPT_WORDS; w++) {
            uint64_t bm = v_star[w];
            while (bm) {
                int j = (w << 6) + __builtin_ctzll(bm);
                bm &= bm - 1ULL;
                if (wv[j] < 120) wv[j] = (int8_t)(wv[j] + 2);
            }
        }
        /* contrastive hardest-negative pushdown when s_pred missed (rejects verbs/preps cleanly) */
        if (s_pred >= 0 && s_pred != s_target) {
            const uint64_t *v_neg = m->codes[r->tok[s_pred]];
            for (int w = 0; w < CONCEPT_WORDS; w++) {
                uint64_t bm = v_neg[w] & ~v_star[w];
                while (bm) {
                    int j = (w << 6) + __builtin_ctzll(bm);
                    bm &= bm - 1ULL;
                    if (wv[j] > -120) wv[j] = (int8_t)(wv[j] - 2);
                }
            }
        }
        for (int k = 0; k < 128; k++) {
            int j = (int)(xorshift64star(&m->rng) & (CONCEPT_M - 1));
            if (((v_star[j >> 6] >> (j & 63)) & 1ULL) == 0ULL) {
                if (wv[j] > -120) wv[j]--;
            }
        }
        int8_t *wm = m->kvq.W_mode + (size_t)c * 3;
        wm[0] = (int8_t)u_clamp(wm[0] + dL, -64, 64);
        wm[1] = (int8_t)u_clamp(wm[1] + dR, -64, 64);
        wm[2] = (int8_t)u_clamp(wm[2] + dV, -64, 64);
        if (ci > 0) {
            for (int l = 0; l < U_QLIT; l++) {
                int b = (int)((x_q[cl->lit_idx[l] >> 6] >> (cl->lit_idx[l] & 63)) & 1ULL);
                if (b) {
                    if (cl->ta_pos[l] >= 0) { if (cl->ta_pos[l] < U_QTA_MAX) cl->ta_pos[l]++; }
                    else if (cl->n_inc < U_QMAXINC && (xorshift64star(&m->rng) & 7ULL) == 0ULL) cl->ta_pos[l]++;
                    if (cl->ta_neg[l] > U_QTA_MIN && (xorshift64star(&m->rng) & 3ULL) == 0ULL) cl->ta_neg[l]--;
                } else {
                    if (cl->ta_neg[l] >= 0) { if (cl->ta_neg[l] < U_QTA_MAX) cl->ta_neg[l]++; }
                    else if (cl->n_inc < U_QMAXINC && (xorshift64star(&m->rng) & 7ULL) == 0ULL) cl->ta_neg[l]++;
                    if (cl->ta_pos[l] > U_QTA_MIN && (xorshift64star(&m->rng) & 3ULL) == 0ULL) cl->ta_pos[l]--;
                }
            }
            ukvq_rebuild_pre4(cl);
        }
        if (cl->upd < 65535U) cl->upd++;
        if (m->cfg.consolidate && !cl->mature && cl->upd >= 64U) cl->mature = 1U;
    }
}

static void u_learn_kvq(UModel *m, const UFwd *f, uint16_t y, int64_t t) {
    if (!m->cfg.use_kv || !f->q_valid || !f->after_eos) return;
    int owned = (f->q_len >= 2) ? ukvq_claim_and_boiler(m, f->qb, f->qtag, f->q_arr, f->q_len) : f->q_owned;
    if (!owned || y < U_STOP || y == 1U) return;
    const URing *r = &m->ring;

    /* Case A: find exact earlier occurrence of y in the ring before the query clause */
    int s_star = -1, best_direct = -1;
    for (int k = 0; k < r->n; k++) {
        int s = u_ring_slot(r, k);
        if (t - r->pos[s] >= m->cfg.W) break;
        if (r->pos[s] >= f->q_min_pos) continue;
        if (r->tok[s] == y) {
            int dL = ukvq_key_norm(f->q_work0, r->lkey[s], r->lpop[s]);
            int dR = ukvq_key_norm(f->q_work0, r->rkey[s], r->rpop[s]);
            int dm = dL > dR ? dL : dR;
            if (dm > best_direct) { best_direct = dm; s_star = s; }
        }
    }
    if (s_star >= 0) {
        if (best_direct >= 8) {
            ukvq_train_tick(m, 0, f->qb, f->x_q[0], f->q_work0, f->Q_val[0],
                            f->g_L[0], f->g_R[0], f->g_val[0], f->q_fires[0], s_star, f->j_slot[0]);
        } else if (m->cfg.ticks >= 2) {
            /* 2-hop schema-free backward POPCNT chaining (0 bridge labels, Wall-3 product score) */
            int s_mid = -1, best_ch = 0, bm_q = 0, bm_s = 0;
            int64_t ps = r->pos[s_star];
            for (int k = 0; k < r->n; k++) {
                int s = u_ring_slot(r, k);
                if (t - r->pos[s] >= m->cfg.W) break;
                if (r->pos[s] >= f->q_min_pos) continue;
                int64_t dp = r->pos[s] - ps;
                if (dp >= -U_KVWIN && dp <= U_KVWIN) continue;
                int oqL = ukvq_key_norm(f->q_work0, r->lkey[s], r->lpop[s]);
                int oqR = ukvq_key_norm(f->q_work0, r->rkey[s], r->rpop[s]);
                int oq = oqL > oqR ? oqL : oqR;
                if (oq < 7) continue;
                int osL = ukvq_key_norm(m->codes[r->tok[s]], r->lkey[s_star], r->lpop[s_star]);
                int osR = ukvq_key_norm(m->codes[r->tok[s]], r->rkey[s_star], r->rpop[s_star]);
                int os = osL > osR ? osL : osR;
                if (os < 7) continue;
                int sc = oq * os;
                if (sc > best_ch) { best_ch = sc; s_mid = s; bm_q = oq; bm_s = os; }
            }
            if (s_mid >= 0 && bm_q >= 7 && bm_s >= 7) {
                ukvq_train_tick(m, 0, f->qb, f->x_q[0], f->q_work0, f->Q_val[0],
                                f->g_L[0], f->g_R[0], f->g_val[0], f->q_fires[0], s_mid, f->j_slot[0]);
                uint64_t x1[CONCEPT_WORDS], r3[CONCEPT_WORDS], qv1[CONCEPT_WORDS];
                u_rotL(m->codes[r->tok[s_mid]], r3, 3);
                for (int z = 0; z < CONCEPT_WORDS; z++) x1[z] = f->x_q[0][z] | r3[z];
                int gL1, gR1, gV1;
                uint8_t f1[U_QC];
                ukvq_eval_clauses(m, 1, f->qb, x1, qv1, &gL1, &gR1, &gV1, f1);
                ukvq_train_tick(m, 1, f->qb, x1, m->codes[r->tok[s_mid]], qv1, gL1, gR1, gV1, f1, s_star, f->j_slot[1]);
            }
        }
        return;
    }

    /* Case B (non-extractive semantic target at clause start, e.g. category synthesis) */
    int s_sem = -1, best_sc = -1;
    for (int k = 0; k < r->n; k++) {
        int s = u_ring_slot(r, k);
        if (t - r->pos[s] >= m->cfg.W) break;
        if (r->pos[s] >= f->q_min_pos) continue;
        int dL = ukvq_key_norm(f->q_work0, r->lkey[s], r->lpop[s]);
        int dR = ukvq_key_norm(f->q_work0, r->rkey[s], r->rpop[s]);
        int dm = dL > dR ? dL : dR;
        if (dm < 8) continue;
        int ov_y = popcnt512_and(m->codes[r->tok[s]], m->codes[y]);
        int tf = m->cfg.cache ? (int)r->cntL[(1 << U_DEPTH) - 1 + (int)U_W2LEAF[r->tok[s]]] : 1;
        int tf_bonus = (tf == 1) ? 10 : (tf > 2 ? -10 : 0);
        int sc = 2 * ov_y + ((int)U_IDF[r->tok[s]] / 2) + (dm / 2) + tf_bonus;
        if (sc > best_sc) { best_sc = sc; s_sem = s; }
    }
    if (s_sem >= 0) {
        ukvq_train_tick(m, 0, f->qb, f->x_q[0], f->q_work0, f->Q_val[0],
                        f->g_L[0], f->g_R[0], f->g_val[0], f->q_fires[0], s_sem, f->j_slot[0]);
    }
}

static void u_learn(UModel *m, const UFwd *f, uint16_t target, const int32_t err[U_DEPTH], int64_t t) {
    uint32_t leaf = U_W2LEAF[target];
    int helpful[2 * U_MAXC + 8];
    memset(helpful, 0, (size_t)f->nf * sizeof(int));
    int half_c = m->cfg.C / 2;
    for (int d = 0; d < U_DEPTH; d++) {
        int n = u_node(d, leaf);
        int32_t e = err[d];
        for (int k = 0; k < f->nf; k++) {
            uint32_t wi = u_widx(m, f->ck[k], n);
            int w = m->W[wi];
            helpful[k] += (w > 0) ? e : (w < 0 ? -e : 0);
            int tb = f->fired_tab[k];
            if (m->cfg.consolidate) {
                if (tb < 2) {
                    size_t g = (size_t)(tb == 0 ? f->ba : f->bb) * m->tab[tb].C + f->fired_c[k];
                    if (m->tab[tb].mature[g] && (xorshift64star(&m->rng) & 15ULL) != 0ULL) continue;
                } else if (f->q_owned && m->kvq.q_seen[f->qb] >= 64U && (xorshift64star(&m->rng) & 15ULL) != 0ULL) {
                    continue;
                }
            }
            int wmult = (f->fired_c[k] > half_c && f->after_eos) ? (m->cfg.wstep * 4) : m->cfg.wstep;
            int dw = m->cfg.wnorm ? u_sr(m, (int32_t)(((int64_t)e * wmult * 16) / f->nf), 1)
                                  : u_sr(m, e, wmult);
            if (dw) m->W[wi] = (int8_t)u_clamp(w + dw, -127, 127);
        }
        if (!m->cfg.consolidate || m->bias_upd[n] < 512U || (xorshift64star(&m->rng) & 7ULL) == 0ULL) {
            m->bias[n] = (int16_t)u_clamp(m->bias[n] + u_sr(m, e, m->cfg.bstep), -U_FMAX, U_FMAX);
            if (m->bias_upd[n] < 65535U) m->bias_upd[n]++;
        }
        for (int h = 0; h < U_HEADS; h++) {
            if (!f->cand_ok[h]) continue;
            if ((f->cand_leaf[h] >> (U_DEPTH - d)) != (leaf >> (U_DEPTH - d))) continue;
            int cdir = u_bit(d, f->cand_leaf[h]) ? 1 : -1;
            int16_t *gp = &m->G[h][f->after_eos][f->dir_bit[h]][f->lvl[h]][d];
            *gp = (int16_t)u_clamp(*gp + cdir * u_sr(m, e, m->cfg.gstep), -U_FMAX, U_FMAX);
            if (h >= HD_Q0 && f->after_eos && f->q_valid && f->q_owned) {
                int tk = h - HD_Q0, db = f->dir_bit[h];
                int nh = m->Qhit[tk][f->qb][db][d], nm = m->Qmiss[tk][f->qb][db][d];
                if (!m->cfg.consolidate || nh + nm < 24 || (xorshift64star(&m->rng) & 7ULL) == 0ULL) {
                    if (u_bit(d, f->cand_leaf[h]) == u_bit(d, leaf)) nh++; else nm++;
                    if (nh > 31 || nm > 31) { nh = (nh + 1) >> 1; nm = (nm + 1) >> 1; }
                    m->Qhit[tk][f->qb][db][d] = (uint8_t)nh;
                    m->Qmiss[tk][f->qb][db][d] = (uint8_t)nm;
                }
            }
        }
        if (f->ctx_tree_on) {
            int idx = u_code_delta(m, f->z_ctx, d, leaf >> (U_DEPTH - d), n);
            int16_t *cp = &m->CtxW[d][idx];
            *cp = (int16_t)u_clamp(*cp + u_sr(m, e, m->cfg.gstep), -U_FMAX, U_FMAX);
        }
        if (f->mem_tree_on) {
            int idx = u_code_delta(m, f->z_mem0, d, leaf >> (U_DEPTH - d), n);
            int16_t *mp = &m->MemW[f->dir_bit[HD_Q0]][d][idx];
            *mp = (int16_t)u_clamp(*mp + u_sr(m, e, m->cfg.gstep * 2), -U_FMAX, U_FMAX);
        }
        if (m->NC && f->nng) {
            int y = u_bit(d, leaf);
            int g0[5], g1[5];
            int hi = u_nc_gather(m, f, n, g0, g1);
            for (int k = 0; k < 5; k++) {
                if (!f->ngk[k]) continue;
                int n0 = g0[k], n1 = g1[k];
                int cf = u_qlog(n0 + n1);
                int16_t *fb = &m->NFb[hi][k][d][cf], *fw = &m->NFw[hi][k][d][cf];
                *fb = (int16_t)u_clamp(*fb + u_sr(m, e, m->cfg.nfstep), -U_FMAX, U_FMAX);
                *fw = (int16_t)u_clamp(*fw + u_sr(m, (int32_t)(((int64_t)e * U_CLO[n0][n1]) >> 6), m->cfg.nfstep), -32000, 32000);
                uint32_t ci = u_nc_idx(m, f->ngk[k], n);
                uint16_t cell = m->NC[ci], chk = (uint16_t)(f->ngk[k] >> 58);
                if ((cell >> 10) != chk) {
                    int r0 = (cell >> 5) & 31, r1 = cell & 31;
                    /* maturity consolidation: never evict/age established cells when consolidate=1 */
                    if (m->cfg.consolidate && r0 + r1 >= 4) continue;
                    if (r0 + r1 > 1) {
                        if ((u_rand12(m) & 3U) == 0U)
                            m->NC[ci] = (uint16_t)((cell & 0xFC00U) | ((uint16_t)(r0 >> 1) << 5) | (uint16_t)(r1 >> 1));
                        continue;
                    }
                    n0 = 0; n1 = 0;
                } else if (m->cfg.consolidate && (n0 + n1 >= 24) && (xorshift64star(&m->rng) & 7ULL) != 0ULL) {
                    continue;
                }
                if (y) n1++; else n0++;
                if (n0 > 31 || n1 > 31) { n0 = (n0 + 1) >> 1; n1 = (n1 + 1) >> 1; }
                m->NC[ci] = (uint16_t)((chk << 10) | ((uint16_t)n0 << 5) | (uint16_t)n1);
            }
        }
        if (f->cache_on) {
            int ch = (1 << (d + 1)) - 1 + 2 * (int)(leaf >> (U_DEPTH - d));
            int16_t *c0 = &m->CW[0][d][u_qlog(m->ring.cntL[ch])][u_qlog(m->ring.cntL[ch + 1])];
            int16_t *c1 = &m->CW[1][d][u_qlog(m->ring.cntS[ch])][u_qlog(m->ring.cntS[ch + 1])];
            *c0 = (int16_t)u_clamp(*c0 + u_sr(m, e, m->cfg.gstep), -U_FMAX, U_FMAX);
            *c1 = (int16_t)u_clamp(*c1 + u_sr(m, e, m->cfg.gstep), -U_FMAX, U_FMAX);
        }
    }
    /* generator Tsetlin feedback */
    for (int k = 0; k < f->nf; k++) {
        int tb = f->fired_tab[k];
        if (tb >= 2 || f->fired_c[k] == 0) continue;
        u_clause_feedback(m, f, tb, tb == 0 ? f->ba : f->bb, f->fired_c[k], 1, helpful[k] / 4);
    }
    for (int tb = 0; tb < 2; tb++) {
        int b = tb == 0 ? f->ba : f->bb;
        for (int s = 0; s < m->cfg.k_nf; s++) {
            int cc = 1 + (int)(xorshift64star(&m->rng) % (uint64_t)(m->cfg.C - 1));
            int already = 0;
            for (int k = 0; k < f->nf; k++) if (f->fired_tab[k] == tb && f->fired_c[k] == cc) { already = 1; break; }
            if (already) continue;
            uint64_t ck = u_clause_key(tb, b, cc);
            int32_t h = 0;
            for (int d = 0; d < U_DEPTH; d++) {
                int w = m->W[u_widx(m, ck, u_node(d, leaf))];
                h += (w > 0) ? err[d] : (w < 0 ? -err[d] : (err[d] > 0 ? err[d] : -err[d]) / 4);
            }
            if (h > 0) u_clause_feedback(m, f, tb, b, cc, 0, h / 4);
        }
    }
    /* Wall-3 local zero-backprop query head update */
    u_learn_kvq(m, f, target, t);
}

/* ---------- streaming passes ---------- */

typedef struct {
    uint64_t bits_q16, bytes, ntok;
    uint64_t rec_bits_q16, rec_bytes, rec_ntok;
    uint64_t con_bits_q16, con_bytes, con_ntok;
    uint64_t ns;
    uint64_t copy_hit[U_HEADS], copy_ok[U_HEADS];
} UStats;

static void u_advance_state(UModel *m, const uint16_t *toks, int64_t t, int64_t lo_bound) {
    if (m->cfg.use_kv) {
        u_ring_extend_right(m, toks[t + 1], t + 1);
        u_ring_insert(m, toks, t + 1, lo_bound);
        u_ring_evict(m, t + 1);
    }
    if (m->cfg.use_ctx && m->ctx) tm_ctx_advance_slow(m->ctx, toks[t + 1]);
}

static void u_reset_stream(UModel *m) {
    u_ring_reset(&m->ring);
    if (m->ctx) tm_ctx_reset_slow(m->ctx);
}

static void u_pass(UModel *m, const uint16_t *toks, size_t n, int train, const uint8_t *vbytes,
                   const uint8_t *vtag, UStats *st) {
    memset(st, 0, sizeof(*st));
    UFwd *f = (UFwd *)alloc_aligned_zero(64, sizeof(UFwd));
    int32_t err[U_DEPTH];
    u_reset_stream(m);
    if (m->cfg.use_ctx && m->ctx) tm_ctx_advance_slow(m->ctx, toks[0]);
    if (m->cfg.use_kv) u_ring_insert(m, toks, 0, 0);
    uint64_t t0 = now_ns();
    for (size_t t = 0; t + 1 < n; t++) {
        uint16_t y = toks[t + 1];
        if (train && m->cfg.lr_decay) m->lr16 = 2 + (int)((14ULL * (uint64_t)(n - 1 - t)) / (uint64_t)(n - 1));
        u_forward(m, f, toks, (int64_t)t, 0);
        uint32_t bits = u_score(m, f, y, train ? err : NULL);
        if (train) u_learn(m, f, y, err, (int64_t)t);
        uint64_t by = vbytes ? vbytes[t + 1] : U_WLEN[y];
        st->bits_q16 += bits; st->bytes += by; st->ntok++;
        if (vtag && (vtag[t + 1] & 1U)) { st->rec_bits_q16 += bits; st->rec_bytes += by; st->rec_ntok++; }
        if (vtag && (vtag[t + 1] & 2U)) { st->con_bits_q16 += bits; st->con_bytes += by; st->con_ntok++; }
        for (int h = 0; h < U_HEADS; h++) if (f->cand_ok[h]) { st->copy_ok[h]++; if (f->cand_tok[h] == y) st->copy_hit[h]++; }
        u_advance_state(m, toks, (int64_t)t, 0);
        if (train && (t & 0xFFFFF) == 0xFFFFF) {
            fprintf(stderr, "  [train] %zu/%zu tok  bpt=%llu.%03llu\n", t + 1, n,
                    (unsigned long long)(st->bits_q16 / 65536 / st->ntok),
                    (unsigned long long)((st->bits_q16 * 1000 / 65536 / st->ntok) % 1000));
        }
    }
    st->ns = now_ns() - t0;
    m->lr16 = 16;
    free(f);
}

static void u_x10000(uint64_t bits_q16, uint64_t den, char *out, size_t sz) {
    if (!den) { snprintf(out, sz, "0.0000"); return; }
    uint64_t v = (bits_q16 * 10000ULL) / (65536ULL * den);
    snprintf(out, sz, "%llu.%04llu", (unsigned long long)(v / 10000), (unsigned long long)(v % 10000));
}

/* ---------- generative evaluation (Set B episodes) ---------- */

typedef struct { int n; uint16_t **prompt; int *plen; uint16_t *ans; uint16_t *type; uint16_t *inctx; } UGen;

static int u_load_gen(const char *path, UGen *g) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    uint32_t hdr[2];
    if (fread(hdr, 4, 2, fp) != 2 || hdr[0] != 0x5547454EU) { fclose(fp); return -1; }
    g->n = (int)hdr[1];
    g->prompt = (uint16_t **)calloc((size_t)g->n, sizeof(uint16_t *));
    g->plen = (int *)calloc((size_t)g->n, sizeof(int));
    g->ans = (uint16_t *)calloc((size_t)g->n, 2);
    g->type = (uint16_t *)calloc((size_t)g->n, 2);
    g->inctx = (uint16_t *)calloc((size_t)g->n, 2);
    for (int i = 0; i < g->n; i++) {
        uint16_t h[4];
        if (fread(h, 2, 4, fp) != 4) { fclose(fp); return -1; }
        g->plen[i] = h[0]; g->ans[i] = h[1]; g->type[i] = h[2]; g->inctx[i] = h[3];
        g->prompt[i] = (uint16_t *)malloc((size_t)h[0] * 2 + 64);
        if (fread(g->prompt[i], 2, h[0], fp) != h[0]) { fclose(fp); return -1; }
    }
    fclose(fp);
    return 0;
}

static void u_full_dist(const UModel *m, const UFwd *f, uint32_t *bits_out) {
    static uint32_t acc[2 * VOCAB_SIZE];
    acc[0] = 0;
    for (int d = 0; d < U_DEPTH; d++) {
        int width = 1 << d;
        for (int p = width - 1; p >= 0; p--) {
            uint32_t base = acc[p];
            int q = u_sig(u_node_logit(m, f, d, (uint32_t)p));
            acc[2 * p] = base + U_CE[4096 - q];
            acc[2 * p + 1] = base + U_CE[q];
        }
    }
    for (int l = 0; l < VOCAB_SIZE; l++) bits_out[U_LEAF2W[l]] = acc[l];
}

static uint16_t u_sample(UModel *m, const UFwd *f, uint32_t *bits) {
    uint32_t prefix = 0, b = 0;
    for (int d = 0; d < U_DEPTH; d++) {
        int q = u_sig(u_node_logit(m, f, d, prefix));
        int y = (int)(u_rand12(m) < (uint32_t)q);
        b += U_CE[y ? q : 4096 - q];
        prefix = (prefix << 1) | (uint32_t)y;
    }
    *bits = b;
    return U_LEAF2W[prefix];
}

typedef struct {
    int n[3], greedy[3], m16[3], cat3[3], top5[3], q0_hit[3], q1_hit[3];
    uint64_t ans_bits_q16[3];
    uint64_t ns;
} UGenStats;

static void u_gen_eval(UModel *m, const UGen *g, UGenStats *gs) {
    memset(gs, 0, sizeof(*gs));
    UFwd *f = (UFwd *)alloc_aligned_zero(64, sizeof(UFwd));
    uint32_t *dist = (uint32_t *)malloc(VOCAB_SIZE * sizeof(uint32_t));
    const uint16_t cats[3] = { 1327, 1204, 1760 };  /* animal, person, vehicle (0-indexed vocab.txt) */
    uint64_t t0 = now_ns();
    uint16_t *buf = (uint16_t *)malloc((size_t)(U_MAXW + 64) * 2);
    for (int e = 0; e < g->n; e++) {
        const uint16_t *pr = g->prompt[e];
        int L = g->plen[e], ty = g->type[e] > 2 ? 2 : g->type[e];
        memcpy(buf, pr, (size_t)L * 2);
        u_reset_stream(m);
        if (m->cfg.use_ctx && m->ctx) tm_ctx_advance_slow(m->ctx, buf[0]);
        if (m->cfg.use_kv) u_ring_insert(m, buf, 0, 0);
        for (int t = 0; t + 1 < L; t++) u_advance_state(m, buf, t, 0);
        u_forward(m, f, buf, L - 1, 0);
        u_full_dist(m, f, dist);
        uint16_t ans = g->ans[e];
        int best = 2, rank = 0;
        for (int v = 2; v < VOCAB_SIZE; v++) if (dist[v] < dist[best]) best = v;
        for (int v = 2; v < VOCAB_SIZE; v++) if (dist[v] < dist[ans]) rank++;
        gs->n[ty]++;
        gs->greedy[ty] += (best == ans);
        gs->top5[ty] += (rank < 5);
        gs->ans_bits_q16[ty] += dist[ans];
        if (f->cand_ok[HD_Q0] && f->cand_tok[HD_Q0] == ans) gs->q0_hit[ty]++;
        if (f->cand_ok[HD_Q1] && f->cand_tok[HD_Q1] == ans) gs->q1_hit[ty]++;
        if (ty == 2) {
            int bc = 0;
            for (int k = 1; k < 3; k++) if (dist[cats[k]] < dist[cats[bc]]) bc = k;
            gs->cat3[ty] += (cats[bc] == ans);
        }
        /* M rollouts with FluencyVeto + BBVeto; majority over survivors */
        uint16_t first[64];
        uint32_t fbits[64];
        int nsurv = 0;
        uint16_t qwords[U_QWIN];
        int nq = 0;
        for (int k = L - 3; k >= 0 && k >= L - 3 - U_QWIN && nq < U_QWIN; k--) {
            if (buf[k] == 0U) break;
            if (buf[k] >= U_STOP) qwords[nq++] = buf[k];
        }
        uint64_t rng_save = m->rng;
        for (int r = 0; r < m->cfg.M && r < 64; r++) {
            uint32_t b0;
            uint16_t tk = u_sample(m, f, &b0);
            int veto = 0;
            if (tk < 2U || tk == buf[L - 1]) veto = 1;
            for (int k = 0; k < nq; k++) if (qwords[k] == tk) veto = 1;
            if (!veto && m->cfg.rollout_len > 1) {
                int LL = L;
                buf[LL] = tk;
                for (int s = 1; s < m->cfg.rollout_len && s < 8; s++) {
                    u_forward(m, f, buf, LL, 0);
                    uint32_t bb;
                    uint16_t nx = u_sample(m, f, &bb);
                    LL++;
                    buf[LL] = nx;
                    if (nx == 1U || nx == buf[LL - 1]) { veto = 1; break; }
                }
                u_forward(m, f, buf, L - 1, 0);
            }
            if (!veto) { first[nsurv] = tk; fbits[nsurv] = b0; nsurv++; }
        }
        m->rng = rng_save ^ (uint64_t)(e + 1) * 0x9E3779B97F4A7C15ULL;
        if (nsurv > 0) {
            int bi = 0, bc = 0;
            for (int i = 0; i < nsurv; i++) {
                int cnt = 0;
                for (int j = 0; j < nsurv; j++) cnt += (first[j] == first[i]);
                if (cnt > bc || (cnt == bc && fbits[i] < fbits[bi])) { bc = cnt; bi = i; }
            }
            gs->m16[ty] += (first[bi] == ans);
        }
    }
    gs->ns = now_ns() - t0;
    free(buf); free(dist); free(f);
}

/* ---------- training & reporting helpers ---------- */

static void u_train_ctx(UModel *m, const uint16_t *toks, size_t n, const uint32_t *counts) {
    if (!m->cfg.use_ctx) return;
    uint64_t rng = m->cfg.seed ^ 0xC7C7C7C7ULL;
    tm_ctx_train_stream(m->ctx, toks, n, counts, 1, 0, 6, 6, m->cfg.consolidate, &rng);
}

static void u_setup_ctx(UModel *m, const uint32_t *counts) {
    if (!m->cfg.use_ctx) return;
    m->ctx = (TMContextEncoder *)alloc_aligned_zero(64, sizeof(TMContextEncoder));
    tm_ctx_init(m->ctx, m->cfg.ctx_B, m->cfg.ctx_C, 0, 1, 1, 2, m->cfg.ctx_cons_thresh, 0, 8, 0, 0, 0, m->cfg.seed);
    memcpy(m->ctx->anchor.codes, m->codes, (size_t)VOCAB_SIZE * CONCEPT_WORDS * sizeof(uint64_t));
    for (int v = 2; v < VOCAB_SIZE; v++) m->ctx->anchor.word_obs[v] = 100U;
    tm_ctx_sync_zstatic(m->ctx, counts);
}

static int u_load_u8(const char *path, uint8_t *dst, size_t n) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    size_t r = fread(dst, 1, n, fp);
    fclose(fp);
    return r == n ? 0 : -1;
}

static void u_print_stats(FILE *fp, const char *tag, const UStats *s) {
    char a[32], b[32], c[32], d[32];
    u_x10000(s->bits_q16, s->bytes, a, sizeof(a));
    u_x10000(s->bits_q16, s->ntok, b, sizeof(b));
    u_x10000(s->rec_bits_q16, s->rec_bytes, c, sizeof(c));
    u_x10000(s->con_bits_q16, s->con_bytes, d, sizeof(d));
    fprintf(fp, "%s BPB=%s bits/tok=%s | delayed-recall BPB=%s (%llu tok) content BPB=%s | %llu.%02llu us/tok | copyL %llu/%llu V %llu/%llu Q0 %llu/%llu Q1 %llu/%llu\n",
            tag, a, b, c, (unsigned long long)s->rec_ntok, d,
            (unsigned long long)(s->ns / 1000 / (s->ntok ? s->ntok : 1)),
            (unsigned long long)((s->ns / 10 / (s->ntok ? s->ntok : 1)) % 100),
            (unsigned long long)s->copy_hit[0], (unsigned long long)s->copy_ok[0],
            (unsigned long long)s->copy_hit[1], (unsigned long long)s->copy_ok[1],
            (unsigned long long)s->copy_hit[2], (unsigned long long)s->copy_ok[2],
            (unsigned long long)s->copy_hit[3], (unsigned long long)s->copy_ok[3]);
}

static void u_json_stats(FILE *fp, const char *key, const UStats *s, int last) {
    fprintf(fp, "  \"%s\": {\"bits_q16\": %llu, \"bytes\": %llu, \"ntok\": %llu, \"bpb_x10000\": %llu, \"bpt_x10000\": %llu, "
                "\"rec_bpb_x10000\": %llu, \"rec_ntok\": %llu, \"content_bpb_x10000\": %llu, \"ns_per_tok\": %llu, "
                "\"copy_hit\": [%llu, %llu, %llu, %llu], \"copy_ok\": [%llu, %llu, %llu, %llu]}%s\n",
            key, (unsigned long long)s->bits_q16, (unsigned long long)s->bytes, (unsigned long long)s->ntok,
            (unsigned long long)(s->bytes ? s->bits_q16 * 10000ULL / (65536ULL * s->bytes) : 0),
            (unsigned long long)(s->ntok ? s->bits_q16 * 10000ULL / (65536ULL * s->ntok) : 0),
            (unsigned long long)(s->rec_bytes ? s->rec_bits_q16 * 10000ULL / (65536ULL * s->rec_bytes) : 0),
            (unsigned long long)s->rec_ntok,
            (unsigned long long)(s->con_bytes ? s->con_bits_q16 * 10000ULL / (65536ULL * s->con_bytes) : 0),
            (unsigned long long)(s->ntok ? s->ns / s->ntok : 0),
            (unsigned long long)s->copy_hit[0], (unsigned long long)s->copy_hit[1],
            (unsigned long long)s->copy_hit[2], (unsigned long long)s->copy_hit[3],
            (unsigned long long)s->copy_ok[0], (unsigned long long)s->copy_ok[1],
            (unsigned long long)s->copy_ok[2], (unsigned long long)s->copy_ok[3],
            last ? "" : ",");
}

int main(int argc, char **argv) {
    const char *train_p = "data/lm_train.u16", *val_p = "data/lm_val.u16", *vbytes_p = "data/lm_val_bytes.u8",
               *vtag_p = "data/lm_val_tag.u8", *cb_p = "../concept-tm/data/cb_wide_w3_a0.bin",
               *counts_p = "../concept-tm/data/wide_counts.u32", *vocab_p = "../concept-tm/data/vocab.txt",
               *gen_p = NULL, *json_p = NULL, *arm = "unified", *eval_ws = "512";
    const char *dom_tr[3] = { NULL, NULL, NULL }, *dom_va[3] = { NULL, NULL, NULL };
    size_t max_val = 0;
    int gate0 = 0, continual = 0;
    UCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    /* Default size-matched (~13.9 MiB < 14.49 MiB FP32 Transformer) unified configuration */
    cfg.use_ctx = 1; cfg.use_kv = 1; cfg.ticks = 2; cfg.W = 512;
    cfg.B = 64; cfg.C = 64; cfg.wlog = 20; cfg.nclog = 22;
    cfg.epochs = 1; cfg.consolidate = 0; cfg.cons_thresh = 12; cfg.cons_min_upd = 200;
    cfg.ta_cap = 4; cfg.k_nf = 4; cfg.M = 16; cfg.rollout_len = 3; cfg.seed = 42;
    cfg.ctx_B = 16; cfg.ctx_C = 128; cfg.ctx_cons_thresh = 40;
    cfg.ngram = 4; cfg.wscale = 2; cfg.wstep = 2; cfg.bstep = 64; cfg.gstep = 32;
    cfg.nfstep = 16; cfg.nfw_init = 64; cfg.lr_decay = 1; cfg.wnorm = 1;
    cfg.cache = 1; cfg.short_win = 64; cfg.l_thresh = 20; cfg.v_thresh = 16; cfg.ctx_tree = 1;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
#define ARG_S(name, dst) else if (!strcmp(a, name) && v) { dst = v; i++; }
#define ARG_I(name, dst) else if (!strcmp(a, name) && v) { dst = atoi(v); i++; }
        if (0) {}
        ARG_S("--train", train_p) ARG_S("--val", val_p) ARG_S("--val-bytes", vbytes_p) ARG_S("--val-tag", vtag_p)
        ARG_S("--cb", cb_p) ARG_S("--counts", counts_p) ARG_S("--vocab", vocab_p) ARG_S("--gen", gen_p)
        ARG_S("--json", json_p) ARG_S("--arm", arm) ARG_S("--eval-W", eval_ws)
        ARG_S("--domA-train", dom_tr[0]) ARG_S("--domB-train", dom_tr[1]) ARG_S("--domC-train", dom_tr[2])
        ARG_S("--domA-val", dom_va[0]) ARG_S("--domB-val", dom_va[1]) ARG_S("--domC-val", dom_va[2])
        ARG_I("--use-ctx", cfg.use_ctx) ARG_I("--use-kv", cfg.use_kv) ARG_I("--ticks", cfg.ticks) ARG_I("--W", cfg.W)
        ARG_I("--buckets", cfg.B) ARG_I("--clauses", cfg.C) ARG_I("--wlog", cfg.wlog) ARG_I("--nclog", cfg.nclog)
        ARG_I("--epochs", cfg.epochs) ARG_I("--consolidate", cfg.consolidate) ARG_I("--cons-thresh", cfg.cons_thresh)
        ARG_I("--cons-min-upd", cfg.cons_min_upd) ARG_I("--ta-cap", cfg.ta_cap) ARG_I("--k-nf", cfg.k_nf)
        ARG_I("--M", cfg.M) ARG_I("--rollout-len", cfg.rollout_len)
        ARG_I("--ctx-buckets", cfg.ctx_B) ARG_I("--ctx-clauses", cfg.ctx_C) ARG_I("--ctx-cons-thresh", cfg.ctx_cons_thresh)
        ARG_I("--continual", continual) ARG_I("--ngram", cfg.ngram) ARG_I("--wscale", cfg.wscale)
        ARG_I("--wstep", cfg.wstep) ARG_I("--bstep", cfg.bstep) ARG_I("--gstep", cfg.gstep)
        ARG_I("--nfstep", cfg.nfstep) ARG_I("--nfw-init", cfg.nfw_init) ARG_I("--lr-decay", cfg.lr_decay)
        ARG_I("--wnorm", cfg.wnorm) ARG_I("--cache", cfg.cache) ARG_I("--short-win", cfg.short_win)
        ARG_I("--l-thresh", cfg.l_thresh) ARG_I("--v-thresh", cfg.v_thresh) ARG_I("--ctx-tree", cfg.ctx_tree)
        else if (!strcmp(a, "--max-train") && v) { cfg.max_train = (size_t)strtoull(v, NULL, 10); i++; }
        else if (!strcmp(a, "--max-val") && v) { max_val = (size_t)strtoull(v, NULL, 10); i++; }
        else if (!strcmp(a, "--seed") && v) { cfg.seed = strtoull(v, NULL, 10); i++; }
        else if (!strcmp(a, "--gate0")) gate0 = 1;
        else { fprintf(stderr, "Unknown arg %s\n", a); return 1; }
#undef ARG_S
#undef ARG_I
    }
    if (cfg.B < 2 || cfg.B > U_MAXB || cfg.C < 2 || cfg.C > U_MAXC || cfg.W > U_MAXW ||
        cfg.wlog < 16 || cfg.wlog > 28 || (cfg.nclog && (cfg.nclog < 16 || cfg.nclog > 28)) ||
        cfg.ticks < 1 || cfg.ticks > 2 || cfg.ngram < 0 || cfg.ngram > 4 ||
        cfg.l_thresh < 1 || cfg.l_thresh > 32 || cfg.short_win < 2 || cfg.short_win > cfg.W) {
        fprintf(stderr, "bad config\n"); return 1;
    }
    u_init_luts();
    {
        FILE *fp = fopen(vocab_p, "r");
        if (!fp) { fprintf(stderr, "no vocab\n"); return 1; }
        char line[256]; int k = 0;
        while (k < VOCAB_SIZE && fgets(line, sizeof(line), fp)) {
            size_t L = strcspn(line, "\r\n");
            U_WLEN[k++] = (uint8_t)(L + 1 > 255 ? 255 : L + 1);
        }
        fclose(fp);
        U_WLEN[1] = 8;
        U_WLEN[0] = 1;
    }
    uint64_t (*codes)[CONCEPT_WORDS] = (uint64_t (*)[CONCEPT_WORDS])alloc_aligned_zero(64, (size_t)VOCAB_SIZE * CONCEPT_WORDS * 8);
    if (load_codebook(cb_p, codes) != 0) { fprintf(stderr, "bad codebook %s\n", cb_p); return 1; }
    static uint32_t counts[VOCAB_SIZE];
    if (load_u32_file(counts_p, counts, VOCAB_SIZE) != 0) return 1;
    {
        uint64_t tot = 1;
        for (int v = 0; v < VOCAB_SIZE; v++) tot += counts[v];
        uint32_t ltot = u_lg2_q16(tot) >> 16;
        for (int v = 0; v < VOCAB_SIZE; v++) {
            uint32_t lv = u_lg2_q16((uint64_t)counts[v] + 1ULL) >> 16;
            int idf = (int)ltot - (int)lv;
            U_IDF[v] = (uint8_t)u_clamp(idf, 0, 20);
        }
    }
    u_build_tree((const uint64_t (*)[CONCEPT_WORDS])codes);

    UModel *m = (UModel *)alloc_aligned_zero(64, sizeof(UModel));
    u_model_init(m, &cfg, codes);
    u_setup_ctx(m, counts);
    fprintf(stderr, "[%s] use_ctx=%d use_kv=%d ticks=%d cache=%d ngram=%d W=%d B=%d C=%d wlog=%d nclog=%d cons=%d model=%zu bytes\n",
            arm, cfg.use_ctx, cfg.use_kv, cfg.ticks, cfg.cache, cfg.ngram, cfg.W, cfg.B, cfg.C,
            cfg.wlog, cfg.nclog, cfg.consolidate, u_model_bytes(m));

    FILE *js = json_p ? fopen(json_p, "w") : NULL;
    if (js) fprintf(js, "{\n  \"arm\": \"%s\",\n  \"use_ctx\": %d, \"use_kv\": %d, \"ticks\": %d, \"train_W\": %d, \"B\": %d, \"C\": %d, \"wlog\": %d, \"nclog\": %d,\n"
                        "  \"consolidate\": %d, \"model_bytes\": %zu, \"codebook\": \"%s\", \"seed\": %llu,\n",
                    arm, cfg.use_ctx, cfg.use_kv, cfg.ticks, cfg.W, cfg.B, cfg.C, cfg.wlog, cfg.nclog,
                    cfg.consolidate, u_model_bytes(m), cb_p, (unsigned long long)cfg.seed);

    if (continual) {
        uint16_t *tr[3], *va[3];
        size_t ntr[3], nva[3];
        for (int k = 0; k < 3; k++) {
            if (!dom_tr[k] || !dom_va[k]) { fprintf(stderr, "continual needs --dom{A,B,C}-{train,val}\n"); return 1; }
            tr[k] = load_u16_file(dom_tr[k], cfg.max_train, &ntr[k]);
            va[k] = load_u16_file(dom_va[k], max_val, &nva[k]);
            if (!tr[k] || !va[k]) return 1;
        }
        UStats mat[3][3];
        uint64_t train_ms = 0;
        for (int s = 0; s < 3; s++) {
            uint64_t t0 = now_ns();
            u_train_ctx(m, tr[s], ntr[s], counts);
            for (int ep = 0; ep < cfg.epochs; ep++) { UStats tmp; u_pass(m, tr[s], ntr[s], 1, NULL, NULL, &tmp); }
            train_ms += (now_ns() - t0) / 1000000ULL;
            for (int d = 0; d < 3; d++) {
                u_pass(m, va[d], nva[d], 0, NULL, NULL, &mat[s][d]);
                char tag[64];
                snprintf(tag, sizeof(tag), "[%s] after %c -> val %c", arm, 'A' + s, 'A' + d);
                u_print_stats(stderr, tag, &mat[s][d]);
            }
        }
        if (js) {
            fprintf(js, "  \"train_ms\": %llu,\n  \"continual\": [\n", (unsigned long long)train_ms);
            for (int s = 0; s < 3; s++) {
                fprintf(js, "   [");
                for (int d = 0; d < 3; d++)
                    fprintf(js, "{\"bits_q16\": %llu, \"bytes\": %llu, \"ntok\": %llu, \"bpb_x10000\": %llu, \"bpt_x10000\": %llu}%s",
                            (unsigned long long)mat[s][d].bits_q16, (unsigned long long)mat[s][d].bytes,
                            (unsigned long long)mat[s][d].ntok,
                            (unsigned long long)(mat[s][d].bytes ? mat[s][d].bits_q16 * 10000ULL / (65536ULL * mat[s][d].bytes) : 0),
                            (unsigned long long)(mat[s][d].ntok ? mat[s][d].bits_q16 * 10000ULL / (65536ULL * mat[s][d].ntok) : 0),
                            d < 2 ? ", " : "");
                fprintf(js, "]%s\n", s < 2 ? "," : "");
            }
            fprintf(js, "  ],\n  \"weight_hash\": \"0x%016llx\"\n}\n", (unsigned long long)u_weight_hash(m));
            fclose(js);
        }
        fprintf(stderr, "[%s] WEIGHT_HASH=0x%016llx train_ms=%llu\n", arm, (unsigned long long)u_weight_hash(m), (unsigned long long)train_ms);
        return 0;
    }

    size_t ntr = 0, nva = 0;
    uint16_t *tr = load_u16_file(train_p, cfg.max_train, &ntr);
    uint16_t *va = load_u16_file(val_p, max_val, &nva);
    if (!tr || !va) return 1;
    uint8_t *vb = (uint8_t *)malloc(nva + 1), *vt = (uint8_t *)malloc(nva + 1);
    if (u_load_u8(vbytes_p, vb, nva) != 0) { free(vb); vb = NULL; }
    if (u_load_u8(vtag_p, vt, nva) != 0) { free(vt); vt = NULL; }

    uint64_t train_ms = 0, ctx_ms = 0;
    if (!gate0) {
        uint64_t t0 = now_ns();
        u_train_ctx(m, tr, ntr, counts);
        ctx_ms = (now_ns() - t0) / 1000000ULL;
        for (int ep = 0; ep < cfg.epochs; ep++) {
            UStats st;
            u_pass(m, tr, ntr, 1, NULL, NULL, &st);
            char tag[64];
            snprintf(tag, sizeof(tag), "[%s] train ep%d", arm, ep + 1);
            u_print_stats(stderr, tag, &st);
        }
        train_ms = (now_ns() - t0) / 1000000ULL;
    }
    if (js) fprintf(js, "  \"train_tokens\": %zu, \"train_ms\": %llu, \"ctx_train_ms\": %llu,\n", ntr,
                    (unsigned long long)train_ms, (unsigned long long)ctx_ms);

    char wbuf[128];
    snprintf(wbuf, sizeof(wbuf), "%s", eval_ws);
    int first = 1;
    if (js) fprintf(js, "  \"val\": {\n");
    for (char *tk = strtok(wbuf, ","); tk; tk = strtok(NULL, ",")) {
        int We = atoi(tk);
        if (We < 16 || We > U_MAXW) continue;
        m->cfg.W = We; m->ring.cap = We;
        UStats st;
        u_pass(m, va, nva, 0, vb, vt, &st);
        char tag[64], key[32];
        snprintf(tag, sizeof(tag), "[%s] val W=%d", arm, We);
        u_print_stats(stderr, tag, &st);
        snprintf(key, sizeof(key), "W%d", We);
        if (js) { if (!first) fprintf(js, ",\n"); u_json_stats(js, key, &st, 1); }
        first = 0;
    }
    if (js) fprintf(js, "  },\n");
    m->cfg.W = cfg.W; m->ring.cap = cfg.W;

    if (gen_p && !gate0) {
        UGen g;
        if (u_load_gen(gen_p, &g) == 0) {
            m->cfg.W = 1024; m->ring.cap = 1024;
            UGenStats gs;
            u_gen_eval(m, &g, &gs);
            for (int t = 0; t < 3; t++) {
                fprintf(stderr, "[%s] gen type%d n=%d greedy=%d top5=%d M%d-veto=%d cat3=%d q0=%d q1=%d ans_bits=%llu.%02llu\n",
                        arm, t, gs.n[t], gs.greedy[t], gs.top5[t], cfg.M, gs.m16[t], gs.cat3[t],
                        gs.q0_hit[t], gs.q1_hit[t],
                        (unsigned long long)(gs.n[t] ? gs.ans_bits_q16[t] / 65536 / (uint64_t)gs.n[t] : 0),
                        (unsigned long long)(gs.n[t] ? (gs.ans_bits_q16[t] * 100 / 65536 / (uint64_t)gs.n[t]) % 100 : 0));
            }
            if (js) {
                fprintf(js, "  \"gen\": [");
                for (int t = 0; t < 3; t++)
                    fprintf(js, "{\"type\": %d, \"n\": %d, \"greedy\": %d, \"top5\": %d, \"m_veto\": %d, \"cat3\": %d, \"q0_hit\": %d, \"q1_hit\": %d, \"ans_bits_q16\": %llu}%s",
                            t, gs.n[t], gs.greedy[t], gs.top5[t], gs.m16[t], gs.cat3[t], gs.q0_hit[t], gs.q1_hit[t],
                            (unsigned long long)gs.ans_bits_q16[t], t < 2 ? ", " : "");
                fprintf(js, "],\n  \"gen_ms\": %llu,\n", (unsigned long long)(gs.ns / 1000000ULL));
            }
        }
    }
    uint64_t wh = u_weight_hash(m);
    fprintf(stderr, "[%s] WEIGHT_HASH=0x%016llx train_ms=%llu\n", arm, (unsigned long long)wh, (unsigned long long)train_ms);
    if (js) { fprintf(js, "  \"weight_hash\": \"0x%016llx\"\n}\n", (unsigned long long)wh); fclose(js); }
    return 0;
}
