/*
 * adaptor_core.c — Adaptor-TM Stage 1: Strictly 0-FP Pure-Integer C99 Tsetlin Control Plane
 *                  & Indefinitely Growable CPU Neural KV Bank (libadaptor_core.so / .dylib)
 *                  (Portable Apple Silicon arm64 macOS & x86_64 Linux; 0 FP, 0 Backprop!)
 *
 * Architecture:
 *   Sits beside a 100% frozen Transformer backbone (eval(), requires_grad_(False)).
 *   Operates over drift-free 1024-bit sparse binary addresses b_l (64 active bits = 128 B)
 *   produced by projecting a tapped middle-to-upper layer hidden state h_l through a fixed
 *   orthogonal sign matrix P.
 *
 *   Four Pure-Integer Tsetlin Controllers (int8_t TA states, zero floating-point ops):
 *     1. GateTM  (Restraint Gate): 64 TA clauses over [retrieval quality || folded b_l]
 *        -> integer Q4 attention logit bias beta_gate_q4 (-192 = -12.0 silent restraint
 *        when base Transformer already knows the answer; opens smoothly when helpful).
 *     2. RouteTM (Associative Router): 1024-bit learned integer salience weights + 48 TA
 *        cross-association clauses + per-slot consolidated utility -> re-ranks Top-64
 *        vpopcntq candidates into Top-k active slots + per-slot Q4 biases delta_slot_q4.
 *     3. WriteTM (Surprise-Gated Allocator): 16 TA clauses + novelty/dedup guard -> only
 *        allocates a new CPU KV slot when base NLL exceeds tau_write and existing memory
 *        failed to explain the token (prevents memory bloat).
 *     4. VetoTM  (Defeasible Retraction & Conflict Guard): 24 TA clauses + O(1) entity
 *        hash index + schema-free neural counterfactual conflict detector -> flips stale
 *        slot active bit to 0 so outdated memories never enter attention softmax.
 *
 *   Indefinitely Growable CPU Arena (Structure-of-Arrays for hot vpopcntq cache lines):
 *     - key_bin[i]      (128 B contiguous): 16 x uint64_t (64-of-1024) for hardware POPCNT
 *     - active_flags[i] (1 B contiguous):   instant skip of retracted/vetoed slots
 *     - meta[i]         (16 B packed):      entity_hash, rel_hash, flags, utility, maturity, session
 *     - kv_slab[i]      (kv_bytes cold):    INT8 pre-RoPE K + V payloads + raw uint16 scales
 *                                           (never touched during scan; gathered for Top-k only!)
 *
 * Compile shared library:
 *   macOS arm64: clang -O3 -std=c99 -Wall -Wextra -Werror -mcpu=native -shared -fPIC adaptor_core.c -o libadaptor_core.dylib
 *   Linux x86:   gcc   -O3 -std=c99 -Wall -Wextra -Werror -march=native -shared -fPIC adaptor_core.c -o libadaptor_core.so
 * Compile standalone K4 latency bench CLI:
 *   gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native -DADAPTOR_CLI adaptor_core.c -o adaptor_bench
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---------- Constants ---------- */

#define AD_WORDS_U64        16      /* 1024 bits = 128 B per binary address */
#define AD_K_ACTIVE         64      /* 64 active bits out of 1024 */
#define AD_MAX_TOPK         32      /* Max retrieved slots per query */
#define AD_CAND_POOL        64      /* Stage-A vpopcntq shortlist passed to RouteTM */

#define AD_FLAG_ACTIVE      0x0001U
#define AD_FLAG_CONSOL      0x0002U
#define AD_FLAG_VETOED      0x0004U

#define AD_GATE_CLAUSES     64
#define AD_ROUTE_CLAUSES    48
#define AD_WRITE_CLAUSES    16
#define AD_VETO_CLAUSES     32
#define AD_MAX_CLAUSES      64

/* 2-Level Strictly 0-FP Multi-Table MinHash + 32-Bit Inline SimHash LSH Index */
#define AD_LSH_TABLES       16
#define AD_LSH_BUCKETS      16384U  /* Power of 2: 2^14 buckets/table */
#define AD_LSH_CHUNK_CAP    8       /* 8 x (sid, sig32) = 64 B payload per chunk */
#define AD_LSH_DEFAULT_TH   16384U  /* Exact brute-force scan <= 16K; 2-level LSH > 16K */

#define AD_BETA_SILENT_Q4   (-192)  /* -12.0 in Q4 -> mathematically silent attention bias */
#define AD_SNAP_MAGIC       0x41445431U /* "ADT1" */

/* Feedback return bitflags */
#define AD_FB_SHOULD_WRITE  0x01
#define AD_FB_VETO_FIRED    0x02
#define AD_FB_HELPFUL       0x04
#define AD_FB_HARMFUL       0x08

/* ---------- Packed 16-Byte Slot Metadata ---------- */

typedef struct {
    uint32_t entity_hash;   /* 4 B: optional entity hash (0 = pure neural / untagged) */
    uint32_t rel_hash;      /* 4 B: optional relation hash (0 = generic) */
    uint16_t flags;         /* 2 B: ACTIVE | CONSOL | VETOED */
    int16_t  utility;       /* 2 B: clamped [-256..+2048] online net reward utility */
    uint16_t maturity;      /* 2 B: consolidation hit counter */
    uint16_t session_id;    /* 2 B: session / turn epoch */
} AdaptMeta;

typedef char _chk_adapt_meta_size[(sizeof(AdaptMeta) == 16) ? 1 : -1];

/* Packed 16-Byte Provenance & Hardware-Speed ACL Guard (lazily allocated on demand) */
typedef struct {
    uint64_t acl_mask;      /* 8 B: required role bits (0 = public; user must hold ALL bits) */
    uint32_t tenant_id;     /* 4 B: 0 = global/shared; >0 = strictly isolated to matching tenant */
    uint32_t doc_page;      /* 4 B: (doc_id << 12) | (page_num & 0xFFFU) — 1M docs x 4096 pages */
} AdaptProv;

typedef char _chk_adapt_prov_size[(sizeof(AdaptProv) == 16) ? 1 : -1];

static inline uint32_t ad_pack_doc_page(uint32_t doc_id, uint32_t page_num) {
    return ((doc_id & 0xFFFFFU) << 12) | (page_num & 0xFFFU);
}
static inline uint32_t ad_unpack_doc_id(uint32_t dp) { return (dp >> 12) & 0xFFFFFU; }
static inline uint32_t ad_unpack_page(uint32_t dp)   { return dp & 0xFFFU; }
static inline int ad_acl_allows(const AdaptProv *prov, uint32_t sid, uint32_t q_tenant, uint64_t q_role_mask) {
    uint32_t st = prov[sid].tenant_id;
    if (st != 0U && st != q_tenant) return 0;
    if ((prov[sid].acl_mask & ~q_role_mask) != 0ULL) return 0;
    return 1;
}

/* ---------- Public Stats Struct (Fixed-Width Integer Only) ---------- */

typedef struct {
    uint64_t n_slots;
    uint64_t n_active;
    uint64_t n_retracted;
    uint64_t capacity;
    uint64_t kv_bytes_per_slot;
    uint64_t key_index_bytes;
    uint64_t total_arena_bytes;
    uint64_t queries;
    uint64_t total_query_ns;
    uint64_t last_query_ns;
    uint64_t gate_open_count;
    uint64_t gate_close_count;
    uint64_t helpful_count;
    uint64_t harmful_count;
    uint64_t neutral_count;
    uint64_t writes_count;
    uint64_t dedup_hits;
    uint64_t vetoes_count;
    int32_t  last_gate_vote;
    int32_t  last_beta_q4;
    uint64_t lsh_index_bytes;
    uint64_t last_candidates_scanned;
    uint32_t lsh_active;
    uint32_t lsh_threshold;
} AdaptStats;

/* ---------- Per-Query Diagnostic Telemetry Struct (Strictly 0-FP Integer Only) ---------- */

typedef struct {
    int32_t  top1_pop;
    int32_t  top2_pop;
    int32_t  top8_pop;
    int32_t  margin;
    int32_t  peak;
    int32_t  n_cand;
    int32_t  n_ret;
    int32_t  gate_vote;
    int32_t  eff_gate_vote;
    int32_t  beta_q4;
    int32_t  gate_branch;       /* 0=static, 1=cold_start, 2=learned */
    int32_t  top1_utility;
    uint32_t top1_id;
    uint32_t top1_episode_id;
    uint32_t top1_tok_id;
    uint32_t isolated_episode_id;
    uint16_t top1_flags;
    uint16_t top1_session_id;
    uint8_t  top1_active;
    uint8_t  pad[3];
    uint64_t gate_pos_updates;
    uint64_t gate_neg_updates;
} AdaptQueryDiag;

/* ---------- Pure-Integer Timing, Hash, POPCNT & RNG (0 FP) ---------- */

static inline uint64_t ad_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t ad_rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static inline int ad_popcnt64(uint64_t x) {
    return __builtin_popcountll(x);
}

static inline int ad_popcnt_1024(const uint64_t *a, const uint64_t *b) {
    int s = 0;
    s += __builtin_popcountll(a[0]  & b[0]);
    s += __builtin_popcountll(a[1]  & b[1]);
    s += __builtin_popcountll(a[2]  & b[2]);
    s += __builtin_popcountll(a[3]  & b[3]);
    s += __builtin_popcountll(a[4]  & b[4]);
    s += __builtin_popcountll(a[5]  & b[5]);
    s += __builtin_popcountll(a[6]  & b[6]);
    s += __builtin_popcountll(a[7]  & b[7]);
    s += __builtin_popcountll(a[8]  & b[8]);
    s += __builtin_popcountll(a[9]  & b[9]);
    s += __builtin_popcountll(a[10] & b[10]);
    s += __builtin_popcountll(a[11] & b[11]);
    s += __builtin_popcountll(a[12] & b[12]);
    s += __builtin_popcountll(a[13] & b[13]);
    s += __builtin_popcountll(a[14] & b[14]);
    s += __builtin_popcountll(a[15] & b[15]);
    return s;
}

static inline uint32_t ad_fold32(const uint64_t b[AD_WORDS_U64]) {
    /*
     * Fold 1024-bit sparse bitboard (64 active bits -> 2.0 active bits per 32-bit chunk)
     * into 32 balanced binary features: bit j = 1 iff popcnt(32-bit slice j) >= 2.
     */
    uint32_t out = 0;
    for (int w = 0; w < AD_WORDS_U64; w++) {
        uint64_t v = b[w];
        uint32_t lo = (uint32_t)(v & 0xFFFFFFFFULL);
        uint32_t hi = (uint32_t)(v >> 32);
        if (__builtin_popcount(lo) >= 2) out |= (1U << (2 * w));
        if (__builtin_popcount(hi) >= 2) out |= (1U << (2 * w + 1));
    }
    return out;
}

static inline uint64_t ad_ent_key(uint32_t eh, uint32_t rh) {
    uint64_t k = ((uint64_t)eh << 32) | (uint64_t)rh;
    k += 0x9E3779B97F4A7C15ULL;
    k = (k ^ (k >> 30)) * 0xBF58476D1CE4E5B9ULL;
    k = (k ^ (k >> 27)) * 0x94D049BB133111EBULL;
    return k ^ (k >> 31);
}

static inline int32_t ad_clamp32(int32_t v, int32_t lo, int32_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

/* ---------- Pure-Integer 64-Feature Tsetlin Machine Primitive (0 FP) ---------- */

typedef struct {
    int32_t  n_clauses;
    int32_t  half_c;
    int32_t  n_feat;
    int32_t  max_inc;
    int32_t  thresh_T;
    int32_t  s_inv;       /* Specificity s >= 2: P(forget)=1/s, P(memorize)=(s-1)/s */
    uint64_t inc_pos[AD_MAX_CLAUSES];
    uint64_t inc_neg[AD_MAX_CLAUSES];
    int8_t   ta_pos[AD_MAX_CLAUSES][64];
    int8_t   ta_neg[AD_MAX_CLAUSES][64];
} TM64;

static void tm64_init(TM64 *tm, int n_clauses, int n_feat, int max_inc,
                      int thresh_T, int s_inv, uint64_t *rng) {
    memset(tm, 0, sizeof(*tm));
    if (n_clauses > AD_MAX_CLAUSES) n_clauses = AD_MAX_CLAUSES;
    if (n_feat > 64) n_feat = 64;
    tm->n_clauses = n_clauses;
    tm->half_c = n_clauses / 2;
    tm->n_feat = n_feat;
    tm->max_inc = max_inc;
    tm->thresh_T = thresh_T;
    tm->s_inv = (s_inv < 2) ? 2 : s_inv;

    /* Initialize all TA states slightly excluded (-1 or -2) so clauses start unspecialized */
    for (int c = 0; c < n_clauses; c++) {
        for (int f = 0; f < n_feat; f++) {
            uint64_t r = ad_rng_next(rng);
            tm->ta_pos[c][f] = (int8_t)(-((int)(r & 1U) + 1));
            tm->ta_neg[c][f] = (int8_t)(-((int)((r >> 1) & 1U) + 1));
        }
        tm->inc_pos[c] = 0ULL;
        tm->inc_neg[c] = 0ULL;
    }
}

static inline int tm64_eval(const TM64 *tm, uint64_t x, uint8_t *fired_out) {
    int sum = 0;
    uint64_t nx = ~x;
    uint64_t mask = (tm->n_feat == 64) ? ~0ULL : ((1ULL << tm->n_feat) - 1ULL);
    x &= mask;
    nx &= mask;
    for (int c = 0; c < tm->n_clauses; c++) {
        uint64_t ip = tm->inc_pos[c];
        uint64_t in = tm->inc_neg[c];
        int f = ((ip | in) != 0ULL && ((x & ip) == ip) && ((nx & in) == in)) ? 1 : 0;
        if (fired_out) fired_out[c] = (uint8_t)f;
        if (f) sum += (c < tm->half_c) ? 1 : -1;
    }
    return sum;
}

static inline void tm64_sync_bit(TM64 *tm, int c, int f) {
    uint64_t bit = 1ULL << f;
    if (tm->ta_pos[c][f] > 0) tm->inc_pos[c] |= bit;
    else                      tm->inc_pos[c] &= ~bit;
    if (tm->ta_neg[c][f] > 0) tm->inc_neg[c] |= bit;
    else                      tm->inc_neg[c] &= ~bit;
}

static void tm64_update(TM64 *tm, uint64_t x, int target_y, uint64_t *rng) {
    /*
     * Standard pure-integer Tsetlin Machine Type I + Type II feedback with Occam literal cap.
     * target_y == +1 rewards positive-polarity clauses (0..half_c-1) and penalizes negative ones.
     * target_y == -1 rewards negative-polarity clauses (half_c..n_clauses-1) and penalizes positive ones.
     */
    uint8_t fired[AD_MAX_CLAUSES];
    int v = tm64_eval(tm, x, fired);
    int T = tm->thresh_T;
    int vc = ad_clamp32(v, -T, T);
    /* Pure-integer feedback probability numerator in [0..2*T] */
    int num = (target_y > 0) ? (T - vc) : (T + vc);
    if (num <= 0) return;
    uint32_t denom = (uint32_t)(2 * T);
    uint32_t prob_q16 = (uint32_t)(((uint64_t)num << 16) / denom);
    uint32_t p_forget_q16 = 65536U / (uint32_t)tm->s_inv;
    uint32_t p_mem_q16 = 65536U - p_forget_q16;

    for (int c = 0; c < tm->n_clauses; c++) {
        uint64_t r = ad_rng_next(rng);
        if ((uint32_t)(r & 0xFFFFU) >= prob_q16) continue;

        int is_pos_clause = (c < tm->half_c) ? 1 : 0;
        int match_pol = ((target_y > 0 && is_pos_clause) || (target_y < 0 && !is_pos_clause)) ? 1 : 0;

        if (match_pol) {
            /* Type I Feedback */
            if (fired[c]) {
                int cur_inc = ad_popcnt64(tm->inc_pos[c]) + ad_popcnt64(tm->inc_neg[c]);
                for (int f = 0; f < tm->n_feat; f++) {
                    int bit = (int)((x >> f) & 1ULL);
                    uint64_t rf = ad_rng_next(rng);
                    if (bit) {
                        /* Pos literal true -> memorize (respecting Occam cap) */
                        if ((uint32_t)(rf & 0xFFFFU) < p_mem_q16) {
                            if (tm->ta_pos[c][f] > 0 || cur_inc < tm->max_inc) {
                                int was_in = (tm->ta_pos[c][f] > 0);
                                if (tm->ta_pos[c][f] < 120) tm->ta_pos[c][f]++;
                                if (!was_in && tm->ta_pos[c][f] > 0) cur_inc++;
                            }
                        }
                        /* Neg literal false -> forget */
                        if ((uint32_t)((rf >> 16) & 0xFFFFU) < p_forget_q16) {
                            if (tm->ta_neg[c][f] > -120) tm->ta_neg[c][f]--;
                        }
                    } else {
                        /* Neg literal true -> memorize (respecting Occam cap) */
                        if ((uint32_t)(rf & 0xFFFFU) < p_mem_q16) {
                            if (tm->ta_neg[c][f] > 0 || cur_inc < tm->max_inc) {
                                int was_in = (tm->ta_neg[c][f] > 0);
                                if (tm->ta_neg[c][f] < 120) tm->ta_neg[c][f]++;
                                if (!was_in && tm->ta_neg[c][f] > 0) cur_inc++;
                            }
                        }
                        /* Pos literal false -> forget */
                        if ((uint32_t)((rf >> 16) & 0xFFFFU) < p_forget_q16) {
                            if (tm->ta_pos[c][f] > -120) tm->ta_pos[c][f]--;
                        }
                    }
                    tm64_sync_bit(tm, c, f);
                }
            } else {
                /* Clause did not fire (or empty): gently relax toward firing / seed a literal */
                int cur_inc = ad_popcnt64(tm->inc_pos[c]) + ad_popcnt64(tm->inc_neg[c]);
                if (cur_inc == 0) {
                    /* Seed one true literal from x so empty clause wakes up cleanly */
                    int f = (int)((ad_rng_next(rng)) % (uint64_t)tm->n_feat);
                    int bit = (int)((x >> f) & 1ULL);
                    if (bit) tm->ta_pos[c][f] = 2;
                    else     tm->ta_neg[c][f] = 2;
                    tm64_sync_bit(tm, c, f);
                } else {
                    for (int f = 0; f < tm->n_feat; f++) {
                        uint64_t rf = ad_rng_next(rng);
                        if ((uint32_t)(rf & 0xFFFFU) < p_forget_q16) {
                            if (tm->ta_pos[c][f] > -120) tm->ta_pos[c][f]--;
                        }
                        if ((uint32_t)((rf >> 16) & 0xFFFFU) < p_forget_q16) {
                            if (tm->ta_neg[c][f] > -120) tm->ta_neg[c][f]--;
                        }
                        tm64_sync_bit(tm, c, f);
                    }
                }
            }
        } else {
            /* Type II Feedback: suppress false firing by including a false literal */
            if (fired[c]) {
                int cur_inc = ad_popcnt64(tm->inc_pos[c]) + ad_popcnt64(tm->inc_neg[c]);
                for (int f = 0; f < tm->n_feat; f++) {
                    int bit = (int)((x >> f) & 1ULL);
                    if (bit) {
                        /* Neg literal is FALSE for x -> push toward include to silence clause */
                        if (tm->ta_neg[c][f] <= 0 && cur_inc < tm->max_inc + 2) {
                            tm->ta_neg[c][f]++;
                            if (tm->ta_neg[c][f] > 0) cur_inc++;
                            tm64_sync_bit(tm, c, f);
                        }
                    } else {
                        /* Pos literal is FALSE for x -> push toward include to silence clause */
                        if (tm->ta_pos[c][f] <= 0 && cur_inc < tm->max_inc + 2) {
                            tm->ta_pos[c][f]++;
                            if (tm->ta_pos[c][f] > 0) cur_inc++;
                            tm64_sync_bit(tm, c, f);
                        }
                    }
                }
            }
        }
    }
}

/* ---------- Entity Hash Table for O(1) Functional Retraction ---------- */

typedef struct {
    uint64_t key;       /* 0 = empty slot */
    uint32_t slot_id;   /* Most recent active slot ID for (entity_hash, rel_hash) */
    uint32_t used;      /* 0 = empty, 1 = occupied */
} EntHTEntry;

/* ---------- 2-Level Strictly 0-FP Multi-Table MinHash + Inline SimHash LSH ---------- */

typedef struct {
    uint32_t sids[AD_LSH_CHUNK_CAP];
    uint32_t sigs[AD_LSH_CHUNK_CAP];
    int32_t  next;
    uint32_t cnt;
} LshChunk;

/* ---------- Main Adaptor-TM Context ---------- */

typedef struct {
    /* Growable CPU Arena (SoA) */
    uint64_t   *key_bin;        /* [cap * 16] contiguous 128 B hot vpopcntq index */
    uint8_t    *active_flags;   /* [cap] 1 B fast active flag for inner loop */
    AdaptMeta  *meta;           /* [cap] 16 B metadata */
    uint8_t    *kv_slab;        /* [cap * kv_bytes] cold INT8 KV payloads + scales */
    uint32_t   *episode_ids;    /* [cap] 4 B episode/turn boundary tag (0 = untagged background) */
    uint32_t   *slot_tok_ids;   /* [cap] 4 B optional written token ID for O(1) diagnostics */
    AdaptProv  *prov;           /* [cap] Optional 16 B ACL/tenant/doc/page provenance (lazy) */

    uint32_t    n_slots;
    uint32_t    n_active;
    uint32_t    n_retracted;
    uint32_t    cap;
    uint32_t    kv_bytes;

    /* 2-Level 0-FP MinHash + Inline 32-Bit SimHash LSH Index (lazy built > lsh_threshold) */
    int32_t    *lsh_head;       /* [AD_LSH_TABLES * AD_LSH_BUCKETS] head chunk index (-1 empty) */
    LshChunk   *lsh_chunks;     /* Growable pool of 8-entry posting chunks */
    uint32_t    lsh_n_chunks;
    uint32_t    lsh_cap_chunks;
    uint16_t   *lsh_seen;       /* [cap] O(1) generation-stamped deduplicator */
    uint16_t    lsh_gen;
    uint32_t    lsh_threshold;  /* 0 = disabled (brute-force); default 16384 */
    int32_t     lsh_built;
    uint16_t    lsh_perm[AD_LSH_TABLES][1024]; /* Deterministic bit permutations (L1 resident) */
    int8_t      lsh_sgn[1024][32];             /* Deterministic +1/-1 SimHash weights (L1 resident) */
    uint64_t    last_candidates_scanned;

    /* Entity hash table */
    EntHTEntry *ent_ht;
    uint32_t    ent_ht_cap;     /* Power of 2 */
    uint32_t    ent_ht_used;

    /* Four Pure-Integer Tsetlin Controllers */
    TM64        gate_tm;        /* Restraint Gate -> beta_gate_q4 */
    TM64        route_tm;       /* Cross-association router clauses */
    TM64        write_tm;       /* Surprise-gated allocator */
    TM64        veto_tm;        /* Defeasible retraction & conflict guard */
    int8_t      bit_w[1024];    /* RouteTM per-bit salience adjustments [-12..+32] */

    /* Cached last-query telemetry for local 1-bit feedback & diagnostics */
    uint64_t    last_gate_feat;
    int32_t     last_gate_vote;
    int32_t     last_eff_gate_vote;
    int32_t     last_gate_branch;
    int32_t     last_beta_q4;
    int32_t     last_top1_pop;
    int32_t     last_top2_pop;
    int32_t     last_top8_pop;
    int32_t     last_n_cand;
    int32_t     last_n_ret;
    uint32_t    last_top1_id;
    uint32_t    last_isolated_ep;
    int32_t     last_top1_wscore;
    int32_t     last_route_boost;

    /* Configuration knobs (all pure integer) */
    int32_t     learn_gate;         /* 1 = GateTM online learning ON, 0 = static beta */
    int32_t     learn_route;        /* 1 = RouteTM online learning ON, 0 = raw vpopcntq */
    int32_t     veto_enabled;       /* 1 = VetoTM retraction ON, 0 = static no-retract */
    int32_t     static_beta_q4;     /* Fixed beta_gate_q4 when learn_gate == 0 (default +16 = +1.0) */
    int32_t     min_pop;            /* Minimum 1024-bit overlap (default 10; E[rand]=4.0) */
    int32_t     dup_pop;            /* Dedup threshold for WriteTM (default 52) */
    int32_t     conflict_pop;       /* Neural conflict overlap threshold (default 48) */
    int32_t     tau_write_q8;       /* Base NLL surprise threshold in Q8 nats (default 512 = 2.0 nats) */
    int32_t     tau_solved_q8;      /* Adapt NLL still-unsatisfied threshold (default 384 = 1.5 nats) */
    int32_t     delta_help_q8;      /* Helpful drop threshold (default 64 = 0.25 nats) */
    int32_t     eps_harm_q8;        /* Harmful spike threshold (default 20 = ~0.08 nats) */
    int32_t     conflict_harm_q8;   /* Neural contradiction harm threshold (default 256 = 1.0 nat) */
    int32_t     gate_open_bias;     /* Cold-start gentle prior before GateTM sees enough positives */
    int32_t     gate_open_pop;      /* Auto-calibrated clean-prose POPCNT floor (default 25) */
    int32_t     gate_peak_floor;    /* Auto-calibrated top1-top8 SNR peak floor (default 12) */
    uint32_t    last_target_tok_id; /* Optional incoming ground-truth token ID for VetoTM/dedup */
    uint16_t    session_id;
    uint32_t    episode_id;         /* Current write episode boundary ID (0 = untagged stream) */
    int32_t     episode_isolate;    /* 1 = restrict Top-k retrieval to winning tagged episode_id */

    /* Hardware-Speed 0-FP ACL / Multi-Tenant & Provenance State */
    uint32_t    write_tenant_id;    /* Tenant stamped on subsequent writes (0 = global) */
    uint64_t    write_acl_mask;     /* Required permission bitmask on writes (0 = public) */
    uint32_t    write_doc_id;       /* Document ID stamped on subsequent writes (20-bit) */
    uint32_t    write_page_num;     /* Page number stamped on subsequent writes (12-bit) */
    uint32_t    query_tenant_id;    /* Active query caller tenant ID */
    uint64_t    query_role_mask;    /* Active query caller held permission bitmask */
    int32_t     enforce_acl;        /* 1 = hard C99 ACL filtering inside Stage-A scan */
    uint64_t    acl_blocked_count;  /* Count of unauthorized candidate slots filtered in C99 */

    /* Cached distinct Top-8 episodes from last query (zero extra scan cost!) */
    int32_t     last_n_eps;
    uint32_t    last_ep_ids[8];
    int32_t     last_ep_pops[8];
    int32_t     last_ep_scores[8];
    uint32_t    last_ep_sids[8];

    /* Stats & RNG */
    uint64_t    rng;
    uint64_t    queries;
    uint64_t    total_query_ns;
    uint64_t    last_query_ns;
    uint64_t    gate_open_count;
    uint64_t    gate_close_count;
    uint64_t    helpful_count;
    uint64_t    harmful_count;
    uint64_t    neutral_count;
    uint64_t    writes_count;
    uint64_t    dedup_hits;
    uint64_t    vetoes_count;
    uint64_t    gate_pos_updates;
    uint64_t    gate_neg_updates;
} AdaptCtx;

/* ---------- Memory Allocation & Arena Growth ---------- */

static void *ad_xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz);
    if (!p) {
        fprintf(stderr, "[adaptor_core] OOM calloc(%zu, %zu)\n", n, sz);
        return NULL;
    }
    return p;
}

static int ad_ensure_prov(AdaptCtx *ctx) {
    if (ctx->prov) return 0;
    ctx->prov = (AdaptProv *)ad_xcalloc(ctx->cap ? ctx->cap : 1024U, sizeof(AdaptProv));
    return ctx->prov ? 0 : -1;
}

static int ad_ent_ht_grow(AdaptCtx *ctx, uint32_t new_cap) {
    EntHTEntry *nht = (EntHTEntry *)ad_xcalloc(new_cap, sizeof(EntHTEntry));
    if (!nht) return -1;
    uint32_t mask = new_cap - 1U;
    if (ctx->ent_ht) {
        for (uint32_t i = 0; i < ctx->ent_ht_cap; i++) {
            if (!ctx->ent_ht[i].used) continue;
            uint32_t h = (uint32_t)(ctx->ent_ht[i].key & mask);
            while (nht[h].used) h = (h + 1U) & mask;
            nht[h] = ctx->ent_ht[i];
        }
        free(ctx->ent_ht);
    }
    ctx->ent_ht = nht;
    ctx->ent_ht_cap = new_cap;
    return 0;
}

static int ad_ent_ht_find(const AdaptCtx *ctx, uint32_t eh, uint32_t rh, uint32_t *out_slot) {
    if (eh == 0 && rh == 0) return 0;
    uint64_t key = ad_ent_key(eh, rh);
    if (key == 0) key = 1ULL;
    uint32_t mask = ctx->ent_ht_cap - 1U;
    uint32_t h = (uint32_t)(key & mask);
    for (uint32_t probe = 0; probe < ctx->ent_ht_cap; probe++) {
        if (!ctx->ent_ht[h].used) return 0;
        if (ctx->ent_ht[h].key == key) {
            if (out_slot) *out_slot = ctx->ent_ht[h].slot_id;
            return 1;
        }
        h = (h + 1U) & mask;
    }
    return 0;
}

static int ad_ent_ht_put(AdaptCtx *ctx, uint32_t eh, uint32_t rh, uint32_t slot_id) {
    if (eh == 0 && rh == 0) return 0;
    if ((ctx->ent_ht_used + 1U) * 2U >= ctx->ent_ht_cap) {
        if (ad_ent_ht_grow(ctx, ctx->ent_ht_cap * 2U) != 0) return -1;
    }
    uint64_t key = ad_ent_key(eh, rh);
    if (key == 0) key = 1ULL;
    uint32_t mask = ctx->ent_ht_cap - 1U;
    uint32_t h = (uint32_t)(key & mask);
    while (ctx->ent_ht[h].used) {
        if (ctx->ent_ht[h].key == key) {
            ctx->ent_ht[h].slot_id = slot_id;
            return 0;
        }
        h = (h + 1U) & mask;
    }
    ctx->ent_ht[h].key = key;
    ctx->ent_ht[h].slot_id = slot_id;
    ctx->ent_ht[h].used = 1;
    ctx->ent_ht_used++;
    return 0;
}

static int ad_arena_grow(AdaptCtx *ctx, uint32_t new_cap) {
    uint64_t *nkb = (uint64_t *)realloc(ctx->key_bin, (size_t)new_cap * AD_WORDS_U64 * sizeof(uint64_t));
    if (!nkb) return -1;
    ctx->key_bin = nkb;

    uint8_t *naf = (uint8_t *)realloc(ctx->active_flags, (size_t)new_cap * sizeof(uint8_t));
    if (!naf) return -1;
    ctx->active_flags = naf;

    AdaptMeta *nmt = (AdaptMeta *)realloc(ctx->meta, (size_t)new_cap * sizeof(AdaptMeta));
    if (!nmt) return -1;
    ctx->meta = nmt;

    uint32_t *nep = (uint32_t *)realloc(ctx->episode_ids, (size_t)new_cap * sizeof(uint32_t));
    if (!nep) return -1;
    ctx->episode_ids = nep;

    uint32_t *ntok = (uint32_t *)realloc(ctx->slot_tok_ids, (size_t)new_cap * sizeof(uint32_t));
    if (!ntok) return -1;
    ctx->slot_tok_ids = ntok;

    if (ctx->prov) {
        AdaptProv *npv = (AdaptProv *)realloc(ctx->prov, (size_t)new_cap * sizeof(AdaptProv));
        if (!npv) return -1;
        if (new_cap > ctx->cap) {
            memset(npv + ctx->cap, 0, (size_t)(new_cap - ctx->cap) * sizeof(AdaptProv));
        }
        ctx->prov = npv;
    }

    if (ctx->kv_bytes > 0) {
        uint8_t *nkv = (uint8_t *)realloc(ctx->kv_slab, (size_t)new_cap * (size_t)ctx->kv_bytes);
        if (!nkv) return -1;
        ctx->kv_slab = nkv;
    }

    if (ctx->lsh_seen) {
        uint16_t *nls = (uint16_t *)realloc(ctx->lsh_seen, (size_t)new_cap * sizeof(uint16_t));
        if (!nls) return -1;
        if (new_cap > ctx->cap) {
            memset(nls + ctx->cap, 0, (size_t)(new_cap - ctx->cap) * sizeof(uint16_t));
        }
        ctx->lsh_seen = nls;
    }

    if (new_cap > ctx->cap) {
        uint32_t add = new_cap - ctx->cap;
        memset(ctx->key_bin + (size_t)ctx->cap * AD_WORDS_U64, 0,
               (size_t)add * AD_WORDS_U64 * sizeof(uint64_t));
        memset(ctx->active_flags + ctx->cap, 0, add);
        memset(ctx->meta + ctx->cap, 0, (size_t)add * sizeof(AdaptMeta));
        memset(ctx->episode_ids + ctx->cap, 0, (size_t)add * sizeof(uint32_t));
        memset(ctx->slot_tok_ids + ctx->cap, 0, (size_t)add * sizeof(uint32_t));
    }
    ctx->cap = new_cap;
    return 0;
}

/* ---------- 2-Level 0-FP LSH Index Implementation ---------- */

static void ad_lsh_init_tables(AdaptCtx *ctx) {
    uint64_t lrng = 0xD1B54A32D192ED03ULL;
    for (int t = 0; t < AD_LSH_TABLES; t++) {
        for (int i = 0; i < 1024; i++) ctx->lsh_perm[t][i] = (uint16_t)i;
        for (int i = 1023; i > 0; i--) {
            int j = (int)(ad_rng_next(&lrng) % (uint64_t)(i + 1));
            uint16_t tmp = ctx->lsh_perm[t][i];
            ctx->lsh_perm[t][i] = ctx->lsh_perm[t][j];
            ctx->lsh_perm[t][j] = tmp;
        }
    }
    for (int i = 0; i < 1024; i++) {
        uint64_t r = ad_rng_next(&lrng);
        for (int b = 0; b < 32; b++) {
            ctx->lsh_sgn[i][b] = ((r >> b) & 1ULL) ? 1 : -1;
        }
    }
}

static inline int ad_extract_bits(const uint64_t b[AD_WORDS_U64], uint16_t out[AD_K_ACTIVE]) {
    int n = 0;
    for (int w = 0; w < AD_WORDS_U64; w++) {
        uint64_t m = b[w];
        uint16_t base = (uint16_t)(w << 6);
        while (m && n < AD_K_ACTIVE) {
            int tz = __builtin_ctzll(m);
            out[n++] = (uint16_t)(base + tz);
            m &= (m - 1ULL);
        }
    }
    return n;
}

static inline uint32_t ad_lsh_sig32(const AdaptCtx *ctx, const uint16_t *bits, int nb) {
    int16_t acc[32];
    memset(acc, 0, sizeof(acc));
    for (int i = 0; i < nb; i++) {
        const int8_t *s = ctx->lsh_sgn[bits[i]];
        for (int j = 0; j < 32; j++) {
            acc[j] = (int16_t)(acc[j] + (int16_t)s[j]);
        }
    }
    uint32_t sig = 0U;
    for (int j = 0; j < 32; j++) {
        if (acc[j] >= 0) sig |= (1U << j);
    }
    return sig;
}

static inline uint32_t ad_lsh_bucket(const AdaptCtx *ctx, int t, const uint16_t *bits, int nb) {
    uint16_t m1 = 65535U, m2 = 65535U;
    const uint16_t *perm = ctx->lsh_perm[t];
    for (int i = 0; i < nb; i++) {
        uint16_t v = perm[bits[i]];
        if (v < m1) {
            m2 = m1;
            m1 = v;
        } else if (v < m2) {
            m2 = v;
        }
    }
    uint32_t h = ((uint32_t)m1 * 2654435761U) ^ ((uint32_t)m2 * 2246822519U);
    h ^= h >> 15;
    return h & (AD_LSH_BUCKETS - 1U);
}

static int ad_lsh_insert_slot(AdaptCtx *ctx, uint32_t sid, const uint64_t b_l[AD_WORDS_U64]) {
    uint16_t bits[AD_K_ACTIVE];
    int nb = ad_extract_bits(b_l, bits);
    if (nb == 0) return 0;
    uint32_t sig = ad_lsh_sig32(ctx, bits, nb);

    for (int t = 0; t < AD_LSH_TABLES; t++) {
        uint32_t bkt = ad_lsh_bucket(ctx, t, bits, nb);
        size_t hidx = (size_t)t * AD_LSH_BUCKETS + bkt;
        int32_t ci = ctx->lsh_head[hidx];
        if (ci < 0 || ctx->lsh_chunks[ci].cnt >= AD_LSH_CHUNK_CAP) {
            if (ctx->lsh_n_chunks >= ctx->lsh_cap_chunks) {
                uint32_t ncap = ctx->lsh_cap_chunks ? (ctx->lsh_cap_chunks * 2U) : 65536U;
                LshChunk *nc = (LshChunk *)realloc(ctx->lsh_chunks, (size_t)ncap * sizeof(LshChunk));
                if (!nc) return -1;
                ctx->lsh_chunks = nc;
                ctx->lsh_cap_chunks = ncap;
            }
            int32_t nci = (int32_t)(ctx->lsh_n_chunks++);
            ctx->lsh_chunks[nci].next = ci;
            ctx->lsh_chunks[nci].cnt = 0;
            ctx->lsh_head[hidx] = nci;
            ci = nci;
        }
        uint32_t pos = ctx->lsh_chunks[ci].cnt++;
        ctx->lsh_chunks[ci].sids[pos] = sid;
        ctx->lsh_chunks[ci].sigs[pos] = sig;
    }
    return 0;
}

static int ad_lsh_rebuild(AdaptCtx *ctx) {
    size_t head_cnt = (size_t)AD_LSH_TABLES * AD_LSH_BUCKETS;
    if (!ctx->lsh_head) {
        ctx->lsh_head = (int32_t *)malloc(head_cnt * sizeof(int32_t));
        if (!ctx->lsh_head) return -1;
    }
    for (size_t i = 0; i < head_cnt; i++) ctx->lsh_head[i] = -1;

    uint32_t need_chunks = (uint32_t)(((uint64_t)ctx->n_slots * AD_LSH_TABLES) / AD_LSH_CHUNK_CAP + head_cnt / 4ULL + 16384ULL);
    if (ctx->lsh_cap_chunks < need_chunks) {
        uint32_t ncap = ctx->lsh_cap_chunks ? ctx->lsh_cap_chunks : 65536U;
        while (ncap < need_chunks) ncap *= 2U;
        LshChunk *nc = (LshChunk *)realloc(ctx->lsh_chunks, (size_t)ncap * sizeof(LshChunk));
        if (!nc) return -1;
        ctx->lsh_chunks = nc;
        ctx->lsh_cap_chunks = ncap;
    }
    ctx->lsh_n_chunks = 0;

    if (!ctx->lsh_seen) {
        ctx->lsh_seen = (uint16_t *)ad_xcalloc(ctx->cap, sizeof(uint16_t));
        if (!ctx->lsh_seen) return -1;
    } else {
        memset(ctx->lsh_seen, 0, (size_t)ctx->cap * sizeof(uint16_t));
    }
    ctx->lsh_gen = 0;

    for (uint32_t i = 0; i < ctx->n_slots; i++) {
        if (!ctx->active_flags[i]) continue;
        if (ad_lsh_insert_slot(ctx, i, ctx->key_bin + ((size_t)i << 4)) != 0) return -1;
    }
    ctx->lsh_built = 1;
    return 0;
}

/* ---------- Balanced Pure-Tsetlin Bootstrap for VetoTM & WriteTM ---------- */

static void ad_bootstrap_veto_tm(AdaptCtx *ctx) {
    /*
     * 16 binary features for VetoTM:
     *   bit 0: same_entity_rel (exact functional match on (entity_hash, rel_hash))
     *   bit 1: explicit_retract flag
     *   bit 2: high_key_ov (exact trigger match: top1_pop >= conflict_pop OR peaked top1_pop >= conflict_pop - 6 with margin >= 4)
     *   bit 3: very_high_key_ov (>= conflict_pop + 6)
     *   bit 4: neural_contradiction (retrieved slot either hurt OR failed badly: nll_adapt >= 3.0 nats)
     *   bit 5: severe_contradiction (harm >= 2*conflict_harm OR nll_adapt >= 4.5 nats)
     *   bit 6: base_surprised (nll_base_q8 >= tau_write_q8)
     *   bit 7: slot_utility_neg (meta[old].utility < 0)
     *   bit 8: different_session (incoming session != slot session)
     *   bit 9: top1_was_used (slot was actively retrieved)
     *   bits 10..15: auxiliary context bits
     *
     * All non-causal bits are randomized uniformly so TA clauses learn ONLY the
     * exact causal conflict triggers (balanced 1:1 positive vs negative -> 0 false vetoes!).
     */
    for (int ep = 0; ep < 520; ep++) {
        uint64_t r1 = ad_rng_next(&ctx->rng);
        uint64_t aux1 = (r1 & 0xFFECULL);
        /* Positive 1: exact functional entity+rel update */
        tm64_update(&ctx->veto_tm, (1ULL << 0) | aux1 | ((r1 & 1ULL) << 4), +1, &ctx->rng);
        /* Negative 1: clean zero-trigger state */
        uint64_t r2 = ad_rng_next(&ctx->rng);
        uint64_t aux2 = (r2 & 0xFC00ULL) | ((r2 & 1ULL) << 7) | (((r2 >> 1) & 1ULL) << 8);
        tm64_update(&ctx->veto_tm, aux2, -1, &ctx->rng);

        /* Positive 2: explicit retraction command */
        uint64_t r3 = ad_rng_next(&ctx->rng);
        uint64_t aux3 = (r3 & 0xFFFCULL);
        tm64_update(&ctx->veto_tm, (1ULL << 1) | aux3, +1, &ctx->rng);
        /* Negative 2: high overlap WITHOUT contradiction (exact reinforcement: nll_adapt < 3.0!) */
        uint64_t r4 = ad_rng_next(&ctx->rng);
        uint64_t aux4 = (r4 & 0xFC00ULL) | ((r4 & 1ULL) << 3) | (((r4 >> 1) & 1ULL) << 7) |
                        (((r4 >> 2) & 1ULL) << 8);
        tm64_update(&ctx->veto_tm, (1ULL << 2) | (1ULL << 6) | (1ULL << 9) | aux4, -1, &ctx->rng);

        /* Positive 3: schema-free neural counterfactual conflict (always fires even when bit 3=0 and bit 5=0!) */
        uint64_t r5 = ad_rng_next(&ctx->rng);
        uint64_t aux5 = (r5 & 0xFC00ULL) | ((r5 & 1ULL) << 3) | (((r5 >> 1) & 1ULL) << 5) |
                        (((r5 >> 2) & 1ULL) << 7) | (((r5 >> 3) & 1ULL) << 8);
        tm64_update(&ctx->veto_tm, (1ULL << 2) | (1ULL << 4) | (1ULL << 6) | (1ULL << 9) | aux5, +1, &ctx->rng);
        /* Negative 3: failure on LOW overlap distractor (GateTM should close, NOT veto!) */
        uint64_t r6 = ad_rng_next(&ctx->rng);
        uint64_t aux6 = (r6 & 0xFC00ULL) | ((r6 & 1ULL) << 5) | (((r6 >> 1) & 1ULL) << 7) |
                        (((r6 >> 2) & 1ULL) << 8);
        tm64_update(&ctx->veto_tm, (1ULL << 4) | (1ULL << 6) | (1ULL << 9) | aux6, -1, &ctx->rng);
    }
}

static void ad_bootstrap_write_tm(AdaptCtx *ctx) {
    /*
     * 16 binary features for WriteTM:
     *   bit 0: base_surprised (nll_base_q8 >= tau_write_q8)
     *   bit 1: base_very_surprised (nll_base_q8 >= tau_write_q8 + 256)
     *   bit 2: adapt_unsatisfied (nll_adapt_q8 >= tau_solved_q8)
     *   bit 3: novel_slot (top1_pop < dup_pop)
     *   bit 4: conflict_just_vetoed (must write the new truth!)
     *   bit 5: has_entity_tag
     *   bit 6: adapt_helped_already (nll_adapt_q8 < tau_solved_q8)
     *   bit 7: exact_dup (top1_pop >= dup_pop && !conflict)
     */
    for (int ep = 0; ep < 260; ep++) {
        uint64_t r1 = ad_rng_next(&ctx->rng);
        uint64_t aux1 = (r1 & 0xFF00ULL) | ((r1 & 1ULL) << 1) | (((r1 >> 1) & 1ULL) << 5);
        /* Positive 1: surprised + adapt unsatisfied + novel */
        tm64_update(&ctx->write_tm, (1ULL << 0) | (1ULL << 2) | (1ULL << 3) | aux1, +1, &ctx->rng);
        /* Negative 1: base not surprised (already known by frozen Transformer) */
        uint64_t r2 = ad_rng_next(&ctx->rng);
        uint64_t aux2 = (r2 & 0xFF00ULL) | ((r2 & 1ULL) << 5) | (((r2 >> 1) & 1ULL) << 6);
        tm64_update(&ctx->write_tm, (1ULL << 3) | aux2, -1, &ctx->rng);

        /* Positive 2: conflict just vetoed -> always write updated fact */
        uint64_t r3 = ad_rng_next(&ctx->rng);
        uint64_t aux3 = (r3 & 0xFF00ULL) | ((r3 & 1ULL) << 1) | (((r3 >> 1) & 1ULL) << 3) |
                        (((r3 >> 2) & 1ULL) << 5);
        tm64_update(&ctx->write_tm, (1ULL << 0) | (1ULL << 2) | (1ULL << 4) | aux3, +1, &ctx->rng);
        /* Negative 2: exact duplicate already solved by Adaptor */
        uint64_t r4 = ad_rng_next(&ctx->rng);
        uint64_t aux4 = (r4 & 0xFF00ULL) | ((r4 & 1ULL) << 1) | (((r4 >> 1) & 1ULL) << 5);
        tm64_update(&ctx->write_tm, (1ULL << 0) | (1ULL << 6) | (1ULL << 7) | aux4, -1, &ctx->rng);

        /* Negative 3: surprised base, but Adaptor already solved it cleanly */
        uint64_t r5 = ad_rng_next(&ctx->rng);
        uint64_t aux5 = (r5 & 0xFF00ULL) | ((r5 & 1ULL) << 1) | (((r5 >> 1) & 1ULL) << 5);
        tm64_update(&ctx->write_tm, (1ULL << 0) | (1ULL << 3) | (1ULL << 6) | aux5, -1, &ctx->rng);
    }
}

/* ---------- GateTM Feature Builder (64 Pure-Integer Binary Features) ---------- */

static uint64_t ad_build_gate_feat(
    const uint64_t b_l[AD_WORDS_U64],
    int top1_pop, int top2_pop, int top8_pop,
    int top1_wscore, int top1_util, int top1_mat,
    int n_cand, int top1_consol, int route_boost
) {
    uint64_t f = 0ULL;
    /* Bits 0..7: Top-1 raw vpopcntq overlap thermometer (E[rand]=4.0, K=64) */
    static const int pop_th[8] = { 10, 14, 18, 22, 26, 30, 36, 44 };
    for (int i = 0; i < 8; i++) {
        if (top1_pop >= pop_th[i]) f |= (1ULL << i);
    }
    /* Bits 8..11: Margin between Top-1 and Top-2 overlap (sharpness vs clutter) */
    int margin = top1_pop - top2_pop;
    if (margin >= 2)  f |= (1ULL << 8);
    if (margin >= 4)  f |= (1ULL << 9);
    if (margin >= 8)  f |= (1ULL << 10);
    if (margin >= 12) f |= (1ULL << 11);

    /* Bits 12..15: Peakedness Top-1 vs Top-8 overlap */
    int peak = top1_pop - top8_pop;
    if (peak >= 4)  f |= (1ULL << 12);
    if (peak >= 8)  f |= (1ULL << 13);
    if (peak >= 12) f |= (1ULL << 14);
    if (peak >= 18) f |= (1ULL << 15);

    /* Bits 16..19: RouteTM weighted overlap ladder (scaled /16 to popcnt units) */
    int wnorm = top1_wscore >> 4;
    if (wnorm >= 14) f |= (1ULL << 16);
    if (wnorm >= 20) f |= (1ULL << 17);
    if (wnorm >= 28) f |= (1ULL << 18);
    if (wnorm >= 38) f |= (1ULL << 19);

    /* Bits 20..23: Top-1 slot online utility */
    if (top1_util > 0)   f |= (1ULL << 20);
    if (top1_util >= 4)  f |= (1ULL << 21);
    if (top1_util >= 16) f |= (1ULL << 22);
    if (top1_util < 0)   f |= (1ULL << 23);

    /* Bits 24..26: Top-1 slot consolidation maturity */
    if (top1_mat >= 1) f |= (1ULL << 24);
    if (top1_mat >= 3) f |= (1ULL << 25);
    if (top1_mat >= 8) f |= (1ULL << 26);

    /* Bits 27..29: Candidate pool density */
    if (n_cand >= 1)  f |= (1ULL << 27);
    if (n_cand >= 4)  f |= (1ULL << 28);
    if (n_cand >= 16) f |= (1ULL << 29);

    /* Bits 30..31: Consolidated flag & RouteTM positive cross-clause boost */
    if (top1_consol)    f |= (1ULL << 30);
    if (route_boost > 0) f |= (1ULL << 31);

    /* Bits 32..63: 32 folded semantic-context bits from b_l */
    uint32_t fold = ad_fold32(b_l);
    f |= ((uint64_t)fold << 32);
    return f;
}

/* ---------- RouteTM Weighted Bitwise Overlap (0 FP) ---------- */

static int ad_weighted_overlap(const uint64_t a[AD_WORDS_U64],
                               const uint64_t b[AD_WORDS_U64],
                               const int8_t bit_w[1024]) {
    int score = 0;
    for (int w = 0; w < AD_WORDS_U64; w++) {
        uint64_t m = a[w] & b[w];
        int base = w << 6;
        while (m) {
            int tz = __builtin_ctzll(m);
            score += 16 + (int)bit_w[base + tz];
            m &= (m - 1ULL);
        }
    }
    return score;
}

/* ---------- Public C API ---------- */

void *adaptor_create(uint32_t kv_bytes_per_slot, uint32_t initial_cap, uint64_t seed) {
    AdaptCtx *ctx = (AdaptCtx *)ad_xcalloc(1, sizeof(AdaptCtx));
    if (!ctx) return NULL;
    if (initial_cap < 1024U) initial_cap = 1024U;
    ctx->kv_bytes = kv_bytes_per_slot;
    ctx->rng = seed ? seed : 0x5EED1234CAFEBEEFULL;

    if (ad_arena_grow(ctx, initial_cap) != 0) {
        free(ctx);
        return NULL;
    }
    if (ad_ent_ht_grow(ctx, 2048U) != 0) {
        free(ctx->key_bin);
        free(ctx->active_flags);
        free(ctx->meta);
        free(ctx->episode_ids);
        free(ctx->slot_tok_ids);
        free(ctx->kv_slab);
        free(ctx);
        return NULL;
    }

    ad_lsh_init_tables(ctx);
    ctx->lsh_threshold = AD_LSH_DEFAULT_TH;
    ctx->lsh_built = 0;

    tm64_init(&ctx->gate_tm,  AD_GATE_CLAUSES,  64, 6, 16, 4, &ctx->rng);
    tm64_init(&ctx->route_tm, AD_ROUTE_CLAUSES, 64, 5, 12, 4, &ctx->rng);
    tm64_init(&ctx->write_tm, AD_WRITE_CLAUSES, 16, 4,  8, 4, &ctx->rng);
    tm64_init(&ctx->veto_tm,  AD_VETO_CLAUSES,  16, 5, 12, 4, &ctx->rng);

    ad_bootstrap_veto_tm(ctx);
    ad_bootstrap_write_tm(ctx);

    ctx->learn_gate       = 1;
    ctx->learn_route      = 1;
    ctx->veto_enabled     = 1;
    ctx->static_beta_q4   = 16;   /* +1.0 in Q4 when static */
    ctx->min_pop          = 10;   /* Safe above E[rand]=4.0 (std=1.9) */
    ctx->dup_pop          = 52;
    ctx->conflict_pop     = 48;
    ctx->tau_write_q8     = 512;  /* 2.0 nats */
    ctx->tau_solved_q8    = 384;  /* 1.5 nats */
    ctx->delta_help_q8    = 64;   /* 0.25 nats */
    ctx->eps_harm_q8      = 20;   /* ~0.08 nats */
    ctx->conflict_harm_q8 = 256;  /* 1.0 nat */
    ctx->gate_open_bias   = 0;
    ctx->gate_open_pop    = 25;   /* Auto-calibrated clean-prose POPCNT floor */
    ctx->gate_peak_floor  = 12;   /* Auto-calibrated top1-top8 SNR peak floor */
    ctx->last_target_tok_id = 0U;
    ctx->session_id       = 1;
    ctx->episode_id       = 0;    /* 0 = untagged stream; >0 enables hard episode isolation */
    ctx->episode_isolate  = 1;
    return ctx;
}

void adaptor_destroy(void *ptr) {
    if (!ptr) return;
    AdaptCtx *ctx = (AdaptCtx *)ptr;
    free(ctx->key_bin);
    free(ctx->active_flags);
    free(ctx->meta);
    free(ctx->episode_ids);
    free(ctx->slot_tok_ids);
    free(ctx->prov);
    free(ctx->kv_slab);
    free(ctx->ent_ht);
    free(ctx->lsh_head);
    free(ctx->lsh_chunks);
    free(ctx->lsh_seen);
    free(ctx);
}

void adaptor_set_write_provenance(
    void *ptr, uint32_t tenant_id, uint64_t acl_mask, uint32_t doc_id, uint32_t page_num
) {
    if (!ptr) return;
    AdaptCtx *ctx = (AdaptCtx *)ptr;
    if (tenant_id != 0U || acl_mask != 0ULL || doc_id != 0U || page_num != 0U) {
        (void)ad_ensure_prov(ctx);
    }
    ctx->write_tenant_id = tenant_id;
    ctx->write_acl_mask  = acl_mask;
    ctx->write_doc_id    = doc_id;
    ctx->write_page_num  = page_num;
}

void adaptor_set_query_acl(
    void *ptr, uint32_t tenant_id, uint64_t user_role_mask, int32_t enforce_acl
) {
    if (!ptr) return;
    AdaptCtx *ctx = (AdaptCtx *)ptr;
    if (enforce_acl) (void)ad_ensure_prov(ctx);
    ctx->query_tenant_id = tenant_id;
    ctx->query_role_mask = user_role_mask;
    ctx->enforce_acl     = enforce_acl ? 1 : 0;
}

int adaptor_get_slot_provenance(
    void *ptr,
    uint32_t slot_id,
    uint32_t *out_tenant,
    uint64_t *out_acl,
    uint32_t *out_doc_id,
    uint32_t *out_page,
    uint32_t *out_episode_id
) {
    if (!ptr) return -1;
    AdaptCtx *ctx = (AdaptCtx *)ptr;
    if (slot_id >= ctx->n_slots) return -1;
    if (ctx->prov) {
        if (out_tenant) *out_tenant = ctx->prov[slot_id].tenant_id;
        if (out_acl)    *out_acl    = ctx->prov[slot_id].acl_mask;
        if (out_doc_id) *out_doc_id = ad_unpack_doc_id(ctx->prov[slot_id].doc_page);
        if (out_page)   *out_page   = ad_unpack_page(ctx->prov[slot_id].doc_page);
    } else {
        if (out_tenant) *out_tenant = 0U;
        if (out_acl)    *out_acl    = 0ULL;
        if (out_doc_id) *out_doc_id = 0U;
        if (out_page)   *out_page   = 0U;
    }
    if (out_episode_id) *out_episode_id = ctx->episode_ids ? ctx->episode_ids[slot_id] : 0U;
    return 0;
}

int adaptor_last_top_episodes(
    void *ptr,
    int max_eps,
    uint32_t *out_eps,
    int32_t *out_pops,
    int32_t *out_scores,
    uint32_t *out_sids,
    uint32_t *out_docs,
    uint32_t *out_pages
) {
    if (!ptr || max_eps <= 0) return 0;
    AdaptCtx *ctx = (AdaptCtx *)ptr;
    int n = ctx->last_n_eps;
    if (n > max_eps) n = max_eps;
    for (int i = 0; i < n; i++) {
        uint32_t sid = ctx->last_ep_sids[i];
        if (out_eps)    out_eps[i]    = ctx->last_ep_ids[i];
        if (out_pops)   out_pops[i]   = ctx->last_ep_pops[i];
        if (out_scores) out_scores[i] = ctx->last_ep_scores[i];
        if (out_sids)   out_sids[i]   = sid;
        if (out_docs)   out_docs[i]   = (ctx->prov && sid < ctx->n_slots) ? ad_unpack_doc_id(ctx->prov[sid].doc_page) : 0U;
        if (out_pages)  out_pages[i]  = (ctx->prov && sid < ctx->n_slots) ? ad_unpack_page(ctx->prov[sid].doc_page) : 0U;
    }
    return n;
}

void adaptor_set_lsh(void *ptr, uint32_t threshold) {
    if (!ptr) return;
    AdaptCtx *ctx = (AdaptCtx *)ptr;
    ctx->lsh_threshold = threshold;
    if (threshold == 0) {
        ctx->lsh_built = 0;
    } else if (ctx->n_slots > threshold && !ctx->lsh_built) {
        ad_lsh_rebuild(ctx);
    }
}

void adaptor_set_episode(void *ptr, uint32_t episode_id) {
    if (!ptr) return;
    ((AdaptCtx *)ptr)->episode_id = episode_id;
}

void adaptor_set_episode_isolation(void *ptr, int32_t enabled) {
    if (!ptr) return;
    ((AdaptCtx *)ptr)->episode_isolate = enabled ? 1 : 0;
}

void adaptor_set_slot_tok(void *ptr, uint32_t slot_id, uint32_t tok_id) {
    if (!ptr) return;
    AdaptCtx *ctx = (AdaptCtx *)ptr;
    if (slot_id < ctx->n_slots && ctx->slot_tok_ids) {
        ctx->slot_tok_ids[slot_id] = tok_id;
    }
}

void adaptor_set_gate_floors(void *ptr, int32_t open_pop, int32_t peak_floor) {
    if (!ptr) return;
    AdaptCtx *ctx = (AdaptCtx *)ptr;
    if (open_pop > 0)   ctx->gate_open_pop   = ad_clamp32(open_pop, 16, 48);
    if (peak_floor > 0) ctx->gate_peak_floor = ad_clamp32(peak_floor, 6, 24);
}

void adaptor_set_target_tok(void *ptr, uint32_t tok_id) {
    if (!ptr) return;
    ((AdaptCtx *)ptr)->last_target_tok_id = tok_id;
}

void adaptor_last_query_diag(void *ptr, AdaptQueryDiag *out) {
    if (!ptr || !out) return;
    AdaptCtx *ctx = (AdaptCtx *)ptr;
    memset(out, 0, sizeof(*out));
    out->top1_pop            = ctx->last_top1_pop;
    out->top2_pop            = ctx->last_top2_pop;
    out->top8_pop            = ctx->last_top8_pop;
    out->margin              = ctx->last_top1_pop - ctx->last_top2_pop;
    out->peak                = ctx->last_top1_pop - ctx->last_top8_pop;
    out->n_cand              = ctx->last_n_cand;
    out->n_ret               = ctx->last_n_ret;
    out->gate_vote           = ctx->last_gate_vote;
    out->eff_gate_vote       = ctx->last_eff_gate_vote;
    out->beta_q4             = ctx->last_beta_q4;
    out->gate_branch         = ctx->last_gate_branch;
    out->isolated_episode_id = ctx->last_isolated_ep;
    out->gate_pos_updates    = ctx->gate_pos_updates;
    out->gate_neg_updates    = ctx->gate_neg_updates;
    if (ctx->last_n_cand > 0 && ctx->last_top1_id < ctx->n_slots) {
        uint32_t sid = ctx->last_top1_id;
        out->top1_id         = sid;
        out->top1_episode_id = ctx->episode_ids ? ctx->episode_ids[sid] : 0U;
        out->top1_tok_id     = ctx->slot_tok_ids ? ctx->slot_tok_ids[sid] : 0U;
        out->top1_flags      = ctx->meta[sid].flags;
        out->top1_utility    = (int32_t)ctx->meta[sid].utility;
        out->top1_session_id = ctx->meta[sid].session_id;
        out->top1_active     = ctx->active_flags[sid];
    }
}

int adaptor_slot_info(
    void *ptr,
    uint32_t slot_id,
    uint8_t *out_active,
    uint16_t *out_flags,
    uint32_t *out_episode_id,
    uint32_t *out_tok_id,
    int16_t *out_utility,
    uint16_t *out_session_id
) {
    if (!ptr) return -1;
    AdaptCtx *ctx = (AdaptCtx *)ptr;
    if (slot_id >= ctx->n_slots) return -1;
    if (out_active)     *out_active     = ctx->active_flags[slot_id];
    if (out_flags)      *out_flags      = ctx->meta[slot_id].flags;
    if (out_episode_id) *out_episode_id = ctx->episode_ids ? ctx->episode_ids[slot_id] : 0U;
    if (out_tok_id)     *out_tok_id     = ctx->slot_tok_ids ? ctx->slot_tok_ids[slot_id] : 0U;
    if (out_utility)    *out_utility    = ctx->meta[slot_id].utility;
    if (out_session_id) *out_session_id = ctx->meta[slot_id].session_id;
    return 0;
}

void adaptor_reset_bank(void *ptr, int reset_controllers) {
    if (!ptr) return;
    AdaptCtx *ctx = (AdaptCtx *)ptr;
    ctx->n_slots = 0;
    ctx->n_active = 0;
    ctx->n_retracted = 0;
    ctx->lsh_built = 0;
    ctx->lsh_n_chunks = 0;
    memset(ctx->active_flags, 0, ctx->cap);
    if (ctx->episode_ids)  memset(ctx->episode_ids,  0, (size_t)ctx->cap * sizeof(uint32_t));
    if (ctx->slot_tok_ids) memset(ctx->slot_tok_ids, 0, (size_t)ctx->cap * sizeof(uint32_t));
    memset(ctx->ent_ht, 0, (size_t)ctx->ent_ht_cap * sizeof(EntHTEntry));
    ctx->ent_ht_used = 0;
    if (reset_controllers) {
        memset(ctx->bit_w, 0, sizeof(ctx->bit_w));
        tm64_init(&ctx->gate_tm,  AD_GATE_CLAUSES,  64, 6, 16, 4, &ctx->rng);
        tm64_init(&ctx->route_tm, AD_ROUTE_CLAUSES, 64, 5, 12, 4, &ctx->rng);
        tm64_init(&ctx->write_tm, AD_WRITE_CLAUSES, 16, 4,  8, 4, &ctx->rng);
        tm64_init(&ctx->veto_tm,  AD_VETO_CLAUSES,  16, 5, 12, 4, &ctx->rng);
        ad_bootstrap_veto_tm(ctx);
        ad_bootstrap_write_tm(ctx);
        ctx->gate_pos_updates = 0;
        ctx->gate_neg_updates = 0;
    }
}

void adaptor_configure(
    void *ptr,
    int32_t learn_gate,
    int32_t learn_route,
    int32_t veto_enabled,
    int32_t static_beta_q4,
    int32_t min_pop,
    int32_t tau_write_q8,
    int32_t conflict_pop,
    int32_t conflict_harm_q8,
    uint16_t session_id
) {
    if (!ptr) return;
    AdaptCtx *ctx = (AdaptCtx *)ptr;
    if (learn_gate >= 0)       ctx->learn_gate = learn_gate;
    if (learn_route >= 0)      ctx->learn_route = learn_route;
    if (veto_enabled >= 0)     ctx->veto_enabled = veto_enabled;
    if (static_beta_q4 > -999) ctx->static_beta_q4 = static_beta_q4;
    if (min_pop > 0)           ctx->min_pop = min_pop;
    if (tau_write_q8 > 0)      ctx->tau_write_q8 = tau_write_q8;
    if (conflict_pop > 0)      ctx->conflict_pop = conflict_pop;
    if (conflict_harm_q8 > 0)  ctx->conflict_harm_q8 = conflict_harm_q8;
    if (session_id > 0)        ctx->session_id = session_id;
}

void adaptor_set_session(void *ptr, uint16_t session_id) {
    if (!ptr) return;
    ((AdaptCtx *)ptr)->session_id = session_id;
}

void adaptor_retract_slot(void *ptr, uint32_t slot_id) {
    if (!ptr) return;
    AdaptCtx *ctx = (AdaptCtx *)ptr;
    if (slot_id >= ctx->n_slots) return;
    if (ctx->active_flags[slot_id]) {
        ctx->active_flags[slot_id] = 0;
        ctx->meta[slot_id].flags &= (uint16_t)(~AD_FLAG_ACTIVE);
        ctx->meta[slot_id].flags |= (uint16_t)AD_FLAG_VETOED;
        if (ctx->n_active > 0) ctx->n_active--;
        ctx->n_retracted++;
        ctx->vetoes_count++;
    }
}

int adaptor_retract_entity(void *ptr, uint32_t entity_hash, uint32_t rel_hash) {
    if (!ptr) return 0;
    AdaptCtx *ctx = (AdaptCtx *)ptr;
    if (entity_hash == 0 && rel_hash == 0) return 0;
    int retracted = 0;
    uint32_t old_slot = 0;
    if (ad_ent_ht_find(ctx, entity_hash, rel_hash, &old_slot)) {
        if (old_slot < ctx->n_slots && ctx->active_flags[old_slot]) {
            adaptor_retract_slot(ctx, old_slot);
            retracted++;
        }
    }
    return retracted;
}

int adaptor_retract_doc(void *ptr, uint32_t doc_id) {
    if (!ptr || doc_id == 0U) return 0;
    AdaptCtx *ctx = (AdaptCtx *)ptr;
    if (!ctx->prov) return 0;
    int retracted = 0;
    for (uint32_t i = 0; i < ctx->n_slots; i++) {
        if (ctx->active_flags[i] && ad_unpack_doc_id(ctx->prov[i].doc_page) == doc_id) {
            adaptor_retract_slot(ctx, i);
            retracted++;
        }
    }
    return retracted;
}

int adaptor_retract_episode(void *ptr, uint32_t episode_id) {
    if (!ptr || episode_id == 0U) return 0;
    AdaptCtx *ctx = (AdaptCtx *)ptr;
    if (!ctx->episode_ids) return 0;
    int retracted = 0;
    for (uint32_t i = 0; i < ctx->n_slots; i++) {
        if (ctx->active_flags[i] && ctx->episode_ids[i] == episode_id) {
            adaptor_retract_slot(ctx, i);
            retracted++;
        }
    }
    return retracted;
}

/* ---------- Core Query: Stage-A vpopcntq/LSH Scan + Stage-B RouteTM + GateTM + Zero-Copy Gather ---------- */

typedef struct {
    uint32_t id;
    int32_t  pop;
    int32_t  rscore;
    int32_t  rboost;
} CandItem;

static inline void ad_pool_push(
    CandItem pool[AD_CAND_POOL],
    int *n_cand_p,
    int *min_in_pool_p,
    int *min_pos_p,
    uint32_t sid,
    int pop
) {
    int n_cand = *n_cand_p;
    if (n_cand < AD_CAND_POOL) {
        pool[n_cand].id = sid;
        pool[n_cand].pop = pop;
        pool[n_cand].rscore = 0;
        pool[n_cand].rboost = 0;
        n_cand++;
        *n_cand_p = n_cand;
        if (n_cand == AD_CAND_POOL) {
            int mp = 0;
            int mv = pool[0].pop;
            for (int j = 1; j < AD_CAND_POOL; j++) {
                if (pool[j].pop < mv) {
                    mv = pool[j].pop;
                    mp = j;
                }
            }
            *min_in_pool_p = mv;
            *min_pos_p = mp;
        }
    } else if (pop > *min_in_pool_p) {
        int mp = *min_pos_p;
        pool[mp].id = sid;
        pool[mp].pop = pop;
        mp = 0;
        int mv = pool[0].pop;
        for (int j = 1; j < AD_CAND_POOL; j++) {
            if (pool[j].pop < mv) {
                mv = pool[j].pop;
                mp = j;
            }
        }
        *min_in_pool_p = mv;
        *min_pos_p = mp;
    }
}

int adaptor_query(
    void *ptr,
    const uint64_t b_l[AD_WORDS_U64],
    int top_k,
    uint32_t *out_ids,
    int32_t *out_scores,
    int16_t *out_delta_q4,
    uint8_t *out_kv_buf,
    int16_t *out_beta_q4,
    int32_t *out_top1_pop
) {
    if (!ptr || !b_l) return 0;
    AdaptCtx *ctx = (AdaptCtx *)ptr;
    uint64_t t0 = ad_now_ns();

    if (top_k <= 0) top_k = 8;
    if (top_k > AD_MAX_TOPK) top_k = AD_MAX_TOPK;

    uint32_t n = ctx->n_slots;
    if (n == 0 || ctx->n_active == 0) {
        if (out_beta_q4) *out_beta_q4 = AD_BETA_SILENT_Q4;
        if (out_top1_pop) *out_top1_pop = 0;
        ctx->last_beta_q4 = AD_BETA_SILENT_Q4;
        ctx->last_top1_pop = 0;
        ctx->last_top2_pop = 0;
        ctx->last_top8_pop = 0;
        ctx->last_n_cand = 0;
        ctx->last_n_ret = 0;
        ctx->last_n_eps = 0;
        ctx->last_gate_vote = 0;
        ctx->last_eff_gate_vote = 0;
        ctx->last_gate_branch = 0;
        ctx->last_isolated_ep = 0U;
        ctx->last_candidates_scanned = 0;
        ctx->gate_close_count++;
        ctx->queries++;
        uint64_t dt = ad_now_ns() - t0;
        ctx->last_query_ns = dt;
        ctx->total_query_ns += dt;
        return 0;
    }

    /* Stage A: Exact linear vpopcntq scan (<= lsh_threshold) OR 2-Level 0-FP LSH (> lsh_threshold) */
    CandItem pool[AD_CAND_POOL];
    int n_cand = 0;
    int min_in_pool = ctx->min_pop;
    int min_pos = 0;
    uint64_t scanned = 0;
    uint64_t acl_blocked = 0;

    const uint64_t  *kb = ctx->key_bin;
    const uint8_t   *af = ctx->active_flags;
    const AdaptProv *pv = (ctx->enforce_acl && ctx->prov) ? ctx->prov : NULL;
    uint32_t q_tenant   = ctx->query_tenant_id;
    uint64_t q_rmask    = ctx->query_role_mask;

    /* Copy query into local registers/stack for tightest loop */
    uint64_t q0  = b_l[0],  q1  = b_l[1],  q2  = b_l[2],  q3  = b_l[3];
    uint64_t q4  = b_l[4],  q5  = b_l[5],  q6  = b_l[6],  q7  = b_l[7];
    uint64_t q8  = b_l[8],  q9  = b_l[9],  q10 = b_l[10], q11 = b_l[11];
    uint64_t q12 = b_l[12], q13 = b_l[13], q14 = b_l[14], q15 = b_l[15];

    int use_lsh = (ctx->lsh_threshold > 0 && n > ctx->lsh_threshold) ? 1 : 0;
    if (use_lsh && !ctx->lsh_built) {
        if (ad_lsh_rebuild(ctx) != 0) use_lsh = 0;
    }

    if (use_lsh) {
        ctx->lsh_gen++;
        if (ctx->lsh_gen == 0) {
            memset(ctx->lsh_seen, 0, (size_t)ctx->cap * sizeof(uint16_t));
            ctx->lsh_gen = 1;
        }
        uint16_t gen = ctx->lsh_gen;
        uint16_t *seen = ctx->lsh_seen;

        uint16_t qbits[AD_K_ACTIVE];
        int qnb = ad_extract_bits(b_l, qbits);
        uint32_t qsig = ad_lsh_sig32(ctx, qbits, qnb);
        int min_sig_agree = 17;
        int best_pop = 0;

        for (int t = 0; t < AD_LSH_TABLES; t++) {
            uint32_t bkt = ad_lsh_bucket(ctx, t, qbits, qnb);
            int32_t ci = ctx->lsh_head[(size_t)t * AD_LSH_BUCKETS + bkt];
            while (ci >= 0) {
                const LshChunk *ch = &ctx->lsh_chunks[ci];
                if (ch->next >= 0) {
                    __builtin_prefetch(&ctx->lsh_chunks[ch->next], 0, 1);
                }
                uint32_t cnt = ch->cnt;
                uint32_t hits[AD_LSH_CHUNK_CAP];
                uint32_t nh = 0;
                for (uint32_t e = 0; e < cnt; e++) {
                    int agree = 32 - __builtin_popcount(qsig ^ ch->sigs[e]);
                    if (agree < min_sig_agree) continue;
                    uint32_t sid = ch->sids[e];
                    if (!af[sid] || seen[sid] == gen) continue;
                    seen[sid] = gen;
                    if (pv && !ad_acl_allows(pv, sid, q_tenant, q_rmask)) {
                        acl_blocked++;
                        continue;
                    }
                    hits[nh++] = sid;
                    const uint64_t *kp = kb + ((size_t)sid << 4);
                    __builtin_prefetch(kp, 0, 0);
                    __builtin_prefetch(kp + 8, 0, 0);
                }
                for (uint32_t h = 0; h < nh; h++) {
                    uint32_t sid = hits[h];
                    scanned++;
                    const uint64_t *k = kb + ((size_t)sid << 4);
                    int pop = __builtin_popcountll(q0  & k[0])  + __builtin_popcountll(q1  & k[1])  +
                              __builtin_popcountll(q2  & k[2])  + __builtin_popcountll(q3  & k[3])  +
                              __builtin_popcountll(q4  & k[4])  + __builtin_popcountll(q5  & k[5])  +
                              __builtin_popcountll(q6  & k[6])  + __builtin_popcountll(q7  & k[7])  +
                              __builtin_popcountll(q8  & k[8])  + __builtin_popcountll(q9  & k[9])  +
                              __builtin_popcountll(q10 & k[10]) + __builtin_popcountll(q11 & k[11]) +
                              __builtin_popcountll(q12 & k[12]) + __builtin_popcountll(q13 & k[13]) +
                              __builtin_popcountll(q14 & k[14]) + __builtin_popcountll(q15 & k[15]);
                    if (pop > best_pop) best_pop = pop;
                    if (pop < min_in_pool) continue;
                    ad_pool_push(pool, &n_cand, &min_in_pool, &min_pos, sid, pop);
                }
                if (n_cand >= 16) {
                    if (best_pop >= 52 && min_sig_agree < 21)      min_sig_agree = 21;
                    else if (best_pop >= 44 && min_sig_agree < 20) min_sig_agree = 20;
                    else if (best_pop >= 32 && min_sig_agree < 19) min_sig_agree = 19;
                    else if (n_cand == AD_CAND_POOL && min_in_pool >= 14 && min_sig_agree < 18) min_sig_agree = 18;
                }
                ci = ch->next;
            }
        }
    } else {
        for (uint32_t i = 0; i < n; i++) {
            if (!af[i]) continue;
            if (pv && !ad_acl_allows(pv, i, q_tenant, q_rmask)) {
                acl_blocked++;
                continue;
            }
            scanned++;
            const uint64_t *k = kb + ((size_t)i << 4);
            int pop = __builtin_popcountll(q0  & k[0])  + __builtin_popcountll(q1  & k[1])  +
                      __builtin_popcountll(q2  & k[2])  + __builtin_popcountll(q3  & k[3])  +
                      __builtin_popcountll(q4  & k[4])  + __builtin_popcountll(q5  & k[5])  +
                      __builtin_popcountll(q6  & k[6])  + __builtin_popcountll(q7  & k[7])  +
                      __builtin_popcountll(q8  & k[8])  + __builtin_popcountll(q9  & k[9])  +
                      __builtin_popcountll(q10 & k[10]) + __builtin_popcountll(q11 & k[11]) +
                      __builtin_popcountll(q12 & k[12]) + __builtin_popcountll(q13 & k[13]) +
                      __builtin_popcountll(q14 & k[14]) + __builtin_popcountll(q15 & k[15]);
            if (pop < min_in_pool) continue;
            ad_pool_push(pool, &n_cand, &min_in_pool, &min_pos, i, pop);
        }
    }
    ctx->last_candidates_scanned = scanned;
    ctx->acl_blocked_count += acl_blocked;

    if (n_cand == 0) {
        if (out_beta_q4) *out_beta_q4 = AD_BETA_SILENT_Q4;
        if (out_top1_pop) *out_top1_pop = 0;
        ctx->last_beta_q4 = AD_BETA_SILENT_Q4;
        ctx->last_top1_pop = 0;
        ctx->last_top2_pop = 0;
        ctx->last_top8_pop = 0;
        ctx->last_n_cand = 0;
        ctx->last_n_ret = 0;
        ctx->last_n_eps = 0;
        ctx->last_gate_vote = 0;
        ctx->last_eff_gate_vote = 0;
        ctx->last_gate_branch = 0;
        ctx->last_isolated_ep = 0U;
        ctx->gate_close_count++;
        ctx->queries++;
        uint64_t dt = ad_now_ns() - t0;
        ctx->last_query_ns = dt;
        ctx->total_query_ns += dt;
        return 0;
    }

    /* Stage B: RouteTM learned re-ranking over Top-64 candidates */
    uint32_t q_fold = ad_fold32(b_l);
    for (int j = 0; j < n_cand; j++) {
        uint32_t sid = pool[j].id;
        if (ctx->learn_route) {
            const uint64_t *k = kb + ((size_t)sid << 4);
            int w_ov = ad_weighted_overlap(b_l, k, ctx->bit_w);
            uint32_t c_fold = ad_fold32(k);
            uint64_t rfeat = ((uint64_t)q_fold << 32) | (uint64_t)c_fold;
            int rvote = tm64_eval(&ctx->route_tm, rfeat, NULL);
            int util_bonus = (int)ctx->meta[sid].utility * 2;
            pool[j].rboost = rvote;
            pool[j].rscore = w_ov + rvote * 6 + util_bonus;
        } else {
            /* Static untrained vpopcntq baseline (K2 toggle OFF) */
            pool[j].rboost = 0;
            pool[j].rscore = pool[j].pop << 4;
        }
    }

    /* Partial sort shortlist (enough to fill Top-k + distinct Top-8 multi-sentence episodes cleanly) */
    int min_sort = (!ctx->episode_isolate && ctx->episode_ids) ? 48 : 16;
    int need_sort = (top_k > min_sort) ? top_k : min_sort;
    if (need_sort > n_cand) need_sort = n_cand;
    for (int i = 0; i < need_sort; i++) {
        int best = i;
        for (int j = i + 1; j < n_cand; j++) {
            if (pool[j].rscore > pool[best].rscore ||
                (pool[j].rscore == pool[best].rscore && pool[j].id > pool[best].id)) {
                best = j;
            }
        }
        if (best != i) {
            CandItem tmp = pool[i];
            pool[i] = pool[best];
            pool[best] = tmp;
        }
    }

    /* Cache distinct Top-8 episodes (deduplicated by episode_id, strictly 0-FP) */
    int n_eps = 0;
    if (ctx->episode_ids) {
        for (int i = 0; i < need_sort && n_eps < 8; i++) {
            uint32_t sid = pool[i].id;
            uint32_t eid = ctx->episode_ids[sid];
            if (eid == 0U) continue;
            int dup = 0;
            for (int e = 0; e < n_eps; e++) {
                if (ctx->last_ep_ids[e] == eid) { dup = 1; break; }
            }
            if (!dup) {
                ctx->last_ep_ids[n_eps]    = eid;
                ctx->last_ep_pops[n_eps]   = pool[i].pop;
                ctx->last_ep_scores[n_eps] = pool[i].rscore;
                ctx->last_ep_sids[n_eps]   = sid;
                n_eps++;
            }
        }
    }
    ctx->last_n_eps = n_eps;

    uint32_t top1_id = pool[0].id;
    int top1_pop = pool[0].pop;
    int top2_pop, top8_pop;
    if (!ctx->episode_isolate && n_eps >= 1) {
        /* Multi-chunk document mode: measure margin & SNR peak across DISTINCT episodes
         * excluding `top1`'s own `doc_id` (when provenance is present), so sibling paragraphs
         * or turns of the winning document never cancel `margin` or inflate `top8_pop`, while
         * keeping the background episode noise floor uninflated! */
        uint32_t top1_doc = ctx->prov ? ad_unpack_doc_id(ctx->prov[top1_id].doc_page) : 0U;
        if (top1_doc != 0U) {
            uint32_t seen_eps[8];
            int bg_pops[8];
            int n_bg = 0;
            for (int i = 0; i < need_sort && n_bg < 8; i++) {
                uint32_t sid = pool[i].id;
                uint32_t did = ad_unpack_doc_id(ctx->prov[sid].doc_page);
                if (did == top1_doc) continue;
                uint32_t eid = ctx->episode_ids ? ctx->episode_ids[sid] : sid;
                int dup = 0;
                for (int e = 0; e < n_bg; e++) {
                    if (seen_eps[e] == eid) { dup = 1; break; }
                }
                if (!dup) {
                    seen_eps[n_bg] = eid;
                    bg_pops[n_bg]  = pool[i].pop;
                    n_bg++;
                }
            }
            top2_pop = (n_bg >= 1) ? bg_pops[0] : 0;
            top8_pop = (n_bg >= 7) ? bg_pops[6] : ((ctx->n_active >= 8 && ctx->min_pop > 1) ? (ctx->min_pop - 1) : 0);
        } else {
            top2_pop = (n_eps >= 2) ? ctx->last_ep_pops[1] : 0;
            top8_pop = (n_eps >= 8) ? ctx->last_ep_pops[7] : ((ctx->n_active >= 8 && ctx->min_pop > 1) ? (ctx->min_pop - 1) : 0);
        }
    } else {
        top2_pop = (n_cand >= 2) ? pool[1].pop : 0;
        /* When fewer than 8 slots even passed min_pop, the true 8th-highest slot in the bank is strictly < min_pop */
        top8_pop = (n_cand >= 8) ? pool[7].pop : ((ctx->n_active >= 8 && ctx->min_pop > 1) ? (ctx->min_pop - 1) : 0);
    }
    int top1_wscore = pool[0].rscore;
    int top1_util = (int)ctx->meta[top1_id].utility;
    int top1_mat = (int)ctx->meta[top1_id].maturity;
    int top1_consol = (ctx->meta[top1_id].flags & AD_FLAG_CONSOL) ? 1 : 0;
    uint32_t top1_ep = ctx->episode_ids ? ctx->episode_ids[top1_id] : 0U;

    /* If episode isolation applies to a tagged winning episode, finish sorting pool so we never miss same-episode slots */
    int do_ep_iso = (ctx->episode_isolate && top1_ep != 0U) ? 1 : 0;
    if (do_ep_iso && need_sort < n_cand) {
        for (int i = need_sort; i < n_cand; i++) {
            int best = i;
            for (int j = i + 1; j < n_cand; j++) {
                if (pool[j].rscore > pool[best].rscore ||
                    (pool[j].rscore == pool[best].rscore && pool[j].id > pool[best].id)) {
                    best = j;
                }
            }
            if (best != i) {
                CandItem tmp = pool[i];
                pool[i] = pool[best];
                pool[best] = tmp;
            }
        }
    }

    /* Stage C: GateTM Restraint Gate -> integer Q4 beta_gate_q4 */
    uint64_t gfeat = ad_build_gate_feat(
        b_l, top1_pop, top2_pop, top8_pop,
        top1_wscore, top1_util, top1_mat,
        n_cand, top1_consol, pool[0].rboost
    );
    int gvote = tm64_eval(&ctx->gate_tm, gfeat, NULL);
    int eff_vote = gvote;
    int gate_branch = 0;
    int16_t beta_q4;
    if (!ctx->learn_gate) {
        gate_branch = 0;
        beta_q4 = (int16_t)ctx->static_beta_q4;
        ctx->gate_open_count++;
    } else if (ctx->gate_pos_updates < 12) {
        /* Cold-start sharpness prior driven by calibrated clean-prose POPCNT & peak SNR floors */
        gate_branch = 1;
        int margin = top1_pop - top2_pop;
        int peak   = top1_pop - top8_pop;
        int op_th  = ctx->gate_open_pop;
        int pk_th  = ctx->gate_peak_floor;
        if (top1_pop >= op_th + 14 ||
            (top1_pop >= op_th && (peak >= pk_th || n_cand == 1) && (margin >= 2 || peak >= pk_th + 3 || n_cand == 1))) {
            int snr = (peak > pk_th) ? (peak - pk_th) : 0;
            int exc = (top1_pop > op_th) ? (top1_pop - op_th) : 0;
            beta_q4 = (int16_t)ad_clamp32(52 + snr * 2 + exc, 52, 88);
            ctx->gate_open_count++;
        } else {
            beta_q4 = AD_BETA_SILENT_Q4;
            ctx->gate_close_count++;
        }
    } else {
        gate_branch = 2;
        int margin = top1_pop - top2_pop;
        int peak   = top1_pop - top8_pop;
        int op_th  = ctx->gate_open_pop;
        int pk_th  = ctx->gate_peak_floor;
        /* Sharp calibrated exact-context match (far above clean-prose ceiling) with non-negative utility */
        if (top1_util >= 0 &&
            ((top1_pop >= op_th + 14 && (margin >= 2 || peak >= pk_th || n_cand == 1)) ||
             (top1_pop >= op_th + 8 && peak >= pk_th + 5 && (margin >= 2 || peak >= pk_th + 6 || n_cand == 1)))) {
            int floor_v = 4 + ((peak > pk_th) ? (peak - pk_th) : 0) + ((top1_pop > op_th) ? ((top1_pop - op_th) >> 2) : 0);
            if (eff_vote < floor_v) eff_vote = floor_v;
        }
        /* Calibrated clean-prose noise floor: never open on diffuse sub-threshold prose overlaps */
        int below_noise_floor = (top1_pop < op_th ||
                                 (peak < pk_th && top1_pop < op_th + 12 && n_cand > 1)) ? 1 : 0;
        if (eff_vote <= 0 || below_noise_floor) {
            beta_q4 = AD_BETA_SILENT_Q4;
            ctx->gate_close_count++;
        } else {
            /* OPEN: overcome ln(W_stm) softmax denominator cleanly (+3.0 .. +5.5 in Q4 = 48..88) */
            int snr = (peak > pk_th) ? (peak - pk_th) : 0;
            int bq = 48 + eff_vote * 2 + snr * 2;
            beta_q4 = (int16_t)ad_clamp32(bq, 48, 88);
            ctx->gate_open_count++;
        }
    }

    /* Stage D: Emit Top-k IDs (with optional hard episode_id boundary isolation) & zero-copy KV gather */
    int best_rs = pool[0].rscore;
    int n_ret = 0;
    int scan_lim = do_ep_iso ? n_cand : ((n_cand < top_k) ? n_cand : top_k);
    for (int j = 0; j < scan_lim && n_ret < top_k; j++) {
        uint32_t sid = pool[j].id;
        if (do_ep_iso && ctx->episode_ids[sid] != top1_ep) continue;
        if (out_ids) out_ids[n_ret] = sid;
        if (out_scores) out_scores[n_ret] = pool[j].rscore;
        if (out_delta_q4) {
            if (ctx->learn_route) {
                /* Sharp relative Q4 bias: winner gets 0, off-by-one/distractor slots suppressed [-8.0..0.0] */
                int diff = best_rs - pool[j].rscore; /* >= 0 */
                int dq = -(diff >> 2);
                out_delta_q4[n_ret] = (int16_t)ad_clamp32(dq, -128, 0);
            } else {
                out_delta_q4[n_ret] = 0;
            }
        }
        if (out_kv_buf && ctx->kv_bytes > 0) {
            memcpy(out_kv_buf + (size_t)n_ret * (size_t)ctx->kv_bytes,
                   ctx->kv_slab + (size_t)sid * (size_t)ctx->kv_bytes,
                   (size_t)ctx->kv_bytes);
        }
        n_ret++;
    }

    ctx->last_gate_feat     = gfeat;
    ctx->last_gate_vote     = gvote;
    ctx->last_eff_gate_vote = eff_vote;
    ctx->last_gate_branch   = gate_branch;
    ctx->last_beta_q4       = beta_q4;
    ctx->last_top1_pop      = top1_pop;
    ctx->last_top2_pop      = top2_pop;
    ctx->last_top8_pop      = top8_pop;
    ctx->last_n_cand        = n_cand;
    ctx->last_n_ret         = n_ret;
    ctx->last_top1_id       = top1_id;
    ctx->last_isolated_ep   = do_ep_iso ? top1_ep : 0U;
    ctx->last_top1_wscore   = top1_wscore;
    ctx->last_route_boost   = pool[0].rboost;

    if (out_beta_q4) *out_beta_q4 = beta_q4;
    if (out_top1_pop) *out_top1_pop = top1_pop;

    ctx->queries++;
    uint64_t dt = ad_now_ns() - t0;
    ctx->last_query_ns = dt;
    ctx->total_query_ns += dt;
    return n_ret;
}

/* ---------- Local 1-Bit Counterfactual Online Learning Update (0 Backprop, 0 FP) ---------- */

int adaptor_feedback(
    void *ptr,
    const uint64_t b_l[AD_WORDS_U64],
    const uint32_t *ret_ids,
    int n_ret,
    int32_t top1_pop,
    int32_t nll_base_q8,
    int32_t nll_adapt_q8,
    uint32_t entity_hash,
    uint32_t rel_hash
) {
    if (!ptr || !b_l) return 0;
    AdaptCtx *ctx = (AdaptCtx *)ptr;
    int out_flags = 0;

    int32_t gain_q8 = nll_base_q8 - nll_adapt_q8; /* > 0 means Adaptor LOWERED loss! */
    int32_t harm_q8 = nll_adapt_q8 - nll_base_q8; /* > 0 means Adaptor HURT loss! */
    int helpful = (n_ret > 0 && gain_q8 >= ctx->delta_help_q8) ? 1 : 0;
    int harmful = (n_ret > 0 && harm_q8 >= ctx->eps_harm_q8) ? 1 : 0;

    if (helpful) {
        out_flags |= AD_FB_HELPFUL;
        ctx->helpful_count++;
    } else if (harmful) {
        out_flags |= AD_FB_HARMFUL;
        ctx->harmful_count++;
    } else {
        ctx->neutral_count++;
    }

    uint32_t top_id = (n_ret > 0 && ret_ids) ? ret_ids[0] : 0;
    int valid_top = (n_ret > 0 && ret_ids && top_id < ctx->n_slots) ? 1 : 0;
    uint32_t tgt_tok = ctx->last_target_tok_id;
    ctx->last_target_tok_id = 0U;
    uint32_t top_tok = (valid_top && ctx->slot_tok_ids) ? ctx->slot_tok_ids[top_id] : 0U;
    int tok_mismatch = (valid_top && tgt_tok != 0U && top_tok != 0U && top_tok != tgt_tok) ? 1 : 0;
    int tok_same     = (valid_top && (tgt_tok == 0U || top_tok == 0U || top_tok == tgt_tok)) ? 1 : 0;

    /*
     * 1. VetoTM FIRST (Causal Order): Check for Entity-Tagged OR Schema-Free Neural Conflict
     *    before updating GateTM/RouteTM so superseded stale facts retract cleanly WITHOUT
     *    falsely punishing GateTM or RouteTM on the entity's trigger bits!
     */
    int veto_fired = 0;
    if (ctx->veto_enabled) {
        int same_ent = 0;
        uint32_t ent_old_slot = 0;
        if ((entity_hash != 0 || rel_hash != 0) &&
            ad_ent_ht_find(ctx, entity_hash, rel_hash, &ent_old_slot)) {
            if (ent_old_slot < ctx->n_slots && ctx->active_flags[ent_old_slot]) {
                same_ent = 1;
            }
        }
        /* Exact-trigger check: direct high overlap OR uniquely peaked cross-session single-entity slot */
        int last_margin = ctx->last_top1_pop - ctx->last_top2_pop;
        int last_peak   = ctx->last_top1_pop - ctx->last_top8_pop;
        int cross_sess  = (valid_top && ctx->meta[top_id].session_id != ctx->session_id) ? 1 : 0;
        int peak_floor  = (ctx->conflict_pop > 44) ? 44 : ctx->conflict_pop;
        int cal_v_pop   = (ctx->gate_open_pop + 6 < peak_floor) ? (ctx->gate_open_pop + 6) : peak_floor;
        int cal_v_peak  = ctx->gate_peak_floor + 5;
        int peaked_match = (cross_sess &&
                            ((top1_pop >= peak_floor && (last_margin >= 4 || last_peak >= 12 || ctx->last_n_cand == 1)) ||
                             (top1_pop >= cal_v_pop && last_peak >= cal_v_peak && (last_margin >= 4 || ctx->last_n_cand == 1)))) ? 1 : 0;
        int exact_trig = (top1_pop >= ctx->conflict_pop || peaked_match) ? 1 : 0;

        /* Neural contradiction:
         *  - Standard: slot did NOT help and either harmed prediction OR failed (nll_adapt >= 3.0 nats).
         *  - Cross-session co-hyponym / token-mismatch override: on a cross-session exact-trigger update
         *    (e.g. PostgreSQL->SQLite, Ubuntu->OpenBSD, Boston->Austin), smart 7B+ backbones can still get
         *    slightly lower NLL from a stale co-hyponym (`helpful=1`), so trigger retraction whenever
         *    (nll_adapt >= 4.5 nats) OR (stored slot_tok_id != incoming target_tok_id AND
         *    (nll_adapt >= tau_solved OR top1_pop >= dup_pop)). */
        int cohyp_fail = (cross_sess && exact_trig &&
                          (nll_adapt_q8 >= 1152 ||
                           (tok_mismatch && (nll_adapt_q8 >= ctx->tau_solved_q8 || top1_pop >= ctx->dup_pop)))) ? 1 : 0;
        int neural_fail = ((!helpful && (harm_q8 >= ctx->conflict_harm_q8 || nll_adapt_q8 >= 768)) ||
                           cohyp_fail) ? 1 : 0;
        int severe_fail = ((!helpful && (harm_q8 >= ctx->conflict_harm_q8 * 2 || nll_adapt_q8 >= 1152)) ||
                           cohyp_fail) ? 1 : 0;

        uint64_t vfeat = 0ULL;
        if (same_ent)                                         vfeat |= (1ULL << 0);
        if (exact_trig)                                       vfeat |= (1ULL << 2);
        if (top1_pop >= ctx->conflict_pop + 6)                vfeat |= (1ULL << 3);
        if (neural_fail)                                      vfeat |= (1ULL << 4);
        if (severe_fail)                                      vfeat |= (1ULL << 5);
        if (nll_base_q8 >= ctx->tau_write_q8)                 vfeat |= (1ULL << 6);
        if (valid_top && ctx->meta[top_id].utility < 0)       vfeat |= (1ULL << 7);
        if (cross_sess)                                       vfeat |= (1ULL << 8);
        if (n_ret > 0)                                        vfeat |= (1ULL << 9);

        int vvote = tm64_eval(&ctx->veto_tm, vfeat, NULL);
        if (vvote > 0) {
            if (same_ent) {
                adaptor_retract_slot(ctx, ent_old_slot);
                veto_fired = 1;
            }
            if (valid_top && exact_trig && neural_fail && nll_base_q8 >= ctx->tau_write_q8) {
                /* Retract contradicted slot(s) sharing this exact-trigger context (zero collateral damage) */
                int eff_th = (top1_pop >= ctx->conflict_pop) ? ctx->conflict_pop : top1_pop;
                for (int j = 0; j < n_ret; j++) {
                    uint32_t sid = ret_ids[j];
                    if (sid < ctx->n_slots && ctx->active_flags[sid]) {
                        int spop = ad_popcnt_1024(b_l, ctx->key_bin + ((size_t)sid << 4));
                        if (spop >= eff_th) {
                            adaptor_retract_slot(ctx, sid);
                            veto_fired = 1;
                        }
                    }
                }
            }
        }
    }
    if (veto_fired) out_flags |= AD_FB_VETO_FIRED;

    /* 2. GateTM Online 1-Bit Counterfactual Update (class-balanced; never over-slammed before positives arrive!) */
    if (ctx->learn_gate && n_ret > 0 && !veto_fired) {
        uint64_t neg_cap = (ctx->gate_pos_updates < 12ULL)
            ? (ctx->gate_pos_updates + 4ULL)
            : (3ULL * (ctx->gate_pos_updates + 4ULL));
        if (helpful) {
            /* Stronger reward for big NLL drops so rare factual hits balance routine negatives */
            int reps = (gain_q8 >= 512) ? 3 : ((gain_q8 >= 192) ? 2 : 1);
            for (int r = 0; r < reps; r++) {
                tm64_update(&ctx->gate_tm, ctx->last_gate_feat, +1, &ctx->rng);
                ctx->gate_pos_updates++;
            }
        } else if (harmful) {
            /* Punish false-positive harm on routine prose or weak/medium distractors (not novel exact-template writes) */
            if (nll_base_q8 < ctx->tau_write_q8 || top1_pop < ctx->gate_open_pop + 12) {
                int reps = (harm_q8 >= 128) ? 2 : 1;
                if (ctx->gate_neg_updates < neg_cap) {
                    for (int r = 0; r < reps && ctx->gate_neg_updates < neg_cap; r++) {
                        tm64_update(&ctx->gate_tm, ctx->last_gate_feat, -1, &ctx->rng);
                        ctx->gate_neg_updates++;
                    }
                }
            }
        } else if (nll_base_q8 < ctx->tau_write_q8 && ctx->last_beta_q4 > AD_BETA_SILENT_Q4) {
            /* Base Transformer already knew the answer -> gentle restraint nudge */
            uint64_t soft_cap = (ctx->gate_pos_updates < 12ULL)
                ? (ctx->gate_pos_updates + 3ULL)
                : (2ULL * (ctx->gate_pos_updates + 4ULL));
            if ((ad_rng_next(&ctx->rng) & 3ULL) == 0 && ctx->gate_neg_updates < soft_cap) {
                tm64_update(&ctx->gate_tm, ctx->last_gate_feat, -1, &ctx->rng);
                ctx->gate_neg_updates++;
            }
        }
    }

    /* 3. RouteTM Online Update (bit salience + cross-association TA clauses + slot utility) */
    if (ctx->learn_route && valid_top && !veto_fired) {
        const uint64_t *tk = ctx->key_bin + ((size_t)top_id << 4);
        uint32_t q_fold = ad_fold32(b_l);
        uint32_t c_fold = ad_fold32(tk);
        uint64_t rfeat = ((uint64_t)q_fold << 32) | (uint64_t)c_fold;

        if (helpful) {
            int step = (gain_q8 >= 256) ? 2 : 1;
            for (int w = 0; w < AD_WORDS_U64; w++) {
                uint64_t m = b_l[w] & tk[w];
                int base = w << 6;
                while (m) {
                    int tz = __builtin_ctzll(m);
                    int nw = (int)ctx->bit_w[base + tz] + step;
                    ctx->bit_w[base + tz] = (int8_t)ad_clamp32(nw, -6, 16);
                    m &= (m - 1ULL);
                }
            }
            tm64_update(&ctx->route_tm, rfeat, +1, &ctx->rng);

            /* Increment slot utility & consolidation maturity */
            int nu = (int)ctx->meta[top_id].utility + ((gain_q8 >= 256) ? 4 : 2);
            ctx->meta[top_id].utility = (int16_t)ad_clamp32(nu, -64, 256);
            if (ctx->meta[top_id].maturity < 65000U) ctx->meta[top_id].maturity++;
            if (ctx->meta[top_id].maturity >= 3U) {
                ctx->meta[top_id].flags |= AD_FLAG_CONSOL;
            }
        } else if (harmful) {
            for (int w = 0; w < AD_WORDS_U64; w++) {
                uint64_t m = b_l[w] & tk[w];
                int base = w << 6;
                while (m) {
                    int tz = __builtin_ctzll(m);
                    int nw = (int)ctx->bit_w[base + tz] - 1;
                    ctx->bit_w[base + tz] = (int8_t)ad_clamp32(nw, -6, 16);
                    m &= (m - 1ULL);
                }
            }
            tm64_update(&ctx->route_tm, rfeat, -1, &ctx->rng);

            /* Only penalize a slot's persistent utility on routine-prose false positives (nll_base < tau_write);
             * never blacklist a valid episodic slot just because a different novel entity shared its template! */
            if (nll_base_q8 < ctx->tau_write_q8) {
                int nu = (int)ctx->meta[top_id].utility - ((harm_q8 >= 192) ? 4 : 1);
                ctx->meta[top_id].utility = (int16_t)ad_clamp32(nu, -64, 256);
            }
        }
    }

    /* 4. WriteTM: Surprise-Gated Allocator Decision (dedup strictly guarded by tok_same!) */
    int exact_dup = (!veto_fired && valid_top && tok_same &&
                     top1_pop >= ctx->dup_pop && nll_adapt_q8 < ctx->tau_solved_q8) ? 1 : 0;
    uint64_t wfeat = 0ULL;
    if (nll_base_q8 >= ctx->tau_write_q8)           wfeat |= (1ULL << 0);
    if (nll_base_q8 >= ctx->tau_write_q8 + 256)     wfeat |= (1ULL << 1);
    if (nll_adapt_q8 >= ctx->tau_solved_q8)         wfeat |= (1ULL << 2);
    if (top1_pop < ctx->dup_pop || veto_fired)      wfeat |= (1ULL << 3);
    if (veto_fired)                                 wfeat |= (1ULL << 4);
    if (entity_hash != 0 || rel_hash != 0)          wfeat |= (1ULL << 5);
    if (nll_adapt_q8 < ctx->tau_solved_q8 && n_ret > 0) wfeat |= (1ULL << 6);
    if (exact_dup)                                  wfeat |= (1ULL << 7);

    int wvote = tm64_eval(&ctx->write_tm, wfeat, NULL);
    int should_write = 0;
    if (veto_fired && nll_base_q8 >= ctx->tau_write_q8) {
        should_write = 1;
    } else if (wvote > 0 && nll_base_q8 >= ctx->tau_write_q8 && nll_adapt_q8 >= ctx->tau_solved_q8) {
        if (exact_dup) {
            if (ctx->meta[top_id].maturity < 65000U) ctx->meta[top_id].maturity++;
            ctx->dedup_hits++;
        } else {
            should_write = 1;
        }
    }
    if (should_write) out_flags |= AD_FB_SHOULD_WRITE;
    return out_flags;
}

/* ---------- Allocate & Write New Slot (With Functional Veto Check + O(1) LSH Insert) ---------- */

uint32_t adaptor_write(
    void *ptr,
    const uint64_t b_l[AD_WORDS_U64],
    const uint8_t *kv_payload,
    uint32_t entity_hash,
    uint32_t rel_hash,
    int force_retract
) {
    if (!ptr || !b_l) return UINT32_MAX;
    AdaptCtx *ctx = (AdaptCtx *)ptr;

    /* Functional entity retraction on write if VetoTM is enabled */
    if ((ctx->veto_enabled || force_retract) && (entity_hash != 0 || rel_hash != 0)) {
        adaptor_retract_entity(ctx, entity_hash, rel_hash);
    }

    if (ctx->n_slots >= ctx->cap) {
        uint32_t next_cap = ctx->cap * 2U;
        if (ad_arena_grow(ctx, next_cap) != 0) return UINT32_MAX;
    }

    uint32_t sid = ctx->n_slots++;
    memcpy(ctx->key_bin + ((size_t)sid << 4), b_l, AD_WORDS_U64 * sizeof(uint64_t));
    ctx->active_flags[sid] = 1;
    ctx->meta[sid].entity_hash = entity_hash;
    ctx->meta[sid].rel_hash    = rel_hash;
    ctx->meta[sid].flags       = AD_FLAG_ACTIVE;
    ctx->meta[sid].utility     = 0;
    ctx->meta[sid].maturity    = 1;
    ctx->meta[sid].session_id  = ctx->session_id;
    if (ctx->episode_ids)  ctx->episode_ids[sid]  = ctx->episode_id;
    if (ctx->slot_tok_ids) ctx->slot_tok_ids[sid] = 0U;
    if (ctx->prov) {
        ctx->prov[sid].acl_mask  = ctx->write_acl_mask;
        ctx->prov[sid].tenant_id = ctx->write_tenant_id;
        ctx->prov[sid].doc_page  = ad_pack_doc_page(ctx->write_doc_id, ctx->write_page_num);
    }

    if (kv_payload && ctx->kv_bytes > 0) {
        memcpy(ctx->kv_slab + (size_t)sid * (size_t)ctx->kv_bytes, kv_payload, (size_t)ctx->kv_bytes);
    }
    if (entity_hash != 0 || rel_hash != 0) {
        ad_ent_ht_put(ctx, entity_hash, rel_hash, sid);
    }

    /* Maintain 2-level LSH index lazily once bank crosses lsh_threshold */
    if (ctx->lsh_threshold > 0) {
        if (ctx->lsh_built) {
            ad_lsh_insert_slot(ctx, sid, b_l);
        } else if (ctx->n_slots > ctx->lsh_threshold) {
            ad_lsh_rebuild(ctx);
        }
    }

    ctx->n_active++;
    ctx->writes_count++;
    return sid;
}

/* ---------- Stats & Binary Persistence (Magic "ADT1") ---------- */

void adaptor_stats(void *ptr, AdaptStats *out) {
    if (!ptr || !out) return;
    AdaptCtx *ctx = (AdaptCtx *)ptr;
    memset(out, 0, sizeof(*out));
    out->n_slots           = ctx->n_slots;
    out->n_active          = ctx->n_active;
    out->n_retracted       = ctx->n_retracted;
    out->capacity          = ctx->cap;
    out->kv_bytes_per_slot = ctx->kv_bytes;
    out->key_index_bytes   = (uint64_t)ctx->n_slots * (AD_WORDS_U64 * sizeof(uint64_t) + 1ULL);
    out->lsh_index_bytes   = ctx->lsh_built
        ? ((uint64_t)AD_LSH_TABLES * AD_LSH_BUCKETS * sizeof(int32_t) +
           (uint64_t)ctx->lsh_n_chunks * sizeof(LshChunk) +
           (uint64_t)ctx->cap * sizeof(uint16_t))
        : 0ULL;
    uint64_t prov_bytes    = ctx->prov ? ((uint64_t)ctx->n_slots * sizeof(AdaptProv)) : 0ULL;
    out->total_arena_bytes = (uint64_t)ctx->n_slots *
                             (AD_WORDS_U64 * sizeof(uint64_t) + 1ULL + sizeof(AdaptMeta) +
                              2ULL * sizeof(uint32_t) + (uint64_t)ctx->kv_bytes) +
                             prov_bytes + out->lsh_index_bytes;
    out->queries           = ctx->queries;
    out->total_query_ns    = ctx->total_query_ns;
    out->last_query_ns     = ctx->last_query_ns;
    out->gate_open_count   = ctx->gate_open_count;
    out->gate_close_count  = ctx->gate_close_count;
    out->helpful_count     = ctx->helpful_count;
    out->harmful_count     = ctx->harmful_count;
    out->neutral_count     = ctx->neutral_count;
    out->writes_count      = ctx->writes_count;
    out->dedup_hits        = ctx->dedup_hits;
    out->vetoes_count      = ctx->vetoes_count;
    out->last_gate_vote    = ctx->last_gate_vote;
    out->last_beta_q4      = ctx->last_beta_q4;
    out->last_candidates_scanned = ctx->last_candidates_scanned;
    out->lsh_active        = (ctx->lsh_threshold > 0 && ctx->n_slots > ctx->lsh_threshold && ctx->lsh_built) ? 1U : 0U;
    out->lsh_threshold     = ctx->lsh_threshold;
}

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_slots;
    uint32_t n_active;
    uint32_t n_retracted;
    uint32_t kv_bytes;
    uint16_t session_id;
    uint16_t pad;
    uint64_t rng;
} AdaptSnapHdr;

typedef struct {
    uint32_t episode_id;
    int32_t  episode_isolate;
    uint64_t gate_pos_updates;
    uint64_t gate_neg_updates;
} AdaptSnapV2Ext;

typedef struct {
    int32_t  gate_open_pop;
    int32_t  gate_peak_floor;
    int32_t  min_pop;
} AdaptSnapV3Ext;

int adaptor_save(void *ptr, const char *path) {
    if (!ptr || !path) return -1;
    AdaptCtx *ctx = (AdaptCtx *)ptr;
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    AdaptSnapHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic       = AD_SNAP_MAGIC;
    hdr.version     = 4;
    hdr.n_slots     = ctx->n_slots;
    hdr.n_active    = ctx->n_active;
    hdr.n_retracted = ctx->n_retracted;
    hdr.kv_bytes    = ctx->kv_bytes;
    hdr.session_id  = ctx->session_id;
    hdr.rng         = ctx->rng;

    int ok = 1;
    if (fwrite(&hdr, sizeof(hdr), 1, fp) != 1) ok = 0;
    if (ok && fwrite(&ctx->gate_tm,  sizeof(TM64), 1, fp) != 1) ok = 0;
    if (ok && fwrite(&ctx->route_tm, sizeof(TM64), 1, fp) != 1) ok = 0;
    if (ok && fwrite(&ctx->write_tm, sizeof(TM64), 1, fp) != 1) ok = 0;
    if (ok && fwrite(&ctx->veto_tm,  sizeof(TM64), 1, fp) != 1) ok = 0;
    if (ok && fwrite(ctx->bit_w, sizeof(ctx->bit_w), 1, fp) != 1) ok = 0;
    if (ok && ctx->n_slots > 0) {
        if (fwrite(ctx->key_bin, AD_WORDS_U64 * sizeof(uint64_t), ctx->n_slots, fp) != ctx->n_slots) ok = 0;
        if (ok && fwrite(ctx->active_flags, 1, ctx->n_slots, fp) != ctx->n_slots) ok = 0;
        if (ok && fwrite(ctx->meta, sizeof(AdaptMeta), ctx->n_slots, fp) != ctx->n_slots) ok = 0;
        if (ok && ctx->kv_bytes > 0 &&
            fwrite(ctx->kv_slab, ctx->kv_bytes, ctx->n_slots, fp) != ctx->n_slots) ok = 0;
    }
    /* ADT1 v2 extension: episode_id isolation & GateTM update counters */
    AdaptSnapV2Ext v2;
    memset(&v2, 0, sizeof(v2));
    v2.episode_id       = ctx->episode_id;
    v2.episode_isolate  = ctx->episode_isolate;
    v2.gate_pos_updates = ctx->gate_pos_updates;
    v2.gate_neg_updates = ctx->gate_neg_updates;
    if (ok && fwrite(&v2, sizeof(v2), 1, fp) != 1) ok = 0;
    if (ok && ctx->n_slots > 0) {
        if (fwrite(ctx->episode_ids, sizeof(uint32_t), ctx->n_slots, fp) != ctx->n_slots) ok = 0;
        if (ok && fwrite(ctx->slot_tok_ids, sizeof(uint32_t), ctx->n_slots, fp) != ctx->n_slots) ok = 0;
    }
    /* ADT1 v3 extension: calibrated GateTM floors & min_pop */
    AdaptSnapV3Ext v3;
    memset(&v3, 0, sizeof(v3));
    v3.gate_open_pop   = ctx->gate_open_pop;
    v3.gate_peak_floor = ctx->gate_peak_floor;
    v3.min_pop         = ctx->min_pop;
    if (ok && fwrite(&v3, sizeof(v3), 1, fp) != 1) ok = 0;
    /* ADT1 v4 extension: optional ACL/multi-tenant/doc provenance array */
    uint32_t has_prov = (ctx->prov != NULL) ? 1U : 0U;
    if (ok && fwrite(&has_prov, sizeof(uint32_t), 1, fp) != 1) ok = 0;
    if (ok && has_prov && ctx->n_slots > 0) {
        if (fwrite(ctx->prov, sizeof(AdaptProv), ctx->n_slots, fp) != ctx->n_slots) ok = 0;
    }
    fclose(fp);
    return ok ? 0 : -1;
}

int adaptor_load(void *ptr, const char *path) {
    if (!ptr || !path) return -1;
    AdaptCtx *ctx = (AdaptCtx *)ptr;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    AdaptSnapHdr hdr;
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1 || hdr.magic != AD_SNAP_MAGIC || hdr.kv_bytes != ctx->kv_bytes) {
        fclose(fp);
        return -1;
    }
    if (hdr.n_slots > ctx->cap) {
        uint32_t ncap = ctx->cap;
        while (ncap < hdr.n_slots) ncap *= 2U;
        if (ad_arena_grow(ctx, ncap) != 0) { fclose(fp); return -1; }
    }
    int ok = 1;
    if (fread(&ctx->gate_tm,  sizeof(TM64), 1, fp) != 1) ok = 0;
    if (ok && fread(&ctx->route_tm, sizeof(TM64), 1, fp) != 1) ok = 0;
    if (ok && fread(&ctx->write_tm, sizeof(TM64), 1, fp) != 1) ok = 0;
    if (ok && fread(&ctx->veto_tm,  sizeof(TM64), 1, fp) != 1) ok = 0;
    if (ok && fread(ctx->bit_w, sizeof(ctx->bit_w), 1, fp) != 1) ok = 0;
    if (ok && hdr.n_slots > 0) {
        if (fread(ctx->key_bin, AD_WORDS_U64 * sizeof(uint64_t), hdr.n_slots, fp) != hdr.n_slots) ok = 0;
        if (ok && fread(ctx->active_flags, 1, hdr.n_slots, fp) != hdr.n_slots) ok = 0;
        if (ok && fread(ctx->meta, sizeof(AdaptMeta), hdr.n_slots, fp) != hdr.n_slots) ok = 0;
        if (ok && ctx->kv_bytes > 0 &&
            fread(ctx->kv_slab, ctx->kv_bytes, hdr.n_slots, fp) != hdr.n_slots) ok = 0;
    }
    if (ok && hdr.version >= 2U) {
        AdaptSnapV2Ext v2;
        if (fread(&v2, sizeof(v2), 1, fp) != 1) ok = 0;
        if (ok) {
            ctx->episode_id       = v2.episode_id;
            ctx->episode_isolate  = v2.episode_isolate;
            ctx->gate_pos_updates = v2.gate_pos_updates;
            ctx->gate_neg_updates = v2.gate_neg_updates;
        }
        if (ok && hdr.n_slots > 0) {
            if (fread(ctx->episode_ids, sizeof(uint32_t), hdr.n_slots, fp) != hdr.n_slots) ok = 0;
            if (ok && fread(ctx->slot_tok_ids, sizeof(uint32_t), hdr.n_slots, fp) != hdr.n_slots) ok = 0;
        }
        if (ok && hdr.version >= 3U) {
            AdaptSnapV3Ext v3;
            if (fread(&v3, sizeof(v3), 1, fp) != 1) ok = 0;
            if (ok) {
                if (v3.gate_open_pop > 0)   ctx->gate_open_pop   = ad_clamp32(v3.gate_open_pop, 16, 48);
                if (v3.gate_peak_floor > 0) ctx->gate_peak_floor = ad_clamp32(v3.gate_peak_floor, 6, 24);
                if (v3.min_pop > 0)         ctx->min_pop         = ad_clamp32(v3.min_pop, 1, 64);
            }
        }
        if (ok && hdr.version >= 4U) {
            uint32_t has_prov = 0U;
            if (fread(&has_prov, sizeof(uint32_t), 1, fp) != 1) ok = 0;
            if (ok && has_prov) {
                if (ad_ensure_prov(ctx) != 0) ok = 0;
                if (ok && hdr.n_slots > 0) {
                    if (fread(ctx->prov, sizeof(AdaptProv), hdr.n_slots, fp) != hdr.n_slots) ok = 0;
                }
            }
        }
    } else if (ok && hdr.n_slots > 0) {
        memset(ctx->episode_ids, 0, (size_t)hdr.n_slots * sizeof(uint32_t));
        memset(ctx->slot_tok_ids, 0, (size_t)hdr.n_slots * sizeof(uint32_t));
    }
    fclose(fp);
    if (!ok) return -1;

    ctx->n_slots     = hdr.n_slots;
    ctx->n_active    = hdr.n_active;
    ctx->n_retracted = hdr.n_retracted;
    ctx->session_id  = hdr.session_id;
    ctx->rng         = hdr.rng;
    ctx->lsh_built   = 0;

    /* Rebuild entity hash table from active slots */
    memset(ctx->ent_ht, 0, (size_t)ctx->ent_ht_cap * sizeof(EntHTEntry));
    ctx->ent_ht_used = 0;
    for (uint32_t i = 0; i < ctx->n_slots; i++) {
        if (ctx->active_flags[i] && (ctx->meta[i].entity_hash != 0 || ctx->meta[i].rel_hash != 0)) {
            ad_ent_ht_put(ctx, ctx->meta[i].entity_hash, ctx->meta[i].rel_hash, i);
        }
    }
    return 0;
}

/* ---------- Standalone CLI Benchmark (K4 Cold-RAM Indefinite Growth + LSH Recall Audit) ---------- */

#ifdef ADAPTOR_CLI

static void gen_sparse64(uint64_t out[AD_WORDS_U64], uint64_t *rng) {
    memset(out, 0, AD_WORDS_U64 * sizeof(uint64_t));
    int set = 0;
    while (set < AD_K_ACTIVE) {
        uint32_t bit = (uint32_t)(ad_rng_next(rng) & 1023U);
        uint64_t mask = 1ULL << (bit & 63U);
        if (!(out[bit >> 6] & mask)) {
            out[bit >> 6] |= mask;
            set++;
        }
    }
}

static void gen_noisy_copy(uint64_t out[AD_WORDS_U64], const uint64_t src[AD_WORDS_U64],
                           int keep_bits, uint64_t *rng) {
    uint16_t bits[AD_K_ACTIVE];
    int nb = ad_extract_bits(src, bits);
    if (keep_bits > nb) keep_bits = nb;
    /* Shuffle bits and keep first keep_bits */
    for (int i = nb - 1; i > 0; i--) {
        int j = (int)(ad_rng_next(rng) % (uint64_t)(i + 1));
        uint16_t tmp = bits[i];
        bits[i] = bits[j];
        bits[j] = tmp;
    }
    memset(out, 0, AD_WORDS_U64 * sizeof(uint64_t));
    for (int i = 0; i < keep_bits; i++) {
        out[bits[i] >> 6] |= (1ULL << (bits[i] & 63U));
    }
    int cur = keep_bits;
    while (cur < AD_K_ACTIVE) {
        uint32_t b = (uint32_t)(ad_rng_next(rng) & 1023U);
        uint64_t m = 1ULL << (b & 63U);
        if (!(out[b >> 6] & m) && !(src[b >> 6] & m)) {
            out[b >> 6] |= m;
            cur++;
        }
    }
}

int main(int argc, char **argv) {
    uint32_t kv_bytes = 520; /* 2 tapped layers x (128B K + 128B V + 4B scales) */
    int top_k = 12;
    uint32_t max_slots = 1000000U;
    uint32_t lsh_th = AD_LSH_DEFAULT_TH;
    int recall_audit = 1;
    int acl_audit = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--kv-bytes") == 0 && i + 1 < argc) kv_bytes = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-slots") == 0 && i + 1 < argc) max_slots = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--lsh-th") == 0 && i + 1 < argc) lsh_th = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--lsh") == 0 && i + 1 < argc) lsh_th = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--recall-audit") == 0 && i + 1 < argc) recall_audit = atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-recall") == 0) recall_audit = 0;
        else if (strcmp(argv[i], "--acl-audit") == 0 && i + 1 < argc) acl_audit = atoi(argv[++i]);
    }

    printf("==================================================================================\n");
    printf("  Adaptor-TM K4 Cold-RAM Scaling Bench (0-FP C99, kv_bytes=%u, top_k=%d, lsh_th=%u, acl=%d)\n",
           kv_bytes, top_k, lsh_th, acl_audit);
    printf("==================================================================================\n");

    const uint32_t tiers[] = { 1000U, 10000U, 100000U, 1000000U, 5000000U };
    int n_tiers = 5;
    void *ctx = adaptor_create(kv_bytes, 1024U, 0xA11CE5EEDULL);
    if (!ctx) return 1;
    adaptor_set_lsh(ctx, lsh_th);

    uint64_t rng = 0x123456789ABCDEF0ULL;
    uint64_t key[AD_WORDS_U64];
    uint8_t *dummy_kv = (uint8_t *)calloc(1, kv_bytes ? kv_bytes : 1);
    uint8_t *out_kv   = (uint8_t *)calloc((size_t)top_k, kv_bytes ? kv_bytes : 1);
    uint32_t out_ids[AD_MAX_TOPK];
    int32_t  out_scores[AD_MAX_TOPK];
    int16_t  out_delta[AD_MAX_TOPK];
    int16_t  beta_q4 = 0;
    int32_t  top1_pop = 0;

    /* Plant 64 needle keys across the bank so we can measure BOTH speed AND noisy recall */
    uint64_t needles[64][AD_WORDS_U64];
    for (int j = 0; j < 64; j++) gen_sparse64(needles[j], &rng);

    uint32_t cur = 0;
    uint64_t sink = 0;
    for (int ti = 0; ti < n_tiers; ti++) {
        uint32_t target = tiers[ti];
        if (target > max_slots) break;

        uint64_t tw0 = ad_now_ns();
        while (cur < target) {
            if (cur < 64U) {
                memcpy(key, needles[cur], sizeof(key));
            } else {
                gen_sparse64(key, &rng);
            }
            if (acl_audit) {
                uint32_t tid = 1U + (cur & 3U);
                uint64_t am  = ((cur & 15U) < 4U) ? 0ULL : (1ULL << ((cur >> 2) & 3U));
                adaptor_set_write_provenance(ctx, tid, am, 1U + (cur >> 4), 1U + (cur & 15U));
            }
            dummy_kv[0] = (uint8_t)(cur & 0xFFU);
            adaptor_write(ctx, key, dummy_kv, 0, 0, 0);
            cur++;
        }
        uint64_t tw_ms = (ad_now_ns() - tw0) / 1000000ULL;

        int n_q = (target >= 1000000U) ? 80 : ((target >= 100000U) ? 200 : 1000);
        if (acl_audit) adaptor_set_query_acl(ctx, 1U, ~0ULL, 0);
        for (int q = 0; q < 8; q++) {
            int nr = adaptor_query(ctx, needles[q & 63], top_k, out_ids, out_scores, out_delta, out_kv, &beta_q4, &top1_pop);
            sink += (uint64_t)nr + (uint64_t)out_kv[0];
        }

        uint64_t tq0 = ad_now_ns();
        for (int q = 0; q < n_q; q++) {
            int nr = adaptor_query(ctx, needles[q & 63], top_k, out_ids, out_scores, out_delta, out_kv, &beta_q4, &top1_pop);
            sink += (uint64_t)nr + (uint64_t)out_ids[0] + (uint64_t)out_kv[0] + (uint64_t)(uint16_t)beta_q4;
        }
        uint64_t tq_ns = ad_now_ns() - tq0;
        uint64_t us_x10 = (tq_ns / (uint64_t)n_q) / 100ULL;

        AdaptStats st;
        adaptor_stats(ctx, &st);
        uint64_t lsh_mib   = st.lsh_index_bytes / (1024ULL * 1024ULL);
        uint64_t total_mib = st.total_arena_bytes / (1024ULL * 1024ULL);

        printf("slots=%7u | mode=%-4s | scan=%7llu | lsh=%3llu MiB | total=%4llu MiB | "
               "query=%5llu.%llu us/step | top1=%2d | fill=%llums\n",
               target,
               st.lsh_active ? "LSH" : "SCAN",
               (unsigned long long)st.last_candidates_scanned,
               (unsigned long long)lsh_mib,
               (unsigned long long)total_mib,
               (unsigned long long)(us_x10 / 10ULL),
               (unsigned long long)(us_x10 % 10ULL),
               top1_pop,
               (unsigned long long)tw_ms);
    }

    if (acl_audit && cur >= 1000U) {
        printf("\n--- Hard 0-FP Multi-Tenant & Role-ACL Security Audit at %u slots ---\n", cur);
        int auth_hits = 0, role_leaks = 0, role_tested = 0, tenant_leaks = 0;
        uint64_t tq0 = ad_now_ns();
        for (uint32_t nid = 0; nid < 64U; nid++) {
            uint32_t tid = 1U + (nid & 3U);
            uint64_t am  = ((nid & 15U) < 4U) ? 0ULL : (1ULL << ((nid >> 2) & 3U));
            /* 1. Authorized caller (exact tenant + role) */
            adaptor_set_query_acl(ctx, tid, am, 1);
            int nr = adaptor_query(ctx, needles[nid], top_k, out_ids, out_scores, out_delta, out_kv, &beta_q4, &top1_pop);
            if (nr > 0 && out_ids[0] == nid) auth_hits++;
            /* 2. Unauthorized role caller (same tenant, public role 0ULL) */
            if (am != 0ULL) {
                role_tested++;
                adaptor_set_query_acl(ctx, tid, 0ULL, 1);
                nr = adaptor_query(ctx, needles[nid], top_k, out_ids, out_scores, out_delta, out_kv, &beta_q4, &top1_pop);
                for (int j = 0; j < nr; j++) {
                    if (out_ids[j] == nid) { role_leaks++; break; }
                }
            }
            /* 3. Cross-tenant caller (wrong tenant, full ~0ULL admin roles!) */
            uint32_t wrong_tid = 1U + ((tid) & 3U);
            adaptor_set_query_acl(ctx, wrong_tid, ~0ULL, 1);
            nr = adaptor_query(ctx, needles[nid], top_k, out_ids, out_scores, out_delta, out_kv, &beta_q4, &top1_pop);
            for (int j = 0; j < nr; j++) {
                if (out_ids[j] == nid) { tenant_leaks++; break; }
            }
        }
        uint64_t tot_q = 64ULL + (uint64_t)role_tested + 64ULL;
        uint64_t us_x10 = ((ad_now_ns() - tq0) / tot_q) / 100ULL;
        printf("  Authorized Recall@1=%d/64 | Unauth-Role Leaks=%d/%d | Cross-Tenant Leaks=%d/64 | avg_query=%llu.%llu us\n",
               auth_hits, role_leaks, role_tested, tenant_leaks,
               (unsigned long long)(us_x10 / 10ULL), (unsigned long long)(us_x10 % 10ULL));
        adaptor_set_query_acl(ctx, 0U, ~0ULL, 0);
    }

    if (recall_audit && cur >= 100000U) {
        printf("\n--- Noisy-Needle Recall Audit at %u slots (64 needles x 2 trials = 128 queries/level) ---\n", cur);
        const int ovs[] = { 64, 48, 40, 32 };
        for (int oi = 0; oi < 4; oi++) {
            int keep = ovs[oi];
            int hit1 = 0, hitk = 0;
            uint64_t tq0 = ad_now_ns();
            uint64_t scan_sum = 0;
            for (int tr = 0; tr < 128; tr++) {
                uint32_t nid = (uint32_t)(tr & 63);
                uint64_t qk[AD_WORDS_U64];
                gen_noisy_copy(qk, needles[nid], keep, &rng);
                int nr = adaptor_query(ctx, qk, top_k, out_ids, out_scores, out_delta, out_kv, &beta_q4, &top1_pop);
                AdaptStats st;
                adaptor_stats(ctx, &st);
                scan_sum += st.last_candidates_scanned;
                if (nr > 0 && out_ids[0] == nid) hit1++;
                for (int j = 0; j < nr; j++) {
                    if (out_ids[j] == nid) { hitk++; break; }
                }
            }
            uint64_t us_x10 = ((ad_now_ns() - tq0) / 128ULL) / 100ULL;
            printf("  overlap=%2d/64 | Recall@1=%3d/128 | Recall@%d=%3d/128 | avg_scan=%6llu | avg_query=%5llu.%llu us\n",
                   keep, hit1, top_k, hitk,
                   (unsigned long long)(scan_sum / 128ULL),
                   (unsigned long long)(us_x10 / 10ULL),
                   (unsigned long long)(us_x10 % 10ULL));
        }
    }

    printf("Done (sink=%llu)\n", (unsigned long long)sink);
    free(dummy_kv);
    free(out_kv);
    adaptor_destroy(ctx);
    return 0;
}

#endif /* ADAPTOR_CLI */
