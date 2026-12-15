/*
 * v28_stream_prefilter.c
 *
 * Multi-Core Pure-Integer Streaming Count-Min Sketch + Exact Verification Pre-Filter (`v28`):
 *   Replaces memory-exploding `np.unique` clause discovery (which peaks >100 GB RAM on 1 GB+
 *   corpora) with a 2-pass bounded-RAM streaming front-end:
 *     Pass 1: Parallel d=4 saturating uint16 Count-Min Sketch (configurable 128 MB .. 4 GB RAM).
 *             Mathematically guaranteed ZERO false negatives (cms_est(k) >= true_count(k)).
 *     Pass 2: Parallel 64-shard exact open-addressed hash table counting ONLY keys passing
 *             `cms_est(k) >= tier_min_cnt[tier]` (~98% hapax keys filtered in O(1)!).
 *             Mathematically guaranteed ZERO false positives (exact true counts verified!).
 *     Pass 3: Parallel O(1) open-addressed clause ID mapper for streaming GPU training shards.
 *
 * Audit target: 0 floating-point instructions under
 *   `gcc -O3 -march=native -fopenmp -Wall -Wextra -Werror -shared -fPIC`.
 */

#include "v28_integer_math.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>

#define CMS_ROWS     4
#define HT_SHARDS    64
#define FLUSH_BUF_N  2048

/* -------------------------------------------------------------------------
 * 1. Saturating uint16 Count-Min Sketch (d = 4 independent splitmix64 rows)
 * ------------------------------------------------------------------------- */
typedef struct {
    int32_t   log2_w;
    uint64_t  mask;
    uint16_t *rows[CMS_ROWS];
} V28CMS;

static inline uint64_t cms_hash(uint64_t k, int r) {
    static const uint64_t SALTS[CMS_ROWS] = {
        0x9e3779b97f4a7c15ULL,
        0xbf58476d1ce4e5b9ULL,
        0x94d049bb133111ebULL,
        0xd6e8feb86659fd93ULL
    };
    return v28_splitmix64(k ^ SALTS[r]);
}

static int cms_init(V28CMS *cms, int32_t log2_w) {
    if (log2_w < 16) log2_w = 16;
    if (log2_w > 29) log2_w = 29;
    cms->log2_w = log2_w;
    uint64_t W = 1ULL << (uint32_t)log2_w;
    cms->mask = W - 1ULL;
    for (int r = 0; r < CMS_ROWS; r++) {
        cms->rows[r] = (uint16_t *)calloc((size_t)W, sizeof(uint16_t));
        if (!cms->rows[r]) {
            for (int k = 0; k < r; k++) free(cms->rows[k]);
            return -1;
        }
    }
    return 0;
}

static void cms_free(V28CMS *cms) {
    for (int r = 0; r < CMS_ROWS; r++) {
        free(cms->rows[r]);
        cms->rows[r] = NULL;
    }
}

static inline void cms_add_atomic(V28CMS *cms, uint64_t key) {
    uint64_t mask = cms->mask;
    for (int r = 0; r < CMS_ROWS; r++) {
        uint64_t idx = cms_hash(key, r) & mask;
        uint16_t cur = __atomic_load_n(&cms->rows[r][idx], __ATOMIC_RELAXED);
        if (cur < 65000u) {
            __atomic_fetch_add(&cms->rows[r][idx], (uint16_t)1u, __ATOMIC_RELAXED);
        }
    }
}

static inline uint32_t cms_query(const V28CMS *cms, uint64_t key) {
    uint64_t mask = cms->mask;
    uint32_t mn = 65535u;
    for (int r = 0; r < CMS_ROWS; r++) {
        uint64_t idx = cms_hash(key, r) & mask;
        uint32_t v = (uint32_t)cms->rows[r][idx];
        if (v < mn) mn = v;
    }
    return mn;
}

/* -------------------------------------------------------------------------
 * 2. Exact Auto-Resizing Open-Addressed Shard Hash Table (0 False Positives)
 * ------------------------------------------------------------------------- */
typedef struct {
    uint64_t key;
    uint32_t cnt;
} KeyCnt;

typedef struct {
    uint64_t   cap;
    uint64_t   mask;
    uint64_t   size;
    uint64_t  *keys;
    uint32_t  *cnts;
    omp_lock_t lock;
} ExactShardHT;

static int shard_ht_init(ExactShardHT *ht, uint64_t init_cap) {
    uint64_t cap = 1024ULL;
    while (cap < init_cap) cap <<= 1;
    ht->cap = cap;
    ht->mask = cap - 1ULL;
    ht->size = 0ULL;
    ht->keys = (uint64_t *)calloc((size_t)cap, sizeof(uint64_t));
    ht->cnts = (uint32_t *)calloc((size_t)cap, sizeof(uint32_t));
    omp_init_lock(&ht->lock);
    return (ht->keys && ht->cnts) ? 0 : -1;
}

static void shard_ht_free(ExactShardHT *ht) {
    free(ht->keys);
    free(ht->cnts);
    omp_destroy_lock(&ht->lock);
}

static void shard_ht_grow(ExactShardHT *ht) {
    uint64_t ncap = ht->cap << 1;
    uint64_t nmask = ncap - 1ULL;
    uint64_t *nkeys = (uint64_t *)calloc((size_t)ncap, sizeof(uint64_t));
    uint32_t *ncnts = (uint32_t *)calloc((size_t)ncap, sizeof(uint32_t));
    for (uint64_t i = 0; i < ht->cap; i++) {
        uint64_t k = ht->keys[i];
        if (k == 0ULL) continue;
        uint64_t slot = v28_splitmix64(k) & nmask;
        while (nkeys[slot] != 0ULL) slot = (slot + 1ULL) & nmask;
        nkeys[slot] = k;
        ncnts[slot] = ht->cnts[i];
    }
    free(ht->keys);
    free(ht->cnts);
    ht->keys = nkeys;
    ht->cnts = ncnts;
    ht->cap = ncap;
    ht->mask = nmask;
}

static inline void shard_ht_inc(ExactShardHT *ht, uint64_t key) {
    if ((ht->size * 10ULL) >= (ht->cap * 6ULL)) {
        shard_ht_grow(ht);
    }
    uint64_t slot = v28_splitmix64(key) & ht->mask;
    while (1) {
        uint64_t k = ht->keys[slot];
        if (k == key) {
            if (ht->cnts[slot] < 0xFFFFFFFFu) ht->cnts[slot]++;
            return;
        }
        if (k == 0ULL) {
            ht->keys[slot] = key;
            ht->cnts[slot] = 1u;
            ht->size++;
            return;
        }
        slot = (slot + 1ULL) & ht->mask;
    }
}

static int cmp_keycnt_desc(const void *a, const void *b) {
    const KeyCnt *ka = (const KeyCnt *)a;
    const KeyCnt *kb = (const KeyCnt *)b;
    if (ka->cnt != kb->cnt) return (kb->cnt > ka->cnt) ? 1 : -1;
    if (ka->key != kb->key) return (ka->key < kb->key) ? -1 : 1;
    return 0;
}

static int cmp_keycnt_key_asc(const void *a, const void *b) {
    const KeyCnt *ka = (const KeyCnt *)a;
    const KeyCnt *kb = (const KeyCnt *)b;
    if (ka->key != kb->key) return (ka->key < kb->key) ? -1 : 1;
    return 0;
}

/* -------------------------------------------------------------------------
 * 3. STREAMING 2-PASS EXACT CLAUSE DISCOVERY (STAGE 1 OR STAGE 2)
 *    mode = 1 -> Stage 1 (14 tiers), mode = 2 -> Stage 2 (9 tiers, Mc > 1 only)
 *    Returns exact count `n_out` written to `out_keys[0..n_out-1]` (sorted asc)
 *    and `out_hits[0..n_out-1]`, plus diagnostic counters in `out_stats[4]`:
 *      [0] total_emitted_keys, [1] cms_survivor_occurrences,
 *      [2] cms_unique_candidates, [3] elapsed_ms.
 * ------------------------------------------------------------------------- */
int64_t v28_stream_discover_clauses_c(
    int32_t         mode,           /* 1 = Stage-1 (14 tiers), 2 = Stage-2 (9 tiers) */
    int64_t         N,
    const uint16_t *ids,
    const uint8_t  *cls_tok,
    const uint8_t  *pos_tok,
    const uint8_t  *toptop,
    const uint16_t *cls_sizes,      /* [256] needed when mode == 2 */
    int32_t         cms_log2_w,     /* e.g. 24 = 128 MB, 26 = 512 MB, 27 = 1 GB, 28 = 2 GB */
    const int32_t  *tier_min_cnt,   /* [16] indexed by tier ID 1..14 (or 1..9) */
    const int32_t  *tier_max_keep,  /* [16] indexed by tier ID 1..14 (or 1..9) */
    int64_t         max_out_keys,
    uint64_t       *out_keys,
    int64_t        *out_hits,
    uint64_t       *out_stats       /* [4] optional diagnostics */
) {
    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    V28CMS cms;
    if (cms_init(&cms, cms_log2_w) != 0) return -1;

    uint64_t total_emitted = 0ULL;

    /* --- PASS 1: Parallel Streaming Count-Min Sketch (ZERO false negatives!) --- */
    #pragma omp parallel reduction(+:total_emitted)
    {
        uint64_t kbuf[16];
        #pragma omp for schedule(static, 65536)
        for (int64_t idx = 1; idx < N; idx++) {
            if (mode == 1) {
                int32_t nk = v28_emit_stage1_keys(idx, ids, cls_tok, pos_tok, toptop, kbuf);
                for (int32_t i = 0; i < nk; i++) cms_add_atomic(&cms, kbuf[i]);
                total_emitted += (uint64_t)nk;
            } else {
                uint8_t yc = cls_tok[ids[idx]];
                if (cls_sizes[yc] <= 1u) continue;
                int32_t nk = v28_emit_stage2_base_keys(idx, ids, cls_tok, pos_tok, toptop, kbuf);
                for (int32_t i = 0; i < nk; i++) cms_add_atomic(&cms, kbuf[i] | (uint64_t)yc);
                total_emitted += (uint64_t)nk;
            }
        }
    }

    /* --- PASS 2: Parallel 64-Shard Exact Counting of CMS Survivors (ZERO false positives!) --- */
    ExactShardHT shards[HT_SHARDS];
    for (int s = 0; s < HT_SHARDS; s++) {
        if (shard_ht_init(&shards[s], 4096ULL) != 0) {
            for (int k = 0; k < s; k++) shard_ht_free(&shards[k]);
            cms_free(&cms);
            return -2;
        }
    }

    uint64_t cms_survivors = 0ULL;
    #pragma omp parallel reduction(+:cms_survivors)
    {
        uint64_t kbuf[16];
        /* Thread-local batched shard queues to minimize lock acquisitions */
        uint64_t *q_keys = (uint64_t *)malloc((size_t)(HT_SHARDS * FLUSH_BUF_N) * sizeof(uint64_t));
        int32_t   q_cnt[HT_SHARDS];
        memset(q_cnt, 0, sizeof(q_cnt));

        #pragma omp for schedule(static, 32768)
        for (int64_t idx = 1; idx < N; idx++) {
            int32_t nk = 0;
            uint64_t yc = 0ULL;
            if (mode == 1) {
                nk = v28_emit_stage1_keys(idx, ids, cls_tok, pos_tok, toptop, kbuf);
            } else {
                yc = (uint64_t)cls_tok[ids[idx]];
                if (cls_sizes[yc] <= 1u) continue;
                nk = v28_emit_stage2_base_keys(idx, ids, cls_tok, pos_tok, toptop, kbuf);
                for (int32_t i = 0; i < nk; i++) kbuf[i] |= yc;
            }
            for (int32_t i = 0; i < nk; i++) {
                uint64_t key = kbuf[i];
                uint32_t tr = (uint32_t)(key >> 56);
                uint32_t min_c = (uint32_t)tier_min_cnt[tr];
                if (min_c <= 1u || cms_query(&cms, key) >= min_c) {
                    cms_survivors++;
                    int32_t sh = (int32_t)(v28_splitmix64(key) & (HT_SHARDS - 1));
                    int32_t pos = q_cnt[sh]++;
                    q_keys[(size_t)sh * FLUSH_BUF_N + (size_t)pos] = key;
                    if (q_cnt[sh] == FLUSH_BUF_N) {
                        omp_set_lock(&shards[sh].lock);
                        const uint64_t *src = q_keys + (size_t)sh * FLUSH_BUF_N;
                        for (int32_t u = 0; u < FLUSH_BUF_N; u++) shard_ht_inc(&shards[sh], src[u]);
                        omp_unset_lock(&shards[sh].lock);
                        q_cnt[sh] = 0;
                    }
                }
            }
        }
        /* Flush remaining thread-local queues */
        for (int32_t sh = 0; sh < HT_SHARDS; sh++) {
            int32_t cnt = q_cnt[sh];
            if (cnt > 0) {
                omp_set_lock(&shards[sh].lock);
                const uint64_t *src = q_keys + (size_t)sh * FLUSH_BUF_N;
                for (int32_t u = 0; u < cnt; u++) shard_ht_inc(&shards[sh], src[u]);
                omp_unset_lock(&shards[sh].lock);
            }
        }
        free(q_keys);
    }

    cms_free(&cms);

    /* --- PASS 2B: Exact Per-Tier Filter (`exact_cnt >= min_cnt`) + Top-`max_keep` + Global Sort --- */
    int32_t n_tiers = (mode == 1) ? V28_S1_TIERS : V28_S2_TIERS;
    uint64_t tier_n[16];
    memset(tier_n, 0, sizeof(tier_n));
    uint64_t total_cand = 0ULL;

    for (int s = 0; s < HT_SHARDS; s++) {
        total_cand += shards[s].size;
        for (uint64_t i = 0; i < shards[s].cap; i++) {
            uint64_t k = shards[s].keys[i];
            if (k == 0ULL) continue;
            uint32_t tr = (uint32_t)(k >> 56);
            if (tr >= 1u && tr <= (uint32_t)n_tiers && shards[s].cnts[i] >= (uint32_t)tier_min_cnt[tr]) {
                tier_n[tr]++;
            }
        }
    }

    KeyCnt *tier_arr[16];
    uint64_t tier_pos[16];
    memset(tier_arr, 0, sizeof(tier_arr));
    memset(tier_pos, 0, sizeof(tier_pos));
    for (int32_t tr = 1; tr <= n_tiers; tr++) {
        if (tier_n[tr] > 0ULL) {
            tier_arr[tr] = (KeyCnt *)malloc((size_t)tier_n[tr] * sizeof(KeyCnt));
        }
    }
    for (int s = 0; s < HT_SHARDS; s++) {
        for (uint64_t i = 0; i < shards[s].cap; i++) {
            uint64_t k = shards[s].keys[i];
            if (k == 0ULL) continue;
            uint32_t tr = (uint32_t)(k >> 56);
            uint32_t c = shards[s].cnts[i];
            if (tr >= 1u && tr <= (uint32_t)n_tiers && c >= (uint32_t)tier_min_cnt[tr]) {
                uint64_t p = tier_pos[tr]++;
                tier_arr[tr][p].key = k;
                tier_arr[tr][p].cnt = c;
            }
        }
        shard_ht_free(&shards[s]);
    }

    uint64_t tot_kept = 0ULL;
    for (int32_t tr = 1; tr <= n_tiers; tr++) {
        uint64_t nt = tier_n[tr];
        if (nt == 0ULL) continue;
        uint64_t cap = (uint64_t)tier_max_keep[tr];
        if (nt > cap) {
            qsort(tier_arr[tr], (size_t)nt, sizeof(KeyCnt), cmp_keycnt_desc);
            tier_n[tr] = cap;
        }
        tot_kept += tier_n[tr];
    }

    KeyCnt *merged = (KeyCnt *)malloc((size_t)(tot_kept > 0 ? tot_kept : 1) * sizeof(KeyCnt));
    uint64_t mpos = 0ULL;
    for (int32_t tr = 1; tr <= n_tiers; tr++) {
        if (tier_n[tr] > 0ULL) {
            memcpy(merged + mpos, tier_arr[tr], (size_t)tier_n[tr] * sizeof(KeyCnt));
            mpos += tier_n[tr];
        }
        free(tier_arr[tr]);
    }
    qsort(merged, (size_t)mpos, sizeof(KeyCnt), cmp_keycnt_key_asc);

    int64_t n_write = (int64_t)mpos;
    if (n_write > max_out_keys) n_write = max_out_keys;
    for (int64_t i = 0; i < n_write; i++) {
        out_keys[i] = merged[i].key;
        out_hits[i] = (int64_t)merged[i].cnt;
    }
    free(merged);

    clock_gettime(CLOCK_MONOTONIC, &ts1);
    int64_t elapsed_ns = (int64_t)(ts1.tv_sec - ts0.tv_sec) * 1000000000LL
                       + (int64_t)(ts1.tv_nsec - ts0.tv_nsec);
    uint64_t elapsed_ms = (elapsed_ns > 0) ? (uint64_t)(elapsed_ns / 1000000LL) : 0ULL;
    if (out_stats != NULL) {
        out_stats[0] = total_emitted;
        out_stats[1] = cms_survivors;
        out_stats[2] = total_cand;
        out_stats[3] = elapsed_ms;
    }
    return n_write;
}

/* -------------------------------------------------------------------------
 * 4. PARALLEL O(1) HASH-TABLE STREAM MAPPERS (NO `np.searchsorted`, STREAMING!)
 * ------------------------------------------------------------------------- */
void v28_build_open_ht_c(
    int64_t n_keys, const uint64_t *sorted_keys,
    uint64_t ht_mask, uint64_t *ht_keys, uint32_t *ht_vals
) {
    uint64_t cap = ht_mask + 1ULL;
    memset(ht_keys, 0, (size_t)cap * sizeof(uint64_t));
    for (int64_t i = 0; i < n_keys; i++) {
        uint64_t key = sorted_keys[i];
        uint64_t h = key;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        h *= 0x94d049bb133111ebULL;
        h ^= h >> 31;
        uint64_t slot = h & ht_mask;
        while (ht_keys[slot] != 0ULL) slot = (slot + 1ULL) & ht_mask;
        ht_keys[slot] = key;
        ht_vals[slot] = (uint32_t)i;
    }
}

void v28_map_stream_stage1_c(
    int64_t         N,
    const uint16_t *ids,
    const uint8_t  *cls_tok,
    const uint8_t  *pos_tok,
    const uint8_t  *toptop,
    const uint64_t *ht_keys,
    const uint32_t *ht_vals,
    uint64_t        ht_mask,
    uint32_t       *out_cids,   /* [N * 14] */
    uint8_t        *out_ccnt    /* [N] */
) {
    out_ccnt[0] = 0u;
    #pragma omp parallel for schedule(static, 32768)
    for (int64_t idx = 1; idx < N; idx++) {
        uint64_t kbuf[16];
        int32_t nk = v28_emit_stage1_keys(idx, ids, cls_tok, pos_tok, toptop, kbuf);
        uint32_t *dst = out_cids + (size_t)idx * V28_S1_TIERS;
        uint8_t cnt = 0u;
        for (int32_t i = 0; i < nk; i++) {
            uint32_t cid = v28_ht_lookup(ht_keys, ht_vals, ht_mask, kbuf[i]);
            if (cid != 0xFFFFFFFFu) dst[cnt++] = cid;
        }
        out_ccnt[idx] = cnt;
    }
}

void v28_map_stream_stage2_c(
    int64_t         N,
    const uint16_t *ids,
    const uint8_t  *cls_tok,
    const uint8_t  *pos_tok,
    const uint8_t  *toptop,
    const uint16_t *cls_sizes,
    const uint64_t *ht_keys,
    const uint32_t *ht_vals,
    uint64_t        ht_mask,
    uint32_t       *out_wids,   /* [N * 9] */
    uint8_t        *out_wcnt,   /* [N] */
    uint64_t       *out_bkeys,  /* NULL or [N * 9] causal base keys for Top-6 eval */
    uint8_t        *out_bcnt    /* NULL or [N] */
) {
    out_wcnt[0] = 0u;
    if (out_bcnt) out_bcnt[0] = 0u;
    #pragma omp parallel for schedule(static, 32768)
    for (int64_t idx = 1; idx < N; idx++) {
        uint64_t bbuf[16];
        int32_t nb = v28_emit_stage2_base_keys(idx, ids, cls_tok, pos_tok, toptop, bbuf);
        if (out_bkeys && out_bcnt) {
            uint64_t *bd = out_bkeys + (size_t)idx * V28_S2_TIERS;
            for (int32_t i = 0; i < nb; i++) bd[i] = bbuf[i];
            out_bcnt[idx] = (uint8_t)nb;
        }
        uint8_t yc = cls_tok[ids[idx]];
        if (cls_sizes[yc] <= 1u) {
            out_wcnt[idx] = 0u;
            continue;
        }
        uint32_t *wd = out_wids + (size_t)idx * V28_S2_TIERS;
        uint8_t wc = 0u;
        for (int32_t i = 0; i < nb; i++) {
            uint32_t wid = v28_ht_lookup(ht_keys, ht_vals, ht_mask, bbuf[i] | (uint64_t)yc);
            if (wid != 0xFFFFFFFFu) wd[wc++] = wid;
        }
        out_wcnt[idx] = wc;
    }
}

/* -------------------------------------------------------------------------
 * 5. FAST PURE-INTEGER 133-BIT DISCOURSE STATE + 5-CHANNEL STORY-RING ECHO
 *    Exact v19/v20 semantics:
 *      - st_bits[N*12] (n_st=136): Top-6 active 96-tok doc semantic prototypes (0..127)
 *        + newline recency flags (131: >=10 toks, 132: >=36 toks).
 *      - e_tok/e_ch[N*E_max]: 5-channel 512-tok dynamic article induction & rare-word cache
 *        (ch0: exact 3-gram match, ch1: 2-gram, ch2: cls+tok, ch3: pos+tok, ch4: rare recency).
 *    Parallelized over 4096-token blocks with exact 512-token left halo (0 race, 0 floats!).
 * ------------------------------------------------------------------------- */
void v28_extract_state_and_echo_c(
    int64_t         N,
    int32_t         E_max,
    const uint16_t *ids,
    const uint8_t  *pos_tok,
    const uint8_t  *cls_tok,
    const uint8_t  *mh_bits,
    const uint8_t  *is_glue,
    const uint8_t  *rare_tok,
    uint16_t        nl_id,
    uint8_t        *out_st_bits,  /* [N * 12] */
    uint8_t        *out_st_cnt,   /* [N] */
    uint16_t       *out_etok,     /* [N * E_max] */
    uint8_t        *out_ech,      /* [N * E_max] */
    uint8_t        *out_ecnt      /* [N] */
) {
    if (N <= 0) return;
    out_st_cnt[0] = 0u;
    out_ecnt[0] = 0u;

    const int64_t BLK = 4096;
    const int64_t n_blk = (N + BLK - 1) / BLK;

    #pragma omp parallel for schedule(dynamic, 1)
    for (int64_t bi = 0; bi < n_blk; bi++) {
        int64_t t_start = bi * BLK;
        int64_t t_end   = t_start + BLK;
        if (t_end > N) t_end = N;

        /* Warm 96-token semantic ring + since_nl cleanly from [t_start - 96 .. t_start - 1] */
        uint8_t ring_sem[96][4];
        memset(ring_sem, 255, sizeof(ring_sem));
        int16_t sem_cnt[128];
        memset(sem_cnt, 0, sizeof(sem_cnt));
        int32_t since_nl = 0;

        int64_t warm_lo = (t_start > 96) ? (t_start - 96) : 0;
        for (int64_t p = warm_lo; p < t_start; p++) {
            uint16_t tok = ids[p];
            if (tok == nl_id) since_nl = 0;
            else              since_nl++;
            int slot = (int)(p % 96);
            if (!is_glue[tok]) {
                const uint8_t *mb = mh_bits + (size_t)tok * 8u + 4u;
                for (int k = 0; k < 4; k++) {
                    uint8_t b = mb[k];
                    if (b >= 128u) {
                        uint8_t sb = (uint8_t)(b - 128u);
                        ring_sem[slot][k] = sb;
                        sem_cnt[sb]++;
                    } else {
                        ring_sem[slot][k] = 255u;
                    }
                }
            } else {
                for (int k = 0; k < 4; k++) ring_sem[slot][k] = 255u;
            }
        }

        uint16_t used_tok[32];
        int32_t emax_clamped = (E_max > 32) ? 32 : E_max;

        for (int64_t t = (t_start == 0 ? 1 : t_start); t < t_end; t++) {
            uint16_t prev = ids[t - 1];
            if (prev == nl_id) since_nl = 0;
            else               since_nl++;

            int slot = (int)((t - 1) % 96);
            for (int k = 0; k < 4; k++) {
                uint8_t old_b = ring_sem[slot][k];
                if (old_b < 128u && sem_cnt[old_b] > 0) sem_cnt[old_b]--;
            }
            if (!is_glue[prev]) {
                const uint8_t *mb = mh_bits + (size_t)prev * 8u + 4u;
                for (int k = 0; k < 4; k++) {
                    uint8_t b = mb[k];
                    if (b >= 128u) {
                        uint8_t sb = (uint8_t)(b - 128u);
                        ring_sem[slot][k] = sb;
                        sem_cnt[sb]++;
                    } else {
                        ring_sem[slot][k] = 255u;
                    }
                }
            } else {
                for (int k = 0; k < 4; k++) ring_sem[slot][k] = 255u;
            }

            int best_b[6] = {-1, -1, -1, -1, -1, -1};
            int best_c[6] = {1, 1, 1, 1, 1, 1};
            for (int b = 0; b < 128; b++) {
                int c = sem_cnt[b];
                if (c <= best_c[5]) continue;
                int pos = 5;
                while (pos > 0 && c > best_c[pos - 1]) {
                    best_c[pos] = best_c[pos - 1];
                    best_b[pos] = best_b[pos - 1];
                    pos--;
                }
                best_c[pos] = c;
                best_b[pos] = b;
            }

            uint8_t *st_row = out_st_bits + (size_t)t * 12u;
            uint8_t scnt = 0u;
            for (int k = 0; k < 6; k++) {
                if (best_b[k] >= 0) st_row[scnt++] = (uint8_t)best_b[k];
            }
            if (since_nl >= 10) st_row[scnt++] = 131u;
            if (since_nl >= 36) st_row[scnt++] = 132u;
            out_st_cnt[t] = scnt;

            /* 512-token dynamic 5-channel induction & rare-word echo cache */
            uint16_t *et_row = out_etok + (size_t)t * (size_t)E_max;
            uint8_t  *ec_row = out_ech  + (size_t)t * (size_t)E_max;
            int32_t ec = 0;

            uint16_t t1 = ids[t - 1];
            uint16_t t2 = (t >= 2) ? ids[t - 2] : 65535u;
            uint16_t t3 = (t >= 3) ? ids[t - 3] : 65535u;
            uint8_t  p2 = (t >= 2) ? pos_tok[t2] : 255u;
            uint8_t  c2 = (t >= 2) ? cls_tok[t2] : 255u;

            int64_t win_lo  = (t > 512) ? (t - 512) : 0;
            int64_t sem_lo  = (t > 256) ? (t - 256) : 0;
            int64_t rare_lo = (t > 384) ? (t - 384) : 0;

            int32_t ctx_cap = (emax_clamped > 6) ? 6 : emax_clamped;
            for (int64_t p = t - 2; p >= win_lo && ec < ctx_cap; p--) {
                if (ids[p] != t1) continue;
                uint8_t ch = 255u;
                if (p >= 2 && ids[p - 1] == t2 && ids[p - 2] == t3) ch = 0u;
                else if (p >= 1 && ids[p - 1] == t2) ch = 1u;
                else if (p >= 1 && p >= sem_lo && cls_tok[ids[p - 1]] == c2) ch = 2u;
                else if (p >= 1 && p >= sem_lo && pos_tok[ids[p - 1]] == p2) ch = 3u;
                if (ch == 255u) continue;
                uint16_t cand = ids[p + 1];
                int dup = 0;
                for (int32_t u = 0; u < ec; u++) { if (used_tok[u] == cand) { dup = 1; break; } }
                if (!dup) { used_tok[ec] = cand; et_row[ec] = cand; ec_row[ec] = ch; ec++; }
            }
            for (int64_t p = t - 1; p >= rare_lo && ec < emax_clamped; p--) {
                uint16_t cand = ids[p];
                if (!rare_tok[cand]) continue;
                int dup = 0;
                for (int32_t u = 0; u < ec; u++) { if (used_tok[u] == cand) { dup = 1; break; } }
                if (!dup) { used_tok[ec] = cand; et_row[ec] = cand; ec_row[ec] = 4u; ec++; }
            }
            out_ecnt[t] = (uint8_t)ec;
        }
    }
}

/* -------------------------------------------------------------------------
 * 6. BIT-EXACT MATH SELF-TEST EXPORTS (FOR CPU vs GPU PARITY SUITE)
 * ------------------------------------------------------------------------- */
void v28_test_math_primitives_c(
    int32_t n, const int32_t *in_x, int32_t *out_tanh, int32_t *out_shr, int32_t *out_shr4, int8_t *out_q6
) {
    for (int32_t i = 0; i < n; i++) {
        out_tanh[i] = v28_int_tanh_q8(in_x[i]);
        out_shr[i]  = v28_shr_trunc(in_x[i], 3);
        out_shr4[i] = v28_shr4_round(in_x[i]);
        out_q6[i]   = (int8_t)v28_q6_to_i8(v28_clamp_i16(in_x[i], -32767, 32767));
    }
}
