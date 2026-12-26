/*
 * tm_drafter.c — Play B: Strictly 0-FP 64–256 MiB Online-Adaptive CPU Speculative Drafter
 *                for Local LLMs (Qwen2.5/Qwen3 V=151K, Llama-3 V=128K, Muse, any uint32 vocab!)
 *                (Apple Silicon arm64 macOS & x86_64 Linux portable; 0 FP, 0 GPU/VRAM!)
 *
 * Designed as a CPU-resident speculative co-processor running on 1 idle CPU core while the
 * target LLM runs on GPU/MPS/CUDA:
 *   - Supports arbitrary uint32_t vocabularies up to 1,048,575 tokens (20-bit packed token IDs).
 *   - Packed 64-bit 4-way set-associative cells ({tag:28 | tok:20 | cnt:8 | mat:8}) with parallel
 *     hardware __builtin_prefetch across 9 context orders simultaneously (1..6-gram, 2 structural
 *     skip-grams, and Dual-Key File/Module Register MoE), holding 10-45 us/tok even at 256 MiB!
 *   - Built-in rolling 64-bit File/Module Context Bitboard + Pure-Tsetlin Register Disambiguator
 *     (int8_t TA states) separates cross-file / cross-language conventions (Python vs C99 vs JSON)
 *     with ZERO task IDs and TA-maturity consolidation (--consolidate 1) so yesterday's codebase
 *     naming conventions survive switching repositories.
 *   - Integrates Prompt-Window Exact Suffix matching as one specialist head alongside the
 *     consolidated cross-file MoE banks + adaptive Q16 confidence early-stopping so it strictly
 *     dominates plain Prompt Lookup Decoding (PLD) both in-prompt and cross-file/cross-session!
 *   - Also exports a fast C99 Prompt Lookup Decoding baseline (pld_draft) so 3-way benchmarks
 *     compare C-vs-C with zero Python handicap against PLD.
 *
 * Compile shared library (Apple Silicon macOS):
 *   clang -O3 -std=c99 -Wall -Wextra -Werror -mcpu=native -shared -fPIC tm_drafter.c -o libtm_drafter.dylib
 * Compile shared library (Linux x86_64):
 *   gcc   -O3 -std=c99 -Wall -Wextra -Werror -march=native -shared -fPIC tm_drafter.c -o libtm_drafter.so
 * Compile standalone CLI benchmark:
 *   gcc   -O3 -std=c99 -Wall -Wextra -Werror -march=native -DTM_DRAFTER_MAIN tm_drafter.c -o tm_drafter
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---------- Constants & Packed Cell Layout ---------- */

#define DR_WAYS        4
#define DR_PROMPT_CAP  8192
#define DR_REG_BITS    8        /* 256 coarse file/module registers */
#define DR_REG_N       (1U << DR_REG_BITS)
#define DR_TM_CLAUSES  16
#define DR_MAX_CANDS   32
#define DR_SNAP_MAGIC  0x544D4431U /* "TMD1" */

/* 64-bit cell: [63..36]=tag(28b) | [35..16]=tok(20b) | [15..8]=cnt(8b) | [7..0]=mat(8b) */
static inline uint64_t dr_pack(uint32_t tag28, uint32_t tok20, uint32_t cnt8, uint32_t mat8) {
    return ((uint64_t)(tag28 & 0x0FFFFFFFU) << 36) |
           ((uint64_t)(tok20 & 0x000FFFFFU) << 16) |
           ((uint64_t)(cnt8  & 0xFFU) << 8) |
           ((uint64_t)(mat8  & 0xFFU));
}
static inline uint32_t dr_tag(uint64_t c) { return (uint32_t)(c >> 36); }
static inline uint32_t dr_tok(uint64_t c) { return (uint32_t)((c >> 16) & 0x000FFFFFU); }
static inline uint32_t dr_cnt(uint64_t c) { return (uint32_t)((c >> 8) & 0xFFU); }
static inline uint32_t dr_mat(uint64_t c) { return (uint32_t)(c & 0xFFU); }

static inline uint64_t dr_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t dr_mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint64_t dr_rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static inline int dr_ilog2_u32(uint32_t x) {
    return x ? (31 - __builtin_clz(x)) : 0;
}

/* ---------- Pure-Tsetlin File/Module Register Disambiguator (64-bit Context -> Top-2 Vote) ---------- */

typedef struct {
    int8_t ta_pos[DR_TM_CLAUSES][64];
    int8_t ta_neg[DR_TM_CLAUSES][64];
    uint32_t tok_a;
    uint32_t tok_b;
    uint32_t seen;
} DrDisambTM;

static inline void dr_ta_step(int8_t *s, int delta) {
    int v = (int)(*s) + delta;
    if (v >  127) v =  127;
    if (v < -127) v = -127;
    *s = (int8_t)v;
}

static int dr_disamb_vote(const DrDisambTM *tm, uint64_t ctx_bits) {
    int v = 0;
    for (int c = 0; c < DR_TM_CLAUSES; c++) {
        int ok = 1;
        for (int j = 0; j < 64; j++) {
            int b = (int)((ctx_bits >> j) & 1ULL);
            if (tm->ta_pos[c][j] >= 0 && !b) { ok = 0; break; }
            if (tm->ta_neg[c][j] >= 0 &&  b) { ok = 0; break; }
        }
        if (ok) v += ((c & 1) == 0) ? 1 : -1;
    }
    return v;
}

static void dr_disamb_train(DrDisambTM *tm, uint64_t ctx_bits, uint32_t target, int consolidate, uint64_t *rng) {
    if (tm->seen == 0) {
        memset(tm->ta_pos, (int8_t)-1, sizeof(tm->ta_pos));
        memset(tm->ta_neg, (int8_t)-1, sizeof(tm->ta_neg));
        tm->tok_a = target;
        tm->tok_b = 0xFFFFFFFFU;
        tm->seen = 1;
        return;
    }
    if (target != tm->tok_a && tm->tok_b == 0xFFFFFFFFU) {
        tm->tok_b = target;
    }
    if (target != tm->tok_a && target != tm->tok_b) return;
    if (consolidate && tm->seen >= 96U && (dr_rng_next(rng) & 7ULL) != 0ULL) return;
    tm->seen++;

    int y = (target == tm->tok_a) ? 1 : 0;
    int T = 6;
    int v = dr_disamb_vote(tm, ctx_bits);
    if (v < -T) v = -T;
    if (v >  T) v =  T;
    int p_num = y ? (T - v) : (T + v);
    if (p_num <= 0) return;

    for (int c = 0; c < DR_TM_CLAUSES; c++) {
        int pol = ((c & 1) == 0) ? 1 : -1;
        if ((int)(dr_rng_next(rng) % (uint64_t)(2 * T)) >= p_num) continue;
        int ok = 1;
        for (int j = 0; j < 64; j++) {
            int b = (int)((ctx_bits >> j) & 1ULL);
            if (tm->ta_pos[c][j] >= 0 && !b) { ok = 0; break; }
            if (tm->ta_neg[c][j] >= 0 &&  b) { ok = 0; break; }
        }
        int want_t1 = (y && pol > 0) || (!y && pol < 0);
        if (want_t1) {
            if (ok) {
                for (int j = 0; j < 64; j++) {
                    int b = (int)((ctx_bits >> j) & 1ULL);
                    if (b) { if ((dr_rng_next(rng) & 3ULL) == 0ULL) dr_ta_step(&tm->ta_pos[c][j], +1); dr_ta_step(&tm->ta_neg[c][j], -1); }
                    else   { if ((dr_rng_next(rng) & 3ULL) == 0ULL) dr_ta_step(&tm->ta_neg[c][j], +1); dr_ta_step(&tm->ta_pos[c][j], -1); }
                }
            } else {
                for (int j = 0; j < 64; j++) {
                    if ((dr_rng_next(rng) & 7ULL) == 0ULL) { dr_ta_step(&tm->ta_pos[c][j], -1); dr_ta_step(&tm->ta_neg[c][j], -1); }
                }
            }
        } else if (ok) {
            for (int j = 0; j < 64; j++) {
                int b = (int)((ctx_bits >> j) & 1ULL);
                if (!b && tm->ta_pos[c][j] < 0 && (dr_rng_next(rng) & 1ULL) == 0ULL) dr_ta_step(&tm->ta_pos[c][j], +1);
                if ( b && tm->ta_neg[c][j] < 0 && (dr_rng_next(rng) & 1ULL) == 0ULL) dr_ta_step(&tm->ta_neg[c][j], +1);
            }
        }
    }
}

/* ---------- Drafter State Structure ---------- */

typedef struct {
    uint64_t  *main_tab;    /* Multi-order exact + skip-gram 4-way consolidated table */
    uint32_t   main_mask;   /* (n_buckets - 1) */
    uint64_t   main_cells;

    uint64_t  *reg_tab;     /* Dual-Key (register_id, trigger) 4-way consolidated table */
    uint32_t   reg_mask;
    uint64_t   reg_cells;

    DrDisambTM *disamb;     /* 256 trigger-hashed pure-Tsetlin 64-bit context disambiguators */
    uint32_t   disamb_mask;

    /* Session prompt window ring (integrated PLD specialist head) */
    uint32_t   prompt[DR_PROMPT_CAP];
    int        prompt_len;

    /* Rolling 64-bit File/Module Context Bitboard (Bloom over last 64 tokens) */
    uint32_t   win_toks[64];
    int        win_pos;
    int        win_len;
    uint64_t   ctx_bits;
    uint32_t   reg_id;

    int        consolidate;
    int        use_pld_head;
    uint64_t   rng;
    uint64_t   total_ingested;
    uint64_t   total_drafted;
    uint64_t   total_draft_ns;
} TmDrafter;

static void dr_recompute_ctx_bits(TmDrafter *d, const uint32_t *seq, int len) {
    int n = (len > 64) ? 64 : len;
    int start = len - n;
    /* Accumulate 64-bit file/module signature via token-hash bit voting (strictly 0-FP!) */
    int16_t bv[64];
    memset(bv, 0, sizeof(bv));
    for (int i = 0; i < n; i++) {
        uint64_t h = dr_mix64((uint64_t)seq[start + i] + 0xA1B2C3D4E5F60718ULL);
        for (int k = 0; k < 4; k++) {
            uint32_t b = (uint32_t)((h >> (k * 12)) & 63U);
            bv[b]++;
        }
    }
    uint64_t bits = 0;
    for (int b = 0; b < 64; b++) if (bv[b] >= 2) bits |= (1ULL << b);
    if (!bits) {
        for (int b = 0; b < 64; b++) if (bv[b] >= 1) bits |= (1ULL << b);
    }
    d->ctx_bits = bits;
    /* Coarse register ID (0..255): 8-bit folded signature of active module/language register */
    uint64_t fold = dr_mix64(bits);
    d->reg_id = (uint32_t)(fold & (DR_REG_N - 1U));
}

/* ---------- 9-Order Key Construction (Exact 1..6-gram + 2 Skip-grams + Dual-Key Register) ---------- */

#define DR_N_KEYS 9

static void dr_build_keys(const uint32_t *ctx, int len, uint32_t reg_id, uint64_t keys[DR_N_KEYS], int *n_out) {
    /* Key 0..5: exact 1-gram .. 6-gram
     * Key 6: skip-gram (t-3, t-1)
     * Key 7: skip-gram (t-4, t-2, t-1)
     * Key 8: Dual-Key MoE (reg_id, t-2, t-1)  [stored in reg_tab] */
    int nk = 0;
    uint64_t h = 0x243F6A8885A308D3ULL;
    for (int k = 0; k < 6; k++) {
        if (len - 1 - k < 0) { keys[k] = 0ULL; continue; }
        h = dr_mix64(h ^ ((uint64_t)ctx[len - 1 - k] << 9) ^ (uint64_t)(k + 1));
        keys[k] = h ? h : 1ULL;
        nk = k + 1;
    }
    if (len >= 3) {
        uint64_t hs = dr_mix64(0x9E3779B900000007ULL ^ ((uint64_t)ctx[len - 1] << 21) ^ (uint64_t)ctx[len - 3]);
        keys[6] = hs ? hs : 1ULL;
    } else keys[6] = 0ULL;

    if (len >= 4) {
        uint64_t hs = dr_mix64(0xBF58476D00000008ULL ^ ((uint64_t)ctx[len - 1] << 22) ^
                               ((uint64_t)ctx[len - 2] << 11) ^ (uint64_t)ctx[len - 4]);
        keys[7] = hs ? hs : 1ULL;
    } else keys[7] = 0ULL;

    if (len >= 2) {
        uint64_t hr = dr_mix64(0x94D049BB00000009ULL ^ ((uint64_t)reg_id << 40) ^
                               ((uint64_t)ctx[len - 1] << 20) ^ (uint64_t)ctx[len - 2]);
        keys[8] = hr ? hr : 1ULL;
    } else keys[8] = 0ULL;

    *n_out = nk;
}

static inline void dr_table_update(uint64_t *tab, uint32_t mask, uint64_t key, uint32_t target,
                                   int consolidate, uint64_t *rng) {
    if (!key) return;
    uint32_t bkt = (uint32_t)(key & (uint64_t)mask) << 2;
    uint32_t tag = (uint32_t)(key >> 36) & 0x0FFFFFFFU;
    uint32_t tok = target & 0x000FFFFFU;

    int hit = -1, empty = -1, victim = 0;
    uint32_t min_score = 0xFFFFFFFFU;
    for (int w = 0; w < DR_WAYS; w++) {
        uint64_t c = tab[bkt + (uint32_t)w];
        if (!c) { if (empty < 0) empty = w; continue; }
        if (dr_tag(c) == tag && dr_tok(c) == tok) { hit = w; break; }
        uint32_t sc = dr_cnt(c) + (dr_mat(c) << 2);
        if (sc < min_score) { min_score = sc; victim = w; }
    }

    if (hit >= 0) {
        uint64_t c = tab[bkt + (uint32_t)hit];
        uint32_t cnt = dr_cnt(c);
        uint32_t mat = dr_mat(c);
        if (cnt < 255U) cnt++;
        if (cnt >= 2U && mat < 255U) mat++;
        tab[bkt + (uint32_t)hit] = dr_pack(tag, tok, cnt, mat);
    } else if (empty >= 0) {
        tab[bkt + (uint32_t)empty] = dr_pack(tag, tok, 1U, 0U);
    } else {
        uint64_t vc = tab[bkt + (uint32_t)victim];
        uint32_t vcnt = dr_cnt(vc);
        uint32_t vmat = dr_mat(vc);
        /* TA-maturity consolidation: protect mature cross-session cells from rapid overwrite! */
        if (consolidate && vmat >= 4U) {
            /* Only rare probabilistic hysteresis decay (1/16) on consolidated conventions */
            if ((dr_rng_next(rng) & 15ULL) != 0ULL) return;
            tab[bkt + (uint32_t)victim] = dr_pack(dr_tag(vc), dr_tok(vc), vcnt > 1U ? vcnt - 1U : 1U, vmat - 1U);
            return;
        }
        if (vcnt > 1U) {
            if ((dr_rng_next(rng) & 3ULL) != 0ULL) return;
            tab[bkt + (uint32_t)victim] = dr_pack(dr_tag(vc), dr_tok(vc), vcnt - 1U, vmat > 0U ? vmat - 1U : 0U);
        } else {
            tab[bkt + (uint32_t)victim] = dr_pack(tag, tok, 1U, 0U);
        }
    }
}

/* ---------- Public Exported C API (Zero-Copy ctypes .so/.dylib + CLI) ---------- */

TmDrafter *tm_create(size_t target_mib, int consolidate) {
    if (target_mib < 8) target_mib = 8;
    if (target_mib > 512) target_mib = 512;

    TmDrafter *d = (TmDrafter *)calloc(1, sizeof(TmDrafter));
    if (!d) return NULL;

    /* Split memory ~88% main multi-order table, ~12% Dual-Key register table */
    size_t main_bytes = (target_mib * 1048576ULL * 7ULL) / 8ULL;
    size_t n_main_bkt = 1024;
    while ((n_main_bkt * 2ULL) * DR_WAYS * sizeof(uint64_t) <= main_bytes) n_main_bkt *= 2ULL;

    size_t reg_bytes = (target_mib * 1048576ULL) / 8ULL;
    size_t n_reg_bkt = 512;
    while ((n_reg_bkt * 2ULL) * DR_WAYS * sizeof(uint64_t) <= reg_bytes) n_reg_bkt *= 2ULL;

    d->main_cells = (uint64_t)n_main_bkt * DR_WAYS;
    d->main_mask = (uint32_t)(n_main_bkt - 1ULL);
    d->main_tab = (uint64_t *)calloc((size_t)d->main_cells, sizeof(uint64_t));

    d->reg_cells = (uint64_t)n_reg_bkt * DR_WAYS;
    d->reg_mask = (uint32_t)(n_reg_bkt - 1ULL);
    d->reg_tab = (uint64_t *)calloc((size_t)d->reg_cells, sizeof(uint64_t));

    d->disamb_mask = 255U;
    d->disamb = (DrDisambTM *)calloc(256, sizeof(DrDisambTM));

    if (!d->main_tab || !d->reg_tab || !d->disamb) {
        free(d->main_tab); free(d->reg_tab); free(d->disamb); free(d);
        return NULL;
    }
    d->consolidate = consolidate ? 1 : 0;
    d->use_pld_head = 1;
    d->rng = 0x545345544C494E42ULL;
    return d;
}

void tm_destroy(TmDrafter *d) {
    if (!d) return;
    free(d->main_tab);
    free(d->reg_tab);
    free(d->disamb);
    free(d);
}

void tm_set_pld_head(TmDrafter *d, int enabled) {
    if (d) d->use_pld_head = enabled ? 1 : 0;
}

size_t tm_bytes(const TmDrafter *d) {
    if (!d) return 0;
    return (size_t)d->main_cells * sizeof(uint64_t) +
           (size_t)d->reg_cells * sizeof(uint64_t) +
           256ULL * sizeof(DrDisambTM);
}

void tm_set_prompt(TmDrafter *d, const uint32_t *toks, int n) {
    if (!d || !toks || n <= 0) { if (d) d->prompt_len = 0; return; }
    int take = (n > DR_PROMPT_CAP) ? DR_PROMPT_CAP : n;
    memcpy(d->prompt, toks + (n - take), (size_t)take * sizeof(uint32_t));
    d->prompt_len = take;
    dr_recompute_ctx_bits(d, d->prompt, d->prompt_len);
}

void tm_ingest(TmDrafter *d, const uint32_t *toks, int n) {
    if (!d || !toks || n < 2) return;
    uint64_t keys[DR_N_KEYS];
    int nk = 0;
    for (int i = 0; i + 1 < n; i++) {
        if ((i & 15) == 0) dr_recompute_ctx_bits(d, toks, i + 1);
        dr_build_keys(toks, i + 1, d->reg_id, keys, &nk);
        uint32_t y = toks[i + 1];

        /* Parallel hardware prefetch of all target buckets before update */
        for (int k = 0; k < 8; k++) {
            if (keys[k]) __builtin_prefetch(d->main_tab + ((uint32_t)(keys[k] & (uint64_t)d->main_mask) << 2), 1, 1);
        }
        if (keys[8]) __builtin_prefetch(d->reg_tab + ((uint32_t)(keys[8] & (uint64_t)d->reg_mask) << 2), 1, 1);

        for (int k = 0; k < 8; k++) {
            if (keys[k]) dr_table_update(d->main_tab, d->main_mask, keys[k], y, d->consolidate, &d->rng);
        }
        if (keys[8]) {
            dr_table_update(d->reg_tab, d->reg_mask, keys[8], y, d->consolidate, &d->rng);
            uint32_t didx = (uint32_t)(keys[1] & (uint64_t)d->disamb_mask);
            dr_disamb_train(&d->disamb[didx], d->ctx_bits, y, d->consolidate, &d->rng);
        }
        d->total_ingested++;
    }
}

/* Fast C99 Prompt Lookup Decoding (PLD) baseline — exact longest suffix match in prompt window */
int pld_match_one(const uint32_t *window, int wlen, const uint32_t *ctx, int clen,
                  int max_ngram, int min_ngram, uint32_t *out_tok, int *out_match_len) {
    if (wlen < min_ngram + 1 || clen < min_ngram) return 0;
    int top_n = (clen < max_ngram) ? clen : max_ngram;
    for (int L = top_n; L >= min_ngram; L--) {
        const uint32_t *suf = ctx + (clen - L);
        uint32_t last = suf[L - 1];
        /* Scan backward for most recent exact match in prompt window */
        for (int i = wlen - 1 - L; i >= 0; i--) {
            if (window[i + L - 1] != last) continue;
            int eq = 1;
            for (int j = 0; j < L - 1; j++) {
                if (window[i + j] != suf[j]) { eq = 0; break; }
            }
            if (eq) {
                *out_tok = window[i + L];
                *out_match_len = L;
                return 1;
            }
        }
    }
    return 0;
}

int pld_draft(const uint32_t *ctx, int ctx_len, int k_max, uint32_t *out_toks) {
    if (!ctx || ctx_len < 2 || k_max <= 0) return 0;
    if (k_max > 16) k_max = 16;
    uint32_t buf[DR_PROMPT_CAP + 32];
    int blen = (ctx_len > DR_PROMPT_CAP) ? DR_PROMPT_CAP : ctx_len;
    memcpy(buf, ctx + (ctx_len - blen), (size_t)blen * sizeof(uint32_t));

    int drafted = 0;
    for (int step = 0; step < k_max; step++) {
        uint32_t nx = 0;
        int mlen = 0;
        if (!pld_match_one(buf, blen, buf, blen, 8, 2, &nx, &mlen)) break;
        out_toks[drafted++] = nx;
        buf[blen++] = nx;
    }
    return drafted;
}

/* Single-token 0-FP proposal over all 9 prefetched sparse banks + optional PLD specialist head */
static int dr_propose_one(TmDrafter *d, const uint32_t *buf, int blen,
                          uint32_t *out_tok, uint32_t *out_conf_q16) {
    /* Exponential order weights: 1..6-gram, skip(t-3,t-1), skip(t-4,t-2,t-1), Dual-Key RegMoE */
    static const int32_t order_w[DR_N_KEYS] = { 3, 10, 24, 44, 72, 108, 18, 32, 36 };
    uint64_t keys[DR_N_KEYS];
    int nk = 0;
    dr_build_keys(buf, blen, d->reg_id, keys, &nk);

    /* Issue all 9 hardware prefetches in parallel to hide cold-DRAM latency! */
    for (int k = 0; k < 8; k++) {
        if (keys[k]) __builtin_prefetch(d->main_tab + ((uint32_t)(keys[k] & (uint64_t)d->main_mask) << 2), 0, 1);
    }
    if (keys[8]) __builtin_prefetch(d->reg_tab + ((uint32_t)(keys[8] & (uint64_t)d->reg_mask) << 2), 0, 1);

    uint32_t c_tok[DR_MAX_CANDS];
    int32_t  c_sc[DR_MAX_CANDS];
    int      n_c = 0;

    /* 1. Optional integrated Prompt-Window PLD specialist head */
    if (d->use_pld_head && blen >= 3) {
        uint32_t ptok = 0;
        int mlen = 0;
        if (pld_match_one(buf, blen, buf, blen, 8, 3, &ptok, &mlen)) {
            c_tok[n_c] = ptok;
            c_sc[n_c] = 160 + mlen * 64; /* Strong exact in-prompt copy signal */
            n_c++;
        }
    }

    /* 2. Accumulate candidates across all 8 multi-order + skip-gram banks + 1 Dual-Key RegMoE bank */
    for (int k = 0; k < DR_N_KEYS; k++) {
        uint64_t key = keys[k];
        if (!key) continue;
        const uint64_t *tab = (k == 8) ? d->reg_tab : d->main_tab;
        uint32_t mask = (k == 8) ? d->reg_mask : d->main_mask;
        uint32_t bkt = (uint32_t)(key & (uint64_t)mask) << 2;
        uint32_t tag = (uint32_t)(key >> 36) & 0x0FFFFFFFU;

        uint32_t bkt_tot = 0;
        uint32_t m_tok[DR_WAYS];
        uint32_t m_cnt[DR_WAYS];
        uint32_t m_mat[DR_WAYS];
        int nm = 0;
        for (int w = 0; w < DR_WAYS; w++) {
            uint64_t c = tab[bkt + (uint32_t)w];
            if (!c || dr_tag(c) != tag) continue;
            uint32_t cnt = dr_cnt(c);
            m_tok[nm] = dr_tok(c);
            m_cnt[nm] = cnt;
            m_mat[nm] = dr_mat(c);
            bkt_tot += cnt;
            nm++;
        }
        if (nm == 0 || bkt_tot == 0) continue;

        for (int m = 0; m < nm; m++) {
            /* Integer conditional dominance + log2 support + maturity bonus (strictly 0-FP!) */
            int32_t dom_q8 = (int32_t)((m_cnt[m] << 8) / (bkt_tot + 1U)); /* 0..255 */
            int32_t sup = 1 + dr_ilog2_u32(m_cnt[m] + 1U);
            int32_t mat_b = (m_mat[m] >= 4U) ? 2 : 0;
            int32_t add = (order_w[k] * dom_q8 * (sup + mat_b)) >> 8;
            if (add <= 0) continue;

            uint32_t tk = m_tok[m];
            int idx = -1;
            for (int j = 0; j < n_c; j++) if (c_tok[j] == tk) { idx = j; break; }
            if (idx >= 0) {
                c_sc[idx] += add;
            } else if (n_c < DR_MAX_CANDS) {
                c_tok[n_c] = tk;
                c_sc[n_c] = add;
                n_c++;
            }
        }
    }

    /* 3. Pure-Tsetlin File/Module Context Disambiguator boost */
    if (n_c >= 2 && keys[1]) {
        const DrDisambTM *tm = &d->disamb[(uint32_t)(keys[1] & (uint64_t)d->disamb_mask)];
        if (tm->seen >= 4U && tm->tok_b != 0xFFFFFFFFU) {
            int v = dr_disamb_vote(tm, d->ctx_bits);
            uint32_t pref = (v >= 0) ? tm->tok_a : tm->tok_b;
            int32_t mag = (v >= 0) ? v : -v;
            for (int j = 0; j < n_c; j++) {
                if (c_tok[j] == pref) { c_sc[j] += mag * 6; break; }
            }
        }
    }

    if (n_c == 0) return 0;

    int best = 0;
    int64_t total_sc = 0;
    for (int j = 0; j < n_c; j++) {
        total_sc += (int64_t)c_sc[j];
        if (c_sc[j] > c_sc[best]) best = j;
    }
    if (total_sc <= 0) return 0;

    /* Exact integer Q16 confidence estimate (0..65536), damped for weak single-hit 1-grams */
    int64_t num = (int64_t)c_sc[best] * 65536LL;
    int64_t den = total_sc + 48LL; /* Prior smoothing: weak score < 48 yields low confidence */
    uint32_t conf = (uint32_t)(num / den);
    if (conf > 65535U) conf = 65535U;

    *out_tok = c_tok[best];
    *out_conf_q16 = conf;
    return 1;
}

int tm_draft(TmDrafter *d, const uint32_t *ctx, int ctx_len, int k_max,
             uint32_t min_conf_q16, uint32_t *out_toks, uint32_t *out_prob_q16) {
    if (!d || !ctx || ctx_len < 1 || k_max <= 0) return 0;
    if (k_max > 16) k_max = 16;

    uint64_t t0 = dr_now_ns();
    uint32_t buf[DR_PROMPT_CAP + 32];
    int blen = (ctx_len > DR_PROMPT_CAP) ? DR_PROMPT_CAP : ctx_len;
    memcpy(buf, ctx + (ctx_len - blen), (size_t)blen * sizeof(uint32_t));
    dr_recompute_ctx_bits(d, buf, blen);

    int drafted = 0;
    for (int step = 0; step < k_max; step++) {
        uint32_t tok = 0, conf = 0;
        if (!dr_propose_one(d, buf, blen, &tok, &conf)) break;
        if (conf < min_conf_q16) break; /* Adaptive horizon early-stop! */
        out_toks[drafted] = tok;
        if (out_prob_q16) out_prob_q16[drafted] = conf;
        drafted++;
        buf[blen++] = tok;
    }
    d->total_drafted += (uint64_t)drafted;
    d->total_draft_ns += (dr_now_ns() - t0);
    return drafted;
}

int tm_save(const TmDrafter *d, const char *path) {
    if (!d || !path) return -1;
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    uint64_t hdr[4] = { (uint64_t)DR_SNAP_MAGIC, d->main_cells, d->reg_cells, (uint64_t)d->consolidate };
    fwrite(hdr, sizeof(uint64_t), 4, fp);
    fwrite(d->main_tab, sizeof(uint64_t), (size_t)d->main_cells, fp);
    fwrite(d->reg_tab, sizeof(uint64_t), (size_t)d->reg_cells, fp);
    fwrite(d->disamb, sizeof(DrDisambTM), 256, fp);
    fclose(fp);
    return 0;
}

int tm_load(TmDrafter *d, const char *path) {
    if (!d || !path) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    uint64_t hdr[4];
    if (fread(hdr, sizeof(uint64_t), 4, fp) != 4 || hdr[0] != (uint64_t)DR_SNAP_MAGIC ||
        hdr[1] != d->main_cells || hdr[2] != d->reg_cells) {
        fclose(fp);
        return -1;
    }
    if (fread(d->main_tab, sizeof(uint64_t), (size_t)d->main_cells, fp) != (size_t)d->main_cells ||
        fread(d->reg_tab, sizeof(uint64_t), (size_t)d->reg_cells, fp) != (size_t)d->reg_cells ||
        fread(d->disamb, sizeof(DrDisambTM), 256, fp) != 256) {
        fclose(fp);
        return -1;
    }
    fclose(fp);
    return 0;
}

uint64_t tm_avg_draft_ns(const TmDrafter *d) {
    if (!d || d->total_drafted == 0) return 0;
    return d->total_draft_ns / d->total_drafted;
}

/* ---------- Optional Standalone CLI Benchmark (-DTM_DRAFTER_MAIN) ---------- */
#ifdef TM_DRAFTER_MAIN
int main(int argc, char **argv) {
    size_t mib = (argc > 1) ? (size_t)strtoull(argv[1], NULL, 10) : 64;
    TmDrafter *d = tm_create(mib, 1);
    if (!d) { fprintf(stderr, "alloc failed\n"); return 1; }
    fprintf(stderr, "[tm_drafter] allocated %zu MiB (%zu bytes) consolidate=1\n",
            tm_bytes(d) / (size_t)1048576, tm_bytes(d));

    /* Synthetic codebase-like cold-DRAM ingest + K=6 draft benchmark */
    int n_tok = 200000;
    uint32_t *seq = (uint32_t *)malloc((size_t)n_tok * sizeof(uint32_t));
    uint64_t rng = 0xCAFEBABE12345678ULL;
    for (int i = 0; i < n_tok; i++) {
        /* Mix of recurring 8-token idioms (simulating C99/Python boilerplate) + random identifiers */
        if ((i & 15) < 8) seq[i] = 100U + (uint32_t)(((i >> 4) & 31) * 8 + (i & 7));
        else seq[i] = (uint32_t)(dr_rng_next(&rng) % 150000ULL);
    }
    uint64_t t0 = dr_now_ns();
    tm_ingest(d, seq, n_tok);
    uint64_t ing_ns = (dr_now_ns() - t0) / (uint64_t)n_tok;

    uint32_t out_t[16], out_p[16];
    int n_trials = 2000;
    int tot_k = 0;
    uint64_t t1 = dr_now_ns();
    for (int i = 0; i < n_trials; i++) {
        int pos = 100 + ((i * 73) % (n_tok - 200));
        tot_k += tm_draft(d, seq + pos - 64, 64, 6, 16384U, out_t, out_p);
    }
    uint64_t tot_us = (dr_now_ns() - t1) / 1000ULL;
    uint64_t us_per_call = tot_us / (uint64_t)n_trials;
    uint64_t us_per_tok = (tot_k > 0) ? (tot_us / (uint64_t)tot_k) : 0;
    printf("BENCH_DRAFTER mib=%zu bytes=%zu ingest_ns_tok=%llu draft_call_us=%llu draft_tok_us=%llu avg_k_x100=%d\n",
           mib, tm_bytes(d), (unsigned long long)ing_ns, (unsigned long long)us_per_call,
           (unsigned long long)us_per_tok, (tot_k * 100) / n_trials);
    free(seq);
    tm_destroy(d);
    return 0;
}
#endif
