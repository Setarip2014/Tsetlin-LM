/*
 * tsetlin_v33_2_kernel.c
 *
 * Pure-Integer, Zero-FP, Zero-Backprop, Zero-Hash Sparse 3-Tier BS-CTM (`v33.2`).
 *
 * Three orthogonal upgrades over `v33.1`:
 *   1. `uint16[2]` sparse clause packing (4 B/clause vs 184 B/clause dense 23-word masks):
 *      - Fits 4,096 clauses in 16 KB (L1d-resident) instead of 753 KB (~0.79 MB saved at 4,608).
 *      - Empty clauses use sentinel literal `V332_EMPTY_LIT = 1472` (`xb[1472] = 0`); 1-literal
 *        clauses store `lit1 = lit0`. Evaluation is 100% branchless and bit-exact with dense
 *        bitmask evaluation (`max_abs_diff == 0`).
 *      - Optional prefix sharing (`share_from`): a band with `C <= C_src` can reuse the first
 *        `C` firing clauses of an earlier band with zero extra mask bytes and zero re-eval.
 *   2. 3-tier depth banding (`Band 0`: d0-3, <=15 nodes; `Band 1`: d4-7, <=240 nodes;
 *      `Band 2`: d8+, ~7,936 nodes), supporting `n_bands in {1, 2, 3}`.
 *   3. `v20`-style 4-head POPCNT induction on the binary tree (strictly causal, doc-reset):
 *      - H0u / H0b: Top-K=4 exact `t-1` unigram and `t-2,t-1` bigram/trigram matches.
 *      - H1: Top-K=4 exact `t-2` skip-gram matches weighted by POPCNT similarity to `c1`.
 *      - H2: Top-K=4 fuzzy semantic POPCNT matches minimizing `d(c_p, c1) + d(c_{p-1}, c2)/2`.
 *      - H3: O(1) per-node Bayesian Dirichlet-excess subtree document cache (`c1, c0` vs
 *        unigram prior `node_p1_q8[node]`, evaluated via integer `ln_q4` log-odds ratio;
 *        0 static model bytes beyond 1 B/node prior, ~32 KB runtime RAM).
 *      - Active-bitmask tracking skips diverged candidates down the tree; integer `ln_q4`
 *        log-odds aggregation avoids raw-count inflation.
 *
 * Strictly pure integer: 0 FP instructions in compiled shared object, 0 FP keywords.
 *
 * Compile:
 *   gcc -O3 -march=native -Wall -Wextra -Werror -shared -fPIC \
 *       -o /tmp/libtsetlin_v33_2.so tsetlin_v33_2_kernel.c
 */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define V332_NW_CTX      23
#define V332_NW_PAD      24
#define V332_EMPTY_LIT   (V332_NW_CTX * 64)  /* 1472: points to constant 0 in xb[] and x[23] */
#define V332_MAX_BANDS   3
#define V332_MAX_WIN     4096                /* power of 2; covers both attn_win and h3_win */
#define V332_MAX_DEPTH   24
#define V332_MAX_NODES   16384
#define V332_TOPK        4
#define V332_N_HEADS     5                   /* 0=H0u, 1=H0b, 2=H1, 3=H2, 4=H3 */
#define V332_W_CAP_Q6    8128                /* 127 * 64 */
#define V332_B_CAP_Q6    32768               /* 512 * 64 */
#define V332_SIG_HALF    512

/* -------------------------------------------------------------------------
 * 1. Exact Pure-Integer Primitives
 * ------------------------------------------------------------------------- */

static inline uint64_t v332_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t v332_xs64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static inline uint64_t v332_prob_mask(uint64_t *rng, int k) {
    if (k <= 0) return ~0ULL;
    if (k >= 64) return 0ULL;
    uint64_t m = v332_xs64(rng);
    for (int i = 1; i < k; i++) m &= v332_xs64(rng);
    return m;
}

static inline int32_t v332_clamp_i32(int32_t x, int32_t lo, int32_t hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline int16_t v332_clamp_i16(int32_t x, int32_t lo, int32_t hi) {
    if (x < lo) return (int16_t)lo;
    if (x > hi) return (int16_t)hi;
    return (int16_t)x;
}

static inline int32_t v332_q6_to_i8(int16_t w) {
    int32_t x = (int32_t)w;
    int32_t v = (x + 32 + (x >> 31)) >> 6;
    if (v < -127) return -127;
    if (v > 127) return 127;
    return v;
}

static inline int32_t v332_shr_trunc(int32_t x, int sh) {
    if (sh <= 0) return x;
    int32_t mask = (1 << sh) - 1;
    return (x + ((x >> 31) & mask)) >> sh;
}

static inline int32_t v332_shr8_stoch(int32_t prod, uint32_t r8) {
    if (prod >= 0) return (prod + (int32_t)r8) >> 8;
    return -((-prod + (int32_t)r8) >> 8);
}

static inline int32_t v332_sig_err_q8(int bit, int32_t v, const uint16_t *sig_lut) {
    int32_t idx = v332_clamp_i32(v, -V332_SIG_HALF, V332_SIG_HALF) + V332_SIG_HALF;
    int32_t p = (int32_t)sig_lut[idx];
    int32_t eq16 = bit ? (65536 - p) : -p;
    return v332_shr_trunc(eq16, 8);
}

/* Pure-integer natural log in Q4 (`round(16 * ln(x))`), accurate to <= 1 ULP for x >= 1. */
static const uint8_t V332_LN_FRAC_Q8[16] = {
    0, 16, 30, 44, 57, 70, 81, 93, 104, 114, 124, 134, 143, 152, 161, 169
};

static inline int32_t v332_ln_q4(uint32_t x) {
    if (x <= 1u) return 0;
    int e = 31 - __builtin_clz(x);
    uint32_t f = (e >= 4) ? ((x >> (e - 4)) & 15u) : ((x << (4 - e)) & 15u);
    int32_t q8 = e * 177 + ((e * 7) >> 4) + (int32_t)V332_LN_FRAC_Q8[f];
    return (q8 + 8) >> 4;
}

/* Unpack 23 uint64_t bitmasks into 1472 bytes (0 or 1), plus xb[1472] = 0 sentinel. */
static inline void v332_unpack_x_bytes(const uint64_t *x, int NW, uint8_t *xb) {
    uint64_t *dst = (uint64_t *)xb;
    for (int w = 0; w < NW; w++) {
        uint64_t v = x[w];
        for (int bi = 0; bi < 8; bi++) {
            uint64_t b = (v >> (bi * 8)) & 0xFFULL;
            uint64_t t = (b * 0x0101010101010101ULL) & 0x8040201008040201ULL;
            t += 0x00406070787C7E7FULL;
            dst[w * 8 + bi] = (t >> 7) & 0x0101010101010101ULL;
        }
    }
    xb[V332_EMPTY_LIT] = 0;
}

/* -------------------------------------------------------------------------
 * 2. Bit-Sliced 6-bit Tsetlin Automata (SWAR) + Live `uint16[2]` Sync
 * ------------------------------------------------------------------------- */

static inline void v332_ta6_inc_word(uint64_t *bp_c, uint64_t *inc_c, int NW, int w, uint64_t m) {
    if (!m) return;
    uint64_t *b0 = bp_c + 0 * NW + w;
    uint64_t *b1 = bp_c + 1 * NW + w;
    uint64_t *b2 = bp_c + 2 * NW + w;
    uint64_t *b3 = bp_c + 3 * NW + w;
    uint64_t *b4 = bp_c + 4 * NW + w;
    uint64_t *b5 = inc_c + w;
    uint64_t c = m & ~(*b0 & *b1 & *b2 & *b3 & *b4 & *b5);
    uint64_t t;
    t = *b0; *b0 = t ^ c; c &= t;
    t = *b1; *b1 = t ^ c; c &= t;
    t = *b2; *b2 = t ^ c; c &= t;
    t = *b3; *b3 = t ^ c; c &= t;
    t = *b4; *b4 = t ^ c; c &= t;
    *b5 ^= c;
}

static inline void v332_ta6_dec_word(uint64_t *bp_c, uint64_t *inc_c, int NW, int w, uint64_t m) {
    if (!m) return;
    uint64_t *b0 = bp_c + 0 * NW + w;
    uint64_t *b1 = bp_c + 1 * NW + w;
    uint64_t *b2 = bp_c + 2 * NW + w;
    uint64_t *b3 = bp_c + 3 * NW + w;
    uint64_t *b4 = bp_c + 4 * NW + w;
    uint64_t *b5 = inc_c + w;
    uint64_t b = m & (*b0 | *b1 | *b2 | *b3 | *b4 | *b5);
    uint64_t t;
    t = *b0; *b0 = t ^ b; b &= ~t;
    t = *b1; *b1 = t ^ b; b &= ~t;
    t = *b2; *b2 = t ^ b; b &= ~t;
    t = *b3; *b3 = t ^ b; b &= ~t;
    t = *b4; *b4 = t ^ b; b &= ~t;
    *b5 ^= b;
}

static inline void v332_ta6_set(uint64_t *bp_c, uint64_t *inc_c, int NW, int w, int bit_pos, int st) {
    uint64_t bit = 1ULL << bit_pos;
    uint64_t nbit = ~bit;
    for (int p = 0; p < 5; p++) {
        if ((st >> p) & 1) bp_c[p * NW + w] |= bit;
        else               bp_c[p * NW + w] &= nbit;
    }
    if ((st >> 5) & 1) inc_c[w] |= bit;
    else               inc_c[w] &= nbit;
}

static inline void v332_recount_clause(
    const uint64_t *inc_c, int w_lo, int w_hi,
    uint8_t *n_inc_c, uint16_t *lit0_c, uint16_t *lit1_c
) {
    int cnt = 0;
    uint16_t p0 = V332_EMPTY_LIT, p1 = V332_EMPTY_LIT;
    for (int w = w_lo; w < w_hi; w++) {
        uint64_t v = inc_c[w];
        while (v) {
            int b = __builtin_ctzll(v);
            v &= (v - 1);
            uint16_t idx = (uint16_t)(w * 64 + b);
            if (cnt == 0) p0 = idx;
            else if (cnt == 1) p1 = idx;
            cnt++;
        }
    }
    if (cnt == 0) { p0 = V332_EMPTY_LIT; p1 = V332_EMPTY_LIT; }
    else if (cnt == 1) { p1 = p0; }
    if (cnt > 255) cnt = 255;
    *n_inc_c = (uint8_t)cnt;
    *lit0_c = p0;
    *lit1_c = p1;
}

static inline int v332_pick_active_bit(
    const uint64_t *x, const uint64_t *inc_c, int w_lo, int w_hi,
    int *out_w, int *out_b, uint64_t *rng
) {
    int span = w_hi - w_lo;
    if (span <= 0) return 0;
    for (int tries = 0; tries < 16; tries++) {
        uint64_t r = v332_xs64(rng);
        int w = w_lo + (int)((r >> 8) % (uint64_t)span);
        uint64_t xw = x[w] & ~inc_c[w];
        if (!xw) continue;
        int pc = __builtin_popcountll(xw);
        int pick = (int)(r % (uint64_t)pc);
        while (pick > 0) { xw &= (xw - 1); pick--; }
        *out_w = w;
        *out_b = __builtin_ctzll(xw);
        return 1;
    }
    return 0;
}

static inline void v332_clause_type_ia(
    uint64_t *bp_c, uint64_t *inc_c, uint8_t *n_inc_c, uint16_t *lit0_c, uint16_t *lit1_c,
    int NW, int w_lo, int w_hi, const uint64_t *x, const uint64_t *nx,
    int l_max, int k_mem, int k_fgt, int k_reinf_drop, int boot_k, uint64_t *rng
) {
    int ni = (int)(*n_inc_c);
    if (ni == 0) {
        int tgt = (boot_k < l_max) ? boot_k : l_max;
        if (tgt < 1) tgt = 1;
        for (int a = 0; a < tgt; a++) {
            int bw = 0, bb = 0;
            if (v332_pick_active_bit(x, inc_c, w_lo, w_hi, &bw, &bb, rng)) {
                v332_ta6_set(bp_c, inc_c, NW, bw, bb, 32);
            }
        }
        v332_recount_clause(inc_c, w_lo, w_hi, n_inc_c, lit0_c, lit1_c);
        return;
    }
    int can_add = (ni < l_max);
    for (int w = w_lo; w < w_hi; w++) {
        uint64_t iw = inc_c[w];
        uint64_t m_reinf = iw & ~v332_prob_mask(rng, k_reinf_drop);
        uint64_t m_mem = 0ULL;
        if (can_add) {
            m_mem = (~iw) & x[w] & v332_prob_mask(rng, k_mem);
            uint64_t at31 = (~iw) & bp_c[0 * NW + w] & bp_c[1 * NW + w] &
                            bp_c[2 * NW + w] & bp_c[3 * NW + w] & bp_c[4 * NW + w];
            uint64_t cross = m_mem & at31;
            int room = l_max - ni;
            int nc = __builtin_popcountll(cross);
            if (nc > room) {
                uint64_t keep = 0ULL, tmp = cross;
                for (int r = 0; r < room && tmp; r++) {
                    uint64_t lsb = tmp & (~tmp + 1);
                    keep |= lsb;
                    tmp ^= lsb;
                }
                m_mem = (m_mem & ~cross) | keep;
                nc = room;
            }
            ni += nc;
            if (ni >= l_max) can_add = 0;
        }
        v332_ta6_inc_word(bp_c, inc_c, NW, w, m_reinf | m_mem);
        v332_ta6_dec_word(bp_c, inc_c, NW, w, (~iw) & nx[w] & v332_prob_mask(rng, k_fgt));
    }
    v332_recount_clause(inc_c, w_lo, w_hi, n_inc_c, lit0_c, lit1_c);
}

static inline void v332_clause_type_ib(
    uint64_t *bp_c, uint64_t *inc_c, uint8_t *n_inc_c, uint16_t *lit0_c, uint16_t *lit1_c,
    int NW, int w_lo, int w_hi, int k_ib, uint64_t *rng
) {
    if (*n_inc_c == 0) return;
    for (int w = w_lo; w < w_hi; w++) {
        v332_ta6_dec_word(bp_c, inc_c, NW, w, v332_prob_mask(rng, k_ib));
    }
    v332_recount_clause(inc_c, w_lo, w_hi, n_inc_c, lit0_c, lit1_c);
}

static inline void v332_clause_type_ii(
    uint64_t *bp_c, uint64_t *inc_c, uint8_t *n_inc_c, uint16_t *lit0_c, uint16_t *lit1_c,
    int NW, int w_lo, int w_hi, const uint64_t *nx, int l_max, int k_t2, uint64_t *rng
) {
    int ni = (int)(*n_inc_c);
    if (ni == 0 || ni >= l_max) return;
    for (int w = w_lo; w < w_hi && ni < l_max; w++) {
        uint64_t iw = inc_c[w];
        uint64_t m = (~iw) & nx[w] & v332_prob_mask(rng, k_t2);
        if (!m) continue;
        uint64_t at31 = (~iw) & bp_c[0 * NW + w] & bp_c[1 * NW + w] &
                        bp_c[2 * NW + w] & bp_c[3 * NW + w] & bp_c[4 * NW + w];
        uint64_t cross = m & at31;
        int room = l_max - ni;
        int nc = __builtin_popcountll(cross);
        if (nc > room) {
            uint64_t keep = 0ULL, tmp = cross;
            for (int r = 0; r < room && tmp; r++) {
                uint64_t lsb = tmp & (~tmp + 1);
                keep |= lsb;
                tmp ^= lsb;
            }
            m = (m & ~cross) | keep;
            nc = room;
        }
        ni += nc;
        v332_ta6_inc_word(bp_c, inc_c, NW, w, m);
    }
    v332_recount_clause(inc_c, w_lo, w_hi, n_inc_c, lit0_c, lit1_c);
}

void v332_init_ta6_c(
    int32_t C, int32_t init_state, int32_t jitter, uint64_t seed,
    const uint8_t *w_lo, const uint8_t *w_hi,
    uint64_t *bp, uint64_t *inc, uint8_t *n_inc, uint16_t *lit0, uint16_t *lit1
) {
    const int NW = V332_NW_CTX;
    memset(bp, 0, (size_t)C * 5 * NW * sizeof(uint64_t));
    memset(inc, 0, (size_t)C * NW * sizeof(uint64_t));
    uint64_t rng = seed ? seed : 0x123456789ABCDEF0ULL;
    for (int c = 0; c < C; c++) {
        uint64_t *bp_c = bp + (size_t)c * 5 * NW;
        uint64_t *inc_c = inc + (size_t)c * NW;
        int wl = (int)w_lo[c], wh = (int)w_hi[c];
        for (int w = wl; w < wh; w++) {
            for (int b = 0; b < 64; b++) {
                int st = init_state;
                if (jitter > 0) st -= (int)(v332_xs64(&rng) % (uint64_t)(jitter + 1));
                v332_ta6_set(bp_c, inc_c, NW, w, b, v332_clamp_i32(st, 0, 63));
            }
        }
        v332_recount_clause(inc_c, wl, wh, &n_inc[c], &lit0[c], &lit1[c]);
    }
}

void v332_sync_sparse_from_inc_c(
    int32_t C, const uint8_t *w_lo, const uint8_t *w_hi,
    const uint64_t *inc, uint8_t *n_inc, uint16_t *lit0, uint16_t *lit1
) {
    for (int c = 0; c < C; c++) {
        v332_recount_clause(inc + (size_t)c * V332_NW_CTX, (int)w_lo[c], (int)w_hi[c],
                            &n_inc[c], &lit0[c], &lit1[c]);
    }
}

/* -------------------------------------------------------------------------
 * 3. Streaming Context + 4-Head POPCNT Induction + O(1) Subtree Cache (H3)
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t cnt_f[64];
    int32_t cnt_m[64];
    int32_t cnt_s[64];
    uint8_t bloom_age[48];
    uint8_t parity_bits;
    uint32_t dist_nl;
    uint32_t dist_doc;
    uint16_t ring_tok[V332_MAX_WIN];
    uint64_t ring_c64[V332_MAX_WIN];
    int32_t  ring_len;
    int32_t  ring_pos;
    /* H3 O(1) per-node subtree document cache (runtime scratch RAM only, 0 static bytes) */
    uint16_t cache_c0[V332_MAX_NODES];
    uint16_t cache_c1[V332_MAX_NODES];
    uint16_t h3_ring[V332_MAX_WIN];
    int32_t  h3_len;
    int32_t  h3_pos;
} V332Ctx;

typedef struct {
    uint16_t tok[4][V332_TOPK];   /* 0=H0u, 1=H0b, 2=H1, 3=H2 */
    int16_t  wt[4][V332_TOPK];
    int16_t  sc[4][V332_TOPK];
    uint8_t  cnt[4];
    /* Legacy 1-head copy (exact v33.1) */
    int32_t  leg_ex_tok;
    int32_t  leg_ex_big;
    int32_t  leg_fz_tok;
} V332AttnCands;

static inline void v332_ctx_reset(V332Ctx *st, int n_nodes, int use_h3) {
    memset(st->cnt_f, 0, sizeof(st->cnt_f));
    memset(st->cnt_m, 0, sizeof(st->cnt_m));
    memset(st->cnt_s, 0, sizeof(st->cnt_s));
    memset(st->bloom_age, 0, sizeof(st->bloom_age));
    st->parity_bits = 0;
    st->dist_nl = 0;
    st->dist_doc = 0;
    st->ring_len = 0;
    st->ring_pos = 0;
    if (use_h3) {
        if (st->h3_len > 0 || st->h3_pos > 0) {
            memset(st->cache_c0, 0, (size_t)n_nodes * sizeof(uint16_t));
            memset(st->cache_c1, 0, (size_t)n_nodes * sizeof(uint16_t));
        }
        st->h3_len = 0;
        st->h3_pos = 0;
    }
}

static inline uint64_t v332_pack_sign64(const int32_t *cnt) {
    uint64_t out = 0ULL;
    for (int b = 0; b < 64; b++) if (cnt[b] > 0) out |= (1ULL << b);
    return out;
}

static inline void v332_h3_add_tok(
    V332Ctx *st, uint16_t tok, int delta, int MD,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits
) {
    int pl = (int)path_len[tok];
    const int32_t *pn = path_nodes + (size_t)tok * MD;
    const uint8_t *pb = path_bits + (size_t)tok * MD;
    if (delta > 0) {
        for (int d = 0; d < pl; d++) {
            int32_t nd = pn[d];
            if (pb[d]) { if (st->cache_c1[nd] < 65000) st->cache_c1[nd]++; }
            else       { if (st->cache_c0[nd] < 65000) st->cache_c0[nd]++; }
        }
    } else {
        for (int d = 0; d < pl; d++) {
            int32_t nd = pn[d];
            if (pb[d]) { if (st->cache_c1[nd] > 0) st->cache_c1[nd]--; }
            else       { if (st->cache_c0[nd] > 0) st->cache_c0[nd]--; }
        }
    }
}

static inline void v332_ctx_push(
    V332Ctx *st, uint16_t tok, uint64_t c64,
    const uint16_t *tok_bloom, uint8_t is_content,
    const uint16_t *parity_toks, uint16_t nl_id,
    int use_h3, int h3_win, int h3_content_only, int MD,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits
) {
    st->ring_tok[st->ring_pos] = tok;
    st->ring_c64[st->ring_pos] = c64;
    st->ring_pos = (st->ring_pos + 1) & (V332_MAX_WIN - 1);
    if (st->ring_len < V332_MAX_WIN) st->ring_len++;
    st->dist_doc++;
    if (tok == nl_id) { st->dist_nl = 0; st->parity_bits ^= 0x08; }
    else st->dist_nl++;
    for (int p = 0; p < 3; p++) {
        if (tok == parity_toks[p]) st->parity_bits ^= (uint8_t)(1u << p);
    }
    if (use_h3 && (!h3_content_only || is_content)) {
        if (h3_win > 0 && h3_win <= V332_MAX_WIN) {
            if (st->h3_len >= h3_win) {
                uint16_t old = st->h3_ring[st->h3_pos];
                v332_h3_add_tok(st, old, -1, MD, path_len, path_nodes, path_bits);
            } else {
                st->h3_len++;
            }
            st->h3_ring[st->h3_pos] = tok;
            st->h3_pos++;
            if (st->h3_pos >= h3_win) st->h3_pos = 0;
            v332_h3_add_tok(st, tok, +1, MD, path_len, path_nodes, path_bits);
        } else {
            /* Full-document cache (resets on doc boundary) */
            st->h3_pos = 1;
            v332_h3_add_tok(st, tok, +1, MD, path_len, path_nodes, path_bits);
        }
    }
    for (int b = 0; b < 64; b++) {
        int32_t sgn = ((c64 >> b) & 1ULL) ? 16 : -16;
        int32_t cf = st->cnt_f[b];
        st->cnt_f[b] = cf - v332_shr_trunc(cf, 3) + sgn;
        int32_t cm = st->cnt_m[b];
        st->cnt_m[b] = cm - v332_shr_trunc(cm, 5) + sgn;
        if (is_content) {
            int32_t cs = st->cnt_s[b];
            st->cnt_s[b] = cs - v332_shr_trunc(cs, 7) + sgn;
        }
    }
    for (int b = 0; b < 48; b++) if (st->bloom_age[b] > 0) st->bloom_age[b]--;
    if (is_content) {
        st->bloom_age[tok_bloom[(size_t)tok * 4 + 0] % 48] = 16;
        st->bloom_age[tok_bloom[(size_t)tok * 4 + 1] % 48] = 16;
    }
}

/* Insert candidate into descending-score top-K list (K=4).
 * If same `tok` already exists, merge weight instead of duplicating. */
static inline void v332_topk_ins(V332AttnCands *ac, int h, uint16_t tok, int16_t sc, int16_t wt) {
    int n = (int)ac->cnt[h];
    for (int k = 0; k < n; k++) {
        if (ac->tok[h][k] == tok) {
            int32_t nw = (int32_t)ac->wt[h][k] + (int32_t)wt;
            ac->wt[h][k] = (int16_t)(nw > 2048 ? 2048 : nw);
            if (sc > ac->sc[h][k]) ac->sc[h][k] = sc;
            return;
        }
    }
    if (n < V332_TOPK) {
        int pos = n;
        while (pos > 0 && sc > ac->sc[h][pos - 1]) {
            ac->tok[h][pos] = ac->tok[h][pos - 1];
            ac->sc[h][pos]  = ac->sc[h][pos - 1];
            ac->wt[h][pos]  = ac->wt[h][pos - 1];
            pos--;
        }
        ac->tok[h][pos] = tok;
        ac->sc[h][pos]  = sc;
        ac->wt[h][pos]  = wt;
        ac->cnt[h] = (uint8_t)(n + 1);
    } else if (sc > ac->sc[h][V332_TOPK - 1]) {
        int pos = V332_TOPK - 1;
        while (pos > 0 && sc > ac->sc[h][pos - 1]) {
            ac->tok[h][pos] = ac->tok[h][pos - 1];
            ac->sc[h][pos]  = ac->sc[h][pos - 1];
            ac->wt[h][pos]  = ac->wt[h][pos - 1];
            pos--;
        }
        ac->tok[h][pos] = tok;
        ac->sc[h][pos]  = sc;
        ac->wt[h][pos]  = wt;
    }
}

static inline void v332_ctx_extract(
    const V332Ctx *st, const uint16_t *tok_bloom, const uint8_t *tok_tier,
    const uint64_t *tok_c64, int attn_win, int h2_win, int head_mask,
    uint64_t *x, uint64_t *nx, V332AttnCands *ac
) {
    const int WM = V332_MAX_WIN - 1;
    for (int w = 0; w < V332_NW_CTX; w++) x[w] = 0ULL;
    x[V332_NW_CTX] = 0ULL;
    ac->cnt[0] = ac->cnt[1] = ac->cnt[2] = ac->cnt[3] = 0;
    ac->leg_ex_tok = -1; ac->leg_ex_big = 0; ac->leg_fz_tok = -1;
    if (st->ring_len <= 0) {
        if (nx) for (int w = 0; w < V332_NW_CTX; w++) nx[w] = ~0ULL;
        return;
    }
    int len = st->ring_len, rp = st->ring_pos;
    int i1 = (rp - 1) & WM;
    uint16_t t1 = st->ring_tok[i1];
    uint64_t c1 = st->ring_c64[i1];
    x[0] = c1; x[1] = ~c1;
    const uint16_t *bl1 = tok_bloom + (size_t)t1 * 4;
    for (int k = 0; k < 4; k++) x[2 + (bl1[k] >> 6)] |= (1ULL << (bl1[k] & 63));

    uint16_t t2 = 0, t3 = 0;
    uint64_t c2 = 0ULL;
    if (len >= 2) {
        int i2 = (rp - 2) & WM;
        t2 = st->ring_tok[i2]; c2 = st->ring_c64[i2];
        x[4] = c2; x[5] = ~c2;
        const uint16_t *bl2 = tok_bloom + (size_t)t2 * 4;
        for (int k = 0; k < 4; k++) x[6 + (bl2[k] >> 6)] |= (1ULL << (bl2[k] & 63));
    }
    if (len >= 3) {
        int i3 = (rp - 3) & WM;
        t3 = st->ring_tok[i3];
        uint64_t c3 = st->ring_c64[i3];
        x[8] = c3; x[9] = ~c3;
    }
    if (len >= 4) {
        uint64_t c4 = st->ring_c64[(rp - 4) & WM];
        x[10] = c4; x[11] = ~c4;
    }

    uint64_t sf = v332_pack_sign64(st->cnt_f);
    uint64_t sm = v332_pack_sign64(st->cnt_m);
    uint64_t ss = v332_pack_sign64(st->cnt_s);
    x[12] = sf; x[13] = ~sf;
    x[14] = sm; x[15] = ~sm;
    x[16] = ss; x[17] = ~ss;
    uint64_t meta = 0ULL;
    for (int b = 0; b < 48; b++) if (st->bloom_age[b] > 0) meta |= (1ULL << b);
    meta |= ((uint64_t)(st->parity_bits & 0x0F)) << 48;
    uint32_t dn = st->dist_nl, dd = st->dist_doc;
    if (dn >= 1)   meta |= (1ULL << 52);
    if (dn >= 4)   meta |= (1ULL << 53);
    if (dn >= 12)  meta |= (1ULL << 54);
    if (dn >= 32)  meta |= (1ULL << 55);
    if (dd >= 8)   meta |= (1ULL << 56);
    if (dd >= 32)  meta |= (1ULL << 57);
    if (dd >= 128) meta |= (1ULL << 58);
    if (dd >= 512) meta |= (1ULL << 59);
    uint8_t tr = tok_tier[t1];
    for (int k = 0; k < 4; k++) if (tr >= k) meta |= (1ULL << (60 + k));
    x[18] = meta;

    int eff_len = (len < attn_win) ? len : attn_win;
    if (eff_len >= 3) {
        int max_off = eff_len - 2;
        if (head_mask < 0) {
            /* Legacy v33.1 exact 1-head copy */
            int be = -1, bb = 0, bf = -1, bd = 999;
            for (int off = 1; off <= max_off; off++) {
                int p = (rp - 1 - off) & WM;
                int pn = (p + 1) & WM;
                if (st->ring_tok[p] == t1) {
                    int ib = (st->ring_tok[(p - 1) & WM] == t2) ? 1 : 0;
                    if (be < 0 || (ib && !bb)) { be = pn; bb = ib; }
                } else {
                    int d = __builtin_popcountll(st->ring_c64[p] ^ c1);
                    if (d < 20) {
                        d += (__builtin_popcountll(st->ring_c64[(p - 1) & WM] ^ c2) >> 1);
                        if (d < bd) { bd = d; bf = pn; }
                    }
                }
            }
            if (be >= 0) {
                ac->leg_ex_tok = (int32_t)st->ring_tok[be];
                ac->leg_ex_big = bb;
                x[19] = st->ring_c64[be]; x[20] = ~st->ring_c64[be];
            }
            if (bf >= 0) {
                ac->leg_fz_tok = (int32_t)st->ring_tok[bf];
                x[21] = st->ring_c64[bf]; x[22] = ~st->ring_c64[bf];
            }
        } else {
            /* v20-style 4-head POPCNT induction (top-K=4 per head).
             * Pass 1 scans exact uint16 token IDs up to attn_win (no ring_c64 reads on misses).
             * Pass 2 scans fuzzy POPCNT64 up to h2_win (<= attn_win) for H2 and best_fz. */
            const uint16_t *rt = st->ring_tok;
            const uint64_t *rc = st->ring_c64;
            int do_h1 = (head_mask & 2) != 0;
            int do_h2 = (head_mask & 4) != 0;
            int best_ex_p = -1, best_ex_big = 0, best_fz_p = -1, best_fz_d = 999;
            for (int off = 1; off <= max_off; off++) {
                int p = (rp - 1 - off) & WM;
                uint16_t tp = rt[p];
                if (tp == t1) {
                    int pm1 = (p - 1) & WM;
                    int pn = (p + 1) & WM;
                    int is_big = (rt[pm1] == t2) ? 1 : 0;
                    if (best_ex_p < 0 || (is_big && !best_ex_big)) {
                        best_ex_p = pn; best_ex_big = is_big;
                    }
                    uint16_t cand = rt[pn];
                    int16_t rec = (int16_t)(off >> 4);
                    if (is_big) {
                        int is_tri = (len >= 4 && off <= eff_len - 3 && rt[(p - 2) & WM] == t3) ? 1 : 0;
                        int16_t sc = (int16_t)((is_tri ? 160 : 96) - rec);
                        int16_t wt = (int16_t)(is_tri ? 64 : 32);
                        v332_topk_ins(ac, 1, cand, sc, wt);
                    } else {
                        int16_t sc = (int16_t)(64 - rec);
                        int16_t wt = (int16_t)(rec < 4 ? 20 : (rec < 16 ? 14 : 10));
                        v332_topk_ins(ac, 0, cand, sc, wt);
                    }
                } else if (do_h1) {
                    int pm1 = (p - 1) & WM;
                    if (rt[pm1] == t2) {
                        int pn = (p + 1) & WM;
                        int d1 = __builtin_popcountll(rc[p] ^ c1);
                        int16_t sim = (int16_t)(64 - d1);
                        int16_t sc = (int16_t)(sim * 2 - (off >> 5));
                        int16_t wt = (int16_t)(d1 < 16 ? 28 : (d1 < 28 ? 16 : 8));
                        v332_topk_ins(ac, 2, rt[pn], sc, wt);
                    }
                }
            }
            int eff_h2 = (h2_win > 0 && h2_win < eff_len) ? h2_win : eff_len;
            int max_off_h2 = eff_h2 - 2;
            int worst_h2_d = 28;
            for (int off = 1; off <= max_off_h2; off++) {
                int p = (rp - 1 - off) & WM;
                if (rt[p] == t1) continue;
                int d1 = __builtin_popcountll(rc[p] ^ c1);
                if (d1 < 22 && (d1 < worst_h2_d || d1 < best_fz_d)) {
                    int pm1 = (p - 1) & WM;
                    int d = d1 + (__builtin_popcountll(rc[pm1] ^ c2) >> 1);
                    int pn = (p + 1) & WM;
                    if (d < best_fz_d) { best_fz_d = d; best_fz_p = pn; }
                    if (do_h2 && d < 28) {
                        int16_t sc = (int16_t)((28 - d) * 8 - (off >> 6));
                        int16_t wt = (int16_t)(28 - d);
                        v332_topk_ins(ac, 3, rt[pn], sc, wt);
                        if (ac->cnt[3] == V332_TOPK) {
                            int wd = 28 - (ac->sc[3][V332_TOPK - 1] >> 3);
                            if (wd < worst_h2_d) worst_h2_d = wd;
                        }
                    }
                }
            }
            if (best_ex_p >= 0) {
                uint64_t ce = tok_c64[st->ring_tok[best_ex_p]];
                x[19] = ce; x[20] = ~ce;
            }
            if (best_fz_p >= 0) {
                uint64_t cf = tok_c64[st->ring_tok[best_fz_p]];
                x[21] = cf; x[22] = ~cf;
            }
        }
    }
    if (nx) {
        for (int w = 0; w < V332_NW_CTX; w++) nx[w] = ~x[w];
    }
}

/* Compute exact pure-integer log-odds votes `hv[0..4]` at `(d, node)` with active-mask pruning. */
static inline void v332_head_votes(
    const V332Ctx *st, const V332AttnCands *ac, int head_mask,
    int d, int32_t node, int MD,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits,
    const uint8_t *node_p1_q8, int h3_scale, int h3_smooth_q8,
    uint8_t act[4], int32_t hv[V332_N_HEADS]
) {
    hv[0] = hv[1] = hv[2] = hv[3] = hv[4] = 0;
    static const uint8_t HBIT[4] = {1u, 1u, 2u, 4u};
    for (int h = 0; h < 4; h++) {
        uint8_t m = act[h];
        if (!m || !((uint8_t)head_mask & HBIT[h])) continue;
        int32_t pw = 0, nw = 0;
        uint8_t keep = m;
        while (m) {
            int k = __builtin_ctz(m);
            m &= (uint8_t)(m - 1);
            uint16_t ct = ac->tok[h][k];
            if (d < (int)path_len[ct] && path_nodes[(size_t)ct * MD + d] == node) {
                if (path_bits[(size_t)ct * MD + d]) pw += ac->wt[h][k];
                else                                nw += ac->wt[h][k];
            } else {
                keep &= (uint8_t)~(1u << k);
            }
        }
        act[h] = keep;
        if (pw | nw) {
            hv[h] = v332_clamp_i32(v332_ln_q4((uint32_t)(pw + 16)) - v332_ln_q4((uint32_t)(nw + 16)), -64, 64);
        }
    }
    if (head_mask & 8) {
        uint32_t c0 = st->cache_c0[node];
        uint32_t c1 = st->cache_c1[node];
        if (c0 | c1) {
            uint32_t p1 = (uint32_t)node_p1_q8[node];
            uint32_t p0 = 256u - p1;
            uint32_t a1 = (p1 * (uint32_t)h3_smooth_q8) >> 8;
            uint32_t a0 = (p0 * (uint32_t)h3_smooth_q8) >> 8;
            if (a1 < 1u) a1 = 1u;
            if (a0 < 1u) a0 = 1u;
            uint32_t sc = (uint32_t)h3_scale;
            int32_t post = v332_ln_q4(c1 * sc + a1) - v332_ln_q4(c0 * sc + a0);
            int32_t pri  = v332_ln_q4(a1) - v332_ln_q4(a0);
            hv[4] = v332_clamp_i32(post - pri, -64, 64);
        }
    }
}

static inline int32_t v332_leg_copy_sgn(
    int32_t cand_tok, int d, int32_t node, int MD,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits
) {
    if (cand_tok < 0 || d >= (int)path_len[cand_tok]) return 0;
    if (path_nodes[(size_t)cand_tok * MD + d] != node) return 0;
    return path_bits[(size_t)cand_tok * MD + d] ? 1 : -1;
}

/* -------------------------------------------------------------------------
 * 4. Band Descriptor + Branchless Sparse Clause Evaluator
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t n_nodes;
    int32_t C;
    int32_t share_from;   /* -1 = dedicated clauses; 0/1 = reuse prefix [0..C) of that band */
    int32_t share_ta_cred;/* 1 = accumulate TA credit back into source band when shared */
    int32_t w_rsh;
    int32_t step_w;
    int32_t step_b;
    int32_t freeze_ta;
    int32_t ta_skip;
    int32_t k_mem, k_fgt, k_ib, k_t2, k_reinf, boot_k, k_ib_cl;
    int32_t l1_shr;

    uint8_t  *w_lo;
    uint8_t  *w_hi;
    uint8_t  *l_max;
    uint64_t *bp;
    uint64_t *inc;
    uint8_t  *n_inc;
    uint16_t *lit0;       /* [C] packed sparse literal 0 (V332_EMPTY_LIT if empty) */
    uint16_t *lit1;       /* [C] packed sparse literal 1 (=lit0 if 1-literal) */

    int16_t  *W_q6;       /* [n_nodes, C] */
    int32_t  *b_q6;       /* [n_nodes] */
    uint32_t *node_hits;  /* [n_nodes] */

    int8_t   *W_8;        /* [n_nodes, C] */
    int32_t  *b8;         /* [n_nodes] */
    uint64_t *stats;      /* [8] */
} V332Band;

/* Branchless L1d-resident sparse clause eval (requires `fire` capacity >= C + 1). */
static inline int v332_eval_sparse(
    int C, const uint16_t * restrict lit0, const uint16_t * restrict lit1,
    const uint8_t * restrict xb, uint16_t * restrict fire
) {
    int nf = 0;
    int c = 0;
    for (; c + 3 < C; c += 4) {
        uint8_t f0 = xb[lit0[c]]     & xb[lit1[c]];
        fire[nf] = (uint16_t)c;       nf += (int)f0;
        uint8_t f1 = xb[lit0[c + 1]] & xb[lit1[c + 1]];
        fire[nf] = (uint16_t)(c + 1); nf += (int)f1;
        uint8_t f2 = xb[lit0[c + 2]] & xb[lit1[c + 2]];
        fire[nf] = (uint16_t)(c + 2); nf += (int)f2;
        uint8_t f3 = xb[lit0[c + 3]] & xb[lit1[c + 3]];
        fire[nf] = (uint16_t)(c + 3); nf += (int)f3;
    }
    for (; c < C; c++) {
        fire[nf] = (uint16_t)c;
        nf += (int)(xb[lit0[c]] & xb[lit1[c]]);
    }
    return nf;
}

static inline int v332_eval_sparse_with_empty(
    int C, const uint16_t * restrict lit0, const uint16_t * restrict lit1,
    const uint8_t * restrict xb, uint16_t * restrict fire,
    uint16_t * restrict empty, int *out_ne
) {
    int nf = 0, ne = 0;
    for (int c = 0; c < C; c++) {
        uint16_t l0 = lit0[c];
        if (l0 == V332_EMPTY_LIT) {
            empty[ne++] = (uint16_t)c;
            continue;
        }
        fire[nf] = (uint16_t)c;
        nf += (int)(xb[l0] & xb[lit1[c]]);
    }
    *out_ne = ne;
    return nf;
}

/* Dense reference evaluator (for exact bit-parity verification against sparse eval). */
static inline int v332_eval_dense_ref(
    int C, const uint64_t *inc, const uint8_t *n_inc, const uint64_t *nx, uint16_t *fire
) {
    int nf = 0;
    for (int c = 0; c < C; c++) {
        if (n_inc[c] == 0) continue;
        const uint64_t *mc = inc + (size_t)c * V332_NW_CTX;
        uint64_t bad = 0ULL;
        for (int w = 0; w < V332_NW_CTX; w++) bad |= (mc[w] & nx[w]);
        if (!bad) fire[nf++] = (uint16_t)c;
    }
    return nf;
}

/* 4-way unrolled int8 gather (breaks loop-carried add dependency chain). */
static inline int32_t v332_dot_i8(const int8_t * restrict w, const uint16_t * restrict fire, int nf) {
    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    int i = 0;
    for (; i + 3 < nf; i += 4) {
        a0 += (int32_t)w[fire[i]];
        a1 += (int32_t)w[fire[i + 1]];
        a2 += (int32_t)w[fire[i + 2]];
        a3 += (int32_t)w[fire[i + 3]];
    }
    int32_t acc = (a0 + a1) + (a2 + a3);
    for (; i < nf; i++) acc += (int32_t)w[fire[i]];
    return acc;
}

static inline int32_t v332_dot_q6(const int16_t * restrict w, const uint16_t * restrict fire, int nf) {
    int32_t acc = 0;
    for (int i = 0; i < nf; i++) acc += v332_q6_to_i8(w[fire[i]]);
    return acc;
}

/* Count prefix of sorted `fire[0..nf-1]` with value `< limit`. */
static inline int v332_count_lt(const uint16_t *fire, int nf, uint16_t limit) {
    int lo = 0, hi = nf;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (fire[mid] < limit) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

/* -------------------------------------------------------------------------
 * 5. Training Epoch
 * ------------------------------------------------------------------------- */

void v332_train_epoch_c(
    int32_t N, const uint16_t *ids, const uint8_t *reset,
    int32_t MD, int32_t n_nodes_tot,
    int32_t attn_win, int32_t h2_win, int32_t head_mask, int32_t step_copy,
    int32_t h3_win, int32_t h3_content_only, int32_t h3_scale, int32_t h3_smooth_q8,
    int32_t n_bands, V332Band *bands,
    const uint8_t *node_band, const int32_t *node_bidx, const uint8_t *node_p1_q8,
    const uint64_t *tok_c64, const uint16_t *tok_bloom, const uint8_t *is_content,
    const uint8_t *tok_tier, const uint16_t *parity_toks, uint16_t nl_id,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits,
    const uint16_t *sig_lut,
    int32_t *w_head_q6,   /* [V332_N_HEADS * MD] for head_mask >= 0 */
    int32_t *w_copy_q6,   /* [3 * MD] for legacy head_mask < 0 */
    uint64_t seed
) {
    V332Ctx *st = (V332Ctx *)calloc(1, sizeof(V332Ctx));
    int use_h3 = (head_mask >= 0 && (head_mask & 8)) ? 1 : 0;
    uint64_t rng = seed ? seed : 0xCAFEBABE12345678ULL;

    uint16_t *fire_own[V332_MAX_BANDS] = {NULL, NULL, NULL};
    uint16_t *empty_own[V332_MAX_BANDS] = {NULL, NULL, NULL};
    int32_t  *cred_own[V332_MAX_BANDS] = {NULL, NULL, NULL};
    const uint16_t *fire_ptr[V332_MAX_BANDS] = {NULL, NULL, NULL};
    int nf[V332_MAX_BANDS] = {0, 0, 0};
    int ne[V332_MAX_BANDS] = {0, 0, 0};
    int best_u[V332_MAX_BANDS];
    int32_t best_err[V332_MAX_BANDS], best_abs[V332_MAX_BANDS];
    uint64_t sum_f[V332_MAX_BANDS] = {0, 0, 0};

    for (int bi = 0; bi < n_bands; bi++) {
        if (bands[bi].share_from < 0 && bands[bi].C > 0) {
            fire_own[bi]  = (uint16_t *)malloc((size_t)(bands[bi].C + 1) * sizeof(uint16_t));
            empty_own[bi] = (uint16_t *)malloc((size_t)(bands[bi].C + 1) * sizeof(uint16_t));
            cred_own[bi]  = (int32_t *)calloc((size_t)bands[bi].C, sizeof(int32_t));
        }
    }

    uint64_t x[V332_NW_PAD], nx[V332_NW_PAD];
    uint8_t xb[V332_EMPTY_LIT + 16] __attribute__((aligned(16)));
    uint64_t n_tok = 0;

    for (int32_t t = 0; t < N; t++) {
        if (reset[t]) v332_ctx_reset(st, n_nodes_tot, use_h3);
        uint16_t y = ids[t];
        if (st->ring_len > 0) {
            V332AttnCands ac;
            int any_dt = 0;
            for (int bi = 0; bi < n_bands; bi++) {
                if (bands[bi].share_from < 0 && !bands[bi].freeze_ta && bands[bi].ta_skip > 0 && (t % bands[bi].ta_skip) == 0) {
                    any_dt = 1;
                }
            }
            v332_ctx_extract(st, tok_bloom, tok_tier, tok_c64, attn_win, h2_win, head_mask,
                             x, any_dt ? nx : NULL, &ac);
            v332_unpack_x_bytes(x, V332_NW_CTX, xb);
            n_tok++;

            for (int bi = 0; bi < n_bands; bi++) {
                V332Band *b = &bands[bi];
                best_u[bi] = -1; best_err[bi] = 0; best_abs[bi] = -1;
                if (b->share_from < 0) {
                    int dt = (!b->freeze_ta && b->ta_skip > 0 && (t % b->ta_skip) == 0);
                    if (dt) {
                        nf[bi] = v332_eval_sparse_with_empty(b->C, b->lit0, b->lit1, xb, fire_own[bi], empty_own[bi], &ne[bi]);
                        for (int i = 0; i < nf[bi]; i++) cred_own[bi][fire_own[bi][i]] = 0;
                    } else {
                        nf[bi] = v332_eval_sparse(b->C, b->lit0, b->lit1, xb, fire_own[bi]);
                        ne[bi] = 0;
                    }
                    fire_ptr[bi] = fire_own[bi];
                } else {
                    int src = b->share_from;
                    fire_ptr[bi] = fire_ptr[src];
                    nf[bi] = (b->C >= bands[src].C) ? nf[src] : v332_count_lt(fire_ptr[src], nf[src], (uint16_t)b->C);
                    ne[bi] = 0;
                }
                sum_f[bi] += (uint64_t)nf[bi];
            }

            uint8_t act[4];
            for (int h = 0; h < 4; h++) act[h] = (uint8_t)((1u << ac.cnt[h]) - 1u);

            int plen = (int)path_len[y];
            const int32_t *pn = path_nodes + (size_t)y * MD;
            const uint8_t *pb = path_bits + (size_t)y * MD;

            for (int d = 0; d < plen; d++) {
                int32_t node = pn[d];
                int bi = (int)node_band[node];
                int32_t u = node_bidx[node];
                V332Band *b = &bands[bi];
                const uint16_t *fp = fire_ptr[bi];
                int nfi = nf[bi];
                int16_t *wrow = b->W_q6 + (size_t)u * b->C;

                int32_t acc = v332_dot_q6(wrow, fp, nfi);
                int32_t v = (b->b_q6[u] >> 6) + v332_shr_trunc(acc, b->w_rsh);

                int32_t hv[V332_N_HEADS];
                int32_t se = 0, sf = 0;
                int es = 0, fs = 0;
                if (head_mask < 0) {
                    es = (ac.leg_ex_big ? 1 : 0) * MD + d;
                    fs = 2 * MD + d;
                    se = v332_leg_copy_sgn(ac.leg_ex_tok, d, node, MD, path_len, path_nodes, path_bits);
                    sf = v332_leg_copy_sgn(ac.leg_fz_tok, d, node, MD, path_len, path_nodes, path_bits);
                    if (se) v += (w_copy_q6[es] >> 6) * se;
                    if (sf) v += (w_copy_q6[fs] >> 6) * sf;
                } else {
                    v332_head_votes(st, &ac, head_mask, d, node, MD,
                                    path_len, path_nodes, path_bits,
                                    node_p1_q8, h3_scale, h3_smooth_q8, act, hv);
                    for (int h = 0; h < V332_N_HEADS; h++) {
                        if (hv[h]) v += v332_shr_trunc((w_head_q6[h * MD + d] >> 6) * hv[h], 4);
                    }
                }

                int32_t eq8 = v332_sig_err_q8((int)pb[d], v, sig_lut);
                int32_t ae = eq8 >= 0 ? eq8 : -eq8;
                if (ae > best_abs[bi]) { best_abs[bi] = ae; best_u[bi] = u; best_err[bi] = eq8; }

                uint32_t nh = ++b->node_hits[u];
                int32_t sw = b->step_w, sb = b->step_b;
                if (nh < 512u) { sw *= 2; }
                else if (nh > 131072u) { if (sw > 8) sw >>= 2; if (sb > 4) sb >>= 2; }
                else if (nh > 32768u) { if (sw > 4) sw >>= 1; if (sb > 2) sb >>= 1; }

                int csrc = (b->share_from < 0) ? bi : (b->share_ta_cred ? b->share_from : -1);
                int do_cred = (csrc >= 0 && !bands[csrc].freeze_ta && bands[csrc].ta_skip > 0 && (t % bands[csrc].ta_skip) == 0);
                int32_t *cr = do_cred ? cred_own[csrc] : NULL;

                if (sw > 0 && nfi > 0) {
                    int32_t dw = v332_shr8_stoch(eq8 * sw, (uint32_t)(v332_xs64(&rng) & 255ULL));
                    if (dw != 0) {
                        if (do_cred) {
                            for (int i = 0; i < nfi; i++) {
                                uint16_t c = fp[i];
                                int32_t wo = (int32_t)wrow[c];
                                cr[c] += eq8 * v332_q6_to_i8((int16_t)wo);
                                wrow[c] = v332_clamp_i16(wo + dw, -V332_W_CAP_Q6, V332_W_CAP_Q6);
                            }
                        } else {
                            for (int i = 0; i < nfi; i++) {
                                uint16_t c = fp[i];
                                wrow[c] = v332_clamp_i16((int32_t)wrow[c] + dw, -V332_W_CAP_Q6, V332_W_CAP_Q6);
                            }
                        }
                    } else if (do_cred) {
                        for (int i = 0; i < nfi; i++) {
                            uint16_t c = fp[i];
                            cr[c] += eq8 * v332_q6_to_i8(wrow[c]);
                        }
                    }
                } else if (do_cred) {
                    for (int i = 0; i < nfi; i++) {
                        uint16_t c = fp[i];
                        cr[c] += eq8 * v332_q6_to_i8(wrow[c]);
                    }
                }

                if (sb > 0) {
                    b->b_q6[u] = v332_clamp_i32(b->b_q6[u] + v332_shr_trunc(eq8 * sb, 8), -V332_B_CAP_Q6, V332_B_CAP_Q6);
                }
                if (step_copy > 0) {
                    if (head_mask < 0) {
                        if (se) w_copy_q6[es] = v332_clamp_i32(w_copy_q6[es] + v332_shr_trunc(eq8 * se * step_copy, 8), 0, 24576);
                        if (sf) w_copy_q6[fs] = v332_clamp_i32(w_copy_q6[fs] + v332_shr_trunc(eq8 * sf * step_copy, 8), 0, 24576);
                    } else {
                        for (int h = 0; h < V332_N_HEADS; h++) {
                            if (hv[h]) {
                                int idx = h * MD + d;
                                int32_t dh = v332_shr_trunc(eq8 * hv[h] * step_copy, 12);
                                w_head_q6[idx] = v332_clamp_i32(w_head_q6[idx] + dh, 0, 24576);
                            }
                        }
                    }
                }
            }

            /* Sparse-cadence TA feedback on dedicated bands */
            for (int bi = 0; bi < n_bands; bi++) {
                V332Band *b = &bands[bi];
                if (b->share_from >= 0 || b->freeze_ta || b->ta_skip <= 0 || (t % b->ta_skip) != 0) continue;
                int nfi = nf[bi], nei = ne[bi];
                const uint16_t *fp = fire_own[bi];
                const uint16_t *ep = empty_own[bi];
                const int32_t *cr = cred_own[bi];
                for (int i = 0; i < nfi; i++) {
                    if ((v332_xs64(&rng) & 3ULL) != 0ULL) continue;
                    int c = (int)fp[i];
                    if (cr[c] > 0) {
                        v332_clause_type_ia(
                            b->bp + (size_t)c * 5 * V332_NW_CTX, b->inc + (size_t)c * V332_NW_CTX,
                            &b->n_inc[c], &b->lit0[c], &b->lit1[c],
                            V332_NW_CTX, b->w_lo[c], b->w_hi[c], x, nx,
                            b->l_max[c], b->k_mem, b->k_fgt, b->k_reinf, b->boot_k, &rng
                        );
                    } else if (cr[c] < 0) {
                        v332_clause_type_ii(
                            b->bp + (size_t)c * 5 * V332_NW_CTX, b->inc + (size_t)c * V332_NW_CTX,
                            &b->n_inc[c], &b->lit0[c], &b->lit1[c],
                            V332_NW_CTX, b->w_lo[c], b->w_hi[c], nx,
                            b->l_max[c], b->k_t2, &rng
                        );
                    }
                }
                if (nei > 0) {
                    int nb = nei < 16 ? nei : 16;
                    for (int k = 0; k < nb; k++) {
                        int c = (int)ep[v332_xs64(&rng) % (uint64_t)nei];
                        if (b->n_inc[c] == 0) {
                            v332_clause_type_ia(
                                b->bp + (size_t)c * 5 * V332_NW_CTX, b->inc + (size_t)c * V332_NW_CTX,
                                &b->n_inc[c], &b->lit0[c], &b->lit1[c],
                                V332_NW_CTX, b->w_lo[c], b->w_hi[c], x, nx,
                                b->l_max[c], b->k_mem, b->k_fgt, b->k_reinf, b->boot_k, &rng
                            );
                        }
                    }
                }
                if (b->k_ib_cl > 0 && best_u[bi] >= 0 && best_err[bi] != 0) {
                    const int16_t *wn = b->W_q6 + (size_t)best_u[bi] * b->C;
                    int wp_f = best_err[bi] > 0;
                    for (int s = 0; s < b->k_ib_cl; s++) {
                        int c = (int)(v332_xs64(&rng) % (uint64_t)b->C);
                        if (b->n_inc[c] && ((wp_f && wn[c] >= 0) || (!wp_f && wn[c] <= 0))) {
                            v332_clause_type_ib(
                                b->bp + (size_t)c * 5 * V332_NW_CTX, b->inc + (size_t)c * V332_NW_CTX,
                                &b->n_inc[c], &b->lit0[c], &b->lit1[c],
                                V332_NW_CTX, b->w_lo[c], b->w_hi[c], b->k_ib, &rng
                            );
                        }
                    }
                }
            }
        }
        v332_ctx_push(st, y, tok_c64[y], tok_bloom, is_content[y], parity_toks, nl_id,
                      use_h3, h3_win, h3_content_only, MD, path_len, path_nodes, path_bits);
    }

    /* Per-epoch L1 shrinkage + stats */
    for (int bi = 0; bi < n_bands; bi++) {
        V332Band *b = &bands[bi];
        if (b->l1_shr > 0 && b->step_w > 0) {
            size_t tot = (size_t)b->n_nodes * b->C;
            int32_t s = b->l1_shr;
            for (size_t i = 0; i < tot; i++) {
                int32_t w = (int32_t)b->W_q6[i];
                if (w > s) b->W_q6[i] = (int16_t)(w - s);
                else if (w < -s) b->W_q6[i] = (int16_t)(w + s);
                else b->W_q6[i] = 0;
            }
        }
        uint64_t sum_l = 0, n_empty = 0;
        if (b->share_from < 0) {
            for (int c = 0; c < b->C; c++) {
                sum_l += b->n_inc[c];
                if (b->n_inc[c] == 0) n_empty++;
            }
        }
        b->stats[0] = n_tok;
        b->stats[1] = sum_f[bi];
        b->stats[2] = sum_l;
        b->stats[3] = n_empty;
        free(fire_own[bi]);
        free(empty_own[bi]);
        free(cred_own[bi]);
    }
    free(st);
}

/* -------------------------------------------------------------------------
 * 6. Int8 Evaluation (Exact Timing Breakdown + Optional Dense Parity Mode)
 * ------------------------------------------------------------------------- */

void v332_eval_int8_c(
    int32_t N, const uint16_t *ids, const uint8_t *reset,
    int32_t MD, int32_t n_nodes_tot,
    int32_t attn_win, int32_t h2_win, int32_t head_mask,
    int32_t h3_win, int32_t h3_content_only, int32_t h3_scale, int32_t h3_smooth_q8,
    int32_t use_dense_eval,
    int32_t n_bands, const V332Band *bands,
    const uint8_t *node_band, const int32_t *node_bidx, const uint8_t *node_p1_q8,
    const uint64_t *tok_c64, const uint16_t *tok_bloom, const uint8_t *is_content,
    const uint8_t *tok_tier, const uint16_t *parity_toks, uint16_t nl_id,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits,
    const int32_t *child_l, const int32_t *child_r,
    const int32_t *w_head8, const int32_t *w_copy8,
    int32_t *out_path_logits, uint16_t *out_pred, uint64_t *out_ns /* [12] */
) {
    V332Ctx *st = (V332Ctx *)calloc(1, sizeof(V332Ctx));
    int use_h3 = (head_mask >= 0 && (head_mask & 8)) ? 1 : 0;

    uint16_t *fire_own[V332_MAX_BANDS] = {NULL, NULL, NULL};
    const uint16_t *fire_ptr[V332_MAX_BANDS] = {NULL, NULL, NULL};
    int nf[V332_MAX_BANDS] = {0, 0, 0};
    uint64_t sum_f[V332_MAX_BANDS] = {0, 0, 0};
    for (int bi = 0; bi < n_bands; bi++) {
        if (bands[bi].share_from < 0 && bands[bi].C > 0) {
            fire_own[bi] = (uint16_t *)malloc((size_t)(bands[bi].C + 1) * sizeof(uint16_t));
        }
    }

    uint64_t x[V332_NW_PAD], nx[V332_NW_PAD];
    uint8_t xb[V332_EMPTY_LIT + 16] __attribute__((aligned(16)));
    uint64_t t_score = 0, t_greedy = 0, t_ctx = 0, t_clause = 0, t_walk = 0, t_push = 0, sum_steps = 0;

    for (int32_t t = 0; t < N; t++) {
        if (reset[t]) v332_ctx_reset(st, n_nodes_tot, use_h3);
        uint16_t y = ids[t];
        int32_t *lo = out_path_logits + (size_t)t * MD;
        for (int d = 0; d < MD; d++) lo[d] = 0;

        if (st->ring_len > 0) {
            uint64_t t0 = v332_now_ns();
            V332AttnCands ac;
            v332_ctx_extract(st, tok_bloom, tok_tier, tok_c64, attn_win, h2_win, head_mask,
                             x, use_dense_eval ? nx : NULL, &ac);
            uint64_t t1 = v332_now_ns();
            if (!use_dense_eval) v332_unpack_x_bytes(x, V332_NW_CTX, xb);
            for (int bi = 0; bi < n_bands; bi++) {
                const V332Band *b = &bands[bi];
                if (b->share_from < 0) {
                    if (use_dense_eval) {
                        nf[bi] = v332_eval_dense_ref(b->C, b->inc, b->n_inc, nx, fire_own[bi]);
                    } else {
                        nf[bi] = v332_eval_sparse(b->C, b->lit0, b->lit1, xb, fire_own[bi]);
                    }
                    fire_ptr[bi] = fire_own[bi];
                } else {
                    int src = b->share_from;
                    fire_ptr[bi] = fire_ptr[src];
                    nf[bi] = (b->C >= bands[src].C) ? nf[src] : v332_count_lt(fire_ptr[src], nf[src], (uint16_t)b->C);
                }
                sum_f[bi] += (uint64_t)nf[bi];
            }
            uint64_t t2 = v332_now_ns();
            t_ctx += (t1 - t0);
            t_clause += (t2 - t1);

            /* True-path scoring */
            uint8_t act_s[4];
            for (int h = 0; h < 4; h++) act_s[h] = (uint8_t)((1u << ac.cnt[h]) - 1u);
            int plen = (int)path_len[y];
            const int32_t *pn = path_nodes + (size_t)y * MD;
            for (int d = 0; d < plen; d++) {
                int32_t node = pn[d];
                int bi = (int)node_band[node];
                int32_t u = node_bidx[node];
                const V332Band *b = &bands[bi];
                int32_t acc = v332_dot_i8(b->W_8 + (size_t)u * b->C, fire_ptr[bi], nf[bi]);
                int32_t v = b->b8[u] + v332_shr_trunc(acc, b->w_rsh);
                if (head_mask < 0) {
                    int32_t se = v332_leg_copy_sgn(ac.leg_ex_tok, d, node, MD, path_len, path_nodes, path_bits);
                    int32_t sf = v332_leg_copy_sgn(ac.leg_fz_tok, d, node, MD, path_len, path_nodes, path_bits);
                    if (se) v += w_copy8[(ac.leg_ex_big ? 1 : 0) * MD + d] * se;
                    if (sf) v += w_copy8[2 * MD + d] * sf;
                } else {
                    int32_t hv[V332_N_HEADS];
                    v332_head_votes(st, &ac, head_mask, d, node, MD,
                                    path_len, path_nodes, path_bits,
                                    node_p1_q8, h3_scale, h3_smooth_q8, act_s, hv);
                    for (int h = 0; h < V332_N_HEADS; h++) {
                        if (hv[h]) v += v332_shr_trunc(w_head8[h * MD + d] * hv[h], 4);
                    }
                }
                lo[d] = v;
            }
            uint64_t t3 = v332_now_ns();
            t_score += (t3 - t0);

            /* Greedy O(log V) tree decode */
            uint8_t act_g[4];
            for (int h = 0; h < 4; h++) act_g[h] = (uint8_t)((1u << ac.cnt[h]) - 1u);
            int32_t cur = 0, d = 0;
            while (cur >= 0 && d < MD) {
                int bi = (int)node_band[cur];
                int32_t u = node_bidx[cur];
                const V332Band *b = &bands[bi];
                int32_t acc = v332_dot_i8(b->W_8 + (size_t)u * b->C, fire_ptr[bi], nf[bi]);
                int32_t v = b->b8[u] + v332_shr_trunc(acc, b->w_rsh);
                if (head_mask < 0) {
                    int32_t se = v332_leg_copy_sgn(ac.leg_ex_tok, d, cur, MD, path_len, path_nodes, path_bits);
                    int32_t sf = v332_leg_copy_sgn(ac.leg_fz_tok, d, cur, MD, path_len, path_nodes, path_bits);
                    if (se) v += w_copy8[(ac.leg_ex_big ? 1 : 0) * MD + d] * se;
                    if (sf) v += w_copy8[2 * MD + d] * sf;
                } else {
                    int32_t hv[V332_N_HEADS];
                    v332_head_votes(st, &ac, head_mask, d, cur, MD,
                                    path_len, path_nodes, path_bits,
                                    node_p1_q8, h3_scale, h3_smooth_q8, act_g, hv);
                    for (int h = 0; h < V332_N_HEADS; h++) {
                        if (hv[h]) v += v332_shr_trunc(w_head8[h * MD + d] * hv[h], 4);
                    }
                }
                cur = (v > 0) ? child_r[cur] : child_l[cur];
                d++;
                sum_steps++;
            }
            uint64_t t4 = v332_now_ns();
            out_pred[t] = (cur < 0) ? (uint16_t)(-(cur + 1)) : 0;
            t_walk += (t4 - t3);
            t_greedy += (t2 - t0) + (t4 - t3);
        } else {
            int plen = (int)path_len[y];
            const int32_t *pn = path_nodes + (size_t)y * MD;
            for (int d = 0; d < plen; d++) {
                int32_t node = pn[d];
                lo[d] = bands[node_band[node]].b8[node_bidx[node]];
            }
            out_pred[t] = 0;
        }
        uint64_t tp0 = v332_now_ns();
        v332_ctx_push(st, y, tok_c64[y], tok_bloom, is_content[y], parity_toks, nl_id,
                      use_h3, h3_win, h3_content_only, MD, path_len, path_nodes, path_bits);
        t_push += (v332_now_ns() - tp0);
    }

    out_ns[0] = t_score;
    out_ns[1] = t_greedy;
    out_ns[2] = t_greedy + t_push;
    out_ns[3] = t_ctx;
    out_ns[4] = t_clause;
    out_ns[5] = t_walk;
    out_ns[6] = t_push;
    out_ns[7] = sum_steps;
    out_ns[8] = sum_f[0];
    out_ns[9] = sum_f[1];
    out_ns[10] = sum_f[2];
    out_ns[11] = 0;
    for (int bi = 0; bi < n_bands; bi++) free(fire_own[bi]);
    free(st);
}

/* Standalone streaming greedy decode timer (single start/end clock, 0 per-token timer overhead). */
uint64_t v332_bench_greedy_c(
    int32_t N, const uint16_t *ids, const uint8_t *reset,
    int32_t MD, int32_t n_nodes_tot,
    int32_t attn_win, int32_t h2_win, int32_t head_mask,
    int32_t h3_win, int32_t h3_content_only, int32_t h3_scale, int32_t h3_smooth_q8,
    int32_t use_dense_eval,
    int32_t n_bands, const V332Band *bands,
    const uint8_t *node_band, const int32_t *node_bidx, const uint8_t *node_p1_q8,
    const uint64_t *tok_c64, const uint16_t *tok_bloom, const uint8_t *is_content,
    const uint8_t *tok_tier, const uint16_t *parity_toks, uint16_t nl_id,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits,
    const int32_t *child_l, const int32_t *child_r,
    const int32_t *w_head8, const int32_t *w_copy8,
    uint16_t *out_pred
) {
    V332Ctx *st = (V332Ctx *)calloc(1, sizeof(V332Ctx));
    int use_h3 = (head_mask >= 0 && (head_mask & 8)) ? 1 : 0;
    uint16_t *fire_own[V332_MAX_BANDS] = {NULL, NULL, NULL};
    const uint16_t *fire_ptr[V332_MAX_BANDS] = {NULL, NULL, NULL};
    int nf[V332_MAX_BANDS] = {0, 0, 0};
    for (int bi = 0; bi < n_bands; bi++) {
        if (bands[bi].share_from < 0 && bands[bi].C > 0) {
            fire_own[bi] = (uint16_t *)malloc((size_t)(bands[bi].C + 1) * sizeof(uint16_t));
        }
    }
    uint64_t x[V332_NW_PAD], nx[V332_NW_PAD];
    uint8_t xb[V332_EMPTY_LIT + 16] __attribute__((aligned(16)));

    uint64_t t0 = v332_now_ns();
    for (int32_t t = 0; t < N; t++) {
        if (reset[t]) v332_ctx_reset(st, n_nodes_tot, use_h3);
        if (st->ring_len > 0) {
            V332AttnCands ac;
            v332_ctx_extract(st, tok_bloom, tok_tier, tok_c64, attn_win, h2_win, head_mask,
                             x, use_dense_eval ? nx : NULL, &ac);
            if (!use_dense_eval) v332_unpack_x_bytes(x, V332_NW_CTX, xb);
            for (int bi = 0; bi < n_bands; bi++) {
                const V332Band *b = &bands[bi];
                if (b->share_from < 0) {
                    nf[bi] = use_dense_eval
                        ? v332_eval_dense_ref(b->C, b->inc, b->n_inc, nx, fire_own[bi])
                        : v332_eval_sparse(b->C, b->lit0, b->lit1, xb, fire_own[bi]);
                    fire_ptr[bi] = fire_own[bi];
                } else {
                    int src = b->share_from;
                    fire_ptr[bi] = fire_ptr[src];
                    nf[bi] = (b->C >= bands[src].C) ? nf[src] : v332_count_lt(fire_ptr[src], nf[src], (uint16_t)b->C);
                }
            }
            uint8_t act[4];
            for (int h = 0; h < 4; h++) act[h] = (uint8_t)((1u << ac.cnt[h]) - 1u);
            int32_t cur = 0, d = 0;
            while (cur >= 0 && d < MD) {
                int bi = (int)node_band[cur];
                int32_t u = node_bidx[cur];
                const V332Band *b = &bands[bi];
                int32_t acc = v332_dot_i8(b->W_8 + (size_t)u * b->C, fire_ptr[bi], nf[bi]);
                int32_t v = b->b8[u] + v332_shr_trunc(acc, b->w_rsh);
                if (head_mask < 0) {
                    int32_t se = v332_leg_copy_sgn(ac.leg_ex_tok, d, cur, MD, path_len, path_nodes, path_bits);
                    int32_t sf = v332_leg_copy_sgn(ac.leg_fz_tok, d, cur, MD, path_len, path_nodes, path_bits);
                    if (se) v += w_copy8[(ac.leg_ex_big ? 1 : 0) * MD + d] * se;
                    if (sf) v += w_copy8[2 * MD + d] * sf;
                } else {
                    int32_t hv[V332_N_HEADS];
                    v332_head_votes(st, &ac, head_mask, d, cur, MD,
                                    path_len, path_nodes, path_bits,
                                    node_p1_q8, h3_scale, h3_smooth_q8, act, hv);
                    for (int h = 0; h < V332_N_HEADS; h++) {
                        if (hv[h]) v += v332_shr_trunc(w_head8[h * MD + d] * hv[h], 4);
                    }
                }
                cur = (v > 0) ? child_r[cur] : child_l[cur];
                d++;
            }
            out_pred[t] = (cur < 0) ? (uint16_t)(-(cur + 1)) : 0;
        } else {
            out_pred[t] = 0;
        }
        uint16_t y = ids[t];
        v332_ctx_push(st, y, tok_c64[y], tok_bloom, is_content[y], parity_toks, nl_id,
                      use_h3, h3_win, h3_content_only, MD, path_len, path_nodes, path_bits);
    }
    uint64_t elapsed = v332_now_ns() - t0;
    for (int bi = 0; bi < n_bands; bi++) free(fire_own[bi]);
    free(st);
    return elapsed;
}
