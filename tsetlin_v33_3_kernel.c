/*
 * tsetlin_v33_3_kernel.c
 *
 * Pure-Integer, Zero-FP, Zero-Backprop, Zero-Hash Sparse 3-Tier 4-Head BS-CTM (`v33.3`).
 *
 * Extends `v33.2` with two pure-integer additions while keeping single-thread training
 * (`n_threads == 1`) and `uint16[2]` sparse evaluation 100% bit-exact with `v33.2`:
 *   1. Race-free, deterministic OpenMP wave-synchronous training (`v333_train_epoch_omp_c`):
 *      - Optional single-threaded TA warmup prefix (`ta_warm_toks`) to discover `lit0/lit1`.
 *      - Each thread holds private `W_loc`, `b_loc`, `hits_loc`, `nh_loc`, and `V333Ctx`,
 *        warmed over a causal overlap prefix respecting `reset[]` before each `sync_chunk`.
 *      - At each wave barrier, untouched rows are skipped and active rows are merged in
 *        fixed thread order `ti = 0..T-1` (zero atomics, zero false sharing, deterministic
 *        for fixed `n_threads` and `seed`). Four integer merge modes (`0` active-thread
 *        FedAvg `sum/n_act`, `1` `sum/sqrt(n_act)`, `2` adaptive hit-scaled, `3` raw sum).
 *   2. Pure-integer streaming generation (`v333_generate_batch_c`):
 *      - `top_k == 1` (`nr == 0`): exact `O(log V)` greedy binary-tree walk.
 *      - `top_k == 0`: exact `O(log V)` ancestral Boltzmann sampling via `sig_lut[1025]`.
 *      - `top_k >= 1` (`beam_w` search): pure-integer beam search using `log_sig_lut[1025]`
 *        (Q9 `ln(sigmoid(v/64))`) and `exp_lut[1025]` (Q16 `exp(-i/128)`), with optional
 *        exact n-gram no-repeat filter (`no_repeat_ngram`, `0` = raw unfiltered).
 *
 * Strictly pure integer: 0 FP instructions in compiled shared object, 0 FP keywords.
 *
 * Compile:
 *   gcc -O3 -march=native -fopenmp -Wall -Wextra -Werror -shared -fPIC \
 *       -o /tmp/libtsetlin_v33_3.so tsetlin_v33_3_kernel.c
 */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define V333_NW_CTX      23
#define V333_NW_PAD      24
#define V333_EMPTY_LIT   (V333_NW_CTX * 64)  /* 1472: constant 0 in xb[] and x[23] */
#define V333_MAX_BANDS   3
#define V333_MAX_WIN     4096
#define V333_MAX_DEPTH   24
#define V333_MAX_NODES   16384
#define V333_TOPK        4
#define V333_N_HEADS     5                   /* 0=H0u, 1=H0b, 2=H1, 3=H2, 4=H3 */
#define V333_W_CAP_Q6    8128                /* 127 * 64 */
#define V333_B_CAP_Q6    32768               /* 512 * 64 */
#define V333_SIG_HALF    512
#define V333_MAX_BEAM    32

/* -------------------------------------------------------------------------
 * 1. Exact Pure-Integer Primitives
 * ------------------------------------------------------------------------- */

static inline uint64_t v333_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t v333_xs64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static inline uint64_t v333_prob_mask(uint64_t *rng, int k) {
    if (k <= 0) return ~0ULL;
    if (k >= 64) return 0ULL;
    uint64_t m = v333_xs64(rng);
    for (int i = 1; i < k; i++) m &= v333_xs64(rng);
    return m;
}

static inline int32_t v333_clamp_i32(int32_t x, int32_t lo, int32_t hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline int16_t v333_clamp_i16(int32_t x, int32_t lo, int32_t hi) {
    if (x < lo) return (int16_t)lo;
    if (x > hi) return (int16_t)hi;
    return (int16_t)x;
}

static inline int32_t v333_q6_to_i8(int16_t w) {
    int32_t x = (int32_t)w;
    int32_t v = (x + 32 + (x >> 31)) >> 6;
    if (v < -127) return -127;
    if (v > 127) return 127;
    return v;
}

static inline int32_t v333_shr_trunc(int32_t x, int sh) {
    if (sh <= 0) return x;
    int32_t mask = (1 << sh) - 1;
    return (x + ((x >> 31) & mask)) >> sh;
}

static inline int32_t v333_shr8_stoch(int32_t prod, uint32_t r8) {
    if (prod >= 0) return (prod + (int32_t)r8) >> 8;
    return -((-prod + (int32_t)r8) >> 8);
}

static inline int32_t v333_div_round(int32_t num, int32_t den) {
    if (den <= 1) return num;
    return (num >= 0) ? ((num + (den >> 1)) / den) : -((-num + (den >> 1)) / den);
}

/* round(256 / sqrt(n)) for n = 1..64 (index 0 unused). */
static const uint16_t V333_RSQRT_Q8[65] = {
    256, 256, 181, 148, 128, 114, 105,  97,  91,  85,  81,  77,  74,  71,  68,  66,
     64,  62,  60,  59,  57,  56,  55,  53,  52,  51,  50,  49,  48,  48,  47,  46,
     45,  45,  44,  43,  43,  42,  42,  41,  40,  40,  40,  39,  39,  38,  38,  37,
     37,  37,  36,  36,  36,  35,  35,  35,  34,  34,  34,  33,  33,  33,  33,  32,
     32
};

static inline int32_t v333_sig_err_q8(int bit, int32_t v, const uint16_t *sig_lut) {
    int32_t idx = v333_clamp_i32(v, -V333_SIG_HALF, V333_SIG_HALF) + V333_SIG_HALF;
    int32_t p = (int32_t)sig_lut[idx];
    int32_t eq16 = bit ? (65536 - p) : -p;
    return v333_shr_trunc(eq16, 8);
}

static const uint8_t V333_LN_FRAC_Q8[16] = {
    0, 16, 30, 44, 57, 70, 81, 93, 104, 114, 124, 134, 143, 152, 161, 169
};

static inline int32_t v333_ln_q4(uint32_t x) {
    if (x <= 1u) return 0;
    int e = 31 - __builtin_clz(x);
    uint32_t f = (e >= 4) ? ((x >> (e - 4)) & 15u) : ((x << (4 - e)) & 15u);
    int32_t q8 = e * 177 + ((e * 7) >> 4) + (int32_t)V333_LN_FRAC_Q8[f];
    return (q8 + 8) >> 4;
}

static inline void v333_unpack_x_bytes(const uint64_t *x, int NW, uint8_t *xb) {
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
    xb[V333_EMPTY_LIT] = 0;
}

/* -------------------------------------------------------------------------
 * 2. Bit-Sliced 6-bit Tsetlin Automata (SWAR) + Live `uint16[2]` Sync
 * ------------------------------------------------------------------------- */

static inline void v333_ta6_inc_word(uint64_t *bp_c, uint64_t *inc_c, int NW, int w, uint64_t m) {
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

static inline void v333_ta6_dec_word(uint64_t *bp_c, uint64_t *inc_c, int NW, int w, uint64_t m) {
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

static inline void v333_ta6_set(uint64_t *bp_c, uint64_t *inc_c, int NW, int w, int bit_pos, int st) {
    uint64_t bit = 1ULL << bit_pos;
    uint64_t nbit = ~bit;
    for (int p = 0; p < 5; p++) {
        if ((st >> p) & 1) bp_c[p * NW + w] |= bit;
        else               bp_c[p * NW + w] &= nbit;
    }
    if ((st >> 5) & 1) inc_c[w] |= bit;
    else               inc_c[w] &= nbit;
}

static inline void v333_recount_clause(
    const uint64_t *inc_c, int w_lo, int w_hi,
    uint8_t *n_inc_c, uint16_t *lit0_c, uint16_t *lit1_c
) {
    int cnt = 0;
    uint16_t p0 = V333_EMPTY_LIT, p1 = V333_EMPTY_LIT;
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
    if (cnt == 0) { p0 = V333_EMPTY_LIT; p1 = V333_EMPTY_LIT; }
    else if (cnt == 1) { p1 = p0; }
    if (cnt > 255) cnt = 255;
    *n_inc_c = (uint8_t)cnt;
    *lit0_c = p0;
    *lit1_c = p1;
}

static inline int v333_pick_active_bit(
    const uint64_t *x, const uint64_t *inc_c, int w_lo, int w_hi,
    int *out_w, int *out_b, uint64_t *rng
) {
    int span = w_hi - w_lo;
    if (span <= 0) return 0;
    for (int tries = 0; tries < 16; tries++) {
        uint64_t r = v333_xs64(rng);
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

static inline void v333_clause_type_ia(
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
            if (v333_pick_active_bit(x, inc_c, w_lo, w_hi, &bw, &bb, rng)) {
                v333_ta6_set(bp_c, inc_c, NW, bw, bb, 32);
            }
        }
        v333_recount_clause(inc_c, w_lo, w_hi, n_inc_c, lit0_c, lit1_c);
        return;
    }
    int can_add = (ni < l_max);
    for (int w = w_lo; w < w_hi; w++) {
        uint64_t iw = inc_c[w];
        uint64_t m_reinf = iw & ~v333_prob_mask(rng, k_reinf_drop);
        uint64_t m_mem = 0ULL;
        if (can_add) {
            m_mem = (~iw) & x[w] & v333_prob_mask(rng, k_mem);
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
        v333_ta6_inc_word(bp_c, inc_c, NW, w, m_reinf | m_mem);
        v333_ta6_dec_word(bp_c, inc_c, NW, w, (~iw) & nx[w] & v333_prob_mask(rng, k_fgt));
    }
    v333_recount_clause(inc_c, w_lo, w_hi, n_inc_c, lit0_c, lit1_c);
}

static inline void v333_clause_type_ib(
    uint64_t *bp_c, uint64_t *inc_c, uint8_t *n_inc_c, uint16_t *lit0_c, uint16_t *lit1_c,
    int NW, int w_lo, int w_hi, int k_ib, uint64_t *rng
) {
    if (*n_inc_c == 0) return;
    for (int w = w_lo; w < w_hi; w++) {
        v333_ta6_dec_word(bp_c, inc_c, NW, w, v333_prob_mask(rng, k_ib));
    }
    v333_recount_clause(inc_c, w_lo, w_hi, n_inc_c, lit0_c, lit1_c);
}

static inline void v333_clause_type_ii(
    uint64_t *bp_c, uint64_t *inc_c, uint8_t *n_inc_c, uint16_t *lit0_c, uint16_t *lit1_c,
    int NW, int w_lo, int w_hi, const uint64_t *nx, int l_max, int k_t2, uint64_t *rng
) {
    int ni = (int)(*n_inc_c);
    if (ni == 0 || ni >= l_max) return;
    for (int w = w_lo; w < w_hi && ni < l_max; w++) {
        uint64_t iw = inc_c[w];
        uint64_t m = (~iw) & nx[w] & v333_prob_mask(rng, k_t2);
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
        v333_ta6_inc_word(bp_c, inc_c, NW, w, m);
    }
    v333_recount_clause(inc_c, w_lo, w_hi, n_inc_c, lit0_c, lit1_c);
}

void v333_init_ta6_c(
    int32_t C, int32_t init_state, int32_t jitter, uint64_t seed,
    const uint8_t *w_lo, const uint8_t *w_hi,
    uint64_t *bp, uint64_t *inc, uint8_t *n_inc, uint16_t *lit0, uint16_t *lit1
) {
    const int NW = V333_NW_CTX;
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
                if (jitter > 0) st -= (int)(v333_xs64(&rng) % (uint64_t)(jitter + 1));
                v333_ta6_set(bp_c, inc_c, NW, w, b, v333_clamp_i32(st, 0, 63));
            }
        }
        v333_recount_clause(inc_c, wl, wh, &n_inc[c], &lit0[c], &lit1[c]);
    }
}

int32_t v333_omp_max_threads_c(void) {
#ifdef _OPENMP
    return (int32_t)omp_get_max_threads();
#else
    return 1;
#endif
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
    uint16_t ring_tok[V333_MAX_WIN];
    uint64_t ring_c64[V333_MAX_WIN];
    int32_t  ring_len;
    int32_t  ring_pos;
    uint16_t cache_c0[V333_MAX_NODES];
    uint16_t cache_c1[V333_MAX_NODES];
    uint16_t h3_ring[V333_MAX_WIN];
    int32_t  h3_len;
    int32_t  h3_pos;
} V333Ctx;

typedef struct {
    uint16_t tok[4][V333_TOPK];
    int16_t  wt[4][V333_TOPK];
    int16_t  sc[4][V333_TOPK];
    uint8_t  cnt[4];
    int32_t  leg_ex_tok;
    int32_t  leg_ex_big;
    int32_t  leg_fz_tok;
} V333AttnCands;

static inline void v333_ctx_reset(V333Ctx *st, int n_nodes, int use_h3) {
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

static inline uint64_t v333_pack_sign64(const int32_t *cnt) {
    uint64_t out = 0ULL;
    for (int b = 0; b < 64; b++) if (cnt[b] > 0) out |= (1ULL << b);
    return out;
}

static inline void v333_h3_add_tok(
    V333Ctx *st, uint16_t tok, int delta, int MD,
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

static inline void v333_ctx_push(
    V333Ctx *st, uint16_t tok, uint64_t c64,
    const uint16_t *tok_bloom, uint8_t is_content,
    const uint16_t *parity_toks, uint16_t nl_id,
    int use_h3, int h3_win, int h3_content_only, int MD,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits
) {
    st->ring_tok[st->ring_pos] = tok;
    st->ring_c64[st->ring_pos] = c64;
    st->ring_pos = (st->ring_pos + 1) & (V333_MAX_WIN - 1);
    if (st->ring_len < V333_MAX_WIN) st->ring_len++;
    st->dist_doc++;
    if (tok == nl_id) { st->dist_nl = 0; st->parity_bits ^= 0x08; }
    else st->dist_nl++;
    for (int p = 0; p < 3; p++) {
        if (tok == parity_toks[p]) st->parity_bits ^= (uint8_t)(1u << p);
    }
    if (use_h3 && (!h3_content_only || is_content)) {
        if (h3_win > 0 && h3_win <= V333_MAX_WIN) {
            if (st->h3_len >= h3_win) {
                uint16_t old = st->h3_ring[st->h3_pos];
                v333_h3_add_tok(st, old, -1, MD, path_len, path_nodes, path_bits);
            } else {
                st->h3_len++;
            }
            st->h3_ring[st->h3_pos] = tok;
            st->h3_pos++;
            if (st->h3_pos >= h3_win) st->h3_pos = 0;
            v333_h3_add_tok(st, tok, +1, MD, path_len, path_nodes, path_bits);
        } else {
            st->h3_pos = 1;
            v333_h3_add_tok(st, tok, +1, MD, path_len, path_nodes, path_bits);
        }
    }
    for (int b = 0; b < 64; b++) {
        int32_t sgn = ((c64 >> b) & 1ULL) ? 16 : -16;
        int32_t cf = st->cnt_f[b];
        st->cnt_f[b] = cf - v333_shr_trunc(cf, 3) + sgn;
        int32_t cm = st->cnt_m[b];
        st->cnt_m[b] = cm - v333_shr_trunc(cm, 5) + sgn;
        if (is_content) {
            int32_t cs = st->cnt_s[b];
            st->cnt_s[b] = cs - v333_shr_trunc(cs, 7) + sgn;
        }
    }
    for (int b = 0; b < 48; b++) if (st->bloom_age[b] > 0) st->bloom_age[b]--;
    if (is_content) {
        st->bloom_age[tok_bloom[(size_t)tok * 4 + 0] % 48] = 16;
        st->bloom_age[tok_bloom[(size_t)tok * 4 + 1] % 48] = 16;
    }
}

static inline void v333_topk_ins(V333AttnCands *ac, int h, uint16_t tok, int16_t sc, int16_t wt) {
    int n = (int)ac->cnt[h];
    for (int k = 0; k < n; k++) {
        if (ac->tok[h][k] == tok) {
            int32_t nw = (int32_t)ac->wt[h][k] + (int32_t)wt;
            ac->wt[h][k] = (int16_t)(nw > 2048 ? 2048 : nw);
            if (sc > ac->sc[h][k]) ac->sc[h][k] = sc;
            return;
        }
    }
    if (n < V333_TOPK) {
        int pos = n;
        while (pos > 0 && sc > ac->sc[h][pos - 1]) {
            ac->tok[h][pos] = ac->tok[h][pos - 1];
            ac->sc[h][pos]  = ac->sc[h][pos - 1];
            ac->wt[h][pos]  = ac->wt[h][pos - 1];
            pos--;
        }
        ac->tok[h][pos] = tok; ac->sc[h][pos] = sc; ac->wt[h][pos] = wt;
        ac->cnt[h] = (uint8_t)(n + 1);
    } else if (sc > ac->sc[h][V333_TOPK - 1]) {
        int pos = V333_TOPK - 1;
        while (pos > 0 && sc > ac->sc[h][pos - 1]) {
            ac->tok[h][pos] = ac->tok[h][pos - 1];
            ac->sc[h][pos]  = ac->sc[h][pos - 1];
            ac->wt[h][pos]  = ac->wt[h][pos - 1];
            pos--;
        }
        ac->tok[h][pos] = tok; ac->sc[h][pos] = sc; ac->wt[h][pos] = wt;
    }
}

static inline void v333_ctx_extract(
    const V333Ctx *st, const uint16_t *tok_bloom, const uint8_t *tok_tier,
    const uint64_t *tok_c64, int attn_win, int h2_win, int head_mask,
    uint64_t *x, uint64_t *nx, V333AttnCands *ac
) {
    const int WM = V333_MAX_WIN - 1;
    for (int w = 0; w < V333_NW_CTX; w++) x[w] = 0ULL;
    x[V333_NW_CTX] = 0ULL;
    ac->cnt[0] = ac->cnt[1] = ac->cnt[2] = ac->cnt[3] = 0;
    ac->leg_ex_tok = -1; ac->leg_ex_big = 0; ac->leg_fz_tok = -1;
    if (st->ring_len <= 0) {
        if (nx) for (int w = 0; w < V333_NW_CTX; w++) nx[w] = ~0ULL;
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

    uint64_t sf = v333_pack_sign64(st->cnt_f);
    uint64_t sm = v333_pack_sign64(st->cnt_m);
    uint64_t ss = v333_pack_sign64(st->cnt_s);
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
                        v333_topk_ins(ac, 1, cand, sc, wt);
                    } else {
                        int16_t sc = (int16_t)(64 - rec);
                        int16_t wt = (int16_t)(rec < 4 ? 20 : (rec < 16 ? 14 : 10));
                        v333_topk_ins(ac, 0, cand, sc, wt);
                    }
                } else if (do_h1) {
                    int pm1 = (p - 1) & WM;
                    if (rt[pm1] == t2) {
                        int pn = (p + 1) & WM;
                        int d1 = __builtin_popcountll(rc[p] ^ c1);
                        int16_t sim = (int16_t)(64 - d1);
                        int16_t sc = (int16_t)(sim * 2 - (off >> 5));
                        int16_t wt = (int16_t)(d1 < 16 ? 28 : (d1 < 28 ? 16 : 8));
                        v333_topk_ins(ac, 2, rt[pn], sc, wt);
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
                        v333_topk_ins(ac, 3, rt[pn], sc, wt);
                        if (ac->cnt[3] == V333_TOPK) {
                            int wd = 28 - (ac->sc[3][V333_TOPK - 1] >> 3);
                            if (wd < worst_h2_d) worst_h2_d = wd;
                        }
                    }
                }
            }
            if (best_ex_p >= 0) {
                uint64_t ce = tok_c64[rt[best_ex_p]];
                x[19] = ce; x[20] = ~ce;
            }
            if (best_fz_p >= 0) {
                uint64_t cf = tok_c64[rt[best_fz_p]];
                x[21] = cf; x[22] = ~cf;
            }
        }
    }
    if (nx) {
        for (int w = 0; w < V333_NW_CTX; w++) nx[w] = ~x[w];
    }
}

static inline void v333_head_votes(
    const V333Ctx *st, const V333AttnCands *ac, int head_mask,
    int d, int32_t node, int MD,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits,
    const uint8_t *node_p1_q8, int h3_scale, int h3_smooth_q8,
    uint8_t act[4], int32_t hv[V333_N_HEADS]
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
            hv[h] = v333_clamp_i32(v333_ln_q4((uint32_t)(pw + 16)) - v333_ln_q4((uint32_t)(nw + 16)), -64, 64);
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
            int32_t post = v333_ln_q4(c1 * sc + a1) - v333_ln_q4(c0 * sc + a0);
            int32_t pri  = v333_ln_q4(a1) - v333_ln_q4(a0);
            hv[4] = v333_clamp_i32(post - pri, -64, 64);
        }
    }
}

static inline int32_t v333_leg_copy_sgn(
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
    int32_t share_from;
    int32_t share_ta_cred;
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
    uint16_t *lit0;
    uint16_t *lit1;

    int16_t  *W_q6;
    int32_t  *b_q6;
    uint32_t *node_hits;

    int8_t   *W_8;
    int32_t  *b8;
    uint64_t *stats;
} V333Band;

static inline int v333_eval_sparse(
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

static inline int v333_eval_sparse_with_empty(
    int C, const uint16_t * restrict lit0, const uint16_t * restrict lit1,
    const uint8_t * restrict xb, uint16_t * restrict fire,
    uint16_t * restrict empty, int *out_ne
) {
    int nf = 0, ne = 0;
    for (int c = 0; c < C; c++) {
        uint16_t l0 = lit0[c];
        if (l0 == V333_EMPTY_LIT) {
            empty[ne++] = (uint16_t)c;
            continue;
        }
        fire[nf] = (uint16_t)c;
        nf += (int)(xb[l0] & xb[lit1[c]]);
    }
    *out_ne = ne;
    return nf;
}

static inline int v333_eval_dense_ref(
    int C, const uint64_t *inc, const uint8_t *n_inc, const uint64_t *nx, uint16_t *fire
) {
    int nf = 0;
    for (int c = 0; c < C; c++) {
        if (n_inc[c] == 0) continue;
        const uint64_t *mc = inc + (size_t)c * V333_NW_CTX;
        uint64_t bad = 0ULL;
        for (int w = 0; w < V333_NW_CTX; w++) bad |= (mc[w] & nx[w]);
        if (!bad) fire[nf++] = (uint16_t)c;
    }
    return nf;
}

static inline int32_t v333_dot_i8(const int8_t * restrict w, const uint16_t * restrict fire, int nf) {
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

static inline int32_t v333_dot_q6(const int16_t * restrict w, const uint16_t * restrict fire, int nf) {
    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    int i = 0;
    for (; i + 3 < nf; i += 4) {
        a0 += v333_q6_to_i8(w[fire[i]]);
        a1 += v333_q6_to_i8(w[fire[i + 1]]);
        a2 += v333_q6_to_i8(w[fire[i + 2]]);
        a3 += v333_q6_to_i8(w[fire[i + 3]]);
    }
    int32_t acc = (a0 + a1) + (a2 + a3);
    for (; i < nf; i++) acc += v333_q6_to_i8(w[fire[i]]);
    return acc;
}

static inline int v333_count_lt(const uint16_t *fire, int nf, uint16_t limit) {
    int lo = 0, hi = nf;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (fire[mid] < limit) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static inline int32_t v333_score_node_i8(
    const V333Ctx *st, const V333AttnCands *ac,
    int n_bands, const V333Band *bands,
    const uint16_t * const fire_ptr[V333_MAX_BANDS], const int nf[V333_MAX_BANDS],
    const uint8_t *node_band, const int32_t *node_bidx, const uint8_t *node_p1_q8,
    int32_t node, int d, int MD, int head_mask,
    int h3_scale, int h3_smooth_q8,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits,
    const int32_t *w_head8, const int32_t *w_copy8,
    uint8_t act[4]
) {
    (void)n_bands;
    int bi = (int)node_band[node];
    int32_t u = node_bidx[node];
    const V333Band *b = &bands[bi];
    int32_t acc = v333_dot_i8(b->W_8 + (size_t)u * b->C, fire_ptr[bi], nf[bi]);
    int32_t v = b->b8[u] + v333_shr_trunc(acc, b->w_rsh);
    if (head_mask < 0) {
        int32_t se = v333_leg_copy_sgn(ac->leg_ex_tok, d, node, MD, path_len, path_nodes, path_bits);
        int32_t sf = v333_leg_copy_sgn(ac->leg_fz_tok, d, node, MD, path_len, path_nodes, path_bits);
        if (se) v += w_copy8[(ac->leg_ex_big ? 1 : 0) * MD + d] * se;
        if (sf) v += w_copy8[2 * MD + d] * sf;
    } else {
        int32_t hv[V333_N_HEADS];
        v333_head_votes(st, ac, head_mask, d, node, MD,
                        path_len, path_nodes, path_bits,
                        node_p1_q8, h3_scale, h3_smooth_q8, act, hv);
        for (int h = 0; h < V333_N_HEADS; h++) {
            if (hv[h]) v += v333_shr_trunc(w_head8[h * MD + d] * hv[h], 4);
        }
    }
    return v;
}

/* -------------------------------------------------------------------------
 * 5. Sequential Training (Bit-Exact with v33.2) + TA Warmup Helper
 * ------------------------------------------------------------------------- */

static void v333_train_seq_range(
    int32_t t_start, int32_t t_end, const uint16_t *ids, const uint8_t *reset,
    int32_t MD, int32_t n_nodes_tot,
    int32_t attn_win, int32_t h2_win, int32_t head_mask, int32_t step_copy,
    int32_t h3_win, int32_t h3_content_only, int32_t h3_scale, int32_t h3_smooth_q8,
    int32_t n_bands, V333Band *bands,
    const uint8_t *node_band, const int32_t *node_bidx, const uint8_t *node_p1_q8,
    const uint64_t *tok_c64, const uint16_t *tok_bloom, const uint8_t *is_content,
    const uint8_t *tok_tier, const uint16_t *parity_toks, uint16_t nl_id,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits,
    const uint16_t *sig_lut, int32_t *w_head_q6, int32_t *w_copy_q6,
    uint64_t seed, int do_l1_shr, uint64_t sum_f_out[V333_MAX_BANDS], uint64_t *n_tok_out
) {
    V333Ctx *st = (V333Ctx *)calloc(1, sizeof(V333Ctx));
    int use_h3 = (head_mask >= 0 && (head_mask & 8)) ? 1 : 0;
    uint64_t rng = seed ? seed : 0xCAFEBABE12345678ULL;

    uint16_t *fire_own[V333_MAX_BANDS] = {NULL, NULL, NULL};
    uint16_t *empty_own[V333_MAX_BANDS] = {NULL, NULL, NULL};
    int32_t  *cred_own[V333_MAX_BANDS] = {NULL, NULL, NULL};
    const uint16_t *fire_ptr[V333_MAX_BANDS] = {NULL, NULL, NULL};
    int nf[V333_MAX_BANDS] = {0, 0, 0}, ne[V333_MAX_BANDS] = {0, 0, 0};
    int best_u[V333_MAX_BANDS];
    int32_t best_err[V333_MAX_BANDS], best_abs[V333_MAX_BANDS];
    uint64_t sum_f[V333_MAX_BANDS] = {0, 0, 0};

    for (int bi = 0; bi < n_bands; bi++) {
        if (bands[bi].share_from < 0 && bands[bi].C > 0) {
            fire_own[bi]  = (uint16_t *)malloc((size_t)(bands[bi].C + 1) * sizeof(uint16_t));
            empty_own[bi] = (uint16_t *)malloc((size_t)(bands[bi].C + 1) * sizeof(uint16_t));
            cred_own[bi]  = (int32_t *)calloc((size_t)bands[bi].C, sizeof(int32_t));
        }
    }

    uint64_t x[V333_NW_PAD], nx[V333_NW_PAD];
    uint8_t xb[V333_EMPTY_LIT + 16] __attribute__((aligned(16)));
    uint64_t n_tok = 0;

    for (int32_t t = t_start; t < t_end; t++) {
        if (reset && reset[t]) v333_ctx_reset(st, n_nodes_tot, use_h3);
        uint16_t y = ids[t];
        if (st->ring_len > 0) {
            V333AttnCands ac;
            int any_dt = 0;
            for (int bi = 0; bi < n_bands; bi++) {
                if (bands[bi].share_from < 0 && !bands[bi].freeze_ta && bands[bi].ta_skip > 0 && (t % bands[bi].ta_skip) == 0) {
                    any_dt = 1;
                }
            }
            v333_ctx_extract(st, tok_bloom, tok_tier, tok_c64, attn_win, h2_win, head_mask,
                             x, any_dt ? nx : NULL, &ac);
            v333_unpack_x_bytes(x, V333_NW_CTX, xb);
            n_tok++;

            for (int bi = 0; bi < n_bands; bi++) {
                V333Band *b = &bands[bi];
                best_u[bi] = -1; best_err[bi] = 0; best_abs[bi] = -1;
                if (b->share_from < 0) {
                    int dt = (!b->freeze_ta && b->ta_skip > 0 && (t % b->ta_skip) == 0);
                    if (dt) {
                        nf[bi] = v333_eval_sparse_with_empty(b->C, b->lit0, b->lit1, xb, fire_own[bi], empty_own[bi], &ne[bi]);
                        for (int i = 0; i < nf[bi]; i++) cred_own[bi][fire_own[bi][i]] = 0;
                    } else {
                        nf[bi] = v333_eval_sparse(b->C, b->lit0, b->lit1, xb, fire_own[bi]);
                        ne[bi] = 0;
                    }
                    fire_ptr[bi] = fire_own[bi];
                } else {
                    int src = b->share_from;
                    fire_ptr[bi] = fire_ptr[src];
                    nf[bi] = (b->C >= bands[src].C) ? nf[src] : v333_count_lt(fire_ptr[src], nf[src], (uint16_t)b->C);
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
                V333Band *b = &bands[bi];
                const uint16_t *fp = fire_ptr[bi];
                int nfi = nf[bi];
                int16_t *wrow = b->W_q6 + (size_t)u * b->C;

                int32_t acc = v333_dot_q6(wrow, fp, nfi);
                int32_t v = (b->b_q6[u] >> 6) + v333_shr_trunc(acc, b->w_rsh);

                int32_t hv[V333_N_HEADS];
                int32_t se = 0, sf = 0;
                int es = 0, fs = 0;
                if (head_mask < 0) {
                    es = (ac.leg_ex_big ? 1 : 0) * MD + d;
                    fs = 2 * MD + d;
                    se = v333_leg_copy_sgn(ac.leg_ex_tok, d, node, MD, path_len, path_nodes, path_bits);
                    sf = v333_leg_copy_sgn(ac.leg_fz_tok, d, node, MD, path_len, path_nodes, path_bits);
                    if (se) v += (w_copy_q6[es] >> 6) * se;
                    if (sf) v += (w_copy_q6[fs] >> 6) * sf;
                } else {
                    v333_head_votes(st, &ac, head_mask, d, node, MD,
                                    path_len, path_nodes, path_bits,
                                    node_p1_q8, h3_scale, h3_smooth_q8, act, hv);
                    for (int h = 0; h < V333_N_HEADS; h++) {
                        if (hv[h]) v += v333_shr_trunc((w_head_q6[h * MD + d] >> 6) * hv[h], 4);
                    }
                }

                int32_t eq8 = v333_sig_err_q8((int)pb[d], v, sig_lut);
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
                    int32_t dw = v333_shr8_stoch(eq8 * sw, (uint32_t)(v333_xs64(&rng) & 255ULL));
                    if (dw != 0) {
                        if (do_cred) {
                            for (int i = 0; i < nfi; i++) {
                                uint16_t c = fp[i];
                                int32_t wo = (int32_t)wrow[c];
                                cr[c] += eq8 * v333_q6_to_i8((int16_t)wo);
                                wrow[c] = v333_clamp_i16(wo + dw, -V333_W_CAP_Q6, V333_W_CAP_Q6);
                            }
                        } else {
                            for (int i = 0; i < nfi; i++) {
                                uint16_t c = fp[i];
                                wrow[c] = v333_clamp_i16((int32_t)wrow[c] + dw, -V333_W_CAP_Q6, V333_W_CAP_Q6);
                            }
                        }
                    } else if (do_cred) {
                        for (int i = 0; i < nfi; i++) {
                            uint16_t c = fp[i];
                            cr[c] += eq8 * v333_q6_to_i8(wrow[c]);
                        }
                    }
                } else if (do_cred) {
                    for (int i = 0; i < nfi; i++) {
                        uint16_t c = fp[i];
                        cr[c] += eq8 * v333_q6_to_i8(wrow[c]);
                    }
                }

                if (sb > 0) {
                    b->b_q6[u] = v333_clamp_i32(b->b_q6[u] + v333_shr_trunc(eq8 * sb, 8), -V333_B_CAP_Q6, V333_B_CAP_Q6);
                }
                if (step_copy > 0) {
                    if (head_mask < 0) {
                        if (se) w_copy_q6[es] = v333_clamp_i32(w_copy_q6[es] + v333_shr_trunc(eq8 * se * step_copy, 8), 0, 24576);
                        if (sf) w_copy_q6[fs] = v333_clamp_i32(w_copy_q6[fs] + v333_shr_trunc(eq8 * sf * step_copy, 8), 0, 24576);
                    } else {
                        for (int h = 0; h < V333_N_HEADS; h++) {
                            if (hv[h]) {
                                int idx = h * MD + d;
                                int32_t dh = v333_shr_trunc(eq8 * hv[h] * step_copy, 12);
                                w_head_q6[idx] = v333_clamp_i32(w_head_q6[idx] + dh, 0, 24576);
                            }
                        }
                    }
                }
            }

            for (int bi = 0; bi < n_bands; bi++) {
                V333Band *b = &bands[bi];
                if (b->share_from >= 0 || b->freeze_ta || b->ta_skip <= 0 || (t % b->ta_skip) != 0) continue;
                int nfi = nf[bi], nei = ne[bi];
                const uint16_t *fp = fire_own[bi];
                const uint16_t *ep = empty_own[bi];
                const int32_t *cr = cred_own[bi];
                for (int i = 0; i < nfi; i++) {
                    if ((v333_xs64(&rng) & 3ULL) != 0ULL) continue;
                    int c = (int)fp[i];
                    if (cr[c] > 0) {
                        v333_clause_type_ia(
                            b->bp + (size_t)c * 5 * V333_NW_CTX, b->inc + (size_t)c * V333_NW_CTX,
                            &b->n_inc[c], &b->lit0[c], &b->lit1[c],
                            V333_NW_CTX, b->w_lo[c], b->w_hi[c], x, nx,
                            b->l_max[c], b->k_mem, b->k_fgt, b->k_reinf, b->boot_k, &rng
                        );
                    } else if (cr[c] < 0) {
                        v333_clause_type_ii(
                            b->bp + (size_t)c * 5 * V333_NW_CTX, b->inc + (size_t)c * V333_NW_CTX,
                            &b->n_inc[c], &b->lit0[c], &b->lit1[c],
                            V333_NW_CTX, b->w_lo[c], b->w_hi[c], nx,
                            b->l_max[c], b->k_t2, &rng
                        );
                    }
                }
                if (nei > 0) {
                    int nb = nei < 16 ? nei : 16;
                    for (int k = 0; k < nb; k++) {
                        int c = (int)ep[v333_xs64(&rng) % (uint64_t)nei];
                        if (b->n_inc[c] == 0) {
                            v333_clause_type_ia(
                                b->bp + (size_t)c * 5 * V333_NW_CTX, b->inc + (size_t)c * V333_NW_CTX,
                                &b->n_inc[c], &b->lit0[c], &b->lit1[c],
                                V333_NW_CTX, b->w_lo[c], b->w_hi[c], x, nx,
                                b->l_max[c], b->k_mem, b->k_fgt, b->k_reinf, b->boot_k, &rng
                            );
                        }
                    }
                }
                if (b->k_ib_cl > 0 && best_u[bi] >= 0 && best_err[bi] != 0) {
                    const int16_t *wn = b->W_q6 + (size_t)best_u[bi] * b->C;
                    int wp_f = best_err[bi] > 0;
                    for (int s = 0; s < b->k_ib_cl; s++) {
                        int c = (int)(v333_xs64(&rng) % (uint64_t)b->C);
                        if (b->n_inc[c] && ((wp_f && wn[c] >= 0) || (!wp_f && wn[c] <= 0))) {
                            v333_clause_type_ib(
                                b->bp + (size_t)c * 5 * V333_NW_CTX, b->inc + (size_t)c * V333_NW_CTX,
                                &b->n_inc[c], &b->lit0[c], &b->lit1[c],
                                V333_NW_CTX, b->w_lo[c], b->w_hi[c], b->k_ib, &rng
                            );
                        }
                    }
                }
            }
        }
        v333_ctx_push(st, y, tok_c64[y], tok_bloom, is_content[y], parity_toks, nl_id,
                      use_h3, h3_win, h3_content_only, MD, path_len, path_nodes, path_bits);
    }

    if (do_l1_shr) {
        for (int bi = 0; bi < n_bands; bi++) {
            V333Band *b = &bands[bi];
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
        }
    }
    for (int bi = 0; bi < n_bands; bi++) {
        sum_f_out[bi] += sum_f[bi];
        free(fire_own[bi]);
        free(empty_own[bi]);
        free(cred_own[bi]);
    }
    *n_tok_out += n_tok;
    free(st);
}

/* -------------------------------------------------------------------------
 * 6. Deterministic, Race-Free OpenMP Wave-Synchronous Training Epoch
 * ------------------------------------------------------------------------- */

typedef struct {
    V333Ctx *st;
    int16_t  *W_loc[V333_MAX_BANDS];
    int32_t  *b_loc[V333_MAX_BANDS];
    uint32_t *hits_loc[V333_MAX_BANDS];
    uint32_t *nh_loc[V333_MAX_BANDS];
    uint16_t *fire_own[V333_MAX_BANDS];
    int32_t   w_head_loc[V333_N_HEADS * V333_MAX_DEPTH];
    int32_t   w_copy_loc[3 * V333_MAX_DEPTH];
    uint32_t  wh_hits[V333_N_HEADS * V333_MAX_DEPTH];
    uint32_t  wc_hits[3 * V333_MAX_DEPTH];
    uint64_t  sum_f[V333_MAX_BANDS];
    uint64_t  n_tok;
} V333Worker;

static inline int32_t v333_merge_delta(int32_t sum_d, int n_act, uint32_t sum_h, int merge_mode) {
    if (n_act <= 1 || merge_mode == 3) return sum_d;
    if (merge_mode == 0) return v333_div_round(sum_d, n_act);
    if (merge_mode == 1) {
        int idx = n_act <= 64 ? n_act : 64;
        return v333_div_round(sum_d * (int32_t)V333_RSQRT_Q8[idx], 256);
    }
    /* merge_mode == 2: adaptive hit-scaled (rare rows keep full step, hot rows use FedAvg) */
    int32_t div = (int32_t)((sum_h + 63u) >> 6);
    if (div < 1) div = 1;
    if (div > n_act) div = n_act;
    return v333_div_round(sum_d, div);
}

void v333_train_epoch_omp_c(
    int32_t N, const uint16_t *ids, const uint8_t *reset,
    int32_t MD, int32_t n_nodes_tot,
    int32_t attn_win, int32_t h2_win, int32_t head_mask, int32_t step_copy,
    int32_t h3_win, int32_t h3_content_only, int32_t h3_scale, int32_t h3_smooth_q8,
    int32_t n_threads, int32_t sync_chunk, int32_t ta_warm_toks, int32_t merge_mode,
    int32_t n_bands, V333Band *bands,
    const uint8_t *node_band, const int32_t *node_bidx, const uint8_t *node_p1_q8,
    const uint64_t *tok_c64, const uint16_t *tok_bloom, const uint8_t *is_content,
    const uint8_t *tok_tier, const uint16_t *parity_toks, uint16_t nl_id,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits,
    const uint16_t *sig_lut, int32_t *w_head_q6, int32_t *w_copy_q6,
    uint64_t seed
) {
    int T = n_threads;
#ifdef _OPENMP
    if (T <= 0) T = omp_get_max_threads();
#else
    T = 1;
#endif
    if (T > 64) T = 64;

    uint64_t sum_f_tot[V333_MAX_BANDS] = {0, 0, 0};
    uint64_t n_tok_tot = 0;

    if (T <= 1 || sync_chunk <= 0 || N <= sync_chunk) {
        v333_train_seq_range(
            0, N, ids, reset, MD, n_nodes_tot,
            attn_win, h2_win, head_mask, step_copy,
            h3_win, h3_content_only, h3_scale, h3_smooth_q8,
            n_bands, bands, node_band, node_bidx, node_p1_q8,
            tok_c64, tok_bloom, is_content, tok_tier, parity_toks, nl_id,
            path_len, path_nodes, path_bits, sig_lut, w_head_q6, w_copy_q6,
            seed, 1, sum_f_tot, &n_tok_tot
        );
        for (int bi = 0; bi < n_bands; bi++) {
            uint64_t sum_l = 0, n_empty = 0;
            if (bands[bi].share_from < 0 && bands[bi].n_inc) {
                for (int c = 0; c < bands[bi].C; c++) {
                    sum_l += bands[bi].n_inc[c];
                    if (bands[bi].n_inc[c] == 0) n_empty++;
                }
            }
            bands[bi].stats[0] = n_tok_tot;
            bands[bi].stats[1] = sum_f_tot[bi];
            bands[bi].stats[2] = sum_l;
            bands[bi].stats[3] = n_empty;
        }
        return;
    }

    int32_t pos0 = 0;
    int any_unfrozen = 0;
    for (int bi = 0; bi < n_bands; bi++) {
        if (bands[bi].share_from < 0 && !bands[bi].freeze_ta) any_unfrozen = 1;
    }
    if (any_unfrozen && ta_warm_toks > 0) {
        pos0 = ta_warm_toks < N ? ta_warm_toks : N;
        v333_train_seq_range(
            0, pos0, ids, reset, MD, n_nodes_tot,
            attn_win, h2_win, head_mask, step_copy,
            h3_win, h3_content_only, h3_scale, h3_smooth_q8,
            n_bands, bands, node_band, node_bidx, node_p1_q8,
            tok_c64, tok_bloom, is_content, tok_tier, parity_toks, nl_id,
            path_len, path_nodes, path_bits, sig_lut, w_head_q6, w_copy_q6,
            seed, 0, sum_f_tot, &n_tok_tot
        );
        for (int bi = 0; bi < n_bands; bi++) bands[bi].freeze_ta = 1;
    }

    int use_h3 = (head_mask >= 0 && (head_mask & 8)) ? 1 : 0;
    int32_t overlap = attn_win;
    if (use_h3 && h3_win > overlap && h3_win <= V333_MAX_WIN) overlap = h3_win;
    if (overlap > V333_MAX_WIN) overlap = V333_MAX_WIN;

    if (pos0 < N) {
        V333Worker *wks = (V333Worker *)calloc((size_t)T, sizeof(V333Worker));
        for (int ti = 0; ti < T; ti++) {
            wks[ti].st = (V333Ctx *)calloc(1, sizeof(V333Ctx));
            for (int bi = 0; bi < n_bands; bi++) {
                size_t nw = (size_t)bands[bi].n_nodes * (size_t)bands[bi].C;
                size_t nn = (size_t)bands[bi].n_nodes;
                wks[ti].W_loc[bi]    = (int16_t *)malloc(nw * sizeof(int16_t));
                wks[ti].b_loc[bi]    = (int32_t *)malloc(nn * sizeof(int32_t));
                wks[ti].hits_loc[bi] = (uint32_t *)calloc(nn, sizeof(uint32_t));
                wks[ti].nh_loc[bi]   = (uint32_t *)malloc(nn * sizeof(uint32_t));
                if (bands[bi].share_from < 0 && bands[bi].C > 0) {
                    wks[ti].fire_own[bi] = (uint16_t *)malloc((size_t)(bands[bi].C + 1) * sizeof(uint16_t));
                }
            }
        }

        int32_t wave_span = T * sync_chunk;
        int32_t n_waves = (N - pos0 + wave_span - 1) / wave_span;
        int nh_sz = V333_N_HEADS * MD;
        int nc_sz = 3 * MD;

        #pragma omp parallel num_threads(T)
        {
#ifdef _OPENMP
            int ti = omp_get_thread_num();
#else
            int ti = 0;
#endif
            V333Worker *wk = &wks[ti];
            for (int bi = 0; bi < n_bands; bi++) {
                memcpy(wk->W_loc[bi], bands[bi].W_q6, (size_t)bands[bi].n_nodes * (size_t)bands[bi].C * sizeof(int16_t));
                memcpy(wk->b_loc[bi], bands[bi].b_q6, (size_t)bands[bi].n_nodes * sizeof(int32_t));
                memcpy(wk->nh_loc[bi], bands[bi].node_hits, (size_t)bands[bi].n_nodes * sizeof(uint32_t));
            }
            if (head_mask < 0) memcpy(wk->w_copy_loc, w_copy_q6, (size_t)nc_sz * sizeof(int32_t));
            else               memcpy(wk->w_head_loc, w_head_q6, (size_t)nh_sz * sizeof(int32_t));
            #pragma omp barrier

            uint64_t x[V333_NW_PAD];
            uint8_t xb[V333_EMPTY_LIT + 16] __attribute__((aligned(16)));
            const uint16_t *fire_ptr[V333_MAX_BANDS] = {NULL, NULL, NULL};
            int nf[V333_MAX_BANDS] = {0, 0, 0};

            for (int32_t wi = 0; wi < n_waves; wi++) {
                int32_t c_lo = pos0 + wi * wave_span + ti * sync_chunk;
                int32_t c_hi = c_lo + sync_chunk;
                if (c_hi > N) c_hi = N;

                if (head_mask < 0) memset(wk->wc_hits, 0, (size_t)nc_sz * sizeof(uint32_t));
                else               memset(wk->wh_hits, 0, (size_t)nh_sz * sizeof(uint32_t));

                if (c_lo < c_hi) {
                    uint64_t rng = (seed ^ ((uint64_t)(wi + 1) * 0x9E3779B97F4A7C15ULL) ^
                                    ((uint64_t)(ti + 1) * 0xBF58476D1CE4E5B9ULL));
                    if (!rng) rng = 0xCAFEBABE12345678ULL;

                    /* Warm strictly causal context overlap prefix respecting reset[] */
                    v333_ctx_reset(wk->st, n_nodes_tot, use_h3);
                    int32_t w_lo = c_lo - overlap;
                    if (w_lo < 0) w_lo = 0;
                    if (reset) {
                        for (int32_t k = c_lo - 1; k >= w_lo; k--) {
                            if (reset[k]) { w_lo = k; break; }
                        }
                    }
                    for (int32_t k = w_lo; k < c_lo; k++) {
                        uint16_t yt = ids[k];
                        v333_ctx_push(wk->st, yt, tok_c64[yt], tok_bloom, is_content[yt],
                                      parity_toks, nl_id, use_h3, h3_win, h3_content_only,
                                      MD, path_len, path_nodes, path_bits);
                    }

                    for (int32_t t = c_lo; t < c_hi; t++) {
                        if (reset && reset[t]) v333_ctx_reset(wk->st, n_nodes_tot, use_h3);
                        uint16_t y = ids[t];
                        if (wk->st->ring_len > 0) {
                            V333AttnCands ac;
                            v333_ctx_extract(wk->st, tok_bloom, tok_tier, tok_c64,
                                             attn_win, h2_win, head_mask, x, NULL, &ac);
                            v333_unpack_x_bytes(x, V333_NW_CTX, xb);
                            wk->n_tok++;

                            for (int bi = 0; bi < n_bands; bi++) {
                                const V333Band *b = &bands[bi];
                                if (b->share_from < 0) {
                                    nf[bi] = v333_eval_sparse(b->C, b->lit0, b->lit1, xb, wk->fire_own[bi]);
                                    fire_ptr[bi] = wk->fire_own[bi];
                                } else {
                                    int src = b->share_from;
                                    fire_ptr[bi] = fire_ptr[src];
                                    nf[bi] = (b->C >= bands[src].C) ? nf[src] : v333_count_lt(fire_ptr[src], nf[src], (uint16_t)b->C);
                                }
                                wk->sum_f[bi] += (uint64_t)nf[bi];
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
                                const V333Band *b = &bands[bi];
                                const uint16_t *fp = fire_ptr[bi];
                                int nfi = nf[bi];
                                int16_t *wrow = wk->W_loc[bi] + (size_t)u * b->C;

                                int32_t acc = v333_dot_q6(wrow, fp, nfi);
                                int32_t v = (wk->b_loc[bi][u] >> 6) + v333_shr_trunc(acc, b->w_rsh);

                                int32_t hv[V333_N_HEADS];
                                int32_t se = 0, sf = 0;
                                int es = 0, fs = 0;
                                if (head_mask < 0) {
                                    es = (ac.leg_ex_big ? 1 : 0) * MD + d;
                                    fs = 2 * MD + d;
                                    se = v333_leg_copy_sgn(ac.leg_ex_tok, d, node, MD, path_len, path_nodes, path_bits);
                                    sf = v333_leg_copy_sgn(ac.leg_fz_tok, d, node, MD, path_len, path_nodes, path_bits);
                                    if (se) v += (wk->w_copy_loc[es] >> 6) * se;
                                    if (sf) v += (wk->w_copy_loc[fs] >> 6) * sf;
                                } else {
                                    v333_head_votes(wk->st, &ac, head_mask, d, node, MD,
                                                    path_len, path_nodes, path_bits,
                                                    node_p1_q8, h3_scale, h3_smooth_q8, act, hv);
                                    for (int h = 0; h < V333_N_HEADS; h++) {
                                        if (hv[h]) v += v333_shr_trunc((wk->w_head_loc[h * MD + d] >> 6) * hv[h], 4);
                                    }
                                }

                                int32_t eq8 = v333_sig_err_q8((int)pb[d], v, sig_lut);
                                wk->hits_loc[bi][u]++;
                                uint32_t nh = ++wk->nh_loc[bi][u];
                                int32_t sw = b->step_w, sb = b->step_b;
                                if (nh < 512u) { sw *= 2; }
                                else if (nh > 131072u) { if (sw > 8) sw >>= 2; if (sb > 4) sb >>= 2; }
                                else if (nh > 32768u) { if (sw > 4) sw >>= 1; if (sb > 2) sb >>= 1; }

                                if (sw > 0 && nfi > 0) {
                                    int32_t dw = v333_shr8_stoch(eq8 * sw, (uint32_t)(v333_xs64(&rng) & 255ULL));
                                    if (dw != 0) {
                                        for (int i = 0; i < nfi; i++) {
                                            uint16_t c = fp[i];
                                            wrow[c] = v333_clamp_i16((int32_t)wrow[c] + dw, -V333_W_CAP_Q6, V333_W_CAP_Q6);
                                        }
                                    }
                                }
                                if (sb > 0) {
                                    wk->b_loc[bi][u] = v333_clamp_i32(wk->b_loc[bi][u] + v333_shr_trunc(eq8 * sb, 8), -V333_B_CAP_Q6, V333_B_CAP_Q6);
                                }
                                if (step_copy > 0) {
                                    if (head_mask < 0) {
                                        if (se) { wk->w_copy_loc[es] = v333_clamp_i32(wk->w_copy_loc[es] + v333_shr_trunc(eq8 * se * step_copy, 8), 0, 24576); wk->wc_hits[es]++; }
                                        if (sf) { wk->w_copy_loc[fs] = v333_clamp_i32(wk->w_copy_loc[fs] + v333_shr_trunc(eq8 * sf * step_copy, 8), 0, 24576); wk->wc_hits[fs]++; }
                                    } else {
                                        for (int h = 0; h < V333_N_HEADS; h++) {
                                            if (hv[h]) {
                                                int idx = h * MD + d;
                                                wk->w_head_loc[idx] = v333_clamp_i32(wk->w_head_loc[idx] + v333_shr_trunc(eq8 * hv[h] * step_copy, 12), 0, 24576);
                                                wk->wh_hits[idx]++;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        v333_ctx_push(wk->st, y, tok_c64[y], tok_bloom, is_content[y],
                                      parity_toks, nl_id, use_h3, h3_win, h3_content_only,
                                      MD, path_len, path_nodes, path_bits);
                    }
                }

                #pragma omp barrier

                /* Deterministic parallel row-wise delta merge + broadcast */
                for (int bi = 0; bi < n_bands; bi++) {
                    int32_t nn = bands[bi].n_nodes;
                    int32_t C = bands[bi].C;
                    int16_t *W_base = bands[bi].W_q6;
                    int32_t *b_base = bands[bi].b_q6;
                    uint32_t *nh_base = bands[bi].node_hits;

                    #pragma omp for schedule(dynamic, 32)
                    for (int32_t u = 0; u < nn; u++) {
                        int act_t[64];
                        int n_act = 0;
                        uint32_t sum_h = 0;
                        for (int k = 0; k < T; k++) {
                            uint32_t hk = wks[k].hits_loc[bi][u];
                            if (hk > 0u) {
                                act_t[n_act++] = k;
                                sum_h += hk;
                                wks[k].hits_loc[bi][u] = 0u;
                            }
                        }
                        if (n_act == 0) continue;
                        size_t off = (size_t)u * (size_t)C;
                        int16_t *wb = W_base + off;
                        if (n_act == 1) {
                            const int16_t *ws = wks[act_t[0]].W_loc[bi] + off;
                            memcpy(wb, ws, (size_t)C * sizeof(int16_t));
                            b_base[u] = wks[act_t[0]].b_loc[bi][u];
                        } else {
                            for (int32_t c = 0; c < C; c++) {
                                int32_t bw = (int32_t)wb[c];
                                int32_t sd = 0;
                                for (int a = 0; a < n_act; a++) {
                                    sd += (int32_t)wks[act_t[a]].W_loc[bi][off + (size_t)c] - bw;
                                }
                                wb[c] = v333_clamp_i16(bw + v333_merge_delta(sd, n_act, sum_h, merge_mode),
                                                       -V333_W_CAP_Q6, V333_W_CAP_Q6);
                            }
                            int32_t bb = b_base[u];
                            int32_t sdb = 0;
                            for (int a = 0; a < n_act; a++) {
                                sdb += wks[act_t[a]].b_loc[bi][u] - bb;
                            }
                            b_base[u] = v333_clamp_i32(bb + v333_merge_delta(sdb, n_act, sum_h, merge_mode),
                                                       -V333_B_CAP_Q6, V333_B_CAP_Q6);
                        }
                        uint32_t new_nh = nh_base[u] + sum_h;
                        nh_base[u] = new_nh;
                        if (wi + 1 < n_waves) {
                            for (int k = 0; k < T; k++) {
                                memcpy(wks[k].W_loc[bi] + off, wb, (size_t)C * sizeof(int16_t));
                                wks[k].b_loc[bi][u] = b_base[u];
                                wks[k].nh_loc[bi][u] = new_nh;
                            }
                        }
                    }
                }

                #pragma omp single
                {
                    if (head_mask < 0) {
                        for (int i = 0; i < nc_sz; i++) {
                            int n_act = 0; int32_t sd = 0, bw = w_copy_q6[i];
                            for (int k = 0; k < T; k++) {
                                if (wks[k].wc_hits[i] > 0u) { n_act++; sd += wks[k].w_copy_loc[i] - bw; }
                            }
                            if (n_act > 0) w_copy_q6[i] = v333_clamp_i32(bw + v333_div_round(sd, n_act), 0, 24576);
                        }
                    } else {
                        for (int i = 0; i < nh_sz; i++) {
                            int n_act = 0; int32_t sd = 0, bw = w_head_q6[i];
                            for (int k = 0; k < T; k++) {
                                if (wks[k].wh_hits[i] > 0u) { n_act++; sd += wks[k].w_head_loc[i] - bw; }
                            }
                            if (n_act > 0) w_head_q6[i] = v333_clamp_i32(bw + v333_div_round(sd, n_act), 0, 24576);
                        }
                    }
                }
                if (wi + 1 < n_waves) {
                    if (head_mask < 0) memcpy(wk->w_copy_loc, w_copy_q6, (size_t)nc_sz * sizeof(int32_t));
                    else               memcpy(wk->w_head_loc, w_head_q6, (size_t)nh_sz * sizeof(int32_t));
                }
                #pragma omp barrier
            }
        }

        for (int ti = 0; ti < T; ti++) {
            n_tok_tot += wks[ti].n_tok;
            for (int bi = 0; bi < n_bands; bi++) {
                sum_f_tot[bi] += wks[ti].sum_f[bi];
                free(wks[ti].W_loc[bi]);
                free(wks[ti].b_loc[bi]);
                free(wks[ti].hits_loc[bi]);
                free(wks[ti].nh_loc[bi]);
                free(wks[ti].fire_own[bi]);
            }
            free(wks[ti].st);
        }
        free(wks);
    }

    /* Per-epoch L1 shrinkage + stats */
    for (int bi = 0; bi < n_bands; bi++) {
        V333Band *b = &bands[bi];
        if (b->l1_shr > 0 && b->step_w > 0) {
            int64_t tot = (int64_t)b->n_nodes * (int64_t)b->C;
            int32_t s = b->l1_shr;
            int16_t *W = b->W_q6;
            #pragma omp parallel for num_threads(T) schedule(static)
            for (int64_t i = 0; i < tot; i++) {
                int32_t w = (int32_t)W[i];
                if (w > s) W[i] = (int16_t)(w - s);
                else if (w < -s) W[i] = (int16_t)(w + s);
                else W[i] = 0;
            }
        }
        uint64_t sum_l = 0, n_empty = 0;
        if (b->share_from < 0 && b->n_inc) {
            for (int c = 0; c < b->C; c++) {
                sum_l += b->n_inc[c];
                if (b->n_inc[c] == 0) n_empty++;
            }
        }
        b->stats[0] = n_tok_tot;
        b->stats[1] = sum_f_tot[bi];
        b->stats[2] = sum_l;
        b->stats[3] = n_empty;
    }
}

/* -------------------------------------------------------------------------
 * 7. Int8 Evaluation & Standalone Single-Core Streaming Greedy Timer
 * ------------------------------------------------------------------------- */

void v333_eval_int8_c(
    int32_t N, const uint16_t *ids, const uint8_t *reset,
    int32_t MD, int32_t n_nodes_tot,
    int32_t attn_win, int32_t h2_win, int32_t head_mask,
    int32_t h3_win, int32_t h3_content_only, int32_t h3_scale, int32_t h3_smooth_q8,
    int32_t use_dense_eval,
    int32_t n_bands, const V333Band *bands,
    const uint8_t *node_band, const int32_t *node_bidx, const uint8_t *node_p1_q8,
    const uint64_t *tok_c64, const uint16_t *tok_bloom, const uint8_t *is_content,
    const uint8_t *tok_tier, const uint16_t *parity_toks, uint16_t nl_id,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits,
    const int32_t *child_l, const int32_t *child_r,
    const int32_t *w_head8, const int32_t *w_copy8,
    int32_t *out_path_logits, uint16_t *out_pred, uint64_t *out_ns /* [12] */
) {
    V333Ctx *st = (V333Ctx *)calloc(1, sizeof(V333Ctx));
    int use_h3 = (head_mask >= 0 && (head_mask & 8)) ? 1 : 0;
    uint16_t *fire_own[V333_MAX_BANDS] = {NULL, NULL, NULL};
    const uint16_t *fire_ptr[V333_MAX_BANDS] = {NULL, NULL, NULL};
    int nf[V333_MAX_BANDS] = {0, 0, 0};
    uint64_t sum_f[V333_MAX_BANDS] = {0, 0, 0};
    for (int bi = 0; bi < n_bands; bi++) {
        if (bands[bi].share_from < 0 && bands[bi].C > 0) {
            fire_own[bi] = (uint16_t *)malloc((size_t)(bands[bi].C + 1) * sizeof(uint16_t));
        }
    }
    uint64_t x[V333_NW_PAD], nx[V333_NW_PAD];
    uint8_t xb[V333_EMPTY_LIT + 16] __attribute__((aligned(16)));
    uint64_t t_score = 0, t_greedy = 0, t_ctx = 0, t_clause = 0, t_walk = 0, t_push = 0, sum_steps = 0;

    for (int32_t t = 0; t < N; t++) {
        if (reset && reset[t]) v333_ctx_reset(st, n_nodes_tot, use_h3);
        uint16_t y = ids[t];
        int32_t *lo = out_path_logits + (size_t)t * MD;
        for (int d = 0; d < MD; d++) lo[d] = 0;

        if (st->ring_len > 0) {
            uint64_t t0 = v333_now_ns();
            V333AttnCands ac;
            v333_ctx_extract(st, tok_bloom, tok_tier, tok_c64, attn_win, h2_win, head_mask,
                             x, use_dense_eval ? nx : NULL, &ac);
            uint64_t t1 = v333_now_ns();
            if (!use_dense_eval) v333_unpack_x_bytes(x, V333_NW_CTX, xb);
            for (int bi = 0; bi < n_bands; bi++) {
                const V333Band *b = &bands[bi];
                if (b->share_from < 0) {
                    nf[bi] = use_dense_eval
                        ? v333_eval_dense_ref(b->C, b->inc, b->n_inc, nx, fire_own[bi])
                        : v333_eval_sparse(b->C, b->lit0, b->lit1, xb, fire_own[bi]);
                    fire_ptr[bi] = fire_own[bi];
                } else {
                    int src = b->share_from;
                    fire_ptr[bi] = fire_ptr[src];
                    nf[bi] = (b->C >= bands[src].C) ? nf[src] : v333_count_lt(fire_ptr[src], nf[src], (uint16_t)b->C);
                }
                sum_f[bi] += (uint64_t)nf[bi];
            }
            uint64_t t2 = v333_now_ns();
            t_ctx += (t1 - t0);
            t_clause += (t2 - t1);

            uint8_t act_s[4];
            for (int h = 0; h < 4; h++) act_s[h] = (uint8_t)((1u << ac.cnt[h]) - 1u);
            int plen = (int)path_len[y];
            const int32_t *pn = path_nodes + (size_t)y * MD;
            for (int d = 0; d < plen; d++) {
                lo[d] = v333_score_node_i8(st, &ac, n_bands, bands, fire_ptr, nf,
                                           node_band, node_bidx, node_p1_q8,
                                           pn[d], d, MD, head_mask, h3_scale, h3_smooth_q8,
                                           path_len, path_nodes, path_bits, w_head8, w_copy8, act_s);
            }
            uint64_t t3 = v333_now_ns();
            t_score += (t3 - t0);

            uint8_t act_g[4];
            for (int h = 0; h < 4; h++) act_g[h] = (uint8_t)((1u << ac.cnt[h]) - 1u);
            int32_t cur = 0, d = 0;
            while (cur >= 0 && d < MD) {
                int32_t v = v333_score_node_i8(st, &ac, n_bands, bands, fire_ptr, nf,
                                               node_band, node_bidx, node_p1_q8,
                                               cur, d, MD, head_mask, h3_scale, h3_smooth_q8,
                                               path_len, path_nodes, path_bits, w_head8, w_copy8, act_g);
                cur = (v > 0) ? child_r[cur] : child_l[cur];
                d++;
                sum_steps++;
            }
            uint64_t t4 = v333_now_ns();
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
        uint64_t tp0 = v333_now_ns();
        v333_ctx_push(st, y, tok_c64[y], tok_bloom, is_content[y], parity_toks, nl_id,
                      use_h3, h3_win, h3_content_only, MD, path_len, path_nodes, path_bits);
        t_push += (v333_now_ns() - tp0);
    }

    out_ns[0] = t_score; out_ns[1] = t_greedy; out_ns[2] = t_greedy + t_push;
    out_ns[3] = t_ctx;   out_ns[4] = t_clause; out_ns[5] = t_walk; out_ns[6] = t_push;
    out_ns[7] = sum_steps; out_ns[8] = sum_f[0]; out_ns[9] = sum_f[1]; out_ns[10] = sum_f[2];
    out_ns[11] = 0;
    for (int bi = 0; bi < n_bands; bi++) free(fire_own[bi]);
    free(st);
}

uint64_t v333_bench_greedy_c(
    int32_t N, const uint16_t *ids, const uint8_t *reset,
    int32_t MD, int32_t n_nodes_tot,
    int32_t attn_win, int32_t h2_win, int32_t head_mask,
    int32_t h3_win, int32_t h3_content_only, int32_t h3_scale, int32_t h3_smooth_q8,
    int32_t n_bands, const V333Band *bands,
    const uint8_t *node_band, const int32_t *node_bidx, const uint8_t *node_p1_q8,
    const uint64_t *tok_c64, const uint16_t *tok_bloom, const uint8_t *is_content,
    const uint8_t *tok_tier, const uint16_t *parity_toks, uint16_t nl_id,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits,
    const int32_t *child_l, const int32_t *child_r,
    const int32_t *w_head8, const int32_t *w_copy8,
    uint16_t *out_pred
) {
    V333Ctx *st = (V333Ctx *)calloc(1, sizeof(V333Ctx));
    int use_h3 = (head_mask >= 0 && (head_mask & 8)) ? 1 : 0;
    uint16_t *fire_own[V333_MAX_BANDS] = {NULL, NULL, NULL};
    const uint16_t *fire_ptr[V333_MAX_BANDS] = {NULL, NULL, NULL};
    int nf[V333_MAX_BANDS] = {0, 0, 0};
    for (int bi = 0; bi < n_bands; bi++) {
        if (bands[bi].share_from < 0 && bands[bi].C > 0) {
            fire_own[bi] = (uint16_t *)malloc((size_t)(bands[bi].C + 1) * sizeof(uint16_t));
        }
    }
    uint64_t x[V333_NW_PAD];
    uint8_t xb[V333_EMPTY_LIT + 16] __attribute__((aligned(16)));

    uint64_t t0 = v333_now_ns();
    for (int32_t t = 0; t < N; t++) {
        if (reset && reset[t]) v333_ctx_reset(st, n_nodes_tot, use_h3);
        if (st->ring_len > 0) {
            V333AttnCands ac;
            v333_ctx_extract(st, tok_bloom, tok_tier, tok_c64, attn_win, h2_win, head_mask, x, NULL, &ac);
            v333_unpack_x_bytes(x, V333_NW_CTX, xb);
            for (int bi = 0; bi < n_bands; bi++) {
                const V333Band *b = &bands[bi];
                if (b->share_from < 0) {
                    nf[bi] = v333_eval_sparse(b->C, b->lit0, b->lit1, xb, fire_own[bi]);
                    fire_ptr[bi] = fire_own[bi];
                } else {
                    int src = b->share_from;
                    fire_ptr[bi] = fire_ptr[src];
                    nf[bi] = (b->C >= bands[src].C) ? nf[src] : v333_count_lt(fire_ptr[src], nf[src], (uint16_t)b->C);
                }
            }
            uint8_t act[4];
            for (int h = 0; h < 4; h++) act[h] = (uint8_t)((1u << ac.cnt[h]) - 1u);
            int32_t cur = 0, d = 0;
            while (cur >= 0 && d < MD) {
                int32_t v = v333_score_node_i8(st, &ac, n_bands, bands, fire_ptr, nf,
                                               node_band, node_bidx, node_p1_q8,
                                               cur, d, MD, head_mask, h3_scale, h3_smooth_q8,
                                               path_len, path_nodes, path_bits, w_head8, w_copy8, act);
                cur = (v > 0) ? child_r[cur] : child_l[cur];
                d++;
            }
            out_pred[t] = (cur < 0) ? (uint16_t)(-(cur + 1)) : 0;
        } else {
            out_pred[t] = 0;
        }
        uint16_t y = ids[t];
        v333_ctx_push(st, y, tok_c64[y], tok_bloom, is_content[y], parity_toks, nl_id,
                      use_h3, h3_win, h3_content_only, MD, path_len, path_nodes, path_bits);
    }
    uint64_t el = v333_now_ns() - t0;
    for (int bi = 0; bi < n_bands; bi++) free(fire_own[bi]);
    free(st);
    return el;
}

/* -------------------------------------------------------------------------
 * 8. Pure-Integer Streaming Generation (Greedy, Ancestral, Beam Top-K)
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t node;
    int32_t sc;      /* cumulative Q9 log-prob (<= 0) */
    uint8_t act[4];
} V333Beam;

typedef struct {
    uint16_t tok;
    int32_t  sc;
} V333Leaf;

static inline void v333_beam_ins(V333Beam *arr, int *cnt, int cap, V333Beam it) {
    int n = *cnt;
    if (n < cap) {
        int p = n;
        while (p > 0 && it.sc > arr[p - 1].sc) { arr[p] = arr[p - 1]; p--; }
        arr[p] = it;
        *cnt = n + 1;
    } else if (it.sc > arr[cap - 1].sc) {
        int p = cap - 1;
        while (p > 0 && it.sc > arr[p - 1].sc) { arr[p] = arr[p - 1]; p--; }
        arr[p] = it;
    }
}

static inline void v333_leaf_ins(V333Leaf *arr, int *cnt, int cap, uint16_t tok, int32_t sc) {
    int n = *cnt;
    if (n < cap) {
        int p = n;
        while (p > 0 && sc > arr[p - 1].sc) { arr[p] = arr[p - 1]; p--; }
        arr[p].tok = tok; arr[p].sc = sc;
        *cnt = n + 1;
    } else if (sc > arr[cap - 1].sc) {
        int p = cap - 1;
        while (p > 0 && sc > arr[p - 1].sc) { arr[p] = arr[p - 1]; p--; }
        arr[p].tok = tok; arr[p].sc = sc;
    }
}

static inline int v333_is_ngram_repeat(const uint16_t *hist, int hlen, uint16_t cand, int ng) {
    if (ng <= 1 || hlen < ng) return 0;
    int m = ng - 1;
    for (int i = 0; i <= hlen - ng; i++) {
        if (hist[i + m] != cand) continue;
        int ok = 1;
        for (int j = 0; j < m; j++) {
            if (hist[i + j] != hist[hlen - m + j]) { ok = 0; break; }
        }
        if (ok) return 1;
    }
    return 0;
}

uint64_t v333_generate_batch_c(
    int32_t n_prompts, const uint16_t *prompt_ids, const int32_t *prompt_off,
    int32_t gen_len, int32_t top_k, int32_t beam_w, int32_t no_repeat_ngram,
    int32_t MD, int32_t n_nodes_tot,
    int32_t attn_win, int32_t h2_win, int32_t head_mask,
    int32_t h3_win, int32_t h3_content_only, int32_t h3_scale, int32_t h3_smooth_q8,
    int32_t n_bands, const V333Band *bands,
    const uint8_t *node_band, const int32_t *node_bidx, const uint8_t *node_p1_q8,
    const uint64_t *tok_c64, const uint16_t *tok_bloom, const uint8_t *is_content,
    const uint8_t *tok_tier, const uint16_t *parity_toks, uint16_t nl_id,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits,
    const int32_t *child_l, const int32_t *child_r,
    const int32_t *w_head8, const int32_t *w_copy8,
    const uint16_t *sig_lut,      /* [1025] Q16 sigmoid */
    const int16_t  *log_sig_lut,  /* [1025] Q9 ln(sigmoid((i-512)/64)) <= 0 */
    const uint16_t *exp_lut_q16,  /* [1025] Q16 exp(-i/128) */
    uint64_t seed,
    uint16_t *out_gen             /* [n_prompts * gen_len] */
) {
    V333Ctx *st = (V333Ctx *)calloc(1, sizeof(V333Ctx));
    int use_h3 = (head_mask >= 0 && (head_mask & 8)) ? 1 : 0;
    uint16_t *fire_own[V333_MAX_BANDS] = {NULL, NULL, NULL};
    const uint16_t *fire_ptr[V333_MAX_BANDS] = {NULL, NULL, NULL};
    int nf[V333_MAX_BANDS] = {0, 0, 0};
    for (int bi = 0; bi < n_bands; bi++) {
        if (bands[bi].share_from < 0 && bands[bi].C > 0) {
            fire_own[bi] = (uint16_t *)malloc((size_t)(bands[bi].C + 1) * sizeof(uint16_t));
        }
    }
    int B = beam_w;
    if (B < 4) B = 4;
    if (B > V333_MAX_BEAM) B = V333_MAX_BEAM;
    if (top_k > B) B = top_k <= V333_MAX_BEAM ? top_k : V333_MAX_BEAM;

    int32_t max_plen = 0;
    for (int pi = 0; pi < n_prompts; pi++) {
        int32_t pl = prompt_off[pi + 1] - prompt_off[pi];
        if (pl > max_plen) max_plen = pl;
    }
    uint16_t *hist = (uint16_t *)malloc((size_t)(max_plen + gen_len + 4) * sizeof(uint16_t));

    uint64_t x[V333_NW_PAD];
    uint8_t xb[V333_EMPTY_LIT + 16] __attribute__((aligned(16)));
    uint64_t t_gen = 0;

    for (int pi = 0; pi < n_prompts; pi++) {
        v333_ctx_reset(st, n_nodes_tot, use_h3);
        int32_t p0 = prompt_off[pi], p1 = prompt_off[pi + 1];
        int hlen = 0;
        for (int32_t i = p0; i < p1; i++) {
            uint16_t yt = prompt_ids[i];
            hist[hlen++] = yt;
            v333_ctx_push(st, yt, tok_c64[yt], tok_bloom, is_content[yt], parity_toks, nl_id,
                          use_h3, h3_win, h3_content_only, MD, path_len, path_nodes, path_bits);
        }
        uint64_t rng = seed + (uint64_t)(pi + 1) * 0x9E3779B97F4A7C15ULL + (uint64_t)(top_k + 3) * 0xBF58476D1CE4E5B9ULL;
        if (!rng) rng = 0x123456789ABCDEFULL;

        uint64_t tg0 = v333_now_ns();
        for (int g = 0; g < gen_len; g++) {
            V333AttnCands ac;
            v333_ctx_extract(st, tok_bloom, tok_tier, tok_c64, attn_win, h2_win, head_mask, x, NULL, &ac);
            v333_unpack_x_bytes(x, V333_NW_CTX, xb);
            for (int bi = 0; bi < n_bands; bi++) {
                const V333Band *b = &bands[bi];
                if (b->share_from < 0) {
                    nf[bi] = v333_eval_sparse(b->C, b->lit0, b->lit1, xb, fire_own[bi]);
                    fire_ptr[bi] = fire_own[bi];
                } else {
                    int src = b->share_from;
                    fire_ptr[bi] = fire_ptr[src];
                    nf[bi] = (b->C >= bands[src].C) ? nf[src] : v333_count_lt(fire_ptr[src], nf[src], (uint16_t)b->C);
                }
            }

            uint16_t nxt = 0;
            if ((top_k == 1 || top_k == 0) && no_repeat_ngram <= 1) {
                uint8_t act[4];
                for (int h = 0; h < 4; h++) act[h] = (uint8_t)((1u << ac.cnt[h]) - 1u);
                int32_t cur = 0, d = 0;
                while (cur >= 0 && d < MD) {
                    int32_t v = v333_score_node_i8(st, &ac, n_bands, bands, fire_ptr, nf,
                                                   node_band, node_bidx, node_p1_q8,
                                                   cur, d, MD, head_mask, h3_scale, h3_smooth_q8,
                                                   path_len, path_nodes, path_bits, w_head8, w_copy8, act);
                    int go_r;
                    if (top_k == 1) {
                        go_r = (v > 0);
                    } else {
                        int32_t idx = v333_clamp_i32(v, -V333_SIG_HALF, V333_SIG_HALF) + V333_SIG_HALF;
                        uint32_t u16 = (uint32_t)(v333_xs64(&rng) & 65535ULL);
                        go_r = (u16 < (uint32_t)sig_lut[idx]);
                    }
                    cur = go_r ? child_r[cur] : child_l[cur];
                    d++;
                }
                nxt = (cur < 0) ? (uint16_t)(-(cur + 1)) : 0;
            } else {
                /* Exact pure-integer beam search -> top-K leaf categorical draw */
                V333Beam cur_b[V333_MAX_BEAM], nxt_b[V333_MAX_BEAM];
                V333Leaf leaves[V333_MAX_BEAM], leaves_all[V333_MAX_BEAM];
                int n_cur = 1, n_lf = 0, n_lfa = 0;
                cur_b[0].node = 0; cur_b[0].sc = 0;
                for (int h = 0; h < 4; h++) cur_b[0].act[h] = (uint8_t)((1u << ac.cnt[h]) - 1u);

                for (int d = 0; d < MD && n_cur > 0; d++) {
                    int n_nxt = 0;
                    for (int bi = 0; bi < n_cur; bi++) {
                        int32_t node = cur_b[bi].node;
                        uint8_t act_l[4];
                        for (int h = 0; h < 4; h++) act_l[h] = cur_b[bi].act[h];
                        int32_t v = v333_score_node_i8(st, &ac, n_bands, bands, fire_ptr, nf,
                                                       node_band, node_bidx, node_p1_q8,
                                                       node, d, MD, head_mask, h3_scale, h3_smooth_q8,
                                                       path_len, path_nodes, path_bits, w_head8, w_copy8, act_l);
                        int32_t idx = v333_clamp_i32(v, -V333_SIG_HALF, V333_SIG_HALF) + V333_SIG_HALF;
                        int32_t sc_r = cur_b[bi].sc + (int32_t)log_sig_lut[idx];
                        int32_t sc_l = cur_b[bi].sc + (int32_t)log_sig_lut[1024 - idx];

                        int32_t cl = child_l[node], cr = child_r[node];
                        if (cl < 0) {
                            uint16_t tok = (uint16_t)(-(cl + 1));
                            v333_leaf_ins(leaves_all, &n_lfa, B, tok, sc_l);
                            if (no_repeat_ngram <= 1 || !v333_is_ngram_repeat(hist, hlen, tok, no_repeat_ngram)) {
                                v333_leaf_ins(leaves, &n_lf, B, tok, sc_l);
                            }
                        } else {
                            V333Beam nb; nb.node = cl; nb.sc = sc_l;
                            for (int h = 0; h < 4; h++) nb.act[h] = act_l[h];
                            v333_beam_ins(nxt_b, &n_nxt, B, nb);
                        }
                        if (cr < 0) {
                            uint16_t tok = (uint16_t)(-(cr + 1));
                            v333_leaf_ins(leaves_all, &n_lfa, B, tok, sc_r);
                            if (no_repeat_ngram <= 1 || !v333_is_ngram_repeat(hist, hlen, tok, no_repeat_ngram)) {
                                v333_leaf_ins(leaves, &n_lf, B, tok, sc_r);
                            }
                        } else {
                            V333Beam nb; nb.node = cr; nb.sc = sc_r;
                            for (int h = 0; h < 4; h++) nb.act[h] = act_l[h];
                            v333_beam_ins(nxt_b, &n_nxt, B, nb);
                        }
                    }
                    n_cur = n_nxt;
                    for (int bi = 0; bi < n_cur; bi++) cur_b[bi] = nxt_b[bi];
                }

                const V333Leaf *pool = (n_lf > 0) ? leaves : leaves_all;
                int np = (n_lf > 0) ? n_lf : n_lfa;
                if (np <= 0) {
                    nxt = 0;
                } else if (top_k <= 1 || np == 1) {
                    nxt = pool[0].tok;
                } else {
                    int K = top_k < np ? top_k : np;
                    int32_t smax = pool[0].sc;
                    uint64_t wt[V333_MAX_BEAM];
                    uint64_t tot = 0;
                    for (int k = 0; k < K; k++) {
                        /* diff is in Q9 nats; convert to Q7 index (>> 2) for exp_lut_q16 (exp(-i/128)) */
                        int32_t diff_q7 = (smax - pool[k].sc) >> 2;
                        if (diff_q7 < 0) diff_q7 = 0;
                        if (diff_q7 > 1024) diff_q7 = 1024;
                        uint64_t wk = (uint64_t)exp_lut_q16[diff_q7];
                        if (wk == 0ULL) wk = 1ULL;
                        wt[k] = wk;
                        tot += wk;
                    }
                    uint64_t pick = v333_xs64(&rng) % tot;
                    uint64_t acc = 0;
                    nxt = pool[0].tok;
                    for (int k = 0; k < K; k++) {
                        acc += wt[k];
                        if (pick < acc) { nxt = pool[k].tok; break; }
                    }
                }
            }
            out_gen[(size_t)pi * (size_t)gen_len + (size_t)g] = nxt;
            hist[hlen++] = nxt;
            v333_ctx_push(st, nxt, tok_c64[nxt], tok_bloom, is_content[nxt], parity_toks, nl_id,
                          use_h3, h3_win, h3_content_only, MD, path_len, path_nodes, path_bits);
        }
        t_gen += (v333_now_ns() - tg0);
    }

    free(hist);
    for (int bi = 0; bi < n_bands; bi++) free(fire_own[bi]);
    free(st);
    return t_gen;
}
