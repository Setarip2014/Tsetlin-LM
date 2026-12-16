/*
 * tsetlin_v33_binary_kernel.c
 *
 * Pure-Integer, Zero-Float, Zero-Backprop Native Binary-Output Tsetlin Machine Kernel (`v33`).
 *
 * Implements:
 *   1. Exact 6-bit bit-sliced Tsetlin Automata (SWAR across 64 literals/uint64_t, 0 FP,
 *      states 0..63, threshold 32; plane 5 stored contiguously in `inc[]` as the exact
 *      1-bit inference inclusion mask).
 *   2. Exact branchless Type Ia / Type Ib / Type II feedback with literal budget `L_max`,
 *      supporting both:
 *        - `fb_mode = 0`: Classic Granmo linear threshold feedback `(T +- clip(v)) / (2T)`
 *        - `fb_mode = 1`: Pure-integer Q16 Boltzmann sigmoid feedback (`SIGMOID_LUT`)
 *   3. Multi-timescale streaming binary context builder (`0` FP):
 *        - `ctx_mode = 0`: Local 4-token window (`t-1..t-4`: 64-bit semantic code + neg,
 *          plus sparse 128-bit positive-only lexical Bloom for `t-1, t-2`; `NW=12`, 768 lits)
 *        - `ctx_mode = 1`: `+state` (adds 64b fast ~8-tok, 64b med ~32-tok, 64b slow ~128-tok
 *          content-word semantic registers + 48b decayed lexical Bloom + 16b unsupervised
 *          parity/position/frequency latches; `NW=16`, 1024 lits)
 *        - `ctx_mode = 2`: `+state+mem` (adds 256-tok POPCNT associative induction exact +
 *          fuzzy next-token 64-bit semantic hints; `NW=18`, 1152 lits)
 *   4. Two native binary-output heads sharing the single Coalesced TM clause pool:
 *        - Mode A: Parallel Verbose Semantic ECOC (`M = 13, 64, 128` bits) + `XOR`/`POPCNT`
 *          Hamming decoder.
 *        - Mode B: Autoregressive Semantic Binary Tree (balanced 13-bit, frequency-weighted
 *          semantic Huffman tree up to depth 24, or raw 8-bit byte tree) with optional
 *          pure-integer POPCNT induction-copy gate and `O(log V)` greedy bit-by-bit decode.
 *   5. Anchored-Clause Binary Tree (`v33-ABT`): exact `O(1)` feature-hashed lexical/semantic
 *      conjunctions voting on the binary tree nodes (reference control isolating clause
 *      discovery vs. tree factorization at matched byte budgets).
 *
 * Compile:
 *   gcc -O3 -march=native -Wall -Wextra -Werror -shared -fPIC \
 *       -o /tmp/libtsetlin_v33.so tsetlin_v33_binary_kernel.c
 *
 * Verify 0 FP instructions:
 *   objdump -d /tmp/libtsetlin_v33.so | rg '\b(add|sub|mul|div|sqrt|cvt|comi|ucomi|fmadd)(ss|sd|ps|pd)\b'
 */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define V33_MAX_NW       20
#define V33_ATTN_WIN     256
#define V33_MAX_DEPTH    24
#define V33_W_CAP_Q6     8128   /* 127 * 64 */
#define V33_B_CAP_Q6     32768  /* 512 * 64 */
#define V33_SIG_HALF     512    /* SIGMOID_LUT[1025] covers logit v in [-512, +512], tau=64 */

/* -------------------------------------------------------------------------
 * 1. Exact Pure-Integer Primitives
 * ------------------------------------------------------------------------- */

static inline uint64_t v33_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t v33_xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static inline uint64_t v33_mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint64_t v33_prob_mask(uint64_t *rng, int k) {
    if (k <= 0) return ~0ULL;
    uint64_t m = v33_xorshift64(rng);
    for (int i = 1; i < k; i++) {
        m &= v33_xorshift64(rng);
    }
    return m;
}

static inline int32_t v33_clamp_i32(int32_t x, int32_t lo, int32_t hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline int16_t v33_clamp_i16(int32_t x, int32_t lo, int32_t hi) {
    if (x < lo) return (int16_t)lo;
    if (x > hi) return (int16_t)hi;
    return (int16_t)x;
}

static inline int32_t v33_q6_to_i8(int16_t w) {
    int32_t x = (int32_t)w;
    int32_t v = (x + 32 + (x >> 31)) >> 6;
    if (v < -127) return -127;
    if (v > 127) return 127;
    return v;
}

static inline int32_t v33_shr_trunc(int32_t x, int sh) {
    if (sh <= 0) return x;
    int32_t mask = (1 << sh) - 1;
    return (x + ((x >> 31) & mask)) >> sh;
}

static inline int32_t v33_sig_q16(const uint16_t *sig_lut, int32_t v) {
    int32_t idx = v33_clamp_i32(v, -V33_SIG_HALF, V33_SIG_HALF) + V33_SIG_HALF;
    return (int32_t)sig_lut[idx];
}

/* Signed error in [-65536, +65536]: positive if target=1, negative if target=0 */
static inline int32_t v33_bin_err_q16(
    int bit, int32_t v, int fb_mode, int32_t T_granmo, const uint16_t *sig_lut
) {
    if (fb_mode == 1) {
        int32_t p = v33_sig_q16(sig_lut, v);
        return bit ? (65536 - p) : -p;
    } else {
        /* Classic Granmo linear clamp: p_fb = (T - clip(v)) / (2T) for y=1, -(T + clip(v)) / (2T) for y=0 */
        int32_t vc = v33_clamp_i32(v, -T_granmo, T_granmo);
        int32_t denom = T_granmo * 2;
        if (denom <= 0) denom = 1;
        if (bit) {
            return (int32_t)(((int64_t)(T_granmo - vc) << 16) / denom);
        } else {
            return -(int32_t)(((int64_t)(T_granmo + vc) << 16) / denom);
        }
    }
}

/* -------------------------------------------------------------------------
 * 2. Exact 6-bit Bit-Sliced Tsetlin Automata (SWAR, 64 literals/word)
 * -------------------------------------------------------------------------
 * `bp` stores planes 0..4 as layout [c * 5 * NW + p * NW + w].
 * `inc` stores plane 5 (MSB, threshold 32) as layout [c * NW + w].
 */

static inline void v33_ta6_inc_word(
    uint64_t *bp_c, uint64_t *inc_c, int NW, int w, uint64_t m
) {
    if (!m) return;
    uint64_t *b0 = bp_c + 0 * NW + w;
    uint64_t *b1 = bp_c + 1 * NW + w;
    uint64_t *b2 = bp_c + 2 * NW + w;
    uint64_t *b3 = bp_c + 3 * NW + w;
    uint64_t *b4 = bp_c + 4 * NW + w;
    uint64_t *b5 = inc_c + w;
    uint64_t not_max = ~(*b0 & *b1 & *b2 & *b3 & *b4 & *b5);
    uint64_t c = m & not_max;
    uint64_t t;
    t = *b0; *b0 = t ^ c; c &= t;
    t = *b1; *b1 = t ^ c; c &= t;
    t = *b2; *b2 = t ^ c; c &= t;
    t = *b3; *b3 = t ^ c; c &= t;
    t = *b4; *b4 = t ^ c; c &= t;
    *b5 ^= c;
}

static inline void v33_ta6_dec_word(
    uint64_t *bp_c, uint64_t *inc_c, int NW, int w, uint64_t m
) {
    if (!m) return;
    uint64_t *b0 = bp_c + 0 * NW + w;
    uint64_t *b1 = bp_c + 1 * NW + w;
    uint64_t *b2 = bp_c + 2 * NW + w;
    uint64_t *b3 = bp_c + 3 * NW + w;
    uint64_t *b4 = bp_c + 4 * NW + w;
    uint64_t *b5 = inc_c + w;
    uint64_t not_min = (*b0 | *b1 | *b2 | *b3 | *b4 | *b5);
    uint64_t b = m & not_min;
    uint64_t t;
    t = *b0; *b0 = t ^ b; b &= ~t;
    t = *b1; *b1 = t ^ b; b &= ~t;
    t = *b2; *b2 = t ^ b; b &= ~t;
    t = *b3; *b3 = t ^ b; b &= ~t;
    t = *b4; *b4 = t ^ b; b &= ~t;
    *b5 ^= b;
}

static inline void v33_ta6_set_state(
    uint64_t *bp_c, uint64_t *inc_c, int NW, int w, int bit_pos, int state
) {
    uint64_t bit = 1ULL << bit_pos;
    uint64_t nbit = ~bit;
    for (int p = 0; p < 5; p++) {
        if ((state >> p) & 1) bp_c[p * NW + w] |= bit;
        else                  bp_c[p * NW + w] &= nbit;
    }
    if ((state >> 5) & 1) inc_c[w] |= bit;
    else                  inc_c[w] &= nbit;
}

static inline void v33_recount_clause(
    const uint64_t *inc_c, int NW, uint8_t *n_inc_c, uint8_t *first_w_c
) {
    int cnt = 0;
    int fw = 0;
    int seen = 0;
    for (int w = 0; w < NW; w++) {
        uint64_t v = inc_c[w];
        if (v) {
            if (!seen) { fw = w; seen = 1; }
            cnt += __builtin_popcountll(v);
        }
    }
    if (cnt > 255) cnt = 255;
    *n_inc_c = (uint8_t)cnt;
    *first_w_c = (uint8_t)fw;
}

/* Type Ia: clause fired (or empty bootstrap) and wants to fire MORE.
 * If currently empty, pick `boot_k` random active `1`-bits of `x` and set them to state 32. */
static inline void v33_clause_type_ia(
    uint64_t *bp_c, uint64_t *inc_c, uint8_t *n_inc_c, uint8_t *first_w_c,
    int NW, const uint64_t *x, const uint64_t *nx,
    int l_max, int k_mem, int k_fgt, int k_reinf_drop, int boot_k, uint64_t *rng
) {
    int ni = (int)(*n_inc_c);
    if (ni == 0) {
        /* Bootstrap an empty clause with `boot_k` random active literals from `x` */
        int added = 0;
        for (int tries = 0; tries < boot_k * 8 && added < boot_k && added < l_max; tries++) {
            uint64_t r = v33_xorshift64(rng);
            int w = (int)((r >> 8) % (uint64_t)NW);
            uint64_t xw = x[w] & ~inc_c[w];
            if (!xw) continue;
            int pc = __builtin_popcountll(xw);
            int pick = (int)(r % (uint64_t)pc);
            while (pick > 0) {
                xw &= (xw - 1);
                pick--;
            }
            int bp_idx = __builtin_ctzll(xw);
            v33_ta6_set_state(bp_c, inc_c, NW, w, bp_idx, 32);
            added++;
        }
        v33_recount_clause(inc_c, NW, n_inc_c, first_w_c);
        return;
    }

    int can_add = (ni < l_max);
    for (int w = 0; w < NW; w++) {
        uint64_t iw = inc_c[w];
        /* Reinforce already-included 1-literals with prob (1 - 2^-k_reinf_drop) */
        uint64_t m_reinf = iw & ~v33_prob_mask(rng, k_reinf_drop);
        /* Memorize excluded 1-literals if below L_max */
        uint64_t m_mem = 0ULL;
        if (can_add) {
            m_mem = (~iw) & x[w] & v33_prob_mask(rng, k_mem);
            /* Cap new inclusions crossing 31 -> 32 so ni stays <= l_max */
            uint64_t at31 = (~iw) & bp_c[0 * NW + w] & bp_c[1 * NW + w] &
                            bp_c[2 * NW + w] & bp_c[3 * NW + w] & bp_c[4 * NW + w];
            uint64_t cross = m_mem & at31;
            int room = l_max - ni;
            int nc = __builtin_popcountll(cross);
            if (nc > room) {
                uint64_t keep = 0ULL;
                uint64_t tmp = cross;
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
        v33_ta6_inc_word(bp_c, inc_c, NW, w, m_reinf | m_mem);
        /* Forget excluded 0-literals with prob 2^-k_fgt */
        uint64_t m_fgt = (~iw) & nx[w] & v33_prob_mask(rng, k_fgt);
        v33_ta6_dec_word(bp_c, inc_c, NW, w, m_fgt);
    }
    v33_recount_clause(inc_c, NW, n_inc_c, first_w_c);
}

/* Type Ib: clause did NOT fire, gently forget all literals with prob 2^-k_ib */
static inline void v33_clause_type_ib(
    uint64_t *bp_c, uint64_t *inc_c, uint8_t *n_inc_c, uint8_t *first_w_c,
    int NW, int k_ib, uint64_t *rng
) {
    if (*n_inc_c == 0) return;
    for (int w = 0; w < NW; w++) {
        uint64_t m = v33_prob_mask(rng, k_ib);
        v33_ta6_dec_word(bp_c, inc_c, NW, w, m);
    }
    v33_recount_clause(inc_c, NW, n_inc_c, first_w_c);
}

/* Type II: clause fired falsely, specialize by incrementing excluded 0-literals (up to L_max) */
static inline void v33_clause_type_ii(
    uint64_t *bp_c, uint64_t *inc_c, uint8_t *n_inc_c, uint8_t *first_w_c,
    int NW, const uint64_t *nx, int l_max, int k_t2, uint64_t *rng
) {
    int ni = (int)(*n_inc_c);
    if (ni == 0 || ni >= l_max) return;
    for (int w = 0; w < NW && ni < l_max; w++) {
        uint64_t iw = inc_c[w];
        uint64_t m = (~iw) & nx[w] & v33_prob_mask(rng, k_t2);
        if (!m) continue;
        uint64_t at31 = (~iw) & bp_c[0 * NW + w] & bp_c[1 * NW + w] &
                        bp_c[2 * NW + w] & bp_c[3 * NW + w] & bp_c[4 * NW + w];
        uint64_t cross = m & at31;
        int room = l_max - ni;
        int nc = __builtin_popcountll(cross);
        if (nc > room) {
            uint64_t keep = 0ULL;
            uint64_t tmp = cross;
            for (int r = 0; r < room && tmp; r++) {
                uint64_t lsb = tmp & (~tmp + 1);
                keep |= lsb;
                tmp ^= lsb;
            }
            m = (m & ~cross) | keep;
            nc = room;
        }
        ni += nc;
        v33_ta6_inc_word(bp_c, inc_c, NW, w, m);
    }
    v33_recount_clause(inc_c, NW, n_inc_c, first_w_c);
}

/* Initialize bit-sliced 6-bit TA array to `init_state` (e.g., 28..31) */
void v33_init_ta6_c(
    int32_t C, int32_t NW, int32_t init_state, int32_t jitter, uint64_t seed,
    uint64_t *bp, uint64_t *inc, uint8_t *n_inc, uint8_t *first_w
) {
    memset(bp, 0, (size_t)C * 5 * NW * sizeof(uint64_t));
    memset(inc, 0, (size_t)C * NW * sizeof(uint64_t));
    memset(n_inc, 0, (size_t)C);
    memset(first_w, 0, (size_t)C);
    uint64_t rng = seed ? seed : 0x123456789ABCDEF0ULL;
    for (int c = 0; c < C; c++) {
        uint64_t *bp_c = bp + (size_t)c * 5 * NW;
        uint64_t *inc_c = inc + (size_t)c * NW;
        for (int w = 0; w < NW; w++) {
            for (int b = 0; b < 64; b++) {
                int st = init_state;
                if (jitter > 0) {
                    st -= (int)(v33_xorshift64(&rng) % (uint64_t)(jitter + 1));
                }
                if (st < 0) st = 0;
                if (st > 63) st = 63;
                v33_ta6_set_state(bp_c, inc_c, NW, w, b, st);
            }
        }
        v33_recount_clause(inc_c, NW, &n_inc[c], &first_w[c]);
    }
}

/* -------------------------------------------------------------------------
 * 3. Streaming Pure-Integer Binary Context State (Multi-Timescale + POPCNT)
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t cnt_f[64];       /* Fast ~8-tok semantic register */
    int32_t cnt_m[64];       /* Med ~32-tok semantic register */
    int32_t cnt_s[64];       /* Slow ~128-tok content-word semantic register */
    uint8_t bloom_age[48];   /* Decaying 48-bit lexical Bloom (last ~16 content toks) */
    uint8_t parity_bits;     /* Unsupervised parity latches (3 auto tokens + nl) */
    uint32_t dist_nl;
    uint32_t dist_doc;
    uint16_t ring_tok[V33_ATTN_WIN];
    uint64_t ring_c64[V33_ATTN_WIN];
    int32_t  ring_len;
    int32_t  ring_pos;
} V33CtxState;

static inline void v33_ctx_reset(V33CtxState *st) {
    memset(st, 0, sizeof(*st));
}

static inline uint64_t v33_pack_sign64(const int32_t *cnt) {
    uint64_t out = 0ULL;
    for (int b = 0; b < 64; b++) {
        if (cnt[b] > 0) out |= (1ULL << b);
    }
    return out;
}

static inline void v33_ctx_push_tok(
    V33CtxState *st, uint16_t tok, uint64_t c64,
    const uint16_t *tok_bloom, uint8_t is_content,
    const uint16_t *parity_toks, uint16_t nl_id, int ctx_mode
) {
    st->ring_tok[st->ring_pos] = tok;
    st->ring_c64[st->ring_pos] = c64;
    st->ring_pos = (st->ring_pos + 1) & (V33_ATTN_WIN - 1);
    if (st->ring_len < V33_ATTN_WIN) st->ring_len++;
    st->dist_doc++;
    if (tok == nl_id) {
        st->dist_nl = 0;
        st->parity_bits ^= 0x08;
    } else {
        st->dist_nl++;
    }
    for (int p = 0; p < 3; p++) {
        if (tok == parity_toks[p]) st->parity_bits ^= (uint8_t)(1u << p);
    }
    if (ctx_mode < 1) return;

    for (int b = 0; b < 64; b++) {
        int32_t sgn = ((c64 >> b) & 1ULL) ? 16 : -16;
        int32_t cf = st->cnt_f[b];
        st->cnt_f[b] = cf - v33_shr_trunc(cf, 3) + sgn;
        int32_t cm = st->cnt_m[b];
        st->cnt_m[b] = cm - v33_shr_trunc(cm, 5) + sgn;
        if (is_content) {
            int32_t cs = st->cnt_s[b];
            st->cnt_s[b] = cs - v33_shr_trunc(cs, 7) + sgn;
        }
    }
    for (int b = 0; b < 48; b++) {
        if (st->bloom_age[b] > 0) st->bloom_age[b]--;
    }
    if (is_content) {
        for (int k = 0; k < 2; k++) {
            uint16_t bi = tok_bloom[(size_t)tok * 4 + k] % 48;
            st->bloom_age[bi] = 16;
        }
    }
}

static inline void v33_ctx_extract(
    const V33CtxState *st, int ctx_mode, int byte_mode,
    const uint64_t *tok_c64, const uint16_t *tok_bloom, const uint8_t *tok_tier,
    uint64_t *x, uint64_t *nx, int NW,
    int32_t *out_ex_tok, int32_t *out_ex_big, int32_t *out_fz_tok
) {
    (void)tok_c64;
    for (int w = 0; w < NW; w++) x[w] = 0ULL;
    *out_ex_tok = -1;
    *out_ex_big = 0;
    *out_fz_tok = -1;
    if (st->ring_len <= 0) {
        for (int w = 0; w < NW; w++) nx[w] = ~0ULL;
        return;
    }

    int len = st->ring_len;
    int rp = st->ring_pos;
    int i1 = (rp - 1) & (V33_ATTN_WIN - 1);
    uint16_t t1 = st->ring_tok[i1];
    uint64_t c1 = st->ring_c64[i1];

    if (byte_mode) {
        /* Raw byte mode: last 8 bytes (exact one-hot 96-bit/128-bit for t-1..t-4 + 64b codes for t-5..t-8) */
        for (int lag = 0; lag < 4 && lag < len; lag++) {
            int idx = (rp - 1 - lag) & (V33_ATTN_WIN - 1);
            uint16_t tb = st->ring_tok[idx];
            uint32_t bb = (uint32_t)(tb & 127);
            x[lag * 2 + (bb >> 6)] |= (1ULL << (bb & 63));
        }
        /* w8..w11: semantic/hashed 64b code for t-1..t-4? Better: exact one-hot t-5, t-6 (4 words) */
        for (int lag = 4; lag < 6 && lag < len; lag++) {
            int idx = (rp - 1 - lag) & (V33_ATTN_WIN - 1);
            uint16_t tb = st->ring_tok[idx];
            uint32_t bb = (uint32_t)(tb & 127);
            x[lag * 2 + (bb >> 6)] |= (1ULL << (bb & 63));
        }
        if (ctx_mode >= 1 && NW >= 16) {
            /* Exact one-hot t-7, t-8 */
            for (int lag = 6; lag < 8 && lag < len; lag++) {
                int idx = (rp - 1 - lag) & (V33_ATTN_WIN - 1);
                uint16_t tb = st->ring_tok[idx];
                uint32_t bb = (uint32_t)(tb & 127);
                x[lag * 2 + (bb >> 6)] |= (1ULL << (bb & 63));
            }
        }
        if (ctx_mode >= 2 && NW >= 18) {
            /* Decaying 48-bit lexical Bloom + parity/dist + byte bigram/trigram suffix match */
            uint64_t bm = 0ULL;
            for (int b = 0; b < 48; b++) {
                if (st->bloom_age[b] > 0) bm |= (1ULL << b);
            }
            bm |= ((uint64_t)(st->parity_bits & 0x0F)) << 48;
            uint32_t dn = st->dist_nl;
            if (dn >= 2)  bm |= (1ULL << 52);
            if (dn >= 6)  bm |= (1ULL << 53);
            if (dn >= 16) bm |= (1ULL << 54);
            if (dn >= 48) bm |= (1ULL << 55);
            x[16] = bm;
            x[17] = v33_pack_sign64(st->cnt_m);
        }
        /* Find best exact 2-byte/3-byte/4-byte suffix match in last 256 bytes */
        if (len >= 4) {
            uint16_t t2 = st->ring_tok[(rp - 2) & (V33_ATTN_WIN - 1)];
            uint16_t t3 = st->ring_tok[(rp - 3) & (V33_ATTN_WIN - 1)];
            int best_ml = 1;
            int max_off = len - 3;
            for (int off = 1; off <= max_off; off++) {
                int p = (rp - 1 - off) & (V33_ATTN_WIN - 1); /* candidate prev byte */
                if (st->ring_tok[p] != t1) continue;
                int p2 = (p - 1) & (V33_ATTN_WIN - 1);
                if (st->ring_tok[p2] != t2) continue;
                int ml = 2;
                int p3 = (p - 2) & (V33_ATTN_WIN - 1);
                if (st->ring_tok[p3] == t3) ml = 3;
                if (ml > best_ml) {
                    best_ml = ml;
                    int pn = (p + 1) & (V33_ATTN_WIN - 1);
                    *out_ex_tok = (int32_t)st->ring_tok[pn];
                    *out_ex_big = (ml >= 3) ? 1 : 0;
                    if (ml >= 3) break;
                }
            }
        }
        for (int w = 0; w < NW; w++) nx[w] = ~x[w];
        return;
    }

    /* Word/BPE mode */
    x[0] = c1;
    x[1] = ~c1;
    const uint16_t *bl1 = tok_bloom + (size_t)t1 * 4;
    for (int k = 0; k < 4; k++) {
        uint16_t bi = bl1[k];
        x[2 + (bi >> 6)] |= (1ULL << (bi & 63));
    }
    uint16_t t2 = 0;
    uint64_t c2 = 0ULL;
    if (len >= 2) {
        int i2 = (rp - 2) & (V33_ATTN_WIN - 1);
        t2 = st->ring_tok[i2];
        c2 = st->ring_c64[i2];
        x[4] = c2;
        x[5] = ~c2;
        const uint16_t *bl2 = tok_bloom + (size_t)t2 * 4;
        for (int k = 0; k < 4; k++) {
            uint16_t bi = bl2[k];
            x[6 + (bi >> 6)] |= (1ULL << (bi & 63));
        }
    }
    if (len >= 3) {
        int i3 = (rp - 3) & (V33_ATTN_WIN - 1);
        uint64_t c3 = st->ring_c64[i3];
        x[8] = c3;
        x[9] = ~c3;
    }
    if (len >= 4) {
        int i4 = (rp - 4) & (V33_ATTN_WIN - 1);
        uint64_t c4 = st->ring_c64[i4];
        x[10] = c4;
        x[11] = ~c4;
    }

    if (ctx_mode >= 1 && NW >= 16) {
        x[12] = v33_pack_sign64(st->cnt_f);
        x[13] = v33_pack_sign64(st->cnt_m);
        x[14] = v33_pack_sign64(st->cnt_s);
        uint64_t meta = 0ULL;
        for (int b = 0; b < 48; b++) {
            if (st->bloom_age[b] > 0) meta |= (1ULL << b);
        }
        meta |= ((uint64_t)(st->parity_bits & 0x0F)) << 48;
        uint32_t dn = st->dist_nl;
        if (dn >= 1)  meta |= (1ULL << 52);
        if (dn >= 4)  meta |= (1ULL << 53);
        if (dn >= 12) meta |= (1ULL << 54);
        if (dn >= 32) meta |= (1ULL << 55);
        uint32_t dd = st->dist_doc;
        if (dd >= 8)   meta |= (1ULL << 56);
        if (dd >= 32)  meta |= (1ULL << 57);
        if (dd >= 128) meta |= (1ULL << 58);
        if (dd >= 512) meta |= (1ULL << 59);
        uint8_t tr = tok_tier[t1];
        for (int k = 0; k < 4; k++) {
            if (tr >= k) meta |= (1ULL << (60 + k));
        }
        x[15] = meta;
    }

    if (ctx_mode >= 2 && NW >= 18 && len >= 3) {
        int best_ex_p = -1;
        int best_ex_big = 0;
        int best_fz_p = -1;
        int best_fz_d = 999;
        int max_off = len - 2;
        for (int off = 1; off <= max_off; off++) {
            int p = (rp - 1 - off) & (V33_ATTN_WIN - 1);
            uint16_t tp = st->ring_tok[p];
            int pn = (p + 1) & (V33_ATTN_WIN - 1);
            if (tp == t1) {
                int p2 = (p - 1) & (V33_ATTN_WIN - 1);
                int is_big = (st->ring_tok[p2] == t2) ? 1 : 0;
                if (best_ex_p < 0 || (is_big && !best_ex_big)) {
                    best_ex_p = pn;
                    best_ex_big = is_big;
                }
            } else {
                int d = __builtin_popcountll(st->ring_c64[p] ^ c1);
                if (d < 20) {
                    int p2 = (p - 1) & (V33_ATTN_WIN - 1);
                    d += (__builtin_popcountll(st->ring_c64[p2] ^ c2) >> 1);
                    if (d < best_fz_d) {
                        best_fz_d = d;
                        best_fz_p = pn;
                    }
                }
            }
        }
        if (best_ex_p >= 0) {
            x[16] = st->ring_c64[best_ex_p];
            *out_ex_tok = (int32_t)st->ring_tok[best_ex_p];
            *out_ex_big = best_ex_big;
        }
        if (best_fz_p >= 0) {
            x[17] = st->ring_c64[best_fz_p];
            *out_fz_tok = (int32_t)st->ring_tok[best_fz_p];
        }
    }

    for (int w = 0; w < NW; w++) nx[w] = ~x[w];
}

/* Evaluate C clauses against packed `nx = ~x` with first-word early exit */
static inline int v33_eval_clauses(
    int C, int NW, const uint64_t *inc, const uint8_t *n_inc, const uint8_t *first_w,
    const uint64_t *nx, uint16_t *fire_list, uint16_t *empty_list, int *out_n_empty
) {
    int nf = 0;
    int ne = 0;
    for (int c = 0; c < C; c++) {
        if (n_inc[c] == 0) {
            if (empty_list) empty_list[ne++] = (uint16_t)c;
            continue;
        }
        const uint64_t *mc = inc + (size_t)c * NW;
        int fw = (int)first_w[c];
        if (mc[fw] & nx[fw]) continue;
        int ok = 1;
        for (int w = fw + 1; w < NW; w++) {
            if (mc[w] & nx[w]) { ok = 0; break; }
        }
        if (ok) fire_list[nf++] = (uint16_t)c;
    }
    if (out_n_empty) *out_n_empty = ne;
    return nf;
}

/* -------------------------------------------------------------------------
 * 4. Mode A: Parallel Verbose Semantic ECOC (M = 13, 64, 128 bits)
 * -------------------------------------------------------------------------
 * W_q6 layout: [C, M] int16 (contiguous over M for AVX2-friendly updates!)
 * b_q6 layout: [M] int32
 * tok_code_u64 layout: [V, MW] where MW = (M + 63) / 64 (1 or 2)
 */

void v33_ecoc_train_epoch_c(
    int32_t N, const uint16_t *ids, const uint8_t *reset,
    int32_t C, int32_t NW, int32_t M, int32_t ctx_mode, int32_t fb_mode,
    int32_t T_granmo, int32_t w_rsh, int32_t step_w, int32_t step_b,
    int32_t l_max, int32_t k_mem, int32_t k_fgt, int32_t k_ib, int32_t k_t2,
    int32_t k_reinf_drop, int32_t boot_k, int32_t k_ib_clauses, int32_t ta_skip,
    int32_t use_copy, int32_t step_copy, int32_t wd_period,
    uint64_t seed,
    const uint64_t *tok_c64, const uint16_t *tok_bloom, const uint8_t *is_content,
    const uint8_t *tok_tier, const uint16_t *parity_toks, uint16_t nl_id,
    const uint64_t *tok_code_u64, int32_t MW, const uint16_t *sig_lut,
    uint64_t *bp, uint64_t *inc, uint8_t *n_inc, uint8_t *first_w,
    int16_t *W_q6, int32_t *b_q6, int32_t *w_copy_q6,
    uint64_t *stats_out
) {
    V33CtxState st;
    v33_ctx_reset(&st);
    uint64_t rng = seed ? seed : 0xCAFEBABE12345678ULL;
    uint16_t *fire = (uint16_t *)malloc((size_t)C * sizeof(uint16_t));
    uint16_t *empty = (uint16_t *)malloc((size_t)C * sizeof(uint16_t));
    int32_t *votes = (int32_t *)malloc((size_t)M * sizeof(int32_t));
    int32_t *err_q8 = (int32_t *)malloc((size_t)M * sizeof(int32_t));
    int8_t  *ex_sgn = (int8_t *)malloc((size_t)M);
    int8_t  *fz_sgn = (int8_t *)malloc((size_t)M);
    uint64_t x[V33_MAX_NW], nx[V33_MAX_NW];

    uint64_t sum_fire = 0, sum_t1a = 0, sum_t1b = 0, sum_t2 = 0, n_tok = 0;

    for (int32_t t = 0; t < N; t++) {
        if (reset[t]) v33_ctx_reset(&st);
        uint16_t y = ids[t];

        if (st.ring_len > 0) {
            int32_t ex_tok = -1, ex_big = 0, fz_tok = -1;
            v33_ctx_extract(&st, ctx_mode, 0, tok_c64, tok_bloom, tok_tier,
                            x, nx, NW, &ex_tok, &ex_big, &fz_tok);
            int ne = 0;
            int nf = v33_eval_clauses(C, NW, inc, n_inc, first_w, nx, fire, empty, &ne);
            sum_fire += (uint64_t)nf;
            n_tok++;

            for (int m = 0; m < M; m++) votes[m] = b_q6[m] >> 6;
            for (int fi = 0; fi < nf; fi++) {
                int c = fire[fi];
                const int16_t *wc = W_q6 + (size_t)c * M;
                for (int m = 0; m < M; m++) {
                    votes[m] += v33_q6_to_i8(wc[m]);
                }
            }
            for (int m = 0; m < M; m++) votes[m] = v33_shr_trunc(votes[m] - (b_q6[m] >> 6), w_rsh) + (b_q6[m] >> 6);

            if (use_copy) {
                int32_t g_ex = (ex_tok >= 0) ? (w_copy_q6[ex_big ? 1 : 0] >> 6) : 0;
                int32_t g_fz = (fz_tok >= 0) ? (w_copy_q6[2] >> 6) : 0;
                for (int m = 0; m < M; m++) {
                    int mw = m >> 6, mb = m & 63;
                    int8_t se = 0, sf = 0;
                    if (ex_tok >= 0) {
                        se = ((tok_code_u64[(size_t)ex_tok * MW + mw] >> mb) & 1ULL) ? 1 : -1;
                        votes[m] += g_ex * se;
                    }
                    if (fz_tok >= 0) {
                        sf = ((tok_code_u64[(size_t)fz_tok * MW + mw] >> mb) & 1ULL) ? 1 : -1;
                        votes[m] += g_fz * sf;
                    }
                    ex_sgn[m] = se;
                    fz_sgn[m] = sf;
                }
            }

            const uint64_t *yc = tok_code_u64 + (size_t)y * MW;
            int32_t sum_ex_g = 0, sum_fz_g = 0;
            for (int m = 0; m < M; m++) {
                int bit = (int)((yc[m >> 6] >> (m & 63)) & 1ULL);
                int32_t eq16 = v33_bin_err_q16(bit, votes[m], fb_mode, T_granmo, sig_lut);
                int32_t eq8 = eq16 >> 8; /* [-256, +256] */
                err_q8[m] = eq8;
                b_q6[m] = v33_clamp_i32(b_q6[m] + ((eq8 * step_b) >> 8), -V33_B_CAP_Q6, V33_B_CAP_Q6);
                if (use_copy) {
                    sum_ex_g += eq8 * ex_sgn[m];
                    sum_fz_g += eq8 * fz_sgn[m];
                }
            }
            if (use_copy && step_copy > 0) {
                if (ex_tok >= 0) {
                    int idx = ex_big ? 1 : 0;
                    w_copy_q6[idx] = v33_clamp_i32(w_copy_q6[idx] + ((sum_ex_g * step_copy) >> 12), 0, 16384);
                }
                if (fz_tok >= 0) {
                    w_copy_q6[2] = v33_clamp_i32(w_copy_q6[2] + ((sum_fz_g * step_copy) >> 12), 0, 16384);
                }
            }

            int do_ta = (ta_skip <= 1) || ((t % ta_skip) == 0);

            /* Update weights of firing clauses + accumulate clause credit for Type Ia / II */
            for (int fi = 0; fi < nf; fi++) {
                int c = fire[fi];
                int16_t *wc = W_q6 + (size_t)c * M;
                int32_t cred = 0;
                for (int m = 0; m < M; m++) {
                    int32_t w8 = v33_q6_to_i8(wc[m]);
                    int32_t eq8 = err_q8[m];
                    cred += eq8 * w8;
                    int32_t dw = (eq8 * step_w) >> 8;
                    wc[m] = v33_clamp_i16((int32_t)wc[m] + dw, -V33_W_CAP_Q6, V33_W_CAP_Q6);
                }
                if (do_ta) {
                    /* Gate TA update probabilistically so clauses don't thrash on tiny residuals */
                    uint64_t r = v33_xorshift64(&rng);
                    if ((r & 3ULL) == 0ULL) {
                        if (cred > 0) {
                            v33_clause_type_ia(bp + (size_t)c * 5 * NW, inc + (size_t)c * NW,
                                               &n_inc[c], &first_w[c], NW, x, nx,
                                               l_max, k_mem, k_fgt, k_reinf_drop, boot_k, &rng);
                            sum_t1a++;
                        } else if (cred < 0) {
                            v33_clause_type_ii(bp + (size_t)c * 5 * NW, inc + (size_t)c * NW,
                                               &n_inc[c], &first_w[c], NW, nx,
                                               l_max, k_t2, &rng);
                            sum_t2++;
                        }
                    }
                }
            }

            /* Bootstrap a few empty clauses on every token (if any) */
            if (do_ta && ne > 0) {
                int nb = (ne < 8) ? ne : 8;
                for (int bi = 0; bi < nb; bi++) {
                    int c = empty[v33_xorshift64(&rng) % (uint64_t)ne];
                    if (n_inc[c] == 0) {
                        v33_clause_type_ia(bp + (size_t)c * 5 * NW, inc + (size_t)c * NW,
                                           &n_inc[c], &first_w[c], NW, x, nx,
                                           l_max, k_mem, k_fgt, k_reinf_drop, boot_k, &rng);
                        sum_t1a++;
                    }
                }
            }

            /* Type Ib on sampled non-firing clauses (directed toward a high-error bit) */
            if (do_ta && k_ib_clauses > 0) {
                int m_star = (int)(v33_xorshift64(&rng) % (uint64_t)M);
                int32_t e_star = err_q8[m_star];
                if (e_star != 0) {
                    int want_pos = (e_star > 0);
                    for (int s = 0; s < k_ib_clauses; s++) {
                        int c = (int)(v33_xorshift64(&rng) % (uint64_t)C);
                        if (n_inc[c] == 0) continue;
                        int16_t wm = W_q6[(size_t)c * M + m_star];
                        if ((want_pos && wm >= 0) || (!want_pos && wm <= 0)) {
                            v33_clause_type_ib(bp + (size_t)c * 5 * NW, inc + (size_t)c * NW,
                                               &n_inc[c], &first_w[c], NW, k_ib, &rng);
                            sum_t1b++;
                        }
                    }
                }
            }

            if (wd_period > 0 && (n_tok % (uint64_t)wd_period) == 0ULL) {
                size_t tot = (size_t)C * M;
                for (size_t i = 0; i < tot; i++) {
                    int16_t w = W_q6[i];
                    if (w > 0) W_q6[i] = w - 1;
                    else if (w < 0) W_q6[i] = w + 1;
                }
            }
        }

        v33_ctx_push_tok(&st, y, tok_c64[y], tok_bloom, is_content[y], parity_toks, nl_id, ctx_mode);
    }

    uint64_t sum_lits = 0, dead = 0;
    for (int c = 0; c < C; c++) {
        sum_lits += n_inc[c];
        if (n_inc[c] == 0) dead++;
    }
    stats_out[0] = n_tok;
    stats_out[1] = sum_fire;
    stats_out[2] = sum_lits;
    stats_out[3] = dead;
    stats_out[4] = sum_t1a;
    stats_out[5] = sum_t1b;
    stats_out[6] = sum_t2;

    free(fire); free(empty); free(votes); free(err_q8); free(ex_sgn); free(fz_sgn);
}

/* Pure-integer int8 ECOC inference: returns logits [N, M], hard-Hamming top1 predictions,
 * and exact ns elapsed (both bit-only and with full V-way XOR/POPCNT decode). */
void v33_ecoc_eval_int8_c(
    int32_t N, const uint16_t *ids, const uint8_t *reset,
    int32_t V, int32_t C, int32_t NW, int32_t M, int32_t ctx_mode, int32_t w_rsh,
    int32_t use_copy, int32_t do_popcnt_decode,
    const uint64_t *tok_c64, const uint16_t *tok_bloom, const uint8_t *is_content,
    const uint8_t *tok_tier, const uint16_t *parity_toks, uint16_t nl_id,
    const uint64_t *tok_code_u64, int32_t MW, const uint32_t *tok_rank,
    const uint64_t *inc, const uint8_t *n_inc, const uint8_t *first_w,
    const int8_t *W8, const int32_t *b8, const int32_t *w_copy8,
    int32_t *out_logits, uint16_t *out_pred_raw, uint16_t *out_pred_freq,
    uint64_t *out_ns
) {
    V33CtxState st;
    v33_ctx_reset(&st);
    uint16_t *fire = (uint16_t *)malloc((size_t)C * sizeof(uint16_t));
    int32_t *votes = (int32_t *)malloc((size_t)M * sizeof(int32_t));
    uint64_t x[V33_MAX_NW], nx[V33_MAX_NW];

    uint64_t t_bits = 0, t_dec = 0, sum_fire = 0;

    for (int32_t t = 0; t < N; t++) {
        if (reset[t]) v33_ctx_reset(&st);
        uint16_t y = ids[t];
        int32_t *lo = out_logits + (size_t)t * M;

        if (st.ring_len > 0) {
            uint64_t t0 = v33_now_ns();
            int32_t ex_tok = -1, ex_big = 0, fz_tok = -1;
            v33_ctx_extract(&st, ctx_mode, 0, tok_c64, tok_bloom, tok_tier,
                            x, nx, NW, &ex_tok, &ex_big, &fz_tok);
            int nf = v33_eval_clauses(C, NW, inc, n_inc, first_w, nx, fire, NULL, NULL);
            sum_fire += (uint64_t)nf;

            for (int m = 0; m < M; m++) votes[m] = 0;
            for (int fi = 0; fi < nf; fi++) {
                const int8_t *wc = W8 + (size_t)fire[fi] * M;
                for (int m = 0; m < M; m++) votes[m] += (int32_t)wc[m];
            }
            for (int m = 0; m < M; m++) {
                int32_t v = b8[m] + v33_shr_trunc(votes[m], w_rsh);
                if (use_copy) {
                    int mw = m >> 6, mb = m & 63;
                    if (ex_tok >= 0) {
                        int32_t se = ((tok_code_u64[(size_t)ex_tok * MW + mw] >> mb) & 1ULL) ? 1 : -1;
                        v += w_copy8[ex_big ? 1 : 0] * se;
                    }
                    if (fz_tok >= 0) {
                        int32_t sf = ((tok_code_u64[(size_t)fz_tok * MW + mw] >> mb) & 1ULL) ? 1 : -1;
                        v += w_copy8[2] * sf;
                    }
                }
                lo[m] = v;
            }
            uint64_t t1 = v33_now_ns();
            t_bits += (t1 - t0);

            if (do_popcnt_decode) {
                uint64_t p0 = 0ULL, p1 = 0ULL;
                for (int m = 0; m < M && m < 64; m++) {
                    if (lo[m] > 0) p0 |= (1ULL << m);
                }
                for (int m = 64; m < M && m < 128; m++) {
                    if (lo[m] > 0) p1 |= (1ULL << (m - 64));
                }
                int best_d_raw = 9999, best_v_raw = 0;
                int best_d_frq = 9999, best_v_frq = 0;
                uint32_t best_rk = 0xFFFFFFFFu;
                if (MW == 1) {
                    for (int v = 0; v < V; v++) {
                        int d = __builtin_popcountll(p0 ^ tok_code_u64[v]);
                        if (d < best_d_raw) { best_d_raw = d; best_v_raw = v; }
                        if (d < best_d_frq || (d == best_d_frq && tok_rank[v] < best_rk)) {
                            best_d_frq = d; best_v_frq = v; best_rk = tok_rank[v];
                        }
                    }
                } else {
                    for (int v = 0; v < V; v++) {
                        int d = __builtin_popcountll(p0 ^ tok_code_u64[(size_t)v * 2]) +
                                __builtin_popcountll(p1 ^ tok_code_u64[(size_t)v * 2 + 1]);
                        if (d < best_d_raw) { best_d_raw = d; best_v_raw = v; }
                        if (d < best_d_frq || (d == best_d_frq && tok_rank[v] < best_rk)) {
                            best_d_frq = d; best_v_frq = v; best_rk = tok_rank[v];
                        }
                    }
                }
                out_pred_raw[t] = (uint16_t)best_v_raw;
                out_pred_freq[t] = (uint16_t)best_v_frq;
                t_dec += (v33_now_ns() - t1);
            }
        } else {
            for (int m = 0; m < M; m++) lo[m] = b8[m];
            if (out_pred_raw) out_pred_raw[t] = 0;
            if (out_pred_freq) out_pred_freq[t] = 0;
        }
        v33_ctx_push_tok(&st, y, tok_c64[y], tok_bloom, is_content[y], parity_toks, nl_id, ctx_mode);
    }
    out_ns[0] = t_bits;
    out_ns[1] = t_dec;
    out_ns[2] = sum_fire;
    free(fire); free(votes);
}

/* -------------------------------------------------------------------------
 * 5. Mode B: Autoregressive Semantic Binary Tree (Coalesced TM)
 * -------------------------------------------------------------------------
 * Internal nodes indexed 0 .. N_NODES-1 (N_NODES = V - 1).
 * For each token y in 0..V-1:
 *   path_len[y]               in [1, max_depth]
 *   path_nodes[y * MD + d]    internal node index at depth d
 *   path_bits[y * MD + d]     target bit (0 or 1) at depth d
 * Tree topology for O(log V) greedy decode:
 *   child_l[node], child_r[node]: >= 0 internal node, < 0 leaf -(tok + 1)
 *
 * W_q6 layout: [N_NODES, C] int16
 * b_q6 layout: [N_NODES] int32
 *
 * Optional shared-depth bit head `W_d_q6 [MD, C]` is OFF (node-indexed W_q6 handles
 * exact prefix conditioning).
 */

static inline int32_t v33_node_copy_sgn(
    int32_t cand_tok, int d, int32_t node, int MD,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits
) {
    if (cand_tok < 0 || d >= (int)path_len[cand_tok]) return 0;
    if (path_nodes[(size_t)cand_tok * MD + d] != node) return 0;
    return path_bits[(size_t)cand_tok * MD + d] ? 1 : -1;
}

void v33_btree_train_epoch_c(
    int32_t N, const uint16_t *ids, const uint8_t *reset,
    int32_t C, int32_t NW, int32_t N_NODES, int32_t MD,
    int32_t ctx_mode, int32_t byte_mode, int32_t fb_mode,
    int32_t T_granmo, int32_t w_rsh, int32_t step_w, int32_t step_b,
    int32_t adapt_step,
    int32_t l_max, int32_t k_mem, int32_t k_fgt, int32_t k_ib, int32_t k_t2,
    int32_t k_reinf_drop, int32_t boot_k, int32_t k_ib_clauses, int32_t ta_skip,
    int32_t use_copy, int32_t step_copy, int32_t l1_shr_period,
    uint64_t seed,
    const uint64_t *tok_c64, const uint16_t *tok_bloom, const uint8_t *is_content,
    const uint8_t *tok_tier, const uint16_t *parity_toks, uint16_t nl_id,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits,
    const uint16_t *sig_lut,
    uint64_t *bp, uint64_t *inc, uint8_t *n_inc, uint8_t *first_w,
    int16_t *W_q6, int32_t *b_q6, int32_t *w_copy_q6, uint32_t *node_hits,
    uint64_t *stats_out
) {
    V33CtxState st;
    v33_ctx_reset(&st);
    uint64_t rng = seed ? seed : 0xFEEDFACE87654321ULL;
    uint16_t *fire = (uint16_t *)malloc((size_t)C * sizeof(uint16_t));
    uint16_t *empty = (uint16_t *)malloc((size_t)C * sizeof(uint16_t));
    int32_t *cred = (int32_t *)malloc((size_t)C * sizeof(int32_t));
    uint64_t x[V33_MAX_NW], nx[V33_MAX_NW];

    uint64_t sum_fire = 0, sum_t1a = 0, sum_t1b = 0, sum_t2 = 0, n_tok = 0, sum_steps = 0;

    for (int32_t t = 0; t < N; t++) {
        if (reset[t]) v33_ctx_reset(&st);
        uint16_t y = ids[t];

        if (st.ring_len > 0) {
            int32_t ex_tok = -1, ex_big = 0, fz_tok = -1;
            v33_ctx_extract(&st, ctx_mode, byte_mode, tok_c64, tok_bloom, tok_tier,
                            x, nx, NW, &ex_tok, &ex_big, &fz_tok);
            int ne = 0;
            int nf = v33_eval_clauses(C, NW, inc, n_inc, first_w, nx, fire, empty, &ne);
            sum_fire += (uint64_t)nf;
            n_tok++;

            int do_ta = (ta_skip <= 1) || ((t % ta_skip) == 0);
            if (do_ta) {
                for (int fi = 0; fi < nf; fi++) cred[fi] = 0;
            }

            int plen = (int)path_len[y];
            const int32_t *pn = path_nodes + (size_t)y * MD;
            const uint8_t *pb = path_bits + (size_t)y * MD;

            int best_d_node = -1;
            int32_t best_d_err = 0;
            int32_t best_d_abs = -1;

            for (int d = 0; d < plen; d++) {
                int32_t node = pn[d];
                int bit = (int)pb[d];
                int16_t *wn = W_q6 + (size_t)node * C;
                sum_steps++;

                int32_t acc = 0;
                for (int fi = 0; fi < nf; fi++) {
                    acc += v33_q6_to_i8(wn[fire[fi]]);
                }
                int32_t v = (b_q6[node] >> 6) + v33_shr_trunc(acc, w_rsh);

                int32_t se = 0, sf = 0;
                int ex_slot = (ex_big ? 1 : 0) * MD + d;
                int fz_slot = 2 * MD + d;
                if (use_copy) {
                    se = v33_node_copy_sgn(ex_tok, d, node, MD, path_len, path_nodes, path_bits);
                    sf = v33_node_copy_sgn(fz_tok, d, node, MD, path_len, path_nodes, path_bits);
                    if (se) v += (w_copy_q6[ex_slot] >> 6) * se;
                    if (sf) v += (w_copy_q6[fz_slot] >> 6) * sf;
                }

                int32_t eq16 = v33_bin_err_q16(bit, v, fb_mode, T_granmo, sig_lut);
                int32_t eq8 = eq16 >> 8;
                int32_t aeq = (eq8 >= 0) ? eq8 : -eq8;
                if (aeq > best_d_abs) {
                    best_d_abs = aeq;
                    best_d_node = node;
                    best_d_err = eq8;
                }

                /* Depth/hit-adaptive pure-integer step (rare deep nodes learn faster, root stabilizes) */
                int32_t sw = step_w;
                uint32_t nh = ++node_hits[node];
                if (adapt_step) {
                    if (nh < 512) sw = step_w * 2;
                    else if (nh > 131072) sw = (step_w > 8) ? (step_w >> 2) : step_w;
                    else if (nh > 32768) sw = (step_w > 4) ? (step_w >> 1) : step_w;
                }

                int32_t dw = (eq8 * sw) >> 8;
                if (dw != 0) {
                    for (int fi = 0; fi < nf; fi++) {
                        int c = fire[fi];
                        int32_t w_old = (int32_t)wn[c];
                        if (do_ta) cred[fi] += eq8 * v33_q6_to_i8((int16_t)w_old);
                        wn[c] = v33_clamp_i16(w_old + dw, -V33_W_CAP_Q6, V33_W_CAP_Q6);
                    }
                } else if (do_ta) {
                    for (int fi = 0; fi < nf; fi++) {
                        cred[fi] += eq8 * v33_q6_to_i8(wn[fire[fi]]);
                    }
                }

                if (step_b > 0) {
                    int32_t sb = step_b;
                    if (adapt_step && nh > 32768 && sb > 2) sb >>= 1;
                    b_q6[node] = v33_clamp_i32(b_q6[node] + ((eq8 * sb) >> 8), -V33_B_CAP_Q6, V33_B_CAP_Q6);
                }
                if (use_copy && step_copy > 0) {
                    if (se) w_copy_q6[ex_slot] = v33_clamp_i32(w_copy_q6[ex_slot] + ((eq8 * se * step_copy) >> 8), 0, 24576);
                    if (sf) w_copy_q6[fz_slot] = v33_clamp_i32(w_copy_q6[fz_slot] + ((eq8 * sf * step_copy) >> 8), 0, 24576);
                }
            }

            if (do_ta) {
                for (int fi = 0; fi < nf; fi++) {
                    uint64_t r = v33_xorshift64(&rng);
                    if ((r & 3ULL) != 0ULL) continue;
                    int c = fire[fi];
                    if (cred[fi] > 0) {
                        v33_clause_type_ia(bp + (size_t)c * 5 * NW, inc + (size_t)c * NW,
                                           &n_inc[c], &first_w[c], NW, x, nx,
                                           l_max, k_mem, k_fgt, k_reinf_drop, boot_k, &rng);
                        sum_t1a++;
                    } else if (cred[fi] < 0) {
                        v33_clause_type_ii(bp + (size_t)c * 5 * NW, inc + (size_t)c * NW,
                                           &n_inc[c], &first_w[c], NW, nx,
                                           l_max, k_t2, &rng);
                        sum_t2++;
                    }
                }
                if (ne > 0) {
                    int nb = (ne < 8) ? ne : 8;
                    for (int bi = 0; bi < nb; bi++) {
                        int c = empty[v33_xorshift64(&rng) % (uint64_t)ne];
                        if (n_inc[c] == 0) {
                            v33_clause_type_ia(bp + (size_t)c * 5 * NW, inc + (size_t)c * NW,
                                               &n_inc[c], &first_w[c], NW, x, nx,
                                               l_max, k_mem, k_fgt, k_reinf_drop, boot_k, &rng);
                            sum_t1a++;
                        }
                    }
                }
                if (k_ib_clauses > 0 && best_d_node >= 0 && best_d_err != 0) {
                    const int16_t *wn = W_q6 + (size_t)best_d_node * C;
                    int want_pos = (best_d_err > 0);
                    for (int s = 0; s < k_ib_clauses; s++) {
                        int c = (int)(v33_xorshift64(&rng) % (uint64_t)C);
                        if (n_inc[c] == 0) continue;
                        int16_t wc = wn[c];
                        if ((want_pos && wc >= 0) || (!want_pos && wc <= 0)) {
                            v33_clause_type_ib(bp + (size_t)c * 5 * NW, inc + (size_t)c * NW,
                                               &n_inc[c], &first_w[c], NW, k_ib, &rng);
                            sum_t1b++;
                        }
                    }
                }
            }

            if (l1_shr_period > 0 && (n_tok % (uint64_t)l1_shr_period) == 0ULL) {
                size_t tot = (size_t)N_NODES * C;
                for (size_t i = 0; i < tot; i++) {
                    int16_t w = W_q6[i];
                    if (w > 0) W_q6[i] = w - 1;
                    else if (w < 0) W_q6[i] = w + 1;
                }
            }
        }

        v33_ctx_push_tok(&st, y, tok_c64[y], tok_bloom, is_content[y], parity_toks, nl_id, ctx_mode);
    }

    uint64_t sum_lits = 0, dead = 0;
    for (int c = 0; c < C; c++) {
        sum_lits += n_inc[c];
        if (n_inc[c] == 0) dead++;
    }
    stats_out[0] = n_tok;
    stats_out[1] = sum_fire;
    stats_out[2] = sum_lits;
    stats_out[3] = dead;
    stats_out[4] = sum_t1a;
    stats_out[5] = sum_t1b;
    stats_out[6] = sum_t2;
    stats_out[7] = sum_steps;

    free(fire); free(empty); free(cred);
}

/* Pure-integer int8 Binary Tree eval:
 *   - Writes exact true-path logits `out_path_logits[N, MD]` for exact calibrated BPB.
 *   - Executes true O(log V) greedy bit-by-bit decode into `out_pred[N]`.
 *   - Measures exact pure-integer ns for true-path scoring (`out_ns[0]`) and greedy decode (`out_ns[1]`). */
void v33_btree_eval_int8_c(
    int32_t N, const uint16_t *ids, const uint8_t *reset,
    int32_t C, int32_t NW, int32_t MD,
    int32_t ctx_mode, int32_t byte_mode, int32_t w_rsh, int32_t use_copy,
    const uint64_t *tok_c64, const uint16_t *tok_bloom, const uint8_t *is_content,
    const uint8_t *tok_tier, const uint16_t *parity_toks, uint16_t nl_id,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits,
    const int32_t *child_l, const int32_t *child_r,
    const uint64_t *inc, const uint8_t *n_inc, const uint8_t *first_w,
    const int8_t *W8, const int32_t *b8, const int32_t *w_copy8,
    int32_t *out_path_logits, uint16_t *out_pred, uint64_t *out_ns
) {
    V33CtxState st;
    v33_ctx_reset(&st);
    uint16_t *fire = (uint16_t *)malloc((size_t)C * sizeof(uint16_t));
    uint64_t x[V33_MAX_NW], nx[V33_MAX_NW];
    uint64_t t_score = 0, t_greedy = 0, sum_fire = 0, sum_steps = 0;

    for (int32_t t = 0; t < N; t++) {
        if (reset[t]) v33_ctx_reset(&st);
        uint16_t y = ids[t];
        int32_t *lo = out_path_logits + (size_t)t * MD;
        for (int d = 0; d < MD; d++) lo[d] = 0;

        if (st.ring_len > 0) {
            uint64_t t0 = v33_now_ns();
            int32_t ex_tok = -1, ex_big = 0, fz_tok = -1;
            v33_ctx_extract(&st, ctx_mode, byte_mode, tok_c64, tok_bloom, tok_tier,
                            x, nx, NW, &ex_tok, &ex_big, &fz_tok);
            int nf = v33_eval_clauses(C, NW, inc, n_inc, first_w, nx, fire, NULL, NULL);
            uint64_t t_ctx = v33_now_ns();
            sum_fire += (uint64_t)nf;

            /* True-path scoring (for exact BPB) */
            int plen = (int)path_len[y];
            const int32_t *pn = path_nodes + (size_t)y * MD;
            for (int d = 0; d < plen; d++) {
                int32_t node = pn[d];
                const int8_t *wn = W8 + (size_t)node * C;
                int32_t acc = 0;
                for (int fi = 0; fi < nf; fi++) acc += (int32_t)wn[fire[fi]];
                int32_t v = b8[node] + v33_shr_trunc(acc, w_rsh);
                if (use_copy) {
                    int32_t se = v33_node_copy_sgn(ex_tok, d, node, MD, path_len, path_nodes, path_bits);
                    int32_t sf = v33_node_copy_sgn(fz_tok, d, node, MD, path_len, path_nodes, path_bits);
                    if (se) v += w_copy8[(ex_big ? 1 : 0) * MD + d] * se;
                    if (sf) v += w_copy8[2 * MD + d] * sf;
                }
                lo[d] = v;
            }
            uint64_t t1 = v33_now_ns();
            t_score += (t1 - t0);

            /* True standalone O(log V) greedy bit-by-bit decode (ctx+clauses+walk) */
            uint64_t tg0 = v33_now_ns();
            int32_t cur = 0;
            int d = 0;
            while (cur >= 0 && d < MD) {
                const int8_t *wn = W8 + (size_t)cur * C;
                int32_t acc = 0;
                for (int fi = 0; fi < nf; fi++) acc += (int32_t)wn[fire[fi]];
                int32_t v = b8[cur] + v33_shr_trunc(acc, w_rsh);
                if (use_copy) {
                    int32_t se = v33_node_copy_sgn(ex_tok, d, cur, MD, path_len, path_nodes, path_bits);
                    int32_t sf = v33_node_copy_sgn(fz_tok, d, cur, MD, path_len, path_nodes, path_bits);
                    if (se) v += w_copy8[(ex_big ? 1 : 0) * MD + d] * se;
                    if (sf) v += w_copy8[2 * MD + d] * sf;
                }
                cur = (v > 0) ? child_r[cur] : child_l[cur];
                d++;
                sum_steps++;
            }
            out_pred[t] = (cur < 0) ? (uint16_t)(-(cur + 1)) : 0;
            t_greedy += (t_ctx - t0) + (v33_now_ns() - tg0);
        } else {
            int plen = (int)path_len[y];
            const int32_t *pn = path_nodes + (size_t)y * MD;
            for (int d = 0; d < plen; d++) lo[d] = b8[pn[d]];
            out_pred[t] = 0;
        }
        v33_ctx_push_tok(&st, y, tok_c64[y], tok_bloom, is_content[y], parity_toks, nl_id, ctx_mode);
    }
    out_ns[0] = t_score;
    out_ns[1] = t_greedy;
    out_ns[2] = sum_fire;
    out_ns[3] = sum_steps;
    free(fire);
}

/* -------------------------------------------------------------------------
 * 6. Mode C: Anchored-Clause Binary Tree (v33-ABT)
 * -------------------------------------------------------------------------
 * Exact O(1) feature-hashed lexical/semantic boolean conjunctions voting on the
 * binary tree nodes (0 FP, 0 backprop, exact HT_SIZE-byte int8 footprint).
 * Used as a control to isolate dynamic clause discovery (BS-CTM) vs. binary-tree
 * factorization itself at equal byte budgets.
 */

static inline int v33_abt_keys(
    uint16_t t1, uint16_t t2, uint16_t t3, uint16_t t4,
    uint8_t c1, uint8_t c2, uint8_t c3, uint8_t c4,
    uint16_t topic, uint8_t parity, uint64_t *keys
) {
    int k = 0;
    keys[k++] = v33_mix64((0x1ULL << 60) | (uint64_t)t1);
    keys[k++] = v33_mix64((0x2ULL << 60) | (uint64_t)t2);
    keys[k++] = v33_mix64((0x3ULL << 60) | ((uint64_t)t1 << 14) | (uint64_t)t2);
    keys[k++] = v33_mix64((0x4ULL << 60) | ((uint64_t)t1 << 14) | (uint64_t)t3);
    keys[k++] = v33_mix64((0x5ULL << 60) | ((uint64_t)t1 << 28) | ((uint64_t)t2 << 14) | (uint64_t)t3);
    keys[k++] = v33_mix64((0x6ULL << 60) | ((uint64_t)t2 << 14) | (uint64_t)t3);
    keys[k++] = v33_mix64((0x7ULL << 60) | ((uint64_t)t1 << 14) | (uint64_t)t4);
    keys[k++] = v33_mix64((0x8ULL << 60) | (uint64_t)c1);
    keys[k++] = v33_mix64((0x9ULL << 60) | ((uint64_t)c1 << 8) | (uint64_t)c2);
    keys[k++] = v33_mix64((0xAULL << 60) | ((uint64_t)c1 << 16) | ((uint64_t)c2 << 8) | (uint64_t)c3);
    keys[k++] = v33_mix64((0xBULL << 60) | ((uint64_t)c1 << 24) | ((uint64_t)c2 << 16) | ((uint64_t)c3 << 8) | (uint64_t)c4);
    keys[k++] = v33_mix64((0xCULL << 60) | ((uint64_t)t1 << 8) | (uint64_t)c2);
    keys[k++] = v33_mix64((0xDULL << 60) | ((uint64_t)c1 << 14) | (uint64_t)t2);
    keys[k++] = v33_mix64((0xEULL << 60) | ((uint64_t)t1 << 10) | (uint64_t)topic);
    keys[k++] = v33_mix64((0xFULL << 60) | ((uint64_t)c1 << 10) | (uint64_t)topic);
    keys[k++] = v33_mix64(0x5555000000000000ULL | ((uint64_t)t1 << 4) | (uint64_t)(parity & 0x0F));
    return k;
}

void v33_abt_train_epoch_c(
    int32_t N, const uint16_t *ids, const uint8_t *reset,
    uint32_t ht_mask, int32_t MD, int32_t step_w, int32_t step_b,
    int32_t w_rsh, int32_t use_copy, int32_t step_copy, int32_t l1_shr,
    const uint8_t *tok_cls, const uint64_t *tok_c64, const uint8_t *is_content,
    const uint16_t *parity_toks, uint16_t nl_id,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits,
    const uint16_t *sig_lut,
    int16_t *W_q6, int32_t *b_q6, int32_t *w_copy_q6
) {
    uint16_t ring[V33_ATTN_WIN];
    int32_t cnt_s[16];
    int rlen = 0, rpos = 0;
    uint8_t parity = 0;
    memset(ring, 0, sizeof(ring));
    memset(cnt_s, 0, sizeof(cnt_s));
    uint64_t keys[16];

    for (int32_t t = 0; t < N; t++) {
        if (reset[t]) { rlen = 0; rpos = 0; parity = 0; memset(cnt_s, 0, sizeof(cnt_s)); }
        uint16_t y = ids[t];
        if (rlen > 0) {
            uint16_t t1 = ring[(rpos - 1) & 255];
            uint16_t t2 = (rlen >= 2) ? ring[(rpos - 2) & 255] : 0xFFFFu;
            uint16_t t3 = (rlen >= 3) ? ring[(rpos - 3) & 255] : 0xFFFFu;
            uint16_t t4 = (rlen >= 4) ? ring[(rpos - 4) & 255] : 0xFFFFu;
            uint8_t c1 = tok_cls[t1];
            uint8_t c2 = (rlen >= 2) ? tok_cls[t2] : 255;
            uint8_t c3 = (rlen >= 3) ? tok_cls[t3] : 255;
            uint8_t c4 = (rlen >= 4) ? tok_cls[t4] : 255;
            uint16_t topic = 0;
            for (int b = 0; b < 8; b++) if (cnt_s[b] > 0) topic |= (uint16_t)(1u << b);
            int nk = v33_abt_keys(t1, t2, t3, t4, c1, c2, c3, c4, topic, parity, keys);

            int32_t ex_tok = -1, ex_big = 0;
            if (use_copy && rlen >= 3) {
                int max_off = rlen - 2;
                for (int off = 1; off <= max_off; off++) {
                    int p = (rpos - 1 - off) & 255;
                    if (ring[p] == t1) {
                        int is_big = (ring[(p - 1) & 255] == t2) ? 1 : 0;
                        if (ex_tok < 0 || (is_big && !ex_big)) {
                            ex_tok = (int32_t)ring[(p + 1) & 255];
                            ex_big = is_big;
                            if (is_big) break;
                        }
                    }
                }
            }

            int plen = (int)path_len[y];
            const int32_t *pn = path_nodes + (size_t)y * MD;
            const uint8_t *pb = path_bits + (size_t)y * MD;
            uint32_t slots[16];
            for (int d = 0; d < plen; d++) {
                int32_t node = pn[d];
                uint64_t nh = (uint64_t)(uint32_t)node * 0x9E3779B97F4A7C15ULL;
                int32_t acc = 0;
                for (int k = 0; k < nk; k++) {
                    uint32_t sl = (uint32_t)((keys[k] ^ nh) & (uint64_t)ht_mask);
                    slots[k] = sl;
                    acc += v33_q6_to_i8(W_q6[sl]);
                }
                int32_t v = (b_q6[node] >> 6) + v33_shr_trunc(acc, w_rsh);
                int32_t se = 0;
                int ex_slot = (ex_big ? 1 : 0) * MD + d;
                if (use_copy) {
                    se = v33_node_copy_sgn(ex_tok, d, node, MD, path_len, path_nodes, path_bits);
                    if (se) v += (w_copy_q6[ex_slot] >> 6) * se;
                }
                int bit = (int)pb[d];
                int32_t eq8 = v33_bin_err_q16(bit, v, 1, 0, sig_lut) >> 8;
                int32_t dw = (eq8 * step_w) >> 8;
                if (dw != 0) {
                    for (int k = 0; k < nk; k++) {
                        uint32_t sl = slots[k];
                        W_q6[sl] = v33_clamp_i16((int32_t)W_q6[sl] + dw, -V33_W_CAP_Q6, V33_W_CAP_Q6);
                    }
                }
                if (step_b > 0) {
                    b_q6[node] = v33_clamp_i32(b_q6[node] + ((eq8 * step_b) >> 8), -V33_B_CAP_Q6, V33_B_CAP_Q6);
                }
                if (use_copy && step_copy > 0 && se) {
                    w_copy_q6[ex_slot] = v33_clamp_i32(w_copy_q6[ex_slot] + ((eq8 * se * step_copy) >> 8), 0, 24576);
                }
            }
        }
        ring[rpos] = y;
        rpos = (rpos + 1) & 255;
        if (rlen < 256) rlen++;
        if (y == nl_id) parity ^= 0x08;
        for (int p = 0; p < 3; p++) if (y == parity_toks[p]) parity ^= (uint8_t)(1u << p);
        if (is_content[y]) {
            uint64_t cy = tok_c64[y];
            for (int b = 0; b < 8; b++) {
                int32_t sgn = ((cy >> b) & 1ULL) ? 16 : -16;
                cnt_s[b] = cnt_s[b] - v33_shr_trunc(cnt_s[b], 6) + sgn;
            }
        }
    }
    if (l1_shr > 0) {
        size_t sz = (size_t)ht_mask + 1;
        for (size_t i = 0; i < sz; i++) {
            int32_t w = (int32_t)W_q6[i];
            if (w > l1_shr) W_q6[i] = (int16_t)(w - l1_shr);
            else if (w < -l1_shr) W_q6[i] = (int16_t)(w + l1_shr);
            else W_q6[i] = 0;
        }
    }
}

void v33_abt_eval_int8_c(
    int32_t N, const uint16_t *ids, const uint8_t *reset,
    uint32_t ht_mask, int32_t MD, int32_t w_rsh, int32_t use_copy,
    const uint8_t *tok_cls, const uint64_t *tok_c64, const uint8_t *is_content,
    const uint16_t *parity_toks, uint16_t nl_id,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits,
    const int32_t *child_l, const int32_t *child_r,
    const int8_t *W8, const int32_t *b8, const int32_t *w_copy8,
    int32_t *out_path_logits, uint16_t *out_pred, uint64_t *out_ns
) {
    uint16_t ring[V33_ATTN_WIN];
    int32_t cnt_s[16];
    int rlen = 0, rpos = 0;
    uint8_t parity = 0;
    memset(ring, 0, sizeof(ring));
    memset(cnt_s, 0, sizeof(cnt_s));
    uint64_t keys[16];
    uint64_t t_score = 0, t_greedy = 0, sum_steps = 0;

    for (int32_t t = 0; t < N; t++) {
        if (reset[t]) { rlen = 0; rpos = 0; parity = 0; memset(cnt_s, 0, sizeof(cnt_s)); }
        uint16_t y = ids[t];
        int32_t *lo = out_path_logits + (size_t)t * MD;
        for (int d = 0; d < MD; d++) lo[d] = 0;
        if (rlen > 0) {
            uint64_t t0 = v33_now_ns();
            uint16_t t1 = ring[(rpos - 1) & 255];
            uint16_t t2 = (rlen >= 2) ? ring[(rpos - 2) & 255] : 0xFFFFu;
            uint16_t t3 = (rlen >= 3) ? ring[(rpos - 3) & 255] : 0xFFFFu;
            uint16_t t4 = (rlen >= 4) ? ring[(rpos - 4) & 255] : 0xFFFFu;
            uint8_t c1 = tok_cls[t1];
            uint8_t c2 = (rlen >= 2) ? tok_cls[t2] : 255;
            uint8_t c3 = (rlen >= 3) ? tok_cls[t3] : 255;
            uint8_t c4 = (rlen >= 4) ? tok_cls[t4] : 255;
            uint16_t topic = 0;
            for (int b = 0; b < 8; b++) if (cnt_s[b] > 0) topic |= (uint16_t)(1u << b);
            int nk = v33_abt_keys(t1, t2, t3, t4, c1, c2, c3, c4, topic, parity, keys);

            int32_t ex_tok = -1, ex_big = 0;
            if (use_copy && rlen >= 3) {
                int max_off = rlen - 2;
                for (int off = 1; off <= max_off; off++) {
                    int p = (rpos - 1 - off) & 255;
                    if (ring[p] == t1) {
                        int is_big = (ring[(p - 1) & 255] == t2) ? 1 : 0;
                        if (ex_tok < 0 || (is_big && !ex_big)) {
                            ex_tok = (int32_t)ring[(p + 1) & 255];
                            ex_big = is_big;
                            if (is_big) break;
                        }
                    }
                }
            }

            uint64_t t_ctx = v33_now_ns();
            int plen = (int)path_len[y];
            const int32_t *pn = path_nodes + (size_t)y * MD;
            for (int d = 0; d < plen; d++) {
                int32_t node = pn[d];
                uint64_t nh = (uint64_t)(uint32_t)node * 0x9E3779B97F4A7C15ULL;
                int32_t acc = 0;
                for (int k = 0; k < nk; k++) {
                    acc += (int32_t)W8[(uint32_t)((keys[k] ^ nh) & (uint64_t)ht_mask)];
                }
                int32_t v = b8[node] + v33_shr_trunc(acc, w_rsh);
                if (use_copy) {
                    int32_t se = v33_node_copy_sgn(ex_tok, d, node, MD, path_len, path_nodes, path_bits);
                    if (se) v += w_copy8[(ex_big ? 1 : 0) * MD + d] * se;
                }
                lo[d] = v;
            }
            uint64_t t1_ns = v33_now_ns();
            t_score += (t1_ns - t0);

            uint64_t tg0 = v33_now_ns();
            int32_t cur = 0, d = 0;
            while (cur >= 0 && d < MD) {
                uint64_t nh = (uint64_t)(uint32_t)cur * 0x9E3779B97F4A7C15ULL;
                int32_t acc = 0;
                for (int k = 0; k < nk; k++) {
                    acc += (int32_t)W8[(uint32_t)((keys[k] ^ nh) & (uint64_t)ht_mask)];
                }
                int32_t v = b8[cur] + v33_shr_trunc(acc, w_rsh);
                if (use_copy) {
                    int32_t se = v33_node_copy_sgn(ex_tok, d, cur, MD, path_len, path_nodes, path_bits);
                    if (se) v += w_copy8[(ex_big ? 1 : 0) * MD + d] * se;
                }
                cur = (v > 0) ? child_r[cur] : child_l[cur];
                d++;
                sum_steps++;
            }
            out_pred[t] = (cur < 0) ? (uint16_t)(-(cur + 1)) : 0;
            t_greedy += (t_ctx - t0) + (v33_now_ns() - tg0);
        } else {
            int plen = (int)path_len[y];
            const int32_t *pn = path_nodes + (size_t)y * MD;
            for (int d = 0; d < plen; d++) lo[d] = b8[pn[d]];
            out_pred[t] = 0;
        }
        ring[rpos] = y;
        rpos = (rpos + 1) & 255;
        if (rlen < 256) rlen++;
        if (y == nl_id) parity ^= 0x08;
        for (int p = 0; p < 3; p++) if (y == parity_toks[p]) parity ^= (uint8_t)(1u << p);
        if (is_content[y]) {
            uint64_t cy = tok_c64[y];
            for (int b = 0; b < 8; b++) {
                int32_t sgn = ((cy >> b) & 1ULL) ? 16 : -16;
                cnt_s[b] = cnt_s[b] - v33_shr_trunc(cnt_s[b], 6) + sgn;
            }
        }
    }
    out_ns[0] = t_score;
    out_ns[1] = t_greedy;
    out_ns[2] = sum_steps;
}
