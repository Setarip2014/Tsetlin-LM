/*
 * tsetlin_v33_1_stacked_kernel.c
 *
 * Pure-Integer, Zero-Float, Zero-Backprop, Zero-Hash Stacked Bit-Sliced Tsetlin LM (`v33.1`).
 *
 * Extends `v33` BS-CTM with three orthogonal pure-bitwise mechanisms:
 *   1. Partitioned Context Clause Pools: each L1 clause `c` is restricted to `[w_lo[c], w_hi[c])`
 *      so slow-state (`w12..w18`, symmetric pos+neg) and POPCNT-memory (`w19..w22`, symmetric)
 *      never dilute local `t-1..t-4` (`w0..w11`) clauses.
 *   2. Depth-Banded Tree Readout & Credit Routing (`Band 0` for coarse `d < split_d`, e.g. `d0-7`,
 *      `Band 1` for fine `d >= split_d`, e.g. `d8+`). Since `d0-7` holds <=255 nodes (vs ~7,936
 *      for `d8+`), Band 0 can hold 4,096-8,192 clauses for only 1-2 MB while Band 1 uses 512-640
 *      clauses, keeping total footprint <= 6.88 MB (matching `v30-2L-Joint`).
 *   3. 2-Layer Stacked Bitwise TM (`L1 -> L2`): L1 firing decisions pack directly into `h1[C1/64]`
 *      `uint64_t` bitmasks feeding L2 `L <= 2` clauses — effective 4-literal `(A & B) & (C & D)`
 *      compositional logic without flat `L = 5` firing starvation. Supports sequential (freeze L1,
 *      train L2), simultaneous joint, optional residual `W1` skip, and optional discrete top-down
 *      Tsetlin credit routing from L2 into its firing included L1 literals (0 FP, 0 backprop).
 *
 * Also adds fast 2-word (`first_w`, `last_w`) clause early-exit, per-clause literal budget
 * `l_max_c[c]` (for mixed multi-scale `L = 1, 2, 3`), unbiased stochastic rounding on weight
 * updates, and per-epoch L1 shrinkage.
 *
 * Compile:
 *   gcc -O3 -march=native -Wall -Wextra -Werror -shared -fPIC \
 *       -o /tmp/libtsetlin_v33_1.so tsetlin_v33_1_stacked_kernel.c
 */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define V331_NW_MAX      24     /* w0..w11 local, w12..w18 state(sym), w19..w22 mem(sym), w23 pad */
#define V331_NW2_MAX     128    /* up to C1 = 8,192 L1 clauses -> 128 uint64_t words */
#define V331_ATTN_WIN    256
#define V331_MAX_DEPTH   24
#define V331_W_CAP_Q6    8128   /* 127 * 64 */
#define V331_B_CAP_Q6    32768  /* 512 * 64 */
#define V331_SIG_HALF    512

/* -------------------------------------------------------------------------
 * 1. Exact Pure-Integer Primitives
 * ------------------------------------------------------------------------- */

static inline uint64_t v331_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t v331_xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static inline uint64_t v331_prob_mask(uint64_t *rng, int k) {
    if (k <= 0) return ~0ULL;
    if (k >= 64) return 0ULL;
    uint64_t m = v331_xorshift64(rng);
    for (int i = 1; i < k; i++) m &= v331_xorshift64(rng);
    return m;
}

static inline int32_t v331_clamp_i32(int32_t x, int32_t lo, int32_t hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline int16_t v331_clamp_i16(int32_t x, int32_t lo, int32_t hi) {
    if (x < lo) return (int16_t)lo;
    if (x > hi) return (int16_t)hi;
    return (int16_t)x;
}

static inline int32_t v331_q6_to_i8(int16_t w) {
    int32_t x = (int32_t)w;
    int32_t v = (x + 32 + (x >> 31)) >> 6;
    if (v < -127) return -127;
    if (v > 127) return 127;
    return v;
}

static inline int32_t v331_shr_trunc(int32_t x, int sh) {
    if (sh <= 0) return x;
    int32_t mask = (1 << sh) - 1;
    return (x + ((x >> 31) & mask)) >> sh;
}

static inline int32_t v331_shr8_stoch(int32_t prod, uint32_t r8) {
    if (prod >= 0) return (prod + (int32_t)r8) >> 8;
    return -((-prod + (int32_t)r8) >> 8);
}

static inline int32_t v331_sig_err_q8(int bit, int32_t v, const uint16_t *sig_lut) {
    int32_t idx = v331_clamp_i32(v, -V331_SIG_HALF, V331_SIG_HALF) + V331_SIG_HALF;
    int32_t p = (int32_t)sig_lut[idx];
    int32_t eq16 = bit ? (65536 - p) : -p;
    return v331_shr_trunc(eq16, 8);
}

/* -------------------------------------------------------------------------
 * 2. Bit-Sliced 6-bit Tsetlin Automata (SWAR) with Per-Clause [w_lo, w_hi)
 * ------------------------------------------------------------------------- */

static inline void v331_ta6_inc_word(uint64_t *bp_c, uint64_t *inc_c, int NW, int w, uint64_t m) {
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

static inline void v331_ta6_dec_word(uint64_t *bp_c, uint64_t *inc_c, int NW, int w, uint64_t m) {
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

static inline void v331_ta6_set(uint64_t *bp_c, uint64_t *inc_c, int NW, int w, int bit_pos, int st) {
    uint64_t bit = 1ULL << bit_pos;
    uint64_t nbit = ~bit;
    for (int p = 0; p < 5; p++) {
        if ((st >> p) & 1) bp_c[p * NW + w] |= bit;
        else               bp_c[p * NW + w] &= nbit;
    }
    if ((st >> 5) & 1) inc_c[w] |= bit;
    else               inc_c[w] &= nbit;
}

static inline void v331_recount_clause(
    const uint64_t *inc_c, int w_lo, int w_hi,
    uint8_t *n_inc_c, uint8_t *first_w_c, uint8_t *last_w_c
) {
    int cnt = 0, fw = w_lo, lw = w_lo, seen = 0;
    for (int w = w_lo; w < w_hi; w++) {
        uint64_t v = inc_c[w];
        if (v) {
            if (!seen) { fw = w; seen = 1; }
            lw = w;
            cnt += __builtin_popcountll(v);
        }
    }
    if (cnt > 255) cnt = 255;
    *n_inc_c = (uint8_t)cnt;
    *first_w_c = (uint8_t)fw;
    *last_w_c = (uint8_t)lw;
}

/* Pick a random active 1-bit in `x[w_lo..w_hi-1]` not already in `inc_c`. Returns 1 if added. */
static inline int v331_pick_active_bit(
    const uint64_t *x, const uint64_t *inc_c, int w_lo, int w_hi,
    int *out_w, int *out_b, uint64_t *rng
) {
    int span = w_hi - w_lo;
    if (span <= 0) return 0;
    for (int tries = 0; tries < 16; tries++) {
        uint64_t r = v331_xorshift64(rng);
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

static inline void v331_clause_type_ia(
    uint64_t *bp_c, uint64_t *inc_c, uint8_t *n_inc_c, uint8_t *first_w_c, uint8_t *last_w_c,
    int NW, int w_lo, int w_hi, const uint64_t *x, const uint64_t *nx,
    int l_max, int k_mem, int k_fgt, int k_reinf_drop, int boot_k, uint64_t *rng
) {
    int ni = (int)(*n_inc_c);
    if (ni == 0) {
        int tgt = (boot_k < l_max) ? boot_k : l_max;
        if (tgt < 1) tgt = 1;
        for (int a = 0; a < tgt; a++) {
            int bw = 0, bb = 0;
            if (v331_pick_active_bit(x, inc_c, w_lo, w_hi, &bw, &bb, rng)) {
                v331_ta6_set(bp_c, inc_c, NW, bw, bb, 32);
            }
        }
        v331_recount_clause(inc_c, w_lo, w_hi, n_inc_c, first_w_c, last_w_c);
        return;
    }

    int can_add = (ni < l_max);
    for (int w = w_lo; w < w_hi; w++) {
        uint64_t iw = inc_c[w];
        uint64_t m_reinf = iw & ~v331_prob_mask(rng, k_reinf_drop);
        uint64_t m_mem = 0ULL;
        if (can_add) {
            m_mem = (~iw) & x[w] & v331_prob_mask(rng, k_mem);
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
        v331_ta6_inc_word(bp_c, inc_c, NW, w, m_reinf | m_mem);
        uint64_t m_fgt = (~iw) & nx[w] & v331_prob_mask(rng, k_fgt);
        v331_ta6_dec_word(bp_c, inc_c, NW, w, m_fgt);
    }
    v331_recount_clause(inc_c, w_lo, w_hi, n_inc_c, first_w_c, last_w_c);
}

static inline void v331_clause_type_ib(
    uint64_t *bp_c, uint64_t *inc_c, uint8_t *n_inc_c, uint8_t *first_w_c, uint8_t *last_w_c,
    int NW, int w_lo, int w_hi, int k_ib, uint64_t *rng
) {
    if (*n_inc_c == 0) return;
    for (int w = w_lo; w < w_hi; w++) {
        uint64_t m = v331_prob_mask(rng, k_ib);
        v331_ta6_dec_word(bp_c, inc_c, NW, w, m);
    }
    v331_recount_clause(inc_c, w_lo, w_hi, n_inc_c, first_w_c, last_w_c);
}

static inline void v331_clause_type_ii(
    uint64_t *bp_c, uint64_t *inc_c, uint8_t *n_inc_c, uint8_t *first_w_c, uint8_t *last_w_c,
    int NW, int w_lo, int w_hi, const uint64_t *nx, int l_max, int k_t2, uint64_t *rng
) {
    int ni = (int)(*n_inc_c);
    if (ni == 0 || ni >= l_max) return;
    for (int w = w_lo; w < w_hi && ni < l_max; w++) {
        uint64_t iw = inc_c[w];
        uint64_t m = (~iw) & nx[w] & v331_prob_mask(rng, k_t2);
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
        v331_ta6_inc_word(bp_c, inc_c, NW, w, m);
    }
    v331_recount_clause(inc_c, w_lo, w_hi, n_inc_c, first_w_c, last_w_c);
}

void v331_init_ta6_c(
    int32_t C, int32_t NW, int32_t init_state, int32_t jitter, uint64_t seed,
    const uint8_t *w_lo, const uint8_t *w_hi,
    uint64_t *bp, uint64_t *inc, uint8_t *n_inc, uint8_t *first_w, uint8_t *last_w
) {
    memset(bp, 0, (size_t)C * 5 * NW * sizeof(uint64_t));
    memset(inc, 0, (size_t)C * NW * sizeof(uint64_t));
    memset(n_inc, 0, (size_t)C);
    memset(first_w, 0, (size_t)C);
    memset(last_w, 0, (size_t)C);
    uint64_t rng = seed ? seed : 0x123456789ABCDEF0ULL;
    for (int c = 0; c < C; c++) {
        uint64_t *bp_c = bp + (size_t)c * 5 * NW;
        uint64_t *inc_c = inc + (size_t)c * NW;
        int wl = (int)w_lo[c], wh = (int)w_hi[c];
        for (int w = wl; w < wh; w++) {
            for (int b = 0; b < 64; b++) {
                int st = init_state;
                if (jitter > 0) st -= (int)(v331_xorshift64(&rng) % (uint64_t)(jitter + 1));
                if (st < 0) st = 0;
                if (st > 63) st = 63;
                v331_ta6_set(bp_c, inc_c, NW, w, b, st);
            }
        }
        v331_recount_clause(inc_c, wl, wh, &n_inc[c], &first_w[c], &last_w[c]);
    }
}

/* -------------------------------------------------------------------------
 * 3. Streaming Binary Context (NW=23: w0..11 local, w12..18 sym state, w19..22 sym mem)
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t cnt_f[64];
    int32_t cnt_m[64];
    int32_t cnt_s[64];
    uint8_t bloom_age[48];
    uint8_t parity_bits;
    uint32_t dist_nl;
    uint32_t dist_doc;
    uint16_t ring_tok[V331_ATTN_WIN];
    uint64_t ring_c64[V331_ATTN_WIN];
    int32_t  ring_len;
    int32_t  ring_pos;
} V331CtxState;

static inline void v331_ctx_reset(V331CtxState *st) { memset(st, 0, sizeof(*st)); }

static inline uint64_t v331_pack_sign64(const int32_t *cnt) {
    uint64_t out = 0ULL;
    for (int b = 0; b < 64; b++) if (cnt[b] > 0) out |= (1ULL << b);
    return out;
}

static inline void v331_ctx_push(
    V331CtxState *st, uint16_t tok, uint64_t c64,
    const uint16_t *tok_bloom, uint8_t is_content,
    const uint16_t *parity_toks, uint16_t nl_id, int need_state
) {
    st->ring_tok[st->ring_pos] = tok;
    st->ring_c64[st->ring_pos] = c64;
    st->ring_pos = (st->ring_pos + 1) & (V331_ATTN_WIN - 1);
    if (st->ring_len < V331_ATTN_WIN) st->ring_len++;
    st->dist_doc++;
    if (tok == nl_id) { st->dist_nl = 0; st->parity_bits ^= 0x08; }
    else st->dist_nl++;
    for (int p = 0; p < 3; p++) {
        if (tok == parity_toks[p]) st->parity_bits ^= (uint8_t)(1u << p);
    }
    if (!need_state) return;
    for (int b = 0; b < 64; b++) {
        int32_t sgn = ((c64 >> b) & 1ULL) ? 16 : -16;
        int32_t cf = st->cnt_f[b];
        st->cnt_f[b] = cf - v331_shr_trunc(cf, 3) + sgn;
        int32_t cm = st->cnt_m[b];
        st->cnt_m[b] = cm - v331_shr_trunc(cm, 5) + sgn;
        if (is_content) {
            int32_t cs = st->cnt_s[b];
            st->cnt_s[b] = cs - v331_shr_trunc(cs, 7) + sgn;
        }
    }
    for (int b = 0; b < 48; b++) if (st->bloom_age[b] > 0) st->bloom_age[b]--;
    if (is_content) {
        for (int k = 0; k < 2; k++) {
            st->bloom_age[tok_bloom[(size_t)tok * 4 + k] % 48] = 16;
        }
    }
}

static inline void v331_ctx_extract(
    const V331CtxState *st, int need_state, int need_mem,
    const uint16_t *tok_bloom, const uint8_t *tok_tier,
    uint64_t *x, uint64_t *nx, int NW,
    int32_t *out_ex_tok, int32_t *out_ex_big, int32_t *out_fz_tok
) {
    for (int w = 0; w < NW; w++) x[w] = 0ULL;
    *out_ex_tok = -1; *out_ex_big = 0; *out_fz_tok = -1;
    if (st->ring_len <= 0) {
        for (int w = 0; w < NW; w++) nx[w] = ~0ULL;
        return;
    }
    int len = st->ring_len, rp = st->ring_pos;
    int i1 = (rp - 1) & (V331_ATTN_WIN - 1);
    uint16_t t1 = st->ring_tok[i1];
    uint64_t c1 = st->ring_c64[i1];
    x[0] = c1;
    x[1] = ~c1;
    const uint16_t *bl1 = tok_bloom + (size_t)t1 * 4;
    for (int k = 0; k < 4; k++) x[2 + (bl1[k] >> 6)] |= (1ULL << (bl1[k] & 63));

    uint16_t t2 = 0;
    uint64_t c2 = 0ULL;
    if (len >= 2) {
        int i2 = (rp - 2) & (V331_ATTN_WIN - 1);
        t2 = st->ring_tok[i2];
        c2 = st->ring_c64[i2];
        x[4] = c2;
        x[5] = ~c2;
        const uint16_t *bl2 = tok_bloom + (size_t)t2 * 4;
        for (int k = 0; k < 4; k++) x[6 + (bl2[k] >> 6)] |= (1ULL << (bl2[k] & 63));
    }
    if (len >= 3) {
        uint64_t c3 = st->ring_c64[(rp - 3) & (V331_ATTN_WIN - 1)];
        x[8] = c3; x[9] = ~c3;
    }
    if (len >= 4) {
        uint64_t c4 = st->ring_c64[(rp - 4) & (V331_ATTN_WIN - 1)];
        x[10] = c4; x[11] = ~c4;
    }

    if (need_state && NW >= 19) {
        uint64_t sf = v331_pack_sign64(st->cnt_f);
        uint64_t sm = v331_pack_sign64(st->cnt_m);
        uint64_t ss = v331_pack_sign64(st->cnt_s);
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
    }

    if (need_mem && len >= 3) {
        int best_ex_p = -1, best_ex_big = 0, best_fz_p = -1, best_fz_d = 999;
        int max_off = len - 2;
        for (int off = 1; off <= max_off; off++) {
            int p = (rp - 1 - off) & (V331_ATTN_WIN - 1);
            int pn = (p + 1) & (V331_ATTN_WIN - 1);
            if (st->ring_tok[p] == t1) {
                int is_big = (st->ring_tok[(p - 1) & (V331_ATTN_WIN - 1)] == t2) ? 1 : 0;
                if (best_ex_p < 0 || (is_big && !best_ex_big)) {
                    best_ex_p = pn;
                    best_ex_big = is_big;
                }
            } else {
                int d = __builtin_popcountll(st->ring_c64[p] ^ c1);
                if (d < 20) {
                    d += (__builtin_popcountll(st->ring_c64[(p - 1) & (V331_ATTN_WIN - 1)] ^ c2) >> 1);
                    if (d < best_fz_d) { best_fz_d = d; best_fz_p = pn; }
                }
            }
        }
        if (best_ex_p >= 0) {
            *out_ex_tok = (int32_t)st->ring_tok[best_ex_p];
            *out_ex_big = best_ex_big;
            if (NW >= 21) { x[19] = st->ring_c64[best_ex_p]; x[20] = ~st->ring_c64[best_ex_p]; }
        }
        if (best_fz_p >= 0) {
            *out_fz_tok = (int32_t)st->ring_tok[best_fz_p];
            if (NW >= 23) { x[21] = st->ring_c64[best_fz_p]; x[22] = ~st->ring_c64[best_fz_p]; }
        }
    }
    for (int w = 0; w < NW; w++) nx[w] = ~x[w];
}

/* Fast 2-word (first_w, last_w) clause evaluation + optional bitmask pack into `h_out` */
static inline int v331_eval_layer(
    int C, int NW, const uint64_t *inc, const uint8_t *n_inc,
    const uint8_t *first_w, const uint8_t *last_w,
    const uint64_t *nx, uint16_t *fire, uint16_t *empty, int *out_ne,
    uint64_t *h_out, uint64_t *nh_out
) {
    int nwh = (C + 63) >> 6;
    if (h_out) {
        for (int w = 0; w < nwh; w++) h_out[w] = 0ULL;
    }
    int nf = 0, ne = 0;
    for (int c = 0; c < C; c++) {
        if (n_inc[c] == 0) {
            if (empty) empty[ne++] = (uint16_t)c;
            continue;
        }
        const uint64_t *mc = inc + (size_t)c * NW;
        int fw = (int)first_w[c];
        int lw = (int)last_w[c];
        if ((mc[fw] & nx[fw]) | (mc[lw] & nx[lw])) continue;
        int ok = 1;
        for (int w = fw + 1; w < lw; w++) {
            if (mc[w] & nx[w]) { ok = 0; break; }
        }
        if (ok) {
            fire[nf++] = (uint16_t)c;
            if (h_out) h_out[c >> 6] |= (1ULL << (c & 63));
        }
    }
    if (nh_out && h_out) {
        for (int w = 0; w < nwh; w++) nh_out[w] = ~h_out[w];
    }
    if (out_ne) *out_ne = ne;
    return nf;
}

static inline int32_t v331_node_copy_sgn(
    int32_t cand_tok, int d, int32_t node, int MD,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits
) {
    if (cand_tok < 0 || d >= (int)path_len[cand_tok]) return 0;
    if (path_nodes[(size_t)cand_tok * MD + d] != node) return 0;
    return path_bits[(size_t)cand_tok * MD + d] ? 1 : -1;
}

/* -------------------------------------------------------------------------
 * 4. Band Descriptor (ctypes-compatible POD struct for Band 0 and Band 1)
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t n_nodes;
    int32_t C1;
    int32_t NW1;
    int32_t C2;
    int32_t NW2;
    int32_t use_w1;
    int32_t train_w1;
    int32_t train_w2;
    int32_t w_rsh1;
    int32_t w_rsh2;
    int32_t step_w1;
    int32_t step_w2;
    int32_t step_b;
    int32_t adapt_step;
    int32_t freeze_ta1;
    int32_t freeze_ta2;
    int32_t boot_only_ta1;
    int32_t boot_only_ta2;
    int32_t ta_skip;
    int32_t k_mem1, k_fgt1, k_ib1, k_t2_1, k_reinf1, boot_k1, k_ib_cl1;
    int32_t k_mem2, k_fgt2, k_ib2, k_t2_2, k_reinf2, boot_k2, k_ib_cl2;
    int32_t td_mode;     /* 0=off, 1=route firing L2 credit into included L1 literals */
    int32_t td_rsh;
    int32_t stoch_round; /* 1=unbiased stochastic rounding on weight updates */
    int32_t l1_shr1;     /* per-epoch L1 shrink on W1_q6 */
    int32_t l1_shr2;     /* per-epoch L1 shrink on W2_q6 */
    int32_t c1_loc_end;  /* diagnostic split: [0, c1_loc_end) = loc */
    int32_t c1_st_end;   /* [c1_loc_end, c1_st_end) = state, [c1_st_end, C1) = mem */
    int32_t share_l1_from_b0; /* for Band 1: if 1, reuse Band 0's h1/fire1/nh1! */

    /* L1 arrays */
    uint8_t  *w_lo1;
    uint8_t  *w_hi1;
    uint8_t  *l_max1;
    uint64_t *bp1;
    uint64_t *inc1;
    uint8_t  *n_inc1;
    uint8_t  *first_w1;
    uint8_t  *last_w1;
    /* L2 arrays (may be NULL if C2 == 0) */
    uint8_t  *w_lo2;
    uint8_t  *w_hi2;
    uint8_t  *l_max2;
    uint64_t *bp2;
    uint64_t *inc2;
    uint8_t  *n_inc2;
    uint8_t  *first_w2;
    uint8_t  *last_w2;
    /* Train weights */
    int16_t  *W1_q6;     /* [n_nodes, C1] (NULL if !use_w1) */
    int16_t  *W2_q6;     /* [n_nodes, C2] (NULL if C2 == 0) */
    int32_t  *b_q6;      /* [n_nodes] */
    uint32_t *node_hits; /* [n_nodes] */
    /* Eval quantized weights */
    int8_t   *W1_8;
    int8_t   *W2_8;
    int32_t  *b8;
    /* Stats output (16 uint64_t) */
    uint64_t *stats;
} V331Band;

typedef struct {
    uint16_t *fire1;
    uint16_t *empty1;
    uint16_t *fire2;
    uint16_t *empty2;
    int32_t  *cred1;     /* [C1] indexed by clause id for easy L2->L1 credit */
    int32_t  *cred2;     /* [C2] indexed by fi2 */
    uint64_t h1[V331_NW2_MAX];
    uint64_t nh1[V331_NW2_MAX];
    uint64_t sum_f1, sum_f2, sum_floc, sum_fst, sum_fmem;
    uint64_t sum_t1a1, sum_t1b1, sum_t2_1, sum_t1a2, sum_t1b2, sum_t2_2;
    int nf1, ne1, nf2, ne2;
    int best_u;
    int32_t best_err, best_abs;
    int visited;
} V331BandBuf;

static void v331_buf_alloc(V331BandBuf *bb, const V331Band *b) {
    memset(bb, 0, sizeof(*bb));
    if (b->C1 > 0) {
        bb->fire1 = (uint16_t *)malloc((size_t)b->C1 * sizeof(uint16_t));
        bb->empty1 = (uint16_t *)malloc((size_t)b->C1 * sizeof(uint16_t));
        bb->cred1 = (int32_t *)calloc((size_t)b->C1, sizeof(int32_t));
    }
    if (b->C2 > 0) {
        bb->fire2 = (uint16_t *)malloc((size_t)b->C2 * sizeof(uint16_t));
        bb->empty2 = (uint16_t *)malloc((size_t)b->C2 * sizeof(uint16_t));
        bb->cred2 = (int32_t *)calloc((size_t)b->C2, sizeof(int32_t));
    }
}

static void v331_buf_free(V331BandBuf *bb) {
    free(bb->fire1); free(bb->empty1); free(bb->fire2); free(bb->empty2);
    free(bb->cred1); free(bb->cred2);
}

static inline void v331_eval_band_clauses(
    const V331Band *b, V331BandBuf *bb, const V331Band *b0, const V331BandBuf *bb0,
    const uint64_t *nx, int need_empty
) {
    if (b->share_l1_from_b0 && b0 && bb0) {
        bb->nf1 = bb0->nf1;
        bb->ne1 = 0;
        memcpy(bb->fire1, bb0->fire1, (size_t)bb0->nf1 * sizeof(uint16_t));
        if (b->C2 > 0) {
            int nwh = (b->C1 + 63) >> 6;
            memcpy(bb->h1, bb0->h1, (size_t)nwh * sizeof(uint64_t));
            memcpy(bb->nh1, bb0->nh1, (size_t)nwh * sizeof(uint64_t));
        }
    } else {
        bb->nf1 = v331_eval_layer(
            b->C1, b->NW1, b->inc1, b->n_inc1, b->first_w1, b->last_w1, nx,
            bb->fire1, need_empty ? bb->empty1 : NULL, &bb->ne1,
            (b->C2 > 0) ? bb->h1 : NULL, (b->C2 > 0) ? bb->nh1 : NULL
        );
    }
    bb->sum_f1 += (uint64_t)bb->nf1;
    for (int i = 0; i < bb->nf1; i++) {
        int c = (int)bb->fire1[i];
        if (c < b->c1_loc_end) bb->sum_floc++;
        else if (c < b->c1_st_end) bb->sum_fst++;
        else bb->sum_fmem++;
    }
    if (b->C2 > 0) {
        bb->nf2 = v331_eval_layer(
            b->C2, b->NW2, b->inc2, b->n_inc2, b->first_w2, b->last_w2, bb->nh1,
            bb->fire2, need_empty ? bb->empty2 : NULL, &bb->ne2, NULL, NULL
        );
        bb->sum_f2 += (uint64_t)bb->nf2;
    } else {
        bb->nf2 = 0;
        bb->ne2 = 0;
    }
}

static inline void v331_update_band_ta(
    V331Band *b, V331BandBuf *bb, const uint64_t *x, const uint64_t *nx, uint64_t *rng
) {
    /* Optional top-down discrete credit from firing L2 clauses into their included L1 literals */
    if (!b->freeze_ta1 && !b->boot_only_ta1 && !b->share_l1_from_b0 && b->C2 > 0 && b->td_mode == 1) {
        int nwh = b->NW2;
        for (int fi = 0; fi < bb->nf2; fi++) {
            int32_t g2 = v331_shr_trunc(bb->cred2[fi], b->td_rsh);
            if (g2 == 0) continue;
            int c2 = (int)bb->fire2[fi];
            const uint64_t *mc = b->inc2 + (size_t)c2 * nwh;
            int fw = (int)b->first_w2[c2], lw = (int)b->last_w2[c2];
            for (int w = fw; w <= lw; w++) {
                uint64_t m = mc[w];
                while (m) {
                    int bit = __builtin_ctzll(m);
                    int c1 = (w << 6) + bit;
                    if (c1 < b->C1) bb->cred1[c1] += g2;
                    m &= (m - 1);
                }
            }
        }
    }

    /* Update L1 TA */
    if (!b->freeze_ta1 && !b->share_l1_from_b0) {
        if (!b->boot_only_ta1) {
            for (int fi = 0; fi < bb->nf1; fi++) {
                if ((v331_xorshift64(rng) & 3ULL) != 0ULL) continue;
                int c = (int)bb->fire1[fi];
                int32_t cr = bb->cred1[c];
                if (cr > 0) {
                    v331_clause_type_ia(
                        b->bp1 + (size_t)c * 5 * b->NW1, b->inc1 + (size_t)c * b->NW1,
                        &b->n_inc1[c], &b->first_w1[c], &b->last_w1[c],
                        b->NW1, b->w_lo1[c], b->w_hi1[c], x, nx,
                        b->l_max1[c], b->k_mem1, b->k_fgt1, b->k_reinf1, b->boot_k1, rng
                    );
                    bb->sum_t1a1++;
                } else if (cr < 0) {
                    v331_clause_type_ii(
                        b->bp1 + (size_t)c * 5 * b->NW1, b->inc1 + (size_t)c * b->NW1,
                        &b->n_inc1[c], &b->first_w1[c], &b->last_w1[c],
                        b->NW1, b->w_lo1[c], b->w_hi1[c], nx,
                        b->l_max1[c], b->k_t2_1, rng
                    );
                    bb->sum_t2_1++;
                }
            }
        }
        if (bb->ne1 > 0) {
            int nb = b->boot_only_ta1 ? ((bb->ne1 < 32) ? bb->ne1 : 32) : ((bb->ne1 < 16) ? bb->ne1 : 16);
            for (int bi = 0; bi < nb; bi++) {
                int c = (int)bb->empty1[v331_xorshift64(rng) % (uint64_t)bb->ne1];
                if (b->n_inc1[c] == 0) {
                    v331_clause_type_ia(
                        b->bp1 + (size_t)c * 5 * b->NW1, b->inc1 + (size_t)c * b->NW1,
                        &b->n_inc1[c], &b->first_w1[c], &b->last_w1[c],
                        b->NW1, b->w_lo1[c], b->w_hi1[c], x, nx,
                        b->l_max1[c], b->k_mem1, b->k_fgt1, b->k_reinf1, b->boot_k1, rng
                    );
                    bb->sum_t1a1++;
                }
            }
        }
        if (!b->boot_only_ta1 && b->k_ib_cl1 > 0 && bb->best_u >= 0 && bb->best_err != 0 && b->use_w1) {
            const int16_t *wn = b->W1_q6 + (size_t)bb->best_u * b->C1;
            int want_pos = (bb->best_err > 0);
            for (int s = 0; s < b->k_ib_cl1; s++) {
                int c = (int)(v331_xorshift64(rng) % (uint64_t)b->C1);
                if (b->n_inc1[c] == 0) continue;
                int16_t wc = wn[c];
                if ((want_pos && wc >= 0) || (!want_pos && wc <= 0)) {
                    v331_clause_type_ib(
                        b->bp1 + (size_t)c * 5 * b->NW1, b->inc1 + (size_t)c * b->NW1,
                        &b->n_inc1[c], &b->first_w1[c], &b->last_w1[c],
                        b->NW1, b->w_lo1[c], b->w_hi1[c], b->k_ib1, rng
                    );
                    bb->sum_t1b1++;
                }
            }
        }
    }

    /* Update L2 TA */
    if (b->C2 > 0 && !b->freeze_ta2) {
        if (!b->boot_only_ta2) {
            for (int fi = 0; fi < bb->nf2; fi++) {
                if ((v331_xorshift64(rng) & 3ULL) != 0ULL) continue;
                int c = (int)bb->fire2[fi];
                int32_t cr = bb->cred2[fi];
                if (cr > 0) {
                    v331_clause_type_ia(
                        b->bp2 + (size_t)c * 5 * b->NW2, b->inc2 + (size_t)c * b->NW2,
                        &b->n_inc2[c], &b->first_w2[c], &b->last_w2[c],
                        b->NW2, b->w_lo2[c], b->w_hi2[c], bb->h1, bb->nh1,
                        b->l_max2[c], b->k_mem2, b->k_fgt2, b->k_reinf2, b->boot_k2, rng
                    );
                    bb->sum_t1a2++;
                } else if (cr < 0) {
                    v331_clause_type_ii(
                        b->bp2 + (size_t)c * 5 * b->NW2, b->inc2 + (size_t)c * b->NW2,
                        &b->n_inc2[c], &b->first_w2[c], &b->last_w2[c],
                        b->NW2, b->w_lo2[c], b->w_hi2[c], bb->nh1,
                        b->l_max2[c], b->k_t2_2, rng
                    );
                    bb->sum_t2_2++;
                }
            }
        }
        if (bb->ne2 > 0 && bb->nf1 >= 2) {
            int nb = b->boot_only_ta2 ? ((bb->ne2 < 64) ? bb->ne2 : 64) : ((bb->ne2 < 32) ? bb->ne2 : 32);
            for (int bi = 0; bi < nb; bi++) {
                int c = (int)bb->empty2[v331_xorshift64(rng) % (uint64_t)bb->ne2];
                if (b->n_inc2[c] == 0) {
                    v331_clause_type_ia(
                        b->bp2 + (size_t)c * 5 * b->NW2, b->inc2 + (size_t)c * b->NW2,
                        &b->n_inc2[c], &b->first_w2[c], &b->last_w2[c],
                        b->NW2, b->w_lo2[c], b->w_hi2[c], bb->h1, bb->nh1,
                        b->l_max2[c], b->k_mem2, b->k_fgt2, b->k_reinf2, b->boot_k2, rng
                    );
                    bb->sum_t1a2++;
                }
            }
        }
        if (!b->boot_only_ta2 && b->k_ib_cl2 > 0 && bb->best_u >= 0 && bb->best_err != 0) {
            const int16_t *wn = b->W2_q6 + (size_t)bb->best_u * b->C2;
            int want_pos = (bb->best_err > 0);
            for (int s = 0; s < b->k_ib_cl2; s++) {
                int c = (int)(v331_xorshift64(rng) % (uint64_t)b->C2);
                if (b->n_inc2[c] == 0) continue;
                int16_t wc = wn[c];
                if ((want_pos && wc >= 0) || (!want_pos && wc <= 0)) {
                    v331_clause_type_ib(
                        b->bp2 + (size_t)c * 5 * b->NW2, b->inc2 + (size_t)c * b->NW2,
                        &b->n_inc2[c], &b->first_w2[c], &b->last_w2[c],
                        b->NW2, b->w_lo2[c], b->w_hi2[c], b->k_ib2, rng
                    );
                    bb->sum_t1b2++;
                }
            }
        }
    }
}

static void v331_fill_band_stats(const V331Band *b, const V331BandBuf *bb, uint64_t n_tok) {
    if (!b->stats) return;
    uint64_t sl1 = 0, d1 = 0, sl2 = 0, d2 = 0;
    for (int c = 0; c < b->C1; c++) { sl1 += b->n_inc1[c]; if (b->n_inc1[c] == 0) d1++; }
    uint64_t ll = 0, ls = 0, ss = 0;
    for (int c = 0; c < b->C2; c++) {
        sl2 += b->n_inc2[c];
        if (b->n_inc2[c] == 0) { d2++; continue; }
        const uint64_t *mc = b->inc2 + (size_t)c * b->NW2;
        int n_loc = 0, n_st = 0;
        for (int w = b->first_w2[c]; w <= b->last_w2[c]; w++) {
            uint64_t m = mc[w];
            while (m) {
                int c1 = (w << 6) + __builtin_ctzll(m);
                if (c1 < b->c1_loc_end) n_loc++; else n_st++;
                m &= (m - 1);
            }
        }
        if (n_loc > 0 && n_st > 0) ls++;
        else if (n_loc > 0) ll++;
        else if (n_st > 0) ss++;
    }
    b->stats[0] = n_tok;
    b->stats[1] = bb->sum_f1;
    b->stats[2] = sl1;
    b->stats[3] = d1;
    b->stats[4] = bb->sum_f2;
    b->stats[5] = sl2;
    b->stats[6] = d2;
    b->stats[7] = bb->sum_floc;
    b->stats[8] = bb->sum_fst;
    b->stats[9] = bb->sum_fmem;
    b->stats[10] = ll;
    b->stats[11] = ls;
    b->stats[12] = ss;
    b->stats[13] = bb->sum_t1a1 + bb->sum_t1b1 + bb->sum_t2_1;
    b->stats[14] = bb->sum_t1a2 + bb->sum_t1b2 + bb->sum_t2_2;
}

/* -------------------------------------------------------------------------
 * 5. Depth-Banded Stacked Binary-Tree Train & Eval
 * ------------------------------------------------------------------------- */

void v331_train_epoch_c(
    int32_t N, const uint16_t *ids, const uint8_t *reset,
    int32_t NW_ctx, int32_t need_state, int32_t need_mem, int32_t MD,
    int32_t use_copy, int32_t step_copy, int32_t max_train_depth,
    int32_t n_bands, V331Band *bands,
    const uint8_t *node_band, const int32_t *node_bidx,
    const uint64_t *tok_c64, const uint16_t *tok_bloom, const uint8_t *is_content,
    const uint8_t *tok_tier, const uint16_t *parity_toks, uint16_t nl_id,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits,
    const uint16_t *sig_lut, int32_t *w_copy_q6, uint64_t seed
) {
    V331CtxState st;
    v331_ctx_reset(&st);
    uint64_t rng = seed ? seed : 0xDEADBEEF13579BDFULL;
    V331BandBuf bufs[2];
    for (int bi = 0; bi < n_bands; bi++) v331_buf_alloc(&bufs[bi], &bands[bi]);

    uint64_t x[V331_NW_MAX], nx[V331_NW_MAX];
    uint64_t n_tok = 0;

    for (int32_t t = 0; t < N; t++) {
        if (reset[t]) v331_ctx_reset(&st);
        uint16_t y = ids[t];
        if (st.ring_len > 0) {
            int32_t ex_tok = -1, ex_big = 0, fz_tok = -1;
            v331_ctx_extract(&st, need_state, need_mem, tok_bloom, tok_tier,
                             x, nx, NW_ctx, &ex_tok, &ex_big, &fz_tok);
            n_tok++;

            int do_ta_b[2] = {0, 0};
            for (int bi = 0; bi < n_bands; bi++) {
                V331Band *b = &bands[bi];
                V331BandBuf *bb = &bufs[bi];
                int tsk = b->ta_skip;
                int dt = (tsk > 0 && (t % tsk) == 0 && (!b->freeze_ta1 || !b->freeze_ta2));
                do_ta_b[bi] = dt;
                /* Skip Band 1 evaluation when training only coarse Band 0 (d0..split_d-1) */
                if (bi == 1 && max_train_depth > 0 && max_train_depth <= 8) {
                    bb->nf1 = bb->nf2 = bb->ne1 = bb->ne2 = 0;
                    bb->visited = 0;
                    continue;
                }
                v331_eval_band_clauses(b, bb, (bi == 1) ? &bands[0] : NULL, (bi == 1) ? &bufs[0] : NULL, nx, dt);
                bb->best_u = -1; bb->best_err = 0; bb->best_abs = -1; bb->visited = 0;
                if (dt) {
                    for (int i = 0; i < bb->nf1; i++) bb->cred1[bb->fire1[i]] = 0;
                    for (int i = 0; i < bb->nf2; i++) bb->cred2[i] = 0;
                }
            }

            int plen = (int)path_len[y];
            if (max_train_depth > 0 && plen > max_train_depth) plen = max_train_depth;
            const int32_t *pn = path_nodes + (size_t)y * MD;
            const uint8_t *pb = path_bits + (size_t)y * MD;

            for (int d = 0; d < plen; d++) {
                int32_t node = pn[d];
                int bi = (int)node_band[node];
                if (bi >= n_bands) continue;
                int32_t u = node_bidx[node];
                V331Band *b = &bands[bi];
                V331BandBuf *bb = &bufs[bi];
                bb->visited = 1;

                if (b->boot_only_ta1 && b->boot_only_ta2) continue;

                int32_t acc1 = 0, acc2 = 0;
                if (b->use_w1 && b->W1_q6) {
                    const int16_t *w1 = b->W1_q6 + (size_t)u * b->C1;
                    for (int i = 0; i < bb->nf1; i++) acc1 += v331_q6_to_i8(w1[bb->fire1[i]]);
                }
                if (b->C2 > 0 && b->W2_q6) {
                    const int16_t *w2 = b->W2_q6 + (size_t)u * b->C2;
                    for (int i = 0; i < bb->nf2; i++) acc2 += v331_q6_to_i8(w2[bb->fire2[i]]);
                }
                int32_t v = (b->b_q6[u] >> 6) +
                            (b->use_w1 ? v331_shr_trunc(acc1, b->w_rsh1) : 0) +
                            ((b->C2 > 0) ? v331_shr_trunc(acc2, b->w_rsh2) : 0);

                int32_t se = 0, sf = 0;
                int ex_slot = (ex_big ? 1 : 0) * MD + d;
                int fz_slot = 2 * MD + d;
                if (use_copy) {
                    se = v331_node_copy_sgn(ex_tok, d, node, MD, path_len, path_nodes, path_bits);
                    sf = v331_node_copy_sgn(fz_tok, d, node, MD, path_len, path_nodes, path_bits);
                    if (se) v += (w_copy_q6[ex_slot] >> 6) * se;
                    if (sf) v += (w_copy_q6[fz_slot] >> 6) * sf;
                }

                int32_t eq8 = v331_sig_err_q8((int)pb[d], v, sig_lut);
                int32_t aeq = (eq8 >= 0) ? eq8 : -eq8;
                if (aeq > bb->best_abs) { bb->best_abs = aeq; bb->best_u = u; bb->best_err = eq8; }

                uint32_t nh = ++b->node_hits[u];
                int32_t sw1 = b->step_w1, sw2 = b->step_w2, sb = b->step_b;
                if (b->adapt_step) {
                    if (nh < 512) { sw1 *= 2; sw2 *= 2; }
                    else if (nh > 131072) {
                        if (sw1 > 8) sw1 >>= 2;
                        if (sw2 > 8) sw2 >>= 2;
                        if (sb > 4) sb >>= 2;
                    } else if (nh > 32768) {
                        if (sw1 > 4) sw1 >>= 1;
                        if (sw2 > 4) sw2 >>= 1;
                        if (sb > 2) sb >>= 1;
                    }
                }

                int dt = do_ta_b[bi];
                if (b->use_w1 && b->W1_q6) {
                    int16_t *w1 = b->W1_q6 + (size_t)u * b->C1;
                    if (b->train_w1 && sw1 > 0) {
                        uint32_t r8 = b->stoch_round ? (uint32_t)(v331_xorshift64(&rng) & 255ULL) : 0u;
                        int32_t dw = b->stoch_round ? v331_shr8_stoch(eq8 * sw1, r8) : v331_shr_trunc(eq8 * sw1, 8);
                        if (dw != 0) {
                            for (int i = 0; i < bb->nf1; i++) {
                                int c = (int)bb->fire1[i];
                                int32_t wo = (int32_t)w1[c];
                                if (dt && !b->freeze_ta1 && !b->boot_only_ta1) bb->cred1[c] += eq8 * v331_q6_to_i8((int16_t)wo);
                                w1[c] = v331_clamp_i16(wo + dw, -V331_W_CAP_Q6, V331_W_CAP_Q6);
                            }
                        } else if (dt && !b->freeze_ta1 && !b->boot_only_ta1) {
                            for (int i = 0; i < bb->nf1; i++) {
                                int c = (int)bb->fire1[i];
                                bb->cred1[c] += eq8 * v331_q6_to_i8(w1[c]);
                            }
                        }
                    } else if (dt && !b->freeze_ta1 && !b->boot_only_ta1) {
                        for (int i = 0; i < bb->nf1; i++) {
                            int c = (int)bb->fire1[i];
                            bb->cred1[c] += eq8 * v331_q6_to_i8(w1[c]);
                        }
                    }
                }
                if (b->C2 > 0 && b->W2_q6) {
                    int16_t *w2 = b->W2_q6 + (size_t)u * b->C2;
                    if (b->train_w2 && sw2 > 0) {
                        uint32_t r8 = b->stoch_round ? (uint32_t)(v331_xorshift64(&rng) & 255ULL) : 0u;
                        int32_t dw = b->stoch_round ? v331_shr8_stoch(eq8 * sw2, r8) : v331_shr_trunc(eq8 * sw2, 8);
                        if (dw != 0) {
                            for (int i = 0; i < bb->nf2; i++) {
                                int c = (int)bb->fire2[i];
                                int32_t wo = (int32_t)w2[c];
                                if (dt && (!b->freeze_ta2 || b->td_mode == 1)) bb->cred2[i] += eq8 * v331_q6_to_i8((int16_t)wo);
                                w2[c] = v331_clamp_i16(wo + dw, -V331_W_CAP_Q6, V331_W_CAP_Q6);
                            }
                        } else if (dt && (!b->freeze_ta2 || b->td_mode == 1)) {
                            for (int i = 0; i < bb->nf2; i++) {
                                bb->cred2[i] += eq8 * v331_q6_to_i8(w2[bb->fire2[i]]);
                            }
                        }
                    }
                }
                if (sb > 0) {
                    b->b_q6[u] = v331_clamp_i32(b->b_q6[u] + v331_shr_trunc(eq8 * sb, 8), -V331_B_CAP_Q6, V331_B_CAP_Q6);
                }
                if (use_copy && step_copy > 0) {
                    if (se) w_copy_q6[ex_slot] = v331_clamp_i32(w_copy_q6[ex_slot] + v331_shr_trunc(eq8 * se * step_copy, 8), 0, 24576);
                    if (sf) w_copy_q6[fz_slot] = v331_clamp_i32(w_copy_q6[fz_slot] + v331_shr_trunc(eq8 * sf * step_copy, 8), 0, 24576);
                }
            }

            for (int bi = 0; bi < n_bands; bi++) {
                if (do_ta_b[bi] && (bufs[bi].visited || bands[bi].boot_only_ta1 || bands[bi].boot_only_ta2)) {
                    v331_update_band_ta(&bands[bi], &bufs[bi], x, nx, &rng);
                }
            }
        }
        v331_ctx_push(&st, y, tok_c64[y], tok_bloom, is_content[y], parity_toks, nl_id, need_state);
    }

    /* Per-epoch L1 shrinkage */
    for (int bi = 0; bi < n_bands; bi++) {
        V331Band *b = &bands[bi];
        if (b->l1_shr1 > 0 && b->use_w1 && b->W1_q6 && b->train_w1) {
            size_t tot = (size_t)b->n_nodes * b->C1;
            int32_t s = b->l1_shr1;
            for (size_t i = 0; i < tot; i++) {
                int32_t w = (int32_t)b->W1_q6[i];
                if (w > s) b->W1_q6[i] = (int16_t)(w - s);
                else if (w < -s) b->W1_q6[i] = (int16_t)(w + s);
                else b->W1_q6[i] = 0;
            }
        }
        if (b->l1_shr2 > 0 && b->C2 > 0 && b->W2_q6 && b->train_w2) {
            size_t tot = (size_t)b->n_nodes * b->C2;
            int32_t s = b->l1_shr2;
            for (size_t i = 0; i < tot; i++) {
                int32_t w = (int32_t)b->W2_q6[i];
                if (w > s) b->W2_q6[i] = (int16_t)(w - s);
                else if (w < -s) b->W2_q6[i] = (int16_t)(w + s);
                else b->W2_q6[i] = 0;
            }
        }
        v331_fill_band_stats(b, &bufs[bi], n_tok);
        v331_buf_free(&bufs[bi]);
    }
}

void v331_eval_int8_c(
    int32_t N, const uint16_t *ids, const uint8_t *reset,
    int32_t NW_ctx, int32_t need_state, int32_t need_mem, int32_t MD,
    int32_t use_copy, int32_t n_bands, const V331Band *bands,
    const uint8_t *node_band, const int32_t *node_bidx,
    const uint64_t *tok_c64, const uint16_t *tok_bloom, const uint8_t *is_content,
    const uint8_t *tok_tier, const uint16_t *parity_toks, uint16_t nl_id,
    const uint8_t *path_len, const int32_t *path_nodes, const uint8_t *path_bits,
    const int32_t *child_l, const int32_t *child_r, const int32_t *w_copy8,
    int32_t *out_path_logits, uint16_t *out_pred, uint64_t *out_ns
) {
    V331CtxState st;
    v331_ctx_reset(&st);
    V331BandBuf bufs[2];
    for (int bi = 0; bi < n_bands; bi++) v331_buf_alloc(&bufs[bi], &bands[bi]);
    uint64_t x[V331_NW_MAX], nx[V331_NW_MAX];
    uint64_t t_score = 0, t_greedy = 0, sum_steps = 0, sum_f0_1 = 0, sum_f0_2 = 0, sum_f1_1 = 0, sum_f1_2 = 0;

    for (int32_t t = 0; t < N; t++) {
        if (reset[t]) v331_ctx_reset(&st);
        uint16_t y = ids[t];
        int32_t *lo = out_path_logits + (size_t)t * MD;
        for (int d = 0; d < MD; d++) lo[d] = 0;

        if (st.ring_len > 0) {
            uint64_t t0 = v331_now_ns();
            int32_t ex_tok = -1, ex_big = 0, fz_tok = -1;
            v331_ctx_extract(&st, need_state, need_mem, tok_bloom, tok_tier,
                             x, nx, NW_ctx, &ex_tok, &ex_big, &fz_tok);
            for (int bi = 0; bi < n_bands; bi++) {
                v331_eval_band_clauses(&bands[bi], &bufs[bi], (bi == 1) ? &bands[0] : NULL, (bi == 1) ? &bufs[0] : NULL, nx, 0);
            }
            uint64_t t_ctx = v331_now_ns();
            sum_f0_1 += (uint64_t)bufs[0].nf1;
            sum_f0_2 += (uint64_t)bufs[0].nf2;
            if (n_bands > 1) {
                sum_f1_1 += (uint64_t)bufs[1].nf1;
                sum_f1_2 += (uint64_t)bufs[1].nf2;
            }

            int plen = (int)path_len[y];
            const int32_t *pn = path_nodes + (size_t)y * MD;
            for (int d = 0; d < plen; d++) {
                int32_t node = pn[d];
                int bi = (int)node_band[node];
                int32_t u = node_bidx[node];
                const V331Band *b = &bands[bi];
                const V331BandBuf *bb = &bufs[bi];
                int32_t acc1 = 0, acc2 = 0;
                if (b->use_w1 && b->W1_8) {
                    const int8_t *w1 = b->W1_8 + (size_t)u * b->C1;
                    for (int i = 0; i < bb->nf1; i++) acc1 += (int32_t)w1[bb->fire1[i]];
                }
                if (b->C2 > 0 && b->W2_8) {
                    const int8_t *w2 = b->W2_8 + (size_t)u * b->C2;
                    for (int i = 0; i < bb->nf2; i++) acc2 += (int32_t)w2[bb->fire2[i]];
                }
                int32_t v = b->b8[u] +
                            (b->use_w1 ? v331_shr_trunc(acc1, b->w_rsh1) : 0) +
                            ((b->C2 > 0) ? v331_shr_trunc(acc2, b->w_rsh2) : 0);
                if (use_copy) {
                    int32_t se = v331_node_copy_sgn(ex_tok, d, node, MD, path_len, path_nodes, path_bits);
                    int32_t sf = v331_node_copy_sgn(fz_tok, d, node, MD, path_len, path_nodes, path_bits);
                    if (se) v += w_copy8[(ex_big ? 1 : 0) * MD + d] * se;
                    if (sf) v += w_copy8[2 * MD + d] * sf;
                }
                lo[d] = v;
            }
            t_score += (v331_now_ns() - t0);

            uint64_t tg0 = v331_now_ns();
            int32_t cur = 0, d = 0;
            while (cur >= 0 && d < MD) {
                int bi = (int)node_band[cur];
                int32_t u = node_bidx[cur];
                const V331Band *b = &bands[bi];
                const V331BandBuf *bb = &bufs[bi];
                int32_t acc1 = 0, acc2 = 0;
                if (b->use_w1 && b->W1_8) {
                    const int8_t *w1 = b->W1_8 + (size_t)u * b->C1;
                    for (int i = 0; i < bb->nf1; i++) acc1 += (int32_t)w1[bb->fire1[i]];
                }
                if (b->C2 > 0 && b->W2_8) {
                    const int8_t *w2 = b->W2_8 + (size_t)u * b->C2;
                    for (int i = 0; i < bb->nf2; i++) acc2 += (int32_t)w2[bb->fire2[i]];
                }
                int32_t v = b->b8[u] +
                            (b->use_w1 ? v331_shr_trunc(acc1, b->w_rsh1) : 0) +
                            ((b->C2 > 0) ? v331_shr_trunc(acc2, b->w_rsh2) : 0);
                if (use_copy) {
                    int32_t se = v331_node_copy_sgn(ex_tok, d, cur, MD, path_len, path_nodes, path_bits);
                    int32_t sf = v331_node_copy_sgn(fz_tok, d, cur, MD, path_len, path_nodes, path_bits);
                    if (se) v += w_copy8[(ex_big ? 1 : 0) * MD + d] * se;
                    if (sf) v += w_copy8[2 * MD + d] * sf;
                }
                cur = (v > 0) ? child_r[cur] : child_l[cur];
                d++;
                sum_steps++;
            }
            out_pred[t] = (cur < 0) ? (uint16_t)(-(cur + 1)) : 0;
            t_greedy += (t_ctx - t0) + (v331_now_ns() - tg0);
        } else {
            int plen = (int)path_len[y];
            const int32_t *pn = path_nodes + (size_t)y * MD;
            for (int d = 0; d < plen; d++) {
                int32_t node = pn[d];
                lo[d] = bands[node_band[node]].b8[node_bidx[node]];
            }
            out_pred[t] = 0;
        }
        v331_ctx_push(&st, y, tok_c64[y], tok_bloom, is_content[y], parity_toks, nl_id, need_state);
    }
    out_ns[0] = t_score;
    out_ns[1] = t_greedy;
    out_ns[2] = sum_steps;
    out_ns[3] = sum_f0_1;
    out_ns[4] = sum_f0_2;
    out_ns[5] = sum_f1_1;
    out_ns[6] = sum_f1_2;
    for (int bi = 0; bi < n_bands; bi++) v331_buf_free(&bufs[bi]);
}
