/*
 * deep_tm_cf.c — Deep Multi-Layer Pure-Tsetlin Machine with Exact 1-Bit
 *                Counterfactual Credit Assignment (miss == 0 / miss == 1)
 *
 * Hard Constraints (Non-Negotiable):
 *   1. ZERO floating point (0 FP types, 0 FP math, 0 FP CPU instructions).
 *   2. Pure Tsetlin / pure integer local learning only (0 backprop, 0 Adam).
 *   3. Bit-exact determinism for any fixed seed.
 *
 * Supports:
 *   --depth 1 | 2 | 3              (1-layer baseline, 2-layer, 3-layer stack)
 *   --credit cf | dfa | none       (Exact miss 0/1 CF, Integer DFA, or Frozen L1)
 *   --task xor8 | bind2 | cl_logic | cl_shared
 *   --topk K                       (Top-K sparse hidden-bit flip gating)
 *   --occam Lmax                   (Logical Occam Drift max-literal budget)
 *   --consolidate 0 | 1            (Native TA-depth inertia for continual learning)
 *
 * Compile:
 *   gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native deep_tm_cf.c -o deep_tm_cf
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../hd-tm/hd_luts.h"

#define MAX_LAYERS   3
#define MAX_BITS     256
#define MAX_CLAUSES  4096
#define TA_MAX       127
#define TA_MIN      -127
#define THRESH_T     64

/* Credit modes */
#define CREDIT_NONE  0
#define CREDIT_DFA   1
#define CREDIT_CF    2

/* Benchmark tasks */
#define TASK_XOR8       0
#define TASK_BIND2      1
#define TASK_CL_LOGIC   2
#define TASK_CL_SHARED  3
#define TASK_XOR6       4
#define TASK_BIND_XOR   5
#define TASK_XOR4       6
#define TASK_CL_DNF     7
#define TASK_CL_SH_DNF  8

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t xorshift64star(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static inline uint64_t splitmix64_next(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz ? sz : 1);
    if (!p) { fprintf(stderr, "OOM\n"); exit(1); }
    return p;
}

/* ---------- Pure-Tsetlin Layer (Dedicated Per-Output Clauses, Fixed Polarity) ---------- */

typedef struct {
    int n_in;          /* input binary dimension F */
    int n_out;         /* output bits H (or 1 for binary classifier) */
    int c_per_out;     /* clauses dedicated to each output bit */
    int n_clauses;     /* total clauses = n_out * c_per_out */
    int w_max;         /* weight magnitude clamp (e.g. 15) */
    int occam_cap;     /* max included literals per clause (0 = uncapped) */
    int ta_init;       /* initial excluded TA state (e.g. -3 or -8) */

    /* Learned integer parameters */
    int8_t  *ta_pos;   /* [n_clauses * n_in] in [-127, +127] */
    int8_t  *ta_neg;   /* [n_clauses * n_in] in [-127, +127] */
    int8_t  *w;        /* [n_clauses] signed, fixed polarity: even=+mag, odd=-mag */
    int8_t  *bias;     /* [n_out] in [-15, +15] */

    /* Forward-pass scratch (zero heap churn) */
    uint8_t *fired;    /* [n_clauses] 1 if miss==0 */
    uint8_t *miss;     /* [n_clauses] 0, 1, or 2 (>=2) */
    int16_t *sole_k;   /* [n_clauses] sole violated input index when miss==1 */
    uint16_t *n_inc;   /* [n_clauses] count of included literals */
    int32_t *vote;     /* [n_out] raw signed clause vote */
    uint8_t *out_bit;  /* [n_out] binary output bit (vote >= 0) */

    /* Wake-Sleep homeostasis & diagnostics */
    uint32_t *bit_ones;   /* [n_out] window firing count */
    uint32_t *bit_cfhits; /* [n_out] window counterfactual sensitivity hits */
    uint32_t win_steps;
    uint64_t stat_miss0;
    uint64_t stat_miss1;
    uint64_t stat_total_c;
} TMLayer;

static size_t layer_learned_bytes(const TMLayer *L) {
    size_t ta_b = (size_t)L->n_clauses * (size_t)L->n_in * 2ULL;
    size_t w_b  = (size_t)L->n_clauses;
    size_t b_b  = (size_t)L->n_out;
    return ta_b + w_b + b_b;
}

static void layer_seed_clause(TMLayer *L, int c, int seed_lits, uint64_t *rng) {
    int F = L->n_in;
    int8_t *tp = L->ta_pos + (size_t)c * (size_t)F;
    int8_t *tn = L->ta_neg + (size_t)c * (size_t)F;
    int8_t neg_init = (int8_t)(L->ta_init < 0 ? L->ta_init : -4);
    int8_t opp_init = (int8_t)(neg_init * 2);
    if (opp_init < -32) opp_init = -32;
    for (int k = 0; k < F; k++) {
        tp[k] = neg_init;
        tn[k] = neg_init;
    }
    if (seed_lits == 1) {
        int k = c % F;
        int neg = (k ^ c) & 1;
        if (neg) { tn[k] = (int8_t)3; tp[k] = opp_init; }
        else     { tp[k] = (int8_t)3; tn[k] = opp_init; }
        return;
    }
    int nl = seed_lits;
    if (nl > F) nl = F;
    for (int s = 0; s < nl; s++) {
        int k = (int)(xorshift64star(rng) % (uint64_t)F);
        int neg = (int)(xorshift64star(rng) & 1ULL);
        if (neg) { tn[k] = (int8_t)3; tp[k] = opp_init; }
        else     { tp[k] = (int8_t)3; tn[k] = opp_init; }
    }
}

static void layer_init(
    TMLayer *L, int n_in, int n_out, int c_per_out,
    int w_max, int occam_cap, int ta_init, int seed_lits, uint64_t *rng
) {
    memset(L, 0, sizeof(*L));
    L->n_in      = n_in;
    L->n_out     = n_out;
    L->c_per_out = c_per_out;
    L->n_clauses = n_out * c_per_out;
    L->w_max     = w_max;
    L->occam_cap = occam_cap;
    L->ta_init   = ta_init;

    L->ta_pos     = (int8_t   *)xcalloc((size_t)L->n_clauses * (size_t)n_in, sizeof(int8_t));
    L->ta_neg     = (int8_t   *)xcalloc((size_t)L->n_clauses * (size_t)n_in, sizeof(int8_t));
    L->w          = (int8_t   *)xcalloc((size_t)L->n_clauses, sizeof(int8_t));
    L->bias       = (int8_t   *)xcalloc((size_t)n_out, sizeof(int8_t));
    L->fired      = (uint8_t  *)xcalloc((size_t)L->n_clauses, sizeof(uint8_t));
    L->miss       = (uint8_t  *)xcalloc((size_t)L->n_clauses, sizeof(uint8_t));
    L->sole_k     = (int16_t  *)xcalloc((size_t)L->n_clauses, sizeof(int16_t));
    L->n_inc      = (uint16_t *)xcalloc((size_t)L->n_clauses, sizeof(uint16_t));
    L->vote       = (int32_t  *)xcalloc((size_t)n_out, sizeof(int32_t));
    L->out_bit    = (uint8_t  *)xcalloc((size_t)n_out, sizeof(uint8_t));
    L->bit_ones   = (uint32_t *)xcalloc((size_t)n_out, sizeof(uint32_t));
    L->bit_cfhits = (uint32_t *)xcalloc((size_t)n_out, sizeof(uint32_t));

    for (int c = 0; c < L->n_clauses; c++) {
        layer_seed_clause(L, c, seed_lits, rng);
        L->w[c] = (c & 1) ? (int8_t)-2 : (int8_t)2;
    }
}

static void layer_free(TMLayer *L) {
    free(L->ta_pos); free(L->ta_neg); free(L->w); free(L->bias);
    free(L->fired); free(L->miss); free(L->sole_k); free(L->n_inc);
    free(L->vote); free(L->out_bit); free(L->bit_ones); free(L->bit_cfhits);
    memset(L, 0, sizeof(*L));
}

/*
 * Forward pass computing BOTH clause firing (miss == 0) AND exact 1-bit
 * near-miss sole blocker (miss == 1) in one single O(C * F) integer sweep!
 */
static inline void layer_forward(TMLayer *L, const uint8_t *u, int record_stats) {
    int F = L->n_in;
    int Cpb = L->c_per_out;
    int O = L->n_out;
    uint64_t m0 = 0ULL, m1 = 0ULL;

    for (int o = 0; o < O; o++) {
        int base = o * Cpb;
        int32_t v = (int32_t)L->bias[o];
        for (int ci = 0; ci < Cpb; ci++) {
            int c = base + ci;
            const int8_t *tp = L->ta_pos + (size_t)c * (size_t)F;
            const int8_t *tn = L->ta_neg + (size_t)c * (size_t)F;
            int miss = 0;
            int sole_k = -1;
            int ninc = 0;
            for (int k = 0; k < F; k++) {
                int ip = (tp[k] >= 0);
                int in = (tn[k] >= 0);
                if (ip | in) ninc++;
                if (ip & in) {
                    miss = 2;
                    break;
                }
                int b = (int)u[k];
                if ((ip && !b) || (in && b)) {
                    miss++;
                    if (miss == 1) {
                        sole_k = k;
                    } else {
                        break;
                    }
                }
            }
            L->miss[c]   = (uint8_t)miss;
            L->sole_k[c] = (int16_t)((miss == 1) ? sole_k : -1);
            L->n_inc[c]  = (uint16_t)ninc;
            if (miss == 0) {
                L->fired[c] = 1U;
                v += (int32_t)L->w[c];
                m0++;
            } else {
                L->fired[c] = 0U;
                if (miss == 1) m1++;
            }
        }
        L->vote[o]    = v;
        L->out_bit[o] = (v >= 0) ? 1U : 0U;
    }

    if (record_stats) {
        L->stat_miss0   += m0;
        L->stat_miss1   += m1;
        L->stat_total_c += (uint64_t)L->n_clauses;
    }
}

/*
 * Exact 1-Bit Counterfactual Back-Projection (miss == 0 / miss == 1):
 *   Given upstream signed error err_out[o] (positive = want vote[o] to increase),
 *   computes exact discrete sensitivity sens_in[k] for every input bit k in [0..F-1]:
 *     sens_in[k] > 0  ==>  flipping u[k] -> 1 - u[k] REDUCES loss!
 *     sens_in[k] < 0  ==>  keeping  u[k] as-is REDUCES loss!
 */
static inline void layer_cf_backproject(
    const TMLayer *L,
    const int32_t *err_out,
    int32_t *sens_in
) {
    int F = L->n_in;
    int Cpb = L->c_per_out;
    int O = L->n_out;
    memset(sens_in, 0, (size_t)F * sizeof(int32_t));

    for (int o = 0; o < O; o++) {
        int32_t eo = err_out[o];
        if (eo == 0) continue;
        int base = o * Cpb;
        for (int ci = 0; ci < Cpb; ci++) {
            int c = base + ci;
            uint8_t m = L->miss[c];
            if (m >= 2U) continue;
            int32_t wc = (int32_t)L->w[c];
            if (wc == 0) continue;
            int32_t gc = eo * wc;

            if (m == 0U) {
                const int8_t *tp = L->ta_pos + (size_t)c * (size_t)F;
                const int8_t *tn = L->ta_neg + (size_t)c * (size_t)F;
                for (int k = 0; k < F; k++) {
                    int ip = (tp[k] >= 0);
                    int in = (tn[k] >= 0);
                    if (ip ^ in) {
                        sens_in[k] -= gc;
                    }
                }
            } else {
                int sk = (int)L->sole_k[c];
                if (sk >= 0 && sk < F) {
                    sens_in[sk] += gc;
                }
            }
        }
    }
}

/* Native TA-depth mean polarization of clause c (for zero-overhead continual consolidation) */
static inline int clause_polar_mean(const TMLayer *L, int c) {
    int F = L->n_in;
    const int8_t *tp = L->ta_pos + (size_t)c * (size_t)F;
    const int8_t *tn = L->ta_neg + (size_t)c * (size_t)F;
    int sum = 0;
    for (int k = 0; k < F; k++) {
        int a = tp[k] < 0 ? -(int)tp[k] : (int)tp[k];
        int b = tn[k] < 0 ? -(int)tn[k] : (int)tn[k];
        sum += a + b;
    }
    return sum / (2 * F);
}

/* Mean TA depth of INCLUDED literals (zero extra memory: reads existing int8 TA states) */
static inline int clause_inc_polar_mean(const TMLayer *L, int c) {
    int F = L->n_in;
    const int8_t *tp = L->ta_pos + (size_t)c * (size_t)F;
    const int8_t *tn = L->ta_neg + (size_t)c * (size_t)F;
    int sum = 0, cnt = 0;
    for (int k = 0; k < F; k++) {
        if (tp[k] >= 0) { sum += (int)tp[k]; cnt++; }
        if (tn[k] >= 0) { sum += (int)tn[k]; cnt++; }
    }
    return cnt > 0 ? (sum / cnt) : 0;
}

static inline void ta_inc(int8_t *v) { if (*v < TA_MAX) (*v)++; }
static inline void ta_dec(int8_t *v) { if (*v > TA_MIN) (*v)--; }

/* Pure-Tsetlin Type I / Type II update for ONE output bit o toward binary target y in {0,1} */
static void layer_update_bit(
    TMLayer *L,
    int o,
    const uint8_t *u,
    int y,
    int s_inv,
    int t_margin,
    int consolidate,
    int allow_w_learn,
    uint64_t *rng
) {
    int F = L->n_in;
    int Cpb = L->c_per_out;
    int base = o * Cpb;

    int32_t v = L->vote[o];
    if (v < -t_margin) v = -t_margin;
    if (v >  t_margin) v =  t_margin;

    /* Exact Granmo margin probability p_upd / (2 * t_margin) */
    int p_upd = y ? (t_margin - v) : (t_margin + v);
    if (p_upd <= 0) return;
    int two_t = 2 * t_margin;
    int dir = y ? 1 : -1;

    /* Gentle bias update (disabled under consolidate == 2 so shared bias cannot drift across tasks) */
    if (consolidate < 2 && (int)(xorshift64star(rng) % (uint64_t)(two_t * 8)) < p_upd) {
        int nb = (int)L->bias[o] + dir;
        if (nb < -31) nb = -31;
        if (nb >  31) nb =  31;
        L->bias[o] = (int8_t)nb;
    }

    for (int ci = 0; ci < Cpb; ci++) {
        int c = base + ci;
        if ((int)(xorshift64star(rng) % (uint64_t)two_t) >= p_upd) continue;

        /* Strictly fixed clause polarity: even ci = positive (+1), odd ci = negative (-1) */
        int pol = (ci & 1) ? -1 : 1;
        int mag = (int)L->w[c] * pol;
        if (mag < 1) mag = 1;
        int fired = (int)L->fired[c];
        int8_t *tp = L->ta_pos + (size_t)c * (size_t)F;
        int8_t *tn = L->ta_neg + (size_t)c * (size_t)F;

        int want_fire = (pol == dir);
        int cur_inc = (int)L->n_inc[c];

        /* Native TA-depth consolidation (0 extra bytes, 0 task boundaries, 0 replay):
         *   consolidate == 1: soft 15/16 inertia on polarized clauses.
         *   consolidate == 2: Clause Crystallization — mature high-confidence clauses
         *                     (mag >= 6 & active TA depth >= 48) NEVER suffer passive
         *                     Type Ib forgetting when unfired, while plastic clauses
         *                     freely learn new tasks and Type II specializes any false fires. */
        int locked = 0;
        int crystal = 0;
        if (consolidate == 1 && mag >= 6) {
            int pm = clause_polar_mean(L, c);
            if (pm >= 64 && (xorshift64star(rng) & 15ULL) != 0ULL) locked = 1;
        } else if (consolidate >= 2 && mag >= 6 && cur_inc >= 3) {
            int ipm = clause_inc_polar_mean(L, c);
            if (ipm >= 48) crystal = 1;
        }

        if (want_fire) {
            /* Type I Feedback (recognize patterns matching this clause's polarity) */
            if (fired) {
                if (allow_w_learn && !locked && (xorshift64star(rng) & 3ULL) == 0ULL) {
                    if (mag < L->w_max) mag++;
                    L->w[c] = (int8_t)(pol * mag);
                }
                if (locked) continue;
                /* Randomized literal sweep order so Occam cap doesn't bias toward low bit indices! */
                int start_k = (int)(xorshift64star(rng) % (uint64_t)F);
                for (int step_k = 0; step_k < F; step_k++) {
                    int k = start_k + step_k;
                    if (k >= F) k -= F;
                    int b = (int)u[k];
                    /* Positive literal */
                    if (b) {
                        if ((int)(xorshift64star(rng) % (uint64_t)s_inv) != 0) {
                            if (tp[k] >= 0) {
                                ta_inc(&tp[k]);
                            } else if (L->occam_cap <= 0 || cur_inc < L->occam_cap) {
                                ta_inc(&tp[k]);
                                if (tp[k] >= 0 && tn[k] < 0) cur_inc++;
                            }
                        }
                    } else {
                        if (!crystal && (int)(xorshift64star(rng) % (uint64_t)s_inv) == 0) {
                            int was_in = (tp[k] >= 0);
                            ta_dec(&tp[k]);
                            if (was_in && tp[k] < 0 && tn[k] < 0 && cur_inc > 0) cur_inc--;
                        }
                    }
                    /* Negated literal */
                    if (!b) {
                        if ((int)(xorshift64star(rng) % (uint64_t)s_inv) != 0) {
                            if (tn[k] >= 0) {
                                ta_inc(&tn[k]);
                            } else if (L->occam_cap <= 0 || cur_inc < L->occam_cap) {
                                ta_inc(&tn[k]);
                                if (tn[k] >= 0 && tp[k] < 0) cur_inc++;
                            }
                        }
                    } else {
                        if (!crystal && (int)(xorshift64star(rng) % (uint64_t)s_inv) == 0) {
                            int was_in = (tn[k] >= 0);
                            ta_dec(&tn[k]);
                            if (was_in && tn[k] < 0 && tp[k] < 0 && cur_inc > 0) cur_inc--;
                        }
                    }
                }
            } else {
                /* Type Ib: Clause didn't fire -> skip completely if crystallized! */
                if (locked || crystal) continue;
                for (int k = 0; k < F; k++) {
                    if ((int)(xorshift64star(rng) % (uint64_t)s_inv) == 0) ta_dec(&tp[k]);
                    if ((int)(xorshift64star(rng) % (uint64_t)s_inv) == 0) ta_dec(&tn[k]);
                }
            }
        } else {
            /* Type II Feedback (suppress false-positive firing clause opposing target dir) */
            if (fired) {
                if (locked) continue;
                if (allow_w_learn && !crystal && (xorshift64star(rng) & 3ULL) == 0ULL) {
                    if (mag > 1) mag--;
                    L->w[c] = (int8_t)(pol * mag);
                }
                int start_k = (int)(xorshift64star(rng) % (uint64_t)F);
                for (int step_k = 0; step_k < F; step_k++) {
                    int k = start_k + step_k;
                    if (k >= F) k -= F;
                    int b = (int)u[k];
                    if (!b && tp[k] < 0) {
                        ta_inc(&tp[k]);
                        if (tp[k] >= 0 && tn[k] < 0) cur_inc++;
                    }
                    if (b && tn[k] < 0) {
                        ta_inc(&tn[k]);
                        if (tn[k] >= 0 && tp[k] < 0) cur_inc++;
                    }
                }
            }
        }

        /* Logical Occam Drift: if clause exceeds soft occam_cap, gently prune excess literals */
        if (!locked && !crystal && L->occam_cap > 0 && cur_inc > L->occam_cap) {
            for (int k = 0; k < F; k++) {
                if (tp[k] >= 0 && (xorshift64star(rng) & 3ULL) == 0ULL) ta_dec(&tp[k]);
                if (tn[k] >= 0 && (xorshift64star(rng) & 3ULL) == 0ULL) ta_dec(&tn[k]);
            }
        }
    }
}

/* ---------- Deep Multi-Layer Pure-Tsetlin Network (Depth 1, 2, or 3) ---------- */

typedef struct {
    int depth;
    int credit_mode;
    int topk;
    int topk_hold;
    int s_inv;
    int s_hid;
    int t_margin;
    int t_hidden;
    int occam_cap;
    int wake_sleep;
    int consolidate;
    int l2_div;       /* update output layer every l2_div steps (slow L2 = stationary Jacobian for L1!) */
    int alt_phase;    /* >0: alternate N steps L1-only / N steps L2-only */

    TMLayer layers[MAX_LAYERS];

    /* Fixed random {-1, +1} integer DFA matrix (used ONLY for --credit dfa control!) */
    int8_t dfa_B[MAX_LAYERS][MAX_BITS];

    /* Diagnostics */
    uint64_t cf_flips_sent;
    uint64_t cf_holds_sent;
    uint64_t ws_rescues;
    uint64_t train_steps;
} DeepTM;

static void deeptm_init(
    DeepTM *net,
    int depth, int n_in, int h1, int h2, int n_out,
    int c1, int c2, int cout,
    int credit_mode, int topk, int topk_hold, int s_inv, int s_hid,
    int t_margin, int occam_cap,
    int ta_init, int l2_seed, int l2_div, int alt_phase,
    int wake_sleep, int consolidate, uint64_t seed
) {
    memset(net, 0, sizeof(*net));
    net->depth       = depth;
    net->credit_mode = credit_mode;
    net->topk        = topk;
    net->topk_hold   = (topk_hold >= 0) ? topk_hold : ((topk > 2) ? (topk >> 1) : 1);
    net->s_inv       = s_inv;
    net->s_hid       = (s_hid > 0) ? s_hid : s_inv;
    net->t_margin    = (t_margin > 0) ? t_margin : 24;
    net->t_hidden    = 12;
    net->occam_cap   = occam_cap;
    net->wake_sleep  = wake_sleep;
    net->consolidate = consolidate;
    net->l2_div      = (l2_div > 0) ? l2_div : 1;
    net->alt_phase   = alt_phase;

    uint64_t rng = seed ? seed : 1ULL;
    if (depth == 1) {
        layer_init(&net->layers[0], n_in, n_out, cout, 15, occam_cap, ta_init, 1, &rng);
    } else if (depth == 2) {
        layer_init(&net->layers[0], n_in, h1, c1, 10, occam_cap, ta_init, 2, &rng);
        layer_init(&net->layers[1], h1, n_out, cout, 12, occam_cap, ta_init, l2_seed, &rng);
    } else {
        layer_init(&net->layers[0], n_in, h1, c1, 10, occam_cap, ta_init, 2, &rng);
        layer_init(&net->layers[1], h1, h2, c2, 10, occam_cap, ta_init, l2_seed, &rng);
        layer_init(&net->layers[2], h2, n_out, cout, 12, occam_cap, ta_init, l2_seed, &rng);
    }

    for (int l = 0; l < MAX_LAYERS; l++) {
        for (int j = 0; j < MAX_BITS; j++) {
            net->dfa_B[l][j] = (splitmix64_next(&rng) & 1ULL) ? (int8_t)1 : (int8_t)-1;
        }
    }
}

static void deeptm_free(DeepTM *net) {
    for (int l = 0; l < net->depth; l++) layer_free(&net->layers[l]);
}

static size_t deeptm_bytes(const DeepTM *net) {
    size_t tot = 0;
    for (int l = 0; l < net->depth; l++) tot += layer_learned_bytes(&net->layers[l]);
    return tot;
}

static uint64_t deeptm_weight_hash(const DeepTM *net) {
    uint64_t h = 14695981039346656037ULL;
    for (int l = 0; l < net->depth; l++) {
        const TMLayer *L = &net->layers[l];
        size_t nta = (size_t)L->n_clauses * (size_t)L->n_in;
        for (size_t i = 0; i < nta; i++) {
            h ^= (uint8_t)L->ta_pos[i]; h *= 1099511628211ULL;
            h ^= (uint8_t)L->ta_neg[i]; h *= 1099511628211ULL;
        }
        for (int c = 0; c < L->n_clauses; c++) { h ^= (uint8_t)L->w[c]; h *= 1099511628211ULL; }
        for (int o = 0; o < L->n_out; o++)     { h ^= (uint8_t)L->bias[o]; h *= 1099511628211ULL; }
    }
    return h;
}

static inline int deeptm_forward(DeepTM *net, const uint8_t *x, int record_stats) {
    const uint8_t *cur = x;
    for (int l = 0; l < net->depth; l++) {
        layer_forward(&net->layers[l], cur, record_stats);
        cur = net->layers[l].out_bit;
    }
    return (int)net->layers[net->depth - 1].out_bit[0];
}

/* Convert raw final vote to Q12 probability using SIG_LUT_16 (0 FP!) */
static inline int vote_to_q12(int32_t vote, int scale_div) {
    int vv = (vote * 64) / (scale_div > 0 ? scale_div : 1);
    if (vv < -64) vv = -64;
    if (vv >  64) vv =  64;
    return (int)SIG_LUT_16[vv + 64];
}

static void layer_wake_sleep_check(TMLayer *L, uint64_t *rng, uint64_t *rescues) {
    L->win_steps++;
    for (int j = 0; j < L->n_out; j++) {
        L->bit_ones[j] += (uint32_t)L->out_bit[j];
    }
    if (L->win_steps >= 256U) {
        for (int j = 0; j < L->n_out; j++) {
            uint32_t ones = L->bit_ones[j];
            if (ones <= 2U || ones >= 254U) {
                L->bias[j] = (ones <= 2U) ? (int8_t)2 : (int8_t)-2;
                int base = j * L->c_per_out;
                for (int ci = 0; ci < L->c_per_out; ci += 2) {
                    layer_seed_clause(L, base + ci, 2, rng);
                    L->w[base + ci] = (ci & 1) ? (int8_t)-2 : (int8_t)2;
                }
                (*rescues)++;
            } else if (L->bit_cfhits[j] == 0U) {
                int base = j * L->c_per_out;
                for (int ci = 0; ci < L->c_per_out; ci += 4) {
                    layer_seed_clause(L, base + ci, 2, rng);
                }
                (*rescues)++;
            }
            L->bit_ones[j] = 0U;
            L->bit_cfhits[j] = 0U;
        }
        L->win_steps = 0U;
    }
}

static void deeptm_train_step(DeepTM *net, const uint8_t *x, int y, uint64_t *rng) {
    net->train_steps++;
    deeptm_forward(net, x, 1);

    int D = net->depth;
    TMLayer *outL = &net->layers[D - 1];
    int q = vote_to_q12(outL->vote[0], net->t_margin);
    int32_t err_final = (y ? 4096 : 0) - q; /* in [-4095, +4095] */
    int32_t abs_err = (err_final < 0) ? -err_final : err_final;

    int upd_out = 1;
    int upd_hid = 1;
    if (D >= 2) {
        if (net->alt_phase > 0) {
            int ph = (int)((net->train_steps / (uint64_t)net->alt_phase) & 1ULL);
            /* Phase 0: train hidden layers against stationary L2; Phase 1: train L2 against stationary hidden */
            upd_hid = (ph == 0);
            upd_out = (ph == 1);
        } else if (net->l2_div > 1) {
            upd_out = ((net->train_steps % (uint64_t)net->l2_div) == 0ULL);
        }
    }

    int32_t sens[MAX_LAYERS][MAX_BITS];
    int32_t up_err[MAX_BITS];

    if (D >= 2 && upd_hid && net->credit_mode == CREDIT_CF) {
        up_err[0] = err_final;
        for (int l = D - 1; l >= 1; l--) {
            layer_cf_backproject(&net->layers[l], up_err, sens[l - 1]);
            int H_prev = net->layers[l - 1].n_out;
            const uint8_t *h_prev = net->layers[l - 1].out_bit;
            for (int j = 0; j < H_prev; j++) {
                if (sens[l - 1][j] != 0) net->layers[l - 1].bit_cfhits[j]++;
                int32_t s = sens[l - 1][j] >> 4;
                if (s < -4096) s = -4096;
                if (s >  4096) s =  4096;
                up_err[j] = (h_prev[j] == 0U) ? s : -s;
            }
        }
    } else if (D >= 2 && upd_hid && net->credit_mode == CREDIT_DFA) {
        for (int l = 0; l < D - 1; l++) {
            int H = net->layers[l].n_out;
            const uint8_t *h = net->layers[l].out_bit;
            for (int j = 0; j < H; j++) {
                int32_t proj = err_final * (int32_t)net->dfa_B[l][j];
                int want = (proj >= 0) ? 1 : 0;
                sens[l][j] = (want != (int)h[j]) ? (proj < 0 ? -proj : proj) : -(proj < 0 ? -proj : proj);
                if (sens[l][j] != 0) net->layers[l].bit_cfhits[j]++;
            }
        }
    }

    /* Update final output layer toward true target y */
    if (upd_out) {
        const uint8_t *in_last = (D == 1) ? x : net->layers[D - 2].out_bit;
        layer_update_bit(outL, 0, in_last, y, net->s_inv, net->t_margin, net->consolidate, 1, rng);
    }

    /* Update hidden layers using Q12-residual-gated Top-K counterfactual flip targets */
    if (D >= 2 && upd_hid && net->credit_mode != CREDIT_NONE) {
        int do_flip = ((int32_t)(xorshift64star(rng) & 4095ULL) < abs_err);
        for (int l = D - 2; l >= 0; l--) {
            TMLayer *hl = &net->layers[l];
            const uint8_t *in_l = (l == 0) ? x : net->layers[l - 1].out_bit;
            int H = hl->n_out;

            uint8_t picked[MAX_BITS];
            memset(picked, 0, (size_t)H);
            int K = net->topk;
            if (K > H) K = H;

            if (do_flip) {
                for (int t = 0; t < K; t++) {
                    int best_j = -1;
                    int32_t best_s = 0;
                    for (int j = 0; j < H; j++) {
                        if (picked[j]) continue;
                        if (sens[l][j] > best_s) {
                            best_s = sens[l][j];
                            best_j = j;
                        }
                    }
                    if (best_j < 0) break;
                    picked[best_j] = 1U;
                    int tgt_bit = 1 - (int)hl->out_bit[best_j];
                    layer_update_bit(hl, best_j, in_l, tgt_bit, net->s_hid, net->t_hidden, net->consolidate, 1, rng);
                    net->cf_flips_sent++;
                }
            }

            /* Lock in helpful hidden features (sens < 0) so good representations consolidate */
            int Kh = net->topk_hold;
            for (int t = 0; t < Kh; t++) {
                int best_j = -1;
                int32_t best_s = 0;
                for (int j = 0; j < H; j++) {
                    if (picked[j]) continue;
                    if (sens[l][j] < best_s) {
                        best_s = sens[l][j];
                        best_j = j;
                    }
                }
                if (best_j < 0) break;
                picked[best_j] = 1U;
                int keep_bit = (int)hl->out_bit[best_j];
                layer_update_bit(hl, best_j, in_l, keep_bit, net->s_hid, net->t_hidden, net->consolidate, 1, rng);
                net->cf_holds_sent++;
            }

            if (net->wake_sleep && !net->consolidate) {
                layer_wake_sleep_check(hl, rng, &net->ws_rescues);
            } else if (net->wake_sleep && net->consolidate) {
                hl->win_steps++;
                for (int j = 0; j < H; j++) hl->bit_ones[j] += (uint32_t)hl->out_bit[j];
                if (hl->win_steps >= 256U) {
                    for (int j = 0; j < H; j++) {
                        if (hl->bit_ones[j] <= 1U || hl->bit_ones[j] >= 255U) {
                            hl->bias[j] = (hl->bit_ones[j] <= 1U) ? (int8_t)2 : (int8_t)-2;
                            net->ws_rescues++;
                        }
                        hl->bit_ones[j] = 0U;
                        hl->bit_cfhits[j] = 0U;
                    }
                    hl->win_steps = 0U;
                }
            }
        }
    }
}

/* ---------- Synthetic & Compositional Benchmark Datasets (Zero Leakage) ---------- */

typedef struct {
    int n_samples;
    int n_bits;
    uint8_t *X;  /* [n_samples * n_bits] */
    uint8_t *Y;  /* [n_samples] */
} Dataset;

static void dataset_free(Dataset *ds) {
    free(ds->X); free(ds->Y);
    memset(ds, 0, sizeof(*ds));
}

/* Task B1: 8-Bit Hierarchical Parity + 8 Distractor Bits (16 bits total, disjoint train/test) */
static void gen_xor8_split(Dataset *tr, Dataset *te, int n_tr, int n_te, uint64_t seed) {
    const int F = 16;
    tr->n_samples = n_tr; tr->n_bits = F;
    te->n_samples = n_te; te->n_bits = F;
    tr->X = (uint8_t *)xcalloc((size_t)n_tr * F, 1);
    tr->Y = (uint8_t *)xcalloc((size_t)n_tr, 1);
    te->X = (uint8_t *)xcalloc((size_t)n_te * F, 1);
    te->Y = (uint8_t *)xcalloc((size_t)n_te, 1);

    /* Shuffle all 65,536 16-bit vectors so train and test are 100% DISJOINT bitstrings! */
    uint32_t *perm = (uint32_t *)xcalloc(65536, sizeof(uint32_t));
    for (uint32_t i = 0; i < 65536U; i++) perm[i] = i;
    uint64_t rng = seed ? seed : 1ULL;
    for (uint32_t i = 65535U; i > 0U; i--) {
        uint32_t j = (uint32_t)(splitmix64_next(&rng) % (uint64_t)(i + 1U));
        uint32_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }

    for (int i = 0; i < n_tr; i++) {
        uint32_t mask = perm[i];
        int par = 0;
        for (int b = 0; b < F; b++) {
            uint8_t bit = (uint8_t)((mask >> b) & 1U);
            tr->X[(size_t)i * F + b] = bit;
            if (b < 8) par ^= (int)bit;
        }
        tr->Y[i] = (uint8_t)par;
    }
    for (int i = 0; i < n_te; i++) {
        uint32_t mask = perm[n_tr + i];
        int par = 0;
        for (int b = 0; b < F; b++) {
            uint8_t bit = (uint8_t)((mask >> b) & 1U);
            te->X[(size_t)i * F + b] = bit;
            if (b < 8) par ^= (int)bit;
        }
        te->Y[i] = (uint8_t)par;
    }
    free(perm);
}

/*
 * Task B2: Compositional 2-Hop Symbolic Binding WITHOUT Hand-Built Slots (24 raw bits):
 *   Bits  0..2 : Entity A (3b)    Bits  3..5 : Entity B (3b)
 *   Bits  6..8 : Entity C (3b)    Bits  9..11: Entity D (3b)
 *   Bits 12..13: Rel R1   (2b)    Bits 14..15: Rel R2   (2b)
 *   Bits 16..18: Query QX (3b)    Bits 19..21: Query QY (3b)
 *   Bits 22..23: Distractor noise (2b)
 *   Target Y = 1 iff (B == C) && (R1 == R2) && (QX == A) && (QY == D)  (2,048 flat conjunctions!)
 *   Hard negatives (50% of samples): corrupt exactly 1 or 2 of the 4 equality clauses!
 *   Split: train and test hold out completely unseen (A, B, D, R1) 4-tuples (0% overlap)!
 */
static void encode_bind2(uint8_t *dst, int A, int B, int C, int D, int R1, int R2, int QX, int QY, int noise) {
    for (int i = 0; i < 3; i++) dst[0  + i] = (uint8_t)((A  >> i) & 1);
    for (int i = 0; i < 3; i++) dst[3  + i] = (uint8_t)((B  >> i) & 1);
    for (int i = 0; i < 3; i++) dst[6  + i] = (uint8_t)((C  >> i) & 1);
    for (int i = 0; i < 3; i++) dst[9  + i] = (uint8_t)((D  >> i) & 1);
    for (int i = 0; i < 2; i++) dst[12 + i] = (uint8_t)((R1 >> i) & 1);
    for (int i = 0; i < 2; i++) dst[14 + i] = (uint8_t)((R2 >> i) & 1);
    for (int i = 0; i < 3; i++) dst[16 + i] = (uint8_t)((QX >> i) & 1);
    for (int i = 0; i < 3; i++) dst[19 + i] = (uint8_t)((QY >> i) & 1);
    for (int i = 0; i < 2; i++) dst[22 + i] = (uint8_t)((noise >> i) & 1);
}

static void gen_bind2_split(Dataset *tr, Dataset *te, int n_tr, int n_te, uint64_t seed) {
    const int F = 24;
    tr->n_samples = n_tr; tr->n_bits = F;
    te->n_samples = n_te; te->n_bits = F;
    tr->X = (uint8_t *)xcalloc((size_t)n_tr * F, 1);
    tr->Y = (uint8_t *)xcalloc((size_t)n_tr, 1);
    te->X = (uint8_t *)xcalloc((size_t)n_te * F, 1);
    te->Y = (uint8_t *)xcalloc((size_t)n_te, 1);

    /* Partition all 2,048 (A, B, D, R1) tuples: 1,536 train / 512 strictly unseen test! */
    uint32_t perm[2048];
    for (uint32_t i = 0; i < 2048U; i++) perm[i] = i;
    uint64_t rng = seed ? seed : 1ULL;
    for (uint32_t i = 2047U; i > 0U; i--) {
        uint32_t j = (uint32_t)(splitmix64_next(&rng) % (uint64_t)(i + 1U));
        uint32_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }

    for (int split = 0; split < 2; split++) {
        Dataset *ds = (split == 0) ? tr : te;
        int n = ds->n_samples;
        int p_off = (split == 0) ? 0 : 1536;
        int p_len = (split == 0) ? 1536 : 512;
        for (int i = 0; i < n; i++) {
            uint32_t code = perm[p_off + (int)(splitmix64_next(&rng) % (uint64_t)p_len)];
            int A  = (int)(code & 7U);
            int B  = (int)((code >> 3) & 7U);
            int D  = (int)((code >> 6) & 7U);
            int R1 = (int)((code >> 9) & 3U);
            int C = B, R2 = R1, QX = A, QY = D;
            int pos = (i & 1) == 0;
            if (!pos) {
                /* Hard negative: break 1 random binding link so flat heuristics fail! */
                int which = (int)(splitmix64_next(&rng) & 3ULL);
                if (which == 0)      C  ^= 1 + (int)(splitmix64_next(&rng) % 7U);
                else if (which == 1) R2 ^= 1 + (int)(splitmix64_next(&rng) % 3U);
                else if (which == 2) QX ^= 1 + (int)(splitmix64_next(&rng) % 7U);
                else                 QY ^= 1 + (int)(splitmix64_next(&rng) % 7U);
            }
            int noise = (int)(splitmix64_next(&rng) & 3ULL);
            encode_bind2(ds->X + (size_t)i * F, A, B, C, D, R1, R2, QX, QY, noise);
            ds->Y[i] = (uint8_t)((B == C && R1 == R2 && QX == A && QY == D) ? 1 : 0);
        }
    }
}

/*
 * Task C1 / C2: Continual Learning A -> B -> C (ZERO Replay Buffer!)
 *   cl_logic  (F=20): 2-bit task cue + 3 non-overlapping 6-bit subspaces
 *     Task t in {0,1,2}: Y = parity(x[2+6t .. 5+6t]) XOR (x[6+6t] & x[7+6t])
 *   cl_shared (F=12): 2-bit task cue + 10 SHARED input bits (heavy overlap!)
 *     Task 0: Y = parity(x[2..5]) XOR (x[6] & x[7])
 *     Task 1: Y = parity(x[4..7]) XOR (x[8] & x[9])
 *     Task 2: Y = parity(x[6..9]) XOR (x[2] & x[3])
 */
static void gen_cl_task(Dataset *tr, Dataset *te, int cl_mode, int task_id, int n_tr, int n_te, uint64_t seed) {
    int shared_mode = (cl_mode == 1 || cl_mode == 3);
    int dnf_mode    = (cl_mode == 2 || cl_mode == 3);
    int F = shared_mode ? 12 : 20;
    tr->n_samples = n_tr; tr->n_bits = F;
    te->n_samples = n_te; te->n_bits = F;
    tr->X = (uint8_t *)xcalloc((size_t)n_tr * F, 1);
    tr->Y = (uint8_t *)xcalloc((size_t)n_tr, 1);
    te->X = (uint8_t *)xcalloc((size_t)n_te * F, 1);
    te->Y = (uint8_t *)xcalloc((size_t)n_te, 1);

    uint64_t rng = seed ^ ((uint64_t)(task_id + 1) * 0x9E3779B97F4A7C15ULL);
    for (int split = 0; split < 2; split++) {
        Dataset *ds = (split == 0) ? tr : te;
        for (int i = 0; i < ds->n_samples; i++) {
            uint8_t *row = ds->X + (size_t)i * F;
            uint64_t r = splitmix64_next(&rng);
            row[0] = (uint8_t)(task_id & 1);
            row[1] = (uint8_t)((task_id >> 1) & 1);
            for (int b = 2; b < F; b++) row[b] = (uint8_t)((r >> b) & 1ULL);
            if (shared_mode) {
                uint32_t key = 0U;
                for (int b = 2; b < 10; b++) key |= ((uint32_t)row[b] << (b - 2));
                int is_te = (((key * 2654435761U) >> 30) == 0U);
                if ((split == 0 && is_te) || (split == 1 && !is_te)) {
                    while (1) {
                        r = splitmix64_next(&rng);
                        for (int b = 2; b < F; b++) row[b] = (uint8_t)((r >> b) & 1ULL);
                        key = 0U;
                        for (int b = 2; b < 10; b++) key |= ((uint32_t)row[b] << (b - 2));
                        is_te = (((key * 2654435761U) >> 30) == 0U);
                        if ((split == 0 && !is_te) || (split == 1 && is_te)) break;
                    }
                }
            }
            int y = 0;
            if (!dnf_mode) {
                if (!shared_mode) {
                    int off = 2 + 6 * task_id;
                    y = (row[off] ^ row[off + 1] ^ row[off + 2] ^ row[off + 3]) ^ (row[off + 4] & row[off + 5]);
                } else {
                    if (task_id == 0)      y = (row[2] ^ row[3] ^ row[4] ^ row[5]) ^ (row[6] & row[7]);
                    else if (task_id == 1) y = (row[4] ^ row[5] ^ row[6] ^ row[7]) ^ (row[8] & row[9]);
                    else                   y = (row[6] ^ row[7] ^ row[8] ^ row[9]) ^ (row[2] & row[3]);
                }
            } else {
                if (!shared_mode) {
                    int off = 2 + 6 * task_id;
                    int g = (row[off] & row[off + 1]) | ((1 - row[off + 2]) & (1 - row[off + 3]));
                    y = g ^ row[off + 4];
                } else {
                    if (task_id == 0) {
                        int g = (row[2] & row[3]) | ((1 - row[4]) & (1 - row[5]));
                        y = g ^ row[6];
                    } else if (task_id == 1) {
                        int g = ((1 - row[3]) & row[4]) | (row[5] & (1 - row[6]));
                        y = g ^ row[7];
                    } else {
                        int g = (row[4] & (1 - row[5])) | ((1 - row[6]) & row[7]);
                        y = g ^ row[2];
                    }
                }
            }
            ds->Y[i] = (uint8_t)y;
        }
    }
}

typedef struct {
    int correct;
    int total;
    uint64_t loss_q32;
    uint64_t eval_ns;
    int h_dead_bits;
    int h_ent_x100;
} EvalStats;

static EvalStats eval_dataset(DeepTM *net, const Dataset *ds) {
    EvalStats es;
    memset(&es, 0, sizeof(es));
    es.total = ds->n_samples;
    int F = ds->n_bits;
    int D = net->depth;
    uint32_t h1_ones[MAX_BITS];
    memset(h1_ones, 0, sizeof(h1_ones));

    uint64_t t0 = now_ns();
    for (int i = 0; i < ds->n_samples; i++) {
        const uint8_t *x = ds->X + (size_t)i * F;
        int y = (int)ds->Y[i];
        int pred = deeptm_forward(net, x, 0);
        if (pred == y) es.correct++;
        int q = vote_to_q12(net->layers[D - 1].vote[0], net->t_margin);
        int pq = y ? q : (4096 - q);
        es.loss_q32 += (uint64_t)NLL_Q32_LUT[pq];
        if (D >= 2) {
            int H1 = net->layers[0].n_out;
            for (int j = 0; j < H1; j++) h1_ones[j] += (uint32_t)net->layers[0].out_bit[j];
        }
    }
    es.eval_ns = now_ns() - t0;

    if (D >= 2) {
        int H1 = net->layers[0].n_out;
        int dead = 0;
        uint64_t ent_sum = 0ULL;
        for (int j = 0; j < H1; j++) {
            uint32_t o = h1_ones[j];
            if (o == 0U || o == (uint32_t)ds->n_samples) dead++;
            /* Balance score in [0..10000]: 10000 at 50/50 split, 0 at constant */
            uint32_t mn = (o < (uint32_t)ds->n_samples - o) ? o : ((uint32_t)ds->n_samples - o);
            ent_sum += ((uint64_t)mn * 20000ULL) / (uint64_t)ds->n_samples;
        }
        es.h_dead_bits = dead;
        es.h_ent_x100 = (int)(ent_sum / (uint64_t)H1);
    }
    return es;
}

static void train_dataset(DeepTM *net, const Dataset *ds, int epochs, uint64_t *rng) {
    int N = ds->n_samples;
    int F = ds->n_bits;
    int *order = (int *)xcalloc((size_t)N, sizeof(int));
    for (int i = 0; i < N; i++) order[i] = i;

    for (int ep = 0; ep < epochs; ep++) {
        for (int i = N - 1; i > 0; i--) {
            int j = (int)(xorshift64star(rng) % (uint64_t)(i + 1));
            int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
        }
        for (int i = 0; i < N; i++) {
            int idx = order[i];
            deeptm_train_step(net, ds->X + (size_t)idx * F, (int)ds->Y[idx], rng);
        }
    }
    free(order);
}

/* Task B0: 6-Bit Hierarchical Parity + 6 Distractor Bits (12 bits, disjoint train/test) */
static void gen_xor6_split(Dataset *tr, Dataset *te, int n_tr, int n_te, uint64_t seed) {
    const int F = 12;
    if (n_tr > 3072) n_tr = 3072;
    if (n_te > 1024) n_te = 1024;
    tr->n_samples = n_tr; tr->n_bits = F;
    te->n_samples = n_te; te->n_bits = F;
    tr->X = (uint8_t *)xcalloc((size_t)n_tr * F, 1);
    tr->Y = (uint8_t *)xcalloc((size_t)n_tr, 1);
    te->X = (uint8_t *)xcalloc((size_t)n_te * F, 1);
    te->Y = (uint8_t *)xcalloc((size_t)n_te, 1);

    uint32_t perm[4096];
    for (uint32_t i = 0; i < 4096U; i++) perm[i] = i;
    uint64_t rng = seed ? seed : 1ULL;
    for (uint32_t i = 4095U; i > 0U; i--) {
        uint32_t j = (uint32_t)(splitmix64_next(&rng) % (uint64_t)(i + 1U));
        uint32_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }
    for (int i = 0; i < n_tr; i++) {
        uint32_t m = perm[i]; int p = 0;
        for (int b = 0; b < F; b++) { tr->X[(size_t)i * F + b] = (uint8_t)((m >> b) & 1U); if (b < 6) p ^= (int)((m >> b) & 1U); }
        tr->Y[i] = (uint8_t)p;
    }
    for (int i = 0; i < n_te; i++) {
        uint32_t m = perm[n_tr + i]; int p = 0;
        for (int b = 0; b < F; b++) { te->X[(size_t)i * F + b] = (uint8_t)((m >> b) & 1U); if (b < 6) p ^= (int)((m >> b) & 1U); }
        te->Y[i] = (uint8_t)p;
    }
}

/*
 * Task B3: Compositional Equality-XOR WITHOUT Hand-Built Slots (16 bits):
 *   A[3b], B[3b], C[3b], D[3b], Noise[4b] -> Y = (A == B) XOR (C == D)
 *   Balanced 50/50 over hard near-equality pairs (zero 1-layer shortcut exists!).
 */
static void gen_bind_xor_split(Dataset *tr, Dataset *te, int n_tr, int n_te, uint64_t seed) {
    const int F = 16;
    tr->n_samples = n_tr; tr->n_bits = F;
    te->n_samples = n_te; te->n_bits = F;
    tr->X = (uint8_t *)xcalloc((size_t)n_tr * F, 1);
    tr->Y = (uint8_t *)xcalloc((size_t)n_tr, 1);
    te->X = (uint8_t *)xcalloc((size_t)n_te * F, 1);
    te->Y = (uint8_t *)xcalloc((size_t)n_te, 1);

    /* Disjoint (A, B, C, D) 12-bit keys: 3072 train / 1024 unseen test! */
    uint64_t rng = seed ? seed : 1ULL;
    for (int split = 0; split < 2; split++) {
        Dataset *ds = (split == 0) ? tr : te;
        for (int i = 0; i < ds->n_samples; i++) {
            int want_eq1 = (i & 1);
            int want_eq2 = ((i >> 1) & 1);
            int A, B, C, D;
            while (1) {
                A = (int)(splitmix64_next(&rng) & 7ULL);
                C = (int)(splitmix64_next(&rng) & 7ULL);
                B = want_eq1 ? A : (A ^ (1 + (int)(splitmix64_next(&rng) % 7ULL)));
                D = want_eq2 ? C : (C ^ (1 + (int)(splitmix64_next(&rng) % 7ULL)));
                uint32_t key = (uint32_t)(A | (B << 3) | (C << 6) | (D << 9));
                int is_te = (((key * 2654435761U) >> 30) == 0U);
                if ((split == 0 && !is_te) || (split == 1 && is_te)) break;
            }
            int noise = (int)(splitmix64_next(&rng) & 15ULL);
            uint8_t *row = ds->X + (size_t)i * F;
            for (int b = 0; b < 3; b++) row[0 + b] = (uint8_t)((A >> b) & 1);
            for (int b = 0; b < 3; b++) row[3 + b] = (uint8_t)((B >> b) & 1);
            for (int b = 0; b < 3; b++) row[6 + b] = (uint8_t)((C >> b) & 1);
            for (int b = 0; b < 3; b++) row[9 + b] = (uint8_t)((D >> b) & 1);
            for (int b = 0; b < 4; b++) row[12 + b] = (uint8_t)((noise >> b) & 1);
            ds->Y[i] = (uint8_t)((A == B) ^ (C == D));
        }
    }
}

static void gen_xor4_split(Dataset *tr, Dataset *te, int n_tr, int n_te, uint64_t seed) {
    const int F = 8; /* 4 parity bits + 4 distractor bits = 256 states -> 192 train / 64 disjoint test */
    if (n_tr > 192) n_tr = 192;
    if (n_te > 64)  n_te = 64;
    tr->n_samples = n_tr; tr->n_bits = F;
    te->n_samples = n_te; te->n_bits = F;
    tr->X = (uint8_t *)xcalloc((size_t)n_tr * F, 1);
    tr->Y = (uint8_t *)xcalloc((size_t)n_tr, 1);
    te->X = (uint8_t *)xcalloc((size_t)n_te * F, 1);
    te->Y = (uint8_t *)xcalloc((size_t)n_te, 1);
    uint32_t perm[256];
    for (uint32_t i = 0; i < 256U; i++) perm[i] = i;
    uint64_t rng = seed ? seed : 1ULL;
    for (uint32_t i = 255U; i > 0U; i--) {
        uint32_t j = (uint32_t)(splitmix64_next(&rng) % (uint64_t)(i + 1U));
        uint32_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }
    for (int i = 0; i < n_tr; i++) {
        uint32_t m = perm[i]; int p = 0;
        for (int b = 0; b < F; b++) { tr->X[(size_t)i * F + b] = (uint8_t)((m >> b) & 1U); if (b < 4) p ^= (int)((m >> b) & 1U); }
        tr->Y[i] = (uint8_t)p;
    }
    for (int i = 0; i < n_te; i++) {
        uint32_t m = perm[n_tr + i]; int p = 0;
        for (int b = 0; b < F; b++) { te->X[(size_t)i * F + b] = (uint8_t)((m >> b) & 1U); if (b < 4) p ^= (int)((m >> b) & 1U); }
        te->Y[i] = (uint8_t)p;
    }
}

int main(int argc, char **argv) {
    const char *arm = "deep_tm_cf";
    int task = TASK_XOR8;
    int depth = 2;
    int credit = CREDIT_CF;
    int h1 = 32, h2 = 24;
    int c1 = 8, c2 = 8, cout = 64;
    int topk = 4;
    int topk_hold = -1;
    int s_inv = 6;
    int s_hid = 0;
    int t_margin = 24;
    int occam = 0;
    int ta_init = -2;
    int l2_seed = 1;
    int l2_div = 1;
    int alt_phase = 0;
    int wake_sleep = 0;
    int consolidate = 0;
    int epochs = 25;
    int n_train = 8000;
    int n_test = 4000;
    uint64_t seed = 42ULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--arm") == 0 && i + 1 < argc) arm = argv[++i];
        else if (strcmp(argv[i], "--task") == 0 && i + 1 < argc) {
            const char *t = argv[++i];
            if (strcmp(t, "xor8") == 0) task = TASK_XOR8;
            else if (strcmp(t, "xor6") == 0) task = TASK_XOR6;
            else if (strcmp(t, "xor4") == 0) task = TASK_XOR4;
            else if (strcmp(t, "bind2") == 0) task = TASK_BIND2;
            else if (strcmp(t, "bind_xor") == 0) task = TASK_BIND_XOR;
            else if (strcmp(t, "cl_logic") == 0) task = TASK_CL_LOGIC;
            else if (strcmp(t, "cl_shared") == 0) task = TASK_CL_SHARED;
            else if (strcmp(t, "cl_dnf") == 0) task = TASK_CL_DNF;
            else if (strcmp(t, "cl_shared_dnf") == 0) task = TASK_CL_SH_DNF;
            else { fprintf(stderr, "Unknown task: %s\n", t); return 1; }
        } else if (strcmp(argv[i], "--credit") == 0 && i + 1 < argc) {
            const char *c = argv[++i];
            if (strcmp(c, "cf") == 0) credit = CREDIT_CF;
            else if (strcmp(c, "dfa") == 0) credit = CREDIT_DFA;
            else if (strcmp(c, "none") == 0) credit = CREDIT_NONE;
            else { fprintf(stderr, "Unknown credit: %s\n", c); return 1; }
        } else if (strcmp(argv[i], "--depth") == 0 && i + 1 < argc) depth = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h1") == 0 && i + 1 < argc) h1 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h2") == 0 && i + 1 < argc) h2 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--c1") == 0 && i + 1 < argc) c1 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--c2") == 0 && i + 1 < argc) c2 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--cout") == 0 && i + 1 < argc) cout = atoi(argv[++i]);
        else if (strcmp(argv[i], "--topk") == 0 && i + 1 < argc) topk = atoi(argv[++i]);
        else if (strcmp(argv[i], "--topk-hold") == 0 && i + 1 < argc) topk_hold = atoi(argv[++i]);
        else if (strcmp(argv[i], "--s-inv") == 0 && i + 1 < argc) s_inv = atoi(argv[++i]);
        else if (strcmp(argv[i], "--s-hid") == 0 && i + 1 < argc) s_hid = atoi(argv[++i]);
        else if (strcmp(argv[i], "--t-margin") == 0 && i + 1 < argc) t_margin = atoi(argv[++i]);
        else if (strcmp(argv[i], "--occam") == 0 && i + 1 < argc) occam = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ta-init") == 0 && i + 1 < argc) ta_init = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-seed") == 0 && i + 1 < argc) l2_seed = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2-div") == 0 && i + 1 < argc) l2_div = atoi(argv[++i]);
        else if (strcmp(argv[i], "--alt-phase") == 0 && i + 1 < argc) alt_phase = atoi(argv[++i]);
        else if (strcmp(argv[i], "--wake-sleep") == 0 && i + 1 < argc) wake_sleep = atoi(argv[++i]);
        else if (strcmp(argv[i], "--consolidate") == 0 && i + 1 < argc) consolidate = atoi(argv[++i]);
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) epochs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--n-train") == 0 && i + 1 < argc) n_train = atoi(argv[++i]);
        else if (strcmp(argv[i], "--n-test") == 0 && i + 1 < argc) n_test = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }

    if (depth < 1 || depth > 3) { fprintf(stderr, "depth must be 1..3\n"); return 1; }

    DeepTM net;
    uint64_t rng = seed ? seed : 1ULL;

    if (task == TASK_XOR8 || task == TASK_XOR6 || task == TASK_XOR4 || task == TASK_BIND2 || task == TASK_BIND_XOR) {
        Dataset tr, te;
        if (task == TASK_XOR8)          gen_xor8_split(&tr, &te, n_train, n_test, seed + 1000ULL);
        else if (task == TASK_XOR6)     gen_xor6_split(&tr, &te, n_train, n_test, seed + 1500ULL);
        else if (task == TASK_XOR4)     gen_xor4_split(&tr, &te, n_train, n_test, seed + 1200ULL);
        else if (task == TASK_BIND2)    gen_bind2_split(&tr, &te, n_train, n_test, seed + 2000ULL);
        else                            gen_bind_xor_split(&tr, &te, n_train, n_test, seed + 2500ULL);

        deeptm_init(&net, depth, tr.n_bits, h1, h2, 1, c1, c2, cout,
                    credit, topk, topk_hold, s_inv, s_hid, t_margin, occam,
                    ta_init, l2_seed, l2_div, alt_phase, wake_sleep, consolidate, seed);

        uint64_t t0 = now_ns();
        train_dataset(&net, &tr, epochs, &rng);
        uint64_t train_ms = (now_ns() - t0) / 1000000ULL;

        EvalStats es_tr = eval_dataset(&net, &tr);
        EvalStats es_te = eval_dataset(&net, &te);
        uint64_t whash = deeptm_weight_hash(&net);

        TMLayer *outL = &net.layers[depth - 1];
        uint64_t m0_pct_x100 = outL->stat_total_c ? (outL->stat_miss0 * 10000ULL / outL->stat_total_c) : 0ULL;
        uint64_t m1_pct_x100 = outL->stat_total_c ? (outL->stat_miss1 * 10000ULL / outL->stat_total_c) : 0ULL;

        printf("ARM=%s\n", arm);
        printf("TASK=%s\n", task == TASK_XOR8 ? "xor8" : (task == TASK_XOR6 ? "xor6" : (task == TASK_XOR4 ? "xor4" : (task == TASK_BIND2 ? "bind2" : "bind_xor"))));
        printf("DEPTH=%d\n", depth);
        printf("CREDIT=%s\n", credit == CREDIT_CF ? "cf" : (credit == CREDIT_DFA ? "dfa" : "none"));
        printf("MODEL_BYTES=%zu\n", deeptm_bytes(&net));
        printf("TRAIN_ACC_X100=%llu\n", (unsigned long long)((uint64_t)es_tr.correct * 10000ULL / (uint64_t)es_tr.total));
        printf("TEST_ACC_X100=%llu\n",  (unsigned long long)((uint64_t)es_te.correct * 10000ULL / (uint64_t)es_te.total));
        printf("TEST_LOSS_Q32=%llu\n",  (unsigned long long)es_te.loss_q32);
        printf("TEST_SAMPLES=%d\n",     es_te.total);
        printf("EVAL_NS=%llu\n",        (unsigned long long)es_te.eval_ns);
        printf("TRAIN_MS=%llu\n",       (unsigned long long)train_ms);
        printf("OUT_MISS0_X100=%llu\n", (unsigned long long)m0_pct_x100);
        printf("OUT_MISS1_X100=%llu\n", (unsigned long long)m1_pct_x100);
        printf("H1_ENT_X100=%d\n",      es_te.h_ent_x100);
        printf("H1_DEAD_BITS=%d\n",     es_te.h_dead_bits);
        printf("CF_FLIPS=%llu\n",       (unsigned long long)net.cf_flips_sent);
        printf("WS_RESCUES=%llu\n",     (unsigned long long)net.ws_rescues);
        printf("WEIGHT_HASH=0x%016llx\n", (unsigned long long)whash);

        dataset_free(&tr); dataset_free(&te);
        deeptm_free(&net);
    } else {
        /* Continual Learning: Sequential Task A -> Task B -> Task C (ZERO Replay Buffer!) */
        int cl_mode = (task == TASK_CL_SHARED) ? 1 : ((task == TASK_CL_DNF) ? 2 : ((task == TASK_CL_SH_DNF) ? 3 : 0));
        Dataset tr[3], te[3];
        for (int t = 0; t < 3; t++) {
            gen_cl_task(&tr[t], &te[t], cl_mode, t, n_train, n_test, seed + 3000ULL);
        }

        deeptm_init(&net, depth, tr[0].n_bits, h1, h2, 1, c1, c2, cout,
                    credit, topk, topk_hold, s_inv, s_hid, t_margin, occam,
                    ta_init, l2_seed, l2_div, alt_phase, wake_sleep, consolidate, seed);

        uint64_t acc_mat[3][3];
        uint64_t t0 = now_ns();
        for (int stage = 0; stage < 3; stage++) {
            train_dataset(&net, &tr[stage], epochs, &rng);
            for (int eval_t = 0; eval_t < 3; eval_t++) {
                EvalStats es = eval_dataset(&net, &te[eval_t]);
                acc_mat[stage][eval_t] = (uint64_t)es.correct * 10000ULL / (uint64_t)es.total;
            }
        }
        uint64_t train_ms = (now_ns() - t0) / 1000000ULL;
        EvalStats es_bench = eval_dataset(&net, &te[0]);
        uint64_t whash = deeptm_weight_hash(&net);

        printf("ARM=%s\n", arm);
        printf("TASK=%s\n", cl_mode == 0 ? "cl_logic" : (cl_mode == 1 ? "cl_shared" : (cl_mode == 2 ? "cl_dnf" : "cl_shared_dnf")));
        printf("DEPTH=%d\n", depth);
        printf("CREDIT=%s\n", credit == CREDIT_CF ? "cf" : (credit == CREDIT_DFA ? "dfa" : "none"));
        printf("CONSOLIDATE=%d\n", consolidate);
        printf("MODEL_BYTES=%zu\n", deeptm_bytes(&net));
        printf("A_AFTER_A_X100=%llu\n", (unsigned long long)acc_mat[0][0]);
        printf("A_AFTER_B_X100=%llu\n", (unsigned long long)acc_mat[1][0]);
        printf("B_AFTER_B_X100=%llu\n", (unsigned long long)acc_mat[1][1]);
        printf("A_AFTER_C_X100=%llu\n", (unsigned long long)acc_mat[2][0]);
        printf("B_AFTER_C_X100=%llu\n", (unsigned long long)acc_mat[2][1]);
        printf("C_AFTER_C_X100=%llu\n", (unsigned long long)acc_mat[2][2]);
        printf("AVG_FINAL_X100=%llu\n", (unsigned long long)((acc_mat[2][0] + acc_mat[2][1] + acc_mat[2][2]) / 3ULL));
        printf("FORGET_A_X100=%lld\n",  (long long)((int64_t)acc_mat[0][0] - (int64_t)acc_mat[2][0]));
        printf("TEST_SAMPLES=%d\n",     es_bench.total);
        printf("EVAL_NS=%llu\n",        (unsigned long long)es_bench.eval_ns);
        printf("TRAIN_MS=%llu\n",       (unsigned long long)train_ms);
        printf("WEIGHT_HASH=0x%016llx\n", (unsigned long long)whash);

        for (int t = 0; t < 3; t++) { dataset_free(&tr[t]); dataset_free(&te[t]); }
        deeptm_free(&net);
    }

    return 0;
}
