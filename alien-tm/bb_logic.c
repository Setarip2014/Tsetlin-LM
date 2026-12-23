/*
 * bb_logic.c — Pillar 1: Pure-Integer Relational Boolean Blackboard Lab (0 FP, 0 Backprop)
 *
 * Explores "Time Instead of Depth" in pure Tsetlin Machines:
 *   - Crisp bit-packed Relational Blackboard: uint32_t rel[R][32], uint32_t prop[U]
 *   - 64-bit existential witness patches phi(x, z, y) -> 3-op clause evaluation
 *   - 100% pure-integer Type I / Type II Tsetlin learning (int8_t TA states, xorshift64*)
 *   - Zero floating point anywhere (0 FP grep matches, 0 FP CPU instructions in objdump)
 *
 * Experiments supported (--task):
 *   1. multi_logic  : 4-predicate spatial+kinematic logic (gated Reachable, NorthOf,
 *                     NorthEastOf, HasAccess) with distractor predicates & negation.
 *                     Train N=8 depth<=2, test ID (N=8), OOD-Depth (N=12), OOD-Giant (N=28)
 *                     across K=1,2,4,8,16 ticks + dynamic fixed-point halting + Prolog export.
 *   2. e2e_reach    : End-to-end outcome-only gated reachability (ZERO intermediate labels).
 *                     Tests K=1 vs K=6 bootstrapping & discrete causal proof-tree credit trace.
 *   3. latent_rbg   : Red->Blue->Green repeating 3-hop chain (0% solvable with H=0).
 *                     Tests latent predicate invention (H = Red-Blue or Blue-Green) from
 *                     final Target(qx,qy) labels ONLY via DFA, Abduction, or Counterfactual Flip.
 *   4. latent_mod3  : Path length == 0 (mod 3) (0% solvable with H=0; must invent PathLen2).
 *   5. defeasible   : Non-monotone defeasible logic with exceptions & retraction
 *                     (Bird/Penguin/Jetpack + Room/Locked/HasKey + Agent/Dead).
 *   6. prop_ctrl    : Non-relational Propositional Blackboard control on N=8.
 *
 * Compile:
 *   gcc -std=c99 -O3 -march=native -Wall -Wextra -Werror -o bb_logic bb_logic.c
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_N        32
#define MAX_REL      8
#define MAX_PROP     4
#define MAX_F        64
#define MAX_CLAUSES  64
#define MAX_DERIVED  4
#define MAX_TICKS    16
#define MAX_WORLDS   4096

/* ---------- Pure-Integer PRNG & Timing ---------- */

static inline uint64_t xorshift64star(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline int popcnt32(uint32_t x) {
    return __builtin_popcount(x);
}

static inline int popcnt64(uint64_t x) {
    return __builtin_popcountll(x);
}

/* ---------- Bitboard World Representation ---------- */

typedef struct {
    int N;
    int n_raw_rel;
    int n_der_rel;
    int n_prop;
    /* rel[0..n_raw_rel-1] = observed input relations;
     * rel[n_raw_rel..n_raw_rel+n_der_rel-1] = derived/hidden Blackboard channels */
    uint32_t rel[MAX_REL][MAX_N];
    uint32_t prop[MAX_PROP];
    /* Ground-truth final derived relations (for eval & supervised steps) */
    uint32_t tgt_rel[MAX_DERIVED][MAX_N];
    /* Distance matrix for depth-stratified evaluation (255 = unreachable) */
    uint8_t  dist[MAX_DERIVED][MAX_N][MAX_N];
} World;

static inline uint32_t get_rel(const uint32_t rel[MAX_REL][MAX_N], int r, int x, int y) {
    return (rel[r][x] >> y) & 1U;
}

static inline void set_rel(uint32_t rel[MAX_REL][MAX_N], int r, int x, int y, uint32_t v) {
    uint32_t mask = 1U << y;
    if (v) rel[r][x] |= mask;
    else   rel[r][x] &= ~mask;
}

static inline uint32_t get_prop(const uint32_t prop[MAX_PROP], int u, int x) {
    return (prop[u] >> x) & 1U;
}

/*
 * Pack witness patch phi(x, z, y) into a single uint64_t:
 *   [0 .. n_rel-1]             : R_r(x, z)
 *   [n_rel .. 2*n_rel-1]       : R_r(z, y)
 *   [2*n_rel .. 3*n_rel-1]     : R_r(x, y)
 *   [3*n_rel .. 4*n_rel-1]     : R_r(y, x)
 *   [4*n_rel .. +n_prop]       : P_u(x)
 *   [+n_prop .. +2*n_prop]     : P_u(z)
 *   [+2*n_prop .. +3*n_prop]   : P_u(y)
 *   [+3*n_prop + 0]            : (x == z)
 *   [+3*n_prop + 1]            : (z == y)
 *   [+3*n_prop + 2]            : (x == y)
 */
static inline int feat_dim(int n_rel, int n_prop) {
    return 4 * n_rel + 3 * n_prop + 3;
}

static inline uint64_t build_phi(
    const uint32_t rel[MAX_REL][MAX_N],
    const uint32_t prop[MAX_PROP],
    int n_rel,
    int n_prop,
    int x,
    int z,
    int y
) {
    uint64_t phi = 0ULL;
    int bit = 0;
    for (int r = 0; r < n_rel; r++) {
        phi |= ((uint64_t)((rel[r][x] >> z) & 1U)) << bit++;
    }
    for (int r = 0; r < n_rel; r++) {
        phi |= ((uint64_t)((rel[r][z] >> y) & 1U)) << bit++;
    }
    for (int r = 0; r < n_rel; r++) {
        phi |= ((uint64_t)((rel[r][x] >> y) & 1U)) << bit++;
    }
    for (int r = 0; r < n_rel; r++) {
        phi |= ((uint64_t)((rel[r][y] >> x) & 1U)) << bit++;
    }
    for (int u = 0; u < n_prop; u++) {
        phi |= ((uint64_t)((prop[u] >> x) & 1U)) << bit++;
    }
    for (int u = 0; u < n_prop; u++) {
        phi |= ((uint64_t)((prop[u] >> z) & 1U)) << bit++;
    }
    for (int u = 0; u < n_prop; u++) {
        phi |= ((uint64_t)((prop[u] >> y) & 1U)) << bit++;
    }
    phi |= ((uint64_t)(x == z)) << bit++;
    phi |= ((uint64_t)(z == y)) << bit++;
    phi |= ((uint64_t)(x == y)) << bit++;
    return phi;
}

/* ---------- Pure-Integer Relational Tsetlin Channel ---------- */

typedef struct {
    int n_clauses;      /* even: [0..n_clauses/2-1] positive (+1), [n_clauses/2..n_clauses-1] veto (-1) */
    int n_feat;
    int s_shift;        /* forget/explore prob = 1 / (1 << s_shift), e.g., s_shift=3 -> s=8 */
    int thresh_T;       /* Granmo voting threshold T */
    int boost_tp;       /* 1 = boosted true positives on Type I(a) */
    int closed_world;   /* 1 = default 0 when vote < 1 (Datalog negation-as-failure) */
    int monotone;       /* 1 = B_{t+1} = B_t | f(B_t), 0 = B_{t+1} = f(B_t) */
    int8_t   ta_pos[MAX_CLAUSES][MAX_F];
    int8_t   ta_neg[MAX_CLAUSES][MAX_F];
    uint64_t inc_pos[MAX_CLAUSES];
    uint64_t inc_neg[MAX_CLAUSES];
    uint64_t valid_mask; /* bits [0..n_feat-1] */
    uint64_t allow_mask; /* optional feature mask (e.g., restrict self-leakage or hidden bits) */
} RelChannel;

static void chan_rebuild_masks(RelChannel *ch, int c) {
    uint64_t ip = 0ULL, in = 0ULL;
    for (int f = 0; f < ch->n_feat; f++) {
        if (ch->ta_pos[c][f] >= 0) ip |= (1ULL << f);
        if (ch->ta_neg[c][f] >= 0) in |= (1ULL << f);
    }
    ch->inc_pos[c] = ip & ch->allow_mask;
    ch->inc_neg[c] = in & ch->allow_mask;
}

static void chan_init(
    RelChannel *ch,
    int n_clauses,
    int n_feat,
    int s_shift,
    int thresh_T,
    int boost_tp,
    int closed_world,
    int monotone,
    uint64_t allow_mask,
    uint64_t *rng
) {
    memset(ch, 0, sizeof(*ch));
    ch->n_clauses = n_clauses;
    ch->n_feat = n_feat;
    ch->s_shift = s_shift;
    ch->thresh_T = thresh_T;
    ch->boost_tp = boost_tp;
    ch->closed_world = closed_world;
    ch->monotone = monotone;
    ch->valid_mask = (n_feat == 64) ? ~0ULL : ((1ULL << n_feat) - 1ULL);
    ch->allow_mask = allow_mask & ch->valid_mask;
    for (int c = 0; c < n_clauses; c++) {
        for (int f = 0; f < n_feat; f++) {
            /* Start just below threshold (-1 or -2) so clauses specialize rapidly via Type II */
            ch->ta_pos[c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
            ch->ta_neg[c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
        }
        chan_rebuild_masks(ch, c);
    }
}

/* Type I(a): clause c fired on matching target polarity with witness phi */
static inline void ta_type1a(RelChannel *ch, int c, uint64_t phi, uint64_t *rng) {
    uint64_t am = ch->allow_mask;
    int8_t *tp = ch->ta_pos[c];
    int8_t *tn = ch->ta_neg[c];
    uint64_t ip = ch->inc_pos[c];
    uint64_t in = ch->inc_neg[c];

    for (int f = 0; f < ch->n_feat; f++) {
        if (!((am >> f) & 1ULL)) continue;
        uint64_t b = (phi >> f) & 1ULL;
        uint64_t r = xorshift64star(rng);
        if (b) {
            /* pos literal is TRUE, neg literal is FALSE.
             * Logical Occam Drift Law (p_mem=1/4, p_fgt=1): only literals invariant on >80% of
             * positive witnesses accumulate positive drift; 50% noise & 75% unrelated props eject! */
            if ((r & 3ULL) == 0ULL) {
                if (tp[f] < 127) {
                    tp[f]++;
                    if (tp[f] == 0) ip |= (1ULL << f);
                }
            }
            if (tn[f] > -127) {
                tn[f]--;
                if (tn[f] == -1) in &= ~(1ULL << f);
            }
        } else {
            /* neg literal is TRUE, pos literal is FALSE.
             * Occam Horn-Clause rule: only reinforce tn[f] if ALREADY recruited (>= 0) by Type II. */
            if (tn[f] >= 0 && ((r & 3ULL) == 0ULL)) {
                if (tn[f] < 127) tn[f]++;
            }
            if (tp[f] > -127) {
                tp[f]--;
                if (tp[f] == -1) ip &= ~(1ULL << f);
            }
        }
    }
    ch->inc_pos[c] = ip;
    ch->inc_neg[c] = in;
}

/* Type I(b): clause c did NOT fire on matching target polarity -> input-independent weakening */
static inline void ta_type1b(RelChannel *ch, int c, uint64_t *rng) {
    uint64_t smask = (1ULL << ch->s_shift) - 1ULL;
    uint64_t am = ch->allow_mask;
    int8_t *tp = ch->ta_pos[c];
    int8_t *tn = ch->ta_neg[c];
    uint64_t ip = ch->inc_pos[c];
    uint64_t in = ch->inc_neg[c];

    for (int f = 0; f < ch->n_feat; f++) {
        if (!((am >> f) & 1ULL)) continue;
        uint64_t r = xorshift64star(rng);
        if ((r & smask) == 0ULL) {
            if (tp[f] > -127) {
                tp[f]--;
                if (tp[f] == -1) ip &= ~(1ULL << f);
            }
        }
        if (((r >> 16) & smask) == 0ULL) {
            if (tn[f] > -127) {
                tn[f]--;
                if (tn[f] == -1) in &= ~(1ULL << f);
            }
        }
    }
    ch->inc_pos[c] = ip;
    ch->inc_neg[c] = in;
}

/* Type II: clause c FALSELY fired on opposite polarity with offending witness phi */
static inline void ta_type2(RelChannel *ch, int c, uint64_t phi, uint64_t *rng) {
    (void)rng;
    uint64_t am = ch->allow_mask;
    int8_t *tp = ch->ta_pos[c];
    int8_t *tn = ch->ta_neg[c];
    uint64_t ip = ch->inc_pos[c];
    uint64_t in = ch->inc_neg[c];

    for (int f = 0; f < ch->n_feat; f++) {
        if (!((am >> f) & 1ULL)) continue;
        uint64_t b = (phi >> f) & 1ULL;
        if (!b) {
            /* pos literal is 0 -> push excluded pos literal toward INCLUDE to block this witness */
            if (tp[f] < 0) {
                tp[f]++;
                if (tp[f] == 0) ip |= (1ULL << f);
            }
        } else {
            /* neg literal is 0 -> push excluded neg literal toward INCLUDE */
            if (tn[f] < 0) {
                tn[f]++;
                if (tn[f] == 0) in |= (1ULL << f);
            }
        }
    }
    ch->inc_pos[c] = ip;
    ch->inc_neg[c] = in;
}

/* Evaluate one Relational Channel for pair (x, y) across all witnesses z in [0..N-1].
 * Returns vote = pos_fires - neg_fires, and records firing flags & a deterministic witness z* per clause. */
static inline int eval_channel_pair(
    const RelChannel *ch,
    const uint32_t rel[MAX_REL][MAX_N],
    const uint32_t prop[MAX_PROP],
    int n_rel,
    int n_prop,
    int N,
    int x,
    int y,
    uint8_t  fired_out[MAX_CLAUSES],
    uint8_t  wit_z_out[MAX_CLAUSES],
    uint64_t wit_phi_out[MAX_CLAUSES],
    uint64_t *rng_for_wit /* NULL during deterministic eval */
) {
    int nc = ch->n_clauses;
    int half = nc >> 1;
    uint64_t phis[MAX_N];
    for (int z = 0; z < N; z++) {
        phis[z] = build_phi(rel, prop, n_rel, n_prop, x, z, y);
    }

    int vote = 0;
    for (int c = 0; c < nc; c++) {
        uint64_t ip = ch->inc_pos[c];
        uint64_t in = ch->inc_neg[c];
        /* Require at least 1 included literal in closed-world mode to prevent blank-clause flood?
         * No: standard TM allows empty clauses during early training and Type II specializes them!
         * Except for veto clauses when closed_world==1: an empty veto clause would kill everything,
         * wait - if y=1 gets Type II on firing veto clauses, empty veto clauses also specialize cleanly! */
        int hit = 0;
        int chosen_z = 0;
        uint64_t chosen_phi = 0ULL;
        if (rng_for_wit == NULL) {
            for (int z = 0; z < N; z++) {
                uint64_t p = phis[z];
                if ((((~p) & ip) | (p & in)) == 0ULL) {
                    hit = 1;
                    chosen_z = z;
                    chosen_phi = p;
                    break;
                }
            }
        } else {
            /* Reservoir sample uniformly among all firing witnesses z so Type I/II never biases toward z=0 */
            int cnt = 0;
            for (int z = 0; z < N; z++) {
                uint64_t p = phis[z];
                if ((((~p) & ip) | (p & in)) == 0ULL) {
                    cnt++;
                    if (cnt == 1 || (xorshift64star(rng_for_wit) % (uint64_t)cnt) == 0ULL) {
                        hit = 1;
                        chosen_z = z;
                        chosen_phi = p;
                    }
                }
            }
        }
        if (fired_out)   fired_out[c] = (uint8_t)hit;
        if (wit_z_out)   wit_z_out[c] = (uint8_t)chosen_z;
        if (wit_phi_out) wit_phi_out[c] = chosen_phi;
        if (hit) {
            vote += (c < half) ? 1 : -1;
        }
    }
    return vote;
}

/* Apply pure-integer Granmo Tsetlin update to one channel at pair (x, y) with target y_tgt in {0,1} */
static void update_channel_pair(
    RelChannel *ch,
    const uint32_t rel[MAX_REL][MAX_N],
    const uint32_t prop[MAX_PROP],
    int n_rel,
    int n_prop,
    int N,
    int x,
    int y,
    int y_tgt,
    uint64_t *rng
) {
    uint8_t  fired[MAX_CLAUSES];
    uint8_t  wit_z[MAX_CLAUSES];
    uint64_t wit_phi[MAX_CLAUSES];
    int vote = eval_channel_pair(ch, rel, prop, n_rel, n_prop, N, x, y, fired, wit_z, wit_phi, rng);

    int T = ch->thresh_T;
    int vc = vote;
    if (vc >  T) vc =  T;
    if (vc < -T) vc = -T;

    int num = y_tgt ? (T - vc) : (T + vc);
    int den = 2 * T;
    if (num <= 0) return;

    int nc = ch->n_clauses;
    int half = nc >> 1;
    for (int c = 0; c < nc; c++) {
        if ((int)(xorshift64star(rng) % (uint64_t)den) >= num) continue;
        int is_pos = (c < half);
        if (y_tgt == 1) {
            if (is_pos) {
                if (fired[c]) ta_type1a(ch, c, wit_phi[c], rng);
                else          ta_type1b(ch, c, rng);
            } else {
                if (fired[c]) ta_type2(ch, c, wit_phi[c], rng);
            }
        } else {
            if (is_pos) {
                if (fired[c]) ta_type2(ch, c, wit_phi[c], rng);
            } else {
                if (fired[c]) ta_type1a(ch, c, wit_phi[c], rng);
                else          ta_type1b(ch, c, rng);
            }
        }
    }
}

/* ---------- Multi-Tick Relational Blackboard Engine ---------- */

typedef struct {
    int n_raw_rel;
    int n_der_rel;
    int n_rel;      /* n_raw_rel + n_der_rel */
    int n_prop;
    int n_feat;
    RelChannel ch[MAX_DERIVED];
} BlackboardModel;

/* Run K ticks of the Blackboard (or halt early on fixed point if halt_fp==1).
 * Optionally records tick-by-tick states hist_rel[0..K] and causal birth/witness tables. */
typedef struct {
    uint32_t hist_rel[MAX_TICKS + 1][MAX_REL][MAX_N];
    uint8_t  birth_tick[MAX_DERIVED][MAX_N][MAX_N];  /* 0 = never born, 1..K = first tick turned 1 */
    uint8_t  birth_wit[MAX_DERIVED][MAX_N][MAX_N];   /* witness z that turned it 1 */
    int      ticks_run;
    int      halted_fp;
} RolloutTrace;

static void blackboard_run(
    const BlackboardModel *m,
    const World *w,
    int max_ticks,
    int halt_fp,
    uint32_t out_rel[MAX_REL][MAX_N],
    RolloutTrace *tr /* optional NULL for fast inference */
) {
    uint32_t cur[MAX_REL][MAX_N];
    uint32_t nxt[MAX_REL][MAX_N];
    memset(cur, 0, sizeof(cur));
    for (int r = 0; r < m->n_raw_rel; r++) {
        memcpy(cur[r], w->rel[r], (size_t)w->N * sizeof(uint32_t));
    }
    if (tr) {
        memset(tr->birth_tick, 0, sizeof(tr->birth_tick));
        memset(tr->birth_wit, 0, sizeof(tr->birth_wit));
        memcpy(tr->hist_rel[0], cur, sizeof(cur));
        tr->ticks_run = 0;
        tr->halted_fp = 0;
    }

    int N = w->N;
    int ticks_done = 0;
    int fp = 0;

    for (int t = 1; t <= max_ticks; t++) {
        memcpy(nxt, cur, sizeof(cur));
        int changed = 0;
        for (int d = 0; d < m->n_der_rel; d++) {
            int r_idx = m->n_raw_rel + d;
            const RelChannel *ch = &m->ch[d];
            int thresh = ch->closed_world ? 1 : 0;
            for (int x = 0; x < N; x++) {
                uint32_t row_new = ch->monotone ? cur[r_idx][x] : 0U;
                for (int y = 0; y < N; y++) {
                    if (ch->monotone && ((cur[r_idx][x] >> y) & 1U)) continue;
                    uint8_t fired[MAX_CLAUSES];
                    uint8_t wz[MAX_CLAUSES];
                    int vote = eval_channel_pair(ch, cur, w->prop, m->n_rel, m->n_prop, N, x, y,
                                                 tr ? fired : NULL, tr ? wz : NULL, NULL, NULL);
                    if (vote >= thresh) {
                        row_new |= (1U << y);
                        if (tr && !((cur[r_idx][x] >> y) & 1U)) {
                            tr->birth_tick[d][x][y] = (uint8_t)t;
                            int half = ch->n_clauses >> 1;
                            uint8_t best_z = (uint8_t)x;
                            for (int c = 0; c < half; c++) {
                                if (fired[c]) { best_z = wz[c]; break; }
                            }
                            tr->birth_wit[d][x][y] = best_z;
                        }
                    }
                }
                if (row_new != cur[r_idx][x]) changed = 1;
                nxt[r_idx][x] = row_new;
            }
        }
        memcpy(cur, nxt, sizeof(cur));
        ticks_done = t;
        if (tr) memcpy(tr->hist_rel[t], cur, sizeof(cur));
        if (!changed) {
            fp = 1;
            if (halt_fp) break;
        }
    }
    memcpy(out_rel, cur, sizeof(cur));
    if (tr) {
        tr->ticks_run = ticks_done;
        tr->halted_fp = fp;
    }
}

/* ---------- Weight Hash for Bit-Exact Determinism ---------- */

static uint64_t hash_bytes_fnv1a(uint64_t h, const uint8_t *buf, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)buf[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t model_weight_hash(const BlackboardModel *m) {
    uint64_t h = 14695981039346656037ULL;
    for (int d = 0; d < m->n_der_rel; d++) {
        const RelChannel *ch = &m->ch[d];
        for (int c = 0; c < ch->n_clauses; c++) {
            h = hash_bytes_fnv1a(h, (const uint8_t *)ch->ta_pos[c], (size_t)ch->n_feat);
            h = hash_bytes_fnv1a(h, (const uint8_t *)ch->ta_neg[c], (size_t)ch->n_feat);
        }
    }
    return h;
}

static size_t model_learned_bytes(const BlackboardModel *m) {
    size_t tot = 0;
    for (int d = 0; d < m->n_der_rel; d++) {
        tot += (size_t)m->ch[d].n_clauses * (size_t)m->ch[d].n_feat * 2ULL;
    }
    return tot;
}

/* ---------- Human-Readable Symbolic Prolog Rule Decompiler ---------- */

static void format_feat_name(int f, int n_rel, int n_prop,
                             const char **rel_names, const char **prop_names,
                             char *buf, size_t bsz) {
    if (f < n_rel) {
        snprintf(buf, bsz, "%s(x,z)", rel_names[f]);
    } else if (f < 2 * n_rel) {
        snprintf(buf, bsz, "%s(z,y)", rel_names[f - n_rel]);
    } else if (f < 3 * n_rel) {
        snprintf(buf, bsz, "%s(x,y)", rel_names[f - 2 * n_rel]);
    } else if (f < 4 * n_rel) {
        snprintf(buf, bsz, "%s(y,x)", rel_names[f - 3 * n_rel]);
    } else if (f < 4 * n_rel + n_prop) {
        snprintf(buf, bsz, "%s(x)", prop_names[f - 4 * n_rel]);
    } else if (f < 4 * n_rel + 2 * n_prop) {
        snprintf(buf, bsz, "%s(z)", prop_names[f - 4 * n_rel - n_prop]);
    } else if (f < 4 * n_rel + 3 * n_prop) {
        snprintf(buf, bsz, "%s(y)", prop_names[f - 4 * n_rel - 2 * n_prop]);
    } else {
        int e = f - (4 * n_rel + 3 * n_prop);
        snprintf(buf, bsz, "%s", e == 0 ? "(x==z)" : (e == 1 ? "(z==y)" : "(x==y)"));
    }
}

static void decompile_channel_rules(
    const RelChannel *ch,
    const char *head_name,
    int n_rel,
    int n_prop,
    const char **rel_names,
    const char **prop_names
) {
    int half = ch->n_clauses >> 1;
    printf("DECOMPILED_HEAD=%s\n", head_name);
    /* Deduplicate identical positive / veto rules and count multiplicity */
    uint64_t seen_p[MAX_CLAUSES], seen_n[MAX_CLAUSES];
    int seen_pol[MAX_CLAUSES], seen_cnt[MAX_CLAUSES];
    int n_seen = 0;

    for (int c = 0; c < ch->n_clauses; c++) {
        uint64_t ip = ch->inc_pos[c];
        uint64_t in = ch->inc_neg[c];
        if ((ip & in) != 0ULL) continue; /* self-contradictory dead clause */
        if (ip == 0ULL && in == 0ULL) continue; /* empty bias */
        int pol = (c < half) ? 1 : -1;
        int found = -1;
        for (int s = 0; s < n_seen; s++) {
            if (seen_p[s] == ip && seen_n[s] == in && seen_pol[s] == pol) {
                found = s;
                break;
            }
        }
        if (found >= 0) {
            seen_cnt[found]++;
        } else {
            seen_p[n_seen] = ip;
            seen_n[n_seen] = in;
            seen_pol[n_seen] = pol;
            seen_cnt[n_seen] = 1;
            n_seen++;
        }
    }

    /* Sort by multiplicity descending */
    for (int i = 0; i < n_seen; i++) {
        for (int j = i + 1; j < n_seen; j++) {
            if (seen_cnt[j] > seen_cnt[i]) {
                uint64_t tp = seen_p[i]; seen_p[i] = seen_p[j]; seen_p[j] = tp;
                uint64_t tn = seen_n[i]; seen_n[i] = seen_n[j]; seen_n[j] = tn;
                int tpol = seen_pol[i]; seen_pol[i] = seen_pol[j]; seen_pol[j] = tpol;
                int tcnt = seen_cnt[i]; seen_cnt[i] = seen_cnt[j]; seen_cnt[j] = tcnt;
            }
        }
    }

    int printed = 0;
    for (int s = 0; s < n_seen && printed < 8; s++) {
        printf("  RULE[%s x%d] %s(x,y) :- ",
               seen_pol[s] > 0 ? "ASSERT" : "VETO",
               seen_cnt[s], head_name);
        int first = 1;
        char fname[64];
        for (int f = 0; f < ch->n_feat; f++) {
            if ((seen_p[s] >> f) & 1ULL) {
                format_feat_name(f, n_rel, n_prop, rel_names, prop_names, fname, sizeof(fname));
                printf("%s%s", first ? "" : " AND ", fname);
                first = 0;
            }
            if ((seen_n[s] >> f) & 1ULL) {
                format_feat_name(f, n_rel, n_prop, rel_names, prop_names, fname, sizeof(fname));
                printf("%sNOT %s", first ? "" : " AND ", fname);
                first = 0;
            }
        }
        printf(".\n");
        printed++;
    }
}

/* ---------- Synthetic World Generators (Shortcut-Proof!) ---------- */

/* Compute shortest path distances in a directed graph with optional node mask (Alive) */
static void compute_bfs_dist(const uint32_t adj[MAX_N], uint32_t node_mask, int N, uint8_t dist[MAX_N][MAX_N]) {
    for (int s = 0; s < N; s++) {
        for (int t = 0; t < N; t++) dist[s][t] = 255U;
        if (!((node_mask >> s) & 1U)) continue;
        int q[MAX_N], qh = 0, qt = 0;
        uint32_t vis = 0U;
        /* Direct edges from s */
        uint32_t row = adj[s] & node_mask;
        for (int v = 0; v < N; v++) {
            if ((row >> v) & 1U) {
                dist[s][v] = 1U;
                vis |= (1U << v);
                q[qt++] = v;
            }
        }
        while (qh < qt) {
            int u = q[qh++];
            uint8_t du = dist[s][u];
            uint32_t r2 = adj[u] & node_mask & (~vis);
            for (int v = 0; v < N; v++) {
                if ((r2 >> v) & 1U) {
                    dist[s][v] = (uint8_t)(du + 1U);
                    vis |= (1U << v);
                    q[qt++] = v;
                }
            }
        }
    }
}

/*
 * Task 1.1 World: Multi-Predicate Spatial & Kinematic Logic
 *   Raw Rel 0: DoorOpen(x,y)  (directed edges)
 *   Raw Rel 1: North(x,y)     (DAG chain edges)
 *   Raw Rel 2: East(x,y)      (DAG chain edges)
 *   Raw Rel 3: Carries(x,y)   (entity x carries item y)
 *   Raw Prop 0: Alive(x)      (~75% alive, 25% blocked/dead — gates Reachable!)
 *   Raw Prop 1: Distractor(x) (50% pure noise!)
 *
 *   Derived 0 (rel 4): Reachable(x,y)   = path via DoorOpen where ALL nodes on path (incl. x,y) are Alive
 *   Derived 1 (rel 5): NorthOf(x,y)     = transitive closure of North
 *   Derived 2 (rel 6): NorthEastOf(x,y) = ∃z: NorthOf(x,z) ∧ East*(z,y) [NorthOf composed with East+]
 *   Derived 3 (rel 7): HasAccess(x,y)   = ∃z: Reachable(x,z) ∧ Carries(z,y)
 */
static void gen_world_multi_logic(World *w, int N, int max_chain_len, uint64_t *rng) {
    memset(w, 0, sizeof(*w));
    w->N = N;
    w->n_raw_rel = 4;
    w->n_der_rel = 4;
    w->n_prop = 2;

    /* Alive (~75% alive) + Distractor (50%) */
    uint32_t alive = 0U, dist_p = 0U;
    for (int i = 0; i < N; i++) {
        if ((xorshift64star(rng) & 3ULL) != 0ULL) alive |= (1U << i);
        if (xorshift64star(rng) & 1ULL)           dist_p |= (1U << i);
    }
    /* Guarantee at least 3 alive nodes */
    for (int i = 0; i < 3 && i < N; i++) alive |= (1U << i);
    w->prop[0] = alive;
    w->prop[1] = dist_p;

    /* Generate random permutation so node IDs give ZERO ordering shortcut! */
    int perm[MAX_N];
    for (int i = 0; i < N; i++) perm[i] = i;
    for (int i = N - 1; i > 0; i--) {
        int j = (int)(xorshift64star(rng) % (uint64_t)(i + 1));
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }

    /* Rel 0: DoorOpen — build 1-2 long paths + sparse edges (keep density controlled so ~35-55% pairs reachable) */
    int n_paths = (N >= 16) ? 2 : 1;
    int pos = 0;
    for (int p = 0; p < n_paths && pos + 1 < N; p++) {
        int plen = max_chain_len;
        if (pos + plen >= N) plen = N - pos - 1;
        for (int k = 0; k < plen; k++) {
            set_rel(w->rel, 0, perm[pos + k], perm[pos + k + 1], 1U);
        }
        pos += plen + 1;
    }
    /* Add a few sparse random edges (prob ~ 1/N) without making everything 1-hop */
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            if (i == j) continue;
            if ((xorshift64star(rng) % (uint64_t)(N * 2)) == 0ULL) {
                set_rel(w->rel, 0, perm[i], perm[j], 1U);
            }
        }
    }

    /* Rel 1 (North) & Rel 2 (East): random permutations into DAG chains of length <= max_chain_len */
    for (int r = 1; r <= 2; r++) {
        for (int i = N - 1; i > 0; i--) {
            int j = (int)(xorshift64star(rng) % (uint64_t)(i + 1));
            int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        int cur = 0;
        while (cur + 1 < N) {
            int clen = 1 + (int)(xorshift64star(rng) % (uint64_t)max_chain_len);
            if (cur + clen >= N) clen = N - cur - 1;
            for (int k = 0; k < clen; k++) {
                set_rel(w->rel, r, perm[cur + k], perm[cur + k + 1], 1U);
            }
            cur += clen + 1;
        }
    }

    /* Rel 3: Carries(x,y) — sparse (~1-2 items per world) */
    int n_car = (N >= 16) ? 5 : 2;
    for (int k = 0; k < n_car; k++) {
        int a = (int)(xorshift64star(rng) % (uint64_t)N);
        int b = (int)(xorshift64star(rng) % (uint64_t)N);
        if (a != b) set_rel(w->rel, 3, a, b, 1U);
    }

    /* Ground-truth Derived 0: Reachable(x,y) gated by Alive */
    compute_bfs_dist(w->rel[0], alive, N, w->dist[0]);
    for (int x = 0; x < N; x++) {
        uint32_t row = 0U;
        for (int y = 0; y < N; y++) {
            if (w->dist[0][x][y] < 255U) row |= (1U << y);
        }
        w->tgt_rel[0][x] = row;
    }

    /* Ground-truth Derived 1: NorthOf(x,y) = North+ */
    uint32_t all_m = (N == 32) ? ~0U : ((1U << N) - 1U);
    compute_bfs_dist(w->rel[1], all_m, N, w->dist[1]);
    for (int x = 0; x < N; x++) {
        uint32_t row = 0U;
        for (int y = 0; y < N; y++) {
            if (w->dist[1][x][y] < 255U) row |= (1U << y);
        }
        w->tgt_rel[1][x] = row;
    }

    /* Ground-truth Derived 2: NorthEastOf(x,y) = ∃z: NorthOf(x,z) ∧ East+(z,y) */
    uint8_t east_dist[MAX_N][MAX_N];
    compute_bfs_dist(w->rel[2], all_m, N, east_dist);
    for (int x = 0; x < N; x++) {
        uint32_t row = 0U;
        for (int y = 0; y < N; y++) {
            uint8_t best = 255U;
            for (int z = 0; z < N; z++) {
                if (w->dist[1][x][z] < 255U && east_dist[z][y] < 255U) {
                    int dsum = (int)w->dist[1][x][z] + (int)east_dist[z][y];
                    if (dsum < (int)best) best = (uint8_t)dsum;
                }
            }
            w->dist[2][x][y] = best;
            if (best < 255U) row |= (1U << y);
        }
        w->tgt_rel[2][x] = row;
    }

    /* Ground-truth Derived 3: HasAccess(x,y) = ∃z: Reachable(x,z) ∧ Carries(z,y) */
    for (int x = 0; x < N; x++) {
        uint32_t row = 0U;
        for (int y = 0; y < N; y++) {
            uint8_t best = 255U;
            for (int z = 0; z < N; z++) {
                if (w->dist[0][x][z] < 255U && get_rel(w->rel, 3, z, y)) {
                    int dsum = (int)w->dist[0][x][z] + 1;
                    if (dsum < (int)best) best = (uint8_t)dsum;
                }
            }
            w->dist[3][x][y] = best;
            if (best < 255U) row |= (1U << y);
        }
        w->tgt_rel[3][x] = row;
    }
}

/*
 * Task 1.2 World: End-to-End Reachability (with Alive gate + Distractor Edge!)
 *   Raw Rel 0: Edge(x,y)
 *   Raw Rel 1: NoiseEdge(x,y) (distractor!)
 *   Raw Prop 0: Open(x) (85% open)
 *   Derived 0 (rel 2): Reach(x,y) = path via Edge through Open nodes
 */
static void gen_world_e2e_reach(World *w, int N, int max_chain_len, uint64_t *rng) {
    memset(w, 0, sizeof(*w));
    w->N = N;
    w->n_raw_rel = 2;
    w->n_der_rel = 1;
    w->n_prop = 1;

    uint32_t open_m = 0U;
    for (int i = 0; i < N; i++) {
        if ((xorshift64star(rng) % 6ULL) != 0ULL) open_m |= (1U << i);
    }
    w->prop[0] = open_m;

    int perm[MAX_N];
    for (int i = 0; i < N; i++) perm[i] = i;
    for (int i = N - 1; i > 0; i--) {
        int j = (int)(xorshift64star(rng) % (uint64_t)(i + 1));
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }
    /* Make chain nodes mostly open so deep paths exist */
    int cur = 0;
    while (cur + 1 < N) {
        int clen = 2 + (int)(xorshift64star(rng) % (uint64_t)max_chain_len);
        if (cur + clen >= N) clen = N - cur - 1;
        for (int k = 0; k < clen; k++) {
            set_rel(w->rel, 0, perm[cur + k], perm[cur + k + 1], 1U);
        }
        cur += clen + 1;
    }
    /* Sparse noise edges on Rel 1 */
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            if (i != j && (xorshift64star(rng) % (uint64_t)N) == 0ULL) {
                set_rel(w->rel, 1, i, j, 1U);
            }
        }
    }

    compute_bfs_dist(w->rel[0], open_m, N, w->dist[0]);
    for (int x = 0; x < N; x++) {
        uint32_t row = 0U;
        for (int y = 0; y < N; y++) {
            if (w->dist[0][x][y] < 255U) row |= (1U << y);
        }
        w->tgt_rel[0][x] = row;
    }
}

/*
 * Task 1.3A World: Latent Red-Blue-Green 3-Hop Repeating Chain (R-B-G)+
 *   Raw Rel 0: Red(x,y)
 *   Raw Rel 1: Blue(x,y)
 *   Raw Rel 2: Green(x,y)
 *   Derived 0 (rel 3): Target RBG+(x,y) — 1 iff ∃ path matching (Red Blue Green)+
 *   Derived 1..H (rel 4..): UNSUPERVISED hidden scratchpad channels!
 *
 *   Shortcut-proof negatives: include adversarial 3-hop distractor chains (R-R-G, R-B-B, B-R-G, R-B)!
 */
static void gen_world_latent_rbg(World *w, int N, int max_cycles, int n_hidden, uint64_t *rng) {
    memset(w, 0, sizeof(*w));
    w->N = N;
    w->n_raw_rel = 3;
    w->n_der_rel = 1 + n_hidden;
    w->n_prop = 0;

    int perm[MAX_N];
    for (int i = 0; i < N; i++) perm[i] = i;
    for (int i = N - 1; i > 0; i--) {
        int j = (int)(xorshift64star(rng) % (uint64_t)(i + 1));
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }

    /* Plant 1-2 valid (R-B-G)^c chains */
    int pos = 0;
    int cyc = 1 + (int)(xorshift64star(rng) % (uint64_t)max_cycles);
    int edges_need = cyc * 3;
    if (edges_need >= N) edges_need = ((N - 1) / 3) * 3;
    for (int k = 0; k < edges_need; k++) {
        set_rel(w->rel, k % 3, perm[pos + k], perm[pos + k + 1], 1U);
    }
    pos += edges_need + 1;

    /* Plant adversarial broken chains (R-R-G, B-B-G, R-G, G-B-R) so EVERY node has Red-out & Green-in!
     * This makes 1-tick shortcuts like "Red(x,z)" or "Green(z,y)" mathematically ~50% chance! */
    for (int i = 0; i < N; i++) {
        int u = perm[i];
        /* Ensure almost every node has a distractor Red edge (not creating trivial R-B-G unless real) */
        if (w->rel[0][u] == 0U) {
            int v = perm[(i + 1 + (int)(xorshift64star(rng) % (uint64_t)(N - 1))) % N];
            if (v != u) set_rel(w->rel, 0, u, v, 1U);
        }
        /* Ensure almost every node has an incoming Green edge */
        int has_gin = 0;
        for (int p = 0; p < N; p++) if (get_rel(w->rel, 2, p, u)) { has_gin = 1; break; }
        if (!has_gin) {
            int src = perm[(i + 2 + (int)(xorshift64star(rng) % (uint64_t)(N - 1))) % N];
            if (src != u) set_rel(w->rel, 2, src, u, 1U);
        }
        /* Add sparse Blue edges (~1 per 2 nodes) */
        if ((xorshift64star(rng) & 1ULL) == 0ULL && w->rel[1][u] == 0U) {
            int v = perm[(i + 1 + (int)(xorshift64star(rng) % (uint64_t)(N - 1))) % N];
            if (v != u) set_rel(w->rel, 1, u, v, 1U);
        }
    }

    /* Exact ground truth via 3-phase automaton BFS: phase 0 -> R -> 1 -> B -> 2 -> G -> 0 (target!) */
    for (int s = 0; s < N; s++) {
        for (int t = 0; t < N; t++) w->dist[0][s][t] = 255U;
        uint8_t dph[MAX_N][3];
        memset(dph, 255, sizeof(dph));
        int qn[MAX_N * 3], qp[MAX_N * 3], qh = 0, qt = 0;
        /* Start at (s, phase=0) with dist 0, but only mark tgt when returning to phase 0 with dist >= 3 */
        uint32_t r0 = w->rel[0][s];
        for (int v = 0; v < N; v++) {
            if ((r0 >> v) & 1U) {
                dph[v][1] = 1U;
                qn[qt] = v; qp[qt] = 1; qt++;
            }
        }
        while (qh < qt) {
            int u = qn[qh], ph = qp[qh]; qh++;
            uint8_t du = dph[u][ph];
            int nxt_ph = (ph + 1) % 3;
            uint32_t row = w->rel[ph][u];
            for (int v = 0; v < N; v++) {
                if ((row >> v) & 1U) {
                    if (dph[v][nxt_ph] == 255U) {
                        dph[v][nxt_ph] = (uint8_t)(du + 1U);
                        qn[qt] = v; qp[qt] = nxt_ph; qt++;
                    }
                }
            }
        }
        uint32_t trow = 0U;
        for (int t = 0; t < N; t++) {
            if (dph[t][0] < 255U) {
                w->dist[0][s][t] = dph[t][0];
                trow |= (1U << t);
            }
        }
        w->tgt_rel[0][s] = trow;
    }
}

/*
 * Task 1.3B World: Latent Mod-3 Path Length (Path of length 3, 6, 9, ...)
 *   Raw Rel 0: Edge(x,y)
 *   Derived 0 (rel 1): Target Mod3_0(x,y) — 1 iff ∃ directed path of length == 0 (mod 3), L >= 3
 *   Derived 1..H (rel 2..): UNSUPERVISED hidden scratchpad channels!
 */
static void gen_world_latent_mod3(World *w, int N, int max_len, int n_hidden, uint64_t *rng) {
    memset(w, 0, sizeof(*w));
    w->N = N;
    w->n_raw_rel = 1;
    w->n_der_rel = 1 + n_hidden;
    w->n_prop = 0;

    int perm[MAX_N];
    for (int i = 0; i < N; i++) perm[i] = i;
    for (int i = N - 1; i > 0; i--) {
        int j = (int)(xorshift64star(rng) % (uint64_t)(i + 1));
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }

    int cur = 0;
    while (cur + 1 < N) {
        int clen = 3 + (int)(xorshift64star(rng) % (uint64_t)(max_len >= 3 ? (max_len - 2) : 1));
        if (cur + clen >= N) clen = N - cur - 1;
        for (int k = 0; k < clen; k++) {
            set_rel(w->rel, 0, perm[cur + k], perm[cur + k + 1], 1U);
        }
        cur += clen + 1;
    }
    /* Add a few DAG-respecting forward chords so graphs aren't pure lines */
    for (int i = 0; i < N; i++) {
        for (int j = i + 1; j < N; j++) {
            if ((xorshift64star(rng) % (uint64_t)(N * 3)) == 0ULL) {
                set_rel(w->rel, 0, perm[i], perm[j], 1U);
            }
        }
    }

    for (int s = 0; s < N; s++) {
        for (int t = 0; t < N; t++) w->dist[0][s][t] = 255U;
        uint8_t dph[MAX_N][3];
        memset(dph, 255, sizeof(dph));
        int qn[MAX_N * 3], qp[MAX_N * 3], qh = 0, qt = 0;
        uint32_t r0 = w->rel[0][s];
        for (int v = 0; v < N; v++) {
            if ((r0 >> v) & 1U) {
                dph[v][1] = 1U;
                qn[qt] = v; qp[qt] = 1; qt++;
            }
        }
        while (qh < qt) {
            int u = qn[qh], ph = qp[qh]; qh++;
            uint8_t du = dph[u][ph];
            int nxt_ph = (ph + 1) % 3;
            uint32_t row = w->rel[0][u];
            for (int v = 0; v < N; v++) {
                if ((row >> v) & 1U) {
                    if (dph[v][nxt_ph] == 255U) {
                        dph[v][nxt_ph] = (uint8_t)(du + 1U);
                        qn[qt] = v; qp[qt] = nxt_ph; qt++;
                    }
                }
            }
        }
        uint32_t trow = 0U;
        for (int t = 0; t < N; t++) {
            if (dph[t][0] < 255U) {
                w->dist[0][s][t] = dph[t][0];
                trow |= (1U << t);
            }
        }
        w->tgt_rel[0][s] = trow;
    }
}

/*
 * Task 1.4 World: Non-Monotone Defeasible Logic with Exceptions + Retraction
 *   Raw Rel 0: Door(x,y)       (adjacent rooms/nodes)
 *   Raw Rel 1: Locked(x,y)     (exception: door x->y is locked!)
 *   Raw Rel 2: KeyFor(x,y)     (override of exception: x holds key for door to y!)
 *   Raw Prop 0: Agent(x)       (is an active agent)
 *   Raw Prop 1: Dead(x)        (exception: agent is dead -> cannot move!)
 *   Raw Prop 2: Shielded(x)    (override: shielded -> survives hazard!)
 *   Raw Prop 3: Hazard(x)      (room hazard blocks non-shielded agents!)
 *
 *   Derived 0 (rel 3): Passable(x,y) = Door(x,y) ∧ (¬Locked(x,y) ∨ KeyFor(x,y)) ∧ ¬Dead(x) ∧ (¬Hazard(y) ∨ Shielded(x))
 *   Derived 1 (rel 4): CanReachDef(x,y) = transitive closure of Passable(x,y) [with dynamic retraction test!]
 */
static void gen_world_defeasible(World *w, int N, uint64_t *rng) {
    memset(w, 0, sizeof(*w));
    w->N = N;
    w->n_raw_rel = 3;
    w->n_der_rel = 2;
    w->n_prop = 4;

    uint32_t agent = 0U, dead = 0U, shield = 0U, hazard = 0U;
    for (int i = 0; i < N; i++) {
        agent |= (1U << i);
        if ((xorshift64star(rng) % 5ULL) == 0ULL) dead   |= (1U << i);
        if ((xorshift64star(rng) % 3ULL) == 0ULL) shield |= (1U << i);
        if ((xorshift64star(rng) % 4ULL) == 0ULL) hazard |= (1U << i);
    }
    w->prop[0] = agent;
    w->prop[1] = dead;
    w->prop[2] = shield;
    w->prop[3] = hazard;

    int perm[MAX_N];
    for (int i = 0; i < N; i++) perm[i] = i;
    for (int i = N - 1; i > 0; i--) {
        int j = (int)(xorshift64star(rng) % (uint64_t)(i + 1));
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }

    for (int k = 0; k + 1 < N; k++) {
        int u = perm[k], v = perm[k + 1];
        set_rel(w->rel, 0, u, v, 1U);
        if ((xorshift64star(rng) % 3ULL) == 0ULL) {
            set_rel(w->rel, 1, u, v, 1U); /* Locked */
            if ((xorshift64star(rng) & 1ULL) == 0ULL) {
                set_rel(w->rel, 2, u, v, 1U); /* KeyFor override */
            }
        }
    }
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            if (i != j && (xorshift64star(rng) % (uint64_t)(N * 2)) == 0ULL) {
                set_rel(w->rel, 0, i, j, 1U);
                if ((xorshift64star(rng) % 3ULL) == 0ULL) {
                    set_rel(w->rel, 1, i, j, 1U);
                    if ((xorshift64star(rng) & 1ULL) == 0ULL) set_rel(w->rel, 2, i, j, 1U);
                }
            }
        }
    }

    /* Ground-truth Passable(x,y) & transitive CanReachDef(x,y) */
    for (int x = 0; x < N; x++) {
        uint32_t prow = 0U;
        for (int y = 0; y < N; y++) {
            int door = (int)get_rel(w->rel, 0, x, y);
            int lock = (int)get_rel(w->rel, 1, x, y);
            int key  = (int)get_rel(w->rel, 2, x, y);
            int dx   = (int)get_prop(w->prop, 1, x);
            int sx   = (int)get_prop(w->prop, 2, x);
            int hy   = (int)get_prop(w->prop, 3, y);
            int ok = door && (!lock || key) && (!dx) && (!hy || sx);
            if (ok) prow |= (1U << y);
            w->dist[0][x][y] = ok ? 1U : 255U;
        }
        w->tgt_rel[0][x] = prow;
    }
    uint32_t all_m = (N == 32) ? ~0U : ((1U << N) - 1U);
    compute_bfs_dist(w->tgt_rel[0], all_m, N, w->dist[1]);
    for (int x = 0; x < N; x++) {
        uint32_t rrow = 0U;
        for (int y = 0; y < N; y++) {
            if (w->dist[1][x][y] < 255U) rrow |= (1U << y);
        }
        w->tgt_rel[1][x] = rrow;
    }
}

/* ---------- Balanced Evaluation Helper (Strict 50/50 Pos/Neg + Depth Breakdown!) ---------- */

typedef struct {
    uint64_t tp, tn, fp, fn;
    uint64_t pos_by_d[16], hit_by_d[16];
    uint64_t ticks_sum;
    uint64_t fp_halts;
    uint64_t n_worlds;
    uint64_t eval_ns;
} EvalMetrics;

static void eval_model_on_worlds(
    const BlackboardModel *m,
    const World *worlds,
    int n_worlds,
    int d_ch,
    int max_ticks,
    int halt_fp,
    EvalMetrics *em
) {
    memset(em, 0, sizeof(*em));
    em->n_worlds = (uint64_t)n_worlds;
    int r_idx = m->n_raw_rel + d_ch;
    uint64_t t0 = now_ns();
    for (int wi = 0; wi < n_worlds; wi++) {
        const World *w = &worlds[wi];
        uint32_t out_rel[MAX_REL][MAX_N];
        RolloutTrace tr;
        blackboard_run(m, w, max_ticks, halt_fp, out_rel, &tr);
        em->ticks_sum += (uint64_t)tr.ticks_run;
        if (tr.halted_fp) em->fp_halts++;
        int N = w->N;
        for (int x = 0; x < N; x++) {
            uint32_t pred_row = out_rel[r_idx][x];
            uint32_t tgt_row  = w->tgt_rel[d_ch][x];
            for (int y = 0; y < N; y++) {
                if (x == y) continue;
                int p = (int)((pred_row >> y) & 1U);
                int t = (int)((tgt_row  >> y) & 1U);
                if (t) {
                    if (p) em->tp++; else em->fn++;
                    uint8_t dd = w->dist[d_ch][x][y];
                    if (dd < 16U) {
                        em->pos_by_d[dd]++;
                        if (p) em->hit_by_d[dd]++;
                    }
                } else {
                    if (p) em->fp++; else em->tn++;
                }
            }
        }
    }
    em->eval_ns = now_ns() - t0;
}

/* Compute balanced accuracy in basis points (0..10000): 5000*(TP/(TP+FN) + TN/(TN+FP)) */
static uint64_t bal_acc_bp(const EvalMetrics *em) {
    uint64_t p_tot = em->tp + em->fn;
    uint64_t n_tot = em->tn + em->fp;
    uint64_t tpr = p_tot ? ((em->tp * 10000ULL) / p_tot) : 10000ULL;
    uint64_t tnr = n_tot ? ((em->tn * 10000ULL) / n_tot) : 10000ULL;
    return (tpr + tnr) / 2ULL;
}

static uint64_t f1_bp(const EvalMetrics *em) {
    uint64_t den = 2ULL * em->tp + em->fp + em->fn;
    return den ? ((2ULL * em->tp * 10000ULL) / den) : 10000ULL;
}

static void print_eval_line(const char *tag, const EvalMetrics *em) {
    uint64_t ba = bal_acc_bp(em);
    uint64_t f1 = f1_bp(em);
    uint64_t tpr = (em->tp + em->fn) ? ((em->tp * 10000ULL) / (em->tp + em->fn)) : 10000ULL;
    uint64_t tnr = (em->tn + em->fp) ? ((em->tn * 10000ULL) / (em->tn + em->fp)) : 10000ULL;
    uint64_t us_x10 = em->n_worlds ? ((em->eval_ns / 100ULL) / em->n_worlds) : 0ULL;
    uint64_t ticks_x100 = em->n_worlds ? ((em->ticks_sum * 100ULL) / em->n_worlds) : 0ULL;
    printf("EVAL[%s] BAL_BP=%llu F1_BP=%llu TPR_BP=%llu TNR_BP=%llu TP=%llu FN=%llu FP=%llu TN=%llu TICKS_X100=%llu FP_HALTS=%llu US_X10=%llu",
           tag,
           (unsigned long long)ba, (unsigned long long)f1,
           (unsigned long long)tpr, (unsigned long long)tnr,
           (unsigned long long)em->tp, (unsigned long long)em->fn,
           (unsigned long long)em->fp, (unsigned long long)em->tn,
           (unsigned long long)ticks_x100, (unsigned long long)em->fp_halts,
           (unsigned long long)us_x10);
    /* Print per-depth recall for depths 1..12 */
    printf(" DEPTH_REC=");
    int first = 1;
    for (int d = 1; d <= 12; d++) {
        if (em->pos_by_d[d] > 0) {
            uint64_t rbp = (em->hit_by_d[d] * 10000ULL) / em->pos_by_d[d];
            printf("%s%d:%llu/%llu(%llu)", first ? "" : ",", d,
                   (unsigned long long)em->hit_by_d[d],
                   (unsigned long long)em->pos_by_d[d],
                   (unsigned long long)rbp);
            first = 0;
        }
    }
    printf("\n");
}

/* ---------- Experiment 1.1: Multi-Predicate Fixed-Point Logic ---------- */

static void run_exp_multi_logic(int n_train_w, int epochs, int n_clauses, uint64_t seed) {
    uint64_t rng = seed ? seed : 1ULL;
    static World train_w[2048], test_id[256], test_ood12[256], test_ood28[128];
    if (n_train_w > 2048) n_train_w = 2048;

    /* STRICT OOD SPLIT: Train ONLY on tiny N=8 with max_chain_len=3 (still zero depth 4..14 chains!).
     * Step 0: raw B_0 -> dist<=1; Step 1: B_1 (dist<=1) -> dist<=2; Step 2: B_2 (dist<=2) -> dist<=3
     * (step 2 breaks collinearity between Reachable(x,z) and DoorOpen(x,z) and populates all 4 channels!). */
    for (int i = 0; i < n_train_w; i++) gen_world_multi_logic(&train_w[i], 8, 3, &rng);
    for (int i = 0; i < 256; i++)       gen_world_multi_logic(&test_id[i], 8, 3, &rng);
    for (int i = 0; i < 256; i++)       gen_world_multi_logic(&test_ood12[i], 12, 8, &rng);
    for (int i = 0; i < 128; i++)       gen_world_multi_logic(&test_ood28[i], 28, 12, &rng);

    BlackboardModel m;
    memset(&m, 0, sizeof(m));
    m.n_raw_rel = 4;
    m.n_der_rel = 4;
    m.n_rel = 8;
    m.n_prop = 2;
    m.n_feat = feat_dim(m.n_rel, m.n_prop); /* 4*8 + 3*2 + 3 = 41 bits */

    /* Mask out self-copy bit R_{self}(x,y) in [2*n_rel + r_idx] so clauses MUST learn real rules! */
    for (int d = 0; d < 4; d++) {
        uint64_t am = (1ULL << m.n_feat) - 1ULL;
        int self_xy_bit = 2 * m.n_rel + (m.n_raw_rel + d);
        am &= ~(1ULL << self_xy_bit);
        chan_init(&m.ch[d], n_clauses, m.n_feat, 3, 4, 1, 1, 1, am, &rng);
    }

    uint64_t t_tr0 = now_ns();
    for (int ep = 0; ep < epochs; ep++) {
        for (int wi = 0; wi < n_train_w; wi++) {
            const World *w = &train_w[wi];
            int N = w->N;
            uint32_t b0[MAX_REL][MAX_N], b1[MAX_REL][MAX_N], b2[MAX_REL][MAX_N];
            memset(b0, 0, sizeof(b0));
            for (int r = 0; r < 4; r++) memcpy(b0[r], w->rel[r], (size_t)N * sizeof(uint32_t));
            memcpy(b1, b0, sizeof(b1));
            memcpy(b2, b0, sizeof(b2));
            for (int d = 0; d < 4; d++) {
                for (int x = 0; x < N; x++) {
                    for (int y = 0; y < N; y++) {
                        if (w->dist[d][x][y] <= 1U) set_rel(b1, 4 + d, x, y, 1U);
                        if (w->dist[d][x][y] <= 2U) set_rel(b2, 4 + d, x, y, 1U);
                    }
                }
            }
            /* Also populate random non-zero noise on b0? No, keep b0 exact raw, and train on b0/b1/b2 + full b3! */
            uint32_t b3[MAX_REL][MAX_N];
            memcpy(b3, b0, sizeof(b3));
            for (int d = 0; d < 4; d++) memcpy(b3[4 + d], w->tgt_rel[d], (size_t)N * sizeof(uint32_t));

            const uint32_t (*states[4])[MAX_N] = {b0, b1, b2, b3};
            int max_ds[4] = {1, 2, 3, 4};

            for (int d = 0; d < 4; d++) {
                for (int step = 0; step < 4; step++) {
                    const uint32_t (*st_rel)[MAX_N] = states[step];
                    int max_d = max_ds[step];
                    int pos_x[64], pos_y[64], npos = 0;
                    int neg_x[64], neg_y[64], nneg = 0;
                    for (int x = 0; x < N; x++) {
                        for (int y = 0; y < N; y++) {
                            if (x == y) continue;
                            int dd = (int)w->dist[d][x][y];
                            if (dd >= 1 && dd <= max_d) {
                                /* Oversample newly derivable frontier pairs (dd == max_d) so recursive rules learn fast! */
                                if (npos < 64) { pos_x[npos] = x; pos_y[npos] = y; npos++; }
                                if (dd == max_d && npos < 64) { pos_x[npos] = x; pos_y[npos] = y; npos++; }
                            } else if (dd == 255) {
                                if (nneg < 64) { neg_x[nneg] = x; neg_y[nneg] = y; nneg++; }
                            }
                        }
                    }
                    int pairs = (npos < 8) ? npos : 8;
                    for (int k = 0; k < pairs; k++) {
                        int pi = (int)(xorshift64star(&rng) % (uint64_t)npos);
                        update_channel_pair(&m.ch[d], st_rel, w->prop, m.n_rel, m.n_prop, N,
                                            pos_x[pi], pos_y[pi], 1, &rng);
                        if (nneg > 0) {
                            int ni = (int)(xorshift64star(&rng) % (uint64_t)nneg);
                            update_channel_pair(&m.ch[d], st_rel, w->prop, m.n_rel, m.n_prop, N,
                                                neg_x[ni], neg_y[ni], 0, &rng);
                        }
                    }
                }
            }
        }
    }
    uint64_t train_ms = (now_ns() - t_tr0) / 1000000ULL;

    printf("TASK=multi_logic\n");
    printf("MODEL_BYTES=%zu\n", model_learned_bytes(&m));
    printf("TRAIN_MS=%llu\n", (unsigned long long)train_ms);
    printf("WEIGHT_HASH=0x%016llx\n", (unsigned long long)model_weight_hash(&m));

    const char *dnames[4] = {"Reachable", "NorthOf", "NorthEastOf", "HasAccess"};
    const char *rnames[8] = {"DoorOpen", "North", "East", "Carries",
                             "Reachable", "NorthOf", "NorthEastOf", "HasAccess"};
    const char *pnames[2] = {"Alive", "Distractor"};

    int ks[5] = {1, 2, 4, 8, 16};
    for (int d = 0; d < 4; d++) {
        for (int ki = 0; ki < 5; ki++) {
            int K = ks[ki];
            EvalMetrics em;
            char tag[64];
            if (K == 1 || K == 16) {
                eval_model_on_worlds(&m, test_id, 256, d, K, 1, &em);
                snprintf(tag, sizeof(tag), "%s_ID8_K%d", dnames[d], K);
                print_eval_line(tag, &em);
            }
            eval_model_on_worlds(&m, test_ood12, 256, d, K, 1, &em);
            snprintf(tag, sizeof(tag), "%s_OOD12_K%d", dnames[d], K);
            print_eval_line(tag, &em);
            if (K == 1 || K == 2 || K == 4 || K == 16) {
                eval_model_on_worlds(&m, test_ood28, 128, d, K, 1, &em);
                snprintf(tag, sizeof(tag), "%s_OOD28_K%d", dnames[d], K);
                print_eval_line(tag, &em);
            }
        }
    }

    printf("\n--- DECOMPILED SYMBOLIC PROLOG RULES ---\n");
    for (int d = 0; d < 4; d++) {
        decompile_channel_rules(&m.ch[d], dnames[d], m.n_rel, m.n_prop, rnames, pnames);
    }
}

/* ---------- Experiment 1.2: End-to-End Outcome-Only Learning (ZERO Intermediate Labels!) ---------- */

/* Walk discrete causal proof tree backward on a false positive (qx, qy) to blame the false proof steps */
static void trace_blame_fp(
    BlackboardModel *m,
    const World *w,
    const RolloutTrace *tr,
    int d_ch,
    int x,
    int y,
    int depth_left,
    uint64_t *rng
) {
    if (depth_left <= 0) return;
    int bt = (int)tr->birth_tick[d_ch][x][y];
    if (bt <= 0 || bt > tr->ticks_run) return;
    int z = (int)tr->birth_wit[d_ch][x][y];
    /* Blame channel at tick bt using state hist_rel[bt - 1] */
    update_channel_pair(&m->ch[d_ch], tr->hist_rel[bt - 1], w->prop, m->n_rel, m->n_prop, w->N, x, y, 0, rng);
    /* Recursively trace back to any derived premise (x,z) or (z,y) born strictly earlier */
    if (bt > 1 && z != x && z != y) {
        if (tr->birth_tick[d_ch][x][z] > 0 && tr->birth_tick[d_ch][x][z] < bt) {
            trace_blame_fp(m, w, tr, d_ch, x, z, depth_left - 1, rng);
        }
        if (tr->birth_tick[d_ch][z][y] > 0 && tr->birth_tick[d_ch][z][y] < bt) {
            trace_blame_fp(m, w, tr, d_ch, z, y, depth_left - 1, rng);
        }
    }
}

static void run_exp_e2e_reach(int n_train_w, int epochs, int train_K, int credit_mode, int n_clauses, uint64_t seed) {
    uint64_t rng = seed ? seed : 1ULL;
    static World train_w[2048], test_id[256], test_ood20[256];
    if (n_train_w > 2048) n_train_w = 2048;

    /* Train on N=8 worlds with paths of length 1..6 — ONLY final outcome Reach(qx,qy) is ever shown! */
    for (int i = 0; i < n_train_w; i++) gen_world_e2e_reach(&train_w[i], 8, 6, &rng);
    for (int i = 0; i < 256; i++)       gen_world_e2e_reach(&test_id[i], 8, 6, &rng);
    for (int i = 0; i < 256; i++)       gen_world_e2e_reach(&test_ood20[i], 20, 12, &rng);

    BlackboardModel m;
    memset(&m, 0, sizeof(m));
    m.n_raw_rel = 2;
    m.n_der_rel = 1;
    m.n_rel = 3;
    m.n_prop = 1;
    m.n_feat = feat_dim(m.n_rel, m.n_prop); /* 4*3 + 3*1 + 3 = 18 bits */

    uint64_t am = (1ULL << m.n_feat) - 1ULL;
    /* Mask self-copy bit Reach(x,y) so clauses must express derivation from Edge/Reach(x,z)/Reach(z,y) */
    am &= ~(1ULL << (2 * m.n_rel + 2));
    chan_init(&m.ch[0], n_clauses, m.n_feat, 3, 4, 1, 1, 1, am, &rng);

    uint64_t t_tr0 = now_ns();
    for (int ep = 0; ep < epochs; ep++) {
        for (int wi = 0; wi < n_train_w; wi++) {
            const World *w = &train_w[wi];
            int N = w->N;
            uint32_t out_rel[MAX_REL][MAX_N];
            RolloutTrace tr;
            blackboard_run(&m, w, train_K, 0, out_rel, &tr);

            /* Sample balanced queries (qx, qy) — ZERO intermediate tick labels! */
            int pos_x[64], pos_y[64], npos = 0;
            int neg_x[64], neg_y[64], nneg = 0;
            for (int x = 0; x < N; x++) {
                for (int y = 0; y < N; y++) {
                    if (x == y) continue;
                    if (w->dist[0][x][y] < 255U) {
                        if (npos < 64) { pos_x[npos] = x; pos_y[npos] = y; npos++; }
                    } else {
                        if (nneg < 64) { neg_x[nneg] = x; neg_y[nneg] = y; nneg++; }
                    }
                }
            }
            int qcnt = (npos < 10) ? npos : 10;
            int last_prev = (tr.ticks_run > 0) ? (tr.ticks_run - 1) : 0;
            for (int k = 0; k < qcnt; k++) {
                /* Positive query (y_true = 1) */
                int pi = (int)(xorshift64star(&rng) % (uint64_t)npos);
                int qx = pos_x[pi], qy = pos_y[pi];
                int pred_p = (int)((out_rel[2][qx] >> qy) & 1U);
                if (pred_p == 1 && credit_mode >= 1) {
                    /* Reinforce at the exact tick it was derived! */
                    int bt = (int)tr.birth_tick[0][qx][qy];
                    int use_t = (bt >= 1) ? (bt - 1) : last_prev;
                    update_channel_pair(&m.ch[0], tr.hist_rel[use_t], w->prop, m.n_rel, m.n_prop, N, qx, qy, 1, &rng);
                } else {
                    /* False negative (or credit_mode==0): update on final tick state hist_rel[last_prev] */
                    update_channel_pair(&m.ch[0], tr.hist_rel[last_prev], w->prop, m.n_rel, m.n_prop, N, qx, qy, 1, &rng);
                }

                /* Negative query (y_true = 0) */
                if (nneg > 0) {
                    int ni = (int)(xorshift64star(&rng) % (uint64_t)nneg);
                    int nx = neg_x[ni], ny = neg_y[ni];
                    int pred_n = (int)((out_rel[2][nx] >> ny) & 1U);
                    if (pred_n == 1 && credit_mode >= 1) {
                        /* Walk discrete causal proof tree backward to punish offending ticks! */
                        trace_blame_fp(&m, w, &tr, 0, nx, ny, train_K, &rng);
                    } else {
                        update_channel_pair(&m.ch[0], tr.hist_rel[last_prev], w->prop, m.n_rel, m.n_prop, N, nx, ny, 0, &rng);
                    }
                }
            }
        }
    }
    uint64_t train_ms = (now_ns() - t_tr0) / 1000000ULL;

    printf("TASK=e2e_reach\n");
    printf("TRAIN_K=%d\n", train_K);
    printf("CREDIT_MODE=%d\n", credit_mode);
    printf("MODEL_BYTES=%zu\n", model_learned_bytes(&m));
    printf("TRAIN_MS=%llu\n", (unsigned long long)train_ms);
    printf("WEIGHT_HASH=0x%016llx\n", (unsigned long long)model_weight_hash(&m));

    int eval_ks[4] = {1, 2, 6, 16};
    for (int ki = 0; ki < 4; ki++) {
        int K = eval_ks[ki];
        EvalMetrics em;
        char tag[64];
        eval_model_on_worlds(&m, test_id, 256, 0, K, 1, &em);
        snprintf(tag, sizeof(tag), "E2E_ID8_K%d", K);
        print_eval_line(tag, &em);
        eval_model_on_worlds(&m, test_ood20, 256, 0, K, 1, &em);
        snprintf(tag, sizeof(tag), "E2E_OOD20_K%d", K);
        print_eval_line(tag, &em);
    }

    const char *rnames[3] = {"Edge", "NoiseEdge", "Reach"};
    const char *pnames[1] = {"Open"};
    printf("\n--- DECOMPILED E2E PROLOG RULES ---\n");
    decompile_channel_rules(&m.ch[0], "Reach", m.n_rel, m.n_prop, rnames, pnames);
}

/* ---------- Experiment 1.3: Latent Scratchpad Predicate Invention (RBG & Mod3, 0 Intermediate Labels!) ---------- */

/*
 * Three 0-FP, 0-backprop credit assignment methods for hidden scratchpad channel(s) h in [1..n_hidden]:
 *   latent_mode 0: H=0 control (mathematically impossible on 3-hop RBG / Mod3!)
 *   latent_mode 1: Relational Temporal DFA (fixed {-1,+1} feedback matrix onto neighbor pairs (qx,z)/(z,qy))
 *   latent_mode 2: Pure-Boolean Abduction (1-bit near-miss subgoals on FN + witness refutation on FP!)
 *   latent_mode 3: Counterfactual Bit-Flip (exact discrete partial derivative dTarget/dH_h(qx,z) in RAM!)
 */
static void update_latent_abduction(
    BlackboardModel *m,
    const World *w,
    const RolloutTrace *tr,
    int qx,
    int qy,
    int y_tgt,
    int pred,
    int latent_mode,
    const int8_t dfa_B[MAX_DERIVED][4],
    uint64_t *rng
) {
    int N = w->N;
    int t_last = tr->ticks_run;
    if (t_last < 2) return;
    const uint32_t (*st_prev)[MAX_N] = tr->hist_rel[t_last - 1]; /* feeds tick t_last (Target) */
    const uint32_t (*st_h)[MAX_N]    = tr->hist_rel[t_last - 2]; /* feeds tick t_last-1 (Hidden H) */
    int n_rel = m->n_rel;
    int n_raw = m->n_raw_rel;
    int n_hid = m->n_der_rel - 1;
    if (n_hid <= 0) return;

    if (latent_mode == 1) {
        /* Relational Temporal DFA: project error sign onto hidden channels at edge-adjacent pairs (qx,z)/(z,qy) */
        if (pred == y_tgt) return;
        int err = y_tgt ? 1 : -1;
        /* Pick up to 2 neighbor witnesses z connected to qx or qy by any raw edge */
        int cand_z[MAX_N], nc = 0;
        for (int z = 0; z < N; z++) {
            if (z == qx || z == qy) continue;
            int adj = 0;
            for (int r = 0; r < n_raw; r++) {
                if (get_rel(w->rel, r, z, qy) || get_rel(w->rel, r, qx, z)) { adj = 1; break; }
            }
            if (adj) cand_z[nc++] = z;
        }
        if (nc == 0) return;
        for (int k = 0; k < 2 && k < nc; k++) {
            int z = cand_z[xorshift64star(rng) % (uint64_t)nc];
            for (int h = 1; h <= n_hid; h++) {
                int sgn_xz = err * (int)dfa_B[h][0];
                int sgn_zy = err * (int)dfa_B[h][1];
                update_channel_pair(&m->ch[h], st_h, w->prop, n_rel, m->n_prop, N, qx, z, sgn_xz > 0 ? 1 : 0, rng);
                update_channel_pair(&m->ch[h], st_h, w->prop, n_rel, m->n_prop, N, z, qy, sgn_zy > 0 ? 1 : 0, rng);
            }
        }
        return;
    }

    if (latent_mode == 2 || latent_mode == 4) {
        /* Pure-Boolean Abduction: inspect Target channel ch[0] for 1-bit near-misses (FN) or active witnesses (FP) */
        const RelChannel *ct = &m->ch[0];
        int half = ct->n_clauses >> 1;
        /* Bitmask of all hidden-channel features in phi: H(x,z) at [n_raw+1..n_rel-1] and H(z,y) at [n_rel+n_raw+1..2*n_rel-1] */
        uint64_t hid_xz_mask = 0ULL, hid_zy_mask = 0ULL;
        for (int h = 1; h <= n_hid; h++) {
            hid_xz_mask |= (1ULL << (n_raw + h));
            hid_zy_mask |= (1ULL << (n_rel + n_raw + h));
        }
        uint64_t hid_any_mask = hid_xz_mask | hid_zy_mask;

        /* Homeostatic saturation guard: prevent hidden channel collapse to constant-1 (>50% density) */
        for (int h = 1; h <= n_hid; h++) {
            int ones = 0;
            for (int r = 0; r < N; r++) ones += popcnt32(st_prev[n_raw + h][r]);
            if (ones * 2 > N * N) {
                for (int tries = 0; tries < 8; tries++) {
                    int a = (int)(xorshift64star(rng) % (uint64_t)N);
                    uint32_t row = st_prev[n_raw + h][a];
                    if (row) {
                        int b = __builtin_ctz(row);
                        update_channel_pair(&m->ch[h], st_h, w->prop, n_rel, m->n_prop, N, a, b, 0, rng);
                        break;
                    }
                }
            }
        }

        if (y_tgt == 1 && pred == 0) {
            /* Find positive clauses in Target that fail ONLY on 1 hidden bit -> abduce that subgoal! */
            int abduced = 0;
            for (int z = 0; z < N && abduced < 2; z++) {
                if (z == qx || z == qy) continue;
                uint64_t phi = build_phi(st_prev, w->prop, n_rel, m->n_prop, qx, z, qy);
                for (int c = 0; c < half; c++) {
                    uint64_t ip = ct->inc_pos[c];
                    uint64_t in = ct->inc_neg[c];
                    if ((ip & hid_any_mask) == 0ULL) continue;
                    uint64_t mism_p = (~phi) & ip;
                    uint64_t mism_n = phi & in;
                    if (mism_n != 0ULL) continue;
                    if (mism_p != 0ULL && (mism_p & (~hid_any_mask)) == 0ULL && popcnt64(mism_p) == 1) {
                        int bit = __builtin_ctzll(mism_p);
                        if (bit < n_rel) {
                            int h = bit - n_raw;
                            if (h >= 1 && h <= n_hid) {
                                update_channel_pair(&m->ch[h], st_h, w->prop, n_rel, m->n_prop, N, qx, z, 1, rng);
                                abduced++;
                                break;
                            }
                        } else {
                            int h = (bit - n_rel) - n_raw;
                            if (h >= 1 && h <= n_hid) {
                                update_channel_pair(&m->ch[h], st_h, w->prop, n_rel, m->n_prop, N, z, qy, 1, rng);
                                abduced++;
                                break;
                            }
                        }
                    }
                }
            }
            if (abduced == 0 && (xorshift64star(rng) & 7ULL) == 0ULL) {
                for (int h = 1; h <= n_hid; h++) {
                    int ones = 0;
                    for (int r = 0; r < N; r++) ones += popcnt32(st_prev[n_raw + h][r]);
                    if (ones < 2) {
                        for (int z = 0; z < N; z++) {
                            if (z == qx || z == qy) continue;
                            int adj = 0;
                            for (int r = 0; r < n_raw; r++) if (get_rel(w->rel, r, z, qy)) { adj = 1; break; }
                            if (adj) {
                                update_channel_pair(&m->ch[h], st_h, w->prop, n_rel, m->n_prop, N, qx, z, 1, rng);
                                break;
                            }
                        }
                    }
                }
            }
        } else if (y_tgt == 0 && pred == 1) {
            /* Abductive Refutation: any positive Target clause firing on negative (qx, qy) via H_h refutes H_h! */
            uint8_t fired[MAX_CLAUSES], wz[MAX_CLAUSES];
            uint64_t wphi[MAX_CLAUSES];
            eval_channel_pair(ct, st_prev, w->prop, n_rel, m->n_prop, N, qx, qy, fired, wz, wphi, rng);
            int refuted = 0;
            for (int c = 0; c < half && refuted < 2; c++) {
                if (!fired[c]) continue;
                int z = (int)wz[c];
                uint64_t ip = ct->inc_pos[c];
                for (int h = 1; h <= n_hid; h++) {
                    if ((ip >> (n_raw + h)) & 1ULL) {
                        update_channel_pair(&m->ch[h], st_h, w->prop, n_rel, m->n_prop, N, qx, z, 0, rng);
                        refuted++;
                    }
                    if ((ip >> (n_rel + n_raw + h)) & 1ULL) {
                        update_channel_pair(&m->ch[h], st_h, w->prop, n_rel, m->n_prop, N, z, qy, 0, rng);
                        refuted++;
                    }
                }
            }
        } else if (y_tgt == 1 && pred == 1) {
            /* Positive confirmation: reinforce the hidden witness fact that proved Target(qx,qy)=1! */
            uint8_t fired[MAX_CLAUSES], wz[MAX_CLAUSES];
            eval_channel_pair(ct, st_prev, w->prop, n_rel, m->n_prop, N, qx, qy, fired, wz, NULL, rng);
            for (int c = 0; c < half; c++) {
                if (!fired[c]) continue;
                int z = (int)wz[c];
                uint64_t ip = ct->inc_pos[c];
                for (int h = 1; h <= n_hid; h++) {
                    if ((ip >> (n_raw + h)) & 1ULL) {
                        update_channel_pair(&m->ch[h], st_h, w->prop, n_rel, m->n_prop, N, qx, z, 1, rng);
                    }
                    if ((ip >> (n_rel + n_raw + h)) & 1ULL) {
                        update_channel_pair(&m->ch[h], st_h, w->prop, n_rel, m->n_prop, N, z, qy, 1, rng);
                    }
                }
                break;
            }
        }
        return;
    }

    if (latent_mode == 3) {
        /* Counterfactual Bit-Flip: exact discrete partial derivative in RAM (0 FP, 0 clause inspection!) */
        if (pred == y_tgt) return;
        uint32_t tmp_rel[MAX_REL][MAX_N];
        memcpy(tmp_rel, st_prev, sizeof(tmp_rel));
        int base_vote = eval_channel_pair(&m->ch[0], tmp_rel, w->prop, n_rel, m->n_prop, N, qx, qy, NULL, NULL, NULL, NULL);

        /* Test flipping H_h(qx, z) and H_h(z, qy) for up to 4 candidate z's */
        int found = 0;
        for (int z = 0; z < N && found < 2; z++) {
            if (z == qx || z == qy) continue;
            for (int h = 1; h <= n_hid && found < 2; h++) {
                int r_h = n_raw + h;
                /* Try flipping H_h(qx, z) */
                uint32_t old_v = get_rel(tmp_rel, r_h, qx, z);
                set_rel(tmp_rel, r_h, qx, z, old_v ^ 1U);
                int new_vote = eval_channel_pair(&m->ch[0], tmp_rel, w->prop, n_rel, m->n_prop, N, qx, qy, NULL, NULL, NULL, NULL);
                set_rel(tmp_rel, r_h, qx, z, old_v);
                int improved = y_tgt ? (new_vote > base_vote) : (new_vote < base_vote);
                if (improved) {
                    update_channel_pair(&m->ch[h], st_h, w->prop, n_rel, m->n_prop, N, qx, z, (int)(old_v ^ 1U), rng);
                    found++;
                    continue;
                }
                /* Try flipping H_h(z, qy) */
                old_v = get_rel(tmp_rel, r_h, z, qy);
                set_rel(tmp_rel, r_h, z, qy, old_v ^ 1U);
                new_vote = eval_channel_pair(&m->ch[0], tmp_rel, w->prop, n_rel, m->n_prop, N, qx, qy, NULL, NULL, NULL, NULL);
                set_rel(tmp_rel, r_h, z, qy, old_v);
                improved = y_tgt ? (new_vote > base_vote) : (new_vote < base_vote);
                if (improved) {
                    update_channel_pair(&m->ch[h], st_h, w->prop, n_rel, m->n_prop, N, z, qy, (int)(old_v ^ 1U), rng);
                    found++;
                }
            }
        }
        /* Gentle symmetry-breaking nudge if base_vote was completely flat (0 derivative everywhere) */
        if (found == 0 && y_tgt == 1 && (xorshift64star(rng) & 3ULL) == 0ULL) {
            for (int z = 0; z < N; z++) {
                if (z == qx || z == qy) continue;
                int adj = 0;
                for (int r = 0; r < n_raw; r++) if (get_rel(w->rel, r, z, qy)) { adj = 1; break; }
                if (adj) {
                    update_channel_pair(&m->ch[1], st_h, w->prop, n_rel, m->n_prop, N, qx, z, 1, rng);
                    break;
                }
            }
        }
    }
}

static void run_exp_latent(int is_mod3, int n_train_w, int epochs, int n_hidden, int latent_mode, int n_clauses, uint64_t seed) {
    uint64_t rng = seed ? seed : 1ULL;
    static World train_w[2048], test_id[256], test_ood16[256];
    if (n_train_w > 2048) n_train_w = 2048;

    for (int i = 0; i < n_train_w; i++) {
        if (is_mod3) gen_world_latent_mod3(&train_w[i], 8, 6, n_hidden, &rng);
        else         gen_world_latent_rbg(&train_w[i], 8, 2, n_hidden, &rng);
    }
    for (int i = 0; i < 256; i++) {
        if (is_mod3) {
            gen_world_latent_mod3(&test_id[i], 8, 6, n_hidden, &rng);
            gen_world_latent_mod3(&test_ood16[i], 16, 12, n_hidden, &rng);
        } else {
            gen_world_latent_rbg(&test_id[i], 8, 2, n_hidden, &rng);
            gen_world_latent_rbg(&test_ood16[i], 16, 4, n_hidden, &rng);
        }
    }

    BlackboardModel m;
    memset(&m, 0, sizeof(m));
    m.n_raw_rel = is_mod3 ? 1 : 3;
    m.n_der_rel = 1 + n_hidden;
    m.n_rel = m.n_raw_rel + m.n_der_rel;
    m.n_prop = 0;
    m.n_feat = feat_dim(m.n_rel, m.n_prop);

    uint64_t full_m = (1ULL << m.n_feat) - 1ULL;
    /* Target channel ch[0]: mask out self-copy bit */
    uint64_t am0 = full_m & ~(1ULL << (2 * m.n_rel + m.n_raw_rel));
    chan_init(&m.ch[0], n_clauses, m.n_feat, 3, 4, 1, 1, 1, am0, &rng);

    /* Hidden scratchpad channels ch[1..n_hidden]: read raw relations (x,z) and (z,y) */
    uint64_t raw_xz_zy_mask = 0ULL;
    for (int r = 0; r < m.n_raw_rel; r++) {
        raw_xz_zy_mask |= (1ULL << r) | (1ULL << (m.n_rel + r));
    }
    for (int h = 1; h <= n_hidden; h++) {
        uint64_t amh = raw_xz_zy_mask;
        chan_init(&m.ch[h], n_clauses, m.n_feat, 3, 4, 1, 1, 0, amh, &rng);
        /* Blind random initialization: pick 2 random raw pairs per hidden channel so H fires on
         * ~15-25% of pairs (not 95% saturation) while remaining 100% blind to the target rule! */
        int r1a = (int)(xorshift64star(&rng) % (uint64_t)m.n_raw_rel);
        int r2a = (int)(xorshift64star(&rng) % (uint64_t)m.n_raw_rel);
        int r1b = (int)(xorshift64star(&rng) % (uint64_t)m.n_raw_rel);
        int r2b = (int)(xorshift64star(&rng) % (uint64_t)m.n_raw_rel);
        int half = n_clauses >> 1;
        for (int c = 0; c < half; c++) {
            int ra = (c & 1) ? r1b : r1a;
            int rb = (c & 1) ? r2b : r2a;
            m.ch[h].ta_pos[c][ra] = 2;
            m.ch[h].ta_pos[c][m.n_rel + rb] = 2;
            chan_rebuild_masks(&m.ch[h], c);
        }
    }

    /* Fixed random {-1,+1} DFA matrix for latent_mode == 1 */
    int8_t dfa_B[MAX_DERIVED][4];
    for (int h = 0; h < MAX_DERIVED; h++) {
        for (int j = 0; j < 4; j++) dfa_B[h][j] = (xorshift64star(&rng) & 1ULL) ? 1 : -1;
    }

    int train_K = 4; /* Enough for tick 1 (H) -> tick 2 (3-hop Target) -> tick 3 (6-hop Target) -> tick 4 */
    uint64_t t_tr0 = now_ns();
    uint64_t w_tp = 0, w_fp = 0, w_fn = 0;
    int worlds_seen = 0;
    for (int ep = 0; ep < epochs; ep++) {
        for (int wi = 0; wi < n_train_w; wi++) {
            const World *w = &train_w[wi];
            int N = w->N;
            uint32_t out_rel[MAX_REL][MAX_N];
            RolloutTrace tr;
            blackboard_run(&m, w, train_K, 0, out_rel, &tr);

            int pos_x[64], pos_y[64], npos = 0;
            int neg_x[64], neg_y[64], nneg = 0;
            for (int x = 0; x < N; x++) {
                for (int y = 0; y < N; y++) {
                    if (x == y) continue;
                    if (w->dist[0][x][y] < 255U) {
                        if (npos < 64) { pos_x[npos] = x; pos_y[npos] = y; npos++; }
                    } else {
                        if (nneg < 64) { neg_x[nneg] = x; neg_y[nneg] = y; nneg++; }
                    }
                }
            }
            int qcnt = (npos < 8) ? npos : 8;
            int prev_t = (tr.ticks_run > 0) ? (tr.ticks_run - 1) : 0;
            for (int k = 0; k < qcnt; k++) {
                /* Positive final query */
                int pi = (int)(xorshift64star(&rng) % (uint64_t)npos);
                int qx = pos_x[pi], qy = pos_y[pi];
                int pred_p = (int)((out_rel[m.n_raw_rel][qx] >> qy) & 1U);
                if (pred_p) w_tp++; else w_fn++;
                int bt = (int)tr.birth_tick[0][qx][qy];
                int ut = (pred_p && bt >= 1) ? (bt - 1) : prev_t;
                update_channel_pair(&m.ch[0], tr.hist_rel[ut], w->prop, m.n_rel, m.n_prop, N, qx, qy, 1, &rng);
                if (n_hidden > 0 && latent_mode > 0) {
                    update_latent_abduction(&m, w, &tr, qx, qy, 1, pred_p, latent_mode, dfa_B, &rng);
                }

                /* Negative final query */
                if (nneg > 0) {
                    int ni = (int)(xorshift64star(&rng) % (uint64_t)nneg);
                    int nx = neg_x[ni], ny = neg_y[ni];
                    int pred_n = (int)((out_rel[m.n_raw_rel][nx] >> ny) & 1U);
                    if (pred_n) w_fp++;
                    if (pred_n) {
                        trace_blame_fp(&m, w, &tr, 0, nx, ny, train_K, &rng);
                    } else {
                        update_channel_pair(&m.ch[0], tr.hist_rel[prev_t], w->prop, m.n_rel, m.n_prop, N, nx, ny, 0, &rng);
                    }
                    if (n_hidden > 0 && latent_mode > 0) {
                        update_latent_abduction(&m, w, &tr, nx, ny, 0, pred_n, latent_mode, dfa_B, &rng);
                    }
                }
            }
            worlds_seen++;

            /* Wake-Sleep Hypothesis Re-Proposal (latent_mode == 4):
             * Every 800 worlds, if F1 < 60%, re-propose a fresh blind 2-literal raw hypothesis
             * on hidden channels & clear Target so we escape discrete zero-gradient basins! */
            if (latent_mode == 4 && n_hidden > 0 && (worlds_seen % 800) == 0 && (ep < epochs - 2)) {
                uint64_t f1_den = 2ULL * w_tp + w_fp + w_fn;
                uint64_t f1_bp_cur = f1_den ? ((2ULL * w_tp * 10000ULL) / f1_den) : 0ULL;
                if (f1_bp_cur < 6000ULL) {
                    for (int h = 1; h <= n_hidden; h++) {
                        uint64_t amh = raw_xz_zy_mask;
                        chan_init(&m.ch[h], n_clauses, m.n_feat, 3, 4, 1, 1, 0, amh, &rng);
                        int r1 = (int)(xorshift64star(&rng) % (uint64_t)m.n_raw_rel);
                        int r2 = (int)(xorshift64star(&rng) % (uint64_t)m.n_raw_rel);
                        int half = n_clauses >> 1;
                        for (int c = 0; c < half; c++) {
                            m.ch[h].ta_pos[c][r1] = 4;
                            m.ch[h].ta_pos[c][m.n_rel + r2] = 4;
                            chan_rebuild_masks(&m.ch[h], c);
                        }
                    }
                    chan_init(&m.ch[0], n_clauses, m.n_feat, 3, 4, 1, 1, 1, am0, &rng);
                }
                w_tp = w_fp = w_fn = 0;
            }
        }
    }
    uint64_t train_ms = (now_ns() - t_tr0) / 1000000ULL;

    printf("TASK=%s\n", is_mod3 ? "latent_mod3" : "latent_rbg");
    printf("N_HIDDEN=%d\n", n_hidden);
    printf("LATENT_MODE=%d\n", latent_mode);
    printf("MODEL_BYTES=%zu\n", model_learned_bytes(&m));
    printf("TRAIN_MS=%llu\n", (unsigned long long)train_ms);
    printf("WEIGHT_HASH=0x%016llx\n", (unsigned long long)model_weight_hash(&m));

    int eval_ks[3] = {1, 4, 10};
    for (int ki = 0; ki < 3; ki++) {
        int K = eval_ks[ki];
        EvalMetrics em;
        char tag[64];
        eval_model_on_worlds(&m, test_id, 256, 0, K, 1, &em);
        snprintf(tag, sizeof(tag), "LAT_ID8_K%d", K);
        print_eval_line(tag, &em);
        eval_model_on_worlds(&m, test_ood16, 256, 0, K, 1, &em);
        snprintf(tag, sizeof(tag), "LAT_OOD16_K%d", K);
        print_eval_line(tag, &em);
    }

    const char *rnames_rbg[7]  = {"Red", "Blue", "Green", "RBG_Target", "Hidden1", "Hidden2", "Hidden3"};
    const char *rnames_mod3[5] = {"Edge", "Mod3_Target", "Hidden1", "Hidden2", "Hidden3"};
    const char **rn = is_mod3 ? rnames_mod3 : rnames_rbg;
    const char *pn[1] = {""};
    printf("\n--- DECOMPILED LATENT PROLOG RULES ---\n");
    for (int d = 0; d < m.n_der_rel; d++) {
        decompile_channel_rules(&m.ch[d], rn[m.n_raw_rel + d], m.n_rel, 0, rn, pn);
    }
}

/* ---------- Experiment 1.4: Defeasible Non-Monotone Logic & Retraction ---------- */

static void run_exp_defeasible(int n_train_w, int epochs, int monotone_mode, int n_clauses, uint64_t seed) {
    uint64_t rng = seed ? seed : 1ULL;
    static World train_w[2048], test_id[256], test_ood16[256];
    if (n_train_w > 2048) n_train_w = 2048;

    for (int i = 0; i < n_train_w; i++) gen_world_defeasible(&train_w[i], 8, &rng);
    for (int i = 0; i < 256; i++)       gen_world_defeasible(&test_id[i], 8, &rng);
    for (int i = 0; i < 256; i++)       gen_world_defeasible(&test_ood16[i], 16, &rng);

    BlackboardModel m;
    memset(&m, 0, sizeof(m));
    m.n_raw_rel = 3;
    m.n_der_rel = 2;
    m.n_rel = 5;
    m.n_prop = 4;
    m.n_feat = feat_dim(m.n_rel, m.n_prop); /* 4*5 + 3*4 + 3 = 35 bits */

    /* D0 = Passable (non-monotone: evaluated fresh each tick so retractions immediately clear it!)
     * D1 = CanReachDef (non-monotone when monotone_mode==0 so retractions cascade cleanly!) */
    uint64_t full_m = (1ULL << m.n_feat) - 1ULL;
    chan_init(&m.ch[0], n_clauses, m.n_feat, 3, 4, 1, 1, 0, full_m & ~(1ULL << (2 * m.n_rel + 3)), &rng);
    chan_init(&m.ch[1], n_clauses, m.n_feat, 3, 4, 1, 1, monotone_mode, full_m & ~(1ULL << (2 * m.n_rel + 4)), &rng);

    uint64_t t_tr0 = now_ns();
    for (int ep = 0; ep < epochs; ep++) {
        for (int wi = 0; wi < n_train_w; wi++) {
            const World *w = &train_w[wi];
            int N = w->N;
            uint32_t b0[MAX_REL][MAX_N], b1[MAX_REL][MAX_N], b2[MAX_REL][MAX_N];
            memset(b0, 0, sizeof(b0));
            for (int r = 0; r < 3; r++) memcpy(b0[r], w->rel[r], (size_t)N * sizeof(uint32_t));
            memcpy(b1, b0, sizeof(b1));
            memcpy(b1[3], w->tgt_rel[0], (size_t)N * sizeof(uint32_t));
            memcpy(b2, b1, sizeof(b2));
            for (int x = 0; x < N; x++) {
                for (int y = 0; y < N; y++) {
                    if (w->dist[1][x][y] == 1U) set_rel(b1, 4, x, y, 1U);
                    if (w->dist[1][x][y] <= 2U) set_rel(b2, 4, x, y, 1U);
                }
            }

            /* Train D0 (Passable — exception/override rules!) on ALL Door edges + non-edges */
            for (int x = 0; x < N; x++) {
                for (int y = 0; y < N; y++) {
                    if (x == y) continue;
                    int has_door = (int)get_rel(w->rel, 0, x, y);
                    int ok = (int)((w->tgt_rel[0][x] >> y) & 1U);
                    if (has_door || (xorshift64star(&rng) & 7ULL) == 0ULL) {
                        update_channel_pair(&m.ch[0], b0, w->prop, m.n_rel, m.n_prop, N, x, y, ok, &rng);
                    }
                }
            }
            /* Train D1 (CanReachDef) on step 0 (1-hop), step 1 (2-hop), step 2 (3-hop, breaks 1-hop collinearity!) */
            memcpy(b0[3], w->tgt_rel[0], (size_t)N * sizeof(uint32_t));
            const uint32_t (*dsts[3])[MAX_N] = {b0, b1, b2};
            int mds[3] = {1, 2, 3};
            for (int step = 0; step < 3; step++) {
                const uint32_t (*st)[MAX_N] = dsts[step];
                int max_d = mds[step];
                int px[64], py[64], np = 0, nx[64], ny[64], nn = 0;
                for (int x = 0; x < N; x++) {
                    for (int y = 0; y < N; y++) {
                        if (x == y) continue;
                        int dd = (int)w->dist[1][x][y];
                        if (dd >= 1 && dd <= max_d && np < 64) {
                            px[np] = x; py[np] = y; np++;
                            if (dd == max_d && np < 64) { px[np] = x; py[np] = y; np++; }
                        } else if (dd == 255 && nn < 64) {
                            nx[nn] = x; ny[nn] = y; nn++;
                        }
                    }
                }
                int kcnt = (np < 10) ? np : 10;
                for (int k = 0; k < kcnt; k++) {
                    int pi = (int)(xorshift64star(&rng) % (uint64_t)np);
                    update_channel_pair(&m.ch[1], st, w->prop, m.n_rel, m.n_prop, N, px[pi], py[pi], 1, &rng);
                    if (nn > 0) {
                        int ni = (int)(xorshift64star(&rng) % (uint64_t)nn);
                        update_channel_pair(&m.ch[1], st, w->prop, m.n_rel, m.n_prop, N, nx[ni], ny[ni], 0, &rng);
                    }
                }
            }
        }
    }
    uint64_t train_ms = (now_ns() - t_tr0) / 1000000ULL;

    printf("TASK=defeasible\n");
    printf("MONOTONE=%d\n", monotone_mode);
    printf("MODEL_BYTES=%zu\n", model_learned_bytes(&m));
    printf("TRAIN_MS=%llu\n", (unsigned long long)train_ms);
    printf("WEIGHT_HASH=0x%016llx\n", (unsigned long long)model_weight_hash(&m));

    EvalMetrics em;
    eval_model_on_worlds(&m, test_id, 256, 0, 1, 1, &em);
    print_eval_line("Passable_ID8_K1", &em);
    eval_model_on_worlds(&m, test_ood16, 256, 1, 1, 1, &em);
    print_eval_line("CanReachDef_OOD16_K1", &em);
    eval_model_on_worlds(&m, test_ood16, 256, 1, 16, 1, &em);
    print_eval_line("CanReachDef_OOD16_K16", &em);

    /* Dynamic Retraction Test: take converged Blackboard state on test_ood16,
     * LOCK a bridge door (or kill a node!) mid-state, run 16 more ticks FROM the old derived state,
     * and measure whether stale facts get RETRACTED cleanly! */
    uint64_t ret_tp = 0, ret_tn = 0, ret_fp = 0, ret_fn = 0, ret_halts = 0;
    for (int wi = 0; wi < 256; wi++) {
        World wmod = test_ood16[wi];
        uint32_t state[MAX_REL][MAX_N];
        blackboard_run(&m, &wmod, 16, 1, state, NULL);
        /* Retract: lock ALL open unlocked doors from node 0..3 & remove their keys! */
        for (int u = 0; u < 4; u++) {
            wmod.rel[1][u] |= wmod.rel[0][u];
            wmod.rel[2][u] = 0U;
            state[1][u] = wmod.rel[1][u];
            state[2][u] = 0U;
        }
        /* Recompute true post-retraction targets */
        for (int x = 0; x < wmod.N; x++) {
            uint32_t prow = 0U;
            for (int y = 0; y < wmod.N; y++) {
                int ok = get_rel(wmod.rel, 0, x, y) &&
                         (!get_rel(wmod.rel, 1, x, y) || get_rel(wmod.rel, 2, x, y)) &&
                         (!get_prop(wmod.prop, 1, x)) &&
                         (!get_prop(wmod.prop, 3, y) || get_prop(wmod.prop, 2, x));
                if (ok) prow |= (1U << y);
            }
            wmod.tgt_rel[0][x] = prow;
        }
        uint32_t all_m = (1U << wmod.N) - 1U;
        compute_bfs_dist(wmod.tgt_rel[0], all_m, wmod.N, wmod.dist[1]);
        for (int x = 0; x < wmod.N; x++) {
            uint32_t rr = 0U;
            for (int y = 0; y < wmod.N; y++) if (wmod.dist[1][x][y] < 255U) rr |= (1U << y);
            wmod.tgt_rel[1][x] = rr;
        }
        /* Continue running Blackboard FROM the stale pre-retraction state[3..4] (NOT reset!) */
        uint32_t nxt[MAX_REL][MAX_N];
        int halted = 0;
        for (int t = 1; t <= 16; t++) {
            memcpy(nxt, state, sizeof(state));
            int changed = 0;
            for (int d = 0; d < 2; d++) {
                int r_idx = 3 + d;
                const RelChannel *ch = &m.ch[d];
                for (int x = 0; x < wmod.N; x++) {
                    uint32_t rn = ch->monotone ? state[r_idx][x] : 0U;
                    for (int y = 0; y < wmod.N; y++) {
                        if (ch->monotone && ((state[r_idx][x] >> y) & 1U)) continue;
                        int v = eval_channel_pair(ch, state, wmod.prop, 5, 4, wmod.N, x, y, NULL, NULL, NULL, NULL);
                        if (v >= 1) rn |= (1U << y);
                    }
                    if (rn != state[r_idx][x]) changed = 1;
                    nxt[r_idx][x] = rn;
                }
            }
            memcpy(state, nxt, sizeof(state));
            if (!changed) { halted = 1; break; }
        }
        if (halted) ret_halts++;
        for (int x = 0; x < wmod.N; x++) {
            for (int y = 0; y < wmod.N; y++) {
                if (x == y) continue;
                int p = (int)((state[4][x] >> y) & 1U);
                int tg = (int)((wmod.tgt_rel[1][x] >> y) & 1U);
                if (tg) { if (p) ret_tp++; else ret_fn++; }
                else    { if (p) ret_fp++; else ret_tn++; }
            }
        }
    }
    EvalMetrics rem;
    memset(&rem, 0, sizeof(rem));
    rem.tp = ret_tp; rem.tn = ret_tn; rem.fp = ret_fp; rem.fn = ret_fn;
    rem.fp_halts = ret_halts; rem.n_worlds = 256;
    print_eval_line("Retraction_OOD16_K16", &rem);

    const char *rnames[5] = {"Door", "Locked", "KeyFor", "Passable", "CanReachDef"};
    const char *pnames[4] = {"Agent", "Dead", "Shielded", "Hazard"};
    printf("\n--- DECOMPILED DEFEASIBLE PROLOG RULES ---\n");
    decompile_channel_rules(&m.ch[0], "Passable", 5, 4, rnames, pnames);
    decompile_channel_rules(&m.ch[1], "CanReachDef", 5, 4, rnames, pnames);
}

/* ---------- Experiment 1.5: Propositional (Non-Relational) Control on N=8 ---------- */

typedef struct {
    int n_clauses;
    int n_bits; /* 64 bits of flattened 8x8 North adjacency */
    int8_t   ta_pos[MAX_CLAUSES][64];
    int8_t   ta_neg[MAX_CLAUSES][64];
    uint64_t inc_pos[MAX_CLAUSES];
    uint64_t inc_neg[MAX_CLAUSES];
} PropTM;

static void prop_tm_init(PropTM *pt, int nc, uint64_t *rng) {
    memset(pt, 0, sizeof(*pt));
    pt->n_clauses = nc;
    pt->n_bits = 64;
    for (int c = 0; c < nc; c++) {
        for (int f = 0; f < 64; f++) {
            pt->ta_pos[c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
            pt->ta_neg[c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
        }
    }
}

static uint64_t pack_8x8(const uint32_t rel[MAX_N]) {
    uint64_t v = 0ULL;
    for (int x = 0; x < 8; x++) v |= ((uint64_t)(rel[x] & 0xFFU)) << (x * 8);
    return v;
}

static void run_exp_prop_ctrl(int n_train_w, int epochs, uint64_t seed) {
    /* Non-relational Propositional TM predicting NorthOf(0, y) on N=8 (one TM per output pair -> 56 pairs!)
     * Demonstrates why propositional flattening hits combinatorial O(N^3) blowup & 0% size generalization! */
    uint64_t rng = seed ? seed : 1ULL;
    static World train_w[2048], test_id[256], test_d6[256];
    if (n_train_w > 2048) n_train_w = 2048;

    for (int i = 0; i < n_train_w; i++) gen_world_multi_logic(&train_w[i], 8, 2, &rng);
    for (int i = 0; i < 256; i++)       gen_world_multi_logic(&test_id[i], 8, 2, &rng);
    for (int i = 0; i < 256; i++)       gen_world_multi_logic(&test_d6[i], 8, 6, &rng);

    static PropTM heads[64];
    int nc = 32;
    for (int p = 0; p < 64; p++) prop_tm_init(&heads[p], nc, &rng);

    uint64_t t0 = now_ns();
    for (int ep = 0; ep < epochs; ep++) {
        for (int wi = 0; wi < n_train_w; wi++) {
            const World *w = &train_w[wi];
            uint64_t xbits = pack_8x8(w->rel[1]);
            for (int x = 0; x < 8; x++) {
                for (int y = 0; y < 8; y++) {
                    if (x == y) continue;
                    int idx = x * 8 + y;
                    PropTM *pt = &heads[idx];
                    int yt = (int)((w->tgt_rel[1][x] >> y) & 1U);
                    /* Train balanced: always update positives, 1/4 negatives */
                    if (!yt && (xorshift64star(&rng) & 3ULL) != 0ULL) continue;
                    int half = nc >> 1;
                    int vote = 0;
                    uint8_t fired[MAX_CLAUSES];
                    for (int c = 0; c < nc; c++) {
                        int hit = ((((~xbits) & pt->inc_pos[c]) | (xbits & pt->inc_neg[c])) == 0ULL);
                        fired[c] = (uint8_t)hit;
                        if (hit) vote += (c < half) ? 1 : -1;
                    }
                    int T = 4;
                    int vc = (vote > T) ? T : ((vote < -T) ? -T : vote);
                    int num = yt ? (T - vc) : (T + vc);
                    if (num <= 0) continue;
                    for (int c = 0; c < nc; c++) {
                        if ((int)(xorshift64star(&rng) % (uint64_t)(2 * T)) >= num) continue;
                        int is_p = (c < half);
                        int do_t1 = (yt && is_p) || (!yt && !is_p);
                        if (do_t1) {
                            if (fired[c]) {
                                for (int f = 0; f < 64; f++) {
                                    uint64_t b = (xbits >> f) & 1ULL;
                                    uint64_t r = xorshift64star(&rng);
                                    if (b) {
                                        if (pt->ta_pos[c][f] < 127) { pt->ta_pos[c][f]++; if (pt->ta_pos[c][f] == 0) pt->inc_pos[c] |= (1ULL << f); }
                                        if ((r & 7ULL) == 0ULL && pt->ta_neg[c][f] > -127) { pt->ta_neg[c][f]--; if (pt->ta_neg[c][f] == -1) pt->inc_neg[c] &= ~(1ULL << f); }
                                    } else {
                                        if (pt->ta_neg[c][f] < 127) { pt->ta_neg[c][f]++; if (pt->ta_neg[c][f] == 0) pt->inc_neg[c] |= (1ULL << f); }
                                        if ((r & 7ULL) == 0ULL && pt->ta_pos[c][f] > -127) { pt->ta_pos[c][f]--; if (pt->ta_pos[c][f] == -1) pt->inc_pos[c] &= ~(1ULL << f); }
                                    }
                                }
                            } else {
                                for (int f = 0; f < 64; f++) {
                                    uint64_t r = xorshift64star(&rng);
                                    if ((r & 7ULL) == 0ULL && pt->ta_pos[c][f] > -127) { pt->ta_pos[c][f]--; if (pt->ta_pos[c][f] == -1) pt->inc_pos[c] &= ~(1ULL << f); }
                                    if (((r >> 8) & 7ULL) == 0ULL && pt->ta_neg[c][f] > -127) { pt->ta_neg[c][f]--; if (pt->ta_neg[c][f] == -1) pt->inc_neg[c] &= ~(1ULL << f); }
                                }
                            }
                        } else if (fired[c]) {
                            for (int f = 0; f < 64; f++) {
                                uint64_t b = (xbits >> f) & 1ULL;
                                if (!b) { if (pt->ta_pos[c][f] < 0) { pt->ta_pos[c][f]++; if (pt->ta_pos[c][f] == 0) pt->inc_pos[c] |= (1ULL << f); } }
                                else    { if (pt->ta_neg[c][f] < 0) { pt->ta_neg[c][f]++; if (pt->ta_neg[c][f] == 0) pt->inc_neg[c] |= (1ULL << f); } }
                            }
                        }
                    }
                }
            }
        }
    }
    uint64_t train_ms = (now_ns() - t0) / 1000000ULL;

    size_t bytes = 56ULL * (size_t)nc * 64ULL * 2ULL;
    printf("TASK=prop_ctrl\n");
    printf("MODEL_BYTES=%zu\n", bytes);
    printf("TRAIN_MS=%llu\n", (unsigned long long)train_ms);

    const World *sets[2] = {test_id, test_d6};
    const char *tags[2]  = {"Prop_NorthOf_ID8_K1", "Prop_NorthOf_OODDepth8_K1"};
    for (int si = 0; si < 2; si++) {
        EvalMetrics em;
        memset(&em, 0, sizeof(em));
        em.n_worlds = 256;
        uint64_t e0 = now_ns();
        for (int wi = 0; wi < 256; wi++) {
            const World *w = &sets[si][wi];
            uint64_t xbits = pack_8x8(w->rel[1]);
            for (int x = 0; x < 8; x++) {
                for (int y = 0; y < 8; y++) {
                    if (x == y) continue;
                    const PropTM *pt = &heads[x * 8 + y];
                    int half = nc >> 1, vote = 0;
                    for (int c = 0; c < nc; c++) {
                        if ((((~xbits) & pt->inc_pos[c]) | (xbits & pt->inc_neg[c])) == 0ULL) {
                            vote += (c < half) ? 1 : -1;
                        }
                    }
                    int p = (vote >= 1);
                    int t = (int)((w->tgt_rel[1][x] >> y) & 1U);
                    if (t) {
                        if (p) em.tp++; else em.fn++;
                        uint8_t dd = w->dist[1][x][y];
                        if (dd < 16U) { em.pos_by_d[dd]++; if (p) em.hit_by_d[dd]++; }
                    } else {
                        if (p) em.fp++; else em.tn++;
                    }
                }
            }
        }
        em.eval_ns = now_ns() - e0;
        em.ticks_sum = 256;
        print_eval_line(tags[si], &em);
    }
}

/* ---------- CLI ---------- */

int main(int argc, char **argv) {
    const char *task = "multi_logic";
    int n_train = 800;
    int epochs = 4;
    int n_clauses = 32;
    int train_K = 6;
    int credit_mode = 1;
    int n_hidden = 2;
    int latent_mode = 2;
    int monotone_mode = 0;
    uint64_t seed = 42ULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--task") == 0 && i + 1 < argc) task = argv[++i];
        else if (strcmp(argv[i], "--train-worlds") == 0 && i + 1 < argc) n_train = atoi(argv[++i]);
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) epochs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--clauses") == 0 && i + 1 < argc) n_clauses = atoi(argv[++i]);
        else if (strcmp(argv[i], "--train-k") == 0 && i + 1 < argc) train_K = atoi(argv[++i]);
        else if (strcmp(argv[i], "--credit") == 0 && i + 1 < argc) credit_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--hidden") == 0 && i + 1 < argc) n_hidden = atoi(argv[++i]);
        else if (strcmp(argv[i], "--latent-mode") == 0 && i + 1 < argc) latent_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--monotone") == 0 && i + 1 < argc) monotone_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else {
            fprintf(stderr, "Unknown arg: %s\n", argv[i]);
            return 1;
        }
    }

    if (n_clauses < 4 || n_clauses > MAX_CLAUSES || (n_clauses & 1)) {
        fprintf(stderr, "ERROR: --clauses must be even in [4, %d]\n", MAX_CLAUSES);
        return 1;
    }

    if (strcmp(task, "multi_logic") == 0) {
        run_exp_multi_logic(n_train, epochs, n_clauses, seed);
    } else if (strcmp(task, "e2e_reach") == 0) {
        run_exp_e2e_reach(n_train, epochs, train_K, credit_mode, n_clauses, seed);
    } else if (strcmp(task, "latent_rbg") == 0) {
        run_exp_latent(0, n_train, epochs, n_hidden, latent_mode, n_clauses, seed);
    } else if (strcmp(task, "latent_mod3") == 0) {
        run_exp_latent(1, n_train, epochs, n_hidden, latent_mode, n_clauses, seed);
    } else if (strcmp(task, "defeasible") == 0) {
        run_exp_defeasible(n_train, epochs, monotone_mode, n_clauses, seed);
    } else if (strcmp(task, "prop_ctrl") == 0) {
        run_exp_prop_ctrl(n_train, epochs, seed);
    } else {
        fprintf(stderr, "Unknown --task: %s\n", task);
        return 1;
    }
    return 0;
}
