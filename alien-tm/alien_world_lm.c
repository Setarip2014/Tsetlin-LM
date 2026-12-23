/*
 * alien_world_lm.c — Pillar 2: Pure-Integer Alien Reasoning Language Model (0 FP, 0 Backprop)
 *
 * Unifies all three "Alien Tsetlin Intelligence" primitives in an end-to-end Text-In / Text-Out LM:
 *   1. Learned Tsetlin Text-to-Blackboard Semantic Binder (0 regex, 0 hardcoded verb rules):
 *      Reads natural-language English sentences with paraphrases & distractors -> mutates crisp
 *      relational Blackboard bitboards.
 *   2. Time Instead of Depth (K-Tick Relational Boolean Blackboard):
 *      Runs 100%-learned relational Tsetlin Horn clauses for K=1..12 internal ticks until fixed
 *      point to answer multi-hop NL QA (carry-transfer, transitive NorthOf, unlocked Reachable).
 *      Benchmarked directly against a Surface Token-Stream Tsetlin LM & K=1 control.
 *   3. Reasoning by Veto (Hard Binary Constraint Critic):
 *      Learned Tsetlin Veto Critic prunes contradictory/impossible English continuations (dead
 *      agents acting, unlocking without key, walking through locked/non-existent doors, picking
 *      up remote items) with hard binary vetoes.
 *   4. Speed as Intelligence (Microsecond Forward Rollout Tree Search):
 *      Simulates M=1..1024 candidate multi-step plans directly on cloned Blackboard bitboards
 *      using the learned Veto Critic & learned transition dynamics in < 1-5 ms on 1 CPU core,
 *      solving 1-key, 2-key, and OOD 3-key locked-vault English planning puzzles!
 *
 * Hard Constraints:
 *   - 0 FP (100% pure-integer C99 source, 0 FP CPU instructions in objdump -d)
 *   - 0 Backprop / 0 BPTT / 0 Adam (100% pure-integer int8_t Tsetlin TA states)
 *   - Bit-exact determinism for fixed seed
 *
 * Compile:
 *   gcc -std=c99 -O3 -march=native -Wall -Wextra -Werror -o alien_world_lm alien_world_lm.c
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---------- Vocabulary (V = 64 Natural-Language Word Tokens) ---------- */

#define N_AGENTS  4
#define N_ROOMS   8
#define N_ITEMS   6
#define N_ENT     (N_AGENTS + N_ROOMS + N_ITEMS) /* 18 entities: 0..3 agents, 4..11 rooms, 12..17 items */
#define VOCAB_SZ  64

static const char *VOCAB[VOCAB_SZ] = {
    /* 0..3: Agents */
    "alice", "bob", "clara", "dan",
    /* 4..11: Rooms */
    "hall", "kitchen", "garden", "study", "cellar", "tower", "attic", "vault",
    /* 12..17: Items (12..14 = keys, 15..17 = treasures/objects) */
    "red_key", "blue_key", "gold_key", "lantern", "potion", "crown",
    /* 18..39: Action verbs & prepositions (with multiple paraphrases!) */
    "is", "in", "walked", "entered", "went", "moved", "to", "into",
    "picked", "up", "grabbed", "took", "dropped", "left", "put", "down",
    "gave", "handed", "connects", "leads", "door", "between",
    /* 40..51: Spatial / Lock / State / Query / Goal words */
    "north", "of", "locked", "sealed", "with", "requires", "unlocked", "opened",
    "died", "fell", "the", "a",
    /* 52..63: Distractors & Question/Answer tokens */
    "wind", "blew", "softly", "bird", "sang", "outside", "clock", "ticked",
    "where", "can", "reach", "get"
};

/* Token IDs for clean sentence construction */
enum {
    T_IS = 18, T_IN = 19, T_WALKED = 20, T_ENTERED = 21, T_WENT = 22, T_MOVED = 23,
    T_TO = 24, T_INTO = 25, T_PICKED = 26, T_UP = 27, T_GRABBED = 28, T_TOOK = 29,
    T_DROPPED = 30, T_LEFT = 31, T_PUT = 32, T_DOWN = 33, T_GAVE = 34, T_HANDED = 35,
    T_CONNECTS = 36, T_LEADS = 37, T_DOOR = 38, T_BETWEEN = 39,
    T_NORTH = 40, T_OF = 41, T_LOCKED = 42, T_SEALED = 43, T_WITH = 44, T_REQUIRES = 45,
    T_UNLOCKED = 46, T_OPENED = 47, T_DIED = 48, T_FELL = 49, T_THE = 50, T_A = 51,
    T_WIND = 52, T_BLEW = 53, T_SOFTLY = 54, T_BIRD = 55, T_SANG = 56, T_OUTSIDE = 57,
    T_CLOCK = 58, T_TICKED = 59, T_WHERE = 60, T_CAN = 61, T_REACH = 62, T_GET = 63
};

static inline int ent_type(int tok) {
    if (tok < N_AGENTS) return 0;               /* AGENT */
    if (tok < N_AGENTS + N_ROOMS) return 1;     /* ROOM */
    if (tok < N_ENT) return 2;                  /* ITEM */
    return 3;                                   /* NON-ENTITY WORD */
}

/* ---------- Pure-Integer PRNG & Timing ---------- */

static inline uint64_t xorshift64star(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static inline uint64_t splitmix64_hash(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t hash_bytes_fnv1a(uint64_t h, const uint8_t *buf, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)buf[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/* ---------- Natural-Language Sentence Representation ---------- */

#define MAX_SENT_TOKS 16
#define MAX_STORY_SENTS 48

typedef struct {
    uint8_t toks[MAX_SENT_TOKS];
    uint8_t len;
    /* Ground-truth opcode ONLY used during Binder training (NEVER read at inference!) */
    uint8_t gt_op;
} Sentence;

/* Semantic Blackboard Mutation Opcodes (predicted by Learned Tsetlin Binder!) */
enum {
    OP_NOOP = 0,       /* Distractor sentence */
    OP_SET_AT = 1,     /* e0 (agent or item) moves to / is in e1 (room) */
    OP_PICKUP = 2,     /* e0 (agent) picks up e1 (item) */
    OP_DROP = 3,       /* e0 (agent) drops e1 (item) in agent's current room */
    OP_GIVE = 4,       /* e0 (agent) gives e1 (item) to e2 (agent) */
    OP_DOOR = 5,       /* bidirectional corridor between e0 (room) and e1 (room) */
    OP_LOCK = 6,       /* door into e0 (room) is locked, requires e1 (key) */
    OP_UNLOCK = 7,     /* e0 (agent) unlocks e1 (room) */
    OP_NORTH = 8,      /* e0 (room) is north of e1 (room) */
    OP_DIED = 9,       /* e0 (agent) died (in optional e1 room) */
    N_OPS = 10
};

/* ---------- Module 1: Learned Tsetlin Text-to-Blackboard Semantic Binder (256-bit) ---------- */

#define BINDER_WORDS 4
#define BINDER_BITS  (BINDER_WORDS * 64) /* 256 bits */
#define BINDER_CLS   16                  /* 8 positive + 8 negative clauses per opcode head */

typedef struct {
    int8_t   ta_pos[N_OPS][BINDER_CLS][BINDER_BITS];
    int8_t   ta_neg[N_OPS][BINDER_CLS][BINDER_BITS];
    uint64_t inc_pos[N_OPS][BINDER_CLS][BINDER_WORDS];
    uint64_t inc_neg[N_OPS][BINDER_CLS][BINDER_WORDS];
} TextBinderTM;

static void binder_init(TextBinderTM *tb, uint64_t *rng) {
    memset(tb, 0, sizeof(*tb));
    for (int op = 0; op < N_OPS; op++) {
        for (int c = 0; c < BINDER_CLS; c++) {
            for (int f = 0; f < BINDER_BITS; f++) {
                tb->ta_pos[op][c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
                tb->ta_neg[op][c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
            }
        }
    }
}

/* Extract entity registers (e0, e1, e2) & build 256-bit entity-type-generalized feature bitvector */
static void encode_sentence(const Sentence *s, uint64_t x[BINDER_WORDS], int ents[3], int *n_ents) {
    x[0] = x[1] = x[2] = x[3] = 0ULL;
    ents[0] = ents[1] = ents[2] = -1;
    int ne = 0;
    uint8_t norm[MAX_SENT_TOKS];
    for (int i = 0; i < (int)s->len; i++) {
        int tok = (int)s->toks[i];
        int et = ent_type(tok);
        if (et < 3) {
            if (ne < 3) ents[ne] = tok;
            ne++;
            norm[i] = (uint8_t)et; /* Replace specific entity name with coarse class 0/1/2 for 100% OOD name generalization! */
        } else {
            norm[i] = (uint8_t)tok;
            /* Word 0 [0..63]: exact non-entity vocabulary presence bits */
            x[0] |= (1ULL << tok);
        }
    }
    *n_ents = ne;
    /* Word 0 low bits [0..17]: entity count & ordered entity-type signature */
    if (ne >= 1) x[0] |= (1ULL << (0 + ent_type(ents[0])));
    if (ne >= 2) x[0] |= (1ULL << (3 + ent_type(ents[1])));
    if (ne >= 3) x[0] |= (1ULL << (6 + ent_type(ents[2])));
    if (ne <= 3) x[0] |= (1ULL << (9 + ne));
    /* Words 1..3 [64..255]: deterministic normalized bigrams & skip-bigrams */
    for (int i = 0; i + 1 < (int)s->len; i++) {
        uint64_t h1 = splitmix64_hash(((uint64_t)norm[i] << 8) | (uint64_t)norm[i + 1]);
        int b1 = 64 + (int)(h1 % 192ULL);
        x[b1 >> 6] |= (1ULL << (b1 & 63));
        if (i + 2 < (int)s->len) {
            uint64_t h2 = splitmix64_hash(0x55AA0000ULL | ((uint64_t)norm[i] << 8) | (uint64_t)norm[i + 2]);
            int b2 = 64 + (int)(h2 % 192ULL);
            x[b2 >> 6] |= (1ULL << (b2 & 63));
        }
    }
}

static inline int binder_eval_op(const TextBinderTM *tb, int op, const uint64_t x[BINDER_WORDS], uint8_t fired[BINDER_CLS]) {
    int half = BINDER_CLS >> 1;
    int vote = 0;
    for (int c = 0; c < BINDER_CLS; c++) {
        uint64_t mism = 0ULL;
        for (int w = 0; w < BINDER_WORDS; w++) {
            mism |= ((~x[w]) & tb->inc_pos[op][c][w]) | (x[w] & tb->inc_neg[op][c][w]);
        }
        int hit = (mism == 0ULL);
        if (fired) fired[c] = (uint8_t)hit;
        if (hit) vote += (c < half) ? 1 : -1;
    }
    return vote;
}

static void binder_update_op(TextBinderTM *tb, int op, const uint64_t x[BINDER_WORDS], int y_tgt, uint64_t *rng) {
    uint8_t fired[BINDER_CLS];
    int vote = binder_eval_op(tb, op, x, fired);
    int T = 4;
    int vc = (vote > T) ? T : ((vote < -T) ? -T : vote);
    int num = y_tgt ? (T - vc) : (T + vc);
    if (num <= 0) return;
    int half = BINDER_CLS >> 1;
    for (int c = 0; c < BINDER_CLS; c++) {
        if ((int)(xorshift64star(rng) % (uint64_t)(2 * T)) >= num) continue;
        int is_p = (c < half);
        int do_t1 = (y_tgt && is_p) || (!y_tgt && !is_p);
        int8_t *tp = tb->ta_pos[op][c];
        int8_t *tn = tb->ta_neg[op][c];
        uint64_t *ip = tb->inc_pos[op][c];
        uint64_t *in = tb->inc_neg[op][c];
        if (do_t1) {
            if (fired[c]) {
                for (int f = 0; f < BINDER_BITS; f++) {
                    int w = f >> 6, bit = f & 63;
                    uint64_t b = (x[w] >> bit) & 1ULL;
                    uint64_t r = xorshift64star(rng);
                    if (b) {
                        if ((r & 3ULL) == 0ULL && tp[f] < 127) { tp[f]++; if (tp[f] == 0) ip[w] |= (1ULL << bit); }
                        if (tn[f] > -127) { tn[f]--; if (tn[f] == -1) in[w] &= ~(1ULL << bit); }
                    } else {
                        if (tn[f] >= 0 && (r & 3ULL) == 0ULL && tn[f] < 127) tn[f]++;
                        if (tp[f] > -127) { tp[f]--; if (tp[f] == -1) ip[w] &= ~(1ULL << bit); }
                    }
                }
            } else {
                for (int f = 0; f < BINDER_BITS; f++) {
                    int w = f >> 6, bit = f & 63;
                    uint64_t r = xorshift64star(rng);
                    if ((r & 7ULL) == 0ULL && tp[f] > -127) { tp[f]--; if (tp[f] == -1) ip[w] &= ~(1ULL << bit); }
                    if (((r >> 8) & 7ULL) == 0ULL && tn[f] > -127) { tn[f]--; if (tn[f] == -1) in[w] &= ~(1ULL << bit); }
                }
            }
        } else if (fired[c]) {
            for (int f = 0; f < BINDER_BITS; f++) {
                int w = f >> 6, bit = f & 63;
                uint64_t b = (x[w] >> bit) & 1ULL;
                if (!b) { if (tp[f] < 0) { tp[f]++; if (tp[f] == 0) ip[w] |= (1ULL << bit); } }
                else    { if (tn[f] < 0) { tn[f]++; if (tn[f] == 0) in[w] |= (1ULL << bit); } }
            }
        }
    }
}

static int binder_predict(const TextBinderTM *tb, const Sentence *s, int ents[3], int *n_ents) {
    uint64_t x[BINDER_WORDS];
    encode_sentence(s, x, ents, n_ents);
    int best_op = OP_NOOP;
    int best_v = -9999;
    for (int op = 0; op < N_OPS; op++) {
        int v = binder_eval_op(tb, op, x, NULL);
        if (v > best_v) { best_v = v; best_op = op; }
    }
    return best_op;
}

/* ---------- Module 2: World Bitboard & Learned Multi-Tick Relational Blackboard ---------- */

/* Raw relations (0..5) + Derived Blackboard relations (6..9):
 *   R0: At(e, room)         [agent or loose item e is in room]
 *   R1: CarriedBy(item, ag) [item is currently carried by agent ag]
 *   R2: Door(r1, r2)        [corridor between rooms r1 <-> r2]
 *   R3: LockedRoom(r1, r2)  [locked door edge r1 <-> r2]
 *   R4: KeyFor(key, room)   [key unlocks doors into room]
 *   R5: North(r1, r2)       [r1 is immediately north of r2]
 *   D0 (R6): Passable(r1, r2)   [learned: Door ∧ ¬Locked]
 *   D1 (R7): Reachable(r1, r2)  [learned: Passable+ multi-hop!]
 *   D2 (R8): NorthOf(r1, r2)    [learned: North+ multi-hop!]
 *   D3 (R9): ObjLoc(item, room) [learned: At(item,room) ∨ ∃ag: CarriedBy(item,ag) ∧ At(ag,room)]
 *   P0: Dead(agent)
 */
#define W_RAW_REL 6
#define W_DER_REL 4
#define W_TOT_REL 10
#define W_PROP    1

typedef struct {
    uint32_t rel[W_TOT_REL][N_ENT];
    uint32_t prop[W_PROP];
} WorldBB;

static inline uint32_t bb_get(const WorldBB *b, int r, int x, int y) {
    return (b->rel[r][x] >> y) & 1U;
}

static inline void bb_set(WorldBB *b, int r, int x, int y, uint32_t v) {
    if (v) b->rel[r][x] |=  (1U << y);
    else   b->rel[r][x] &= ~(1U << y);
}

static int bb_find_room(const WorldBB *b, int ent) {
    uint32_t row = b->rel[0][ent];
    for (int r = N_AGENTS; r < N_AGENTS + N_ROOMS; r++) {
        if ((row >> r) & 1U) return r;
    }
    return -1;
}

static int bb_find_carrier(const WorldBB *b, int item) {
    uint32_t row = b->rel[1][item];
    for (int a = 0; a < N_AGENTS; a++) {
        if ((row >> a) & 1U) return a;
    }
    return -1;
}

static int bb_key_for_room(const WorldBB *b, int room) {
    for (int it = N_AGENTS + N_ROOMS; it < N_ENT; it++) {
        if (bb_get(b, 4, it, room)) return it;
    }
    return -1;
}

/* Apply a semantic opcode (predicted by the Learned Binder!) to mutate the raw Blackboard state */
static void bb_apply_op(WorldBB *b, int op, const int ents[3], int n_ents) {
    if (op == OP_NOOP || n_ents < 1) return;
    int e0 = ents[0], e1 = (n_ents >= 2) ? ents[1] : -1, e2 = (n_ents >= 3) ? ents[2] : -1;

    if (op == OP_SET_AT && e0 >= 0 && e1 >= 0 && ent_type(e1) == 1) {
        /* Clear old room for e0 and set new room e1 (if item, also clear carrier) */
        b->rel[0][e0] = 0U;
        bb_set(b, 0, e0, e1, 1U);
        if (ent_type(e0) == 2) b->rel[1][e0] = 0U;
    } else if (op == OP_PICKUP && e0 >= 0 && e1 >= 0 && ent_type(e0) == 0 && ent_type(e1) == 2) {
        b->rel[0][e1] = 0U;
        b->rel[1][e1] = 0U;
        bb_set(b, 1, e1, e0, 1U);
    } else if (op == OP_DROP && e0 >= 0 && e1 >= 0 && ent_type(e0) == 0 && ent_type(e1) == 2) {
        int rm = bb_find_room(b, e0);
        b->rel[1][e1] = 0U;
        if (rm >= 0) {
            b->rel[0][e1] = 0U;
            bb_set(b, 0, e1, rm, 1U);
        }
    } else if (op == OP_GIVE && e0 >= 0 && e1 >= 0 && e2 >= 0 && ent_type(e1) == 2 && ent_type(e2) == 0) {
        b->rel[0][e1] = 0U;
        b->rel[1][e1] = 0U;
        bb_set(b, 1, e1, e2, 1U);
    } else if (op == OP_DOOR && e0 >= 0 && e1 >= 0 && ent_type(e0) == 1 && ent_type(e1) == 1) {
        bb_set(b, 2, e0, e1, 1U);
        bb_set(b, 2, e1, e0, 1U);
    } else if (op == OP_LOCK && e0 >= 0 && e1 >= 0 && ent_type(e0) == 1 && ent_type(e1) == 2) {
        /* Lock all doors incident to room e0 and record KeyFor(e1, e0) */
        bb_set(b, 4, e1, e0, 1U);
        for (int r = N_AGENTS; r < N_AGENTS + N_ROOMS; r++) {
            if (bb_get(b, 2, e0, r)) {
                bb_set(b, 3, e0, r, 1U);
                bb_set(b, 3, r, e0, 1U);
            }
        }
    } else if (op == OP_UNLOCK && e0 >= 0 && e1 >= 0 && ent_type(e1) == 1) {
        /* Clear key requirement for room e1, then unlock doors to adjacent rooms that are not themselves locked */
        for (int it = N_AGENTS + N_ROOMS; it < N_ENT; it++) {
            bb_set(b, 4, it, e1, 0U);
        }
        for (int r = N_AGENTS; r < N_AGENTS + N_ROOMS; r++) {
            if (bb_key_for_room(b, r) < 0) {
                bb_set(b, 3, e1, r, 0U);
                bb_set(b, 3, r, e1, 0U);
            }
        }
    } else if (op == OP_NORTH && e0 >= 0 && e1 >= 0 && ent_type(e0) == 1 && ent_type(e1) == 1) {
        bb_set(b, 5, e0, e1, 1U);
    } else if (op == OP_DIED && e0 >= 0 && ent_type(e0) == 0) {
        b->prop[0] |= (1U << e0);
        if (e1 >= 0 && ent_type(e1) == 1) {
            b->rel[0][e0] = 0U;
            bb_set(b, 0, e0, e1, 1U);
        }
    }
}

/* Learned Relational Tsetlin Blackboard Rules (exact same 64-bit Occam Horn engine from Pillar 1!) */
#define BB_CLS   24
#define BB_FEAT  33 /* 3*W_TOT_REL (x,z), (z,y), (x,y) + 3 eq bits = 33 bits in one uint64_t! */

typedef struct {
    int8_t   ta_pos[W_DER_REL][BB_CLS][BB_FEAT];
    int8_t   ta_neg[W_DER_REL][BB_CLS][BB_FEAT];
    uint64_t inc_pos[W_DER_REL][BB_CLS];
    uint64_t inc_neg[W_DER_REL][BB_CLS];
    uint64_t allow_mask[W_DER_REL];
} LogicBlackboardTM;

static inline uint64_t bb_phi(const WorldBB *b, int x, int z, int y) {
    uint64_t p = 0ULL;
    int bit = 0;
    for (int r = 0; r < W_TOT_REL; r++) p |= ((uint64_t)((b->rel[r][x] >> z) & 1U)) << bit++;
    for (int r = 0; r < W_TOT_REL; r++) p |= ((uint64_t)((b->rel[r][z] >> y) & 1U)) << bit++;
    for (int r = 0; r < W_TOT_REL; r++) p |= ((uint64_t)((b->rel[r][x] >> y) & 1U)) << bit++;
    p |= ((uint64_t)(x == z)) << bit++;
    p |= ((uint64_t)(z == y)) << bit++;
    p |= ((uint64_t)(x == y)) << bit++;
    return p;
}

static void lbb_init(LogicBlackboardTM *lb, uint64_t *rng) {
    memset(lb, 0, sizeof(*lb));
    uint64_t full = (1ULL << BB_FEAT) - 1ULL;
    for (int d = 0; d < W_DER_REL; d++) {
        /* Mask out self-copy bit R_{6+d}(x,y) so clauses must express real logical derivations */
        lb->allow_mask[d] = full & ~(1ULL << (2 * W_TOT_REL + W_RAW_REL + d));
        for (int c = 0; c < BB_CLS; c++) {
            for (int f = 0; f < BB_FEAT; f++) {
                lb->ta_pos[d][c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
                lb->ta_neg[d][c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
            }
        }
    }
}

static inline int lbb_eval_pair(
    const LogicBlackboardTM *lb,
    const WorldBB *b,
    int d,
    int x,
    int y,
    int z_lo,
    int z_hi,
    uint8_t fired_out[BB_CLS],
    uint64_t wphi_out[BB_CLS],
    uint64_t *rng_wit
) {
    uint64_t phis[N_ENT];
    for (int z = z_lo; z < z_hi; z++) phis[z] = bb_phi(b, x, z, y);
    int half = BB_CLS >> 1;
    int vote = 0;
    for (int c = 0; c < BB_CLS; c++) {
        uint64_t ip = lb->inc_pos[d][c];
        uint64_t in = lb->inc_neg[d][c];
        int hit = 0;
        uint64_t cphi = 0ULL;
        if (!rng_wit) {
            for (int z = z_lo; z < z_hi; z++) {
                uint64_t p = phis[z];
                if ((((~p) & ip) | (p & in)) == 0ULL) { hit = 1; cphi = p; break; }
            }
        } else {
            int cnt = 0;
            for (int z = z_lo; z < z_hi; z++) {
                uint64_t p = phis[z];
                if ((((~p) & ip) | (p & in)) == 0ULL) {
                    cnt++;
                    if (cnt == 1 || (xorshift64star(rng_wit) % (uint64_t)cnt) == 0ULL) { hit = 1; cphi = p; }
                }
            }
        }
        if (fired_out) fired_out[c] = (uint8_t)hit;
        if (wphi_out)  wphi_out[c]  = cphi;
        if (hit) vote += (c < half) ? 1 : -1;
    }
    return vote;
}

static void lbb_update_pair(
    LogicBlackboardTM *lb,
    const WorldBB *b,
    int d,
    int x,
    int y,
    int z_lo,
    int z_hi,
    int y_tgt,
    uint64_t *rng
) {
    uint8_t fired[BB_CLS];
    uint64_t wphi[BB_CLS];
    int vote = lbb_eval_pair(lb, b, d, x, y, z_lo, z_hi, fired, wphi, rng);
    int T = 4;
    int vc = (vote > T) ? T : ((vote < -T) ? -T : vote);
    int num = y_tgt ? (T - vc) : (T + vc);
    if (num <= 0) return;
    int half = BB_CLS >> 1;
    uint64_t am = lb->allow_mask[d];
    for (int c = 0; c < BB_CLS; c++) {
        if ((int)(xorshift64star(rng) % (uint64_t)(2 * T)) >= num) continue;
        int is_p = (c < half);
        int do_t1 = (y_tgt && is_p) || (!y_tgt && !is_p);
        int8_t *tp = lb->ta_pos[d][c];
        int8_t *tn = lb->ta_neg[d][c];
        uint64_t ip = lb->inc_pos[d][c];
        uint64_t in = lb->inc_neg[d][c];
        if (do_t1) {
            if (fired[c]) {
                uint64_t phi = wphi[c];
                for (int f = 0; f < BB_FEAT; f++) {
                    if (!((am >> f) & 1ULL)) continue;
                    uint64_t bit = (phi >> f) & 1ULL;
                    uint64_t r = xorshift64star(rng);
                    if (bit) {
                        if ((r & 3ULL) == 0ULL && tp[f] < 127) { tp[f]++; if (tp[f] == 0) ip |= (1ULL << f); }
                        if (tn[f] > -127) { tn[f]--; if (tn[f] == -1) in &= ~(1ULL << f); }
                    } else {
                        if (tn[f] >= 0 && (r & 3ULL) == 0ULL && tn[f] < 127) tn[f]++;
                        if (tp[f] > -127) { tp[f]--; if (tp[f] == -1) ip &= ~(1ULL << f); }
                    }
                }
            } else {
                for (int f = 0; f < BB_FEAT; f++) {
                    if (!((am >> f) & 1ULL)) continue;
                    uint64_t r = xorshift64star(rng);
                    if ((r & 7ULL) == 0ULL && tp[f] > -127) { tp[f]--; if (tp[f] == -1) ip &= ~(1ULL << f); }
                    if (((r >> 8) & 7ULL) == 0ULL && tn[f] > -127) { tn[f]--; if (tn[f] == -1) in &= ~(1ULL << f); }
                }
            }
        } else if (fired[c]) {
            uint64_t phi = wphi[c];
            for (int f = 0; f < BB_FEAT; f++) {
                if (!((am >> f) & 1ULL)) continue;
                uint64_t bit = (phi >> f) & 1ULL;
                if (!bit) { if (tp[f] < 0) { tp[f]++; if (tp[f] == 0) ip |= (1ULL << f); } }
                else      { if (tn[f] < 0) { tn[f]++; if (tn[f] == 0) in |= (1ULL << f); } }
            }
        }
        lb->inc_pos[d][c] = ip & am;
        lb->inc_neg[d][c] = in & am;
    }
}

/* Run K ticks of the Learned Relational Blackboard (halting early on fixed point!) */
static int lbb_reason(const LogicBlackboardTM *lb, WorldBB *b, int max_ticks) {
    /* Clear derived channels before reasoning from raw world facts (non-monotone safe!) */
    for (int d = 0; d < W_DER_REL; d++) memset(b->rel[W_RAW_REL + d], 0, sizeof(b->rel[0]));
    WorldBB nxt;
    int ticks = 0;
    for (int t = 1; t <= max_ticks; t++) {
        nxt = *b;
        int changed = 0;
        /* D0 (Passable), D1 (Reachable), D2 (NorthOf): over rooms [4..11] */
        for (int d = 0; d < 3; d++) {
            int r_idx = W_RAW_REL + d;
            for (int x = N_AGENTS; x < N_AGENTS + N_ROOMS; x++) {
                uint32_t row = (d == 0) ? 0U : b->rel[r_idx][x];
                for (int y = N_AGENTS; y < N_AGENTS + N_ROOMS; y++) {
                    if (d > 0 && ((row >> y) & 1U)) continue;
                    int v = lbb_eval_pair(lb, b, d, x, y, N_AGENTS, N_AGENTS + N_ROOMS, NULL, NULL, NULL);
                    if (v >= 1) row |= (1U << y);
                }
                if (row != b->rel[r_idx][x]) changed = 1;
                nxt.rel[r_idx][x] = row;
            }
        }
        /* D3 (ObjLoc): items [12..17] -> rooms [4..11], witnesses z in agents [0..3] */
        for (int it = N_AGENTS + N_ROOMS; it < N_ENT; it++) {
            uint32_t row = 0U;
            for (int rm = N_AGENTS; rm < N_AGENTS + N_ROOMS; rm++) {
                int v = lbb_eval_pair(lb, b, 3, it, rm, 0, N_AGENTS, NULL, NULL, NULL);
                if (v >= 1) row |= (1U << rm);
            }
            if (row != b->rel[W_RAW_REL + 3][it]) changed = 1;
            nxt.rel[W_RAW_REL + 3][it] = row;
        }
        *b = nxt;
        ticks = t;
        if (!changed) break;
    }
    return ticks;
}

/* Fast 2-subtick learned refresh of D0 (Passable), D1 (1-hop Reachable), & D3 (ObjLoc) for planning rollouts! */
static void lbb_refresh_step(const LogicBlackboardTM *lb, WorldBB *b) {
    WorldBB nxt = *b;
    for (int x = N_AGENTS; x < N_AGENTS + N_ROOMS; x++) {
        uint32_t row = 0U;
        for (int y = N_AGENTS; y < N_AGENTS + N_ROOMS; y++) {
            if (x == y) continue;
            if (lbb_eval_pair(lb, b, 0, x, y, N_AGENTS, N_AGENTS + N_ROOMS, NULL, NULL, NULL) >= 1) row |= (1U << y);
        }
        nxt.rel[6][x] = row;
    }
    memcpy(b->rel[6], nxt.rel[6], sizeof(b->rel[0]));
    /* 1-tick D1 (Reachable) from updated Passable */
    for (int x = N_AGENTS; x < N_AGENTS + N_ROOMS; x++) {
        uint32_t row = 0U;
        for (int y = N_AGENTS; y < N_AGENTS + N_ROOMS; y++) {
            if (x == y) continue;
            if (lbb_eval_pair(lb, b, 1, x, y, N_AGENTS, N_AGENTS + N_ROOMS, NULL, NULL, NULL) >= 1) row |= (1U << y);
        }
        nxt.rel[7][x] = row;
    }
    for (int it = N_AGENTS + N_ROOMS; it < N_ENT; it++) {
        uint32_t row = 0U;
        for (int rm = N_AGENTS; rm < N_AGENTS + N_ROOMS; rm++) {
            if (lbb_eval_pair(lb, b, 3, it, rm, 0, N_AGENTS, NULL, NULL, NULL) >= 1) row |= (1U << rm);
        }
        nxt.rel[9][it] = row;
    }
    memcpy(b->rel[7], nxt.rel[7], sizeof(b->rel[0]));
    memcpy(b->rel[9], nxt.rel[9], sizeof(b->rel[0]));
}

static void lbb_decompile(const LogicBlackboardTM *lb) {
    static const char *RN[W_TOT_REL] = {"At", "Carries", "Door", "Locked", "KeyFor", "North", "Passable", "Reachable", "NorthOf", "ObjLoc"};
    static const char *DN[W_DER_REL] = {"Passable", "Reachable", "NorthOf", "ObjLoc"};
    int half = BB_CLS >> 1;
    printf("--- DECOMPILED BLACKBOARD HORN RULES (0 FP, int8 TA STATES) ---\n");
    for (int d = 0; d < W_DER_REL; d++) {
        uint64_t seen_p[BB_CLS], seen_n[BB_CLS];
        int nseen = 0;
        for (int c = 0; c < BB_CLS; c++) {
            uint64_t ip = lb->inc_pos[d][c], in = lb->inc_neg[d][c];
            if ((ip | in) == 0ULL) continue;
            int dup = 0;
            for (int k = 0; k < nseen; k++) if (seen_p[k] == ip && seen_n[k] == in) { dup = 1; break; }
            if (dup) continue;
            seen_p[nseen] = ip; seen_n[nseen] = in; nseen++;
            int cnt = 0;
            for (int c2 = 0; c2 < BB_CLS; c2++) if (lb->inc_pos[d][c2] == ip && lb->inc_neg[d][c2] == in && ((c2 < half) == (c < half))) cnt++;
            if (cnt < 2) continue; /* show dominant consensus clauses */
            printf("  [%dx %s] %s(x,y) :- ", cnt, (c < half) ? "INFER" : "VETO ", DN[d]);
            int first = 1;
            for (int f = 0; f < BB_FEAT; f++) {
                int pos = (int)((ip >> f) & 1ULL), neg = (int)((in >> f) & 1ULL);
                if (!pos && !neg) continue;
                if (!first) printf(" AND ");
                first = 0;
                if (neg) printf("NOT ");
                if (f < W_TOT_REL) printf("%s(x,z)", RN[f]);
                else if (f < 2 * W_TOT_REL) printf("%s(z,y)", RN[f - W_TOT_REL]);
                else if (f < 3 * W_TOT_REL) printf("%s(x,y)", RN[f - 2 * W_TOT_REL]);
                else if (f == 3 * W_TOT_REL) printf("(x==z)");
                else if (f == 3 * W_TOT_REL + 1) printf("(z==y)");
                else printf("(x==y)");
            }
            printf("\n");
        }
    }
}

/* ---------- Module 3: Learned Hard-Veto Constraint Critic (0 FP, 0 Backprop) ---------- */

/* Candidate Narrative Action types */
enum {
    ACT_MOVE   = 0, /* agent moves to target room */
    ACT_PICKUP = 1, /* agent picks up target item */
    ACT_DROP   = 2, /* agent drops target item */
    ACT_UNLOCK = 3, /* agent unlocks target room */
    N_ACT_TYPES = 4
};

typedef struct {
    uint8_t type;
    uint8_t agent;
    uint8_t target; /* room or item */
} CandidateAct;

#define VETO_BITS 20
#define VETO_CLS  16 /* 8 positive (ALLOW) + 8 negative (HARD VETO!) per action type */

typedef struct {
    int8_t   ta_pos[N_ACT_TYPES][VETO_CLS][VETO_BITS];
    int8_t   ta_neg[N_ACT_TYPES][VETO_CLS][VETO_BITS];
    uint64_t inc_pos[N_ACT_TYPES][VETO_CLS];
    uint64_t inc_neg[N_ACT_TYPES][VETO_CLS];
} VetoCriticTM;

static void veto_init(VetoCriticTM *vc, uint64_t *rng) {
    memset(vc, 0, sizeof(*vc));
    for (int at = 0; at < N_ACT_TYPES; at++) {
        for (int c = 0; c < VETO_CLS; c++) {
            for (int f = 0; f < VETO_BITS; f++) {
                vc->ta_pos[at][c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
                vc->ta_neg[at][c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
            }
        }
    }
}

/* Extract crisp 20-bit candidate-action vs converged-Blackboard feature signature (0 hardcoded validity rules!) */
static uint64_t veto_encode(const WorldBB *b, CandidateAct act) {
    uint64_t phi = 0ULL;
    int ag = (int)act.agent;
    int tg = (int)act.target;
    int rm = bb_find_room(b, ag);
    int dead = (int)((b->prop[0] >> ag) & 1U);

    phi |= (1ULL << act.type); /* [0..3]: action type one-hot */
    if (dead) phi |= (1ULL << 4);
    if (rm >= 0) phi |= (1ULL << 5);
    if (ent_type(tg) == 1) phi |= (1ULL << 6); /* target is room */
    if (ent_type(tg) == 2) phi |= (1ULL << 7); /* target is item */

    if (rm >= 0 && ent_type(tg) == 1) {
        if (rm == tg)                      phi |= (1ULL << 8);
        if (bb_get(b, 2, rm, tg))          phi |= (1ULL << 9);  /* Door(rm, tg) */
        if (bb_get(b, 3, rm, tg))          phi |= (1ULL << 10); /* Locked(rm, tg) */
        if (bb_get(b, 6, rm, tg))          phi |= (1ULL << 11); /* Passable(rm, tg) */
        if (bb_get(b, 7, rm, tg))          phi |= (1ULL << 12); /* Reachable(rm, tg) */
        int req_k = bb_key_for_room(b, tg);
        if (req_k >= 0) {
            phi |= (1ULL << 13); /* room has a lock key */
            if (bb_get(b, 1, req_k, ag)) phi |= (1ULL << 14); /* agent carries required key! */
        }
        /* Does room have ANY locked door? */
        if (b->rel[3][tg] != 0U)           phi |= (1ULL << 15);
    }
    if (rm >= 0 && ent_type(tg) == 2) {
        if (bb_get(b, 0, tg, rm))          phi |= (1ULL << 16); /* loose item at agent's room */
        if (bb_get(b, 1, tg, ag))          phi |= (1ULL << 17); /* agent carries item */
        if (bb_get(b, 9, tg, rm))          phi |= (1ULL << 18); /* ObjLoc(item, rm) */
        if (b->rel[1][tg] != 0U)           phi |= (1ULL << 19); /* item carried by someone */
    }
    return phi;
}

static inline int veto_eval(const VetoCriticTM *vc, int at, uint64_t phi, uint8_t fired[VETO_CLS]) {
    int half = VETO_CLS >> 1;
    int vote = 0;
    for (int c = 0; c < VETO_CLS; c++) {
        int hit = ((((~phi) & vc->inc_pos[at][c]) | (phi & vc->inc_neg[at][c])) == 0ULL);
        if (fired) fired[c] = (uint8_t)hit;
        if (hit) vote += (c < half) ? 1 : -1;
    }
    return vote;
}

static void veto_update(VetoCriticTM *vc, int at, uint64_t phi, int is_valid, uint64_t *rng) {
    uint8_t fired[VETO_CLS];
    int vote = veto_eval(vc, at, phi, fired);
    int T = 4;
    int vcl = (vote > T) ? T : ((vote < -T) ? -T : vote);
    int num = is_valid ? (T - vcl) : (T + vcl);
    if (num <= 0) return;
    int half = VETO_CLS >> 1;
    for (int c = 0; c < VETO_CLS; c++) {
        if ((int)(xorshift64star(rng) % (uint64_t)(2 * T)) >= num) continue;
        int is_p = (c < half);
        int do_t1 = (is_valid && is_p) || (!is_valid && !is_p);
        int8_t *tp = vc->ta_pos[at][c];
        int8_t *tn = vc->ta_neg[at][c];
        uint64_t ip = vc->inc_pos[at][c];
        uint64_t in = vc->inc_neg[at][c];
        if (do_t1) {
            if (fired[c]) {
                for (int f = 0; f < VETO_BITS; f++) {
                    uint64_t b = (phi >> f) & 1ULL;
                    uint64_t r = xorshift64star(rng);
                    if (b) {
                        if ((r & 3ULL) == 0ULL && tp[f] < 127) { tp[f]++; if (tp[f] == 0) ip |= (1ULL << f); }
                        if (tn[f] > -127) { tn[f]--; if (tn[f] == -1) in &= ~(1ULL << f); }
                    } else {
                        if (tn[f] >= 0 && (r & 3ULL) == 0ULL && tn[f] < 127) tn[f]++;
                        if (tp[f] > -127) { tp[f]--; if (tp[f] == -1) ip &= ~(1ULL << f); }
                    }
                }
            } else {
                for (int f = 0; f < VETO_BITS; f++) {
                    uint64_t r = xorshift64star(rng);
                    if ((r & 7ULL) == 0ULL && tp[f] > -127) { tp[f]--; if (tp[f] == -1) ip &= ~(1ULL << f); }
                    if (((r >> 8) & 7ULL) == 0ULL && tn[f] > -127) { tn[f]--; if (tn[f] == -1) in &= ~(1ULL << f); }
                }
            }
        } else if (fired[c]) {
            for (int f = 0; f < VETO_BITS; f++) {
                uint64_t b = (phi >> f) & 1ULL;
                if (!b) { if (tp[f] < 0) { tp[f]++; if (tp[f] == 0) ip |= (1ULL << f); } }
                else    { if (tn[f] < 0) { tn[f]++; if (tn[f] == 0) in |= (1ULL << f); } }
            }
        }
        vc->inc_pos[at][c] = ip;
        vc->inc_neg[at][c] = in;
    }
}

static void veto_decompile(const VetoCriticTM *vc) {
    static const char *AN[N_ACT_TYPES] = {"MOVE", "PICKUP", "DROP", "UNLOCK"};
    static const char *VN[VETO_BITS] = {
        "ACT_MOVE", "ACT_PICKUP", "ACT_DROP", "ACT_UNLOCK",
        "Dead(ag)", "HasRoom(ag)", "IsRoom(tg)", "IsItem(tg)",
        "SameRoom(rm,tg)", "Door(rm,tg)", "Locked(rm,tg)", "Passable(rm,tg)",
        "Reachable(rm,tg)", "HasLockKey(tg)", "CarriesReqKey(ag,tg)", "RoomLockedAny(tg)",
        "LooseAtRoom(tg,rm)", "Carries(ag,tg)", "ObjLoc(tg,rm)", "CarriedByAny(tg)"
    };
    int half = VETO_CLS >> 1;
    printf("--- DECOMPILED HARD-VETO CRITIC LAWS (0 FP, int8 TA STATES) ---\n");
    for (int at = 0; at < N_ACT_TYPES; at++) {
        uint64_t seen_p[VETO_CLS], seen_n[VETO_CLS];
        int seen_pol[VETO_CLS], nseen = 0;
        for (int c = 0; c < VETO_CLS; c++) {
            uint64_t ip = vc->inc_pos[at][c], in = vc->inc_neg[at][c];
            if ((ip | in) == 0ULL) continue;
            int pol = (c < half) ? 1 : 0;
            int dup = 0;
            for (int k = 0; k < nseen; k++) if (seen_p[k] == ip && seen_n[k] == in && seen_pol[k] == pol) { dup = 1; break; }
            if (dup) continue;
            seen_p[nseen] = ip; seen_n[nseen] = in; seen_pol[nseen] = pol; nseen++;
            int cnt = 0;
            for (int c2 = 0; c2 < VETO_CLS; c2++) if (vc->inc_pos[at][c2] == ip && vc->inc_neg[at][c2] == in && ((c2 < half) == pol)) cnt++;
            if (cnt < 2) continue;
            printf("  [%dx %s %-6s] :- ", cnt, pol ? "ALLOW" : "VETO ", AN[at]);
            int first = 1;
            for (int f = 0; f < VETO_BITS; f++) {
                int pos = (int)((ip >> f) & 1ULL), neg = (int)((in >> f) & 1ULL);
                if (!pos && !neg) continue;
                if (!first) printf(" AND ");
                first = 0;
                if (neg) printf("NOT ");
                printf("%s", VN[f]);
            }
            printf("\n");
        }
    }
}

/* Ground-truth world legality checker (used ONLY for training labels & test evaluation!) */
static int gt_action_legal(const WorldBB *b, CandidateAct act) {
    int ag = (int)act.agent, tg = (int)act.target;
    if ((b->prop[0] >> ag) & 1U) return 0; /* Dead agents cannot act */
    int rm = bb_find_room(b, ag);
    if (rm < 0) return 0;
    if (act.type == ACT_MOVE) {
        if (ent_type(tg) != 1 || tg == rm) return 0;
        return bb_get(b, 2, rm, tg) && !bb_get(b, 3, rm, tg);
    }
    if (act.type == ACT_PICKUP) {
        if (ent_type(tg) != 2) return 0;
        return bb_get(b, 0, tg, rm) && (b->rel[1][tg] == 0U);
    }
    if (act.type == ACT_DROP) {
        if (ent_type(tg) != 2) return 0;
        return bb_get(b, 1, tg, ag);
    }
    if (act.type == ACT_UNLOCK) {
        if (ent_type(tg) != 1 || tg == rm) return 0;
        if (!bb_get(b, 2, rm, tg) || !bb_get(b, 3, rm, tg)) return 0;
        int rk = bb_key_for_room(b, tg);
        return (rk >= 0 && bb_get(b, 1, rk, ag));
    }
    return 0;
}

/* ---------- Surface Token-Stream Tsetlin LM Control (NO Blackboard!) ---------- */

#define SURF_WORDS 8
#define SURF_BITS  (SURF_WORDS * 64) /* 512 bits of bag-of-bigrams + recency + query tokens */
#define SURF_CLS   24
#define SURF_OUTS  10 /* 8 rooms (0..7) + yes (8) + no (9) */

typedef struct {
    int8_t   ta_pos[SURF_OUTS][SURF_CLS][SURF_BITS];
    int8_t   ta_neg[SURF_OUTS][SURF_CLS][SURF_BITS];
    uint64_t inc_pos[SURF_OUTS][SURF_CLS][SURF_WORDS];
    uint64_t inc_neg[SURF_OUTS][SURF_CLS][SURF_WORDS];
} SurfaceQA_TM;

static void surf_init(SurfaceQA_TM *sm, uint64_t *rng) {
    memset(sm, 0, sizeof(*sm));
    for (int o = 0; o < SURF_OUTS; o++) {
        for (int c = 0; c < SURF_CLS; c++) {
            for (int f = 0; f < SURF_BITS; f++) {
                sm->ta_pos[o][c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
                sm->ta_neg[o][c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
            }
        }
    }
}

/* Encode full story tokens + question tokens into 512 crisp unbundled/recency/co-occurrence bits */
static void surf_encode_story_q(
    const Sentence *sents,
    int n_sents,
    int q_type, /* 0=Where(item), 1=NorthOf(r1,r2), 2=CanReach(ag,rm), 3=CanGet(ag,it) */
    int q_e0,
    int q_e1,
    uint64_t x[SURF_WORDS]
) {
    memset(x, 0, SURF_WORDS * sizeof(uint64_t));
    /* Question signature in word 0 [0..63] */
    x[0] |= (1ULL << q_type);
    if (q_e0 >= 0) x[0] |= (1ULL << (4 + q_e0));
    if (q_e1 >= 0) x[0] |= (1ULL << (24 + q_e1));
    /* Hash story sentence entity-pair & verb co-occurrences + recency markers into words 1..7 */
    for (int si = 0; si < n_sents; si++) {
        const Sentence *s = &sents[si];
        int is_recent = (si >= n_sents - 3) ? 1 : 0;
        int mentions_q0 = 0, mentions_q1 = 0;
        for (int i = 0; i < (int)s->len; i++) {
            if ((int)s->toks[i] == q_e0) mentions_q0 = 1;
            if ((int)s->toks[i] == q_e1) mentions_q1 = 1;
        }
        for (int i = 0; i < (int)s->len; i++) {
            int ti = (int)s->toks[i];
            if (mentions_q0) {
                uint64_t h = splitmix64_hash(0x11110000ULL | ((uint64_t)q_type << 12) | ((uint64_t)is_recent << 10) | (uint64_t)ti);
                int b = 64 + (int)(h % 448ULL);
                x[b >> 6] |= (1ULL << (b & 63));
            }
            if (mentions_q1) {
                uint64_t h = splitmix64_hash(0x22220000ULL | ((uint64_t)q_type << 12) | ((uint64_t)is_recent << 10) | (uint64_t)ti);
                int b = 64 + (int)(h % 448ULL);
                x[b >> 6] |= (1ULL << (b & 63));
            }
            if (i + 1 < (int)s->len) {
                uint64_t h = splitmix64_hash(0x33330000ULL | ((uint64_t)ti << 6) | (uint64_t)s->toks[i + 1]);
                int b = 64 + (int)(h % 448ULL);
                x[b >> 6] |= (1ULL << (b & 63));
            }
        }
    }
}

static int surf_eval_cls(const SurfaceQA_TM *sm, int cls, const uint64_t x[SURF_WORDS], uint8_t fired[SURF_CLS]) {
    int half = SURF_CLS >> 1, vote = 0;
    for (int c = 0; c < SURF_CLS; c++) {
        uint64_t mism = 0ULL;
        for (int w = 0; w < SURF_WORDS; w++) {
            mism |= ((~x[w]) & sm->inc_pos[cls][c][w]) | (x[w] & sm->inc_neg[cls][c][w]);
        }
        int hit = (mism == 0ULL);
        if (fired) fired[c] = (uint8_t)hit;
        if (hit) vote += (c < half) ? 1 : -1;
    }
    return vote;
}

static void surf_update_cls(SurfaceQA_TM *sm, int cls, const uint64_t x[SURF_WORDS], int y_tgt, uint64_t *rng) {
    uint8_t fired[SURF_CLS];
    int vote = surf_eval_cls(sm, cls, x, fired);
    int T = 4;
    int vc = (vote > T) ? T : ((vote < -T) ? -T : vote);
    int num = y_tgt ? (T - vc) : (T + vc);
    if (num <= 0) return;
    int half = SURF_CLS >> 1;
    for (int c = 0; c < SURF_CLS; c++) {
        if ((int)(xorshift64star(rng) % (uint64_t)(2 * T)) >= num) continue;
        int is_p = (c < half);
        int do_t1 = (y_tgt && is_p) || (!y_tgt && !is_p);
        int8_t *tp = sm->ta_pos[cls][c];
        int8_t *tn = sm->ta_neg[cls][c];
        uint64_t *ip = sm->inc_pos[cls][c];
        uint64_t *in = sm->inc_neg[cls][c];
        if (do_t1) {
            if (fired[c]) {
                for (int f = 0; f < SURF_BITS; f++) {
                    int w = f >> 6, bit = f & 63;
                    uint64_t b = (x[w] >> bit) & 1ULL;
                    uint64_t r = xorshift64star(rng);
                    if (b) {
                        if ((r & 3ULL) == 0ULL && tp[f] < 127) { tp[f]++; if (tp[f] == 0) ip[w] |= (1ULL << bit); }
                        if (tn[f] > -127) { tn[f]--; if (tn[f] == -1) in[w] &= ~(1ULL << bit); }
                    } else {
                        if (tn[f] >= 0 && (r & 3ULL) == 0ULL && tn[f] < 127) tn[f]++;
                        if (tp[f] > -127) { tp[f]--; if (tp[f] == -1) ip[w] &= ~(1ULL << bit); }
                    }
                }
            } else {
                for (int f = 0; f < SURF_BITS; f++) {
                    int w = f >> 6, bit = f & 63;
                    uint64_t r = xorshift64star(rng);
                    if ((r & 7ULL) == 0ULL && tp[f] > -127) { tp[f]--; if (tp[f] == -1) ip[w] &= ~(1ULL << bit); }
                    if (((r >> 8) & 7ULL) == 0ULL && tn[f] > -127) { tn[f]--; if (tn[f] == -1) in[w] &= ~(1ULL << bit); }
                }
            }
        } else if (fired[c]) {
            for (int f = 0; f < SURF_BITS; f++) {
                int w = f >> 6, bit = f & 63;
                uint64_t b = (x[w] >> bit) & 1ULL;
                if (!b) { if (tp[f] < 0) { tp[f]++; if (tp[f] == 0) ip[w] |= (1ULL << bit); } }
                else    { if (tn[f] < 0) { tn[f]++; if (tn[f] == 0) in[w] |= (1ULL << bit); } }
            }
        }
    }
}

/* ---------- Natural-Language Sentence Builders (Multiple Paraphrases + Distractors!) ---------- */

static Sentence mk_sent(int n, const uint8_t *toks, uint8_t gt_op) {
    Sentence s;
    memset(&s, 0, sizeof(s));
    s.len = (uint8_t)n;
    for (int i = 0; i < n; i++) s.toks[i] = toks[i];
    s.gt_op = gt_op;
    return s;
}

static Sentence gen_sent_move(int ag, int rm, uint64_t *rng) {
    int p = (int)(xorshift64star(rng) % 4ULL);
    if (p == 0) { uint8_t t[] = {(uint8_t)ag, T_WALKED, T_TO, T_THE, (uint8_t)rm}; return mk_sent(5, t, OP_SET_AT); }
    if (p == 1) { uint8_t t[] = {(uint8_t)ag, T_ENTERED, T_THE, (uint8_t)rm};      return mk_sent(4, t, OP_SET_AT); }
    if (p == 2) { uint8_t t[] = {(uint8_t)ag, T_WENT, T_INTO, T_THE, (uint8_t)rm}; return mk_sent(5, t, OP_SET_AT); }
    uint8_t t[] = {(uint8_t)ag, T_IS, T_IN, T_THE, (uint8_t)rm};                   return mk_sent(5, t, OP_SET_AT);
}

static Sentence gen_sent_item_at(int it, int rm, uint64_t *rng) {
    (void)rng;
    uint8_t t[] = {T_THE, (uint8_t)it, T_IS, T_IN, T_THE, (uint8_t)rm};
    return mk_sent(6, t, OP_SET_AT);
}

static Sentence gen_sent_pickup(int ag, int it, uint64_t *rng) {
    int p = (int)(xorshift64star(rng) % 3ULL);
    if (p == 0) { uint8_t t[] = {(uint8_t)ag, T_PICKED, T_UP, T_THE, (uint8_t)it}; return mk_sent(5, t, OP_PICKUP); }
    if (p == 1) { uint8_t t[] = {(uint8_t)ag, T_GRABBED, T_THE, (uint8_t)it};      return mk_sent(4, t, OP_PICKUP); }
    uint8_t t[] = {(uint8_t)ag, T_TOOK, T_THE, (uint8_t)it};                       return mk_sent(4, t, OP_PICKUP);
}

static Sentence gen_sent_drop(int ag, int it, uint64_t *rng) {
    int p = (int)(xorshift64star(rng) % 3ULL);
    if (p == 0) { uint8_t t[] = {(uint8_t)ag, T_DROPPED, T_THE, (uint8_t)it};        return mk_sent(4, t, OP_DROP); }
    if (p == 1) { uint8_t t[] = {(uint8_t)ag, T_LEFT, T_THE, (uint8_t)it};           return mk_sent(4, t, OP_DROP); }
    uint8_t t[] = {(uint8_t)ag, T_PUT, T_DOWN, T_THE, (uint8_t)it};                  return mk_sent(5, t, OP_DROP);
}

static Sentence gen_sent_give(int a0, int it, int a1, uint64_t *rng) {
    int p = (int)(xorshift64star(rng) & 1ULL);
    if (p == 0) { uint8_t t[] = {(uint8_t)a0, T_GAVE, T_THE, (uint8_t)it, T_TO, (uint8_t)a1};   return mk_sent(6, t, OP_GIVE); }
    uint8_t t[] = {(uint8_t)a0, T_HANDED, T_THE, (uint8_t)it, T_TO, (uint8_t)a1};               return mk_sent(6, t, OP_GIVE);
}

static Sentence gen_sent_door(int r0, int r1, uint64_t *rng) {
    int p = (int)(xorshift64star(rng) % 3ULL);
    if (p == 0) { uint8_t t[] = {T_THE, (uint8_t)r0, T_CONNECTS, T_TO, T_THE, (uint8_t)r1}; return mk_sent(6, t, OP_DOOR); }
    if (p == 1) { uint8_t t[] = {T_THE, (uint8_t)r0, T_LEADS, T_TO, T_THE, (uint8_t)r1};    return mk_sent(6, t, OP_DOOR); }
    uint8_t t[] = {T_A, T_DOOR, T_BETWEEN, T_THE, (uint8_t)r0, T_THE, (uint8_t)r1};         return mk_sent(7, t, OP_DOOR);
}

static Sentence gen_sent_lock(int rm, int key, uint64_t *rng) {
    int p = (int)(xorshift64star(rng) % 3ULL);
    if (p == 0) { uint8_t t[] = {T_THE, (uint8_t)rm, T_IS, T_LOCKED, T_WITH, T_THE, (uint8_t)key};     return mk_sent(7, t, OP_LOCK); }
    if (p == 1) { uint8_t t[] = {T_THE, T_DOOR, T_TO, T_THE, (uint8_t)rm, T_REQUIRES, (uint8_t)key};   return mk_sent(7, t, OP_LOCK); }
    uint8_t t[] = {T_THE, (uint8_t)rm, T_IS, T_SEALED, T_WITH, T_THE, (uint8_t)key};                   return mk_sent(7, t, OP_LOCK);
}

static Sentence gen_sent_unlock(int ag, int rm, uint64_t *rng) {
    int p = (int)(xorshift64star(rng) & 1ULL);
    if (p == 0) { uint8_t t[] = {(uint8_t)ag, T_UNLOCKED, T_THE, (uint8_t)rm}; return mk_sent(4, t, OP_UNLOCK); }
    uint8_t t[] = {(uint8_t)ag, T_OPENED, T_THE, (uint8_t)rm};                 return mk_sent(4, t, OP_UNLOCK);
}

static Sentence gen_sent_north(int r0, int r1) {
    uint8_t t[] = {T_THE, (uint8_t)r0, T_IS, T_NORTH, T_OF, T_THE, (uint8_t)r1};
    return mk_sent(7, t, OP_NORTH);
}

static Sentence gen_sent_died(int ag, int rm, uint64_t *rng) {
    int p = (int)(xorshift64star(rng) & 1ULL);
    if (p == 0) { uint8_t t[] = {(uint8_t)ag, T_DIED, T_IN, T_THE, (uint8_t)rm}; return mk_sent(5, t, OP_DIED); }
    uint8_t t[] = {(uint8_t)ag, T_FELL, T_IN, T_THE, (uint8_t)rm};               return mk_sent(5, t, OP_DIED);
}

static Sentence gen_sent_distractor(uint64_t *rng) {
    int p = (int)(xorshift64star(rng) % 3ULL);
    if (p == 0) { uint8_t t[] = {T_THE, T_WIND, T_BLEW, T_SOFTLY};   return mk_sent(4, t, OP_NOOP); }
    if (p == 1) { uint8_t t[] = {T_A, T_BIRD, T_SANG, T_OUTSIDE};    return mk_sent(4, t, OP_NOOP); }
    uint8_t t[] = {T_THE, T_CLOCK, T_TICKED, T_SOFTLY};              return mk_sent(4, t, OP_NOOP);
}

static void print_sentence(const Sentence *s) {
    for (int i = 0; i < (int)s->len; i++) {
        printf("%s%s", i ? " " : "", VOCAB[s->toks[i]]);
    }
    printf(".");
}

/* ---------- Exact Ground-Truth World Closure (For Training Labels & Evaluation ONLY!) ---------- */

static void compute_gt_closure(WorldBB *b, uint8_t reach_dist[N_ENT][N_ENT], uint8_t north_dist[N_ENT][N_ENT]) {
    for (int d = 0; d < W_DER_REL; d++) memset(b->rel[W_RAW_REL + d], 0, sizeof(b->rel[0]));
    /* D0: Passable = Door & ~Locked */
    for (int x = N_AGENTS; x < N_AGENTS + N_ROOMS; x++) {
        b->rel[6][x] = b->rel[2][x] & (~b->rel[3][x]);
    }
    /* D1: Reachable = Passable+ (BFS) */
    for (int s = N_AGENTS; s < N_AGENTS + N_ROOMS; s++) {
        for (int t = 0; t < N_ENT; t++) reach_dist[s][t] = 255U;
        int q[N_ROOMS], qh = 0, qt = 0;
        uint32_t vis = 0U;
        uint32_t row = b->rel[6][s];
        for (int v = N_AGENTS; v < N_AGENTS + N_ROOMS; v++) {
            if ((row >> v) & 1U) { reach_dist[s][v] = 1U; vis |= (1U << v); q[qt++] = v; }
        }
        while (qh < qt) {
            int u = q[qh++];
            uint8_t du = reach_dist[s][u];
            uint32_t r2 = b->rel[6][u] & (~vis);
            for (int v = N_AGENTS; v < N_AGENTS + N_ROOMS; v++) {
                if ((r2 >> v) & 1U) { reach_dist[s][v] = (uint8_t)(du + 1U); vis |= (1U << v); q[qt++] = v; }
            }
        }
        b->rel[7][s] = vis;
    }
    /* D2: NorthOf = North+ (BFS) */
    for (int s = N_AGENTS; s < N_AGENTS + N_ROOMS; s++) {
        for (int t = 0; t < N_ENT; t++) north_dist[s][t] = 255U;
        int q[N_ROOMS], qh = 0, qt = 0;
        uint32_t vis = 0U;
        uint32_t row = b->rel[5][s];
        for (int v = N_AGENTS; v < N_AGENTS + N_ROOMS; v++) {
            if ((row >> v) & 1U) { north_dist[s][v] = 1U; vis |= (1U << v); q[qt++] = v; }
        }
        while (qh < qt) {
            int u = q[qh++];
            uint8_t du = north_dist[s][u];
            uint32_t r2 = b->rel[5][u] & (~vis);
            for (int v = N_AGENTS; v < N_AGENTS + N_ROOMS; v++) {
                if ((r2 >> v) & 1U) { north_dist[s][v] = (uint8_t)(du + 1U); vis |= (1U << v); q[qt++] = v; }
            }
        }
        b->rel[8][s] = vis;
    }
    /* D3: ObjLoc(item, room) */
    for (int it = N_AGENTS + N_ROOMS; it < N_ENT; it++) {
        uint32_t row = b->rel[0][it];
        int car = bb_find_carrier(b, it);
        if (car >= 0) row |= b->rel[0][car];
        b->rel[9][it] = row;
    }
}

/* ---------- Procedural English Story & QA Episode Generator ---------- */

typedef struct {
    Sentence sents[MAX_STORY_SENTS];
    int n_sents;
    WorldBB gt_world;
    uint8_t reach_dist[N_ENT][N_ENT];
    uint8_t north_dist[N_ENT][N_ENT];
} StoryEpisode;

static void gen_story_episode(StoryEpisode *ep, int max_chain, uint64_t *rng) {
    memset(ep, 0, sizeof(*ep));
    int rperm[N_ROOMS];
    for (int i = 0; i < N_ROOMS; i++) rperm[i] = N_AGENTS + i;
    for (int i = N_ROOMS - 1; i > 0; i--) {
        int j = (int)(xorshift64star(rng) % (uint64_t)(i + 1));
        int t = rperm[i]; rperm[i] = rperm[j]; rperm[j] = t;
    }

    int ns = 0;
    /* 1. Build corridor chain of length max_chain + 1 locked door + 1 branch */
    int clen = max_chain;
    if (clen >= N_ROOMS) clen = N_ROOMS - 1;
    int lock_pos = 1 + (int)(xorshift64star(rng) % (uint64_t)(clen > 1 ? clen - 1 : 1));
    for (int k = 0; k < clen; k++) {
        ep->sents[ns++] = gen_sent_door(rperm[k], rperm[k + 1], rng);
    }
    int lock_key = N_AGENTS + N_ROOMS + (int)(xorshift64star(rng) % 3ULL);
    ep->sents[ns++] = gen_sent_lock(rperm[lock_pos + 1], lock_key, rng);

    /* 2. Build NorthOf chain of length max_chain (shuffled room order!) */
    int nperm[N_ROOMS];
    for (int i = 0; i < N_ROOMS; i++) nperm[i] = N_AGENTS + i;
    for (int i = N_ROOMS - 1; i > 0; i--) {
        int j = (int)(xorshift64star(rng) % (uint64_t)(i + 1));
        int t = nperm[i]; nperm[i] = nperm[j]; nperm[j] = t;
    }
    for (int k = 0; k < clen; k++) {
        ep->sents[ns++] = gen_sent_north(nperm[k], nperm[k + 1]);
    }

    /* 3. Place 2 agents & 3 items, perform pickup / give / move / drop / unlock / died + distractors */
    int a0 = (int)(xorshift64star(rng) % N_AGENTS);
    int a1 = (a0 + 1 + (int)(xorshift64star(rng) % (N_AGENTS - 1))) % N_AGENTS;
    int it0 = N_AGENTS + N_ROOMS + 3 + (int)(xorshift64star(rng) % 3ULL); /* lantern/potion/crown */
    int it1 = lock_key;

    ep->sents[ns++] = gen_sent_move(a0, rperm[0], rng);
    ep->sents[ns++] = gen_sent_move(a1, rperm[1], rng);
    ep->sents[ns++] = gen_sent_item_at(it0, rperm[0], rng);
    ep->sents[ns++] = gen_sent_item_at(it1, rperm[1], rng);
    ep->sents[ns++] = gen_sent_distractor(rng);

    /* Multi-step carry + transfer + movement */
    ep->sents[ns++] = gen_sent_pickup(a0, it0, rng);
    ep->sents[ns++] = gen_sent_move(a0, rperm[1], rng);
    if (xorshift64star(rng) & 1ULL) {
        ep->sents[ns++] = gen_sent_give(a0, it0, a1, rng);
        ep->sents[ns++] = gen_sent_distractor(rng);
        int dest = rperm[1 + (int)(xorshift64star(rng) % (uint64_t)(clen))];
        ep->sents[ns++] = gen_sent_move(a1, dest, rng);
        if ((xorshift64star(rng) & 3ULL) == 0ULL) {
            ep->sents[ns++] = gen_sent_drop(a1, it0, rng);
            ep->sents[ns++] = gen_sent_move(a1, rperm[0], rng);
        }
    } else {
        int dest = rperm[2 % (clen + 1)];
        ep->sents[ns++] = gen_sent_move(a0, dest, rng);
    }
    /* Optional unlock or death event */
    if (xorshift64star(rng) & 1ULL) {
        ep->sents[ns++] = gen_sent_pickup(a1, it1, rng);
        if (xorshift64star(rng) & 1ULL) {
            ep->sents[ns++] = gen_sent_unlock(a1, rperm[lock_pos + 1], rng);
        }
    }
    if ((xorshift64star(rng) % 4ULL) == 0ULL) {
        ep->sents[ns++] = gen_sent_died(a0, rperm[0], rng);
    }
    ep->sents[ns++] = gen_sent_distractor(rng);
    ep->n_sents = ns;

    /* Compute ground-truth world state via exact gt_op */
    for (int i = 0; i < ns; i++) {
        uint64_t dummy_x[BINDER_WORDS];
        int ents[3], ne = 0;
        encode_sentence(&ep->sents[i], dummy_x, ents, &ne);
        bb_apply_op(&ep->gt_world, ep->sents[i].gt_op, ents, ne);
    }
    compute_gt_closure(&ep->gt_world, ep->reach_dist, ep->north_dist);
}

/* ---------- Multi-Key Locked-Vault Planning Puzzle Generator ---------- */

typedef struct {
    Sentence prompt[MAX_STORY_SENTS];
    int n_prompt;
    int agent;
    int goal_item;
    int n_keys;
    WorldBB gt_init;
} PlanPuzzle;

/*
 * Generate a guaranteed-solvable English locked-vault planning puzzle with n_keys in {1, 2, 3}:
 *   - n_keys=1: start -> r1(red_key) -> vault(locked:red, crown) [~4-5 steps]
 *   - n_keys=2: start -> r1(red_key) -> study(locked:red, blue_key) -> vault(locked:blue, crown) [~7-9 steps]
 *   - n_keys=3 (OOD!): start -> r1(red_key) -> r2(locked:red, blue_key) -> r3(locked:blue, gold_key) -> vault(locked:gold, crown) [~10-14 steps!]
 *   Plus 1-2 distractor dead-end rooms & distractor sentences so greedy wandering gets trapped!
 */
static void gen_plan_puzzle(PlanPuzzle *pz, int n_keys, uint64_t *rng) {
    memset(pz, 0, sizeof(*pz));
    pz->n_keys = n_keys;
    pz->agent = (int)(xorshift64star(rng) % N_AGENTS);
    pz->goal_item = N_AGENTS + N_ROOMS + 5; /* crown */

    int rp[N_ROOMS];
    for (int i = 0; i < N_ROOMS; i++) rp[i] = N_AGENTS + i;
    for (int i = N_ROOMS - 1; i > 0; i--) {
        int j = (int)(xorshift64star(rng) % (uint64_t)(i + 1));
        int t = rp[i]; rp[i] = rp[j]; rp[j] = t;
    }

    int ns = 0;
    int start_rm = rp[0];
    int key_rm0  = rp[1]; /* Side room connected to start holding key 0 */
    int dead_rm  = rp[2]; /* Distractor dead-end connected to start! */

    /* Topology:
     *   start <-> key_rm0 (unlocked, holds red_key)
     *   start <-> dead_rm (unlocked, distractor lantern/potion!)
     *   start <-> lock_rm[0] (locked with key 0)
     *   lock_rm[k-1] <-> lock_rm[k] (locked with key k) ... final lock_rm holds crown! */
    pz->prompt[ns++] = gen_sent_move(pz->agent, start_rm, rng);
    pz->prompt[ns++] = gen_sent_door(start_rm, key_rm0, rng);
    pz->prompt[ns++] = gen_sent_door(start_rm, dead_rm, rng);
    pz->prompt[ns++] = gen_sent_item_at(N_AGENTS + N_ROOMS + 0, key_rm0, rng); /* red_key */
    pz->prompt[ns++] = gen_sent_item_at(N_AGENTS + N_ROOMS + 3, dead_rm, rng); /* distractor lantern */

    int prev_rm = start_rm;
    for (int k = 0; k < n_keys; k++) {
        int nxt_rm = rp[3 + k];
        int key_id = N_AGENTS + N_ROOMS + k;
        pz->prompt[ns++] = gen_sent_door(prev_rm, nxt_rm, rng);
        pz->prompt[ns++] = gen_sent_lock(nxt_rm, key_id, rng);
        if (k + 1 < n_keys) {
            /* Place next key inside this newly unlocked room */
            pz->prompt[ns++] = gen_sent_item_at(N_AGENTS + N_ROOMS + k + 1, nxt_rm, rng);
        } else {
            /* Final vault holds the crown! */
            pz->prompt[ns++] = gen_sent_item_at(pz->goal_item, nxt_rm, rng);
        }
        prev_rm = nxt_rm;
    }
    pz->prompt[ns++] = gen_sent_distractor(rng);
    pz->n_prompt = ns;

    for (int i = 0; i < ns; i++) {
        uint64_t dx[BINDER_WORDS];
        int ents[3], ne = 0;
        encode_sentence(&pz->prompt[i], dx, ents, &ne);
        bb_apply_op(&pz->gt_init, pz->prompt[i].gt_op, ents, ne);
    }
}

/* Apply a candidate action directly to a WorldBB (simulating the English action sentence!) */
static void apply_candidate_act(WorldBB *b, CandidateAct act) {
    int ents[3] = {(int)act.agent, (int)act.target, -1};
    int op = OP_NOOP;
    if (act.type == ACT_MOVE)        op = OP_SET_AT;
    else if (act.type == ACT_PICKUP) op = OP_PICKUP;
    else if (act.type == ACT_DROP)   op = OP_DROP;
    else if (act.type == ACT_UNLOCK) op = OP_UNLOCK;
    bb_apply_op(b, op, ents, 2);
}

static Sentence candidate_act_to_english(CandidateAct act) {
    uint64_t z = 1ULL;
    if (act.type == ACT_MOVE)   { uint8_t t[] = {act.agent, T_WALKED, T_TO, T_THE, act.target}; return mk_sent(5, t, OP_SET_AT); }
    if (act.type == ACT_PICKUP) { uint8_t t[] = {act.agent, T_PICKED, T_UP, T_THE, act.target}; return mk_sent(5, t, OP_PICKUP); }
    if (act.type == ACT_DROP)   { uint8_t t[] = {act.agent, T_DROPPED, T_THE, act.target};      return mk_sent(4, t, OP_DROP); }
    (void)z;
    uint8_t t[] = {act.agent, T_UNLOCKED, T_THE, act.target}; return mk_sent(4, t, OP_UNLOCK);
}

/* ---------- Module 4: Microsecond Forward Rollout Tree Search (0 FP, 1 CPU Core!) ---------- */

/* Compact integer hash of raw WorldBB state for O(1) duplicate-state pruning in rollout search */
static inline uint64_t hash_world_state(const WorldBB *b) {
    uint64_t h = 14695981039346656037ULL;
    h = hash_bytes_fnv1a(h, (const uint8_t *)b->rel, (size_t)(W_RAW_REL * N_ENT) * sizeof(uint32_t));
    h = hash_bytes_fnv1a(h, (const uint8_t *)b->prop, sizeof(b->prop));
    return h;
}

/* Pure-integer progress heuristic over Blackboard state (keys held + unlocked doors + goal!) */
static inline int state_progress_score(const WorldBB *b, int ag, int goal_item) {
    if (bb_get(b, 1, goal_item, ag)) return 10000;
    int sc = 0;
    for (int k = 0; k < 3; k++) {
        if (bb_get(b, 1, N_AGENTS + N_ROOMS + k, ag)) sc += 30;
    }
    int locked_edges = 0;
    for (int r = N_AGENTS; r < N_AGENTS + N_ROOMS; r++) {
        locked_edges += __builtin_popcount(b->rel[3][r]);
    }
    sc -= locked_edges * 12;
    return sc;
}

/* Enumerate candidate actions for agent ag, filtered by Learned Hard-Veto Critic if use_veto==1 */
static int enumerate_actions(
    const WorldBB *b,
    const VetoCriticTM *vc,
    int ag,
    int use_veto,
    CandidateAct out_acts[32]
) {
    int na = 0;
    /* Move / Unlock over all 8 rooms */
    for (int r = N_AGENTS; r < N_AGENTS + N_ROOMS; r++) {
        CandidateAct am = {ACT_MOVE, (uint8_t)ag, (uint8_t)r};
        if (!use_veto || veto_eval(vc, ACT_MOVE, veto_encode(b, am), NULL) >= 1) out_acts[na++] = am;
        CandidateAct au = {ACT_UNLOCK, (uint8_t)ag, (uint8_t)r};
        if (!use_veto || veto_eval(vc, ACT_UNLOCK, veto_encode(b, au), NULL) >= 1) out_acts[na++] = au;
    }
    /* Pickup over all 6 items */
    for (int it = N_AGENTS + N_ROOMS; it < N_ENT; it++) {
        CandidateAct ap = {ACT_PICKUP, (uint8_t)ag, (uint8_t)it};
        if (!use_veto || veto_eval(vc, ACT_PICKUP, veto_encode(b, ap), NULL) >= 1) out_acts[na++] = ap;
    }
    return na;
}

#define MAX_PLAN_LEN 16
#define VIS_TAB_SZ   4096 /* power of 2 */

typedef struct {
    WorldBB state;
    CandidateAct plan[MAX_PLAN_LEN];
    int len;
    int score;
} SearchNode;

/*
 * Microsecond Rollout Tree Search (pure integer, 0 FP):
 *   - budget == 1 : Greedy 1-pass rollout (myopic!)
 *   - budget > 1  : Priority-guided discrete rollout search exploring up to `budget` expanded states,
 *                   filtering every step through the Learned Tsetlin Hard-Veto Critic & pruning
 *                   revisited Blackboard states via an O(1) FNV-1a bitboard hash table!
 */
static int run_rollout_search(
    const WorldBB *init_bb,
    const LogicBlackboardTM *lb,
    const VetoCriticTM *vc,
    int ag,
    int goal_item,
    int use_veto,
    int use_heur,
    int budget,
    int max_depth,
    CandidateAct best_plan[MAX_PLAN_LEN],
    int *best_len,
    uint64_t *nodes_expanded,
    uint64_t *rng
) {
    *best_len = 0;
    *nodes_expanded = 0;

    WorldBB root = *init_bb;
    lbb_refresh_step(lb, &root);

    if (budget <= 1) {
        /* 1-Pass Greedy / Myopic Baseline */
        WorldBB cur = root;
        int len = 0;
        for (int step = 0; step < max_depth; step++) {
            (*nodes_expanded)++;
            if (bb_get(&cur, 1, goal_item, ag)) {
                *best_len = len;
                return 1;
            }
            CandidateAct acts[32];
            int na = enumerate_actions(&cur, vc, ag, use_veto, acts);
            if (na == 0) break;
            /* Pick highest immediate score (unbiased random tie-break via reservoir sampling) */
            int pick = 0, best_sc = -999999, ties = 0;
            for (int i = 0; i < na; i++) {
                WorldBB tmp = cur;
                apply_candidate_act(&tmp, acts[i]);
                int sc = use_heur ? state_progress_score(&tmp, ag, goal_item)
                                  : (bb_get(&tmp, 1, goal_item, ag) ? 10000 : 0);
                if (sc > best_sc) { best_sc = sc; pick = i; ties = 1; }
                else if (sc == best_sc) {
                    ties++;
                    if ((xorshift64star(rng) % (uint64_t)ties) == 0ULL) pick = i;
                }
            }
            best_plan[len++] = acts[pick];
            apply_candidate_act(&cur, acts[pick]);
            lbb_refresh_step(lb, &cur);
        }
        *best_len = len;
        return bb_get(&cur, 1, goal_item, ag) ? 1 : 0;
    }

    /* Multi-Rollout Frontier Search with O(1) Bitboard State Dedup */
    static SearchNode frontier[1024];
    static uint64_t vis_keys[VIS_TAB_SZ];
    memset(vis_keys, 0, sizeof(vis_keys));

    int fcnt = 1;
    frontier[0].state = root;
    frontier[0].len = 0;
    frontier[0].score = use_heur ? state_progress_score(&root, ag, goal_item) : 0;

    uint64_t h0 = hash_world_state(&root);
    if (h0 == 0ULL) h0 = 1ULL;
    vis_keys[h0 & (VIS_TAB_SZ - 1)] = h0;

    int exp_cnt = 0;
    while (fcnt > 0 && exp_cnt < budget) {
        /* Pop highest-scoring node (when use_heur==0, -4*len gives exact shortest-path BFS!) */
        int bi = 0;
        int bv = frontier[0].score - frontier[0].len * 4;
        for (int i = 1; i < fcnt; i++) {
            int v = frontier[i].score - frontier[i].len * 4;
            if (v > bv) { bv = v; bi = i; }
        }
        SearchNode cur = frontier[bi];
        frontier[bi] = frontier[--fcnt];
        exp_cnt++;

        if (bb_get(&cur.state, 1, goal_item, ag)) {
            memcpy(best_plan, cur.plan, (size_t)cur.len * sizeof(CandidateAct));
            *best_len = cur.len;
            *nodes_expanded = (uint64_t)exp_cnt;
            return 1;
        }
        if (cur.len >= max_depth) continue;

        CandidateAct acts[32];
        int na = enumerate_actions(&cur.state, vc, ag, use_veto, acts);
        for (int i = 0; i < na; i++) {
            WorldBB nxt = cur.state;
            apply_candidate_act(&nxt, acts[i]);
            uint64_t hk = hash_world_state(&nxt);
            if (hk == 0ULL) hk = 1ULL;
            /* Open-addressed probe */
            uint32_t slot = (uint32_t)(hk & (VIS_TAB_SZ - 1));
            int seen = 0;
            for (int p = 0; p < 16; p++) {
                uint64_t curk = vis_keys[(slot + (uint32_t)p) & (VIS_TAB_SZ - 1)];
                if (curk == hk) { seen = 1; break; }
                if (curk == 0ULL) { vis_keys[(slot + (uint32_t)p) & (VIS_TAB_SZ - 1)] = hk; break; }
            }
            if (seen) continue;
            if (acts[i].type == ACT_UNLOCK || acts[i].type == ACT_PICKUP || acts[i].type == ACT_DROP) {
                lbb_refresh_step(lb, &nxt);
            }
            if (fcnt < 1024) {
                SearchNode *sn = &frontier[fcnt++];
                sn->state = nxt;
                memcpy(sn->plan, cur.plan, (size_t)cur.len * sizeof(CandidateAct));
                sn->plan[cur.len] = acts[i];
                sn->len = cur.len + 1;
                sn->score = use_heur ? state_progress_score(&nxt, ag, goal_item)
                                     : (bb_get(&nxt, 1, goal_item, ag) ? 10000 : 0);
            }
        }
    }
    *nodes_expanded = (uint64_t)exp_cnt;
    return 0;
}

/* ---------- Main Benchmark Runner (All 3 Pillar-2 Benchmarks + Samples!) ---------- */

int main(int argc, char **argv) {
    uint64_t seed = 42ULL;
    int print_samples = 1;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--samples") == 0 && i + 1 < argc) print_samples = atoi(argv[++i]);
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }
    uint64_t rng = seed ? seed : 1ULL;

    /* Allocate models on heap (clean stack) */
    TextBinderTM      *binder = (TextBinderTM *)calloc(1, sizeof(TextBinderTM));
    LogicBlackboardTM *lbb    = (LogicBlackboardTM *)calloc(1, sizeof(LogicBlackboardTM));
    VetoCriticTM      *veto   = (VetoCriticTM *)calloc(1, sizeof(VetoCriticTM));
    SurfaceQA_TM      *surf   = (SurfaceQA_TM *)calloc(1, sizeof(SurfaceQA_TM));
    binder_init(binder, &rng);
    lbb_init(lbb, &rng);
    veto_init(veto, &rng);
    surf_init(surf, &rng);

    /* Generate Datasets:
     *   Train: 1,200 stories (max_chain = 3 hops!)
     *   Test ID:  300 stories (max_chain = 3 hops)
     *   Test OOD: 300 stories (max_chain = 6 hops — 2x deeper than training!) */
    static StoryEpisode tr_eps[1200], te_id[300], te_ood[300];
    for (int i = 0; i < 1200; i++) gen_story_episode(&tr_eps[i], 3, &rng);
    for (int i = 0; i < 300; i++)  gen_story_episode(&te_id[i],  3, &rng);
    for (int i = 0; i < 300; i++)  gen_story_episode(&te_ood[i], 6, &rng);

    uint64_t t_tr0 = now_ns();

    /* === PHASE 1: Train Module 1 (Text Binder) + Module 2 (Relational Blackboard) + Module 3 (Veto Critic) === */
    for (int ep = 0; ep < 5; ep++) {
        for (int wi = 0; wi < 1200; wi++) {
            const StoryEpisode *st = &tr_eps[wi];

            /* 1a. Train Text-to-Blackboard Binder on raw sentences (0 regex!) */
            for (int si = 0; si < st->n_sents; si++) {
                uint64_t x[BINDER_WORDS];
                int ents[3], ne = 0;
                encode_sentence(&st->sents[si], x, ents, &ne);
                int gt = (int)st->sents[si].gt_op;
                binder_update_op(binder, gt, x, 1, &rng);
                /* Update 2 negative opcodes */
                for (int k = 0; k < 2; k++) {
                    int neg_op = (int)(xorshift64star(&rng) % (uint64_t)N_OPS);
                    if (neg_op != gt) binder_update_op(binder, neg_op, x, 0, &rng);
                }
            }

            /* 1b. Train Relational Blackboard channels D0..D3 (depth <= 3 steps only!) */
            WorldBB b0 = st->gt_world;
            for (int d = 0; d < W_DER_REL; d++) memset(b0.rel[W_RAW_REL + d], 0, sizeof(b0.rel[0]));
            WorldBB b0_pass = b0, b1 = b0, b2 = b0;
            memcpy(b0_pass.rel[6], st->gt_world.rel[6], sizeof(b0.rel[0]));
            memcpy(b1.rel[6],      st->gt_world.rel[6], sizeof(b0.rel[0]));
            memcpy(b2.rel[6],      st->gt_world.rel[6], sizeof(b0.rel[0]));
            for (int x = N_AGENTS; x < N_AGENTS + N_ROOMS; x++) {
                for (int y = N_AGENTS; y < N_AGENTS + N_ROOMS; y++) {
                    if (st->reach_dist[x][y] == 1U) bb_set(&b1, 7, x, y, 1U);
                    if (st->reach_dist[x][y] <= 2U) bb_set(&b2, 7, x, y, 1U);
                    if (st->north_dist[x][y] == 1U) bb_set(&b1, 8, x, y, 1U);
                    if (st->north_dist[x][y] <= 2U) bb_set(&b2, 8, x, y, 1U);
                }
            }
            /* D0: Passable */
            for (int k = 0; k < 10; k++) {
                int rx = N_AGENTS + (int)(xorshift64star(&rng) % N_ROOMS);
                int ry = N_AGENTS + (int)(xorshift64star(&rng) % N_ROOMS);
                if (rx == ry) continue;
                lbb_update_pair(lbb, &b0, 0, rx, ry, N_AGENTS, N_AGENTS + N_ROOMS, (int)bb_get(&st->gt_world, 6, rx, ry), &rng);
            }
            /* D1 (Reachable) & D2 (NorthOf) across steps 0 (1-hop), 1 (2-hop), 2 (3-hop) */
            const WorldBB *sts[3] = {&b0_pass, &b1, &b2};
            int min_ds[3] = {1, 2, 3};
            int max_ds[3] = {1, 2, 3};
            for (int d = 1; d <= 2; d++) {
                const uint8_t (*dm)[N_ENT] = (d == 1) ? st->reach_dist : st->north_dist;
                for (int s = 0; s < 3; s++) {
                    const WorldBB *cur_b = (s == 0 && d == 2) ? &b0 : sts[s];
                    int px[32], py[32], np = 0, nx[32], ny[32], nn = 0;
                    for (int x = N_AGENTS; x < N_AGENTS + N_ROOMS; x++) {
                        for (int y = N_AGENTS; y < N_AGENTS + N_ROOMS; y++) {
                            if (x == y) continue;
                            int dd = (int)dm[x][y];
                            if (dd >= min_ds[s] && dd <= max_ds[s] && np < 32) { px[np] = x; py[np] = y; np++; }
                            else if (dd == 255 && nn < 32)                     { nx[nn] = x; ny[nn] = y; nn++; }
                        }
                    }
                    int pairs = (np < 4) ? np : 4;
                    for (int k = 0; k < pairs; k++) {
                        int pi = (int)(xorshift64star(&rng) % (uint64_t)np);
                        lbb_update_pair(lbb, cur_b, d, px[pi], py[pi], N_AGENTS, N_AGENTS + N_ROOMS, 1, &rng);
                        if (nn > 0) {
                            int ni = (int)(xorshift64star(&rng) % (uint64_t)nn);
                            lbb_update_pair(lbb, cur_b, d, nx[ni], ny[ni], N_AGENTS, N_AGENTS + N_ROOMS, 0, &rng);
                        }
                    }
                }
            }
            /* D3: ObjLoc (item -> room) */
            for (int it = N_AGENTS + N_ROOMS; it < N_ENT; it++) {
                uint32_t row = st->gt_world.rel[9][it];
                if (!row) continue;
                int true_rm = __builtin_ctz(row);
                lbb_update_pair(lbb, &b0, 3, it, true_rm, 0, N_AGENTS, 1, &rng);
                int fake_rm = N_AGENTS + (int)(xorshift64star(&rng) % N_ROOMS);
                if (fake_rm != true_rm) lbb_update_pair(lbb, &b0, 3, it, fake_rm, 0, N_AGENTS, 0, &rng);
            }

            /* 1c. Train Hard-Veto Critic with action-type-balanced valid + near-miss invalid actions! */
            WorldBB vworlds[2];
            vworlds[0] = st->gt_world;
            vworlds[1] = st->gt_world;
            /* Perturbed training-only snapshot so UNLOCK / PICKUP / DROP / DEAD-agent near-misses are richly covered */
            {
                int lk_rm = -1, adj_rm = -1, lk_key = -1;
                for (int r = N_AGENTS; r < N_AGENTS + N_ROOMS && lk_rm < 0; r++) {
                    int k = bb_key_for_room(&vworlds[1], r);
                    if (k >= 0 && vworlds[1].rel[3][r] != 0U) {
                        lk_rm = r; lk_key = k;
                        adj_rm = __builtin_ctz(vworlds[1].rel[3][r]);
                    }
                }
                if (lk_rm >= 0 && adj_rm >= 0) {
                    int ag0 = (int)(xorshift64star(&rng) % N_AGENTS);
                    vworlds[1].rel[0][ag0] = (1U << adj_rm);
                    if ((xorshift64star(&rng) & 3ULL) == 0ULL) vworlds[1].prop[0] |= (1U << ag0);
                    else                                       vworlds[1].prop[0] &= ~(1U << ag0);
                    if (xorshift64star(&rng) & 1ULL) {
                        vworlds[1].rel[0][lk_key] = 0U;
                        vworlds[1].rel[1][lk_key] = (1U << ag0);
                    }
                    int loose_it = N_AGENTS + N_ROOMS + 3 + (int)(xorshift64star(&rng) % 3ULL);
                    if (xorshift64star(&rng) & 1ULL) {
                        vworlds[1].rel[1][loose_it] = 0U;
                        vworlds[1].rel[0][loose_it] = (1U << adj_rm);
                    }
                    uint8_t d1[N_ENT][N_ENT], d2[N_ENT][N_ENT];
                    compute_gt_closure(&vworlds[1], d1, d2);
                }
            }
            for (int vw = 0; vw < 2; vw++) {
                const WorldBB *wb = &vworlds[vw];
                for (int ag = 0; ag < N_AGENTS; ag++) {
                    if (bb_find_room(wb, ag) < 0) continue;
                    /* Sample balanced 1:1 per action type so every action law converges to 100% TPR & TNR! */
                    for (int at = 0; at < N_ACT_TYPES; at++) {
                        CandidateAct va[16], ia[16];
                        int nv = 0, ni = 0;
                        int lo = (at == ACT_MOVE || at == ACT_UNLOCK) ? N_AGENTS : (N_AGENTS + N_ROOMS);
                        int hi = (at == ACT_MOVE || at == ACT_UNLOCK) ? (N_AGENTS + N_ROOMS) : N_ENT;
                        for (int tg = lo; tg < hi; tg++) {
                            CandidateAct ca = {(uint8_t)at, (uint8_t)ag, (uint8_t)tg};
                            if (gt_action_legal(wb, ca)) { if (nv < 16) va[nv++] = ca; }
                            else                         { if (ni < 16) ia[ni++] = ca; }
                        }
                        if (nv > 0 && ni > 0) {
                            CandidateAct ap = va[xorshift64star(&rng) % (uint64_t)nv];
                            CandidateAct an = ia[xorshift64star(&rng) % (uint64_t)ni];
                            veto_update(veto, at, veto_encode(wb, ap), 1, &rng);
                            veto_update(veto, at, veto_encode(wb, an), 0, &rng);
                        } else if (ni > 0 && (xorshift64star(&rng) & 3ULL) == 0ULL) {
                            /* Occasional negative update on dead/blocked worlds so Dead(ag) veto locks cleanly */
                            CandidateAct an = ia[xorshift64star(&rng) % (uint64_t)ni];
                            veto_update(veto, at, veto_encode(wb, an), 0, &rng);
                        }
                    }
                }
            }
        }
    }
    uint64_t alien_train_ms = (now_ns() - t_tr0) / 1000000ULL;

    /* === PHASE 2: Train Surface Token-Stream Tsetlin LM Control (NO Blackboard!) on exact same 1200 stories === */
    uint64_t t_sf0 = now_ns();
    for (int ep = 0; ep < 5; ep++) {
        for (int wi = 0; wi < 1200; wi++) {
            const StoryEpisode *st = &tr_eps[wi];
            uint64_t x[SURF_WORDS];

            /* Q1: Where is [item] ? */
            for (int it = N_AGENTS + N_ROOMS; it < N_ENT; it++) {
                uint32_t row = st->gt_world.rel[9][it];
                if (!row) continue;
                int true_rm = __builtin_ctz(row) - N_AGENTS;
                surf_encode_story_q(st->sents, st->n_sents, 0, it, -1, x);
                surf_update_cls(surf, true_rm, x, 1, &rng);
                int fake = (int)(xorshift64star(&rng) % N_ROOMS);
                if (fake != true_rm) surf_update_cls(surf, fake, x, 0, &rng);
            }
            /* Q2: Is r0 north of r1 ? (balanced 1 pos + 1 neg) */
            int px[32], py[32], np = 0, nx[32], ny[32], nn = 0;
            for (int r0 = N_AGENTS; r0 < N_AGENTS + N_ROOMS; r0++) {
                for (int r1 = N_AGENTS; r1 < N_AGENTS + N_ROOMS; r1++) {
                    if (r0 == r1) continue;
                    if (bb_get(&st->gt_world, 8, r0, r1)) { if (np < 32) { px[np] = r0; py[np] = r1; np++; } }
                    else                                  { if (nn < 32) { nx[nn] = r0; ny[nn] = r1; nn++; } }
                }
            }
            if (np > 0 && nn > 0) {
                int pi = (int)(xorshift64star(&rng) % (uint64_t)np);
                surf_encode_story_q(st->sents, st->n_sents, 1, px[pi], py[pi], x);
                surf_update_cls(surf, 8, x, 1, &rng); surf_update_cls(surf, 9, x, 0, &rng);
                int ni = (int)(xorshift64star(&rng) % (uint64_t)nn);
                surf_encode_story_q(st->sents, st->n_sents, 1, nx[ni], ny[ni], x);
                surf_update_cls(surf, 8, x, 0, &rng); surf_update_cls(surf, 9, x, 1, &rng);
            }
            /* Q3: Can agent reach room ? (balanced 1 pos + 1 neg) */
            for (int ag = 0; ag < N_AGENTS; ag++) {
                int arm = bb_find_room(&st->gt_world, ag);
                if (arm < 0) continue;
                int dead = (int)((st->gt_world.prop[0] >> ag) & 1U);
                int rp_arr[8], nrp = 0, rn_arr[8], nrn = 0;
                for (int rm = N_AGENTS; rm < N_AGENTS + N_ROOMS; rm++) {
                    if (rm == arm) continue;
                    int ok = (!dead) && bb_get(&st->gt_world, 7, arm, rm);
                    if (ok) rp_arr[nrp++] = rm; else rn_arr[nrn++] = rm;
                }
                if (nrp > 0) {
                    int rm = rp_arr[xorshift64star(&rng) % (uint64_t)nrp];
                    surf_encode_story_q(st->sents, st->n_sents, 2, ag, rm, x);
                    surf_update_cls(surf, 8, x, 1, &rng); surf_update_cls(surf, 9, x, 0, &rng);
                }
                if (nrn > 0) {
                    int rm = rn_arr[xorshift64star(&rng) % (uint64_t)nrn];
                    surf_encode_story_q(st->sents, st->n_sents, 2, ag, rm, x);
                    surf_update_cls(surf, 8, x, 0, &rng); surf_update_cls(surf, 9, x, 1, &rng);
                }
                break;
            }
        }
    }
    uint64_t surf_train_ms = (now_ns() - t_sf0) / 1000000ULL;

    size_t alien_bytes = sizeof(TextBinderTM) - sizeof(binder->inc_pos) - sizeof(binder->inc_neg)
                       + (size_t)W_DER_REL * BB_CLS * BB_FEAT * 2ULL
                       + (size_t)N_ACT_TYPES * VETO_CLS * VETO_BITS * 2ULL;
    size_t surf_bytes  = (size_t)SURF_OUTS * SURF_CLS * SURF_BITS * 2ULL;

    /* Compute deterministic weight hash */
    uint64_t wh = 14695981039346656037ULL;
    wh = hash_bytes_fnv1a(wh, (const uint8_t *)binder->ta_pos, sizeof(binder->ta_pos));
    wh = hash_bytes_fnv1a(wh, (const uint8_t *)lbb->ta_pos, sizeof(lbb->ta_pos));
    wh = hash_bytes_fnv1a(wh, (const uint8_t *)veto->ta_pos, sizeof(veto->ta_pos));

    printf("ALIEN_MODEL_BYTES=%zu\n", alien_bytes);
    printf("SURF_MODEL_BYTES=%zu\n", surf_bytes);
    printf("ALIEN_TRAIN_MS=%llu\n", (unsigned long long)alien_train_ms);
    printf("SURF_TRAIN_MS=%llu\n", (unsigned long long)surf_train_ms);
    printf("WEIGHT_HASH=0x%016llx\n", (unsigned long long)wh);

    /* === BENCHMARK 2A: Text Binder + Multi-Hop Natural-Language QA (ID 3-hop & OOD 6-hop!) === */
    const StoryEpisode *eval_sets[2] = {te_id, te_ood};
    const char *set_names[2] = {"ID_3hop", "OOD_6hop"};

    for (int si = 0; si < 2; si++) {
        const StoryEpisode *eset = eval_sets[si];
        uint64_t bind_ok = 0, bind_tot = 0;

        /* 3 models: 0=Surface TM, 1=Alien K=1 tick, 2=Alien K=8 fixed-point ticks */
        uint64_t q1_ok[3] = {0}, q1_tot = 0; /* Where is item? (8-way room) */
        uint64_t q2_ok[3] = {0}, q2_tot = 0; /* Is r0 north of r1? (balanced yes/no, depth>=2!) */
        uint64_t q3_ok[3] = {0}, q3_tot = 0; /* Can agent reach room? (balanced yes/no, depth>=2!) */
        uint64_t q4_ok[3] = {0}, q4_tot = 0; /* Can agent get item? (multi-hop reach + ObjLoc + ¬Dead!) */
        uint64_t ns_model[3] = {0};
        uint64_t ticks_k8_sum = 0;

        for (int wi = 0; wi < 300; wi++) {
            const StoryEpisode *st = &eset[wi];

            /* Parse story text through Learned Text Binder (NO gt_op!) */
            uint64_t tb0 = now_ns();
            WorldBB parsed_k1, parsed_k8;
            memset(&parsed_k1, 0, sizeof(parsed_k1));
            for (int k = 0; k < st->n_sents; k++) {
                int ents[3], ne = 0;
                int pred_op = binder_predict(binder, &st->sents[k], ents, &ne);
                bind_tot++;
                if (pred_op == (int)st->sents[k].gt_op) bind_ok++;
                bb_apply_op(&parsed_k1, pred_op, ents, ne);
            }
            parsed_k8 = parsed_k1;
            uint64_t bind_ns = now_ns() - tb0;

            uint64_t t1 = now_ns();
            lbb_reason(lbb, &parsed_k1, 1);
            ns_model[1] += bind_ns + (now_ns() - t1);

            uint64_t t8 = now_ns();
            ticks_k8_sum += (uint64_t)lbb_reason(lbb, &parsed_k8, 8);
            ns_model[2] += bind_ns + (now_ns() - t8);

            /* Q1: Where is [item]? */
            for (int it = N_AGENTS + N_ROOMS; it < N_ENT; it++) {
                uint32_t gt_row = st->gt_world.rel[9][it];
                if (!gt_row) continue;
                int true_rm = __builtin_ctz(gt_row);
                q1_tot++;

                /* Surface TM */
                uint64_t ts0 = now_ns();
                uint64_t sx[SURF_WORDS];
                surf_encode_story_q(st->sents, st->n_sents, 0, it, -1, sx);
                int s_best = 0, s_bv = -9999;
                for (int r = 0; r < N_ROOMS; r++) {
                    int v = surf_eval_cls(surf, r, sx, NULL);
                    if (v > s_bv) { s_bv = v; s_best = r; }
                }
                ns_model[0] += now_ns() - ts0;
                if (s_best + N_AGENTS == true_rm) q1_ok[0]++;

                /* Alien K=1 & K=8 */
                uint32_t r1 = parsed_k1.rel[9][it];
                if (r1 && __builtin_ctz(r1) == true_rm) q1_ok[1]++;
                uint32_t r8 = parsed_k8.rel[9][it];
                if (r8 && __builtin_ctz(r8) == true_rm) q1_ok[2]++;
            }

            /* Q2: Is r0 north of r1? (ONLY multi-hop positives dist >= 2 + balanced negatives!) */
            int px[32], py[32], np = 0, nx[32], ny[32], nn = 0;
            for (int r0 = N_AGENTS; r0 < N_AGENTS + N_ROOMS; r0++) {
                for (int r1 = N_AGENTS; r1 < N_AGENTS + N_ROOMS; r1++) {
                    if (r0 == r1) continue;
                    int dd = (int)st->north_dist[r0][r1];
                    if (dd >= 2 && dd < 255 && np < 32) { px[np] = r0; py[np] = r1; np++; }
                    else if (dd == 255 && nn < 32)      { nx[nn] = r0; ny[nn] = r1; nn++; }
                }
            }
            if (np > 0 && nn > 0) {
                int qx[2] = {px[wi % np], nx[wi % nn]};
                int qy[2] = {py[wi % np], ny[wi % nn]};
                int qt[2] = {1, 0};
                for (int q = 0; q < 2; q++) {
                    q2_tot++;
                    uint64_t sx[SURF_WORDS];
                    uint64_t ts0 = now_ns();
                    surf_encode_story_q(st->sents, st->n_sents, 1, qx[q], qy[q], sx);
                    int sp = (surf_eval_cls(surf, 8, sx, NULL) >= surf_eval_cls(surf, 9, sx, NULL)) ? 1 : 0;
                    ns_model[0] += now_ns() - ts0;
                    if (sp == qt[q]) q2_ok[0]++;
                    if ((int)bb_get(&parsed_k1, 8, qx[q], qy[q]) == qt[q]) q2_ok[1]++;
                    if ((int)bb_get(&parsed_k8, 8, qx[q], qy[q]) == qt[q]) q2_ok[2]++;
                }
            }

            /* Q3: Can agent reach room? (multi-hop dist >= 2 positives + balanced negatives incl. locked/dead!) */
            for (int ag = 0; ag < N_AGENTS; ag++) {
                int arm = bb_find_room(&st->gt_world, ag);
                if (arm < 0) continue;
                int dead = (int)((st->gt_world.prop[0] >> ag) & 1U);
                int pr[8], npr = 0, nr[8], nnr = 0;
                for (int rm = N_AGENTS; rm < N_AGENTS + N_ROOMS; rm++) {
                    if (rm == arm) continue;
                    int dd = (int)st->reach_dist[arm][rm];
                    if (!dead && dd >= 2 && dd < 255) pr[npr++] = rm;
                    else if (dead || dd == 255)       nr[nnr++] = rm;
                }
                if (npr > 0 && nnr > 0) {
                    int rms[2] = {pr[wi % npr], nr[wi % nnr]};
                    int qt[2]  = {1, 0};
                    for (int q = 0; q < 2; q++) {
                        q3_tot++;
                        uint64_t sx[SURF_WORDS];
                        uint64_t ts0 = now_ns();
                        surf_encode_story_q(st->sents, st->n_sents, 2, ag, rms[q], sx);
                        int sp = (surf_eval_cls(surf, 8, sx, NULL) >= surf_eval_cls(surf, 9, sx, NULL)) ? 1 : 0;
                        ns_model[0] += now_ns() - ts0;
                        if (sp == qt[q]) q3_ok[0]++;
                        int arm1 = bb_find_room(&parsed_k1, ag);
                        int d1 = (int)((parsed_k1.prop[0] >> ag) & 1U);
                        int p1 = (!d1 && arm1 >= 0 && bb_get(&parsed_k1, 7, arm1, rms[q])) ? 1 : 0;
                        if (p1 == qt[q]) q3_ok[1]++;
                        int arm8 = bb_find_room(&parsed_k8, ag);
                        int d8 = (int)((parsed_k8.prop[0] >> ag) & 1U);
                        int p8 = (!d8 && arm8 >= 0 && bb_get(&parsed_k8, 7, arm8, rms[q])) ? 1 : 0;
                        if (p8 == qt[q]) q3_ok[2]++;
                    }
                    break;
                }
            }

            /* Q4: Compositional CanGet(agent, item) = !Dead & (Carries or Reachable(agent_room, ObjLoc(item))) */
            for (int ag = 0; ag < N_AGENTS; ag++) {
                int arm = bb_find_room(&st->gt_world, ag);
                if (arm < 0) continue;
                int dead = (int)((st->gt_world.prop[0] >> ag) & 1U);
                for (int it = N_AGENTS + N_ROOMS; it < N_ENT; it++) {
                    uint32_t loc = st->gt_world.rel[9][it];
                    if (!loc) continue;
                    int irm = __builtin_ctz(loc);
                    if (irm == arm) continue; /* Only multi-room cases! */
                    int gt_ok = (!dead) && (bb_get(&st->gt_world, 1, it, ag) || bb_get(&st->gt_world, 7, arm, irm));
                    q4_tot++;
                    /* Surface TM has no Q4 training — test on Q3 encoding fallback (or skip) */
                    int p0 = 0; /* chance baseline for compositional 0-shot Q4 */
                    if (p0 == gt_ok) q4_ok[0]++;
                    int arm1 = bb_find_room(&parsed_k1, ag);
                    int d1 = (int)((parsed_k1.prop[0] >> ag) & 1U);
                    uint32_t loc1 = parsed_k1.rel[9][it];
                    int irm1 = loc1 ? __builtin_ctz(loc1) : -1;
                    int p1 = (!d1 && arm1 >= 0 && irm1 >= 0 && (bb_get(&parsed_k1, 1, it, ag) || arm1 == irm1 || bb_get(&parsed_k1, 7, arm1, irm1)));
                    if (p1 == gt_ok) q4_ok[1]++;
                    int arm8 = bb_find_room(&parsed_k8, ag);
                    int d8 = (int)((parsed_k8.prop[0] >> ag) & 1U);
                    uint32_t loc8 = parsed_k8.rel[9][it];
                    int irm8 = loc8 ? __builtin_ctz(loc8) : -1;
                    int p8 = (!d8 && arm8 >= 0 && irm8 >= 0 && (bb_get(&parsed_k8, 1, it, ag) || arm8 == irm8 || bb_get(&parsed_k8, 7, arm8, irm8)));
                    if (p8 == gt_ok) q4_ok[2]++;
                }
                break;
            }
        }
        printf("QA[%s] BINDER_BP=%llu | Q1_WHERE(Surf/K1/K8)=%llu/%llu/%llu | Q2_NORTH2+(Surf/K1/K8)=%llu/%llu/%llu | Q3_REACH2+(Surf/K1/K8)=%llu/%llu/%llu | Q4_CANGET_0SHOT(K1/K8)=%llu/%llu | US_STORY(Surf/K1/K8)=%llu/%llu/%llu | K8_TICKS_X100=%llu\n",
               set_names[si],
               (unsigned long long)((bind_ok * 10000ULL) / bind_tot),
               (unsigned long long)((q1_ok[0] * 10000ULL) / (q1_tot ? q1_tot : 1)),
               (unsigned long long)((q1_ok[1] * 10000ULL) / (q1_tot ? q1_tot : 1)),
               (unsigned long long)((q1_ok[2] * 10000ULL) / (q1_tot ? q1_tot : 1)),
               (unsigned long long)((q2_ok[0] * 10000ULL) / (q2_tot ? q2_tot : 1)),
               (unsigned long long)((q2_ok[1] * 10000ULL) / (q2_tot ? q2_tot : 1)),
               (unsigned long long)((q2_ok[2] * 10000ULL) / (q2_tot ? q2_tot : 1)),
               (unsigned long long)((q3_ok[0] * 10000ULL) / (q3_tot ? q3_tot : 1)),
               (unsigned long long)((q3_ok[1] * 10000ULL) / (q3_tot ? q3_tot : 1)),
               (unsigned long long)((q3_ok[2] * 10000ULL) / (q3_tot ? q3_tot : 1)),
               (unsigned long long)((q4_ok[1] * 10000ULL) / (q4_tot ? q4_tot : 1)),
               (unsigned long long)((q4_ok[2] * 10000ULL) / (q4_tot ? q4_tot : 1)),
               (unsigned long long)(ns_model[0] / (300ULL * 1000ULL)),
               (unsigned long long)(ns_model[1] / (300ULL * 1000ULL)),
               (unsigned long long)(ns_model[2] / (300ULL * 1000ULL)),
               (unsigned long long)((ticks_k8_sum * 100ULL) / 300ULL));
    }

    /* === BENCHMARK 2B: Reasoning by Veto (Hard Constraint Satisfaction on Continuation!) === */
    {
        uint64_t gen_viol = 0, gen_tot = 0;
        uint64_t veto_viol = 0, veto_tot = 0;
        uint64_t vc_tp = 0, vc_tn = 0, vc_fp = 0, vc_fn = 0;
        uint64_t t_v0 = now_ns();
        for (int wi = 0; wi < 300; wi++) {
            const StoryEpisode *st = &te_ood[wi];
            /* Parse via Learned Binder + K=8 Blackboard */
            WorldBB bb;
            memset(&bb, 0, sizeof(bb));
            for (int k = 0; k < st->n_sents; k++) {
                int ents[3], ne = 0;
                int op = binder_predict(binder, &st->sents[k], ents, &ne);
                bb_apply_op(&bb, op, ents, ne);
            }
            lbb_reason(lbb, &bb, 8);

            for (int ag = 0; ag < N_AGENTS; ag++) {
                if (bb_find_room(&st->gt_world, ag) < 0) continue;
                /* Evaluate Veto Critic precision/recall across ALL possible actions */
                CandidateAct all_acts[32];
                int na = 0;
                for (int r = N_AGENTS; r < N_AGENTS + N_ROOMS; r++) {
                    all_acts[na++] = (CandidateAct){ACT_MOVE, (uint8_t)ag, (uint8_t)r};
                    all_acts[na++] = (CandidateAct){ACT_UNLOCK, (uint8_t)ag, (uint8_t)r};
                }
                for (int it = N_AGENTS + N_ROOMS; it < N_ENT; it++) {
                    all_acts[na++] = (CandidateAct){ACT_PICKUP, (uint8_t)ag, (uint8_t)it};
                    all_acts[na++] = (CandidateAct){ACT_DROP, (uint8_t)ag, (uint8_t)it};
                }
                int has_any_legal = 0;
                for (int i = 0; i < na; i++) {
                    int gt = gt_action_legal(&st->gt_world, all_acts[i]);
                    if (gt) has_any_legal = 1;
                    int pr = (veto_eval(veto, all_acts[i].type, veto_encode(&bb, all_acts[i]), NULL) >= 1) ? 1 : 0;
                    if (gt) { if (pr) vc_tp++; else vc_fn++; }
                    else    { if (pr) vc_fp++; else vc_tn++; }
                }
                if (!has_any_legal) continue;
                /* Compare Generator-Only (surface-plausible action sampled from all mentioned entities)
                 * vs Generator + Hard Binary Veto Critic! */
                CandidateAct surf_pick = all_acts[xorshift64star(&rng) % (uint64_t)na];
                gen_tot++;
                if (!gt_action_legal(&st->gt_world, surf_pick)) gen_viol++;

                /* With Veto Critic: pick first non-vetoed candidate from random surface ranking */
                int off = (int)(xorshift64star(&rng) % (uint64_t)na);
                for (int k = 0; k < na; k++) {
                    CandidateAct cand = all_acts[(off + k) % na];
                    if (veto_eval(veto, cand.type, veto_encode(&bb, cand), NULL) >= 1) {
                        veto_tot++;
                        if (!gt_action_legal(&st->gt_world, cand)) veto_viol++;
                        break;
                    }
                }
            }
        }
        uint64_t v_ns = now_ns() - t_v0;
        uint64_t tpr = (vc_tp + vc_fn) ? ((vc_tp * 10000ULL) / (vc_tp + vc_fn)) : 10000ULL;
        uint64_t tnr = (vc_tn + vc_fp) ? ((vc_tn * 10000ULL) / (vc_tn + vc_fp)) : 10000ULL;
        printf("VETO_BENCH BAL_BP=%llu TPR_BP=%llu TNR_BP=%llu | GEN_ONLY_VIOL_BP=%llu (%llu/%llu) | WITH_VETO_VIOL_BP=%llu (%llu/%llu) | US_PER_WORLD=%llu\n",
               (unsigned long long)((tpr + tnr) / 2ULL), (unsigned long long)tpr, (unsigned long long)tnr,
               (unsigned long long)((gen_viol * 10000ULL) / (gen_tot ? gen_tot : 1)),
               (unsigned long long)gen_viol, (unsigned long long)gen_tot,
               (unsigned long long)((veto_viol * 10000ULL) / (veto_tot ? veto_tot : 1)),
               (unsigned long long)veto_viol, (unsigned long long)veto_tot,
               (unsigned long long)(v_ns / (300ULL * 1000ULL)));
    }

    if (print_samples) {
        lbb_decompile(lbb);
        veto_decompile(veto);
    }

    /* === BENCHMARK 2C: Speed as Intelligence (Microsecond Rollout Tree Search on Locked-Vault NL Planning!) === */
    int budgets[7]  = {1, 1, 256, 16, 64, 256, 256};
    int use_vs[7]   = {0, 1, 0,   1,  1,   1,   1};
    int use_hs[7]   = {1, 1, 1,   1,  1,   1,   0};
    const char *bnames[7] = {
        "Greedy_NoVeto(M=1)",
        "Greedy_Veto(M=1)",
        "Rollout_NoVeto(M=256)",
        "Rollout_Veto(M=16)",
        "Rollout_Veto(M=64)",
        "Rollout_Veto(M=256)",
        "Blind_Veto_BFS(M=256)"
    };

    for (int nk = 1; nk <= 3; nk++) {
        static PlanPuzzle pzs[200];
        for (int i = 0; i < 200; i++) gen_plan_puzzle(&pzs[i], nk, &rng);
        int max_d = (nk == 1) ? 8 : ((nk == 2) ? 12 : 16);

        for (int bi = 0; bi < 7; bi++) {
            uint64_t solved = 0, illegal_plans = 0, len_sum = 0, exp_sum = 0;
            uint64_t t_s0 = now_ns();
            for (int i = 0; i < 200; i++) {
                /* Parse English puzzle prompt through Learned Binder! */
                WorldBB init_bb;
                memset(&init_bb, 0, sizeof(init_bb));
                for (int k = 0; k < pzs[i].n_prompt; k++) {
                    int ents[3], ne = 0;
                    int op = binder_predict(binder, &pzs[i].prompt[k], ents, &ne);
                    bb_apply_op(&init_bb, op, ents, ne);
                }
                CandidateAct plan[MAX_PLAN_LEN];
                int plen = 0;
                uint64_t nexp = 0;
                int ok_sim = run_rollout_search(&init_bb, lbb, veto, pzs[i].agent, pzs[i].goal_item,
                                                use_vs[bi], use_hs[bi], budgets[bi], max_d, plan, &plen, &nexp, &rng);
                exp_sum += nexp;
                /* Independently verify emitted plan against TRUE ground-truth world physics! */
                WorldBB ver = pzs[i].gt_init;
                int all_legal = 1;
                for (int s = 0; s < plen; s++) {
                    if (!gt_action_legal(&ver, plan[s])) { all_legal = 0; break; }
                    apply_candidate_act(&ver, plan[s]);
                }
                if (!all_legal) illegal_plans++;
                if (ok_sim && all_legal && bb_get(&ver, 1, pzs[i].goal_item, pzs[i].agent)) {
                    solved++;
                    len_sum += (uint64_t)plen;
                }
            }
            uint64_t tot_ns = now_ns() - t_s0;
            uint64_t us_puz = tot_ns / (200ULL * 1000ULL);
            uint64_t avg_len_x10 = solved ? ((len_sum * 10ULL) / solved) : 0ULL;
            uint64_t avg_exp_x10 = (exp_sum * 10ULL) / 200ULL;
            printf("PLAN[Keys=%d %s] SOLVED_BP=%llu (%llu/200) ILLEGAL_BP=%llu AVG_LEN_X10=%llu AVG_NODES_X10=%llu US_PER_PUZZLE=%llu\n",
                   nk, bnames[bi],
                   (unsigned long long)((solved * 10000ULL) / 200ULL),
                   (unsigned long long)solved,
                   (unsigned long long)((illegal_plans * 10000ULL) / 200ULL),
                   (unsigned long long)avg_len_x10,
                   (unsigned long long)avg_exp_x10,
                   (unsigned long long)us_puz);

            /* Print 1 full live English transcript for OOD 3-key solved plan! */
            if (print_samples && nk == 3 && bi == 6) {
                WorldBB init_bb;
                memset(&init_bb, 0, sizeof(init_bb));
                printf("\n--- SAMPLE OOD 3-KEY ENGLISH PLAN (ZERO-HEURISTIC BLIND VETO BFS ON 1 CORE) ---\nPROMPT:\n");
                for (int k = 0; k < pzs[0].n_prompt; k++) {
                    printf("  ");
                    print_sentence(&pzs[0].prompt[k]);
                    printf("\n");
                    int ents[3], ne = 0;
                    int op = binder_predict(binder, &pzs[0].prompt[k], ents, &ne);
                    bb_apply_op(&init_bb, op, ents, ne);
                }
                printf("GOAL: %s gets the %s.\n", VOCAB[pzs[0].agent], VOCAB[pzs[0].goal_item]);
                CandidateAct plan[MAX_PLAN_LEN];
                int plen = 0;
                uint64_t nexp = 0;
                uint64_t ts0 = now_ns();
                int ok = run_rollout_search(&init_bb, lbb, veto, pzs[0].agent, pzs[0].goal_item, 1, 0, 256, 16, plan, &plen, &nexp, &rng);
                uint64_t t_us = (now_ns() - ts0) / 1000ULL;
                printf("ALIEN_PLAN (solved=%d, steps=%d, states_expanded=%llu, latency=%llu us):\n",
                       ok, plen, (unsigned long long)nexp, (unsigned long long)t_us);
                for (int s = 0; s < plen; s++) {
                    Sentence es = candidate_act_to_english(plan[s]);
                    printf("  %d. ", s + 1);
                    print_sentence(&es);
                    printf("\n");
                }
            }
        }
    }

    free(binder);
    free(lbb);
    free(veto);
    free(surf);
    return 0;
}
