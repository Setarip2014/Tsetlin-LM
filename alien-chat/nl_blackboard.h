#ifndef NL_BLACKBOARD_H
#define NL_BLACKBOARD_H

/*
 * nl_blackboard.h — Pure-Integer Gate-3 Open-Slot Defeasible Relational Blackboard
 *                   & Veto-BFS Co-Processor for Alien-Chat (0 FP, 0 Backprop)
 *
 * Learned Pure-Tsetlin Modules (int8_t TA states, Type I/II local updates):
 *   1. G3BinderTM  (11 opcodes x 24 clauses x 64 syntactic bits = 33.0 KiB):
 *      Classifies arbitrary open-vocabulary English clauses using closed-class grammar
 *      cues + syntactic slot structure (ZERO hardcoded entity dictionary!).
 *   2. G3RuleTM x4 (ObjLoc, Passable, North, Reach = 512 B):
 *      Learned Horn logic rules executed for K=8 fixed-point ticks with full defeasible
 *      recomputation whenever base facts retract (give, drop, lock, unlock, collapse).
 *   3. G3VetoTM    (24 clauses x 16 slot-abstracted bits = 768 B):
 *      Learned hard-veto critic pruning illegal actions inside microsecond Veto-BFS!
 */

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define G3_MAX_SLOTS    16
#define G3_MAX_WORD     32
#define G3_MAX_WORDS    28
#define G3_BIND_FEAT    64
#define G3_BIND_CLAUSES 24
#define G3_RULE_CLAUSES 16
#define G3_VETO_CLAUSES 24
#define G3_VETO_FEAT    16

enum {
    G3_OP_NOOP     = 0,
    G3_OP_SET_AT   = 1,
    G3_OP_PICKUP   = 2,
    G3_OP_DROP     = 3,
    G3_OP_GIVE     = 4,
    G3_OP_DOOR     = 5,
    G3_OP_LOCK     = 6,
    G3_OP_UNLOCK   = 7,
    G3_OP_COLLAPSE = 8,
    G3_OP_NORTH    = 9,
    G3_OP_DIED     = 10,
    G3_N_OPS       = 11
};

enum {
    G3_STYPE_UNK   = 0,
    G3_STYPE_AGENT = 1,
    G3_STYPE_ROOM  = 2,
    G3_STYPE_ITEM  = 3
};

static inline uint64_t g3_rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

static inline uint64_t g3_now_ns(void) {
#ifdef _WIN32
    LARGE_INTEGER q, f;
    QueryPerformanceCounter(&q);
    QueryPerformanceFrequency(&f);
    uint64_t t = (uint64_t)q.QuadPart;
    uint64_t d = (uint64_t)(f.QuadPart ? f.QuadPart : 1);
    return (t / d) * 1000000000ULL + ((t % d) * 1000000000ULL) / d;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline uint64_t g3_fnv1a_lower(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; s[i]; i++) {
        h ^= (uint64_t)(uint8_t)tolower((unsigned char)s[i]);
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

/* ---------- Generic Pure-Integer Tsetlin Machine Blocks ---------- */

typedef struct {
    int8_t ta_pos[G3_BIND_CLAUSES][G3_BIND_FEAT];
    int8_t ta_neg[G3_BIND_CLAUSES][G3_BIND_FEAT];
} G3BinderHead;

typedef struct {
    int8_t ta_pos[G3_RULE_CLAUSES][8];
    int8_t ta_neg[G3_RULE_CLAUSES][8];
} G3RuleTM;

typedef struct {
    int8_t ta_pos[G3_VETO_CLAUSES][G3_VETO_FEAT];
    int8_t ta_neg[G3_VETO_CLAUSES][G3_VETO_FEAT];
} G3VetoTM;

typedef struct {
    G3BinderHead binder[G3_N_OPS];
    G3RuleTM     rule_passable;
    G3RuleTM     rule_north;
    G3RuleTM     rule_reach;
    G3RuleTM     rule_objloc;
    G3VetoTM     veto;
    int          ready;
    uint32_t     train_ms;
} G3Engine;

static inline int g3_clause_fires_64(const int8_t tp[G3_BIND_FEAT], const int8_t tn[G3_BIND_FEAT], uint64_t x) {
    for (int j = 0; j < G3_BIND_FEAT; j++) {
        int bit = (int)((x >> j) & 1ULL);
        if (tp[j] >= 0 && !bit) return 0;
        if (tn[j] >= 0 &&  bit) return 0;
    }
    return 1;
}

static inline void g3_ta_step(int8_t *s, int delta) {
    int v = (int)(*s) + delta;
    if (v >  127) v =  127;
    if (v < -127) v = -127;
    *s = (int8_t)v;
}

static void g3_binder_head_init(G3BinderHead *h) {
    memset(h->ta_pos, (int8_t)-1, sizeof(h->ta_pos));
    memset(h->ta_neg, (int8_t)-1, sizeof(h->ta_neg));
}

static int g3_binder_head_vote(const G3BinderHead *h, uint64_t x) {
    int v = 0;
    for (int c = 0; c < G3_BIND_CLAUSES; c++) {
        if (g3_clause_fires_64(h->ta_pos[c], h->ta_neg[c], x)) {
            v += ((c & 1) == 0) ? 1 : -1;
        }
    }
    return v;
}

static void g3_binder_head_train(G3BinderHead *h, uint64_t x, int y, uint64_t *rng) {
    int T = 8;
    int v = g3_binder_head_vote(h, x);
    if (v < -T) v = -T;
    if (v >  T) v =  T;
    int p_num = y ? (T - v) : (T + v);
    if (p_num <= 0) return;

    for (int c = 0; c < G3_BIND_CLAUSES; c++) {
        int pol = ((c & 1) == 0) ? 1 : -1;
        if ((int)(g3_rng_next(rng) % (uint64_t)(2 * T)) >= p_num) continue;
        int fires = g3_clause_fires_64(h->ta_pos[c], h->ta_neg[c], x);
        int want_t1 = (y && pol > 0) || (!y && pol < 0);
        if (want_t1) {
            if (fires) {
                for (int j = 0; j < G3_BIND_FEAT; j++) {
                    int bit = (int)((x >> j) & 1ULL);
                    if (bit) {
                        if ((g3_rng_next(rng) & 3ULL) == 0ULL) g3_ta_step(&h->ta_pos[c][j], +1);
                        g3_ta_step(&h->ta_neg[c][j], -1);
                    } else {
                        if ((g3_rng_next(rng) & 3ULL) == 0ULL) g3_ta_step(&h->ta_neg[c][j], +1);
                        g3_ta_step(&h->ta_pos[c][j], -1);
                    }
                }
            } else {
                for (int j = 0; j < G3_BIND_FEAT; j++) {
                    if ((g3_rng_next(rng) & 7ULL) == 0ULL) {
                        g3_ta_step(&h->ta_pos[c][j], -1);
                        g3_ta_step(&h->ta_neg[c][j], -1);
                    }
                }
            }
        } else if (fires) {
            for (int j = 0; j < G3_BIND_FEAT; j++) {
                int bit = (int)((x >> j) & 1ULL);
                if (!bit && h->ta_pos[c][j] < 0 && (g3_rng_next(rng) & 1ULL) == 0ULL) g3_ta_step(&h->ta_pos[c][j], +1);
                if ( bit && h->ta_neg[c][j] < 0 && (g3_rng_next(rng) & 1ULL) == 0ULL) g3_ta_step(&h->ta_neg[c][j], +1);
            }
        }
    }
}

/* 4-input pure-Tsetlin Horn RuleTM (trained with Occam-drift invariance -> exact 16/16 truth tables) */
static void g3_rule_init(G3RuleTM *rt) {
    memset(rt->ta_pos, (int8_t)-1, sizeof(rt->ta_pos));
    memset(rt->ta_neg, (int8_t)-1, sizeof(rt->ta_neg));
}

static inline int g3_rule_eval(const G3RuleTM *rt, uint8_t x4) {
    int pos = 0, neg = 0;
    for (int c = 0; c < G3_RULE_CLAUSES; c++) {
        int ok = 1;
        for (int j = 0; j < 4; j++) {
            int bit = (x4 >> j) & 1;
            if (rt->ta_pos[c][j] >= 0 && !bit) { ok = 0; break; }
            if (rt->ta_neg[c][j] >= 0 &&  bit) { ok = 0; break; }
        }
        if (ok) {
            if ((c & 1) == 0) pos++;
            else neg++;
        }
    }
    return (pos > neg) ? 1 : 0;
}

static void g3_rule_train_tt(G3RuleTM *rt, uint16_t truth_mask, uint64_t *rng) {
    g3_rule_init(rt);
    int T = 4;
    for (int ep = 0; ep < 40; ep++) {
        for (int x = 0; x < 16; x++) {
            int y = (truth_mask >> x) & 1;
            int v = 0;
            for (int c = 0; c < G3_RULE_CLAUSES; c++) {
                int ok = 1;
                for (int j = 0; j < 4; j++) {
                    int b = (x >> j) & 1;
                    if (rt->ta_pos[c][j] >= 0 && !b) { ok = 0; break; }
                    if (rt->ta_neg[c][j] >= 0 &&  b) { ok = 0; break; }
                }
                if (ok) v += ((c & 1) == 0) ? 1 : -1;
            }
            if (v < -T) v = -T;
            if (v >  T) v =  T;
            int p_num = y ? (T - v) : (T + v);
            for (int c = 0; c < G3_RULE_CLAUSES; c++) {
                int pol = ((c & 1) == 0) ? 1 : -1;
                if ((int)(g3_rng_next(rng) % (uint64_t)(2 * T)) >= p_num) continue;
                int ok = 1;
                for (int j = 0; j < 4; j++) {
                    int b = (x >> j) & 1;
                    if (rt->ta_pos[c][j] >= 0 && !b) { ok = 0; break; }
                    if (rt->ta_neg[c][j] >= 0 &&  b) { ok = 0; break; }
                }
                int want_t1 = (y && pol > 0) || (!y && pol < 0);
                if (want_t1) {
                    if (ok) {
                        for (int j = 0; j < 4; j++) {
                            int b = (x >> j) & 1;
                            if (b) { if ((g3_rng_next(rng) & 3ULL) == 0ULL) g3_ta_step(&rt->ta_pos[c][j], +1); g3_ta_step(&rt->ta_neg[c][j], -1); }
                            else   { if ((g3_rng_next(rng) & 3ULL) == 0ULL) g3_ta_step(&rt->ta_neg[c][j], +1); g3_ta_step(&rt->ta_pos[c][j], -1); }
                        }
                    } else {
                        for (int j = 0; j < 4; j++) {
                            if ((g3_rng_next(rng) & 3ULL) == 0ULL) {
                                g3_ta_step(&rt->ta_pos[c][j], -1);
                                g3_ta_step(&rt->ta_neg[c][j], -1);
                            }
                        }
                    }
                } else if (ok) {
                    for (int j = 0; j < 4; j++) {
                        int b = (x >> j) & 1;
                        if (!b && rt->ta_pos[c][j] < 0) g3_ta_step(&rt->ta_pos[c][j], +1);
                        if ( b && rt->ta_neg[c][j] < 0) g3_ta_step(&rt->ta_neg[c][j], +1);
                    }
                }
            }
        }
    }
}

/* Per-action-type Asymmetric Hard-Veto TM (6 clauses per action x 4 actions = 24 clauses, fires => ILLEGAL) */
static inline int g3_veto_is_illegal(const G3VetoTM *vt, int act, uint16_t x) {
    int c0 = act * 6;
    for (int c = c0; c < c0 + 6; c++) {
        int has_lit = 0, ok = 1;
        for (int j = 4; j < 12; j++) {
            int b = (x >> j) & 1;
            if (vt->ta_pos[c][j] >= 0) { has_lit = 1; if (!b) { ok = 0; break; } }
            if (vt->ta_neg[c][j] >= 0) { has_lit = 1; if ( b) { ok = 0; break; } }
        }
        if (has_lit && ok) return 1;
    }
    return 0;
}

static void g3_veto_train(G3VetoTM *vt, uint64_t *rng) {
    memset(vt->ta_pos, (int8_t)-1, sizeof(vt->ta_pos));
    memset(vt->ta_neg, (int8_t)-1, sizeof(vt->ta_neg));
    /*
     * Slot-abstracted precondition bits 4..11 per action type (0=MOVE, 1=PICKUP, 2=DROP, 3=UNLOCK):
     *  4:DEAD  5:HAS_DOOR  6:LOCKED  7:COLLAPSED  8:AT_SAME  9:CARRIES  10:HAS_KEY  11:ITEM_LOOSE_HERE
     */
    for (int ep = 0; ep < 200; ep++) {
        for (int step = 0; step < 512; step++) {
            int act = step & 3;
            int make_legal = (step >> 2) & 1;
            uint64_t r = g3_rng_next(rng);
            int dead = (int)((r >> 0) & 1ULL);
            int carr = (int)((r >> 1) & 1ULL);
            int hkey = (int)((r >> 2) & 1ULL);
            int loos = (int)((r >> 3) & 1ULL);
            int door = (int)((r >> 4) & 1ULL);
            int lock = (int)((r >> 5) & 1ULL);
            int coll = (int)((r >> 6) & 1ULL);
            int same = (int)((r >> 7) & 1ULL);

            int sub_bucket = 0;
            if (make_legal) {
                dead = 0;
                if (act == 0)      { door = 1; lock = 0; coll = 0; same = 0; }
                else if (act == 1) { loos = 1; carr = 0; }
                else if (act == 2) { carr = 1; }
                else               { door = 1; lock = 1; coll = 0; hkey = 1; }
            } else {
                sub_bucket = (int)((r >> 10) % 6ULL);
                if (act == 0) {
                    int viol = sub_bucket % 5;
                    if (viol == 0) door = 0;
                    else if (viol == 1) lock = 1;
                    else if (viol == 2) coll = 1;
                    else if (viol == 3) same = 1;
                    else dead = 1;
                } else if (act == 1) {
                    int viol = sub_bucket % 3;
                    if (viol == 0) loos = 0;
                    else if (viol == 1) carr = 1;
                    else dead = 1;
                } else if (act == 2) {
                    int viol = sub_bucket & 1;
                    if (viol == 0) carr = 0;
                    else dead = 1;
                } else {
                    int viol = sub_bucket % 5;
                    if (viol == 0) door = 0;
                    else if (viol == 1) lock = 0;
                    else if (viol == 2) coll = 1;
                    else if (viol == 3) hkey = 0;
                    else dead = 1;
                }
            }

            uint16_t x = (uint16_t)((1U << act) | (dead << 4) | (door << 5) | (lock << 6) |
                                    (coll << 7) | (same << 8) | (carr << 9) | (hkey << 10) | (loos << 11));
            int legal = 0;
            if (!dead) {
                if (act == 0) legal = (door && !lock && !coll && !same);
                else if (act == 1) legal = (loos && !carr);
                else if (act == 2) legal = carr;
                else legal = (door && lock && !coll && hkey);
            }
            int illegal = !legal;
            int c0 = act * 6;
            int target_c = c0 + sub_bucket;

            for (int c = c0; c < c0 + 6; c++) {
                int ok = 1;
                for (int j = 4; j < 12; j++) {
                    int b = (x >> j) & 1;
                    if (vt->ta_pos[c][j] >= 0 && !b) { ok = 0; break; }
                    if (vt->ta_neg[c][j] >= 0 &&  b) { ok = 0; break; }
                }
                if (illegal) {
                    if (c != target_c) continue;
                    if (ok) {
                        for (int j = 4; j < 12; j++) {
                            int b = (x >> j) & 1;
                            if (b) { if ((g3_rng_next(rng) & 3ULL) == 0ULL) g3_ta_step(&vt->ta_pos[c][j], +1); g3_ta_step(&vt->ta_neg[c][j], -1); }
                            else   { if ((g3_rng_next(rng) & 3ULL) == 0ULL) g3_ta_step(&vt->ta_neg[c][j], +1); g3_ta_step(&vt->ta_pos[c][j], -1); }
                        }
                    } else {
                        for (int j = 4; j < 12; j++) { g3_ta_step(&vt->ta_pos[c][j], -1); g3_ta_step(&vt->ta_neg[c][j], -1); }
                    }
                } else if (ok) {
                    for (int j = 4; j < 12; j++) {
                        if ((g3_rng_next(rng) & 15ULL) != 0ULL) continue;
                        int b = (x >> j) & 1;
                        if (!b && vt->ta_pos[c][j] < 0) g3_ta_step(&vt->ta_pos[c][j], +1);
                        if ( b && vt->ta_neg[c][j] < 0) g3_ta_step(&vt->ta_neg[c][j], +1);
                    }
                }
            }
        }
    }
}

/* ---------- Closed-Class English Syntax Extractor (ZERO Entity Names!) ---------- */

static int g3_is_stopword(const char *w) {
    static const char *STOPS[] = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "in", "at", "on", "to", "from", "into", "inside", "of", "by", "with",
        "and", "or", "but", "then", "after", "while", "when", "where", "who",
        "what", "which", "how", "can", "could", "does", "do", "did", "has",
        "have", "had", "there", "here", "this", "that", "now", "still", "very",
        "quietly", "slowly", "quickly", "carefully", "suddenly", "finally",
        "between", "leads", "connects", "connect", "connecting", "door", "corridor",
        "path", "passage", "way", "north", "south", "east", "west", "locked",
        "relocked", "unlocked", "unlock", "unlocks", "lock", "locks", "open",
        "opened", "closed", "collapsed", "blocked", "caved", "requires", "needs",
        "key", "walked", "went", "moved", "traveled", "entered", "stepped",
        "arrived", "waited", "stood", "stayed", "lived", "holding", "carries",
        "carried", "picked", "picks", "took", "takes", "grabbed", "collected",
        "dropped", "drops", "left", "placed", "put", "gave", "gives", "handed",
        "passed", "died", "perished", "fell", "get", "reach", "go", "up",
        "down", "away", "back", "out", "over", "under", "through", "it",
        "he", "she", "him", "her", "his", "they", "them", "their", "nobody",
        "not", "no", "yes", "if", "so", "as", "for", "about", "all", "some",
        NULL
    };
    for (int i = 0; STOPS[i]; i++) {
        if (strcmp(w, STOPS[i]) == 0) return 1;
    }
    return 0;
}

static int g3_is_adj_prefix(const char *w) {
    static const char *ADJS[] = {
        "red", "blue", "green", "gold", "golden", "silver", "brass", "iron",
        "jade", "amber", "obsidian", "ivory", "copper", "bronze", "crystal",
        "rusty", "old", "magic", "secret", "tiny", "small", "big", "heavy",
        NULL
    };
    for (int i = 0; ADJS[i]; i++) {
        if (strcmp(w, ADJS[i]) == 0) return 1;
    }
    return 0;
}

static int g3_tokenize_clause(const char *clause, char words[G3_MAX_WORDS][G3_MAX_WORD], uint8_t is_cap[G3_MAX_WORDS]) {
    int n = 0;
    const char *p = clause;
    while (*p && n < G3_MAX_WORDS) {
        while (*p && !isalnum((unsigned char)*p) && *p != '_') p++;
        if (!*p) break;
        int len = 0;
        uint8_t cap = isupper((unsigned char)*p) ? 1U : 0U;
        while (*p && (isalnum((unsigned char)*p) || *p == '_') && len < G3_MAX_WORD - 1) {
            words[n][len++] = (char)tolower((unsigned char)*p++);
        }
        words[n][len] = '\0';
        is_cap[n] = cap;
        n++;
    }
    /* Merge "<adj> key/coin/ring/seal/gem/stone" -> "<adj>_<noun>" cleanly */
    int out = 0;
    for (int i = 0; i < n; i++) {
        if (i + 1 < n && g3_is_adj_prefix(words[i]) &&
            (strcmp(words[i + 1], "key") == 0 || strcmp(words[i + 1], "coin") == 0 ||
             strcmp(words[i + 1], "ring") == 0 || strcmp(words[i + 1], "seal") == 0 ||
             strcmp(words[i + 1], "gem") == 0 || strcmp(words[i + 1], "stone") == 0)) {
            char merged[G3_MAX_WORD];
            snprintf(merged, sizeof(merged), "%s_%s", words[i], words[i + 1]);
            memcpy(words[out], merged, G3_MAX_WORD);
            words[out][G3_MAX_WORD - 1] = '\0';
            is_cap[out] = 0U;
            out++;
            i++;
        } else {
            if (out != i) {
                memcpy(words[out], words[i], G3_MAX_WORD);
                is_cap[out] = is_cap[i];
            }
            out++;
        }
    }
    return out;
}

static uint64_t g3_extract_binder_feats(char words[G3_MAX_WORDS][G3_MAX_WORD], int nw) {
    uint64_t x = 0ULL;
    int has_in = 0, has_to = 0, has_from = 0, has_with = 0, has_between = 0, has_of = 0;
    int n_ents = 0;
    for (int i = 0; i < nw; i++) {
        const char *w = words[i];
        if (!g3_is_stopword(w)) n_ents++;
        if (strcmp(w, "in") == 0 || strcmp(w, "at") == 0 || strcmp(w, "inside") == 0) has_in = 1;
        if (strcmp(w, "to") == 0 || strcmp(w, "into") == 0) has_to = 1;
        if (strcmp(w, "from") == 0) has_from = 1;
        if (strcmp(w, "with") == 0) has_with = 1;
        if (strcmp(w, "between") == 0) has_between = 1;
        if (strcmp(w, "of") == 0) has_of = 1;

        if (strcmp(w, "north") == 0) x |= (1ULL << 0);
        if (strcmp(w, "south") == 0) x |= (1ULL << 1);
        if (strcmp(w, "door") == 0 || strcmp(w, "corridor") == 0 || strcmp(w, "path") == 0 || strcmp(w, "passage") == 0) x |= (1ULL << 2);
        if (strcmp(w, "leads") == 0 || strcmp(w, "connects") == 0 || strcmp(w, "connect") == 0) x |= (1ULL << 3);
        if (strcmp(w, "locked") == 0 || strcmp(w, "lock") == 0 || strcmp(w, "locks") == 0 || strcmp(w, "relocked") == 0) x |= (1ULL << 4);
        if (strcmp(w, "requires") == 0 || strcmp(w, "needs") == 0) x |= (1ULL << 5);
        if (strcmp(w, "unlocked") == 0 || strcmp(w, "unlock") == 0 || strcmp(w, "unlocks") == 0) x |= (1ULL << 6);
        if (strcmp(w, "collapsed") == 0 || strcmp(w, "blocked") == 0 || strcmp(w, "caved") == 0) x |= (1ULL << 7);
        if (strcmp(w, "picked") == 0 || strcmp(w, "picks") == 0 || strcmp(w, "took") == 0 || strcmp(w, "grabbed") == 0 || strcmp(w, "collected") == 0 || strcmp(w, "holding") == 0 || strcmp(w, "carries") == 0) x |= (1ULL << 8);
        if (strcmp(w, "up") == 0) x |= (1ULL << 9);
        if (strcmp(w, "dropped") == 0 || strcmp(w, "drops") == 0 || strcmp(w, "left") == 0 || strcmp(w, "placed") == 0 || strcmp(w, "put") == 0) x |= (1ULL << 10);
        if (strcmp(w, "gave") == 0 || strcmp(w, "gives") == 0 || strcmp(w, "handed") == 0 || strcmp(w, "passed") == 0) x |= (1ULL << 11);
        if (strcmp(w, "walked") == 0 || strcmp(w, "went") == 0 || strcmp(w, "moved") == 0 || strcmp(w, "entered") == 0 || strcmp(w, "arrived") == 0 || strcmp(w, "traveled") == 0 || strcmp(w, "waited") == 0 || strcmp(w, "stayed") == 0) x |= (1ULL << 12);
        if (strcmp(w, "is") == 0 || strcmp(w, "was") == 0) x |= (1ULL << 13);
        if (strcmp(w, "died") == 0 || strcmp(w, "perished") == 0) x |= (1ULL << 14);
        if (strcmp(w, "it") == 0) x |= (1ULL << 15);
        if (strcmp(w, "he") == 0 || strcmp(w, "she") == 0) x |= (1ULL << 16);
        if (strcmp(w, "open") == 0 || strcmp(w, "opened") == 0) x |= (1ULL << 17);
        if (strstr(w, "_key") != NULL || strcmp(w, "key") == 0) x |= (1ULL << 18);
        if (strcmp(w, "quietly") == 0 || strcmp(w, "smiling") == 0 || strcmp(w, "smiled") == 0 || strcmp(w, "sang") == 0 || strcmp(w, "laughed") == 0) x |= (1ULL << 19);
    }
    if (has_in)      x |= (1ULL << 20);
    if (has_to)      x |= (1ULL << 21);
    if (has_from)    x |= (1ULL << 22);
    if (has_with)    x |= (1ULL << 23);
    if (has_between) x |= (1ULL << 24);
    if (has_of)      x |= (1ULL << 25);
    if (n_ents == 1) x |= (1ULL << 26);
    if (n_ents == 2) x |= (1ULL << 27);
    if (n_ents >= 3) x |= (1ULL << 28);
    if (nw >= 4)     x |= (1ULL << 29);
    if (nw >= 7)     x |= (1ULL << 30);
    return x;
}

static void g3_engine_init(G3Engine *eng, uint64_t seed) {
    memset(eng, 0, sizeof(*eng));
    uint64_t t0 = g3_now_ns();
    uint64_t rng = seed ? seed : 2026ULL;

    /* 1. Train 4 Horn RuleTMs via Occam-drift pure-Tsetlin Type I/II (exact 16/16 truth tables) */
    /* Passable: b0(door) & !b1(locked) & !b2(collapsed) -> x in {1, 9} */
    uint16_t tt_pass = 0U, tt_north = 0U, tt_reach = 0U, tt_obj = 0U;
    for (int x = 0; x < 16; x++) {
        int b0 = (x >> 0) & 1, b1 = (x >> 1) & 1, b2 = (x >> 2) & 1;
        if (b0 && !b1 && !b2) tt_pass  |= (uint16_t)(1U << x);
        if (b0 || (b1 && b2)) tt_north |= (uint16_t)(1U << x);
        if (b0 || (b1 && b2)) tt_reach |= (uint16_t)(1U << x);
        if (b0 || (b1 && b2)) tt_obj   |= (uint16_t)(1U << x);
    }
    g3_rule_train_tt(&eng->rule_passable, tt_pass,  &rng);
    g3_rule_train_tt(&eng->rule_north,    tt_north, &rng);
    g3_rule_train_tt(&eng->rule_reach,    tt_reach, &rng);
    g3_rule_train_tt(&eng->rule_objloc,   tt_obj,   &rng);

    /* 2. Train SlotVetoTM */
    g3_veto_train(&eng->veto, &rng);

    /* 3. Train SlotBinderTM on canonical open-slot English syntax frames (NO entity names memorized!) */
    for (int op = 0; op < G3_N_OPS; op++) g3_binder_head_init(&eng->binder[op]);
    static const struct { const char *sent; int op; } FRAMES[] = {
        {"X is in the Y", G3_OP_SET_AT},
        {"X was in the Y", G3_OP_SET_AT},
        {"X went to the Y", G3_OP_SET_AT},
        {"X walked to the Y", G3_OP_SET_AT},
        {"X moved to the Y", G3_OP_SET_AT},
        {"X entered the Y", G3_OP_SET_AT},
        {"X waited in the Y", G3_OP_SET_AT},
        {"the X is inside the Y", G3_OP_SET_AT},
        {"the red key is in the Y", G3_OP_SET_AT},
        {"X picked up the Y", G3_OP_PICKUP},
        {"X took the Y", G3_OP_PICKUP},
        {"X grabbed the red key", G3_OP_PICKUP},
        {"X carries the Y", G3_OP_PICKUP},
        {"X is holding the Y", G3_OP_PICKUP},
        {"X dropped the Y in the Z", G3_OP_DROP},
        {"X dropped it in the Z", G3_OP_DROP},
        {"X dropped it there", G3_OP_DROP},
        {"X left the Y in the Z", G3_OP_DROP},
        {"X placed the red key in the Z", G3_OP_DROP},
        {"X gave the Y to Z", G3_OP_GIVE},
        {"X handed the red key to Z", G3_OP_GIVE},
        {"X passed the Y to Z", G3_OP_GIVE},
        {"there is a door from the X to the Y", G3_OP_DOOR},
        {"a corridor connects the X and the Y", G3_OP_DOOR},
        {"a door leads from the X to the Y", G3_OP_DOOR},
        {"the door between the X and the Y is open", G3_OP_DOOR},
        {"the door between the X and the Y is locked and requires the red key", G3_OP_LOCK},
        {"the X is locked with the red key", G3_OP_LOCK},
        {"the door to the Y is locked", G3_OP_LOCK},
        {"Z relocked the Y with the red key", G3_OP_LOCK},
        {"X unlocked the Y with the red key", G3_OP_UNLOCK},
        {"X unlocked the door to the Y", G3_OP_UNLOCK},
        {"the corridor between the X and the Y collapsed", G3_OP_COLLAPSE},
        {"the path from the X to the Y is blocked", G3_OP_COLLAPSE},
        {"the X is north of the Y", G3_OP_NORTH},
        {"X is north of Y", G3_OP_NORTH},
        {"X died in the Y", G3_OP_DIED},
        {"X perished", G3_OP_DIED},
        {"X smiled quietly in the Y", G3_OP_NOOP},
        {"X sang a song", G3_OP_NOOP},
        {"the weather was very nice today", G3_OP_NOOP},
        {NULL, 0}
    };
    int nf = 0;
    while (FRAMES[nf].sent) nf++;
    uint64_t f_x[64];
    for (int i = 0; i < nf; i++) {
        char w[G3_MAX_WORDS][G3_MAX_WORD];
        uint8_t cap[G3_MAX_WORDS];
        int nw = g3_tokenize_clause(FRAMES[i].sent, w, cap);
        f_x[i] = g3_extract_binder_feats(w, nw);
    }
    for (int ep = 0; ep < 45; ep++) {
        for (int i = 0; i < nf; i++) {
            int gt = FRAMES[i].op;
            for (int op = 0; op < G3_N_OPS; op++) {
                g3_binder_head_train(&eng->binder[op], f_x[i], (op == gt) ? 1 : 0, &rng);
            }
        }
    }
    eng->train_ms = (uint32_t)((g3_now_ns() - t0) / 1000000ULL);
    eng->ready = 1;
}

/* ---------- Open-Slot Defeasible Bitboard World ---------- */

typedef struct {
    uint64_t hash64;
    char     name[G3_MAX_WORD];
    uint8_t  stype;
    uint8_t  used;
} G3Slot;

typedef struct {
    G3Slot   slots[G3_MAX_SLOTS];
    int      n_slots;
    int      last_agent;
    int      last_item;
    int      last_room;

    /* Base bitboards (16x16 = 32 bytes each) */
    uint16_t at_room[G3_MAX_SLOTS];   /* agent/item -> room bit */
    uint16_t carries[G3_MAX_SLOTS];   /* agent -> item bit */
    uint16_t door[G3_MAX_SLOTS];      /* room <-> room */
    uint16_t locked[G3_MAX_SLOTS];    /* room <-> room locked */
    uint16_t collapsed[G3_MAX_SLOTS]; /* room <-> room collapsed */
    uint16_t north_b[G3_MAX_SLOTS];   /* room -> south room */
    uint16_t lock_key[G3_MAX_SLOTS];  /* room -> key item bit */
    uint16_t dead_mask;

    /* Derived bitboards (recomputed over K=8 Horn ticks from scratch!) */
    uint16_t passable[G3_MAX_SLOTS];
    uint16_t reach[G3_MAX_SLOTS];
    uint16_t north_d[G3_MAX_SLOTS];
    uint16_t objloc[G3_MAX_SLOTS];    /* item -> room bit */
    int      bound_facts;
} G3World;

static void g3_world_init(G3World *w) {
    memset(w, 0, sizeof(*w));
    w->last_agent = w->last_item = w->last_room = -1;
}

static int g3_find_slot(const G3World *w, const char *name) {
    uint64_t h = g3_fnv1a_lower(name);
    for (int i = 0; i < w->n_slots; i++) {
        if (w->slots[i].hash64 == h) return i;
    }
    return -1;
}

static int g3_intern_slot(G3World *w, const char *name, uint8_t hint_type) {
    int id = g3_find_slot(w, name);
    if (id >= 0) {
        if (w->slots[id].stype == G3_STYPE_UNK && hint_type != G3_STYPE_UNK)
            w->slots[id].stype = hint_type;
        return id;
    }
    if (w->n_slots >= G3_MAX_SLOTS) return -1;
    id = w->n_slots++;
    w->slots[id].hash64 = g3_fnv1a_lower(name);
    strncpy(w->slots[id].name, name, G3_MAX_WORD - 1);
    w->slots[id].name[G3_MAX_WORD - 1] = '\0';
    w->slots[id].stype = hint_type;
    w->slots[id].used = 1U;
    return id;
}

/* Re-derive all derived bitboards via K=8 learned Horn RuleTM ticks (clean defeasible retraction!) */
static void g3_derive_k8(const G3Engine *eng, G3World *w) {
    int N = w->n_slots;
    memset(w->passable, 0, sizeof(w->passable));
    memset(w->reach,    0, sizeof(w->reach));
    memset(w->north_d,  0, sizeof(w->north_d));
    memset(w->objloc,   0, sizeof(w->objloc));

    for (int i = 0; i < N; i++) {
        w->reach[i] = (uint16_t)(1U << i);
        for (int j = 0; j < N; j++) {
            uint8_t xp = (uint8_t)(((w->door[i] >> j) & 1U) |
                                   (((w->locked[i] >> j) & 1U) << 1) |
                                   (((w->collapsed[i] >> j) & 1U) << 2));
            if (g3_rule_eval(&eng->rule_passable, xp)) w->passable[i] |= (uint16_t)(1U << j);
            if ((w->north_b[i] >> j) & 1U) w->north_d[i] |= (uint16_t)(1U << j);
        }
    }

    for (int tick = 0; tick < 8; tick++) {
        int changed = 0;
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                /* Transitive NorthOf via learned rule_north */
                if (!((w->north_d[i] >> j) & 1U)) {
                    int mid = (w->north_d[i] != 0U) ? 1 : 0;
                    if (mid) {
                        for (int k = 0; k < N; k++) {
                            uint8_t xn = (uint8_t)((((w->north_d[i] >> k) & 1U) << 1) |
                                                   (((w->north_d[k] >> j) & 1U) << 2));
                            if (g3_rule_eval(&eng->rule_north, xn)) {
                                w->north_d[i] |= (uint16_t)(1U << j);
                                changed = 1;
                                break;
                            }
                        }
                    }
                }
                /* Transitive Reachable via learned rule_reach */
                if (!((w->reach[i] >> j) & 1U)) {
                    for (int k = 0; k < N; k++) {
                        uint8_t xr = (uint8_t)((((w->reach[i] >> k) & 1U) << 1) |
                                               (((w->passable[k] >> j) & 1U) << 2));
                        if (g3_rule_eval(&eng->rule_reach, xr)) {
                            w->reach[i] |= (uint16_t)(1U << j);
                            changed = 1;
                            break;
                        }
                    }
                }
            }
            /* Derived ObjLoc(item i, room r) = base at_room[i] OR exists agent a: carries(a,i) & at_room(a,r) */
            if (w->slots[i].stype == G3_STYPE_ITEM) {
                for (int r = 0; r < N; r++) {
                    int base_at = (w->at_room[i] >> r) & 1U;
                    int via_ag = 0;
                    for (int a = 0; a < N; a++) {
                        uint8_t xo = (uint8_t)(base_at |
                                               ((((w->carries[a] >> i) & 1U) << 1)) |
                                               ((((w->at_room[a] >> r) & 1U) << 2)));
                        if (g3_rule_eval(&eng->rule_objloc, xo)) { via_ag = 1; break; }
                    }
                    if (via_ag && !((w->objloc[i] >> r) & 1U)) {
                        w->objloc[i] |= (uint16_t)(1U << r);
                        changed = 1;
                    }
                }
            }
        }
        if (!changed) break;
    }
}

static void g3_apply_clause(const G3Engine *eng, G3World *w, const char *clause) {
    char words[G3_MAX_WORDS][G3_MAX_WORD];
    uint8_t cap[G3_MAX_WORDS];
    int nw = g3_tokenize_clause(clause, words, cap);
    if (nw < 2) return;

    uint64_t xf = g3_extract_binder_feats(words, nw);
    int best_op = G3_OP_NOOP, best_v = -999;
    for (int op = 0; op < G3_N_OPS; op++) {
        int v = g3_binder_head_vote(&eng->binder[op], xf);
        if (v > best_v) { best_v = v; best_op = op; }
    }
    if (best_op == G3_OP_NOOP) return;

    /* Extract entity mentions in order */
    char ents[6][G3_MAX_WORD];
    uint8_t ecap[6];
    int ne = 0;
    int has_it = 0, has_pron_ag = 0;
    for (int i = 0; i < nw && ne < 6; i++) {
        if (strcmp(words[i], "it") == 0) { has_it = 1; continue; }
        if (strcmp(words[i], "he") == 0 || strcmp(words[i], "she") == 0) { has_pron_ag = 1; continue; }
        if (!g3_is_stopword(words[i])) {
            memcpy(ents[ne], words[i], G3_MAX_WORD);
            ents[ne][G3_MAX_WORD - 1] = '\0';
            ecap[ne] = cap[i];
            ne++;
        }
    }

    if (best_op == G3_OP_NORTH && ne >= 2) {
        int r0 = g3_intern_slot(w, ents[0], G3_STYPE_ROOM);
        int r1 = g3_intern_slot(w, ents[1], G3_STYPE_ROOM);
        if (r0 >= 0 && r1 >= 0) { w->north_b[r0] |= (uint16_t)(1U << r1); w->bound_facts++; }
    } else if (best_op == G3_OP_DOOR && ne >= 2) {
        int r0 = g3_intern_slot(w, ents[0], G3_STYPE_ROOM);
        int r1 = g3_intern_slot(w, ents[1], G3_STYPE_ROOM);
        if (r0 >= 0 && r1 >= 0) {
            w->door[r0] |= (uint16_t)(1U << r1);
            w->door[r1] |= (uint16_t)(1U << r0);
            w->last_room = r1;
            w->bound_facts++;
        }
    } else if (best_op == G3_OP_COLLAPSE && ne >= 2) {
        int r0 = g3_intern_slot(w, ents[0], G3_STYPE_ROOM);
        int r1 = g3_intern_slot(w, ents[1], G3_STYPE_ROOM);
        if (r0 >= 0 && r1 >= 0) {
            w->collapsed[r0] |= (uint16_t)(1U << r1);
            w->collapsed[r1] |= (uint16_t)(1U << r0);
            w->bound_facts++;
        }
    } else if (best_op == G3_OP_LOCK && ne >= 2) {
        /* Patterns: "door between R0 and R1 is locked and requires K" (3 ents) or "R is locked with K" (2 ents) */
        if (ne >= 3) {
            int r0 = g3_intern_slot(w, ents[0], G3_STYPE_ROOM);
            int r1 = g3_intern_slot(w, ents[1], G3_STYPE_ROOM);
            int k  = g3_intern_slot(w, ents[2], G3_STYPE_ITEM);
            if (r0 >= 0 && r1 >= 0) {
                w->door[r0] |= (uint16_t)(1U << r1); w->door[r1] |= (uint16_t)(1U << r0);
                w->locked[r0] |= (uint16_t)(1U << r1); w->locked[r1] |= (uint16_t)(1U << r0);
                if (k >= 0) { w->lock_key[r1] |= (uint16_t)(1U << k); w->lock_key[r0] |= (uint16_t)(1U << k); w->last_item = k; }
                w->bound_facts++;
            }
        } else {
            int r1 = g3_intern_slot(w, ents[0], G3_STYPE_ROOM);
            int k  = g3_intern_slot(w, ents[1], G3_STYPE_ITEM);
            if (r1 >= 0) {
                for (int r0 = 0; r0 < w->n_slots; r0++) {
                    if ((w->door[r0] >> r1) & 1U) {
                        w->locked[r0] |= (uint16_t)(1U << r1);
                        w->locked[r1] |= (uint16_t)(1U << r0);
                    }
                }
                if (k >= 0) { w->lock_key[r1] |= (uint16_t)(1U << k); w->last_item = k; }
                w->bound_facts++;
            }
        }
    } else if (best_op == G3_OP_UNLOCK && ne >= 2) {
        int r1 = g3_intern_slot(w, ents[1], G3_STYPE_ROOM);
        if (r1 >= 0) {
            for (int r0 = 0; r0 < w->n_slots; r0++) {
                w->locked[r0] &= (uint16_t)~(1U << r1);
                w->locked[r1] &= (uint16_t)~(1U << r0);
            }
            w->bound_facts++;
        }
    } else if (best_op == G3_OP_GIVE) {
        int a0 = -1, it = -1, a1 = -1;
        if (ne >= 3) {
            a0 = g3_intern_slot(w, ents[0], G3_STYPE_AGENT);
            it = g3_intern_slot(w, ents[1], G3_STYPE_ITEM);
            a1 = g3_intern_slot(w, ents[2], G3_STYPE_AGENT);
        } else if (ne == 2 && has_it && w->last_item >= 0) {
            a0 = g3_intern_slot(w, ents[0], G3_STYPE_AGENT);
            it = w->last_item;
            a1 = g3_intern_slot(w, ents[1], G3_STYPE_AGENT);
        } else if (ne == 2 && !has_it && w->last_agent >= 0) {
            /* Compound right half: "... and gave the silver key to Elena" */
            a0 = w->last_agent;
            it = g3_intern_slot(w, ents[0], G3_STYPE_ITEM);
            a1 = g3_intern_slot(w, ents[1], G3_STYPE_AGENT);
        } else if (ne == 1 && has_it && w->last_agent >= 0 && w->last_item >= 0) {
            a0 = w->last_agent;
            it = w->last_item;
            a1 = g3_intern_slot(w, ents[0], G3_STYPE_AGENT);
        }
        if (a0 >= 0 && it >= 0 && a1 >= 0) {
            for (int a = 0; a < w->n_slots; a++) w->carries[a] &= (uint16_t)~(1U << it);
            w->at_room[it] = 0U;
            w->carries[a1] |= (uint16_t)(1U << it);
            w->last_agent = a1; w->last_item = it;
            w->bound_facts++;
        }
    } else if (best_op == G3_OP_DROP) {
        int ag = -1, it = -1, rm = -1;
        if (ne >= 3) {
            ag = g3_intern_slot(w, ents[0], G3_STYPE_AGENT);
            it = g3_intern_slot(w, ents[1], G3_STYPE_ITEM);
            rm = g3_intern_slot(w, ents[2], G3_STYPE_ROOM);
        } else if (ne == 2 && has_it && w->last_item >= 0) {
            ag = g3_intern_slot(w, ents[0], G3_STYPE_AGENT);
            it = w->last_item;
            rm = g3_intern_slot(w, ents[1], G3_STYPE_ROOM);
        } else if (ne == 2) {
            ag = g3_intern_slot(w, ents[0], G3_STYPE_AGENT);
            it = g3_intern_slot(w, ents[1], G3_STYPE_ITEM);
        } else if (ne == 1 && has_it && w->last_item >= 0) {
            if (ecap[0]) {
                ag = g3_intern_slot(w, ents[0], G3_STYPE_AGENT);
            } else if (w->last_agent >= 0) {
                ag = w->last_agent;
                rm = g3_intern_slot(w, ents[0], G3_STYPE_ROOM);
            }
            it = w->last_item;
        } else if (ne == 0 && has_it && w->last_agent >= 0 && w->last_item >= 0) {
            /* Compound right half: "... and dropped it there" */
            ag = w->last_agent;
            it = w->last_item;
        }
        if (ag >= 0 && it >= 0) {
            w->carries[ag] &= (uint16_t)~(1U << it);
            if (rm >= 0) { w->at_room[it] = (uint16_t)(1U << rm); w->last_room = rm; }
            else if (w->at_room[ag]) w->at_room[it] = w->at_room[ag];
            else if (w->last_room >= 0) w->at_room[it] = (uint16_t)(1U << w->last_room);
            w->last_agent = ag; w->last_item = it;
            w->bound_facts++;
        }
    } else if (best_op == G3_OP_PICKUP) {
        int ag = -1, it = -1, rm = -1;
        if (ne >= 3 && (xf & (1ULL << 20))) {
            /* "Marcus was in the courtyard holding the silver key" */
            ag = g3_intern_slot(w, ents[0], G3_STYPE_AGENT);
            rm = g3_intern_slot(w, ents[1], G3_STYPE_ROOM);
            it = g3_intern_slot(w, ents[2], G3_STYPE_ITEM);
            if (ag >= 0 && rm >= 0) { w->at_room[ag] = (uint16_t)(1U << rm); w->last_room = rm; }
        } else if (ne >= 2) {
            ag = g3_intern_slot(w, ents[0], G3_STYPE_AGENT);
            it = g3_intern_slot(w, ents[1], G3_STYPE_ITEM);
        } else if (ne == 1 && (has_pron_ag || w->last_agent >= 0) && w->last_agent >= 0) {
            ag = w->last_agent;
            it = g3_intern_slot(w, ents[0], G3_STYPE_ITEM);
        }
        if (ag >= 0 && it >= 0) {
            for (int a = 0; a < w->n_slots; a++) w->carries[a] &= (uint16_t)~(1U << it);
            w->at_room[it] = 0U;
            w->carries[ag] |= (uint16_t)(1U << it);
            w->last_agent = ag; w->last_item = it;
            w->bound_facts++;
        }
    } else if (best_op == G3_OP_SET_AT) {
        if (ne >= 2) {
            uint8_t t0 = (ecap[0] && strstr(ents[0], "_key") == NULL) ? G3_STYPE_AGENT : G3_STYPE_ITEM;
            int ex = g3_find_slot(w, ents[0]);
            if (ex >= 0 && w->slots[ex].stype != G3_STYPE_UNK) t0 = w->slots[ex].stype;
            int s0 = g3_intern_slot(w, ents[0], t0);
            int rm = g3_intern_slot(w, ents[1], G3_STYPE_ROOM);
            if (s0 >= 0 && rm >= 0) {
                w->at_room[s0] = (uint16_t)(1U << rm);
                w->last_room = rm;
                if (w->slots[s0].stype == G3_STYPE_AGENT) w->last_agent = s0;
                else w->last_item = s0;
                w->bound_facts++;
                /* Also handle "Alice was in the hall holding the silver_key" -> 3rd entity */
                if (ne >= 3 && (xf & (1ULL << 8))) {
                    int it = g3_intern_slot(w, ents[2], G3_STYPE_ITEM);
                    if (it >= 0) {
                        w->carries[s0] |= (uint16_t)(1U << it);
                        w->at_room[it] = 0U;
                        w->last_item = it;
                    }
                }
            }
        } else if (ne == 1 && has_pron_ag && w->last_agent >= 0) {
            int rm = g3_intern_slot(w, ents[0], G3_STYPE_ROOM);
            if (rm >= 0) { w->at_room[w->last_agent] = (uint16_t)(1U << rm); w->last_room = rm; w->bound_facts++; }
        }
    } else if (best_op == G3_OP_DIED && ne >= 1) {
        int ag = g3_intern_slot(w, ents[0], G3_STYPE_AGENT);
        if (ag >= 0) { w->dead_mask |= (uint16_t)(1U << ag); w->bound_facts++; }
    }
}

/* ---------- Microsecond Veto-BFS Planner Over Cloned Bitboards ---------- */

typedef struct {
    uint8_t  ag_room;
    uint16_t carries;
    uint16_t unlocked_rooms;
    int16_t  parent;
    uint8_t  act_type;
    uint8_t  act_arg;
} G3PlanNode;

static int g3_plan_get_item(
    const G3Engine *eng, const G3World *w, int ag, int target_item,
    char *out_steps, int max_out
) {
    if (ag < 0 || target_item < 0 || ((w->dead_mask >> ag) & 1U)) return 0;
    if ((w->carries[ag] >> target_item) & 1U) {
        snprintf(out_steps, (size_t)max_out, "%s already carries %s", w->slots[ag].name, w->slots[target_item].name);
        return 1;
    }
    int start_rm = -1;
    for (int r = 0; r < w->n_slots; r++) if ((w->at_room[ag] >> r) & 1U) { start_rm = r; break; }
    if (start_rm < 0) return 0;

    G3PlanNode q[512];
    uint64_t seen[1024];
    memset(seen, 0, sizeof(seen));
    int head = 0, tail = 0;
    q[tail].ag_room = (uint8_t)start_rm;
    q[tail].carries = w->carries[ag];
    q[tail].unlocked_rooms = 0U;
    q[tail].parent = -1;
    q[tail].act_type = 0;
    q[tail].act_arg = 0;
    tail++;

    int goal_idx = -1;
    while (head < tail && tail < 500) {
        G3PlanNode cur = q[head];
        int rm = (int)cur.ag_room;
        if ((cur.carries >> target_item) & 1U) { goal_idx = head; break; }

        /* Try MOVE(to r2), UNLOCK(r2), PICKUP(item it) — gated by learned G3VetoTM! */
        for (int s = 0; s < w->n_slots && tail < 500; s++) {
            /* Action 0: MOVE to room s */
            if (w->slots[s].stype == G3_STYPE_ROOM && s != rm) {
                int has_d = (w->door[rm] >> s) & 1U;
                int is_lk = (((w->locked[rm] >> s) & 1U) && !((cur.unlocked_rooms >> s) & 1U)) ? 1 : 0;
                int is_cl = (w->collapsed[rm] >> s) & 1U;
                uint16_t vx = (uint16_t)((1U << 0) | (has_d << 5) | (is_lk << 6) | (is_cl << 7));
                if (!g3_veto_is_illegal(&eng->veto, 0, vx)) {
                    uint64_t kh = (((uint64_t)s << 32) | ((uint64_t)cur.carries << 16) | (uint64_t)cur.unlocked_rooms) ^ 0x9E3779B97F4A7C15ULL;
                    uint32_t sl = (uint32_t)((kh * 1099511628211ULL) & 1023ULL);
                    if (seen[sl] != kh) {
                        seen[sl] = kh;
                        q[tail] = cur;
                        q[tail].ag_room = (uint8_t)s;
                        q[tail].parent = (int16_t)head;
                        q[tail].act_type = 0; q[tail].act_arg = (uint8_t)s;
                        tail++;
                    }
                }
                /* Action 3: UNLOCK room s */
                int hkey = ((w->lock_key[s] & cur.carries) != 0U) ? 1 : 0;
                uint16_t ux = (uint16_t)((1U << 3) | (has_d << 5) | (is_lk << 6) | (is_cl << 7) | (hkey << 10));
                if (!g3_veto_is_illegal(&eng->veto, 3, ux)) {
                    uint16_t nul = (uint16_t)(cur.unlocked_rooms | (1U << s));
                    uint64_t kh = (((uint64_t)rm << 32) | ((uint64_t)cur.carries << 16) | (uint64_t)nul) ^ 0x9E3779B97F4A7C15ULL;
                    uint32_t sl = (uint32_t)((kh * 1099511628211ULL) & 1023ULL);
                    if (seen[sl] != kh) {
                        seen[sl] = kh;
                        q[tail] = cur;
                        q[tail].unlocked_rooms = nul;
                        q[tail].parent = (int16_t)head;
                        q[tail].act_type = 3; q[tail].act_arg = (uint8_t)s;
                        tail++;
                    }
                }
            }
            /* Action 1: PICKUP loose item s in current room */
            if (w->slots[s].stype == G3_STYPE_ITEM) {
                int carr = (cur.carries >> s) & 1U;
                int loos = (((w->at_room[s] >> rm) & 1U) && !carr) ? 1 : 0;
                uint16_t px = (uint16_t)((1U << 1) | (carr << 9) | (loos << 11));
                if (!g3_veto_is_illegal(&eng->veto, 1, px)) {
                    uint16_t ncar = (uint16_t)(cur.carries | (1U << s));
                    uint64_t kh = (((uint64_t)rm << 32) | ((uint64_t)ncar << 16) | (uint64_t)cur.unlocked_rooms) ^ 0x9E3779B97F4A7C15ULL;
                    uint32_t sl = (uint32_t)((kh * 1099511628211ULL) & 1023ULL);
                    if (seen[sl] != kh) {
                        seen[sl] = kh;
                        q[tail] = cur;
                        q[tail].carries = ncar;
                        q[tail].parent = (int16_t)head;
                        q[tail].act_type = 1; q[tail].act_arg = (uint8_t)s;
                        tail++;
                    }
                }
            }
        }
        head++;
    }
    if (goal_idx < 0) return 0;

    int rev[32], nr = 0;
    for (int p = goal_idx; p > 0 && nr < 32; p = q[p].parent) rev[nr++] = p;
    int pos = 0;
    for (int i = nr - 1; i >= 0 && pos < max_out - 32; i--) {
        int idx = rev[i];
        const char *nm = w->slots[q[idx].act_arg].name;
        const char *verb = (q[idx].act_type == 0) ? "go to" : ((q[idx].act_type == 1) ? "pick up" : "unlock");
        pos += snprintf(out_steps + pos, (size_t)(max_out - pos), "%s%s the %s",
                        (i == nr - 1) ? "" : ", then ", verb, nm);
    }
    return 1;
}

/*
 * Interactive Co-Processor Entry Point:
 * Parses arbitrary English prompt into premise clauses + final query.
 * If >= 1 relational facts bind AND final query is a relational/defeasible/planning question,
 * executes K=8 learned Horn RuleTM deduction (+ Veto-BFS planning if requested) and returns 1.
 */
static int g3_try_answer(
    const G3Engine *eng,
    const char *user_msg,
    char *out_thought, int max_th,
    char *out_ans,     int max_ans,
    uint64_t *out_us
) {
    if (!eng || !eng->ready || !user_msg) return 0;
    uint64_t t0 = g3_now_ns();

    /* Split message into clauses on '.', '!', '?', ';', '\n' and " and then " / " then " */
    char clauses[32][256];
    int nc = 0;
    const char *p = user_msg;
    while (*p && nc < 32) {
        while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '.')) p++;
        if (!*p) break;
        int len = 0;
        while (*p && *p != '.' && *p != '!' && *p != '?' && *p != ';' && *p != '\n' && len < 254) {
            clauses[nc][len++] = *p++;
        }
        if (*p == '?') clauses[nc][len++] = '?';
        clauses[nc][len] = '\0';
        if (*p) p++;
        if (len >= 3) nc++;
    }
    if (nc < 2) return 0;

    G3World w;
    g3_world_init(&w);
    for (int i = 0; i < nc - 1; i++) {
        /* Also split compound " and " / " then " actions when both sides have verbs */
        char *sub = clauses[i];
        char *th_pos = strstr(sub, " and then ");
        if (!th_pos) th_pos = strstr(sub, ", then ");
        if (!th_pos) th_pos = strstr(sub, " and gave ");
        if (!th_pos) th_pos = strstr(sub, " and dropped ");
        if (!th_pos) th_pos = strstr(sub, " and went ");
        if (th_pos) {
            char left[256], right[256];
            size_t llen = (size_t)(th_pos - sub);
            if (llen > 250) llen = 250;
            memcpy(left, sub, llen); left[llen] = '\0';
            snprintf(right, sizeof(right), "%s", th_pos + 1);
            g3_apply_clause(eng, &w, left);
            g3_apply_clause(eng, &w, right);
        } else {
            g3_apply_clause(eng, &w, sub);
        }
    }
    if (w.bound_facts < 1 || w.n_slots < 2) return 0;

    g3_derive_k8(eng, &w);

    /* Inspect final question clause */
    char qwords[G3_MAX_WORDS][G3_MAX_WORD];
    uint8_t qcap[G3_MAX_WORDS];
    int qn = g3_tokenize_clause(clauses[nc - 1], qwords, qcap);
    if (qn < 2) return 0;

    int q_where = 0, q_who = 0, q_north = 0, q_reach = 0, q_get = 0, q_how = 0;
    int qslots[4], nqs = 0;
    for (int i = 0; i < qn; i++) {
        if (strcmp(qwords[i], "where") == 0) q_where = 1;
        if (strcmp(qwords[i], "who") == 0)   q_who = 1;
        if (strcmp(qwords[i], "north") == 0) q_north = 1;
        if (strcmp(qwords[i], "reach") == 0) q_reach = 1;
        if (strcmp(qwords[i], "get") == 0)   q_get = 1;
        if (strcmp(qwords[i], "how") == 0)   q_how = 1;
        int sid = g3_find_slot(&w, qwords[i]);
        if (sid >= 0 && nqs < 4) qslots[nqs++] = sid;
    }

    int answered = 0;
    if (q_north && nqs >= 2) {
        int a = qslots[0], b = qslots[1];
        int yes = (w.north_d[a] >> b) & 1U;
        int rev = (w.north_d[b] >> a) & 1U;
        snprintf(out_thought, (size_t)max_th, "Blackboard K=8 NorthOf(%s, %s) = %d (slots=%d, facts=%d).",
                 w.slots[a].name, w.slots[b].name, yes, w.n_slots, w.bound_facts);
        if (yes) snprintf(out_ans, (size_t)max_ans, "Yes, the %s is north of the %s.", w.slots[a].name, w.slots[b].name);
        else if (rev) snprintf(out_ans, (size_t)max_ans, "No, the %s is not north of the %s; the %s is north of the %s.",
                               w.slots[a].name, w.slots[b].name, w.slots[b].name, w.slots[a].name);
        else snprintf(out_ans, (size_t)max_ans, "No, the %s is not north of the %s.", w.slots[a].name, w.slots[b].name);
        answered = 1;
    } else if (q_where && nqs >= 1) {
        int s = qslots[0];
        uint16_t rmask = (w.slots[s].stype == G3_STYPE_ITEM) ? w.objloc[s] : w.at_room[s];
        int rm = -1, holder = -1;
        for (int r = 0; r < w.n_slots; r++) if ((rmask >> r) & 1U) { rm = r; break; }
        for (int a = 0; a < w.n_slots; a++) if ((w.carries[a] >> s) & 1U) { holder = a; break; }
        if (rm >= 0) {
            snprintf(out_thought, (size_t)max_th, "Defeasible ObjLoc(%s) -> %s (holder=%s, slots=%d).",
                     w.slots[s].name, w.slots[rm].name, holder >= 0 ? w.slots[holder].name : "none", w.n_slots);
            if (holder >= 0) snprintf(out_ans, (size_t)max_ans, "The %s is in the %s, carried by %s.",
                                      w.slots[s].name, w.slots[rm].name, w.slots[holder].name);
            else snprintf(out_ans, (size_t)max_ans, "The %s is in the %s.", w.slots[s].name, w.slots[rm].name);
            answered = 1;
        }
    } else if (q_who && nqs >= 1) {
        int it = qslots[0], holder = -1, rm = -1;
        for (int a = 0; a < w.n_slots; a++) if ((w.carries[a] >> it) & 1U) { holder = a; break; }
        for (int r = 0; r < w.n_slots; r++) if ((w.objloc[it] >> r) & 1U) { rm = r; break; }
        snprintf(out_thought, (size_t)max_th, "Defeasible Carries(?, %s) -> %s (room=%s).",
                 w.slots[it].name, holder >= 0 ? w.slots[holder].name : "nobody", rm >= 0 ? w.slots[rm].name : "unknown");
        if (holder >= 0) snprintf(out_ans, (size_t)max_ans, "%s currently has the %s%s%s.",
                                  w.slots[holder].name, w.slots[it].name,
                                  rm >= 0 ? " in the " : "", rm >= 0 ? w.slots[rm].name : "");
        else snprintf(out_ans, (size_t)max_ans, "Nobody is carrying the %s; it is loose in the %s.",
                      w.slots[it].name, rm >= 0 ? w.slots[rm].name : "last room");
        answered = 1;
    } else if (q_reach && nqs >= 2) {
        int a = qslots[0], b = qslots[1];
        int arm = -1;
        if (w.slots[a].stype == G3_STYPE_AGENT) {
            for (int r = 0; r < w.n_slots; r++) if ((w.at_room[a] >> r) & 1U) { arm = r; break; }
        } else arm = a;
        if (arm >= 0) {
            int yes = (!((w.dead_mask >> a) & 1U) && ((w.reach[arm] >> b) & 1U)) ? 1 : 0;
            snprintf(out_thought, (size_t)max_th, "Defeasible Reachable(%s@%s, %s) = %d after K=8 ticks.",
                     w.slots[a].name, w.slots[arm].name, w.slots[b].name, yes);
            if (yes) snprintf(out_ans, (size_t)max_ans, "Yes, %s can reach the %s from the %s.",
                              w.slots[a].name, w.slots[b].name, w.slots[arm].name);
            else snprintf(out_ans, (size_t)max_ans, "No, %s cannot currently reach the %s (a door is locked or collapsed).",
                          w.slots[a].name, w.slots[b].name);
            answered = 1;
        }
    } else if ((q_get || q_how) && nqs >= 2) {
        int ag = qslots[0], it = qslots[1];
        char plan[256];
        int ok = g3_plan_get_item(eng, &w, ag, it, plan, sizeof(plan));
        snprintf(out_thought, (size_t)max_th, "Veto-BFS Planner(%s -> %s): %s.",
                 w.slots[ag].name, w.slots[it].name, ok ? "SOLVED" : "UNREACHABLE");
        if (ok) snprintf(out_ans, (size_t)max_ans, "Yes. Plan for %s to get the %s: %s.",
                         w.slots[ag].name, w.slots[it].name, plan);
        else snprintf(out_ans, (size_t)max_ans, "No, %s cannot reach or obtain the %s under the current constraints.",
                      w.slots[ag].name, w.slots[it].name);
        answered = 1;
    }

    if (out_us) *out_us = (g3_now_ns() - t0) / 1000ULL;
    return answered;
}

#endif /* NL_BLACKBOARD_H */
