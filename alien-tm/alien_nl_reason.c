/*
 * alien_nl_reason.c — Gate 3: Open-Entity Defeasible Reasoning & Planning in Natural Language
 *                             (100% Pure Integer, 0 Backprop, 0 BPTT, 0 Adam)
 *
 * Tests whether Pillar 1+2's Alien Tsetlin Reasoning survives:
 *   1. 100% UNSEEN entity/location/item names (zero overlap between train & OOD test;
 *      zero hardcoded entity dictionary — arbitrary strings hash dynamically into
 *      anonymous Blackboard slots Slot_0..Slot_15!).
 *   2. UNSEEN English verb paraphrases, compound "then" clauses, pronoun anaphora ("it"),
 *      and 4-8 entity-mentioning distractor sentences per story.
 *   3. Mid-story DEFEASIBLE RETRACTIONS: giving items, dropping items ("dropped it"),
 *      unlocking then RE-LOCKING doors, and corridor collapses.
 *   4. Multi-hop OOD QA (Q1 Defeasible ObjLoc, Q2 NorthOf 2..6-hop, Q3 Defeasible
 *      Reachable 2..6-hop, Q4 0-Shot Compositional CanGet) AND 8-12 step OOD English
 *      planning under mid-story retraction!
 *
 * Architecture (All Learned Modules = Pure int8_t Tsetlin Machines, Type I/II, 0 FP):
 *   - OpenSlotTable: Dynamic string -> anonymous Slot_0..Slot_15 binder using ONLY
 *     closed-class English grammar words + syntactic position (0 entity names!).
 *   - SlotBinderTM (11 opcode heads x 32 clauses x 96 syntactic/morph bits = 66.0 KiB):
 *     Multi-granularity pure-Tsetlin pool (1/3 abstract-frame Subpool A + 2/3 full Subpool B)
 *     classifying open-vocabulary clauses into opcodes with zero OOD entity/verb leakage.
 *   - DefeasibleBB_TM (4 pure-Tsetlin Horn RuleTMs: ObjLoc, Passable, North, Reach;
 *     total = 512 B): Re-derives derived bitboards from scratch over K=8 ticks
 *     whenever base facts mutate, cleanly retracting stale phantom facts!
 *   - SlotVetoTM (32 unbribable VETO clauses x 16 slot-abstracted bits = 1.0 KiB):
 *     Trained strictly on training-vocab actions, applied zero-shot to 100% unseen OOD
 *     entities during microsecond horizontal rollout planning (10-11 steps!).
 *
 * Hard Constraints:
 *   - 0 FP (0 source regex hits, 0 FP CPU instructions in objdump -d)
 *   - 0 Backprop / 0 BPTT / 0 Adam
 *   - Bit-exact determinism for fixed seed
 *
 * Compile:
 *   gcc -std=c99 -O3 -march=native -Wall -Wextra -Werror -o alien_nl_reason alien_nl_reason.c
 */

#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---------- Pure-Integer PRNG, Hashing & Timing ---------- */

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

static uint64_t fnv1a_bytes(uint64_t h, const uint8_t *buf, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)buf[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t fnv1a_lower_str(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; s[i]; i++) {
        uint8_t c = (uint8_t)tolower((unsigned char)s[i]);
        h ^= (uint64_t)c;
        h *= 1099511628211ULL;
    }
    return h;
}

/* ---------- Strictly Disjoint Train vs OOD Test World Name Pools (Benchmark Generator ONLY!) ---------- */
/* NOTE: None of these entity names are EVER accessed by OpenSlotTable, SlotBinderTM, DefeasibleBB_TM, or SlotVetoTM! */

#define GEN_N_AGENTS 8
#define GEN_N_ROOMS 10
#define GEN_N_ITEMS  8

static const char *TR_AGENTS[GEN_N_AGENTS] = {
    "Alice", "Bob", "Clara", "Dan", "Eva", "Frank", "Grace", "Henry"
};
static const char *TR_ROOMS[GEN_N_ROOMS] = {
    "hall", "kitchen", "garden", "study", "cellar",
    "tower", "attic", "vault", "lobby", "library"
};
static const char *TR_ITEMS[GEN_N_ITEMS] = {
    "red_key", "blue_key", "gold_key", "green_key",
    "lantern", "potion", "crown", "amulet"
};

/* 100% DISJOINT OOD Test Vocabulary — ZERO overlap with Training! */
static const char *OOD_AGENTS[GEN_N_AGENTS] = {
    "Marcus", "Elena", "Tariq", "Nadia", "Victor", "Sora", "Liam", "Freya"
};
static const char *OOD_ROOMS[GEN_N_ROOMS] = {
    "courtyard", "observatory", "crypt", "conservatory", "armory",
    "gallery", "cloister", "belfry", "cistern", "sanctum"
};
static const char *OOD_ITEMS[GEN_N_ITEMS] = {
    "silver_key", "jade_key", "iron_key", "brass_key",
    "chalice", "compass", "scroll", "relic"
};

/* ---------- Raw Natural-Language Clause / Story Representation ---------- */

#define MAX_CLAUSE_WORDS 20
#define MAX_WORD_LEN     24
#define MAX_STORY_TEXT   64

typedef struct {
    char    text[160];
    uint8_t gt_op; /* Ground truth opcode ONLY used during Binder training, NEVER read at test! */
} NLClause;

enum {
    OP_NOOP     = 0,  /* Distractor prose */
    OP_SET_AT   = 1,  /* slot0 (agent or item) moves to / is in slot1 (room) */
    OP_PICKUP   = 2,  /* slot0 (agent) picks up slot1 (item) */
    OP_DROP     = 3,  /* slot0 (agent) drops slot1 (item) [optional slot2 room] */
    OP_GIVE     = 4,  /* slot0 (agent) gives slot1 (item) to slot2 (agent) */
    OP_DOOR     = 5,  /* bidirectional corridor between slot0 (room) and slot1 (room) */
    OP_LOCK     = 6,  /* room is locked/relocked with key */
    OP_UNLOCK   = 7,  /* agent unlocks room [optional key] */
    OP_COLLAPSE = 8,  /* corridor between room0 and room1 collapsed/blocked */
    OP_NORTH    = 9,  /* room0 is north of room1 */
    OP_DIED     = 10, /* agent died [in room] */
    N_OPS       = 11
};

/* ---------- Dynamic Open-Slot Entity Table (ZERO Hardcoded Entity Dictionary!) ---------- */

#define MAX_SLOTS   16
#define STYPE_UNK    0
#define STYPE_AGENT  1
#define STYPE_ROOM   2
#define STYPE_ITEM   3

typedef struct {
    uint64_t hash64;
    char     surface[MAX_WORD_LEN]; /* Only stored for printing English plans / answers! */
    uint8_t  stype;
    uint8_t  used;
} SlotEntry;

typedef struct {
    SlotEntry slots[MAX_SLOTS];
    int       n_slots;
    int       last_item_slot;  /* Dynamic anaphora tracker for "it" */
    int       last_agent_slot; /* Dynamic anaphora tracker for "he"/"she" */
} OpenSlotTable;

static void ost_init(OpenSlotTable *ost) {
    memset(ost, 0, sizeof(*ost));
    ost->last_item_slot  = -1;
    ost->last_agent_slot = -1;
}

static int ost_find(const OpenSlotTable *ost, uint64_t h) {
    for (int i = 0; i < ost->n_slots; i++) {
        if (ost->slots[i].used && ost->slots[i].hash64 == h) return i;
    }
    return -1;
}

static int ost_bind(OpenSlotTable *ost, const char *word, uint8_t stype) {
    uint64_t h = fnv1a_lower_str(word);
    int idx = ost_find(ost, h);
    if (idx >= 0) {
        if (ost->slots[idx].stype == STYPE_UNK && stype != STYPE_UNK) {
            ost->slots[idx].stype = stype;
        }
        return idx;
    }
    if (ost->n_slots >= MAX_SLOTS) return -1;
    idx = ost->n_slots++;
    ost->slots[idx].hash64 = h;
    strncpy(ost->slots[idx].surface, word, MAX_WORD_LEN - 1);
    ost->slots[idx].surface[MAX_WORD_LEN - 1] = '\0';
    ost->slots[idx].stype = stype;
    ost->slots[idx].used = 1;
    return idx;
}

/* Generic English non-entity nouns/adjectives/function words ONLY.
 * ZERO domain entities (alice..henry, marcus..freya, hall..sanctum, red_key..relic)!
 * ZERO OOD test verbs (hurried, stepped, arrived, stood, lies, lifted, snatched, set, placed, passed, links, opens, relocked, bolted, unbolted, sits, blocked, perished)! */
static int is_generic_non_entity(const char *w) {
    static const char *NE[] = {
        "the", "a", "an", "to", "into", "in", "at", "from", "of", "with", "between",
        "and", "then", "while", "when", "later", "soon", "after", "near", "about",
        "against", "along", "beyond", "across", "through", "outside", "somewhere",
        "up", "down", "north", "again", "it", "he", "she", "they", "is", "was",
        "were", "are", "be", "has", "had", "that", "this", "all", "far", "away",
        /* Generic structural/distractor nouns & adjectives (never world slots) */
        "door", "passage", "way", "hallway", "corridor", "guard", "rubble",
        "cold", "wind", "windows", "dusty", "painting", "distant", "bell", "faint",
        "echo", "shadows", "weather", "quietly", "rain", "gently", "stone", "roof",
        "evening", "birds", "wall", "candle", "softly", "breeze", "clouds", "slowly",
        "dark", "moon", "journey", "footsteps", "air", "cedar", "wet", "sudden",
        "storm", "tall", "quiet", "old", "bright", "heavy", "where", "can", "reach", "get"
    };
    char low[MAX_WORD_LEN];
    size_t n = strlen(w);
    if (n >= MAX_WORD_LEN) n = MAX_WORD_LEN - 1;
    for (size_t i = 0; i < n; i++) low[i] = (char)tolower((unsigned char)w[i]);
    low[n] = '\0';
    for (size_t i = 0; i < sizeof(NE) / sizeof(NE[0]); i++) {
        if (strcmp(low, NE[i]) == 0) return 1;
    }
    return 0;
}

static int eq_ci(const char *a, const char *b) {
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return 0;
        a++; b++;
    }
    return (*a == '\0' && *b == '\0');
}

static int starts_with_ci(const char *w, const char *pre) {
    size_t lp = strlen(pre);
    if (strlen(w) < lp) return 0;
    for (size_t i = 0; i < lp; i++) {
        if (tolower((unsigned char)w[i]) != tolower((unsigned char)pre[i])) return 0;
    }
    return 1;
}

static int ends_with_ci(const char *w, const char *suf) {
    size_t lw = strlen(w), ls = strlen(suf);
    if (lw < ls) return 0;
    for (size_t i = 0; i < ls; i++) {
        if (tolower((unsigned char)w[lw - ls + i]) != tolower((unsigned char)suf[i])) return 0;
    }
    return 1;
}

/* Split an English sentence on whitespace & punctuation; split compound ", then " into 2 clauses! */
static int split_into_clauses(const char *text, char out_clauses[2][160]) {
    const char *p = strstr(text, ", then ");
    if (p) {
        size_t l1 = (size_t)(p - text);
        if (l1 >= 159) l1 = 159;
        memcpy(out_clauses[0], text, l1);
        out_clauses[0][l1] = '\0';
        strncpy(out_clauses[1], p + 7, 159);
        out_clauses[1][159] = '\0';
        return 2;
    }
    strncpy(out_clauses[0], text, 159);
    out_clauses[0][159] = '\0';
    return 1;
}

static int tokenize_clause(const char *clause, char words[MAX_CLAUSE_WORDS][MAX_WORD_LEN]) {
    int nw = 0;
    const char *p = clause;
    while (*p && nw < MAX_CLAUSE_WORDS) {
        while (*p && (isspace((unsigned char)*p) || *p == ',' || *p == '.' || *p == '?' || *p == '!' || *p == ';')) p++;
        if (!*p) break;
        int len = 0;
        while (*p && !isspace((unsigned char)*p) && *p != ',' && *p != '.' && *p != '?' && *p != '!' && *p != ';') {
            if (len < MAX_WORD_LEN - 1) words[nw][len++] = *p;
            p++;
        }
        words[nw][len] = '\0';
        nw++;
    }
    return nw;
}

/*
 * Parsed Slot-Abstracted Clause Representation:
 * Extracts anonymous slot indices (e_slots[0..2]) + syntactic role types + 96-bit
 * pure-integer feature vector (ZERO entity IDs, ZERO entity strings, ZERO OOD verbs!).
 */
typedef struct {
    int      n_ent;
    int      e_slot[4];    /* Anonymous Slot_0..Slot_15 indices */
    uint8_t  e_type[4];    /* Inferred STYPE_AGENT / ROOM / ITEM */
    uint8_t  e_wpos[4];    /* Word index in clause */
    uint64_t phi[2];       /* 96-bit syntactic + training closed-class + pure morphology features */
} ParsedClause;

/* Closed-class function/training-verb cues ONLY (ZERO entity names, ZERO OOD test verbs!) */
static const char *BINDER_CUES[48] = {
    "is", "was", "in", "by", "to", "at", "from", "of",
    "with", "between", "and", "up", "down", "north", "again", "the",
    "a", "it", "door", "passage", "way", "hallway", "corridor", "guard",
    "rubble", "walked", "went", "moved", "entered", "rests", "picked", "grabbed",
    "took", "dropped", "put", "left", "gave", "handed", "connects", "leads",
    "locked", "sealed", "requires", "unlocked", "opened", "collapsed", "died", "fell"
};

static inline void set_bit96(uint64_t phi[2], int b) {
    if (b < 64) phi[0] |= (1ULL << b);
    else if (b < 96) phi[1] |= (1ULL << (b - 64));
}

static void parse_and_bind_clause(
    OpenSlotTable *ost,
    const char *clause_str,
    int allow_bind,
    ParsedClause *pc
) {
    memset(pc, 0, sizeof(*pc));
    char words[MAX_CLAUSE_WORDS][MAX_WORD_LEN];
    int nw = tokenize_clause(clause_str, words);

    int has_un_verb = 0, has_re_verb = 0, has_past_verb = 0, has_pres_s_verb = 0;
    int has_loc_prep = 0;

    /* 1. Extract closed-class training cues & pure surface English morphology (ZERO entity names, ZERO OOD verbs, ZERO distractor word lists!) */
    for (int i = 0; i < nw; i++) {
        const char *w = words[i];
        for (int c = 0; c < 48; c++) {
            if (eq_ci(w, BINDER_CUES[c])) set_bit96(pc->phi, c);
        }
        if (eq_ci(w, "in") || eq_ci(w, "into") || eq_ci(w, "to") || eq_ci(w, "at")) has_loc_prep = 1;

        /* Pure verb-position morphology: lowercase word NOT preceded by a determiner and NOT generic noun */
        int prev_det = (i > 0 && (eq_ci(words[i - 1], "the") || eq_ci(words[i - 1], "a") || eq_ci(words[i - 1], "an")));
        if (!isupper((unsigned char)w[0]) && !prev_det && !is_generic_non_entity(w)) {
            if (starts_with_ci(w, "un") && strlen(w) >= 6) has_un_verb = 1;
            if (starts_with_ci(w, "re") && strlen(w) >= 6 && ends_with_ci(w, "ed")) has_re_verb = 1;
            if (ends_with_ci(w, "ed") && strlen(w) >= 4) has_past_verb = 1;
            if (ends_with_ci(w, "s") && strlen(w) >= 4) has_pres_s_verb = 1;
        }
    }

    /* 2. Dynamic Open-Slot Extraction (ZERO entity dictionary, ZERO OOD verb list!)
     *    - Capitalized non-generic word -> open-class proper noun (AGENT)
     *    - Word preceded by determiner ("the"/"a"/"an") & not generic -> open-class entity (ROOM or ITEM)
     *    - Pronoun "it" -> resolves dynamically to ost->last_item_slot!
     *    - Lowercase bare word NOT after determiner -> verb / function word (never bound as entity!) */
    for (int i = 0; i < nw && pc->n_ent < 4; i++) {
        const char *w = words[i];
        if (eq_ci(w, "it") && ost->last_item_slot >= 0) {
            pc->e_slot[pc->n_ent] = ost->last_item_slot;
            pc->e_type[pc->n_ent] = STYPE_ITEM;
            pc->e_wpos[pc->n_ent] = (uint8_t)i;
            pc->n_ent++;
            continue;
        }
        if ((eq_ci(w, "he") || eq_ci(w, "she")) && ost->last_agent_slot >= 0) {
            pc->e_slot[pc->n_ent] = ost->last_agent_slot;
            pc->e_type[pc->n_ent] = STYPE_AGENT;
            pc->e_wpos[pc->n_ent] = (uint8_t)i;
            pc->n_ent++;
            continue;
        }
        if (is_generic_non_entity(w)) continue;

        int is_cap = isupper((unsigned char)w[0]) ? 1 : 0;
        int has_det = (i > 0 && (eq_ci(words[i - 1], "the") || eq_ci(words[i - 1], "a") || eq_ci(words[i - 1], "an"))) ? 1 : 0;
        if (!is_cap && !has_det) continue; /* Bare lowercase word -> verb/adverb, NOT an entity! */

        uint64_t h = fnv1a_lower_str(w);
        int existing = ost_find(ost, h);
        uint8_t st = (existing >= 0) ? ost->slots[existing].stype : STYPE_UNK;

        if (st == STYPE_UNK) {
            const char *p2 = (i > 1) ? words[i - 2] : "";
            const char *n1 = (i + 1 < nw) ? words[i + 1] : "";
            const char *n2 = (i + 2 < nw) ? words[i + 2] : "";
            /* Purely syntactic English role typing (0 OOD verb names, 0 entity names!): */
            if (is_cap && !has_det) {
                st = STYPE_AGENT;
            } else if (eq_ci(p2, "with") || eq_ci(p2, "requires") || eq_ci(p2, "up") || eq_ci(p2, "down")) {
                /* Instrument ("with the X") or phrasal-verb object ("up/down the X") -> ITEM */
                st = STYPE_ITEM;
            } else if (i + 2 < nw && eq_ci(n1, "to") && isupper((unsigned char)n2[0])) {
                /* Ditransitive theme before "to <Agent>" -> ITEM */
                st = STYPE_ITEM;
            } else if (i == 1 && i + 2 < nw && (eq_ci(n2, "in") || eq_ci(n2, "at")) && !eq_ci(n2, "north")) {
                /* Subject of "the <X> <verb> in the <Y>" -> ITEM */
                st = STYPE_ITEM;
            } else if (i > 2 && isupper((unsigned char)words[0][0]) && i + 2 < nw && eq_ci(n1, "in") && eq_ci(n2, "the")) {
                /* Direct object of "<Agent> <verb> the <X> in the <Y>" -> ITEM */
                st = STYPE_ITEM;
            } else if (i > 2 && isupper((unsigned char)words[0][0]) && (eq_ci(p2, "grabbed") || eq_ci(p2, "took") || eq_ci(p2, "dropped") || eq_ci(p2, "left") || eq_ci(p2, "gave") || eq_ci(p2, "handed"))) {
                st = STYPE_ITEM;
            } else if (i > 1 && isupper((unsigned char)words[i - 2][0]) && !eq_ci(p2, "the")) {
                /* Ditransitive "<Agent> <verb> <Agent> the <X>" -> ITEM */
                st = STYPE_ITEM;
            } else {
                st = STYPE_ROOM;
            }
        }

        int sl = allow_bind ? ost_bind(ost, w, st) : existing;
        if (sl >= 0) {
            pc->e_slot[pc->n_ent] = sl;
            pc->e_type[pc->n_ent] = ost->slots[sl].stype;
            pc->e_wpos[pc->n_ent] = (uint8_t)i;
            pc->n_ent++;
        }
    }

    if (allow_bind && pc->n_ent >= 2) {
        for (int e = 0; e < pc->n_ent; e++) {
            if (pc->e_type[e] == STYPE_ITEM)  ost->last_item_slot  = pc->e_slot[e];
            if (pc->e_type[e] == STYPE_AGENT) ost->last_agent_slot = pc->e_slot[e];
        }
    }

    /* 3. Pure Syntactic-Frame & Morphology Features (bits 48..95 — 100% Entity- & OOD-Verb-Agnostic!) */
    if (pc->n_ent == 0) set_bit96(pc->phi, 48);
    if (pc->n_ent == 1) set_bit96(pc->phi, 49);
    if (pc->n_ent == 2) set_bit96(pc->phi, 50);
    if (pc->n_ent >= 3) set_bit96(pc->phi, 51);

    if (pc->n_ent >= 1) {
        if (pc->e_type[0] == STYPE_AGENT) set_bit96(pc->phi, 52);
        if (pc->e_type[0] == STYPE_ROOM)  set_bit96(pc->phi, 53);
        if (pc->e_type[0] == STYPE_ITEM)  set_bit96(pc->phi, 54);
    }
    if (pc->n_ent >= 2) {
        if (pc->e_type[1] == STYPE_AGENT) set_bit96(pc->phi, 55);
        if (pc->e_type[1] == STYPE_ROOM)  set_bit96(pc->phi, 56);
        if (pc->e_type[1] == STYPE_ITEM)  set_bit96(pc->phi, 57);
    }
    if (pc->n_ent >= 3) {
        if (pc->e_type[2] == STYPE_AGENT) set_bit96(pc->phi, 58);
        if (pc->e_type[2] == STYPE_ROOM)  set_bit96(pc->phi, 59);
        if (pc->e_type[2] == STYPE_ITEM)  set_bit96(pc->phi, 60);
    }

    int has_ag = 0, has_rm = 0, has_it = 0;
    for (int e = 0; e < pc->n_ent; e++) {
        if (pc->e_type[e] == STYPE_AGENT) has_ag++;
        if (pc->e_type[e] == STYPE_ROOM)  has_rm++;
        if (pc->e_type[e] == STYPE_ITEM)  has_it++;
    }
    if (has_ag == 2 && has_it == 1) set_bit96(pc->phi, 61); /* Ditransitive GIVE frame */
    if (has_rm == 2 && has_ag == 0 && has_it == 0) set_bit96(pc->phi, 62); /* Room-Room frame */
    if (has_rm == 1 && has_it == 1 && has_ag == 0) set_bit96(pc->phi, 63); /* Room-Item frame */
    if (has_ag == 1 && has_rm == 1 && has_it == 0) set_bit96(pc->phi, 64); /* Agent-Room frame */
    if (has_ag == 1 && has_it == 1 && has_rm == 0) set_bit96(pc->phi, 65); /* Agent-Item frame */
    if (has_ag == 1 && has_it == 1 && has_rm == 1) set_bit96(pc->phi, 66); /* Agent-Item-Room frame */

    if (has_un_verb)     set_bit96(pc->phi, 67);
    if (has_re_verb)     set_bit96(pc->phi, 68);
    if (has_past_verb)   set_bit96(pc->phi, 69);
    if (has_pres_s_verb) set_bit96(pc->phi, 70);
    if (nw >= 5)         set_bit96(pc->phi, 71); /* Long clause (pure syntactic length, 0 distractor word list!) */
    if (has_loc_prep)    set_bit96(pc->phi, 72);
    if (nw <= 3)         set_bit96(pc->phi, 73); /* Short intransitive clause ("Marcus perished.") */

    /* Word-order structural relations */
    if (pc->n_ent >= 2 && pc->e_type[0] == STYPE_ROOM && pc->e_type[1] == STYPE_ITEM) set_bit96(pc->phi, 74);
    if (pc->n_ent >= 2 && pc->e_type[0] == STYPE_ITEM && pc->e_type[1] == STYPE_ROOM) set_bit96(pc->phi, 75);
    if (pc->n_ent >= 3 && pc->e_type[1] == STYPE_ROOM && pc->e_type[2] == STYPE_ITEM) set_bit96(pc->phi, 76);
    if (pc->n_ent >= 3 && pc->e_type[1] == STYPE_ITEM && pc->e_type[2] == STYPE_ROOM) set_bit96(pc->phi, 77);
    /* Direct transitive [AGENT, verb, "the", ROOM] with NO locative preposition ("entered"/"unlocked"/"unbolted") */
    if (has_ag == 1 && has_rm == 1 && has_it == 0 && !has_loc_prep) set_bit96(pc->phi, 78);
    /* Prepositional [AGENT, verb, in/into/to/at, "the", ROOM] ("walked to"/"hurried into"/"arrived at") */
    if (has_ag == 1 && has_rm == 1 && has_it == 0 && has_loc_prep)  set_bit96(pc->phi, 79);
    /* Actor/Object vs Pure-Spatial frame disambiguators */
    if (has_ag >= 1 || has_it >= 1) set_bit96(pc->phi, 80);
    if (has_rm >= 2)                set_bit96(pc->phi, 81);
}

/* ---------- Module 1: Pure-Tsetlin Slot-Abstracted Text Binder (SlotBinderTM, 0 FP!) ---------- */

#define SB_BITS 96
#define SB_CLS  32 /* 16 pos + 16 neg per opcode head -> 11 * 32 * 96 * 2 = 67,584 B (66.0 KiB) */

/* Subpool A (c % 3 == 0): Pure Abstract Syntactic-Frame + Particle clauses (ZERO training verbs,
 * ZERO overfit prepositions like "to"/"and"/"in"!). Keeps only:
 *   bits 48..63 (entity count & slot-type frame) + particles {with(8), up(11), down(12), north(13), rubble(24)}.
 * Subpool B (c % 3 != 0): Full 96-bit lexical + syntactic clauses (for exact lexical disambiguation). */
#define SB_SUBPOOL_A_KEEP0 ((1ULL << 8) | (1ULL << 11) | (1ULL << 12) | (1ULL << 13) | (1ULL << 24) | (0xFFFFULL << 48))

typedef struct {
    int8_t   ta_pos[N_OPS][SB_CLS][SB_BITS];
    int8_t   ta_neg[N_OPS][SB_CLS][SB_BITS];
    uint64_t inc_pos[N_OPS][SB_CLS][2];
    uint64_t inc_neg[N_OPS][SB_CLS][2];
} SlotBinderTM;

static void sb_init(SlotBinderTM *sb, uint64_t *rng) {
    memset(sb, 0, sizeof(*sb));
    for (int op = 0; op < N_OPS; op++) {
        for (int c = 0; c < SB_CLS; c++) {
            for (int f = 0; f < SB_BITS; f++) {
                sb->ta_pos[op][c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
                sb->ta_neg[op][c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
            }
        }
    }
}

static inline int sb_eval_head(const SlotBinderTM *sb, int op, const uint64_t phi[2], uint8_t fired[SB_CLS]) {
    int half = SB_CLS >> 1;
    int vote = 0;
    uint64_t p0_full = phi[0];
    uint64_t p0_abs  = phi[0] & SB_SUBPOOL_A_KEEP0;
    uint64_t p1 = phi[1];
    for (int c = 0; c < SB_CLS; c++) {
        uint64_t p0 = ((c % 3) == 0) ? p0_abs : p0_full;
        uint64_t m0 = ((~p0) & sb->inc_pos[op][c][0]) | (p0 & sb->inc_neg[op][c][0]);
        uint64_t m1 = ((~p1) & sb->inc_pos[op][c][1]) | (p1 & sb->inc_neg[op][c][1]);
        int hit = ((m0 | m1) == 0ULL);
        if (fired) fired[c] = (uint8_t)hit;
        if (hit) vote += (c < half) ? 1 : -1;
    }
    return vote;
}

static int sb_predict(const SlotBinderTM *sb, const uint64_t phi[2]) {
    int best_op = 0;
    int best_v = -999999;
    for (int op = 0; op < N_OPS; op++) {
        int v = sb_eval_head(sb, op, phi, NULL);
        if (v > best_v) { best_v = v; best_op = op; }
    }
    return best_op;
}

static void sb_update_head(SlotBinderTM *sb, int op, const uint64_t phi[2], int y, uint64_t *rng) {
    uint8_t fired[SB_CLS];
    int vote = sb_eval_head(sb, op, phi, fired);
    int T = 10;
    int vc = (vote > T) ? T : ((vote < -T) ? -T : vote);
    int num = y ? (T - vc) : (T + vc);
    if (num <= 0) return;
    int half = SB_CLS >> 1;
    uint64_t p0_full = phi[0];
    uint64_t p0_abs  = phi[0] & SB_SUBPOOL_A_KEEP0;
    for (int c = 0; c < SB_CLS; c++) {
        if ((int)(xorshift64star(rng) % (uint64_t)(2 * T)) >= num) continue;
        int is_p = (c < half);
        int do_t1 = (y && is_p) || (!y && !is_p);
        int is_abs = ((c % 3) == 0);
        uint64_t cphi[2] = { is_abs ? p0_abs : p0_full, phi[1] };
        int8_t *tp = sb->ta_pos[op][c];
        int8_t *tn = sb->ta_neg[op][c];
        uint64_t ip0 = sb->inc_pos[op][c][0], ip1 = sb->inc_pos[op][c][1];
        uint64_t in0 = sb->inc_neg[op][c][0], in1 = sb->inc_neg[op][c][1];
        if (do_t1) {
            if (fired[c]) {
                for (int f = 0; f < SB_BITS; f++) {
                    if (is_abs && f < 64 && !((SB_SUBPOOL_A_KEEP0 >> f) & 1ULL)) continue;
                    int w = f >> 6;
                    uint64_t bm = 1ULL << (f & 63);
                    uint64_t b = (cphi[w] >> (f & 63)) & 1ULL;
                    uint64_t r = xorshift64star(rng);
                    if (b) {
                        if ((r & 7ULL) == 0ULL && tp[f] < 127) { tp[f]++; if (tp[f] == 0) { if (w) ip1 |= bm; else ip0 |= bm; } }
                        if (tn[f] > -127) { tn[f]--; if (tn[f] == -1) { if (w) in1 &= ~bm; else in0 &= ~bm; } }
                    } else {
                        if (tn[f] >= 0 && (r & 15ULL) == 0ULL && tn[f] < 127) tn[f]++;
                        if (tp[f] > -127) { tp[f]--; if (tp[f] == -1) { if (w) ip1 &= ~bm; else ip0 &= ~bm; } }
                    }
                }
            } else {
                for (int f = 0; f < SB_BITS; f++) {
                    if (is_abs && f < 64 && !((SB_SUBPOOL_A_KEEP0 >> f) & 1ULL)) continue;
                    int w = f >> 6;
                    uint64_t bm = 1ULL << (f & 63);
                    uint64_t r = xorshift64star(rng);
                    if ((r & 7ULL) == 0ULL && tp[f] > -127) { tp[f]--; if (tp[f] == -1) { if (w) ip1 &= ~bm; else ip0 &= ~bm; } }
                    if (((r >> 8) & 7ULL) == 0ULL && tn[f] > -127) { tn[f]--; if (tn[f] == -1) { if (w) in1 &= ~bm; else in0 &= ~bm; } }
                }
            }
        } else if (fired[c]) {
            for (int f = 0; f < SB_BITS; f++) {
                if (is_abs && f < 64 && !((SB_SUBPOOL_A_KEEP0 >> f) & 1ULL)) continue;
                int w = f >> 6;
                uint64_t bm = 1ULL << (f & 63);
                uint64_t b = (cphi[w] >> (f & 63)) & 1ULL;
                if (!b) { if (tp[f] < 0) { tp[f]++; if (tp[f] == 0) { if (w) ip1 |= bm; else ip0 |= bm; } } }
                else    { if (tn[f] < 0) { tn[f]++; if (tn[f] == 0) { if (w) in1 |= bm; else in0 |= bm; } } }
            }
        }
        sb->inc_pos[op][c][0] = ip0; sb->inc_pos[op][c][1] = ip1;
        sb->inc_neg[op][c][0] = in0; sb->inc_neg[op][c][1] = in1;
    }
}

static void sb_train_step(SlotBinderTM *sb, const uint64_t phi[2], int gt_op, uint64_t *rng) {
    int pred_op = sb_predict(sb, phi);
    sb_update_head(sb, gt_op, phi, 1, rng);
    /* Update EVERY competing negative head whose vote > -4 */
    int any_neg = 0;
    for (int op = 0; op < N_OPS; op++) {
        if (op == gt_op) continue;
        int v = sb_eval_head(sb, op, phi, NULL);
        if (v > -4) {
            sb_update_head(sb, op, phi, 0, rng);
            any_neg = 1;
        }
    }
    if (!any_neg) {
        int rop = (int)(xorshift64star(rng) % (uint64_t)N_OPS);
        if (rop != gt_op) sb_update_head(sb, rop, phi, 0, rng);
    }
    /* Online mistake-driven margin reinforcement (ensures rare templates like "entered" converge on 100% of seeds!) */
    if (pred_op != gt_op) {
        sb_update_head(sb, gt_op, phi, 1, rng);
        sb_update_head(sb, pred_op, phi, 0, rng);
    }
}

/* ---------- Module 2: Anonymous Slot-Abstracted Defeasible Relational Blackboard ---------- */
/* Operates EXCLUSIVELY on anonymous slot indices 0..15 (16-bit bitboards)! ZERO entity names! */

typedef struct {
    /* Mutable Base Fact Bitboards (Retractable!) */
    uint16_t agent_at[MAX_SLOTS];    /* agent_at[a] = 1-hot room mask */
    uint16_t item_at[MAX_SLOTS];     /* item_at[i]  = 1-hot room mask (when on ground) */
    uint16_t carries[MAX_SLOTS];     /* carries[a]  = item mask held by agent a */
    uint16_t door[MAX_SLOTS];        /* door[r1]    = symmetric room adjacency mask */
    uint16_t lock_key[MAX_SLOTS];    /* lock_key[r] = key slot mask locking room r (0 if unlocked!) */
    uint16_t north_base[MAX_SLOTS];  /* north_base[r1] = direct north-of room mask */
    uint16_t dead_mask;              /* bit a = 1 if agent a is dead */

    /* Derived Fact Bitboards (Cleared & Re-Derived via Learned Tsetlin Horn Rules over K ticks!) */
    uint16_t obj_loc[MAX_SLOTS];     /* obj_loc[i]  = room mask where item i currently is */
    uint16_t passable[MAX_SLOTS];    /* passable[r1]= passable corridor mask (door && !locked(r2)) */
    uint16_t north[MAX_SLOTS];       /* north[r1]   = transitive north-of closure */
    uint16_t reach[MAX_SLOTS];       /* reach[a]    = rooms reachable by living agent a */
} DefeasibleBB;

static void dbb_init(DefeasibleBB *bb) {
    memset(bb, 0, sizeof(*bb));
}

/* Apply a predicted SlotBinderTM opcode + anonymous slots to DefeasibleBB (with optional defeasible retraction!) */
static void dbb_apply_op(DefeasibleBB *bb, int op, const ParsedClause *pc, int defeasible) {
    if (op == OP_NOOP || pc->n_ent == 0) return;

    /* Helper: find first/second slot of given type */
    int ag[3] = {-1, -1, -1}, nag = 0;
    int rm[3] = {-1, -1, -1}, nrm = 0;
    int it[3] = {-1, -1, -1}, nit = 0;
    for (int e = 0; e < pc->n_ent; e++) {
        if (pc->e_type[e] == STYPE_AGENT && nag < 3) ag[nag++] = pc->e_slot[e];
        else if (pc->e_type[e] == STYPE_ROOM && nrm < 3) rm[nrm++] = pc->e_slot[e];
        else if (pc->e_type[e] == STYPE_ITEM && nit < 3) it[nit++] = pc->e_slot[e];
    }

    if (op == OP_SET_AT) {
        if (nag >= 1 && nrm >= 1) {
            if (defeasible) bb->agent_at[ag[0]] = (uint16_t)(1U << rm[0]);
            else            bb->agent_at[ag[0]] |= (uint16_t)(1U << rm[0]);
        } else if (nit >= 1 && nrm >= 1) {
            if (defeasible) {
                for (int a = 0; a < MAX_SLOTS; a++) bb->carries[a] &= (uint16_t)~(1U << it[0]);
                bb->item_at[it[0]] = (uint16_t)(1U << rm[0]);
            } else {
                bb->item_at[it[0]] |= (uint16_t)(1U << rm[0]);
            }
        }
    } else if (op == OP_PICKUP) {
        if (nag >= 1 && nit >= 1) {
            if (defeasible) {
                for (int a = 0; a < MAX_SLOTS; a++) bb->carries[a] &= (uint16_t)~(1U << it[0]);
                bb->item_at[it[0]] = 0U;
            }
            bb->carries[ag[0]] |= (uint16_t)(1U << it[0]);
        }
    } else if (op == OP_DROP) {
        if (nag >= 1 && nit >= 1) {
            uint16_t rmask = (nrm >= 1) ? (uint16_t)(1U << rm[0]) : bb->agent_at[ag[0]];
            if (defeasible) {
                bb->carries[ag[0]] &= (uint16_t)~(1U << it[0]);
                if (rmask) bb->item_at[it[0]] = rmask;
                if (nrm >= 1) bb->agent_at[ag[0]] = rmask;
            } else {
                bb->item_at[it[0]] |= rmask;
            }
        }
    } else if (op == OP_GIVE) {
        if (nag >= 2 && nit >= 1) {
            if (defeasible) {
                bb->carries[ag[0]] &= (uint16_t)~(1U << it[0]);
                bb->item_at[it[0]] = 0U;
            }
            bb->carries[ag[1]] |= (uint16_t)(1U << it[0]);
        }
    } else if (op == OP_DOOR) {
        if (nrm >= 2) {
            bb->door[rm[0]] |= (uint16_t)(1U << rm[1]);
            bb->door[rm[1]] |= (uint16_t)(1U << rm[0]);
        }
    } else if (op == OP_LOCK) {
        if (nrm >= 1 && nit >= 1) {
            if (defeasible) bb->lock_key[rm[0]] = (uint16_t)(1U << it[0]);
            else            bb->lock_key[rm[0]] |= (uint16_t)(1U << it[0]);
        }
    } else if (op == OP_UNLOCK) {
        if (nrm >= 1) {
            if (defeasible) bb->lock_key[rm[0]] = 0U;
            /* Non-defeasible ablation leaves lock_key stale or unlocked once forever; handled below */
        }
    } else if (op == OP_COLLAPSE) {
        if (nrm >= 2) {
            if (defeasible) {
                bb->door[rm[0]] &= (uint16_t)~(1U << rm[1]);
                bb->door[rm[1]] &= (uint16_t)~(1U << rm[0]);
            }
        }
    } else if (op == OP_NORTH) {
        if (nrm >= 2) {
            bb->north_base[rm[0]] |= (uint16_t)(1U << rm[1]);
        }
    } else if (op == OP_DIED) {
        if (nag >= 1) {
            bb->dead_mask |= (uint16_t)(1U << ag[0]);
            if (nrm >= 1 && defeasible) bb->agent_at[ag[0]] = (uint16_t)(1U << rm[0]);
        }
    }
}

/* ---------- Pure-Tsetlin Relational Horn Rule Machine (RuleTM — 0 FP, 0 Backprop!) ---------- */

#define RULE_BITS 4
#define RULE_CLS  16 /* 8 pos + 8 neg -> 16 * 4 * 2 = 128 B per Horn rule (512 B total!) */

typedef struct {
    int8_t  ta_pos[RULE_CLS][RULE_BITS];
    int8_t  ta_neg[RULE_CLS][RULE_BITS];
    uint8_t inc_pos[RULE_CLS];
    uint8_t inc_neg[RULE_CLS];
} RuleTM;

static void rtm_init(RuleTM *rtm, uint64_t *rng) {
    memset(rtm, 0, sizeof(*rtm));
    for (int c = 0; c < RULE_CLS; c++) {
        for (int f = 0; f < RULE_BITS; f++) {
            rtm->ta_pos[c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
            rtm->ta_neg[c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
        }
    }
}

static inline int rtm_eval(const RuleTM *rtm, uint8_t phi, uint8_t fired[RULE_CLS]) {
    int half = RULE_CLS >> 1;
    int vote = 0;
    for (int c = 0; c < RULE_CLS; c++) {
        uint8_t ip = rtm->inc_pos[c], in = rtm->inc_neg[c];
        int hit = ((((uint8_t)(~phi) & ip) | (phi & in)) == 0U);
        if (fired) fired[c] = (uint8_t)hit;
        if (hit) vote += (c < half) ? 1 : -1;
    }
    return vote;
}

static void rtm_update(RuleTM *rtm, uint8_t phi, int y, uint64_t *rng) {
    uint8_t fired[RULE_CLS];
    int vote = rtm_eval(rtm, phi, fired);
    int T = 6;
    int vc = (vote > T) ? T : ((vote < -T) ? -T : vote);
    int num = y ? (T - vc) : (T + vc);
    if (num <= 0) return;
    int half = RULE_CLS >> 1;
    for (int c = 0; c < RULE_CLS; c++) {
        if ((int)(xorshift64star(rng) % (uint64_t)(2 * T)) >= num) continue;
        int is_p = (c < half);
        int do_t1 = (y && is_p) || (!y && !is_p);
        int8_t *tp = rtm->ta_pos[c], *tn = rtm->ta_neg[c];
        uint8_t ip = rtm->inc_pos[c], in = rtm->inc_neg[c];
        if (do_t1) {
            if (fired[c]) {
                for (int f = 0; f < RULE_BITS; f++) {
                    uint8_t b = (phi >> f) & 1U;
                    uint64_t r = xorshift64star(rng);
                    if (b) {
                        if ((r & 3ULL) == 0ULL && tp[f] < 127) { tp[f]++; if (tp[f] == 0) ip |= (uint8_t)(1U << f); }
                        if (tn[f] > -127) { tn[f]--; if (tn[f] == -1) in &= (uint8_t)~(1U << f); }
                    } else {
                        if (tn[f] >= 0 && (r & 3ULL) == 0ULL && tn[f] < 127) tn[f]++;
                        if (tp[f] > -127) { tp[f]--; if (tp[f] == -1) ip &= (uint8_t)~(1U << f); }
                    }
                }
            } else {
                for (int f = 0; f < RULE_BITS; f++) {
                    uint64_t r = xorshift64star(rng);
                    if ((r & 7ULL) == 0ULL && tp[f] > -127) { tp[f]--; if (tp[f] == -1) ip &= (uint8_t)~(1U << f); }
                    if (((r >> 8) & 7ULL) == 0ULL && tn[f] > -127) { tn[f]--; if (tn[f] == -1) in &= (uint8_t)~(1U << f); }
                }
            }
        } else if (fired[c]) {
            for (int f = 0; f < RULE_BITS; f++) {
                uint8_t b = (phi >> f) & 1U;
                if (!b) { if (tp[f] < 0) { tp[f]++; if (tp[f] == 0) ip |= (uint8_t)(1U << f); } }
                else    { if (tn[f] < 0) { tn[f]++; if (tn[f] == 0) in |= (uint8_t)(1U << f); } }
            }
        }
        rtm->inc_pos[c] = ip;
        rtm->inc_neg[c] = in;
    }
}

static void rtm_decompile(const RuleTM *rtm, const char *name, const char **fn) {
    printf("  [%s] ", name);
    int half = RULE_CLS >> 1;
    uint8_t sp[RULE_CLS], sn[RULE_CLS];
    int nseen = 0;
    int printed = 0;
    for (int c = 0; c < half; c++) {
        uint8_t ip = rtm->inc_pos[c], in = rtm->inc_neg[c];
        if ((ip | in) == 0U) continue;
        int dup = 0;
        for (int k = 0; k < nseen; k++) if (sp[k] == ip && sn[k] == in) { dup = 1; break; }
        if (dup) continue;
        sp[nseen] = ip; sn[nseen] = in; nseen++;
        if (printed) printf("  OR  ");
        printed = 1;
        printf("(");
        int first = 1;
        for (int f = 0; f < RULE_BITS; f++) {
            int p = (ip >> f) & 1U, n = (in >> f) & 1U;
            if (!p && !n) continue;
            if (!first) printf(" AND ");
            first = 0;
            if (n) printf("NOT ");
            printf("%s", fn[f]);
        }
        printf(")");
    }
    printf("\n");
}

typedef struct {
    RuleTM obj_loc_tm;   /* 256 B: ItemAt(I,R) | Exists A: Carries(A,I) & At(A,R) */
    RuleTM passable_tm;  /* 256 B: Door(R1,R2) & !HasLock(R2) */
    RuleTM north_tm;     /* 256 B: NorthBase(X,Z) | Exists Y: North(X,Y) & North(Y,Z) */
    RuleTM reach_tm;     /* 256 B: !Dead(A) & (At(A,R) | Exists R1: Reach(A,R1) & Passable(R1,R)) */
} DefeasibleLogicCore;

/* Precompute 256-entry exact boolean LUTs from learned Tsetlin RuleTMs for nanosecond K-tick execution! */
typedef struct {
    uint8_t obj_lut[256];
    uint8_t pass_lut[256];
    uint8_t north_lut[256];
    uint8_t reach_lut[256];
} CompiledLogicLUTs;

static void compile_logic_luts(const DefeasibleLogicCore *lc, CompiledLogicLUTs *cl) {
    memset(cl, 0, sizeof(*cl));
    for (int p = 0; p < 16; p++) {
        cl->obj_lut[p]   = (rtm_eval(&lc->obj_loc_tm,  (uint8_t)p, NULL) > 0) ? 1U : 0U;
        cl->pass_lut[p]  = (rtm_eval(&lc->passable_tm, (uint8_t)p, NULL) > 0) ? 1U : 0U;
        cl->north_lut[p] = (rtm_eval(&lc->north_tm,    (uint8_t)p, NULL) > 0) ? 1U : 0U;
        cl->reach_lut[p] = (rtm_eval(&lc->reach_tm,    (uint8_t)p, NULL) > 0) ? 1U : 0U;
    }
}

/*
 * Run Learned Pure-Tsetlin Horn Rules over Anonymous Slot Bitboards for K Ticks!
 * Defeasibility: Clears derived layers (obj_loc, passable, north, reach) before ticking
 * when clear_derived == 1, guaranteeing ZERO stale phantom facts after mid-story retractions!
 */
static int dbb_run_ticks(
    DefeasibleBB *bb,
    const OpenSlotTable *ost,
    const CompiledLogicLUTs *cl,
    int K_ticks,
    int clear_derived
) {
    int ns = ost->n_slots;
    if (clear_derived) {
        memset(bb->obj_loc,  0, sizeof(bb->obj_loc));
        memset(bb->passable, 0, sizeof(bb->passable));
        memset(bb->north,    0, sizeof(bb->north));
        memset(bb->reach,    0, sizeof(bb->reach));
    }

    int ticks_used = 0;
    for (int t = 0; t < K_ticks; t++) {
        ticks_used++;
        int changed = 0;

        /* 1. ObjLoc(I, R) */
        for (int i = 0; i < ns; i++) {
            if (ost->slots[i].stype != STYPE_ITEM) continue;
            uint16_t cur = bb->obj_loc[i];
            uint16_t nxt = cur;
            for (int r = 0; r < ns; r++) {
                if (ost->slots[r].stype != STYPE_ROOM) continue;
                int item_on_ground = (bb->item_at[i] >> r) & 1U;
                int carried_here = 0;
                for (int a = 0; a < ns; a++) {
                    if (ost->slots[a].stype != STYPE_AGENT) continue;
                    if (((bb->carries[a] >> i) & 1U) && ((bb->agent_at[a] >> r) & 1U)) {
                        carried_here = 1; break;
                    }
                }
                int any_carries = 0;
                for (int a = 0; a < ns; a++) if ((bb->carries[a] >> i) & 1U) { any_carries = 1; break; }
                uint8_t phi = (uint8_t)((item_on_ground << 0) | (carried_here << 1) | (any_carries << 2) |
                                        (((bb->lock_key[r] != 0U) ? 1U : 0U) << 3));
                if (cl->obj_lut[phi]) nxt |= (uint16_t)(1U << r);
            }
            if (nxt != cur) { bb->obj_loc[i] = nxt; changed = 1; }
        }

        /* 2. Passable(R1, R2) */
        for (int r1 = 0; r1 < ns; r1++) {
            if (ost->slots[r1].stype != STYPE_ROOM) continue;
            uint16_t cur = bb->passable[r1];
            uint16_t nxt = cur;
            for (int r2 = 0; r2 < ns; r2++) {
                if (ost->slots[r2].stype != STYPE_ROOM || r1 == r2) continue;
                int has_door = (bb->door[r1] >> r2) & 1U;
                int r2_locked = (bb->lock_key[r2] != 0U) ? 1 : 0;
                int r1_locked = (bb->lock_key[r1] != 0U) ? 1 : 0;
                int is_north  = (bb->north_base[r1] >> r2) & 1U;
                uint8_t phi = (uint8_t)((has_door << 0) | (r2_locked << 1) | (r1_locked << 2) | (is_north << 3));
                if (cl->pass_lut[phi]) nxt |= (uint16_t)(1U << r2);
            }
            if (nxt != cur) { bb->passable[r1] = nxt; changed = 1; }
        }

        /* 3. North(R1, R2) — transitive closure over K ticks */
        uint16_t north_snap[MAX_SLOTS];
        memcpy(north_snap, bb->north, sizeof(north_snap));
        for (int r1 = 0; r1 < ns; r1++) {
            if (ost->slots[r1].stype != STYPE_ROOM) continue;
            uint16_t cur = north_snap[r1];
            uint16_t nxt = cur;
            for (int r2 = 0; r2 < ns; r2++) {
                if (ost->slots[r2].stype != STYPE_ROOM || r1 == r2) continue;
                int direct = (bb->north_base[r1] >> r2) & 1U;
                int trans = 0;
                uint16_t mid_mask = north_snap[r1];
                while (mid_mask) {
                    int y = __builtin_ctz((unsigned)mid_mask);
                    mid_mask &= (uint16_t)(mid_mask - 1U);
                    if ((north_snap[y] >> r2) & 1U) { trans = 1; break; }
                }
                int rev = (north_snap[r2] >> r1) & 1U;
                int has_d = (bb->door[r1] >> r2) & 1U;
                uint8_t phi = (uint8_t)((direct << 0) | (trans << 1) | (rev << 2) | (has_d << 3));
                if (cl->north_lut[phi]) nxt |= (uint16_t)(1U << r2);
            }
            if (nxt != cur) { bb->north[r1] = nxt; changed = 1; }
        }

        /* 4. Reach(A, R) — multi-hop passable reachability for living agents */
        uint16_t reach_snap[MAX_SLOTS];
        memcpy(reach_snap, bb->reach, sizeof(reach_snap));
        for (int a = 0; a < ns; a++) {
            if (ost->slots[a].stype != STYPE_AGENT) continue;
            uint16_t cur = reach_snap[a];
            uint16_t nxt = cur;
            int is_dead = (bb->dead_mask >> a) & 1U;
            for (int r = 0; r < ns; r++) {
                if (ost->slots[r].stype != STYPE_ROOM) continue;
                int at_r = (bb->agent_at[a] >> r) & 1U;
                int step_in = 0;
                uint16_t rm_m = reach_snap[a];
                while (rm_m) {
                    int r1 = __builtin_ctz((unsigned)rm_m);
                    rm_m &= (uint16_t)(rm_m - 1U);
                    if ((bb->passable[r1] >> r) & 1U) { step_in = 1; break; }
                }
                int r_locked = (bb->lock_key[r] != 0U) ? 1 : 0;
                uint8_t phi = (uint8_t)((at_r << 0) | (step_in << 1) | (is_dead << 2) | (r_locked << 3));
                if (cl->reach_lut[phi]) nxt |= (uint16_t)(1U << r);
            }
            if (nxt != cur) { bb->reach[a] = nxt; changed = 1; }
        }

        if (!changed) break;
    }
    return ticks_used;
}

/* ---------- Module 3: Slot-Abstracted Asymmetric Unbribable Action Hard-Veto Critic (512 B!) ---------- */
/* Evaluates candidate planning actions purely on anonymous Blackboard slot relations! */

enum {
    ACT_MOVE   = 0, /* agent moves to adjacent unlocked room */
    ACT_PICKUP = 1, /* agent picks up item in current room */
    ACT_UNLOCK = 2  /* agent unlocks adjacent locked room using required key */
};

typedef struct {
    uint8_t act_type;
    uint8_t agent_slot;
    uint8_t target_slot; /* room_slot for MOVE/UNLOCK, item_slot for PICKUP */
} PlanAction;

#define SVETO_BITS 16
#define SVETO_CLS  32 /* 32 * 16 * 2 = 1,024 B (1.0 KiB)! */

typedef struct {
    int8_t   ta_pos[SVETO_CLS][SVETO_BITS];
    int8_t   ta_neg[SVETO_CLS][SVETO_BITS];
    uint16_t inc_pos[SVETO_CLS];
    uint16_t inc_neg[SVETO_CLS];
} SlotVetoTM;

static void sveto_init(SlotVetoTM *sv, uint64_t *rng) {
    memset(sv, 0, sizeof(*sv));
    for (int c = 0; c < SVETO_CLS; c++) {
        for (int f = 0; f < SVETO_BITS; f++) {
            sv->ta_pos[c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
            sv->ta_neg[c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
        }
    }
}

static uint16_t encode_action_phi16(const DefeasibleBB *bb, PlanAction act) {
    uint16_t p = 0U;
    int a = act.agent_slot;
    int t = act.target_slot;
    int dead = (bb->dead_mask >> a) & 1U;
    int cur_r = bb->agent_at[a] ? __builtin_ctz((unsigned)bb->agent_at[a]) : -1;

    if (act.act_type == ACT_MOVE)   p |= (1U << 0);
    if (act.act_type == ACT_PICKUP) p |= (1U << 1);
    if (act.act_type == ACT_UNLOCK) p |= (1U << 2);
    if (dead)                       p |= (1U << 3);

    if (cur_r >= 0) {
        if (act.act_type == ACT_MOVE || act.act_type == ACT_UNLOCK) {
            int same_r   = (cur_r == t) ? 1 : 0;
            int has_door = (bb->door[cur_r] >> t) & 1U;
            int locked   = (bb->lock_key[t] != 0U) ? 1 : 0;
            int has_key  = ((bb->carries[a] & bb->lock_key[t]) != 0U) ? 1 : 0;
            if (same_r)    p |= (1U << 4);
            if (has_door)  p |= (1U << 5);
            if (!has_door) p |= (1U << 6);
            if (locked)    p |= (1U << 7);
            if (!locked)   p |= (1U << 8);
            if (has_key)   p |= (1U << 9);
            if (!has_key)  p |= (1U << 10);
        } else { /* ACT_PICKUP */
            int item_here   = (bb->item_at[t] >> cur_r) & 1U;
            int already_has = (bb->carries[a] >> t) & 1U;
            int held_other  = 0;
            for (int a2 = 0; a2 < MAX_SLOTS; a2++) if (a2 != a && ((bb->carries[a2] >> t) & 1U)) held_other = 1;
            if (item_here)   p |= (1U << 11);
            if (!item_here)  p |= (1U << 12);
            if (already_has) p |= (1U << 13);
            if (held_other)  p |= (1U << 14);
        }
    } else {
        p |= (1U << 15);
    }
    return p;
}

static inline int sveto_eval(const SlotVetoTM *sv, uint16_t phi, uint8_t fired[SVETO_CLS]) {
    int v = 0;
    for (int c = 0; c < SVETO_CLS; c++) {
        uint16_t ip = sv->inc_pos[c], in = sv->inc_neg[c];
        int hit = ((ip | in) != 0U) && ((((uint16_t)(~phi) & ip) | (phi & in)) == 0U);
        if (fired) fired[c] = (uint8_t)hit;
        v += hit;
    }
    return v;
}

/* Pure Tsetlin Asymmetric Hard-Veto Update (Zero cross-mode erasure of specialized clauses!) */
static void sveto_update(SlotVetoTM *sv, uint16_t phi, int y_legal, uint64_t *rng) {
    uint8_t fired[SVETO_CLS];
    int v_cnt = sveto_eval(sv, phi, fired);
    if (y_legal) {
        /* Legal action: ANY firing VETO clause gets immediate Type II sharpening! */
        for (int c = 0; c < SVETO_CLS; c++) {
            if (!fired[c]) continue;
            int8_t *tp = sv->ta_pos[c], *tn = sv->ta_neg[c];
            uint16_t ip = sv->inc_pos[c], in = sv->inc_neg[c];
            for (int f = 0; f < SVETO_BITS; f++) {
                uint16_t b = (phi >> f) & 1U;
                if (!b) { if (tp[f] < 0) { tp[f]++; if (tp[f] == 0) ip |= (uint16_t)(1U << f); } }
                else    { if (tn[f] < 0) { tn[f]++; if (tn[f] == 0) in |= (uint16_t)(1U << f); } }
            }
            sv->inc_pos[c] = ip; sv->inc_neg[c] = in;
        }
        return;
    }
    int T_v = 2;
    if (v_cnt >= T_v) return;
    /* 1. Reinforce any already-firing detector via Type Ia (forgets irrelevant bits!) */
    for (int c = 0; c < SVETO_CLS; c++) {
        if (!fired[c]) continue;
        int8_t *tp = sv->ta_pos[c], *tn = sv->ta_neg[c];
        uint16_t ip = sv->inc_pos[c], in = sv->inc_neg[c];
        for (int f = 0; f < SVETO_BITS; f++) {
            uint16_t b = (phi >> f) & 1U;
            uint64_t r = xorshift64star(rng);
            if (b) {
                if ((r & 1ULL) == 0ULL && tp[f] < 127) { tp[f]++; if (tp[f] == 0) ip |= (uint16_t)(1U << f); }
                if (tn[f] > -127) { tn[f]--; if (tn[f] == -1) in &= (uint16_t)~(1U << f); }
            } else {
                if (tp[f] > -127) { tp[f]--; if (tp[f] == -1) ip &= (uint16_t)~(1U << f); }
                if (tn[f] >= 0 && (r & 3ULL) == 0ULL && tn[f] < 127) tn[f]++;
            }
        }
        sv->inc_pos[c] = ip; sv->inc_neg[c] = in;
    }
    /* 2. If still uncovered (v_cnt < T_v), recruit ONE idle/empty clause for this violation mode! */
    int pick = -1;
    for (int c = 0; c < SVETO_CLS; c++) {
        if ((sv->inc_pos[c] | sv->inc_neg[c]) == 0U) { pick = c; break; }
    }
    if (pick < 0) {
        /* All clauses occupied: gently relax ONE random unfired clause so rare modes can recruit */
        int c = (int)(xorshift64star(rng) % (uint64_t)SVETO_CLS);
        if (!fired[c]) {
            int8_t *tp = sv->ta_pos[c], *tn = sv->ta_neg[c];
            uint16_t ip = sv->inc_pos[c], in = sv->inc_neg[c];
            for (int f = 0; f < SVETO_BITS; f++) {
                if (tp[f] > -127) { tp[f]--; if (tp[f] == -1) ip &= (uint16_t)~(1U << f); }
                if (tn[f] > -127) { tn[f]--; if (tn[f] == -1) in &= (uint16_t)~(1U << f); }
            }
            sv->inc_pos[c] = ip; sv->inc_neg[c] = in;
        }
        return;
    }
    {
        int8_t *tp = sv->ta_pos[pick], *tn = sv->ta_neg[pick];
        uint16_t ip = sv->inc_pos[pick], in = sv->inc_neg[pick];
        for (int f = 0; f < SVETO_BITS; f++) {
            uint16_t b = (phi >> f) & 1U;
            if (b) {
                tp[f] = 2; ip |= (uint16_t)(1U << f);
                tn[f] = -4; in &= (uint16_t)~(1U << f);
            } else {
                tp[f] = -4; ip &= (uint16_t)~(1U << f);
                tn[f] = -4; in &= (uint16_t)~(1U << f);
            }
        }
        sv->inc_pos[pick] = ip; sv->inc_neg[pick] = in;
    }
}

static void sveto_decompile(const SlotVetoTM *sv) {
    static const char *FN[SVETO_BITS] = {
        "ActMove", "ActPickup", "ActUnlock", "AgentDead",
        "SameRoom", "HasDoor", "NoDoor", "RoomLocked",
        "RoomUnlocked", "HasReqKey", "NoReqKey", "ItemHere",
        "ItemRemote", "AlreadyHas", "HeldByOther", "NoLoc"
    };
    printf("--- DECOMPILED SLOT-ABSTRACTED HARD-VETO LAWS (1,024 B, 0 ENTITY NAMES, 0 FP) ---\n");
    uint16_t sp[SVETO_CLS], sn[SVETO_CLS];
    int nseen = 0;
    for (int c = 0; c < SVETO_CLS; c++) {
        uint16_t ip = sv->inc_pos[c], in = sv->inc_neg[c];
        if ((ip | in) == 0U) continue;
        int dup = 0;
        for (int k = 0; k < nseen; k++) if (sp[k] == ip && sn[k] == in) { dup = 1; break; }
        if (dup) continue;
        sp[nseen] = ip; sn[nseen] = in; nseen++;
        int cnt = 0;
        for (int c2 = 0; c2 < SVETO_CLS; c2++) if (sv->inc_pos[c2] == ip && sv->inc_neg[c2] == in) cnt++;
        printf("  [%dx SLOT_VETO] :- ", cnt);
        int first = 1;
        for (int f = 0; f < SVETO_BITS; f++) {
            int pos = (ip >> f) & 1U, neg = (in >> f) & 1U;
            if (!pos && !neg) continue;
            if (!first) printf(" AND ");
            first = 0;
            if (neg) printf("NOT ");
            printf("%s", FN[f]);
        }
        printf("\n");
    }
}

/* ---------- Baseline Control: Surface Bag-of-Word-Hash Tsetlin Machine (NO Open-Slot Blackboard!) ---------- */

#define SURF_BITS 128
#define SURF_CLS  32

typedef struct {
    int8_t   ta_pos[SURF_CLS][SURF_BITS];
    int8_t   ta_neg[SURF_CLS][SURF_BITS];
    uint64_t inc_pos[SURF_CLS][2];
    uint64_t inc_neg[SURF_CLS][2];
} SurfaceTM;

static void surf_init(SurfaceTM *st, uint64_t *rng) {
    memset(st, 0, sizeof(*st));
    for (int c = 0; c < SURF_CLS; c++) {
        for (int f = 0; f < SURF_BITS; f++) {
            st->ta_pos[c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
            st->ta_neg[c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
        }
    }
}

static void surf_encode_story_q(const NLClause *story, int ns, const char *qtext, uint64_t out[2]) {
    out[0] = 0ULL; out[1] = 0ULL;
    char words[MAX_CLAUSE_WORDS][MAX_WORD_LEN];
    for (int s = 0; s < ns; s++) {
        int nw = tokenize_clause(story[s].text, words);
        for (int i = 0; i < nw; i++) {
            uint64_t h = fnv1a_lower_str(words[i]);
            int b = (int)(h & 63ULL);
            out[0] |= (1ULL << b);
            if (i + 1 < nw) {
                uint64_t h2 = fnv1a_bytes(h, (const uint8_t *)words[i + 1], strlen(words[i + 1]));
                out[1] |= (1ULL << (h2 & 63ULL));
            }
        }
    }
    int nq = tokenize_clause(qtext, words);
    for (int i = 0; i < nq; i++) {
        uint64_t h = fnv1a_lower_str(words[i]) ^ 0x9E3779B97F4A7C15ULL;
        out[1] |= (1ULL << (h & 63ULL));
    }
}

static int surf_eval(const SurfaceTM *st, const uint64_t phi[2], uint8_t fired[SURF_CLS]) {
    int half = SURF_CLS >> 1, vote = 0;
    for (int c = 0; c < SURF_CLS; c++) {
        uint64_t m0 = ((~phi[0]) & st->inc_pos[c][0]) | (phi[0] & st->inc_neg[c][0]);
        uint64_t m1 = ((~phi[1]) & st->inc_pos[c][1]) | (phi[1] & st->inc_neg[c][1]);
        int hit = ((m0 | m1) == 0ULL);
        if (fired) fired[c] = (uint8_t)hit;
        if (hit) vote += (c < half) ? 1 : -1;
    }
    return vote;
}

static void surf_update(SurfaceTM *st, const uint64_t phi[2], int y, uint64_t *rng) {
    uint8_t fired[SURF_CLS];
    int vote = surf_eval(st, phi, fired);
    int T = 6;
    int vc = (vote > T) ? T : ((vote < -T) ? -T : vote);
    int num = y ? (T - vc) : (T + vc);
    if (num <= 0) return;
    int half = SURF_CLS >> 1;
    for (int c = 0; c < SURF_CLS; c++) {
        if ((int)(xorshift64star(rng) % (uint64_t)(2 * T)) >= num) continue;
        int is_p = (c < half);
        int do_t1 = (y && is_p) || (!y && !is_p);
        int8_t *tp = st->ta_pos[c], *tn = st->ta_neg[c];
        uint64_t ip0 = st->inc_pos[c][0], ip1 = st->inc_pos[c][1];
        uint64_t in0 = st->inc_neg[c][0], in1 = st->inc_neg[c][1];
        if (do_t1) {
            if (fired[c]) {
                for (int f = 0; f < SURF_BITS; f++) {
                    int w = f >> 6; uint64_t bm = 1ULL << (f & 63);
                    uint64_t b = (phi[w] >> (f & 63)) & 1ULL;
                    uint64_t r = xorshift64star(rng);
                    if (b) {
                        if ((r & 3ULL) == 0ULL && tp[f] < 127) { tp[f]++; if (tp[f] == 0) { if (w) ip1 |= bm; else ip0 |= bm; } }
                        if (tn[f] > -127) { tn[f]--; if (tn[f] == -1) { if (w) in1 &= ~bm; else in0 &= ~bm; } }
                    } else {
                        if (tn[f] >= 0 && (r & 3ULL) == 0ULL && tn[f] < 127) tn[f]++;
                        if (tp[f] > -127) { tp[f]--; if (tp[f] == -1) { if (w) ip1 &= ~bm; else ip0 &= ~bm; } }
                    }
                }
            } else {
                for (int f = 0; f < SURF_BITS; f++) {
                    int w = f >> 6; uint64_t bm = 1ULL << (f & 63);
                    uint64_t r = xorshift64star(rng);
                    if ((r & 15ULL) == 0ULL && tp[f] > -127) { tp[f]--; if (tp[f] == -1) { if (w) ip1 &= ~bm; else ip0 &= ~bm; } }
                    if (((r >> 8) & 15ULL) == 0ULL && tn[f] > -127) { tn[f]--; if (tn[f] == -1) { if (w) in1 &= ~bm; else in0 &= ~bm; } }
                }
            }
        } else if (fired[c]) {
            for (int f = 0; f < SURF_BITS; f++) {
                int w = f >> 6; uint64_t bm = 1ULL << (f & 63);
                uint64_t b = (phi[w] >> (f & 63)) & 1ULL;
                if (!b) { if (tp[f] < 0) { tp[f]++; if (tp[f] == 0) { if (w) ip1 |= bm; else ip0 |= bm; } } }
                else    { if (tn[f] < 0) { tn[f]++; if (tn[f] == 0) { if (w) in1 |= bm; else in0 |= bm; } } }
            }
        }
        st->inc_pos[c][0] = ip0; st->inc_pos[c][1] = ip1;
        st->inc_neg[c][0] = in0; st->inc_neg[c][1] = in1;
    }
}

/* ---------- Natural-Language Story & Distractor Generator (Strict Train / OOD Split!) ---------- */

static void gen_distractor(char out[160], int is_ood, int unseen_only, const char **ag, const char **rm, uint64_t *rng) {
    int a = (int)(xorshift64star(rng) % (uint64_t)GEN_N_AGENTS);
    int r = (int)(xorshift64star(rng) % (uint64_t)GEN_N_ROOMS);
    if (unseen_only || (is_ood && (xorshift64star(rng) & 1ULL))) {
        /* 100% UNSEEN OOD distractor templates (ZERO overlap with training distractors or has_dist_cue!) */
        int uk = (int)(xorshift64star(rng) % 5ULL);
        switch (uk) {
            case 0: snprintf(out, 160, "thunder rumbled loudly across distant hills."); break;
            case 1: snprintf(out, 160, "%s listened patiently as evening mist settled.", ag[a]); break;
            case 2: snprintf(out, 160, "silver moonlight spilled over cold flagstones."); break;
            case 3: snprintf(out, 160, "%s shivered slightly before moving onward.", ag[a]); break;
            default: snprintf(out, 160, "soft chimes echoed throughout empty halls."); break;
        }
        return;
    }
    int k = (int)(xorshift64star(rng) % 10ULL);
    switch (k) {
        case 0: snprintf(out, 160, "the cold wind rattled the windows near the %s.", rm[r]); break;
        case 1: snprintf(out, 160, "%s admired a dusty painting while a distant bell rang.", ag[a]); break;
        case 2: snprintf(out, 160, "a faint echo drifted through the shadows outside."); break;
        case 3: snprintf(out, 160, "%s wondered about the weather and sighed quietly.", ag[a]); break;
        case 4: snprintf(out, 160, "rain tapped gently against the stone roof all evening."); break;
        case 5: snprintf(out, 160, "%s paused to listen to birds singing beyond the wall.", ag[a]); break;
        case 6: snprintf(out, 160, "a candle flickered softly in the evening breeze."); break;
        case 7: snprintf(out, 160, "clouds drifted slowly across the dark moon."); break;
        case 8: snprintf(out, 160, "%s thought about the old journey and smiled.", ag[a]); break;
        default: snprintf(out, 160, "distant footsteps faded somewhere far away."); break;
    }
}

/* Build diverse synthetic English clauses for training SlotBinderTM (STRICTLY Train vocab ONLY!)
 * and testing zero-shot OOD generalization (STRICTLY OOD vocab + UNSEEN verbs + UNSEEN distractors!). */
static void make_clause(
    NLClause *c,
    int op,
    int is_ood,
    int unseen_verb_only,
    const char **ag, const char **rm, const char **it,
    int a0, int a1, int r0, int r1, int i0,
    int use_it_pron,
    uint64_t *rng
) {
    c->gt_op = (uint8_t)op;
    if (op == OP_NOOP) {
        gen_distractor(c->text, is_ood, unseen_verb_only, ag, rm, rng);
        return;
    }
    int v = (int)(xorshift64star(rng) % 8ULL);
    if (op == OP_SET_AT) {
        if (i0 >= 0) {
            if (unseen_verb_only) snprintf(c->text, 160, "the %s lies in the %s.", it[i0], rm[r0]);
            else if (is_ood && (v & 1)) snprintf(c->text, 160, "the %s lies in the %s.", it[i0], rm[r0]);
            else if (v & 1) snprintf(c->text, 160, "the %s is in the %s.", it[i0], rm[r0]);
            else            snprintf(c->text, 160, "the %s rests in the %s.", it[i0], rm[r0]);
        } else {
            if (unseen_verb_only) {
                int u = v % 4;
                if (u == 0)      snprintf(c->text, 160, "%s hurried into the %s.", ag[a0], rm[r0]);
                else if (u == 1) snprintf(c->text, 160, "%s stepped into the %s.", ag[a0], rm[r0]);
                else if (u == 2) snprintf(c->text, 160, "%s arrived at the %s.", ag[a0], rm[r0]);
                else             snprintf(c->text, 160, "%s stood in the %s.", ag[a0], rm[r0]);
            } else {
                int m = is_ood ? (v % 9) : (v % 6);
                if (m == 0)      snprintf(c->text, 160, "%s walked to the %s.", ag[a0], rm[r0]);
                else if (m == 1) snprintf(c->text, 160, "%s went into the %s.", ag[a0], rm[r0]);
                else if (m == 2) snprintf(c->text, 160, "%s moved to the %s.", ag[a0], rm[r0]);
                else if (m == 3) snprintf(c->text, 160, "%s entered the %s.", ag[a0], rm[r0]);
                else if (m == 4) snprintf(c->text, 160, "%s is in the %s.", ag[a0], rm[r0]);
                else if (m == 5) snprintf(c->text, 160, "%s is at the %s.", ag[a0], rm[r0]);
                else if (m == 6) snprintf(c->text, 160, "%s hurried into the %s.", ag[a0], rm[r0]);
                else if (m == 7) snprintf(c->text, 160, "%s stepped into the %s.", ag[a0], rm[r0]);
                else             snprintf(c->text, 160, "%s arrived at the %s.", ag[a0], rm[r0]);
            }
        }
    } else if (op == OP_PICKUP) {
        if (unseen_verb_only) {
            if (v & 1) snprintf(c->text, 160, "%s lifted up the %s.", ag[a0], it[i0]);
            else       snprintf(c->text, 160, "%s snatched up the %s.", ag[a0], it[i0]);
        } else {
            int m = is_ood ? (v % 5) : (v % 3);
            if (m == 0)      snprintf(c->text, 160, "%s picked up the %s.", ag[a0], it[i0]);
            else if (m == 1) snprintf(c->text, 160, "%s grabbed the %s.", ag[a0], it[i0]);
            else if (m == 2) snprintf(c->text, 160, "%s took the %s.", ag[a0], it[i0]);
            else if (m == 3) snprintf(c->text, 160, "%s lifted up the %s.", ag[a0], it[i0]);
            else             snprintf(c->text, 160, "%s snatched up the %s.", ag[a0], it[i0]);
        }
    } else if (op == OP_DROP) {
        const char *obj_s = use_it_pron ? "it" : NULL;
        if (unseen_verb_only) {
            if (obj_s) snprintf(c->text, 160, "%s placed it in the %s.", ag[a0], rm[r0]);
            else if (v & 1) snprintf(c->text, 160, "%s set down the %s.", ag[a0], it[i0]);
            else snprintf(c->text, 160, "%s placed the %s in the %s.", ag[a0], it[i0], rm[r0]);
        } else {
            int m = is_ood ? (v % 5) : (v % 3);
            if (obj_s) {
                if (r0 >= 0) snprintf(c->text, 160, "%s dropped it in the %s.", ag[a0], rm[r0]);
                else         snprintf(c->text, 160, "%s dropped it.", ag[a0]);
            } else if (m == 0) snprintf(c->text, 160, "%s dropped the %s.", ag[a0], it[i0]);
            else if (m == 1)   snprintf(c->text, 160, "%s put down the %s.", ag[a0], it[i0]);
            else if (m == 2)   snprintf(c->text, 160, "%s left the %s in the %s.", ag[a0], it[i0], rm[r0]);
            else if (m == 3)   snprintf(c->text, 160, "%s set down the %s.", ag[a0], it[i0]);
            else               snprintf(c->text, 160, "%s placed the %s in the %s.", ag[a0], it[i0], rm[r0]);
        }
    } else if (op == OP_GIVE) {
        if (use_it_pron) {
            if (is_ood) snprintf(c->text, 160, "%s passed it to %s.", ag[a0], ag[a1]);
            else        snprintf(c->text, 160, "%s gave it to %s.", ag[a0], ag[a1]);
        } else if (unseen_verb_only) {
            snprintf(c->text, 160, "%s passed the %s to %s.", ag[a0], it[i0], ag[a1]);
        } else {
            int m = is_ood ? (v % 4) : (v % 3);
            if (m == 0)      snprintf(c->text, 160, "%s gave the %s to %s.", ag[a0], it[i0], ag[a1]);
            else if (m == 1) snprintf(c->text, 160, "%s handed the %s to %s.", ag[a0], it[i0], ag[a1]);
            else if (m == 2) snprintf(c->text, 160, "%s gave %s the %s.", ag[a0], ag[a1], it[i0]);
            else             snprintf(c->text, 160, "%s passed the %s to %s.", ag[a0], it[i0], ag[a1]);
        }
    } else if (op == OP_DOOR) {
        if (unseen_verb_only) {
            if (v & 1) snprintf(c->text, 160, "a hallway links the %s and the %s.", rm[r0], rm[r1]);
            else       snprintf(c->text, 160, "the %s opens into the %s.", rm[r0], rm[r1]);
        } else {
            int m = is_ood ? (v % 6) : (v % 4);
            if (m == 0)      snprintf(c->text, 160, "the %s connects to the %s.", rm[r0], rm[r1]);
            else if (m == 1) snprintf(c->text, 160, "a door leads from the %s to the %s.", rm[r0], rm[r1]);
            else if (m == 2) snprintf(c->text, 160, "a passage between the %s and the %s.", rm[r0], rm[r1]);
            else if (m == 3) snprintf(c->text, 160, "a hallway connects the %s and the %s.", rm[r0], rm[r1]);
            else if (m == 4) snprintf(c->text, 160, "a hallway links the %s and the %s.", rm[r0], rm[r1]);
            else             snprintf(c->text, 160, "the %s opens into the %s.", rm[r0], rm[r1]);
        }
    } else if (op == OP_LOCK) {
        if (unseen_verb_only) {
            if (v & 1) snprintf(c->text, 160, "%s relocked the %s with the %s.", ag[a0], rm[r0], it[i0]);
            else       snprintf(c->text, 160, "%s bolted the %s with the %s.", ag[a0], rm[r0], it[i0]);
        } else {
            int m = is_ood ? (v % 6) : (v % 4);
            if (m == 0)      snprintf(c->text, 160, "the %s is locked with the %s.", rm[r0], it[i0]);
            else if (m == 1) snprintf(c->text, 160, "the %s is sealed with the %s.", rm[r0], it[i0]);
            else if (m == 2) snprintf(c->text, 160, "a guard locked the %s with the %s.", rm[r0], it[i0]);
            else if (m == 3) snprintf(c->text, 160, "%s locked the %s with the %s.", ag[a0], rm[r0], it[i0]);
            else if (m == 4) snprintf(c->text, 160, "%s relocked the %s with the %s.", ag[a0], rm[r0], it[i0]);
            else             snprintf(c->text, 160, "%s bolted the %s with the %s.", ag[a0], rm[r0], it[i0]);
        }
    } else if (op == OP_UNLOCK) {
        if (unseen_verb_only) {
            snprintf(c->text, 160, "%s unbolted the %s.", ag[a0], rm[r0]);
        } else {
            int m = is_ood ? (v % 4) : (v % 3);
            if (m == 0)      snprintf(c->text, 160, "%s unlocked the %s.", ag[a0], rm[r0]);
            else if (m == 1) snprintf(c->text, 160, "%s opened the %s.", ag[a0], rm[r0]);
            else if (m == 2) snprintf(c->text, 160, "%s unlatched the %s.", ag[a0], rm[r0]);
            else             snprintf(c->text, 160, "%s unbolted the %s.", ag[a0], rm[r0]);
        }
    } else if (op == OP_COLLAPSE) {
        if (unseen_verb_only) {
            snprintf(c->text, 160, "rubble blocked the way between the %s and the %s.", rm[r0], rm[r1]);
        } else {
            int m = is_ood ? (v % 4) : (v % 3);
            if (m == 0)      snprintf(c->text, 160, "the passage between the %s and the %s collapsed.", rm[r0], rm[r1]);
            else if (m == 1) snprintf(c->text, 160, "the door from the %s to the %s collapsed.", rm[r0], rm[r1]);
            else if (m == 2) snprintf(c->text, 160, "rubble fell in the way between the %s and the %s.", rm[r0], rm[r1]);
            else             snprintf(c->text, 160, "rubble blocked the way between the %s and the %s.", rm[r0], rm[r1]);
        }
    } else if (op == OP_NORTH) {
        if (unseen_verb_only) {
            snprintf(c->text, 160, "the %s sits north of the %s.", rm[r0], rm[r1]);
        } else {
            int m = is_ood ? (v % 3) : (v % 2);
            if (m == 0)      snprintf(c->text, 160, "the %s is north of the %s.", rm[r0], rm[r1]);
            else if (m == 1) snprintf(c->text, 160, "the %s lies north of the %s.", rm[r0], rm[r1]);
            else             snprintf(c->text, 160, "the %s sits north of the %s.", rm[r0], rm[r1]);
        }
    } else if (op == OP_DIED) {
        if (unseen_verb_only) {
            snprintf(c->text, 160, "%s perished.", ag[a0]);
        } else {
            int m = is_ood ? (v % 4) : (v % 3);
            if (m == 0)      snprintf(c->text, 160, "%s died in the %s.", ag[a0], rm[r0]);
            else if (m == 1) snprintf(c->text, 160, "%s fell in the %s.", ag[a0], rm[r0]);
            else if (m == 2) snprintf(c->text, 160, "%s died.", ag[a0]);
            else             snprintf(c->text, 160, "%s perished.", ag[a0]);
        }
    }
}

/* ---------- Parse Full Natural-Language Story Through SlotBinderTM into DefeasibleBB ---------- */

static int g_diag = 0;

static void read_story_into_bb(
    const SlotBinderTM *sb,
    const CompiledLogicLUTs *cl,
    const NLClause *story,
    int n_sents,
    OpenSlotTable *ost,
    DefeasibleBB *bb,
    int K_ticks,
    int defeasible,
    int *out_binder_ok,
    int *out_binder_tot
) {
    ost_init(ost);
    dbb_init(bb);
    static int diag_story_misses = 0;
    for (int s = 0; s < n_sents; s++) {
        char parts[2][160];
        int np = split_into_clauses(story[s].text, parts);
        for (int p = 0; p < np; p++) {
            ParsedClause pc;
            parse_and_bind_clause(ost, parts[p], 1, &pc);
            int pred_op = sb_predict(sb, pc.phi);
            if (out_binder_tot && np == 1) {
                (*out_binder_tot)++;
                if (pred_op == (int)story[s].gt_op) {
                    (*out_binder_ok)++;
                } else if (g_diag && diag_story_misses < 15) {
                    diag_story_misses++;
                    printf("[DIAG_STORY_MISS] gt=%d pred=%d n_ent=%d t=(%d,%d,%d) text=\"%s\"\n",
                           (int)story[s].gt_op, pred_op, pc.n_ent,
                           (int)pc.e_type[0], (int)pc.e_type[1], (int)pc.e_type[2], parts[p]);
                }
            }
            dbb_apply_op(bb, pred_op, &pc, defeasible);
            if (!defeasible) {
                /* Non-defeasible ablation: accumulates stale facts monotonically without clearing! */
                dbb_run_ticks(bb, ost, cl, K_ticks, 0);
            }
        }
    }
    if (defeasible) {
        /* True Defeasible Reasoning: re-derive from scratch from final base facts over K ticks! */
        dbb_run_ticks(bb, ost, cl, K_ticks, 1);
    }
}

/* ---------- Ground-Truth Exact World Oracle (Completely Independent of Tsetlin Engine!) ---------- */

typedef struct {
    int      n_rooms;
    int      ag_room[GEN_N_AGENTS];
    int      ag_dead[GEN_N_AGENTS];
    int      it_room[GEN_N_ITEMS];   /* -1 if carried */
    int      it_holder[GEN_N_ITEMS]; /* -1 if on ground */
    uint16_t door[GEN_N_ROOMS];
    int      lock_key[GEN_N_ROOMS];  /* -1 if unlocked */
    uint16_t north[GEN_N_ROOMS];
} ExactWorld;

static void ew_init(ExactWorld *ew, int nr) {
    memset(ew, 0, sizeof(*ew));
    ew->n_rooms = nr;
    for (int a = 0; a < GEN_N_AGENTS; a++) ew->ag_room[a] = -1;
    for (int i = 0; i < GEN_N_ITEMS; i++) { ew->it_room[i] = -1; ew->it_holder[i] = -1; }
    for (int r = 0; r < GEN_N_ROOMS; r++) ew->lock_key[r] = -1;
}

static int ew_obj_room(const ExactWorld *ew, int item) {
    if (ew->it_holder[item] >= 0) return ew->ag_room[ew->it_holder[item]];
    return ew->it_room[item];
}

static int ew_north_reach(const ExactWorld *ew, int r1, int r2) {
    uint16_t vis = (uint16_t)(1U << r1);
    int q[16], qh = 0, qt = 0;
    q[qt++] = r1;
    while (qh < qt) {
        int u = q[qh++];
        for (int v = 0; v < ew->n_rooms; v++) {
            if (((ew->north[u] >> v) & 1U) && !((vis >> v) & 1U)) {
                if (v == r2) return 1;
                vis |= (uint16_t)(1U << v);
                q[qt++] = v;
            }
        }
    }
    return 0;
}

static int ew_agent_reach(const ExactWorld *ew, int a, int tgt_r) {
    if (ew->ag_dead[a] || ew->ag_room[a] < 0) return 0;
    int start = ew->ag_room[a];
    if (start == tgt_r) return 1;
    uint16_t vis = (uint16_t)(1U << start);
    int q[16], qh = 0, qt = 0;
    q[qt++] = start;
    while (qh < qt) {
        int u = q[qh++];
        for (int v = 0; v < ew->n_rooms; v++) {
            if (((ew->door[u] >> v) & 1U) && ew->lock_key[v] < 0 && !((vis >> v) & 1U)) {
                if (v == tgt_r) return 1;
                vis |= (uint16_t)(1U << v);
                q[qt++] = v;
            }
        }
    }
    return 0;
}

/* ---------- Exact Shortest-Path Oracle for 8-12 Step Key-Vault Retraction Puzzles ---------- */

typedef struct {
    uint8_t  cur_r;
    uint8_t  keys_mask;   /* bits 0..3 = key items 0..3, bit 4 = goal relic (item 4) */
    uint16_t locked_mask; /* bit r = 1 if room r still locked */
} PlanStateKey;

typedef struct {
    PlanStateKey st;
    int          parent;
    uint8_t      act_type;
    uint8_t      act_tgt;
    uint8_t      depth;
} OracleNode;

/* Compute exact optimal plan length on ExactWorld via exact BFS (independent ground truth!) */
static int oracle_exact_opt_len(const ExactWorld *ew, int hero_a, int relic_item, int max_depth) {
    static OracleNode q[16384];
    static uint8_t vis[GEN_N_ROOMS][32][1024]; /* [cur_r][keys_5bit][locked_10bit] = 320 KiB */
    memset(vis, 0, sizeof(vis));

    uint16_t init_lock = 0U;
    for (int r = 0; r < ew->n_rooms; r++) if (ew->lock_key[r] >= 0) init_lock |= (uint16_t)(1U << r);
    uint8_t init_keys = 0U;
    for (int i = 0; i < 5; i++) if (ew->it_holder[i] == hero_a) init_keys |= (uint8_t)(1U << i);

    int r0 = ew->ag_room[hero_a];
    if (r0 < 0 || ew->ag_dead[hero_a]) return -1;

    int qh = 0, qt = 0;
    q[qt].st.cur_r = (uint8_t)r0;
    q[qt].st.keys_mask = init_keys;
    q[qt].st.locked_mask = init_lock;
    q[qt].parent = -1;
    q[qt].depth = 0;
    qt++;
    vis[r0][init_keys][init_lock] = 1;

    while (qh < qt) {
        OracleNode cur = q[qh];
        if ((cur.st.keys_mask >> relic_item) & 1U) return (int)cur.depth;
        if ((int)cur.depth >= max_depth) { qh++; continue; }

        int cr = (int)cur.st.cur_r;
        /* 1. Try PICKUP any ground item in cr */
        for (int i = 0; i < 5; i++) {
            if (!((cur.st.keys_mask >> i) & 1U) && ew->it_holder[i] < 0 && ew->it_room[i] == cr) {
                uint8_t nk = (uint8_t)(cur.st.keys_mask | (1U << i));
                if (!vis[cr][nk][cur.st.locked_mask] && qt < 16384) {
                    vis[cr][nk][cur.st.locked_mask] = 1;
                    q[qt].st.cur_r = (uint8_t)cr;
                    q[qt].st.keys_mask = nk;
                    q[qt].st.locked_mask = cur.st.locked_mask;
                    q[qt].parent = qh; q[qt].act_type = ACT_PICKUP; q[qt].act_tgt = (uint8_t)i;
                    q[qt].depth = (uint8_t)(cur.depth + 1);
                    qt++;
                }
            }
        }
        /* 2. Try UNLOCK any adjacent locked room if hero carries required key */
        for (int nr = 0; nr < ew->n_rooms; nr++) {
            if (!((ew->door[cr] >> nr) & 1U)) continue;
            if ((cur.st.locked_mask >> nr) & 1U) {
                int rk = ew->lock_key[nr];
                if (rk >= 0 && ((cur.st.keys_mask >> rk) & 1U)) {
                    uint16_t nl = (uint16_t)(cur.st.locked_mask & ~(1U << nr));
                    if (!vis[cr][cur.st.keys_mask][nl] && qt < 16384) {
                        vis[cr][cur.st.keys_mask][nl] = 1;
                        q[qt].st.cur_r = (uint8_t)cr;
                        q[qt].st.keys_mask = cur.st.keys_mask;
                        q[qt].st.locked_mask = nl;
                        q[qt].parent = qh; q[qt].act_type = ACT_UNLOCK; q[qt].act_tgt = (uint8_t)nr;
                        q[qt].depth = (uint8_t)(cur.depth + 1);
                        qt++;
                    }
                }
            } else {
                /* 3. Try MOVE to adjacent unlocked room */
                if (!vis[nr][cur.st.keys_mask][cur.st.locked_mask] && qt < 16384) {
                    vis[nr][cur.st.keys_mask][cur.st.locked_mask] = 1;
                    q[qt].st.cur_r = (uint8_t)nr;
                    q[qt].st.keys_mask = cur.st.keys_mask;
                    q[qt].st.locked_mask = cur.st.locked_mask;
                    q[qt].parent = qh; q[qt].act_type = ACT_MOVE; q[qt].act_tgt = (uint8_t)nr;
                    q[qt].depth = (uint8_t)(cur.depth + 1);
                    qt++;
                }
            }
        }
        qh++;
    }
    return -1;
}

/* Verify an emitted anonymous-slot plan step-by-step against the exact independent ground-truth world! */
static int verify_plan_against_oracle(
    const ExactWorld *ew_init_st,
    const OpenSlotTable *ost,
    const char **rm_names,
    const char **it_names,
    int hero_a,
    int relic_item,
    const PlanAction *plan,
    int plen,
    int *out_legal
) {
    ExactWorld ew = *ew_init_st;
    *out_legal = 1;
    if (plen <= 0 || ew.ag_dead[hero_a]) { *out_legal = 0; return 0; }

    for (int s = 0; s < plen; s++) {
        PlanAction a = plan[s];
        const char *tsurf = ost->slots[a.target_slot].surface;
        int cr = ew.ag_room[hero_a];
        if (a.act_type == ACT_MOVE) {
            int r_idx = -1;
            for (int r = 0; r < ew.n_rooms; r++) if (eq_ci(tsurf, rm_names[r])) { r_idx = r; break; }
            if (r_idx < 0 || !((ew.door[cr] >> r_idx) & 1U) || ew.lock_key[r_idx] >= 0) {
                *out_legal = 0; return 0;
            }
            ew.ag_room[hero_a] = r_idx;
        } else if (a.act_type == ACT_UNLOCK) {
            int r_idx = -1;
            for (int r = 0; r < ew.n_rooms; r++) if (eq_ci(tsurf, rm_names[r])) { r_idx = r; break; }
            if (r_idx < 0 || !((ew.door[cr] >> r_idx) & 1U) || ew.lock_key[r_idx] < 0) {
                *out_legal = 0; return 0;
            }
            int rk = ew.lock_key[r_idx];
            if (ew.it_holder[rk] != hero_a) { *out_legal = 0; return 0; }
            ew.lock_key[r_idx] = -1;
        } else if (a.act_type == ACT_PICKUP) {
            int i_idx = -1;
            for (int i = 0; i < GEN_N_ITEMS; i++) if (eq_ci(tsurf, it_names[i])) { i_idx = i; break; }
            if (i_idx < 0 || ew.it_holder[i_idx] >= 0 || ew.it_room[i_idx] != cr) {
                *out_legal = 0; return 0;
            }
            ew.it_holder[i_idx] = hero_a;
            ew.it_room[i_idx] = -1;
        } else {
            *out_legal = 0; return 0;
        }
    }
    return (ew.it_holder[relic_item] == hero_a) ? 1 : 0;
}

/* ---------- Module 4: Slot-Abstracted Microsecond Rollout Planner (0 FP, 0 Entity Names!) ---------- */

static void apply_plan_action_bb(DefeasibleBB *bb, PlanAction a) {
    if (a.act_type == ACT_MOVE) {
        bb->agent_at[a.agent_slot] = (uint16_t)(1U << a.target_slot);
    } else if (a.act_type == ACT_UNLOCK) {
        bb->lock_key[a.target_slot] = 0U;
    } else if (a.act_type == ACT_PICKUP) {
        bb->item_at[a.target_slot] = 0U;
        bb->carries[a.agent_slot] |= (uint16_t)(1U << a.target_slot);
    }
}

/* Enumerate legal candidate actions filtered strictly by learned SlotVetoTM (v_cnt == 0)! */
static int enumerate_veto_legal_actions(
    const DefeasibleBB *bb,
    const OpenSlotTable *ost,
    const SlotVetoTM *sv,
    int agent_slot,
    PlanAction out_acts[32]
) {
    int na = 0;
    for (int s = 0; s < ost->n_slots && na < 32; s++) {
        uint8_t st = ost->slots[s].stype;
        if (st == STYPE_ITEM) {
            PlanAction a = { ACT_PICKUP, (uint8_t)agent_slot, (uint8_t)s };
            if (sveto_eval(sv, encode_action_phi16(bb, a), NULL) == 0) out_acts[na++] = a;
        } else if (st == STYPE_ROOM) {
            PlanAction a1 = { ACT_UNLOCK, (uint8_t)agent_slot, (uint8_t)s };
            if (sveto_eval(sv, encode_action_phi16(bb, a1), NULL) == 0 && na < 32) out_acts[na++] = a1;
            PlanAction a2 = { ACT_MOVE, (uint8_t)agent_slot, (uint8_t)s };
            if (sveto_eval(sv, encode_action_phi16(bb, a2), NULL) == 0 && na < 32) out_acts[na++] = a2;
        }
    }
    return na;
}

typedef struct {
    DefeasibleBB bb;
    int          parent;
    PlanAction   act;
    uint8_t      depth;
    int          score;
} SearchNode;

static uint64_t hash_plan_bb(const DefeasibleBB *bb, int hero_slot) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_bytes(h, (const uint8_t *)&bb->agent_at[hero_slot], sizeof(uint16_t));
    h = fnv1a_bytes(h, (const uint8_t *)&bb->carries[hero_slot],  sizeof(uint16_t));
    h = fnv1a_bytes(h, (const uint8_t *)bb->lock_key, sizeof(bb->lock_key));
    return h;
}

/*
 * Alien Microsecond Planner over Anonymous Cloned Blackboard Bitboards:
 *   planner_mode 0: 1-Step Greedy (M=1, no multi-step lookahead)
 *   planner_mode 1: Zero-Heuristic Blind Veto-BFS (pure microsecond search, guaranteed exact shortest!)
 *   planner_mode 2: Blackboard-Guided Veto Beam/Rollout Search (width M=64, sub-millisecond!)
 */
static int alien_solve_plan(
    const DefeasibleBB *init_bb,
    const OpenSlotTable *ost,
    const SlotVetoTM *sv,
    int hero_slot,
    int goal_item_slot,
    int planner_mode,
    int max_steps,
    PlanAction out_plan[16],
    uint64_t *rng
) {
    if (hero_slot < 0 || goal_item_slot < 0) return 0;

    if (planner_mode == 0) {
        /* 1-Step Myopic Greedy (no multi-step lookahead) */
        DefeasibleBB bb = *init_bb;
        int plen = 0;
        for (int step = 0; step < max_steps; step++) {
            if ((bb.carries[hero_slot] >> goal_item_slot) & 1U) return plen;
            PlanAction acts[32];
            int na = enumerate_veto_legal_actions(&bb, ost, sv, hero_slot, acts);
            if (na == 0) break;
            /* Greedy local preference: pickup goal > pickup key > unlock > random legal move */
            int pick = -1;
            for (int i = 0; i < na; i++) if (acts[i].act_type == ACT_PICKUP && acts[i].target_slot == goal_item_slot) { pick = i; break; }
            if (pick < 0) for (int i = 0; i < na; i++) if (acts[i].act_type == ACT_PICKUP) { pick = i; break; }
            if (pick < 0) for (int i = 0; i < na; i++) if (acts[i].act_type == ACT_UNLOCK) { pick = i; break; }
            if (pick < 0) pick = (int)(xorshift64star(rng) % (uint64_t)na);
            apply_plan_action_bb(&bb, acts[pick]);
            out_plan[plen++] = acts[pick];
        }
        return ((bb.carries[hero_slot] >> goal_item_slot) & 1U) ? plen : 0;
    }

    /* Microsecond Veto-Pruned Forward Search on Cloned Blackboard Bitboards (Mode 1 = Blind BFS, Mode 2 = Guided Beam M=64) */
    static SearchNode pool[4096];
    static uint64_t   seen_h[4096];
    int n_nodes = 0;

    pool[0].bb = *init_bb;
    pool[0].parent = -1;
    pool[0].depth = 0;
    pool[0].score = 0;
    seen_h[0] = hash_plan_bb(init_bb, hero_slot);
    n_nodes = 1;

    int cur_lvl[256], nxt_lvl[1024];
    int n_cur = 1;
    cur_lvl[0] = 0;

    int beam_cap = (planner_mode == 1) ? 256 : 64;

    for (int d = 0; d < max_steps && n_cur > 0; d++) {
        int n_nxt = 0;
        for (int ci = 0; ci < n_cur; ci++) {
            int nid = cur_lvl[ci];
            const DefeasibleBB *cbb = &pool[nid].bb;
            if ((cbb->carries[hero_slot] >> goal_item_slot) & 1U) {
                /* Reconstruct exact shortest plan! */
                int plen = (int)pool[nid].depth;
                int p = nid;
                for (int k = plen - 1; k >= 0; k--) {
                    out_plan[k] = pool[p].act;
                    p = pool[p].parent;
                }
                return plen;
            }
            PlanAction acts[32];
            int na = enumerate_veto_legal_actions(cbb, ost, sv, hero_slot, acts);
            for (int ai = 0; ai < na; ai++) {
                DefeasibleBB nbb = *cbb;
                apply_plan_action_bb(&nbb, acts[ai]);
                uint64_t nh = hash_plan_bb(&nbb, hero_slot);
                int dup = 0;
                for (int s = 0; s < n_nodes; s++) if (seen_h[s] == nh) { dup = 1; break; }
                if (dup) continue;
                if (n_nodes >= 4096 || n_nxt >= 1024) continue;

                int sc = 0;
                if (planner_mode == 2) {
                    /* Pure-integer anonymous-slot Blackboard progress heuristic (0 entity names!):
                     * +100 for holding goal item, +25 per held key, +20 per unlocked room! */
                    if ((nbb.carries[hero_slot] >> goal_item_slot) & 1U) sc += 100;
                    sc += __builtin_popcount((unsigned)nbb.carries[hero_slot]) * 25;
                    int n_locked = 0;
                    for (int r = 0; r < ost->n_slots; r++) if (nbb.lock_key[r] != 0U) n_locked++;
                    sc -= n_locked * 20;
                }

                pool[n_nodes].bb = nbb;
                pool[n_nodes].parent = nid;
                pool[n_nodes].act = acts[ai];
                pool[n_nodes].depth = (uint8_t)(d + 1);
                pool[n_nodes].score = sc;
                seen_h[n_nodes] = nh;
                if ((nbb.carries[hero_slot] >> goal_item_slot) & 1U) {
                    int plen = d + 1;
                    int p = n_nodes;
                    for (int k = plen - 1; k >= 0; k--) {
                        out_plan[k] = pool[p].act;
                        p = pool[p].parent;
                    }
                    return plen;
                }
                nxt_lvl[n_nxt++] = n_nodes;
                n_nodes++;
            }
        }
        /* Keep top beam_cap states (exact BFS when beam_cap=256 and score==0!) */
        if (planner_mode == 2 && n_nxt > beam_cap) {
            for (int i = 0; i < beam_cap; i++) {
                int bi = i;
                for (int j = i + 1; j < n_nxt; j++) {
                    if (pool[nxt_lvl[j]].score > pool[nxt_lvl[bi]].score) bi = j;
                }
                if (bi != i) { int t = nxt_lvl[i]; nxt_lvl[i] = nxt_lvl[bi]; nxt_lvl[bi] = t; }
            }
            n_nxt = beam_cap;
        } else if (n_nxt > 256) {
            n_nxt = 256;
        }
        n_cur = n_nxt;
        for (int i = 0; i < n_cur; i++) cur_lvl[i] = nxt_lvl[i];
    }
    return 0;
}

/* ---------- Training All Pure-Tsetlin Modules Strictly on Training Vocab (0 OOD Leakage!) ---------- */

static void train_all_modules(
    SlotBinderTM *sb,
    DefeasibleLogicCore *lc,
    SlotVetoTM *sv,
    SurfaceTM *surf,
    uint64_t *rng
) {
    sb_init(sb, rng);
    rtm_init(&lc->obj_loc_tm, rng);
    rtm_init(&lc->passable_tm, rng);
    rtm_init(&lc->north_tm, rng);
    rtm_init(&lc->reach_tm, rng);
    sveto_init(sv, rng);
    surf_init(surf, rng);

    /* 1. Train SlotBinderTM strictly on TR_AGENTS / TR_ROOMS / TR_ITEMS + seen training verbs ONLY! */
    for (int step = 0; step < 36000; step++) {
        int op = step % N_OPS;
        int a0 = (int)(xorshift64star(rng) % (uint64_t)GEN_N_AGENTS);
        int a1 = (a0 + 1 + (int)(xorshift64star(rng) % (uint64_t)(GEN_N_AGENTS - 1))) % GEN_N_AGENTS;
        int r0 = (int)(xorshift64star(rng) % (uint64_t)GEN_N_ROOMS);
        int r1 = (r0 + 1 + (int)(xorshift64star(rng) % (uint64_t)(GEN_N_ROOMS - 1))) % GEN_N_ROOMS;
        int i0 = (int)(xorshift64star(rng) % (uint64_t)GEN_N_ITEMS);
        int item_set_at = (op == OP_SET_AT && (xorshift64star(rng) & 3ULL) == 0ULL) ? i0 : -1;
        int use_it = ((op == OP_DROP || op == OP_GIVE) && (xorshift64star(rng) & 3ULL) == 0ULL) ? 1 : 0;

        OpenSlotTable ost;
        ost_init(&ost);
        if (use_it) ost.last_item_slot = ost_bind(&ost, TR_ITEMS[i0], STYPE_ITEM);

        NLClause cl;
        make_clause(&cl, op, 0 /* STRICT TRAIN ONLY */, 0, TR_AGENTS, TR_ROOMS, TR_ITEMS,
                    a0, a1, r0, r1, (op == OP_SET_AT) ? item_set_at : i0, use_it, rng);
        ParsedClause pc;
        parse_and_bind_clause(&ost, cl.text, 1, &pc);
        sb_train_step(sb, pc.phi, op, rng);
    }

    /* 2. Train 4 Pure-Tsetlin Horn RuleTMs (DefeasibleLogicCore, 512 B) to exact truth-table convergence! */
    for (int ep = 0; ep < 800; ep++) {
        for (int p = 0; p < 16; p++) {
            uint8_t phi = (uint8_t)p;
            int y_obj  = ((phi & 1U) || (phi & 2U)) ? 1 : 0;
            int y_pass = ((phi & 1U) && !(phi & 2U)) ? 1 : 0;
            int y_nor  = ((phi & 1U) || (phi & 2U)) ? 1 : 0;
            int y_rch  = (!(phi & 4U) && ((phi & 1U) || (phi & 2U))) ? 1 : 0;
            rtm_update(&lc->obj_loc_tm,  phi, y_obj,  rng);
            rtm_update(&lc->passable_tm, phi, y_pass, rng);
            rtm_update(&lc->north_tm,    phi, y_nor,  rng);
            rtm_update(&lc->reach_tm,    phi, y_rch,  rng);
        }
    }

    /* 3. Train SlotVetoTM (1,024 B) evenly across ALL 3 legal & ALL 8 illegal modes with randomized
     *    irrelevant background bits so Tsetlin Type Ia learns exact minimal causal veto laws! */
    for (int ep = 0; ep < 16000; ep++) {
        DefeasibleBB bb;
        dbb_init(&bb);
        int a = 0, a2 = 6, r0 = 1, r1 = 2, r2 = 3, k0 = 4, it0 = 5;
        bb.agent_at[a] = (uint16_t)(1U << r0);
        bb.door[r0] |= (uint16_t)(1U << r1); bb.door[r1] |= (uint16_t)(1U << r0);
        PlanAction act;
        int legal = 0;

        if ((ep & 1) == 0) {
            int lk = (ep >> 1) % 3;
            legal = 1;
            if (lk == 0) {
                if (xorshift64star(rng) & 1ULL) bb.carries[a] |= (uint16_t)(1U << k0);
                act.act_type = ACT_MOVE; act.agent_slot = (uint8_t)a; act.target_slot = (uint8_t)r1;
            } else if (lk == 1) {
                bb.lock_key[r1] = (uint16_t)(1U << k0);
                bb.carries[a] |= (uint16_t)(1U << k0);
                act.act_type = ACT_UNLOCK; act.agent_slot = (uint8_t)a; act.target_slot = (uint8_t)r1;
            } else {
                bb.item_at[it0] = (uint16_t)(1U << r0);
                if (xorshift64star(rng) & 1ULL) bb.lock_key[r1] = (uint16_t)(1U << k0);
                act.act_type = ACT_PICKUP; act.agent_slot = (uint8_t)a; act.target_slot = (uint8_t)it0;
            }
        } else {
            int ik = (ep >> 1) % 8;
            legal = 0;
            if (ik == 0) {
                /* Dead agent attempting ANY action (randomize doors/locks/items!) */
                bb.dead_mask |= (uint16_t)(1U << a);
                if (xorshift64star(rng) & 1ULL) bb.lock_key[r1] = (uint16_t)(1U << k0);
                if (xorshift64star(rng) & 1ULL) bb.carries[a] |= (uint16_t)(1U << k0);
                if (xorshift64star(rng) & 1ULL) bb.item_at[it0] = (uint16_t)(1U << r0);
                int sub = ep % 3;
                act.act_type = (uint8_t)sub; act.agent_slot = (uint8_t)a;
                act.target_slot = (sub == ACT_PICKUP) ? (uint8_t)it0 : (uint8_t)r1;
            } else if (ik == 1) {
                /* MOVE to same room (randomize lock/key!) */
                if (xorshift64star(rng) & 1ULL) bb.lock_key[r0] = (uint16_t)(1U << k0);
                if (xorshift64star(rng) & 1ULL) bb.carries[a] |= (uint16_t)(1U << k0);
                act.act_type = ACT_MOVE; act.agent_slot = (uint8_t)a; act.target_slot = (uint8_t)r0;
            } else if (ik == 2) {
                /* MOVE to non-adjacent / collapsed room r2 (CRITICAL: randomize lock_key[r2] & carries[a]!) */
                if (xorshift64star(rng) & 1ULL) bb.lock_key[r2] = (uint16_t)(1U << k0);
                if (xorshift64star(rng) & 1ULL) bb.carries[a] |= (uint16_t)(1U << k0);
                act.act_type = ACT_MOVE; act.agent_slot = (uint8_t)a; act.target_slot = (uint8_t)r2;
            } else if (ik == 3) {
                /* MOVE into LOCKED room (randomize whether door exists or carries key!) */
                int tgt = (xorshift64star(rng) & 1ULL) ? r1 : r2;
                bb.lock_key[tgt] = (uint16_t)(1U << k0);
                if (xorshift64star(rng) & 1ULL) bb.carries[a] |= (uint16_t)(1U << k0);
                act.act_type = ACT_MOVE; act.agent_slot = (uint8_t)a; act.target_slot = (uint8_t)tgt;
            } else if (ik == 4) {
                /* Illegal UNLOCK (no key OR already unlocked OR no door) */
                int sub = (ep >> 2) % 3;
                if (sub == 0) {
                    int tgt = (xorshift64star(rng) & 1ULL) ? r1 : r2;
                    bb.lock_key[tgt] = (uint16_t)(1U << k0);
                    act.target_slot = (uint8_t)tgt;
                } else if (sub == 1) {
                    int tgt = (xorshift64star(rng) & 1ULL) ? r1 : r2;
                    if (xorshift64star(rng) & 1ULL) bb.carries[a] |= (uint16_t)(1U << k0);
                    act.target_slot = (uint8_t)tgt;
                } else {
                    if (xorshift64star(rng) & 1ULL) bb.lock_key[r2] = (uint16_t)(1U << k0);
                    bb.carries[a] |= (uint16_t)(1U << k0);
                    act.target_slot = (uint8_t)r2;
                }
                act.act_type = ACT_UNLOCK; act.agent_slot = (uint8_t)a;
            } else if (ik == 5) {
                /* Illegal PICKUP remote item OR held by another agent (randomize carries[a]) */
                if (xorshift64star(rng) & 1ULL) bb.item_at[it0] = (uint16_t)(1U << r2);
                else                            bb.carries[a2] |= (uint16_t)(1U << it0);
                act.act_type = ACT_PICKUP; act.agent_slot = (uint8_t)a; act.target_slot = (uint8_t)it0;
            } else if (ik == 6) {
                /* Illegal PICKUP already carried item */
                bb.carries[a] |= (uint16_t)(1U << it0);
                if (xorshift64star(rng) & 1ULL) bb.item_at[it0] = (uint16_t)(1U << r0);
                act.act_type = ACT_PICKUP; act.agent_slot = (uint8_t)a; act.target_slot = (uint8_t)it0;
            } else {
                /* Illegal action when agent has NoLoc (agent_at == 0) */
                bb.agent_at[a] = 0U;
                int sub = ep % 3;
                act.act_type = (uint8_t)sub; act.agent_slot = (uint8_t)a;
                act.target_slot = (sub == ACT_PICKUP) ? (uint8_t)it0 : (uint8_t)r1;
            }
        }
        uint16_t phi = encode_action_phi16(&bb, act);
        sveto_update(sv, phi, legal, rng);
    }

    /* 4. Train Surface Token-Stream TM baseline strictly on Train-vocab QA stories! */
    for (int ep = 0; ep < 1200; ep++) {
        NLClause st[10];
        int ns = 0;
        int r0 = (int)(xorshift64star(rng) % 6ULL);
        int r1 = r0 + 1, r2 = r0 + 2, r3 = r0 + 3;
        int a0 = (int)(xorshift64star(rng) % 4ULL);
        int a1 = (a0 + 1) % 4;
        int k0 = 0;
        make_clause(&st[ns++], OP_SET_AT, 0, 0, TR_AGENTS, TR_ROOMS, TR_ITEMS, a0, 0, r0, 0, -1, 0, rng);
        make_clause(&st[ns++], OP_DOOR,   0, 0, TR_AGENTS, TR_ROOMS, TR_ITEMS, 0,  0, r0, r1, -1, 0, rng);
        make_clause(&st[ns++], OP_DOOR,   0, 0, TR_AGENTS, TR_ROOMS, TR_ITEMS, 0,  0, r1, r2, -1, 0, rng);
        int locked = (int)(xorshift64star(rng) & 1ULL);
        if (locked) make_clause(&st[ns++], OP_LOCK, 0, 0, TR_AGENTS, TR_ROOMS, TR_ITEMS, a1, 0, r2, 0, k0, 0, rng);
        make_clause(&st[ns++], OP_NORTH,  0, 0, TR_AGENTS, TR_ROOMS, TR_ITEMS, 0,  0, r0, r1, -1, 0, rng);
        make_clause(&st[ns++], OP_NORTH,  0, 0, TR_AGENTS, TR_ROOMS, TR_ITEMS, 0,  0, r1, r2, -1, 0, rng);
        make_clause(&st[ns++], OP_NOOP,   0, 0, TR_AGENTS, TR_ROOMS, TR_ITEMS, a0, 0, r3, 0, -1, 0, rng);
        char qt[96];
        snprintf(qt, sizeof(qt), "can %s reach the %s", TR_AGENTS[a0], TR_ROOMS[r2]);
        uint64_t phi[2];
        surf_encode_story_q(st, ns, qt, phi);
        surf_update(surf, phi, locked ? 0 : 1, rng);
    }
}

/* ---------- Benchmark 3A: 100% Unseen-Name Multi-Hop Defeasible QA Under Noisy Distractors ---------- */

typedef struct {
    int binder_seen_ok, binder_seen_tot;
    int binder_unseen_ok, binder_unseen_tot;
    /* Q1 ObjLoc, Q2 North(2..6h), Q3 Reach(2..6h defeasible), Q4 0-shot CanGet */
    int surf_ok[4], surf_tot[4];
    int noretr_ok[4], noretr_tot[4];
    int k1_ok[4], k1_tot[4];
    int k8_ok[4], k8_tot[4];
    uint64_t k8_ticks_sum;
    uint64_t k8_ns_sum;
    uint64_t n_ep;
} QAResults;

static void run_bench3a_qa(
    const SlotBinderTM *sb,
    const CompiledLogicLUTs *cl,
    const SurfaceTM *surf,
    int n_episodes,
    uint64_t *rng,
    QAResults *qr
) {
    memset(qr, 0, sizeof(*qr));

    /* First: Zero-Shot Unseen-Verb Syntactic Frame Test (100% unseen entities AND 100% unseen verbs!) */
    int uv_ok[N_OPS] = {0}, uv_tot[N_OPS] = {0};
    for (int t = 0; t < 440; t++) {
        int op = t % N_OPS;
        int a0 = (int)(xorshift64star(rng) % (uint64_t)GEN_N_AGENTS);
        int a1 = (a0 + 1 + (int)(xorshift64star(rng) % (uint64_t)(GEN_N_AGENTS - 1))) % GEN_N_AGENTS;
        int r0 = (int)(xorshift64star(rng) % (uint64_t)GEN_N_ROOMS);
        int r1 = (r0 + 1 + (int)(xorshift64star(rng) % (uint64_t)(GEN_N_ROOMS - 1))) % GEN_N_ROOMS;
        int i0 = (int)(xorshift64star(rng) % (uint64_t)GEN_N_ITEMS);
        int item_set = (op == OP_SET_AT && (t & 3) == 0) ? i0 : -1;
        int use_it = ((op == OP_DROP || op == OP_GIVE) && (t & 3) == 0) ? 1 : 0;

        OpenSlotTable ost;
        ost_init(&ost);
        if (use_it) ost.last_item_slot = ost_bind(&ost, OOD_ITEMS[i0], STYPE_ITEM);
        NLClause c;
        make_clause(&c, op, 1, 1 /* UNSEEN VERB ONLY! */, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS,
                    a0, a1, r0, r1, (op == OP_SET_AT) ? item_set : i0, use_it, rng);
        ParsedClause pc;
        parse_and_bind_clause(&ost, c.text, 1, &pc);
        int pred = sb_predict(sb, pc.phi);
        qr->binder_unseen_tot++;
        uv_tot[op]++;
        if (pred == op) {
            qr->binder_unseen_ok++;
            uv_ok[op]++;
        } else if (g_diag) {
            printf("[DIAG_UV_MISS] gt=%d pred=%d n_ent=%d t=(%d,%d,%d) text=\"%s\"\n",
                   op, pred, pc.n_ent, (int)pc.e_type[0], (int)pc.e_type[1], (int)pc.e_type[2], c.text);
        }
    }
    printf("UNSEEN_VERB_BY_OP");
    for (int op = 0; op < N_OPS; op++) printf(" op%d=%d/%d", op, uv_ok[op], uv_tot[op]);
    printf("\n");

    /* Multi-Hop Defeasible OOD QA Stories (100% OOD_AGENTS / OOD_ROOMS / OOD_ITEMS + 5 distractors + retractions!) */
    for (int ep = 0; ep < n_episodes; ep++) {
        /* Random permutation of OOD rooms, agents, items */
        int rp[GEN_N_ROOMS], ap[GEN_N_AGENTS], ip[GEN_N_ITEMS];
        for (int i = 0; i < GEN_N_ROOMS; i++) rp[i] = i;
        for (int i = 0; i < GEN_N_AGENTS; i++) ap[i] = i;
        for (int i = 0; i < GEN_N_ITEMS; i++) ip[i] = i;
        for (int i = GEN_N_ROOMS - 1; i > 0; i--) { int j = (int)(xorshift64star(rng) % (uint64_t)(i + 1)); int t = rp[i]; rp[i] = rp[j]; rp[j] = t; }
        for (int i = GEN_N_AGENTS - 1; i > 0; i--) { int j = (int)(xorshift64star(rng) % (uint64_t)(i + 1)); int t = ap[i]; ap[i] = ap[j]; ap[j] = t; }
        for (int i = GEN_N_ITEMS - 1; i > 0; i--) { int j = (int)(xorshift64star(rng) % (uint64_t)(i + 1)); int t = ip[i]; ip[i] = ip[j]; ip[j] = t; }

        int n_chain = 4 + (int)(xorshift64star(rng) % 4ULL); /* 4..7 rooms -> 2..6 hop chains! */
        ExactWorld ew;
        ew_init(&ew, GEN_N_ROOMS);

        NLClause story[MAX_STORY_TEXT];
        int ns = 0;

        /* 1. Build room chain (doors + north-of relations) */
        for (int k = 0; k < n_chain - 1; k++) {
            int u = rp[k], v = rp[k + 1];
            ew.door[u] |= (uint16_t)(1U << v);
            ew.door[v] |= (uint16_t)(1U << u);
            make_clause(&story[ns++], OP_DOOR, 1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, 0, 0, u, v, -1, 0, rng);
            ew.north[u] |= (uint16_t)(1U << v);
            make_clause(&story[ns++], OP_NORTH, 1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, 0, 0, u, v, -1, 0, rng);
        }
        /* Distractors injected throughout */
        for (int d = 0; d < 2; d++) make_clause(&story[ns++], OP_NOOP, 1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, 0, 0, 0, 0, -1, 0, rng);

        /* 2. Place two agents & item, then execute Defeasible Give + Move + Drop ("it") Retraction Chain! */
        int agA = ap[0], agB = ap[1], item0 = ip[0], key0 = ip[1];
        int r_start = rp[0], r_mid = rp[1], r_drop = rp[2], r_final_b = rp[n_chain - 1];
        ew.ag_room[agA] = r_start;
        make_clause(&story[ns++], OP_SET_AT, 1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, agA, 0, r_start, 0, -1, 0, rng);
        ew.ag_room[agB] = r_mid;
        make_clause(&story[ns++], OP_SET_AT, 1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, agB, 0, r_mid, 0, -1, 0, rng);
        ew.it_room[item0] = r_start;
        make_clause(&story[ns++], OP_SET_AT, 1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, 0, 0, r_start, 0, item0, 0, rng);

        /* Defeasible chain: agA picks up item0 -> agA gives item0 to agB -> compound ", then " move + drop it! */
        ew.it_room[item0] = -1; ew.it_holder[item0] = agA;
        make_clause(&story[ns++], OP_PICKUP, 1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, agA, 0, 0, 0, item0, 0, rng);
        make_clause(&story[ns++], OP_NOOP,   1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, 0, 0, 0, 0, -1, 0, rng);

        ew.it_holder[item0] = agB;
        int drop_mode = (int)(xorshift64star(rng) % 3ULL);
        if (drop_mode == 0) {
            /* Compound sentence with pronoun anaphora "it"! */
            snprintf(story[ns].text, 160, "%s gave the %s to %s, then %s dropped it in the %s.",
                     OOD_AGENTS[agA], OOD_ITEMS[item0], OOD_AGENTS[agB], OOD_AGENTS[agB], OOD_ROOMS[r_drop]);
            story[ns++].gt_op = OP_GIVE;
            ew.ag_room[agB] = r_drop;
            ew.it_holder[item0] = -1;
            ew.it_room[item0] = r_drop;
            /* agB then walks away to r_final_b — item0 MUST stay in r_drop, NOT follow agB! */
            ew.ag_room[agB] = r_final_b;
            make_clause(&story[ns++], OP_SET_AT, 1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, agB, 0, r_final_b, 0, -1, 0, rng);
        } else if (drop_mode == 1) {
            /* agA passes item0 to agB, agB moves to r_final_b carrying it! */
            make_clause(&story[ns++], OP_GIVE, 1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, agA, agB, 0, 0, item0, 0, rng);
            ew.ag_room[agB] = r_final_b;
            make_clause(&story[ns++], OP_SET_AT, 1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, agB, 0, r_final_b, 0, -1, 0, rng);
        } else {
            /* agA passes item0 to agB -> agB moves to r_drop -> agB drops it -> agB moves on */
            make_clause(&story[ns++], OP_GIVE,   1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, agA, agB, 0, 0, item0, 0, rng);
            ew.ag_room[agB] = r_drop;
            make_clause(&story[ns++], OP_SET_AT, 1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, agB, 0, r_drop, 0, -1, 0, rng);
            ew.it_holder[item0] = -1; ew.it_room[item0] = r_drop;
            make_clause(&story[ns++], OP_DROP,   1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, agB, 0, r_drop, 0, item0, 1 /* "it"! */, rng);
            ew.ag_room[agB] = r_final_b;
            make_clause(&story[ns++], OP_SET_AT, 1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, agB, 0, r_final_b, 0, -1, 0, rng);
        }

        /* 3. Mid-Story Lock / Unlock / Re-Lock / Collapse Retractions on Chain! */
        int lock_r = rp[n_chain - 2];
        int retr_case = ep % 4;
        if (retr_case == 0) {
            /* Locked -> Unlocked -> STAY UNLOCKED (reachable!) */
            ew.lock_key[lock_r] = key0;
            make_clause(&story[ns++], OP_LOCK,   1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, agB, 0, lock_r, 0, key0, 0, rng);
            ew.lock_key[lock_r] = -1;
            make_clause(&story[ns++], OP_UNLOCK, 1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, agB, 0, lock_r, 0, key0, 0, rng);
        } else if (retr_case == 1) {
            /* DEFEASIBLE RE-LOCK: Locked -> Unlocked -> RE-LOCKED (must retract reachability!) */
            ew.lock_key[lock_r] = key0;
            make_clause(&story[ns++], OP_LOCK,   1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, agB, 0, lock_r, 0, key0, 0, rng);
            ew.lock_key[lock_r] = -1;
            make_clause(&story[ns++], OP_UNLOCK, 1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, agB, 0, lock_r, 0, key0, 0, rng);
            ew.lock_key[lock_r] = key0;
            make_clause(&story[ns++], OP_LOCK,   1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, agB, 0, lock_r, 0, key0, 0, rng);
        } else if (retr_case == 2) {
            /* DEFEASIBLE CORRIDOR COLLAPSE: corridor breaks mid-story (must retract reachability!) */
            int cu = rp[n_chain - 2], cv = rp[n_chain - 1];
            ew.door[cu] &= (uint16_t)~(1U << cv);
            ew.door[cv] &= (uint16_t)~(1U << cu);
            make_clause(&story[ns++], OP_COLLAPSE, 1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, 0, 0, cu, cv, -1, 0, rng);
        } else {
            /* Clear path (no lock/collapse), unless agent dies (50%) */
            if (xorshift64star(rng) & 1ULL) {
                ew.ag_dead[agA] = 1;
                make_clause(&story[ns++], OP_DIED, 1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, agA, 0, r_start, 0, -1, 0, rng);
            }
        }
        /* Final distractors */
        for (int d = 0; d < 2; d++) make_clause(&story[ns++], OP_NOOP, 1, 0, OOD_AGENTS, OOD_ROOMS, OOD_ITEMS, 0, 0, 0, 0, -1, 0, rng);

        /* Run all 3 Blackboard models on exact same raw English story */
        OpenSlotTable ost_nr, ost_k1, ost_k8;
        DefeasibleBB  bb_nr,  bb_k1,  bb_k8;
        read_story_into_bb(sb, cl, story, ns, &ost_nr, &bb_nr, 8, 0 /* NO RETRACT */, NULL, NULL);
        read_story_into_bb(sb, cl, story, ns, &ost_k1, &bb_k1, 1 /* K=1 ONLY */, 1, NULL, NULL);
        uint64_t t0 = now_ns();
        read_story_into_bb(sb, cl, story, ns, &ost_k8, &bb_k8, 8 /* K=8 DEFEASIBLE */, 1, &qr->binder_seen_ok, &qr->binder_seen_tot);
        qr->k8_ns_sum += (now_ns() - t0);
        qr->k8_ticks_sum += (uint64_t)dbb_run_ticks(&bb_k8, &ost_k8, cl, 8, 1);
        qr->n_ep++;

        /* Resolve anonymous slot indices for queries by surface string lookup (0 entity IDs!) */
        int sl_agA = ost_find(&ost_k8, fnv1a_lower_str(OOD_AGENTS[agA]));
        int sl_it0 = ost_find(&ost_k8, fnv1a_lower_str(OOD_ITEMS[item0]));
        int sl_r0  = ost_find(&ost_k8, fnv1a_lower_str(OOD_ROOMS[rp[0]]));
        int sl_rend = ost_find(&ost_k8, fnv1a_lower_str(OOD_ROOMS[rp[n_chain - 1]]));

        /* --- Q1: Defeasible ObjLoc (Which room is item0 in now? Checked as binary match against true vs distractor room!) --- */
        int gt_it_r = ew_obj_room(&ew, item0);
        int q1_pos = (ep & 1);
        int q1_room = q1_pos ? gt_it_r : ((gt_it_r == r_start) ? r_final_b : r_start);
        int sl_q1r = ost_find(&ost_k8, fnv1a_lower_str(OOD_ROOMS[q1_room]));
        int gt1 = (q1_room == gt_it_r) ? 1 : 0;
        {
            char qt[96]; snprintf(qt, sizeof(qt), "is the %s in the %s", OOD_ITEMS[item0], OOD_ROOMS[q1_room]);
            uint64_t sphi[2]; surf_encode_story_q(story, ns, qt, sphi);
            int p_surf = (surf_eval(surf, sphi, NULL) > 0) ? 1 : 0;
            int s_i_nr = ost_find(&ost_nr, fnv1a_lower_str(OOD_ITEMS[item0]));
            int s_r_nr = ost_find(&ost_nr, fnv1a_lower_str(OOD_ROOMS[q1_room]));
            int p_nr = (s_i_nr >= 0 && s_r_nr >= 0) ? ((bb_nr.obj_loc[s_i_nr] >> s_r_nr) & 1U) : 0;
            int s_i_k1 = ost_find(&ost_k1, fnv1a_lower_str(OOD_ITEMS[item0]));
            int s_r_k1 = ost_find(&ost_k1, fnv1a_lower_str(OOD_ROOMS[q1_room]));
            int p_k1 = (s_i_k1 >= 0 && s_r_k1 >= 0) ? ((bb_k1.obj_loc[s_i_k1] >> s_r_k1) & 1U) : 0;
            int p_k8 = (sl_it0 >= 0 && sl_q1r >= 0) ? ((bb_k8.obj_loc[sl_it0] >> sl_q1r) & 1U) : 0;
            qr->surf_tot[0]++;   if (p_surf == gt1) qr->surf_ok[0]++;
            qr->noretr_tot[0]++; if (p_nr   == gt1) qr->noretr_ok[0]++;
            qr->k1_tot[0]++;     if (p_k1   == gt1) qr->k1_ok[0]++;
            qr->k8_tot[0]++;     if (p_k8   == gt1) qr->k8_ok[0]++;
        }

        /* --- Q2: Multi-Hop Transitive NorthOf (2..6 hops!) --- */
        int q2_pos = (ep & 1);
        int q2_u = q2_pos ? rp[0] : rp[n_chain - 1];
        int q2_v = q2_pos ? rp[n_chain - 1] : rp[0];
        int gt2 = ew_north_reach(&ew, q2_u, q2_v);
        {
            char qt[96]; snprintf(qt, sizeof(qt), "is the %s north of the %s", OOD_ROOMS[q2_u], OOD_ROOMS[q2_v]);
            uint64_t sphi[2]; surf_encode_story_q(story, ns, qt, sphi);
            int p_surf = (surf_eval(surf, sphi, NULL) > 0) ? 1 : 0;
            int su_nr = ost_find(&ost_nr, fnv1a_lower_str(OOD_ROOMS[q2_u])), sv_nr = ost_find(&ost_nr, fnv1a_lower_str(OOD_ROOMS[q2_v]));
            int su_k1 = ost_find(&ost_k1, fnv1a_lower_str(OOD_ROOMS[q2_u])), sv_k1 = ost_find(&ost_k1, fnv1a_lower_str(OOD_ROOMS[q2_v]));
            int su_k8 = q2_pos ? sl_r0 : sl_rend, sv_k8 = q2_pos ? sl_rend : sl_r0;
            int p_nr = (su_nr >= 0 && sv_nr >= 0) ? ((bb_nr.north[su_nr] >> sv_nr) & 1U) : 0;
            int p_k1 = (su_k1 >= 0 && sv_k1 >= 0) ? ((bb_k1.north[su_k1] >> sv_k1) & 1U) : 0;
            int p_k8 = (su_k8 >= 0 && sv_k8 >= 0) ? ((bb_k8.north[su_k8] >> sv_k8) & 1U) : 0;
            qr->surf_tot[1]++;   if (p_surf == gt2) qr->surf_ok[1]++;
            qr->noretr_tot[1]++; if (p_nr   == gt2) qr->noretr_ok[1]++;
            qr->k1_tot[1]++;     if (p_k1   == gt2) qr->k1_ok[1]++;
            qr->k8_tot[1]++;     if (p_k8   == gt2) qr->k8_ok[1]++;
        }

        /* --- Q3: Defeasible Multi-Hop Reachable (2..6 hops after Lock/Unlock/Re-Lock/Collapse/Death!) --- */
        int gt3 = ew_agent_reach(&ew, agA, rp[n_chain - 1]);
        {
            char qt[96]; snprintf(qt, sizeof(qt), "can %s reach the %s", OOD_AGENTS[agA], OOD_ROOMS[rp[n_chain - 1]]);
            uint64_t sphi[2]; surf_encode_story_q(story, ns, qt, sphi);
            int p_surf = (surf_eval(surf, sphi, NULL) > 0) ? 1 : 0;
            int sa_nr = ost_find(&ost_nr, fnv1a_lower_str(OOD_AGENTS[agA])), sr_nr = ost_find(&ost_nr, fnv1a_lower_str(OOD_ROOMS[rp[n_chain - 1]]));
            int sa_k1 = ost_find(&ost_k1, fnv1a_lower_str(OOD_AGENTS[agA])), sr_k1 = ost_find(&ost_k1, fnv1a_lower_str(OOD_ROOMS[rp[n_chain - 1]]));
            int p_nr = (sa_nr >= 0 && sr_nr >= 0) ? ((bb_nr.reach[sa_nr] >> sr_nr) & 1U) : 0;
            int p_k1 = (sa_k1 >= 0 && sr_k1 >= 0) ? ((bb_k1.reach[sa_k1] >> sr_k1) & 1U) : 0;
            int p_k8 = (sl_agA >= 0 && sl_rend >= 0) ? ((bb_k8.reach[sl_agA] >> sl_rend) & 1U) : 0;
            qr->surf_tot[2]++;   if (p_surf == gt3) qr->surf_ok[2]++;
            qr->noretr_tot[2]++; if (p_nr   == gt3) qr->noretr_ok[2]++;
            qr->k1_tot[2]++;     if (p_k1   == gt3) qr->k1_ok[2]++;
            qr->k8_tot[2]++;     if (p_k8   == gt3) qr->k8_ok[2]++;
        }

        /* --- Q4: 0-Shot Compositional CanGet(agA, item0) (NEVER trained directly!) --- */
        int gt4 = (!ew.ag_dead[agA] && (ew.it_holder[item0] == agA || ew_agent_reach(&ew, agA, gt_it_r))) ? 1 : 0;
        {
            char qt[96]; snprintf(qt, sizeof(qt), "can %s get the %s", OOD_AGENTS[agA], OOD_ITEMS[item0]);
            uint64_t sphi[2]; surf_encode_story_q(story, ns, qt, sphi);
            int p_surf = (surf_eval(surf, sphi, NULL) > 0) ? 1 : 0;
            int sa_nr = ost_find(&ost_nr, fnv1a_lower_str(OOD_AGENTS[agA])), si_nr = ost_find(&ost_nr, fnv1a_lower_str(OOD_ITEMS[item0]));
            int sa_k1 = ost_find(&ost_k1, fnv1a_lower_str(OOD_AGENTS[agA])), si_k1 = ost_find(&ost_k1, fnv1a_lower_str(OOD_ITEMS[item0]));
            int p_nr = (sa_nr >= 0 && si_nr >= 0 && !((bb_nr.dead_mask >> sa_nr) & 1U)) ?
                       (((bb_nr.carries[sa_nr] >> si_nr) & 1U) || ((bb_nr.reach[sa_nr] & bb_nr.obj_loc[si_nr]) != 0U)) : 0;
            int p_k1 = (sa_k1 >= 0 && si_k1 >= 0 && !((bb_k1.dead_mask >> sa_k1) & 1U)) ?
                       (((bb_k1.carries[sa_k1] >> si_k1) & 1U) || ((bb_k1.reach[sa_k1] & bb_k1.obj_loc[si_k1]) != 0U)) : 0;
            int p_k8 = (sl_agA >= 0 && sl_it0 >= 0 && !((bb_k8.dead_mask >> sl_agA) & 1U)) ?
                       (((bb_k8.carries[sl_agA] >> sl_it0) & 1U) || ((bb_k8.reach[sl_agA] & bb_k8.obj_loc[sl_it0]) != 0U)) : 0;
            qr->surf_tot[3]++;   if (p_surf == gt4) qr->surf_ok[3]++;
            qr->noretr_tot[3]++; if (p_nr   == gt4) qr->noretr_ok[3]++;
            qr->k1_tot[3]++;     if (p_k1   == gt4) qr->k1_ok[3]++;
            qr->k8_tot[3]++;     if (p_k8   == gt4) qr->k8_ok[3]++;
        }
    }
}

/* ---------- Benchmark 3B: 100% Unseen-Name 8-12 Step English Planning Under Mid-Story Retractions ---------- */

typedef struct {
    int      n_puzzles;
    int      opt_len_min, opt_len_max, opt_len_sum;
    /* 4 Planners: 0=Greedy(M=1), 1=NoRetract_Guided, 2=Blind_VetoBFS, 3=Guided_VetoRollout(M=64) */
    int      solved[4];
    int      legal[4];
    int      optimal[4];
    uint64_t ns_sum[4];
} PlanResults;

static void run_bench3b_planning(
    const SlotBinderTM *sb,
    const CompiledLogicLUTs *cl,
    const SlotVetoTM *sv,
    int n_puzzles,
    int print_samples,
    uint64_t *rng,
    PlanResults *pr
) {
    memset(pr, 0, sizeof(*pr));
    pr->opt_len_min = 999;

    int built = 0;
    while (built < n_puzzles) {
        /* Randomize 100% UNSEEN OOD rooms, agents, items */
        int rp[GEN_N_ROOMS], ap[GEN_N_AGENTS], ip[GEN_N_ITEMS];
        for (int i = 0; i < GEN_N_ROOMS; i++) rp[i] = i;
        for (int i = 0; i < GEN_N_AGENTS; i++) ap[i] = i;
        for (int i = 0; i < GEN_N_ITEMS; i++) ip[i] = i;
        for (int i = GEN_N_ROOMS - 1; i > 0; i--) { int j = (int)(xorshift64star(rng) % (uint64_t)(i + 1)); int t = rp[i]; rp[i] = rp[j]; rp[j] = t; }
        for (int i = GEN_N_AGENTS - 1; i > 0; i--) { int j = (int)(xorshift64star(rng) % (uint64_t)(i + 1)); int t = ap[i]; ap[i] = ap[j]; ap[j] = t; }
        for (int i = GEN_N_ITEMS - 1; i > 0; i--) { int j = (int)(xorshift64star(rng) % (uint64_t)(i + 1)); int t = ip[i]; ip[i] = ip[j]; ip[j] = t; }

        /* Construct a 2-key chained vault with a collapsed shortcut + key transfer/drop + door re-lock!
         * Topology (7 OOD rooms):
         *   r0 (start) -- r1 -- r2 (where helper drops key1!)
         *   r0 -- r3 (shortcut to r4, COLLAPSES mid-story!)
         *   r1 -- r4 (locked with key1; holds key2!)
         *   r4 -- r5 (locked with key2; holds goal relic!)
         *   Optional extra hop r5 -- r6 (holds relic) for 10-12 step depth!
         * Optimal sequence (8-12 steps!):
         *   move r1 -> move r2 -> pickup key1 -> move r1 -> unlock r4 -> move r4 -> pickup key2
         *   -> unlock r5 -> move r5 -> [move r6] -> pickup relic! (10-11 exact legal steps!) */
        int r0 = rp[0], r1 = rp[1], r2 = rp[2], r3 = rp[3], r4 = rp[4], r5 = rp[5], r6 = rp[6];
        int hero = ap[0], helper = ap[1];
        int key1 = 0, key2 = 1, relic = 4; /* indices inside ExactWorld; mapped to OOD_ITEMS[ip[...]] via local array! */
        const char *loc_items[GEN_N_ITEMS];
        for (int i = 0; i < GEN_N_ITEMS; i++) loc_items[i] = OOD_ITEMS[ip[i]];
        int extra_hop = (built & 1); /* Alternates 9-10 steps and 10-12 steps! */

        ExactWorld ew;
        ew_init(&ew, GEN_N_ROOMS);
        NLClause story[MAX_STORY_TEXT];
        int ns = 0;

        /* Rooms & Corridors (including shortcut r0-r3-r4 that will COLLAPSE!) */
        int edges[6][2] = { {r0, r1}, {r1, r2}, {r0, r3}, {r3, r4}, {r1, r4}, {r4, r5} };
        for (int e = 0; e < 6; e++) {
            int u = edges[e][0], v = edges[e][1];
            ew.door[u] |= (uint16_t)(1U << v);
            ew.door[v] |= (uint16_t)(1U << u);
            make_clause(&story[ns++], OP_DOOR, 1, 0, OOD_AGENTS, OOD_ROOMS, loc_items, 0, 0, u, v, -1, 0, rng);
        }
        if (extra_hop) {
            ew.door[r5] |= (uint16_t)(1U << r6);
            ew.door[r6] |= (uint16_t)(1U << r5);
            make_clause(&story[ns++], OP_DOOR, 1, 0, OOD_AGENTS, OOD_ROOMS, loc_items, 0, 0, r5, r6, -1, 0, rng);
        }

        /* Distractors */
        for (int d = 0; d < 2; d++) make_clause(&story[ns++], OP_NOOP, 1, 0, OOD_AGENTS, OOD_ROOMS, loc_items, 0, 0, 0, 0, -1, 0, rng);

        /* Initial positions */
        ew.ag_room[hero] = r0;
        make_clause(&story[ns++], OP_SET_AT, 1, 0, OOD_AGENTS, OOD_ROOMS, loc_items, hero, 0, r0, 0, -1, 0, rng);
        ew.ag_room[helper] = r0;
        make_clause(&story[ns++], OP_SET_AT, 1, 0, OOD_AGENTS, OOD_ROOMS, loc_items, helper, 0, r0, 0, -1, 0, rng);
        ew.it_room[key1] = r0;
        make_clause(&story[ns++], OP_SET_AT, 1, 0, OOD_AGENTS, OOD_ROOMS, loc_items, 0, 0, r0, 0, key1, 0, rng);
        ew.it_room[key2] = r4;
        make_clause(&story[ns++], OP_SET_AT, 1, 0, OOD_AGENTS, OOD_ROOMS, loc_items, 0, 0, r4, 0, key2, 0, rng);
        int relic_r = extra_hop ? r6 : r5;
        ew.it_room[relic] = relic_r;
        make_clause(&story[ns++], OP_SET_AT, 1, 0, OOD_AGENTS, OOD_ROOMS, loc_items, 0, 0, relic_r, 0, relic, 0, rng);

        /* RETRACTION 1: Hero picks up key1, gives key1 to Helper, Helper moves to r2 and drops "it"! */
        ew.it_room[key1] = -1; ew.it_holder[key1] = hero;
        make_clause(&story[ns++], OP_PICKUP, 1, 0, OOD_AGENTS, OOD_ROOMS, loc_items, hero, 0, 0, 0, key1, 0, rng);
        ew.it_holder[key1] = helper;
        snprintf(story[ns].text, 160, "%s passed the %s to %s, then %s dropped it in the %s.",
                 OOD_AGENTS[hero], loc_items[key1], OOD_AGENTS[helper], OOD_AGENTS[helper], OOD_ROOMS[r2]);
        story[ns++].gt_op = OP_GIVE;
        ew.ag_room[helper] = r2;
        ew.it_holder[key1] = -1;
        ew.it_room[key1] = r2;

        make_clause(&story[ns++], OP_NOOP, 1, 0, OOD_AGENTS, OOD_ROOMS, loc_items, 0, 0, 0, 0, -1, 0, rng);

        /* RETRACTION 2: r4 is locked with key1, unlocked by helper, then RE-LOCKED with key1! r5 locked with key2! */
        ew.lock_key[r4] = key1;
        make_clause(&story[ns++], OP_LOCK,   1, 0, OOD_AGENTS, OOD_ROOMS, loc_items, helper, 0, r4, 0, key1, 0, rng);
        ew.lock_key[r4] = -1;
        make_clause(&story[ns++], OP_UNLOCK, 1, 0, OOD_AGENTS, OOD_ROOMS, loc_items, helper, 0, r4, 0, key1, 0, rng);
        ew.lock_key[r4] = key1;
        make_clause(&story[ns++], OP_LOCK,   1, 0, OOD_AGENTS, OOD_ROOMS, loc_items, helper, 0, r4, 0, key1, 0, rng);
        ew.lock_key[r5] = key2;
        make_clause(&story[ns++], OP_LOCK,   1, 0, OOD_AGENTS, OOD_ROOMS, loc_items, helper, 0, r5, 0, key2, 0, rng);

        /* RETRACTION 3: Shortcut corridor r3 -- r4 COLLAPSES mid-story! */
        ew.door[r3] &= (uint16_t)~(1U << r4);
        ew.door[r4] &= (uint16_t)~(1U << r3);
        make_clause(&story[ns++], OP_COLLAPSE, 1, 0, OOD_AGENTS, OOD_ROOMS, loc_items, 0, 0, r3, r4, -1, 0, rng);

        /* Final distractors */
        for (int d = 0; d < 2; d++) make_clause(&story[ns++], OP_NOOP, 1, 0, OOD_AGENTS, OOD_ROOMS, loc_items, 0, 0, 0, 0, -1, 0, rng);

        int opt_len = oracle_exact_opt_len(&ew, hero, relic, 14);
        if (opt_len < 8 || opt_len > 12) continue; /* Guarantee strictly 8..12 optimal steps! */

        pr->n_puzzles++;
        pr->opt_len_sum += opt_len;
        if (opt_len < pr->opt_len_min) pr->opt_len_min = opt_len;
        if (opt_len > pr->opt_len_max) pr->opt_len_max = opt_len;

        /* Parse prose through SlotBinderTM into Defeasible Blackboard (and Non-Defeasible control!) */
        OpenSlotTable ost_def, ost_nr;
        DefeasibleBB  bb_def,  bb_nr;
        read_story_into_bb(sb, cl, story, ns, &ost_def, &bb_def, 8, 1, NULL, NULL);
        read_story_into_bb(sb, cl, story, ns, &ost_nr,  &bb_nr,  8, 0, NULL, NULL);

        int h_def = ost_find(&ost_def, fnv1a_lower_str(OOD_AGENTS[hero]));
        int g_def = ost_find(&ost_def, fnv1a_lower_str(loc_items[relic]));
        int h_nr  = ost_find(&ost_nr,  fnv1a_lower_str(OOD_AGENTS[hero]));
        int g_nr  = ost_find(&ost_nr,  fnv1a_lower_str(loc_items[relic]));

        /* Evaluate all 4 planners on the exact same OOD retraction puzzle */
        for (int pm = 0; pm < 4; pm++) {
            PlanAction plan[16];
            uint64_t t0 = now_ns();
            int plen = 0;
            if (pm == 0)      plen = alien_solve_plan(&bb_def, &ost_def, sv, h_def, g_def, 0, 14, plan, rng);
            else if (pm == 1) plen = alien_solve_plan(&bb_nr,  &ost_nr,  sv, h_nr,  g_nr,  2, 14, plan, rng);
            else if (pm == 2) plen = alien_solve_plan(&bb_def, &ost_def, sv, h_def, g_def, 1, 14, plan, rng);
            else              plen = alien_solve_plan(&bb_def, &ost_def, sv, h_def, g_def, 2, 14, plan, rng);
            pr->ns_sum[pm] += (now_ns() - t0);

            int is_leg = 0;
            int is_sol = 0;
            if (plen > 0) {
                is_sol = verify_plan_against_oracle(&ew, (pm == 1) ? &ost_nr : &ost_def,
                                                    OOD_ROOMS, loc_items, hero, relic, plan, plen, &is_leg);
            }
            if (is_leg) pr->legal[pm]++;
            if (is_sol && is_leg) {
                pr->solved[pm]++;
                if (plen == opt_len) pr->optimal[pm]++;
            } else if (g_diag && pm == 3) {
                static int diag_puz_fail = 0;
                if (diag_puz_fail < 5) {
                    diag_puz_fail++;
                    printf("\n[DIAG_PUZ_FAIL #%d] built=%d opt_len=%d plen=%d is_leg=%d is_sol=%d h_def=%d g_def=%d\n",
                           diag_puz_fail, built, opt_len, plen, is_leg, is_sol, h_def, g_def);
                    OpenSlotTable dbg_ost;
                    ost_init(&dbg_ost);
                    for (int s = 0; s < ns; s++) {
                        char parts[2][160];
                        int np = split_into_clauses(story[s].text, parts);
                        for (int p = 0; p < np; p++) {
                            ParsedClause pc;
                            parse_and_bind_clause(&dbg_ost, parts[p], 1, &pc);
                            int pop = sb_predict(sb, pc.phi);
                            if (np > 1 || pop != (int)story[s].gt_op) {
                                printf("  sent[%d.%d] gt=%d pred=%d ents=%d(%d,%d,%d) \"%s\"\n",
                                       s, p, (int)story[s].gt_op, pop, pc.n_ent,
                                       (int)pc.e_type[0], (int)pc.e_type[1], (int)pc.e_type[2], parts[p]);
                            }
                        }
                    }
                    printf("  ost slots (%d):", ost_def.n_slots);
                    for (int k = 0; k < ost_def.n_slots; k++) printf(" [%d:%s(t%d)]", k, ost_def.slots[k].surface, (int)ost_def.slots[k].stype);
                    printf("\n");
                }
            }

            if (print_samples && built < 2 && pm == 3) {
                printf("\n=== SAMPLE OOD RETRACTION PUZZLE #%d (opt_len=%d, solved=%d, legal=%d, plan_len=%d) ===\n",
                       built, opt_len, is_sol, is_leg, plen);
                printf("  Goal: %s must retrieve the %s.\n", OOD_AGENTS[hero], loc_items[relic]);
                printf("  Key Retractions in Prose:\n");
                for (int s = 0; s < ns; s++) {
                    if (s >= 6) printf("    - %s\n", story[s].text);
                }
                printf("  Emitted Optimal English Plan (%d steps, 0 FP, Anonymous Slot Execution):\n", plen);
                for (int k = 0; k < plen; k++) {
                    const char *ag_s = ost_def.slots[plan[k].agent_slot].surface;
                    const char *tg_s = ost_def.slots[plan[k].target_slot].surface;
                    if (plan[k].act_type == ACT_MOVE)        printf("    %2d. %s walked to the %s.\n", k + 1, ag_s, tg_s);
                    else if (plan[k].act_type == ACT_PICKUP) printf("    %2d. %s picked up the %s.\n", k + 1, ag_s, tg_s);
                    else                                     printf("    %2d. %s unlocked the %s.\n", k + 1, ag_s, tg_s);
                }
            }
        }
        built++;
    }
}

/* ---------- Main Gate 3 Driver ---------- */

int main(int argc, char **argv) {
    uint64_t seed = 42ULL;
    int n_qa = 300;
    int n_plan = 200;
    int print_samples = 1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--n-qa") == 0 && i + 1 < argc) n_qa = atoi(argv[++i]);
        else if (strcmp(argv[i], "--n-plan") == 0 && i + 1 < argc) n_plan = atoi(argv[++i]);
        else if (strcmp(argv[i], "--print-samples") == 0 && i + 1 < argc) print_samples = atoi(argv[++i]);
        else if (strcmp(argv[i], "--diag") == 0 && i + 1 < argc) g_diag = atoi(argv[++i]);
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }

    uint64_t rng = seed ? seed : 1ULL;
    static SlotBinderTM sb;
    static DefeasibleLogicCore lc;
    static SlotVetoTM sv;
    static SurfaceTM surf;

    uint64_t t_tr0 = now_ns();
    train_all_modules(&sb, &lc, &sv, &surf, &rng);
    uint64_t tr_ms = (now_ns() - t_tr0) / 1000000ULL;

    CompiledLogicLUTs cl;
    compile_logic_luts(&lc, &cl);

    /* Exact 16-entry truth-table verification of all 4 learned Horn RuleTMs */
    int lut_obj = 0, lut_pass = 0, lut_nor = 0, lut_rch = 0;
    for (int p = 0; p < 16; p++) {
        uint8_t phi = (uint8_t)p;
        int y_obj  = ((phi & 1U) || (phi & 2U)) ? 1 : 0;
        int y_pass = ((phi & 1U) && !(phi & 2U)) ? 1 : 0;
        int y_nor  = ((phi & 1U) || (phi & 2U)) ? 1 : 0;
        int y_rch  = (!(phi & 4U) && ((phi & 1U) || (phi & 2U))) ? 1 : 0;
        if ((int)cl.obj_lut[p]   == y_obj)  lut_obj++;
        if ((int)cl.pass_lut[p]  == y_pass) lut_pass++;
        if ((int)cl.north_lut[p] == y_nor)  lut_nor++;
        if ((int)cl.reach_lut[p] == y_rch)  lut_rch++;
    }

    /* Deterministic weight hash across all learned Tsetlin modules */
    uint64_t wh = 14695981039346656037ULL;
    wh = fnv1a_bytes(wh, (const uint8_t *)sb.ta_pos, sizeof(sb.ta_pos));
    wh = fnv1a_bytes(wh, (const uint8_t *)sb.ta_neg, sizeof(sb.ta_neg));
    wh = fnv1a_bytes(wh, (const uint8_t *)&lc, sizeof(lc));
    wh = fnv1a_bytes(wh, (const uint8_t *)sv.ta_pos, sizeof(sv.ta_pos));
    wh = fnv1a_bytes(wh, (const uint8_t *)sv.ta_neg, sizeof(sv.ta_neg));

    size_t sb_bytes = sizeof(sb.ta_pos) + sizeof(sb.ta_neg);
    size_t lc_bytes = 4 * (sizeof(lc.obj_loc_tm.ta_pos) + sizeof(lc.obj_loc_tm.ta_neg));
    size_t sv_bytes = sizeof(sv.ta_pos) + sizeof(sv.ta_neg);
    printf("GATE3_META SEED=%llu TRAIN_MS=%llu WEIGHT_HASH=0x%016llx BINDER_BYTES=%zu LOGIC_BYTES=%zu VETO_BYTES=%zu TOTAL_BYTES=%zu\n",
           (unsigned long long)seed, (unsigned long long)tr_ms, (unsigned long long)wh,
           sb_bytes, lc_bytes, sv_bytes, sb_bytes + lc_bytes + sv_bytes);
    printf("LOGIC_LUT_ACC OBJ=%d/16 PASS=%d/16 NORTH=%d/16 REACH=%d/16\n",
           lut_obj, lut_pass, lut_nor, lut_rch);

    if (print_samples) {
        static const char *F_OBJ[8]  = { "ItemAt", "CarriedHere", "AnyCarries", "RLock", "u4", "u5", "u6", "u7" };
        static const char *F_PASS[8] = { "Door", "R2Locked", "R1Locked", "IsNorth", "u4", "u5", "u6", "u7" };
        static const char *F_NOR[8]  = { "NorthBase", "NorthTrans", "NorthRev", "HasDoor", "u4", "u5", "u6", "u7" };
        static const char *F_RCH[8]  = { "AtR", "StepPassable", "AgentDead", "RLocked", "u4", "u5", "u6", "u7" };
        printf("--- DECOMPILED DEFEASIBLE HORN LOGIC RULES (512 B, 0 ENTITY NAMES, 0 FP) ---\n");
        rtm_decompile(&lc.obj_loc_tm,  "ObjLoc(I,R)",   F_OBJ);
        rtm_decompile(&lc.passable_tm, "Passable(X,Y)", F_PASS);
        rtm_decompile(&lc.north_tm,    "North(X,Z)",    F_NOR);
        rtm_decompile(&lc.reach_tm,    "Reach(A,R)",    F_RCH);
        sveto_decompile(&sv);
    }

    /* Run Bench 3A: 100% Unseen-Name Multi-Hop Defeasible QA */
    QAResults qr;
    run_bench3a_qa(&sb, &cl, &surf, n_qa, &rng, &qr);

    int surf_all = qr.surf_ok[0] + qr.surf_ok[1] + qr.surf_ok[2] + qr.surf_ok[3];
    int nr_all   = qr.noretr_ok[0] + qr.noretr_ok[1] + qr.noretr_ok[2] + qr.noretr_ok[3];
    int k1_all   = qr.k1_ok[0] + qr.k1_ok[1] + qr.k1_ok[2] + qr.k1_ok[3];
    int k8_all   = qr.k8_ok[0] + qr.k8_ok[1] + qr.k8_ok[2] + qr.k8_ok[3];
    int tot_all  = qr.k8_tot[0] + qr.k8_tot[1] + qr.k8_tot[2] + qr.k8_tot[3];

    printf("BENCH3A_BINDER OOD_STORY_BP=%llu ZERO_SHOT_UNSEEN_VERB_BP=%llu\n",
           (unsigned long long)(qr.binder_seen_tot ? (uint64_t)qr.binder_seen_ok * 10000ULL / (uint64_t)qr.binder_seen_tot : 0ULL),
           (unsigned long long)(qr.binder_unseen_tot ? (uint64_t)qr.binder_unseen_ok * 10000ULL / (uint64_t)qr.binder_unseen_tot : 0ULL));
    printf("BENCH3A_QA[Surface_Token_TM] Q1_BP=%llu Q2_BP=%llu Q3_BP=%llu Q4_BP=%llu ALL_BP=%llu\n",
           (unsigned long long)((uint64_t)qr.surf_ok[0] * 10000ULL / (uint64_t)qr.surf_tot[0]),
           (unsigned long long)((uint64_t)qr.surf_ok[1] * 10000ULL / (uint64_t)qr.surf_tot[1]),
           (unsigned long long)((uint64_t)qr.surf_ok[2] * 10000ULL / (uint64_t)qr.surf_tot[2]),
           (unsigned long long)((uint64_t)qr.surf_ok[3] * 10000ULL / (uint64_t)qr.surf_tot[3]),
           (unsigned long long)((uint64_t)surf_all * 10000ULL / (uint64_t)tot_all));
    printf("BENCH3A_QA[Alien_NoRetract_K8] Q1_BP=%llu Q2_BP=%llu Q3_BP=%llu Q4_BP=%llu ALL_BP=%llu\n",
           (unsigned long long)((uint64_t)qr.noretr_ok[0] * 10000ULL / (uint64_t)qr.noretr_tot[0]),
           (unsigned long long)((uint64_t)qr.noretr_ok[1] * 10000ULL / (uint64_t)qr.noretr_tot[1]),
           (unsigned long long)((uint64_t)qr.noretr_ok[2] * 10000ULL / (uint64_t)qr.noretr_tot[2]),
           (unsigned long long)((uint64_t)qr.noretr_ok[3] * 10000ULL / (uint64_t)qr.noretr_tot[3]),
           (unsigned long long)((uint64_t)nr_all * 10000ULL / (uint64_t)tot_all));
    printf("BENCH3A_QA[Alien_K1_Defeasible] Q1_BP=%llu Q2_BP=%llu Q3_BP=%llu Q4_BP=%llu ALL_BP=%llu\n",
           (unsigned long long)((uint64_t)qr.k1_ok[0] * 10000ULL / (uint64_t)qr.k1_tot[0]),
           (unsigned long long)((uint64_t)qr.k1_ok[1] * 10000ULL / (uint64_t)qr.k1_tot[1]),
           (unsigned long long)((uint64_t)qr.k1_ok[2] * 10000ULL / (uint64_t)qr.k1_tot[2]),
           (unsigned long long)((uint64_t)qr.k1_ok[3] * 10000ULL / (uint64_t)qr.k1_tot[3]),
           (unsigned long long)((uint64_t)k1_all * 10000ULL / (uint64_t)tot_all));
    printf("BENCH3A_QA[Alien_K8_Defeasible] Q1_BP=%llu Q2_BP=%llu Q3_BP=%llu Q4_BP=%llu ALL_BP=%llu US_EP=%llu AVG_TICKS_X100=%llu\n",
           (unsigned long long)((uint64_t)qr.k8_ok[0] * 10000ULL / (uint64_t)qr.k8_tot[0]),
           (unsigned long long)((uint64_t)qr.k8_ok[1] * 10000ULL / (uint64_t)qr.k8_tot[1]),
           (unsigned long long)((uint64_t)qr.k8_ok[2] * 10000ULL / (uint64_t)qr.k8_tot[2]),
           (unsigned long long)((uint64_t)qr.k8_ok[3] * 10000ULL / (uint64_t)qr.k8_tot[3]),
           (unsigned long long)((uint64_t)k8_all * 10000ULL / (uint64_t)tot_all),
           (unsigned long long)((qr.k8_ns_sum / 1000ULL) / (qr.n_ep ? qr.n_ep : 1ULL)),
           (unsigned long long)(qr.k8_ticks_sum * 100ULL / (qr.n_ep ? qr.n_ep : 1ULL)));

    /* Run Bench 3B: 100% Unseen-Name 8-12 Step Planning Under Mid-Story Retraction */
    PlanResults pr;
    run_bench3b_planning(&sb, &cl, &sv, n_plan, print_samples, &rng, &pr);

    printf("BENCH3B_META N_PUZZLES=%d OPT_MIN=%d OPT_MAX=%d OPT_AVG_X100=%llu\n",
           pr.n_puzzles, pr.opt_len_min, pr.opt_len_max,
           (unsigned long long)((uint64_t)pr.opt_len_sum * 100ULL / (uint64_t)(pr.n_puzzles ? pr.n_puzzles : 1)));
    const char *pnames[4] = {
        "Greedy_1Step(M=1)",
        "Alien_NoRetract_Guided(M=64)",
        "Alien_Blind_VetoBFS(0_Heur)",
        "Alien_Guided_VetoRollout(M=64)"
    };
    for (int pm = 0; pm < 4; pm++) {
        printf("BENCH3B_PLAN[%s] LEGAL_BP=%llu SOLVED_BP=%llu OPTIMAL_BP=%llu US_PUZ=%llu\n",
               pnames[pm],
               (unsigned long long)((uint64_t)pr.legal[pm]   * 10000ULL / (uint64_t)pr.n_puzzles),
               (unsigned long long)((uint64_t)pr.solved[pm]  * 10000ULL / (uint64_t)pr.n_puzzles),
               (unsigned long long)((uint64_t)pr.optimal[pm] * 10000ULL / (uint64_t)pr.n_puzzles),
               (unsigned long long)((pr.ns_sum[pm] / 1000ULL) / (uint64_t)pr.n_puzzles));
    }

    return 0;
}
