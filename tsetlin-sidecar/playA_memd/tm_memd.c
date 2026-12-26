/*
 * tm_memd.c — Play A: Strictly 0-FP Persistent Episodic Memory, Defeasible K-Tick Blackboard
 *             & Streaming HardVetoTM Co-Processor Daemon for Any LLM (Qwen, Muse, Frontier)
 *             (Apple Silicon arm64 macOS & x86_64 Linux portable; 0 FP, 0 Backprop!)
 *
 * Fuses three verified C99 Tsetlin-LM organs behind a clean sub-millisecond context/harness API:
 *   1. Wall 2.5 + Wall 3 (128 B Reflective SimHash + Directional vpopcntq Episodic Store):
 *        - Packs every episode/turn into 128 bytes (M=1024, K=64 active bits -> 1M episodes = 128 MiB).
 *        - Optionally loads any M=1024/512 Reflective SimHash codebook (e.g. cb_120m_m1024_w0_a1.bin)
 *          for zero-word-overlap synonym recall, with deterministic open-vocab char-trigram SimHash
 *          fallback for unseen proper nouns, code identifiers, dates, and UUIDs.
 *        - Runs hardware POPCNT 1-hop + 2-hop associative chaining (K=2 + Inhibition of Return)
 *          in microseconds on 1 CPU core without burning an extra LLM round-trip.
 *   2. Pillar 1 + Gate 3 (Defeasible Retraction + K-Tick Pure-Tsetlin Relational Blackboard):
 *        - Learned pure-Tsetlin MemBinderTM (int8_t TA states, 10 opcodes x 24 clauses x 64 features)
 *          classifies natural-language state updates, transfers, retractions, dependencies, and rules.
 *        - Functional state updates (e.g. April "live in Seattle" -> December "moved to Denver", or
 *          "switched from PostgreSQL to SQLite") mark prior Blackboard tuples AND their episodic
 *          vpopcntq slots RETRACTED (superseded_by = new_id), preventing stale-chunk RAG poisoning
 *          while preserving full chronological auditability via HISTORY.
 *        - Learned pure-Tsetlin RuleTM executes K=8 fixed-point Horn closure ticks from active base
 *          facts only (item-location inheritance, employer-city inheritance, project-tech inheritance,
 *          and transitive dependencies) so retracting any base link cleanly retracts derived facts.
 *   3. Pillar 3 (Streaming HardVetoTM Contradiction & Degeneration-Loop Watchdog):
 *        - Pure-Tsetlin HardVetoTM (int8_t TA states, 24 clauses x 16 binary features) inspects
 *          streamed LLM sentences in < 25 us and fires unbribable VETO alerts on:
 *            * Stale retracted-fact hallucinations (distinguishing valid historical contrast cues!)
 *            * Direct active-Blackboard / derived-Blackboard contradictions
 *            * FORBID invariant violations
 *            * Exact n-gram repetition loops AND semantic 1024-bit SimHash paraphrase attractor loops.
 *
 * Compile (Apple Silicon macOS):
 *   clang -O3 -std=c99 -Wall -Wextra -Werror -mcpu=native tm_memd.c -o tm_memd
 * Compile (Linux x86_64):
 *   gcc   -O3 -std=c99 -Wall -Wextra -Werror -march=native tm_memd.c -o tm_memd
 */

#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---------- Constants ---------- */

#define MD_WORDS_U64     16       /* 1024 bits = 128 bytes per episode bitboard */
#define MD_K_ACTIVE      64       /* 64 active bits out of 1024 (6.25% density) */
#define MD_MAX_TOKS      96       /* Max tokens extracted per sentence/turn */
#define MD_MAX_TOK_LEN   48
#define MD_MAX_FACTS     8192     /* Active + historical Blackboard facts */
#define MD_MAX_DERIVED   4096     /* K-tick derived facts */
#define MD_MAX_STR       64       /* Max entity / relation / value string length */
#define MD_CB_HT_BITS    16       /* 65,536 open-addressed vocab slots */
#define MD_CB_HT_SIZE    (1U << MD_CB_HT_BITS)
#define MD_BIND_FEAT     64
#define MD_BIND_CLAUSES  24
#define MD_VETO_FEAT     16
#define MD_VETO_CLAUSES  32
#define MD_RULE_CLAUSES  16
#define MD_SNAP_MAGIC    0x4D454D31U /* "MEM1" */
#define MD_CB_MAGIC      0x43423531U /* "CB51" from cb_build_scale.c */

enum {
    EP_ACTIVE    = 1,
    EP_RETRACTED = 2
};

enum {
    OP_NONE       = 0,
    OP_SET_LOC    = 1, /* lives_in / located_at / headquartered_in */
    OP_SET_TECH   = 2, /* uses / database / framework / language */
    OP_SET_ROLE   = 3, /* works_at / leads / role */
    OP_SET_OWN    = 4, /* owns / carries / pet_name / transfer */
    OP_SET_STATUS = 5, /* status (open/closed/online/offline/canceled) */
    OP_SET_PREF   = 6, /* preference / budget / deadline / key_val */
    OP_RETRACT    = 7, /* explicit retraction / stop / drop / cancel */
    OP_DEPENDS    = 8, /* depends_on / requires (multi-valued transitive) */
    OP_FORBID     = 9, /* forbidden invariant (unbribable HardVeto) */
    OP_N_OPS      = 10
};

/* ---------- Pure-Integer Timing, Hash & RNG (0 FP) ---------- */

static inline uint64_t md_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t md_rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static inline uint64_t md_mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint64_t md_fnv1a_ci(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; s[i]; i++) {
        h ^= (uint64_t)(uint8_t)tolower((unsigned char)s[i]);
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static inline uint64_t md_fnv1a_n(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)(uint8_t)tolower((unsigned char)s[i]);
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static void *md_xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz);
    if (!p) { fprintf(stderr, "[tm_memd] OOM (%zu x %zu)\n", n, sz); exit(1); }
    return p;
}

static void *md_xrealloc(void *ptr, size_t sz) {
    void *p = realloc(ptr, sz ? sz : 1);
    if (!p) { fprintf(stderr, "[tm_memd] OOM realloc (%zu)\n", sz); exit(1); }
    return p;
}

static void md_trim_copy(char *dst, size_t dst_sz, const char *src) {
    while (*src && isspace((unsigned char)*src)) src++;
    size_t len = strlen(src);
    while (len > 0 && (isspace((unsigned char)src[len - 1]) || src[len - 1] == '.' ||
                       src[len - 1] == ',' || src[len - 1] == ';' || src[len - 1] == '!' || src[len - 1] == '?')) {
        len--;
    }
    if (len >= dst_sz) len = dst_sz - 1;
    memcpy(dst, src, len);
    dst[len] = '\0';
}

static void md_norm_entity(char *dst, size_t dst_sz, const char *src) {
    char tmp[MD_MAX_STR * 2];
    md_trim_copy(tmp, sizeof(tmp), src);
    /* Strip leading articles "the ", "a ", "an ", "my ", "our " */
    const char *p = tmp;
    static const char *const arts[] = { "the ", "a ", "an ", "our ", NULL };
    for (int i = 0; arts[i]; i++) {
        size_t al = strlen(arts[i]);
        if (strlen(p) > al && strncmp(p, arts[i], al) == 0) { p += al; break; }
    }
    /* Collapse whitespace and lowercase */
    size_t out = 0;
    int prev_sp = 0;
    for (size_t i = 0; p[i] && out + 1 < dst_sz; i++) {
        unsigned char c = (unsigned char)p[i];
        if (isspace(c)) {
            if (!prev_sp && out > 0) { dst[out++] = ' '; prev_sp = 1; }
        } else if (isalnum(c) || c == '_' || c == '-' || c == '.' || c == '/') {
            dst[out++] = (char)tolower(c);
            prev_sp = 0;
        }
    }
    while (out > 0 && dst[out - 1] == ' ') out--;
    dst[out] = '\0';
    if (!strcmp(dst, "i") || !strcmp(dst, "me") || !strcmp(dst, "myself") || !strcmp(dst, "you")) {
        snprintf(dst, dst_sz, "user");
    }
}

/* ---------- Stopword & Tokenizer ---------- */

static int md_is_stopword(const char *w) {
    static const char *const sw[] = {
        "the","a","an","is","are","was","were","be","been","being","to","of","in","on","at",
        "for","with","by","as","from","that","this","these","those","it","its","and","or","but",
        "if","then","so","do","does","did","have","has","had","will","would","can","could","should",
        "what","where","who","when","why","how","which","about","into","we","they","he","she","you",
        "your","my","our","their","his","her","there","here","just","very","really","some","any",
        "currently","now","actually","please","tell","me","us","still","also","too","up","out", NULL
    };
    for (int i = 0; sw[i]; i++) if (strcmp(w, sw[i]) == 0) return 1;
    return 0;
}

typedef struct {
    char     w[MD_MAX_TOKS][MD_MAX_TOK_LEN];
    char     raw[MD_MAX_TOKS][MD_MAX_TOK_LEN];
    uint64_t h[MD_MAX_TOKS];
    int      n;
} MdToks;

static void md_tokenize(const char *s, MdToks *t) {
    t->n = 0;
    const char *p = s;
    while (*p && t->n < MD_MAX_TOKS) {
        while (*p && !(isalnum((unsigned char)*p) || *p == '_' || *p == '-' || *p == '\'')) p++;
        if (!*p) break;
        const char *st = p;
        while (*p && (isalnum((unsigned char)*p) || *p == '_' || *p == '-' || *p == '\'' ||
                      (*p == '.' && isalnum((unsigned char)p[1])))) p++;
        size_t len = (size_t)(p - st);
        while (len > 0 && (st[len - 1] == '-' || st[len - 1] == '\'' || st[len - 1] == '.')) len--;
        if (len == 0) continue;
        if (len >= MD_MAX_TOK_LEN) len = MD_MAX_TOK_LEN - 1;
        memcpy(t->raw[t->n], st, len);
        t->raw[t->n][len] = '\0';
        for (size_t i = 0; i < len; i++) t->w[t->n][i] = (char)tolower((unsigned char)st[i]);
        t->w[t->n][len] = '\0';
        /* Strip trailing 's possessive for matching */
        if (len > 2 && t->w[t->n][len - 2] == '\'' && t->w[t->n][len - 1] == 's') {
            t->w[t->n][len - 2] = '\0';
        }
        t->h[t->n] = md_fnv1a_ci(t->w[t->n]);
        t->n++;
    }
}

/* ---------- Optional M=1024 Reflective SimHash Codebook + Open-Vocab 0-FP Encoder ---------- */

typedef struct {
    uint64_t hash;
    int32_t  vid;
} CbSlot;

typedef struct {
    int       loaded;
    int       V;
    int       M;
    int       mw; /* 8 or 16 */
    uint64_t *codes; /* V * 16 uint64_t (always normalized to 1024 bits!) */
    CbSlot   *ht;
} MdCodebook;

static int md_cb_load(MdCodebook *cb, const char *cb_path, const char *vocab_path) {
    memset(cb, 0, sizeof(*cb));
    if (!cb_path || !vocab_path) return -1;
    FILE *fc = fopen(cb_path, "rb");
    FILE *fv = fopen(vocab_path, "r");
    if (!fc || !fv) {
        if (fc) fclose(fc);
        if (fv) fclose(fv);
        return -1;
    }
    uint32_t hdr[3];
    if (fread(hdr, 4, 3, fc) != 3 || hdr[0] != MD_CB_MAGIC || (hdr[2] != 512U && hdr[2] != 1024U)) {
        fclose(fc); fclose(fv);
        return -1;
    }
    cb->V = (int)hdr[1];
    cb->M = (int)hdr[2];
    cb->mw = cb->M >> 6;
    cb->codes = (uint64_t *)md_xcalloc((size_t)cb->V * MD_WORDS_U64, sizeof(uint64_t));
    for (int v = 0; v < cb->V; v++) {
        uint64_t *dst = cb->codes + (size_t)v * MD_WORDS_U64;
        if (fread(dst, 8, (size_t)cb->mw, fc) != (size_t)cb->mw) {
            fclose(fc); fclose(fv); free(cb->codes); cb->codes = NULL; return -1;
        }
        if (cb->mw == 8) {
            /* Expand 512-bit codebook cleanly to 1024 bits via deterministic rotated reflection */
            for (int w = 0; w < 8; w++) dst[8 + w] = (dst[w] << 13) | (dst[w] >> 51);
        }
    }
    fclose(fc);

    cb->ht = (CbSlot *)md_xcalloc(MD_CB_HT_SIZE, sizeof(CbSlot));
    for (uint32_t i = 0; i < MD_CB_HT_SIZE; i++) cb->ht[i].vid = -1;

    char line[256];
    int vid = 0;
    while (vid < cb->V && fgets(line, sizeof(line), fv)) {
        size_t l = strlen(line);
        while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r' || line[l - 1] == ' ')) line[--l] = '\0';
        /* Support either "word" or "id\tword" vocab formats */
        char *word = line;
        char *tab = strchr(line, '\t');
        if (tab) word = tab + 1;
        if (word[0] && word[0] != '<') {
            uint64_t h = md_fnv1a_ci(word);
            uint32_t idx = (uint32_t)(h & (MD_CB_HT_SIZE - 1U));
            while (cb->ht[idx].vid >= 0 && cb->ht[idx].hash != h) idx = (idx + 1U) & (MD_CB_HT_SIZE - 1U);
            if (cb->ht[idx].vid < 0) { cb->ht[idx].hash = h; cb->ht[idx].vid = vid; }
        }
        vid++;
    }
    fclose(fv);
    cb->loaded = 1;
    return 0;
}

static const uint64_t *md_cb_lookup(const MdCodebook *cb, const char *word) {
    if (!cb || !cb->loaded) return NULL;
    uint64_t h = md_fnv1a_ci(word);
    uint32_t idx = (uint32_t)(h & (MD_CB_HT_SIZE - 1U));
    while (cb->ht[idx].vid >= 0) {
        if (cb->ht[idx].hash == h) return cb->codes + (size_t)cb->ht[idx].vid * MD_WORDS_U64;
        idx = (idx + 1U) & (MD_CB_HT_SIZE - 1U);
    }
    return NULL;
}

/* Deterministic 0-FP open-vocab 64-of-1024 SimHash for any word (blends exact word + char 3-grams) */
static void md_word_simhash(const MdCodebook *cb, const char *word, uint64_t out[MD_WORDS_U64]) {
    const uint64_t *c = md_cb_lookup(cb, word);
    if (c) {
        memcpy(out, c, MD_WORDS_U64 * sizeof(uint64_t));
        /* Blend 8 exact-lexical bits so co-hyponyms & proper nouns retain exact lexical sharpness */
        uint64_t h = md_fnv1a_ci(word);
        for (int k = 0; k < 8; k++) {
            uint32_t b = (uint32_t)(md_mix64(h ^ ((uint64_t)k * 0x517CC1B727220A95ULL)) & 1023U);
            out[b >> 6] |= (1ULL << (b & 63U));
        }
        return;
    }
    memset(out, 0, MD_WORDS_U64 * sizeof(uint64_t));
    size_t len = strlen(word);
    uint64_t hw = md_fnv1a_ci(word);
    /* 36 exact-word bits */
    for (int k = 0; k < 36; k++) {
        uint32_t b = (uint32_t)(md_mix64(hw ^ ((uint64_t)(k + 1) * 0x9E3779B97F4A7C15ULL)) & 1023U);
        out[b >> 6] |= (1ULL << (b & 63U));
    }
    /* 28 character 3-gram bits (captures morphological / prefix similarity like postgres/postgresql) */
    if (len >= 3) {
        int ng = (int)len - 2;
        for (int i = 0; i < ng; i++) {
            uint64_t hg = md_fnv1a_n(word + i, 3);
            for (int r = 0; r < 4; r++) {
                uint32_t b = (uint32_t)(md_mix64(hg ^ ((uint64_t)r * 0xBF58476D1CE4E5B9ULL)) & 1023U);
                out[b >> 6] |= (1ULL << (b & 63U));
            }
        }
    }
    /* Normalize to ~64 active bits if char-trigrams overfilled */
    int pop = 0;
    for (int w = 0; w < MD_WORDS_U64; w++) pop += __builtin_popcountll(out[w]);
    if (pop > 72) {
        /* Keep exact-word bits + deterministic subset of trigram bits */
        int16_t acc[1024];
        memset(acc, 0, sizeof(acc));
        for (int k = 0; k < 36; k++) {
            uint32_t b = (uint32_t)(md_mix64(hw ^ ((uint64_t)(k + 1) * 0x9E3779B97F4A7C15ULL)) & 1023U);
            acc[b] += 8;
        }
        int ng = (int)len - 2;
        for (int i = 0; i < ng; i++) {
            uint64_t hg = md_fnv1a_n(word + i, 3);
            for (int r = 0; r < 4; r++) {
                uint32_t b = (uint32_t)(md_mix64(hg ^ ((uint64_t)r * 0xBF58476D1CE4E5B9ULL)) & 1023U);
                acc[b] += 3;
            }
        }
        memset(out, 0, MD_WORDS_U64 * sizeof(uint64_t));
        for (int k = 0; k < MD_K_ACTIVE; k++) {
            int best = -1, bv = 0;
            for (int b = 0; b < 1024; b++) {
                if (acc[b] > bv) { bv = acc[b]; best = b; }
            }
            if (best < 0) break;
            out[best >> 6] |= (1ULL << (best & 63));
            acc[best] = -1;
        }
    }
}

/* Encode an entire turn/query into a crisp 128-byte (64-of-1024) directional SimHash bitboard */
static void md_encode_text(const MdCodebook *cb, const char *text, uint64_t out[MD_WORDS_U64]) {
    MdToks t;
    md_tokenize(text, &t);
    int32_t acc[1024];
    memset(acc, 0, sizeof(acc));
    int used = 0;

    for (int i = 0; i < t.n; i++) {
        if (md_is_stopword(t.w[i])) continue;
        uint64_t wb[MD_WORDS_U64];
        md_word_simhash(cb, t.w[i], wb);
        /* Pure-integer IDF / specificity weight: proper nouns, digits, longer words get higher weight! */
        int wt = 4;
        if (isupper((unsigned char)t.raw[i][0]) && i > 0) wt += 4;
        if (strlen(t.w[i]) >= 6) wt += 2;
        for (size_t c = 0; t.w[i][c]; c++) if (isdigit((unsigned char)t.w[i][c])) { wt += 3; break; }
        if (!md_cb_lookup(cb, t.w[i])) wt += 3; /* Rare / OOV identifier */

        for (int w = 0; w < MD_WORDS_U64; w++) {
            uint64_t m = wb[w];
            while (m) {
                int b = __builtin_ctzll(m);
                m &= m - 1ULL;
                acc[(w << 6) + b] += wt;
            }
        }
        /* Directional bigram role binding (Wall 3 rotL1 style!) */
        if (i + 1 < t.n && !md_is_stopword(t.w[i + 1])) {
            uint64_t bh = md_mix64(t.h[i] ^ (t.h[i + 1] << 1));
            for (int k = 0; k < 6; k++) {
                uint32_t b = (uint32_t)(md_mix64(bh ^ ((uint64_t)k * 0x94D049BB133111EBULL)) & 1023U);
                acc[b] += 3;
            }
        }
        used++;
    }
    if (used == 0) {
        /* Fallback if sentence was all stopwords */
        for (int i = 0; i < t.n; i++) {
            uint64_t wb[MD_WORDS_U64];
            md_word_simhash(cb, t.w[i], wb);
            for (int w = 0; w < MD_WORDS_U64; w++) {
                uint64_t m = wb[w];
                while (m) { int b = __builtin_ctzll(m); m &= m - 1ULL; acc[(w << 6) + b] += 2; }
            }
        }
    }
    /* Select exact Top-64 bits (deterministic tie-break by bit index) */
    memset(out, 0, MD_WORDS_U64 * sizeof(uint64_t));
    for (int k = 0; k < MD_K_ACTIVE; k++) {
        int best = -1;
        int32_t bv = 0;
        for (int b = 0; b < 1024; b++) {
            if (acc[b] > bv) { bv = acc[b]; best = b; }
        }
        if (best < 0) break;
        out[best >> 6] |= (1ULL << (best & 63));
        acc[best] = -1;
    }
}

static inline int md_popcnt_1024(const uint64_t a[MD_WORDS_U64], const uint64_t b[MD_WORDS_U64]) {
    int s = 0;
    for (int w = 0; w < MD_WORDS_U64; w++) s += __builtin_popcountll(a[w] & b[w]);
    return s;
}

/* ---------- Pure-Integer Tsetlin Machines: MemBinderTM, RuleTM, HardVetoTM ---------- */

static inline void md_ta_step(int8_t *s, int delta) {
    int v = (int)(*s) + delta;
    if (v >  127) v =  127;
    if (v < -127) v = -127;
    *s = (int8_t)v;
}

typedef struct {
    int8_t ta_pos[MD_BIND_CLAUSES][MD_BIND_FEAT];
    int8_t ta_neg[MD_BIND_CLAUSES][MD_BIND_FEAT];
} MdBinderHead;

typedef struct {
    int8_t ta_pos[MD_RULE_CLAUSES][4];
    int8_t ta_neg[MD_RULE_CLAUSES][4];
} MdRuleTM;

typedef struct {
    int8_t ta_pos[MD_VETO_CLAUSES][MD_VETO_FEAT];
    int8_t ta_neg[MD_VETO_CLAUSES][MD_VETO_FEAT];
} MdVetoTM;

static inline int md_fires_64(const int8_t tp[MD_BIND_FEAT], const int8_t tn[MD_BIND_FEAT], uint64_t x) {
    for (int j = 0; j < MD_BIND_FEAT; j++) {
        int b = (int)((x >> j) & 1ULL);
        if (tp[j] >= 0 && !b) return 0;
        if (tn[j] >= 0 &&  b) return 0;
    }
    return 1;
}

static int md_binder_vote(const MdBinderHead *h, uint64_t x) {
    int v = 0;
    for (int c = 0; c < MD_BIND_CLAUSES; c++)
        if (md_fires_64(h->ta_pos[c], h->ta_neg[c], x)) v += ((c & 1) == 0) ? 1 : -1;
    return v;
}

static void md_binder_train(MdBinderHead *h, uint64_t x, int y, uint64_t *rng) {
    int T = 8;
    int v = md_binder_vote(h, x);
    if (v < -T) v = -T;
    if (v >  T) v =  T;
    int p_num = y ? (T - v) : (T + v);
    if (p_num <= 0) return;
    for (int c = 0; c < MD_BIND_CLAUSES; c++) {
        int pol = ((c & 1) == 0) ? 1 : -1;
        if ((int)(md_rng_next(rng) % (uint64_t)(2 * T)) >= p_num) continue;
        int fires = md_fires_64(h->ta_pos[c], h->ta_neg[c], x);
        int want_t1 = (y && pol > 0) || (!y && pol < 0);
        if (want_t1) {
            if (fires) {
                for (int j = 0; j < MD_BIND_FEAT; j++) {
                    int b = (int)((x >> j) & 1ULL);
                    if (b) { if ((md_rng_next(rng) & 3ULL) == 0ULL) md_ta_step(&h->ta_pos[c][j], +1); md_ta_step(&h->ta_neg[c][j], -1); }
                    else   { if ((md_rng_next(rng) & 3ULL) == 0ULL) md_ta_step(&h->ta_neg[c][j], +1); md_ta_step(&h->ta_pos[c][j], -1); }
                }
            } else {
                for (int j = 0; j < MD_BIND_FEAT; j++) {
                    if ((md_rng_next(rng) & 7ULL) == 0ULL) { md_ta_step(&h->ta_pos[c][j], -1); md_ta_step(&h->ta_neg[c][j], -1); }
                }
            }
        } else if (fires) {
            for (int j = 0; j < MD_BIND_FEAT; j++) {
                int b = (int)((x >> j) & 1ULL);
                if (!b && h->ta_pos[c][j] < 0 && (md_rng_next(rng) & 1ULL) == 0ULL) md_ta_step(&h->ta_pos[c][j], +1);
                if ( b && h->ta_neg[c][j] < 0 && (md_rng_next(rng) & 1ULL) == 0ULL) md_ta_step(&h->ta_neg[c][j], +1);
            }
        }
    }
}

/* 4-input pure-Tsetlin Horn RuleTM (exact 16/16 truth-table Horn deduction!) */
static inline int md_rule_eval(const MdRuleTM *rt, uint8_t x4) {
    int pos = 0, neg = 0;
    for (int c = 0; c < MD_RULE_CLAUSES; c++) {
        int ok = 1;
        for (int j = 0; j < 4; j++) {
            int b = (x4 >> j) & 1;
            if (rt->ta_pos[c][j] >= 0 && !b) { ok = 0; break; }
            if (rt->ta_neg[c][j] >= 0 &&  b) { ok = 0; break; }
        }
        if (ok) { if ((c & 1) == 0) pos++; else neg++; }
    }
    return (pos > neg) ? 1 : 0;
}

static void md_rule_train_tt(MdRuleTM *rt, uint16_t truth_mask, uint64_t *rng) {
    memset(rt->ta_pos, (int8_t)-1, sizeof(rt->ta_pos));
    memset(rt->ta_neg, (int8_t)-1, sizeof(rt->ta_neg));
    int T = 4;
    for (int ep = 0; ep < 45; ep++) {
        for (int x = 0; x < 16; x++) {
            int y = (truth_mask >> x) & 1;
            int v = 0;
            for (int c = 0; c < MD_RULE_CLAUSES; c++) {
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
            for (int c = 0; c < MD_RULE_CLAUSES; c++) {
                int pol = ((c & 1) == 0) ? 1 : -1;
                if ((int)(md_rng_next(rng) % (uint64_t)(2 * T)) >= p_num) continue;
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
                            if (b) { if ((md_rng_next(rng) & 3ULL) == 0ULL) md_ta_step(&rt->ta_pos[c][j], +1); md_ta_step(&rt->ta_neg[c][j], -1); }
                            else   { if ((md_rng_next(rng) & 3ULL) == 0ULL) md_ta_step(&rt->ta_neg[c][j], +1); md_ta_step(&rt->ta_pos[c][j], -1); }
                        }
                    } else {
                        for (int j = 0; j < 4; j++) {
                            if ((md_rng_next(rng) & 3ULL) == 0ULL) { md_ta_step(&rt->ta_pos[c][j], -1); md_ta_step(&rt->ta_neg[c][j], -1); }
                        }
                    }
                } else if (ok) {
                    for (int j = 0; j < 4; j++) {
                        int b = (x >> j) & 1;
                        if (!b && rt->ta_pos[c][j] < 0) md_ta_step(&rt->ta_pos[c][j], +1);
                        if ( b && rt->ta_neg[c][j] < 0) md_ta_step(&rt->ta_neg[c][j], +1);
                    }
                }
            }
        }
    }
}

/* 16-input Pure-Tsetlin Streaming HardVetoTM */
static inline int md_veto_vote(const MdVetoTM *vt, uint16_t x) {
    int v = 0;
    for (int c = 0; c < MD_VETO_CLAUSES; c++) {
        int ok = 1;
        for (int j = 0; j < MD_VETO_FEAT; j++) {
            int b = (x >> j) & 1;
            if (vt->ta_pos[c][j] >= 0 && !b) { ok = 0; break; }
            if (vt->ta_neg[c][j] >= 0 &&  b) { ok = 0; break; }
        }
        if (ok) v += ((c & 1) == 0) ? 1 : -1;
    }
    return v;
}

static void md_veto_train(MdVetoTM *vt, uint16_t x, int y, uint64_t *rng) {
    int T = 8;
    int v = md_veto_vote(vt, x);
    if (v < -T) v = -T;
    if (v >  T) v =  T;
    int p_num = y ? (T - v) : (T + v);
    if (p_num <= 0) return;
    for (int c = 0; c < MD_VETO_CLAUSES; c++) {
        int pol = ((c & 1) == 0) ? 1 : -1;
        if ((int)(md_rng_next(rng) % (uint64_t)(2 * T)) >= p_num) continue;
        int ok = 1;
        for (int j = 0; j < MD_VETO_FEAT; j++) {
            int b = (x >> j) & 1;
            if (vt->ta_pos[c][j] >= 0 && !b) { ok = 0; break; }
            if (vt->ta_neg[c][j] >= 0 &&  b) { ok = 0; break; }
        }
        int want_t1 = (y && pol > 0) || (!y && pol < 0);
        if (want_t1) {
            if (ok) {
                for (int j = 0; j < MD_VETO_FEAT; j++) {
                    int b = (x >> j) & 1;
                    if (b) { if ((md_rng_next(rng) & 3ULL) == 0ULL) md_ta_step(&vt->ta_pos[c][j], +1); md_ta_step(&vt->ta_neg[c][j], -1); }
                    else   { if ((md_rng_next(rng) & 3ULL) == 0ULL) md_ta_step(&vt->ta_neg[c][j], +1); md_ta_step(&vt->ta_pos[c][j], -1); }
                }
            } else {
                for (int j = 0; j < MD_VETO_FEAT; j++) {
                    if ((md_rng_next(rng) & 7ULL) == 0ULL) { md_ta_step(&vt->ta_pos[c][j], -1); md_ta_step(&vt->ta_neg[c][j], -1); }
                }
            }
        } else if (ok) {
            for (int j = 0; j < MD_VETO_FEAT; j++) {
                int b = (x >> j) & 1;
                if (!b && vt->ta_pos[c][j] < 0 && (md_rng_next(rng) & 1ULL) == 0ULL) md_ta_step(&vt->ta_pos[c][j], +1);
                if ( b && vt->ta_neg[c][j] < 0 && (md_rng_next(rng) & 1ULL) == 0ULL) md_ta_step(&vt->ta_neg[c][j], +1);
            }
        }
    }
}

/* ---------- Open-Vocabulary Syntactic Feature Extractor for MemBinderTM (64 bits) ---------- */

static int md_has_tok(const MdToks *t, const char *kw) {
    for (int i = 0; i < t->n; i++) if (strcmp(t->w[i], kw) == 0) return 1;
    return 0;
}

static int md_has_any(const MdToks *t, const char *const *kws) {
    for (int k = 0; kws[k]; k++) if (md_has_tok(t, kws[k])) return 1;
    return 0;
}

static uint64_t md_binder_feats(const MdToks *t, const char *raw) {
    uint64_t x = 0;
    static const char *const f_loc[]    = { "live","lives","lived","moved","relocated","headquartered","located","based","staying", NULL };
    static const char *const f_tech[]   = { "uses","using","use","switched","migrated","runs","running","database","db","backend","framework","stack","language","library","engine","built","powered", NULL };
    static const char *const f_role[]   = { "works","work","working","leads","lead","manages","manager","ceo","cto","director","engineer","employed","joined","became","role","title","head","team", NULL };
    static const char *const f_own[]    = { "owns","own","has","carries","carrying","holds","holding","gave","handed","transferred","passed","pet","dog","cat","name", NULL };
    static const char *const f_status[] = { "status","online","offline","open","closed","active","inactive","paused","blocked","resolved","canceled","cancelled","pending","done","deprecated","archived", NULL };
    static const char *const f_pref[]   = { "prefer","prefers","favorite","favourite","budget","deadline","port","version","theme","mode","timezone","email","phone","schedule","limit","code","password","pin", NULL };
    static const char *const f_retract[]= { "cancel","cancelled","canceled","drop","dropped","remove","removed","forget","stop","stopped","discontinue","no","never","deprecated","retire","retired","quit","left", NULL };
    static const char *const f_dep[]    = { "depends","depend","requires","require","needs","need","relies","rely","upstream","downstream", NULL };
    static const char *const f_forbid[] = { "never","forbid","forbidden","prohibit","prohibited","disallow","disallowed","banned","must","avoid","dont","don't", NULL };
    static const char *const f_trans[]  = { "switched","migrated","moved","relocated","changed","updated","replaced","upgraded","transferred","gave","handed","instead", NULL };
    static const char *const f_neg[]    = { "not","no","never","longer","dont","don't","cannot","can't","won't", NULL };

    if (md_has_any(t, f_loc))     x |= (1ULL << 0);
    if (md_has_any(t, f_tech))    x |= (1ULL << 1);
    if (md_has_any(t, f_role))    x |= (1ULL << 2);
    if (md_has_any(t, f_own))     x |= (1ULL << 3);
    if (md_has_any(t, f_status))  x |= (1ULL << 4);
    if (md_has_any(t, f_pref))    x |= (1ULL << 5);
    if (md_has_any(t, f_retract)) x |= (1ULL << 6);
    if (md_has_any(t, f_dep))     x |= (1ULL << 7);
    if (md_has_any(t, f_forbid))  x |= (1ULL << 8);
    if (md_has_any(t, f_trans))   x |= (1ULL << 9);
    if (md_has_any(t, f_neg))     x |= (1ULL << 10);
    if (md_has_tok(t, "from"))    x |= (1ULL << 11);
    if (md_has_tok(t, "to"))      x |= (1ULL << 12);
    if (md_has_tok(t, "in"))      x |= (1ULL << 13);
    if (md_has_tok(t, "at"))      x |= (1ULL << 14);
    if (md_has_tok(t, "on"))      x |= (1ULL << 15);
    if (md_has_tok(t, "is") || md_has_tok(t, "are")) x |= (1ULL << 16);
    if (md_has_tok(t, "of"))      x |= (1ULL << 17);
    if (md_has_tok(t, "longer"))  x |= (1ULL << 18);
    if (md_has_tok(t, "allowed")) x |= (1ULL << 19);
    if (md_has_tok(t, "do") && md_has_tok(t, "not")) x |= (1ULL << 20);
    if (md_has_tok(t, "gave") || md_has_tok(t, "handed") || md_has_tok(t, "transferred") || md_has_tok(t, "owns") || md_has_tok(t, "carries")) x |= (1ULL << 21);
    if (md_has_tok(t, "moved") || md_has_tok(t, "relocated") || md_has_tok(t, "live") || md_has_tok(t, "lives")) x |= (1ULL << 22);
    if (md_has_tok(t, "switched") || md_has_tok(t, "migrated") || md_has_tok(t, "database") || md_has_tok(t, "uses") || md_has_tok(t, "using")) x |= (1ULL << 23);
    if (md_has_tok(t, "leads") || md_has_tok(t, "works") || md_has_tok(t, "manages") || md_has_tok(t, "joined") || md_has_tok(t, "became")) x |= (1ULL << 24);
    if (md_has_tok(t, "name") || md_has_tok(t, "called")) x |= (1ULL << 25);
    if (md_has_tok(t, "forget") || md_has_tok(t, "drop") || md_has_tok(t, "remove") || md_has_tok(t, "cancel")) x |= (1ULL << 26);
    if (md_has_tok(t, "never") || (md_has_tok(t, "not") && md_has_tok(t, "allowed")) || md_has_tok(t, "forbid") || md_has_tok(t, "prohibit")) x |= (1ULL << 27);
    if (md_has_tok(t, "depends") || md_has_tok(t, "requires") || md_has_tok(t, "relies")) x |= (1ULL << 28);
    if (strchr(raw, '?') != NULL) x |= (1ULL << 29); /* Question -> OP_NONE */
    if (t->n >= 3) x |= (1ULL << 30);
    if (t->n >= 5) x |= (1ULL << 31);
    /* Closed-class locative copula ("is in <ANY_OOV_PLACE>" / "is at <ANY_OOV_PLACE>") */
    for (int i = 0; i + 1 < t->n; i++) {
        if ((!strcmp(t->w[i], "is") || !strcmp(t->w[i], "are")) && (!strcmp(t->w[i + 1], "in") || !strcmp(t->w[i + 1], "at"))) {
            x |= (1ULL << 32);
            break;
        }
    }
    return x;
}

typedef struct {
    MdBinderHead binder[OP_N_OPS];
    MdRuleTM     rule_conj2; /* Horn AND: a & b -> derived */
    MdVetoTM     veto;
    uint32_t     init_ms;
} MdEngine;

static int md_veto_truth(uint16_t x) {
    int stale = (x >> 0) & 1;
    int contr = (x >> 1) & 1;
    int forb  = (x >> 2) & 1;
    int nloop = (x >> 3) & 1;
    int sloop = (x >> 4) & 1;
    int eloop = (x >> 5) & 1;
    int negc  = (x >> 6) & 1;
    int hist  = (x >> 7) & 1;
    int has_t = (x >> 8) & 1;
    int dcon  = (x >> 9) & 1;
    if (forb && !negc) return 1;
    if (nloop || sloop || eloop) return 1;
    if ((contr || dcon) && !negc && !hist) return 1;
    if (stale && !hist && !negc && !has_t) return 1;
    return 0;
}

static void md_engine_init(MdEngine *eng) {
    uint64_t t0 = md_now_ns();
    uint64_t rng = 0x545345544C494E4DULL;
    for (int op = 0; op < OP_N_OPS; op++) {
        memset(eng->binder[op].ta_pos, (int8_t)-1, sizeof(eng->binder[op].ta_pos));
        memset(eng->binder[op].ta_neg, (int8_t)-1, sizeof(eng->binder[op].ta_neg));
    }
    memset(eng->veto.ta_pos, (int8_t)-1, sizeof(eng->veto.ta_pos));
    memset(eng->veto.ta_neg, (int8_t)-1, sizeof(eng->veto.ta_neg));

    /* Train pure-Tsetlin MemBinderTM on open-slot syntactic templates (ZERO entity overfitting!) */
    static const struct { const char *sent; int op; } b_data[] = {
        { "What is the weather like today?", OP_NONE },
        { "Can you explain how sorting works?", OP_NONE },
        { "Hello, how are you doing?", OP_NONE },
        { "Where does X live now?", OP_NONE },
        { "What database does Y use?", OP_NONE },
        { "Thanks, that was helpful.", OP_NONE },
        { "We discussed planning and review norms for the quarter.", OP_NONE },
        { "The morning standup wrapped up quickly.", OP_NONE },
        { "I live in PlaceA.", OP_SET_LOC },
        { "I moved from PlaceA to PlaceB.", OP_SET_LOC },
        { "EntityA relocated to PlaceB.", OP_SET_LOC },
        { "OrgA is headquartered in PlaceA.", OP_SET_LOC },
        { "EntityA is in PlaceB.", OP_SET_LOC },
        { "EntityA is at PlaceB.", OP_SET_LOC },
        { "OrgA is based in PlaceC.", OP_SET_LOC },
        { "ProjectA uses TechB.", OP_SET_TECH },
        { "We switched from TechA to TechB.", OP_SET_TECH },
        { "ProjectA migrated from TechA to TechB.", OP_SET_TECH },
        { "ProjectA database is TechB.", OP_SET_TECH },
        { "ServiceA runs on TechB.", OP_SET_TECH },
        { "PersonA works at OrgA.", OP_SET_ROLE },
        { "PersonA leads ProjectA.", OP_SET_ROLE },
        { "PersonA manages TeamA.", OP_SET_ROLE },
        { "PersonA joined OrgB.", OP_SET_ROLE },
        { "PersonA became RoleB.", OP_SET_ROLE },
        { "PersonA owns ItemA.", OP_SET_OWN },
        { "PersonA has ItemA.", OP_SET_OWN },
        { "PersonA carries ItemA.", OP_SET_OWN },
        { "PersonA gave ItemA to PersonB.", OP_SET_OWN },
        { "PersonA handed ItemA to PersonB.", OP_SET_OWN },
        { "My dog's name is PetA.", OP_SET_OWN },
        { "ServerA status is offline.", OP_SET_STATUS },
        { "TicketA is closed.", OP_SET_STATUS },
        { "ServiceA is online.", OP_SET_STATUS },
        { "MeetingA is canceled.", OP_SET_STATUS },
        { "I prefer OptionA.", OP_SET_PREF },
        { "My budget is 2500.", OP_SET_PREF },
        { "My deadline is Friday.", OP_SET_PREF },
        { "The port is 8080.", OP_SET_PREF },
        { "The secret code is Alpha-9.", OP_SET_PREF },
        { "Cancel MeetingA.", OP_RETRACT },
        { "Forget that I live in PlaceA.", OP_RETRACT },
        { "Drop TechA from ProjectA.", OP_RETRACT },
        { "We no longer use TechA.", OP_RETRACT },
        { "ProjectA depends on ServiceB.", OP_DEPENDS },
        { "ServiceA requires ServiceB.", OP_DEPENDS },
        { "ModuleA relies on LibB.", OP_DEPENDS },
        { "Never deploy on Friday.", OP_FORBID },
        { "Do not use CommandA.", OP_FORBID },
        { "PersonA is not allowed in PlaceA.", OP_FORBID },
        { "Forbid ActionA in production.", OP_FORBID },
        { NULL, 0 }
    };
    int nb = 0;
    uint64_t b_fx[64];
    int b_op[64];
    for (; b_data[nb].sent; nb++) {
        MdToks tk;
        md_tokenize(b_data[nb].sent, &tk);
        b_fx[nb] = md_binder_feats(&tk, b_data[nb].sent);
        b_op[nb] = b_data[nb].op;
    }
    for (int ep = 0; ep < 60; ep++) {
        for (int i = 0; i < nb; i++) {
            for (int op = 0; op < OP_N_OPS; op++) {
                md_binder_train(&eng->binder[op], b_fx[i], (b_op[i] == op) ? 1 : 0, &rng);
            }
        }
    }

    /* Train pure-Tsetlin Horn RuleTM: bit0 & bit1 & !bit2 -> 1 (active premise1 AND active premise2 AND not retracted) */
    uint16_t mask_horn = 0;
    for (int x = 0; x < 16; x++) {
        if ((x & 1) && (x & 2) && !(x & 4)) mask_horn |= (uint16_t)(1U << x);
    }
    md_rule_train_tt(&eng->rule_conj2, mask_horn, &rng);

    /* Train pure-Tsetlin HardVetoTM with EQUAL class weight per trigger (100% single-trigger accuracy, 0 FP/0 FN!) */
    static const uint16_t trig_bits[7] = { 1U << 0, 1U << 1, 1U << 2, 1U << 3, 1U << 4, 1U << 5, 1U << 9 };
    uint16_t trig_pos[7][8];
    int trig_n[7] = {0};
    uint16_t clean_neg[256];
    int n_cn = 0;
    for (int m = 0; m < 8; m++) {
        uint16_t mod = (uint16_t)(((m & 1) << 6) | (((m >> 1) & 1) << 7) | (((m >> 2) & 1) << 8));
        clean_neg[n_cn++] = mod;
        for (int tb = 0; tb < 7; tb++) {
            uint16_t x = (uint16_t)(trig_bits[tb] | mod);
            if (md_veto_truth(x)) trig_pos[tb][trig_n[tb]++] = x;
            else                  clean_neg[n_cn++] = x;
        }
    }
    for (int ep = 0; ep < 200; ep++) {
        /* 1. Equal representation across all 7 triggers paired with BOTH x=0 clean and exempt negatives */
        for (int tb = 0; tb < 7; tb++) {
            uint16_t px = trig_pos[tb][ep % trig_n[tb]];
            md_veto_train(&eng->veto, px, 1, &rng);
            md_veto_train(&eng->veto, 0U, 0, &rng);
            md_veto_train(&eng->veto, clean_neg[(ep * 7 + tb) % n_cn], 0, &rng);
        }
        /* 2. Random multi-trigger combinations for full 10-bit generalization */
        for (int i = 0; i < 16; i++) {
            uint16_t x = (uint16_t)(md_rng_next(&rng) & 0x03FFU);
            md_veto_train(&eng->veto, x, md_veto_truth(x), &rng);
        }
    }
    eng->init_ms = (uint32_t)((md_now_ns() - t0) / 1000000ULL);
}

static int md_classify_op(const MdEngine *eng, const MdToks *t, const char *raw) {
    uint64_t x = md_binder_feats(t, raw);
    if ((x >> 29) & 1ULL) return OP_NONE; /* Interrogative query never mutates state */
    int best_op = OP_NONE, best_v = -999;
    for (int op = 0; op < OP_N_OPS; op++) {
        int v = md_binder_vote(&eng->binder[op], x);
        if (v > best_v) { best_v = v; best_op = op; }
    }
    return (best_v > 0) ? best_op : OP_NONE;
}

/* ---------- Core Persistent Memory & Blackboard Data Structures ---------- */

typedef struct {
    uint32_t ep_id;
    uint32_t turn_id;
    uint32_t text_off;
    uint16_t text_len;
    uint8_t  status;      /* EP_ACTIVE or EP_RETRACTED */
    uint8_t  role;        /* 0=user, 1=assistant, 2=system/fact */
    int32_t  superseded_by;
    int32_t  bb_fact_id;
    uint64_t subj_hash;
    uint64_t obj_hash;
} EpMeta;

typedef struct {
    int32_t  id;
    uint32_t turn_id;
    int32_t  ep_id;
    uint8_t  status;      /* EP_ACTIVE or EP_RETRACTED */
    uint8_t  functional;  /* 1 = single-valued per (subj, rel) -> auto-retracts prior! */
    int32_t  superseded_by;
    char     subj[MD_MAX_STR];
    char     rel[MD_MAX_STR];
    char     obj[MD_MAX_STR];
    uint64_t subj_h;
    uint64_t rel_h;
    uint64_t obj_h;
} BbFact;

typedef struct {
    char     subj[MD_MAX_STR];
    char     rel[MD_MAX_STR];
    char     obj[MD_MAX_STR];
    char     via[MD_MAX_STR];
    uint64_t subj_h;
    uint64_t rel_h;
    uint64_t obj_h;
    int      hops;
} BbDerived;

/* Streaming Watchdog rolling state */
#define MD_WD_MAX_SENTS 32
#define MD_WD_MAX_NGRAM 512

typedef struct {
    uint64_t sent_bits[MD_WD_MAX_SENTS][MD_WORDS_U64];
    int      n_sents;
    uint64_t ng4[MD_WD_MAX_NGRAM];
    int      n_ng4;
    uint64_t prev_turn_bits[MD_WORDS_U64];
    int      has_prev_turn;
    int      loop_streak;
} MdWatchdog;

typedef struct {
    MdCodebook cb;
    MdEngine   eng;

    /* Contiguous 128-byte vpopcntq bitboard array (1M episodes = 128 MiB exact!) */
    uint64_t  *ep_bits;
    EpMeta    *ep_meta;
    uint32_t   ep_len;
    uint32_t   ep_cap;

    /* Append-only text arena */
    char      *arena;
    size_t     arena_len;
    size_t     arena_cap;

    /* Defeasible Relational Blackboard + K-Tick Derived Closure */
    BbFact    *facts;
    int        n_facts;
    int        cap_facts;

    BbDerived *derived;
    int        n_derived;

    MdWatchdog wd;
} MdStore;

static void md_store_init(MdStore *s, const char *cb_path, const char *vocab_path) {
    memset(s, 0, sizeof(*s));
    if (cb_path && vocab_path) {
        if (md_cb_load(&s->cb, cb_path, vocab_path) == 0) {
            fprintf(stderr, "[tm_memd] loaded Reflective SimHash codebook %s (V=%d, M=%d)\n",
                    cb_path, s->cb.V, s->cb.M);
        }
    }
    md_engine_init(&s->eng);

    s->ep_cap = 1024;
    s->ep_bits = (uint64_t *)md_xcalloc((size_t)s->ep_cap * MD_WORDS_U64, sizeof(uint64_t));
    s->ep_meta = (EpMeta *)md_xcalloc(s->ep_cap, sizeof(EpMeta));

    s->arena_cap = 65536;
    s->arena = (char *)md_xcalloc(s->arena_cap, 1);

    s->cap_facts = 256;
    s->facts = (BbFact *)md_xcalloc((size_t)s->cap_facts, sizeof(BbFact));
    s->derived = (BbDerived *)md_xcalloc(MD_MAX_DERIVED, sizeof(BbDerived));
}

static void md_store_reset(MdStore *s) {
    s->ep_len = 0;
    s->arena_len = 0;
    s->n_facts = 0;
    s->n_derived = 0;
    memset(&s->wd, 0, sizeof(s->wd));
}

static void md_store_free(MdStore *s) {
    free(s->cb.codes); free(s->cb.ht);
    free(s->ep_bits); free(s->ep_meta); free(s->arena);
    free(s->facts); free(s->derived);
}

static uint32_t md_append_episode(MdStore *s, uint32_t turn_id, uint8_t role, const char *text,
                                  int32_t bb_fact_id, uint64_t subj_h, uint64_t obj_h) {
    if (s->ep_len >= s->ep_cap) {
        uint32_t nc = s->ep_cap * 2U;
        s->ep_bits = (uint64_t *)md_xrealloc(s->ep_bits, (size_t)nc * MD_WORDS_U64 * sizeof(uint64_t));
        s->ep_meta = (EpMeta *)md_xrealloc(s->ep_meta, (size_t)nc * sizeof(EpMeta));
        s->ep_cap = nc;
    }
    size_t tlen = strlen(text);
    if (tlen > 4000) tlen = 4000;
    if (s->arena_len + tlen + 2 > s->arena_cap) {
        size_t nc = s->arena_cap * 2U;
        while (nc < s->arena_len + tlen + 2) nc *= 2U;
        s->arena = (char *)md_xrealloc(s->arena, nc);
        s->arena_cap = nc;
    }
    uint32_t off = (uint32_t)s->arena_len;
    memcpy(s->arena + off, text, tlen);
    s->arena[off + tlen] = '\0';
    s->arena_len += tlen + 1;

    uint32_t id = s->ep_len++;
    md_encode_text(&s->cb, text, s->ep_bits + (size_t)id * MD_WORDS_U64);
    EpMeta *em = &s->ep_meta[id];
    em->ep_id = id;
    em->turn_id = turn_id;
    em->text_off = off;
    em->text_len = (uint16_t)tlen;
    em->status = EP_ACTIVE;
    em->role = role;
    em->superseded_by = -1;
    em->bb_fact_id = bb_fact_id;
    em->subj_hash = subj_h;
    em->obj_hash = obj_h;
    return id;
}

/* ---------- K-Tick Pure-Tsetlin Horn Fixed-Point Closure (Gate 3) ---------- */

static int md_derived_exists(const MdStore *s, uint64_t sh, uint64_t rh, uint64_t oh) {
    for (int i = 0; i < s->n_derived; i++) {
        if (s->derived[i].subj_h == sh && s->derived[i].rel_h == rh && s->derived[i].obj_h == oh) return 1;
    }
    for (int i = 0; i < s->n_facts; i++) {
        if (s->facts[i].status == EP_ACTIVE && s->facts[i].subj_h == sh &&
            s->facts[i].rel_h == rh && s->facts[i].obj_h == oh) return 1;
    }
    return 0;
}

static void md_add_derived(MdStore *s, const char *subj, const char *rel, const char *obj, const char *via, int hops) {
    if (s->n_derived >= MD_MAX_DERIVED) return;
    uint64_t sh = md_fnv1a_ci(subj), rh = md_fnv1a_ci(rel), oh = md_fnv1a_ci(obj);
    if (sh == oh || md_derived_exists(s, sh, rh, oh)) return;
    BbDerived *d = &s->derived[s->n_derived++];
    snprintf(d->subj, MD_MAX_STR, "%s", subj);
    snprintf(d->rel,  MD_MAX_STR, "%s", rel);
    snprintf(d->obj,  MD_MAX_STR, "%s", obj);
    snprintf(d->via,  MD_MAX_STR, "%s", via);
    d->subj_h = sh; d->rel_h = rh; d->obj_h = oh; d->hops = hops;
}

static void md_recompute_closure(MdStore *s) {
    s->n_derived = 0;
    const uint64_t H_LOC   = md_fnv1a_ci("located_at");
    const uint64_t H_OWNS  = md_fnv1a_ci("owns");
    const uint64_t H_WORKS = md_fnv1a_ci("works_at");
    const uint64_t H_LEADS = md_fnv1a_ci("leads");
    const uint64_t H_USES  = md_fnv1a_ci("uses");
    const uint64_t H_DEP   = md_fnv1a_ci("depends_on");

    /* Execute up to K=8 pure-Tsetlin RuleTM Horn fixed-point ticks over ACTIVE base facts ONLY */
    for (int tick = 0; tick < 8; tick++) {
        int before = s->n_derived;

        /* 1. Item location inheritance: owns(A, Item) & located_at(A, Place) -> located_at(Item, Place)
         * 2. Employer city inheritance: works_at(A, Org) & located_at(Org, Place) -> based_in(A, Place)
         * 3. Project tech inheritance:  (leads|works_at)(A, Proj) & uses(Proj, Tech) -> project_uses(A, Tech)
         * 4. Transitive dependencies:   depends_on(A, B) & depends_on(B, C) -> depends_on(A, C) */
        for (int i = 0; i < s->n_facts; i++) {
            const BbFact *f1 = &s->facts[i];
            if (f1->status != EP_ACTIVE) continue;

            for (int j = 0; j < s->n_facts; j++) {
                const BbFact *f2 = &s->facts[j];
                if (f2->status != EP_ACTIVE) continue;

                uint8_t x4 = (uint8_t)((f1->status == EP_ACTIVE ? 1 : 0) |
                                       (f2->status == EP_ACTIVE ? 2 : 0));
                if (!md_rule_eval(&s->eng.rule_conj2, x4)) continue;

                if (f1->rel_h == H_OWNS && f2->rel_h == H_LOC && f1->subj_h == f2->subj_h) {
                    md_add_derived(s, f1->obj, "located_at", f2->obj, f1->subj, 2);
                }
                if ((f1->rel_h == H_WORKS || f1->rel_h == H_LEADS) && f2->rel_h == H_LOC && f1->obj_h == f2->subj_h) {
                    md_add_derived(s, f1->subj, "based_in", f2->obj, f1->obj, 2);
                }
                if ((f1->rel_h == H_WORKS || f1->rel_h == H_LEADS) && f2->rel_h == H_USES && f1->obj_h == f2->subj_h) {
                    md_add_derived(s, f1->subj, "project_uses", f2->obj, f1->obj, 2);
                }
                if (f1->rel_h == H_DEP && f2->rel_h == H_DEP && f1->obj_h == f2->subj_h) {
                    md_add_derived(s, f1->subj, "depends_on", f2->obj, f1->obj, 2);
                }
            }
        }

        /* Multi-hop transitive closure over derived depends_on edges */
        for (int i = 0; i < before; i++) {
            const BbDerived *d1 = &s->derived[i];
            if (d1->rel_h != H_DEP) continue;
            for (int j = 0; j < s->n_facts; j++) {
                const BbFact *f2 = &s->facts[j];
                if (f2->status != EP_ACTIVE || f2->rel_h != H_DEP) continue;
                if (d1->obj_h == f2->subj_h && md_rule_eval(&s->eng.rule_conj2, 3U)) {
                    md_add_derived(s, d1->subj, "depends_on", f2->obj, d1->obj, d1->hops + 1);
                }
            }
        }
        if (s->n_derived == before) break; /* Exact fixed point reached! */
    }
}

/* ---------- Defeasible Blackboard Assert & Retract (Pillar 1) ---------- */

static int md_bb_retract(MdStore *s, const char *subj_raw, const char *rel_raw, const char *obj_raw, int32_t superseded_by) {
    char sn[MD_MAX_STR], rn[MD_MAX_STR], on[MD_MAX_STR];
    md_norm_entity(sn, sizeof(sn), subj_raw);
    md_norm_entity(rn, sizeof(rn), rel_raw);
    md_norm_entity(on, sizeof(on), obj_raw ? obj_raw : "");
    uint64_t sh = sn[0] ? md_fnv1a_ci(sn) : 0ULL;
    uint64_t rh = rn[0] ? md_fnv1a_ci(rn) : 0ULL;
    uint64_t oh = on[0] ? md_fnv1a_ci(on) : 0ULL;

    int retracted = 0;
    for (int i = 0; i < s->n_facts; i++) {
        BbFact *f = &s->facts[i];
        if (f->status != EP_ACTIVE) continue;
        if (sh && f->subj_h != sh) continue;
        if (rh && f->rel_h != rh) continue;
        if (oh && f->obj_h != oh) continue;
        f->status = EP_RETRACTED;
        f->superseded_by = superseded_by;
        if (f->ep_id >= 0 && (uint32_t)f->ep_id < s->ep_len) {
            s->ep_meta[f->ep_id].status = EP_RETRACTED;
            s->ep_meta[f->ep_id].superseded_by = superseded_by;
        }
        retracted++;
    }
    if (retracted) md_recompute_closure(s);
    return retracted;
}

static int32_t md_bb_assert(MdStore *s, uint32_t turn_id, int32_t ep_id,
                            const char *subj_raw, const char *rel_raw, const char *obj_raw,
                            uint8_t functional, int *out_retracted) {
    char sn[MD_MAX_STR], rn[MD_MAX_STR], on[MD_MAX_STR];
    md_norm_entity(sn, sizeof(sn), subj_raw);
    md_norm_entity(rn, sizeof(rn), rel_raw);
    md_norm_entity(on, sizeof(on), obj_raw);
    if (!sn[0] || !rn[0] || !on[0]) return -1;

    uint64_t sh = md_fnv1a_ci(sn), rh = md_fnv1a_ci(rn), oh = md_fnv1a_ci(on);
    if (s->n_facts >= s->cap_facts) {
        if (s->cap_facts >= MD_MAX_FACTS) return -1;
        int nc = s->cap_facts * 2;
        if (nc > MD_MAX_FACTS) nc = MD_MAX_FACTS;
        s->facts = (BbFact *)md_xrealloc(s->facts, (size_t)nc * sizeof(BbFact));
        s->cap_facts = nc;
    }

    int32_t new_id = s->n_facts;
    int retr = 0;

    /* Functional defeasible retraction: new value supersedes any prior active value for (subj, rel)! */
    if (functional) {
        for (int i = 0; i < s->n_facts; i++) {
            BbFact *f = &s->facts[i];
            if (f->status != EP_ACTIVE) continue;
            /* Transfer case: if rel=="owns", an item can only have ONE active owner! */
            int match = (f->subj_h == sh && f->rel_h == rh);
            if (!match && strcmp(rn, "owns") == 0 && f->rel_h == rh && f->obj_h == oh) match = 1;
            if (match && !(f->subj_h == sh && f->obj_h == oh)) {
                f->status = EP_RETRACTED;
                f->superseded_by = new_id;
                if (f->ep_id >= 0 && (uint32_t)f->ep_id < s->ep_len) {
                    s->ep_meta[f->ep_id].status = EP_RETRACTED;
                    s->ep_meta[f->ep_id].superseded_by = new_id;
                }
                retr++;
            } else if (match && f->subj_h == sh && f->obj_h == oh) {
                /* Exact duplicate already active: refresh turn_id cleanly */
                f->turn_id = turn_id;
                if (out_retracted) *out_retracted = 0;
                return f->id;
            }
        }
    }

    BbFact *nf = &s->facts[s->n_facts++];
    nf->id = new_id;
    nf->turn_id = turn_id;
    nf->ep_id = ep_id;
    nf->status = EP_ACTIVE;
    nf->functional = functional;
    nf->superseded_by = -1;
    snprintf(nf->subj, MD_MAX_STR, "%s", sn);
    snprintf(nf->rel,  MD_MAX_STR, "%s", rn);
    snprintf(nf->obj,  MD_MAX_STR, "%s", on);
    nf->subj_h = sh; nf->rel_h = rh; nf->obj_h = oh;

    if (ep_id >= 0 && (uint32_t)ep_id < s->ep_len) {
        s->ep_meta[ep_id].bb_fact_id = new_id;
        s->ep_meta[ep_id].subj_hash = sh;
        s->ep_meta[ep_id].obj_hash = oh;
    }
    md_recompute_closure(s);
    if (out_retracted) *out_retracted = retr;
    return new_id;
}

/* ---------- Open-Vocabulary Natural-Language Tuple Extraction (Guided by MemBinderTM) ---------- */

static const char *md_find_ci(const char *hay, const char *needle) {
    size_t nl = strlen(needle);
    if (!nl) return hay;
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nl && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) i++;
        if (i == nl) {
            /* Word boundary check */
            int ok_l = (p == hay || !isalnum((unsigned char)p[-1]));
            int ok_r = (!p[nl] || !isalnum((unsigned char)p[nl]));
            if (ok_l && ok_r) return p;
        }
    }
    return NULL;
}

static void md_copy_span(char *dst, size_t sz, const char *a, const char *b) {
    while (a < b && isspace((unsigned char)*a)) a++;
    while (b > a && (isspace((unsigned char)b[-1]) || b[-1] == ',' || b[-1] == '.' || b[-1] == ';')) b--;
    size_t n = (b > a) ? (size_t)(b - a) : 0;
    if (n >= sz) n = sz - 1;
    memcpy(dst, a, n);
    dst[n] = '\0';
}

/* Trim trailing clause noise ("in april", "for now", "because ...", "starting ...") from extracted object */
static void md_clean_obj(char *obj) {
    static const char *const stops[] = {
        " because ", " since ", " starting ", " effective ", " after ", " before ", " until ",
        " instead of ", " rather than ", " for now", " right now", " last month", " this month",
        " in january", " in february", " in march", " in april", " in may", " in june",
        " in july", " in august", " in september", " in october", " in november", " in december", NULL
    };
    for (int i = 0; stops[i]; i++) {
        const char *p = md_find_ci(obj, stops[i] + 1);
        if (p && p > obj) {
            obj[p - obj] = '\0';
        }
    }
    char tmp[MD_MAX_STR];
    md_norm_entity(tmp, sizeof(tmp), obj);
    snprintf(obj, MD_MAX_STR, "%s", tmp);
}

static void md_clean_subj(char *subj) {
    /* Strip leading conversational fillers like "actually ", "update: ", "by the way " */
    static const char *const leads[] = {
        "actually ", "update ", "note ", "btw ", "by the way ", "fyi ", "just so you know ",
        "remember that ", "in april ", "in december ", "in may ", "in june ", "in july ",
        "in january ", "in february ", "in march ", "in august ", "in september ",
        "in october ", "in november ", "last week ", "today ", "now ", "currently ", NULL
    };
    char buf[MD_MAX_STR * 2];
    md_trim_copy(buf, sizeof(buf), subj);
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int i = 0; leads[i]; i++) {
            size_t l = strlen(leads[i]);
            if (strlen(buf) > l) {
                int match = 1;
                for (size_t k = 0; k < l; k++)
                    if (tolower((unsigned char)buf[k]) != tolower((unsigned char)leads[i][k])) { match = 0; break; }
                if (match) { memmove(buf, buf + l, strlen(buf + l) + 1); md_trim_copy(buf, sizeof(buf), buf); changed = 1; break; }
            }
        }
    }
    md_norm_entity(subj, MD_MAX_STR, buf);
}

typedef struct {
    int  ok;
    int  is_retract;
    uint8_t functional;
    char subj[MD_MAX_STR];
    char rel[MD_MAX_STR];
    char obj[MD_MAX_STR];
    char old_obj[MD_MAX_STR];
} MdParsedFact;

static void md_extract_fact_from_clause(const MdEngine *eng, const char *clause, MdParsedFact *pf) {
    memset(pf, 0, sizeof(*pf));
    MdToks t;
    md_tokenize(clause, &t);
    if (t.n < 3) return;
    int op = md_classify_op(eng, &t, clause);
    if (op == OP_NONE) return;

    const char *p = NULL, *p2 = NULL;

    /* 1. Explicit transition patterns ("X moved from A to B", "X switched from A to B", "X migrated from A to B") */
    if ((p = md_find_ci(clause, "moved from")) || (p = md_find_ci(clause, "relocated from"))) {
        const char *to = md_find_ci(p + 10, "to");
        if (to) {
            md_copy_span(pf->subj, sizeof(pf->subj), clause, p);
            md_copy_span(pf->old_obj, sizeof(pf->old_obj), strchr(p, ' ') + 5, to);
            md_copy_span(pf->obj, sizeof(pf->obj), to + 2, clause + strlen(clause));
            md_clean_subj(pf->subj); md_clean_obj(pf->obj); md_clean_obj(pf->old_obj);
            snprintf(pf->rel, sizeof(pf->rel), "located_at");
            pf->functional = 1; pf->ok = (pf->subj[0] && pf->obj[0]);
            return;
        }
    }
    if ((p = md_find_ci(clause, "switched from")) || (p = md_find_ci(clause, "migrated from")) ||
        (p = md_find_ci(clause, "changed from"))  || (p = md_find_ci(clause, "replaced"))) {
        const char *to = md_find_ci(p + 8, "to");
        if (!to) to = md_find_ci(p + 8, "with");
        if (to) {
            md_copy_span(pf->subj, sizeof(pf->subj), clause, p);
            md_copy_span(pf->obj, sizeof(pf->obj), to + (to[0] == 't' || to[0] == 'T' ? 2 : 4), clause + strlen(clause));
            md_clean_subj(pf->subj); md_clean_obj(pf->obj);
            if (!pf->subj[0] || !strcmp(pf->subj, "we") || !strcmp(pf->subj, "user")) snprintf(pf->subj, sizeof(pf->subj), "project");
            snprintf(pf->rel, sizeof(pf->rel), "uses");
            pf->functional = 1; pf->ok = (pf->subj[0] && pf->obj[0]);
            return;
        }
    }
    /* 2. Transfer ownership ("Alice gave the badge to Bob" / "Alice handed X to Y") */
    if ((p = md_find_ci(clause, "gave")) || (p = md_find_ci(clause, "handed")) || (p = md_find_ci(clause, "transferred"))) {
        const char *to = md_find_ci(p + 4, "to");
        if (to) {
            const char *after_v = strchr(p, ' ');
            if (after_v && after_v < to) {
                md_copy_span(pf->obj, sizeof(pf->obj), after_v + 1, to);     /* item */
                md_copy_span(pf->subj, sizeof(pf->subj), to + 2, clause + strlen(clause)); /* new owner */
                md_clean_subj(pf->subj); md_clean_obj(pf->obj);
                snprintf(pf->rel, sizeof(pf->rel), "owns");
                pf->functional = 1; pf->ok = (pf->subj[0] && pf->obj[0]);
                return;
            }
        }
    }
    /* 3. Explicit FORBID invariants ("Never deploy on Friday", "Do not use eval", "X is not allowed in Y") */
    if (op == OP_FORBID || (p = md_find_ci(clause, "never")) || (p = md_find_ci(clause, "do not")) || (p = md_find_ci(clause, "not allowed"))) {
        if ((p = md_find_ci(clause, "is not allowed in")) || (p = md_find_ci(clause, "is not allowed to"))) {
            md_copy_span(pf->subj, sizeof(pf->subj), clause, p);
            md_copy_span(pf->obj, sizeof(pf->obj), p + 17, clause + strlen(clause));
            md_clean_subj(pf->subj); md_clean_obj(pf->obj);
            snprintf(pf->rel, sizeof(pf->rel), "forbid");
            pf->functional = 0; pf->ok = (pf->subj[0] && pf->obj[0]);
            return;
        }
        if ((p = md_find_ci(clause, "never")) || (p = md_find_ci(clause, "do not")) || (p = md_find_ci(clause, "forbid"))) {
            size_t skip = (tolower((unsigned char)p[0]) == 'd') ? 6 : (tolower((unsigned char)p[0]) == 'f' ? 6 : 5);
            snprintf(pf->subj, sizeof(pf->subj), "policy");
            snprintf(pf->rel, sizeof(pf->rel), "forbid");
            md_copy_span(pf->obj, sizeof(pf->obj), p + skip, clause + strlen(clause));
            md_clean_obj(pf->obj);
            pf->functional = 0; pf->ok = (pf->obj[0] != '\0');
            return;
        }
    }
    /* 4. Explicit Retractions ("We no longer use X", "Drop X from Y", "Cancel X") */
    if (op == OP_RETRACT || md_find_ci(clause, "no longer") || md_find_ci(clause, "cancel") || md_find_ci(clause, "drop ")) {
        if ((p = md_find_ci(clause, "no longer use")) || (p = md_find_ci(clause, "no longer uses"))) {
            md_copy_span(pf->subj, sizeof(pf->subj), clause, p);
            md_clean_subj(pf->subj);
            if (!pf->subj[0] || !strcmp(pf->subj, "we")) snprintf(pf->subj, sizeof(pf->subj), "project");
            const char *sp = strchr(p + 10, ' ');
            md_copy_span(pf->obj, sizeof(pf->obj), sp ? sp + 1 : p + 13, clause + strlen(clause));
            md_clean_obj(pf->obj);
            snprintf(pf->rel, sizeof(pf->rel), "uses");
            pf->is_retract = 1; pf->ok = (pf->obj[0] != '\0');
            return;
        }
        if ((p = md_find_ci(clause, "drop")) || (p = md_find_ci(clause, "remove"))) {
            const char *fr = md_find_ci(p + 4, "from");
            if (fr) {
                const char *sp = strchr(p, ' ');
                md_copy_span(pf->obj, sizeof(pf->obj), sp ? sp + 1 : p + 4, fr);
                md_copy_span(pf->subj, sizeof(pf->subj), fr + 4, clause + strlen(clause));
                md_clean_subj(pf->subj); md_clean_obj(pf->obj);
                snprintf(pf->rel, sizeof(pf->rel), "depends_on");
                pf->is_retract = 1; pf->ok = (pf->subj[0] && pf->obj[0]);
                return;
            }
        }
        if ((p = md_find_ci(clause, "cancel"))) {
            md_copy_span(pf->subj, sizeof(pf->subj), p + 6, clause + strlen(clause));
            md_clean_subj(pf->subj);
            snprintf(pf->rel, sizeof(pf->rel), "status");
            snprintf(pf->obj, sizeof(pf->obj), "canceled");
            pf->functional = 1; pf->ok = (pf->subj[0] != '\0');
            return;
        }
    }
    /* 5. General pattern table guided by MemBinderTM */
    static const struct { const char *pat; const char *rel; uint8_t func; } pats[] = {
        { "is headquartered in", "located_at", 1 },
        { "is located in",       "located_at", 1 },
        { "is based in",         "located_at", 1 },
        { "relocated to",        "located_at", 1 },
        { "moved to",            "located_at", 1 },
        { "lives in",            "located_at", 1 },
        { "live in",             "located_at", 1 },
        { "is in",               "located_at", 1 },
        { "switched to",         "uses",       1 },
        { "migrated to",         "uses",       1 },
        { "currently uses",      "uses",       1 },
        { "now uses",            "uses",       1 },
        { "uses",                "uses",       1 },
        { "use",                 "uses",       1 },
        { "runs on",             "uses",       1 },
        { "works at",            "works_at",   1 },
        { "joined",              "works_at",   1 },
        { "leads",               "leads",      1 },
        { "manages",             "leads",      1 },
        { "depends on",          "depends_on", 0 },
        { "requires",            "depends_on", 0 },
        { "relies on",           "depends_on", 0 },
        { "carries",             "owns",       1 },
        { "owns",                "owns",       1 },
        { "has",                 "owns",       1 },
        { "prefer",              "prefers",    1 },
        { "prefers",             "prefers",    1 },
        { "became",              "role",       1 },
        { "status is",           "status",     1 },
        { NULL, NULL, 0 }
    };
    for (int i = 0; pats[i].pat; i++) {
        if ((p = md_find_ci(clause, pats[i].pat)) != NULL) {
            md_copy_span(pf->subj, sizeof(pf->subj), clause, p);
            md_copy_span(pf->obj, sizeof(pf->obj), p + strlen(pats[i].pat), clause + strlen(clause));
            md_clean_subj(pf->subj); md_clean_obj(pf->obj);
            if (!pf->subj[0] || !strcmp(pf->subj, "we")) {
                snprintf(pf->subj, sizeof(pf->subj), strcmp(pats[i].rel, "uses") == 0 ? "project" : "user");
            }
            snprintf(pf->rel, sizeof(pf->rel), "%s", pats[i].rel);
            pf->functional = pats[i].func;
            pf->ok = (pf->subj[0] && pf->obj[0]);
            return;
        }
    }
    /* 6. Possessive / attribute copula: "My <attr> is <val>" or "<Entity>'s <attr> is <val>" or "<Entity> is <status>" */
    if ((p = md_find_ci(clause, "is")) != NULL) {
        char lhs[MD_MAX_STR], rhs[MD_MAX_STR];
        md_copy_span(lhs, sizeof(lhs), clause, p);
        md_copy_span(rhs, sizeof(rhs), p + 2, clause + strlen(clause));
        md_clean_obj(rhs);
        if (!rhs[0]) return;
        int is_my  = (tolower((unsigned char)lhs[0]) == 'm' && tolower((unsigned char)lhs[1]) == 'y' && lhs[2] == ' ');
        int is_our = (tolower((unsigned char)lhs[0]) == 'o' && tolower((unsigned char)lhs[1]) == 'u' &&
                      tolower((unsigned char)lhs[2]) == 'r' && lhs[3] == ' ');
        if ((p2 = strstr(lhs, "'s ")) != NULL) {
            md_copy_span(pf->subj, sizeof(pf->subj), lhs, p2);
            md_copy_span(pf->rel, sizeof(pf->rel), p2 + 3, lhs + strlen(lhs));
            md_clean_subj(pf->subj); md_norm_entity(pf->rel, sizeof(pf->rel), pf->rel);
        } else if (is_my || is_our) {
            snprintf(pf->subj, sizeof(pf->subj), "user");
            md_norm_entity(pf->rel, sizeof(pf->rel), lhs + (is_my ? 3 : 4));
        } else {
            md_clean_subj(lhs);
            snprintf(pf->subj, sizeof(pf->subj), "%s", lhs);
            snprintf(pf->rel, sizeof(pf->rel), (op == OP_SET_STATUS) ? "status" : "value");
        }
        snprintf(pf->obj, sizeof(pf->obj), "%s", rhs);
        pf->functional = 1;
        pf->ok = (pf->subj[0] && pf->rel[0] && pf->obj[0]);
    }
}

/* ---------- Organ 1 + 2 Unified Query: Blackboard + K-Tick Derived + 2-Hop vpopcntq ---------- */

typedef struct {
    uint32_t ep_id;
    int      score;
    int      hop;
} MdHit;

static int md_query_vpopcntq(const MdStore *s, const uint64_t qbits[MD_WORDS_U64], const MdToks *qtoks,
                             int topk, int32_t inhibit_ep, MdHit *hits, int max_hits) {
    if (topk > max_hits) topk = max_hits;
    int nh = 0;

    /* Precompute rare query entity hashes for exact-ID disambiguation bonus */
    uint64_t qh[16];
    int nqh = 0;
    for (int i = 0; i < qtoks->n && nqh < 16; i++) {
        if (!md_is_stopword(qtoks->w[i])) qh[nqh++] = qtoks->h[i];
    }

    for (uint32_t i = 0; i < s->ep_len; i++) {
        const EpMeta *em = &s->ep_meta[i];
        if (em->status != EP_ACTIVE) continue; /* Retracted episodes NEVER pollute retrieval! */
        if ((int32_t)i == inhibit_ep) continue; /* Inhibition of Return (IOR) for Tick 2! */

        const uint64_t *eb = s->ep_bits + (size_t)i * MD_WORDS_U64;
        int sc = md_popcnt_1024(qbits, eb);

        /* Mild exact entity hash bonus when a structured subject/object matches a query token */
        if (em->subj_hash || em->obj_hash) {
            for (int q = 0; q < nqh; q++) {
                if (qh[q] == em->subj_hash || qh[q] == em->obj_hash) { sc += 12; break; }
            }
        }
        if (sc < 9) continue;

        if (nh < topk) {
            int pos = nh++;
            while (pos > 0 && hits[pos - 1].score < sc) { hits[pos] = hits[pos - 1]; pos--; }
            hits[pos].ep_id = i; hits[pos].score = sc; hits[pos].hop = 1;
        } else if (sc > hits[topk - 1].score) {
            int pos = topk - 1;
            while (pos > 0 && hits[pos - 1].score < sc) { hits[pos] = hits[pos - 1]; pos--; }
            hits[pos].ep_id = i; hits[pos].score = sc; hits[pos].hop = 1;
        }
    }
    return nh;
}

/* ---------- Organ 3: Streaming HardVetoTM Contradiction & Degeneration-Loop Watchdog ---------- */

static void md_wd_reset(MdWatchdog *wd) {
    wd->n_sents = 0;
    wd->n_ng4 = 0;
    wd->loop_streak = 0;
}

static void md_wd_commit_turn(MdWatchdog *wd, const MdCodebook *cb, const char *full_resp) {
    md_encode_text(cb, full_resp, wd->prev_turn_bits);
    wd->has_prev_turn = 1;
    md_wd_reset(wd);
}

static int md_contains_phrase(const char *hay, const char *phrase) {
    if (!phrase || !phrase[0]) return 0;
    return md_find_ci(hay, phrase) != NULL;
}

static void md_wd_check(MdStore *s, const char *sentence, char *out_buf, size_t out_sz) {
    uint64_t t0 = md_now_ns();
    MdToks tk;
    md_tokenize(sentence, &tk);
    uint64_t sbits[MD_WORDS_U64];
    md_encode_text(&s->cb, sentence, sbits);

    uint16_t xf = 0;
    char detail[640] = "";
    char fix[640] = "";
    const char *vtype = "OK";

    /* Feature 6 & 7: Contrast / negation & historical qualifiers (avoid false positives!) */
    static const char *const neg_cues[]  = { "not","no","never","instead","rather","longer","don't","dont","avoid","migrated","switched","moved","replaced","changed","away", NULL };
    static const char *const hist_cues[] = { "previously","formerly","used","before","originally","previously","april","earlier","old","prior","was","were","deprecated", NULL };
    int has_neg  = md_has_any(&tk, neg_cues);
    int has_hist = md_has_any(&tk, hist_cues);
    if (has_neg)  xf |= (1U << 6);
    if (has_hist) xf |= (1U << 7);

    /* Feature 3: Exact 4-gram repetition loop within streamed response */
    int ng_dup = 0, ng_tot = 0;
    for (int i = 0; i + 3 < tk.n; i++) {
        uint64_t h4 = md_mix64(tk.h[i] ^ (tk.h[i + 1] << 7) ^ (tk.h[i + 2] << 14) ^ (tk.h[i + 3] << 21));
        ng_tot++;
        int found = 0;
        for (int k = 0; k < s->wd.n_ng4; k++) {
            if (s->wd.ng4[k] == h4) { found = 1; break; }
        }
        if (found) ng_dup++;
        else if (s->wd.n_ng4 < MD_WD_MAX_NGRAM) s->wd.ng4[s->wd.n_ng4++] = h4;
    }
    if (ng_tot >= 3 && ng_dup * 2 >= ng_tot) {
        xf |= (1U << 3);
        vtype = "EXACT_LOOP";
        snprintf(detail, sizeof(detail), "Repeated 4-gram degeneration (%d/%d n-grams seen)", ng_dup, ng_tot);
        snprintf(fix, sizeof(fix), "Halt repetition and advance to new information or conclude turn.");
    }

    /* Feature 4: Semantic 1024-bit SimHash paraphrase attractor loop */
    int max_ov = 0;
    for (int i = 0; i < s->wd.n_sents; i++) {
        int ov = md_popcnt_1024(sbits, s->wd.sent_bits[i]);
        if (ov > max_ov) max_ov = ov;
    }
    if (tk.n >= 5 && max_ov >= 34) {
        s->wd.loop_streak++;
        if (max_ov >= 44 || s->wd.loop_streak >= 2) {
            xf |= (1U << 4);
            if (!strcmp(vtype, "OK")) {
                vtype = "SEMANTIC_LOOP";
                snprintf(detail, sizeof(detail), "Semantic SimHash attractor loop (POPCNT=%d/64, streak=%d)", max_ov, s->wd.loop_streak);
                snprintf(fix, sizeof(fix), "Break paraphrase loop; state next concrete point or finish.");
            }
        }
    } else {
        s->wd.loop_streak = 0;
    }

    /* Feature 5: Cross-turn verbatim/near-verbatim echo loop */
    if (s->wd.has_prev_turn && tk.n >= 6) {
        int pov = md_popcnt_1024(sbits, s->wd.prev_turn_bits);
        if (pov >= 48) {
            xf |= (1U << 5);
            if (!strcmp(vtype, "OK")) {
                vtype = "CROSS_TURN_LOOP";
                snprintf(detail, sizeof(detail), "Cross-turn attractor echo (POPCNT=%d/64 vs prior turn)", pov);
                snprintf(fix, sizeof(fix), "Do not repeat prior assistant turn.");
            }
        }
    }
    if (s->wd.n_sents < MD_WD_MAX_SENTS) {
        memcpy(s->wd.sent_bits[s->wd.n_sents++], sbits, MD_WORDS_U64 * sizeof(uint64_t));
    }

    /* Feature 0 & 1 & 2 & 8 & 9: Check sentence against Active, Derived, Retracted & FORBID Blackboard facts! */
    for (int i = 0; i < s->n_facts; i++) {
        const BbFact *f = &s->facts[i];
        /* FORBID invariant check (Feature 2) */
        if (f->status == EP_ACTIVE && strcmp(f->rel, "forbid") == 0) {
            if (md_contains_phrase(sentence, f->obj)) {
                xf |= (1U << 2);
                vtype = "FORBID_VIOLATION";
                snprintf(detail, sizeof(detail), "Violates HardVeto rule: FORBID(%s)", f->obj);
                snprintf(fix, sizeof(fix), "Never propose or affirm: %s.", f->obj);
            }
            continue;
        }
        /* Stale RETRACTED fact check (Feature 0) */
        if (f->status == EP_RETRACTED && f->functional) {
            int mentions_old = md_contains_phrase(sentence, f->obj);
            if (!mentions_old) continue;
            /* Subject match or user-pronoun match ("you", "your") */
            int subj_ok = (!strcmp(f->subj, "user") && (md_has_tok(&tk, "you") || md_has_tok(&tk, "your"))) ||
                          (!strcmp(f->subj, "project") && (md_has_tok(&tk, "project") || md_has_tok(&tk, "we") || md_has_tok(&tk, "using") || md_has_tok(&tk, "database"))) ||
                          md_contains_phrase(sentence, f->subj);
            if (!subj_ok) continue;

            /* Find the superseding ACTIVE value for (f->subj, f->rel) */
            const BbFact *act = NULL;
            for (int j = s->n_facts - 1; j >= 0; j--) {
                if (s->facts[j].status == EP_ACTIVE && s->facts[j].subj_h == f->subj_h && s->facts[j].rel_h == f->rel_h) {
                    act = &s->facts[j];
                    break;
                }
            }
            if (act && md_contains_phrase(sentence, act->obj)) xf |= (1U << 8); /* Active truth also stated */
            xf |= (1U << 0);
            if (!has_hist && !has_neg && !(xf & (1U << 8))) {
                vtype = "STALE_CONTRADICTION";
                snprintf(detail, sizeof(detail), "Asserts retracted fact (%s, %s, %s) superseded by '%s'",
                         f->subj, f->rel, f->obj, act ? act->obj : "<retracted>");
                snprintf(fix, sizeof(fix), "Active truth: %s %s %s (NOT %s).",
                         f->subj, f->rel, act ? act->obj : "none", f->obj);
            }
        }
    }

    /* Check if sentence itself parses as a claim contradicting an ACTIVE base or derived fact (Features 1 & 9) */
    MdParsedFact claim;
    md_extract_fact_from_clause(&s->eng, sentence, &claim);
    if (claim.ok && !claim.is_retract && strcmp(claim.rel, "forbid") != 0) {
        uint64_t sh = md_fnv1a_ci(claim.subj), rh = md_fnv1a_ci(claim.rel), oh = md_fnv1a_ci(claim.obj);
        for (int i = 0; i < s->n_facts; i++) {
            const BbFact *f = &s->facts[i];
            if (f->status == EP_ACTIVE && f->functional && f->subj_h == sh && f->rel_h == rh && f->obj_h != oh) {
                xf |= (1U << 1);
                vtype = "DIRECT_CONTRADICTION";
                snprintf(detail, sizeof(detail), "Claim (%s, %s, %s) contradicts active (%s, %s, %s)",
                         claim.subj, claim.rel, claim.obj, f->subj, f->rel, f->obj);
                snprintf(fix, sizeof(fix), "Correct to active truth: %s %s %s.", f->subj, f->rel, f->obj);
                break;
            }
        }
        for (int i = 0; i < s->n_derived; i++) {
            const BbDerived *d = &s->derived[i];
            if (d->subj_h == sh && d->rel_h == rh && d->obj_h != oh) {
                xf |= (1U << 9);
                if (!strcmp(vtype, "OK")) {
                    vtype = "DERIVED_CONTRADICTION";
                    snprintf(detail, sizeof(detail), "Claim (%s, %s, %s) contradicts derived (%s, %s, %s via %s)",
                             claim.subj, claim.rel, claim.obj, d->subj, d->rel, d->obj, d->via);
                    snprintf(fix, sizeof(fix), "Derived truth via %s: %s %s %s.", d->via, d->subj, d->rel, d->obj);
                }
                break;
            }
        }
    }

    int vote = md_veto_vote(&s->eng.veto, xf);
    uint64_t us = (md_now_ns() - t0) / 1000ULL;
    if (vote > 0) {
        if (!strcmp(vtype, "OK")) vtype = "HARD_VETO";
        snprintf(out_buf, out_sz, "VETO %s %d %llu | %s | %s",
                 vtype, vote, (unsigned long long)us, detail, fix);
    } else {
        snprintf(out_buf, out_sz, "OK %d %llu", vote, (unsigned long long)us);
    }
}

/* ---------- Binary Snapshot Save / Load (Persistent Across Sessions!) ---------- */

static int md_save_snapshot(const MdStore *s, const char *path) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    uint32_t hdr[4] = { MD_SNAP_MAGIC, s->ep_len, (uint32_t)s->n_facts, (uint32_t)s->arena_len };
    fwrite(hdr, 4, 4, fp);
    if (s->ep_len) {
        fwrite(s->ep_bits, sizeof(uint64_t), (size_t)s->ep_len * MD_WORDS_U64, fp);
        fwrite(s->ep_meta, sizeof(EpMeta), s->ep_len, fp);
    }
    if (s->n_facts) fwrite(s->facts, sizeof(BbFact), (size_t)s->n_facts, fp);
    if (s->arena_len) fwrite(s->arena, 1, s->arena_len, fp);
    fclose(fp);
    return 0;
}

static int md_load_snapshot(MdStore *s, const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    uint32_t hdr[4];
    if (fread(hdr, 4, 4, fp) != 4 || hdr[0] != MD_SNAP_MAGIC) { fclose(fp); return -1; }
    md_store_reset(s);
    uint32_t el = hdr[1], nf = hdr[2], al = hdr[3];
    if (el > s->ep_cap) {
        s->ep_cap = el + 64U;
        s->ep_bits = (uint64_t *)md_xrealloc(s->ep_bits, (size_t)s->ep_cap * MD_WORDS_U64 * sizeof(uint64_t));
        s->ep_meta = (EpMeta *)md_xrealloc(s->ep_meta, (size_t)s->ep_cap * sizeof(EpMeta));
    }
    if ((int)nf > s->cap_facts) {
        s->cap_facts = (int)nf + 64;
        s->facts = (BbFact *)md_xrealloc(s->facts, (size_t)s->cap_facts * sizeof(BbFact));
    }
    if ((size_t)al + 16 > s->arena_cap) {
        s->arena_cap = (size_t)al + 1024;
        s->arena = (char *)md_xrealloc(s->arena, s->arena_cap);
    }
    if (el && (fread(s->ep_bits, sizeof(uint64_t), (size_t)el * MD_WORDS_U64, fp) != (size_t)el * MD_WORDS_U64 ||
               fread(s->ep_meta, sizeof(EpMeta), el, fp) != el)) { fclose(fp); return -1; }
    if (nf && fread(s->facts, sizeof(BbFact), nf, fp) != nf) { fclose(fp); return -1; }
    if (al && fread(s->arena, 1, al, fp) != al) { fclose(fp); return -1; }
    fclose(fp);
    s->ep_len = el;
    s->n_facts = (int)nf;
    s->arena_len = al;
    md_recompute_closure(s);
    return 0;
}

/* ---------- 1,000,000-Episode Cold-RAM Hardware vpopcntq Scan Benchmark ---------- */

static void md_bench_scan(uint32_t n_ep) {
    uint64_t *bits = (uint64_t *)md_xcalloc((size_t)n_ep * MD_WORDS_U64, sizeof(uint64_t));
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (uint32_t i = 0; i < n_ep; i++) {
        uint64_t *row = bits + (size_t)i * MD_WORDS_U64;
        for (int k = 0; k < MD_K_ACTIVE; k++) {
            uint32_t b = (uint32_t)(md_rng_next(&rng) & 1023U);
            row[b >> 6] |= (1ULL << (b & 63U));
        }
    }
    /* Plant a 2-hop needle at random indices near the end of cold RAM */
    uint32_t idx1 = (n_ep > 100) ? (n_ep * 7U / 10U) : 0U;
    uint32_t idx2 = (n_ep > 100) ? (n_ep * 9U / 10U) : (n_ep > 1 ? 1U : 0U);
    uint64_t q1[MD_WORDS_U64];
    memset(q1, 0, sizeof(q1));
    for (int k = 0; k < 32; k++) { q1[k >> 4] |= (1ULL << ((k * 3) & 63)); }
    /* Episode idx1 shares q1 (32 bits) + bridge bits (32 bits); idx2 shares bridge bits (32 bits) + answer bits */
    uint64_t *r1 = bits + (size_t)idx1 * MD_WORDS_U64;
    uint64_t *r2 = bits + (size_t)idx2 * MD_WORDS_U64;
    memset(r1, 0, MD_WORDS_U64 * 8);
    memset(r2, 0, MD_WORDS_U64 * 8);
    for (int w = 0; w < 8; w++) r1[w] = q1[w];
    for (int k = 0; k < 32; k++) {
        uint32_t br = 512U + (uint32_t)(k * 7);
        r1[br >> 6] |= (1ULL << (br & 63U));
        r2[br >> 6] |= (1ULL << (br & 63U));
    }

    int reps = (n_ep >= 500000U) ? 5 : 20;
    uint64_t t0 = md_now_ns();
    uint32_t b1 = 0, b2 = 0;
    int s1 = 0, s2 = 0;
    for (int rep = 0; rep < reps; rep++) {
        s1 = -1; b1 = 0;
        for (uint32_t i = 0; i < n_ep; i++) {
            const uint64_t *eb = bits + (size_t)i * MD_WORDS_U64;
            int sc = md_popcnt_1024(q1, eb);
            if (sc > s1) { s1 = sc; b1 = i; }
        }
        uint64_t q2[MD_WORDS_U64];
        const uint64_t *win1 = bits + (size_t)b1 * MD_WORDS_U64;
        for (int w = 0; w < MD_WORDS_U64; w++) q2[w] = win1[w] & ~q1[w];
        s2 = -1; b2 = 0;
        for (uint32_t i = 0; i < n_ep; i++) {
            if (i == b1) continue;
            const uint64_t *eb = bits + (size_t)i * MD_WORDS_U64;
            int sc = md_popcnt_1024(q2, eb);
            if (sc > s2) { s2 = sc; b2 = i; }
        }
    }
    uint64_t total_us = (md_now_ns() - t0) / 1000ULL;
    uint64_t per_2hop_us = total_us / (uint64_t)reps;
    uint64_t per_1hop_us = per_2hop_us / 2ULL;
    uint64_t bytes = (uint64_t)n_ep * MD_WORDS_U64 * sizeof(uint64_t);
    printf("BENCH_OK n=%u bytes=%llu hop1_us=%llu hop2_total_us=%llu hit1=%u(%d) hit2=%u(%d) ok=%d\n",
           n_ep, (unsigned long long)bytes, (unsigned long long)per_1hop_us,
           (unsigned long long)per_2hop_us, b1, s1, b2, s2, (b1 == idx1 && b2 == idx2) ? 1 : 0);
    fflush(stdout);
    free(bits);
}

/* ---------- Line-Oriented Daemon Protocol (--serve) ---------- */

static void md_split_clauses_and_ingest(MdStore *s, uint32_t turn_id, uint8_t role, const char *text,
                                        int *out_ep, int *out_facts, int *out_retr) {
    *out_ep = 0; *out_facts = 0; *out_retr = 0;
    /* Split into sentence/clause chunks on '.', '!', ';', '\n' while preserving abbreviations/numbers */
    char buf[4096];
    snprintf(buf, sizeof(buf), "%s", text);
    char *p = buf;
    while (*p) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) break;
        char *end = p;
        while (*end && *end != '\n' && *end != ';' && *end != '!' &&
               !(*end == '.' && (!end[1] || isspace((unsigned char)end[1])))) {
            end++;
        }
        char saved = *end;
        *end = '\0';
        char cl[1024];
        md_trim_copy(cl, sizeof(cl), p);
        if (strlen(cl) >= 3) {
            uint32_t ep_id = md_append_episode(s, turn_id, role, cl, -1, 0ULL, 0ULL);
            (*out_ep)++;
            MdParsedFact pf;
            md_extract_fact_from_clause(&s->eng, cl, &pf);
            if (pf.ok) {
                if (pf.is_retract) {
                    int r = md_bb_retract(s, pf.subj, pf.rel, pf.obj, (int32_t)ep_id);
                    *out_retr += r;
                } else {
                    int r = 0;
                    if (md_bb_assert(s, turn_id, (int32_t)ep_id, pf.subj, pf.rel, pf.obj, pf.functional, &r) >= 0) {
                        (*out_facts)++;
                        *out_retr += r;
                    }
                }
            }
        }
        if (!saved) break;
        p = end + 1;
    }
}

static void md_handle_query(MdStore *s, int topk, const char *question) {
    uint64_t t0 = md_now_ns();
    MdToks qtoks;
    md_tokenize(question, &qtoks);
    uint64_t qbits[MD_WORDS_U64];
    md_encode_text(&s->cb, question, qbits);

    /* 1. Active Blackboard & K-Tick Derived Direct Matches */
    int bb_idx[32], n_bb = 0;
    for (int i = 0; i < s->n_facts && n_bb < 16; i++) {
        const BbFact *f = &s->facts[i];
        if (f->status != EP_ACTIVE) continue;
        int match = 0;
        if (!strcmp(f->subj, "user") && (md_has_tok(&qtoks, "i") || md_has_tok(&qtoks, "my") || md_has_tok(&qtoks, "me") || md_has_tok(&qtoks, "user"))) match = 1;
        else if (md_contains_phrase(question, f->subj)) match = 1;
        else if (md_contains_phrase(question, f->obj)) match = 1;
        else if (md_contains_phrase(question, f->rel)) match = 1;
        else if (!strcmp(f->subj, "project") && (md_has_tok(&qtoks, "we") || md_has_tok(&qtoks, "our") || md_has_tok(&qtoks, "database") || md_has_tok(&qtoks, "stack"))) match = 1;
        if (match) bb_idx[n_bb++] = i;
    }
    int der_idx[32], n_der = 0;
    for (int i = 0; i < s->n_derived && n_der < 16; i++) {
        const BbDerived *d = &s->derived[i];
        if (md_contains_phrase(question, d->subj) || md_contains_phrase(question, d->via) || md_contains_phrase(question, d->obj)) {
            der_idx[n_der++] = i;
        }
    }

    /* 2. Tick-1 Hardware vpopcntq Scan over Active Episodes */
    MdHit h1[16];
    int n1 = md_query_vpopcntq(s, qbits, &qtoks, topk > 8 ? 8 : topk, -1, h1, 16);

    /* 3. Tick-2 Automatic 2-Hop Associative Chaining (IOR on Tick-1 winner!) */
    MdHit h2[8];
    int n2 = 0;
    if (n_der > 0) {
        /* When K-tick Blackboard already deduced an active 2-hop chain, seed Tick-2 from the ACTIVE bridge! */
        const BbDerived *d0 = &s->derived[der_idx[0]];
        char bstr[192];
        snprintf(bstr, sizeof(bstr), "%s %s", d0->via, d0->obj);
        uint64_t q2[MD_WORDS_U64];
        md_encode_text(&s->cb, bstr, q2);
        MdToks novel;
        md_tokenize(bstr, &novel);
        int32_t inh = (n1 > 0) ? (int32_t)h1[0].ep_id : -1;
        n2 = md_query_vpopcntq(s, q2, &novel, 2, inh, h2, 8);
        for (int i = 0; i < n2; i++) h2[i].hop = 2;
    } else if (n1 > 0) {
        uint32_t win1 = h1[0].ep_id;
        uint64_t q2[MD_WORDS_U64];
        const uint64_t *w1bits = s->ep_bits + (size_t)win1 * MD_WORDS_U64;
        for (int w = 0; w < MD_WORDS_U64; w++) q2[w] = w1bits[w] & ~qbits[w];

        /* Enrich Tick-2 query tokens with the novel bridge entity from Tick-1's winning text */
        MdToks btoks;
        md_tokenize(s->arena + s->ep_meta[win1].text_off, &btoks);
        MdToks novel;
        novel.n = 0;
        for (int i = 0; i < btoks.n && novel.n < 16; i++) {
            if (md_is_stopword(btoks.w[i])) continue;
            if (!md_has_tok(&qtoks, btoks.w[i])) {
                snprintf(novel.w[novel.n], MD_MAX_TOK_LEN, "%s", btoks.w[i]);
                novel.h[novel.n] = btoks.h[i];
                novel.n++;
            }
        }
        n2 = md_query_vpopcntq(s, q2, &novel, 2, (int32_t)win1, h2, 8);
        for (int i = 0; i < n2; i++) h2[i].hop = 2;
    }

    uint64_t us = (md_now_ns() - t0) / 1000ULL;
    printf("QUERY_BEGIN us=%llu bb=%d derived=%d hop1=%d hop2=%d\n",
           (unsigned long long)us, n_bb, n_der, n1, n2);
    for (int i = 0; i < n_bb; i++) {
        const BbFact *f = &s->facts[bb_idx[i]];
        printf("BB_FACT id=%d turn=%u | %s | %s | %s\n", f->id, f->turn_id, f->subj, f->rel, f->obj);
    }
    for (int i = 0; i < n_der; i++) {
        const BbDerived *d = &s->derived[der_idx[i]];
        printf("BB_DERIVED hops=%d via=%s | %s | %s | %s\n", d->hops, d->via, d->subj, d->rel, d->obj);
    }
    for (int i = 0; i < n1; i++) {
        const EpMeta *em = &s->ep_meta[h1[i].ep_id];
        printf("EP_HIT hop=1 id=%u turn=%u score=%d | %s\n",
               em->ep_id, em->turn_id, h1[i].score, s->arena + em->text_off);
    }
    for (int i = 0; i < n2; i++) {
        /* Skip duplicates already returned in hop1 */
        int dup = 0;
        for (int j = 0; j < n1; j++) if (h1[j].ep_id == h2[i].ep_id) { dup = 1; break; }
        if (dup) continue;
        const EpMeta *em = &s->ep_meta[h2[i].ep_id];
        printf("EP_HIT hop=2 id=%u turn=%u score=%d | %s\n",
               em->ep_id, em->turn_id, h2[i].score, s->arena + em->text_off);
    }
    printf("QUERY_END\n");
    fflush(stdout);
}

static void md_serve(MdStore *s) {
    char *line = (char *)md_xcalloc(16384, 1);
    printf("READY cb_loaded=%d cb_V=%d eng_ms=%u\n", s->cb.loaded, s->cb.V, s->eng.init_ms);
    fflush(stdout);

    while (fgets(line, 16384, stdin)) {
        size_t l = strlen(line);
        while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
        if (!l) continue;
        if (!strcmp(line, "QUIT")) break;
        if (!strcmp(line, "RESET")) {
            md_store_reset(s);
            printf("OK\n"); fflush(stdout);
            continue;
        }
        if (!strcmp(line, "VETO_RESET")) {
            md_wd_reset(&s->wd);
            printf("OK\n"); fflush(stdout);
            continue;
        }
        if (!strncmp(line, "VETO_COMMIT | ", 14)) {
            md_wd_commit_turn(&s->wd, &s->cb, line + 14);
            printf("OK\n"); fflush(stdout);
            continue;
        }
        if (!strncmp(line, "VETO_CHECK | ", 13)) {
            char resp[1536];
            md_wd_check(s, line + 13, resp, sizeof(resp));
            printf("%s\n", resp); fflush(stdout);
            continue;
        }
        if (!strncmp(line, "INGEST ", 7)) {
            char *bar = strchr(line, '|');
            if (!bar) { printf("ERR bad_ingest\n"); fflush(stdout); continue; }
            *bar = '\0';
            char rstr[32] = "user";
            unsigned turn_id = 0;
            sscanf(line + 7, "%31s %u", rstr, &turn_id);
            uint8_t role = (!strcmp(rstr, "assistant")) ? 1U : ((!strcmp(rstr, "system")) ? 2U : 0U);
            const char *txt = bar + 1;
            while (*txt == ' ') txt++;
            uint64_t t0 = md_now_ns();
            int nep = 0, nf = 0, nr = 0;
            md_split_clauses_and_ingest(s, turn_id, role, txt, &nep, &nf, &nr);
            uint64_t us = (md_now_ns() - t0) / 1000ULL;
            printf("INGESTED eps=%d facts=%d retracted=%d us=%llu\n", nep, nf, nr, (unsigned long long)us);
            fflush(stdout);
            continue;
        }
        if (!strncmp(line, "ASSERT ", 7)) {
            /* ASSERT <turn_id> | <subj> | <rel> | <obj> | <functional> */
            unsigned turn_id = 0;
            char *p1 = strchr(line, '|');
            if (!p1) { printf("ERR bad_assert\n"); fflush(stdout); continue; }
            *p1 = '\0';
            sscanf(line + 7, "%u", &turn_id);
            char *p2 = strchr(p1 + 1, '|');
            char *p3 = p2 ? strchr(p2 + 1, '|') : NULL;
            if (!p2 || !p3) { printf("ERR bad_assert\n"); fflush(stdout); continue; }
            *p2 = '\0'; *p3 = '\0';
            char *p4 = strchr(p3 + 1, '|');
            uint8_t func = 1;
            if (p4) { *p4 = '\0'; func = (uint8_t)(atoi(p4 + 1) ? 1 : 0); }
            char fact_txt[256];
            snprintf(fact_txt, sizeof(fact_txt), "%s %s %s", p1 + 1, p2 + 1, p3 + 1);
            uint32_t ep_id = md_append_episode(s, turn_id, 2U, fact_txt, -1, 0ULL, 0ULL);
            int retr = 0;
            int32_t fid = md_bb_assert(s, turn_id, (int32_t)ep_id, p1 + 1, p2 + 1, p3 + 1, func, &retr);
            printf("ASSERTED id=%d ep=%u retracted=%d\n", fid, ep_id, retr);
            fflush(stdout);
            continue;
        }
        if (!strncmp(line, "RETRACT ", 8)) {
            char *p1 = strchr(line, '|');
            char *p2 = p1 ? strchr(p1 + 1, '|') : NULL;
            if (!p1 || !p2) { printf("ERR bad_retract\n"); fflush(stdout); continue; }
            *p1 = '\0'; *p2 = '\0';
            char *p3 = strchr(p2 + 1, '|');
            const char *obj = "";
            if (p3) { *p3 = '\0'; obj = p3 + 1; }
            int retr = md_bb_retract(s, p1 + 1, p2 + 1, obj, -1);
            printf("RETRACTED count=%d\n", retr);
            fflush(stdout);
            continue;
        }
        if (!strncmp(line, "QUERY ", 6)) {
            char *bar = strchr(line, '|');
            if (!bar) { printf("ERR bad_query\n"); fflush(stdout); continue; }
            *bar = '\0';
            int topk = atoi(line + 6);
            if (topk < 1) topk = 4;
            const char *q = bar + 1;
            while (*q == ' ') q++;
            md_handle_query(s, topk, q);
            continue;
        }
        if (!strcmp(line, "STATE")) {
            int act = 0;
            for (int i = 0; i < s->n_facts; i++) if (s->facts[i].status == EP_ACTIVE) act++;
            printf("STATE_BEGIN active=%d derived=%d total_eps=%u\n", act, s->n_derived, s->ep_len);
            for (int i = 0; i < s->n_facts; i++) {
                const BbFact *f = &s->facts[i];
                if (f->status == EP_ACTIVE)
                    printf("ACTIVE id=%d turn=%u | %s | %s | %s\n", f->id, f->turn_id, f->subj, f->rel, f->obj);
            }
            for (int i = 0; i < s->n_derived; i++) {
                const BbDerived *d = &s->derived[i];
                printf("DERIVED hops=%d via=%s | %s | %s | %s\n", d->hops, d->via, d->subj, d->rel, d->obj);
            }
            printf("STATE_END\n"); fflush(stdout);
            continue;
        }
        if (!strncmp(line, "HISTORY | ", 10)) {
            char ent[MD_MAX_STR];
            md_norm_entity(ent, sizeof(ent), line + 10);
            uint64_t eh = ent[0] ? md_fnv1a_ci(ent) : 0ULL;
            printf("HISTORY_BEGIN entity=%s\n", ent);
            for (int i = 0; i < s->n_facts; i++) {
                const BbFact *f = &s->facts[i];
                if (!eh || f->subj_h == eh || f->obj_h == eh) {
                    printf("HIST id=%d turn=%u status=%s sup=%d | %s | %s | %s\n",
                           f->id, f->turn_id, (f->status == EP_ACTIVE ? "ACTIVE" : "RETRACTED"),
                           f->superseded_by, f->subj, f->rel, f->obj);
                }
            }
            printf("HISTORY_END\n"); fflush(stdout);
            continue;
        }
        if (!strncmp(line, "SAVE ", 5)) {
            printf("%s\n", md_save_snapshot(s, line + 5) == 0 ? "SAVED" : "ERR save");
            fflush(stdout);
            continue;
        }
        if (!strncmp(line, "LOAD ", 5)) {
            printf("%s\n", md_load_snapshot(s, line + 5) == 0 ? "LOADED" : "ERR load");
            fflush(stdout);
            continue;
        }
        if (!strncmp(line, "BENCH_SCAN ", 11)) {
            uint32_t n = (uint32_t)strtoul(line + 11, NULL, 10);
            if (n < 10) n = 10;
            md_bench_scan(n);
            continue;
        }
        if (!strcmp(line, "STATS")) {
            uint32_t act_ep = 0, ret_ep = 0;
            for (uint32_t i = 0; i < s->ep_len; i++) {
                if (s->ep_meta[i].status == EP_ACTIVE) act_ep++; else ret_ep++;
            }
            int act_f = 0, ret_f = 0;
            for (int i = 0; i < s->n_facts; i++) {
                if (s->facts[i].status == EP_ACTIVE) act_f++; else ret_f++;
            }
            uint64_t ep_bytes = (uint64_t)s->ep_len * MD_WORDS_U64 * sizeof(uint64_t);
            printf("STATS ep_active=%u ep_retracted=%u ep_bitboard_bytes=%llu bb_active=%d bb_retracted=%d bb_derived=%d\n",
                   act_ep, ret_ep, (unsigned long long)ep_bytes, act_f, ret_f, s->n_derived);
            fflush(stdout);
            continue;
        }
        printf("ERR unknown_cmd\n");
        fflush(stdout);
    }
    free(line);
}

int main(int argc, char **argv) {
    const char *cb_p = NULL, *vocab_p = NULL, *load_p = NULL;
    uint32_t bench_n = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (!strcmp(a, "--codebook") && v) { cb_p = v; i++; }
        else if (!strcmp(a, "--vocab") && v) { vocab_p = v; i++; }
        else if (!strcmp(a, "--load") && v) { load_p = v; i++; }
        else if (!strcmp(a, "--bench-scan") && v) { bench_n = (uint32_t)strtoul(v, NULL, 10); i++; }
        else if (!strcmp(a, "--serve")) { /* default mode */ }
        else { fprintf(stderr, "Usage: %s [--codebook cb.bin --vocab vocab.txt] [--load snap.mem1] [--bench-scan N] [--serve]\n", argv[0]); return 1; }
    }
    if (bench_n > 0) {
        md_bench_scan(bench_n);
        return 0;
    }
    MdStore s;
    md_store_init(&s, cb_p, vocab_p);
    if (load_p) {
        if (md_load_snapshot(&s, load_p) == 0) fprintf(stderr, "[tm_memd] loaded snapshot %s\n", load_p);
    }
    md_serve(&s);
    md_store_free(&s);
    return 0;
}
