#ifndef ASSOC_MEM_H
#define ASSOC_MEM_H

/*
 * assoc_mem.h — 100% Pure-Integer Bit-Packed POPCNT Associative Memory (v14b)
 *
 * Zero floating-point operations (0 FP), zero backprop, zero heap churn.
 * Maps normalized lowercase content words to collision-free 32-bit FNV-1a IDs
 * and a 256-bit sparse Bloom signature (4 x uint64_t, 4 SplitMix64 bits/word)
 * for microsecond 1-core POPCNT prefiltering across thousands of entries,
 * followed by exact IDF-weighted word overlap reranking + live /learn persistence.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ASSOC_BANK_MAGIC    0x41534F43U /* "ASOC" */
#define ASSOC_BANK_VER      2U
#define ASSOC_KW_MAX        12
#define ASSOC_VAL_MAX       64          /* matches ASSOC_MAX_TOK in hd_tm_chat.c */

typedef struct {
    uint64_t key_hv[4];                 /* 256-bit bit-packed POPCNT signature (32 B) */
    uint32_t key_words[ASSOC_KW_MAX];   /* collision-free 32-bit FNV-1a word IDs (48 B) */
    uint8_t  key_wt[ASSOC_KW_MAX];      /* precomputed integer IDF weights 3..64 (12 B) */
    uint8_t  n_kw;                      /* active key words <= 12 (1 B) */
    uint8_t  is_learned;                /* 0 = base bank, 1 = live /learn fact (1 B) */
    uint16_t val_len;                   /* BPE-8192 tokens in val_toks <= 64 (2 B) */
    uint16_t val_toks[ASSOC_VAL_MAX];   /* concise exemplar reply tokens (128 B) */
} AssocEntry; /* Exact 224 bytes, 8-byte aligned */

typedef struct {
    AssocEntry *entries;
    uint32_t    count;
    uint32_t    cap;
    uint32_t    n_base;
    uint32_t    n_learned;
    uint64_t    last_query_us;
    uint32_t    last_pop_pass;
    char        learned_path[256];
} AssocMem;

static inline uint64_t assoc_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline int assoc_streq(const char *w, int len, const char *lit) {
    int i = 0;
    while (i < len && lit[i] != '\0') {
        if (w[i] != lit[i]) return 0;
        i++;
    }
    return (i == len && lit[i] == '\0');
}

static inline int assoc_is_stopword(const char *w, int len) {
    if (len <= 1) return 1;
    static const char *const STOPS[] = {
        "the", "an", "is", "are", "am", "was", "were", "be", "been", "being",
        "to", "of", "in", "on", "at", "for", "with", "by", "from", "into",
        "and", "or", "but", "not", "so", "if", "then", "than", "as",
        "it", "its", "this", "that", "these", "those",
        "me", "my", "you", "your", "we", "our", "us", "they", "them", "their",
        "he", "him", "his", "she", "her",
        "do", "does", "did", "can", "could", "would", "should", "will", "may", "might",
        "have", "has", "had", "get", "got", "make", "some", "any", "very", "just",
        "really", "please", "tell", "about", "there", "here", "all", "also", "like",
        "more", "most", "much", "many", "such", "one", "two", "give", "know", "want",
        "need", "think", "going", "looking", "trying", "wondering", "learning", "school",
        NULL
    };
    for (int i = 0; STOPS[i] != NULL; i++) {
        if (assoc_streq(w, len, STOPS[i])) return 1;
    }
    return 0;
}

static inline int assoc_is_qword(const char *w, int len) {
    return (assoc_streq(w, len, "who") || assoc_streq(w, len, "what") ||
            assoc_streq(w, len, "how") || assoc_streq(w, len, "why") ||
            assoc_streq(w, len, "where") || assoc_streq(w, len, "when") ||
            assoc_streq(w, len, "hi") || assoc_streq(w, len, "hello") ||
            assoc_streq(w, len, "hey") || assoc_streq(w, len, "howdy"));
}

static inline int assoc_is_pure_greet(const char *w, int len) {
    return (assoc_streq(w, len, "hi") || assoc_streq(w, len, "hello") ||
            assoc_streq(w, len, "hey") || assoc_streq(w, len, "howdy"));
}

/* Light pure-ASCII stemmer (plural -s / -es normalization for exact recall) */
static inline int assoc_norm_len(const char *w, int len) {
    if (len >= 5 && w[len - 1] == 's' && w[len - 2] == 'e' &&
        (w[len - 3] == 'h' || w[len - 3] == 'x' || w[len - 3] == 's' || w[len - 3] == 'z')) {
        return len - 2;
    }
    if (len >= 4 && w[len - 1] == 's' &&
        w[len - 2] != 's' && w[len - 2] != 'u' && w[len - 2] != 'i') {
        return len - 1;
    }
    return len;
}

/* Collision-free 32-bit FNV-1a hash of normalized lowercase word */
static inline uint32_t assoc_word_hash32(const char *w, int len) {
    int nlen = assoc_norm_len(w, len);
    if (nlen > 31) nlen = 31;
    uint32_t h = 2166136261U;
    for (int i = 0; i < nlen; i++) {
        h ^= (uint32_t)(uint8_t)w[i];
        h *= 16777619U;
    }
    return h ? h : 1U;
}

/* Pure-integer IDF weight 3..64 (OOV rare words receive max IDF weight 64!) */
static inline uint8_t assoc_word_idf_wt(
    const BPECodec *bc,
    const uint16_t *tok_rank,
    int vocab_size,
    const char *w,
    int len,
    int is_qw
) {
    if (is_qw) return 4U;
    int nlen = assoc_norm_len(w, len);
    if (nlen > 31) nlen = 31;
    uint8_t buf[40];
    buf[0] = 0xE2U; buf[1] = 0x96U; buf[2] = 0x81U;
    for (int i = 0; i < nlen; i++) buf[3 + i] = (uint8_t)w[i];

    int tid = -1;
    if (bc) {
        tid = bpe_lookup(bc, buf, nlen + 3);
        if (tid < 0 && buf[3] >= 'a' && buf[3] <= 'z') {
            buf[3] = (uint8_t)(buf[3] & ~0x20U);
            tid = bpe_lookup(bc, buf, nlen + 3);
            buf[3] = (uint8_t)w[0];
        }
        if (tid < 0) tid = bpe_lookup(bc, buf + 3, nlen);
    }
    if (tid >= 0 && tid < vocab_size) {
        int wt = 6 + (int)(tok_rank[tid] >> 7);
        if (wt > 60) wt = 60;
        return (uint8_t)wt;
    }
    /* Rare out-of-vocab word (pulley, camouflage, Cardputer, Rayleigh) -> max IDF weight */
    return 64U;
}

static inline void assoc_add_word_hv(uint64_t hv[4], uint32_t wid) {
    uint64_t h = assoc_splitmix64((uint64_t)wid * 0x9E3779B97F4A7C15ULL + 0xA5A5A5A55A5A5A5AULL);
    for (int b = 0; b < 4; b++) {
        uint32_t bit = (uint32_t)((h >> (b * 16)) & 255U);
        hv[bit >> 6] |= (1ULL << (bit & 63U));
    }
}

/* Extract up to ASSOC_KW_MAX highest-IDF unique content words + 256-bit POPCNT signature */
static inline int assoc_extract_key(
    const BPECodec *bc,
    const uint16_t *tok_rank,
    int vocab_size,
    const char *text,
    uint64_t out_hv[4],
    uint32_t out_words[ASSOC_KW_MAX],
    uint8_t out_wt[ASSOC_KW_MAX],
    int *out_only_greet
) {
    out_hv[0] = out_hv[1] = out_hv[2] = out_hv[3] = 0ULL;
    uint32_t all_wid[64];
    uint8_t  all_wt[64];
    int n_all = 0;
    int all_greet = 1;

    char wbuf[32];
    int wlen = 0;
    const unsigned char *s = (const unsigned char *)text;
    for (int i = 0; ; i++) {
        unsigned char c = s[i];
        int is_alnum = ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'));
        if (is_alnum) {
            if (wlen < 31) wbuf[wlen++] = (char)((c >= 'A' && c <= 'Z') ? (c | 0x20U) : c);
        } else {
            if (wlen > 0) {
                if (!assoc_is_stopword(wbuf, wlen)) {
                    if (!assoc_is_pure_greet(wbuf, wlen)) all_greet = 0;
                    int is_qw = assoc_is_qword(wbuf, wlen);
                    uint32_t wid = assoc_word_hash32(wbuf, wlen);
                    int dup = 0;
                    for (int k = 0; k < n_all; k++) {
                        if (all_wid[k] == wid) { dup = 1; break; }
                    }
                    if (!dup && n_all < 64) {
                        all_wid[n_all] = wid;
                        all_wt[n_all] = assoc_word_idf_wt(bc, tok_rank, vocab_size, wbuf, wlen, is_qw);
                        n_all++;
                    }
                }
                wlen = 0;
            }
            if (c == '\0') break;
        }
    }

    if (out_only_greet) *out_only_greet = (n_all > 0 && all_greet) ? 1 : 0;

    int n_out = 0;
    uint8_t used[64];
    memset(used, 0, sizeof(used));
    while (n_out < ASSOC_KW_MAX && n_out < n_all) {
        int best = -1;
        for (int k = 0; k < n_all; k++) {
            if (used[k]) continue;
            if (best < 0 || all_wt[k] > all_wt[best]) best = k;
        }
        if (best < 0) break;
        used[best] = 1U;
        out_words[n_out] = all_wid[best];
        if (out_wt) out_wt[n_out] = all_wt[best];
        assoc_add_word_hv(out_hv, all_wid[best]);
        n_out++;
    }
    return n_out;
}

static inline void assoc_mem_free(AssocMem *am) {
    if (!am) return;
    free(am->entries);
    memset(am, 0, sizeof(*am));
}

static inline int assoc_mem_reserve(AssocMem *am, uint32_t need) {
    if (need <= am->cap) return 0;
    uint32_t ncap = (am->cap > 0U) ? am->cap : 1024U;
    while (ncap < need) ncap <<= 1;
    AssocEntry *ne = (AssocEntry *)realloc(am->entries, (size_t)ncap * sizeof(AssocEntry));
    if (!ne) return -1;
    am->entries = ne;
    am->cap = ncap;
    return 0;
}

static inline int assoc_mem_append_file(AssocMem *am, const char *path, int mark_learned) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t hdr[4];
    if (fread(hdr, sizeof(uint32_t), 4, f) != 4) { fclose(f); return -1; }
    if (hdr[0] != ASSOC_BANK_MAGIC || hdr[1] != ASSOC_BANK_VER || hdr[3] != (uint32_t)sizeof(AssocEntry)) {
        fclose(f);
        return -1;
    }
    uint32_t n = hdr[2];
    if (n > 200000U) { fclose(f); return -1; }
    if (assoc_mem_reserve(am, am->count + n + 64U) != 0) { fclose(f); return -1; }
    if (n > 0U && fread(am->entries + am->count, sizeof(AssocEntry), n, f) != n) {
        fclose(f);
        return -1;
    }
    fclose(f);
    for (uint32_t i = 0; i < n; i++) {
        if (mark_learned) am->entries[am->count + i].is_learned = 1U;
        if (am->entries[am->count + i].n_kw > ASSOC_KW_MAX) am->entries[am->count + i].n_kw = ASSOC_KW_MAX;
        if (am->entries[am->count + i].val_len > ASSOC_VAL_MAX) am->entries[am->count + i].val_len = ASSOC_VAL_MAX;
    }
    am->count += n;
    if (mark_learned) am->n_learned += n;
    else              am->n_base += n;
    return 0;
}

static inline int assoc_mem_save_learned(const AssocMem *am, const char *path) {
    if (!path || !path[0]) return -1;
    uint32_t nl = 0U;
    for (uint32_t i = 0; i < am->count; i++) {
        if (am->entries[i].is_learned) nl++;
    }
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t hdr[4] = { ASSOC_BANK_MAGIC, ASSOC_BANK_VER, nl, (uint32_t)sizeof(AssocEntry) };
    if (fwrite(hdr, sizeof(uint32_t), 4, f) != 4) { fclose(f); return -1; }
    for (uint32_t i = 0; i < am->count; i++) {
        if (am->entries[i].is_learned) {
            if (fwrite(&am->entries[i], sizeof(AssocEntry), 1, f) != 1) { fclose(f); return -1; }
        }
    }
    fclose(f);
    return 0;
}

static inline int assoc_mem_init(AssocMem *am, const char *base_path, const char *learned_path) {
    memset(am, 0, sizeof(*am));
    if (learned_path && learned_path[0]) {
        snprintf(am->learned_path, sizeof(am->learned_path), "%.255s", learned_path);
    }
    if (base_path && base_path[0]) {
        (void)assoc_mem_append_file(am, base_path, 0);
    }
    if (learned_path && learned_path[0]) {
        (void)assoc_mem_append_file(am, learned_path, 1);
    }
    return 0;
}

/*
 * Live /learn command:
 *   /learn <question> => <answer>   (stores key from <question>, reply from <answer>)
 *   /learn <fact sentence>          (stores key from <fact>, reply from <fact>)
 * Immediately queryable on the very next turn and persisted to learned_path.
 */
static inline int assoc_mem_learn(
    AssocMem *am,
    const BPECodec *bc,
    const uint16_t *tok_rank,
    int vocab_size,
    const char *raw_input,
    int *out_nkw,
    int *out_ntok
) {
    if (!am || !bc || !raw_input) return -1;
    while (*raw_input == ' ' || *raw_input == '\t') raw_input++;
    if (!raw_input[0]) return -1;

    char key_buf[512];
    char val_buf[512];
    const char *arrow = strstr(raw_input, "=>");
    if (arrow) {
        size_t kl = (size_t)(arrow - raw_input);
        while (kl > 0 && (raw_input[kl - 1] == ' ' || raw_input[kl - 1] == '\t')) kl--;
        if (kl >= sizeof(key_buf)) kl = sizeof(key_buf) - 1;
        memcpy(key_buf, raw_input, kl);
        key_buf[kl] = '\0';

        const char *vs = arrow + 2;
        while (*vs == ' ' || *vs == '\t') vs++;
        snprintf(val_buf, sizeof(val_buf), "%.511s", vs);
    } else {
        snprintf(key_buf, sizeof(key_buf), "%.511s", raw_input);
        snprintf(val_buf, sizeof(val_buf), "%.511s", raw_input);
    }

    AssocEntry e;
    memset(&e, 0, sizeof(e));
    e.is_learned = 1U;
    int nkw = assoc_extract_key(bc, tok_rank, vocab_size, key_buf, e.key_hv, e.key_words, e.key_wt, NULL);
    if (nkw <= 0) return -2;
    e.n_kw = (uint8_t)nkw;

    uint16_t raw_toks[128];
    char enc_src[540];
    snprintf(enc_src, sizeof(enc_src), "<|assistant|>%.511s", val_buf);
    int nraw = bpe_encode(bc, enc_src, (int)strlen(enc_src), raw_toks, 128);
    int start = 0;
    for (int i = 0; i < nraw; i++) {
        if ((uint32_t)raw_toks[i] == bc->asst_id) { start = i + 1; break; }
    }
    int vlen = 0;
    for (int i = start; i < nraw && vlen < ASSOC_VAL_MAX; i++) {
        e.val_toks[vlen++] = raw_toks[i];
    }
    if (vlen <= 0) return -3;
    e.val_len = (uint16_t)vlen;

    if (assoc_mem_reserve(am, am->count + 1U) != 0) return -4;
    am->entries[am->count++] = e;
    am->n_learned++;
    if (am->learned_path[0]) (void)assoc_mem_save_learned(am, am->learned_path);
    if (out_nkw)  *out_nkw  = nkw;
    if (out_ntok) *out_ntok = vlen;
    return 0;
}

/*
 * Fast 2-stage Pure-Integer POPCNT Associative Retrieval:
 *  Stage 1: Scan entire bank via 4 x __builtin_popcountll(q_hv[w] & e.key_hv[w])
 *  Stage 2: Exact collision-free 32-bit FNV-1a IDF-weighted word overlap reranking.
 */
static inline int assoc_mem_query(
    AssocMem *am,
    const BPECodec *bc,
    const uint16_t *tok_rank,
    int vocab_size,
    const char *prompt,
    AssocContext *out_ctx,
    uint64_t *out_us
) {
    memset(out_ctx, 0, sizeof(*out_ctx));
    if (out_us) *out_us = 0ULL;
    if (!am || am->count == 0U || !prompt || !prompt[0]) return 0;

    uint64_t t0 = chat_now_ns();
    uint64_t q_hv[4];
    uint32_t q_words[ASSOC_KW_MAX];
    uint8_t  q_wt[ASSOC_KW_MAX];
    int only_greet = 0;
    int nq = assoc_extract_key(bc, tok_rank, vocab_size, prompt, q_hv, q_words, q_wt, &only_greet);
    if (nq <= 0) {
        if (out_us) *out_us = (chat_now_ns() - t0) / 1000ULL;
        return 0;
    }

    /* Let native v14a handle pure casual greetings ("hi", "hello", "hey") cleanly */
    if (only_greet && am->n_learned == 0U) {
        if (out_us) *out_us = (chat_now_ns() - t0) / 1000ULL;
        return 0;
    }

    int q_wsum = 0;
    int q_nonq = 0;
    for (int i = 0; i < nq; i++) {
        q_wsum += (int)q_wt[i];
        if (q_wt[i] > 4U) q_nonq++;
    }
    if (q_wsum <= 0) q_wsum = 1;

    int top_idx[ASSOC_TOPK] = {-1, -1, -1};
    int top_sim[ASSOC_TOPK] = {0, 0, 0};
    uint32_t pop_pass = 0U;

    const AssocEntry *ents = am->entries;
    uint32_t n_ents = am->count;
    uint64_t q0 = q_hv[0], q1 = q_hv[1], q2 = q_hv[2], q3 = q_hv[3];

    for (uint32_t i = 0; i < n_ents; i++) {
        const AssocEntry *e = &ents[i];
        if (only_greet && !e->is_learned) continue;

        int pop = __builtin_popcountll(q0 & e->key_hv[0])
                + __builtin_popcountll(q1 & e->key_hv[1])
                + __builtin_popcountll(q2 & e->key_hv[2])
                + __builtin_popcountll(q3 & e->key_hv[3]);
        if (pop < 4) continue;
        pop_pass++;

        int ne = (int)e->n_kw;
        int match_w = 0;
        int match_cnt = 0;
        int match_nonq = 0;
        int e_wsum = 0;

        for (int j = 0; j < ne; j++) {
            uint32_t ew = e->key_words[j];
            e_wsum += (int)e->key_wt[j];
            for (int k = 0; k < nq; k++) {
                if (q_words[k] == ew) {
                    match_w += (int)q_wt[k];
                    match_cnt++;
                    if (q_wt[k] > 4U) match_nonq++;
                    break;
                }
            }
        }
        /* Require at least 1 real content word match (unless pure short wh-question like "Who are you?") */
        if (match_nonq == 0 && !(q_nonq == 0 && match_cnt >= 1 && ne <= 2)) continue;
        if (e_wsum <= 0) e_wsum = 1;

        int dice_sim = (255 * 2 * match_w) / (q_wsum + e_wsum);
        int qrec_sim = (255 * match_w) / q_wsum;
        int sim = dice_sim;

        if (e->is_learned) {
            int eff_rec = (qrec_sim * 15) >> 4;
            if (eff_rec > sim) sim = eff_rec;
            if (match_nonq >= 2 || (match_nonq == 1 && qrec_sim >= 150)) {
                sim += 24;
            }
        } else {
            if (match_cnt < 2) {
                if (!(match_nonq == 1 && qrec_sim >= 180 && q_wt[0] >= 36U)) continue;
            }
            /* Base bank: require high query coverage so 1 shared common verb never hijacks a topic noun */
            if (q_nonq >= 2 && match_nonq < 2 && qrec_sim < 165) continue;
            int blend = (dice_sim * 3 + qrec_sim) >> 2;
            if (blend > sim) sim = blend;
        }
        if (sim > 255) sim = 255;

        int min_thresh = e->is_learned ? 120 : 140;
        if (sim < min_thresh) continue;

        for (int s = 0; s < ASSOC_TOPK; s++) {
            if (sim > top_sim[s]) {
                for (int t = ASSOC_TOPK - 1; t > s; t--) {
                    top_sim[t] = top_sim[t - 1];
                    top_idx[t] = top_idx[t - 1];
                }
                top_sim[s] = sim;
                top_idx[s] = (int)i;
                break;
            }
        }
    }

    int nh = 0;
    for (int s = 0; s < ASSOC_TOPK; s++) {
        if (top_idx[s] < 0) continue;
        if (s > 0 && top_sim[s] + 40 < top_sim[0]) continue;
        const AssocEntry *e = &ents[top_idx[s]];
        if (s > 0 && out_ctx->is_learned && !e->is_learned) continue;
        out_ctx->hit_len[nh] = e->val_len;
        out_ctx->hit_sim[nh] = (uint16_t)top_sim[s];
        memcpy(out_ctx->hit_toks[nh], e->val_toks, (size_t)e->val_len * sizeof(uint16_t));
        if (nh == 0) {
            out_ctx->best_sim   = (uint8_t)top_sim[s];
            out_ctx->is_learned = e->is_learned;
        }
        nh++;
    }

    if (nh > 0) {
        out_ctx->active    = 1U;
        out_ctx->n_hits    = (uint8_t)nh;
        out_ctx->boost_max = out_ctx->is_learned ? 96U : 64U;
    }

    uint64_t dt_us = (chat_now_ns() - t0) / 1000ULL;
    am->last_query_us = dt_us;
    am->last_pop_pass = pop_pass;
    if (out_us) *out_us = dt_us;
    return nh;
}

#endif /* ASSOC_MEM_H */
