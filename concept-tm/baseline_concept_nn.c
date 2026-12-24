/*
 * baseline_concept_nn.c — Native C99 FP32 Backprop Skip-Gram (SGNS) & Contextual CBOW MLP
 *                         Head-to-Head Neural Baseline for Wall 2 Kill-Test
 *
 * Modes:
 *   --mode sgns     : Standard Mikolov Skip-Gram with Negative Sampling (V=8192, D=64 -> 4.00 MiB)
 *                     Evaluated with exact FP32 cosine similarity, continuous linear probe,
 *                     AND binarized Top-32-of-512 random-hyperplane LSH codebook export!
 *   --mode cbow_ctx : Size-matched ~4.5 MiB Contextual Neural Encoder (Emb[V][64] -> H1[512] -> 512)
 *                     predicting 32-of-512 concept bitboards from raw context (causal or masked)
 *                     with Adam or SGD + Test 1, Test 2, and Test 3 (Continual A -> B -> C).
 *
 * Compile:
 *   gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native -ffast-math baseline_concept_nn.c -lm -o baseline_concept_nn
 */

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define VOCAB_SIZE     8192
#define CONCEPT_M      512
#define CONCEPT_WORDS  8
#define CONCEPT_HALF   256
#define CONCEPT_K      32
#define CONCEPT_K_HALF 16
#define MAX_SYN_PAIRS  1024
#define MAX_PARA_PAIRS 256
#define MAX_CATS       8
#define MAX_CAT_WORDS  32
#define MAX_SENT_EX    12000

#define NN_MODE_SGNS     0
#define NN_MODE_CBOW_CTX 1

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64_next(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint64_t xorshift64star(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static inline float rand_uniform(uint64_t *rng) {
    return (float)(splitmix64_next(rng) >> 40) / (float)(1ULL << 24);
}

static void *xalloc(size_t nbytes) {
    void *p = NULL;
    size_t sz = ((nbytes + 31ULL) / 32ULL) * 32ULL;
    if (sz == 0) sz = 32;
    if (posix_memalign(&p, 32, sz) != 0 || !p) { fprintf(stderr, "OOM\n"); exit(1); }
    memset(p, 0, sz);
    return p;
}

static uint16_t *load_u16_file(const char *path, size_t max_n, size_t *out_n) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", path); return NULL; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0 || (sz & 1L) != 0) { fclose(f); return NULL; }
    rewind(f);
    size_t n = (size_t)sz / sizeof(uint16_t);
    if (max_n > 0 && n > max_n) n = max_n;
    uint16_t *buf = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, sizeof(uint16_t), n, f) != n) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *out_n = n;
    return buf;
}

static int load_u32_file(const char *path, uint32_t *dst, size_t n) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fread(dst, sizeof(uint32_t), n, f) != n) { fclose(f); return -1; }
    fclose(f);
    return 0;
}

static inline int bit512_get(const uint64_t bits[CONCEPT_WORDS], int idx) {
    return (int)((bits[idx >> 6] >> (idx & 63)) & 1ULL);
}

static inline void bit512_set(uint64_t bits[CONCEPT_WORDS], int idx) {
    bits[idx >> 6] |= (1ULL << (idx & 63));
}

static inline int popcnt512_and(const uint64_t a[CONCEPT_WORDS], const uint64_t b[CONCEPT_WORDS]) {
    int s = 0;
    for (int w = 0; w < CONCEPT_WORDS; w++) s += __builtin_popcountll(a[w] & b[w]);
    return s;
}

static int save_codebook(const char *path, const uint64_t codes[VOCAB_SIZE][CONCEPT_WORDS]) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t hdr[3] = { 0x43423531U, VOCAB_SIZE, CONCEPT_M };
    if (fwrite(hdr, sizeof(uint32_t), 3, f) != 3) { fclose(f); return -1; }
    if (fwrite(codes, sizeof(uint64_t), (size_t)VOCAB_SIZE * CONCEPT_WORDS, f) != (size_t)VOCAB_SIZE * CONCEPT_WORDS) {
        fclose(f); return -1;
    }
    fclose(f);
    return 0;
}

static int load_codebook(const char *path, uint64_t codes[VOCAB_SIZE][CONCEPT_WORDS]) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t hdr[3];
    if (fread(hdr, sizeof(uint32_t), 3, f) != 3 || hdr[0] != 0x43423531U ||
        hdr[1] != VOCAB_SIZE || hdr[2] != CONCEPT_M) {
        fclose(f); return -1;
    }
    if (fread(codes, sizeof(uint64_t), (size_t)VOCAB_SIZE * CONCEPT_WORDS, f) != (size_t)VOCAB_SIZE * CONCEPT_WORDS) {
        fclose(f); return -1;
    }
    fclose(f);
    return 0;
}

static void select_topk_f32_seg(const float *scores, int offset, int len, int k, uint64_t bits[CONCEPT_WORDS]) {
    float top_v[32];
    int   top_i[32];
    for (int r = 0; r < k; r++) { top_v[r] = -1e30f; top_i[r] = -1; }
    float min_v = -1e30f;
    int min_p = 0;
    for (int i = 0; i < len; i++) {
        float v = scores[offset + i];
        if (v > min_v) {
            top_v[min_p] = v; top_i[min_p] = offset + i;
            min_v = top_v[0]; min_p = 0;
            for (int r = 1; r < k; r++) {
                if (top_v[r] < min_v) { min_v = top_v[r]; min_p = r; }
            }
        }
    }
    for (int r = 0; r < k; r++) if (top_i[r] >= 0) bit512_set(bits, top_i[r]);
}

static void f32_scores_to_split_code(const float scores[CONCEPT_M], uint64_t bits[CONCEPT_WORDS]) {
    memset(bits, 0, CONCEPT_WORDS * sizeof(uint64_t));
    select_topk_f32_seg(scores, 0,            CONCEPT_HALF, CONCEPT_K_HALF, bits);
    select_topk_f32_seg(scores, CONCEPT_HALF, CONCEPT_HALF, CONCEPT_K_HALF, bits);
}

/* ---------- Eval Loaders ---------- */

typedef struct { int label; uint16_t a, b; } SynPair;

static int load_syn_pairs(const char *path, SynPair out[MAX_SYN_PAIRS]) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int n = 0, lbl, ia, ib;
    char wa[64], wb[64], dm[16];
    while (n < MAX_SYN_PAIRS && fscanf(f, "%d %d %d %63s %63s %15s", &lbl, &ia, &ib, wa, wb, dm) == 6) {
        out[n].label = lbl; out[n].a = (uint16_t)ia; out[n].b = (uint16_t)ib; n++;
    }
    fclose(f);
    return n;
}

static int parse_id_list(const char *s, uint16_t *out, int max_n) {
    int n = 0;
    const char *p = s;
    while (*p && n < max_n) {
        char *end = NULL;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p) break;
        out[n++] = (uint16_t)v;
        p = (*end == ',') ? (end + 1) : end;
    }
    return n;
}

typedef struct {
    int n_cats;
    int n_a[MAX_CATS], n_b[MAX_CATS];
    uint16_t words_a[MAX_CATS][MAX_CAT_WORDS];
    uint16_t words_b[MAX_CATS][MAX_CAT_WORDS];
} TransferCats;

static int load_transfer_cats(const char *path, TransferCats *tc) {
    memset(tc, 0, sizeof(*tc));
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    int cid;
    char cname[64], sa[512], sb[512];
    while (tc->n_cats < MAX_CATS && fscanf(f, "%d %63s %511s %511s", &cid, cname, sa, sb) == 4) {
        tc->n_a[cid] = parse_id_list(sa, tc->words_a[cid], MAX_CAT_WORDS);
        tc->n_b[cid] = parse_id_list(sb, tc->words_b[cid], MAX_CAT_WORDS);
        if (cid + 1 > tc->n_cats) tc->n_cats = cid + 1;
    }
    fclose(f);
    return 0;
}

/* ---------- Mode 0: FP32 Skip-Gram with Negative Sampling (SGNS, word2vec) ---------- */

typedef struct {
    int D;
    float *W_in;     /* [VOCAB_SIZE * D] */
    float *W_out;    /* [VOCAB_SIZE * D] */
    float *m_in, *v_in, *m_out, *v_out;
    uint32_t *step_in, *step_out;
    uint16_t *neg_table;
    uint32_t  neg_sz;
    float     keep_prob[VOCAB_SIZE];
} SGNSModel;

static void sgns_init(SGNSModel *m, int D, const uint32_t counts[VOCAB_SIZE], uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->D = D;
    size_t sz = (size_t)VOCAB_SIZE * (size_t)D;
    m->W_in  = (float *)xalloc(sz * sizeof(float));
    m->W_out = (float *)xalloc(sz * sizeof(float));
    m->m_in  = (float *)xalloc(sz * sizeof(float));
    m->v_in  = (float *)xalloc(sz * sizeof(float));
    m->m_out = (float *)xalloc(sz * sizeof(float));
    m->v_out = (float *)xalloc(sz * sizeof(float));
    m->step_in  = (uint32_t *)xalloc(VOCAB_SIZE * sizeof(uint32_t));
    m->step_out = (uint32_t *)xalloc(VOCAB_SIZE * sizeof(uint32_t));

    uint64_t rng = seed ^ 0x564E530012345678ULL;
    float sc = 0.5f / (float)D;
    for (size_t i = 0; i < sz; i++) {
        m->W_in[i]  = (rand_uniform(&rng) - 0.5f) * sc;
        m->W_out[i] = 0.0f;
    }

    /* Standard Mikolov unigram^0.75 negative sampling table + subsampling */
    m->neg_sz = 1 << 20;
    m->neg_table = (uint16_t *)xalloc(m->neg_sz * sizeof(uint16_t));
    double pow_sum = 0.0, tot_cnt = 0.0;
    for (int v = 2; v < VOCAB_SIZE; v++) {
        double c = (double)(counts[v] > 0 ? counts[v] : 1U);
        pow_sum += pow(c, 0.75);
        tot_cnt += c;
    }
    uint32_t pos = 0;
    double acc = 0.0;
    for (int v = 2; v < VOCAB_SIZE; v++) {
        double c = (double)(counts[v] > 0 ? counts[v] : 1U);
        acc += pow(c, 0.75) / pow_sum;
        uint32_t target = (uint32_t)(acc * (double)m->neg_sz);
        if (target > m->neg_sz) target = m->neg_sz;
        while (pos < target) m->neg_table[pos++] = (uint16_t)v;
        double f = c / tot_cnt;
        double kp = (sqrt(f / 1e-4) + 1.0) * (1e-4 / f);
        m->keep_prob[v] = (kp > 1.0) ? 1.0f : (float)kp;
    }
    while (pos < m->neg_sz) m->neg_table[pos++] = 2U;
}

static void sgns_free(SGNSModel *m) {
    free(m->W_in); free(m->W_out);
    free(m->m_in); free(m->v_in); free(m->m_out); free(m->v_out);
    free(m->step_in); free(m->step_out); free(m->neg_table);
    memset(m, 0, sizeof(*m));
}

static inline float fast_sigmoid(float x) {
    if (x >  10.0f) return 0.9999546f;
    if (x < -10.0f) return 0.0000454f;
    return 1.0f / (1.0f + expf(-x));
}

static inline void sparse_vec_update(float *w, float *m1, float *v2, uint32_t *step_p,
                                     const float *g, int D, int use_adam, float lr) {
    if (!use_adam) {
        for (int i = 0; i < D; i++) w[i] -= lr * g[i];
        return;
    }
    (*step_p)++;
    float bc1 = 1.0f - powf(0.9f, (float)(*step_p));
    float bc2 = 1.0f - powf(0.999f, (float)(*step_p));
    for (int i = 0; i < D; i++) {
        float gi = g[i];
        float mi = 0.9f * m1[i] + 0.1f * gi;
        float vi = 0.999f * v2[i] + 0.001f * gi * gi;
        m1[i] = mi; v2[i] = vi;
        w[i] -= lr * (mi / bc1) / (sqrtf(vi / bc2) + 1e-8f);
    }
}

static void sgns_train_stream(SGNSModel *m, const uint16_t *toks, size_t n,
                              int epochs, int win, int n_neg, int use_adam, float lr, uint64_t *rng) {
    int D = m->D;
    float g_in[256], g_out[256];
    uint32_t nmask = m->neg_sz - 1U;

    for (int ep = 0; ep < epochs; ep++) {
        float cur_lr = use_adam ? lr : (lr * (1.0f - 0.5f * (float)ep / (float)(epochs > 1 ? epochs : 1)));
        for (size_t t = 0; t < n; t++) {
            uint16_t w = toks[t];
            if (w < 2U) continue;
            /* Standard word2vec subsampling of ultra-frequent stop words */
            if (m->keep_prob[w] < 1.0f) {
                float u = (float)(xorshift64star(rng) >> 40) / (float)(1ULL << 24);
                if (u > m->keep_prob[w]) continue;
            }
            float *wi = m->W_in + (size_t)w * (size_t)D;
            int w_eff = 1 + (int)(xorshift64star(rng) % (uint64_t)win);

            for (int off = -w_eff; off <= w_eff; off++) {
                if (off == 0) continue;
                if (off < 0 && t < (size_t)(-off)) continue;
                if (off > 0 && t + (size_t)off >= n) continue;
                uint16_t c = toks[(size_t)((int64_t)t + off)];
                if (c < 2U) continue;

                memset(g_in, 0, (size_t)D * sizeof(float));
                for (int k = 0; k <= n_neg; k++) {
                    uint16_t tgt;
                    float lbl;
                    if (k == 0) {
                        tgt = c; lbl = 1.0f;
                    } else {
                        tgt = m->neg_table[xorshift64star(rng) & nmask];
                        if (tgt == w || tgt == c) continue;
                        lbl = 0.0f;
                    }
                    float *wo = m->W_out + (size_t)tgt * (size_t)D;
                    float dot = 0.0f;
                    for (int i = 0; i < D; i++) dot += wi[i] * wo[i];
                    float err = fast_sigmoid(dot) - lbl;
                    for (int i = 0; i < D; i++) {
                        g_in[i]  += err * wo[i];
                        g_out[i]  = err * wi[i];
                    }
                    sparse_vec_update(wo, m->m_out + (size_t)tgt * (size_t)D, m->v_out + (size_t)tgt * (size_t)D,
                                      &m->step_out[tgt], g_out, D, use_adam, cur_lr);
                }
                sparse_vec_update(wi, m->m_in + (size_t)w * (size_t)D, m->v_in + (size_t)w * (size_t)D,
                                  &m->step_in[w], g_in, D, use_adam, cur_lr);
            }
        }
    }
}

static inline float cosine_f32(const float *a, const float *b, int D) {
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (int i = 0; i < D; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    float den = sqrtf(na * nb);
    return (den > 1e-12f) ? (dot / den) : 0.0f;
}

static void sgns_eval_syns_cos(const SGNSModel *m, const SynPair *pairs, int n_pairs, int compute_nn,
                               double *out_auroc, double *out_pos, double *out_neg,
                               double *out_rec10, double *out_rec50) {
    float pos_s[MAX_SYN_PAIRS], neg_s[MAX_SYN_PAIRS];
    int np = 0, nn = 0;
    double sp = 0.0, sn = 0.0;
    for (int i = 0; i < n_pairs; i++) {
        float c = cosine_f32(m->W_in + (size_t)pairs[i].a * (size_t)m->D,
                             m->W_in + (size_t)pairs[i].b * (size_t)m->D, m->D);
        if (pairs[i].label == 1) { pos_s[np++] = c; sp += c; }
        else                     { neg_s[nn++] = c; sn += c; }
    }
    *out_pos = np ? sp / np : 0.0;
    *out_neg = nn ? sn / nn : 0.0;
    int64_t w2 = 0;
    for (int i = 0; i < np; i++) {
        for (int j = 0; j < nn; j++) {
            if (pos_s[i] > neg_s[j]) w2 += 2;
            else if (pos_s[i] == neg_s[j]) w2 += 1;
        }
    }
    *out_auroc = (np && nn) ? (double)w2 / (2.0 * (double)np * (double)nn) : 0.5;

    *out_rec10 = 0.0; *out_rec50 = 0.0;
    if (compute_nn && np > 0) {
        int h10 = 0, h50 = 0;
        for (int i = 0; i < n_pairs; i++) {
            if (pairs[i].label != 1) continue;
            uint16_t a = pairs[i].a, b = pairs[i].b;
            const float *va = m->W_in + (size_t)a * (size_t)m->D;
            float cab = cosine_f32(va, m->W_in + (size_t)b * (size_t)m->D, m->D);
            int hi = 0;
            for (int v = 2; v < VOCAB_SIZE; v++) {
                if (v == a || v == b) continue;
                if (cosine_f32(va, m->W_in + (size_t)v * (size_t)m->D, m->D) > cab) hi++;
            }
            if (hi < 10) h10++;
            if (hi < 50) h50++;
        }
        *out_rec10 = 100.0 * (double)h10 / (double)np;
        *out_rec50 = 100.0 * (double)h50 / (double)np;
    }
}

static void sgns_eval_paraphrases_cos(const SGNSModel *m, const char *path,
                                      double *out_auroc, double *out_pos, double *out_neg) {
    FILE *f = fopen(path, "r");
    if (!f) return;
    float pos_s[MAX_PARA_PAIRS], neg_s[MAX_PARA_PAIRS];
    int np = 0, nn = 0;
    double sp = 0.0, sn = 0.0;
    int lbl; char s1[256], s2[256];
    while (fscanf(f, "%d %255s %255s", &lbl, s1, s2) == 3) {
        uint16_t t1[32], t2[32];
        int n1 = parse_id_list(s1, t1, 32), n2 = parse_id_list(s2, t2, 32);
        float v1[256], v2[256];
        memset(v1, 0, sizeof(v1)); memset(v2, 0, sizeof(v2));
        for (int i = 0; i < n1; i++) {
            const float *w = m->W_in + (size_t)t1[i] * (size_t)m->D;
            float nm = 0.0f; for (int d = 0; d < m->D; d++) nm += w[d] * w[d];
            float inv = (nm > 1e-12f) ? (1.0f / sqrtf(nm)) : 0.0f;
            for (int d = 0; d < m->D; d++) v1[d] += w[d] * inv;
        }
        for (int i = 0; i < n2; i++) {
            const float *w = m->W_in + (size_t)t2[i] * (size_t)m->D;
            float nm = 0.0f; for (int d = 0; d < m->D; d++) nm += w[d] * w[d];
            float inv = (nm > 1e-12f) ? (1.0f / sqrtf(nm)) : 0.0f;
            for (int d = 0; d < m->D; d++) v2[d] += w[d] * inv;
        }
        float c = cosine_f32(v1, v2, m->D);
        if (lbl == 1) { pos_s[np++] = c; sp += c; }
        else          { neg_s[nn++] = c; sn += c; }
    }
    fclose(f);
    *out_pos = np ? sp / np : 0.0;
    *out_neg = nn ? sn / nn : 0.0;
    int64_t w2 = 0;
    for (int i = 0; i < np; i++) for (int j = 0; j < nn; j++) {
        if (pos_s[i] > neg_s[j]) w2 += 2; else if (pos_s[i] == neg_s[j]) w2 += 1;
    }
    *out_auroc = (np && nn) ? (double)w2 / (2.0 * (double)np * (double)nn) : 0.5;
}

/* Continuous FP32 Linear / MLP Zero-Shot Transfer Probe on SGNS embeddings */
static void sgns_eval_zs_continuous(const SGNSModel *m, const TransferCats *tc,
                                    double *out_sent_zs, double *out_comp_zs) {
    int D = m->D;
    /* 1. 8-class word-level zero-shot softmax classifier (Set A train -> Set B zero-shot test) */
    float W[MAX_CATS * 256], b[MAX_CATS];
    memset(W, 0, sizeof(W)); memset(b, 0, sizeof(b));
    for (int ep = 0; ep < 80; ep++) {
        for (int c = 0; c < tc->n_cats; c++) {
            for (int i = 0; i < tc->n_a[c]; i++) {
                const float *x = m->W_in + (size_t)tc->words_a[c][i] * (size_t)D;
                float nm = 0.0f; for (int d = 0; d < D; d++) nm += x[d] * x[d];
                float inv = (nm > 1e-12f) ? (1.0f / sqrtf(nm)) : 0.0f;
                float lg[MAX_CATS], mx = -1e30f;
                for (int k = 0; k < tc->n_cats; k++) {
                    float s = b[k];
                    for (int d = 0; d < D; d++) s += W[k * D + d] * (x[d] * inv);
                    lg[k] = s; if (s > mx) mx = s;
                }
                float sm = 0.0f;
                for (int k = 0; k < tc->n_cats; k++) { lg[k] = expf(lg[k] - mx); sm += lg[k]; }
                for (int k = 0; k < tc->n_cats; k++) {
                    float g = lg[k] / sm - (k == c ? 1.0f : 0.0f);
                    b[k] -= 0.1f * g;
                    for (int d = 0; d < D; d++) W[k * D + d] -= 0.1f * (g * x[d] * inv + 1e-4f * W[k * D + d]);
                }
            }
        }
    }
    int ok = 0, tot = 0;
    for (int c = 0; c < tc->n_cats; c++) {
        for (int i = 0; i < tc->n_b[c]; i++) {
            const float *x = m->W_in + (size_t)tc->words_b[c][i] * (size_t)D;
            float nm = 0.0f; for (int d = 0; d < D; d++) nm += x[d] * x[d];
            float inv = (nm > 1e-12f) ? (1.0f / sqrtf(nm)) : 0.0f;
            int best = 0; float bv = -1e30f;
            for (int k = 0; k < tc->n_cats; k++) {
                float s = b[k];
                for (int d = 0; d < D; d++) s += W[k * D + d] * (x[d] * inv);
                if (s > bv) { bv = s; best = k; }
            }
            if (best == c) ok++;
            tot++;
        }
    }
    *out_sent_zs = tot ? (100.0 * (double)ok / (double)tot) : 0.0;

    /* 2. 6-class 2-slot compositional rule softmax classifier on [e(slot1) || e(slot2)] */
    const int rules[6][2] = { {0, 6}, {0, 4}, {1, 2}, {3, 2}, {7, 5}, {7, 6} };
    float Wc[6 * 512], bc[6];
    memset(Wc, 0, sizeof(Wc)); memset(bc, 0, sizeof(bc));
    int D2 = 2 * D;
    for (int ep = 0; ep < 60; ep++) {
        for (int r = 0; r < 6; r++) {
            int c1 = rules[r][0], c2 = rules[r][1];
            for (int i = 0; i < tc->n_a[c1]; i++) {
                const float *x1 = m->W_in + (size_t)tc->words_a[c1][i] * (size_t)D;
                float n1 = 0.0f; for (int d = 0; d < D; d++) n1 += x1[d] * x1[d];
                float i1 = (n1 > 1e-12f) ? (1.0f / sqrtf(n1)) : 0.0f;
                for (int j = 0; j < tc->n_a[c2]; j++) {
                    const float *x2 = m->W_in + (size_t)tc->words_a[c2][j] * (size_t)D;
                    float n2 = 0.0f; for (int d = 0; d < D; d++) n2 += x2[d] * x2[d];
                    float i2 = (n2 > 1e-12f) ? (1.0f / sqrtf(n2)) : 0.0f;
                    float lg[6], mx = -1e30f;
                    for (int k = 0; k < 6; k++) {
                        float s = bc[k];
                        for (int d = 0; d < D; d++) s += Wc[k * D2 + d] * (x1[d] * i1) + Wc[k * D2 + D + d] * (x2[d] * i2);
                        lg[k] = s; if (s > mx) mx = s;
                    }
                    float sm = 0.0f;
                    for (int k = 0; k < 6; k++) { lg[k] = expf(lg[k] - mx); sm += lg[k]; }
                    for (int k = 0; k < 6; k++) {
                        float g = lg[k] / sm - (k == r ? 1.0f : 0.0f);
                        bc[k] -= 0.05f * g;
                        for (int d = 0; d < D; d++) {
                            Wc[k * D2 + d]     -= 0.05f * (g * x1[d] * i1 + 1e-4f * Wc[k * D2 + d]);
                            Wc[k * D2 + D + d] -= 0.05f * (g * x2[d] * i2 + 1e-4f * Wc[k * D2 + D + d]);
                        }
                    }
                }
            }
        }
    }
    int cok = 0, ctot = 0;
    for (int r = 0; r < 6; r++) {
        int c1 = rules[r][0], c2 = rules[r][1];
        for (int i = 0; i < tc->n_b[c1]; i++) {
            const float *x1 = m->W_in + (size_t)tc->words_b[c1][i] * (size_t)D;
            float n1 = 0.0f; for (int d = 0; d < D; d++) n1 += x1[d] * x1[d];
            float i1 = (n1 > 1e-12f) ? (1.0f / sqrtf(n1)) : 0.0f;
            for (int j = 0; j < tc->n_b[c2]; j++) {
                const float *x2 = m->W_in + (size_t)tc->words_b[c2][j] * (size_t)D;
                float n2 = 0.0f; for (int d = 0; d < D; d++) n2 += x2[d] * x2[d];
                float i2 = (n2 > 1e-12f) ? (1.0f / sqrtf(n2)) : 0.0f;
                int best = 0; float bv = -1e30f;
                for (int k = 0; k < 6; k++) {
                    float s = bc[k];
                    for (int d = 0; d < D; d++) s += Wc[k * D2 + d] * (x1[d] * i1) + Wc[k * D2 + D + d] * (x2[d] * i2);
                    if (s > bv) { bv = s; best = k; }
                }
                if (best == r) cok++;
                ctot++;
            }
        }
    }
    *out_comp_zs = ctot ? (100.0 * (double)cok / (double)ctot) : 0.0;
}

/* Export binarized Top-32-of-512 random hyperplane LSH codebook from SGNS embeddings */
static void sgns_to_codebook(const SGNSModel *m, uint64_t codes[VOCAB_SIZE][CONCEPT_WORDS], uint64_t seed) {
    int D = m->D;
    float *R = (float *)xalloc((size_t)CONCEPT_M * (size_t)D * sizeof(float));
    uint64_t st = seed ^ 0x51A8F3209E3779B9ULL;
    for (int j = 0; j < CONCEPT_M * D; j++) R[j] = (splitmix64_next(&st) & 1ULL) ? 1.0f : -1.0f;
    float mean[256];
    memset(mean, 0, sizeof(mean));
    for (int v = 24; v < VOCAB_SIZE; v++) {
        const float *w = m->W_in + (size_t)v * (size_t)D;
        for (int d = 0; d < D; d++) mean[d] += w[d];
    }
    for (int d = 0; d < D; d++) mean[d] /= (float)(VOCAB_SIZE - 24);

    float sc[CONCEPT_M];
    for (int v = 0; v < VOCAB_SIZE; v++) {
        const float *w = m->W_in + (size_t)v * (size_t)D;
        for (int j = 0; j < CONCEPT_M; j++) {
            const float *rj = R + (size_t)j * (size_t)D;
            float s = 0.0f;
            for (int d = 0; d < D; d++) s += (w[d] - mean[d]) * rj[d];
            sc[j] = s;
        }
        f32_scores_to_split_code(sc, codes[v]);
    }
    free(R);
}

/* ---------- Mode 1: Size-Matched ~4.5 MiB FP32 Contextual CBOW MLP (Causal or Masked) ---------- */

typedef struct {
    int emb, h1, ctx_slots, d_in, causal, use_adam;
    float *E, *W1, *b1, *W2, *b2;
    float *mE, *vE, *mW1, *vW1, *mb1, *vb1, *mW2, *vW2, *mb2, *vb2;
    float *gE, *gW1, *gb1, *gW2, *gb2;
    uint64_t step;
} CBOWCtxNN;

static size_t cbow_bytes(const CBOWCtxNN *m) {
    size_t n = (size_t)VOCAB_SIZE * (size_t)m->emb
             + (size_t)m->h1 * (size_t)m->d_in + (size_t)m->h1
             + (size_t)CONCEPT_M * (size_t)m->h1 + (size_t)CONCEPT_M;
    return n * sizeof(float);
}

static void cbow_init(CBOWCtxNN *m, int emb, int h1, int causal, int use_adam, uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->emb = emb; m->h1 = h1; m->causal = causal; m->use_adam = use_adam;
    m->ctx_slots = causal ? 3 : 4;
    m->d_in = m->ctx_slots * emb;

    size_t nE  = (size_t)VOCAB_SIZE * (size_t)emb;
    size_t nW1 = (size_t)h1 * (size_t)m->d_in;
    size_t nW2 = (size_t)CONCEPT_M * (size_t)h1;

    m->E = (float *)xalloc(nE * 4); m->W1 = (float *)xalloc(nW1 * 4); m->b1 = (float *)xalloc((size_t)h1 * 4);
    m->W2 = (float *)xalloc(nW2 * 4); m->b2 = (float *)xalloc(CONCEPT_M * 4);
    m->mE = (float *)xalloc(nE * 4); m->vE = (float *)xalloc(nE * 4);
    m->mW1 = (float *)xalloc(nW1 * 4); m->vW1 = (float *)xalloc(nW1 * 4);
    m->mb1 = (float *)xalloc((size_t)h1 * 4); m->vb1 = (float *)xalloc((size_t)h1 * 4);
    m->mW2 = (float *)xalloc(nW2 * 4); m->vW2 = (float *)xalloc(nW2 * 4);
    m->mb2 = (float *)xalloc(CONCEPT_M * 4); m->vb2 = (float *)xalloc(CONCEPT_M * 4);
    m->gE = (float *)xalloc(nE * 4); m->gW1 = (float *)xalloc(nW1 * 4); m->gb1 = (float *)xalloc((size_t)h1 * 4);
    m->gW2 = (float *)xalloc(nW2 * 4); m->gb2 = (float *)xalloc(CONCEPT_M * 4);

    uint64_t rng = seed ^ 0xCB04123456789ABCULL;
    float sE = 0.1f, s1 = sqrtf(2.0f / (float)m->d_in), s2 = sqrtf(1.0f / (float)h1);
    for (size_t i = 0; i < nE; i++)  m->E[i]  = (rand_uniform(&rng) * 2.0f - 1.0f) * sE;
    for (size_t i = 0; i < nW1; i++) m->W1[i] = (rand_uniform(&rng) * 2.0f - 1.0f) * s1;
    for (size_t i = 0; i < nW2; i++) m->W2[i] = (rand_uniform(&rng) * 2.0f - 1.0f) * s2;
}

static void cbow_free(CBOWCtxNN *m) {
    free(m->E); free(m->W1); free(m->b1); free(m->W2); free(m->b2);
    free(m->mE); free(m->vE); free(m->mW1); free(m->vW1); free(m->mb1); free(m->vb1);
    free(m->mW2); free(m->vW2); free(m->mb2); free(m->vb2);
    free(m->gE); free(m->gW1); free(m->gb1); free(m->gW2); free(m->gb2);
    memset(m, 0, sizeof(*m));
}

static void cbow_opt_step(float *w, const float *g, float *m1, float *v2, size_t n,
                          int use_adam, float lr, float inv_bs, float bc1, float bc2) {
    if (!use_adam) {
        float sc = lr * inv_bs;
        for (size_t i = 0; i < n; i++) w[i] -= sc * g[i];
        return;
    }
    for (size_t i = 0; i < n; i++) {
        float gi = g[i] * inv_bs;
        float mi = 0.9f * m1[i] + 0.1f * gi;
        float vi = 0.999f * v2[i] + 0.001f * gi * gi;
        m1[i] = mi; v2[i] = vi;
        w[i] -= lr * (mi / bc1) / (sqrtf(vi / bc2) + 1e-8f);
    }
}

static void cbow_forward_single(const CBOWCtxNN *m, const uint16_t slots[4], float *h1_out, float out_logits[CONCEPT_M]) {
    float x[512];
    for (int s = 0; s < m->ctx_slots; s++) {
        memcpy(x + s * m->emb, m->E + (size_t)slots[s] * (size_t)m->emb, (size_t)m->emb * sizeof(float));
    }
    int d_in = m->d_in, h1 = m->h1;
    for (int o = 0; o < h1; o++) {
        const float *wr = m->W1 + (size_t)o * (size_t)d_in;
        float sum = m->b1[o];
        for (int i = 0; i < d_in; i++) sum += wr[i] * x[i];
        h1_out[o] = (sum > 0.0f) ? sum : 0.0f;
    }
    for (int j = 0; j < CONCEPT_M; j++) {
        const float *wr = m->W2 + (size_t)j * (size_t)h1;
        float sum = m->b2[j];
        for (int o = 0; o < h1; o++) sum += wr[o] * h1_out[o];
        out_logits[j] = sum;
    }
}

static void cbow_train_stream(CBOWCtxNN *m, const uint16_t *toks, size_t n,
                              const uint64_t ref_codes[VOCAB_SIZE][CONCEPT_WORDS],
                              int epochs, int bs, float lr) {
    int d_in = m->d_in, h1 = m->h1, emb = m->emb, ns = m->ctx_slots;
    size_t nE = (size_t)VOCAB_SIZE * (size_t)emb;
    size_t nW1 = (size_t)h1 * (size_t)d_in;
    size_t nW2 = (size_t)CONCEPT_M * (size_t)h1;

    float *x_b = (float *)xalloc((size_t)bs * (size_t)d_in * 4);
    float *h_b = (float *)xalloc((size_t)bs * (size_t)h1 * 4);
    float *dh  = (float *)xalloc((size_t)bs * (size_t)h1 * 4);
    float *dx  = (float *)xalloc((size_t)bs * (size_t)d_in * 4);
    float *lg  = (float *)xalloc((size_t)bs * CONCEPT_M * 4);
    uint16_t *sl_b = (uint16_t *)xalloc((size_t)bs * 4 * sizeof(uint16_t));
    uint16_t *tg_b = (uint16_t *)xalloc((size_t)bs * sizeof(uint16_t));

    for (int ep = 0; ep < epochs; ep++) {
        int cnt = 0;
        uint16_t l1 = 0U, l2 = 0U, l3 = 0U;
        for (size_t t = 0; t < n; t++) {
            uint16_t w = toks[t];
            if (w == 0U) { l1 = l2 = l3 = 0U; continue; }
            uint16_t r1 = (t + 1 < n) ? toks[t + 1] : 0U;
            uint16_t r2 = (t + 2 < n && r1 != 0U) ? toks[t + 2] : 0U;
            if (w >= 24U && (l1 >= 2U || (!m->causal && r1 >= 2U))) {
                uint16_t *sl = sl_b + (size_t)cnt * 4ULL;
                if (m->causal) { sl[0] = l1; sl[1] = l2; sl[2] = l3; sl[3] = 0U; }
                else           { sl[0] = l1; sl[1] = l2; sl[2] = r1; sl[3] = r2; }
                tg_b[cnt++] = w;
                if (cnt == bs) {
                    memset(m->gE,  0, nE * 4);
                    memset(m->gW1, 0, nW1 * 4); memset(m->gb1, 0, (size_t)h1 * 4);
                    memset(m->gW2, 0, nW2 * 4); memset(m->gb2, 0, CONCEPT_M * 4);
                    memset(dh, 0, (size_t)bs * (size_t)h1 * 4);
                    memset(dx, 0, (size_t)bs * (size_t)d_in * 4);

                    for (int b = 0; b < bs; b++) {
                        for (int s = 0; s < ns; s++) {
                            memcpy(x_b + ((size_t)b * (size_t)d_in) + (size_t)s * (size_t)emb,
                                   m->E + (size_t)sl_b[(size_t)b * 4 + (size_t)s] * (size_t)emb,
                                   (size_t)emb * sizeof(float));
                        }
                    }
                    for (int o = 0; o < h1; o++) {
                        const float *wr = m->W1 + (size_t)o * (size_t)d_in;
                        float bo = m->b1[o];
                        for (int b = 0; b < bs; b++) {
                            const float *xb = x_b + (size_t)b * (size_t)d_in;
                            float sum = bo;
                            for (int i = 0; i < d_in; i++) sum += wr[i] * xb[i];
                            h_b[(size_t)b * (size_t)h1 + (size_t)o] = (sum > 0.0f) ? sum : 0.0f;
                        }
                    }
                    for (int j = 0; j < CONCEPT_M; j++) {
                        const float *wr = m->W2 + (size_t)j * (size_t)h1;
                        float *gw = m->gW2 + (size_t)j * (size_t)h1;
                        float bj = m->b2[j], gb = 0.0f;
                        for (int b = 0; b < bs; b++) {
                            const float *hb = h_b + (size_t)b * (size_t)h1;
                            float sum = bj;
                            for (int o = 0; o < h1; o++) sum += wr[o] * hb[o];
                            float y = (float)bit512_get(ref_codes[tg_b[b]], j);
                            /* Weighted BCE: 8x on positive bits so 32/512 sparse targets don't collapse to 0! */
                            float p = fast_sigmoid(sum);
                            float dl = (y > 0.5f) ? (8.0f * (p - 1.0f)) : p;
                            gb += dl;
                            float *dhb = dh + (size_t)b * (size_t)h1;
                            for (int o = 0; o < h1; o++) { gw[o] += dl * hb[o]; dhb[o] += dl * wr[o]; }
                        }
                        m->gb2[j] = gb;
                    }
                    for (int b = 0; b < bs; b++) {
                        float *dhb = dh + (size_t)b * (size_t)h1;
                        const float *hb = h_b + (size_t)b * (size_t)h1;
                        for (int o = 0; o < h1; o++) if (hb[o] <= 0.0f) dhb[o] = 0.0f;
                    }
                    for (int o = 0; o < h1; o++) {
                        const float *wr = m->W1 + (size_t)o * (size_t)d_in;
                        float *gw = m->gW1 + (size_t)o * (size_t)d_in;
                        float gb = 0.0f;
                        for (int b = 0; b < bs; b++) {
                            float d1 = dh[(size_t)b * (size_t)h1 + (size_t)o];
                            if (d1 == 0.0f) continue;
                            gb += d1;
                            const float *xb = x_b + (size_t)b * (size_t)d_in;
                            float *dxb = dx + (size_t)b * (size_t)d_in;
                            for (int i = 0; i < d_in; i++) { gw[i] += d1 * xb[i]; dxb[i] += d1 * wr[i]; }
                        }
                        m->gb1[o] = gb;
                    }
                    for (int b = 0; b < bs; b++) {
                        const float *dxb = dx + (size_t)b * (size_t)d_in;
                        for (int s = 0; s < ns; s++) {
                            uint16_t tid = sl_b[(size_t)b * 4 + (size_t)s];
                            float *ge = m->gE + (size_t)tid * (size_t)emb;
                            const float *dxs = dxb + (size_t)s * (size_t)emb;
                            for (int i = 0; i < emb; i++) ge[i] += dxs[i];
                        }
                    }
                    m->step++;
                    float inv_bs = 1.0f / (float)bs;
                    float bc1 = 1.0f - powf(0.9f, (float)m->step);
                    float bc2 = 1.0f - powf(0.999f, (float)m->step);
                    cbow_opt_step(m->E,  m->gE,  m->mE,  m->vE,  nE,        m->use_adam, lr, inv_bs, bc1, bc2);
                    cbow_opt_step(m->W1, m->gW1, m->mW1, m->vW1, nW1,       m->use_adam, lr, inv_bs, bc1, bc2);
                    cbow_opt_step(m->b1, m->gb1, m->mb1, m->vb1, (size_t)h1,m->use_adam, lr, inv_bs, bc1, bc2);
                    cbow_opt_step(m->W2, m->gW2, m->mW2, m->vW2, nW2,       m->use_adam, lr, inv_bs, bc1, bc2);
                    cbow_opt_step(m->b2, m->gb2, m->mb2, m->vb2, CONCEPT_M, m->use_adam, lr, inv_bs, bc1, bc2);
                    cnt = 0;
                }
            }
            l3 = l2; l2 = l1; l1 = w;
        }
    }
    free(x_b); free(h_b); free(dh); free(dx); free(lg); free(sl_b); free(tg_b);
}

static void cbow_eval_stream(const CBOWCtxNN *m, const uint16_t *toks, size_t n,
                             const uint64_t ref_codes[VOCAB_SIZE][CONCEPT_WORDS],
                             double *out_ov, uint64_t *out_ns, uint64_t *out_cnt) {
    float h1_buf[1024], logits[CONCEPT_M];
    uint16_t l1 = 0U, l2 = 0U, l3 = 0U;
    uint64_t ov_sum = 0ULL, cnt = 0ULL;
    uint64_t t0 = now_ns();
    for (size_t t = 0; t < n; t++) {
        uint16_t w = toks[t];
        if (w == 0U) { l1 = l2 = l3 = 0U; continue; }
        uint16_t r1 = (t + 1 < n) ? toks[t + 1] : 0U;
        uint16_t r2 = (t + 2 < n && r1 != 0U) ? toks[t + 2] : 0U;
        if (w >= 24U && (l1 >= 2U || (!m->causal && r1 >= 2U))) {
            uint16_t sl[4];
            if (m->causal) { sl[0] = l1; sl[1] = l2; sl[2] = l3; sl[3] = 0U; }
            else           { sl[0] = l1; sl[1] = l2; sl[2] = r1; sl[3] = r2; }
            cbow_forward_single(m, sl, h1_buf, logits);
            uint64_t zp[CONCEPT_WORDS];
            f32_scores_to_split_code(logits, zp);
            ov_sum += (uint64_t)popcnt512_and(zp, ref_codes[w]);
            cnt++;
        }
        l3 = l2; l2 = l1; l1 = w;
    }
    *out_ns  = now_ns() - t0;
    *out_cnt = cnt;
    *out_ov  = cnt ? (double)ov_sum / (double)cnt : 0.0;
}

static void cbow_eval_polysemy(const CBOWCtxNN *m, const char *path, double *out_ov, double *out_sep) {
    FILE *f = fopen(path, "r");
    if (!f) { *out_ov = 32.0; *out_sep = 0.0; return; }
    int tid, p1, p2, n = 0;
    char wname[64], s1[256], s2[256];
    double ov_sum = 0.0;
    float h1_buf[1024], lg1[CONCEPT_M], lg2[CONCEPT_M];
    while (fscanf(f, "%d %63s %d %255s %d %255s", &tid, wname, &p1, s1, &p2, s2) == 6) {
        uint16_t t1[32], t2[32];
        int n1 = parse_id_list(s1, t1, 32), n2 = parse_id_list(s2, t2, 32);
        uint16_t sl1[4], sl2[4];
        if (m->causal) {
            sl1[0] = p1 >= 1 ? t1[p1 - 1] : 0; sl1[1] = p1 >= 2 ? t1[p1 - 2] : 0; sl1[2] = p1 >= 3 ? t1[p1 - 3] : 0; sl1[3] = 0;
            sl2[0] = p2 >= 1 ? t2[p2 - 1] : 0; sl2[1] = p2 >= 2 ? t2[p2 - 2] : 0; sl2[2] = p2 >= 3 ? t2[p2 - 3] : 0; sl2[3] = 0;
        } else {
            sl1[0] = p1 >= 1 ? t1[p1 - 1] : 0; sl1[1] = p1 >= 2 ? t1[p1 - 2] : 0; sl1[2] = p1 + 1 < n1 ? t1[p1 + 1] : 0; sl1[3] = p1 + 2 < n1 ? t1[p1 + 2] : 0;
            sl2[0] = p2 >= 1 ? t2[p2 - 1] : 0; sl2[1] = p2 >= 2 ? t2[p2 - 2] : 0; sl2[2] = p2 + 1 < n2 ? t2[p2 + 1] : 0; sl2[3] = p2 + 2 < n2 ? t2[p2 + 2] : 0;
        }
        cbow_forward_single(m, sl1, h1_buf, lg1);
        cbow_forward_single(m, sl2, h1_buf, lg2);
        uint64_t z1[CONCEPT_WORDS], z2[CONCEPT_WORDS];
        f32_scores_to_split_code(lg1, z1);
        f32_scores_to_split_code(lg2, z2);
        ov_sum += (double)popcnt512_and(z1, z2);
        n++;
    }
    fclose(f);
    *out_ov  = n ? ov_sum / n : 32.0;
    *out_sep = 100.0 * (32.0 - *out_ov) / 32.0;
}

int main(int argc, char **argv) {
    const char *arm = "baseline_concept_nn";
    const char *data_dir = "data";
    const char *save_cb = NULL;
    const char *ref_cb  = NULL;
    int mode = NN_MODE_SGNS;
    int dim = 64, h1 = 640, causal = 1, use_adam = 1, epochs = 1, bs = 64, continual = 0;
    float lr = 0.003f;
    size_t train_words = 10000000;
    uint64_t seed = 42ULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--arm") == 0 && i + 1 < argc) arm = argv[++i];
        else if (strcmp(argv[i], "--data-dir") == 0 && i + 1 < argc) data_dir = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            const char *ms = argv[++i];
            if (strcmp(ms, "sgns") == 0) mode = NN_MODE_SGNS;
            else if (strcmp(ms, "cbow_ctx") == 0) mode = NN_MODE_CBOW_CTX;
            else { fprintf(stderr, "Unknown --mode %s\n", ms); return 1; }
        }
        else if (strcmp(argv[i], "--dim") == 0 && i + 1 < argc) dim = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h1") == 0 && i + 1 < argc) h1 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--causal") == 0 && i + 1 < argc) causal = atoi(argv[++i]);
        else if (strcmp(argv[i], "--opt") == 0 && i + 1 < argc) use_adam = (strcmp(argv[++i], "adam") == 0);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--bs") == 0 && i + 1 < argc) bs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) epochs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--continual") == 0 && i + 1 < argc) continual = atoi(argv[++i]);
        else if (strcmp(argv[i], "--train-words") == 0 && i + 1 < argc) train_words = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--save-codebook") == 0 && i + 1 < argc) save_cb = argv[++i];
        else if (strcmp(argv[i], "--ref-codebook") == 0 && i + 1 < argc) ref_cb = argv[++i];
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }

    char p_buf[512];
    uint32_t counts[VOCAB_SIZE];
    snprintf(p_buf, sizeof(p_buf), "%s/word_counts.u32", data_dir);
    if (load_u32_file(p_buf, counts, VOCAB_SIZE) != 0) return 1;

    uint64_t rng = seed ? seed : 1ULL;

    /* ---------- Continual Learning Mode (Domain A -> B -> C, ZERO Replay) ---------- */
    if (continual) {
        const char *dnames[3] = {"A", "B", "C"};
        uint16_t *tr_d[3], *va_d[3];
        size_t n_tr_d[3], n_va_d[3];
        SynPair syn_d[3][MAX_SYN_PAIRS];
        int n_syn_d[3];
        for (int k = 0; k < 3; k++) {
            snprintf(p_buf, sizeof(p_buf), "%s/dom_%s_train.u16", data_dir, dnames[k]);
            tr_d[k] = load_u16_file(p_buf, train_words, &n_tr_d[k]);
            snprintf(p_buf, sizeof(p_buf), "%s/dom_%s_val.u16", data_dir, dnames[k]);
            va_d[k] = load_u16_file(p_buf, 0, &n_va_d[k]);
            snprintf(p_buf, sizeof(p_buf), "%s/syn_%s.txt", data_dir, dnames[k]);
            n_syn_d[k] = load_syn_pairs(p_buf, syn_d[k]);
            if (!tr_d[k] || !va_d[k]) return 1;
        }

        uint64_t t0 = now_ns();
        if (mode == NN_MODE_SGNS) {
            SGNSModel sg;
            sgns_init(&sg, dim, counts, seed);
            double auroc[3][3];
            for (int st = 0; st < 3; st++) {
                sgns_train_stream(&sg, tr_d[st], n_tr_d[st], epochs, 4, 5, use_adam, lr, &rng);
                for (int d = 0; d < 3; d++) {
                    double p, ng, r10, r50;
                    sgns_eval_syns_cos(&sg, syn_d[d], n_syn_d[d], 0, &auroc[st][d], &p, &ng, &r10, &r50);
                }
                fprintf(stderr, "[%s stage %d] AUROC A=%.4f B=%.4f C=%.4f\n", arm, st + 1, auroc[st][0], auroc[st][1], auroc[st][2]);
            }
            uint64_t tms = (now_ns() - t0) / 1000000ULL;
            printf("ARM=%s\nOPT=%s\nMODEL_BYTES=%zu\n", arm, use_adam ? "adam" : "sgd", (size_t)VOCAB_SIZE * (size_t)dim * (size_t)2 * sizeof(float));
            printf("AUROC_A1=%.6f\nAUROC_A2=%.6f\nAUROC_B2=%.6f\nAUROC_A3=%.6f\nAUROC_B3=%.6f\nAUROC_C3=%.6f\n",
                   auroc[0][0], auroc[1][0], auroc[1][1], auroc[2][0], auroc[2][1], auroc[2][2]);
            printf("AUROC_AVG_FINAL=%.6f\nAUROC_FORGET_A=%.6f\nAUROC_FORGET_B=%.6f\nTRAIN_MS=%llu\n",
                   (auroc[2][0] + auroc[2][1] + auroc[2][2]) / 3.0,
                   auroc[0][0] - auroc[2][0], auroc[1][1] - auroc[2][1], (unsigned long long)tms);
            sgns_free(&sg);
        } else {
            uint64_t (*ref_codes)[CONCEPT_WORDS] = (uint64_t (*)[CONCEPT_WORDS])xalloc((size_t)VOCAB_SIZE * CONCEPT_WORDS * 8ULL);
            if (!ref_cb || load_codebook(ref_cb, ref_codes) != 0) { fprintf(stderr, "ERROR: cbow_ctx requires --ref-codebook\n"); return 1; }
            CBOWCtxNN cb;
            cbow_init(&cb, dim, h1, causal, use_adam, seed);
            double ov[3][3];
            uint64_t dec_ns = 0ULL, pred_cnt = 0ULL;
            for (int st = 0; st < 3; st++) {
                cbow_train_stream(&cb, tr_d[st], n_tr_d[st], ref_codes, epochs, bs, lr);
                for (int d = 0; d < 3; d++) {
                    uint64_t ns = 0ULL, pc = 0ULL;
                    cbow_eval_stream(&cb, va_d[d], n_va_d[d], ref_codes, &ov[st][d], &ns, &pc);
                    if (st == 2 && d == 0) { dec_ns = ns; pred_cnt = pc; }
                }
                fprintf(stderr, "[%s stage %d] CTX_OV A=%.2f B=%.2f C=%.2f\n", arm, st + 1, ov[st][0], ov[st][1], ov[st][2]);
            }
            uint64_t tms = (now_ns() - t0) / 1000000ULL;
            printf("ARM=%s\nOPT=%s\nMODEL_BYTES=%zu\n", arm, use_adam ? "adam" : "sgd", cbow_bytes(&cb));
            printf("OV_A1=%.4f\nOV_A2=%.4f\nOV_B2=%.4f\nOV_A3=%.4f\nOV_B3=%.4f\nOV_C3=%.4f\n",
                   ov[0][0], ov[1][0], ov[1][1], ov[2][0], ov[2][1], ov[2][2]);
            printf("OV_AVG_FINAL=%.4f\nOV_FORGET_A=%.4f\nOV_FORGET_B=%.4f\n",
                   (ov[2][0] + ov[2][1] + ov[2][2]) / 3.0, ov[0][0] - ov[2][0], ov[1][1] - ov[2][1]);
            printf("DECODE_NS=%llu\nPRED_CNT=%llu\nUS_PER_TOK=%.3f\nTRAIN_MS=%llu\n",
                   (unsigned long long)dec_ns, (unsigned long long)pred_cnt,
                   pred_cnt ? (double)dec_ns / (1000.0 * (double)pred_cnt) : 0.0, (unsigned long long)tms);
            cbow_free(&cb);
            free(ref_codes);
        }
        for (int k = 0; k < 3; k++) { free(tr_d[k]); free(va_d[k]); }
        return 0;
    }

    /* ---------- Standard Training + Test 1 & Test 2 Evaluation ---------- */
    size_t n_tr = 0, n_val = 0;
    snprintf(p_buf, sizeof(p_buf), "%s/train_words.u16", data_dir);
    uint16_t *tr_toks = load_u16_file(p_buf, train_words, &n_tr);
    snprintf(p_buf, sizeof(p_buf), "%s/val_words.u16", data_dir);
    uint16_t *val_toks = load_u16_file(p_buf, 0, &n_val);
    if (!tr_toks || !val_toks) return 1;

    SynPair syn_all[MAX_SYN_PAIRS];
    snprintf(p_buf, sizeof(p_buf), "%s/syn_pairs.txt", data_dir);
    int n_syn = load_syn_pairs(p_buf, syn_all);

    TransferCats tcats;
    snprintf(p_buf, sizeof(p_buf), "%s/transfer_cats.txt", data_dir);
    if (load_transfer_cats(p_buf, &tcats) != 0) return 1;

    uint64_t t0 = now_ns();
    if (mode == NN_MODE_SGNS) {
        SGNSModel sg;
        sgns_init(&sg, dim, counts, seed);
        sgns_train_stream(&sg, tr_toks, n_tr, epochs, 4, 5, use_adam, lr, &rng);
        uint64_t tms = (now_ns() - t0) / 1000000ULL;

        double auroc = 0.0, pos_c = 0.0, neg_c = 0.0, r10 = 0.0, r50 = 0.0;
        double p_auroc = 0.0, p_pos = 0.0, p_neg = 0.0, zs_sent = 0.0, zs_comp = 0.0;
        sgns_eval_syns_cos(&sg, syn_all, n_syn, 1, &auroc, &pos_c, &neg_c, &r10, &r50);
        snprintf(p_buf, sizeof(p_buf), "%s/paraphrase_pairs.txt", data_dir);
        sgns_eval_paraphrases_cos(&sg, p_buf, &p_auroc, &p_pos, &p_neg);
        sgns_eval_zs_continuous(&sg, &tcats, &zs_sent, &zs_comp);

        if (save_cb) {
            uint64_t (*cb)[CONCEPT_WORDS] = (uint64_t (*)[CONCEPT_WORDS])xalloc((size_t)VOCAB_SIZE * CONCEPT_WORDS * 8ULL);
            sgns_to_codebook(&sg, cb, seed);
            save_codebook(save_cb, cb);
            free(cb);
        }

        printf("ARM=%s\nMODE=sgns\nOPT=%s\nMODEL_BYTES=%zu\n", arm, use_adam ? "adam" : "sgd", (size_t)VOCAB_SIZE * (size_t)dim * (size_t)2 * sizeof(float));
        printf("SYN_AUROC=%.6f\nSYN_COS=%.4f\nRND_COS=%.4f\nSYN_REC10=%.2f\nSYN_REC50=%.2f\n", auroc, pos_c, neg_c, r10, r50);
        printf("PARA_AUROC=%.6f\nPARA_POS_COS=%.4f\nPARA_NEG_COS=%.4f\n", p_auroc, p_pos, p_neg);
        printf("ZS_CONT_WORD_ACC=%.2f\nCOMP_CONT_ACC=%.2f\nTRAIN_MS=%llu\n", zs_sent, zs_comp, (unsigned long long)tms);
        sgns_free(&sg);
    } else {
        uint64_t (*ref_codes)[CONCEPT_WORDS] = (uint64_t (*)[CONCEPT_WORDS])xalloc((size_t)VOCAB_SIZE * CONCEPT_WORDS * 8ULL);
        if (!ref_cb || load_codebook(ref_cb, ref_codes) != 0) { fprintf(stderr, "ERROR: cbow_ctx requires --ref-codebook\n"); return 1; }
        CBOWCtxNN cb;
        cbow_init(&cb, dim, h1, causal, use_adam, seed);
        cbow_train_stream(&cb, tr_toks, n_tr, ref_codes, epochs, bs, lr);
        uint64_t tms = (now_ns() - t0) / 1000000ULL;

        double ov = 0.0, poly_ov = 32.0, poly_sep = 0.0;
        uint64_t dec_ns = 0ULL, pred_cnt = 0ULL;
        cbow_eval_stream(&cb, val_toks, n_val, ref_codes, &ov, &dec_ns, &pred_cnt);
        snprintf(p_buf, sizeof(p_buf), "%s/polysemy_pairs.txt", data_dir);
        cbow_eval_polysemy(&cb, p_buf, &poly_ov, &poly_sep);

        printf("ARM=%s\nMODE=cbow_ctx\nCAUSAL=%d\nOPT=%s\nMODEL_BYTES=%zu\n", arm, causal, use_adam ? "adam" : "sgd", cbow_bytes(&cb));
        printf("CTX_VAL_OV=%.4f\nPOLY_SAME_OV=%.4f\nPOLY_SEP_PCT=%.2f\n", ov, poly_ov, poly_sep);
        printf("DECODE_NS=%llu\nPRED_CNT=%llu\nUS_PER_TOK=%.3f\nTRAIN_MS=%llu\n",
               (unsigned long long)dec_ns, (unsigned long long)pred_cnt,
               pred_cnt ? (double)dec_ns / (1000.0 * (double)pred_cnt) : 0.0, (unsigned long long)tms);
        cbow_free(&cb);
        free(ref_codes);
    }

    free(tr_toks);
    free(val_toks);
    return 0;
}
