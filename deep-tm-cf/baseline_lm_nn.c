/*
 * baseline_lm_nn.c — Native C99 FP32 Backprop Deep Residual MLP Language Model
 *                    (Adam / SGD, Softmax Cross-Entropy) on TinyStories BPE-512
 *
 * Fair head-to-head neural baseline against deep_tm_lm_cf.c:
 *   - Uses the exact same TinyStories BPE-512 token files (V = 512) and val_bytes = 276,519.
 *   - Computes true cross-entropy Val-100K BPB (base-2 negative log likelihood / val_bytes).
 *   - Measures true 1-core autoregressive decode latency (us/tok) with batch_size = 1.
 *   - Supports continual domain training (--train-a / --train-b / --train-c + --val-a/b/c).
 *
 * Compile:
 *   gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native baseline_lm_nn.c -lm -o baseline_lm_nn
 */

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define VOCAB_SIZE 512
#define MAX_CTX    16
#define MAX_BS     64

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

static inline float rand_uniform(uint64_t *rng) {
    return (float)(splitmix64_next(rng) >> 40) / (float)(1ULL << 24);
}

static void *xalloc_aligned(size_t nbytes) {
    void *p = NULL;
    size_t sz = ((nbytes + 31ULL) / 32ULL) * 32ULL;
    if (sz == 0) sz = 32;
    if (posix_memalign(&p, 32, sz) != 0 || !p) { fprintf(stderr, "OOM\n"); exit(1); }
    memset(p, 0, sz);
    return p;
}

static uint16_t *load_u16_tokens(const char *path, size_t max_toks, size_t *out_n) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", path); return NULL; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0 || (sz & 1L) != 0) { fclose(f); return NULL; }
    rewind(f);
    size_t n = (size_t)sz / sizeof(uint16_t);
    if (max_toks > 0 && n > max_toks) n = max_toks;
    uint16_t *buf = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, sizeof(uint16_t), n, f) != n) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *out_n = n;
    return buf;
}

/* ---------- 3-Layer Causal Context MLP Language Model (Emb -> H1 -> H2 -> V=512) ---------- */

typedef struct {
    int ctx;       /* number of context tokens (e.g. 4 or 8) */
    int emb;       /* token embedding dim */
    int d_in;      /* ctx * emb */
    int h1;        /* hidden layer 1 width */
    int h2;        /* hidden layer 2 width */
    int use_adam;
    float lr;
    uint64_t step;

    /* Parameters */
    float *E;      /* [VOCAB_SIZE * emb] */
    float *W1;     /* [h1 * d_in] */
    float *b1;     /* [h1] */
    float *W2;     /* [h2 * h1] */
    float *b2;     /* [h2] */
    float *W3;     /* [VOCAB_SIZE * h2] */
    float *b3;     /* [VOCAB_SIZE] */

    /* Gradients */
    float *gE, *gW1, *gb1, *gW2, *gb2, *gW3, *gb3;

    /* Adam moments */
    float *mE, *vE, *mW1, *vW1, *mb1, *vb1, *mW2, *vW2, *mb2, *vb2, *mW3, *vW3, *mb3, *vb3;

    /* Batched forward/backward scratch */
    float *x_buf;     /* [MAX_BS * d_in] */
    float *h1_buf;    /* [MAX_BS * h1] */
    float *h2_buf;    /* [MAX_BS * h2] */
    float *logits;    /* [MAX_BS * VOCAB_SIZE] */
    float *dh2_buf;   /* [MAX_BS * h2] */
    float *dh1_buf;   /* [MAX_BS * h1] */
    float *dx_buf;    /* [MAX_BS * d_in] */
    uint16_t *ctx_toks; /* [MAX_BS * MAX_CTX] */
} NeuralLM;

static size_t lm_param_bytes(const NeuralLM *m) {
    size_t n = (size_t)VOCAB_SIZE * (size_t)m->emb
             + (size_t)m->h1 * (size_t)m->d_in + (size_t)m->h1
             + (size_t)m->h2 * (size_t)m->h1   + (size_t)m->h2
             + (size_t)VOCAB_SIZE * (size_t)m->h2 + (size_t)VOCAB_SIZE;
    return n * sizeof(float);
}

static void init_mat(float *w, size_t n, float scale, uint64_t *rng) {
    for (size_t i = 0; i < n; i++) w[i] = (rand_uniform(rng) * 2.0f - 1.0f) * scale;
}

static void lm_init(NeuralLM *m, int ctx, int emb, int h1, int h2, int use_adam, float lr, uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->ctx = ctx; m->emb = emb; m->d_in = ctx * emb;
    m->h1 = h1; m->h2 = h2;
    m->use_adam = use_adam; m->lr = lr;

    size_t nE  = (size_t)VOCAB_SIZE * (size_t)emb;
    size_t nW1 = (size_t)h1 * (size_t)m->d_in;
    size_t nW2 = (size_t)h2 * (size_t)h1;
    size_t nW3 = (size_t)VOCAB_SIZE * (size_t)h2;

    m->E  = (float *)xalloc_aligned(nE * sizeof(float));
    m->W1 = (float *)xalloc_aligned(nW1 * sizeof(float));
    m->b1 = (float *)xalloc_aligned((size_t)h1 * sizeof(float));
    m->W2 = (float *)xalloc_aligned(nW2 * sizeof(float));
    m->b2 = (float *)xalloc_aligned((size_t)h2 * sizeof(float));
    m->W3 = (float *)xalloc_aligned(nW3 * sizeof(float));
    m->b3 = (float *)xalloc_aligned(VOCAB_SIZE * sizeof(float));

    m->gE  = (float *)xalloc_aligned(nE * sizeof(float));
    m->gW1 = (float *)xalloc_aligned(nW1 * sizeof(float));
    m->gb1 = (float *)xalloc_aligned((size_t)h1 * sizeof(float));
    m->gW2 = (float *)xalloc_aligned(nW2 * sizeof(float));
    m->gb2 = (float *)xalloc_aligned((size_t)h2 * sizeof(float));
    m->gW3 = (float *)xalloc_aligned(nW3 * sizeof(float));
    m->gb3 = (float *)xalloc_aligned(VOCAB_SIZE * sizeof(float));

    if (use_adam) {
        m->mE  = (float *)xalloc_aligned(nE * sizeof(float));
        m->vE  = (float *)xalloc_aligned(nE * sizeof(float));
        m->mW1 = (float *)xalloc_aligned(nW1 * sizeof(float));
        m->vW1 = (float *)xalloc_aligned(nW1 * sizeof(float));
        m->mb1 = (float *)xalloc_aligned((size_t)h1 * sizeof(float));
        m->vb1 = (float *)xalloc_aligned((size_t)h1 * sizeof(float));
        m->mW2 = (float *)xalloc_aligned(nW2 * sizeof(float));
        m->vW2 = (float *)xalloc_aligned(nW2 * sizeof(float));
        m->mb2 = (float *)xalloc_aligned((size_t)h2 * sizeof(float));
        m->vb2 = (float *)xalloc_aligned((size_t)h2 * sizeof(float));
        m->mW3 = (float *)xalloc_aligned(nW3 * sizeof(float));
        m->vW3 = (float *)xalloc_aligned(nW3 * sizeof(float));
        m->mb3 = (float *)xalloc_aligned(VOCAB_SIZE * sizeof(float));
        m->vb3 = (float *)xalloc_aligned(VOCAB_SIZE * sizeof(float));
    }

    m->x_buf    = (float *)xalloc_aligned((size_t)MAX_BS * (size_t)m->d_in * sizeof(float));
    m->h1_buf   = (float *)xalloc_aligned((size_t)MAX_BS * (size_t)h1 * sizeof(float));
    m->h2_buf   = (float *)xalloc_aligned((size_t)MAX_BS * (size_t)h2 * sizeof(float));
    m->logits   = (float *)xalloc_aligned((size_t)MAX_BS * VOCAB_SIZE * sizeof(float));
    m->dh2_buf  = (float *)xalloc_aligned((size_t)MAX_BS * (size_t)h2 * sizeof(float));
    m->dh1_buf  = (float *)xalloc_aligned((size_t)MAX_BS * (size_t)h1 * sizeof(float));
    m->dx_buf   = (float *)xalloc_aligned((size_t)MAX_BS * (size_t)m->d_in * sizeof(float));
    m->ctx_toks = (uint16_t *)xalloc_aligned((size_t)MAX_BS * MAX_CTX * sizeof(uint16_t));

    uint64_t rng = seed ? seed : 1ULL;
    init_mat(m->E,  nE,  0.2f, &rng);
    init_mat(m->W1, nW1, sqrtf(2.0f / (float)m->d_in), &rng);
    init_mat(m->W2, nW2, sqrtf(2.0f / (float)h1), &rng);
    init_mat(m->W3, nW3, sqrtf(1.0f / (float)h2), &rng);
}

static void lm_free(NeuralLM *m) {
    free(m->E); free(m->W1); free(m->b1); free(m->W2); free(m->b2); free(m->W3); free(m->b3);
    free(m->gE); free(m->gW1); free(m->gb1); free(m->gW2); free(m->gb2); free(m->gW3); free(m->gb3);
    free(m->mE); free(m->vE); free(m->mW1); free(m->vW1); free(m->mb1); free(m->vb1);
    free(m->mW2); free(m->vW2); free(m->mb2); free(m->vb2); free(m->mW3); free(m->vW3); free(m->mb3); free(m->vb3);
    free(m->x_buf); free(m->h1_buf); free(m->h2_buf); free(m->logits);
    free(m->dh2_buf); free(m->dh1_buf); free(m->dx_buf); free(m->ctx_toks);
    memset(m, 0, sizeof(*m));
}

static inline void opt_update(float *p, float *g, float *mm, float *vv, size_t n,
                              int use_adam, float lr, float inv_bs, float bc1, float bc2) {
    if (use_adam) {
        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        for (size_t i = 0; i < n; i++) {
            float gi = g[i] * inv_bs;
            g[i] = 0.0f;
            float mi = b1 * mm[i] + (1.0f - b1) * gi;
            float vi = b2 * vv[i] + (1.0f - b2) * gi * gi;
            mm[i] = mi; vv[i] = vi;
            p[i] -= lr * (mi / bc1) / (sqrtf(vi / bc2) + eps);
        }
    } else {
        for (size_t i = 0; i < n; i++) {
            p[i] -= lr * (g[i] * inv_bs);
            g[i] = 0.0f;
        }
    }
}

/* Cache-friendly batched forward + backward + optimizer step */
static void lm_train_batch(NeuralLM *m, const uint16_t *ctx_batch, const uint16_t *tgts, int B, float lr) {
    const int d_in = m->d_in, h1 = m->h1, h2 = m->h2, emb = m->emb, ctx = m->ctx;

    /* 1. Gather embeddings */
    for (int b = 0; b < B; b++) {
        float *xb = m->x_buf + (size_t)b * (size_t)d_in;
        const uint16_t *ct = ctx_batch + (size_t)b * MAX_CTX;
        for (int k = 0; k < ctx; k++) {
            memcpy(xb + (size_t)k * (size_t)emb, m->E + (size_t)ct[k] * (size_t)emb, (size_t)emb * sizeof(float));
        }
    }

    /* 2. Forward Layer 1: h1 = ReLU(x * W1^T + b1) */
    for (int o = 0; o < h1; o++) {
        const float *wrow = m->W1 + (size_t)o * (size_t)d_in;
        float bo = m->b1[o];
        for (int b = 0; b < B; b++) {
            const float *xb = m->x_buf + (size_t)b * (size_t)d_in;
            float s = bo;
            for (int i = 0; i < d_in; i++) s += wrow[i] * xb[i];
            m->h1_buf[(size_t)b * (size_t)h1 + (size_t)o] = (s > 0.0f) ? s : 0.0f;
        }
    }

    /* 3. Forward Layer 2: h2 = ReLU(h1 * W2^T + b2) */
    for (int o = 0; o < h2; o++) {
        const float *wrow = m->W2 + (size_t)o * (size_t)h1;
        float bo = m->b2[o];
        for (int b = 0; b < B; b++) {
            const float *hb = m->h1_buf + (size_t)b * (size_t)h1;
            float s = bo;
            for (int i = 0; i < h1; i++) s += wrow[i] * hb[i];
            m->h2_buf[(size_t)b * (size_t)h2 + (size_t)o] = (s > 0.0f) ? s : 0.0f;
        }
    }

    /* 4. Forward Output Layer 3: logits = h2 * W3^T + b3 */
    for (int v = 0; v < VOCAB_SIZE; v++) {
        const float *wrow = m->W3 + (size_t)v * (size_t)h2;
        float bv = m->b3[v];
        for (int b = 0; b < B; b++) {
            const float *hb = m->h2_buf + (size_t)b * (size_t)h2;
            float s = bv;
            for (int i = 0; i < h2; i++) s += wrow[i] * hb[i];
            m->logits[(size_t)b * VOCAB_SIZE + (size_t)v] = s;
        }
    }

    /* 5. Softmax Cross-Entropy gradient dlogits = probs - one_hot(tgt) */
    for (int b = 0; b < B; b++) {
        float *lg = m->logits + (size_t)b * VOCAB_SIZE;
        float mx = lg[0];
        for (int v = 1; v < VOCAB_SIZE; v++) if (lg[v] > mx) mx = lg[v];
        float sum = 0.0f;
        for (int v = 0; v < VOCAB_SIZE; v++) { lg[v] = expf(lg[v] - mx); sum += lg[v]; }
        float inv_s = 1.0f / sum;
        for (int v = 0; v < VOCAB_SIZE; v++) lg[v] *= inv_s;
        lg[tgts[b]] -= 1.0f;
    }

    /* 6. Backward Layer 3 */
    memset(m->dh2_buf, 0, (size_t)B * (size_t)h2 * sizeof(float));
    for (int v = 0; v < VOCAB_SIZE; v++) {
        float *gw = m->gW3 + (size_t)v * (size_t)h2;
        const float *wr = m->W3 + (size_t)v * (size_t)h2;
        float gb = 0.0f;
        for (int b = 0; b < B; b++) {
            float dl = m->logits[(size_t)b * VOCAB_SIZE + (size_t)v];
            gb += dl;
            const float *hb = m->h2_buf + (size_t)b * (size_t)h2;
            float *dh2 = m->dh2_buf + (size_t)b * (size_t)h2;
            for (int i = 0; i < h2; i++) {
                gw[i]  += dl * hb[i];
                dh2[i] += dl * wr[i];
            }
        }
        m->gb3[v] += gb;
    }
    for (int b = 0; b < B; b++) {
        float *dh2 = m->dh2_buf + (size_t)b * (size_t)h2;
        const float *h2b = m->h2_buf + (size_t)b * (size_t)h2;
        for (int i = 0; i < h2; i++) if (h2b[i] <= 0.0f) dh2[i] = 0.0f;
    }

    /* 7. Backward Layer 2 */
    memset(m->dh1_buf, 0, (size_t)B * (size_t)h1 * sizeof(float));
    for (int o = 0; o < h2; o++) {
        float *gw = m->gW2 + (size_t)o * (size_t)h1;
        const float *wr = m->W2 + (size_t)o * (size_t)h1;
        float gb = 0.0f;
        for (int b = 0; b < B; b++) {
            float d2 = m->dh2_buf[(size_t)b * (size_t)h2 + (size_t)o];
            if (d2 == 0.0f) continue;
            gb += d2;
            const float *hb = m->h1_buf + (size_t)b * (size_t)h1;
            float *dh1 = m->dh1_buf + (size_t)b * (size_t)h1;
            for (int i = 0; i < h1; i++) {
                gw[i]  += d2 * hb[i];
                dh1[i] += d2 * wr[i];
            }
        }
        m->gb2[o] += gb;
    }
    for (int b = 0; b < B; b++) {
        float *dh1 = m->dh1_buf + (size_t)b * (size_t)h1;
        const float *h1b = m->h1_buf + (size_t)b * (size_t)h1;
        for (int i = 0; i < h1; i++) if (h1b[i] <= 0.0f) dh1[i] = 0.0f;
    }

    /* 8. Backward Layer 1 -> dx -> gE */
    memset(m->dx_buf, 0, (size_t)B * (size_t)d_in * sizeof(float));
    for (int o = 0; o < h1; o++) {
        float *gw = m->gW1 + (size_t)o * (size_t)d_in;
        const float *wr = m->W1 + (size_t)o * (size_t)d_in;
        float gb = 0.0f;
        for (int b = 0; b < B; b++) {
            float d1 = m->dh1_buf[(size_t)b * (size_t)h1 + (size_t)o];
            if (d1 == 0.0f) continue;
            gb += d1;
            const float *xb = m->x_buf + (size_t)b * (size_t)d_in;
            float *dx = m->dx_buf + (size_t)b * (size_t)d_in;
            for (int i = 0; i < d_in; i++) {
                gw[i] += d1 * xb[i];
                dx[i] += d1 * wr[i];
            }
        }
        m->gb1[o] += gb;
    }
    for (int b = 0; b < B; b++) {
        const float *dx = m->dx_buf + (size_t)b * (size_t)d_in;
        const uint16_t *ct = ctx_batch + (size_t)b * MAX_CTX;
        for (int k = 0; k < ctx; k++) {
            float *ge = m->gE + (size_t)ct[k] * (size_t)emb;
            const float *dxk = dx + (size_t)k * (size_t)emb;
            for (int i = 0; i < emb; i++) ge[i] += dxk[i];
        }
    }

    /* 9. Parameter step */
    m->step++;
    float inv_bs = 1.0f / (float)B;
    float bc1 = 1.0f - powf(0.9f, (float)m->step);
    float bc2 = 1.0f - powf(0.999f, (float)m->step);
    opt_update(m->E,  m->gE,  m->mE,  m->vE,  (size_t)VOCAB_SIZE * (size_t)emb, m->use_adam, lr, inv_bs, bc1, bc2);
    opt_update(m->W1, m->gW1, m->mW1, m->vW1, (size_t)h1 * (size_t)d_in,        m->use_adam, lr, inv_bs, bc1, bc2);
    opt_update(m->b1, m->gb1, m->mb1, m->vb1, (size_t)h1,                       m->use_adam, lr, inv_bs, bc1, bc2);
    opt_update(m->W2, m->gW2, m->mW2, m->vW2, (size_t)h2 * (size_t)h1,          m->use_adam, lr, inv_bs, bc1, bc2);
    opt_update(m->b2, m->gb2, m->mb2, m->vb2, (size_t)h2,                       m->use_adam, lr, inv_bs, bc1, bc2);
    opt_update(m->W3, m->gW3, m->mW3, m->vW3, (size_t)VOCAB_SIZE * (size_t)h2,  m->use_adam, lr, inv_bs, bc1, bc2);
    opt_update(m->b3, m->gb3, m->mb3, m->vb3, (size_t)VOCAB_SIZE,               m->use_adam, lr, inv_bs, bc1, bc2);
}

static void lm_train_epoch(NeuralLM *m, const uint16_t *toks, size_t n_toks, int eos_id, int bs, float lr) {
    uint16_t ring[MAX_CTX];
    for (int k = 0; k < MAX_CTX; k++) ring[k] = (uint16_t)eos_id;
    ring[0] = toks[0];

    uint16_t tgt_buf[MAX_BS];
    int b_cnt = 0;
    for (size_t t = 1; t < n_toks; t++) {
        uint16_t tgt = toks[t];
        memcpy(m->ctx_toks + (size_t)b_cnt * MAX_CTX, ring, MAX_CTX * sizeof(uint16_t));
        tgt_buf[b_cnt++] = tgt;

        if (b_cnt == bs) {
            lm_train_batch(m, m->ctx_toks, tgt_buf, bs, lr);
            b_cnt = 0;
        }
        if ((int)tgt == eos_id) {
            for (int k = 0; k < MAX_CTX; k++) ring[k] = (uint16_t)eos_id;
        } else {
            for (int k = m->ctx - 1; k > 0; k--) ring[k] = ring[k - 1];
            ring[0] = tgt;
        }
    }
    if (b_cnt > 0) lm_train_batch(m, m->ctx_toks, tgt_buf, b_cnt, lr);
}

/* True 1-token-at-a-time autoregressive eval measuring exact Val BPB & 1-core us/tok */
static double lm_eval_stream(NeuralLM *m, const uint16_t *toks, size_t n_toks, uint64_t val_bytes, int eos_id, uint64_t *out_ns) {
    const int d_in = m->d_in, h1 = m->h1, h2 = m->h2, emb = m->emb, ctx = m->ctx;
    uint16_t ring[MAX_CTX];
    for (int k = 0; k < MAX_CTX; k++) ring[k] = (uint16_t)eos_id;
    ring[0] = toks[0];

    double total_bits = 0.0;
    uint64_t t0 = now_ns();
    for (size_t t = 1; t < n_toks; t++) {
        uint16_t tgt = toks[t];
        for (int k = 0; k < ctx; k++) {
            memcpy(m->x_buf + (size_t)k * (size_t)emb, m->E + (size_t)ring[k] * (size_t)emb, (size_t)emb * sizeof(float));
        }
        for (int o = 0; o < h1; o++) {
            const float *wr = m->W1 + (size_t)o * (size_t)d_in;
            float s = m->b1[o];
            for (int i = 0; i < d_in; i++) s += wr[i] * m->x_buf[i];
            m->h1_buf[o] = (s > 0.0f) ? s : 0.0f;
        }
        for (int o = 0; o < h2; o++) {
            const float *wr = m->W2 + (size_t)o * (size_t)h1;
            float s = m->b2[o];
            for (int i = 0; i < h1; i++) s += wr[i] * m->h1_buf[i];
            m->h2_buf[o] = (s > 0.0f) ? s : 0.0f;
        }
        float mx = -1e30f;
        for (int v = 0; v < VOCAB_SIZE; v++) {
            const float *wr = m->W3 + (size_t)v * (size_t)h2;
            float s = m->b3[v];
            for (int i = 0; i < h2; i++) s += wr[i] * m->h2_buf[i];
            m->logits[v] = s;
            if (s > mx) mx = s;
        }
        double sum = 0.0;
        for (int v = 0; v < VOCAB_SIZE; v++) sum += exp((double)(m->logits[v] - mx));
        double log_p = (double)(m->logits[tgt] - mx) - log(sum);
        total_bits += -log_p / log(2.0);

        if ((int)tgt == eos_id) {
            for (int k = 0; k < MAX_CTX; k++) ring[k] = (uint16_t)eos_id;
        } else {
            for (int k = ctx - 1; k > 0; k--) ring[k] = ring[k - 1];
            ring[0] = tgt;
        }
    }
    *out_ns = now_ns() - t0;
    return total_bits / (double)val_bytes;
}

static int lm_save_ckpt(const char *path, const NeuralLM *m) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t hdr[5] = { 0x4E4E434BU, (uint32_t)m->ctx, (uint32_t)m->emb, (uint32_t)m->h1, (uint32_t)m->h2 };
    size_t nE  = (size_t)VOCAB_SIZE * (size_t)m->emb;
    size_t nW1 = (size_t)m->h1 * (size_t)m->d_in;
    size_t nW2 = (size_t)m->h2 * (size_t)m->h1;
    size_t nW3 = (size_t)VOCAB_SIZE * (size_t)m->h2;
    if (fwrite(hdr, sizeof(uint32_t), 5, f) != 5 || fwrite(&m->step, sizeof(uint64_t), 1, f) != 1 ||
        fwrite(m->E, sizeof(float), nE, f) != nE || fwrite(m->W1, sizeof(float), nW1, f) != nW1 ||
        fwrite(m->b1, sizeof(float), (size_t)m->h1, f) != (size_t)m->h1 ||
        fwrite(m->W2, sizeof(float), nW2, f) != nW2 ||
        fwrite(m->b2, sizeof(float), (size_t)m->h2, f) != (size_t)m->h2 ||
        fwrite(m->W3, sizeof(float), nW3, f) != nW3 ||
        fwrite(m->b3, sizeof(float), VOCAB_SIZE, f) != VOCAB_SIZE ||
        fwrite(m->mE, sizeof(float), nE, f) != nE || fwrite(m->vE, sizeof(float), nE, f) != nE ||
        fwrite(m->mW1, sizeof(float), nW1, f) != nW1 || fwrite(m->vW1, sizeof(float), nW1, f) != nW1 ||
        fwrite(m->mb1, sizeof(float), (size_t)m->h1, f) != (size_t)m->h1 ||
        fwrite(m->vb1, sizeof(float), (size_t)m->h1, f) != (size_t)m->h1 ||
        fwrite(m->mW2, sizeof(float), nW2, f) != nW2 || fwrite(m->vW2, sizeof(float), nW2, f) != nW2 ||
        fwrite(m->mb2, sizeof(float), (size_t)m->h2, f) != (size_t)m->h2 ||
        fwrite(m->vb2, sizeof(float), (size_t)m->h2, f) != (size_t)m->h2 ||
        fwrite(m->mW3, sizeof(float), nW3, f) != nW3 || fwrite(m->vW3, sizeof(float), nW3, f) != nW3 ||
        fwrite(m->mb3, sizeof(float), VOCAB_SIZE, f) != VOCAB_SIZE ||
        fwrite(m->vb3, sizeof(float), VOCAB_SIZE, f) != VOCAB_SIZE) {
        fclose(f); return -1;
    }
    fclose(f);
    return 0;
}

static int lm_load_ckpt(const char *path, NeuralLM *m) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t hdr[5];
    if (fread(hdr, sizeof(uint32_t), 5, f) != 5 || hdr[0] != 0x4E4E434BU ||
        hdr[1] != (uint32_t)m->ctx || hdr[2] != (uint32_t)m->emb ||
        hdr[3] != (uint32_t)m->h1  || hdr[4] != (uint32_t)m->h2) {
        fclose(f); return -1;
    }
    size_t nE  = (size_t)VOCAB_SIZE * (size_t)m->emb;
    size_t nW1 = (size_t)m->h1 * (size_t)m->d_in;
    size_t nW2 = (size_t)m->h2 * (size_t)m->h1;
    size_t nW3 = (size_t)VOCAB_SIZE * (size_t)m->h2;
    if (fread(&m->step, sizeof(uint64_t), 1, f) != 1 ||
        fread(m->E, sizeof(float), nE, f) != nE || fread(m->W1, sizeof(float), nW1, f) != nW1 ||
        fread(m->b1, sizeof(float), (size_t)m->h1, f) != (size_t)m->h1 ||
        fread(m->W2, sizeof(float), nW2, f) != nW2 ||
        fread(m->b2, sizeof(float), (size_t)m->h2, f) != (size_t)m->h2 ||
        fread(m->W3, sizeof(float), nW3, f) != nW3 ||
        fread(m->b3, sizeof(float), VOCAB_SIZE, f) != VOCAB_SIZE ||
        fread(m->mE, sizeof(float), nE, f) != nE || fread(m->vE, sizeof(float), nE, f) != nE ||
        fread(m->mW1, sizeof(float), nW1, f) != nW1 || fread(m->vW1, sizeof(float), nW1, f) != nW1 ||
        fread(m->mb1, sizeof(float), (size_t)m->h1, f) != (size_t)m->h1 ||
        fread(m->vb1, sizeof(float), (size_t)m->h1, f) != (size_t)m->h1 ||
        fread(m->mW2, sizeof(float), nW2, f) != nW2 || fread(m->vW2, sizeof(float), nW2, f) != nW2 ||
        fread(m->mb2, sizeof(float), (size_t)m->h2, f) != (size_t)m->h2 ||
        fread(m->vb2, sizeof(float), (size_t)m->h2, f) != (size_t)m->h2 ||
        fread(m->mW3, sizeof(float), nW3, f) != nW3 || fread(m->vW3, sizeof(float), nW3, f) != nW3 ||
        fread(m->mb3, sizeof(float), VOCAB_SIZE, f) != VOCAB_SIZE ||
        fread(m->vb3, sizeof(float), VOCAB_SIZE, f) != VOCAB_SIZE) {
        fclose(f); return -1;
    }
    fclose(f);
    return 0;
}

int main(int argc, char **argv) {
    const char *arm = "baseline_lm_nn";
    const char *train_path = "../hd-tm/data/train_bpe512.u16";
    const char *val_path   = "../hd-tm/data/val_bpe512.u16";
    const char *load_ckpt  = NULL;
    const char *save_ckpt  = NULL;
    const char *tr_dom[3]  = {NULL, NULL, NULL};
    const char *va_dom[3]  = {NULL, NULL, NULL};
    uint64_t    vb_dom[3]  = {0ULL, 0ULL, 0ULL};
    int ctx = 4, emb = 64, h1 = 512, h2 = 384;
    int use_adam = 1, bs = 64, epochs = 2, eos_id = 2, stage_only = 0;
    float lr = 0.002f;
    size_t train_tokens = 600000, train_offset = 0;
    uint64_t val_bytes = 276519ULL;
    uint64_t seed = 42ULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--arm") == 0 && i + 1 < argc) arm = argv[++i];
        else if (strcmp(argv[i], "--train") == 0 && i + 1 < argc) train_path = argv[++i];
        else if (strcmp(argv[i], "--val") == 0 && i + 1 < argc) val_path = argv[++i];
        else if (strcmp(argv[i], "--load-ckpt") == 0 && i + 1 < argc) load_ckpt = argv[++i];
        else if (strcmp(argv[i], "--save-ckpt") == 0 && i + 1 < argc) save_ckpt = argv[++i];
        else if (strcmp(argv[i], "--stage-only") == 0 && i + 1 < argc) stage_only = atoi(argv[++i]);
        else if (strcmp(argv[i], "--train-a") == 0 && i + 1 < argc) tr_dom[0] = argv[++i];
        else if (strcmp(argv[i], "--train-b") == 0 && i + 1 < argc) tr_dom[1] = argv[++i];
        else if (strcmp(argv[i], "--train-c") == 0 && i + 1 < argc) tr_dom[2] = argv[++i];
        else if (strcmp(argv[i], "--val-a") == 0 && i + 1 < argc) va_dom[0] = argv[++i];
        else if (strcmp(argv[i], "--val-b") == 0 && i + 1 < argc) va_dom[1] = argv[++i];
        else if (strcmp(argv[i], "--val-c") == 0 && i + 1 < argc) va_dom[2] = argv[++i];
        else if (strcmp(argv[i], "--vbytes-a") == 0 && i + 1 < argc) vb_dom[0] = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--vbytes-b") == 0 && i + 1 < argc) vb_dom[1] = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--vbytes-c") == 0 && i + 1 < argc) vb_dom[2] = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (strcmp(argv[i], "--emb") == 0 && i + 1 < argc) emb = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h1") == 0 && i + 1 < argc) h1 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h2") == 0 && i + 1 < argc) h2 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--opt") == 0 && i + 1 < argc) use_adam = (strcmp(argv[++i], "adam") == 0);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--bs") == 0 && i + 1 < argc) bs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) epochs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--train-tokens") == 0 && i + 1 < argc) train_tokens = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--train-offset") == 0 && i + 1 < argc) train_offset = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--val-bytes") == 0 && i + 1 < argc) val_bytes = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }
    if (ctx < 1 || ctx > MAX_CTX) { fprintf(stderr, "ctx must be 1..%d\n", MAX_CTX); return 1; }
    if (bs < 1 || bs > MAX_BS)    { fprintf(stderr, "bs must be 1..%d\n", MAX_BS); return 1; }

    NeuralLM lm;
    lm_init(&lm, ctx, emb, h1, h2, use_adam, lr, seed);
    if (load_ckpt != NULL && lm_load_ckpt(load_ckpt, &lm) != 0) {
        fprintf(stderr, "ERROR: failed to load %s\n", load_ckpt);
        lm_free(&lm); return 1;
    }

    if (tr_dom[0] && tr_dom[1] && tr_dom[2] && va_dom[0] && va_dom[1] && va_dom[2]) {
        uint16_t *tr_t[3], *va_t[3];
        size_t n_tr_d[3], n_va_d[3];
        for (int k = 0; k < 3; k++) {
            tr_t[k] = load_u16_tokens(tr_dom[k], train_tokens, &n_tr_d[k]);
            va_t[k] = load_u16_tokens(va_dom[k], 0, &n_va_d[k]);
            if (!tr_t[k] || !va_t[k]) return 1;
        }
        double bpb_mat[3][3];
        memset(bpb_mat, 0, sizeof(bpb_mat));
        uint64_t eval_ns = 0ULL;
        uint64_t t0 = now_ns();
        int st_lo = (stage_only >= 1 && stage_only <= 3) ? (stage_only - 1) : 0;
        int st_hi = (stage_only >= 1 && stage_only <= 3) ? (stage_only - 1) : 2;
        for (int stage = st_lo; stage <= st_hi; stage++) {
            for (int ep = 1; ep <= epochs; ep++) {
                float ep_lr = lr / (float)(1 << (ep > 2 ? (ep - 2) : 0));
                lm_train_epoch(&lm, tr_t[stage], n_tr_d[stage], eos_id, bs, ep_lr);
            }
            for (int d = 0; d < 3; d++) {
                uint64_t ns = 0ULL;
                bpb_mat[stage][d] = lm_eval_stream(&lm, va_t[d], n_va_d[d], vb_dom[d], eos_id, &ns);
                if (d == 0) eval_ns = ns;
            }
            fprintf(stderr, "[%s stage %d] A=%.4f B=%.4f C=%.4f\n",
                    arm, stage + 1, bpb_mat[stage][0], bpb_mat[stage][1], bpb_mat[stage][2]);
        }
        uint64_t train_ms = (now_ns() - t0) / 1000000ULL;
        if (save_ckpt != NULL && lm_save_ckpt(save_ckpt, &lm) != 0) {
            fprintf(stderr, "ERROR: save_ckpt failed\n"); return 1;
        }
        printf("ARM=%s\n", arm);
        printf("OPT=%s\n", use_adam ? "adam" : "sgd");
        printf("CTX=%d\n", ctx);
        printf("STAGE_ONLY=%d\n", stage_only);
        printf("MODEL_BYTES=%zu\n", lm_param_bytes(&lm));
        if (stage_only >= 1 && stage_only <= 3) {
            int s = stage_only - 1;
            printf("STAGE_A=%.6f\n", bpb_mat[s][0]);
            printf("STAGE_B=%.6f\n", bpb_mat[s][1]);
            printf("STAGE_C=%.6f\n", bpb_mat[s][2]);
        } else {
            printf("A_AFTER_A=%.6f\n", bpb_mat[0][0]);
            printf("A_AFTER_B=%.6f\n", bpb_mat[1][0]);
            printf("B_AFTER_B=%.6f\n", bpb_mat[1][1]);
            printf("A_AFTER_C=%.6f\n", bpb_mat[2][0]);
            printf("B_AFTER_C=%.6f\n", bpb_mat[2][1]);
            printf("C_AFTER_C=%.6f\n", bpb_mat[2][2]);
            printf("AVG_FINAL=%.6f\n", (bpb_mat[2][0] + bpb_mat[2][1] + bpb_mat[2][2]) / 3.0);
            printf("FORGET_A=%.6f\n",  bpb_mat[2][0] - bpb_mat[0][0]);
        }
        printf("DECODE_NS=%llu\n", (unsigned long long)eval_ns);
        printf("VAL_PRED_TOKENS=%zu\n", n_va_d[0] - 1);
        printf("US_PER_TOK=%.3f\n", (double)eval_ns / (1000.0 * (double)(n_va_d[0] - 1)));
        printf("TRAIN_MS=%llu\n", (unsigned long long)train_ms);
        for (int k = 0; k < 3; k++) { free(tr_t[k]); free(va_t[k]); }
        lm_free(&lm);
        return 0;
    }

    size_t n_tr_all = 0, n_val = 0;
    uint16_t *tr_buf = NULL;
    const uint16_t *tr_toks = NULL;
    size_t n_tr = 0;
    if (epochs > 0) {
        tr_buf = load_u16_tokens(train_path, train_offset + train_tokens, &n_tr_all);
        if (!tr_buf || n_tr_all <= train_offset + 1) return 1;
        tr_toks = tr_buf + train_offset;
        n_tr = n_tr_all - train_offset;
        if (train_tokens > 0 && n_tr > train_tokens) n_tr = train_tokens;
    }
    uint16_t *val_toks = load_u16_tokens(val_path, 0, &n_val);
    if (!val_toks) return 1;

    uint64_t t0 = now_ns();
    double val_bpb = 0.0;
    uint64_t eval_ns = 0ULL;
    for (int ep = 1; ep <= epochs; ep++) {
        float ep_lr = lr / (float)(1 << (ep > 2 ? (ep - 2) : 0));
        lm_train_epoch(&lm, tr_toks, n_tr, eos_id, bs, ep_lr);
        val_bpb = lm_eval_stream(&lm, val_toks, n_val, val_bytes, eos_id, &eval_ns);
        fprintf(stderr, "[%s ep %d/%d] val_bpb=%.4f us/tok=%.2f\n",
                arm, ep, epochs, val_bpb, (double)eval_ns / (1000.0 * (double)(n_val - 1)));
    }
    if (epochs == 0) {
        val_bpb = lm_eval_stream(&lm, val_toks, n_val, val_bytes, eos_id, &eval_ns);
    }
    uint64_t train_ms = (now_ns() - t0) / 1000000ULL;
    if (save_ckpt != NULL && lm_save_ckpt(save_ckpt, &lm) != 0) {
        fprintf(stderr, "ERROR: save_ckpt failed\n"); return 1;
    }

    printf("ARM=%s\n", arm);
    printf("OPT=%s\n", use_adam ? "adam" : "sgd");
    printf("CTX=%d\n", ctx);
    printf("MODEL_BYTES=%zu\n", lm_param_bytes(&lm));
    printf("VAL_BPB=%.6f\n", val_bpb);
    printf("VAL_PRED_TOKENS=%zu\n", n_val - 1);
    printf("DECODE_NS=%llu\n", (unsigned long long)eval_ns);
    printf("US_PER_TOK=%.3f\n", (double)eval_ns / (1000.0 * (double)(n_val - 1)));
    printf("TRAIN_MS=%llu\n", (unsigned long long)train_ms);

    lm_free(&lm);
    free(tr_buf);
    free(val_toks);
    return 0;
}
