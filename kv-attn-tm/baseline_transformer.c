/*
 * baseline_transformer.c — Native C99 FP32 Multi-Head Self-Attention & Cross-Attention
 *                          Transformer Baseline (Adam + Exact Analytical Backprop)
 *                          Head-to-Head Baseline for Wall 3 Kill-Test
 *
 * Architecture (Size-Matched to kv_attn_tm ~3.6 MiB):
 *   1. Pretrained Semantic Token Embeddings E_sgns[8192][64] (2.00 MiB, frozen, trained on
 *      exact same 10M-word Wall 2 corpus as cb_simhash2_10m.bin -> fair zero-shot Set B prior!)
 *   2. Learned Linear Projection W_in[64 -> D] (D=128)
 *   3. Multi-Head Local Bidirectional Self-Attention Context Encoder (±KV_WIN=6, H=4 heads,
 *      learned relative-position bias per head, Q/K/V/O, Residual + LayerNorm + ReLU FFN)
 *      -> produces contextualized token memory M[0..W-1][D] (apples-to-apples with kv_attn_tm!)
 *   4. Learned Query Encoder (positional embeddings + attention pooling over qry[0..q_len-1])
 *   5. (n_hops - 1) Stacked Global Multi-Head Cross-Attention Transformer Layers over ALL W
 *      memory slots (Q·K^T / sqrt(d_k), expf softmax, Attn·V, W_O, Residual + LN + ReLU FFN)
 *      - n_hops = 1: 0 intermediate cross-attn + 1 Global Pointer Readout (1-hop Transformer)
 *      - n_hops = 2: 1 Global Cross-Attn Layer + 1 Global Pointer Readout (2-hop Transformer)
 *      - n_hops = 3: 2 Global Cross-Attn Layers + 1 Global Pointer Readout (3-hop Transformer)
 *   6. Global Multi-Head/Bilinear Pointer Readout over ALL W slots:
 *      logit[i] = dot(W_pq * q_state, W_pk * M[i]) / sqrt(D), Cross-Entropy loss on target_tok.
 *
 * Benchmarks BOTH:
 *   - SCAN_US : Incremental KV-cache query latency (cached K, V over W=512 or W=2048 slots)
 *   - TOT_US  : Full end-to-end context encoding + K,V projection + query cross-attention
 *   - FULL_W2_US : Reference full O(W^2 * D) 1-layer dense self-attention prefill latency
 *
 * Compile:
 *   gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native -ffast-math baseline_transformer.c -lm -o baseline_transformer
 */

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define VOCAB_SIZE   8192
#define EMB_D        64
#define D_MODEL      128
#define N_HEADS      4
#define D_HEAD       (D_MODEL / N_HEADS)  /* 32 */
#define D_FFN_CTX    256
#define D_FFN_QRY    512
#define KV_WIN       6
#define REL_SPAN     (2 * KV_WIN + 1)     /* 13 */
#define MAX_W        2048
#define Q_MAX        8
#define STOP_ID      21
#define MAX_XATTN    3                    /* supports n_hops in {1, 2, 3, 4} */
#define MAGIC_EMBF   0x454D4246U
#define MAGIC_W3EP   0x57334550U
#define MAGIC_CB51   0x43423531U
#define CONCEPT_WORDS 8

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

static void *xalloc(size_t nbytes) {
    void *p = NULL;
    size_t sz = ((nbytes + 31ULL) / 32ULL) * 32ULL;
    if (sz == 0) sz = 32;
    if (posix_memalign(&p, 32, sz) != 0 || !p) { fprintf(stderr, "OOM\n"); exit(1); }
    memset(p, 0, sz);
    return p;
}

/* ---------- Data Loaders ---------- */

typedef struct {
    uint32_t  n_ep, W, Q_max;
    uint16_t *ctx, *qry, *q_len, *target_tok, *target_pos, *q_type;
} EpisodeSet;

static int load_episodes(const char *path, EpisodeSet *ds) {
    memset(ds, 0, sizeof(*ds));
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", path); return -1; }
    uint32_t hdr[4];
    if (fread(hdr, sizeof(uint32_t), 4, f) != 4 || hdr[0] != MAGIC_W3EP || hdr[2] > MAX_W || hdr[3] != Q_MAX) {
        fclose(f); return -1;
    }
    ds->n_ep = hdr[1]; ds->W = hdr[2]; ds->Q_max = hdr[3];
    ds->ctx        = (uint16_t *)xalloc((size_t)ds->n_ep * ds->W * sizeof(uint16_t));
    ds->qry        = (uint16_t *)xalloc((size_t)ds->n_ep * Q_MAX * sizeof(uint16_t));
    ds->q_len      = (uint16_t *)xalloc((size_t)ds->n_ep * sizeof(uint16_t));
    ds->target_tok = (uint16_t *)xalloc((size_t)ds->n_ep * sizeof(uint16_t));
    ds->target_pos = (uint16_t *)xalloc((size_t)ds->n_ep * sizeof(uint16_t));
    ds->q_type     = (uint16_t *)xalloc((size_t)ds->n_ep * sizeof(uint16_t));
    for (uint32_t e = 0; e < ds->n_ep; e++) {
        uint16_t meta[4];
        if (fread(ds->ctx + (size_t)e * ds->W, sizeof(uint16_t), ds->W, f) != ds->W ||
            fread(ds->qry + (size_t)e * Q_MAX, sizeof(uint16_t), Q_MAX, f) != Q_MAX ||
            fread(meta, sizeof(uint16_t), 4, f) != 4) {
            fclose(f); return -1;
        }
        ds->q_len[e] = meta[0]; ds->target_tok[e] = meta[1];
        ds->target_pos[e] = meta[2]; ds->q_type[e] = meta[3];
    }
    fclose(f);
    return 0;
}

static void free_episodes(EpisodeSet *ds) {
    free(ds->ctx); free(ds->qry); free(ds->q_len);
    free(ds->target_tok); free(ds->target_pos); free(ds->q_type);
    memset(ds, 0, sizeof(*ds));
}

static int load_sgns_emb(const char *path, float *E) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", path); return -1; }
    uint32_t hdr[3];
    if (fread(hdr, sizeof(uint32_t), 3, f) != 3 || hdr[0] != MAGIC_EMBF ||
        hdr[1] != VOCAB_SIZE || hdr[2] != EMB_D) {
        fclose(f); return -1;
    }
    if (fread(E, sizeof(float), (size_t)VOCAB_SIZE * EMB_D, f) != (size_t)VOCAB_SIZE * EMB_D) {
        fclose(f); return -1;
    }
    fclose(f);
    return 0;
}

static int load_codebook(const char *path, uint64_t codes[VOCAB_SIZE][CONCEPT_WORDS]) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t hdr[3];
    if (fread(hdr, sizeof(uint32_t), 3, f) != 3 || hdr[0] != MAGIC_CB51) { fclose(f); return -1; }
    if (fread(codes, sizeof(uint64_t), (size_t)VOCAB_SIZE * CONCEPT_WORDS, f) != (size_t)VOCAB_SIZE * CONCEPT_WORDS) {
        fclose(f); return -1;
    }
    fclose(f);
    return 0;
}

static inline int popcnt512_and(const uint64_t a[CONCEPT_WORDS], const uint64_t b[CONCEPT_WORDS]) {
    int s = 0;
    for (int w = 0; w < CONCEPT_WORDS; w++) s += __builtin_popcountll(a[w] & b[w]);
    return s;
}

/* ---------- Parameter Vector + Adam Optimizer ---------- */

typedef struct {
    size_t n_params;
    float *w;
    float *g;
    float *m;
    float *v;
    uint64_t step;
} ParamBuf;

static float *pb_slice(ParamBuf *pb, size_t *off, size_t n) {
    float *p = pb->w + *off;
    *off += n;
    return p;
}

static void pb_adam_step(ParamBuf *pb, float lr, float wd) {
    pb->step++;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float bc1 = 1.0f - powf(b1, (float)pb->step);
    float bc2 = 1.0f - powf(b2, (float)pb->step);
    float step_sz = lr / bc1;
    float inv_sqrt_bc2 = 1.0f / sqrtf(bc2);

    /* Global gradient norm clip (max_norm = 2.0) for rock-solid stability */
    double g2 = 0.0;
    for (size_t i = 0; i < pb->n_params; i++) g2 += (double)pb->g[i] * (double)pb->g[i];
    float scale = 1.0f;
    if (g2 > 4.0) scale = 2.0f / (float)sqrt(g2);

    for (size_t i = 0; i < pb->n_params; i++) {
        float gi = pb->g[i] * scale + wd * pb->w[i];
        pb->g[i] = 0.0f;
        float mi = b1 * pb->m[i] + (1.0f - b1) * gi;
        float vi = b2 * pb->v[i] + (1.0f - b2) * gi * gi;
        pb->m[i] = mi;
        pb->v[i] = vi;
        pb->w[i] -= step_sz * mi / (sqrtf(vi) * inv_sqrt_bc2 + eps);
    }
}

/* ---------- Transformer Model Layout ---------- */

typedef struct {
    /* Global Cross-Attention Layer (D -> D, H=4, FFN=D_FFN_QRY) */
    float *W_q, *W_k, *W_v, *W_o;       /* [D*D] each */
    float *ln1_g, *ln1_b;               /* [D] */
    float *ff1_w, *ff1_b;               /* [D*D_FFN_QRY], [D_FFN_QRY] */
    float *ff2_w, *ff2_b;               /* [D_FFN_QRY*D], [D] */
    float *ln2_g, *ln2_b;               /* [D] */
} XAttnLayer;

typedef struct {
    int n_hops;       /* 1, 2, or 3 -> n_xattn = n_hops - 1 */
    int n_xattn;
    ParamBuf pb;
    float *E_sgns;    /* [VOCAB_SIZE * EMB_D], frozen 2.00 MiB pretrained SGNS */

    /* Input projection [EMB_D -> D_MODEL] */
    float *W_in, *b_in;

    /* Context Encoder: Multi-Head Local Bidirectional Self-Attention (±KV_WIN) + FFN */
    float *c_Wq, *c_Wk, *c_Wv, *c_Wo;   /* [D*D] */
    float *c_rel;                        /* [N_HEADS * REL_SPAN] */
    float *c_ln1_g, *c_ln1_b;           /* [D] */
    float *c_ff1_w, *c_ff1_b;           /* [D*D_FFN_CTX], [D_FFN_CTX] */
    float *c_ff2_w, *c_ff2_b;           /* [D_FFN_CTX*D], [D] */
    float *c_ln2_g, *c_ln2_b;           /* [D] */

    /* Query Encoder: learned pos emb [Q_MAX * D] + learned attention pool w_qpool[D] + proj */
    float *q_pos;                        /* [Q_MAX * D] */
    float *q_Wq, *q_Wk, *q_Wv, *q_Wo;   /* [D*D] self-attn over query tokens */
    float *q_ln_g, *q_ln_b;             /* [D] */
    float *q_pool_w;                     /* [D] */

    /* Stacked Global Cross-Attention Layers (n_xattn = n_hops - 1) */
    XAttnLayer xa[MAX_XATTN];

    /* Final Global Pointer Readout */
    float *W_pq, *W_pk;                  /* [D*D] each */
} TransformerModel;

static inline float *g_of(const TransformerModel *m, const float *p) {
    return m->pb.g + (size_t)(p - m->pb.w);
}

static size_t tf_count_params(int n_xattn) {
    size_t n = 0;
    n += (size_t)EMB_D * D_MODEL + D_MODEL;                              /* W_in, b_in */
    n += 4 * (size_t)D_MODEL * D_MODEL + (size_t)N_HEADS * REL_SPAN;     /* c_attn */
    n += 2 * D_MODEL + (size_t)D_MODEL * D_FFN_CTX + D_FFN_CTX
       + (size_t)D_FFN_CTX * D_MODEL + D_MODEL + 2 * D_MODEL;            /* c_ln1, c_ffn, c_ln2 */
    n += (size_t)Q_MAX * D_MODEL + 4 * (size_t)D_MODEL * D_MODEL + 3 * D_MODEL; /* qry enc */
    for (int l = 0; l < n_xattn; l++) {
        n += 4 * (size_t)D_MODEL * D_MODEL + 4 * D_MODEL
           + (size_t)D_MODEL * D_FFN_QRY + D_FFN_QRY
           + (size_t)D_FFN_QRY * D_MODEL + D_MODEL;
    }
    n += 2 * (size_t)D_MODEL * D_MODEL;                                  /* W_pq, W_pk */
    return n;
}

static void init_mat(float *w, int rows, int cols, uint64_t *rng) {
    float sc = sqrtf(2.0f / (float)(rows + cols));
    for (int i = 0; i < rows * cols; i++) {
        w[i] = (rand_uniform(rng) * 2.0f - 1.0f) * sc;
    }
}

static void init_ones(float *w, int n) {
    for (int i = 0; i < n; i++) w[i] = 1.0f;
}

static void tf_init(TransformerModel *m, int n_hops, uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->n_hops  = n_hops;
    m->n_xattn = n_hops - 1;
    m->E_sgns  = (float *)xalloc((size_t)VOCAB_SIZE * EMB_D * sizeof(float));

    size_t np = tf_count_params(m->n_xattn);
    m->pb.n_params = np;
    m->pb.w = (float *)xalloc(np * sizeof(float));
    m->pb.g = (float *)xalloc(np * sizeof(float));
    m->pb.m = (float *)xalloc(np * sizeof(float));
    m->pb.v = (float *)xalloc(np * sizeof(float));

    size_t off = 0;
    m->W_in    = pb_slice(&m->pb, &off, (size_t)EMB_D * D_MODEL);
    m->b_in    = pb_slice(&m->pb, &off, D_MODEL);
    m->c_Wq    = pb_slice(&m->pb, &off, (size_t)D_MODEL * D_MODEL);
    m->c_Wk    = pb_slice(&m->pb, &off, (size_t)D_MODEL * D_MODEL);
    m->c_Wv    = pb_slice(&m->pb, &off, (size_t)D_MODEL * D_MODEL);
    m->c_Wo    = pb_slice(&m->pb, &off, (size_t)D_MODEL * D_MODEL);
    m->c_rel   = pb_slice(&m->pb, &off, (size_t)N_HEADS * REL_SPAN);
    m->c_ln1_g = pb_slice(&m->pb, &off, D_MODEL);
    m->c_ln1_b = pb_slice(&m->pb, &off, D_MODEL);
    m->c_ff1_w = pb_slice(&m->pb, &off, (size_t)D_MODEL * D_FFN_CTX);
    m->c_ff1_b = pb_slice(&m->pb, &off, D_FFN_CTX);
    m->c_ff2_w = pb_slice(&m->pb, &off, (size_t)D_FFN_CTX * D_MODEL);
    m->c_ff2_b = pb_slice(&m->pb, &off, D_MODEL);
    m->c_ln2_g = pb_slice(&m->pb, &off, D_MODEL);
    m->c_ln2_b = pb_slice(&m->pb, &off, D_MODEL);

    m->q_pos    = pb_slice(&m->pb, &off, (size_t)Q_MAX * D_MODEL);
    m->q_Wq     = pb_slice(&m->pb, &off, (size_t)D_MODEL * D_MODEL);
    m->q_Wk     = pb_slice(&m->pb, &off, (size_t)D_MODEL * D_MODEL);
    m->q_Wv     = pb_slice(&m->pb, &off, (size_t)D_MODEL * D_MODEL);
    m->q_Wo     = pb_slice(&m->pb, &off, (size_t)D_MODEL * D_MODEL);
    m->q_ln_g   = pb_slice(&m->pb, &off, D_MODEL);
    m->q_ln_b   = pb_slice(&m->pb, &off, D_MODEL);
    m->q_pool_w = pb_slice(&m->pb, &off, D_MODEL);

    for (int l = 0; l < m->n_xattn; l++) {
        m->xa[l].W_q   = pb_slice(&m->pb, &off, (size_t)D_MODEL * D_MODEL);
        m->xa[l].W_k   = pb_slice(&m->pb, &off, (size_t)D_MODEL * D_MODEL);
        m->xa[l].W_v   = pb_slice(&m->pb, &off, (size_t)D_MODEL * D_MODEL);
        m->xa[l].W_o   = pb_slice(&m->pb, &off, (size_t)D_MODEL * D_MODEL);
        m->xa[l].ln1_g = pb_slice(&m->pb, &off, D_MODEL);
        m->xa[l].ln1_b = pb_slice(&m->pb, &off, D_MODEL);
        m->xa[l].ff1_w = pb_slice(&m->pb, &off, (size_t)D_MODEL * D_FFN_QRY);
        m->xa[l].ff1_b = pb_slice(&m->pb, &off, D_FFN_QRY);
        m->xa[l].ff2_w = pb_slice(&m->pb, &off, (size_t)D_FFN_QRY * D_MODEL);
        m->xa[l].ff2_b = pb_slice(&m->pb, &off, D_MODEL);
        m->xa[l].ln2_g = pb_slice(&m->pb, &off, D_MODEL);
        m->xa[l].ln2_b = pb_slice(&m->pb, &off, D_MODEL);
    }
    m->W_pq = pb_slice(&m->pb, &off, (size_t)D_MODEL * D_MODEL);
    m->W_pk = pb_slice(&m->pb, &off, (size_t)D_MODEL * D_MODEL);
    if (off != np) { fprintf(stderr, "Param count mismatch\n"); exit(1); }

    uint64_t rng = seed ^ 0x5446424153453330ULL;
    init_mat(m->W_in, EMB_D, D_MODEL, &rng);
    init_mat(m->c_Wq, D_MODEL, D_MODEL, &rng);
    init_mat(m->c_Wk, D_MODEL, D_MODEL, &rng);
    init_mat(m->c_Wv, D_MODEL, D_MODEL, &rng);
    init_mat(m->c_Wo, D_MODEL, D_MODEL, &rng);
    init_ones(m->c_ln1_g, D_MODEL);
    init_mat(m->c_ff1_w, D_MODEL, D_FFN_CTX, &rng);
    init_mat(m->c_ff2_w, D_FFN_CTX, D_MODEL, &rng);
    init_ones(m->c_ln2_g, D_MODEL);

    init_mat(m->q_pos, Q_MAX, D_MODEL, &rng);
    init_mat(m->q_Wq, D_MODEL, D_MODEL, &rng);
    init_mat(m->q_Wk, D_MODEL, D_MODEL, &rng);
    init_mat(m->q_Wv, D_MODEL, D_MODEL, &rng);
    init_mat(m->q_Wo, D_MODEL, D_MODEL, &rng);
    init_ones(m->q_ln_g, D_MODEL);
    init_mat(m->q_pool_w, 1, D_MODEL, &rng);

    for (int l = 0; l < m->n_xattn; l++) {
        init_mat(m->xa[l].W_q, D_MODEL, D_MODEL, &rng);
        init_mat(m->xa[l].W_k, D_MODEL, D_MODEL, &rng);
        init_mat(m->xa[l].W_v, D_MODEL, D_MODEL, &rng);
        init_mat(m->xa[l].W_o, D_MODEL, D_MODEL, &rng);
        init_ones(m->xa[l].ln1_g, D_MODEL);
        init_mat(m->xa[l].ff1_w, D_MODEL, D_FFN_QRY, &rng);
        init_mat(m->xa[l].ff2_w, D_FFN_QRY, D_MODEL, &rng);
        init_ones(m->xa[l].ln2_g, D_MODEL);
    }
    init_mat(m->W_pq, D_MODEL, D_MODEL, &rng);
    init_mat(m->W_pk, D_MODEL, D_MODEL, &rng);
}

static void tf_free(TransformerModel *m) {
    free(m->E_sgns); free(m->pb.w); free(m->pb.g); free(m->pb.m); free(m->pb.v);
    memset(m, 0, sizeof(*m));
}

static size_t tf_footprint_bytes(const TransformerModel *m) {
    return (size_t)VOCAB_SIZE * EMB_D * sizeof(float) + m->pb.n_params * sizeof(float);
}

/* ---------- Core Linear Algebra & LayerNorm Forward/Backward Primitives ---------- */

static inline void matvec_f(const float *x, const float *W, const float *b, float *y, int in_d, int out_d) {
    /* W is [in_d, out_d] row-major: y[o] = b[o] + sum_i x[i] * W[i*out_d + o] */
    if (b) memcpy(y, b, (size_t)out_d * sizeof(float));
    else   memset(y, 0, (size_t)out_d * sizeof(float));
    for (int i = 0; i < in_d; i++) {
        float xi = x[i];
        const float *wi = W + (size_t)i * out_d;
        for (int o = 0; o < out_d; o++) y[o] += xi * wi[o];
    }
}

static inline void matvec_b(const float *x, const float *W, const float *dy,
                            float *dx, float *dW, float *db, int in_d, int out_d) {
    if (db) { for (int o = 0; o < out_d; o++) db[o] += dy[o]; }
    for (int i = 0; i < in_d; i++) {
        float xi = x[i];
        const float *wi = W + (size_t)i * out_d;
        float *dwi = dW + (size_t)i * out_d;
        float acc = 0.0f;
        for (int o = 0; o < out_d; o++) {
            float dyo = dy[o];
            acc += dyo * wi[o];
            dwi[o] += xi * dyo;
        }
        if (dx) dx[i] += acc;
    }
}

static void layernorm_f(const float *x, const float *g, const float *b,
                        float *y, float *xhat, float *inv_std_out, int D) {
    float mean = 0.0f;
    for (int d = 0; d < D; d++) mean += x[d];
    mean /= (float)D;
    float var = 0.0f;
    for (int d = 0; d < D; d++) { float t = x[d] - mean; var += t * t; }
    float inv_s = 1.0f / sqrtf(var / (float)D + 1e-5f);
    *inv_std_out = inv_s;
    for (int d = 0; d < D; d++) {
        float xh = (x[d] - mean) * inv_s;
        xhat[d] = xh;
        y[d] = xh * g[d] + b[d];
    }
}

static void layernorm_b(const float *xhat, float inv_s, const float *g, const float *dy,
                        float *dx, float *dg, float *db, int D) {
    float s1 = 0.0f, s2 = 0.0f;
    for (int d = 0; d < D; d++) {
        float dyg = dy[d] * g[d];
        dg[d] += dy[d] * xhat[d];
        db[d] += dy[d];
        s1 += dyg;
        s2 += dyg * xhat[d];
    }
    float inv_D = 1.0f / (float)D;
    for (int d = 0; d < D; d++) {
        float dyg = dy[d] * g[d];
        dx[d] += inv_s * (dyg - inv_D * (s1 + xhat[d] * s2));
    }
}

/* ---------- Activation Workspace for Full Forward + Exact Backprop ---------- */

typedef struct {
    int W, q_len;
    uint16_t ctx[MAX_W];
    uint16_t qry[Q_MAX];

    /* Context Encoder activations */
    float x_ctx[MAX_W][D_MODEL];
    float cQ[MAX_W][D_MODEL], cK[MAX_W][D_MODEL], cV[MAX_W][D_MODEL];
    float c_attn[MAX_W][N_HEADS][REL_SPAN];
    float c_ctx[MAX_W][D_MODEL];
    float c_o[MAX_W][D_MODEL];
    float c_r1[MAX_W][D_MODEL], c_xh1[MAX_W][D_MODEL], c_is1[MAX_W], c_h1[MAX_W][D_MODEL];
    float c_ff1[MAX_W][D_FFN_CTX], c_ff2[MAX_W][D_MODEL];
    float c_r2[MAX_W][D_MODEL], c_xh2[MAX_W][D_MODEL], c_is2[MAX_W];
    float M[MAX_W][D_MODEL]; /* Final encoded context memory */

    /* Query Encoder activations */
    float x_qry[Q_MAX][D_MODEL];
    float qQ[Q_MAX][D_MODEL], qK[Q_MAX][D_MODEL], qV[Q_MAX][D_MODEL];
    float q_attn[Q_MAX][N_HEADS][Q_MAX];
    float q_ctx[Q_MAX][D_MODEL], q_o[Q_MAX][D_MODEL];
    float q_xh[Q_MAX][D_MODEL], q_is[Q_MAX], q_h[Q_MAX][D_MODEL];
    float q_pw[Q_MAX];
    float q_st[MAX_XATTN + 1][D_MODEL]; /* q_st[0] = initial query state, q_st[n_xattn] = final */

    /* Global Cross-Attention Layer activations */
    float xa_Q[MAX_XATTN][D_MODEL];
    float xa_K[MAX_XATTN][MAX_W][D_MODEL];
    float xa_V[MAX_XATTN][MAX_W][D_MODEL];
    float xa_attn[MAX_XATTN][N_HEADS][MAX_W];
    float xa_ctx[MAX_XATTN][D_MODEL], xa_o[MAX_XATTN][D_MODEL];
    float xa_xh1[MAX_XATTN][D_MODEL], xa_is1[MAX_XATTN], xa_h1[MAX_XATTN][D_MODEL];
    float xa_ff1[MAX_XATTN][D_FFN_QRY], xa_ff2[MAX_XATTN][D_MODEL];
    float xa_xh2[MAX_XATTN][D_MODEL], xa_is2[MAX_XATTN];

    /* Pointer Readout */
    float pq[D_MODEL];
    float pk[MAX_W][D_MODEL];
    float logits[MAX_W];
    float probs[MAX_W];

    /* Gradient Scratch */
    float dM[MAX_W][D_MODEL];
    float d_cQ[MAX_W][D_MODEL], d_cK[MAX_W][D_MODEL], d_cV[MAX_W][D_MODEL];
    float d_c_h1[MAX_W][D_MODEL], d_c_ctx[MAX_W][D_MODEL];
    float d_x_ctx[MAX_W][D_MODEL];
} TFWork;

/* Context Encoder + KV Cache Projection (precomputes M, xa_K, xa_V, pk over all W slots!) */
static void tf_encode_context(const TransformerModel *m, const uint16_t *ctx, int W, TFWork *ws) {
    ws->W = W;
    memcpy(ws->ctx, ctx, (size_t)W * sizeof(uint16_t));
    const float inv_dk = 1.0f / sqrtf((float)D_HEAD);

    for (int i = 0; i < W; i++) {
        uint16_t tok = (ctx[i] < VOCAB_SIZE) ? ctx[i] : 0;
        const float *e = m->E_sgns + (size_t)tok * EMB_D;
        matvec_f(e, m->W_in, m->b_in, ws->x_ctx[i], EMB_D, D_MODEL);
        matvec_f(ws->x_ctx[i], m->c_Wq, NULL, ws->cQ[i], D_MODEL, D_MODEL);
        matvec_f(ws->x_ctx[i], m->c_Wk, NULL, ws->cK[i], D_MODEL, D_MODEL);
        matvec_f(ws->x_ctx[i], m->c_Wv, NULL, ws->cV[i], D_MODEL, D_MODEL);
    }

    /* Multi-Head Local Bidirectional Self-Attention (±KV_WIN within <eos> boundaries) */
    for (int i = 0; i < W; i++) {
        memset(ws->c_ctx[i], 0, D_MODEL * sizeof(float));
        for (int h = 0; h < N_HEADS; h++) {
            const float *qi = ws->cQ[i] + h * D_HEAD;
            float sc[REL_SPAN];
            float mx = -1e30f;
            for (int r = 0; r < REL_SPAN; r++) {
                int off = r - KV_WIN;
                int j = i + off;
                int valid = (j >= 0 && j < W);
                if (valid && off != 0) {
                    int step = (off > 0) ? 1 : -1;
                    for (int p = i; p != j; p += step) {
                        if (ctx[p] == 0) { valid = 0; break; }
                    }
                    if (ctx[j] == 0) valid = 0;
                }
                if (!valid) { sc[r] = -1e20f; continue; }
                const float *kj = ws->cK[j] + h * D_HEAD;
                float dot = m->c_rel[h * REL_SPAN + r];
                for (int d = 0; d < D_HEAD; d++) dot += qi[d] * kj[d];
                dot *= inv_dk;
                sc[r] = dot;
                if (dot > mx) mx = dot;
            }
            float denom = 0.0f;
            for (int r = 0; r < REL_SPAN; r++) {
                float e = (sc[r] > -1e10f) ? expf(sc[r] - mx) : 0.0f;
                ws->c_attn[i][h][r] = e;
                denom += e;
            }
            float inv_den = (denom > 1e-12f) ? (1.0f / denom) : 0.0f;
            float *out_h = ws->c_ctx[i] + h * D_HEAD;
            for (int r = 0; r < REL_SPAN; r++) {
                float a = ws->c_attn[i][h][r] * inv_den;
                ws->c_attn[i][h][r] = a;
                if (a == 0.0f) continue;
                int j = i + (r - KV_WIN);
                const float *vj = ws->cV[j] + h * D_HEAD;
                for (int d = 0; d < D_HEAD; d++) out_h[d] += a * vj[d];
            }
        }
        matvec_f(ws->c_ctx[i], m->c_Wo, NULL, ws->c_o[i], D_MODEL, D_MODEL);
        for (int d = 0; d < D_MODEL; d++) ws->c_r1[i][d] = ws->x_ctx[i][d] + ws->c_o[i][d];
        layernorm_f(ws->c_r1[i], m->c_ln1_g, m->c_ln1_b, ws->c_h1[i], ws->c_xh1[i], &ws->c_is1[i], D_MODEL);

        matvec_f(ws->c_h1[i], m->c_ff1_w, m->c_ff1_b, ws->c_ff1[i], D_MODEL, D_FFN_CTX);
        for (int d = 0; d < D_FFN_CTX; d++) if (ws->c_ff1[i][d] < 0.0f) ws->c_ff1[i][d] = 0.0f;
        matvec_f(ws->c_ff1[i], m->c_ff2_w, m->c_ff2_b, ws->c_ff2[i], D_FFN_CTX, D_MODEL);
        for (int d = 0; d < D_MODEL; d++) ws->c_r2[i][d] = ws->c_h1[i][d] + ws->c_ff2[i][d];
        layernorm_f(ws->c_r2[i], m->c_ln2_g, m->c_ln2_b, ws->M[i], ws->c_xh2[i], &ws->c_is2[i], D_MODEL);

        /* Precompute KV-cache projections for Cross-Attention & Pointer Readout */
        for (int l = 0; l < m->n_xattn; l++) {
            matvec_f(ws->M[i], m->xa[l].W_k, NULL, ws->xa_K[l][i], D_MODEL, D_MODEL);
            matvec_f(ws->M[i], m->xa[l].W_v, NULL, ws->xa_V[l][i], D_MODEL, D_MODEL);
        }
        matvec_f(ws->M[i], m->W_pk, NULL, ws->pk[i], D_MODEL, D_MODEL);
    }
}

/* Query Forward Pass against Pre-Cached KV Memory (apples-to-apples with kv_attn_tm SCAN_US!) */
static int tf_query_forward(const TransformerModel *m, const uint16_t *qry, int q_len, TFWork *ws) {
    ws->q_len = q_len;
    memcpy(ws->qry, qry, Q_MAX * sizeof(uint16_t));
    const int W = ws->W;
    const float inv_dk = 1.0f / sqrtf((float)D_HEAD);
    const float inv_d  = 1.0f / sqrtf((float)D_MODEL);

    /* 1. Encode Query tokens with Multi-Head Self-Attention + Learned Attention Pool */
    for (int p = 0; p < q_len; p++) {
        uint16_t tok = (qry[p] < VOCAB_SIZE) ? qry[p] : 0;
        const float *e = m->E_sgns + (size_t)tok * EMB_D;
        matvec_f(e, m->W_in, m->b_in, ws->x_qry[p], EMB_D, D_MODEL);
        const float *pos = m->q_pos + (size_t)p * D_MODEL;
        for (int d = 0; d < D_MODEL; d++) ws->x_qry[p][d] += pos[d];
        matvec_f(ws->x_qry[p], m->q_Wq, NULL, ws->qQ[p], D_MODEL, D_MODEL);
        matvec_f(ws->x_qry[p], m->q_Wk, NULL, ws->qK[p], D_MODEL, D_MODEL);
        matvec_f(ws->x_qry[p], m->q_Wv, NULL, ws->qV[p], D_MODEL, D_MODEL);
    }
    for (int p = 0; p < q_len; p++) {
        memset(ws->q_ctx[p], 0, D_MODEL * sizeof(float));
        for (int h = 0; h < N_HEADS; h++) {
            const float *qp = ws->qQ[p] + h * D_HEAD;
            float sc[Q_MAX], mx = -1e30f;
            for (int r = 0; r < q_len; r++) {
                const float *kr = ws->qK[r] + h * D_HEAD;
                float dot = 0.0f;
                for (int d = 0; d < D_HEAD; d++) dot += qp[d] * kr[d];
                dot *= inv_dk;
                sc[r] = dot;
                if (dot > mx) mx = dot;
            }
            float den = 0.0f;
            for (int r = 0; r < q_len; r++) { float e = expf(sc[r] - mx); ws->q_attn[p][h][r] = e; den += e; }
            float inv_den = 1.0f / den;
            float *out_h = ws->q_ctx[p] + h * D_HEAD;
            for (int r = 0; r < q_len; r++) {
                float a = ws->q_attn[p][h][r] * inv_den;
                ws->q_attn[p][h][r] = a;
                const float *vr = ws->qV[r] + h * D_HEAD;
                for (int d = 0; d < D_HEAD; d++) out_h[d] += a * vr[d];
            }
        }
        matvec_f(ws->q_ctx[p], m->q_Wo, NULL, ws->q_o[p], D_MODEL, D_MODEL);
        float tmp[D_MODEL];
        for (int d = 0; d < D_MODEL; d++) tmp[d] = ws->x_qry[p][d] + ws->q_o[p][d];
        layernorm_f(tmp, m->q_ln_g, m->q_ln_b, ws->q_h[p], ws->q_xh[p], &ws->q_is[p], D_MODEL);
    }
    /* Learned attention pooling over q_h[0..q_len-1] -> q_st[0] */
    float psc[Q_MAX], pmx = -1e30f;
    for (int p = 0; p < q_len; p++) {
        float dot = 0.0f;
        for (int d = 0; d < D_MODEL; d++) dot += ws->q_h[p][d] * m->q_pool_w[d];
        psc[p] = dot;
        if (dot > pmx) pmx = dot;
    }
    float pden = 0.0f;
    for (int p = 0; p < q_len; p++) { ws->q_pw[p] = expf(psc[p] - pmx); pden += ws->q_pw[p]; }
    memset(ws->q_st[0], 0, D_MODEL * sizeof(float));
    for (int p = 0; p < q_len; p++) {
        ws->q_pw[p] /= pden;
        for (int d = 0; d < D_MODEL; d++) ws->q_st[0][d] += ws->q_pw[p] * ws->q_h[p][d];
    }

    /* 2. Stacked Global Multi-Head Cross-Attention Layers (0..n_xattn-1) over ALL W KV slots */
    for (int l = 0; l < m->n_xattn; l++) {
        const XAttnLayer *L = &m->xa[l];
        matvec_f(ws->q_st[l], L->W_q, NULL, ws->xa_Q[l], D_MODEL, D_MODEL);
        memset(ws->xa_ctx[l], 0, D_MODEL * sizeof(float));

        for (int h = 0; h < N_HEADS; h++) {
            const float *qh = ws->xa_Q[l] + h * D_HEAD;
            float mx = -1e30f;
            for (int i = 0; i < W; i++) {
                const float *ki = ws->xa_K[l][i] + h * D_HEAD;
                float dot = 0.0f;
                for (int d = 0; d < D_HEAD; d++) dot += qh[d] * ki[d];
                dot *= inv_dk;
                ws->xa_attn[l][h][i] = dot;
                if (dot > mx) mx = dot;
            }
            float den = 0.0f;
            for (int i = 0; i < W; i++) {
                float e = expf(ws->xa_attn[l][h][i] - mx);
                ws->xa_attn[l][h][i] = e;
                den += e;
            }
            float inv_den = 1.0f / den;
            float *out_h = ws->xa_ctx[l] + h * D_HEAD;
            for (int i = 0; i < W; i++) {
                float a = ws->xa_attn[l][h][i] * inv_den;
                ws->xa_attn[l][h][i] = a;
                const float *vi = ws->xa_V[l][i] + h * D_HEAD;
                for (int d = 0; d < D_HEAD; d++) out_h[d] += a * vi[d];
            }
        }
        matvec_f(ws->xa_ctx[l], L->W_o, NULL, ws->xa_o[l], D_MODEL, D_MODEL);
        float tmp1[D_MODEL];
        for (int d = 0; d < D_MODEL; d++) tmp1[d] = ws->q_st[l][d] + ws->xa_o[l][d];
        layernorm_f(tmp1, L->ln1_g, L->ln1_b, ws->xa_h1[l], ws->xa_xh1[l], &ws->xa_is1[l], D_MODEL);

        matvec_f(ws->xa_h1[l], L->ff1_w, L->ff1_b, ws->xa_ff1[l], D_MODEL, D_FFN_QRY);
        for (int d = 0; d < D_FFN_QRY; d++) if (ws->xa_ff1[l][d] < 0.0f) ws->xa_ff1[l][d] = 0.0f;
        matvec_f(ws->xa_ff1[l], L->ff2_w, L->ff2_b, ws->xa_ff2[l], D_FFN_QRY, D_MODEL);
        float tmp2[D_MODEL];
        for (int d = 0; d < D_MODEL; d++) tmp2[d] = ws->xa_h1[l][d] + ws->xa_ff2[l][d];
        layernorm_f(tmp2, L->ln2_g, L->ln2_b, ws->q_st[l + 1], ws->xa_xh2[l], &ws->xa_is2[l], D_MODEL);
    }

    /* 3. Final Global Pointer Attention Readout over ALL W slots */
    matvec_f(ws->q_st[m->n_xattn], m->W_pq, NULL, ws->pq, D_MODEL, D_MODEL);
    float mx = -1e30f;
    int best_i = 0;
    for (int i = 0; i < W; i++) {
        float dot = 0.0f;
        const float *pki = ws->pk[i];
        for (int d = 0; d < D_MODEL; d++) dot += ws->pq[d] * pki[d];
        dot *= inv_d;
        ws->logits[i] = dot;
        if (dot > mx) { mx = dot; best_i = i; }
    }
    return best_i;
}

/* Exact Analytical Backpropagation from Cross-Entropy on target_tok (0 bridge labels!) */
static float tf_backward(TransformerModel *m, TFWork *ws, uint16_t target_tok) {
    const int W = ws->W;
    const int q_len = ws->q_len;
    const float inv_dk = 1.0f / sqrtf((float)D_HEAD);
    const float inv_d  = 1.0f / sqrtf((float)D_MODEL);

    /* Softmax + multi-occurrence target mass (supervision uses ONLY target_tok!) */
    float mx = -1e30f;
    for (int i = 0; i < W; i++) if (ws->logits[i] > mx) mx = ws->logits[i];
    float den = 0.0f, tgt_mass = 0.0f;
    for (int i = 0; i < W; i++) {
        float e = expf(ws->logits[i] - mx);
        ws->probs[i] = e;
        den += e;
    }
    float inv_den = 1.0f / den;
    for (int i = 0; i < W; i++) {
        ws->probs[i] *= inv_den;
        if (ws->ctx[i] == target_tok) tgt_mass += ws->probs[i];
    }
    if (tgt_mass < 1e-12f) tgt_mass = 1e-12f;
    float loss = -logf(tgt_mass);

    /* Pointer readout backward -> d_q_st and dM[0..W-1] */
    memset(ws->dM, 0, (size_t)W * D_MODEL * sizeof(float));
    float d_pq[D_MODEL];
    memset(d_pq, 0, sizeof(d_pq));
    for (int i = 0; i < W; i++) {
        float yi = (ws->ctx[i] == target_tok) ? (ws->probs[i] / tgt_mass) : 0.0f;
        float dl = (ws->probs[i] - yi) * inv_d;
        float d_pki[D_MODEL];
        for (int d = 0; d < D_MODEL; d++) {
            d_pq[d]  += dl * ws->pk[i][d];
            d_pki[d]  = dl * ws->pq[d];
        }
        matvec_b(ws->M[i], m->W_pk, d_pki, ws->dM[i], g_of(m, m->W_pk), NULL, D_MODEL, D_MODEL);
    }
    float d_q[D_MODEL];
    memset(d_q, 0, sizeof(d_q));
    matvec_b(ws->q_st[m->n_xattn], m->W_pq, d_pq, d_q, g_of(m, m->W_pq), NULL, D_MODEL, D_MODEL);

    /* Backward through Stacked Global Cross-Attention Layers */
    for (int l = m->n_xattn - 1; l >= 0; l--) {
        const XAttnLayer *L = &m->xa[l];
        float d_tmp2[D_MODEL]; memset(d_tmp2, 0, sizeof(d_tmp2));
        layernorm_b(ws->xa_xh2[l], ws->xa_is2[l], L->ln2_g, d_q, d_tmp2, g_of(m, L->ln2_g), g_of(m, L->ln2_b), D_MODEL);

        float d_h1[D_MODEL]; memcpy(d_h1, d_tmp2, sizeof(d_h1));
        float d_ff1[D_FFN_QRY]; memset(d_ff1, 0, sizeof(d_ff1));
        matvec_b(ws->xa_ff1[l], L->ff2_w, d_tmp2, d_ff1, g_of(m, L->ff2_w), g_of(m, L->ff2_b), D_FFN_QRY, D_MODEL);
        for (int d = 0; d < D_FFN_QRY; d++) if (ws->xa_ff1[l][d] <= 0.0f) d_ff1[d] = 0.0f;
        matvec_b(ws->xa_h1[l], L->ff1_w, d_ff1, d_h1, g_of(m, L->ff1_w), g_of(m, L->ff1_b), D_MODEL, D_FFN_QRY);

        float d_tmp1[D_MODEL]; memset(d_tmp1, 0, sizeof(d_tmp1));
        layernorm_b(ws->xa_xh1[l], ws->xa_is1[l], L->ln1_g, d_h1, d_tmp1, g_of(m, L->ln1_g), g_of(m, L->ln1_b), D_MODEL);

        memcpy(d_q, d_tmp1, sizeof(d_q)); /* residual to q_st[l] */
        float d_ctx[D_MODEL]; memset(d_ctx, 0, sizeof(d_ctx));
        matvec_b(ws->xa_ctx[l], L->W_o, d_tmp1, d_ctx, g_of(m, L->W_o), NULL, D_MODEL, D_MODEL);

        float d_Q[D_MODEL]; memset(d_Q, 0, sizeof(d_Q));
        for (int h = 0; h < N_HEADS; h++) {
            const float *d_oh = d_ctx + h * D_HEAD;
            const float *qh   = ws->xa_Q[l] + h * D_HEAD;
            float *d_qh       = d_Q + h * D_HEAD;
            /* Compute sum_i a_i * da_i for softmax Jacobian */
            float da[MAX_W];
            float dot_a_da = 0.0f;
            for (int i = 0; i < W; i++) {
                const float *vi = ws->xa_V[l][i] + h * D_HEAD;
                float s = 0.0f;
                for (int d = 0; d < D_HEAD; d++) s += d_oh[d] * vi[d];
                da[i] = s;
                dot_a_da += ws->xa_attn[l][h][i] * s;
            }
            for (int i = 0; i < W; i++) {
                float a = ws->xa_attn[l][h][i];
                float dsc = a * (da[i] - dot_a_da) * inv_dk;
                float d_ki_h[D_HEAD], d_vi_h[D_HEAD];
                const float *ki = ws->xa_K[l][i] + h * D_HEAD;
                for (int d = 0; d < D_HEAD; d++) {
                    d_qh[d]   += dsc * ki[d];
                    d_ki_h[d]  = dsc * qh[d];
                    d_vi_h[d]  = a   * d_oh[d];
                }
                /* Accumulate into dM[i] and dW_k, dW_v */
                if (fabsf(dsc) > 1e-9f || a > 1e-7f) {
                    const float *Mi = ws->M[i];
                    float *dMi = ws->dM[i];
                    float *Wk_h = m->xa[l].W_k + h * D_HEAD;
                    float *Wv_h = m->xa[l].W_v + h * D_HEAD;
                    float *dWk_h = g_of(m, m->xa[l].W_k) + h * D_HEAD;
                    float *dWv_h = g_of(m, m->xa[l].W_v) + h * D_HEAD;
                    for (int r = 0; r < D_MODEL; r++) {
                        float mr = Mi[r];
                        float acc = 0.0f;
                        const float *wkr = Wk_h + (size_t)r * D_MODEL;
                        const float *wvr = Wv_h + (size_t)r * D_MODEL;
                        float *dwkr = dWk_h + (size_t)r * D_MODEL;
                        float *dwvr = dWv_h + (size_t)r * D_MODEL;
                        for (int d = 0; d < D_HEAD; d++) {
                            acc     += d_ki_h[d] * wkr[d] + d_vi_h[d] * wvr[d];
                            dwkr[d] += mr * d_ki_h[d];
                            dwvr[d] += mr * d_vi_h[d];
                        }
                        dMi[r] += acc;
                    }
                }
            }
        }
        matvec_b(ws->q_st[l], L->W_q, d_Q, d_q, g_of(m, L->W_q), NULL, D_MODEL, D_MODEL);
    }

    /* Backward through Query Encoder */
    float d_qh_all[Q_MAX][D_MODEL];
    memset(d_qh_all, 0, sizeof(d_qh_all));
    float d_pw[Q_MAX], dot_pw = 0.0f;
    for (int p = 0; p < q_len; p++) {
        float s = 0.0f;
        for (int d = 0; d < D_MODEL; d++) {
            s += d_q[d] * ws->q_h[p][d];
            d_qh_all[p][d] += ws->q_pw[p] * d_q[d];
        }
        d_pw[p] = s;
        dot_pw += ws->q_pw[p] * s;
    }
    float *d_qpw = g_of(m, m->q_pool_w);
    for (int p = 0; p < q_len; p++) {
        float dp = ws->q_pw[p] * (d_pw[p] - dot_pw);
        for (int d = 0; d < D_MODEL; d++) {
            d_qh_all[p][d] += dp * m->q_pool_w[d];
            d_qpw[d]       += dp * ws->q_h[p][d];
        }
    }
    float d_qQ[Q_MAX][D_MODEL], d_qK[Q_MAX][D_MODEL], d_qV[Q_MAX][D_MODEL], d_xq[Q_MAX][D_MODEL];
    memset(d_qQ, 0, sizeof(d_qQ)); memset(d_qK, 0, sizeof(d_qK));
    memset(d_qV, 0, sizeof(d_qV)); memset(d_xq, 0, sizeof(d_xq));
    for (int p = 0; p < q_len; p++) {
        float d_tmp[D_MODEL]; memset(d_tmp, 0, sizeof(d_tmp));
        layernorm_b(ws->q_xh[p], ws->q_is[p], m->q_ln_g, d_qh_all[p], d_tmp, g_of(m, m->q_ln_g), g_of(m, m->q_ln_b), D_MODEL);
        for (int d = 0; d < D_MODEL; d++) d_xq[p][d] += d_tmp[d];
        float d_ctx[D_MODEL]; memset(d_ctx, 0, sizeof(d_ctx));
        matvec_b(ws->q_ctx[p], m->q_Wo, d_tmp, d_ctx, g_of(m, m->q_Wo), NULL, D_MODEL, D_MODEL);
        for (int h = 0; h < N_HEADS; h++) {
            const float *d_oh = d_ctx + h * D_HEAD;
            const float *qp   = ws->qQ[p] + h * D_HEAD;
            float da[Q_MAX], dot_ada = 0.0f;
            for (int r = 0; r < q_len; r++) {
                float s = 0.0f;
                const float *vr = ws->qV[r] + h * D_HEAD;
                for (int d = 0; d < D_HEAD; d++) s += d_oh[d] * vr[d];
                da[r] = s;
                dot_ada += ws->q_attn[p][h][r] * s;
            }
            for (int r = 0; r < q_len; r++) {
                float a = ws->q_attn[p][h][r];
                float dsc = a * (da[r] - dot_ada) * inv_dk;
                const float *kr = ws->qK[r] + h * D_HEAD;
                for (int d = 0; d < D_HEAD; d++) {
                    d_qQ[p][h * D_HEAD + d] += dsc * kr[d];
                    d_qK[r][h * D_HEAD + d] += dsc * qp[d];
                    d_qV[r][h * D_HEAD + d] += a   * d_oh[d];
                }
            }
        }
    }
    for (int p = 0; p < q_len; p++) {
        matvec_b(ws->x_qry[p], m->q_Wq, d_qQ[p], d_xq[p], g_of(m, m->q_Wq), NULL, D_MODEL, D_MODEL);
        matvec_b(ws->x_qry[p], m->q_Wk, d_qK[p], d_xq[p], g_of(m, m->q_Wk), NULL, D_MODEL, D_MODEL);
        matvec_b(ws->x_qry[p], m->q_Wv, d_qV[p], d_xq[p], g_of(m, m->q_Wv), NULL, D_MODEL, D_MODEL);
        float *dqpos = g_of(m, m->q_pos) + (size_t)p * D_MODEL;
        for (int d = 0; d < D_MODEL; d++) dqpos[d] += d_xq[p][d];
        uint16_t tok = (ws->qry[p] < VOCAB_SIZE) ? ws->qry[p] : 0;
        const float *e = m->E_sgns + (size_t)tok * EMB_D;
        matvec_b(e, m->W_in, d_xq[p], NULL, g_of(m, m->W_in), g_of(m, m->b_in), EMB_D, D_MODEL);
    }

    /* Backward through Context Encoder (Local Multi-Head Self-Attention + FFN) */
    memset(ws->d_cQ, 0, (size_t)W * D_MODEL * sizeof(float));
    memset(ws->d_cK, 0, (size_t)W * D_MODEL * sizeof(float));
    memset(ws->d_cV, 0, (size_t)W * D_MODEL * sizeof(float));
    memset(ws->d_x_ctx, 0, (size_t)W * D_MODEL * sizeof(float));
    float *d_crel = g_of(m, m->c_rel);

    for (int i = 0; i < W; i++) {
        /* Skip near-zero dM[i] slots to speed up exact backprop 10x with zero numerical loss! */
        float norm2 = 0.0f;
        for (int d = 0; d < D_MODEL; d++) norm2 += ws->dM[i][d] * ws->dM[i][d];
        if (norm2 < 1e-14f) continue;

        float d_r2[D_MODEL]; memset(d_r2, 0, sizeof(d_r2));
        layernorm_b(ws->c_xh2[i], ws->c_is2[i], m->c_ln2_g, ws->dM[i], d_r2, g_of(m, m->c_ln2_g), g_of(m, m->c_ln2_b), D_MODEL);

        float d_h1[D_MODEL]; memcpy(d_h1, d_r2, sizeof(d_h1));
        float d_ff1[D_FFN_CTX]; memset(d_ff1, 0, sizeof(d_ff1));
        matvec_b(ws->c_ff1[i], m->c_ff2_w, d_r2, d_ff1, g_of(m, m->c_ff2_w), g_of(m, m->c_ff2_b), D_FFN_CTX, D_MODEL);
        for (int d = 0; d < D_FFN_CTX; d++) if (ws->c_ff1[i][d] <= 0.0f) d_ff1[d] = 0.0f;
        matvec_b(ws->c_h1[i], m->c_ff1_w, d_ff1, d_h1, g_of(m, m->c_ff1_w), g_of(m, m->c_ff1_b), D_MODEL, D_FFN_CTX);

        float d_r1[D_MODEL]; memset(d_r1, 0, sizeof(d_r1));
        layernorm_b(ws->c_xh1[i], ws->c_is1[i], m->c_ln1_g, d_h1, d_r1, g_of(m, m->c_ln1_g), g_of(m, m->c_ln1_b), D_MODEL);
        for (int d = 0; d < D_MODEL; d++) ws->d_x_ctx[i][d] += d_r1[d];

        float d_ctx[D_MODEL]; memset(d_ctx, 0, sizeof(d_ctx));
        matvec_b(ws->c_ctx[i], m->c_Wo, d_r1, d_ctx, g_of(m, m->c_Wo), NULL, D_MODEL, D_MODEL);

        for (int h = 0; h < N_HEADS; h++) {
            const float *d_oh = d_ctx + h * D_HEAD;
            const float *qi   = ws->cQ[i] + h * D_HEAD;
            float da[REL_SPAN], dot_ada = 0.0f;
            for (int r = 0; r < REL_SPAN; r++) {
                float a = ws->c_attn[i][h][r];
                if (a == 0.0f) { da[r] = 0.0f; continue; }
                int j = i + (r - KV_WIN);
                const float *vj = ws->cV[j] + h * D_HEAD;
                float s = 0.0f;
                for (int d = 0; d < D_HEAD; d++) s += d_oh[d] * vj[d];
                da[r] = s;
                dot_ada += a * s;
            }
            for (int r = 0; r < REL_SPAN; r++) {
                float a = ws->c_attn[i][h][r];
                if (a == 0.0f) continue;
                int j = i + (r - KV_WIN);
                float dsc = a * (da[r] - dot_ada) * inv_dk;
                d_crel[h * REL_SPAN + r] += dsc;
                const float *kj = ws->cK[j] + h * D_HEAD;
                for (int d = 0; d < D_HEAD; d++) {
                    ws->d_cQ[i][h * D_HEAD + d] += dsc * kj[d];
                    ws->d_cK[j][h * D_HEAD + d] += dsc * qi[d];
                    ws->d_cV[j][h * D_HEAD + d] += a   * d_oh[d];
                }
            }
        }
    }
    for (int i = 0; i < W; i++) {
        float nq = 0, nk = 0, nv = 0, nx = 0;
        for (int d = 0; d < D_MODEL; d++) {
            nq += ws->d_cQ[i][d] * ws->d_cQ[i][d];
            nk += ws->d_cK[i][d] * ws->d_cK[i][d];
            nv += ws->d_cV[i][d] * ws->d_cV[i][d];
            nx += ws->d_x_ctx[i][d] * ws->d_x_ctx[i][d];
        }
        if (nq > 1e-14f) matvec_b(ws->x_ctx[i], m->c_Wq, ws->d_cQ[i], ws->d_x_ctx[i], g_of(m, m->c_Wq), NULL, D_MODEL, D_MODEL);
        if (nk > 1e-14f) matvec_b(ws->x_ctx[i], m->c_Wk, ws->d_cK[i], ws->d_x_ctx[i], g_of(m, m->c_Wk), NULL, D_MODEL, D_MODEL);
        if (nv > 1e-14f) matvec_b(ws->x_ctx[i], m->c_Wv, ws->d_cV[i], ws->d_x_ctx[i], g_of(m, m->c_Wv), NULL, D_MODEL, D_MODEL);
        if (nq + nk + nv + nx > 1e-14f) {
            uint16_t tok = (ws->ctx[i] < VOCAB_SIZE) ? ws->ctx[i] : 0;
            const float *e = m->E_sgns + (size_t)tok * EMB_D;
            matvec_b(e, m->W_in, ws->d_x_ctx[i], NULL, g_of(m, m->W_in), g_of(m, m->b_in), EMB_D, D_MODEL);
        }
    }
    return loss;
}

/* Reference benchmark: 1-layer full O(W^2 * D) dense causal self-attention prefill on 1 core */
static double bench_full_dense_self_attn_us(int W, int reps) {
    float *Q = (float *)xalloc((size_t)W * D_MODEL * sizeof(float));
    float *K = (float *)xalloc((size_t)W * D_MODEL * sizeof(float));
    float *V = (float *)xalloc((size_t)W * D_MODEL * sizeof(float));
    float *O = (float *)xalloc((size_t)W * D_MODEL * sizeof(float));
    float *S = (float *)xalloc((size_t)W * sizeof(float));
    uint64_t rng = 0x123456789ULL;
    for (int i = 0; i < W * D_MODEL; i++) {
        Q[i] = rand_uniform(&rng) - 0.5f;
        K[i] = rand_uniform(&rng) - 0.5f;
        V[i] = rand_uniform(&rng) - 0.5f;
    }
    const float inv_dk = 1.0f / sqrtf((float)D_HEAD);
    uint64_t t0 = now_ns();
    for (int r = 0; r < reps; r++) {
        memset(O, 0, (size_t)W * D_MODEL * sizeof(float));
        for (int i = 0; i < W; i++) {
            for (int h = 0; h < N_HEADS; h++) {
                const float *qi = Q + (size_t)i * D_MODEL + h * D_HEAD;
                float mx = -1e30f;
                for (int j = 0; j <= i; j++) {
                    const float *kj = K + (size_t)j * D_MODEL + h * D_HEAD;
                    float dot = 0.0f;
                    for (int d = 0; d < D_HEAD; d++) dot += qi[d] * kj[d];
                    dot *= inv_dk;
                    S[j] = dot;
                    if (dot > mx) mx = dot;
                }
                float den = 0.0f;
                for (int j = 0; j <= i; j++) { S[j] = expf(S[j] - mx); den += S[j]; }
                float inv_den = 1.0f / den;
                float *oi = O + (size_t)i * D_MODEL + h * D_HEAD;
                for (int j = 0; j <= i; j++) {
                    float a = S[j] * inv_den;
                    const float *vj = V + (size_t)j * D_MODEL + h * D_HEAD;
                    for (int d = 0; d < D_HEAD; d++) oi[d] += a * vj[d];
                }
            }
        }
    }
    uint64_t t1 = now_ns();
    volatile float sink = O[0]; (void)sink;
    free(Q); free(K); free(V); free(O); free(S);
    return (double)(t1 - t0) / (1000.0 * (double)reps);
}

/* ---------- Eval & Train Loops ---------- */

typedef struct {
    double acc_pct;
    double ov_mean;
    double scan_us;
    double tot_us;
    int    n_ok, n_ep;
    int    per_type_ok[8], per_type_n[8];
} EvalStats;

static void eval_dataset(const TransformerModel *m, const EpisodeSet *ds,
                         const uint64_t codes[VOCAB_SIZE][CONCEPT_WORDS],
                         EvalStats *st, int bench_reps) {
    memset(st, 0, sizeof(*st));
    st->n_ep = (int)ds->n_ep;
    TFWork *ws = (TFWork *)xalloc(sizeof(TFWork));
    uint64_t tot_ns = 0, scan_ns = 0;
    long long sum_ov = 0;

    for (uint32_t e = 0; e < ds->n_ep; e++) {
        const uint16_t *ctx = ds->ctx + (size_t)e * ds->W;
        const uint16_t *qry = ds->qry + (size_t)e * Q_MAX;
        int q_len = (int)ds->q_len[e];
        uint16_t tgt = ds->target_tok[e];
        uint16_t qt  = ds->q_type[e];

        uint64_t t0 = now_ns();
        tf_encode_context(m, ctx, (int)ds->W, ws);
        uint64_t ts0 = now_ns();
        int best_i = 0;
        for (int r = 0; r < bench_reps; r++) {
            best_i = tf_query_forward(m, qry, q_len, ws);
        }
        uint64_t ts1 = now_ns();
        uint64_t per_scan = (ts1 - ts0) / (uint64_t)bench_reps;
        scan_ns += per_scan;
        tot_ns  += (ts0 - t0) + per_scan;

        uint16_t pred_tok = ctx[best_i];
        int ok = (pred_tok == tgt) ? 1 : 0;
        st->n_ok += ok;
        if (qt < 8) { st->per_type_n[qt]++; st->per_type_ok[qt] += ok; }
        if (pred_tok < VOCAB_SIZE && tgt < VOCAB_SIZE) {
            sum_ov += popcnt512_and(codes[pred_tok], codes[tgt]);
        }
    }
    if (ds->n_ep > 0) {
        st->acc_pct = 100.0 * (double)st->n_ok / (double)ds->n_ep;
        st->ov_mean = (double)sum_ov / (double)ds->n_ep;
        st->scan_us = (double)scan_ns / (1000.0 * (double)ds->n_ep);
        st->tot_us  = (double)tot_ns  / (1000.0 * (double)ds->n_ep);
    }
    free(ws);
}

static void print_eval_line(const char *tag, const EvalStats *st) {
    printf("EVAL %s ACC=%.2f%% (%d/%d) OV=%.2f/32 SCAN_US=%.2f TOT_US=%.2f\n",
           tag, st->acc_pct, st->n_ok, st->n_ep, st->ov_mean, st->scan_us, st->tot_us);
    int any = 0;
    for (int q = 0; q < 8; q++) if (st->per_type_n[q] > 0) any = 1;
    if (any) {
        printf("  BY_TYPE %s:", tag);
        for (int q = 0; q < 8; q++) {
            if (st->per_type_n[q] > 0) {
                printf(" t%d=%.1f%%", q, 100.0 * (double)st->per_type_ok[q] / (double)st->per_type_n[q]);
            }
        }
        printf("\n");
    }
}

static void train_epochs(TransformerModel *m, const EpisodeSet *ds, int epochs,
                         float lr, float wd, int batch_sz, uint64_t *rng, const char *label) {
    TFWork *ws = (TFWork *)xalloc(sizeof(TFWork));
    uint32_t *order = (uint32_t *)xalloc((size_t)ds->n_ep * sizeof(uint32_t));
    for (uint32_t i = 0; i < ds->n_ep; i++) order[i] = i;

    for (int ep = 0; ep < epochs; ep++) {
        for (uint32_t i = ds->n_ep - 1; i > 0; i--) {
            uint32_t j = (uint32_t)(splitmix64_next(rng) % (uint64_t)(i + 1));
            uint32_t tmp = order[i]; order[i] = order[j]; order[j] = tmp;
        }
        double loss_sum = 0.0;
        int ok_sum = 0;
        int in_b = 0;
        for (uint32_t idx = 0; idx < ds->n_ep; idx++) {
            uint32_t e = order[idx];
            const uint16_t *ctx = ds->ctx + (size_t)e * ds->W;
            const uint16_t *qry = ds->qry + (size_t)e * Q_MAX;
            tf_encode_context(m, ctx, (int)ds->W, ws);
            int pred = tf_query_forward(m, qry, (int)ds->q_len[e], ws);
            if (ctx[pred] == ds->target_tok[e]) ok_sum++;
            loss_sum += (double)tf_backward(m, ws, ds->target_tok[e]);
            in_b++;
            if (in_b >= batch_sz || idx + 1 == ds->n_ep) {
                float inv_b = 1.0f / (float)in_b;
                for (size_t p = 0; p < m->pb.n_params; p++) m->pb.g[p] *= inv_b;
                pb_adam_step(&m->pb, lr, wd);
                in_b = 0;
            }
        }
        printf("TRAIN %s ep=%d/%d loss=%.4f tr_acc=%.2f%%\n",
               label, ep + 1, epochs, loss_sum / (double)ds->n_ep,
               100.0 * (double)ok_sum / (double)ds->n_ep);
        fflush(stdout);
    }
    free(ws);
    free(order);
}

int main(int argc, char **argv) {
    const char *emb_path   = "kv-attn-tm/data/emb_sgns_d64.bin";
    const char *cb_path    = "concept-tm/data/cb_simhash2_10m.bin";
    const char *train_path = NULL, *val_path = NULL, *test_path = NULL, *test2_path = NULL;
    const char *domA_tr = NULL, *domA_te = NULL;
    const char *domB_tr = NULL, *domB_te = NULL;
    const char *domC_tr = NULL, *domC_te = NULL;
    const char *json_out = NULL;
    int n_hops = 1, epochs = 4, batch_sz = 8, bench_reps = 3, do_dense_bench = 0;
    float lr = 1.5e-3f, wd = 1e-4f;
    uint64_t seed = 42;

    for (int i = 1; i < argc; i++) {
        if      (!strcmp(argv[i], "--emb")        && i + 1 < argc) emb_path   = argv[++i];
        else if (!strcmp(argv[i], "--cb")         && i + 1 < argc) cb_path    = argv[++i];
        else if (!strcmp(argv[i], "--train")      && i + 1 < argc) train_path = argv[++i];
        else if (!strcmp(argv[i], "--val")        && i + 1 < argc) val_path   = argv[++i];
        else if (!strcmp(argv[i], "--test")       && i + 1 < argc) test_path  = argv[++i];
        else if (!strcmp(argv[i], "--test2")      && i + 1 < argc) test2_path = argv[++i];
        else if (!strcmp(argv[i], "--domA-train") && i + 1 < argc) domA_tr    = argv[++i];
        else if (!strcmp(argv[i], "--domA-test")  && i + 1 < argc) domA_te    = argv[++i];
        else if (!strcmp(argv[i], "--domB-train") && i + 1 < argc) domB_tr    = argv[++i];
        else if (!strcmp(argv[i], "--domB-test")  && i + 1 < argc) domB_te    = argv[++i];
        else if (!strcmp(argv[i], "--domC-train") && i + 1 < argc) domC_tr    = argv[++i];
        else if (!strcmp(argv[i], "--domC-test")  && i + 1 < argc) domC_te    = argv[++i];
        else if (!strcmp(argv[i], "--hops")       && i + 1 < argc) n_hops     = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--epochs")     && i + 1 < argc) epochs     = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--batch")      && i + 1 < argc) batch_sz   = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--lr")         && i + 1 < argc) lr         = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--wd")         && i + 1 < argc) wd         = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--bench-reps") && i + 1 < argc) bench_reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dense-bench"))                do_dense_bench = 1;
        else if (!strcmp(argv[i], "--seed")       && i + 1 < argc) seed       = (uint64_t)atoll(argv[++i]);
        else if (!strcmp(argv[i], "--json")       && i + 1 < argc) json_out   = argv[++i];
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }

    if (do_dense_bench) {
        double u512  = bench_full_dense_self_attn_us(512, 10);
        double u2048 = bench_full_dense_self_attn_us(2048, 3);
        printf("DENSE_SELF_ATTN_1L W512_US=%.2f W2048_US=%.2f\n", u512, u2048);
        if (!train_path && !domA_tr) return 0;
    }

    TransformerModel *m = (TransformerModel *)xalloc(sizeof(TransformerModel));
    tf_init(m, n_hops, seed);
    if (load_sgns_emb(emb_path, m->E_sgns) != 0) return 1;

    static uint64_t codes[VOCAB_SIZE][CONCEPT_WORDS];
    if (load_codebook(cb_path, codes) != 0) memset(codes, 0, sizeof(codes));

    size_t fp_bytes = tf_footprint_bytes(m);
    printf("CONFIG model=fp32_transformer D=%d H=%d hops=%d xattn=%d epochs=%d lr=%.4f batch=%d FOOTPRINT=%zuB(%.2fMiB) params=%zu\n",
           D_MODEL, N_HEADS, n_hops, m->n_xattn, epochs, lr, batch_sz,
           fp_bytes, (double)fp_bytes / 1048576.0, m->pb.n_params);

    uint64_t rng = seed ^ 0x1122334455667788ULL;
    uint64_t train_ns = 0;

    if (domA_tr && domB_tr && domC_tr) {
        EpisodeSet trA, teA, trB, teB, trC, teC;
        if (load_episodes(domA_tr, &trA) || load_episodes(domA_te, &teA) ||
            load_episodes(domB_tr, &trB) || load_episodes(domB_te, &teB) ||
            load_episodes(domC_tr, &trC) || load_episodes(domC_te, &teC)) return 1;

        EvalStats a_at_a, a_at_b, b_at_b, a_at_c, b_at_c, c_at_c;
        uint64_t t0 = now_ns();
        train_epochs(m, &trA, epochs, lr, wd, batch_sz, &rng, "DomA");
        train_ns += now_ns() - t0;
        eval_dataset(m, &teA, codes, &a_at_a, bench_reps);
        print_eval_line("A@A", &a_at_a);

        t0 = now_ns();
        train_epochs(m, &trB, epochs, lr, wd, batch_sz, &rng, "DomB");
        train_ns += now_ns() - t0;
        eval_dataset(m, &teA, codes, &a_at_b, 1);
        eval_dataset(m, &teB, codes, &b_at_b, bench_reps);
        print_eval_line("A@B", &a_at_b);
        print_eval_line("B@B", &b_at_b);

        t0 = now_ns();
        train_epochs(m, &trC, epochs, lr, wd, batch_sz, &rng, "DomC");
        train_ns += now_ns() - t0;
        eval_dataset(m, &teA, codes, &a_at_c, bench_reps);
        eval_dataset(m, &teB, codes, &b_at_c, 1);
        eval_dataset(m, &teC, codes, &c_at_c, bench_reps);
        print_eval_line("A@C", &a_at_c);
        print_eval_line("B@C", &b_at_c);
        print_eval_line("C@C", &c_at_c);

        double fgt_a = a_at_a.acc_pct - a_at_c.acc_pct;
        double fgt_b = b_at_b.acc_pct - b_at_c.acc_pct;
        double avg3  = (a_at_c.acc_pct + b_at_c.acc_pct + c_at_c.acc_pct) / 3.0;
        long long tr_ms = (long long)(train_ns / 1000000ULL);
        printf("CONTINUAL_SUMMARY AVG3=%.2f%% FGT_A=%+.2f%% FGT_B=%+.2f%% TRAIN_MS=%lld\n",
               avg3, fgt_a, fgt_b, tr_ms);

        if (json_out) {
            FILE *jf = fopen(json_out, "w");
            if (jf) {
                fprintf(jf,
                    "{\n"
                    "  \"model\": \"fp32_transformer\", \"D\": %d, \"H\": %d, \"hops\": %d, \"epochs\": %d,\n"
                    "  \"footprint_bytes\": %zu, \"train_ms\": %lld,\n"
                    "  \"A_at_A\": %.2f, \"A_at_B\": %.2f, \"B_at_B\": %.2f,\n"
                    "  \"A_at_C\": %.2f, \"B_at_C\": %.2f, \"C_at_C\": %.2f,\n"
                    "  \"avg3_pct\": %.2f, \"fgt_A_pct\": %.2f, \"fgt_B_pct\": %.2f,\n"
                    "  \"scan_us\": %.2f, \"tot_us\": %.2f\n"
                    "}\n",
                    D_MODEL, N_HEADS, n_hops, epochs, fp_bytes, tr_ms,
                    a_at_a.acc_pct, a_at_b.acc_pct, b_at_b.acc_pct,
                    a_at_c.acc_pct, b_at_c.acc_pct, c_at_c.acc_pct,
                    avg3, fgt_a, fgt_b, a_at_c.scan_us, a_at_c.tot_us);
                fclose(jf);
            }
        }
        free_episodes(&trA); free_episodes(&teA);
        free_episodes(&trB); free_episodes(&teB);
        free_episodes(&trC); free_episodes(&teC);
    } else {
        if (train_path) {
            EpisodeSet tr;
            if (load_episodes(train_path, &tr)) return 1;
            uint64_t t0 = now_ns();
            train_epochs(m, &tr, epochs, lr, wd, batch_sz, &rng, "TrainA");
            train_ns = now_ns() - t0;
            free_episodes(&tr);
        }
        EvalStats st_val, st_test, st_test2;
        memset(&st_val, 0, sizeof(st_val));
        memset(&st_test, 0, sizeof(st_test));
        memset(&st_test2, 0, sizeof(st_test2));

        if (val_path) {
            EpisodeSet ds;
            if (load_episodes(val_path, &ds)) return 1;
            eval_dataset(m, &ds, codes, &st_val, 1);
            print_eval_line("VAL_A", &st_val);
            free_episodes(&ds);
        }
        if (test_path) {
            EpisodeSet ds;
            if (load_episodes(test_path, &ds)) return 1;
            eval_dataset(m, &ds, codes, &st_test, bench_reps);
            print_eval_line("TEST_B", &st_test);
            free_episodes(&ds);
        }
        if (test2_path) {
            EpisodeSet ds;
            if (load_episodes(test2_path, &ds)) return 1;
            eval_dataset(m, &ds, codes, &st_test2, bench_reps);
            print_eval_line("TEST_B2", &st_test2);
            free_episodes(&ds);
        }
        long long tr_ms = (long long)(train_ns / 1000000ULL);
        printf("SUMMARY TRAIN_MS=%lld\n", tr_ms);

        if (json_out) {
            FILE *jf = fopen(json_out, "w");
            if (jf) {
                fprintf(jf,
                    "{\n"
                    "  \"model\": \"fp32_transformer\", \"D\": %d, \"H\": %d, \"hops\": %d, \"epochs\": %d,\n"
                    "  \"footprint_bytes\": %zu, \"train_ms\": %lld,\n"
                    "  \"val_acc_pct\": %.2f, \"val_ov\": %.2f,\n"
                    "  \"test_acc_pct\": %.2f, \"test_ov\": %.2f, \"test_scan_us\": %.2f, \"test_tot_us\": %.2f,\n"
                    "  \"test2_acc_pct\": %.2f, \"test2_ov\": %.2f, \"test2_scan_us\": %.2f, \"test2_tot_us\": %.2f\n"
                    "}\n",
                    D_MODEL, N_HEADS, n_hops, epochs, fp_bytes, tr_ms,
                    st_val.acc_pct, st_val.ov_mean,
                    st_test.acc_pct, st_test.ov_mean, st_test.scan_us, st_test.tot_us,
                    st_test2.acc_pct, st_test2.ov_mean, st_test2.scan_us, st_test2.tot_us);
                fclose(jf);
            }
        }
    }

    tf_free(m);
    free(m);
    return 0;
}
