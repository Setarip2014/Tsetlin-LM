/*
 * baseline_nn.c — Native C99 FP32 Backprop MLP Baseline (Adam / SGD)
 *                 for Fair Head-to-Head Comparison with deep_tm_cf.c
 *
 * Uses the BIT-FOR-BIT IDENTICAL dataset generators (xor8, bind2, cl_logic, cl_shared)
 * and measures exact 1-core inference latency (us/sample) and model byte footprint.
 *
 * Compile:
 *   gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native baseline_nn.c -lm -o baseline_nn
 */

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_LAYERS 3
#define MAX_W      256

#define TASK_XOR8       0
#define TASK_BIND2      1
#define TASK_CL_LOGIC   2
#define TASK_CL_SHARED  3
#define TASK_XOR6       4
#define TASK_BIND_XOR   5
#define TASK_CL_DNF     7
#define TASK_CL_SH_DNF  8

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
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz ? sz : 1);
    if (!p) { fprintf(stderr, "OOM\n"); exit(1); }
    return p;
}

/* ---------- Identical Dataset Generators (Bit-for-Bit Parity with deep_tm_cf.c) ---------- */

typedef struct {
    int n_samples;
    int n_bits;
    uint8_t *X;
    uint8_t *Y;
} Dataset;

static void dataset_free(Dataset *ds) {
    free(ds->X); free(ds->Y);
    memset(ds, 0, sizeof(*ds));
}

static void gen_xor8_split(Dataset *tr, Dataset *te, int n_tr, int n_te, uint64_t seed) {
    const int F = 16;
    tr->n_samples = n_tr; tr->n_bits = F;
    te->n_samples = n_te; te->n_bits = F;
    tr->X = (uint8_t *)xcalloc((size_t)n_tr * F, 1);
    tr->Y = (uint8_t *)xcalloc((size_t)n_tr, 1);
    te->X = (uint8_t *)xcalloc((size_t)n_te * F, 1);
    te->Y = (uint8_t *)xcalloc((size_t)n_te, 1);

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

/* ---------- FP32 Backprop MLP (ReLU + Binary Cross-Entropy + Adam / SGD) ---------- */

typedef struct {
    int n_in, n_out;
    float *W, *b;
    float *gW, *gb;
    float *mW, *vW, *mb, *vb;
    float z[MAX_W], a[MAX_W];
} DenseLayer;

typedef struct {
    int depth;
    int use_adam;
    float lr;
    uint64_t step;
    DenseLayer L[MAX_LAYERS];
} MLP;

static float rand_uniform(uint64_t *rng) {
    return (float)(splitmix64_next(rng) >> 40) / (float)(1ULL << 24);
}

static void dense_init(DenseLayer *d, int n_in, int n_out, uint64_t *rng) {
    memset(d, 0, sizeof(*d));
    d->n_in = n_in; d->n_out = n_out;
    size_t nw = (size_t)n_in * (size_t)n_out;
    d->W  = (float *)xcalloc(nw, sizeof(float));
    d->b  = (float *)xcalloc((size_t)n_out, sizeof(float));
    d->gW = (float *)xcalloc(nw, sizeof(float));
    d->gb = (float *)xcalloc((size_t)n_out, sizeof(float));
    d->mW = (float *)xcalloc(nw, sizeof(float));
    d->vW = (float *)xcalloc(nw, sizeof(float));
    d->mb = (float *)xcalloc((size_t)n_out, sizeof(float));
    d->vb = (float *)xcalloc((size_t)n_out, sizeof(float));
    float scale = sqrtf(2.0f / (float)n_in);
    for (size_t i = 0; i < nw; i++) {
        d->W[i] = (rand_uniform(rng) * 2.0f - 1.0f) * scale;
    }
}

static void dense_free(DenseLayer *d) {
    free(d->W); free(d->b); free(d->gW); free(d->gb);
    free(d->mW); free(d->vW); free(d->mb); free(d->vb);
}

static size_t mlp_param_bytes(const MLP *m) {
    size_t n = 0;
    for (int l = 0; l < m->depth; l++) {
        n += (size_t)m->L[l].n_in * (size_t)m->L[l].n_out + (size_t)m->L[l].n_out;
    }
    return n * sizeof(float);
}

static void mlp_init(MLP *m, int depth, int n_in, int h1, int h2, int use_adam, float lr, uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->depth = depth;
    m->use_adam = use_adam;
    m->lr = lr;
    uint64_t rng = seed ? seed : 1ULL;
    if (depth == 1) {
        dense_init(&m->L[0], n_in, 1, &rng);
    } else if (depth == 2) {
        dense_init(&m->L[0], n_in, h1, &rng);
        dense_init(&m->L[1], h1, 1, &rng);
    } else {
        dense_init(&m->L[0], n_in, h1, &rng);
        dense_init(&m->L[1], h1, h2, &rng);
        dense_init(&m->L[2], h2, 1, &rng);
    }
}

static void mlp_free(MLP *m) {
    for (int l = 0; l < m->depth; l++) dense_free(&m->L[l]);
}

static inline float mlp_forward(MLP *m, const uint8_t *x_u8) {
    float x0[MAX_W];
    int F = m->L[0].n_in;
    for (int i = 0; i < F; i++) x0[i] = x_u8[i] ? 1.0f : -1.0f;

    const float *cur = x0;
    for (int l = 0; l < m->depth; l++) {
        DenseLayer *d = &m->L[l];
        int is_last = (l == m->depth - 1);
        for (int o = 0; o < d->n_out; o++) {
            float s = d->b[o];
            const float *wr = d->W + (size_t)o * (size_t)d->n_in;
            for (int i = 0; i < d->n_in; i++) s += wr[i] * cur[i];
            d->z[o] = s;
            d->a[o] = is_last ? s : (s > 0.0f ? s : 0.0f);
        }
        cur = d->a;
    }
    return m->L[m->depth - 1].z[0];
}

static void mlp_zero_grad(MLP *m) {
    for (int l = 0; l < m->depth; l++) {
        DenseLayer *d = &m->L[l];
        memset(d->gW, 0, (size_t)d->n_in * (size_t)d->n_out * sizeof(float));
        memset(d->gb, 0, (size_t)d->n_out * sizeof(float));
    }
}

static void mlp_backward_accum(MLP *m, const uint8_t *x_u8, int y) {
    float x0[MAX_W];
    int F = m->L[0].n_in;
    for (int i = 0; i < F; i++) x0[i] = x_u8[i] ? 1.0f : -1.0f;

    float logit = mlp_forward(m, x_u8);
    float prob = 1.0f / (1.0f + expf(-logit));
    float dz[MAX_W], dz_prev[MAX_W];
    dz[0] = prob - (float)y;

    for (int l = m->depth - 1; l >= 0; l--) {
        DenseLayer *d = &m->L[l];
        const float *inp = (l == 0) ? x0 : m->L[l - 1].a;
        for (int o = 0; o < d->n_out; o++) {
            float g = dz[o];
            d->gb[o] += g;
            float *gw = d->gW + (size_t)o * (size_t)d->n_in;
            for (int i = 0; i < d->n_in; i++) gw[i] += g * inp[i];
        }
        if (l > 0) {
            DenseLayer *prev = &m->L[l - 1];
            memset(dz_prev, 0, (size_t)d->n_in * sizeof(float));
            for (int o = 0; o < d->n_out; o++) {
                float g = dz[o];
                const float *wr = d->W + (size_t)o * (size_t)d->n_in;
                for (int i = 0; i < d->n_in; i++) dz_prev[i] += g * wr[i];
            }
            for (int i = 0; i < prev->n_out; i++) {
                dz[i] = (prev->z[i] > 0.0f) ? dz_prev[i] : 0.0f;
            }
        }
    }
}

static void mlp_step(MLP *m, int bs) {
    m->step++;
    float inv_bs = 1.0f / (float)bs;
    float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float bc1 = 1.0f - powf(b1, (float)m->step);
    float bc2 = 1.0f - powf(b2, (float)m->step);

    for (int l = 0; l < m->depth; l++) {
        DenseLayer *d = &m->L[l];
        size_t nw = (size_t)d->n_in * (size_t)d->n_out;
        for (size_t i = 0; i < nw; i++) {
            float g = d->gW[i] * inv_bs;
            if (m->use_adam) {
                d->mW[i] = b1 * d->mW[i] + (1.0f - b1) * g;
                d->vW[i] = b2 * d->vW[i] + (1.0f - b2) * g * g;
                float mh = d->mW[i] / bc1;
                float vh = d->vW[i] / bc2;
                d->W[i] -= m->lr * mh / (sqrtf(vh) + eps);
            } else {
                d->W[i] -= m->lr * g;
            }
        }
        for (int o = 0; o < d->n_out; o++) {
            float g = d->gb[o] * inv_bs;
            if (m->use_adam) {
                d->mb[o] = b1 * d->mb[o] + (1.0f - b1) * g;
                d->vb[o] = b2 * d->vb[o] + (1.0f - b2) * g * g;
                float mh = d->mb[o] / bc1;
                float vh = d->vb[o] / bc2;
                d->b[o] -= m->lr * mh / (sqrtf(vh) + eps);
            } else {
                d->b[o] -= m->lr * g;
            }
        }
    }
}

static void mlp_train(MLP *m, const Dataset *ds, int epochs, int bs, uint64_t *rng) {
    int N = ds->n_samples;
    int F = ds->n_bits;
    int *ord = (int *)xcalloc((size_t)N, sizeof(int));
    for (int i = 0; i < N; i++) ord[i] = i;

    for (int ep = 0; ep < epochs; ep++) {
        for (int i = N - 1; i > 0; i--) {
            int j = (int)(xorshift64star(rng) % (uint64_t)(i + 1));
            int tmp = ord[i]; ord[i] = ord[j]; ord[j] = tmp;
        }
        for (int i = 0; i < N; i += bs) {
            int end = (i + bs < N) ? (i + bs) : N;
            mlp_zero_grad(m);
            for (int k = i; k < end; k++) {
                int idx = ord[k];
                mlp_backward_accum(m, ds->X + (size_t)idx * F, (int)ds->Y[idx]);
            }
            mlp_step(m, end - i);
        }
    }
    free(ord);
}

static void mlp_eval(MLP *m, const Dataset *ds, int *out_acc_x100, double *out_bpt, uint64_t *out_ns) {
    int correct = 0;
    double nll = 0.0;
    int F = ds->n_bits;
    uint64_t t0 = now_ns();
    for (int i = 0; i < ds->n_samples; i++) {
        float logit = mlp_forward(m, ds->X + (size_t)i * F);
        int pred = (logit >= 0.0f) ? 1 : 0;
        int y = (int)ds->Y[i];
        if (pred == y) correct++;
        double p = 1.0 / (1.0 + exp(-(double)logit));
        double pq = y ? p : (1.0 - p);
        if (pq < 1e-12) pq = 1e-12;
        nll += -log2(pq);
    }
    *out_ns = now_ns() - t0;
    *out_acc_x100 = (int)((uint64_t)correct * 10000ULL / (uint64_t)ds->n_samples);
    *out_bpt = nll / (double)ds->n_samples;
}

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

static void gen_bind_xor_split(Dataset *tr, Dataset *te, int n_tr, int n_te, uint64_t seed) {
    const int F = 16;
    tr->n_samples = n_tr; tr->n_bits = F;
    te->n_samples = n_te; te->n_bits = F;
    tr->X = (uint8_t *)xcalloc((size_t)n_tr * F, 1);
    tr->Y = (uint8_t *)xcalloc((size_t)n_tr, 1);
    te->X = (uint8_t *)xcalloc((size_t)n_te * F, 1);
    te->Y = (uint8_t *)xcalloc((size_t)n_te, 1);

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

int main(int argc, char **argv) {
    const char *arm = "mlp_adam";
    int task = TASK_XOR8;
    int depth = 3;
    int h1 = 64, h2 = 48;
    int use_adam = 1;
    float lr = 0.01f;
    int bs = 32;
    int epochs = 25;
    int n_train = 8000, n_test = 4000;
    uint64_t seed = 42ULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--arm") == 0 && i + 1 < argc) arm = argv[++i];
        else if (strcmp(argv[i], "--task") == 0 && i + 1 < argc) {
            const char *t = argv[++i];
            if (strcmp(t, "xor8") == 0) task = TASK_XOR8;
            else if (strcmp(t, "xor6") == 0) task = TASK_XOR6;
            else if (strcmp(t, "bind2") == 0) task = TASK_BIND2;
            else if (strcmp(t, "bind_xor") == 0) task = TASK_BIND_XOR;
            else if (strcmp(t, "cl_logic") == 0) task = TASK_CL_LOGIC;
            else if (strcmp(t, "cl_shared") == 0) task = TASK_CL_SHARED;
            else if (strcmp(t, "cl_dnf") == 0) task = TASK_CL_DNF;
            else if (strcmp(t, "cl_shared_dnf") == 0) task = TASK_CL_SH_DNF;
            else { fprintf(stderr, "Unknown task: %s\n", t); return 1; }
        } else if (strcmp(argv[i], "--depth") == 0 && i + 1 < argc) depth = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h1") == 0 && i + 1 < argc) h1 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--h2") == 0 && i + 1 < argc) h2 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--opt") == 0 && i + 1 < argc) use_adam = (strcmp(argv[++i], "adam") == 0);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--bs") == 0 && i + 1 < argc) bs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) epochs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--n-train") == 0 && i + 1 < argc) n_train = atoi(argv[++i]);
        else if (strcmp(argv[i], "--n-test") == 0 && i + 1 < argc) n_test = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }

    MLP net;
    uint64_t rng = seed ? seed : 1ULL;

    if (task == TASK_XOR8 || task == TASK_XOR6 || task == TASK_BIND2 || task == TASK_BIND_XOR) {
        Dataset tr, te;
        if (task == TASK_XOR8)          gen_xor8_split(&tr, &te, n_train, n_test, seed + 1000ULL);
        else if (task == TASK_XOR6)     gen_xor6_split(&tr, &te, n_train, n_test, seed + 1500ULL);
        else if (task == TASK_BIND2)    gen_bind2_split(&tr, &te, n_train, n_test, seed + 2000ULL);
        else                            gen_bind_xor_split(&tr, &te, n_train, n_test, seed + 2500ULL);

        mlp_init(&net, depth, tr.n_bits, h1, h2, use_adam, lr, seed);
        uint64_t t0 = now_ns();
        mlp_train(&net, &tr, epochs, bs, &rng);
        uint64_t train_ms = (now_ns() - t0) / 1000000ULL;

        int tr_acc = 0, te_acc = 0;
        double tr_bpt = 0.0, te_bpt = 0.0;
        uint64_t tr_ns = 0ULL, te_ns = 0ULL;
        mlp_eval(&net, &tr, &tr_acc, &tr_bpt, &tr_ns);
        mlp_eval(&net, &te, &te_acc, &te_bpt, &te_ns);

        printf("ARM=%s\n", arm);
        printf("TASK=%s\n", task == TASK_XOR8 ? "xor8" : (task == TASK_XOR6 ? "xor6" : (task == TASK_BIND2 ? "bind2" : "bind_xor")));
        printf("DEPTH=%d\n", depth);
        printf("OPT=%s\n", use_adam ? "adam" : "sgd");
        printf("MODEL_BYTES=%zu\n", mlp_param_bytes(&net));
        printf("TRAIN_ACC_X100=%d\n", tr_acc);
        printf("TEST_ACC_X100=%d\n",  te_acc);
        printf("TEST_BPT=%.6f\n",     te_bpt);
        printf("TEST_SAMPLES=%d\n",   te.n_samples);
        printf("EVAL_NS=%llu\n",      (unsigned long long)te_ns);
        printf("TRAIN_MS=%llu\n",     (unsigned long long)train_ms);

        dataset_free(&tr); dataset_free(&te);
        mlp_free(&net);
    } else {
        int cl_mode = (task == TASK_CL_SHARED) ? 1 : ((task == TASK_CL_DNF) ? 2 : ((task == TASK_CL_SH_DNF) ? 3 : 0));
        Dataset tr[3], te[3];
        for (int t = 0; t < 3; t++) {
            gen_cl_task(&tr[t], &te[t], cl_mode, t, n_train, n_test, seed + 3000ULL);
        }
        mlp_init(&net, depth, tr[0].n_bits, h1, h2, use_adam, lr, seed);

        int acc_mat[3][3];
        uint64_t eval_ns = 0ULL;
        uint64_t t0 = now_ns();
        for (int stage = 0; stage < 3; stage++) {
            mlp_train(&net, &tr[stage], epochs, bs, &rng);
            for (int et = 0; et < 3; et++) {
                double bpt = 0.0;
                uint64_t ns = 0ULL;
                mlp_eval(&net, &te[et], &acc_mat[stage][et], &bpt, &ns);
                if (stage == 2 && et == 0) eval_ns = ns;
            }
        }
        uint64_t train_ms = (now_ns() - t0) / 1000000ULL;

        printf("ARM=%s\n", arm);
        printf("TASK=%s\n", cl_mode == 0 ? "cl_logic" : (cl_mode == 1 ? "cl_shared" : (cl_mode == 2 ? "cl_dnf" : "cl_shared_dnf")));
        printf("DEPTH=%d\n", depth);
        printf("OPT=%s\n", use_adam ? "adam" : "sgd");
        printf("MODEL_BYTES=%zu\n", mlp_param_bytes(&net));
        printf("A_AFTER_A_X100=%d\n", acc_mat[0][0]);
        printf("A_AFTER_B_X100=%d\n", acc_mat[1][0]);
        printf("B_AFTER_B_X100=%d\n", acc_mat[1][1]);
        printf("A_AFTER_C_X100=%d\n", acc_mat[2][0]);
        printf("B_AFTER_C_X100=%d\n", acc_mat[2][1]);
        printf("C_AFTER_C_X100=%d\n", acc_mat[2][2]);
        printf("AVG_FINAL_X100=%d\n", (acc_mat[2][0] + acc_mat[2][1] + acc_mat[2][2]) / 3);
        printf("FORGET_A_X100=%d\n",  acc_mat[0][0] - acc_mat[2][0]);
        printf("TEST_SAMPLES=%d\n",   te[0].n_samples);
        printf("EVAL_NS=%llu\n",      (unsigned long long)eval_ns);
        printf("TRAIN_MS=%llu\n",     (unsigned long long)train_ms);

        for (int t = 0; t < 3; t++) { dataset_free(&tr[t]); dataset_free(&te[t]); }
        mlp_free(&net);
    }
    return 0;
}
