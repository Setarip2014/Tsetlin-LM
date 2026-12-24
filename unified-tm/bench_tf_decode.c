/*
 * bench_tf_decode.c — single-thread FP32 decode latency of the size-matched causal Transformer
 * (BASELINE ONLY: floating point is allowed here; the Tsetlin model itself is 0-FP).
 *
 * Same shapes as baseline_causal_transformer.py: V=8192, d=192, L=5, H=4, FFN=4d, tied embeddings,
 * ALiBi.  Steady-state decode with a full KV cache of W positions (sliding window), full softmax over
 * the vocabulary (needed to sample / score a token).  Weights are random: latency does not depend on
 * weight values.  Compiled with -O3 -march=native -ffast-math so GCC vectorises the FP32 loops (AVX2/FMA).
 *
 *   gcc -O3 -march=native -ffast-math bench_tf_decode.c -o bench_tf_decode -lm
 *   ./bench_tf_decode 512 ; ./bench_tf_decode 2048
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define V 8192
#define D 192
#define NL 5
#define NH 4
#define HD (D / NH)
#define FF (4 * D)

static float *rnd(size_t n, uint64_t *s) {
    float *p = (float *)aligned_alloc(64, ((n * sizeof(float) + 63) / 64) * 64);
    for (size_t i = 0; i < n; i++) {
        *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17;
        p[i] = ((float)(*s & 0xFFFF) / 65536.0f - 0.5f) * 0.04f;
    }
    return p;
}

static void matvec(const float *W, const float *b, const float *x, float *y, int out, int in) {
    for (int o = 0; o < out; o++) {
        const float *w = W + (size_t)o * in;
        float s = b ? b[o] : 0.0f;
        for (int i = 0; i < in; i++) s += w[i] * x[i];
        y[o] = s;
    }
}

static void layernorm(const float *x, float *y, const float *g, const float *b) {
    float m = 0, v = 0;
    for (int i = 0; i < D; i++) m += x[i];
    m /= D;
    for (int i = 0; i < D; i++) v += (x[i] - m) * (x[i] - m);
    v = 1.0f / sqrtf(v / D + 1e-5f);
    for (int i = 0; i < D; i++) y[i] = (x[i] - m) * v * g[i] + b[i];
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    int W = argc > 1 ? atoi(argv[1]) : 512;
    int N = argc > 2 ? atoi(argv[2]) : 2000;
    uint64_t s = 88172645463325252ULL;
    float *E = rnd((size_t)V * D, &s);
    float *Wqkv[NL], *bqkv[NL], *Wo[NL], *bo[NL], *W1[NL], *b1[NL], *W2[NL], *b2[NL];
    float *g1[NL], *be1[NL], *g2[NL], *be2[NL], *Kc[NL], *Vc[NL];
    for (int l = 0; l < NL; l++) {
        Wqkv[l] = rnd(3 * D * D, &s); bqkv[l] = rnd(3 * D, &s);
        Wo[l] = rnd(D * D, &s); bo[l] = rnd(D, &s);
        W1[l] = rnd(FF * D, &s); b1[l] = rnd(FF, &s);
        W2[l] = rnd(D * FF, &s); b2[l] = rnd(D, &s);
        g1[l] = rnd(D, &s); be1[l] = rnd(D, &s); g2[l] = rnd(D, &s); be2[l] = rnd(D, &s);
        Kc[l] = rnd((size_t)W * D, &s); Vc[l] = rnd((size_t)W * D, &s);   /* full cache (steady state) */
    }
    float *gf = rnd(D, &s), *bf = rnd(D, &s);
    float slope[NH];
    for (int h = 0; h < NH; h++) slope[h] = powf(2.0f, -8.0f * (h + 1) / NH);
    float x[D], hbuf[D], qkv[3 * D], att[D], ff[FF], *sc = (float *)malloc(sizeof(float) * W);
    float *logits = (float *)malloc(sizeof(float) * V);
    int tok = 1, head = 0;
    double sink = 0;
    double t0 = 0;
    for (int it = 0; it < N + 50; it++) {
        if (it == 50) t0 = now_s();
        memcpy(x, E + (size_t)tok * D, sizeof(x));
        for (int l = 0; l < NL; l++) {
            layernorm(x, hbuf, g1[l], be1[l]);
            matvec(Wqkv[l], bqkv[l], hbuf, qkv, 3 * D, D);
            memcpy(Kc[l] + (size_t)head * D, qkv + D, D * sizeof(float));
            memcpy(Vc[l] + (size_t)head * D, qkv + 2 * D, D * sizeof(float));
            for (int h = 0; h < NH; h++) {
                const float *q = qkv + h * HD;
                float mx = -1e30f;
                for (int j = 0; j < W; j++) {
                    const float *k = Kc[l] + (size_t)j * D + h * HD;
                    float a = 0;
                    for (int i = 0; i < HD; i++) a += q[i] * k[i];
                    int dist = (head - j + W) % W;
                    a = a * 0.14433756f - slope[h] * (float)dist;
                    sc[j] = a;
                    if (a > mx) mx = a;
                }
                float z = 0;
                for (int j = 0; j < W; j++) { sc[j] = expf(sc[j] - mx); z += sc[j]; }
                float *o = att + h * HD;
                for (int i = 0; i < HD; i++) o[i] = 0;
                for (int j = 0; j < W; j++) {
                    const float *v = Vc[l] + (size_t)j * D + h * HD;
                    float p = sc[j] / z;
                    for (int i = 0; i < HD; i++) o[i] += p * v[i];
                }
            }
            matvec(Wo[l], bo[l], att, hbuf, D, D);
            for (int i = 0; i < D; i++) x[i] += hbuf[i];
            layernorm(x, hbuf, g2[l], be2[l]);
            matvec(W1[l], b1[l], hbuf, ff, FF, D);
            for (int i = 0; i < FF; i++) ff[i] = 0.5f * ff[i] * (1.0f + tanhf(0.7978845608f * (ff[i] + 0.044715f * ff[i] * ff[i] * ff[i])));
            matvec(W2[l], b2[l], ff, hbuf, D, FF);
            for (int i = 0; i < D; i++) x[i] += hbuf[i];
        }
        layernorm(x, hbuf, gf, bf);
        matvec(E, NULL, hbuf, logits, V, D);
        float mx = -1e30f; int am = 0;
        for (int v = 0; v < V; v++) if (logits[v] > mx) { mx = logits[v]; am = v; }
        float z = 0;
        for (int v = 0; v < V; v++) z += expf(logits[v] - mx);
        sink += z;
        tok = (am + it) % V;
        head = (head + 1) % W;
    }
    double us = (now_s() - t0) * 1e6 / N;
    printf("{\"W\": %d, \"us_per_tok\": %.2f, \"params_fp32_mib\": %.2f, \"sink\": %.3g}\n", W, us,
           (double)(V * D + NL * (3 * D * D + 3 * D + D * D + D + 2 * FF * D + FF + D + 4 * D) + 2 * D) * 4 / 1048576.0, sink);
    return 0;
}
