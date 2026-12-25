/*
 * bench_tf_decode_scale.c — Single-Thread CPU Decode Latency Benchmark for Modern Causal Transformers
 *                           (RMSNorm + SwiGLU + RoPE + KV Cache + Tied Output Projection, FP32 & BF16)
 *
 * BASELINE ONLY (floating point is allowed here; Tsetlin LM is strictly 0-FP).
 * Supports exact 14 MiB / 64 MiB / 256 MiB size-matched presets in BOTH FP32 and BF16 weight parity
 * at V in {8192, 16384, 32768} and W in {512, 2048, 4096} for cold-DRAM head-to-head comparison.
 *
 * Compile: gcc -O3 -march=native -ffast-math bench_tf_decode_scale.c -o bench_tf_decode_scale -lm
 * Usage:   ./bench_tf_decode_scale --V 16384 --d 640 --L 12 --H 10 --W 4096 --N 40 --bf16 0
 */

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline float bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)b << 16;
    return v.f;
}

static inline uint16_t f32_to_bf16(float f) {
    union { uint32_t u; float f; } v;
    v.f = f;
    return (uint16_t)(v.u >> 16);
}

static void *xalloc64(size_t nbytes) {
    size_t sz = ((nbytes + 63) / 64) * 64;
    if (!sz) sz = 64;
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0 || !p) { fprintf(stderr, "OOM %zu\n", sz); exit(1); }
    memset(p, 0, sz);
    return p;
}

static float *rnd_f32(size_t n, uint64_t *s) {
    float *p = (float *)xalloc64(n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17;
        p[i] = ((float)(*s & 0xFFFFU) / 65536.0f - 0.5f) * 0.04f;
    }
    return p;
}

static uint16_t *rnd_bf16(size_t n, uint64_t *s) {
    uint16_t *p = (uint16_t *)xalloc64(n * sizeof(uint16_t));
    for (size_t i = 0; i < n; i++) {
        *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17;
        float v = ((float)(*s & 0xFFFFU) / 65536.0f - 0.5f) * 0.04f;
        p[i] = f32_to_bf16(v);
    }
    return p;
}

static void matvec_f32(const float *W, const float *x, float *y, int out, int in) {
    for (int o = 0; o < out; o++) {
        const float *w = W + (size_t)o * (size_t)in;
        float s = 0.0f;
        for (int i = 0; i < in; i++) s += w[i] * x[i];
        y[o] = s;
    }
}

static void matvec_bf16(const uint16_t *W, const float *x, float *y, int out, int in) {
    for (int o = 0; o < out; o++) {
        const uint16_t *w = W + (size_t)o * (size_t)in;
        float s = 0.0f;
        for (int i = 0; i < in; i++) s += bf16_to_f32(w[i]) * x[i];
        y[o] = s;
    }
}

static void rmsnorm(const float *x, float *y, const float *g, int D) {
    float ss = 0.0f;
    for (int i = 0; i < D; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)D + 1e-6f);
    for (int i = 0; i < D; i++) y[i] = x[i] * inv * g[i];
}

static void apply_rope(float *vec, int H, int HD, int pos, const float *inv_freq) {
    int half = HD / 2;
    for (int h = 0; h < H; h++) {
        float *v = vec + h * HD;
        for (int i = 0; i < half; i++) {
            float ang = (float)pos * inv_freq[i];
            float cs = cosf(ang), sn = sinf(ang);
            float x0 = v[i], x1 = v[i + half];
            v[i]        = x0 * cs - x1 * sn;
            v[i + half] = x0 * sn + x1 * cs;
        }
    }
}

int main(int argc, char **argv) {
    int V = 16384, D = 192, NL = 5, NH = 4, FF = 0, W = 2048, N = 0, bf16 = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--V") && i + 1 < argc) V = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--d") && i + 1 < argc) D = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--L") && i + 1 < argc) NL = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--H") && i + 1 < argc) NH = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ff") && i + 1 < argc) FF = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--W") && i + 1 < argc) W = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--N") && i + 1 < argc) N = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bf16") && i + 1 < argc) bf16 = atoi(argv[++i]);
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 1; }
    }
    if (FF <= 0) FF = (((8 * D) / 3 + 63) / 64) * 64;
    int HD = D / NH;
    /* Exact parameter count: tied emb + L * (2 RMSNorm + qkv + o + SwiGLU(gate+up+down)) + final RMSNorm */
    size_t n_params = (size_t)V * (size_t)D +
                      (size_t)NL * ((size_t)2 * (size_t)D + (size_t)4 * (size_t)D * (size_t)D + (size_t)3 * (size_t)FF * (size_t)D) +
                      (size_t)D;
    double bytes_mib = (double)n_params * (bf16 ? 2.0 : 4.0) / 1048576.0;
    if (N <= 0) {
        if (bytes_mib < 25.0) N = 200;
        else if (bytes_mib < 100.0) N = 60;
        else N = 20;
    }

    uint64_t s = 88172645463325252ULL;
    float *E_f = bf16 ? NULL : rnd_f32((size_t)V * (size_t)D, &s);
    uint16_t *E_b = bf16 ? rnd_bf16((size_t)V * (size_t)D, &s) : NULL;

    float **Wqkv_f = (float **)xalloc64((size_t)NL * sizeof(float *));
    float **Wo_f   = (float **)xalloc64((size_t)NL * sizeof(float *));
    float **Wg_f   = (float **)xalloc64((size_t)NL * sizeof(float *));
    float **Wu_f   = (float **)xalloc64((size_t)NL * sizeof(float *));
    float **Wd_f   = (float **)xalloc64((size_t)NL * sizeof(float *));
    uint16_t **Wqkv_b = (uint16_t **)xalloc64((size_t)NL * sizeof(uint16_t *));
    uint16_t **Wo_b   = (uint16_t **)xalloc64((size_t)NL * sizeof(uint16_t *));
    uint16_t **Wg_b   = (uint16_t **)xalloc64((size_t)NL * sizeof(uint16_t *));
    uint16_t **Wu_b   = (uint16_t **)xalloc64((size_t)NL * sizeof(uint16_t *));
    uint16_t **Wd_b   = (uint16_t **)xalloc64((size_t)NL * sizeof(uint16_t *));
    float **g1 = (float **)xalloc64((size_t)NL * sizeof(float *));
    float **g2 = (float **)xalloc64((size_t)NL * sizeof(float *));
    float **Kc = (float **)xalloc64((size_t)NL * sizeof(float *));
    float **Vc = (float **)xalloc64((size_t)NL * sizeof(float *));

    for (int l = 0; l < NL; l++) {
        if (bf16) {
            Wqkv_b[l] = rnd_bf16((size_t)3 * D * D, &s);
            Wo_b[l]   = rnd_bf16((size_t)D * D, &s);
            Wg_b[l]   = rnd_bf16((size_t)FF * D, &s);
            Wu_b[l]   = rnd_bf16((size_t)FF * D, &s);
            Wd_b[l]   = rnd_bf16((size_t)D * FF, &s);
        } else {
            Wqkv_f[l] = rnd_f32((size_t)3 * D * D, &s);
            Wo_f[l]   = rnd_f32((size_t)D * D, &s);
            Wg_f[l]   = rnd_f32((size_t)FF * D, &s);
            Wu_f[l]   = rnd_f32((size_t)FF * D, &s);
            Wd_f[l]   = rnd_f32((size_t)D * FF, &s);
        }
        g1[l] = rnd_f32((size_t)D, &s);
        g2[l] = rnd_f32((size_t)D, &s);
        Kc[l] = rnd_f32((size_t)W * (size_t)D, &s);
        Vc[l] = rnd_f32((size_t)W * (size_t)D, &s);
    }
    float *gf = rnd_f32((size_t)D, &s);
    float *inv_freq = (float *)xalloc64((size_t)(HD / 2) * sizeof(float));
    for (int i = 0; i < HD / 2; i++) inv_freq[i] = powf(500000.0f, -2.0f * (float)i / (float)HD);

    float *x      = (float *)xalloc64((size_t)D * sizeof(float));
    float *hbuf   = (float *)xalloc64((size_t)D * sizeof(float));
    float *qkv    = (float *)xalloc64((size_t)3 * D * sizeof(float));
    float *att    = (float *)xalloc64((size_t)D * sizeof(float));
    float *ffg    = (float *)xalloc64((size_t)FF * sizeof(float));
    float *ffu    = (float *)xalloc64((size_t)FF * sizeof(float));
    float *sc     = (float *)xalloc64((size_t)W * sizeof(float));
    float *logits = (float *)xalloc64((size_t)V * sizeof(float));

    const float scale = 1.0f / sqrtf((float)HD);
    int tok = 1, head = 0, warmup = 5;
    double sink = 0.0, t0 = 0.0;

    for (int it = 0; it < N + warmup; it++) {
        if (it == warmup) t0 = now_s();
        if (bf16) {
            const uint16_t *er = E_b + (size_t)tok * (size_t)D;
            for (int i = 0; i < D; i++) x[i] = bf16_to_f32(er[i]);
        } else {
            memcpy(x, E_f + (size_t)tok * (size_t)D, (size_t)D * sizeof(float));
        }
        for (int l = 0; l < NL; l++) {
            rmsnorm(x, hbuf, g1[l], D);
            if (bf16) matvec_bf16(Wqkv_b[l], hbuf, qkv, 3 * D, D);
            else      matvec_f32(Wqkv_f[l], hbuf, qkv, 3 * D, D);
            apply_rope(qkv, NH, HD, it, inv_freq);
            apply_rope(qkv + D, NH, HD, it, inv_freq);
            memcpy(Kc[l] + (size_t)head * (size_t)D, qkv + D, (size_t)D * sizeof(float));
            memcpy(Vc[l] + (size_t)head * (size_t)D, qkv + 2 * D, (size_t)D * sizeof(float));
            for (int h = 0; h < NH; h++) {
                const float *q = qkv + h * HD;
                float mx = -1e30f;
                for (int j = 0; j < W; j++) {
                    const float *k = Kc[l] + (size_t)j * (size_t)D + h * HD;
                    float a = 0.0f;
                    for (int i = 0; i < HD; i++) a += q[i] * k[i];
                    a *= scale;
                    sc[j] = a;
                    if (a > mx) mx = a;
                }
                float z = 0.0f;
                for (int j = 0; j < W; j++) { sc[j] = expf(sc[j] - mx); z += sc[j]; }
                float invz = 1.0f / z;
                float *o = att + h * HD;
                for (int i = 0; i < HD; i++) o[i] = 0.0f;
                for (int j = 0; j < W; j++) {
                    const float *v = Vc[l] + (size_t)j * (size_t)D + h * HD;
                    float p = sc[j] * invz;
                    for (int i = 0; i < HD; i++) o[i] += p * v[i];
                }
            }
            if (bf16) matvec_bf16(Wo_b[l], att, hbuf, D, D);
            else      matvec_f32(Wo_f[l], att, hbuf, D, D);
            for (int i = 0; i < D; i++) x[i] += hbuf[i];

            rmsnorm(x, hbuf, g2[l], D);
            if (bf16) {
                matvec_bf16(Wg_b[l], hbuf, ffg, FF, D);
                matvec_bf16(Wu_b[l], hbuf, ffu, FF, D);
            } else {
                matvec_f32(Wg_f[l], hbuf, ffg, FF, D);
                matvec_f32(Wu_f[l], hbuf, ffu, FF, D);
            }
            for (int i = 0; i < FF; i++) {
                float g = ffg[i];
                float silu = g / (1.0f + expf(-g));
                ffg[i] = silu * ffu[i];
            }
            if (bf16) matvec_bf16(Wd_b[l], ffg, hbuf, D, FF);
            else      matvec_f32(Wd_f[l], ffg, hbuf, D, FF);
            for (int i = 0; i < D; i++) x[i] += hbuf[i];
        }
        rmsnorm(x, hbuf, gf, D);
        if (bf16) matvec_bf16(E_b, hbuf, logits, V, D);
        else      matvec_f32(E_f, hbuf, logits, V, D);
        float mx = -1e30f; int am = 0;
        for (int v = 0; v < V; v++) if (logits[v] > mx) { mx = logits[v]; am = v; }
        float z = 0.0f;
        for (int v = 0; v < V; v++) z += expf(logits[v] - mx);
        sink += z;
        tok = (am + it) % V;
        head = (head + 1) % W;
    }

    double us = (now_s() - t0) * 1e6 / (double)N;
    printf("{\"V\": %d, \"d\": %d, \"L\": %d, \"H\": %d, \"ff\": %d, \"W\": %d, \"bf16\": %d, \"params\": %zu, \"model_mib\": %.2f, \"us_per_tok\": %.2f, \"N\": %d, \"sink\": %.3g}\n",
           V, D, NL, NH, FF, W, bf16, n_params, bytes_mib, us, N, sink);
    return 0;
}
