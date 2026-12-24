/*
 * train_sgns_emb.c — Export pretrained FP32 SGNS (word2vec, D=64, V=8192)
 *                    embeddings from the exact 10M-word Wall 2 corpus so the
 *                    Wall 3 FP32 Self-Attention Transformer baseline starts
 *                    with the exact same unsupervised semantic prior as
 *                    cb_simhash2_10m.bin (100% fair head-to-head comparison).
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define VOCAB_SIZE 8192
#define EMB_D      64
#define NEG_SZ     (1 << 20)
#define SIG_LUT_N  2048

static inline uint64_t splitmix64(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint64_t xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

int main(int argc, char **argv) {
    const char *corpus_path = "concept-tm/data/train_words.u16";
    const char *counts_path = "concept-tm/data/word_counts.u32";
    const char *out_path    = "kv-attn-tm/data/emb_sgns_d64.bin";
    int epochs = 2;
    size_t max_toks = 10000000;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--epochs") && i + 1 < argc) epochs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-toks") && i + 1 < argc) max_toks = (size_t)atoll(argv[++i]);
    }

    FILE *fc = fopen(counts_path, "rb");
    if (!fc) { fprintf(stderr, "Cannot open %s\n", counts_path); return 1; }
    uint32_t counts[VOCAB_SIZE];
    if (fread(counts, sizeof(uint32_t), VOCAB_SIZE, fc) != VOCAB_SIZE) return 1;
    fclose(fc);

    FILE *ft = fopen(corpus_path, "rb");
    if (!ft) { fprintf(stderr, "Cannot open %s\n", corpus_path); return 1; }
    fseek(ft, 0, SEEK_END);
    size_t n_toks = (size_t)ftell(ft) / sizeof(uint16_t);
    rewind(ft);
    if (n_toks > max_toks) n_toks = max_toks;
    uint16_t *toks = (uint16_t *)malloc(n_toks * sizeof(uint16_t));
    if (fread(toks, sizeof(uint16_t), n_toks, ft) != n_toks) return 1;
    fclose(ft);

    float *W_in  = (float *)calloc((size_t)VOCAB_SIZE * EMB_D, sizeof(float));
    float *W_out = (float *)calloc((size_t)VOCAB_SIZE * EMB_D, sizeof(float));
    uint16_t *neg_tbl = (uint16_t *)malloc(NEG_SZ * sizeof(uint16_t));
    float keep_p[VOCAB_SIZE];
    float sig_lut[SIG_LUT_N + 1];
    for (int i = 0; i <= SIG_LUT_N; i++) {
        float x = -6.0f + 12.0f * (float)i / (float)SIG_LUT_N;
        sig_lut[i] = 1.0f / (1.0f + expf(-x));
    }

    uint64_t rng = 0x564E53643634ULL;
    for (size_t i = 0; i < (size_t)VOCAB_SIZE * EMB_D; i++) {
        float u = (float)(splitmix64(&rng) >> 40) / (float)(1ULL << 24);
        W_in[i] = (u - 0.5f) / (float)EMB_D;
    }

    double tot = 0.0, pow_sum = 0.0;
    for (int v = 2; v < VOCAB_SIZE; v++) {
        tot += (double)counts[v];
        pow_sum += pow((double)counts[v] + 1.0, 0.75);
    }
    keep_p[0] = keep_p[1] = 0.0f;
    for (int v = 2; v < VOCAB_SIZE; v++) {
        double f = (double)(counts[v] + 1U) / tot;
        double kp = (sqrt(f / 1e-4) + 1.0) * (1e-4 / f);
        keep_p[v] = (kp > 1.0) ? 1.0f : (float)kp;
    }
    int vi = 2;
    double cum = pow((double)counts[2] + 1.0, 0.75) / pow_sum;
    for (int i = 0; i < NEG_SZ; i++) {
        double p = (double)i / (double)NEG_SZ;
        while (p > cum && vi + 1 < VOCAB_SIZE) {
            vi++;
            cum += pow((double)counts[vi] + 1.0, 0.75) / pow_sum;
        }
        neg_tbl[i] = (uint16_t)vi;
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    float lr0 = 0.025f;
    double total_steps = (double)epochs * (double)n_toks;
    double step = 0.0;
    uint64_t xst = 0xCAFEBABE12345679ULL;

    for (int ep = 0; ep < epochs; ep++) {
        for (size_t i = 0; i < n_toks; i++) {
            step += 1.0;
            uint16_t w = toks[i];
            if (w < 2) continue;
            float u = (float)(xorshift64(&xst) >> 40) / (float)(1ULL << 24);
            if (u > keep_p[w]) continue;

            float lr = lr0 * (float)(1.0 - step / (total_steps + 1.0));
            if (lr < lr0 * 0.0005f) lr = lr0 * 0.0005f;
            int win = 1 + (int)(xorshift64(&xst) % 4);
            float *wi = W_in + (size_t)w * EMB_D;

            for (int off = -win; off <= win; off++) {
                if (off == 0) continue;
                long j = (long)i + off;
                if (j < 0 || (size_t)j >= n_toks) continue;
                uint16_t c = toks[j];
                if (c < 2) continue;

                float grad[EMB_D];
                memset(grad, 0, sizeof(grad));
                for (int k = 0; k < 6; k++) {
                    uint16_t target = (k == 0) ? c : neg_tbl[xorshift64(&xst) & (NEG_SZ - 1)];
                    if (k > 0 && target == c) continue;
                    float label = (k == 0) ? 1.0f : 0.0f;
                    float *wo = W_out + (size_t)target * EMB_D;
                    float dot = 0.0f;
                    for (int d = 0; d < EMB_D; d++) dot += wi[d] * wo[d];
                    float sig;
                    if (dot <= -6.0f) sig = 0.0f;
                    else if (dot >= 6.0f) sig = 1.0f;
                    else sig = sig_lut[(int)((dot + 6.0f) * (SIG_LUT_N / 12.0f))];
                    float g = (label - sig) * lr;
                    for (int d = 0; d < EMB_D; d++) {
                        grad[d] += g * wo[d];
                        wo[d] += g * wi[d];
                    }
                }
                for (int d = 0; d < EMB_D; d++) wi[d] += grad[d];
            }
        }
    }

    /* L2-normalize embeddings cleanly (standard for cosine/dot-product attention) */
    for (int v = 0; v < VOCAB_SIZE; v++) {
        float *wi = W_in + (size_t)v * EMB_D;
        float n2 = 1e-12f;
        for (int d = 0; d < EMB_D; d++) n2 += wi[d] * wi[d];
        float inv = 1.0f / sqrtf(n2);
        for (int d = 0; d < EMB_D; d++) wi[d] *= inv;
    }

    FILE *fo = fopen(out_path, "wb");
    if (!fo) { fprintf(stderr, "Cannot write %s\n", out_path); return 1; }
    uint32_t hdr[3] = { 0x454D4246U, VOCAB_SIZE, EMB_D }; /* "EMBF" */
    fwrite(hdr, sizeof(uint32_t), 3, fo);
    fwrite(W_in, sizeof(float), (size_t)VOCAB_SIZE * EMB_D, fo);
    fclose(fo);

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double sec = (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec);
    printf("Saved %s (V=%d, D=%d, %.2f MiB) in %.1fs\n",
           out_path, VOCAB_SIZE, EMB_D, (double)(VOCAB_SIZE * EMB_D * 4) / 1048576.0, sec);
    free(toks); free(W_in); free(W_out); free(neg_tbl);
    return 0;
}
