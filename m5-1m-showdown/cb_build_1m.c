/*
 * cb_build_1m.c — Portable (Apple Silicon arm64 + x86_64) Strictly 0-FP Reflective SimHash
 *                 Concept Codebook Builder for BPE & Word Vocabularies (V <= 8192).
 *
 * Uses empirical unigram frequency rank (instead of assuming token IDs are frequency-sorted)
 * so SentencePiece BPE vocabularies (where IDs 4..259 are byte fallbacks) get clean stop-piece
 * weighting and crisp semantic binary codes for the concept-sorted output tree.
 *
 * Writes CB51-format codebook: header {0x43423531U, V, M} followed by V * (M/64) uint64_t words.
 *
 * Compile (macOS Apple Silicon or Linux):
 *   cc -O3 -std=c99 -Wall -Wextra -Werror -pthread cb_build_1m.c -o cb_build_1m
 */

#define _POSIX_C_SOURCE 200809L

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_V    8192
#define MAX_M    1024
#define MAX_MW   16
#define MAX_K    64
#define MAX_RINZ 32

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

static void *xalloc(size_t n) {
    void *p = calloc(1, n ? n : 1);
    if (!p) { fprintf(stderr, "OOM %zu\n", n); exit(1); }
    return p;
}

static uint32_t ilg2_q8(uint64_t x) {
    if (x == 0) return 0;
    int e = 63 - __builtin_clzll(x);
    uint64_t m = (e >= 30) ? (x >> (e - 30)) : (x << (30 - e));
    uint32_t frac = 0;
    for (int b = 7; b >= 0; b--) {
        m = (m * m) >> 30;
        if (m >= (2ULL << 30)) { m >>= 1; frac |= 1U << b; }
    }
    return (uint32_t)e * 256U + frac;
}

static inline int ilg2_p1(uint32_t x) { return x == 0 ? 0 : (32 - __builtin_clz(x)); }

static inline int rank_weight(uint32_t r) {
    if (r < 24U) return 1;
    if (r < 96U) return 2;
    if (r < 320U) return 4;
    if (r < 1024U) return 6;
    return 8;
}

static inline void bset(uint64_t *b, int i) { b[i >> 6] |= 1ULL << (i & 63); }

static void topk_seg(const int64_t *s, int off, int len, int k, uint64_t *bits) {
    if (k <= 0 || k > MAX_K) return;
    int64_t tv[MAX_K];
    int ti[MAX_K];
    int64_t mv = -(int64_t)0x7FFFFFFFFFFFFFFF;
    for (int r = 0; r < k; r++) { tv[r] = mv; ti[r] = -1; }
    int mp = 0;
    for (int i = 0; i < len; i++) {
        int64_t v = s[off + i];
        if (v > mv) {
            tv[mp] = v; ti[mp] = off + i;
            mv = tv[0]; mp = 0;
            for (int r = 1; r < k; r++) if (tv[r] < mv) { mv = tv[r]; mp = r; }
        }
    }
    for (int r = 0; r < k; r++) if (ti[r] >= 0) bset(bits, ti[r]);
}

typedef struct {
    int tid, nt, V, M, K, half, win, rinz;
    const uint16_t *tok;
    size_t ntok;
    uint32_t *co_bag;
    uint32_t *co_loc;
    const uint32_t *uni;
    const uint32_t *rank;
    const uint32_t *log_u;
    uint32_t log_tot;
    const uint16_t *ri_idx;
    const int8_t *ri_sgn;
    uint64_t (*codes)[MAX_MW];
} CBJob;

static void *worker_count(void *arg) {
    CBJob *j = (CBJob *)arg;
    int V = j->V, win = j->win;
    int r0 = (j->tid * V) / j->nt;
    int r1 = ((j->tid + 1) * V) / j->nt;
    const uint16_t *tok = j->tok;
    size_t n = j->ntok;
    for (size_t i = 0; i < n; i++) {
        int w = (int)tok[i];
        if (w < r0 || w >= r1) continue;
        uint32_t *rb = j->co_bag + (size_t)w * (size_t)V;
        uint32_t *rl = j->co_loc + (size_t)w * (size_t)V;
        for (int d = 1; d <= win; d++) {
            if (i >= (size_t)d) {
                int c = (int)tok[i - (size_t)d];
                if (c < V) {
                    if (d <= 2) rl[c]++;
                    rb[c] += (uint32_t)(win + 1 - d);
                }
            }
            if (i + (size_t)d < n) {
                int c = (int)tok[i + (size_t)d];
                if (c < V) {
                    if (d <= 2) rl[c]++;
                    rb[c] += (uint32_t)(win + 1 - d);
                }
            }
        }
    }
    return NULL;
}

static void *worker_project(void *arg) {
    CBJob *j = (CBJob *)arg;
    int V = j->V, M = j->M, K = j->K, half = j->half, rinz = j->rinz;
    int mw = M >> 6;
    int r0 = (j->tid * V) / j->nt;
    int r1 = ((j->tid + 1) * V) / j->nt;
    int64_t sc[MAX_M];

    for (int v = r0; v < r1; v++) {
        memset(sc, 0, (size_t)M * sizeof(int64_t));
        uint32_t lu = j->log_u[v];
        const uint32_t *rb = j->co_bag + (size_t)v * (size_t)V;
        const uint32_t *rl = j->co_loc + (size_t)v * (size_t)V;
        for (int c = 0; c < V; c++) {
            uint32_t cb = rb[c];
            if (cb > 0) {
                int64_t pmi = (int64_t)ilg2_q8(cb) + (int64_t)j->log_tot - (int64_t)lu - (int64_t)j->log_u[c];
                if (pmi > 0) {
                    int64_t w = (pmi * (int64_t)ilg2_p1(cb) * (int64_t)rank_weight(j->rank[c])) >> 4;
                    const uint16_t *idx = j->ri_idx + (size_t)c * (size_t)rinz;
                    const int8_t *sgn = j->ri_sgn + (size_t)c * (size_t)rinz;
                    for (int t = 0; t < rinz; t++) sc[idx[t]] += (int64_t)sgn[t] * w;
                }
            }
            uint32_t cl = rl[c];
            if (cl > 0) {
                int64_t pmi = (int64_t)ilg2_q8(cl) + (int64_t)j->log_tot - (int64_t)lu - (int64_t)j->log_u[c];
                if (pmi > 0) {
                    int64_t w = (pmi * (int64_t)ilg2_p1(cl) * (int64_t)rank_weight(j->rank[c])) >> 4;
                    const uint16_t *idx = j->ri_idx + (size_t)(V + c) * (size_t)rinz;
                    const int8_t *sgn = j->ri_sgn + (size_t)(V + c) * (size_t)rinz;
                    for (int t = 0; t < rinz; t++) sc[half + idx[t]] += (int64_t)sgn[t] * w;
                }
            }
        }
        memset(j->codes[v], 0, (size_t)mw * sizeof(uint64_t));
        topk_seg(sc, 0, half, K >> 1, j->codes[v]);
        topk_seg(sc, half, half, K >> 1, j->codes[v]);
        /* Fallback deterministic sparse bits for ultra-rare/unused byte tokens */
        int pop = 0;
        for (int w = 0; w < mw; w++) pop += __builtin_popcountll(j->codes[v][w]);
        if (pop < K) {
            uint64_t st = 0x517CC1B727220A95ULL ^ ((uint64_t)v * 0x9E3779B97F4A7C15ULL);
            while (pop < K) {
                int b = (int)(splitmix64_next(&st) % (uint64_t)M);
                if (!((j->codes[v][b >> 6] >> (b & 63)) & 1ULL)) {
                    bset(j->codes[v], b);
                    pop++;
                }
            }
        }
    }
    return NULL;
}

typedef struct { uint32_t cnt; int id; } Pair;
static int cmp_pair_desc(const void *a, const void *b) {
    const Pair *pa = (const Pair *)a, *pb = (const Pair *)b;
    if (pa->cnt != pb->cnt) return (pa->cnt < pb->cnt) ? 1 : -1;
    return pa->id - pb->id;
}

int main(int argc, char **argv) {
    const char *data_p = "data/train_chat.u16", *save_p = "data/cb_chat2048.bin";
    int V = 2048, M = 512, K = 32, win = 5, nt = 4;
    size_t max_tok = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (!strcmp(a, "--data") && v) { data_p = v; i++; }
        else if (!strcmp(a, "--save") && v) { save_p = v; i++; }
        else if (!strcmp(a, "--V") && v) { V = atoi(v); i++; }
        else if (!strcmp(a, "--M") && v) { M = atoi(v); i++; }
        else if (!strcmp(a, "--K") && v) { K = atoi(v); i++; }
        else if (!strcmp(a, "--win") && v) { win = atoi(v); i++; }
        else if (!strcmp(a, "--threads") && v) { nt = atoi(v); i++; }
        else if (!strcmp(a, "--max-tok") && v) { max_tok = (size_t)strtoull(v, NULL, 10); i++; }
        else { fprintf(stderr, "Unknown arg %s\n", a); return 1; }
    }
    if (V < 64 || V > MAX_V || M < 64 || M > MAX_M || (M & 63) || K < 4 || K > MAX_K || nt < 1 || nt > 64) {
        fprintf(stderr, "Invalid params V=%d M=%d K=%d nt=%d\n", V, M, K, nt);
        return 1;
    }

    uint64_t t0 = now_ns();
    FILE *fp = fopen(data_p, "rb");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", data_p); return 1; }
    fseek(fp, 0, SEEK_END);
    size_t fsz = (size_t)ftell(fp);
    fseek(fp, 0, SEEK_SET);
    size_t ntok = fsz / 2;
    if (max_tok > 0 && ntok > max_tok) ntok = max_tok;
    uint16_t *tok = (uint16_t *)xalloc(ntok * 2);
    if (fread(tok, 2, ntok, fp) != ntok) { fprintf(stderr, "Short read %s\n", data_p); return 1; }
    fclose(fp);

    uint32_t *uni = (uint32_t *)xalloc((size_t)V * 4);
    for (size_t i = 0; i < ntok; i++) if (tok[i] < (uint16_t)V) uni[tok[i]]++;

    Pair *ps = (Pair *)xalloc((size_t)V * sizeof(Pair));
    for (int v = 0; v < V; v++) { ps[v].cnt = uni[v]; ps[v].id = v; }
    qsort(ps, (size_t)V, sizeof(Pair), cmp_pair_desc);
    uint32_t *rank = (uint32_t *)xalloc((size_t)V * 4);
    uint32_t *log_u = (uint32_t *)xalloc((size_t)V * 4);
    for (int r = 0; r < V; r++) rank[ps[r].id] = (uint32_t)r;
    for (int v = 0; v < V; v++) log_u[v] = ilg2_q8(uni[v] ? uni[v] : 1U);
    uint32_t log_tot = ilg2_q8(ntok > 0 ? ntok : 1U);
    free(ps);

    uint32_t *co_bag = (uint32_t *)xalloc((size_t)V * (size_t)V * 4);
    uint32_t *co_loc = (uint32_t *)xalloc((size_t)V * (size_t)V * 4);

    int half = M >> 1, rinz = (half >= 512) ? 16 : 8;
    uint16_t *ri_idx = (uint16_t *)xalloc((size_t)(2 * V) * (size_t)rinz * 2);
    int8_t *ri_sgn = (int8_t *)xalloc((size_t)(2 * V) * (size_t)rinz);
    uint64_t st = 0xC0DEBABE12345678ULL;
    for (int r = 0; r < 2 * V; r++) {
        for (int t = 0; t < rinz; t++) {
            uint64_t z = splitmix64_next(&st);
            ri_idx[(size_t)r * (size_t)rinz + (size_t)t] = (uint16_t)(z % (uint64_t)half);
            ri_sgn[(size_t)r * (size_t)rinz + (size_t)t] = (z & (1ULL << 40)) ? 1 : -1;
        }
    }

    uint64_t (*codes)[MAX_MW] = (uint64_t (*)[MAX_MW])xalloc((size_t)V * MAX_MW * 8);
    pthread_t *ths = (pthread_t *)xalloc((size_t)nt * sizeof(pthread_t));
    CBJob *jobs = (CBJob *)xalloc((size_t)nt * sizeof(CBJob));
    for (int t = 0; t < nt; t++) {
        jobs[t].tid = t; jobs[t].nt = nt; jobs[t].V = V; jobs[t].M = M; jobs[t].K = K;
        jobs[t].half = half; jobs[t].win = win; jobs[t].rinz = rinz;
        jobs[t].tok = tok; jobs[t].ntok = ntok;
        jobs[t].co_bag = co_bag; jobs[t].co_loc = co_loc;
        jobs[t].uni = uni; jobs[t].rank = rank; jobs[t].log_u = log_u; jobs[t].log_tot = log_tot;
        jobs[t].ri_idx = ri_idx; jobs[t].ri_sgn = ri_sgn; jobs[t].codes = codes;
    }

    for (int t = 0; t < nt; t++) pthread_create(&ths[t], NULL, worker_count, &jobs[t]);
    for (int t = 0; t < nt; t++) pthread_join(ths[t], NULL);
    for (int t = 0; t < nt; t++) pthread_create(&ths[t], NULL, worker_project, &jobs[t]);
    for (int t = 0; t < nt; t++) pthread_join(ths[t], NULL);

    FILE *out = fopen(save_p, "wb");
    if (!out) { fprintf(stderr, "Cannot write %s\n", save_p); return 1; }
    uint32_t hdr[3] = { 0x43423531U, (uint32_t)V, (uint32_t)M };
    fwrite(hdr, 4, 3, out);
    int mw = M >> 6;
    for (int v = 0; v < V; v++) fwrite(codes[v], 8, (size_t)mw, out);
    fclose(out);

    uint64_t h = 14695981039346656037ULL;
    for (int v = 0; v < V; v++)
        for (int w = 0; w < mw; w++) { h ^= codes[v][w]; h *= 1099511628211ULL; }
    uint64_t ms = (now_ns() - t0) / 1000000ULL;
    fprintf(stderr, "[cb_build_1m] V=%d M=%d K=%d ntok=%zu threads=%d time=%llums hash=0x%016llx -> %s\n",
            V, M, K, ntok, nt, (unsigned long long)ms, (unsigned long long)h, save_p);

    free(jobs); free(ths); free(codes); free(ri_sgn); free(ri_idx);
    free(co_loc); free(co_bag); free(log_u); free(rank); free(uni); free(tok);
    return 0;
}
