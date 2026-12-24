/*
 * concept_tm.c — Wall 2 Kill-Test: Pure-Integer Distributional Concept Bitboards
 *                (0 FP, 0 backprop, 0 Adam, 0 BPTT)
 *
 * Modes:
 *   --mode raw_hv          : Orthogonal random 32-of-512 word bitboards (null control)
 *   --mode simhash         : Online 0-FP Distributional Random-Indexing / SimHash (256 syntactic + 256 topical)
 *   --mode tm_contrastive  : Anchor-free Pure-Tsetlin local contrastive bitboard learning
 *   --mode tm_ctx          : Dual-Key Sparse MoE Pure-Tsetlin Contextual Concept Encoder (~4.64 MiB)
 *                            predicting 32-of-512 concept bitboards from raw context alone (causal or masked)
 *
 * Built-in 0-FP Evaluation Suites:
 *   - Test 1: Frequency-matched Synonym AUROC/POPCNT/Recall@10/50, Zero-Word-Overlap Paraphrases,
 *             Polysemy Sense Disambiguation, and 1-core encode latency (us/tok)
 *   - Test 2: Zero-Shot Synonym Transfer (8-class real-sentence Pure-Tsetlin classifier +
 *             6-class 2-slot Compositional Rule Transfer, 0% word overlap between Train A and Test B)
 *   - Test 3: Continual Concept Retention (Domain A -> B -> C, zero task IDs, zero replay buffer)
 *
 * Compile:
 *   gcc -O3 -std=c99 -Wall -Wextra -Werror -march=native concept_tm.c -o concept_tm
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define VOCAB_SIZE     8192
#define CONCEPT_M      512
#define CONCEPT_WORDS  8     /* 512 / 64 */
#define CONCEPT_HALF   256
#define CONCEPT_K      32
#define CONCEPT_K_HALF 16

#define HV_DIM         2048
#define SENTINEL_IDX   HV_DIM
#define ROW_STRIDE     (HV_DIM + 32)
#define CLAUSE_L       16
#define MAX_BUCKETS    64
#define MAX_C_POOL     512
#define RI_NZ          16    /* sparse non-zero +-1 entries per random index vector half */

#define MAX_SYN_PAIRS  1024
#define MAX_PARA_PAIRS 256
#define MAX_POLY_PAIRS 32
#define MAX_CATS       8
#define MAX_CAT_WORDS  32
#define MAX_SENT_EX    12000

#define MODE_RAW_HV         0
#define MODE_SIMHASH        1
#define MODE_TM_CONTRASTIVE 2
#define MODE_TM_CTX         3

/* ---------- Pure-Integer Timing & PRNG ---------- */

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
    return x * 2685821657736338717ULL;
}

static void *alloc_aligned_zero(size_t align, size_t nbytes) {
    void *p = NULL;
    size_t sz = ((nbytes + align - 1ULL) / align) * align;
    if (sz == 0) sz = align;
    if (posix_memalign(&p, align, sz) != 0 || !p) {
        fprintf(stderr, "OOM requesting %zu bytes\n", sz);
        exit(1);
    }
    memset(p, 0, sz);
    return p;
}

static inline int popcnt512_and(const uint64_t a[CONCEPT_WORDS], const uint64_t b[CONCEPT_WORDS]) {
    int s = 0;
    for (int w = 0; w < CONCEPT_WORDS; w++) s += __builtin_popcountll(a[w] & b[w]);
    return s;
}

static inline int popcnt512(const uint64_t a[CONCEPT_WORDS]) {
    int s = 0;
    for (int w = 0; w < CONCEPT_WORDS; w++) s += __builtin_popcountll(a[w]);
    return s;
}

static inline void bit512_set(uint64_t bits[CONCEPT_WORDS], int idx) {
    bits[idx >> 6] |= (1ULL << (idx & 63));
}

static inline int bit512_get(const uint64_t bits[CONCEPT_WORDS], int idx) {
    return (int)((bits[idx >> 6] >> (idx & 63)) & 1ULL);
}

/* Select exact Top-K indices from int32 scores[offset .. offset+len-1] into bits */
static void select_topk_seg(const int32_t *scores, int offset, int len, int k, uint64_t bits[CONCEPT_WORDS]) {
    int32_t top_v[32];
    int     top_i[32];
    for (int r = 0; r < k; r++) { top_v[r] = -2147483647; top_i[r] = -1; }
    int32_t min_v = -2147483647;
    int min_p = 0;
    for (int i = 0; i < len; i++) {
        int32_t v = scores[offset + i];
        if (v > min_v) {
            top_v[min_p] = v;
            top_i[min_p] = offset + i;
            min_v = top_v[0];
            min_p = 0;
            for (int r = 1; r < k; r++) {
                if (top_v[r] < min_v) { min_v = top_v[r]; min_p = r; }
            }
        }
    }
    for (int r = 0; r < k; r++) {
        if (top_i[r] >= 0) bit512_set(bits, top_i[r]);
    }
}

static void scores_to_code_split(const int32_t scores[CONCEPT_M], uint64_t bits[CONCEPT_WORDS]) {
    memset(bits, 0, CONCEPT_WORDS * sizeof(uint64_t));
    select_topk_seg(scores, 0,            CONCEPT_HALF, CONCEPT_K_HALF, bits);
    select_topk_seg(scores, CONCEPT_HALF, CONCEPT_HALF, CONCEPT_K_HALF, bits);
}

static void scores_to_code_global(const int32_t scores[CONCEPT_M], uint64_t bits[CONCEPT_WORDS]) {
    memset(bits, 0, CONCEPT_WORDS * sizeof(uint64_t));
    select_topk_seg(scores, 0, CONCEPT_M, CONCEPT_K, bits);
}

/* ---------- Pure-Integer File Loaders ---------- */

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
    if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", path); return -1; }
    if (fread(dst, sizeof(uint32_t), n, f) != n) { fclose(f); return -1; }
    fclose(f);
    return 0;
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

/* ---------- Pure-Integer Rank Informative Weight ---------- */

/* Since vocab IDs 2..8191 are sorted by descending frequency, ID IS exact frequency rank! */
static inline int ctx_weight_bag(uint16_t tok) {
    if (tok < 24U)   return 0; /* ultra-stop words skipped in topical bag */
    if (tok < 80U)   return 1;
    if (tok < 256U)  return 2;
    if (tok < 1024U) return 4;
    if (tok < 3072U) return 6;
    return 8;
}

static inline int ctx_weight_local(uint16_t tok) {
    if (tok < 2U)    return 0; /* <eos>, <unk> */
    if (tok < 16U)   return 1; /* keep immediate determiners/preps lightly for syntax */
    if (tok < 80U)   return 2;
    if (tok < 512U)  return 4;
    return 6;
}

/* ---------- Component 1: Online 0-FP Distributional SimHash / Random Indexing ---------- */

typedef struct {
    /* Deterministic sparse random index vectors per vocab word (NOT learned parameters) */
    uint8_t  ri_l1_idx[VOCAB_SIZE][RI_NZ];
    int8_t   ri_l1_sgn[VOCAB_SIZE][RI_NZ];
    uint8_t  ri_r1_idx[VOCAB_SIZE][RI_NZ];
    int8_t   ri_r1_sgn[VOCAB_SIZE][RI_NZ];
    uint8_t  ri_bag_idx[VOCAB_SIZE][RI_NZ];
    int8_t   ri_bag_sgn[VOCAB_SIZE][RI_NZ];

    /* Learned per-word integer accumulators + running counts */
    int32_t  *acc;                        /* [VOCAB_SIZE * CONCEPT_M] = 16.0 MiB train state; 512 KiB packed inference */
    int64_t   glob_sum[CONCEPT_M];        /* global mean tracker for zero-mean centering */
    uint64_t  glob_updates;
    uint32_t  word_obs[VOCAB_SIZE];
    uint64_t  codes[VOCAB_SIZE][CONCEPT_WORDS]; /* packed 512 KiB inference codebook */
    uint8_t   code_dirty[VOCAB_SIZE];
} SimHashModel;

static void gen_sparse_ri(uint64_t *st, uint8_t idx_out[RI_NZ], int8_t sgn_out[RI_NZ]) {
    uint8_t used[CONCEPT_HALF];
    memset(used, 0, sizeof(used));
    for (int k = 0; k < RI_NZ; k++) {
        uint8_t p = (uint8_t)(splitmix64_next(st) & (CONCEPT_HALF - 1));
        while (used[p]) p = (uint8_t)((p + 1U) & (CONCEPT_HALF - 1));
        used[p] = 1U;
        idx_out[k] = p;
        sgn_out[k] = (splitmix64_next(st) & 1ULL) ? (int8_t)1 : (int8_t)-1;
    }
}

static void simhash_init(SimHashModel *sh, uint64_t seed) {
    memset(sh, 0, sizeof(*sh));
    sh->acc = (int32_t *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * CONCEPT_M * sizeof(int32_t));
    uint64_t st = seed ^ 0x51A851A89E3779B9ULL;
    for (int v = 0; v < VOCAB_SIZE; v++) {
        gen_sparse_ri(&st, sh->ri_l1_idx[v],  sh->ri_l1_sgn[v]);
        gen_sparse_ri(&st, sh->ri_r1_idx[v],  sh->ri_r1_sgn[v]);
        gen_sparse_ri(&st, sh->ri_bag_idx[v], sh->ri_bag_sgn[v]);
        /* Deterministic fallback code before word has been observed */
        uint64_t wst = (uint64_t)v * 0xBF58476D1CE4E5B9ULL ^ seed ^ 0x123456789ABCDEF0ULL;
        int32_t tmp[CONCEPT_M];
        for (int j = 0; j < CONCEPT_M; j++) tmp[j] = (int32_t)(splitmix64_next(&wst) & 0x7FFFU);
        scores_to_code_split(tmp, sh->codes[v]);
    }
}

static void simhash_free(SimHashModel *sh) {
    free(sh->acc);
    memset(sh, 0, sizeof(*sh));
}

static inline void acc_add_sparse(int32_t *dst, int64_t *glob, int base_off,
                                  const uint8_t idx[RI_NZ], const int8_t sgn[RI_NZ], int wt) {
    for (int k = 0; k < RI_NZ; k++) {
        int j = base_off + (int)idx[k];
        int32_t d = (int32_t)sgn[k] * (int32_t)wt;
        dst[j] += d;
        glob[j] += (int64_t)d;
    }
}

static void simhash_refresh_word(SimHashModel *sh, uint16_t w) {
    const int32_t *a = sh->acc + (size_t)w * CONCEPT_M;
    int32_t centered[CONCEPT_M];
    int64_t obs = (int64_t)sh->word_obs[w];
    int64_t gobs = (int64_t)(sh->glob_updates > 0 ? sh->glob_updates : 1ULL);
    for (int j = 0; j < CONCEPT_M; j++) {
        /* Pure-integer mean centering: a[j] - (obs * glob_sum[j]) / glob_updates */
        int64_t mean_j = (sh->glob_sum[j] * obs) / gobs;
        centered[j] = (int32_t)((int64_t)a[j] - mean_j);
    }
    scores_to_code_split(centered, sh->codes[w]);
    sh->code_dirty[w] = 0U;
}

static void simhash_refresh_all(SimHashModel *sh) {
    for (int v = 2; v < VOCAB_SIZE; v++) {
        if (sh->word_obs[v] > 0U) simhash_refresh_word(sh, (uint16_t)v);
    }
}

/* Single streaming online update for position t in token array (respects <eos>=0 boundaries!) */
static inline void simhash_update_pos(SimHashModel *sh, const uint16_t *toks, size_t n, size_t t, int win) {
    uint16_t w = toks[t];
    if (w < 2U) return;
    int32_t *dst = sh->acc + (size_t)w * CONCEPT_M;

    /* Syntactic half [0..255]: immediate left-1 and right-1 */
    if (t > 0 && toks[t - 1] >= 2U) {
        int wl = ctx_weight_local(toks[t - 1]);
        if (wl > 0) acc_add_sparse(dst, sh->glob_sum, 0, sh->ri_l1_idx[toks[t - 1]], sh->ri_l1_sgn[toks[t - 1]], wl);
    }
    if (t + 1 < n && toks[t + 1] >= 2U) {
        int wr = ctx_weight_local(toks[t + 1]);
        if (wr > 0) acc_add_sparse(dst, sh->glob_sum, 0, sh->ri_r1_idx[toks[t + 1]], sh->ri_r1_sgn[toks[t + 1]], wr);
    }

    /* Topical half [256..511]: wider window t-win .. t+win (stopping at <eos>=0!) */
    for (int off = 1; off <= win; off++) {
        if (t >= (size_t)off) {
            uint16_t c = toks[t - (size_t)off];
            if (c == 0U) break;
            int wb = ctx_weight_bag(c);
            if (wb > 0) acc_add_sparse(dst, sh->glob_sum, CONCEPT_HALF, sh->ri_bag_idx[c], sh->ri_bag_sgn[c], wb);
        }
    }
    for (int off = 1; off <= win; off++) {
        if (t + (size_t)off < n) {
            uint16_t c = toks[t + (size_t)off];
            if (c == 0U) break;
            int wb = ctx_weight_bag(c);
            if (wb > 0) acc_add_sparse(dst, sh->glob_sum, CONCEPT_HALF, sh->ri_bag_idx[c], sh->ri_bag_sgn[c], wb);
        }
    }

    sh->word_obs[w]++;
    sh->glob_updates++;
    sh->code_dirty[w] = 1U;
}

static void simhash_train_stream(SimHashModel *sh, const uint16_t *toks, size_t n, int win) {
    for (size_t t = 0; t < n; t++) {
        simhash_update_pos(sh, toks, n, t, win);
    }
    simhash_refresh_all(sh);
}

/* Pure-integer log2 scaling (0 FP!): 1 + floor(log2(x)) via __builtin_clz */
static inline int int_ilog2_p1(uint32_t x) {
    return (x == 0U) ? 1 : (32 - __builtin_clz(x));
}

/*
 * 2-Hop Reflective Concept Propagation (0 FP!):
 *   Given Pass-1 learned 32-of-512 concept codes Z1[c], accumulate neighbor concept bits Z1[c]
 *   with sublinear frequency weighting so 2nd-order synonyms ("dog" near "bark", "puppy" near "yelp")
 *   align even with zero shared immediate context words!
 *   Keeps Pass-1's sharp syntactic half [0..255] blended with 2nd-order topical concepts [256..511].
 */
static void simhash_reflective_pass2(SimHashModel *sh, const uint16_t *toks, size_t n, int win) {
    uint64_t (*z1)[CONCEPT_WORDS] = (uint64_t (*)[CONCEPT_WORDS])alloc_aligned_zero(32, (size_t)VOCAB_SIZE * CONCEPT_WORDS * sizeof(uint64_t));
    memcpy(z1, sh->codes, (size_t)VOCAB_SIZE * CONCEPT_WORDS * sizeof(uint64_t));

    /* Pre-extract the 32 active bit indices of each word's Pass-1 code for fast O(32) accumulation */
    uint16_t (*z1_idx)[CONCEPT_K] = (uint16_t (*)[CONCEPT_K])alloc_aligned_zero(32, (size_t)VOCAB_SIZE * CONCEPT_K * sizeof(uint16_t));
    uint8_t   z1_cnt[VOCAB_SIZE];
    memset(z1_cnt, 0, sizeof(z1_cnt));
    for (int v = 2; v < VOCAB_SIZE; v++) {
        int k = 0;
        for (int j = 0; j < CONCEPT_M && k < CONCEPT_K; j++) {
            if (bit512_get(z1[v], j)) z1_idx[v][k++] = (uint16_t)j;
        }
        z1_cnt[v] = (uint8_t)k;
    }

    int32_t *acc2 = (int32_t *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * CONCEPT_M * sizeof(int32_t));
    int64_t  glob2[CONCEPT_M];
    memset(glob2, 0, sizeof(glob2));
    uint32_t obs2[VOCAB_SIZE];
    memset(obs2, 0, sizeof(obs2));
    uint64_t gobs2 = 0ULL;

    for (size_t t = 0; t < n; t++) {
        uint16_t w = toks[t];
        if (w < 2U) continue;
        int32_t *dst = acc2 + (size_t)w * CONCEPT_M;

        /* Blend immediate left/right-1 Pass-1 syntactic bits + wider window topical bits */
        if (t > 0 && toks[t - 1] >= 2U) {
            uint16_t c = toks[t - 1];
            int wl = ctx_weight_local(c);
            if (wl > 0) {
                int nk = z1_cnt[c];
                for (int k = 0; k < nk; k++) {
                    int j = (int)z1_idx[c][k];
                    if (j < CONCEPT_HALF) {
                        int jrot = (j + 37) & (CONCEPT_HALF - 1); /* position-bind left-1 */
                        dst[jrot] += wl; glob2[jrot] += wl;
                    }
                }
            }
        }
        if (t + 1 < n && toks[t + 1] >= 2U) {
            uint16_t c = toks[t + 1];
            int wr = ctx_weight_local(c);
            if (wr > 0) {
                int nk = z1_cnt[c];
                for (int k = 0; k < nk; k++) {
                    int j = (int)z1_idx[c][k];
                    if (j < CONCEPT_HALF) {
                        int jrot = (j + 131) & (CONCEPT_HALF - 1); /* position-bind right-1 */
                        dst[jrot] += wr; glob2[jrot] += wr;
                    }
                }
            }
        }
        for (int off = 1; off <= win; off++) {
            if (t >= (size_t)off) {
                uint16_t c = toks[t - (size_t)off];
                if (c == 0U) break;
                int wb = ctx_weight_bag(c);
                if (wb > 0) {
                    int nk = z1_cnt[c];
                    for (int k = 0; k < nk; k++) {
                        int j = (int)z1_idx[c][k];
                        if (j >= CONCEPT_HALF) { dst[j] += wb; glob2[j] += wb; }
                    }
                }
            }
        }
        for (int off = 1; off <= win; off++) {
            if (t + (size_t)off < n) {
                uint16_t c = toks[t + (size_t)off];
                if (c == 0U) break;
                int wb = ctx_weight_bag(c);
                if (wb > 0) {
                    int nk = z1_cnt[c];
                    for (int k = 0; k < nk; k++) {
                        int j = (int)z1_idx[c][k];
                        if (j >= CONCEPT_HALF) { dst[j] += wb; glob2[j] += wb; }
                    }
                }
            }
        }
        obs2[w]++;
        gobs2++;
    }

    /* Fuse centered Pass-1 (sharp 1st-order) + centered Pass-2 (2nd-order reflective!) */
    int64_t g1 = (int64_t)(sh->glob_updates > 0 ? sh->glob_updates : 1ULL);
    int64_t g2 = (int64_t)(gobs2 > 0 ? gobs2 : 1ULL);
    for (int v = 2; v < VOCAB_SIZE; v++) {
        if (sh->word_obs[v] == 0U) continue;
        const int32_t *a1 = sh->acc + (size_t)v * CONCEPT_M;
        const int32_t *a2 = acc2    + (size_t)v * CONCEPT_M;
        int64_t o1 = (int64_t)sh->word_obs[v];
        int64_t o2 = (int64_t)obs2[v];
        int32_t fused[CONCEPT_M];
        /* Scale both halves by pure-integer max-norm so 1st-order & 2nd-order fuse 50/50 cleanly! */
        int64_t c1[CONCEPT_M], c2[CONCEPT_M];
        int64_t mx1 = 1, mx2 = 1;
        for (int j = 0; j < CONCEPT_M; j++) {
            c1[j] = (int64_t)a1[j] - (sh->glob_sum[j] * o1) / g1;
            c2[j] = (int64_t)a2[j] - (glob2[j] * o2) / g2;
            int64_t abs1 = c1[j] < 0 ? -c1[j] : c1[j];
            int64_t abs2 = c2[j] < 0 ? -c2[j] : c2[j];
            if (abs1 > mx1) mx1 = abs1;
            if (abs2 > mx2) mx2 = abs2;
        }
        for (int j = 0; j < CONCEPT_M; j++) {
            int32_t n1 = (int32_t)((c1[j] * 1024LL) / mx1);
            int32_t n2 = (int32_t)((c2[j] * 1024LL) / mx2);
            /* Syntactic half: 60% 1st-order + 40% reflective; Topical half: 40% 1st-order + 60% reflective! */
            fused[j] = (j < CONCEPT_HALF) ? (n1 * 3 + n2 * 2) : (n1 * 2 + n2 * 3);
        }
        scores_to_code_split(fused, sh->codes[v]);
    }
    (void)int_ilog2_p1;
    free(z1); free(z1_idx); free(acc2);
}

/* ---------- Component 2: Anchor-Free Pure-Tsetlin Contrastive Bitboards ---------- */

typedef struct {
    int8_t   *state;                      /* [VOCAB_SIZE * CONCEPT_M] TA-like int8 state [-127..+127] */
    int32_t   bit_bal[CONCEPT_M];         /* homeostatic balance counter per bit */
    uint64_t  codes[VOCAB_SIZE][CONCEPT_WORDS];
    uint32_t  word_obs[VOCAB_SIZE];
} ContrastiveModel;

static void contr_init(ContrastiveModel *cm, uint64_t seed) {
    memset(cm, 0, sizeof(*cm));
    cm->state = (int8_t *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * CONCEPT_M);
    uint64_t st = seed ^ 0xC0775A5712345678ULL;
    for (int v = 0; v < VOCAB_SIZE; v++) {
        int8_t *s = cm->state + (size_t)v * CONCEPT_M;
        int32_t tmp[CONCEPT_M];
        for (int j = 0; j < CONCEPT_M; j++) {
            int8_t r = (int8_t)((int)(splitmix64_next(&st) & 31ULL) - 16);
            s[j] = r;
            tmp[j] = (int32_t)r;
        }
        scores_to_code_global(tmp, cm->codes[v]);
    }
}

static void contr_free(ContrastiveModel *cm) {
    free(cm->state);
    memset(cm, 0, sizeof(*cm));
}

static void contr_refresh_word(ContrastiveModel *cm, uint16_t w) {
    const int8_t *s = cm->state + (size_t)w * CONCEPT_M;
    int32_t adj[CONCEPT_M];
    for (int j = 0; j < CONCEPT_M; j++) {
        adj[j] = ((int32_t)s[j] << 4) - (cm->bit_bal[j] >> 3);
    }
    scores_to_code_global(adj, cm->codes[w]);
}

static void contr_train_stream(ContrastiveModel *cm, const uint16_t *toks, size_t n, int consolidate, uint64_t *rng) {
    for (size_t t = 0; t < n; t++) {
        uint16_t w = toks[t];
        if (w < 24U) continue;
        /* Pick 1 positive context neighbor (within ±3) and 2 random negative words */
        int offs[4] = {-2, -1, 1, 2};
        uint16_t pos = 0U;
        for (int tries = 0; tries < 4; tries++) {
            int o = offs[(xorshift64star(rng) & 3ULL)];
            if ((o < 0 && t >= (size_t)(-o)) || (o > 0 && t + (size_t)o < n)) {
                uint16_t c = toks[(size_t)((int64_t)t + o)];
                if (c >= 24U && c != w) { pos = c; break; }
            }
        }
        if (pos == 0U) continue;
        uint16_t neg1 = (uint16_t)(24U + (xorshift64star(rng) % (VOCAB_SIZE - 24U)));
        uint16_t neg2 = (uint16_t)(24U + (xorshift64star(rng) % (VOCAB_SIZE - 24U)));

        int8_t *sw = cm->state + (size_t)w * CONCEPT_M;
        const uint64_t *cp = cm->codes[pos];
        const uint64_t *cn1 = cm->codes[neg1];
        const uint64_t *cn2 = cm->codes[neg2];

        /* Pure-integer +1/-1 automaton steps: pull toward active bits of pos, push away from negs */
        for (int j = 0; j < CONCEPT_M; j++) {
            int pb = bit512_get(cp, j);
            int nb = bit512_get(cn1, j) | bit512_get(cn2, j);
            int d = pb - nb;
            if (d == 0) continue;
            int v = (int)sw[j];
            if (consolidate && (v >= 96 || v <= -96) && ((xorshift64star(rng) & 15ULL) != 0ULL)) continue;
            v += d;
            if (v >  127) v =  127;
            if (v < -127) v = -127;
            sw[j] = (int8_t)v;
        }
        cm->word_obs[w]++;
        contr_refresh_word(cm, w);
        for (int j = 0; j < CONCEPT_M; j++) {
            int b = bit512_get(cm->codes[w], j);
            cm->bit_bal[j] += b ? 15 : -1; /* target 32/512 = 1/16 active rate! */
            if (cm->bit_bal[j] >  8192) cm->bit_bal[j] =  8192;
            if (cm->bit_bal[j] < -8192) cm->bit_bal[j] = -8192;
        }
        if ((t & 255ULL) == 0ULL) {
            for (int j = 0; j < CONCEPT_M; j++) cm->bit_bal[j] -= (cm->bit_bal[j] >> 4);
        }
    }
    for (int v = 2; v < VOCAB_SIZE; v++) {
        if (cm->word_obs[v] > 0U) contr_refresh_word(cm, (uint16_t)v);
    }
}

/* ---------- Component 3: Dual-Key Sparse MoE Pure-Tsetlin Contextual Encoder ---------- */

typedef struct {
    uint8_t  n_act_a;
    uint8_t  n_act_b;
    uint16_t act_a[8];
    uint16_t act_b[8];
} PairClauseAct;

typedef struct {
    int num_buckets;
    int C;
    int b0; /* Bank 0: [0..b0) = (ch0, ch1); Bank 1: [b0..C) = (ch2, ch3) */
    int zstatic_mode;
    int z_conj_mask; /* in zstatic_mode: clause is 2-lit conjunction if (c & z_conj_mask) == z_conj_mask (e.g. 1->50%, 3->25%, -1->0%) */
    int w_bits;      /* 4: packed int4 [-7..+7] (256 B/clause); 8: int8 [-63..+63] (512 B/clause) */
    uint16_t *clause_idx;      /* [B * C * 16] */
    int8_t   *ta_pos;          /* [B * C * 16] */
    int8_t   *ta_neg;          /* [B * C * 16] (unused in zstatic_mode) */
    uint8_t  *w_i4;            /* [B * C * (CONCEPT_M / 2)] packed int4 [-7..+7] (+8 bias) */
    int8_t   *w_i8;            /* [B * C * CONCEPT_M] int8 [-63..+63] when w_bits == 8 */
    uint16_t *inc_pos;         /* [B * C] */
    uint16_t *inc_neg;         /* [B * C] */
    uint16_t *pre4;            /* [B * C * 4] L1-resident tol=0 prefilter */
    PairClauseAct *act;        /* [B * C] */
} ContextPool;

typedef struct {
    int B;
    int C_half;
    int C_trunk;
    int causal;
    int slow_sh;
    int ctx_zstatic;           /* 0: HV[tok] (Wall 2), 1: z_static 32/512 sparse concepts (Wall 2.5) */
    int route_concept;         /* 0: raw token id, 1: concept medoids, 2: concept + z_slow topic routing */
    int cons_thresh;           /* consolidation polarity threshold (default 96 in Wall 2, 48 in Wall 2.5) */
    int z_conj_mask;
    int w_bits;                /* 4 or 8 */
    int z_basis;               /* 1: full 4-slot 1-literal int8 z_static basis (1.00 MiB, 0 blind spots!) */
    int lex_top;               /* 0 or e.g. 512: optional direct 1-literal int8 lexical anchors for top-K l1/r1 */
    int w_shift;               /* stochastic update subsampling shift (0=all, 2=1/4 rows + annealing!) */

    /* Deterministic 2048-bit token HVs (NOT learned parameters; used when ctx_zstatic == 0) */
    uint8_t *hv_bit0;          /* [VOCAB_SIZE * ROW_STRIDE] */
    uint8_t *hv_bit1;          /* [VOCAB_SIZE * ROW_STRIDE] rot1 */
    uint8_t *hv_bit2;          /* [VOCAB_SIZE * ROW_STRIDE] rot2 */
    int8_t  *hv_sgn;           /* [VOCAB_SIZE * HV_DIM] */

    /* Unpacked z_static concept bitboards for O(1) pre4 clause evaluation (ctx_zstatic == 1) */
    uint8_t  *z_bit;           /* [VOCAB_SIZE * ROW_STRIDE] (only [0..511] active, [SENTINEL_IDX]=0) */
    uint16_t *z_act_idx;       /* [VOCAB_SIZE * CONCEPT_K] pre-indexed active bit IDs */
    uint8_t   z_act_cnt[VOCAB_SIZE];

    /* Pure-integer concept medoid prototypes for concept-signature MoE routing */
    uint64_t  proto_codes[MAX_BUCKETS][CONCEPT_WORDS];
    uint8_t   z_bkt[VOCAB_SIZE];
    int       protos_ready;

    /* Rolling slow context bundle (HV space when ctx_zstatic==0; Concept space when ctx_zstatic==1) */
    int16_t  acc_slow[HV_DIM];
    uint8_t  x_slow[ROW_STRIDE];
    int      rot_slow;
    int32_t  acc_zslow[CONCEPT_M];
    uint64_t z_slow_code[CONCEPT_WORDS];
    uint8_t  z_slow[ROW_STRIDE];
    int      z_slow_bkt;

    /* Optional full 4-slot 1-literal z_static basis: [4 * 512 * 512] int8 + [4 * 512] maturity */
    int8_t  *z_basis_w;
    int8_t  *z_basis_ta;

    /* Optional direct lexical anchors for immediate l1/r1 (or l1/l2 causal): [2 * lex_top * 512] int8 */
    int8_t  *lex_w;
    int8_t  *lex_ta;

    /* 3 Clause Pools: Shared Trunk + Table A + Table B */
    ContextPool trunk;
    ContextPool table_a;
    ContextPool table_b;

    /* Online SimHash distributional anchor */
    SimHashModel anchor;
} TMContextEncoder;

static inline void unpack16_to_bytes(uint32_t m, uint8_t out[16]) {
    for (int l = 0; l < 16; l++) out[l] = (uint8_t)((m >> l) & 1U);
}

static inline uint32_t rand_mask16_pow2(uint64_t *rng, int k) {
    if (k <= 0) return 0xFFFFU;
    uint64_t r = xorshift64star(rng);
    if (k == 1) return (uint32_t)(r & 0xFFFFU);
    if (k == 2) return (uint32_t)((r & (r >> 16)) & 0xFFFFU);
    if (k == 3) return (uint32_t)((r & (r >> 16) & (r >> 32)) & 0xFFFFU);
    uint32_t m = (uint32_t)((r & (r >> 16) & (r >> 32) & (r >> 48)) & 0xFFFFU);
    for (int i = 4; i < k; i++) {
        uint64_t r2 = xorshift64star(rng);
        m &= (uint32_t)(r2 & 0xFFFFU);
        if (i + 1 < k) { m &= (uint32_t)((r2 >> 16) & 0xFFFFU); i++; }
        if (i + 1 < k) { m &= (uint32_t)((r2 >> 32) & 0xFFFFU); i++; }
        if (i + 1 < k) { m &= (uint32_t)((r2 >> 48) & 0xFFFFU); i++; }
    }
    return m;
}

static inline void rebuild_ctx_act(ContextPool *cp, size_t gid) {
    const uint16_t *idx = cp->clause_idx + gid * CLAUSE_L;
    uint32_t ip = (uint32_t)cp->inc_pos[gid];
    uint32_t in = (uint32_t)cp->inc_neg[gid];
    PairClauseAct *ca = &cp->act[gid];
    uint16_t *p4 = cp->pre4 + gid * 4ULL;

    int na = 0, nb = 0;
    for (int l = 0; l < 8; l++) {
        if ((ip >> l) & 1U) ca->act_a[na++] = (uint16_t)((idx[l] << 1) | 1U);
        if ((in >> l) & 1U) ca->act_a[na++] = (uint16_t)(idx[l] << 1);
    }
    for (int l = 8; l < 16; l++) {
        if ((ip >> l) & 1U) ca->act_b[nb++] = (uint16_t)((idx[l] << 1) | 1U);
        if ((in >> l) & 1U) ca->act_b[nb++] = (uint16_t)(idx[l] << 1);
    }
    ca->n_act_a = (uint8_t)na;
    ca->n_act_b = (uint8_t)nb;

    uint16_t sent = (uint16_t)(SENTINEL_IDX << 1);
    p4[0] = (na > 0) ? ca->act_a[0] : sent;
    p4[1] = (na > 1) ? ca->act_a[1] : sent;
    p4[2] = (nb > 0) ? ca->act_b[0] : sent;
    p4[3] = (nb > 1) ? ca->act_b[1] : sent;
}

static void ctx_pool_init(ContextPool *cp, int B, int C, int b0, int zstatic_mode, int z_conj_mask, int w_bits, uint64_t *cov_rng) {
    memset(cp, 0, sizeof(*cp));
    cp->num_buckets = B;
    cp->C = C;
    cp->b0 = b0;
    cp->zstatic_mode = zstatic_mode;
    cp->z_conj_mask = z_conj_mask;
    cp->w_bits = (w_bits == 8) ? 8 : 4;
    if (C <= 0 || B <= 0) return;
    size_t tot_c = (size_t)B * (size_t)C;
    cp->clause_idx = (uint16_t *)alloc_aligned_zero(32, tot_c * CLAUSE_L * sizeof(uint16_t));
    cp->ta_pos     = (int8_t   *)alloc_aligned_zero(32, tot_c * CLAUSE_L);
    cp->ta_neg     = (int8_t   *)alloc_aligned_zero(32, tot_c * CLAUSE_L);
    if (cp->w_bits == 8) {
        cp->w_i8 = (int8_t *)alloc_aligned_zero(32, tot_c * CONCEPT_M);
    } else {
        cp->w_i4 = (uint8_t *)alloc_aligned_zero(32, tot_c * (CONCEPT_M / 2));
        memset(cp->w_i4, 0x88, tot_c * (CONCEPT_M / 2)); /* bias +8 -> 0 weight */
    }
    cp->inc_pos    = (uint16_t *)alloc_aligned_zero(32, tot_c * sizeof(uint16_t));
    cp->inc_neg    = (uint16_t *)alloc_aligned_zero(32, tot_c * sizeof(uint16_t));
    cp->pre4       = (uint16_t *)alloc_aligned_zero(32, tot_c * 4ULL * sizeof(uint16_t));
    cp->act        = (PairClauseAct *)alloc_aligned_zero(32, tot_c * sizeof(PairClauseAct));

    if (!zstatic_mode) {
        memset(cp->ta_pos, -1, tot_c * CLAUSE_L);
        memset(cp->ta_neg, -1, tot_c * CLAUSE_L);
        for (size_t gid = 0; gid < tot_c; gid++) {
            uint16_t *idx = cp->clause_idx + gid * CLAUSE_L;
            for (int l = 0; l < CLAUSE_L; l++) {
                idx[l] = (uint16_t)(splitmix64_next(cov_rng) & (HV_DIM - 1));
            }
            rebuild_ctx_act(cp, gid);
        }
    } else {
        /* Positive-literal sparse concept clauses over 512-bit z_static */
        memset(cp->ta_pos, -8, tot_c * CLAUSE_L);
        memset(cp->ta_neg, -127, tot_c * CLAUSE_L);
        int b1 = C - b0;
        int step0 = (b0 > 0 && CONCEPT_M >= b0) ? (CONCEPT_M / b0) : 1;
        int step1 = (b1 > 0 && CONCEPT_M >= b1) ? (CONCEPT_M / b1) : 1;
        for (int bk = 0; bk < B; bk++) {
            for (int c = 0; c < C; c++) {
                size_t gid = (size_t)bk * (size_t)C + (size_t)c;
                uint16_t *idx = cp->clause_idx + gid * CLAUSE_L;
                int8_t   *tp  = cp->ta_pos + gid * CLAUSE_L;
                uint16_t base_bit;
                if (c < b0) base_bit = (uint16_t)((c * step0) & (CONCEPT_M - 1));
                else        base_bit = (uint16_t)(((c - b0) * step1 + 1) & (CONCEPT_M - 1));
                idx[0] = base_bit;
                for (int l = 1; l < CLAUSE_L; l++) {
                    idx[l] = (uint16_t)(splitmix64_next(cov_rng) & (CONCEPT_M - 1));
                }
                tp[0] = 16; /* seed anchor concept bit INCLUDED */
                cp->inc_pos[gid] = 1U;
                cp->inc_neg[gid] = 0U;
                rebuild_ctx_act(cp, gid);
            }
        }
    }
}

static void ctx_pool_free(ContextPool *cp) {
    free(cp->clause_idx); free(cp->ta_pos); free(cp->ta_neg);
    free(cp->w_i4); free(cp->w_i8); free(cp->inc_pos); free(cp->inc_neg);
    free(cp->pre4); free(cp->act);
    memset(cp, 0, sizeof(*cp));
}

static size_t ctx_pool_bytes(const ContextPool *cp) {
    if (cp->C <= 0 || cp->num_buckets <= 0) return 0;
    size_t tot_c = (size_t)cp->num_buckets * (size_t)cp->C;
    size_t w_b = (cp->w_bits == 8) ? (size_t)CONCEPT_M : (size_t)(CONCEPT_M / 2);
    size_t ta_b = cp->zstatic_mode ? (size_t)CLAUSE_L : (size_t)(CLAUSE_L * 2);
    return tot_c * (ta_b + w_b);
}

static size_t tm_ctx_model_bytes(const TMContextEncoder *m) {
    size_t sz = ctx_pool_bytes(&m->trunk) + ctx_pool_bytes(&m->table_a) + ctx_pool_bytes(&m->table_b);
    if (m->z_basis) sz += 4ULL * (size_t)CONCEPT_M * (size_t)CONCEPT_M + 4ULL * (size_t)CONCEPT_M;
    if (m->lex_top > 0) sz += 2ULL * (size_t)m->lex_top * (size_t)CONCEPT_M + 2ULL * (size_t)m->lex_top;
    if (m->ctx_zstatic) sz += (size_t)VOCAB_SIZE * CONCEPT_WORDS * sizeof(uint64_t); /* honest 512 KiB z_static codebook */
    if (m->route_concept) sz += (size_t)m->B * CONCEPT_WORDS * sizeof(uint64_t);     /* B concept medoid prototypes */
    return sz;
}

static inline int tm_ctx_concept_bucket(const TMContextEncoder *m, const uint64_t code[CONCEPT_WORDS]) {
    int best_b = 0, best_ov = -1;
    for (int b = 0; b < m->B; b++) {
        int ov = popcnt512_and(code, m->proto_codes[b]);
        if (ov > best_ov) { best_ov = ov; best_b = b; }
    }
    return best_b;
}

/* Build B balanced concept-medoid bitboard prototypes from anchor.codes (100% pure integer, 0 FP) */
static void tm_ctx_build_prototypes(TMContextEncoder *m, const uint32_t word_counts[VOCAB_SIZE]) {
    int B = m->B;
    if (B > MAX_BUCKETS) B = MAX_BUCKETS;

    /* Candidate pool: frequent content words [24..2500] with active codes */
    int cands[2500];
    int n_cands = 0;
    for (int v = 24; v < 2500 && v < VOCAB_SIZE; v++) {
        if (popcnt512(m->anchor.codes[v]) >= 16 && (!word_counts || word_counts[v] >= 30U)) {
            cands[n_cands++] = v;
        }
    }
    if (n_cands < B) {
        for (int v = 2; v < VOCAB_SIZE && n_cands < B; v++) cands[n_cands++] = v;
    }

    /* Farthest-point seeding (minimize max POPCNT overlap to already-chosen prototypes) */
    uint8_t used[2500];
    memset(used, 0, sizeof(used));
    int first = 0;
    used[first] = 1;
    memcpy(m->proto_codes[0], m->anchor.codes[cands[first]], CONCEPT_WORDS * sizeof(uint64_t));

    for (int b = 1; b < B; b++) {
        int best_i = -1, best_max_ov = 9999;
        for (int i = 0; i < n_cands; i++) {
            if (used[i]) continue;
            int max_ov = 0;
            for (int p = 0; p < b; p++) {
                int ov = popcnt512_and(m->anchor.codes[cands[i]], m->proto_codes[p]);
                if (ov > max_ov) max_ov = ov;
            }
            if (max_ov < best_max_ov) { best_max_ov = max_ov; best_i = i; }
        }
        if (best_i < 0) best_i = b % n_cands;
        used[best_i] = 1;
        memcpy(m->proto_codes[b], m->anchor.codes[cands[best_i]], CONCEPT_WORDS * sizeof(uint64_t));
    }

    /* 3 iterations of pure-integer frequency-balanced Top-32 Bitboard k-medoids */
    int32_t acc[MAX_BUCKETS][CONCEPT_M];
    int b_cnt[MAX_BUCKETS];
    for (int it = 0; it < 3; it++) {
        memset(acc, 0, sizeof(acc));
        memset(b_cnt, 0, sizeof(b_cnt));
        int target_per = (n_cands / B) + 1;
        for (int i = 0; i < n_cands; i++) {
            int v = cands[i];
            int best_b = 0, best_sc = -999999;
            for (int b = 0; b < B; b++) {
                int ov = popcnt512_and(m->anchor.codes[v], m->proto_codes[b]);
                int pen = (b_cnt[b] > target_per) ? ((b_cnt[b] - target_per) >> 3) : 0;
                int sc = (ov << 2) - pen;
                if (sc > best_sc) { best_sc = sc; best_b = b; }
            }
            b_cnt[best_b]++;
            for (int j = 0; j < CONCEPT_M; j++) {
                if (bit512_get(m->anchor.codes[v], j)) acc[best_b][j]++;
            }
        }
        for (int b = 0; b < B; b++) {
            if (b_cnt[b] > 0) scores_to_code_split(acc[b], m->proto_codes[b]);
        }
    }

    /* Cache O(1) concept bucket ID for every vocab word */
    for (int v = 0; v < VOCAB_SIZE; v++) {
        if (v < 2) m->z_bkt[v] = (uint8_t)(v & (B - 1));
        else       m->z_bkt[v] = (uint8_t)tm_ctx_concept_bucket(m, m->anchor.codes[v]);
    }
    m->protos_ready = 1;
}

static void tm_ctx_sync_zstatic(TMContextEncoder *m, const uint32_t word_counts[VOCAB_SIZE]) {
    for (int v = 0; v < VOCAB_SIZE; v++) {
        uint8_t *zb = m->z_bit + (size_t)v * ROW_STRIDE;
        uint16_t *zi = m->z_act_idx + (size_t)v * CONCEPT_K;
        memset(zb, 0, CONCEPT_M);
        zb[SENTINEL_IDX] = 0U;
        int cnt = 0;
        for (int j = 0; j < CONCEPT_M; j++) {
            if (bit512_get(m->anchor.codes[v], j)) {
                zb[j] = 1U;
                if (cnt < CONCEPT_K) zi[cnt++] = (uint16_t)j;
            }
        }
        m->z_act_cnt[v] = (uint8_t)cnt;
    }
    if (m->route_concept > 0 && !m->protos_ready) {
        tm_ctx_build_prototypes(m, word_counts);
    }
}

static void tm_ctx_init(TMContextEncoder *m, int B, int C_half, int C_trunk, int causal,
                        int ctx_zstatic, int route_concept, int cons_thresh, int z_conj_mask,
                        int w_bits, int z_basis, int lex_top, int w_shift, uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->B = B;
    m->C_half = C_half;
    m->C_trunk = C_trunk;
    m->causal = causal;
    m->slow_sh = 4;
    m->ctx_zstatic = ctx_zstatic;
    m->route_concept = route_concept;
    m->cons_thresh = cons_thresh;
    m->z_conj_mask = z_conj_mask;
    m->w_bits = (w_bits == 8) ? 8 : 4;
    m->z_basis = (ctx_zstatic && z_basis) ? 1 : 0;
    m->lex_top = (lex_top > 0 && lex_top <= VOCAB_SIZE) ? lex_top : 0;
    m->w_shift = (w_shift >= 0 && w_shift <= 5) ? w_shift : 0;

    m->z_bit     = (uint8_t  *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * ROW_STRIDE);
    m->z_act_idx = (uint16_t *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * CONCEPT_K * sizeof(uint16_t));

    if (m->z_basis) {
        m->z_basis_w  = (int8_t *)alloc_aligned_zero(32, 4ULL * (size_t)CONCEPT_M * (size_t)CONCEPT_M);
        m->z_basis_ta = (int8_t *)alloc_aligned_zero(32, 4ULL * (size_t)CONCEPT_M);
        memset(m->z_basis_ta, 16, 4ULL * (size_t)CONCEPT_M);
    }
    if (m->lex_top > 0) {
        m->lex_w  = (int8_t *)alloc_aligned_zero(32, 2ULL * (size_t)m->lex_top * (size_t)CONCEPT_M);
        m->lex_ta = (int8_t *)alloc_aligned_zero(32, 2ULL * (size_t)m->lex_top);
        memset(m->lex_ta, 16, 2ULL * (size_t)m->lex_top);
    }

    if (!ctx_zstatic) {
        m->hv_bit0 = (uint8_t *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * ROW_STRIDE);
        m->hv_bit1 = (uint8_t *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * ROW_STRIDE);
        m->hv_bit2 = (uint8_t *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * ROW_STRIDE);
        m->hv_sgn  = (int8_t  *)alloc_aligned_zero(32, (size_t)VOCAB_SIZE * HV_DIM);

        uint64_t hv_st = seed ^ 0xA5A5A5A55A5A5A5AULL;
        for (int v = 0; v < VOCAB_SIZE; v++) {
            uint8_t *b0 = m->hv_bit0 + (size_t)v * ROW_STRIDE;
            uint8_t *b1 = m->hv_bit1 + (size_t)v * ROW_STRIDE;
            uint8_t *b2 = m->hv_bit2 + (size_t)v * ROW_STRIDE;
            int8_t  *hs = m->hv_sgn  + (size_t)v * HV_DIM;
            for (int w = 0; w < HV_DIM / 64; w++) {
                uint64_t bits = splitmix64_next(&hv_st);
                for (int b = 0; b < 64; b++) {
                    int i = (w << 6) + b;
                    uint8_t bit = (uint8_t)((bits >> b) & 1ULL);
                    b0[i] = bit;
                    hs[i] = bit ? (int8_t)16 : (int8_t)-16;
                }
            }
            b0[SENTINEL_IDX] = 0U;
            for (int i = 0; i < HV_DIM; i++) {
                b1[i] = b0[(i - 1) & (HV_DIM - 1)];
                b2[i] = b0[(i - 2) & (HV_DIM - 1)];
            }
            b1[SENTINEL_IDX] = 0U;
            b2[SENTINEL_IDX] = 0U;
        }
    }

    uint64_t cov = seed ^ 0xBB67AE8584CAA73BULL;
    ctx_pool_init(&m->trunk,   1, C_trunk, C_trunk / 2, ctx_zstatic, z_conj_mask, m->w_bits, &cov);
    ctx_pool_init(&m->table_a, B, C_half,  C_half / 2,  ctx_zstatic, z_conj_mask, m->w_bits, &cov);
    ctx_pool_init(&m->table_b, B, C_half,  C_half / 2,  ctx_zstatic, z_conj_mask, m->w_bits, &cov);
    simhash_init(&m->anchor, seed);
}

static void tm_ctx_free(TMContextEncoder *m) {
    free(m->hv_bit0); free(m->hv_bit1); free(m->hv_bit2); free(m->hv_sgn);
    free(m->z_bit); free(m->z_act_idx);
    free(m->z_basis_w); free(m->z_basis_ta);
    free(m->lex_w); free(m->lex_ta);
    ctx_pool_free(&m->trunk);
    ctx_pool_free(&m->table_a);
    ctx_pool_free(&m->table_b);
    simhash_free(&m->anchor);
    memset(m, 0, sizeof(*m));
}

static inline void tm_ctx_reset_slow(TMContextEncoder *m) {
    memset(m->acc_slow, 0, sizeof(m->acc_slow));
    memset(m->x_slow, 0, sizeof(m->x_slow));
    m->rot_slow = 0;
    memset(m->acc_zslow, 0, sizeof(m->acc_zslow));
    memset(m->z_slow_code, 0, sizeof(m->z_slow_code));
    memset(m->z_slow, 0, sizeof(m->z_slow));
    m->z_slow_bkt = 0;
}

static inline void tm_ctx_advance_slow(TMContextEncoder *m, uint16_t tok) {
    if (tok == 0U) {
        tm_ctx_reset_slow(m);
        return;
    }
    if (tok < 24U) return; /* only bundle informative content words into topical slow state */

    if (m->ctx_zstatic) {
        /* Ultra-fast O(512) concept-space leaky bundle (ZERO Top-K sort overhead!) */
        int cnt = (int)m->z_act_cnt[tok];
        const uint16_t *zi = m->z_act_idx + (size_t)tok * CONCEPT_K;
        for (int j = 0; j < CONCEPT_M; j++) m->acc_zslow[j] -= (m->acc_zslow[j] >> 3);
        for (int k = 0; k < cnt; k++) m->acc_zslow[zi[k]] += 64;
        for (int w = 0; w < CONCEPT_WORDS; w++) {
            uint64_t mask = 0ULL;
            int base = w << 6;
            for (int b = 0; b < 64; b++) {
                uint8_t on = (uint8_t)(m->acc_zslow[base + b] >= 52);
                m->z_slow[base + b] = on;
                mask |= ((uint64_t)on) << b;
            }
            m->z_slow_code[w] = mask;
        }
        m->z_slow[SENTINEL_IDX] = 0U;
        if (m->protos_ready) m->z_slow_bkt = tm_ctx_concept_bucket(m, m->z_slow_code);
        return;
    }

    int rot = (m->rot_slow + 1) & (HV_DIM - 1);
    m->rot_slow = rot;
    int tail = HV_DIM - rot;
    const int8_t *hs = m->hv_sgn + (size_t)tok * HV_DIM;
    int sh = m->slow_sh;
    for (int i = 0; i < tail; i++) {
        int16_t a = m->acc_slow[rot + i];
        a = (int16_t)(a - (a >> sh) + (int16_t)hs[i]);
        m->acc_slow[rot + i] = a;
        m->x_slow[i] = (uint8_t)(a >= 0);
    }
    for (int i = 0; i < rot; i++) {
        int16_t a = m->acc_slow[i];
        a = (int16_t)(a - (a >> sh) + (int16_t)hs[tail + i]);
        m->acc_slow[i] = a;
        m->x_slow[tail + i] = (uint8_t)(a >= 0);
    }
    m->x_slow[SENTINEL_IDX] = 0U;
}

/* Fast L1-resident pre4 tol=0 clause evaluation for a 2-bank ContextPool */
static inline int eval_ctx_pool(
    const ContextPool *cp, int bucket,
    const uint8_t *ch0, const uint8_t *ch1,
    const uint8_t *ch2, const uint8_t *ch3,
    uint16_t * __restrict fired
) {
    if (cp->C <= 0) return 0;
    size_t base = (size_t)bucket * (size_t)cp->C;
    const uint16_t *pre4_b = cp->pre4 + base * 4ULL;
    const PairClauseAct *act_b = cp->act + base;
    int nf = 0, b0 = cp->b0, C = cp->C;

    for (int c = 0; c < b0; c++) {
        const uint16_t *p = pre4_b + ((size_t)c << 2);
        uint32_t e0 = p[0], e1 = p[1], e2 = p[2], e3 = p[3];
        if ((ch0[e0 >> 1] ^ (e0 & 1U)) | (ch0[e1 >> 1] ^ (e1 & 1U)) |
            (ch1[e2 >> 1] ^ (e2 & 1U)) | (ch1[e3 >> 1] ^ (e3 & 1U))) continue;
        const PairClauseAct *ca = &act_b[c];
        int na = (int)ca->n_act_a, nb = (int)ca->n_act_b, ok = 1;
        for (int k = 2; k < na; k++) { uint32_t e = ca->act_a[k]; if (ch0[e >> 1] ^ (e & 1U)) { ok = 0; break; } }
        if (!ok) continue;
        for (int k = 2; k < nb; k++) { uint32_t e = ca->act_b[k]; if (ch1[e >> 1] ^ (e & 1U)) { ok = 0; break; } }
        if (ok) fired[nf++] = (uint16_t)c;
    }
    for (int c = b0; c < C; c++) {
        const uint16_t *p = pre4_b + ((size_t)c << 2);
        uint32_t e0 = p[0], e1 = p[1], e2 = p[2], e3 = p[3];
        if ((ch2[e0 >> 1] ^ (e0 & 1U)) | (ch2[e1 >> 1] ^ (e1 & 1U)) |
            (ch3[e2 >> 1] ^ (e2 & 1U)) | (ch3[e3 >> 1] ^ (e3 & 1U))) continue;
        const PairClauseAct *ca = &act_b[c];
        int na = (int)ca->n_act_a, nb = (int)ca->n_act_b, ok = 1;
        for (int k = 2; k < na; k++) { uint32_t e = ca->act_a[k]; if (ch2[e >> 1] ^ (e & 1U)) { ok = 0; break; } }
        if (!ok) continue;
        for (int k = 2; k < nb; k++) { uint32_t e = ca->act_b[k]; if (ch3[e >> 1] ^ (e & 1U)) { ok = 0; break; } }
        if (ok) fired[nf++] = (uint16_t)c;
    }
    return nf;
}

static inline void accum_pool_votes(
    const ContextPool *cp, int bucket, const uint16_t *fired, int nf, int32_t vote[CONCEPT_M]
) {
    if (cp->C <= 0 || nf <= 0) return;
    size_t base = (size_t)bucket * (size_t)cp->C;
    if (cp->w_bits == 8) {
        for (int i = 0; i < nf; i++) {
            size_t gid = base + (size_t)fired[i];
            const int8_t * __restrict wrow = cp->w_i8 + gid * CONCEPT_M;
            for (int j = 0; j < CONCEPT_M; j++) vote[j] += (int32_t)wrow[j];
        }
        return;
    }
    for (int i = 0; i < nf; i++) {
        size_t gid = base + (size_t)fired[i];
        const uint8_t *wrow = cp->w_i4 + gid * (CONCEPT_M / 2);
        for (int b = 0; b < CONCEPT_M / 2; b++) {
            uint8_t byte = wrow[b];
            vote[b << 1]       += (int32_t)((byte & 0x0FU) - 8);
            vote[(b << 1) | 1] += (int32_t)(((byte >> 4) & 0x0FU) - 8);
        }
    }
}

static inline uint32_t gather_pair_bits(const ContextPool *cp, size_t gid, int c,
                                        const uint8_t *ch0, const uint8_t *ch1,
                                        const uint8_t *ch2, const uint8_t *ch3) {
    const uint8_t *a = (c < cp->b0) ? ch0 : ch2;
    const uint8_t *b = (c < cp->b0) ? ch1 : ch3;
    const uint16_t *idx = cp->clause_idx + gid * CLAUSE_L;
    uint32_t bits = 0U;
    for (int l = 0; l < 8;  l++) bits |= ((uint32_t)a[idx[l]]) << l;
    for (int l = 8; l < 16; l++) bits |= ((uint32_t)b[idx[l]]) << l;
    return bits;
}

static inline uint16_t apply_ta_delta16(int8_t * __restrict ta, uint32_t inc_m, uint32_t dec_m) {
    uint8_t ib[16], db[16];
    unpack16_to_bytes(inc_m, ib);
    unpack16_to_bytes(dec_m, db);
    for (int l = 0; l < 16; l++) {
        int v = (int)ta[l] + (int)ib[l] - (int)db[l];
        if (v >  127) v =  127;
        if (v < -127) v = -127;
        ta[l] = (int8_t)v;
    }
    uint32_t m = 0U;
    for (int l = 0; l < 16; l++) m |= ((uint32_t)(ta[l] >= 0)) << l;
    return (uint16_t)m;
}

static inline int ctx_clause_is_mature(const ContextPool *cp, const int8_t *tp, const int8_t *tn, int cons_thresh) {
    if (cp->zstatic_mode) {
        return ((int)tp[0] >= cons_thresh);
    }
    int sum = 0;
    for (int l = 0; l < CLAUSE_L; l++) {
        int a = tp[l] < 0 ? -(int)tp[l] : (int)tp[l];
        int b = tn[l] < 0 ? -(int)tn[l] : (int)tn[l];
        sum += a + b;
    }
    return (sum >= (cons_thresh * 32));
}

static inline int ctx_clause_consolidated(const ContextPool *cp, const int8_t *tp, const int8_t *tn,
                                          int consolidate, int cons_thresh, uint64_t *rng) {
    if (!ctx_clause_is_mature(cp, tp, tn, cons_thresh)) return 0;
    uint64_t mask = (consolidate >= 2) ? 31ULL : 15ULL;
    return ((xorshift64star(rng) & mask) != 0ULL);
}

static inline void update_ctx_pool(
    ContextPool *cp, int bucket,
    const uint8_t *ch0, const uint8_t *ch1, const uint8_t *ch2, const uint8_t *ch3,
    const uint16_t *fired, int nf,
    const int upd_bits[128], const int upd_dir[128], const int upd_p[128], int n_upd,
    int ta_cap, int k_nf, int consolidate, int cons_thresh, uint64_t *rng
) {
    if (cp->C <= 0) return;
    size_t base = (size_t)bucket * (size_t)cp->C;
    uint8_t is_f[MAX_C_POOL];
    memset(is_f, 0, (size_t)cp->C);
    for (int i = 0; i < nf; i++) is_f[fired[i]] = 1U;

    /* 1. Update readout weights (int4 or int8) & accumulate signed clause agreement for TA feedback */
    for (int i = 0; i < nf; i++) {
        int c = (int)fired[i];
        size_t gid = base + (size_t)c;
        int8_t *tp = cp->ta_pos + gid * CLAUSE_L;
        int8_t *tn = cp->ta_neg + gid * CLAUSE_L;
        if (consolidate && ctx_clause_consolidated(cp, tp, tn, consolidate, cons_thresh, rng)) continue;

        int agree = 0, disagree = 0;
        if (cp->w_bits == 8) {
            int8_t *wrow = cp->w_i8 + gid * CONCEPT_M;
            for (int u = 0; u < n_upd; u++) {
                int p = upd_p[u];
                if (p <= 0) continue;
                if ((int)(xorshift64star(rng) & 127ULL) >= p) continue;
                int m = upd_bits[u];
                int dir = upd_dir[u];
                int old_w = (int)wrow[m];
                if (old_w != 0) {
                    if ((old_w > 0 && dir > 0) || (old_w < 0 && dir < 0)) agree++;
                    else disagree++;
                }
                int nw = old_w + dir;
                if (nw < -63) nw = -63;
                if (nw >  63) nw =  63;
                wrow[m] = (int8_t)nw;
            }
        } else {
            uint8_t *wrow = cp->w_i4 + gid * (CONCEPT_M / 2);
            for (int u = 0; u < n_upd; u++) {
                int p = upd_p[u];
                if (p <= 0) continue;
                if ((int)(xorshift64star(rng) & 127ULL) >= p) continue;
                int m = upd_bits[u];
                int dir = upd_dir[u];
                int b = m >> 1;
                int sh = (m & 1) << 2;
                int old_w = (int)((wrow[b] >> sh) & 0x0FU) - 8;
                if (old_w != 0) {
                    if ((old_w > 0 && dir > 0) || (old_w < 0 && dir < 0)) agree++;
                    else disagree++;
                }
                int nw = old_w + dir;
                if (nw < -7) nw = -7;
                if (nw >  7) nw =  7;
                uint8_t mask = (uint8_t)(0x0FU << sh);
                wrow[b] = (uint8_t)((wrow[b] & (uint8_t)(~mask)) | (uint8_t)(((nw + 8) & 0x0F) << sh));
            }
        }

        if (agree == disagree) continue;
        uint32_t xbits = gather_pair_bits(cp, gid, c, ch0, ch1, ch2, ch3);
        uint16_t old_ip = cp->inc_pos[gid], old_in = cp->inc_neg[gid];
        uint16_t new_ip = old_ip, new_in = old_in;

        if (cp->zstatic_mode) {
            int is_conj = (cp->z_conj_mask >= 0) && ((c & cp->z_conj_mask) == cp->z_conj_mask);
            if (agree > disagree) {
                if (tp[0] < 127 && ((xorshift64star(rng) & 7ULL) == 0ULL)) tp[0]++;
                if (is_conj) {
                    int b_inc = __builtin_popcount((unsigned int)(old_ip >> 8));
                    if (b_inc == 0) {
                        uint32_t m_up = rand_mask16_pow2(rng, 1) & 0xFF00U;
                        uint32_t m_dn = rand_mask16_pow2(rng, 5) & 0xFF00U;
                        uint32_t not_x = (~xbits) & 0xFF00U;
                        int added = 0;
                        for (int l = 8; l < 16; l++) {
                            int v = (int)tp[l];
                            if ((xbits & m_up) & (1U << l)) {
                                if (!added && v < 16) { v++; if (v >= 0) added = 1; }
                            } else if ((not_x & m_dn) & (1U << l)) {
                                if (v > -32) v--;
                            }
                            tp[l] = (int8_t)v;
                        }
                    } else {
                        for (int l = 8; l < 16; l++) {
                            if (tp[l] >= 0 && tp[l] < 127 && ((xorshift64star(rng) & 3ULL) == 0ULL)) tp[l]++;
                        }
                    }
                    uint32_t m_ip = 1U;
                    for (int l = 8; l < 16; l++) m_ip |= ((uint32_t)(tp[l] >= 0)) << l;
                    new_ip = (uint16_t)m_ip;
                }
            } else if (disagree > agree + 2 && is_conj) {
                int b_inc = __builtin_popcount((unsigned int)(old_ip >> 8));
                if (b_inc >= 1) {
                    for (int l = 8; l < 16; l++) {
                        if (tp[l] >= 0 && ((xorshift64star(rng) & 3ULL) == 0ULL)) tp[l]--;
                    }
                } else {
                    int l = 8 + (int)(xorshift64star(rng) & 7ULL);
                    if (((xbits >> l) & 1U) == 0U && tp[l] < 0 && ((xorshift64star(rng) & 3ULL) == 0ULL)) {
                        tp[l]++;
                    }
                }
                uint32_t m_ip = 1U;
                for (int l = 8; l < 16; l++) m_ip |= ((uint32_t)(tp[l] >= 0)) << l;
                new_ip = (uint16_t)m_ip;
            }
            if (new_ip != old_ip) {
                cp->inc_pos[gid] = new_ip;
                rebuild_ctx_act(cp, gid);
            }
            continue;
        }

        /* Original Wall 2 dense HV[tok] Type I / Type II TA update */
        uint32_t not_x = (~xbits) & 0xFFFFU;
        if (agree > disagree) {
            if (ta_cap <= 0 || nf <= ta_cap || ((int)(xorshift64star(rng) % (uint64_t)nf) < ta_cap)) {
                uint32_t m_mem = rand_mask16_pow2(rng, 2);
                uint32_t m_fgt = rand_mask16_pow2(rng, 3);
                new_ip = apply_ta_delta16(tp, xbits & m_mem, not_x & m_fgt);
                new_in = apply_ta_delta16(tn, not_x & m_mem, xbits & m_fgt);
            }
        } else if (disagree > agree + 2) {
            uint32_t m_t2 = rand_mask16_pow2(rng, 4);
            uint32_t both_exc = (~(uint32_t)old_ip) & (~(uint32_t)old_in) & m_t2;
            uint32_t pos_inc = not_x & both_exc;
            uint32_t neg_inc = xbits & both_exc;
            if (pos_inc) new_ip = apply_ta_delta16(tp, pos_inc, 0U);
            if (neg_inc) new_in = apply_ta_delta16(tn, neg_inc, 0U);
        }
        if (new_ip != old_ip || new_in != old_in) {
            cp->inc_pos[gid] = new_ip;
            cp->inc_neg[gid] = new_in;
            rebuild_ctx_act(cp, gid);
        }
    }

    /* 2. Stochastic unfired weakening */
    if (cp->zstatic_mode) {
        if (cp->z_conj_mask < 0) return;
        int n_weak = (cp->C >> 6);
        if (n_weak < 2) n_weak = 2;
        uint32_t cmask = (uint32_t)(cp->C - 1);
        for (int s = 0; s < n_weak; s++) {
            int c = (int)((xorshift64star(rng) & cmask) | (uint32_t)cp->z_conj_mask);
            if (c >= cp->C || is_f[c]) continue;
            size_t gid = base + (size_t)c;
            if ((cp->inc_pos[gid] >> 8) == 0U) continue;
            int8_t *tp = cp->ta_pos + gid * CLAUSE_L;
            int8_t *tn = cp->ta_neg + gid * CLAUSE_L;
            if (consolidate && ctx_clause_consolidated(cp, tp, tn, consolidate, cons_thresh, rng)) continue;
            uint32_t mp = rand_mask16_pow2(rng, k_nf) & 0xFF00U;
            if (!mp) continue;
            int changed = 0;
            uint32_t m_ip = 1U;
            for (int l = 8; l < 16; l++) {
                if ((mp >> l) & 1U) {
                    if (tp[l] > -32) {
                        int was_inc = (tp[l] >= 0);
                        tp[l]--;
                        if (was_inc != (tp[l] >= 0)) changed = 1;
                    }
                }
                m_ip |= ((uint32_t)(tp[l] >= 0)) << l;
            }
            if (changed) {
                cp->inc_pos[gid] = (uint16_t)m_ip;
                rebuild_ctx_act(cp, gid);
            }
        }
        return;
    }

    int n_weak = (nf < 6) ? (cp->C >> 4) : (cp->C >> 6);
    if (n_weak < 4) n_weak = 4;
    int eff_knf = (nf < 6 && k_nf > 2) ? (k_nf - 2) : k_nf;
    uint32_t cmask = (uint32_t)(cp->C - 1);
    for (int s = 0; s < n_weak; s++) {
        int c = (int)(xorshift64star(rng) & cmask);
        if (is_f[c]) continue;
        size_t gid = base + (size_t)c;
        int8_t *tp = cp->ta_pos + gid * CLAUSE_L;
        int8_t *tn = cp->ta_neg + gid * CLAUSE_L;
        if (consolidate && ctx_clause_consolidated(cp, tp, tn, consolidate, cons_thresh, rng)) continue;
        uint32_t mp = rand_mask16_pow2(rng, eff_knf);
        uint32_t mn = rand_mask16_pow2(rng, eff_knf);
        uint16_t old_ip = cp->inc_pos[gid], old_in = cp->inc_neg[gid];
        uint16_t new_ip = mp ? apply_ta_delta16(tp, 0U, mp) : old_ip;
        uint16_t new_in = mn ? apply_ta_delta16(tn, 0U, mn) : old_in;
        if (new_ip != old_ip || new_in != old_in) {
            cp->inc_pos[gid] = new_ip;
            cp->inc_neg[gid] = new_in;
            rebuild_ctx_act(cp, gid);
        }
    }
}

typedef struct {
    const uint8_t *t0, *t1, *t2, *t3;
    const uint8_t *a0, *a1, *a2, *a3;
    const uint8_t *b0, *b1, *b2, *b3;
    int ba, bb;
} CtxRouteView;

static inline void tm_ctx_route_view(
    const TMContextEncoder *m, uint16_t l1, uint16_t l2, uint16_t l3, uint16_t r1, uint16_t r2,
    CtxRouteView *v
) {
    int bmask = m->B - 1;
    if (m->ctx_zstatic) {
        const uint8_t *z_l1 = m->z_bit + (size_t)l1 * ROW_STRIDE;
        const uint8_t *z_l2 = m->z_bit + (size_t)l2 * ROW_STRIDE;
        const uint8_t *z_l3 = m->z_bit + (size_t)l3 * ROW_STRIDE;
        const uint8_t *z_r1 = m->z_bit + (size_t)r1 * ROW_STRIDE;
        const uint8_t *z_r2 = m->z_bit + (size_t)r2 * ROW_STRIDE;
        const uint8_t *z_sl = m->z_slow;

        if (m->causal) {
            v->t0 = z_l1; v->t1 = z_l2; v->t2 = z_sl; v->t3 = z_l1;
            v->a0 = z_l1; v->a1 = z_l2; v->a2 = z_l1; v->a3 = z_sl;
            v->b0 = z_l2; v->b1 = z_l3; v->b2 = z_sl; v->b3 = z_l1;
        } else {
            v->t0 = z_l1; v->t1 = z_r1; v->t2 = z_sl; v->t3 = z_l1;
            v->a0 = z_l1; v->a1 = z_r1; v->a2 = z_l2; v->a3 = z_l1;
            v->b0 = z_r1; v->b1 = z_l1; v->b2 = z_r2; v->b3 = z_sl;
        }
    } else {
        const uint8_t *h_l1 = m->hv_bit0 + (size_t)l1 * ROW_STRIDE;
        const uint8_t *h_l2 = m->hv_bit1 + (size_t)l2 * ROW_STRIDE;
        const uint8_t *h_l3 = m->hv_bit2 + (size_t)l3 * ROW_STRIDE;
        const uint8_t *h_r1 = m->hv_bit1 + (size_t)r1 * ROW_STRIDE;
        const uint8_t *h_r2 = m->hv_bit2 + (size_t)r2 * ROW_STRIDE;
        const uint8_t *h_sl = m->x_slow;

        v->t0 = h_l1; v->t1 = m->causal ? h_l2 : h_r1; v->t2 = h_l1; v->t3 = m->causal ? h_sl : h_r1;
        v->a0 = h_l1; v->a1 = h_l2;                    v->a2 = h_l1; v->a3 = m->causal ? h_sl : h_r1;
        v->b0 = m->causal ? h_l2 : h_r1; v->b1 = m->causal ? h_l3 : h_r2;
        v->b2 = m->causal ? h_l2 : h_r1; v->b3 = h_sl;
    }

    if (m->route_concept == 0 || !m->protos_ready) {
        v->ba = (int)(l1 & (uint16_t)bmask);
        v->bb = (int)((m->causal ? l2 : r1) & (uint16_t)bmask);
    } else if (m->route_concept == 1) {
        v->ba = (int)m->z_bkt[l1] & bmask;
        v->bb = (int)m->z_bkt[m->causal ? l2 : r1] & bmask;
    } else {
        /* route_concept == 2: content words route by concept medoid; stopwords XOR with topical z_slow_bkt */
        int zsb = m->z_slow_bkt & bmask;
        v->ba = (l1 >= 24U) ? ((int)m->z_bkt[l1] & bmask) : (((int)m->z_bkt[l1] ^ zsb) & bmask);
        if (m->causal) {
            v->bb = zsb;
        } else {
            v->bb = (r1 >= 24U) ? ((int)m->z_bkt[r1] & bmask) : (((int)m->z_bkt[r1] ^ zsb) & bmask);
        }
    }
}

static inline void accum_z_basis_votes(
    const TMContextEncoder *m, uint16_t l1, uint16_t l2, uint16_t l3, uint16_t r1, uint16_t r2,
    int32_t vote[CONCEPT_M]
) {
    if (m->z_basis) {
        uint16_t sl[4];
        if (m->causal) { sl[0] = l1; sl[1] = l2; sl[2] = l3; sl[3] = 0U; }
        else           { sl[0] = l1; sl[1] = l2; sl[2] = r1; sl[3] = r2; }

        for (int s = 0; s < 4; s++) {
            size_t sbase = (size_t)s * CONCEPT_M;
            if (m->causal && s == 3) {
                for (int w = 0; w < CONCEPT_WORDS; w++) {
                    uint64_t mask = m->z_slow_code[w];
                    while (mask) {
                        int b = (w << 6) + __builtin_ctzll(mask);
                        mask &= mask - 1ULL;
                        const int8_t * __restrict wrow = m->z_basis_w + (sbase + (size_t)b) * CONCEPT_M;
                        for (int j = 0; j < CONCEPT_M; j++) vote[j] += (int32_t)wrow[j];
                    }
                }
            } else {
                uint16_t tok = sl[s];
                if (tok < 2U) continue;
                int cnt = (int)m->z_act_cnt[tok];
                const uint16_t *zi = m->z_act_idx + (size_t)tok * CONCEPT_K;
                for (int k = 0; k < cnt; k++) {
                    const int8_t * __restrict wrow = m->z_basis_w + (sbase + (size_t)zi[k]) * CONCEPT_M;
                    for (int j = 0; j < CONCEPT_M; j++) vote[j] += (int32_t)wrow[j];
                }
            }
        }
    }
    if (m->lex_top > 0) {
        uint16_t t0 = l1;
        uint16_t t1 = m->causal ? l2 : r1;
        if (t0 >= 2U && (int)t0 < m->lex_top) {
            const int8_t * __restrict wrow = m->lex_w + (size_t)t0 * CONCEPT_M;
            for (int j = 0; j < CONCEPT_M; j++) vote[j] += ((int32_t)wrow[j]) << 2;
        }
        if (t1 >= 2U && (int)t1 < m->lex_top) {
            const int8_t * __restrict wrow = m->lex_w + ((size_t)m->lex_top + (size_t)t1) * CONCEPT_M;
            for (int j = 0; j < CONCEPT_M; j++) vote[j] += ((int32_t)wrow[j]) << 2;
        }
    }
}

static inline void update_z_basis(
    TMContextEncoder *m, uint16_t l1, uint16_t l2, uint16_t l3, uint16_t r1, uint16_t r2,
    const int upd_bits[128], const int upd_dir[128], const int upd_p[128], int n_upd,
    int consolidate, int eff_shift, uint64_t *rng
) {
    uint64_t cmask = (consolidate >= 2) ? 31ULL : 15ULL;
    uint64_t smask = (eff_shift > 0) ? ((1ULL << eff_shift) - 1ULL) : 0ULL;

    if (m->z_basis) {
        uint16_t sl[4];
        if (m->causal) { sl[0] = l1; sl[1] = l2; sl[2] = l3; sl[3] = 0U; }
        else           { sl[0] = l1; sl[1] = l2; sl[2] = r1; sl[3] = r2; }

        for (int s = 0; s < 4; s++) {
            size_t sbase = (size_t)s * CONCEPT_M;
            uint16_t act[CONCEPT_M];
            int cnt = 0;
            if (m->causal && s == 3) {
                for (int w = 0; w < CONCEPT_WORDS; w++) {
                    uint64_t mask = m->z_slow_code[w];
                    while (mask) {
                        act[cnt++] = (uint16_t)((w << 6) + __builtin_ctzll(mask));
                        mask &= mask - 1ULL;
                    }
                }
            } else {
                uint16_t tok = sl[s];
                if (tok < 2U) continue;
                cnt = (int)m->z_act_cnt[tok];
                const uint16_t *zi = m->z_act_idx + (size_t)tok * CONCEPT_K;
                for (int k = 0; k < cnt; k++) act[k] = zi[k];
            }

            for (int k = 0; k < cnt; k++) {
                if (smask && ((xorshift64star(rng) & smask) != 0ULL)) continue;
                size_t rid = sbase + (size_t)act[k];
                if (consolidate && (int)m->z_basis_ta[rid] >= m->cons_thresh && ((xorshift64star(rng) & cmask) != 0ULL)) {
                    continue;
                }
                int8_t *wrow = m->z_basis_w + rid * CONCEPT_M;
                int agree = 0, disagree = 0;
                for (int u = 0; u < n_upd; u++) {
                    int p = upd_p[u];
                    if (p <= 0) continue;
                    if ((int)(xorshift64star(rng) & 127ULL) >= p) continue;
                    int j = upd_bits[u];
                    int dir = upd_dir[u];
                    int old_w = (int)wrow[j];
                    if (old_w != 0) {
                        if ((old_w > 0 && dir > 0) || (old_w < 0 && dir < 0)) agree++;
                        else disagree++;
                    }
                    int nw = old_w + dir;
                    if (nw < -63) nw = -63;
                    if (nw >  63) nw =  63;
                    wrow[j] = (int8_t)nw;
                }
                if (agree > disagree && m->z_basis_ta[rid] < 127 && ((xorshift64star(rng) & 3ULL) == 0ULL)) {
                    m->z_basis_ta[rid]++;
                }
            }
        }
    }

    if (m->lex_top > 0) {
        uint16_t lt[2] = { l1, m->causal ? l2 : r1 };
        uint64_t lsmask = (eff_shift > 1) ? ((1ULL << (eff_shift - 1)) - 1ULL) : 0ULL;
        for (int s = 0; s < 2; s++) {
            uint16_t tok = lt[s];
            if (tok < 2U || (int)tok >= m->lex_top) continue;
            if (lsmask && ((xorshift64star(rng) & lsmask) != 0ULL)) continue;
            size_t lid = (size_t)s * (size_t)m->lex_top + (size_t)tok;
            if (consolidate && (int)m->lex_ta[lid] >= m->cons_thresh && ((xorshift64star(rng) & cmask) != 0ULL)) {
                continue;
            }
            int8_t *wrow = m->lex_w + lid * CONCEPT_M;
            int agree = 0, disagree = 0;
            for (int u = 0; u < n_upd; u++) {
                int p = upd_p[u];
                if (p <= 0) continue;
                if ((int)(xorshift64star(rng) & 127ULL) >= p) continue;
                int j = upd_bits[u];
                int dir = upd_dir[u];
                int old_w = (int)wrow[j];
                if (old_w != 0) {
                    if ((old_w > 0 && dir > 0) || (old_w < 0 && dir < 0)) agree++;
                    else disagree++;
                }
                int nw = old_w + dir;
                if (nw < -63) nw = -63;
                if (nw >  63) nw =  63;
                wrow[j] = (int8_t)nw;
            }
            if (agree > disagree && m->lex_ta[lid] < 127 && ((xorshift64star(rng) & 7ULL) == 0ULL)) {
                m->lex_ta[lid]++;
            }
        }
    }
}

/* Forward predict 512 concept bit votes from context around position t (NEVER reads toks[t]!) */
static inline void tm_ctx_predict_votes(
    const TMContextEncoder *m, uint16_t l1, uint16_t l2, uint16_t l3, uint16_t r1, uint16_t r2,
    int32_t vote[CONCEPT_M],
    uint16_t f_tr[MAX_C_POOL], int *nf_tr,
    uint16_t f_a[MAX_C_POOL],  int *nf_a, int *bkt_a,
    uint16_t f_b[MAX_C_POOL],  int *nf_b, int *bkt_b
) {
    CtxRouteView rv;
    tm_ctx_route_view(m, l1, l2, l3, r1, r2, &rv);
    *bkt_a = rv.ba;
    *bkt_b = rv.bb;

    *nf_tr = eval_ctx_pool(&m->trunk,   0,     rv.t0, rv.t1, rv.t2, rv.t3, f_tr);
    *nf_a  = eval_ctx_pool(&m->table_a, rv.ba, rv.a0, rv.a1, rv.a2, rv.a3, f_a);
    *nf_b  = eval_ctx_pool(&m->table_b, rv.bb, rv.b0, rv.b1, rv.b2, rv.b3, f_b);

    memset(vote, 0, CONCEPT_M * sizeof(int32_t));
    accum_z_basis_votes(m, l1, l2, l3, r1, r2, vote);
    accum_pool_votes(&m->trunk,   0,     f_tr, *nf_tr, vote);
    accum_pool_votes(&m->table_a, rv.ba, f_a,  *nf_a,  vote);
    accum_pool_votes(&m->table_b, rv.bb, f_b,  *nf_b,  vote);
}

static void tm_ctx_train_stream(
    TMContextEncoder *m, const uint16_t *toks, size_t n, const uint32_t word_counts[VOCAB_SIZE],
    int epochs, int update_anchor, int ta_cap, int k_nf, int consolidate, uint64_t *rng
) {
    uint16_t f_tr[MAX_C_POOL], f_a[MAX_C_POOL], f_b[MAX_C_POOL];
    int32_t  vote[CONCEPT_M];

    if (update_anchor) {
        simhash_train_stream(&m->anchor, toks, n, 4);
    }
    tm_ctx_sync_zstatic(m, word_counts);

    size_t total_steps = n * (size_t)epochs;
    size_t step_cur = 0;

    for (int ep = 1; ep <= epochs; ep++) {
        tm_ctx_reset_slow(m);
        uint16_t l1 = 0U, l2 = 0U, l3 = 0U;

        for (size_t t = 0; t < n; t++, step_cur++) {
            uint16_t w = toks[t];
            if (w == 0U) {
                l1 = l2 = l3 = 0U;
                tm_ctx_reset_slow(m);
                continue;
            }
            uint16_t r1 = (t + 1 < n) ? toks[t + 1] : 0U;
            uint16_t r2 = (t + 2 < n && r1 != 0U) ? toks[t + 2] : 0U;

            /* Train contextual Tsetlin clauses on informative content words (w >= 24) */
            if (w >= 24U && m->anchor.word_obs[w] >= 4U && (l1 >= 2U || (!m->causal && r1 >= 2U))) {
                int nf_tr, nf_a, nf_b, ba, bb;
                tm_ctx_predict_votes(m, l1, l2, l3, r1, r2, vote, f_tr, &nf_tr, f_a, &nf_a, &ba, f_b, &nf_b, &bb);

                /* Pure-integer annealing of w_shift: base -> +1 after 50% -> +2 after 75% */
                int eff_shift = m->w_shift;
                if (m->w_shift > 0 && total_steps > 0) {
                    if (step_cur * 4ULL >= total_steps * 3ULL) eff_shift = m->w_shift + 2;
                    else if (step_cur * 2ULL >= total_steps)   eff_shift = m->w_shift + 1;
                }

                const uint64_t *tgt_code = m->anchor.codes[w];
                int upd_bits[128], upd_dir[128], upd_p[128], n_upd = 0;
                const int T = (m->z_basis || m->lex_top > 0) ? 512 : ((m->w_bits == 8) ? 256 : (m->ctx_zstatic ? 64 : 48));

                /* Exact 8:1 Bayesian Posterior-Preserving Tsetlin Sampling (0 FP!):
                 *   All 32 positive bits at 100% + uniform 1/8 sample (~60 bits) of the 480 negative bits.
                 *   Exact Granmo equilibrium: v* = T * (9p - 1) / (7p + 1) — strictly monotonic in P(bit=1|ctx)! */
                for (int j = 0; j < CONCEPT_M && n_upd < 128; j++) {
                    if (bit512_get(tgt_code, j)) {
                        int32_t v = vote[j];
                        if (v < -T) v = -T;
                        if (v >  T) v =  T;
                        upd_bits[n_upd] = j;
                        upd_dir[n_upd]  = 1;
                        upd_p[n_upd]    = (int)(((T - v) * 128) / (2 * T));
                        n_upd++;
                    } else if ((xorshift64star(rng) & 7ULL) == 0ULL) {
                        int32_t v = vote[j];
                        if (v < -T) v = -T;
                        if (v >  T) v =  T;
                        upd_bits[n_upd] = j;
                        upd_dir[n_upd]  = -1;
                        upd_p[n_upd]    = (int)(((T + v) * 128) / (2 * T));
                        n_upd++;
                    }
                }

                CtxRouteView rv;
                tm_ctx_route_view(m, l1, l2, l3, r1, r2, &rv);

                update_z_basis(m, l1, l2, l3, r1, r2, upd_bits, upd_dir, upd_p, n_upd, consolidate, eff_shift, rng);
                /* Also anneal pool update probabilities when w_shift > 0 */
                if (eff_shift > 1) {
                    int p_pool[128];
                    int ps = eff_shift - 1;
                    for (int u = 0; u < n_upd; u++) p_pool[u] = upd_p[u] >> ps;
                    update_ctx_pool(&m->trunk,   0,     rv.t0, rv.t1, rv.t2, rv.t3, f_tr, nf_tr, upd_bits, upd_dir, p_pool, n_upd, ta_cap, k_nf, consolidate, m->cons_thresh, rng);
                    update_ctx_pool(&m->table_a, rv.ba, rv.a0, rv.a1, rv.a2, rv.a3, f_a,  nf_a,  upd_bits, upd_dir, p_pool, n_upd, ta_cap, k_nf, consolidate, m->cons_thresh, rng);
                    update_ctx_pool(&m->table_b, rv.bb, rv.b0, rv.b1, rv.b2, rv.b3, f_b,  nf_b,  upd_bits, upd_dir, p_pool, n_upd, ta_cap, k_nf, consolidate, m->cons_thresh, rng);
                } else {
                    update_ctx_pool(&m->trunk,   0,     rv.t0, rv.t1, rv.t2, rv.t3, f_tr, nf_tr, upd_bits, upd_dir, upd_p, n_upd, ta_cap, k_nf, consolidate, m->cons_thresh, rng);
                    update_ctx_pool(&m->table_a, rv.ba, rv.a0, rv.a1, rv.a2, rv.a3, f_a,  nf_a,  upd_bits, upd_dir, upd_p, n_upd, ta_cap, k_nf, consolidate, m->cons_thresh, rng);
                    update_ctx_pool(&m->table_b, rv.bb, rv.b0, rv.b1, rv.b2, rv.b3, f_b,  nf_b,  upd_bits, upd_dir, upd_p, n_upd, ta_cap, k_nf, consolidate, m->cons_thresh, rng);
                }
            }

            l3 = l2; l2 = l1; l1 = w;
            tm_ctx_advance_slow(m, w);
        }
    }
}

/* ---------- Test 1: Intrinsic Semantic Alignment, Paraphrase & Polysemy Evaluators ---------- */

typedef struct {
    int label;
    uint16_t a, b;
} SynPair;

static int load_syn_pairs(const char *path, SynPair out[MAX_SYN_PAIRS]) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", path); return 0; }
    int n = 0;
    char wa[64], wb[64], dm[16];
    int lbl, ia, ib;
    while (n < MAX_SYN_PAIRS && fscanf(f, "%d %d %d %63s %63s %15s", &lbl, &ia, &ib, wa, wb, dm) == 6) {
        out[n].label = lbl;
        out[n].a = (uint16_t)ia;
        out[n].b = (uint16_t)ib;
        n++;
    }
    fclose(f);
    return n;
}

typedef struct {
    int64_t auroc_x10000;
    int64_t syn_ov_x100;
    int64_t rnd_ov_x100;
    int64_t rec10_x100;
    int64_t rec50_x100;
    int64_t bit_ent_x100;
    int     dead_bits;
} SynMetrics;

static SynMetrics eval_syn_codebook(const uint64_t codes[VOCAB_SIZE][CONCEPT_WORDS],
                                    const SynPair *pairs, int n_pairs, int compute_nn) {
    SynMetrics res;
    memset(&res, 0, sizeof(res));

    int pos_sc[MAX_SYN_PAIRS], neg_sc[MAX_SYN_PAIRS];
    int n_pos = 0, n_neg = 0;
    int64_t sum_pos = 0, sum_neg = 0;

    for (int i = 0; i < n_pairs; i++) {
        int ov = popcnt512_and(codes[pairs[i].a], codes[pairs[i].b]);
        if (pairs[i].label == 1) {
            pos_sc[n_pos++] = ov;
            sum_pos += ov;
        } else {
            neg_sc[n_neg++] = ov;
            sum_neg += ov;
        }
    }
    if (n_pos > 0) res.syn_ov_x100 = (sum_pos * 100LL) / n_pos;
    if (n_neg > 0) res.rnd_ov_x100 = (sum_neg * 100LL) / n_neg;

    int64_t wins2 = 0;
    for (int i = 0; i < n_pos; i++) {
        for (int j = 0; j < n_neg; j++) {
            if (pos_sc[i] > neg_sc[j]) wins2 += 2;
            else if (pos_sc[i] == neg_sc[j]) wins2 += 1;
        }
    }
    if (n_pos > 0 && n_neg > 0) {
        res.auroc_x10000 = (wins2 * 10000LL) / (2LL * n_pos * n_neg);
    }

    if (compute_nn && n_pos > 0) {
        int hit10 = 0, hit50 = 0;
        for (int i = 0; i < n_pairs; i++) {
            if (pairs[i].label != 1) continue;
            uint16_t a = pairs[i].a, b = pairs[i].b;
            int ov_ab = popcnt512_and(codes[a], codes[b]);
            int higher = 0;
            for (int v = 2; v < VOCAB_SIZE; v++) {
                if (v == a || v == b) continue;
                int ov = popcnt512_and(codes[a], codes[v]);
                if (ov > ov_ab) higher++;
            }
            if (higher < 10) hit10++;
            if (higher < 50) hit50++;
        }
        res.rec10_x100 = ((int64_t)hit10 * 10000LL) / n_pos;
        res.rec50_x100 = ((int64_t)hit50 * 10000LL) / n_pos;
    }

    /* Bit balance across vocabulary (measures anti-collapse!) */
    int64_t dev_sum = 0;
    int dead = 0;
    for (int j = 0; j < CONCEPT_M; j++) {
        int cnt = 0;
        for (int v = 24; v < VOCAB_SIZE; v++) cnt += bit512_get(codes[v], j);
        int target = (VOCAB_SIZE - 24) / 16; /* expected ~510 for K=32/512 */
        int diff = cnt - target;
        if (diff < 0) diff = -diff;
        dev_sum += diff;
        if (cnt < 10 || cnt > (VOCAB_SIZE - 24) / 2) dead++;
    }
    int64_t avg_dev = dev_sum / CONCEPT_M;
    int64_t expected = (VOCAB_SIZE - 24) / 16;
    int64_t bal = 10000LL - (avg_dev * 10000LL) / (expected > 0 ? expected : 1);
    if (bal < 0) bal = 0;
    res.bit_ent_x100 = bal;
    res.dead_bits = dead;
    return res;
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

/* Pool a short phrase into a single 32-of-512 concept bitboard */
static void encode_phrase(const uint16_t *toks, int n,
                          const uint64_t codes[VOCAB_SIZE][CONCEPT_WORDS],
                          TMContextEncoder *tm, int use_tm_blend,
                          uint64_t out[CONCEPT_WORDS]) {
    int32_t acc[CONCEPT_M];
    memset(acc, 0, sizeof(acc));
    int32_t vote[CONCEPT_M];
    uint16_t f_tr[MAX_C_POOL], f_a[MAX_C_POOL], f_b[MAX_C_POOL];
    if (use_tm_blend && tm != NULL) tm_ctx_reset_slow(tm);

    for (int i = 0; i < n; i++) {
        uint16_t w = toks[i];
        int wt = (w >= 24U) ? 4 : 1;
        for (int j = 0; j < CONCEPT_M; j++) {
            if (bit512_get(codes[w], j)) acc[j] += wt * 16;
        }
        if (use_tm_blend && tm != NULL) {
            uint16_t l1 = (i >= 1) ? toks[i - 1] : 0U;
            uint16_t l2 = (i >= 2) ? toks[i - 2] : 0U;
            uint16_t l3 = (i >= 3) ? toks[i - 3] : 0U;
            uint16_t r1 = (i + 1 < n) ? toks[i + 1] : 0U;
            uint16_t r2 = (i + 2 < n) ? toks[i + 2] : 0U;
            int nf_tr, nf_a, nf_b, ba, bb;
            tm_ctx_predict_votes(tm, l1, l2, l3, r1, r2, vote, f_tr, &nf_tr, f_a, &nf_a, &ba, f_b, &nf_b, &bb);
            uint64_t zc[CONCEPT_WORDS];
            scores_to_code_split(vote, zc);
            for (int j = 0; j < CONCEPT_M; j++) {
                if (bit512_get(zc, j)) acc[j] += 12;
            }
            tm_ctx_advance_slow(tm, w);
        }
    }
    scores_to_code_split(acc, out);
}

static void eval_paraphrases(const char *path,
                             const uint64_t codes[VOCAB_SIZE][CONCEPT_WORDS],
                             TMContextEncoder *tm, int use_tm_blend,
                             int64_t *auroc_x10000, int64_t *pos_ov_x100, int64_t *neg_ov_x100) {
    FILE *f = fopen(path, "r");
    if (!f) return;
    int pos_sc[MAX_PARA_PAIRS], neg_sc[MAX_PARA_PAIRS];
    int n_pos = 0, n_neg = 0;
    int64_t sp = 0, sn = 0;
    int lbl;
    char s1[256], s2[256];
    while (fscanf(f, "%d %255s %255s", &lbl, s1, s2) == 3) {
        uint16_t t1[32], t2[32];
        int n1 = parse_id_list(s1, t1, 32);
        int n2 = parse_id_list(s2, t2, 32);
        uint64_t z1[CONCEPT_WORDS], z2[CONCEPT_WORDS];
        encode_phrase(t1, n1, codes, tm, use_tm_blend, z1);
        encode_phrase(t2, n2, codes, tm, use_tm_blend, z2);
        int ov = popcnt512_and(z1, z2);
        if (lbl == 1) { pos_sc[n_pos++] = ov; sp += ov; }
        else          { neg_sc[n_neg++] = ov; sn += ov; }
    }
    fclose(f);
    *pos_ov_x100 = n_pos ? (sp * 100LL) / n_pos : 0;
    *neg_ov_x100 = n_neg ? (sn * 100LL) / n_neg : 0;
    int64_t w2 = 0;
    for (int i = 0; i < n_pos; i++) {
        for (int j = 0; j < n_neg; j++) {
            if (pos_sc[i] > neg_sc[j]) w2 += 2;
            else if (pos_sc[i] == neg_sc[j]) w2 += 1;
        }
    }
    *auroc_x10000 = (n_pos && n_neg) ? (w2 * 10000LL) / (2LL * n_pos * n_neg) : 5000;
}

/* Polysemy Disambiguation: static codes have 32/32 overlap (0% separation); contextual z_ctx separates senses! */
static void eval_polysemy(const char *path, TMContextEncoder *tm,
                          int64_t *same_word_ov_x100, int64_t *sep_pct_x100) {
    FILE *f = fopen(path, "r");
    if (!f) { *same_word_ov_x100 = 3200; *sep_pct_x100 = 0; return; }
    if (!tm) { fclose(f); *same_word_ov_x100 = 3200; *sep_pct_x100 = 0; return; }

    int tid, p1, p2, n = 0;
    char wname[64], s1[256], s2[256];
    int64_t ov_sum = 0;
    int32_t v1[CONCEPT_M], v2[CONCEPT_M];
    uint16_t f_tr[MAX_C_POOL], f_a[MAX_C_POOL], f_b[MAX_C_POOL];

    while (fscanf(f, "%d %63s %d %255s %d %255s", &tid, wname, &p1, s1, &p2, s2) == 6) {
        uint16_t t1[32], t2[32];
        int n1 = parse_id_list(s1, t1, 32);
        int n2 = parse_id_list(s2, t2, 32);

        tm_ctx_reset_slow(tm);
        for (int i = 0; i < p1; i++) tm_ctx_advance_slow(tm, t1[i]);
        int nf_tr, nf_a, nf_b, ba, bb;
        tm_ctx_predict_votes(tm,
                             p1 >= 1 ? t1[p1 - 1] : 0U, p1 >= 2 ? t1[p1 - 2] : 0U, p1 >= 3 ? t1[p1 - 3] : 0U,
                             p1 + 1 < n1 ? t1[p1 + 1] : 0U, p1 + 2 < n1 ? t1[p1 + 2] : 0U,
                             v1, f_tr, &nf_tr, f_a, &nf_a, &ba, f_b, &nf_b, &bb);
        uint64_t z1[CONCEPT_WORDS];
        scores_to_code_split(v1, z1);

        tm_ctx_reset_slow(tm);
        for (int i = 0; i < p2; i++) tm_ctx_advance_slow(tm, t2[i]);
        tm_ctx_predict_votes(tm,
                             p2 >= 1 ? t2[p2 - 1] : 0U, p2 >= 2 ? t2[p2 - 2] : 0U, p2 >= 3 ? t2[p2 - 3] : 0U,
                             p2 + 1 < n2 ? t2[p2 + 1] : 0U, p2 + 2 < n2 ? t2[p2 + 2] : 0U,
                             v2, f_tr, &nf_tr, f_a, &nf_a, &ba, f_b, &nf_b, &bb);
        uint64_t z2[CONCEPT_WORDS];
        scores_to_code_split(v2, z2);

        ov_sum += popcnt512_and(z1, z2);
        n++;
    }
    fclose(f);
    if (n > 0) {
        *same_word_ov_x100 = (ov_sum * 100LL) / n;
        *sep_pct_x100 = ((3200LL - *same_word_ov_x100) * 10000LL) / 3200LL;
    }
}

/* Held-out stream contextual concept prediction accuracy + exact 1-core decode latency */
static void eval_ctx_stream(
    TMContextEncoder *tm, const uint16_t *toks, size_t n,
    const uint64_t ref_codes[VOCAB_SIZE][CONCEPT_WORDS],
    int64_t *ov_x100, int64_t *fire_pct_x100, uint64_t *decode_ns, uint64_t *pred_cnt
) {
    tm_ctx_reset_slow(tm);
    uint16_t l1 = 0U, l2 = 0U, l3 = 0U;
    int32_t vote[CONCEPT_M];
    uint16_t f_tr[MAX_C_POOL], f_a[MAX_C_POOL], f_b[MAX_C_POOL];
    uint64_t ov_sum = 0ULL, fire_sum = 0ULL, cnt = 0ULL;
    uint64_t c_act = (uint64_t)(tm->C_trunk + 2 * tm->C_half);

    uint64_t t0 = now_ns();
    for (size_t t = 0; t < n; t++) {
        uint16_t w = toks[t];
        if (w == 0U) { l1 = l2 = l3 = 0U; tm_ctx_reset_slow(tm); continue; }
        uint16_t r1 = (t + 1 < n) ? toks[t + 1] : 0U;
        uint16_t r2 = (t + 2 < n && r1 != 0U) ? toks[t + 2] : 0U;
        if (w >= 24U && (l1 >= 2U || (!tm->causal && r1 >= 2U))) {
            int nf_tr, nf_a, nf_b, ba, bb;
            tm_ctx_predict_votes(tm, l1, l2, l3, r1, r2, vote, f_tr, &nf_tr, f_a, &nf_a, &ba, f_b, &nf_b, &bb);
            fire_sum += (uint64_t)(nf_tr + nf_a + nf_b);
            uint64_t zpred[CONCEPT_WORDS];
            scores_to_code_split(vote, zpred);
            ov_sum += (uint64_t)popcnt512_and(zpred, ref_codes[w]);
            cnt++;
        }
        l3 = l2; l2 = l1; l1 = w;
        tm_ctx_advance_slow(tm, w);
    }
    *decode_ns     = now_ns() - t0;
    *pred_cnt      = cnt;
    *ov_x100       = cnt ? (int64_t)((ov_sum * 100ULL) / cnt) : 0;
    if (fire_pct_x100) *fire_pct_x100 = (cnt && c_act) ? (int64_t)((fire_sum * 10000ULL) / (cnt * c_act)) : 0;
}

static int64_t compute_ctx_polar_x100(const TMContextEncoder *m) {
    const ContextPool *ps[3] = { &m->trunk, &m->table_a, &m->table_b };
    uint64_t sum = 0ULL, den = 0ULL;
    for (int k = 0; k < 3; k++) {
        if (ps[k]->C <= 0) continue;
        size_t tot_c = (size_t)ps[k]->num_buckets * (size_t)ps[k]->C;
        if (ps[k]->zstatic_mode) {
            for (size_t g = 0; g < tot_c; g++) {
                int a = ps[k]->ta_pos[g * CLAUSE_L];
                if (a < 0) a = -a;
                sum += (uint64_t)a;
            }
            den += (uint64_t)tot_c;
        } else {
            size_t n = tot_c * CLAUSE_L;
            for (size_t i = 0; i < n; i++) {
                int a = ps[k]->ta_pos[i]; if (a < 0) a = -a;
                int b = ps[k]->ta_neg[i]; if (b < 0) b = -b;
                sum += (uint64_t)(a + b);
            }
            den += (uint64_t)n * 2ULL;
        }
    }
    return den ? (int64_t)((sum * 100ULL) / den) : 0;
}

static int64_t compute_ctx_cons_pct_x100(const TMContextEncoder *m) {
    const ContextPool *ps[3] = { &m->trunk, &m->table_a, &m->table_b };
    uint64_t mat = 0ULL, tot = 0ULL;
    for (int k = 0; k < 3; k++) {
        if (ps[k]->C <= 0) continue;
        size_t tot_c = (size_t)ps[k]->num_buckets * (size_t)ps[k]->C;
        for (size_t g = 0; g < tot_c; g++) {
            const int8_t *tp = ps[k]->ta_pos + g * CLAUSE_L;
            const int8_t *tn = ps[k]->ta_neg + g * CLAUSE_L;
            if (ctx_clause_is_mature(ps[k], tp, tn, m->cons_thresh)) mat++;
        }
        tot += (uint64_t)tot_c;
    }
    return tot ? (int64_t)((mat * 10000ULL) / tot) : 0;
}

static int64_t compute_syn_same_bkt_x100(const TMContextEncoder *m, const SynPair *pairs, int n_pairs) {
    if (!m || !m->protos_ready || n_pairs <= 0) return 0;
    int pos = 0, same = 0;
    for (int i = 0; i < n_pairs; i++) {
        if (pairs[i].label != 1) continue;
        pos++;
        if (m->z_bkt[pairs[i].a] == m->z_bkt[pairs[i].b]) same++;
    }
    return pos ? ((int64_t)same * 10000LL) / pos : 0;
}

/* ---------- Test 2: Zero-Shot Synonym Transfer (100% Pure-Tsetlin Downstream Engine, 0 FP) ----------
 *
 * Sparse-Bitboard Pure-Tsetlin Machine with Logical Occam Cap (max_inc = 1..2 literals/clause):
 *   On K=32 of M=512 sparse concept bitboards, synonyms share ~8-12 active bits.
 *   Uncapped clauses memorize 20+ exact bits of one word (acting as a word-ID table and failing
 *   zero-shot). Occam-capped short clauses (1-literal concepts for single-slot, 2-literal cross-slot
 *   conjunctions for compositional rules) + local int8 Tsetlin weights generalize directly to unseen synonyms!
 */

typedef struct {
    int n_cls;
    int n_feat;
    int C_pool;      /* shared coalesced sparse clauses (each covers 2 sampled bits!) */
    int is_two_slot; /* 1 -> literal 0 from slot 0 [0..511], literal 1 from slot 1 [512..1023] */
    uint16_t *lit_idx; /* [C_pool * 2] */
    int8_t   *ta;      /* [C_pool * 2] positive-literal TA states [-127..+127] */
    int8_t   *w;       /* [n_cls * C_pool] int8 clause votes [-15..+15] */
} DownstreamTM;

static void dtm_init(DownstreamTM *d, int n_cls, int n_feat, int C_pool, int is_two_slot, uint64_t seed) {
    memset(d, 0, sizeof(*d));
    d->n_cls = n_cls;
    d->n_feat = n_feat;
    d->C_pool = C_pool;
    d->is_two_slot = is_two_slot;
    d->lit_idx = (uint16_t *)alloc_aligned_zero(32, (size_t)C_pool * 2ULL * sizeof(uint16_t));
    d->ta      = (int8_t   *)alloc_aligned_zero(32, (size_t)C_pool * 2ULL);
    d->w       = (int8_t   *)alloc_aligned_zero(32, (size_t)n_cls * (size_t)C_pool);

    uint64_t st = seed ^ 0xD7415A7E12345678ULL;
    for (int c = 0; c < C_pool; c++) {
        if (!is_two_slot) {
            if (c < n_feat) {
                /* First 512 clauses: exact 1-literal concept detectors (Occam order-1) */
                d->lit_idx[c * 2]     = (uint16_t)c;
                d->lit_idx[c * 2 + 1] = (uint16_t)c;
                d->ta[c * 2]          = 16;   /* INCLUDE bit c */
                d->ta[c * 2 + 1]      = -127; /* EXCLUDE duplicate */
            } else {
                /* Remaining clauses: 2-literal concept conjunctions (Occam order-2) */
                uint16_t a = (uint16_t)(splitmix64_next(&st) % (uint64_t)n_feat);
                uint16_t b = (uint16_t)(splitmix64_next(&st) % (uint64_t)n_feat);
                if (b == a) b = (uint16_t)((a + 1U) % (uint16_t)n_feat);
                d->lit_idx[c * 2]     = a;
                d->lit_idx[c * 2 + 1] = b;
                d->ta[c * 2]          = 8;
                d->ta[c * 2 + 1]      = 8;
            }
        } else {
            /* Two-slot compositional rules:
             * [0..511]: slot-0 concept bit; [512..1023]: slot-1 concept bit;
             * [1024..C_pool-1]: true cross-slot conjunction (slot0_bit AND slot1_bit)! */
            if (c < CONCEPT_M) {
                d->lit_idx[c * 2]     = (uint16_t)c;
                d->lit_idx[c * 2 + 1] = (uint16_t)c;
                d->ta[c * 2]          = 16;
                d->ta[c * 2 + 1]      = -127;
            } else if (c < 2 * CONCEPT_M) {
                d->lit_idx[c * 2]     = (uint16_t)c;
                d->lit_idx[c * 2 + 1] = (uint16_t)c;
                d->ta[c * 2]          = 16;
                d->ta[c * 2 + 1]      = -127;
            } else {
                uint16_t a = (uint16_t)(splitmix64_next(&st) & (CONCEPT_M - 1));
                uint16_t b = (uint16_t)(CONCEPT_M + (splitmix64_next(&st) & (CONCEPT_M - 1)));
                d->lit_idx[c * 2]     = a;
                d->lit_idx[c * 2 + 1] = b;
                d->ta[c * 2]          = 4;
                d->ta[c * 2 + 1]      = 4;
            }
        }
    }
}

static void dtm_free(DownstreamTM *d) {
    free(d->lit_idx); free(d->ta); free(d->w);
    memset(d, 0, sizeof(*d));
}

static int dtm_eval_pool(const DownstreamTM *d, const uint8_t *x, uint16_t *fired) {
    int nf = 0, C = d->C_pool;
    for (int c = 0; c < C; c++) {
        int t0 = (int)d->ta[c * 2], t1 = (int)d->ta[c * 2 + 1];
        if (t0 < 0 && t1 < 0) continue; /* never fire an empty universal clause */
        if (t0 >= 0 && !x[d->lit_idx[c * 2]]) continue;
        if (t1 >= 0 && !x[d->lit_idx[c * 2 + 1]]) continue;
        fired[nf++] = (uint16_t)c;
    }
    return nf;
}

static void dtm_update(DownstreamTM *d, const uint8_t *x, int y_true, int T, uint64_t *rng) {
    uint16_t fired[4096];
    int nf = dtm_eval_pool(d, x, fired);

    for (int cls = 0; cls < d->n_cls; cls++) {
        int y = (cls == y_true) ? 1 : 0;
        int dir = y ? 1 : -1;
        int8_t *wrow = d->w + (size_t)cls * (size_t)d->C_pool;
        int vote = 0;
        for (int i = 0; i < nf; i++) vote += (int)wrow[fired[i]];
        int vc = vote;
        if (vc >  T) vc =  T;
        if (vc < -T) vc = -T;
        int p_upd = y ? (T - vc) : (T + vc);
        if (p_upd <= 0) continue;

        for (int i = 0; i < nf; i++) {
            if ((int)(xorshift64star(rng) % (uint64_t)(2 * T)) >= p_upd) continue;
            int c = (int)fired[i];
            int old_w = (int)wrow[c];
            int nw = old_w + dir;
            if (nw < -15) nw = -15;
            if (nw >  15) nw =  15;
            wrow[c] = (int8_t)nw;

            /* Pure Tsetlin TA reinforcement on 2-literal conjunction clauses */
            if (c >= d->n_feat && old_w != 0) {
                if ((old_w > 0 && dir > 0) || (old_w < 0 && dir < 0)) {
                    if (d->ta[c * 2]     < 127) d->ta[c * 2]++;
                    if (d->ta[c * 2 + 1] < 127) d->ta[c * 2 + 1]++;
                } else {
                    if (d->ta[c * 2]     > -16 && ((xorshift64star(rng) & 7ULL) == 0ULL)) d->ta[c * 2]--;
                    if (d->ta[c * 2 + 1] > -16 && ((xorshift64star(rng) & 7ULL) == 0ULL)) d->ta[c * 2 + 1]--;
                }
            }
        }
    }
}

static int dtm_predict(const DownstreamTM *d, const uint8_t *x) {
    uint16_t fired[4096];
    int nf = dtm_eval_pool(d, x, fired);
    int best_c = 0, best_v = -2147483647;
    for (int cls = 0; cls < d->n_cls; cls++) {
        const int8_t *wrow = d->w + (size_t)cls * (size_t)d->C_pool;
        int v = 0;
        for (int i = 0; i < nf; i++) v += (int)wrow[fired[i]];
        if (v > best_v) { best_v = v; best_c = cls; }
    }
    return best_c;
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
    if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", path); return -1; }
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

static inline void unpack_code512(const uint64_t code[CONCEPT_WORDS], uint8_t out[CONCEPT_M]) {
    for (int j = 0; j < CONCEPT_M; j++) out[j] = (uint8_t)bit512_get(code, j);
}

/*
 * Test 2A: Real-sentence 8-class Zero-Shot Synonym Transfer (Set A Train -> Set B Unseen Test)
 *   repr_mode == 0: static codebook z(tok)
 *   repr_mode == 1: context-only z_ctx(sentence) with TARGET WORD MASKED OUT!
 *   repr_mode == 2: vote-weighted blended z_blend = Top-K(24*z_static + clamp(vote_ctx))
 */
static void run_test2_sentence_transfer(
    const TransferCats *tc, const uint16_t *val_toks, size_t n_val,
    const uint64_t codes[VOCAB_SIZE][CONCEPT_WORDS],
    TMContextEncoder *tm, int repr_mode, uint64_t seed,
    int64_t *train_acc_x100, int64_t *zs_acc_x100, int *out_ntr, int *out_nte
) {
    int8_t w_split[VOCAB_SIZE];
    int8_t w_cat[VOCAB_SIZE];
    memset(w_split, 0, sizeof(w_split));
    memset(w_cat, -1, sizeof(w_cat));
    for (int c = 0; c < tc->n_cats; c++) {
        for (int i = 0; i < tc->n_a[c]; i++) { w_split[tc->words_a[c][i]] = 1; w_cat[tc->words_a[c][i]] = (int8_t)c; }
        for (int i = 0; i < tc->n_b[c]; i++) { w_split[tc->words_b[c][i]] = 2; w_cat[tc->words_b[c][i]] = (int8_t)c; }
    }

    uint8_t *tr_x = (uint8_t *)alloc_aligned_zero(32, (size_t)MAX_SENT_EX * CONCEPT_M);
    uint8_t *te_x = (uint8_t *)alloc_aligned_zero(32, (size_t)MAX_SENT_EX * CONCEPT_M);
    int     *tr_y = (int     *)calloc(MAX_SENT_EX, sizeof(int));
    int     *te_y = (int     *)calloc(MAX_SENT_EX, sizeof(int));
    int n_tr = 0, n_te = 0;
    int tr_per_cat[MAX_CATS] = {0}, te_per_cat[MAX_CATS] = {0};

    if (tm) tm_ctx_reset_slow(tm);
    uint16_t l1 = 0U, l2 = 0U, l3 = 0U;
    int32_t vote[CONCEPT_M];
    uint16_t f_tr[MAX_C_POOL], f_a[MAX_C_POOL], f_b[MAX_C_POOL];

    for (size_t t = 0; t < n_val; t++) {
        uint16_t w = val_toks[t];
        if (w == 0U) { l1 = l2 = l3 = 0U; if (tm) tm_ctx_reset_slow(tm); continue; }
        uint16_t r1 = (t + 1 < n_val) ? val_toks[t + 1] : 0U;
        uint16_t r2 = (t + 2 < n_val && r1 != 0U) ? val_toks[t + 2] : 0U;

        int sp = w_split[w];
        if (sp != 0) {
            int cat = w_cat[w];
            int take = (sp == 1) ? (tr_per_cat[cat] < 250 && n_tr < MAX_SENT_EX)
                                 : (te_per_cat[cat] < 250 && n_te < MAX_SENT_EX);
            if (take) {
                uint64_t z[CONCEPT_WORDS];
                if (repr_mode == 0 || !tm) {
                    memcpy(z, codes[w], sizeof(z));
                } else {
                    int nf_tr, nf_a, nf_b, ba, bb;
                    tm_ctx_predict_votes(tm, l1, l2, l3, r1, r2, vote, f_tr, &nf_tr, f_a, &nf_a, &ba, f_b, &nf_b, &bb);
                    if (repr_mode == 1) {
                        scores_to_code_split(vote, z);
                    } else {
                        /* True vote-weighted blend: normalize contextual vote by T before mixing with static bits */
                        int32_t bl[CONCEPT_M];
                        int T_sc = (tm->z_basis || tm->lex_top > 0) ? 512 : ((tm->w_bits == 8) ? 256 : (tm->ctx_zstatic ? 64 : 48));
                        for (int j = 0; j < CONCEPT_M; j++) {
                            int32_t vc = (vote[j] * 48) / T_sc;
                            if (vc < -24) vc = -24;
                            if (vc >  48) vc =  48;
                            bl[j] = (bit512_get(codes[w], j) ? 28 : 0) + vc;
                        }
                        scores_to_code_split(bl, z);
                    }
                }
                if (sp == 1) {
                    unpack_code512(z, tr_x + (size_t)n_tr * CONCEPT_M);
                    tr_y[n_tr++] = cat;
                    tr_per_cat[cat]++;
                } else {
                    unpack_code512(z, te_x + (size_t)n_te * CONCEPT_M);
                    te_y[n_te++] = cat;
                    te_per_cat[cat]++;
                }
            }
        }
        l3 = l2; l2 = l1; l1 = w;
        if (tm) tm_ctx_advance_slow(tm, w);
    }

    /* Train Occam-Capped Sparse Pure-Tsetlin 8-Class Classifier STRICTLY on Set A (class-balanced sampling!) */
    int cat_idx[MAX_CATS][300];
    int cat_cnt[MAX_CATS] = {0};
    for (int i = 0; i < n_tr; i++) {
        int c = tr_y[i];
        if (cat_cnt[c] < 300) cat_idx[c][cat_cnt[c]++] = i;
    }

    DownstreamTM dtm;
    dtm_init(&dtm, tc->n_cats, CONCEPT_M, 1536, 0, seed ^ 0x11111111ULL);
    uint64_t rng = seed ^ 0x7E572A0012345678ULL;
    for (int step = 0; step < 24000; step++) {
        int c = (int)(xorshift64star(&rng) % (uint64_t)tc->n_cats);
        if (cat_cnt[c] == 0) continue;
        int idx = cat_idx[c][xorshift64star(&rng) % (uint64_t)cat_cnt[c]];
        dtm_update(&dtm, tr_x + (size_t)idx * CONCEPT_M, c, 48, &rng);
    }

    /* Macro-averaged 8-class accuracy (chance = exactly 12.50% regardless of class counts!) */
    int tr_ok_c[MAX_CATS] = {0}, tr_tot_c[MAX_CATS] = {0};
    int te_ok_c[MAX_CATS] = {0}, te_tot_c[MAX_CATS] = {0};
    for (int i = 0; i < n_tr; i++) {
        int c = tr_y[i]; tr_tot_c[c]++;
        if (dtm_predict(&dtm, tr_x + (size_t)i * CONCEPT_M) == c) tr_ok_c[c]++;
    }
    for (int i = 0; i < n_te; i++) {
        int c = te_y[i]; te_tot_c[c]++;
        if (dtm_predict(&dtm, te_x + (size_t)i * CONCEPT_M) == c) te_ok_c[c]++;
    }
    int64_t tr_mac = 0, te_mac = 0;
    int tr_nc = 0, te_nc = 0;
    for (int c = 0; c < tc->n_cats; c++) {
        if (tr_tot_c[c] > 0) { tr_mac += ((int64_t)tr_ok_c[c] * 10000LL) / tr_tot_c[c]; tr_nc++; }
        if (te_tot_c[c] > 0) { te_mac += ((int64_t)te_ok_c[c] * 10000LL) / te_tot_c[c]; te_nc++; }
    }

    *train_acc_x100 = tr_nc ? (tr_mac / tr_nc) : 0;
    *zs_acc_x100    = te_nc ? (te_mac / te_nc) : 0;
    *out_ntr = n_tr; *out_nte = n_te;

    dtm_free(&dtm);
    free(tr_x); free(te_x); free(tr_y); free(te_y);
}

/* Test 2B: Zero-Shot 2-Slot Compositional Rule Transfer (0% word overlap in BOTH slots!) */
static void run_test2_compositional_rules(
    const TransferCats *tc, const uint64_t codes[VOCAB_SIZE][CONCEPT_WORDS],
    uint64_t seed, int64_t *train_acc_x100, int64_t *zs_acc_x100
) {
    /* 6 compositional rules over (cat1, cat2) pairs:
     * 0: (animal=0, emo_neg=6)   1: (animal=0, nature=4)
     * 2: (family=1, place=2)     3: (vehicle=3, place=2)
     * 4: (tech=7,   emo_pos=5)   5: (tech=7,   emo_neg=6)
     */
    const int rules[6][2] = { {0, 6}, {0, 4}, {1, 2}, {3, 2}, {7, 5}, {7, 6} };
    uint8_t *tr_x = (uint8_t *)alloc_aligned_zero(32, 2048ULL * (2 * CONCEPT_M));
    uint8_t *te_x = (uint8_t *)alloc_aligned_zero(32, 2048ULL * (2 * CONCEPT_M));
    int tr_y[2048], te_y[2048];
    int n_tr = 0, n_te = 0;

    for (int r = 0; r < 6; r++) {
        int c1 = rules[r][0], c2 = rules[r][1];
        for (int i = 0; i < tc->n_a[c1]; i++) {
            for (int j = 0; j < tc->n_a[c2]; j++) {
                uint8_t *dst = tr_x + (size_t)n_tr * (2 * CONCEPT_M);
                unpack_code512(codes[tc->words_a[c1][i]], dst);
                unpack_code512(codes[tc->words_a[c2][j]], dst + CONCEPT_M);
                tr_y[n_tr++] = r;
            }
        }
        for (int i = 0; i < tc->n_b[c1]; i++) {
            for (int j = 0; j < tc->n_b[c2]; j++) {
                uint8_t *dst = te_x + (size_t)n_te * (2 * CONCEPT_M);
                unpack_code512(codes[tc->words_b[c1][i]], dst);
                unpack_code512(codes[tc->words_b[c2][j]], dst + CONCEPT_M);
                te_y[n_te++] = r;
            }
        }
    }

    DownstreamTM dtm;
    dtm_init(&dtm, 6, 2 * CONCEPT_M, 3072, 1, seed ^ 0x22222222ULL);
    uint64_t rng = seed ^ 0x7E572B009E3779B9ULL;
    for (int ep = 0; ep < 20; ep++) {
        for (int i = 0; i < n_tr; i++) {
            int idx = (int)(xorshift64star(&rng) % (uint64_t)n_tr);
            dtm_update(&dtm, tr_x + (size_t)idx * (2 * CONCEPT_M), tr_y[idx], 64, &rng);
        }
    }

    int tr_ok = 0, te_ok = 0;
    for (int i = 0; i < n_tr; i++) if (dtm_predict(&dtm, tr_x + (size_t)i * (2 * CONCEPT_M)) == tr_y[i]) tr_ok++;
    for (int i = 0; i < n_te; i++) if (dtm_predict(&dtm, te_x + (size_t)i * (2 * CONCEPT_M)) == te_y[i]) te_ok++;

    *train_acc_x100 = n_tr ? ((int64_t)tr_ok * 10000LL) / n_tr : 0;
    *zs_acc_x100    = n_te ? ((int64_t)te_ok * 10000LL) / n_te : 0;
    dtm_free(&dtm);
    free(tr_x); free(te_x);
}

/* ---------- Weight Hash (Determinism Audit) ---------- */

static uint64_t fnv1a(uint64_t h, const uint8_t *buf, size_t n) {
    for (size_t i = 0; i < n; i++) { h ^= (uint64_t)buf[i]; h *= 1099511628211ULL; }
    return h;
}

static uint64_t hash_ctx_pool(uint64_t h, const ContextPool *cp) {
    if (cp->C <= 0 || cp->num_buckets <= 0) return h;
    size_t tot_c = (size_t)cp->num_buckets * (size_t)cp->C;
    h = fnv1a(h, (const uint8_t *)cp->ta_pos, tot_c * CLAUSE_L);
    h = fnv1a(h, (const uint8_t *)cp->ta_neg, tot_c * CLAUSE_L);
    if (cp->w_bits == 8) h = fnv1a(h, (const uint8_t *)cp->w_i8, tot_c * CONCEPT_M);
    else                 h = fnv1a(h, cp->w_i4, tot_c * (CONCEPT_M / 2));
    return h;
}

/* ---------- Main ---------- */

#ifndef CONCEPT_TM_NO_MAIN
int main(int argc, char **argv) {
    const char *arm = "concept_tm";
    const char *data_dir = "data";
    const char *save_cb = NULL;
    const char *load_cb = NULL;
    const char *ref_cb  = NULL;
    int mode = MODE_SIMHASH;
    int causal = 1;
    int buckets = 32;
    int c_half = 256;
    int c_trunk = 512;
    int epochs = 1;
    int ta_cap = 6;
    int k_nf = 6;
    int consolidate = 0;
    int cons_thresh = -1;
    int ctx_zstatic = 0;
    int route_concept = 0;
    int z_conj_mask = 3;
    int w_bits = 4;
    int z_basis = 0;
    int lex_top = 0;
    int w_shift = 0;
    int continual = 0;
    int run_test2 = 1;
    int reflective = 0;
    size_t train_words = 10000000;
    uint64_t seed = 42ULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--arm") == 0 && i + 1 < argc) arm = argv[++i];
        else if (strcmp(argv[i], "--data-dir") == 0 && i + 1 < argc) data_dir = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            const char *ms = argv[++i];
            if (strcmp(ms, "raw_hv") == 0) mode = MODE_RAW_HV;
            else if (strcmp(ms, "simhash") == 0) mode = MODE_SIMHASH;
            else if (strcmp(ms, "tm_contrastive") == 0) mode = MODE_TM_CONTRASTIVE;
            else if (strcmp(ms, "tm_ctx") == 0) mode = MODE_TM_CTX;
            else { fprintf(stderr, "Unknown --mode %s\n", ms); return 1; }
        }
        else if (strcmp(argv[i], "--causal") == 0 && i + 1 < argc) causal = atoi(argv[++i]);
        else if (strcmp(argv[i], "--buckets") == 0 && i + 1 < argc) buckets = atoi(argv[++i]);
        else if (strcmp(argv[i], "--c-half") == 0 && i + 1 < argc) c_half = atoi(argv[++i]);
        else if (strcmp(argv[i], "--c-trunk") == 0 && i + 1 < argc) c_trunk = atoi(argv[++i]);
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) epochs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ta-cap") == 0 && i + 1 < argc) ta_cap = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-nf") == 0 && i + 1 < argc) k_nf = atoi(argv[++i]);
        else if (strcmp(argv[i], "--consolidate") == 0 && i + 1 < argc) consolidate = atoi(argv[++i]);
        else if (strcmp(argv[i], "--cons-thresh") == 0 && i + 1 < argc) cons_thresh = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ctx-zstatic") == 0 && i + 1 < argc) ctx_zstatic = atoi(argv[++i]);
        else if (strcmp(argv[i], "--route-concept") == 0 && i + 1 < argc) route_concept = atoi(argv[++i]);
        else if (strcmp(argv[i], "--z-conj-mask") == 0 && i + 1 < argc) z_conj_mask = atoi(argv[++i]);
        else if (strcmp(argv[i], "--w-bits") == 0 && i + 1 < argc) w_bits = atoi(argv[++i]);
        else if (strcmp(argv[i], "--z-basis") == 0 && i + 1 < argc) z_basis = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lex-top") == 0 && i + 1 < argc) lex_top = atoi(argv[++i]);
        else if (strcmp(argv[i], "--w-shift") == 0 && i + 1 < argc) w_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--continual") == 0 && i + 1 < argc) continual = atoi(argv[++i]);
        else if (strcmp(argv[i], "--reflective") == 0 && i + 1 < argc) reflective = atoi(argv[++i]);
        else if (strcmp(argv[i], "--run-test2") == 0 && i + 1 < argc) run_test2 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--train-words") == 0 && i + 1 < argc) train_words = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--save-codebook") == 0 && i + 1 < argc) save_cb = argv[++i];
        else if (strcmp(argv[i], "--load-codebook") == 0 && i + 1 < argc) load_cb = argv[++i];
        else if (strcmp(argv[i], "--ref-codebook") == 0 && i + 1 < argc) ref_cb = argv[++i];
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }
    if (cons_thresh < 0) cons_thresh = ctx_zstatic ? 48 : 96;

    char p_buf[512];
    uint32_t word_counts[VOCAB_SIZE];
    snprintf(p_buf, sizeof(p_buf), "%s/word_counts.u32", data_dir);
    if (load_u32_file(p_buf, word_counts, VOCAB_SIZE) != 0) return 1;

    uint64_t rng = seed ? seed : 1ULL;

    /* ---------- Test 3: Continual Concept Retention (Domain A -> B -> C, ZERO Replay) ---------- */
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

        uint64_t (*ref_codes)[CONCEPT_WORDS] = (uint64_t (*)[CONCEPT_WORDS])alloc_aligned_zero(32, (size_t)VOCAB_SIZE * CONCEPT_WORDS * sizeof(uint64_t));
        int has_ref = (ref_cb != NULL && load_codebook(ref_cb, ref_codes) == 0);

        int64_t auroc_mat[3][3], ov_mat[3][3];
        memset(auroc_mat, 0, sizeof(auroc_mat));
        memset(ov_mat, 0, sizeof(ov_mat));
        int64_t cons_pct_x100 = 0, ctx_polar_x100 = 0;
        uint64_t dec_ns = 0ULL, pred_cnt = 0ULL;
        size_t model_bytes = 0;
        uint64_t t0 = now_ns();

        if (mode == MODE_SIMHASH) {
            SimHashModel *sh = (SimHashModel *)calloc(1, sizeof(SimHashModel));
            simhash_init(sh, seed);
            model_bytes = (size_t)VOCAB_SIZE * CONCEPT_WORDS * sizeof(uint64_t);
            for (int st = 0; st < 3; st++) {
                simhash_train_stream(sh, tr_d[st], n_tr_d[st], 4);
                for (int d = 0; d < 3; d++) {
                    SynMetrics sm = eval_syn_codebook(sh->codes, syn_d[d], n_syn_d[d], 0);
                    auroc_mat[st][d] = sm.auroc_x10000;
                    ov_mat[st][d]    = sm.syn_ov_x100;
                }
                fprintf(stderr, "[%s stage %d] AUROC A=%lld B=%lld C=%lld\n", arm, st + 1,
                        (long long)auroc_mat[st][0], (long long)auroc_mat[st][1], (long long)auroc_mat[st][2]);
            }
            simhash_free(sh); free(sh);
        } else if (mode == MODE_TM_CONTRASTIVE) {
            ContrastiveModel *cm = (ContrastiveModel *)calloc(1, sizeof(ContrastiveModel));
            contr_init(cm, seed);
            model_bytes = (size_t)VOCAB_SIZE * CONCEPT_M;
            for (int st = 0; st < 3; st++) {
                for (int ep = 0; ep < epochs; ep++) contr_train_stream(cm, tr_d[st], n_tr_d[st], consolidate, &rng);
                for (int d = 0; d < 3; d++) {
                    SynMetrics sm = eval_syn_codebook(cm->codes, syn_d[d], n_syn_d[d], 0);
                    auroc_mat[st][d] = sm.auroc_x10000;
                    ov_mat[st][d]    = sm.syn_ov_x100;
                }
                fprintf(stderr, "[%s stage %d] AUROC A=%lld B=%lld C=%lld\n", arm, st + 1,
                        (long long)auroc_mat[st][0], (long long)auroc_mat[st][1], (long long)auroc_mat[st][2]);
            }
            contr_free(cm); free(cm);
        } else if (mode == MODE_TM_CTX) {
            TMContextEncoder *tm = (TMContextEncoder *)alloc_aligned_zero(32, sizeof(TMContextEncoder));
            tm_ctx_init(tm, buckets, c_half, c_trunk, causal, ctx_zstatic, route_concept, cons_thresh, z_conj_mask, w_bits, z_basis, lex_top, w_shift, seed);
            model_bytes = tm_ctx_model_bytes(tm);
            for (int st = 0; st < 3; st++) {
                if (has_ref) {
                    memcpy(tm->anchor.codes, ref_codes, (size_t)VOCAB_SIZE * CONCEPT_WORDS * sizeof(uint64_t));
                    for (int v = 2; v < VOCAB_SIZE; v++) tm->anchor.word_obs[v] = 100U;
                    tm_ctx_train_stream(tm, tr_d[st], n_tr_d[st], word_counts, epochs, 0, ta_cap, k_nf, consolidate, &rng);
                } else {
                    tm_ctx_train_stream(tm, tr_d[st], n_tr_d[st], word_counts, epochs, 1, ta_cap, k_nf, consolidate, &rng);
                }
                for (int d = 0; d < 3; d++) {
                    SynMetrics sm = eval_syn_codebook(tm->anchor.codes, syn_d[d], n_syn_d[d], 0);
                    auroc_mat[st][d] = sm.auroc_x10000;
                    uint64_t dns = 0ULL, pc = 0ULL;
                    eval_ctx_stream(tm, va_d[d], n_va_d[d], has_ref ? ref_codes : tm->anchor.codes, &ov_mat[st][d], NULL, &dns, &pc);
                    if (st == 2 && d == 0) { dec_ns = dns; pred_cnt = pc; }
                }
                cons_pct_x100 = compute_ctx_cons_pct_x100(tm);
                ctx_polar_x100 = compute_ctx_polar_x100(tm);
                fprintf(stderr, "[%s stage %d] CTX_OV A=%lld.%02lld B=%lld.%02lld C=%lld.%02lld (CONS=%lld.%02lld%% POLAR=%lld.%02lld)\n",
                        arm, st + 1,
                        (long long)(ov_mat[st][0] / 100), (long long)(ov_mat[st][0] % 100),
                        (long long)(ov_mat[st][1] / 100), (long long)(ov_mat[st][1] % 100),
                        (long long)(ov_mat[st][2] / 100), (long long)(ov_mat[st][2] % 100),
                        (long long)(cons_pct_x100 / 100), (long long)(cons_pct_x100 % 100),
                        (long long)(ctx_polar_x100 / 100), (long long)(ctx_polar_x100 % 100));
            }
            tm_ctx_free(tm); free(tm);
        }

        uint64_t train_ms = (now_ns() - t0) / 1000000ULL;
        printf("ARM=%s\n", arm);
        printf("CONSOLIDATE=%d\n", consolidate);
        printf("CONS_THRESH=%d\n", cons_thresh);
        printf("CTX_ZSTATIC=%d\n", ctx_zstatic);
        printf("ROUTE_CONCEPT=%d\n", route_concept);
        printf("W_BITS=%d\n", w_bits);
        printf("Z_BASIS=%d\n", z_basis);
        printf("LEX_TOP=%d\n", lex_top);
        printf("W_SHIFT=%d\n", w_shift);
        printf("MODEL_BYTES=%zu\n", model_bytes);
        printf("AUROC_A1=%lld\nAUROC_A2=%lld\nAUROC_B2=%lld\nAUROC_A3=%lld\nAUROC_B3=%lld\nAUROC_C3=%lld\n",
               (long long)auroc_mat[0][0], (long long)auroc_mat[1][0], (long long)auroc_mat[1][1],
               (long long)auroc_mat[2][0], (long long)auroc_mat[2][1], (long long)auroc_mat[2][2]);
        printf("OV_A1=%lld\nOV_A2=%lld\nOV_B2=%lld\nOV_A3=%lld\nOV_B3=%lld\nOV_C3=%lld\n",
               (long long)ov_mat[0][0], (long long)ov_mat[1][0], (long long)ov_mat[1][1],
               (long long)ov_mat[2][0], (long long)ov_mat[2][1], (long long)ov_mat[2][2]);
        printf("OV_AVG_FINAL=%lld\n", (long long)((ov_mat[2][0] + ov_mat[2][1] + ov_mat[2][2]) / 3));
        printf("OV_FORGET_A=%lld\n",  (long long)(ov_mat[0][0] - ov_mat[2][0]));
        printf("OV_FORGET_B=%lld\n",  (long long)(ov_mat[1][1] - ov_mat[2][1]));
        printf("CONS_PCT_X100=%lld\n", (long long)cons_pct_x100);
        printf("CTX_POLAR_X100=%lld\n", (long long)ctx_polar_x100);
        printf("DECODE_NS=%llu\nPRED_CNT=%llu\nTRAIN_MS=%llu\n",
               (unsigned long long)dec_ns, (unsigned long long)pred_cnt, (unsigned long long)train_ms);
        for (int k = 0; k < 3; k++) { free(tr_d[k]); free(va_d[k]); }
        free(ref_codes);
        return 0;
    }

    /* ---------- Standard Full Training + Test 1 & Test 2 Evaluation ---------- */
    size_t n_tr = 0, n_val = 0;
    snprintf(p_buf, sizeof(p_buf), "%s/val_words.u16", data_dir);
    uint16_t *val_toks = load_u16_file(p_buf, 0, &n_val);
    if (!val_toks) return 1;

    uint16_t *tr_toks = NULL;
    if (load_cb == NULL && mode != MODE_RAW_HV) {
        snprintf(p_buf, sizeof(p_buf), "%s/train_words.u16", data_dir);
        tr_toks = load_u16_file(p_buf, train_words, &n_tr);
        if (!tr_toks) { free(val_toks); return 1; }
    }

    SynPair syn_all[MAX_SYN_PAIRS];
    snprintf(p_buf, sizeof(p_buf), "%s/syn_pairs.txt", data_dir);
    int n_syn = load_syn_pairs(p_buf, syn_all);

    TransferCats tcats;
    snprintf(p_buf, sizeof(p_buf), "%s/transfer_cats.txt", data_dir);
    if (load_transfer_cats(p_buf, &tcats) != 0) return 1;

    uint64_t (*codes)[CONCEPT_WORDS] = (uint64_t (*)[CONCEPT_WORDS])alloc_aligned_zero(32, (size_t)VOCAB_SIZE * CONCEPT_WORDS * sizeof(uint64_t));
    TMContextEncoder *tm_ctx = NULL;
    size_t model_bytes = 0;
    uint64_t whash = 14695981039346656037ULL;
    uint64_t t0 = now_ns();
    uint64_t train_ms = 0ULL;
    int64_t  ctx_ov_x100 = 0, ctx_fire_x100 = 0, ctx_polar_x100 = 0, cons_pct_x100 = 0, syn_same_bkt_x100 = 0;
    uint64_t decode_ns = 0ULL, pred_cnt = 0ULL;

    if (load_cb != NULL) {
        if (load_codebook(load_cb, codes) != 0) { fprintf(stderr, "ERROR: load_codebook failed\n"); return 1; }
        model_bytes = (size_t)VOCAB_SIZE * CONCEPT_WORDS * sizeof(uint64_t);
        whash = fnv1a(whash, (const uint8_t *)codes, model_bytes);
    } else if (mode == MODE_RAW_HV) {
        uint64_t st = seed ^ 0x1122334455667788ULL;
        for (int v = 0; v < VOCAB_SIZE; v++) {
            int32_t tmp[CONCEPT_M];
            for (int j = 0; j < CONCEPT_M; j++) tmp[j] = (int32_t)(splitmix64_next(&st) & 0x7FFFU);
            scores_to_code_split(tmp, codes[v]);
        }
        model_bytes = (size_t)VOCAB_SIZE * CONCEPT_WORDS * sizeof(uint64_t);
        whash = fnv1a(whash, (const uint8_t *)codes, model_bytes);
    } else if (mode == MODE_SIMHASH) {
        SimHashModel *sh = (SimHashModel *)calloc(1, sizeof(SimHashModel));
        simhash_init(sh, seed);
        simhash_train_stream(sh, tr_toks, n_tr, 4);
        if (reflective) simhash_reflective_pass2(sh, tr_toks, n_tr, 4);
        train_ms = (now_ns() - t0) / 1000000ULL;
        memcpy(codes, sh->codes, (size_t)VOCAB_SIZE * CONCEPT_WORDS * sizeof(uint64_t));
        model_bytes = (size_t)VOCAB_SIZE * CONCEPT_WORDS * sizeof(uint64_t);
        whash = fnv1a(whash, (const uint8_t *)codes, model_bytes);
        if (save_cb) save_codebook(save_cb, codes);
        simhash_free(sh); free(sh);
    } else if (mode == MODE_TM_CONTRASTIVE) {
        ContrastiveModel *cm = (ContrastiveModel *)calloc(1, sizeof(ContrastiveModel));
        contr_init(cm, seed);
        for (int ep = 0; ep < epochs; ep++) contr_train_stream(cm, tr_toks, n_tr, consolidate, &rng);
        train_ms = (now_ns() - t0) / 1000000ULL;
        memcpy(codes, cm->codes, (size_t)VOCAB_SIZE * CONCEPT_WORDS * sizeof(uint64_t));
        model_bytes = (size_t)VOCAB_SIZE * CONCEPT_M;
        whash = fnv1a(whash, (const uint8_t *)cm->state, model_bytes);
        if (save_cb) save_codebook(save_cb, codes);
        contr_free(cm); free(cm);
    } else if (mode == MODE_TM_CTX) {
        tm_ctx = (TMContextEncoder *)alloc_aligned_zero(32, sizeof(TMContextEncoder));
        tm_ctx_init(tm_ctx, buckets, c_half, c_trunk, causal, ctx_zstatic, route_concept, cons_thresh, z_conj_mask, w_bits, z_basis, lex_top, w_shift, seed);
        if (ref_cb != NULL && load_codebook(ref_cb, tm_ctx->anchor.codes) == 0) {
            for (int v = 2; v < VOCAB_SIZE; v++) tm_ctx->anchor.word_obs[v] = 100U;
            tm_ctx_train_stream(tm_ctx, tr_toks, n_tr, word_counts, epochs, 0, ta_cap, k_nf, consolidate, &rng);
        } else {
            simhash_train_stream(&tm_ctx->anchor, tr_toks, n_tr, 4);
            if (reflective) simhash_reflective_pass2(&tm_ctx->anchor, tr_toks, n_tr, 4);
            tm_ctx_train_stream(tm_ctx, tr_toks, n_tr, word_counts, epochs, 0, ta_cap, k_nf, consolidate, &rng);
        }
        train_ms = (now_ns() - t0) / 1000000ULL;
        memcpy(codes, tm_ctx->anchor.codes, (size_t)VOCAB_SIZE * CONCEPT_WORDS * sizeof(uint64_t));
        model_bytes = tm_ctx_model_bytes(tm_ctx);
        if (tm_ctx->z_basis) whash = fnv1a(whash, (const uint8_t *)tm_ctx->z_basis_w, 4ULL * CONCEPT_M * CONCEPT_M);
        if (tm_ctx->lex_top > 0) whash = fnv1a(whash, (const uint8_t *)tm_ctx->lex_w, 2ULL * (size_t)tm_ctx->lex_top * CONCEPT_M);
        whash = hash_ctx_pool(whash, &tm_ctx->trunk);
        whash = hash_ctx_pool(whash, &tm_ctx->table_a);
        whash = hash_ctx_pool(whash, &tm_ctx->table_b);
        if (save_cb) save_codebook(save_cb, codes);
        eval_ctx_stream(tm_ctx, val_toks, n_val, codes, &ctx_ov_x100, &ctx_fire_x100, &decode_ns, &pred_cnt);
        ctx_polar_x100 = compute_ctx_polar_x100(tm_ctx);
        cons_pct_x100 = compute_ctx_cons_pct_x100(tm_ctx);
        syn_same_bkt_x100 = compute_syn_same_bkt_x100(tm_ctx, syn_all, n_syn);
    }

    /* Test 1 metrics */
    SynMetrics sm = eval_syn_codebook(codes, syn_all, n_syn, 1);
    int64_t para_auroc = 0, para_pos = 0, para_neg = 0;
    snprintf(p_buf, sizeof(p_buf), "%s/paraphrase_pairs.txt", data_dir);
    eval_paraphrases(p_buf, codes, tm_ctx, (tm_ctx != NULL), &para_auroc, &para_pos, &para_neg);

    int64_t poly_ov = 3200, poly_sep = 0;
    snprintf(p_buf, sizeof(p_buf), "%s/polysemy_pairs.txt", data_dir);
    eval_polysemy(p_buf, tm_ctx, &poly_ov, &poly_sep);

    /* Test 2 metrics (Zero-Shot Synonym Transfer — 100% Pure-Tsetlin downstream) */
    int64_t zs_static_tr = 0, zs_static_te = 0, zs_ctx_tr = 0, zs_ctx_te = 0, zs_blend_tr = 0, zs_blend_te = 0;
    int64_t comp_tr = 0, comp_te = 0;
    int n_zs_tr = 0, n_zs_te = 0;
    if (run_test2) {
        run_test2_sentence_transfer(&tcats, val_toks, n_val, codes, NULL, 0, seed, &zs_static_tr, &zs_static_te, &n_zs_tr, &n_zs_te);
        if (tm_ctx != NULL) {
            run_test2_sentence_transfer(&tcats, val_toks, n_val, codes, tm_ctx, 1, seed, &zs_ctx_tr, &zs_ctx_te, &n_zs_tr, &n_zs_te);
            run_test2_sentence_transfer(&tcats, val_toks, n_val, codes, tm_ctx, 2, seed, &zs_blend_tr, &zs_blend_te, &n_zs_tr, &n_zs_te);
        }
        run_test2_compositional_rules(&tcats, codes, seed, &comp_tr, &comp_te);
    }

    printf("ARM=%s\n", arm);
    printf("MODE=%d\n", mode);
    printf("CAUSAL=%d\n", causal);
    printf("CTX_ZSTATIC=%d\n", ctx_zstatic);
    printf("ROUTE_CONCEPT=%d\n", route_concept);
    printf("CONS_THRESH=%d\n", cons_thresh);
    printf("MODEL_BYTES=%zu\n", model_bytes);
    printf("SYN_AUROC_X10000=%lld\n", (long long)sm.auroc_x10000);
    printf("SYN_OV_X100=%lld\n",      (long long)sm.syn_ov_x100);
    printf("RND_OV_X100=%lld\n",      (long long)sm.rnd_ov_x100);
    printf("SYN_REC10_X100=%lld\n",   (long long)sm.rec10_x100);
    printf("SYN_REC50_X100=%lld\n",   (long long)sm.rec50_x100);
    printf("BIT_BAL_X100=%lld\n",     (long long)sm.bit_ent_x100);
    printf("DEAD_BITS=%d\n",          sm.dead_bits);
    printf("SYN_SAME_BKT_X100=%lld\n",(long long)syn_same_bkt_x100);
    printf("PARA_AUROC_X10000=%lld\n",(long long)para_auroc);
    printf("PARA_POS_OV_X100=%lld\n", (long long)para_pos);
    printf("PARA_NEG_OV_X100=%lld\n", (long long)para_neg);
    printf("POLY_SAME_OV_X100=%lld\n",(long long)poly_ov);
    printf("POLY_SEP_X100=%lld\n",    (long long)poly_sep);
    printf("CTX_VAL_OV_X100=%lld\n",  (long long)ctx_ov_x100);
    printf("CTX_FIRE_PCT_X100=%lld\n",(long long)ctx_fire_x100);
    printf("CTX_POLAR_X100=%lld\n",   (long long)ctx_polar_x100);
    printf("CONS_PCT_X100=%lld\n",    (long long)cons_pct_x100);
    printf("DECODE_NS=%llu\n",        (unsigned long long)decode_ns);
    printf("PRED_CNT=%llu\n",         (unsigned long long)pred_cnt);
    printf("ZS_N_TR=%d\nZS_N_TE=%d\n", n_zs_tr, n_zs_te);
    printf("ZS_STATIC_TR_X100=%lld\nZS_STATIC_TE_X100=%lld\n", (long long)zs_static_tr, (long long)zs_static_te);
    printf("ZS_CTX_TR_X100=%lld\nZS_CTX_TE_X100=%lld\n",       (long long)zs_ctx_tr,    (long long)zs_ctx_te);
    printf("ZS_BLEND_TR_X100=%lld\nZS_BLEND_TE_X100=%lld\n",   (long long)zs_blend_tr,  (long long)zs_blend_te);
    printf("COMP_TR_X100=%lld\nCOMP_TE_X100=%lld\n",           (long long)comp_tr,      (long long)comp_te);
    printf("TRAIN_MS=%llu\n",         (unsigned long long)train_ms);
    printf("WEIGHT_HASH=0x%016llx\n", (unsigned long long)whash);

    if (tm_ctx) { tm_ctx_free(tm_ctx); free(tm_ctx); }
    free(codes);
    free(tr_toks);
    free(val_toks);
    return 0;
}
#endif /* CONCEPT_TM_NO_MAIN */
