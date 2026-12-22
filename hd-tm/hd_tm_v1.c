/*
 * hd_tm_v1.c — Pure-Integer, Pure-Tsetlin High-Dimensional LM (HD-TM v1)
 *
 * Key upgrades over HD-TM v0 (all strictly <= 298 KiB, 0 FP, 0 BPTT, 0 Adam):
 *   1. 3x-4x larger selective clause pools (C = 1536, 1792, 2048; L = 16 or 24)
 *      paired with compressed ternary node weights:
 *        - tern2 (2-bit {-1, 0, +1}, 4 weights/byte): C=1536,L=16 -> 239.63 KiB
 *        - hyst2 (2-bit hysteresis {-1, 0-, 0+, +1}, 4/byte): C=1536,L=16 -> 239.63 KiB
 *        - trit5 (exact 5 trits/byte {-1, 0, +1}): C=2048,L=16 -> 268.60 KiB
 *   2. Differential fast/slow specificity (fast decay_sh=1 ring gets sharper s
 *      than slow decay_sh=4 ring, plus optional fast-subpool allocation).
 *   3. Fast 4-literal branchless prefilter for tol=0 so C=2048 stays <= 15 us/tok
 *      on 1 CPU core.
 *   4. True cross-entropy scoring: pq = (y == 1) ? q : (4096 - q).
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "hd_luts.h"

#define VOCAB_SIZE    512
#define TREE_DEPTH    9
#define NUM_NODES     511
#define MAX_CLAUSES   2048
#define MAX_L         32
#define THRESH_T      64
#define MAX_DIM       4096
#define MAX_BUDGET_B  (298 * 1024)

/* Weight formats */
#define WFMT_TERN2  0  /* 2-bit {-1, 0, +1}, 4 weights/byte */
#define WFMT_HYST2  1  /* 2-bit hysteresis {-1, 0-, 0+, +1}, 4 weights/byte */
#define WFMT_TRIT5  2  /* 5 trits/byte {-1, 0, +1} (base-3 packed in 0..242) */
#define WFMT_INT4   3  /* 4-bit [-7, +7], 2 weights/byte (C=1024,L=16 -> 287.5 KiB) */
#define WFMT_INT3   4  /* 3-bit hysteresis [-3,-2,-1,0-,0+,+1,+2,+3], 8/3 B (C=1360,L=16 -> 297.0 KiB) */

/* ---------- Deterministic PRNGs ---------- */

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

/* ---------- Pure-Integer Startup Tables ---------- */

static uint64_t BIT_UNPACK8[256];
static int8_t   TRIT5_DEC[243][5]; /* values in {-1, 0, +1} */
static uint8_t  TRIT5_POW3[5] = {1, 3, 9, 27, 81};
static uint8_t  TRIT5_ZERO_BYTE = 121; /* 1*(1+3+9+27+81) = 121 -> all 5 trits = 0 */

static void init_tables(void) {
    for (int m = 0; m < 256; m++) {
        uint64_t v = 0ULL;
        for (int b = 0; b < 8; b++) {
            if ((m >> b) & 1) v |= (1ULL << (b * 8));
        }
        BIT_UNPACK8[m] = v;
    }
    for (int code = 0; code < 243; code++) {
        int x = code;
        for (int j = 0; j < 5; j++) {
            int d = x % 3;
            x /= 3;
            TRIT5_DEC[code][j] = (int8_t)(d - 1);
        }
    }
}

static inline void unpack32_to_bytes(uint32_t mask, uint8_t out[32]) {
    uint64_t w0 = BIT_UNPACK8[mask & 0xFFU];
    uint64_t w1 = BIT_UNPACK8[(mask >> 8) & 0xFFU];
    uint64_t w2 = BIT_UNPACK8[(mask >> 16) & 0xFFU];
    uint64_t w3 = BIT_UNPACK8[(mask >> 24) & 0xFFU];
    memcpy(out + 0,  &w0, 8);
    memcpy(out + 8,  &w1, 8);
    memcpy(out + 16, &w2, 8);
    memcpy(out + 24, &w3, 8);
}

/* ---------- Tree Structure ---------- */

typedef struct {
    uint16_t path_nodes[VOCAB_SIZE][TREE_DEPTH];
    uint8_t  path_bits[VOCAB_SIZE][TREE_DEPTH];
    int32_t  child_l[NUM_NODES];
    int32_t  child_r[NUM_NODES];
} SemFreqTree;

static int load_tree(const char *path, SemFreqTree *tr) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open tree file %s\n", path);
        return -1;
    }
    uint32_t hdr[3];
    if (fread(hdr, sizeof(uint32_t), 3, f) != 3) {
        fclose(f);
        return -1;
    }
    if (hdr[0] != 0x54524539U || hdr[1] != VOCAB_SIZE || hdr[2] != TREE_DEPTH) {
        fprintf(stderr, "ERROR: invalid tree header\n");
        fclose(f);
        return -1;
    }
    if (fread(tr->path_nodes, sizeof(uint16_t), VOCAB_SIZE * TREE_DEPTH, f) != VOCAB_SIZE * TREE_DEPTH ||
        fread(tr->path_bits,  sizeof(uint8_t),  VOCAB_SIZE * TREE_DEPTH, f) != VOCAB_SIZE * TREE_DEPTH ||
        fread(tr->child_l,    sizeof(int32_t),  NUM_NODES, f) != NUM_NODES ||
        fread(tr->child_r,    sizeof(int32_t),  NUM_NODES, f) != NUM_NODES) {
        fclose(f);
        return -1;
    }
    fclose(f);
    return 0;
}

static uint16_t *load_u16_tokens(const char *path, size_t max_toks, size_t *out_n) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open token file %s\n", path);
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz <= 0 || (sz & 1L) != 0) {
        fclose(f);
        return NULL;
    }
    rewind(f);
    size_t n = (size_t)sz / sizeof(uint16_t);
    if (max_toks > 0 && n > max_toks) n = max_toks;
    uint16_t *buf = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!buf) {
        fclose(f);
        return NULL;
    }
    if (fread(buf, sizeof(uint16_t), n, f) != n) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_n = n;
    return buf;
}

/* ---------- Config & Model ---------- */

typedef struct {
    int dim;           /* D in {256, 1024, 2048, 4096} */
    int num_clauses;   /* C <= 2048 (e.g., 1536, 1792, 2048) */
    int clause_l;      /* L in {16, 24, 32} */
    int w_fmt;         /* 0=tern2, 1=hyst2, 2=trit5 */
    int tol;           /* Soft-AND mismatch tolerance in {0, 1, 2} */
    int decay_sh;      /* Single-scale decay shift (default 2) */
    int multi_scale;   /* 0=single, 1=half fast(1)+half slow(4), 2=fast(1)+med(2)+slow(4) */
    int fast_pool_pct; /* % of clauses restricted purely to fast ring (0 = uniform, e.g. 50) */
    int sig_mode;      /* 0=div16, 1=div12, 2=div20, 3=div24, 4=div28 */
    int vmul;          /* Integer vote multiplier */
    int vshift;        /* Right shift after vmul (used when vreg == 0) */
    int vreg;          /* If > 0: shrinkage denominator vv = (vote * vmul) / (vreg + nfires) */
    /* Differential TA specificity: fast ring (bit < D/2) vs slow ring (bit >= D/2) */
    int k_mem_fast;    /* Default 1 (1/2) */
    int k_fgt_fast;    /* Default 2 (1/4) */
    int k_t2_fast;     /* Default 1 (1/2) */
    int k_mem_slow;    /* Default 3 (1/8) */
    int k_fgt_slow;    /* Default 1 (1/2) */
    int k_t2_slow;     /* Default 2 (1/4) */
    int k_nf;          /* !fires weaken prob = 2^-k_nf (default 5 -> 1/32 for ~1.5% fire) */
    int w_shift;       /* Stochastic W+TA gate shift (default 2) */
    int ta_shift;      /* Extra stochastic TA shift (default 3) */
    int eos_id;        /* Story boundary token ID (default 2) */
    int epochs;
    size_t train_tokens;
    uint64_t seed;
    int eval_untrained;
    int bench_decode_k;
} Config;

typedef struct {
    int C;
    int L;
    int w_fmt;
    size_t w_row_bytes;
    size_t ta_bytes;
    size_t w_bytes;
    size_t model_bytes;

    /* Deterministic startup RAM tables (NOT learned parameters) */
    uint64_t *hv_bits;
    int8_t   *hv_sgn;
    uint16_t  clause_idx[MAX_CLAUSES][MAX_L];
    uint32_t  fast_mask[MAX_CLAUSES]; /* bit l = 1 iff clause_idx[c][l] in fast ring */
    uint32_t  l_mask;                 /* (1U << L) - 1U (or ~0U if L==32) */

    /* Learned parameters (allocated strictly to exact C * L and NUM_NODES * w_row_bytes) */
    int8_t   *ta_pos;  /* [C * 32] aligned, only first L used per clause; counted as C * L bytes */
    int8_t   *ta_neg;  /* [C * 32] aligned, only first L used per clause; counted as C * L bytes */
    uint8_t  *w_pack;  /* [NUM_NODES * w_row_bytes] */

    /* Derived caches synced strictly with ta_pos / ta_neg */
    uint32_t inc_pos[MAX_CLAUSES];
    uint32_t inc_neg[MAX_CLAUSES];
    uint16_t act_lit[MAX_CLAUSES][MAX_L]; /* packed (bit_idx << 1) | want; padded to >=4 */
    uint8_t  n_act[MAX_CLAUSES];

    /* Precomputed div5/mod5 for fast trit5 indexing (zero runtime division!) */
    uint16_t c_div5[MAX_CLAUSES];
    uint8_t  c_mod5[MAX_CLAUSES];

    /* Runtime context state (+1 sentinel byte at x_bit[MAX_DIM] = 0 for padded prefilter) */
    int16_t  acc[MAX_DIM] __attribute__((aligned(32)));
    uint8_t  x_bit[MAX_DIM + 32] __attribute__((aligned(32)));
    int      rot;
} HDModel;

/* ---------- Packed Ternary / 2-Bit / int4 Weight Accessors ---------- */

static const int8_t INT3_VOTE[8] = {-3, -2, -1, 0, 0, 1, 2, 3};

static inline int get_w_vote(const HDModel *m, int node, int c) {
    const uint8_t *row = m->w_pack + (size_t)node * m->w_row_bytes;
    if (m->w_fmt == WFMT_INT4) {
        uint8_t byte = row[c >> 1];
        int nib = (c & 1) ? (int)(byte >> 4) : (int)(byte & 0x0FU);
        return nib - 8;
    }
    if (m->w_fmt == WFMT_INT3) {
        int off = (c >> 3) * 3;
        int sh  = (c & 7) * 3;
        uint32_t w24 = (uint32_t)row[off] | ((uint32_t)row[off + 1] << 8) | ((uint32_t)row[off + 2] << 16);
        return (int)INT3_VOTE[(w24 >> sh) & 7U];
    }
    if (m->w_fmt == WFMT_TRIT5) {
        uint8_t code = row[m->c_div5[c]];
        return (int)TRIT5_DEC[code][m->c_mod5[c]];
    }
    uint8_t s = (row[c >> 2] >> ((c & 3) << 1)) & 3U;
    if (m->w_fmt == WFMT_HYST2) {
        /* 0 -> -1, 1 -> 0-, 2 -> 0+, 3 -> +1 */
        return (s == 3U) ? 1 : ((s == 0U) ? -1 : 0);
    }
    /* WFMT_TERN2: 0 -> -1, 1 -> 0, 2 -> +1 */
    return (int)s - 1;
}

static inline int step_w(HDModel *m, int node, int c, int dir) {
    uint8_t *row = m->w_pack + (size_t)node * m->w_row_bytes;
    if (m->w_fmt == WFMT_INT4) {
        uint8_t *bp = &row[c >> 1];
        int old_v = ((c & 1) ? (int)(*bp >> 4) : (int)(*bp & 0x0FU)) - 8;
        int new_v = old_v + dir;
        if (new_v < -7) new_v = -7;
        if (new_v >  7) new_v =  7;
        uint8_t nib = (uint8_t)(new_v + 8);
        if (c & 1) *bp = (uint8_t)((*bp & 0x0FU) | (nib << 4));
        else       *bp = (uint8_t)((*bp & 0xF0U) | nib);
        return old_v;
    }
    if (m->w_fmt == WFMT_INT3) {
        int off = (c >> 3) * 3;
        int sh  = (c & 7) * 3;
        uint32_t w24 = (uint32_t)row[off] | ((uint32_t)row[off + 1] << 8) | ((uint32_t)row[off + 2] << 16);
        int s = (int)((w24 >> sh) & 7U);
        int old_v = (int)INT3_VOTE[s];
        int ns = s + dir;
        if (ns < 0) ns = 0;
        if (ns > 7) ns = 7;
        w24 = (w24 & ~(7U << sh)) | ((uint32_t)ns << sh);
        row[off]     = (uint8_t)(w24 & 0xFFU);
        row[off + 1] = (uint8_t)((w24 >> 8) & 0xFFU);
        row[off + 2] = (uint8_t)((w24 >> 16) & 0xFFU);
        return old_v;
    }
    if (m->w_fmt == WFMT_TRIT5) {
        uint16_t bi = m->c_div5[c];
        uint8_t  si = m->c_mod5[c];
        uint8_t  code = row[bi];
        int old_v = (int)TRIT5_DEC[code][si];
        int new_v = old_v + dir;
        if (new_v < -1) new_v = -1;
        if (new_v >  1) new_v =  1;
        if (new_v != old_v) {
            row[bi] = (uint8_t)((int)code + (new_v - old_v) * (int)TRIT5_POW3[si]);
        }
        return old_v;
    }
    int shift = (c & 3) << 1;
    uint8_t *bp = &row[c >> 2];
    int s = (int)((*bp >> shift) & 3U);
    if (m->w_fmt == WFMT_HYST2) {
        int old_v = (s == 3) ? 1 : ((s == 0) ? -1 : 0);
        int ns = s + dir;
        if (ns < 0) ns = 0;
        if (ns > 3) ns = 3;
        *bp = (uint8_t)((*bp & ~(3U << shift)) | ((uint8_t)ns << shift));
        return old_v;
    }
    /* WFMT_TERN2: state in {0, 1, 2} <-> {-1, 0, +1} */
    int old_v = s - 1;
    int ns = s + dir;
    if (ns < 0) ns = 0;
    if (ns > 2) ns = 2;
    *bp = (uint8_t)((*bp & ~(3U << shift)) | ((uint8_t)ns << shift));
    return old_v;
}

static inline uint16_t sigl_lut(int vv, int sig_mode) {
    int idx = vv + 64;
    if (idx < 0) idx = 0;
    if (idx > 128) idx = 128;
    if (sig_mode == 1) return SIG_LUT_12[idx];
    if (sig_mode == 2) return SIG_LUT_20[idx];
    if (sig_mode == 3) return SIG_LUT_24[idx];
    if (sig_mode == 4) return SIG_LUT_28[idx];
    return SIG_LUT_16[idx];
}

static inline int scale_vote(int vote, int nfires, const Config *cfg) {
    int vv;
    if (cfg->vreg > 0) {
        vv = (vote * cfg->vmul) / (cfg->vreg + nfires);
    } else {
        vv = (vote * cfg->vmul) >> cfg->vshift;
    }
    if (vv < -THRESH_T) vv = -THRESH_T;
    if (vv >  THRESH_T) vv =  THRESH_T;
    return vv;
}

static inline void rebuild_act_lit(HDModel *m, int c) {
    uint32_t ip = m->inc_pos[c];
    uint32_t in = m->inc_neg[c];
    uint32_t active = ip | in;
    int k = 0;
    while (active) {
        int l = __builtin_ctz(active);
        active &= active - 1U;
        uint16_t bit_idx = m->clause_idx[c][l];
        uint16_t want = (uint16_t)((ip >> l) & 1U);
        m->act_lit[c][k++] = (uint16_t)((bit_idx << 1) | want);
    }
    m->n_act[c] = (uint8_t)k;
    /* Pad first 4 slots with always-matching sentinel (x_bit[MAX_DIM] == 0, want == 0) */
    uint16_t pad = (uint16_t)(MAX_DIM << 1);
    for (int j = k; j < 4; j++) {
        m->act_lit[c][j] = pad;
    }
}

/* ---------- Initialization ---------- */

static void sort_u16(uint16_t *a, int n) {
    for (int i = 1; i < n; i++) {
        uint16_t key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) {
            a[j + 1] = a[j];
            j--;
        }
        a[j + 1] = key;
    }
}

static void model_init(HDModel *m, const Config *cfg) {
    int D = cfg->dim;
    int C = cfg->num_clauses;
    int L = cfg->clause_l;
    m->C = C;
    m->L = L;
    m->w_fmt = cfg->w_fmt;
    m->l_mask = (L >= 32) ? 0xFFFFFFFFU : ((1U << L) - 1U);

    if (cfg->w_fmt == WFMT_INT4) {
        m->w_row_bytes = (size_t)((C + 1) / 2);
    } else if (cfg->w_fmt == WFMT_INT3) {
        m->w_row_bytes = (size_t)(((C + 7) / 8) * 3);
    } else if (cfg->w_fmt == WFMT_TRIT5) {
        m->w_row_bytes = (size_t)((C + 4) / 5);
    } else {
        m->w_row_bytes = (size_t)((C + 3) / 4);
    }
    m->ta_bytes = (size_t)C * (size_t)L * 2ULL;
    m->w_bytes  = (size_t)NUM_NODES * m->w_row_bytes;
    m->model_bytes = m->ta_bytes + m->w_bytes;

    if (m->model_bytes > MAX_BUDGET_B) {
        fprintf(stderr, "ERROR: model_bytes=%zu exceeds 298 KiB (%d B)\n",
                m->model_bytes, MAX_BUDGET_B);
        exit(1);
    }

    for (int c = 0; c < C; c++) {
        m->c_div5[c] = (uint16_t)(c / 5);
        m->c_mod5[c] = (uint8_t)(c % 5);
    }

    int words = D >> 6;
    m->hv_bits = (uint64_t *)malloc((size_t)VOCAB_SIZE * (size_t)words * sizeof(uint64_t));
    m->hv_sgn  = (int8_t *)malloc((size_t)VOCAB_SIZE * (size_t)D * sizeof(int8_t));
    void *p_ta_pos = NULL, *p_ta_neg = NULL;
    if (posix_memalign(&p_ta_pos, 32, (size_t)C * 32ULL) != 0 ||
        posix_memalign(&p_ta_neg, 32, (size_t)C * 32ULL) != 0) {
        fprintf(stderr, "ERROR: OOM allocating TA arrays\n");
        exit(1);
    }
    m->ta_pos  = (int8_t *)p_ta_pos;
    m->ta_neg  = (int8_t *)p_ta_neg;
    m->w_pack  = (uint8_t *)malloc(m->w_bytes);
    if (!m->hv_bits || !m->hv_sgn || !m->ta_pos || !m->ta_neg || !m->w_pack) {
        fprintf(stderr, "ERROR: OOM allocating model\n");
        exit(1);
    }

    /* Deterministic token hypervectors via SplitMix64 */
    uint64_t hv_st = cfg->seed ^ 0xA5A5A5A55A5A5A5AULL;
    for (int v = 0; v < VOCAB_SIZE; v++) {
        uint64_t *wb = m->hv_bits + (size_t)v * (size_t)words;
        int8_t   *sb = m->hv_sgn  + (size_t)v * (size_t)D;
        for (int w = 0; w < words; w++) {
            uint64_t bits = splitmix64_next(&hv_st);
            wb[w] = bits;
            for (int b = 0; b < 64; b++) {
                sb[(w << 6) + b] = ((bits >> b) & 1ULL) ? (int8_t)16 : (int8_t)-16;
            }
        }
    }

    /* Deterministic sparse L-bit coverage per clause via SplitMix64 */
    uint64_t cov_st = cfg->seed ^ 0x3C6EF372FE94F82BULL;
    int n_fast_only = (cfg->multi_scale > 0 && cfg->fast_pool_pct > 0)
                      ? (C * cfg->fast_pool_pct) / 100
                      : 0;
    int fast_end = (cfg->multi_scale == 2) ? (D >> 1) : (D >> 1);
    uint32_t full_mask = (uint32_t)(D - 1);
    uint32_t fast_ring_mask = (uint32_t)((D >> 1) - 1);

    for (int c = 0; c < C; c++) {
        uint32_t smask = (c < n_fast_only) ? fast_ring_mask : full_mask;
        for (int l = 0; l < L; l++) {
            uint16_t cand;
            for (;;) {
                cand = (uint16_t)(splitmix64_next(&cov_st) & smask);
                int dup = 0;
                for (int j = 0; j < l; j++) {
                    if (m->clause_idx[c][j] == cand) {
                        dup = 1;
                        break;
                    }
                }
                if (!dup) break;
            }
            m->clause_idx[c][l] = cand;
        }
        sort_u16(m->clause_idx[c], L);

        uint32_t fm = 0U;
        for (int l = 0; l < L; l++) {
            if (!cfg->multi_scale || (int)m->clause_idx[c][l] < fast_end) {
                fm |= (1U << l);
            }
        }
        m->fast_mask[c] = fm;
    }

    /* Initialize TA states to -1 (EXCLUDE boundary) */
    memset(m->ta_pos, (int)(int8_t)-1, (size_t)C * 32ULL);
    memset(m->ta_neg, (int)(int8_t)-1, (size_t)C * 32ULL);
    memset(m->inc_pos, 0, sizeof(m->inc_pos));
    memset(m->inc_neg, 0, sizeof(m->inc_neg));
    for (int c = 0; c < C; c++) {
        rebuild_act_lit(m, c);
    }

    /* Initialize W to 0 */
    if (cfg->w_fmt == WFMT_INT4) {
        memset(m->w_pack, 0x88, m->w_bytes);
    } else if (cfg->w_fmt == WFMT_INT3) {
        /* 8 slots alternating 3(0-) and 4(0+) -> 0x8DC8DB per 3-byte group */
        for (size_t i = 0; i + 2 < m->w_bytes; i += 3) {
            m->w_pack[i]     = 0xDBU;
            m->w_pack[i + 1] = 0xC8U;
            m->w_pack[i + 2] = 0x8DU;
        }
    } else if (cfg->w_fmt == WFMT_TRIT5) {
        memset(m->w_pack, TRIT5_ZERO_BYTE, m->w_bytes);
    } else if (cfg->w_fmt == WFMT_HYST2) {
        /* Alternate 0- (1) and 0+ (2) -> byte 0x99 = (2<<6)|(1<<4)|(2<<2)|1, exact vote 0! */
        memset(m->w_pack, 0x99, m->w_bytes);
    } else {
        /* WFMT_TERN2: state 1 (vote 0) in all 4 slots -> 0x55 */
        memset(m->w_pack, 0x55, m->w_bytes);
    }

    memset(m->acc, 0, sizeof(m->acc));
    memset(m->x_bit, 0, sizeof(m->x_bit));
    m->rot = 0;
}

static void model_free(HDModel *m) {
    free(m->hv_bits);
    free(m->hv_sgn);
    free(m->ta_pos);
    free(m->ta_neg);
    free(m->w_pack);
}

static void model_reset_ctx(HDModel *m, int D) {
    memset(m->acc, 0, (size_t)D * sizeof(int16_t));
    memset(m->x_bit, 0, (size_t)D * sizeof(uint8_t));
    m->x_bit[MAX_DIM] = 0;
    m->rot = 0;
}

/* ---------- O(1) Cyclic Permutation + Leaky Integer Bundling ---------- */

static inline void bundle_segment(
    int16_t * __restrict acc_ptr,
    const int8_t * __restrict hs_ptr,
    uint8_t * __restrict xb_ptr,
    int len,
    int decay_sh
) {
    for (int i = 0; i < len; i++) {
        int16_t a = acc_ptr[i];
        a = (int16_t)(a - (a >> decay_sh) + (int16_t)hs_ptr[i]);
        acc_ptr[i] = a;
        xb_ptr[i] = (uint8_t)(a >= 0);
    }
}

static inline void bundle_token(HDModel *m, uint16_t tok, const Config *cfg) {
    int D = cfg->dim;
    if (cfg->eos_id >= 0 && (int)tok == cfg->eos_id) {
        memset(m->acc, 0, (size_t)D * sizeof(int16_t));
        m->rot = 0;
    }
    const int8_t *hs = m->hv_sgn + (size_t)tok * (size_t)D;

    if (cfg->multi_scale == 0) {
        int rot = (m->rot + 1) & (D - 1);
        m->rot = rot;
        int tail = D - rot;
        bundle_segment(m->acc + rot, hs,        m->x_bit,        tail, cfg->decay_sh);
        bundle_segment(m->acc,       hs + tail, m->x_bit + tail, rot,  cfg->decay_sh);
    } else if (cfg->multi_scale == 1) {
        /* Independent D/2 rings: [0, H) fast decay_sh=1, [H, D) slow decay_sh=4 */
        int H = D >> 1;
        int rot = (m->rot + 1) & (H - 1);
        m->rot = rot;
        int tail = H - rot;
        bundle_segment(m->acc + rot,     hs,            m->x_bit,            tail, 1);
        bundle_segment(m->acc,           hs + tail,     m->x_bit + tail,     rot,  1);
        bundle_segment(m->acc + H + rot, hs + H,        m->x_bit + H,        tail, 4);
        bundle_segment(m->acc + H,       hs + H + tail, m->x_bit + H + tail, rot,  4);
    } else {
        /* 3-band: [0, H) fast decay_sh=1, [H, H+Q) med decay_sh=2, [H+Q, D) slow decay_sh=4 */
        int H = D >> 1;
        int Q = D >> 2;
        int r1 = (m->rot + 1) & (H - 1);
        int r2 = (m->rot + 1) & (Q - 1);
        m->rot = r1;
        int t1 = H - r1;
        int t2 = Q - r2;
        bundle_segment(m->acc + r1,          hs,              m->x_bit,              t1, 1);
        bundle_segment(m->acc,               hs + t1,         m->x_bit + t1,         r1, 1);
        bundle_segment(m->acc + H + r2,      hs + H,          m->x_bit + H,          t2, 2);
        bundle_segment(m->acc + H,           hs + H + t2,     m->x_bit + H + t2,     r2, 2);
        bundle_segment(m->acc + H + Q + r2,  hs + H + Q,      m->x_bit + H + Q,      t2, 4);
        bundle_segment(m->acc + H + Q,       hs + H + Q + t2, m->x_bit + H + Q + t2, r2, 4);
    }
}

/* ---------- Ultra-Fast Sparse Coalesced Clause Evaluation ---------- */

static inline int eval_clauses(
    const HDModel *m,
    int tol,
    uint16_t * __restrict fired,
    uint16_t * __restrict unfired,
    int *out_nunfired
) {
    const uint8_t * __restrict xb = m->x_bit;
    const int C = m->C;
    int nf = 0;
    int nu = 0;

    if (tol == 0) {
        /* 4-literal branchless prefilter: 93.75% of selective clauses fail in 4 L1 loads */
        for (int c = 0; c < C; c++) {
            const uint16_t * __restrict al = m->act_lit[c];
            uint32_t e0 = al[0], e1 = al[1], e2 = al[2], e3 = al[3];
            uint32_t m4 = ((uint32_t)xb[e0 >> 1] ^ (e0 & 1U))
                        | ((uint32_t)xb[e1 >> 1] ^ (e1 & 1U))
                        | ((uint32_t)xb[e2 >> 1] ^ (e2 & 1U))
                        | ((uint32_t)xb[e3 >> 1] ^ (e3 & 1U));
            if (m4 != 0U) {
                if (unfired) unfired[nu++] = (uint16_t)c;
                continue;
            }
            int na = (int)m->n_act[c];
            uint32_t mism = 0U;
            for (int j = 4; j < na; j++) {
                uint32_t e = al[j];
                mism |= ((uint32_t)xb[e >> 1] ^ (e & 1U));
            }
            if (mism == 0U) {
                fired[nf++] = (uint16_t)c;
            } else if (unfired) {
                unfired[nu++] = (uint16_t)c;
            }
        }
    } else {
        for (int c = 0; c < C; c++) {
            int na = (int)m->n_act[c];
            const uint16_t * __restrict al = m->act_lit[c];
            int mism = 0;
            for (int j = 0; j < na; j++) {
                uint32_t e = al[j];
                mism += (int)((uint32_t)xb[e >> 1] ^ (e & 1U));
            }
            if (mism <= tol) {
                fired[nf++] = (uint16_t)c;
            } else if (unfired) {
                unfired[nu++] = (uint16_t)c;
            }
        }
    }

    if (out_nunfired) *out_nunfired = nu;
    return nf;
}

/* ---------- Branchless Differential-Specificity TA Feedback ---------- */

static inline uint32_t rand_mask_pow2(uint64_t *rng, int k) {
    if (k <= 0) return 0xFFFFFFFFU;
    if (k == 1) return (uint32_t)xorshift64star(rng);
    if (k == 2) {
        uint64_t r = xorshift64star(rng);
        return (uint32_t)(r & (r >> 32));
    }
    uint64_t r1 = xorshift64star(rng);
    uint32_t m = (uint32_t)(r1 & (r1 >> 32));
    for (int i = 2; i < k; i++) {
        uint64_t r2 = xorshift64star(rng);
        m &= (uint32_t)r2;
        if (i + 1 < k) {
            m &= (uint32_t)(r2 >> 32);
            i++;
        }
    }
    return m;
}

static inline uint32_t gather_clause_bits(const HDModel *m, int c) {
    const uint16_t * __restrict idx = m->clause_idx[c];
    const uint8_t  * __restrict xb  = m->x_bit;
    const int L = m->L;
    uint32_t bits = 0U;
    for (int l = 0; l < L; l++) {
        bits |= ((uint32_t)xb[idx[l]]) << l;
    }
    return bits;
}

static inline uint32_t apply_ta_delta(int8_t * __restrict ta, int L, uint32_t inc_m, uint32_t dec_m) {
    uint8_t ib[32] __attribute__((aligned(32)));
    uint8_t db[32] __attribute__((aligned(32)));
    unpack32_to_bytes(inc_m, ib);
    unpack32_to_bytes(dec_m, db);
    for (int l = 0; l < L; l++) {
        int v = (int)ta[l] + (int)ib[l] - (int)db[l];
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        ta[l] = (int8_t)v;
    }
    uint32_t new_inc = 0U;
    for (int l = 0; l < L; l++) {
        new_inc |= ((uint32_t)(ta[l] >= 0)) << l;
    }
    return new_inc;
}

static inline void ta_type1(HDModel *m, int c, uint32_t cbits, const Config *cfg, uint64_t *rng) {
    uint32_t ip = m->inc_pos[c];
    uint32_t in = m->inc_neg[c];
    uint32_t fm = m->fast_mask[c];
    uint32_t sm = (~fm) & m->l_mask;

    uint64_t r_ret = xorshift64star(rng);
    uint32_t m_ret = (uint32_t)(r_ret | (r_ret >> 32)) & m->l_mask;

    uint32_t m_mem = 0U;
    uint32_t m_fgt = 0U;
    if (fm) {
        m_mem |= fm & rand_mask_pow2(rng, cfg->k_mem_fast);
        m_fgt |= fm & rand_mask_pow2(rng, cfg->k_fgt_fast);
    }
    if (sm) {
        m_mem |= sm & rand_mask_pow2(rng, cfg->k_mem_slow);
        m_fgt |= sm & rand_mask_pow2(rng, cfg->k_fgt_slow);
    }

    uint32_t both_exc = (~ip) & (~in) & m->l_mask;
    uint32_t pos_inc = cbits & ((ip & m_ret) | (both_exc & m_mem));
    uint32_t pos_dec = (~cbits) & m_fgt;
    uint32_t neg_inc = ((~cbits) & m->l_mask) & ((in & m_ret) | (both_exc & m_mem));
    uint32_t neg_dec = cbits & m_fgt;

    int8_t *tp = m->ta_pos + (size_t)c * 32ULL;
    int8_t *tn = m->ta_neg + (size_t)c * 32ULL;
    uint32_t new_ip = (pos_inc | pos_dec) ? apply_ta_delta(tp, m->L, pos_inc, pos_dec) : ip;
    uint32_t new_in = (neg_inc | neg_dec) ? apply_ta_delta(tn, m->L, neg_inc, neg_dec) : in;

    if (new_ip != ip || new_in != in) {
        m->inc_pos[c] = new_ip;
        m->inc_neg[c] = new_in;
        rebuild_act_lit(m, c);
    }
}

static inline void ta_type2(HDModel *m, int c, uint32_t cbits, const Config *cfg, uint64_t *rng) {
    uint32_t ip = m->inc_pos[c];
    uint32_t in = m->inc_neg[c];
    uint32_t fm = m->fast_mask[c];
    uint32_t sm = (~fm) & m->l_mask;

    uint32_t m_t2 = 0U;
    if (fm) m_t2 |= fm & rand_mask_pow2(rng, cfg->k_t2_fast);
    if (sm) m_t2 |= sm & rand_mask_pow2(rng, cfg->k_t2_slow);

    uint32_t both_exc = (~ip) & (~in) & m_t2;
    uint32_t pos_inc = ((~cbits) & m->l_mask) & both_exc;
    uint32_t neg_inc = cbits & both_exc;

    int8_t *tp = m->ta_pos + (size_t)c * 32ULL;
    int8_t *tn = m->ta_neg + (size_t)c * 32ULL;
    uint32_t new_ip = pos_inc ? apply_ta_delta(tp, m->L, pos_inc, 0U) : ip;
    uint32_t new_in = neg_inc ? apply_ta_delta(tn, m->L, neg_inc, 0U) : in;

    if (new_ip != ip || new_in != in) {
        m->inc_pos[c] = new_ip;
        m->inc_neg[c] = new_in;
        rebuild_act_lit(m, c);
    }
}

static inline void ta_weaken_unfired(HDModel *m, int c, const Config *cfg, uint64_t *rng) {
    uint32_t ip = m->inc_pos[c];
    uint32_t in = m->inc_neg[c];
    uint32_t m_p = rand_mask_pow2(rng, cfg->k_nf) & m->l_mask;
    uint32_t m_n = rand_mask_pow2(rng, cfg->k_nf) & m->l_mask;

    int8_t *tp = m->ta_pos + (size_t)c * 32ULL;
    int8_t *tn = m->ta_neg + (size_t)c * 32ULL;
    uint32_t new_ip = m_p ? apply_ta_delta(tp, m->L, 0U, m_p) : ip;
    uint32_t new_in = m_n ? apply_ta_delta(tn, m->L, 0U, m_n) : in;

    if (new_ip != ip || new_in != in) {
        m->inc_pos[c] = new_ip;
        m->inc_neg[c] = new_in;
        rebuild_act_lit(m, c);
    }
}

/* ---------- Training Loop ---------- */

static void train_epoch(
    HDModel *m,
    const SemFreqTree *tr,
    const uint16_t *tokens,
    size_t n_toks,
    const Config *cfg,
    uint64_t *rng
) {
    if (n_toks < 2) return;
    model_reset_ctx(m, cfg->dim);
    bundle_token(m, tokens[0], cfg);

    uint16_t fired[MAX_CLAUSES];
    uint16_t unfired[MAX_CLAUSES];
    uint32_t cbits_cache[MAX_CLAUSES];
    uint8_t  cbits_valid[MAX_CLAUSES];

    const uint64_t gate_mask_fire   = (uint64_t)((2 * THRESH_T) << cfg->w_shift) - 1ULL;
    const uint64_t ta_gate_mask     = (cfg->ta_shift > 0) ? ((1ULL << cfg->ta_shift) - 1ULL) : 0ULL;
    /* Extra 1/8 gate on !fires, plus w_shift + ta_shift */
    const int unfire_sh = cfg->w_shift + cfg->ta_shift;
    const uint64_t gate_mask_unfire = (uint64_t)((2 * THRESH_T * 8) << unfire_sh) - 1ULL;

    for (size_t t = 1; t < n_toks; t++) {
        uint16_t tgt = tokens[t];
        int nunfired = 0;
        int nfires = eval_clauses(m, cfg->tol, fired, unfired, &nunfired);

        for (int i = 0; i < nfires; i++) {
            cbits_valid[fired[i]] = 0;
        }

        const uint16_t *pnodes = tr->path_nodes[tgt];
        const uint8_t  *pbits  = tr->path_bits[tgt];

        for (int d = 0; d < TREE_DEPTH; d++) {
            int node = (int)pnodes[d];
            int y    = (int)pbits[d];
            int dir  = y ? 1 : -1;

            int vote = 0;
            for (int i = 0; i < nfires; i++) {
                vote += get_w_vote(m, node, (int)fired[i]);
            }

            int vv = scale_vote(vote, nfires, cfg);
            int p_upd = (y == 1) ? (THRESH_T - vv) : (THRESH_T + vv);
            if (p_upd <= 0) continue;

            /* 1. Firing clauses: update W + Type I / Type II TA feedback */
            for (int i = 0; i < nfires; i++) {
                uint64_t rg = xorshift64star(rng);
                if ((rg & gate_mask_fire) >= (uint64_t)p_upd) continue;
                int c = (int)fired[i];
                int old_w = step_w(m, node, c, dir);
                if (old_w == 0) {
                    /* Recruited from 0 -> dir */
                    continue;
                }
                if (ta_gate_mask == 0ULL || (((rg >> 24) & ta_gate_mask) == 0ULL)) {
                    if (!cbits_valid[c]) {
                        cbits_cache[c] = gather_clause_bits(m, c);
                        cbits_valid[c] = 1;
                    }
                    if ((old_w > 0 && dir > 0) || (old_w < 0 && dir < 0)) {
                        ta_type1(m, c, cbits_cache[c], cfg, rng);
                    } else {
                        ta_type2(m, c, cbits_cache[c], cfg, rng);
                    }
                }
            }

            /* 2. !fires TA weakening (fast exact geometric skip when rare) */
            /* Probability per unfired clause is p_upd / (gate_mask_unfire + 1) */
            int i = 0;
            if (gate_mask_unfire < 65536ULL) {
                while (i + 4 <= nunfired) {
                    uint64_t r = xorshift64star(rng);
                    if ((r & gate_mask_unfire) < (uint64_t)p_upd) ta_weaken_unfired(m, (int)unfired[i],     cfg, rng);
                    if (((r >> 16) & gate_mask_unfire) < (uint64_t)p_upd) ta_weaken_unfired(m, (int)unfired[i + 1], cfg, rng);
                    if (((r >> 32) & gate_mask_unfire) < (uint64_t)p_upd) ta_weaken_unfired(m, (int)unfired[i + 2], cfg, rng);
                    if (((r >> 48) & gate_mask_unfire) < (uint64_t)p_upd) ta_weaken_unfired(m, (int)unfired[i + 3], cfg, rng);
                    i += 4;
                }
            }
            while (i < nunfired) {
                if ((xorshift64star(rng) & gate_mask_unfire) < (uint64_t)p_upd) {
                    ta_weaken_unfired(m, (int)unfired[i], cfg, rng);
                }
                i++;
            }
        }

        bundle_token(m, tgt, cfg);
    }
}

/* ---------- Exact Cross-Entropy Evaluation Stream ---------- */

typedef struct {
    uint64_t loss_q32;
    uint64_t pred_tokens;
    uint64_t fire_sum;
    uint64_t decode_ns;
    uint64_t bkt_cnt[5];  /* nfires: 0, 1..3, 4..15, 16..63, 64+ */
    uint64_t bkt_loss[5];
} EvalResult;

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static EvalResult eval_stream(
    HDModel *m,
    const SemFreqTree *tr,
    const uint16_t *tokens,
    size_t n_toks,
    const Config *cfg
) {
    EvalResult res;
    memset(&res, 0, sizeof(res));
    res.pred_tokens = (n_toks > 1) ? (uint64_t)(n_toks - 1) : 0ULL;
    if (n_toks < 2) return res;

    model_reset_ctx(m, cfg->dim);
    bundle_token(m, tokens[0], cfg);

    uint16_t fired[MAX_CLAUSES];
    uint64_t t0 = now_ns();

    for (size_t t = 1; t < n_toks; t++) {
        uint16_t tgt = tokens[t];
        int nfires = eval_clauses(m, cfg->tol, fired, NULL, NULL);
        res.fire_sum += (uint64_t)nfires;
        int bkt = (nfires == 0) ? 0 : ((nfires <= 3) ? 1 : ((nfires <= 15) ? 2 : ((nfires <= 63) ? 3 : 4)));
        res.bkt_cnt[bkt]++;

        const uint16_t *pnodes = tr->path_nodes[tgt];
        const uint8_t  *pbits  = tr->path_bits[tgt];
        uint64_t tok_loss = 0ULL;

        for (int d = 0; d < TREE_DEPTH; d++) {
            int node = (int)pnodes[d];
            int y    = (int)pbits[d];

            int vote = 0;
            for (int i = 0; i < nfires; i++) {
                vote += get_w_vote(m, node, (int)fired[i]);
            }

            int vv = scale_vote(vote, nfires, cfg);
            int q  = (int)sigl_lut(vv, cfg->sig_mode);
            /* CRITICAL: Ground-truth branch probability ONLY. Never max(q, 4096 - q). */
            int pq = (y == 1) ? q : (4096 - q);
            tok_loss += NLL_Q32_LUT[pq];
        }
        res.loss_q32 += tok_loss;
        res.bkt_loss[bkt] += tok_loss;

        bundle_token(m, tgt, cfg);
    }

    res.decode_ns = now_ns() - t0;
    return res;
}

/* ---------- Diagnostics & Determinism Hash ---------- */

static uint64_t hash_bytes_fnv1a(uint64_t h, const uint8_t *buf, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)buf[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t compute_weight_hash(const HDModel *m) {
    uint64_t h = 14695981039346656037ULL;
    for (int c = 0; c < m->C; c++) {
        h = hash_bytes_fnv1a(h, (const uint8_t *)(m->ta_pos + (size_t)c * 32ULL), (size_t)m->L);
        h = hash_bytes_fnv1a(h, (const uint8_t *)(m->ta_neg + (size_t)c * 32ULL), (size_t)m->L);
    }
    h = hash_bytes_fnv1a(h, m->w_pack, m->w_bytes);
    return h;
}

static void compute_ta_stats(
    const HDModel *m,
    uint64_t *out_polar_sum,
    uint64_t *out_inc_total,
    uint64_t *out_inc_fast,
    uint64_t *out_inc_slow
) {
    uint64_t psum = 0ULL, inc = 0ULL, inc_f = 0ULL, inc_s = 0ULL;
    for (int c = 0; c < m->C; c++) {
        const int8_t *tp = m->ta_pos + (size_t)c * 32ULL;
        const int8_t *tn = m->ta_neg + (size_t)c * 32ULL;
        uint32_t fm = m->fast_mask[c];
        for (int l = 0; l < m->L; l++) {
            int p = (int)tp[l];
            int n = (int)tn[l];
            psum += (uint64_t)(p < 0 ? -p : p);
            psum += (uint64_t)(n < 0 ? -n : n);
            int is_fast = (int)((fm >> l) & 1U);
            if (p >= 0) { inc++; if (is_fast) inc_f++; else inc_s++; }
            if (n >= 0) { inc++; if (is_fast) inc_f++; else inc_s++; }
        }
    }
    *out_polar_sum = psum;
    *out_inc_total = inc;
    *out_inc_fast  = inc_f;
    *out_inc_slow  = inc_s;
}

static void populate_synthetic_literals(HDModel *m, int k_per_clause, uint64_t seed) {
    uint64_t st = seed ^ 0x123456789ABCDEF0ULL;
    for (int c = 0; c < m->C; c++) {
        int8_t *tp = m->ta_pos + (size_t)c * 32ULL;
        int8_t *tn = m->ta_neg + (size_t)c * 32ULL;
        uint32_t ip = 0U, in = 0U;
        for (int j = 0; j < k_per_clause && j < m->L; j++) {
            uint64_t r = splitmix64_next(&st);
            int l = (int)(r % (uint64_t)m->L);
            if (((ip | in) >> l) & 1U) continue;
            if ((r >> 8) & 1ULL) {
                tp[l] = 64;
                ip |= (1U << l);
            } else {
                tn[l] = 64;
                in |= (1U << l);
            }
        }
        m->inc_pos[c] = ip;
        m->inc_neg[c] = in;
        rebuild_act_lit(m, c);
    }
}

/* ---------- CLI Entry Point ---------- */

int main(int argc, char **argv) {
    init_tables();

    Config cfg;
    cfg.dim = 1024;
    cfg.num_clauses = 1536;
    cfg.clause_l = 16;
    cfg.w_fmt = WFMT_TERN2;
    cfg.tol = 0;
    cfg.decay_sh = 2;
    cfg.multi_scale = 1;
    cfg.fast_pool_pct = 0;
    cfg.sig_mode = 2; /* SIG_LUT_20 */
    cfg.vmul = 2;
    cfg.vshift = 0;
    cfg.vreg = 0;
    cfg.k_mem_fast = 1;
    cfg.k_fgt_fast = 2;
    cfg.k_t2_fast  = 1;
    cfg.k_mem_slow = 3;
    cfg.k_fgt_slow = 1;
    cfg.k_t2_slow  = 2;
    cfg.k_nf       = 5;
    cfg.w_shift    = 2;
    cfg.ta_shift   = 3;
    cfg.eos_id     = 2;
    cfg.epochs     = 1;
    cfg.train_tokens = 300000;
    cfg.seed       = 42ULL;
    cfg.eval_untrained = 0;
    cfg.bench_decode_k = 0;

    const char *train_path = "data/train_bpe512.u16";
    const char *val_path   = "data/val_bpe512.u16";
    const char *tree_path  = "data/semfreq_tree.bin";
    const char *arm_name   = "hd_v1_run";
    uint64_t val_bytes     = 276519ULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--arm") == 0 && i + 1 < argc) arm_name = argv[++i];
        else if (strcmp(argv[i], "--dim") == 0 && i + 1 < argc) cfg.dim = atoi(argv[++i]);
        else if (strcmp(argv[i], "--clauses") == 0 && i + 1 < argc) cfg.num_clauses = atoi(argv[++i]);
        else if (strcmp(argv[i], "--clause-l") == 0 && i + 1 < argc) cfg.clause_l = atoi(argv[++i]);
        else if (strcmp(argv[i], "--w-fmt") == 0 && i + 1 < argc) {
            const char *s = argv[++i];
            if (strcmp(s, "tern2") == 0) cfg.w_fmt = WFMT_TERN2;
            else if (strcmp(s, "hyst2") == 0) cfg.w_fmt = WFMT_HYST2;
            else if (strcmp(s, "trit5") == 0) cfg.w_fmt = WFMT_TRIT5;
            else if (strcmp(s, "int4") == 0) cfg.w_fmt = WFMT_INT4;
            else if (strcmp(s, "int3") == 0) cfg.w_fmt = WFMT_INT3;
            else { fprintf(stderr, "Unknown --w-fmt: %s\n", s); return 1; }
        }
        else if (strcmp(argv[i], "--tol") == 0 && i + 1 < argc) cfg.tol = atoi(argv[++i]);
        else if (strcmp(argv[i], "--decay-sh") == 0 && i + 1 < argc) cfg.decay_sh = atoi(argv[++i]);
        else if (strcmp(argv[i], "--multi-scale") == 0 && i + 1 < argc) cfg.multi_scale = atoi(argv[++i]);
        else if (strcmp(argv[i], "--fast-pool-pct") == 0 && i + 1 < argc) cfg.fast_pool_pct = atoi(argv[++i]);
        else if (strcmp(argv[i], "--sig-mode") == 0 && i + 1 < argc) cfg.sig_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vmul") == 0 && i + 1 < argc) cfg.vmul = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vshift") == 0 && i + 1 < argc) cfg.vshift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vreg") == 0 && i + 1 < argc) cfg.vreg = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-mem-fast") == 0 && i + 1 < argc) cfg.k_mem_fast = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-fgt-fast") == 0 && i + 1 < argc) cfg.k_fgt_fast = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-t2-fast") == 0 && i + 1 < argc) cfg.k_t2_fast = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-mem-slow") == 0 && i + 1 < argc) cfg.k_mem_slow = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-fgt-slow") == 0 && i + 1 < argc) cfg.k_fgt_slow = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-t2-slow") == 0 && i + 1 < argc) cfg.k_t2_slow = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-nf") == 0 && i + 1 < argc) cfg.k_nf = atoi(argv[++i]);
        else if (strcmp(argv[i], "--w-shift") == 0 && i + 1 < argc) cfg.w_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ta-shift") == 0 && i + 1 < argc) cfg.ta_shift = atoi(argv[++i]);
        else if (strcmp(argv[i], "--eos-id") == 0 && i + 1 < argc) cfg.eos_id = atoi(argv[++i]);
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) cfg.epochs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--train-tokens") == 0 && i + 1 < argc) cfg.train_tokens = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) cfg.seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--train") == 0 && i + 1 < argc) train_path = argv[++i];
        else if (strcmp(argv[i], "--val") == 0 && i + 1 < argc) val_path = argv[++i];
        else if (strcmp(argv[i], "--tree") == 0 && i + 1 < argc) tree_path = argv[++i];
        else if (strcmp(argv[i], "--val-bytes") == 0 && i + 1 < argc) val_bytes = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--eval-untrained") == 0) cfg.eval_untrained = 1;
        else if (strcmp(argv[i], "--bench-decode-k") == 0 && i + 1 < argc) cfg.bench_decode_k = atoi(argv[++i]);
        else {
            fprintf(stderr, "Unknown arg: %s\n", argv[i]);
            return 1;
        }
    }

    if (cfg.dim != 256 && cfg.dim != 1024 && cfg.dim != 2048 && cfg.dim != 4096) {
        fprintf(stderr, "ERROR: --dim must be in {256, 1024, 2048, 4096}\n");
        return 1;
    }
    if (cfg.num_clauses < 64 || cfg.num_clauses > MAX_CLAUSES) {
        fprintf(stderr, "ERROR: --clauses must be in [64, %d]\n", MAX_CLAUSES);
        return 1;
    }
    if (cfg.clause_l < 8 || cfg.clause_l > MAX_L) {
        fprintf(stderr, "ERROR: --clause-l must be in [8, %d]\n", MAX_L);
        return 1;
    }

    SemFreqTree tree;
    if (load_tree(tree_path, &tree) != 0) return 1;

    size_t n_val = 0;
    uint16_t *val_toks = load_u16_tokens(val_path, 0, &n_val);
    if (!val_toks) return 1;

    size_t n_train = 0;
    uint16_t *train_toks = NULL;
    if (!cfg.eval_untrained && cfg.epochs > 0) {
        train_toks = load_u16_tokens(train_path, cfg.train_tokens, &n_train);
        if (!train_toks) {
            free(val_toks);
            return 1;
        }
    }

    void *p_model = NULL;
    if (posix_memalign(&p_model, 32, sizeof(HDModel)) != 0 || !p_model) {
        fprintf(stderr, "ERROR: OOM allocating model struct\n");
        return 1;
    }
    HDModel *model = (HDModel *)p_model;
    memset(model, 0, sizeof(HDModel));
    model_init(model, &cfg);

    if (cfg.bench_decode_k > 0) {
        populate_synthetic_literals(model, cfg.bench_decode_k, cfg.seed);
    }

    uint64_t train_ms = 0ULL;
    if (!cfg.eval_untrained && cfg.epochs > 0) {
        uint64_t rng = cfg.seed ? cfg.seed : 1ULL;
        uint64_t t_start = now_ns();
        for (int ep = 1; ep <= cfg.epochs; ep++) {
            train_epoch(model, &tree, train_toks, n_train, &cfg, &rng);
            EvalResult ep_ev = eval_stream(model, &tree, val_toks, n_val, &cfg);
            uint64_t q_int  = ep_ev.loss_q32 >> 32;
            uint64_t q_frac = ep_ev.loss_q32 & 0xFFFFFFFFULL;
            uint64_t scaled = (q_int * 10000ULL) + ((q_frac * 10000ULL) >> 32);
            uint64_t ep_bpb_x10000 = scaled / val_bytes;
            uint64_t fire_x100 = (ep_ev.fire_sum * 10000ULL) / (ep_ev.pred_tokens * (uint64_t)model->C);
            uint64_t psum = 0ULL, inct = 0ULL, incf = 0ULL, incs = 0ULL;
            compute_ta_stats(model, &psum, &inct, &incf, &incs);
            uint64_t polar_x100 = (psum * 100ULL) / (uint64_t)(model->C * model->L * 2);
            fprintf(stderr, "[%s ep %d/%d] val_bpb=%llu.%04llu fire=%llu.%02llu%% polar=%llu.%02llu avg_inc=%llu.%02llu (fast=%llu slow=%llu)\n",
                    arm_name, ep, cfg.epochs,
                    (unsigned long long)(ep_bpb_x10000 / 10000ULL),
                    (unsigned long long)(ep_bpb_x10000 % 10000ULL),
                    (unsigned long long)(fire_x100 / 100ULL),
                    (unsigned long long)(fire_x100 % 100ULL),
                    (unsigned long long)(polar_x100 / 100ULL),
                    (unsigned long long)(polar_x100 % 100ULL),
                    (unsigned long long)((inct * 100ULL / (uint64_t)model->C) / 100ULL),
                    (unsigned long long)((inct * 100ULL / (uint64_t)model->C) % 100ULL),
                    (unsigned long long)incf,
                    (unsigned long long)incs);
        }
        train_ms = (now_ns() - t_start) / 1000000ULL;
    }

    EvalResult ev = eval_stream(model, &tree, val_toks, n_val, &cfg);
    {
        static const char *bnames[5] = {"0", "1..3", "4..15", "16..63", "64+"};
        fprintf(stderr, "[nfires diag]");
        for (int b = 0; b < 5; b++) {
            uint64_t cnt = ev.bkt_cnt[b];
            uint64_t bpt_x100 = 0ULL;
            if (cnt > 0ULL) {
                uint64_t qi = ev.bkt_loss[b] >> 32;
                uint64_t qf = ev.bkt_loss[b] & 0xFFFFFFFFULL;
                bpt_x100 = ((qi * 100ULL) + ((qf * 100ULL) >> 32)) / cnt;
            }
            fprintf(stderr, " [%s]:%llu(%llu.%02llubpt)",
                    bnames[b], (unsigned long long)cnt,
                    (unsigned long long)(bpt_x100 / 100ULL),
                    (unsigned long long)(bpt_x100 % 100ULL));
        }
        fprintf(stderr, "\n");
    }
    uint64_t polar_sum = 0ULL, inc_total = 0ULL, inc_fast = 0ULL, inc_slow = 0ULL;
    compute_ta_stats(model, &polar_sum, &inc_total, &inc_fast, &inc_slow);
    uint64_t whash = compute_weight_hash(model);

    const char *wfmt_name = (cfg.w_fmt == WFMT_INT4)  ? "int4"
                          : ((cfg.w_fmt == WFMT_INT3) ? "int3"
                          : ((cfg.w_fmt == WFMT_TRIT5) ? "trit5"
                          : ((cfg.w_fmt == WFMT_HYST2) ? "hyst2" : "tern2")));

    printf("ARM=%s\n", arm_name);
    printf("D=%d\n", cfg.dim);
    printf("C=%d\n", model->C);
    printf("L=%d\n", model->L);
    printf("W_FMT=%s\n", wfmt_name);
    printf("TOL=%d\n", cfg.tol);
    printf("DECAY_SH=%d\n", cfg.decay_sh);
    printf("MULTI_SCALE=%d\n", cfg.multi_scale);
    printf("FAST_POOL_PCT=%d\n", cfg.fast_pool_pct);
    printf("SIG_MODE=%d\n", cfg.sig_mode);
    printf("VMUL=%d\n", cfg.vmul);
    printf("VSHIFT=%d\n", cfg.vshift);
    printf("SEED=%llu\n", (unsigned long long)cfg.seed);
    printf("TRAIN_TOKENS=%llu\n", (unsigned long long)n_train);
    printf("EPOCHS=%d\n", cfg.epochs);
    printf("TA_BYTES=%llu\n", (unsigned long long)model->ta_bytes);
    printf("W_BYTES=%llu\n", (unsigned long long)model->w_bytes);
    printf("MODEL_BYTES=%llu\n", (unsigned long long)model->model_bytes);
    printf("LOSS_Q32=%llu\n", (unsigned long long)ev.loss_q32);
    printf("VAL_PRED_TOKENS=%llu\n", (unsigned long long)ev.pred_tokens);
    printf("VAL_BYTES=%llu\n", (unsigned long long)val_bytes);
    printf("FIRE_SUM=%llu\n", (unsigned long long)ev.fire_sum);
    printf("FIRE_DEN=%llu\n", (unsigned long long)(ev.pred_tokens * (uint64_t)model->C));
    printf("POLAR_SUM=%llu\n", (unsigned long long)polar_sum);
    printf("POLAR_DEN=%llu\n", (unsigned long long)(model->C * model->L * 2));
    printf("INC_TOTAL=%llu\n", (unsigned long long)inc_total);
    printf("INC_FAST=%llu\n", (unsigned long long)inc_fast);
    printf("INC_SLOW=%llu\n", (unsigned long long)inc_slow);
    printf("DECODE_NS=%llu\n", (unsigned long long)ev.decode_ns);
    printf("TRAIN_MS=%llu\n", (unsigned long long)train_ms);
    printf("WEIGHT_HASH=0x%016llx\n", (unsigned long long)whash);

    model_free(model);
    free(model);
    free(val_toks);
    free(train_toks);
    return 0;
}
