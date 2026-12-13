/*
 * Tsetlin-LM v12 — Standalone Embedded C99 Pure-Integer SRAM Inference Engine
 * ============================================================================
 * ZERO floating-point operations (no float/double anywhere)
 * ZERO dynamic heap allocation (no malloc/calloc/realloc/free)
 * ZERO external dependencies (only <stdint.h>, <stddef.h>, <string.h>)
 *
 * Designed for ESP32-S3 internal SRAM (DRAM_ATTR) or Flash DROM (const),
 * as well as Linux/macOS/Windows/ARM Cortex-M/RISC-V bare-metal targets.
 *
 * Runtime persistent state:
 *   - Unsupervised discourse state: 16 bytes (1 parity bit + 13 uint8 TTL latches + uint16 counter)
 *   - 128-token story ring buffer + echo scratch: ~1.0 KB inside tsetlin_v12_ctx_t
 *   - Stack scratch during predict_scores(): 2,048 bytes (int32_t scores[512])
 *   - Total mutable RAM: ~3.1 KB (plus ~248 KB static const model in SRAM or Flash)
 */

#ifndef TSETLIN_V12_SRAM_H
#define TSETLIN_V12_SRAM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TSETLIN_V12_VOCAB      512
#define TSETLIN_V12_MAX_LATCH  13
#define TSETLIN_V12_STATE_BITS 16   /* bit 0: parity, bits 1..13: latches, bits 14..15: story pos */
#define TSETLIN_V12_N_ECHO     5
#define TSETLIN_V12_RING_SIZE  128  /* power-of-2; holds >= 96 + 4 tokens for 5-ch story recall */
#define TSETLIN_V12_RING_MASK  (TSETLIN_V12_RING_SIZE - 1u)
#define TSETLIN_V12_LATCH_TTL  28
#define TSETLIN_V12_ECHO_WIN   96
#define TSETLIN_V12_RARE_WIN   64

/* Portable placement attribute: override with DRAM_ATTR on ESP32-S3 for 100% internal-SRAM weights */
#ifndef TSETLIN_WEIGHT_ATTR
#define TSETLIN_WEIGHT_ATTR
#endif

/* Compact packed 31-bit key layout: (tier << 27) | (a << 18) | (b << 9) | c
 * Low 8 bits (c & 255) index bkt32_off[257] for ~5-step binary search. */
static inline uint32_t tsetlin_pack_key32(uint32_t tier, uint32_t a, uint32_t b, uint32_t c) {
    return (tier << 27) | (a << 18) | (b << 9) | c;
}

/* Compact packed 49-bit key layout for 4-/5-token conjunctions (tiers 4 & 5). */
static inline uint64_t tsetlin_pack_key64(uint32_t tier, uint32_t a, uint32_t b,
                                          uint32_t c, uint32_t d, uint32_t e) {
    return ((uint64_t)tier << 45) | ((uint64_t)a << 36) | ((uint64_t)b << 27)
         | ((uint64_t)c << 18) | ((uint64_t)d << 9) | (uint64_t)e;
}

/* Read-only model descriptor (all pointers refer to static const arrays in SRAM or Flash). */
typedef struct {
    uint16_t vocab_size;          /* 512 */
    uint16_t eos_id;              /* token ID of "\n\n" */
    int16_t  parity_tok;          /* auto-discovered parity token ID (e.g. '"'), or -1 */
    uint8_t  n_latches;           /* 13 */
    uint8_t  rec_state_cap;       /* 8 (state bits 0..7 feed r1/r2/rp clauses) */
    uint8_t  n_eos_like;          /* number of newline/EOS tokens penalized when prevent_early_eos */
    uint16_t eos_like[4];

    /* Lossless Word-Boundary BPE-512 tables */
    uint16_t        n_merges;
    const int16_t  *char_to_id;   /* [128] ASCII -> base token ID (or -1) */
    const uint16_t *merge_a;      /* [n_merges] */
    const uint16_t *merge_b;      /* [n_merges] */
    const uint16_t *merge_nid;    /* [n_merges] */
    const uint16_t *tok_str_off;  /* [vocab_size + 1] offsets into tok_str_pool */
    const char     *tok_str_pool; /* packed ASCII token strings */

    /* Unsupervised feature lookup tables (zero hardcoded word lists) */
    const uint8_t  *pos_id;           /* [512] Layer-1 Popcount-POS cluster (0..23) */
    const int8_t   *tok_to_latch;     /* [512] Unsupervised discourse latch ID (0..12 or -1) */
    const uint8_t  *rare_mask_bits;   /* [64]  512-bit rare-entity bitmask (ch 4 recall) */
    const uint8_t  *non_stop_bits;    /* [64]  512-bit non-stop bitmask (ch 3 POS recall) */

    /* Bias & 5-channel echo weights */
    const int16_t  *bias;             /* [512] exact int16 class bias */
    int16_t         w_echo[TSETLIN_V12_N_ECHO];

    /* Sparse W_state (16 state bits -> int8_t quantized * 4 weights, naturally aligned parallel arrays) */
    const uint16_t *st_row_ptr;       /* [17] */
    const uint16_t *st_col;           /* [nnz_st] */
    const int8_t   *st_val;           /* [nnz_st] stored as q8, applied as ((int32_t)val << 2) */

    /* Anchored clause tables:
     *   cids [0 .. n_t1-1]                : tier-1 direct lookup via t1_cid[512]
     *   cids [n_t1 .. n_t1+n_k32-1]       : 31-bit keys partitioned into 256 radix buckets
     *   cids [n_t1+n_k32 .. n_clauses-1]  : 49-bit keys (tiers 4 & 5), sorted ascending */
    uint16_t        n_t1;
    uint16_t        n_k32;
    uint16_t        n_k64;
    uint16_t        n_clauses;
    uint32_t        nnz_w;
    uint32_t        nnz_st;
    uint32_t        model_bytes;      /* exact byte size of all static model arrays */

    const int16_t  *t1_cid;           /* [512] direct cid for (1, t5) or -1 */
    const uint16_t *bkt32_off;        /* [257] bucket start/end offsets in keys32 */
    const uint32_t *keys32;           /* [n_k32] sorted ascending within each bucket */
    const uint64_t *keys64;           /* [n_k64] sorted ascending */

    /* Sparse W (int8_t * 4 weights, uint16_t row_ptr when nnz_w < 65536) */
    const uint16_t *w_row_ptr;        /* [n_clauses + 1] */
    const uint16_t *w_col;            /* [nnz_w] naturally aligned uint16_t token IDs */
    const int8_t   *w_val;            /* [nnz_w] naturally aligned int8_t q8 weights (<< 2) */
} tsetlin_v12_model_t;

/* Mutable runtime context (~1.0 KB SRAM, zero heap allocation). */
typedef struct {
    /* 16-byte unsupervised discourse state (matches Python UnsupervisedDiscourseState bit-for-bit) */
    uint8_t  ttl[TSETLIN_V12_MAX_LATCH];
    uint8_t  parity;
    uint16_t story_toks;

    /* 128-token circular story/context ring buffer */
    uint16_t ring_tok[TSETLIN_V12_RING_SIZE];
    uint8_t  ring_pos[TSETLIN_V12_RING_SIZE];
    uint32_t ring_head;   /* total tokens pushed since reset (monotonic) */
    uint32_t story_start; /* ring_head index where current story began */

    /* Fast O(touched) 5-channel echo scratchpad (persistent 0xFF invariant) */
    uint8_t  echo_best_ch[TSETLIN_V12_VOCAB];

    /* Deterministic xorshift32 RNG for INT-K4 pure-integer sampling */
    uint32_t rng_state;
} tsetlin_v12_ctx_t;

/* Pure-integer sampling configuration (zero floats). */
typedef struct {
    uint8_t  top_k;             /* 1 = greedy argmax, 4 = margin-gated INT-K4 */
    int16_t  temp_int;          /* default 28 */
    int16_t  max_gap;           /* default 110 */
    uint8_t  prevent_early_eos; /* 1 = suppress EOS for first 42 generated tokens */
    uint8_t  apply_rep_guard;   /* 1 = apply -260 bigram / -420 trigram recency guard */
    uint32_t seed;              /* xorshift32 seed (nonzero) */
} tsetlin_v12_gen_cfg_t;

/* Reset discourse state & ring buffer to fresh story start. */
void tsetlin_v12_reset(tsetlin_v12_ctx_t *ctx, uint32_t rng_seed);

/* Lossless Word-Boundary BPE-512 encoder (zero malloc; returns number of token IDs written).
 * Input ASCII is lowercased & sanitized identically to v12 Python. */
size_t tsetlin_v12_bpe_encode(const tsetlin_v12_model_t *m, const char *text, size_t text_len,
                              uint16_t *out_ids, size_t max_out);

/* Return pointer & byte length of a token's ASCII string (no NUL guaranteed; use *out_len). */
const char *tsetlin_v12_token_str(const tsetlin_v12_model_t *m, uint16_t tok_id, size_t *out_len);

/* Feed one token into the 16-byte discourse state & 128-token story ring buffer. */
void tsetlin_v12_step_token(const tsetlin_v12_model_t *m, tsetlin_v12_ctx_t *ctx, uint16_t tok_id);

/* Compute exact int32 logits[512] for the next token (ZERO floats, ZERO heap).
 * Bit-for-bit identical to Python UnsupervisedLatchTsetlinLM.predict_one_int(). */
void tsetlin_v12_predict_scores(const tsetlin_v12_model_t *m, tsetlin_v12_ctx_t *ctx,
                                int32_t scores_out[TSETLIN_V12_VOCAB]);

/* Predict and sample the next token ID (with optional early-EOS & bigram/trigram loop guard). */
uint16_t tsetlin_v12_sample_next(const tsetlin_v12_model_t *m, tsetlin_v12_ctx_t *ctx,
                                 const tsetlin_v12_gen_cfg_t *cfg, uint16_t gen_step_idx);

/* Streaming token callback for zero-buffer serial/UART output on microcontrollers. */
typedef void (*tsetlin_v12_tok_cb_t)(const char *tok_str, size_t tok_len, uint16_t tok_id, void *user);

/* End-to-end prompt encode + autoregressive generation (returns number of tokens generated). */
size_t tsetlin_v12_generate(const tsetlin_v12_model_t *m, tsetlin_v12_ctx_t *ctx,
                            const char *prompt, size_t max_new_toks,
                            const tsetlin_v12_gen_cfg_t *cfg,
                            tsetlin_v12_tok_cb_t cb, void *user);

#ifdef __cplusplus
}
#endif

#endif /* TSETLIN_V12_SRAM_H */
