/*
 * v28_cuda_trainer.cu
 *
 * Pure-Integer, Zero-Float, Zero-BPTT Warp-Per-Document CUDA Trainer (`v28` Wall #3 Scaling Stack):
 *   Ports the complete finalized `v20 + v27` stack to NVIDIA CUDA GPUs (`sm_80` .. `sm_120`):
 *     1. `v28_cuda_4head_popcnt_attn_kernel`   : Hardware `__popcll` 4-head sparse attention
 *                                                (100% bit-exact with CPU v20 `compute_4head_popcnt_attention_step`).
 *     2. `v28_cuda_v20_pass1_train_kernel`     : Warp-per-token Q16 Boltzmann Tsetlin Stage-1+2
 *                                                with shared-memory hot-clause buffering & warp-shuffle softmax.
 *     3. `v28_cuda_extract_v20_stage12_kernel` : Exact frozen v20 Stage-1 + Stage-2 base logit extractor
 *                                                (dense or sparse CSR, streamed shard-by-shard to stay <=16 GB VRAM).
 *     4. `v28_cuda_v27_doc_batch_kernel`       : 1-Block (128 threads = 4 warps) per document chunk:
 *                                                Warp g (0..3) owns 64-latch bank g of H1=256 (2 latches/thread),
 *                                                exact Q12 Int-eProp + Joint Stage-1+2 Int-TP credit!
 *                                                Because int32 atomicAdd is strictly associative, GPU mini-batch
 *                                                gradients are BIT-FOR-BIT IDENTICAL (`max_abs_diff == 0`) to CPU v27!
 *     5. `v28_cuda_l1adam_*_kernel`            : Pure-integer int64 Q4 EMA L1-Adam (dense + sparse Stage-2).
 *     6. `v28_cuda_v27_eval_chunks_kernel`     : Parallel bit-exact int8 causal evaluation across document streams.
 *
 * Build (any CUDA 12/13+ GPU, zero PyTorch C++ ABI dependency — clean extern "C" ctypes API):
 *   nvcc -O3 -arch=native -Xcompiler -fPIC -shared -o libv28_cuda.so v28_cuda_trainer.cu
 */

#include <cuda_runtime.h>
#include "v28_integer_math.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_CHK(call) do {                                                        \
    cudaError_t _e = (call);                                                       \
    if (_e != cudaSuccess) {                                                       \
        fprintf(stderr, "[v28_cuda] %s:%d CUDA error: %s\n",                       \
                __FILE__, __LINE__, cudaGetErrorString(_e));                       \
        return -1;                                                                 \
    }                                                                              \
} while (0)

/* -------------------------------------------------------------------------
 * 1. Device Helpers: Warp Reductions, Aligned int16 Clamped AtomicAdd, Top-8
 * ------------------------------------------------------------------------- */
__device__ __forceinline__ int32_t warp_max_i32(int32_t v) {
    for (int off = 16; off > 0; off >>= 1) {
        int32_t o = __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ uint64_t warp_sum_u64(uint64_t v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

/* Lock-free 32-bit aligned CAS clamped int16 update (works on sm_70 .. sm_120, zero FP!) */
__device__ __forceinline__ void atomic_add_clamp_i16(int16_t *addr, int32_t delta, int32_t w_cap) {
    if (delta == 0) return;
    uintptr_t p = (uintptr_t)addr;
    uint32_t *base = (uint32_t *)(p & ~(uintptr_t)3u);
    int is_hi = (int)((p & 2u) != 0u);
    uint32_t old_u = *base;
    while (1) {
        int16_t cur = is_hi ? (int16_t)(old_u >> 16) : (int16_t)(old_u & 0xFFFFu);
        int16_t nxt = v28_clamp_i16((int32_t)cur + delta, -w_cap, w_cap);
        uint32_t new_u = is_hi
            ? ((old_u & 0x0000FFFFu) | (((uint32_t)(uint16_t)nxt) << 16))
            : ((old_u & 0xFFFF0000u) | ((uint32_t)(uint16_t)nxt));
        uint32_t prev = atomicCAS(base, old_u, new_u);
        if (prev == old_u) break;
        old_u = prev;
    }
}

__device__ __forceinline__ int32_t gather_mh_rows_dev(
    int32_t idx, const uint16_t *ids, const uint8_t *mh_bits, uint16_t *out_rows
) {
    int32_t n = 0;
    if (idx >= 1) {
        const uint8_t *m1 = mh_bits + (size_t)ids[idx - 1] * 8u;
        for (int k = 0; k < 8; k++) out_rows[n++] = (uint16_t)m1[k];
    }
    if (idx >= 2) {
        const uint8_t *m2 = mh_bits + (size_t)ids[idx - 2] * 8u;
        for (int k = 0; k < 8; k++) out_rows[n++] = (uint16_t)(256u + m2[k]);
    }
    if (idx >= 3) {
        const uint8_t *m3 = mh_bits + (size_t)ids[idx - 3] * 8u;
        for (int k = 4; k < 8; k++) out_rows[n++] = (uint16_t)(512u + (m3[k] - 128u));
    }
    return n;
}

__device__ __forceinline__ void insert_top8_dev(
    uint16_t *toks, int32_t *logits, int32_t *cnt, uint16_t tok, int32_t score
) {
    int32_t n = *cnt;
    for (int32_t i = 0; i < n; i++) {
        if (toks[i] == tok) {
            int32_t mx = (score > logits[i]) ? score : logits[i];
            logits[i] = mx + 12;
            while (i > 0 && logits[i] > logits[i - 1]) {
                int32_t ts = logits[i - 1]; uint16_t tt = toks[i - 1];
                logits[i - 1] = logits[i]; toks[i - 1] = toks[i];
                logits[i] = ts; toks[i] = tt;
                i--;
            }
            return;
        }
    }
    if (n < V28_ATTN_K) {
        int32_t pos = n;
        while (pos > 0 && score > logits[pos - 1]) {
            logits[pos] = logits[pos - 1];
            toks[pos] = toks[pos - 1];
            pos--;
        }
        logits[pos] = score;
        toks[pos] = tok;
        *cnt = n + 1;
    } else if (score > logits[V28_ATTN_K - 1]) {
        int32_t pos = V28_ATTN_K - 1;
        while (pos > 0 && score > logits[pos - 1]) {
            logits[pos] = logits[pos - 1];
            toks[pos] = toks[pos - 1];
            pos--;
        }
        logits[pos] = score;
        toks[pos] = tok;
    }
}

__device__ __forceinline__ void normalize_attn_q8_dev(
    int32_t n, const int32_t *logits, uint8_t *out_wt,
    const int32_t *attn_lut, int32_t attn_lut_len
) {
    if (n <= 0) return;
    if (n == 1) { out_wt[0] = 255u; return; }
    int32_t mx = logits[0], lmax = attn_lut_len - 1;
    uint32_t qs[V28_ATTN_K];
    uint64_t tot = 0ULL;
    for (int32_t i = 0; i < n; i++) {
        int32_t g = mx - logits[i]; if (g < 0) g = 0; if (g > lmax) g = lmax;
        qs[i] = (uint32_t)attn_lut[g];
        tot += (uint64_t)qs[i];
    }
    if (tot == 0ULL) { out_wt[0] = 255u; for (int32_t i = 1; i < n; i++) out_wt[i] = 0u; return; }
    for (int32_t i = 0; i < n; i++) {
        uint64_t w = (((uint64_t)qs[i]) << 8) / tot;
        if (w > 255ULL) w = 255ULL;
        out_wt[i] = (uint8_t)w;
    }
}

/* -------------------------------------------------------------------------
 * 2. KERNEL 1: HARDWARE `__popcll` 4-HEAD BITWISE POPCNT SPARSE ATTENTION
 *    1 Thread = 1 Token `t`: 100.000% bit-exact with CPU v20 `compute_4head_popcnt_attention_step`!
 * ------------------------------------------------------------------------- */
__global__ void v28_cuda_4head_popcnt_attn_kernel(
    int32_t         N,
    const uint16_t *__restrict__ ids,
    const uint8_t  *__restrict__ tok_to_cls,
    const uint8_t  *__restrict__ rare_tok,
    const uint64_t *__restrict__ sig_syn,
    const uint64_t *__restrict__ sig_doc,
    const uint64_t *__restrict__ q_next,
    const int32_t  *__restrict__ attn_lut,
    int32_t         attn_lut_len,
    uint16_t       *__restrict__ out_atoks,   /* [N * 4 * 8] */
    uint8_t        *__restrict__ out_awts,    /* [N * 4 * 8] */
    uint8_t        *__restrict__ out_acnts,   /* [N * 4] */
    uint8_t        *__restrict__ out_acls     /* [N] */
) {
    int32_t t = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= N) return;

    uint8_t *cnt_out = out_acnts + (size_t)t * V28_N_HEADS;
    if (t == 0) {
        out_acls[0] = 255u;
        for (int h = 0; h < V28_N_HEADS; h++) cnt_out[h] = 0u;
        return;
    }

    /* Causal rolling Q_doc from last 16 non-glue content tokens in ids[0..t-1] (exact match to CPU v20!) */
    uint8_t bit_cnt[128];
    for (int b = 0; b < 128; b++) bit_cnt[b] = 0u;
    int32_t r_fill = 0;
    for (int32_t p = t - 1; p >= 0 && r_fill < 16; p--) {
        uint16_t tok = ids[p];
        if (tok_to_cls[tok] < 24u) continue;
        uint64_t pd0 = sig_doc[(size_t)tok * 2u], pd1 = sig_doc[(size_t)tok * 2u + 1u];
        if ((pd0 | pd1) == 0ULL) continue;
        r_fill++;
        while (pd0) { int b = v28_ctz64(pd0); pd0 &= pd0 - 1ULL; bit_cnt[b]++; }
        while (pd1) { int b = v28_ctz64(pd1); pd1 &= pd1 - 1ULL; bit_cnt[64 + b]++; }
    }
    uint64_t qdoc0 = 0ULL, qdoc1 = 0ULL;
    int32_t  qdoc_pop = 0;
    if (r_fill > 0) {
        uint8_t thresh = (r_fill >= 4) ? 2u : 1u;
        for (int b = 0; b < 64; b++) {
            if (bit_cnt[b] >= thresh)      qdoc0 |= (1ULL << b);
            if (bit_cnt[64 + b] >= thresh) qdoc1 |= (1ULL << b);
        }
        qdoc_pop = v28_pop128(qdoc0, qdoc1);
    }

    uint16_t h_tok[V28_N_HEADS][V28_ATTN_K];
    int32_t  h_log[V28_N_HEADS][V28_ATTN_K];
    int32_t  h_cnt[V28_N_HEADS] = {0, 0, 0, 0};

    uint16_t t1 = ids[t - 1];
    uint16_t t2 = (t >= 2) ? ids[t - 2] : 65535u;
    uint16_t t3 = (t >= 3) ? ids[t - 3] : 65535u;
    uint8_t  c1 = tok_to_cls[t1];
    uint8_t  c2 = (t >= 2) ? tok_to_cls[t2] : 255u;

    uint64_t t1_s0 = sig_syn[(size_t)t1 * 2u], t1_s1 = sig_syn[(size_t)t1 * 2u + 1u];
    int32_t  t1_sp = v28_pop128(t1_s0, t1_s1);
    uint64_t t1_d0 = sig_doc[(size_t)t1 * 2u], t1_d1 = sig_doc[(size_t)t1 * 2u + 1u];
    int32_t  t1_dp = v28_pop128(t1_d0, t1_d1);

    uint64_t qn0 = q_next[(size_t)t1 * 2u], qn1 = q_next[(size_t)t1 * 2u + 1u];
    int32_t  qnp = v28_pop128(qn0, qn1);

    uint64_t t2_s0 = 0ULL, t2_s1 = 0ULL, t2_d0 = 0ULL, t2_d1 = 0ULL;
    int32_t  t2_sp = 0, t2_dp = 0;
    if (t >= 2) {
        t2_s0 = sig_syn[(size_t)t2 * 2u]; t2_s1 = sig_syn[(size_t)t2 * 2u + 1u]; t2_sp = v28_pop128(t2_s0, t2_s1);
        t2_d0 = sig_doc[(size_t)t2 * 2u]; t2_d1 = sig_doc[(size_t)t2 * 2u + 1u]; t2_dp = v28_pop128(t2_d0, t2_d1);
    }

    int32_t win_lo   = (t > V28_ATTN_WIN) ? (t - V28_ATTN_WIN) : 0;
    int32_t win_long = (t > 512) ? (t - 512) : 0;

    for (int32_t p = t - 1; p >= win_lo; p--) {
        uint16_t wp = ids[p];
        int32_t dist = (t - 1) - p;
        int32_t rec = (dist < 16) ? 18 : ((dist < 64) ? 10 : ((dist < 144) ? 4 : 0));

        uint64_t wp_s0 = sig_syn[(size_t)wp * 2u], wp_s1 = sig_syn[(size_t)wp * 2u + 1u];
        int32_t  wp_sp = v28_pop128(wp_s0, wp_s1);
        uint64_t wp_d0 = sig_doc[(size_t)wp * 2u], wp_d1 = sig_doc[(size_t)wp * 2u + 1u];
        int32_t  wp_dp = v28_pop128(wp_d0, wp_d1);

        /* HEAD 0 (Exact/Strong Induction) & HEAD 1 (Fuzzy Bitwise Semantic Induction) */
        if (p <= t - 2) {
            uint16_t v_next = ids[p + 1];
            int exact1 = (wp == t1);
            int32_t sim1 = 0;
            if (exact1) {
                sim1 = 148;
            } else if (c1 >= 24u && tok_to_cls[wp] >= 24u) {
                int32_t ss = v28_dice128_q8(wp_s0, wp_s1, wp_sp, t1_s0, t1_s1, t1_sp);
                if (t1_dp > 0 && wp_dp > 0) {
                    int32_t sd = v28_dice128_q8(wp_d0, wp_d1, wp_dp, t1_d0, t1_d1, t1_dp);
                    sim1 = (sd * 2 + ss) / 3;
                } else {
                    sim1 = ss;
                }
            }

            if (sim1 >= 44) {
                int exact2 = (p >= 1 && t >= 2 && ids[p - 1] == t2);
                int same_c2 = (p >= 1 && t >= 2 && tok_to_cls[ids[p - 1]] == c2);
                int32_t sim2 = 0;
                if (exact2) {
                    sim2 = 148;
                } else if (p >= 1 && t >= 2) {
                    uint16_t wp2 = ids[p - 1];
                    uint64_t w2s0 = sig_syn[(size_t)wp2 * 2u], w2s1 = sig_syn[(size_t)wp2 * 2u + 1u];
                    int32_t ss2 = v28_dice128_q8(w2s0, w2s1, v28_pop128(w2s0, w2s1), t2_s0, t2_s1, t2_sp);
                    uint64_t w2d0 = sig_doc[(size_t)wp2 * 2u], w2d1 = sig_doc[(size_t)wp2 * 2u + 1u];
                    int32_t w2dp = v28_pop128(w2d0, w2d1);
                    if (t2_dp > 0 && w2dp > 0) {
                        int32_t sd2 = v28_dice128_q8(w2d0, w2d1, w2dp, t2_d0, t2_d1, t2_dp);
                        sim2 = (ss2 + sd2) >> 1;
                    } else {
                        sim2 = ss2;
                    }
                    if (same_c2 && sim2 < 56) sim2 = 56;
                }
                int exact3 = (exact1 && exact2 && p >= 2 && t >= 3 && ids[p - 2] == t3);
                int32_t a_ind = sim1 + sim2 + (exact3 ? 112 : 0) + rec;

                if (exact1 && (exact2 || same_c2 || sim2 >= 36)) {
                    insert_top8_dev(h_tok[0], h_log[0], &h_cnt[0], v_next, a_ind);
                } else if ((!exact1 && sim1 >= 52 && (exact2 || sim2 >= 32)) || (exact1 && sim2 >= 20 && sim2 < 36)) {
                    insert_top8_dev(h_tok[1], h_log[1], &h_cnt[1], v_next, a_ind);
                }
            }
        }

        /* HEAD 2 (Syntactic-Slot Q_next x Document-Topic Q_doc) & HEAD 3 (Rare Entity) */
        if (tok_to_cls[wp] >= 24u) {
            int32_t syn_m = v28_dice128_q8(qn0, qn1, qnp, wp_s0, wp_s1, wp_sp);
            int32_t doc_m = (wp_dp > 0 && qdoc_pop > 0) ? v28_dice128_q8(qdoc0, qdoc1, qdoc_pop, wp_d0, wp_d1, wp_dp) : 0;

            if (syn_m >= 20 && (syn_m + doc_m) >= 48) {
                insert_top8_dev(h_tok[2], h_log[2], &h_cnt[2], wp, syn_m + doc_m + rec);
            }
            if (rare_tok[wp]) {
                insert_top8_dev(h_tok[3], h_log[3], &h_cnt[3], wp, 44 + doc_m + (syn_m >> 1) + rec);
            }
        }
    }

    /* Long-range 257..512 tail: exact 2/3-word induction (H0) & rare entities (H3) */
    for (int32_t p = win_lo - 1; p >= win_long; p--) {
        uint16_t wp = ids[p];
        if (wp == t1 && p >= 1 && t >= 2 && ids[p - 1] == t2) {
            int exact3 = (p >= 2 && t >= 3 && ids[p - 2] == t3);
            insert_top8_dev(h_tok[0], h_log[0], &h_cnt[0], ids[p + 1], 296 + (exact3 ? 112 : 0));
        }
        if (rare_tok[wp]) {
            uint64_t wd0 = sig_doc[(size_t)wp * 2u], wd1 = sig_doc[(size_t)wp * 2u + 1u];
            int32_t wdp = v28_pop128(wd0, wd1);
            int32_t doc_m = (wdp > 0 && qdoc_pop > 0) ? v28_dice128_q8(qdoc0, qdoc1, qdoc_pop, wd0, wd1, wdp) : 0;
            insert_top8_dev(h_tok[3], h_log[3], &h_cnt[3], wp, 32 + doc_m);
        }
    }

    uint16_t *tok_out = out_atoks + (size_t)t * (V28_N_HEADS * V28_ATTN_K);
    uint8_t  *wt_out  = out_awts  + (size_t)t * (V28_N_HEADS * V28_ATTN_K);
    for (int h = 0; h < V28_N_HEADS; h++) {
        cnt_out[h] = (uint8_t)h_cnt[h];
        for (int i = 0; i < h_cnt[h]; i++) tok_out[h * V28_ATTN_K + i] = h_tok[h][i];
        normalize_attn_q8_dev(h_cnt[h], h_log[h], wt_out + h * V28_ATTN_K, attn_lut, attn_lut_len);
    }

    uint8_t acls = 255u;
    if (h_cnt[1] > 0 && tok_to_cls[h_tok[1][0]] >= 24u)      acls = tok_to_cls[h_tok[1][0]];
    else if (h_cnt[2] > 0)                                   acls = tok_to_cls[h_tok[2][0]];
    else if (h_cnt[0] > 0 && tok_to_cls[h_tok[0][0]] >= 24u) acls = tok_to_cls[h_tok[0][0]];
    out_acls[t] = acls;
}

/* -------------------------------------------------------------------------
 * 3. KERNEL 2: WARP-PER-TOKEN v20 PASS-1 PURE-INTEGER BOLTZMANN TRAINER
 *    4 Warps/Block (128 threads); shared-memory buffer coalesces hot stopword
 *    clause updates (`cid < 32`) once per block to eliminate atomic contention!
 * ------------------------------------------------------------------------- */
__global__ void v28_cuda_v20_pass1_train_kernel(
    int32_t         N_batch,
    int32_t         V,
    int32_t         n_C_cls,
    int32_t         K_cls_max,
    int32_t         K_wrd_max,
    int32_t         E_max,
    const uint32_t *__restrict__ perm,
    const uint16_t *__restrict__ ids,
    const uint8_t  *__restrict__ mh_bits,
    const uint8_t  *__restrict__ tok_to_cls,
    const uint8_t  *__restrict__ tok_to_loc,
    const uint16_t *__restrict__ cls_off,
    const uint32_t *__restrict__ cls_cids,
    const uint8_t  *__restrict__ cls_ccnt,
    const uint32_t *__restrict__ wrd_cids,
    const uint8_t  *__restrict__ wrd_ccnt,
    const uint64_t *__restrict__ wrd_row_off,
    const uint8_t  *__restrict__ st_bits,
    const uint8_t  *__restrict__ st_cnt,
    const uint16_t *__restrict__ e_tok,
    const uint8_t  *__restrict__ e_ch,
    const uint8_t  *__restrict__ e_cnt,
    const int32_t  *__restrict__ exp_lut,
    int32_t         lut_len,
    /* Trainable v20 int16 / int32 parameters */
    int16_t        *__restrict__ W_cls,       /* [n_C_cls * 256] */
    int16_t        *__restrict__ W_mh1,       /* [640 * 256] */
    int16_t        *__restrict__ W_cls_st,    /* [n_st * 256] */
    int32_t        *__restrict__ bias_cls,    /* [256] */
    int32_t        *__restrict__ w_echo_cls,  /* [5] */
    const int32_t  *__restrict__ echo_cls_cap,
    int16_t        *__restrict__ W_wrd,       /* ragged Stage-2 */
    int16_t        *__restrict__ W_mh2,       /* [640 * V] */
    int16_t        *__restrict__ W_wrd_st,    /* [n_st * V] */
    int32_t        *__restrict__ bias_wrd,    /* [V] */
    int32_t        *__restrict__ w_echo_wrd,  /* [5] */
    const int32_t  *__restrict__ echo_wrd_cap,
    int32_t         step_cls,
    int32_t         step_wrd,
    int32_t         step_mh,
    int32_t         step_st,
    int32_t         w_clamp,
    uint64_t        seed
) {
    /* Shared-memory buffer for top-32 hottest Stage-1 clauses (stopword atomic coalescing) */
    __shared__ int32_t sh_hot_cls[32 * 256];
    int32_t n_hot = (n_C_cls < 32) ? n_C_cls : 32;
    int32_t hot_elems = n_hot * 256;
    int32_t tid = (int32_t)threadIdx.x;
    for (int i = tid; i < hot_elems; i += (int32_t)blockDim.x) sh_hot_cls[i] = 0;
    __syncthreads();

    int32_t warp_in_blk = tid >> 5;
    int32_t lane = tid & 31;
    int32_t global_warp = (int32_t)(blockIdx.x * (blockDim.x >> 5)) + warp_in_blk;

    if (global_warp < N_batch) {
        int32_t idx = (int32_t)perm[global_warp];
        if (idx > 0) {
            uint16_t y_tok = ids[idx];
            int32_t  y_c = (int32_t)tok_to_cls[y_tok];
            int32_t  y_m = (int32_t)tok_to_loc[y_tok];
            uint16_t coff = cls_off[y_c];
            int32_t  Mc = (int32_t)(cls_off[y_c + 1] - coff);
            int32_t  lut_max = lut_len - 1;

            uint16_t mh_rows[24];
            int32_t n_mh = gather_mh_rows_dev(idx, ids, mh_bits, mh_rows);
            uint8_t kc = cls_ccnt[idx];
            const uint32_t *crow = cls_cids + (size_t)idx * (size_t)K_cls_max;
            uint8_t sc = st_cnt[idx];
            const uint8_t *sbits = st_bits + (size_t)idx * 12u;
            uint8_t ec = e_cnt[idx];
            const uint16_t *et = e_tok + (size_t)idx * (size_t)E_max;
            const uint8_t  *ech = e_ch + (size_t)idx * (size_t)E_max;

            /* Deduplicate Stage-1 echo per class (earliest channel wins, matching v20 CPU!) */
            uint8_t cls_seen_ch[32], cls_e_list[32];
            int32_t n_cls_e = 0;
            for (uint8_t j = 0; j < ec; j++) {
                uint8_t cc = tok_to_cls[et[j]], ch = ech[j];
                int found = 0;
                for (int32_t u = 0; u < n_cls_e; u++) {
                    if (cls_e_list[u] == cc) { if (ch < cls_seen_ch[u]) cls_seen_ch[u] = ch; found = 1; break; }
                }
                if (!found && n_cls_e < 32) { cls_e_list[n_cls_e] = cc; cls_seen_ch[n_cls_e] = ch; n_cls_e++; }
            }

            /* --- STAGE 1: Each lane owns 8 classes c = lane + 32*r --- */
            int32_t sc_c[8];
            #pragma unroll
            for (int r = 0; r < 8; r++) sc_c[r] = bias_cls[lane + 32 * r];

            for (uint8_t j = 0; j < kc; j++) {
                const int16_t *wrow = W_cls + (size_t)crow[j] * 256u;
                #pragma unroll
                for (int r = 0; r < 8; r++) sc_c[r] += (int32_t)wrow[lane + 32 * r];
            }
            for (int32_t j = 0; j < n_mh; j++) {
                const int16_t *mrow = W_mh1 + (size_t)mh_rows[j] * 256u;
                #pragma unroll
                for (int r = 0; r < 8; r++) sc_c[r] += ((int32_t)mrow[lane + 32 * r]) >> 2;
            }
            for (uint8_t j = 0; j < sc; j++) {
                const int16_t *srow = W_cls_st + (size_t)sbits[j] * 256u;
                #pragma unroll
                for (int r = 0; r < 8; r++) sc_c[r] += ((int32_t)srow[lane + 32 * r]) >> 1;
            }
            for (int32_t u = 0; u < n_cls_e; u++) {
                uint8_t cc = cls_e_list[u];
                int32_t r = cc >> 5;
                if ((int32_t)(cc & 31u) == lane) sc_c[r] += w_echo_cls[cls_seen_ch[u]];
            }

            /* Warp-shuffle integer Boltzmann Q16 softmax */
            int32_t lmax = sc_c[0];
            #pragma unroll
            for (int r = 1; r < 8; r++) if (sc_c[r] > lmax) lmax = sc_c[r];
            int32_t smax = __shfl_sync(0xFFFFFFFFu, warp_max_i32(lmax), 0);

            int32_t q_c[8];
            uint64_t ltot = 0ULL;
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                int32_t g = smax - sc_c[r]; if (g > lut_max) g = lut_max;
                q_c[r] = exp_lut[g];
                ltot += (uint64_t)(uint32_t)q_c[r];
            }
            uint64_t tot = __shfl_sync(0xFFFFFFFFu, warp_sum_u64(ltot), 0);
            if (tot > 0ULL) {
                uint64_t rng = seed ^ ((uint64_t)(uint32_t)idx * 0x9e3779b97f4a7c15ULL + (uint64_t)lane * 2654435761ULL + 17ULL);
                int8_t sgn[8];
                int any_u = 0;
                uint64_t r64a = v28_xorshift64star(&rng);
                uint64_t r64b = v28_xorshift64star(&rng);
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int32_t c = lane + 32 * r;
                    uint64_t r16 = ((r < 4) ? (r64a >> (r * 16)) : (r64b >> ((r - 4) * 16))) & 65535ULL;
                    uint64_t lhs = r16 * tot;
                    uint64_t rhs = ((uint64_t)(uint32_t)q_c[r]) << 16;
                    if (c == y_c) {
                        sgn[r] = (lhs >= rhs) ? 1 : 0;
                    } else {
                        sgn[r] = (lhs < rhs) ? -1 : 0;
                    }
                    if (sgn[r] != 0) any_u = 1;
                }
                if (__any_sync(0xFFFFFFFFu, any_u)) {
                    #pragma unroll
                    for (int r = 0; r < 8; r++) {
                        int32_t d = (int32_t)sgn[r];
                        if (d == 0) continue;
                        int32_t c = lane + 32 * r;
                        atomicAdd(&bias_cls[c], d * step_cls);
                        for (uint8_t j = 0; j < kc; j++) {
                            uint32_t cid = crow[j];
                            if (cid < (uint32_t)n_hot) atomicAdd(&sh_hot_cls[(size_t)cid * 256u + (size_t)c], d * step_cls);
                            else                       atomic_add_clamp_i16(&W_cls[(size_t)cid * 256u + (size_t)c], d * step_cls, w_clamp);
                        }
                        if (step_mh > 0) {
                            for (int32_t j = 0; j < n_mh; j++) {
                                atomic_add_clamp_i16(&W_mh1[(size_t)mh_rows[j] * 256u + (size_t)c], d * step_mh, w_clamp);
                            }
                        }
                        if (step_st > 0) {
                            for (uint8_t j = 0; j < sc; j++) {
                                atomic_add_clamp_i16(&W_cls_st[(size_t)sbits[j] * 256u + (size_t)c], d * step_st, w_clamp);
                            }
                        }
                        if (step_st > 0) {
                            for (int32_t u = 0; u < n_cls_e; u++) {
                                if ((int32_t)cls_e_list[u] == c) {
                                    uint8_t ch = cls_seen_ch[u];
                                    if (ch < 5u && echo_cls_cap[ch] > 0) atomicAdd(&w_echo_cls[ch], d * step_st);
                                }
                            }
                        }
                    }
                }
            }

            /* --- STAGE 2: Within true class (Mc <= 128 -> at most 4 items/lane!) --- */
            if (Mc > 1 && Mc <= 128) {
                uint8_t kw = wrd_ccnt[idx];
                const uint32_t *wrow = wrd_cids + (size_t)idx * (size_t)K_wrd_max;
                int32_t sc_w[4] = {-1000000000, -1000000000, -1000000000, -1000000000};
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    int32_t m = lane + 32 * r;
                    if (m < Mc) {
                        int32_t acc = bias_wrd[coff + m];
                        for (uint8_t j = 0; j < kw; j++) acc += (int32_t)W_wrd[wrd_row_off[wrow[j]] + (uint64_t)m];
                        for (int32_t j = 0; j < n_mh; j++) acc += ((int32_t)W_mh2[(size_t)mh_rows[j] * (size_t)V + coff + m]) >> 2;
                        for (uint8_t j = 0; j < sc; j++) acc += ((int32_t)W_wrd_st[(size_t)sbits[j] * (size_t)V + coff + m]) >> 1;
                        for (uint8_t j = 0; j < ec; j++) {
                            if ((int32_t)tok_to_cls[et[j]] == y_c && (int32_t)tok_to_loc[et[j]] == m) acc += w_echo_wrd[ech[j]];
                        }
                        sc_w[r] = acc;
                    }
                }
                int32_t lwmax = sc_w[0];
                if (sc_w[1] > lwmax) lwmax = sc_w[1];
                if (sc_w[2] > lwmax) lwmax = sc_w[2];
                if (sc_w[3] > lwmax) lwmax = sc_w[3];
                int32_t wmax = __shfl_sync(0xFFFFFFFFu, warp_max_i32(lwmax), 0);
                int32_t q_w[4] = {0, 0, 0, 0};
                uint64_t lwtot = 0ULL;
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    int32_t m = lane + 32 * r;
                    if (m < Mc) {
                        int32_t g = wmax - sc_w[r]; if (g > lut_max) g = lut_max;
                        q_w[r] = exp_lut[g];
                        lwtot += (uint64_t)(uint32_t)q_w[r];
                    }
                }
                uint64_t wtot = __shfl_sync(0xFFFFFFFFu, warp_sum_u64(lwtot), 0);
                if (wtot > 0ULL) {
                    uint64_t rng = seed ^ ((uint64_t)(uint32_t)idx * 0xbf58476d1ce4e5b9ULL + (uint64_t)lane * 2246822519ULL + 53ULL);
                    uint64_t r64 = v28_xorshift64star(&rng);
                    #pragma unroll
                    for (int r = 0; r < 4; r++) {
                        int32_t m = lane + 32 * r;
                        if (m >= Mc) continue;
                        uint64_t r16 = (r64 >> (r * 16)) & 65535ULL;
                        uint64_t lhs = r16 * wtot;
                        uint64_t rhs = ((uint64_t)(uint32_t)q_w[r]) << 16;
                        int32_t d = (m == y_m) ? ((lhs >= rhs) ? 1 : 0) : ((lhs < rhs) ? -1 : 0);
                        if (d == 0) continue;
                        atomicAdd(&bias_wrd[coff + m], d * step_wrd);
                        for (uint8_t j = 0; j < kw; j++) {
                            atomic_add_clamp_i16(&W_wrd[wrd_row_off[wrow[j]] + (uint64_t)m], d * step_wrd, w_clamp);
                        }
                        if (step_mh > 0) {
                            for (int32_t j = 0; j < n_mh; j++) {
                                atomic_add_clamp_i16(&W_mh2[(size_t)mh_rows[j] * (size_t)V + coff + m], d * step_mh, w_clamp);
                            }
                        }
                        if (step_st > 0) {
                            for (uint8_t j = 0; j < sc; j++) {
                                atomic_add_clamp_i16(&W_wrd_st[(size_t)sbits[j] * (size_t)V + coff + m], d * step_st, w_clamp);
                            }
                            for (uint8_t j = 0; j < ec; j++) {
                                if ((int32_t)tok_to_cls[et[j]] == y_c && (int32_t)tok_to_loc[et[j]] == m) {
                                    uint8_t ch = ech[j];
                                    if (ch < 5u && echo_wrd_cap[ch] > 0) atomicAdd(&w_echo_wrd[ch], d * step_st);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /* Flush coalesced hot stopword clause updates from shared memory once per block */
    __syncthreads();
    for (int i = tid; i < hot_elems; i += (int32_t)blockDim.x) {
        int32_t d = sh_hot_cls[i];
        if (d != 0) atomic_add_clamp_i16(&W_cls[i], d, w_clamp);
    }
}

/* -------------------------------------------------------------------------
 * 4. KERNEL 3: BIT-EXACT FROZEN v20 STAGE-1 + STAGE-2 BASE LOGIT EXTRACTOR
 *    1 Warp (32 lanes) = 1 Token `idx`. Bit-for-bit identical to CPU `extract_v20_stage12_base_c`!
 * ------------------------------------------------------------------------- */
__global__ void v28_cuda_extract_v20_stage12_kernel(
    int32_t         N,
    int32_t         V,
    int32_t         K_cls_max,
    int32_t         K_wrd_max,
    int32_t         K_p2c_max,
    int32_t         K_p2w_max,
    int32_t         E_max,
    int32_t         is_sparse,
    int32_t         use_attn,
    const uint16_t *__restrict__ ids,
    const uint8_t  *__restrict__ mh_bits,
    const uint8_t  *__restrict__ tok_to_cls,
    const uint8_t  *__restrict__ tok_to_loc,
    const uint16_t *__restrict__ cls_off,
    const uint64_t *__restrict__ wrd_off,
    const uint32_t *__restrict__ cls_cids, const uint8_t *__restrict__ cls_ccnt,
    const uint32_t *__restrict__ wrd_cids, const uint8_t *__restrict__ wrd_ccnt,
    const uint32_t *__restrict__ p2c_cids, const uint8_t *__restrict__ p2c_ccnt,
    const uint32_t *__restrict__ p2w_cids, const uint8_t *__restrict__ p2w_ccnt,
    const uint8_t  *__restrict__ st_bits,  const uint8_t *__restrict__ st_cnt,
    const uint16_t *__restrict__ e_tok,    const uint8_t *__restrict__ e_ch, const uint8_t *__restrict__ e_cnt,
    const uint8_t  *__restrict__ a_cls,    const uint16_t *__restrict__ a_toks,
    const uint8_t  *__restrict__ a_wts,    const uint8_t *__restrict__ a_cnts,
    /* Dense int8 */
    const int8_t   *__restrict__ W_cls_i8,    const int8_t *__restrict__ W_mh1_i8,
    const int8_t   *__restrict__ W_cls_st_i8, const int8_t *__restrict__ W_p2_cls_i8,
    const int8_t   *__restrict__ W_acls_i8,
    const int8_t   *__restrict__ W_wrd_i8,    const uint64_t *__restrict__ wrd_row_off,
    const int8_t   *__restrict__ W_mh2_i8,    const int8_t *__restrict__ W_wrd_st_i8,
    const int8_t   *__restrict__ W_p2_wrd_i8, const uint64_t *__restrict__ p2w_row_off,
    /* Sparse CSR int8 */
    const uint32_t *__restrict__ c_rp,   const uint8_t *__restrict__ c_ci,   const int8_t *__restrict__ c_vi8,
    const uint32_t *__restrict__ mh1_rp, const uint8_t *__restrict__ mh1_ci, const int8_t *__restrict__ mh1_vi8,
    const uint32_t *__restrict__ cs_rp,  const uint8_t *__restrict__ cs_ci,  const int8_t *__restrict__ cs_vi8,
    const uint32_t *__restrict__ p2c_rp, const uint8_t *__restrict__ p2c_ci, const int8_t *__restrict__ p2c_vi8,
    const uint32_t *__restrict__ ac_rp,  const uint8_t *__restrict__ ac_ci,  const int8_t *__restrict__ ac_vi8,
    const uint32_t *__restrict__ w_rp,   const uint8_t *__restrict__ w_ci,   const int8_t *__restrict__ w_vi8,
    const uint32_t *__restrict__ mh2_rp, const uint8_t *__restrict__ mh2_ci, const int8_t *__restrict__ mh2_vi8,
    const uint32_t *__restrict__ ws_rp,  const uint8_t *__restrict__ ws_ci,  const int8_t *__restrict__ ws_vi8,
    const uint32_t *__restrict__ p2w_rp, const uint8_t *__restrict__ p2w_ci, const int8_t *__restrict__ p2w_vi8,
    /* Biases / Echo / Attn Gates */
    const int32_t  *__restrict__ bias_cls, const int32_t *__restrict__ w_echo_cls,
    const int32_t  *__restrict__ w_attn_cls, const int8_t *__restrict__ W_gate_cls_i8, const int32_t *__restrict__ attn_cls_cap,
    const int32_t  *__restrict__ bias_wrd, const int32_t *__restrict__ w_echo_wrd,
    const int32_t  *__restrict__ w_attn_wrd, const int8_t *__restrict__ W_gate_wrd_i8, const int32_t *__restrict__ attn_wrd_cap,
    int16_t        *__restrict__ out_base_cls,
    int16_t        *__restrict__ out_base_wrd
) {
    /* 1 Thread = 1 Token for exact CSR/dense parity and zero warp-sync complexity! */
    int32_t idx = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx <= 0 || idx >= N) return;

    int32_t sc_c[256];
    uint16_t mh_rows[24];
    for (int c = 0; c < 256; c++) sc_c[c] = bias_cls[c];

    int32_t n_mh = gather_mh_rows_dev(idx, ids, mh_bits, mh_rows);
    uint8_t kc = cls_ccnt[idx];
    const uint32_t *crow = cls_cids + (size_t)idx * (size_t)K_cls_max;
    uint8_t sc = st_cnt[idx];
    const uint8_t *sbits = st_bits + (size_t)idx * 12u;
    uint8_t kp2c = (p2c_ccnt != NULL) ? p2c_ccnt[idx] : 0u;
    const uint32_t *p2row = (kp2c > 0u) ? (p2c_cids + (size_t)idx * (size_t)K_p2c_max) : NULL;
    uint8_t ac_live = (use_attn && a_cls != NULL) ? a_cls[idx] : 255u;

    if (!is_sparse) {
        for (uint8_t j = 0; j < kc; j++) {
            const int8_t *wr = W_cls_i8 + (size_t)crow[j] * 256u;
            for (int c = 0; c < 256; c++) sc_c[c] += ((int32_t)wr[c]) << 2;
        }
        for (int32_t j = 0; j < n_mh; j++) {
            const int8_t *mr = W_mh1_i8 + (size_t)mh_rows[j] * 256u;
            for (int c = 0; c < 256; c++) sc_c[c] += (int32_t)mr[c];
        }
        for (uint8_t j = 0; j < sc; j++) {
            const int8_t *sr = W_cls_st_i8 + (size_t)sbits[j] * 256u;
            for (int c = 0; c < 256; c++) sc_c[c] += ((int32_t)sr[c]) << 1;
        }
        for (uint8_t j = 0; j < kp2c; j++) {
            const int8_t *wr = W_p2_cls_i8 + (size_t)p2row[j] * 256u;
            for (int c = 0; c < 256; c++) sc_c[c] += ((int32_t)wr[c]) << 1;
        }
        if (use_attn && ac_live < 255u && W_acls_i8 != NULL) {
            const int8_t *ar = W_acls_i8 + (size_t)ac_live * 256u;
            for (int c = 0; c < 256; c++) sc_c[c] += ((int32_t)ar[c]) << 1;
        }
    } else {
        for (uint8_t j = 0; j < kc; j++) {
            uint32_t cid = crow[j];
            for (uint32_t p = c_rp[cid], p1 = c_rp[cid + 1]; p < p1; p++) sc_c[c_ci[p]] += ((int32_t)c_vi8[p]) << 2;
        }
        for (int32_t j = 0; j < n_mh; j++) {
            uint32_t mid = mh_rows[j];
            for (uint32_t p = mh1_rp[mid], p1 = mh1_rp[mid + 1]; p < p1; p++) sc_c[mh1_ci[p]] += (int32_t)mh1_vi8[p];
        }
        for (uint8_t j = 0; j < sc; j++) {
            uint32_t sb = sbits[j];
            for (uint32_t p = cs_rp[sb], p1 = cs_rp[sb + 1]; p < p1; p++) sc_c[cs_ci[p]] += ((int32_t)cs_vi8[p]) << 1;
        }
        for (uint8_t j = 0; j < kp2c; j++) {
            uint32_t pid = p2row[j];
            for (uint32_t p = p2c_rp[pid], p1 = p2c_rp[pid + 1]; p < p1; p++) sc_c[p2c_ci[p]] += ((int32_t)p2c_vi8[p]) << 1;
        }
        if (use_attn && ac_live < 255u && ac_rp != NULL) {
            for (uint32_t p = ac_rp[ac_live], p1 = ac_rp[ac_live + 1]; p < p1; p++) sc_c[ac_ci[p]] += ((int32_t)ac_vi8[p]) << 1;
        }
    }

    uint8_t ec = e_cnt[idx];
    const uint16_t *et = e_tok + (size_t)idx * (size_t)E_max;
    const uint8_t  *ech = e_ch + (size_t)idx * (size_t)E_max;
    uint8_t cls_seen_ch[32], cls_e_list[32];
    int32_t n_cls_e = 0;
    for (uint8_t j = 0; j < ec; j++) {
        uint8_t cc = tok_to_cls[et[j]], ch = ech[j];
        int found = 0;
        for (int32_t u = 0; u < n_cls_e; u++) {
            if (cls_e_list[u] == cc) { if (ch < cls_seen_ch[u]) cls_seen_ch[u] = ch; found = 1; break; }
        }
        if (!found && n_cls_e < 32) { cls_e_list[n_cls_e] = cc; cls_seen_ch[n_cls_e] = ch; n_cls_e++; }
    }
    for (int32_t u = 0; u < n_cls_e; u++) sc_c[cls_e_list[u]] += w_echo_cls[cls_seen_ch[u]];

    int32_t c1 = (int32_t)tok_to_cls[ids[idx - 1]];
    if (use_attn && a_cnts != NULL) {
        const uint8_t  *cnt_row = a_cnts + (size_t)idx * V28_N_HEADS;
        const uint16_t *tok_row = a_toks + (size_t)idx * (V28_N_HEADS * V28_ATTN_K);
        const uint8_t  *wt_row  = a_wts  + (size_t)idx * (V28_N_HEADS * V28_ATTN_K);
        for (int h = 0; h < V28_N_HEADS; h++) {
            int32_t g = v28_clamp_i32(w_attn_cls[h] + (((int32_t)W_gate_cls_i8[c1 * V28_N_HEADS + h]) << 1), 0, attn_cls_cap[h]);
            uint8_t cnt = cnt_row[h];
            if (cnt == 0u || g == 0) continue;
            const uint16_t *ht = tok_row + h * V28_ATTN_K;
            const uint8_t  *hw = wt_row  + h * V28_ATTN_K;
            for (uint8_t i = 0; i < cnt; i++) sc_c[tok_to_cls[ht[i]]] += (g * (int32_t)hw[i]) >> 8;
        }
    }
    int16_t *dst_c = out_base_cls + (size_t)idx * 256u;
    for (int c = 0; c < 256; c++) dst_c[c] = v28_clamp_i16(sc_c[c], -30000, 30000);

    /* Stage 2 */
    int32_t y_c = (int32_t)tok_to_cls[ids[idx]];
    uint16_t coff = cls_off[y_c];
    int32_t Mc = (int32_t)(cls_off[y_c + 1] - coff);
    int16_t *dst_w = out_base_wrd + wrd_off[idx];
    if (Mc <= 1 || Mc > 128) { if (Mc == 1) dst_w[0] = 0; return; }

    int32_t sc_w[128];
    for (int32_t m = 0; m < Mc; m++) sc_w[m] = bias_wrd[coff + m];
    uint8_t kw = wrd_ccnt[idx];
    const uint32_t *wrow = wrd_cids + (size_t)idx * (size_t)K_wrd_max;
    uint8_t kp2w = (p2w_ccnt != NULL) ? p2w_ccnt[idx] : 0u;
    const uint32_t *p2wrow = (kp2w > 0u) ? (p2w_cids + (size_t)idx * (size_t)K_p2w_max) : NULL;

    if (!is_sparse) {
        for (uint8_t j = 0; j < kw; j++) {
            const int8_t *rp = W_wrd_i8 + wrd_row_off[wrow[j]];
            for (int32_t m = 0; m < Mc; m++) sc_w[m] += ((int32_t)rp[m]) << 2;
        }
        for (int32_t j = 0; j < n_mh; j++) {
            const int8_t *mr = W_mh2_i8 + (size_t)mh_rows[j] * (size_t)V + coff;
            for (int32_t m = 0; m < Mc; m++) sc_w[m] += (int32_t)mr[m];
        }
        for (uint8_t j = 0; j < sc; j++) {
            const int8_t *sr = W_wrd_st_i8 + (size_t)sbits[j] * (size_t)V + coff;
            for (int32_t m = 0; m < Mc; m++) sc_w[m] += ((int32_t)sr[m]) << 1;
        }
        for (uint8_t j = 0; j < kp2w; j++) {
            const int8_t *rp = W_p2_wrd_i8 + p2w_row_off[p2wrow[j]];
            for (int32_t m = 0; m < Mc; m++) sc_w[m] += ((int32_t)rp[m]) << 1;
        }
    } else {
        for (uint8_t j = 0; j < kw; j++) {
            uint32_t wid = wrow[j];
            for (uint32_t p = w_rp[wid], p1 = w_rp[wid + 1]; p < p1; p++) sc_w[w_ci[p]] += ((int32_t)w_vi8[p]) << 2;
        }
        for (int32_t j = 0; j < n_mh; j++) {
            uint32_t mid = (uint32_t)mh_rows[j] * 256u + (uint32_t)y_c;
            for (uint32_t p = mh2_rp[mid], p1 = mh2_rp[mid + 1]; p < p1; p++) sc_w[mh2_ci[p]] += (int32_t)mh2_vi8[p];
        }
        for (uint8_t j = 0; j < sc; j++) {
            uint32_t sid = (uint32_t)sbits[j] * 256u + (uint32_t)y_c;
            for (uint32_t p = ws_rp[sid], p1 = ws_rp[sid + 1]; p < p1; p++) sc_w[ws_ci[p]] += ((int32_t)ws_vi8[p]) << 1;
        }
        for (uint8_t j = 0; j < kp2w; j++) {
            uint32_t pid = p2wrow[j];
            for (uint32_t p = p2w_rp[pid], p1 = p2w_rp[pid + 1]; p < p1; p++) sc_w[p2w_ci[p]] += ((int32_t)p2w_vi8[p]) << 1;
        }
    }
    for (uint8_t j = 0; j < ec; j++) {
        if ((int32_t)tok_to_cls[et[j]] == y_c) sc_w[tok_to_loc[et[j]]] += w_echo_wrd[ech[j]];
    }
    if (use_attn && a_cnts != NULL) {
        const uint8_t  *cnt_row = a_cnts + (size_t)idx * V28_N_HEADS;
        const uint16_t *tok_row = a_toks + (size_t)idx * (V28_N_HEADS * V28_ATTN_K);
        const uint8_t  *wt_row  = a_wts  + (size_t)idx * (V28_N_HEADS * V28_ATTN_K);
        for (int h = 0; h < V28_N_HEADS; h++) {
            int32_t g = v28_clamp_i32(w_attn_wrd[h] + (((int32_t)W_gate_wrd_i8[c1 * V28_N_HEADS + h]) << 1), 0, attn_wrd_cap[h]);
            uint8_t cnt = cnt_row[h];
            if (cnt == 0u || g == 0) continue;
            const uint16_t *ht = tok_row + h * V28_ATTN_K;
            const uint8_t  *hw = wt_row  + h * V28_ATTN_K;
            int32_t pk = (int32_t)hw[0];
            if (pk <= 0) continue;
            for (uint8_t i = 0; i < cnt; i++) {
                if ((int32_t)tok_to_cls[ht[i]] == y_c) {
                    int32_t w_rel = ((int32_t)hw[i] * 255) / pk;
                    sc_w[tok_to_loc[ht[i]]] += (g * w_rel) >> 8;
                }
            }
        }
    }
    for (int32_t m = 0; m < Mc; m++) dst_w[m] = v28_clamp_i16(sc_w[m], -30000, 30000);
}

/* -------------------------------------------------------------------------
 * 5. KERNEL 4 (CROWN JEWEL): BLOCK-PER-DOCUMENT v27 JOINT STAGE-1+2 TRAINER
 *    Grid = `nb` document chunks (`16..256` concurrent docs across all SMs!)
 *    Block = 128 threads = 4 warps (Warp g owns 64-latch bank g of H1=256!)
 *    Thread `tid = g*32 + lane` owns latches `j0 = g*64 + lane`, `j1 = g*64 + 32 + lane`.
 *    BIT-EXACT (`max_abs_diff == 0`) with CPU `train_v27_joint_epoch_c`!
 * ------------------------------------------------------------------------- */
__global__ void v28_cuda_v27_doc_batch_kernel(
    int32_t         b0,
    int32_t         nb,
    const int32_t  *__restrict__ chunk_off,
    const int32_t  *__restrict__ chunk_order,
    const uint16_t *__restrict__ ids,
    const uint8_t  *__restrict__ tok_to_cls,
    const uint8_t  *__restrict__ tok_to_loc,
    const uint16_t *__restrict__ cls_off,
    const uint64_t *__restrict__ wrd_off,
    const int16_t  *__restrict__ base_cls,
    const int16_t  *__restrict__ base_wrd,
    const uint16_t *__restrict__ feat_table,
    int32_t         K_in,
    int32_t         N_in,
    int32_t         V_wrd,
    int32_t         H_s2,
    int32_t         train_l1,
    int32_t         in_u_sh,
    int32_t         in_g_rsh,
    int32_t         rec_u_sh,
    int32_t         rec_g_rsh,
    int32_t         out_cls_rsh,
    int32_t         out_wrd_rsh,
    int32_t         s2_cred_rsh,
    int32_t         margin_h,
    const int32_t  *__restrict__ exp_lut,
    int32_t         lut_len,
    /* Pre-quantized int8 shadows + shifted biases */
    const int8_t   *__restrict__ W1ui_i8,    /* [N_in, 256] */
    const int8_t   *__restrict__ W1gi_i8,    /* [N_in, 256] */
    const int8_t   *__restrict__ W1ur_i8,    /* [256, 64] */
    const int8_t   *__restrict__ W1gr_i8,    /* [256, 64] */
    const int32_t  *__restrict__ b1u_eff,    /* [256] */
    const int32_t  *__restrict__ b1g_eff,    /* [256] */
    const int8_t   *__restrict__ Wcls_i8,    /* [256, 256] */
    const int32_t  *__restrict__ bc_eff,     /* [256] */
    const int8_t   *__restrict__ Wwrd_i8,    /* [H_s2, V_wrd] */
    const int32_t  *__restrict__ bw_eff,     /* [V_wrd] */
    /* Per-block scratch trace buffers (`nb` slices, zeroed at chunk end!) */
    int16_t        *__restrict__ scratch_e1ui,  /* [nb * N_in * 256] */
    int16_t        *__restrict__ scratch_e1gi,  /* [nb * N_in * 256] */
    int16_t        *__restrict__ scratch_e1ur,  /* [nb * 256 * 64] */
    int16_t        *__restrict__ scratch_e1gr,  /* [nb * 256 * 64] */
    /* Shared mini-batch int32 gradient accumulators (exact associative atomicAdd!) */
    int32_t        *__restrict__ A1_ui,
    int32_t        *__restrict__ A1_gi,
    int32_t        *__restrict__ A1_ur,
    int32_t        *__restrict__ A1_gr,
    int32_t        *__restrict__ Ab1_u,
    int32_t        *__restrict__ Ab1_g,
    int32_t        *__restrict__ A_cls,
    int32_t        *__restrict__ Ab_cls,
    int32_t        *__restrict__ A_wrd,
    int32_t        *__restrict__ Ab_wrd,
    uint32_t       *__restrict__ cls_vis     /* [256] atomicOr visited mask */
) {
    int32_t bi = (int32_t)blockIdx.x;
    if (bi >= nb) return;
    int32_t cid = chunk_order[b0 + bi];
    int32_t s0 = chunk_off[cid], s1_end = chunk_off[cid + 1];
    if (s1_end - s0 < 2) return;

    int32_t tid  = (int32_t)threadIdx.x;   /* 0..127 */
    int32_t g    = tid >> 5;               /* 0..3   */
    int32_t lane = tid & 31;               /* 0..31  */
    int32_t base = g * 64;
    int32_t j0   = base + lane;
    int32_t j1   = base + 32 + lane;
    int32_t s2_off = 256 - H_s2;
    int32_t has_s2 = (H_s2 > 0 && Wwrd_i8 != NULL && base_wrd != NULL);
    int32_t lut_max = lut_len - 1;

    __shared__ int8_t   sh_s1[256];
    __shared__ int8_t   sh_s1_prev[256];
    __shared__ int32_t  sh_err_c[256];
    __shared__ int32_t  sh_err_w[128];
    __shared__ int32_t  sh_red_max[4];
    __shared__ uint64_t sh_red_sum[4];
    __shared__ int32_t  sh_act_in[16];
    __shared__ int32_t  sh_n_in;
    __shared__ uint8_t  sh_seen_flag[V28_MAX_NIN];
    __shared__ int32_t  sh_seen_list[V28_MAX_NIN];
    __shared__ int32_t  sh_n_seen;

    for (int i = tid; i < N_in; i += 128) sh_seen_flag[i] = 0u;
    if (tid == 0) sh_n_seen = 0;
    sh_s1[j0] = 0; sh_s1[j1] = 0;
    __syncthreads();

    int16_t *e1_ui = scratch_e1ui + (size_t)bi * (size_t)N_in * 256u;
    int16_t *e1_gi = scratch_e1gi + (size_t)bi * (size_t)N_in * 256u;
    int16_t *e1_ur = scratch_e1ur + (size_t)bi * (size_t)(256 * 64);
    int16_t *e1_gr = scratch_e1gr + (size_t)bi * (size_t)(256 * 64);

    /* Per-thread persistent L1 registers for its 2 latches (j0, j1) */
    int32_t m1_0 = 0, m1_1 = 0;
    uint8_t h1_0 = 0u, h1_1 = 0u;
    int16_t eb1u_0 = 0, eb1u_1 = 0, eb1g_0 = 0, eb1g_1 = 0;
    int32_t b1u0 = b1u_eff[j0], b1u1 = b1u_eff[j1];
    int32_t b1g0 = b1g_eff[j0], b1g1 = b1g_eff[j1];
    int32_t rec_act = 0;

    for (int32_t t = s0 + 1; t < s1_end; t++) {
        sh_s1_prev[j0] = sh_s1[j0];
        sh_s1_prev[j1] = sh_s1[j1];
        if (tid == 0) {
            uint16_t x_tok = ids[t - 1];
            const uint16_t *ft = feat_table + (size_t)x_tok * (size_t)K_in;
            int32_t nin = 0;
            for (int32_t k = 0; k < K_in; k++) {
                uint16_t fid = ft[k];
                if (fid != 0xFFFFu && (int32_t)fid < N_in) sh_act_in[nin++] = (int32_t)fid;
            }
            sh_n_in = nin;
        }
        __syncthreads();

        /* --- 1. L1 Block-Diagonal 4x64 Forward (Warp g -> Bank g, 100% coalesced!) --- */
        int32_t u0 = 0, u1 = 0, a0 = 0, a1 = 0;
        if (rec_act) {
            for (int32_t k = 0; k < 64; k++) {
                int32_t src = base + k;
                const int8_t *wu = W1ur_i8 + (size_t)src * 64u;
                const int8_t *wg = W1gr_i8 + (size_t)src * 64u;
                if (sh_s1_prev[src] > 0) {
                    u0 += (int32_t)wu[lane];      u1 += (int32_t)wu[32 + lane];
                    a0 += (int32_t)wg[lane];      a1 += (int32_t)wg[32 + lane];
                } else {
                    u0 -= (int32_t)wu[lane];      u1 -= (int32_t)wu[32 + lane];
                    a0 -= (int32_t)wg[lane];      a1 -= (int32_t)wg[32 + lane];
                }
            }
        }
        int32_t in_u0 = 0, in_u1 = 0, in_g0 = 0, in_g1 = 0;
        int32_t nin = sh_n_in;
        for (int32_t a = 0; a < nin; a++) {
            int32_t f = sh_act_in[a];
            const int8_t *wu = W1ui_i8 + (size_t)f * 256u;
            const int8_t *wg = W1gi_i8 + (size_t)f * 256u;
            in_u0 += (int32_t)wu[j0]; in_u1 += (int32_t)wu[j1];
            in_g0 += (int32_t)wg[j0]; in_g1 += (int32_t)wg[j1];
        }

        /* Latch j0 */
        int32_t ru0 = (rec_u_sh >= 0) ? (u0 << rec_u_sh) : v28_shr_trunc(u0, -rec_u_sh);
        int32_t ur0 = b1u0 + ru0 + (in_u0 << in_u_sh);
        int32_t ar0 = b1g0 + v28_shr_trunc(a0, rec_g_rsh) + (in_g_rsh > 0 ? v28_shr_trunc(in_g0, in_g_rsh) : in_g0);
        int32_t th0 = v28_int_tanh_q8(ur0);
        int32_t al0 = v28_clamp_i32((ar0 + 64) >> 3, 0, 16);
        int32_t ud0 = 256 - ((th0 * th0) >> 8); if (ud0 < 8) ud0 = 8;
        int32_t ud1_0 = ((16 - al0) * ud0) >> 4;
        int32_t ad0 = al0 * (16 - al0); if (ar0 > -112 && ar0 < 112 && ad0 < 8) ad0 = 8;
        int32_t gd1_0 = v28_clamp_i32(v28_shr_trunc((m1_0 - th0) * ad0, 7), -256, 256);
        m1_0 = v28_shr4_round(al0 * m1_0 + (16 - al0) * th0);
        h1_0 = (m1_0 > 0) ? 1u : 0u;
        sh_s1[j0] = (m1_0 > 0) ? 1 : -1;

        /* Latch j1 */
        int32_t ru1 = (rec_u_sh >= 0) ? (u1 << rec_u_sh) : v28_shr_trunc(u1, -rec_u_sh);
        int32_t ur1 = b1u1 + ru1 + (in_u1 << in_u_sh);
        int32_t ar1 = b1g1 + v28_shr_trunc(a1, rec_g_rsh) + (in_g_rsh > 0 ? v28_shr_trunc(in_g1, in_g_rsh) : in_g1);
        int32_t th1 = v28_int_tanh_q8(ur1);
        int32_t al1 = v28_clamp_i32((ar1 + 64) >> 3, 0, 16);
        int32_t ud1 = 256 - ((th1 * th1) >> 8); if (ud1 < 8) ud1 = 8;
        int32_t ud1_1 = ((16 - al1) * ud1) >> 4;
        int32_t ad1 = al1 * (16 - al1); if (ar1 > -112 && ar1 < 112 && ad1 < 8) ad1 = 8;
        int32_t gd1_1 = v28_clamp_i32(v28_shr_trunc((m1_1 - th1) * ad1, 7), -256, 256);
        m1_1 = v28_shr4_round(al1 * m1_1 + (16 - al1) * th1);
        h1_1 = (m1_1 > 0) ? 1u : 0u;
        sh_s1[j1] = (m1_1 > 0) ? 1 : -1;

        /* --- 2. Q12 Forward-Only Int-eProp Traces (Exclusive per-thread columns j0, j1!) --- */
        if (train_l1) {
            int32_t n_seen = sh_n_seen;
            for (int32_t s = 0; s < n_seen; s++) {
                int32_t f = sh_seen_list[s];
                int16_t *eu = e1_ui + (size_t)f * 256u;
                int16_t *eg = e1_gi + (size_t)f * 256u;
                eu[j0] = (int16_t)v28_shr4_round((int32_t)eu[j0] * al0);
                eg[j0] = (int16_t)v28_shr4_round((int32_t)eg[j0] * al0);
                eu[j1] = (int16_t)v28_shr4_round((int32_t)eu[j1] * al1);
                eg[j1] = (int16_t)v28_shr4_round((int32_t)eg[j1] * al1);
            }
            if (rec_act) {
                for (int32_t k = 0; k < 64; k++) {
                    int32_t src = base + k;
                    int16_t *eu = e1_ur + (size_t)src * 64u;
                    int16_t *eg = e1_gr + (size_t)src * 64u;
                    if (sh_s1_prev[src] > 0) {
                        eu[lane]      = v28_clamp_i16(v28_shr4_round((int32_t)eu[lane]      * al0) + (ud1_0 << 3), -16384, 16384);
                        eg[lane]      = v28_clamp_i16(v28_shr4_round((int32_t)eg[lane]      * al0) + (gd1_0 << 3), -16384, 16384);
                        eu[32 + lane] = v28_clamp_i16(v28_shr4_round((int32_t)eu[32 + lane] * al1) + (ud1_1 << 3), -16384, 16384);
                        eg[32 + lane] = v28_clamp_i16(v28_shr4_round((int32_t)eg[32 + lane] * al1) + (gd1_1 << 3), -16384, 16384);
                    } else {
                        eu[lane]      = v28_clamp_i16(v28_shr4_round((int32_t)eu[lane]      * al0) - (ud1_0 << 3), -16384, 16384);
                        eg[lane]      = v28_clamp_i16(v28_shr4_round((int32_t)eg[lane]      * al0) - (gd1_0 << 3), -16384, 16384);
                        eu[32 + lane] = v28_clamp_i16(v28_shr4_round((int32_t)eu[32 + lane] * al1) - (ud1_1 << 3), -16384, 16384);
                        eg[32 + lane] = v28_clamp_i16(v28_shr4_round((int32_t)eg[32 + lane] * al1) - (gd1_1 << 3), -16384, 16384);
                    }
                }
            }
            eb1u_0 = v28_clamp_i16(v28_shr4_round((int32_t)eb1u_0 * al0) + (ud1_0 << 4), -16384, 16384);
            eb1g_0 = v28_clamp_i16(v28_shr4_round((int32_t)eb1g_0 * al0) + (gd1_0 << 4), -16384, 16384);
            eb1u_1 = v28_clamp_i16(v28_shr4_round((int32_t)eb1u_1 * al1) + (ud1_1 << 4), -16384, 16384);
            eb1g_1 = v28_clamp_i16(v28_shr4_round((int32_t)eb1g_1 * al1) + (gd1_1 << 4), -16384, 16384);

            for (int32_t a = 0; a < nin; a++) {
                int32_t f = sh_act_in[a];
                int16_t *eu = e1_ui + (size_t)f * 256u;
                int16_t *eg = e1_gi + (size_t)f * 256u;
                eu[j0] = v28_clamp_i16((int32_t)eu[j0] + (ud1_0 << 4), -16384, 16384);
                eg[j0] = v28_clamp_i16((int32_t)eg[j0] + (gd1_0 << 4), -16384, 16384);
                eu[j1] = v28_clamp_i16((int32_t)eu[j1] + (ud1_1 << 4), -16384, 16384);
                eg[j1] = v28_clamp_i16((int32_t)eg[j1] + (gd1_1 << 4), -16384, 16384);
            }
            __syncthreads();
            if (tid == 0) {
                for (int32_t a = 0; a < nin; a++) {
                    int32_t f = sh_act_in[a];
                    if (!sh_seen_flag[f]) { sh_seen_flag[f] = 1u; sh_seen_list[sh_n_seen++] = f; }
                }
            }
        }
        rec_act = 1;
        __syncthreads();

        /* --- 3. STAGE-1 RESIDUAL READOUT (2 classes per thread: c0=tid, c1=tid+128) --- */
        uint16_t y_tok = ids[t];
        int32_t  y_c = (int32_t)tok_to_cls[y_tok];
        int32_t  y_m = (int32_t)tok_to_loc[y_tok];
        int32_t  c0 = tid, c1 = tid + 128;

        int32_t s_c0 = 0, s_c1 = 0;
        for (int32_t k = 0; k < 256; k++) {
            const int8_t *wo = Wcls_i8 + (size_t)k * 256u;
            if (sh_s1[k] > 0) { s_c0 += (int32_t)wo[c0]; s_c1 += (int32_t)wo[c1]; }
            else              { s_c0 -= (int32_t)wo[c0]; s_c1 -= (int32_t)wo[c1]; }
        }
        const int16_t *bc = base_cls + (size_t)t * 256u;
        if (out_cls_rsh > 0) {
            s_c0 = (int32_t)bc[c0] + bc_eff[c0] + v28_shr_trunc(s_c0, out_cls_rsh);
            s_c1 = (int32_t)bc[c1] + bc_eff[c1] + v28_shr_trunc(s_c1, out_cls_rsh);
        } else {
            s_c0 = (int32_t)bc[c0] + bc_eff[c0] + s_c0;
            s_c1 = (int32_t)bc[c1] + bc_eff[c1] + s_c1;
        }

        int32_t wmx = warp_max_i32((s_c0 > s_c1) ? s_c0 : s_c1);
        if (lane == 0) sh_red_max[g] = wmx;
        __syncthreads();
        int32_t smax = sh_red_max[0];
        if (sh_red_max[1] > smax) smax = sh_red_max[1];
        if (sh_red_max[2] > smax) smax = sh_red_max[2];
        if (sh_red_max[3] > smax) smax = sh_red_max[3];

        int32_t g0 = smax - s_c0; if (g0 > lut_max) g0 = lut_max;
        int32_t g1 = smax - s_c1; if (g1 > lut_max) g1 = lut_max;
        int32_t q0 = exp_lut[g0], q1 = exp_lut[g1];
        uint64_t wsm = warp_sum_u64((uint64_t)(uint32_t)q0 + (uint64_t)(uint32_t)q1);
        if (lane == 0) sh_red_sum[g] = wsm;
        __syncthreads();
        uint64_t tot = sh_red_sum[0] + sh_red_sum[1] + sh_red_sum[2] + sh_red_sum[3];
        if (tot == 0ULL) tot = 1ULL;

        int32_t p0 = (int32_t)((((uint64_t)(uint32_t)q0) << 16) / tot);
        int32_t p1 = (int32_t)((((uint64_t)(uint32_t)q1) << 16) / tot);
        int32_t ec0 = v28_shr4_round(((c0 == y_c) ? 65536 : 0) - p0);
        int32_t ec1 = v28_shr4_round(((c1 == y_c) ? 65536 : 0) - p1);
        sh_err_c[c0] = ec0;
        sh_err_c[c1] = ec1;

        atomicAdd(&Ab_cls[c0], ec0);
        atomicAdd(&Ab_cls[c1], ec1);
        for (int32_t k = 0; k < 256; k++) {
            int32_t *ao = A_cls + (size_t)k * 256u;
            if (sh_s1[k] > 0) { atomicAdd(&ao[c0], ec0); atomicAdd(&ao[c1], ec1); }
            else              { atomicAdd(&ao[c0], -ec0); atomicAdd(&ao[c1], -ec1); }
        }

        /* --- 4. STAGE-2 WITHIN-CLASS READOUT (1 thread per word m < Mc <= 128!) --- */
        uint16_t coff = cls_off[y_c];
        int32_t  Mc = (int32_t)(cls_off[y_c + 1] - coff);
        int32_t  do_s2 = (has_s2 && Mc > 1 && Mc <= 128);
        if (do_s2) {
            if (tid == 0) atomicOr(&cls_vis[y_c], 1u);
            int32_t sw = -1000000000;
            if (tid < Mc) {
                int32_t acc = 0;
                for (int32_t k = 0; k < H_s2; k++) {
                    int8_t w = Wwrd_i8[(size_t)k * (size_t)V_wrd + coff + tid];
                    acc += (sh_s1[s2_off + k] > 0) ? (int32_t)w : -(int32_t)w;
                }
                int32_t bv = (int32_t)base_wrd[wrd_off[t] + (uint64_t)tid] + bw_eff[coff + tid];
                sw = bv + ((out_wrd_rsh > 0) ? v28_shr_trunc(acc, out_wrd_rsh) : acc);
            }
            int32_t wwmx = warp_max_i32(sw);
            if (lane == 0) sh_red_max[g] = wwmx;
            __syncthreads();
            int32_t wsmax = sh_red_max[0];
            if (sh_red_max[1] > wsmax) wsmax = sh_red_max[1];
            if (sh_red_max[2] > wsmax) wsmax = sh_red_max[2];
            if (sh_red_max[3] > wsmax) wsmax = sh_red_max[3];

            int32_t qw = 0;
            if (tid < Mc) {
                int32_t gw = wsmax - sw; if (gw > lut_max) gw = lut_max;
                qw = exp_lut[gw];
            }
            uint64_t wwsm = warp_sum_u64((uint64_t)(uint32_t)qw);
            if (lane == 0) sh_red_sum[g] = wwsm;
            __syncthreads();
            uint64_t wtot = sh_red_sum[0] + sh_red_sum[1] + sh_red_sum[2] + sh_red_sum[3];
            if (wtot == 0ULL) wtot = 1ULL;

            if (tid < Mc) {
                int32_t pw = (int32_t)((((uint64_t)(uint32_t)qw) << 16) / wtot);
                int32_t ew = v28_shr4_round(((tid == y_m) ? 65536 : 0) - pw);
                sh_err_w[tid] = ew;
                atomicAdd(&Ab_wrd[coff + tid], ew);
                for (int32_t k = 0; k < H_s2; k++) {
                    int32_t *aw = A_wrd + (size_t)k * (size_t)V_wrd + coff + tid;
                    atomicAdd(aw, (sh_s1[s2_off + k] > 0) ? ew : -ew);
                }
            }
        }
        __syncthreads();

        /* --- 5. JOINT STAGE-1 + STAGE-2 Int-TP CREDIT + Q12 Int-eProp ACCUMULATE --- */
        if (train_l1) {
            const int8_t *woc0 = Wcls_i8 + (size_t)j0 * 256u;
            const int8_t *woc1 = Wcls_i8 + (size_t)j1 * 256u;
            int32_t ac0 = 0, ac1 = 0;
            for (int32_t c = 0; c < 256; c++) {
                int32_t ec = sh_err_c[c];
                ac0 += ec * (int32_t)woc0[c];
                ac1 += ec * (int32_t)woc1[c];
            }
            int32_t d_raw0 = v28_shr_trunc(ac0, 7);
            int32_t d_raw1 = v28_shr_trunc(ac1, 7);
            if (do_s2) {
                if (j0 >= s2_off) {
                    const int8_t *wow0 = Wwrd_i8 + (size_t)(j0 - s2_off) * (size_t)V_wrd + coff;
                    int32_t aw0 = 0;
                    for (int32_t m = 0; m < Mc; m++) aw0 += sh_err_w[m] * (int32_t)wow0[m];
                    d_raw0 += v28_shr_trunc(aw0, s2_cred_rsh);
                }
                if (j1 >= s2_off) {
                    const int8_t *wow1 = Wwrd_i8 + (size_t)(j1 - s2_off) * (size_t)V_wrd + coff;
                    int32_t aw1 = 0;
                    for (int32_t m = 0; m < Mc; m++) aw1 += sh_err_w[m] * (int32_t)wow1[m];
                    d_raw1 += v28_shr_trunc(aw1, s2_cred_rsh);
                }
            }
            int32_t dj0 = v28_binary_ste_gate(v28_clamp_i32(d_raw0, -1024, 1024), m1_0, h1_0, margin_h);
            int32_t dj1 = v28_binary_ste_gate(v28_clamp_i32(d_raw1, -1024, 1024), m1_1, h1_1, margin_h);

            if (dj0 != 0) {
                atomicAdd(&Ab1_u[j0], v28_shr_trunc(dj0 * (int32_t)eb1u_0, 6));
                atomicAdd(&Ab1_g[j0], v28_shr_trunc(dj0 * (int32_t)eb1g_0, 6));
            }
            if (dj1 != 0) {
                atomicAdd(&Ab1_u[j1], v28_shr_trunc(dj1 * (int32_t)eb1u_1, 6));
                atomicAdd(&Ab1_g[j1], v28_shr_trunc(dj1 * (int32_t)eb1g_1, 6));
            }
            if (dj0 != 0 || dj1 != 0) {
                int32_t n_seen = sh_n_seen;
                for (int32_t s = 0; s < n_seen; s++) {
                    int32_t f = sh_seen_list[s];
                    const int16_t *eu = e1_ui + (size_t)f * 256u;
                    const int16_t *eg = e1_gi + (size_t)f * 256u;
                    if (dj0 != 0) {
                        atomicAdd(&A1_ui[(size_t)f * 256u + j0], v28_shr_trunc(dj0 * (int32_t)eu[j0], 6));
                        atomicAdd(&A1_gi[(size_t)f * 256u + j0], v28_shr_trunc(dj0 * (int32_t)eg[j0], 6));
                    }
                    if (dj1 != 0) {
                        atomicAdd(&A1_ui[(size_t)f * 256u + j1], v28_shr_trunc(dj1 * (int32_t)eu[j1], 6));
                        atomicAdd(&A1_gi[(size_t)f * 256u + j1], v28_shr_trunc(dj1 * (int32_t)eg[j1], 6));
                    }
                }
                for (int32_t k = 0; k < 64; k++) {
                    int32_t src = base + k;
                    const int16_t *eu = e1_ur + (size_t)src * 64u;
                    const int16_t *eg = e1_gr + (size_t)src * 64u;
                    if (dj0 != 0) {
                        atomicAdd(&A1_ur[(size_t)src * 64u + lane], v28_shr_trunc(dj0 * (int32_t)eu[lane], 6));
                        atomicAdd(&A1_gr[(size_t)src * 64u + lane], v28_shr_trunc(dj0 * (int32_t)eg[lane], 6));
                    }
                    if (dj1 != 0) {
                        atomicAdd(&A1_ur[(size_t)src * 64u + 32 + lane], v28_shr_trunc(dj1 * (int32_t)eu[32 + lane], 6));
                        atomicAdd(&A1_gr[(size_t)src * 64u + 32 + lane], v28_shr_trunc(dj1 * (int32_t)eg[32 + lane], 6));
                    }
                }
            }
        }
        __syncthreads();
    }

    /* Clean O(chunk_len) trace zeroing for next mini-batch reuse */
    if (train_l1) {
        int32_t n_seen = sh_n_seen;
        for (int32_t s = 0; s < n_seen; s++) {
            int32_t f = sh_seen_list[s];
            e1_ui[(size_t)f * 256u + j0] = 0; e1_ui[(size_t)f * 256u + j1] = 0;
            e1_gi[(size_t)f * 256u + j0] = 0; e1_gi[(size_t)f * 256u + j1] = 0;
        }
        for (int32_t k = 0; k < 64; k++) {
            int32_t src = base + k;
            e1_ur[(size_t)src * 64u + lane] = 0; e1_ur[(size_t)src * 64u + 32 + lane] = 0;
            e1_gr[(size_t)src * 64u + lane] = 0; e1_gr[(size_t)src * 64u + 32 + lane] = 0;
        }
    }
}

/* -------------------------------------------------------------------------
 * 6. KERNEL 5: PURE-INTEGER GPU L1-ADAM (DENSE + SPARSE CLASS-TRIGGERED STAGE 2)
 * ------------------------------------------------------------------------- */
__global__ void v28_cuda_l1adam_i16_kernel(
    int64_t n, int16_t *W, int8_t *W_i8, int32_t *acc, int32_t *mom, int32_t *vrms,
    int32_t step_q6, int32_t eps, int32_t wd_shift, int32_t w_cap
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int32_t g = acc[i];
    acc[i] = 0;
    v28_l1adam_step_i16(&W[i], g, &mom[i], &vrms[i], step_q6, eps, wd_shift, w_cap);
    if (W_i8 != NULL) W_i8[i] = (int8_t)v28_q6_to_i8(W[i]);
}

__global__ void v28_cuda_l1adam_i32_kernel(
    int64_t n, int32_t *B, int32_t *B_eff, int32_t b_eff_rsh,
    int32_t *acc, int32_t *mom, int32_t *vrms,
    int32_t step_q6, int32_t eps, int32_t b_cap
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int32_t g = acc[i];
    acc[i] = 0;
    v28_l1adam_step_i32(&B[i], g, &mom[i], &vrms[i], step_q6, eps, b_cap);
    if (B_eff != NULL) B_eff[i] = v28_shr_trunc(B[i], b_eff_rsh);
}

/* Sparse Stage-2 update: skips unvisited classes (ZERO phantom decay!) */
__global__ void v28_cuda_l1adam_wrd_sparse_kernel(
    int32_t         V_wrd,
    int32_t         H_s2,
    const uint16_t *__restrict__ cls_off,
    uint32_t       *__restrict__ cls_vis,
    int16_t        *__restrict__ W_wrd,
    int8_t         *__restrict__ Wwrd_i8,
    int32_t        *__restrict__ A_wrd,
    int32_t        *__restrict__ M_wrd,
    int32_t        *__restrict__ V_wrd_rms,
    int32_t        *__restrict__ b_wrd,
    int32_t        *__restrict__ bw_eff,
    int32_t        *__restrict__ Ab_wrd,
    int32_t        *__restrict__ Mb_wrd,
    int32_t        *__restrict__ Vb_wrd_rms,
    int32_t         step_wrd,
    int32_t         wd_shift_wrd
) {
    /* 1 Block = 1 Class c in [0..255] */
    int32_t c = (int32_t)blockIdx.x;
    if (c >= 256 || cls_vis[c] == 0u) return;
    uint16_t coff = cls_off[c];
    int32_t  Mc = (int32_t)(cls_off[c + 1] - coff);
    if (Mc <= 1) { if (threadIdx.x == 0) cls_vis[c] = 0u; return; }

    int32_t tid = (int32_t)threadIdx.x;
    if (tid < Mc) {
        int32_t col = (int32_t)coff + tid;
        int32_t gb = Ab_wrd[col]; Ab_wrd[col] = 0;
        v28_l1adam_step_i32(&b_wrd[col], gb, &Mb_wrd[col], &Vb_wrd_rms[col], step_wrd, 96, 32768);
        bw_eff[col] = v28_shr_trunc(b_wrd[col], 5);
    }
    int32_t tot = H_s2 * Mc;
    for (int32_t i = tid; i < tot; i += (int32_t)blockDim.x) {
        int32_t k = i / Mc;
        int32_t m = i - k * Mc;
        size_t idx = (size_t)k * (size_t)V_wrd + (size_t)coff + (size_t)m;
        int32_t g = A_wrd[idx]; A_wrd[idx] = 0;
        v28_l1adam_step_i16(&W_wrd[idx], g, &M_wrd[idx], &V_wrd_rms[idx], step_wrd, 96, wd_shift_wrd, 8128);
        Wwrd_i8[idx] = (int8_t)v28_q6_to_i8(W_wrd[idx]);
    }
    __syncthreads();
    if (tid == 0) cls_vis[c] = 0u;
}

__global__ void v28_cuda_quantize_i16_to_i8_kernel(int64_t n, const int16_t *src, int8_t *dst) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (int8_t)v28_q6_to_i8(src[i]);
}

__global__ void v28_cuda_shift_bias_kernel(int32_t n, const int32_t *src, int32_t *dst, int32_t rsh) {
    int32_t i = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] = v28_shr_trunc(src[i], rsh);
}

__global__ void v28_cuda_clamp_i32_kernel(int32_t n, int32_t *arr, int32_t lo, int32_t hi) {
    int32_t i = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) arr[i] = v28_clamp_i32(arr[i], lo, hi);
}

__global__ void v28_cuda_clamp_arr_caps_kernel(int32_t n, int32_t *arr, const int32_t *caps) {
    int32_t i = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) arr[i] = v28_clamp_i32(arr[i], 0, caps[i]);
}

__global__ void v28_cuda_test_math_primitives_kernel(
    int32_t n, const int32_t *in_x, int32_t *out_tanh, int32_t *out_shr, int32_t *out_shr4, int8_t *out_q6
) {
    int32_t i = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    int32_t x = in_x[i];
    out_tanh[i] = v28_int_tanh_q8(x);
    out_shr[i]  = v28_shr_trunc(x, 3);
    out_shr4[i] = v28_shr4_round(x);
    out_q6[i]   = (int8_t)v28_q6_to_i8(v28_clamp_i16(x, -32767, 32767));
}

/* -------------------------------------------------------------------------
 * 7. EXTERN "C" HOST WRAPPERS (ZERO PyTorch ABI DEPENDENCY — CLEAN CTYPES!)
 * ------------------------------------------------------------------------- */
extern "C" {

int v28_cuda_device_info(int *out_sm_count, int *out_major, int *out_minor, uint64_t *out_vram_bytes) {
    int dev = 0;
    CUDA_CHK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CUDA_CHK(cudaGetDeviceProperties(&prop, dev));
    if (out_sm_count)   *out_sm_count   = prop.multiProcessorCount;
    if (out_major)      *out_major      = prop.major;
    if (out_minor)      *out_minor      = prop.minor;
    if (out_vram_bytes) *out_vram_bytes = (uint64_t)prop.totalGlobalMem;
    return 0;
}

int v28_cuda_compute_4head_attn(
    int32_t N, int32_t V,
    const uint16_t *h_ids, const uint8_t *h_tok_to_cls, const uint8_t *h_rare_tok,
    const uint64_t *h_sig_syn, const uint64_t *h_sig_doc, const uint64_t *h_q_next,
    const int32_t *h_attn_lut, int32_t attn_lut_len,
    uint16_t *h_out_atoks, uint8_t *h_out_awts, uint8_t *h_out_acnts, uint8_t *h_out_acls
) {
    uint16_t *d_ids = NULL, *d_atoks = NULL;
    uint8_t  *d_cls = NULL, *d_rare = NULL, *d_awts = NULL, *d_acnts = NULL, *d_acls = NULL;
    uint64_t *d_syn = NULL, *d_doc = NULL, *d_qn = NULL;
    int32_t  *d_lut = NULL;

    CUDA_CHK(cudaMalloc(&d_ids,   (size_t)N * sizeof(uint16_t)));
    CUDA_CHK(cudaMalloc(&d_cls,   (size_t)V * sizeof(uint8_t)));
    CUDA_CHK(cudaMalloc(&d_rare,  (size_t)V * sizeof(uint8_t)));
    CUDA_CHK(cudaMalloc(&d_syn,   (size_t)V * 2u * sizeof(uint64_t)));
    CUDA_CHK(cudaMalloc(&d_doc,   (size_t)V * 2u * sizeof(uint64_t)));
    CUDA_CHK(cudaMalloc(&d_qn,    (size_t)V * 2u * sizeof(uint64_t)));
    CUDA_CHK(cudaMalloc(&d_lut,   (size_t)attn_lut_len * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_atoks, (size_t)N * (V28_N_HEADS * V28_ATTN_K) * sizeof(uint16_t)));
    CUDA_CHK(cudaMalloc(&d_awts,  (size_t)N * (V28_N_HEADS * V28_ATTN_K) * sizeof(uint8_t)));
    CUDA_CHK(cudaMalloc(&d_acnts, (size_t)N * V28_N_HEADS * sizeof(uint8_t)));
    CUDA_CHK(cudaMalloc(&d_acls,  (size_t)N * sizeof(uint8_t)));

    CUDA_CHK(cudaMemcpy(d_ids,  h_ids,        (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_cls,  h_tok_to_cls, (size_t)V * sizeof(uint8_t),  cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_rare, h_rare_tok,   (size_t)V * sizeof(uint8_t),  cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_syn,  h_sig_syn,    (size_t)V * 2u * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_doc,  h_sig_doc,    (size_t)V * 2u * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_qn,   h_q_next,     (size_t)V * 2u * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_lut,  h_attn_lut,   (size_t)attn_lut_len * sizeof(int32_t), cudaMemcpyHostToDevice));

    int blk = 256, grd = (N + blk - 1) / blk;
    v28_cuda_4head_popcnt_attn_kernel<<<grd, blk>>>(
        N, d_ids, d_cls, d_rare, d_syn, d_doc, d_qn, d_lut, attn_lut_len, d_atoks, d_awts, d_acnts, d_acls
    );
    CUDA_CHK(cudaGetLastError());
    CUDA_CHK(cudaDeviceSynchronize());

    CUDA_CHK(cudaMemcpy(h_out_atoks, d_atoks, (size_t)N * (V28_N_HEADS * V28_ATTN_K) * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_out_awts,  d_awts,  (size_t)N * (V28_N_HEADS * V28_ATTN_K) * sizeof(uint8_t),  cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_out_acnts, d_acnts, (size_t)N * V28_N_HEADS * sizeof(uint8_t),                 cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_out_acls,  d_acls,  (size_t)N * sizeof(uint8_t),                               cudaMemcpyDeviceToHost));

    cudaFree(d_ids); cudaFree(d_cls); cudaFree(d_rare); cudaFree(d_syn); cudaFree(d_doc);
    cudaFree(d_qn);  cudaFree(d_lut); cudaFree(d_atoks); cudaFree(d_awts); cudaFree(d_acnts); cudaFree(d_acls);
    return 0;
}

/* Complete GPU Epoch of v27 Joint Stage-1 + Stage-2 Training (Bit-Exact Parity with CPU v27!) */
int v28_cuda_train_v27_joint_epoch(
    int32_t         N_toks,
    int32_t         n_chunks,
    const int32_t  *h_chunk_off,
    const int32_t  *h_chunk_order,
    const uint16_t *h_ids,
    const uint8_t  *h_tok_to_cls,
    const uint8_t  *h_tok_to_loc,
    const uint16_t *h_cls_off,
    const uint64_t *h_wrd_off,
    const int16_t  *h_base_cls,
    const int16_t  *h_base_wrd,
    const uint16_t *h_feat_table,
    int32_t         K_in,
    int32_t         N_in,
    int32_t         V_wrd,
    int32_t         H_s2,
    int32_t         train_l1,
    int32_t         in_u_sh,
    int32_t         in_g_rsh,
    int32_t         rec_u_sh,
    int32_t         rec_g_rsh,
    int32_t         out_cls_rsh,
    int32_t         out_wrd_rsh,
    int32_t         s2_cred_rsh,
    int32_t         batch_chunks,
    int32_t         step_cls,
    int32_t         step_wrd,
    int32_t         step_w,
    int32_t         step_g,
    int32_t         margin_h,
    int32_t         wd_shift,
    int32_t         wd_shift_wrd,
    const int32_t  *h_exp_lut,
    int32_t         lut_len,
    /* In/Out Host Weights & Optimizer States */
    int16_t *h_W1_u_in,  int16_t *h_W1_g_in,  int16_t *h_W1_u_rec, int16_t *h_W1_g_rec,
    int32_t *h_b1_u,     int32_t *h_b1_g,     int16_t *h_W_out_cls, int32_t *h_b_out_cls,
    int16_t *h_W_out_wrd, int32_t *h_b_out_wrd,
    int32_t *h_M1_u_in,  int32_t *h_M1_g_in,  int32_t *h_M1_u_rec, int32_t *h_M1_g_rec,
    int32_t *h_Mb1_u,    int32_t *h_Mb1_g,    int32_t *h_M_cls,    int32_t *h_Mb_cls,
    int32_t *h_M_wrd,    int32_t *h_Mb_wrd,
    int32_t *h_V1_u_in,  int32_t *h_V1_g_in,  int32_t *h_V1_u_rec, int32_t *h_V1_g_rec,
    int32_t *h_Vb1_u,    int32_t *h_Vb1_g,    int32_t *h_V_cls_rms, int32_t *h_Vb_cls_rms,
    int32_t *h_V_wrd_rms, int32_t *h_Vb_wrd_rms
) {
    const int32_t H1 = 256, Hg = 64, V_cls = 256;
    const int32_t has_s2 = (H_s2 > 0 && h_W_out_wrd != NULL && h_base_wrd != NULL);
    if (batch_chunks < 1) batch_chunks = 64;

    const size_t sz_in  = (size_t)N_in * (size_t)H1;
    const size_t sz_rec = (size_t)H1 * (size_t)Hg;
    const size_t sz_cls = (size_t)H1 * (size_t)V_cls;
    const size_t sz_wrd = has_s2 ? ((size_t)H_s2 * (size_t)V_wrd) : 1u;
    const size_t n_bw   = has_s2 ? (size_t)h_wrd_off[N_toks] : 1u;

    /* Allocate Device Buffers */
    int32_t  *d_coff = NULL, *d_cord = NULL, *d_lut = NULL;
    uint16_t *d_ids = NULL, *d_clsoff = NULL, *d_ft = NULL;
    uint8_t  *d_t2c = NULL, *d_t2l = NULL;
    uint64_t *d_woff = NULL;
    int16_t  *d_bcls = NULL, *d_bwrd = NULL;

    int16_t *d_W1ui = NULL, *d_W1gi = NULL, *d_W1ur = NULL, *d_W1gr = NULL, *d_Wcls = NULL, *d_Wwrd = NULL;
    int8_t  *d_W1ui8 = NULL, *d_W1gi8 = NULL, *d_W1ur8 = NULL, *d_W1gr8 = NULL, *d_Wcls8 = NULL, *d_Wwrd8 = NULL;
    int32_t *d_b1u = NULL, *d_b1g = NULL, *d_bcls_p = NULL, *d_bwrd_p = NULL;
    int32_t *d_b1ue = NULL, *d_b1ge = NULL, *d_bce = NULL, *d_bwe = NULL;

    int32_t *d_M1ui = NULL, *d_M1gi = NULL, *d_M1ur = NULL, *d_M1gr = NULL, *d_Mb1u = NULL, *d_Mb1g = NULL;
    int32_t *d_Mcls = NULL, *d_Mbcls = NULL, *d_Mwrd = NULL, *d_Mbwrd = NULL;
    int32_t *d_V1ui = NULL, *d_V1gi = NULL, *d_V1ur = NULL, *d_V1gr = NULL, *d_Vb1u = NULL, *d_Vb1g = NULL;
    int32_t *d_Vcls = NULL, *d_Vbcls = NULL, *d_Vwrd = NULL, *d_Vbwrd = NULL;

    int32_t *d_A1ui = NULL, *d_A1gi = NULL, *d_A1ur = NULL, *d_A1gr = NULL, *d_Ab1u = NULL, *d_Ab1g = NULL;
    int32_t *d_Acls = NULL, *d_Abcls = NULL, *d_Awrd = NULL, *d_Abwrd = NULL;
    uint32_t *d_cvis = NULL;
    int16_t *d_sc_e1ui = NULL, *d_sc_e1gi = NULL, *d_sc_e1ur = NULL, *d_sc_e1gr = NULL;

    CUDA_CHK(cudaMalloc(&d_coff,   (size_t)(n_chunks + 1) * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_cord,   (size_t)n_chunks * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_ids,    (size_t)N_toks * sizeof(uint16_t)));
    CUDA_CHK(cudaMalloc(&d_t2c,    (size_t)V_wrd * sizeof(uint8_t)));
    CUDA_CHK(cudaMalloc(&d_t2l,    (size_t)V_wrd * sizeof(uint8_t)));
    CUDA_CHK(cudaMalloc(&d_clsoff, (size_t)(V_cls + 1) * sizeof(uint16_t)));
    CUDA_CHK(cudaMalloc(&d_woff,   (size_t)(N_toks + 1) * sizeof(uint64_t)));
    CUDA_CHK(cudaMalloc(&d_bcls,   (size_t)N_toks * 256u * sizeof(int16_t)));
    CUDA_CHK(cudaMalloc(&d_bwrd,   n_bw * sizeof(int16_t)));
    CUDA_CHK(cudaMalloc(&d_ft,     (size_t)V_wrd * (size_t)K_in * sizeof(uint16_t)));
    CUDA_CHK(cudaMalloc(&d_lut,    (size_t)lut_len * sizeof(int32_t)));

    CUDA_CHK(cudaMalloc(&d_W1ui,  sz_in  * sizeof(int16_t))); CUDA_CHK(cudaMalloc(&d_W1ui8,  sz_in));
    CUDA_CHK(cudaMalloc(&d_W1gi,  sz_in  * sizeof(int16_t))); CUDA_CHK(cudaMalloc(&d_W1gi8,  sz_in));
    CUDA_CHK(cudaMalloc(&d_W1ur,  sz_rec * sizeof(int16_t))); CUDA_CHK(cudaMalloc(&d_W1ur8,  sz_rec));
    CUDA_CHK(cudaMalloc(&d_W1gr,  sz_rec * sizeof(int16_t))); CUDA_CHK(cudaMalloc(&d_W1gr8,  sz_rec));
    CUDA_CHK(cudaMalloc(&d_Wcls,  sz_cls * sizeof(int16_t))); CUDA_CHK(cudaMalloc(&d_Wcls8,  sz_cls));
    CUDA_CHK(cudaMalloc(&d_Wwrd,  sz_wrd * sizeof(int16_t))); CUDA_CHK(cudaMalloc(&d_Wwrd8,  sz_wrd));

    CUDA_CHK(cudaMalloc(&d_b1u,    (size_t)H1 * sizeof(int32_t)));    CUDA_CHK(cudaMalloc(&d_b1ue, (size_t)H1 * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_b1g,    (size_t)H1 * sizeof(int32_t)));    CUDA_CHK(cudaMalloc(&d_b1ge, (size_t)H1 * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_bcls_p, (size_t)V_cls * sizeof(int32_t))); CUDA_CHK(cudaMalloc(&d_bce,  (size_t)V_cls * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_bwrd_p, (size_t)(has_s2 ? V_wrd : 1) * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_bwe,    (size_t)(has_s2 ? V_wrd : 1) * sizeof(int32_t)));

    CUDA_CHK(cudaMalloc(&d_M1ui,  sz_in  * sizeof(int32_t))); CUDA_CHK(cudaMalloc(&d_V1ui,  sz_in  * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_M1gi,  sz_in  * sizeof(int32_t))); CUDA_CHK(cudaMalloc(&d_V1gi,  sz_in  * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_M1ur,  sz_rec * sizeof(int32_t))); CUDA_CHK(cudaMalloc(&d_V1ur,  sz_rec * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_M1gr,  sz_rec * sizeof(int32_t))); CUDA_CHK(cudaMalloc(&d_V1gr,  sz_rec * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_Mb1u,  (size_t)H1 * sizeof(int32_t))); CUDA_CHK(cudaMalloc(&d_Vb1u, (size_t)H1 * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_Mb1g,  (size_t)H1 * sizeof(int32_t))); CUDA_CHK(cudaMalloc(&d_Vb1g, (size_t)H1 * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_Mcls,  sz_cls * sizeof(int32_t))); CUDA_CHK(cudaMalloc(&d_Vcls,  sz_cls * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_Mbcls, (size_t)V_cls * sizeof(int32_t))); CUDA_CHK(cudaMalloc(&d_Vbcls, (size_t)V_cls * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_Mwrd,  sz_wrd * sizeof(int32_t))); CUDA_CHK(cudaMalloc(&d_Vwrd,  sz_wrd * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_Mbwrd, (size_t)(has_s2 ? V_wrd : 1) * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_Vbwrd, (size_t)(has_s2 ? V_wrd : 1) * sizeof(int32_t)));

    CUDA_CHK(cudaMalloc(&d_A1ui,  sz_in  * sizeof(int32_t))); CUDA_CHK(cudaMemset(d_A1ui,  0, sz_in  * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_A1gi,  sz_in  * sizeof(int32_t))); CUDA_CHK(cudaMemset(d_A1gi,  0, sz_in  * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_A1ur,  sz_rec * sizeof(int32_t))); CUDA_CHK(cudaMemset(d_A1ur,  0, sz_rec * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_A1gr,  sz_rec * sizeof(int32_t))); CUDA_CHK(cudaMemset(d_A1gr,  0, sz_rec * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_Ab1u,  (size_t)H1 * sizeof(int32_t))); CUDA_CHK(cudaMemset(d_Ab1u, 0, (size_t)H1 * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_Ab1g,  (size_t)H1 * sizeof(int32_t))); CUDA_CHK(cudaMemset(d_Ab1g, 0, (size_t)H1 * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_Acls,  sz_cls * sizeof(int32_t))); CUDA_CHK(cudaMemset(d_Acls,  0, sz_cls * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_Abcls, (size_t)V_cls * sizeof(int32_t))); CUDA_CHK(cudaMemset(d_Abcls, 0, (size_t)V_cls * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_Awrd,  sz_wrd * sizeof(int32_t))); CUDA_CHK(cudaMemset(d_Awrd,  0, sz_wrd * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_Abwrd, (size_t)(has_s2 ? V_wrd : 1) * sizeof(int32_t)));
    CUDA_CHK(cudaMemset(d_Abwrd,  0, (size_t)(has_s2 ? V_wrd : 1) * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_cvis,  256u * sizeof(uint32_t))); CUDA_CHK(cudaMemset(d_cvis, 0, 256u * sizeof(uint32_t)));

    CUDA_CHK(cudaMalloc(&d_sc_e1ui, (size_t)batch_chunks * sz_in  * sizeof(int16_t)));
    CUDA_CHK(cudaMalloc(&d_sc_e1gi, (size_t)batch_chunks * sz_in  * sizeof(int16_t)));
    CUDA_CHK(cudaMalloc(&d_sc_e1ur, (size_t)batch_chunks * sz_rec * sizeof(int16_t)));
    CUDA_CHK(cudaMalloc(&d_sc_e1gr, (size_t)batch_chunks * sz_rec * sizeof(int16_t)));
    CUDA_CHK(cudaMemset(d_sc_e1ui, 0, (size_t)batch_chunks * sz_in  * sizeof(int16_t)));
    CUDA_CHK(cudaMemset(d_sc_e1gi, 0, (size_t)batch_chunks * sz_in  * sizeof(int16_t)));
    CUDA_CHK(cudaMemset(d_sc_e1ur, 0, (size_t)batch_chunks * sz_rec * sizeof(int16_t)));
    CUDA_CHK(cudaMemset(d_sc_e1gr, 0, (size_t)batch_chunks * sz_rec * sizeof(int16_t)));

    /* Copy Inputs & Initial Weights/Optimizer to GPU */
    CUDA_CHK(cudaMemcpy(d_coff,   h_chunk_off,   (size_t)(n_chunks + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_cord,   h_chunk_order, (size_t)n_chunks * sizeof(int32_t),       cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_ids,    h_ids,         (size_t)N_toks * sizeof(uint16_t),        cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_t2c,    h_tok_to_cls,  (size_t)V_wrd * sizeof(uint8_t),          cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_t2l,    h_tok_to_loc,  (size_t)V_wrd * sizeof(uint8_t),          cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_clsoff, h_cls_off,     (size_t)(V_cls + 1) * sizeof(uint16_t),   cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_woff,   h_wrd_off,     (size_t)(N_toks + 1) * sizeof(uint64_t),  cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_bcls,   h_base_cls,    (size_t)N_toks * 256u * sizeof(int16_t),  cudaMemcpyHostToDevice));
    if (has_s2) CUDA_CHK(cudaMemcpy(d_bwrd, h_base_wrd, n_bw * sizeof(int16_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_ft,     h_feat_table,  (size_t)V_wrd * (size_t)K_in * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_lut,    h_exp_lut,     (size_t)lut_len * sizeof(int32_t),        cudaMemcpyHostToDevice));

    CUDA_CHK(cudaMemcpy(d_W1ui, h_W1_u_in,  sz_in  * sizeof(int16_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_W1gi, h_W1_g_in,  sz_in  * sizeof(int16_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_W1ur, h_W1_u_rec, sz_rec * sizeof(int16_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_W1gr, h_W1_g_rec, sz_rec * sizeof(int16_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_Wcls, h_W_out_cls, sz_cls * sizeof(int16_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_b1u,  h_b1_u,     (size_t)H1 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_b1g,  h_b1_g,     (size_t)H1 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_bcls_p, h_b_out_cls, (size_t)V_cls * sizeof(int32_t), cudaMemcpyHostToDevice));

    CUDA_CHK(cudaMemcpy(d_M1ui, h_M1_u_in,  sz_in  * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_V1ui, h_V1_u_in,  sz_in  * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_M1gi, h_M1_g_in,  sz_in  * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_V1gi, h_V1_g_in,  sz_in  * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_M1ur, h_M1_u_rec, sz_rec * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_V1ur, h_V1_u_rec, sz_rec * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_M1gr, h_M1_g_rec, sz_rec * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_V1gr, h_V1_g_rec, sz_rec * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_Mb1u, h_Mb1_u,    (size_t)H1 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_Vb1u, h_Vb1_u,    (size_t)H1 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_Mb1g, h_Mb1_g,    (size_t)H1 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_Vb1g, h_Vb1_g,    (size_t)H1 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_Mcls, h_M_cls,    sz_cls * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_Vcls, h_V_cls_rms, sz_cls * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_Mbcls, h_Mb_cls,  (size_t)V_cls * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_Vbcls, h_Vb_cls_rms, (size_t)V_cls * sizeof(int32_t), cudaMemcpyHostToDevice));

    if (has_s2) {
        CUDA_CHK(cudaMemcpy(d_Wwrd,   h_W_out_wrd, sz_wrd * sizeof(int16_t), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_bwrd_p, h_b_out_wrd, (size_t)V_wrd * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_Mwrd,   h_M_wrd,     sz_wrd * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_Vwrd,   h_V_wrd_rms, sz_wrd * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_Mbwrd,  h_Mb_wrd,    (size_t)V_wrd * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_Vbwrd,  h_Vb_wrd_rms, (size_t)V_wrd * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    /* Initial int8 shadow quantization & shifted bias cache */
    v28_cuda_quantize_i16_to_i8_kernel<<<(int)((sz_in  + 255) / 256), 256>>>((int64_t)sz_in,  d_W1ui, d_W1ui8);
    v28_cuda_quantize_i16_to_i8_kernel<<<(int)((sz_in  + 255) / 256), 256>>>((int64_t)sz_in,  d_W1gi, d_W1gi8);
    v28_cuda_quantize_i16_to_i8_kernel<<<(int)((sz_rec + 255) / 256), 256>>>((int64_t)sz_rec, d_W1ur, d_W1ur8);
    v28_cuda_quantize_i16_to_i8_kernel<<<(int)((sz_rec + 255) / 256), 256>>>((int64_t)sz_rec, d_W1gr, d_W1gr8);
    v28_cuda_quantize_i16_to_i8_kernel<<<(int)((sz_cls + 255) / 256), 256>>>((int64_t)sz_cls, d_Wcls, d_Wcls8);
    v28_cuda_shift_bias_kernel<<<1, 256>>>(H1, d_b1u, d_b1ue, 5);
    v28_cuda_shift_bias_kernel<<<1, 256>>>(H1, d_b1g, d_b1ge, 6);
    v28_cuda_shift_bias_kernel<<<1, 256>>>(V_cls, d_bcls_p, d_bce, 5);
    if (has_s2) {
        v28_cuda_quantize_i16_to_i8_kernel<<<(int)((sz_wrd + 255) / 256), 256>>>((int64_t)sz_wrd, d_Wwrd, d_Wwrd8);
        v28_cuda_shift_bias_kernel<<<(V_wrd + 255) / 256, 256>>>(V_wrd, d_bwrd_p, d_bwe, 5);
    }

    /* Main Mini-Batch Loop */
    for (int32_t b0 = 0; b0 < n_chunks; b0 += batch_chunks) {
        int32_t nb = n_chunks - b0;
        if (nb > batch_chunks) nb = batch_chunks;

        v28_cuda_v27_doc_batch_kernel<<<nb, 128>>>(
            b0, nb, d_coff, d_cord, d_ids, d_t2c, d_t2l, d_clsoff, d_woff, d_bcls,
            has_s2 ? d_bwrd : NULL, d_ft, K_in, N_in, V_wrd, H_s2, train_l1,
            in_u_sh, in_g_rsh, rec_u_sh, rec_g_rsh, out_cls_rsh, out_wrd_rsh, s2_cred_rsh, margin_h,
            d_lut, lut_len, d_W1ui8, d_W1gi8, d_W1ur8, d_W1gr8, d_b1ue, d_b1ge,
            d_Wcls8, d_bce, has_s2 ? d_Wwrd8 : NULL, has_s2 ? d_bwe : NULL,
            d_sc_e1ui, d_sc_e1gi, d_sc_e1ur, d_sc_e1gr,
            d_A1ui, d_A1gi, d_A1ur, d_A1gr, d_Ab1u, d_Ab1g, d_Acls, d_Abcls, d_Awrd, d_Abwrd, d_cvis
        );

        /* Pure-integer L1-Adam updates + fused int8 shadow refresh */
        v28_cuda_l1adam_i16_kernel<<<(int)((sz_cls + 255) / 256), 256>>>((int64_t)sz_cls, d_Wcls, d_Wcls8, d_Acls, d_Mcls, d_Vcls, step_cls, 64, wd_shift, 8128);
        v28_cuda_l1adam_i32_kernel<<<1, 256>>>((int64_t)V_cls, d_bcls_p, d_bce, 5, d_Abcls, d_Mbcls, d_Vbcls, step_cls, 64, 32768);
        if (train_l1) {
            v28_cuda_l1adam_i16_kernel<<<(int)((sz_in  + 255) / 256), 256>>>((int64_t)sz_in,  d_W1ui, d_W1ui8, d_A1ui, d_M1ui, d_V1ui, step_w, 8, wd_shift, 8128);
            v28_cuda_l1adam_i16_kernel<<<(int)((sz_rec + 255) / 256), 256>>>((int64_t)sz_rec, d_W1ur, d_W1ur8, d_A1ur, d_M1ur, d_V1ur, step_w, 8, wd_shift, 8128);
            v28_cuda_l1adam_i32_kernel<<<1, 256>>>((int64_t)H1, d_b1u, d_b1ue, 5, d_Ab1u, d_Mb1u, d_Vb1u, step_w >> 1, 8, 16384);
            v28_cuda_l1adam_i16_kernel<<<(int)((sz_in  + 255) / 256), 256>>>((int64_t)sz_in,  d_W1gi, d_W1gi8, d_A1gi, d_M1gi, d_V1gi, step_g, 8, wd_shift, 8128);
            v28_cuda_l1adam_i16_kernel<<<(int)((sz_rec + 255) / 256), 256>>>((int64_t)sz_rec, d_W1gr, d_W1gr8, d_A1gr, d_M1gr, d_V1gr, step_g, 8, wd_shift, 8128);
            v28_cuda_l1adam_i32_kernel<<<1, 256>>>((int64_t)H1, d_b1g, d_b1ge, 6, d_Ab1g, d_Mb1g, d_Vb1g, step_g, 8, 8192);
        }
        if (has_s2) {
            v28_cuda_l1adam_wrd_sparse_kernel<<<256, 128>>>(
                V_wrd, H_s2, d_clsoff, d_cvis, d_Wwrd, d_Wwrd8, d_Awrd, d_Mwrd, d_Vwrd,
                d_bwrd_p, d_bwe, d_Abwrd, d_Mbwrd, d_Vbwrd, step_wrd, wd_shift_wrd
            );
        }
    }
    CUDA_CHK(cudaGetLastError());
    CUDA_CHK(cudaDeviceSynchronize());

    /* Copy Updated Weights & Optimizer States Back to Host */
    CUDA_CHK(cudaMemcpy(h_W1_u_in,  d_W1ui, sz_in  * sizeof(int16_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_W1_g_in,  d_W1gi, sz_in  * sizeof(int16_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_W1_u_rec, d_W1ur, sz_rec * sizeof(int16_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_W1_g_rec, d_W1gr, sz_rec * sizeof(int16_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_W_out_cls, d_Wcls, sz_cls * sizeof(int16_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_b1_u,     d_b1u,  (size_t)H1 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_b1_g,     d_b1g,  (size_t)H1 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_b_out_cls, d_bcls_p, (size_t)V_cls * sizeof(int32_t), cudaMemcpyDeviceToHost));

    CUDA_CHK(cudaMemcpy(h_M1_u_in,  d_M1ui, sz_in  * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_V1_u_in,  d_V1ui, sz_in  * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_M1_g_in,  d_M1gi, sz_in  * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_V1_g_in,  d_V1gi, sz_in  * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_M1_u_rec, d_M1ur, sz_rec * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_V1_u_rec, d_V1ur, sz_rec * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_M1_g_rec, d_M1gr, sz_rec * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_V1_g_rec, d_V1gr, sz_rec * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_Mb1_u,    d_Mb1u, (size_t)H1 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_Vb1_u,    d_Vb1u, (size_t)H1 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_Mb1_g,    d_Mb1g, (size_t)H1 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_Vb1_g,    d_Vb1g, (size_t)H1 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_M_cls,    d_Mcls, sz_cls * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_V_cls_rms, d_Vcls, sz_cls * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_Mb_cls,   d_Mbcls, (size_t)V_cls * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_Vb_cls_rms, d_Vbcls, (size_t)V_cls * sizeof(int32_t), cudaMemcpyDeviceToHost));

    if (has_s2) {
        CUDA_CHK(cudaMemcpy(h_W_out_wrd, d_Wwrd, sz_wrd * sizeof(int16_t), cudaMemcpyDeviceToHost));
        CUDA_CHK(cudaMemcpy(h_b_out_wrd, d_bwrd_p, (size_t)V_wrd * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHK(cudaMemcpy(h_M_wrd,     d_Mwrd, sz_wrd * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHK(cudaMemcpy(h_V_wrd_rms, d_Vwrd, sz_wrd * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHK(cudaMemcpy(h_Mb_wrd,    d_Mbwrd, (size_t)V_wrd * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHK(cudaMemcpy(h_Vb_wrd_rms, d_Vbwrd, (size_t)V_wrd * sizeof(int32_t), cudaMemcpyDeviceToHost));
    }

    cudaFree(d_coff); cudaFree(d_cord); cudaFree(d_ids); cudaFree(d_t2c); cudaFree(d_t2l);
    cudaFree(d_clsoff); cudaFree(d_woff); cudaFree(d_bcls); cudaFree(d_bwrd); cudaFree(d_ft); cudaFree(d_lut);
    cudaFree(d_W1ui); cudaFree(d_W1ui8); cudaFree(d_W1gi); cudaFree(d_W1gi8);
    cudaFree(d_W1ur); cudaFree(d_W1ur8); cudaFree(d_W1gr); cudaFree(d_W1gr8);
    cudaFree(d_Wcls); cudaFree(d_Wcls8); cudaFree(d_Wwrd); cudaFree(d_Wwrd8);
    cudaFree(d_b1u); cudaFree(d_b1ue); cudaFree(d_b1g); cudaFree(d_b1ge);
    cudaFree(d_bcls_p); cudaFree(d_bce); cudaFree(d_bwrd_p); cudaFree(d_bwe);
    cudaFree(d_M1ui); cudaFree(d_V1ui); cudaFree(d_M1gi); cudaFree(d_V1gi);
    cudaFree(d_M1ur); cudaFree(d_V1ur); cudaFree(d_M1gr); cudaFree(d_V1gr);
    cudaFree(d_Mb1u); cudaFree(d_Vb1u); cudaFree(d_Mb1g); cudaFree(d_Vb1g);
    cudaFree(d_Mcls); cudaFree(d_Vcls); cudaFree(d_Mbcls); cudaFree(d_Vbcls);
    cudaFree(d_Mwrd); cudaFree(d_Vwrd); cudaFree(d_Mbwrd); cudaFree(d_Vbwrd);
    cudaFree(d_A1ui); cudaFree(d_A1gi); cudaFree(d_A1ur); cudaFree(d_A1gr);
    cudaFree(d_Ab1u); cudaFree(d_Ab1g); cudaFree(d_Acls); cudaFree(d_Abcls);
    cudaFree(d_Awrd); cudaFree(d_Abwrd); cudaFree(d_cvis);
    cudaFree(d_sc_e1ui); cudaFree(d_sc_e1gi); cudaFree(d_sc_e1ur); cudaFree(d_sc_e1gr);
    return 0;
}

/* Bit-exact GPU math primitive parity test (mirrors v28_test_math_primitives_c) */
int v28_cuda_test_math_primitives(
    int32_t n, const int32_t *h_x, int32_t *h_tanh, int32_t *h_shr, int32_t *h_shr4, int8_t *h_q6
) {
    int32_t *d_x = NULL, *d_t = NULL, *d_s = NULL, *d_s4 = NULL;
    int8_t  *d_q6 = NULL;
    CUDA_CHK(cudaMalloc(&d_x,  (size_t)n * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_t,  (size_t)n * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_s,  (size_t)n * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_s4, (size_t)n * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_q6, (size_t)n * sizeof(int8_t)));
    CUDA_CHK(cudaMemcpy(d_x, h_x, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice));
    int blk = 256, grd = (n + blk - 1) / blk;
    v28_cuda_test_math_primitives_kernel<<<grd, blk>>>(n, d_x, d_t, d_s, d_s4, d_q6);
    CUDA_CHK(cudaGetLastError());
    CUDA_CHK(cudaDeviceSynchronize());
    CUDA_CHK(cudaMemcpy(h_tanh, d_t,  (size_t)n * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_shr,  d_s,  (size_t)n * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_shr4, d_s4, (size_t)n * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_q6,   d_q6, (size_t)n * sizeof(int8_t),  cudaMemcpyDeviceToHost));
    cudaFree(d_x); cudaFree(d_t); cudaFree(d_s); cudaFree(d_s4); cudaFree(d_q6);
    return 0;
}

/* Complete GPU Shard Epoch of v20 Pass-1 Warp-Per-Token Pure-Integer Boltzmann Trainer */
int v28_cuda_v20_pass1_epoch(
    int32_t         N_toks,
    int32_t         N_perm,
    int32_t         V,
    int32_t         n_C_cls,
    int32_t         n_C_wrd,
    int64_t         n_W_wrd_elems,
    int32_t         n_st,
    int32_t         K_cls_max,
    int32_t         K_wrd_max,
    int32_t         E_max,
    const uint32_t *h_perm,
    const uint16_t *h_ids,
    const uint8_t  *h_mh_bits,
    const uint8_t  *h_tok_to_cls,
    const uint8_t  *h_tok_to_loc,
    const uint16_t *h_cls_off,
    const uint32_t *h_cls_cids,
    const uint8_t  *h_cls_ccnt,
    const uint32_t *h_wrd_cids,
    const uint8_t  *h_wrd_ccnt,
    const uint64_t *h_wrd_row_off,
    const uint8_t  *h_st_bits,
    const uint8_t  *h_st_cnt,
    const uint16_t *h_e_tok,
    const uint8_t  *h_e_ch,
    const uint8_t  *h_e_cnt,
    const int32_t  *h_exp_lut,
    int32_t         lut_len,
    int16_t        *h_W_cls,
    int16_t        *h_W_mh1,
    int16_t        *h_W_cls_st,
    int32_t        *h_bias_cls,
    int32_t        *h_w_echo_cls,
    const int32_t  *h_echo_cls_cap,
    int16_t        *h_W_wrd,
    int16_t        *h_W_mh2,
    int16_t        *h_W_wrd_st,
    int32_t        *h_bias_wrd,
    int32_t        *h_w_echo_wrd,
    const int32_t  *h_echo_wrd_cap,
    int32_t         step_cls,
    int32_t         step_wrd,
    int32_t         step_mh,
    int32_t         step_st,
    int32_t         w_clamp,
    uint64_t        seed
) {
    uint32_t *d_perm = NULL, *d_ccids = NULL, *d_wcids = NULL;
    uint16_t *d_ids = NULL, *d_clsoff = NULL, *d_etok = NULL;
    uint8_t  *d_mh = NULL, *d_t2c = NULL, *d_t2l = NULL, *d_ccnt = NULL, *d_wcnt = NULL;
    uint8_t  *d_stb = NULL, *d_stc = NULL, *d_ech = NULL, *d_ecnt = NULL;
    uint64_t *d_wroff = NULL;
    int32_t  *d_lut = NULL, *d_bcls = NULL, *d_bwrd = NULL;
    int32_t  *d_ec = NULL, *d_eccap = NULL, *d_ew = NULL, *d_ewcap = NULL;
    int16_t  *d_Wcls = NULL, *d_Wmh1 = NULL, *d_Wcs = NULL, *d_Wwrd = NULL, *d_Wmh2 = NULL, *d_Wws = NULL;

    size_t sz_Wcls = (size_t)n_C_cls * 256u;
    size_t sz_Wmh1 = 640u * 256u;
    size_t sz_Wcs  = (size_t)n_st * 256u;
    size_t sz_Wwrd = (size_t)(n_W_wrd_elems > 0 ? n_W_wrd_elems : 1);
    size_t sz_Wmh2 = 640u * (size_t)V;
    size_t sz_Wws  = (size_t)n_st * (size_t)V;

    CUDA_CHK(cudaMalloc(&d_perm,   (size_t)N_perm * sizeof(uint32_t)));
    CUDA_CHK(cudaMalloc(&d_ids,    (size_t)N_toks * sizeof(uint16_t)));
    CUDA_CHK(cudaMalloc(&d_mh,     (size_t)V * 8u * sizeof(uint8_t)));
    CUDA_CHK(cudaMalloc(&d_t2c,    (size_t)V * sizeof(uint8_t)));
    CUDA_CHK(cudaMalloc(&d_t2l,    (size_t)V * sizeof(uint8_t)));
    CUDA_CHK(cudaMalloc(&d_clsoff, 257u * sizeof(uint16_t)));
    CUDA_CHK(cudaMalloc(&d_ccids,  (size_t)N_toks * (size_t)K_cls_max * sizeof(uint32_t)));
    CUDA_CHK(cudaMalloc(&d_ccnt,   (size_t)N_toks * sizeof(uint8_t)));
    CUDA_CHK(cudaMalloc(&d_wcids,  (size_t)N_toks * (size_t)K_wrd_max * sizeof(uint32_t)));
    CUDA_CHK(cudaMalloc(&d_wcnt,   (size_t)N_toks * sizeof(uint8_t)));
    CUDA_CHK(cudaMalloc(&d_wroff,  (size_t)(n_C_wrd + 1) * sizeof(uint64_t)));
    CUDA_CHK(cudaMalloc(&d_stb,    (size_t)N_toks * 12u * sizeof(uint8_t)));
    CUDA_CHK(cudaMalloc(&d_stc,    (size_t)N_toks * sizeof(uint8_t)));
    CUDA_CHK(cudaMalloc(&d_etok,   (size_t)N_toks * (size_t)E_max * sizeof(uint16_t)));
    CUDA_CHK(cudaMalloc(&d_ech,    (size_t)N_toks * (size_t)E_max * sizeof(uint8_t)));
    CUDA_CHK(cudaMalloc(&d_ecnt,   (size_t)N_toks * sizeof(uint8_t)));
    CUDA_CHK(cudaMalloc(&d_lut,    (size_t)lut_len * sizeof(int32_t)));

    CUDA_CHK(cudaMalloc(&d_Wcls,   sz_Wcls * sizeof(int16_t)));
    CUDA_CHK(cudaMalloc(&d_Wmh1,   sz_Wmh1 * sizeof(int16_t)));
    CUDA_CHK(cudaMalloc(&d_Wcs,    sz_Wcs  * sizeof(int16_t)));
    CUDA_CHK(cudaMalloc(&d_bcls,   256u * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_ec,     5u * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_eccap,  5u * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_Wwrd,   sz_Wwrd * sizeof(int16_t)));
    CUDA_CHK(cudaMalloc(&d_Wmh2,   sz_Wmh2 * sizeof(int16_t)));
    CUDA_CHK(cudaMalloc(&d_Wws,    sz_Wws  * sizeof(int16_t)));
    CUDA_CHK(cudaMalloc(&d_bwrd,   (size_t)V * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_ew,     5u * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_ewcap,  5u * sizeof(int32_t)));

    CUDA_CHK(cudaMemcpy(d_perm,   h_perm,        (size_t)N_perm * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_ids,    h_ids,         (size_t)N_toks * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_mh,     h_mh_bits,     (size_t)V * 8u * sizeof(uint8_t),  cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_t2c,    h_tok_to_cls,  (size_t)V * sizeof(uint8_t),       cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_t2l,    h_tok_to_loc,  (size_t)V * sizeof(uint8_t),       cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_clsoff, h_cls_off,     257u * sizeof(uint16_t),           cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_ccids,  h_cls_cids,    (size_t)N_toks * (size_t)K_cls_max * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_ccnt,   h_cls_ccnt,    (size_t)N_toks * sizeof(uint8_t),  cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_wcids,  h_wrd_cids,    (size_t)N_toks * (size_t)K_wrd_max * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_wcnt,   h_wrd_ccnt,    (size_t)N_toks * sizeof(uint8_t),  cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_wroff,  h_wrd_row_off, (size_t)(n_C_wrd + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_stb,    h_st_bits,     (size_t)N_toks * 12u * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_stc,    h_st_cnt,      (size_t)N_toks * sizeof(uint8_t),  cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_etok,   h_e_tok,       (size_t)N_toks * (size_t)E_max * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_ech,    h_e_ch,        (size_t)N_toks * (size_t)E_max * sizeof(uint8_t),  cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_ecnt,   h_e_cnt,       (size_t)N_toks * sizeof(uint8_t),  cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_lut,    h_exp_lut,     (size_t)lut_len * sizeof(int32_t), cudaMemcpyHostToDevice));

    CUDA_CHK(cudaMemcpy(d_Wcls,  h_W_cls,        sz_Wcls * sizeof(int16_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_Wmh1,  h_W_mh1,        sz_Wmh1 * sizeof(int16_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_Wcs,   h_W_cls_st,     sz_Wcs  * sizeof(int16_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_bcls,  h_bias_cls,     256u * sizeof(int32_t),    cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_ec,    h_w_echo_cls,   5u * sizeof(int32_t),      cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_eccap, h_echo_cls_cap, 5u * sizeof(int32_t),      cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_Wwrd,  h_W_wrd,        sz_Wwrd * sizeof(int16_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_Wmh2,  h_W_mh2,        sz_Wmh2 * sizeof(int16_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_Wws,   h_W_wrd_st,     sz_Wws  * sizeof(int16_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_bwrd,  h_bias_wrd,     (size_t)V * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_ew,    h_w_echo_wrd,   5u * sizeof(int32_t),      cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_ewcap, h_echo_wrd_cap, 5u * sizeof(int32_t),      cudaMemcpyHostToDevice));

    /* Launch in 65536-token waves so biases & echo weights stay strictly bounded */
    const int32_t WAVE = 65536;
    for (int32_t p0 = 0; p0 < N_perm; p0 += WAVE) {
        int32_t nb = N_perm - p0;
        if (nb > WAVE) nb = WAVE;
        int grd = (nb + 3) / 4;  /* 4 warps = 128 threads per block */
        v28_cuda_v20_pass1_train_kernel<<<grd, 128>>>(
            nb, V, n_C_cls, K_cls_max, K_wrd_max, E_max,
            d_perm + p0, d_ids, d_mh, d_t2c, d_t2l, d_clsoff,
            d_ccids, d_ccnt, d_wcids, d_wcnt, d_wroff,
            d_stb, d_stc, d_etok, d_ech, d_ecnt, d_lut, lut_len,
            d_Wcls, d_Wmh1, d_Wcs, d_bcls, d_ec, d_eccap,
            d_Wwrd, d_Wmh2, d_Wws, d_bwrd, d_ew, d_ewcap,
            step_cls, step_wrd, step_mh, step_st, w_clamp,
            seed ^ ((uint64_t)p0 * 0x9e3779b97f4a7c15ULL)
        );
        v28_cuda_clamp_i32_kernel<<<1, 256>>>(256, d_bcls, -1024, 1024);
        v28_cuda_clamp_i32_kernel<<<(V + 255) / 256, 256>>>(V, d_bwrd, -1024, 1024);
        v28_cuda_clamp_arr_caps_kernel<<<1, 32>>>(5, d_ec, d_eccap);
        v28_cuda_clamp_arr_caps_kernel<<<1, 32>>>(5, d_ew, d_ewcap);
    }
    CUDA_CHK(cudaGetLastError());
    CUDA_CHK(cudaDeviceSynchronize());

    CUDA_CHK(cudaMemcpy(h_W_cls,      d_Wcls, sz_Wcls * sizeof(int16_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_W_mh1,      d_Wmh1, sz_Wmh1 * sizeof(int16_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_W_cls_st,   d_Wcs,  sz_Wcs  * sizeof(int16_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_bias_cls,   d_bcls, 256u * sizeof(int32_t),    cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_w_echo_cls, d_ec,   5u * sizeof(int32_t),      cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_W_wrd,      d_Wwrd, sz_Wwrd * sizeof(int16_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_W_mh2,      d_Wmh2, sz_Wmh2 * sizeof(int16_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_W_wrd_st,   d_Wws,  sz_Wws  * sizeof(int16_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_bias_wrd,   d_bwrd, (size_t)V * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_w_echo_wrd, d_ew,   5u * sizeof(int32_t),      cudaMemcpyDeviceToHost));

    cudaFree(d_perm); cudaFree(d_ids); cudaFree(d_mh); cudaFree(d_t2c); cudaFree(d_t2l);
    cudaFree(d_clsoff); cudaFree(d_ccids); cudaFree(d_ccnt); cudaFree(d_wcids); cudaFree(d_wcnt);
    cudaFree(d_wroff); cudaFree(d_stb); cudaFree(d_stc); cudaFree(d_etok); cudaFree(d_ech); cudaFree(d_ecnt);
    cudaFree(d_lut); cudaFree(d_Wcls); cudaFree(d_Wmh1); cudaFree(d_Wcs); cudaFree(d_bcls);
    cudaFree(d_ec); cudaFree(d_eccap); cudaFree(d_Wwrd); cudaFree(d_Wmh2); cudaFree(d_Wws);
    cudaFree(d_bwrd); cudaFree(d_ew); cudaFree(d_ewcap);
    return 0;
}

/* Bit-Exact Frozen v20 Stage-1 + Stage-2 Base Logit Extractor on GPU (Dense or Sparse CSR!) */
int v28_cuda_extract_v20_stage12_base(
    int32_t         N,
    int32_t         V,
    int32_t         n_C_cls,
    int32_t         n_C_wrd,
    int64_t         n_W_wrd_elems,
    int32_t         n_st,
    int32_t         n_p2_cls,
    int32_t         n_p2_wrd,
    int64_t         n_p2_wrd_elems,
    int32_t         K_cls_max,
    int32_t         K_wrd_max,
    int32_t         K_p2c_max,
    int32_t         K_p2w_max,
    int32_t         E_max,
    int32_t         is_sparse,
    int32_t         use_attn,
    const uint16_t *h_ids,
    const uint8_t  *h_mh_bits,
    const uint8_t  *h_tok_to_cls,
    const uint8_t  *h_tok_to_loc,
    const uint16_t *h_cls_off,
    const uint64_t *h_wrd_off,
    const uint32_t *h_cls_cids, const uint8_t *h_cls_ccnt,
    const uint32_t *h_wrd_cids, const uint8_t *h_wrd_ccnt,
    const uint32_t *h_p2c_cids, const uint8_t *h_p2c_ccnt,
    const uint32_t *h_p2w_cids, const uint8_t *h_p2w_ccnt,
    const uint8_t  *h_st_bits,  const uint8_t *h_st_cnt,
    const uint16_t *h_e_tok,    const uint8_t *h_e_ch, const uint8_t *h_e_cnt,
    const uint8_t  *h_a_cls,    const uint16_t *h_a_toks,
    const uint8_t  *h_a_wts,    const uint8_t *h_a_cnts,
    /* Dense int8 (NULL when is_sparse==1) */
    const int8_t   *h_W_cls_i8,    const int8_t *h_W_mh1_i8,
    const int8_t   *h_W_cls_st_i8, const int8_t *h_W_p2_cls_i8,
    const int8_t   *h_W_acls_i8,
    const int8_t   *h_W_wrd_i8,    const uint64_t *h_wrd_row_off,
    const int8_t   *h_W_mh2_i8,    const int8_t *h_W_wrd_st_i8,
    const int8_t   *h_W_p2_wrd_i8, const uint64_t *h_p2w_row_off,
    /* Sparse CSR int8 (NULL when is_sparse==0) */
    const uint32_t *h_c_rp,   const uint8_t *h_c_ci,   const int8_t *h_c_vi8,   uint32_t c_nnz,
    const uint32_t *h_mh1_rp, const uint8_t *h_mh1_ci, const int8_t *h_mh1_vi8, uint32_t mh1_nnz,
    const uint32_t *h_cs_rp,  const uint8_t *h_cs_ci,  const int8_t *h_cs_vi8,  uint32_t cs_nnz,
    const uint32_t *h_p2c_rp, const uint8_t *h_p2c_ci, const int8_t *h_p2c_vi8, uint32_t p2c_nnz,
    const uint32_t *h_ac_rp,  const uint8_t *h_ac_ci,  const int8_t *h_ac_vi8,  uint32_t ac_nnz,
    const uint32_t *h_w_rp,   const uint8_t *h_w_ci,   const int8_t *h_w_vi8,   uint32_t w_nnz,
    const uint32_t *h_mh2_rp, const uint8_t *h_mh2_ci, const int8_t *h_mh2_vi8, uint32_t mh2_nnz,
    const uint32_t *h_ws_rp,  const uint8_t *h_ws_ci,  const int8_t *h_ws_vi8,  uint32_t ws_nnz,
    const uint32_t *h_p2w_rp, const uint8_t *h_p2w_ci, const int8_t *h_p2w_vi8, uint32_t p2w_nnz,
    /* Biases / Echo / Attn Gates */
    const int32_t  *h_bias_cls, const int32_t *h_w_echo_cls,
    const int32_t  *h_w_attn_cls, const int8_t *h_W_gate_cls_i8, const int32_t *h_attn_cls_cap,
    const int32_t  *h_bias_wrd, const int32_t *h_w_echo_wrd,
    const int32_t  *h_w_attn_wrd, const int8_t *h_W_gate_wrd_i8, const int32_t *h_attn_wrd_cap,
    /* Outputs */
    int16_t        *h_out_base_cls,
    int16_t        *h_out_base_wrd
) {
    uint16_t *d_ids = NULL, *d_clsoff = NULL, *d_etok = NULL, *d_atoks = NULL;
    uint8_t  *d_mh = NULL, *d_t2c = NULL, *d_t2l = NULL;
    uint8_t  *d_ccnt = NULL, *d_wcnt = NULL, *d_p2ccnt = NULL, *d_p2wcnt = NULL;
    uint8_t  *d_stb = NULL, *d_stc = NULL, *d_ech = NULL, *d_ecnt = NULL;
    uint8_t  *d_acls = NULL, *d_awts = NULL, *d_acnts = NULL;
    uint32_t *d_ccids = NULL, *d_wcids = NULL, *d_p2ccids = NULL, *d_p2wcids = NULL;
    uint64_t *d_woff = NULL, *d_wroff = NULL, *d_p2wroff = NULL;

    int8_t *d_Wcls = NULL, *d_Wmh1 = NULL, *d_Wcs = NULL, *d_Wp2c = NULL, *d_Wac = NULL;
    int8_t *d_Wwrd = NULL, *d_Wmh2 = NULL, *d_Wws = NULL, *d_Wp2w = NULL;
    uint32_t *d_crp = NULL, *d_mh1rp = NULL, *d_csrp = NULL, *d_p2crp = NULL, *d_acrp = NULL;
    uint32_t *d_wrp = NULL, *d_mh2rp = NULL, *d_wsrp = NULL, *d_p2wrp = NULL;
    uint8_t  *d_cci = NULL, *d_mh1ci = NULL, *d_csci = NULL, *d_p2cci = NULL, *d_acci = NULL;
    uint8_t  *d_wci = NULL, *d_mh2ci = NULL, *d_wsci = NULL, *d_p2wci = NULL;
    int8_t   *d_cv = NULL, *d_mh1v = NULL, *d_csv = NULL, *d_p2cv = NULL, *d_acv = NULL;
    int8_t   *d_wv = NULL, *d_mh2v = NULL, *d_wsv = NULL, *d_p2wv = NULL;

    int32_t *d_bcls = NULL, *d_ec = NULL, *d_wac = NULL, *d_accap = NULL;
    int32_t *d_bwrd = NULL, *d_ew = NULL, *d_waw = NULL, *d_awcap = NULL;
    int8_t  *d_Wgc = NULL, *d_Wgw = NULL;
    int16_t *d_obc = NULL, *d_obw = NULL;

    size_t n_bw = (size_t)h_wrd_off[N];
    if (n_bw < 1u) n_bw = 1u;

    CUDA_CHK(cudaMalloc(&d_ids,    (size_t)N * sizeof(uint16_t)));
    CUDA_CHK(cudaMalloc(&d_mh,     (size_t)V * 8u));
    CUDA_CHK(cudaMalloc(&d_t2c,    (size_t)V));
    CUDA_CHK(cudaMalloc(&d_t2l,    (size_t)V));
    CUDA_CHK(cudaMalloc(&d_clsoff, 257u * sizeof(uint16_t)));
    CUDA_CHK(cudaMalloc(&d_woff,   (size_t)(N + 1) * sizeof(uint64_t)));
    CUDA_CHK(cudaMalloc(&d_ccids,  (size_t)N * (size_t)K_cls_max * sizeof(uint32_t)));
    CUDA_CHK(cudaMalloc(&d_ccnt,   (size_t)N));
    CUDA_CHK(cudaMalloc(&d_wcids,  (size_t)N * (size_t)K_wrd_max * sizeof(uint32_t)));
    CUDA_CHK(cudaMalloc(&d_wcnt,   (size_t)N));
    CUDA_CHK(cudaMalloc(&d_stb,    (size_t)N * 12u));
    CUDA_CHK(cudaMalloc(&d_stc,    (size_t)N));
    CUDA_CHK(cudaMalloc(&d_etok,   (size_t)N * (size_t)E_max * sizeof(uint16_t)));
    CUDA_CHK(cudaMalloc(&d_ech,    (size_t)N * (size_t)E_max));
    CUDA_CHK(cudaMalloc(&d_ecnt,   (size_t)N));
    CUDA_CHK(cudaMalloc(&d_bcls,   256u * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_ec,     5u * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_bwrd,   (size_t)V * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_ew,     5u * sizeof(int32_t)));
    CUDA_CHK(cudaMalloc(&d_obc,    (size_t)N * 256u * sizeof(int16_t)));
    CUDA_CHK(cudaMalloc(&d_obw,    n_bw * sizeof(int16_t)));

    CUDA_CHK(cudaMemcpy(d_ids,    h_ids,        (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_mh,     h_mh_bits,    (size_t)V * 8u,               cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_t2c,    h_tok_to_cls, (size_t)V,                    cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_t2l,    h_tok_to_loc, (size_t)V,                    cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_clsoff, h_cls_off,    257u * sizeof(uint16_t),      cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_woff,   h_wrd_off,    (size_t)(N + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_ccids,  h_cls_cids,   (size_t)N * (size_t)K_cls_max * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_ccnt,   h_cls_ccnt,   (size_t)N, cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_wcids,  h_wrd_cids,   (size_t)N * (size_t)K_wrd_max * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_wcnt,   h_wrd_ccnt,   (size_t)N, cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_stb,    h_st_bits,    (size_t)N * 12u, cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_stc,    h_st_cnt,     (size_t)N, cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_etok,   h_e_tok,      (size_t)N * (size_t)E_max * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_ech,    h_e_ch,       (size_t)N * (size_t)E_max, cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_ecnt,   h_e_cnt,      (size_t)N, cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_bcls,   h_bias_cls,   256u * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_ec,     h_w_echo_cls, 5u * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_bwrd,   h_bias_wrd,   (size_t)V * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHK(cudaMemcpy(d_ew,     h_w_echo_wrd, 5u * sizeof(int32_t), cudaMemcpyHostToDevice));

    if (h_p2c_ccnt != NULL && K_p2c_max > 0) {
        CUDA_CHK(cudaMalloc(&d_p2ccids, (size_t)N * (size_t)K_p2c_max * sizeof(uint32_t)));
        CUDA_CHK(cudaMalloc(&d_p2ccnt,  (size_t)N));
        CUDA_CHK(cudaMemcpy(d_p2ccids, h_p2c_cids, (size_t)N * (size_t)K_p2c_max * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_p2ccnt,  h_p2c_ccnt, (size_t)N, cudaMemcpyHostToDevice));
    }
    if (h_p2w_ccnt != NULL && K_p2w_max > 0) {
        CUDA_CHK(cudaMalloc(&d_p2wcids, (size_t)N * (size_t)K_p2w_max * sizeof(uint32_t)));
        CUDA_CHK(cudaMalloc(&d_p2wcnt,  (size_t)N));
        CUDA_CHK(cudaMemcpy(d_p2wcids, h_p2w_cids, (size_t)N * (size_t)K_p2w_max * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_p2wcnt,  h_p2w_ccnt, (size_t)N, cudaMemcpyHostToDevice));
    }
    if (use_attn && h_a_cnts != NULL) {
        CUDA_CHK(cudaMalloc(&d_acls,  (size_t)N));
        CUDA_CHK(cudaMalloc(&d_atoks, (size_t)N * (V28_N_HEADS * V28_ATTN_K) * sizeof(uint16_t)));
        CUDA_CHK(cudaMalloc(&d_awts,  (size_t)N * (V28_N_HEADS * V28_ATTN_K)));
        CUDA_CHK(cudaMalloc(&d_acnts, (size_t)N * V28_N_HEADS));
        CUDA_CHK(cudaMalloc(&d_wac,   V28_N_HEADS * sizeof(int32_t)));
        CUDA_CHK(cudaMalloc(&d_Wgc,   256u * V28_N_HEADS));
        CUDA_CHK(cudaMalloc(&d_accap, V28_N_HEADS * sizeof(int32_t)));
        CUDA_CHK(cudaMalloc(&d_waw,   V28_N_HEADS * sizeof(int32_t)));
        CUDA_CHK(cudaMalloc(&d_Wgw,   256u * V28_N_HEADS));
        CUDA_CHK(cudaMalloc(&d_awcap, V28_N_HEADS * sizeof(int32_t)));
        CUDA_CHK(cudaMemcpy(d_acls,  h_a_cls,  (size_t)N, cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_atoks, h_a_toks, (size_t)N * (V28_N_HEADS * V28_ATTN_K) * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_awts,  h_a_wts,  (size_t)N * (V28_N_HEADS * V28_ATTN_K), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_acnts, h_a_cnts, (size_t)N * V28_N_HEADS, cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_wac,   h_w_attn_cls,    V28_N_HEADS * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_Wgc,   h_W_gate_cls_i8, 256u * V28_N_HEADS, cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_accap, h_attn_cls_cap,  V28_N_HEADS * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_waw,   h_w_attn_wrd,    V28_N_HEADS * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_Wgw,   h_W_gate_wrd_i8, 256u * V28_N_HEADS, cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_awcap, h_attn_wrd_cap,  V28_N_HEADS * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    if (!is_sparse) {
        CUDA_CHK(cudaMalloc(&d_Wcls, (size_t)n_C_cls * 256u));
        CUDA_CHK(cudaMalloc(&d_Wmh1, 640u * 256u));
        CUDA_CHK(cudaMalloc(&d_Wcs,  (size_t)n_st * 256u));
        CUDA_CHK(cudaMalloc(&d_Wwrd, (size_t)(n_W_wrd_elems > 0 ? n_W_wrd_elems : 1)));
        CUDA_CHK(cudaMalloc(&d_wroff,(size_t)(n_C_wrd + 1) * sizeof(uint64_t)));
        CUDA_CHK(cudaMalloc(&d_Wmh2, 640u * (size_t)V));
        CUDA_CHK(cudaMalloc(&d_Wws,  (size_t)n_st * (size_t)V));
        CUDA_CHK(cudaMemcpy(d_Wcls,  h_W_cls_i8,    (size_t)n_C_cls * 256u, cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_Wmh1,  h_W_mh1_i8,    640u * 256u, cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_Wcs,   h_W_cls_st_i8, (size_t)n_st * 256u, cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_Wwrd,  h_W_wrd_i8,    (size_t)(n_W_wrd_elems > 0 ? n_W_wrd_elems : 1), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_wroff, h_wrd_row_off, (size_t)(n_C_wrd + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_Wmh2,  h_W_mh2_i8,    640u * (size_t)V, cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(d_Wws,   h_W_wrd_st_i8, (size_t)n_st * (size_t)V, cudaMemcpyHostToDevice));
        if (n_p2_cls > 0 && h_W_p2_cls_i8 != NULL) {
            CUDA_CHK(cudaMalloc(&d_Wp2c, (size_t)n_p2_cls * 256u));
            CUDA_CHK(cudaMemcpy(d_Wp2c, h_W_p2_cls_i8, (size_t)n_p2_cls * 256u, cudaMemcpyHostToDevice));
        }
        if (n_p2_wrd > 0 && h_W_p2_wrd_i8 != NULL) {
            CUDA_CHK(cudaMalloc(&d_Wp2w,    (size_t)(n_p2_wrd_elems > 0 ? n_p2_wrd_elems : 1)));
            CUDA_CHK(cudaMalloc(&d_p2wroff, (size_t)(n_p2_wrd + 1) * sizeof(uint64_t)));
            CUDA_CHK(cudaMemcpy(d_Wp2w,    h_W_p2_wrd_i8, (size_t)(n_p2_wrd_elems > 0 ? n_p2_wrd_elems : 1), cudaMemcpyHostToDevice));
            CUDA_CHK(cudaMemcpy(d_p2wroff, h_p2w_row_off, (size_t)(n_p2_wrd + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice));
        }
        if (use_attn && h_W_acls_i8 != NULL) {
            CUDA_CHK(cudaMalloc(&d_Wac, 256u * 256u));
            CUDA_CHK(cudaMemcpy(d_Wac, h_W_acls_i8, 256u * 256u, cudaMemcpyHostToDevice));
        }
    } else {
        #define COPY_CSR_DEV(rp_d, ci_d, v_d, rp_h, ci_h, v_h, nrows, nnz) do {                 \
            if ((rp_h) != NULL && (nrows) > 0) {                                                \
                size_t _nnz = (nnz) > 0u ? (size_t)(nnz) : 1u;                                  \
                CUDA_CHK(cudaMalloc(&(rp_d), (size_t)((nrows) + 1) * sizeof(uint32_t)));        \
                CUDA_CHK(cudaMalloc(&(ci_d), _nnz));                                            \
                CUDA_CHK(cudaMalloc(&(v_d),  _nnz));                                            \
                CUDA_CHK(cudaMemcpy((rp_d), (rp_h), (size_t)((nrows) + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice)); \
                if ((nnz) > 0u) {                                                               \
                    CUDA_CHK(cudaMemcpy((ci_d), (ci_h), (size_t)(nnz), cudaMemcpyHostToDevice));\
                    CUDA_CHK(cudaMemcpy((v_d),  (v_h),  (size_t)(nnz), cudaMemcpyHostToDevice));\
                }                                                                               \
            }                                                                                   \
        } while (0)
        COPY_CSR_DEV(d_crp,   d_cci,   d_cv,   h_c_rp,   h_c_ci,   h_c_vi8,   n_C_cls,  c_nnz);
        COPY_CSR_DEV(d_mh1rp, d_mh1ci, d_mh1v, h_mh1_rp, h_mh1_ci, h_mh1_vi8, 640,      mh1_nnz);
        COPY_CSR_DEV(d_csrp,  d_csci,  d_csv,  h_cs_rp,  h_cs_ci,  h_cs_vi8,  n_st,     cs_nnz);
        COPY_CSR_DEV(d_p2crp, d_p2cci, d_p2cv, h_p2c_rp, h_p2c_ci, h_p2c_vi8, n_p2_cls, p2c_nnz);
        COPY_CSR_DEV(d_acrp,  d_acci,  d_acv,  h_ac_rp,  h_ac_ci,  h_ac_vi8,  256,      ac_nnz);
        COPY_CSR_DEV(d_wrp,   d_wci,   d_wv,   h_w_rp,   h_w_ci,   h_w_vi8,   n_C_wrd,  w_nnz);
        COPY_CSR_DEV(d_mh2rp, d_mh2ci, d_mh2v, h_mh2_rp, h_mh2_ci, h_mh2_vi8, 640*256,  mh2_nnz);
        COPY_CSR_DEV(d_wsrp,  d_wsci,  d_wsv,  h_ws_rp,  h_ws_ci,  h_ws_vi8,  n_st*256, ws_nnz);
        COPY_CSR_DEV(d_p2wrp, d_p2wci, d_p2wv, h_p2w_rp, h_p2w_ci, h_p2w_vi8, n_p2_wrd, p2w_nnz);
        #undef COPY_CSR_DEV
    }

    /* Zero idx = 0 outputs to match CPU extract_v20_stage12_base_c bit-for-bit */
    CUDA_CHK(cudaMemset(d_obc, 0, 256u * sizeof(int16_t)));
    if (h_wrd_off[1] > h_wrd_off[0]) {
        CUDA_CHK(cudaMemset(d_obw + h_wrd_off[0], 0, (size_t)(h_wrd_off[1] - h_wrd_off[0]) * sizeof(int16_t)));
    }

    int blk = 128, grd = (N + blk - 1) / blk;
    v28_cuda_extract_v20_stage12_kernel<<<grd, blk>>>(
        N, V, K_cls_max, K_wrd_max, K_p2c_max, K_p2w_max, E_max, is_sparse, use_attn,
        d_ids, d_mh, d_t2c, d_t2l, d_clsoff, d_woff,
        d_ccids, d_ccnt, d_wcids, d_wcnt, d_p2ccids, d_p2ccnt, d_p2wcids, d_p2wcnt,
        d_stb, d_stc, d_etok, d_ech, d_ecnt, d_acls, d_atoks, d_awts, d_acnts,
        d_Wcls, d_Wmh1, d_Wcs, d_Wp2c, d_Wac, d_Wwrd, d_wroff, d_Wmh2, d_Wws, d_Wp2w, d_p2wroff,
        d_crp, d_cci, d_cv, d_mh1rp, d_mh1ci, d_mh1v, d_csrp, d_csci, d_csv,
        d_p2crp, d_p2cci, d_p2cv, d_acrp, d_acci, d_acv,
        d_wrp, d_wci, d_wv, d_mh2rp, d_mh2ci, d_mh2v, d_wsrp, d_wsci, d_wsv, d_p2wrp, d_p2wci, d_p2wv,
        d_bcls, d_ec, d_wac, d_Wgc, d_accap, d_bwrd, d_ew, d_waw, d_Wgw, d_awcap,
        d_obc, d_obw
    );
    CUDA_CHK(cudaGetLastError());
    CUDA_CHK(cudaDeviceSynchronize());

    CUDA_CHK(cudaMemcpy(h_out_base_cls, d_obc, (size_t)N * 256u * sizeof(int16_t), cudaMemcpyDeviceToHost));
    CUDA_CHK(cudaMemcpy(h_out_base_wrd, d_obw, n_bw * sizeof(int16_t), cudaMemcpyDeviceToHost));

    cudaFree(d_ids); cudaFree(d_mh); cudaFree(d_t2c); cudaFree(d_t2l); cudaFree(d_clsoff); cudaFree(d_woff);
    cudaFree(d_ccids); cudaFree(d_ccnt); cudaFree(d_wcids); cudaFree(d_wcnt);
    cudaFree(d_p2ccids); cudaFree(d_p2ccnt); cudaFree(d_p2wcids); cudaFree(d_p2wcnt);
    cudaFree(d_stb); cudaFree(d_stc); cudaFree(d_etok); cudaFree(d_ech); cudaFree(d_ecnt);
    cudaFree(d_acls); cudaFree(d_atoks); cudaFree(d_awts); cudaFree(d_acnts);
    cudaFree(d_Wcls); cudaFree(d_Wmh1); cudaFree(d_Wcs); cudaFree(d_Wp2c); cudaFree(d_Wac);
    cudaFree(d_Wwrd); cudaFree(d_wroff); cudaFree(d_Wmh2); cudaFree(d_Wws); cudaFree(d_Wp2w); cudaFree(d_p2wroff);
    cudaFree(d_crp); cudaFree(d_cci); cudaFree(d_cv); cudaFree(d_mh1rp); cudaFree(d_mh1ci); cudaFree(d_mh1v);
    cudaFree(d_csrp); cudaFree(d_csci); cudaFree(d_csv); cudaFree(d_p2crp); cudaFree(d_p2cci); cudaFree(d_p2cv);
    cudaFree(d_acrp); cudaFree(d_acci); cudaFree(d_acv); cudaFree(d_wrp); cudaFree(d_wci); cudaFree(d_wv);
    cudaFree(d_mh2rp); cudaFree(d_mh2ci); cudaFree(d_mh2v); cudaFree(d_wsrp); cudaFree(d_wsci); cudaFree(d_wsv);
    cudaFree(d_p2wrp); cudaFree(d_p2wci); cudaFree(d_p2wv);
    cudaFree(d_bcls); cudaFree(d_ec); cudaFree(d_wac); cudaFree(d_Wgc); cudaFree(d_accap);
    cudaFree(d_bwrd); cudaFree(d_ew); cudaFree(d_waw); cudaFree(d_Wgw); cudaFree(d_awcap);
    cudaFree(d_obc); cudaFree(d_obw);
    return 0;
}

} /* extern "C" */
