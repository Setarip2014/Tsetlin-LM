/*
 * v30_cuda_trainer.cu
 *
 * Pure-Integer, Zero-Float, Zero-BPTT Hardware-__dp4a CUDA Trainer & Streaming Evaluator (`v30`).
 *
 * High-Throughput Pure-Integer Design (targets 10x-25x speedup over v29.1 scalar/atomic GPU loop):
 *   1. Hardware `__dp4a` (4x int8 dot-product accumulate -> exact int32) for EVERY dense forward
 *      projection (`W_u_rec`, `W_up`, `W_out_cls`, `W_out_wrd`) via transposed int8 weight shadows
 *      AND exact byte-split `256*__dp4a(a4, hi4) + __dp4a(a4, lo4)` for 1-hop Stage-1 credit.
 *   2. ZERO-ATOMIC Tiled Byte-Split `__dp4a` GEMM (`32x32` output tiles, `3 KB` shared mem) for
 *      `A_up`, `A_out_cls`, `A_u_in`, and `A_u_rec` across sub-batches of up to 64 chunks (`<=16,384`
 *      tokens), eliminating >99% of global `atomicAdd`s while staying 100.000% bit-exact (`int64`
 *      shift-merge -> exact modular `int32`).
 *   3. ZERO-ATOMIC Class-Bucketed Exclusive-Block Reduction for `A_out_wrd` + `Ab_w` and
 *      Token-Bucketed Exclusive-Block Reduction for `A_tok_u` + `A_tok_gb` (eliminates stopword
 *      L2 atomic serialization completely!).
 *   4. Register-Resident Multi-Head Bipolar-Delta Fast-Weight Memory (`0/4/8/16` heads x `32x32`
 *      `int16`): each of 256 threads holds its row `i = tid & 31` of heads `h0 = tid >> 5` and
 *      `h1 = 8 + (tid >> 5)` completely in registers (0 VRAM traffic, 0 bank conflicts!).
 *   5. Shared headers `v28_integer_math.h` and `v30_delta_mem.h` guarantee 100.000% BIT-EXACT
 *      parity (`max_abs_diff == 0`) with `tsetlin_v30_deep_kernel.c` across ALL 48 weight/M/V
 *      tensors and `eval_v30_int8_stream` across all 3 `local_mode`s & all `delta_mode`s.
 *
 * Audit invariant: ZERO floating-point keywords (`float`, `double`, `__half`, `__nv_bfloat16`).
 */

#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "v28_integer_math.h"
#include "v30_delta_mem.h"

#define V30_MAX_L        6
#define V30_MAX_H        4096
#define V30_HG           64
#define V30_ZONES        4
#define V30_TOK_RING     24
#define V30_MAX_NIN      512
#define V30_VCLS         256

#define V30_CUDA_CHK(call) do {                                                    \
    cudaError_t _e = (call);                                                       \
    if (_e != cudaSuccess) {                                                       \
        fprintf(stderr, "[v30_cuda] %s:%d CUDA error: %s\n",                       \
                __FILE__, __LINE__, cudaGetErrorString(_e));                       \
        return -1;                                                                 \
    }                                                                              \
} while (0)

/* -------------------------------------------------------------------------
 * 1. Hardware __dp4a & Exact int16 Byte-Split Helpers (ZERO floats, 100% Exact)
 * ------------------------------------------------------------------------- */
__device__ __forceinline__ int32_t v30_dp4a_s8(int32_t a4, int32_t b4, int32_t acc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a4, b4, acc);
#else
    int8_t a0 = (int8_t)(a4),       a1 = (int8_t)(a4 >> 8),
           a2 = (int8_t)(a4 >> 16), a3 = (int8_t)(a4 >> 24);
    int8_t b0 = (int8_t)(b4),       b1 = (int8_t)(b4 >> 8),
           b2 = (int8_t)(b4 >> 16), b3 = (int8_t)(b4 >> 24);
    return acc + (int32_t)a0 * b0 + (int32_t)a1 * b1 + (int32_t)a2 * b2 + (int32_t)a3 * b3;
#endif
}

/* Exact lossless split: b in [-32640, +32639] => b == hi*256 + lo with lo,hi in [-128,+127] */
__device__ __forceinline__ void v30_split_i16x4(
    int16_t b0, int16_t b1, int16_t b2, int16_t b3, int32_t &lo4, int32_t &hi4
) {
    int8_t l0 = (int8_t)(b0 & 0xFF), h0 = (int8_t)(((int32_t)b0 - (int32_t)l0) >> 8);
    int8_t l1 = (int8_t)(b1 & 0xFF), h1 = (int8_t)(((int32_t)b1 - (int32_t)l1) >> 8);
    int8_t l2 = (int8_t)(b2 & 0xFF), h2 = (int8_t)(((int32_t)b2 - (int32_t)l2) >> 8);
    int8_t l3 = (int8_t)(b3 & 0xFF), h3 = (int8_t)(((int32_t)b3 - (int32_t)l3) >> 8);
    lo4 = ((int32_t)(uint8_t)l0)        | (((int32_t)(uint8_t)l1) << 8)
        | (((int32_t)(uint8_t)l2) << 16) | (((int32_t)(uint8_t)l3) << 24);
    hi4 = ((int32_t)(uint8_t)h0)        | (((int32_t)(uint8_t)h1) << 8)
        | (((int32_t)(uint8_t)h2) << 16) | (((int32_t)(uint8_t)h3) << 24);
}

__device__ __forceinline__ int32_t v30_pack4_i8(int8_t a0, int8_t a1, int8_t a2, int8_t a3) {
    return ((int32_t)(uint8_t)a0)        | (((int32_t)(uint8_t)a1) << 8)
         | (((int32_t)(uint8_t)a2) << 16) | (((int32_t)(uint8_t)a3) << 24);
}

__device__ __forceinline__ int32_t v30_warp_max_i32(int32_t v) {
    for (int off = 16; off > 0; off >>= 1) {
        int32_t o = __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ int32_t v30_warp_sum_i32(int32_t v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint64_t v30_warp_sum_u64(uint64_t v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += (uint64_t)__shfl_down_sync(0xFFFFFFFFu, (unsigned long long)v, off);
    }
    return v;
}

__device__ __forceinline__ int32_t v30_gd_zone_rsh_dev(int32_t Hz) {
    if (Hz <= 64)  return 4;
    if (Hz <= 128) return 5;
    if (Hz <= 256) return 6;
    return 7;
}

/* -------------------------------------------------------------------------
 * 2. Weight Quantization + Transposed __dp4a Shadow Builders
 * ------------------------------------------------------------------------- */
__global__ void v30_quant_i16_to_i8_kernel(int64_t n, const int16_t *W, int8_t *W8) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) W8[i] = (int8_t)v28_q6_to_i8(W[i]);
}

__global__ void v30_shift_bias_kernel(int64_t n, const int32_t *B, int32_t *Be, int32_t sh) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) Be[i] = v28_shr_trunc(B[i], sh);
}

/* Transpose batched matrices [B, R, C] -> [B, C, R] in int8 for coalesced __dp4a */
__global__ void v30_transpose_batched_i8_kernel(
    int32_t B, int32_t R, int32_t C, const int8_t *src, int8_t *dst
) {
    int64_t total = (int64_t)B * (int64_t)R * (int64_t)C;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int32_t c = (int32_t)(idx % C);
    int64_t t = idx / C;
    int32_t r = (int32_t)(t % R);
    int32_t b = (int32_t)(t / R);
    dst[((int64_t)b * C + c) * R + r] = src[idx];
}

/* Transpose intra-bank 64x64 blocks: src[l, base+p, k] -> dst[l, base+k, p] */
__global__ void v30_transpose_urec_i8_kernel(
    int32_t n_layers, int32_t H, const int8_t *src, int8_t *dst
) {
    int64_t total = (int64_t)n_layers * (int64_t)H * V30_HG;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int32_t k = (int32_t)(idx & 63);
    int64_t t = idx >> 6;
    int32_t j = (int32_t)(t % H);
    int32_t l = (int32_t)(t / H);
    int32_t base = j & ~63;
    int32_t p = j & 63;
    dst[((int64_t)l * H + (base + k)) * V30_HG + p] = src[idx];
}

/* -------------------------------------------------------------------------
 * 3. Pure-Integer L1-Adam Kernels (Dense + Sparse Visited + Transposed Sync)
 * ------------------------------------------------------------------------- */
__global__ void v30_l1adam_i16_dense_kernel(
    int64_t n, int16_t *W, int8_t *W8, int32_t *acc, int32_t *mom, int32_t *vrms,
    int32_t step_q6, int32_t eps, int32_t wd_shift, int32_t w_cap
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int32_t g = acc[i];
    acc[i] = 0;
    if (step_q6 <= 0) return;
    v28_l1adam_step_i16(&W[i], g, &mom[i], &vrms[i], step_q6, eps, wd_shift, w_cap);
    if (W8 != NULL) W8[i] = (int8_t)v28_q6_to_i8(W[i]);
}

__global__ void v30_l1adam_i32_dense_kernel(
    int64_t n, int32_t *B, int32_t *Be, int32_t eff_rsh,
    int32_t *acc, int32_t *mom, int32_t *vrms,
    int32_t step_q6, int32_t eps, int32_t b_cap
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int32_t g = acc[i];
    acc[i] = 0;
    if (step_q6 <= 0) return;
    v28_l1adam_step_i32(&B[i], g, &mom[i], &vrms[i], step_q6, eps, b_cap);
    if (Be != NULL) Be[i] = v28_shr_trunc(B[i], eff_rsh);
}

__global__ void v30_l1adam_tok_sparse_kernel(
    int32_t V_wrd, int32_t H, const uint8_t *tvis,
    int16_t *W_tok_u, int8_t *Wtoku8, int32_t *A_toku, int32_t *M_toku, int32_t *V_toku,
    int16_t *W_tok_gb, int8_t *Wtokg8, int32_t *A_tokgb, int32_t *M_tokgb, int32_t *V_tokgb,
    int32_t step_tok, int32_t step_g, int32_t wd_shift_wrd, int32_t wd_shift
) {
    int32_t v = (int32_t)blockIdx.x;
    if (v >= V_wrd || !tvis[v]) return;
    int32_t tid = (int32_t)threadIdx.x;
    int64_t off_u = (int64_t)v * H;
    for (int32_t j = tid; j < H; j += (int32_t)blockDim.x) {
        int32_t g = A_toku[off_u + j];
        A_toku[off_u + j] = 0;
        if (step_tok > 0) {
            v28_l1adam_step_i16(&W_tok_u[off_u + j], g, &M_toku[off_u + j], &V_toku[off_u + j],
                                step_tok, 64, wd_shift_wrd, 8128);
            Wtoku8[off_u + j] = (int8_t)v28_q6_to_i8(W_tok_u[off_u + j]);
        }
    }
    if (tid < V30_ZONES) {
        int64_t off_g = (int64_t)v * V30_ZONES + tid;
        int32_t g = A_tokgb[off_g];
        A_tokgb[off_g] = 0;
        if (step_g > 0) {
            v28_l1adam_step_i16(&W_tok_gb[off_g], g, &M_tokgb[off_g], &V_tokgb[off_g],
                                step_g, 64, wd_shift, 8128);
            Wtokg8[off_g] = (int8_t)v28_q6_to_i8(W_tok_gb[off_g]);
        }
    }
}

__global__ void v30_l1adam_s2_sparse_kernel(
    int32_t rl_lo, int32_t rl_hi, int32_t H_s2, int32_t V_wrd,
    const uint8_t *cvis, const uint16_t *cls_off,
    int16_t *W_owrd, int8_t *Wowrd8, int8_t *Wowrd8_T,
    int32_t *A_owrd, int32_t *M_owrd, int32_t *V_owrd,
    int32_t *b_wrd, int32_t *bw_e, int32_t *Ab_w, int32_t *Mb_w, int32_t *Vb_w,
    int32_t upd_bw, int32_t step_wrd, int32_t wd_shift_wrd
) {
    int32_t c = (int32_t)blockIdx.x;
    if (c >= V30_VCLS || !cvis[c]) return;
    uint16_t coff = cls_off[c];
    int32_t Mc = (int32_t)(cls_off[c + 1] - coff);
    if (Mc <= 1) return;
    int32_t tid = (int32_t)threadIdx.x;

    if (upd_bw) {
        for (int32_t m = tid; m < Mc; m += (int32_t)blockDim.x) {
            int32_t v = (int32_t)coff + m;
            int32_t g = Ab_w[v];
            Ab_w[v] = 0;
            if (step_wrd > 0) {
                v28_l1adam_step_i32(&b_wrd[v], g, &Mb_w[v], &Vb_w[v], step_wrd, 64, 16384);
                bw_e[v] = v28_shr_trunc(b_wrd[v], 5);
            }
        }
    }
    if (H_s2 <= 0) return;

    int32_t total_km = H_s2 * Mc;
    for (int32_t l = rl_lo; l <= rl_hi; l++) {
        int64_t base_ow  = (int64_t)l * H_s2 * V_wrd;
        int64_t base_owT = (int64_t)l * V_wrd * H_s2;
        for (int32_t idx = tid; idx < total_km; idx += (int32_t)blockDim.x) {
            int32_t k = idx / Mc;
            int32_t m = idx % Mc;
            int32_t v = (int32_t)coff + m;
            int64_t pos = base_ow + (int64_t)k * V_wrd + v;
            int32_t g = A_owrd[pos];
            A_owrd[pos] = 0;
            if (step_wrd > 0) {
                v28_l1adam_step_i16(&W_owrd[pos], g, &M_owrd[pos], &V_owrd[pos],
                                    step_wrd, 64, wd_shift_wrd, 8128);
                int8_t q8 = (int8_t)v28_q6_to_i8(W_owrd[pos]);
                Wowrd8[pos] = q8;
                Wowrd8_T[base_owT + (int64_t)v * H_s2 + k] = q8;
            }
        }
    }
}

/* -------------------------------------------------------------------------
 * 4. ZERO-ATOMIC Shared-Memory Tiled Byte-Split __dp4a GEMM Kernel
 *    Computes: C[m, n] += sum_{k=0}^{K-1} (int32)A[k*sA + m] * (int32)B[k*sB + n]
 *    Exact bit-for-bit int32 result (0 FP, 0 atomics, K multiple of 4).
 * ------------------------------------------------------------------------- */
__global__ void v30_cuda_gemm_i8_i16_add_kernel(
    int32_t M, int32_t N, int32_t K,
    const int8_t  *A, int32_t strideA,
    const int16_t *B, int32_t strideB,
    int32_t       *C, int32_t strideC
) {
    /* 16x16 threads per block = 256 threads; each computes a 2x2 output tile -> 32x32 block tile */
    __shared__ int32_t sA[32][9];   /* [m_loc][k_grp (0..7)] packed 4 int8s (+1 pad avoids bank conflict) */
    __shared__ int32_t sBlo[32][9]; /* [n_loc][k_grp (0..7)] packed 4 signed low bytes */
    __shared__ int32_t sBhi[32][9]; /* [n_loc][k_grp (0..7)] packed 4 signed high bytes */

    int32_t bm = (int32_t)blockIdx.y * 32;
    int32_t bn = (int32_t)blockIdx.x * 32;
    int32_t tx = (int32_t)threadIdx.x; /* 0..15 */
    int32_t ty = (int32_t)threadIdx.y; /* 0..15 */
    int32_t tid = ty * 16 + tx;        /* 0..255 */

    int32_t load_mn = tid >> 3;        /* 0..31 */
    int32_t load_kg = tid & 7;         /* 0..7 (groups of 4 tokens -> 32 tokens per K-tile) */

    int32_t lo00 = 0, hi00 = 0, lo01 = 0, hi01 = 0;
    int32_t lo10 = 0, hi10 = 0, lo11 = 0, hi11 = 0;

    int32_t gm_load = bm + load_mn;
    int32_t gn_load = bn + load_mn;

    for (int32_t k0 = 0; k0 < K; k0 += 32) {
        int32_t kk = k0 + load_kg * 4;
        int32_t a4 = 0;
        if (gm_load < M && kk < K) {
            int8_t a0 = (kk + 0 < K) ? A[(int64_t)(kk + 0) * strideA + gm_load] : 0;
            int8_t a1 = (kk + 1 < K) ? A[(int64_t)(kk + 1) * strideA + gm_load] : 0;
            int8_t a2 = (kk + 2 < K) ? A[(int64_t)(kk + 2) * strideA + gm_load] : 0;
            int8_t a3 = (kk + 3 < K) ? A[(int64_t)(kk + 3) * strideA + gm_load] : 0;
            a4 = v30_pack4_i8(a0, a1, a2, a3);
        }
        sA[load_mn][load_kg] = a4;

        int32_t blo4 = 0, bhi4 = 0;
        if (gn_load < N && kk < K) {
            int16_t b0 = (kk + 0 < K) ? B[(int64_t)(kk + 0) * strideB + gn_load] : 0;
            int16_t b1 = (kk + 1 < K) ? B[(int64_t)(kk + 1) * strideB + gn_load] : 0;
            int16_t b2 = (kk + 2 < K) ? B[(int64_t)(kk + 2) * strideB + gn_load] : 0;
            int16_t b3 = (kk + 3 < K) ? B[(int64_t)(kk + 3) * strideB + gn_load] : 0;
            v30_split_i16x4(b0, b1, b2, b3, blo4, bhi4);
        }
        sBlo[load_mn][load_kg] = blo4;
        sBhi[load_mn][load_kg] = bhi4;
        __syncthreads();

        int32_t m0 = ty * 2, m1 = m0 + 1;
        int32_t n0 = tx * 2, n1 = n0 + 1;
        #pragma unroll
        for (int32_t kg = 0; kg < 8; kg++) {
            int32_t va0 = sA[m0][kg],   va1 = sA[m1][kg];
            int32_t vl0 = sBlo[n0][kg], vl1 = sBlo[n1][kg];
            int32_t vh0 = sBhi[n0][kg], vh1 = sBhi[n1][kg];
            lo00 = v30_dp4a_s8(va0, vl0, lo00); hi00 = v30_dp4a_s8(va0, vh0, hi00);
            lo01 = v30_dp4a_s8(va0, vl1, lo01); hi01 = v30_dp4a_s8(va0, vh1, hi01);
            lo10 = v30_dp4a_s8(va1, vl0, lo10); hi10 = v30_dp4a_s8(va1, vh0, hi10);
            lo11 = v30_dp4a_s8(va1, vl1, lo11); hi11 = v30_dp4a_s8(va1, vh1, hi11);
        }
        __syncthreads();
    }

    int32_t gm0 = bm + ty * 2, gm1 = gm0 + 1;
    int32_t gn0 = bn + tx * 2, gn1 = gn0 + 1;
    if (gm0 < M && gn0 < N) C[(int64_t)gm0 * strideC + gn0] += (int32_t)(((int64_t)hi00 << 8) + (int64_t)lo00);
    if (gm0 < M && gn1 < N) C[(int64_t)gm0 * strideC + gn1] += (int32_t)(((int64_t)hi01 << 8) + (int64_t)lo01);
    if (gm1 < M && gn0 < N) C[(int64_t)gm1 * strideC + gn0] += (int32_t)(((int64_t)hi10 << 8) + (int64_t)lo10);
    if (gm1 < M && gn1 < N) C[(int64_t)gm1 * strideC + gn1] += (int32_t)(((int64_t)hi11 << 8) + (int64_t)lo11);
}

/* Batched 64x64 intra-bank recurrence GEMM: 1 block (16x16, 4x4 subtile) per (bank g, subtile) */
__global__ void v30_cuda_gemm_urec_banks_kernel(
    int32_t n_banks, int32_t K, int32_t H,
    const int8_t  *Zrec, /* [K, H] */
    const int16_t *Du,   /* [K, H] */
    int32_t       *Aurec /* [H, 64] */
) {
    /* grid.x = n_banks * 4 (2x2 tiles of 32x32 inside each 64x64 bank) */
    int32_t btile = (int32_t)blockIdx.x;
    int32_t g = btile >> 2;
    if (g >= n_banks) return;
    int32_t sub = btile & 3;
    int32_t bm_loc = (sub >> 1) * 32;
    int32_t bn_loc = (sub & 1) * 32;
    int32_t base = g * V30_HG;

    __shared__ int32_t sA[32][9];
    __shared__ int32_t sBlo[32][9];
    __shared__ int32_t sBhi[32][9];

    int32_t tx = (int32_t)threadIdx.x;
    int32_t ty = (int32_t)threadIdx.y;
    int32_t tid = ty * 16 + tx;
    int32_t load_mn = tid >> 3;
    int32_t load_kg = tid & 7;

    int32_t lo00 = 0, hi00 = 0, lo01 = 0, hi01 = 0;
    int32_t lo10 = 0, hi10 = 0, lo11 = 0, hi11 = 0;
    int32_t gm_load = base + bm_loc + load_mn;
    int32_t gn_load = base + bn_loc + load_mn;

    for (int32_t k0 = 0; k0 < K; k0 += 32) {
        int32_t kk = k0 + load_kg * 4;
        int32_t a4 = 0, blo4 = 0, bhi4 = 0;
        if (kk < K) {
            int8_t a0 = (kk + 0 < K) ? Zrec[(int64_t)(kk + 0) * H + gm_load] : 0;
            int8_t a1 = (kk + 1 < K) ? Zrec[(int64_t)(kk + 1) * H + gm_load] : 0;
            int8_t a2 = (kk + 2 < K) ? Zrec[(int64_t)(kk + 2) * H + gm_load] : 0;
            int8_t a3 = (kk + 3 < K) ? Zrec[(int64_t)(kk + 3) * H + gm_load] : 0;
            a4 = v30_pack4_i8(a0, a1, a2, a3);
            int16_t b0 = (kk + 0 < K) ? Du[(int64_t)(kk + 0) * H + gn_load] : 0;
            int16_t b1 = (kk + 1 < K) ? Du[(int64_t)(kk + 1) * H + gn_load] : 0;
            int16_t b2 = (kk + 2 < K) ? Du[(int64_t)(kk + 2) * H + gn_load] : 0;
            int16_t b3 = (kk + 3 < K) ? Du[(int64_t)(kk + 3) * H + gn_load] : 0;
            v30_split_i16x4(b0, b1, b2, b3, blo4, bhi4);
        }
        sA[load_mn][load_kg] = a4;
        sBlo[load_mn][load_kg] = blo4;
        sBhi[load_mn][load_kg] = bhi4;
        __syncthreads();

        int32_t m0 = ty * 2, m1 = m0 + 1;
        int32_t n0 = tx * 2, n1 = n0 + 1;
        #pragma unroll
        for (int32_t kg = 0; kg < 8; kg++) {
            int32_t va0 = sA[m0][kg],   va1 = sA[m1][kg];
            int32_t vl0 = sBlo[n0][kg], vl1 = sBlo[n1][kg];
            int32_t vh0 = sBhi[n0][kg], vh1 = sBhi[n1][kg];
            lo00 = v30_dp4a_s8(va0, vl0, lo00); hi00 = v30_dp4a_s8(va0, vh0, hi00);
            lo01 = v30_dp4a_s8(va0, vl1, lo01); hi01 = v30_dp4a_s8(va0, vh1, hi01);
            lo10 = v30_dp4a_s8(va1, vl0, lo10); hi10 = v30_dp4a_s8(va1, vh0, hi10);
            lo11 = v30_dp4a_s8(va1, vl1, lo11); hi11 = v30_dp4a_s8(va1, vh1, hi11);
        }
        __syncthreads();
    }

    int32_t row0 = base + bm_loc + ty * 2, row1 = row0 + 1;
    int32_t col0 = bn_loc + tx * 2, col1 = col0 + 1;
    Aurec[(int64_t)row0 * V30_HG + col0] += (int32_t)(((int64_t)hi00 << 8) + (int64_t)lo00);
    Aurec[(int64_t)row0 * V30_HG + col1] += (int32_t)(((int64_t)hi01 << 8) + (int64_t)lo01);
    Aurec[(int64_t)row1 * V30_HG + col0] += (int32_t)(((int64_t)hi10 << 8) + (int64_t)lo10);
    Aurec[(int64_t)row1 * V30_HG + col1] += (int32_t)(((int64_t)hi11 << 8) + (int64_t)lo11);
}

/* Zero-atomic gate reductions for A_g_in, A_g_up, A_g_rec, Ab_u, Ab_g */
__global__ void v30_cuda_reduce_gate_z_kernel(
    int32_t M, int32_t K_used, int32_t K_cap,
    const int8_t  *Z_ts, /* [4, K_cap, M] */
    const int16_t *Dg,   /* [K_cap, 4] */
    int32_t       *Ag    /* [M, 4] */
) {
    int32_t i = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int64_t plane = (int64_t)K_cap * M;
    const int8_t *z0 = Z_ts + 0 * plane + i;
    const int8_t *z1 = Z_ts + 1 * plane + i;
    const int8_t *z2 = Z_ts + 2 * plane + i;
    const int8_t *z3 = Z_ts + 3 * plane + i;
    for (int32_t k = 0; k < K_used; k++) {
        int64_t off = (int64_t)k * M;
        const int16_t *dg = Dg + (int64_t)k * 4;
        s0 += (int32_t)z0[off] * (int32_t)dg[0];
        s1 += (int32_t)z1[off] * (int32_t)dg[1];
        s2 += (int32_t)z2[off] * (int32_t)dg[2];
        s3 += (int32_t)z3[off] * (int32_t)dg[3];
    }
    Ag[(int64_t)i * 4 + 0] += s0;
    Ag[(int64_t)i * 4 + 1] += s1;
    Ag[(int64_t)i * 4 + 2] += s2;
    Ag[(int64_t)i * 4 + 3] += s3;
}

__global__ void v30_cuda_reduce_grec_bu_kernel(
    int32_t H, int32_t K,
    const int8_t  *Zrec, /* [K, H] */
    const int8_t  *Zbu,  /* [K, 4] */
    const int16_t *Du,   /* [K, H] */
    const int16_t *Dg,   /* [K, 4] */
    int32_t       *Agrec,/* [H] */
    int32_t       *Abu,  /* [H] */
    int32_t       *Abg   /* [4] */
) {
    int32_t j = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) return;
    int32_t Hz = H / V30_ZONES;
    int32_t ts = j / Hz;
    int32_t s_gr = 0, s_bu = 0;
    for (int32_t k = 0; k < K; k++) {
        int64_t ko = (int64_t)k * H + j;
        int32_t dg = (int32_t)Dg[(int64_t)k * 4 + ts];
        int32_t zb = (int32_t)Zbu[(int64_t)k * 4 + ts];
        s_gr += (int32_t)Zrec[ko] * dg;
        s_bu += zb * (int32_t)Du[ko];
    }
    Agrec[j] += s_gr;
    Abu[j]   += s_bu;
    if (j < V30_ZONES) {
        int32_t s_bg = 0;
        for (int32_t k = 0; k < K; k++) {
            s_bg += (int32_t)Zbu[(int64_t)k * 4 + j] * (int32_t)Dg[(int64_t)k * 4 + j];
        }
        Abg[j] += s_bg;
    }
}

/* -------------------------------------------------------------------------
 * 5. ZERO-ATOMIC Class-Bucketed Stage-2 Reduction (`A_out_wrd` + `Ab_w`)
 * ------------------------------------------------------------------------- */
__global__ void v30_cuda_cls_bucket_count_kernel(
    int32_t K, const uint8_t *buf_yc, const uint8_t *buf_dos2, int32_t *cls_cnt
) {
    int32_t pos = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (pos < K && buf_dos2[pos]) {
        atomicAdd(&cls_cnt[buf_yc[pos]], 1);
    }
}

__global__ void v30_cuda_prefix_sum_kernel(int32_t n, const int32_t *cnt, int32_t *off, int32_t *cursor) {
    /* Single-block scan for n = 256 or V_wrd = 8192 */
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int32_t acc = 0;
        for (int32_t i = 0; i < n; i++) {
            off[i] = acc;
            cursor[i] = acc;
            acc += cnt[i];
        }
        off[n] = acc;
    }
}

__global__ void v30_cuda_cls_bucket_scatter_kernel(
    int32_t K, const uint8_t *buf_yc, const uint8_t *buf_dos2,
    int32_t *cls_cursor, int32_t *cls_tok_list
) {
    int32_t pos = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (pos < K && buf_dos2[pos]) {
        int32_t dst = atomicAdd(&cls_cursor[buf_yc[pos]], 1);
        cls_tok_list[dst] = pos;
    }
}

__global__ void v30_cuda_reduce_owrd_bucketed_kernel(
    int32_t rl_lo, int32_t rl_hi, int32_t H, int32_t H_s2, int32_t V_wrd,
    int32_t local_mode, int32_t K_cap,
    const uint16_t *cls_off, const int32_t *cls_tok_off, const int32_t *cls_tok_list,
    const int8_t   *buf_S,    /* [L, K_cap, H] */
    const int16_t  *buf_ErrW, /* [L_err, K_cap, 128] */
    int32_t        *A_owrd,   /* [L, H_s2, V_wrd] */
    int32_t        *Ab_w,     /* [V_wrd] */
    int32_t         upd_bw
) {
    /* grid.x = 256 (class c), grid.y = n_k_tiles = max(1, (H_s2 + 63) / 64) */
    int32_t c = (int32_t)blockIdx.x;
    int32_t p0 = cls_tok_off[c], p1 = cls_tok_off[c + 1];
    if (p0 >= p1) return;
    uint16_t coff = cls_off[c];
    int32_t Mc = (int32_t)(cls_off[c + 1] - coff);
    if (Mc <= 1) return;

    int32_t kt = (int32_t)blockIdx.y;
    int32_t tid = (int32_t)threadIdx.x;
    int32_t s2_off = H - H_s2;

    /* Shared Stage-2 bias Ab_w updated once by kt == 0 */
    if (kt == 0 && upd_bw && tid < Mc) {
        int32_t err_slot = (local_mode == 1) ? rl_hi : 0;
        const int16_t *ew_base = buf_ErrW + (int64_t)err_slot * K_cap * 128;
        int32_t acc = 0;
        for (int32_t pi = p0; pi < p1; pi++) {
            int32_t pos = cls_tok_list[pi];
            acc += (int32_t)ew_base[(int64_t)pos * 128 + tid];
        }
        Ab_w[coff + tid] += acc;
    }

    if (H_s2 <= 0) return;
    int32_t k0 = kt * 64;
    int32_t k1 = k0 + 64;
    if (k1 > H_s2) k1 = H_s2;
    int32_t nk = k1 - k0;
    if (nk <= 0) return;

    int32_t total_km = nk * Mc;
    for (int32_t l = rl_lo; l <= rl_hi; l++) {
        int32_t err_slot = (local_mode == 1) ? l : 0;
        const int8_t  *S_l   = buf_S    + (int64_t)l * K_cap * H;
        const int16_t *ew_l  = buf_ErrW + (int64_t)err_slot * K_cap * 128;
        int32_t       *Aow_l = A_owrd   + (int64_t)l * H_s2 * V_wrd;

        for (int32_t idx = tid; idx < total_km; idx += (int32_t)blockDim.x) {
            int32_t k = k0 + (idx / Mc);
            int32_t m = idx % Mc;
            int32_t acc = 0;
            for (int32_t pi = p0; pi < p1; pi++) {
                int32_t pos = cls_tok_list[pi];
                int32_t sk = (int32_t)S_l[(int64_t)pos * H + (s2_off + k)];
                acc += sk * (int32_t)ew_l[(int64_t)pos * 128 + m];
            }
            Aow_l[(int64_t)k * V_wrd + (coff + m)] += acc;
        }
    }
}

/* -------------------------------------------------------------------------
 * 6. ZERO-ATOMIC Token-Bucketed TokEmb Reduction (`A_tok_u` + `A_tok_gb`)
 * ------------------------------------------------------------------------- */
__global__ void v30_cuda_tok_bucket_count_kernel(
    int32_t K, const uint8_t *buf_ring_cnt, const uint16_t *buf_ring_id, int32_t *tok_cnt
) {
    int32_t pos = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= K) return;
    int32_t nr = (int32_t)buf_ring_cnt[pos];
    const uint16_t *rid = buf_ring_id + (int64_t)pos * V30_TOK_RING;
    for (int32_t r = 0; r < nr; r++) {
        atomicAdd(&tok_cnt[rid[r]], 1);
    }
}

__global__ void v30_cuda_tok_bucket_scatter_kernel(
    int32_t K, const uint8_t *buf_ring_cnt, const uint16_t *buf_ring_id, const uint32_t *buf_ring_w,
    int32_t *tok_cursor, int32_t *tok_pair_pos, uint32_t *tok_pair_w
) {
    int32_t pos = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= K) return;
    int32_t nr = (int32_t)buf_ring_cnt[pos];
    const uint16_t *rid = buf_ring_id + (int64_t)pos * V30_TOK_RING;
    const uint32_t *rw  = buf_ring_w  + (int64_t)pos * V30_TOK_RING;
    for (int32_t r = 0; r < nr; r++) {
        int32_t dst = atomicAdd(&tok_cursor[rid[r]], 1);
        tok_pair_pos[dst] = pos;
        tok_pair_w[dst]   = rw[r];
    }
}

__global__ void v30_cuda_reduce_tokemb_bucketed_kernel(
    int32_t V_wrd, int32_t H,
    const int32_t  *tok_off, const int32_t *tok_pair_pos, const uint32_t *tok_pair_w,
    const int16_t  *buf_Du0, /* [K_cap, H] */
    const int16_t  *buf_Dg0, /* [K_cap, 4] */
    int32_t        *A_toku,  /* [V_wrd, H] */
    int32_t        *A_tokgb  /* [V_wrd, 4] */
) {
    /* grid.x = V_wrd, grid.y = (H + 255) / 256, block = 256 */
    int32_t tk = (int32_t)blockIdx.x;
    if (tk >= V_wrd) return;
    int32_t p0 = tok_off[tk], p1 = tok_off[tk + 1];
    if (p0 >= p1) return;

    int32_t tid = (int32_t)threadIdx.x;
    int32_t j = (int32_t)blockIdx.y * 256 + tid;
    int32_t Hz = H / V30_ZONES;

    if (j < H) {
        int32_t ts = j / Hz;
        int32_t sh = ts * 8;
        int32_t acc = 0;
        for (int32_t pi = p0; pi < p1; pi++) {
            int32_t pos = tok_pair_pos[pi];
            int8_t zq = (int8_t)((tok_pair_w[pi] >> sh) & 0xFFu);
            if (zq != 0) acc += (int32_t)zq * (int32_t)buf_Du0[(int64_t)pos * H + j];
        }
        A_toku[(int64_t)tk * H + j] += acc;
    }

    if (blockIdx.y == 0 && tid < V30_ZONES) {
        int32_t sh = tid * 8;
        int32_t acc = 0;
        for (int32_t pi = p0; pi < p1; pi++) {
            int32_t pos = tok_pair_pos[pi];
            int8_t zq = (int8_t)((tok_pair_w[pi] >> sh) & 0xFFu);
            if (zq != 0) acc += (int32_t)zq * (int32_t)buf_Dg0[(int64_t)pos * 4 + tid];
        }
        A_tokgb[(int64_t)tk * V30_ZONES + tid] += acc;
    }
}

/* -------------------------------------------------------------------------
 * 7. Core Warp-Parallel __dp4a Document-Chunk Scan Kernel (Training)
 *    1 Block (256 threads = 8 warps) per document chunk!
 *    - Forward W_u_rec, W_up, W_out_cls, W_out_wrd all use hardware `__dp4a`
 *    - 1-hop Stage-1 credit W_out_cls @ err_c uses exact byte-split `__dp4a`
 *    - 16-Head Bipolar-Delta Memory lives 100% in per-thread registers!
 *    - Writes compact trace/delta slabs for zero-atomic tiled GEMMs & bucketed reduces!
 * ------------------------------------------------------------------------- */
/* -------------------------------------------------------------------------
 * 6b. v31 Zero-Atomic Per-Latch Fire Counting & Integer Homeostasis Kernels
 * ------------------------------------------------------------------------- */
__global__ void v31_cuda_count_fires_kernel(
    int32_t       H,
    int32_t       K_used,
    const int8_t *S_l,
    int32_t      *fire_cnt_l,
    uint64_t     *ep_fire_l
) {
    int32_t j = (int32_t)blockIdx.x * 256 + (int32_t)threadIdx.x;
    if (j >= H) return;
    int32_t fc = 0;
    for (int32_t k = 0; k < K_used; k++) {
        if (S_l[(int64_t)k * H + j] != 0) fc++;
    }
    if (fc != 0) {
        fire_cnt_l[j] += fc;
        ep_fire_l[j]  += (uint64_t)(uint32_t)fc;
    }
}

__global__ void v31_cuda_homeostasis_kernel(
    int32_t  H,
    int32_t  target,
    int32_t  t_min,
    int32_t  t_max,
    int32_t  update_t,
    int32_t *fire_cnt_l,
    int16_t *T_thr_l
) {
    int32_t j = (int32_t)blockIdx.x * 256 + (int32_t)threadIdx.x;
    if (j >= H) return;
    int32_t fc = fire_cnt_l[j];
    fire_cnt_l[j] = 0;
    if (update_t) {
        int32_t nt = (int32_t)T_thr_l[j];
        if (fc > target) {
            nt = (nt + 1 > t_max) ? t_max : (nt + 1);
            T_thr_l[j] = (int16_t)nt;
        } else if (fc < target) {
            nt = (nt - 1 < t_min) ? t_min : (nt - 1);
            T_thr_l[j] = (int16_t)nt;
        }
    }
}

__global__ void v30_cuda_doc_scan_kernel(
    int32_t         sb_cnt,
    const int32_t  *sb_cids,       /* [sb_cnt] */
    const int32_t  *sb_tok_off,    /* [sb_cnt] starting packed token pos for each chunk */
    int32_t         K_cap,         /* padded sub-batch token stride (multiple of 4) */
    const int32_t  *chunk_off,
    const uint16_t *ids,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const uint64_t *wrd_off,
    const int16_t  *base_cls,
    const int16_t  *base_wrd,
    const uint16_t *feat_table,
    const uint32_t *tok_key_u32,
    const uint32_t *cls_key_u32,
    const uint32_t *tok_val_u32,
    const uint16_t *cls_val_u16,
    const uint16_t *wrd_val_u16,
    int32_t         K_in,
    int32_t         N_in,
    int32_t         V_wrd,
    int32_t         n_layers,
    int32_t         H,
    int32_t         H_s2,
    int32_t         use_tok_emb,
    int32_t         n_mem_heads,
    int32_t         delta_mode,
    int32_t         local_mode,
    int32_t         active_layer,
    int32_t         in_u_sh,
    int32_t         in_g_rsh,
    int32_t         rec_u_rsh,
    int32_t         rec_g_rsh,
    int32_t         up_u_rsh,
    int32_t         up_g_rsh,
    int32_t         out_cls_rsh,
    int32_t         out_wrd_rsh,
    int32_t         s2_cred_rsh,
    const int32_t  *exp_lut,
    int32_t         lut_len,
    /* Quantized int8 weights + transposed __dp4a shadows + shifted biases */
    const int8_t   *Wuin8,    const int8_t  *Wgin8,
    const int8_t   *Wtoku8,   const int8_t  *Wtokg8,
    const int8_t   *Wup8_T,   const int8_t  *Wgup8_T,
    const int8_t   *Wurec8_T, const int8_t  *Wgrec8,
    const int32_t  *bu_e,     const int32_t *bg_e,
    const int8_t   *Wocls8,   const int8_t  *Wocls8_T,
    const int8_t   *Wowrd8,   const int8_t  *Wowrd8_T,
    const int32_t  *bc_e,     const int32_t *bw_e,
    const int8_t   *Wmc8,     const int8_t  *Wmw8,
    /* Per-block persistent chunk state slab in L2-resident VRAM */
    int32_t        *st_m,     /* [sb_cnt, L, H] */
    int8_t         *st_s,     /* [sb_cnt, L, H] */
    int8_t         *st_zrec,  /* [sb_cnt, L, H] */
    int8_t         *st_zup,   /* [sb_cnt, max(1,L-1), 4, H] */
    int16_t        *st_ud,    /* [sb_cnt, L, H] */
    int16_t        *st_gd,    /* [sb_cnt, L, H] */
    /* Output packed sub-batch buffers for zero-atomic GEMMs & bucketed reduces */
    int8_t         *buf_S,        /* [L, K_cap, H] */
    int16_t        *buf_Du,       /* [L, K_cap, H] */
    int16_t        *buf_Dg,       /* [L, K_cap, 4] */
    int8_t         *buf_Zrec,     /* [L, K_cap, H] */
    int8_t         *buf_Zbu,      /* [L, K_cap, 4] */
    int8_t         *buf_Zup,      /* [max(1,L-1), 4, K_cap, H] */
    int8_t         *buf_Zin,      /* [4, K_cap, N_in] */
    int16_t        *buf_ErrC,     /* [L_err, K_cap, 256] */
    int16_t        *buf_ErrW,     /* [L_err, K_cap, 128] */
    uint8_t        *buf_Yc,       /* [K_cap] */
    uint8_t        *buf_DoS2,     /* [K_cap] */
    uint8_t        *buf_RingCnt,  /* [K_cap] */
    uint16_t       *buf_RingId,   /* [K_cap, 24] */
    uint32_t       *buf_RingW,    /* [K_cap, 24] */
    /* Small visited flags & scalar accumulators (1 atomicAdd per chunk!) */
    uint8_t        *d_cvis,       /* [256] */
    uint8_t        *d_tvis,       /* [V_wrd] */
    int32_t        *d_Ab_c,       /* [256] */
    int32_t        *d_A_memc,     /* [16] */
    int32_t        *d_A_memw,     /* [16] */
    /* v31 Ternary-Latch Controls */
    int32_t         use_tern,     /* 0=v30 int4, 1=deadband T_thr */
    const int16_t  *T_thr,        /* [L, H] or NULL when use_tern == 0 */
    /* v32 Pure-Integer DFA Controls */
    int32_t         use_dfa,      /* 0=off, 1=Replace, 2=Top, 3=Add, 4=All */
    int32_t         dfa_rsh,      /* right shift on (B_cls @ err_c) */
    const int8_t   *B_cls         /* [L, H, 256] fixed random ternary/int8 or NULL */
) {
    int32_t bi = (int32_t)blockIdx.x;
    if (bi >= sb_cnt) return;
    int32_t tid = (int32_t)threadIdx.x; /* 0..255 */
    int32_t warp = tid >> 5;            /* 0..7 */
    int32_t lane = tid & 31;            /* 0..31 */

    int32_t cid = sb_cids[bi];
    int32_t s0 = chunk_off[cid], s1_end = chunk_off[cid + 1];
    if (s1_end - s0 < 2) return;

    const int32_t Hz = H / V30_ZONES;
    const int32_t s2_off = H - H_s2;
    const int32_t gd_rsh = v30_gd_zone_rsh_dev(Hz);
    const int32_t end_layer = (local_mode == 0) ? active_layer : (n_layers - 1);
    const int32_t has_s2 = ((H_s2 > 0 || n_mem_heads > 0) && bw_e != NULL);
    const int32_t do_mem = (n_mem_heads > 0 && tok_key_u32 != NULL && cls_key_u32 != NULL &&
                            tok_val_u32 != NULL && cls_val_u16 != NULL && wrd_val_u16 != NULL &&
                            end_layer == n_layers - 1);
    const int32_t train_0 = (local_mode != 0) || (active_layer == 0);
    const int32_t s_trace_mul = (use_tern > 0) ? 127 : 18;

    /* Compact <= 26 KB static shared memory (guarantees >= 2 blocks/SM across sm_80..sm_120!) */
    __shared__ int32_t  sh_s_prev_i32[V30_MAX_H / 4];
    __shared__ int32_t  sh_s_lo_i32[V30_MAX_H / 4];
    __shared__ int32_t  sh_s_cur_i32[V30_MAX_H / 4];
    __shared__ int32_t  sh_sc_c[256];
    __shared__ int32_t  sh_err_c[256];
    __shared__ int32_t  sh_err_c_lo[64];
    __shared__ int32_t  sh_err_c_hi[64];
    __shared__ int32_t  sh_sc_w[128];
    __shared__ int32_t  sh_pr_w[128];
    __shared__ int32_t  sh_err_w[128];
    __shared__ int32_t  sh_Ab_c[256];
    __shared__ int32_t  sh_Amemc[V30_MAX_MEM_H];
    __shared__ int32_t  sh_Amemw[V30_MAX_MEM_H];
    __shared__ uint32_t sh_mem_keys[V30_MAX_MEM_H];
    __shared__ uint32_t sh_r_act[V30_MAX_MEM_H];
    __shared__ int8_t   sh_r_mem[V30_MAX_MEM_H][V30_MEM_D];
    __shared__ int8_t   sh_mem_cs[V30_MAX_MEM_H][256];
    __shared__ int8_t   sh_mem_ws[V30_MAX_MEM_H][128];
    __shared__ int8_t   sh_z_in[V30_MAX_NIN][V30_ZONES];
    __shared__ uint8_t  sh_sflag[V30_MAX_NIN];
    __shared__ int32_t  sh_slist[V30_MAX_NIN];
    __shared__ int32_t  sh_n_seen;
    __shared__ uint16_t sh_tk_id[V30_TOK_RING];
    __shared__ int8_t   sh_tk_w[V30_TOK_RING][V30_ZONES];
    __shared__ int32_t  sh_n_ring;
    __shared__ int32_t  sh_act_in[32];
    __shared__ int32_t  sh_nin;
    __shared__ int8_t   sh_z_bu[V30_MAX_L][V30_ZONES];
    __shared__ int32_t  sh_alpha[V30_MAX_L][V30_ZONES];
    __shared__ int32_t  sh_g_rec[V30_ZONES];
    __shared__ int32_t  sh_in_g[V30_ZONES];
    __shared__ int32_t  sh_dg_sum[V30_ZONES];
    __shared__ int32_t  sh_wmax[8];
    __shared__ uint64_t sh_wtot[8];

    int8_t *sh_s_prev = (int8_t *)sh_s_prev_i32;
    int8_t *sh_s_lo   = (int8_t *)sh_s_lo_i32;
    int8_t *sh_s_cur  = (int8_t *)sh_s_cur_i32;

    /* Per-block pointers into L2-resident chunk state slab */
    int32_t *m_blk    = st_m    + (int64_t)bi * n_layers * H;
    int8_t  *s_blk    = st_s    + (int64_t)bi * n_layers * H;
    int8_t  *zrec_blk = st_zrec + (int64_t)bi * n_layers * H;
    int8_t  *zup_blk  = st_zup  + (int64_t)bi * ((n_layers > 1) ? (n_layers - 1) : 1) * V30_ZONES * H;
    int16_t *ud_blk   = st_ud   + (int64_t)bi * n_layers * H;
    int16_t *gd_blk   = st_gd   + (int64_t)bi * n_layers * H;

    /* Register-resident 16-head Bipolar-Delta Fast-Weight Memory (0 VRAM, 0 bank conflicts!)
     * Thread tid owns row `lane = tid & 31` of head `h0 = warp` (0..7) and `h1 = warp + 8` (8..15) */
    int16_t reg_S0[32];
    int16_t reg_S1[32];
    if (do_mem) {
        #pragma unroll
        for (int j = 0; j < 32; j++) { reg_S0[j] = 0; reg_S1[j] = 0; }
    }

    /* Reset chunk states */
    for (int32_t l = 0; l <= end_layer; l++) {
        for (int32_t j = tid; j < H; j += 256) {
            m_blk[(int64_t)l * H + j]    = 0;
            s_blk[(int64_t)l * H + j]    = 0;
            zrec_blk[(int64_t)l * H + j] = 0;
        }
        if (l >= 1) {
            int64_t up_off = (int64_t)(l - 1) * V30_ZONES * H;
            for (int32_t i = tid; i < V30_ZONES * H; i += 256) zup_blk[up_off + i] = 0;
        }
        if (tid < V30_ZONES) sh_z_bu[l][tid] = 0;
    }
    for (int32_t f = tid; f < N_in; f += 256) {
        sh_sflag[f] = 0u;
        sh_z_in[f][0] = sh_z_in[f][1] = sh_z_in[f][2] = sh_z_in[f][3] = 0;
    }
    sh_Ab_c[tid] = 0;
    if (tid < V30_MAX_MEM_H) { sh_Amemc[tid] = 0; sh_Amemw[tid] = 0; }
    if (tid == 0) { sh_n_seen = 0; sh_n_ring = 0; }
    __syncthreads();

    int32_t rec_act = 0;
    int32_t pos_base = sb_tok_off[bi];

    for (int32_t t = s0 + 1; t < s1_end; t++) {
        int32_t pos = pos_base + (t - (s0 + 1));
        uint16_t x_tok = ids[t - 1];
        uint16_t x_t2  = (t - 2 >= s0) ? ids[t - 2] : 0u;
        uint16_t x_t3  = (t - 3 >= s0) ? ids[t - 3] : 0u;
        uint16_t y_tok = ids[t];
        int32_t  y_c   = (int32_t)tok_to_cls[y_tok];
        int32_t  y_m   = (int32_t)tok_to_loc[y_tok];
        uint16_t coff  = cls_off[y_c];
        int32_t  Mc    = (int32_t)(cls_off[y_c + 1] - coff);
        int32_t  do_s2 = (has_s2 && Mc > 1 && Mc <= 128);

        if (tid == 0) {
            int32_t nin = 0;
            const uint16_t *ft = feat_table + (int64_t)x_tok * K_in;
            for (int32_t k = 0; k < K_in; k++) {
                uint16_t fid = ft[k];
                if (fid != 0xFFFFu && (int32_t)fid < N_in) sh_act_in[nin++] = (int32_t)fid;
            }
            sh_nin = nin;
            buf_Yc[pos]   = (uint8_t)y_c;
            buf_DoS2[pos] = (uint8_t)(do_s2 ? 1u : 0u);
            if (do_s2) d_cvis[y_c] = 1u;
        }

        /* Initialize cumulative Stage-1 & Stage-2 logits */
        sh_sc_c[tid] = (base_cls != NULL) ? ((int32_t)base_cls[(int64_t)t * 256 + tid] + bc_e[tid]) : bc_e[tid];
        if (do_s2 && tid < Mc) {
            sh_sc_w[tid] = (base_wrd != NULL && wrd_off != NULL)
                ? ((int32_t)base_wrd[wrd_off[t] + tid] + bw_e[coff + tid])
                : bw_e[coff + tid];
        }
        __syncthreads();

        /* --- Forward Pass Through Layer Stack (0 .. end_layer) --- */
        for (int32_t l = 0; l <= end_layer; l++) {
            const int32_t train_l = (local_mode != 0) || (l == active_layer);

            /* Load s_prev[l] and s[l-1] into shared memory (4-byte aligned for __dp4a) */
            for (int32_t j = tid; j < H; j += 256) {
                sh_s_prev[j] = s_blk[(int64_t)l * H + j];
                if (l >= 1) sh_s_lo[j] = s_blk[(int64_t)(l - 1) * H + j];
            }
            if (tid < V30_ZONES) { sh_g_rec[tid] = 0; sh_in_g[tid] = 0; }
            __syncthreads();

            /* 1. Zone gate sums (g_rec_sum & in_g) using __dp4a */
            if (rec_act) {
                const int32_t *Wgrec_i32 = (const int32_t *)(Wgrec8 + (int64_t)l * H);
                int32_t my_g[4] = {0, 0, 0, 0};
                for (int32_t j4 = tid; j4 < (H >> 2); j4 += 256) {
                    int32_t ts = (j4 << 2) / Hz;
                    my_g[ts] = v30_dp4a_s8(sh_s_prev_i32[j4], Wgrec_i32[j4], my_g[ts]);
                }
                for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                    int32_t ws = v30_warp_sum_i32(my_g[ts]);
                    if (lane == 0 && ws != 0) atomicAdd(&sh_g_rec[ts], ws);
                }
            }
            if (l == 0) {
                if (tid < V30_ZONES) {
                    int32_t acc = 0;
                    int32_t nin = sh_nin;
                    for (int32_t a = 0; a < nin; a++) acc += (int32_t)Wgin8[(int64_t)sh_act_in[a] * V30_ZONES + tid];
                    if (use_tok_emb) acc += (int32_t)Wtokg8[(int64_t)x_tok * V30_ZONES + tid];
                    sh_in_g[tid] = acc;
                }
            } else {
                const int8_t *Wgup_T_l = Wgup8_T + (int64_t)(l - 1) * V30_ZONES * H;
                int32_t my_ig[4] = {0, 0, 0, 0};
                for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                    const int32_t *wg_i32 = (const int32_t *)(Wgup_T_l + (int64_t)ts * H);
                    int32_t acc = 0;
                    for (int32_t i4 = tid; i4 < (H >> 2); i4 += 256) {
                        acc = v30_dp4a_s8(sh_s_lo_i32[i4], wg_i32[i4], acc);
                    }
                    my_ig[ts] = v30_warp_sum_i32(acc);
                }
                if (lane == 0) {
                    for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                        if (my_ig[ts] != 0) atomicAdd(&sh_in_g[ts], my_ig[ts]);
                    }
                }
            }
            __syncthreads();

            /* Compute 4 zone forget gates alpha[l][0..3] */
            if (tid < V30_ZONES) {
                int32_t ig = (l == 0)
                    ? ((in_g_rsh > 0) ? v28_shr_trunc(sh_in_g[tid], in_g_rsh) : sh_in_g[tid])
                    : v28_shr_trunc(sh_in_g[tid], up_g_rsh);
                int32_t ar = bg_e[(int64_t)l * V30_ZONES + tid] + v28_shr_trunc(sh_g_rec[tid], rec_g_rsh) + ig;
                int32_t al = v28_clamp_i32((ar + 64) >> 3, 0, 16);
                sh_alpha[l][tid] = al;
                /* Store ad in sh_g_rec[tid] temporarily (free!) */
                int32_t ad = al * (16 - al);
                if (ar > -112 && ar < 112 && ad < 8) ad = 8;
                sh_g_rec[tid] = ad;
            }
            __syncthreads();

            /* 2. Hardware __dp4a Latch Forward (W_u_rec + L0/W_up + tanh + leaky state update) */
            const int8_t  *Wur_T_l = Wurec8_T + (int64_t)l * H * V30_HG;
            const int8_t  *Wup_T_l = (l >= 1) ? (Wup8_T + (int64_t)(l - 1) * H * H) : NULL;
            const int32_t *bu_l    = bu_e + (int64_t)l * H;
            const int32_t  H4      = H >> 2;
            const int32_t  nin     = sh_nin;

            for (int32_t j = tid; j < H; j += 256) {
                int32_t ts = j / Hz;
                int32_t al = sh_alpha[l][ts];
                int32_t ad = sh_g_rec[ts];

                int32_t rec_acc = 0;
                if (rec_act) {
                    int32_t base4 = (j & ~63) >> 2;
                    const int32_t *wu_i32 = (const int32_t *)(Wur_T_l + (int64_t)j * V30_HG);
                    #pragma unroll
                    for (int32_t p4 = 0; p4 < 16; p4++) {
                        rec_acc = v30_dp4a_s8(sh_s_prev_i32[base4 + p4], wu_i32[p4], rec_acc);
                    }
                }

                int32_t in_acc = 0;
                if (l == 0) {
                    for (int32_t a = 0; a < nin; a++) in_acc += (int32_t)Wuin8[(int64_t)sh_act_in[a] * H + j];
                    if (use_tok_emb) in_acc += ((int32_t)Wtoku8[(int64_t)x_tok * H + j]) << 1;
                } else {
                    const int32_t *wup_i32 = (const int32_t *)(Wup_T_l + (int64_t)j * H);
                    for (int32_t i4 = 0; i4 < H4; i4++) {
                        in_acc = v30_dp4a_s8(sh_s_lo_i32[i4], wup_i32[i4], in_acc);
                    }
                }

                int32_t ru = (rec_u_rsh > 0) ? v28_shr_trunc(rec_acc, rec_u_rsh) : (rec_acc << (-rec_u_rsh));
                int32_t iu = (l == 0)
                    ? ((in_u_sh >= 0) ? (in_acc << in_u_sh) : v28_shr_trunc(in_acc, -in_u_sh))
                    : v28_shr_trunc(in_acc, up_u_rsh);
                int32_t ur = bu_l[j] + ru + iu;
                int32_t u  = v28_int_tanh_q8(ur);
                int32_t mp = m_blk[(int64_t)l * H + j];
                int32_t ud_raw = 256 - ((u * u) >> 8);
                if (ud_raw < 8) ud_raw = 8;
                int32_t mn = v28_shr4_round(al * mp + (16 - al) * u);
                int32_t gd_raw = v28_clamp_i32(v28_shr_trunc((mp - u) * ad, 7), -256, 256);
                int8_t  sj;
                int16_t ud_v, gd_v;
                if (use_tern == 0) {
                    sj   = (int8_t)v28_clamp_i32(v28_shr_trunc(mn, 5), -7, 7);
                    ud_v = (int16_t)ud_raw;
                    gd_v = (int16_t)gd_raw;
                } else {
                    int32_t ti = (int32_t)T_thr[(size_t)l * (size_t)H + (size_t)j];
                    sj = (mn > ti) ? (int8_t)1 : ((mn < -ti) ? (int8_t)-1 : (int8_t)0);
                    /* Straight-through Int-eProp (bit-exact with C99 train_v30_deep_epoch_c) */
                    ud_v = (int16_t)ud_raw;
                    gd_v = (int16_t)gd_raw;
                }

                m_blk[(int64_t)l * H + j]  = mn;
                s_blk[(int64_t)l * H + j]  = sj;
                sh_s_cur[j]                = sj;
                ud_blk[(int64_t)l * H + j] = ud_v;
                gd_blk[(int64_t)l * H + j] = gd_v;

                /* Record s[l] for zero-atomic GEMMs (A_out_cls, A_out_wrd) */
                buf_S[((int64_t)l * K_cap + pos) * H + j] = sj;

                /* Update & record z_rec[l] */
                if (train_l) {
                    int8_t zr = 0;
                    if (rec_act) {
                        int32_t zv = v28_shr4_round((int32_t)zrec_blk[(int64_t)l * H + j] * al
                                                    + (16 - al) * ((int32_t)sh_s_prev[j] * s_trace_mul));
                        zr = (int8_t)v28_clamp_i32(zv, -127, 127);
                        zrec_blk[(int64_t)l * H + j] = zr;
                    }
                    buf_Zrec[((int64_t)l * K_cap + pos) * H + j] = zr;
                }
            }

            /* 3. Update & record z_bu, z_in, TokEmb ring, z_up */
            if (train_l) {
                if (tid < V30_ZONES) {
                    int32_t al = sh_alpha[l][tid];
                    int32_t ab = v28_shr4_round((16 - al) * 127);
                    int8_t zb = (int8_t)v28_clamp_i32(v28_shr4_round((int32_t)sh_z_bu[l][tid] * al) + ab, -127, 127);
                    sh_z_bu[l][tid] = zb;
                    buf_Zbu[((int64_t)l * K_cap + pos) * V30_ZONES + tid] = zb;
                }
                if (l == 0) {
                    __syncthreads();
                    /* Update z_in in shared mem & record active rows to buf_Zin (zero-initialized per sub-batch) */
                    int32_t n_seen_cur = sh_n_seen;
                    for (int32_t si = tid; si < n_seen_cur; si += 256) {
                        int32_t f = sh_slist[si];
                        for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                            sh_z_in[f][ts] = (int8_t)v28_shr4_round((int32_t)sh_z_in[f][ts] * sh_alpha[0][ts]);
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        int32_t ab[4];
                        for (int32_t ts = 0; ts < V30_ZONES; ts++) ab[ts] = v28_shr4_round((16 - sh_alpha[0][ts]) * 127);
                        for (int32_t a = 0; a < nin; a++) {
                            int32_t f = sh_act_in[a];
                            if (!sh_sflag[f]) { sh_sflag[f] = 1u; sh_slist[sh_n_seen++] = f; }
                            for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                                sh_z_in[f][ts] = (int8_t)v28_clamp_i32((int32_t)sh_z_in[f][ts] + ab[ts], -127, 127);
                            }
                        }
                        if (use_tok_emb) {
                            d_tvis[x_tok] = 1u;
                            int32_t found = -1;
                            int32_t nr = sh_n_ring;
                            for (int32_t r = 0; r < nr; r++) {
                                for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                                    sh_tk_w[r][ts] = (int8_t)v28_shr4_round((int32_t)sh_tk_w[r][ts] * sh_alpha[0][ts]);
                                }
                                if (sh_tk_id[r] == x_tok) found = r;
                            }
                            if (found >= 0) {
                                for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                                    sh_tk_w[found][ts] = (int8_t)v28_clamp_i32((int32_t)sh_tk_w[found][ts] + ab[ts], -127, 127);
                                }
                            } else if (nr < V30_TOK_RING) {
                                sh_tk_id[nr] = x_tok;
                                for (int32_t ts = 0; ts < V30_ZONES; ts++) sh_tk_w[nr][ts] = (int8_t)ab[ts];
                                sh_n_ring = nr + 1;
                            } else {
                                int32_t ev = 0;
                                int32_t min_sum = (int32_t)sh_tk_w[0][0] + sh_tk_w[0][1] + sh_tk_w[0][2] + sh_tk_w[0][3];
                                for (int32_t r = 1; r < V30_TOK_RING; r++) {
                                    int32_t sm = (int32_t)sh_tk_w[r][0] + sh_tk_w[r][1] + sh_tk_w[r][2] + sh_tk_w[r][3];
                                    if (sm < min_sum) { min_sum = sm; ev = r; }
                                }
                                sh_tk_id[ev] = x_tok;
                                for (int32_t ts = 0; ts < V30_ZONES; ts++) sh_tk_w[ev][ts] = (int8_t)ab[ts];
                            }
                            buf_RingCnt[pos] = (uint8_t)sh_n_ring;
                        } else {
                            buf_RingCnt[pos] = 0u;
                        }
                    }
                    __syncthreads();
                    int32_t n_seen_now = sh_n_seen;
                    for (int32_t si = tid; si < n_seen_now; si += 256) {
                        int32_t f = sh_slist[si];
                        for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                            buf_Zin[((int64_t)ts * K_cap + pos) * N_in + f] = sh_z_in[f][ts];
                        }
                    }
                    if (use_tok_emb && tid < sh_n_ring) {
                        buf_RingId[(int64_t)pos * V30_TOK_RING + tid] = sh_tk_id[tid];
                        buf_RingW[(int64_t)pos * V30_TOK_RING + tid] = (uint32_t)v30_pack4_i8(
                            sh_tk_w[tid][0], sh_tk_w[tid][1], sh_tk_w[tid][2], sh_tk_w[tid][3]
                        );
                    }
                } else {
                    /* l >= 1: update & record z_up[l-1][0..3][0..H-1] */
                    int64_t up_st_off = (int64_t)(l - 1) * V30_ZONES * H;
                    for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                        int32_t al = sh_alpha[l][ts];
                        int32_t omp = 16 - al;
                        int8_t *zp_st  = zup_blk + up_st_off + (int64_t)ts * H;
                        int8_t *zp_buf = buf_Zup + (((int64_t)(l - 1) * V30_ZONES + ts) * K_cap + pos) * H;
                        for (int32_t i = tid; i < H; i += 256) {
                            int32_t zv = v28_shr4_round((int32_t)zp_st[i] * al + omp * ((int32_t)sh_s_lo[i] * s_trace_mul));
                            int8_t z8 = (int8_t)v28_clamp_i32(zv, -127, 127);
                            zp_st[i] = z8;
                            zp_buf[i] = z8;
                        }
                    }
                }
            }
            __syncthreads();

            /* 4. Hardware __dp4a Residual Readout (Stage-1 256 classes in parallel + Stage-2 Mc words) */
            if (use_dfa != 2 || l == end_layer) {
                const int32_t *woc_i32 = (const int32_t *)(Wocls8_T + ((int64_t)l * 256 + tid) * H);
                int32_t acc = 0;
                for (int32_t j4 = 0; j4 < H4; j4++) {
                    acc = v30_dp4a_s8(sh_s_cur_i32[j4], woc_i32[j4], acc);
                }
                sh_sc_c[tid] += (out_cls_rsh > 0) ? v28_shr_trunc(acc, out_cls_rsh) : acc;
            }
            if ((use_dfa != 2 || l == end_layer) && do_s2 && H_s2 > 0 && tid < Mc) {
                const int32_t *wow_i32 = (const int32_t *)(Wowrd8_T + ((int64_t)l * V_wrd + (coff + tid)) * H_s2);
                const int32_t *s2_i32  = sh_s_cur_i32 + (s2_off >> 2);
                int32_t H_s2_4 = H_s2 >> 2;
                int32_t acc = 0;
                for (int32_t k4 = 0; k4 < H_s2_4; k4++) {
                    acc = v30_dp4a_s8(s2_i32[k4], wow_i32[k4], acc);
                }
                sh_sc_w[tid] += (out_wrd_rsh > 0) ? v28_shr_trunc(acc, out_wrd_rsh) : acc;
            }

            /* 5. Register-Resident Multi-Head Bipolar-Delta Fast-Weight Read at final layer */
            if (do_mem && l == end_layer) {
                __syncthreads();
                if (tid < n_mem_heads) {
                    uint32_t k1  = tok_key_u32[x_tok];
                    uint32_t k2  = tok_key_u32[x_t2];
                    uint32_t k3  = tok_key_u32[x_t3];
                    uint32_t kc1 = cls_key_u32[tok_to_cls[x_tok]];
                    uint32_t kc2 = cls_key_u32[tok_to_cls[x_t2]];
                    const int8_t *s_l0  = s_blk;
                    const int8_t *s_top = (n_layers >= 2) ? (s_blk + (int64_t)end_layer * H) : NULL;
                    sh_mem_keys[tid] = v30_build_head_key_u32(
                        tid, k1, k2, k3, kc1, kc2, s_l0, s_top, n_layers, H
                    );
                    sh_r_act[tid] = 0u;
                }
                __syncthreads();

                /* Each thread computes row `lane` of head `h0 = warp` and `h1 = warp + 8` from registers! */
                if (warp < n_mem_heads) {
                    uint32_t ku = sh_mem_keys[warp];
                    int32_t acc = 0;
                    #pragma unroll
                    for (int j = 0; j < 32; j++) acc += ((ku >> j) & 1u) ? (int32_t)reg_S0[j] : -(int32_t)reg_S0[j];
                    int32_t rq = v28_clamp_i32(v28_shr_trunc(v28_shr_trunc(acc, 5), 5), -7, 7);
                    sh_r_mem[warp][lane] = (int8_t)rq;
                    uint32_t nz = __ballot_sync(0xFFFFFFFFu, rq != 0);
                    if (lane == 0) sh_r_act[warp] = ((nz & 0xFFFFu) ? 1u : 0u) | ((nz >> 16) ? 2u : 0u);
                }
                if (warp + 8 < n_mem_heads) {
                    int32_t h1 = warp + 8;
                    uint32_t ku = sh_mem_keys[h1];
                    int32_t acc = 0;
                    #pragma unroll
                    for (int j = 0; j < 32; j++) acc += ((ku >> j) & 1u) ? (int32_t)reg_S1[j] : -(int32_t)reg_S1[j];
                    int32_t rq = v28_clamp_i32(v28_shr_trunc(v28_shr_trunc(acc, 5), 5), -7, 7);
                    sh_r_mem[h1][lane] = (int8_t)rq;
                    uint32_t nz = __ballot_sync(0xFFFFFFFFu, rq != 0);
                    if (lane == 0) sh_r_act[h1] = ((nz & 0xFFFFu) ? 1u : 0u) | ((nz >> 16) ? 2u : 0u);
                }
                __syncthreads();

                /* 256 threads score all 256 Stage-1 classes & Mc Stage-2 words across active heads */
                for (int32_t h = 0; h < n_mem_heads; h++) {
                    int32_t cb = h & 3;
                    if (sh_r_act[h] & 2u) {
                        int32_t sc = v30_bipolar_dot16(sh_r_mem[h] + 16, cls_val_u16[(int64_t)cb * 256 + tid]);
                        sh_mem_cs[h][tid] = (int8_t)sc;
                        int32_t wmh = (int32_t)Wmc8[h];
                        if (wmh != 0) sh_sc_c[tid] += v28_shr_trunc(wmh * sc, 4);
                    }
                    if (do_s2 && (sh_r_act[h] & 1u) && tid < Mc) {
                        int32_t sc = v30_bipolar_dot16(sh_r_mem[h], wrd_val_u16[(int64_t)cb * V_wrd + (coff + tid)]);
                        sh_mem_ws[h][tid] = (int8_t)sc;
                        int32_t wmh = (int32_t)Wmw8[h];
                        if (wmh != 0) sh_sc_w[tid] += v28_shr_trunc(wmh * sc, 4);
                    }
                }
            }
            __syncthreads();

            /* 6. Local-Loss Boltzmann Error & 1-Hop Int-eProp Credit Recording */
            int32_t do_upd = (local_mode == 1) || (l == end_layer);
            if (!do_upd) continue;

            /* Warp-shuffle Stage-1 Q16 Boltzmann softmax (256 threads = 256 classes, 0 FP!) */
            {
                int32_t sc = sh_sc_c[tid];
                int32_t wm = v30_warp_max_i32(sc);
                if (lane == 0) sh_wmax[warp] = wm;
                __syncthreads();
                int32_t smax = sh_wmax[0];
                for (int w = 1; w < 8; w++) if (sh_wmax[w] > smax) smax = sh_wmax[w];
                int32_t gap = smax - sc;
                if (gap > lut_len - 1) gap = lut_len - 1;
                int32_t q = exp_lut[gap];
                uint64_t wt = v30_warp_sum_u64((uint64_t)(uint32_t)q);
                if (lane == 0) sh_wtot[warp] = wt;
                __syncthreads();
                uint64_t tot = sh_wtot[0] + sh_wtot[1] + sh_wtot[2] + sh_wtot[3]
                             + sh_wtot[4] + sh_wtot[5] + sh_wtot[6] + sh_wtot[7];
                if (tot == 0ULL) tot = 1ULL;
                int32_t pr = (int32_t)((((uint64_t)(uint32_t)q) << 16) / tot);
                int32_t ec = v28_shr4_round(((tid == y_c) ? 65536 : 0) - pr);
                sh_err_c[tid] = ec;
                int32_t err_slot = (local_mode == 1) ? l : 0;
                buf_ErrC[((int64_t)err_slot * K_cap + pos) * 256 + tid] = (int16_t)ec;
                if (l == end_layer && train_0) sh_Ab_c[tid] += ec;
            }

            /* Stage-2 Q16 Boltzmann softmax (Mc <= 128) */
            if (do_s2) {
                if (tid == 0) {
                    int32_t smax = sh_sc_w[0];
                    for (int32_t m = 1; m < Mc; m++) if (sh_sc_w[m] > smax) smax = sh_sc_w[m];
                    uint64_t tot = 0ULL;
                    int32_t lmax = lut_len - 1;
                    for (int32_t m = 0; m < Mc; m++) {
                        int32_t g = smax - sh_sc_w[m];
                        if (g > lmax) g = lmax;
                        int32_t q = exp_lut[g];
                        sh_pr_w[m] = q;
                        tot += (uint64_t)(uint32_t)q;
                    }
                    if (tot == 0ULL) tot = 1ULL;
                    int32_t err_slot = (local_mode == 1) ? l : 0;
                    int16_t *ew_out = buf_ErrW + ((int64_t)err_slot * K_cap + pos) * 128;
                    for (int32_t m = 0; m < Mc; m++) {
                        int32_t pr = (int32_t)((((uint64_t)(uint32_t)sh_pr_w[m]) << 16) / tot);
                        int32_t ew = v28_shr4_round(((m == y_m) ? 65536 : 0) - pr);
                        sh_err_w[m] = ew;
                        ew_out[m] = (int16_t)ew;
                    }
                }
            }
            __syncthreads();

            /* Pack byte-split err_c[256] -> (sh_err_c_lo[64], sh_err_c_hi[64]) for __dp4a 1-hop credit! */
            if (tid < 64) {
                int32_t c0 = tid * 4;
                int32_t lo4, hi4;
                v30_split_i16x4(
                    (int16_t)sh_err_c[c0 + 0], (int16_t)sh_err_c[c0 + 1],
                    (int16_t)sh_err_c[c0 + 2], (int16_t)sh_err_c[c0 + 3],
                    lo4, hi4
                );
                sh_err_c_lo[tid] = lo4;
                sh_err_c_hi[tid] = hi4;
            }

            /* Delta-Mem head weight gradients (reduced per chunk in shared mem) */
            if (l == end_layer && do_mem) {
                if (tid < n_mem_heads) {
                    int32_t h = tid;
                    if (sh_r_act[h] & 2u) {
                        int32_t g = 0;
                        for (int32_t c = 0; c < 256; c++) g += sh_err_c[c] * (int32_t)sh_mem_cs[h][c];
                        sh_Amemc[h] += v28_shr_trunc(g, 6);
                    }
                    if (do_s2 && (sh_r_act[h] & 1u)) {
                        int32_t g = 0;
                        for (int32_t m = 0; m < Mc; m++) g += sh_err_w[m] * (int32_t)sh_mem_ws[h][m];
                        sh_Amemw[h] += v28_shr_trunc(g, 6);
                    }
                }
            }
            __syncthreads();

            /* Compute 1-hop credit d_lat -> du[ul], dg_zone[ul] for layer(s) u_lo..u_hi */
            int32_t u_lo = (local_mode == 2) ? 0 : l;
            int32_t u_hi = l;
            for (int32_t ul = u_lo; ul <= u_hi; ul++) {
                if (tid < V30_ZONES) sh_dg_sum[tid] = 0;
                __syncthreads();

                const int32_t do_head_ul = (use_dfa != 2) || (ul == end_layer);
                const int32_t is_hid     = (ul < end_layer);
                const int32_t want_woc   = (use_dfa == 0) || (use_dfa == 3) || ((use_dfa == 1 || use_dfa == 2) && !is_hid);
                const int32_t want_dfa   = (use_dfa == 4) || ((use_dfa >= 1 && use_dfa <= 3) && is_hid);
                const int8_t *Woc_ul = Wocls8 + (int64_t)ul * H * 256;
                const int8_t *B_ul   = want_dfa ? (B_cls + (int64_t)ul * H * 256) : NULL;
                const int8_t *Wow_ul = (do_head_ul && do_s2 && H_s2 > 0) ? (Wowrd8 + (int64_t)ul * H_s2 * V_wrd) : NULL;
                int16_t *du_out = buf_Du + ((int64_t)ul * K_cap + pos) * H;

                int32_t my_dg[4] = {0, 0, 0, 0};
                for (int32_t j = tid; j < H; j += 256) {
                    int32_t dj = 0;
                    if (want_woc) {
                        /* Exact byte-split __dp4a Stage-1 1-hop credit (64 x 2 __dp4a calls!) */
                        const int32_t *wo_i32 = (const int32_t *)(Woc_ul + (int64_t)j * 256);
                        int32_t alo = 0, ahi = 0;
                        #pragma unroll 8
                        for (int32_t c4 = 0; c4 < 64; c4++) {
                            int32_t w4 = wo_i32[c4];
                            alo = v30_dp4a_s8(w4, sh_err_c_lo[c4], alo);
                            ahi = v30_dp4a_s8(w4, sh_err_c_hi[c4], ahi);
                        }
                        int32_t d_sum = (int32_t)(((int64_t)ahi << 8) + (int64_t)alo);
                        dj += v28_shr_trunc(d_sum, 8);
                    }
                    if (want_dfa) {
                        /* Exact byte-split __dp4a DFA fixed-random broadcast (0 weight transport!) */
                        const int32_t *bo_i32 = (const int32_t *)(B_ul + (int64_t)j * 256);
                        int32_t blo = 0, bhi = 0;
                        #pragma unroll 8
                        for (int32_t c4 = 0; c4 < 64; c4++) {
                            int32_t b4 = bo_i32[c4];
                            blo = v30_dp4a_s8(b4, sh_err_c_lo[c4], blo);
                            bhi = v30_dp4a_s8(b4, sh_err_c_hi[c4], bhi);
                        }
                        int32_t b_sum = (int32_t)(((int64_t)bhi << 8) + (int64_t)blo);
                        dj += (dfa_rsh > 0) ? v28_shr_trunc(b_sum, dfa_rsh) : b_sum;
                    }

                    if (do_head_ul && do_s2 && H_s2 > 0 && j >= s2_off) {
                        const int8_t *ww = Wow_ul + (int64_t)(j - s2_off) * V_wrd + coff;
                        int32_t dw = 0;
                        for (int32_t m = 0; m < Mc; m++) dw += sh_err_w[m] * (int32_t)ww[m];
                        dj += v28_shr_trunc(dw, s2_cred_rsh);
                    }

                    int32_t duj = v28_clamp_i32(v28_shr_trunc(dj * (int32_t)ud_blk[(int64_t)ul * H + j], 8), -512, 512);
                    du_out[j] = (int16_t)duj;

                    int32_t ts = j / Hz;
                    my_dg[ts] += v28_shr_trunc(dj * (int32_t)gd_blk[(int64_t)ul * H + j], 8);
                }
                for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                    int32_t ws = v30_warp_sum_i32(my_dg[ts]);
                    if (lane == 0 && ws != 0) atomicAdd(&sh_dg_sum[ts], ws);
                }
                __syncthreads();
                if (tid < V30_ZONES) {
                    buf_Dg[((int64_t)ul * K_cap + pos) * V30_ZONES + tid] =
                        (int16_t)v28_clamp_i32(v28_shr_trunc(sh_dg_sum[tid], gd_rsh), -512, 512);
                }
            }
        }

        /* --- Causal Register-Resident Bipolar-Delta Fast-Weight Write AFTER scoring y_tok --- */
        if (do_mem) {
            if (warp < n_mem_heads) {
                int32_t h = warp;
                uint32_t ku = sh_mem_keys[h];
                uint32_t vu = tok_val_u32[(int64_t)(h & 3) * V_wrd + y_tok];
                int32_t dmode = v30_mem_decay_mode(h);
                int32_t bsh   = v30_mem_beta_sh(h);
                int32_t is_spec = (h == 1 || h == 2 || h == 5 || h == 8 || h == 9 || h == 10 || h == 13);
                int32_t acc = 0;
                #pragma unroll
                for (int j = 0; j < 32; j++) {
                    int16_t dv = v30_apply_decay(reg_S0[j], dmode);
                    reg_S0[j] = dv;
                    acc += ((ku >> j) & 1u) ? (int32_t)dv : -(int32_t)dv;
                }
                int32_t pred = v28_shr_trunc(acc, 5);
                int32_t target = ((vu >> lane) & 1u) ? 256 : -256;
                int32_t d = (delta_mode == 0) ? v28_shr_trunc(target, bsh + 1)
                          : (delta_mode == 1) ? v28_shr_trunc(target - pred, bsh)
                          : v28_shr_trunc(target - (is_spec ? v28_shr_trunc(pred, 1) : v28_shr_trunc(pred, 2)), bsh + 1);
                if (d != 0) {
                    #pragma unroll
                    for (int j = 0; j < 32; j++) {
                        int32_t nv = (int32_t)reg_S0[j] + (((ku >> j) & 1u) ? d : -d);
                        reg_S0[j] = v28_clamp_i16(nv, -2048, 2048);
                    }
                }
            }
            if (warp + 8 < n_mem_heads) {
                int32_t h = warp + 8;
                uint32_t ku = sh_mem_keys[h];
                uint32_t vu = tok_val_u32[(int64_t)(h & 3) * V_wrd + y_tok];
                int32_t dmode = v30_mem_decay_mode(h);
                int32_t bsh   = v30_mem_beta_sh(h);
                int32_t is_spec = (h == 1 || h == 2 || h == 5 || h == 8 || h == 9 || h == 10 || h == 13);
                int32_t acc = 0;
                #pragma unroll
                for (int j = 0; j < 32; j++) {
                    int16_t dv = v30_apply_decay(reg_S1[j], dmode);
                    reg_S1[j] = dv;
                    acc += ((ku >> j) & 1u) ? (int32_t)dv : -(int32_t)dv;
                }
                int32_t pred = v28_shr_trunc(acc, 5);
                int32_t target = ((vu >> lane) & 1u) ? 256 : -256;
                int32_t d = (delta_mode == 0) ? v28_shr_trunc(target, bsh + 1)
                          : (delta_mode == 1) ? v28_shr_trunc(target - pred, bsh)
                          : v28_shr_trunc(target - (is_spec ? v28_shr_trunc(pred, 1) : v28_shr_trunc(pred, 2)), bsh + 1);
                if (d != 0) {
                    #pragma unroll
                    for (int j = 0; j < 32; j++) {
                        int32_t nv = (int32_t)reg_S1[j] + (((ku >> j) & 1u) ? d : -d);
                        reg_S1[j] = v28_clamp_i16(nv, -2048, 2048);
                    }
                }
            }
        }

        rec_act = 1;
        __syncthreads();
    }

    /* Flush tiny chunk-local scalars once per chunk (1 atomicAdd per chunk!) */
    if (train_0 && sh_Ab_c[tid] != 0) atomicAdd(&d_Ab_c[tid], sh_Ab_c[tid]);
    if (do_mem && tid < n_mem_heads) {
        if (sh_Amemc[tid] != 0) atomicAdd(&d_A_memc[tid], sh_Amemc[tid]);
        if (sh_Amemw[tid] != 0) atomicAdd(&d_A_memw[tid], sh_Amemw[tid]);
    }
}

/* -------------------------------------------------------------------------
 * 8. Fast Hardware __dp4a Streaming Inference Kernel (1 Block per Segment)
 * ------------------------------------------------------------------------- */
__global__ void v30_cuda_eval_segments_kernel(
    int32_t         n_segs,
    const int32_t  *seg_starts,
    const int32_t  *seg_ends,
    const uint16_t *ids,
    const uint16_t *feat_table,
    const uint32_t *tok_key_u32,
    const uint32_t *cls_key_u32,
    const uint32_t *tok_val_u32,
    const uint16_t *cls_val_u16,
    const uint16_t *wrd_val_u16,
    const uint8_t  *tok_to_cls,
    const uint16_t *cls_off,
    const uint64_t *wrd_off,
    int32_t         K_in,
    int32_t         N_in,
    int32_t         V_wrd,
    int32_t         n_layers,
    int32_t         eval_layers,
    int32_t         H,
    int32_t         H_s2,
    int32_t         use_tok_emb,
    int32_t         n_mem_heads,
    int32_t         delta_mode,
    int32_t         in_u_sh,
    int32_t         in_g_rsh,
    int32_t         rec_u_rsh,
    int32_t         rec_g_rsh,
    int32_t         up_u_rsh,
    int32_t         up_g_rsh,
    int32_t         out_cls_rsh,
    int32_t         out_wrd_rsh,
    const int8_t   *Wuin8,    const int8_t  *Wgin8,
    const int8_t   *Wtoku8,   const int8_t  *Wtokg8,
    const int8_t   *Wup8_T,   const int8_t  *Wgup8_T,
    const int8_t   *Wurec8_T, const int8_t  *Wgrec8,
    const int32_t  *bu_e,     const int32_t *bg_e,
    const int8_t   *Wocls8_T, const int8_t  *Wowrd8_T,
    const int32_t  *bc_e,     const int32_t *bw_e,
    const int8_t   *Wmc8,     const int8_t  *Wmw8,
    int32_t        *st_m,     /* [n_segs, L, H] */
    int8_t         *st_s,     /* [n_segs, L, H] */
    int32_t        *out_cls,  /* [N, 256] */
    int32_t        *out_wrd,  /* [wrd_off[N]] */
    int32_t         use_tern, /* 0=v30 int4, 1=deadband T_thr */
    const int16_t  *T_thr     /* [L, H] or NULL when use_tern == 0 */
) {
    int32_t si = (int32_t)blockIdx.x;
    if (si >= n_segs) return;
    int32_t tid  = (int32_t)threadIdx.x;
    int32_t warp = tid >> 5;
    int32_t lane = tid & 31;

    int32_t s0 = seg_starts[si];
    int32_t s1 = seg_ends[si];
    const int32_t Hz = H / V30_ZONES;
    const int32_t s2_off = H - H_s2;
    const int32_t H4 = H >> 2;
    const int32_t has_s2 = (out_wrd != NULL && wrd_off != NULL && bw_e != NULL);
    const int32_t do_mem = (n_mem_heads > 0 && eval_layers == n_layers &&
                            tok_key_u32 != NULL && cls_key_u32 != NULL &&
                            tok_val_u32 != NULL && cls_val_u16 != NULL && wrd_val_u16 != NULL);

    __shared__ int32_t  sh_s_prev_i32[V30_MAX_H / 4];
    __shared__ int32_t  sh_s_lo_i32[V30_MAX_H / 4];
    __shared__ int32_t  sh_s_cur_i32[V30_MAX_H / 4];
    __shared__ int32_t  sh_oc[256];
    __shared__ int32_t  sh_ow[128];
    __shared__ int32_t  sh_act_in[32];
    __shared__ int32_t  sh_nin;
    __shared__ int32_t  sh_g_rec[V30_ZONES];
    __shared__ int32_t  sh_in_g[V30_ZONES];
    __shared__ int32_t  sh_alpha[V30_ZONES];
    __shared__ uint32_t sh_mem_keys[V30_MAX_MEM_H];
    __shared__ uint32_t sh_r_act[V30_MAX_MEM_H];
    __shared__ int8_t   sh_r_mem[V30_MAX_MEM_H][V30_MEM_D];

    int8_t *sh_s_prev = (int8_t *)sh_s_prev_i32;
    int8_t *sh_s_lo   = (int8_t *)sh_s_lo_i32;
    int8_t *sh_s_cur  = (int8_t *)sh_s_cur_i32;

    int32_t *m_seg = st_m + (int64_t)si * n_layers * H;
    int8_t  *s_seg = st_s + (int64_t)si * n_layers * H;

    int16_t reg_S0[32], reg_S1[32];
    if (do_mem) {
        #pragma unroll
        for (int j = 0; j < 32; j++) { reg_S0[j] = 0; reg_S1[j] = 0; }
    }

    for (int32_t l = 0; l < eval_layers; l++) {
        for (int32_t j = tid; j < H; j += 256) {
            m_seg[(int64_t)l * H + j] = 0;
            s_seg[(int64_t)l * H + j] = 0;
        }
    }
    /* Zero output at segment start token s0 */
    out_cls[(int64_t)s0 * 256 + tid] = 0;
    if (has_s2) {
        uint64_t w0 = wrd_off[s0], w1 = wrd_off[s0 + 1];
        for (uint64_t wi = w0 + (uint64_t)tid; wi < w1; wi += 256ULL) out_wrd[wi] = 0;
    }
    __syncthreads();

    int32_t rec_act = 0;
    for (int32_t t = s0 + 1; t < s1; t++) {
        uint16_t x_tok = ids[t - 1];
        uint16_t x_t2  = (t - 2 >= s0) ? ids[t - 2] : 0u;
        uint16_t x_t3  = (t - 3 >= s0) ? ids[t - 3] : 0u;
        uint16_t y_tok = ids[t];
        int32_t  y_c   = (int32_t)tok_to_cls[y_tok];
        uint16_t coff  = cls_off[y_c];
        int32_t  Mc    = (int32_t)(cls_off[y_c + 1] - coff);
        int32_t  do_s2 = (has_s2 && Mc > 1 && Mc <= 128);

        if (tid == 0) {
            int32_t nin = 0;
            const uint16_t *ft = feat_table + (int64_t)x_tok * K_in;
            for (int32_t k = 0; k < K_in; k++) {
                uint16_t fid = ft[k];
                if (fid != 0xFFFFu && (int32_t)fid < N_in) sh_act_in[nin++] = (int32_t)fid;
            }
            sh_nin = nin;
        }
        sh_oc[tid] = bc_e[tid];
        if (do_s2 && tid < Mc) sh_ow[tid] = bw_e[coff + tid];
        else if (has_s2 && !do_s2) {
            uint64_t w0 = wrd_off[t], w1 = wrd_off[t + 1];
            for (uint64_t wi = w0 + (uint64_t)tid; wi < w1; wi += 256ULL) out_wrd[wi] = 0;
        }
        __syncthreads();

        for (int32_t l = 0; l < eval_layers; l++) {
            for (int32_t j = tid; j < H; j += 256) {
                sh_s_prev[j] = s_seg[(int64_t)l * H + j];
                if (l >= 1) sh_s_lo[j] = s_seg[(int64_t)(l - 1) * H + j];
            }
            if (tid < V30_ZONES) { sh_g_rec[tid] = 0; sh_in_g[tid] = 0; }
            __syncthreads();

            if (rec_act) {
                const int32_t *Wgrec_i32 = (const int32_t *)(Wgrec8 + (int64_t)l * H);
                int32_t my_g[4] = {0, 0, 0, 0};
                for (int32_t j4 = tid; j4 < H4; j4 += 256) {
                    int32_t ts = (j4 << 2) / Hz;
                    my_g[ts] = v30_dp4a_s8(sh_s_prev_i32[j4], Wgrec_i32[j4], my_g[ts]);
                }
                for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                    int32_t ws = v30_warp_sum_i32(my_g[ts]);
                    if (lane == 0 && ws != 0) atomicAdd(&sh_g_rec[ts], ws);
                }
            }
            if (l == 0) {
                if (tid < V30_ZONES) {
                    int32_t acc = 0;
                    for (int32_t a = 0; a < sh_nin; a++) acc += (int32_t)Wgin8[(int64_t)sh_act_in[a] * V30_ZONES + tid];
                    if (use_tok_emb) acc += (int32_t)Wtokg8[(int64_t)x_tok * V30_ZONES + tid];
                    sh_in_g[tid] = acc;
                }
            } else {
                const int8_t *Wgup_T_l = Wgup8_T + (int64_t)(l - 1) * V30_ZONES * H;
                int32_t my_ig[4] = {0, 0, 0, 0};
                for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                    const int32_t *wg_i32 = (const int32_t *)(Wgup_T_l + (int64_t)ts * H);
                    int32_t acc = 0;
                    for (int32_t i4 = tid; i4 < H4; i4 += 256) acc = v30_dp4a_s8(sh_s_lo_i32[i4], wg_i32[i4], acc);
                    my_ig[ts] = v30_warp_sum_i32(acc);
                }
                if (lane == 0) {
                    for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                        if (my_ig[ts] != 0) atomicAdd(&sh_in_g[ts], my_ig[ts]);
                    }
                }
            }
            __syncthreads();

            if (tid < V30_ZONES) {
                int32_t ig = (l == 0)
                    ? ((in_g_rsh > 0) ? v28_shr_trunc(sh_in_g[tid], in_g_rsh) : sh_in_g[tid])
                    : v28_shr_trunc(sh_in_g[tid], up_g_rsh);
                int32_t ar = bg_e[(int64_t)l * V30_ZONES + tid] + v28_shr_trunc(sh_g_rec[tid], rec_g_rsh) + ig;
                sh_alpha[tid] = v28_clamp_i32((ar + 64) >> 3, 0, 16);
            }
            __syncthreads();

            const int8_t  *Wur_T_l = Wurec8_T + (int64_t)l * H * V30_HG;
            const int8_t  *Wup_T_l = (l >= 1) ? (Wup8_T + (int64_t)(l - 1) * H * H) : NULL;
            const int32_t *bu_l    = bu_e + (int64_t)l * H;
            const int32_t  nin     = sh_nin;

            for (int32_t j = tid; j < H; j += 256) {
                int32_t al = sh_alpha[j / Hz];
                int32_t rec_acc = 0;
                if (rec_act) {
                    int32_t base4 = (j & ~63) >> 2;
                    const int32_t *wu_i32 = (const int32_t *)(Wur_T_l + (int64_t)j * V30_HG);
                    #pragma unroll
                    for (int32_t p4 = 0; p4 < 16; p4++) rec_acc = v30_dp4a_s8(sh_s_prev_i32[base4 + p4], wu_i32[p4], rec_acc);
                }
                int32_t in_acc = 0;
                if (l == 0) {
                    for (int32_t a = 0; a < nin; a++) in_acc += (int32_t)Wuin8[(int64_t)sh_act_in[a] * H + j];
                    if (use_tok_emb) in_acc += ((int32_t)Wtoku8[(int64_t)x_tok * H + j]) << 1;
                } else {
                    const int32_t *wup_i32 = (const int32_t *)(Wup_T_l + (int64_t)j * H);
                    for (int32_t i4 = 0; i4 < H4; i4++) in_acc = v30_dp4a_s8(sh_s_lo_i32[i4], wup_i32[i4], in_acc);
                }
                int32_t ru = (rec_u_rsh > 0) ? v28_shr_trunc(rec_acc, rec_u_rsh) : (rec_acc << (-rec_u_rsh));
                int32_t iu = (l == 0)
                    ? ((in_u_sh >= 0) ? (in_acc << in_u_sh) : v28_shr_trunc(in_acc, -in_u_sh))
                    : v28_shr_trunc(in_acc, up_u_rsh);
                int32_t u  = v28_int_tanh_q8(bu_l[j] + ru + iu);
                int32_t mn = v28_shr4_round(al * m_seg[(int64_t)l * H + j] + (16 - al) * u);
                int8_t  sj;
                if (use_tern == 0) {
                    sj = (int8_t)v28_clamp_i32(v28_shr_trunc(mn, 5), -7, 7);
                } else {
                    int32_t ti = (int32_t)T_thr[(size_t)l * (size_t)H + (size_t)j];
                    sj = (mn > ti) ? (int8_t)1 : ((mn < -ti) ? (int8_t)-1 : (int8_t)0);
                }
                m_seg[(int64_t)l * H + j] = mn;
                s_seg[(int64_t)l * H + j] = sj;
                sh_s_cur[j] = sj;
            }
            __syncthreads();

            {
                const int32_t *woc_i32 = (const int32_t *)(Wocls8_T + ((int64_t)l * 256 + tid) * H);
                int32_t acc = 0;
                for (int32_t j4 = 0; j4 < H4; j4++) acc = v30_dp4a_s8(sh_s_cur_i32[j4], woc_i32[j4], acc);
                sh_oc[tid] += (out_cls_rsh > 0) ? v28_shr_trunc(acc, out_cls_rsh) : acc;
            }
            if (do_s2 && H_s2 > 0 && tid < Mc) {
                const int32_t *wow_i32 = (const int32_t *)(Wowrd8_T + ((int64_t)l * V_wrd + (coff + tid)) * H_s2);
                const int32_t *s2_i32  = sh_s_cur_i32 + (s2_off >> 2);
                int32_t H_s2_4 = H_s2 >> 2;
                int32_t acc = 0;
                for (int32_t k4 = 0; k4 < H_s2_4; k4++) acc = v30_dp4a_s8(s2_i32[k4], wow_i32[k4], acc);
                sh_ow[tid] += (out_wrd_rsh > 0) ? v28_shr_trunc(acc, out_wrd_rsh) : acc;
            }
            __syncthreads();
        }

        if (do_mem) {
            if (tid < n_mem_heads) {
                uint32_t k1  = tok_key_u32[x_tok];
                uint32_t k2  = tok_key_u32[x_t2];
                uint32_t k3  = tok_key_u32[x_t3];
                uint32_t kc1 = cls_key_u32[tok_to_cls[x_tok]];
                uint32_t kc2 = cls_key_u32[tok_to_cls[x_t2]];
                const int8_t *s_top = (n_layers >= 2) ? (s_seg + (int64_t)(eval_layers - 1) * H) : NULL;
                sh_mem_keys[tid] = v30_build_head_key_u32(
                    tid, k1, k2, k3, kc1, kc2, s_seg, s_top, n_layers, H
                );
                sh_r_act[tid] = 0u;
            }
            __syncthreads();

            if (warp < n_mem_heads) {
                uint32_t ku = sh_mem_keys[warp];
                int32_t acc = 0;
                #pragma unroll
                for (int j = 0; j < 32; j++) acc += ((ku >> j) & 1u) ? (int32_t)reg_S0[j] : -(int32_t)reg_S0[j];
                int32_t rq = v28_clamp_i32(v28_shr_trunc(v28_shr_trunc(acc, 5), 5), -7, 7);
                sh_r_mem[warp][lane] = (int8_t)rq;
                uint32_t nz = __ballot_sync(0xFFFFFFFFu, rq != 0);
                if (lane == 0) sh_r_act[warp] = ((nz & 0xFFFFu) ? 1u : 0u) | ((nz >> 16) ? 2u : 0u);
            }
            if (warp + 8 < n_mem_heads) {
                int32_t h1 = warp + 8;
                uint32_t ku = sh_mem_keys[h1];
                int32_t acc = 0;
                #pragma unroll
                for (int j = 0; j < 32; j++) acc += ((ku >> j) & 1u) ? (int32_t)reg_S1[j] : -(int32_t)reg_S1[j];
                int32_t rq = v28_clamp_i32(v28_shr_trunc(v28_shr_trunc(acc, 5), 5), -7, 7);
                sh_r_mem[h1][lane] = (int8_t)rq;
                uint32_t nz = __ballot_sync(0xFFFFFFFFu, rq != 0);
                if (lane == 0) sh_r_act[h1] = ((nz & 0xFFFFu) ? 1u : 0u) | ((nz >> 16) ? 2u : 0u);
            }
            __syncthreads();

            for (int32_t h = 0; h < n_mem_heads; h++) {
                int32_t cb = h & 3;
                if ((sh_r_act[h] & 2u) && Wmc8[h] != 0) {
                    int32_t sc = v30_bipolar_dot16(sh_r_mem[h] + 16, cls_val_u16[(int64_t)cb * 256 + tid]);
                    sh_oc[tid] += v28_shr_trunc((int32_t)Wmc8[h] * sc, 4);
                }
                if (do_s2 && (sh_r_act[h] & 1u) && Wmw8[h] != 0 && tid < Mc) {
                    int32_t sc = v30_bipolar_dot16(sh_r_mem[h], wrd_val_u16[(int64_t)cb * V_wrd + (coff + tid)]);
                    sh_ow[tid] += v28_shr_trunc((int32_t)Wmw8[h] * sc, 4);
                }
            }

            if (warp < n_mem_heads) {
                int32_t h = warp;
                uint32_t ku = sh_mem_keys[h];
                uint32_t vu = tok_val_u32[(int64_t)(h & 3) * V_wrd + y_tok];
                int32_t dmode = v30_mem_decay_mode(h), bsh = v30_mem_beta_sh(h);
                int32_t is_spec = (h == 1 || h == 2 || h == 5 || h == 8 || h == 9 || h == 10 || h == 13);
                int32_t acc = 0;
                #pragma unroll
                for (int j = 0; j < 32; j++) {
                    int16_t dv = v30_apply_decay(reg_S0[j], dmode);
                    reg_S0[j] = dv;
                    acc += ((ku >> j) & 1u) ? (int32_t)dv : -(int32_t)dv;
                }
                int32_t pred = v28_shr_trunc(acc, 5);
                int32_t target = ((vu >> lane) & 1u) ? 256 : -256;
                int32_t d = (delta_mode == 0) ? v28_shr_trunc(target, bsh + 1)
                          : (delta_mode == 1) ? v28_shr_trunc(target - pred, bsh)
                          : v28_shr_trunc(target - (is_spec ? v28_shr_trunc(pred, 1) : v28_shr_trunc(pred, 2)), bsh + 1);
                if (d != 0) {
                    #pragma unroll
                    for (int j = 0; j < 32; j++) {
                        reg_S0[j] = v28_clamp_i16((int32_t)reg_S0[j] + (((ku >> j) & 1u) ? d : -d), -2048, 2048);
                    }
                }
            }
            if (warp + 8 < n_mem_heads) {
                int32_t h = warp + 8;
                uint32_t ku = sh_mem_keys[h];
                uint32_t vu = tok_val_u32[(int64_t)(h & 3) * V_wrd + y_tok];
                int32_t dmode = v30_mem_decay_mode(h), bsh = v30_mem_beta_sh(h);
                int32_t is_spec = (h == 1 || h == 2 || h == 5 || h == 8 || h == 9 || h == 10 || h == 13);
                int32_t acc = 0;
                #pragma unroll
                for (int j = 0; j < 32; j++) {
                    int16_t dv = v30_apply_decay(reg_S1[j], dmode);
                    reg_S1[j] = dv;
                    acc += ((ku >> j) & 1u) ? (int32_t)dv : -(int32_t)dv;
                }
                int32_t pred = v28_shr_trunc(acc, 5);
                int32_t target = ((vu >> lane) & 1u) ? 256 : -256;
                int32_t d = (delta_mode == 0) ? v28_shr_trunc(target, bsh + 1)
                          : (delta_mode == 1) ? v28_shr_trunc(target - pred, bsh)
                          : v28_shr_trunc(target - (is_spec ? v28_shr_trunc(pred, 1) : v28_shr_trunc(pred, 2)), bsh + 1);
                if (d != 0) {
                    #pragma unroll
                    for (int j = 0; j < 32; j++) {
                        reg_S1[j] = v28_clamp_i16((int32_t)reg_S1[j] + (((ku >> j) & 1u) ? d : -d), -2048, 2048);
                    }
                }
            }
        }

        out_cls[(int64_t)t * 256 + tid] = sh_oc[tid];
        if (do_s2 && tid < Mc) out_wrd[wrd_off[t] + tid] = sh_ow[tid];
        rec_act = 1;
        __syncthreads();
    }
}

/* -------------------------------------------------------------------------
 * 9. Clean extern "C" Host Wrappers (`v30_cuda_train_deep_epoch`, `v30_cuda_eval_int8_stream`)
 * ------------------------------------------------------------------------- */
static inline int32_t v30_div_up(int64_t n, int32_t d) {
    return (int32_t)((n + (int64_t)d - 1) / (int64_t)d);
}

extern "C" int32_t v30_cuda_train_deep_epoch(
    int32_t         N_tok,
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
    const uint32_t *h_tok_key_u32,
    const uint32_t *h_cls_key_u32,
    const uint32_t *h_tok_val_u32,
    const uint16_t *h_cls_val_u16,
    const uint16_t *h_wrd_val_u16,
    int32_t         K_in,
    int32_t         N_in,
    int32_t         V_cls,
    int32_t         V_wrd,
    int32_t         n_layers,
    int32_t         H,
    int32_t         H_s2,
    int32_t         use_tok_emb,
    int32_t         n_mem_heads,
    int32_t         delta_mode,
    int32_t         local_mode,
    int32_t         active_layer,
    int32_t         in_u_sh,
    int32_t         in_g_rsh,
    int32_t         rec_u_rsh,
    int32_t         rec_g_rsh,
    int32_t         up_u_rsh,
    int32_t         up_g_rsh,
    int32_t         out_cls_rsh,
    int32_t         out_wrd_rsh,
    int32_t         s2_cred_rsh,
    int32_t         batch_chunks,
    int32_t         step_cls,
    int32_t         step_wrd,
    int32_t         step_w,
    int32_t         step_g,
    int32_t         step_tok,
    int32_t         step_mem,
    int32_t         wd_shift,
    int32_t         wd_shift_wrd,
    const int32_t  *h_exp_lut,
    int32_t         lut_len,
    /* 16 host weight arrays (in/out) */
    int16_t *h_W_u_in,    int16_t *h_W_g_in,    int16_t *h_W_tok_u,   int16_t *h_W_tok_gb,
    int16_t *h_W_up,      int16_t *h_W_g_up,    int16_t *h_W_u_rec,   int16_t *h_W_g_rec,
    int32_t *h_b_u,       int32_t *h_b_g,       int16_t *h_W_out_cls, int16_t *h_W_out_wrd,
    int32_t *h_b_cls,     int32_t *h_b_wrd,     int16_t *h_W_mem_cls, int16_t *h_W_mem_wrd,
    /* 16 host M arrays (in/out) */
    int32_t *h_M_u_in,    int32_t *h_M_g_in,    int32_t *h_M_tok_u,   int32_t *h_M_tok_gb,
    int32_t *h_M_up,      int32_t *h_M_g_up,    int32_t *h_M_u_rec,   int32_t *h_M_g_rec,
    int32_t *h_Mb_u,      int32_t *h_Mb_g,      int32_t *h_M_out_cls, int32_t *h_M_out_wrd,
    int32_t *h_Mb_cls,    int32_t *h_Mb_wrd,    int32_t *h_M_mem_cls, int32_t *h_M_mem_wrd,
    /* 16 host V arrays (in/out) */
    int32_t *h_V_u_in,    int32_t *h_V_g_in,    int32_t *h_V_tok_u,   int32_t *h_V_tok_gb,
    int32_t *h_V_up,      int32_t *h_V_g_up,    int32_t *h_V_u_rec,   int32_t *h_V_g_rec,
    int32_t *h_Vb_u,      int32_t *h_Vb_g,      int32_t *h_V_out_cls, int32_t *h_V_out_wrd,
    int32_t *h_Vb_cls,    int32_t *h_Vb_wrd,    int32_t *h_V_mem_cls, int32_t *h_V_mem_wrd,
    /* v31 Ternary-Latch ({-1, 0, +1}) Controls & Homeostasis */
    int32_t         ternary_mode,    /* 0=v30 int4, 1=deadband+homeostasis, 2=unsupported (-3) */
    int32_t         density_shift,   /* target = M >> density_shift (2->25%, 3->12.5%) */
    int32_t         t_min,           /* min threshold clamp (e.g. 2) */
    int32_t         t_max,           /* max threshold clamp (e.g. 240) */
    int16_t        *h_T_thr,         /* [L * H] or NULL when ternary_mode == 0 */
    uint64_t       *h_stats_out,     /* NULL or [4]: fires, latch_steps, dead_latches, sum_T */
    /* v32 Pure-Integer DFA Controls */
    int32_t         dfa_mode,        /* 0=off, 1=Replace, 2=Top, 3=Add, 4=All */
    int32_t         dfa_rsh,         /* right shift on (B_cls @ err_c) */
    const int8_t   *h_B_cls          /* [L * H * 256] fixed random ternary/int8 or NULL */
) {
    (void)V_cls;
    if (n_layers < 1 || n_layers > V30_MAX_L || H < 256 || H > V30_MAX_H || (H & 255) != 0) return -2;
    if (ternary_mode == 2) return -3;
    if (batch_chunks < 1) batch_chunks = 64;
    if (density_shift < 1) density_shift = 1;
    if (density_shift > 5) density_shift = 5;
    if (t_min < 1) t_min = 1;
    if (t_max < t_min) t_max = t_min;
    const int32_t use_tern = (ternary_mode == 1 && h_T_thr != NULL) ? 1 : 0;
    const int32_t track_fires = (use_tern == 1 || h_stats_out != NULL) ? 1 : 0;
    if (dfa_rsh < 0) dfa_rsh = 0;
    if (dfa_rsh > 16) dfa_rsh = 16;
    const int32_t use_dfa = (dfa_mode >= 1 && dfa_mode <= 4 && h_B_cls != NULL) ? dfa_mode : 0;

    const int32_t Hz = H / V30_ZONES;
    const int32_t n_banks = H / V30_HG;
    const int32_t end_layer = (local_mode == 0) ? active_layer : (n_layers - 1);
    const int32_t rl_lo = (local_mode == 0) ? active_layer : 0;
    const int32_t rl_hi = end_layer;
    const int32_t has_up = (n_layers > 1);
    const int32_t L_up = has_up ? (n_layers - 1) : 1;
    const int32_t L_err = (local_mode == 1) ? n_layers : 1;
    const int32_t has_s2 = ((H_s2 > 0 || n_mem_heads > 0) && h_b_wrd != NULL);
    const int32_t do_mem = (n_mem_heads > 0 && h_tok_key_u32 != NULL && h_cls_key_u32 != NULL &&
                            h_tok_val_u32 != NULL && h_cls_val_u16 != NULL && h_wrd_val_u16 != NULL &&
                            end_layer == n_layers - 1);

    const size_t sz_uin   = (size_t)N_in * (size_t)H;
    const size_t sz_gin   = (size_t)N_in * V30_ZONES;
    const size_t sz_toku  = use_tok_emb ? ((size_t)V_wrd * (size_t)H) : 1u;
    const size_t sz_tokgb = use_tok_emb ? ((size_t)V_wrd * V30_ZONES) : 1u;
    const size_t sz_up    = has_up ? ((size_t)L_up * (size_t)H * (size_t)H) : 1u;
    const size_t sz_gup   = has_up ? ((size_t)L_up * (size_t)H * V30_ZONES) : 1u;
    const size_t sz_urec  = (size_t)n_layers * (size_t)H * V30_HG;
    const size_t sz_grec  = (size_t)n_layers * (size_t)H;
    const size_t sz_bu    = (size_t)n_layers * (size_t)H;
    const size_t sz_bg    = (size_t)n_layers * V30_ZONES;
    const size_t sz_ocls  = (size_t)n_layers * (size_t)H * 256u;
    const size_t sz_owrd  = (H_s2 > 0) ? ((size_t)n_layers * (size_t)H_s2 * (size_t)V_wrd) : 1u;

    /* Sub-batch sizing: up to 128 chunks (full SM occupancy!) capped so temp VRAM stays < 1.1 GB */
    int32_t max_cid = n_chunks - 1;
    int32_t max_chunk_len = 2;
    for (int32_t i = 0; i < n_chunks; i++) {
        int32_t cid = h_chunk_order[i];
        if (cid > max_cid) max_cid = cid;
        int32_t cl = h_chunk_off[cid + 1] - h_chunk_off[cid];
        if (cl > max_chunk_len) max_chunk_len = cl;
    }
    int32_t n_chunk_off_elems = max_cid + 2;
    int32_t max_sb = (H <= 512) ? 128 : ((H <= 2048) ? 64 : 32);
    if (max_sb > batch_chunks) max_sb = batch_chunks;
    if (max_sb > n_chunks) max_sb = n_chunks;
    if (max_sb < 1) max_sb = 1;
    int32_t K_cap = ((max_sb * max_chunk_len + 31) / 32) * 32;
    if (K_cap < 32) K_cap = 32;

    /* Allocate device inputs */
    int32_t  *d_chunk_off = NULL, *d_sb_cids = NULL, *d_sb_tok_off = NULL, *d_exp_lut = NULL;
    uint16_t *d_ids = NULL, *d_cls_off = NULL, *d_feat = NULL;
    uint8_t  *d_t2c = NULL, *d_t2l = NULL;
    uint64_t *d_wrd_off = NULL;
    int16_t  *d_base_cls = NULL, *d_base_wrd = NULL;
    uint32_t *d_tk_key = NULL, *d_ck_key = NULL, *d_tk_val = NULL;
    uint16_t *d_cl_val = NULL, *d_wr_val = NULL;

    V30_CUDA_CHK(cudaMalloc(&d_chunk_off, (size_t)n_chunk_off_elems * sizeof(int32_t)));
    V30_CUDA_CHK(cudaMalloc(&d_sb_cids, (size_t)max_sb * sizeof(int32_t)));
    V30_CUDA_CHK(cudaMalloc(&d_sb_tok_off, (size_t)max_sb * sizeof(int32_t)));
    V30_CUDA_CHK(cudaMalloc(&d_ids, (size_t)N_tok * sizeof(uint16_t)));
    V30_CUDA_CHK(cudaMalloc(&d_t2c, (size_t)V_wrd));
    V30_CUDA_CHK(cudaMalloc(&d_t2l, (size_t)V_wrd));
    V30_CUDA_CHK(cudaMalloc(&d_cls_off, 257u * sizeof(uint16_t)));
    V30_CUDA_CHK(cudaMalloc(&d_feat, (size_t)V_wrd * (size_t)K_in * sizeof(uint16_t)));
    V30_CUDA_CHK(cudaMalloc(&d_exp_lut, (size_t)lut_len * sizeof(int32_t)));

    V30_CUDA_CHK(cudaMemcpy(d_chunk_off, h_chunk_off, (size_t)n_chunk_off_elems * sizeof(int32_t), cudaMemcpyHostToDevice));
    V30_CUDA_CHK(cudaMemcpy(d_ids, h_ids, (size_t)N_tok * sizeof(uint16_t), cudaMemcpyHostToDevice));
    V30_CUDA_CHK(cudaMemcpy(d_t2c, h_tok_to_cls, (size_t)V_wrd, cudaMemcpyHostToDevice));
    V30_CUDA_CHK(cudaMemcpy(d_t2l, h_tok_to_loc, (size_t)V_wrd, cudaMemcpyHostToDevice));
    V30_CUDA_CHK(cudaMemcpy(d_cls_off, h_cls_off, 257u * sizeof(uint16_t), cudaMemcpyHostToDevice));
    V30_CUDA_CHK(cudaMemcpy(d_feat, h_feat_table, (size_t)V_wrd * (size_t)K_in * sizeof(uint16_t), cudaMemcpyHostToDevice));
    V30_CUDA_CHK(cudaMemcpy(d_exp_lut, h_exp_lut, (size_t)lut_len * sizeof(int32_t), cudaMemcpyHostToDevice));

    if (h_base_cls != NULL) {
        V30_CUDA_CHK(cudaMalloc(&d_base_cls, (size_t)N_tok * 256u * sizeof(int16_t)));
        V30_CUDA_CHK(cudaMemcpy(d_base_cls, h_base_cls, (size_t)N_tok * 256u * sizeof(int16_t), cudaMemcpyHostToDevice));
    }
    if (h_base_wrd != NULL && h_wrd_off != NULL) {
        size_t bw_n = (size_t)h_wrd_off[N_tok];
        V30_CUDA_CHK(cudaMalloc(&d_wrd_off, (size_t)(N_tok + 1) * sizeof(uint64_t)));
        V30_CUDA_CHK(cudaMemcpy(d_wrd_off, h_wrd_off, (size_t)(N_tok + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice));
        V30_CUDA_CHK(cudaMalloc(&d_base_wrd, (bw_n > 0 ? bw_n : 1u) * sizeof(int16_t)));
        if (bw_n > 0) V30_CUDA_CHK(cudaMemcpy(d_base_wrd, h_base_wrd, bw_n * sizeof(int16_t), cudaMemcpyHostToDevice));
    }
    if (do_mem) {
        V30_CUDA_CHK(cudaMalloc(&d_tk_key, (size_t)V_wrd * sizeof(uint32_t)));
        V30_CUDA_CHK(cudaMalloc(&d_ck_key, 256u * sizeof(uint32_t)));
        V30_CUDA_CHK(cudaMalloc(&d_tk_val, 4u * (size_t)V_wrd * sizeof(uint32_t)));
        V30_CUDA_CHK(cudaMalloc(&d_cl_val, 4u * 256u * sizeof(uint16_t)));
        V30_CUDA_CHK(cudaMalloc(&d_wr_val, 4u * (size_t)V_wrd * sizeof(uint16_t)));
        V30_CUDA_CHK(cudaMemcpy(d_tk_key, h_tok_key_u32, (size_t)V_wrd * sizeof(uint32_t), cudaMemcpyHostToDevice));
        V30_CUDA_CHK(cudaMemcpy(d_ck_key, h_cls_key_u32, 256u * sizeof(uint32_t), cudaMemcpyHostToDevice));
        V30_CUDA_CHK(cudaMemcpy(d_tk_val, h_tok_val_u32, 4u * (size_t)V_wrd * sizeof(uint32_t), cudaMemcpyHostToDevice));
        V30_CUDA_CHK(cudaMemcpy(d_cl_val, h_cls_val_u16, 4u * 256u * sizeof(uint16_t), cudaMemcpyHostToDevice));
        V30_CUDA_CHK(cudaMemcpy(d_wr_val, h_wrd_val_u16, 4u * (size_t)V_wrd * sizeof(uint16_t), cudaMemcpyHostToDevice));
    }

    /* Allocate 16 weights + shadows + transposed shadows + M + V + Acc */
    int16_t *d_Wuin=NULL, *d_Wgin=NULL, *d_Wtoku=NULL, *d_Wtokgb=NULL, *d_Wup=NULL, *d_Wgup=NULL, *d_Wurec=NULL, *d_Wgrec=NULL, *d_Wocls=NULL, *d_Wowrd=NULL, *d_Wmc=NULL, *d_Wmw=NULL;
    int32_t *d_bu=NULL, *d_bg=NULL, *d_bc=NULL, *d_bw=NULL;
    int8_t  *d_Wuin8=NULL, *d_Wgin8=NULL, *d_Wtoku8=NULL, *d_Wtokg8=NULL, *d_Wup8=NULL, *d_Wup8T=NULL, *d_Wgup8=NULL, *d_Wgup8T=NULL;
    int8_t  *d_Wurec8=NULL, *d_Wurec8T=NULL, *d_Wgrec8=NULL, *d_Wocls8=NULL, *d_Wocls8T=NULL, *d_Wowrd8=NULL, *d_Wowrd8T=NULL, *d_Wmc8=NULL, *d_Wmw8=NULL;
    int32_t *d_bue=NULL, *d_bge=NULL, *d_bce=NULL, *d_bwe=NULL;
    int32_t *d_Muin=NULL, *d_Mgin=NULL, *d_Mtoku=NULL, *d_Mtokgb=NULL, *d_Mup=NULL, *d_Mgup=NULL, *d_Murec=NULL, *d_Mgrec=NULL, *d_Mbu=NULL, *d_Mbg=NULL, *d_Mocls=NULL, *d_Mowrd=NULL, *d_Mbc=NULL, *d_Mbw=NULL, *d_Mmc=NULL, *d_Mmw=NULL;
    int32_t *d_Vuin=NULL, *d_Vgin=NULL, *d_Vtoku=NULL, *d_Vtokgb=NULL, *d_Vup=NULL, *d_Vgup=NULL, *d_Vurec=NULL, *d_Vgrec=NULL, *d_Vbu=NULL, *d_Vbg=NULL, *d_Vocls=NULL, *d_Vowrd=NULL, *d_Vbc=NULL, *d_Vbw=NULL, *d_Vmc=NULL, *d_Vmw=NULL;
    int32_t *d_Auin=NULL, *d_Agin=NULL, *d_Atoku=NULL, *d_Atokgb=NULL, *d_Aup=NULL, *d_Agup=NULL, *d_Aurec=NULL, *d_Agrec=NULL, *d_Abu=NULL, *d_Abg=NULL, *d_Aocls=NULL, *d_Aowrd=NULL, *d_Abc=NULL, *d_Abw=NULL, *d_Amc=NULL, *d_Amw=NULL;

#define ALLOC_W16(dp, hp, sz) do { \
    V30_CUDA_CHK(cudaMalloc(&(dp), (sz) * sizeof(int16_t))); \
    V30_CUDA_CHK(cudaMemcpy((dp), (hp), (sz) * sizeof(int16_t), cudaMemcpyHostToDevice)); \
} while (0)
#define ALLOC_I32(dp, hp, sz) do { \
    V30_CUDA_CHK(cudaMalloc(&(dp), (sz) * sizeof(int32_t))); \
    V30_CUDA_CHK(cudaMemcpy((dp), (hp), (sz) * sizeof(int32_t), cudaMemcpyHostToDevice)); \
} while (0)
#define ALLOC_Z32(dp, sz) do { \
    V30_CUDA_CHK(cudaMalloc(&(dp), (sz) * sizeof(int32_t))); \
    V30_CUDA_CHK(cudaMemset((dp), 0, (sz) * sizeof(int32_t))); \
} while (0)

    ALLOC_W16(d_Wuin, h_W_u_in, sz_uin);     ALLOC_W16(d_Wgin, h_W_g_in, sz_gin);
    ALLOC_W16(d_Wtoku, h_W_tok_u, sz_toku);  ALLOC_W16(d_Wtokgb, h_W_tok_gb, sz_tokgb);
    ALLOC_W16(d_Wup, h_W_up, sz_up);         ALLOC_W16(d_Wgup, h_W_g_up, sz_gup);
    ALLOC_W16(d_Wurec, h_W_u_rec, sz_urec);  ALLOC_W16(d_Wgrec, h_W_g_rec, sz_grec);
    ALLOC_I32(d_bu, h_b_u, sz_bu);           ALLOC_I32(d_bg, h_b_g, sz_bg);
    ALLOC_W16(d_Wocls, h_W_out_cls, sz_ocls);ALLOC_W16(d_Wowrd, h_W_out_wrd, sz_owrd);
    ALLOC_I32(d_bc, h_b_cls, 256u);          ALLOC_I32(d_bw, h_b_wrd, (size_t)V_wrd);
    ALLOC_W16(d_Wmc, h_W_mem_cls, 16u);      ALLOC_W16(d_Wmw, h_W_mem_wrd, 16u);

    ALLOC_I32(d_Muin, h_M_u_in, sz_uin);     ALLOC_I32(d_Mgin, h_M_g_in, sz_gin);
    ALLOC_I32(d_Mtoku, h_M_tok_u, sz_toku);  ALLOC_I32(d_Mtokgb, h_M_tok_gb, sz_tokgb);
    ALLOC_I32(d_Mup, h_M_up, sz_up);         ALLOC_I32(d_Mgup, h_M_g_up, sz_gup);
    ALLOC_I32(d_Murec, h_M_u_rec, sz_urec);  ALLOC_I32(d_Mgrec, h_M_g_rec, sz_grec);
    ALLOC_I32(d_Mbu, h_Mb_u, sz_bu);         ALLOC_I32(d_Mbg, h_Mb_g, sz_bg);
    ALLOC_I32(d_Mocls, h_M_out_cls, sz_ocls);ALLOC_I32(d_Mowrd, h_M_out_wrd, sz_owrd);
    ALLOC_I32(d_Mbc, h_Mb_cls, 256u);        ALLOC_I32(d_Mbw, h_Mb_wrd, (size_t)V_wrd);
    ALLOC_I32(d_Mmc, h_M_mem_cls, 16u);      ALLOC_I32(d_Mmw, h_M_mem_wrd, 16u);

    ALLOC_I32(d_Vuin, h_V_u_in, sz_uin);     ALLOC_I32(d_Vgin, h_V_g_in, sz_gin);
    ALLOC_I32(d_Vtoku, h_V_tok_u, sz_toku);  ALLOC_I32(d_Vtokgb, h_V_tok_gb, sz_tokgb);
    ALLOC_I32(d_Vup, h_V_up, sz_up);         ALLOC_I32(d_Vgup, h_V_g_up, sz_gup);
    ALLOC_I32(d_Vurec, h_V_u_rec, sz_urec);  ALLOC_I32(d_Vgrec, h_V_g_rec, sz_grec);
    ALLOC_I32(d_Vbu, h_Vb_u, sz_bu);         ALLOC_I32(d_Vbg, h_Vb_g, sz_bg);
    ALLOC_I32(d_Vocls, h_V_out_cls, sz_ocls);ALLOC_I32(d_Vowrd, h_V_out_wrd, sz_owrd);
    ALLOC_I32(d_Vbc, h_Vb_cls, 256u);        ALLOC_I32(d_Vbw, h_Vb_wrd, (size_t)V_wrd);
    ALLOC_I32(d_Vmc, h_V_mem_cls, 16u);      ALLOC_I32(d_Vmw, h_V_mem_wrd, 16u);

    ALLOC_Z32(d_Auin, sz_uin);     ALLOC_Z32(d_Agin, sz_gin);
    ALLOC_Z32(d_Atoku, sz_toku);   ALLOC_Z32(d_Atokgb, sz_tokgb);
    ALLOC_Z32(d_Aup, sz_up);       ALLOC_Z32(d_Agup, sz_gup);
    ALLOC_Z32(d_Aurec, sz_urec);   ALLOC_Z32(d_Agrec, sz_grec);
    ALLOC_Z32(d_Abu, sz_bu);       ALLOC_Z32(d_Abg, sz_bg);
    ALLOC_Z32(d_Aocls, sz_ocls);   ALLOC_Z32(d_Aowrd, sz_owrd);
    ALLOC_Z32(d_Abc, 256u);        ALLOC_Z32(d_Abw, (size_t)V_wrd);
    ALLOC_Z32(d_Amc, 16u);         ALLOC_Z32(d_Amw, 16u);

    V30_CUDA_CHK(cudaMalloc(&d_Wuin8, sz_uin));      V30_CUDA_CHK(cudaMalloc(&d_Wgin8, sz_gin));
    V30_CUDA_CHK(cudaMalloc(&d_Wtoku8, sz_toku));    V30_CUDA_CHK(cudaMalloc(&d_Wtokg8, sz_tokgb));
    V30_CUDA_CHK(cudaMalloc(&d_Wup8, sz_up));        V30_CUDA_CHK(cudaMalloc(&d_Wup8T, sz_up));
    V30_CUDA_CHK(cudaMalloc(&d_Wgup8, sz_gup));      V30_CUDA_CHK(cudaMalloc(&d_Wgup8T, sz_gup));
    V30_CUDA_CHK(cudaMalloc(&d_Wurec8, sz_urec));    V30_CUDA_CHK(cudaMalloc(&d_Wurec8T, sz_urec));
    V30_CUDA_CHK(cudaMalloc(&d_Wgrec8, sz_grec));
    V30_CUDA_CHK(cudaMalloc(&d_Wocls8, sz_ocls));    V30_CUDA_CHK(cudaMalloc(&d_Wocls8T, sz_ocls));
    V30_CUDA_CHK(cudaMalloc(&d_Wowrd8, sz_owrd));    V30_CUDA_CHK(cudaMalloc(&d_Wowrd8T, sz_owrd));
    V30_CUDA_CHK(cudaMalloc(&d_Wmc8, 16u));          V30_CUDA_CHK(cudaMalloc(&d_Wmw8, 16u));
    V30_CUDA_CHK(cudaMalloc(&d_bue, sz_bu * sizeof(int32_t)));
    V30_CUDA_CHK(cudaMalloc(&d_bge, sz_bg * sizeof(int32_t)));
    V30_CUDA_CHK(cudaMalloc(&d_bce, 256u * sizeof(int32_t)));
    V30_CUDA_CHK(cudaMalloc(&d_bwe, (size_t)V_wrd * sizeof(int32_t)));

    /* Initial quantization + transpose shadow sync */
    v30_quant_i16_to_i8_kernel<<<v30_div_up(sz_uin, 256), 256>>>(sz_uin, d_Wuin, d_Wuin8);
    v30_quant_i16_to_i8_kernel<<<v30_div_up(sz_gin, 256), 256>>>(sz_gin, d_Wgin, d_Wgin8);
    if (use_tok_emb) {
        v30_quant_i16_to_i8_kernel<<<v30_div_up(sz_toku, 256), 256>>>(sz_toku, d_Wtoku, d_Wtoku8);
        v30_quant_i16_to_i8_kernel<<<v30_div_up(sz_tokgb, 256), 256>>>(sz_tokgb, d_Wtokgb, d_Wtokg8);
    }
    if (has_up) {
        v30_quant_i16_to_i8_kernel<<<v30_div_up(sz_up, 256), 256>>>(sz_up, d_Wup, d_Wup8);
        v30_transpose_batched_i8_kernel<<<v30_div_up(sz_up, 256), 256>>>(L_up, H, H, d_Wup8, d_Wup8T);
        v30_quant_i16_to_i8_kernel<<<v30_div_up(sz_gup, 256), 256>>>(sz_gup, d_Wgup, d_Wgup8);
        v30_transpose_batched_i8_kernel<<<v30_div_up(sz_gup, 256), 256>>>(L_up, H, V30_ZONES, d_Wgup8, d_Wgup8T);
    }
    v30_quant_i16_to_i8_kernel<<<v30_div_up(sz_urec, 256), 256>>>(sz_urec, d_Wurec, d_Wurec8);
    v30_transpose_urec_i8_kernel<<<v30_div_up(sz_urec, 256), 256>>>(n_layers, H, d_Wurec8, d_Wurec8T);
    v30_quant_i16_to_i8_kernel<<<v30_div_up(sz_grec, 256), 256>>>(sz_grec, d_Wgrec, d_Wgrec8);
    v30_shift_bias_kernel<<<v30_div_up(sz_bu, 256), 256>>>(sz_bu, d_bu, d_bue, 5);
    v30_shift_bias_kernel<<<v30_div_up(sz_bg, 256), 256>>>(sz_bg, d_bg, d_bge, 6);
    v30_quant_i16_to_i8_kernel<<<v30_div_up(sz_ocls, 256), 256>>>(sz_ocls, d_Wocls, d_Wocls8);
    v30_transpose_batched_i8_kernel<<<v30_div_up(sz_ocls, 256), 256>>>(n_layers, H, 256, d_Wocls8, d_Wocls8T);
    if (H_s2 > 0) {
        v30_quant_i16_to_i8_kernel<<<v30_div_up(sz_owrd, 256), 256>>>(sz_owrd, d_Wowrd, d_Wowrd8);
        v30_transpose_batched_i8_kernel<<<v30_div_up(sz_owrd, 256), 256>>>(n_layers, H_s2, V_wrd, d_Wowrd8, d_Wowrd8T);
    }
    v30_shift_bias_kernel<<<1, 256>>>(256, d_bc, d_bce, 5);
    v30_shift_bias_kernel<<<v30_div_up(V_wrd, 256), 256>>>(V_wrd, d_bw, d_bwe, 5);
    v30_quant_i16_to_i8_kernel<<<1, 32>>>(16, d_Wmc, d_Wmc8);
    v30_quant_i16_to_i8_kernel<<<1, 32>>>(16, d_Wmw, d_Wmw8);

    /* Allocate L2-resident per-block state slab & sub-batch trace/delta buffers */
    int32_t  *d_st_m = NULL;
    int8_t   *d_st_s = NULL, *d_st_zrec = NULL, *d_st_zup = NULL;
    int16_t  *d_st_ud = NULL, *d_st_gd = NULL;
    int8_t   *d_buf_S = NULL, *d_buf_Zrec = NULL, *d_buf_Zbu = NULL, *d_buf_Zup = NULL, *d_buf_Zin = NULL;
    int16_t  *d_buf_Du = NULL, *d_buf_Dg = NULL, *d_buf_ErrC = NULL, *d_buf_ErrW = NULL;
    uint8_t  *d_buf_Yc = NULL, *d_buf_DoS2 = NULL, *d_buf_RingCnt = NULL, *d_cvis = NULL, *d_tvis = NULL;
    uint16_t *d_buf_RingId = NULL;
    uint32_t *d_buf_RingW = NULL;
    int32_t  *d_cls_cnt = NULL, *d_cls_off_t = NULL, *d_cls_cur = NULL, *d_cls_list = NULL;
    int32_t  *d_tok_cnt = NULL, *d_tok_off_t = NULL, *d_tok_cur = NULL, *d_tok_ppos = NULL;
    uint32_t *d_tok_pw = NULL;

    V30_CUDA_CHK(cudaMalloc(&d_st_m,    (size_t)max_sb * n_layers * H * sizeof(int32_t)));
    V30_CUDA_CHK(cudaMalloc(&d_st_s,    (size_t)max_sb * n_layers * H));
    V30_CUDA_CHK(cudaMalloc(&d_st_zrec, (size_t)max_sb * n_layers * H));
    V30_CUDA_CHK(cudaMalloc(&d_st_zup,  (size_t)max_sb * L_up * V30_ZONES * H));
    V30_CUDA_CHK(cudaMalloc(&d_st_ud,   (size_t)max_sb * n_layers * H * sizeof(int16_t)));
    V30_CUDA_CHK(cudaMalloc(&d_st_gd,   (size_t)max_sb * n_layers * H * sizeof(int16_t)));

    size_t sz_bS    = (size_t)n_layers * K_cap * H;
    size_t sz_bDg   = (size_t)n_layers * K_cap * V30_ZONES;
    size_t sz_bZup  = (size_t)L_up * V30_ZONES * K_cap * H;
    size_t sz_bZin  = (size_t)V30_ZONES * K_cap * N_in;
    size_t sz_bErrC = (size_t)L_err * K_cap * 256u;
    size_t sz_bErrW = (size_t)L_err * K_cap * 128u;

    V30_CUDA_CHK(cudaMalloc(&d_buf_S,       sz_bS));
    V30_CUDA_CHK(cudaMalloc(&d_buf_Du,      sz_bS * sizeof(int16_t)));
    V30_CUDA_CHK(cudaMalloc(&d_buf_Dg,      sz_bDg * sizeof(int16_t)));
    V30_CUDA_CHK(cudaMalloc(&d_buf_Zrec,    sz_bS));
    V30_CUDA_CHK(cudaMalloc(&d_buf_Zbu,     sz_bDg));
    V30_CUDA_CHK(cudaMalloc(&d_buf_Zup,     sz_bZup));
    V30_CUDA_CHK(cudaMalloc(&d_buf_Zin,     sz_bZin));
    V30_CUDA_CHK(cudaMalloc(&d_buf_ErrC,    sz_bErrC * sizeof(int16_t)));
    V30_CUDA_CHK(cudaMalloc(&d_buf_ErrW,    sz_bErrW * sizeof(int16_t)));
    V30_CUDA_CHK(cudaMalloc(&d_buf_Yc,      (size_t)K_cap));
    V30_CUDA_CHK(cudaMalloc(&d_buf_DoS2,    (size_t)K_cap));
    V30_CUDA_CHK(cudaMalloc(&d_buf_RingCnt, (size_t)K_cap));
    V30_CUDA_CHK(cudaMalloc(&d_buf_RingId,  (size_t)K_cap * V30_TOK_RING * sizeof(uint16_t)));
    V30_CUDA_CHK(cudaMalloc(&d_buf_RingW,   (size_t)K_cap * V30_TOK_RING * sizeof(uint32_t)));
    V30_CUDA_CHK(cudaMalloc(&d_cvis,        256u));
    V30_CUDA_CHK(cudaMalloc(&d_tvis,        (size_t)V_wrd));
    V30_CUDA_CHK(cudaMalloc(&d_cls_cnt,     256u * sizeof(int32_t)));
    V30_CUDA_CHK(cudaMalloc(&d_cls_off_t,   257u * sizeof(int32_t)));
    V30_CUDA_CHK(cudaMalloc(&d_cls_cur,     256u * sizeof(int32_t)));
    V30_CUDA_CHK(cudaMalloc(&d_cls_list,    (size_t)K_cap * sizeof(int32_t)));
    V30_CUDA_CHK(cudaMalloc(&d_tok_cnt,     (size_t)V_wrd * sizeof(int32_t)));
    V30_CUDA_CHK(cudaMalloc(&d_tok_off_t,   (size_t)(V_wrd + 1) * sizeof(int32_t)));
    V30_CUDA_CHK(cudaMalloc(&d_tok_cur,     (size_t)V_wrd * sizeof(int32_t)));
    V30_CUDA_CHK(cudaMalloc(&d_tok_ppos,    (size_t)K_cap * V30_TOK_RING * sizeof(int32_t)));
    V30_CUDA_CHK(cudaMalloc(&d_tok_pw,      (size_t)K_cap * V30_TOK_RING * sizeof(uint32_t)));

    /* v31 device thresholds & zero-atomic fire counters */
    int16_t  *d_T_thr = NULL;
    int32_t  *d_fire_cnt = NULL;
    uint64_t *d_ep_fire = NULL;
    int8_t   *d_B_cls = NULL;
    if (use_dfa > 0) {
        V30_CUDA_CHK(cudaMalloc(&d_B_cls, sz_ocls));
        V30_CUDA_CHK(cudaMemcpy(d_B_cls, h_B_cls, sz_ocls, cudaMemcpyHostToDevice));
    }
    if (use_tern == 1) {
        ALLOC_W16(d_T_thr, h_T_thr, sz_bu);
    }
    if (track_fires) {
        ALLOC_Z32(d_fire_cnt, sz_bu);
        V30_CUDA_CHK(cudaMalloc(&d_ep_fire, sz_bu * sizeof(uint64_t)));
        V30_CUDA_CHK(cudaMemset(d_ep_fire, 0, sz_bu * sizeof(uint64_t)));
    }
    uint64_t total_toks_seen = 0ULL;

    int32_t *h_sb_cids = (int32_t *)malloc((size_t)max_sb * sizeof(int32_t));
    int32_t *h_sb_off  = (int32_t *)malloc((size_t)max_sb * sizeof(int32_t));

    dim3 blk16(16, 16);

    /* --- Main Minibatch Loop --- */
    for (int32_t b0 = 0; b0 < n_chunks; b0 += batch_chunks) {
        int32_t nb = n_chunks - b0;
        if (nb > batch_chunks) nb = batch_chunks;
        int32_t mb_toks = 0;

        V30_CUDA_CHK(cudaMemset(d_cvis, 0, 256u));
        V30_CUDA_CHK(cudaMemset(d_tvis, 0, (size_t)V_wrd));

        /* Process minibatch in sub-batches of <= max_sb chunks (exact associative int32 sum!) */
        for (int32_t sb0 = 0; sb0 < nb; sb0 += max_sb) {
            int32_t sb_cnt = nb - sb0;
            if (sb_cnt > max_sb) sb_cnt = max_sb;
            int32_t K_used = 0;
            for (int32_t i = 0; i < sb_cnt; i++) {
                int32_t cid = h_chunk_order[b0 + sb0 + i];
                h_sb_cids[i] = cid;
                h_sb_off[i] = K_used;
                int32_t cl = h_chunk_off[cid + 1] - h_chunk_off[cid];
                if (cl >= 2) K_used += (cl - 1);
            }
            if (K_used == 0) continue;
            mb_toks += K_used;
            int32_t K_pad = ((K_used + 3) / 4) * 4;

            V30_CUDA_CHK(cudaMemcpy(d_sb_cids, h_sb_cids, (size_t)sb_cnt * sizeof(int32_t), cudaMemcpyHostToDevice));
            V30_CUDA_CHK(cudaMemcpy(d_sb_tok_off, h_sb_off, (size_t)sb_cnt * sizeof(int32_t), cudaMemcpyHostToDevice));

            /* Zero sparse & padded sub-batch slabs */
            if (rl_lo == 0) {
                for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                    V30_CUDA_CHK(cudaMemset(d_buf_Zin + (size_t)ts * K_cap * N_in, 0, (size_t)K_pad * N_in));
                }
            }
            if (K_pad > K_used) {
                int32_t pad_n = K_pad - K_used;
                for (int32_t l = rl_lo; l <= rl_hi; l++) {
                    V30_CUDA_CHK(cudaMemset(d_buf_S + ((size_t)l * K_cap + K_used) * H, 0, (size_t)pad_n * H));
                    V30_CUDA_CHK(cudaMemset(d_buf_Du + ((size_t)l * K_cap + K_used) * H, 0, (size_t)pad_n * H * sizeof(int16_t)));
                    V30_CUDA_CHK(cudaMemset(d_buf_Dg + ((size_t)l * K_cap + K_used) * 4u, 0, (size_t)pad_n * 4u * sizeof(int16_t)));
                    V30_CUDA_CHK(cudaMemset(d_buf_Zrec + ((size_t)l * K_cap + K_used) * H, 0, (size_t)pad_n * H));
                    V30_CUDA_CHK(cudaMemset(d_buf_Zbu + ((size_t)l * K_cap + K_used) * 4u, 0, (size_t)pad_n * 4u));
                    if (l >= 1) {
                        for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                            V30_CUDA_CHK(cudaMemset(d_buf_Zup + (((size_t)(l - 1) * V30_ZONES + ts) * K_cap + K_used) * H, 0, (size_t)pad_n * H));
                        }
                    }
                }
                for (int32_t el = 0; el < L_err; el++) {
                    V30_CUDA_CHK(cudaMemset(d_buf_ErrC + ((size_t)el * K_cap + K_used) * 256u, 0, (size_t)pad_n * 256u * sizeof(int16_t)));
                }
            }

            /* 1. Warp-Parallel __dp4a Document-Chunk Scan */
            v30_cuda_doc_scan_kernel<<<sb_cnt, 256>>>(
                sb_cnt, d_sb_cids, d_sb_tok_off, K_cap, d_chunk_off,
                d_ids, d_t2c, d_t2l, d_cls_off, d_wrd_off, d_base_cls, d_base_wrd, d_feat,
                d_tk_key, d_ck_key, d_tk_val, d_cl_val, d_wr_val,
                K_in, N_in, V_wrd, n_layers, H, H_s2, use_tok_emb, n_mem_heads, delta_mode,
                local_mode, active_layer,
                in_u_sh, in_g_rsh, rec_u_rsh, rec_g_rsh, up_u_rsh, up_g_rsh,
                out_cls_rsh, out_wrd_rsh, s2_cred_rsh, d_exp_lut, lut_len,
                d_Wuin8, d_Wgin8, d_Wtoku8, d_Wtokg8, d_Wup8T, d_Wgup8T, d_Wurec8T, d_Wgrec8,
                d_bue, d_bge, d_Wocls8, d_Wocls8T, d_Wowrd8, d_Wowrd8T, d_bce, d_bwe, d_Wmc8, d_Wmw8,
                d_st_m, d_st_s, d_st_zrec, d_st_zup, d_st_ud, d_st_gd,
                d_buf_S, d_buf_Du, d_buf_Dg, d_buf_Zrec, d_buf_Zbu, d_buf_Zup, d_buf_Zin,
                d_buf_ErrC, d_buf_ErrW, d_buf_Yc, d_buf_DoS2, d_buf_RingCnt, d_buf_RingId, d_buf_RingW,
                d_cvis, d_tvis, d_Abc, d_Amc, d_Amw,
                use_tern, d_T_thr, use_dfa, dfa_rsh, d_B_cls
            );

            /* 1b. v31 Zero-Atomic Per-Latch Fire Counting (all 0..end_layer) */
            if (track_fires) {
                for (int32_t l = 0; l <= end_layer; l++) {
                    size_t loff = (size_t)l * (size_t)H;
                    v31_cuda_count_fires_kernel<<<v30_div_up(H, 256), 256>>>(
                        H, K_used, d_buf_S + (size_t)l * K_cap * H,
                        d_fire_cnt + loff, d_ep_fire + loff
                    );
                }
            }

            /* 2. ZERO-ATOMIC Tiled __dp4a GEMMs per active layer */
            for (int32_t l = rl_lo; l <= rl_hi; l++) {
                int32_t err_slot = (local_mode == 1) ? l : 0;
                const int8_t  *S_l    = d_buf_S    + (size_t)l * K_cap * H;
                const int16_t *Du_l   = d_buf_Du   + (size_t)l * K_cap * H;
                const int16_t *Dg_l   = d_buf_Dg   + (size_t)l * K_cap * V30_ZONES;
                const int8_t  *Zrec_l = d_buf_Zrec + (size_t)l * K_cap * H;
                const int8_t  *Zbu_l  = d_buf_Zbu  + (size_t)l * K_cap * V30_ZONES;
                const int16_t *ErrC_l = d_buf_ErrC + (size_t)err_slot * K_cap * 256u;

                /* A_out_cls[l]: [H, K_pad] @ [K_pad, 256] */
                if (use_dfa != 2 || l == end_layer) {
                    dim3 g_oc(v30_div_up(256, 32), v30_div_up(H, 32));
                    v30_cuda_gemm_i8_i16_add_kernel<<<g_oc, blk16>>>(
                        H, 256, K_pad, S_l, H, ErrC_l, 256, d_Aocls + (size_t)l * H * 256u, 256
                    );
                }

                /* A_u_rec[l]: batched 64x64 bank GEMMs */
                v30_cuda_gemm_urec_banks_kernel<<<n_banks * 4, blk16>>>(
                    n_banks, K_pad, H, Zrec_l, Du_l, d_Aurec + (size_t)l * H * V30_HG
                );

                /* A_g_rec[l], Ab_u[l], Ab_g[l] */
                v30_cuda_reduce_grec_bu_kernel<<<v30_div_up(H, 256), 256>>>(
                    H, K_used, Zrec_l, Zbu_l, Du_l, Dg_l,
                    d_Agrec + (size_t)l * H, d_Abu + (size_t)l * H, d_Abg + (size_t)l * V30_ZONES
                );

                if (l == 0) {
                    /* A_u_in: 4 zone GEMMs [N_in, K_pad] @ [K_pad, Hz] */
                    dim3 g_in(v30_div_up(Hz, 32), v30_div_up(N_in, 32));
                    for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                        v30_cuda_gemm_i8_i16_add_kernel<<<g_in, blk16>>>(
                            N_in, Hz, K_pad,
                            d_buf_Zin + (size_t)ts * K_cap * N_in, N_in,
                            Du_l + (size_t)ts * Hz, H,
                            d_Auin + (size_t)ts * Hz, H
                        );
                    }
                    /* A_g_in */
                    v30_cuda_reduce_gate_z_kernel<<<v30_div_up(N_in, 256), 256>>>(
                        N_in, K_used, K_cap, d_buf_Zin, Dg_l, d_Agin
                    );
                } else {
                    /* A_up[l-1]: 4 zone GEMMs [H, K_pad] @ [K_pad, Hz] */
                    const int8_t *Zup_l = d_buf_Zup + (size_t)(l - 1) * V30_ZONES * K_cap * H;
                    dim3 g_up(v30_div_up(Hz, 32), v30_div_up(H, 32));
                    for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                        v30_cuda_gemm_i8_i16_add_kernel<<<g_up, blk16>>>(
                            H, Hz, K_pad,
                            Zup_l + (size_t)ts * K_cap * H, H,
                            Du_l + (size_t)ts * Hz, H,
                            d_Aup + (size_t)(l - 1) * H * H + (size_t)ts * Hz, H
                        );
                    }
                    /* A_g_up[l-1] */
                    v30_cuda_reduce_gate_z_kernel<<<v30_div_up(H, 256), 256>>>(
                        H, K_used, K_cap, Zup_l, Dg_l, d_Agup + (size_t)(l - 1) * H * V30_ZONES
                    );
                }
            }

            /* 3. ZERO-ATOMIC Class-Bucketed Stage-2 Reduction (`A_out_wrd` + `Ab_w`) */
            if (has_s2) {
                V30_CUDA_CHK(cudaMemset(d_cls_cnt, 0, 256u * sizeof(int32_t)));
                v30_cuda_cls_bucket_count_kernel<<<v30_div_up(K_used, 256), 256>>>(K_used, d_buf_Yc, d_buf_DoS2, d_cls_cnt);
                v30_cuda_prefix_sum_kernel<<<1, 1>>>(256, d_cls_cnt, d_cls_off_t, d_cls_cur);
                v30_cuda_cls_bucket_scatter_kernel<<<v30_div_up(K_used, 256), 256>>>(K_used, d_buf_Yc, d_buf_DoS2, d_cls_cur, d_cls_list);
                int32_t n_kt = (H_s2 > 0) ? ((H_s2 + 63) / 64) : 1;
                dim3 g_s2(256, n_kt);
                int32_t s2_lo = (use_dfa == 2) ? end_layer : rl_lo;
                v30_cuda_reduce_owrd_bucketed_kernel<<<g_s2, 256>>>(
                    s2_lo, rl_hi, H, H_s2, V_wrd, local_mode, K_cap,
                    d_cls_off, d_cls_off_t, d_cls_list, d_buf_S, d_buf_ErrW,
                    d_Aowrd, d_Abw, (rl_lo == 0) ? 1 : 0
                );
            }

            /* 4. ZERO-ATOMIC Token-Bucketed TokEmb Reduction (`A_tok_u` + `A_tok_gb`) */
            if (use_tok_emb && rl_lo == 0) {
                V30_CUDA_CHK(cudaMemset(d_tok_cnt, 0, (size_t)V_wrd * sizeof(int32_t)));
                v30_cuda_tok_bucket_count_kernel<<<v30_div_up(K_used, 256), 256>>>(K_used, d_buf_RingCnt, d_buf_RingId, d_tok_cnt);
                v30_cuda_prefix_sum_kernel<<<1, 1>>>(V_wrd, d_tok_cnt, d_tok_off_t, d_tok_cur);
                v30_cuda_tok_bucket_scatter_kernel<<<v30_div_up(K_used, 256), 256>>>(
                    K_used, d_buf_RingCnt, d_buf_RingId, d_buf_RingW, d_tok_cur, d_tok_ppos, d_tok_pw
                );
                dim3 g_tk(V_wrd, v30_div_up(H, 256));
                v30_cuda_reduce_tokemb_bucketed_kernel<<<g_tk, 256>>>(
                    V_wrd, H, d_tok_off_t, d_tok_ppos, d_tok_pw, d_buf_Du, d_buf_Dg, d_Atoku, d_Atokgb
                );
            }
        }

        /* --- Pure-Integer L1-Adam Minibatch Updates + Shadow Sync --- */
        if (rl_lo == 0) {
            v30_l1adam_i16_dense_kernel<<<v30_div_up(sz_uin, 256), 256>>>(sz_uin, d_Wuin, d_Wuin8, d_Auin, d_Muin, d_Vuin, step_w, 64, wd_shift, 8128);
            v30_l1adam_i16_dense_kernel<<<v30_div_up(sz_gin, 256), 256>>>(sz_gin, d_Wgin, d_Wgin8, d_Agin, d_Mgin, d_Vgin, step_g, 64, wd_shift, 8128);
            if (use_tok_emb) {
                v30_l1adam_tok_sparse_kernel<<<V_wrd, 256>>>(
                    V_wrd, H, d_tvis, d_Wtoku, d_Wtoku8, d_Atoku, d_Mtoku, d_Vtoku,
                    d_Wtokgb, d_Wtokg8, d_Atokgb, d_Mtokgb, d_Vtokgb, step_tok, step_g, wd_shift_wrd, wd_shift
                );
            }
            v30_l1adam_i32_dense_kernel<<<1, 256>>>(256, d_bc, d_bce, 5, d_Abc, d_Mbc, d_Vbc, step_cls, 64, 16384);
        }

        for (int32_t l = rl_lo; l <= rl_hi; l++) {
            if (l >= 1) {
                size_t off_up  = (size_t)(l - 1) * H * H;
                size_t n_up    = (size_t)H * H;
                size_t off_gup = (size_t)(l - 1) * H * V30_ZONES;
                size_t n_gup   = (size_t)H * V30_ZONES;
                v30_l1adam_i16_dense_kernel<<<v30_div_up(n_up, 256), 256>>>(n_up, d_Wup + off_up, d_Wup8 + off_up, d_Aup + off_up, d_Mup + off_up, d_Vup + off_up, step_w, 64, wd_shift, 8128);
                v30_transpose_batched_i8_kernel<<<v30_div_up(n_up, 256), 256>>>(1, H, H, d_Wup8 + off_up, d_Wup8T + off_up);
                v30_l1adam_i16_dense_kernel<<<v30_div_up(n_gup, 256), 256>>>(n_gup, d_Wgup + off_gup, d_Wgup8 + off_gup, d_Agup + off_gup, d_Mgup + off_gup, d_Vgup + off_gup, step_g, 64, wd_shift, 8128);
                v30_transpose_batched_i8_kernel<<<v30_div_up(n_gup, 256), 256>>>(1, H, V30_ZONES, d_Wgup8 + off_gup, d_Wgup8T + off_gup);
            }
            size_t off_ur = (size_t)l * H * V30_HG, n_ur = (size_t)H * V30_HG;
            size_t off_gr = (size_t)l * H;
            size_t off_bg = (size_t)l * V30_ZONES;
            size_t off_oc = (size_t)l * H * 256u, n_oc = (size_t)H * 256u;
            v30_l1adam_i16_dense_kernel<<<v30_div_up(n_ur, 256), 256>>>(n_ur, d_Wurec + off_ur, d_Wurec8 + off_ur, d_Aurec + off_ur, d_Murec + off_ur, d_Vurec + off_ur, step_w, 64, wd_shift, 8128);
            v30_transpose_urec_i8_kernel<<<v30_div_up(n_ur, 256), 256>>>(1, H, d_Wurec8 + off_ur, d_Wurec8T + off_ur);
            v30_l1adam_i16_dense_kernel<<<v30_div_up(H, 256), 256>>>(H, d_Wgrec + off_gr, d_Wgrec8 + off_gr, d_Agrec + off_gr, d_Mgrec + off_gr, d_Vgrec + off_gr, step_g, 64, wd_shift, 8128);
            v30_l1adam_i32_dense_kernel<<<v30_div_up(H, 256), 256>>>(H, d_bu + off_gr, d_bue + off_gr, 5, d_Abu + off_gr, d_Mbu + off_gr, d_Vbu + off_gr, step_w, 64, 16384);
            v30_l1adam_i32_dense_kernel<<<1, 32>>>(V30_ZONES, d_bg + off_bg, d_bge + off_bg, 6, d_Abg + off_bg, d_Mbg + off_bg, d_Vbg + off_bg, step_g, 64, 8192);
            if (use_dfa != 2 || l == end_layer) {
                v30_l1adam_i16_dense_kernel<<<v30_div_up(n_oc, 256), 256>>>(n_oc, d_Wocls + off_oc, d_Wocls8 + off_oc, d_Aocls + off_oc, d_Mocls + off_oc, d_Vocls + off_oc, step_cls, 64, wd_shift, 8128);
                v30_transpose_batched_i8_kernel<<<v30_div_up(n_oc, 256), 256>>>(1, H, 256, d_Wocls8 + off_oc, d_Wocls8T + off_oc);
            }
        }

        if (has_s2) {
            int32_t s2_lo = (use_dfa == 2) ? end_layer : rl_lo;
            v30_l1adam_s2_sparse_kernel<<<256, 256>>>(
                s2_lo, rl_hi, H_s2, V_wrd, d_cvis, d_cls_off,
                d_Wowrd, d_Wowrd8, d_Wowrd8T, d_Aowrd, d_Mowrd, d_Vowrd,
                d_bw, d_bwe, d_Abw, d_Mbw, d_Vbw, (rl_lo == 0) ? 1 : 0, step_wrd, wd_shift_wrd
            );
        }

        if (do_mem) {
            v30_l1adam_i16_dense_kernel<<<1, 32>>>(n_mem_heads, d_Wmc, d_Wmc8, d_Amc, d_Mmc, d_Vmc, step_mem, 64, 0, 8128);
            v30_l1adam_i16_dense_kernel<<<1, 32>>>(n_mem_heads, d_Wmw, d_Wmw8, d_Amw, d_Mmw, d_Vmw, step_mem, 64, 0, 8128);
        }

        /* v31 Pure-Integer Minibatch Homeostasis & Counter Reset */
        total_toks_seen += (uint64_t)mb_toks;
        if (track_fires) {
            int32_t target = mb_toks >> density_shift;
            for (int32_t l = 0; l <= end_layer; l++) {
                int32_t upd = (use_tern == 1 && l >= rl_lo && l <= rl_hi) ? 1 : 0;
                size_t loff = (size_t)l * (size_t)H;
                v31_cuda_homeostasis_kernel<<<v30_div_up(H, 256), 256>>>(
                    H, target, t_min, t_max, upd,
                    d_fire_cnt + loff, d_T_thr ? (d_T_thr + loff) : NULL
                );
            }
        }
    }

    V30_CUDA_CHK(cudaDeviceSynchronize());

    /* Copy updated weights, M, V back to host */
#define COPY_BACK_W16(hp, dp, sz) V30_CUDA_CHK(cudaMemcpy((hp), (dp), (sz) * sizeof(int16_t), cudaMemcpyDeviceToHost))
#define COPY_BACK_I32(hp, dp, sz) V30_CUDA_CHK(cudaMemcpy((hp), (dp), (sz) * sizeof(int32_t), cudaMemcpyDeviceToHost))

    COPY_BACK_W16(h_W_u_in, d_Wuin, sz_uin);     COPY_BACK_W16(h_W_g_in, d_Wgin, sz_gin);
    COPY_BACK_W16(h_W_tok_u, d_Wtoku, sz_toku);  COPY_BACK_W16(h_W_tok_gb, d_Wtokgb, sz_tokgb);
    COPY_BACK_W16(h_W_up, d_Wup, sz_up);         COPY_BACK_W16(h_W_g_up, d_Wgup, sz_gup);
    COPY_BACK_W16(h_W_u_rec, d_Wurec, sz_urec);  COPY_BACK_W16(h_W_g_rec, d_Wgrec, sz_grec);
    COPY_BACK_I32(h_b_u, d_bu, sz_bu);           COPY_BACK_I32(h_b_g, d_bg, sz_bg);
    COPY_BACK_W16(h_W_out_cls, d_Wocls, sz_ocls);COPY_BACK_W16(h_W_out_wrd, d_Wowrd, sz_owrd);
    COPY_BACK_I32(h_b_cls, d_bc, 256u);          COPY_BACK_I32(h_b_wrd, d_bw, (size_t)V_wrd);
    COPY_BACK_W16(h_W_mem_cls, d_Wmc, 16u);      COPY_BACK_W16(h_W_mem_wrd, d_Wmw, 16u);

    COPY_BACK_I32(h_M_u_in, d_Muin, sz_uin);     COPY_BACK_I32(h_M_g_in, d_Mgin, sz_gin);
    COPY_BACK_I32(h_M_tok_u, d_Mtoku, sz_toku);  COPY_BACK_I32(h_M_tok_gb, d_Mtokgb, sz_tokgb);
    COPY_BACK_I32(h_M_up, d_Mup, sz_up);         COPY_BACK_I32(h_M_g_up, d_Mgup, sz_gup);
    COPY_BACK_I32(h_M_u_rec, d_Murec, sz_urec);  COPY_BACK_I32(h_M_g_rec, d_Mgrec, sz_grec);
    COPY_BACK_I32(h_Mb_u, d_Mbu, sz_bu);         COPY_BACK_I32(h_Mb_g, d_Mbg, sz_bg);
    COPY_BACK_I32(h_M_out_cls, d_Mocls, sz_ocls);COPY_BACK_I32(h_M_out_wrd, d_Mowrd, sz_owrd);
    COPY_BACK_I32(h_Mb_cls, d_Mbc, 256u);        COPY_BACK_I32(h_Mb_wrd, d_Mbw, (size_t)V_wrd);
    COPY_BACK_I32(h_M_mem_cls, d_Mmc, 16u);      COPY_BACK_I32(h_M_mem_wrd, d_Mmw, 16u);

    COPY_BACK_I32(h_V_u_in, d_Vuin, sz_uin);     COPY_BACK_I32(h_V_g_in, d_Vgin, sz_gin);
    COPY_BACK_I32(h_V_tok_u, d_Vtoku, sz_toku);  COPY_BACK_I32(h_V_tok_gb, d_Vtokgb, sz_tokgb);
    COPY_BACK_I32(h_V_up, d_Vup, sz_up);         COPY_BACK_I32(h_V_g_up, d_Vgup, sz_gup);
    COPY_BACK_I32(h_V_u_rec, d_Vurec, sz_urec);  COPY_BACK_I32(h_V_g_rec, d_Vgrec, sz_grec);
    COPY_BACK_I32(h_Vb_u, d_Vbu, sz_bu);         COPY_BACK_I32(h_Vb_g, d_Vbg, sz_bg);
    COPY_BACK_I32(h_V_out_cls, d_Vocls, sz_ocls);COPY_BACK_I32(h_V_out_wrd, d_Vowrd, sz_owrd);
    COPY_BACK_I32(h_Vb_cls, d_Vbc, 256u);        COPY_BACK_I32(h_Vb_wrd, d_Vbw, (size_t)V_wrd);
    COPY_BACK_I32(h_V_mem_cls, d_Vmc, 16u);      COPY_BACK_I32(h_V_mem_wrd, d_Vmw, 16u);
    if (use_tern == 1) {
        COPY_BACK_W16(h_T_thr, d_T_thr, sz_bu);
    }
    if (h_stats_out != NULL) {
        uint64_t *h_epf = (uint64_t *)malloc(sz_bu * sizeof(uint64_t));
        V30_CUDA_CHK(cudaMemcpy(h_epf, d_ep_fire, sz_bu * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        uint64_t tot_f = 0ULL, dead = 0ULL, sum_t = 0ULL;
        size_t n_act_lat = (size_t)(end_layer + 1) * (size_t)H;
        for (size_t i = 0; i < n_act_lat; i++) {
            tot_f += h_epf[i];
            if (h_epf[i] == 0ULL) dead++;
        }
        if (h_T_thr != NULL) {
            for (size_t i = 0; i < sz_bu; i++) sum_t += (uint64_t)(int64_t)h_T_thr[i];
        }
        h_stats_out[0] = tot_f;
        h_stats_out[1] = total_toks_seen * (uint64_t)n_act_lat;
        h_stats_out[2] = dead;
        h_stats_out[3] = sum_t;
        free(h_epf);
    }

#undef ALLOC_W16
#undef ALLOC_I32
#undef ALLOC_Z32
#undef COPY_BACK_W16
#undef COPY_BACK_I32

    free(h_sb_cids); free(h_sb_off);
    cudaFree(d_chunk_off); cudaFree(d_sb_cids); cudaFree(d_sb_tok_off);
    cudaFree(d_ids); cudaFree(d_t2c); cudaFree(d_t2l); cudaFree(d_cls_off); cudaFree(d_feat); cudaFree(d_exp_lut);
    if (d_base_cls) cudaFree(d_base_cls);
    if (d_wrd_off)  cudaFree(d_wrd_off);
    if (d_base_wrd) cudaFree(d_base_wrd);
    if (d_tk_key)   cudaFree(d_tk_key);
    if (d_ck_key)   cudaFree(d_ck_key);
    if (d_tk_val)   cudaFree(d_tk_val);
    if (d_cl_val)   cudaFree(d_cl_val);
    if (d_wr_val)   cudaFree(d_wr_val);

    cudaFree(d_Wuin); cudaFree(d_Wgin); cudaFree(d_Wtoku); cudaFree(d_Wtokgb);
    cudaFree(d_Wup); cudaFree(d_Wgup); cudaFree(d_Wurec); cudaFree(d_Wgrec);
    cudaFree(d_bu); cudaFree(d_bg); cudaFree(d_Wocls); cudaFree(d_Wowrd);
    cudaFree(d_bc); cudaFree(d_bw); cudaFree(d_Wmc); cudaFree(d_Wmw);
    cudaFree(d_Wuin8); cudaFree(d_Wgin8); cudaFree(d_Wtoku8); cudaFree(d_Wtokg8);
    cudaFree(d_Wup8); cudaFree(d_Wup8T); cudaFree(d_Wgup8); cudaFree(d_Wgup8T);
    cudaFree(d_Wurec8); cudaFree(d_Wurec8T); cudaFree(d_Wgrec8);
    cudaFree(d_Wocls8); cudaFree(d_Wocls8T); cudaFree(d_Wowrd8); cudaFree(d_Wowrd8T);
    cudaFree(d_Wmc8); cudaFree(d_Wmw8); cudaFree(d_bue); cudaFree(d_bge); cudaFree(d_bce); cudaFree(d_bwe);
    cudaFree(d_Muin); cudaFree(d_Mgin); cudaFree(d_Mtoku); cudaFree(d_Mtokgb);
    cudaFree(d_Mup); cudaFree(d_Mgup); cudaFree(d_Murec); cudaFree(d_Mgrec);
    cudaFree(d_Mbu); cudaFree(d_Mbg); cudaFree(d_Mocls); cudaFree(d_Mowrd);
    cudaFree(d_Mbc); cudaFree(d_Mbw); cudaFree(d_Mmc); cudaFree(d_Mmw);
    cudaFree(d_Vuin); cudaFree(d_Vgin); cudaFree(d_Vtoku); cudaFree(d_Vtokgb);
    cudaFree(d_Vup); cudaFree(d_Vgup); cudaFree(d_Vurec); cudaFree(d_Vgrec);
    cudaFree(d_Vbu); cudaFree(d_Vbg); cudaFree(d_Vocls); cudaFree(d_Vowrd);
    cudaFree(d_Vbc); cudaFree(d_Vbw); cudaFree(d_Vmc); cudaFree(d_Vmw);
    cudaFree(d_Auin); cudaFree(d_Agin); cudaFree(d_Atoku); cudaFree(d_Atokgb);
    cudaFree(d_Aup); cudaFree(d_Agup); cudaFree(d_Aurec); cudaFree(d_Agrec);
    cudaFree(d_Abu); cudaFree(d_Abg); cudaFree(d_Aocls); cudaFree(d_Aowrd);
    cudaFree(d_Abc); cudaFree(d_Abw); cudaFree(d_Amc); cudaFree(d_Amw);
    cudaFree(d_st_m); cudaFree(d_st_s); cudaFree(d_st_zrec); cudaFree(d_st_zup); cudaFree(d_st_ud); cudaFree(d_st_gd);
    cudaFree(d_buf_S); cudaFree(d_buf_Du); cudaFree(d_buf_Dg); cudaFree(d_buf_Zrec); cudaFree(d_buf_Zbu);
    cudaFree(d_buf_Zup); cudaFree(d_buf_Zin); cudaFree(d_buf_ErrC); cudaFree(d_buf_ErrW);
    cudaFree(d_buf_Yc); cudaFree(d_buf_DoS2); cudaFree(d_buf_RingCnt); cudaFree(d_buf_RingId); cudaFree(d_buf_RingW);
    cudaFree(d_cvis); cudaFree(d_tvis);
    cudaFree(d_cls_cnt); cudaFree(d_cls_off_t); cudaFree(d_cls_cur); cudaFree(d_cls_list);
    cudaFree(d_tok_cnt); cudaFree(d_tok_off_t); cudaFree(d_tok_cur); cudaFree(d_tok_ppos); cudaFree(d_tok_pw);
    if (d_T_thr)    cudaFree(d_T_thr);
    if (d_fire_cnt) cudaFree(d_fire_cnt);
    if (d_ep_fire)  cudaFree(d_ep_fire);
    if (d_B_cls)    cudaFree(d_B_cls);
    return 0;
}

extern "C" int32_t v30_cuda_eval_int8_stream(
    int32_t         N,
    const uint16_t *h_ids,
    const uint8_t  *h_reset_flags,
    const uint16_t *h_feat_table,
    const uint32_t *h_tok_key_u32,
    const uint32_t *h_cls_key_u32,
    const uint32_t *h_tok_val_u32,
    const uint16_t *h_cls_val_u16,
    const uint16_t *h_wrd_val_u16,
    const uint8_t  *h_tok_to_cls,
    const uint16_t *h_cls_off,
    const uint64_t *h_wrd_off,
    int32_t         K_in,
    int32_t         N_in,
    int32_t         V_cls,
    int32_t         V_wrd,
    int32_t         n_layers,
    int32_t         eval_layers,
    int32_t         H,
    int32_t         H_s2,
    int32_t         use_tok_emb,
    int32_t         n_mem_heads,
    int32_t         delta_mode,
    int32_t         in_u_sh,
    int32_t         in_g_rsh,
    int32_t         rec_u_rsh,
    int32_t         rec_g_rsh,
    int32_t         up_u_rsh,
    int32_t         up_g_rsh,
    int32_t         out_cls_rsh,
    int32_t         out_wrd_rsh,
    const int8_t   *h_Wuin8,  const int8_t  *h_Wgin8,
    const int8_t   *h_Wtoku8, const int8_t  *h_Wtokg8,
    const int8_t   *h_Wup8,   const int8_t  *h_Wgup8,
    const int8_t   *h_Wurec8, const int8_t  *h_Wgrec8,
    const int32_t  *h_bu_e,   const int32_t *h_bg_e,
    const int8_t   *h_Wocls8, const int8_t  *h_Wowrd8,
    const int32_t  *h_bc_e,   const int32_t *h_bw_e,
    const int8_t   *h_Wmc8,   const int8_t  *h_Wmw8,
    int32_t        *h_out_cls,
    int32_t        *h_out_wrd,
    int32_t         ternary_mode,    /* 0=v30 int4, 1=deadband T_thr, 2=unsupported (-3) */
    int32_t         density_shift,   /* unused on GPU */
    const int16_t  *h_T_thr          /* [L * H] or NULL when ternary_mode != 1 */
) {
    (void)V_cls;
    (void)density_shift;
    if (ternary_mode == 2) return -3;
    if (N <= 0) return 0;
    const int32_t use_tern = (ternary_mode == 1 && h_T_thr != NULL) ? 1 : 0;
    if (eval_layers < 1) eval_layers = 1;
    if (eval_layers > n_layers) eval_layers = n_layers;

    /* Split stream cleanly on reset_flags == 1 (bit-exact with CPU eval_v30_int8_stream_c!) */
    int32_t n_segs = 1;
    if (h_reset_flags != NULL) {
        for (int32_t t = 1; t < N; t++) if (h_reset_flags[t]) n_segs++;
    }
    int32_t *h_s0 = (int32_t *)malloc((size_t)n_segs * sizeof(int32_t));
    int32_t *h_s1 = (int32_t *)malloc((size_t)n_segs * sizeof(int32_t));
    {
        int32_t si = 0, cur0 = 0;
        if (h_reset_flags != NULL) {
            for (int32_t t = 1; t < N; t++) {
                if (h_reset_flags[t]) {
                    h_s0[si] = cur0; h_s1[si] = t; si++;
                    cur0 = t;
                }
            }
        }
        h_s0[si] = cur0; h_s1[si] = N;
    }

    const int32_t has_up = (n_layers > 1);
    const int32_t L_up = has_up ? (n_layers - 1) : 1;
    const int32_t do_mem = (n_mem_heads > 0 && eval_layers == n_layers &&
                            h_tok_key_u32 != NULL && h_cls_key_u32 != NULL &&
                            h_tok_val_u32 != NULL && h_cls_val_u16 != NULL && h_wrd_val_u16 != NULL);

    const size_t sz_uin   = (size_t)N_in * (size_t)H;
    const size_t sz_gin   = (size_t)N_in * V30_ZONES;
    const size_t sz_toku  = use_tok_emb ? ((size_t)V_wrd * (size_t)H) : 1u;
    const size_t sz_tokgb = use_tok_emb ? ((size_t)V_wrd * V30_ZONES) : 1u;
    const size_t sz_up    = has_up ? ((size_t)L_up * (size_t)H * (size_t)H) : 1u;
    const size_t sz_gup   = has_up ? ((size_t)L_up * (size_t)H * V30_ZONES) : 1u;
    const size_t sz_urec  = (size_t)n_layers * (size_t)H * V30_HG;
    const size_t sz_grec  = (size_t)n_layers * (size_t)H;
    const size_t sz_bu    = (size_t)n_layers * (size_t)H;
    const size_t sz_bg    = (size_t)n_layers * V30_ZONES;
    const size_t sz_ocls  = (size_t)n_layers * (size_t)H * 256u;
    const size_t sz_owrd  = (H_s2 > 0) ? ((size_t)n_layers * (size_t)H_s2 * (size_t)V_wrd) : 1u;
    const size_t sz_wout  = (h_out_wrd != NULL && h_wrd_off != NULL) ? (size_t)h_wrd_off[N] : 0u;

    int32_t  *d_s0 = NULL, *d_s1 = NULL, *d_bue = NULL, *d_bge = NULL, *d_bce = NULL, *d_bwe = NULL;
    int32_t  *d_st_m = NULL, *d_oc = NULL, *d_ow = NULL;
    uint16_t *d_ids = NULL, *d_feat = NULL, *d_cls_off = NULL, *d_cl_val = NULL, *d_wr_val = NULL;
    uint8_t  *d_t2c = NULL;
    uint64_t *d_wrd_off = NULL;
    uint32_t *d_tk_key = NULL, *d_ck_key = NULL, *d_tk_val = NULL;
    int8_t   *d_Wuin8 = NULL, *d_Wgin8 = NULL, *d_Wtoku8 = NULL, *d_Wtokg8 = NULL;
    int8_t   *d_Wup8 = NULL, *d_Wup8T = NULL, *d_Wgup8 = NULL, *d_Wgup8T = NULL;
    int8_t   *d_Wurec8 = NULL, *d_Wurec8T = NULL, *d_Wgrec8 = NULL;
    int8_t   *d_Wocls8 = NULL, *d_Wocls8T = NULL, *d_Wowrd8 = NULL, *d_Wowrd8T = NULL;
    int8_t   *d_Wmc8 = NULL, *d_Wmw8 = NULL, *d_st_s = NULL;

    V30_CUDA_CHK(cudaMalloc(&d_s0, (size_t)n_segs * sizeof(int32_t)));
    V30_CUDA_CHK(cudaMalloc(&d_s1, (size_t)n_segs * sizeof(int32_t)));
    V30_CUDA_CHK(cudaMemcpy(d_s0, h_s0, (size_t)n_segs * sizeof(int32_t), cudaMemcpyHostToDevice));
    V30_CUDA_CHK(cudaMemcpy(d_s1, h_s1, (size_t)n_segs * sizeof(int32_t), cudaMemcpyHostToDevice));
    V30_CUDA_CHK(cudaMalloc(&d_ids, (size_t)N * sizeof(uint16_t)));
    V30_CUDA_CHK(cudaMemcpy(d_ids, h_ids, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice));
    V30_CUDA_CHK(cudaMalloc(&d_feat, (size_t)V_wrd * K_in * sizeof(uint16_t)));
    V30_CUDA_CHK(cudaMemcpy(d_feat, h_feat_table, (size_t)V_wrd * K_in * sizeof(uint16_t), cudaMemcpyHostToDevice));
    V30_CUDA_CHK(cudaMalloc(&d_t2c, (size_t)V_wrd));
    V30_CUDA_CHK(cudaMemcpy(d_t2c, h_tok_to_cls, (size_t)V_wrd, cudaMemcpyHostToDevice));
    V30_CUDA_CHK(cudaMalloc(&d_cls_off, 257u * sizeof(uint16_t)));
    V30_CUDA_CHK(cudaMemcpy(d_cls_off, h_cls_off, 257u * sizeof(uint16_t), cudaMemcpyHostToDevice));

    if (sz_wout > 0) {
        V30_CUDA_CHK(cudaMalloc(&d_wrd_off, (size_t)(N + 1) * sizeof(uint64_t)));
        V30_CUDA_CHK(cudaMemcpy(d_wrd_off, h_wrd_off, (size_t)(N + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice));
        V30_CUDA_CHK(cudaMalloc(&d_ow, sz_wout * sizeof(int32_t)));
    }
    if (do_mem) {
        V30_CUDA_CHK(cudaMalloc(&d_tk_key, (size_t)V_wrd * sizeof(uint32_t)));
        V30_CUDA_CHK(cudaMalloc(&d_ck_key, 256u * sizeof(uint32_t)));
        V30_CUDA_CHK(cudaMalloc(&d_tk_val, 4u * (size_t)V_wrd * sizeof(uint32_t)));
        V30_CUDA_CHK(cudaMalloc(&d_cl_val, 4u * 256u * sizeof(uint16_t)));
        V30_CUDA_CHK(cudaMalloc(&d_wr_val, 4u * (size_t)V_wrd * sizeof(uint16_t)));
        V30_CUDA_CHK(cudaMemcpy(d_tk_key, h_tok_key_u32, (size_t)V_wrd * sizeof(uint32_t), cudaMemcpyHostToDevice));
        V30_CUDA_CHK(cudaMemcpy(d_ck_key, h_cls_key_u32, 256u * sizeof(uint32_t), cudaMemcpyHostToDevice));
        V30_CUDA_CHK(cudaMemcpy(d_tk_val, h_tok_val_u32, 4u * (size_t)V_wrd * sizeof(uint32_t), cudaMemcpyHostToDevice));
        V30_CUDA_CHK(cudaMemcpy(d_cl_val, h_cls_val_u16, 4u * 256u * sizeof(uint16_t), cudaMemcpyHostToDevice));
        V30_CUDA_CHK(cudaMemcpy(d_wr_val, h_wrd_val_u16, 4u * (size_t)V_wrd * sizeof(uint16_t), cudaMemcpyHostToDevice));
    }

    V30_CUDA_CHK(cudaMalloc(&d_Wuin8, sz_uin));    V30_CUDA_CHK(cudaMemcpy(d_Wuin8, h_Wuin8, sz_uin, cudaMemcpyHostToDevice));
    V30_CUDA_CHK(cudaMalloc(&d_Wgin8, sz_gin));    V30_CUDA_CHK(cudaMemcpy(d_Wgin8, h_Wgin8, sz_gin, cudaMemcpyHostToDevice));
    V30_CUDA_CHK(cudaMalloc(&d_Wtoku8, sz_toku));  V30_CUDA_CHK(cudaMemcpy(d_Wtoku8, h_Wtoku8, sz_toku, cudaMemcpyHostToDevice));
    V30_CUDA_CHK(cudaMalloc(&d_Wtokg8, sz_tokgb)); V30_CUDA_CHK(cudaMemcpy(d_Wtokg8, h_Wtokg8, sz_tokgb, cudaMemcpyHostToDevice));
    V30_CUDA_CHK(cudaMalloc(&d_Wup8, sz_up));      V30_CUDA_CHK(cudaMalloc(&d_Wup8T, sz_up));
    V30_CUDA_CHK(cudaMalloc(&d_Wgup8, sz_gup));    V30_CUDA_CHK(cudaMalloc(&d_Wgup8T, sz_gup));
    if (has_up) {
        V30_CUDA_CHK(cudaMemcpy(d_Wup8, h_Wup8, sz_up, cudaMemcpyHostToDevice));
        V30_CUDA_CHK(cudaMemcpy(d_Wgup8, h_Wgup8, sz_gup, cudaMemcpyHostToDevice));
        v30_transpose_batched_i8_kernel<<<v30_div_up(sz_up, 256), 256>>>(L_up, H, H, d_Wup8, d_Wup8T);
        v30_transpose_batched_i8_kernel<<<v30_div_up(sz_gup, 256), 256>>>(L_up, H, V30_ZONES, d_Wgup8, d_Wgup8T);
    }
    V30_CUDA_CHK(cudaMalloc(&d_Wurec8, sz_urec));  V30_CUDA_CHK(cudaMalloc(&d_Wurec8T, sz_urec));
    V30_CUDA_CHK(cudaMemcpy(d_Wurec8, h_Wurec8, sz_urec, cudaMemcpyHostToDevice));
    v30_transpose_urec_i8_kernel<<<v30_div_up(sz_urec, 256), 256>>>(n_layers, H, d_Wurec8, d_Wurec8T);
    V30_CUDA_CHK(cudaMalloc(&d_Wgrec8, sz_grec));  V30_CUDA_CHK(cudaMemcpy(d_Wgrec8, h_Wgrec8, sz_grec, cudaMemcpyHostToDevice));
    V30_CUDA_CHK(cudaMalloc(&d_bue, sz_bu * sizeof(int32_t))); V30_CUDA_CHK(cudaMemcpy(d_bue, h_bu_e, sz_bu * sizeof(int32_t), cudaMemcpyHostToDevice));
    V30_CUDA_CHK(cudaMalloc(&d_bge, sz_bg * sizeof(int32_t))); V30_CUDA_CHK(cudaMemcpy(d_bge, h_bg_e, sz_bg * sizeof(int32_t), cudaMemcpyHostToDevice));
    V30_CUDA_CHK(cudaMalloc(&d_Wocls8, sz_ocls));  V30_CUDA_CHK(cudaMalloc(&d_Wocls8T, sz_ocls));
    V30_CUDA_CHK(cudaMemcpy(d_Wocls8, h_Wocls8, sz_ocls, cudaMemcpyHostToDevice));
    v30_transpose_batched_i8_kernel<<<v30_div_up(sz_ocls, 256), 256>>>(n_layers, H, 256, d_Wocls8, d_Wocls8T);
    V30_CUDA_CHK(cudaMalloc(&d_Wowrd8, sz_owrd));  V30_CUDA_CHK(cudaMalloc(&d_Wowrd8T, sz_owrd));
    if (H_s2 > 0) {
        V30_CUDA_CHK(cudaMemcpy(d_Wowrd8, h_Wowrd8, sz_owrd, cudaMemcpyHostToDevice));
        v30_transpose_batched_i8_kernel<<<v30_div_up(sz_owrd, 256), 256>>>(n_layers, H_s2, V_wrd, d_Wowrd8, d_Wowrd8T);
    }
    V30_CUDA_CHK(cudaMalloc(&d_bce, 256u * sizeof(int32_t))); V30_CUDA_CHK(cudaMemcpy(d_bce, h_bc_e, 256u * sizeof(int32_t), cudaMemcpyHostToDevice));
    V30_CUDA_CHK(cudaMalloc(&d_bwe, (size_t)V_wrd * sizeof(int32_t))); V30_CUDA_CHK(cudaMemcpy(d_bwe, h_bw_e, (size_t)V_wrd * sizeof(int32_t), cudaMemcpyHostToDevice));
    V30_CUDA_CHK(cudaMalloc(&d_Wmc8, 16u)); V30_CUDA_CHK(cudaMemcpy(d_Wmc8, h_Wmc8, 16u, cudaMemcpyHostToDevice));
    V30_CUDA_CHK(cudaMalloc(&d_Wmw8, 16u)); V30_CUDA_CHK(cudaMemcpy(d_Wmw8, h_Wmw8, 16u, cudaMemcpyHostToDevice));
    V30_CUDA_CHK(cudaMalloc(&d_st_m, (size_t)n_segs * n_layers * H * sizeof(int32_t)));
    V30_CUDA_CHK(cudaMalloc(&d_st_s, (size_t)n_segs * n_layers * H));
    V30_CUDA_CHK(cudaMalloc(&d_oc, (size_t)N * 256u * sizeof(int32_t)));
    int16_t *d_T_thr = NULL;
    if (use_tern == 1) {
        V30_CUDA_CHK(cudaMalloc(&d_T_thr, sz_bu * sizeof(int16_t)));
        V30_CUDA_CHK(cudaMemcpy(d_T_thr, h_T_thr, sz_bu * sizeof(int16_t), cudaMemcpyHostToDevice));
    }

    v30_cuda_eval_segments_kernel<<<n_segs, 256>>>(
        n_segs, d_s0, d_s1, d_ids, d_feat,
        d_tk_key, d_ck_key, d_tk_val, d_cl_val, d_wr_val,
        d_t2c, d_cls_off, d_wrd_off,
        K_in, N_in, V_wrd, n_layers, eval_layers, H, H_s2, use_tok_emb, n_mem_heads, delta_mode,
        in_u_sh, in_g_rsh, rec_u_rsh, rec_g_rsh, up_u_rsh, up_g_rsh, out_cls_rsh, out_wrd_rsh,
        d_Wuin8, d_Wgin8, d_Wtoku8, d_Wtokg8, d_Wup8T, d_Wgup8T, d_Wurec8T, d_Wgrec8,
        d_bue, d_bge, d_Wocls8T, d_Wowrd8T, d_bce, d_bwe, d_Wmc8, d_Wmw8,
        d_st_m, d_st_s, d_oc, d_ow, use_tern, d_T_thr
    );

    V30_CUDA_CHK(cudaDeviceSynchronize());
    V30_CUDA_CHK(cudaMemcpy(h_out_cls, d_oc, (size_t)N * 256u * sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (sz_wout > 0) {
        V30_CUDA_CHK(cudaMemcpy(h_out_wrd, d_ow, sz_wout * sizeof(int32_t), cudaMemcpyDeviceToHost));
    }

    free(h_s0); free(h_s1);
    cudaFree(d_s0); cudaFree(d_s1); cudaFree(d_ids); cudaFree(d_feat); cudaFree(d_t2c); cudaFree(d_cls_off);
    if (d_wrd_off) cudaFree(d_wrd_off);
    if (d_ow)      cudaFree(d_ow);
    if (d_tk_key)  cudaFree(d_tk_key);
    if (d_ck_key)  cudaFree(d_ck_key);
    if (d_tk_val)  cudaFree(d_tk_val);
    if (d_cl_val)  cudaFree(d_cl_val);
    if (d_wr_val)  cudaFree(d_wr_val);
    cudaFree(d_Wuin8); cudaFree(d_Wgin8); cudaFree(d_Wtoku8); cudaFree(d_Wtokg8);
    cudaFree(d_Wup8); cudaFree(d_Wup8T); cudaFree(d_Wgup8); cudaFree(d_Wgup8T);
    cudaFree(d_Wurec8); cudaFree(d_Wurec8T); cudaFree(d_Wgrec8);
    cudaFree(d_bue); cudaFree(d_bge); cudaFree(d_Wocls8); cudaFree(d_Wocls8T);
    cudaFree(d_Wowrd8); cudaFree(d_Wowrd8T); cudaFree(d_bce); cudaFree(d_bwe);
    cudaFree(d_Wmc8); cudaFree(d_Wmw8); cudaFree(d_st_m); cudaFree(d_st_s); cudaFree(d_oc);
    if (d_T_thr) cudaFree(d_T_thr);
    return 0;
}
