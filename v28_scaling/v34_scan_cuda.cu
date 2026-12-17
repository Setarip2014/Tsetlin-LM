/*
 * v34_scan_cuda.cu
 *
 * Fast, Triton-free native CUDA exact linear-recurrence scan for `v34_mingru_gate.py`:
 *   h[b, t, i] = a[b, t, i] * h[b, t - 1, i] + c[b, t, i],   h[b, -1, i] = h0[b, i] (or 0)
 *
 * Mapping: grid = ((H + 255) / 256, B), block = (256, 1).
 * Every warp maps to contiguous `i` inside a single batch element `b` -> 100% coalesced
 * global reads/writes when H % 32 == 0, with recurrent state `hp` / adjoint `g` in a
 * single FP32 register (zero log/exp, zero Triton/torch.compile, zero sync barriers).
 *
 * Optional `recur_q8` (fwd only, STE in bwd): rounds `h_t` to Q7 signed int8 grid
 * `clamp(nearbyintf(h_t * 127.0f), -127.0f, 127.0f) / 127.0f` after every timestep
 * to test exact int8 internal-accumulator survival over T = 512.
 *
 * Called directly from Python via ctypes with PyTorch's `current_stream().cuda_stream`.
 */

#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

static __device__ __forceinline__ float q8_clamp_unit(float x) {
    float q = rintf(x * 127.0f);
    if (q > 127.0f) q = 127.0f;
    if (q < -127.0f) q = -127.0f;
    return q * (1.0f / 127.0f);
}

__global__ void v34_scan_fwd_kernel(
    int B, int T, int H, int recur_q8,
    const float *__restrict__ a,
    const float *__restrict__ c,
    const float *__restrict__ h0,
    float *__restrict__ h
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int b = (int)blockIdx.y;
    if (i >= H || b >= B || T <= 0) return;

    size_t st_t = (size_t)H;
    size_t base = (size_t)b * (size_t)T * st_t + (size_t)i;
    float hp = (h0 != NULL) ? h0[(size_t)b * st_t + (size_t)i] : 0.0f;

    if (recur_q8) {
        for (int t = 0; t < T; t++) {
            size_t idx = base + (size_t)t * st_t;
            hp = a[idx] * hp + c[idx];
            hp = q8_clamp_unit(hp);
            h[idx] = hp;
        }
    } else {
        for (int t = 0; t < T; t++) {
            size_t idx = base + (size_t)t * st_t;
            hp = a[idx] * hp + c[idx];
            h[idx] = hp;
        }
    }
}

__global__ void v34_scan_bwd_kernel(
    int B, int T, int H,
    const float *__restrict__ a,
    const float *__restrict__ h,
    const float *__restrict__ h0,
    const float *__restrict__ dh,
    float *__restrict__ da,
    float *__restrict__ dc
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int b = (int)blockIdx.y;
    if (i >= H || b >= B || T <= 0) return;

    size_t st_t = (size_t)H;
    size_t base = (size_t)b * (size_t)T * st_t + (size_t)i;
    float g = 0.0f;

    for (int t = T - 1; t >= 0; t--) {
        size_t idx = base + (size_t)t * st_t;
        g = dh[idx] + g;
        dc[idx] = g;
        float hp = (t > 0) ? h[idx - st_t]
                           : ((h0 != NULL) ? h0[(size_t)b * st_t + (size_t)i] : 0.0f);
        da[idx] = g * hp;
        g = g * a[idx];
    }
}

extern "C" int v34_scan_fwd_cuda(
    int B, int T, int H, int recur_q8,
    const float *a, const float *c, const float *h0, float *h,
    void *stream
) {
    if (B <= 0 || T <= 0 || H <= 0) return 0;
    dim3 block(256);
    dim3 grid((unsigned int)((H + 255) / 256), (unsigned int)B);
    cudaStream_t s = (cudaStream_t)stream;
    v34_scan_fwd_kernel<<<grid, block, 0, s>>>(B, T, H, recur_q8, a, c, h0, h);
    return (int)cudaGetLastError();
}

extern "C" int v34_scan_bwd_cuda(
    int B, int T, int H,
    const float *a, const float *h, const float *h0, const float *dh,
    float *da, float *dc,
    void *stream
) {
    if (B <= 0 || T <= 0 || H <= 0) return 0;
    dim3 block(256);
    dim3 grid((unsigned int)((H + 255) / 256), (unsigned int)B);
    cudaStream_t s = (cudaStream_t)stream;
    v34_scan_bwd_kernel<<<grid, block, 0, s>>>(B, T, H, a, h, h0, dh, da, dc);
    return (int)cudaGetLastError();
}
