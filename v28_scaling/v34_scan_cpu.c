/*
 * v34_scan_cpu.c
 *
 * OpenMP C99 CPU fallback for the exact FP32 linear-recurrence scan in `v34_mingru_gate.py`
 * (FP32 oracle for the `v34` minGRU falsification gate; NOT a zero-FP Tsetlin runtime kernel).
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>

static inline float q8_clamp_unit(float x) {
    float q = nearbyintf(x * 127.0f);
    if (q > 127.0f) q = 127.0f;
    if (q < -127.0f) q = -127.0f;
    return q * (1.0f / 127.0f);
}

void v34_scan_fwd_cpu(
    int B, int T, int H, int recur_q8,
    const float *a, const float *c, const float *h0, float *h
) {
    if (B <= 0 || T <= 0 || H <= 0) return;
    #pragma omp parallel for schedule(static) if(B >= 4)
    for (int b = 0; b < B; b++) {
        size_t st_t = (size_t)H;
        size_t boff = (size_t)b * (size_t)T * st_t;
        const float *ab = a + boff;
        const float *cb = c + boff;
        float *hb = h + boff;
        if (h0 != NULL) {
            const float *h0b = h0 + (size_t)b * st_t;
            for (int i = 0; i < H; i++) {
                float v = ab[i] * h0b[i] + cb[i];
                hb[i] = recur_q8 ? q8_clamp_unit(v) : v;
            }
        } else {
            for (int i = 0; i < H; i++) {
                float v = cb[i];
                hb[i] = recur_q8 ? q8_clamp_unit(v) : v;
            }
        }
        for (int t = 1; t < T; t++) {
            const float *at = ab + (size_t)t * st_t;
            const float *ct = cb + (size_t)t * st_t;
            const float *hp = hb + (size_t)(t - 1) * st_t;
            float *ht = hb + (size_t)t * st_t;
            if (recur_q8) {
                for (int i = 0; i < H; i++) ht[i] = q8_clamp_unit(at[i] * hp[i] + ct[i]);
            } else {
                for (int i = 0; i < H; i++) ht[i] = at[i] * hp[i] + ct[i];
            }
        }
    }
}

void v34_scan_bwd_cpu(
    int B, int T, int H,
    const float *a, const float *h, const float *h0, const float *dh,
    float *da, float *dc
) {
    if (B <= 0 || T <= 0 || H <= 0) return;
    #pragma omp parallel for schedule(static) if(B >= 4)
    for (int b = 0; b < B; b++) {
        size_t st_t = (size_t)H;
        size_t boff = (size_t)b * (size_t)T * st_t;
        const float *ab = a + boff;
        const float *hb = h + boff;
        const float *dhb = dh + boff;
        float *dab = da + boff;
        float *dcb = dc + boff;
        int tl = T - 1;
        const float *dhl = dhb + (size_t)tl * st_t;
        float *dcl = dcb + (size_t)tl * st_t;
        float *dal = dab + (size_t)tl * st_t;
        if (tl > 0) {
            const float *hp = hb + (size_t)(tl - 1) * st_t;
            for (int i = 0; i < H; i++) { float g = dhl[i]; dcl[i] = g; dal[i] = g * hp[i]; }
        } else if (h0 != NULL) {
            const float *h0b = h0 + (size_t)b * st_t;
            for (int i = 0; i < H; i++) { float g = dhl[i]; dcl[i] = g; dal[i] = g * h0b[i]; }
        } else {
            for (int i = 0; i < H; i++) { dcl[i] = dhl[i]; dal[i] = 0.0f; }
        }
        for (int t = T - 2; t >= 0; t--) {
            const float *dht = dhb + (size_t)t * st_t;
            const float *an = ab + (size_t)(t + 1) * st_t;
            const float *gn = dcb + (size_t)(t + 1) * st_t;
            float *dct = dcb + (size_t)t * st_t;
            float *dat = dab + (size_t)t * st_t;
            if (t > 0) {
                const float *hp = hb + (size_t)(t - 1) * st_t;
                for (int i = 0; i < H; i++) { float g = dht[i] + an[i] * gn[i]; dct[i] = g; dat[i] = g * hp[i]; }
            } else if (h0 != NULL) {
                const float *h0b = h0 + (size_t)b * st_t;
                for (int i = 0; i < H; i++) { float g = dht[i] + an[i] * gn[i]; dct[i] = g; dat[i] = g * h0b[i]; }
            } else {
                for (int i = 0; i < H; i++) { dct[i] = dht[i] + an[i] * gn[i]; dat[i] = 0.0f; }
            }
        }
    }
}
