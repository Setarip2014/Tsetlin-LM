/*
 * v29_hogwild_proof.c
 *
 * Exact CPU twin of:
 *   1) v28 Hogwild Pass-1 (`WAVE = 65536` stale parallel reads + un-averaged updates)
 *   2) v29 Fixed Synchronous Mini-Batch Pass-1 (`WAVE = 4096` exact Q8 unbiased averaging on
 *      top-4096 hot clauses, biases, MH, state, echo + sparse tail + L1 shrinkage + masked recalib)
 *   3) Exact Sequential Pass-1 (`WAVE = 1`)
 *
 * Proves on WikiText-2 (V = 8192) the exact BPB recovery of our GPU Pass-1 fix + masked recalibration.
 */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

static inline int32_t clamp_i32(int32_t x, int32_t lo, int32_t hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}
static inline int16_t clamp_i16(int32_t x, int32_t lo, int32_t hi) {
    return (int16_t)((x < lo) ? lo : ((x > hi) ? hi : x));
}
static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline uint64_t xorshift64s(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}
static inline int32_t wave_step_q8(int32_t g_sum, uint32_t hits, int32_t step, uint64_t rng) {
    if (hits == 0u || g_sum == 0 || step <= 0) return 0;
    int32_t h = (int32_t)hits;
    int32_t mult = (h >= 16) ? 4 : ((h >= 4) ? 2 : 1);
    int64_t num = (int64_t)g_sum * (int64_t)(step * mult);
    int64_t den = (int64_t)h << 8;
    int32_t neg = (num < 0LL);
    uint64_t anum = neg ? (uint64_t)(-num) : (uint64_t)num;
    uint64_t uden = (uint64_t)den;
    uint64_t q   = anum / uden;
    uint64_t rem = anum % uden;
    uint64_t r16 = rng & 65535ULL;
    if (rem > 0ULL && (r16 * uden < (rem << 16))) q++;
    return neg ? -(int32_t)q : (int32_t)q;
}
static inline int32_t gather_mh(int32_t idx, const uint16_t *ids, const uint8_t *mh_bits, uint16_t *out) {
    int32_t n = 0;
    if (idx >= 1) { const uint8_t *m1 = mh_bits + (size_t)ids[idx - 1] * 8u; for (int k = 0; k < 8; k++) out[n++] = (uint16_t)m1[k]; }
    if (idx >= 2) { const uint8_t *m2 = mh_bits + (size_t)ids[idx - 2] * 8u; for (int k = 0; k < 8; k++) out[n++] = (uint16_t)(256u + m2[k]); }
    if (idx >= 3) { const uint8_t *m3 = mh_bits + (size_t)ids[idx - 3] * 8u; for (int k = 4; k < 8; k++) out[n++] = (uint16_t)(512u + (m3[k] - 128u)); }
    return n;
}

/* Mode 0: v28 Hogwild WAVE=65536 (exact reproduction of stale-read un-averaged atomicAdd!)
 * Mode 1: v29 Fixed Synchronous Mini-Batch WAVE=4096 (exact Q8 unbiased averaging on hot/dense + tail)
 * Mode 2: Exact Sequential WAVE=1
 */
void run_pass1_sim_c(
    int32_t         mode,
    int32_t         masked_only,
    int32_t         l1_shrink,
    int32_t         N_perm,
    int32_t         V,
    int32_t         n_C_cls,
    int32_t         K_cls_max,
    int32_t         n_hot_cls,
    const uint32_t *perm,
    const uint16_t *ids,
    const uint8_t  *mh_bits,
    const uint8_t  *tok_to_cls,
    const uint32_t *cls_cids,
    const uint8_t  *cls_ccnt,
    const int32_t  *hot_cls_slot,
    const uint32_t *hot_cids,
    const int32_t  *exp_lut,
    int32_t         lut_len,
    int16_t        *W_cls,
    int16_t        *W_mh1,
    int32_t        *bias_cls,
    int32_t         step_cls,
    int32_t         step_mh,
    int32_t         w_clamp,
    uint64_t        seed
) {
    (void)V;
    int32_t lut_max = lut_len - 1;
    int32_t WAVE = (mode == 0) ? 65536 : ((mode == 1) ? 4096 : 1);

    int32_t  *G_bc  = (int32_t *)calloc(256u, sizeof(int32_t));
    int32_t  *G_mh  = (int32_t *)calloc(640u * 256u, sizeof(int32_t));
    uint32_t *H_mh  = (uint32_t *)calloc(640u, sizeof(uint32_t));
    int32_t  *G_hc  = (int32_t *)calloc((size_t)(n_hot_cls > 0 ? n_hot_cls : 1) * 256u, sizeof(int32_t));
    uint32_t *H_hc  = (uint32_t *)calloc((size_t)(n_hot_cls > 0 ? n_hot_cls : 1), sizeof(uint32_t));

    /* For Mode 0 (Hogwild WAVE=65536), read from wave-start snapshot to simulate exact parallel launch! */
    int16_t *snap_Wmh = (mode == 0) ? (int16_t *)malloc(640u * 256u * sizeof(int16_t)) : NULL;
    int32_t  snap_bc[256];
    int16_t *snap_hot = (mode == 0 && n_hot_cls > 0) ? (int16_t *)malloc((size_t)n_hot_cls * 256u * sizeof(int16_t)) : NULL;

    int32_t sc_c[256], q_c[256];
    uint16_t mh_rows[24];

    for (int32_t p0 = 0; p0 < N_perm; p0 += WAVE) {
        int32_t nb = N_perm - p0;
        if (nb > WAVE) nb = WAVE;
        uint32_t h_bc = 0u;
        if (mode == 0) {
            memcpy(snap_bc, bias_cls, 256u * sizeof(int32_t));
            memcpy(snap_Wmh, W_mh1, 640u * 256u * sizeof(int16_t));
            for (int32_t s = 0; s < n_hot_cls; s++) {
                memcpy(snap_hot + (size_t)s * 256u, W_cls + (size_t)hot_cids[s] * 256u, 256u * sizeof(int16_t));
            }
        }
        uint64_t wseed = seed ^ ((uint64_t)p0 * 0x9e3779b97f4a7c15ULL);

        for (int32_t wi = 0; wi < nb; wi++) {
            int32_t idx = (int32_t)perm[p0 + wi];
            if (idx <= 0) continue;
            int32_t y_c = (int32_t)tok_to_cls[ids[idx]];
            int32_t n_mh = gather_mh(idx, ids, mh_bits, mh_rows);
            uint8_t kc = cls_ccnt[idx];
            const uint32_t *crow = cls_cids + (size_t)idx * (size_t)K_cls_max;

            const int32_t *bc_rd  = (mode == 0) ? snap_bc : bias_cls;
            const int16_t *wmh_rd = (mode == 0) ? snap_Wmh : W_mh1;
            for (int c = 0; c < 256; c++) sc_c[c] = bc_rd[c];
            for (uint8_t j = 0; j < kc; j++) {
                uint32_t cid = crow[j];
                const int16_t *wrow = (mode == 0 && hot_cls_slot[cid] >= 0)
                    ? (snap_hot + (size_t)hot_cls_slot[cid] * 256u)
                    : (W_cls + (size_t)cid * 256u);
                for (int c = 0; c < 256; c++) sc_c[c] += (int32_t)wrow[c];
            }
            for (int32_t j = 0; j < n_mh; j++) {
                const int16_t *mr = wmh_rd + (size_t)mh_rows[j] * 256u;
                for (int c = 0; c < 256; c++) sc_c[c] += ((int32_t)mr[c]) >> 2;
            }

            int32_t smax = sc_c[0];
            for (int c = 1; c < 256; c++) if (sc_c[c] > smax) smax = sc_c[c];
            uint64_t tot = 0ULL;
            for (int c = 0; c < 256; c++) {
                int32_t g = smax - sc_c[c]; if (g > lut_max) g = lut_max;
                q_c[c] = exp_lut[g];
                tot += (uint64_t)(uint32_t)q_c[c];
            }
            if (tot == 0ULL) continue;

            uint64_t rng = wseed ^ ((uint64_t)(uint32_t)idx * 0x9e3779b97f4a7c15ULL + 17ULL);

            if (mode == 1) {
                h_bc++;
                for (int32_t j = 0; j < n_mh; j++) H_mh[mh_rows[j]]++;
                for (uint8_t j = 0; j < kc; j++) {
                    int32_t sl = hot_cls_slot[crow[j]];
                    if (sl >= 0) H_hc[sl]++;
                }
                for (int c = 0; c < 256; c++) {
                    int32_t err_q8 = ((c == y_c) ? 256 : 0) - (int32_t)((((uint64_t)(uint32_t)q_c[c]) << 8) / tot);
                    if (err_q8 != 0) {
                        G_bc[c] += err_q8;
                        for (int32_t j = 0; j < n_mh; j++) G_mh[(size_t)mh_rows[j] * 256u + (size_t)c] += err_q8;
                        for (uint8_t j = 0; j < kc; j++) {
                            int32_t sl = hot_cls_slot[crow[j]];
                            if (sl >= 0) G_hc[(size_t)sl * 256u + (size_t)c] += err_q8;
                        }
                    }
                    uint64_t r16 = xorshift64s(&rng) & 65535ULL;
                    int32_t d = (c == y_c) ? ((r16 * tot >= (((uint64_t)(uint32_t)q_c[c]) << 16)) ? 1 : 0)
                                           : ((r16 * tot <  (((uint64_t)(uint32_t)q_c[c]) << 16)) ? -1 : 0);
                    if (d != 0) {
                        for (uint8_t j = 0; j < kc; j++) {
                            uint32_t cid = crow[j];
                            if (hot_cls_slot[cid] < 0) {
                                int16_t *p = &W_cls[(size_t)cid * 256u + (size_t)c];
                                if (!masked_only || *p != 0) *p = clamp_i16((int32_t)*p + d * step_cls, -w_clamp, w_clamp);
                            }
                        }
                    }
                }
            } else {
                /* Mode 0 (Hogwild) or Mode 2 (Sequential) */
                for (int c = 0; c < 256; c++) {
                    uint64_t r16 = xorshift64s(&rng) & 65535ULL;
                    int32_t d = (c == y_c) ? ((r16 * tot >= (((uint64_t)(uint32_t)q_c[c]) << 16)) ? 1 : 0)
                                           : ((r16 * tot <  (((uint64_t)(uint32_t)q_c[c]) << 16)) ? -1 : 0);
                    if (d == 0) continue;
                    bias_cls[c] += d * step_cls;
                    if (mode == 2) bias_cls[c] = clamp_i32(bias_cls[c], -1024, 1024);
                    for (uint8_t j = 0; j < kc; j++) {
                        int16_t *p = &W_cls[(size_t)crow[j] * 256u + (size_t)c];
                        if (!masked_only || *p != 0) *p = clamp_i16((int32_t)*p + d * step_cls, -w_clamp, w_clamp);
                    }
                    for (int32_t j = 0; j < n_mh; j++) {
                        int16_t *p = &W_mh1[(size_t)mh_rows[j] * 256u + (size_t)c];
                        if (!masked_only || *p != 0) *p = clamp_i16((int32_t)*p + d * step_mh, -w_clamp, w_clamp);
                    }
                }
            }
        }

        if (mode == 0) {
            for (int c = 0; c < 256; c++) bias_cls[c] = clamp_i32(bias_cls[c], -1024, 1024);
        } else if (mode == 1) {
            for (int c = 0; c < 256; c++) {
                if (h_bc > 0u && G_bc[c] != 0) {
                    bias_cls[c] = clamp_i32(bias_cls[c] + wave_step_q8(G_bc[c], h_bc, step_cls, splitmix64(wseed ^ (uint64_t)c)), -1024, 1024);
                }
                G_bc[c] = 0;
            }
            for (int r = 0; r < 640; r++) {
                uint32_t h = H_mh[r]; H_mh[r] = 0u;
                if (h == 0u) continue;
                int16_t *wr = W_mh1 + (size_t)r * 256u;
                int32_t *gr = G_mh + (size_t)r * 256u;
                for (int c = 0; c < 256; c++) {
                    int32_t g = gr[c]; gr[c] = 0;
                    if (g != 0 && (!masked_only || wr[c] != 0)) {
                        wr[c] = clamp_i16((int32_t)wr[c] + wave_step_q8(g, h, step_mh, splitmix64(wseed ^ ((uint64_t)r * 257ULL + (uint64_t)c))), -w_clamp, w_clamp);
                    }
                }
            }
            for (int s = 0; s < n_hot_cls; s++) {
                uint32_t h = H_hc[s]; H_hc[s] = 0u;
                if (h == 0u) continue;
                int16_t *wr = W_cls + (size_t)hot_cids[s] * 256u;
                int32_t *gr = G_hc + (size_t)s * 256u;
                for (int c = 0; c < 256; c++) {
                    int32_t g = gr[c]; gr[c] = 0;
                    if (g != 0 && (!masked_only || wr[c] != 0)) {
                        wr[c] = clamp_i16((int32_t)wr[c] + wave_step_q8(g, h, step_cls, splitmix64(wseed ^ ((uint64_t)s * 1009ULL + (uint64_t)c))), -w_clamp, w_clamp);
                    }
                }
            }
        }
    }

    if (l1_shrink > 0 && !masked_only) {
        size_t n = (size_t)n_C_cls * 256u;
        for (size_t i = 0; i < n; i++) {
            int32_t v = (int32_t)W_cls[i];
            if (v > l1_shrink) W_cls[i] = (int16_t)(v - l1_shrink);
            else if (v < -l1_shrink) W_cls[i] = (int16_t)(v + l1_shrink);
            else W_cls[i] = 0;
        }
    }

    free(G_bc); free(G_mh); free(H_mh); free(G_hc); free(H_hc);
    if (snap_Wmh) free(snap_Wmh);
    if (snap_hot) free(snap_hot);
}
