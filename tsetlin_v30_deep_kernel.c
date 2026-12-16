/*
 * tsetlin_v30_deep_kernel.c
 *
 * Pure-Integer, Zero-Float, Zero-BPTT Deep Local-Loss Compositional Tsetlin Engine (`v30`).
 *
 * Architectural Innovations over v29:
 *   1. 4-Timescale Bank-Gated Presynaptic Int-eProp (`O(4*H)` traces instead of `O(H^2)`):
 *      Each layer l in 0..L-1 has H sparse signed int4 latches (`s in [-7, +7]`, exact 0 deadzone)
 *      organized into G = H/64 block-diagonal recurrent banks grouped into 4 data-dependent
 *      timescale zones (Fast / Medium / Slow / Doc). All presynaptic traces (`z_in`, 16-slot
 *      min-weight-evicted `TokEmb` ring buffer, `z_rec`, `z_up`) stay in tiny on-chip SRAM
 *      and quantize losslessly to int8 in [-127, +127] for exact int32 / GPU __dp4a GEMMs.
 *   2. Multi-Layer Local-Loss Residual Stacking (`n_layers in 1..6`, cross-bank `W_up[H, H]`):
 *      Strictly 1-hop credit assignment (ZERO backprop through W_up, ZERO BPTT!) supporting
 *      all three cleanly ablatable training regimes:
 *        - `local_mode == 0` (`greedy_freeze`): train active_layer with 0..active_layer-1 frozen
 *        - `local_mode == 1` (`simul_cascade`): all layers live; layer l gets 1-hop Int-eProp
 *                                               from cumulative local loss CE(L^(l+1), y)
 *        - `local_mode == 2` (`simul_joint`)  : all layers live; single final Boltzmann error
 *                                               err^(L) broadcasts 1-hop through each layer's
 *                                               own readout head W_out_cls[l]^T, W_out_wrd[l]^T
 *   3. Multi-Head Pure-Integer Bipolar-Delta Fast-Weight Memory (`v30_delta_mem.h`):
 *      `n_mem_heads in {0, 4, 8, 16}` x 32x32 int16 matrices (`0 / 8 / 16 / 32 KB` SRAM),
 *      4 independent balanced 16-bit codebooks, continuous signed int4 recall, pure add/sub
 *      bipolar dot-product readout, and exact delta overwrite (with ablatable Hebbian control).
 *   4. Optional Frozen Lean Lexical Anchor (`base_cls` / `base_wrd`, NULL for 100% compositional).
 *
 * Shared math headers: `v28_scaling/v28_integer_math.h` and `v28_scaling/v30_delta_mem.h`
 * guarantee 100.000% bit-exact parity (`max_abs_diff == 0`) with `v28_scaling/v30_cuda_trainer.cu`.
 *
 * Audit target: 0 floating-point instructions under
 *   `gcc -O3 -march=native -fopenmp -Wall -Wextra -Werror -shared -fPIC -Iv28_scaling`.
 */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>

#include "v28_integer_math.h"
#include "v30_delta_mem.h"

#define V30_MAX_L        6
#define V30_MAX_H        4096
#define V30_HG           64
#define V30_ZONES        4
#define V30_TOK_RING     24
#define V30_MAX_T        2

static inline void v30_int_boltzmann_q16(
    const int32_t *scores, int32_t n, const int32_t *exp_lut, int32_t lut_len, int32_t *probs_q16
) {
    int32_t smax = scores[0];
    for (int32_t i = 1; i < n; i++) {
        if (scores[i] > smax) smax = scores[i];
    }
    int32_t lmax = lut_len - 1;
    uint64_t tot = 0ULL;
    for (int32_t i = 0; i < n; i++) {
        int32_t g = smax - scores[i];
        if (g > lmax) g = lmax;
        int32_t q = exp_lut[g];
        probs_q16[i] = q;
        tot += (uint64_t)(uint32_t)q;
    }
    if (tot == 0ULL) tot = 1ULL;
    for (int32_t i = 0; i < n; i++) {
        probs_q16[i] = (int32_t)((((uint64_t)(uint32_t)probs_q16[i]) << 16) / tot);
    }
}

static inline void v30_l1adam_i16_arr(
    int64_t n, int16_t *W, int8_t *W_i8, int32_t *acc, int32_t *mom, int32_t *vrms,
    int32_t step_q6, int32_t eps, int32_t wd_shift, int32_t w_cap
) {
    if (step_q6 <= 0) {
        memset(acc, 0, (size_t)n * sizeof(int32_t));
        return;
    }
    for (int64_t i = 0; i < n; i++) {
        int32_t g = acc[i];
        acc[i] = 0;
        v28_l1adam_step_i16(&W[i], g, &mom[i], &vrms[i], step_q6, eps, wd_shift, w_cap);
        if (W_i8 != NULL) W_i8[i] = (int8_t)v28_q6_to_i8(W[i]);
    }
}

static inline void v30_l1adam_i32_arr(
    int64_t n, int32_t *B, int32_t *B_eff, int32_t eff_rsh,
    int32_t *acc, int32_t *mom, int32_t *vrms,
    int32_t step_q6, int32_t eps, int32_t b_cap
) {
    if (step_q6 <= 0) {
        memset(acc, 0, (size_t)n * sizeof(int32_t));
        return;
    }
    for (int64_t i = 0; i < n; i++) {
        int32_t g = acc[i];
        acc[i] = 0;
        v28_l1adam_step_i32(&B[i], g, &mom[i], &vrms[i], step_q6, eps, b_cap);
        if (B_eff != NULL) B_eff[i] = v28_shr_trunc(B[i], eff_rsh);
    }
}

static inline int32_t v30_gd_zone_rsh(int32_t Hz) {
    if (Hz <= 64)  return 4;
    if (Hz <= 128) return 5;
    if (Hz <= 256) return 6;
    return 7;
}

/* Per-thread heap workspace (keeps OpenMP stacks tiny even at L=6, H=2048) */
typedef struct {
    int32_t  m[V30_MAX_L][V30_MAX_H];
    int32_t  u_rec_sum[V30_MAX_H];
    int32_t  in_u[V30_MAX_H];
    int32_t  ud[V30_MAX_L][V30_MAX_H];
    int32_t  gd[V30_MAX_L][V30_MAX_H];
    int32_t  alpha[V30_MAX_L][V30_ZONES];
    int32_t  d_lat[V30_MAX_H];
    int32_t  du[V30_MAX_H];
    int8_t   s[V30_MAX_L][V30_MAX_H];
    int8_t   s_prev[V30_MAX_L][V30_MAX_H];
    /* Forward-only leaky presynaptic traces directly in int8 [-127, +127] (0 shift, direct __dp4a!) */
    int8_t   z_in[1024][V30_ZONES];
    int8_t   z_rec[V30_MAX_L][V30_MAX_H];
    int8_t   z_up[V30_MAX_L][V30_ZONES][V30_MAX_H];
    int8_t   z_bu[V30_MAX_L][V30_ZONES];
    uint16_t tk_id[V30_TOK_RING];
    int8_t   tk_w[V30_TOK_RING][V30_ZONES];
    uint8_t  sflag[1024];
    int32_t  slist[1024];
    /* Multi-head Bipolar-Delta Fast-Weight Memory */
    int16_t  S_mem[V30_MAX_MEM_H][V30_MEM_D * V30_MEM_D];
    uint32_t mem_keys[V30_MAX_MEM_H];
    int8_t   r_mem[V30_MAX_MEM_H][V30_MEM_D];
    uint32_t r_act[V30_MAX_MEM_H];
    int8_t   mem_cs[V30_MAX_MEM_H][256];
    int8_t   mem_ws[V30_MAX_MEM_H][128];
    /* Logits & errors */
    int32_t  sc_c[256];
    int32_t  pr_c[256];
    int32_t  err_c[256];
    int32_t  sc_w[128];
    int32_t  pr_w[128];
    int32_t  err_w[128];
} v30_ws_t;

static inline int32_t v31_kwta_bank64(
    const int32_t *mn_bank, int32_t k_wta, int8_t *s_bank_out, int32_t *out_idx
) {
    /* Exact per-bank k-WTA on 64 latches by |mn| with deterministic lowest-index tie-break. */
    uint8_t used[V30_HG];
    memset(used, 0, V30_HG);
    memset(s_bank_out, 0, V30_HG);
    int32_t kth_abs = 0;
    for (int32_t r = 0; r < k_wta; r++) {
        int32_t best_p = -1;
        int32_t best_a = 0;
        for (int32_t p = 0; p < V30_HG; p++) {
            if (used[p]) continue;
            int32_t v = mn_bank[p];
            int32_t a = (v >= 0) ? v : -v;
            if (a > best_a) {
                best_a = a;
                best_p = p;
            }
        }
        if (best_p < 0) break;
        used[best_p] = 1u;
        s_bank_out[best_p] = (mn_bank[best_p] > 0) ? (int8_t)1 : (int8_t)-1;
        kth_abs = best_a;
        if (out_idx != NULL) out_idx[r] = best_p;
    }
    return kth_abs;
}

/* -------------------------------------------------------------------------
 * 1. v30/v31 TRAINING EPOCH (PURE INTEGER, ZERO FLOATS, ZERO BPTT, BIT-EXACT!)
 * ------------------------------------------------------------------------- */
void train_v30_deep_epoch_c(
    int32_t         n_chunks,
    const int32_t  *chunk_off,
    const int32_t  *chunk_order,
    const uint16_t *ids,
    const uint8_t  *tok_to_cls,
    const uint8_t  *tok_to_loc,
    const uint16_t *cls_off,
    const uint64_t *wrd_off,
    const int16_t  *base_cls,        /* NULL if 100% compositional */
    const int16_t  *base_wrd,        /* NULL if 100% compositional */
    const uint16_t *feat_table,      /* [V_wrd * K_in] */
    const uint32_t *tok_key_u32,     /* [V_wrd] */
    const uint32_t *cls_key_u32,     /* [256] */
    const uint32_t *tok_val_u32,     /* [4 * V_wrd] */
    const uint16_t *cls_val_u16,     /* [4 * 256] */
    const uint16_t *wrd_val_u16,     /* [4 * V_wrd] (cls-packed order) */
    int32_t         K_in,
    int32_t         N_in,            /* 256 or 512 */
    int32_t         V_cls,           /* 256 */
    int32_t         V_wrd,           /* 8192 */
    int32_t         n_layers,        /* 1..6 */
    int32_t         H,               /* 256..4096, multiple of 256 */
    int32_t         H_s2,            /* 0..H, multiple of 4 */
    int32_t         use_tok_emb,     /* 0 or 1 */
    int32_t         n_mem_heads,     /* 0, 4, 8, or 16 */
    int32_t         delta_overwrite, /* 0 = Hebbian, 1 = Hard-Delta, 2 = Hybrid Soft-Delta */
    int32_t         local_mode,      /* 0 = greedy_freeze, 1 = simul_cascade, 2 = simul_joint */
    int32_t         active_layer,    /* used when local_mode == 0 (0..n_layers-1) */
    /* Shifts & Hyperparameters */
    int32_t         in_u_sh,
    int32_t         in_g_rsh,
    int32_t         rec_u_rsh,       /* >0: right shift, <=0: left shift (-rec_u_rsh) */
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
    const int32_t  *exp_lut,
    int32_t         lut_len,
    /* Trainable Weights (16 arrays) */
    int16_t *W_u_in,     /* [N_in * H] */
    int16_t *W_g_in,     /* [N_in * 4] */
    int16_t *W_tok_u,    /* [V_wrd * H] (or [1]) */
    int16_t *W_tok_gb,   /* [V_wrd * 4] (or [1]) */
    int16_t *W_up,       /* [max(1, L-1) * H * H] */
    int16_t *W_g_up,     /* [max(1, L-1) * H * 4] */
    int16_t *W_u_rec,    /* [L * H * 64] */
    int16_t *W_g_rec,    /* [L * H] */
    int32_t *b_u,        /* [L * H] */
    int32_t *b_g,        /* [L * 4] */
    int16_t *W_out_cls,  /* [L * H * V_cls] */
    int16_t *W_out_wrd,  /* [L * H_s2 * V_wrd] (or [1]) */
    int32_t *b_cls,      /* [V_cls] */
    int32_t *b_wrd,      /* [V_wrd] */
    int16_t *W_mem_cls,  /* [16] */
    int16_t *W_mem_wrd,  /* [16] */
    /* Optimizer M buffers (16 arrays) */
    int32_t *M_u_in,  int32_t *M_g_in,  int32_t *M_tok_u,   int32_t *M_tok_gb,
    int32_t *M_up,    int32_t *M_g_up,  int32_t *M_u_rec,   int32_t *M_g_rec,
    int32_t *Mb_u,    int32_t *Mb_g,    int32_t *M_out_cls, int32_t *M_out_wrd,
    int32_t *Mb_cls,  int32_t *Mb_wrd,  int32_t *M_mem_cls, int32_t *M_mem_wrd,
    /* Optimizer V buffers (16 arrays) */
    int32_t *V_u_in,  int32_t *V_g_in,  int32_t *V_tok_u,   int32_t *V_tok_gb,
    int32_t *V_up,    int32_t *V_g_up,  int32_t *V_u_rec,   int32_t *V_g_rec,
    int32_t *Vb_u,    int32_t *Vb_g,    int32_t *V_out_cls, int32_t *V_out_wrd,
    int32_t *Vb_cls,  int32_t *Vb_wrd,  int32_t *V_mem_cls, int32_t *V_mem_wrd,
    /* v31 Ternary-Latch ({-1, 0, +1}) Controls & Homeostasis */
    int32_t         ternary_mode,    /* 0=v30 int4, 1=deadband+homeostasis, 2=per-bank k-WTA (CPU) */
    int32_t         density_shift,   /* target = M >> density_shift (2->25%, 3->12.5%) */
    int32_t         t_min,           /* min threshold clamp (e.g. 2) */
    int32_t         t_max,           /* max threshold clamp (e.g. 240) */
    int16_t        *T_thr,           /* [L * H] or NULL when ternary_mode == 0 */
    uint64_t       *stats_out,       /* NULL or [4]: fires, latch_steps, dead_latches, sum_T */
    /* v32 Pure-Integer Direct Feedback Alignment (DFA) / Top-Down Error Broadcast */
    int32_t         dfa_mode,        /* 0=off, 1=DFA-Replace, 2=DFA-Top, 3=DFA-Add, 4=DFA-All */
    int32_t         dfa_rsh,         /* right shift on (B_cls @ err_c), e.g. 3 for ternary {-1,0,+1} */
    const int8_t   *B_cls            /* [L * H * V_cls] fixed random ternary/int8 feedback or NULL */
) {
    if (n_layers < 1) n_layers = 1;
    if (n_layers > V30_MAX_L) n_layers = V30_MAX_L;
    if (n_mem_heads < 0) n_mem_heads = 0;
    if (n_mem_heads > V30_MAX_MEM_H) n_mem_heads = V30_MAX_MEM_H;
    if (batch_chunks < 1) batch_chunks = 16;
    if (density_shift < 1) density_shift = 1;
    if (density_shift > 5) density_shift = 5;
    if (t_min < 1) t_min = 1;
    if (t_max < t_min) t_max = t_min;
    const int32_t use_tern = (ternary_mode == 1 && T_thr != NULL) ? 1 : ((ternary_mode == 2) ? 2 : 0);
    const int32_t s_trace_mul = (use_tern > 0) ? 127 : 18;
    if (dfa_rsh < 0) dfa_rsh = 0;
    if (dfa_rsh > 16) dfa_rsh = 16;
    const int32_t use_dfa = (dfa_mode >= 1 && dfa_mode <= 4 && B_cls != NULL) ? dfa_mode : 0;

    const int32_t Hz = H / V30_ZONES;
    const int32_t n_banks = H / V30_HG;
    const int32_t s2_off = H - H_s2;
    const int32_t gd_rsh = v30_gd_zone_rsh(Hz);
    const int32_t end_layer = (local_mode == 0) ? active_layer : (n_layers - 1);
    const int32_t has_up = (n_layers > 1);
    const int32_t has_s2 = ((H_s2 > 0 || n_mem_heads > 0) && b_wrd != NULL);
    const int32_t do_mem = (n_mem_heads > 0 && tok_key_u32 != NULL && cls_key_u32 != NULL &&
                            tok_val_u32 != NULL && cls_val_u16 != NULL && wrd_val_u16 != NULL &&
                            end_layer == n_layers - 1);

    const size_t sz_uin    = (size_t)N_in * (size_t)H;
    const size_t sz_gin    = (size_t)N_in * (size_t)V30_ZONES;
    const size_t sz_toku   = use_tok_emb ? ((size_t)V_wrd * (size_t)H) : 1u;
    const size_t sz_tokgb  = use_tok_emb ? ((size_t)V_wrd * (size_t)V30_ZONES) : 1u;
    const size_t sz_up     = has_up ? ((size_t)(n_layers - 1) * (size_t)H * (size_t)H) : 1u;
    const size_t sz_gup    = has_up ? ((size_t)(n_layers - 1) * (size_t)H * (size_t)V30_ZONES) : 1u;
    const size_t sz_urec   = (size_t)n_layers * (size_t)H * (size_t)V30_HG;
    const size_t sz_grec   = (size_t)n_layers * (size_t)H;
    const size_t sz_bu     = (size_t)n_layers * (size_t)H;
    const size_t sz_bg     = (size_t)n_layers * (size_t)V30_ZONES;
    const size_t sz_ocls   = (size_t)n_layers * (size_t)H * (size_t)V_cls;
    const size_t sz_owrd   = (H_s2 > 0) ? ((size_t)n_layers * (size_t)H_s2 * (size_t)V_wrd) : 1u;

    /* Quantized int8 shadows + shifted bias caches */
    int8_t  *Wuin8  = (int8_t *)malloc(sz_uin);
    int8_t  *Wgin8  = (int8_t *)malloc(sz_gin);
    int8_t  *Wtoku8 = (int8_t *)malloc(sz_toku);
    int8_t  *Wtokg8 = (int8_t *)malloc(sz_tokgb);
    int8_t  *Wup8   = (int8_t *)malloc(sz_up);
    int8_t  *Wgup8  = (int8_t *)malloc(sz_gup);
    int8_t  *Wurec8 = (int8_t *)malloc(sz_urec);
    int8_t  *Wgrec8 = (int8_t *)malloc(sz_grec);
    int8_t  *Wocls8 = (int8_t *)malloc(sz_ocls);
    int8_t  *Wowrd8 = (int8_t *)malloc(sz_owrd);
    int8_t   Wmc8[V30_MAX_MEM_H], Wmw8[V30_MAX_MEM_H];

    int32_t *bu_e   = (int32_t *)malloc(sz_bu * sizeof(int32_t));
    int32_t *bg_e   = (int32_t *)malloc(sz_bg * sizeof(int32_t));
    int32_t *bc_e   = (int32_t *)malloc((size_t)V_cls * sizeof(int32_t));
    int32_t *bw_e   = (int32_t *)malloc((size_t)V_wrd * sizeof(int32_t));

    for (size_t i = 0; i < sz_uin;  i++) Wuin8[i]  = (int8_t)v28_q6_to_i8(W_u_in[i]);
    for (size_t i = 0; i < sz_gin;  i++) Wgin8[i]  = (int8_t)v28_q6_to_i8(W_g_in[i]);
    if (use_tok_emb) {
        for (size_t i = 0; i < sz_toku;  i++) Wtoku8[i] = (int8_t)v28_q6_to_i8(W_tok_u[i]);
        for (size_t i = 0; i < sz_tokgb; i++) Wtokg8[i] = (int8_t)v28_q6_to_i8(W_tok_gb[i]);
    }
    if (has_up) {
        for (size_t i = 0; i < sz_up;  i++) Wup8[i]  = (int8_t)v28_q6_to_i8(W_up[i]);
        for (size_t i = 0; i < sz_gup; i++) Wgup8[i] = (int8_t)v28_q6_to_i8(W_g_up[i]);
    }
    for (size_t i = 0; i < sz_urec; i++) Wurec8[i] = (int8_t)v28_q6_to_i8(W_u_rec[i]);
    for (size_t i = 0; i < sz_grec; i++) Wgrec8[i] = (int8_t)v28_q6_to_i8(W_g_rec[i]);
    for (size_t i = 0; i < sz_bu;   i++) bu_e[i]   = v28_shr_trunc(b_u[i], 5);
    for (size_t i = 0; i < sz_bg;   i++) bg_e[i]   = v28_shr_trunc(b_g[i], 6);
    for (size_t i = 0; i < sz_ocls; i++) Wocls8[i] = (int8_t)v28_q6_to_i8(W_out_cls[i]);
    if (H_s2 > 0) {
        for (size_t i = 0; i < sz_owrd; i++) Wowrd8[i] = (int8_t)v28_q6_to_i8(W_out_wrd[i]);
    }
    for (int32_t c = 0; c < V_cls; c++) bc_e[c] = v28_shr_trunc(b_cls[c], 5);
    if (has_s2) {
        for (int32_t v = 0; v < V_wrd; v++) bw_e[v] = v28_shr_trunc(b_wrd[v], 5);
    }
    for (int32_t h = 0; h < V30_MAX_MEM_H; h++) {
        Wmc8[h] = (do_mem && h < n_mem_heads) ? (int8_t)v28_q6_to_i8(W_mem_cls[h]) : 0;
        Wmw8[h] = (do_mem && h < n_mem_heads) ? (int8_t)v28_q6_to_i8(W_mem_wrd[h]) : 0;
    }

    /* Per-thread deterministic accumulators (ZERO atomics -> exact parity with GPU!) */
    int32_t *t_Auin[V30_MAX_T],  *t_Agin[V30_MAX_T],  *t_Atoku[V30_MAX_T], *t_Atokgb[V30_MAX_T];
    int32_t *t_Aup[V30_MAX_T],   *t_Agup[V30_MAX_T],  *t_Aurec[V30_MAX_T], *t_Agrec[V30_MAX_T];
    int32_t *t_Abu[V30_MAX_T],   *t_Abg[V30_MAX_T],   *t_Aocls[V30_MAX_T], *t_Aowrd[V30_MAX_T];
    int32_t *t_Abc[V30_MAX_T],   *t_Abw[V30_MAX_T], *t_fire[V30_MAX_T];
    int32_t  t_Amemc[V30_MAX_T][V30_MAX_MEM_H], t_Amemw[V30_MAX_T][V30_MAX_MEM_H];
    uint8_t *t_cvis[V30_MAX_T],  *t_tvis[V30_MAX_T];
    uint64_t *ep_fire = (uint64_t *)calloc(sz_bu, sizeof(uint64_t));
    uint64_t total_toks_seen = 0ULL;
    v30_ws_t *t_ws[V30_MAX_T];

    for (int th = 0; th < V30_MAX_T; th++) {
        t_Auin[th]   = (int32_t *)calloc(sz_uin,   sizeof(int32_t));
        t_Agin[th]   = (int32_t *)calloc(sz_gin,   sizeof(int32_t));
        t_Atoku[th]  = (int32_t *)calloc(sz_toku,  sizeof(int32_t));
        t_Atokgb[th] = (int32_t *)calloc(sz_tokgb, sizeof(int32_t));
        t_Aup[th]    = (int32_t *)calloc(sz_up,    sizeof(int32_t));
        t_Agup[th]   = (int32_t *)calloc(sz_gup,   sizeof(int32_t));
        t_Aurec[th]  = (int32_t *)calloc(sz_urec,  sizeof(int32_t));
        t_Agrec[th]  = (int32_t *)calloc(sz_grec,  sizeof(int32_t));
        t_Abu[th]    = (int32_t *)calloc(sz_bu,    sizeof(int32_t));
        t_Abg[th]    = (int32_t *)calloc(sz_bg,    sizeof(int32_t));
        t_Aocls[th]  = (int32_t *)calloc(sz_ocls,  sizeof(int32_t));
        t_Aowrd[th]  = (int32_t *)calloc(sz_owrd,  sizeof(int32_t));
        t_Abc[th]    = (int32_t *)calloc((size_t)V_cls, sizeof(int32_t));
        t_Abw[th]    = (int32_t *)calloc((size_t)V_wrd, sizeof(int32_t));
        t_fire[th]   = (int32_t *)calloc(sz_bu,    sizeof(int32_t));
        memset(t_Amemc[th], 0, sizeof(t_Amemc[th]));
        memset(t_Amemw[th], 0, sizeof(t_Amemw[th]));
        t_cvis[th]   = (uint8_t *)calloc((size_t)V_cls, 1);
        t_tvis[th]   = (uint8_t *)calloc((size_t)V_wrd, 1);
        t_ws[th]     = (v30_ws_t *)calloc(1, sizeof(v30_ws_t));
    }

    for (int32_t b0 = 0; b0 < n_chunks; b0 += batch_chunks) {
        int32_t nb = n_chunks - b0;
        if (nb > batch_chunks) nb = batch_chunks;
        int32_t n_th = (nb >= 2) ? V30_MAX_T : 1;

        #pragma omp parallel for num_threads(2) schedule(static, 1)
        for (int32_t th = 0; th < n_th; th++) {
            v30_ws_t *ws     = t_ws[th];
            int32_t *A_uin   = t_Auin[th],   *A_gin   = t_Agin[th];
            int32_t *A_toku  = t_Atoku[th],  *A_tokgb = t_Atokgb[th];
            int32_t *A_up    = t_Aup[th],    *A_gup   = t_Agup[th];
            int32_t *A_urec  = t_Aurec[th],  *A_grec  = t_Agrec[th];
            int32_t *Ab_u    = t_Abu[th],    *Ab_g    = t_Abg[th];
            int32_t *A_ocls  = t_Aocls[th],  *A_owrd  = t_Aowrd[th];
            int32_t *Ab_c    = t_Abc[th],    *Ab_w    = t_Abw[th];
            int32_t *fire_cnt = t_fire[th];
            int32_t *A_memc  = t_Amemc[th],  *A_memw  = t_Amemw[th];
            uint8_t *cvis    = t_cvis[th],   *tvis    = t_tvis[th];
            int32_t  act_in[32];

            for (int32_t bi = th; bi < nb; bi += n_th) {
                int32_t cid = chunk_order[b0 + bi];
                int32_t s0 = chunk_off[cid], s1_end = chunk_off[cid + 1];
                if (s1_end - s0 < 2) continue;

                /* Reset recurrent states & presynaptic traces for this chunk */
                for (int32_t l = 0; l <= end_layer; l++) {
                    memset(ws->m[l], 0, (size_t)H * sizeof(int32_t));
                    memset(ws->s[l], 0, (size_t)H);
                    memset(ws->z_rec[l], 0, (size_t)H);
                    memset(ws->z_bu[l], 0, V30_ZONES);
                    if (l >= 1) {
                        for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                            memset(ws->z_up[l][ts], 0, (size_t)H);
                        }
                    }
                }
                int32_t n_seen = 0;
                int32_t n_ring = 0;
                int32_t rec_act = 0;
                if (do_mem) {
                    for (int32_t h = 0; h < n_mem_heads; h++) {
                        memset(ws->S_mem[h], 0, (size_t)(V30_MEM_D * V30_MEM_D) * sizeof(int16_t));
                    }
                }

                for (int32_t t = s0 + 1; t < s1_end; t++) {
                    uint16_t x_tok = ids[t - 1];
                    uint16_t x_t2  = (t - 2 >= s0) ? ids[t - 2] : 0u;
                    uint16_t x_t3  = (t - 3 >= s0) ? ids[t - 3] : 0u;
                    uint16_t y_tok = ids[t];
                    int32_t  y_c   = (int32_t)tok_to_cls[y_tok];
                    int32_t  y_m   = (int32_t)tok_to_loc[y_tok];
                    uint16_t coff  = cls_off[y_c];
                    int32_t  Mc    = (int32_t)(cls_off[y_c + 1] - coff);
                    int32_t  do_s2 = (has_s2 && Mc > 1 && Mc <= 128);

                    int32_t nin = 0;
                    const uint16_t *ft = feat_table + (size_t)x_tok * (size_t)K_in;
                    for (int32_t k = 0; k < K_in; k++) {
                        uint16_t fid = ft[k];
                        if (fid != 0xFFFFu && (int32_t)fid < N_in) act_in[nin++] = (int32_t)fid;
                    }

                    /* Initialize cumulative Stage-1 & Stage-2 logits (base + shared bias) */
                    if (base_cls != NULL) {
                        const int16_t *bc = base_cls + (size_t)t * (size_t)V_cls;
                        for (int32_t c = 0; c < V_cls; c++) ws->sc_c[c] = (int32_t)bc[c] + bc_e[c];
                    } else {
                        for (int32_t c = 0; c < V_cls; c++) ws->sc_c[c] = bc_e[c];
                    }
                    if (do_s2) {
                        cvis[y_c] = 1u;
                        if (base_wrd != NULL && wrd_off != NULL) {
                            const int16_t *bw = base_wrd + wrd_off[t];
                            for (int32_t m = 0; m < Mc; m++) ws->sc_w[m] = (int32_t)bw[m] + bw_e[coff + m];
                        } else {
                            for (int32_t m = 0; m < Mc; m++) ws->sc_w[m] = bw_e[coff + m];
                        }
                    }

                    /* --- Forward Pass Through Layer Stack (0 .. end_layer) --- */
                    for (int32_t l = 0; l <= end_layer; l++) {
                        const int32_t train_l = (local_mode != 0) || (l == active_layer);
                        memcpy(ws->s_prev[l], ws->s[l], (size_t)H);

                        /* 1. Intra-bank 64x64 recurrence */
                        memset(ws->u_rec_sum, 0, (size_t)H * sizeof(int32_t));
                        int32_t g_rec_sum[V30_ZONES] = {0, 0, 0, 0};
                        if (rec_act) {
                            const int8_t *Wur_l = Wurec8 + (size_t)l * (size_t)H * (size_t)V30_HG;
                            const int8_t *Wgr_l = Wgrec8 + (size_t)l * (size_t)H;
                            for (int32_t g = 0; g < n_banks; g++) {
                                int32_t base = g * V30_HG;
                                int32_t ts = base / Hz;
                                int32_t *ud_p = ws->u_rec_sum + base;
                                for (int32_t p = 0; p < V30_HG; p++) {
                                    int32_t sp = (int32_t)ws->s_prev[l][base + p];
                                    if (sp == 0) continue;
                                    g_rec_sum[ts] += sp * (int32_t)Wgr_l[base + p];
                                    const int8_t *wu = Wur_l + (size_t)(base + p) * (size_t)V30_HG;
                                    for (int32_t k = 0; k < V30_HG; k++) ud_p[k] += sp * (int32_t)wu[k];
                                }
                            }
                        }

                        /* 2. Input projection (L0: MH+Lex+TokEmb; L>=1: W_up @ s[l-1]) */
                        memset(ws->in_u, 0, (size_t)H * sizeof(int32_t));
                        int32_t in_g[V30_ZONES] = {0, 0, 0, 0};
                        if (l == 0) {
                            for (int32_t a = 0; a < nin; a++) {
                                int32_t f = act_in[a];
                                const int8_t *wu = Wuin8 + (size_t)f * (size_t)H;
                                const int8_t *wg = Wgin8 + (size_t)f * (size_t)V30_ZONES;
                                for (int32_t j = 0; j < H; j++) ws->in_u[j] += (int32_t)wu[j];
                                for (int32_t ts = 0; ts < V30_ZONES; ts++) in_g[ts] += (int32_t)wg[ts];
                            }
                            if (use_tok_emb) {
                                const int8_t *wtu = Wtoku8 + (size_t)x_tok * (size_t)H;
                                const int8_t *wtg = Wtokg8 + (size_t)x_tok * (size_t)V30_ZONES;
                                for (int32_t j = 0; j < H; j++) ws->in_u[j] += ((int32_t)wtu[j]) << 1;
                                for (int32_t ts = 0; ts < V30_ZONES; ts++) in_g[ts] += (int32_t)wtg[ts];
                            }
                        } else {
                            const int8_t *Wup_l  = Wup8  + (size_t)(l - 1) * (size_t)H * (size_t)H;
                            const int8_t *Wgup_l = Wgup8 + (size_t)(l - 1) * (size_t)H * (size_t)V30_ZONES;
                            const int8_t *sp_lo  = ws->s[l - 1];
                            for (int32_t i = 0; i < H; i++) {
                                int32_t si = (int32_t)sp_lo[i];
                                if (si == 0) continue;
                                const int8_t *wu = Wup_l + (size_t)i * (size_t)H;
                                const int8_t *wg = Wgup_l + (size_t)i * (size_t)V30_ZONES;
                                for (int32_t j = 0; j < H; j++) ws->in_u[j] += si * (int32_t)wu[j];
                                for (int32_t ts = 0; ts < V30_ZONES; ts++) in_g[ts] += si * (int32_t)wg[ts];
                            }
                        }

                        /* 3. Bank-Gated State Update (4 timescale zones) */
                        const int32_t *bu_l = bu_e + (size_t)l * (size_t)H;
                        const int32_t *bg_l = bg_e + (size_t)l * (size_t)V30_ZONES;
                        for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                            int32_t ig = (l == 0)
                                ? ((in_g_rsh > 0) ? v28_shr_trunc(in_g[ts], in_g_rsh) : in_g[ts])
                                : v28_shr_trunc(in_g[ts], up_g_rsh);
                            int32_t ar = bg_l[ts] + v28_shr_trunc(g_rec_sum[ts], rec_g_rsh) + ig;
                            int32_t al = v28_clamp_i32((ar + 64) >> 3, 0, 16);
                            ws->alpha[l][ts] = al;
                            int32_t ad = al * (16 - al);
                            if (ar > -112 && ar < 112 && ad < 8) ad = 8;

                            int32_t j0 = ts * Hz, j1 = j0 + Hz;
                            for (int32_t j = j0; j < j1; j++) {
                                int32_t ru = (rec_u_rsh > 0)
                                    ? v28_shr_trunc(ws->u_rec_sum[j], rec_u_rsh)
                                    : (ws->u_rec_sum[j] << (-rec_u_rsh));
                                int32_t iu = (l == 0)
                                    ? ((in_u_sh >= 0) ? (ws->in_u[j] << in_u_sh) : v28_shr_trunc(ws->in_u[j], -in_u_sh))
                                    : v28_shr_trunc(ws->in_u[j], up_u_rsh);
                                int32_t ur = bu_l[j] + ru + iu;
                                int32_t u  = v28_int_tanh_q8(ur);
                                int32_t mp = ws->m[l][j];
                                int32_t mn = v28_shr4_round(al * mp + (16 - al) * u);
                                ws->m[l][j] = mn;
                                int32_t ud_raw = 256 - ((u * u) >> 8);
                                if (ud_raw < 8) ud_raw = 8;
                                int32_t gd_raw = v28_clamp_i32(v28_shr_trunc((mp - u) * ad, 7), -256, 256);
                                if (use_tern == 0) {
                                    ws->ud[l][j] = ud_raw;
                                    ws->gd[l][j] = gd_raw;
                                    int8_t sj = (int8_t)v28_clamp_i32(v28_shr_trunc(mn, 5), -7, 7);
                                    ws->s[l][j] = sj;
                                    if (sj != 0) fire_cnt[(size_t)l * (size_t)H + (size_t)j]++;
                                } else if (use_tern == 1) {
                                    int32_t ti = (int32_t)T_thr[(size_t)l * (size_t)H + (size_t)j];
                                    int8_t sj = (mn > ti) ? (int8_t)1 : ((mn < -ti) ? (int8_t)-1 : (int8_t)0);
                                    /* Straight-through Int-eProp: T_thr can reach ~100..230 on saturated tanh [-256,256],
                                     * so gating out |mn| < T/2 would block the entire linear tanh region (ud_raw=256). */
                                    ws->ud[l][j] = ud_raw;
                                    ws->gd[l][j] = gd_raw;
                                    ws->s[l][j] = sj;
                                    if (sj != 0) fire_cnt[(size_t)l * (size_t)H + (size_t)j]++;
                                } else {
                                    /* Store raw derivatives; k-WTA loop below applies bank threshold & gating */
                                    ws->ud[l][j] = ud_raw;
                                    ws->gd[l][j] = gd_raw;
                                }
                            }
                        }
                        if (use_tern == 2) {
                            int32_t k_wta = V30_HG >> density_shift;
                            if (k_wta < 1) k_wta = 1;
                            for (int32_t g = 0; g < n_banks; g++) {
                                int32_t base = g * V30_HG;
                                int32_t ti = v31_kwta_bank64(ws->m[l] + base, k_wta, ws->s[l] + base, NULL);
                                int32_t lo_t = ti >> 1;
                                int32_t hi_t = ti << 1;
                                for (int32_t p = 0; p < V30_HG; p++) {
                                    int32_t j = base + p;
                                    int32_t mv = ws->m[l][j];
                                    int32_t am = (mv >= 0) ? mv : -mv;
                                    if (!(am >= lo_t && am <= hi_t)) {
                                        ws->ud[l][j] = 0;
                                        ws->gd[l][j] = 0;
                                    }
                                    if (ws->s[l][j] != 0) fire_cnt[(size_t)l * (size_t)H + (size_t)j]++;
                                }
                            }
                        }

                        /* 4. Update Forward-Only Leaky int8 Presynaptic Traces (exact (16-al) scaling, 0 slow-bank truncation!) */
                        if (train_l) {
                            int32_t add_bin[V30_ZONES];
                            for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                                int32_t al = ws->alpha[l][ts];
                                int32_t ab = v28_shr4_round((16 - al) * 127);
                                add_bin[ts] = ab;
                                int32_t zb = v28_shr4_round((int32_t)ws->z_bu[l][ts] * al) + ab;
                                ws->z_bu[l][ts] = (int8_t)v28_clamp_i32(zb, -127, 127);
                            }
                            if (rec_act) {
                                for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                                    int32_t al = ws->alpha[l][ts];
                                    int32_t omp = 16 - al;
                                    int32_t p0 = ts * Hz, p1 = p0 + Hz;
                                    for (int32_t p = p0; p < p1; p++) {
                                        int32_t zv = v28_shr4_round((int32_t)ws->z_rec[l][p] * al + omp * ((int32_t)ws->s_prev[l][p] * s_trace_mul));
                                        ws->z_rec[l][p] = (int8_t)v28_clamp_i32(zv, -127, 127);
                                    }
                                }
                            }
                            if (l == 0) {
                                for (int32_t si = 0; si < n_seen; si++) {
                                    int32_t f = ws->slist[si];
                                    for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                                        ws->z_in[f][ts] = (int8_t)v28_shr4_round((int32_t)ws->z_in[f][ts] * ws->alpha[0][ts]);
                                    }
                                }
                                for (int32_t a = 0; a < nin; a++) {
                                    int32_t f = act_in[a];
                                    if (!ws->sflag[f]) { ws->sflag[f] = 1u; ws->slist[n_seen++] = f; }
                                    for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                                        ws->z_in[f][ts] = (int8_t)v28_clamp_i32((int32_t)ws->z_in[f][ts] + add_bin[ts], -127, 127);
                                    }
                                }
                                if (use_tok_emb) {
                                    tvis[x_tok] = 1u;
                                    int32_t found = -1;
                                    for (int32_t r = 0; r < n_ring; r++) {
                                        for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                                            ws->tk_w[r][ts] = (int8_t)v28_shr4_round((int32_t)ws->tk_w[r][ts] * ws->alpha[0][ts]);
                                        }
                                        if (ws->tk_id[r] == x_tok) found = r;
                                    }
                                    if (found >= 0) {
                                        for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                                            ws->tk_w[found][ts] = (int8_t)v28_clamp_i32((int32_t)ws->tk_w[found][ts] + add_bin[ts], -127, 127);
                                        }
                                    } else if (n_ring < V30_TOK_RING) {
                                        ws->tk_id[n_ring] = x_tok;
                                        for (int32_t ts = 0; ts < V30_ZONES; ts++) ws->tk_w[n_ring][ts] = (int8_t)add_bin[ts];
                                        n_ring++;
                                    } else {
                                        int32_t ev = 0;
                                        int32_t min_sum = (int32_t)ws->tk_w[0][0] + ws->tk_w[0][1] + ws->tk_w[0][2] + ws->tk_w[0][3];
                                        for (int32_t r = 1; r < V30_TOK_RING; r++) {
                                            int32_t sm = (int32_t)ws->tk_w[r][0] + ws->tk_w[r][1] + ws->tk_w[r][2] + ws->tk_w[r][3];
                                            if (sm < min_sum) { min_sum = sm; ev = r; }
                                        }
                                        ws->tk_id[ev] = x_tok;
                                        for (int32_t ts = 0; ts < V30_ZONES; ts++) ws->tk_w[ev][ts] = (int8_t)add_bin[ts];
                                    }
                                }
                            } else {
                                const int8_t *sp_lo = ws->s[l - 1];
                                for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                                    int32_t al = ws->alpha[l][ts];
                                    int32_t omp = 16 - al;
                                    int8_t *zp = ws->z_up[l][ts];
                                    for (int32_t i = 0; i < H; i++) {
                                        int32_t zv = v28_shr4_round((int32_t)zp[i] * al + omp * ((int32_t)sp_lo[i] * s_trace_mul));
                                        zp[i] = (int8_t)v28_clamp_i32(zv, -127, 127);
                                    }
                                }
                            }
                        }

                        /* 5. Add Layer l Residual Readout into Cumulative Stage-1 & Stage-2 Logits */
                        if (use_dfa != 2 || l == end_layer) {
                            const int8_t *Woc_l = Wocls8 + (size_t)l * (size_t)H * (size_t)V_cls;
                            int32_t l_sc[256];
                            memset(l_sc, 0, (size_t)V_cls * sizeof(int32_t));
                            for (int32_t j = 0; j < H; j++) {
                                int32_t sj = (int32_t)ws->s[l][j];
                                if (sj == 0) continue;
                                const int8_t *wo = Woc_l + (size_t)j * (size_t)V_cls;
                                for (int32_t c = 0; c < V_cls; c++) l_sc[c] += sj * (int32_t)wo[c];
                            }
                            for (int32_t c = 0; c < V_cls; c++) {
                                ws->sc_c[c] += (out_cls_rsh > 0) ? v28_shr_trunc(l_sc[c], out_cls_rsh) : l_sc[c];
                            }
                        }
                        if ((use_dfa != 2 || l == end_layer) && do_s2 && H_s2 > 0) {
                            const int8_t *Wow_l = Wowrd8 + (size_t)l * (size_t)H_s2 * (size_t)V_wrd;
                            int32_t l_sw[128];
                            memset(l_sw, 0, (size_t)Mc * sizeof(int32_t));
                            for (int32_t k = 0; k < H_s2; k++) {
                                int32_t sk = (int32_t)ws->s[l][s2_off + k];
                                if (sk == 0) continue;
                                const int8_t *ww = Wow_l + (size_t)k * (size_t)V_wrd + coff;
                                for (int32_t m = 0; m < Mc; m++) l_sw[m] += sk * (int32_t)ww[m];
                            }
                            for (int32_t m = 0; m < Mc; m++) {
                                ws->sc_w[m] += (out_wrd_rsh > 0) ? v28_shr_trunc(l_sw[m], out_wrd_rsh) : l_sw[m];
                            }
                        }

                        /* 6. If final layer & DeltaMem enabled, run causal Bipolar-Delta Read! */
                        if (do_mem && l == end_layer) {
                            uint32_t k1  = tok_key_u32[x_tok];
                            uint32_t k2  = tok_key_u32[x_t2];
                            uint32_t k3  = tok_key_u32[x_t3];
                            uint32_t kc1 = cls_key_u32[tok_to_cls[x_tok]];
                            uint32_t kc2 = cls_key_u32[tok_to_cls[x_t2]];
                            const int8_t *s_top = (n_layers >= 2) ? ws->s[end_layer] : NULL;
                            for (int32_t h = 0; h < n_mem_heads; h++) {
                                uint32_t ku = v30_build_head_key_u32(
                                    h, k1, k2, k3, kc1, kc2, ws->s[0], s_top, n_layers, H
                                );
                                ws->mem_keys[h] = ku;
                                uint32_t act = v30_delta_head_read(ws->S_mem[h], ku, ws->r_mem[h]);
                                ws->r_act[h] = act;
                                int32_t cb = h & 3;
                                if (act & 2u) {
                                    const uint16_t *cv = cls_val_u16 + (size_t)cb * (size_t)V_cls;
                                    int32_t wmh = (int32_t)Wmc8[h];
                                    for (int32_t c = 0; c < V_cls; c++) {
                                        int32_t sc = v30_bipolar_dot16(ws->r_mem[h] + 16, cv[c]);
                                        ws->mem_cs[h][c] = (int8_t)sc;
                                        if (wmh != 0) ws->sc_c[c] += v28_shr_trunc(wmh * sc, 4);
                                    }
                                }
                                if (do_s2 && (act & 1u)) {
                                    const uint16_t *wv = wrd_val_u16 + (size_t)cb * (size_t)V_wrd + coff;
                                    int32_t wmh = (int32_t)Wmw8[h];
                                    for (int32_t m = 0; m < Mc; m++) {
                                        int32_t sc = v30_bipolar_dot16(ws->r_mem[h], wv[m]);
                                        ws->mem_ws[h][m] = (int8_t)sc;
                                        if (wmh != 0) ws->sc_w[m] += v28_shr_trunc(wmh * sc, 4);
                                    }
                                }
                            }
                        }

                        /* 7. Local-Loss Boltzmann Error & Strictly 1-Hop Int-eProp Update! */
                        int32_t do_upd = (local_mode == 1) || (l == end_layer);
                        if (!do_upd) continue;

                        v30_int_boltzmann_q16(ws->sc_c, V_cls, exp_lut, lut_len, ws->pr_c);
                        for (int32_t c = 0; c < V_cls; c++) {
                            ws->err_c[c] = v28_shr4_round(((c == y_c) ? 65536 : 0) - ws->pr_c[c]);
                        }
                        if (do_s2) {
                            v30_int_boltzmann_q16(ws->sc_w, Mc, exp_lut, lut_len, ws->pr_w);
                            for (int32_t m = 0; m < Mc; m++) {
                                ws->err_w[m] = v28_shr4_round(((m == y_m) ? 65536 : 0) - ws->pr_w[m]);
                            }
                        }

                        /* Shared biases & Delta-Mem readout weights update at final output */
                        if (l == end_layer) {
                            if (local_mode != 0 || active_layer == 0) {
                                for (int32_t c = 0; c < V_cls; c++) Ab_c[c] += ws->err_c[c];
                                if (do_s2) {
                                    for (int32_t m = 0; m < Mc; m++) Ab_w[coff + m] += ws->err_w[m];
                                }
                            }
                            if (do_mem) {
                                for (int32_t h = 0; h < n_mem_heads; h++) {
                                    if (ws->r_act[h] & 2u) {
                                        int32_t g = 0;
                                        for (int32_t c = 0; c < V_cls; c++) g += ws->err_c[c] * (int32_t)ws->mem_cs[h][c];
                                        A_memc[h] += v28_shr_trunc(g, 6);
                                    }
                                    if (do_s2 && (ws->r_act[h] & 1u)) {
                                        int32_t g = 0;
                                        for (int32_t m = 0; m < Mc; m++) g += ws->err_w[m] * (int32_t)ws->mem_ws[h][m];
                                        A_memw[h] += v28_shr_trunc(g, 6);
                                    }
                                }
                            }
                        }

                        /* Determine which layer(s) receive 1-hop update right now */
                        int32_t u_lo = (local_mode == 2) ? 0 : l;
                        int32_t u_hi = l;
                        for (int32_t ul = u_lo; ul <= u_hi; ul++) {
                            /* 7a. Update Layer ul readout heads + compute 1-hop / DFA latch credit d_lat */
                            const int32_t do_head_ul = (use_dfa != 2) || (ul == end_layer);
                            const int32_t is_hid     = (ul < end_layer);
                            const int32_t want_woc   = (use_dfa == 0) || (use_dfa == 3) || ((use_dfa == 1 || use_dfa == 2) && !is_hid);
                            const int32_t want_dfa   = (use_dfa == 4) || ((use_dfa >= 1 && use_dfa <= 3) && is_hid);
                            const int8_t *Woc_ul = Wocls8 + (size_t)ul * (size_t)H * (size_t)V_cls;
                            const int8_t *B_ul   = want_dfa ? (B_cls + (size_t)ul * (size_t)H * (size_t)V_cls) : NULL;
                            int32_t *Aoc_ul = A_ocls + (size_t)ul * (size_t)H * (size_t)V_cls;
                            for (int32_t j = 0; j < H; j++) {
                                int32_t dj = 0;
                                if (want_woc) {
                                    const int8_t *wo = Woc_ul + (size_t)j * (size_t)V_cls;
                                    int32_t d_sum = 0;
                                    for (int32_t c = 0; c < V_cls; c++) d_sum += ws->err_c[c] * (int32_t)wo[c];
                                    dj += v28_shr_trunc(d_sum, 8);
                                }
                                if (want_dfa) {
                                    const int8_t *bo = B_ul + (size_t)j * (size_t)V_cls;
                                    int32_t b_sum = 0;
                                    for (int32_t c = 0; c < V_cls; c++) b_sum += ws->err_c[c] * (int32_t)bo[c];
                                    dj += (dfa_rsh > 0) ? v28_shr_trunc(b_sum, dfa_rsh) : b_sum;
                                }
                                ws->d_lat[j] = dj;
                                if (do_head_ul) {
                                    int32_t sj = (int32_t)ws->s[ul][j];
                                    if (sj != 0) {
                                        int32_t *ao = Aoc_ul + (size_t)j * (size_t)V_cls;
                                        for (int32_t c = 0; c < V_cls; c++) ao[c] += sj * ws->err_c[c];
                                    }
                                }
                            }
                            if (do_head_ul && do_s2 && H_s2 > 0) {
                                const int8_t *Wow_ul = Wowrd8 + (size_t)ul * (size_t)H_s2 * (size_t)V_wrd;
                                int32_t *Aow_ul = A_owrd + (size_t)ul * (size_t)H_s2 * (size_t)V_wrd;
                                for (int32_t k = 0; k < H_s2; k++) {
                                    int32_t sk = (int32_t)ws->s[ul][s2_off + k];
                                    const int8_t *ww = Wow_ul + (size_t)k * (size_t)V_wrd + coff;
                                    int32_t d_sum = 0;
                                    for (int32_t m = 0; m < Mc; m++) d_sum += ws->err_w[m] * (int32_t)ww[m];
                                    ws->d_lat[s2_off + k] += v28_shr_trunc(d_sum, s2_cred_rsh);
                                    if (sk != 0) {
                                        int32_t *aw = Aow_ul + (size_t)k * (size_t)V_wrd + coff;
                                        for (int32_t m = 0; m < Mc; m++) aw[m] += sk * ws->err_w[m];
                                    }
                                }
                            }

                            /* 7b. Postsynaptic du[j] & zone gate delta dg_zone[ts] */
                            int32_t dg_zone[V30_ZONES];
                            for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                                int32_t j0 = ts * Hz, j1 = j0 + Hz;
                                int32_t gsum = 0;
                                for (int32_t j = j0; j < j1; j++) {
                                    int32_t dj = ws->d_lat[j];
                                    ws->du[j] = v28_clamp_i32(v28_shr_trunc(dj * ws->ud[ul][j], 8), -512, 512);
                                    gsum += v28_shr_trunc(dj * ws->gd[ul][j], 8);
                                }
                                dg_zone[ts] = v28_clamp_i32(v28_shr_trunc(gsum, gd_rsh), -512, 512);
                            }

                            /* 7c. Accumulate biases & intra-bank recurrence (overflow-free int8*int16->int32) */
                            int32_t *Abu_ul = Ab_u + (size_t)ul * (size_t)H;
                            int32_t *Abg_ul = Ab_g + (size_t)ul * (size_t)V30_ZONES;
                            for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                                int32_t zbq = (int32_t)ws->z_bu[ul][ts];
                                Abg_ul[ts] += zbq * dg_zone[ts];
                                if (zbq != 0) {
                                    int32_t j0 = ts * Hz, j1 = j0 + Hz;
                                    for (int32_t j = j0; j < j1; j++) Abu_ul[j] += zbq * ws->du[j];
                                }
                            }
                            if (rec_act) {
                                int32_t *Aur_ul = A_urec + (size_t)ul * (size_t)H * (size_t)V30_HG;
                                int32_t *Agr_ul = A_grec + (size_t)ul * (size_t)H;
                                for (int32_t g = 0; g < n_banks; g++) {
                                    int32_t base = g * V30_HG;
                                    int32_t ts = base / Hz;
                                    int32_t dgz = dg_zone[ts];
                                    for (int32_t p = 0; p < V30_HG; p++) {
                                        int32_t zq = (int32_t)ws->z_rec[ul][base + p];
                                        if (zq == 0) continue;
                                        Agr_ul[base + p] += zq * dgz;
                                        int32_t *au = Aur_ul + (size_t)(base + p) * (size_t)V30_HG;
                                        for (int32_t k = 0; k < V30_HG; k++) au[k] += zq * ws->du[base + k];
                                    }
                                }
                            }

                            /* 7d. Accumulate Layer ul Input weights (L0: MH+TokEmb; L>=1: W_up + W_g_up) */
                            if (ul == 0) {
                                for (int32_t si = 0; si < n_seen; si++) {
                                    int32_t f = ws->slist[si];
                                    int32_t *au_f = A_uin + (size_t)f * (size_t)H;
                                    int32_t *ag_f = A_gin + (size_t)f * (size_t)V30_ZONES;
                                    for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                                        int32_t zq = (int32_t)ws->z_in[f][ts];
                                        if (zq == 0) continue;
                                        ag_f[ts] += zq * dg_zone[ts];
                                        int32_t j0 = ts * Hz, j1 = j0 + Hz;
                                        for (int32_t j = j0; j < j1; j++) au_f[j] += zq * ws->du[j];
                                    }
                                }
                                if (use_tok_emb) {
                                    for (int32_t r = 0; r < n_ring; r++) {
                                        int32_t tk = (int32_t)ws->tk_id[r];
                                        int32_t *atu = A_toku  + (size_t)tk * (size_t)H;
                                        int32_t *atg = A_tokgb + (size_t)tk * (size_t)V30_ZONES;
                                        for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                                            int32_t zq = (int32_t)ws->tk_w[r][ts];
                                            if (zq == 0) continue;
                                            atg[ts] += zq * dg_zone[ts];
                                            int32_t j0 = ts * Hz, j1 = j0 + Hz;
                                            for (int32_t j = j0; j < j1; j++) atu[j] += zq * ws->du[j];
                                        }
                                    }
                                }
                            } else {
                                int32_t *Aup_ul  = A_up  + (size_t)(ul - 1) * (size_t)H * (size_t)H;
                                int32_t *Agup_ul = A_gup + (size_t)(ul - 1) * (size_t)H * (size_t)V30_ZONES;
                                for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                                    const int8_t *zp = ws->z_up[ul][ts];
                                    int32_t dgz = dg_zone[ts];
                                    int32_t j0 = ts * Hz, j1 = j0 + Hz;
                                    for (int32_t i = 0; i < H; i++) {
                                        int32_t zq = (int32_t)zp[i];
                                        if (zq == 0) continue;
                                        Agup_ul[(size_t)i * (size_t)V30_ZONES + (size_t)ts] += zq * dgz;
                                        int32_t *au = Aup_ul + (size_t)i * (size_t)H;
                                        for (int32_t j = j0; j < j1; j++) au[j] += zq * ws->du[j];
                                    }
                                }
                            }
                        }
                    }

                    /* --- Causal Bipolar-Delta Fast-Weight Write AFTER scoring y_tok --- */
                    if (do_mem) {
                        for (int32_t h = 0; h < n_mem_heads; h++) {
                            int32_t cb = h & 3;
                            uint32_t val_u32 = tok_val_u32[(size_t)cb * (size_t)V_wrd + (size_t)y_tok];
                            v30_delta_head_write(ws->S_mem[h], ws->mem_keys[h], val_u32, h, delta_overwrite);
                        }
                    }

                    rec_act = 1;
                }

                /* Fast sparse reset of z_in & sflag for next chunk */
                for (int32_t si = 0; si < n_seen; si++) {
                    int32_t f = ws->slist[si];
                    ws->sflag[f] = 0u;
                    ws->z_in[f][0] = ws->z_in[f][1] = ws->z_in[f][2] = ws->z_in[f][3] = 0;
                }
            }
        }

        /* --- Deterministic Thread Reduction into Thread 0 --- */
        if (n_th > 1) {
            for (int32_t c = 0; c < V_cls; c++) t_cvis[0][c] |= t_cvis[1][c];
            for (int32_t v = 0; v < V_wrd; v++) t_tvis[0][v] |= t_tvis[1][v];
            if (local_mode != 0 || active_layer == 0) {
                for (size_t i = 0; i < sz_uin; i++) t_Auin[0][i] += t_Auin[1][i];
                memset(t_Auin[1], 0, sz_uin * sizeof(int32_t));
                for (size_t i = 0; i < sz_gin; i++) t_Agin[0][i] += t_Agin[1][i];
                memset(t_Agin[1], 0, sz_gin * sizeof(int32_t));
                if (use_tok_emb) {
                    for (int32_t v = 0; v < V_wrd; v++) {
                        if (!t_tvis[0][v]) continue;
                        size_t off_u = (size_t)v * (size_t)H;
                        for (int32_t j = 0; j < H; j++) {
                            t_Atoku[0][off_u + j] += t_Atoku[1][off_u + j];
                            t_Atoku[1][off_u + j] = 0;
                        }
                        size_t off_g = (size_t)v * (size_t)V30_ZONES;
                        for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                            t_Atokgb[0][off_g + ts] += t_Atokgb[1][off_g + ts];
                            t_Atokgb[1][off_g + ts] = 0;
                        }
                    }
                }
                for (int32_t c = 0; c < V_cls; c++) { t_Abc[0][c] += t_Abc[1][c]; t_Abc[1][c] = 0; }
                if (has_s2) {
                    for (int32_t c = 0; c < V_cls; c++) {
                        if (!t_cvis[0][c]) continue;
                        uint16_t coff = cls_off[c];
                        int32_t Mc = (int32_t)(cls_off[c + 1] - coff);
                        for (int32_t m = 0; m < Mc; m++) {
                            t_Abw[0][coff + m] += t_Abw[1][coff + m];
                            t_Abw[1][coff + m] = 0;
                        }
                    }
                }
            }
            int32_t rl_lo = (local_mode == 0) ? active_layer : 0;
            int32_t rl_hi = end_layer;
            for (int32_t l = rl_lo; l <= rl_hi; l++) {
                if (l >= 1) {
                    size_t off_up  = (size_t)(l - 1) * (size_t)H * (size_t)H;
                    size_t n_up    = (size_t)H * (size_t)H;
                    for (size_t i = 0; i < n_up; i++) { t_Aup[0][off_up + i] += t_Aup[1][off_up + i]; t_Aup[1][off_up + i] = 0; }
                    size_t off_gup = (size_t)(l - 1) * (size_t)H * (size_t)V30_ZONES;
                    size_t n_gup   = (size_t)H * (size_t)V30_ZONES;
                    for (size_t i = 0; i < n_gup; i++) { t_Agup[0][off_gup + i] += t_Agup[1][off_gup + i]; t_Agup[1][off_gup + i] = 0; }
                }
                size_t off_ur = (size_t)l * (size_t)H * (size_t)V30_HG;
                size_t n_ur   = (size_t)H * (size_t)V30_HG;
                for (size_t i = 0; i < n_ur; i++) { t_Aurec[0][off_ur + i] += t_Aurec[1][off_ur + i]; t_Aurec[1][off_ur + i] = 0; }
                size_t off_gr = (size_t)l * (size_t)H;
                for (int32_t j = 0; j < H; j++) {
                    t_Agrec[0][off_gr + j] += t_Agrec[1][off_gr + j]; t_Agrec[1][off_gr + j] = 0;
                    t_Abu[0][off_gr + j]   += t_Abu[1][off_gr + j];   t_Abu[1][off_gr + j] = 0;
                }
                size_t off_bg = (size_t)l * (size_t)V30_ZONES;
                for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                    t_Abg[0][off_bg + ts] += t_Abg[1][off_bg + ts]; t_Abg[1][off_bg + ts] = 0;
                }
                size_t off_oc = (size_t)l * (size_t)H * (size_t)V_cls;
                size_t n_oc   = (size_t)H * (size_t)V_cls;
                for (size_t i = 0; i < n_oc; i++) { t_Aocls[0][off_oc + i] += t_Aocls[1][off_oc + i]; t_Aocls[1][off_oc + i] = 0; }
                if (H_s2 > 0) {
                    size_t base_ow = (size_t)l * (size_t)H_s2 * (size_t)V_wrd;
                    for (int32_t c = 0; c < V_cls; c++) {
                        if (!t_cvis[0][c]) continue;
                        uint16_t coff = cls_off[c];
                        int32_t Mc = (int32_t)(cls_off[c + 1] - coff);
                        if (Mc <= 1) continue;
                        for (int32_t k = 0; k < H_s2; k++) {
                            size_t row = base_ow + (size_t)k * (size_t)V_wrd + coff;
                            for (int32_t m = 0; m < Mc; m++) {
                                t_Aowrd[0][row + m] += t_Aowrd[1][row + m];
                                t_Aowrd[1][row + m] = 0;
                            }
                        }
                    }
                }
            }
            if (do_mem) {
                for (int32_t h = 0; h < n_mem_heads; h++) {
                    t_Amemc[0][h] += t_Amemc[1][h]; t_Amemc[1][h] = 0;
                    t_Amemw[0][h] += t_Amemw[1][h]; t_Amemw[1][h] = 0;
                }
            }
        }

        /* --- Pure-Integer L1-Adam Minibatch Updates (100% Bit-Exact!) --- */
        int32_t rl_lo = (local_mode == 0) ? active_layer : 0;
        int32_t rl_hi = end_layer;

        if (rl_lo == 0) {
            v30_l1adam_i16_arr((int64_t)sz_uin, W_u_in, Wuin8, t_Auin[0], M_u_in, V_u_in, step_w, 64, wd_shift, 8128);
            v30_l1adam_i16_arr((int64_t)sz_gin, W_g_in, Wgin8, t_Agin[0], M_g_in, V_g_in, step_g, 64, wd_shift, 8128);
            if (use_tok_emb) {
                for (int32_t v = 0; v < V_wrd; v++) {
                    if (!t_tvis[0][v]) continue;
                    size_t off_u = (size_t)v * (size_t)H;
                    v30_l1adam_i16_arr(H, W_tok_u + off_u, Wtoku8 + off_u, t_Atoku[0] + off_u,
                                       M_tok_u + off_u, V_tok_u + off_u, step_tok, 64, wd_shift_wrd, 8128);
                    size_t off_g = (size_t)v * (size_t)V30_ZONES;
                    v30_l1adam_i16_arr(V30_ZONES, W_tok_gb + off_g, Wtokg8 + off_g, t_Atokgb[0] + off_g,
                                       M_tok_gb + off_g, V_tok_gb + off_g, step_g, 64, wd_shift, 8128);
                }
            }
            v30_l1adam_i32_arr(V_cls, b_cls, bc_e, 5, t_Abc[0], Mb_cls, Vb_cls, step_cls, 64, 16384);
            if (has_s2) {
                for (int32_t c = 0; c < V_cls; c++) {
                    if (!t_cvis[0][c]) continue;
                    uint16_t coff = cls_off[c];
                    int32_t Mc = (int32_t)(cls_off[c + 1] - coff);
                    if (Mc <= 1) continue;
                    v30_l1adam_i32_arr(Mc, b_wrd + coff, bw_e + coff, 5,
                                       t_Abw[0] + coff, Mb_wrd + coff, Vb_wrd + coff, step_wrd, 64, 16384);
                }
            }
        }

        for (int32_t l = rl_lo; l <= rl_hi; l++) {
            if (l >= 1) {
                size_t off_up  = (size_t)(l - 1) * (size_t)H * (size_t)H;
                size_t off_gup = (size_t)(l - 1) * (size_t)H * (size_t)V30_ZONES;
                v30_l1adam_i16_arr((int64_t)H * (int64_t)H, W_up + off_up, Wup8 + off_up,
                                   t_Aup[0] + off_up, M_up + off_up, V_up + off_up, step_w, 64, wd_shift, 8128);
                v30_l1adam_i16_arr((int64_t)H * (int64_t)V30_ZONES, W_g_up + off_gup, Wgup8 + off_gup,
                                   t_Agup[0] + off_gup, M_g_up + off_gup, V_g_up + off_gup, step_g, 64, wd_shift, 8128);
            }
            size_t off_ur = (size_t)l * (size_t)H * (size_t)V30_HG;
            size_t off_gr = (size_t)l * (size_t)H;
            size_t off_bg = (size_t)l * (size_t)V30_ZONES;
            size_t off_oc = (size_t)l * (size_t)H * (size_t)V_cls;
            v30_l1adam_i16_arr((int64_t)H * (int64_t)V30_HG, W_u_rec + off_ur, Wurec8 + off_ur,
                               t_Aurec[0] + off_ur, M_u_rec + off_ur, V_u_rec + off_ur, step_w, 64, wd_shift, 8128);
            v30_l1adam_i16_arr(H, W_g_rec + off_gr, Wgrec8 + off_gr,
                               t_Agrec[0] + off_gr, M_g_rec + off_gr, V_g_rec + off_gr, step_g, 64, wd_shift, 8128);
            v30_l1adam_i32_arr(H, b_u + off_gr, bu_e + off_gr, 5,
                               t_Abu[0] + off_gr, Mb_u + off_gr, Vb_u + off_gr, step_w, 64, 16384);
            v30_l1adam_i32_arr(V30_ZONES, b_g + off_bg, bg_e + off_bg, 6,
                               t_Abg[0] + off_bg, Mb_g + off_bg, Vb_g + off_bg, step_g, 64, 8192);
            if (use_dfa != 2 || l == end_layer) {
                v30_l1adam_i16_arr((int64_t)H * (int64_t)V_cls, W_out_cls + off_oc, Wocls8 + off_oc,
                                   t_Aocls[0] + off_oc, M_out_cls + off_oc, V_out_cls + off_oc, step_cls, 64, wd_shift, 8128);
                if (H_s2 > 0) {
                    size_t base_ow = (size_t)l * (size_t)H_s2 * (size_t)V_wrd;
                    for (int32_t c = 0; c < V_cls; c++) {
                        if (!t_cvis[0][c]) continue;
                        uint16_t coff = cls_off[c];
                        int32_t Mc = (int32_t)(cls_off[c + 1] - coff);
                        if (Mc <= 1) continue;
                        for (int32_t k = 0; k < H_s2; k++) {
                            size_t row = base_ow + (size_t)k * (size_t)V_wrd + coff;
                            v30_l1adam_i16_arr(Mc, W_out_wrd + row, Wowrd8 + row,
                                               t_Aowrd[0] + row, M_out_wrd + row, V_out_wrd + row,
                                               step_wrd, 64, wd_shift_wrd, 8128);
                        }
                    }
                }
            }
        }

        if (do_mem) {
            v30_l1adam_i16_arr(n_mem_heads, W_mem_cls, Wmc8, t_Amemc[0], M_mem_cls, V_mem_cls, step_mem, 64, 0, 8128);
            v30_l1adam_i16_arr(n_mem_heads, W_mem_wrd, Wmw8, t_Amemw[0], M_mem_wrd, V_mem_wrd, step_mem, 64, 0, 8128);
        }

        /* v31 Minibatch Fire-Count Reduction & Pure-Integer Homeostasis */
        {
            int32_t mb_toks = 0;
            for (int32_t bi = 0; bi < nb; bi++) {
                int32_t cid = chunk_order[b0 + bi];
                int32_t cl = chunk_off[cid + 1] - chunk_off[cid];
                if (cl >= 2) mb_toks += (cl - 1);
            }
            total_toks_seen += (uint64_t)mb_toks;
            int32_t target = mb_toks >> density_shift;
            for (int32_t l = 0; l <= end_layer; l++) {
                size_t loff = (size_t)l * (size_t)H;
                for (int32_t j = 0; j < H; j++) {
                    int32_t fc = t_fire[0][loff + j];
                    t_fire[0][loff + j] = 0;
                    if (n_th > 1) {
                        fc += t_fire[1][loff + j];
                        t_fire[1][loff + j] = 0;
                    }
                    ep_fire[loff + j] += (uint64_t)(uint32_t)fc;
                    if (use_tern == 1 && l >= rl_lo && l <= rl_hi) {
                        int32_t nt = (int32_t)T_thr[loff + j];
                        if (fc > target) {
                            nt = (nt + 1 > t_max) ? t_max : (nt + 1);
                            T_thr[loff + j] = (int16_t)nt;
                        } else if (fc < target) {
                            nt = (nt - 1 < t_min) ? t_min : (nt - 1);
                            T_thr[loff + j] = (int16_t)nt;
                        }
                    }
                }
            }
        }

        for (int th = 0; th < V30_MAX_T; th++) {
            memset(t_cvis[th], 0, (size_t)V_cls);
            memset(t_tvis[th], 0, (size_t)V_wrd);
        }
    }

    if (stats_out != NULL) {
        uint64_t tot_f = 0ULL, dead = 0ULL, sum_t = 0ULL;
        size_t n_act_lat = (size_t)(end_layer + 1) * (size_t)H;
        for (size_t i = 0; i < n_act_lat; i++) {
            tot_f += ep_fire[i];
            if (ep_fire[i] == 0ULL) dead++;
        }
        if (T_thr != NULL) {
            for (size_t i = 0; i < sz_bu; i++) sum_t += (uint64_t)(int64_t)T_thr[i];
        }
        stats_out[0] = tot_f;
        stats_out[1] = total_toks_seen * (uint64_t)n_act_lat;
        stats_out[2] = dead;
        stats_out[3] = sum_t;
    }

    free(ep_fire);
    free(Wuin8); free(Wgin8); free(Wtoku8); free(Wtokg8);
    free(Wup8); free(Wgup8); free(Wurec8); free(Wgrec8);
    free(Wocls8); free(Wowrd8);
    free(bu_e); free(bg_e); free(bc_e); free(bw_e);
    for (int th = 0; th < V30_MAX_T; th++) {
        free(t_Auin[th]); free(t_Agin[th]); free(t_Atoku[th]); free(t_Atokgb[th]);
        free(t_Aup[th]);  free(t_Agup[th]); free(t_Aurec[th]); free(t_Agrec[th]);
        free(t_Abu[th]);  free(t_Abg[th]);  free(t_Aocls[th]); free(t_Aowrd[th]);
        free(t_Abc[th]);  free(t_Abw[th]);  free(t_fire[th]);
        free(t_cvis[th]); free(t_tvis[th]); free(t_ws[th]);
    }
}

/* -------------------------------------------------------------------------
 * 2. v30 PURE-INT8 STREAMING INFERENCE (ZERO FLOATS, BIT-EXACT WITH GPU!)
 * ------------------------------------------------------------------------- */
void eval_v30_int8_stream_c(
    int32_t         N,
    const uint16_t *ids,
    const uint8_t  *reset_flags,     /* NULL or [N] (1 = reset chunk state at t) */
    const uint16_t *feat_table,      /* [V_wrd * K_in] */
    const uint32_t *tok_key_u32,     /* [V_wrd] */
    const uint32_t *cls_key_u32,     /* [256] */
    const uint32_t *tok_val_u32,     /* [4 * V_wrd] */
    const uint16_t *cls_val_u16,     /* [4 * 256] */
    const uint16_t *wrd_val_u16,     /* [4 * V_wrd] */
    const uint8_t  *tok_to_cls,
    const uint16_t *cls_off,
    const uint64_t *wrd_off,
    int32_t         K_in,
    int32_t         N_in,
    int32_t         V_cls,
    int32_t         V_wrd,
    int32_t         n_layers,
    int32_t         eval_layers,     /* 1..n_layers (subset prefix for progressive eval) */
    int32_t         H,
    int32_t         H_s2,
    int32_t         use_tok_emb,
    int32_t         n_mem_heads,
    int32_t         delta_overwrite,
    int32_t         in_u_sh,
    int32_t         in_g_rsh,
    int32_t         rec_u_rsh,
    int32_t         rec_g_rsh,
    int32_t         up_u_rsh,
    int32_t         up_g_rsh,
    int32_t         out_cls_rsh,
    int32_t         out_wrd_rsh,
    /* Quantized int8 weights + shifted biases */
    const int8_t   *Wuin8,  const int8_t  *Wgin8,
    const int8_t   *Wtoku8, const int8_t  *Wtokg8,
    const int8_t   *Wup8,   const int8_t  *Wgup8,
    const int8_t   *Wurec8, const int8_t  *Wgrec8,
    const int32_t  *bu_e,   const int32_t *bg_e,
    const int8_t   *Wocls8, const int8_t  *Wowrd8,
    const int32_t  *bc_e,   const int32_t *bw_e,
    const int8_t   *Wmc8,   const int8_t  *Wmw8,
    /* Outputs (residual logits to add to optional base_cls/base_wrd) */
    int32_t        *out_cls,         /* [N * V_cls] */
    int32_t        *out_wrd,         /* [wrd_off[N]] or NULL */
    uint64_t       *out_ns,
    int32_t         ternary_mode,    /* 0=v30 int4, 1=deadband T_thr, 2=per-bank k-WTA */
    int32_t         density_shift,   /* k_wta = 64 >> density_shift when ternary_mode == 2 */
    const int16_t  *T_thr            /* [n_layers * H] or NULL when ternary_mode != 1 */
) {
    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    if (eval_layers < 1) eval_layers = 1;
    if (eval_layers > n_layers) eval_layers = n_layers;
    if (density_shift < 1) density_shift = 1;
    if (density_shift > 5) density_shift = 5;
    const int32_t use_tern = (ternary_mode == 1 && T_thr != NULL) ? 1 : ((ternary_mode == 2) ? 2 : 0);
    const int32_t Hz = H / V30_ZONES;
    const int32_t n_banks = H / V30_HG;
    const int32_t s2_off = H - H_s2;
    const int32_t has_s2 = (out_wrd != NULL && wrd_off != NULL && bw_e != NULL);
    const int32_t do_mem = (n_mem_heads > 0 && eval_layers == n_layers &&
                            tok_key_u32 != NULL && cls_key_u32 != NULL &&
                            tok_val_u32 != NULL && cls_val_u16 != NULL && wrd_val_u16 != NULL);

    v30_ws_t *ws = (v30_ws_t *)calloc(1, sizeof(v30_ws_t));
    int32_t act_in[32];
    int32_t rec_act = 0;
    int32_t seg_start = 0;

    if (N > 0) {
        memset(out_cls, 0, (size_t)V_cls * sizeof(int32_t));
        if (has_s2 && wrd_off[1] > wrd_off[0]) {
            memset(out_wrd + wrd_off[0], 0, (size_t)(wrd_off[1] - wrd_off[0]) * sizeof(int32_t));
        }
    }

    for (int32_t t = 1; t < N; t++) {
        if (reset_flags != NULL && reset_flags[t]) {
            for (int32_t l = 0; l < eval_layers; l++) {
                memset(ws->m[l], 0, (size_t)H * sizeof(int32_t));
                memset(ws->s[l], 0, (size_t)H);
            }
            if (do_mem) {
                for (int32_t h = 0; h < n_mem_heads; h++) {
                    memset(ws->S_mem[h], 0, (size_t)(V30_MEM_D * V30_MEM_D) * sizeof(int16_t));
                }
            }
            rec_act = 0;
            seg_start = t;
            memset(out_cls + (size_t)t * (size_t)V_cls, 0, (size_t)V_cls * sizeof(int32_t));
            if (has_s2 && wrd_off[t + 1] > wrd_off[t]) {
                memset(out_wrd + wrd_off[t], 0, (size_t)(wrd_off[t + 1] - wrd_off[t]) * sizeof(int32_t));
            }
            continue;
        }

        uint16_t x_tok = ids[t - 1];
        uint16_t x_t2  = (t - 2 >= seg_start) ? ids[t - 2] : 0u;
        uint16_t x_t3  = (t - 3 >= seg_start) ? ids[t - 3] : 0u;
        uint16_t y_tok = ids[t];
        int32_t  y_c   = (int32_t)tok_to_cls[y_tok];
        uint16_t coff  = cls_off[y_c];
        int32_t  Mc    = (int32_t)(cls_off[y_c + 1] - coff);
        int32_t  do_s2 = (has_s2 && Mc > 1 && Mc <= 128);

        int32_t nin = 0;
        const uint16_t *ft = feat_table + (size_t)x_tok * (size_t)K_in;
        for (int32_t k = 0; k < K_in; k++) {
            uint16_t fid = ft[k];
            if (fid != 0xFFFFu && (int32_t)fid < N_in) act_in[nin++] = (int32_t)fid;
        }

        int32_t *oc = out_cls + (size_t)t * (size_t)V_cls;
        for (int32_t c = 0; c < V_cls; c++) oc[c] = bc_e[c];
        int32_t *ow = do_s2 ? (out_wrd + wrd_off[t]) : NULL;
        if (do_s2) {
            for (int32_t m = 0; m < Mc; m++) ow[m] = bw_e[coff + m];
        } else if (has_s2 && wrd_off[t + 1] > wrd_off[t]) {
            memset(out_wrd + wrd_off[t], 0, (size_t)(wrd_off[t + 1] - wrd_off[t]) * sizeof(int32_t));
        }

        for (int32_t l = 0; l < eval_layers; l++) {
            memcpy(ws->s_prev[l], ws->s[l], (size_t)H);

            memset(ws->u_rec_sum, 0, (size_t)H * sizeof(int32_t));
            int32_t g_rec_sum[V30_ZONES] = {0, 0, 0, 0};
            if (rec_act) {
                const int8_t *Wur_l = Wurec8 + (size_t)l * (size_t)H * (size_t)V30_HG;
                const int8_t *Wgr_l = Wgrec8 + (size_t)l * (size_t)H;
                for (int32_t g = 0; g < n_banks; g++) {
                    int32_t base = g * V30_HG;
                    int32_t ts = base / Hz;
                    int32_t *ud_p = ws->u_rec_sum + base;
                    for (int32_t p = 0; p < V30_HG; p++) {
                        int32_t sp = (int32_t)ws->s_prev[l][base + p];
                        if (sp == 0) continue;
                        g_rec_sum[ts] += sp * (int32_t)Wgr_l[base + p];
                        const int8_t *wu = Wur_l + (size_t)(base + p) * (size_t)V30_HG;
                        for (int32_t k = 0; k < V30_HG; k++) ud_p[k] += sp * (int32_t)wu[k];
                    }
                }
            }

            memset(ws->in_u, 0, (size_t)H * sizeof(int32_t));
            int32_t in_g[V30_ZONES] = {0, 0, 0, 0};
            if (l == 0) {
                for (int32_t a = 0; a < nin; a++) {
                    int32_t f = act_in[a];
                    const int8_t *wu = Wuin8 + (size_t)f * (size_t)H;
                    const int8_t *wg = Wgin8 + (size_t)f * (size_t)V30_ZONES;
                    for (int32_t j = 0; j < H; j++) ws->in_u[j] += (int32_t)wu[j];
                    for (int32_t ts = 0; ts < V30_ZONES; ts++) in_g[ts] += (int32_t)wg[ts];
                }
                if (use_tok_emb) {
                    const int8_t *wtu = Wtoku8 + (size_t)x_tok * (size_t)H;
                    const int8_t *wtg = Wtokg8 + (size_t)x_tok * (size_t)V30_ZONES;
                    for (int32_t j = 0; j < H; j++) ws->in_u[j] += ((int32_t)wtu[j]) << 1;
                    for (int32_t ts = 0; ts < V30_ZONES; ts++) in_g[ts] += (int32_t)wtg[ts];
                }
            } else {
                const int8_t *Wup_l  = Wup8  + (size_t)(l - 1) * (size_t)H * (size_t)H;
                const int8_t *Wgup_l = Wgup8 + (size_t)(l - 1) * (size_t)H * (size_t)V30_ZONES;
                const int8_t *sp_lo  = ws->s[l - 1];
                for (int32_t i = 0; i < H; i++) {
                    int32_t si = (int32_t)sp_lo[i];
                    if (si == 0) continue;
                    const int8_t *wu = Wup_l + (size_t)i * (size_t)H;
                    const int8_t *wg = Wgup_l + (size_t)i * (size_t)V30_ZONES;
                    for (int32_t j = 0; j < H; j++) ws->in_u[j] += si * (int32_t)wu[j];
                    for (int32_t ts = 0; ts < V30_ZONES; ts++) in_g[ts] += si * (int32_t)wg[ts];
                }
            }

            const int32_t *bu_l = bu_e + (size_t)l * (size_t)H;
            const int32_t *bg_l = bg_e + (size_t)l * (size_t)V30_ZONES;
            for (int32_t ts = 0; ts < V30_ZONES; ts++) {
                int32_t ig = (l == 0)
                    ? ((in_g_rsh > 0) ? v28_shr_trunc(in_g[ts], in_g_rsh) : in_g[ts])
                    : v28_shr_trunc(in_g[ts], up_g_rsh);
                int32_t ar = bg_l[ts] + v28_shr_trunc(g_rec_sum[ts], rec_g_rsh) + ig;
                int32_t al = v28_clamp_i32((ar + 64) >> 3, 0, 16);
                int32_t j0 = ts * Hz, j1 = j0 + Hz;
                for (int32_t j = j0; j < j1; j++) {
                    int32_t ru = (rec_u_rsh > 0)
                        ? v28_shr_trunc(ws->u_rec_sum[j], rec_u_rsh)
                        : (ws->u_rec_sum[j] << (-rec_u_rsh));
                    int32_t iu = (l == 0)
                        ? ((in_u_sh >= 0) ? (ws->in_u[j] << in_u_sh) : v28_shr_trunc(ws->in_u[j], -in_u_sh))
                        : v28_shr_trunc(ws->in_u[j], up_u_rsh);
                    int32_t ur = bu_l[j] + ru + iu;
                    int32_t u  = v28_int_tanh_q8(ur);
                    int32_t mn = v28_shr4_round(al * ws->m[l][j] + (16 - al) * u);
                    ws->m[l][j] = mn;
                    if (use_tern == 0) {
                        ws->s[l][j] = (int8_t)v28_clamp_i32(v28_shr_trunc(mn, 5), -7, 7);
                    } else if (use_tern == 1) {
                        int32_t ti = (int32_t)T_thr[(size_t)l * (size_t)H + (size_t)j];
                        ws->s[l][j] = (mn > ti) ? (int8_t)1 : ((mn < -ti) ? (int8_t)-1 : (int8_t)0);
                    }
                }
            }
            if (use_tern == 2) {
                int32_t k_wta = V30_HG >> density_shift;
                if (k_wta < 1) k_wta = 1;
                for (int32_t g = 0; g < n_banks; g++) {
                    int32_t base = g * V30_HG;
                    v31_kwta_bank64(ws->m[l] + base, k_wta, ws->s[l] + base, NULL);
                }
            }

            {
                const int8_t *Woc_l = Wocls8 + (size_t)l * (size_t)H * (size_t)V_cls;
                int32_t l_sc[256];
                memset(l_sc, 0, (size_t)V_cls * sizeof(int32_t));
                for (int32_t j = 0; j < H; j++) {
                    int32_t sj = (int32_t)ws->s[l][j];
                    if (sj == 0) continue;
                    const int8_t *wo = Woc_l + (size_t)j * (size_t)V_cls;
                    for (int32_t c = 0; c < V_cls; c++) l_sc[c] += sj * (int32_t)wo[c];
                }
                for (int32_t c = 0; c < V_cls; c++) {
                    oc[c] += (out_cls_rsh > 0) ? v28_shr_trunc(l_sc[c], out_cls_rsh) : l_sc[c];
                }
            }
            if (do_s2 && H_s2 > 0) {
                const int8_t *Wow_l = Wowrd8 + (size_t)l * (size_t)H_s2 * (size_t)V_wrd;
                int32_t l_sw[128];
                memset(l_sw, 0, (size_t)Mc * sizeof(int32_t));
                for (int32_t k = 0; k < H_s2; k++) {
                    int32_t sk = (int32_t)ws->s[l][s2_off + k];
                    if (sk == 0) continue;
                    const int8_t *ww = Wow_l + (size_t)k * (size_t)V_wrd + coff;
                    for (int32_t m = 0; m < Mc; m++) l_sw[m] += sk * (int32_t)ww[m];
                }
                for (int32_t m = 0; m < Mc; m++) {
                    ow[m] += (out_wrd_rsh > 0) ? v28_shr_trunc(l_sw[m], out_wrd_rsh) : l_sw[m];
                }
            }
        }

        if (do_mem) {
            uint32_t k1  = tok_key_u32[x_tok];
            uint32_t k2  = tok_key_u32[x_t2];
            uint32_t k3  = tok_key_u32[x_t3];
            uint32_t kc1 = cls_key_u32[tok_to_cls[x_tok]];
            uint32_t kc2 = cls_key_u32[tok_to_cls[x_t2]];
            const int8_t *s_top = (n_layers >= 2) ? ws->s[eval_layers - 1] : NULL;
            for (int32_t h = 0; h < n_mem_heads; h++) {
                uint32_t ku = v30_build_head_key_u32(
                    h, k1, k2, k3, kc1, kc2, ws->s[0], s_top, n_layers, H
                );
                uint32_t act = v30_delta_head_read(ws->S_mem[h], ku, ws->r_mem[h]);
                int32_t cb = h & 3;
                if (act & 2u) {
                    const uint16_t *cv = cls_val_u16 + (size_t)cb * (size_t)V_cls;
                    int32_t wmh = (int32_t)Wmc8[h];
                    if (wmh != 0) {
                        for (int32_t c = 0; c < V_cls; c++) {
                            int32_t sc = v30_bipolar_dot16(ws->r_mem[h] + 16, cv[c]);
                            oc[c] += v28_shr_trunc(wmh * sc, 4);
                        }
                    }
                }
                if (do_s2 && (act & 1u)) {
                    const uint16_t *wv = wrd_val_u16 + (size_t)cb * (size_t)V_wrd + coff;
                    int32_t wmh = (int32_t)Wmw8[h];
                    if (wmh != 0) {
                        for (int32_t m = 0; m < Mc; m++) {
                            int32_t sc = v30_bipolar_dot16(ws->r_mem[h], wv[m]);
                            ow[m] += v28_shr_trunc(wmh * sc, 4);
                        }
                    }
                }
                uint32_t val_u32 = tok_val_u32[(size_t)cb * (size_t)V_wrd + (size_t)y_tok];
                v30_delta_head_write(ws->S_mem[h], ku, val_u32, h, delta_overwrite);
            }
        }

        rec_act = 1;
    }

    free(ws);
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    if (out_ns != NULL) {
        *out_ns = (uint64_t)(ts1.tv_sec - ts0.tv_sec) * 1000000000ULL + (uint64_t)(ts1.tv_nsec - ts0.tv_nsec);
    }
}
