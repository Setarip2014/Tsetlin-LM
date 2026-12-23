/*
 * alien_unified.c — Gate 2: Open-Slot Entity Blackboard + Frozen 5.12 MiB HD-TM v8
 *                           + Blackboard-Conditioned HardVetoTM + Guided Rollout Search
 *
 * Tests the Missing Organ of an Alien Tsetlin Reasoning LM on 100 held-out real
 * TinyStories BPE-512 Val stories (val_bpe512.u16):
 *   "Can a pure-integer Open-Slot Entity Blackboard eliminate character drift,
 *    mid-story restarts, and pronoun-gender flips on real BPE-512 English without
 *    hurting fluency (NLL <= 1.75 bits/tok) or 3-gram repetition (< 2.5%)?"
 *
 * Components (100% Pure Integer, 0 Backprop, 0 BPTT, 0 Adam, Bit-Exact Deterministic):
 *   1. Frozen 5.12 MiB HD-TM v8 (ckpt_v8_full_97_3_featonly_ep4.bin):
 *      Verified bit-exact at startup (WEIGHT_HASH == 0xbdd53236f9ff207d,
 *      Val-100K LOSS_Q32 == 1454273956998537).
 *   2. Open-Slot Entity Blackboard (EntityBB, 16 dynamic anonymous slots):
 *      Streams BPE-512 tokens in real time, assembling multi-token word spans
 *      (e.g. Roxy, Sue, Lucy, Spot, Max, Mia, Kitty, rhinoceros, daisy, farmer, cow)
 *      via FNV-1a hashes and morphological flags from bpe512_morph.h. Tracks
 *      Active slots, Prompt Grounding, Gender Mask, Mentions, and StoryEnded.
 *   3. Mechanism 1 — Blackboard-Conditioned HardVetoTM (BBHardVetoTM, 32 clauses x 40 bits = 2.5 KiB):
 *      Asymmetric unbribable VETO-only Tsetlin Machine (int8 TA states, Type I/II)
 *      trained on real train_bpe512.u16 continuations vs 6 real failure modes
 *      (on-policy greedy loops, stutters, cross-story splices, punct breaks,
 *       ungrounded-character drift / mid-story restarts, and fluent pronoun clashes).
 *   4. Mechanism 2 — Blackboard-Guided Rollout Scoring & Span Probing (M=32, H=8):
 *      Adds cooldown-gated pure-integer coherence bonuses for referencing active
 *      Blackboard entities & consistent pronouns, plus 2/32 sentence-boundary
 *      rollout probes for the prompt's primary entity span / consistent pronoun
 *      scored strictly by true HD-TM v8 Q32 NLL and BBHardVetoTM.
 *
 * Compile:
 *   gcc -std=c99 -O3 -march=native -I../hd-tm -Wall -Wextra -Werror -o alien_unified alien_unified.c
 */

#include <stddef.h>

/* Reuse verified HD-TM v8 kernel bit-exact without modifying hd_tm_v8.c */
#define main hd_tm_v8_orig_main
#include "../hd-tm/hd_tm_v8.c"
#undef main

#include "bpe512_morph.h"

/* ---------- Exact Runtime Context Snapshot (Bit-Exact Rollout Fork/Restore) ---------- */

#define CTX_SNAP_OFF   offsetof(HDModel, tok_lag0)
#define CTX_SNAP_BYTES (sizeof(HDModel) - offsetof(HDModel, tok_lag0))

typedef struct {
    uint8_t raw[sizeof(HDModel) - offsetof(HDModel, tok_lag0)];
} CtxSnap;

static inline void ctx_save(const HDModel *m, CtxSnap *s) {
    memcpy(s->raw, ((const uint8_t *)m) + CTX_SNAP_OFF, CTX_SNAP_BYTES);
}

static inline void ctx_load(HDModel *m, const CtxSnap *s) {
    memcpy(((uint8_t *)m) + CTX_SNAP_OFF, s->raw, CTX_SNAP_BYTES);
}

/* ---------- Exact v8_full_97_3_featonly Configuration ---------- */

static void setup_v8_featonly_cfg(Config *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->dim = 4096;
    cfg->buckets = 16;
    cfg->shared_trunk = 0;
    cfg->dual_key = 1;
    cfg->top_i8 = 1;
    cfg->trunk_top_i8 = 1;
    cfg->top_wmax = 31;
    cfg->ctx_mode = CTX_4GRAM_SLOW;
    cfg->b0 = 512; cfg->b1 = 1280; cfg->b2 = 256;
    cfg->tol = 0;
    cfg->slow_sh = 4;

    cfg->l2_buckets = 1;
    cfg->l2_clauses = C_HALF;
    cfg->l2_dim = 1024;
    cfg->l2_top_i8 = 1;
    cfg->l2_b0 = -1; cfg->l2_b1 = -1; cfg->l2_b2 = -1;
    cfg->l2_tol = 0;
    cfg->concept_sh = 3;
    cfg->l2_combine = 0;
    cfg->l1_loss_mode = 0;
    cfg->l2_start_ep = 1;
    cfg->l2_vmul_top = 2;
    cfg->l2_vmul = 6;
    cfg->l2_vmul_fine = 8;
    cfg->l2_vreg = 24;
    cfg->l2_vreg_fine = 12;
    cfg->l2_max_vv = 24;
    cfg->l2_k_nf0 = 5;
    cfg->l2_k_nf1 = 7;
    cfg->l2_k_nf2 = 7;
    cfg->l2_ta_cap0 = 3;
    cfg->l2_ta_cap1 = 6;
    cfg->l2_ta_cap2 = 3;
    cfg->l2_w_shift_delta = 1;
    cfg->l2_ta_shift_delta = 1;
    cfg->l2_k_mem_cur = 1; cfg->l2_k_fgt_cur = 2; cfg->l2_k_t2_cur = 1;
    cfg->l2_k_mem_con = 3; cfg->l2_k_fgt_con = 1; cfg->l2_k_t2_con = 2;
    cfg->l2_iface = 1;
    cfg->l2_route = L2_ROUTE_LAG0;
    cfg->crisp_skip_lag0 = 1;
    cfg->crisp_use_ind = 1;
    cfg->bloom_ws = 8;
    cfg->bloom_wl = 32;
    cfg->bloom_k = 1;

    cfg->popcnt_ret = 1;
    cfg->ret_win = RET_MAX_WIN;
    cfg->ret_vote = 0;
    cfg->ret_thr_p = 54;
    cfg->ret_thr_e = 36;
    cfg->ret_thr_j = 66;
    cfg->ret_reg = 16;
    cfg->ret_shift = 5;
    cfg->ret_max_vv = 32;

    cfg->sig_mode = 1;
    cfg->vmul = 16;
    cfg->vreg = 4;
    cfg->vmul_top = 8;
    cfg->vreg_top = 4;
    cfg->vmul_fine = 18;
    cfg->vreg_fine = 2;
    cfg->q_gate = 1;
    cfg->induct = 1;
    cfg->ind_win = 1024;
    cfg->ind_shift = 5;
    cfg->k_mem_crisp = 1; cfg->k_fgt_crisp = 2; cfg->k_t2_crisp = 1;
    cfg->k_mem_slow  = 3; cfg->k_fgt_slow  = 1; cfg->k_t2_slow  = 2;
    cfg->k_nf0 = 7; cfg->k_nf1 = 9; cfg->k_nf2 = 9;
    cfg->trunk_k_nf0 = -1; cfg->trunk_k_nf1 = -1; cfg->trunk_k_nf2 = -1;
    cfg->w_shift = 0;
    cfg->top_w_shift_delta = -1;
    cfg->trunk_w_shift_delta = 1;
    cfg->ta_shift = 0;
    cfg->trunk_ta_shift_delta = 1;
    cfg->w_anneal = 1;
    cfg->ta_anneal = 1;
    cfg->max_w_shift = 5;
    cfg->max_ta_shift = 7;
    cfg->ta_cap0 = 4; cfg->ta_cap1 = 8; cfg->ta_cap2 = 3;
    cfg->half_cap_scale = 1;
    cfg->eos_id = 2;
    cfg->seed = 42ULL;
}

/* ---------- Bit-Exact Single-Step HD-TM v8 Inference & Tree Decoding ---------- */

typedef struct {
    PoolTable *l1_pools[MAX_L1_POOLS];
    int n_l1;
    int bkt_l1[MAX_L1_POOLS];
    uint16_t fired_l1[MAX_L1_POOLS][C_FULL];
    int nf_l1_p[MAX_L1_POOLS];
    int nff_l1_p[MAX_L1_POOLS];
    int nf_l1, nff_l1;

    int ind_cand[IND_HEADS];

    int l2_on;
    int bkt_l2;
    uint16_t fired_l2[C_FULL];
    int nf_l2, nff_l2;

    uint16_t walk_nodes[TREE_DEPTH];
    int walk_vote_l1[TREE_DEPTH];
    int walk_valid;
    uint64_t q_pred_sig;
    uint64_t q_cls_sig;
    uint8_t  q_cls_pop;
} StepState;

static void v8_compute_step(
    HDModel *m,
    const SemFreqTree *tr,
    const Config *cfg,
    const uint16_t *sig_lut,
    StepState *ss
) {
    ss->n_l1 = 0;
    if (m->shared_trunk) ss->l1_pools[ss->n_l1++] = &m->trunk;
    ss->l1_pools[ss->n_l1++] = &m->table_a;
    if (m->dual_key)     ss->l1_pools[ss->n_l1++] = &m->table_b;

    ss->nf_l1 = 0;
    ss->nff_l1 = 0;
    int pi = 0;
    if (m->shared_trunk) {
        ss->bkt_l1[pi] = 0;
        ss->nf_l1_p[pi] = eval_l1_pool(m, ss->l1_pools[pi], 0, cfg->tol, ss->fired_l1[pi], &ss->nff_l1_p[pi], NULL);
        ss->nf_l1 += ss->nf_l1_p[pi];
        ss->nff_l1 += ss->nff_l1_p[pi];
        pi++;
    }
    {
        int b0 = (int)m->tok_bucket[m->tok_lag0];
        ss->bkt_l1[pi] = b0;
        ss->nf_l1_p[pi] = eval_l1_pool(m, ss->l1_pools[pi], b0, cfg->tol, ss->fired_l1[pi], &ss->nff_l1_p[pi], NULL);
        ss->nf_l1 += ss->nf_l1_p[pi];
        ss->nff_l1 += ss->nff_l1_p[pi];
        pi++;
    }
    if (m->dual_key) {
        int b1 = (int)m->tok_bucket[m->tok_lag1];
        ss->bkt_l1[pi] = b1;
        ss->nf_l1_p[pi] = eval_l1_pool(m, ss->l1_pools[pi], b1, cfg->tol, ss->fired_l1[pi], &ss->nff_l1_p[pi], NULL);
        ss->nf_l1 += ss->nf_l1_p[pi];
        ss->nff_l1 += ss->nff_l1_p[pi];
        pi++;
    }

    for (int h = 0; h < IND_HEADS; h++) ss->ind_cand[h] = -1;
    if (m->induct) ind_lookup(m, ss->ind_cand);

    const int vmul_m  = cfg->vmul, vreg_m = cfg->vreg;
    const int vmul_t  = (cfg->vmul_top  > 0) ? cfg->vmul_top  : cfg->vmul;
    const int vreg_t  = (cfg->vreg_top >= 0) ? cfg->vreg_top  : cfg->vreg;
    const int vmul_f  = (cfg->vmul_fine > 0) ? cfg->vmul_fine : cfg->vmul;
    const int vreg_f  = (cfg->vreg_fine >= 0) ? cfg->vreg_fine : cfg->vreg;
    const int l2_vmul_m = (cfg->l2_vmul > 0) ? cfg->l2_vmul : cfg->vmul;
    const int l2_vreg_m = (cfg->l2_vreg >= 0) ? cfg->l2_vreg : cfg->vreg;
    const int l2_vmul_t = (cfg->l2_vmul_top > 0) ? cfg->l2_vmul_top : vmul_t;
    const int l2_vmul_f = (cfg->l2_vmul_fine > 0) ? cfg->l2_vmul_fine : vmul_f;
    const int l2_vreg_f = (cfg->l2_vreg_fine >= 0) ? cfg->l2_vreg_fine : vreg_f;

    ss->l2_on = (m->l2_buckets > 0) ? 1 : 0;
    ss->bkt_l2 = 0;
    ss->nf_l2 = 0;
    ss->nff_l2 = 0;
    ss->walk_valid = 0;
    ss->q_pred_sig = 0ULL;
    ss->q_cls_sig = 0ULL;
    ss->q_cls_pop = 0U;

    int pred_path4 = 0;
    int v_pred = 0;
    RetResult ret_out;
    ret_out.primary_tok = -1;
    ret_out.primary_age = 0;

    if (ss->l2_on || m->popcnt_ret) {
        v_pred = build_crisp_l2_features(
            m, tr, ss->l1_pools, ss->n_l1, ss->bkt_l1, ss->fired_l1, ss->nf_l1_p, ss->nff_l1_p,
            ss->nf_l1, ss->nff_l1, ss->ind_cand, sig_lut,
            vmul_t, vreg_t, vmul_m, vreg_m, vmul_f, vreg_f,
            l2_vmul_t, l2_vmul_m, l2_vmul_f, l2_vreg_m, l2_vreg_f, cfg->l2_max_vv,
            cfg, ss->walk_nodes, ss->walk_vote_l1,
            &pred_path4, &ss->q_pred_sig, &ss->q_cls_sig, &ss->q_cls_pop
        );
        ss->walk_valid = 1;
        if (m->popcnt_ret) {
            popcnt_retrieve(m, ss->q_pred_sig, ss->q_cls_sig, m->bloom_s_bits, v_pred, ss->ind_cand, cfg, &ret_out);
        }
    }
    if (ss->l2_on) {
        int nfb[3] = {0, 0, 0};
        ss->bkt_l2 = select_l2_bucket(m, pred_path4, v_pred, ret_out.primary_tok);
        ss->nf_l2 = eval_l2_pool(m, ss->bkt_l2, cfg->l2_tol, ss->fired_l2, &ss->nff_l2, nfb);
    }
}

static inline int v8_node_vv(
    const StepState *ss,
    const HDModel *m,
    const SemFreqTree *tr,
    const Config *cfg,
    int d,
    int node
) {
    int band   = (int)tr->node_band[node];
    int slot_c = (int)tr->node_slot[node];
    int slot_b = (int)tr->node_band_slot[node];
    int is_coarse = (band != 2);

    int vmul_d = (band == 0) ? cfg->vmul_top : ((band == 1) ? cfg->vmul : cfg->vmul_fine);
    int vreg_d = (band == 0) ? cfg->vreg_top : ((band == 1) ? cfg->vreg : cfg->vreg_fine);

    int vote_l1 = 0;
    if (ss->walk_valid && (int)ss->walk_nodes[d] == node) {
        vote_l1 = ss->walk_vote_l1[d];
    } else {
        for (int p = 0; p < ss->n_l1; p++) {
            int nfu = is_coarse ? ss->nf_l1_p[p] : ss->nff_l1_p[p];
            vote_l1 += sum_pool_vote_node(ss->l1_pools[p], ss->bkt_l1[p], band, slot_c, slot_b, ss->fired_l1[p], nfu);
        }
    }
    int nf1_use = is_coarse ? ss->nf_l1 : ss->nff_l1;
    int vv_l1   = scale_vote(vote_l1, nf1_use, vmul_d, vreg_d, THRESH_T);

    int vv_ind = 0;
    if (m->induct) {
        for (int h = 0; h < IND_HEADS; h++) {
            int vc = ss->ind_cand[h];
            if (vc >= 0 && (int)tr->path_nodes[vc][d] == node) {
                int wh = (int)m->wh[h][d];
                vv_ind += tr->path_bits[vc][d] ? wh : -wh;
            }
        }
    }

    int vv_l2 = 0;
    if (ss->l2_on) {
        int nf2_use = is_coarse ? ss->nf_l2 : ss->nff_l2;
        if (nf2_use > 0) {
            int vote_l2 = sum_pool_vote_node(&m->layer2, ss->bkt_l2, band, slot_c, slot_b, ss->fired_l2, nf2_use);
            int vm2 = (band == 0) ? cfg->l2_vmul_top : ((band == 1) ? cfg->l2_vmul : cfg->l2_vmul_fine);
            int vr2 = (band == 2) ? cfg->l2_vreg_fine : cfg->l2_vreg;
            vv_l2 = scale_vote(vote_l2, nf2_use, vm2, vr2, cfg->l2_max_vv);
        }
    }

    int vv_tot = vv_l1 + vv_l2 + vv_ind;
    if (vv_tot < -THRESH_T) vv_tot = -THRESH_T;
    if (vv_tot >  THRESH_T) vv_tot =  THRESH_T;
    return vv_tot;
}

static inline uint64_t v8_tok_nll_q32(
    const StepState *ss,
    const HDModel *m,
    const SemFreqTree *tr,
    const Config *cfg,
    const uint16_t *sig_lut,
    uint16_t tok
) {
    uint64_t nll = 0ULL;
    const uint16_t *pnodes = tr->path_nodes[tok];
    const uint8_t  *pbits  = tr->path_bits[tok];
    for (int d = 0; d < TREE_DEPTH; d++) {
        int vv = v8_node_vv(ss, m, tr, cfg, d, (int)pnodes[d]);
        int q  = (int)sig_lut[vv + 64];
        int pq = pbits[d] ? q : (4096 - q);
        nll += NLL_Q32_LUT[pq];
    }
    return nll;
}

static inline void v8_commit_tok(HDModel *m, const StepState *ss, uint16_t tok, const Config *cfg) {
    if (m->popcnt_ret && m->l2_iface == 1) {
        popcnt_push_story(m, ss->q_pred_sig, ss->q_cls_sig, ss->q_cls_pop, tok, cfg);
    }
    advance_ctx(m, tok, cfg);
}

typedef struct {
    int32_t  node;
    uint64_t nll_q32;
} TreeBeam;

static int v8_topk_tree(
    const StepState *ss,
    const HDModel *m,
    const SemFreqTree *tr,
    const Config *cfg,
    const uint16_t *sig_lut,
    int K,
    uint16_t out_toks[16],
    uint64_t out_nll[16]
) {
    if (K > 16) K = 16;
    TreeBeam cur[16], nxt[32];
    int ncur = 1;
    cur[0].node = 0;
    cur[0].nll_q32 = 0ULL;

    for (int d = 0; d < TREE_DEPTH; d++) {
        int nnxt = 0;
        for (int i = 0; i < ncur; i++) {
            int nd = (int)cur[i].node;
            int vv = v8_node_vv(ss, m, tr, cfg, d, nd);
            int q  = (int)sig_lut[vv + 64];
            nxt[nnxt].node    = tr->child_l[nd];
            nxt[nnxt].nll_q32 = cur[i].nll_q32 + NLL_Q32_LUT[4096 - q];
            nnxt++;
            nxt[nnxt].node    = tr->child_r[nd];
            nxt[nnxt].nll_q32 = cur[i].nll_q32 + NLL_Q32_LUT[q];
            nnxt++;
        }
        int keep = (nnxt < K) ? nnxt : K;
        for (int i = 0; i < keep; i++) {
            int bi = i;
            for (int j = i + 1; j < nnxt; j++) {
                if (nxt[j].nll_q32 < nxt[bi].nll_q32) bi = j;
            }
            if (bi != i) { TreeBeam tmp = nxt[i]; nxt[i] = nxt[bi]; nxt[bi] = tmp; }
            cur[i] = nxt[i];
        }
        ncur = keep;
    }

    int out_n = 0;
    for (int i = 0; i < ncur; i++) {
        int tok = -(cur[i].node + 1);
        if (tok > 0 && tok < VOCAB_SIZE) {
            out_toks[out_n] = (uint16_t)tok;
            out_nll[out_n]  = cur[i].nll_q32;
            out_n++;
        }
    }
    return out_n;
}

static uint16_t v8_sample_tree(
    const StepState *ss,
    const HDModel *m,
    const SemFreqTree *tr,
    const Config *cfg,
    const uint16_t *sig_lut,
    int sharp_num,
    int sharp_den,
    uint64_t *rng,
    uint64_t *out_nll_q32
) {
    for (int attempt = 0; attempt < 4; attempt++) {
        int32_t node = 0;
        uint64_t nll = 0ULL;
        for (int d = 0; d < TREE_DEPTH; d++) {
            int vv = v8_node_vv(ss, m, tr, cfg, d, (int)node);
            int q_true = (int)sig_lut[vv + 64];
            int vv_s = (vv * sharp_num) / sharp_den;
            if (vv_s < -THRESH_T) vv_s = -THRESH_T;
            if (vv_s >  THRESH_T) vv_s =  THRESH_T;
            int q_s = (int)sig_lut[vv_s + 64];
            int y = ((int)(xorshift64star(rng) & 4095ULL) < q_s) ? 1 : 0;
            int pq = y ? q_true : (4096 - q_true);
            nll += NLL_Q32_LUT[pq];
            node = y ? tr->child_r[node] : tr->child_l[node];
        }
        int tok = -(node + 1);
        if (tok > 0 && tok < VOCAB_SIZE) {
            if (out_nll_q32) *out_nll_q32 = nll;
            return (uint16_t)tok;
        }
    }
    uint16_t top_t[16]; uint64_t top_n[16];
    int nt = v8_topk_tree(ss, m, tr, cfg, sig_lut, 4, top_t, top_n);
    if (out_nll_q32) *out_nll_q32 = nt ? top_n[0] : (9ULL << 32);
    return nt ? top_t[0] : 9U;
}

/* ---------- Open-Slot Entity Blackboard (EntityBB — 0 FP, Dynamic 16 Slots) ---------- */

#define BB_MAX_SLOTS 16
#define BB_MAX_SPAN   6
#define BB_KIND_NAMED 1
#define BB_KIND_ROLE  2

typedef struct {
    uint16_t toks[BB_MAX_SPAN];
    uint8_t  len;
    uint64_t hash64;
    uint8_t  kind;         /* BB_KIND_NAMED or BB_KIND_ROLE */
    uint8_t  from_prompt;
    uint8_t  gender;       /* 0=unk, 1=fem, 2=masc */
    uint8_t  active;
    uint16_t last_pos;
    uint16_t mentions;
} EntitySlot;

typedef struct {
    EntitySlot slots[BB_MAX_SLOTS];
    int        n_slots;
    int        n_prompt_named;
    int        n_prompt_role;
    int        primary_slot;       /* First prompt NAMED_CHAR, else first prompt ROLE_ENTITY */
    uint8_t    prompt_gender_mask; /* bit 0=fem, bit 1=masc, bit 2=plur */
    uint8_t    story_ended;
} EntityBB;

typedef struct {
    int ungrounded_named;
    int new_named_intro;
    int story_restart;
    int pronoun_clash;
    int prem_eos;
    int post_end_tok;
    int known_name_drift;
    int unseen_cap_drift;
    int refs_prompt_named;
    int refs_prompt_role;
    int pronoun_consistent;
    int matched_named_slot;
    int matched_role_slot;
} BBWinEval;

static inline uint64_t fnv1a_u16_span(const uint16_t *seq, int len) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < len; i++) {
        uint16_t x = seq[i];
        h ^= (uint64_t)(x & 0xffU);
        h *= 1099511628211ULL;
        h ^= (uint64_t)((x >> 8) & 0xffU);
        h *= 1099511628211ULL;
    }
    return h;
}

static inline int hash_in_sorted(uint64_t h, const uint64_t *arr, int n) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (arr[mid] == h) return 1;
        if (arr[mid] < h) lo = mid + 1;
        else              hi = mid - 1;
    }
    return 0;
}

/* Assemble one BPE-512 word starting at seq[pos] (where TF_STARTS_WORD is set) */
static inline int assemble_bpe_word(
    const uint16_t *seq,
    int n,
    int pos,
    uint16_t out_toks[BB_MAX_SPAN],
    int *out_is_cap
) {
    int len = 0;
    int is_cap = 0;
    uint16_t t0 = seq[pos];
    uint32_t f0 = BPE512_FLAGS[t0];
    out_toks[len++] = t0;
    int i = pos + 1;

    if ((f0 & TF_BARE_SPACE) && i < n) {
        uint16_t t1 = seq[i];
        uint32_t f1 = BPE512_FLAGS[t1];
        if (f1 & TF_CAP_RAW) is_cap = 1;
        if ((f1 & (TF_CAP_RAW | TF_ALPHA_CONT)) && len < BB_MAX_SPAN) {
            out_toks[len++] = t1;
            i++;
        }
    } else if (f0 & TF_CAP_SP) {
        is_cap = 1;
    }

    while (i < n && len < BB_MAX_SPAN) {
        uint16_t tc = seq[i];
        if (BPE512_FLAGS[tc] & TF_ALPHA_CONT) {
            out_toks[len++] = tc;
            i++;
        } else {
            break;
        }
    }
    *out_is_cap = is_cap;
    return len;
}

static int bb_find_slot(const EntityBB *bb, uint64_t h, int kind_filter) {
    for (int i = 0; i < bb->n_slots; i++) {
        if (kind_filter && bb->slots[i].kind != (uint8_t)kind_filter) continue;
        if (bb->slots[i].hash64 == h) return i;
    }
    return -1;
}

static int bb_bind_slot(
    EntityBB *bb,
    const uint16_t *wtoks,
    int wlen,
    uint64_t h,
    uint8_t kind,
    uint8_t from_prompt,
    uint8_t gender,
    uint16_t pos
) {
    int idx = bb_find_slot(bb, h, 0);
    if (idx >= 0) {
        bb->slots[idx].last_pos = pos;
        bb->slots[idx].mentions++;
        if (kind == BB_KIND_NAMED) bb->slots[idx].kind = BB_KIND_NAMED;
        if (gender && !bb->slots[idx].gender) bb->slots[idx].gender = gender;
        return idx;
    }
    if (bb->n_slots >= BB_MAX_SLOTS) return -1;
    idx = bb->n_slots++;
    EntitySlot *sl = &bb->slots[idx];
    memset(sl, 0, sizeof(*sl));
    sl->len = (uint8_t)((wlen > BB_MAX_SPAN) ? BB_MAX_SPAN : wlen);
    for (int i = 0; i < (int)sl->len; i++) sl->toks[i] = wtoks[i];
    sl->hash64 = h;
    sl->kind = kind;
    sl->from_prompt = from_prompt;
    sl->gender = gender;
    sl->active = 1;
    sl->last_pos = pos;
    sl->mentions = 1;
    if (from_prompt) {
        if (kind == BB_KIND_NAMED) bb->n_prompt_named++;
        else                       bb->n_prompt_role++;
    }
    return idx;
}

static inline int is_after_named_intro(const uint16_t *seq, int start) {
    if (start > 0 && seq[start - 1] == 275U) return 1; /* '▁named' */
    if (start >= 3 && seq[start - 3] == 23U && seq[start - 2] == 131U && seq[start - 1] == 10U) return 1; /* 'called' */
    return 0;
}

static inline int is_after_sent_boundary(const uint16_t *seq, int start) {
    if (start <= 0) return 1;
    uint16_t p = seq[start - 1];
    if (p == 2U) return 1;
    return (BPE512_FLAGS[p] & (TF_SENT_END | TF_QUOTE)) ? 1 : 0;
}

/* Scan prompt tokens into a fresh Open-Slot EntityBB */
static void bb_init_from_prompt(EntityBB *bb, const uint16_t *prompt, int plen) {
    memset(bb, 0, sizeof(*bb));
    bb->primary_slot = -1;

    /* Track recent word start tokens to recognize open-vocab "a [adj]* <noun> [./,/named/who]" */
    int w_starts[64];
    int nw = 0;

    int i = 0;
    while (i < plen && nw < 64) {
        if (!(BPE512_FLAGS[prompt[i]] & TF_STARTS_WORD)) { i++; continue; }
        uint16_t wtoks[BB_MAX_SPAN];
        int is_cap = 0;
        int wlen = assemble_bpe_word(prompt, plen, i, wtoks, &is_cap);
        int wend = i + wlen;
        w_starts[nw] = i;
        nw++;

        uint64_t h = fnv1a_u16_span(wtoks, wlen);
        uint32_t f0 = BPE512_FLAGS[wtoks[0]];

        uint8_t wg = 0;
        if ((f0 & TF_FEM_CUE) || hash_in_sorted(h, FEM_WORD_HASHES, FEM_WORD_HASHES_N)) {
            bb->prompt_gender_mask |= 1U;
            wg = 1;
        }
        if ((f0 & TF_MASC_CUE) || hash_in_sorted(h, MASC_WORD_HASHES, MASC_WORD_HASHES_N)) {
            bb->prompt_gender_mask |= 2U;
            wg = 2;
        }
        if (f0 & TF_PLUR_CUE) {
            bb->prompt_gender_mask |= 4U;
        }

        int after_sent  = is_after_sent_boundary(prompt, i);
        int after_named = is_after_named_intro(prompt, i);

        int is_named = 0;
        if (after_named && is_cap) {
            is_named = 1;
        } else if (is_cap && !after_sent && !hash_in_sorted(h, NONNAME_HASHES, NONNAME_HASHES_N)) {
            if (!(wlen == 1 && (f0 & TF_NONNAME_CAP))) is_named = 1;
        } else if (is_cap && (f0 & TF_KNOWN_NAME)) {
            is_named = 1;
        }

        if (is_named) {
            bb_bind_slot(bb, wtoks, wlen, h, BB_KIND_NAMED, 1, wg, (uint16_t)i);
        } else if (f0 & TF_ROLE_NOUN) {
            bb_bind_slot(bb, wtoks, wlen, h, BB_KIND_ROLE, 1, wg, (uint16_t)i);
        } else if (!is_cap && wlen >= 1 && !hash_in_sorted(h, SKIP_ROLE_HASHES, SKIP_ROLE_HASHES_N)) {
            /* Open-vocabulary head noun before '.', ',', 'named', 'who', 'that' preceded by 'a'/'an'/'the'/'The' */
            uint16_t nxt = (wend < plen) ? prompt[wend] : 455U;
            if (nxt == 455U || nxt == 462U || nxt == 275U || nxt == 340U || nxt == 108U) {
                int has_det = 0;
                for (int back = 1; back <= 3 && nw - 1 - back >= 0; back++) {
                    uint16_t dt = prompt[w_starts[nw - 1 - back]];
                    if (dt == 5U || dt == 157U || dt == 9U || dt == 35U) { has_det = 1; break; }
                }
                if (has_det && (wlen >= 2 || (f0 & TF_FULL_WORD))) {
                    bb_bind_slot(bb, wtoks, wlen, h, BB_KIND_ROLE, 1, wg, (uint16_t)i);
                }
            }
        }
        i = wend;
    }

    /* Multi-character prompts permit plural 'They' naturally */
    if (bb->n_prompt_named >= 2 || (bb->n_prompt_named >= 1 && bb->n_prompt_role >= 2)) {
        bb->prompt_gender_mask |= 4U;
    }

    /* Select primary protagonist slot: prefer first prompt NAMED_CHAR, else first prompt ROLE_ENTITY */
    for (int s = 0; s < bb->n_slots; s++) {
        if (bb->slots[s].kind == BB_KIND_NAMED) { bb->primary_slot = s; break; }
    }
    if (bb->primary_slot < 0 && bb->n_slots > 0) {
        bb->primary_slot = 0;
    }
}

/*
 * Evaluate a candidate continuation window fut[0..flen-1] following hist[0..hlen-1]
 * against the prompt-grounded EntityBB. Handles multi-token words straddling
 * hist/fut boundary cleanly. Pure integer, 0 FP, < 0.3 us/window.
 */
static void bb_eval_window(
    const EntityBB *bb,
    const uint16_t *hist,
    int hlen,
    int plen,
    const uint16_t *fut,
    int flen,
    int gen_so_far,
    BBWinEval *ev
) {
    memset(ev, 0, sizeof(*ev));
    ev->matched_named_slot = -1;
    ev->matched_role_slot  = -1;

    uint16_t comb[128];
    int keep_h = (hlen > 72) ? 72 : hlen;
    int off_h  = hlen - keep_h;
    for (int i = 0; i < keep_h; i++) comb[i] = hist[off_h + i];
    for (int i = 0; i < flen; i++)   comb[keep_h + i] = fut[i];
    int tot = keep_h + flen;

    /* Determine active gender mask & prior story_ended from generated history after prompt */
    uint8_t cur_gmask = bb->prompt_gender_mask;
    int prior_ended = (int)bb->story_ended;
    int hist_gen_start = (plen > off_h) ? (plen - off_h) : 0;
    for (int i = hist_gen_start; i < keep_h; i++) {
        if (comb[i] == 2U) prior_ended = 1;
        if (i + 2 < keep_h && comb[i] == 35U && comb[i + 1] == 66U && comb[i + 2] == 8U) prior_ended = 1;
        if (BPE512_FLAGS[comb[i]] & TF_STARTS_WORD) {
            uint16_t wt[BB_MAX_SPAN];
            int ic = 0;
            int wl = assemble_bpe_word(comb, keep_h, i, wt, &ic);
            uint64_t h = fnv1a_u16_span(wt, wl);
            uint32_t f0 = BPE512_FLAGS[wt[0]];
            int hf = ((f0 & TF_FEM_PRON) || (wl == 2 && wt[0] == 51U && wt[1] == 24U)) ? 1 : 0;
            int hm = ((f0 & TF_MASC_PRON) || (wl == 2 && wt[0] == 51U && wt[1] == 36U)) ? 1 : 0;
            if ((cur_gmask & 3U) == 0U) {
                if (hf) cur_gmask |= 1U;
                else if (hm) cur_gmask |= 2U;
            }
            /* Only update gender mask from explicit role/family nouns on neutral prompts or matching possessives */
            if (!hf && !hm) {
                int pm = (i > 0 && (comb[i - 1] == 95U || (i >= 2 && comb[i - 2] == 51U && comb[i - 1] == 36U)));
                int pf_p = (i > 0 && (comb[i - 1] == 59U || (i >= 2 && comb[i - 2] == 51U && comb[i - 1] == 24U)));
                int is_fr = (wt[0] == 182U || wt[0] == 122U || wt[0] == 318U ||
                             hash_in_sorted(h, FEM_WORD_HASHES, FEM_WORD_HASHES_N));
                int is_mr = (wt[0] == 264U || wt[0] == 250U || wt[0] == 376U ||
                             hash_in_sorted(h, MASC_WORD_HASHES, MASC_WORD_HASHES_N));
                if (is_fr && ((cur_gmask & 3U) != 2U || pm)) cur_gmask |= 1U;
                if (is_mr && ((cur_gmask & 3U) != 1U || pf_p)) cur_gmask |= 2U;
            }
        }
    }

    /* Check story restart / premature EOS / post-end continuation inside fut */
    if (prior_ended) {
        for (int i = 0; i < flen; i++) {
            if (fut[i] != 2U) { ev->story_restart = 1; ev->post_end_tok = 1; break; }
        }
    }
    for (int i = 0; i < flen; i++) {
        if (fut[i] == 2U && (gen_so_far + i) < 40) {
            ev->prem_eos = 1;
            ev->story_restart = 1;
        }
    }
    for (int i = keep_h - 1; i < tot - 1; i++) {
        if (i < 0) continue;
        /* "Once upon" */
        if (comb[i] == 173U && comb[i + 1] == 193U && i + 1 >= keep_h) {
            ev->story_restart = 1;
        }
        /* "The end" appearing prematurely before token 36 (or followed by more story tokens) */
        if (i + 2 < tot && comb[i] == 35U && comb[i + 1] == 66U && comb[i + 2] == 8U && i + 2 >= keep_h) {
            int pos_in_gen = gen_so_far + (i - keep_h);
            if (pos_in_gen < 36 || (i + 4 < tot && comb[i + 4] != 2U)) {
                ev->story_restart = 1;
            }
        }
    }

    /* Back up to start of word straddling keep_h boundary (up to 4 tokens) */
    int scan_start = keep_h;
    for (int back = 0; back < 5 && scan_start > 0; back++) {
        if (BPE512_FLAGS[comb[scan_start]] & TF_STARTS_WORD) break;
        if (BPE512_FLAGS[comb[scan_start]] & (TF_PUNCT | TF_QUOTE)) break;
        scan_start--;
    }

    int i = scan_start;
    while (i < tot) {
        if (!(BPE512_FLAGS[comb[i]] & TF_STARTS_WORD)) { i++; continue; }
        uint16_t wt[BB_MAX_SPAN];
        int is_cap = 0;
        int wl = assemble_bpe_word(comb, tot, i, wt, &is_cap);
        int wend = i + wl;
        if (wend <= keep_h) { i = wend; continue; }

        uint64_t h = fnv1a_u16_span(wt, wl);
        uint32_t f0 = BPE512_FLAGS[wt[0]];
        int complete_word = (wend < tot) || (wl == 1 && (f0 & (TF_KNOWN_NAME | TF_FEM_PRON | TF_MASC_PRON | TF_PLUR_PRON | TF_ROLE_NOUN)));

        int sl = bb_find_slot(bb, h, 0);
        if (sl >= 0 && bb->slots[sl].from_prompt) {
            if (bb->slots[sl].kind == BB_KIND_NAMED) {
                ev->refs_prompt_named = 1;
                ev->matched_named_slot = sl;
            } else {
                ev->refs_prompt_role = 1;
                ev->matched_role_slot = sl;
            }
        } else if (wend == tot && wl >= 2) {
            for (int s = 0; s < bb->n_slots; s++) {
                if (bb->slots[s].from_prompt && bb->slots[s].kind == BB_KIND_NAMED && (int)bb->slots[s].len > wl) {
                    int ok = 1;
                    for (int k = 0; k < wl; k++) if (bb->slots[s].toks[k] != wt[k]) { ok = 0; break; }
                    if (ok) { ev->refs_prompt_named = 1; ev->matched_named_slot = s; break; }
                }
            }
        }

        int after_sent  = is_after_sent_boundary(comb, i);
        int after_named = is_after_named_intro(comb, i);
        if (after_named && is_cap) {
            if (sl < 0 || !bb->slots[sl].from_prompt) {
                ev->new_named_intro = 1;
                ev->ungrounded_named = 1;
            }
        }
        if (wt[0] == 275U && i >= keep_h) {
            ev->new_named_intro = 1;
        }

        if (complete_word && is_cap) {
            int is_known = (f0 & TF_KNOWN_NAME) ? 1 : 0;
            int is_nonname = hash_in_sorted(h, NONNAME_HASHES, NONNAME_HASHES_N) ||
                             (wl == 1 && (f0 & TF_NONNAME_CAP));
            int is_mid_open = (!after_sent && !is_nonname) ? 1 : 0;
            int is_sent_open_name = 0;
            if (after_sent && !is_nonname && wend < tot) {
                uint16_t nt = comb[wend];
                /* Followed by possessive 's (468) or narrative verb (was,had,said,saw,loved,wanted,went,found,played,felt,knew,could,would,did) */
                if (nt == 468U || nt == 27U || nt == 106U || nt == 72U || nt == 161U ||
                    nt == 277U || nt == 194U || nt == 216U || nt == 347U || nt == 110U ||
                    nt == 276U || nt == 293U || nt == 303U || nt == 369U || nt == 150U) {
                    is_sent_open_name = 1;
                }
            }
            int is_name_cand = (after_named || is_known || is_mid_open || is_sent_open_name);
            if (is_name_cand && (sl < 0 || !bb->slots[sl].from_prompt)) {
                ev->ungrounded_named = 1;
                if (is_known) ev->known_name_drift = 1;
                else          ev->unseen_cap_drift = 1;
            }
        }

        /* Check pronoun gender clash BEFORE expanding cur_gmask (catches "Her mom" on male prompt!) */
        int is_fem_pron  = ((f0 & TF_FEM_PRON) || (wl == 2 && wt[0] == 51U && wt[1] == 24U)) ? 1 : 0;  /* She/she/her/Her */
        int is_masc_pron = ((f0 & TF_MASC_PRON) || (wl == 2 && wt[0] == 51U && wt[1] == 36U)) ? 1 : 0; /* He/he/his/him/His */

        if (is_fem_pron) {
            if ((cur_gmask & 3U) == 2U) ev->pronoun_clash = 1;
            else if (cur_gmask & 1U)    ev->pronoun_consistent = 1;
            else                        cur_gmask |= 1U; /* Neutral prompt: latch first chosen gender! */
        } else if (is_masc_pron) {
            if ((cur_gmask & 3U) == 1U) ev->pronoun_clash = 1;
            else if (cur_gmask & 2U)    ev->pronoun_consistent = 1;
            else                        cur_gmask |= 2U; /* Neutral prompt: latch first chosen gender! */
        } else if (f0 & TF_PLUR_PRON) {
            if (cur_gmask & 4U)         ev->pronoun_consistent = 1;
        }

        /* Only expand cur_gmask to opposite gender if introduced cleanly via consistent possessive ("his mom", "her dad") or prompt was neutral */
        if (complete_word && !is_fem_pron && !is_masc_pron) {
            int prev_masc_poss = (i > 0 && (comb[i - 1] == 95U || (i >= 2 && comb[i - 2] == 51U && comb[i - 1] == 36U)));
            int prev_fem_poss  = (i > 0 && (comb[i - 1] == 59U || (i >= 2 && comb[i - 2] == 51U && comb[i - 1] == 24U)));
            int is_fem_role = (wt[0] == 182U || wt[0] == 122U || wt[0] == 318U ||
                               hash_in_sorted(h, FEM_WORD_HASHES, FEM_WORD_HASHES_N));
            int is_masc_role = (wt[0] == 264U || wt[0] == 250U || wt[0] == 376U ||
                                hash_in_sorted(h, MASC_WORD_HASHES, MASC_WORD_HASHES_N));
            if (is_fem_role && ((cur_gmask & 3U) != 2U || prev_masc_poss)) cur_gmask |= 1U;
            if (is_masc_role && ((cur_gmask & 3U) != 1U || prev_fem_poss)) cur_gmask |= 2U;
        }

        i = wend;
    }
}

static void bb_recent_mentions(
    const EntityBB *bb,
    const uint16_t *hist,
    int hlen,
    int *out_since_named,
    int *out_since_role
) {
    int last_n = -100, last_r = -100;
    int i = 0;
    while (i < hlen) {
        if (!(BPE512_FLAGS[hist[i]] & TF_STARTS_WORD)) { i++; continue; }
        uint16_t wt[BB_MAX_SPAN];
        int ic = 0;
        int wl = assemble_bpe_word(hist, hlen, i, wt, &ic);
        uint64_t h = fnv1a_u16_span(wt, wl);
        int sl = bb_find_slot(bb, h, 0);
        if (sl >= 0 && bb->slots[sl].from_prompt) {
            if (bb->slots[sl].kind == BB_KIND_NAMED) last_n = i;
            else                                     last_r = i;
        }
        i += wl;
    }
    *out_since_named = hlen - last_n;
    *out_since_role  = hlen - last_r;
}

/* ---------- Modular Dual-Critic Encoders: Fluency (32-bit) + EntityBB (16-bit), 0 FP! ---------- */

#define FLU_BITS 32
#define BB_BITS  16
#define FLU_CLS  24 /* 24 x 32 x 2 = 1,536 B (1.50 KiB) — Pillar 3 FluencyVetoTM */
#define BB_CLS   24 /* 24 x 16 x 2 =   768 B (0.75 KiB) — Gate 2 EntityBB VetoTM */
#define MAX_VCLS 24
#define MAX_VBIT 32
#define FUT_H     8

static void encode_window_dual(
    const EntityBB *bb,
    const uint16_t *hist,
    int hlen,
    int plen,
    const uint16_t fut[FUT_H],
    const uint64_t fut_nll[FUT_H],
    int gen_so_far,
    uint32_t *out_phi_flu,
    uint32_t *out_phi_bb,
    BBWinEval *out_bb_ev
) {
    uint32_t pf = 0U;
    uint16_t comb[72];
    int keep_h = (hlen > 64) ? 64 : hlen;
    int off_h  = hlen - keep_h;
    for (int i = 0; i < keep_h; i++) comb[i] = hist[off_h + i];
    for (int i = 0; i < FUT_H; i++)  comb[keep_h + i] = fut[i];
    int tot = keep_h + FUT_H;

    int has_unk = 0, adj_rep = 0, g2_rep = 0, g3_rep = 0, g4_rep = 0;
    int dbl_punct = 0, prem_eos = 0, punct_cnt = 0, space_cnt = 0;
    int cont_cnt = 0, sent_end = 0, spike_cnt = 0, burst_rep = 0;
    uint64_t nll_sum = 0ULL, nll_max = 0ULL;
    int all_low_nll = 1;

    uint16_t uniq[FUT_H];
    int n_uniq = 0;

    for (int i = 0; i < FUT_H; i++) {
        uint16_t tk = fut[i];
        uint32_t fk = BPE512_FLAGS[tk];
        int ci = keep_h + i;
        if (tk == 0U) has_unk = 1;
        if (tk == 2U && (gen_so_far + i) < 36) prem_eos = 1;
        if (ci > 0 && comb[ci] == comb[ci - 1]) adj_rep = 1;
        if (ci > 0 && (BPE512_FLAGS[comb[ci]] & TF_PUNCT) && (BPE512_FLAGS[comb[ci - 1]] & TF_PUNCT)) dbl_punct = 1;
        if (fk & TF_PUNCT) punct_cnt++;
        if (fk & TF_SENT_END) sent_end = 1;
        if (fk & TF_STARTS_WORD) space_cnt++;
        if (fk & (TF_FULL_WORD | TF_ROLE_NOUN | TF_KNOWN_NAME)) cont_cnt++;

        for (int b = 1; b <= 4 && ci - b >= 0; b++) {
            if (comb[ci - b] == tk && tk != 9U && tk != 5U && tk != 11U) { burst_rep++; break; }
        }

        int seen = 0;
        for (int u = 0; u < n_uniq; u++) if (uniq[u] == tk) { seen = 1; break; }
        if (!seen) uniq[n_uniq++] = tk;

        if (ci >= 2) {
            for (int j = (ci > 24 ? ci - 24 : 0); j + 1 < ci; j++) {
                if (comb[j] == comb[ci - 1] && comb[j + 1] == comb[ci]) { g2_rep = 1; break; }
            }
        }
        if (ci >= 3) {
            for (int j = 0; j + 2 < ci; j++) {
                if (comb[j] == comb[ci - 2] && comb[j + 1] == comb[ci - 1] && comb[j + 2] == comb[ci]) { g3_rep = 1; break; }
            }
        }
        if (ci >= 4) {
            for (int j = 0; j + 3 < ci; j++) {
                if (comb[j] == comb[ci - 3] && comb[j + 1] == comb[ci - 2] &&
                    comb[j + 2] == comb[ci - 1] && comb[j + 3] == comb[ci]) { g4_rep = 1; break; }
            }
        }

        uint64_t nl = fut_nll[i];
        nll_sum += nl;
        if (nl > nll_max) nll_max = nl;
        if (nl > (6ULL << 32)) spike_cnt++;
        if (nl >= ((1ULL << 32) + (1ULL << 30))) all_low_nll = 0;
    }

    int q_before = 0, q_fut = 0;
    for (int i = 0; i < keep_h; i++) if (BPE512_FLAGS[comb[i]] & TF_QUOTE) q_before++;
    for (int i = 0; i < FUT_H; i++)  if (BPE512_FLAGS[fut[i]] & TF_QUOTE) q_fut++;
    int quote_unbal_worse = (((q_before & 1) == 0) && (((q_before + q_fut) & 1) == 1) && q_fut >= 1) ? 1 : 0;

    int reuses_cont = 0, reuses_ent = 0;
    for (int i = 0; i < FUT_H; i++) {
        uint16_t tk = fut[i];
        uint32_t fk = BPE512_FLAGS[tk];
        if (!(fk & (TF_FULL_WORD | TF_ROLE_NOUN | TF_KNOWN_NAME))) continue;
        for (int j = 0; j < keep_h; j++) {
            if (comb[j] == tk) {
                reuses_cont = 1;
                if (fk & (TF_ROLE_NOUN | TF_KNOWN_NAME)) reuses_ent = 1;
                break;
            }
        }
    }

    int clean_after_end = 0, broken_after_end = 0;
    for (int i = 0; i < FUT_H; i++) {
        int ci = keep_h + i;
        if (ci > 0 && (BPE512_FLAGS[comb[ci - 1]] & TF_SENT_END)) {
            uint32_t fc = BPE512_FLAGS[comb[ci]];
            int is_cap_ok = (fc & (TF_CAP_SP | TF_QUOTE)) ? 1 : 0;
            if ((fc & TF_BARE_SPACE) && ci + 1 < tot && (BPE512_FLAGS[comb[ci + 1]] & TF_CAP_RAW)) is_cap_ok = 1;
            if (is_cap_ok || comb[ci] == 2U) clean_after_end = 1;
            else                             broken_after_end = 1;
        }
    }

    uint64_t mean_nll = nll_sum / (uint64_t)FUT_H;
    const uint64_t B1 = (1ULL << 32);

    if (has_unk)                              pf |= (1U << 0);
    if (adj_rep)                              pf |= (1U << 1);
    if (g2_rep)                               pf |= (1U << 2);
    if (g3_rep)                               pf |= (1U << 3);
    if (g4_rep)                               pf |= (1U << 4);
    if (n_uniq < 5)                           pf |= (1U << 5);
    if (n_uniq < 6)                           pf |= (1U << 6);
    if (n_uniq >= 7)                          pf |= (1U << 7);
    if (dbl_punct)                            pf |= (1U << 8);
    if (prem_eos)                             pf |= (1U << 9);
    if (quote_unbal_worse)                    pf |= (1U << 10);
    if (mean_nll < (B1 + (B1 >> 1)))          pf |= (1U << 11);
    if (mean_nll < (2ULL * B1 + (B1 >> 2)))   pf |= (1U << 12);
    if (mean_nll < (3ULL * B1))               pf |= (1U << 13);
    if (mean_nll > (3ULL * B1 + (B1 >> 1)))   pf |= (1U << 14);
    if (mean_nll > (4ULL * B1 + (B1 >> 1)))   pf |= (1U << 15);
    if (mean_nll > (6ULL * B1))               pf |= (1U << 16);
    if (nll_max  > (7ULL * B1 + (B1 >> 1)))   pf |= (1U << 17);
    if (nll_max  > (10ULL * B1))              pf |= (1U << 18);
    if (all_low_nll)                          pf |= (1U << 19);
    if (cont_cnt >= 1)                        pf |= (1U << 20);
    if (cont_cnt >= 2)                        pf |= (1U << 21);
    if (reuses_cont)                          pf |= (1U << 22);
    if (reuses_ent)                           pf |= (1U << 23);
    if (space_cnt == 0)                       pf |= (1U << 24);
    if (punct_cnt >= 4)                       pf |= (1U << 25);
    if (sent_end)                             pf |= (1U << 26);
    if (clean_after_end)                      pf |= (1U << 27);
    if (broken_after_end)                     pf |= (1U << 28);
    if (spike_cnt >= 2)                       pf |= (1U << 29);
    if (burst_rep >= 3)                       pf |= (1U << 30);
    if (tot > 0 && space_cnt >= 4)            pf |= (1U << 31);

    /* Dedicated 16-bit Entity Blackboard relational bitvector (zero fluency cross-talk!) */
    BBWinEval bev;
    bb_eval_window(bb, hist, hlen, plen, fut, FUT_H, gen_so_far, &bev);
    if (out_bb_ev) *out_bb_ev = bev;

    uint32_t pb = 0U;
    int is_clean = (!bev.ungrounded_named && !bev.new_named_intro && !bev.story_restart &&
                    !bev.pronoun_clash && !bev.prem_eos) ? 1 : 0;
    int has_named = (bb->n_prompt_named > 0) ? 1 : 0;
    int single_g  = ((bb->prompt_gender_mask & 3U) == 1U || (bb->prompt_gender_mask & 3U) == 2U) ? 1 : 0;
    int grounded  = (bev.refs_prompt_named || bev.refs_prompt_role ||
                     (bev.pronoun_consistent && !bev.pronoun_clash)) ? 1 : 0;

    if (bev.ungrounded_named)                               pb |= (1U << 0);
    if (bev.new_named_intro)                                pb |= (1U << 1);
    if (bev.story_restart)                                  pb |= (1U << 2);
    if (bev.pronoun_clash)                                  pb |= (1U << 3);
    if (bev.prem_eos)                                       pb |= (1U << 4);
    if (bev.refs_prompt_named)                              pb |= (1U << 5);
    if (bev.refs_prompt_role)                               pb |= (1U << 6);
    if (bev.pronoun_consistent && !bev.pronoun_clash)       pb |= (1U << 7);
    if (has_named)                                          pb |= (1U << 8);
    if (single_g)                                           pb |= (1U << 9);
    if (bev.ungrounded_named && !bev.refs_prompt_named)     pb |= (1U << 10);
    if (bev.known_name_drift)                               pb |= (1U << 11);
    if (bev.unseen_cap_drift)                               pb |= (1U << 12);
    if (bev.post_end_tok)                                   pb |= (1U << 13);
    if (is_clean)                                           pb |= (1U << 14);
    if (grounded)                                           pb |= (1U << 15);

    if (out_phi_flu) *out_phi_flu = pf;
    if (out_phi_bb)  *out_phi_bb  = pb;
}

/* ---------- Asymmetric Unbribable Pure-Tsetlin Veto Critic (0 FP, int8 TA States) ---------- */

typedef struct {
    int      n_cls;
    int      n_bits;
    int8_t   ta_pos[MAX_VCLS][MAX_VBIT];
    int8_t   ta_neg[MAX_VCLS][MAX_VBIT];
    uint32_t inc_pos[MAX_VCLS];
    uint32_t inc_neg[MAX_VCLS];
} UnbribableVetoTM;

static void uveto_init(UnbribableVetoTM *tm, int n_cls, int n_bits, uint64_t *rng) {
    memset(tm, 0, sizeof(*tm));
    tm->n_cls  = n_cls;
    tm->n_bits = n_bits;
    for (int c = 0; c < n_cls; c++) {
        for (int f = 0; f < n_bits; f++) {
            tm->ta_pos[c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
            tm->ta_neg[c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
        }
    }
}

static inline int uveto_eval(const UnbribableVetoTM *tm, uint32_t phi, uint8_t *fired) {
    uint32_t mask = (tm->n_bits >= 32) ? 0xFFFFFFFFU : ((1U << tm->n_bits) - 1U);
    uint32_t p = phi & mask;
    int v_cnt = 0;
    for (int c = 0; c < tm->n_cls; c++) {
        uint32_t ip = tm->inc_pos[c], in = tm->inc_neg[c];
        int hit = ((ip | in) != 0U) && ((((~p) & ip) | (p & in)) == 0U);
        if (fired) fired[c] = (uint8_t)hit;
        v_cnt += hit;
    }
    return v_cnt;
}

/*
 * Pure Tsetlin Type I / Type II Asymmetric Hard-Veto Update:
 *   - y_valid == 1 (clean human English): EVERY firing VETO clause gets immediate Type II sharpening.
 *   - y_valid == 0 (violation): recruit/reinforce until T_v = 4 detectors fire; gentle 1/32 Type Ib
 *     relaxation preserves specialized multi-mode detectors without cross-mode erasure!
 */
static void uveto_update(UnbribableVetoTM *tm, uint32_t phi, int y_valid, uint64_t *rng) {
    uint8_t fired[MAX_VCLS];
    int v_cnt = uveto_eval(tm, phi, fired);
    int nb = tm->n_bits;
    if (y_valid) {
        for (int c = 0; c < tm->n_cls; c++) {
            if (!fired[c]) continue;
            int8_t *tp = tm->ta_pos[c];
            int8_t *tn = tm->ta_neg[c];
            uint32_t ip = tm->inc_pos[c];
            uint32_t in = tm->inc_neg[c];
            for (int f = 0; f < nb; f++) {
                uint32_t b = (phi >> f) & 1U;
                if (!b) { if (tp[f] < 0) { tp[f]++; if (tp[f] == 0) ip |= (1U << f); } }
                else    { if (tn[f] < 0) { tn[f]++; if (tn[f] == 0) in |= (1U << f); } }
            }
            tm->inc_pos[c] = ip;
            tm->inc_neg[c] = in;
        }
        return;
    }
    int T_v = 4;
    if (v_cnt >= T_v) return;
    int num = T_v - v_cnt;
    for (int c = 0; c < tm->n_cls; c++) {
        if ((int)(xorshift64star(rng) % (uint64_t)T_v) >= num) continue;
        int8_t *tp = tm->ta_pos[c];
        int8_t *tn = tm->ta_neg[c];
        uint32_t ip = tm->inc_pos[c];
        uint32_t in = tm->inc_neg[c];
        int is_empty = ((ip | in) == 0U);
        if (fired[c] || is_empty) {
            for (int f = 0; f < nb; f++) {
                uint32_t b = (phi >> f) & 1U;
                uint64_t r = xorshift64star(rng);
                if (b) {
                    if ((r & 1ULL) == 0ULL && tp[f] < 127) { tp[f]++; if (tp[f] == 0) ip |= (1U << f); }
                    if (tn[f] > -127) { tn[f]--; if (tn[f] == -1) in &= ~(1U << f); }
                } else {
                    if (tn[f] >= 0 && (r & 3ULL) == 0ULL && tn[f] < 127) tn[f]++;
                    if (tp[f] > -127) { tp[f]--; if (tp[f] == -1) ip &= ~(1U << f); }
                }
            }
        } else {
            for (int f = 0; f < nb; f++) {
                uint64_t r = xorshift64star(rng);
                if ((r & 31ULL) == 0ULL && tp[f] > -127) { tp[f]--; if (tp[f] == -1) ip &= ~(1U << f); }
                if (((r >> 8) & 31ULL) == 0ULL && tn[f] > -127) { tn[f]--; if (tn[f] == -1) in &= ~(1U << f); }
            }
        }
        tm->inc_pos[c] = ip;
        tm->inc_neg[c] = in;
    }
}

static void uveto_decompile(const UnbribableVetoTM *tm, const char **names, const char *title) {
    printf("--- %s (%d clauses x %d bits = %d B, 0 FP) ---\n",
           title, tm->n_cls, tm->n_bits, tm->n_cls * tm->n_bits * 2);
    uint32_t seen_p[MAX_VCLS], seen_n[MAX_VCLS];
    int nseen = 0;
    for (int c = 0; c < tm->n_cls; c++) {
        uint32_t ip = tm->inc_pos[c], in = tm->inc_neg[c];
        if ((ip | in) == 0U) continue;
        int dup = 0;
        for (int k = 0; k < nseen; k++) if (seen_p[k] == ip && seen_n[k] == in) { dup = 1; break; }
        if (dup) continue;
        seen_p[nseen] = ip; seen_n[nseen] = in; nseen++;
        int cnt = 0;
        for (int c2 = 0; c2 < tm->n_cls; c2++) if (tm->inc_pos[c2] == ip && tm->inc_neg[c2] == in) cnt++;
        printf("  [%dx HARD_VETO] :- ", cnt);
        int first = 1;
        for (int f = 0; f < tm->n_bits; f++) {
            int pos = (int)((ip >> f) & 1U), neg = (int)((in >> f) & 1U);
            if (!pos && !neg) continue;
            if (!first) printf(" AND ");
            first = 0;
            if (neg) printf("NOT ");
            printf("%s", names[f]);
        }
        printf("\n");
    }
}

static const char *FLU_NAMES[FLU_BITS] = {
    "HasUNK", "AdjRepeat", "Repeat2Gram", "Repeat3Gram",
    "Repeat4Gram", "Uniq<5", "Uniq<6", "Uniq>=7",
    "DoublePunct", "PrematureEOS", "QuoteUnbal", "NLL<1.5b",
    "NLL<2.25b", "NLL<3.0b", "NLL>3.5b", "NLL>4.5b",
    "NLL>6.0b", "MaxNLL>7.5b", "MaxNLL>10b", "AllLowNLL",
    "Content>=1", "Content>=2", "ReuseContent", "ReuseEntity",
    "NoSpaceWord", "Punct>=4", "HasSentEnd", "CleanCapAfterEnd",
    "BrokenAfterEnd", "Spikes>=2", "BurstRep>=3", "SpaceWords>=4"
};

static const char *BB_NAMES[BB_BITS] = {
    "BB_UngroundedNamed", "BB_NewNamedIntro", "BB_StoryRestart", "BB_PronounClash",
    "BB_PrematureEOS", "BB_RefsPromptNamed", "BB_RefsPromptRole", "BB_PronounConsist",
    "BB_HasPromptNamed", "BB_IsSingleGender", "BB_DriftNoRef", "BB_KnownNameDrift",
    "BB_UnseenCapDrift", "BB_PostEndToken", "BB_CleanCont", "BB_PromptGrounded"
};

/* ---------- Helper: Clean Sentence-Aligned Prompt Boundary ---------- */

static int pick_prompt_len(const uint16_t *story, size_t slen) {
    int lim = (slen > 42) ? 42 : (int)slen;
    for (int k = 20; k < lim; k++) {
        if (BPE512_FLAGS[story[k]] & TF_SENT_END) return k + 1;
    }
    int lim2 = (slen > 40) ? 40 : (int)slen;
    for (int k = 28; k < lim2; k++) {
        if (BPE512_FLAGS[story[k]] & TF_STARTS_WORD) return k;
    }
    return 32;
}

static void score_window_v8(
    HDModel *m,
    const SemFreqTree *tr,
    const Config *cfg,
    const uint16_t *sig_lut,
    const CtxSnap *base_snap,
    const uint16_t fut[FUT_H],
    uint64_t out_nll[FUT_H]
) {
    ctx_load(m, base_snap);
    StepState ss;
    for (int h = 0; h < FUT_H; h++) {
        v8_compute_step(m, tr, cfg, sig_lut, &ss);
        out_nll[h] = v8_tok_nll_q32(&ss, m, tr, cfg, sig_lut, fut[h]);
        v8_commit_tok(m, &ss, fut[h], cfg);
    }
}

/* ---------- Balanced 1:1 Dataset Builder for FluencyVetoTM & BBVetoTM ---------- */

typedef struct {
    uint32_t phi_flu;
    uint32_t phi_bb;
    uint8_t  y_valid;
    uint8_t  neg_kind; /* 0=real, 1=loop, 2=stut, 3=splice, 4=punct/eos, 5=ungr_name, 6=restart, 7=pron_clash */
} DualSample;

static int build_dual_dataset(
    HDModel *m,
    const SemFreqTree *tr,
    const Config *cfg,
    const uint16_t *sig_lut,
    const uint16_t *stream,
    size_t n_stream,
    int max_stories,
    int filter_clean_pos, /* 1 for train, 0 for honest unfiltered val! */
    DualSample *out_samps,
    int max_samps,
    uint64_t *rng
) {
    int n_out = 0;
    size_t pos = 0;
    CtxSnap snap;
    StepState ss;
    int stories_used = 0;

    static const uint16_t drift_names[8] = { 113U, 195U, 198U, 225U, 290U, 362U, 381U, 390U };

    while (pos + 64 < n_stream && stories_used < max_stories && n_out + 3 <= max_samps) {
        size_t s_start = pos;
        while (pos < n_stream && stream[pos] != 2U) pos++;
        size_t s_end = pos;
        if (pos < n_stream) pos++;
        if (s_start == 0 || s_end - s_start < 64) continue;

        int plen = pick_prompt_len(&stream[s_start], s_end - s_start);
        /* Jitter anchor offset across sentence interiors for training so HasSentEnd occurs naturally in positives! */
        int anchor = plen;
        if (filter_clean_pos) {
            size_t avail = (s_end - s_start > (size_t)plen + FUT_H + 2) ? (s_end - s_start - (size_t)plen - FUT_H - 1) : 0;
            if (avail > 24) avail = 24;
            if (avail > 0) anchor = plen + (int)(xorshift64star(rng) % (avail + 1));
        }
        if (s_start + (size_t)anchor + FUT_H >= s_end) continue;

        EntityBB bb;
        bb_init_from_prompt(&bb, &stream[s_start], plen);

        model_reset_ctx(m, cfg);
        advance_ctx(m, stream[s_start], cfg);
        for (int i = 1; i < anchor; i++) {
            v8_compute_step(m, tr, cfg, sig_lut, &ss);
            v8_commit_tok(m, &ss, stream[s_start + (size_t)i], cfg);
        }
        ctx_save(m, &snap);

        /* 1. Positive sample: TRUE human 8-token continuation */
        uint16_t pos_fut[FUT_H];
        uint64_t pos_nll[FUT_H];
        for (int h = 0; h < FUT_H; h++) pos_fut[h] = stream[s_start + (size_t)anchor + (size_t)h];
        score_window_v8(m, tr, cfg, sig_lut, &snap, pos_fut, pos_nll);
        uint32_t p_flu = 0U, p_bb = 0U;
        BBWinEval pev;
        encode_window_dual(&bb, &stream[s_start], anchor, plen, pos_fut, pos_nll, 16, &p_flu, &p_bb, &pev);

        if (filter_clean_pos) {
            if ((p_flu & ((1U << 0) | (1U << 1) | (1U << 3) | (1U << 4) | (1U << 8) | (1U << 9))) != 0U) continue;
            if (pev.ungrounded_named || pev.new_named_intro || pev.story_restart || pev.pronoun_clash || pev.prem_eos) continue;
        }
        stories_used++;
        out_samps[n_out].phi_flu = p_flu;
        out_samps[n_out].phi_bb  = p_bb;
        out_samps[n_out].y_valid = 1;
        out_samps[n_out].neg_kind = 0;
        n_out++;

        /* 2. One Fluency Negative (nk in {1, 2, 3, 4}, strictly 1:1 balanced for FluencyVetoTM!) */
        uint16_t neg_fut[FUT_H];
        uint64_t neg_nll[FUT_H];
        int fnk = 1 + (int)((uint64_t)stories_used % 4ULL);
        uint32_t nf_flu = 0U, nf_bb = 0U;
        if (fnk == 1) {
            /* On-policy greedy self-play loop */
            ctx_load(m, &snap);
            uint16_t hbuf[112];
            uint64_t gnll[32];
            int hl = (anchor > 64) ? 64 : anchor;
            for (int i = 0; i < hl; i++) hbuf[i] = stream[s_start + (size_t)(anchor - hl + i)];
            for (int st = 0; st < 28; st++) {
                v8_compute_step(m, tr, cfg, sig_lut, &ss);
                uint16_t kt[16]; uint64_t kn[16];
                int nk_t = v8_topk_tree(&ss, m, tr, cfg, sig_lut, 4, kt, kn);
                uint16_t tk = nk_t ? kt[0] : 9U;
                gnll[st] = nk_t ? kn[0] : (9ULL << 32);
                v8_commit_tok(m, &ss, tk, cfg);
                hbuf[hl + st] = tk;
            }
            encode_window_dual(&bb, hbuf, hl + 20, hl, &hbuf[hl + 20], &gnll[20], 20, &nf_flu, &nf_bb, NULL);
            if (!(nf_flu & (1U << 3)) && !(nf_flu & (1U << 4))) {
                for (int h = 0; h < FUT_H; h++) { neg_fut[h] = hbuf[hl + 12 + h]; neg_nll[h] = gnll[12 + h]; }
                encode_window_dual(&bb, hbuf, hl + 20, hl, neg_fut, neg_nll, 20, &nf_flu, &nf_bb, NULL);
            }
        } else {
            if (fnk == 2) {
                uint16_t a = stream[s_start + (size_t)anchor - 1];
                uint16_t b = stream[s_start + (size_t)anchor - 2];
                for (int h = 0; h < FUT_H; h++) neg_fut[h] = (h & 1) ? a : b;
            } else if (fnk == 3) {
                size_t off = (s_start + 5000 + (size_t)(xorshift64star(rng) % (n_stream - 6000))) % (n_stream - FUT_H - 1);
                for (int h = 0; h < FUT_H; h++) neg_fut[h] = stream[off + (size_t)h];
            } else {
                for (int h = 0; h < FUT_H; h++) neg_fut[h] = pos_fut[h];
                int sub = (int)(xorshift64star(rng) % 4ULL);
                if (sub == 0)      { neg_fut[2] = 455U; neg_fut[3] = 455U; neg_fut[4] = 462U; }
                else if (sub == 1) { neg_fut[1] = 455U; neg_fut[2] = 440U; neg_fut[3] = 441U; neg_fut[4] = 0U; }
                else if (sub == 2) { neg_fut[0] = 2U;   neg_fut[1] = 173U; neg_fut[2] = 193U; neg_fut[3] = 5U; }
                else               { neg_fut[3] = 2U;   neg_fut[4] = 2U; }
            }
            score_window_v8(m, tr, cfg, sig_lut, &snap, neg_fut, neg_nll);
            encode_window_dual(&bb, &stream[s_start], anchor, plen, neg_fut, neg_nll, 8, &nf_flu, &nf_bb, NULL);
        }
        out_samps[n_out].phi_flu = nf_flu;
        out_samps[n_out].phi_bb  = nf_bb;
        out_samps[n_out].y_valid = 0;
        out_samps[n_out].neg_kind = (uint8_t)fnk;
        n_out++;

        /* 3. One Entity-Blackboard Negative (nk in {5=ungr_name, 6=restart, 7=pron_clash}, 1:1 balanced for BBVetoTM!) */
        int bnk = 5 + (int)((uint64_t)stories_used % 3ULL);
        if (bnk == 7 && ((bb.prompt_gender_mask & 3U) != 1U && (bb.prompt_gender_mask & 3U) != 2U)) {
            bnk = (stories_used & 1) ? 5 : 6;
        }
        if (bnk == 5) {
            /* Fluent ungrounded named character OR "named <Fake>" intro */
            uint16_t fake = 113U;
            for (int t = 0; t < 8; t++) {
                uint16_t cand = drift_names[(stories_used + t) & 7];
                uint64_t ch = fnv1a_u16_span(&cand, 1);
                if (bb_find_slot(&bb, ch, 0) < 0) { fake = cand; break; }
            }
            int sub = (int)(xorshift64star(rng) % 3ULL);
            if (sub == 0) {
                neg_fut[0] = 170U; neg_fut[1] = 104U; neg_fut[2] = 462U; neg_fut[3] = fake;
                neg_fut[4] = 216U; neg_fut[5] = 14U;  neg_fut[6] = 9U;   neg_fut[7] = 350U;
            } else if (sub == 1) {
                neg_fut[0] = 5U;   neg_fut[1] = 135U; neg_fut[2] = 182U; neg_fut[3] = 275U;
                neg_fut[4] = fake; neg_fut[5] = 455U; neg_fut[6] = fake; neg_fut[7] = 277U;
            } else {
                /* Open-vocab unseen multi-token mid-sentence name ("One day, Bob saw a big") */
                neg_fut[0] = 170U; neg_fut[1] = 104U; neg_fut[2] = 462U; neg_fut[3] = 101U;
                neg_fut[4] = 443U; neg_fut[5] = 460U; neg_fut[6] = 161U; neg_fut[7] = 5U;
            }
        } else if (bnk == 6) {
            /* Mid-story restart: "Once upon", "</s> Once upon", or premature "The end." */
            int sub = (int)(xorshift64star(rng) % 3ULL);
            if (sub == 0) {
                static const uint16_t r0[FUT_H] = { 173U, 193U, 5U, 142U, 462U, 140U, 27U, 5U };
                for (int h = 0; h < FUT_H; h++) neg_fut[h] = r0[h];
            } else if (sub == 1) {
                static const uint16_t r1[FUT_H] = { 2U, 173U, 193U, 5U, 142U, 462U, 140U, 27U };
                for (int h = 0; h < FUT_H; h++) neg_fut[h] = r1[h];
            } else {
                static const uint16_t r2[FUT_H] = { 35U, 66U, 8U, 455U, 173U, 193U, 5U, 142U };
                for (int h = 0; h < FUT_H; h++) neg_fut[h] = r2[h];
            }
        } else {
            /* Fluent pronoun gender-clash (ultra-low NLL, opposite gender!) */
            int fem_only = ((bb.prompt_gender_mask & 3U) == 1U);
            if (fem_only) {
                static const uint16_t m_cont[FUT_H] = { 57U, 27U, 85U, 155U, 11U, 216U, 14U, 95U };
                for (int h = 0; h < FUT_H; h++) neg_fut[h] = m_cont[h];
            } else {
                static const uint16_t f_cont[FUT_H] = { 60U, 27U, 85U, 155U, 11U, 216U, 14U, 59U };
                for (int h = 0; h < FUT_H; h++) neg_fut[h] = f_cont[h];
            }
        }
        score_window_v8(m, tr, cfg, sig_lut, &snap, neg_fut, neg_nll);
        uint32_t nb_flu = 0U, nb_bb = 0U;
        encode_window_dual(&bb, &stream[s_start], anchor, plen, neg_fut, neg_nll, 8, &nb_flu, &nb_bb, NULL);
        out_samps[n_out].phi_flu = nb_flu;
        out_samps[n_out].phi_bb  = nb_bb;
        out_samps[n_out].y_valid = 0;
        out_samps[n_out].neg_kind = (uint8_t)bnk;
        n_out++;
    }
    return n_out;
}

/* ---------- 100-Story Generation & Drift Evaluation ---------- */

#define GEN_LEN      48
#define MAX_PLEN     44
#define MAX_STORIES 120

typedef struct {
    uint16_t toks[GEN_LEN];
    uint64_t nll_q32_sum;
    uint64_t lat_ns;
    int      len;
    int      rep3_cnt;
    int      rep4_cnt;
    int      dist2_num, dist2_den;
    int      dist3_num, dist3_den;
    int      flu_veto_pass, bb_veto_pass, veto_tot;
    int      ungrounded_named;
    int      story_restart;
    int      pronoun_clash;
    int      any_drift;
    int      kept_prompt_any;
    int      kept_prompt_named;
    int      pronoun_consist;
    int      has_prompt_named;
    int      is_single_gender;
} StoryMetrics;

static void compute_story_metrics(
    const EntityBB *bb,
    const uint16_t *prompt,
    int plen,
    const uint16_t *gen,
    int glen,
    const uint64_t *gen_nll,
    const UnbribableVetoTM *flu_hv,
    const UnbribableVetoTM *bb_hv,
    uint64_t lat_ns,
    StoryMetrics *sm
) {
    memset(sm, 0, sizeof(*sm));
    sm->len = glen;
    sm->lat_ns = lat_ns;
    for (int i = 0; i < glen; i++) {
        sm->toks[i] = gen[i];
        sm->nll_q32_sum += gen_nll[i];
    }

    uint16_t full[MAX_PLEN + GEN_LEN];
    for (int i = 0; i < plen; i++) full[i] = prompt[i];
    for (int i = 0; i < glen; i++) full[plen + i] = gen[i];

    for (int i = 0; i < glen; i++) {
        int ci = plen + i;
        if (ci >= 2) {
            for (int j = 0; j + 2 < ci; j++) {
                if (full[j] == full[ci - 2] && full[j + 1] == full[ci - 1] && full[j + 2] == full[ci]) {
                    sm->rep3_cnt++; break;
                }
            }
        }
        if (ci >= 3) {
            for (int j = 0; j + 3 < ci; j++) {
                if (full[j] == full[ci - 3] && full[j + 1] == full[ci - 2] &&
                    full[j + 2] == full[ci - 1] && full[j + 3] == full[ci]) {
                    sm->rep4_cnt++; break;
                }
            }
        }
    }

    for (int i = 0; i + 1 < glen; i++) {
        sm->dist2_den++;
        int dup = 0;
        for (int j = 0; j < i; j++) if (gen[j] == gen[i] && gen[j + 1] == gen[i + 1]) { dup = 1; break; }
        if (!dup) sm->dist2_num++;
    }
    for (int i = 0; i + 2 < glen; i++) {
        sm->dist3_den++;
        int dup = 0;
        for (int j = 0; j < i; j++) if (gen[j] == gen[i] && gen[j + 1] == gen[i + 1] && gen[j + 2] == gen[i + 2]) { dup = 1; break; }
        if (!dup) sm->dist3_num++;
    }

    for (int c = 0; c + FUT_H <= glen; c += FUT_H) {
        uint32_t pf = 0U, pb = 0U;
        encode_window_dual(bb, full, plen + c, plen, &gen[c], &gen_nll[c], c, &pf, &pb, NULL);
        sm->veto_tot++;
        int vf = uveto_eval(flu_hv, pf, NULL);
        int vb = uveto_eval(bb_hv,  pb, NULL);
        if (vf < 2) sm->flu_veto_pass++;
        if (vf < 2 && vb < 2) sm->bb_veto_pass++;
    }

    BBWinEval fev;
    bb_eval_window(bb, prompt, plen, plen, gen, glen, 0, &fev);
    sm->has_prompt_named = (bb->n_prompt_named > 0) ? 1 : 0;
    sm->is_single_gender = ((bb->prompt_gender_mask & 3U) == 1U || (bb->prompt_gender_mask & 3U) == 2U) ? 1 : 0;
    sm->ungrounded_named  = (fev.ungrounded_named || fev.new_named_intro) ? 1 : 0;
    sm->story_restart     = fev.story_restart;
    sm->pronoun_clash     = fev.pronoun_clash;
    sm->any_drift         = (sm->ungrounded_named || sm->story_restart || sm->pronoun_clash) ? 1 : 0;
    sm->kept_prompt_named = fev.refs_prompt_named;
    sm->kept_prompt_any   = (fev.refs_prompt_named || fev.refs_prompt_role) ? 1 : 0;
    sm->pronoun_consist   = (fev.pronoun_consistent && !fev.pronoun_clash) ? 1 : 0;
}

/*
 * Generate 48 real BPE-512 English tokens under mode:
 *   mode 0: Greedy (M=1)
 *   mode 1: Sample_T08 (M=1)
 *   mode 2: P3_Rollout_HardVeto (M=32, H=8) — FluencyVetoTM ONLY (NO Entity Blackboard)
 *   mode 3: Unified_BB_VetoOnly (M=32, H=8) — Mechanism 1 only (FluencyVetoTM + BBVetoTM)
 *   mode 4: Unified_BB_Full     (M=32, H=8) — Mechanism 1 + Mechanism 2 (BB Scoring + Span Probing)
 */
static void generate_story_unified(
    HDModel *m,
    const SemFreqTree *tr,
    const Config *cfg,
    const uint16_t *sig_lut,
    const UnbribableVetoTM *flu_hv,
    const UnbribableVetoTM *bb_hv,
    const EntityBB *bb,
    const uint16_t *prompt,
    int plen,
    int mode,
    int M_rollouts,
    uint64_t *rng,
    StoryMetrics *out_sm
) {
    uint16_t hist[MAX_PLEN + GEN_LEN];
    uint16_t gen[GEN_LEN];
    uint64_t gen_nll[GEN_LEN];
    for (int i = 0; i < plen; i++) hist[i] = prompt[i];
    int hlen = plen;
    int glen = 0;

    StepState ss;
    model_reset_ctx(m, cfg);
    advance_ctx(m, prompt[0], cfg);
    for (int i = 1; i < plen; i++) {
        v8_compute_step(m, tr, cfg, sig_lut, &ss);
        v8_commit_tok(m, &ss, prompt[i], cfg);
    }

    static CtxSnap base_snap;
    uint64_t t0 = now_ns();

    if (mode == 0 || mode == 1) {
        for (int step = 0; step < GEN_LEN; step++) {
            v8_compute_step(m, tr, cfg, sig_lut, &ss);
            uint16_t tok = 9U;
            uint64_t nll = 0ULL;
            if (mode == 0) {
                uint16_t kt[16]; uint64_t kn[16];
                int nk = v8_topk_tree(&ss, m, tr, cfg, sig_lut, 8, kt, kn);
                tok = (nk > 0) ? kt[0] : 9U;
                nll = (nk > 0) ? kn[0] : (9ULL << 32);
            } else {
                tok = v8_sample_tree(&ss, m, tr, cfg, sig_lut, 5, 4, rng, &nll);
            }
            v8_commit_tok(m, &ss, tok, cfg);
            gen[glen] = tok;
            gen_nll[glen] = nll;
            hist[hlen++] = tok;
            glen++;
        }
    } else {
        const int commit_k = 2;
        while (glen < GEN_LEN) {
            ctx_save(m, &base_snap);
            v8_compute_step(m, tr, cfg, sig_lut, &ss);
            uint16_t root_toks[16];
            uint64_t root_nlls[16];
            int n_root = v8_topk_tree(&ss, m, tr, cfg, sig_lut, 12, root_toks, root_nlls);

            int since_named = 100, since_role = 100;
            if (mode == 4) {
                bb_recent_mentions(bb, hist, hlen, &since_named, &since_role);
            }
            int at_sent_start = (hlen > 0 && (BPE512_FLAGS[hist[hlen - 1]] & TF_SENT_END)) ? 1 : 0;
            int at_clause_brk = (hlen > 0 && ((BPE512_FLAGS[hist[hlen - 1]] & TF_SENT_END) || hist[hlen - 1] == 462U)) ? 1 : 0;

            /* Mode 4 optional Blackboard probes (at most 3 of M=32 rollouts, scored strictly by true HD-TM v8 NLL!) */
            uint16_t prop_span1[BB_MAX_SPAN + 1];
            int prop_len1 = 0;
            uint16_t prop_span2[BB_MAX_SPAN + 1];
            int prop_len2 = 0;
            uint16_t prop_pron = 0U;

            if (mode == 4 && at_clause_brk) {
                if (bb->primary_slot >= 0) {
                    const EntitySlot *ps = &bb->slots[bb->primary_slot];
                    if (ps->kind == BB_KIND_NAMED && since_named >= 8 && ps->len <= 5) {
                        for (int k = 0; k < (int)ps->len; k++) prop_span1[k] = ps->toks[k];
                        prop_len1 = (int)ps->len;
                    } else if (ps->kind == BB_KIND_ROLE && since_role >= 8 && ps->len <= 4) {
                        prop_span1[0] = at_sent_start ? 35U : 9U;
                        for (int k = 0; k < (int)ps->len; k++) prop_span1[k + 1] = ps->toks[k];
                        prop_len1 = (int)ps->len + 1;
                    }
                }
                /* Secondary prompt entity probe (e.g. cow, mom, Tom, Sam) */
                for (int s = 0; s < bb->n_slots; s++) {
                    if (s == bb->primary_slot || !bb->slots[s].from_prompt) continue;
                    const EntitySlot *ss2 = &bb->slots[s];
                    if (ss2->kind == BB_KIND_NAMED && since_named >= 8 && ss2->len <= 5) {
                        for (int k = 0; k < (int)ss2->len; k++) prop_span2[k] = ss2->toks[k];
                        prop_len2 = (int)ss2->len;
                        break;
                    } else if (ss2->kind == BB_KIND_ROLE && since_role >= 8 && ss2->len <= 4) {
                        prop_span2[0] = at_sent_start ? 35U : 9U;
                        for (int k = 0; k < (int)ss2->len; k++) prop_span2[k + 1] = ss2->toks[k];
                        prop_len2 = (int)ss2->len + 1;
                        break;
                    }
                }
                if ((bb->prompt_gender_mask & 3U) == 1U)      prop_pron = at_sent_start ? 60U : 79U;
                else if ((bb->prompt_gender_mask & 3U) == 2U) prop_pron = at_sent_start ? 57U : 25U;
                else if (bb->prompt_gender_mask & 4U)         prop_pron = at_sent_start ? 69U : 116U;
            }

            uint16_t best_fut[FUT_H];
            uint64_t best_nll[FUT_H];
            int64_t  best_obj = -9000000000000000000LL;
            int      have_best = 0;

            for (int r = 0; r < M_rollouts; r++) {
                ctx_load(m, &base_snap);
                uint16_t fut[FUT_H];
                uint64_t fnll[FUT_H];

                const uint16_t *cur_prop = NULL;
                int cur_plen = 0;
                int prop_snum = 6;
                int use_pron = 0;
                if (mode == 4 && prop_len1 > 0 && r == M_rollouts - 4)      { cur_prop = prop_span1; cur_plen = prop_len1; prop_snum = 6; }
                else if (mode == 4 && prop_len1 > 0 && r == M_rollouts - 3) { cur_prop = prop_span1; cur_plen = prop_len1; prop_snum = 5; }
                else if (mode == 4 && prop_len2 > 0 && r == M_rollouts - 2) { cur_prop = prop_span2; cur_plen = prop_len2; prop_snum = 6; }
                else if (mode == 4 && prop_len1 > 0 && r == M_rollouts - 2) { cur_prop = prop_span1; cur_plen = prop_len1; prop_snum = 7; }
                else if (mode == 4 && prop_pron > 0 && r == M_rollouts - 1) { use_pron = 1; }

                for (int h = 0; h < FUT_H; h++) {
                    StepState rs;
                    if (h == 0) {
                        rs = ss;
                        if (cur_prop) {
                            fut[0]  = cur_prop[0];
                            fnll[0] = v8_tok_nll_q32(&rs, m, tr, cfg, sig_lut, fut[0]);
                        } else if (use_pron) {
                            fut[0]  = prop_pron;
                            fnll[0] = v8_tok_nll_q32(&rs, m, tr, cfg, sig_lut, fut[0]);
                        } else if (r < n_root) {
                            fut[0]  = root_toks[r];
                            fnll[0] = root_nlls[r];
                        } else {
                            int snum = (r & 1) ? 6 : 5;
                            fut[0] = v8_sample_tree(&rs, m, tr, cfg, sig_lut, snum, 4, rng, &fnll[0]);
                        }
                    } else {
                        v8_compute_step(m, tr, cfg, sig_lut, &rs);
                        if (cur_prop && h < cur_plen) {
                            fut[h]  = cur_prop[h];
                            fnll[h] = v8_tok_nll_q32(&rs, m, tr, cfg, sig_lut, fut[h]);
                        } else if (r == 0) {
                            uint16_t kt[16]; uint64_t kn[16];
                            int nk = v8_topk_tree(&rs, m, tr, cfg, sig_lut, 4, kt, kn);
                            fut[h]  = nk ? kt[0] : 9U;
                            fnll[h] = nk ? kn[0] : (9ULL << 32);
                        } else if (cur_prop) {
                            fut[h] = v8_sample_tree(&rs, m, tr, cfg, sig_lut, prop_snum, 4, rng, &fnll[h]);
                        } else if (use_pron) {
                            fut[h] = v8_sample_tree(&rs, m, tr, cfg, sig_lut, 6, 4, rng, &fnll[h]);
                        } else {
                            int snum = (r & 1) ? 6 : 5;
                            fut[h] = v8_sample_tree(&rs, m, tr, cfg, sig_lut, snum, 4, rng, &fnll[h]);
                        }
                    }
                    v8_commit_tok(m, &rs, fut[h], cfg);
                }

                uint32_t pf = 0U, pb = 0U;
                BBWinEval bev;
                encode_window_dual(bb, hist, hlen, plen, fut, fnll, glen, &pf, &pb, &bev);
                int64_t nll_kb = 0;
                for (int h = 0; h < FUT_H; h++) nll_kb += (int64_t)(fnll[h] >> 22);

                int vf = uveto_eval(flu_hv, pf, NULL);
                int vb = (mode >= 3) ? uveto_eval(bb_hv, pb, NULL) : 0;
                int hard_v = ((vf >= 2) ? vf : 0) + ((vb >= 2) ? vb : 0);
                int soft_v = ((vf == 1) ? 1 : 0) + ((vb == 1) ? 1 : 0);

                /* Strict lexicographic hard veto on consensus >= 2; light caution on single-clause warning */
                int64_t obj = -(int64_t)hard_v * 1000000LL - (int64_t)soft_v * 700LL - nll_kb;

                if (mode == 2) {
                    if (pf & (1U << 23)) obj += 800LL;
                } else if (mode == 4) {
                    /* Mechanism 2: Fluency-Guarded Blackboard Coherence Scoring (cooldown >= 14 prevents spam!) */
                    if (hard_v == 0 && vb == 0 && nll_kb < 16400LL) {
                        if (bev.refs_prompt_named && since_named >= 14) {
                            obj += 4600LL; /* re-anchors overdue protagonist name if genuinely fluent */
                        } else if (bev.refs_prompt_role && since_role >= 14) {
                            obj += 2600LL; /* re-anchors overdue role/animal entity */
                        }
                        if (bev.pronoun_consistent && !bev.pronoun_clash) {
                            obj += 700LL;
                        }
                    }
                }

                if (!have_best || obj > best_obj) {
                    best_obj = obj;
                    have_best = 1;
                    memcpy(best_fut, fut, sizeof(fut));
                    memcpy(best_nll, fnll, sizeof(fnll));
                }
            }

            ctx_load(m, &base_snap);
            int to_commit = commit_k;
            if (mode == 4 && prop_len1 > 2 && prop_len1 <= 5) {
                int match = 1;
                for (int k = 0; k < prop_len1; k++) if (best_fut[k] != prop_span1[k]) { match = 0; break; }
                if (match) to_commit = prop_len1;
            }
            if (mode == 4 && to_commit == commit_k && prop_len2 > 2 && prop_len2 <= 5) {
                int match = 1;
                for (int k = 0; k < prop_len2; k++) if (best_fut[k] != prop_span2[k]) { match = 0; break; }
                if (match) to_commit = prop_len2;
            }
            if (glen + to_commit > GEN_LEN) to_commit = GEN_LEN - glen;
            for (int c = 0; c < to_commit; c++) {
                v8_compute_step(m, tr, cfg, sig_lut, &ss);
                uint64_t true_nll = v8_tok_nll_q32(&ss, m, tr, cfg, sig_lut, best_fut[c]);
                v8_commit_tok(m, &ss, best_fut[c], cfg);
                gen[glen] = best_fut[c];
                gen_nll[glen] = true_nll;
                hist[hlen++] = best_fut[c];
                glen++;
            }
        }
    }

    uint64_t lat_ns = now_ns() - t0;
    compute_story_metrics(bb, prompt, plen, gen, glen, gen_nll, flu_hv, bb_hv, lat_ns, out_sm);
}

/* ---------- Main Gate 2 Unified Driver ---------- */

int main(int argc, char **argv) {
    const char *data_dir  = "../hd-tm/data";
    const char *ckpt_path = "../hd-tm/ckpt_v8_full_97_3_featonly_ep4.bin";
    uint64_t seed = 42ULL;
    int n_stories = 100;
    int skip_gate0 = 0;
    int print_toks = 1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--data-dir") == 0 && i + 1 < argc) data_dir = argv[++i];
        else if (strcmp(argv[i], "--ckpt") == 0 && i + 1 < argc) ckpt_path = argv[++i];
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--n-stories") == 0 && i + 1 < argc) n_stories = atoi(argv[++i]);
        else if (strcmp(argv[i], "--skip-gate0") == 0 && i + 1 < argc) skip_gate0 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--print-toks") == 0 && i + 1 < argc) print_toks = atoi(argv[++i]);
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }

    init_tables();
    Config cfg;
    setup_v8_featonly_cfg(&cfg);
    cfg.seed = seed;

    char tree_path[512], rank_path[512], tr_path[512], val_path[512];
    snprintf(tree_path, sizeof(tree_path), "%s/semfreq_tree.bin", data_dir);
    snprintf(rank_path, sizeof(rank_path), "%s/tok_rank.u16", data_dir);
    snprintf(tr_path,   sizeof(tr_path),   "%s/train_bpe512.u16", data_dir);
    snprintf(val_path,  sizeof(val_path),  "%s/val_bpe512.u16", data_dir);

    SemFreqTree tr;
    uint16_t tok_rank[VOCAB_SIZE];
    if (load_tree(tree_path, &tr) != 0) return 1;
    if (load_tok_rank(rank_path, tok_rank) != 0) return 1;

    size_t n_train = 0, n_val = 0;
    uint16_t *train_toks = load_u16_tokens(tr_path, 900000, &n_train);
    uint16_t *val_toks   = load_u16_tokens(val_path, 0, &n_val);
    if (!train_toks || !val_toks) return 1;

    HDModel *m = (HDModel *)alloc_aligned_zero(32, sizeof(HDModel));
    model_init(m, &cfg, &tr, tok_rank);
    uint64_t ckpt_rng = 0ULL;
    int last_ep = 0;
    if (load_checkpoint(ckpt_path, m, &ckpt_rng, &last_ep) != 0) {
        fprintf(stderr, "ERROR: failed loading checkpoint %s\n", ckpt_path);
        return 1;
    }

    uint64_t v8_hash = compute_weight_hash(m);
    const uint16_t *sig_lut = get_sig_lut(cfg.sig_mode);

    printf("V8_CKPT_BYTES=%zu\n", model_total_bytes(m));
    printf("V8_WEIGHT_HASH=0x%016llx\n", (unsigned long long)v8_hash);
    printf("BB_STRUCT_BYTES=%zu\n", sizeof(EntityBB));

    /* === GATE 0: Bit-Exact Verification of Frozen HD-TM v8 === */
    if (!skip_gate0) {
        EvalResult ev = eval_stream(m, &tr, val_toks, n_val, &cfg, 1);
        uint64_t us_x100 = (ev.decode_ns / 10ULL) / (ev.pred_tokens ? ev.pred_tokens : 1ULL);
        printf("GATE0_VAL_LOSS_Q32=%llu GATE0_US_X100=%llu\n",
               (unsigned long long)ev.loss_q32, (unsigned long long)us_x100);
        if (ev.loss_q32 != 1454273956998537ULL || v8_hash != 0xbdd53236f9ff207dULL) {
            fprintf(stderr, "FATAL: Gate-0 bit-exact checkpoint verification failed!\n");
            return 2;
        }
    }

    /* === Train Modular Critics: FluencyVetoTM (1.50 KiB) & BBVetoTM (0.75 KiB) === */
    uint64_t rng = seed ? seed : 1ULL;
    UnbribableVetoTM flu_hv, bb_hv;
    uveto_init(&flu_hv, FLU_CLS, FLU_BITS, &rng);
    uveto_init(&bb_hv,  BB_CLS,  BB_BITS,  &rng);

    static DualSample tr_samps[6400];
    static DualSample va_samps[1200];
    uint64_t t_tr0 = now_ns();
    int n_tr = build_dual_dataset(m, &tr, &cfg, sig_lut, train_toks, n_train, 1800, 1, tr_samps, 6400, &rng);
    int n_va = build_dual_dataset(m, &tr, &cfg, sig_lut, val_toks,   n_val,   300,  0, va_samps, 1200, &rng);

    for (int ep = 0; ep < 10; ep++) {
        for (int i = 0; i < n_tr; i++) {
            int k = (int)tr_samps[i].neg_kind;
            /* Strictly 1:1 balanced updates for FluencyVetoTM (pos + nk 1..4) */
            if (k == 0 || (k >= 1 && k <= 4)) {
                uveto_update(&flu_hv, tr_samps[i].phi_flu, (k == 0) ? 1 : 0, &rng);
            }
            /* Strictly 1:1 balanced updates for BBVetoTM (pos + nk 5..7) */
            if (k == 0 || k >= 5) {
                uveto_update(&bb_hv, tr_samps[i].phi_bb, (k == 0) ? 1 : 0, &rng);
            }
        }
    }
    uint64_t tr_ms = (now_ns() - t_tr0) / 1000000ULL;

    uint64_t hv_hash = 14695981039346656037ULL;
    hv_hash = hash_bytes_fnv1a(hv_hash, (const uint8_t *)flu_hv.ta_pos, sizeof(flu_hv.ta_pos));
    hv_hash = hash_bytes_fnv1a(hv_hash, (const uint8_t *)flu_hv.ta_neg, sizeof(flu_hv.ta_neg));
    hv_hash = hash_bytes_fnv1a(hv_hash, (const uint8_t *)bb_hv.ta_pos,  sizeof(bb_hv.ta_pos));
    hv_hash = hash_bytes_fnv1a(hv_hash, (const uint8_t *)bb_hv.ta_neg,  sizeof(bb_hv.ta_neg));

    /* Evaluate both modular critics on honest unfiltered held-out Val windows */
    uint64_t f_tp = 0, f_fn = 0, f_tn = 0, f_fp = 0;
    uint64_t b_tp = 0, b_fn = 0, b_tn = 0, b_fp = 0;
    uint64_t nk_tot[8] = {0}, f_det[8] = {0}, b_det[8] = {0};
    for (int i = 0; i < n_va; i++) {
        int vf = uveto_eval(&flu_hv, va_samps[i].phi_flu, NULL);
        int vb = uveto_eval(&bb_hv,  va_samps[i].phi_bb,  NULL);
        int pr_f = (vf < 2) ? 1 : 0;
        int pr_c = (vf < 2 && vb < 2) ? 1 : 0;
        int k = (int)va_samps[i].neg_kind;
        if (k == 0) {
            if (pr_f) f_tp++; else f_fn++;
            if (pr_c) b_tp++; else b_fn++;
        } else {
            nk_tot[k]++;
            if (!pr_f) { f_tn++; f_det[k]++; } else f_fp++;
            if (!pr_c) { b_tn++; b_det[k]++; } else b_fp++;
        }
    }
    uint64_t ftpr = (f_tp + f_fn) ? (f_tp * 10000ULL / (f_tp + f_fn)) : 0ULL;
    uint64_t ftnr = (f_tn + f_fp) ? (f_tn * 10000ULL / (f_tn + f_fp)) : 0ULL;
    uint64_t btpr = (b_tp + b_fn) ? (b_tp * 10000ULL / (b_tp + b_fn)) : 0ULL;
    uint64_t btnr = (b_tn + b_fp) ? (b_tn * 10000ULL / (b_tn + b_fp)) : 0ULL;

    printf("CRITIC_TRAIN_MS=%llu CRITIC_HASH=0x%016llx FLU_BYTES=%d BB_BYTES=%d TOTAL_CRITIC_BYTES=%d\n",
           (unsigned long long)tr_ms, (unsigned long long)hv_hash,
           FLU_CLS * FLU_BITS * 2, BB_CLS * BB_BITS * 2,
           FLU_CLS * FLU_BITS * 2 + BB_CLS * BB_BITS * 2);
    printf("FLU_CRITIC_VAL N_TR=%d N_VA=%d BAL_BP=%llu TPR_BP=%llu TNR_BP=%llu | LOOP=%llu STUT=%llu SPLICE=%llu PUNCT=%llu UNGR=%llu RESTART=%llu PCLASH=%llu\n",
           n_tr, n_va, (unsigned long long)((ftpr + ftnr) / 2ULL), (unsigned long long)ftpr, (unsigned long long)ftnr,
           (unsigned long long)(nk_tot[1] ? f_det[1] * 10000ULL / nk_tot[1] : 0ULL),
           (unsigned long long)(nk_tot[2] ? f_det[2] * 10000ULL / nk_tot[2] : 0ULL),
           (unsigned long long)(nk_tot[3] ? f_det[3] * 10000ULL / nk_tot[3] : 0ULL),
           (unsigned long long)(nk_tot[4] ? f_det[4] * 10000ULL / nk_tot[4] : 0ULL),
           (unsigned long long)(nk_tot[5] ? f_det[5] * 10000ULL / nk_tot[5] : 0ULL),
           (unsigned long long)(nk_tot[6] ? f_det[6] * 10000ULL / nk_tot[6] : 0ULL),
           (unsigned long long)(nk_tot[7] ? f_det[7] * 10000ULL / nk_tot[7] : 0ULL));
    printf("DUAL_CRITIC_VAL N_TR=%d N_VA=%d BAL_BP=%llu TPR_BP=%llu TNR_BP=%llu | LOOP=%llu STUT=%llu SPLICE=%llu PUNCT=%llu UNGR=%llu RESTART=%llu PCLASH=%llu\n",
           n_tr, n_va, (unsigned long long)((btpr + btnr) / 2ULL), (unsigned long long)btpr, (unsigned long long)btnr,
           (unsigned long long)(nk_tot[1] ? b_det[1] * 10000ULL / nk_tot[1] : 0ULL),
           (unsigned long long)(nk_tot[2] ? b_det[2] * 10000ULL / nk_tot[2] : 0ULL),
           (unsigned long long)(nk_tot[3] ? b_det[3] * 10000ULL / nk_tot[3] : 0ULL),
           (unsigned long long)(nk_tot[4] ? b_det[4] * 10000ULL / nk_tot[4] : 0ULL),
           (unsigned long long)(nk_tot[5] ? b_det[5] * 10000ULL / nk_tot[5] : 0ULL),
           (unsigned long long)(nk_tot[6] ? b_det[6] * 10000ULL / nk_tot[6] : 0ULL),
           (unsigned long long)(nk_tot[7] ? b_det[7] * 10000ULL / nk_tot[7] : 0ULL));
    uveto_decompile(&flu_hv, FLU_NAMES, "DECOMPILED FLUENCY HARD-VETO LAWS (FluencyVetoTM)");
    uveto_decompile(&bb_hv,  BB_NAMES,  "DECOMPILED ENTITY-BLACKBOARD HARD-VETO LAWS (BBVetoTM)");

    /* === Extract 100 Clean Held-Out Val Stories === */
    static uint16_t prompts[MAX_STORIES][MAX_PLEN];
    static int      plens[MAX_STORIES];
    static uint16_t human_cont[MAX_STORIES][GEN_LEN];
    static EntityBB story_bbs[MAX_STORIES];
    int n_loaded = 0;
    size_t vpos = 0;
    while (vpos + 88 < n_val && n_loaded < n_stories && n_loaded < MAX_STORIES) {
        size_t s0 = vpos;
        while (vpos < n_val && val_toks[vpos] != 2U) vpos++;
        size_t s1 = vpos;
        if (vpos < n_val) vpos++;
        if (s0 == 0 || s1 - s0 < 88) continue;
        int pl = pick_prompt_len(&val_toks[s0], s1 - s0);
        if (s0 + (size_t)pl + GEN_LEN > s1) continue;
        for (int i = 0; i < pl; i++) prompts[n_loaded][i] = val_toks[s0 + (size_t)i];
        for (int i = 0; i < GEN_LEN; i++) human_cont[n_loaded][i] = val_toks[s0 + (size_t)pl + (size_t)i];
        plens[n_loaded] = pl;
        bb_init_from_prompt(&story_bbs[n_loaded], prompts[n_loaded], pl);
        n_loaded++;
    }

    int bb_any_cnt = 0, bb_named_cnt = 0, bb_gend_cnt = 0;
    for (int i = 0; i < n_loaded; i++) {
        if (story_bbs[i].n_slots > 0) bb_any_cnt++;
        if (story_bbs[i].n_prompt_named > 0) bb_named_cnt++;
        if ((story_bbs[i].prompt_gender_mask & 3U) == 1U || (story_bbs[i].prompt_gender_mask & 3U) == 2U) bb_gend_cnt++;
    }
    printf("VAL_STORIES=%d BB_BOUND_ANY=%d BB_BOUND_NAMED=%d BB_SINGLE_GENDER=%d\n",
           n_loaded, bb_any_cnt, bb_named_cnt, bb_gend_cnt);

    /* === Arm 0: Human Val Reference Ceiling === */
    {
        uint64_t nll_sum = 0ULL, rep3_sum = 0ULL, rep4_sum = 0ULL, tok_sum = 0ULL;
        uint64_t d3_num = 0ULL, d3_den = 0ULL, bb_vp = 0ULL, vt_sum = 0ULL;
        uint64_t ungr = 0ULL, rst = 0ULL, pcls = 0ULL, anyd = 0ULL;
        uint64_t k_any = 0ULL, k_nam = 0ULL, nam_el = 0ULL, g_el = 0ULL, pcons = 0ULL;
        for (int si = 0; si < n_loaded; si++) {
            StepState ss;
            model_reset_ctx(m, &cfg);
            advance_ctx(m, prompts[si][0], &cfg);
            for (int i = 1; i < plens[si]; i++) {
                v8_compute_step(m, &tr, &cfg, sig_lut, &ss);
                v8_commit_tok(m, &ss, prompts[si][i], &cfg);
            }
            uint64_t hnll[GEN_LEN];
            for (int i = 0; i < GEN_LEN; i++) {
                v8_compute_step(m, &tr, &cfg, sig_lut, &ss);
                hnll[i] = v8_tok_nll_q32(&ss, m, &tr, &cfg, sig_lut, human_cont[si][i]);
                v8_commit_tok(m, &ss, human_cont[si][i], &cfg);
            }
            StoryMetrics sm;
            compute_story_metrics(&story_bbs[si], prompts[si], plens[si], human_cont[si], GEN_LEN, hnll, &flu_hv, &bb_hv, 0ULL, &sm);
            nll_sum += sm.nll_q32_sum; rep3_sum += (uint64_t)sm.rep3_cnt; rep4_sum += (uint64_t)sm.rep4_cnt;
            tok_sum += (uint64_t)sm.len; d3_num += (uint64_t)sm.dist3_num; d3_den += (uint64_t)sm.dist3_den;
            bb_vp += (uint64_t)sm.bb_veto_pass; vt_sum += (uint64_t)sm.veto_tot;
            ungr += (uint64_t)sm.ungrounded_named; rst += (uint64_t)sm.story_restart;
            anyd += (uint64_t)sm.any_drift; k_any += (uint64_t)sm.kept_prompt_any;
            if (sm.has_prompt_named) { nam_el++; k_nam += (uint64_t)sm.kept_prompt_named; }
            if (sm.is_single_gender) { g_el++; pcls += (uint64_t)sm.pronoun_clash; pcons += (uint64_t)sm.pronoun_consist; }
        }
        uint64_t mbits = ((nll_sum >> 22) * 1000ULL) / (tok_sum * 1024ULL);
        printf("GATE2_ARM[Human_Val_Ref] NLL_MB=%llu REP3_BP=%llu REP4_BP=%llu DIST3_BP=%llu BB_PASS_BP=%llu UNGR_BP=%llu RESTART_BP=%llu PCLASH_BP=%llu ANY_DRIFT_BP=%llu KEEP_ANY_BP=%llu KEEP_NAMED_BP=%llu PCONS_BP=%llu US_TOK=0 MS_STORY_X10=0 HASH=0x0000000000000000\n",
               (unsigned long long)mbits,
               (unsigned long long)(rep3_sum * 10000ULL / tok_sum),
               (unsigned long long)(rep4_sum * 10000ULL / tok_sum),
               (unsigned long long)(d3_num * 10000ULL / (d3_den ? d3_den : 1ULL)),
               (unsigned long long)(bb_vp * 10000ULL / (vt_sum ? vt_sum : 1ULL)),
               (unsigned long long)(ungr * 10000ULL / (uint64_t)n_loaded),
               (unsigned long long)(rst  * 10000ULL / (uint64_t)n_loaded),
               (unsigned long long)(g_el ? pcls * 10000ULL / g_el : 0ULL),
               (unsigned long long)(anyd * 10000ULL / (uint64_t)n_loaded),
               (unsigned long long)(k_any * 10000ULL / (uint64_t)n_loaded),
               (unsigned long long)(nam_el ? k_nam * 10000ULL / nam_el : 0ULL),
               (unsigned long long)(g_el ? pcons * 10000ULL / g_el : 0ULL));
    }

    /* === 5-Arm Ablation on 100 Held-Out Real Val Stories === */
    const char *arm_names[5] = {
        "Greedy(M=1)",
        "Sample_T08(M=1)",
        "P3_Rollout_HardVeto(M=32)",
        "Unified_BB_VetoOnly(M=32)",
        "Unified_BB_Full(M=32)"
    };
    int arm_modes[5] = { 0, 1, 2, 3, 4 };
    int arm_Ms[5]    = { 1, 1, 32, 32, 32 };

    for (int ai = 0; ai < 5; ai++) {
        uint64_t arm_rng = seed ^ (0xB7B7B7B7ULL + (uint64_t)ai * 2654435761ULL);
        uint64_t nll_sum = 0ULL, lat_sum = 0ULL, rep3_sum = 0ULL, rep4_sum = 0ULL, tok_sum = 0ULL;
        uint64_t d3_num = 0ULL, d3_den = 0ULL, bb_vp = 0ULL, vt_sum = 0ULL;
        uint64_t ungr = 0ULL, rst = 0ULL, pcls = 0ULL, anyd = 0ULL;
        uint64_t k_any = 0ULL, k_nam = 0ULL, nam_el = 0ULL, g_el = 0ULL, pcons = 0ULL;
        uint64_t out_hash = 14695981039346656037ULL;

        for (int si = 0; si < n_loaded; si++) {
            StoryMetrics sm;
            generate_story_unified(m, &tr, &cfg, sig_lut, &flu_hv, &bb_hv, &story_bbs[si],
                                   prompts[si], plens[si], arm_modes[ai], arm_Ms[ai], &arm_rng, &sm);
            out_hash = hash_bytes_fnv1a(out_hash, (const uint8_t *)sm.toks, sizeof(uint16_t) * (size_t)sm.len);

            nll_sum += sm.nll_q32_sum; lat_sum += sm.lat_ns;
            rep3_sum += (uint64_t)sm.rep3_cnt; rep4_sum += (uint64_t)sm.rep4_cnt;
            tok_sum += (uint64_t)sm.len; d3_num += (uint64_t)sm.dist3_num; d3_den += (uint64_t)sm.dist3_den;
            bb_vp += (uint64_t)sm.bb_veto_pass; vt_sum += (uint64_t)sm.veto_tot;
            ungr += (uint64_t)sm.ungrounded_named; rst += (uint64_t)sm.story_restart;
            anyd += (uint64_t)sm.any_drift; k_any += (uint64_t)sm.kept_prompt_any;
            if (sm.has_prompt_named) { nam_el++; k_nam += (uint64_t)sm.kept_prompt_named; }
            if (sm.is_single_gender) { g_el++; pcls += (uint64_t)sm.pronoun_clash; pcons += (uint64_t)sm.pronoun_consist; }

            if (print_toks && si < 6 && (ai == 2 || ai == 3 || ai == 4)) {
                printf("SAMPLE_G2[s=%d arm=%s drift=%d ungr=%d rst=%d pcls=%d knam=%d kany=%d] PROMPT:",
                       si, arm_names[ai], sm.any_drift, sm.ungrounded_named, sm.story_restart,
                       sm.pronoun_clash, sm.kept_prompt_named, sm.kept_prompt_any);
                for (int k = 0; k < plens[si]; k++) printf(" %u", (unsigned)prompts[si][k]);
                printf(" | GEN:");
                for (int k = 0; k < sm.len; k++) printf(" %u", (unsigned)sm.toks[k]);
                printf("\n");
            }
        }

        uint64_t mbits = ((nll_sum >> 22) * 1000ULL) / (tok_sum * 1024ULL);
        uint64_t us_tok = (lat_sum / 1000ULL) / (tok_sum ? tok_sum : 1ULL);
        uint64_t ms_story_x10 = (lat_sum / 100000ULL) / (uint64_t)n_loaded;
        printf("GATE2_ARM[%s] NLL_MB=%llu REP3_BP=%llu REP4_BP=%llu DIST3_BP=%llu BB_PASS_BP=%llu UNGR_BP=%llu RESTART_BP=%llu PCLASH_BP=%llu ANY_DRIFT_BP=%llu KEEP_ANY_BP=%llu KEEP_NAMED_BP=%llu PCONS_BP=%llu US_TOK=%llu MS_STORY_X10=%llu HASH=0x%016llx\n",
               arm_names[ai],
               (unsigned long long)mbits,
               (unsigned long long)(rep3_sum * 10000ULL / tok_sum),
               (unsigned long long)(rep4_sum * 10000ULL / tok_sum),
               (unsigned long long)(d3_num * 10000ULL / (d3_den ? d3_den : 1ULL)),
               (unsigned long long)(bb_vp * 10000ULL / (vt_sum ? vt_sum : 1ULL)),
               (unsigned long long)(ungr * 10000ULL / (uint64_t)n_loaded),
               (unsigned long long)(rst  * 10000ULL / (uint64_t)n_loaded),
               (unsigned long long)(g_el ? pcls * 10000ULL / g_el : 0ULL),
               (unsigned long long)(anyd * 10000ULL / (uint64_t)n_loaded),
               (unsigned long long)(k_any * 10000ULL / (uint64_t)n_loaded),
               (unsigned long long)(nam_el ? k_nam * 10000ULL / nam_el : 0ULL),
               (unsigned long long)(g_el ? pcons * 10000ULL / g_el : 0ULL),
               (unsigned long long)us_tok,
               (unsigned long long)ms_story_x10,
               (unsigned long long)out_hash);
        fflush(stdout);
    }

    free(train_toks);
    free(val_toks);
    free(m);
    return 0;
}
