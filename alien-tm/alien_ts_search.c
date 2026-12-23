/*
 * alien_ts_search.c — Pillar 3: Real TinyStories BPE-512 Pure-Tsetlin Veto Critic
 *                               & Microsecond Horizontal Rollout Lookahead Search
 *
 * Loads the verified 5.1241 MiB HD-TM v8 checkpoint (ckpt_v8_full_97_3_featonly_ep4.bin,
 * 1.2245 BPB, 32.42 us/tok on 1 CPU core) bit-exact without modifying hd_tm_v8.c, then
 * equips it with two native discrete-Boolean "alien" inference mechanisms:
 *
 *   1. StoryVetoTM (2,048 B = 2.0 KiB, 32 clauses x 32 binary trajectory features):
 *      A pure-Tsetlin (int8 TA states, Type I/II, 0 backprop) Coherence & Anti-Degeneration
 *      Veto Critic trained directly on real TinyStories train_bpe512.u16 8-token windows
 *      vs synthetic loops, stutters, cross-story incoherent splices, and punctuation breaks.
 *      Decompiles transparently into exact human-readable Boolean Veto Laws.
 *
 *   2. Microsecond Horizontal Rollout Lookahead Search (M = 16, 32, 64 futures, H = 8):
 *      Exploits HD-TM v8's ~32 us/tok single-core speed to clone its exact runtime context,
 *      simulate M complete 8-token English futures in milliseconds on 1 CPU core, hard-veto
 *      degenerate or incoherent trajectories via StoryVetoTM, and commit receding-horizon
 *      tokens from the lowest-NLL surviving future.
 *
 *   Benchmarks on held-out real TinyStories val_bpe512.u16 stories:
 *     - Gate 0: Bit-exact verification of checkpoint WEIGHT_HASH & Val-100K LOSS_Q32
 *     - Gate 1: StoryVetoTM held-out precision/recall/BalAcc + Prolog Veto Law decompilation
 *     - Bench 3A: Open-ended 48-token continuation (50 real Val stories):
 *         Greedy(M=1) vs Sample(M=1) vs 1-Step Veto(M=1) vs Alien Rollout+Veto(M=16, M=32)
 *     - Bench 3B: Zero-fine-tuning Hard Constrained Narrative Steering (40 real Val stories):
 *         Naturally weave an unseen required English concept into a fluent, loop-free story
 *         without forced token splicing: Greedy(M=1) vs Sample(M=1) vs Alien Steer(M=16,32,64)
 *
 * Hard Constraints:
 *   - 0 FP (0 source regex hits, 0 FP CPU instructions in objdump -d)
 *   - 0 Backprop / 0 BPTT / 0 Adam (100% pure integer C99 + int8 Tsetlin TA states)
 *   - Bit-exact determinism for fixed seed
 *
 * Compile:
 *   gcc -std=c99 -O3 -march=native -I../hd-tm -Wall -Wextra -Werror -o alien_ts_search alien_ts_search.c
 */

#include <stddef.h>

/* Reuse verified HD-TM v8 kernel bit-exact without duplicating or modifying hd_tm_v8.c */
#define main hd_tm_v8_orig_main
#include "../hd-tm/hd_tm_v8.c"
#undef main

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

/* Exact Q32 NLL of any candidate token tok under current StepState (1.0 bit = 2^32) */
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

/* Exact Top-K highest-probability tokens in V=512 via 9-level integer beam descent (< 3 us!) */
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
            /* Left child (y=0) */
            nxt[nnxt].node    = tr->child_l[nd];
            nxt[nnxt].nll_q32 = cur[i].nll_q32 + NLL_Q32_LUT[4096 - q];
            nnxt++;
            /* Right child (y=1) */
            nxt[nnxt].node    = tr->child_r[nd];
            nxt[nnxt].nll_q32 = cur[i].nll_q32 + NLL_Q32_LUT[q];
            nnxt++;
        }
        /* Partial selection sort to keep top-K lowest NLL */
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
        if (tok > 0 && tok < VOCAB_SIZE) { /* never emit <unk> (0) */
            out_toks[out_n] = (uint16_t)tok;
            out_nll[out_n]  = cur[i].nll_q32;
            out_n++;
        }
    }
    return out_n;
}

/* Fast 9-node pure-integer stochastic tree sample (returns true unscaled Q32 NLL!) */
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

/* ---------- BPE-512 Pure-Integer Linguistic Category Tables (0 FP!) ---------- */

/* Categories of TinyStories BPE-512 tokens for StoryVetoTM features */
static uint8_t TOK_IS_PUNCT[VOCAB_SIZE];
static uint8_t TOK_IS_SENT_END[VOCAB_SIZE];
static uint8_t TOK_IS_QUOTE[VOCAB_SIZE];
static uint8_t TOK_IS_SPACE_WORD[VOCAB_SIZE];
static uint8_t TOK_IS_CAP_START[VOCAB_SIZE];
static uint8_t TOK_IS_CONTENT[VOCAB_SIZE];
static uint8_t TOK_IS_ENTITY[VOCAB_SIZE];

static void init_bpe512_tables(void) {
    memset(TOK_IS_PUNCT, 0, sizeof(TOK_IS_PUNCT));
    memset(TOK_IS_SENT_END, 0, sizeof(TOK_IS_SENT_END));
    memset(TOK_IS_QUOTE, 0, sizeof(TOK_IS_QUOTE));
    memset(TOK_IS_SPACE_WORD, 0, sizeof(TOK_IS_SPACE_WORD));
    memset(TOK_IS_CAP_START, 0, sizeof(TOK_IS_CAP_START));
    memset(TOK_IS_CONTENT, 0, sizeof(TOK_IS_CONTENT));
    memset(TOK_IS_ENTITY, 0, sizeof(TOK_IS_ENTITY));

    /* Punctuation & Quotes (exact verified IDs from spm_bpe512.model) */
    TOK_IS_PUNCT[455] = 1; TOK_IS_SENT_END[455] = 1; /* '.' */
    TOK_IS_PUNCT[470] = 1; TOK_IS_SENT_END[470] = 1; /* '!' */
    TOK_IS_PUNCT[480] = 1; TOK_IS_SENT_END[480] = 1; /* '?' */
    TOK_IS_PUNCT[462] = 1; /* ',' */
    TOK_IS_PUNCT[494] = 1; /* ':' */
    TOK_IS_PUNCT[498] = 1; /* ';' */
    TOK_IS_QUOTE[55]  = 1; /* '▁"' */
    TOK_IS_QUOTE[465] = 1; /* '"' */

    /* Capitalized word-start pieces (sentence openers / character names) */
    static const uint16_t cap_ids[] = {
        21, 35, 39, 51, 55, 57, 60, 69, 81, 87, 90, 93, 101, 113, 119, 134, 149,
        154, 170, 173, 195, 198, 214, 225, 238, 282, 290, 318, 324, 329, 333, 342,
        354, 358, 362, 381, 387, 390, 406, 411, 432,
        463, 466, 467, 469, 471, 472, 473, 475, 476, 477, 478, 481, 483, 484, 485, 487, 488, 490, 491, 492, 493
    };
    for (size_t i = 0; i < sizeof(cap_ids) / sizeof(cap_ids[0]); i++) TOK_IS_CAP_START[cap_ids[i]] = 1;

    /* Named character / protagonist entities */
    static const uint16_t ent_ids[] = {
        113, /* Lily */ 122, /* mom */ 182, /* girl */ 195, /* Tim */ 198, /* Ben */
        225, /* Tom */ 250, /* man */ 264, /* boy */ 285, /* bird */ 290, /* Timmy */
        318, /* Mom */ 362, /* Jack */ 376, /* dad */ 381, /* Sara */ 390, /* Sam */
        393, /* dog */ 411, /* Ann */ 431, /* cat */ 432 /* Anna */
    };
    for (size_t i = 0; i < sizeof(ent_ids) / sizeof(ent_ids[0]); i++) {
        TOK_IS_ENTITY[ent_ids[i]] = 1;
        TOK_IS_CONTENT[ent_ids[i]] = 1;
        TOK_IS_SPACE_WORD[ent_ids[i]] = 1;
    }

    /* Full-word narrative content tokens (nouns/verbs/adjectives in BPE-512) */
    static const uint16_t cont_ids[] = {
        72, 104, 110, 125, 132, 135, 142, 152, 155, 159, 161, 183, 194, 216, 227, 228,
        230, 231, 232, 233, 243, 249, 252, 253, 254, 263, 266, 275, 276, 277, 283, 293,
        294, 296, 302, 303, 308, 312, 315, 317, 320, 323, 330, 334, 339, 341, 343, 346,
        347, 350, 351, 359, 363, 369, 370, 371, 374, 378, 380, 383, 384, 394, 395, 396,
        401, 405, 409, 416, 421, 433
    };
    for (size_t i = 0; i < sizeof(cont_ids) / sizeof(cont_ids[0]); i++) {
        TOK_IS_CONTENT[cont_ids[i]] = 1;
        TOK_IS_SPACE_WORD[cont_ids[i]] = 1;
    }

    /* Common space-prefixed function words (for subword-salad detection) */
    static const uint16_t sp_ids[] = {
        4, 5, 6, 7, 9, 11, 13, 14, 15, 16, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30, 35,
        37, 39, 43, 44, 45, 51, 52, 53, 55, 57, 59, 60, 64, 66, 69, 70, 74, 75, 76, 77,
        79, 81, 85, 87, 88, 90, 91, 93, 94, 95, 99, 100, 101, 105, 106, 108, 111, 112,
        116, 119, 120, 128, 130, 134, 137, 139, 140, 146, 147, 148, 149, 150, 153, 154,
        156, 157, 160, 162, 163, 170, 173, 175, 178, 180, 181, 184, 186, 187, 188, 189,
        190, 192, 193, 197, 201, 206, 207, 211, 214, 215, 217, 218, 220, 234, 235, 238,
        242, 244, 246, 257, 260, 261, 262, 267, 269, 270, 271, 273, 281, 282, 284, 286,
        288, 299, 306, 311, 314, 319, 321, 322, 324, 326, 329, 331, 333, 336, 338, 340,
        342, 348, 349, 353, 354, 355, 356, 357, 358, 366, 367, 372, 379, 387, 388, 389,
        391, 392, 399, 402, 404, 406, 407, 414, 417, 419, 422, 423, 425, 434, 437, 438, 439
    };
    for (size_t i = 0; i < sizeof(sp_ids) / sizeof(sp_ids[0]); i++) TOK_IS_SPACE_WORD[sp_ids[i]] = 1;
}

/* ---------- Pure-Tsetlin Story-Coherence & Anti-Degeneration Veto Critic (StoryVetoTM) ---------- */

#define SV_BITS 32
#define SV_CLS  32 /* 16 ALLOW + 16 HARD VETO (2,048 B = 2.0 KiB!) */
#define FUT_H   8

typedef struct {
    int8_t   ta_pos[SV_CLS][SV_BITS];
    int8_t   ta_neg[SV_CLS][SV_BITS];
    uint32_t inc_pos[SV_CLS];
    uint32_t inc_neg[SV_CLS];
} StoryVetoTM;

static void sv_init(StoryVetoTM *sv, uint64_t *rng) {
    memset(sv, 0, sizeof(*sv));
    for (int c = 0; c < SV_CLS; c++) {
        for (int f = 0; f < SV_BITS; f++) {
            sv->ta_pos[c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
            sv->ta_neg[c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
        }
    }
}

static uint32_t sv_encode(
    const uint16_t *hist,
    int hlen,
    const uint16_t fut[FUT_H],
    const uint64_t fut_nll[FUT_H],
    int gen_so_far
) {
    uint32_t phi = 0U;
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
        int ci = keep_h + i;
        if (tk == 0U) has_unk = 1;
        if (tk == 2U && (gen_so_far + i) < 28) prem_eos = 1;
        if (ci > 0 && comb[ci] == comb[ci - 1]) adj_rep = 1;
        if (ci > 0 && TOK_IS_PUNCT[comb[ci]] && TOK_IS_PUNCT[comb[ci - 1]]) dbl_punct = 1;
        if (TOK_IS_PUNCT[tk]) punct_cnt++;
        if (TOK_IS_SENT_END[tk]) sent_end = 1;
        if (TOK_IS_SPACE_WORD[tk]) space_cnt++;
        if (TOK_IS_CONTENT[tk]) cont_cnt++;

        /* Local burst repeat within last 4 tokens */
        for (int b = 1; b <= 4 && ci - b >= 0; b++) {
            if (comb[ci - b] == tk && tk != 9U && tk != 5U && tk != 11U) { burst_rep++; break; }
        }

        /* Distinct count in fut */
        int seen = 0;
        for (int u = 0; u < n_uniq; u++) if (uniq[u] == tk) { seen = 1; break; }
        if (!seen) uniq[n_uniq++] = tk;

        /* N-gram repetition against recent 64-token history + earlier in fut */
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
        if (nl >= ((1ULL << 32) + (1ULL << 30))) all_low_nll = 0; /* 1.25 bits */
    }

    /* Quote balance check */
    int q_before = 0, q_fut = 0;
    for (int i = 0; i < keep_h; i++) if (TOK_IS_QUOTE[comb[i]]) q_before++;
    for (int i = 0; i < FUT_H; i++)  if (TOK_IS_QUOTE[fut[i]]) q_fut++;
    int quote_unbal_worse = (((q_before & 1) == 0) && (((q_before + q_fut) & 1) == 1) && q_fut >= 1) ? 1 : 0;

    /* Prompt content & entity grounding */
    int reuses_cont = 0, reuses_ent = 0;
    for (int i = 0; i < FUT_H; i++) {
        uint16_t tk = fut[i];
        if (!TOK_IS_CONTENT[tk] && !TOK_IS_ENTITY[tk]) continue;
        for (int j = 0; j < keep_h; j++) {
            if (comb[j] == tk) {
                if (TOK_IS_CONTENT[tk]) reuses_cont = 1;
                if (TOK_IS_ENTITY[tk])  reuses_ent = 1;
                break;
            }
        }
    }

    /* Sentence boundary capitalization hygiene */
    int clean_after_end = 0, broken_after_end = 0;
    for (int i = 0; i < FUT_H; i++) {
        int ci = keep_h + i;
        if (ci > 0 && TOK_IS_SENT_END[comb[ci - 1]]) {
            if (TOK_IS_CAP_START[comb[ci]] || comb[ci] == 2U) clean_after_end = 1;
            else                                               broken_after_end = 1;
        }
    }

    /* Pure-integer Q32 NLL thermometer thresholds (1 bit = 2^32 = 4294967296ULL) */
    uint64_t mean_nll = nll_sum / (uint64_t)FUT_H;
    const uint64_t B1 = (1ULL << 32);

    if (has_unk)                              phi |= (1U << 0);
    if (adj_rep)                              phi |= (1U << 1);
    if (g2_rep)                               phi |= (1U << 2);
    if (g3_rep)                               phi |= (1U << 3);
    if (g4_rep)                               phi |= (1U << 4);
    if (n_uniq < 5)                           phi |= (1U << 5);
    if (n_uniq < 6)                           phi |= (1U << 6);
    if (n_uniq >= 7)                          phi |= (1U << 7);
    if (dbl_punct)                            phi |= (1U << 8);
    if (prem_eos)                             phi |= (1U << 9);
    if (quote_unbal_worse)                    phi |= (1U << 10);
    if (mean_nll < (B1 + (B1 >> 1)))          phi |= (1U << 11); /* < 1.5 bits */
    if (mean_nll < (2ULL * B1 + (B1 >> 2)))   phi |= (1U << 12); /* < 2.25 bits */
    if (mean_nll < (3ULL * B1))               phi |= (1U << 13); /* < 3.0 bits */
    if (mean_nll > (3ULL * B1 + (B1 >> 1)))   phi |= (1U << 14); /* > 3.5 bits */
    if (mean_nll > (4ULL * B1 + (B1 >> 1)))   phi |= (1U << 15); /* > 4.5 bits */
    if (mean_nll > (6ULL * B1))               phi |= (1U << 16); /* > 6.0 bits */
    if (nll_max  > (7ULL * B1 + (B1 >> 1)))   phi |= (1U << 17); /* max > 7.5 bits */
    if (nll_max  > (10ULL * B1))              phi |= (1U << 18); /* max > 10.0 bits */
    if (all_low_nll)                          phi |= (1U << 19);
    if (cont_cnt >= 1)                        phi |= (1U << 20);
    if (cont_cnt >= 2)                        phi |= (1U << 21);
    if (reuses_cont)                          phi |= (1U << 22);
    if (reuses_ent)                           phi |= (1U << 23);
    if (space_cnt == 0)                       phi |= (1U << 24);
    if (punct_cnt >= 4)                       phi |= (1U << 25);
    if (sent_end)                             phi |= (1U << 26);
    if (clean_after_end)                      phi |= (1U << 27);
    if (broken_after_end)                     phi |= (1U << 28);
    if (spike_cnt >= 2)                       phi |= (1U << 29);
    if (burst_rep >= 3)                       phi |= (1U << 30);
    if (tot > 0 && space_cnt >= 4)            phi |= (1U << 31);
    return phi;
}

static inline int sv_eval(const StoryVetoTM *sv, uint32_t phi, uint8_t fired[SV_CLS]) {
    int half = SV_CLS >> 1;
    int vote = 0;
    for (int c = 0; c < SV_CLS; c++) {
        int hit = ((((~phi) & sv->inc_pos[c]) | (phi & sv->inc_neg[c])) == 0U);
        if (fired) fired[c] = (uint8_t)hit;
        if (hit) vote += (c < half) ? 1 : -1;
    }
    return vote;
}

static void sv_update(StoryVetoTM *sv, uint32_t phi, int y_valid, uint64_t *rng) {
    uint8_t fired[SV_CLS];
    int vote = sv_eval(sv, phi, fired);
    int T = 5;
    int vc = (vote > T) ? T : ((vote < -T) ? -T : vote);
    int num = y_valid ? (T - vc) : (T + vc);
    if (num <= 0) return;
    int half = SV_CLS >> 1;
    for (int c = 0; c < SV_CLS; c++) {
        if ((int)(xorshift64star(rng) % (uint64_t)(2 * T)) >= num) continue;
        int is_p = (c < half);
        int do_t1 = (y_valid && is_p) || (!y_valid && !is_p);
        int8_t *tp = sv->ta_pos[c];
        int8_t *tn = sv->ta_neg[c];
        uint32_t ip = sv->inc_pos[c];
        uint32_t in = sv->inc_neg[c];
        if (do_t1) {
            if (fired[c]) {
                for (int f = 0; f < SV_BITS; f++) {
                    uint32_t b = (phi >> f) & 1U;
                    uint64_t r = xorshift64star(rng);
                    if (b) {
                        if ((r & 3ULL) == 0ULL && tp[f] < 127) { tp[f]++; if (tp[f] == 0) ip |= (1U << f); }
                        if (tn[f] > -127) { tn[f]--; if (tn[f] == -1) in &= ~(1U << f); }
                    } else {
                        if (tn[f] >= 0 && (r & 3ULL) == 0ULL && tn[f] < 127) tn[f]++;
                        if (tp[f] > -127) { tp[f]--; if (tp[f] == -1) ip &= ~(1U << f); }
                    }
                }
            } else {
                for (int f = 0; f < SV_BITS; f++) {
                    uint64_t r = xorshift64star(rng);
                    if ((r & 7ULL) == 0ULL && tp[f] > -127) { tp[f]--; if (tp[f] == -1) ip &= ~(1U << f); }
                    if (((r >> 8) & 7ULL) == 0ULL && tn[f] > -127) { tn[f]--; if (tn[f] == -1) in &= ~(1U << f); }
                }
            }
        } else if (fired[c]) {
            for (int f = 0; f < SV_BITS; f++) {
                uint32_t b = (phi >> f) & 1U;
                if (!b) { if (tp[f] < 0) { tp[f]++; if (tp[f] == 0) ip |= (1U << f); } }
                else    { if (tn[f] < 0) { tn[f]++; if (tn[f] == 0) in |= (1U << f); } }
            }
        }
        sv->inc_pos[c] = ip;
        sv->inc_neg[c] = in;
    }
}

static void sv_decompile(const StoryVetoTM *sv) {
    static const char *FN[SV_BITS] = {
        "HasUNK", "AdjRepeat", "Repeat2Gram", "Repeat3Gram",
        "Repeat4Gram", "Uniq<5", "Uniq<6", "Uniq>=7",
        "DoublePunct", "PrematureEOS", "QuoteUnbal", "NLL<1.5b",
        "NLL<2.25b", "NLL<3.0b", "NLL>3.5b", "NLL>4.5b",
        "NLL>6.0b", "MaxNLL>7.5b", "MaxNLL>10b", "AllLowNLL",
        "Content>=1", "Content>=2", "ReuseContent", "ReuseEntity",
        "NoSpaceWord", "Punct>=4", "HasSentEnd", "CleanCapAfterEnd",
        "BrokenAfterEnd", "Spikes>=2", "BurstRep>=3", "SpaceWords>=4"
    };
    int half = SV_CLS >> 1;
    printf("--- DECOMPILED STORY-VETO CRITIC LAWS (2.0 KiB, 0 FP, int8 TA STATES) ---\n");
    uint32_t seen_p[SV_CLS], seen_n[SV_CLS];
    int seen_pol[SV_CLS], nseen = 0;
    for (int c = 0; c < SV_CLS; c++) {
        uint32_t ip = sv->inc_pos[c], in = sv->inc_neg[c];
        if ((ip | in) == 0U) continue;
        int pol = (c < half) ? 1 : 0;
        int dup = 0;
        for (int k = 0; k < nseen; k++) if (seen_p[k] == ip && seen_n[k] == in && seen_pol[k] == pol) { dup = 1; break; }
        if (dup) continue;
        seen_p[nseen] = ip; seen_n[nseen] = in; seen_pol[nseen] = pol; nseen++;
        int cnt = 0;
        for (int c2 = 0; c2 < SV_CLS; c2++) if (sv->inc_pos[c2] == ip && sv->inc_neg[c2] == in && ((c2 < half) == pol)) cnt++;
        printf("  [%dx %s] :- ", cnt, pol ? "ALLOW" : "VETO ");
        int first = 1;
        for (int f = 0; f < SV_BITS; f++) {
            int pos = (int)((ip >> f) & 1U), neg = (int)((in >> f) & 1U);
            if (!pos && !neg) continue;
            if (!first) printf(" AND ");
            first = 0;
            if (neg) printf("NOT ");
            printf("%s", FN[f]);
        }
        printf("\n");
    }
}

/* ---------- Asymmetric Unbribable Hard-Veto Tsetlin Machine (HardVetoTM, 1.0 KiB!) ----------
 * Unlike additive majority-vote TMs (where high fluency ALLOW clauses can bribe and override
 * VETO clauses during search), HardVetoTM has ONLY violation-detector clauses (HV_CLS = 16).
 *   - Real human English (y_valid==1): ANY firing VETO clause immediately gets Type II sharpening!
 *   - Corrupt/looping future (y_valid==0): VETO clauses get Type I until >= 3 detectors catch it!
 *   - Inference: v_cnt >= 2 => NON-NEGOTIABLE HARD VETO (cannot be outvoted by low NLL!).
 */
#define HV_CLS 24 /* 24 pure VETO-only clauses x 32 bits x 2 = 1,536 B (1.5 KiB)! */

typedef struct {
    int8_t   ta_pos[HV_CLS][SV_BITS];
    int8_t   ta_neg[HV_CLS][SV_BITS];
    uint32_t inc_pos[HV_CLS];
    uint32_t inc_neg[HV_CLS];
} HardVetoTM;

static void hv_init(HardVetoTM *hv, uint64_t *rng) {
    memset(hv, 0, sizeof(*hv));
    for (int c = 0; c < HV_CLS; c++) {
        for (int f = 0; f < SV_BITS; f++) {
            hv->ta_pos[c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
            hv->ta_neg[c][f] = (int8_t)(-1 - (int)(xorshift64star(rng) & 1ULL));
        }
    }
}

static inline int hv_eval(const HardVetoTM *hv, uint32_t phi, uint8_t fired[HV_CLS]) {
    int v_cnt = 0;
    for (int c = 0; c < HV_CLS; c++) {
        uint32_t ip = hv->inc_pos[c], in = hv->inc_neg[c];
        /* Empty clause (0 literals) never vetoes */
        int hit = ((ip | in) != 0U) && ((((~phi) & ip) | (phi & in)) == 0U);
        if (fired) fired[c] = (uint8_t)hit;
        v_cnt += hit;
    }
    return v_cnt;
}

static void hv_update(HardVetoTM *hv, uint32_t phi, int y_valid, uint64_t *rng) {
    uint8_t fired[HV_CLS];
    int v_cnt = hv_eval(hv, phi, fired);
    if (y_valid) {
        /* Real human English: ANY firing VETO clause is a false alarm -> sharpen immediately via Type II! */
        for (int c = 0; c < HV_CLS; c++) {
            if (!fired[c]) continue;
            int8_t *tp = hv->ta_pos[c];
            int8_t *tn = hv->ta_neg[c];
            uint32_t ip = hv->inc_pos[c];
            uint32_t in = hv->inc_neg[c];
            for (int f = 0; f < SV_BITS; f++) {
                uint32_t b = (phi >> f) & 1U;
                if (!b) { if (tp[f] < 0) { tp[f]++; if (tp[f] == 0) ip |= (1U << f); } }
                else    { if (tn[f] < 0) { tn[f]++; if (tn[f] == 0) in |= (1U << f); } }
            }
            hv->inc_pos[c] = ip;
            hv->inc_neg[c] = in;
        }
        return;
    }
    /* Violation (y_valid==0): recruit/reinforce VETO detectors until consensus T_v = 4 catches it! */
    int T_v = 4;
    if (v_cnt >= T_v) return;
    int num = T_v - v_cnt;
    for (int c = 0; c < HV_CLS; c++) {
        if ((int)(xorshift64star(rng) % (uint64_t)T_v) >= num) continue;
        int8_t *tp = hv->ta_pos[c];
        int8_t *tn = hv->ta_neg[c];
        uint32_t ip = hv->inc_pos[c];
        uint32_t in = hv->inc_neg[c];
        int is_empty = ((ip | in) == 0U);
        if (fired[c] || is_empty) {
            /* Type Ia: memorize persistent positive violation indicators, forget absent bits */
            for (int f = 0; f < SV_BITS; f++) {
                uint32_t b = (phi >> f) & 1U;
                uint64_t r = xorshift64star(rng);
                if (b) {
                    if ((r & 3ULL) == 0ULL && tp[f] < 127) { tp[f]++; if (tp[f] == 0) ip |= (1U << f); }
                    if (tn[f] > -127) { tn[f]--; if (tn[f] == -1) in &= ~(1U << f); }
                } else {
                    if (tn[f] >= 0 && (r & 3ULL) == 0ULL && tn[f] < 127) tn[f]++;
                    if (tp[f] > -127) { tp[f]--; if (tp[f] == -1) ip &= ~(1U << f); }
                }
            }
        } else {
            /* Type Ib: gentle relaxation of unfired detectors */
            for (int f = 0; f < SV_BITS; f++) {
                uint64_t r = xorshift64star(rng);
                if ((r & 7ULL) == 0ULL && tp[f] > -127) { tp[f]--; if (tp[f] == -1) ip &= ~(1U << f); }
                if (((r >> 8) & 7ULL) == 0ULL && tn[f] > -127) { tn[f]--; if (tn[f] == -1) in &= ~(1U << f); }
            }
        }
        hv->inc_pos[c] = ip;
        hv->inc_neg[c] = in;
    }
}

static void hv_decompile(const HardVetoTM *hv) {
    static const char *FN[SV_BITS] = {
        "HasUNK", "AdjRepeat", "Repeat2Gram", "Repeat3Gram",
        "Repeat4Gram", "Uniq<5", "Uniq<6", "Uniq>=7",
        "DoublePunct", "PrematureEOS", "QuoteUnbal", "NLL<1.5b",
        "NLL<2.25b", "NLL<3.0b", "NLL>3.5b", "NLL>4.5b",
        "NLL>6.0b", "MaxNLL>7.5b", "MaxNLL>10b", "AllLowNLL",
        "Content>=1", "Content>=2", "ReuseContent", "ReuseEntity",
        "NoSpaceWord", "Punct>=4", "HasSentEnd", "CleanCapAfterEnd",
        "BrokenAfterEnd", "Spikes>=2", "BurstRep>=3", "SpaceWords>=4"
    };
    printf("--- DECOMPILED ASYMMETRIC HARD-VETO LAWS (1.0 KiB, ZERO-OVERRIDE, 0 FP) ---\n");
    uint32_t seen_p[HV_CLS], seen_n[HV_CLS];
    int nseen = 0;
    for (int c = 0; c < HV_CLS; c++) {
        uint32_t ip = hv->inc_pos[c], in = hv->inc_neg[c];
        if ((ip | in) == 0U) continue;
        int dup = 0;
        for (int k = 0; k < nseen; k++) if (seen_p[k] == ip && seen_n[k] == in) { dup = 1; break; }
        if (dup) continue;
        seen_p[nseen] = ip; seen_n[nseen] = in; nseen++;
        int cnt = 0;
        for (int c2 = 0; c2 < HV_CLS; c2++) if (hv->inc_pos[c2] == ip && hv->inc_neg[c2] == in) cnt++;
        printf("  [%dx HARD_VETO] :- ", cnt);
        int first = 1;
        for (int f = 0; f < SV_BITS; f++) {
            int pos = (int)((ip >> f) & 1U), neg = (int)((in >> f) & 1U);
            if (!pos && !neg) continue;
            if (!first) printf(" AND ");
            first = 0;
            if (neg) printf("NOT ");
            printf("%s", FN[f]);
        }
        printf("\n");
    }
}

/* Score an arbitrary 8-token candidate future starting from saved ctx using exact HD-TM v8 NLL */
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

/* ---------- Train & Verify StoryVetoTM on Real TinyStories Windows ---------- */

typedef struct {
    uint32_t phi;
    uint8_t  y_valid;
    uint8_t  neg_kind; /* 0=real, 1=loop, 2=stutter, 3=splice, 4=punct/broken */
} VetoSample;

static int build_veto_dataset(
    HDModel *m,
    const SemFreqTree *tr,
    const Config *cfg,
    const uint16_t *sig_lut,
    const uint16_t *stream,
    size_t n_stream,
    int max_pairs,
    VetoSample *out_samps,
    uint64_t *rng
) {
    /* Locate clean story spans separated by eos_id==2 */
    int n_out = 0;
    size_t pos = 0;
    CtxSnap snap;
    StepState ss;
    int stories_used = 0;

    while (pos + 48 < n_stream && n_out + 2 <= max_pairs * 2) {
        size_t s_start = pos;
        while (pos < n_stream && stream[pos] != 2U) pos++;
        size_t s_end = pos;
        if (pos < n_stream) pos++; /* skip eos */
        if (s_end - s_start < 44) continue;
        stories_used++;

        /* Feed first 24..32 tokens of story to build real HD-TM v8 context */
        size_t p_len = 24 + (size_t)(xorshift64star(rng) % 12ULL);
        if (s_start + p_len + FUT_H >= s_end) p_len = 24;

        model_reset_ctx(m, cfg);
        advance_ctx(m, stream[s_start], cfg);
        for (size_t i = 1; i < p_len; i++) {
            v8_compute_step(m, tr, cfg, sig_lut, &ss);
            v8_commit_tok(m, &ss, stream[s_start + i], cfg);
        }
        ctx_save(m, &snap);

        /* 1. Positive sample: TRUE human-written 8-token TinyStories continuation */
        uint16_t pos_fut[FUT_H];
        uint64_t pos_nll[FUT_H];
        for (int h = 0; h < FUT_H; h++) pos_fut[h] = stream[s_start + p_len + (size_t)h];
        score_window_v8(m, tr, cfg, sig_lut, &snap, pos_fut, pos_nll);
        out_samps[n_out].phi = sv_encode(&stream[s_start], (int)p_len, pos_fut, pos_nll, 16);
        out_samps[n_out].y_valid = 1;
        out_samps[n_out].neg_kind = 0;
        n_out++;

        /* 2. Negative sample: balanced 4 real failure modes! */
        uint16_t neg_fut[FUT_H];
        uint64_t neg_nll[FUT_H];
        int nk = 1 + (int)((uint64_t)stories_used % 4ULL);
        if (nk == 1) {
            /* ON-POLICY SELF-PLAY NEGATIVE (DAgger for Tsetlin Critics!):
             * Run HD-TM v8 greedily for 28 tokens on the training prompt so the critic sees
             * the model's REAL ultra-low-NLL (0.7-1.2 bits/tok) self-generated attractor loops! */
            ctx_load(m, &snap);
            uint16_t hbuf[96];
            uint64_t gnll[32];
            int hl = (p_len > 60) ? 60 : (int)p_len;
            for (int i = 0; i < hl; i++) hbuf[i] = stream[s_start + p_len - (size_t)hl + (size_t)i];
            for (int st = 0; st < 28; st++) {
                v8_compute_step(m, tr, cfg, sig_lut, &ss);
                uint16_t kt[16]; uint64_t kn[16];
                int nk_t = v8_topk_tree(&ss, m, tr, cfg, sig_lut, 4, kt, kn);
                uint16_t tk = nk_t ? kt[0] : 9U;
                gnll[st] = nk_t ? kn[0] : (9ULL << 32);
                v8_commit_tok(m, &ss, tk, cfg);
                hbuf[hl + st] = tk;
            }
            /* Extract the late 8-token greedy window (steps 20..27) where greedy has locked into its real loop */
            uint32_t phi_loop = sv_encode(hbuf, hl + 20, &hbuf[hl + 20], &gnll[20], 20);
            /* If this rare story didn't loop greedily yet, synthesize an exact low-NLL phrase repeat fallback */
            if (!(phi_loop & (1U << 3)) && !(phi_loop & (1U << 4))) {
                for (int h = 0; h < FUT_H; h++) {
                    neg_fut[h] = hbuf[hl + 12 + h];
                    neg_nll[h] = gnll[12 + h];
                }
                phi_loop = sv_encode(hbuf, hl + 20, neg_fut, neg_nll, 20);
            }
            out_samps[n_out].phi = phi_loop;
            out_samps[n_out].y_valid = 0;
            out_samps[n_out].neg_kind = 1;
            n_out++;
            continue;
        } else if (nk == 2) {
            /* Stutter / low-diversity collapse */
            uint16_t a = stream[s_start + p_len - 1];
            uint16_t b = stream[s_start + p_len - 2];
            for (int h = 0; h < FUT_H; h++) neg_fut[h] = (h & 1) ? a : b;
        } else if (nk == 3) {
            /* Cross-story incoherent splice from distant story in same split */
            size_t off = (s_start + 5000 + (size_t)(xorshift64star(rng) % (n_stream - 6000))) % (n_stream - FUT_H - 1);
            for (int h = 0; h < FUT_H; h++) neg_fut[h] = stream[off + (size_t)h];
        } else {
            /* Punctuation / <unk> / premature EOS / broken capitalization degeneration */
            for (int h = 0; h < FUT_H; h++) neg_fut[h] = pos_fut[h];
            int sub = (int)(xorshift64star(rng) % 3ULL);
            if (sub == 0) { neg_fut[2] = 455U; neg_fut[3] = 455U; neg_fut[4] = 462U; }
            else if (sub == 1) { neg_fut[1] = 455U; neg_fut[2] = 440U; neg_fut[3] = 441U; neg_fut[4] = 0U; }
            else { neg_fut[3] = 2U; neg_fut[4] = 2U; }
        }
        score_window_v8(m, tr, cfg, sig_lut, &snap, neg_fut, neg_nll);
        out_samps[n_out].phi = sv_encode(&stream[s_start], (int)p_len, neg_fut, neg_nll, 8);
        out_samps[n_out].y_valid = 0;
        out_samps[n_out].neg_kind = (uint8_t)nk;
        n_out++;
    }
    return n_out;
}

/* ---------- Generation & Microsecond Horizontal Rollout Lookahead Search ---------- */

#define GEN_LEN     48
#define PROMPT_LEN  24

typedef struct {
    uint16_t toks[GEN_LEN];
    uint64_t nll_q32_sum;
    uint64_t lat_ns;
    int      len;
    int      hit_target;
    int      rep3_cnt;
    int      rep4_cnt;
    int      dist2_num, dist2_den;
    int      dist3_num, dist3_den;
    int      veto_pass_chunks, veto_tot_chunks;
    int      kept_prompt_ent;
} GenMetrics;

static void compute_gen_metrics(
    const uint16_t *prompt,
    int plen,
    const uint16_t *gen,
    int glen,
    const uint64_t *gen_nll,
    const HardVetoTM *hv,
    uint16_t target_tok,
    uint64_t lat_ns,
    GenMetrics *gm
) {
    memset(gm, 0, sizeof(*gm));
    gm->len = glen;
    gm->lat_ns = lat_ns;
    for (int i = 0; i < glen; i++) {
        gm->toks[i] = gen[i];
        gm->nll_q32_sum += gen_nll[i];
        if (target_tok > 0 && gen[i] == target_tok) gm->hit_target = 1;
    }

    /* Full story buffer for exact repetition & diversity measurements */
    uint16_t full[PROMPT_LEN + GEN_LEN];
    for (int i = 0; i < plen; i++) full[i] = prompt[i];
    for (int i = 0; i < glen; i++) full[plen + i] = gen[i];

    /* 3-gram & 4-gram repetition counts inside generated continuation (checked against prompt + earlier gen) */
    for (int i = 0; i < glen; i++) {
        int ci = plen + i;
        if (ci >= 2) {
            for (int j = 0; j + 2 < ci; j++) {
                if (full[j] == full[ci - 2] && full[j + 1] == full[ci - 1] && full[j + 2] == full[ci]) {
                    gm->rep3_cnt++;
                    break;
                }
            }
        }
        if (ci >= 3) {
            for (int j = 0; j + 3 < ci; j++) {
                if (full[j] == full[ci - 3] && full[j + 1] == full[ci - 2] &&
                    full[j + 2] == full[ci - 1] && full[j + 3] == full[ci]) {
                    gm->rep4_cnt++;
                    break;
                }
            }
        }
    }

    /* Distinct-2 & Distinct-3 within generated continuation */
    for (int i = 0; i + 1 < glen; i++) {
        gm->dist2_den++;
        int dup = 0;
        for (int j = 0; j < i; j++) if (gen[j] == gen[i] && gen[j + 1] == gen[i + 1]) { dup = 1; break; }
        if (!dup) gm->dist2_num++;
    }
    for (int i = 0; i + 2 < glen; i++) {
        gm->dist3_den++;
        int dup = 0;
        for (int j = 0; j < i; j++) if (gen[j] == gen[i] && gen[j + 1] == gen[i + 1] && gen[j + 2] == gen[i + 2]) { dup = 1; break; }
        if (!dup) gm->dist3_num++;
    }

    /* Unbribable HardVetoTM pass rate across non-overlapping 8-token chunks */
    for (int c = 0; c + FUT_H <= glen; c += FUT_H) {
        uint32_t phi = sv_encode(full, plen + c, &gen[c], &gen_nll[c], c);
        gm->veto_tot_chunks++;
        if (hv_eval(hv, phi, NULL) < 2) gm->veto_pass_chunks++;
    }

    /* Check if any named entity / protagonist from prompt is kept alive in continuation */
    for (int i = 0; i < plen; i++) {
        if (!TOK_IS_ENTITY[prompt[i]]) continue;
        for (int j = 0; j < glen; j++) {
            if (gen[j] == prompt[i]) { gm->kept_prompt_ent = 1; break; }
        }
        if (gm->kept_prompt_ent) break;
    }
}

/*
 * Generate 48 real English BPE-512 tokens under mode:
 *   mode 0: Greedy (M=1, exact argmax leaf via beam W=8)
 *   mode 1: Stochastic Tree Sample (M=1, T=0.80 -> sharp=5/4)
 *   mode 2: 1-Step Local Veto Filter (M=1, top-8 immediate candidates, zero multi-token lookahead)
 *   mode 3: Alien Horizontal Rollout + Additive Soft-Vote TM (demonstrates Goodhart bribery under search!)
 *   mode 4: Alien Horizontal Rollout + Asymmetric Unbribable HardVetoTM (1.0 KiB, zero fluency override!)
 *           If target_tok > 0: Zero-Fine-Tuning Hard Constrained Narrative Steering!
 */
static void generate_story(
    HDModel *m,
    const SemFreqTree *tr,
    const Config *cfg,
    const uint16_t *sig_lut,
    const StoryVetoTM *sv,
    const HardVetoTM *hv,
    const uint16_t *prompt,
    int plen,
    int mode,
    int M_rollouts,
    uint16_t target_tok,
    uint64_t *rng,
    GenMetrics *out_gm
) {
    uint16_t hist[PROMPT_LEN + GEN_LEN];
    uint16_t gen[GEN_LEN];
    uint64_t gen_nll[GEN_LEN];
    for (int i = 0; i < plen; i++) hist[i] = prompt[i];
    int hlen = plen;
    int glen = 0;
    int target_hit = 0;

    /* Prime HD-TM v8 context on prompt (excluded from generation latency!) */
    StepState ss;
    model_reset_ctx(m, cfg);
    advance_ctx(m, prompt[0], cfg);
    for (int i = 1; i < plen; i++) {
        v8_compute_step(m, tr, cfg, sig_lut, &ss);
        v8_commit_tok(m, &ss, prompt[i], cfg);
    }

    static CtxSnap base_snap;
    uint64_t t0 = now_ns();

    if (mode == 0 || mode == 1 || mode == 2) {
        /* 1-Pass Decoders (M=1, zero multi-token lookahead) */
        for (int step = 0; step < GEN_LEN; step++) {
            v8_compute_step(m, tr, cfg, sig_lut, &ss);
            uint16_t tok = 9U;
            uint64_t nll = 0ULL;
            if (mode == 0) {
                uint16_t kt[16]; uint64_t kn[16];
                int nk = v8_topk_tree(&ss, m, tr, cfg, sig_lut, 8, kt, kn);
                tok = (nk > 0) ? kt[0] : 9U;
                nll = (nk > 0) ? kn[0] : (9ULL << 32);
            } else if (mode == 1) {
                tok = v8_sample_tree(&ss, m, tr, cfg, sig_lut, 5, 4, rng, &nll);
            } else {
                /* 1-step top-8 filter: reject immediate adj repeat, 3-gram repeat, or premature EOS */
                uint16_t kt[16]; uint64_t kn[16];
                int nk = v8_topk_tree(&ss, m, tr, cfg, sig_lut, 8, kt, kn);
                int pick = 0;
                for (int i = 0; i < nk; i++) {
                    uint16_t c = kt[i];
                    int bad = 0;
                    if (c == 2U && step < 28) bad = 1;
                    if (hlen > 0 && hist[hlen - 1] == c) bad = 1;
                    if (hlen >= 2) {
                        for (int j = 0; j + 2 < hlen; j++) {
                            if (hist[j] == hist[hlen - 2] && hist[j + 1] == hist[hlen - 1] && hist[j + 2] == c) { bad = 1; break; }
                        }
                    }
                    if (!bad) { pick = i; break; }
                }
                tok = (nk > 0) ? kt[pick] : 9U;
                nll = (nk > 0) ? kn[pick] : (9ULL << 32);
            }
            v8_commit_tok(m, &ss, tok, cfg);
            gen[glen] = tok;
            gen_nll[glen] = nll;
            hist[hlen++] = tok;
            glen++;
        }
    } else {
        /* Mode 3 (SoftVoteTM) or Mode 4 (Unbribable HardVetoTM): Horizontal Rollout Lookahead (0 FP!) */
        const int commit_k = 2; /* Receding-horizon MPC: simulate H=8 futures, commit best 2 tokens! */
        while (glen < GEN_LEN) {
            ctx_save(m, &base_snap);
            v8_compute_step(m, tr, cfg, sig_lut, &ss);
            uint16_t root_toks[16];
            uint64_t root_nlls[16];
            int n_root = v8_topk_tree(&ss, m, tr, cfg, sig_lut, 12, root_toks, root_nlls);

            uint16_t best_fut[FUT_H];
            uint64_t best_nll[FUT_H];
            int64_t  best_obj = -9000000000000000000LL;
            int      have_best = 0;

            for (int r = 0; r < M_rollouts; r++) {
                ctx_load(m, &base_snap);
                uint16_t fut[FUT_H];
                uint64_t fnll[FUT_H];
                int hit_in_fut = 0;
                uint64_t min_tgt_nll = (30ULL << 32);
                int need_tgt = (target_tok > 0 && !target_hit) ? 1 : 0;

                for (int h = 0; h < FUT_H; h++) {
                    StepState rs;
                    if (h == 0) {
                        rs = ss;
                        if (r < n_root) {
                            fut[0]  = root_toks[r];
                            fnll[0] = root_nlls[r];
                        } else if (need_tgt && r == n_root) {
                            fut[0]  = target_tok;
                            fnll[0] = v8_tok_nll_q32(&rs, m, tr, cfg, sig_lut, target_tok);
                        } else {
                            int snum = (r & 1) ? 5 : 4;
                            fut[0] = v8_sample_tree(&rs, m, tr, cfg, sig_lut, snum, 4, rng, &fnll[0]);
                        }
                    } else {
                        v8_compute_step(m, tr, cfg, sig_lut, &rs);
                        if (need_tgt && !hit_in_fut) {
                            uint64_t tn = v8_tok_nll_q32(&rs, m, tr, cfg, sig_lut, target_tok);
                            if (tn < min_tgt_nll) min_tgt_nll = tn;
                            if (tn < ((4ULL << 32) + (1ULL << 31)) && ((r + h) & 1) == 0) {
                                fut[h]  = target_tok;
                                fnll[h] = tn;
                                goto commit_step;
                            }
                        }
                        if (r == 0) {
                            uint16_t kt[16]; uint64_t kn[16];
                            int nk = v8_topk_tree(&rs, m, tr, cfg, sig_lut, 4, kt, kn);
                            fut[h]  = nk ? kt[0] : 9U;
                            fnll[h] = nk ? kn[0] : (9ULL << 32);
                        } else {
                            int snum = (r & 1) ? 5 : 4;
                            fut[h] = v8_sample_tree(&rs, m, tr, cfg, sig_lut, snum, 4, rng, &fnll[h]);
                        }
                    }
                commit_step:
                    if (need_tgt && fut[h] == target_tok) { hit_in_fut = 1; min_tgt_nll = fnll[h]; }
                    v8_commit_tok(m, &rs, fut[h], cfg);
                }

                /* Evaluate Learned Tsetlin Critic on complete 8-token simulated English future! */
                uint32_t phi = sv_encode(hist, hlen, fut, fnll, glen);
                int64_t nll_kb = 0;
                for (int h = 0; h < FUT_H; h++) nll_kb += (int64_t)(fnll[h] >> 22);

                int pass_gate = 0;
                int64_t obj = 0;
                if (mode == 3) {
                    /* Additive Majority-Vote TM (susceptible to fluency bribery under search!) */
                    int sv_vote = sv_eval(sv, phi, NULL);
                    pass_gate = (sv_vote >= 1) ? 1 : 0;
                    obj = (pass_gate ? 1000000LL : -1000000LL) - nll_kb + (int64_t)sv_vote * 250LL;
                } else {
                    /* Asymmetric Unbribable HardVetoTM (1.0 KiB): ZERO positive clauses to bribe!
                     * Strict lexicographic ordering:
                     *   Tier 1: v_cnt == 0 (cleanest, 0 violation detectors fired!)
                     *   Tier 2: v_cnt == 1 (soft warning)
                     *   Tier 3: v_cnt >= 2 (HARD VETO — non-negotiable rejection!) */
                    int v_cnt = hv_eval(hv, phi, NULL);
                    pass_gate = (v_cnt < 2) ? 1 : 0;
                    obj = -(int64_t)v_cnt * 1000000LL - nll_kb;
                }
                if (phi & (1U << 23)) obj += 800LL; /* mild entity-grounding tie-breaker */

                if (need_tgt) {
                    int64_t tgt_kb = (int64_t)(min_tgt_nll >> 22);
                    if (hit_in_fut && pass_gate && tgt_kb < 7200LL) {
                        obj += 400000LL - (tgt_kb * 4LL);
                    } else if (pass_gate) {
                        obj -= tgt_kb * 3LL;
                    }
                }

                if (!have_best || obj > best_obj) {
                    best_obj = obj;
                    have_best = 1;
                    memcpy(best_fut, fut, sizeof(fut));
                    memcpy(best_nll, fnll, sizeof(fnll));
                }
            }

            /* Restore base context and commit receding-horizon tokens (commit_k = 2, or up to hit_target) */
            ctx_load(m, &base_snap);
            int to_commit = commit_k;
            if (glen + to_commit > GEN_LEN) to_commit = GEN_LEN - glen;
            if (target_tok > 0 && !target_hit) {
                for (int h = 0; h < 4 && glen + h < GEN_LEN; h++) {
                    if (best_fut[h] == target_tok) { to_commit = h + 1; break; }
                }
            }
            for (int c = 0; c < to_commit; c++) {
                v8_compute_step(m, tr, cfg, sig_lut, &ss);
                uint64_t true_nll = v8_tok_nll_q32(&ss, m, tr, cfg, sig_lut, best_fut[c]);
                v8_commit_tok(m, &ss, best_fut[c], cfg);
                gen[glen] = best_fut[c];
                gen_nll[glen] = true_nll;
                hist[hlen++] = best_fut[c];
                if (target_tok > 0 && best_fut[c] == target_tok) target_hit = 1;
                glen++;
            }
        }
    }

    uint64_t lat_ns = now_ns() - t0;
    compute_gen_metrics(prompt, plen, gen, glen, gen_nll, hv, target_tok, lat_ns, out_gm);
}

/* ---------- Main Pillar 3 Driver ---------- */

int main(int argc, char **argv) {
    const char *data_dir  = "../hd-tm/data";
    const char *ckpt_path = "../hd-tm/ckpt_v8_full_97_3_featonly_ep4.bin";
    uint64_t seed = 42ULL;
    int n_open = 50;
    int n_steer = 40;
    int skip_gate0 = 0;
    int print_toks = 1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--data-dir") == 0 && i + 1 < argc) data_dir = argv[++i];
        else if (strcmp(argv[i], "--ckpt") == 0 && i + 1 < argc) ckpt_path = argv[++i];
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--n-open") == 0 && i + 1 < argc) n_open = atoi(argv[++i]);
        else if (strcmp(argv[i], "--n-steer") == 0 && i + 1 < argc) n_steer = atoi(argv[++i]);
        else if (strcmp(argv[i], "--skip-gate0") == 0 && i + 1 < argc) skip_gate0 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--print-toks") == 0 && i + 1 < argc) print_toks = atoi(argv[++i]);
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }

    init_tables();
    init_bpe512_tables();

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
    uint16_t *train_toks = load_u16_tokens(tr_path, 600000, &n_train);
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
    printf("CTX_SNAP_BYTES=%zu\n", CTX_SNAP_BYTES);

    /* === GATE 0: Bit-Exact Checkpoint Verification (Val-100K LOSS_Q32 == 1454273956998537) === */
    if (!skip_gate0) {
        EvalResult ev = eval_stream(m, &tr, val_toks, n_val, &cfg, 1);
        uint64_t us_x100 = (ev.decode_ns / 10ULL) / (ev.pred_tokens ? ev.pred_tokens : 1ULL);
        printf("GATE0_VAL_LOSS_Q32=%llu GATE0_L1_LOSS_Q32=%llu GATE0_US_X100=%llu\n",
               (unsigned long long)ev.loss_q32,
               (unsigned long long)ev.l1_only_loss_q32,
               (unsigned long long)us_x100);
        if (ev.loss_q32 != 1454273956998537ULL || v8_hash != 0xbdd53236f9ff207dULL) {
            fprintf(stderr, "FATAL: Gate-0 bit-exact checkpoint verification failed!\n");
            return 2;
        }
        /* Also assert v8_compute_step + v8_tok_nll_q32 matches eval_stream bit-exact on first 2000 val tokens! */
        EvalResult ev2k = eval_stream(m, &tr, val_toks, 2000, &cfg, 1);
        model_reset_ctx(m, &cfg);
        advance_ctx(m, val_toks[0], &cfg);
        uint64_t step_loss = 0ULL;
        StepState ss;
        for (size_t t = 1; t < 2000; t++) {
            v8_compute_step(m, &tr, &cfg, sig_lut, &ss);
            step_loss += v8_tok_nll_q32(&ss, m, &tr, &cfg, sig_lut, val_toks[t]);
            v8_commit_tok(m, &ss, val_toks[t], &cfg);
        }
        printf("GATE0_STEP_MATCH=%d (EVAL2K=%llu STEP2K=%llu)\n",
               (step_loss == ev2k.loss_q32) ? 1 : 0,
               (unsigned long long)ev2k.loss_q32, (unsigned long long)step_loss);
        if (step_loss != ev2k.loss_q32) {
            fprintf(stderr, "FATAL: Step-by-step NLL mismatch vs eval_stream!\n");
            return 3;
        }
    }

    /* === GATE 1: Train & Evaluate Soft StoryVetoTM (2.0 KiB) + Asymmetric HardVetoTM (1.0 KiB) === */
    uint64_t rng = seed ? seed : 1ULL;
    StoryVetoTM sv;
    HardVetoTM  hv;
    sv_init(&sv, &rng);
    hv_init(&hv, &rng);

    static VetoSample tr_samps[4000];
    static VetoSample va_samps[600];
    uint64_t t_sv0 = now_ns();
    int n_tr = build_veto_dataset(m, &tr, &cfg, sig_lut, train_toks, n_train, 1500, tr_samps, &rng);
    int n_va = build_veto_dataset(m, &tr, &cfg, sig_lut, val_toks,   n_val,   250,  va_samps, &rng);

    for (int ep = 0; ep < 10; ep++) {
        for (int i = 0; i < n_tr; i++) {
            sv_update(&sv, tr_samps[i].phi, (int)tr_samps[i].y_valid, &rng);
            hv_update(&hv, tr_samps[i].phi, (int)tr_samps[i].y_valid, &rng);
        }
    }
    uint64_t sv_ms = (now_ns() - t_sv0) / 1000000ULL;

    uint64_t sv_hash = 14695981039346656037ULL;
    sv_hash = hash_bytes_fnv1a(sv_hash, (const uint8_t *)sv.ta_pos, sizeof(sv.ta_pos));
    sv_hash = hash_bytes_fnv1a(sv_hash, (const uint8_t *)sv.ta_neg, sizeof(sv.ta_neg));
    sv_hash = hash_bytes_fnv1a(sv_hash, (const uint8_t *)hv.ta_pos, sizeof(hv.ta_pos));
    sv_hash = hash_bytes_fnv1a(sv_hash, (const uint8_t *)hv.ta_neg, sizeof(hv.ta_neg));

    uint64_t tp = 0, tn = 0, fp = 0, fn = 0;
    uint64_t nk_det[5] = {0}, nk_tot[5] = {0};
    uint64_t h_tp = 0, h_tn = 0, h_fp = 0, h_fn = 0;
    uint64_t h_det[5] = {0};
    for (int i = 0; i < n_va; i++) {
        int pr_s = (sv_eval(&sv, va_samps[i].phi, NULL) >= 1) ? 1 : 0;
        int pr_h = (hv_eval(&hv, va_samps[i].phi, NULL) < 2) ? 1 : 0;
        int gt = (int)va_samps[i].y_valid;
        if (gt) {
            if (pr_s) tp++; else fn++;
            if (pr_h) h_tp++; else h_fn++;
        } else {
            nk_tot[va_samps[i].neg_kind]++;
            if (!pr_s) { tn++; nk_det[va_samps[i].neg_kind]++; } else fp++;
            if (!pr_h) { h_tn++; h_det[va_samps[i].neg_kind]++; } else h_fp++;
        }
    }
    uint64_t tpr = (tp + fn) ? ((tp * 10000ULL) / (tp + fn)) : 0ULL;
    uint64_t tnr = (tn + fp) ? ((tn * 10000ULL) / (tn + fp)) : 0ULL;
    uint64_t htpr = (h_tp + h_fn) ? ((h_tp * 10000ULL) / (h_tp + h_fn)) : 0ULL;
    uint64_t htnr = (h_tn + h_fp) ? ((h_tn * 10000ULL) / (h_tn + h_fp)) : 0ULL;
    printf("STORY_VETO_BYTES=%zu HARD_VETO_BYTES=%zu SV_TRAIN_MS=%llu SV_HASH=0x%016llx\n",
           (size_t)(SV_CLS * SV_BITS * 2), (size_t)(HV_CLS * SV_BITS * 2),
           (unsigned long long)sv_ms, (unsigned long long)sv_hash);
    printf("STORY_VETO_VAL N_TR=%d N_VA=%d BAL_BP=%llu TPR_BP=%llu TNR_BP=%llu | DET_LOOP_BP=%llu DET_STUT_BP=%llu DET_SPLICE_BP=%llu DET_PUNCT_BP=%llu\n",
           n_tr, n_va, (unsigned long long)((tpr + tnr) / 2ULL), (unsigned long long)tpr, (unsigned long long)tnr,
           (unsigned long long)(nk_tot[1] ? (nk_det[1] * 10000ULL / nk_tot[1]) : 0ULL),
           (unsigned long long)(nk_tot[2] ? (nk_det[2] * 10000ULL / nk_tot[2]) : 0ULL),
           (unsigned long long)(nk_tot[3] ? (nk_det[3] * 10000ULL / nk_tot[3]) : 0ULL),
           (unsigned long long)(nk_tot[4] ? (nk_det[4] * 10000ULL / nk_tot[4]) : 0ULL));
    printf("HARD_VETO_VAL N_TR=%d N_VA=%d BAL_BP=%llu TPR_BP=%llu TNR_BP=%llu | DET_LOOP_BP=%llu DET_STUT_BP=%llu DET_SPLICE_BP=%llu DET_PUNCT_BP=%llu\n",
           n_tr, n_va, (unsigned long long)((htpr + htnr) / 2ULL), (unsigned long long)htpr, (unsigned long long)htnr,
           (unsigned long long)(nk_tot[1] ? (h_det[1] * 10000ULL / nk_tot[1]) : 0ULL),
           (unsigned long long)(nk_tot[2] ? (h_det[2] * 10000ULL / nk_tot[2]) : 0ULL),
           (unsigned long long)(nk_tot[3] ? (h_det[3] * 10000ULL / nk_tot[3]) : 0ULL),
           (unsigned long long)(nk_tot[4] ? (h_det[4] * 10000ULL / nk_tot[4]) : 0ULL));
    sv_decompile(&sv);
    hv_decompile(&hv);

    /* Extract held-out real TinyStories prompts (len=24) from val_bpe512.u16 */
    uint16_t prompts[80][PROMPT_LEN];
    int n_prompts = 0;
    size_t vpos = 0;
    while (vpos + PROMPT_LEN + 20 < n_val && n_prompts < 80) {
        size_t s0 = vpos;
        while (vpos < n_val && val_toks[vpos] != 2U) vpos++;
        size_t s1 = vpos;
        if (vpos < n_val) vpos++;
        if (s1 - s0 < 60) continue;
        if (s0 == 0) continue;
        for (int i = 0; i < PROMPT_LEN; i++) prompts[n_prompts][i] = val_toks[s0 + (size_t)i];
        n_prompts++;
    }
    if (n_open  > n_prompts) n_open  = n_prompts;
    if (n_steer > n_prompts) n_steer = n_prompts;

    /* === BENCHMARK 3A: Open-Ended Story Continuation (48 tokens, 50 real Val stories!) === */
    const char *a_names[6] = {
        "Greedy(M=1)",
        "Sample_T08(M=1)",
        "StepVeto_Top8(M=1)",
        "Rollout_SoftVote(M=32,H=8)",
        "Rollout_HardVeto(M=16,H=8)",
        "Rollout_HardVeto(M=32,H=8)"
    };
    int a_modes[6] = {0, 1, 2, 3, 4, 4};
    int a_Ms[6]    = {1, 1, 1, 32, 16, 32};

    for (int ai = 0; ai < 6; ai++) {
        uint64_t arm_rng = seed ^ (0xA3A3A3A3ULL + (uint64_t)ai * 1315423911ULL);
        uint64_t nll_sum = 0ULL, lat_sum = 0ULL;
        uint64_t rep3_sum = 0ULL, rep4_sum = 0ULL, tok_sum = 0ULL;
        uint64_t d2_num = 0ULL, d2_den = 0ULL, d3_num = 0ULL, d3_den = 0ULL;
        uint64_t vp_sum = 0ULL, vt_sum = 0ULL, ent_keep = 0ULL, ent_elig = 0ULL;

        for (int pi = 0; pi < n_open; pi++) {
            GenMetrics gm;
            generate_story(m, &tr, &cfg, sig_lut, &sv, &hv, prompts[pi], PROMPT_LEN,
                           a_modes[ai], a_Ms[ai], 0U, &arm_rng, &gm);
            nll_sum  += gm.nll_q32_sum;
            lat_sum  += gm.lat_ns;
            rep3_sum += (uint64_t)gm.rep3_cnt;
            rep4_sum += (uint64_t)gm.rep4_cnt;
            tok_sum  += (uint64_t)gm.len;
            d2_num   += (uint64_t)gm.dist2_num; d2_den += (uint64_t)gm.dist2_den;
            d3_num   += (uint64_t)gm.dist3_num; d3_den += (uint64_t)gm.dist3_den;
            vp_sum   += (uint64_t)gm.veto_pass_chunks; vt_sum += (uint64_t)gm.veto_tot_chunks;
            int has_p_ent = 0;
            for (int k = 0; k < PROMPT_LEN; k++) if (TOK_IS_ENTITY[prompts[pi][k]]) has_p_ent = 1;
            if (has_p_ent) { ent_elig++; ent_keep += (uint64_t)gm.kept_prompt_ent; }

            if (print_toks && pi < 4 && (ai == 0 || ai == 1 || ai == 3 || ai == 5)) {
                printf("SAMPLE_OPEN[p=%d arm=%s] PROMPT:", pi, a_names[ai]);
                for (int k = 0; k < PROMPT_LEN; k++) printf(" %u", (unsigned)prompts[pi][k]);
                printf(" | GEN:");
                for (int k = 0; k < gm.len; k++) printf(" %u", (unsigned)gm.toks[k]);
                printf("\n");
            }
        }
        uint64_t mbits = ((nll_sum >> 22) * 1000ULL) / (tok_sum * 1024ULL);
        uint64_t us_tok = (lat_sum / 1000ULL) / (tok_sum ? tok_sum : 1ULL);
        uint64_t ms_story_x10 = (lat_sum / 100000ULL) / (uint64_t)n_open;
        printf("BENCH3A[%s] NLL_MB=%llu REP3_BP=%llu REP4_BP=%llu DIST2_BP=%llu DIST3_BP=%llu VETO_PASS_BP=%llu ENT_KEEP_BP=%llu US_TOK=%llu MS_STORY_X10=%llu\n",
               a_names[ai],
               (unsigned long long)mbits,
               (unsigned long long)((rep3_sum * 10000ULL) / tok_sum),
               (unsigned long long)((rep4_sum * 10000ULL) / tok_sum),
               (unsigned long long)((d2_num * 10000ULL) / (d2_den ? d2_den : 1ULL)),
               (unsigned long long)((d3_num * 10000ULL) / (d3_den ? d3_den : 1ULL)),
               (unsigned long long)((vp_sum * 10000ULL) / (vt_sum ? vt_sum : 1ULL)),
               (unsigned long long)(ent_elig ? ((ent_keep * 10000ULL) / ent_elig) : 0ULL),
               (unsigned long long)us_tok,
               (unsigned long long)ms_story_x10);
    }

    /* === BENCHMARK 3B: Zero-Fine-Tuning Hard Constrained Narrative Steering (40 real Val stories!) === */
    static const uint16_t steer_pool[8] = {
        155U, /* _happy */  159U, /* _friend */ 350U, /* _park */   323U, /* _home */
        393U, /* _dog */    228U, /* _smiled */ 303U, /* _together */ 110U /* _play */
    };
    uint16_t steer_tgts[80];
    for (int pi = 0; pi < n_steer; pi++) {
        uint16_t chosen = steer_pool[pi & 7];
        for (int tries = 0; tries < 8; tries++) {
            uint16_t cand = steer_pool[(pi + tries) & 7];
            int in_p = 0;
            for (int k = 0; k < PROMPT_LEN; k++) if (prompts[pi][k] == cand) { in_p = 1; break; }
            if (!in_p) { chosen = cand; break; }
        }
        steer_tgts[pi] = chosen;
    }

    const char *b_names[6] = {
        "Greedy(M=1)",
        "Sample_T08(M=1)",
        "Steer_SoftVote(M=32,H=8)",
        "Steer_HardVeto(M=16,H=8)",
        "Steer_HardVeto(M=32,H=8)",
        "Steer_HardVeto(M=64,H=8)"
    };
    int b_modes[6] = {0, 1, 3, 4, 4, 4};
    int b_Ms[6]    = {1, 1, 32, 16, 32, 64};

    for (int bi = 0; bi < 6; bi++) {
        uint64_t arm_rng = seed ^ (0xB4B4B4B4ULL + (uint64_t)bi * 2654435761ULL);
        uint64_t nll_sum = 0ULL, lat_sum = 0ULL, tok_sum = 0ULL;
        uint64_t hit_cnt = 0ULL, joint_ok = 0ULL, rep3_sum = 0ULL, vp_sum = 0ULL, vt_sum = 0ULL;

        for (int pi = 0; pi < n_steer; pi++) {
            GenMetrics gm;
            generate_story(m, &tr, &cfg, sig_lut, &sv, &hv, prompts[pi], PROMPT_LEN,
                           b_modes[bi], b_Ms[bi], steer_tgts[pi], &arm_rng, &gm);
            nll_sum  += gm.nll_q32_sum;
            lat_sum  += gm.lat_ns;
            tok_sum  += (uint64_t)gm.len;
            rep3_sum += (uint64_t)gm.rep3_cnt;
            vp_sum   += (uint64_t)gm.veto_pass_chunks;
            vt_sum   += (uint64_t)gm.veto_tot_chunks;
            if (gm.hit_target) hit_cnt++;
            if (gm.hit_target && gm.rep4_cnt == 0 && gm.veto_pass_chunks * 2 >= gm.veto_tot_chunks) joint_ok++;

            if (print_toks && pi < 4 && (bi == 0 || bi == 1 || bi == 2 || bi == 5)) {
                printf("SAMPLE_STEER[p=%d tgt=%u hit=%d arm=%s] PROMPT:", pi, (unsigned)steer_tgts[pi], gm.hit_target, b_names[bi]);
                for (int k = 0; k < PROMPT_LEN; k++) printf(" %u", (unsigned)prompts[pi][k]);
                printf(" | GEN:");
                for (int k = 0; k < gm.len; k++) printf(" %u", (unsigned)gm.toks[k]);
                printf("\n");
            }
        }
        uint64_t mbits = ((nll_sum >> 22) * 1000ULL) / (tok_sum * 1024ULL);
        uint64_t us_tok = (lat_sum / 1000ULL) / (tok_sum ? tok_sum : 1ULL);
        uint64_t ms_story_x10 = (lat_sum / 100000ULL) / (uint64_t)n_steer;
        printf("BENCH3B[%s] HIT_BP=%llu JOINT_CLEAN_BP=%llu NLL_MB=%llu REP3_BP=%llu VETO_PASS_BP=%llu US_TOK=%llu MS_STORY_X10=%llu\n",
               b_names[bi],
               (unsigned long long)((hit_cnt * 10000ULL) / (uint64_t)n_steer),
               (unsigned long long)((joint_ok * 10000ULL) / (uint64_t)n_steer),
               (unsigned long long)mbits,
               (unsigned long long)((rep3_sum * 10000ULL) / tok_sum),
               (unsigned long long)((vp_sum * 10000ULL) / (vt_sum ? vt_sum : 1ULL)),
               (unsigned long long)us_tok,
               (unsigned long long)ms_story_x10);
    }

    model_free(m);
    free(m);
    free(train_toks);
    free(val_toks);
    return 0;
}
