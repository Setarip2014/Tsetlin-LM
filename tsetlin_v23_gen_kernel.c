/*
 * tsetlin_v23_gen_kernel.c — Pure-C99 Zero-Float Generative SFT & Instruction-Following Overlay
 *   (Pass-4E) Atop 100% Frozen 50 MB WikiText-103 v20 Unified Backbone!
 *
 * ZERO floats, ZERO doubles, ZERO backpropagation, ZERO libm, ZERO hardcoded English word lists!
 *
 * Modules implemented strictly in pure integer / bitwise C99:
 *   1. Bit-Exact Frozen-v20 Isolated-Pair Scorer (`score_v20_isolated_pairs_int16`) & Live Step:
 *        - Runs exact read-only v20 (`W_cls_i8`, `W_mh1_i8`, `W_cls_st_i8`, `W_p2_cls_i8`,
 *          `W_acls_i8`, `W_wrd_i8`, `W_mh2_i8`, `W_wrd_st_i8`, `W_p2_wrd_i8`, 4-head inline
 *          POPCNT attention, 5-ch echo) with strict per-pair resets (ZERO cross-pair leakage!).
 *   2. Pass-4E-Scope & Pass-4E-Mode (`train_scope_boltzmann_c`, `train_ban_tok_boltzmann_c`,
 *      `train_mode_boltzmann_c`, `analyze_prompt_v23_c`):
 *        - 100% data-discovered Boltzmann Prompt-Token Inclusion/Exclusion Scope-CAM
 *          (separates Topic-CAM anchors from zero-shot OOD Forbidden-CAM targets, including
 *          multi-BPE-token `ForbidSeq` sequences and data-discovered global token bans!).
 *        - 100% data-discovered structural mode & count classifier (prose / numbered / bulleted,
 *          target item count, target sentence count).
 *   3. Pure-Integer Sentence-Progress & Syntactic-Skeleton State (`S_gen`, 32 B SRAM):
 *        - Tracks `resp_pos_bkt`, `sent_pos_bkt`, `resp_sent_cnt`, `list_item_cnt`,
 *          `target_items_rel`, `target_sents_rel`, `topic_cov_bkt`, quote/paren parity,
 *          `in_list_line`, and 64-bit `sent_cls_bloom`.
 *   4. Pass-4E-A Additive Residual Boltzmann Trainer & Scorer (`train_epoch_v23_p4a`):
 *        - Trains Stage-1 (256 concepts) & Stage-2 (M_c<=52 within-class words) local SFT
 *          clauses, Multi-Hot SFT adaptation, Structural-State clauses, Prompt-Conditioned
 *          Cross-Attention, and 128-bit hardware-POPCNT Semantic Paraphrase Pull strictly atop
 *          frozen v20 logits using pure-integer Q16 EXP_LUT Boltzmann feedback.
 *   5. Pass-4E-B Frozen-Residual `LOG2_Q16_LUT` Surprise Audit & Conjunction Splitting
 *      (`audit_v23_p4a_surprise_c`, `train_epoch_v23_p4b`):
 *        - Recruits high-surprise structural/context conjunctions strictly from frozen
 *          (v20 + Pass-4E-A) residuals and trains them via Q16 Boltzmann feedback.
 *   6. Magnitude-First Pure-Integer CSR Pruning & Masked Recalibration
 *      (`recalib_epoch_v23_csr_c`) for compact 4 MB / 8 MB budgets.
 *   7. 100% Live Causal Evaluator (`eval_v23_live_int8`) with `CLOCK_MONOTONIC` timing AND
 *      100% Live Zero-Float 50-100 Token Generator (`generate_v23_live_int8`) with
 *      Forbidden-CAM (`ForbidSeq`), content-only Guardrail-2 recency, 3-gram no-repeat,
 *      dynamic Topic-CAM coverage decay, and clean `<eos>` (`\n\n`) termination!
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>

#define V23_N_HEADS     4
#define V23_ATTN_K      8
#define V23_ATTN_WIN    256
#define V23_ST_BITS     128
#define V23_SCOPE_BKT   32768
#define V23_BAN_BKT     16384
#define V23_BAN_K       18
#define V23_MODE_BKT    16384
#define V23_MAX_INST_A  32
#define V23_MAX_CTX_A   64
#define V23_MAX_FSEQ    24
#define V23_MAX_FSEQ_L  8

/* ======================================================================================
 * 0. PURE-INTEGER PRIMITIVES (ZERO FLOATS, ZERO LIBM)
 * ====================================================================================== */

static inline uint64_t xorshift64star(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL;
}

static inline int16_t clamp_i16(int32_t x, int32_t lo, int32_t hi) {
    if (x < lo) return (int16_t)lo;
    if (x > hi) return (int16_t)hi;
    return (int16_t)x;
}

static inline int32_t clamp_i32(int32_t x, int32_t lo, int32_t hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline int32_t stoch_scale_div256(int32_t diff, int32_t step, uint64_t *rng) {
    if (diff == 0 || step <= 0) return 0;
    int32_t sign = (diff > 0) ? 1 : -1;
    uint32_t mag = (uint32_t)((diff > 0) ? diff : -diff) * (uint32_t)step;
    uint32_t q = mag >> 8;
    uint32_t r = mag & 255u;
    if (r > 0u && ((uint32_t)(xorshift64star(rng) & 255ULL) < r)) q += 1u;
    return sign * (int32_t)q;
}

static inline uint64_t mix64(uint64_t h) {
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

static inline uint32_t ht_lookup(const uint64_t *ht_keys, const uint32_t *ht_vals, uint64_t ht_mask, uint64_t key) {
    if (!ht_keys || key == 0ULL) return 0xFFFFFFFFu;
    uint64_t slot = mix64(key) & ht_mask;
    while (1) {
        uint64_t k = ht_keys[slot];
        if (k == key) return ht_vals[slot];
        if (k == 0ULL) return 0xFFFFFFFFu;
        slot = (slot + 1ULL) & ht_mask;
    }
}

void build_hash_table_v23(
    int32_t         n_entries,
    const uint64_t *keys,
    const uint32_t *vals,
    uint64_t       *ht_keys,
    uint32_t       *ht_vals,
    uint64_t        ht_size
) {
    uint64_t ht_mask = ht_size - 1ULL;
    memset(ht_keys, 0, (size_t)ht_size * sizeof(uint64_t));
    for (int32_t i = 0; i < n_entries; i++) {
        uint64_t key = keys[i];
        if (key == 0ULL) continue;
        uint64_t slot = mix64(key) & ht_mask;
        while (ht_keys[slot] != 0ULL) slot = (slot + 1ULL) & ht_mask;
        ht_keys[slot] = key;
        ht_vals[slot] = vals[i];
    }
}

void apply_l1_shrink_v23(int16_t *arr, uint64_t n, int32_t l1) {
    if (l1 <= 0) return;
    for (uint64_t i = 0; i < n; i++) {
        int32_t v = arr[i];
        if (v > l1) arr[i] = (int16_t)(v - l1);
        else if (v < -l1) arr[i] = (int16_t)(v + l1);
        else arr[i] = 0;
    }
}

void quantize_i16_to_i8_v23(const int16_t *src, int8_t *dst, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
        int32_t v = src[i];
        int32_t q = (v >= 0) ? ((v + 2) / 4) : ((v - 2) / 4);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        dst[i] = (int8_t)q;
    }
}

void quantize_gate_i16_to_i8_v23(const int16_t *src, int8_t *dst, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
        int32_t v = src[i];
        int32_t q = (v >= 0) ? ((v + 1) / 2) : ((v - 1) / 2);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        dst[i] = (int8_t)q;
    }
}

static inline int32_t pop128(uint64_t a0, uint64_t a1) {
    return __builtin_popcountll(a0) + __builtin_popcountll(a1);
}

static inline int32_t dice_128(uint64_t a0, uint64_t a1, int32_t pa,
                               uint64_t b0, uint64_t b1, int32_t pb) {
    if (pa == 0 || pb == 0) return 0;
    int32_t ov = __builtin_popcountll(a0 & b0) + __builtin_popcountll(a1 & b1);
    if (ov == 0) return 0;
    return (ov << 8) / (pa + pb + 4);
}

static inline int32_t log2_loss_q100(
    const int32_t *sc, int32_t n, int32_t y,
    const int32_t *exp_lut, int32_t exp_lut_len,
    const int32_t *log2_lut
) {
    if (n <= 1) return 0;
    int32_t mx = sc[0];
    for (int32_t i = 1; i < n; i++) if (sc[i] > mx) mx = sc[i];
    int32_t lmax = exp_lut_len - 1;
    uint64_t tot = 0;
    uint32_t qy = 0;
    for (int32_t i = 0; i < n; i++) {
        int32_t g = mx - sc[i];
        if (g < 0) g = 0;
        if (g > lmax) g = lmax;
        uint32_t q = (uint32_t)exp_lut[g];
        tot += (uint64_t)q;
        if (i == y) qy = q;
    }
    if (tot == 0ULL) return 1600;
    uint64_t p_q16 = (((uint64_t)qy) << 16) / tot;
    if (p_q16 > 65536ULL) p_q16 = 65536ULL;
    return log2_lut[(int32_t)p_q16];
}

/* ======================================================================================
 * 1. READ-ONLY FROZEN v20 CONTEXT STRUCT & BIT-EXACT INLINE SCORER
 * ====================================================================================== */

typedef struct {
    int32_t         V;
    int32_t         C_cls;
    uint16_t        nl_id;
    uint16_t        pad0;
    const uint8_t  *mh_bits;       /* [V * 8] */
    const uint8_t  *is_glue;       /* [V] */
    const uint8_t  *tok_to_cls;    /* [V] */
    const uint8_t  *tok_to_loc;    /* [V] */
    const uint16_t *cls_off;       /* [C_cls + 1] */
    const uint16_t *cls_members;   /* [V] */
    const uint8_t  *pos_tok;       /* [V] */
    const uint8_t  *topic_tok;     /* [V] */
    const uint16_t *parity_toks;   /* [3] */
    const uint8_t  *rare_tok;      /* [V] */
    const uint64_t *sig_syn;       /* [V * 2] */
    const uint64_t *sig_doc;       /* [V * 2] */
    const uint64_t *q_next;        /* [V * 2] */

    /* Read-only v20 hash tables for O(1) live key lookup */
    const uint64_t *ht_cls_k;  const uint32_t *ht_cls_v;  uint64_t ht_cls_mask;
    const uint64_t *ht_wrd_k;  const uint32_t *ht_wrd_v;  uint64_t ht_wrd_mask;
    const uint64_t *ht_p2c_k;  const uint32_t *ht_p2c_v;  uint64_t ht_p2c_mask;
    const uint64_t *ht_p2w_k;  const uint32_t *ht_p2w_v;  uint64_t ht_p2w_mask;

    /* Frozen v20 int8 weights (100% READ-ONLY!) */
    const int8_t   *W_cls_i8;
    const int8_t   *W_mh1_i8;
    const int8_t   *W_cls_st_i8;
    const int8_t   *W_p2_cls_i8;
    const int8_t   *W_acls_i8;
    const int8_t   *W_wrd_i8;      const uint64_t *wrd_row_off;
    const int8_t   *W_mh2_i8;
    const int8_t   *W_wrd_st_i8;
    const int8_t   *W_p2_wrd_i8;   const uint64_t *p2w_row_off;

    const int32_t  *bias_cls;      const int32_t  *w_echo_cls;
    const int32_t  *w_attn_cls;    const int8_t   *W_gate_cls_i8; const int32_t *attn_cls_cap;
    const int32_t  *bias_wrd;      const int32_t  *w_echo_wrd;
    const int32_t  *w_attn_wrd;    const int8_t   *W_gate_wrd_i8; const int32_t *attn_wrd_cap;

    const int32_t  *exp_lut;       int32_t exp_lut_len;
    const int32_t  *attn_lut;      int32_t attn_lut_len;
} V20FrozenCtx;

typedef struct {
    /* Exact rolling v19+v20 per-sequence state (reset cleanly at each pair_start!) */
    uint8_t  ring_top[64];
    int32_t  top_cnt[56];
    uint8_t  ring_sem[96][4];
    int32_t  sem_cnt[128];
    uint8_t  par[3];
    int32_t  since_nl;

    /* Rolling 16-content-word Q_doc */
    uint64_t ring_d0[16], ring_d1[16];
    uint8_t  qdoc_cnt[128];
    int32_t  r_pos, r_fill;
    uint64_t qdoc0, qdoc1;
    int32_t  qdoc_pop;

    /* Current step extracted features */
    uint8_t  toptop;
    uint8_t  dt0, dt1;
    uint8_t  st_bits[12];
    uint8_t  st_cnt;
    uint16_t e_tok[16];
    uint8_t  e_ch[16];
    uint8_t  e_cnt;
    uint16_t a_toks[V23_N_HEADS * V23_ATTN_K];
    uint8_t  a_wts[V23_N_HEADS * V23_ATTN_K];
    uint8_t  a_cnts[V23_N_HEADS];
    uint8_t  ac_live;
    uint16_t mh_rows[24];
    int32_t  n_mh;
    uint64_t wrd_bkeys[10];
    int32_t  n_wrd_bk;
    uint64_t p2w_bkeys[6];
    int32_t  n_p2w_bk;
} V20RollingState;

static inline void v20_state_reset(V20RollingState *st) {
    memset(st, 0, sizeof(*st));
    memset(st->ring_top, 56u, sizeof(st->ring_top));
    memset(st->ring_sem, 255u, sizeof(st->ring_sem));
    st->toptop = 56u;
    st->dt0 = 128u;
    st->dt1 = 128u;
    st->ac_live = 255u;
}

static inline void v20_insert_top8(uint16_t *toks, int32_t *logits, int32_t *cnt, uint16_t tok, int32_t score) {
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
    if (n < V23_ATTN_K) {
        int32_t pos = n;
        while (pos > 0 && score > logits[pos - 1]) {
            logits[pos] = logits[pos - 1]; toks[pos] = toks[pos - 1]; pos--;
        }
        logits[pos] = score; toks[pos] = tok; *cnt = n + 1;
    } else if (score > logits[V23_ATTN_K - 1]) {
        int32_t pos = V23_ATTN_K - 1;
        while (pos > 0 && score > logits[pos - 1]) {
            logits[pos] = logits[pos - 1]; toks[pos] = toks[pos - 1]; pos--;
        }
        logits[pos] = score; toks[pos] = tok;
    }
}

static inline void v20_normalize_attn_q8(
    int32_t n, const int32_t *logits, uint8_t *out_wt,
    const int32_t *attn_lut, int32_t attn_lut_len
) {
    if (n <= 0) return;
    if (n == 1) { out_wt[0] = 255; return; }
    int32_t mx = logits[0];
    int32_t lmax = attn_lut_len - 1;
    uint32_t qs[V23_ATTN_K];
    uint64_t tot = 0;
    for (int32_t i = 0; i < n; i++) {
        int32_t g = mx - logits[i];
        if (g < 0) g = 0;
        if (g > lmax) g = lmax;
        qs[i] = (uint32_t)attn_lut[g];
        tot += (uint64_t)qs[i];
    }
    if (tot == 0) { out_wt[0] = 255; for (int32_t i = 1; i < n; i++) out_wt[i] = 0; return; }
    for (int32_t i = 0; i < n; i++) {
        uint64_t w = (((uint64_t)qs[i]) << 8) / tot;
        if (w > 255ULL) w = 255ULL;
        out_wt[i] = (uint8_t)w;
    }
}

/* Advance rolling state by feeding `seq[t - 1]` (bit-exact with v19 + v20!) */
static inline void v20_state_advance(
    const V20FrozenCtx *v20, V20RollingState *st,
    const uint16_t *seq, int32_t t /* predicting seq[t] from seq[0..t-1] */
) {
    if (t <= 0) return;
    uint16_t prev = seq[t - 1];
    if (prev == v20->nl_id) {
        st->since_nl = 0;
        st->par[0] = st->par[1] = st->par[2] = 0;
    } else {
        st->since_nl++;
    }
    for (int pi = 0; pi < 3; pi++) {
        if (v20->parity_toks[pi] != 65535u && prev == v20->parity_toks[pi]) st->par[pi] ^= 1u;
    }

    int tslot = (t - 1) & 63;
    uint8_t old_tp = st->ring_top[tslot];
    if (old_tp < 56u && st->top_cnt[old_tp] > 0) st->top_cnt[old_tp]--;
    uint8_t new_tp = v20->topic_tok[prev];
    st->ring_top[tslot] = new_tp;
    if (new_tp < 56u) st->top_cnt[new_tp]++;
    int tb0 = -1, tc0 = 1;
    for (int b = 0; b < 56; b++) {
        if (st->top_cnt[b] > tc0) { tc0 = st->top_cnt[b]; tb0 = b; }
    }
    st->toptop = (tb0 >= 0) ? (uint8_t)tb0 : 56u;

    int sslot = (t - 1) % 96;
    for (int k = 0; k < 4; k++) {
        uint8_t old_b = st->ring_sem[sslot][k];
        if (old_b < 128u && st->sem_cnt[old_b] > 0) st->sem_cnt[old_b]--;
    }
    if (!v20->is_glue[prev]) {
        const uint8_t *mb = v20->mh_bits + (size_t)prev * 8u + 4u;
        for (int k = 0; k < 4; k++) {
            uint8_t b = mb[k];
            if (b >= 128u) {
                uint8_t sb = (uint8_t)(b - 128u);
                st->ring_sem[sslot][k] = sb;
                st->sem_cnt[sb]++;
            } else {
                st->ring_sem[sslot][k] = 255u;
            }
        }
    } else {
        for (int k = 0; k < 4; k++) st->ring_sem[sslot][k] = 255u;
    }

    int best_b[6] = {-1, -1, -1, -1, -1, -1};
    int best_c[6] = {1, 1, 1, 1, 1, 1};
    for (int b = 0; b < 128; b++) {
        int c = st->sem_cnt[b];
        if (c <= best_c[5]) continue;
        int pos = 5;
        while (pos > 0 && c > best_c[pos - 1]) {
            best_c[pos] = best_c[pos - 1]; best_b[pos] = best_b[pos - 1]; pos--;
        }
        best_c[pos] = c; best_b[pos] = b;
    }
    uint8_t scnt = 0;
    for (int k = 0; k < 6; k++) if (best_b[k] >= 0) st->st_bits[scnt++] = (uint8_t)best_b[k];
    st->dt0 = (best_b[0] >= 0) ? (uint8_t)best_b[0] : 128u;
    st->dt1 = (best_b[1] >= 0) ? (uint8_t)best_b[1] : 128u;
    if (st->par[0]) st->st_bits[scnt++] = 128u;
    if (st->par[1]) st->st_bits[scnt++] = 129u;
    if (st->par[2]) st->st_bits[scnt++] = 130u;
    if (st->since_nl >= 10) st->st_bits[scnt++] = 131u;
    if (st->since_nl >= 36) st->st_bits[scnt++] = 132u;
    st->st_cnt = scnt;

    /* Rolling 16-content-word Q_doc */
    uint64_t pd0 = v20->sig_doc[(size_t)prev * 2], pd1 = v20->sig_doc[(size_t)prev * 2 + 1];
    if ((pd0 | pd1) != 0ULL && v20->tok_to_cls[prev] >= 24) {
        if (st->r_fill == 16) {
            uint64_t o0 = st->ring_d0[st->r_pos], o1 = st->ring_d1[st->r_pos];
            while (o0) { int b = __builtin_ctzll(o0); o0 &= o0 - 1; st->qdoc_cnt[b]--; }
            while (o1) { int b = __builtin_ctzll(o1); o1 &= o1 - 1; st->qdoc_cnt[64 + b]--; }
        } else {
            st->r_fill++;
        }
        st->ring_d0[st->r_pos] = pd0; st->ring_d1[st->r_pos] = pd1;
        st->r_pos = (st->r_pos + 1) & 15;
        uint64_t t0 = pd0, t1 = pd1;
        while (t0) { int b = __builtin_ctzll(t0); t0 &= t0 - 1; st->qdoc_cnt[b]++; }
        while (t1) { int b = __builtin_ctzll(t1); t1 &= t1 - 1; st->qdoc_cnt[64 + b]++; }
        uint8_t thr = (st->r_fill >= 4) ? 2 : 1;
        st->qdoc0 = 0; st->qdoc1 = 0;
        for (int b = 0; b < 64; b++) {
            if (st->qdoc_cnt[b] >= thr)      st->qdoc0 |= (1ULL << b);
            if (st->qdoc_cnt[64 + b] >= thr) st->qdoc1 |= (1ULL << b);
        }
        st->qdoc_pop = pop128(st->qdoc0, st->qdoc1);
    }
}

/* Compute exact Frozen v20 Stage-1 sc_cls[256] + populate st->wrd_bkeys/p2w_bkeys/echo/attn */
static inline void v20_step_stage1(
    const V20FrozenCtx *v20, V20RollingState *st,
    const uint16_t *seq, int32_t t,
    int32_t *sc_cls /* [256] */
) {
    int32_t C_cls = v20->C_cls;
    if (t <= 0) {
        memcpy(sc_cls, v20->bias_cls, (size_t)C_cls * sizeof(int32_t));
        st->n_mh = 0; st->e_cnt = 0; st->n_wrd_bk = 0; st->n_p2w_bk = 0;
        memset(st->a_cnts, 0, V23_N_HEADS);
        st->ac_live = 255u;
        return;
    }

    /* 1. Multi-hot rows */
    int32_t n_mh = 0;
    {
        const uint8_t *m1 = v20->mh_bits + (size_t)seq[t - 1] * 8u;
        for (int k = 0; k < 8; k++) st->mh_rows[n_mh++] = (uint16_t)m1[k];
        if (t >= 2) {
            const uint8_t *m2 = v20->mh_bits + (size_t)seq[t - 2] * 8u;
            for (int k = 0; k < 8; k++) st->mh_rows[n_mh++] = (uint16_t)(256u + m2[k]);
        }
        if (t >= 3) {
            const uint8_t *m3 = v20->mh_bits + (size_t)seq[t - 3] * 8u;
            for (int k = 4; k < 8; k++) st->mh_rows[n_mh++] = (uint16_t)(512u + (m3[k] - 128u));
        }
    }
    st->n_mh = n_mh;

    /* 2. Dynamic 512-token echo cache (strictly within seq[0..t-1]) */
    uint16_t t1 = seq[t - 1];
    uint16_t t2 = (t >= 2) ? seq[t - 2] : 65535u;
    uint16_t t3 = (t >= 3) ? seq[t - 3] : 65535u;
    uint8_t  c1 = v20->tok_to_cls[t1];
    uint8_t  c2 = (t >= 2) ? v20->tok_to_cls[t2] : 255u;
    uint8_t  p2 = (t >= 2) ? v20->pos_tok[t2] : 255u;

    int32_t ec = 0;
    int32_t win_lo  = (t > 512) ? (t - 512) : 0;
    int32_t sem_lo  = (t > 256) ? (t - 256) : 0;
    int32_t rare_lo = (t > 384) ? (t - 384) : 0;
    for (int32_t p = t - 2; p >= win_lo && ec < 6; p--) {
        if (seq[p] != t1) continue;
        uint8_t ch = 255u;
        if (p >= 2 && seq[p - 1] == t2 && seq[p - 2] == t3) ch = 0u;
        else if (p >= 1 && seq[p - 1] == t2) ch = 1u;
        else if (p >= 1 && p >= sem_lo && v20->tok_to_cls[seq[p - 1]] == c2) ch = 2u;
        else if (p >= 1 && p >= sem_lo && v20->pos_tok[seq[p - 1]] == p2) ch = 3u;
        if (ch == 255u) continue;
        uint16_t cand = seq[p + 1];
        int dup = 0;
        for (int32_t u = 0; u < ec; u++) if (st->e_tok[u] == cand) { dup = 1; break; }
        if (!dup) { st->e_tok[ec] = cand; st->e_ch[ec] = ch; ec++; }
    }
    for (int32_t p = t - 1; p >= rare_lo && ec < 16; p--) {
        uint16_t cand = seq[p];
        if (!v20->rare_tok[cand]) continue;
        int dup = 0;
        for (int32_t u = 0; u < ec; u++) if (st->e_tok[u] == cand) { dup = 1; break; }
        if (!dup) { st->e_tok[ec] = cand; st->e_ch[ec] = 4u; ec++; }
    }
    st->e_cnt = (uint8_t)ec;

    /* 3. Exact 4-head POPCNT sparse attention */
    uint16_t h_tok[V23_N_HEADS][V23_ATTN_K];
    int32_t  h_log[V23_N_HEADS][V23_ATTN_K];
    int32_t  h_cnt[V23_N_HEADS] = {0, 0, 0, 0};

    uint64_t t1_s0 = v20->sig_syn[(size_t)t1 * 2], t1_s1 = v20->sig_syn[(size_t)t1 * 2 + 1];
    int32_t  t1_sp = pop128(t1_s0, t1_s1);
    uint64_t t1_d0 = v20->sig_doc[(size_t)t1 * 2], t1_d1 = v20->sig_doc[(size_t)t1 * 2 + 1];
    int32_t  t1_dp = pop128(t1_d0, t1_d1);
    uint64_t qn0 = v20->q_next[(size_t)t1 * 2], qn1 = v20->q_next[(size_t)t1 * 2 + 1];
    int32_t  qnp = pop128(qn0, qn1);

    uint64_t t2_s0 = 0, t2_s1 = 0, t2_d0 = 0, t2_d1 = 0;
    int32_t  t2_sp = 0, t2_dp = 0;
    if (t >= 2) {
        t2_s0 = v20->sig_syn[(size_t)t2 * 2]; t2_s1 = v20->sig_syn[(size_t)t2 * 2 + 1]; t2_sp = pop128(t2_s0, t2_s1);
        t2_d0 = v20->sig_doc[(size_t)t2 * 2]; t2_d1 = v20->sig_doc[(size_t)t2 * 2 + 1]; t2_dp = pop128(t2_d0, t2_d1);
    }

    int32_t aw_lo   = (t > V23_ATTN_WIN) ? (t - V23_ATTN_WIN) : 0;
    int32_t aw_long = (t > 512) ? (t - 512) : 0;
    for (int32_t p = t - 1; p >= aw_lo; p--) {
        uint16_t wp = seq[p];
        int32_t dist = (t - 1) - p;
        int32_t rec = (dist < 16) ? 18 : ((dist < 64) ? 10 : ((dist < 144) ? 4 : 0));
        uint64_t wp_s0 = v20->sig_syn[(size_t)wp * 2], wp_s1 = v20->sig_syn[(size_t)wp * 2 + 1];
        int32_t  wp_sp = pop128(wp_s0, wp_s1);
        uint64_t wp_d0 = v20->sig_doc[(size_t)wp * 2], wp_d1 = v20->sig_doc[(size_t)wp * 2 + 1];
        int32_t  wp_dp = pop128(wp_d0, wp_d1);

        if (p <= t - 2) {
            uint16_t v_next = seq[p + 1];
            int exact1 = (wp == t1);
            int32_t sim1 = 0;
            if (exact1) sim1 = 148;
            else if (c1 >= 24 && v20->tok_to_cls[wp] >= 24) {
                int32_t ss = dice_128(wp_s0, wp_s1, wp_sp, t1_s0, t1_s1, t1_sp);
                if (t1_dp > 0 && wp_dp > 0) {
                    int32_t sd = dice_128(wp_d0, wp_d1, wp_dp, t1_d0, t1_d1, t1_dp);
                    sim1 = (sd * 2 + ss) / 3;
                } else sim1 = ss;
            }
            if (sim1 >= 44) {
                int exact2 = (p >= 1 && t >= 2 && seq[p - 1] == t2);
                int same_c2 = (p >= 1 && t >= 2 && v20->tok_to_cls[seq[p - 1]] == c2);
                int32_t sim2 = 0;
                if (exact2) sim2 = 148;
                else if (p >= 1 && t >= 2) {
                    uint16_t wp2 = seq[p - 1];
                    uint64_t w2s0 = v20->sig_syn[(size_t)wp2 * 2], w2s1 = v20->sig_syn[(size_t)wp2 * 2 + 1];
                    int32_t ss2 = dice_128(w2s0, w2s1, pop128(w2s0, w2s1), t2_s0, t2_s1, t2_sp);
                    uint64_t w2d0 = v20->sig_doc[(size_t)wp2 * 2], w2d1 = v20->sig_doc[(size_t)wp2 * 2 + 1];
                    int32_t w2dp = pop128(w2d0, w2d1);
                    if (t2_dp > 0 && w2dp > 0) {
                        int32_t sd2 = dice_128(w2d0, w2d1, w2dp, t2_d0, t2_d1, t2_dp);
                        sim2 = (ss2 + sd2) >> 1;
                    } else sim2 = ss2;
                    if (same_c2 && sim2 < 56) sim2 = 56;
                }
                int exact3 = (exact1 && exact2 && p >= 2 && t >= 3 && seq[p - 2] == t3);
                int32_t a_ind = sim1 + sim2 + (exact3 ? 112 : 0) + rec;
                if (exact1 && (exact2 || same_c2 || sim2 >= 36)) {
                    v20_insert_top8(h_tok[0], h_log[0], &h_cnt[0], v_next, a_ind);
                } else if ((!exact1 && sim1 >= 52 && (exact2 || sim2 >= 32)) || (exact1 && sim2 >= 20 && sim2 < 36)) {
                    v20_insert_top8(h_tok[1], h_log[1], &h_cnt[1], v_next, a_ind);
                }
            }
        }
        if (v20->tok_to_cls[wp] >= 24) {
            int32_t syn_m = dice_128(qn0, qn1, qnp, wp_s0, wp_s1, wp_sp);
            int32_t doc_m = (wp_dp > 0 && st->qdoc_pop > 0) ? dice_128(st->qdoc0, st->qdoc1, st->qdoc_pop, wp_d0, wp_d1, wp_dp) : 0;
            if (syn_m >= 20 && (syn_m + doc_m) >= 48) {
                v20_insert_top8(h_tok[2], h_log[2], &h_cnt[2], wp, syn_m + doc_m + rec);
            }
            if (v20->rare_tok[wp]) {
                v20_insert_top8(h_tok[3], h_log[3], &h_cnt[3], wp, 44 + doc_m + (syn_m >> 1) + rec);
            }
        }
    }
    for (int32_t p = aw_lo - 1; p >= aw_long; p--) {
        uint16_t wp = seq[p];
        if (wp == t1 && p >= 1 && t >= 2 && seq[p - 1] == t2) {
            int exact3 = (p >= 2 && t >= 3 && seq[p - 2] == t3);
            v20_insert_top8(h_tok[0], h_log[0], &h_cnt[0], seq[p + 1], 296 + (exact3 ? 112 : 0));
        }
        if (v20->rare_tok[wp]) {
            uint64_t wd0 = v20->sig_doc[(size_t)wp * 2], wd1 = v20->sig_doc[(size_t)wp * 2 + 1];
            int32_t wdp = pop128(wd0, wd1);
            int32_t doc_m = (wdp > 0 && st->qdoc_pop > 0) ? dice_128(st->qdoc0, st->qdoc1, st->qdoc_pop, wd0, wd1, wdp) : 0;
            v20_insert_top8(h_tok[3], h_log[3], &h_cnt[3], wp, 32 + doc_m);
        }
    }
    for (int h = 0; h < V23_N_HEADS; h++) {
        st->a_cnts[h] = (uint8_t)h_cnt[h];
        uint16_t *dt = st->a_toks + h * V23_ATTN_K;
        uint8_t  *dw = st->a_wts  + h * V23_ATTN_K;
        for (int i = 0; i < h_cnt[h]; i++) dt[i] = h_tok[h][i];
        v20_normalize_attn_q8(h_cnt[h], h_log[h], dw, v20->attn_lut, v20->attn_lut_len);
    }
    uint8_t acls = 255u;
    if (h_cnt[1] > 0 && v20->tok_to_cls[h_tok[1][0]] >= 24) acls = v20->tok_to_cls[h_tok[1][0]];
    else if (h_cnt[2] > 0) acls = v20->tok_to_cls[h_tok[2][0]];
    else if (h_cnt[0] > 0 && v20->tok_to_cls[h_tok[0][0]] >= 24) acls = v20->tok_to_cls[h_tok[0][0]];
    st->ac_live = acls;

    /* 4. Exact v20 Stage-1 tier keys (14 tiers) + Stage-2 base keys (9 tiers) */
    uint64_t u1 = (uint64_t)t1;
    uint64_t u2 = (t >= 2) ? (uint64_t)t2 : 0ULL;
    uint64_t u3 = (t >= 3) ? (uint64_t)t3 : 0ULL;
    uint64_t u4 = (t >= 4) ? (uint64_t)seq[t - 4] : 0ULL;
    uint64_t gc1 = (uint64_t)c1;
    uint64_t gc2 = (t >= 2) ? (uint64_t)c2 : 0ULL;
    uint64_t gc3 = (t >= 3) ? (uint64_t)v20->tok_to_cls[t3] : 0ULL;
    uint64_t gp1 = (uint64_t)v20->pos_tok[t1];
    uint64_t gp2 = (t >= 2) ? (uint64_t)p2 : 0ULL;
    uint64_t gp3 = (t >= 3) ? (uint64_t)v20->pos_tok[t3] : 0ULL;
    uint64_t gtp = (uint64_t)st->toptop;

    uint64_t s1_k[14];
    int32_t n_s1 = 0;
    s1_k[n_s1++] = (1ULL << 56) | u1;
    if (t >= 2) s1_k[n_s1++] = (2ULL << 56) | (u2 << 13) | u1;
    if (t >= 3) s1_k[n_s1++] = (3ULL << 56) | (u3 << 26) | (u2 << 13) | u1;
    if (t >= 3) s1_k[n_s1++] = (4ULL << 56) | (u3 << 13) | u1;
    if (t >= 4) s1_k[n_s1++] = (5ULL << 56) | (u4 << 13) | u1;
    s1_k[n_s1++] = (6ULL << 56) | gc1;
    if (t >= 2) s1_k[n_s1++] = (7ULL << 56) | (gc2 << 8) | gc1;
    if (t >= 3) s1_k[n_s1++] = (8ULL << 56) | (gc3 << 16) | (gc2 << 8) | gc1;
    if (t >= 3) s1_k[n_s1++] = (9ULL << 56) | (gc3 << 8) | gc1;
    if (t >= 2) s1_k[n_s1++] = (10ULL << 56) | (gc2 << 13) | u1;
    if (t >= 2) s1_k[n_s1++] = (11ULL << 56) | (u2 << 8) | gc1;
    if (t >= 3) s1_k[n_s1++] = (12ULL << 56) | (gp3 << 10) | (gp2 << 5) | gp1;
    if (st->toptop < 56u) {
        s1_k[n_s1++] = (13ULL << 56) | (gtp << 8) | gc1;
        s1_k[n_s1++] = (14ULL << 56) | (gtp << 13) | u1;
    }

    int32_t nb = 0;
    st->wrd_bkeys[nb++] = (1ULL << 56) | (u1 << 8);
    if (t >= 2) st->wrd_bkeys[nb++] = (2ULL << 56) | (u2 << 21) | (u1 << 8);
    if (t >= 3) st->wrd_bkeys[nb++] = (3ULL << 56) | (u3 << 34) | (u2 << 21) | (u1 << 8);
    if (t >= 3) st->wrd_bkeys[nb++] = (4ULL << 56) | (u3 << 21) | (u1 << 8);
    st->wrd_bkeys[nb++] = (5ULL << 56) | (gc1 << 8);
    if (t >= 2) st->wrd_bkeys[nb++] = (6ULL << 56) | (gc2 << 16) | (gc1 << 8);
    if (t >= 2) st->wrd_bkeys[nb++] = (7ULL << 56) | (gp2 << 21) | (u1 << 8);
    if (st->toptop < 56u) {
        st->wrd_bkeys[nb++] = (8ULL << 56) | (gtp << 8);
        st->wrd_bkeys[nb++] = (9ULL << 56) | (gtp << 16) | (gc1 << 8);
    }
    st->n_wrd_bk = nb;

    /* Pass-2 keys (6 Stage-1 + 6 Stage-2) */
    uint64_t p2c_k[8];
    int32_t n_p2c = 0;
    uint64_t gdt0 = (uint64_t)st->dt0, gdt1 = (uint64_t)st->dt1;
    uint64_t bs1 = (uint64_t)(v20->mh_bits[(size_t)t1 * 8u + 4u] - 128u);
    uint64_t bs2 = (t >= 2) ? (uint64_t)(v20->mh_bits[(size_t)t2 * 8u + 4u] - 128u) : 0ULL;
    uint64_t bs3 = (t >= 3) ? (uint64_t)(v20->mh_bits[(size_t)t3 * 8u + 4u] - 128u) : 0ULL;

    if (st->dt0 < 128u) p2c_k[n_p2c++] = (23ULL << 56) | (gdt0 << 13) | u1;
    if (st->dt1 < 128u) p2c_k[n_p2c++] = (24ULL << 56) | (gdt1 << 13) | u1;
    if (t >= 2 && st->dt0 < 128u) p2c_k[n_p2c++] = (25ULL << 56) | (gdt0 << 26) | (u2 << 13) | u1;
    if (t >= 2) p2c_k[n_p2c++] = (26ULL << 56) | (bs2 << 13) | u1;
    if (t >= 3) p2c_k[n_p2c++] = (27ULL << 56) | (bs3 << 13) | u1;
    if (t >= 4) p2c_k[n_p2c++] = (28ULL << 56) | ((u4 & 0x1FFFULL) << 39) | (u3 << 26) | (u2 << 13) | u1;

    int32_t np2w = 0;
    if (st->dt0 < 128u) st->p2w_bkeys[np2w++] = (31ULL << 56) | (gdt0 << 21) | (u1 << 8);
    if (st->dt1 < 128u) st->p2w_bkeys[np2w++] = (32ULL << 56) | (gdt1 << 21) | (u1 << 8);
    if (t >= 2) st->p2w_bkeys[np2w++] = (33ULL << 56) | (bs2 << 21) | (u1 << 8);
    if (t >= 2 && st->dt0 < 128u) st->p2w_bkeys[np2w++] = (34ULL << 56) | (gdt0 << 34) | (u2 << 21) | (u1 << 8);
    if (t >= 2) st->p2w_bkeys[np2w++] = (35ULL << 56) | (bs2 << 15) | (bs1 << 8);
    if (t >= 4 && np2w < 6) st->p2w_bkeys[np2w++] = (36ULL << 56) | ((u4 & 0x7FFULL) << 47) | (u3 << 34) | (u2 << 21) | (u1 << 8);
    st->n_p2w_bk = np2w;

    /* 5. Accumulate exact Frozen v20 Stage-1 int8 logits */
    memcpy(sc_cls, v20->bias_cls, (size_t)C_cls * sizeof(int32_t));
    for (int32_t j = 0; j < n_s1; j++) {
        uint32_t cid = ht_lookup(v20->ht_cls_k, v20->ht_cls_v, v20->ht_cls_mask, s1_k[j]);
        if (cid == 0xFFFFFFFFu) continue;
        const int8_t *wrow = v20->W_cls_i8 + (size_t)cid * (size_t)C_cls;
        for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += ((int32_t)wrow[c]) << 2;
    }
    for (int32_t j = 0; j < n_mh; j++) {
        const int8_t *mrow = v20->W_mh1_i8 + (size_t)st->mh_rows[j] * (size_t)C_cls;
        for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += (int32_t)mrow[c];
    }
    for (uint8_t j = 0; j < st->st_cnt; j++) {
        const int8_t *srow = v20->W_cls_st_i8 + (size_t)st->st_bits[j] * (size_t)C_cls;
        for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += ((int32_t)srow[c]) << 1;
    }
    for (int32_t j = 0; j < n_p2c; j++) {
        uint32_t pid = ht_lookup(v20->ht_p2c_k, v20->ht_p2c_v, v20->ht_p2c_mask, p2c_k[j]);
        if (pid == 0xFFFFFFFFu) continue;
        const int8_t *wrow = v20->W_p2_cls_i8 + (size_t)pid * (size_t)C_cls;
        for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += ((int32_t)wrow[c]) << 1;
    }
    if (st->ac_live < 255u && v20->W_acls_i8 != NULL) {
        const int8_t *arow = v20->W_acls_i8 + (size_t)st->ac_live * (size_t)C_cls;
        for (int32_t c = 0; c < C_cls; c++) sc_cls[c] += ((int32_t)arow[c]) << 1;
    }

    /* 5-channel echo */
    uint8_t cls_seen_ch[32], cls_e_list[32];
    int32_t n_cls_e = 0;
    for (uint8_t j = 0; j < st->e_cnt; j++) {
        uint8_t cc = v20->tok_to_cls[st->e_tok[j]], ch = st->e_ch[j];
        int found = 0;
        for (int32_t u = 0; u < n_cls_e; u++) {
            if (cls_e_list[u] == cc) { if (ch < cls_seen_ch[u]) cls_seen_ch[u] = ch; found = 1; break; }
        }
        if (!found && n_cls_e < 32) { cls_e_list[n_cls_e] = cc; cls_seen_ch[n_cls_e] = ch; n_cls_e++; }
    }
    for (int32_t u = 0; u < n_cls_e; u++) sc_cls[cls_e_list[u]] += v20->w_echo_cls[cls_seen_ch[u]];

    /* 4-head POPCNT attention */
    for (int h = 0; h < V23_N_HEADS; h++) {
        int32_t g = clamp_i32(v20->w_attn_cls[h] + (((int32_t)v20->W_gate_cls_i8[c1 * V23_N_HEADS + h]) << 1), 0, v20->attn_cls_cap[h]);
        uint8_t cnt = st->a_cnts[h];
        if (cnt == 0 || g == 0) continue;
        const uint16_t *ht = st->a_toks + h * V23_ATTN_K;
        const uint8_t  *hw = st->a_wts  + h * V23_ATTN_K;
        for (uint8_t i = 0; i < cnt; i++) sc_cls[v20->tok_to_cls[ht[i]]] += (g * (int32_t)hw[i]) >> 8;
    }
}

/* Compute exact Frozen v20 Stage-2 sc_wrd[0..Mc-1] for class `ck` */
static inline void v20_step_stage2(
    const V20FrozenCtx *v20, const V20RollingState *st,
    uint8_t c1, int32_t ck,
    int32_t *sc_wrd /* [Mc] */
) {
    uint16_t coff = v20->cls_off[ck];
    int32_t  Mc   = (int32_t)(v20->cls_off[ck + 1] - coff);
    if (Mc <= 1) { if (Mc == 1) sc_wrd[0] = 0; return; }

    memcpy(sc_wrd, v20->bias_wrd + coff, (size_t)Mc * sizeof(int32_t));
    for (int32_t j = 0; j < st->n_wrd_bk; j++) {
        uint32_t wid = ht_lookup(v20->ht_wrd_k, v20->ht_wrd_v, v20->ht_wrd_mask, st->wrd_bkeys[j] | (uint64_t)(uint8_t)ck);
        if (wid == 0xFFFFFFFFu) continue;
        const int8_t *rptr = v20->W_wrd_i8 + v20->wrd_row_off[wid];
        for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)rptr[m]) << 2;
    }
    for (int32_t j = 0; j < st->n_mh; j++) {
        const int8_t *mrow = v20->W_mh2_i8 + (size_t)st->mh_rows[j] * (size_t)v20->V + coff;
        for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += (int32_t)mrow[m];
    }
    for (uint8_t j = 0; j < st->st_cnt; j++) {
        const int8_t *srow = v20->W_wrd_st_i8 + (size_t)st->st_bits[j] * (size_t)v20->V + coff;
        for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)srow[m]) << 1;
    }
    for (int32_t j = 0; j < st->n_p2w_bk; j++) {
        uint32_t pid = ht_lookup(v20->ht_p2w_k, v20->ht_p2w_v, v20->ht_p2w_mask, st->p2w_bkeys[j] | (uint64_t)(uint8_t)ck);
        if (pid == 0xFFFFFFFFu) continue;
        const int8_t *rptr = v20->W_p2_wrd_i8 + v20->p2w_row_off[pid];
        for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)rptr[m]) << 1;
    }
    for (uint8_t j = 0; j < st->e_cnt; j++) {
        if ((int32_t)v20->tok_to_cls[st->e_tok[j]] == ck) sc_wrd[v20->tok_to_loc[st->e_tok[j]]] += v20->w_echo_wrd[st->e_ch[j]];
    }
    for (int h = 0; h < V23_N_HEADS; h++) {
        int32_t g = clamp_i32(v20->w_attn_wrd[h] + (((int32_t)v20->W_gate_wrd_i8[c1 * V23_N_HEADS + h]) << 1), 0, v20->attn_wrd_cap[h]);
        uint8_t cnt = st->a_cnts[h];
        if (cnt == 0 || g == 0) continue;
        const uint16_t *ht = st->a_toks + h * V23_ATTN_K;
        const uint8_t  *hw = st->a_wts  + h * V23_ATTN_K;
        int32_t pk = (int32_t)hw[0];
        if (pk <= 0) continue;
        for (uint8_t i = 0; i < cnt; i++) {
            if ((int32_t)v20->tok_to_cls[ht[i]] == ck) {
                int32_t w_rel = ((int32_t)hw[i] * 255) / pk;
                sc_wrd[v20->tok_to_loc[ht[i]]] += (g * w_rel) >> 8;
            }
        }
    }
}

/* Batch isolated-pair scorer: caches exact int16 frozen v20 logits for ALL response tokens! */
void score_v20_isolated_pairs_int16(
    const V20FrozenCtx *v20,
    int32_t             n_pairs,
    const uint32_t     *pair_offs,    /* [n_pairs + 1] offsets into flat_ids */
    const uint32_t     *resp_starts,  /* [n_pairs] local offset within pair where response begins */
    const uint16_t     *flat_ids,
    const uint32_t     *resp_wrd_off, /* [N_resp + 1] ragged word-logit offsets */
    int16_t            *out_cls_i16,  /* [N_resp * 256] */
    int16_t            *out_wrd_i16   /* [resp_wrd_off[N_resp]] */
) {
    V20RollingState st;
    int32_t sc_cls[256], sc_wrd[64];
    int64_t r_idx = 0;

    for (int32_t p = 0; p < n_pairs; p++) {
        uint32_t p0 = pair_offs[p];
        uint32_t p1 = pair_offs[p + 1];
        int32_t  L  = (int32_t)(p1 - p0);
        int32_t  rs = (int32_t)resp_starts[p];
        const uint16_t *seq = flat_ids + p0;

        v20_state_reset(&st);
        for (int32_t t = 1; t < L; t++) {
            v20_state_advance(v20, &st, seq, t);
            if (t < rs) continue;

            v20_step_stage1(v20, &st, seq, t, sc_cls);
            int16_t *dc = out_cls_i16 + (size_t)r_idx * 256u;
            for (int32_t c = 0; c < 256; c++) dc[c] = clamp_i16(sc_cls[c], -32000, 32000);

            uint16_t y_tok = seq[t];
            int32_t  y_c   = (int32_t)v20->tok_to_cls[y_tok];
            int32_t  Mc    = (int32_t)(v20->cls_off[y_c + 1] - v20->cls_off[y_c]);
            uint8_t  c1    = v20->tok_to_cls[seq[t - 1]];
            int16_t *dw    = out_wrd_i16 + resp_wrd_off[r_idx];
            if (Mc <= 1) {
                dw[0] = 0;
            } else {
                v20_step_stage2(v20, &st, c1, y_c, sc_wrd);
                for (int32_t m = 0; m < Mc; m++) dw[m] = clamp_i16(sc_wrd[m], -32000, 32000);
            }
            r_idx++;
        }
    }
}

/* ======================================================================================
 * 2. PASS-4E-SCOPE & PASS-4E-MODE (100% DATA-DISCOVERED, ZERO HARDCODED WORD LISTS!)
 * ====================================================================================== */

/*
 * Pure-integer Boltzmann Scope-CAM:
 *   Predicts P(inst_tok[p] ABSENT from Resp | left context in Inst, quote/list syntax).
 *   - Strong ABSENT log-odds (> +tau_forbid) -> Forbidden-CAM!
 *   - Strong PRESENT log-odds (< -tau_topic) -> Topic-CAM anchor!
 * ZERO hardcoded English words!
 */
static inline int32_t extract_scope_feats(
    const uint16_t *inst_low, int32_t inst_len, int32_t p,
    const uint8_t *is_quoted, const uint8_t *is_clause_sep, const uint8_t *is_list_sep,
    const uint8_t *mh_bits,
    uint16_t *out_f /* up to 52 bucket IDs */
) {
    int32_t nf = 0;
    uint64_t qf = (uint64_t)is_quoted[p];
    int32_t seen_list_sep = (p + 1 < inst_len && is_list_sep[p + 1]) ? 1 : 0;

    for (int32_t d = 1; d <= 16 && p - d >= 0; d++) {
        int32_t q = p - d;
        if (is_clause_sep[q]) break;
        if (is_list_sep[q]) seen_list_sep = 1;

        uint64_t w1 = (uint64_t)inst_low[q];
        uint64_t w2 = (q >= 1 && !is_clause_sep[q - 1]) ? (uint64_t)inst_low[q - 1] : 0xFFFFULL;

        if (d <= 5) {
            uint64_t db = (d <= 2) ? 0ULL : 1ULL;
            if (nf < 52) out_f[nf++] = (uint16_t)(mix64((1ULL << 40) | (qf << 32) | (db << 24) | w1) & (V23_SCOPE_BKT - 1));
            if (w2 != 0xFFFFULL && nf < 52) {
                out_f[nf++] = (uint16_t)(mix64((2ULL << 40) | (qf << 32) | (w2 << 14) | w1) & (V23_SCOPE_BKT - 1));
            }
            /* Frozen v20 multi-hot syntactic bits for compositional zero-shot phrasing generalization! */
            if (mh_bits && d <= 3 && w1 < 8192ULL) {
                const uint8_t *mb = mh_bits + (size_t)w1 * 8u;
                for (int k = 0; k < 2 && nf < 52; k++) {
                    out_f[nf++] = (uint16_t)(mix64((6ULL << 40) | (qf << 32) | (db << 16) | (uint64_t)mb[k]) & (V23_SCOPE_BKT - 1));
                }
            }
        } else if (qf || seen_list_sep) {
            /* Clause-scope propagation for quoted or comma/colon-listed forbidden targets! */
            if (nf < 52) out_f[nf++] = (uint16_t)(mix64((3ULL << 40) | (qf << 32) | w1) & (V23_SCOPE_BKT - 1));
            if (w2 != 0xFFFFULL && nf < 52) {
                out_f[nf++] = (uint16_t)(mix64((4ULL << 40) | (qf << 32) | (w2 << 14) | w1) & (V23_SCOPE_BKT - 1));
            }
        }
    }
    if (nf < 52) out_f[nf++] = (uint16_t)(mix64((5ULL << 40) | (qf << 8) | (uint64_t)seen_list_sep) & (V23_SCOPE_BKT - 1));
    return nf;
}

void train_scope_boltzmann_v23(
    int32_t         n_pairs,
    const uint32_t *inst_offs,
    const uint16_t *inst_low,
    const uint8_t  *inst_quoted,
    const uint8_t  *inst_csep,
    const uint8_t  *inst_lsep,
    const uint8_t  *inst_elig,    /* 1 if eligible target token (quoted or list/ctx target) */
    const uint8_t  *inst_absent,  /* 1 if lower_id absent from Response, 0 if present */
    const uint8_t  *mh_bits,
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
    int16_t        *W_scope,      /* [V23_SCOPE_BKT] signed log-odds (+ => ABSENT/FORBID, - => PRESENT/TOPIC) */
    int32_t        *bias_scope,   /* [1] */
    int32_t         n_epochs,
    int32_t         step_init,
    uint64_t        seed
) {
    uint64_t rng = seed ? seed : 0x517cc1b727220a95ULL;
    int32_t lmax = exp_lut_len - 1;
    uint16_t feats[56];

    for (int32_t ep = 0; ep < n_epochs; ep++) {
        int32_t step = step_init - (ep * (step_init - 2)) / (n_epochs > 1 ? (n_epochs - 1) : 1);
        if (step < 2) step = 2;
        for (int32_t pi = 0; pi < n_pairs; pi++) {
            uint32_t a = inst_offs[pi], b = inst_offs[pi + 1];
            int32_t L = (int32_t)(b - a);
            const uint16_t *il = inst_low + a;
            const uint8_t  *iq = inst_quoted + a;
            const uint8_t  *ic = inst_csep + a;
            const uint8_t  *ls = inst_lsep + a;
            const uint8_t  *el = inst_elig + a;
            const uint8_t  *ab = inst_absent + a;

            for (int32_t p = 0; p < L; p++) {
                if (!el[p]) continue;
                int32_t nf = extract_scope_feats(il, L, p, iq, ic, ls, mh_bits, feats);
                int32_t sc = *bias_scope;
                for (int32_t j = 0; j < nf; j++) sc += (int32_t)W_scope[feats[j]];

                int32_t s0 = 0, s1 = sc;
                int32_t mx = (s1 > s0) ? s1 : s0;
                int32_t g0 = mx - s0; if (g0 > lmax) g0 = lmax;
                int32_t g1 = mx - s1; if (g1 > lmax) g1 = lmax;
                uint64_t q0 = (uint64_t)(uint32_t)exp_lut[g0];
                uint64_t q1 = (uint64_t)(uint32_t)exp_lut[g1];
                uint64_t tot = q0 + q1;
                if (tot == 0ULL) continue;

                uint64_t r16 = xorshift64star(&rng) & 65535ULL;
                int32_t delta = 0;
                if (ab[p]) {
                    if (r16 * tot < (q0 << 16)) delta = step;
                } else {
                    if (r16 * tot < (q1 << 16)) delta = -step;
                }
                if (delta != 0) {
                    *bias_scope = clamp_i32(*bias_scope + delta, -512, 512);
                    for (int32_t j = 0; j < nf; j++) {
                        W_scope[feats[j]] = clamp_i16((int32_t)W_scope[feats[j]] + delta, -508, 508);
                    }
                }
            }
        }
    }
    apply_l1_shrink_v23(W_scope, V23_SCOPE_BKT, 1);
}

void score_scope_batch_v23(
    int32_t         n_pairs,
    const uint32_t *inst_offs,
    const uint16_t *inst_low,
    const uint8_t  *inst_quoted,
    const uint8_t  *inst_csep,
    const uint8_t  *inst_lsep,
    const uint8_t  *mh_bits,
    const int8_t   *W_scope_i8,
    int32_t         bias_scope,
    int32_t        *out_scores /* [inst_offs[n_pairs]] */
) {
    uint16_t feats[56];
    for (int32_t pi = 0; pi < n_pairs; pi++) {
        uint32_t a = inst_offs[pi], b = inst_offs[pi + 1];
        int32_t L = (int32_t)(b - a);
        const uint16_t *il = inst_low + a;
        const uint8_t  *iq = inst_quoted + a;
        const uint8_t  *ic = inst_csep + a;
        const uint8_t  *ls = inst_lsep + a;
        for (int32_t p = 0; p < L; p++) {
            int32_t nf = extract_scope_feats(il, L, p, iq, ic, ls, mh_bits, feats);
            int32_t sc = bias_scope;
            for (int32_t j = 0; j < nf; j++) sc += ((int32_t)W_scope_i8[feats[j]]) << 2;
            out_scores[a + (uint32_t)p] = sc;
        }
    }
}

/* Generic hashed bag-of-unigrams+bigrams+trigrams Boltzmann extractor for Ban-Tok & Mode! */
static inline int32_t extract_inst_bag_feats(
    const uint16_t *inst_low, int32_t L, uint8_t has_ctx,
    uint16_t *out_f, int32_t max_f, uint32_t mask
) {
    int32_t nf = 0;
    if (nf < max_f) out_f[nf++] = (uint16_t)(mix64((9ULL << 40) | (uint64_t)has_ctx) & mask);
    for (int32_t i = 0; i < L && nf < max_f; i++) {
        uint64_t w1 = (uint64_t)inst_low[i];
        out_f[nf++] = (uint16_t)(mix64((1ULL << 40) | w1) & mask);
        if (i + 1 < L && nf < max_f) {
            uint64_t w2 = (uint64_t)inst_low[i + 1];
            out_f[nf++] = (uint16_t)(mix64((2ULL << 40) | (w1 << 14) | w2) & mask);
            if (i + 2 < L && nf < max_f) {
                uint64_t w3 = (uint64_t)inst_low[i + 2];
                out_f[nf++] = (uint16_t)(mix64((3ULL << 40) | (w1 << 28) | (w2 << 14) | w3) & mask);
            }
        }
    }
    return nf;
}

/* Multi-class Boltzmann classifier over Instruction bag-of-ngrams (for mode_list / target_items / target_sents) */
void train_inst_multiclass_boltzmann_v23(
    int32_t         n_pairs,
    int32_t         n_classes,
    const uint32_t *inst_offs,
    const uint16_t *inst_low,
    const uint8_t  *has_ctx,
    const uint8_t  *labels,
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
    int16_t        *W,        /* [V23_MODE_BKT * n_classes] */
    int32_t        *bias,     /* [n_classes] */
    int32_t         n_epochs,
    int32_t         step_init,
    uint64_t        seed
) {
    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;
    int32_t lmax = exp_lut_len - 1;
    uint16_t feats[240];
    int32_t sc[16], qv[16], neg[16];

    for (int32_t ep = 0; ep < n_epochs; ep++) {
        int32_t step = step_init - (ep * (step_init - 2)) / (n_epochs > 1 ? (n_epochs - 1) : 1);
        if (step < 2) step = 2;
        for (int32_t pi = 0; pi < n_pairs; pi++) {
            uint32_t a = inst_offs[pi], b = inst_offs[pi + 1];
            int32_t nf = extract_inst_bag_feats(inst_low + a, (int32_t)(b - a), has_ctx[pi], feats, 240, V23_MODE_BKT - 1);
            int32_t y = (int32_t)labels[pi];
            if (y < 0 || y >= n_classes) continue;

            for (int32_t c = 0; c < n_classes; c++) sc[c] = bias[c];
            for (int32_t j = 0; j < nf; j++) {
                const int16_t *wr = W + (size_t)feats[j] * (size_t)n_classes;
                for (int32_t c = 0; c < n_classes; c++) sc[c] += (int32_t)wr[c];
            }
            int32_t mx = sc[0];
            for (int32_t c = 1; c < n_classes; c++) if (sc[c] > mx) mx = sc[c];
            uint64_t tot = 0;
            for (int32_t c = 0; c < n_classes; c++) {
                int32_t g = mx - sc[c]; if (g > lmax) g = lmax;
                qv[c] = exp_lut[g]; tot += (uint64_t)qv[c];
            }
            if (tot == 0ULL) continue;
            int32_t do_pos = 0, n_neg = 0;
            for (int32_t c = 0; c < n_classes; c++) {
                uint64_t r16 = xorshift64star(&rng) & 65535ULL;
                uint64_t lhs = r16 * tot, rhs = ((uint64_t)(uint32_t)qv[c]) << 16;
                if (c == y) { if (lhs >= rhs) do_pos = 1; }
                else if (lhs < rhs) neg[n_neg++] = c;
            }
            if (do_pos || n_neg > 0) {
                if (do_pos) bias[y] = clamp_i32(bias[y] + step, -1024, 1024);
                for (int32_t ni = 0; ni < n_neg; ni++) bias[neg[ni]] = clamp_i32(bias[neg[ni]] - step, -1024, 1024);
                for (int32_t j = 0; j < nf; j++) {
                    int16_t *wr = W + (size_t)feats[j] * (size_t)n_classes;
                    if (do_pos) wr[y] = clamp_i16((int32_t)wr[y] + step, -508, 508);
                    for (int32_t ni = 0; ni < n_neg; ni++) wr[neg[ni]] = clamp_i16((int32_t)wr[neg[ni]] - step, -508, 508);
                }
            }
        }
    }
    apply_l1_shrink_v23(W, (uint64_t)V23_MODE_BKT * (uint64_t)n_classes, 1);
}

void predict_inst_multiclass_v23(
    int32_t         n_pairs,
    int32_t         n_classes,
    const uint32_t *inst_offs,
    const uint16_t *inst_low,
    const uint8_t  *has_ctx,
    const int8_t   *W_i8,
    const int32_t  *bias,
    int32_t        *out_scores /* [n_pairs * n_classes] */
) {
    uint16_t feats[240];
    for (int32_t pi = 0; pi < n_pairs; pi++) {
        uint32_t a = inst_offs[pi], b = inst_offs[pi + 1];
        int32_t nf = extract_inst_bag_feats(inst_low + a, (int32_t)(b - a), has_ctx[pi], feats, 240, V23_MODE_BKT - 1);
        int32_t *sc = out_scores + (size_t)pi * (size_t)n_classes;
        for (int32_t c = 0; c < n_classes; c++) sc[c] = bias[c];
        for (int32_t j = 0; j < nf; j++) {
            const int8_t *wr = W_i8 + (size_t)feats[j] * (size_t)n_classes;
            for (int32_t c = 0; c < n_classes; c++) sc[c] += ((int32_t)wr[c]) << 2;
        }
    }
}

/* Class-balanced multi-label binary Boltzmann trainer for global ban-tokens (comma, lowercase, no-repeat) */
void train_ban_tok_boltzmann_v23(
    int32_t         n_pairs,
    int32_t         n_k,
    const uint32_t *inst_offs,
    const uint16_t *inst_low,
    const uint8_t  *has_ctx,
    const uint8_t  *y_mat,     /* [n_pairs * n_k], 1=banned/active, 0=not, 255=ignore */
    const int32_t  *exp_lut,
    int32_t         exp_lut_len,
    int16_t        *W_ban,     /* [V23_BAN_BKT * n_k] */
    int32_t        *bias_ban,  /* [n_k] */
    int32_t         n_epochs,
    int32_t         step_init,
    uint64_t        seed
) {
    uint64_t rng = seed ? seed : 0x243f6a8885a308d3ULL;
    int32_t lmax = exp_lut_len - 1;
    uint16_t feats[240];

    for (int32_t ep = 0; ep < n_epochs; ep++) {
        int32_t step = step_init - (ep * (step_init - 2)) / (n_epochs > 1 ? (n_epochs - 1) : 1);
        if (step < 2) step = 2;
        for (int32_t pi = 0; pi < n_pairs; pi++) {
            uint32_t a = inst_offs[pi], b = inst_offs[pi + 1];
            int32_t nf = extract_inst_bag_feats(inst_low + a, (int32_t)(b - a), has_ctx[pi], feats, 240, V23_BAN_BKT - 1);
            const uint8_t *yr = y_mat + (size_t)pi * (size_t)n_k;

            for (int32_t k = 0; k < n_k; k++) {
                if (yr[k] == 255u) continue;
                int32_t sc = bias_ban[k];
                for (int32_t j = 0; j < nf; j++) sc += (int32_t)W_ban[(size_t)feats[j] * (size_t)n_k + (size_t)k];
                int32_t mx = (sc > 0) ? sc : 0;
                int32_t g0 = mx;      if (g0 > lmax) g0 = lmax;
                int32_t g1 = mx - sc; if (g1 > lmax) g1 = lmax;
                uint64_t q0 = (uint64_t)(uint32_t)exp_lut[g0];
                uint64_t q1 = (uint64_t)(uint32_t)exp_lut[g1];
                uint64_t tot = q0 + q1;
                if (tot == 0ULL) continue;
                uint64_t r16 = xorshift64star(&rng) & 65535ULL;
                int32_t delta = 0;
                /* Class-balanced positive boost (3x) so rare prohibition constraints don't get drowned by 96% y=0! */
                if (yr[k]) { if (r16 * tot < (q0 << 16)) delta = step * 3; }
                else       { if (r16 * tot < (q1 << 16)) delta = -step; }
                if (delta != 0) {
                    bias_ban[k] = clamp_i32(bias_ban[k] + (yr[k] ? step : -step), -768, 768);
                    for (int32_t j = 0; j < nf; j++) {
                        size_t idx = (size_t)feats[j] * (size_t)n_k + (size_t)k;
                        W_ban[idx] = clamp_i16((int32_t)W_ban[idx] + delta, -508, 508);
                    }
                }
            }
        }
    }
    apply_l1_shrink_v23(W_ban, (uint64_t)V23_BAN_BKT * (uint64_t)n_k, 1);
}

void predict_ban_tok_v23(
    int32_t         n_pairs,
    int32_t         n_k,
    const uint32_t *inst_offs,
    const uint16_t *inst_low,
    const uint8_t  *has_ctx,
    const int8_t   *W_ban_i8,
    const int32_t  *bias_ban,
    int32_t        *out_scores /* [n_pairs * n_k] */
) {
    uint16_t feats[240];
    for (int32_t pi = 0; pi < n_pairs; pi++) {
        uint32_t a = inst_offs[pi], b = inst_offs[pi + 1];
        int32_t nf = extract_inst_bag_feats(inst_low + a, (int32_t)(b - a), has_ctx[pi], feats, 240, V23_BAN_BKT - 1);
        int32_t *sc = out_scores + (size_t)pi * (size_t)n_k;
        for (int32_t k = 0; k < n_k; k++) sc[k] = bias_ban[k];
        for (int32_t j = 0; j < nf; j++) {
            const int8_t *wr = W_ban_i8 + (size_t)feats[j] * (size_t)n_k;
            for (int32_t k = 0; k < n_k; k++) sc[k] += ((int32_t)wr[k]) << 2;
        }
    }
}

/* ======================================================================================
 * 3. PURE-INTEGER SENTENCE-PROGRESS, SYNTACTIC-SKELETON & TOPIC-COVERAGE STATE (S_gen)
 * ====================================================================================== */

typedef struct {
    int32_t  resp_pos;
    int32_t  sent_pos;
    int32_t  line_pos;
    int32_t  resp_sent_cnt;
    int32_t  list_item_cnt;
    uint8_t  in_list_line;
    uint8_t  quote_par;
    uint8_t  paren_par;
    uint8_t  prev_is_se;
    uint8_t  prev_is_nl;
    uint8_t  mode_list;      /* 0=prose, 1=numbered, 2=bulleted */
    uint8_t  target_items;   /* 0=free, 2..6 */
    uint8_t  target_sents;   /* 0=free, 1..4 */
    uint8_t  has_ctx;
    uint8_t  inst_head_cls;
    uint8_t  sent_pos_bkt;
    uint8_t  resp_pos_bkt;
    uint64_t sent_cls_bloom; /* 64-bit syntactic-skeleton occupancy of current sentence */

    /* Prompt Topic-CAM anchors & dynamic coverage */
    uint16_t inst_a[V23_MAX_INST_A];
    uint8_t  inst_cov[V23_MAX_INST_A];
    int32_t  n_inst_a;

    uint16_t ctx_a[V23_MAX_CTX_A];
    uint8_t  ctx_cov[V23_MAX_CTX_A];
    int32_t  n_ctx_a;

    uint64_t q_inst_d0, q_inst_d1; int32_t q_inst_pop;
    uint64_t q_ctx_d0,  q_ctx_d1;  int32_t q_ctx_pop;
} GenStateV23;

static inline uint8_t bkt_resp_pos(int32_t x) {
    if (x == 0) return 0;
    if (x <= 2) return 1;
    if (x <= 6) return 2;
    if (x <= 14) return 3;
    if (x <= 29) return 4;
    if (x <= 54) return 5;
    if (x <= 84) return 6;
    return 7;
}

static inline uint8_t bkt_sent_pos(int32_t x) {
    if (x == 0) return 0;
    if (x <= 2) return 1;
    if (x <= 5) return 2;
    if (x <= 9) return 3;
    if (x <= 15) return 4;
    if (x <= 23) return 5;
    if (x <= 35) return 6;
    return 7;
}

static inline void recompute_anchor_qdoc(
    const uint64_t *sig_doc,
    const uint16_t *anchors, const uint8_t *cov, int32_t n_a,
    uint64_t *out_d0, uint64_t *out_d1, int32_t *out_pop
) {
    uint8_t cnt[128];
    memset(cnt, 0, sizeof(cnt));
    int32_t n_act = 0;
    for (int32_t i = 0; i < n_a; i++) {
        if (cov[i]) continue;
        uint16_t w = anchors[i];
        uint64_t d0 = sig_doc[(size_t)w * 2], d1 = sig_doc[(size_t)w * 2 + 1];
        if ((d0 | d1) == 0ULL) continue;
        n_act++;
        while (d0) { int b = __builtin_ctzll(d0); d0 &= d0 - 1; cnt[b]++; }
        while (d1) { int b = __builtin_ctzll(d1); d1 &= d1 - 1; cnt[64 + b]++; }
    }
    if (n_act == 0) { *out_d0 = 0; *out_d1 = 0; *out_pop = 0; return; }
    uint8_t thr = (n_act >= 5) ? 2 : 1;
    uint64_t q0 = 0, q1 = 0;
    for (int b = 0; b < 64; b++) {
        if (cnt[b] >= thr)      q0 |= (1ULL << b);
        if (cnt[64 + b] >= thr) q1 |= (1ULL << b);
    }
    *out_d0 = q0; *out_d1 = q1; *out_pop = pop128(q0, q1);
}

static inline void gen_state_init(
    GenStateV23 *gs,
    const uint64_t *sig_doc,
    uint8_t mode_list, uint8_t target_items, uint8_t target_sents,
    uint8_t has_ctx, uint8_t inst_head_cls,
    const uint16_t *inst_a, int32_t n_inst_a,
    const uint16_t *ctx_a,  int32_t n_ctx_a
) {
    memset(gs, 0, sizeof(*gs));
    gs->mode_list     = mode_list;
    gs->target_items  = target_items;
    gs->target_sents  = target_sents;
    gs->has_ctx       = has_ctx;
    gs->inst_head_cls = inst_head_cls;
    gs->prev_is_nl    = 1;
    gs->n_inst_a = (n_inst_a > V23_MAX_INST_A) ? V23_MAX_INST_A : n_inst_a;
    for (int32_t i = 0; i < gs->n_inst_a; i++) gs->inst_a[i] = inst_a[i];
    gs->n_ctx_a  = (n_ctx_a > V23_MAX_CTX_A) ? V23_MAX_CTX_A : n_ctx_a;
    for (int32_t i = 0; i < gs->n_ctx_a; i++) gs->ctx_a[i] = ctx_a[i];
    recompute_anchor_qdoc(sig_doc, gs->inst_a, gs->inst_cov, gs->n_inst_a, &gs->q_inst_d0, &gs->q_inst_d1, &gs->q_inst_pop);
    recompute_anchor_qdoc(sig_doc, gs->ctx_a,  gs->ctx_cov,  gs->n_ctx_a,  &gs->q_ctx_d0,  &gs->q_ctx_d1,  &gs->q_ctx_pop);
}

/* Update GenStateV23 after emitting response token `tok` */
static inline void gen_state_step(
    GenStateV23 *gs, uint16_t tok,
    const uint8_t  *tok_to_cls,
    const uint16_t *lower_id,
    const uint64_t *sig_doc,
    const uint8_t  *sent_end_tok,   /* data-discovered sentence terminators */
    const uint8_t  *list_start_tok, /* pure-syntax digit/bullet tokens */
    uint16_t        nl_id,
    uint16_t        quote_id,
    uint16_t        lparen_id,
    uint16_t        rparen_id
) {
    int32_t was_line_start = (gs->line_pos == 0);
    if (tok == nl_id) {
        if (gs->line_pos >= 3 && !gs->prev_is_se && !gs->in_list_line) {
            /* Line ended without punct */
        }
        gs->line_pos = 0;
        gs->in_list_line = 0;
        gs->prev_is_nl = 1;
        gs->prev_is_se = 0;
    } else {
        if (was_line_start && list_start_tok[tok]) {
            gs->in_list_line = 1;
            if (gs->list_item_cnt < 7) gs->list_item_cnt++;
            gs->sent_pos = 0;
            gs->sent_cls_bloom = 0ULL;
        }
        gs->line_pos++;
        gs->prev_is_nl = 0;
        if (sent_end_tok[tok] && gs->sent_pos >= 2) {
            if (gs->resp_sent_cnt < 7) gs->resp_sent_cnt++;
            gs->sent_pos = 0;
            gs->sent_cls_bloom = 0ULL;
            gs->prev_is_se = 1;
        } else {
            gs->sent_pos++;
            gs->prev_is_se = 0;
            uint8_t cb = tok_to_cls[tok] >> 2;
            gs->sent_cls_bloom |= (1ULL << cb);
        }
    }
    if (tok == quote_id) gs->quote_par ^= 1u;
    if (tok == lparen_id) gs->paren_par = 1u;
    else if (tok == rparen_id) gs->paren_par = 0u;

    gs->resp_pos++;
    gs->resp_pos_bkt = bkt_resp_pos(gs->resp_pos);
    gs->sent_pos_bkt = bkt_sent_pos(gs->sent_pos);

    /* Dynamic Topic-CAM coverage decay (exact lower_id OR strong 128-bit POPCNT semantic match!) */
    uint16_t tlow = lower_id[tok];
    uint64_t td0 = sig_doc[(size_t)tok * 2], td1 = sig_doc[(size_t)tok * 2 + 1];
    int32_t  tdp = pop128(td0, td1);
    int chg_i = 0, chg_c = 0;
    for (int32_t i = 0; i < gs->n_inst_a; i++) {
        if (gs->inst_cov[i]) continue;
        uint16_t a = gs->inst_a[i];
        if (lower_id[a] == tlow) { gs->inst_cov[i] = 1; chg_i = 1; continue; }
        if (tdp > 0) {
            uint64_t ad0 = sig_doc[(size_t)a * 2], ad1 = sig_doc[(size_t)a * 2 + 1];
            if (dice_128(td0, td1, tdp, ad0, ad1, pop128(ad0, ad1)) >= 84) {
                gs->inst_cov[i] = 1; chg_i = 1;
            }
        }
    }
    for (int32_t i = 0; i < gs->n_ctx_a; i++) {
        if (gs->ctx_cov[i]) continue;
        uint16_t a = gs->ctx_a[i];
        if (lower_id[a] == tlow) { gs->ctx_cov[i] = 1; chg_c = 1; continue; }
        if (tdp > 0) {
            uint64_t ad0 = sig_doc[(size_t)a * 2], ad1 = sig_doc[(size_t)a * 2 + 1];
            if (dice_128(td0, td1, tdp, ad0, ad1, pop128(ad0, ad1)) >= 84) {
                gs->ctx_cov[i] = 1; chg_c = 1;
            }
        }
    }
    if (chg_i) recompute_anchor_qdoc(sig_doc, gs->inst_a, gs->inst_cov, gs->n_inst_a, &gs->q_inst_d0, &gs->q_inst_d1, &gs->q_inst_pop);
    if (chg_c) recompute_anchor_qdoc(sig_doc, gs->ctx_a,  gs->ctx_cov,  gs->n_ctx_a,  &gs->q_ctx_d0,  &gs->q_ctx_d1,  &gs->q_ctx_pop);
}

/* Pack 128-bit pure-integer structural state into ~14 active bit IDs in [0..127] */
static inline int32_t gather_gen_state_bits(const GenStateV23 *gs, uint8_t c1, uint8_t *out_bits) {
    int32_t n = 0;
    out_bits[n++] = gs->resp_pos_bkt;                     /* 0..7 */
    out_bits[n++] = (uint8_t)(8 + gs->sent_pos_bkt);      /* 8..15 */
    out_bits[n++] = (uint8_t)(16 + (gs->resp_sent_cnt & 7));  /* 16..23 */
    out_bits[n++] = (uint8_t)(24 + (gs->list_item_cnt & 7));  /* 24..31 */
    out_bits[n++] = (uint8_t)(32 + (gs->mode_list % 3));  /* 32..34 */

    uint8_t ti_rel = 0;
    if (gs->target_items > 0) {
        if (gs->list_item_cnt < (int32_t)gs->target_items) ti_rel = 1;
        else if (gs->list_item_cnt == (int32_t)gs->target_items) ti_rel = 2;
        else ti_rel = 3;
    }
    out_bits[n++] = (uint8_t)(35 + ti_rel);               /* 35..38 */

    uint8_t ts_rel = 0;
    if (gs->target_sents > 0) {
        if (gs->resp_sent_cnt < (int32_t)gs->target_sents) ts_rel = 1;
        else if (gs->resp_sent_cnt == (int32_t)gs->target_sents) ts_rel = 2;
        else ts_rel = 3;
    }
    out_bits[n++] = (uint8_t)(39 + ts_rel);               /* 39..42 */

    /* Topic coverage ratio bucket */
    int32_t tot_a = gs->n_inst_a + (gs->n_ctx_a > 8 ? 8 : gs->n_ctx_a);
    int32_t cov_a = 0;
    for (int32_t i = 0; i < gs->n_inst_a; i++) cov_a += gs->inst_cov[i];
    for (int32_t i = 0; i < gs->n_ctx_a && i < 8; i++) cov_a += gs->ctx_cov[i];
    uint8_t cov_b = 0;
    if (tot_a > 0) {
        if (cov_a == 0) cov_b = 0;
        else if (cov_a * 2 < tot_a) cov_b = 1;
        else if (cov_a < tot_a) cov_b = 2;
        else cov_b = 3;
    }
    out_bits[n++] = (uint8_t)(43 + cov_b);                /* 43..46 */

    if (gs->has_ctx)      out_bits[n++] = 47;
    if (gs->in_list_line) out_bits[n++] = 48;
    if (gs->quote_par)    out_bits[n++] = 49;
    if (gs->paren_par)    out_bits[n++] = 50;
    if (gs->prev_is_se)   out_bits[n++] = 51;
    if (gs->prev_is_nl)   out_bits[n++] = 52;

    uint8_t lpb = (gs->line_pos == 0) ? 0 : ((gs->line_pos <= 3) ? 1 : 2);
    out_bits[n++] = (uint8_t)(53 + lpb);                  /* 53..55 */

    if (gs->mode_list == 1 && gs->prev_is_nl) {
        int32_t nxt_num = gs->list_item_cnt;
        if (nxt_num > 7) nxt_num = 7;
        out_bits[n++] = (uint8_t)(56 + nxt_num);          /* 56..63: exact next list item number! */
    }

    /* 8 coarse syntactic-skeleton occupancy bits of current sentence (64..71) */
    for (int g = 0; g < 8; g++) {
        if ((gs->sent_cls_bloom >> (g * 8)) & 0xFFULL) {
            if (n < 28) out_bits[n++] = (uint8_t)(64 + g);
        }
    }

    /* 32 sentence-length x previous-concept closure conjunctions (72..103) */
    uint8_t sp_c = (gs->sent_pos_bkt >> 1) & 3u;
    uint8_t c1_c = (c1 >> 5) & 7u;
    if (n < 28) out_bits[n++] = (uint8_t)(72 + (sp_c << 3) + c1_c);

    /* 24 mode x boundary x target-done conjunctions (104..127) */
    uint8_t m_conj = (uint8_t)((gs->mode_list % 3) * 8 + (gs->prev_is_nl ? 4 : 0) + (gs->prev_is_se ? 2 : 0) + ((ti_rel >= 2 || ts_rel >= 2) ? 1 : 0));
    if (n < 28) out_bits[n++] = (uint8_t)(104 + m_conj);

    return n;
}

static inline uint8_t pack_mode_sig(const GenStateV23 *gs) {
    /* Packs mode_list (0..2), has_ctx (0..1), sent_pos_bkt (0..7) into [0..47] */
    return (uint8_t)((gs->mode_list % 3) * 16 + (gs->has_ctx ? 8 : 0) + (gs->sent_pos_bkt & 7));
}

/* ======================================================================================
 * 4. PASS-4E STRUCT (SUPPORTS BOTH DENSE INT8 AND PRUNED CSR INT8!)
 * ====================================================================================== */

typedef struct {
    int32_t         V;
    int32_t         C_cls;
    int32_t         is_sparse;
    int32_t         use_v20;
    int32_t         use_struct;
    int32_t         use_xattn;
    int32_t         use_p4b;

    /* Pass-4E-A hash tables */
    const uint64_t *ht_c1_k;   const uint32_t *ht_c1_v;   uint64_t ht_c1_mask;
    const uint64_t *ht_w1_k;   const uint32_t *ht_w1_v;   uint64_t ht_w1_mask;
    /* Pass-4E-B hash tables */
    const uint64_t *ht_c2_k;   const uint32_t *ht_c2_v;   uint64_t ht_c2_mask;
    const uint64_t *ht_w2_k;   const uint32_t *ht_w2_v;   uint64_t ht_w2_mask;

    /* Dense int8 weights (used when is_sparse == 0) */
    const int8_t   *W_c1_i8;
    const int8_t   *W_mh1_i8;
    const int8_t   *W_st1_i8;
    const int8_t   *W_ih_i8;
    const int8_t   *W_c2_i8;
    const int8_t   *W_w1_i8;   const uint64_t *w1_row_off;
    const int8_t   *W_mh2_i8;
    const int8_t   *W_st2_i8;
    const int8_t   *W_w2_i8;   const uint64_t *w2_row_off;

    /* Sparse CSR int8 weights (used when is_sparse == 1) */
    const uint32_t *c1_rp;  const uint8_t *c1_ci;  const int8_t *c1_vi8;
    const uint32_t *m1_rp;  const uint8_t *m1_ci;  const int8_t *m1_vi8;
    const uint32_t *s1_rp;  const uint8_t *s1_ci;  const int8_t *s1_vi8;
    const uint32_t *ih_rp;  const uint8_t *ih_ci;  const int8_t *ih_vi8;
    const uint32_t *c2_rp;  const uint8_t *c2_ci;  const int8_t *c2_vi8;
    const uint32_t *w1_rp;  const uint8_t *w1_ci;  const int8_t *w1_vi8;
    const uint32_t *m2_rp;  const uint8_t *m2_ci;  const int8_t *m2_vi8;
    const uint32_t *s2_rp;  const uint8_t *s2_ci;  const int8_t *s2_vi8;
    const uint32_t *w2_rp;  const uint8_t *w2_ci;  const int8_t *w2_vi8;

    /* Biases & Cross-Attention / POPCNT Paraphrase gates */
    const int32_t  *bias_c1;
    const int32_t  *bias_w1;
    const int32_t  *w_xcls;          /* [4] */
    const int8_t   *W_xgate_cls_i8;  /* [256 * 4] << 1 */
    const int32_t  *xcls_cap;        /* [4] */
    const int32_t  *w_xwrd;          /* [4] (0=inst_exact, 1=ctx_exact, 2=inst_popcnt_para, 3=ctx_popcnt_para) */
    const int8_t   *W_xgate_wrd_i8;  /* [256 * 4] << 1 */
    const int32_t  *xwrd_cap;        /* [4] */

    /* Auxiliary token tables */
    const uint16_t *lower_id;
    const uint8_t  *sent_end_tok;
    const uint8_t  *list_start_tok;
    uint16_t        quote_id;
    uint16_t        lparen_id;
    uint16_t        rparen_id;
    uint16_t        pad1;
} Pass4ECtx;

static inline int32_t build_p4a_s1_keys(
    const uint16_t *seq, int32_t t, const uint8_t *tok_to_cls,
    uint8_t mode_sig, int32_t use_struct, uint64_t *out_k
) {
    int32_t n = 0;
    if (t < 1) return 0;
    uint64_t u1 = (uint64_t)seq[t - 1];
    uint64_t c1 = (uint64_t)tok_to_cls[seq[t - 1]];
    out_k[n++] = (1ULL << 56) | u1;
    if (t >= 2) {
        uint64_t u2 = (uint64_t)seq[t - 2];
        uint64_t c2 = (uint64_t)tok_to_cls[seq[t - 2]];
        out_k[n++] = (2ULL << 56) | (u2 << 13) | u1;
        out_k[n++] = (4ULL << 56) | (c2 << 8) | c1;
        if (t >= 3) {
            uint64_t u3 = (uint64_t)seq[t - 3];
            uint64_t c3 = (uint64_t)tok_to_cls[seq[t - 3]];
            out_k[n++] = (3ULL << 56) | (u3 << 26) | (u2 << 13) | u1;
            out_k[n++] = (5ULL << 56) | (c3 << 16) | (c2 << 8) | c1;
        }
    }
    if (use_struct) {
        out_k[n++] = (6ULL << 56) | ((uint64_t)mode_sig << 13) | u1;
    }
    return n;
}

static inline int32_t build_p4a_s2_bkeys(
    const uint16_t *seq, int32_t t, const uint8_t *tok_to_cls,
    uint8_t mode_sig, int32_t use_struct, uint64_t *out_bk
) {
    int32_t n = 0;
    if (t < 1) return 0;
    uint64_t u1 = (uint64_t)seq[t - 1];
    out_bk[n++] = (1ULL << 56) | (u1 << 8);
    if (t >= 2) {
        uint64_t u2 = (uint64_t)seq[t - 2];
        uint64_t c2 = (uint64_t)tok_to_cls[seq[t - 2]];
        out_bk[n++] = (2ULL << 56) | (u2 << 21) | (u1 << 8);
        out_bk[n++] = (3ULL << 56) | (c2 << 21) | (u1 << 8);
    }
    if (use_struct) {
        out_bk[n++] = (4ULL << 56) | ((uint64_t)mode_sig << 21) | (u1 << 8);
    }
    return n;
}

static inline int32_t build_p4b_s1_keys(
    const uint16_t *seq, int32_t t, const uint8_t *tok_to_cls,
    const GenStateV23 *gs, uint64_t *out_k
) {
    int32_t n = 0;
    if (t < 1) return 0;
    uint64_t u1 = (uint64_t)seq[t - 1];
    uint64_t c1 = (uint64_t)tok_to_cls[seq[t - 1]];
    if (t >= 2) {
        uint64_t c2 = (uint64_t)tok_to_cls[seq[t - 2]];
        out_k[n++] = (11ULL << 56) | ((uint64_t)gs->sent_pos_bkt << 16) | (c2 << 8) | c1;
    }
    out_k[n++] = (12ULL << 56) | ((uint64_t)(gs->mode_list % 3) << 16) | ((uint64_t)(gs->list_item_cnt & 7) << 13) | u1;
    out_k[n++] = (13ULL << 56) | ((uint64_t)gs->resp_pos_bkt << 16) | ((uint64_t)gs->inst_head_cls << 8) | c1;
    if (t >= 3) {
        uint64_t u3 = (uint64_t)seq[t - 3];
        out_k[n++] = (14ULL << 56) | (u3 << 13) | u1;
    }
    return n;
}

static inline int32_t build_p4b_s2_bkeys(
    const uint16_t *seq, int32_t t, const GenStateV23 *gs, uint64_t *out_bk
) {
    int32_t n = 0;
    if (t < 1) return 0;
    uint64_t u1 = (uint64_t)seq[t - 1];
    out_bk[n++] = (21ULL << 56) | ((uint64_t)gs->sent_pos_bkt << 21) | (u1 << 8);
    out_bk[n++] = (22ULL << 56) | ((uint64_t)(gs->mode_list % 3) << 21) | (u1 << 8);
    if (t >= 3) {
        uint64_t u2 = (uint64_t)seq[t - 2];
        uint64_t u3 = (uint64_t)seq[t - 3];
        out_bk[n++] = (23ULL << 56) | (u3 << 34) | (u2 << 21) | (u1 << 8);
    }
    return n;
}

/* ======================================================================================
 * 5. PASS-4E-A RESIDUAL BOLTZMANN TRAINER (ATOP FROZEN v20 INT16 LOGITS)
 * ====================================================================================== */

/* Helper: add Prompt Cross-Attention Stage-1 votes + track active classes per channel */
static inline void gather_xcls_channels(
    const GenStateV23 *gs, const uint8_t *tok_to_cls,
    uint8_t ch_cls[4][32], int32_t ch_cnt[4]
) {
    uint8_t seen[4][256];
    memset(seen, 0, sizeof(seen));
    ch_cnt[0] = ch_cnt[1] = ch_cnt[2] = ch_cnt[3] = 0;

    for (int32_t i = 0; i < gs->n_inst_a; i++) {
        int ch = gs->inst_cov[i] ? 2 : 0;
        uint8_t cc = tok_to_cls[gs->inst_a[i]];
        if (cc >= 24 && !seen[ch][cc] && ch_cnt[ch] < 32) {
            seen[ch][cc] = 1; ch_cls[ch][ch_cnt[ch]++] = cc;
        }
    }
    for (int32_t i = 0; i < gs->n_ctx_a; i++) {
        int ch = gs->ctx_cov[i] ? 3 : 1;
        uint8_t cc = tok_to_cls[gs->ctx_a[i]];
        if (cc >= 24 && !seen[ch][cc] && ch_cnt[ch] < 32) {
            seen[ch][cc] = 1; ch_cls[ch][ch_cnt[ch]++] = cc;
        }
    }
}

/* Helper: compute Stage-2 Prompt Cross-Attn + POPCNT Paraphrase features for class `ck` */
static inline void compute_xwrd_channels(
    const GenStateV23 *gs, const V20FrozenCtx *v20, int32_t ck,
    uint8_t ch_wt[4][64] /* Q8 [0..255] weight per local member m in 0..Mc-1 */
) {
    uint16_t coff = v20->cls_off[ck];
    int32_t  Mc   = (int32_t)(v20->cls_off[ck + 1] - coff);
    for (int ch = 0; ch < 4; ch++) memset(ch_wt[ch], 0, (size_t)Mc);
    if (ck < 24 || Mc <= 1) return;

    /* Ch 0: Uncovered Inst exact word */
    for (int32_t i = 0; i < gs->n_inst_a; i++) {
        if (gs->inst_cov[i]) continue;
        uint16_t w = gs->inst_a[i];
        if ((int32_t)v20->tok_to_cls[w] == ck) ch_wt[0][v20->tok_to_loc[w]] = 255u;
    }
    /* Ch 1: Uncovered Ctx exact word */
    for (int32_t i = 0; i < gs->n_ctx_a; i++) {
        if (gs->ctx_cov[i]) continue;
        uint16_t w = gs->ctx_a[i];
        if ((int32_t)v20->tok_to_cls[w] == ck) ch_wt[1][v20->tok_to_loc[w]] = 255u;
    }
    /* Ch 2 & 3: 128-bit hardware-POPCNT Semantic Paraphrase Pull (non-verbatim synonyms/concepts!) */
    if (gs->q_inst_pop > 0 || gs->q_ctx_pop > 0) {
        for (int32_t m = 0; m < Mc; m++) {
            uint16_t w = v20->cls_members[coff + m];
            uint64_t d0 = v20->sig_doc[(size_t)w * 2], d1 = v20->sig_doc[(size_t)w * 2 + 1];
            int32_t  dp = pop128(d0, d1);
            if (dp == 0) continue;
            if (gs->q_inst_pop > 0 && ch_wt[0][m] == 0) {
                int32_t dm = dice_128(gs->q_inst_d0, gs->q_inst_d1, gs->q_inst_pop, d0, d1, dp);
                if (dm >= 36) {
                    int32_t wt = (dm - 28) * 3;
                    ch_wt[2][m] = (wt > 255) ? 255u : (uint8_t)wt;
                }
            }
            if (gs->q_ctx_pop > 0 && ch_wt[1][m] == 0) {
                int32_t dm = dice_128(gs->q_ctx_d0, gs->q_ctx_d1, gs->q_ctx_pop, d0, d1, dp);
                if (dm >= 36) {
                    int32_t wt = (dm - 28) * 3;
                    ch_wt[3][m] = (wt > 255) ? 255u : (uint8_t)wt;
                }
            }
        }
    }
}

void extract_p4a_training_keys_v23(
    const V20FrozenCtx *v20,
    int32_t             n_pairs,
    const uint32_t     *pair_offs,
    const uint32_t     *resp_starts,
    const uint16_t     *flat_ids,
    const uint8_t      *p_mode_list,
    const uint8_t      *p_tgt_items,
    const uint8_t      *p_tgt_sents,
    const uint8_t      *p_has_ctx,
    const uint8_t      *p_inst_head_cls,
    const uint32_t     *inst_a_offs, const uint16_t *inst_a_flat,
    const uint32_t     *ctx_a_offs,  const uint16_t *ctx_a_flat,
    const uint16_t     *lower_id,
    const uint8_t      *sent_end_tok,
    const uint8_t      *list_start_tok,
    uint16_t            quote_id,
    uint16_t            lparen_id,
    uint16_t            rparen_id,
    int32_t             use_struct,
    uint64_t           *out_s1_keys,  /* [N_resp * 6] */
    uint8_t            *out_s1_cnt,   /* [N_resp] */
    uint64_t           *out_s2_fkeys, /* [N_resp * 4] (already OR'd with y_c!) */
    uint8_t            *out_s2_cnt    /* [N_resp] */
) {
    GenStateV23 gs;
    uint64_t k1[6], bk2[4];
    int64_t r = 0;

    for (int32_t pi = 0; pi < n_pairs; pi++) {
        uint32_t p0 = pair_offs[pi], p1 = pair_offs[pi + 1];
        int32_t L = (int32_t)(p1 - p0), rs = (int32_t)resp_starts[pi];
        const uint16_t *seq = flat_ids + p0;

        gen_state_init(
            &gs, v20->sig_doc, p_mode_list[pi], p_tgt_items[pi], p_tgt_sents[pi],
            p_has_ctx[pi], p_inst_head_cls[pi],
            inst_a_flat + inst_a_offs[pi], (int32_t)(inst_a_offs[pi + 1] - inst_a_offs[pi]),
            ctx_a_flat  + ctx_a_offs[pi],  (int32_t)(ctx_a_offs[pi + 1]  - ctx_a_offs[pi])
        );

        for (int32_t t = rs; t < L; t++) {
            uint8_t msig = pack_mode_sig(&gs);
            int32_t n1 = build_p4a_s1_keys(seq, t, v20->tok_to_cls, msig, use_struct, k1);
            uint64_t *d1 = out_s1_keys + (size_t)r * 6u;
            for (int32_t j = 0; j < n1; j++) d1[j] = k1[j];
            out_s1_cnt[r] = (uint8_t)n1;

            uint8_t yc = v20->tok_to_cls[seq[t]];
            int32_t Mc = (int32_t)(v20->cls_off[yc + 1] - v20->cls_off[yc]);
            if (Mc > 1) {
                int32_t n2 = build_p4a_s2_bkeys(seq, t, v20->tok_to_cls, msig, use_struct, bk2);
                uint64_t *d2 = out_s2_fkeys + (size_t)r * 4u;
                for (int32_t j = 0; j < n2; j++) d2[j] = bk2[j] | (uint64_t)yc;
                out_s2_cnt[r] = (uint8_t)n2;
            } else {
                out_s2_cnt[r] = 0;
            }

            gen_state_step(
                &gs, seq[t], v20->tok_to_cls, lower_id, v20->sig_doc,
                sent_end_tok, list_start_tok, v20->nl_id, quote_id, lparen_id, rparen_id
            );
            r++;
        }
    }
}

void train_epoch_v23_p4a(
    const V20FrozenCtx *v20,
    int32_t             n_pairs,
    const uint32_t     *pair_order,    /* shuffled [n_pairs] */
    const uint32_t     *pair_offs,
    const uint32_t     *resp_starts,
    const uint32_t     *pair_resp_off, /* [n_pairs + 1] start index in response arrays */
    const uint16_t     *flat_ids,
    const uint32_t     *resp_wrd_off,
    const int16_t      *v20_cls_i16,   /* [N_resp * 256] (frozen!) */
    const int16_t      *v20_wrd_i16,   /* [resp_wrd_off[N_resp]] (frozen!) */
    const uint8_t      *p_mode_list,
    const uint8_t      *p_tgt_items,
    const uint8_t      *p_tgt_sents,
    const uint8_t      *p_has_ctx,
    const uint8_t      *p_inst_head_cls,
    const uint32_t     *inst_a_offs, const uint16_t *inst_a_flat,
    const uint32_t     *ctx_a_offs,  const uint16_t *ctx_a_flat,
    const uint16_t     *lower_id,
    const uint8_t      *sent_end_tok,
    const uint8_t      *list_start_tok,
    uint16_t            quote_id,
    uint16_t            lparen_id,
    uint16_t            rparen_id,
    /* Pass-4E-A hash tables */
    const uint64_t     *ht_c1_k, const uint32_t *ht_c1_v, uint64_t ht_c1_mask,
    const uint64_t     *ht_w1_k, const uint32_t *ht_w1_v, uint64_t ht_w1_mask,
    const uint64_t     *w1_row_off,
    /* Mutable Pass-4E-A weights */
    int16_t            *W_c1,          /* [n_C1 * 256] */
    int16_t            *W_mh1,         /* [640 * 256] */
    int16_t            *W_st1,         /* [128 * 256] */
    int16_t            *W_ih,          /* [256 * 256] */
    int32_t            *bias_c1,       /* [256] */
    int32_t            *w_xcls,        /* [4] */
    int16_t            *W_xgate_cls,   /* [256 * 4] */
    const int32_t      *xcls_cap,      /* [4] */
    int16_t            *W_w1,          /* ragged */
    int16_t            *W_mh2,         /* [256 * V] */
    int16_t            *W_st2,         /* [128 * V] */
    int32_t            *bias_w1,       /* [V] */
    int32_t            *w_xwrd,        /* [4] */
    int16_t            *W_xgate_wrd,   /* [256 * 4] */
    const int32_t      *xwrd_cap,      /* [4] */
    /* Flags & hyperparams */
    int32_t             use_v20,
    int32_t             use_struct,
    int32_t             use_xattn,
    int32_t             step_cls,
    int32_t             step_mh,
    int32_t             step_st,
    int32_t             step_xattn,
    int32_t             step_bias,
    int32_t             w_clamp,
    uint64_t            seed
) {
    int32_t sc_cls[256], q_cls[256], neg_cls[256];
    uint8_t neg_cls_f[256];
    memset(neg_cls_f, 0, sizeof(neg_cls_f));

    int32_t sc_wrd[64], q_wrd[64], neg_wrd[64];
    uint8_t neg_wrd_f[64];
    memset(neg_wrd_f, 0, sizeof(neg_wrd_f));

    GenStateV23 gs;
    uint64_t k1[6], bk2[4];
    uint32_t hit_c1[6], hit_w1[4];
    uint16_t mh_rows[24];
    uint8_t  st_bits[32];
    uint8_t  ch_cls[4][32];
    int32_t  ch_cnt[4];
    uint8_t  ch_wt[4][64];

    uint64_t rng = seed ? seed : 0x7f4a7c159e3779b9ULL;
    int32_t lmax = v20->exp_lut_len - 1;
    int32_t V = v20->V;

    for (int32_t oi = 0; oi < n_pairs; oi++) {
        int32_t pi = (int32_t)pair_order[oi];
        uint32_t p0 = pair_offs[pi], p1 = pair_offs[pi + 1];
        int32_t L = (int32_t)(p1 - p0), rs = (int32_t)resp_starts[pi];
        const uint16_t *seq = flat_ids + p0;
        int64_t r_idx = (int64_t)pair_resp_off[pi];

        gen_state_init(
            &gs, v20->sig_doc, p_mode_list[pi], p_tgt_items[pi], p_tgt_sents[pi],
            p_has_ctx[pi], p_inst_head_cls[pi],
            inst_a_flat + inst_a_offs[pi], (int32_t)(inst_a_offs[pi + 1] - inst_a_offs[pi]),
            ctx_a_flat  + ctx_a_offs[pi],  (int32_t)(ctx_a_offs[pi + 1]  - ctx_a_offs[pi])
        );

        for (int32_t t = rs; t < L; t++, r_idx++) {
            uint16_t y_tok = seq[t];
            uint8_t  c1    = v20->tok_to_cls[seq[t - 1]];
            int32_t  y_c   = (int32_t)v20->tok_to_cls[y_tok];
            int32_t  y_m   = (int32_t)v20->tok_to_loc[y_tok];
            uint16_t coff  = v20->cls_off[y_c];
            int32_t  Mc    = (int32_t)(v20->cls_off[y_c + 1] - coff);

            uint8_t msig = pack_mode_sig(&gs);
            int32_t n_k1 = build_p4a_s1_keys(seq, t, v20->tok_to_cls, msig, use_struct, k1);
            int32_t nh1 = 0;
            for (int32_t j = 0; j < n_k1; j++) {
                uint32_t cid = ht_lookup(ht_c1_k, ht_c1_v, ht_c1_mask, k1[j]);
                if (cid != 0xFFFFFFFFu) hit_c1[nh1++] = cid;
            }

            /* Gather Multi-Hot rows */
            int32_t n_mh = 0;
            {
                const uint8_t *m1 = v20->mh_bits + (size_t)seq[t - 1] * 8u;
                for (int k = 0; k < 8; k++) mh_rows[n_mh++] = (uint16_t)m1[k];
                if (t >= 2) {
                    const uint8_t *m2 = v20->mh_bits + (size_t)seq[t - 2] * 8u;
                    for (int k = 0; k < 8; k++) mh_rows[n_mh++] = (uint16_t)(256u + m2[k]);
                }
                if (t >= 3) {
                    const uint8_t *m3 = v20->mh_bits + (size_t)seq[t - 3] * 8u;
                    for (int k = 4; k < 8; k++) mh_rows[n_mh++] = (uint16_t)(512u + (m3[k] - 128u));
                }
            }
            int32_t n_st = use_struct ? gather_gen_state_bits(&gs, c1, st_bits) : 0;

            /* ==================== STAGE 1 ==================== */
            if (use_v20) {
                const int16_t *v20c = v20_cls_i16 + (size_t)r_idx * 256u;
                for (int32_t c = 0; c < 256; c++) sc_cls[c] = (int32_t)v20c[c] + bias_c1[c];
            } else {
                memcpy(sc_cls, bias_c1, 256u * sizeof(int32_t));
            }
            for (int32_t j = 0; j < nh1; j++) {
                const int16_t *wr = W_c1 + (size_t)hit_c1[j] * 256u;
                for (int32_t c = 0; c < 256; c++) sc_cls[c] += (int32_t)wr[c];
            }
            for (int32_t j = 0; j < n_mh; j++) {
                const int16_t *mr = W_mh1 + (size_t)mh_rows[j] * 256u;
                for (int32_t c = 0; c < 256; c++) sc_cls[c] += ((int32_t)mr[c]) >> 2;
            }
            for (int32_t j = 0; j < n_st; j++) {
                const int16_t *sr = W_st1 + (size_t)st_bits[j] * 256u;
                for (int32_t c = 0; c < 256; c++) sc_cls[c] += ((int32_t)sr[c]) >> 1;
            }
            int use_ih = (use_xattn && gs.resp_pos < 8);
            if (use_ih) {
                const int16_t *ir = W_ih + (size_t)gs.inst_head_cls * 256u;
                for (int32_t c = 0; c < 256; c++) sc_cls[c] += ((int32_t)ir[c]) >> 1;
            }
            if (use_xattn) {
                gather_xcls_channels(&gs, v20->tok_to_cls, ch_cls, ch_cnt);
                for (int ch = 0; ch < 4; ch++) {
                    if (ch_cnt[ch] == 0) continue;
                    int32_t g = clamp_i32(w_xcls[ch] + (int32_t)W_xgate_cls[c1 * 4 + ch], -64, xcls_cap[ch]);
                    if (g == 0) continue;
                    for (int32_t u = 0; u < ch_cnt[ch]; u++) sc_cls[ch_cls[ch][u]] += g;
                }
            }

            int32_t s_max = sc_cls[0];
            for (int32_t c = 1; c < 256; c++) if (sc_cls[c] > s_max) s_max = sc_cls[c];
            uint64_t tot = 0;
            for (int32_t c = 0; c < 256; c++) {
                int32_t g = s_max - sc_cls[c]; if (g > lmax) g = lmax;
                q_cls[c] = v20->exp_lut[g]; tot += (uint64_t)q_cls[c];
            }
            if (tot > 0ULL) {
                int32_t n_neg = 0, do_pos = 0, c = 0;
                while (c < 256) {
                    uint64_t r64 = xorshift64star(&rng);
                    for (int k = 0; k < 4; k++, c++) {
                        uint64_t r16 = r64 & 65535ULL; r64 >>= 16;
                        uint64_t lhs = r16 * tot, rhs = ((uint64_t)(uint32_t)q_cls[c]) << 16;
                        if (c == y_c) { if (lhs >= rhs) do_pos = 1; }
                        else if (lhs < rhs) { neg_cls[n_neg++] = c; neg_cls_f[c] = 1; }
                    }
                }
                if (do_pos || n_neg > 0) {
                    if (step_bias > 0) {
                        if (do_pos) bias_c1[y_c] = clamp_i32(bias_c1[y_c] + step_bias, -1024, 1024);
                        for (int32_t ni = 0; ni < n_neg; ni++) bias_c1[neg_cls[ni]] = clamp_i32(bias_c1[neg_cls[ni]] - step_bias, -1024, 1024);
                    }
                    for (int32_t j = 0; j < nh1; j++) {
                        int16_t *wr = W_c1 + (size_t)hit_c1[j] * 256u;
                        if (do_pos) wr[y_c] = clamp_i16((int32_t)wr[y_c] + step_cls, -w_clamp, w_clamp);
                        for (int32_t ni = 0; ni < n_neg; ni++) wr[neg_cls[ni]] = clamp_i16((int32_t)wr[neg_cls[ni]] - step_cls, -w_clamp, w_clamp);
                    }
                    if (step_mh > 0) {
                        for (int32_t j = 0; j < n_mh; j++) {
                            int16_t *mr = W_mh1 + (size_t)mh_rows[j] * 256u;
                            if (do_pos) mr[y_c] = clamp_i16((int32_t)mr[y_c] + step_mh, -w_clamp, w_clamp);
                            for (int32_t ni = 0; ni < n_neg; ni++) mr[neg_cls[ni]] = clamp_i16((int32_t)mr[neg_cls[ni]] - step_mh, -w_clamp, w_clamp);
                        }
                    }
                    if (step_st > 0) {
                        for (int32_t j = 0; j < n_st; j++) {
                            int16_t *sr = W_st1 + (size_t)st_bits[j] * 256u;
                            if (do_pos) sr[y_c] = clamp_i16((int32_t)sr[y_c] + step_st, -w_clamp, w_clamp);
                            for (int32_t ni = 0; ni < n_neg; ni++) sr[neg_cls[ni]] = clamp_i16((int32_t)sr[neg_cls[ni]] - step_st, -w_clamp, w_clamp);
                        }
                    }
                    if (use_ih && step_st > 0) {
                        int16_t *ir = W_ih + (size_t)gs.inst_head_cls * 256u;
                        if (do_pos) ir[y_c] = clamp_i16((int32_t)ir[y_c] + step_st, -w_clamp, w_clamp);
                        for (int32_t ni = 0; ni < n_neg; ni++) ir[neg_cls[ni]] = clamp_i16((int32_t)ir[neg_cls[ni]] - step_st, -w_clamp, w_clamp);
                    }
                    if (use_xattn && step_xattn > 0) {
                        for (int ch = 0; ch < 4; ch++) {
                            if (ch_cnt[ch] == 0) continue;
                            int32_t pos_m = 0, neg_m = 0;
                            for (int32_t u = 0; u < ch_cnt[ch]; u++) {
                                int32_t cc = (int32_t)ch_cls[ch][u];
                                if (do_pos && cc == y_c) pos_m += 256;
                                else if (neg_cls_f[cc]) neg_m += 256;
                            }
                            int32_t delta = stoch_scale_div256(pos_m - neg_m, step_xattn, &rng);
                            if (delta != 0) {
                                w_xcls[ch] = clamp_i32(w_xcls[ch] + delta, -64, xcls_cap[ch]);
                                W_xgate_cls[c1 * 4 + ch] = clamp_i16((int32_t)W_xgate_cls[c1 * 4 + ch] + delta, -254, 254);
                            }
                        }
                    }
                    for (int32_t ni = 0; ni < n_neg; ni++) neg_cls_f[neg_cls[ni]] = 0;
                }
            }

            /* ==================== STAGE 2 ==================== */
            if (Mc > 1) {
                int32_t n_bk2 = build_p4a_s2_bkeys(seq, t, v20->tok_to_cls, msig, use_struct, bk2);
                int32_t nh2 = 0;
                for (int32_t j = 0; j < n_bk2; j++) {
                    uint32_t wid = ht_lookup(ht_w1_k, ht_w1_v, ht_w1_mask, bk2[j] | (uint64_t)(uint8_t)y_c);
                    if (wid != 0xFFFFFFFFu) hit_w1[nh2++] = wid;
                }

                if (use_v20) {
                    const int16_t *v20w = v20_wrd_i16 + resp_wrd_off[r_idx];
                    for (int32_t m = 0; m < Mc; m++) sc_wrd[m] = (int32_t)v20w[m] + bias_w1[coff + m];
                } else {
                    memcpy(sc_wrd, bias_w1 + coff, (size_t)Mc * sizeof(int32_t));
                }
                for (int32_t j = 0; j < nh2; j++) {
                    const int16_t *wr = W_w1 + w1_row_off[hit_w1[j]];
                    for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += (int32_t)wr[m];
                }
                /* Only first 8 MH rows (t1's 8 distributed bits) for compact Stage-2 */
                for (int32_t j = 0; j < 8; j++) {
                    const int16_t *mr = W_mh2 + (size_t)mh_rows[j] * (size_t)V + coff;
                    for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)mr[m]) >> 2;
                }
                for (int32_t j = 0; j < n_st; j++) {
                    const int16_t *sr = W_st2 + (size_t)st_bits[j] * (size_t)V + coff;
                    for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)sr[m]) >> 1;
                }
                if (use_xattn) {
                    compute_xwrd_channels(&gs, v20, y_c, ch_wt);
                    for (int ch = 0; ch < 4; ch++) {
                        int32_t g = clamp_i32(w_xwrd[ch] + (int32_t)W_xgate_wrd[c1 * 4 + ch], 0, xwrd_cap[ch]);
                        if (g == 0) continue;
                        for (int32_t m = 0; m < Mc; m++) {
                            if (ch_wt[ch][m]) sc_wrd[m] += (g * (int32_t)ch_wt[ch][m]) >> 8;
                        }
                    }
                }

                int32_t wm = sc_wrd[0];
                for (int32_t m = 1; m < Mc; m++) if (sc_wrd[m] > wm) wm = sc_wrd[m];
                uint64_t wtot = 0;
                for (int32_t m = 0; m < Mc; m++) {
                    int32_t g = wm - sc_wrd[m]; if (g > lmax) g = lmax;
                    q_wrd[m] = v20->exp_lut[g]; wtot += (uint64_t)q_wrd[m];
                }
                if (wtot > 0ULL) {
                    int32_t n_neg = 0, do_pos = 0, m = 0;
                    while (m < Mc) {
                        uint64_t r64 = xorshift64star(&rng);
                        int32_t lim = (m + 4 <= Mc) ? (m + 4) : Mc;
                        for (; m < lim; m++) {
                            uint64_t r16 = r64 & 65535ULL; r64 >>= 16;
                            uint64_t lhs = r16 * wtot, rhs = ((uint64_t)(uint32_t)q_wrd[m]) << 16;
                            if (m == y_m) { if (lhs >= rhs) do_pos = 1; }
                            else if (lhs < rhs) { neg_wrd[n_neg++] = m; neg_wrd_f[m] = 1; }
                        }
                    }
                    if (do_pos || n_neg > 0) {
                        if (step_bias > 0) {
                            if (do_pos) bias_w1[coff + y_m] = clamp_i32(bias_w1[coff + y_m] + step_bias, -1024, 1024);
                            for (int32_t ni = 0; ni < n_neg; ni++) bias_w1[coff + neg_wrd[ni]] = clamp_i32(bias_w1[coff + neg_wrd[ni]] - step_bias, -1024, 1024);
                        }
                        for (int32_t j = 0; j < nh2; j++) {
                            int16_t *wr = W_w1 + w1_row_off[hit_w1[j]];
                            if (do_pos) wr[y_m] = clamp_i16((int32_t)wr[y_m] + step_cls, -w_clamp, w_clamp);
                            for (int32_t ni = 0; ni < n_neg; ni++) wr[neg_wrd[ni]] = clamp_i16((int32_t)wr[neg_wrd[ni]] - step_cls, -w_clamp, w_clamp);
                        }
                        if (step_mh > 0) {
                            for (int32_t j = 0; j < 8; j++) {
                                int16_t *mr = W_mh2 + (size_t)mh_rows[j] * (size_t)V + coff;
                                if (do_pos) mr[y_m] = clamp_i16((int32_t)mr[y_m] + step_mh, -w_clamp, w_clamp);
                                for (int32_t ni = 0; ni < n_neg; ni++) mr[neg_wrd[ni]] = clamp_i16((int32_t)mr[neg_wrd[ni]] - step_mh, -w_clamp, w_clamp);
                            }
                        }
                        if (step_st > 0) {
                            for (int32_t j = 0; j < n_st; j++) {
                                int16_t *sr = W_st2 + (size_t)st_bits[j] * (size_t)V + coff;
                                if (do_pos) sr[y_m] = clamp_i16((int32_t)sr[y_m] + step_st, -w_clamp, w_clamp);
                                for (int32_t ni = 0; ni < n_neg; ni++) sr[neg_wrd[ni]] = clamp_i16((int32_t)sr[neg_wrd[ni]] - step_st, -w_clamp, w_clamp);
                            }
                        }
                        if (use_xattn && step_xattn > 0) {
                            for (int ch = 0; ch < 4; ch++) {
                                int32_t pos_m = 0, neg_m = 0;
                                if (do_pos && ch_wt[ch][y_m]) pos_m += (int32_t)ch_wt[ch][y_m];
                                for (int32_t ni = 0; ni < n_neg; ni++) neg_m += (int32_t)ch_wt[ch][neg_wrd[ni]];
                                int32_t delta = stoch_scale_div256(pos_m - neg_m, step_xattn, &rng);
                                if (delta != 0) {
                                    w_xwrd[ch] = clamp_i32(w_xwrd[ch] + delta, 0, xwrd_cap[ch]);
                                    W_xgate_wrd[c1 * 4 + ch] = clamp_i16((int32_t)W_xgate_wrd[c1 * 4 + ch] + delta, -254, 254);
                                }
                            }
                        }
                        for (int32_t ni = 0; ni < n_neg; ni++) neg_wrd_f[neg_wrd[ni]] = 0;
                    }
                }
            }

            gen_state_step(
                &gs, y_tok, v20->tok_to_cls, lower_id, v20->sig_doc,
                sent_end_tok, list_start_tok, v20->nl_id, quote_id, lparen_id, rparen_id
            );
        }
    }
}

/* ======================================================================================
 * 6. PASS-4E-B FROZEN-RESIDUAL SURPRISE AUDIT & ERROR-DRIVEN CONJUNCTION SPLITTING
 * ====================================================================================== */

/* Helper: add frozen Pass-4E-A int8 scores (dense or CSR) onto sc_cls[256] */
static inline void add_p4e_stage1_int8(
    const Pass4ECtx *p4, const V20FrozenCtx *v20, const GenStateV23 *gs,
    const uint16_t *seq, int32_t t,
    int32_t *sc_cls /* [256] already initialized with v20 or 0 */
) {
    for (int32_t c = 0; c < 256; c++) sc_cls[c] += p4->bias_c1[c];
    if (t < 1) return;
    uint8_t c1 = v20->tok_to_cls[seq[t - 1]];
    uint8_t msig = pack_mode_sig(gs);

    uint64_t k1[6];
    int32_t n_k1 = build_p4a_s1_keys(seq, t, v20->tok_to_cls, msig, p4->use_struct, k1);

    uint16_t mh_rows[24];
    int32_t n_mh = 0;
    {
        const uint8_t *m1 = v20->mh_bits + (size_t)seq[t - 1] * 8u;
        for (int k = 0; k < 8; k++) mh_rows[n_mh++] = (uint16_t)m1[k];
        if (t >= 2) {
            const uint8_t *m2 = v20->mh_bits + (size_t)seq[t - 2] * 8u;
            for (int k = 0; k < 8; k++) mh_rows[n_mh++] = (uint16_t)(256u + m2[k]);
        }
        if (t >= 3) {
            const uint8_t *m3 = v20->mh_bits + (size_t)seq[t - 3] * 8u;
            for (int k = 4; k < 8; k++) mh_rows[n_mh++] = (uint16_t)(512u + (m3[k] - 128u));
        }
    }

    uint8_t st_bits[32];
    int32_t n_st = p4->use_struct ? gather_gen_state_bits(gs, c1, st_bits) : 0;
    int use_ih = (p4->use_xattn && gs->resp_pos < 8);

    if (!p4->is_sparse) {
        for (int32_t j = 0; j < n_k1; j++) {
            uint32_t cid = ht_lookup(p4->ht_c1_k, p4->ht_c1_v, p4->ht_c1_mask, k1[j]);
            if (cid == 0xFFFFFFFFu) continue;
            const int8_t *wr = p4->W_c1_i8 + (size_t)cid * 256u;
            for (int32_t c = 0; c < 256; c++) sc_cls[c] += ((int32_t)wr[c]) << 2;
        }
        for (int32_t j = 0; j < n_mh; j++) {
            const int8_t *mr = p4->W_mh1_i8 + (size_t)mh_rows[j] * 256u;
            for (int32_t c = 0; c < 256; c++) sc_cls[c] += (int32_t)mr[c];
        }
        for (int32_t j = 0; j < n_st; j++) {
            const int8_t *sr = p4->W_st1_i8 + (size_t)st_bits[j] * 256u;
            for (int32_t c = 0; c < 256; c++) sc_cls[c] += ((int32_t)sr[c]) << 1;
        }
        if (use_ih && p4->W_ih_i8) {
            const int8_t *ir = p4->W_ih_i8 + (size_t)gs->inst_head_cls * 256u;
            for (int32_t c = 0; c < 256; c++) sc_cls[c] += ((int32_t)ir[c]) << 1;
        }
        if (p4->use_p4b && p4->W_c2_i8) {
            uint64_t k2[4];
            int32_t n_k2 = build_p4b_s1_keys(seq, t, v20->tok_to_cls, gs, k2);
            for (int32_t j = 0; j < n_k2; j++) {
                uint32_t pid = ht_lookup(p4->ht_c2_k, p4->ht_c2_v, p4->ht_c2_mask, k2[j]);
                if (pid == 0xFFFFFFFFu) continue;
                const int8_t *wr = p4->W_c2_i8 + (size_t)pid * 256u;
                for (int32_t c = 0; c < 256; c++) sc_cls[c] += ((int32_t)wr[c]) << 1;
            }
        }
    } else {
        for (int32_t j = 0; j < n_k1; j++) {
            uint32_t cid = ht_lookup(p4->ht_c1_k, p4->ht_c1_v, p4->ht_c1_mask, k1[j]);
            if (cid == 0xFFFFFFFFu) continue;
            for (uint32_t p = p4->c1_rp[cid], p1 = p4->c1_rp[cid + 1]; p < p1; p++) sc_cls[p4->c1_ci[p]] += ((int32_t)p4->c1_vi8[p]) << 2;
        }
        for (int32_t j = 0; j < n_mh; j++) {
            uint32_t mid = mh_rows[j];
            for (uint32_t p = p4->m1_rp[mid], p1 = p4->m1_rp[mid + 1]; p < p1; p++) sc_cls[p4->m1_ci[p]] += (int32_t)p4->m1_vi8[p];
        }
        for (int32_t j = 0; j < n_st; j++) {
            uint32_t sid = st_bits[j];
            for (uint32_t p = p4->s1_rp[sid], p1 = p4->s1_rp[sid + 1]; p < p1; p++) sc_cls[p4->s1_ci[p]] += ((int32_t)p4->s1_vi8[p]) << 1;
        }
        if (use_ih && p4->ih_rp) {
            uint32_t hid = gs->inst_head_cls;
            for (uint32_t p = p4->ih_rp[hid], p1 = p4->ih_rp[hid + 1]; p < p1; p++) sc_cls[p4->ih_ci[p]] += ((int32_t)p4->ih_vi8[p]) << 1;
        }
        if (p4->use_p4b && p4->c2_rp) {
            uint64_t k2[4];
            int32_t n_k2 = build_p4b_s1_keys(seq, t, v20->tok_to_cls, gs, k2);
            for (int32_t j = 0; j < n_k2; j++) {
                uint32_t pid = ht_lookup(p4->ht_c2_k, p4->ht_c2_v, p4->ht_c2_mask, k2[j]);
                if (pid == 0xFFFFFFFFu) continue;
                for (uint32_t p = p4->c2_rp[pid], p1 = p4->c2_rp[pid + 1]; p < p1; p++) sc_cls[p4->c2_ci[p]] += ((int32_t)p4->c2_vi8[p]) << 1;
            }
        }
    }

    if (p4->use_xattn) {
        uint8_t ch_cls[4][32];
        int32_t ch_cnt[4];
        gather_xcls_channels(gs, v20->tok_to_cls, ch_cls, ch_cnt);
        for (int ch = 0; ch < 4; ch++) {
            if (ch_cnt[ch] == 0) continue;
            int32_t g = clamp_i32(p4->w_xcls[ch] + (((int32_t)p4->W_xgate_cls_i8[c1 * 4 + ch]) << 1), -64, p4->xcls_cap[ch]);
            if (g == 0) continue;
            for (int32_t u = 0; u < ch_cnt[ch]; u++) sc_cls[ch_cls[ch][u]] += g;
        }
    }
}

/* Helper: add frozen Pass-4E int8 Stage-2 scores onto sc_wrd[0..Mc-1] */
static inline void add_p4e_stage2_int8(
    const Pass4ECtx *p4, const V20FrozenCtx *v20, const GenStateV23 *gs,
    const uint16_t *seq, int32_t t, int32_t ck,
    int32_t *sc_wrd /* [Mc] already initialized with v20 or 0 */
) {
    uint16_t coff = v20->cls_off[ck];
    int32_t  Mc   = (int32_t)(v20->cls_off[ck + 1] - coff);
    if (Mc <= 1) return;
    for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += p4->bias_w1[coff + m];
    if (t < 1) return;

    uint8_t c1 = v20->tok_to_cls[seq[t - 1]];
    uint8_t msig = pack_mode_sig(gs);
    uint64_t bk2[4];
    int32_t n_bk2 = build_p4a_s2_bkeys(seq, t, v20->tok_to_cls, msig, p4->use_struct, bk2);
    const uint8_t *m1 = v20->mh_bits + (size_t)seq[t - 1] * 8u;
    uint8_t st_bits[32];
    int32_t n_st = p4->use_struct ? gather_gen_state_bits(gs, c1, st_bits) : 0;

    if (!p4->is_sparse) {
        for (int32_t j = 0; j < n_bk2; j++) {
            uint32_t wid = ht_lookup(p4->ht_w1_k, p4->ht_w1_v, p4->ht_w1_mask, bk2[j] | (uint64_t)(uint8_t)ck);
            if (wid == 0xFFFFFFFFu) continue;
            const int8_t *wr = p4->W_w1_i8 + p4->w1_row_off[wid];
            for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)wr[m]) << 2;
        }
        for (int k = 0; k < 8; k++) {
            const int8_t *mr = p4->W_mh2_i8 + (size_t)m1[k] * (size_t)p4->V + coff;
            for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += (int32_t)mr[m];
        }
        for (int32_t j = 0; j < n_st; j++) {
            const int8_t *sr = p4->W_st2_i8 + (size_t)st_bits[j] * (size_t)p4->V + coff;
            for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)sr[m]) << 1;
        }
        if (p4->use_p4b && p4->W_w2_i8) {
            uint64_t pbk[3];
            int32_t npb = build_p4b_s2_bkeys(seq, t, gs, pbk);
            for (int32_t j = 0; j < npb; j++) {
                uint32_t pid = ht_lookup(p4->ht_w2_k, p4->ht_w2_v, p4->ht_w2_mask, pbk[j] | (uint64_t)(uint8_t)ck);
                if (pid == 0xFFFFFFFFu) continue;
                const int8_t *wr = p4->W_w2_i8 + p4->w2_row_off[pid];
                for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)wr[m]) << 1;
            }
        }
    } else {
        for (int32_t j = 0; j < n_bk2; j++) {
            uint32_t wid = ht_lookup(p4->ht_w1_k, p4->ht_w1_v, p4->ht_w1_mask, bk2[j] | (uint64_t)(uint8_t)ck);
            if (wid == 0xFFFFFFFFu) continue;
            for (uint32_t p = p4->w1_rp[wid], p1 = p4->w1_rp[wid + 1]; p < p1; p++) sc_wrd[p4->w1_ci[p]] += ((int32_t)p4->w1_vi8[p]) << 2;
        }
        for (int k = 0; k < 8; k++) {
            uint32_t mrow = (uint32_t)m1[k] * 256u + (uint32_t)ck;
            for (uint32_t p = p4->m2_rp[mrow], p1 = p4->m2_rp[mrow + 1]; p < p1; p++) sc_wrd[p4->m2_ci[p]] += (int32_t)p4->m2_vi8[p];
        }
        for (int32_t j = 0; j < n_st; j++) {
            uint32_t srow = (uint32_t)st_bits[j] * 256u + (uint32_t)ck;
            for (uint32_t p = p4->s2_rp[srow], p1 = p4->s2_rp[srow + 1]; p < p1; p++) sc_wrd[p4->s2_ci[p]] += ((int32_t)p4->s2_vi8[p]) << 1;
        }
        if (p4->use_p4b && p4->w2_rp) {
            uint64_t pbk[3];
            int32_t npb = build_p4b_s2_bkeys(seq, t, gs, pbk);
            for (int32_t j = 0; j < npb; j++) {
                uint32_t pid = ht_lookup(p4->ht_w2_k, p4->ht_w2_v, p4->ht_w2_mask, pbk[j] | (uint64_t)(uint8_t)ck);
                if (pid == 0xFFFFFFFFu) continue;
                for (uint32_t p = p4->w2_rp[pid], p1 = p4->w2_rp[pid + 1]; p < p1; p++) sc_wrd[p4->w2_ci[p]] += ((int32_t)p4->w2_vi8[p]) << 1;
            }
        }
    }

    if (p4->use_xattn) {
        uint8_t ch_wt[4][64];
        compute_xwrd_channels(gs, v20, ck, ch_wt);
        for (int ch = 0; ch < 4; ch++) {
            int32_t g = clamp_i32(p4->w_xwrd[ch] + (((int32_t)p4->W_xgate_wrd_i8[c1 * 4 + ch]) << 1), 0, p4->xwrd_cap[ch]);
            if (g == 0) continue;
            for (int32_t m = 0; m < Mc; m++) {
                if (ch_wt[ch][m]) sc_wrd[m] += (g * (int32_t)ch_wt[ch][m]) >> 8;
            }
        }
    }
}

/* Audit frozen (v20 + Pass-4E-A) surprise via pure-integer LOG2_Q16_LUT and emit Pass-4E-B candidate keys! */
void audit_v23_p4a_surprise_c(
    const V20FrozenCtx *v20,
    const Pass4ECtx    *p4,
    int32_t             n_pairs,
    const uint32_t     *pair_offs,
    const uint32_t     *resp_starts,
    const uint16_t     *flat_ids,
    const uint32_t     *resp_wrd_off,
    const int16_t      *v20_cls_i16,
    const int16_t      *v20_wrd_i16,
    const uint8_t      *p_mode_list,
    const uint8_t      *p_tgt_items,
    const uint8_t      *p_tgt_sents,
    const uint8_t      *p_has_ctx,
    const uint8_t      *p_inst_head_cls,
    const uint32_t     *inst_a_offs, const uint16_t *inst_a_flat,
    const uint32_t     *ctx_a_offs,  const uint16_t *ctx_a_flat,
    const int32_t      *log2_lut,
    uint16_t           *out_s1_surp,  /* [N_resp] pure-integer -100*log2(P_cls) */
    uint16_t           *out_s2_surp,  /* [N_resp] pure-integer -100*log2(P_wrd) */
    uint64_t           *out_p4b_c_k,  /* [N_resp * 4] */
    uint8_t            *out_p4b_c_n,  /* [N_resp] */
    uint64_t           *out_p4b_w_fk, /* [N_resp * 3] */
    uint8_t            *out_p4b_w_n   /* [N_resp] */
) {
    GenStateV23 gs;
    int32_t sc_cls[256], sc_wrd[64];
    uint64_t k2[4], bk2[3];
    int64_t r = 0;

    for (int32_t pi = 0; pi < n_pairs; pi++) {
        uint32_t p0 = pair_offs[pi], p1 = pair_offs[pi + 1];
        int32_t L = (int32_t)(p1 - p0), rs = (int32_t)resp_starts[pi];
        const uint16_t *seq = flat_ids + p0;

        gen_state_init(
            &gs, v20->sig_doc, p_mode_list[pi], p_tgt_items[pi], p_tgt_sents[pi],
            p_has_ctx[pi], p_inst_head_cls[pi],
            inst_a_flat + inst_a_offs[pi], (int32_t)(inst_a_offs[pi + 1] - inst_a_offs[pi]),
            ctx_a_flat  + ctx_a_offs[pi],  (int32_t)(ctx_a_offs[pi + 1]  - ctx_a_offs[pi])
        );

        for (int32_t t = rs; t < L; t++, r++) {
            uint16_t y_tok = seq[t];
            int32_t  y_c   = (int32_t)v20->tok_to_cls[y_tok];
            int32_t  y_m   = (int32_t)v20->tok_to_loc[y_tok];
            int32_t  Mc    = (int32_t)(v20->cls_off[y_c + 1] - v20->cls_off[y_c]);

            if (p4->use_v20) {
                const int16_t *v20c = v20_cls_i16 + (size_t)r * 256u;
                for (int32_t c = 0; c < 256; c++) sc_cls[c] = (int32_t)v20c[c];
            } else {
                memset(sc_cls, 0, sizeof(sc_cls));
            }
            add_p4e_stage1_int8(p4, v20, &gs, seq, t, sc_cls);
            out_s1_surp[r] = (uint16_t)log2_loss_q100(sc_cls, 256, y_c, v20->exp_lut, v20->exp_lut_len, log2_lut);

            int32_t n2c = build_p4b_s1_keys(seq, t, v20->tok_to_cls, &gs, k2);
            uint64_t *dc = out_p4b_c_k + (size_t)r * 4u;
            for (int32_t j = 0; j < n2c; j++) dc[j] = k2[j];
            out_p4b_c_n[r] = (uint8_t)n2c;

            if (Mc > 1) {
                if (p4->use_v20) {
                    const int16_t *v20w = v20_wrd_i16 + resp_wrd_off[r];
                    for (int32_t m = 0; m < Mc; m++) sc_wrd[m] = (int32_t)v20w[m];
                } else {
                    memset(sc_wrd, 0, (size_t)Mc * sizeof(int32_t));
                }
                add_p4e_stage2_int8(p4, v20, &gs, seq, t, y_c, sc_wrd);
                out_s2_surp[r] = (uint16_t)log2_loss_q100(sc_wrd, Mc, y_m, v20->exp_lut, v20->exp_lut_len, log2_lut);
                int32_t n2w = build_p4b_s2_bkeys(seq, t, &gs, bk2);
                uint64_t *dw = out_p4b_w_fk + (size_t)r * 3u;
                for (int32_t j = 0; j < n2w; j++) dw[j] = bk2[j] | (uint64_t)(uint8_t)y_c;
                out_p4b_w_n[r] = (uint8_t)n2w;
            } else {
                out_s2_surp[r] = 0;
                out_p4b_w_n[r] = 0;
            }

            gen_state_step(
                &gs, y_tok, v20->tok_to_cls, p4->lower_id, v20->sig_doc,
                p4->sent_end_tok, p4->list_start_tok, v20->nl_id, p4->quote_id, p4->lparen_id, p4->rparen_id
            );
        }
    }
}

/* Train Pass-4E-B error-driven splits strictly atop FROZEN (v20 + Pass-4E-A) int8 logits! */
void train_epoch_v23_p4b(
    const V20FrozenCtx *v20,
    const Pass4ECtx    *p4_frozen, /* use_p4b == 0 here */
    int32_t             n_pairs,
    const uint32_t     *pair_order,
    const uint32_t     *pair_offs,
    const uint32_t     *resp_starts,
    const uint32_t     *pair_resp_off,
    const uint16_t     *flat_ids,
    const uint32_t     *resp_wrd_off,
    const int16_t      *v20_cls_i16,
    const int16_t      *v20_wrd_i16,
    const uint8_t      *p_mode_list,
    const uint8_t      *p_tgt_items,
    const uint8_t      *p_tgt_sents,
    const uint8_t      *p_has_ctx,
    const uint8_t      *p_inst_head_cls,
    const uint32_t     *inst_a_offs, const uint16_t *inst_a_flat,
    const uint32_t     *ctx_a_offs,  const uint16_t *ctx_a_flat,
    const uint64_t     *ht_c2_k, const uint32_t *ht_c2_v, uint64_t ht_c2_mask,
    const uint64_t     *ht_w2_k, const uint32_t *ht_w2_v, uint64_t ht_w2_mask,
    const uint64_t     *w2_row_off,
    int16_t            *W_c2,
    int16_t            *W_w2,
    int32_t             step_p4b,
    int32_t             w_clamp,
    uint64_t            seed
) {
    GenStateV23 gs;
    int32_t sc_cls[256], q_cls[256], neg_cls[256];
    int32_t sc_wrd[64],  q_wrd[64],  neg_wrd[64];
    uint64_t k2[4], bk2[3];
    uint32_t hit_c2[4], hit_w2[3];
    uint64_t rng = seed ? seed : 0x6a09e667f3bcc908ULL;
    int32_t lmax = v20->exp_lut_len - 1;

    for (int32_t oi = 0; oi < n_pairs; oi++) {
        int32_t pi = (int32_t)pair_order[oi];
        uint32_t p0 = pair_offs[pi], p1 = pair_offs[pi + 1];
        int32_t L = (int32_t)(p1 - p0), rs = (int32_t)resp_starts[pi];
        const uint16_t *seq = flat_ids + p0;
        int64_t r = (int64_t)pair_resp_off[pi];

        gen_state_init(
            &gs, v20->sig_doc, p_mode_list[pi], p_tgt_items[pi], p_tgt_sents[pi],
            p_has_ctx[pi], p_inst_head_cls[pi],
            inst_a_flat + inst_a_offs[pi], (int32_t)(inst_a_offs[pi + 1] - inst_a_offs[pi]),
            ctx_a_flat  + ctx_a_offs[pi],  (int32_t)(ctx_a_offs[pi + 1]  - ctx_a_offs[pi])
        );

        for (int32_t t = rs; t < L; t++, r++) {
            uint16_t y_tok = seq[t];
            int32_t  y_c   = (int32_t)v20->tok_to_cls[y_tok];
            int32_t  y_m   = (int32_t)v20->tok_to_loc[y_tok];
            int32_t  Mc    = (int32_t)(v20->cls_off[y_c + 1] - v20->cls_off[y_c]);

            /* Stage 1: only score if at least 1 recruited Pass-4E-B split fires */
            int32_t n2c = build_p4b_s1_keys(seq, t, v20->tok_to_cls, &gs, k2);
            int32_t nhc = 0;
            for (int32_t j = 0; j < n2c; j++) {
                uint32_t pid = ht_lookup(ht_c2_k, ht_c2_v, ht_c2_mask, k2[j]);
                if (pid != 0xFFFFFFFFu) hit_c2[nhc++] = pid;
            }
            if (nhc > 0) {
                if (p4_frozen->use_v20) {
                    const int16_t *v20c = v20_cls_i16 + (size_t)r * 256u;
                    for (int32_t c = 0; c < 256; c++) sc_cls[c] = (int32_t)v20c[c];
                } else memset(sc_cls, 0, sizeof(sc_cls));
                add_p4e_stage1_int8(p4_frozen, v20, &gs, seq, t, sc_cls);
                for (int32_t j = 0; j < nhc; j++) {
                    const int16_t *wr = W_c2 + (size_t)hit_c2[j] * 256u;
                    for (int32_t c = 0; c < 256; c++) sc_cls[c] += ((int32_t)wr[c]) >> 1;
                }
                int32_t mx = sc_cls[0];
                for (int32_t c = 1; c < 256; c++) if (sc_cls[c] > mx) mx = sc_cls[c];
                uint64_t tot = 0;
                for (int32_t c = 0; c < 256; c++) {
                    int32_t g = mx - sc_cls[c]; if (g > lmax) g = lmax;
                    q_cls[c] = v20->exp_lut[g]; tot += (uint64_t)q_cls[c];
                }
                if (tot > 0ULL) {
                    int32_t n_neg = 0, do_pos = 0, c = 0;
                    while (c < 256) {
                        uint64_t r64 = xorshift64star(&rng);
                        for (int k = 0; k < 4; k++, c++) {
                            uint64_t r16 = r64 & 65535ULL; r64 >>= 16;
                            uint64_t lhs = r16 * tot, rhs = ((uint64_t)(uint32_t)q_cls[c]) << 16;
                            if (c == y_c) { if (lhs >= rhs) do_pos = 1; }
                            else if (lhs < rhs) neg_cls[n_neg++] = c;
                        }
                    }
                    if (do_pos || n_neg > 0) {
                        for (int32_t j = 0; j < nhc; j++) {
                            int16_t *wr = W_c2 + (size_t)hit_c2[j] * 256u;
                            if (do_pos) wr[y_c] = clamp_i16((int32_t)wr[y_c] + step_p4b, -w_clamp, w_clamp);
                            for (int32_t ni = 0; ni < n_neg; ni++) wr[neg_cls[ni]] = clamp_i16((int32_t)wr[neg_cls[ni]] - step_p4b, -w_clamp, w_clamp);
                        }
                    }
                }
            }

            /* Stage 2 */
            if (Mc > 1) {
                int32_t n2w = build_p4b_s2_bkeys(seq, t, &gs, bk2);
                int32_t nhw = 0;
                for (int32_t j = 0; j < n2w; j++) {
                    uint32_t pid = ht_lookup(ht_w2_k, ht_w2_v, ht_w2_mask, bk2[j] | (uint64_t)(uint8_t)y_c);
                    if (pid != 0xFFFFFFFFu) hit_w2[nhw++] = pid;
                }
                if (nhw > 0) {
                    if (p4_frozen->use_v20) {
                        const int16_t *v20w = v20_wrd_i16 + resp_wrd_off[r];
                        for (int32_t m = 0; m < Mc; m++) sc_wrd[m] = (int32_t)v20w[m];
                    } else memset(sc_wrd, 0, (size_t)Mc * sizeof(int32_t));
                    add_p4e_stage2_int8(p4_frozen, v20, &gs, seq, t, y_c, sc_wrd);
                    for (int32_t j = 0; j < nhw; j++) {
                        const int16_t *wr = W_w2 + w2_row_off[hit_w2[j]];
                        for (int32_t m = 0; m < Mc; m++) sc_wrd[m] += ((int32_t)wr[m]) >> 1;
                    }
                    int32_t wm = sc_wrd[0];
                    for (int32_t m = 1; m < Mc; m++) if (sc_wrd[m] > wm) wm = sc_wrd[m];
                    uint64_t wtot = 0;
                    for (int32_t m = 0; m < Mc; m++) {
                        int32_t g = wm - sc_wrd[m]; if (g > lmax) g = lmax;
                        q_wrd[m] = v20->exp_lut[g]; wtot += (uint64_t)q_wrd[m];
                    }
                    if (wtot > 0ULL) {
                        int32_t n_neg = 0, do_pos = 0, m = 0;
                        while (m < Mc) {
                            uint64_t r64 = xorshift64star(&rng);
                            int32_t lim = (m + 4 <= Mc) ? (m + 4) : Mc;
                            for (; m < lim; m++) {
                                uint64_t r16 = r64 & 65535ULL; r64 >>= 16;
                                uint64_t lhs = r16 * wtot, rhs = ((uint64_t)(uint32_t)q_wrd[m]) << 16;
                                if (m == y_m) { if (lhs >= rhs) do_pos = 1; }
                                else if (lhs < rhs) neg_wrd[n_neg++] = m;
                            }
                        }
                        if (do_pos || n_neg > 0) {
                            for (int32_t j = 0; j < nhw; j++) {
                                int16_t *wr = W_w2 + w2_row_off[hit_w2[j]];
                                if (do_pos) wr[y_m] = clamp_i16((int32_t)wr[y_m] + step_p4b, -w_clamp, w_clamp);
                                for (int32_t ni = 0; ni < n_neg; ni++) wr[neg_wrd[ni]] = clamp_i16((int32_t)wr[neg_wrd[ni]] - step_p4b, -w_clamp, w_clamp);
                            }
                        }
                    }
                }
            }

            gen_state_step(
                &gs, y_tok, v20->tok_to_cls, p4_frozen->lower_id, v20->sig_doc,
                p4_frozen->sent_end_tok, p4_frozen->list_start_tok, v20->nl_id,
                p4_frozen->quote_id, p4_frozen->lparen_id, p4_frozen->rparen_id
            );
        }
    }
}

/* ======================================================================================
 * 7. PURE-INTEGER CSR MASKED RECALIBRATION (COMPACT 4 MB / 8 MB BUDGETS!)
 * ====================================================================================== */

static inline void update_csr_row_i16(
    const uint32_t *rp, const uint8_t *ci, int16_t *vi16, uint32_t row_id,
    int32_t do_pos, int32_t y_col, const uint8_t *neg_f, int32_t step, int32_t w_clamp
) {
    for (uint32_t p = rp[row_id], p1 = rp[row_id + 1]; p < p1; p++) {
        uint8_t col = ci[p];
        if (do_pos && (int32_t)col == y_col) {
            vi16[p] = clamp_i16((int32_t)vi16[p] + step, -w_clamp, w_clamp);
        } else if (neg_f[col]) {
            vi16[p] = clamp_i16((int32_t)vi16[p] - step, -w_clamp, w_clamp);
        }
    }
}

void recalib_epoch_v23_csr(
    const V20FrozenCtx *v20,
    const Pass4ECtx    *p4_meta, /* provides hash tables, xattn, flags, aux tables */
    int32_t             n_pairs,
    const uint32_t     *pair_order,
    const uint32_t     *pair_offs,
    const uint32_t     *resp_starts,
    const uint32_t     *pair_resp_off,
    const uint16_t     *flat_ids,
    const uint32_t     *resp_wrd_off,
    const int16_t      *v20_cls_i16,
    const int16_t      *v20_wrd_i16,
    const uint8_t      *p_mode_list,
    const uint8_t      *p_tgt_items,
    const uint8_t      *p_tgt_sents,
    const uint8_t      *p_has_ctx,
    const uint8_t      *p_inst_head_cls,
    const uint32_t     *inst_a_offs, const uint16_t *inst_a_flat,
    const uint32_t     *ctx_a_offs,  const uint16_t *ctx_a_flat,
    /* Mutable CSR int16 values & biases */
    int16_t *c1_v16, int16_t *m1_v16, int16_t *s1_v16, int16_t *ih_v16, int16_t *c2_v16,
    int16_t *w1_v16, int16_t *m2_v16, int16_t *s2_v16, int16_t *w2_v16,
    int32_t *bias_c1, int32_t *bias_w1,
    int32_t step_val, int32_t w_clamp, uint64_t seed
) {
    GenStateV23 gs;
    int32_t sc_cls[256], q_cls[256], neg_cls[256];
    uint8_t neg_cls_f[256]; memset(neg_cls_f, 0, sizeof(neg_cls_f));
    int32_t sc_wrd[64],  q_wrd[64],  neg_wrd[64];
    uint8_t neg_wrd_f[64];  memset(neg_wrd_f, 0, sizeof(neg_wrd_f));
    uint64_t k1[6], k2[4], bk1[4], bk2[3];
    uint32_t hc1[6], hc2[4], hw1[4], hw2[3];
    uint16_t mh_rows[24];
    uint8_t  st_bits[32];
    uint8_t  ch_cls[4][32]; int32_t ch_cnt[4];
    uint8_t  ch_wt[4][64];
    uint64_t rng = seed ? seed : 0xbb67ae8584caa73bULL;
    int32_t lmax = v20->exp_lut_len - 1;

    for (int32_t oi = 0; oi < n_pairs; oi++) {
        int32_t pi = (int32_t)pair_order[oi];
        uint32_t p0 = pair_offs[pi], p1 = pair_offs[pi + 1];
        int32_t L = (int32_t)(p1 - p0), rs = (int32_t)resp_starts[pi];
        const uint16_t *seq = flat_ids + p0;
        int64_t r = (int64_t)pair_resp_off[pi];

        gen_state_init(
            &gs, v20->sig_doc, p_mode_list[pi], p_tgt_items[pi], p_tgt_sents[pi],
            p_has_ctx[pi], p_inst_head_cls[pi],
            inst_a_flat + inst_a_offs[pi], (int32_t)(inst_a_offs[pi + 1] - inst_a_offs[pi]),
            ctx_a_flat  + ctx_a_offs[pi],  (int32_t)(ctx_a_offs[pi + 1]  - ctx_a_offs[pi])
        );

        for (int32_t t = rs; t < L; t++, r++) {
            uint16_t y_tok = seq[t];
            uint8_t  c1    = v20->tok_to_cls[seq[t - 1]];
            int32_t  y_c   = (int32_t)v20->tok_to_cls[y_tok];
            int32_t  y_m   = (int32_t)v20->tok_to_loc[y_tok];
            uint16_t coff  = v20->cls_off[y_c];
            int32_t  Mc    = (int32_t)(v20->cls_off[y_c + 1] - coff);
            uint8_t  msig  = pack_mode_sig(&gs);

            int32_t n_mh = 0;
            {
                const uint8_t *m1 = v20->mh_bits + (size_t)seq[t - 1] * 8u;
                for (int k = 0; k < 8; k++) mh_rows[n_mh++] = (uint16_t)m1[k];
                if (t >= 2) { const uint8_t *m2 = v20->mh_bits + (size_t)seq[t - 2] * 8u; for (int k = 0; k < 8; k++) mh_rows[n_mh++] = (uint16_t)(256u + m2[k]); }
                if (t >= 3) { const uint8_t *m3 = v20->mh_bits + (size_t)seq[t - 3] * 8u; for (int k = 4; k < 8; k++) mh_rows[n_mh++] = (uint16_t)(512u + (m3[k] - 128u)); }
            }
            int32_t n_st = p4_meta->use_struct ? gather_gen_state_bits(&gs, c1, st_bits) : 0;
            int use_ih = (p4_meta->use_xattn && gs.resp_pos < 8);

            /* Stage 1 */
            if (p4_meta->use_v20) {
                const int16_t *v20c = v20_cls_i16 + (size_t)r * 256u;
                for (int32_t c = 0; c < 256; c++) sc_cls[c] = (int32_t)v20c[c] + bias_c1[c];
            } else memcpy(sc_cls, bias_c1, 256u * sizeof(int32_t));

            int32_t nk1 = build_p4a_s1_keys(seq, t, v20->tok_to_cls, msig, p4_meta->use_struct, k1);
            int32_t nhc1 = 0;
            for (int32_t j = 0; j < nk1; j++) {
                uint32_t cid = ht_lookup(p4_meta->ht_c1_k, p4_meta->ht_c1_v, p4_meta->ht_c1_mask, k1[j]);
                if (cid == 0xFFFFFFFFu) continue;
                hc1[nhc1++] = cid;
                for (uint32_t p = p4_meta->c1_rp[cid], p1 = p4_meta->c1_rp[cid + 1]; p < p1; p++) sc_cls[p4_meta->c1_ci[p]] += (int32_t)c1_v16[p];
            }
            for (int32_t j = 0; j < n_mh; j++) {
                uint32_t mid = mh_rows[j];
                for (uint32_t p = p4_meta->m1_rp[mid], p1 = p4_meta->m1_rp[mid + 1]; p < p1; p++) sc_cls[p4_meta->m1_ci[p]] += ((int32_t)m1_v16[p]) >> 2;
            }
            for (int32_t j = 0; j < n_st; j++) {
                uint32_t sid = st_bits[j];
                for (uint32_t p = p4_meta->s1_rp[sid], p1 = p4_meta->s1_rp[sid + 1]; p < p1; p++) sc_cls[p4_meta->s1_ci[p]] += ((int32_t)s1_v16[p]) >> 1;
            }
            if (use_ih && p4_meta->ih_rp) {
                uint32_t hid = gs.inst_head_cls;
                for (uint32_t p = p4_meta->ih_rp[hid], p1 = p4_meta->ih_rp[hid + 1]; p < p1; p++) sc_cls[p4_meta->ih_ci[p]] += ((int32_t)ih_v16[p]) >> 1;
            }
            int32_t nhc2 = 0;
            if (p4_meta->use_p4b && p4_meta->c2_rp) {
                int32_t nk2 = build_p4b_s1_keys(seq, t, v20->tok_to_cls, &gs, k2);
                for (int32_t j = 0; j < nk2; j++) {
                    uint32_t pid = ht_lookup(p4_meta->ht_c2_k, p4_meta->ht_c2_v, p4_meta->ht_c2_mask, k2[j]);
                    if (pid == 0xFFFFFFFFu) continue;
                    hc2[nhc2++] = pid;
                    for (uint32_t p = p4_meta->c2_rp[pid], p1 = p4_meta->c2_rp[pid + 1]; p < p1; p++) sc_cls[p4_meta->c2_ci[p]] += ((int32_t)c2_v16[p]) >> 1;
                }
            }
            if (p4_meta->use_xattn) {
                gather_xcls_channels(&gs, v20->tok_to_cls, ch_cls, ch_cnt);
                for (int ch = 0; ch < 4; ch++) {
                    if (ch_cnt[ch] == 0) continue;
                    int32_t g = clamp_i32(p4_meta->w_xcls[ch] + (((int32_t)p4_meta->W_xgate_cls_i8[c1 * 4 + ch]) << 1), -64, p4_meta->xcls_cap[ch]);
                    if (g == 0) continue;
                    for (int32_t u = 0; u < ch_cnt[ch]; u++) sc_cls[ch_cls[ch][u]] += g;
                }
            }
            int32_t mx = sc_cls[0];
            for (int32_t c = 1; c < 256; c++) if (sc_cls[c] > mx) mx = sc_cls[c];
            uint64_t tot = 0;
            for (int32_t c = 0; c < 256; c++) {
                int32_t g = mx - sc_cls[c]; if (g > lmax) g = lmax;
                q_cls[c] = v20->exp_lut[g]; tot += (uint64_t)q_cls[c];
            }
            if (tot > 0ULL) {
                int32_t n_neg = 0, do_pos = 0, c = 0;
                while (c < 256) {
                    uint64_t r64 = xorshift64star(&rng);
                    for (int k = 0; k < 4; k++, c++) {
                        uint64_t r16 = r64 & 65535ULL; r64 >>= 16;
                        uint64_t lhs = r16 * tot, rhs = ((uint64_t)(uint32_t)q_cls[c]) << 16;
                        if (c == y_c) { if (lhs >= rhs) do_pos = 1; }
                        else if (lhs < rhs) { neg_cls[n_neg++] = c; neg_cls_f[c] = 1; }
                    }
                }
                if (do_pos || n_neg > 0) {
                    int32_t step_aux = (step_val > 1) ? (step_val >> 1) : 1;
                    if (do_pos) bias_c1[y_c] = clamp_i32(bias_c1[y_c] + 1, -1024, 1024);
                    for (int32_t ni = 0; ni < n_neg; ni++) bias_c1[neg_cls[ni]] = clamp_i32(bias_c1[neg_cls[ni]] - 1, -1024, 1024);
                    for (int32_t j = 0; j < nhc1; j++) update_csr_row_i16(p4_meta->c1_rp, p4_meta->c1_ci, c1_v16, hc1[j], do_pos, y_c, neg_cls_f, step_val, w_clamp);
                    for (int32_t j = 0; j < n_mh; j++) update_csr_row_i16(p4_meta->m1_rp, p4_meta->m1_ci, m1_v16, mh_rows[j], do_pos, y_c, neg_cls_f, step_aux, w_clamp);
                    for (int32_t j = 0; j < n_st; j++) update_csr_row_i16(p4_meta->s1_rp, p4_meta->s1_ci, s1_v16, st_bits[j], do_pos, y_c, neg_cls_f, step_aux, w_clamp);
                    if (use_ih && p4_meta->ih_rp) update_csr_row_i16(p4_meta->ih_rp, p4_meta->ih_ci, ih_v16, gs.inst_head_cls, do_pos, y_c, neg_cls_f, step_aux, w_clamp);
                    for (int32_t j = 0; j < nhc2; j++) update_csr_row_i16(p4_meta->c2_rp, p4_meta->c2_ci, c2_v16, hc2[j], do_pos, y_c, neg_cls_f, step_aux, w_clamp);
                    for (int32_t ni = 0; ni < n_neg; ni++) neg_cls_f[neg_cls[ni]] = 0;
                }
            }

            /* Stage 2 */
            if (Mc > 1) {
                if (p4_meta->use_v20) {
                    const int16_t *v20w = v20_wrd_i16 + resp_wrd_off[r];
                    for (int32_t m = 0; m < Mc; m++) sc_wrd[m] = (int32_t)v20w[m] + bias_w1[coff + m];
                } else memcpy(sc_wrd, bias_w1 + coff, (size_t)Mc * sizeof(int32_t));

                int32_t nbk1 = build_p4a_s2_bkeys(seq, t, v20->tok_to_cls, msig, p4_meta->use_struct, bk1);
                int32_t nhw1 = 0;
                for (int32_t j = 0; j < nbk1; j++) {
                    uint32_t wid = ht_lookup(p4_meta->ht_w1_k, p4_meta->ht_w1_v, p4_meta->ht_w1_mask, bk1[j] | (uint64_t)(uint8_t)y_c);
                    if (wid == 0xFFFFFFFFu) continue;
                    hw1[nhw1++] = wid;
                    for (uint32_t p = p4_meta->w1_rp[wid], p1 = p4_meta->w1_rp[wid + 1]; p < p1; p++) sc_wrd[p4_meta->w1_ci[p]] += (int32_t)w1_v16[p];
                }
                const uint8_t *m1 = v20->mh_bits + (size_t)seq[t - 1] * 8u;
                for (int k = 0; k < 8; k++) {
                    uint32_t mrow = (uint32_t)m1[k] * 256u + (uint32_t)y_c;
                    for (uint32_t p = p4_meta->m2_rp[mrow], p1 = p4_meta->m2_rp[mrow + 1]; p < p1; p++) sc_wrd[p4_meta->m2_ci[p]] += ((int32_t)m2_v16[p]) >> 2;
                }
                for (int32_t j = 0; j < n_st; j++) {
                    uint32_t srow = (uint32_t)st_bits[j] * 256u + (uint32_t)y_c;
                    for (uint32_t p = p4_meta->s2_rp[srow], p1 = p4_meta->s2_rp[srow + 1]; p < p1; p++) sc_wrd[p4_meta->s2_ci[p]] += ((int32_t)s2_v16[p]) >> 1;
                }
                int32_t nhw2 = 0;
                if (p4_meta->use_p4b && p4_meta->w2_rp) {
                    int32_t nbk2 = build_p4b_s2_bkeys(seq, t, &gs, bk2);
                    for (int32_t j = 0; j < nbk2; j++) {
                        uint32_t pid = ht_lookup(p4_meta->ht_w2_k, p4_meta->ht_w2_v, p4_meta->ht_w2_mask, bk2[j] | (uint64_t)(uint8_t)y_c);
                        if (pid == 0xFFFFFFFFu) continue;
                        hw2[nhw2++] = pid;
                        for (uint32_t p = p4_meta->w2_rp[pid], p1 = p4_meta->w2_rp[pid + 1]; p < p1; p++) sc_wrd[p4_meta->w2_ci[p]] += ((int32_t)w2_v16[p]) >> 1;
                    }
                }
                if (p4_meta->use_xattn) {
                    compute_xwrd_channels(&gs, v20, y_c, ch_wt);
                    for (int ch = 0; ch < 4; ch++) {
                        int32_t g = clamp_i32(p4_meta->w_xwrd[ch] + (((int32_t)p4_meta->W_xgate_wrd_i8[c1 * 4 + ch]) << 1), 0, p4_meta->xwrd_cap[ch]);
                        if (g == 0) continue;
                        for (int32_t m = 0; m < Mc; m++) if (ch_wt[ch][m]) sc_wrd[m] += (g * (int32_t)ch_wt[ch][m]) >> 8;
                    }
                }
                int32_t wm = sc_wrd[0];
                for (int32_t m = 1; m < Mc; m++) if (sc_wrd[m] > wm) wm = sc_wrd[m];
                uint64_t wtot = 0;
                for (int32_t m = 0; m < Mc; m++) {
                    int32_t g = wm - sc_wrd[m]; if (g > lmax) g = lmax;
                    q_wrd[m] = v20->exp_lut[g]; wtot += (uint64_t)q_wrd[m];
                }
                if (wtot > 0ULL) {
                    int32_t n_neg = 0, do_pos = 0, m = 0;
                    while (m < Mc) {
                        uint64_t r64 = xorshift64star(&rng);
                        int32_t lim = (m + 4 <= Mc) ? (m + 4) : Mc;
                        for (; m < lim; m++) {
                            uint64_t r16 = r64 & 65535ULL; r64 >>= 16;
                            uint64_t lhs = r16 * wtot, rhs = ((uint64_t)(uint32_t)q_wrd[m]) << 16;
                            if (m == y_m) { if (lhs >= rhs) do_pos = 1; }
                            else if (lhs < rhs) { neg_wrd[n_neg++] = m; neg_wrd_f[m] = 1; }
                        }
                    }
                    if (do_pos || n_neg > 0) {
                        int32_t step_aux = (step_val > 1) ? (step_val >> 1) : 1;
                        if (do_pos) bias_w1[coff + y_m] = clamp_i32(bias_w1[coff + y_m] + 1, -1024, 1024);
                        for (int32_t ni = 0; ni < n_neg; ni++) bias_w1[coff + neg_wrd[ni]] = clamp_i32(bias_w1[coff + neg_wrd[ni]] - 1, -1024, 1024);
                        for (int32_t j = 0; j < nhw1; j++) update_csr_row_i16(p4_meta->w1_rp, p4_meta->w1_ci, w1_v16, hw1[j], do_pos, y_m, neg_wrd_f, step_val, w_clamp);
                        for (int k = 0; k < 8; k++) update_csr_row_i16(p4_meta->m2_rp, p4_meta->m2_ci, m2_v16, (uint32_t)m1[k] * 256u + (uint32_t)y_c, do_pos, y_m, neg_wrd_f, step_aux, w_clamp);
                        for (int32_t j = 0; j < n_st; j++) update_csr_row_i16(p4_meta->s2_rp, p4_meta->s2_ci, s2_v16, (uint32_t)st_bits[j] * 256u + (uint32_t)y_c, do_pos, y_m, neg_wrd_f, step_aux, w_clamp);
                        for (int32_t j = 0; j < nhw2; j++) update_csr_row_i16(p4_meta->w2_rp, p4_meta->w2_ci, w2_v16, hw2[j], do_pos, y_m, neg_wrd_f, step_aux, w_clamp);
                        for (int32_t ni = 0; ni < n_neg; ni++) neg_wrd_f[neg_wrd[ni]] = 0;
                    }
                }
            }

            gen_state_step(
                &gs, y_tok, v20->tok_to_cls, p4_meta->lower_id, v20->sig_doc,
                p4_meta->sent_end_tok, p4_meta->list_start_tok, v20->nl_id,
                p4_meta->quote_id, p4_meta->lparen_id, p4_meta->rparen_id
            );
        }
    }
}

/* ======================================================================================
 * 8. 100% LIVE CAUSAL EVALUATOR (CLOCK_MONOTONIC, EXACT BPB + CAUSAL TOP-1/TOP-3!)
 * ====================================================================================== */

void eval_v23_live_int8(
    const V20FrozenCtx *v20,
    const Pass4ECtx    *p4,
    int32_t             n_pairs,
    const uint32_t     *pair_offs,
    const uint32_t     *resp_starts,
    const uint16_t     *flat_ids,
    const uint32_t     *resp_wrd_off,
    const uint8_t      *p_mode_list,
    const uint8_t      *p_tgt_items,
    const uint8_t      *p_tgt_sents,
    const uint8_t      *p_has_ctx,
    const uint8_t      *p_inst_head_cls,
    const uint32_t     *inst_a_offs, const uint16_t *inst_a_flat,
    const uint32_t     *ctx_a_offs,  const uint16_t *ctx_a_flat,
    int32_t             run_p4e,       /* 0 = Frozen v20 Alone baseline, 1 = Fused / P4-Only */
    int32_t            *out_cls_scores,/* [N_resp * 256] */
    int32_t            *out_wrd_scores,/* [resp_wrd_off[N_resp]] */
    int32_t            *out_top1_cnt,
    int32_t            *out_top3_cnt,
    uint64_t           *out_decode_ns
) {
    V20RollingState v20_st;
    GenStateV23 gs;
    int32_t sc_cls[256], sc_wrd[64], q_loc[64];
    int32_t top1 = 0, top3 = 0;
    uint64_t total_ns = 0;
    int32_t lmax = v20->exp_lut_len - 1;
    int64_t r = 0;

    for (int32_t pi = 0; pi < n_pairs; pi++) {
        uint32_t p0 = pair_offs[pi], p1 = pair_offs[pi + 1];
        int32_t L = (int32_t)(p1 - p0), rs = (int32_t)resp_starts[pi];
        const uint16_t *seq = flat_ids + p0;

        v20_state_reset(&v20_st);
        gen_state_init(
            &gs, v20->sig_doc, p_mode_list[pi], p_tgt_items[pi], p_tgt_sents[pi],
            p_has_ctx[pi], p_inst_head_cls[pi],
            inst_a_flat + inst_a_offs[pi], (int32_t)(inst_a_offs[pi + 1] - inst_a_offs[pi]),
            ctx_a_flat  + ctx_a_offs[pi],  (int32_t)(ctx_a_offs[pi + 1]  - ctx_a_offs[pi])
        );

        for (int32_t t = 1; t < L; t++) {
            if (p4->use_v20 || !run_p4e) v20_state_advance(v20, &v20_st, seq, t);
            if (t < rs) continue;

            uint16_t y_tok = seq[t];
            uint8_t  c1    = v20->tok_to_cls[seq[t - 1]];
            int32_t  y_c   = (int32_t)v20->tok_to_cls[y_tok];
            int32_t  true_Mc = (int32_t)(v20->cls_off[y_c + 1] - v20->cls_off[y_c]);

            struct timespec ts0, ts1;
            clock_gettime(CLOCK_MONOTONIC, &ts0);

            if (p4->use_v20 || !run_p4e) {
                v20_step_stage1(v20, &v20_st, seq, t, sc_cls);
            } else {
                memset(sc_cls, 0, sizeof(sc_cls));
            }
            if (run_p4e) {
                add_p4e_stage1_int8(p4, v20, &gs, seq, t, sc_cls);
            }

            /* Causal Top-6 classes -> Top-3 token prediction (ZERO target peeking!) */
            int32_t top_c[6] = {-1,-1,-1,-1,-1,-1};
            int32_t top_s[6] = {-1000000000,-1000000000,-1000000000,-1000000000,-1000000000,-1000000000};
            for (int32_t c = 0; c < 256; c++) {
                int32_t s = sc_cls[c];
                if (s <= top_s[5]) continue;
                int pos = 5;
                while (pos > 0 && s > top_s[pos - 1]) { top_s[pos] = top_s[pos - 1]; top_c[pos] = top_c[pos - 1]; pos--; }
                top_s[pos] = s; top_c[pos] = c;
            }
            int32_t c_max = top_s[0];
            uint64_t best_p[3] = {0, 0, 0};
            uint16_t best_t[3] = {0, 0, 0};

            for (int k = 0; k < 6; k++) {
                int32_t ck = top_c[k];
                if (ck < 0) continue;
                int32_t cg = c_max - top_s[k];
                if (cg > lmax) continue;
                uint64_t p_cls_q = (uint64_t)(uint32_t)v20->exp_lut[cg];
                if (p_cls_q == 0ULL) continue;
                uint16_t coff = v20->cls_off[ck];
                int32_t  Mc   = (int32_t)(v20->cls_off[ck + 1] - coff);
                if (Mc == 1) {
                    uint64_t jp = p_cls_q << 16;
                    uint16_t tid = v20->cls_members[coff];
                    if (jp > best_p[2]) {
                        if (jp > best_p[0]) { best_p[2]=best_p[1]; best_t[2]=best_t[1]; best_p[1]=best_p[0]; best_t[1]=best_t[0]; best_p[0]=jp; best_t[0]=tid; }
                        else if (jp > best_p[1]) { best_p[2]=best_p[1]; best_t[2]=best_t[1]; best_p[1]=jp; best_t[1]=tid; }
                        else { best_p[2]=jp; best_t[2]=tid; }
                    }
                    continue;
                }
                if (p4->use_v20 || !run_p4e) v20_step_stage2(v20, &v20_st, c1, ck, sc_wrd);
                else memset(sc_wrd, 0, (size_t)Mc * sizeof(int32_t));
                if (run_p4e) add_p4e_stage2_int8(p4, v20, &gs, seq, t, ck, sc_wrd);

                int32_t wm = sc_wrd[0];
                for (int32_t m = 1; m < Mc; m++) if (sc_wrd[m] > wm) wm = sc_wrd[m];
                uint64_t wtot = 0;
                for (int32_t m = 0; m < Mc; m++) {
                    int32_t g = wm - sc_wrd[m]; if (g > lmax) g = lmax;
                    q_loc[m] = v20->exp_lut[g]; wtot += (uint64_t)q_loc[m];
                }
                if (wtot == 0ULL) continue;
                for (int32_t m = 0; m < Mc; m++) {
                    uint64_t jp = (p_cls_q * (((uint64_t)(uint32_t)q_loc[m]) << 16)) / wtot;
                    if (jp > best_p[2]) {
                        uint16_t tid = v20->cls_members[coff + m];
                        if (jp > best_p[0]) { best_p[2]=best_p[1]; best_t[2]=best_t[1]; best_p[1]=best_p[0]; best_t[1]=best_t[0]; best_p[0]=jp; best_t[0]=tid; }
                        else if (jp > best_p[1]) { best_p[2]=best_p[1]; best_t[2]=best_t[1]; best_p[1]=jp; best_t[1]=tid; }
                        else { best_p[2]=jp; best_t[2]=tid; }
                    }
                }
            }

            clock_gettime(CLOCK_MONOTONIC, &ts1);
            total_ns += (uint64_t)(ts1.tv_sec - ts0.tv_sec) * 1000000000ULL + (uint64_t)(ts1.tv_nsec - ts0.tv_nsec);

            if (best_t[0] == y_tok) { top1++; top3++; }
            else if (best_t[1] == y_tok || best_t[2] == y_tok) { top3++; }

            /* Save exact Stage-1 & true-class Stage-2 logits for exact lossless chain-rule BPB */
            memcpy(out_cls_scores + (size_t)r * 256u, sc_cls, 256u * sizeof(int32_t));
            int32_t *ow = out_wrd_scores + resp_wrd_off[r];
            if (true_Mc <= 1) {
                ow[0] = 0;
            } else {
                if (p4->use_v20 || !run_p4e) v20_step_stage2(v20, &v20_st, c1, y_c, ow);
                else memset(ow, 0, (size_t)true_Mc * sizeof(int32_t));
                if (run_p4e) add_p4e_stage2_int8(p4, v20, &gs, seq, t, y_c, ow);
            }

            gen_state_step(
                &gs, y_tok, v20->tok_to_cls, p4->lower_id, v20->sig_doc,
                p4->sent_end_tok, p4->list_start_tok, v20->nl_id,
                p4->quote_id, p4->lparen_id, p4->rparen_id
            );
            r++;
        }
    }
    *out_top1_cnt = top1;
    *out_top3_cnt = top3;
    *out_decode_ns = total_ns;
}

/* ======================================================================================
 * 9. 100% LIVE ZERO-FLOAT 50-100 TOKEN GENERATOR (FORBIDDEN-CAM, NO-LOOP, CLEAN EOS!)
 * ====================================================================================== */

int32_t generate_v23_live_int8(
    const V20FrozenCtx *v20,
    const Pass4ECtx    *p4,
    int32_t             run_p4e,
    const uint16_t     *prompt_ids,
    int32_t             prompt_len,
    int32_t             ctx_start,        /* >=0 if context exists in prompt, else -1 */
    int32_t             ctx_end,
    uint8_t             mode_list,
    uint8_t             target_items,
    uint8_t             target_sents,
    uint8_t             has_ctx,
    uint8_t             inst_head_cls,
    uint8_t             no_repeat_content,
    const uint16_t     *inst_a, int32_t n_inst_a,
    const uint16_t     *ctx_a,  int32_t n_ctx_a,
    const uint8_t      *forbid_tok,       /* [V] 1 = strictly forbidden token */
    const uint16_t     *forbid_seqs,      /* [n_fseq * V23_MAX_FSEQ_L] lower_ids */
    const uint8_t      *forbid_seq_lens,  /* [n_fseq] */
    int32_t             n_fseq,
    const uint8_t      *idf_q8,           /* [V] for no-repeat-content & content recency */
    int32_t             max_new_toks,
    int32_t             min_new_toks,
    int32_t             top_k,            /* 1 = greedy, 4 = sharp integer top-4 */
    int32_t             recency_pen,      /* content-only Guardrail-2 recency penalty */
    uint64_t            seed,
    uint16_t           *out_gen_ids,      /* [max_new_toks] */
    uint64_t           *out_gen_ns
) {
    int32_t max_seq = prompt_len + max_new_toks + 4;
    uint16_t *seq = (uint16_t *)malloc((size_t)max_seq * sizeof(uint16_t));
    if (!seq) return 0;
    memcpy(seq, prompt_ids, (size_t)prompt_len * sizeof(uint16_t));

    /* Track emitted content lower_ids for no-repeat-content constraint */
    uint8_t *used_low = (uint8_t *)calloc((size_t)v20->V, 1);
    if (!used_low) { free(seq); return 0; }

    V20RollingState v20_st;
    v20_state_reset(&v20_st);
    for (int32_t t = 1; t < prompt_len; t++) {
        if (p4->use_v20 || !run_p4e) v20_state_advance(v20, &v20_st, seq, t);
    }

    GenStateV23 gs;
    gen_state_init(
        &gs, v20->sig_doc, mode_list, target_items, target_sents,
        has_ctx, inst_head_cls, inst_a, n_inst_a, ctx_a, n_ctx_a
    );

    uint64_t rng = seed ? seed : 0x3c6ef372fe94f82bULL;
    int32_t sc_cls[256], sc_wrd[64], q_loc[64];
    int32_t lmax = v20->exp_lut_len - 1;
    int32_t K_use = (top_k < 1) ? 1 : ((top_k > 8) ? 8 : top_k);
    uint64_t total_ns = 0;
    int32_t n_gen = 0;
    int32_t cur_len = prompt_len;
    int32_t consec_ctx_copy = 0;

    for (int32_t step = 0; step < max_new_toks; step++) {
        struct timespec ts0, ts1;
        clock_gettime(CLOCK_MONOTONIC, &ts0);

        if (p4->use_v20 || !run_p4e) v20_state_advance(v20, &v20_st, seq, cur_len);

        uint8_t c1 = v20->tok_to_cls[seq[cur_len - 1]];
        if (p4->use_v20 || !run_p4e) v20_step_stage1(v20, &v20_st, seq, cur_len, sc_cls);
        else memset(sc_cls, 0, sizeof(sc_cls));
        if (run_p4e) add_p4e_stage1_int8(p4, v20, &gs, seq, cur_len, sc_cls);

        /* Structural target-count guidance in pure integer logic (only when confident target > 0!) */
        uint8_t nl_cls = v20->tok_to_cls[v20->nl_id];
        if (run_p4e && target_sents > 0 && gs.resp_sent_cnt >= (int32_t)target_sents && gs.prev_is_se) {
            /* Cleanly terminate right after reaching requested sentence count */
            clock_gettime(CLOCK_MONOTONIC, &ts1);
            total_ns += (uint64_t)(ts1.tv_sec - ts0.tv_sec) * 1000000000ULL + (uint64_t)(ts1.tv_nsec - ts0.tv_nsec);
            break;
        }
        if (run_p4e && target_items > 0) {
            if (gs.list_item_cnt >= (int32_t)target_items && gs.line_pos >= 5 && (gs.prev_is_se || gs.prev_is_nl)) {
                clock_gettime(CLOCK_MONOTONIC, &ts1);
                total_ns += (uint64_t)(ts1.tv_sec - ts0.tv_sec) * 1000000000ULL + (uint64_t)(ts1.tv_nsec - ts0.tv_nsec);
                break;
            }
            if (gs.list_item_cnt < (int32_t)target_items && gs.prev_is_nl && step > 0) {
                /* Do NOT prematurely emit \n\n before target_items completed! */
                sc_cls[nl_cls] -= 2048;
            }
        }
        if (step < min_new_toks && gs.prev_is_nl) {
            sc_cls[nl_cls] -= 2048;
        }

        /* Check Top-24 concept classes (handles all_lowercase / Forbidden-CAM masking cleanly!) */
        int32_t top_c[24], top_s[24];
        for (int i = 0; i < 24; i++) { top_c[i] = -1; top_s[i] = -1000000000; }
        for (int32_t c = 0; c < 256; c++) {
            int32_t s = sc_cls[c];
            if (s <= top_s[23]) continue;
            int pos = 23;
            while (pos > 0 && s > top_s[pos - 1]) { top_s[pos] = top_s[pos - 1]; top_c[pos] = top_c[pos - 1]; pos--; }
            top_s[pos] = s; top_c[pos] = c;
        }
        int32_t c_max = top_s[0];
        uint64_t cand_p[8] = {0};
        uint16_t cand_t[8] = {0};

        /* Pre-check active multi-BPE-token forbidden sequence next tokens */
        uint16_t fseq_ban_low[V23_MAX_FSEQ];
        int32_t  n_fseq_ban = 0;
        for (int32_t fi = 0; fi < n_fseq; fi++) {
            int32_t fl = (int32_t)forbid_seq_lens[fi];
            if (fl < 2 || cur_len - prompt_len < fl - 1) continue;
            const uint16_t *fs = forbid_seqs + (size_t)fi * V23_MAX_FSEQ_L;
            int match = 1;
            for (int32_t u = 0; u < fl - 1; u++) {
                if (p4->lower_id[seq[cur_len - (fl - 1) + u]] != fs[u]) { match = 0; break; }
            }
            if (match && n_fseq_ban < V23_MAX_FSEQ) fseq_ban_low[n_fseq_ban++] = fs[fl - 1];
        }

        for (int k = 0; k < 24; k++) {
            int32_t ck = top_c[k];
            if (ck < 0) continue;
            int32_t cg = c_max - top_s[k];
            if (cg > lmax) continue;
            uint64_t p_cls_q = (uint64_t)(uint32_t)v20->exp_lut[cg];
            if (p_cls_q == 0ULL) continue;

            uint16_t coff = v20->cls_off[ck];
            int32_t  Mc   = (int32_t)(v20->cls_off[ck + 1] - coff);

            if (Mc == 1) {
                uint16_t tid = v20->cls_members[coff];
                /* Hard Forbidden-CAM check */
                if (forbid_tok && forbid_tok[tid]) continue;
                int fban = 0;
                for (int32_t u = 0; u < n_fseq_ban; u++) if (p4->lower_id[tid] == fseq_ban_low[u]) { fban = 1; break; }
                if (fban) continue;
                if (step == 0 && tid == v20->nl_id) continue;
                if (step < min_new_toks && gs.prev_is_nl && tid == v20->nl_id) continue;

                int32_t pen = 0;
                /* Response-local 3-gram no-repeat (kills phrase loops on ALL tokens!) */
                if (cur_len >= prompt_len + 3) {
                    uint16_t p1 = seq[cur_len - 1], p2 = seq[cur_len - 2];
                    int32_t lo3 = prompt_len + 2;
                    for (int32_t q = lo3; q < cur_len; q++) {
                        if (seq[q - 2] == p2 && seq[q - 1] == p1 && seq[q] == tid) { pen += 1536; break; }
                    }
                }
                int32_t adj_cg = cg + pen;
                uint64_t jp = (adj_cg > lmax) ? 1ULL : (((uint64_t)(uint32_t)v20->exp_lut[adj_cg]) << 16);
                if (jp > cand_p[K_use - 1]) {
                    int pos = K_use - 1;
                    while (pos > 0 && jp > cand_p[pos - 1]) { cand_p[pos] = cand_p[pos - 1]; cand_t[pos] = cand_t[pos - 1]; pos--; }
                    cand_p[pos] = jp; cand_t[pos] = tid;
                }
                continue;
            }

            if (p4->use_v20 || !run_p4e) v20_step_stage2(v20, &v20_st, c1, ck, sc_wrd);
            else memset(sc_wrd, 0, (size_t)Mc * sizeof(int32_t));
            if (run_p4e) add_p4e_stage2_int8(p4, v20, &gs, seq, cur_len, ck, sc_wrd);

            /* Apply penalties & hard masks inside Stage-2 */
            uint8_t skip_m[64];
            memset(skip_m, 0, (size_t)Mc);
            int32_t n_valid = 0;
            for (int32_t m = 0; m < Mc; m++) {
                uint16_t tid = v20->cls_members[coff + m];
                if (forbid_tok && forbid_tok[tid]) { skip_m[m] = 1; continue; }
                int fban = 0;
                for (int32_t u = 0; u < n_fseq_ban; u++) if (p4->lower_id[tid] == fseq_ban_low[u]) { fban = 1; break; }
                if (fban) { skip_m[m] = 1; continue; }
                if (no_repeat_content && idf_q8[tid] >= 120u && used_low[p4->lower_id[tid]]) {
                    sc_wrd[m] -= 2048;
                }
                /* Content-only Guardrail-2 recency penalty (NEVER breaks singleton grammar!) */
                if (recency_pen > 0 && ck >= 24 && cur_len > prompt_len) {
                    int32_t lo_r = (cur_len - prompt_len > 20) ? (cur_len - 20) : prompt_len;
                    uint16_t tlow = p4->lower_id[tid];
                    for (int32_t q = cur_len - 1; q >= lo_r; q--) {
                        if (p4->lower_id[seq[q]] == tlow) {
                            int32_t dist = cur_len - q;
                            sc_wrd[m] -= (dist <= 6) ? recency_pen : (recency_pen >> 1);
                            break;
                        }
                    }
                }
                /* Response-local 3-gram no-repeat */
                if (cur_len >= prompt_len + 3) {
                    uint16_t p1 = seq[cur_len - 1], p2 = seq[cur_len - 2];
                    for (int32_t q = prompt_len + 2; q < cur_len; q++) {
                        if (seq[q - 2] == p2 && seq[q - 1] == p1 && seq[q] == tid) { sc_wrd[m] -= 1536; break; }
                    }
                }
                /* Gentle anti-verbatim-copy nudge during grounded summarization if >3 consecutive ctx words copied */
                if (has_ctx && consec_ctx_copy >= 3 && ctx_start >= 0 && ctx_end > ctx_start + 3) {
                    uint16_t p1 = seq[cur_len - 1], p2 = seq[cur_len - 2];
                    for (int32_t q = ctx_start + 2; q < ctx_end; q++) {
                        if (seq[q - 2] == p2 && seq[q - 1] == p1 && seq[q] == tid) { sc_wrd[m] -= 512; break; }
                    }
                }
                n_valid++;
            }
            if (n_valid == 0) continue;

            int32_t wm = -1000000000;
            for (int32_t m = 0; m < Mc; m++) if (!skip_m[m] && sc_wrd[m] > wm) wm = sc_wrd[m];
            uint64_t wtot = 0;
            for (int32_t m = 0; m < Mc; m++) {
                if (skip_m[m]) { q_loc[m] = 0; continue; }
                int32_t g = wm - sc_wrd[m]; if (g > lmax) g = lmax;
                q_loc[m] = v20->exp_lut[g]; wtot += (uint64_t)q_loc[m];
            }
            if (wtot == 0ULL) continue;
            for (int32_t m = 0; m < Mc; m++) {
                if (skip_m[m]) continue;
                uint64_t jp = (p_cls_q * (((uint64_t)(uint32_t)q_loc[m]) << 16)) / wtot;
                if (jp > cand_p[K_use - 1]) {
                    uint16_t tid = v20->cls_members[coff + m];
                    int pos = K_use - 1;
                    while (pos > 0 && jp > cand_p[pos - 1]) { cand_p[pos] = cand_p[pos - 1]; cand_t[pos] = cand_t[pos - 1]; pos--; }
                    cand_p[pos] = jp; cand_t[pos] = tid;
                }
            }
        }

        uint16_t pick = cand_t[0];
        if (K_use > 1) {
            /* Temperature-sharpened pure-integer sampling: square top-k probs (T=0.5) to preserve syntax! */
            uint64_t sp[8], sum_p = 0;
            for (int i = 0; i < K_use; i++) {
                uint64_t v = cand_p[i] >> 12;
                sp[i] = v * v;
                sum_p += sp[i];
            }
            if (sum_p > 0ULL) {
                uint64_t rv = xorshift64star(&rng) % sum_p;
                uint64_t acc = 0;
                for (int i = 0; i < K_use; i++) {
                    acc += sp[i];
                    if (rv < acc) { pick = cand_t[i]; break; }
                }
            }
        }

        clock_gettime(CLOCK_MONOTONIC, &ts1);
        total_ns += (uint64_t)(ts1.tv_sec - ts0.tv_sec) * 1000000000ULL + (uint64_t)(ts1.tv_nsec - ts0.tv_nsec);

        /* Clean `<eos>` stop on double newline `\n\n` */
        if (step >= min_new_toks && gs.prev_is_nl && pick == v20->nl_id) {
            break;
        }

        /* Track consecutive verbatim context copying for summarization originality */
        if (has_ctx && ctx_start >= 0 && ctx_end > ctx_start + 1 && cur_len > prompt_len) {
            int in_ctx_bi = 0;
            uint16_t p1 = seq[cur_len - 1];
            for (int32_t q = ctx_start + 1; q < ctx_end; q++) {
                if (seq[q - 1] == p1 && seq[q] == pick) { in_ctx_bi = 1; break; }
            }
            if (in_ctx_bi) consec_ctx_copy++; else consec_ctx_copy = 0;
        }

        seq[cur_len++] = pick;
        out_gen_ids[n_gen++] = pick;
        if (idf_q8[pick] >= 120u) used_low[p4->lower_id[pick]] = 1;

        gen_state_step(
            &gs, pick, v20->tok_to_cls, p4->lower_id, v20->sig_doc,
            p4->sent_end_tok, p4->list_start_tok, v20->nl_id,
            p4->quote_id, p4->lparen_id, p4->rparen_id
        );
    }

    free(used_low);
    free(seq);
    if (out_gen_ns) *out_gen_ns = total_ns;
    return n_gen;
}
