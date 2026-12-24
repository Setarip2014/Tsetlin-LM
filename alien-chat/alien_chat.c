/*
 * alien_chat.c — Pure-Integer Interactive Chat, Rollout-Veto & Gate-3 Defeasible
 *                Blackboard Reasoning Engine for Alien-Chat (0 FP, 0 Backprop)
 *
 * Unifies:
 *   1. 41.96 MiB V=8192 Blackboard-Native HD-TM v11 Generator (hd_tm_chat.c)
 *   2. Pure-C99 SentencePiece BPE-8192 Codec (bpe_codec.h, 0 Python at runtime)
 *   3. Modular Learned Pure-Tsetlin Veto Critics (FluencyVetoTM 1.5 KiB + BBVetoTM 0.75 KiB)
 *      + Receding-Horizon Rollout Tree Search (M=16/32, H=8, commit 2)
 *   4. Gate-3 Open-Slot Defeasible Relational Blackboard + Veto-BFS Co-Processor (nl_blackboard.h)
 *
 * Compile:
 *   gcc -std=c99 -O3 -march=native -pthread -Wall -Wextra -Werror -o alien_chat alien_chat.c
 */

#define HD_TM_CHAT_LIB
#include "hd_tm_chat.c"
#include "bpe_codec.h"
#include "nl_blackboard.h"
#include "assoc_mem.h"

/* ---------- Modular Pure-Tsetlin Veto Critics (Fluency 1.5 KiB + BB 0.75 KiB) ---------- */

#define FLU_CLAUSES  48
#define FLU_FEAT     32
#define BBV_CLAUSES  24
#define BBV_FEAT     16

typedef struct {
    int8_t ta_pos[FLU_CLAUSES][FLU_FEAT];
    int8_t ta_neg[FLU_CLAUSES][FLU_FEAT];
} ChatFluencyVetoTM;

typedef struct {
    int8_t ta_pos[BBV_CLAUSES][BBV_FEAT];
    int8_t ta_neg[BBV_CLAUSES][BBV_FEAT];
} ChatBBVetoTM;

static void flu_veto_init(ChatFluencyVetoTM *tm) {
    memset(tm->ta_pos, (int8_t)-1, sizeof(tm->ta_pos));
    memset(tm->ta_neg, (int8_t)-1, sizeof(tm->ta_neg));
}

static void bbv_veto_init(ChatBBVetoTM *tm) {
    memset(tm->ta_pos, (int8_t)-1, sizeof(tm->ta_pos));
    memset(tm->ta_neg, (int8_t)-1, sizeof(tm->ta_neg));
}

static inline int flu_veto_eval(const ChatFluencyVetoTM *tm, uint32_t x) {
    for (int c = 0; c < FLU_CLAUSES; c++) {
        int has_lit = 0, ok = 1;
        for (int j = 0; j < FLU_FEAT; j++) {
            int b = (int)((x >> j) & 1U);
            if (tm->ta_pos[c][j] >= 0) { has_lit = 1; if (!b) { ok = 0; break; } }
            if (tm->ta_neg[c][j] >= 0) { has_lit = 1; if ( b) { ok = 0; break; } }
        }
        if (has_lit && ok) return 1;
    }
    return 0;
}

static inline int bbv_veto_eval(const ChatBBVetoTM *tm, uint16_t x) {
    for (int c = 0; c < BBV_CLAUSES; c++) {
        int has_lit = 0, ok = 1;
        for (int j = 0; j < BBV_FEAT; j++) {
            int b = (int)((x >> j) & 1U);
            if (tm->ta_pos[c][j] >= 0) { has_lit = 1; if (!b) { ok = 0; break; } }
            if (tm->ta_neg[c][j] >= 0) { has_lit = 1; if ( b) { ok = 0; break; } }
        }
        if (has_lit && ok) return 1;
    }
    return 0;
}

static void flu_veto_train(ChatFluencyVetoTM *tm, uint32_t x, int is_bad, int bucket, uint64_t *rng) {
    for (int c = 0; c < FLU_CLAUSES; c++) {
        int ok = 1;
        for (int j = 0; j < FLU_FEAT; j++) {
            int b = (int)((x >> j) & 1U);
            if (tm->ta_pos[c][j] >= 0 && !b) { ok = 0; break; }
            if (tm->ta_neg[c][j] >= 0 &&  b) { ok = 0; break; }
        }
        if (is_bad) {
            if ((c % 4) != (bucket & 3)) continue;
            if ((xorshift64star(rng) & 3ULL) != 0ULL) continue;
            if (ok) {
                for (int j = 0; j < FLU_FEAT; j++) {
                    int b = (int)((x >> j) & 1U);
                    if (b) { if ((xorshift64star(rng) & 3ULL) == 0ULL) g3_ta_step(&tm->ta_pos[c][j], +1); g3_ta_step(&tm->ta_neg[c][j], -1); }
                    else   { if ((xorshift64star(rng) & 3ULL) == 0ULL) g3_ta_step(&tm->ta_neg[c][j], +1); g3_ta_step(&tm->ta_pos[c][j], -1); }
                }
            } else if ((xorshift64star(rng) & 7ULL) == 0ULL) {
                for (int j = 0; j < FLU_FEAT; j++) { g3_ta_step(&tm->ta_pos[c][j], -1); g3_ta_step(&tm->ta_neg[c][j], -1); }
            }
        } else if (ok) {
            for (int j = 0; j < FLU_FEAT; j++) {
                int b = (int)((x >> j) & 1U);
                if (!b && tm->ta_pos[c][j] < 0) g3_ta_step(&tm->ta_pos[c][j], +1);
                if ( b && tm->ta_neg[c][j] < 0) g3_ta_step(&tm->ta_neg[c][j], +1);
            }
        }
    }
}

static void bbv_veto_train(ChatBBVetoTM *tm, uint16_t x, int is_bad, int bucket, uint64_t *rng) {
    for (int c = 0; c < BBV_CLAUSES; c++) {
        int ok = 1;
        for (int j = 0; j < BBV_FEAT; j++) {
            int b = (int)((x >> j) & 1U);
            if (tm->ta_pos[c][j] >= 0 && !b) { ok = 0; break; }
            if (tm->ta_neg[c][j] >= 0 &&  b) { ok = 0; break; }
        }
        if (is_bad) {
            if ((c % 3) != (bucket % 3)) continue;
            if ((xorshift64star(rng) & 3ULL) != 0ULL) continue;
            if (ok) {
                for (int j = 0; j < BBV_FEAT; j++) {
                    int b = (int)((x >> j) & 1U);
                    if (b) { if ((xorshift64star(rng) & 3ULL) == 0ULL) g3_ta_step(&tm->ta_pos[c][j], +1); g3_ta_step(&tm->ta_neg[c][j], -1); }
                    else   { if ((xorshift64star(rng) & 3ULL) == 0ULL) g3_ta_step(&tm->ta_neg[c][j], +1); g3_ta_step(&tm->ta_pos[c][j], -1); }
                }
            } else if ((xorshift64star(rng) & 7ULL) == 0ULL) {
                for (int j = 0; j < BBV_FEAT; j++) { g3_ta_step(&tm->ta_pos[c][j], -1); g3_ta_step(&tm->ta_neg[c][j], -1); }
            }
        } else if (ok) {
            for (int j = 0; j < BBV_FEAT; j++) {
                int b = (int)((x >> j) & 1U);
                if (!b && tm->ta_pos[c][j] < 0) g3_ta_step(&tm->ta_pos[c][j], +1);
                if ( b && tm->ta_neg[c][j] < 0) g3_ta_step(&tm->ta_neg[c][j], +1);
            }
        }
    }
}

/* ---------- Rollout Diagnostics & Feature Extraction (0 FP) ---------- */

typedef struct {
    uint64_t sum_nll_q32;
    uint64_t max_nll_q32;
    int      n_toks;
    int      spikes_hi;
    int      rep2;
    int      rep3;
    int      rep4;
    int      bad_tag;
    int      ungr_name;
    int      pron_clash;
    int      restart_once;
    int      named_reuse;
    int      role_reuse;
    int      pron_match;
    int      pkw_hits;
} RolloutStats;

static void analyze_rollout(
    const uint16_t *hist, int h_len,
    const uint16_t *cand, int c_len,
    const uint64_t *cand_nll_q32,
    const DynEntityBB *bb_base,
    const ThreadCtx *tc_base,
    const MorphTable *mt,
    const Config *cfg,
    int in_chat_reply,
    RolloutStats *st
) {
    memset(st, 0, sizeof(*st));
    st->n_toks = c_len;
    uint16_t seq[1024];
    int keep = (h_len > 768) ? 768 : h_len;
    if (keep > 0) memcpy(seq, hist + (h_len - keep), (size_t)keep * sizeof(uint16_t));
    for (int i = 0; i < c_len && keep + i < 1024; i++) seq[keep + i] = cand[i];
    int total = keep + c_len;
    if (total > 1024) total = 1024;

    int only_fem  = ((bb_base->gender_mask & 3U) == 1U) ? 1 : 0;
    int only_masc = ((bb_base->gender_mask & 3U) == 2U) ? 1 : 0;
    uint32_t pkw_hit_mask = 0U;

    for (int i = 0; i < c_len; i++) {
        uint16_t tok = cand[i];
        uint64_t nll = cand_nll_q32[i];
        st->sum_nll_q32 += nll;
        if (nll > st->max_nll_q32) st->max_nll_q32 = nll;
        if (nll > (7ULL << 32)) st->spikes_hi++;

        /* Reject role tag leakage inside assistant replies */
        if (in_chat_reply && ((int)tok == cfg->user_id || (int)tok == cfg->asst_id ||
                              (int)tok == cfg->thought_id || (int)tok == cfg->bos_id || (int)tok == 0)) {
            st->bad_tag = 1;
        }

        /* Count distinct unused prompt keywords grounded by this chat rollout */
        if (in_chat_reply && tc_base && tc_base->pkw_n > 0U) {
            for (int j = 0; j < (int)tc_base->pkw_n; j++) {
                if (!tc_base->pkw_used[j] && tc_base->pkw_tok[j] == tok && !(pkw_hit_mask & (1U << j))) {
                    pkw_hit_mask |= (1U << j);
                    st->pkw_hits++;
                    break;
                }
            }
        }

        int pos = keep + i;
        /* Repetition checks: rep2 local (64 toks), rep3/rep4 full REPL history (up to 768 toks!) */
        if (pos >= 3) {
            for (int j = (pos > 64 ? pos - 64 : 0); j <= pos - 2; j++) {
                if (seq[j] == seq[pos - 1] && seq[j + 1] == seq[pos]) { st->rep2++; break; }
            }
        }
        if (pos >= 5) {
            for (int j = 0; j <= pos - 3; j++) {
                if (seq[j] == seq[pos - 2] && seq[j + 1] == seq[pos - 1] && seq[j + 2] == seq[pos]) { st->rep3++; break; }
            }
        }
        if (pos >= 7) {
            for (int j = 0; j <= pos - 4; j++) {
                if (seq[j] == seq[pos - 3] && seq[j + 1] == seq[pos - 2] &&
                    seq[j + 2] == seq[pos - 1] && seq[j + 3] == seq[pos]) { st->rep4++; break; }
            }
        }

        /* Entity Blackboard grounding & drift checks */
        if (mt) {
            uint32_t fl = mt->flags[tok];
            if ((fl & TF_KNOWN_NAME) && bb_base->n_named >= 1) {
                int sl = dbb_tok_matches_slot_start(bb_base, tok, DBB_KIND_NAMED);
                if (sl >= 0) st->named_reuse++;
                else st->ungr_name++;
            } else if (fl & TF_ROLE_NOUN) {
                if (dbb_tok_matches_slot_start(bb_base, tok, DBB_KIND_ROLE) >= 0) st->role_reuse++;
            }
            if ((fl & TF_FEM_PRON) && only_masc) st->pron_clash++;
            else if ((fl & TF_MASC_PRON) && only_fem) st->pron_clash++;
            else if (((fl & TF_FEM_PRON) && only_fem) || ((fl & TF_MASC_PRON) && only_masc)) st->pron_match++;

            if (pos >= 1 && mt->sp[SP_ONCE] >= 0 && mt->sp[SP_UPON] >= 0 &&
                (int)seq[pos - 1] == mt->sp[SP_ONCE] && (int)tok == mt->sp[SP_UPON] &&
                ((!in_chat_reply && bb_base->pos >= 8) || (in_chat_reply && tc_base && tc_base->turn_toks >= 8))) {
                st->restart_once = 1;
            }
        }
    }
}

static inline uint32_t extract_flu_bits(const RolloutStats *st) {
    uint64_t mean_q8 = (st->n_toks > 0) ? ((st->sum_nll_q32 / (uint64_t)st->n_toks) >> 24) : 0ULL;
    uint64_t max_q8  = st->max_nll_q32 >> 24;
    uint32_t x = 0U;
    if (mean_q8 > (3ULL << 8) + 128) x |= (1U << 0);  /* > 3.5 b/tok */
    if (mean_q8 > (4ULL << 8) + 128) x |= (1U << 1);  /* > 4.5 b/tok */
    if (mean_q8 > (6ULL << 8))       x |= (1U << 2);  /* > 6.0 b/tok */
    if (mean_q8 > (8ULL << 8))       x |= (1U << 3);  /* > 8.0 b/tok */
    if (max_q8  > (8ULL << 8))       x |= (1U << 4);  /* max > 8.0 */
    if (max_q8  > (11ULL << 8))      x |= (1U << 5);  /* max > 11.0 */
    if (st->spikes_hi >= 2)          x |= (1U << 6);
    if (st->spikes_hi >= 3)          x |= (1U << 7);
    if (st->rep2 >= 2)               x |= (1U << 8);
    if (st->rep2 >= 4)               x |= (1U << 9);
    if (st->rep3 >= 1)               x |= (1U << 10);
    if (st->rep3 >= 2)               x |= (1U << 11);
    if (st->rep4 >= 1)               x |= (1U << 12);
    if (st->bad_tag)                 x |= (1U << 13);
    if (st->n_toks >= 4)             x |= (1U << 14);
    if (mean_q8 < (1ULL << 8) + 128) x |= (1U << 15); /* suspiciously low NLL (<1.5) */
    return x;
}

static inline uint16_t extract_bbv_bits(const RolloutStats *st, const DynEntityBB *bb_base) {
    uint16_t x = 0U;
    if (bb_base->n_named >= 1)            x |= (1U << 0);
    if ((bb_base->gender_mask & 3U) == 1) x |= (1U << 1);
    if ((bb_base->gender_mask & 3U) == 2) x |= (1U << 2);
    if (st->ungr_name >= 1)               x |= (1U << 3);
    if (st->pron_clash >= 1)              x |= (1U << 4);
    if (st->restart_once)                 x |= (1U << 5);
    if (st->named_reuse >= 1)             x |= (1U << 6);
    if (st->pron_match >= 1)              x |= (1U << 7);
    return x;
}

static void train_chat_critics(
    ChatFluencyVetoTM *flu, ChatBBVetoTM *bbv, uint64_t seed
) {
    flu_veto_init(flu);
    bbv_veto_init(bbv);
    uint64_t rng = seed ? seed : 1337ULL;

    /* Train FluencyVetoTM & BBVetoTM cleanly (80 epochs, never skip Type II on clean windows!) */
    for (int ep = 0; ep < 80; ep++) {
        for (int i = 0; i < 256; i++) {
            uint64_t r = xorshift64star(&rng);
            int mode = (int)(r % 6ULL);
            uint32_t x = (1U << 14);
            if (mode == 0 || mode == 1) {
                if ((r >> 8) & 1ULL) x |= (1U << 0);
                if ((r >> 9) & 1ULL) x |= (1U << 8);
                if ((r >> 10) & 1ULL) x |= (1U << 15);
                flu_veto_train(flu, x, 0, 0, &rng);
            } else if (mode == 2) {
                x |= (1U << 0) | (1U << 1) | (1U << 2) | (1U << 4) | (1U << 6);
                if ((r >> 10) & 1ULL) x |= (1U << 3) | (1U << 5) | (1U << 7);
                flu_veto_train(flu, x, 1, 0, &rng);
            } else if (mode == 3) {
                x |= (1U << 8) | (1U << 10) | (1U << 12);
                if ((r >> 11) & 1ULL) x |= (1U << 15) | (1U << 9) | (1U << 11);
                flu_veto_train(flu, x, 1, 1, &rng);
            } else if (mode == 4) {
                x |= (1U << 8) | (1U << 10) | (1U << 11);
                if ((r >> 12) & 1ULL) x |= (1U << 9);
                flu_veto_train(flu, x, 1, 2, &rng);
            } else {
                x |= (1U << 13);
                if ((r >> 13) & 1ULL) x |= (1U << 0);
                flu_veto_train(flu, x, 1, 3, &rng);
            }
        }
        for (int i = 0; i < 256; i++) {
            uint64_t r = xorshift64star(&rng);
            int mode = (int)(r % 5ULL);
            uint16_t bx = 0U;
            if ((r >> 4) & 1ULL) bx |= (1U << 0);
            int gm = (int)((r >> 5) & 3ULL);
            if (gm == 1) bx |= (1U << 1);
            else if (gm == 2) bx |= (1U << 2);
            if ((r >> 8) & 1ULL) bx |= (1U << 6);
            if ((r >> 9) & 1ULL) bx |= (1U << 7);
            if (mode == 0 || mode == 1) {
                bbv_veto_train(bbv, bx, 0, 0, &rng);
            } else if (mode == 2) {
                bx |= (1U << 0) | (1U << 3); /* ungrounded name */
                bbv_veto_train(bbv, bx, 1, 0, &rng);
            } else if (mode == 3) {
                bx |= (1U << 4); /* pronoun clash */
                bbv_veto_train(bbv, bx, 1, 1, &rng);
            } else {
                bx |= (1U << 5); /* mid-story Once upon restart */
                bbv_veto_train(bbv, bx, 1, 2, &rng);
            }
        }
    }
}

/* ---------- Unified Generator (Greedy, Sample, or Receding-Horizon Rollout-Veto) ---------- */

#define MODE_GREEDY  0
#define MODE_SAMPLE  1
#define MODE_ROLLOUT 2

static int generate_reply_tokens(
    const HDModel *m,
    const DynTree *tr,
    const Config *cfg,
    const MorphTable *mt,
    const ChatFluencyVetoTM *flu,
    const ChatBBVetoTM *bbv,
    ThreadCtx *tc,
    uint16_t *hist, int *p_hlen, int max_hist,
    uint16_t *out_toks, int max_gen,
    int mode, int M_rollouts, int H_horizon, int inv_temp_q4,
    int stop_on_end, int use_bb_veto, int use_bb_bonus,
    uint64_t *rng,
    uint64_t *out_sum_nll_q32
) {
    int gen = 0;
    uint64_t total_nll = 0ULL;
    ChatStep st;
    (void)inv_temp_q4;
    DynEntityBB bb_anchor = tc->sbb;
    ThreadCtx *scratch_ctx = (mode == MODE_ROLLOUT) ? (ThreadCtx *)chat_alloc_aligned_zero(64, sizeof(ThreadCtx)) : NULL;

    while (gen < max_gen) {
        if (mode == MODE_GREEDY) {
            chat_eval_step(m, tr, cfg, mt, tc, &st);
            uint64_t nll = 0ULL;
            uint16_t tok = chat_beam_greedy_token(m, tr, cfg, &st, 16, &nll);
            if (stop_on_end && ((int)tok == cfg->end_id || (int)tok == cfg->eos_id)) {
                ctx_advance(tc, m, cfg, mt, tok);
                break;
            }
            out_toks[gen++] = tok;
            total_nll += nll;
            if (*p_hlen < max_hist) hist[(*p_hlen)++] = tok;
            ctx_advance(tc, m, cfg, mt, tok);
        } else if (mode == MODE_SAMPLE) {
            chat_eval_step(m, tr, cfg, mt, tc, &st);
            uint64_t nll = 0ULL;
            uint16_t tok = chat_beam_sample_token(m, tr, cfg, &st, 16, 4, 1, rng, &nll);
            if (stop_on_end && ((int)tok == cfg->end_id || (int)tok == cfg->eos_id)) {
                ctx_advance(tc, m, cfg, mt, tok);
                break;
            }
            out_toks[gen++] = tok;
            total_nll += nll;
            if (*p_hlen < max_hist) hist[(*p_hlen)++] = tok;
            ctx_advance(tc, m, cfg, mt, tok);
        } else {
            /* Receding-Horizon Rollout Tree Search (M rollouts of H tokens, commit 2) */
            int best_found = 0;
            int64_t best_score = (int64_t)1 << 60;
            uint16_t best_seq[16];
            uint64_t best_nll[16];
            int best_len = 0;

            int fallback_found = 0;
            int64_t fb_score = (int64_t)1 << 60;
            uint16_t fb_seq[16];
            uint64_t fb_nll[16];
            int fb_len = 0;

            int h_lim = (H_horizon < 16) ? H_horizon : 16;
            for (int r = 0; r < M_rollouts; r++) {
                memcpy(scratch_ctx, tc, sizeof(ThreadCtx));
                uint16_t r_seq[16];
                uint64_t r_nll[16];
                int r_len = 0;
                int hit_end = 0;

                for (int h = 0; h < h_lim; h++) {
                    chat_eval_step(m, tr, cfg, mt, scratch_ctx, &st);
                    uint64_t nll = 0ULL;
                    uint16_t tok;
                    if (r == 0) {
                        tok = chat_beam_greedy_token(m, tr, cfg, &st, 16, &nll);
                    } else if ((r & 3) == 0) {
                        tok = chat_beam_sample_token(m, tr, cfg, &st, 16, 3, 0, rng, &nll);
                    } else {
                        tok = chat_beam_sample_token(m, tr, cfg, &st, 16, 4, 0, rng, &nll);
                    }
                    r_seq[r_len] = tok;
                    r_nll[r_len] = nll;
                    r_len++;
                    ctx_advance(scratch_ctx, m, cfg, mt, tok);
                    if (stop_on_end && ((int)tok == cfg->end_id || (int)tok == cfg->eos_id)) {
                        hit_end = 1;
                        break;
                    }
                }
                if (r_len == 0) continue;

                const DynEntityBB *bb_ref = (bb_anchor.n_named >= 1) ? &bb_anchor : &tc->sbb;
                RolloutStats rs;
                analyze_rollout(hist, *p_hlen, r_seq, r_len, r_nll, bb_ref, tc, mt, cfg, stop_on_end, &rs);
                uint32_t fx = extract_flu_bits(&rs);
                uint16_t bx = extract_bbv_bits(&rs, bb_ref);
                int bbv_en = use_bb_veto && !(stop_on_end && tc->assoc.active);
                int vetoed = flu_veto_eval(flu, fx) || (bbv_en && bbv_veto_eval(bbv, bx));
                if (stop_on_end && hit_end && gen + r_len < 4) vetoed = 1;

                /*
                 * Pure-integer rollout objective:
                 *  - Story mode (!stop_on_end) or active POPCNT memory: mean NLL_q12 + veto penalties.
                 *  - Free chat (stop_on_end && !assoc): Typical-set excess NLL above 1.2 b/tok (4915 Q12)
                 *    with capped prompt-keyword grounding bonus.
                 */
                int64_t mean_nll_q12 = (int64_t)((rs.sum_nll_q32 / (uint64_t)r_len) >> 20);
                int64_t nll_term = mean_nll_q12;
                if (stop_on_end && !tc->assoc.active) {
                    nll_term = (mean_nll_q12 > 4915) ? (mean_nll_q12 - 4915) : 0;
                }
                int64_t sc = nll_term + (int64_t)rs.rep2 * 640 + (int64_t)rs.rep3 * 4096 + (int64_t)rs.rep4 * 8192 + (int64_t)rs.bad_tag * 32768;
                if (use_bb_bonus) {
                    sc -= (int64_t)rs.named_reuse * 2400 + (int64_t)rs.role_reuse * 900 + (int64_t)rs.pron_match * 400;
                    if (stop_on_end) {
                        int capped_pkw = (rs.pkw_hits > 2) ? 2 : rs.pkw_hits;
                        sc -= (int64_t)capped_pkw * 900;
                    }
                    if (!(stop_on_end && tc->assoc.active)) {
                        sc += (int64_t)rs.ungr_name * 24000 + (int64_t)rs.pron_clash * 24000;
                    }
                    sc += (int64_t)rs.restart_once * 24000;
                }
                if (!vetoed && sc < best_score) {
                    best_score = sc; best_found = 1; best_len = r_len;
                    memcpy(best_seq, r_seq, (size_t)r_len * sizeof(uint16_t));
                    memcpy(best_nll, r_nll, (size_t)r_len * sizeof(uint64_t));
                }
                if (sc < fb_score) {
                    fb_score = sc; fallback_found = 1; fb_len = r_len;
                    memcpy(fb_seq, r_seq, (size_t)r_len * sizeof(uint16_t));
                    memcpy(fb_nll, r_nll, (size_t)r_len * sizeof(uint64_t));
                }
            }

            const uint16_t *win_seq = best_found ? best_seq : fb_seq;
            const uint64_t *win_nll = best_found ? best_nll : fb_nll;
            int win_len = best_found ? best_len : (fallback_found ? fb_len : 0);
            if (win_len == 0) break;

            int commit = (win_len < 2) ? win_len : 2;
            int stopped = 0;
            for (int k = 0; k < commit && gen < max_gen; k++) {
                uint16_t tok = win_seq[k];
                if (stop_on_end && ((int)tok == cfg->end_id || (int)tok == cfg->eos_id)) {
                    ctx_advance(tc, m, cfg, mt, tok);
                    stopped = 1;
                    break;
                }
                out_toks[gen++] = tok;
                total_nll += win_nll[k];
                if (*p_hlen < max_hist) hist[(*p_hlen)++] = tok;
                ctx_advance(tc, m, cfg, mt, tok);
            }
            if (stopped) break;
        }
    }

    chat_free_aligned(scratch_ctx);
    if (out_sum_nll_q32) *out_sum_nll_q32 = total_nll;
    return gen;
}

/* ---------- Automated Benchmark Suite (Stories + OOD Reasoning + Live Chat) ---------- */

static void run_bench_suite(
    const HDModel *m, const DynTree *tr, const Config *cfg, const MorphTable *mt,
    const BPECodec *bc, const ChatFluencyVetoTM *flu, const ChatBBVetoTM *bbv,
    const G3Engine *g3, const char *val_story_path, int M_roll
) {
    /* 1. Benchmark A: 40 Held-Out Val Stories (48 tokens each) comparing Greedy vs Sample vs Rollout-Veto */
    size_t n_vs = 0;
    uint16_t *vs = load_u16_slice(val_story_path, 0, 0, &n_vs);
    if (vs && n_vs > 1000) {
        /* Find story start indices (after eos_id / bos_id) */
        size_t starts[64], lens[64];
        int nst = 0;
        size_t cur = 0;
        while (cur < n_vs && nst < 40) {
            while (cur < n_vs && ((int)vs[cur] == cfg->eos_id || (int)vs[cur] == cfg->bos_id)) cur++;
            size_t s0 = cur;
            while (cur < n_vs && (int)vs[cur] != cfg->eos_id) cur++;
            if (cur - s0 >= 32) { starts[nst] = s0; lens[nst] = cur - s0; nst++; }
        }
        printf("\n=== BENCHMARK A: %d HELD-OUT V=8192 STORIES (48 TOKS, SOLO CORE) ===\n", nst);
        const char *arm_names[4] = {"Greedy(M=1)", "Sample_T08(M=1)", "Rollout_FluOnly", "Rollout_Unified_BB"};
        int arm_modes[4]  = {MODE_GREEDY, MODE_SAMPLE, MODE_ROLLOUT, MODE_ROLLOUT};
        int arm_bbv[4]    = {0, 0, 0, 1};
        int arm_bbbon[4]  = {0, 0, 0, 1};

        ThreadCtx *tc = (ThreadCtx *)chat_alloc_aligned_zero(64, sizeof(ThreadCtx));
        for (int a = 0; a < 4; a++) {
            uint64_t rng = 99991ULL;
            uint64_t t0 = chat_now_ns();
            uint64_t tot_nll_q32 = 0ULL;
            int tot_toks = 0, tot_rep3 = 0, tot_drift = 0, tot_ungr = 0, tot_pclash = 0;
            int tot_knam = 0, n_named_stories = 0;

            for (int si = 0; si < nst; si++) {
                ctx_init(tc, m, cfg, 1ULL);
                uint16_t hist[512];
                int hlen = 0;
                int plen = (lens[si] > 28) ? 28 : (int)(lens[si] / 2);
                ctx_advance(tc, m, cfg, mt, (uint16_t)cfg->bos_id);
                for (int i = 0; i < plen; i++) {
                    uint16_t tok = vs[starts[si] + (size_t)i];
                    if (hlen < 512) hist[hlen++] = tok;
                    ctx_advance(tc, m, cfg, mt, tok);
                }
                DynEntityBB base_bb = tc->sbb;
                if (base_bb.n_named >= 1) n_named_stories++;
                uint16_t gen_t[64];
                uint64_t snll = 0ULL;
                int ng = generate_reply_tokens(
                    m, tr, cfg, mt, flu, bbv, tc, hist, &hlen, 512,
                    gen_t, 48, arm_modes[a], M_roll, 8, 20, 0,
                    arm_bbv[a], arm_bbbon[a], &rng, &snll
                );
                RolloutStats rs;
                uint64_t dummy_nll[64];
                memset(dummy_nll, 0, sizeof(dummy_nll));
                analyze_rollout(hist, plen, gen_t, ng, dummy_nll, &base_bb, NULL, mt, cfg, 0, &rs);
                tot_nll_q32 += snll;
                tot_toks += ng;
                tot_rep3 += rs.rep3;
                if (rs.ungr_name || rs.pron_clash || rs.restart_once) tot_drift++;
                if (rs.ungr_name) tot_ungr++;
                if (rs.pron_clash) tot_pclash++;
                if (base_bb.n_named >= 1 && rs.named_reuse >= 1) tot_knam++;
            }
            uint64_t dt_ns = chat_now_ns() - t0;
            uint64_t nll_milli = (tot_toks > 0) ? ((tot_nll_q32 / (uint64_t)tot_toks) * 1000ULL >> 32) : 0ULL;
            uint64_t rep3_bp   = (tot_toks > 0) ? ((uint64_t)tot_rep3 * 10000ULL / (uint64_t)tot_toks) : 0ULL;
            uint64_t tps       = (dt_ns > 0) ? ((uint64_t)tot_toks * 1000000000ULL / dt_ns) : 0ULL;
            int kn_pct = (n_named_stories > 0) ? (tot_knam * 1000 / n_named_stories) : 0;
            printf("  ARM_A=%s | NLL=%llu.%03llu | Rep3=%llu.%02llu%% | AnyDrift=%d/%d | Ungr=%d | PClash=%d | KeepNam=%d.%d%% (%d/%d) | tok_s=%llu\n",
                   arm_names[a],
                   (unsigned long long)(nll_milli / 1000ULL), (unsigned long long)(nll_milli % 1000ULL),
                   (unsigned long long)(rep3_bp / 100ULL), (unsigned long long)(rep3_bp % 100ULL),
                   tot_drift, nst, tot_ungr, tot_pclash,
                   kn_pct / 10, kn_pct % 10, tot_knam, n_named_stories,
                   (unsigned long long)tps);
        }
        chat_free_aligned(tc);
        free(vs);
    }

    /* 2. Benchmark B: 100% Unseen-Entity Multi-Hop Defeasible QA + Retraction Planning via Gate-3 Co-Processor */
    printf("\n=== BENCHMARK B: GATE-3 OPEN-SLOT DEFEASIBLE REASONING IN LIVE CHAT ===\n");
    {
        int vt_tp = 0, vt_fp = 0, vt_fn = 0, vt_tn = 0;
        for (int act = 0; act < 4; act++) {
            for (int mask = 0; mask < 256; mask++) {
                int dead = (mask >> 0) & 1, door = (mask >> 1) & 1, lock = (mask >> 2) & 1, coll = (mask >> 3) & 1;
                int same = (mask >> 4) & 1, carr = (mask >> 5) & 1, hkey = (mask >> 6) & 1, loos = (mask >> 7) & 1;
                int legal = 0;
                if (!dead) {
                    if (act == 0) legal = (door && !lock && !coll && !same);
                    else if (act == 1) legal = (loos && !carr);
                    else if (act == 2) legal = carr;
                    else legal = (door && lock && !coll && hkey);
                }
                uint16_t vx = (uint16_t)((1U << act) | (dead << 4) | (door << 5) | (lock << 6) |
                                         (coll << 7) | (same << 8) | (carr << 9) | (hkey << 10) | (loos << 11));
                int pred_ill = g3_veto_is_illegal(&g3->veto, act, vx);
                if (!legal && pred_ill) vt_tp++;
                else if (legal && pred_ill) vt_fp++;
                else if (!legal && !pred_ill) vt_fn++;
                else vt_tn++;
            }
        }
        printf("  G3VetoTM_Exhaustive: %d/1024 exact (TP=%d FP=%d FN=%d TN=%d)\n",
               vt_tp + vt_tn, vt_tp, vt_fp, vt_fn, vt_tn);
    }
    static const struct { const char *q; const char *expect_sub; } LOGIC_TESTS[] = {
        {"The citadel is north of the observatory. The observatory is north of the cloister. The cloister is north of the sanctum. Is the citadel north of the sanctum?", "Yes"},
        {"The citadel is north of the observatory. The observatory is north of the cloister. Is the cloister north of the citadel?", "No"},
        {"Marcus was in the courtyard holding the silver key. Elena waited in the belfry. Marcus walked to the belfry and gave the silver key to Elena. Then Elena went to the conservatory and dropped it there. Where is the silver key?", "conservatory"},
        {"Marcus was in the courtyard holding the silver key. Elena waited in the belfry. Marcus walked to the belfry and gave the silver key to Elena. Who has the silver key?", "elena"},
        {"Marcus was in the courtyard holding the silver key. Elena waited in the belfry. Marcus walked to the belfry and gave the silver key to Elena. Then Elena dropped it in the belfry. Who has the silver key?", "Nobody"},
        {"Tariq is in the atrium. There is a door from the atrium to the gallery. There is a door from the gallery to the crypt. The corridor between the gallery and the crypt collapsed. Can Tariq reach the crypt?", "No"},
        {"Nadia is in the pavilion. There is a door from the pavilion to the terrace. There is a door from the terrace to the sanctum. The amber key is in the pavilion. The relic is inside the sanctum. The door between the terrace and the sanctum is locked and requires the amber key. How can Nadia get the relic?", "pick up the amber_key, then go to the terrace, then unlock the sanctum, then go to the sanctum, then pick up the relic"},
        {"Victor is in the rotunda. There is a door from the rotunda to the cloister. There is a door from the cloister to the belfry. The jade key is in the cloister. The sapphire is inside the belfry. The door between the cloister and the belfry is locked and requires the jade key. How can Victor get the sapphire?", "go to the cloister, then pick up the jade_key, then unlock the belfry, then go to the belfry, then pick up the sapphire"},
        {NULL, NULL}
    };
    int l_pass = 0, l_tot = 0;
    uint64_t l_us_sum = 0ULL;
    for (int i = 0; LOGIC_TESTS[i].q; i++) {
        char th[512], ans[512];
        uint64_t us = 0ULL;
        int ok = g3_try_answer(g3, LOGIC_TESTS[i].q, th, sizeof(th), ans, sizeof(ans), &us);
        int match = (ok && strstr(ans, LOGIC_TESTS[i].expect_sub) != NULL);
        l_tot++; l_pass += match; l_us_sum += us;
        printf("  LOGIC_%d [%s, %llu us]: %s\n    Thought: %s\n    Answer : %s\n",
               i, match ? "PASS" : "FAIL", (unsigned long long)us, LOGIC_TESTS[i].q, th, ans);
    }
    printf("  LOGIC_SUMMARY: %d/%d PASS (avg %llu us/query)\n",
           l_pass, l_tot, (unsigned long long)(l_tot ? l_us_sum / (uint64_t)l_tot : 0ULL));

    /* 3. Benchmark C: Diverse Live English Chat, Identity, Story & Knowledge Prompts */
    printf("\n=== BENCHMARK C: LIVE CONVERSATIONAL & STORY TRANSCRIPTS (ROLLOUT-VETO M=%d) ===\n", M_roll);
    static const char *CHAT_PROMPTS[] = {
        "Hello! Who are you?",
        "How do you work?",
        "Hi there! What are some fun things to do on a rainy weekend?",
        "Explain why the sky looks blue during the day.",
        "Tell me a short story about a curious girl named Clara and her little dog.",
        "Marcus was in the courtyard holding the silver key. Elena waited in the belfry. Marcus walked to the belfry and gave the silver key to Elena. Then Elena went to the conservatory and dropped it there. Where is the silver key?",
        NULL
    };
    ThreadCtx *tc = (ThreadCtx *)chat_alloc_aligned_zero(64, sizeof(ThreadCtx));
    uint64_t rng = 20260401ULL;
    for (int i = 0; CHAT_PROMPTS[i]; i++) {
        printf("\n  [Prompt %d] User: %s\n", i + 1, CHAT_PROMPTS[i]);
        char th[512], ans[512];
        uint64_t g3_us = 0ULL;
        if (g3_try_answer(g3, CHAT_PROMPTS[i], th, sizeof(th), ans, sizeof(ans), &g3_us)) {
            printf("  [Blackboard Co-Processor, %llu us]\n  Thought  : %s\n  Assistant: %s\n",
                   (unsigned long long)g3_us, th, ans);
            continue;
        }
        ctx_init(tc, m, cfg, 1ULL);
        uint16_t hist[512], p_ids[256], g_ids[128];
        int hlen = 0;
        char fmt[1024];
        snprintf(fmt, sizeof(fmt), "<|user|>%s\n<|assistant|>", CHAT_PROMPTS[i]);
        int np = bpe_encode(bc, fmt, (int)strlen(fmt), p_ids, 256);
        ctx_advance(tc, m, cfg, mt, (uint16_t)cfg->bos_id);
        for (int k = 0; k < np; k++) {
            if (hlen < 512) hist[hlen++] = p_ids[k];
            ctx_advance(tc, m, cfg, mt, p_ids[k]);
        }
        uint64_t t0 = chat_now_ns(), snll = 0ULL;
        int ng = generate_reply_tokens(
            m, tr, cfg, mt, flu, bbv, tc, hist, &hlen, 512,
            g_ids, 80, MODE_ROLLOUT, M_roll, 8, 20, 1, 1, 1, &rng, &snll
        );
        uint64_t dt_ms = (chat_now_ns() - t0) / 1000000ULL;
        char dec[2048];
        bpe_decode(bc, g_ids, ng, dec, sizeof(dec), 1);
        printf("  Assistant (%d toks, %llu ms): %s\n", ng, (unsigned long long)dt_ms, dec);
    }
    chat_free_aligned(tc);
}

/* ---------- Main Entry Point (Interactive REPL / Single Prompt / Benchmark Suite) ---------- */

int main(int argc, char **argv) {
    chat_init_tables();

    Config cfg;
    chat_config_defaults(&cfg);

    const char *ckpt_path  = "ckpt_alien_chat_v14_B128_42M.bin";
    const char *codec_path = "data/bpe8192_codec.bin";
    const char *tree_path  = "data/semfreq_tree_chat8192.bin";
    const char *rank_path  = "data/tok_rank_chat8192.u16";
    const char *morph_path = "data/morph_chat8192.bin";
    const char *val_story  = "data/val_story.u16";
    const char *assoc_bank_path    = "data/assoc_bank_v14.bin";
    const char *assoc_learned_path = "assoc_learned.bin";
    const char *single_prompt = NULL;
    int use_assoc = 1;
    int mode = MODE_ROLLOUT;
    int M_roll = 16;
    int max_gen = 96;
    int bench_suite = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--ckpt") == 0 && i + 1 < argc) ckpt_path = argv[++i];
        else if (strcmp(argv[i], "--codec") == 0 && i + 1 < argc) codec_path = argv[++i];
        else if (strcmp(argv[i], "--tree") == 0 && i + 1 < argc) tree_path = argv[++i];
        else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc) rank_path = argv[++i];
        else if (strcmp(argv[i], "--morph") == 0 && i + 1 < argc) morph_path = argv[++i];
        else if (strcmp(argv[i], "--val-story") == 0 && i + 1 < argc) val_story = argv[++i];
        else if (strcmp(argv[i], "--assoc") == 0 && i + 1 < argc) use_assoc = atoi(argv[++i]);
        else if (strcmp(argv[i], "--assoc-bank") == 0 && i + 1 < argc) assoc_bank_path = argv[++i];
        else if (strcmp(argv[i], "--assoc-learned") == 0 && i + 1 < argc) assoc_learned_path = argv[++i];
        else if (strcmp(argv[i], "--buckets") == 0 && i + 1 < argc) cfg.buckets = atoi(argv[++i]);
        else if (strcmp(argv[i], "--shared-trunk") == 0 && i + 1 < argc) cfg.shared_trunk = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l2") == 0 && i + 1 < argc) cfg.use_l2 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--popcnt") == 0 && i + 1 < argc) cfg.popcnt_ret = atoi(argv[++i]);
        else if (strcmp(argv[i], "--topic-route") == 0 && i + 1 < argc) cfg.topic_route = atoi(argv[++i]);
        else if (strcmp(argv[i], "--topic-bank2") == 0 && i + 1 < argc) cfg.topic_bank2 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prompt-bank") == 0 && i + 1 < argc) cfg.prompt_bank = atoi(argv[++i]);
        else if (strcmp(argv[i], "--topic-clauses") == 0 && i + 1 < argc) cfg.topic_clauses = atoi(argv[++i]);
        else if (strcmp(argv[i], "--M") == 0 && i + 1 < argc) M_roll = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_gen = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) single_prompt = argv[++i];
        else if (strcmp(argv[i], "--bench-suite") == 0) bench_suite = 1;
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            const char *ms = argv[++i];
            if (strcmp(ms, "greedy") == 0) mode = MODE_GREEDY;
            else if (strcmp(ms, "sample") == 0) mode = MODE_SAMPLE;
            else mode = MODE_ROLLOUT;
        } else {
            fprintf(stderr, "Unknown arg: %s\n", argv[i]);
            return 1;
        }
    }

    BPECodec bc;
    if (bpe_codec_load(&bc, codec_path) != 0) {
        fprintf(stderr, "ERROR: cannot load BPE codec %s\n", codec_path);
        return 1;
    }
    cfg.nl_id = (int)bc.byte_base_id + 10;

    DynTree tree;
    if (load_dyn_tree(tree_path, &tree) != 0) return 1;

    size_t n_rank = 0;
    uint16_t *tok_rank = load_u16_slice(rank_path, 0, 0, &n_rank);
    if (!tok_rank || (int)n_rank != tree.vocab_size) return 1;

    MorphTable mt;
    if (load_morph_table(morph_path, tree.vocab_size, &mt) != 0) return 1;

    uint64_t ck_hdr_flags = 0ULL;
    if (peek_chat_ckpt_flags(ckpt_path, &ck_hdr_flags) == 0) {
        cfg.chat_v14 = (int)((ck_hdr_flags >> 7) & 1ULL);
    }

    HDModel *model = (HDModel *)chat_alloc_aligned_zero(64, sizeof(HDModel));
    model_init(model, &cfg, &tree, tok_rank);
    model->bc = &bc;

    uint64_t t_ld = chat_now_ns();
    uint64_t ck_rng = 42ULL;
    int ck_ep = 0;
    if (load_chat_ckpt(ckpt_path, model, &ck_rng, &ck_ep) != 0) return 1;
    uint64_t ld_ms = (chat_now_ns() - t_ld) / 1000000ULL;

    ChatFluencyVetoTM flu;
    ChatBBVetoTM bbv;
    train_chat_critics(&flu, &bbv, 1337ULL);

    G3Engine *g3 = (G3Engine *)chat_alloc_aligned_zero(64, sizeof(G3Engine));
    g3_engine_init(g3, 2026ULL);

    AssocMem am;
    assoc_mem_init(&am, assoc_bank_path, assoc_learned_path);

    fprintf(stderr, "Alien-Chat %s ready (0 FP, 0 backprop): model=%zu B (ep=%d, load=%llums), AssocMem=%u entries (%zu KiB, learned=%u, %s), Gate-3=%zu B (init=%ums), VetoCritics=%zu B, hash=0x%016llx\n",
            cfg.chat_v14 ? (use_assoc ? "v14b" : "v14a") : "v13",
            model_total_bytes(model), ck_ep, (unsigned long long)ld_ms,
            am.count, ((size_t)am.count * sizeof(AssocEntry)) >> 10, am.n_learned,
            use_assoc ? "ON" : "OFF",
            sizeof(G3Engine), g3->train_ms, sizeof(flu) + sizeof(bbv),
            (unsigned long long)compute_weight_hash(model));

    if (bench_suite) {
        run_bench_suite(model, &tree, &cfg, &mt, &bc, &flu, &bbv, g3, val_story, M_roll);
    } else if (single_prompt) {
        char th[512], ans[512];
        uint64_t g3_us = 0ULL;
        if (g3_try_answer(g3, single_prompt, th, sizeof(th), ans, sizeof(ans), &g3_us)) {
            printf("[Blackboard K=8, %llu us]\nThought: %s\nAssistant: %s\n",
                   (unsigned long long)g3_us, th, ans);
        } else {
            ThreadCtx *tc = (ThreadCtx *)chat_alloc_aligned_zero(64, sizeof(ThreadCtx));
            ctx_init(tc, model, &cfg, 1ULL);
            uint16_t hist[512], p_ids[256], g_ids[256];
            int hlen = 0;
            char fmt[1024];
            snprintf(fmt, sizeof(fmt), "<|user|>%s\n<|assistant|>", single_prompt);
            int np = bpe_encode(&bc, fmt, (int)strlen(fmt), p_ids, 256);
            ctx_advance(tc, model, &cfg, &mt, (uint16_t)cfg.bos_id);
            for (int k = 0; k < np; k++) {
                if (hlen < 512) hist[hlen++] = p_ids[k];
                ctx_advance(tc, model, &cfg, &mt, p_ids[k]);
            }
            uint64_t assoc_us = 0ULL;
            if (use_assoc && am.count > 0U) {
                assoc_mem_query(&am, &bc, tok_rank, tree.vocab_size, single_prompt, &tc->assoc, &assoc_us);
            }
            uint64_t rng = 20260401ULL, snll = 0ULL;
            int ng = generate_reply_tokens(
                model, &tree, &cfg, &mt, &flu, &bbv, tc, hist, &hlen, 512,
                g_ids, max_gen > 256 ? 256 : max_gen, mode, M_roll, 8, 20, 1, 1, 1, &rng, &snll
            );
            char dec[2048];
            bpe_decode(&bc, g_ids, ng, dec, sizeof(dec), 1);
            if (tc->assoc.active) {
                printf("[%s sim=%u/255, %llu us]\n",
                       tc->assoc.is_learned ? "/learn POPCNT" : "POPCNT Mem",
                       tc->assoc.best_sim, (unsigned long long)assoc_us);
            }
            printf("Assistant: %s\n", dec);
            chat_free_aligned(tc);
        }
    } else {
        /* Interactive Multi-Turn Pure-Integer Chat REPL */
        printf("===========================================================================\n");
        printf("  Alien-Chat v14b (V=8192, Pure-Integer Tsetlin LM + POPCNT Memory, 0 FP)\n");
        printf("  Commands: /learn <fact or Q => A>  /assoc on|off  /mem  /bb  /reset\n");
        printf("            /mode rollout|sample|greedy  /M <N>  /quit\n");
        printf("===========================================================================\n");
        ThreadCtx *tc = (ThreadCtx *)chat_alloc_aligned_zero(64, sizeof(ThreadCtx));
        ctx_init(tc, model, &cfg, 1ULL);
        ctx_advance(tc, model, &cfg, &mt, (uint16_t)cfg.bos_id);
        uint16_t hist[2048];
        int hlen = 0;
        uint64_t rng = 20260401ULL;
        AssocContext last_assoc;
        memset(&last_assoc, 0, sizeof(last_assoc));
        uint64_t last_assoc_us = 0ULL;
        char line[1024];

        for (;;) {
            printf("\nYou> ");
            fflush(stdout);
            if (!fgets(line, sizeof(line), stdin)) break;
            size_t len = strlen(line);
            while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
            if (len == 0) continue;
            if (strcmp(line, "/quit") == 0 || strcmp(line, "/exit") == 0) break;
            if (strcmp(line, "/reset") == 0) {
                ctx_init(tc, model, &cfg, 1ULL);
                ctx_advance(tc, model, &cfg, &mt, (uint16_t)cfg.bos_id);
                memset(&last_assoc, 0, sizeof(last_assoc));
                last_assoc_us = 0ULL;
                hlen = 0;
                printf("[Context & Entity Blackboard reset]\n");
                continue;
            }
            if (strncmp(line, "/learn ", 7) == 0) {
                int nkw = 0, ntok = 0;
                int rc = assoc_mem_learn(&am, &bc, tok_rank, tree.vocab_size, line + 7, &nkw, &ntok);
                if (rc == 0) {
                    printf("[Learned into POPCNT Associative Memory: %d key words, %d reply toks | total=%u (learned=%u)]\n",
                           nkw, ntok, am.count, am.n_learned);
                } else {
                    printf("[/learn error %d: usage '/learn <fact>' or '/learn <question> => <answer>']\n", rc);
                }
                continue;
            }
            if (strncmp(line, "/assoc ", 7) == 0) {
                if (strcmp(line + 7, "off") == 0 || strcmp(line + 7, "0") == 0) use_assoc = 0;
                else use_assoc = 1;
                printf("[POPCNT Associative Memory: %s (%u entries, %u learned)]\n",
                       use_assoc ? "ON (v14b)" : "OFF (v14a)", am.count, am.n_learned);
                continue;
            }
            if (strcmp(line, "/mem") == 0) {
                printf("[AssocMem: %s | total=%u (base=%u, learned=%u) | last: active=%u hits=%u sim=%u/255 learned=%u query=%llu us pop_pass=%u]\n",
                       use_assoc ? "ON" : "OFF", am.count, am.n_base, am.n_learned,
                       last_assoc.active, last_assoc.n_hits, last_assoc.best_sim, last_assoc.is_learned,
                       (unsigned long long)last_assoc_us, am.last_pop_pass);
                for (int k = 0; k < (int)last_assoc.n_hits; k++) {
                    char mdec[512];
                    bpe_decode(&bc, last_assoc.hit_toks[k], (int)last_assoc.hit_len[k], mdec, sizeof(mdec), 1);
                    printf("  Hit_%d (sim=%u/255): %s\n", k, last_assoc.hit_sim[k], mdec);
                }
                continue;
            }
            if (strncmp(line, "/mode ", 6) == 0) {
                if (strcmp(line + 6, "greedy") == 0) mode = MODE_GREEDY;
                else if (strcmp(line + 6, "sample") == 0) mode = MODE_SAMPLE;
                else mode = MODE_ROLLOUT;
                printf("[Mode set to %s]\n", mode == MODE_GREEDY ? "greedy" : (mode == MODE_SAMPLE ? "sample" : "rollout"));
                continue;
            }
            if (strncmp(line, "/M ", 3) == 0) {
                int nm = atoi(line + 3);
                if (nm >= 1 && nm <= 64) M_roll = nm;
                printf("[Rollouts M=%d]\n", M_roll);
                continue;
            }
            if (strcmp(line, "/bb") == 0) {
                char idec[64] = "", tdec[64] = "";
                if (tc->user_intent_canon < bc.V) bpe_decode(&bc, &tc->user_intent_canon, 1, idec, sizeof(idec), 1);
                if (tc->user_top_canon < bc.V)    bpe_decode(&bc, &tc->user_top_canon, 1, tdec, sizeof(tdec), 1);
                printf("[EntityBB: slots=%d named=%d role=%d gender_mask=0x%x pos=%u | PromptBank=%u | v14 intent='%s' top='%s' assoc=%u]\n",
                       tc->sbb.n_slots, tc->sbb.n_named, tc->sbb.n_role, tc->sbb.gender_mask, tc->sbb.pos, tc->pkw_n,
                       idec, tdec, last_assoc.n_hits);
                for (int s = 0; s < tc->sbb.n_slots; s++) {
                    char sdec[128];
                    bpe_decode(&bc, tc->sbb.slots[s].toks, tc->sbb.slots[s].len, sdec, sizeof(sdec), 1);
                    printf("  Slot_%d: '%s' (kind=%u gender=%u mentions=%u)\n",
                           s, sdec, tc->sbb.slots[s].kind, tc->sbb.slots[s].gender, tc->sbb.slots[s].mentions);
                }
                for (int p = 0; p < (int)tc->pkw_n; p++) {
                    char pdec[64];
                    bpe_decode(&bc, &tc->pkw_tok[p], 1, pdec, sizeof(pdec), 1);
                    printf("  Pkw_%d: '%s' (rank=%u used=%u)\n", p, pdec, tc->pkw_rank[p], tc->pkw_used[p]);
                }
                continue;
            }

            /* 1. Check Gate-3 Open-Slot Defeasible Blackboard first (< 0.2 ms) */
            char th[512], ans[512];
            uint64_t g3_us = 0ULL;
            if (g3_try_answer(g3, line, th, sizeof(th), ans, sizeof(ans), &g3_us)) {
                printf("[Blackboard K=8, %llu us] %s\n", (unsigned long long)g3_us, th);
                printf("Alien-TM> %s\n", ans);
                /* Feed full verified turn into LM context for follow-up continuity */
                char turn_buf[2048];
                snprintf(turn_buf, sizeof(turn_buf), "<|user|>%s\n<|thought|>%s\n<|assistant|>%s<|end|>\n", line, th, ans);
                uint16_t tids[512];
                int nt = bpe_encode(&bc, turn_buf, (int)strlen(turn_buf), tids, 512);
                for (int k = 0; k < nt; k++) {
                    if (hlen >= 1900) { memmove(hist, hist + 512, (size_t)(hlen - 512) * sizeof(uint16_t)); hlen -= 512; }
                    hist[hlen++] = tids[k];
                    ctx_advance(tc, model, &cfg, &mt, tids[k]);
                }
                continue;
            }

            /* 2. Feed user prompt into 42 MiB Blackboard-Native LM + v14b POPCNT Associative Memory */
            if (hlen >= 1600) {
                memmove(hist, hist + 512, (size_t)(hlen - 512) * sizeof(uint16_t));
                hlen -= 512;
            }
            char fmt[1200];
            snprintf(fmt, sizeof(fmt), "<|user|>%s\n<|assistant|>", line);
            uint16_t p_ids[512], g_ids[256];
            int np = bpe_encode(&bc, fmt, (int)strlen(fmt), p_ids, 512);
            for (int k = 0; k < np; k++) {
                if (hlen < 2048) hist[hlen++] = p_ids[k];
                ctx_advance(tc, model, &cfg, &mt, p_ids[k]);
            }

            uint64_t assoc_us = 0ULL;
            if (use_assoc && am.count > 0U) {
                assoc_mem_query(&am, &bc, tok_rank, tree.vocab_size, line, &tc->assoc, &assoc_us);
            } else {
                memset(&tc->assoc, 0, sizeof(tc->assoc));
            }
            last_assoc = tc->assoc;
            last_assoc_us = assoc_us;

            uint64_t t0 = chat_now_ns(), snll = 0ULL;
            int ng = generate_reply_tokens(
                model, &tree, &cfg, &mt, &flu, &bbv, tc, hist, &hlen, 2048,
                g_ids, max_gen > 256 ? 256 : max_gen, mode, M_roll, 8, 20, 1, 1, 1, &rng, &snll
            );
            /* Always terminate assistant turn cleanly with <|end|>\n so next <|user|> turn has clean boundary */
            if (tc->chat_role == CHAT_ROLE_ASST) {
                uint16_t end_t = (uint16_t)cfg.end_id;
                if (hlen < 2048) hist[hlen++] = end_t;
                ctx_advance(tc, model, &cfg, &mt, end_t);
            }
            {
                uint16_t nl_t = (uint16_t)cfg.nl_id;
                if (hlen < 2048) hist[hlen++] = nl_t;
                ctx_advance(tc, model, &cfg, &mt, nl_t);
            }
            uint64_t dt_ns = chat_now_ns() - t0;
            uint64_t tps = (dt_ns > 0) ? ((uint64_t)ng * 1000000000ULL / dt_ns) : 0ULL;
            char dec[2048];
            bpe_decode(&bc, g_ids, ng, dec, sizeof(dec), 1);
            if (last_assoc.active) {
                printf("Alien-TM> %s\n  [%d toks | %llu ms | %llu tok/s | %s sim=%u/255 (%llu us)]\n",
                       dec, ng, (unsigned long long)(dt_ns / 1000000ULL), (unsigned long long)tps,
                       last_assoc.is_learned ? "/learn" : "POPCNT",
                       last_assoc.best_sim, (unsigned long long)last_assoc_us);
            } else {
                printf("Alien-TM> %s\n  [%d toks | %llu ms | %llu tok/s]\n",
                       dec, ng, (unsigned long long)(dt_ns / 1000000ULL), (unsigned long long)tps);
            }
        }
        chat_free_aligned(tc);
    }

    assoc_mem_free(&am);
    chat_free_aligned(g3);
    model_free(model); chat_free_aligned(model);
    free(tok_rank);
    free_morph_table(&mt);
    free_dyn_tree(&tree);
    bpe_codec_free(&bc);
    return 0;
}
