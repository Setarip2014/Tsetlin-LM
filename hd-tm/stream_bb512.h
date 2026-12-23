/*
 * stream_bb512.h — Strictly Causal Streaming Open-Slot Entity Blackboard (0 FP)
 *
 * Shared by HD-TM v9 (Blackboard-Native Generator) and alien_unified_v9 (Gate 2 eval).
 * Streams BPE-512 tokens 1-by-1 with ZERO lookahead, dynamically binding open-class
 * proper names and role entities into 16 anonymous slots, tracking active gender/pronoun
 * masks and recency, and proposing 7 context-gated copy/suppression candidates + 64 crisp
 * Blackboard metadata bits for Layer 2 Tsetlin clauses.
 */

#ifndef STREAM_BB512_H
#define STREAM_BB512_H

#include <stdint.h>
#include <string.h>
#include "../alien-tm/bpe512_morph.h"

#define SBB_MAX_SLOTS    16
#define SBB_MAX_SPAN      6
#define SBB_KIND_NAMED    1
#define SBB_KIND_ROLE     2

#define BB_HEADS          7  /* 0=CONT, 1=PRIM, 2=REC, 3=SEC, 4=ROLE, 5=PRON, 6=SUPPRESS */
#define BB_CTX_BUCKETS    8

/* Exact BPE-512 closed-class token IDs from spm_bpe512.model */
#define TOK512_EOS        2U
#define TOK512_A          5U
#define TOK512_THE        9U
#define TOK512_AND       11U
#define TOK512_TO        14U
#define TOK512_HE_LO     25U
#define TOK512_THE_CAP   35U
#define TOK512_HE_CAP    57U
#define TOK512_HER       59U
#define TOK512_SHE_CAP   60U
#define TOK512_THEY_CAP  69U
#define TOK512_SAID      72U
#define TOK512_SHE_LO    79U
#define TOK512_WITH      88U
#define TOK512_HIS       95U
#define TOK512_THAT     108U
#define TOK512_AN       157U
#define TOK512_HIM      180U
#define TOK512_THEM     206U
#define TOK512_THEIR    211U
#define TOK512_ASKED    249U
#define TOK512_NAMED    275U
#define TOK512_WHO      340U
#define TOK512_DOT      455U
#define TOK512_COMMA    462U
#define TOK512_QUOTE    465U
#define TOK512_EXCL     470U
#define TOK512_QMARK    480U

typedef struct {
    uint16_t toks[SBB_MAX_SPAN];
    uint8_t  len;
    uint8_t  kind;     /* SBB_KIND_NAMED or SBB_KIND_ROLE */
    uint8_t  gender;   /* 0=unk, 1=fem, 2=masc */
    uint8_t  active;
    uint16_t last_pos;
    uint16_t mentions;
    uint64_t hash64;
} SBBSlot;

typedef struct {
    SBBSlot  slots[SBB_MAX_SLOTS];
    int16_t  n_slots;
    int16_t  n_named;
    int16_t  n_role;
    int16_t  primary_slot;     /* First NAMED slot, else first ROLE slot */
    int16_t  recent_named;     /* Most recently mentioned NAMED slot */
    int16_t  second_named;     /* Second distinct NAMED slot */
    int16_t  recent_role;      /* Most recently mentioned ROLE slot */
    int16_t  recent_any;       /* Most recently mentioned slot of any kind */
    uint8_t  gender_mask;      /* bit 0=fem, bit 1=masc, bit 2=plur */
    uint8_t  story_ended;
    uint16_t pos;              /* Token position within current story */

    /* Streaming partial-word assembler (strictly causal) */
    uint16_t cur_word[SBB_MAX_SPAN];
    uint8_t  cur_len;
    uint8_t  cur_is_cap;
    uint8_t  cur_after_sent;
    uint8_t  cur_after_named;
    uint8_t  det_window;       /* Countdown (0..3 words) since 'a'/'an'/'the'/'The' */
    uint8_t  prev_was_named;
    uint16_t cur_start_pos;
    uint16_t prev_tok0;
    uint16_t prev_tok1;
    uint16_t prev_tok2;
} StreamEntityBB;

typedef struct {
    int     cand[BB_HEADS];
    int     ctx_bucket;
    int     prim_tok;
    int     rec_tok;
    int     role_tok;
    int     vpred_ungr;
    int     vpred_gclash;
    int     vpred_gmatch;
    int     vpred_match_named;
    int     vpred_match_role;
    uint8_t meta_bits[64];
} BBQueryOut;

static inline uint64_t sbb_fnv1a_u16(const uint16_t *seq, int len) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < len; i++) {
        uint16_t x = seq[i];
        h ^= (uint64_t)(x & 0xFFU);
        h *= 1099511628211ULL;
        h ^= (uint64_t)((x >> 8) & 0xFFU);
        h *= 1099511628211ULL;
    }
    return h;
}

static inline int sbb_hash_in_sorted(uint64_t h, const uint64_t *arr, int n) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (arr[mid] == h) return 1;
        if (arr[mid] < h) lo = mid + 1;
        else              hi = mid - 1;
    }
    return 0;
}

static inline void sbb_reset(StreamEntityBB *bb) {
    memset(bb, 0, sizeof(*bb));
    bb->primary_slot = -1;
    bb->recent_named = -1;
    bb->second_named = -1;
    bb->recent_role  = -1;
    bb->recent_any   = -1;
    bb->prev_tok0    = TOK512_EOS;
    bb->prev_tok1    = TOK512_EOS;
    bb->prev_tok2    = TOK512_EOS;
}

static inline int sbb_find_hash(const StreamEntityBB *bb, uint64_t h) {
    for (int i = 0; i < (int)bb->n_slots; i++) {
        if (bb->slots[i].hash64 == h) return i;
    }
    return -1;
}

static inline int sbb_bind(
    StreamEntityBB *bb,
    const uint16_t *wtoks,
    int wlen,
    uint64_t h,
    uint8_t kind,
    uint8_t gender,
    uint16_t pos
) {
    int idx = sbb_find_hash(bb, h);
    if (idx >= 0) {
        SBBSlot *sl = &bb->slots[idx];
        sl->last_pos = pos;
        sl->mentions++;
        if (kind == SBB_KIND_NAMED && sl->kind != SBB_KIND_NAMED) {
            sl->kind = SBB_KIND_NAMED;
            bb->n_named++;
            if (bb->n_role > 0) bb->n_role--;
        }
        if (gender && !sl->gender) sl->gender = gender;
    } else {
        if (bb->n_slots >= SBB_MAX_SLOTS) return -1;
        idx = (int)bb->n_slots++;
        SBBSlot *sl = &bb->slots[idx];
        memset(sl, 0, sizeof(*sl));
        sl->len = (uint8_t)((wlen > SBB_MAX_SPAN) ? SBB_MAX_SPAN : wlen);
        for (int i = 0; i < (int)sl->len; i++) sl->toks[i] = wtoks[i];
        sl->kind = kind;
        sl->gender = gender;
        sl->active = 1;
        sl->last_pos = pos;
        sl->mentions = 1;
        sl->hash64 = h;
        if (kind == SBB_KIND_NAMED) bb->n_named++;
        else                        bb->n_role++;
    }

    bb->recent_any = (int16_t)idx;
    if (bb->slots[idx].kind == SBB_KIND_NAMED) {
        if (bb->primary_slot < 0 || bb->slots[bb->primary_slot].kind != SBB_KIND_NAMED) {
            bb->primary_slot = (int16_t)idx;
        }
        if (bb->recent_named >= 0 && bb->recent_named != idx) {
            bb->second_named = bb->recent_named;
        } else if (bb->second_named < 0 && idx != bb->primary_slot) {
            bb->second_named = (int16_t)idx;
        }
        bb->recent_named = (int16_t)idx;
    } else {
        if (bb->primary_slot < 0) bb->primary_slot = (int16_t)idx;
        bb->recent_role = (int16_t)idx;
    }
    if (bb->n_named >= 2 || (bb->n_named >= 1 && bb->n_role >= 2)) {
        bb->gender_mask |= 4U;
    }
    return idx;
}

static inline void sbb_commit_word(StreamEntityBB *bb, uint16_t next_tok) {
    int wlen = (int)bb->cur_len;
    if (wlen <= 0) return;

    const uint16_t *wt = bb->cur_word;
    uint16_t t0 = wt[0];
    uint32_t f0 = BPE512_FLAGS[t0];
    uint64_t h  = sbb_fnv1a_u16(wt, wlen);

    /* Update active gender mask from pronouns & explicit gender nouns */
    uint8_t wg = 0;
    int is_fem_p  = ((f0 & TF_FEM_PRON)  || (wlen == 2 && wt[0] == 51U && wt[1] == 24U)) ? 1 : 0;
    int is_masc_p = ((f0 & TF_MASC_PRON) || (wlen == 2 && wt[0] == 51U && wt[1] == 36U)) ? 1 : 0;
    if ((f0 & TF_FEM_CUE) || is_fem_p || sbb_hash_in_sorted(h, FEM_WORD_HASHES, FEM_WORD_HASHES_N)) {
        bb->gender_mask |= 1U;
        wg = 1;
    }
    if ((f0 & TF_MASC_CUE) || is_masc_p || sbb_hash_in_sorted(h, MASC_WORD_HASHES, MASC_WORD_HASHES_N)) {
        bb->gender_mask |= 2U;
        wg = 2;
    }
    if (f0 & TF_PLUR_CUE) {
        bb->gender_mask |= 4U;
    }

    int is_cap = (int)bb->cur_is_cap;
    int is_named = 0;
    if (bb->cur_after_named && is_cap) {
        is_named = 1;
    } else if (is_cap && !bb->cur_after_sent && !sbb_hash_in_sorted(h, NONNAME_HASHES, NONNAME_HASHES_N)) {
        if (!(wlen == 1 && (f0 & TF_NONNAME_CAP))) is_named = 1;
    } else if (is_cap && (f0 & TF_KNOWN_NAME)) {
        is_named = 1;
    }

    if (is_named) {
        sbb_bind(bb, wt, wlen, h, SBB_KIND_NAMED, wg, bb->cur_start_pos);
    } else if (f0 & TF_ROLE_NOUN) {
        sbb_bind(bb, wt, wlen, h, SBB_KIND_ROLE, wg, bb->cur_start_pos);
    } else if (!is_cap && wlen >= 1 && bb->det_window > 0 &&
               !sbb_hash_in_sorted(h, SKIP_ROLE_HASHES, SKIP_ROLE_HASHES_N)) {
        if (next_tok == TOK512_DOT || next_tok == TOK512_COMMA || next_tok == TOK512_NAMED ||
            next_tok == TOK512_WHO || next_tok == TOK512_THAT) {
            if (wlen >= 2 || (f0 & TF_FULL_WORD)) {
                sbb_bind(bb, wt, wlen, h, SBB_KIND_ROLE, wg, bb->cur_start_pos);
            }
        }
    }

    /* Update determiner countdown */
    if (t0 == TOK512_A || t0 == TOK512_AN || t0 == TOK512_THE || t0 == TOK512_THE_CAP) {
        bb->det_window = 3U;
    } else if (bb->det_window > 0U) {
        bb->det_window--;
    }

    bb->cur_len = 0;
    bb->cur_is_cap = 0;
}

static inline void sbb_advance(StreamEntityBB *bb, uint16_t tok, int eos_id) {
    if (eos_id >= 0 && (int)tok == eos_id) {
        sbb_reset(bb);
        return;
    }
    uint32_t ft = BPE512_FLAGS[tok];

    /* Check if tok continues the currently streaming BPE word */
    int cont = 0;
    if (bb->cur_len > 0U && bb->cur_len < SBB_MAX_SPAN) {
        if (ft & TF_ALPHA_CONT) {
            cont = 1;
        } else if (bb->cur_len == 1U && (BPE512_FLAGS[bb->cur_word[0]] & TF_BARE_SPACE) && (ft & TF_CAP_RAW)) {
            cont = 1;
        }
    }

    if (cont) {
        if (ft & TF_CAP_RAW) bb->cur_is_cap = 1U;
        bb->cur_word[bb->cur_len++] = tok;
    } else {
        /* Commit previous word now that boundary token tok is revealed */
        if (bb->cur_len > 0U) {
            sbb_commit_word(bb, tok);
        }
        if (ft & TF_STARTS_WORD) {
            bb->cur_word[0] = tok;
            bb->cur_len = 1U;
            bb->cur_is_cap = (ft & TF_CAP_SP) ? 1U : 0U;
            bb->cur_start_pos = bb->pos;
            uint16_t p0 = bb->prev_tok0;
            bb->cur_after_sent = (p0 == TOK512_EOS || (BPE512_FLAGS[p0] & (TF_SENT_END | TF_QUOTE))) ? 1U : 0U;
            bb->cur_after_named = (p0 == TOK512_NAMED ||
                                   (bb->prev_tok2 == 23U && bb->prev_tok1 == 131U && p0 == 10U)) ? 1U : 0U;
            /* Immediately bind single-token known names & pronouns so recency/gender updates with zero delay! */
            if (ft & TF_KNOWN_NAME) {
                uint64_t h1 = sbb_fnv1a_u16(&tok, 1);
                uint8_t wg = (ft & TF_FEM_CUE) ? 1U : ((ft & TF_MASC_CUE) ? 2U : 0U);
                if (wg == 1U) bb->gender_mask |= 1U;
                else if (wg == 2U) bb->gender_mask |= 2U;
                sbb_bind(bb, &tok, 1, h1, SBB_KIND_NAMED, wg, bb->pos);
            } else if (ft & TF_FEM_PRON) {
                bb->gender_mask |= 1U;
            } else if (ft & TF_MASC_PRON) {
                bb->gender_mask |= 2U;
            } else if (ft & TF_PLUR_PRON) {
                bb->gender_mask |= 4U;
            }
        }
    }

    if (bb->prev_tok1 == TOK512_THE_CAP && bb->prev_tok0 == 66U && tok == 8U) {
        bb->story_ended = 1U; /* "The end" */
    }
    bb->prev_tok2 = bb->prev_tok1;
    bb->prev_tok1 = bb->prev_tok0;
    bb->prev_tok0 = tok;
    if (bb->pos < 65000U) bb->pos++;
}

static inline int sbb_tok_matches_slot_start(const StreamEntityBB *bb, uint16_t tok, int kind_filter) {
    for (int i = 0; i < (int)bb->n_slots; i++) {
        if (kind_filter && bb->slots[i].kind != (uint8_t)kind_filter) continue;
        if (bb->slots[i].len > 0U && bb->slots[i].toks[0] == tok) return i;
    }
    return -1;
}

static inline void sbb_query(
    const StreamEntityBB *bb,
    uint16_t tok_lag0,
    int v_pred,
    const int ind_cand[4],
    BBQueryOut *out
) {
    memset(out, 0, sizeof(*out));
    for (int h = 0; h < BB_HEADS; h++) out->cand[h] = -1;
    out->prim_tok = -1;
    out->rec_tok  = -1;
    out->role_tok = -1;

    /* 1. Head 0 (BB_CONT): exact multi-token entity span prefix continuation */
    int cont_cand = -1;
    if (bb->cur_len >= 1U && bb->cur_len < SBB_MAX_SPAN) {
        int best_pos = -1;
        int cl = (int)bb->cur_len;
        for (int s = 0; s < (int)bb->n_slots; s++) {
            const SBBSlot *sl = &bb->slots[s];
            if ((int)sl->len <= cl) continue;
            int eq = 1;
            for (int k = 0; k < cl; k++) {
                if (sl->toks[k] != bb->cur_word[k]) { eq = 0; break; }
            }
            if (eq && (int)sl->last_pos >= best_pos) {
                best_pos = (int)sl->last_pos;
                cont_cand = (int)sl->toks[cl];
            }
        }
    }
    out->cand[0] = cont_cand;

    /* 2. Heads 1..4: Primary, Most-Recent Named, Secondary Named, Most-Recent Role */
    int p_sl = (int)bb->primary_slot;
    int r_sl = (bb->recent_named >= 0) ? (int)bb->recent_named : (int)bb->recent_any;
    int s_sl = (int)bb->second_named;
    int rl_sl = (int)bb->recent_role;

    if (p_sl >= 0) {
        out->cand[1] = (int)bb->slots[p_sl].toks[0];
        out->prim_tok = out->cand[1];
    }
    if (r_sl >= 0) {
        out->rec_tok = (int)bb->slots[r_sl].toks[0];
        if (r_sl != p_sl && out->rec_tok != out->cand[1]) {
            out->cand[2] = out->rec_tok;
        }
    }
    if (s_sl >= 0) {
        int st = (int)bb->slots[s_sl].toks[0];
        if (s_sl != p_sl && s_sl != r_sl && st != out->cand[1] && st != out->cand[2]) {
            out->cand[3] = st;
        }
    }
    if (rl_sl >= 0) {
        out->role_tok = (int)bb->slots[rl_sl].toks[0];
        if (rl_sl != p_sl && out->role_tok != out->cand[1] && out->role_tok != out->cand[2] &&
            out->role_tok != out->cand[3]) {
            out->cand[4] = out->role_tok;
        }
    }

    /* 3. Head 5 (BB_PRON): Gender-consistent pronoun matched to active EntityBB gender & L1 case */
    uint32_t fl0 = BPE512_FLAGS[tok_lag0];
    uint32_t fvp = BPE512_FLAGS[v_pred];
    int after_sent = (tok_lag0 == TOK512_EOS || (fl0 & (TF_SENT_END | TF_QUOTE))) ? 1 : 0;
    int only_fem  = ((bb->gender_mask & 3U) == 1U) ? 1 : 0;
    int only_masc = ((bb->gender_mask & 3U) == 2U) ? 1 : 0;
    int has_plur  = (bb->gender_mask & 4U) ? 1 : 0;

    int vp_is_pron = (fvp & (TF_FEM_PRON | TF_MASC_PRON | TF_PLUR_PRON)) ? 1 : 0;
    int vp_is_cap_pron = (v_pred == (int)TOK512_SHE_CAP || v_pred == (int)TOK512_HE_CAP || v_pred == (int)TOK512_THEY_CAP);
    int vp_is_poss = (v_pred == (int)TOK512_HER || v_pred == (int)TOK512_HIS || v_pred == (int)TOK512_THEIR);
    int vp_is_obj  = (v_pred == (int)TOK512_HIM || v_pred == (int)TOK512_THEM);

    int pron_cand = -1;
    if (only_fem) {
        if (vp_is_cap_pron || after_sent) pron_cand = (int)TOK512_SHE_CAP;
        else if (vp_is_poss || vp_is_obj) pron_cand = (int)TOK512_HER;
        else                              pron_cand = (int)TOK512_SHE_LO;
    } else if (only_masc) {
        if (vp_is_cap_pron || after_sent) pron_cand = (int)TOK512_HE_CAP;
        else if (vp_is_poss)              pron_cand = (int)TOK512_HIS;
        else if (vp_is_obj)               pron_cand = (int)TOK512_HIM;
        else                              pron_cand = (int)TOK512_HE_LO;
    } else if (has_plur && (vp_is_pron || after_sent)) {
        if (vp_is_cap_pron || after_sent) pron_cand = (int)TOK512_THEY_CAP;
        else if (vp_is_poss)              pron_cand = (int)TOK512_THEIR;
        else if (vp_is_obj)               pron_cand = (int)TOK512_THEM;
        else                              pron_cand = (int)TOK512_THEY_CAP;
    }
    out->cand[5] = pron_cand;

    /* 4. L1 <-> EntityBB Agreement / Conflict Diagnostics & Head 6 (BB_SUPPRESS) */
    int vp_known_name = (fvp & TF_KNOWN_NAME) ? 1 : 0;
    int vp_cap_sp     = (fvp & TF_CAP_SP) ? 1 : 0;
    int vp_match_n    = (sbb_tok_matches_slot_start(bb, (uint16_t)v_pred, SBB_KIND_NAMED) >= 0) ? 1 : 0;
    int vp_match_r    = (sbb_tok_matches_slot_start(bb, (uint16_t)v_pred, SBB_KIND_ROLE) >= 0) ? 1 : 0;
    int vp_ungr       = (vp_known_name && !vp_match_n && bb->n_named >= 1) ? 1 : 0;

    int vp_gclash = 0, vp_gmatch = 0;
    if (fvp & TF_FEM_PRON) {
        if (only_masc) vp_gclash = 1;
        else if (bb->gender_mask & 1U) vp_gmatch = 1;
    } else if (fvp & TF_MASC_PRON) {
        if (only_fem) vp_gclash = 1;
        else if (bb->gender_mask & 2U) vp_gmatch = 1;
    } else if (fvp & TF_PLUR_PRON) {
        if (has_plur) vp_gmatch = 1;
    }

    if (vp_ungr || vp_gclash) {
        out->cand[6] = v_pred;
    }

    out->vpred_ungr        = vp_ungr;
    out->vpred_gclash      = vp_gclash;
    out->vpred_gmatch      = vp_gmatch;
    out->vpred_match_named = vp_match_n;
    out->vpred_match_role  = vp_match_r;

    /* 5. Discrete 8-way syntactic context gate for BB copy pointers */
    int after_det = (tok_lag0 == TOK512_THE || tok_lag0 == TOK512_A || tok_lag0 == TOK512_AN ||
                     tok_lag0 == TOK512_HER || tok_lag0 == TOK512_HIS || tok_lag0 == TOK512_THEIR) ? 1 : 0;
    int after_conn = (tok_lag0 == TOK512_COMMA || tok_lag0 == TOK512_AND || tok_lag0 == TOK512_WITH ||
                      tok_lag0 == TOK512_TO || tok_lag0 == TOK512_SAID || tok_lag0 == TOK512_ASKED) ? 1 : 0;
    int vp_role_noun = (fvp & TF_ROLE_NOUN) ? 1 : 0;

    int ctx = 7;
    if (cont_cand >= 0)                        ctx = 0;
    else if (vp_known_name || (vp_cap_sp && !after_sent && !(fvp & TF_NONNAME_CAP))) ctx = 1;
    else if (vp_is_pron)                       ctx = 2;
    else if (after_sent)                       ctx = 3;
    else if (after_conn)                       ctx = 4;
    else if (after_det)                        ctx = 5;
    else if (vp_role_noun)                     ctx = 6;
    out->ctx_bucket = ctx;

    /* 6. Pack 64 zero-noise crisp Blackboard metadata bits for Layer 2 Tsetlin clauses */
    uint8_t *mb = out->meta_bits;
    mb[0]  = (uint8_t)(bb->n_slots >= 1);
    mb[1]  = (uint8_t)(bb->n_slots >= 2);
    mb[2]  = (uint8_t)(bb->n_slots >= 3);
    mb[3]  = (uint8_t)(bb->n_slots >= 4);
    mb[4]  = (uint8_t)(bb->n_named >= 1);
    mb[5]  = (uint8_t)(bb->n_named >= 2);
    mb[6]  = (uint8_t)(bb->n_role  >= 1);
    mb[7]  = (uint8_t)(bb->n_role  >= 2);

    mb[8]  = (uint8_t)((bb->gender_mask & 1U) != 0U);
    mb[9]  = (uint8_t)((bb->gender_mask & 2U) != 0U);
    mb[10] = (uint8_t)((bb->gender_mask & 4U) != 0U);
    mb[11] = (uint8_t)only_fem;
    mb[12] = (uint8_t)only_masc;
    mb[13] = (uint8_t)((bb->gender_mask & 3U) == 0U);

    int p_age = (p_sl >= 0) ? ((int)bb->pos - (int)bb->slots[p_sl].last_pos) : 9999;
    int a_age = (bb->recent_any >= 0) ? ((int)bb->pos - (int)bb->slots[bb->recent_any].last_pos) : 9999;
    mb[14] = (uint8_t)(p_age <= 4);
    mb[15] = (uint8_t)(p_age <= 12);
    mb[16] = (uint8_t)(p_age <= 24);
    mb[17] = (uint8_t)(p_age <= 48);
    mb[18] = (uint8_t)(a_age <= 4);
    mb[19] = (uint8_t)(a_age <= 12);
    mb[20] = (uint8_t)(a_age <= 24);
    mb[21] = (uint8_t)(a_age <= 48);
    mb[22] = (uint8_t)(p_sl >= 0 && bb->slots[p_sl].kind == SBB_KIND_NAMED);
    mb[23] = (uint8_t)(p_sl >= 0 && bb->slots[p_sl].len >= 2U);

    mb[24] = (uint8_t)vp_known_name;
    mb[25] = (uint8_t)vp_cap_sp;
    mb[26] = (uint8_t)vp_match_n;
    mb[27] = (uint8_t)vp_ungr;
    mb[28] = (uint8_t)vp_is_pron;
    mb[29] = (uint8_t)vp_gclash;
    mb[30] = (uint8_t)vp_gmatch;
    mb[31] = (uint8_t)vp_match_r;

    mb[32] = (uint8_t)(cont_cand >= 0);
    mb[33] = (uint8_t)after_sent;
    mb[34] = (uint8_t)after_conn;
    mb[35] = (uint8_t)after_det;
    mb[36] = (uint8_t)(tok_lag0 == TOK512_SAID || tok_lag0 == TOK512_ASKED);
    mb[37] = (uint8_t)(bb->cur_len >= 1U);
    mb[38] = (uint8_t)(p_sl >= 0 && bb->slots[p_sl].mentions >= 2U);
    mb[39] = (uint8_t)(bb->story_ended != 0U);

    mb[40 + ctx] = 1U; /* 40..47: context bucket one-hot */

    mb[48] = (uint8_t)(out->cand[1] >= 0);
    mb[49] = (uint8_t)(out->cand[2] >= 0 && out->cand[2] != out->cand[1]);
    mb[50] = (uint8_t)(out->cand[3] >= 0);
    mb[51] = (uint8_t)(out->cand[4] >= 0);
    mb[52] = (uint8_t)(out->cand[5] >= 0);
    mb[53] = (uint8_t)(out->cand[1] >= 0 && out->cand[1] == v_pred);
    int ind_bb = (out->cand[1] >= 0) &&
                 (out->cand[1] == ind_cand[0] || out->cand[1] == ind_cand[1] ||
                  out->cand[1] == ind_cand[2] || out->cand[1] == ind_cand[3]);
    mb[54] = (uint8_t)ind_bb;
    mb[55] = (uint8_t)(cont_cand >= 0 && cont_cand == v_pred);

    mb[56] = (uint8_t)(bb->pos >= 8U);
    mb[57] = (uint8_t)(bb->pos >= 16U);
    mb[58] = (uint8_t)(bb->pos >= 32U);
    mb[59] = (uint8_t)(bb->pos >= 64U);
    mb[60] = (uint8_t)(bb->pos >= 96U);
    mb[61] = (uint8_t)(bb->pos >= 128U);
    mb[62] = (uint8_t)(bb->pos >= 192U);
    mb[63] = (uint8_t)(bb->pos >= 256U);
}

#endif
