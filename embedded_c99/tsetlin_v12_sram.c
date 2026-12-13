/*
 * Tsetlin-LM v12 — Standalone Embedded C99 Pure-Integer SRAM Inference Engine
 * ============================================================================
 * ZERO floating-point operations | ZERO heap allocation | Bit-exact with Python v12
 */

#include "tsetlin_v12_sram.h"

#include <string.h>

static inline uint8_t bitset_test(const uint8_t *bits, uint16_t idx) {
    return (uint8_t)((bits[idx >> 3] >> (idx & 7u)) & 1u);
}

static inline int is_ascii_alpha_or_apos(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c == '\'');
}

static inline int is_ascii_digit(unsigned char c) {
    return (c >= '0' && c <= '9');
}

static inline unsigned char sanitize_ascii(unsigned char c) {
    if (c >= 'A' && c <= 'Z') {
        c = (unsigned char)(c + ('a' - 'A'));
    }
    if (!((c >= 32u && c < 127u) || c == '\n')) {
        c = ' ';
    }
    return c;
}

static inline void add_clause_row(const tsetlin_v12_model_t *m, uint16_t cid,
                                  int32_t scores[TSETLIN_V12_VOCAB]) {
    uint16_t p0 = m->w_row_ptr[cid];
    uint16_t p1 = m->w_row_ptr[cid + 1u];
    const uint16_t *cols = m->w_col;
    const int8_t   *vals = m->w_val;
    for (uint16_t p = p0; p < p1; p++) {
        scores[cols[p]] += ((int32_t)vals[p]) << 2;
    }
}

static inline int32_t lookup_key32(const tsetlin_v12_model_t *m, uint32_t key) {
    uint32_t bkt = key & 255u;
    uint32_t lo = (uint32_t)m->bkt32_off[bkt];
    uint32_t hi = (uint32_t)m->bkt32_off[bkt + 1u];
    const uint32_t *keys = m->keys32;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t kv = keys[mid];
        if (kv < key) {
            lo = mid + 1u;
        } else if (kv > key) {
            hi = mid;
        } else {
            return (int32_t)(m->n_t1 + mid);
        }
    }
    return -1;
}

static inline int32_t lookup_key64(const tsetlin_v12_model_t *m, uint64_t key) {
    uint32_t lo = 0u;
    uint32_t hi = (uint32_t)m->n_k64;
    const uint64_t *keys = m->keys64;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint64_t kv = keys[mid];
        if (kv < key) {
            lo = mid + 1u;
        } else if (kv > key) {
            hi = mid;
        } else {
            return (int32_t)(m->n_t1 + m->n_k32 + mid);
        }
    }
    return -1;
}

void tsetlin_v12_reset(tsetlin_v12_ctx_t *ctx, uint32_t rng_seed) {
    memset(ctx, 0, sizeof(*ctx));
    memset(ctx->echo_best_ch, 0xFF, sizeof(ctx->echo_best_ch));
    ctx->rng_state = (rng_seed != 0u) ? rng_seed : 17u;
}

size_t tsetlin_v12_bpe_encode(const tsetlin_v12_model_t *m, const char *text, size_t text_len,
                              uint16_t *out_ids, size_t max_out) {
    size_t out_n = 0u;
    size_t pos = 0u;
    uint16_t seq[64];

    while (pos < text_len && out_n < max_out) {
        size_t chunk_len = 0u;
        unsigned char c0 = sanitize_ascii((unsigned char)text[pos]);

        /* Exact match to PAT = r" [a-z']+|[a-z']+| [0-9]+|[0-9]+|\n\n|\n|[.,!?;:\"-]|." */
        if (c0 == ' ' && (pos + 1u) < text_len) {
            unsigned char c1 = sanitize_ascii((unsigned char)text[pos + 1u]);
            if (is_ascii_alpha_or_apos(c1)) {
                size_t k = pos + 1u;
                while (k < text_len && (k - pos) < 64u &&
                       is_ascii_alpha_or_apos(sanitize_ascii((unsigned char)text[k]))) {
                    k++;
                }
                chunk_len = k - pos;
            } else if (is_ascii_digit(c1)) {
                size_t k = pos + 1u;
                while (k < text_len && (k - pos) < 64u &&
                       is_ascii_digit(sanitize_ascii((unsigned char)text[k]))) {
                    k++;
                }
                chunk_len = k - pos;
            } else {
                chunk_len = 1u;
            }
        } else if (is_ascii_alpha_or_apos(c0)) {
            size_t k = pos + 1u;
            while (k < text_len && (k - pos) < 64u &&
                   is_ascii_alpha_or_apos(sanitize_ascii((unsigned char)text[k]))) {
                k++;
            }
            chunk_len = k - pos;
        } else if (is_ascii_digit(c0)) {
            size_t k = pos + 1u;
            while (k < text_len && (k - pos) < 64u &&
                   is_ascii_digit(sanitize_ascii((unsigned char)text[k]))) {
                k++;
            }
            chunk_len = k - pos;
        } else if (c0 == '\n' && (pos + 1u) < text_len &&
                   sanitize_ascii((unsigned char)text[pos + 1u]) == '\n') {
            chunk_len = 2u;
        } else {
            chunk_len = 1u;
        }

        size_t slen = chunk_len;
        for (size_t i = 0u; i < slen; i++) {
            unsigned char ch = sanitize_ascii((unsigned char)text[pos + i]);
            int16_t id = (ch < 128u) ? m->char_to_id[ch] : -1;
            seq[i] = (id >= 0) ? (uint16_t)id : 0u;
        }
        pos += chunk_len;

        /* Apply BPE merges in exact trained order (in-place, zero heap) */
        for (uint16_t mi = 0u; mi < m->n_merges && slen >= 2u; mi++) {
            uint16_t a = m->merge_a[mi];
            uint16_t b = m->merge_b[mi];
            uint16_t nid = m->merge_nid[mi];
            size_t r = 0u, w = 0u;
            while (r < slen) {
                if ((r + 1u) < slen && seq[r] == a && seq[r + 1u] == b) {
                    seq[w++] = nid;
                    r += 2u;
                } else {
                    seq[w++] = seq[r++];
                }
            }
            slen = w;
        }

        for (size_t i = 0u; i < slen && out_n < max_out; i++) {
            out_ids[out_n++] = seq[i];
        }
    }
    return out_n;
}

const char *tsetlin_v12_token_str(const tsetlin_v12_model_t *m, uint16_t tok_id, size_t *out_len) {
    if (tok_id >= m->vocab_size) {
        if (out_len) *out_len = 0u;
        return "";
    }
    uint16_t off0 = m->tok_str_off[tok_id];
    uint16_t off1 = m->tok_str_off[tok_id + 1u];
    if (out_len) *out_len = (size_t)(off1 - off0);
    return m->tok_str_pool + off0;
}

void tsetlin_v12_step_token(const tsetlin_v12_model_t *m, tsetlin_v12_ctx_t *ctx, uint16_t tok_id) {
    if (tok_id >= m->vocab_size) {
        tok_id = 0u;
    }
    uint32_t slot = ctx->ring_head & TSETLIN_V12_RING_MASK;
    ctx->ring_tok[slot] = tok_id;
    ctx->ring_pos[slot] = m->pos_id[tok_id];
    ctx->ring_head++;

    if (tok_id == m->eos_id) {
        ctx->parity = 0u;
        ctx->story_toks = 0u;
        memset(ctx->ttl, 0, sizeof(ctx->ttl));
        ctx->story_start = ctx->ring_head;
        return;
    }

    if (ctx->story_toks < 65535u) {
        ctx->story_toks++;
    }
    uint8_t nl = m->n_latches;
    for (uint8_t k = 0u; k < nl; k++) {
        if (ctx->ttl[k] > 0u) {
            ctx->ttl[k]--;
        }
    }
    if ((int32_t)tok_id == (int32_t)m->parity_tok) {
        ctx->parity ^= 1u;
    }
    int8_t li = m->tok_to_latch[tok_id];
    if (li >= 0 && (uint8_t)li < nl) {
        ctx->ttl[(uint8_t)li] = TSETLIN_V12_LATCH_TTL;
    }
}

void tsetlin_v12_predict_scores(const tsetlin_v12_model_t *m, tsetlin_v12_ctx_t *ctx,
                                int32_t scores_out[TSETLIN_V12_VOCAB]) {
    const uint16_t V = m->vocab_size;

    /* 1. Initialize logits from exact int16 class bias */
    for (uint16_t v = 0u; v < V; v++) {
        scores_out[v] = (int32_t)m->bias[v];
    }

    /* 2. Extract 6-token context [t0, t1, t2, t3, t4, t5] (t5 = most recent, 0-padded if head < 6) */
    uint32_t head = ctx->ring_head;
    uint16_t c6[6];
    for (uint32_t k = 0u; k < 6u; k++) {
        uint32_t back = 6u - k;
        if (head >= back) {
            c6[k] = ctx->ring_tok[(head - back) & TSETLIN_V12_RING_MASK];
        } else {
            c6[k] = 0u;
        }
    }
    uint32_t t1 = c6[1], t2 = c6[2], t3 = c6[3], t4 = c6[4], t5 = c6[5];
    uint32_t p3 = m->pos_id[t3], p2 = m->pos_id[t4], p1 = m->pos_id[t5];

    /* 3. Collect active 16-bit unsupervised discourse state & accumulate sparse W_state */
    uint8_t abits[TSETLIN_V12_STATE_BITS];
    uint8_t n_ab = 0u;
    if (ctx->parity) {
        abits[n_ab++] = 0u;
    }
    uint8_t nl = m->n_latches;
    for (uint8_t k = 0u; k < nl; k++) {
        if (ctx->ttl[k] > 0u) {
            abits[n_ab++] = (uint8_t)(1u + k);
        }
    }
    uint8_t pos_base = (uint8_t)(1u + nl);
    if (ctx->story_toks >= 10u) {
        abits[n_ab++] = pos_base;
    }
    if (ctx->story_toks >= 42u) {
        abits[n_ab++] = (uint8_t)(pos_base + 1u);
    }

    for (uint8_t i = 0u; i < n_ab; i++) {
        uint8_t b = abits[i];
        uint16_t p0 = m->st_row_ptr[b];
        uint16_t pe = m->st_row_ptr[b + 1u];
        for (uint16_t p = p0; p < pe; p++) {
            scores_out[m->st_col[p]] += ((int32_t)m->st_val[p]) << 2;
        }
    }

    /* 4. Exact anchored boolean clause dispatch (direct t1 + 256-bucket radix keys32 + keys64) */
    int16_t c_t1 = m->t1_cid[t5];
    if (c_t1 >= 0) {
        add_clause_row(m, (uint16_t)c_t1, scores_out);
    }

    const uint32_t static_k32[8] = {
        tsetlin_pack_key32(2u,  0u, t4, t5),
        tsetlin_pack_key32(3u,  t3, t4, t5),
        tsetlin_pack_key32(6u,  0u, t3, t5),
        tsetlin_pack_key32(7u,  0u, t2, t5),
        tsetlin_pack_key32(8u,  0u, p2, p1),
        tsetlin_pack_key32(9u,  p3, p2, p1),
        tsetlin_pack_key32(10u, 0u, p2, t5),
        tsetlin_pack_key32(11u, 0u, t4, p1),
    };
    for (int i = 0; i < 8; i++) {
        int32_t cid = lookup_key32(m, static_k32[i]);
        if (cid >= 0) {
            add_clause_row(m, (uint16_t)cid, scores_out);
        }
    }

    uint8_t rcap = m->rec_state_cap;
    for (uint8_t i = 0u; i < n_ab; i++) {
        uint32_t b = abits[i];
        if (b < rcap) {
            int32_t c1 = lookup_key32(m, tsetlin_pack_key32(12u, 0u, b, t5));
            if (c1 >= 0) add_clause_row(m, (uint16_t)c1, scores_out);
            int32_t c2 = lookup_key32(m, tsetlin_pack_key32(13u, b, t4, t5));
            if (c2 >= 0) add_clause_row(m, (uint16_t)c2, scores_out);
            int32_t c3 = lookup_key32(m, tsetlin_pack_key32(14u, 0u, b, p1));
            if (c3 >= 0) add_clause_row(m, (uint16_t)c3, scores_out);
        }
    }

    if (m->n_k64 > 0u) {
        int32_t c4 = lookup_key64(m, tsetlin_pack_key64(4u, 0u, t2, t3, t4, t5));
        if (c4 >= 0) add_clause_row(m, (uint16_t)c4, scores_out);
        int32_t c5 = lookup_key64(m, tsetlin_pack_key64(5u, t1, t2, t3, t4, t5));
        if (c5 >= 0) add_clause_row(m, (uint16_t)c5, scores_out);
    }

    /* 5. Single-pass 5-channel story recall (priority 4 < 3 < 0 < 1 < 2, O(touched) cleanup!) */
    uint32_t st_start = ctx->story_start;
    if (head >= st_start + 3u) {
        uint32_t cur_len = head - st_start;
        uint32_t lo = (cur_len > TSETLIN_V12_ECHO_WIN) ? (head - TSETLIN_V12_ECHO_WIN) : st_start;
        uint32_t rare_lo = (cur_len > TSETLIN_V12_RARE_WIN) ? (head - TSETLIN_V12_RARE_WIN) : st_start;
        uint32_t hi = head - 3u;
        /* Guard against ring wraparound if story_start is older than RING_SIZE - 4 */
        if (head > (TSETLIN_V12_RING_SIZE - 4u)) {
            uint32_t ring_min = head - (TSETLIN_V12_RING_SIZE - 4u);
            if (lo < ring_min) lo = ring_min;
            if (rare_lo < ring_min) rare_lo = ring_min;
        }

        static const uint8_t ch_rank[5] = { 2u, 3u, 4u, 1u, 0u };
        uint16_t touched[128];
        uint16_t n_touched = 0u;
        uint8_t *best_ch = ctx->echo_best_ch;
        uint8_t t5_nonstop = bitset_test(m->non_stop_bits, (uint16_t)t5);

        for (uint32_t p = lo; p <= hi; p++) {
            uint16_t nv = ctx->ring_tok[p & TSETLIN_V12_RING_MASK];
            uint8_t best_new = 0xFFu;

            if (p >= rare_lo && bitset_test(m->rare_mask_bits, nv)) {
                best_new = 4u;
            }
            if (p >= st_start + 2u) {
                uint16_t prev1 = ctx->ring_tok[(p - 1u) & TSETLIN_V12_RING_MASK];
                if (prev1 == (uint16_t)t5) {
                    if (t5_nonstop && ctx->ring_pos[(p - 2u) & TSETLIN_V12_RING_MASK] == (uint8_t)p2) {
                        best_new = 3u;
                    }
                    if (ctx->ring_tok[(p - 2u) & TSETLIN_V12_RING_MASK] == (uint16_t)t4) {
                        best_new = 0u;
                        if (p >= st_start + 3u &&
                            ctx->ring_tok[(p - 3u) & TSETLIN_V12_RING_MASK] == (uint16_t)t3) {
                            best_new = 1u;
                            if (p >= st_start + 4u &&
                                ctx->ring_tok[(p - 4u) & TSETLIN_V12_RING_MASK] == (uint16_t)t2) {
                                best_new = 2u;
                            }
                        }
                    }
                }
            }

            if (best_new != 0xFFu) {
                uint8_t cur = best_ch[nv];
                if (cur == 0xFFu) {
                    best_ch[nv] = best_new;
                    if (n_touched < 128u) {
                        touched[n_touched++] = nv;
                    }
                } else if (ch_rank[best_new] > ch_rank[cur]) {
                    best_ch[nv] = best_new;
                }
            }
        }

        for (uint16_t i = 0u; i < n_touched; i++) {
            uint16_t nv = touched[i];
            scores_out[nv] += (int32_t)m->w_echo[best_ch[nv]];
            best_ch[nv] = 0xFFu;
        }
    }
}

uint16_t tsetlin_v12_sample_next(const tsetlin_v12_model_t *m, tsetlin_v12_ctx_t *ctx,
                                 const tsetlin_v12_gen_cfg_t *cfg, uint16_t gen_step_idx) {
    int32_t scores[TSETLIN_V12_VOCAB];
    tsetlin_v12_predict_scores(m, ctx, scores);

    const uint16_t V = m->vocab_size;

    if (cfg->prevent_early_eos && gen_step_idx < 42u) {
        for (uint8_t i = 0u; i < m->n_eos_like; i++) {
            scores[m->eos_like[i]] -= 400;
        }
    }

    /* Bigram / trigram recency loop guard over last 48 tokens (exact v12 match) */
    if (cfg->apply_rep_guard && ctx->ring_head >= 3u) {
        uint32_t head = ctx->ring_head;
        uint32_t win = (head < 48u) ? head : 48u;
        uint32_t base = head - win;
        uint16_t last1 = ctx->ring_tok[(head - 1u) & TSETLIN_V12_RING_MASK];
        uint16_t last2 = ctx->ring_tok[(head - 2u) & TSETLIN_V12_RING_MASK];
        for (uint32_t p = base + 2u; p < head; p++) {
            if (ctx->ring_tok[(p - 2u) & TSETLIN_V12_RING_MASK] == last2 &&
                ctx->ring_tok[(p - 1u) & TSETLIN_V12_RING_MASK] == last1) {
                scores[ctx->ring_tok[p & TSETLIN_V12_RING_MASK]] -= 260;
            }
        }
        if (win >= 4u) {
            uint16_t last3 = ctx->ring_tok[(head - 3u) & TSETLIN_V12_RING_MASK];
            for (uint32_t p = base + 3u; p < head; p++) {
                if (ctx->ring_tok[(p - 3u) & TSETLIN_V12_RING_MASK] == last3 &&
                    ctx->ring_tok[(p - 2u) & TSETLIN_V12_RING_MASK] == last2 &&
                    ctx->ring_tok[(p - 1u) & TSETLIN_V12_RING_MASK] == last1) {
                    scores[ctx->ring_tok[p & TSETLIN_V12_RING_MASK]] -= 420;
                }
            }
        }
    }

    if (cfg->top_k <= 1u) {
        uint16_t best_id = 0u;
        int32_t best_sc = scores[0];
        for (uint16_t v = 1u; v < V; v++) {
            if (scores[v] > best_sc) {
                best_sc = scores[v];
                best_id = v;
            }
        }
        return best_id;
    }

    /* Margin-gated pure-integer Top-K sampling (zero floats, deterministic xorshift32) */
    uint8_t K = (cfg->top_k > 8u) ? 8u : cfg->top_k;
    int32_t  top_val[8];
    uint16_t top_idx[8];
    for (uint8_t j = 0u; j < K; j++) {
        top_val[j] = -2147483647;
        top_idx[j] = 0u;
    }
    for (uint16_t v = 0u; v < V; v++) {
        int32_t s = scores[v];
        if (s <= top_val[K - 1u]) {
            continue;
        }
        int pos = (int)K - 1;
        while (pos > 0 && s > top_val[pos - 1]) {
            top_val[pos] = top_val[pos - 1];
            top_idx[pos] = top_idx[pos - 1];
            pos--;
        }
        top_val[pos] = s;
        top_idx[pos] = v;
    }

    int32_t s0 = top_val[0];
    int32_t temp = (cfg->temp_int > 0) ? (int32_t)cfg->temp_int : 1;
    uint32_t wts[8];
    uint32_t tot_w = 0u;
    for (uint8_t j = 0u; j < K; j++) {
        int32_t gap = s0 - top_val[j];
        if (j > 0u && gap > (int32_t)cfg->max_gap) {
            wts[j] = 0u;
        } else {
            int32_t shift = 7 - (gap / temp);
            if (shift < 0) shift = 0;
            if (shift > 7) shift = 7;
            wts[j] = 1u << (uint32_t)shift;
        }
        tot_w += wts[j];
    }

    uint32_t rng = ctx->rng_state;
    rng ^= (rng << 13);
    rng ^= (rng >> 17);
    rng ^= (rng << 5);
    ctx->rng_state = rng;

    uint32_t pick = (tot_w > 0u) ? (rng % tot_w) : 0u;
    uint32_t acc = 0u;
    uint16_t nxt = top_idx[0];
    for (uint8_t j = 0u; j < K; j++) {
        acc += wts[j];
        if (pick < acc) {
            nxt = top_idx[j];
            break;
        }
    }
    return nxt;
}

size_t tsetlin_v12_generate(const tsetlin_v12_model_t *m, tsetlin_v12_ctx_t *ctx,
                            const char *prompt, size_t max_new_toks,
                            const tsetlin_v12_gen_cfg_t *cfg,
                            tsetlin_v12_tok_cb_t cb, void *user) {
    tsetlin_v12_reset(ctx, cfg->seed);

    /* Trim trailing spaces to match Python v12 seed_text.lower().rstrip(" ") */
    size_t plen = strlen(prompt);
    while (plen > 0u && prompt[plen - 1u] == ' ') {
        plen--;
    }

    uint16_t prompt_ids[128];
    size_t n_pr = tsetlin_v12_bpe_encode(m, prompt, plen, prompt_ids, 128u);
    for (size_t i = 0u; i < n_pr; i++) {
        tsetlin_v12_step_token(m, ctx, prompt_ids[i]);
        if (cb) {
            size_t tlen = 0u;
            const char *ts = tsetlin_v12_token_str(m, prompt_ids[i], &tlen);
            cb(ts, tlen, prompt_ids[i], user);
        }
    }

    size_t gen_n = 0u;
    for (uint16_t step = 0u; step < (uint16_t)max_new_toks; step++) {
        uint16_t nxt = tsetlin_v12_sample_next(m, ctx, cfg, step);
        tsetlin_v12_step_token(m, ctx, nxt);
        gen_n++;
        if (cb) {
            size_t tlen = 0u;
            const char *ts = tsetlin_v12_token_str(m, nxt, &tlen);
            cb(ts, tlen, nxt, user);
        }
        if (nxt == m->eos_id && step >= 42u) {
            break;
        }
    }
    return gen_n;
}
