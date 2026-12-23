#ifndef BPE_CODEC_H
#define BPE_CODEC_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * bpe_codec.h — 100% pure-integer C99 SentencePiece BPE-8192 encoder/decoder.
 * Loads bpe8192_codec.bin emitted by prep_chat_corpus.py (magic 0x42504538).
 * Supports byte fallback (<0x00>..<0xFF>) and user-defined chat tokens:
 *   <|user|>, <|thought|>, <|assistant|>, <|end|>
 */

#define BPE_MAGIC      0x42504538U
#define BPE_HT_CAP     32768U
#define BPE_HT_MASK    (BPE_HT_CAP - 1U)
#define BPE_MAX_PIECE  128

typedef struct {
    uint32_t V;
    uint32_t bos_id;
    uint32_t eos_id;
    uint32_t user_id;
    uint32_t thought_id;
    uint32_t asst_id;
    uint32_t end_id;
    uint32_t byte_base_id;
    uint32_t pool_bytes;

    int32_t  *score_q;
    uint32_t *piece_off;
    uint16_t *piece_len;
    uint8_t  *piece_type;
    uint8_t  *pool;

    /* Open-addressed FNV-1a lookup table: piece bytes -> token id (-1 = empty) */
    int32_t   ht_id[BPE_HT_CAP];
    uint64_t  ht_hash[BPE_HT_CAP];
} BPECodec;

static inline uint64_t bpe_fnv1a_bytes(const uint8_t *s, int len) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < len; i++) {
        h ^= (uint64_t)s[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static inline int bpe_lookup(const BPECodec *bc, const uint8_t *s, int len) {
    if (len <= 0 || len >= BPE_MAX_PIECE) return -1;
    uint64_t h = bpe_fnv1a_bytes(s, len);
    uint32_t slot = (uint32_t)h & BPE_HT_MASK;
    for (;;) {
        int32_t id = bc->ht_id[slot];
        if (id < 0) return -1;
        if (bc->ht_hash[slot] == h && (int)bc->piece_len[id] == len) {
            if (memcmp(bc->pool + bc->piece_off[id], s, (size_t)len) == 0) {
                return (int)id;
            }
        }
        slot = (slot + 1U) & BPE_HT_MASK;
    }
}

static inline int bpe_codec_load(BPECodec *bc, const char *path) {
    memset(bc, 0, sizeof(*bc));
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t hdr[10];
    if (fread(hdr, sizeof(uint32_t), 10, f) != 10) { fclose(f); return -1; }
    if (hdr[0] != BPE_MAGIC || hdr[1] == 0 || hdr[1] > 65536U) { fclose(f); return -1; }

    bc->V            = hdr[1];
    bc->bos_id       = hdr[2];
    bc->eos_id       = hdr[3];
    bc->user_id      = hdr[4];
    bc->thought_id   = hdr[5];
    bc->asst_id      = hdr[6];
    bc->end_id       = hdr[7];
    bc->byte_base_id = hdr[8];
    bc->pool_bytes   = hdr[9];

    bc->score_q    = (int32_t  *)malloc((size_t)bc->V * sizeof(int32_t));
    bc->piece_off  = (uint32_t *)malloc((size_t)bc->V * sizeof(uint32_t));
    bc->piece_len  = (uint16_t *)malloc((size_t)bc->V * sizeof(uint16_t));
    bc->piece_type = (uint8_t  *)malloc((size_t)bc->V * sizeof(uint8_t));
    bc->pool       = (uint8_t  *)malloc((size_t)bc->pool_bytes + 1U);
    if (!bc->score_q || !bc->piece_off || !bc->piece_len || !bc->piece_type || !bc->pool) {
        fclose(f);
        return -1;
    }
    if (fread(bc->score_q,    sizeof(int32_t),  bc->V, f) != bc->V ||
        fread(bc->piece_off,  sizeof(uint32_t), bc->V, f) != bc->V ||
        fread(bc->piece_len,  sizeof(uint16_t), bc->V, f) != bc->V ||
        fread(bc->piece_type, sizeof(uint8_t),  bc->V, f) != bc->V ||
        fread(bc->pool,       1, bc->pool_bytes, f) != bc->pool_bytes) {
        fclose(f);
        return -1;
    }
    fclose(f);
    bc->pool[bc->pool_bytes] = 0;

    for (uint32_t i = 0; i < BPE_HT_CAP; i++) {
        bc->ht_id[i] = -1;
        bc->ht_hash[i] = 0;
    }
    for (uint32_t tid = 0; tid < bc->V; tid++) {
        if (bc->piece_type[tid] != 0) continue;
        const uint8_t *p = bc->pool + bc->piece_off[tid];
        int plen = (int)bc->piece_len[tid];
        uint64_t h = bpe_fnv1a_bytes(p, plen);
        uint32_t slot = (uint32_t)h & BPE_HT_MASK;
        while (bc->ht_id[slot] >= 0) slot = (slot + 1U) & BPE_HT_MASK;
        bc->ht_id[slot] = (int32_t)tid;
        bc->ht_hash[slot] = h;
    }
    return 0;
}

static inline void bpe_codec_free(BPECodec *bc) {
    free(bc->score_q);
    free(bc->piece_off);
    free(bc->piece_len);
    free(bc->piece_type);
    free(bc->pool);
    memset(bc, 0, sizeof(*bc));
}

typedef struct {
    int prev;
    int next;
    int off;
    int len;
    int tid;
    int alive;
} BPESym;

static inline int bpe_encode_segment(
    const BPECodec *bc,
    const uint8_t *seg,
    int seg_len,
    int add_prefix,
    uint16_t *out_ids,
    int max_out
) {
    if (seg_len <= 0 || max_out <= 0) return 0;

    /* Transform ASCII spaces -> UTF-8 U+2581 (E2 96 81), optional leading prefix */
    int cap_buf = seg_len * 3 + 8;
    uint8_t *buf = (uint8_t *)malloc((size_t)cap_buf);
    if (!buf) return 0;
    int nbuf = 0;
    if (add_prefix) {
        buf[nbuf++] = 0xE2U;
        buf[nbuf++] = 0x96U;
        buf[nbuf++] = 0x81U;
    }
    for (int i = 0; i < seg_len; i++) {
        if (seg[i] == (uint8_t)' ') {
            buf[nbuf++] = 0xE2U;
            buf[nbuf++] = 0x96U;
            buf[nbuf++] = 0x81U;
        } else {
            buf[nbuf++] = seg[i];
        }
    }

    BPESym *syms = (BPESym *)malloc((size_t)(nbuf + 2) * sizeof(BPESym));
    if (!syms) { free(buf); return 0; }

    /* Split UTF-8 buffer into initial codepoint symbols (or byte fallback) */
    int nsym = 0;
    int p = 0;
    while (p < nbuf) {
        int clen = 1;
        uint8_t b0 = buf[p];
        if ((b0 & 0xE0U) == 0xC0U && p + 1 < nbuf) clen = 2;
        else if ((b0 & 0xF0U) == 0xE0U && p + 2 < nbuf) clen = 3;
        else if ((b0 & 0xF8U) == 0xF0U && p + 3 < nbuf) clen = 4;

        /* SentencePiece split_digits=True: keep digits as singletons; handle single char lookup */
        int tid = bpe_lookup(bc, buf + p, clen);
        if (tid >= 0) {
            syms[nsym].prev = nsym - 1;
            syms[nsym].next = nsym + 1;
            syms[nsym].off = p;
            syms[nsym].len = clen;
            syms[nsym].tid = tid;
            syms[nsym].alive = 1;
            nsym++;
        } else {
            /* Byte fallback for unknown UTF-8 / control bytes (e.g. '\n' -> <0x0A>) */
            for (int k = 0; k < clen; k++) {
                syms[nsym].prev = nsym - 1;
                syms[nsym].next = nsym + 1;
                syms[nsym].off = p + k;
                syms[nsym].len = 1;
                syms[nsym].tid = (int)(bc->byte_base_id + (uint32_t)buf[p + k]);
                syms[nsym].alive = 1;
                nsym++;
            }
        }
        p += clen;
    }
    if (nsym == 0) { free(syms); free(buf); return 0; }
    syms[nsym - 1].next = -1;

    /* Greedy BPE merge loop (exact integer score ordering, deterministic earliest tie-break) */
    uint8_t tmp[BPE_MAX_PIECE];
    for (;;) {
        int best_i = -1;
        int best_tid = -1;
        int32_t best_sc = -2147483647;

        for (int i = 0; i >= 0; i = syms[i].next) {
            int j = syms[i].next;
            if (j < 0) break;
            int cl = syms[i].len + syms[j].len;
            if (cl >= BPE_MAX_PIECE) continue;
            /* Never merge byte-fallback tokens */
            if (bc->piece_type[syms[i].tid] == 3 || bc->piece_type[syms[j].tid] == 3) continue;
            memcpy(tmp, buf + syms[i].off, (size_t)syms[i].len);
            memcpy(tmp + syms[i].len, buf + syms[j].off, (size_t)syms[j].len);
            int mtid = bpe_lookup(bc, tmp, cl);
            if (mtid >= 0) {
                int32_t sc = bc->score_q[mtid];
                if (best_i < 0 || sc > best_sc) {
                    best_i = i;
                    best_tid = mtid;
                    best_sc = sc;
                }
            }
        }
        if (best_i < 0) break;

        int j = syms[best_i].next;
        syms[best_i].len += syms[j].len;
        syms[best_i].tid = best_tid;
        syms[best_i].next = syms[j].next;
        if (syms[j].next >= 0) syms[syms[j].next].prev = best_i;
        syms[j].alive = 0;
    }

    int n_out = 0;
    for (int i = 0; i >= 0 && n_out < max_out; i = syms[i].next) {
        out_ids[n_out++] = (uint16_t)syms[i].tid;
    }
    free(syms);
    free(buf);
    return n_out;
}

/*
 * Encode arbitrary UTF-8 string (including special chat tags <|user|>, <|thought|>,
 * <|assistant|>, <|end|>) into uint16_t token IDs using exact SentencePiece BPE rules.
 */
static inline int bpe_encode(
    const BPECodec *bc,
    const char *text,
    int text_len,
    uint16_t *out_ids,
    int max_out
) {
    const uint32_t sp_ids[4] = { bc->user_id, bc->thought_id, bc->asst_id, bc->end_id };
    const uint8_t u_sp[3] = { 0xE2U, 0x96U, 0x81U };
    int bare_sp_id = bpe_lookup(bc, u_sp, 3);
    int n_out = 0;
    int seg_start = 0;
    int is_first_seg = 1;

    for (int i = 0; i < text_len && n_out < max_out; ) {
        int matched = -1;
        int mlen = 0;
        if (text[i] == '<' && i + 1 < text_len && text[i + 1] == '|') {
            for (int k = 0; k < 4; k++) {
                uint32_t tid = sp_ids[k];
                int plen = (int)bc->piece_len[tid];
                if (i + plen <= text_len && memcmp(text + i, bc->pool + bc->piece_off[tid], (size_t)plen) == 0) {
                    matched = (int)tid;
                    mlen = plen;
                    break;
                }
            }
        }
        if (matched >= 0) {
            if (i > seg_start) {
                n_out += bpe_encode_segment(
                    bc, (const uint8_t *)(text + seg_start), i - seg_start,
                    is_first_seg, out_ids + n_out, max_out - n_out
                );
                is_first_seg = 0;
            } else if (is_first_seg && bare_sp_id >= 0 && n_out < max_out) {
                /* SentencePiece add_dummy_prefix=True prepends U+2581 before leading user-defined symbols */
                out_ids[n_out++] = (uint16_t)bare_sp_id;
                is_first_seg = 0;
            }
            if (n_out < max_out) out_ids[n_out++] = (uint16_t)matched;
            i += mlen;
            seg_start = i;
            is_first_seg = 0;
        } else {
            i++;
        }
    }
    if (text_len > seg_start && n_out < max_out) {
        n_out += bpe_encode_segment(
            bc, (const uint8_t *)(text + seg_start), text_len - seg_start,
            is_first_seg, out_ids + n_out, max_out - n_out
        );
    }
    return n_out;
}

/* Decode token sequence to printable UTF-8 text (strips single leading dummy space). */
static inline int bpe_decode(
    const BPECodec *bc,
    const uint16_t *ids,
    int n_ids,
    char *out,
    int max_out,
    int skip_special
) {
    int pos = 0;
    int at_start = 1;
    for (int i = 0; i < n_ids && pos < max_out - 1; i++) {
        uint16_t tid = ids[i];
        if (tid >= bc->V) continue;
        uint8_t pt = bc->piece_type[tid];
        if (pt == 1) {
            if (tid == bc->eos_id) at_start = 1;
            continue;
        }
        if (pt == 2) {
            if (!skip_special) {
                int plen = (int)bc->piece_len[tid];
                const uint8_t *p = bc->pool + bc->piece_off[tid];
                for (int k = 0; k < plen && pos < max_out - 1; k++) out[pos++] = (char)p[k];
            }
            at_start = 1;
            continue;
        }
        if (pt == 3) {
            uint8_t b = (uint8_t)(tid - bc->byte_base_id);
            out[pos++] = (char)b;
            if (b == '\n') at_start = 1;
            else at_start = 0;
            continue;
        }
        const uint8_t *p = bc->pool + bc->piece_off[tid];
        int plen = (int)bc->piece_len[tid];
        for (int k = 0; k < plen && pos < max_out - 1; ) {
            if (k + 2 < plen && p[k] == 0xE2U && p[k + 1] == 0x96U && p[k + 2] == 0x81U) {
                if (!at_start) out[pos++] = ' ';
                at_start = 0;
                k += 3;
            } else {
                out[pos++] = (char)p[k++];
                at_start = 0;
            }
        }
    }
    out[pos] = '\0';
    return pos;
}

#endif /* BPE_CODEC_H */
