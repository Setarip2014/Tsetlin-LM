"""
v16 Bitwise Popcount Sparse Attention + 2-Level Factorized Concept Bottleneck Tsetlin-LM (V = 8,192).

100% pure-boolean / pure-integer architecture (ZERO floats at inference, ZERO backpropagation,
ZERO hardcoded English word lists) accelerated by pure-C99 hardware POPCNT kernels
(tsetlin_v16_attention_kernel.c).

Replaces v15's exact n-gram echo cache with 4-Head Pure-Integer Bitwise Popcount Sparse Attention
over a 256-whole-word (~1,020 byte) causal window:
  - Head 0: Exact / Strong Anchored Induction (3/2-word & strong syntactic-context induction) -> V = ids[p+1]
  - Head 1: Fuzzy Bitwise Semantic Induction (POPCNT Dice similarity across synonyms/siblings) -> V = ids[p+1]
  - Head 2: Syntactic-Slot x Document-Topic Q/K Attention:
            a_2(t,p) = Dice(q_next[t1], sig_syn[w_p]) + Dice(Q_doc(t), sig_doc[w_p]) + recency -> V = w_p
  - Head 3: Rare-Entity Salience Attention modulated by Q_doc & Q_next compatibility -> V = w_p

All 4 heads normalize Top-8 candidates into exact Q8 Boltzmann weights (sum = 256) with learned
context-gated gains W_gate[c1][4] (pure-integer Boltzmann updates) and feed attention-pooled
semantic topic bits (smask, top_topic) + attended concept class (attn_cls) into Stage 1 & Stage 2!

Strict bit-exact byte accounting bills ALL 412 KB of binary signature & gate tables inside the
4.0 MB / 8.0 MB / 16.0 MB budgets, and live single-token decode timing runs ALL 4 POPCNT attention
heads from scratch inside CLOCK_MONOTONIC.
"""

import argparse
import ctypes
import math
import os
import subprocess
import time
import numpy as np
import torch
import torch.nn.functional as F

from wt_bpe8192 import FastHeapBPE, get_wikitext2_bpe8192, get_wikitext103_50m_bpe8192
from tsetlin_lm_v15_factorized import (
    EXP_LUT_SCALE,
    EXP_LUT_LEN,
    EXP_LUT_NP,
    POPCNT_U8,
    popcount_kmedoids_fast,
    build_stage1_tables,
    build_stage2_tables,
    compute_exact_chain_rule_bpb,
    prepare_prune_pool,
    prune_from_pool,
)

N_HEADS = 4
ATTN_K = 8
ATTN_LUT_SCALE = 48
ATTN_LUT_LEN = 512
ATTN_LUT_NP = np.array(
    [max(0, int(round(65536.0 * math.exp(-x / float(ATTN_LUT_SCALE))))) for x in range(ATTN_LUT_LEN)],
    dtype=np.int32,
)

KERNEL_C = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tsetlin_v16_attention_kernel.c")
KERNEL_SO = "/tmp/libtsetlin_v16.so"


def load_v16_kernel():
    if (not os.path.exists(KERNEL_SO)) or (os.path.getmtime(KERNEL_C) > os.path.getmtime(KERNEL_SO)):
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror",
             "-shared", "-fPIC", "-o", KERNEL_SO, KERNEL_C],
            check=True,
        )
    lib = ctypes.CDLL(KERNEL_SO)

    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i16_p = ctypes.POINTER(ctypes.c_int16)
    c_i8_p = ctypes.POINTER(ctypes.c_int8)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_u32_p = ctypes.POINTER(ctypes.c_uint32)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)

    lib.apply_l1_shrink_i16.argtypes = [c_i16_p, ctypes.c_uint64, ctypes.c_int32]
    lib.quantize_i16_to_i8.argtypes = [c_i16_p, c_i8_p, ctypes.c_uint64]
    lib.build_hash_table_c.argtypes = [
        ctypes.c_int32, c_u64_p, c_u32_p, c_u64_p, c_u32_p, ctypes.c_uint64,
    ]
    lib.extract_v16_attention_sequence.argtypes = [
        ctypes.c_int32, c_u16_p, c_u8_p, c_u8_p, c_u16_p, c_u8_p, ctypes.c_uint16,
        c_u64_p, c_u8_p, c_u64_p, c_u8_p, c_u64_p, c_u8_p,
        c_i32_p, ctypes.c_int32,
        c_u64_p, c_u8_p, c_u8_p, c_u16_p, c_u8_p, c_u8_p,
    ]
    lib.train_epoch_v16_dense.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32,
        c_u32_p, c_u16_p, c_u8_p, c_u8_p, c_u16_p,
        c_u32_p, c_u8_p, c_u32_p, c_u8_p, c_u64_p,
        c_u64_p, c_u16_p, c_u8_p, c_u8_p,
        c_i32_p, ctypes.c_int32,
        c_i16_p, c_i16_p, c_i32_p, c_i32_p, c_i16_p, c_i32_p,
        c_i16_p, c_i16_p, c_i32_p, c_i32_p, c_i16_p, c_i32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_uint64,
    ]
    lib.recalib_epoch_v16_sparse.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_u32_p, c_u16_p, c_u8_p, c_u8_p, c_u16_p,
        c_u32_p, c_u8_p, c_u32_p, c_u8_p,
        c_u64_p, c_u16_p, c_u8_p, c_u8_p,
        c_i32_p, ctypes.c_int32,
        c_u32_p, c_u8_p, c_i16_p,
        c_u32_p, c_u8_p, c_i16_p,
        c_i32_p, c_i32_p, c_i16_p, c_i32_p,
        c_u32_p, c_u8_p, c_i16_p,
        c_u32_p, c_u8_p, c_i16_p,
        c_i32_p, c_i32_p, c_i16_p, c_i32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_uint64,
    ]
    lib.eval_v16_int8.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32,
        c_u16_p, c_u8_p, c_u8_p, c_u16_p, c_u16_p, c_u8_p, c_u8_p,
        c_u64_p, c_u8_p, c_u64_p, c_u8_p, c_u64_p, c_u8_p,
        c_u32_p, c_u8_p, c_u32_p, c_u8_p,
        c_u64_p, c_u8_p, c_u64_p, c_u32_p, ctypes.c_uint64,
        c_u64_p, c_i32_p, ctypes.c_int32, c_i32_p, ctypes.c_int32,
        c_i8_p, c_i8_p, c_i8_p, c_u64_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_i32_p, c_i32_p, c_i16_p, c_i32_p,
        c_i32_p, c_i32_p, c_i16_p, c_i32_p,
        c_i32_p, c_i32_p, c_u32_p, c_i32_p, c_i32_p, c_u64_p,
    ]
    lib.decode_next_v16_causal_int8.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_u8_p, c_u8_p, c_u16_p, c_u16_p,
        c_u32_p, ctypes.c_int32, c_u64_p, ctypes.c_int32,
        c_u64_p, c_u32_p, ctypes.c_uint64,
        ctypes.c_uint64, c_u16_p, c_u8_p, c_u8_p,
        c_u16_p, ctypes.c_int32, ctypes.c_int32,
        c_i32_p, ctypes.c_int32,
        c_i8_p, c_i8_p, c_i8_p, c_u64_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_i32_p, c_i32_p, c_i16_p, c_i32_p,
        c_i32_p, c_i32_p, c_i16_p, c_i32_p,
        c_u16_p, c_u64_p,
    ]
    return lib


def build_ht(lib, keys: np.ndarray, vals: np.ndarray | None = None):
    n = len(keys)
    ht_size = 1
    while ht_size < max(16, int(n * 2.6)):
        ht_size <<= 1
    ht_keys = np.zeros(ht_size, dtype=np.uint64)
    ht_vals = np.zeros(ht_size, dtype=np.uint32)
    if vals is None:
        vals = np.arange(n, dtype=np.uint32)
    lib.build_hash_table_c(
        n,
        keys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        vals.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ht_keys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ht_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.c_uint64(ht_size),
    )
    return ht_keys, ht_vals, np.uint64(ht_size - 1)


def _pack_128_u64(bits_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack (V, 128) {0,1} uint8 matrix into contiguous (V, 2) uint64 + popcount (V,) uint8."""
    V = bits_u8.shape[0]
    out = np.zeros((V, 2), dtype=np.uint64)
    for b in range(64):
        m = np.uint64(1) << np.uint64(b)
        out[bits_u8[:, b] != 0, 0] |= m
        out[bits_u8[:, 64 + b] != 0, 1] |= m
    pop = bits_u8.sum(axis=1).astype(np.uint8)
    return np.ascontiguousarray(out), np.ascontiguousarray(pop)


# ======================================================================================
# 1. UNSUPERVISED PURE-INTEGER SIGNATURES (sig_syn, sig_doc, q_next) & 256-CLASS TREE
# ======================================================================================

def build_v16_signatures_and_concepts(train_ids: np.ndarray, V: int, vocab: list[str],
                                      n_singletons: int = 24, max_cls_size: int = 52,
                                      verbose: bool = True):
    """
    100% unsupervised pure-integer representation & Q/K projection discovery (ZERO floats!):
      - sig_syn[V, 2]  (128b): immediate ±1 syntactic PMI lift vs top-64 anchors
      - sig_doc[V, 2]  (128b): paragraph-range ±2..±24 semantic PMI lift vs 128 content anchors
      - q_next[V, 2]   (128b): learned syntactic Query projection (PMI of next-token sig_syn bits!)
      - 256-class balanced concept tree (24 singletons + 232 balanced clusters, max_cls_size=52)
      - POS_32, TOPIC_56, auto-discovered parity tokens, rare whole-word entity mask
    """
    t0 = time.time()
    N = len(train_ids)
    tf = np.bincount(train_ids, minlength=V).astype(np.int64)
    rank = np.argsort(-tf)

    # --- 1. Immediate ±1 Syntactic Signatures (128 bits) ---
    syn_anchors = rank[:64]
    syn_map = np.full(V, -1, dtype=np.int32)
    syn_map[syn_anchors] = np.arange(64, dtype=np.int32)
    syn_tf = tf[syn_anchors]

    a_l = syn_map[train_ids[:-1]]
    ml = a_l >= 0
    cooc_l = np.bincount(train_ids[1:][ml].astype(np.int64) * 64 + a_l[ml], minlength=V * 64).reshape(V, 64)

    a_r = syn_map[train_ids[1:]]
    mr = a_r >= 0
    cooc_r = np.bincount(train_ids[:-1][mr].astype(np.int64) * 64 + a_r[mr], minlength=V * 64).reshape(V, 64)

    bits_l = (cooc_l * (N * 4) > (tf[:, None] * syn_tf[None, :]) * 5) & (cooc_l >= 2)
    bits_r = (cooc_r * (N * 4) > (tf[:, None] * syn_tf[None, :]) * 5) & (cooc_r >= 2)
    empty_syn = (~bits_l.any(axis=1)) & (~bits_r.any(axis=1))
    if empty_syn.any():
        bits_l[empty_syn] = (cooc_l[empty_syn] * (N * 4) > (tf[empty_syn, None] * syn_tf[None, :]) * 5) & (cooc_l[empty_syn] >= 1)
        bits_r[empty_syn] = (cooc_r[empty_syn] * (N * 4) > (tf[empty_syn, None] * syn_tf[None, :]) * 5) & (cooc_r[empty_syn] >= 1)

    syn_bits = np.concatenate([bits_l, bits_r], axis=1).astype(np.uint8)  # (V, 128)
    sig_syn, pop_syn = _pack_128_u64(syn_bits)
    pos_u8 = np.packbits(syn_bits, axis=1)
    pos_tok = popcount_kmedoids_fast(pos_u8, tf, n_clusters=32, n_iters=6).astype(np.uint8)

    # --- 2. Pure-Integer Learned Query Projection `q_next[u]` (128 bits: expected sig_syn of next word!) ---
    bi_keys = (train_ids[:-1].astype(np.int64) << 13) | train_ids[1:].astype(np.int64)
    uk, uc = np.unique(bi_keys, return_counts=True)
    u_id = (uk >> 13).astype(np.int32)
    v_id = (uk & 8191).astype(np.int32)
    q_next_bits = np.zeros((V, 128), dtype=np.uint8)
    for b in range(128):
        m = syn_bits[v_id, b] != 0
        if not m.any():
            continue
        acc = np.zeros(V, dtype=np.int64)
        np.add.at(acc, u_id[m], uc[m])
        bf = int(acc.sum())
        if bf > 0:
            q_next_bits[:, b] = ((acc * (N * 4) > (tf * bf) * 5) & (acc >= 2)).astype(np.uint8)
    q_next, pop_qnext = _pack_128_u64(q_next_bits)

    # --- 3. Paragraph-Range ±2..±24 Semantic Signatures (128 bits, 16 symmetric lags!) ---
    cand_doc = [int(t) for t in rank[32:] if len(vocab[int(t)].strip()) >= 3][:128]
    doc_anchors = np.array(cand_doc, dtype=np.int64)
    doc_map = np.full(V, -1, dtype=np.int32)
    doc_map[doc_anchors] = np.arange(len(doc_anchors), dtype=np.int32)
    doc_tf = tf[doc_anchors]

    lags = (2, 3, 4, 6, 8, 12, 16, 24)
    n_lags_tot = len(lags) * 2
    cooc_doc = np.zeros((V, 128), dtype=np.int64)
    for d in lags:
        af = doc_map[train_ids[d:]]
        mf = af >= 0
        cooc_doc += np.bincount(train_ids[:-d][mf].astype(np.int64) * 128 + af[mf], minlength=V * 128).reshape(V, 128)
        ab = doc_map[train_ids[:-d]]
        mb = ab >= 0
        cooc_doc += np.bincount(train_ids[d:][mb].astype(np.int64) * 128 + ab[mb], minlength=V * 128).reshape(V, 128)

    # Pure-integer PMI lift > 1.40 across 16 symmetric lags: cooc * N * 5 > tf * doc_tf * 16 * 7
    doc_bits = ((cooc_doc * (N * 5) > (tf[:, None] * doc_tf[None, :]) * (n_lags_tot * 7)) & (cooc_doc >= 3)).astype(np.uint8)
    # Fallback lift > 1.15 for rarer content words with empty doc signature
    empty_doc = doc_bits.sum(axis=1) == 0
    if empty_doc.any():
        doc_bits[empty_doc] = (
            (cooc_doc[empty_doc] * (N * 20) > (tf[empty_doc, None] * doc_tf[None, :]) * (n_lags_tot * 23))
            & (cooc_doc[empty_doc] >= 2)
        ).astype(np.uint8)

    # Zero out sig_doc for top-32 glue & len<3 fragments so glue never pollutes semantic attention
    glue_set = set(int(x) for x in rank[:32])
    for t in range(V):
        if (t in glue_set) or (len(vocab[t].strip()) < 3):
            doc_bits[t] = 0
    sig_doc, pop_doc = _pack_128_u64(doc_bits)
    doc_u8 = np.packbits(doc_bits, axis=1)

    # 56 coarse semantic topic domains over non-glue whole words
    topic_tok = np.full(V, 56, dtype=np.uint8)
    content_idx = np.array(
        [t for t in range(V) if (t not in glue_set) and (len(vocab[t].strip()) >= 3) and tf[t] >= 2],
        dtype=np.int32,
    )
    if len(content_idx) >= 56:
        top_lbl = popcount_kmedoids_fast(doc_u8[content_idx], tf[content_idx], n_clusters=56, n_iters=6)
        topic_tok[content_idx] = top_lbl.astype(np.uint8)

    # --- 4. 256-Class Balanced Whole-Word Concept Tree (24 Singletons + 232 Balanced Clusters) ---
    joint_u8 = np.concatenate([pos_u8, doc_u8], axis=1)  # (V, 32) = 256 bits!
    singletons = rank[:n_singletons]
    is_sing = np.zeros(V, dtype=bool)
    is_sing[singletons] = True
    non_sing = np.where(~is_sing)[0]
    n_multi = 256 - n_singletons
    ns_lbl = popcount_kmedoids_fast(
        joint_u8[non_sing], tf[non_sing], n_clusters=n_multi, n_iters=6, max_size=max_cls_size
    )

    tok_to_cls = np.zeros(V, dtype=np.uint8)
    for ci, tid in enumerate(singletons):
        tok_to_cls[int(tid)] = ci
    tok_to_cls[non_sing] = (ns_lbl + n_singletons).astype(np.uint8)

    cls_off = np.zeros(257, dtype=np.uint16)
    cls_members = np.zeros(V, dtype=np.uint16)
    tok_to_loc = np.zeros(V, dtype=np.uint8)
    cur = 0
    for c in range(256):
        cls_off[c] = cur
        mem = np.where(tok_to_cls == c)[0]
        mem = mem[np.argsort(-tf[mem])]
        for m, tid in enumerate(mem):
            cls_members[cur + m] = int(tid)
            tok_to_loc[int(tid)] = m
        cur += len(mem)
    cls_off[256] = cur
    cls_sizes = (cls_off[1:].astype(np.int32) - cls_off[:-1].astype(np.int32))
    assert cls_sizes.max() <= 96

    # --- 5. Auto-discover structural parity delimiters & rare whole-word entity mask ---
    nl_id = next((i for i, s in enumerate(vocab) if s == "\n"), 0)
    nl_pos = np.where(train_ids == nl_id)[0]
    parity_cands = []
    for t in rank[:64]:
        tid = int(t)
        st = vocab[tid].strip()
        if tid == nl_id or len(st) != 1 or st.isalnum() or st in ".,;:?!-":
            continue
        if len(nl_pos) >= 20:
            even_lines, active_lines = 0, 0
            sample_n = min(len(nl_pos) - 1, 2000)
            for li in range(sample_n):
                seg = train_ids[nl_pos[li] + 1 : nl_pos[li + 1]]
                cnt = int((seg == tid).sum())
                if cnt > 0:
                    active_lines += 1
                    if (cnt & 1) == 0:
                        even_lines += 1
            if active_lines >= 15 and even_lines * 100 >= active_lines * 60:
                parity_cands.append((even_lines * 100 // active_lines, tid))
    parity_cands.sort(reverse=True)
    parity_toks = np.full(3, 65535, dtype=np.uint16)
    for i, (_, tid) in enumerate(parity_cands[:3]):
        parity_toks[i] = tid

    rare_thresh = max(10, int(0.0003 * N))
    rare_tok = np.zeros(V, dtype=np.uint8)
    for t in range(V):
        if 0 < tf[t] < rare_thresh and len(vocab[t].strip()) >= 3:
            rare_tok[t] = 1

    if verbose:
        sing_cov = float(tf[singletons].sum()) / float(N) * 100.0
        par_str = [repr(vocab[int(x)]) for x in parity_toks if x != 65535]
        print(
            f"  v16 Signatures & Concept Tree built in {time.time()-t0:.1f}s | Singletons({n_singletons})={sing_cov:.1f}% | "
            f"Multi({n_multi}): avg={cls_sizes[n_singletons:].mean():.1f}, max={cls_sizes[n_singletons:].max()} | "
            f"Avg active bits: syn={pop_syn.mean():.1f}/128, doc={pop_doc[pop_doc>0].mean():.1f}/128 ({int((pop_doc>0).sum()):,} words), "
            f"q_next={pop_qnext.mean():.1f}/128 | Parity={par_str}"
        )

    return (
        tok_to_cls, tok_to_loc, cls_off, cls_members, cls_sizes,
        pos_tok, topic_tok, parity_toks, rare_tok, np.uint16(nl_id),
        sig_syn, pop_syn, sig_doc, pop_doc, q_next, pop_qnext,
    )


# ======================================================================================
# 2. STAGE-1 & STAGE-2 CLAUSE TIERS (WITH ATTENTION-POOLED CONCEPT COMPOSITION!)
# ======================================================================================

def compute_v16_stage1_tiers(ids: np.ndarray, cls_tok: np.ndarray, pos_tok: np.ndarray,
                             toptop: np.ndarray, attn_cls: np.ndarray, scale_mult: int = 1):
    """15 Stage-1 tiers: v15's 14 whole-word/concept/topic tiers + Tier 15 (attn_cls, c1)."""
    N = len(ids)
    u = ids.astype(np.uint64)
    c = cls_tok[ids].astype(np.uint64)
    p = pos_tok[ids].astype(np.uint64)
    tp = toptop.astype(np.uint64)
    ac = attn_cls.astype(np.uint64)

    def shift(arr, k):
        out = np.zeros(N, dtype=np.uint64)
        out[k:] = arr[:-k]
        return out

    t1, t2, t3, t4 = shift(u, 1), shift(u, 2), shift(u, 3), shift(u, 4)
    c1, c2, c3 = shift(c, 1), shift(c, 2), shift(c, 3)
    p1, p2, p3 = shift(p, 1), shift(p, 2), shift(p, 3)

    v1 = np.ones(N, dtype=bool); v1[:1] = False
    v2 = np.ones(N, dtype=bool); v2[:2] = False
    v3 = np.ones(N, dtype=bool); v3[:3] = False
    v4 = np.ones(N, dtype=bool); v4[:4] = False
    vtp = v1 & (tp < 56)
    vac = v1 & (ac < 255)

    m = scale_mult
    return [
        ((np.uint64(1) << 56) | t1,                                     v1,  1,  8192),
        ((np.uint64(2) << 56) | (t2 << 13) | t1,                        v2,  3, 45000 * m),
        ((np.uint64(3) << 56) | (t3 << 26) | (t2 << 13) | t1,           v3,  3, 25000 * m),
        ((np.uint64(4) << 56) | (t3 << 13) | t1,                        v3,  4, 15000 * m),
        ((np.uint64(5) << 56) | (t4 << 13) | t1,                        v4,  5,  8000 * m),
        ((np.uint64(6) << 56) | c1,                                     v1,  1,   256),
        ((np.uint64(7) << 56) | (c2 << 8) | c1,                         v2,  3, 25000 * m),
        ((np.uint64(8) << 56) | (c3 << 16) | (c2 << 8) | c1,            v3,  4, 22000 * m),
        ((np.uint64(9) << 56) | (c3 << 8) | c1,                         v3,  5, 12000 * m),
        ((np.uint64(10) << 56) | (c2 << 13) | t1,                       v2,  4, 16000 * m),
        ((np.uint64(11) << 56) | (t2 << 8) | c1,                        v2,  4, 16000 * m),
        ((np.uint64(12) << 56) | (p3 << 10) | (p2 << 5) | p1,           v3,  4, 10000 * m),
        ((np.uint64(13) << 56) | (tp << 8) | c1,                        vtp, 4,  8000 * m),
        ((np.uint64(14) << 56) | (tp << 13) | t1,                       vtp, 4, 10000 * m),
        ((np.uint64(15) << 56) | (ac << 8) | c1,                        vac, 4, 14000 * m),
    ]


def compute_v16_stage2_base_tiers(ids: np.ndarray, cls_tok: np.ndarray, pos_tok: np.ndarray,
                                  toptop: np.ndarray, attn_cls: np.ndarray, scale_mult: int = 1):
    """10 Stage-2 base tiers: v15's 9 specialist tiers + Tier 10 (attn_cls) -> (base_key | c)."""
    N = len(ids)
    u = ids.astype(np.uint64)
    c = cls_tok[ids].astype(np.uint64)
    p = pos_tok[ids].astype(np.uint64)
    tp = toptop.astype(np.uint64)
    ac = attn_cls.astype(np.uint64)

    def shift(arr, k):
        out = np.zeros(N, dtype=np.uint64)
        out[k:] = arr[:-k]
        return out

    t1, t2, t3 = shift(u, 1), shift(u, 2), shift(u, 3)
    c1, c2 = shift(c, 1), shift(c, 2)
    p2 = shift(p, 2)

    v1 = np.ones(N, dtype=bool); v1[:1] = False
    v2 = np.ones(N, dtype=bool); v2[:2] = False
    v3 = np.ones(N, dtype=bool); v3[:3] = False
    vtp = v1 & (tp < 56)
    vac = v1 & (ac < 255)

    m = scale_mult
    return [
        ((np.uint64(1) << 56) | (t1 << 8),                              v1,  2, 110000 * m),
        ((np.uint64(2) << 56) | (t2 << 21) | (t1 << 8),                 v2,  2, 130000 * m),
        ((np.uint64(3) << 56) | (t3 << 34) | (t2 << 21) | (t1 << 8),    v3,  2,  65000 * m),
        ((np.uint64(4) << 56) | (t3 << 21) | (t1 << 8),                 v3,  3,  45000 * m),
        ((np.uint64(5) << 56) | (c1 << 8),                              v1,  2,  45000 * m),
        ((np.uint64(6) << 56) | (c2 << 16) | (c1 << 8),                 v2,  3,  55000 * m),
        ((np.uint64(7) << 56) | (p2 << 21) | (t1 << 8),                 v2,  3,  45000 * m),
        ((np.uint64(8) << 56) | (tp << 8),                              vtp, 2,  14336),
        ((np.uint64(9) << 56) | (tp << 16) | (c1 << 8),                 vtp, 3,  45000 * m),
        ((np.uint64(10) << 56) | (ac << 8),                             vac, 3,  32000 * m),
    ]


# ======================================================================================
# 3. NON-EXACT SEMANTIC RETRIEVAL BENCHMARK & INTERPRETABLE ATTENTION MAP PROSE
# ======================================================================================

def evaluate_semantic_retrieval_probe(
    val_ids: np.ndarray, tok_to_cls: np.ndarray,
    va_atoks: np.ndarray, va_acnts: np.ndarray,
    cls_scores_full: np.ndarray, wrd_scores_full: np.ndarray,
    cls_scores_noattn: np.ndarray, wrd_scores_noattn: np.ndarray,
    out_wrd_off: np.ndarray, tok_to_loc: np.ndarray, cls_sizes: np.ndarray,
):
    """
    Falsifiable Semantic Retrieval Test on held-out Val-100KB:
    Isolate every non-singleton target token y_t that appeared earlier in [t-256..t-2]
    WITHOUT ANY exact preceding-word match (ids[p-1] != ids[t-1] for all occurrences p of y_t),
    where exact 2-gram induction gets 0.0% recall by construction!
    Measures:
      - Recall@8 of Head 1 (Fuzzy Semantic Induction), Head 2 (Q_next x Q_doc), Head 3 (Rare Entity)
      - Direct exact NLL (bits/token) gain of Bitwise Popcount Attention Heads 1-3 vs ablated!
    """
    N = len(val_ids)
    probe_idx = []
    h0_hit = h1_hit = h2_hit = h3_hit = u123_hit = 0
    for t in range(2, N):
        y = int(val_ids[t])
        if tok_to_cls[y] < 24:
            continue
        t1 = int(val_ids[t - 1])
        lo = max(1, t - 256)
        found_earlier = False
        has_exact_prev = False
        for p in range(t - 2, lo - 1, -1):
            if int(val_ids[p]) == y:
                found_earlier = True
                if int(val_ids[p - 1]) == t1:
                    has_exact_prev = True
                    break
        if found_earlier and not has_exact_prev:
            probe_idx.append(t)
            at = va_atoks[t].reshape(N_HEADS, ATTN_K)
            ac = va_acnts[t]
            b0 = y in at[0, : ac[0]]
            b1 = y in at[1, : ac[1]]
            b2 = y in at[2, : ac[2]]
            b3 = y in at[3, : ac[3]]
            if b0: h0_hit += 1
            if b1: h1_hit += 1
            if b2: h2_hit += 1
            if b3: h3_hit += 1
            if b1 or b2 or b3: u123_hit += 1

    n_p = max(1, len(probe_idx))

    def subset_bits_per_tok(sc_c, sc_w):
        tot_nats = 0.0
        for t in probe_idx:
            y = int(val_ids[t])
            yc = int(tok_to_cls[y])
            ym = int(tok_to_loc[y])
            c_logits = torch.from_numpy(sc_c[t].astype(np.float32) / float(EXP_LUT_SCALE))
            tot_nats += float(F.cross_entropy(c_logits.unsqueeze(0), torch.tensor([yc])).item())
            if cls_sizes[yc] > 1:
                p0, p1 = int(out_wrd_off[t]), int(out_wrd_off[t + 1])
                w_logits = torch.from_numpy(sc_w[p0:p1].astype(np.float32) / float(EXP_LUT_SCALE))
                tot_nats += float(F.cross_entropy(w_logits.unsqueeze(0), torch.tensor([ym])).item())
        return (tot_nats / math.log(2.0)) / float(n_p)

    bpt_full = subset_bits_per_tok(cls_scores_full, wrd_scores_full)
    bpt_no123 = subset_bits_per_tok(cls_scores_noattn, wrd_scores_noattn)

    print("\n--- Zero-Exact-Match Semantic Retrieval Probe (Held-Out Val-100KB) ---")
    print(
        f"  Isolated {len(probe_idx):,} non-singleton words recurring within 256 toks with ZERO exact bigram match:"
    )
    print(
        f"    Exact-2gram Recall: 0.0% (by construction) | "
        f"Head-1 Fuzzy Induction R@8: {100.0*h1_hit/n_p:5.1f}% | "
        f"Head-2 Q_next x Q_doc R@8: {100.0*h2_hit/n_p:5.1f}% | "
        f"Head-3 Rare-Entity R@8: {100.0*h3_hit/n_p:5.1f}% | "
        f"Heads 1-3 Union R@8: {100.0*u123_hit/n_p:5.1f}%"
    )
    print(
        f"    Controlled Ablation on these {len(probe_idx):,} tokens -> "
        f"Full v16 (Heads 0-3): {bpt_full:.3f} bits/tok vs. Heads 1-3 Ablated: {bpt_no123:.3f} bits/tok "
        f"(Gain: {bpt_full - bpt_no123:+.3f} bits/tok!)"
    )


def generate_v16_prose_with_attn_map(
    lib, bpe: FastHeapBPE, vocab: list[str], prompt: str, length: int, top_k: int, seed: int,
    V: int, tok_to_cls, tok_to_loc, cls_off, cls_members, pos_tok, topic_tok,
    parity_toks, rare_tok, nl_id, sig_syn, pop_syn, sig_doc, pop_doc, q_next, pop_qnext,
    sorted_c1_keys, ht_keys, ht_vals, ht_mask,
    is_sparse: int, dense_ptrs, sparse_ptrs,
    bias_cls, w_attn_cls, W_gate_cls, attn_cls_cap,
    bias_wrd, w_attn_wrd, W_gate_wrd, attn_wrd_cap,
    show_attn_map: bool = False,
):
    prompt_ids = list(int(x) for x in bpe.encode(prompt))
    ids = list(prompt_ids)
    rng = np.random.default_rng(seed)
    c1_n = len(sorted_c1_keys)
    out_toks = np.zeros(8, dtype=np.uint16)
    out_probs = np.zeros(8, dtype=np.uint64)

    for step_i in range(length):
        arr = np.array(ids + [0], dtype=np.uint16)
        n = len(arr)
        t = n - 1
        smask = np.zeros(n, dtype=np.uint64)
        toptop = np.zeros(n, dtype=np.uint8)
        acls = np.zeros(n, dtype=np.uint8)
        atoks = np.zeros((n, N_HEADS * ATTN_K), dtype=np.uint16)
        awts = np.zeros((n, N_HEADS * ATTN_K), dtype=np.uint8)
        acnts = np.zeros((n, N_HEADS), dtype=np.uint8)

        lib.extract_v16_attention_sequence(
            n,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            tok_to_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            topic_tok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            parity_toks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            rare_tok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            nl_id,
            sig_syn.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            pop_syn.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            sig_doc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            pop_doc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            q_next.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            pop_qnext.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ATTN_LUT_NP.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ATTN_LUT_LEN,
            smask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            toptop.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            acls.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            atoks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            awts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            acnts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )

        if show_attn_map and step_i == 0:
            at_m = atoks[t].reshape(N_HEADS, ATTN_K)
            aw_m = awts[t].reshape(N_HEADS, ATTN_K)
            ac_m = acnts[t]
            h_names = ["H0(ExactInd)", "H1(FuzzyInd)", "H2(Qnext*Qdoc)", "H3(RareEnt)"]
            parts = []
            for h in range(N_HEADS):
                items = [f"{vocab[int(at_m[h,i])].strip()!r}:{int(aw_m[h,i])*100//256}%" for i in range(min(4, int(ac_m[h])))]
                if items:
                    parts.append(f"{h_names[h]}=[{', '.join(items)}]")
            print(f"    AttnMap@prompt: {' | '.join(parts)}")

        t1 = int(arr[t - 1]) if t >= 1 else 0
        t2 = int(arr[t - 2]) if t >= 2 else 0
        t3 = int(arr[t - 3]) if t >= 3 else 0
        t4 = int(arr[t - 4]) if t >= 4 else 0
        c1 = int(tok_to_cls[t1]); c2 = int(tok_to_cls[t2]); c3 = int(tok_to_cls[t3])
        p1 = int(pos_tok[t1]); p2 = int(pos_tok[t2]); p3 = int(pos_tok[t3])
        tp = int(toptop[t])
        ac_v = int(acls[t])

        cand_c1 = []
        if t >= 1:
            cand_c1.append((1 << 56) | t1)
            cand_c1.append((6 << 56) | c1)
        if t >= 2:
            cand_c1.append((2 << 56) | (t2 << 13) | t1)
            cand_c1.append((7 << 56) | (c2 << 8) | c1)
            cand_c1.append((10 << 56) | (c2 << 13) | t1)
            cand_c1.append((11 << 56) | (t2 << 8) | c1)
        if t >= 3:
            cand_c1.append((3 << 56) | (t3 << 26) | (t2 << 13) | t1)
            cand_c1.append((4 << 56) | (t3 << 13) | t1)
            cand_c1.append((8 << 56) | (c3 << 16) | (c2 << 8) | c1)
            cand_c1.append((9 << 56) | (c3 << 8) | c1)
            cand_c1.append((12 << 56) | (p3 << 10) | (p2 << 5) | p1)
        if t >= 4:
            cand_c1.append((5 << 56) | (t4 << 13) | t1)
        if t >= 1 and tp < 56:
            cand_c1.append((13 << 56) | (tp << 8) | c1)
            cand_c1.append((14 << 56) | (tp << 13) | t1)
        if t >= 1 and ac_v < 255:
            cand_c1.append((15 << 56) | (ac_v << 8) | c1)

        c1_arr = np.array(cand_c1, dtype=np.uint64)
        pos = np.searchsorted(sorted_c1_keys, c1_arr)
        pos_c = np.minimum(pos, c1_n - 1)
        hit = sorted_c1_keys[pos_c] == c1_arr
        act_c1 = pos_c[hit].astype(np.uint32)

        bkeys = []
        if t >= 1:
            bkeys.append((1 << 56) | (t1 << 8))
            bkeys.append((5 << 56) | (c1 << 8))
        if t >= 2:
            bkeys.append((2 << 56) | (t2 << 21) | (t1 << 8))
            bkeys.append((6 << 56) | (c2 << 16) | (c1 << 8))
            bkeys.append((7 << 56) | (p2 << 21) | (t1 << 8))
        if t >= 3:
            bkeys.append((3 << 56) | (t3 << 34) | (t2 << 21) | (t1 << 8))
            bkeys.append((4 << 56) | (t3 << 21) | (t1 << 8))
        if t >= 1 and tp < 56:
            bkeys.append((8 << 56) | (tp << 8))
            bkeys.append((9 << 56) | (tp << 16) | (c1 << 8))
        if t >= 1 and ac_v < 255:
            bkeys.append((10 << 56) | (ac_v << 8))
        bkeys_arr = np.array(bkeys, dtype=np.uint64)

        recent = np.array([x for x in ids[-14:] if tok_to_cls[x] >= 24], dtype=np.uint16)
        rec_ptr = recent.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)) if len(recent) > 0 else ctypes.POINTER(ctypes.c_uint16)()
        at_row = np.ascontiguousarray(atoks[t])
        aw_row = np.ascontiguousarray(awts[t])
        ac_row = np.ascontiguousarray(acnts[t])

        lib.decode_next_v16_causal_int8(
            V, 256, is_sparse, c1,
            tok_to_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            tok_to_loc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            cls_off.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            cls_members.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            act_c1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), len(act_c1),
            bkeys_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), len(bkeys_arr),
            ht_keys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ht_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.c_uint64(int(ht_mask)),
            ctypes.c_uint64(int(smask[t])),
            at_row.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            aw_row.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ac_row.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            rec_ptr, len(recent), (int(w_attn_wrd.sum()) + 96) if top_k > 1 else 0,
            EXP_LUT_NP.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), EXP_LUT_LEN,
            *dense_ptrs, *sparse_ptrs,
            bias_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            w_attn_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            W_gate_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            attn_cls_cap.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            bias_wrd.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            w_attn_wrd.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            W_gate_wrd.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            attn_wrd_cap.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_toks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            out_probs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )

        # Pure-integer cycle breaker on generated text (eval untouched)
        gen_hist = ids[len(prompt_ids):] if len(ids) > len(prompt_ids) else []
        prev1 = ids[-1]
        prev2 = ids[-2] if len(ids) >= 2 else -1
        recent_bi, recent_tri = set(), set()
        if len(gen_hist) >= 2:
            tail = ids[-36:]
            for k in range(len(tail) - 1): recent_bi.add((tail[k], tail[k + 1]))
            for k in range(len(tail) - 2): recent_tri.add((tail[k], tail[k + 1], tail[k + 2]))

        cand_toks, cand_ps = [], []
        for j in range(8):
            tk = int(out_toks[j]); pj = int(out_probs[j])
            if pj <= 0: continue
            if prev2 >= 0 and (prev2, prev1, tk) in recent_tri: continue
            if tk == prev1 and tok_to_cls[tk] < 24: continue
            if (prev1, tk) in recent_bi and tok_to_cls[tk] >= 24: pj = max(1, pj // 8)
            cand_toks.append(tk); cand_ps.append(pj)

        if not cand_toks:
            nxt = int(out_toks[0])
        elif top_k <= 1 or len(cand_toks) == 1:
            nxt = cand_toks[0]
        else:
            k_use = min(top_k, len(cand_toks))
            tot = sum(cand_ps[:k_use])
            r = int(rng.integers(0, tot))
            acc = 0; nxt = cand_toks[0]
            for j in range(k_use):
                acc += cand_ps[j]
                if r < acc:
                    nxt = cand_toks[j]; break
        ids.append(nxt)

    return bpe.decode(ids)


# ======================================================================================
# 4. MAIN EXPERIMENT DRIVER (WIKITEXT-2 10.9 MB & WIKITEXT-103 50.0 MB)
# ======================================================================================

def run_v16_experiment(scale: str = "wt2", epochs: int = 4, budgets_mb: list[float] | None = None,
                       save_ckpt: str | None = None, load_ckpt: str | None = None,
                       prep_cache: str | None = None, prep_only: bool = False):
    lib = load_v16_kernel()
    b2 = get_wikitext2_bpe8192()
    V = b2["V"]
    vocab = b2["vocab"]
    val_ids = b2["val_100k_ids"]
    val_bytes = b2["val_100k_bytes"]

    bpe = FastHeapBPE(V)
    bpe.vocab = b2["vocab"]; bpe.merges = b2["merges"]
    bpe.char_to_id = b2["char_to_id"]
    bpe.merge_rank = {p: i for i, p in enumerate(bpe.merges)}

    if scale == "wt2":
        scale_label = "WikiText-2 10.9 MB"
        train_ids = b2["train_full_ids"]
        train_bytes = b2["train_full_bytes"]
        scale_mult = 1
        if budgets_mb is None:
            budgets_mb = [4.0, 8.0]
    elif scale == "wt103_50m":
        b103 = get_wikitext103_50m_bpe8192()
        scale_label = "WikiText-103 50.0 MB"
        train_ids = b103["train_50m_ids"]
        train_bytes = b103["train_50m_bytes"]
        scale_mult = 2
        if budgets_mb is None:
            budgets_mb = [4.0, 8.0, 16.0]
    else:
        raise ValueError(f"Unknown scale: {scale}")

    N_tr = len(train_ids)
    N_va = len(val_ids)
    C_cls = 256
    n_S = 64

    print("=" * 106)
    print(f"TSETLIN-LM v16 [4-HEAD BITWISE POPCNT SPARSE ATTENTION + CONCEPT BOTTLENECK] | BPE-{V} | {scale_label}")
    print(f"Train: {N_tr:,} toks ({train_bytes:,} B, {train_bytes/N_tr:.2f} B/tok) | Val-100KB: {N_va:,} toks ({val_bytes:,} B)")
    print("=" * 106)
    t_start = time.time()

    # Strict bit-exact fixed metadata overhead (INCLUDING ALL 412 KB of binary Q/K signatures & gates!)
    vocab_bytes = sum(len(s.encode("utf-8")) + 1 for s in vocab) + len(bpe.merges) * 4
    base_meta_bytes = vocab_bytes + V * 6 + 257 * 2 + 256 * 2 + V * 2
    attn_sig_bytes = V * 16 * 3 + V * 3 + 2 * 256 * N_HEADS * 2  # sig_syn + sig_doc + q_next + pop + W_gate
    overhead_kb = (base_meta_bytes + attn_sig_bytes) / 1024.0

    if prep_cache and os.path.exists(prep_cache) and not prep_only:
        t_ld = time.time()
        pc = np.load(prep_cache)
        tok_to_cls = pc["tok_to_cls"]; tok_to_loc = pc["tok_to_loc"]
        cls_off = pc["cls_off"]; cls_members = pc["cls_members"]; cls_sizes = pc["cls_sizes"]
        pos_tok = pc["pos_tok"]; topic_tok = pc["topic_tok"]
        parity_toks = pc["parity_toks"]; rare_tok = pc["rare_tok"]; nl_id = np.uint16(int(pc["nl_id"].item()))
        sig_syn = pc["sig_syn"]; pop_syn = pc["pop_syn"]
        sig_doc = pc["sig_doc"]; pop_doc = pc["pop_doc"]
        q_next = pc["q_next"]; pop_qnext = pc["pop_qnext"]
        tr_smask = pc["tr_smask"]; tr_toptop = pc["tr_toptop"]; tr_acls = pc["tr_acls"]
        tr_atoks = pc["tr_atoks"]; tr_awts = pc["tr_awts"]; tr_acnts = pc["tr_acnts"]
        va_smask = pc["va_smask"]; va_toptop = pc["va_toptop"]; va_acls = pc["va_acls"]
        va_atoks = pc["va_atoks"]; va_awts = pc["va_awts"]; va_acnts = pc["va_acnts"]
        print(
            f"  Loaded v16 prep cache {prep_cache} in {time.time()-t_ld:.1f}s | Avg candidates/tok (Val): "
            f"H0={va_acnts[1:,0].mean():.2f}, H1={va_acnts[1:,1].mean():.2f}, "
            f"H2={va_acnts[1:,2].mean():.2f}, H3={va_acnts[1:,3].mean():.2f}"
        )
    else:
        (
            tok_to_cls, tok_to_loc, cls_off, cls_members, cls_sizes,
            pos_tok, topic_tok, parity_toks, rare_tok, nl_id,
            sig_syn, pop_syn, sig_doc, pop_doc, q_next, pop_qnext,
        ) = build_v16_signatures_and_concepts(train_ids, V, vocab, verbose=True)

        def run_extract(ids_arr):
            n = len(ids_arr)
            smask = np.zeros(n, dtype=np.uint64)
            toptop = np.zeros(n, dtype=np.uint8)
            acls = np.zeros(n, dtype=np.uint8)
            atoks = np.zeros((n, N_HEADS * ATTN_K), dtype=np.uint16)
            awts = np.zeros((n, N_HEADS * ATTN_K), dtype=np.uint8)
            acnts = np.zeros((n, N_HEADS), dtype=np.uint8)
            lib.extract_v16_attention_sequence(
                n,
                ids_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                tok_to_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                topic_tok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                parity_toks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                rare_tok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                nl_id,
                sig_syn.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                pop_syn.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                sig_doc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                pop_doc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                q_next.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                pop_qnext.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ATTN_LUT_NP.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ATTN_LUT_LEN,
                smask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                toptop.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                acls.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                atoks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                awts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                acnts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            return smask, toptop, acls, atoks, awts, acnts

        t_ext = time.time()
        tr_smask, tr_toptop, tr_acls, tr_atoks, tr_awts, tr_acnts = run_extract(train_ids)
        va_smask, va_toptop, va_acls, va_atoks, va_awts, va_acnts = run_extract(val_ids)
        t_att = time.time() - t_ext
        print(
            f"  4-Head POPCNT Attention extracted in {t_att:.1f}s | Avg candidates/tok (Val): "
            f"H0={va_acnts[1:,0].mean():.2f}, H1={va_acnts[1:,1].mean():.2f}, "
            f"H2={va_acnts[1:,2].mean():.2f}, H3={va_acnts[1:,3].mean():.2f}"
        )
        if prep_cache:
            np.savez(
                prep_cache,
                tok_to_cls=tok_to_cls, tok_to_loc=tok_to_loc,
                cls_off=cls_off, cls_members=cls_members, cls_sizes=cls_sizes,
                pos_tok=pos_tok, topic_tok=topic_tok, parity_toks=parity_toks,
                rare_tok=rare_tok, nl_id=np.array([int(nl_id)], dtype=np.uint16),
                sig_syn=sig_syn, pop_syn=pop_syn, sig_doc=sig_doc, pop_doc=pop_doc,
                q_next=q_next, pop_qnext=pop_qnext,
                tr_smask=tr_smask, tr_toptop=tr_toptop, tr_acls=tr_acls,
                tr_atoks=tr_atoks, tr_awts=tr_awts, tr_acnts=tr_acnts,
                va_smask=va_smask, va_toptop=va_toptop, va_acls=va_acls,
                va_atoks=va_atoks, va_awts=va_awts, va_acnts=va_acnts,
            )
            print(f"  Saved v16 prep cache to {prep_cache} in {time.time()-t_start:.1f}s total")
        if prep_only:
            return

    t_cl = time.time()
    tr_c1_tiers = compute_v16_stage1_tiers(train_ids, tok_to_cls, pos_tok, tr_toptop, tr_acls, scale_mult)
    va_c1_tiers = compute_v16_stage1_tiers(val_ids, tok_to_cls, pos_tok, va_toptop, va_acls, scale_mult)
    sorted_c1_keys, cls_hits, n_C_cls, tr_cls_cids, tr_cls_ccnt, va_cls_cids, va_cls_ccnt = (
        build_stage1_tables(tr_c1_tiers, va_c1_tiers)
    )
    del tr_c1_tiers, va_c1_tiers

    tr_y_cls = tok_to_cls[train_ids]
    va_y_cls = tok_to_cls[val_ids]
    tr_w2_tiers = compute_v16_stage2_base_tiers(train_ids, tok_to_cls, pos_tok, tr_toptop, tr_acls, scale_mult)
    va_w2_tiers = compute_v16_stage2_base_tiers(val_ids, tok_to_cls, pos_tok, va_toptop, va_acls, scale_mult)
    (
        sorted_w2_keys, wrd_hits, wrd_cls, wrd_row_off, n_C_wrd,
        tr_wrd_cids, tr_wrd_ccnt, va_wrd_cids, va_wrd_ccnt, va_wrd_bkeys, va_wrd_bcnt,
    ) = build_stage2_tables(tr_w2_tiers, va_w2_tiers, tr_y_cls, va_y_cls, cls_sizes)
    del tr_w2_tiers, va_w2_tiers

    K_cls_max = tr_cls_cids.shape[1]
    K_wrd_max = tr_wrd_cids.shape[1]
    total_wrd_cells = int(wrd_row_off[-1])
    ht_full_keys, ht_full_vals, ht_full_mask = build_ht(lib, sorted_w2_keys)

    print(
        f"  Clauses built in {time.time()-t_cl:.1f}s | Stage-1: {n_C_cls:,} (avg {tr_cls_ccnt[1:].mean():.1f}/tok) | "
        f"Stage-2: {n_C_wrd:,} ({total_wrd_cells:,} cells, width {total_wrd_cells/n_C_wrd:.1f}) | "
        f"Overhead: {overhead_kb:.1f} KB (incl. {attn_sig_bytes/1024:.1f} KB POPCNT sigs+gates)"
    )

    # Dense pure-integer training tables
    W_cls = np.zeros((n_C_cls, C_cls), dtype=np.int16)
    W_cls_st = np.zeros((n_S, C_cls), dtype=np.int16)
    bias_cls = np.zeros(C_cls, dtype=np.int32)
    w_attn_cls = np.array([128, 64, 64, 48], dtype=np.int32)
    W_gate_cls = np.zeros((C_cls, N_HEADS), dtype=np.int16)
    attn_cls_cap = np.array([448, 320, 288, 256], dtype=np.int32)

    W_wrd = np.zeros(total_wrd_cells, dtype=np.int16)
    W_wrd_st = np.zeros((n_S, V), dtype=np.int16)
    bias_wrd = np.zeros(V, dtype=np.int32)
    w_attn_wrd = np.array([192, 96, 96, 96], dtype=np.int32)
    W_gate_wrd = np.zeros((C_cls, N_HEADS), dtype=np.int16)
    attn_wrd_cap = np.array([512, 420, 384, 384], dtype=np.int32)

    out_cls_scores = np.zeros((N_va, C_cls), dtype=np.int32)
    out_wrd_off = np.zeros(N_va + 1, dtype=np.uint32)
    np.cumsum(cls_sizes[va_y_cls].astype(np.uint32), out=out_wrd_off[1:])
    out_wrd_scores = np.zeros(int(out_wrd_off[-1]), dtype=np.int32)
    out_top1 = ctypes.c_int32(0)
    out_top3 = ctypes.c_int32(0)
    out_ns = ctypes.c_uint64(0)

    null_u32 = ctypes.POINTER(ctypes.c_uint32)()
    null_u8 = ctypes.POINTER(ctypes.c_uint8)()
    null_i8 = ctypes.POINTER(ctypes.c_int8)()
    null_u64 = ctypes.POINTER(ctypes.c_uint64)()

    def eval_dense_int8(cap_cls_override=None, cap_wrd_override=None):
        Wc_i8 = np.empty_like(W_cls, dtype=np.int8)
        Wcs_i8 = np.empty_like(W_cls_st, dtype=np.int8)
        Ww_i8 = np.empty_like(W_wrd, dtype=np.int8)
        Wws_i8 = np.empty_like(W_wrd_st, dtype=np.int8)
        lib.quantize_i16_to_i8(W_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), Wc_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), ctypes.c_uint64(W_cls.size))
        lib.quantize_i16_to_i8(W_cls_st.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), Wcs_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), ctypes.c_uint64(W_cls_st.size))
        lib.quantize_i16_to_i8(W_wrd.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), Ww_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), ctypes.c_uint64(W_wrd.size))
        lib.quantize_i16_to_i8(W_wrd_st.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), Wws_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), ctypes.c_uint64(W_wrd_st.size))

        ccap = cap_cls_override if cap_cls_override is not None else attn_cls_cap
        wcap = cap_wrd_override if cap_wrd_override is not None else attn_wrd_cap
        lib.eval_v16_int8(
            N_va, V, C_cls, K_cls_max, K_wrd_max, 0,
            val_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            tok_to_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            tok_to_loc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            cls_off.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            cls_members.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            topic_tok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            rare_tok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            sig_syn.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            pop_syn.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            sig_doc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            pop_doc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            q_next.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            pop_qnext.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            va_cls_cids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            va_cls_ccnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            va_wrd_cids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            va_wrd_ccnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            va_wrd_bkeys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            va_wrd_bcnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ht_full_keys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ht_full_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.c_uint64(int(ht_full_mask)),
            va_smask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            EXP_LUT_NP.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), EXP_LUT_LEN,
            ATTN_LUT_NP.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ATTN_LUT_LEN,
            Wc_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            Wcs_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            Ww_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            wrd_row_off.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            Wws_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            null_u32, null_u8, null_i8, null_u32, null_u8, null_i8,
            null_u32, null_u8, null_i8, null_u32, null_u8, null_i8,
            bias_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            w_attn_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            W_gate_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            ccap.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            bias_wrd.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            w_attn_wrd.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            W_gate_wrd.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            wcap.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_cls_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_wrd_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_wrd_off.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.byref(out_top1), ctypes.byref(out_top3), ctypes.byref(out_ns),
        )
        m = compute_exact_chain_rule_bpb(
            out_cls_scores, out_wrd_scores, out_wrd_off, val_ids, tok_to_cls, tok_to_loc, cls_sizes, val_bytes
        )
        t1 = float(out_top1.value) / float(N_va - 1) * 100.0
        t3 = float(out_top3.value) / float(N_va - 1) * 100.0
        us = float(out_ns.value) / 1000.0 / float(N_va - 1)
        nnz_tot = int((Wc_i8 != 0).sum()) + int((Wcs_i8 != 0).sum()) + int((Ww_i8 != 0).sum()) + int((Wws_i8 != 0).sum())
        act_tot = int((Wc_i8 != 0).any(axis=1).sum()) + n_C_wrd
        full_kb = overhead_kb + (nnz_tot * 2 + act_tot * 4) / 1024.0
        return m, t1, t3, us, full_kb, (Wc_i8, Wcs_i8, Ww_i8, Wws_i8)

    step_c_sched = (10, 5, 2, 1)
    step_w_sched = (12, 6, 3, 1)
    l1_sched = (2, 1, 0, 0)
    w_clamp = 508

    base_idx = np.arange(1, N_tr, dtype=np.uint32)
    rng_np = np.random.default_rng(42)

    if load_ckpt and os.path.exists(load_ckpt):
        ck = np.load(load_ckpt)
        W_cls[:] = ck["W_cls"]; W_cls_st[:] = ck["W_cls_st"]
        bias_cls[:] = ck["bias_cls"]; w_attn_cls[:] = ck["w_attn_cls"]; W_gate_cls[:] = ck["W_gate_cls"]
        W_wrd[:] = ck["W_wrd"]; W_wrd_st[:] = ck["W_wrd_st"]
        bias_wrd[:] = ck["bias_wrd"]; w_attn_wrd[:] = ck["w_attn_wrd"]; W_gate_wrd[:] = ck["W_gate_wrd"]
        (bpb96, bpb_cal, bpb_c, bpb_w, tc, tw, c_t1), t1, t3, us, full_kb, dense_i8_pack = eval_dense_int8()
        print(
            f"  Loaded ckpt {load_ckpt} | "
            f"BPB: {bpb_cal:.3f} (nat96={bpb96:.3f}, tau={tc}/{tw}) [Cls={bpb_c:.3f} + Wrd={bpb_w:.3f}] | "
            f"Causal T1: {t1:5.2f}% T3: {t3:5.2f}% (ClsT1={c_t1:4.1f}%) | "
            f"LiveAttn+Dec: {us:5.2f} us/tok ({1e6/us:,.0f} tok/s) | Full={full_kb/1024:.2f}MB"
        )
    else:
        for ep in range(1, epochs + 1):
            t_ep = time.time()
            perm = rng_np.permutation(base_idx)
            sc_step = step_c_sched[min(ep - 1, len(step_c_sched) - 1)]
            sw_step = step_w_sched[min(ep - 1, len(step_w_sched) - 1)]
            st_step = max(1, sc_step // 2)
            at_step = max(2, sc_step)

            lib.train_epoch_v16_dense(
                len(perm), V, C_cls, n_S, K_cls_max, K_wrd_max,
                perm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                train_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                tok_to_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                tok_to_loc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                cls_off.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                tr_cls_cids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                tr_cls_ccnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                tr_wrd_cids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                tr_wrd_ccnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                wrd_row_off.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                tr_smask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                tr_atoks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                tr_awts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                tr_acnts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                EXP_LUT_NP.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), EXP_LUT_LEN,
                W_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                W_cls_st.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                bias_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                w_attn_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                W_gate_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                attn_cls_cap.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                W_wrd.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                W_wrd_st.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                bias_wrd.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                w_attn_wrd.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                W_gate_wrd.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                attn_wrd_cap.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                sc_step, sw_step, st_step, at_step, w_clamp,
                ctypes.c_uint64(2026 * ep + 42),
            )
            l1 = l1_sched[min(ep - 1, len(l1_sched) - 1)]
            if l1 > 0:
                lib.apply_l1_shrink_i16(W_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), ctypes.c_uint64(W_cls.size), l1)
                lib.apply_l1_shrink_i16(W_wrd.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), ctypes.c_uint64(W_wrd.size), l1)

            (bpb96, bpb_cal, bpb_c, bpb_w, tc, tw, c_t1), t1, t3, us, full_kb, dense_i8_pack = eval_dense_int8()
            print(
                f"  Epoch {ep}/{epochs} (step={sc_step}/{sw_step}, l1={l1}) | "
                f"BPB: {bpb_cal:.3f} (nat96={bpb96:.3f}, tau={tc}/{tw}) [Cls={bpb_c:.3f} + Wrd={bpb_w:.3f}] | "
                f"Causal T1: {t1:5.2f}% T3: {t3:5.2f}% (ClsT1={c_t1:4.1f}%) | "
                f"LiveAttn+Dec: {us:5.2f} us/tok ({1e6/us:,.0f} tok/s) | Full={full_kb/1024:.2f}MB | {time.time()-t_ep:.1f}s"
            )
            print(f"    w_attn_cls={w_attn_cls.tolist()} | w_attn_wrd={w_attn_wrd.tolist()}")

        if save_ckpt:
            np.savez(
                save_ckpt, W_cls=W_cls, W_cls_st=W_cls_st, bias_cls=bias_cls,
                w_attn_cls=w_attn_cls, W_gate_cls=W_gate_cls,
                W_wrd=W_wrd, W_wrd_st=W_wrd_st, bias_wrd=bias_wrd,
                w_attn_wrd=w_attn_wrd, W_gate_wrd=W_gate_wrd,
            )
            print(f"  Saved trained weights to {save_ckpt}")

    # Run falsifiable Semantic Retrieval Probe on Full int8 (Full Heads 0-3 vs Heads 1-3 Ablated!)
    sc_c_full = out_cls_scores.copy()
    sc_w_full = out_wrd_scores.copy()
    ablate_c = np.array([attn_cls_cap[0], 0, 0, 0], dtype=np.int32)
    ablate_w = np.array([attn_wrd_cap[0], 0, 0, 0], dtype=np.int32)
    (b96_ab, bcal_ab, _, _, _, _, _), t1_ab, t3_ab, _, _, _ = eval_dense_int8(ablate_c, ablate_w)
    print(f"  [Ablation: Zeroing Heads 1-3 on Full int8] Val-100KB BPB: {bcal_ab:.3f} (nat96={b96_ab:.3f}) | T1: {t1_ab:5.2f}% T3: {t3_ab:5.2f}%")
    evaluate_semantic_retrieval_probe(
        val_ids, tok_to_cls, va_atoks, va_acnts,
        sc_c_full, sc_w_full, out_cls_scores, out_wrd_scores,
        out_wrd_off, tok_to_loc, cls_sizes,
    )

    # Prune to target budgets (billing ALL 412 KB of binary signatures & gates!) + cool recalib
    saved_4mb_sparse = None
    if budgets_mb:
        t_pool = time.time()
        pool = prepare_prune_pool(
            W_cls, W_cls_st, cls_hits, W_wrd, wrd_row_off, wrd_hits, W_wrd_st,
            tok_to_cls, tok_to_loc, cls_members, max(budgets_mb) * 1024.0, overhead_kb,
        )
        print(f"\n  Prepared unified prune pool in {time.time() - t_pool:.1f}s (max budget {max(budgets_mb):.1f} MB)")

    for b_mb in budgets_mb:
        budget_kb = b_mb * 1024.0
        t_pr = time.time()
        pr = prune_from_pool(pool, budget_kb, overhead_kb)
        act_w_mask = (pr["w_rp"][1:] - pr["w_rp"][:-1]) > 0
        act_w_ids = np.where(act_w_mask)[0].astype(np.uint32)
        ht_sp_keys, ht_sp_vals, ht_sp_mask = build_ht(lib, sorted_w2_keys[act_w_ids], act_w_ids)

        bc_sp = bias_cls.copy(); bw_sp = bias_wrd.copy()
        wac_sp = w_attn_cls.copy(); waw_sp = w_attn_wrd.copy()
        wgc_sp = W_gate_cls.copy(); wgw_sp = W_gate_wrd.copy()

        def eval_sp():
            c_vi8 = np.empty(len(pr["c_val"]), dtype=np.int8)
            cs_vi8 = np.empty(len(pr["cs_val"]), dtype=np.int8)
            w_vi8 = np.empty(len(pr["w_val"]), dtype=np.int8)
            ws_vi8 = np.empty(len(pr["ws_val"]), dtype=np.int8)
            lib.quantize_i16_to_i8(pr["c_val"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), c_vi8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), ctypes.c_uint64(len(c_vi8)))
            lib.quantize_i16_to_i8(pr["cs_val"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), cs_vi8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), ctypes.c_uint64(len(cs_vi8)))
            lib.quantize_i16_to_i8(pr["w_val"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), w_vi8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), ctypes.c_uint64(len(w_vi8)))
            lib.quantize_i16_to_i8(pr["ws_val"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), ws_vi8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), ctypes.c_uint64(len(ws_vi8)))

            lib.eval_v16_int8(
                N_va, V, C_cls, K_cls_max, K_wrd_max, 1,
                val_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                tok_to_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                tok_to_loc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                cls_off.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                cls_members.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                topic_tok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                rare_tok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                sig_syn.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                pop_syn.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                sig_doc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                pop_doc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                q_next.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                pop_qnext.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                va_cls_cids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                va_cls_ccnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                va_wrd_cids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                va_wrd_ccnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                va_wrd_bkeys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                va_wrd_bcnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ht_sp_keys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ht_sp_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                ctypes.c_uint64(int(ht_sp_mask)),
                va_smask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                EXP_LUT_NP.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), EXP_LUT_LEN,
                ATTN_LUT_NP.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ATTN_LUT_LEN,
                null_i8, null_i8, null_i8, null_u64, null_i8,
                pr["c_rp"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                pr["c_ci"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                c_vi8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                pr["cs_rp"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                pr["cs_ci"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                cs_vi8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                pr["w_rp"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                pr["w_ci"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                w_vi8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                pr["ws_rp"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                pr["ws_ci"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ws_vi8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                bc_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                wac_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                wgc_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                attn_cls_cap.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                bw_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                waw_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                wgw_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                attn_wrd_cap.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_cls_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_wrd_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_wrd_off.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                ctypes.byref(out_top1), ctypes.byref(out_top3), ctypes.byref(out_ns),
            )
            m = compute_exact_chain_rule_bpb(
                out_cls_scores, out_wrd_scores, out_wrd_off, val_ids, tok_to_cls, tok_to_loc, cls_sizes, val_bytes
            )
            t1 = float(out_top1.value) / float(N_va - 1) * 100.0
            t3 = float(out_top3.value) / float(N_va - 1) * 100.0
            us = float(out_ns.value) / 1000.0 / float(N_va - 1)
            return m, t1, t3, us, (c_vi8, cs_vi8, w_vi8, ws_vi8)

        (b96_0, bcal_0, bc_0, bw_0, tc0, tw0, ct1_0), t1_0, t3_0, us_0, _ = eval_sp()
        print(
            f"  Pruned {b_mb:.1f} MB ({pr['exact_kb']:7.1f} KB exact incl. 412KB sigs | C1={pr['act_c1']:,}/{pr['nnz_c1']:,}w, "
            f"C2={pr['act_c2']:,}/{pr['nnz_c2']:,}w, St={pr['nnz_cs']+pr['nnz_ws']:,}w):"
        )
        print(
            f"    Pre-Recalib  | BPB: {bcal_0:.3f} (nat96={b96_0:.3f}, tau={tc0}/{tw0}) [Cls={bc_0:.3f} + Wrd={bw_0:.3f}] | "
            f"T1: {t1_0:5.2f}% T3: {t3_0:5.2f}% | LiveAttn+Dec: {us_0:5.2f} us/tok"
        )

        perm_r = rng_np.permutation(base_idx)
        if len(perm_r) > 3_000_000:
            perm_r = perm_r[:3_000_000]
        lib.recalib_epoch_v16_sparse(
            len(perm_r), C_cls, K_cls_max, K_wrd_max,
            perm_r.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            train_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            tok_to_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            tok_to_loc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            cls_off.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            tr_cls_cids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            tr_cls_ccnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            tr_wrd_cids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            tr_wrd_ccnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            tr_smask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            tr_atoks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            tr_awts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            tr_acnts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            EXP_LUT_NP.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), EXP_LUT_LEN,
            pr["c_rp"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            pr["c_ci"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pr["c_val"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            pr["cs_rp"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            pr["cs_ci"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pr["cs_val"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            bc_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            wac_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            wgc_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            attn_cls_cap.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            pr["w_rp"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            pr["w_ci"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pr["w_val"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            pr["ws_rp"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            pr["ws_ci"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pr["ws_val"].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            bw_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            waw_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            wgw_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            attn_wrd_cap.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            2, 2, 1, 2, w_clamp, ctypes.c_uint64(88881 + int(budget_kb)),
        )
        (b96_1, bcal_1, bc_1, bw_1, tc1, tw1, ct1_1), t1_1, t3_1, us_1, sp_vi8 = eval_sp()
        print(
            f"    Post-Recalib | BPB: {bcal_1:.3f} (nat96={b96_1:.3f}, tau={tc1}/{tw1}) [Cls={bc_1:.3f} + Wrd={bw_1:.3f}] | "
            f"T1: {t1_1:5.2f}% T3: {t3_1:5.2f}% (ClsT1={ct1_1:4.1f}%) | "
            f"LiveAttn+Dec: {us_1:5.2f} us/tok ({1e6/us_1:,.0f} tok/s) | {time.time()-t_pr:.1f}s"
        )
        if abs(b_mb - 4.0) < 0.01:
            saved_4mb_sparse = (pr, sp_vi8, ht_sp_keys, ht_sp_vals, ht_sp_mask, bc_sp, wac_sp, wgc_sp, bw_sp, waw_sp, wgw_sp)

    # --- Multi-Sentence Wikipedia Continuations & Interpretable Bitwise Attention Maps ---
    print("\n--- Zero-Float Multi-Sentence Prose & Interpretable 4-Head POPCNT Attention Maps ---")
    Wc_i8, Wcs_i8, Ww_i8, Wws_i8 = dense_i8_pack
    dense_ptrs = (
        Wc_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        Wcs_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        Ww_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        wrd_row_off.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        Wws_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
    )
    null_sp = (
        null_u32, null_u8, null_i8, null_u32, null_u8, null_i8,
        null_u32, null_u8, null_i8, null_u32, null_u8, null_i8,
    )
    null_dn = (null_i8, null_i8, null_i8, null_u64, null_i8)

    prompts = [
        " = Battle of Jutland = \n The naval battle was fought between the British Grand Fleet and the German High Seas Fleet in May 1916 . During the engagement , the British",
        " = Studio Album = \n The album was recorded in London during August 2004 and produced by the band . Following its release in the United States , the album",
        " = Pacific Hurricane = \n The tropical cyclone formed over warm waters in September 1998 and reached peak winds near the coast . As the storm moved north ,",
    ]
    for p_idx, prompt in enumerate(prompts):
        print(f"\n  Prompt {p_idx+1}: {prompt.replace(chr(10), ' / ')}")
        txt_g = generate_v16_prose_with_attn_map(
            lib, bpe, vocab, prompt, length=42, top_k=1, seed=100 + p_idx,
            V=V, tok_to_cls=tok_to_cls, tok_to_loc=tok_to_loc, cls_off=cls_off, cls_members=cls_members,
            pos_tok=pos_tok, topic_tok=topic_tok, parity_toks=parity_toks, rare_tok=rare_tok, nl_id=nl_id,
            sig_syn=sig_syn, pop_syn=pop_syn, sig_doc=sig_doc, pop_doc=pop_doc, q_next=q_next, pop_qnext=pop_qnext,
            sorted_c1_keys=sorted_c1_keys, ht_keys=ht_full_keys, ht_vals=ht_full_vals, ht_mask=ht_full_mask,
            is_sparse=0, dense_ptrs=dense_ptrs, sparse_ptrs=null_sp,
            bias_cls=bias_cls, w_attn_cls=w_attn_cls, W_gate_cls=W_gate_cls, attn_cls_cap=attn_cls_cap,
            bias_wrd=bias_wrd, w_attn_wrd=w_attn_wrd, W_gate_wrd=W_gate_wrd, attn_wrd_cap=attn_wrd_cap,
            show_attn_map=True,
        )
        cont_g = txt_g[len(prompt):].replace("\n", " / ")
        print(f"    [FULL GREEDY] ...{cont_g}")
        if saved_4mb_sparse is not None:
            pr, (c_vi8, cs_vi8, w_vi8, ws_vi8), htk, htv, htm, bc_s, wac_s, wgc_s, bw_s, waw_s, wgw_s = saved_4mb_sparse
            sp_ptrs = (
                pr["c_rp"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                pr["c_ci"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                c_vi8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                pr["cs_rp"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                pr["cs_ci"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                cs_vi8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                pr["w_rp"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                pr["w_ci"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                w_vi8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                pr["ws_rp"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                pr["ws_ci"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ws_vi8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            )
            txt_s = generate_v16_prose_with_attn_map(
                lib, bpe, vocab, prompt, length=42, top_k=4, seed=200 + p_idx,
                V=V, tok_to_cls=tok_to_cls, tok_to_loc=tok_to_loc, cls_off=cls_off, cls_members=cls_members,
                pos_tok=pos_tok, topic_tok=topic_tok, parity_toks=parity_toks, rare_tok=rare_tok, nl_id=nl_id,
                sig_syn=sig_syn, pop_syn=pop_syn, sig_doc=sig_doc, pop_doc=pop_doc, q_next=q_next, pop_qnext=pop_qnext,
                sorted_c1_keys=sorted_c1_keys, ht_keys=htk, ht_vals=htv, ht_mask=htm,
                is_sparse=1, dense_ptrs=null_dn, sparse_ptrs=sp_ptrs,
                bias_cls=bc_s, w_attn_cls=wac_s, W_gate_cls=wgc_s, attn_cls_cap=attn_cls_cap,
                bias_wrd=bw_s, w_attn_wrd=waw_s, W_gate_wrd=wgw_s, attn_wrd_cap=attn_wrd_cap,
                show_attn_map=False,
            )
            cont_s = txt_s[len(prompt):].replace("\n", " / ")
            print(f"    [4MB  INT-K4] ...{cont_s}")

    print(f"\nTotal runtime: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=["wt2", "wt103_50m"], default="wt2")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--budgets", type=str, default=None)
    parser.add_argument("--save_ckpt", type=str, default=None)
    parser.add_argument("--load_ckpt", type=str, default=None)
    parser.add_argument("--prep_cache", type=str, default=None)
    parser.add_argument("--prep_only", action="store_true")
    args = parser.parse_args()
    budgets = [float(x) for x in args.budgets.split(",")] if args.budgets else ([] if args.budgets == "" else None)
    run_v16_experiment(scale=args.scale, epochs=args.epochs, budgets_mb=budgets,
                       save_ckpt=args.save_ckpt, load_ckpt=args.load_ckpt,
                       prep_cache=args.prep_cache, prep_only=args.prep_only)
