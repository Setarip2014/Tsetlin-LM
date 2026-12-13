"""
v20 Unified Pure-Boolean Prose Engine:
  v19 Multi-Hot Distributed Bit-Codes (K=8/256)
  + v19 Frozen Pass-1 Boltzmann Surprise Error-Driven Concept/Bit-Conjunction Splitting
  + v16 4-Head Hardware-POPCNT Sparse Attention (512-word window, inline POPCNT, unbiased Q8 gates)

ZERO floats at inference | ZERO backpropagation | ZERO hardcoded English word lists!

Strictly apples-to-apples on the exact same 10.9 MB WikiText-2 and 50.0 MB WikiText-103
Word-Boundary BPE-8192 splits and Val-100KB (100,000 raw bytes) evaluation slice as v15, v16, and v19.
All 599.5 KB of static tables (149.5 KB v15 vocab/merges/maps + 64.0 KB v19 mh_bits + 384.0 KB
128-bit POPCNT signatures + 2.0 KB int8 attention gates; 0 B popcount lookup tables!) are strictly
billed inside every 4.0 / 8.0 / 16.0 MB budget, and eval_v20_int8 executes all 4 POPCNT heads LIVE
inside CLOCK_MONOTONIC.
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
    EXP_LUT_LEN,
    EXP_LUT_NP,
    build_v15_concept_hierarchy,
    compute_stage1_tier_keys,
    build_stage1_tables,
    compute_stage2_base_tiers,
    build_stage2_tables,
    compute_exact_chain_rule_bpb,
)
from tsetlin_lm_v16_attention import (
    N_HEADS,
    ATTN_K,
    ATTN_LUT_NP,
    ATTN_LUT_LEN,
    _pack_128_u64,
)
from tsetlin_lm_v19_multihot import (
    load_v19_kernel,
    build_v19_multihot_codes,
    _q8,
    _ptr,
)

KERNEL_V20_C = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tsetlin_v20_unified_kernel.c")
KERNEL_V20_SO = "/tmp/libtsetlin_v20.so"


def load_v20_kernel():
    if (not os.path.exists(KERNEL_V20_SO)) or (os.path.getmtime(KERNEL_V20_C) > os.path.getmtime(KERNEL_V20_SO)):
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror",
             "-shared", "-fPIC", "-o", KERNEL_V20_SO, KERNEL_V20_C],
            check=True,
        )
    lib = ctypes.CDLL(KERNEL_V20_SO)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i16_p = ctypes.POINTER(ctypes.c_int16)
    c_i8_p  = ctypes.POINTER(ctypes.c_int8)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_u32_p = ctypes.POINTER(ctypes.c_uint32)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_u8_p  = ctypes.POINTER(ctypes.c_uint8)

    lib.apply_l1_shrink_i16.argtypes = [c_i16_p, ctypes.c_uint64, ctypes.c_int32]
    lib.quantize_i16_to_i8.argtypes = [c_i16_p, c_i8_p, ctypes.c_uint64]
    lib.quantize_gate_i16_to_i8.argtypes = [c_i16_p, c_i8_p, ctypes.c_uint64]
    lib.build_hash_table_c.argtypes = [ctypes.c_int32, c_u64_p, c_u32_p, c_u64_p, c_u32_p, ctypes.c_uint64]

    lib.extract_v20_attention_sequence.argtypes = [
        ctypes.c_int32, c_u16_p, c_u8_p, c_u8_p,
        c_u64_p, c_u64_p, c_u64_p,
        c_i32_p, ctypes.c_int32,
        c_u8_p, c_u16_p, c_u8_p, c_u8_p,
    ]
    lib.train_epoch_v20_pass3_attn.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_u32_p, c_u16_p, c_u8_p, c_u8_p, c_u8_p, c_u16_p,
        c_u32_p, c_u8_p, c_u32_p, c_u8_p, c_u64_p,
        c_u32_p, c_u8_p, c_u32_p, c_u8_p, c_u64_p,
        c_u8_p, c_u8_p, c_u16_p, c_u8_p, c_u8_p,
        c_u8_p, c_u16_p, c_u8_p, c_u8_p,
        c_i32_p, ctypes.c_int32,
        c_i8_p, c_i8_p, c_i8_p, c_i8_p,
        c_i8_p, c_i8_p, c_i8_p, c_i8_p,
        c_i16_p,
        c_i32_p, c_i32_p, c_i32_p, c_i32_p, c_i16_p, c_i32_p,
        c_i32_p, c_i32_p, c_i32_p, c_i32_p, c_i16_p, c_i32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_uint64,
    ]
    lib.recalib_epoch_v20_sparse.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_u32_p, c_u16_p, c_u8_p, c_u8_p, c_u8_p, c_u16_p,
        c_u32_p, c_u8_p, c_u32_p, c_u8_p, c_u32_p, c_u8_p, c_u32_p, c_u8_p,
        c_u8_p, c_u8_p, c_u16_p, c_u8_p, c_u8_p,
        c_u8_p, c_u16_p, c_u8_p, c_u8_p,
        c_i32_p, ctypes.c_int32,
        c_u32_p, c_u8_p, c_i16_p,
        c_u32_p, c_u8_p, c_i16_p,
        c_u32_p, c_u8_p, c_i16_p,
        c_u32_p, c_u8_p, c_i16_p,
        c_u32_p, c_u8_p, c_i16_p,
        c_i32_p, c_i32_p, c_i32_p, c_i32_p, c_i16_p, c_i32_p,
        c_u32_p, c_u8_p, c_i16_p,
        c_u32_p, c_u8_p, c_i16_p,
        c_u32_p, c_u8_p, c_i16_p,
        c_u32_p, c_u8_p, c_i16_p,
        c_i32_p, c_i32_p, c_i32_p, c_i32_p, c_i16_p, c_i32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
    ]
    lib.eval_v20_int8.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32,
        c_u16_p, c_u8_p, c_u8_p, c_u8_p, c_u16_p, c_u16_p, c_u8_p,
        c_u64_p, c_u64_p, c_u64_p,
        c_u32_p, c_u8_p, c_u32_p, c_u8_p, c_u64_p, c_u8_p,
        c_u64_p, c_u32_p, ctypes.c_uint64,
        c_u32_p, c_u8_p, c_u32_p, c_u8_p, c_u64_p, c_u8_p,
        c_u64_p, c_u32_p, ctypes.c_uint64,
        c_u8_p, c_u8_p, c_u16_p, c_u8_p, c_u8_p,
        c_i32_p, ctypes.c_int32, c_i32_p, ctypes.c_int32,
        c_i8_p, c_i8_p, c_i8_p, c_i8_p, c_i8_p,
        c_i8_p, c_u64_p, c_i8_p, c_i8_p, c_i8_p, c_u64_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_i32_p, c_i32_p, c_i32_p, c_i8_p, c_i32_p,
        c_i32_p, c_i32_p, c_i32_p, c_i8_p, c_i32_p,
        c_i32_p, c_i32_p, c_u32_p, c_i32_p, c_i32_p, c_u64_p,
    ]
    lib.decode_next_v20_causal_int8.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_u16_p, c_u8_p, c_u8_p, c_u8_p, c_u16_p, c_u16_p, c_u8_p,
        c_u64_p, c_u64_p, c_u64_p,
        c_u32_p, ctypes.c_int32, c_u32_p, ctypes.c_int32,
        c_u64_p, ctypes.c_int32, c_u64_p, ctypes.c_int32,
        c_u64_p, c_u32_p, ctypes.c_uint64,
        c_u64_p, c_u32_p, ctypes.c_uint64,
        c_u8_p, ctypes.c_int32,
        c_u16_p, c_u8_p, ctypes.c_int32,
        c_u16_p, ctypes.c_int32, ctypes.c_int32,
        c_i32_p, ctypes.c_int32, c_i32_p, ctypes.c_int32,
        c_i8_p, c_i8_p, c_i8_p, c_i8_p, c_i8_p,
        c_i8_p, c_u64_p, c_i8_p, c_i8_p, c_i8_p, c_u64_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_u32_p, c_u8_p, c_i8_p,
        c_i32_p, c_i32_p, c_i32_p, c_i8_p, c_i32_p,
        c_i32_p, c_i32_p, c_i32_p, c_i8_p, c_i32_p,
        c_u16_p, c_u16_p, c_u8_p, c_u8_p, c_u64_p,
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
        n, _ptr(keys, ctypes.c_uint64), _ptr(vals, ctypes.c_uint32),
        _ptr(ht_keys, ctypes.c_uint64), _ptr(ht_vals, ctypes.c_uint32), ctypes.c_uint64(ht_size),
    )
    return ht_keys, ht_vals, np.uint64(ht_size - 1)


def _q8_gate(x: np.ndarray) -> np.ndarray:
    return np.clip(np.where(x >= 0, (x + 1) // 2, (x - 1) // 2), -127, 127).astype(np.int8)


# ======================================================================================
# 1. UNSUPERVISED 128-BIT POPCNT ATTENTION SIGNATURES (ZERO FLOATS, 384 KB TOTAL)
# ======================================================================================

def build_v20_attn_signatures(train_ids: np.ndarray, V: int, vocab: list[str], verbose: bool = True):
    """
    100% unsupervised pure-integer 128-bit POPCNT signature & Q_next projection tables
    (sig_syn: 128 KB, sig_doc: 128 KB, q_next: 128 KB = 384 KB total; 0 B popcount arrays!).
    """
    t0 = time.time()
    N = len(train_ids)
    tf = np.bincount(train_ids, minlength=V).astype(np.int64)
    rank = np.argsort(-tf)

    # 1. Immediate +-1 Syntactic Signatures (128 bits)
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

    syn_bits = np.concatenate([bits_l, bits_r], axis=1).astype(np.uint8)
    sig_syn, _ = _pack_128_u64(syn_bits)

    # 2. Learned Syntactic Query Projection q_next[u] (128 bits: expected sig_syn of next word)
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
    q_next, _ = _pack_128_u64(q_next_bits)

    # 3. Paragraph-Range +-2..+-24 Semantic Signatures (128 bits)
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

    doc_bits = ((cooc_doc * (N * 4) > (tf[:, None] * doc_tf[None, :]) * (7 * n_lags_tot)) & (cooc_doc >= 3)).astype(np.uint8)
    empty_doc = ~doc_bits.any(axis=1)
    if empty_doc.any():
        doc_bits[empty_doc] = ((cooc_doc[empty_doc] * (N * 4) > (tf[empty_doc, None] * doc_tf[None, :]) * (5 * n_lags_tot)) & (cooc_doc[empty_doc] >= 2)).astype(np.uint8)
    sig_doc, _ = _pack_128_u64(doc_bits)

    if verbose:
        print(f"  v20 128-bit POPCNT Signatures built in {time.time() - t0:.1f}s (384.0 KB total, 0 B popcount tables)")
    return sig_syn, sig_doc, q_next


def run_zero_exact_match_probe(va_ids, tok_to_cls, va_atoks, va_acnts):
    """Exact same Zero-Exact-Match Semantic Retrieval Probe as v16 on Val-100KB."""
    N = len(va_ids)
    tot = h0 = h1 = h2 = h3 = u123 = 0
    mask = np.zeros(N, dtype=bool)
    for i in range(4, N):
        y = int(va_ids[i])
        if tok_to_cls[y] < 24:
            continue
        win = va_ids[max(0, i - 256) : i]
        if y not in win:
            continue
        t1 = va_ids[i - 1]
        if any(win[j] == t1 and j + 1 < len(win) and win[j + 1] == y for j in range(len(win) - 1)):
            continue
        tot += 1
        mask[i] = True
        f = [y in va_atoks[i, h, : va_acnts[i, h]] for h in range(N_HEADS)]
        h0 += f[0]; h1 += f[1]; h2 += f[2]; h3 += f[3]; u123 += any(f[1:])
    print(
        f"  [Zero-Exact-Match Retrieval Probe] n={tot:,} recurring non-bigram toks | "
        f"H1(FuzzyInd)={h1 / max(1, tot) * 100:.1f}% | H2(Qnext*Qdoc)={h2 / max(1, tot) * 100:.1f}% | "
        f"H3(RareEnt)={h3 / max(1, tot) * 100:.1f}% | Union(H1-3)={u123 / max(1, tot) * 100:.1f}%"
    )
    return mask


# ======================================================================================
# 2. UNIFIED GLOBAL PRUNING POOL (ALL 8 SPARSE BANKS: v19 + v20 W_acls!)
# ======================================================================================

def prepare_v20_prune_pool(
    W_cls, W_mh1, W_cls_st, cls_hits,
    W_wrd, wrd_row_off, wrd_hits, W_mh2, W_wrd_st,
    W_p2_cls, p2c_hits, W_p2_wrd, p2w_row_off, p2w_hits,
    W_acls,
    tok_to_cls, tok_to_loc, cls_members,
    max_budget_kb: float, overhead_kb: float,
):
    """
    Pool ALL sparse weight banks (0=W_cls, 1=W_mh1, 2=W_p2_cls, 3=W_wrd, 4=W_mh2,
    5=W_wrd_st, 6=W_p2_wrd, 7=W_acls) using v19's proven base-8 eff_mult priority!
    Strictly bills 2 B/weight + 4 B/active row + cs_kb + overhead_kb (incl. 386 KB POPCNT tables!).
    """
    n_C_cls, C_cls = W_cls.shape
    n_S = W_cls_st.shape[0]
    n_C_wrd = len(wrd_row_off) - 1
    n_C_p2c = W_p2_cls.shape[0]
    n_C_p2w = len(p2w_row_off) - 1

    Wc_q8   = _q8(W_cls)
    Wmh1_q8 = _q8(W_mh1)
    Wcs_q8  = _q8(W_cls_st)
    Ww_q8   = _q8(W_wrd)
    Wmh2_q8 = _q8(W_mh2)
    Wws_q8  = _q8(W_wrd_st)
    Wp2c_q8 = _q8(W_p2_cls)
    Wp2w_q8 = _q8(W_p2_wrd)
    Wac_q8  = _q8(W_acls)

    cs_nz = np.abs(Wcs_q8) >= 2
    cs_r, cs_c = np.where(cs_nz)
    cs_rp = np.zeros(n_S + 1, dtype=np.uint32)
    np.cumsum(cs_nz.sum(axis=1), out=cs_rp[1:])
    cs_ci = cs_c.astype(np.uint8)
    cs_val = Wcs_q8[cs_r, cs_c].astype(np.int16) * 4
    cs_active = int((cs_nz.sum(axis=1) > 0).sum())
    cs_kb = (len(cs_ci) * 2 + cs_active * 4) / 1024.0

    rks, tbls, rows, cols, vals = [], [], [], [], []

    def _add(tid, r_arr, c_arr, v_arr, h_arr, eff_mult: int):
        if len(r_arr) == 0:
            return
        eff_mag = np.abs(v_arr).astype(np.uint64) * np.uint64(eff_mult)
        rk = (eff_mag << np.uint64(24)) | np.minimum(h_arr, 0xFFFFFF).astype(np.uint64)
        rks.append(rk)
        tbls.append(np.full(len(r_arr), tid, dtype=np.uint8))
        rows.append(r_arr.astype(np.int32))
        cols.append(c_arr.astype(np.uint8))
        vals.append(v_arr.astype(np.int8))

    r0, c0 = np.where(np.abs(Wc_q8) >= 1)
    _add(0, r0, c0, Wc_q8[r0, c0], cls_hits[r0], 8)

    r1, c1 = np.where(np.abs(Wmh1_q8) >= 2)
    _add(1, r1, c1, Wmh1_q8[r1, c1], np.full(len(r1), 50000, dtype=np.int64), 7)

    r2, c2 = np.where(np.abs(Wp2c_q8) >= 2)
    _add(2, r2, c2, Wp2c_q8[r2, c2], p2c_hits[r2], 6)

    wp = np.where(np.abs(Ww_q8) >= 1)[0]
    wr = (np.searchsorted(wrd_row_off, wp, side="right") - 1).astype(np.int32)
    wc = (wp - wrd_row_off[wr]).astype(np.uint8)
    _add(3, wr, wc, Ww_q8[wp], wrd_hits[wr], 8)

    m2_b, m2_v = np.where(np.abs(Wmh2_q8) >= 2)
    m2_tok = cls_members[m2_v]
    m2_r = m2_b.astype(np.int32) * C_cls + tok_to_cls[m2_tok].astype(np.int32)
    m2_c = tok_to_loc[m2_tok].astype(np.uint8)
    _add(4, m2_r, m2_c, Wmh2_q8[m2_b, m2_v], np.full(len(m2_b), 2000, dtype=np.int64), 5)

    ws_b, ws_v = np.where(np.abs(Wws_q8) >= 2)
    ws_tok = cls_members[ws_v]
    ws_r = ws_b.astype(np.int32) * C_cls + tok_to_cls[ws_tok].astype(np.int32)
    ws_c = tok_to_loc[ws_tok].astype(np.uint8)
    _add(5, ws_r, ws_c, Wws_q8[ws_b, ws_v], np.full(len(ws_b), 1000, dtype=np.int64), 6)

    p2p = np.where(np.abs(Wp2w_q8) >= 2)[0]
    p2r = (np.searchsorted(p2w_row_off, p2p, side="right") - 1).astype(np.int32)
    p2c = (p2p - p2w_row_off[p2r]).astype(np.uint8)
    _add(6, p2r, p2c, Wp2w_q8[p2p], p2w_hits[p2r], 6)

    ra, ca = np.where(np.abs(Wac_q8) >= 2)
    _add(7, ra, ca, Wac_q8[ra, ca], np.full(len(ra), 4000, dtype=np.int64), 6)

    all_rk  = np.concatenate(rks); del rks
    all_tbl = np.concatenate(tbls); del tbls
    all_row = np.concatenate(rows); del rows
    all_col = np.concatenate(cols); del cols
    all_val = np.concatenate(vals); del vals
    del Wc_q8, Wmh1_q8, Wcs_q8, Ww_q8, Wmh2_q8, Wws_q8, Wp2c_q8, Wp2w_q8, Wac_q8

    max_rem_b = int(max_budget_kb * 1024.0 - (overhead_kb + cs_kb) * 1024.0)
    max_cand = min(len(all_rk), max(30000, max_rem_b // 2 + 250000))
    if len(all_rk) <= max_cand:
        ord_p = np.argsort(-all_rk)
    else:
        part = np.argpartition(-all_rk, max_cand - 1)[:max_cand]
        ord_p = part[np.argsort(-all_rk[part])]
    del all_rk

    return {
        "n_C_cls": n_C_cls, "C_cls": C_cls, "n_S": n_S, "n_C_wrd": n_C_wrd,
        "n_C_p2c": n_C_p2c, "n_C_p2w": n_C_p2w,
        "cs_rp": cs_rp, "cs_ci": cs_ci, "cs_val": cs_val, "cs_kb": cs_kb,
        "tbl": all_tbl[ord_p], "row": all_row[ord_p], "col": all_col[ord_p], "val": all_val[ord_p],
    }


def prune_v20_from_pool(pool: dict, budget_kb: float, overhead_kb: float):
    C_cls = pool["C_cls"]
    row_dims = [
        pool["n_C_cls"],
        640,
        max(1, pool["n_C_p2c"]),
        pool["n_C_wrd"],
        640 * C_cls,
        pool["n_S"] * C_cls,
        max(1, pool["n_C_p2w"]),
        256,
    ]
    seen = [np.zeros(d, dtype=np.uint8) for d in row_dims]
    tbl_ord, row_ord, col_ord, val_ord = pool["tbl"], pool["row"], pool["col"], pool["val"]

    rem_bytes = int(budget_kb * 1024.0 - (overhead_kb + pool["cs_kb"]) * 1024.0)
    used_b = 0
    cut = 0
    for i in range(len(tbl_ord)):
        t = int(tbl_ord[i])
        r = int(row_ord[i])
        is_new = seen[t][r] == 0
        add_b = 6 if is_new else 2
        if used_b + add_b > rem_bytes:
            break
        used_b += add_b
        if is_new:
            seen[t][r] = 1
        cut = i + 1

    t_k, r_k, c_k, v_k = tbl_ord[:cut], row_ord[:cut], col_ord[:cut], val_ord[:cut]

    def _build_csr(tid: int, n_rows: int):
        m = t_k == tid
        if not m.any():
            return np.zeros(n_rows + 1, dtype=np.uint32), np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.int16)
        rr, cc, vv = r_k[m], c_k[m], v_k[m]
        order = np.lexsort((cc, rr))
        rr, cc, vv = rr[order], cc[order], vv[order]
        cnts = np.bincount(rr, minlength=n_rows)
        rp = np.zeros(n_rows + 1, dtype=np.uint32)
        np.cumsum(cnts, out=rp[1:])
        return rp, cc.astype(np.uint8), (vv.astype(np.int16) * 4)

    banks = [_build_csr(tid, row_dims[tid]) for tid in range(8)]
    total_kb = overhead_kb + pool["cs_kb"] + used_b / 1024.0
    nnz_by_tbl = [len(banks[tid][1]) for tid in range(8)]
    return banks, pool["cs_rp"], pool["cs_ci"], pool["cs_val"].copy(), total_kb, nnz_by_tbl


# ======================================================================================
# 3. LIVE EVALUATION & ZERO-EXACT-MATCH ABLATION HELPER
# ======================================================================================

def evaluate_v20(
    lib, val_ids, val_bytes, mh_bits, tok_to_cls, tok_to_loc, cls_off, cls_members, cls_sizes,
    rare_tok, sig_syn, sig_doc, q_next,
    va_cids, va_ccnt, va_wids, va_wcnt, va_bkeys, va_bcnt, ht_keys, ht_vals, ht_mask,
    p2, ht2, va_st_bits, va_st_cnt, va_etok, va_ech, va_ecnt,
    bias_cls, w_echo_cls, w_attn_cls, W_gate_cls_i8, attn_cls_cap,
    bias_wrd, w_echo_wrd, w_attn_wrd, W_gate_wrd_i8, attn_wrd_cap,
    is_sparse: int, use_attn: int = 1, dense=None, sparse=None,
    probe_mask: np.ndarray | None = None,
):
    N_va = len(val_ids)
    V = len(tok_to_cls)
    C_cls = 256
    K_cls_max = va_cids.shape[1]
    K_wrd_max = va_wids.shape[1]
    K_p2c_max = p2["va_p2c_cids"].shape[1]
    K_p2w_max = p2["va_p2w_cids"].shape[1]
    E_max = va_etok.shape[1]

    y_cls_va = tok_to_cls[val_ids]
    out_wrd_off = np.zeros(N_va + 1, dtype=np.uint32)
    np.cumsum(cls_sizes[y_cls_va], out=out_wrd_off[1:])
    out_cls_scores = np.zeros((N_va, C_cls), dtype=np.int32)
    out_wrd_scores = np.zeros(int(out_wrd_off[-1]), dtype=np.int32)
    top1_cnt = ctypes.c_int32(0)
    top3_cnt = ctypes.c_int32(0)
    decode_ns = ctypes.c_uint64(0)

    def _g(d, k): return None if d is None else d.get(k, None)

    lib.eval_v20_int8(
        N_va, V, C_cls, K_cls_max, K_wrd_max, K_p2c_max, K_p2w_max, E_max,
        is_sparse, use_attn,
        _ptr(val_ids, ctypes.c_uint16), _ptr(mh_bits, ctypes.c_uint8),
        _ptr(tok_to_cls, ctypes.c_uint8), _ptr(tok_to_loc, ctypes.c_uint8),
        _ptr(cls_off, ctypes.c_uint16), _ptr(cls_members, ctypes.c_uint16), _ptr(rare_tok, ctypes.c_uint8),
        _ptr(sig_syn, ctypes.c_uint64), _ptr(sig_doc, ctypes.c_uint64), _ptr(q_next, ctypes.c_uint64),
        _ptr(va_cids, ctypes.c_uint32), _ptr(va_ccnt, ctypes.c_uint8),
        _ptr(va_wids, ctypes.c_uint32), _ptr(va_wcnt, ctypes.c_uint8),
        _ptr(va_bkeys, ctypes.c_uint64), _ptr(va_bcnt, ctypes.c_uint8),
        _ptr(ht_keys, ctypes.c_uint64), _ptr(ht_vals, ctypes.c_uint32), ctypes.c_uint64(int(ht_mask)),
        _ptr(p2["va_p2c_cids"], ctypes.c_uint32), _ptr(p2["va_p2c_ccnt"], ctypes.c_uint8),
        _ptr(p2["va_p2w_cids"], ctypes.c_uint32), _ptr(p2["va_p2w_ccnt"], ctypes.c_uint8),
        _ptr(p2["va_p2w_bkeys"], ctypes.c_uint64), _ptr(p2["va_p2w_bcnt"], ctypes.c_uint8),
        _ptr(ht2[0], ctypes.c_uint64), _ptr(ht2[1], ctypes.c_uint32), ctypes.c_uint64(int(ht2[2])),
        _ptr(va_st_bits, ctypes.c_uint8), _ptr(va_st_cnt, ctypes.c_uint8),
        _ptr(va_etok, ctypes.c_uint16), _ptr(va_ech, ctypes.c_uint8), _ptr(va_ecnt, ctypes.c_uint8),
        _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN, _ptr(ATTN_LUT_NP, ctypes.c_int32), ATTN_LUT_LEN,
        _ptr(_g(dense, "W_cls_i8"), ctypes.c_int8), _ptr(_g(dense, "W_mh1_i8"), ctypes.c_int8),
        _ptr(_g(dense, "W_cls_st_i8"), ctypes.c_int8), _ptr(_g(dense, "W_p2_cls_i8"), ctypes.c_int8),
        _ptr(_g(dense, "W_acls_i8"), ctypes.c_int8),
        _ptr(_g(dense, "W_wrd_i8"), ctypes.c_int8), _ptr(_g(dense, "wrd_row_off"), ctypes.c_uint64),
        _ptr(_g(dense, "W_mh2_i8"), ctypes.c_int8), _ptr(_g(dense, "W_wrd_st_i8"), ctypes.c_int8),
        _ptr(_g(dense, "W_p2_wrd_i8"), ctypes.c_int8), _ptr(_g(dense, "p2w_row_off"), ctypes.c_uint64),
        _ptr(_g(sparse, "c_rp"), ctypes.c_uint32), _ptr(_g(sparse, "c_ci"), ctypes.c_uint8), _ptr(_g(sparse, "c_vi8"), ctypes.c_int8),
        _ptr(_g(sparse, "mh1_rp"), ctypes.c_uint32), _ptr(_g(sparse, "mh1_ci"), ctypes.c_uint8), _ptr(_g(sparse, "mh1_vi8"), ctypes.c_int8),
        _ptr(_g(sparse, "cs_rp"), ctypes.c_uint32), _ptr(_g(sparse, "cs_ci"), ctypes.c_uint8), _ptr(_g(sparse, "cs_vi8"), ctypes.c_int8),
        _ptr(_g(sparse, "p2c_rp"), ctypes.c_uint32), _ptr(_g(sparse, "p2c_ci"), ctypes.c_uint8), _ptr(_g(sparse, "p2c_vi8"), ctypes.c_int8),
        _ptr(_g(sparse, "ac_rp"), ctypes.c_uint32), _ptr(_g(sparse, "ac_ci"), ctypes.c_uint8), _ptr(_g(sparse, "ac_vi8"), ctypes.c_int8),
        _ptr(_g(sparse, "w_rp"), ctypes.c_uint32), _ptr(_g(sparse, "w_ci"), ctypes.c_uint8), _ptr(_g(sparse, "w_vi8"), ctypes.c_int8),
        _ptr(_g(sparse, "mh2_rp"), ctypes.c_uint32), _ptr(_g(sparse, "mh2_ci"), ctypes.c_uint8), _ptr(_g(sparse, "mh2_vi8"), ctypes.c_int8),
        _ptr(_g(sparse, "ws_rp"), ctypes.c_uint32), _ptr(_g(sparse, "ws_ci"), ctypes.c_uint8), _ptr(_g(sparse, "ws_vi8"), ctypes.c_int8),
        _ptr(_g(sparse, "p2w_rp"), ctypes.c_uint32), _ptr(_g(sparse, "p2w_ci"), ctypes.c_uint8), _ptr(_g(sparse, "p2w_vi8"), ctypes.c_int8),
        _ptr(bias_cls, ctypes.c_int32), _ptr(w_echo_cls, ctypes.c_int32),
        _ptr(w_attn_cls, ctypes.c_int32), _ptr(W_gate_cls_i8, ctypes.c_int8), _ptr(attn_cls_cap, ctypes.c_int32),
        _ptr(bias_wrd, ctypes.c_int32), _ptr(w_echo_wrd, ctypes.c_int32),
        _ptr(w_attn_wrd, ctypes.c_int32), _ptr(W_gate_wrd_i8, ctypes.c_int8), _ptr(attn_wrd_cap, ctypes.c_int32),
        _ptr(out_cls_scores, ctypes.c_int32), _ptr(out_wrd_scores, ctypes.c_int32), _ptr(out_wrd_off, ctypes.c_uint32),
        ctypes.byref(top1_cnt), ctypes.byref(top3_cnt), ctypes.byref(decode_ns),
    )

    bpb_96, bpb_cal, bpb_c, bpb_w, tau_c, tau_w, cls_top1 = compute_exact_chain_rule_bpb(
        out_cls_scores, out_wrd_scores, out_wrd_off, val_ids, tok_to_cls, tok_to_loc, cls_sizes, val_bytes
    )

    probe_bits = None
    if probe_mask is not None and probe_mask.any():
        idxs = np.where(probe_mask)[0]
        sc_c_t = torch.from_numpy(out_cls_scores[idxs]).float() / float(tau_c)
        yc_t = torch.from_numpy(y_cls_va[idxs].astype(np.int64))
        nll_c = F.cross_entropy(sc_c_t, yc_t, reduction="none") / math.log(2.0)
        nll_w = torch.zeros(len(idxs), dtype=torch.float32)
        for j, i_p in enumerate(idxs):
            mc = int(cls_sizes[y_cls_va[i_p]])
            if mc > 1:
                o0, o1 = int(out_wrd_off[i_p]), int(out_wrd_off[i_p + 1])
                sw_t = torch.from_numpy(out_wrd_scores[o0:o1]).float() / float(tau_w)
                ym = int(tok_to_loc[val_ids[i_p]])
                nll_w[j] = F.cross_entropy(sw_t.unsqueeze(0), torch.tensor([ym])) / math.log(2.0)
        probe_bits = float((nll_c + nll_w).mean().item())

    return {
        "bpb_96": bpb_96, "bpb_cal": bpb_cal, "bpb_c": bpb_c, "bpb_w": bpb_w,
        "tau_c": tau_c, "tau_w": tau_w, "cls_top1": cls_top1,
        "top1": top1_cnt.value / float(N_va - 1) * 100.0,
        "top3": top3_cnt.value / float(N_va - 1) * 100.0,
        "us_tok": (decode_ns.value / 1000.0) / float(N_va - 1),
        "probe_bits": probe_bits,
    }


# ======================================================================================
# 4. LIVE ZERO-FLOAT PROSE GENERATOR WITH GUARDRAIL-2 RECENCY PENALTY & ATTN MAPS
# ======================================================================================

def generate_v20_prose(
    lib20, lib19, bpe: FastHeapBPE, vocab: list[str], prompt: str, max_new: int,
    top_k: int, seed: int, scale_mult: int, is_sparse: int,
    mh_bits, is_glue, pos_tok, topic_tok, tok_to_cls, tok_to_loc, cls_off, cls_members,
    parity_toks, rare_tok, nl_id, sig_syn, sig_doc, q_next,
    cls_keys, p2c_keys, ht_keys, ht_vals, ht_mask, ht2_keys, ht2_vals, ht2_mask,
    bias_cls, w_echo_cls, w_attn_cls, W_gate_cls_i8, attn_cls_cap,
    bias_wrd, w_echo_wrd, w_attn_wrd, W_gate_wrd_i8, attn_wrd_cap,
    dense=None, sparse=None,
):
    V = len(vocab)
    C_cls = 256
    E_max = 16
    ids_list = list(bpe.encode(prompt))
    rng_state = ctypes.c_uint64(seed)
    # Guardrail 2: recency penalty strictly above summed attention + echo ceiling for top_k > 1
    rec_pen = (int(w_attn_wrd.sum()) + int(w_echo_wrd.max()) + 96) if top_k > 1 else 0
    first_attn_map = None

    def _g(d, k): return None if d is None else d.get(k, None)

    for step in range(max_new):
        seq = np.array(ids_list + [0], dtype=np.uint16)
        L = len(seq)
        idx = L - 1

        # Extract rolling multi-hot doc state + echo for prefix
        st_bits = np.zeros((L, 12), dtype=np.uint8)
        st_cnt  = np.zeros(L, dtype=np.uint8)
        doc_top = np.zeros((L, 2), dtype=np.uint8)
        toptop  = np.zeros(L, dtype=np.uint8)
        etok    = np.zeros((L, E_max), dtype=np.uint16)
        ech     = np.zeros((L, E_max), dtype=np.uint8)
        ecnt    = np.zeros(L, dtype=np.uint8)
        lib19.extract_v19_multihot_state_and_cache(
            L, E_max, _ptr(seq, ctypes.c_uint16), _ptr(pos_tok, ctypes.c_uint8),
            _ptr(topic_tok, ctypes.c_uint8), _ptr(tok_to_cls, ctypes.c_uint8),
            _ptr(mh_bits, ctypes.c_uint8), _ptr(is_glue, ctypes.c_uint8),
            _ptr(parity_toks, ctypes.c_uint16), _ptr(rare_tok, ctypes.c_uint8),
            ctypes.c_uint16(int(nl_id)),
            _ptr(st_bits, ctypes.c_uint8), _ptr(st_cnt, ctypes.c_uint8),
            _ptr(doc_top, ctypes.c_uint8), _ptr(toptop, ctypes.c_uint8),
            _ptr(etok, ctypes.c_uint16), _ptr(ech, ctypes.c_uint8), _ptr(ecnt, ctypes.c_uint8),
        )

        # Stage-1 Pass-1 active cids at position `idx`
        s1_tiers = compute_stage1_tier_keys(seq, tok_to_cls, pos_tok, toptop, scale_mult=scale_mult)
        c1_list = []
        for keys, valid, _, _ in s1_tiers:
            if valid[idx]:
                k = keys[idx]
                pos = int(np.searchsorted(cls_keys, k))
                if pos < len(cls_keys) and cls_keys[pos] == k:
                    c1_list.append(pos)
        cls_cids_1 = np.array(c1_list, dtype=np.uint32)

        # Stage-1 Pass-2 active cids at position `idx` (bitpairs + ctx/4g)
        u = seq.astype(np.uint64)
        bs0 = (mh_bits[seq, 4] - 128).astype(np.uint64)
        dt0, dt1 = int(doc_top[idx, 0]), int(doc_top[idx, 1])
        t1 = int(u[idx - 1]) if idx >= 1 else 0
        t2 = int(u[idx - 2]) if idx >= 2 else 0
        t3 = int(u[idx - 3]) if idx >= 3 else 0
        t4 = int(u[idx - 4]) if idx >= 4 else 0
        s1 = int(bs0[idx - 1]) if idx >= 1 else 0
        s2 = int(bs0[idx - 2]) if idx >= 2 else 0
        p2c_cand = []
        if idx >= 1 and dt0 < 128: p2c_cand.append((23 << 56) | (dt0 << 13) | t1)
        if idx >= 1 and dt1 < 128: p2c_cand.append((24 << 56) | (dt1 << 13) | t1)
        if idx >= 2 and dt0 < 128: p2c_cand.append((25 << 56) | (dt0 << 26) | (t2 << 13) | t1)
        if idx >= 2: p2c_cand.append((26 << 56) | (s2 << 13) | t1)
        if idx >= 3: p2c_cand.append((27 << 56) | (int(bs0[idx - 3]) << 13) | t1)
        if idx >= 4: p2c_cand.append((28 << 56) | ((t4 & 0x1FFF) << 39) | (t3 << 26) | (t2 << 13) | t1)
        if idx >= 2:
            m1, m2 = mh_bits[t1], mh_bits[t2]
            for a in (int(m2[0]), int(m2[4])):
                for b in (int(m1[0]), int(m1[4])):
                    p2c_cand.append((21 << 56) | (a << 8) | b)
        if idx >= 3:
            m1, m3 = mh_bits[t1], mh_bits[t3]
            for a in (int(m3[0]), int(m3[4])):
                for b in (int(m1[0]), int(m1[4])):
                    p2c_cand.append((22 << 56) | (a << 8) | b)
        p2c_list = []
        for k in p2c_cand:
            pos = int(np.searchsorted(p2c_keys, np.uint64(k)))
            if pos < len(p2c_keys) and int(p2c_keys[pos]) == k and pos not in p2c_list:
                p2c_list.append(pos)
                if len(p2c_list) >= 8:
                    break
        p2c_cids_1 = np.array(p2c_list, dtype=np.uint32)

        # Stage-2 base keys (Pass-1 + Pass-2)
        s2_tiers = compute_stage2_base_tiers(seq, tok_to_cls, pos_tok, toptop, scale_mult=scale_mult)
        wrd_bkeys_1 = np.array([keys[idx] for keys, valid, _, _ in s2_tiers if valid[idx]], dtype=np.uint64)
        p2w_b = []
        if idx >= 1 and dt0 < 128: p2w_b.append((31 << 56) | (dt0 << 21) | (t1 << 8))
        if idx >= 1 and dt1 < 128: p2w_b.append((32 << 56) | (dt1 << 21) | (t1 << 8))
        if idx >= 2: p2w_b.append((33 << 56) | (s2 << 21) | (t1 << 8))
        if idx >= 2 and dt0 < 128: p2w_b.append((34 << 56) | (dt0 << 34) | (t2 << 21) | (t1 << 8))
        if idx >= 2: p2w_b.append((35 << 56) | (s2 << 15) | (s1 << 8))
        if idx >= 4: p2w_b.append((36 << 56) | ((t4 & 0x7FF) << 47) | (t3 << 34) | (t2 << 21) | (t1 << 8))
        p2w_bkeys_1 = np.array(p2w_b, dtype=np.uint64)

        rec = np.array([x for x in ids_list[-12:] if tok_to_cls[x] >= 24], dtype=np.uint16)
        out_tok = ctypes.c_uint16(0)
        out_at = np.zeros(N_HEADS * ATTN_K, dtype=np.uint16)
        out_aw = np.zeros(N_HEADS * ATTN_K, dtype=np.uint8)
        out_ac = np.zeros(N_HEADS, dtype=np.uint8)

        seq_prefix = np.ascontiguousarray(ids_list, dtype=np.uint16)
        st_1 = np.ascontiguousarray(st_bits[idx, : st_cnt[idx]], dtype=np.uint8)
        et_1 = np.ascontiguousarray(etok[idx, : ecnt[idx]], dtype=np.uint16)
        ec_1 = np.ascontiguousarray(ech[idx, : ecnt[idx]], dtype=np.uint8)

        lib20.decode_next_v20_causal_int8(
            V, C_cls, is_sparse, top_k, len(seq_prefix),
            _ptr(seq_prefix, ctypes.c_uint16), _ptr(mh_bits, ctypes.c_uint8),
            _ptr(tok_to_cls, ctypes.c_uint8), _ptr(tok_to_loc, ctypes.c_uint8),
            _ptr(cls_off, ctypes.c_uint16), _ptr(cls_members, ctypes.c_uint16), _ptr(rare_tok, ctypes.c_uint8),
            _ptr(sig_syn, ctypes.c_uint64), _ptr(sig_doc, ctypes.c_uint64), _ptr(q_next, ctypes.c_uint64),
            _ptr(cls_cids_1, ctypes.c_uint32), len(cls_cids_1),
            _ptr(p2c_cids_1, ctypes.c_uint32), len(p2c_cids_1),
            _ptr(wrd_bkeys_1, ctypes.c_uint64), len(wrd_bkeys_1),
            _ptr(p2w_bkeys_1, ctypes.c_uint64), len(p2w_bkeys_1),
            _ptr(ht_keys, ctypes.c_uint64), _ptr(ht_vals, ctypes.c_uint32), ctypes.c_uint64(int(ht_mask)),
            _ptr(ht2_keys, ctypes.c_uint64), _ptr(ht2_vals, ctypes.c_uint32), ctypes.c_uint64(int(ht2_mask)),
            _ptr(st_1, ctypes.c_uint8), len(st_1),
            _ptr(et_1, ctypes.c_uint16), _ptr(ec_1, ctypes.c_uint8), len(et_1),
            _ptr(rec, ctypes.c_uint16), len(rec), rec_pen,
            _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN, _ptr(ATTN_LUT_NP, ctypes.c_int32), ATTN_LUT_LEN,
            _ptr(_g(dense, "W_cls_i8"), ctypes.c_int8), _ptr(_g(dense, "W_mh1_i8"), ctypes.c_int8),
            _ptr(_g(dense, "W_cls_st_i8"), ctypes.c_int8), _ptr(_g(dense, "W_p2_cls_i8"), ctypes.c_int8),
            _ptr(_g(dense, "W_acls_i8"), ctypes.c_int8),
            _ptr(_g(dense, "W_wrd_i8"), ctypes.c_int8), _ptr(_g(dense, "wrd_row_off"), ctypes.c_uint64),
            _ptr(_g(dense, "W_mh2_i8"), ctypes.c_int8), _ptr(_g(dense, "W_wrd_st_i8"), ctypes.c_int8),
            _ptr(_g(dense, "W_p2_wrd_i8"), ctypes.c_int8), _ptr(_g(dense, "p2w_row_off"), ctypes.c_uint64),
            _ptr(_g(sparse, "c_rp"), ctypes.c_uint32), _ptr(_g(sparse, "c_ci"), ctypes.c_uint8), _ptr(_g(sparse, "c_vi8"), ctypes.c_int8),
            _ptr(_g(sparse, "mh1_rp"), ctypes.c_uint32), _ptr(_g(sparse, "mh1_ci"), ctypes.c_uint8), _ptr(_g(sparse, "mh1_vi8"), ctypes.c_int8),
            _ptr(_g(sparse, "cs_rp"), ctypes.c_uint32), _ptr(_g(sparse, "cs_ci"), ctypes.c_uint8), _ptr(_g(sparse, "cs_vi8"), ctypes.c_int8),
            _ptr(_g(sparse, "p2c_rp"), ctypes.c_uint32), _ptr(_g(sparse, "p2c_ci"), ctypes.c_uint8), _ptr(_g(sparse, "p2c_vi8"), ctypes.c_int8),
            _ptr(_g(sparse, "ac_rp"), ctypes.c_uint32), _ptr(_g(sparse, "ac_ci"), ctypes.c_uint8), _ptr(_g(sparse, "ac_vi8"), ctypes.c_int8),
            _ptr(_g(sparse, "w_rp"), ctypes.c_uint32), _ptr(_g(sparse, "w_ci"), ctypes.c_uint8), _ptr(_g(sparse, "w_vi8"), ctypes.c_int8),
            _ptr(_g(sparse, "mh2_rp"), ctypes.c_uint32), _ptr(_g(sparse, "mh2_ci"), ctypes.c_uint8), _ptr(_g(sparse, "mh2_vi8"), ctypes.c_int8),
            _ptr(_g(sparse, "ws_rp"), ctypes.c_uint32), _ptr(_g(sparse, "ws_ci"), ctypes.c_uint8), _ptr(_g(sparse, "ws_vi8"), ctypes.c_int8),
            _ptr(_g(sparse, "p2w_rp"), ctypes.c_uint32), _ptr(_g(sparse, "p2w_ci"), ctypes.c_uint8), _ptr(_g(sparse, "p2w_vi8"), ctypes.c_int8),
            _ptr(bias_cls, ctypes.c_int32), _ptr(w_echo_cls, ctypes.c_int32),
            _ptr(w_attn_cls, ctypes.c_int32), _ptr(W_gate_cls_i8, ctypes.c_int8), _ptr(attn_cls_cap, ctypes.c_int32),
            _ptr(bias_wrd, ctypes.c_int32), _ptr(w_echo_wrd, ctypes.c_int32),
            _ptr(w_attn_wrd, ctypes.c_int32), _ptr(W_gate_wrd_i8, ctypes.c_int8), _ptr(attn_wrd_cap, ctypes.c_int32),
            ctypes.byref(out_tok),
            _ptr(out_at, ctypes.c_uint16), _ptr(out_aw, ctypes.c_uint8), _ptr(out_ac, ctypes.c_uint8),
            ctypes.byref(rng_state),
        )
        if step == 0:
            parts = []
            h_names = ["H0(Ind)", "H1(FuzzyInd)", "H2(Qnext*Qdoc)", "H3(Rare)"]
            for h in range(N_HEADS):
                cnt = int(out_ac[h])
                if cnt > 0:
                    items = [f"'{vocab[int(out_at[h * ATTN_K + i])].strip()}':{int(out_aw[h * ATTN_K + i]) * 100 // 256}%" for i in range(min(3, cnt))]
                    parts.append(f"{h_names[h]}=[{', '.join(items)}]")
            first_attn_map = " | ".join(parts)
        ids_list.append(int(out_tok.value))
    return bpe.decode(ids_list).replace("\n", " / "), first_attn_map


# ======================================================================================
# 5. MAIN RUNNER (WT2 10.9 MB & WT103 50.0 MB, CHECKPOINTED STAGE-BY-STAGE!)
# ======================================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=["wt2", "wt103_50m"], default="wt2")
    parser.add_argument("--stage", choices=["all", "attn_prep", "pass3", "pass3_a", "pass3_b", "budgets", "gen"], default="all")
    parser.add_argument("--p3-epochs", type=int, default=3, help="Pass-3 attention fusion epochs")
    parser.add_argument("--budgets", type=str, default="4,8", help="Comma-separated MB budgets")
    args = parser.parse_args()

    lib19 = load_v19_kernel()
    lib20 = load_v20_kernel()
    t_start = time.time()

    b2 = get_wikitext2_bpe8192()
    vocab = b2["vocab"]
    va_ids = np.ascontiguousarray(b2["val_100k_ids"], dtype=np.uint16)
    val_bytes = int(b2["val_100k_bytes"])
    V = len(vocab)
    bpe = FastHeapBPE(V)
    bpe.vocab = b2["vocab"]
    bpe.merges = b2["merges"]
    bpe.char_to_id = b2["char_to_id"]
    bpe.merge_rank = {p: i for i, p in enumerate(bpe.merges)}

    if args.scale == "wt2":
        tr_ids = np.ascontiguousarray(b2["train_full_ids"], dtype=np.uint16)
        train_bytes = int(b2["train_full_bytes"])
        scale_mult = 1
        ckpt_prep  = "/tmp/v19_wt2_prep.npz"
        ckpt_p1    = "/tmp/v19_wt2_pass1.npz"
        ckpt_p2    = "/tmp/v19_wt2_pass2.npz"
        ckpt_attn  = "/tmp/v20_wt2_attn.npz"
        ckpt_p3    = "/tmp/v20_wt2_pass3.npz"
        label = "WikiText-2 (10.9 MB, BPE-8192)"
    else:
        b103 = get_wikitext103_50m_bpe8192()
        tr_ids = np.ascontiguousarray(b103["train_50m_ids"], dtype=np.uint16)
        train_bytes = int(b103["train_50m_bytes"])
        scale_mult = 2
        ckpt_prep  = "/tmp/v19_wt103_prep.npz"
        ckpt_p1    = "/tmp/v19_wt103_pass1.npz"
        ckpt_p2    = "/tmp/v19_wt103_pass2.npz"
        ckpt_attn  = "/tmp/v20_wt103_attn.npz"
        ckpt_p3    = "/tmp/v20_wt103_pass3.npz"
        label = "WikiText-103 (50.0 MB, BPE-8192)"

    N_tr, N_va = len(tr_ids), len(va_ids)
    E_max = 16

    print("=" * 114)
    print(f"v20 UNIFIED MULTI-HOT + ERROR-SPLIT + 4-HEAD POPCNT ATTENTION ENGINE — {label}")
    print(f"Train: {N_tr:,} toks ({train_bytes:,} B) | Val-100KB: {N_va:,} toks ({val_bytes:,} B) | Stage: {args.stage}")
    print("=" * 114)

    # 1. Load v19 Pass-1 prep (or rebuild deterministically for WT2 / gen metadata)
    (
        tok_to_cls, tok_to_loc, cls_off, cls_members, cls_sizes,
        pos_tok, topic_tok, parity_toks, rare_tok, nl_id,
    ) = build_v15_concept_hierarchy(tr_ids, V, vocab, n_singletons=24, max_cls_size=52, verbose=False)

    if os.path.exists(ckpt_prep):
        t_ld = time.time()
        pr = np.load(ckpt_prep)
        mh_bits = pr["mh_bits"]
        tr_st_bits, tr_st_cnt = pr["tr_st_bits"], pr["tr_st_cnt"]
        va_st_bits, va_st_cnt = pr["va_st_bits"], pr["va_st_cnt"]
        tr_etok, tr_ech, tr_ecnt = pr["tr_etok"], pr["tr_ech"], pr["tr_ecnt"]
        va_etok, va_ech, va_ecnt = pr["va_etok"], pr["va_ech"], pr["va_ecnt"]
        cls_hits, tr_cids, tr_ccnt = pr["cls_hits"], pr["tr_cids"], pr["tr_ccnt"]
        va_cids, va_ccnt = pr["va_cids"], pr["va_ccnt"]
        wrd_keys, wrd_hits, wrd_row_off = pr["wrd_keys"], pr["wrd_hits"], pr["wrd_row_off"]
        tr_wids, tr_wcnt = pr["tr_wids"], pr["tr_wcnt"]
        va_wids, va_wcnt, va_bkeys, va_bcnt = pr["va_wids"], pr["va_wcnt"], pr["va_bkeys"], pr["va_bcnt"]
        n_C_cls = len(cls_hits)
        n_C_wrd = len(wrd_hits)
        cls_keys = None
        is_glue = None
        if args.stage in ("all", "gen"):
            mh_bits, is_glue, _ = build_v19_multihot_codes(tr_ids, V, vocab, verbose=False)
            tr_toptop_g = np.zeros(N_tr, dtype=np.uint8)
            va_s1_t = compute_stage1_tier_keys(va_ids, tok_to_cls, pos_tok, np.zeros(N_va, dtype=np.uint8), scale_mult=scale_mult)
            # Reconstruct exact cls_keys with real tr_toptop only when generating
            tr_st_b_g = np.zeros((N_tr, 12), dtype=np.uint8); tr_st_c_g = np.zeros(N_tr, dtype=np.uint8)
            tr_dt_g = np.zeros((N_tr, 2), dtype=np.uint8)
            et_g = np.zeros((N_tr, E_max), dtype=np.uint16); ec_g = np.zeros((N_tr, E_max), dtype=np.uint8); en_g = np.zeros(N_tr, dtype=np.uint8)
            lib19.extract_v19_multihot_state_and_cache(
                N_tr, E_max, _ptr(tr_ids, ctypes.c_uint16), _ptr(pos_tok, ctypes.c_uint8),
                _ptr(topic_tok, ctypes.c_uint8), _ptr(tok_to_cls, ctypes.c_uint8),
                _ptr(mh_bits, ctypes.c_uint8), _ptr(is_glue, ctypes.c_uint8),
                _ptr(parity_toks, ctypes.c_uint16), _ptr(rare_tok, ctypes.c_uint8), ctypes.c_uint16(int(nl_id)),
                _ptr(tr_st_b_g, ctypes.c_uint8), _ptr(tr_st_c_g, ctypes.c_uint8),
                _ptr(tr_dt_g, ctypes.c_uint8), _ptr(tr_toptop_g, ctypes.c_uint8),
                _ptr(et_g, ctypes.c_uint16), _ptr(ec_g, ctypes.c_uint8), _ptr(en_g, ctypes.c_uint8),
            )
            tr_s1_t = compute_stage1_tier_keys(tr_ids, tok_to_cls, pos_tok, tr_toptop_g, scale_mult=scale_mult)
            cls_keys, _, _, _, _, _, _ = build_stage1_tables(tr_s1_t, va_s1_t)
        print(f"  Loaded cached v19 prep <- {ckpt_prep} in {time.time() - t_ld:.1f}s | Stage1={n_C_cls:,} | Stage2={n_C_wrd:,}")
    else:
        t_pr = time.time()
        mh_bits, is_glue, _ = build_v19_multihot_codes(tr_ids, V, vocab, verbose=False)
        def _ex(ids_arr):
            L = len(ids_arr)
            sb = np.zeros((L, 12), dtype=np.uint8); sc = np.zeros(L, dtype=np.uint8)
            dt = np.zeros((L, 2), dtype=np.uint8); tt = np.zeros(L, dtype=np.uint8)
            et = np.zeros((L, E_max), dtype=np.uint16); ec = np.zeros((L, E_max), dtype=np.uint8); en = np.zeros(L, dtype=np.uint8)
            lib19.extract_v19_multihot_state_and_cache(
                L, E_max, _ptr(ids_arr, ctypes.c_uint16), _ptr(pos_tok, ctypes.c_uint8),
                _ptr(topic_tok, ctypes.c_uint8), _ptr(tok_to_cls, ctypes.c_uint8),
                _ptr(mh_bits, ctypes.c_uint8), _ptr(is_glue, ctypes.c_uint8),
                _ptr(parity_toks, ctypes.c_uint16), _ptr(rare_tok, ctypes.c_uint8), ctypes.c_uint16(int(nl_id)),
                _ptr(sb, ctypes.c_uint8), _ptr(sc, ctypes.c_uint8), _ptr(dt, ctypes.c_uint8), _ptr(tt, ctypes.c_uint8),
                _ptr(et, ctypes.c_uint16), _ptr(ec, ctypes.c_uint8), _ptr(en, ctypes.c_uint8),
            )
            return sb, sc, dt, tt, et, ec, en
        tr_st_bits, tr_st_cnt, _, tr_toptop, tr_etok, tr_ech, tr_ecnt = _ex(tr_ids)
        va_st_bits, va_st_cnt, _, va_toptop, va_etok, va_ech, va_ecnt = _ex(va_ids)
        tr_s1 = compute_stage1_tier_keys(tr_ids, tok_to_cls, pos_tok, tr_toptop, scale_mult=scale_mult)
        va_s1 = compute_stage1_tier_keys(va_ids, tok_to_cls, pos_tok, va_toptop, scale_mult=scale_mult)
        cls_keys, cls_hits, n_C_cls, tr_cids, tr_ccnt, va_cids, va_ccnt = build_stage1_tables(tr_s1, va_s1)
        tr_s2 = compute_stage2_base_tiers(tr_ids, tok_to_cls, pos_tok, tr_toptop, scale_mult=scale_mult)
        va_s2 = compute_stage2_base_tiers(va_ids, tok_to_cls, pos_tok, va_toptop, scale_mult=scale_mult)
        wrd_keys, wrd_hits, _, wrd_row_off, n_C_wrd, tr_wids, tr_wcnt, va_wids, va_wcnt, va_bkeys, va_bcnt = build_stage2_tables(
            tr_s2, va_s2, tok_to_cls[tr_ids], tok_to_cls[va_ids], cls_sizes
        )
        print(f"  Rebuilt v19 deterministic prep in {time.time() - t_pr:.1f}s | Stage1={n_C_cls:,} | Stage2={n_C_wrd:,}")

    ht_keys, ht_vals, ht_mask = build_ht(lib20, wrd_keys)

    # 2. Load frozen v19 Pass-1 + Pass-2 checkpoints
    ck1 = np.load(ckpt_p1)
    W_cls, W_mh1, W_cls_st = ck1["W_cls"], ck1["W_mh1"], ck1["W_cls_st"]
    bias_cls_base, w_echo_cls_base = ck1["bias_cls"].copy(), ck1["w_echo_cls"].copy()
    W_wrd, W_mh2, W_wrd_st = ck1["W_wrd"], ck1["W_mh2"], ck1["W_wrd_st"]
    bias_wrd_base, w_echo_wrd_base = ck1["bias_wrd"].copy(), ck1["w_echo_wrd"].copy()
    if args.stage != "budgets":
        W_cls_i8, W_mh1_i8, W_cls_st_i8 = _q8(W_cls), _q8(W_mh1), _q8(W_cls_st)
        W_wrd_i8, W_mh2_i8, W_wrd_st_i8 = _q8(W_wrd), _q8(W_mh2), _q8(W_wrd_st)

    ck2 = np.load(ckpt_p2)
    W_p2_cls, W_p2_wrd = ck2["W_p2_cls"], ck2["W_p2_wrd"]
    if args.stage != "budgets":
        W_p2_cls_i8, W_p2_wrd_i8 = _q8(W_p2_cls), _q8(W_p2_wrd)
    p2 = {k: ck2[k] for k in ck2.files if k not in ("W_p2_cls", "W_p2_wrd")}
    p2["n_C_p2c"] = len(p2["p2c_keys"])
    p2["n_C_p2w"] = len(p2["p2w_keys"])
    ht2_keys, ht2_vals, ht2_mask = build_ht(lib20, p2["p2w_keys"])
    print(f"  Loaded frozen v19 Pass-1+2 weights <- {ckpt_p1}, {ckpt_p2}")

    # Exact strict static overhead:
    #   v15 vocab/merges/maps (149.5 KB) + v19 mh_bits (64.0 KB)
    #   + v20 128-bit POPCNT sig_syn/sig_doc/q_next (384.0 KB) + int8 W_gate_cls/wrd (2.0 KB) = 599.5 KB!
    vocab_bytes = sum(len(s.encode("utf-8")) + 1 for s in vocab) + len(b2["merges"]) * 4
    v19_meta_bytes = vocab_bytes + V * 6 + 257 * 2 + 256 * 2 + V * 2 + V * 8
    v20_attn_bytes = V * 16 * 3 + 256 * 4 * 2  # 384 KB sigs + 2 KB int8 gates (0 B pop tables!)
    overhead_kb = (v19_meta_bytes + v20_attn_bytes) / 1024.0
    print(f"  Exact Static Overhead: {overhead_kb:.1f} KB (v19={v19_meta_bytes/1024.0:.1f} KB + v20 POPCNT={v20_attn_bytes/1024.0:.1f} KB)")

    echo_cls_cap = np.array([288, 224, 160, 128, 128], dtype=np.int32)
    echo_wrd_cap = np.array([384, 288, 192, 160, 192], dtype=np.int32)
    attn_cls_cap = np.array([320, 256, 224, 192], dtype=np.int32)
    attn_wrd_cap = np.array([448, 352, 288, 256], dtype=np.int32)
    w_clamp = 508

    # ==================================================================================
    # STAGE 1: BUILD 128-BIT POPCNT SIGNATURES & EXTRACT TRAINING ATTENTION SEQUENCES
    # ==================================================================================
    tr_acls = tr_atoks = tr_awts = tr_acnts = None
    if args.stage in ("all", "attn_prep") or (not os.path.exists(ckpt_attn)):
        sig_syn, sig_doc, q_next = build_v20_attn_signatures(tr_ids, V, vocab, verbose=True)

        def _extract_attn(ids_arr, tag):
            t_a = time.time()
            L = len(ids_arr)
            acls  = np.zeros(L, dtype=np.uint8)
            atoks = np.zeros((L, N_HEADS, ATTN_K), dtype=np.uint16)
            awts  = np.zeros((L, N_HEADS, ATTN_K), dtype=np.uint8)
            acnts = np.zeros((L, N_HEADS), dtype=np.uint8)
            lib20.extract_v20_attention_sequence(
                L, _ptr(ids_arr, ctypes.c_uint16), _ptr(tok_to_cls, ctypes.c_uint8), _ptr(rare_tok, ctypes.c_uint8),
                _ptr(sig_syn, ctypes.c_uint64), _ptr(sig_doc, ctypes.c_uint64), _ptr(q_next, ctypes.c_uint64),
                _ptr(ATTN_LUT_NP, ctypes.c_int32), ATTN_LUT_LEN,
                _ptr(acls, ctypes.c_uint8), _ptr(atoks, ctypes.c_uint16), _ptr(awts, ctypes.c_uint8), _ptr(acnts, ctypes.c_uint8),
            )
            dt = time.time() - t_a
            print(f"  Extracted 4-Head POPCNT Attention ({tag}: {L:,} toks) in {dt:.1f}s ({L / dt:,.0f} tok/s)")
            return acls, atoks, awts, acnts

        tr_acls, tr_atoks, tr_awts, tr_acnts = _extract_attn(tr_ids, "train")
        va_acls, va_atoks, va_awts, va_acnts = _extract_attn(va_ids, "val")
        probe_mask = run_zero_exact_match_probe(va_ids, tok_to_cls, va_atoks, va_acnts)

        np.savez(
            ckpt_attn,
            sig_syn=sig_syn, sig_doc=sig_doc, q_next=q_next,
            tr_acls=tr_acls, tr_atoks=tr_atoks, tr_awts=tr_awts, tr_acnts=tr_acnts,
            va_acls=va_acls, va_atoks=va_atoks, va_awts=va_awts, va_acnts=va_acnts,
            probe_mask=probe_mask,
        )
        print(f"  Cached v20 POPCNT attention -> {ckpt_attn}")
        if args.stage == "attn_prep":
            return
    else:
        t_la = time.time()
        cka = np.load(ckpt_attn)
        sig_syn, sig_doc, q_next = cka["sig_syn"], cka["sig_doc"], cka["q_next"]
        probe_mask = cka["probe_mask"]
        if args.stage not in ("budgets", "gen"):
            tr_acls, tr_atoks, tr_awts, tr_acnts = cka["tr_acls"], cka["tr_atoks"], cka["tr_awts"], cka["tr_acnts"]
        print(f"  Loaded cached v20 POPCNT attention <- {ckpt_attn} in {time.time() - t_la:.1f}s")

    # ==================================================================================
    # STAGE 2: PASS-3 ZERO-INTERFERENCE RESIDUAL 4-HEAD POPCNT ATTENTION FUSION!
    # ==================================================================================
    ckpt_p3_mid = ckpt_p3.replace(".npz", "_mid.npz")
    if args.stage in ("all", "pass3", "pass3_a", "pass3_b"):
        print(f"\n--- [PASS 3 ({args.stage})] Zero-Interference 4-Head POPCNT Attention Fusion on Frozen v19 Pass-1+2 ---")
        p3_eps = max(2, args.p3_epochs)
        if args.stage == "pass3_b":
            ck3m = np.load(ckpt_p3_mid)
            W_acls = ck3m["W_acls"].copy()
            bias_cls, w_echo_cls, w_attn_cls, W_gate_cls = ck3m["bias_cls"].copy(), ck3m["w_echo_cls"].copy(), ck3m["w_attn_cls"].copy(), ck3m["W_gate_cls"].copy()
            bias_wrd, w_echo_wrd, w_attn_wrd, W_gate_wrd = ck3m["bias_wrd"].copy(), ck3m["w_echo_wrd"].copy(), ck3m["w_attn_wrd"].copy(), ck3m["W_gate_wrd"].copy()
            ep3_lo, ep3_hi = 1, p3_eps
            print(f"  Resumed Pass-3 mid checkpoint <- {ckpt_p3_mid} (running epochs {ep3_lo + 1}..{ep3_hi})")
        else:
            W_acls = np.zeros((256, 256), dtype=np.int16)
            bias_cls = bias_cls_base.copy(); w_echo_cls = w_echo_cls_base.copy()
            bias_wrd = bias_wrd_base.copy(); w_echo_wrd = w_echo_wrd_base.copy()
            w_attn_cls = np.array([24, 24, 16, 16], dtype=np.int32)
            w_attn_wrd = np.array([32, 32, 24, 24], dtype=np.int32)
            W_gate_cls = np.zeros((256, N_HEADS), dtype=np.int16)
            W_gate_wrd = np.zeros((256, N_HEADS), dtype=np.int16)
            ep3_lo = 0
            ep3_hi = 1 if args.stage == "pass3_a" else p3_eps

        sched_acls = [5, 2, 1]
        sched_attn = [6, 3, 1]
        sched_echo = [2, 1, 1]
        sched_bias = [2, 1, 1]
        sched_l1   = [2, 1, 0]

        for ep in range(ep3_lo, ep3_hi):
            t_ep = time.time()
            rng_ep = np.random.default_rng(2026 + ep * 3001)
            perm = rng_ep.permutation(N_tr).astype(np.uint32)
            sa = sched_acls[min(ep, len(sched_acls) - 1)]
            st = sched_attn[min(ep, len(sched_attn) - 1)]
            se = sched_echo[min(ep, len(sched_echo) - 1)]
            sb = sched_bias[min(ep, len(sched_bias) - 1)]
            lib20.train_epoch_v20_pass3_attn(
                N_tr, V, 256, tr_cids.shape[1], tr_wids.shape[1],
                p2["tr_p2c_cids"].shape[1], p2["tr_p2w_cids"].shape[1], E_max,
                _ptr(perm, ctypes.c_uint32), _ptr(tr_ids, ctypes.c_uint16), _ptr(mh_bits, ctypes.c_uint8),
                _ptr(tok_to_cls, ctypes.c_uint8), _ptr(tok_to_loc, ctypes.c_uint8), _ptr(cls_off, ctypes.c_uint16),
                _ptr(tr_cids, ctypes.c_uint32), _ptr(tr_ccnt, ctypes.c_uint8),
                _ptr(tr_wids, ctypes.c_uint32), _ptr(tr_wcnt, ctypes.c_uint8), _ptr(wrd_row_off, ctypes.c_uint64),
                _ptr(p2["tr_p2c_cids"], ctypes.c_uint32), _ptr(p2["tr_p2c_ccnt"], ctypes.c_uint8),
                _ptr(p2["tr_p2w_cids"], ctypes.c_uint32), _ptr(p2["tr_p2w_ccnt"], ctypes.c_uint8),
                _ptr(p2["p2w_row_off"], ctypes.c_uint64),
                _ptr(tr_st_bits, ctypes.c_uint8), _ptr(tr_st_cnt, ctypes.c_uint8),
                _ptr(tr_etok, ctypes.c_uint16), _ptr(tr_ech, ctypes.c_uint8), _ptr(tr_ecnt, ctypes.c_uint8),
                _ptr(tr_acls, ctypes.c_uint8), _ptr(tr_atoks, ctypes.c_uint16), _ptr(tr_awts, ctypes.c_uint8), _ptr(tr_acnts, ctypes.c_uint8),
                _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN,
                _ptr(W_cls_i8, ctypes.c_int8), _ptr(W_mh1_i8, ctypes.c_int8), _ptr(W_cls_st_i8, ctypes.c_int8), _ptr(W_p2_cls_i8, ctypes.c_int8),
                _ptr(W_wrd_i8, ctypes.c_int8), _ptr(W_mh2_i8, ctypes.c_int8), _ptr(W_wrd_st_i8, ctypes.c_int8), _ptr(W_p2_wrd_i8, ctypes.c_int8),
                _ptr(W_acls, ctypes.c_int16),
                _ptr(bias_cls, ctypes.c_int32), _ptr(w_echo_cls, ctypes.c_int32), _ptr(echo_cls_cap, ctypes.c_int32),
                _ptr(w_attn_cls, ctypes.c_int32), _ptr(W_gate_cls, ctypes.c_int16), _ptr(attn_cls_cap, ctypes.c_int32),
                _ptr(bias_wrd, ctypes.c_int32), _ptr(w_echo_wrd, ctypes.c_int32), _ptr(echo_wrd_cap, ctypes.c_int32),
                _ptr(w_attn_wrd, ctypes.c_int32), _ptr(W_gate_wrd, ctypes.c_int16), _ptr(attn_wrd_cap, ctypes.c_int32),
                sa, st, se, sb, w_clamp, ctypes.c_uint64(9001 + ep * 5003),
            )
            l1 = sched_l1[min(ep, len(sched_l1) - 1)]
            if l1 > 0:
                lib20.apply_l1_shrink_i16(_ptr(W_acls, ctypes.c_int16), ctypes.c_uint64(W_acls.size), l1)
            dt = time.time() - t_ep
            print(
                f"  Pass-3 Epoch {ep + 1}/{p3_eps} (attn={st}, acls={sa}, echo={se}) done in {dt:.1f}s ({N_tr / dt:,.0f} tok/s) | "
                f"w_attn_cls={w_attn_cls.tolist()} w_attn_wrd={w_attn_wrd.tolist()}"
            )

        if args.stage == "pass3_a":
            np.savez(
                ckpt_p3_mid,
                W_acls=W_acls, bias_cls=bias_cls, w_echo_cls=w_echo_cls, w_attn_cls=w_attn_cls, W_gate_cls=W_gate_cls,
                bias_wrd=bias_wrd, w_echo_wrd=w_echo_wrd, w_attn_wrd=w_attn_wrd, W_gate_wrd=W_gate_wrd,
            )
            print(f"  Saved Pass-3 mid checkpoint -> {ckpt_p3_mid}")
            return

        W_acls_i8 = _q8(W_acls)
        W_gate_cls_i8 = _q8_gate(W_gate_cls)
        W_gate_wrd_i8 = _q8_gate(W_gate_wrd)
        dense_d = {
            "W_cls_i8": W_cls_i8, "W_mh1_i8": W_mh1_i8, "W_cls_st_i8": W_cls_st_i8,
            "W_p2_cls_i8": W_p2_cls_i8, "W_acls_i8": W_acls_i8,
            "W_wrd_i8": W_wrd_i8, "wrd_row_off": wrd_row_off, "W_mh2_i8": W_mh2_i8,
            "W_wrd_st_i8": W_wrd_st_i8, "W_p2_wrd_i8": W_p2_wrd_i8, "p2w_row_off": p2["p2w_row_off"],
        }

        r_full = evaluate_v20(
            lib20, va_ids, val_bytes, mh_bits, tok_to_cls, tok_to_loc, cls_off, cls_members, cls_sizes,
            rare_tok, sig_syn, sig_doc, q_next,
            va_cids, va_ccnt, va_wids, va_wcnt, va_bkeys, va_bcnt, ht_keys, ht_vals, ht_mask,
            p2, (ht2_keys, ht2_vals, ht2_mask), va_st_bits, va_st_cnt, va_etok, va_ech, va_ecnt,
            bias_cls, w_echo_cls, w_attn_cls, W_gate_cls_i8, attn_cls_cap,
            bias_wrd, w_echo_wrd, w_attn_wrd, W_gate_wrd_i8, attn_wrd_cap,
            is_sparse=0, use_attn=1, dense=dense_d, probe_mask=probe_mask,
        )
        r_noatt = evaluate_v20(
            lib20, va_ids, val_bytes, mh_bits, tok_to_cls, tok_to_loc, cls_off, cls_members, cls_sizes,
            rare_tok, sig_syn, sig_doc, q_next,
            va_cids, va_ccnt, va_wids, va_wcnt, va_bkeys, va_bcnt, ht_keys, ht_vals, ht_mask,
            p2, (ht2_keys, ht2_vals, ht2_mask), va_st_bits, va_st_cnt, va_etok, va_ech, va_ecnt,
            bias_cls_base, w_echo_cls_base, w_attn_cls, W_gate_cls_i8, attn_cls_cap,
            bias_wrd_base, w_echo_wrd_base, w_attn_wrd, W_gate_wrd_i8, attn_wrd_cap,
            is_sparse=0, use_attn=0, dense=dense_d, probe_mask=probe_mask,
        )
        nnz_all = sum(int((a != 0).sum()) for a in (W_cls_i8, W_mh1_i8, W_cls_st_i8, W_p2_cls_i8, W_acls_i8, W_wrd_i8, W_mh2_i8, W_wrd_st_i8, W_p2_wrd_i8))
        mb_all = (overhead_kb * 1024 + nnz_all * 2 + (n_C_cls + n_C_wrd + p2["n_C_p2c"] + p2["n_C_p2w"] + 1029) * 4) / (1024.0 * 1024.0)
        print(
            f"  [v20 UNIFIED FULL int8] {mb_all:6.2f} MB | Val-100KB BPB: {r_full['bpb_cal']:.3f} (nat96={r_full['bpb_96']:.3f} | "
            f"Cls={r_full['bpb_c']:.3f} + Wrd={r_full['bpb_w']:.3f}) | "
            f"Causal T1={r_full['top1']:.2f}% T3={r_full['top3']:.2f}% (ClsT1={r_full['cls_top1']:.2f}%) | "
            f"LIVE Attn+Decode={r_full['us_tok']:.2f} us/tok ({1e6 / max(1e-3, r_full['us_tok']):,.0f} tok/s)"
        )
        print(
            f"  [Direct Ablation vs v19 (No POPCNT Attn)] BPB: {r_noatt['bpb_cal']:.3f} -> {r_full['bpb_cal']:.3f} ({r_full['bpb_cal'] - r_noatt['bpb_cal']:+.3f}) | "
            f"Top-1: {r_noatt['top1']:.2f}% -> {r_full['top1']:.2f}% ({r_full['top1'] - r_noatt['top1']:+.2f}%) | "
            f"Zero-Exact-Match Probe: {r_noatt['probe_bits']:.3f} -> {r_full['probe_bits']:.3f} ({r_full['probe_bits'] - r_noatt['probe_bits']:+.3f} bits/tok)"
        )
        print(f"    Learned w_echo_cls={w_echo_cls.tolist()} | w_echo_wrd={w_echo_wrd.tolist()}")
        print(f"    Learned w_attn_cls={w_attn_cls.tolist()} | w_attn_wrd={w_attn_wrd.tolist()}")

        np.savez(
            ckpt_p3,
            W_acls=W_acls, bias_cls=bias_cls, w_echo_cls=w_echo_cls, w_attn_cls=w_attn_cls, W_gate_cls=W_gate_cls,
            bias_wrd=bias_wrd, w_echo_wrd=w_echo_wrd, w_attn_wrd=w_attn_wrd, W_gate_wrd=W_gate_wrd,
        )
        print(f"  Saved Pass-3 checkpoint -> {ckpt_p3}")
        if args.stage in ("pass3", "pass3_b"):
            return
    else:
        ck3 = np.load(ckpt_p3)
        W_acls = ck3["W_acls"]
        bias_cls, w_echo_cls, w_attn_cls, W_gate_cls = ck3["bias_cls"].copy(), ck3["w_echo_cls"].copy(), ck3["w_attn_cls"].copy(), ck3["W_gate_cls"].copy()
        bias_wrd, w_echo_wrd, w_attn_wrd, W_gate_wrd = ck3["bias_wrd"].copy(), ck3["w_echo_wrd"].copy(), ck3["w_attn_wrd"].copy(), ck3["W_gate_wrd"].copy()
        print(f"  Loaded Pass-3 checkpoint <- {ckpt_p3}")

    # ==================================================================================
    # STAGE 3: MATCHED 4 / 8 / 16 MB GLOBAL PRUNING + 2-HALF ANNEALED SPARSE RECALIB
    # ==================================================================================
    if args.stage in ("all", "budgets"):
        budgets_mb = [float(x.strip()) for x in args.budgets.split(",") if x.strip()]
        max_b_kb = max(budgets_mb) * 1024.0
        print(f"\n--- [BUDGETS] Unified v20 Global Pruning + 2-Half Annealed Joint Sparse Recalib ({budgets_mb} MB, overhead={overhead_kb:.1f} KB) ---")
        t_pl = time.time()
        pool = prepare_v20_prune_pool(
            W_cls, W_mh1, W_cls_st, cls_hits,
            W_wrd, wrd_row_off, wrd_hits, W_mh2, W_wrd_st,
            W_p2_cls, p2["p2c_hits"], W_p2_wrd, p2["p2w_row_off"], p2["p2w_hits"],
            W_acls, tok_to_cls, tok_to_loc, cls_members,
            max_budget_kb=max_b_kb, overhead_kb=overhead_kb,
        )
        print(f"  Global prune pool prepared in {time.time() - t_pl:.1f}s (top {len(pool['tbl']):,} weights)")
        if args.stage == "budgets":
            del W_cls, W_mh1, W_cls_st, W_wrd, W_mh2, W_wrd_st, W_p2_cls, W_p2_wrd, W_acls
            if tr_acls is None:
                cka_r = np.load(ckpt_attn)
                tr_acls, tr_atoks, tr_awts, tr_acnts = cka_r["tr_acls"], cka_r["tr_atoks"], cka_r["tr_awts"], cka_r["tr_acnts"]

        rng_r = np.random.default_rng(2026)
        for b_mb in budgets_mb:
            b_kb = b_mb * 1024.0
            banks, cs_rp, cs_ci, cs_val, tot_kb, nnz_t = prune_v20_from_pool(pool, b_kb, overhead_kb)
            c_rp, c_ci, c_val       = banks[0]
            mh1_rp, mh1_ci, mh1_val = banks[1]
            p2c_rp, p2c_ci, p2c_val = banks[2]
            w_rp, w_ci, w_val       = banks[3]
            mh2_rp, mh2_ci, mh2_val = banks[4]
            ws_rp, ws_ci, ws_val    = banks[5]
            p2w_rp, p2w_ci, p2w_val = banks[6]
            ac_rp, ac_ci, ac_val    = banks[7]

            bc_r = bias_cls.copy(); ec_r = w_echo_cls.copy(); wa_c = w_attn_cls.copy(); wg_c = W_gate_cls.copy()
            bw_r = bias_wrd.copy(); ew_r = w_echo_wrd.copy(); wa_w = w_attn_wrd.copy(); wg_w = W_gate_wrd.copy()

            t_rc = time.time()
            perm = rng_r.permutation(N_tr).astype(np.uint32)
            half = N_tr // 2
            p_h1 = np.ascontiguousarray(perm[:half], dtype=np.uint32)
            p_h2 = np.ascontiguousarray(perm[half:], dtype=np.uint32)
            for hi, (p_sub, (sc_s, sw_s, smh_s, sst_s, sp2_s, sat_s)) in enumerate([
                (p_h1, (3, 3, 1, 1, 1, 2)),
                (p_h2, (1, 1, 1, 1, 1, 1)),
            ]):
                lib20.recalib_epoch_v20_sparse(
                    len(p_sub), 256, tr_cids.shape[1], tr_wids.shape[1],
                    p2["tr_p2c_cids"].shape[1], p2["tr_p2w_cids"].shape[1], E_max,
                    _ptr(p_sub, ctypes.c_uint32), _ptr(tr_ids, ctypes.c_uint16), _ptr(mh_bits, ctypes.c_uint8),
                    _ptr(tok_to_cls, ctypes.c_uint8), _ptr(tok_to_loc, ctypes.c_uint8), _ptr(cls_off, ctypes.c_uint16),
                    _ptr(tr_cids, ctypes.c_uint32), _ptr(tr_ccnt, ctypes.c_uint8),
                    _ptr(tr_wids, ctypes.c_uint32), _ptr(tr_wcnt, ctypes.c_uint8),
                    _ptr(p2["tr_p2c_cids"], ctypes.c_uint32), _ptr(p2["tr_p2c_ccnt"], ctypes.c_uint8),
                    _ptr(p2["tr_p2w_cids"], ctypes.c_uint32), _ptr(p2["tr_p2w_ccnt"], ctypes.c_uint8),
                    _ptr(tr_st_bits, ctypes.c_uint8), _ptr(tr_st_cnt, ctypes.c_uint8),
                    _ptr(tr_etok, ctypes.c_uint16), _ptr(tr_ech, ctypes.c_uint8), _ptr(tr_ecnt, ctypes.c_uint8),
                    _ptr(tr_acls, ctypes.c_uint8), _ptr(tr_atoks, ctypes.c_uint16), _ptr(tr_awts, ctypes.c_uint8), _ptr(tr_acnts, ctypes.c_uint8),
                    _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN,
                    _ptr(c_rp, ctypes.c_uint32), _ptr(c_ci, ctypes.c_uint8), _ptr(c_val, ctypes.c_int16),
                    _ptr(mh1_rp, ctypes.c_uint32), _ptr(mh1_ci, ctypes.c_uint8), _ptr(mh1_val, ctypes.c_int16),
                    _ptr(cs_rp, ctypes.c_uint32), _ptr(cs_ci, ctypes.c_uint8), _ptr(cs_val, ctypes.c_int16),
                    _ptr(p2c_rp, ctypes.c_uint32), _ptr(p2c_ci, ctypes.c_uint8), _ptr(p2c_val, ctypes.c_int16),
                    _ptr(ac_rp, ctypes.c_uint32), _ptr(ac_ci, ctypes.c_uint8), _ptr(ac_val, ctypes.c_int16),
                    _ptr(bc_r, ctypes.c_int32), _ptr(ec_r, ctypes.c_int32), _ptr(echo_cls_cap, ctypes.c_int32),
                    _ptr(wa_c, ctypes.c_int32), _ptr(wg_c, ctypes.c_int16), _ptr(attn_cls_cap, ctypes.c_int32),
                    _ptr(w_rp, ctypes.c_uint32), _ptr(w_ci, ctypes.c_uint8), _ptr(w_val, ctypes.c_int16),
                    _ptr(mh2_rp, ctypes.c_uint32), _ptr(mh2_ci, ctypes.c_uint8), _ptr(mh2_val, ctypes.c_int16),
                    _ptr(ws_rp, ctypes.c_uint32), _ptr(ws_ci, ctypes.c_uint8), _ptr(ws_val, ctypes.c_int16),
                    _ptr(p2w_rp, ctypes.c_uint32), _ptr(p2w_ci, ctypes.c_uint8), _ptr(p2w_val, ctypes.c_int16),
                    _ptr(bw_r, ctypes.c_int32), _ptr(ew_r, ctypes.c_int32), _ptr(echo_wrd_cap, ctypes.c_int32),
                    _ptr(wa_w, ctypes.c_int32), _ptr(wg_w, ctypes.c_int16), _ptr(attn_wrd_cap, ctypes.c_int32),
                    sc_s, sw_s, smh_s, sst_s, sp2_s, sat_s, w_clamp, ctypes.c_uint64(int(b_mb * 1000) + 41337 + hi * 997),
                )
            rc_dt = time.time() - t_rc

            sp_dict = {
                "c_rp": c_rp, "c_ci": c_ci, "c_vi8": _q8(c_val),
                "mh1_rp": mh1_rp, "mh1_ci": mh1_ci, "mh1_vi8": _q8(mh1_val),
                "cs_rp": cs_rp, "cs_ci": cs_ci, "cs_vi8": _q8(cs_val),
                "p2c_rp": p2c_rp, "p2c_ci": p2c_ci, "p2c_vi8": _q8(p2c_val),
                "ac_rp": ac_rp, "ac_ci": ac_ci, "ac_vi8": _q8(ac_val),
                "w_rp": w_rp, "w_ci": w_ci, "w_vi8": _q8(w_val),
                "mh2_rp": mh2_rp, "mh2_ci": mh2_ci, "mh2_vi8": _q8(mh2_val),
                "ws_rp": ws_rp, "ws_ci": ws_ci, "ws_vi8": _q8(ws_val),
                "p2w_rp": p2w_rp, "p2w_ci": p2w_ci, "p2w_vi8": _q8(p2w_val),
            }
            r_b = evaluate_v20(
                lib20, va_ids, val_bytes, mh_bits, tok_to_cls, tok_to_loc, cls_off, cls_members, cls_sizes,
                rare_tok, sig_syn, sig_doc, q_next,
                va_cids, va_ccnt, va_wids, va_wcnt, va_bkeys, va_bcnt, ht_keys, ht_vals, ht_mask,
                p2, (ht2_keys, ht2_vals, ht2_mask), va_st_bits, va_st_cnt, va_etok, va_ech, va_ecnt,
                bc_r, ec_r, wa_c, _q8_gate(wg_c), attn_cls_cap,
                bw_r, ew_r, wa_w, _q8_gate(wg_w), attn_wrd_cap,
                is_sparse=1, use_attn=1, sparse=sp_dict, probe_mask=probe_mask,
            )
            tot_w = max(1, sum(nnz_t))
            ext_share = (nnz_t[1] + nnz_t[2] + nnz_t[4] + nnz_t[6] + nnz_t[7]) / tot_w * 100.0
            print(
                f"  [<= {b_mb:4.1f} MB int8 + Recalib ({rc_dt:.1f}s)] Exact={tot_kb / 1024.0:.2f} MB | "
                f"Val-100KB BPB: {r_b['bpb_cal']:.3f} (nat96={r_b['bpb_96']:.3f} | "
                f"Cls={r_b['bpb_c']:.3f} + Wrd={r_b['bpb_w']:.3f}) | "
                f"Causal T1={r_b['top1']:.2f}% T3={r_b['top3']:.2f}% | "
                f"LIVE={r_b['us_tok']:.2f} us/tok ({1e6 / max(1e-3, r_b['us_tok']):,.0f} tok/s) | "
                f"Probe={r_b['probe_bits']:.3f}b | MH+Split+ACls={ext_share:.1f}% "
                f"(mh1={nnz_t[1]:,}, p2c={nnz_t[2]:,}, mh2={nnz_t[4]:,}, p2w={nnz_t[6]:,}, acls={nnz_t[7]:,})"
            )

    # ==================================================================================
    # STAGE 4: LIVE ZERO-FLOAT PROSE GENERATION + 4-HEAD POPCNT ATTENTION MAPS
    # ==================================================================================
    if args.stage in ("all", "gen"):
        print("\n--- Zero-Float Bit-Exact v20 Unified Prose Generation (Full int8, Guardrail-2 Recency Penalty) ---")
        W_acls_i8 = _q8(W_acls)
        W_gate_cls_i8 = _q8_gate(W_gate_cls)
        W_gate_wrd_i8 = _q8_gate(W_gate_wrd)
        dense_d = {
            "W_cls_i8": W_cls_i8, "W_mh1_i8": W_mh1_i8, "W_cls_st_i8": W_cls_st_i8,
            "W_p2_cls_i8": W_p2_cls_i8, "W_acls_i8": W_acls_i8,
            "W_wrd_i8": W_wrd_i8, "wrd_row_off": wrd_row_off, "W_mh2_i8": W_mh2_i8,
            "W_wrd_st_i8": W_wrd_st_i8, "W_p2_wrd_i8": W_p2_wrd_i8, "p2w_row_off": p2["p2w_row_off"],
        }
        prompts = [
            " = Battle of Jutland = \n The naval battle was fought between the British Grand Fleet and the German High Seas Fleet in May 1916 . During the engagement , the British",
            " = Pacific Hurricane = \n The tropical cyclone formed over warm waters in September 1998 and reached peak winds near the coast . As the storm moved north ,",
            " The album was released",
        ]
        for pi, pr_txt in enumerate(prompts):
            txt_g, amap = generate_v20_prose(
                lib20, lib19, bpe, vocab, pr_txt, 36, top_k=1, seed=42 + pi, scale_mult=scale_mult, is_sparse=0,
                mh_bits=mh_bits, is_glue=is_glue, pos_tok=pos_tok, topic_tok=topic_tok,
                tok_to_cls=tok_to_cls, tok_to_loc=tok_to_loc, cls_off=cls_off, cls_members=cls_members,
                parity_toks=parity_toks, rare_tok=rare_tok, nl_id=nl_id, sig_syn=sig_syn, sig_doc=sig_doc, q_next=q_next,
                cls_keys=cls_keys, p2c_keys=p2["p2c_keys"], ht_keys=ht_keys, ht_vals=ht_vals, ht_mask=ht_mask,
                ht2_keys=ht2_keys, ht2_vals=ht2_vals, ht2_mask=ht2_mask,
                bias_cls=bias_cls, w_echo_cls=w_echo_cls, w_attn_cls=w_attn_cls, W_gate_cls_i8=W_gate_cls_i8, attn_cls_cap=attn_cls_cap,
                bias_wrd=bias_wrd, w_echo_wrd=w_echo_wrd, w_attn_wrd=w_attn_wrd, W_gate_wrd_i8=W_gate_wrd_i8, attn_wrd_cap=attn_wrd_cap,
                dense=dense_d,
            )
            txt_k4, _ = generate_v20_prose(
                lib20, lib19, bpe, vocab, pr_txt, 36, top_k=4, seed=100 + pi, scale_mult=scale_mult, is_sparse=0,
                mh_bits=mh_bits, is_glue=is_glue, pos_tok=pos_tok, topic_tok=topic_tok,
                tok_to_cls=tok_to_cls, tok_to_loc=tok_to_loc, cls_off=cls_off, cls_members=cls_members,
                parity_toks=parity_toks, rare_tok=rare_tok, nl_id=nl_id, sig_syn=sig_syn, sig_doc=sig_doc, q_next=q_next,
                cls_keys=cls_keys, p2c_keys=p2["p2c_keys"], ht_keys=ht_keys, ht_vals=ht_vals, ht_mask=ht_mask,
                ht2_keys=ht2_keys, ht2_vals=ht2_vals, ht2_mask=ht2_mask,
                bias_cls=bias_cls, w_echo_cls=w_echo_cls, w_attn_cls=w_attn_cls, W_gate_cls_i8=W_gate_cls_i8, attn_cls_cap=attn_cls_cap,
                bias_wrd=bias_wrd, w_echo_wrd=w_echo_wrd, w_attn_wrd=w_attn_wrd, W_gate_wrd_i8=W_gate_wrd_i8, attn_wrd_cap=attn_wrd_cap,
                dense=dense_d,
            )
            print(f"  Prompt #{pi + 1} Live AttnMap: {amap}")
            print(f"    [FULL GREEDY] {txt_g}")
            print(f"    [FULL INT-K4] {txt_k4}")

    print(f"\nTotal v20 wall time ({args.stage}): {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
