"""
v24 Wall #4 Strict Falsification Test: Stacked Boolean Depth (L1 -> L2) vs. Equal-Byte Flat L1.

100% pure-boolean / pure-integer Tsetlin-LM (ZERO floats at inference, ZERO backpropagation,
ZERO hardcoded English word lists), accelerated by pure-C99 integer kernel
(tsetlin_v24_depth_kernel.c, verified 0 FP instructions via objdump -d).

Strict Equal-Byte, Equal-Data Head-to-Head on WikiText-2 (10.9 MB, BPE-8192, Val-100KB = 100,000 B):
  - Control A: Flat L1 Pass-1 Only (8.00 MB exact, recalibrated)
  - Control B: Flat L1 Pass-1+2 Joint v19 (8.00 MB exact, recalibrated — primary flat baseline)
  - Control C: Flat Surface-Residual Control (4.00 MB Frozen L1 + 4.00 MB Surface-Residual = 8.00 MB)
  - Diag    D: Pure Vertical L2-Only (4.00 MB L1-Encoder + 4.00 MB Pure-L2, ZERO L1 output logits)
  - Ablat  E0: Stacked L1 -> L2 Same-Step Only (4.00 MB + 4.00 MB = 8.00 MB — isolates non-linear calib)
  - Ablat  E1: Stacked L1 -> L2 Temporal Depth (4.00 MB + 4.00 MB = 8.00 MB — z[t-4..t] compositions)
  - Model   F: Stacked L1 -> L2 Full Vertical Depth (4.00 MB Frozen L1 + 4.00 MB Vertical L2 = 8.00 MB)
  - Ceiling G: Full Unpruned L1 (66.55 MB) vs. Full Unpruned L1 + Vertical L2 (asymptotic expressivity)

Plus Compositional & Local-Prior Hijacking Diagnostic Suite:
  - Seen-Trigram vs. Unseen-Trigram vs. Unseen/Rare-Bigram compositional slice BPB & Top-1
  - Local-Prior Hijacking slice (top-10 high-frequency hijackers, active local-vs-ctx conflicts, post-surprise)
  - Unsupervised Paraphrase Substitution Stability probe (200 real WT2 val contexts, zero hardcoded synonyms)
  - 50 Held-Out 80-token live causal rollouts (Greedy K=1 & Int K=4): 4g-Loop, Dist-2/3, early-vs-late POPCNT drift
"""

import argparse
import ctypes
import math
import os
import subprocess
import time
import numpy as np

from wt_bpe8192 import get_wikitext2_bpe8192
from tsetlin_lm_v15_factorized import (
    EXP_LUT_LEN,
    EXP_LUT_NP,
    POPCNT_U8,
    build_v15_concept_hierarchy,
    compute_stage1_tier_keys,
    build_stage1_tables,
    compute_stage2_base_tiers,
    build_stage2_tables,
    compute_exact_chain_rule_bpb,
)
from tsetlin_lm_v19_multihot import (
    LOG2_Q16_LUT,
    load_v19_kernel,
    _ptr,
    build_ht,
    build_v19_multihot_codes,
    build_v19_pass2_error_splits,
    _q8,
    prepare_v19_prune_pool,
    prune_v19_from_pool,
    evaluate_v19,
)

KERNEL_V24_C = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tsetlin_v24_depth_kernel.c")
KERNEL_V24_SO = "/tmp/libtsetlin_v24.so"

CKPT_PREP = "/tmp/v24_wt2_prep.npz"
CKPT_L1_4MB = "/tmp/v24_l1_4mb.npz"
CKPT_L1_8MB = "/tmp/v24_l1_8mb.npz"
CKPT_L1_P1_8MB = "/tmp/v24_l1_p1_8mb.npz"
CKPT_LATENTS_4MB = "/tmp/v24_latents_4mb.npz"
MMAP_TR_CLS_4MB = "/tmp/v24_tr_l1_4mb_cls.npy"
MMAP_TR_WRD_4MB = "/tmp/v24_tr_l1_4mb_wrd.npy"
CKPT_L2_4MB = "/tmp/v24_l2_4mb.npz"
CKPT_FLAT_CTRL_4MB = "/tmp/v24_flat_ctrl_4mb.npz"
CKPT_METRICS = "/tmp/v24_metrics.npz"


# ======================================================================================
# 1. C99 KERNEL LOADER & HASH TABLE HELPER
# ======================================================================================

def load_v24_kernel():
    if (not os.path.exists(KERNEL_V24_SO)) or (os.path.getmtime(KERNEL_V24_C) > os.path.getmtime(KERNEL_V24_SO)):
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror",
             "-shared", "-fPIC", "-o", KERNEL_V24_SO, KERNEL_V24_C],
            check=True,
        )
    lib = ctypes.CDLL(KERNEL_V24_SO)

    i32p = ctypes.POINTER(ctypes.c_int32)
    i16p = ctypes.POINTER(ctypes.c_int16)
    i8p  = ctypes.POINTER(ctypes.c_int8)
    u64p = ctypes.POINTER(ctypes.c_uint64)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u16p = ctypes.POINTER(ctypes.c_uint16)
    u8p  = ctypes.POINTER(ctypes.c_uint8)
    i32  = ctypes.c_int32
    u64  = ctypes.c_uint64
    u16  = ctypes.c_uint16

    lib.build_ht_v24.argtypes = [i32, u64p, u64p, u32p, u64]
    lib.apply_l1_shrink_v24.argtypes = [i16p, u64, i32]
    lib.quantize_i16_to_i8_v24.argtypes = [i16p, i8p, u64]

    lib.extract_l1_pass_and_masks_c.argtypes = [
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        u16p, u8p, u8p, u8p, u16p, u8p,
        u32p, u8p, u32p, u8p, u32p, u8p, u32p, u8p,
        u8p, u8p, u16p, u8p, u8p,
        i32p, i32, u16p,
        i8p, i8p, i8p, i8p, i8p, u64p, i8p, i8p, i8p, u64p,
        u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p,
        u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p,
        i32p, i32p, i32p, i32p,
        i16p, i16p, u32p, u16p, u16p, u64p, u64p, u64p, u8p, u8p, u8p,
    ]

    lib.encode_l1_latents_and_roll_c.argtypes = [
        i32, u64p, u64p, u64p, u8p, u8p,
        u64p, u64p, u64p, u8p,
        u8p, u8p, u8p, u8p,
    ]

    lib.train_residual_dense_epoch_c.argtypes = [
        i32, i32, i32, i32, i32, i32, i32, i32,
        u32p, u16p, u8p, u8p, u16p,
        i16p, i16p, u32p,
        u8p, u8p, u8p,
        u8p, u8p, u8p,
        u32p, u8p, u32p, u8p,
        i32p, i32,
        i16p, i16p, i32p, i16p, i16p, u64p, i32p,
        i32, i32, i32, i32, i32, u64,
    ]

    lib.recalib_residual_sparse_epoch_c.argtypes = [
        i32, i32, i32, i32, i32, i32, i32,
        u32p, u16p, u8p, u8p, u16p,
        i16p, i16p, u32p,
        u8p, u8p, u8p,
        u8p, u8p, u8p,
        u32p, u8p, u32p, u8p,
        i32p, i32,
        u32p, u8p, i16p, u32p, u8p, i16p, i32p,
        u32p, u8p, i16p, u32p, u8p, i16p, i32p,
        i32, i32, i32, i32, i32, u64,
    ]

    lib.eval_v24_causal_c.argtypes = [
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        i32, i32, i32, i32, i32, i32, i32,
        u16p, u8p, u8p, u8p, u16p, u16p,
        u32p, u8p, u64p, u8p, u64p, u32p, u64,
        u32p, u8p, u64p, u8p, u64p, u32p, u64,
        u8p, u8p, u16p, u8p, u8p,
        u8p, u8p, u8p, u8p, u8p,
        u32p, u8p, u64p, u8p, u64p, u32p, u64,
        i32p, i32,
        i8p, i8p, i8p, i8p, i8p, u64p, i8p, i8p, i8p, u64p,
        u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p,
        u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p,
        i32p, i32p, i32p, i32p,
        i8p, i8p, i8p, i8p, u64p,
        u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p,
        i32p, i32p,
        i32p, i32p, u32p, i32p, i32p, u64p,
    ]

    lib.generate_rollout_v24_c.argtypes = [
        i32, i32, i32, i32, i32, i32, i32, u16,
        u16p, u8p, u8p, u8p, u8p, u8p, u8p, u16p, u16p, u16p, u8p, u8p,
        u64p, u32p, u64, u64p, u32p, u64, u64p, u32p, u64, u64p, u32p, u64,
        u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p,
        u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p,
        i32p, i32p, i32p, i32p,
        u64p, u64p, u64p, u8p,
        u64p, u32p, u64, u64p, u32p, u64,
        u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p,
        i32p, i32p,
        i32p, i32, u64, u16p,
    ]
    return lib


def build_ht_v24_py(lib24, keys: np.ndarray):
    n = len(keys)
    if n == 0:
        return np.zeros(2, dtype=np.uint64), np.zeros(2, dtype=np.uint32), 1
    cap = 1
    while cap < n * 2 + 16:
        cap <<= 1
    ht_k = np.zeros(cap, dtype=np.uint64)
    ht_v = np.zeros(cap, dtype=np.uint32)
    mask = cap - 1
    lib24.build_ht_v24(n, _ptr(keys, ctypes.c_uint64), _ptr(ht_k, ctypes.c_uint64), _ptr(ht_v, ctypes.c_uint32), ctypes.c_uint64(mask))
    return ht_k, ht_v, mask


# ======================================================================================
# 2. PURE-INTEGER 256-BIT POPCOUNT K-MEDOIDS PROTOTYPE DISCOVERY (ZERO FLOATS!)
# ======================================================================================

def popcnt_kmedoids_256(masks_u64: np.ndarray, K: int, seed: int = 42, n_iters: int = 8) -> np.ndarray:
    """
    Pure-integer Popcount k-medoids over (M, 4) uint64 256-bit signatures -> (K, 4) uint64 prototypes.
    Uses farthest-first diversity seeding + iterative majority-bit medoid refinement.
    """
    M = len(masks_u64)
    assert M >= K
    rng = np.random.default_rng(seed)
    # Unpack to (M, 32) uint8 bytes for super-fast vectorized POPCNT_U8 overlap!
    b = masks_u64.view(np.uint8).reshape(M, 32)
    # Farthest-first init maximizing bitwise novelty (minimizing max overlap)
    chosen = [int(rng.integers(0, M))]
    max_ov = np.zeros(M, dtype=np.int32)
    for _ in range(1, K):
        prev = b[chosen[-1]]
        ov = POPCNT_U8[b & prev[None, :]].sum(axis=1, dtype=np.int32)
        if len(chosen) == 1:
            max_ov = ov
        else:
            np.maximum(max_ov, ov, out=max_ov)
        max_ov[chosen] = 10000
        nxt = int(np.argmin(max_ov))
        chosen.append(nxt)

    protos_u64 = masks_u64[chosen].copy()
    # Unpack bits (M, 256) uint8 for fast exact top-24 majority medoid updates
    bits_m = np.unpackbits(b, axis=1, bitorder="little")
    target_ones = max(8, int(round(float(bits_m.sum(axis=1).mean()))))

    for _it in range(n_iters):
        pb = protos_u64.view(np.uint8).reshape(K, 32)
        # Compute (M, K) overlap in chunks
        assign = np.empty(M, dtype=np.int32)
        for s0 in range(0, M, 2048):
            s1 = min(M, s0 + 2048)
            ov = POPCNT_U8[b[s0:s1, None, :] & pb[None, :, :]].sum(axis=2, dtype=np.int32)
            assign[s0:s1] = np.argmax(ov, axis=1)
        new_protos = protos_u64.copy()
        for k in range(K):
            idx = np.where(assign == k)[0]
            if len(idx) < 4:
                new_protos[k] = masks_u64[int(rng.integers(0, M))]
                continue
            bcnt = bits_m[idx].sum(axis=0)
            top_b = np.argpartition(-bcnt, target_ones - 1)[:target_ones]
            vec = np.zeros(256, dtype=np.uint8)
            vec[top_b] = 1
            packed = np.packbits(vec, bitorder="little").view(np.uint64)
            new_protos[k] = packed
        if np.array_equal(new_protos, protos_u64):
            break
        protos_u64 = new_protos
    return np.ascontiguousarray(protos_u64, dtype=np.uint64)


# ======================================================================================
# 3. RECRUITMENT & PRUNING HELPERS (SYMMETRIC FOR VERTICAL L2 & FLAT SURFACE CONTROL!)
# ======================================================================================

def _select_by_surprise_mass(keys: np.ndarray, valid: np.ndarray, surp: np.ndarray, min_cnt: int, max_keep: int):
    kv = keys[valid]
    if len(kv) == 0:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int64)
    sv = surp[valid].astype(np.uint64)
    order = np.argsort(kv, kind="mergesort")
    ks = kv[order]
    ss = sv[order]
    diff = np.empty(len(ks), dtype=bool)
    diff[0] = True
    diff[1:] = ks[1:] != ks[:-1]
    starts = np.where(diff)[0]
    uk = ks[starts]
    cnts = np.diff(np.append(starts, len(ks)))
    mass = np.add.reduceat(ss, starts)
    keep = cnts >= min_cnt
    uk, cnts, mass = uk[keep], cnts[keep], mass[keep]
    if len(uk) > max_keep:
        top = np.argpartition(-mass, max_keep - 1)[:max_keep]
        uk, cnts = uk[top], cnts[top]
        so = np.argsort(uk)
        uk, cnts = uk[so], cnts[so]
    return uk.astype(np.uint64), cnts.astype(np.int64)


def build_stage1_conj_tables(tr_tiers, va_tiers, tr_surp1):
    kept_k, kept_h = [], []
    for keys, valid, min_cnt, max_keep in tr_tiers:
        uk, uc = _select_by_surprise_mass(keys, valid, tr_surp1, min_cnt, max_keep)
        if len(uk) > 0:
            kept_k.append(uk)
            kept_h.append(uc)
    if len(kept_k) == 0:
        N_tr, N_va = len(tr_tiers[0][0]), len(va_tiers[0][0])
        return (
            np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int64), 0,
            np.zeros((N_tr, 1), dtype=np.uint32), np.zeros(N_tr, dtype=np.uint8),
            np.zeros((N_va, 1), dtype=np.uint32), np.zeros(N_va, dtype=np.uint8),
        )
    all_k = np.concatenate(kept_k)
    all_h = np.concatenate(kept_h)
    ord_k = np.argsort(all_k)
    all_k, all_h = np.ascontiguousarray(all_k[ord_k], dtype=np.uint64), np.ascontiguousarray(all_h[ord_k], dtype=np.int64)
    n_C = len(all_k)

    def _map(tiers):
        N = len(tiers[0][0])
        K_max = max(1, len(tiers))
        cids = np.zeros((N, K_max), dtype=np.uint32)
        ccnt = np.zeros(N, dtype=np.uint8)
        for keys, valid, _, _ in tiers:
            idx = np.where(valid)[0]
            if len(idx) == 0:
                continue
            kv = keys[idx]
            pos = np.searchsorted(all_k, kv)
            ok = (pos < n_C)
            ok[ok] &= (all_k[pos[ok]] == kv[ok])
            mi = idx[ok]
            mp = pos[ok].astype(np.uint32)
            cids[mi, ccnt[mi]] = mp
            ccnt[mi] += 1
        return np.ascontiguousarray(cids), np.ascontiguousarray(ccnt)

    tr_cids, tr_ccnt = _map(tr_tiers)
    va_cids, va_ccnt = _map(va_tiers)
    return all_k, all_h, n_C, tr_cids, tr_ccnt, va_cids, va_ccnt


def build_stage2_conj_tables(tr_tiers, va_static_tiers, tr_y_cls, cls_sizes, tr_surp2, lib24):
    N_tr = len(tr_y_cls)
    tr_yc64 = tr_y_cls.astype(np.uint64)
    tr_multi = cls_sizes[tr_y_cls] > 1

    kept_k, kept_h = [], []
    for bkeys, valid, min_cnt, max_keep in tr_tiers:
        m = valid & tr_multi
        uk, uc = _select_by_surprise_mass(bkeys | tr_yc64, m, tr_surp2, min_cnt, max_keep)
        if len(uk) > 0:
            kept_k.append(uk)
            kept_h.append(uc)

    if len(kept_k) == 0:
        N_va = len(va_static_tiers[0][0]) if len(va_static_tiers) > 0 else 1
        return (
            np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int64), np.zeros(1, dtype=np.uint64), 0,
            np.zeros((N_tr, 1), dtype=np.uint32), np.zeros(N_tr, dtype=np.uint8),
            np.zeros((N_va, 1), dtype=np.uint64), np.zeros(N_va, dtype=np.uint8),
            (np.zeros(2, dtype=np.uint64), np.zeros(2, dtype=np.uint32), 1),
        )

    all_k = np.concatenate(kept_k)
    all_h = np.concatenate(kept_h)
    ord_k = np.argsort(all_k)
    all_k = np.ascontiguousarray(all_k[ord_k], dtype=np.uint64)
    all_h = np.ascontiguousarray(all_h[ord_k], dtype=np.int64)
    n_C2 = len(all_k)
    c2_cls = (all_k & np.uint64(0xFF)).astype(np.int32)
    c2_row_off = np.zeros(n_C2 + 1, dtype=np.uint64)
    np.cumsum(cls_sizes[c2_cls].astype(np.uint64), out=c2_row_off[1:])

    K_tr = max(1, len(tr_tiers))
    tr_cids = np.zeros((N_tr, K_tr), dtype=np.uint32)
    tr_ccnt = np.zeros(N_tr, dtype=np.uint8)
    for bkeys, valid, _, _ in tr_tiers:
        idx = np.where(valid & tr_multi)[0]
        if len(idx) == 0:
            continue
        kv = bkeys[idx] | tr_yc64[idx]
        pos = np.searchsorted(all_k, kv)
        ok = pos < n_C2
        ok[ok] &= (all_k[pos[ok]] == kv[ok])
        mi = idx[ok]
        tr_cids[mi, tr_ccnt[mi]] = pos[ok].astype(np.uint32)
        tr_ccnt[mi] += 1

    # Static Stage-2 base keys for causal Val lookup (dynamic w1_top keys computed live in C99!)
    if len(va_static_tiers) > 0:
        N_va = len(va_static_tiers[0][0])
        K_va = max(1, len(va_static_tiers))
        va_bkeys = np.zeros((N_va, K_va), dtype=np.uint64)
        va_bcnt = np.zeros(N_va, dtype=np.uint8)
        for bkeys, valid in va_static_tiers:
            idx = np.where(valid)[0]
            if len(idx) == 0:
                continue
            va_bkeys[idx, va_bcnt[idx]] = bkeys[idx]
            va_bcnt[idx] += 1
    else:
        N_va = 1
        va_bkeys = np.zeros((1, 1), dtype=np.uint64)
        va_bcnt = np.zeros(1, dtype=np.uint8)

    ht_res = build_ht_v24_py(lib24, all_k)
    return (
        all_k, all_h, c2_row_off, n_C2,
        np.ascontiguousarray(tr_cids), np.ascontiguousarray(tr_ccnt),
        np.ascontiguousarray(va_bkeys), np.ascontiguousarray(va_bcnt),
        ht_res,
    )


def prune_residual_to_budget(
    W_pos1, W_c1, c1_hits,
    W_pos2, W_c2, c2_row_off, c2_hits,
    tok_to_cls, tok_to_loc, cls_members,
    budget_kb: float, overhead_kb: float,
):
    """
    Exact same 2 B/weight + 4 B/active row + static overhead global magnitude-first int8 pruning
    used in v19/v20! Strictly guarantees total_kb <= budget_kb.
    Table IDs:
      0 = W_pos1 (n_pos x 256)
      1 = W_c1   (n_C1 x 256)
      2 = W_pos2 (n_pos * 256 ragged by (pos_row, c))
      3 = W_c2   (n_C2 ragged)
    """
    n_pos, C_cls = W_pos1.shape
    n_C1 = W_c1.shape[0]
    n_C2 = len(c2_row_off) - 1

    Wp1 = _q8(W_pos1)
    Wc1 = _q8(W_c1)
    Wp2 = _q8(W_pos2)
    Wc2 = _q8(W_c2)

    rks, tbls, rows, cols, vals = [], [], [], [], []

    def _add(tid, r_arr, c_arr, v_arr, h_arr, mult: int):
        if len(r_arr) == 0:
            return
        rk = (np.abs(v_arr).astype(np.uint64) * np.uint64(mult) << np.uint64(24)) | np.minimum(h_arr, 0xFFFFFF).astype(np.uint64)
        rks.append(rk)
        tbls.append(np.full(len(r_arr), tid, dtype=np.uint8))
        rows.append(r_arr.astype(np.int32))
        cols.append(c_arr.astype(np.uint8))
        vals.append(v_arr.astype(np.int8))

    r0, c0 = np.where(np.abs(Wp1) >= 2)
    _add(0, r0, c0, Wp1[r0, c0], np.full(len(r0), 50000, dtype=np.int64), 6)

    if n_C1 > 0:
        r1, c1 = np.where(np.abs(Wc1) >= 2)
        _add(1, r1, c1, Wc1[r1, c1], c1_hits[r1], 7)

    p2_b, p2_v = np.where(np.abs(Wp2) >= 2)
    p2_tok = cls_members[p2_v]
    p2_r = p2_b.astype(np.int32) * C_cls + tok_to_cls[p2_tok].astype(np.int32)
    p2_c = tok_to_loc[p2_tok].astype(np.uint8)
    _add(2, p2_r, p2_c, Wp2[p2_b, p2_v], np.full(len(p2_b), 2000, dtype=np.int64), 6)

    if n_C2 > 0:
        wpos = np.where(np.abs(Wc2) >= 2)[0]
        wr = (np.searchsorted(c2_row_off, wpos, side="right") - 1).astype(np.int32)
        wc = (wpos - c2_row_off[wr]).astype(np.uint8)
        _add(3, wr, wc, Wc2[wpos], c2_hits[wr], 7)

    all_rk = np.concatenate(rks)
    all_tbl = np.concatenate(tbls)
    all_row = np.concatenate(rows)
    all_col = np.concatenate(cols)
    all_val = np.concatenate(vals)

    rem_bytes = int(budget_kb * 1024.0 - overhead_kb * 1024.0)
    max_cand = min(len(all_rk), max(50000, rem_bytes // 2 + 250000))
    if len(all_rk) <= max_cand:
        ord_p = np.argsort(-all_rk)
    else:
        part = np.argpartition(-all_rk, max_cand - 1)[:max_cand]
        ord_p = part[np.argsort(-all_rk[part])]

    t_ord, r_ord, c_ord, v_ord = all_tbl[ord_p], all_row[ord_p], all_col[ord_p], all_val[ord_p]
    row_dims = [n_pos, max(1, n_C1), n_pos * C_cls, max(1, n_C2)]
    seen = [np.zeros(d, dtype=np.uint8) for d in row_dims]

    used_b = 0
    cut = 0
    for i in range(len(t_ord)):
        t = int(t_ord[i])
        r = int(r_ord[i])
        is_new = seen[t][r] == 0
        add_b = 6 if is_new else 2
        if used_b + add_b > rem_bytes:
            break
        used_b += add_b
        if is_new:
            seen[t][r] = 1
        cut = i + 1

    tk, rk, ck, vk = t_ord[:cut], r_ord[:cut], c_ord[:cut], v_ord[:cut]

    def _csr(tid: int, n_rows: int):
        m = tk == tid
        if not m.any():
            return np.zeros(n_rows + 1, dtype=np.uint32), np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.int16)
        rr, cc, vv = rk[m], ck[m], vk[m]
        order = np.lexsort((cc, rr))
        rr, cc, vv = rr[order], cc[order], vv[order]
        cnts = np.bincount(rr, minlength=n_rows)
        rp = np.zeros(n_rows + 1, dtype=np.uint32)
        np.cumsum(cnts, out=rp[1:])
        return rp, cc.astype(np.uint8), (vv.astype(np.int16) * 4)

    banks = [_csr(tid, row_dims[tid]) for tid in range(4)]
    total_kb = overhead_kb + used_b / 1024.0
    nnz_by = [len(banks[tid][1]) for tid in range(4)]
    active_by = [int(seen[tid].sum()) for tid in range(4)]
    return banks, total_kb, nnz_by, active_by


# ======================================================================================
# 4. PURE-LATENT L2 TIERS (100% STRICTLY FROM L1 LATENTS — ZERO SURFACE TOKENS!)
# ======================================================================================

def build_l2_stage1_tiers(z: np.ndarray, p_top: np.ndarray, dyn: np.ndarray, z_rtop: np.ndarray, mode_mask: int):
    N = len(z)
    za0 = z[:, 0].astype(np.uint64)
    za1 = z[:, 1].astype(np.uint64)
    zb0 = (z[:, 2] - 32).astype(np.uint64)
    role0 = (z[:, 6] - 96).astype(np.uint64)
    spl0 = (z[:, 7] - 112).astype(np.uint64)
    p1 = p_top[:, 0].astype(np.uint64)
    p2 = p_top[:, 1].astype(np.uint64)
    q1 = p_top[:, 2].astype(np.uint64)
    d1 = (dyn[:, 0] & 15).astype(np.uint64)
    d2 = (dyn[:, 1] & 15).astype(np.uint64)
    psb = ((dyn[:, 0] >> 2) & 3).astype(np.uint64)
    rt0 = z_rtop[:, 0].astype(np.uint64)
    rt1 = z_rtop[:, 1].astype(np.uint64)

    def sh(a, k):
        o = np.zeros(N, dtype=np.uint64)
        o[k:] = a[:-k]
        return o

    v0 = np.ones(N, dtype=bool); v0[:1] = False
    v1 = np.ones(N, dtype=bool); v1[:1] = False
    v2 = np.ones(N, dtype=bool); v2[:2] = False
    v3 = np.ones(N, dtype=bool); v3[:3] = False

    tiers = [
        # Group 1: Same-step non-linear L1 interactions (4 crisp, non-redundant tiers)
        ((np.uint64(1) << 56) | (p1 << 8) | p2,                       v0, 10, 12000),
        ((np.uint64(2) << 56) | (p1 << 8) | q1,                       v0, 10, 12000),
        ((np.uint64(3) << 56) | (p1 << 4) | d1,                       v0, 12,  4096),
        ((np.uint64(5) << 56) | (za0 << 5) | zb0,                     v0, 10,  1024),
    ]
    if mode_mask & 2:
        za_1, za_2, za_3 = sh(za0, 1), sh(za0, 2), sh(za0, 3)
        zb_1, zb_2 = sh(zb0, 1), sh(zb0, 2)
        p1_1 = sh(p1, 1)
        r_1, r_2, r_3 = sh(role0, 1), sh(role0, 2), sh(role0, 3)
        tiers.extend([
            # Group 2: Vertical temporal L1 latent compositions (6 high-support pure-latent tiers)
            ((np.uint64(7) << 56) | (za_1 << 5) | za0,                           v1, 10,  1024),
            ((np.uint64(8) << 56) | (zb_1 << 5) | zb0,                           v1, 10,  1024),
            ((np.uint64(9) << 56) | (za_2 << 10) | (za_1 << 5) | za0,            v2, 12, 12000),
            ((np.uint64(11) << 56) | (za_2 << 5) | za0,                          v2, 10,  1024),
            ((np.uint64(13) << 56) | (p1_1 << 8) | p1,                           v1, 12, 16000),
            ((np.uint64(16) << 56) | (r_3 << 12) | (r_2 << 8) | (r_1 << 4) | role0, v3, 12, 10000),
        ])
    if mode_mask & 4:
        vr0 = v0 & (rt0 < 80)
        tiers.extend([
            # Group 3: Rolling 48-step clause-level latent discourse conjunctions (3 crisp tiers)
            ((np.uint64(17) << 56) | (rt0 << 5) | za0,                    vr0, 10,  2560),
            ((np.uint64(18) << 56) | (rt0 << 8) | p1,                     vr0, 12, 12000),
            ((np.uint64(19) << 56) | (rt0 << 5) | zb0,                    vr0, 10,  2560),
        ])
    return tiers


def build_l2_stage2_tiers(z: np.ndarray, p_top: np.ndarray, dyn: np.ndarray, z_rtop: np.ndarray,
                          w_top: np.ndarray | None, mode_mask: int, include_dyn: bool):
    """
    Stage-2 base keys (bits 0..7 = 0 for `| c`).
    During train, include_dyn=True builds BOTH dynamic w1_top tiers (41,42,45,46) and static tiers (47..51).
    During val, include_dyn=False returns only static tiers (47..51), because 41,42,45,46 are computed
    strictly causally inside eval_v24_causal_c for each top-6 candidate class ck!
    """
    N = len(z)
    za0 = z[:, 0].astype(np.uint64)
    zb0 = (z[:, 2] - 32).astype(np.uint64)
    p1 = p_top[:, 0].astype(np.uint64)
    d1 = (dyn[:, 0] & 15).astype(np.uint64)
    rt0 = z_rtop[:, 0].astype(np.uint64)

    def sh(a, k):
        o = np.zeros(N, dtype=np.uint64)
        o[k:] = a[:-k]
        return o

    v0 = np.ones(N, dtype=bool); v0[:1] = False
    v1 = np.ones(N, dtype=bool); v1[:1] = False
    v2 = np.ones(N, dtype=bool); v2[:2] = False
    za_1, za_2 = sh(za0, 1), sh(za0, 2)
    zb_1 = sh(zb0, 1)
    p1_1 = sh(p1, 1)
    vr0 = v0 & (rt0 < 80)

    if include_dyn:
        assert w_top is not None
        w1 = (w_top[:, 0] & 63).astype(np.uint64)
        w2 = (w_top[:, 1] & 63).astype(np.uint64)
        tiers = [
            ((np.uint64(41) << 56) | (w1 << 14) | (w2 << 8),   v0, 10, 18000),
            ((np.uint64(42) << 56) | (w1 << 14) | (d1 << 8),   v0, 10, 12000),
        ]
        if mode_mask & 2:
            tiers.extend([
                ((np.uint64(45) << 56) | (w1 << 14) | (za_1 << 8),               v1, 10, 18000),
                ((np.uint64(47) << 56) | (za_1 << 13) | (za0 << 8),              v1,  8, 16000),
                ((np.uint64(48) << 56) | (zb_1 << 13) | (zb0 << 8),              v1,  8, 12000),
                ((np.uint64(49) << 56) | (p1_1 << 16) | (p1 << 8),               v1, 10, 18000),
            ])
        if mode_mask & 4:
            tiers.extend([
                ((np.uint64(46) << 56) | (w1 << 15) | (rt0 << 8),  vr0, 10, 18000),
                ((np.uint64(51) << 56) | (rt0 << 13) | (za0 << 8), vr0,  8, 16000),
            ])
        return tiers
    else:
        st = []
        if mode_mask & 2:
            st.extend([
                ((np.uint64(47) << 56) | (za_1 << 13) | (za0 << 8),                v1),
                ((np.uint64(48) << 56) | (zb_1 << 13) | (zb0 << 8),                v1),
                ((np.uint64(49) << 56) | (p1_1 << 16) | (p1 << 8),                 v1),
            ])
        if mode_mask & 4:
            st.append(((np.uint64(51) << 56) | (rt0 << 13) | (za0 << 8), vr0))
        return st


# ======================================================================================
# 5. FLAT SURFACE-RESIDUAL CONTROL TIERS (ZERO L1 LATENTS — STRICTLY SURFACE!)
# ======================================================================================

def build_flat_ctrl_stage1_tiers(ids, tok_to_cls, pos_tok, mh_bits, doc_top):
    N = len(ids)
    u = ids.astype(np.uint64)
    c = tok_to_cls[ids].astype(np.uint64)
    p = pos_tok[ids].astype(np.uint64)
    bs0 = (mh_bits[ids, 4] - 128).astype(np.uint64)
    ls0 = mh_bits[ids, 0].astype(np.uint64)
    dt0 = doc_top[:, 0].astype(np.uint64)
    dt1 = doc_top[:, 1].astype(np.uint64)

    def sh(a, k):
        o = np.zeros(N, dtype=np.uint64)
        o[k:] = a[:-k]
        return o

    t1, t2, t3, t4, t5 = sh(u, 1), sh(u, 2), sh(u, 3), sh(u, 4), sh(u, 5)
    c1, c2, c3, c4 = sh(c, 1), sh(c, 2), sh(c, 3), sh(c, 4)
    p1, p2, p3, p4 = sh(p, 1), sh(p, 2), sh(p, 3), sh(p, 4)
    s1, s2, s3 = sh(bs0, 1), sh(bs0, 2), sh(bs0, 3)
    l1, l2 = sh(ls0, 1), sh(ls0, 2)

    v1 = np.ones(N, dtype=bool); v1[:1] = False
    v2 = np.ones(N, dtype=bool); v2[:2] = False
    v3 = np.ones(N, dtype=bool); v3[:3] = False
    v4 = np.ones(N, dtype=bool); v4[:4] = False
    v5 = np.ones(N, dtype=bool); v5[:5] = False
    vd0 = v1 & (dt0 < 128)
    vd1 = v1 & (dt1 < 128)

    return [
        # Surface recovery + higher-order surface n-grams + surface MH & doc conjunctions (matched min_cnt=10..12!)
        ((np.uint64(1) << 56) | (t2 << 13) | t1,                                     v2, 10, 24000),
        ((np.uint64(2) << 56) | (t3 << 26) | (t2 << 13) | t1,                        v3, 10, 20000),
        ((np.uint64(3) << 56) | (t4 << 39) | (t3 << 26) | (t2 << 13) | t1,           v4, 10, 14000),
        ((np.uint64(4) << 56) | (t4 << 26) | (t2 << 13) | t1,                        v4, 10, 12000),
        ((np.uint64(5) << 56) | (t5 << 13) | t1,                                     v5, 10, 10000),
        ((np.uint64(6) << 56) | (c4 << 24) | (c3 << 16) | (c2 << 8) | c1,            v4, 12, 14000),
        ((np.uint64(7) << 56) | (p4 << 15) | (p3 << 10) | (p2 << 5) | p1,            v4, 12, 10000),
        ((np.uint64(8) << 56) | (s3 << 14) | (s2 << 7) | s1,                         v3, 12, 12000),
        ((np.uint64(9) << 56) | (l2 << 14) | (s2 << 7) | s1,                         v2, 12, 10000),
        ((np.uint64(10) << 56) | (dt0 << 26) | (t2 << 13) | t1,                      v2 & vd0, 10, 12000),
        ((np.uint64(11) << 56) | (dt0 << 16) | (c2 << 8) | c1,                       v2 & vd0, 12, 12000),
        ((np.uint64(12) << 56) | (dt1 << 16) | (c2 << 8) | c1,                       v2 & vd1, 12, 10000),
        ((np.uint64(14) << 56) | (c3 << 21) | (c2 << 13) | t1,                       v3, 12, 12000),
    ]


def build_flat_ctrl_stage2_tiers(ids, tok_to_cls, pos_tok, mh_bits, doc_top, for_train: bool):
    N = len(ids)
    u = ids.astype(np.uint64)
    c = tok_to_cls[ids].astype(np.uint64)
    bs0 = (mh_bits[ids, 4] - 128).astype(np.uint64)
    dt0 = doc_top[:, 0].astype(np.uint64)
    dt1 = doc_top[:, 1].astype(np.uint64)

    def sh(a, k):
        o = np.zeros(N, dtype=np.uint64)
        o[k:] = a[:-k]
        return o

    t1, t2, t3, t4 = sh(u, 1), sh(u, 2), sh(u, 3), sh(u, 4)
    c1, c2, c3 = sh(c, 1), sh(c, 2), sh(c, 3)
    s1, s2, s3 = sh(bs0, 1), sh(bs0, 2), sh(bs0, 3)

    v1 = np.ones(N, dtype=bool); v1[:1] = False
    v2 = np.ones(N, dtype=bool); v2[:2] = False
    v3 = np.ones(N, dtype=bool); v3[:3] = False
    v4 = np.ones(N, dtype=bool); v4[:4] = False
    vd0 = v1 & (dt0 < 128)
    vd1 = v1 & (dt1 < 128)

    spec = [
        ((np.uint64(61) << 56) | (t1 << 8),                             v1,        8,  20000),
        ((np.uint64(62) << 56) | (t2 << 21) | (t1 << 8),                v2,        8,  30000),
        ((np.uint64(63) << 56) | (t3 << 34) | (t2 << 21) | (t1 << 8),   v3,        8,  20000),
        ((np.uint64(64) << 56) | (t3 << 21) | (t1 << 8),                v3,       10,  18000),
        ((np.uint64(66) << 56) | (c2 << 21) | (t1 << 8),                v2,       10,  18000),
        ((np.uint64(67) << 56) | (t2 << 16) | (c1 << 8),                v2,       10,  18000),
        ((np.uint64(68) << 56) | (c3 << 24) | (c2 << 16) | (c1 << 8),   v3,       10,  18000),
        ((np.uint64(69) << 56) | (dt0 << 21) | (t1 << 8),               vd0,      10,  20000),
        ((np.uint64(71) << 56) | (s2 << 15) | (s1 << 8),                v2,       10,  16000),
    ]
    if for_train:
        return spec
    return [(k, v) for (k, v, _, _) in spec]


# ======================================================================================
# 6. PACKED CSR SAVE / LOAD & UNIFIED EVAL WRAPPER
# ======================================================================================

def pack_l1_sparse(banks, cs_rp, cs_ci, cs_vi8, bias_cls, w_echo_cls, bias_wrd, w_echo_wrd, total_kb, has_p2: int):
    return {
        "c_rp": banks[0][0], "c_ci": banks[0][1], "c_vi8": _q8(banks[0][2]),
        "mh1_rp": banks[1][0], "mh1_ci": banks[1][1], "mh1_vi8": _q8(banks[1][2]),
        "p2c_rp": banks[2][0], "p2c_ci": banks[2][1], "p2c_vi8": _q8(banks[2][2]),
        "w_rp": banks[3][0], "w_ci": banks[3][1], "w_vi8": _q8(banks[3][2]),
        "mh2_rp": banks[4][0], "mh2_ci": banks[4][1], "mh2_vi8": _q8(banks[4][2]),
        "ws_rp": banks[5][0], "ws_ci": banks[5][1], "ws_vi8": _q8(banks[5][2]),
        "p2w_rp": banks[6][0], "p2w_ci": banks[6][1], "p2w_vi8": _q8(banks[6][2]),
        "cs_rp": cs_rp, "cs_ci": cs_ci, "cs_vi8": cs_vi8,
        "bias_cls": bias_cls.astype(np.int32), "w_echo_cls": w_echo_cls.astype(np.int32),
        "bias_wrd": bias_wrd.astype(np.int32), "w_echo_wrd": w_echo_wrd.astype(np.int32),
        "total_kb": np.array([total_kb], dtype=np.float64),
        "has_p2": np.array([has_p2], dtype=np.int32),
    }


def load_l1_sparse(path: str) -> dict:
    d = np.load(path)
    out = {k: d[k] for k in d.files}
    out["total_kb_f"] = float(out["total_kb"][0])
    out["has_p2_i"] = int(out["has_p2"][0])
    return out


def eval_v24_model(
    lib24, va_ids, val_bytes, prep: dict, l1_sp: dict | None, l1_dense: dict | None,
    l1_has_p2: int, use_base_l1: int, is_flat_ctrl: int, mode_mask: int, use_dyn_wtop: int,
    res_is_sparse: int,
    va_lat: dict | None,
    va_c1_cids, va_c1_ccnt, va_c2_bkeys, va_c2_bcnt, ht_res,
    res_dense: dict | None = None, res_sparse: dict | None = None,
    bias_cls_res=None, bias_wrd_res=None,
    return_scores: bool = False,
):
    N_va = len(va_ids)
    V = len(prep["tok_to_cls"])
    C_cls = 256
    l1_is_sparse = 1 if (l1_sp is not None) else 0
    bias_cls = l1_sp["bias_cls"] if l1_is_sparse else l1_dense["bias_cls"]
    w_echo_cls = l1_sp["w_echo_cls"] if l1_is_sparse else l1_dense["w_echo_cls"]
    bias_wrd = l1_sp["bias_wrd"] if l1_is_sparse else l1_dense["bias_wrd"]
    w_echo_wrd = l1_sp["w_echo_wrd"] if l1_is_sparse else l1_dense["w_echo_wrd"]

    if bias_cls_res is None:
        bias_cls_res = np.zeros(C_cls, dtype=np.int32)
    if bias_wrd_res is None:
        bias_wrd_res = np.zeros(V, dtype=np.int32)

    y_cls_va = prep["tok_to_cls"][va_ids]
    out_wrd_off = np.zeros(N_va + 1, dtype=np.uint32)
    np.cumsum(prep["cls_sizes"][y_cls_va], out=out_wrd_off[1:])
    out_cls_scores = np.zeros((N_va, C_cls), dtype=np.int32)
    out_wrd_scores = np.zeros(int(out_wrd_off[-1]), dtype=np.int32)
    top1_cnt = ctypes.c_int32(0)
    top3_cnt = ctypes.c_int32(0)
    decode_ns = ctypes.c_uint64(0)

    def _g(d, k): return None if d is None else d.get(k, None)

    K_cls_max = prep["va_cids"].shape[1]
    K_wrd_max = prep["va_bkeys"].shape[1]
    K_p2c_max = prep["va_p2c_cids"].shape[1] if l1_has_p2 else 0
    K_p2w_max = prep["va_p2w_bkeys"].shape[1] if l1_has_p2 else 0
    E_max = prep["va_etok"].shape[1]
    K_c1_max = va_c1_cids.shape[1] if va_c1_cids is not None else 0
    K_c2_max = va_c2_bkeys.shape[1] if va_c2_bkeys is not None else 0

    lib24.eval_v24_causal_c(
        N_va, V, C_cls, K_cls_max, K_wrd_max, K_p2c_max, K_p2w_max, E_max, K_c1_max, K_c2_max,
        l1_is_sparse, l1_has_p2, res_is_sparse, use_base_l1, is_flat_ctrl, mode_mask, use_dyn_wtop,
        _ptr(va_ids, ctypes.c_uint16), _ptr(prep["mh_bits"], ctypes.c_uint8),
        _ptr(prep["tok_to_cls"], ctypes.c_uint8), _ptr(prep["tok_to_loc"], ctypes.c_uint8),
        _ptr(prep["cls_off"], ctypes.c_uint16), _ptr(prep["cls_members"], ctypes.c_uint16),
        _ptr(prep["va_cids"], ctypes.c_uint32), _ptr(prep["va_ccnt"], ctypes.c_uint8),
        _ptr(prep["va_bkeys"], ctypes.c_uint64), _ptr(prep["va_bcnt"], ctypes.c_uint8),
        _ptr(prep["ht1_k"], ctypes.c_uint64), _ptr(prep["ht1_v"], ctypes.c_uint32), ctypes.c_uint64(int(prep["ht1_mask"])),
        _ptr(prep["va_p2c_cids"] if l1_has_p2 else None, ctypes.c_uint32),
        _ptr(prep["va_p2c_ccnt"] if l1_has_p2 else None, ctypes.c_uint8),
        _ptr(prep["va_p2w_bkeys"] if l1_has_p2 else None, ctypes.c_uint64),
        _ptr(prep["va_p2w_bcnt"] if l1_has_p2 else None, ctypes.c_uint8),
        _ptr(prep["ht2_k"] if l1_has_p2 else None, ctypes.c_uint64),
        _ptr(prep["ht2_v"] if l1_has_p2 else None, ctypes.c_uint32),
        ctypes.c_uint64(int(prep["ht2_mask"]) if l1_has_p2 else 0),
        _ptr(prep["va_st_bits"], ctypes.c_uint8), _ptr(prep["va_st_cnt"], ctypes.c_uint8),
        _ptr(prep["va_etok"], ctypes.c_uint16), _ptr(prep["va_ech"], ctypes.c_uint8), _ptr(prep["va_ecnt"], ctypes.c_uint8),
        _ptr(_g(va_lat, "z"), ctypes.c_uint8), _ptr(_g(va_lat, "z_roll"), ctypes.c_uint8),
        _ptr(_g(va_lat, "z_rcnt"), ctypes.c_uint8), _ptr(_g(va_lat, "z_rtop"), ctypes.c_uint8),
        _ptr(_g(va_lat, "dyn"), ctypes.c_uint8),
        _ptr(va_c1_cids, ctypes.c_uint32), _ptr(va_c1_ccnt, ctypes.c_uint8),
        _ptr(va_c2_bkeys, ctypes.c_uint64), _ptr(va_c2_bcnt, ctypes.c_uint8),
        _ptr(ht_res[0] if ht_res else None, ctypes.c_uint64),
        _ptr(ht_res[1] if ht_res else None, ctypes.c_uint32),
        ctypes.c_uint64(int(ht_res[2]) if ht_res else 0),
        _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN,
        # L1 dense
        _ptr(_g(l1_dense, "W_cls_i8"), ctypes.c_int8), _ptr(_g(l1_dense, "W_mh1_i8"), ctypes.c_int8),
        _ptr(_g(l1_dense, "W_cls_st_i8"), ctypes.c_int8), _ptr(_g(l1_dense, "W_p2_cls_i8"), ctypes.c_int8),
        _ptr(_g(l1_dense, "W_wrd_i8"), ctypes.c_int8), _ptr(_g(l1_dense, "wrd_row_off"), ctypes.c_uint64),
        _ptr(_g(l1_dense, "W_mh2_i8"), ctypes.c_int8), _ptr(_g(l1_dense, "W_wrd_st_i8"), ctypes.c_int8),
        _ptr(_g(l1_dense, "W_p2_wrd_i8"), ctypes.c_int8), _ptr(_g(l1_dense, "p2w_row_off"), ctypes.c_uint64),
        # L1 sparse
        _ptr(_g(l1_sp, "c_rp"), ctypes.c_uint32), _ptr(_g(l1_sp, "c_ci"), ctypes.c_uint8), _ptr(_g(l1_sp, "c_vi8"), ctypes.c_int8),
        _ptr(_g(l1_sp, "mh1_rp"), ctypes.c_uint32), _ptr(_g(l1_sp, "mh1_ci"), ctypes.c_uint8), _ptr(_g(l1_sp, "mh1_vi8"), ctypes.c_int8),
        _ptr(_g(l1_sp, "cs_rp"), ctypes.c_uint32), _ptr(_g(l1_sp, "cs_ci"), ctypes.c_uint8), _ptr(_g(l1_sp, "cs_vi8"), ctypes.c_int8),
        _ptr(_g(l1_sp, "p2c_rp"), ctypes.c_uint32), _ptr(_g(l1_sp, "p2c_ci"), ctypes.c_uint8), _ptr(_g(l1_sp, "p2c_vi8"), ctypes.c_int8),
        _ptr(_g(l1_sp, "w_rp"), ctypes.c_uint32), _ptr(_g(l1_sp, "w_ci"), ctypes.c_uint8), _ptr(_g(l1_sp, "w_vi8"), ctypes.c_int8),
        _ptr(_g(l1_sp, "mh2_rp"), ctypes.c_uint32), _ptr(_g(l1_sp, "mh2_ci"), ctypes.c_uint8), _ptr(_g(l1_sp, "mh2_vi8"), ctypes.c_int8),
        _ptr(_g(l1_sp, "ws_rp"), ctypes.c_uint32), _ptr(_g(l1_sp, "ws_ci"), ctypes.c_uint8), _ptr(_g(l1_sp, "ws_vi8"), ctypes.c_int8),
        _ptr(_g(l1_sp, "p2w_rp"), ctypes.c_uint32), _ptr(_g(l1_sp, "p2w_ci"), ctypes.c_uint8), _ptr(_g(l1_sp, "p2w_vi8"), ctypes.c_int8),
        _ptr(bias_cls, ctypes.c_int32), _ptr(w_echo_cls, ctypes.c_int32),
        _ptr(bias_wrd, ctypes.c_int32), _ptr(w_echo_wrd, ctypes.c_int32),
        # Residual dense
        _ptr(_g(res_dense, "W_pos1_i8"), ctypes.c_int8), _ptr(_g(res_dense, "W_c1_i8"), ctypes.c_int8),
        _ptr(_g(res_dense, "W_pos2_i8"), ctypes.c_int8), _ptr(_g(res_dense, "W_c2_i8"), ctypes.c_int8),
        _ptr(_g(res_dense, "c2_row_off"), ctypes.c_uint64),
        # Residual sparse
        _ptr(_g(res_sparse, "p1_rp"), ctypes.c_uint32), _ptr(_g(res_sparse, "p1_ci"), ctypes.c_uint8), _ptr(_g(res_sparse, "p1_vi8"), ctypes.c_int8),
        _ptr(_g(res_sparse, "c1_rp"), ctypes.c_uint32), _ptr(_g(res_sparse, "c1_ci"), ctypes.c_uint8), _ptr(_g(res_sparse, "c1_vi8"), ctypes.c_int8),
        _ptr(_g(res_sparse, "p2_rp"), ctypes.c_uint32), _ptr(_g(res_sparse, "p2_ci"), ctypes.c_uint8), _ptr(_g(res_sparse, "p2_vi8"), ctypes.c_int8),
        _ptr(_g(res_sparse, "c2_rp"), ctypes.c_uint32), _ptr(_g(res_sparse, "c2_ci"), ctypes.c_uint8), _ptr(_g(res_sparse, "c2_vi8"), ctypes.c_int8),
        _ptr(bias_cls_res, ctypes.c_int32), _ptr(bias_wrd_res, ctypes.c_int32),
        _ptr(out_cls_scores, ctypes.c_int32), _ptr(out_wrd_scores, ctypes.c_int32), _ptr(out_wrd_off, ctypes.c_uint32),
        ctypes.byref(top1_cnt), ctypes.byref(top3_cnt), ctypes.byref(decode_ns),
    )

    bpb_96, bpb_cal, bpb_c, bpb_w, tau_c, tau_w, cls_top1 = compute_exact_chain_rule_bpb(
        out_cls_scores, out_wrd_scores, out_wrd_off, va_ids,
        prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"], val_bytes,
    )
    res = {
        "bpb_96": bpb_96, "bpb_cal": bpb_cal, "bpb_c": bpb_c, "bpb_w": bpb_w,
        "tau_c": tau_c, "tau_w": tau_w, "cls_top1": cls_top1,
        "top1": top1_cnt.value / float(N_va - 1) * 100.0,
        "top3": top3_cnt.value / float(N_va - 1) * 100.0,
        "us_tok": (decode_ns.value / 1000.0) / float(N_va - 1),
    }
    if return_scores:
        res["cls_scores"] = out_cls_scores
        res["wrd_scores"] = out_wrd_scores
        res["wrd_off"] = out_wrd_off
    return res


def per_token_bits(cls_scores, wrd_scores, wrd_off, ids, tok_to_cls, tok_to_loc, cls_sizes, tau_c=96.0, tau_w=96.0):
    """Exact per-token lossless NLL in bits (using natural tau=96 or calibrated tau_c/tau_w)."""
    N = len(ids)
    bits = np.zeros(N, dtype=np.float64)
    c_sc = cls_scores[1:].astype(np.float64) / float(tau_c)
    c_sc -= c_sc.max(axis=1, keepdims=True)
    y_c = tok_to_cls[ids[1:]]
    y_m = tok_to_loc[ids[1:]]
    lse_c = np.log(np.exp(c_sc).sum(axis=1))
    nll_c = lse_c - c_sc[np.arange(N - 1), y_c]
    nll_w = np.zeros(N - 1, dtype=np.float64)
    for i in range(N - 1):
        mc = int(cls_sizes[y_c[i]])
        if mc > 1:
            o0, o1 = int(wrd_off[i + 1]), int(wrd_off[i + 2])
            ws = wrd_scores[o0:o1].astype(np.float64) / float(tau_w)
            ws -= ws.max()
            nll_w[i] = math.log(float(np.exp(ws).sum())) - float(ws[y_m[i]])
    bits[1:] = (nll_c + nll_w) / math.log(2.0)
    return bits


# ======================================================================================
# 7. STAGE 1: PREP DETERMINISTIC WT2 + EXACT FLAT L1 BASELINES (4 MB, 8 MB, P1-8 MB)
# ======================================================================================

def load_or_build_prep(lib19, lib24, tr_ids, va_ids, V, vocab, b2):
    if os.path.exists(CKPT_PREP):
        t0 = time.time()
        d = np.load(CKPT_PREP)
        prep = {k: d[k] for k in d.files}
        prep["ht1_k"], prep["ht1_v"], prep["ht1_mask"] = build_ht_v24_py(lib24, prep["wrd_keys"])
        prep["ht2_k"], prep["ht2_v"], prep["ht2_mask"] = build_ht_v24_py(lib24, prep["p2w_keys"])
        prep["ht1_v19_k"], prep["ht1_v19_v"], prep["ht1_v19_mask"] = build_ht(lib19, prep["wrd_keys"])
        prep["ht2_v19_k"], prep["ht2_v19_v"], prep["ht2_v19_mask"] = build_ht(lib19, prep["p2w_keys"])
        prep["overhead_kb"] = float(prep["overhead_kb_arr"][0])
        prep["nl_id"] = int(prep["nl_id_arr"][0])
        print(f"  Loaded cached WT2 v24 prep <- {CKPT_PREP} in {time.time() - t0:.1f}s")
        return prep

    t0 = time.time()
    (
        tok_to_cls, tok_to_loc, cls_off, cls_members, cls_sizes,
        pos_tok, topic_tok, parity_toks, rare_tok, nl_id,
    ) = build_v15_concept_hierarchy(tr_ids, V, vocab, n_singletons=24, max_cls_size=52, verbose=False)
    mh_bits, is_glue, _ = build_v19_multihot_codes(tr_ids, V, vocab, verbose=False)

    E_max = 16
    def _ext(ids_arr):
        L = len(ids_arr)
        st_bits = np.zeros((L, 12), dtype=np.uint8)
        st_cnt  = np.zeros(L, dtype=np.uint8)
        doc_top = np.zeros((L, 2), dtype=np.uint8)
        toptop  = np.zeros(L, dtype=np.uint8)
        etok    = np.zeros((L, E_max), dtype=np.uint16)
        ech     = np.zeros((L, E_max), dtype=np.uint8)
        ecnt    = np.zeros(L, dtype=np.uint8)
        lib19.extract_v19_multihot_state_and_cache(
            L, E_max,
            _ptr(ids_arr, ctypes.c_uint16), _ptr(pos_tok, ctypes.c_uint8),
            _ptr(topic_tok, ctypes.c_uint8), _ptr(tok_to_cls, ctypes.c_uint8),
            _ptr(mh_bits, ctypes.c_uint8), _ptr(is_glue, ctypes.c_uint8),
            _ptr(parity_toks, ctypes.c_uint16), _ptr(rare_tok, ctypes.c_uint8),
            ctypes.c_uint16(int(nl_id)),
            _ptr(st_bits, ctypes.c_uint8), _ptr(st_cnt, ctypes.c_uint8),
            _ptr(doc_top, ctypes.c_uint8), _ptr(toptop, ctypes.c_uint8),
            _ptr(etok, ctypes.c_uint16), _ptr(ech, ctypes.c_uint8), _ptr(ecnt, ctypes.c_uint8),
        )
        return st_bits, st_cnt, doc_top, toptop, etok, ech, ecnt

    tr_st_bits, tr_st_cnt, tr_doc_top, tr_toptop, tr_etok, tr_ech, tr_ecnt = _ext(tr_ids)
    va_st_bits, va_st_cnt, va_doc_top, va_toptop, va_etok, va_ech, va_ecnt = _ext(va_ids)

    tr_s1 = compute_stage1_tier_keys(tr_ids, tok_to_cls, pos_tok, tr_toptop, scale_mult=1)
    va_s1 = compute_stage1_tier_keys(va_ids, tok_to_cls, pos_tok, va_toptop, scale_mult=1)
    cls_keys, cls_hits, n_C_cls, tr_cids, tr_ccnt, va_cids, va_ccnt = build_stage1_tables(tr_s1, va_s1)

    # Identify raw local-prior clauses (Tiers 1=t1, 2=t2&t1, 6=c1) with 0 extra bytes of model storage
    tier_tags = (cls_keys >> np.uint64(56)).astype(np.uint8)
    cid_is_local = np.isin(tier_tags, [1, 2, 6]).astype(np.uint8)

    tr_s2 = compute_stage2_base_tiers(tr_ids, tok_to_cls, pos_tok, tr_toptop, scale_mult=1)
    va_s2 = compute_stage2_base_tiers(va_ids, tok_to_cls, pos_tok, va_toptop, scale_mult=1)
    (
        wrd_keys, wrd_hits, wrd_cls, wrd_row_off, n_C_wrd,
        tr_wids, tr_wcnt, va_wids, va_wcnt, va_bkeys, va_bcnt,
    ) = build_stage2_tables(tr_s2, va_s2, tok_to_cls[tr_ids], tok_to_cls[va_ids], cls_sizes)

    # Audit Pass-1 surprise to rebuild deterministic Pass-2 split tables (100% identical to v19!)
    p1 = np.load("/tmp/v19_wt2_pass1.npz")
    p2 = np.load("/tmp/v19_wt2_pass2.npz")
    tr_surp1 = np.zeros(len(tr_ids), dtype=np.uint16)
    tr_surp2 = np.zeros(len(tr_ids), dtype=np.uint16)
    W_cls_i8 = _q8(p1["W_cls"]); W_mh1_i8 = _q8(p1["W_mh1"]); W_cls_st_i8 = _q8(p1["W_cls_st"])
    W_wrd_i8 = _q8(p1["W_wrd"]); W_mh2_i8 = _q8(p1["W_mh2"]); W_wrd_st_i8 = _q8(p1["W_wrd_st"])
    lib19.audit_v19_pass1_surprise(
        len(tr_ids), V, 256, tr_cids.shape[1], tr_wids.shape[1], E_max,
        _ptr(tr_ids, ctypes.c_uint16), _ptr(mh_bits, ctypes.c_uint8),
        _ptr(tok_to_cls, ctypes.c_uint8), _ptr(tok_to_loc, ctypes.c_uint8), _ptr(cls_off, ctypes.c_uint16),
        _ptr(tr_cids, ctypes.c_uint32), _ptr(tr_ccnt, ctypes.c_uint8),
        _ptr(tr_wids, ctypes.c_uint32), _ptr(tr_wcnt, ctypes.c_uint8), _ptr(wrd_row_off, ctypes.c_uint64),
        _ptr(tr_st_bits, ctypes.c_uint8), _ptr(tr_st_cnt, ctypes.c_uint8),
        _ptr(tr_etok, ctypes.c_uint16), _ptr(tr_ech, ctypes.c_uint8), _ptr(tr_ecnt, ctypes.c_uint8),
        _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN, _ptr(LOG2_Q16_LUT, ctypes.c_uint16),
        _ptr(W_cls_i8, ctypes.c_int8), _ptr(W_mh1_i8, ctypes.c_int8), _ptr(W_cls_st_i8, ctypes.c_int8),
        _ptr(p1["bias_cls"], ctypes.c_int32), _ptr(p1["w_echo_cls"], ctypes.c_int32),
        _ptr(W_wrd_i8, ctypes.c_int8), _ptr(W_mh2_i8, ctypes.c_int8), _ptr(W_wrd_st_i8, ctypes.c_int8),
        _ptr(p1["bias_wrd"], ctypes.c_int32), _ptr(p1["w_echo_wrd"], ctypes.c_int32),
        _ptr(tr_surp1, ctypes.c_uint16), _ptr(tr_surp2, ctypes.c_uint16),
    )
    p2_tbl = build_v19_pass2_error_splits(
        lib19, tr_ids, va_ids, mh_bits, tok_to_cls, cls_sizes, tr_doc_top, va_doc_top,
        tr_surp1, tr_surp2, scale_mult=1, verbose=False,
    )
    assert p2_tbl["n_C_p2c"] == p2["W_p2_cls"].shape[0], "Mismatch in deterministic p2c count!"
    assert int(p2_tbl["p2w_row_off"][-1]) == len(p2["W_p2_wrd"]), "Mismatch in deterministic p2w cells!"

    vocab_bytes = sum(len(s.encode("utf-8")) + 1 for s in vocab) + len(b2["merges"]) * 4
    overhead_kb = (vocab_bytes + V * 6 + 257 * 2 + 256 * 2 + V * 2 + V * 8) / 1024.0

    prep_save = {
        "tok_to_cls": tok_to_cls, "tok_to_loc": tok_to_loc,
        "cls_off": cls_off, "cls_members": cls_members, "cls_sizes": cls_sizes,
        "pos_tok": pos_tok, "topic_tok": topic_tok, "parity_toks": parity_toks,
        "rare_tok": rare_tok, "mh_bits": mh_bits, "is_glue": is_glue,
        "cid_is_local": cid_is_local,
        "tr_st_bits": tr_st_bits, "tr_st_cnt": tr_st_cnt, "tr_doc_top": tr_doc_top,
        "va_st_bits": va_st_bits, "va_st_cnt": va_st_cnt, "va_doc_top": va_doc_top,
        "tr_etok": tr_etok, "tr_ech": tr_ech, "tr_ecnt": tr_ecnt,
        "va_etok": va_etok, "va_ech": va_ech, "va_ecnt": va_ecnt,
        "cls_keys": cls_keys, "cls_hits": cls_hits,
        "tr_cids": tr_cids, "tr_ccnt": tr_ccnt, "va_cids": va_cids, "va_ccnt": va_ccnt,
        "wrd_keys": wrd_keys, "wrd_hits": wrd_hits, "wrd_row_off": wrd_row_off,
        "tr_wids": tr_wids, "tr_wcnt": tr_wcnt, "va_wids": va_wids, "va_wcnt": va_wcnt,
        "va_bkeys": va_bkeys, "va_bcnt": va_bcnt,
        "p2c_keys": p2_tbl["p2c_keys"], "p2c_hits": p2_tbl["p2c_hits"],
        "tr_p2c_cids": p2_tbl["tr_p2c_cids"], "tr_p2c_ccnt": p2_tbl["tr_p2c_ccnt"],
        "va_p2c_cids": p2_tbl["va_p2c_cids"], "va_p2c_ccnt": p2_tbl["va_p2c_ccnt"],
        "p2w_keys": p2_tbl["p2w_keys"], "p2w_hits": p2_tbl["p2w_hits"], "p2w_row_off": p2_tbl["p2w_row_off"],
        "tr_p2w_cids": p2_tbl["tr_p2w_cids"], "tr_p2w_ccnt": p2_tbl["tr_p2w_ccnt"],
        "va_p2w_cids": p2_tbl["va_p2w_cids"], "va_p2w_ccnt": p2_tbl["va_p2w_ccnt"],
        "va_p2w_bkeys": p2_tbl["va_p2w_bkeys"], "va_p2w_bcnt": p2_tbl["va_p2w_bcnt"],
        "overhead_kb_arr": np.array([overhead_kb], dtype=np.float64),
        "nl_id_arr": np.array([int(nl_id)], dtype=np.int32),
    }
    np.savez(CKPT_PREP, **prep_save)
    prep_save["ht1_k"], prep_save["ht1_v"], prep_save["ht1_mask"] = build_ht_v24_py(lib24, wrd_keys)
    prep_save["ht2_k"], prep_save["ht2_v"], prep_save["ht2_mask"] = build_ht_v24_py(lib24, p2_tbl["p2w_keys"])
    prep_save["ht1_v19_k"], prep_save["ht1_v19_v"], prep_save["ht1_v19_mask"] = build_ht(lib19, wrd_keys)
    prep_save["ht2_v19_k"], prep_save["ht2_v19_v"], prep_save["ht2_v19_mask"] = build_ht(lib19, p2_tbl["p2w_keys"])
    prep_save["overhead_kb"] = overhead_kb
    prep_save["nl_id"] = int(nl_id)
    print(f"  Built & cached WT2 v24 prep -> {CKPT_PREP} in {time.time() - t0:.1f}s (overhead={overhead_kb:.1f} KB)")
    return prep_save


def run_stage_prep_l1(lib19, lib24, tr_ids, va_ids, val_bytes, V, vocab, b2):
    print("\n" + "=" * 114)
    print("STAGE 1 — BUILDING & VERIFYING EQUAL-BYTE FLAT L1 BASELINES (4.00 MB FROZEN L1, 8.00 MB FLAT P1 & P1+P2)")
    print("=" * 114)
    prep = load_or_build_prep(lib19, lib24, tr_ids, va_ids, V, vocab, b2)
    p1 = np.load("/tmp/v19_wt2_pass1.npz")
    p2 = np.load("/tmp/v19_wt2_pass2.npz")
    N_tr = len(tr_ids)
    echo_cls_cap = np.array([288, 224, 160, 128, 128], dtype=np.int32)
    echo_wrd_cap = np.array([384, 288, 192, 160, 192], dtype=np.int32)
    w_clamp = 508
    overhead_kb = prep["overhead_kb"]

    def _prune_and_recalib(name, budget_mb, use_p2: int, out_path: str, seed_base: int):
        t0 = time.time()
        pool = prepare_v19_prune_pool(
            p1["W_cls"], p1["W_mh1"], p1["W_cls_st"], prep["cls_hits"],
            p1["W_wrd"], prep["wrd_row_off"], prep["wrd_hits"], p1["W_mh2"], p1["W_wrd_st"],
            p2["W_p2_cls"] if use_p2 else None, prep["p2c_hits"] if use_p2 else None,
            p2["W_p2_wrd"] if use_p2 else None, prep["p2w_row_off"] if use_p2 else None,
            prep["p2w_hits"] if use_p2 else None,
            prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_members"],
            max_budget_kb=budget_mb * 1024.0, overhead_kb=overhead_kb,
        )
        banks, cs_rp, cs_ci, cs_val, total_kb, nnz_by = prune_v19_from_pool(pool, budget_mb * 1024.0, overhead_kb)
        bc = p1["bias_cls"].copy(); wec = p1["w_echo_cls"].copy()
        bw = p1["bias_wrd"].copy(); wew = p1["w_echo_wrd"].copy()

        # 1-epoch annealed Joint Sparse Masked Recalibration (exact v19 recipe!)
        rng = np.random.default_rng(seed_base)
        perm = rng.permutation(N_tr).astype(np.uint32)
        half = N_tr // 2
        for hi, (p_slice, st_step, mh_st, sc_st) in enumerate([(perm[:half], 2, 2, 2), (perm[half:], 1, 1, 1)]):
            lib19.recalib_epoch_v19_sparse(
                len(p_slice), 256, prep["tr_cids"].shape[1], prep["tr_wids"].shape[1],
                prep["tr_p2c_cids"].shape[1] if use_p2 else 0, prep["tr_p2w_cids"].shape[1] if use_p2 else 0, 16,
                _ptr(p_slice, ctypes.c_uint32), _ptr(tr_ids, ctypes.c_uint16), _ptr(prep["mh_bits"], ctypes.c_uint8),
                _ptr(prep["tok_to_cls"], ctypes.c_uint8), _ptr(prep["tok_to_loc"], ctypes.c_uint8),
                _ptr(prep["cls_off"], ctypes.c_uint16),
                _ptr(prep["tr_cids"], ctypes.c_uint32), _ptr(prep["tr_ccnt"], ctypes.c_uint8),
                _ptr(prep["tr_wids"], ctypes.c_uint32), _ptr(prep["tr_wcnt"], ctypes.c_uint8),
                _ptr(prep["tr_p2c_cids"] if use_p2 else None, ctypes.c_uint32),
                _ptr(prep["tr_p2c_ccnt"] if use_p2 else None, ctypes.c_uint8),
                _ptr(prep["tr_p2w_cids"] if use_p2 else None, ctypes.c_uint32),
                _ptr(prep["tr_p2w_ccnt"] if use_p2 else None, ctypes.c_uint8),
                _ptr(prep["tr_st_bits"], ctypes.c_uint8), _ptr(prep["tr_st_cnt"], ctypes.c_uint8),
                _ptr(prep["tr_etok"], ctypes.c_uint16), _ptr(prep["tr_ech"], ctypes.c_uint8), _ptr(prep["tr_ecnt"], ctypes.c_uint8),
                _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN,
                _ptr(banks[0][0], ctypes.c_uint32), _ptr(banks[0][1], ctypes.c_uint8), _ptr(banks[0][2], ctypes.c_int16),
                _ptr(banks[1][0], ctypes.c_uint32), _ptr(banks[1][1], ctypes.c_uint8), _ptr(banks[1][2], ctypes.c_int16),
                _ptr(cs_rp, ctypes.c_uint32), _ptr(cs_ci, ctypes.c_uint8), _ptr(cs_val, ctypes.c_int16),
                _ptr(banks[2][0], ctypes.c_uint32), _ptr(banks[2][1], ctypes.c_uint8), _ptr(banks[2][2], ctypes.c_int16),
                _ptr(bc, ctypes.c_int32), _ptr(wec, ctypes.c_int32), _ptr(echo_cls_cap, ctypes.c_int32),
                _ptr(banks[3][0], ctypes.c_uint32), _ptr(banks[3][1], ctypes.c_uint8), _ptr(banks[3][2], ctypes.c_int16),
                _ptr(banks[4][0], ctypes.c_uint32), _ptr(banks[4][1], ctypes.c_uint8), _ptr(banks[4][2], ctypes.c_int16),
                _ptr(banks[5][0], ctypes.c_uint32), _ptr(banks[5][1], ctypes.c_uint8), _ptr(banks[5][2], ctypes.c_int16),
                _ptr(banks[6][0], ctypes.c_uint32), _ptr(banks[6][1], ctypes.c_uint8), _ptr(banks[6][2], ctypes.c_int16),
                _ptr(bw, ctypes.c_int32), _ptr(wew, ctypes.c_int32), _ptr(echo_wrd_cap, ctypes.c_int32),
                sc_st, sc_st, mh_st, st_step, 1, w_clamp, ctypes.c_uint64(seed_base + 100 + hi),
            )
        packed = pack_l1_sparse(banks, cs_rp, cs_ci, _q8(cs_val), bc, wec, bw, wew, total_kb, use_p2)
        np.savez(out_path, **packed)
        p2_va = {
            "va_p2c_cids": prep["va_p2c_cids"], "va_p2c_ccnt": prep["va_p2c_ccnt"],
            "va_p2w_cids": prep["va_p2w_cids"], "va_p2w_ccnt": prep["va_p2w_ccnt"],
            "va_p2w_bkeys": prep["va_p2w_bkeys"], "va_p2w_bcnt": prep["va_p2w_bcnt"],
        } if use_p2 else None
        ev = evaluate_v19(
            lib19, va_ids, val_bytes, prep["mh_bits"],
            prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_off"], prep["cls_members"], prep["cls_sizes"],
            prep["va_cids"], prep["va_ccnt"], prep["va_wids"], prep["va_wcnt"], prep["va_bkeys"], prep["va_bcnt"],
            prep["ht1_v19_k"], prep["ht1_v19_v"], prep["ht1_v19_mask"],
            prep["va_st_bits"], prep["va_st_cnt"], prep["va_etok"], prep["va_ech"], prep["va_ecnt"],
            bc, wec, bw, wew,
            is_sparse=1, has_p2=use_p2, p2_va=p2_va,
            ht2=(prep["ht2_v19_k"], prep["ht2_v19_v"], prep["ht2_v19_mask"]) if use_p2 else None,
            sparse=packed,
        )
        print(
            f"  [{name:<34s}] Exact={total_kb/1024.0:.2f} MB ({total_kb:.1f} KB) | "
            f"Val-100KB BPB={ev['bpb_cal']:.3f} (nat96={ev['bpb_96']:.3f} | Cls={ev['bpb_c']:.3f} + Wrd={ev['bpb_w']:.3f}) | "
            f"T1={ev['top1']:.2f}% T3={ev['top3']:.2f}% | {ev['us_tok']:.2f} us/tok | {time.time()-t0:.1f}s"
        )
        return ev

    _prune_and_recalib("Flat L1 Base (v19 P1+P2, 4.00 MB)", 4.0, 1, CKPT_L1_4MB, 7040)
    _prune_and_recalib("Flat L1 Pass-1 Only (8.00 MB)",     8.0, 0, CKPT_L1_P1_8MB, 7080)
    _prune_and_recalib("Flat L1 Joint v19 (P1+P2, 8.00 MB)", 8.0, 1, CKPT_L1_8MB, 7081)


# ======================================================================================
# 8. STAGE 2: FROZEN 4.00 MB L1 LATENT EXTRACTION & 2.75 KB POPCOUNT CODEBOOKS
# ======================================================================================

def run_stage_latents(lib19, lib24, tr_ids, va_ids, val_bytes, V, vocab, b2):
    print("\n" + "=" * 114)
    print("STAGE 2 — EXTRACTING FROZEN 4.00 MB L1 CAUSAL PASS & 128-BIT K-HOT LATENT STREAM (ZERO FLOATS)")
    print("=" * 114)
    prep = load_or_build_prep(lib19, lib24, tr_ids, va_ids, V, vocab, b2)
    l1 = load_l1_sparse(CKPT_L1_4MB)
    N_tr, N_va = len(tr_ids), len(va_ids)

    def _run_l1_pass(ids_arr, split_tag, save_mmaps: bool):
        L = len(ids_arr)
        yc = prep["tok_to_cls"][ids_arr]
        w_off = np.zeros(L + 1, dtype=np.uint32)
        np.cumsum(prep["cls_sizes"][yc], out=w_off[1:])
        tot_w = int(w_off[-1])

        if save_mmaps:
            base_cls = np.lib.format.open_memmap(MMAP_TR_CLS_4MB, mode="w+", dtype=np.int16, shape=(L, 256))
            base_wrd = np.lib.format.open_memmap(MMAP_TR_WRD_4MB, mode="w+", dtype=np.int16, shape=(tot_w,))
        else:
            base_cls = np.zeros((L, 256), dtype=np.int16)
            base_wrd = np.zeros(tot_w, dtype=np.int16)

        surp1 = np.zeros(L, dtype=np.uint16)
        surp2 = np.zeros(L, dtype=np.uint16)
        m_full = np.zeros((L, 4), dtype=np.uint64)
        m_ctx  = np.zeros((L, 4), dtype=np.uint64)
        m_p2   = np.zeros((L, 4), dtype=np.uint64)
        p_top  = np.zeros((L, 4), dtype=np.uint8)
        dyn    = np.zeros((L, 2), dtype=np.uint8)
        w_top  = np.zeros((L, 2), dtype=np.uint8)

        pre = "tr" if split_tag == "Train" else "va"
        t0 = time.time()
        lib24.extract_l1_pass_and_masks_c(
            L, V, 256, prep[f"{pre}_cids"].shape[1], prep[f"{pre}_wids"].shape[1],
            prep[f"{pre}_p2c_cids"].shape[1], prep[f"{pre}_p2w_cids"].shape[1], 16,
            1, 1,
            _ptr(ids_arr, ctypes.c_uint16), _ptr(prep["mh_bits"], ctypes.c_uint8),
            _ptr(prep["tok_to_cls"], ctypes.c_uint8), _ptr(prep["tok_to_loc"], ctypes.c_uint8),
            _ptr(prep["cls_off"], ctypes.c_uint16), _ptr(prep["cid_is_local"], ctypes.c_uint8),
            _ptr(prep[f"{pre}_cids"], ctypes.c_uint32), _ptr(prep[f"{pre}_ccnt"], ctypes.c_uint8),
            _ptr(prep[f"{pre}_wids"], ctypes.c_uint32), _ptr(prep[f"{pre}_wcnt"], ctypes.c_uint8),
            _ptr(prep[f"{pre}_p2c_cids"], ctypes.c_uint32), _ptr(prep[f"{pre}_p2c_ccnt"], ctypes.c_uint8),
            _ptr(prep[f"{pre}_p2w_cids"], ctypes.c_uint32), _ptr(prep[f"{pre}_p2w_ccnt"], ctypes.c_uint8),
            _ptr(prep[f"{pre}_st_bits"], ctypes.c_uint8), _ptr(prep[f"{pre}_st_cnt"], ctypes.c_uint8),
            _ptr(prep[f"{pre}_etok"], ctypes.c_uint16), _ptr(prep[f"{pre}_ech"], ctypes.c_uint8), _ptr(prep[f"{pre}_ecnt"], ctypes.c_uint8),
            _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN, _ptr(LOG2_Q16_LUT, ctypes.c_uint16),
            None, None, None, None, None, None, None, None, None, None,
            _ptr(l1["c_rp"], ctypes.c_uint32), _ptr(l1["c_ci"], ctypes.c_uint8), _ptr(l1["c_vi8"], ctypes.c_int8),
            _ptr(l1["mh1_rp"], ctypes.c_uint32), _ptr(l1["mh1_ci"], ctypes.c_uint8), _ptr(l1["mh1_vi8"], ctypes.c_int8),
            _ptr(l1["cs_rp"], ctypes.c_uint32), _ptr(l1["cs_ci"], ctypes.c_uint8), _ptr(l1["cs_vi8"], ctypes.c_int8),
            _ptr(l1["p2c_rp"], ctypes.c_uint32), _ptr(l1["p2c_ci"], ctypes.c_uint8), _ptr(l1["p2c_vi8"], ctypes.c_int8),
            _ptr(l1["w_rp"], ctypes.c_uint32), _ptr(l1["w_ci"], ctypes.c_uint8), _ptr(l1["w_vi8"], ctypes.c_int8),
            _ptr(l1["mh2_rp"], ctypes.c_uint32), _ptr(l1["mh2_ci"], ctypes.c_uint8), _ptr(l1["mh2_vi8"], ctypes.c_int8),
            _ptr(l1["ws_rp"], ctypes.c_uint32), _ptr(l1["ws_ci"], ctypes.c_uint8), _ptr(l1["ws_vi8"], ctypes.c_int8),
            _ptr(l1["p2w_rp"], ctypes.c_uint32), _ptr(l1["p2w_ci"], ctypes.c_uint8), _ptr(l1["p2w_vi8"], ctypes.c_int8),
            _ptr(l1["bias_cls"], ctypes.c_int32), _ptr(l1["w_echo_cls"], ctypes.c_int32),
            _ptr(l1["bias_wrd"], ctypes.c_int32), _ptr(l1["w_echo_wrd"], ctypes.c_int32),
            _ptr(base_cls, ctypes.c_int16), _ptr(base_wrd, ctypes.c_int16), _ptr(w_off, ctypes.c_uint32),
            _ptr(surp1, ctypes.c_uint16), _ptr(surp2, ctypes.c_uint16),
            _ptr(m_full, ctypes.c_uint64), _ptr(m_ctx, ctypes.c_uint64), _ptr(m_p2, ctypes.c_uint64),
            _ptr(p_top, ctypes.c_uint8), _ptr(dyn, ctypes.c_uint8), _ptr(w_top, ctypes.c_uint8),
        )
        dt = time.time() - t0
        if save_mmaps:
            base_cls.flush()
            base_wrd.flush()
        print(f"  Frozen 4.00 MB L1 Pass [{split_tag:5s}]: {L:,} toks in {dt:.1f}s ({L/dt:,.0f} tok/s) | "
              f"Mean Surp: S1={surp1[1:].mean()/100.0:.2f}b, S2={surp2[1:].mean()/100.0:.2f}b")
        return w_off, base_cls, base_wrd, surp1, surp2, m_full, m_ctx, m_p2, p_top, dyn, w_top

    tr_woff, _, _, tr_s1, tr_s2, tr_mf, tr_mc, tr_mp2, tr_ptop, tr_dyn, tr_wtop = _run_l1_pass(tr_ids, "Train", save_mmaps=True)
    va_woff, va_bcls, va_bwrd, va_s1, va_s2, va_mf, va_mc, va_mp2, va_ptop, va_dyn, va_wtop = _run_l1_pass(va_ids, "Val", save_mmaps=False)

    # Bit-exact verification against libtsetlin_v24 causal eval (with zero L2 residual) & v19!
    b96, bcal, bc_b, bw_b, _, _, ct1 = compute_exact_chain_rule_bpb(
        va_bcls.astype(np.int32), va_bwrd.astype(np.int32), va_woff,
        va_ids, prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"], val_bytes,
    )
    print(f"  [BIT-EXACT CHECK] Frozen 4.00 MB L1 Cached Val BPB = {bcal:.3f} (nat96={b96:.3f} | Cls={bc_b:.3f} + Wrd={bw_b:.3f} | ClsT1={ct1:.2f}%)")

    # Build 2.75 KB Unsupervised Pure-Integer Popcount Codebooks STRICTLY on Train!
    t_cb = time.time()
    rng = np.random.default_rng(2401)

    # Stratified sample 24,000 masks balanced across p1 (max 150 per top-1 class) so all modes are represented!
    def _strat_sample(masks, keys_u8, target_n=24000, require_nz=False):
        sel = []
        valid_nz = (masks.any(axis=1)) if require_nz else np.ones(len(masks), dtype=bool)
        valid_nz[0] = False
        per_cls = max(1, target_n // 200)
        for c in range(256):
            idx = np.where(valid_nz & (keys_u8 == c))[0]
            if len(idx) == 0:
                continue
            take = min(len(idx), per_cls)
            sel.append(rng.choice(idx, size=take, replace=False))
        out = np.concatenate(sel)
        if len(out) > target_n:
            out = rng.choice(out, size=target_n, replace=False)
        elif len(out) < target_n:
            rem = np.where(valid_nz)[0]
            extra = rng.choice(rem, size=min(len(rem), target_n - len(out)), replace=False)
            out = np.concatenate([out, extra])
        return masks[out]

    samp_A = _strat_sample(tr_mf, tr_ptop[:, 0], 24000, require_nz=True)
    samp_B = _strat_sample(tr_mc, tr_ptop[:, 2], 24000, require_nz=True)
    samp_D = _strat_sample(tr_mp2, tr_ptop[:, 0], 20000, require_nz=True)

    proto_A = popcnt_kmedoids_256(samp_A, 32, seed=2411, n_iters=8)
    proto_B = popcnt_kmedoids_256(samp_B, 32, seed=2412, n_iters=8)
    proto_Dsplit = popcnt_kmedoids_256(samp_D, 15, seed=2413, n_iters=8)

    # Macro-role 16 clusters over the 256 concept classes (from Train mean mask_full per p1)
    cls_sig = np.zeros((256, 4), dtype=np.uint64)
    for c in range(256):
        idx = np.where(tr_ptop[1:, 0] == c)[0] + 1
        if len(idx) == 0:
            cls_sig[c, c >> 6] = np.uint64(1) << np.uint64(c & 63)
            continue
        if len(idx) > 256:
            idx = rng.choice(idx, size=256, replace=False)
        bits_c = np.unpackbits(tr_mf[idx].view(np.uint8).reshape(len(idx), 32), axis=1, bitorder="little").sum(axis=0)
        top24 = np.argpartition(-bits_c, 23)[:24]
        vec = np.zeros(256, dtype=np.uint8)
        vec[top24] = 1
        cls_sig[c] = np.packbits(vec, bitorder="little").view(np.uint64)
    role_protos = popcnt_kmedoids_256(cls_sig, 16, seed=2414, n_iters=10)
    cb_u8 = cls_sig.view(np.uint8).reshape(256, 32)
    rp_u8 = role_protos.view(np.uint8).reshape(16, 32)
    macro_role16 = np.argmax(POPCNT_U8[cb_u8[:, None, :] & rp_u8[None, :, :]].sum(axis=2), axis=1).astype(np.uint8)

    # Encode 128-bit K-hot L1 latent stream z[t] + 48-step rolling clause state Z_roll[t]
    def _encode(mf, mc, mp2, pt, dy):
        L = len(mf)
        z = np.zeros((L, 8), dtype=np.uint8)
        z_roll = np.zeros((L, 6), dtype=np.uint8)
        z_rcnt = np.zeros(L, dtype=np.uint8)
        z_rtop = np.zeros((L, 2), dtype=np.uint8)
        lib24.encode_l1_latents_and_roll_c(
            L, _ptr(mf, ctypes.c_uint64), _ptr(mc, ctypes.c_uint64), _ptr(mp2, ctypes.c_uint64),
            _ptr(pt, ctypes.c_uint8), _ptr(dy, ctypes.c_uint8),
            _ptr(proto_A, ctypes.c_uint64), _ptr(proto_B, ctypes.c_uint64),
            _ptr(proto_Dsplit, ctypes.c_uint64), _ptr(macro_role16, ctypes.c_uint8),
            _ptr(z, ctypes.c_uint8), _ptr(z_roll, ctypes.c_uint8),
            _ptr(z_rcnt, ctypes.c_uint8), _ptr(z_rtop, ctypes.c_uint8),
        )
        return z, z_roll, z_rcnt, z_rtop

    tr_z, tr_z_roll, tr_z_rcnt, tr_z_rtop = _encode(tr_mf, tr_mc, tr_mp2, tr_ptop, tr_dyn)
    va_z, va_z_roll, va_z_rcnt, va_z_rtop = _encode(va_mf, va_mc, va_mp2, va_ptop, va_dyn)

    # Diagnostics on latent stream quality (no collapsed bits!)
    uA = len(np.unique(tr_z[1:, 0]))
    uB = len(np.unique(tr_z[1:, 2]))
    uD = len(np.unique(tr_z[1:, 7]))
    uR = len(np.unique(macro_role16))
    conflict_pct = float(((tr_dyn[1:, 1] >> 2) == 3).mean() * 100.0)
    p2_active_pct = float((tr_z[1:, 7] < 127).mean() * 100.0)
    avg_rcnt = float(tr_z_rcnt[48:].mean())
    print(f"  Built 2.75 KB Popcount Latent Codebooks & Encoded 2.72M toks in {time.time() - t_cb:.1f}s:")
    print(f"    Active Prototypes: Subspace-A={uA}/32 | Subspace-B={uB}/32 | Pass2-Split-D={uD}/16 | Macro-Role={uR}/16")
    print(f"    L1 Dynamics: Local-vs-Ctx Conflict={conflict_pct:.1f}% | Pass-2 Split Active={p2_active_pct:.1f}% | Avg Rolling Z_roll Bits={avg_rcnt:.2f}/6")

    np.savez(
        CKPT_LATENTS_4MB,
        proto_A=proto_A, proto_B=proto_B, proto_Dsplit=proto_Dsplit, macro_role16=macro_role16,
        tr_woff=tr_woff, tr_s1=tr_s1, tr_s2=tr_s2, tr_ptop=tr_ptop, tr_dyn=tr_dyn, tr_wtop=tr_wtop,
        tr_z=tr_z, tr_z_roll=tr_z_roll, tr_z_rcnt=tr_z_rcnt, tr_z_rtop=tr_z_rtop,
        va_woff=va_woff, va_s1=va_s1, va_s2=va_s2, va_ptop=va_ptop, va_dyn=va_dyn, va_wtop=va_wtop,
        va_z=va_z, va_z_roll=va_z_roll, va_z_rcnt=va_z_rcnt, va_z_rtop=va_z_rtop,
    )
    print(f"  Saved L1 latent stream & codebooks -> {CKPT_LATENTS_4MB}")


# ======================================================================================
# 9. SHARED RESIDUAL TRAIN + PRUNE + RECALIB + EVAL ENGINE (L2 ABLATIONS & FLAT CTRL!)
# ======================================================================================

def train_and_eval_residual_variant(
    lib24, name: str,
    tr_ids, va_ids, val_bytes, prep: dict,
    l1_sp: dict | None, l1_dense: dict | None, l1_has_p2: int,
    base_cls_mm, base_wrd_mm, base_wrd_off,
    use_base_l1: int, is_flat_ctrl: int, mode_mask: int, use_dyn_wtop: int,
    tr_lat: dict | None, va_lat: dict | None,
    c1_tr_tiers, c1_va_tiers, c2_tr_tiers, c2_va_static_tiers,
    tr_surp1, tr_surp2, n_pos_rows: int,
    budget_mb: float | None, overhead_kb: float,
    save_path: str | None = None, seed: int = 2420,
    n_epochs: int = 3,
):
    t0 = time.time()
    V = len(prep["tok_to_cls"])
    N_tr = len(tr_ids)
    C_cls = 256
    w_clamp = 508

    c1_keys, c1_hits, n_C1, tr_c1_cids, tr_c1_ccnt, va_c1_cids, va_c1_ccnt = build_stage1_conj_tables(
        c1_tr_tiers, c1_va_tiers, tr_surp1
    )
    (
        c2_keys, c2_hits, c2_row_off, n_C2,
        tr_c2_cids, tr_c2_ccnt, va_c2_bkeys, va_c2_bcnt, ht_res,
    ) = build_stage2_conj_tables(
        c2_tr_tiers, c2_va_static_tiers, prep["tok_to_cls"][tr_ids], prep["cls_sizes"], tr_surp2, lib24
    )
    tot_c2 = int(c2_row_off[-1])

    W_pos1 = np.zeros((n_pos_rows, C_cls), dtype=np.int16)
    W_c1   = np.zeros((max(1, n_C1), C_cls), dtype=np.int16)
    W_pos2 = np.zeros((n_pos_rows, V), dtype=np.int16)
    W_c2   = np.zeros(max(1, tot_c2), dtype=np.int16)
    bias_cls_res = np.zeros(C_cls, dtype=np.int32)
    bias_wrd_res = np.zeros(V, dtype=np.int32)
    update_bias = 1 if (use_base_l1 == 0) else 0

    sched = [(4, 4, 4, 2), (2, 2, 2, 1), (1, 1, 1, 0)][:n_epochs]
    if use_base_l1 == 0:
        sched = [(10, 10, 10, 2), (5, 5, 5, 1), (2, 2, 2, 0), (1, 1, 1, 0)]

    rng = np.random.default_rng(seed)
    for ep, (sp, sc1, sc2, l1s) in enumerate(sched, 1):
        perm = rng.permutation(N_tr).astype(np.uint32)
        lib24.train_residual_dense_epoch_c(
            N_tr, V, C_cls, tr_c1_cids.shape[1], tr_c2_cids.shape[1],
            use_base_l1, is_flat_ctrl, mode_mask,
            _ptr(perm, ctypes.c_uint32), _ptr(tr_ids, ctypes.c_uint16),
            _ptr(prep["tok_to_cls"], ctypes.c_uint8), _ptr(prep["tok_to_loc"], ctypes.c_uint8),
            _ptr(prep["cls_off"], ctypes.c_uint16),
            _ptr(base_cls_mm if use_base_l1 else None, ctypes.c_int16),
            _ptr(base_wrd_mm if use_base_l1 else None, ctypes.c_int16),
            _ptr(base_wrd_off if use_base_l1 else None, ctypes.c_uint32),
            _ptr(tr_lat["z"] if tr_lat else None, ctypes.c_uint8),
            _ptr(tr_lat["z_roll"] if tr_lat else None, ctypes.c_uint8),
            _ptr(tr_lat["z_rcnt"] if tr_lat else None, ctypes.c_uint8),
            _ptr(prep["mh_bits"] if is_flat_ctrl else None, ctypes.c_uint8),
            _ptr(prep["tr_st_bits"] if is_flat_ctrl else None, ctypes.c_uint8),
            _ptr(prep["tr_st_cnt"] if is_flat_ctrl else None, ctypes.c_uint8),
            _ptr(tr_c1_cids, ctypes.c_uint32), _ptr(tr_c1_ccnt, ctypes.c_uint8),
            _ptr(tr_c2_cids, ctypes.c_uint32), _ptr(tr_c2_ccnt, ctypes.c_uint8),
            _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN,
            _ptr(W_pos1, ctypes.c_int16), _ptr(W_c1, ctypes.c_int16), _ptr(bias_cls_res, ctypes.c_int32),
            _ptr(W_pos2, ctypes.c_int16), _ptr(W_c2, ctypes.c_int16), _ptr(c2_row_off, ctypes.c_uint64),
            _ptr(bias_wrd_res, ctypes.c_int32),
            update_bias, sp, sc1, sc2, w_clamp, ctypes.c_uint64(seed + ep * 17),
        )
        if l1s > 0:
            lib24.apply_l1_shrink_v24(_ptr(W_pos1, ctypes.c_int16), ctypes.c_uint64(W_pos1.size), l1s)
            lib24.apply_l1_shrink_v24(_ptr(W_c1,   ctypes.c_int16), ctypes.c_uint64(W_c1.size),   l1s)
            lib24.apply_l1_shrink_v24(_ptr(W_pos2, ctypes.c_int16), ctypes.c_uint64(W_pos2.size), l1s)
            lib24.apply_l1_shrink_v24(_ptr(W_c2,   ctypes.c_int16), ctypes.c_uint64(W_c2.size),   l1s)

    # Evaluate unpruned Full int8 Residual
    res_dense = {
        "W_pos1_i8": _q8(W_pos1), "W_c1_i8": _q8(W_c1),
        "W_pos2_i8": _q8(W_pos2), "W_c2_i8": _q8(W_c2),
        "c2_row_off": c2_row_off,
    }
    ev_full = eval_v24_model(
        lib24, va_ids, val_bytes, prep, l1_sp, l1_dense, l1_has_p2,
        use_base_l1, is_flat_ctrl, mode_mask, use_dyn_wtop, res_is_sparse=0,
        va_lat=va_lat, va_c1_cids=va_c1_cids, va_c1_ccnt=va_c1_ccnt,
        va_c2_bkeys=va_c2_bkeys, va_c2_bcnt=va_c2_bcnt, ht_res=ht_res,
        res_dense=res_dense, bias_cls_res=bias_cls_res, bias_wrd_res=bias_wrd_res,
    )
    full_nz = (int((np.abs(res_dense["W_pos1_i8"]) > 0).sum()) + int((np.abs(res_dense["W_c1_i8"]) > 0).sum())
               + int((np.abs(res_dense["W_pos2_i8"]) > 0).sum()) + int((np.abs(res_dense["W_c2_i8"]) > 0).sum()))
    full_mb = (overhead_kb * 1024.0 + full_nz * 2 + (n_C1 + n_C2 + n_pos_rows) * 4) / (1024.0 * 1024.0)
    print(
        f"  [{name:<38s} | FULL int8] Res={full_mb:5.2f} MB (C1={n_C1:,}, C2={n_C2:,}) | "
        f"BPB={ev_full['bpb_cal']:.3f} (nat96={ev_full['bpb_96']:.3f} | Cls={ev_full['bpb_c']:.3f} + Wrd={ev_full['bpb_w']:.3f}) | "
        f"T1={ev_full['top1']:.2f}% T3={ev_full['top3']:.2f}% | {ev_full['us_tok']:.2f} us/tok | {time.time()-t0:.1f}s"
    )

    if budget_mb is None:
        return ev_full, None

    # Prune strictly to <= budget_mb (billing overhead_kb!) + 1-ep masked sparse recalib (L1 100% FROZEN!)
    t_pr = time.time()
    banks, res_kb, nnz_by, act_by = prune_residual_to_budget(
        W_pos1, W_c1, c1_hits, W_pos2, W_c2, c2_row_off, c2_hits,
        prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_members"],
        budget_kb=budget_mb * 1024.0, overhead_kb=overhead_kb,
    )
    bc_sp = bias_cls_res.copy()
    bw_sp = bias_wrd_res.copy()
    perm_r = rng.permutation(N_tr).astype(np.uint32)
    half = N_tr // 2
    for hi, (psl, st_v) in enumerate([(perm_r[:half], 2), (perm_r[half:], 1)]):
        lib24.recalib_residual_sparse_epoch_c(
            len(psl), C_cls, tr_c1_cids.shape[1], tr_c2_cids.shape[1],
            use_base_l1, is_flat_ctrl, mode_mask,
            _ptr(psl, ctypes.c_uint32), _ptr(tr_ids, ctypes.c_uint16),
            _ptr(prep["tok_to_cls"], ctypes.c_uint8), _ptr(prep["tok_to_loc"], ctypes.c_uint8),
            _ptr(prep["cls_off"], ctypes.c_uint16),
            _ptr(base_cls_mm if use_base_l1 else None, ctypes.c_int16),
            _ptr(base_wrd_mm if use_base_l1 else None, ctypes.c_int16),
            _ptr(base_wrd_off if use_base_l1 else None, ctypes.c_uint32),
            _ptr(tr_lat["z"] if tr_lat else None, ctypes.c_uint8),
            _ptr(tr_lat["z_roll"] if tr_lat else None, ctypes.c_uint8),
            _ptr(tr_lat["z_rcnt"] if tr_lat else None, ctypes.c_uint8),
            _ptr(prep["mh_bits"] if is_flat_ctrl else None, ctypes.c_uint8),
            _ptr(prep["tr_st_bits"] if is_flat_ctrl else None, ctypes.c_uint8),
            _ptr(prep["tr_st_cnt"] if is_flat_ctrl else None, ctypes.c_uint8),
            _ptr(tr_c1_cids, ctypes.c_uint32), _ptr(tr_c1_ccnt, ctypes.c_uint8),
            _ptr(tr_c2_cids, ctypes.c_uint32), _ptr(tr_c2_ccnt, ctypes.c_uint8),
            _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN,
            _ptr(banks[0][0], ctypes.c_uint32), _ptr(banks[0][1], ctypes.c_uint8), _ptr(banks[0][2], ctypes.c_int16),
            _ptr(banks[1][0], ctypes.c_uint32), _ptr(banks[1][1], ctypes.c_uint8), _ptr(banks[1][2], ctypes.c_int16),
            _ptr(bc_sp, ctypes.c_int32),
            _ptr(banks[2][0], ctypes.c_uint32), _ptr(banks[2][1], ctypes.c_uint8), _ptr(banks[2][2], ctypes.c_int16),
            _ptr(banks[3][0], ctypes.c_uint32), _ptr(banks[3][1], ctypes.c_uint8), _ptr(banks[3][2], ctypes.c_int16),
            _ptr(bw_sp, ctypes.c_int32),
            update_bias, st_v, st_v, st_v, w_clamp, ctypes.c_uint64(seed + 500 + hi),
        )

    res_sparse = {
        "p1_rp": banks[0][0], "p1_ci": banks[0][1], "p1_vi8": _q8(banks[0][2]),
        "c1_rp": banks[1][0], "c1_ci": banks[1][1], "c1_vi8": _q8(banks[1][2]),
        "p2_rp": banks[2][0], "p2_ci": banks[2][1], "p2_vi8": _q8(banks[2][2]),
        "c2_rp": banks[3][0], "c2_ci": banks[3][1], "c2_vi8": _q8(banks[3][2]),
        "bias_cls_res": bc_sp, "bias_wrd_res": bw_sp,
        "c1_keys": c1_keys, "c2_keys": c2_keys,
        "va_c1_cids": va_c1_cids, "va_c1_ccnt": va_c1_ccnt,
        "va_c2_bkeys": va_c2_bkeys, "va_c2_bcnt": va_c2_bcnt,
        "res_kb": np.array([res_kb], dtype=np.float64),
        "mode_mask": np.array([mode_mask], dtype=np.int32),
    }
    ev_sp = eval_v24_model(
        lib24, va_ids, val_bytes, prep, l1_sp, l1_dense, l1_has_p2,
        use_base_l1, is_flat_ctrl, mode_mask, use_dyn_wtop, res_is_sparse=1,
        va_lat=va_lat, va_c1_cids=va_c1_cids, va_c1_ccnt=va_c1_ccnt,
        va_c2_bkeys=va_c2_bkeys, va_c2_bcnt=va_c2_bcnt, ht_res=ht_res,
        res_sparse=res_sparse, bias_cls_res=bc_sp, bias_wrd_res=bw_sp,
    )
    l1_kb = l1_sp["total_kb_f"] if l1_sp is not None else 0.0
    tot_mb = (l1_kb + res_kb) / 1024.0
    print(
        f"  [{name:<38s} | {budget_mb:.2f} MB CSR] Total={tot_mb:.2f} MB (Res={res_kb/1024.0:.2f} MB | nnz={nnz_by}) | "
        f"BPB={ev_sp['bpb_cal']:.3f} (nat96={ev_sp['bpb_96']:.3f} | Cls={ev_sp['bpb_c']:.3f} + Wrd={ev_sp['bpb_w']:.3f}) | "
        f"T1={ev_sp['top1']:.2f}% T3={ev_sp['top3']:.2f}% | {ev_sp['us_tok']:.2f} us/tok | +{time.time()-t_pr:.1f}s"
    )
    if save_path is not None:
        np.savez(save_path, **res_sparse)
        print(f"    Saved sparse CSR checkpoint -> {save_path}")
    return ev_full, ev_sp


# ======================================================================================
# 10. STAGE 3: VERTICAL STACKED L2 ABLATION LADDER + ASYMPTOTIC FULL-L1 CEILING CHECK
# ======================================================================================

def run_stage_train_pure_l2(lib19, lib24, tr_ids, va_ids, val_bytes, V, vocab, b2):
    print("\n" + "=" * 114)
    print("STAGE 3A — DIAGNOSTIC: PURE VERTICAL L2-ONLY (4.00 MB L1-ENC + 4.00 MB PURE-L2, ZERO L1 OUTPUT LOGITS)")
    print("=" * 114)
    prep = load_or_build_prep(lib19, lib24, tr_ids, va_ids, V, vocab, b2)
    l1_4mb = load_l1_sparse(CKPT_L1_4MB)
    lat = np.load(CKPT_LATENTS_4MB)
    base_cls_mm = np.load(MMAP_TR_CLS_4MB, mmap_mode="r")
    base_wrd_mm = np.load(MMAP_TR_WRD_4MB, mmap_mode="r")
    tr_lat = {"z": lat["tr_z"], "z_roll": lat["tr_z_roll"], "z_rcnt": lat["tr_z_rcnt"], "z_rtop": lat["tr_z_rtop"], "dyn": lat["tr_dyn"]}
    va_lat = {"z": lat["va_z"], "z_roll": lat["va_z_roll"], "z_rcnt": lat["va_z_rcnt"], "z_rtop": lat["va_z_rtop"], "dyn": lat["va_dyn"]}
    l2_oh_pure = 2.75 + (256 + V) * 2 / 1024.0
    train_and_eval_residual_variant(
        lib24, "Pure Vertical L2-Only (NO L1 Logits)",
        tr_ids, va_ids, val_bytes, prep, l1_4mb, None, 1,
        base_cls_mm, base_wrd_mm, lat["tr_woff"],
        use_base_l1=0, is_flat_ctrl=0, mode_mask=7, use_dyn_wtop=0,
        tr_lat=tr_lat, va_lat=va_lat,
        c1_tr_tiers=build_l2_stage1_tiers(lat["tr_z"], lat["tr_ptop"], lat["tr_dyn"], lat["tr_z_rtop"], 7),
        c1_va_tiers=build_l2_stage1_tiers(lat["va_z"], lat["va_ptop"], lat["va_dyn"], lat["va_z_rtop"], 7),
        c2_tr_tiers=[(k, v, 4, 20000) for (k, v) in build_l2_stage2_tiers(lat["tr_z"], lat["tr_ptop"], lat["tr_dyn"], lat["tr_z_rtop"], None, 7, False)],
        c2_va_static_tiers=build_l2_stage2_tiers(lat["va_z"], lat["va_ptop"], lat["va_dyn"], lat["va_z_rtop"], None, 7, False),
        tr_surp1=lat["tr_s1"], tr_surp2=lat["tr_s2"], n_pos_rows=592,
        budget_mb=4.0, overhead_kb=l2_oh_pure, save_path=None, seed=2430,
    )


def run_stage_train_l2(lib19, lib24, tr_ids, va_ids, val_bytes, V, vocab, b2):
    print("\n" + "=" * 114)
    print("STAGE 3 — TRAINING VERTICAL STACKED BOOLEAN DEPTH ABLATION LADDER (STRICTLY PURE-LATENT L2, <= 8.00 MB)")
    print("=" * 114)
    prep = load_or_build_prep(lib19, lib24, tr_ids, va_ids, V, vocab, b2)
    l1_4mb = load_l1_sparse(CKPT_L1_4MB)
    lat = np.load(CKPT_LATENTS_4MB)

    base_cls_mm = np.load(MMAP_TR_CLS_4MB, mmap_mode="r")
    base_wrd_mm = np.load(MMAP_TR_WRD_4MB, mmap_mode="r")
    tr_lat = {"z": lat["tr_z"], "z_roll": lat["tr_z_roll"], "z_rcnt": lat["tr_z_rcnt"], "z_rtop": lat["tr_z_rtop"], "dyn": lat["tr_dyn"]}
    va_lat = {"z": lat["va_z"], "z_roll": lat["va_z_roll"], "z_rcnt": lat["va_z_rcnt"], "z_rtop": lat["va_z_rtop"], "dyn": lat["va_dyn"]}

    # Exact L2 static codebook overhead: proto_A(1KB) + proto_B(1KB) + proto_D(0.5KB) + macro_role(0.25KB) = 2.75 KB
    l2_oh_res = 2.75

    # 1. Ablation E0: Same-Step Non-Linear L1 Gate (z[t] + 4 S1 & 2 S2 tiers, standard shift scale)
    train_and_eval_residual_variant(
        lib24, "Stacked L1->L2 Same-Step Only (E0)",
        tr_ids, va_ids, val_bytes, prep, l1_4mb, None, 1,
        base_cls_mm, base_wrd_mm, lat["tr_woff"],
        use_base_l1=1, is_flat_ctrl=0, mode_mask=1, use_dyn_wtop=1,
        tr_lat=tr_lat, va_lat=va_lat,
        c1_tr_tiers=build_l2_stage1_tiers(lat["tr_z"], lat["tr_ptop"], lat["tr_dyn"], lat["tr_z_rtop"], 1),
        c1_va_tiers=build_l2_stage1_tiers(lat["va_z"], lat["va_ptop"], lat["va_dyn"], lat["va_z_rtop"], 1),
        c2_tr_tiers=build_l2_stage2_tiers(lat["tr_z"], lat["tr_ptop"], lat["tr_dyn"], lat["tr_z_rtop"], lat["tr_wtop"], 1, True),
        c2_va_static_tiers=build_l2_stage2_tiers(lat["va_z"], lat["va_ptop"], lat["va_dyn"], lat["va_z_rtop"], None, 1, False),
        tr_surp1=lat["tr_s1"], tr_surp2=lat["tr_s2"], n_pos_rows=592,
        budget_mb=4.0, overhead_kb=l2_oh_res, save_path="/tmp/v24_l2_e0_4mb.npz", seed=2431,
    )

    # 2. Ablation E1: Temporal Vertical Composition (z[t-4..t] + T1..T16 + S2-T1..T8, bit-16 variance-normalized!)
    train_and_eval_residual_variant(
        lib24, "Stacked L1->L2 Temporal Depth (E1)",
        tr_ids, va_ids, val_bytes, prep, l1_4mb, None, 1,
        base_cls_mm, base_wrd_mm, lat["tr_woff"],
        use_base_l1=1, is_flat_ctrl=0, mode_mask=(3 | 16), use_dyn_wtop=1,
        tr_lat=tr_lat, va_lat=va_lat,
        c1_tr_tiers=build_l2_stage1_tiers(lat["tr_z"], lat["tr_ptop"], lat["tr_dyn"], lat["tr_z_rtop"], 3),
        c1_va_tiers=build_l2_stage1_tiers(lat["va_z"], lat["va_ptop"], lat["va_dyn"], lat["va_z_rtop"], 3),
        c2_tr_tiers=build_l2_stage2_tiers(lat["tr_z"], lat["tr_ptop"], lat["tr_dyn"], lat["tr_z_rtop"], lat["tr_wtop"], 3, True),
        c2_va_static_tiers=build_l2_stage2_tiers(lat["va_z"], lat["va_ptop"], lat["va_dyn"], lat["va_z_rtop"], None, 3, False),
        tr_surp1=lat["tr_s1"], tr_surp2=lat["tr_s2"], n_pos_rows=592,
        budget_mb=4.0, overhead_kb=l2_oh_res, save_path=None, seed=2432,
    )

    # 3. HEADLINE Model F: Full Stacked L1 (4.00 MB) -> L2 (4.00 MB) = 8.00 MB exact (bit-16 variance-normalized!)
    train_and_eval_residual_variant(
        lib24, "Stacked L1->L2 FULL Vertical (F)",
        tr_ids, va_ids, val_bytes, prep, l1_4mb, None, 1,
        base_cls_mm, base_wrd_mm, lat["tr_woff"],
        use_base_l1=1, is_flat_ctrl=0, mode_mask=(7 | 16), use_dyn_wtop=1,
        tr_lat=tr_lat, va_lat=va_lat,
        c1_tr_tiers=build_l2_stage1_tiers(lat["tr_z"], lat["tr_ptop"], lat["tr_dyn"], lat["tr_z_rtop"], 7),
        c1_va_tiers=build_l2_stage1_tiers(lat["va_z"], lat["va_ptop"], lat["va_dyn"], lat["va_z_rtop"], 7),
        c2_tr_tiers=build_l2_stage2_tiers(lat["tr_z"], lat["tr_ptop"], lat["tr_dyn"], lat["tr_z_rtop"], lat["tr_wtop"], 7, True),
        c2_va_static_tiers=build_l2_stage2_tiers(lat["va_z"], lat["va_ptop"], lat["va_dyn"], lat["va_z_rtop"], None, 7, False),
        tr_surp1=lat["tr_s1"], tr_surp2=lat["tr_s2"], n_pos_rows=592,
        budget_mb=4.0, overhead_kb=l2_oh_res, save_path=CKPT_L2_4MB, seed=2433,
    )

def run_stage_train_full_l2(lib19, lib24, tr_ids, va_ids, val_bytes, V, vocab, b2):
    print("\n" + "=" * 114)
    print("STAGE 3B — ASYMPTOTIC EXPRESSIVITY CEILING CHECK: FULL UNPRUNED L1 (66.55 MB) + VERTICAL L2")
    print("=" * 114)
    prep = load_or_build_prep(lib19, lib24, tr_ids, va_ids, V, vocab, b2)
    lat = np.load(CKPT_LATENTS_4MB)
    l2_oh_res = 2.75
    p1 = np.load("/tmp/v19_wt2_pass1.npz")
    p2 = np.load("/tmp/v19_wt2_pass2.npz")
    l1_dense = {
        "W_cls_i8": _q8(p1["W_cls"]), "W_mh1_i8": _q8(p1["W_mh1"]), "W_cls_st_i8": _q8(p1["W_cls_st"]),
        "W_p2_cls_i8": _q8(p2["W_p2_cls"]),
        "W_wrd_i8": _q8(p1["W_wrd"]), "wrd_row_off": prep["wrd_row_off"],
        "W_mh2_i8": _q8(p1["W_mh2"]), "W_wrd_st_i8": _q8(p1["W_wrd_st"]),
        "W_p2_wrd_i8": _q8(p2["W_p2_wrd"]), "p2w_row_off": prep["p2w_row_off"],
        "bias_cls": p1["bias_cls"], "w_echo_cls": p1["w_echo_cls"],
        "bias_wrd": p1["bias_wrd"], "w_echo_wrd": p1["w_echo_wrd"],
    }
    N_va_f = len(va_ids)
    empty_sp_f = {
        "p1_rp": np.zeros(2, dtype=np.uint32), "p1_ci": np.zeros(0, dtype=np.uint8), "p1_vi8": np.zeros(0, dtype=np.int8),
        "c1_rp": np.zeros(2, dtype=np.uint32), "c1_ci": np.zeros(0, dtype=np.uint8), "c1_vi8": np.zeros(0, dtype=np.int8),
        "p2_rp": np.zeros(2 * 256 + 1, dtype=np.uint32), "p2_ci": np.zeros(0, dtype=np.uint8), "p2_vi8": np.zeros(0, dtype=np.int8),
        "c2_rp": np.zeros(2, dtype=np.uint32), "c2_ci": np.zeros(0, dtype=np.uint8), "c2_vi8": np.zeros(0, dtype=np.int8),
    }
    ev_full_base = eval_v24_model(
        lib24, va_ids, val_bytes, prep, None, l1_dense, 1,
        use_base_l1=1, is_flat_ctrl=0, mode_mask=0, use_dyn_wtop=0, res_is_sparse=1,
        va_lat=None, va_c1_cids=np.zeros((N_va_f, 1), dtype=np.uint32), va_c1_ccnt=np.zeros(N_va_f, dtype=np.uint8),
        va_c2_bkeys=np.zeros((N_va_f, 1), dtype=np.uint64), va_c2_bcnt=np.zeros(N_va_f, dtype=np.uint8),
        ht_res=None, res_sparse=empty_sp_f,
    )
    full_l1_mb = (
        l1_dense["W_cls_i8"].nbytes + l1_dense["W_mh1_i8"].nbytes + l1_dense["W_cls_st_i8"].nbytes +
        l1_dense["W_p2_cls_i8"].nbytes + l1_dense["W_wrd_i8"].nbytes + l1_dense["W_mh2_i8"].nbytes +
        l1_dense["W_wrd_st_i8"].nbytes + l1_dense["W_p2_wrd_i8"].nbytes
    ) / (1024.0 * 1024.0)
    print(
        f"  [Full Unpruned L1 Standalone          | FULL int8] Base={full_l1_mb:5.2f} MB | "
        f"BPB={ev_full_base['bpb_cal']:.3f} (nat96={ev_full_base['bpb_96']:.3f} | "
        f"Cls={ev_full_base['bpb_c']:.3f} + Wrd={ev_full_base['bpb_w']:.3f}) | "
        f"T1={ev_full_base['top1']:.2f}% T3={ev_full_base['top3']:.2f}% | {ev_full_base['us_tok']:.2f} us/tok"
    )
    N_tr = len(tr_ids)
    tr_woff = lat["tr_woff"]
    full_cls_mm = np.lib.format.open_memmap("/tmp/v24_tr_l1_full_cls.npy", mode="w+", dtype=np.int16, shape=(N_tr, 256))
    full_wrd_mm = np.lib.format.open_memmap("/tmp/v24_tr_l1_full_wrd.npy", mode="w+", dtype=np.int16, shape=(int(tr_woff[-1]),))
    f_s1 = np.zeros(N_tr, dtype=np.uint16); f_s2 = np.zeros(N_tr, dtype=np.uint16)
    f_mf = np.zeros((N_tr, 4), dtype=np.uint64); f_mc = np.zeros((N_tr, 4), dtype=np.uint64); f_mp2 = np.zeros((N_tr, 4), dtype=np.uint64)
    f_pt = np.zeros((N_tr, 4), dtype=np.uint8); f_dy = np.zeros((N_tr, 2), dtype=np.uint8); f_wt = np.zeros((N_tr, 2), dtype=np.uint8)
    lib24.extract_l1_pass_and_masks_c(
        N_tr, V, 256, prep["tr_cids"].shape[1], prep["tr_wids"].shape[1],
        prep["tr_p2c_cids"].shape[1], prep["tr_p2w_cids"].shape[1], 16, 0, 1,
        _ptr(tr_ids, ctypes.c_uint16), _ptr(prep["mh_bits"], ctypes.c_uint8),
        _ptr(prep["tok_to_cls"], ctypes.c_uint8), _ptr(prep["tok_to_loc"], ctypes.c_uint8),
        _ptr(prep["cls_off"], ctypes.c_uint16), _ptr(prep["cid_is_local"], ctypes.c_uint8),
        _ptr(prep["tr_cids"], ctypes.c_uint32), _ptr(prep["tr_ccnt"], ctypes.c_uint8),
        _ptr(prep["tr_wids"], ctypes.c_uint32), _ptr(prep["tr_wcnt"], ctypes.c_uint8),
        _ptr(prep["tr_p2c_cids"], ctypes.c_uint32), _ptr(prep["tr_p2c_ccnt"], ctypes.c_uint8),
        _ptr(prep["tr_p2w_cids"], ctypes.c_uint32), _ptr(prep["tr_p2w_ccnt"], ctypes.c_uint8),
        _ptr(prep["tr_st_bits"], ctypes.c_uint8), _ptr(prep["tr_st_cnt"], ctypes.c_uint8),
        _ptr(prep["tr_etok"], ctypes.c_uint16), _ptr(prep["tr_ech"], ctypes.c_uint8), _ptr(prep["tr_ecnt"], ctypes.c_uint8),
        _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN, _ptr(LOG2_Q16_LUT, ctypes.c_uint16),
        _ptr(l1_dense["W_cls_i8"], ctypes.c_int8), _ptr(l1_dense["W_mh1_i8"], ctypes.c_int8),
        _ptr(l1_dense["W_cls_st_i8"], ctypes.c_int8), _ptr(l1_dense["W_p2_cls_i8"], ctypes.c_int8),
        _ptr(l1_dense["W_wrd_i8"], ctypes.c_int8), _ptr(l1_dense["wrd_row_off"], ctypes.c_uint64),
        _ptr(l1_dense["W_mh2_i8"], ctypes.c_int8), _ptr(l1_dense["W_wrd_st_i8"], ctypes.c_int8),
        _ptr(l1_dense["W_p2_wrd_i8"], ctypes.c_int8), _ptr(l1_dense["p2w_row_off"], ctypes.c_uint64),
        None, None, None, None, None, None, None, None, None, None, None, None,
        None, None, None, None, None, None, None, None, None, None, None, None,
        _ptr(l1_dense["bias_cls"], ctypes.c_int32), _ptr(l1_dense["w_echo_cls"], ctypes.c_int32),
        _ptr(l1_dense["bias_wrd"], ctypes.c_int32), _ptr(l1_dense["w_echo_wrd"], ctypes.c_int32),
        _ptr(full_cls_mm, ctypes.c_int16), _ptr(full_wrd_mm, ctypes.c_int16), _ptr(tr_woff, ctypes.c_uint32),
        _ptr(f_s1, ctypes.c_uint16), _ptr(f_s2, ctypes.c_uint16),
        _ptr(f_mf, ctypes.c_uint64), _ptr(f_mc, ctypes.c_uint64), _ptr(f_mp2, ctypes.c_uint64),
        _ptr(f_pt, ctypes.c_uint8), _ptr(f_dy, ctypes.c_uint8), _ptr(f_wt, ctypes.c_uint8),
    )
    N_va = len(va_ids)
    va_woff = lat["va_woff"]
    vf_s1 = np.zeros(N_va, dtype=np.uint16); vf_s2 = np.zeros(N_va, dtype=np.uint16)
    vf_mf = np.zeros((N_va, 4), dtype=np.uint64); vf_mc = np.zeros((N_va, 4), dtype=np.uint64); vf_mp2 = np.zeros((N_va, 4), dtype=np.uint64)
    vf_pt = np.zeros((N_va, 4), dtype=np.uint8); vf_dy = np.zeros((N_va, 2), dtype=np.uint8); vf_wt = np.zeros((N_va, 2), dtype=np.uint8)
    lib24.extract_l1_pass_and_masks_c(
        N_va, V, 256, prep["va_cids"].shape[1], prep["va_wids"].shape[1],
        prep["va_p2c_cids"].shape[1], prep["va_p2w_cids"].shape[1], 16, 0, 1,
        _ptr(va_ids, ctypes.c_uint16), _ptr(prep["mh_bits"], ctypes.c_uint8),
        _ptr(prep["tok_to_cls"], ctypes.c_uint8), _ptr(prep["tok_to_loc"], ctypes.c_uint8),
        _ptr(prep["cls_off"], ctypes.c_uint16), _ptr(prep["cid_is_local"], ctypes.c_uint8),
        _ptr(prep["va_cids"], ctypes.c_uint32), _ptr(prep["va_ccnt"], ctypes.c_uint8),
        _ptr(prep["va_wids"], ctypes.c_uint32), _ptr(prep["va_wcnt"], ctypes.c_uint8),
        _ptr(prep["va_p2c_cids"], ctypes.c_uint32), _ptr(prep["va_p2c_ccnt"], ctypes.c_uint8),
        _ptr(prep["va_p2w_cids"], ctypes.c_uint32), _ptr(prep["va_p2w_ccnt"], ctypes.c_uint8),
        _ptr(prep["va_st_bits"], ctypes.c_uint8), _ptr(prep["va_st_cnt"], ctypes.c_uint8),
        _ptr(prep["va_etok"], ctypes.c_uint16), _ptr(prep["va_ech"], ctypes.c_uint8), _ptr(prep["va_ecnt"], ctypes.c_uint8),
        _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN, _ptr(LOG2_Q16_LUT, ctypes.c_uint16),
        _ptr(l1_dense["W_cls_i8"], ctypes.c_int8), _ptr(l1_dense["W_mh1_i8"], ctypes.c_int8),
        _ptr(l1_dense["W_cls_st_i8"], ctypes.c_int8), _ptr(l1_dense["W_p2_cls_i8"], ctypes.c_int8),
        _ptr(l1_dense["W_wrd_i8"], ctypes.c_int8), _ptr(l1_dense["wrd_row_off"], ctypes.c_uint64),
        _ptr(l1_dense["W_mh2_i8"], ctypes.c_int8), _ptr(l1_dense["W_wrd_st_i8"], ctypes.c_int8),
        _ptr(l1_dense["W_p2_wrd_i8"], ctypes.c_int8), _ptr(l1_dense["p2w_row_off"], ctypes.c_uint64),
        None, None, None, None, None, None, None, None, None, None, None, None,
        None, None, None, None, None, None, None, None, None, None, None, None,
        _ptr(l1_dense["bias_cls"], ctypes.c_int32), _ptr(l1_dense["w_echo_cls"], ctypes.c_int32),
        _ptr(l1_dense["bias_wrd"], ctypes.c_int32), _ptr(l1_dense["w_echo_wrd"], ctypes.c_int32),
        None, None, _ptr(va_woff, ctypes.c_uint32),
        _ptr(vf_s1, ctypes.c_uint16), _ptr(vf_s2, ctypes.c_uint16),
        _ptr(vf_mf, ctypes.c_uint64), _ptr(vf_mc, ctypes.c_uint64), _ptr(vf_mp2, ctypes.c_uint64),
        _ptr(vf_pt, ctypes.c_uint8), _ptr(vf_dy, ctypes.c_uint8), _ptr(vf_wt, ctypes.c_uint8),
    )

    def _enc_full(mf, mc, mp2, pt, dy):
        L = len(mf)
        z = np.zeros((L, 8), dtype=np.uint8); zr = np.zeros((L, 6), dtype=np.uint8)
        zrc = np.zeros(L, dtype=np.uint8); zrt = np.zeros((L, 2), dtype=np.uint8)
        lib24.encode_l1_latents_and_roll_c(
            L, _ptr(mf, ctypes.c_uint64), _ptr(mc, ctypes.c_uint64), _ptr(mp2, ctypes.c_uint64),
            _ptr(pt, ctypes.c_uint8), _ptr(dy, ctypes.c_uint8),
            _ptr(lat["proto_A"], ctypes.c_uint64), _ptr(lat["proto_B"], ctypes.c_uint64),
            _ptr(lat["proto_Dsplit"], ctypes.c_uint64), _ptr(lat["macro_role16"], ctypes.c_uint8),
            _ptr(z, ctypes.c_uint8), _ptr(zr, ctypes.c_uint8), _ptr(zrc, ctypes.c_uint8), _ptr(zrt, ctypes.c_uint8),
        )
        return {"z": z, "z_roll": zr, "z_rcnt": zrc, "z_rtop": zrt, "dyn": dy}

    f_tr_lat = _enc_full(f_mf, f_mc, f_mp2, f_pt, f_dy)
    f_va_lat = _enc_full(vf_mf, vf_mc, vf_mp2, vf_pt, vf_dy)
    train_and_eval_residual_variant(
        lib24, "Full Unpruned L1 (66.5MB) + Vert L2",
        tr_ids, va_ids, val_bytes, prep, None, l1_dense, 1,
        full_cls_mm, full_wrd_mm, tr_woff,
        use_base_l1=1, is_flat_ctrl=0, mode_mask=(7 | 16), use_dyn_wtop=1,
        tr_lat=f_tr_lat, va_lat=f_va_lat,
        c1_tr_tiers=build_l2_stage1_tiers(f_tr_lat["z"], f_pt, f_dy, f_tr_lat["z_rtop"], 7),
        c1_va_tiers=build_l2_stage1_tiers(f_va_lat["z"], vf_pt, vf_dy, f_va_lat["z_rtop"], 7),
        c2_tr_tiers=build_l2_stage2_tiers(f_tr_lat["z"], f_pt, f_dy, f_tr_lat["z_rtop"], f_wt, 7, True),
        c2_va_static_tiers=build_l2_stage2_tiers(f_va_lat["z"], vf_pt, vf_dy, f_va_lat["z_rtop"], None, 7, False),
        tr_surp1=f_s1, tr_surp2=f_s2, n_pos_rows=592,
        budget_mb=None, overhead_kb=l2_oh_res, save_path=None, seed=2434,
    )
    for tmpf in ("/tmp/v24_tr_l1_full_cls.npy", "/tmp/v24_tr_l1_full_wrd.npy"):
        if os.path.exists(tmpf):
            os.remove(tmpf)


# ======================================================================================
# 11. STAGE 4: SYMMETRIC FLAT SURFACE-RESIDUAL CONTROL (4.00 MB L1 + 4.00 MB SURFACE!)
# ======================================================================================

def run_stage_flat_ctrl(lib19, lib24, tr_ids, va_ids, val_bytes, V, vocab, b2):
    print("\n" + "=" * 114)
    print("STAGE 4 — SYMMETRIC FLAT SURFACE-RESIDUAL CONTROL (4.00 MB FROZEN L1 + 4.00 MB SURFACE = 8.00 MB)")
    print("=" * 114)
    prep = load_or_build_prep(lib19, lib24, tr_ids, va_ids, V, vocab, b2)
    l1_4mb = load_l1_sparse(CKPT_L1_4MB)
    lat = np.load(CKPT_LATENTS_4MB)
    base_cls_mm = np.load(MMAP_TR_CLS_4MB, mmap_mode="r")
    base_wrd_mm = np.load(MMAP_TR_WRD_4MB, mmap_mode="r")

    train_and_eval_residual_variant(
        lib24, "Flat Surface-Residual Ctrl (4+4 MB)",
        tr_ids, va_ids, val_bytes, prep, l1_4mb, None, 1,
        base_cls_mm, base_wrd_mm, lat["tr_woff"],
        use_base_l1=1, is_flat_ctrl=1, mode_mask=16, use_dyn_wtop=0,
        tr_lat=None, va_lat=None,
        c1_tr_tiers=build_flat_ctrl_stage1_tiers(tr_ids, prep["tok_to_cls"], prep["pos_tok"], prep["mh_bits"], prep["tr_doc_top"]),
        c1_va_tiers=build_flat_ctrl_stage1_tiers(va_ids, prep["tok_to_cls"], prep["pos_tok"], prep["mh_bits"], prep["va_doc_top"]),
        c2_tr_tiers=build_flat_ctrl_stage2_tiers(tr_ids, prep["tok_to_cls"], prep["pos_tok"], prep["mh_bits"], prep["tr_doc_top"], True),
        c2_va_static_tiers=build_flat_ctrl_stage2_tiers(va_ids, prep["tok_to_cls"], prep["pos_tok"], prep["mh_bits"], prep["va_doc_top"], False),
        tr_surp1=lat["tr_s1"], tr_surp2=lat["tr_s2"], n_pos_rows=773,
        budget_mb=4.0, overhead_kb=0.0, save_path=CKPT_FLAT_CTRL_4MB, seed=2440,
    )


# ======================================================================================
# 12. STAGE 5: COMPOSITIONAL, PARAPHRASE, HIJACKING & 50-ARTICLE ROLLOUT SUITE + 0-FP AUDIT
# ======================================================================================

def run_stage_eval(lib19, lib24, tr_ids, va_ids, val_bytes, V, vocab, b2):
    print("\n" + "=" * 114)
    print("STAGE 5 — FULL WALL #4 FALSIFICATION DIAGNOSTIC SUITE (COMPOSITIONAL / HIJACKING / PARAPHRASE / ROLLOUTS)")
    print("=" * 114)
    prep = load_or_build_prep(lib19, lib24, tr_ids, va_ids, V, vocab, b2)
    l1_4mb = load_l1_sparse(CKPT_L1_4MB)
    l1_8mb = load_l1_sparse(CKPT_L1_8MB)
    l1_p1_8mb = load_l1_sparse(CKPT_L1_P1_8MB)
    lat = np.load(CKPT_LATENTS_4MB)
    l2_4mb = {k: v for k, v in np.load(CKPT_L2_4MB).items()}
    fc_4mb = {k: v for k, v in np.load(CKPT_FLAT_CTRL_4MB).items()}

    va_lat = {"z": lat["va_z"], "z_roll": lat["va_z_roll"], "z_rcnt": lat["va_z_rcnt"], "z_rtop": lat["va_z_rtop"], "dyn": lat["va_dyn"]}
    ht_l2c2 = build_ht_v24_py(lib24, l2_4mb["c2_keys"])
    ht_fcc2 = build_ht_v24_py(lib24, fc_4mb["c2_keys"])

    # Gather full per-token scores for all 5 equal-byte / reference models on Val-100KB
    def _eval_flat_only(l1_sp_m, has_p2):
        N_va = len(va_ids)
        z_c1 = np.zeros((N_va, 1), dtype=np.uint32); z_cc1 = np.zeros(N_va, dtype=np.uint8)
        z_c2 = np.zeros((N_va, 1), dtype=np.uint64); z_cc2 = np.zeros(N_va, dtype=np.uint8)
        empty_sp = {
            "p1_rp": np.zeros(2, dtype=np.uint32), "p1_ci": np.zeros(0, dtype=np.uint8), "p1_vi8": np.zeros(0, dtype=np.int8),
            "c1_rp": np.zeros(2, dtype=np.uint32), "c1_ci": np.zeros(0, dtype=np.uint8), "c1_vi8": np.zeros(0, dtype=np.int8),
            "p2_rp": np.zeros(2 * 256 + 1, dtype=np.uint32), "p2_ci": np.zeros(0, dtype=np.uint8), "p2_vi8": np.zeros(0, dtype=np.int8),
            "c2_rp": np.zeros(2, dtype=np.uint32), "c2_ci": np.zeros(0, dtype=np.uint8), "c2_vi8": np.zeros(0, dtype=np.int8),
        }
        return eval_v24_model(
            lib24, va_ids, val_bytes, prep, l1_sp_m, None, has_p2,
            use_base_l1=1, is_flat_ctrl=0, mode_mask=0, use_dyn_wtop=0, res_is_sparse=1,
            va_lat=None, va_c1_cids=z_c1, va_c1_ccnt=z_cc1, va_c2_bkeys=z_c2, va_c2_bcnt=z_cc2, ht_res=None,
            res_sparse=empty_sp, return_scores=True,
        )

    fc_mode = int(fc_4mb["mode_mask"][0]) if "mode_mask" in fc_4mb else 0
    l2_mode = int(l2_4mb["mode_mask"][0]) if "mode_mask" in l2_4mb else 7
    e0_path = "/tmp/v24_l2_e0_4mb.npz"
    l2_e0 = {k: v for k, v in np.load(e0_path).items()} if os.path.exists(e0_path) else None
    ht_e0c2 = build_ht_v24_py(lib24, l2_e0["c2_keys"]) if l2_e0 is not None else None
    e0_mode = int(l2_e0["mode_mask"][0]) if (l2_e0 is not None and "mode_mask" in l2_e0) else 1

    ev_l1_4 = _eval_flat_only(l1_4mb, 1)
    ev_p1_8 = _eval_flat_only(l1_p1_8mb, 0)
    ev_l1_8 = _eval_flat_only(l1_8mb, 1)
    ev_fc_8 = eval_v24_model(
        lib24, va_ids, val_bytes, prep, l1_4mb, None, 1,
        use_base_l1=1, is_flat_ctrl=1, mode_mask=fc_mode, use_dyn_wtop=0, res_is_sparse=1,
        va_lat=None, va_c1_cids=fc_4mb["va_c1_cids"], va_c1_ccnt=fc_4mb["va_c1_ccnt"],
        va_c2_bkeys=fc_4mb["va_c2_bkeys"], va_c2_bcnt=fc_4mb["va_c2_bcnt"], ht_res=ht_fcc2,
        res_sparse=fc_4mb, bias_cls_res=fc_4mb["bias_cls_res"], bias_wrd_res=fc_4mb["bias_wrd_res"],
        return_scores=True,
    )
    ev_e0_8 = None
    if l2_e0 is not None:
        ev_e0_8 = eval_v24_model(
            lib24, va_ids, val_bytes, prep, l1_4mb, None, 1,
            use_base_l1=1, is_flat_ctrl=0, mode_mask=e0_mode, use_dyn_wtop=1, res_is_sparse=1,
            va_lat=va_lat, va_c1_cids=l2_e0["va_c1_cids"], va_c1_ccnt=l2_e0["va_c1_ccnt"],
            va_c2_bkeys=l2_e0["va_c2_bkeys"], va_c2_bcnt=l2_e0["va_c2_bcnt"], ht_res=ht_e0c2,
            res_sparse=l2_e0, bias_cls_res=l2_e0["bias_cls_res"], bias_wrd_res=l2_e0["bias_wrd_res"],
            return_scores=True,
        )
    ev_l2_8 = eval_v24_model(
        lib24, va_ids, val_bytes, prep, l1_4mb, None, 1,
        use_base_l1=1, is_flat_ctrl=0, mode_mask=l2_mode, use_dyn_wtop=1, res_is_sparse=1,
        va_lat=va_lat, va_c1_cids=l2_4mb["va_c1_cids"], va_c1_ccnt=l2_4mb["va_c1_ccnt"],
        va_c2_bkeys=l2_4mb["va_c2_bkeys"], va_c2_bcnt=l2_4mb["va_c2_bcnt"], ht_res=ht_l2c2,
        res_sparse=l2_4mb, bias_cls_res=l2_4mb["bias_cls_res"], bias_wrd_res=l2_4mb["bias_wrd_res"],
        return_scores=True,
    )

    models = [
        ("Flat L1 Base (4.00 MB)",             l1_4mb["total_kb_f"] / 1024.0, ev_l1_4),
        ("Flat L1 Pass-1 Only (8.00 MB)",      l1_p1_8mb["total_kb_f"] / 1024.0, ev_p1_8),
        ("Flat L1 Joint v19 (8.00 MB)",        l1_8mb["total_kb_f"] / 1024.0, ev_l1_8),
        ("Flat Surface-Residual (4+4 MB)",     (l1_4mb["total_kb_f"] + float(fc_4mb["res_kb"][0])) / 1024.0, ev_fc_8),
    ]
    if ev_e0_8 is not None:
        models.append(("Stacked L1->L2 Same-Step E0 (<=8M)", (l1_4mb["total_kb_f"] + float(l2_e0["res_kb"][0])) / 1024.0, ev_e0_8))
    models.append(("Stacked L1->L2 Vertical (4+4 MB)", (l1_4mb["total_kb_f"] + float(l2_4mb["res_kb"][0])) / 1024.0, ev_l2_8))

    print("\n--- [DIAG 1] Overall Val-100KB Equal-Byte Comparison (25,443 toks / 100,000 B) ---")
    for lbl, mb, ev in models:
        print(
            f"  {lbl:<36s} | {mb:4.2f} MB | CalBPB={ev['bpb_cal']:.3f} (nat96={ev['bpb_96']:.3f} | "
            f"Cls={ev['bpb_c']:.3f} + Wrd={ev['bpb_w']:.3f}) | T1={ev['top1']:.2f}% T3={ev['top3']:.2f}% | {ev['us_tok']:.2f} us/tok"
        )

    # --- [DIAG 2 & 3] Compositional Novelty Slices + Local-Prior Hijacking Slices ---
    # Compute exact surface bigram & trigram train counts
    N_va = len(va_ids)
    tr_u = tr_ids.astype(np.uint64)
    va_u = va_ids.astype(np.uint64)
    tr_bg = (tr_u[:-1] << 13) | tr_u[1:]
    bg_k, bg_c = np.unique(tr_bg, return_counts=True)
    tr_tg = (tr_u[:-2] << 26) | (tr_u[1:-1] << 13) | tr_u[2:]
    tg_k, tg_c = np.unique(tr_tg, return_counts=True)

    va_bg = np.zeros(N_va, dtype=np.uint64); va_bg[2:] = (va_u[:-2] << 13) | va_u[1:-1]
    va_tg = np.zeros(N_va, dtype=np.uint64); va_tg[3:] = (va_u[:-3] << 26) | (va_u[1:-2] << 13) | va_u[2:-1]

    def _lookup_cnt(uk, uc, q):
        pos = np.searchsorted(uk, q)
        ok = pos < len(uk)
        ok[ok] &= (uk[pos[ok]] == q[ok])
        out = np.zeros(len(q), dtype=np.int64)
        out[ok] = uc[pos[ok]]
        return out

    va_bg_cnt = _lookup_cnt(bg_k, bg_c, va_bg)
    va_tg_cnt = _lookup_cnt(tg_k, tg_c, va_tg)

    # Auto-discovered top-10 most frequent tokens in Train (zero hardcoded words!)
    tok_freq = np.bincount(tr_ids, minlength=V)
    top10_toks = set(int(x) for x in np.argsort(-tok_freq)[:10])
    va_t1 = np.zeros(N_va, dtype=np.int32); va_t1[1:] = va_ids[:-1]
    is_top10_prev = np.array([int(t) in top10_toks for t in va_t1], dtype=bool)
    is_conflict = (lat["va_dyn"][:, 1] >> 2) == 3
    is_post_surp = (lat["va_dyn"][:, 0] >> 2) >= 2

    tok_blen = np.array([len(vocab[int(i)].encode("utf-8")) for i in va_ids], dtype=np.float64)
    valid_all = np.zeros(N_va, dtype=bool); valid_all[3:] = True

    slices = [
        ("Seen Surface Trigrams (cnt>=5)",       valid_all & (va_tg_cnt >= 5)),
        ("Unseen Surface Trigrams (cnt==0)",     valid_all & (va_tg_cnt == 0)),
        ("Unseen/Rare Surface Bigrams (cnt<=2)", valid_all & (va_bg_cnt <= 2)),
        ("Local-Hijack: Top-10 Freq Prev Tok",   valid_all & is_top10_prev),
        ("Local-Hijack: L1 Local-vs-Ctx Clash",  valid_all & is_conflict),
        ("Post-Surprise Recovery (rank>=4)",     valid_all & is_post_surp),
    ]

    bits_by = {}
    for lbl, _, ev in models:
        bits_by[lbl] = per_token_bits(
            ev["cls_scores"], ev["wrd_scores"], ev["wrd_off"], va_ids,
            prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"],
            tau_c=ev["tau_c"], tau_w=ev["tau_w"],
        )

    print("\n--- [DIAG 2 & 3] Compositional Novelty & Local-Prior Hijacking Slices (Exact Calibrated BPB) ---")
    if ev_e0_8 is not None:
        hdr = f"  {'Slice':<38s} | {'Toks':>6s} | {'Flat4M':>6s} | {'Flat8M':>6s} | {'Surf4+4':>7s} | {'StkE0':>6s} | {'StkF':>6s} | {'d(E0-F8)':>8s} | {'d(F-F8)':>8s}"
    else:
        hdr = f"  {'Slice':<38s} | {'Toks':>6s} | {'Flat4M':>6s} | {'Flat8M':>6s} | {'Surf4+4':>7s} | {'Stk4+4':>6s} | {'d(Stk-F8)':>9s} | {'d(Stk-S44)':>10s}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for sname, mask in slices:
        n_tok = int(mask.sum())
        tot_b = float(tok_blen[mask].sum())
        b_f4 = float(bits_by["Flat L1 Base (4.00 MB)"][mask].sum()) / tot_b
        b_f8 = float(bits_by["Flat L1 Joint v19 (8.00 MB)"][mask].sum()) / tot_b
        b_s4 = float(bits_by["Flat Surface-Residual (4+4 MB)"][mask].sum()) / tot_b
        b_l2 = float(bits_by["Stacked L1->L2 Vertical (4+4 MB)"][mask].sum()) / tot_b
        if ev_e0_8 is not None:
            b_e0 = float(bits_by["Stacked L1->L2 Same-Step E0 (<=8M)"][mask].sum()) / tot_b
            print(f"  {sname:<38s} | {n_tok:6d} | {b_f4:6.3f} | {b_f8:6.3f} | {b_s4:7.3f} | {b_e0:6.3f} | {b_l2:6.3f} | {b_e0 - b_f8:+8.3f} | {b_l2 - b_f8:+8.3f}")
        else:
            print(f"  {sname:<38s} | {n_tok:6d} | {b_f4:6.3f} | {b_f8:6.3f} | {b_s4:7.3f} | {b_l2:6.3f} | {b_l2 - b_f8:+9.3f} | {b_l2 - b_s4:+10.3f}")

    # --- [DIAG 4] Unsupervised Paraphrase Substitution Stability Probe (200 Real WT2 Val Contexts) ---
    print("\n--- [DIAG 4] Unsupervised Paraphrase Substitution Stability Probe (200 Real WT2 Val Contexts, Zero Word Lists) ---")
    # Build unsupervised nearest neighbor within same concept class using v19 8-bit MH signatures (pure-integer!)
    mh = prep["mh_bits"]  # (V, 8)
    tc = prep["tok_to_cls"]
    is_glue = prep["is_glue"]
    nn_map = np.full(V, -1, dtype=np.int32)
    for c in range(256):
        mems = prep["cls_members"][prep["cls_off"][c]:prep["cls_off"][c + 1]]
        if len(mems) < 2:
            continue
        for w in mems:
            if is_glue[w] or tok_freq[w] < 30:
                continue
            mw = mh[w]
            best_o, best_v = -1, -1
            for cand in mems:
                if cand == w or is_glue[cand] or tok_freq[cand] < 20:
                    continue
                # Count shared MH attribute bits (syntax + semantic)
                ov = int(np.isin(mw, mh[cand]).sum())
                if ov > best_o:
                    best_o, best_v = ov, int(cand)
            if best_o >= 4:
                nn_map[w] = best_v

    # Find 200 real Val-100KB contexts where substituting ids[t-2] -> nn_map[ids[t-2]] creates an UNSEEN surface bigram (w', ids[t-1])!
    para_positions = []
    para_examples = []
    for t in range(96, N_va - 1):
        w2 = int(va_ids[t - 2])
        w2p = int(nn_map[w2])
        if w2p < 0:
            continue
        new_bg = (np.uint64(w2p) << np.uint64(13)) | np.uint64(va_ids[t - 1])
        pos = int(np.searchsorted(bg_k, new_bg))
        if pos < len(bg_k) and bg_k[pos] == new_bg:
            continue  # require strictly UNSEEN surface bigram after substitution!
        para_positions.append((t, w2, w2p))
        if len(para_examples) < 5:
            para_examples.append((vocab[w2].strip(), vocab[w2p].strip(), vocab[int(va_ids[t - 1])].strip(), vocab[int(va_ids[t])].strip()))
        if len(para_positions) >= 200:
            break

    # Build a concatenated validation stream of 200 96-token windows (original vs paraphrased at pos 94 -> predict pos 95)
    def _eval_windows(mod_sub: bool):
        win_L = 96
        M = len(para_positions)
        stream = np.zeros(M * win_L, dtype=np.uint16)
        eval_idx = np.zeros(M, dtype=np.int32)
        for i, (t, w2, w2p) in enumerate(para_positions):
            seg = va_ids[t - (win_L - 1):t + 1].copy()
            if mod_sub:
                seg[win_L - 3] = np.uint16(w2p)  # replace t-2 with unsupervised semantic neighbor!
            stream[i * win_L:(i + 1) * win_L] = seg
            eval_idx[i] = i * win_L + (win_L - 1)

        L = len(stream)
        st_b = np.zeros((L, 12), dtype=np.uint8); st_c = np.zeros(L, dtype=np.uint8)
        dt = np.zeros((L, 2), dtype=np.uint8); tp = np.zeros(L, dtype=np.uint8)
        et = np.zeros((L, 16), dtype=np.uint16); ec = np.zeros((L, 16), dtype=np.uint8); ecn = np.zeros(L, dtype=np.uint8)
        lib19.extract_v19_multihot_state_and_cache(
            L, 16, _ptr(stream, ctypes.c_uint16), _ptr(prep["pos_tok"], ctypes.c_uint8),
            _ptr(prep["topic_tok"], ctypes.c_uint8), _ptr(prep["tok_to_cls"], ctypes.c_uint8),
            _ptr(prep["mh_bits"], ctypes.c_uint8), _ptr(prep["is_glue"], ctypes.c_uint8),
            _ptr(prep["parity_toks"], ctypes.c_uint16), _ptr(prep["rare_tok"], ctypes.c_uint8),
            ctypes.c_uint16(prep["nl_id"]),
            _ptr(st_b, ctypes.c_uint8), _ptr(st_c, ctypes.c_uint8), _ptr(dt, ctypes.c_uint8), _ptr(tp, ctypes.c_uint8),
            _ptr(et, ctypes.c_uint16), _ptr(ec, ctypes.c_uint8), _ptr(ecn, ctypes.c_uint8),
        )
        # Map L1 cids, bkeys, p2c, p2w
        s1_t = compute_stage1_tier_keys(stream, prep["tok_to_cls"], prep["pos_tok"], tp, scale_mult=1)
        ck = prep["cls_keys"]; n_C = len(ck)
        scids = np.zeros((L, len(s1_t)), dtype=np.uint32); sccnt = np.zeros(L, dtype=np.uint8)
        for keys, valid, _, _ in s1_t:
            idx = np.where(valid)[0]
            pos = np.searchsorted(ck, keys[idx])
            ok = pos < n_C; ok[ok] &= (ck[pos[ok]] == keys[idx][ok])
            mi = idx[ok]; scids[mi, sccnt[mi]] = pos[ok].astype(np.uint32); sccnt[mi] += 1

        s2_t = compute_stage2_base_tiers(stream, prep["tok_to_cls"], prep["pos_tok"], tp, scale_mult=1)
        sbk = np.zeros((L, len(s2_t)), dtype=np.uint64); sbc = np.zeros(L, dtype=np.uint8)
        for bkeys, valid, _, _ in s2_t:
            idx = np.where(valid)[0]
            sbk[idx, sbc[idx]] = bkeys[idx]; sbc[idx] += 1

        # L1 Pass-2 Stage-1/2 keys on stream (100% exact v19 bit layouts + bitpairs!)
        u = stream.astype(np.uint64); c_arr = prep["tok_to_cls"][stream].astype(np.uint64)
        bs0 = (prep["mh_bits"][stream, 4] - 128).astype(np.uint64)
        def _sh(a, k): o = np.zeros(L, dtype=np.uint64); o[k:] = a[:-k]; return o
        t1, t2, t3, t4 = _sh(u, 1), _sh(u, 2), _sh(u, 3), _sh(u, 4)
        c1 = _sh(c_arr, 1); s1, s2, s3 = _sh(bs0, 1), _sh(bs0, 2), _sh(bs0, 3)
        dt0, dt1 = dt[:, 0].astype(np.uint64), dt[:, 1].astype(np.uint64)
        v1 = np.ones(L, dtype=bool); v1[:1] = False
        v2 = np.ones(L, dtype=bool); v2[:2] = False
        v3 = np.ones(L, dtype=bool); v3[:3] = False
        v4 = np.ones(L, dtype=bool); v4[:4] = False
        p2ck = prep["p2c_keys"]; n_p2c = len(p2ck)
        sp2c = np.zeros((L, 8), dtype=np.uint32); sp2cc = np.zeros(L, dtype=np.uint8)
        p2c_list = [
            ((np.uint64(23) << 56) | (dt0 << 13) | t1, v1 & (dt0 < 128)),
            ((np.uint64(24) << 56) | (dt1 << 13) | t1, v1 & (dt1 < 128)),
            ((np.uint64(25) << 56) | (s2  << 13) | t1, v2),
            ((np.uint64(26) << 56) | (s3  << 13) | t1, v3),
            ((np.uint64(27) << 56) | (dt0 << 8)  | c1, v1 & (dt0 < 128)),
            ((np.uint64(28) << 56) | (t4 << 39) | (t3 << 26) | (t2 << 13) | t1, v4),
        ]
        for keys, valid in p2c_list:
            idx = np.where(valid)[0]
            pos = np.searchsorted(p2ck, keys[idx])
            ok = pos < n_p2c; ok[ok] &= (p2ck[pos[ok]] == keys[idx][ok])
            mi = idx[ok]; ok2 = sp2cc[mi] < 8
            mi = mi[ok2]; sp2c[mi, sp2cc[mi]] = pos[ok][ok2].astype(np.uint32); sp2cc[mi] += 1
        # Also map v19 bitpairs (tiers 21 & 22) via lib19!
        p2_t21 = p2ck[(p2ck >> np.uint64(56)) == 21]
        p2_t22 = p2ck[(p2ck >> np.uint64(56)) == 22]
        pair2_cid = np.full(65536, 0xFFFFFFFF, dtype=np.uint32)
        if len(p2_t21) > 0:
            pair2_cid[(p2_t21 & np.uint64(0xFFFF)).astype(np.uint32)] = np.searchsorted(p2ck, p2_t21).astype(np.uint32)
        pair3_cid = np.full(65536, 0xFFFFFFFF, dtype=np.uint32)
        if len(p2_t22) > 0:
            pair3_cid[(p2_t22 & np.uint64(0xFFFF)).astype(np.uint32)] = np.searchsorted(p2ck, p2_t22).astype(np.uint32)
        lib19.map_bitpairs_to_cids_c(L, 8, _ptr(stream, ctypes.c_uint16), _ptr(prep["mh_bits"], ctypes.c_uint8),
                                     2, _ptr(pair2_cid, ctypes.c_uint32), _ptr(sp2c, ctypes.c_uint32), _ptr(sp2cc, ctypes.c_uint8))
        lib19.map_bitpairs_to_cids_c(L, 8, _ptr(stream, ctypes.c_uint16), _ptr(prep["mh_bits"], ctypes.c_uint8),
                                     3, _ptr(pair3_cid, ctypes.c_uint32), _ptr(sp2c, ctypes.c_uint32), _ptr(sp2cc, ctypes.c_uint8))

        sp2wbk = np.zeros((L, 6), dtype=np.uint64); sp2wbc = np.zeros(L, dtype=np.uint8)
        for bk, vl in [
            ((np.uint64(31) << 56) | (dt0 << 21) | (t1 << 8), v1 & (dt0 < 128)),
            ((np.uint64(32) << 56) | (dt1 << 21) | (t1 << 8), v1 & (dt1 < 128)),
            ((np.uint64(33) << 56) | (s2  << 21) | (t1 << 8), v2),
            ((np.uint64(34) << 56) | (dt0 << 34) | (t2 << 21) | (t1 << 8), v2 & (dt0 < 128)),
            ((np.uint64(35) << 56) | (s2  << 15) | (s1 << 8), v2),
            ((np.uint64(36) << 56) | ((t4 & 0x7FF) << 47) | (t3 << 34) | (t2 << 21) | (t1 << 8), v4),
        ]:
            idx = np.where(vl)[0]; sp2wbk[idx, sp2wbc[idx]] = bk[idx]; sp2wbc[idx] += 1

        # Build mini prep dict for stream
        sub_prep = dict(prep)
        sub_prep.update({
            "va_cids": scids, "va_ccnt": sccnt, "va_bkeys": sbk, "va_bcnt": sbc,
            "va_p2c_cids": sp2c, "va_p2c_ccnt": sp2cc, "va_p2w_bkeys": sp2wbk, "va_p2w_bcnt": sp2wbc,
            "va_st_bits": st_b, "va_st_cnt": st_c, "va_etok": et, "va_ech": ec, "va_ecnt": ecn,
        })

        # Extract Frozen 4.00 MB L1 latents causally on stream
        yc_s = prep["tok_to_cls"][stream]
        sw_off = np.zeros(L + 1, dtype=np.uint32); np.cumsum(prep["cls_sizes"][yc_s], out=sw_off[1:])
        # dummy true wids/p2w_cids (not needed for masks/p_top/dyn!)
        d_w = np.zeros((L, 1), dtype=np.uint32); d_wc = np.zeros(L, dtype=np.uint8)
        s_s1 = np.zeros(L, dtype=np.uint16); s_s2 = np.zeros(L, dtype=np.uint16)
        s_mf = np.zeros((L, 4), dtype=np.uint64); s_mc = np.zeros((L, 4), dtype=np.uint64); s_mp2 = np.zeros((L, 4), dtype=np.uint64)
        s_pt = np.zeros((L, 4), dtype=np.uint8); s_dy = np.zeros((L, 2), dtype=np.uint8); s_wt = np.zeros((L, 2), dtype=np.uint8)
        lib24.extract_l1_pass_and_masks_c(
            L, V, 256, scids.shape[1], 1, sp2c.shape[1], 1, 16, 1, 1,
            _ptr(stream, ctypes.c_uint16), _ptr(prep["mh_bits"], ctypes.c_uint8),
            _ptr(prep["tok_to_cls"], ctypes.c_uint8), _ptr(prep["tok_to_loc"], ctypes.c_uint8),
            _ptr(prep["cls_off"], ctypes.c_uint16), _ptr(prep["cid_is_local"], ctypes.c_uint8),
            _ptr(scids, ctypes.c_uint32), _ptr(sccnt, ctypes.c_uint8),
            _ptr(d_w, ctypes.c_uint32), _ptr(d_wc, ctypes.c_uint8),
            _ptr(sp2c, ctypes.c_uint32), _ptr(sp2cc, ctypes.c_uint8),
            _ptr(d_w, ctypes.c_uint32), _ptr(d_wc, ctypes.c_uint8),
            _ptr(st_b, ctypes.c_uint8), _ptr(st_c, ctypes.c_uint8),
            _ptr(et, ctypes.c_uint16), _ptr(ec, ctypes.c_uint8), _ptr(ecn, ctypes.c_uint8),
            _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN, _ptr(LOG2_Q16_LUT, ctypes.c_uint16),
            None, None, None, None, None, None, None, None, None, None,
            _ptr(l1_4mb["c_rp"], ctypes.c_uint32), _ptr(l1_4mb["c_ci"], ctypes.c_uint8), _ptr(l1_4mb["c_vi8"], ctypes.c_int8),
            _ptr(l1_4mb["mh1_rp"], ctypes.c_uint32), _ptr(l1_4mb["mh1_ci"], ctypes.c_uint8), _ptr(l1_4mb["mh1_vi8"], ctypes.c_int8),
            _ptr(l1_4mb["cs_rp"], ctypes.c_uint32), _ptr(l1_4mb["cs_ci"], ctypes.c_uint8), _ptr(l1_4mb["cs_vi8"], ctypes.c_int8),
            _ptr(l1_4mb["p2c_rp"], ctypes.c_uint32), _ptr(l1_4mb["p2c_ci"], ctypes.c_uint8), _ptr(l1_4mb["p2c_vi8"], ctypes.c_int8),
            _ptr(l1_4mb["w_rp"], ctypes.c_uint32), _ptr(l1_4mb["w_ci"], ctypes.c_uint8), _ptr(l1_4mb["w_vi8"], ctypes.c_int8),
            _ptr(l1_4mb["mh2_rp"], ctypes.c_uint32), _ptr(l1_4mb["mh2_ci"], ctypes.c_uint8), _ptr(l1_4mb["mh2_vi8"], ctypes.c_int8),
            _ptr(l1_4mb["ws_rp"], ctypes.c_uint32), _ptr(l1_4mb["ws_ci"], ctypes.c_uint8), _ptr(l1_4mb["ws_vi8"], ctypes.c_int8),
            _ptr(l1_4mb["p2w_rp"], ctypes.c_uint32), _ptr(l1_4mb["p2w_ci"], ctypes.c_uint8), _ptr(l1_4mb["p2w_vi8"], ctypes.c_int8),
            _ptr(l1_4mb["bias_cls"], ctypes.c_int32), _ptr(l1_4mb["w_echo_cls"], ctypes.c_int32),
            _ptr(l1_4mb["bias_wrd"], ctypes.c_int32), _ptr(l1_4mb["w_echo_wrd"], ctypes.c_int32),
            None, None, _ptr(sw_off, ctypes.c_uint32),
            _ptr(s_s1, ctypes.c_uint16), _ptr(s_s2, ctypes.c_uint16),
            _ptr(s_mf, ctypes.c_uint64), _ptr(s_mc, ctypes.c_uint64), _ptr(s_mp2, ctypes.c_uint64),
            _ptr(s_pt, ctypes.c_uint8), _ptr(s_dy, ctypes.c_uint8), _ptr(s_wt, ctypes.c_uint8),
        )
        sz = np.zeros((L, 8), dtype=np.uint8); szr = np.zeros((L, 6), dtype=np.uint8)
        szrc = np.zeros(L, dtype=np.uint8); szrt = np.zeros((L, 2), dtype=np.uint8)
        lib24.encode_l1_latents_and_roll_c(
            L, _ptr(s_mf, ctypes.c_uint64), _ptr(s_mc, ctypes.c_uint64), _ptr(s_mp2, ctypes.c_uint64),
            _ptr(s_pt, ctypes.c_uint8), _ptr(s_dy, ctypes.c_uint8),
            _ptr(lat["proto_A"], ctypes.c_uint64), _ptr(lat["proto_B"], ctypes.c_uint64),
            _ptr(lat["proto_Dsplit"], ctypes.c_uint64), _ptr(lat["macro_role16"], ctypes.c_uint8),
            _ptr(sz, ctypes.c_uint8), _ptr(szr, ctypes.c_uint8), _ptr(szrc, ctypes.c_uint8), _ptr(szrt, ctypes.c_uint8),
        )
        slat = {"z": sz, "z_roll": szr, "z_rcnt": szrc, "z_rtop": szrt, "dyn": s_dy}

        # Map L2 Stage-1 & static Stage-2 keys on stream
        def _map_l2_stream(l2_m, mode_m):
            c1_t = build_l2_stage1_tiers(sz, s_pt, s_dy, szrt, mode_m & 7)
            lk = l2_m["c1_keys"]; nlk = len(lk)
            sc1 = np.zeros((L, len(c1_t)), dtype=np.uint32); sc1c = np.zeros(L, dtype=np.uint8)
            for keys, valid, _, _ in c1_t:
                idx = np.where(valid)[0]
                pos = np.searchsorted(lk, keys[idx])
                ok = pos < nlk; ok[ok] &= (lk[pos[ok]] == keys[idx][ok])
                mi = idx[ok]; sc1[mi, sc1c[mi]] = pos[ok].astype(np.uint32); sc1c[mi] += 1
            s2_st = build_l2_stage2_tiers(sz, s_pt, s_dy, szrt, None, mode_m & 7, False)
            sbk2 = np.zeros((L, len(s2_st)), dtype=np.uint64); sbc2 = np.zeros(L, dtype=np.uint8)
            for bk, vl in s2_st:
                idx = np.where(vl)[0]; sbk2[idx, sbc2[idx]] = bk[idx]; sbc2[idx] += 1
            return sc1, sc1c, sbk2, sbc2

        sl2c1, sl2c1c, sl2bk, sl2bc = _map_l2_stream(l2_4mb, l2_mode)

        # Eval Flat 8.00 MB vs Stacked 4+4 MB at exact eval_idx positions
        empty_sp = {
            "p1_rp": np.zeros(2, dtype=np.uint32), "p1_ci": np.zeros(0, dtype=np.uint8), "p1_vi8": np.zeros(0, dtype=np.int8),
            "c1_rp": np.zeros(2, dtype=np.uint32), "c1_ci": np.zeros(0, dtype=np.uint8), "c1_vi8": np.zeros(0, dtype=np.int8),
            "p2_rp": np.zeros(2 * 256 + 1, dtype=np.uint32), "p2_ci": np.zeros(0, dtype=np.uint8), "p2_vi8": np.zeros(0, dtype=np.int8),
            "c2_rp": np.zeros(2, dtype=np.uint32), "c2_ci": np.zeros(0, dtype=np.uint8), "c2_vi8": np.zeros(0, dtype=np.int8),
        }
        e_f8 = eval_v24_model(
            lib24, stream, 10000, sub_prep, l1_8mb, None, 1, 1, 0, 0, 0, 1,
            None, np.zeros((L, 1), dtype=np.uint32), np.zeros(L, dtype=np.uint8),
            np.zeros((L, 1), dtype=np.uint64), np.zeros(L, dtype=np.uint8), None,
            res_sparse=empty_sp, return_scores=True,
        )
        e_l2 = eval_v24_model(
            lib24, stream, 10000, sub_prep, l1_4mb, None, 1, 1, 0, l2_mode, 1, 1,
            slat, sl2c1, sl2c1c, sl2bk, sl2bc, ht_l2c2,
            res_sparse=l2_4mb, bias_cls_res=l2_4mb["bias_cls_res"], bias_wrd_res=l2_4mb["bias_wrd_res"],
            return_scores=True,
        )
        b_f8 = per_token_bits(e_f8["cls_scores"], e_f8["wrd_scores"], e_f8["wrd_off"], stream,
                              prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"],
                              tau_c=ev_l1_8["tau_c"], tau_w=ev_l1_8["tau_w"])
        b_l2 = per_token_bits(e_l2["cls_scores"], e_l2["wrd_scores"], e_l2["wrd_off"], stream,
                              prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"],
                              tau_c=ev_l2_8["tau_c"], tau_w=ev_l2_8["tau_w"])
        blens = np.array([len(vocab[int(stream[i])].encode("utf-8")) for i in eval_idx], dtype=np.float64)
        e0_val = None
        if l2_e0 is not None:
            se0c1, se0c1c, se0bk, se0bc = _map_l2_stream(l2_e0, e0_mode)
            e_e0 = eval_v24_model(
                lib24, stream, 10000, sub_prep, l1_4mb, None, 1, 1, 0, e0_mode, 1, 1,
                slat, se0c1, se0c1c, se0bk, se0bc, ht_e0c2,
                res_sparse=l2_e0, bias_cls_res=l2_e0["bias_cls_res"], bias_wrd_res=l2_e0["bias_wrd_res"],
                return_scores=True,
            )
            b_e0 = per_token_bits(e_e0["cls_scores"], e_e0["wrd_scores"], e_e0["wrd_off"], stream,
                                  prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"],
                                  tau_c=ev_e0_8["tau_c"], tau_w=ev_e0_8["tau_w"])
            e0_val = float(b_e0[eval_idx].sum() / blens.sum())
        return float(b_f8[eval_idx].sum() / blens.sum()), float(b_l2[eval_idx].sum() / blens.sum()), e0_val

    if len(para_positions) >= 20:
        f8_orig, l2_orig, e0_orig = _eval_windows(mod_sub=False)
        f8_para, l2_para, e0_para = _eval_windows(mod_sub=True)
        print(f"  Evaluated {len(para_positions)} unseen-bigram paraphrase swaps | Samples: "
              + ", ".join(f"'{a}'->'{b}' before '{c}' (y='{y}')" for a, b, c, y in para_examples))
        print(f"  Flat L1 Joint (8.00 MB)         : Orig BPB={f8_orig:.3f} -> Para BPB={f8_para:.3f} (degrad={f8_para - f8_orig:+.3f})")
        if e0_orig is not None:
            print(f"  Stacked L1->L2 Same-Step (E0)   : Orig BPB={e0_orig:.3f} -> Para BPB={e0_para:.3f} (degrad={e0_para - e0_orig:+.3f}) | "
                  f"Para Advantage={e0_para - f8_para:+.3f} BPB")
        print(f"  Stacked L1->L2 Vertical (4+4 MB): Orig BPB={l2_orig:.3f} -> Para BPB={l2_para:.3f} (degrad={l2_para - l2_orig:+.3f}) | "
              f"Para Advantage={l2_para - f8_para:+.3f} BPB")

    # --- [DIAG 5] 50 Held-Out 80-Token Live Causal Rollouts (Flat 8 MB vs Stacked 4+4 MB) ---
    print("\n--- [DIAG 5] 50 Held-Out 80-Token Live Causal Rollouts (Flat 8.00 MB vs Stacked 4+4 MB, ZERO Cherry-Picking!) ---")
    ht_cls = build_ht_v24_py(lib24, prep["cls_keys"])
    ht_p2c = build_ht_v24_py(lib24, prep["p2c_keys"])
    ht_l2c1 = build_ht_v24_py(lib24, l2_4mb["c1_keys"])
    ht_e0c1 = build_ht_v24_py(lib24, l2_e0["c1_keys"]) if l2_e0 is not None else None

    # Pick 50 fixed article/sentence prefixes (24 tokens each) evenly spaced across Val-100KB
    prompts = []
    stride = (N_va - 120) // 50
    for i in range(50):
        s0 = 16 + i * stride
        # Snap forward to newline if within 16 tokens for clean starts
        for off in range(16):
            if int(va_ids[s0 + off]) == prep["nl_id"] and s0 + off + 25 < N_va:
                s0 = s0 + off + 1
                break
        prompts.append(va_ids[s0:s0 + 24].copy())

    def _run_rollouts(label: str, l1_sp_m: dict, has_l2: int, top_k: int,
                      l2_m: dict = l2_4mb, ht_c1_m=ht_l2c1, ht_c2_m=ht_l2c2, m_mask: int = l2_mode):
        outs = []
        loop4 = 0
        d2_list, d3_list = [], []
        early_ov, late_ov = [], []
        for pi, pr in enumerate(prompts):
            out_seq = np.zeros(len(pr) + 80, dtype=np.uint16)
            lib24.generate_rollout_v24_c(
                len(pr), 80, top_k, has_l2, m_mask, V, 256, ctypes.c_uint16(prep["nl_id"]),
                _ptr(pr, ctypes.c_uint16), _ptr(prep["mh_bits"], ctypes.c_uint8),
                _ptr(prep["is_glue"], ctypes.c_uint8), _ptr(prep["pos_tok"], ctypes.c_uint8),
                _ptr(prep["topic_tok"], ctypes.c_uint8), _ptr(prep["tok_to_cls"], ctypes.c_uint8),
                _ptr(prep["tok_to_loc"], ctypes.c_uint8), _ptr(prep["cls_off"], ctypes.c_uint16),
                _ptr(prep["cls_members"], ctypes.c_uint16), _ptr(prep["parity_toks"], ctypes.c_uint16),
                _ptr(prep["rare_tok"], ctypes.c_uint8), _ptr(prep["cid_is_local"], ctypes.c_uint8),
                _ptr(ht_cls[0], ctypes.c_uint64), _ptr(ht_cls[1], ctypes.c_uint32), ctypes.c_uint64(ht_cls[2]),
                _ptr(ht_p2c[0], ctypes.c_uint64), _ptr(ht_p2c[1], ctypes.c_uint32), ctypes.c_uint64(ht_p2c[2]),
                _ptr(prep["ht1_k"], ctypes.c_uint64), _ptr(prep["ht1_v"], ctypes.c_uint32), ctypes.c_uint64(int(prep["ht1_mask"])),
                _ptr(prep["ht2_k"], ctypes.c_uint64), _ptr(prep["ht2_v"], ctypes.c_uint32), ctypes.c_uint64(int(prep["ht2_mask"])),
                _ptr(l1_sp_m["c_rp"], ctypes.c_uint32), _ptr(l1_sp_m["c_ci"], ctypes.c_uint8), _ptr(l1_sp_m["c_vi8"], ctypes.c_int8),
                _ptr(l1_sp_m["mh1_rp"], ctypes.c_uint32), _ptr(l1_sp_m["mh1_ci"], ctypes.c_uint8), _ptr(l1_sp_m["mh1_vi8"], ctypes.c_int8),
                _ptr(l1_sp_m["cs_rp"], ctypes.c_uint32), _ptr(l1_sp_m["cs_ci"], ctypes.c_uint8), _ptr(l1_sp_m["cs_vi8"], ctypes.c_int8),
                _ptr(l1_sp_m["p2c_rp"], ctypes.c_uint32), _ptr(l1_sp_m["p2c_ci"], ctypes.c_uint8), _ptr(l1_sp_m["p2c_vi8"], ctypes.c_int8),
                _ptr(l1_sp_m["w_rp"], ctypes.c_uint32), _ptr(l1_sp_m["w_ci"], ctypes.c_uint8), _ptr(l1_sp_m["w_vi8"], ctypes.c_int8),
                _ptr(l1_sp_m["mh2_rp"], ctypes.c_uint32), _ptr(l1_sp_m["mh2_ci"], ctypes.c_uint8), _ptr(l1_sp_m["mh2_vi8"], ctypes.c_int8),
                _ptr(l1_sp_m["ws_rp"], ctypes.c_uint32), _ptr(l1_sp_m["ws_ci"], ctypes.c_uint8), _ptr(l1_sp_m["ws_vi8"], ctypes.c_int8),
                _ptr(l1_sp_m["p2w_rp"], ctypes.c_uint32), _ptr(l1_sp_m["p2w_ci"], ctypes.c_uint8), _ptr(l1_sp_m["p2w_vi8"], ctypes.c_int8),
                _ptr(l1_sp_m["bias_cls"], ctypes.c_int32), _ptr(l1_sp_m["w_echo_cls"], ctypes.c_int32),
                _ptr(l1_sp_m["bias_wrd"], ctypes.c_int32), _ptr(l1_sp_m["w_echo_wrd"], ctypes.c_int32),
                _ptr(lat["proto_A"] if has_l2 else None, ctypes.c_uint64),
                _ptr(lat["proto_B"] if has_l2 else None, ctypes.c_uint64),
                _ptr(lat["proto_Dsplit"] if has_l2 else None, ctypes.c_uint64),
                _ptr(lat["macro_role16"] if has_l2 else None, ctypes.c_uint8),
                _ptr(ht_c1_m[0] if has_l2 else None, ctypes.c_uint64), _ptr(ht_c1_m[1] if has_l2 else None, ctypes.c_uint32), ctypes.c_uint64(ht_c1_m[2] if has_l2 else 0),
                _ptr(ht_c2_m[0] if has_l2 else None, ctypes.c_uint64), _ptr(ht_c2_m[1] if has_l2 else None, ctypes.c_uint32), ctypes.c_uint64(ht_c2_m[2] if has_l2 else 0),
                _ptr(l2_m["p1_rp"] if has_l2 else None, ctypes.c_uint32), _ptr(l2_m["p1_ci"] if has_l2 else None, ctypes.c_uint8), _ptr(l2_m["p1_vi8"] if has_l2 else None, ctypes.c_int8),
                _ptr(l2_m["c1_rp"] if has_l2 else None, ctypes.c_uint32), _ptr(l2_m["c1_ci"] if has_l2 else None, ctypes.c_uint8), _ptr(l2_m["c1_vi8"] if has_l2 else None, ctypes.c_int8),
                _ptr(l2_m["p2_rp"] if has_l2 else None, ctypes.c_uint32), _ptr(l2_m["p2_ci"] if has_l2 else None, ctypes.c_uint8), _ptr(l2_m["p2_vi8"] if has_l2 else None, ctypes.c_int8),
                _ptr(l2_m["c2_rp"] if has_l2 else None, ctypes.c_uint32), _ptr(l2_m["c2_ci"] if has_l2 else None, ctypes.c_uint8), _ptr(l2_m["c2_vi8"] if has_l2 else None, ctypes.c_int8),
                _ptr(l2_m["bias_cls_res"] if has_l2 else None, ctypes.c_int32),
                _ptr(l2_m["bias_wrd_res"] if has_l2 else None, ctypes.c_int32),
                _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN, ctypes.c_uint64(24000 + pi * 131 + top_k),
                _ptr(out_seq, ctypes.c_uint16),
            )
            gen = out_seq[len(pr):]
            outs.append(out_seq)
            g4 = [tuple(gen[j:j + 4]) for j in range(len(gen) - 3)]
            if len(set(g4)) < len(g4):
                loop4 += 1
            g2 = [tuple(gen[j:j + 2]) for j in range(len(gen) - 1)]
            g3 = [tuple(gen[j:j + 3]) for j in range(len(gen) - 2)]
            d2_list.append(len(set(g2)) / max(1, len(g2)) * 100.0)
            d3_list.append(len(set(g3)) / max(1, len(g3)) * 100.0)

            # Semantic POPCNT topic retention (prompt content sem-bits vs early 1..40 & late 41..80)
            def _sem_set(toks):
                s = set()
                for tk in toks:
                    if not is_glue[tk]:
                        for b in mh[tk, 4:]:
                            s.add(int(b))
                return s
            ps = _sem_set(pr)
            if len(ps) > 0:
                early_ov.append(len(ps & _sem_set(gen[:40])) / len(ps) * 100.0)
                late_ov.append(len(ps & _sem_set(gen[40:])) / len(ps) * 100.0)

        e_m, l_m = float(np.mean(early_ov)), float(np.mean(late_ov))
        print(
            f"  [{label:<36s}] 4g-Loop={loop4/50.0*100.0:5.1f}% | Dist2/3={np.mean(d2_list):4.1f}/{np.mean(d3_list):4.1f}% | "
            f"TopicRet Early/Late={e_m:4.1f}%/{l_m:4.1f}% (drift={l_m - e_m:+5.1f}%)"
        )
        return outs

    r_f8_k1 = _run_rollouts("Flat L1 Joint 8.00 MB (K=1 Greedy)",    l1_8mb, 0, 1)
    if l2_e0 is not None:
        _run_rollouts("Stacked L1->L2 E0 SameStep (K=1)", l1_4mb, 1, 1, l2_e0, ht_e0c1, ht_e0c2, e0_mode)
    r_l2_k1 = _run_rollouts("Stacked L1->L2 F Full 4+4M (K=1)",      l1_4mb, 1, 1)
    r_f8_k4 = _run_rollouts("Flat L1 Joint 8.00 MB (K=4 Int-Sharp)", l1_8mb, 0, 4)
    r_e0_k4 = None
    if l2_e0 is not None:
        r_e0_k4 = _run_rollouts("Stacked L1->L2 E0 SameStep (K=4)", l1_4mb, 1, 4, l2_e0, ht_e0c1, ht_e0c2, e0_mode)
    r_l2_k4 = _run_rollouts("Stacked L1->L2 F Full 4+4M (K=4)",      l1_4mb, 1, 4)

    print("\n--- Unfiltered Fixed-Index Verbatim 80-Token Rollouts (Indices #0, #10, #25, K=4) ---")
    for idx in (0, 10, 25):
        pr_txt = "".join(vocab[int(x)] for x in prompts[idx]).replace("\n", " / ")
        f8_txt = "".join(vocab[int(x)] for x in r_f8_k4[idx][24:]).replace("\n", " / ")
        l2_txt = "".join(vocab[int(x)] for x in r_l2_k4[idx][24:]).replace("\n", " / ")
        print(f"  [Rollout #{idx}] Prompt : {pr_txt}")
        print(f"    Flat 8.00 MB  : {f8_txt}")
        if r_e0_k4 is not None:
            e0_txt = "".join(vocab[int(x)] for x in r_e0_k4[idx][24:]).replace("\n", " / ")
            print(f"    Stacked E0    : {e0_txt}")
        print(f"    Stacked F 4+4 : {l2_txt}")

    # --- [DIAG 6] 0-FP Binary Audit ---
    print("\n--- [DIAG 6] objdump -d Zero-FP Instruction Audit ---")
    for so_name, so_path in [("libtsetlin_v19.so", "/tmp/libtsetlin_v19.so"), ("libtsetlin_v24.so", KERNEL_V24_SO)]:
        cmd = f"objdump -d {so_path} | grep -E '\\b(v?(add|sub|mul|div|sqrt|fmadd|fmsub|cvt|ucomi|comi|mov)(ss|sd|ps|pd)|fld|fst|fadd|fmul|fdiv)\\b' | wc -l"
        cnt = int(subprocess.check_output(cmd, shell=True).decode().strip())
        print(f"  {so_name}: {cnt} FP instructions")

    # Summary Go / No-Go signal
    b_f8 = ev_l1_8["bpb_cal"]
    b_fc = ev_fc_8["bpb_cal"]
    b_l2 = ev_l2_8["bpb_cal"]
    print("\n" + "=" * 114)
    print(f"WALL #4 VERDICT SUMMARY (STRICT EQUAL-BYTE 8.00 MB CAP):")
    print(f"  Flat L1 Joint (8.00 MB)         : {b_f8:.3f} BPB | T1={ev_l1_8['top1']:.2f}%")
    print(f"  Flat Surface-Residual (4+4 MB)  : {b_fc:.3f} BPB | T1={ev_fc_8['top1']:.2f}%")
    if ev_e0_8 is not None:
        b_e0 = ev_e0_8["bpb_cal"]
        print(f"  Stacked L1->L2 Same-Step (E0)   : {b_e0:.3f} BPB | T1={ev_e0_8['top1']:.2f}% | "
              f"vs Flat-8M = {b_e0 - b_f8:+.3f} BPB | vs Surf-4+4 = {b_e0 - b_fc:+.3f} BPB")
    print(f"  Stacked L1->L2 Vertical (4+4 MB): {b_l2:.3f} BPB | T1={ev_l2_8['top1']:.2f}% | "
          f"vs Flat-8M = {b_l2 - b_f8:+.3f} BPB | vs Surf-4+4 = {b_l2 - b_fc:+.3f} BPB")
    print("=" * 114)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, default="all",
                        choices=["prep_l1", "latents", "train_pure_l2", "train_l2", "train_full_l2", "flat_ctrl", "eval", "all"])
    args = parser.parse_args()

    t_all = time.time()
    b2 = get_wikitext2_bpe8192()
    tr_ids = np.ascontiguousarray(b2["train_full_ids"], dtype=np.uint16)
    va_ids = np.ascontiguousarray(b2["val_100k_ids"], dtype=np.uint16)
    val_bytes = int(b2["val_100k_bytes"])
    vocab = b2["vocab"]
    V = len(vocab)

    lib19 = load_v19_kernel()
    lib24 = load_v24_kernel()

    print("=" * 114)
    print(f"v24 WALL #4 FALSIFICATION TEST — STACKED BOOLEAN DEPTH (L1 -> L2) vs EQUAL-BYTE FLAT L1 (Stage: {args.stage})")
    print(f"Dataset: WikiText-2 (BPE-8192) | Train={len(tr_ids):,} toks | Val-100KB={len(va_ids):,} toks ({val_bytes:,} B)")
    print("=" * 114)

    if args.stage in ("prep_l1", "all"):
        run_stage_prep_l1(lib19, lib24, tr_ids, va_ids, val_bytes, V, vocab, b2)
    if args.stage in ("latents", "all"):
        run_stage_latents(lib19, lib24, tr_ids, va_ids, val_bytes, V, vocab, b2)
    if args.stage in ("train_pure_l2", "all"):
        run_stage_train_pure_l2(lib19, lib24, tr_ids, va_ids, val_bytes, V, vocab, b2)
    if args.stage in ("train_l2", "all"):
        run_stage_train_l2(lib19, lib24, tr_ids, va_ids, val_bytes, V, vocab, b2)
    if args.stage in ("train_full_l2", "all"):
        run_stage_train_full_l2(lib19, lib24, tr_ids, va_ids, val_bytes, V, vocab, b2)
    if args.stage in ("flat_ctrl", "all"):
        run_stage_flat_ctrl(lib19, lib24, tr_ids, va_ids, val_bytes, V, vocab, b2)
    if args.stage in ("eval", "all"):
        run_stage_eval(lib19, lib24, tr_ids, va_ids, val_bytes, V, vocab, b2)

    print(f"\nTotal v24 wall time ({args.stage}): {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
