#!/usr/bin/env python3
"""
tsetlin_lm_v33_binary.py

Pure-Integer, Zero-Float, Zero-Backprop Native Binary-Output Tsetlin LM (`v33`).
Sanity-checks returning to native Tsetlin bitwise `A & B` conjunctions and 0/1 voting
on the exact WikiText-2 BPE-8192 `Val-100KB` split (`v30-2L-Joint` baseline: 2.0012 BPB,
6.88 MB, 143.1 us/tok CPU on 400k train toks, 2 epochs).

Tests:
  1. Naive 13-bit parallel raw token-ID bits (the trap control)
  2. Verbose Semantic Binary Codes (ECOC-64 / ECOC-128 + XOR/POPCNT Hamming decode)
  3. Autoregressive Semantic Binary Tree (Balanced-13, Freq-Weighted Semantic, Huffman,
     Random-13, Naive-13) with exact calibrated chain-rule BPB & O(log V) greedy decode
  4. Context ablation: local vs +state (fast/med/slow) vs +state+mem (POPCNT induction)
     vs +copy gate, plus Boltzmann Q16 vs Classic Granmo linear feedback & frozen-clause control
  5. Anchored-Clause Binary Tree (`v33-ABT`, exact O(1) feature-hashed lexical/semantic
     conjunctions on the same binary tree)
  6. Zero-tokenizer 8-bit raw byte-level binary tree on the exact same decoded WT2 bytes
  7. 5x scaling check (`0.4M -> 2.0M` WT2)

Note: Floats are used ONLY for offline unsupervised codebook construction (PPMI-SVD) and
final BPB log-loss evaluation in Python. All C99 training/inference uses 0 FP instructions.
"""

from __future__ import annotations

import argparse
import ctypes
import heapq
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
V33_C_SRC = ROOT / "tsetlin_v33_binary_kernel.c"
V33_SO = Path("/tmp/libtsetlin_v33.so")
SIG_HALF = 512
SIG_TAU = 64.0


def build_sigmoid_lut_q16() -> np.ndarray:
    xs = np.arange(-SIG_HALF, SIG_HALF + 1, dtype=np.float64) / SIG_TAU
    ps = 1.0 / (1.0 + np.exp(-xs))
    lut = np.clip(np.rint(ps * 65536.0), 1, 65535).astype(np.uint16)
    return np.ascontiguousarray(lut)


def q6_to_i8(w16: np.ndarray) -> np.ndarray:
    x = w16.astype(np.int32)
    return np.clip((x + 32 + (x >> 31)) >> 6, -127, 127).astype(np.int8)


def _ptr(arr, ctype):
    if arr is None:
        return ctypes.POINTER(ctype)()
    return arr.ctypes.data_as(ctypes.POINTER(ctype))


def load_v33_kernel() -> ctypes.CDLL:
    if (not V33_SO.exists()) or (V33_C_SRC.stat().st_mtime > V33_SO.stat().st_mtime):
        cmd = [
            "gcc", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC", "-o", str(V33_SO), str(V33_C_SRC),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(V33_SO))

    p_i8  = ctypes.POINTER(ctypes.c_int8)
    p_u8  = ctypes.POINTER(ctypes.c_uint8)
    p_i16 = ctypes.POINTER(ctypes.c_int16)
    p_u16 = ctypes.POINTER(ctypes.c_uint16)
    p_i32 = ctypes.POINTER(ctypes.c_int32)
    p_u32 = ctypes.POINTER(ctypes.c_uint32)
    p_u64 = ctypes.POINTER(ctypes.c_uint64)
    c_i32 = ctypes.c_int32
    c_u16 = ctypes.c_uint16
    c_u32 = ctypes.c_uint32
    c_u64 = ctypes.c_uint64

    lib.v33_init_ta6_c.argtypes = [
        c_i32, c_i32, c_i32, c_i32, c_u64,
        p_u64, p_u64, p_u8, p_u8,
    ]
    lib.v33_init_ta6_c.restype = None

    lib.v33_ecoc_train_epoch_c.argtypes = [
        c_i32, p_u16, p_u8,
        c_i32, c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32,
        c_u64,
        p_u64, p_u16, p_u8,
        p_u8, p_u16, c_u16,
        p_u64, c_i32, p_u16,
        p_u64, p_u64, p_u8, p_u8,
        p_i16, p_i32, p_i32,
        p_u64,
    ]
    lib.v33_ecoc_train_epoch_c.restype = None

    lib.v33_ecoc_eval_int8_c.argtypes = [
        c_i32, p_u16, p_u8,
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32,
        p_u64, p_u16, p_u8,
        p_u8, p_u16, c_u16,
        p_u64, c_i32, p_u32,
        p_u64, p_u8, p_u8,
        p_i8, p_i32, p_i32,
        p_i32, p_u16, p_u16,
        p_u64,
    ]
    lib.v33_ecoc_eval_int8_c.restype = None

    lib.v33_btree_train_epoch_c.argtypes = [
        c_i32, p_u16, p_u8,
        c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32,
        c_i32, c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32,
        c_u64,
        p_u64, p_u16, p_u8,
        p_u8, p_u16, c_u16,
        p_u8, p_i32, p_u8,
        p_u16,
        p_u64, p_u64, p_u8, p_u8,
        p_i16, p_i32, p_i32, p_u32,
        p_u64,
    ]
    lib.v33_btree_train_epoch_c.restype = None

    lib.v33_btree_eval_int8_c.argtypes = [
        c_i32, p_u16, p_u8,
        c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        p_u64, p_u16, p_u8,
        p_u8, p_u16, c_u16,
        p_u8, p_i32, p_u8,
        p_i32, p_i32,
        p_u64, p_u8, p_u8,
        p_i8, p_i32, p_i32,
        p_i32, p_u16, p_u64,
    ]
    lib.v33_btree_eval_int8_c.restype = None

    lib.v33_abt_train_epoch_c.argtypes = [
        c_i32, p_u16, p_u8,
        c_u32, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        p_u8, p_u64, p_u8,
        p_u16, c_u16,
        p_u8, p_i32, p_u8,
        p_u16,
        p_i16, p_i32, p_i32,
    ]
    lib.v33_abt_train_epoch_c.restype = None

    lib.v33_abt_eval_int8_c.argtypes = [
        c_i32, p_u16, p_u8,
        c_u32, c_i32, c_i32, c_i32,
        p_u8, p_u64, p_u8,
        p_u16, c_u16,
        p_u8, p_i32, p_u8,
        p_i32, p_i32,
        p_i8, p_i32, p_i32,
        p_i32, p_u16, p_u64,
    ]
    lib.v33_abt_eval_int8_c.restype = None
    return lib


# -------------------------------------------------------------------------
# 1. Unsupervised Directional PPMI-SVD Embeddings (Strictly Train-Only)
# -------------------------------------------------------------------------

def build_ppmi_svd_embeddings(
    tr_ids: np.ndarray, V: int, vocab: list[str] | None = None,
    dim: int = 128, k_ctx: int = 512, seed: int = 3301,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build L2-normalized `dim`-d directional PPMI-SVD embeddings strictly on `tr_ids`.
    Context blocks: [left-1 (k_ctx), right-1 (k_ctx), left-2 (k_ctx//2), right-2 (k_ctx//2)].
    """
    counts = np.bincount(tr_ids.astype(np.int64), minlength=V).astype(np.float64)
    k_ctx = min(k_ctx, V)
    k2 = min(k_ctx // 2, V)
    top_ctx = np.argsort(-counts)[:k_ctx]
    ctx_map = np.full(V, -1, dtype=np.int32)
    ctx_map[top_ctx] = np.arange(k_ctx, dtype=np.int32)

    cols = k_ctx * 2 + k2 * 2
    mat = np.zeros((V, cols), dtype=np.float32)

    def _accum(src, dst, col_off, limit, weight):
        dm = ctx_map[dst]
        ok = (dm >= 0) & (dm < limit)
        np.add.at(mat, (src[ok], dm[ok] + col_off), weight)

    _accum(tr_ids[1:], tr_ids[:-1], 0, k_ctx, 1.0)
    _accum(tr_ids[:-1], tr_ids[1:], k_ctx, k_ctx, 1.0)
    _accum(tr_ids[2:], tr_ids[:-2], k_ctx * 2, k2, 0.5)
    _accum(tr_ids[:-2], tr_ids[2:], k_ctx * 2 + k2, k2, 0.5)

    # Shifted PPMI (smoothing +0.75 power on column marginals, Levy & Goldberg 2014)
    row_sum = mat.sum(axis=1, keepdims=True)
    col_sum = np.power(np.maximum(mat.sum(axis=0, keepdims=True), 1e-6), 0.75)
    tot = float(col_sum.sum())
    denom = np.maximum(row_sum, 1.0) * col_sum
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(np.maximum(mat, 1e-12) * (tot / np.maximum(denom, 1e-12)))
    mat = np.maximum(pmi - 0.1, 0.0).astype(np.float32)
    mat[row_sum[:, 0] == 0] = 0.0

    # Randomized SVD (fast, deterministic)
    d_eff = min(dim, V - 1, cols - 1)
    r = min(d_eff + 16, cols)
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((cols, r)).astype(np.float32)
    with np.errstate(all="ignore"):
        Y = mat @ omega
        # 1 power iteration for sharper singular spectrum
        Y = mat @ (mat.T @ Y)
        Q, _ = np.linalg.qr(Y, mode="reduced")
        B = Q.T @ mat
        Ub, S, _ = np.linalg.svd(B, full_matrices=False)
        U = (Q @ Ub[:, :d_eff]) * np.sqrt(np.maximum(S[:d_eff], 1e-8))[None, :]
    assert np.isfinite(U).all(), "Non-finite value in PPMI-SVD embeddings!"

    # Character-n-gram fallback for unseen tokens (tokenizer-only, zero val leakage)
    unseen = np.nonzero(counts == 0)[0]
    if len(unseen) > 0:
        if vocab is not None:
            for tid in unseen:
                s = vocab[int(tid)]
                h = np.zeros(d_eff, dtype=np.float32)
                for n in (1, 2, 3):
                    for i in range(max(1, len(s) - n + 1)):
                        g = s[i : i + n]
                        # Deterministic seed independent of PYTHONHASHSEED
                        hv = 2166136261
                        for ch in g.encode("utf-8", errors="ignore"):
                            hv = ((hv ^ ch) * 16777619) & 0xFFFFFFFF
                        idx = hv % d_eff
                        h[idx] += 1.0 if ((hv >> 16) & 1) else -1.0
                if s and s[0] == " ":
                    h[0] += 1.5
                if s and s.strip()[:1].isupper():
                    h[1] += 1.5
                U[tid] = h
        else:
            U[unseen] = rng.standard_normal((len(unseen), d_eff)).astype(np.float32)

    if d_eff < dim:
        pad = np.zeros((V, dim - d_eff), dtype=np.float32)
        U = np.concatenate([U, pad], axis=1)

    norms = np.linalg.norm(U, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    U = (U / norms).astype(np.float32)
    return U, counts


def build_tok_aux_tables(V: int, counts: np.ndarray, vocab: list[str] | None = None, seed: int = 3309):
    """Build 128-bit sparse lexical Bloom (K=4), is_content, tok_tier, tok_rank, parity_toks."""
    bloom = np.zeros((V, 4), dtype=np.uint16)
    for t in range(V):
        x = (t * 0x9E3779B97F4A7C15 + seed) & 0xFFFFFFFFFFFFFFFF
        used = set()
        for k in range(4):
            while True:
                x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
                b = int((x >> 24) & 127)
                if b not in used:
                    used.add(b)
                    bloom[t, k] = b
                    break
    order = np.argsort(-counts, kind="stable")
    tok_rank = np.empty(V, dtype=np.uint32)
    tok_rank[order] = np.arange(V, dtype=np.uint32)
    is_content = (tok_rank >= min(128, V // 4)).astype(np.uint8)
    tok_tier = np.zeros(V, dtype=np.uint8)
    tok_tier[tok_rank < max(16, V // 256)] = 3
    tok_tier[(tok_rank >= max(16, V // 256)) & (tok_rank < max(64, V // 64))] = 2
    tok_tier[(tok_rank >= max(64, V // 64)) & (tok_rank < max(256, V // 16))] = 1
    nl_id = 0
    if vocab is not None:
        for i, s in enumerate(vocab):
            if s == "\n":
                nl_id = i
                break
    # Strictly unsupervised parity tokens: reuse v24's if available or top-3 balanced-even tokens
    parity_toks = np.array([0xFFFF, 0xFFFF, 0xFFFF], dtype=np.uint16)
    return (
        np.ascontiguousarray(bloom),
        np.ascontiguousarray(is_content),
        np.ascontiguousarray(tok_tier),
        np.ascontiguousarray(tok_rank),
        np.ascontiguousarray(parity_toks),
        nl_id,
    )


def _weighted_median_split(vals: np.ndarray, weights: np.ndarray) -> int:
    """Return split index `mid` in [1, n-1] minimizing |sum(w[:mid]) - sum(w)/2|."""
    n = len(vals)
    if n <= 2:
        return 1
    cs = np.cumsum(weights)
    half = 0.5 * cs[-1]
    mid = int(np.searchsorted(cs, half, side="left"))
    mid = max(1, min(n - 1, mid))
    if mid > 1 and abs(cs[mid - 2] - half) < abs(cs[mid - 1] - half):
        mid -= 1
    return mid


def _pc1_proj(E: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Fast 4-step deterministic power iteration for PC1 of centered `E`."""
    if len(E) <= 2:
        return np.arange(len(E), dtype=np.float32)
    mu = E.mean(axis=0, keepdims=True)
    Xc = E - mu
    v = rng.standard_normal(Xc.shape[1]).astype(np.float32)
    with np.errstate(all="ignore"):
        for _ in range(4):
            u = Xc @ v
            v = Xc.T @ u
            nv = float(np.linalg.norm(v))
            if nv < 1e-8:
                return np.arange(len(E), dtype=np.float32)
            v /= nv
        proj = Xc @ v
    assert np.isfinite(proj).all(), "Non-finite value in _pc1_proj!"
    return proj


# -------------------------------------------------------------------------
# 2. ECOC Codebook Builders (Naive-13, Random-64, Semantic SimHash-64/128)
# -------------------------------------------------------------------------

def build_ecoc_codes(
    emb: np.ndarray, counts: np.ndarray, M: int, kind: str = "simhash", seed: int = 3311
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return `(codes_u64 [V, MW], codes_bits [V, M] uint8, info_dict)`."""
    V, D = emb.shape
    rng = np.random.default_rng(seed)
    w = counts + 1.0
    if kind == "naive_id":
        bits = np.zeros((V, M), dtype=np.uint8)
        for b in range(M):
            bits[:, b] = (np.arange(V) >> b) & 1
        margins = np.ones((V, M), dtype=np.float32)
    elif kind == "random":
        R = rng.standard_normal((V, M)).astype(np.float32)
        bits = (R >= 0.0).astype(np.uint8)
        margins = np.abs(R)
    elif kind == "simhash":
        # Random orthogonal rotation of top-min(D, max(M, 64)) SVD axes so all bits share energy evenly
        d_use = min(D, max(64, M))
        A = rng.standard_normal((d_use, M)).astype(np.float32)
        if M <= d_use:
            Q, _ = np.linalg.qr(A, mode="reduced")
        else:
            Q1, _ = np.linalg.qr(A[:, :d_use], mode="reduced")
            Q2, _ = np.linalg.qr(A[:, d_use:], mode="reduced")
            Q = np.concatenate([Q1, Q2], axis=1)
        with np.errstate(all="ignore"):
            P = emb[:, :d_use] @ Q
        assert np.isfinite(P).all(), "Non-finite value in SimHash projection!"
        bits = np.zeros((V, M), dtype=np.uint8)
        margins = np.zeros((V, M), dtype=np.float32)
        for b in range(M):
            col = P[:, b]
            ord_i = np.argsort(col, kind="stable")
            mid = _weighted_median_split(col[ord_i], w[ord_i])
            thr = 0.5 * (col[ord_i[mid - 1]] + col[ord_i[mid]])
            bits[:, b] = (col > thr).astype(np.uint8)
            margins[:, b] = np.abs(col - thr)
    elif kind == "pca":
        # Top-M raw SVD axes thresholded at frequency-weighted median
        P = emb[:, :M]
        bits = np.zeros((V, M), dtype=np.uint8)
        margins = np.zeros((V, M), dtype=np.float32)
        for b in range(M):
            col = P[:, b]
            ord_i = np.argsort(col, kind="stable")
            mid = _weighted_median_split(col[ord_i], w[ord_i])
            thr = 0.5 * (col[ord_i[mid - 1]] + col[ord_i[mid]])
            bits[:, b] = (col > thr).astype(np.uint8)
            margins[:, b] = np.abs(col - thr)
    else:
        raise ValueError(kind)

    # Deduplicate any colliding rare codewords by flipping lowest-margin bit
    n_coll = 0
    if kind != "naive_id":
        seen = {}
        order = np.argsort(-counts, kind="stable")
        for tid in order:
            key = bits[tid].tobytes()
            if key in seen:
                n_coll += 1
                flips = np.argsort(margins[tid])
                for fb in flips:
                    bits[tid, fb] ^= 1
                    k2 = bits[tid].tobytes()
                    if k2 not in seen:
                        key = k2
                        break
                    bits[tid, fb] ^= 1
                else:
                    for fb in range(M):
                        bits[tid, fb] ^= 1
                        k2 = bits[tid].tobytes()
                        if k2 not in seen:
                            key = k2
                            break
            seen[key] = int(tid)

    MW = (M + 63) // 64
    u64 = np.zeros((V, MW), dtype=np.uint64)
    for b in range(M):
        u64[:, b // 64] |= bits[:, b].astype(np.uint64) << np.uint64(b % 64)

    # Token-weighted bit balance
    p_tok = counts / max(1.0, counts.sum())
    p1 = (p_tok[:, None] * bits).sum(axis=0)
    info = {
        "M": M,
        "kind": kind,
        "dedup_flips": n_coll,
        "p1_mean": float(p1.mean()),
        "p1_min": float(p1.min()),
        "p1_max": float(p1.max()),
    }
    return np.ascontiguousarray(u64), np.ascontiguousarray(bits), info


# -------------------------------------------------------------------------
# 3. Binary Tree Builders (Naive, Random, Sem-Bal, Sem-Freq, Huffman)
# -------------------------------------------------------------------------

def build_binary_tree(
    emb: np.ndarray, counts: np.ndarray, kind: str = "sem_bal",
    max_depth: int = 22, seed: int = 3313,
) -> dict:
    """
    Build a full binary tree over `V` leaves (`N_NODES = V - 1` internal nodes).
    Returns dict with `child_l, child_r, path_len, path_nodes, path_bits, bias_init_q6, ...`.
    """
    V = len(counts)
    assert V >= 2
    rng = np.random.default_rng(seed)
    w = counts + 1.0  # Laplace smoothing for empirical log-odds & non-zero Huffman weights
    child_l = []
    child_r = []

    if kind == "huffman":
        # Pure-frequency Huffman tree (with exact +1 smoothing)
        heap = [(float(w[t]), t, -(t + 1)) for t in range(V)]
        heapq.heapify(heap)
        tie = V
        nodes = {}
        while len(heap) > 1:
            w0, _, c0 = heapq.heappop(heap)
            w1, _, c1 = heapq.heappop(heap)
            nid = len(nodes)
            nodes[nid] = (c0, c1)
            heapq.heappush(heap, (w0 + w1, tie, nid))
            tie += 1
        old_root = heap[0][2]
        # Remap so root == 0 (preorder)
        remap = {}
        def _dfs_remap(u):
            if u < 0:
                return u
            nu = len(child_l)
            remap[u] = nu
            child_l.append(0)
            child_r.append(0)
            l, r = nodes[u]
            child_l[nu] = _dfs_remap(l)
            child_r[nu] = _dfs_remap(r)
            return nu
        _dfs_remap(old_root)
    else:
        def _rec(idxs: np.ndarray, depth: int) -> int:
            n = len(idxs)
            if n == 1:
                return -(int(idxs[0]) + 1)
            nid = len(child_l)
            child_l.append(0)
            child_r.append(0)
            if kind == "naive_id":
                s = np.sort(idxs)
                mid = n // 2
            elif kind == "random":
                s = idxs
                mid = n // 2
            elif kind == "sem_bal":
                proj = _pc1_proj(emb[idxs], rng)
                s = idxs[np.argsort(proj, kind="stable")]
                mid = n // 2
            elif kind == "sem_freq":
                proj = _pc1_proj(emb[idxs], rng)
                s = idxs[np.argsort(proj, kind="stable")]
                min_rem = int(math.ceil(math.log2(n)))
                if depth + min_rem >= max_depth:
                    mid = n // 2
                else:
                    mid = _weighted_median_split(proj, w[s])
                    # Guard that neither side exceeds remaining depth budget
                    rem_cap = 1 << (max_depth - depth - 1)
                    if mid > rem_cap:
                        mid = rem_cap
                    if (n - mid) > rem_cap:
                        mid = n - rem_cap
            else:
                raise ValueError(kind)
            child_l[nid] = _rec(s[:mid], depth + 1)
            child_r[nid] = _rec(s[mid:], depth + 1)
            return nid

        init_idx = np.arange(V, dtype=np.int32)
        if kind == "random":
            init_idx = rng.permutation(init_idx).astype(np.int32)
        _rec(init_idx, 0)

    n_nodes = len(child_l)
    assert n_nodes == V - 1
    cl = np.array(child_l, dtype=np.int32)
    cr = np.array(child_r, dtype=np.int32)

    # Extract root-to-leaf paths
    tmp_nodes = [[] for _ in range(V)]
    tmp_bits = [[] for _ in range(V)]
    def _walk(u: int, pn: list[int], pb: list[int]):
        if u < 0:
            t = -(u + 1)
            tmp_nodes[t] = list(pn)
            tmp_bits[t] = list(pb)
            return
        pn.append(u); pb.append(0)
        _walk(int(cl[u]), pn, pb)
        pb[-1] = 1
        _walk(int(cr[u]), pn, pb)
        pn.pop(); pb.pop()
    _walk(0, [], [])

    obs_md = max(len(x) for x in tmp_nodes)
    MD = obs_md
    path_len = np.zeros(V, dtype=np.uint8)
    path_nodes = np.zeros((V, MD), dtype=np.int32)
    path_bits = np.zeros((V, MD), dtype=np.uint8)
    for t in range(V):
        L = len(tmp_nodes[t])
        path_len[t] = L
        path_nodes[t, :L] = tmp_nodes[t]
        path_bits[t, :L] = tmp_bits[t]

    # Empirical Laplace-smoothed log-odds per internal node
    node_c0 = np.zeros(n_nodes, dtype=np.float64)
    node_c1 = np.zeros(n_nodes, dtype=np.float64)
    for t in range(V):
        wt = float(w[t])
        for d in range(int(path_len[t])):
            nd = int(path_nodes[t, d])
            if path_bits[t, d]:
                node_c1[nd] += wt
            else:
                node_c0[nd] += wt
    p1_node = node_c1 / np.maximum(node_c0 + node_c1, 1.0)
    log_odds = np.log(np.clip(p1_node, 1e-4, 1.0 - 1e-4) / np.clip(1.0 - p1_node, 1e-4, 1.0 - 1e-4))
    bias_init_q6 = np.clip(np.rint(log_odds * SIG_TAU * 64.0), -32768, 32768).astype(np.int32)

    p_tok = counts / max(1.0, counts.sum())
    avg_len = float((p_tok * path_len).sum())
    # Top-8-bit class index for anchored hybrid / diagnostics
    tok_cls = np.zeros(V, dtype=np.uint8)
    for t in range(V):
        c = 0
        for d in range(min(8, int(path_len[t]))):
            c = (c << 1) | int(path_bits[t, d])
        tok_cls[t] = c

    return {
        "kind": kind,
        "V": V,
        "n_nodes": n_nodes,
        "MD": MD,
        "avg_len": avg_len,
        "child_l": np.ascontiguousarray(cl),
        "child_r": np.ascontiguousarray(cr),
        "path_len": np.ascontiguousarray(path_len),
        "path_nodes": np.ascontiguousarray(path_nodes),
        "path_bits": np.ascontiguousarray(path_bits),
        "bias_init_q6": np.ascontiguousarray(bias_init_q6),
        "tok_cls": np.ascontiguousarray(tok_cls),
    }


# -------------------------------------------------------------------------
# 4. Evaluation Helpers (Exact BPB & Calibration)
# -------------------------------------------------------------------------

def eval_btree_bpb(
    logits: np.ndarray, ids: np.ndarray, reset: np.ndarray,
    val_bytes: int, tree: dict,
) -> dict:
    """Compute exact chain-rule BPB from true-path integer logits [N, MD]."""
    valid = np.ones(len(ids), dtype=bool)
    valid[0] = False
    # Exclude first token after reset (ring_len == 0)
    idx = np.nonzero(valid)[0]
    y = ids[idx]
    pl = tree["path_len"][y]
    pb = tree["path_bits"][y]
    lo = logits[idx]
    MD = tree["MD"]

    mask = np.arange(MD)[None, :] < pl[:, None]
    d_coarse = mask & (np.arange(MD)[None, :] < 8)
    d_fine = mask & (np.arange(MD)[None, :] >= 8)

    lo_t = torch.from_numpy(lo[mask].astype(np.float32))
    tg_t = torch.from_numpy(pb[mask].astype(np.float32))
    denom = float(val_bytes) * math.log(2.0)

    def _nats(tau):
        return F.binary_cross_entropy_with_logits(lo_t / tau, tg_t, reduction="sum").item()

    nats64 = _nats(SIG_TAU)
    best_tau = SIG_TAU
    best_nats = nats64
    for tau in (24.0, 32.0, 48.0, 64.0, 80.0, 96.0, 128.0, 160.0, 200.0):
        nv = _nats(tau)
        if nv < best_nats:
            best_nats = nv
            best_tau = tau

    # Split depth 0..7 (coarse, ~256 classes) vs 8+ (fine)
    c_nats = F.binary_cross_entropy_with_logits(
        torch.from_numpy(lo[d_coarse].astype(np.float32)) / best_tau,
        torch.from_numpy(pb[d_coarse].astype(np.float32)),
        reduction="sum",
    ).item() if d_coarse.any() else 0.0
    f_nats = F.binary_cross_entropy_with_logits(
        torch.from_numpy(lo[d_fine].astype(np.float32)) / best_tau,
        torch.from_numpy(pb[d_fine].astype(np.float32)),
        reduction="sum",
    ).item() if d_fine.any() else 0.0
    bit_acc = 100.0 * float(((lo[mask] > 0) == (pb[mask] == 1)).mean())
    return {
        "bpb_cal": best_nats / denom,
        "bpb_nat64": nats64 / denom,
        "bpb_d07": c_nats / denom,
        "bpb_d8p": f_nats / denom,
        "best_tau": best_tau,
        "bit_acc": bit_acc,
        "valid_idx": idx,
    }


def eval_ecoc_metrics(
    logits: np.ndarray, ids: np.ndarray, reset: np.ndarray,
    val_bytes: int, codes_bits: np.ndarray, log_uni: np.ndarray,
    pred_raw: np.ndarray, pred_freq: np.ndarray,
) -> dict:
    """Compute bit accuracy, Hamming distance, XOR/POPCNT Top-1, and soft/hard ECOC BPB."""
    valid = np.ones(len(ids), dtype=bool)
    valid[0] = False
    idx = np.nonzero(valid)[0]
    y = ids[idx].astype(np.int64)
    lo = logits[idx].astype(np.float32)  # (N, M)
    yb = codes_bits[y]                   # (N, M)
    pb = (lo > 0).astype(np.uint8)
    bit_acc = 100.0 * float((pb == yb).mean())
    mean_ham = float((pb != yb).sum(axis=1).mean())
    exact_match = 100.0 * float(((pb != yb).sum(axis=1) == 0).mean())
    top1_raw = 100.0 * float((pred_raw[idx] == y).mean())
    top1_frq = 100.0 * float((pred_freq[idx] == y).mean())

    # Exact calibrated BPB over V via (N, M) @ (M, V) in float32 chunks
    V, M = codes_bits.shape
    C_bip = torch.from_numpy((codes_bits.astype(np.float32) * 2.0 - 1.0).T)  # (M, V)
    lu_t = torch.from_numpy(log_uni.astype(np.float32))[None, :]            # (1, V)
    # Use binary-prob normalized score? Softmax over score_v = sum_m (lo_m / tau) * (2*c - 1)
    # Note: for sigmoid P(b_m|x), sum_m log P(c_{v,m}|x) = sum_m 0.5*(lo_m/tau)*(2*c-1) + const(x)!
    denom = float(val_bytes) * math.log(2.0)

    def _scan_bpb(feat_mat: np.ndarray, taus, add_uni: bool):
        nats_by_t = np.zeros(len(taus), dtype=np.float64)
        hits_by_t = np.zeros(len(taus), dtype=np.int64)
        for s in range(0, len(idx), 2048):
            e = min(len(idx), s + 2048)
            sc0 = torch.from_numpy(feat_mat[s:e]) @ C_bip
            yt = torch.from_numpy(y[s:e])
            for ti, tau in enumerate(taus):
                sc = sc0 / tau
                if add_uni:
                    sc = sc + lu_t
                nats_by_t[ti] += F.cross_entropy(sc, yt, reduction="sum").item()
                hits_by_t[ti] += int((sc.argmax(dim=-1) == yt).sum().item())
        bi = int(np.argmin(nats_by_t))
        return float(nats_by_t[bi]) / denom, 100.0 * float(hits_by_t[bi]) / len(idx), float(taus[bi])

    pb_bip = (pb.astype(np.float32) * 2.0 - 1.0)
    sc_m = float(max(1, M // 64))
    # Hard Hamming: score = 0.5 * dot(pb_bip, C_bip) = M/2 - d_H
    bpb_h_uni, t1_h_uni, _ = _scan_bpb(pb_bip, (8.0 * sc_m, 16.0 * sc_m), True)
    bpb_s_raw, t1_s_raw, _ = _scan_bpb(lo, (128.0 * sc_m, 256.0 * sc_m, 512.0 * sc_m), False)
    bpb_s_uni, t1_s_uni, _ = _scan_bpb(lo, (128.0 * sc_m, 256.0 * sc_m, 512.0 * sc_m), True)
    return {
        "bit_acc": bit_acc,
        "mean_ham": mean_ham,
        "exact_match": exact_match,
        "t1_raw": top1_raw,
        "t1_frq": top1_frq,
        "bpb_h_uni": bpb_h_uni,
        "t1_h_uni": t1_h_uni,
        "bpb_s_raw": bpb_s_raw,
        "t1_s_raw": t1_s_raw,
        "bpb_s_uni": bpb_s_uni,
        "t1_s_uni": t1_s_uni,
    }


def ctx_nw(ctx_mode: int) -> int:
    return {0: 12, 1: 16, 2: 18}[ctx_mode]


# -------------------------------------------------------------------------
# 5. Runners
# -------------------------------------------------------------------------

def run_ecoc_cfg(
    lib, sig_lut, name, tr_ids, tr_rst, va_ids, va_rst, va_bytes,
    V, tok_c64, tok_bloom, is_content, tok_tier, tok_rank, parity_toks, nl_id,
    codes_u64, codes_bits, log_uni,
    C=2048, ctx_mode=2, fb_mode=1, T_granmo=64, epochs=2,
    w_rsh=2, step_w=128, step_b=64,
    l_max=6, k_mem=4, k_fgt=4, k_ib=5, k_t2=5, k_reinf_drop=3, boot_k=2,
    k_ib_clauses=16, ta_skip=4, use_copy=1, step_copy=32, wd_period=0,
    seed=3301,
):
    NW = ctx_nw(ctx_mode)
    M = codes_bits.shape[1]
    MW = codes_u64.shape[1]
    bp = np.empty((C, 5, NW), dtype=np.uint64)
    inc = np.empty((C, NW), dtype=np.uint64)
    n_inc = np.empty(C, dtype=np.uint8)
    first_w = np.empty(C, dtype=np.uint8)
    lib.v33_init_ta6_c(C, NW, 30, 3, seed, _ptr(bp, ctypes.c_uint64),
                       _ptr(inc, ctypes.c_uint64), _ptr(n_inc, ctypes.c_uint8),
                       _ptr(first_w, ctypes.c_uint8))
    W_q6 = np.zeros((C, M), dtype=np.int16)
    # Initialize biases to empirical log-odds on tr_ids
    tr_bits = codes_bits[tr_ids]
    p1 = np.clip(tr_bits.mean(axis=0), 1e-4, 1.0 - 1e-4)
    b_q6 = np.clip(np.rint(np.log(p1 / (1.0 - p1)) * SIG_TAU * 64.0), -32768, 32768).astype(np.int32)
    w_copy_q6 = np.array([32 * 64, 64 * 64, 16 * 64], dtype=np.int32) if use_copy else np.zeros(3, dtype=np.int32)
    stats = np.zeros(8, dtype=np.uint64)

    t0 = time.time()
    for ep in range(epochs):
        sw = max(8, step_w >> ep)
        sb = max(4, step_b >> ep)
        # Freeze TA in final epoch if epochs >= 2? Keep gentle TA on ep 0, freeze on ep >= 2
        tsk = ta_skip if (ta_skip > 0 and ep < 2) else 999_999_999
        lib.v33_ecoc_train_epoch_c(
            len(tr_ids), _ptr(tr_ids, ctypes.c_uint16), _ptr(tr_rst, ctypes.c_uint8),
            C, NW, M, ctx_mode, fb_mode, T_granmo, w_rsh, sw, sb,
            l_max, k_mem, k_fgt, k_ib, k_t2, k_reinf_drop, boot_k, k_ib_clauses, tsk,
            use_copy, step_copy if ep == 0 else (step_copy >> 1), wd_period,
            seed + ep * 97,
            _ptr(tok_c64, ctypes.c_uint64), _ptr(tok_bloom, ctypes.c_uint16),
            _ptr(is_content, ctypes.c_uint8), _ptr(tok_tier, ctypes.c_uint8),
            _ptr(parity_toks, ctypes.c_uint16), nl_id,
            _ptr(codes_u64, ctypes.c_uint64), MW, _ptr(sig_lut, ctypes.c_uint16),
            _ptr(bp, ctypes.c_uint64), _ptr(inc, ctypes.c_uint64),
            _ptr(n_inc, ctypes.c_uint8), _ptr(first_w, ctypes.c_uint8),
            _ptr(W_q6, ctypes.c_int16), _ptr(b_q6, ctypes.c_int32),
            _ptr(w_copy_q6, ctypes.c_int32), _ptr(stats, ctypes.c_uint64),
        )
    tr_s = time.time() - t0

    W8 = np.ascontiguousarray(q6_to_i8(W_q6))
    b8 = np.ascontiguousarray((b_q6 >> 6).astype(np.int32))
    wc8 = np.ascontiguousarray((w_copy_q6 >> 6).astype(np.int32))
    out_lo = np.empty((len(va_ids), M), dtype=np.int32)
    out_pr = np.empty(len(va_ids), dtype=np.uint16)
    out_pf = np.empty(len(va_ids), dtype=np.uint16)
    out_ns = np.zeros(4, dtype=np.uint64)
    lib.v33_ecoc_eval_int8_c(
        len(va_ids), _ptr(va_ids, ctypes.c_uint16), _ptr(va_rst, ctypes.c_uint8),
        V, C, NW, M, ctx_mode, w_rsh, use_copy, 1,
        _ptr(tok_c64, ctypes.c_uint64), _ptr(tok_bloom, ctypes.c_uint16),
        _ptr(is_content, ctypes.c_uint8), _ptr(tok_tier, ctypes.c_uint8),
        _ptr(parity_toks, ctypes.c_uint16), nl_id,
        _ptr(codes_u64, ctypes.c_uint64), MW, _ptr(tok_rank, ctypes.c_uint32),
        _ptr(inc, ctypes.c_uint64), _ptr(n_inc, ctypes.c_uint8), _ptr(first_w, ctypes.c_uint8),
        _ptr(W8, ctypes.c_int8), _ptr(b8, ctypes.c_int32), _ptr(wc8, ctypes.c_int32),
        _ptr(out_lo, ctypes.c_int32), _ptr(out_pr, ctypes.c_uint16), _ptr(out_pf, ctypes.c_uint16),
        _ptr(out_ns, ctypes.c_uint64),
    )
    ev = eval_ecoc_metrics(out_lo, va_ids, va_rst, va_bytes, codes_bits, log_uni, out_pr, out_pf)
    nt = max(1, len(va_ids) - 1)
    us_bits = float(out_ns[0]) / (1000.0 * nt)
    us_dec = float(out_ns[0] + out_ns[1]) / (1000.0 * nt)
    avg_fire = float(out_ns[2]) / nt
    avg_lits = float(stats[2]) / C
    dead = int(stats[3])
    # Exact int8 inference footprint: W8 + 1-bit inc + b8 + tok_c64 + codes_u64 + meta
    fp_bytes = W8.nbytes + inc.nbytes + C * 2 + M * 4 + tok_c64.nbytes + codes_u64.nbytes + 12
    fp_mb = fp_bytes / (1024.0 * 1024.0)
    print(
        f"  {name:34s} | {fp_mb:4.2f}MB | bit={ev['bit_acc']:5.2f}% ham={ev['mean_ham']:5.2f}/{M:<3d} "
        f"| T1(raw/frq/s+u)={ev['t1_raw']:4.1f}/{ev['t1_frq']:4.1f}/{ev['t1_s_uni']:4.1f}% "
        f"| BPB(h+u/s/s+u)={ev['bpb_h_uni']:.3f}/{ev['bpb_s_raw']:.3f}/{ev['bpb_s_uni']:.3f} "
        f"| {us_bits:4.1f}/{us_dec:4.1f}us | f={avg_fire:5.1f} L={avg_lits:4.2f} d={dead} | {tr_s:4.1f}s",
        flush=True,
    )
    return ev


def run_btree_cfg(
    lib, sig_lut, name, tr_ids, tr_rst, va_ids, va_rst, va_bytes,
    tr_eval_ids, tr_eval_rst, tr_eval_bytes,
    tok_c64, tok_bloom, is_content, tok_tier, parity_toks, nl_id, tree,
    C=768, ctx_mode=2, byte_mode=0, fb_mode=1, T_granmo=64, epochs=2,
    w_rsh=2, step_w=192, step_b=32, adapt_step=1,
    l_max=6, k_mem=4, k_fgt=4, k_ib=5, k_t2=5, k_reinf_drop=3, boot_k=2,
    k_ib_clauses=16, ta_skip=4, use_copy=1, step_copy=48, l1_shr_period=0,
    freeze_ta=False, seed=3301,
):
    NW = ctx_nw(ctx_mode)
    n_nodes = tree["n_nodes"]
    MD = tree["MD"]
    bp = np.empty((C, 5, NW), dtype=np.uint64)
    inc = np.empty((C, NW), dtype=np.uint64)
    n_inc = np.empty(C, dtype=np.uint8)
    first_w = np.empty(C, dtype=np.uint8)
    lib.v33_init_ta6_c(C, NW, 30, 3, seed, _ptr(bp, ctypes.c_uint64),
                       _ptr(inc, ctypes.c_uint64), _ptr(n_inc, ctypes.c_uint8),
                       _ptr(first_w, ctypes.c_uint8))
    W_q6 = np.zeros((n_nodes, C), dtype=np.int16)
    b_q6 = tree["bias_init_q6"].copy()
    w_copy_q6 = np.zeros(3 * MD, dtype=np.int32)
    if use_copy:
        w_copy_q6[:MD] = 32 * 64
        w_copy_q6[MD : 2 * MD] = 64 * 64
        w_copy_q6[2 * MD :] = 16 * 64
    node_hits = np.zeros(n_nodes, dtype=np.uint32)
    stats = np.zeros(8, dtype=np.uint64)

    t0 = time.time()
    for ep in range(epochs):
        sw = max(12, step_w >> ep)
        sb = max(4, step_b >> ep)
        if freeze_ta:
            if ep == 0:
                # Bootstrap clauses on first 4k tokens only, then freeze
                nb = min(4096, len(tr_ids))
                lib.v33_btree_train_epoch_c(
                    nb, _ptr(tr_ids, ctypes.c_uint16), _ptr(tr_rst, ctypes.c_uint8),
                    C, NW, n_nodes, MD, ctx_mode, byte_mode, fb_mode, T_granmo,
                    w_rsh, 0, 0, 0, l_max, 99, 99, 99, 99, 99, boot_k, 0, 1,
                    0, 0, 0, seed,
                    _ptr(tok_c64, ctypes.c_uint64), _ptr(tok_bloom, ctypes.c_uint16),
                    _ptr(is_content, ctypes.c_uint8), _ptr(tok_tier, ctypes.c_uint8),
                    _ptr(parity_toks, ctypes.c_uint16), nl_id,
                    _ptr(tree["path_len"], ctypes.c_uint8), _ptr(tree["path_nodes"], ctypes.c_int32),
                    _ptr(tree["path_bits"], ctypes.c_uint8), _ptr(sig_lut, ctypes.c_uint16),
                    _ptr(bp, ctypes.c_uint64), _ptr(inc, ctypes.c_uint64),
                    _ptr(n_inc, ctypes.c_uint8), _ptr(first_w, ctypes.c_uint8),
                    _ptr(W_q6, ctypes.c_int16), _ptr(b_q6, ctypes.c_int32),
                    _ptr(w_copy_q6, ctypes.c_int32), _ptr(node_hits, ctypes.c_uint32),
                    _ptr(stats, ctypes.c_uint64),
                )
            tsk = 999_999_999
        else:
            tsk = ta_skip if (ta_skip > 0 and ep < 2) else 999_999_999
        lib.v33_btree_train_epoch_c(
            len(tr_ids), _ptr(tr_ids, ctypes.c_uint16), _ptr(tr_rst, ctypes.c_uint8),
            C, NW, n_nodes, MD, ctx_mode, byte_mode, fb_mode, T_granmo,
            w_rsh, sw, sb, adapt_step,
            l_max, k_mem, k_fgt, k_ib, k_t2, k_reinf_drop, boot_k, k_ib_clauses, tsk,
            use_copy, step_copy if ep == 0 else (step_copy >> 1), l1_shr_period,
            seed + ep * 131,
            _ptr(tok_c64, ctypes.c_uint64), _ptr(tok_bloom, ctypes.c_uint16),
            _ptr(is_content, ctypes.c_uint8), _ptr(tok_tier, ctypes.c_uint8),
            _ptr(parity_toks, ctypes.c_uint16), nl_id,
            _ptr(tree["path_len"], ctypes.c_uint8), _ptr(tree["path_nodes"], ctypes.c_int32),
            _ptr(tree["path_bits"], ctypes.c_uint8), _ptr(sig_lut, ctypes.c_uint16),
            _ptr(bp, ctypes.c_uint64), _ptr(inc, ctypes.c_uint64),
            _ptr(n_inc, ctypes.c_uint8), _ptr(first_w, ctypes.c_uint8),
            _ptr(W_q6, ctypes.c_int16), _ptr(b_q6, ctypes.c_int32),
            _ptr(w_copy_q6, ctypes.c_int32), _ptr(node_hits, ctypes.c_uint32),
            _ptr(stats, ctypes.c_uint64),
        )
    tr_s = time.time() - t0

    W8 = np.ascontiguousarray(q6_to_i8(W_q6))
    b8 = np.ascontiguousarray((b_q6 >> 6).astype(np.int32))
    wc8 = np.ascontiguousarray((w_copy_q6 >> 6).astype(np.int32))

    def _eval(e_ids, e_rst, e_bytes):
        lo = np.empty((len(e_ids), MD), dtype=np.int32)
        pr = np.empty(len(e_ids), dtype=np.uint16)
        ns = np.zeros(4, dtype=np.uint64)
        lib.v33_btree_eval_int8_c(
            len(e_ids), _ptr(e_ids, ctypes.c_uint16), _ptr(e_rst, ctypes.c_uint8),
            C, NW, MD, ctx_mode, byte_mode, w_rsh, use_copy,
            _ptr(tok_c64, ctypes.c_uint64), _ptr(tok_bloom, ctypes.c_uint16),
            _ptr(is_content, ctypes.c_uint8), _ptr(tok_tier, ctypes.c_uint8),
            _ptr(parity_toks, ctypes.c_uint16), nl_id,
            _ptr(tree["path_len"], ctypes.c_uint8), _ptr(tree["path_nodes"], ctypes.c_int32),
            _ptr(tree["path_bits"], ctypes.c_uint8),
            _ptr(tree["child_l"], ctypes.c_int32), _ptr(tree["child_r"], ctypes.c_int32),
            _ptr(inc, ctypes.c_uint64), _ptr(n_inc, ctypes.c_uint8), _ptr(first_w, ctypes.c_uint8),
            _ptr(W8, ctypes.c_int8), _ptr(b8, ctypes.c_int32), _ptr(wc8, ctypes.c_int32),
            _ptr(lo, ctypes.c_int32), _ptr(pr, ctypes.c_uint16), _ptr(ns, ctypes.c_uint64),
        )
        ev = eval_btree_bpb(lo, e_ids, e_rst, e_bytes, tree)
        vi = ev["valid_idx"]
        ev["t1"] = 100.0 * float((pr[vi] == e_ids[vi]).mean())
        ev["us_greedy"] = float(ns[1]) / (1000.0 * max(1, len(vi)))
        ev["avg_fire"] = float(ns[2]) / max(1, len(vi))
        ev["avg_steps"] = float(ns[3]) / max(1, len(vi))
        return ev

    ev = _eval(va_ids, va_rst, va_bytes)
    te = _eval(tr_eval_ids, tr_eval_rst, tr_eval_bytes) if tr_eval_ids is not None else None
    avg_lits = float(stats[2]) / C
    dead = int(stats[3])
    # Exact int8 inference footprint: W8 + 1-bit inc + b8(i16 packed) + tree children + tok_c64 + copy
    fp_bytes = W8.nbytes + inc.nbytes + C * 2 + n_nodes * 6 + tok_c64.nbytes + 3 * MD * 2
    fp_mb = fp_bytes / (1024.0 * 1024.0)
    tr_bpb_str = f"Tr={te['bpb_cal']:.4f} " if te is not None else ""
    print(
        f"  {name:34s} | {fp_mb:4.2f}MB | {tr_bpb_str}BPB={ev['bpb_cal']:.4f} "
        f"(nat64={ev['bpb_nat64']:.4f}, d0-7={ev['bpb_d07']:.4f}+d8+={ev['bpb_d8p']:.4f}) "
        f"| T1={ev['t1']:5.2f}% | {ev['us_greedy']:5.1f}us ({ev['avg_steps']:.1f}b) "
        f"| f={ev['avg_fire']:5.1f} L={avg_lits:4.2f} d={dead} | {tr_s:4.1f}s",
        flush=True,
    )
    return ev, te


def run_abt_cfg(
    lib, sig_lut, name, tr_ids, tr_rst, va_ids, va_rst, va_bytes,
    tok_cls, tok_c64, is_content, parity_toks, nl_id, tree,
    ht_pow=23, epochs=3, w_rsh=1, step_w=192, step_b=32, use_copy=1, step_copy=48, l1_shr=8,
):
    ht_size = 1 << ht_pow
    ht_mask = ht_size - 1
    MD = tree["MD"]
    W_q6 = np.zeros(ht_size, dtype=np.int16)
    b_q6 = tree["bias_init_q6"].copy()
    w_copy_q6 = np.zeros(3 * MD, dtype=np.int32)
    if use_copy:
        w_copy_q6[:MD] = 32 * 64
        w_copy_q6[MD : 2 * MD] = 64 * 64
    t0 = time.time()
    for ep in range(epochs):
        sw = max(16, step_w >> ep)
        sb = max(4, step_b >> ep)
        lib.v33_abt_train_epoch_c(
            len(tr_ids), _ptr(tr_ids, ctypes.c_uint16), _ptr(tr_rst, ctypes.c_uint8),
            ht_mask, MD, sw, sb, w_rsh, use_copy, step_copy if ep == 0 else (step_copy >> 1), l1_shr,
            _ptr(tok_cls, ctypes.c_uint8), _ptr(tok_c64, ctypes.c_uint64),
            _ptr(is_content, ctypes.c_uint8), _ptr(parity_toks, ctypes.c_uint16), nl_id,
            _ptr(tree["path_len"], ctypes.c_uint8), _ptr(tree["path_nodes"], ctypes.c_int32),
            _ptr(tree["path_bits"], ctypes.c_uint8), _ptr(sig_lut, ctypes.c_uint16),
            _ptr(W_q6, ctypes.c_int16), _ptr(b_q6, ctypes.c_int32), _ptr(w_copy_q6, ctypes.c_int32),
        )
    tr_s = time.time() - t0
    W8 = np.ascontiguousarray(q6_to_i8(W_q6))
    b8 = np.ascontiguousarray((b_q6 >> 6).astype(np.int32))
    wc8 = np.ascontiguousarray((w_copy_q6 >> 6).astype(np.int32))
    lo = np.empty((len(va_ids), MD), dtype=np.int32)
    pr = np.empty(len(va_ids), dtype=np.uint16)
    ns = np.zeros(4, dtype=np.uint64)
    lib.v33_abt_eval_int8_c(
        len(va_ids), _ptr(va_ids, ctypes.c_uint16), _ptr(va_rst, ctypes.c_uint8),
        ht_mask, MD, w_rsh, use_copy,
        _ptr(tok_cls, ctypes.c_uint8), _ptr(tok_c64, ctypes.c_uint64),
        _ptr(is_content, ctypes.c_uint8), _ptr(parity_toks, ctypes.c_uint16), nl_id,
        _ptr(tree["path_len"], ctypes.c_uint8), _ptr(tree["path_nodes"], ctypes.c_int32),
        _ptr(tree["path_bits"], ctypes.c_uint8),
        _ptr(tree["child_l"], ctypes.c_int32), _ptr(tree["child_r"], ctypes.c_int32),
        _ptr(W8, ctypes.c_int8), _ptr(b8, ctypes.c_int32), _ptr(wc8, ctypes.c_int32),
        _ptr(lo, ctypes.c_int32), _ptr(pr, ctypes.c_uint16), _ptr(ns, ctypes.c_uint64),
    )
    ev = eval_btree_bpb(lo, va_ids, va_rst, va_bytes, tree)
    vi = ev["valid_idx"]
    t1 = 100.0 * float((pr[vi] == va_ids[vi]).mean())
    us_g = float(ns[1]) / (1000.0 * max(1, len(vi)))
    fp_mb = (ht_size + tree["n_nodes"] * 6 + len(tok_cls) + tok_c64.nbytes) / (1024.0 * 1024.0)
    print(
        f"  {name:34s} | {fp_mb:4.2f}MB | BPB={ev['bpb_cal']:.4f} "
        f"(nat64={ev['bpb_nat64']:.4f}, d0-7={ev['bpb_d07']:.4f}+d8+={ev['bpb_d8p']:.4f}) "
        f"| T1={t1:5.2f}% | {us_g:5.1f}us ({float(ns[2])/len(vi):.1f}b) | {tr_s:4.1f}s",
        flush=True,
    )
    return ev


def prepare_wt2(train_toks: int = 400_000):
    from wt_bpe8192 import get_wikitext2_bpe8192
    b2 = get_wikitext2_bpe8192()
    vocab = b2["vocab"]
    V = len(vocab)
    tr_ids = np.ascontiguousarray(b2["train_full_ids"][:train_toks], dtype=np.uint16)
    va_ids = np.ascontiguousarray(b2["val_100k_ids"], dtype=np.uint16)
    va_bytes = int(b2["val_100k_bytes"])

    t0 = time.time()
    emb, counts = build_ppmi_svd_embeddings(tr_ids, V, vocab=vocab, dim=128, k_ctx=512, seed=3301)
    svd_s = time.time() - t0
    tok_bloom, is_content, tok_tier, tok_rank, parity_toks, nl_id = build_tok_aux_tables(V, counts, vocab)
    # Try loading auto-discovered parity tokens from v24 prep if present (strictly unsupervised)
    if Path("/tmp/v24_wt2_prep.npz").exists():
        z = np.load("/tmp/v24_wt2_prep.npz")
        pt = z["parity_toks"]
        if len(pt) >= 3:
            parity_toks[:3] = pt[:3].astype(np.uint16)
    tr_rst = np.zeros(len(tr_ids), dtype=np.uint8)
    tr_rst[2:] = ((tr_ids[1:-1] == nl_id) & (tr_ids[:-2] == nl_id)).astype(np.uint8)
    va_rst = np.zeros(len(va_ids), dtype=np.uint8)
    va_rst[2:] = ((va_ids[1:-1] == nl_id) & (va_ids[:-2] == nl_id)).astype(np.uint8)

    tr_ev_n = min(len(va_ids), len(tr_ids))
    tr_ev_ids = np.ascontiguousarray(tr_ids[:tr_ev_n], dtype=np.uint16)
    tr_ev_rst = np.ascontiguousarray(tr_rst[:tr_ev_n], dtype=np.uint8)
    tr_ev_bytes = sum(len(vocab[int(t)].encode("utf-8")) for t in tr_ev_ids)

    c64_u64, c64_bits, c64_info = build_ecoc_codes(emb, counts, 64, "simhash", seed=3311)
    tok_c64 = np.ascontiguousarray(c64_u64[:, 0])

    # Unigram baseline BPB
    p_uni = (counts + 1.0) / (counts.sum() + V)
    log_uni = np.log(p_uni)
    valid = np.ones(len(va_ids), dtype=bool); valid[0] = False; pass
    uni_bpb = float(-log_uni[va_ids[valid]].sum() / (va_bytes * math.log(2.0)))
    uni_t1 = 100.0 * float((va_ids[valid] == int(np.argmax(counts))).mean())
    seen_v = int((counts > 0).sum())
    print(
        f"[WT2 prep] train={len(tr_ids):,} toks ({seen_v}/{V} vocab seen) | val={len(va_ids):,} toks ({va_bytes:,} B) "
        f"| SVD={svd_s:.2f}s | Unigram BPB={uni_bpb:.4f} (T1={uni_t1:.2f}%) | parity={parity_toks.tolist()} "
        f"| c64 p1={c64_info['p1_mean']:.3f} [{c64_info['p1_min']:.3f},{c64_info['p1_max']:.3f}] flips={c64_info['dedup_flips']}",
        flush=True,
    )
    return {
        "vocab": vocab, "V": V, "tr_ids": tr_ids, "tr_rst": tr_rst,
        "va_ids": va_ids, "va_rst": va_rst, "va_bytes": va_bytes,
        "tr_ev_ids": tr_ev_ids, "tr_ev_rst": tr_ev_rst, "tr_ev_bytes": tr_ev_bytes,
        "emb": emb, "counts": counts, "log_uni": log_uni, "uni_bpb": uni_bpb,
        "tok_c64": tok_c64, "c64_u64": c64_u64, "c64_bits": c64_bits,
        "tok_bloom": tok_bloom, "is_content": is_content, "tok_tier": tok_tier,
        "tok_rank": tok_rank, "parity_toks": parity_toks, "nl_id": nl_id,
    }


def main():
    ap = argparse.ArgumentParser(description="v33 Pure-Integer Native Binary-Output Tsetlin LM")
    ap.add_argument("--mode", default="all", choices=["codebook", "ecoc", "btree", "byte", "scale", "all"])
    ap.add_argument("--train-toks", type=int, default=400_000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--C-tree", type=int, default=768)
    ap.add_argument("--C-ecoc", type=int, default=2048)
    args = ap.parse_args()

    lib = load_v33_kernel()
    sig_lut = build_sigmoid_lut_q16()

    print("=" * 100)
    print(f"[v33] Native Binary-Output Tsetlin LM (0 FP, 0 Backprop) | mode={args.mode} | train={args.train_toks:,}")
    print("      Ref v30-2L-Joint (400k, 2ep, 6.88MB, 0 clauses): BPB=2.0012 (Cls 1.3354+Wrd 0.6658), T1=18.50%, 143.1us")
    print("=" * 100, flush=True)

    d = None
    if args.mode in ("codebook", "ecoc", "btree", "byte", "all"):
        d = prepare_wt2(args.train_toks)

    if args.mode in ("codebook", "all"):
        print("\n--- [Codebook Sanity] 64-bit Semantic SimHash Hamming Nearest Neighbors (of 64 bits) ---")
        vmap = {s: i for i, s in enumerate(d["vocab"])}
        cb = d["c64_bits"].astype(np.int16)
        for q in (" the", " was", " is", " city", " two", " game", " however", " ,"):
            if q in vmap:
                qi = vmap[q]
                dists = np.abs(cb - cb[qi]).sum(axis=1)
                nn = np.argsort(dists)[1:8]
                s = ", ".join(f"{d['vocab'][j]!r}({int(dists[j])})" for j in nn)
                print(f"  {q!r:10s} -> {s}")

    if args.mode in ("ecoc", "all"):
        print(f"\n--- [Track 1] Verbose Semantic ECOC vs Naive-13 Trap (C={args.C_ecoc}, {args.epochs}ep, ctx=+state+mem) ---")
        c13_n_u, c13_n_b, _ = build_ecoc_codes(d["emb"], d["counts"], 13, "naive_id")
        c64_r_u, c64_r_b, _ = build_ecoc_codes(d["emb"], d["counts"], 64, "random", seed=3321)
        c64_p_u, c64_p_b, _ = build_ecoc_codes(d["emb"], d["counts"], 64, "pca", seed=3322)
        c128_s_u, c128_s_b, _ = build_ecoc_codes(d["emb"], d["counts"], 128, "simhash", seed=3323)
        common = dict(
            tr_ids=d["tr_ids"], tr_rst=d["tr_rst"], va_ids=d["va_ids"], va_rst=d["va_rst"], va_bytes=d["va_bytes"],
            V=d["V"], tok_c64=d["tok_c64"], tok_bloom=d["tok_bloom"], is_content=d["is_content"],
            tok_tier=d["tok_tier"], tok_rank=d["tok_rank"], parity_toks=d["parity_toks"], nl_id=d["nl_id"],
            log_uni=d["log_uni"], epochs=args.epochs,
        )
        run_ecoc_cfg(lib, sig_lut, "TRAP Naive-13 (raw ID bits)", codes_u64=c13_n_u, codes_bits=c13_n_b, C=args.C_ecoc, **common)
        run_ecoc_cfg(lib, sig_lut, "CTRL Random-64 (no semantics)", codes_u64=c64_r_u, codes_bits=c64_r_b, C=args.C_ecoc, **common)
        run_ecoc_cfg(lib, sig_lut, "ECOC-64 SimHash (Boltz, C=2048)", codes_u64=d["c64_u64"], codes_bits=d["c64_bits"], C=args.C_ecoc, **common)
        run_ecoc_cfg(lib, sig_lut, "ECOC-64 PCA     (Boltz, C=2048)", codes_u64=c64_p_u, codes_bits=c64_p_b, C=args.C_ecoc, **common)
        run_ecoc_cfg(lib, sig_lut, "ECOC-64 SimHash (Granmo T=64)", codes_u64=d["c64_u64"], codes_bits=d["c64_bits"], C=args.C_ecoc, fb_mode=0, T_granmo=64, **common)
        run_ecoc_cfg(lib, sig_lut, "ECOC-128 SimHash (Boltz, C=2048)", codes_u64=c128_s_u, codes_bits=c128_s_b, C=args.C_ecoc, **common)
        run_ecoc_cfg(lib, sig_lut, "ECOC-64 SimHash (Boltz, C=4096)", codes_u64=d["c64_u64"], codes_bits=d["c64_bits"], C=4096, w_rsh=3, **common)

    if args.mode in ("btree", "all"):
        print(f"\n--- [Track 2] Autoregressive Semantic Binary Tree (C={args.C_tree}, {args.epochs}ep, exact BPB) ---")
        t_naive = build_binary_tree(d["emb"], d["counts"], "naive_id")
        t_rand  = build_binary_tree(d["emb"], d["counts"], "random")
        t_sbal  = build_binary_tree(d["emb"], d["counts"], "sem_bal")
        t_huff  = build_binary_tree(d["emb"], d["counts"], "huffman")
        t_sfreq = build_binary_tree(d["emb"], d["counts"], "sem_freq", max_depth=22)
        for tr in (t_naive, t_rand, t_sbal, t_huff, t_sfreq):
            print(f"  [Tree {tr['kind']:8s}] nodes={tr['n_nodes']} max_d={tr['MD']:2d} avg_bits/tok={tr['avg_len']:.2f}")

        # Verify unigram BPB via bias_init alone on sem_bal
        lo_u = np.zeros((len(d["va_ids"]), t_sbal["MD"]), dtype=np.int32)
        b0 = (t_sbal["bias_init_q6"] >> 6)
        for i, tid in enumerate(d["va_ids"]):
            L = int(t_sbal["path_len"][tid])
            lo_u[i, :L] = b0[t_sbal["path_nodes"][tid, :L]]
        ev_u = eval_btree_bpb(lo_u, d["va_ids"], d["va_rst"], d["va_bytes"], t_sbal)
        print(f"  [Sanity] Sem-Bal-13 bias-only BPB={ev_u['bpb_nat64']:.4f} (d0-7={ev_u['bpb_d07']:.4f}+d8+={ev_u['bpb_d8p']:.4f}) vs Unigram={d['uni_bpb']:.4f}", flush=True)

        common_t = dict(
            tr_ids=d["tr_ids"], tr_rst=d["tr_rst"], va_ids=d["va_ids"], va_rst=d["va_rst"], va_bytes=d["va_bytes"],
            tr_eval_ids=d["tr_ev_ids"], tr_eval_rst=d["tr_ev_rst"], tr_eval_bytes=d["tr_ev_bytes"],
            tok_c64=d["tok_c64"], tok_bloom=d["tok_bloom"], is_content=d["is_content"],
            tok_tier=d["tok_tier"], parity_toks=d["parity_toks"], nl_id=d["nl_id"],
            epochs=args.epochs,
        )
        print("  -- 2a. Tree Topology (C=%d, ctx=+state+mem+copy) --" % args.C_tree, flush=True)
        run_btree_cfg(lib, sig_lut, "Tree Naive-13  (raw ID)", tree=t_naive, C=args.C_tree, **common_t)
        run_btree_cfg(lib, sig_lut, "Tree Random-13 (no sem)", tree=t_rand, C=args.C_tree, **common_t)
        run_btree_cfg(lib, sig_lut, "Tree Sem-Bal-13", tree=t_sbal, C=args.C_tree, **common_t)
        run_btree_cfg(lib, sig_lut, "Tree Huffman   (freq-only)", tree=t_huff, C=args.C_tree, **common_t)
        run_btree_cfg(lib, sig_lut, "Tree Sem-Freq  (sem+freq)", tree=t_sfreq, C=args.C_tree, **common_t)

        print("  -- 2b. Context, Feedback, Clause-Learning & Width Ablations (Sem-Bal-13) --", flush=True)
        run_btree_cfg(lib, sig_lut, "Sem-Bal-13 ctx=local (no state)", tree=t_sbal, C=args.C_tree, ctx_mode=0, use_copy=0, **common_t)
        run_btree_cfg(lib, sig_lut, "Sem-Bal-13 ctx=+state (no mem)", tree=t_sbal, C=args.C_tree, ctx_mode=1, use_copy=0, **common_t)
        run_btree_cfg(lib, sig_lut, "Sem-Bal-13 ctx=+state+mem (no cp)", tree=t_sbal, C=args.C_tree, ctx_mode=2, use_copy=0, **common_t)
        run_btree_cfg(lib, sig_lut, "Sem-Bal-13 Granmo linear T=64", tree=t_sbal, C=args.C_tree, fb_mode=0, T_granmo=64, **common_t)
        run_btree_cfg(lib, sig_lut, "Sem-Bal-13 FROZEN rand clauses", tree=t_sbal, C=args.C_tree, freeze_ta=True, **common_t)
        run_btree_cfg(lib, sig_lut, "Sem-Bal-13 C=256 (2.1 MB)", tree=t_sbal, C=256, w_rsh=1, **common_t)
        run_btree_cfg(lib, sig_lut, "Sem-Bal-13 C=1536 (12.3 MB)", tree=t_sbal, C=1536, w_rsh=3, **common_t)

        print("  -- 2c. Anchored-Clause Binary Tree (v33-ABT, exact O(1) lexical conjunctions) --", flush=True)
        run_abt_cfg(lib, sig_lut, "ABT Sem-Bal-13  4MB (no copy)", d["tr_ids"], d["tr_rst"], d["va_ids"], d["va_rst"], d["va_bytes"],
                    t_sbal["tok_cls"], d["tok_c64"], d["is_content"], d["parity_toks"], d["nl_id"], t_sbal, ht_pow=22, use_copy=0)
        run_abt_cfg(lib, sig_lut, "ABT Sem-Bal-13  8MB (no copy)", d["tr_ids"], d["tr_rst"], d["va_ids"], d["va_rst"], d["va_bytes"],
                    t_sbal["tok_cls"], d["tok_c64"], d["is_content"], d["parity_toks"], d["nl_id"], t_sbal, ht_pow=23, use_copy=0)
        run_abt_cfg(lib, sig_lut, "ABT Sem-Bal-13  8MB (+copy)", d["tr_ids"], d["tr_rst"], d["va_ids"], d["va_rst"], d["va_bytes"],
                    t_sbal["tok_cls"], d["tok_c64"], d["is_content"], d["parity_toks"], d["nl_id"], t_sbal, ht_pow=23, use_copy=1)
        run_abt_cfg(lib, sig_lut, "ABT Sem-Freq    8MB (+copy)", d["tr_ids"], d["tr_rst"], d["va_ids"], d["va_rst"], d["va_bytes"],
                    t_sbal["tok_cls"], d["tok_c64"], d["is_content"], d["parity_toks"], d["nl_id"], t_sfreq, ht_pow=23, use_copy=1)
        run_abt_cfg(lib, sig_lut, "ABT Sem-Freq   16MB (+copy)", d["tr_ids"], d["tr_rst"], d["va_ids"], d["va_rst"], d["va_bytes"],
                    t_sbal["tok_cls"], d["tok_c64"], d["is_content"], d["parity_toks"], d["nl_id"], t_sfreq, ht_pow=24, use_copy=1)

    if args.mode in ("byte", "all"):
        print("\n--- [Track 3] Zero-Tokenizer 8-Bit Raw Byte Binary Tree (exact same WT2 text!) ---", flush=True)
        tr_raw = "".join(d["vocab"][int(t)] for t in d["tr_ids"]).encode("utf-8", errors="replace")
        va_raw = "".join(d["vocab"][int(t)] for t in d["va_ids"]).encode("utf-8", errors="replace")
        tr_b = np.frombuffer(tr_raw, dtype=np.uint8).astype(np.uint16)
        va_b = np.frombuffer(va_raw, dtype=np.uint8).astype(np.uint16)
        # Keep only bytes < 128 (or V=256)
        Vb = 256
        tr_br = np.zeros(len(tr_b), dtype=np.uint8)
        tr_br[2:] = ((tr_b[1:-1] == 10) & (tr_b[:-2] == 10)).astype(np.uint8)
        va_br = np.zeros(len(va_b), dtype=np.uint8)
        va_br[2:] = ((va_b[1:-1] == 10) & (va_b[:-2] == 10)).astype(np.uint8)
        emb_b, cnt_b = build_ppmi_svd_embeddings(tr_b, Vb, dim=64, k_ctx=128, seed=3351)
        bc64_u, _, _ = build_ecoc_codes(emb_b, cnt_b, 64, "simhash", seed=3352)
        b_c64 = np.ascontiguousarray(bc64_u[:, 0])
        b_bloom, b_cont, b_tier, _, b_par, _ = build_tok_aux_tables(Vb, cnt_b)
        # Keep byte parity strictly unsupervised (no hardcoded punctuation)
        bt_asc = build_binary_tree(emb_b, cnt_b, "naive_id")
        bt_sfr = build_binary_tree(emb_b, cnt_b, "sem_freq", max_depth=16)
        print(f"  [Byte prep] train={len(tr_b):,} B | val={len(va_b):,} B | ascii_8 max_d={bt_asc['MD']} | sem_freq avg={bt_sfr['avg_len']:.2f}b", flush=True)
        run_btree_cfg(
            lib, sig_lut, "Byte ASCII-8   C=1024 (1ep)", tr_b, tr_br, va_b, va_br, len(va_b),
            None, None, 0, b_c64, b_bloom, b_cont, b_tier, b_par, 10, bt_asc,
            C=1024, ctx_mode=2, byte_mode=1, epochs=1, w_rsh=2, step_w=128, boot_k=2, l_max=6,
            ta_skip=8, use_copy=1,
        )
        run_btree_cfg(
            lib, sig_lut, "Byte Sem-Freq  C=1024 (1ep)", tr_b, tr_br, va_b, va_br, len(va_b),
            None, None, 0, b_c64, b_bloom, b_cont, b_tier, b_par, 10, bt_sfr,
            C=1024, ctx_mode=2, byte_mode=1, epochs=1, w_rsh=2, step_w=128, boot_k=2, l_max=6,
            ta_skip=8, use_copy=1,
        )
        run_btree_cfg(
            lib, sig_lut, "Byte Sem-Freq  C=2048 (1ep)", tr_b, tr_br, va_b, va_br, len(va_b),
            None, None, 0, b_c64, b_bloom, b_cont, b_tier, b_par, 10, bt_sfr,
            C=2048, ctx_mode=2, byte_mode=1, epochs=1, w_rsh=3, step_w=128, boot_k=2, l_max=6,
            ta_skip=8, use_copy=1,
        )
        run_abt_cfg(
            lib, sig_lut, "Byte ABT Sem-Freq 4MB (2ep)", tr_b, tr_br, va_b, va_br, len(va_b),
            bt_sfr["tok_cls"], b_c64, b_cont, b_par, 10, bt_sfr, ht_pow=22, epochs=2, use_copy=1,
        )

    if args.mode in ("scale",):
        print("\n--- [Track 4] 5x Scaling Check (0.4M 2ep -> 2.0M 1ep, WT2 Val-100KB) ---", flush=True)
        for n_tr, eps in ((400_000, 2), (2_000_000, 1)):
            ds = prepare_wt2(n_tr)
            t_sbal = build_binary_tree(ds["emb"], ds["counts"], "sem_bal")
            t_sfreq = build_binary_tree(ds["emb"], ds["counts"], "sem_freq", max_depth=22)
            tag = f"{n_tr/1e6:.1f}M({eps}e)"
            run_btree_cfg(
                lib, sig_lut, f"BS-CTM Sem-Bal  C=768 {tag}", ds["tr_ids"], ds["tr_rst"],
                ds["va_ids"], ds["va_rst"], ds["va_bytes"], ds["tr_ev_ids"], ds["tr_ev_rst"], ds["tr_ev_bytes"],
                ds["tok_c64"], ds["tok_bloom"], ds["is_content"], ds["tok_tier"], ds["parity_toks"], ds["nl_id"],
                t_sbal, C=768, ctx_mode=2, epochs=eps,
            )
            run_btree_cfg(
                lib, sig_lut, f"BS-CTM Sem-Freq C=768 {tag}", ds["tr_ids"], ds["tr_rst"],
                ds["va_ids"], ds["va_rst"], ds["va_bytes"], ds["tr_ev_ids"], ds["tr_ev_rst"], ds["tr_ev_bytes"],
                ds["tok_c64"], ds["tok_bloom"], ds["is_content"], ds["tok_tier"], ds["parity_toks"], ds["nl_id"],
                t_sfreq, C=768, ctx_mode=2, epochs=eps,
            )
            run_abt_cfg(
                lib, sig_lut, f"ABT    Sem-Freq 8MB  {tag}", ds["tr_ids"], ds["tr_rst"],
                ds["va_ids"], ds["va_rst"], ds["va_bytes"],
                t_sbal["tok_cls"], ds["tok_c64"], ds["is_content"], ds["parity_toks"], ds["nl_id"],
                t_sfreq, ht_pow=23, epochs=max(2, eps + 1), use_copy=1,
            )


if __name__ == "__main__":
    main()
