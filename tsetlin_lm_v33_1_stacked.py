#!/usr/bin/env python3
"""
tsetlin_lm_v33_1_stacked.py

Pure-Integer, Zero-Float, Zero-Backprop, Zero-Hash Stacked Bit-Sliced Tsetlin LM (`v33.1`).
Tests three orthogonal upgrades to `v33` BS-CTM on WikiText-2 `BPE-8192` `Val-100KB`:
  1. Separate local (`w0..11`) vs. symmetric slow-state (`w12..18`) vs. mem (`w19..22`) pools
  2. Depth-banded `d0-7` (<=255 coarse nodes, wide `C0`) vs. `d8+` (~7,936 fine nodes, compact `C1`)
  3. 2-layer stacked bitwise TM (`L1 L<=2 -> L2 L<=2`, effective 4-literal compositional logic)

Reuses exact `v33` WT2 split, train-only PPMI-SVD codebook, and BPB evaluator.
"""

from __future__ import annotations

import argparse
import ctypes
import math
import subprocess
import time
from pathlib import Path

import numpy as np

from tsetlin_lm_v33_binary import (
    SIG_TAU,
    _pc1_proj,
    _weighted_median_split,
    build_binary_tree,
    build_sigmoid_lut_q16,
    eval_btree_bpb,
    prepare_wt2,
    q6_to_i8,
)

ROOT = Path(__file__).resolve().parent
C_SRC = ROOT / "tsetlin_v33_1_stacked_kernel.c"
SO_PATH = Path("/tmp/libtsetlin_v33_1.so")
NW_CTX = 23  # w0..11 local, w12..18 sym state, w19..22 sym mem

p_i8 = ctypes.POINTER(ctypes.c_int8)
p_u8 = ctypes.POINTER(ctypes.c_uint8)
p_i16 = ctypes.POINTER(ctypes.c_int16)
p_u16 = ctypes.POINTER(ctypes.c_uint16)
p_i32 = ctypes.POINTER(ctypes.c_int32)
p_u32 = ctypes.POINTER(ctypes.c_uint32)
p_u64 = ctypes.POINTER(ctypes.c_uint64)
c_i32 = ctypes.c_int32
c_u16 = ctypes.c_uint16
c_u64 = ctypes.c_uint64


def _ptr(arr, ctype):
    if arr is None:
        return ctypes.POINTER(ctype)()
    return arr.ctypes.data_as(ctypes.POINTER(ctype))


class V331BandStruct(ctypes.Structure):
    _fields_ = [
        ("n_nodes", c_i32),
        ("C1", c_i32),
        ("NW1", c_i32),
        ("C2", c_i32),
        ("NW2", c_i32),
        ("use_w1", c_i32),
        ("train_w1", c_i32),
        ("train_w2", c_i32),
        ("w_rsh1", c_i32),
        ("w_rsh2", c_i32),
        ("step_w1", c_i32),
        ("step_w2", c_i32),
        ("step_b", c_i32),
        ("adapt_step", c_i32),
        ("freeze_ta1", c_i32),
        ("freeze_ta2", c_i32),
        ("boot_only_ta1", c_i32),
        ("boot_only_ta2", c_i32),
        ("ta_skip", c_i32),
        ("k_mem1", c_i32), ("k_fgt1", c_i32), ("k_ib1", c_i32), ("k_t2_1", c_i32),
        ("k_reinf1", c_i32), ("boot_k1", c_i32), ("k_ib_cl1", c_i32),
        ("k_mem2", c_i32), ("k_fgt2", c_i32), ("k_ib2", c_i32), ("k_t2_2", c_i32),
        ("k_reinf2", c_i32), ("boot_k2", c_i32), ("k_ib_cl2", c_i32),
        ("td_mode", c_i32),
        ("td_rsh", c_i32),
        ("stoch_round", c_i32),
        ("l1_shr1", c_i32),
        ("l1_shr2", c_i32),
        ("c1_loc_end", c_i32),
        ("c1_st_end", c_i32),
        ("share_l1_from_b0", c_i32),
        ("w_lo1", p_u8), ("w_hi1", p_u8), ("l_max1", p_u8),
        ("bp1", p_u64), ("inc1", p_u64), ("n_inc1", p_u8), ("first_w1", p_u8), ("last_w1", p_u8),
        ("w_lo2", p_u8), ("w_hi2", p_u8), ("l_max2", p_u8),
        ("bp2", p_u64), ("inc2", p_u64), ("n_inc2", p_u8), ("first_w2", p_u8), ("last_w2", p_u8),
        ("W1_q6", p_i16), ("W2_q6", p_i16), ("b_q6", p_i32), ("node_hits", p_u32),
        ("W1_8", p_i8), ("W2_8", p_i8), ("b8", p_i32),
        ("stats", p_u64),
    ]


def load_v331_kernel() -> ctypes.CDLL:
    if (not SO_PATH.exists()) or (C_SRC.stat().st_mtime > SO_PATH.stat().st_mtime):
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror",
             "-shared", "-fPIC", "-o", str(SO_PATH), str(C_SRC)],
            check=True,
        )
    lib = ctypes.CDLL(str(SO_PATH))
    lib.v331_init_ta6_c.argtypes = [
        c_i32, c_i32, c_i32, c_i32, c_u64, p_u8, p_u8,
        p_u64, p_u64, p_u8, p_u8, p_u8,
    ]
    lib.v331_init_ta6_c.restype = None

    lib.v331_train_epoch_c.argtypes = [
        c_i32, p_u16, p_u8,
        c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32,
        c_i32, ctypes.POINTER(V331BandStruct),
        p_u8, p_i32,
        p_u64, p_u16, p_u8, p_u8, p_u16, c_u16,
        p_u8, p_i32, p_u8,
        p_u16, p_i32, c_u64,
    ]
    lib.v331_train_epoch_c.restype = None

    lib.v331_eval_int8_c.argtypes = [
        c_i32, p_u16, p_u8,
        c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32, ctypes.POINTER(V331BandStruct),
        p_u8, p_i32,
        p_u64, p_u16, p_u8, p_u8, p_u16, c_u16,
        p_u8, p_i32, p_u8,
        p_i32, p_i32, p_i32,
        p_i32, p_u16, p_u64,
    ]
    lib.v331_eval_int8_c.restype = None
    return lib


# -------------------------------------------------------------------------
# 1. Tree Helpers: Depth Banding + v15-Aligned 256-Class Tree
# -------------------------------------------------------------------------

def split_tree_bands(tree: dict, split_d: int | None) -> dict:
    """Partition internal nodes into 1 band (split_d=None) or 2 bands (d < split_d vs d >= split_d)."""
    n_nodes = tree["n_nodes"]
    cl, cr = tree["child_l"], tree["child_r"]
    depth = np.zeros(n_nodes, dtype=np.int32)

    def _dfs(u: int, d: int):
        if u < 0:
            return
        depth[u] = d
        _dfs(int(cl[u]), d + 1)
        _dfs(int(cr[u]), d + 1)
    _dfs(0, 0)

    if split_d is None:
        return {
            "n_bands": 1,
            "node_band": np.zeros(n_nodes, dtype=np.uint8),
            "node_bidx": np.arange(n_nodes, dtype=np.int32),
            "n_nodes_b": [n_nodes],
            "b_init_b": [tree["bias_init_q6"].copy()],
            "depth": depth,
        }

    b0_ids = np.nonzero(depth < split_d)[0]
    b1_ids = np.nonzero(depth >= split_d)[0]
    node_band = np.empty(n_nodes, dtype=np.uint8)
    node_bidx = np.empty(n_nodes, dtype=np.int32)
    node_band[b0_ids] = 0
    node_bidx[b0_ids] = np.arange(len(b0_ids), dtype=np.int32)
    node_band[b1_ids] = 1
    node_bidx[b1_ids] = np.arange(len(b1_ids), dtype=np.int32)
    return {
        "n_bands": 2,
        "node_band": np.ascontiguousarray(node_band),
        "node_bidx": np.ascontiguousarray(node_bidx),
        "n_nodes_b": [len(b0_ids), len(b1_ids)],
        "b_init_b": [
            np.ascontiguousarray(tree["bias_init_q6"][b0_ids].copy()),
            np.ascontiguousarray(tree["bias_init_q6"][b1_ids].copy()),
        ],
        "depth": depth,
    }


def build_v15_aligned_tree(
    emb: np.ndarray, counts: np.ndarray, tok_to_cls: np.ndarray, seed: int = 3371, max_depth: int = 20
) -> dict:
    """
    Build a binary tree whose top 8 depths (`d0-7`, exact 255 internal nodes) partition `v15`'s
    exact 256 Stage-1 classes (`tok_to_cls`), and whose `d8+` subtrees expand each class via
    `Sem-Freq`. Guarantees exact apples-to-apples `d0-7` comparison vs `v30/v32` `VaCls`!
    """
    V = len(counts)
    Vc = 256
    rng = np.random.default_rng(seed)
    w = counts + 1.0
    members = [[] for _ in range(Vc)]
    for t in range(V):
        members[int(tok_to_cls[t])].append(t)
    cls_emb = np.zeros((Vc, emb.shape[1]), dtype=np.float32)
    cls_w = np.zeros(Vc, dtype=np.float64)
    for c in range(Vc):
        ms = np.array(members[c], dtype=np.int32)
        if len(ms) > 0:
            mw = w[ms]
            cls_emb[c] = (emb[ms] * mw[:, None]).sum(axis=0) / max(1.0, float(mw.sum()))
            nrm = float(np.linalg.norm(cls_emb[c]))
            if nrm > 1e-8:
                cls_emb[c] /= nrm
            cls_w[c] = float(mw.sum())

    child_l, child_r = [], []

    def _rec_fine(idxs: np.ndarray, depth: int) -> int:
        n = len(idxs)
        if n == 1:
            return -(int(idxs[0]) + 1)
        nid = len(child_l)
        child_l.append(0); child_r.append(0)
        proj = _pc1_proj(emb[idxs], rng)
        s = idxs[np.argsort(proj, kind="stable")]
        min_rem = int(math.ceil(math.log2(n)))
        if depth + min_rem >= max_depth:
            mid = n // 2
        else:
            mid = _weighted_median_split(proj, w[s])
            rem_cap = 1 << (max_depth - depth - 1)
            mid = max(n - rem_cap, min(rem_cap, mid))
        child_l[nid] = _rec_fine(s[:mid], depth + 1)
        child_r[nid] = _rec_fine(s[mid:], depth + 1)
        return nid

    def _rec_coarse(cidxs: np.ndarray, depth: int) -> int:
        n = len(cidxs)
        if n == 1:
            ms = np.array(members[int(cidxs[0])], dtype=np.int32)
            return _rec_fine(ms, depth)
        nid = len(child_l)
        child_l.append(0); child_r.append(0)
        proj = _pc1_proj(cls_emb[cidxs], rng)
        s = cidxs[np.argsort(proj, kind="stable")]
        mid = n // 2  # Exact balanced 256 -> 128 -> ... -> 1 at depth 8
        child_l[nid] = _rec_coarse(s[:mid], depth + 1)
        child_r[nid] = _rec_coarse(s[mid:], depth + 1)
        return nid

    _rec_coarse(np.arange(Vc, dtype=np.int32), 0)
    n_nodes = len(child_l)
    assert n_nodes == V - 1
    cl = np.array(child_l, dtype=np.int32)
    cr = np.array(child_r, dtype=np.int32)

    tmp_n, tmp_b = [[] for _ in range(V)], [[] for _ in range(V)]
    def _walk(u, pn, pb):
        if u < 0:
            t = -(u + 1); tmp_n[t] = list(pn); tmp_b[t] = list(pb); return
        pn.append(u); pb.append(0); _walk(int(cl[u]), pn, pb)
        pb[-1] = 1; _walk(int(cr[u]), pn, pb)
        pn.pop(); pb.pop()
    _walk(0, [], [])

    MD = max(len(x) for x in tmp_n)
    path_len = np.zeros(V, dtype=np.uint8)
    path_nodes = np.zeros((V, MD), dtype=np.int32)
    path_bits = np.zeros((V, MD), dtype=np.uint8)
    for t in range(V):
        L = len(tmp_n[t]); path_len[t] = L
        path_nodes[t, :L] = tmp_n[t]; path_bits[t, :L] = tmp_b[t]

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
    p1 = node_c1 / np.maximum(node_c0 + node_c1, 1.0)
    lo = np.log(np.clip(p1, 1e-4, 1.0 - 1e-4) / np.clip(1.0 - p1, 1e-4, 1.0 - 1e-4))
    bias_init_q6 = np.clip(np.rint(lo * SIG_TAU * 64.0), -32768, 32768).astype(np.int32)
    p_tok = counts / max(1.0, counts.sum())
    return {
        "kind": "v15_algn",
        "V": V, "n_nodes": n_nodes, "MD": MD,
        "avg_len": float((p_tok * path_len).sum()),
        "child_l": np.ascontiguousarray(cl), "child_r": np.ascontiguousarray(cr),
        "path_len": np.ascontiguousarray(path_len),
        "path_nodes": np.ascontiguousarray(path_nodes),
        "path_bits": np.ascontiguousarray(path_bits),
        "bias_init_q6": np.ascontiguousarray(bias_init_q6),
    }


def _expand_pool_spec(spec: list[tuple]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expand [(count, w_lo, w_hi, l_max_or_tuple), ...] into contiguous uint8 arrays."""
    w_lo, w_hi, l_max = [], [], []
    for cnt, lo, hi, lm in spec:
        w_lo.extend([lo] * cnt)
        w_hi.extend([hi] * cnt)
        if isinstance(lm, (tuple, list)):
            for i in range(cnt):
                l_max.append(lm[i % len(lm)])
        else:
            l_max.extend([int(lm)] * cnt)
    return (
        np.ascontiguousarray(w_lo, dtype=np.uint8),
        np.ascontiguousarray(w_hi, dtype=np.uint8),
        np.ascontiguousarray(l_max, dtype=np.uint8),
    )


class BandHolder:
    def __init__(
        self, lib, n_nodes: int, b_init_q6: np.ndarray,
        pool1: list[tuple], C2: int = 0, pool2: list[tuple] | None = None,
        use_w1: int = 1, w_rsh1: int = 3, w_rsh2: int = 3,
        step_w1: int = 64, step_w2: int = 64, step_b: int = 32, adapt_step: int = 1,
        ta_skip: int = 4,
        k_mem1: int = 5, k_fgt1: int = 3, k_ib1: int = 4, k_t2_1: int = 6, k_reinf1: int = 3, boot_k1: int = 2, k_ib_cl1: int = 16,
        k_mem2: int = 5, k_fgt2: int = 3, k_ib2: int = 4, k_t2_2: int = 6, k_reinf2: int = 3, boot_k2: int = 2, k_ib_cl2: int = 32,
        td_mode: int = 0, td_rsh: int = 4, stoch_round: int = 1,
        l1_shr1: int = 12, l1_shr2: int = 12,
        c1_loc_end: int | None = None, c1_st_end: int | None = None,
        share_l1_from_b0: int = 0, seed: int = 3301,
    ):
        self.w_lo1, self.w_hi1, self.l_max1 = _expand_pool_spec(pool1)
        self.C1 = len(self.w_lo1)
        assert self.C1 % 64 == 0, f"C1 must be multiple of 64 (got {self.C1})"
        self.NW1 = NW_CTX
        self.C2 = int(C2)
        self.NW2 = self.C1 // 64
        self.n_nodes = int(n_nodes)
        self.use_w1 = int(use_w1)
        self.share_l1_from_b0 = int(share_l1_from_b0)
        self.c1_loc_end = self.C1 if c1_loc_end is None else int(c1_loc_end)
        self.c1_st_end = self.C1 if c1_st_end is None else int(c1_st_end)

        self.bp1 = np.empty((self.C1, 5, self.NW1), dtype=np.uint64)
        self.inc1 = np.empty((self.C1, self.NW1), dtype=np.uint64)
        self.n_inc1 = np.empty(self.C1, dtype=np.uint8)
        self.first_w1 = np.empty(self.C1, dtype=np.uint8)
        self.last_w1 = np.empty(self.C1, dtype=np.uint8)
        lib.v331_init_ta6_c(
            self.C1, self.NW1, 30, 3, seed,
            _ptr(self.w_lo1, ctypes.c_uint8), _ptr(self.w_hi1, ctypes.c_uint8),
            _ptr(self.bp1, ctypes.c_uint64), _ptr(self.inc1, ctypes.c_uint64),
            _ptr(self.n_inc1, ctypes.c_uint8), _ptr(self.first_w1, ctypes.c_uint8),
            _ptr(self.last_w1, ctypes.c_uint8),
        )

        if self.C2 > 0:
            if pool2 is None:
                pool2 = [(self.C2, 0, self.NW2, 2)]
            self.w_lo2, self.w_hi2, self.l_max2 = _expand_pool_spec(pool2)
            assert len(self.w_lo2) == self.C2
            self.bp2 = np.empty((self.C2, 5, self.NW2), dtype=np.uint64)
            self.inc2 = np.empty((self.C2, self.NW2), dtype=np.uint64)
            self.n_inc2 = np.empty(self.C2, dtype=np.uint8)
            self.first_w2 = np.empty(self.C2, dtype=np.uint8)
            self.last_w2 = np.empty(self.C2, dtype=np.uint8)
            lib.v331_init_ta6_c(
                self.C2, self.NW2, 30, 3, seed + 7919,
                _ptr(self.w_lo2, ctypes.c_uint8), _ptr(self.w_hi2, ctypes.c_uint8),
                _ptr(self.bp2, ctypes.c_uint64), _ptr(self.inc2, ctypes.c_uint64),
                _ptr(self.n_inc2, ctypes.c_uint8), _ptr(self.first_w2, ctypes.c_uint8),
                _ptr(self.last_w2, ctypes.c_uint8),
            )
            self.W2_q6 = np.zeros((self.n_nodes, self.C2), dtype=np.int16)
            self.W2_8 = np.zeros((self.n_nodes, self.C2), dtype=np.int8)
        else:
            self.w_lo2 = self.w_hi2 = self.l_max2 = None
            self.bp2 = self.inc2 = self.n_inc2 = self.first_w2 = self.last_w2 = None
            self.W2_q6 = self.W2_8 = None

        self.W1_q6 = np.zeros((self.n_nodes, self.C1), dtype=np.int16) if self.use_w1 else None
        self.W1_8 = np.zeros((self.n_nodes, self.C1), dtype=np.int8) if self.use_w1 else None
        self.b_q6 = np.ascontiguousarray(b_init_q6.astype(np.int32).copy())
        self.b8 = np.ascontiguousarray((self.b_q6 >> 6).astype(np.int32))
        self.node_hits = np.zeros(self.n_nodes, dtype=np.uint32)
        self.stats = np.zeros(16, dtype=np.uint64)

        self.s = V331BandStruct(
            n_nodes=self.n_nodes, C1=self.C1, NW1=self.NW1, C2=self.C2, NW2=self.NW2,
            use_w1=self.use_w1, train_w1=self.use_w1, train_w2=1 if self.C2 > 0 else 0,
            w_rsh1=w_rsh1, w_rsh2=w_rsh2, step_w1=step_w1, step_w2=step_w2, step_b=step_b,
            adapt_step=adapt_step, freeze_ta1=0, freeze_ta2=0, boot_only_ta1=0, boot_only_ta2=0,
            ta_skip=ta_skip,
            k_mem1=k_mem1, k_fgt1=k_fgt1, k_ib1=k_ib1, k_t2_1=k_t2_1, k_reinf1=k_reinf1, boot_k1=boot_k1, k_ib_cl1=k_ib_cl1,
            k_mem2=k_mem2, k_fgt2=k_fgt2, k_ib2=k_ib2, k_t2_2=k_t2_2, k_reinf2=k_reinf2, boot_k2=boot_k2, k_ib_cl2=k_ib_cl2,
            td_mode=td_mode, td_rsh=td_rsh, stoch_round=stoch_round, l1_shr1=l1_shr1, l1_shr2=l1_shr2,
            c1_loc_end=self.c1_loc_end, c1_st_end=self.c1_st_end, share_l1_from_b0=self.share_l1_from_b0,
            w_lo1=_ptr(self.w_lo1, ctypes.c_uint8), w_hi1=_ptr(self.w_hi1, ctypes.c_uint8), l_max1=_ptr(self.l_max1, ctypes.c_uint8),
            bp1=_ptr(self.bp1, ctypes.c_uint64), inc1=_ptr(self.inc1, ctypes.c_uint64),
            n_inc1=_ptr(self.n_inc1, ctypes.c_uint8), first_w1=_ptr(self.first_w1, ctypes.c_uint8), last_w1=_ptr(self.last_w1, ctypes.c_uint8),
            w_lo2=_ptr(self.w_lo2, ctypes.c_uint8), w_hi2=_ptr(self.w_hi2, ctypes.c_uint8), l_max2=_ptr(self.l_max2, ctypes.c_uint8),
            bp2=_ptr(self.bp2, ctypes.c_uint64), inc2=_ptr(self.inc2, ctypes.c_uint64),
            n_inc2=_ptr(self.n_inc2, ctypes.c_uint8), first_w2=_ptr(self.first_w2, ctypes.c_uint8), last_w2=_ptr(self.last_w2, ctypes.c_uint8),
            W1_q6=_ptr(self.W1_q6, ctypes.c_int16), W2_q6=_ptr(self.W2_q6, ctypes.c_int16),
            b_q6=_ptr(self.b_q6, ctypes.c_int32), node_hits=_ptr(self.node_hits, ctypes.c_uint32),
            W1_8=_ptr(self.W1_8, ctypes.c_int8), W2_8=_ptr(self.W2_8, ctypes.c_int8), b8=_ptr(self.b8, ctypes.c_int32),
            stats=_ptr(self.stats, ctypes.c_uint64),
        )

    def sync_eval_weights(self):
        if self.use_w1 and self.W1_q6 is not None:
            self.W1_8[:] = q6_to_i8(self.W1_q6)
        if self.C2 > 0 and self.W2_q6 is not None:
            self.W2_8[:] = q6_to_i8(self.W2_q6)
        self.b8[:] = (self.b_q6 >> 6).astype(np.int32)

    def footprint_bytes(self, use_w1_eval: bool = True) -> int:
        tot = 0
        if self.use_w1 and use_w1_eval:
            tot += self.n_nodes * self.C1
        if self.C2 > 0:
            tot += self.n_nodes * self.C2
            tot += self.inc2.nbytes + self.C2 * 3
        if not self.share_l1_from_b0:
            tot += self.inc1.nbytes + self.C1 * 3
        tot += self.n_nodes * 2  # packed int16 bias
        return tot

    def unique_l2(self) -> int:
        if self.C2 == 0:
            return 0
        seen = set()
        for c in range(self.C2):
            if self.n_inc2[c] > 0:
                seen.add(self.inc2[c].tobytes())
        return len(seen)


def run_v331_cfg(
    lib, sig_lut, d: dict, tree: dict, name: str,
    split_d: int | None, band_cfgs: list[dict], schedule: list[dict],
    need_state: int = 1, need_mem: int = 1, use_copy: int = 1, step_copy: int = 48,
    max_train_depth: int = -1, coarse_only_print: bool = False, seed: int = 3301,
):
    """
    `schedule`: list of stage dicts, each specifying:
      - `n_toks` (optional, default len(tr_ids)), `boot_only` (bool)
      - `band_overrides`: list of dicts per band (e.g. `freeze_ta1`, `step_w1`, `use_w1`, `train_w1`, ...)
      - `step_copy` (optional)
    """
    bs = split_tree_bands(tree, split_d)
    n_bands = bs["n_bands"]
    assert len(band_cfgs) == n_bands
    holders = [
        BandHolder(lib, bs["n_nodes_b"][i], bs["b_init_b"][i], seed=seed + i * 1009, **band_cfgs[i])
        for i in range(n_bands)
    ]
    MD = tree["MD"]
    w_copy_q6 = np.zeros(3 * MD, dtype=np.int32)
    if use_copy:
        w_copy_q6[:MD] = 32 * 64
        w_copy_q6[MD : 2 * MD] = 64 * 64
        w_copy_q6[2 * MD :] = 16 * 64

    arr_t = V331BandStruct * n_bands
    t0 = time.time()
    for si, stg in enumerate(schedule):
        nt = int(stg.get("n_toks", len(d["tr_ids"])))
        nt = min(nt, len(d["tr_ids"]))
        sc = int(stg.get("step_copy", step_copy))
        mtd = int(stg.get("max_train_depth", max_train_depth))
        ovs = stg.get("bands", [{} for _ in range(n_bands)])
        c_bands = arr_t()
        for bi in range(n_bands):
            s = holders[bi].s
            for k, v in ovs[bi].items():
                setattr(s, k, v)
            c_bands[bi] = s
        lib.v331_train_epoch_c(
            nt, _ptr(d["tr_ids"], ctypes.c_uint16), _ptr(d["tr_rst"], ctypes.c_uint8),
            NW_CTX, need_state, need_mem, MD, use_copy, sc, mtd,
            n_bands, c_bands,
            _ptr(bs["node_band"], ctypes.c_uint8), _ptr(bs["node_bidx"], ctypes.c_int32),
            _ptr(d["tok_c64"], ctypes.c_uint64), _ptr(d["tok_bloom"], ctypes.c_uint16),
            _ptr(d["is_content"], ctypes.c_uint8), _ptr(d["tok_tier"], ctypes.c_uint8),
            _ptr(d["parity_toks"], ctypes.c_uint16), d["nl_id"],
            _ptr(tree["path_len"], ctypes.c_uint8), _ptr(tree["path_nodes"], ctypes.c_int32),
            _ptr(tree["path_bits"], ctypes.c_uint8),
            _ptr(sig_lut, ctypes.c_uint16), _ptr(w_copy_q6, ctypes.c_int32),
            seed + si * 313,
        )
    tr_s = time.time() - t0

    c_bands = arr_t()
    for bi in range(n_bands):
        holders[bi].sync_eval_weights()
        c_bands[bi] = holders[bi].s
    wc8 = np.ascontiguousarray((w_copy_q6 >> 6).astype(np.int32))

    def _eval(e_ids, e_rst, e_bytes):
        lo = np.empty((len(e_ids), MD), dtype=np.int32)
        pr = np.empty(len(e_ids), dtype=np.uint16)
        ns = np.zeros(8, dtype=np.uint64)
        lib.v331_eval_int8_c(
            len(e_ids), _ptr(e_ids, ctypes.c_uint16), _ptr(e_rst, ctypes.c_uint8),
            NW_CTX, need_state, need_mem, MD, use_copy, n_bands, c_bands,
            _ptr(bs["node_band"], ctypes.c_uint8), _ptr(bs["node_bidx"], ctypes.c_int32),
            _ptr(d["tok_c64"], ctypes.c_uint64), _ptr(d["tok_bloom"], ctypes.c_uint16),
            _ptr(d["is_content"], ctypes.c_uint8), _ptr(d["tok_tier"], ctypes.c_uint8),
            _ptr(d["parity_toks"], ctypes.c_uint16), d["nl_id"],
            _ptr(tree["path_len"], ctypes.c_uint8), _ptr(tree["path_nodes"], ctypes.c_int32),
            _ptr(tree["path_bits"], ctypes.c_uint8),
            _ptr(tree["child_l"], ctypes.c_int32), _ptr(tree["child_r"], ctypes.c_int32),
            _ptr(wc8, ctypes.c_int32),
            _ptr(lo, ctypes.c_int32), _ptr(pr, ctypes.c_uint16), _ptr(ns, ctypes.c_uint64),
        )
        ev = eval_btree_bpb(lo, e_ids, e_rst, e_bytes, tree)
        vi = ev["valid_idx"]
        ev["t1"] = 100.0 * float((pr[vi] == e_ids[vi]).mean())
        ev["us_greedy"] = float(ns[1]) / (1000.0 * max(1, len(vi)))
        ev["f0_1"] = float(ns[3]) / max(1, len(vi))
        ev["f0_2"] = float(ns[4]) / max(1, len(vi))
        ev["f1_1"] = float(ns[5]) / max(1, len(vi))
        ev["f1_2"] = float(ns[6]) / max(1, len(vi))
        return ev

    ev = _eval(d["va_ids"], d["va_rst"], d["va_bytes"])
    te = _eval(d["tr_ev_ids"], d["tr_ev_rst"], d["tr_ev_bytes"])
    fp_b = sum(h.footprint_bytes(use_w1_eval=bool(h.s.use_w1)) for h in holders) + tree["n_nodes"] * 4 + d["tok_c64"].nbytes + 3 * MD * 2
    fp_mb = fp_b / (1024.0 * 1024.0)
    b0_mb = holders[0].footprint_bytes(use_w1_eval=bool(holders[0].s.use_w1)) / (1024.0 * 1024.0)

    h0 = holders[0]
    L0_1 = float(h0.stats[2]) / max(1, h0.C1)
    L0_2 = float(h0.stats[5]) / max(1, h0.C2) if h0.C2 > 0 else 0.0
    extra = f"f0={ev['f0_1']:.0f}" + (f"+{ev['f0_2']:.0f}" if h0.C2 > 0 else "") + f" L0={L0_1:.2f}" + (f"/{L0_2:.2f}" if h0.C2 > 0 else "")
    if h0.C2 > 0:
        ll, ls, ss = int(h0.stats[10]), int(h0.stats[11]), int(h0.stats[12])
        extra += f" u2={h0.unique_l2()}/{h0.C2}({ll}/{ls}/{ss})"
    if n_bands > 1 and not coarse_only_print:
        extra += f" f1={ev['f1_1']:.0f}" + (f"+{ev['f1_2']:.0f}" if holders[1].C2 > 0 else "")

    if coarse_only_print:
        print(
            f"  {name:40s} | b0={b0_mb:4.2f}MB | Tr07={te['bpb_d07']:.4f} Va07={ev['bpb_d07']:.4f} "
            f"| {ev['us_greedy']:5.1f}us | {extra} | {tr_s:4.1f}s",
            flush=True,
        )
    else:
        print(
            f"  {name:40s} | {fp_mb:4.2f}MB | Tr={te['bpb_cal']:.4f} BPB={ev['bpb_cal']:.4f} "
            f"(nat64={ev['bpb_nat64']:.4f}, d07={ev['bpb_d07']:.4f}+d8p={ev['bpb_d8p']:.4f}) "
            f"| T1={ev['t1']:5.2f}% | {ev['us_greedy']:5.1f}us | {extra} | {tr_s:4.1f}s",
            flush=True,
        )
    return ev, te, holders


def flat_2ep_sched(sw0=48, sw1=48, n_bands=1, step_copy=48, sw_decay=True):
    """2 epochs: train TA in ep 0, freeze TA in ep 1 to settle weights cleanly."""
    st0 = {"step_copy": step_copy, "bands": []}
    st1 = {"step_copy": step_copy >> 1, "bands": []}
    for bi in range(n_bands):
        s = sw0 if bi == 0 else sw1
        st0["bands"].append({"freeze_ta1": 0, "step_w1": s, "step_b": 32})
        st1["bands"].append({"freeze_ta1": 1, "step_w1": max(8, s >> 1) if sw_decay else s, "step_b": 16})
    return [st0, st1]


def seq_stack_sched(sw1=48, sw2=48, n_bands=1, b0_stacked=True, b1_stacked=False, keep_w1_live=1, keep_w1_eval=1,
                    freeze_all_ta=False, n_toks_full=400_000, step_copy=48):
    """Sequential L1 -> L2: train L1 (and W1) in ep 0, then freeze TA1, boot L2, train L2+W2 in ep 1 (+ optional ep 2 settle)."""
    def _ov(bi, phase):
        st = (bi == 0 and b0_stacked) or (bi == 1 and b1_stacked)
        if phase == "boot_l1":
            return {"freeze_ta1": 0, "boot_only_ta1": 1, "freeze_ta2": 1, "boot_only_ta2": 1, "train_w1": 0, "train_w2": 0, "step_b": 0, "ta_skip": 1}
        if phase == "ep_l1":
            return {"freeze_ta1": 1 if freeze_all_ta else 0, "boot_only_ta1": 0, "freeze_ta2": 1, "boot_only_ta2": 0,
                    "use_w1": 1, "train_w1": 1, "train_w2": 0, "step_w1": sw1 if bi == 0 else sw2, "step_b": 32, "ta_skip": 4}
        if phase == "boot_l2":
            if not st:
                return {"freeze_ta1": 1, "freeze_ta2": 1, "boot_only_ta1": 1, "boot_only_ta2": 1, "train_w1": 0, "train_w2": 0, "step_b": 0}
            return {"freeze_ta1": 1, "boot_only_ta1": 1, "freeze_ta2": 0, "boot_only_ta2": 1, "train_w1": 0, "train_w2": 0, "step_b": 0, "ta_skip": 1}
        if phase == "ep_l2":
            if not st:
                return {"freeze_ta1": 1, "boot_only_ta1": 0, "freeze_ta2": 1, "boot_only_ta2": 0,
                        "use_w1": 1, "train_w1": 1, "train_w2": 0, "step_w1": max(8, (sw1 if bi == 0 else sw2) >> 1), "step_b": 16, "ta_skip": 4}
            return {"freeze_ta1": 1, "boot_only_ta1": 0, "freeze_ta2": 1 if freeze_all_ta else 0, "boot_only_ta2": 0,
                    "use_w1": keep_w1_eval, "train_w1": keep_w1_live if keep_w1_eval else 0, "train_w2": 1,
                    "step_w1": max(8, (sw1 if bi == 0 else sw2) >> 1), "step_w2": sw2, "step_b": 16, "ta_skip": 4}
        if phase == "ep_settle":
            if not st:
                return {"freeze_ta1": 1, "freeze_ta2": 1, "train_w1": 1, "step_w1": max(6, (sw1 if bi == 0 else sw2) >> 2), "step_b": 8}
            return {"freeze_ta1": 1, "freeze_ta2": 1, "use_w1": keep_w1_eval,
                    "train_w1": keep_w1_live if keep_w1_eval else 0, "train_w2": 1,
                    "step_w1": max(6, (sw1 if bi == 0 else sw2) >> 2), "step_w2": max(8, sw2 >> 1), "step_b": 8}
        raise ValueError(phase)

    sched = []
    if freeze_all_ta:
        sched.append({"n_toks": 8192, "step_copy": 0, "bands": [_ov(i, "boot_l1") for i in range(n_bands)]})
    sched.append({"n_toks": n_toks_full, "step_copy": step_copy, "bands": [_ov(i, "ep_l1") for i in range(n_bands)]})
    if freeze_all_ta:
        sched.append({"n_toks": 8192, "step_copy": 0, "bands": [_ov(i, "boot_l2") for i in range(n_bands)]})
    sched.append({"n_toks": n_toks_full, "step_copy": step_copy >> 1, "bands": [_ov(i, "ep_l2") for i in range(n_bands)]})
    return sched


def main():
    ap = argparse.ArgumentParser(description="v33.1 Pure Dynamic Stacked Bit-Sliced Tsetlin LM")
    ap.add_argument("--mode", default="split", choices=["split", "band", "stack_coarse", "stack_full", "scale"])
    ap.add_argument("--train-toks", type=int, default=400_000)
    args = ap.parse_args()

    lib = load_v331_kernel()
    sig = build_sigmoid_lut_q16()
    print("=" * 116)
    print(f"[v33.1] Pure Dynamic Stacked BS-CTM (0 n-grams, 0 FP, 0 BP) | mode={args.mode} | train={args.train_toks:,}")
    print("        Refs: v30-2L-Joint 400k (6.88MB)=2.0012 (Cls 1.3354+Wrd 0.6658), 143.1us | v30/v32 2.0M VaCls=1.2881")
    print("=" * 116, flush=True)

    if args.mode in ("split", "band", "stack_coarse", "stack_full"):
        d = prepare_wt2(args.train_toks)
        t_sfreq = build_binary_tree(d["emb"], d["counts"], "sem_freq", max_depth=22)
        t_sbal = build_binary_tree(d["emb"], d["counts"], "sem_bal")
        t_v15 = None
        if Path("/tmp/v24_wt2_prep.npz").exists():
            z = np.load("/tmp/v24_wt2_prep.npz")
            t_v15 = build_v15_aligned_tree(d["emb"], d["counts"], z["tok_to_cls"])
            # Print bias-only sanity for v15_aligned
            lo_u = np.zeros((len(d["va_ids"]), t_v15["MD"]), dtype=np.int32)
            b0 = t_v15["bias_init_q6"] >> 6
            for i, tid in enumerate(d["va_ids"]):
                L = int(t_v15["path_len"][tid])
                lo_u[i, :L] = b0[t_v15["path_nodes"][tid, :L]]
            ev_u = eval_btree_bpb(lo_u, d["va_ids"], d["va_rst"], d["va_bytes"], t_v15)
            print(f"  [Tree v15_algn] max_d={t_v15['MD']} avg_b={t_v15['avg_len']:.2f} | bias-only BPB={ev_u['bpb_nat64']:.4f} (d07={ev_u['bpb_d07']:.4f}+d8p={ev_u['bpb_d8p']:.4f})", flush=True)

    if args.mode == "split":
        print("\n--- [A] Local vs. Symmetric Slow-State Clause Pool Split (flat C=768, 2ep, Sem-Freq) ---", flush=True)
        for uc, tag in ((0, "no-cp"), (1, "+cp")):
            run_v331_cfg(lib, sig, d, t_sfreq, f"Shared loc-only [0,12) 768 ({tag})", None,
                         [{"pool1": [(768, 0, 12, 2)], "w_rsh1": 3, "step_w1": 64, "c1_loc_end": 768}],
                         flat_2ep_sched(64, 64, 1, 48 if uc else 0), need_state=0, need_mem=uc, use_copy=uc)
            run_v331_cfg(lib, sig, d, t_sfreq, f"Shared loc+st [0,19) 768 ({tag})", None,
                         [{"pool1": [(768, 0, 19, 2)], "w_rsh1": 3, "step_w1": 64, "c1_loc_end": 768}],
                         flat_2ep_sched(64, 64, 1, 48 if uc else 0), need_state=1, need_mem=uc, use_copy=uc)
            run_v331_cfg(lib, sig, d, t_sfreq, f"SPLIT 512 loc + 256 st ({tag})", None,
                         [{"pool1": [(512, 0, 12, 2), (256, 12, 19, 2)], "w_rsh1": 3, "step_w1": 64, "c1_loc_end": 512, "c1_st_end": 768}],
                         flat_2ep_sched(64, 64, 1, 48 if uc else 0), need_state=1, need_mem=uc, use_copy=uc)
            run_v331_cfg(lib, sig, d, t_sfreq, f"SPLIT 640 loc + 128 st ({tag})", None,
                         [{"pool1": [(640, 0, 12, 2), (128, 12, 19, 2)], "w_rsh1": 3, "step_w1": 64, "c1_loc_end": 640, "c1_st_end": 768}],
                         flat_2ep_sched(64, 64, 1, 48 if uc else 0), need_state=1, need_mem=uc, use_copy=uc)
            run_v331_cfg(lib, sig, d, t_sfreq, f"SPLIT 512 loc + 128 st + 128 mem ({tag})", None,
                         [{"pool1": [(512, 0, 12, 2), (128, 12, 19, 2), (128, 19, 23, 2)], "w_rsh1": 3, "step_w1": 64, "c1_loc_end": 512, "c1_st_end": 640}],
                         flat_2ep_sched(64, 64, 1, 48 if uc else 0), need_state=1, need_mem=1, use_copy=uc)
            run_v331_cfg(lib, sig, d, t_sfreq, f"SPLIT 256 t12+256 loc+128 st+128 m ({tag})", None,
                         [{"pool1": [(256, 0, 8, 2), (256, 0, 12, 2), (128, 12, 19, 2), (128, 19, 23, 2)], "w_rsh1": 3, "step_w1": 64, "c1_loc_end": 512, "c1_st_end": 640}],
                         flat_2ep_sched(64, 64, 1, 48 if uc else 0), need_state=1, need_mem=1, use_copy=uc)

    if args.mode == "band":
        print("\n--- [B] Depth-Banded d0-7 vs d8+ (strict <= 6.88 MB, 2ep, Sem-Freq & v15_algn) ---", flush=True)
        for tr_obj, tname in ((t_sfreq, "SemFreq"), (t_v15, "v15Algn")):
            if tr_obj is None:
                continue
            # Flat baseline (equal bytes)
            run_v331_cfg(lib, sig, d, tr_obj, f"{tname} FLAT C=768 (split loc/st/m)", None,
                         [{"pool1": [(512, 0, 12, 2), (128, 12, 19, 2), (128, 19, 23, 2)], "w_rsh1": 3, "step_w1": 64, "c1_loc_end": 512, "c1_st_end": 640}],
                         flat_2ep_sched(64, 64, 1))
            # Banded (C0=2048, C1=640) ~ 6.1 MB
            run_v331_cfg(lib, sig, d, tr_obj, f"{tname} BAND C0=2048 / C1=640", 8,
                         [
                             {"pool1": [(1408, 0, 12, 2), (384, 12, 19, 2), (256, 19, 23, 2)], "w_rsh1": 4, "step_w1": 48, "k_ib_cl1": 32, "c1_loc_end": 1408, "c1_st_end": 1792},
                             {"pool1": [(448, 0, 12, 2), (128, 12, 19, 2), (64, 19, 23, 2)], "w_rsh1": 3, "step_w1": 64, "c1_loc_end": 448, "c1_st_end": 576},
                         ],
                         flat_2ep_sched(48, 64, 2))
            # Banded (C0=4096, C1=512) ~ 6.0 MB
            run_v331_cfg(lib, sig, d, tr_obj, f"{tname} BAND C0=4096 / C1=512", 8,
                         [
                             {"pool1": [(2816, 0, 12, 2), (768, 12, 19, 2), (512, 19, 23, 2)], "w_rsh1": 5, "step_w1": 32, "k_ib_cl1": 64, "c1_loc_end": 2816, "c1_st_end": 3584},
                             {"pool1": [(384, 0, 8, 2), (64, 12, 19, 2), (64, 19, 23, 2)], "w_rsh1": 3, "step_w1": 64, "c1_loc_end": 384, "c1_st_end": 448},
                         ],
                         flat_2ep_sched(32, 64, 2))
            # Banded (C0=4096, C1=576) mixed L=(1,2,3) ~ 6.5 MB
            run_v331_cfg(lib, sig, d, tr_obj, f"{tname} BAND C0=4096/576 mixL123", 8,
                         [
                             {"pool1": [(2816, 0, 12, (1, 2, 2, 3)), (768, 12, 19, (1, 2, 2)), (512, 19, 23, (1, 2))], "w_rsh1": 5, "step_w1": 32, "k_ib_cl1": 64, "c1_loc_end": 2816, "c1_st_end": 3584},
                             {"pool1": [(384, 0, 8, (1, 2, 2, 3)), (128, 12, 19, (1, 2)), (64, 19, 23, (1, 2))], "w_rsh1": 3, "step_w1": 64, "c1_loc_end": 384, "c1_st_end": 512},
                         ],
                         flat_2ep_sched(32, 64, 2))

    if args.mode == "stack_coarse":
        print("\n--- [C1] Coarse-Only (d0-7, N0=255) Stacked L1->L2 vs Flat Equal-Byte (400k, v15_algn & Sem-Bal-13) ---", flush=True)
        for tr_obj, tname in ((t_v15, "v15"), (t_sbal, "SB13")):
            if tr_obj is None:
                continue
            print(f"  -- Tree: {tname} --", flush=True)
            dummy_b1 = {"pool1": [(64, 0, 4, 1)]}
            # 1. Flat C0=2048 L<=2
            run_v331_cfg(lib, sig, d, tr_obj, f"{tname} FLAT 2048 L<=2 (ctrl)", 8,
                         [{"pool1": [(1408, 0, 12, 2), (384, 12, 19, 2), (256, 19, 23, 2)], "w_rsh1": 4, "step_w1": 48, "k_ib_cl1": 32, "c1_loc_end": 1408, "c1_st_end": 1792}, dummy_b1],
                         flat_2ep_sched(48, 0, 2), max_train_depth=8, coarse_only_print=True)
            # 2. Flat C0=2048 L<=4 (starvation ctrl)
            run_v331_cfg(lib, sig, d, tr_obj, f"{tname} FLAT 2048 L<=4 (starve ctrl)", 8,
                         [{"pool1": [(1408, 0, 12, 4), (384, 12, 19, 4), (256, 19, 23, 4)], "w_rsh1": 3, "step_w1": 96, "boot_k1": 4, "k_ib_cl1": 32, "c1_loc_end": 1408, "c1_st_end": 1792}, dummy_b1],
                         flat_2ep_sched(96, 0, 2), max_train_depth=8, coarse_only_print=True)
            # 3. Stacked SEQ 512 -> 1536 (2048 total cols, equal W bytes!)
            run_v331_cfg(lib, sig, d, tr_obj, f"{tname} SEQ 512->1536 (res+TA)", 8,
                         [{"pool1": [(320, 0, 12, 2), (128, 12, 19, 2), (64, 19, 23, 2)], "C2": 1536, "w_rsh1": 3, "w_rsh2": 3, "step_w1": 64, "step_w2": 64, "k_ib_cl1": 16, "k_ib_cl2": 32, "c1_loc_end": 320, "c1_st_end": 448}, dummy_b1],
                         seq_stack_sched(64, 64, 2, True, False, 1, 1, False, len(d["tr_ids"])), max_train_depth=8, coarse_only_print=True)
            # 4. Stacked SEQ 512 -> 1536 (FROZEN L1 & L2 ctrl)
            run_v331_cfg(lib, sig, d, tr_obj, f"{tname} SEQ 512->1536 (FROZEN L1+L2)", 8,
                         [{"pool1": [(320, 0, 12, 2), (128, 12, 19, 2), (64, 19, 23, 2)], "C2": 1536, "w_rsh1": 3, "w_rsh2": 3, "step_w1": 64, "step_w2": 64, "c1_loc_end": 320, "c1_st_end": 448}, dummy_b1],
                         seq_stack_sched(64, 64, 2, True, False, 1, 1, True, len(d["tr_ids"])), max_train_depth=8, coarse_only_print=True)
            # 5. Stacked SEQ 512 -> 1536 (PURE L2 readout, no W1 skip)
            run_v331_cfg(lib, sig, d, tr_obj, f"{tname} SEQ 512->1536 (L2-ONLY noW1)", 8,
                         [{"pool1": [(320, 0, 12, 2), (128, 12, 19, 2), (64, 19, 23, 2)], "C2": 1536, "w_rsh1": 3, "w_rsh2": 3, "step_w1": 64, "step_w2": 96, "k_ib_cl1": 16, "k_ib_cl2": 32, "c1_loc_end": 320, "c1_st_end": 448}, dummy_b1],
                         seq_stack_sched(64, 96, 2, True, False, 0, 0, False, len(d["tr_ids"])), max_train_depth=8, coarse_only_print=True)
            # 6. Stacked JOINT 512 -> 1536 (no TD)
            j_sched = [
                {"step_copy": 48, "bands": [{"freeze_ta1": 0, "freeze_ta2": 0, "use_w1": 1, "train_w1": 1, "train_w2": 1, "step_w1": 64, "step_w2": 64}, {"freeze_ta1": 1}]},
                {"step_copy": 24, "bands": [{"freeze_ta1": 1, "freeze_ta2": 1, "use_w1": 1, "train_w1": 1, "train_w2": 1, "step_w1": 32, "step_w2": 32}, {"freeze_ta1": 1}]},
            ]
            run_v331_cfg(lib, sig, d, tr_obj, f"{tname} JNT 512->1536 (td=0)", 8,
                         [{"pool1": [(320, 0, 12, 2), (128, 12, 19, 2), (64, 19, 23, 2)], "C2": 1536, "w_rsh1": 3, "w_rsh2": 3, "step_w1": 64, "step_w2": 64, "td_mode": 0, "c1_loc_end": 320, "c1_st_end": 448}, dummy_b1],
                         j_sched, max_train_depth=8, coarse_only_print=True)
            # 7. Stacked JOINT 512 -> 1536 (td=1 top-down credit)
            run_v331_cfg(lib, sig, d, tr_obj, f"{tname} JNT 512->1536 (td=1 rsh=4)", 8,
                         [{"pool1": [(320, 0, 12, 2), (128, 12, 19, 2), (64, 19, 23, 2)], "C2": 1536, "w_rsh1": 3, "w_rsh2": 3, "step_w1": 64, "step_w2": 64, "td_mode": 1, "td_rsh": 4, "c1_loc_end": 320, "c1_st_end": 448}, dummy_b1],
                         j_sched, max_train_depth=8, coarse_only_print=True)
            # 8. Wide 4096 comparison: FLAT 4096 vs SEQ 1024->3072 vs SEQ 1024(mixL12)->3072
            run_v331_cfg(lib, sig, d, tr_obj, f"{tname} FLAT 4096 L<=2 (ctrl)", 8,
                         [{"pool1": [(2816, 0, 12, 2), (768, 12, 19, 2), (512, 19, 23, 2)], "w_rsh1": 5, "step_w1": 32, "k_ib_cl1": 64, "c1_loc_end": 2816, "c1_st_end": 3584}, dummy_b1],
                         flat_2ep_sched(32, 0, 2), max_train_depth=8, coarse_only_print=True)
            run_v331_cfg(lib, sig, d, tr_obj, f"{tname} SEQ 1024->3072 (res+TA)", 8,
                         [{"pool1": [(640, 0, 12, 2), (256, 12, 19, 2), (128, 19, 23, 2)], "C2": 3072, "w_rsh1": 4, "w_rsh2": 4, "step_w1": 48, "step_w2": 64, "k_ib_cl1": 32, "k_ib_cl2": 64, "c1_loc_end": 640, "c1_st_end": 896}, dummy_b1],
                         seq_stack_sched(48, 64, 2, True, False, 1, 1, False, len(d["tr_ids"])), max_train_depth=8, coarse_only_print=True)
            run_v331_cfg(lib, sig, d, tr_obj, f"{tname} SEQ 1024(L12)->3072 (L2=2)", 8,
                         [{"pool1": [(640, 0, 12, (1, 2)), (256, 12, 19, (1, 2)), (128, 19, 23, (1, 2))], "C2": 3072, "w_rsh1": 4, "w_rsh2": 4, "step_w1": 48, "step_w2": 48, "k_ib_cl1": 32, "k_ib_cl2": 64, "c1_loc_end": 640, "c1_st_end": 896}, dummy_b1],
                         seq_stack_sched(48, 48, 2, True, False, 1, 1, False, len(d["tr_ids"])), max_train_depth=8, coarse_only_print=True)

    if args.mode == "stack_full":
        print("\n--- [C2] Full-Tree Equal-Byte (<= 6.88 MB) Stacked vs Flat (400k, Sem-Freq & v15_algn) ---", flush=True)
        for tr_obj, tname in ((t_sfreq, "SemFreq"), (t_v15, "v15Algn")):
            if tr_obj is None:
                continue
            # v33 flat baseline
            run_v331_cfg(lib, sig, d, tr_obj, f"{tname} v33-FLAT C=768 (1-band)", None,
                         [{"pool1": [(768, 0, 23, 2)], "w_rsh1": 3, "step_w1": 48}],
                         flat_2ep_sched(48, 48, 1))
            # Banded flat (C0=4096, C1=512)
            run_v331_cfg(lib, sig, d, tr_obj, f"{tname} BAND-FLAT 4096 / 512", 8,
                         [
                             {"pool1": [(2816, 0, 12, 2), (768, 12, 19, 2), (512, 19, 23, 2)], "w_rsh1": 5, "step_w1": 32, "k_ib_cl1": 64, "c1_loc_end": 2816, "c1_st_end": 3584},
                             {"pool1": [(384, 0, 12, 2), (64, 12, 19, 2), (64, 19, 23, 2)], "w_rsh1": 3, "step_w1": 64, "c1_loc_end": 384, "c1_st_end": 448},
                         ],
                         flat_2ep_sched(32, 64, 2))
            # Banded stacked SEQ (B0: 1024->3072, B1: 512)
            run_v331_cfg(lib, sig, d, tr_obj, f"{tname} BAND-SEQ 1024->3072 / 512", 8,
                         [
                             {"pool1": [(640, 0, 12, (1, 2)), (256, 12, 19, (1, 2)), (128, 19, 23, (1, 2))], "C2": 3072, "w_rsh1": 4, "w_rsh2": 4, "step_w1": 48, "step_w2": 48, "k_ib_cl1": 32, "k_ib_cl2": 64, "c1_loc_end": 640, "c1_st_end": 896},
                             {"pool1": [(384, 0, 12, 2), (64, 12, 19, 2), (64, 19, 23, 2)], "w_rsh1": 3, "step_w1": 64, "c1_loc_end": 384, "c1_st_end": 448},
                         ],
                         seq_stack_sched(48, 48, 2, True, False, 1, 1, False, len(d["tr_ids"])))
            # Banded BOTH stacked (B0: 1024->3072, B1: 192->320)
            run_v331_cfg(lib, sig, d, tr_obj, f"{tname} BOTH-SEQ 1k->3k / 192->320", 8,
                         [
                             {"pool1": [(640, 0, 12, (1, 2)), (256, 12, 19, (1, 2)), (128, 19, 23, (1, 2))], "C2": 3072, "w_rsh1": 4, "w_rsh2": 4, "step_w1": 48, "step_w2": 48, "k_ib_cl1": 32, "k_ib_cl2": 64, "c1_loc_end": 640, "c1_st_end": 896},
                             {"pool1": [(128, 0, 8, (1, 2)), (64, 12, 23, (1, 2))], "C2": 320, "w_rsh1": 2, "w_rsh2": 2, "step_w1": 64, "step_w2": 64, "c1_loc_end": 128, "c1_st_end": 192},
                         ],
                         seq_stack_sched(48, 64, 2, True, True, 1, 1, False, len(d["tr_ids"])))
            # Banded deep coarse (B0: 1024->7168, B1: 384) ~ 6.2 MB
            run_v331_cfg(lib, sig, d, tr_obj, f"{tname} BAND-SEQ 1024->7168 / 384", 8,
                         [
                             {"pool1": [(640, 0, 12, (1, 2)), (256, 12, 19, (1, 2)), (128, 19, 23, (1, 2))], "C2": 7168, "w_rsh1": 4, "w_rsh2": 5, "step_w1": 48, "step_w2": 48, "k_ib_cl1": 32, "k_ib_cl2": 96, "c1_loc_end": 640, "c1_st_end": 896},
                             {"pool1": [(256, 0, 8, 2), (64, 12, 19, 2), (64, 19, 23, 2)], "w_rsh1": 3, "step_w1": 64, "c1_loc_end": 256, "c1_st_end": 320},
                         ],
                         seq_stack_sched(48, 48, 2, True, False, 1, 1, False, len(d["tr_ids"])))

    if args.mode == "scale":
        print("\n--- [D] 5x Scaling: 2.0M WT2 (1ep split 1M+1M for seq vs 1ep flat, <= 6.88 MB) ---", flush=True)
        d2 = prepare_wt2(2_000_000)
        sf2 = build_binary_tree(d2["emb"], d2["counts"], "sem_freq", max_depth=22)
        v15_2 = None
        if Path("/tmp/v24_wt2_prep.npz").exists():
            z = np.load("/tmp/v24_wt2_prep.npz")
            v15_2 = build_v15_aligned_tree(d2["emb"], d2["counts"], z["tok_to_cls"])
        for tr_obj, tname in ((sf2, "SemFreq"), (v15_2, "v15Algn")):
            if tr_obj is None:
                continue
            run_v331_cfg(lib, sig, d2, tr_obj, f"{tname} FLAT 768 2.0M(1e)", None,
                         [{"pool1": [(768, 0, 23, 2)], "w_rsh1": 3, "step_w1": 48}],
                         [{"step_copy": 48, "bands": [{"freeze_ta1": 0, "step_w1": 48}]}])
            run_v331_cfg(lib, sig, d2, tr_obj, f"{tname} BAND-FLAT 4096/512 2.0M(1e)", 8,
                         [
                             {"pool1": [(2816, 0, 12, 2), (768, 12, 19, 2), (512, 19, 23, 2)], "w_rsh1": 5, "step_w1": 32, "k_ib_cl1": 64, "c1_loc_end": 2816, "c1_st_end": 3584},
                             {"pool1": [(384, 0, 12, 2), (64, 12, 19, 2), (64, 19, 23, 2)], "w_rsh1": 3, "step_w1": 64, "c1_loc_end": 384, "c1_st_end": 448},
                         ],
                         [{"step_copy": 48, "bands": [{"freeze_ta1": 0, "step_w1": 32}, {"freeze_ta1": 0, "step_w1": 64}]}])
            run_v331_cfg(lib, sig, d2, tr_obj, f"{tname} BAND-SEQ 1k->3k/512 2.0M", 8,
                         [
                             {"pool1": [(640, 0, 12, (1, 2)), (256, 12, 19, (1, 2)), (128, 19, 23, (1, 2))], "C2": 3072, "w_rsh1": 4, "w_rsh2": 4, "step_w1": 48, "step_w2": 48, "k_ib_cl1": 32, "k_ib_cl2": 64, "c1_loc_end": 640, "c1_st_end": 896},
                             {"pool1": [(384, 0, 12, 2), (64, 12, 19, 2), (64, 19, 23, 2)], "w_rsh1": 3, "step_w1": 64, "c1_loc_end": 384, "c1_st_end": 448},
                         ],
                         [
                             {"n_toks": 1_000_000, "step_copy": 48, "bands": [{"freeze_ta1": 0, "freeze_ta2": 1, "use_w1": 1, "train_w1": 1, "train_w2": 0, "step_w1": 48}, {"freeze_ta1": 0, "step_w1": 64}]},
                             {"n_toks": 2_000_000, "step_copy": 24, "bands": [{"freeze_ta1": 1, "freeze_ta2": 0, "use_w1": 1, "train_w1": 1, "train_w2": 1, "step_w1": 24, "step_w2": 48}, {"freeze_ta1": 1, "step_w1": 32}]},
                         ])


if __name__ == "__main__":
    main()
