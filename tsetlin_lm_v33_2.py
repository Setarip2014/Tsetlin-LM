#!/usr/bin/env python3
"""
tsetlin_lm_v33_2.py

Pure-Integer, Zero-FP, Zero-Backprop, Zero-Hash Sparse 3-Tier BS-CTM (`v33.2`).

Combines three orthogonal upgrades over `v33.1` on WikiText-2 `BPE-8192` `Val-100KB`:
  1. `uint16[2]` sparse clause packing (4 B/clause vs 184 B/clause dense 23-word masks),
     L1d-resident branchless eval, optional prefix sharing across bands, and exact
     bit-parity verification against dense evaluation (`max_abs_diff == 0`).
  2. 3-tier depth banding (`d0-3` / `d4-7` / `d8+`).
  3. `v20`-style 4-head POPCNT induction on the binary tree:
     - H0u/H0b: top-K=4 exact `t-1` unigram and `t-2,t-1` bigram/trigram matches
     - H1: top-K=4 exact `t-2` skip-gram matches weighted by POPCNT similarity to `c1`
     - H2: top-K=4 fuzzy semantic POPCNT matches
     - H3: O(1) per-node Bayesian Dirichlet-excess subtree document cache

Note: Step 1 Option B (threshold-pooled `L1 -> L2`) was tested separately across Modes 1-4
(`P=64/128`, `L2<=2/3`, joint/seq, `400k -> 2.0M`) and dropped because flat `B5 4096` won
across the board (results archived verbatim in `logs/v33_2_sparse_tsetlin_wt2_cpu.log`).
"""

from __future__ import annotations

import argparse
import ctypes
import subprocess
import time
from pathlib import Path

import numpy as np

from tsetlin_lm_v33_binary import (
    SIG_TAU,
    build_binary_tree,
    build_sigmoid_lut_q16,
    eval_btree_bpb,
    prepare_wt2,
    q6_to_i8,
)
from tsetlin_lm_v33_1_stacked import _expand_pool_spec, build_v15_aligned_tree

ROOT = Path(__file__).resolve().parent
C_SRC = ROOT / "tsetlin_v33_2_kernel.c"
SO_PATH = Path("/tmp/libtsetlin_v33_2.so")
NW_CTX = 23
N_HEADS = 5  # H0u, H0b, H1, H2, H3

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


def _ptr(arr, ct):
    if arr is None:
        return ctypes.POINTER(ct)()
    return arr.ctypes.data_as(ctypes.POINTER(ct))


class V332BandStruct(ctypes.Structure):
    _fields_ = [
        ("n_nodes", c_i32),
        ("C", c_i32),
        ("share_from", c_i32),
        ("share_ta_cred", c_i32),
        ("w_rsh", c_i32),
        ("step_w", c_i32),
        ("step_b", c_i32),
        ("freeze_ta", c_i32),
        ("ta_skip", c_i32),
        ("k_mem", c_i32), ("k_fgt", c_i32), ("k_ib", c_i32), ("k_t2", c_i32),
        ("k_reinf", c_i32), ("boot_k", c_i32), ("k_ib_cl", c_i32),
        ("l1_shr", c_i32),
        ("w_lo", p_u8), ("w_hi", p_u8), ("l_max", p_u8),
        ("bp", p_u64), ("inc", p_u64), ("n_inc", p_u8),
        ("lit0", p_u16), ("lit1", p_u16),
        ("W_q6", p_i16), ("b_q6", p_i32), ("node_hits", p_u32),
        ("W_8", p_i8), ("b8", p_i32),
        ("stats", p_u64),
    ]


def load_v332_kernel() -> ctypes.CDLL:
    if (not SO_PATH.exists()) or (C_SRC.stat().st_mtime > SO_PATH.stat().st_mtime):
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror",
             "-shared", "-fPIC", "-o", str(SO_PATH), str(C_SRC)],
            check=True,
        )
    lib = ctypes.CDLL(str(SO_PATH))
    lib.v332_init_ta6_c.argtypes = [
        c_i32, c_i32, c_i32, c_u64, p_u8, p_u8,
        p_u64, p_u64, p_u8, p_u16, p_u16,
    ]
    lib.v332_init_ta6_c.restype = None

    lib.v332_sync_sparse_from_inc_c.argtypes = [
        c_i32, p_u8, p_u8, p_u64, p_u8, p_u16, p_u16,
    ]
    lib.v332_sync_sparse_from_inc_c.restype = None

    lib.v332_train_epoch_c.argtypes = [
        c_i32, p_u16, p_u8,
        c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32, ctypes.POINTER(V332BandStruct),
        p_u8, p_i32, p_u8,
        p_u64, p_u16, p_u8, p_u8, p_u16, c_u16,
        p_u8, p_i32, p_u8,
        p_u16, p_i32, p_i32, c_u64,
    ]
    lib.v332_train_epoch_c.restype = None

    lib.v332_eval_int8_c.argtypes = [
        c_i32, p_u16, p_u8,
        c_i32, c_i32,
        c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32,
        c_i32, ctypes.POINTER(V332BandStruct),
        p_u8, p_i32, p_u8,
        p_u64, p_u16, p_u8, p_u8, p_u16, c_u16,
        p_u8, p_i32, p_u8,
        p_i32, p_i32, p_i32, p_i32,
        p_i32, p_u16, p_u64,
    ]
    lib.v332_eval_int8_c.restype = None

    lib.v332_bench_greedy_c.argtypes = [
        c_i32, p_u16, p_u8,
        c_i32, c_i32,
        c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32,
        c_i32, ctypes.POINTER(V332BandStruct),
        p_u8, p_i32, p_u8,
        p_u64, p_u16, p_u8, p_u8, p_u16, c_u16,
        p_u8, p_i32, p_u8,
        p_i32, p_i32, p_i32, p_i32,
        p_u16,
    ]
    lib.v332_bench_greedy_c.restype = c_u64
    return lib


# -------------------------------------------------------------------------
# 1. Pool & Multi-Tier Banding Helpers
# -------------------------------------------------------------------------

def b5_pool(C: int, lm: int = 2) -> list[tuple]:
    """5-way B5 split (t1 25%, t12 25%, loc 20%, mem 18%, st 12%)."""
    assert C % 64 == 0, f"C must be multiple of 64 (got {C})"
    nb = C // 64
    c_t1 = int(round(nb * 0.25)) * 64
    c_t12 = int(round(nb * 0.25)) * 64
    c_loc = int(round(nb * 0.20)) * 64
    c_st = int(round(nb * 0.12)) * 64
    c_mem = C - (c_t1 + c_t12 + c_loc + c_st)
    return [
        (c_t1, 0, 4, lm),
        (c_t12, 0, 8, lm),
        (c_loc, 0, 12, lm),
        (c_st, 12, 19, lm),
        (c_mem, 19, 23, lm),
    ]


def b5_pool_nested(C_total: int, C_prefix: int, lm: int = 2) -> list[tuple]:
    """Build C_total clauses where [0..C_prefix) is a balanced B5 pool for shared-prefix bands."""
    assert 0 < C_prefix <= C_total
    if C_prefix == C_total:
        return b5_pool(C_total, lm)
    return b5_pool(C_prefix, lm) + b5_pool(C_total - C_prefix, lm)


def split_tree_tiers(tree: dict, cuts: tuple[int, ...]) -> dict:
    """Partition internal nodes into len(cuts)+1 bands by depth (e.g. (4, 8) -> d0-3 / d4-7 / d8+)."""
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
    n_bands = len(cuts) + 1
    assert 1 <= n_bands <= 3
    node_band = np.empty(n_nodes, dtype=np.uint8)
    node_bidx = np.empty(n_nodes, dtype=np.int32)
    n_nodes_b, b_init_b = [], []
    bounds = [0] + list(cuts) + [10**9]
    for bi in range(n_bands):
        lo_d, hi_d = bounds[bi], bounds[bi + 1]
        ids = np.nonzero((depth >= lo_d) & (depth < hi_d))[0]
        node_band[ids] = bi
        node_bidx[ids] = np.arange(len(ids), dtype=np.int32)
        n_nodes_b.append(len(ids))
        b_init_b.append(np.ascontiguousarray(tree["bias_init_q6"][ids].copy()))

    # Precompute node_p1_q8 in [1, 255] directly from bias_init_q6 (train-only unigram prior)
    lo_f = tree["bias_init_q6"].astype(np.float64) / (SIG_TAU * 64.0)
    p1 = 1.0 / (1.0 + np.exp(-lo_f))
    node_p1_q8 = np.clip(np.rint(p1 * 255.0), 1, 255).astype(np.uint8)
    return {
        "n_bands": n_bands,
        "cuts": cuts,
        "node_band": np.ascontiguousarray(node_band),
        "node_bidx": np.ascontiguousarray(node_bidx),
        "n_nodes_b": n_nodes_b,
        "b_init_b": b_init_b,
        "node_p1_q8": np.ascontiguousarray(node_p1_q8),
        "depth": depth,
    }


def head_mask_label(hm: int) -> str:
    if hm < 0:
        return "leg1H"
    if hm == 0:
        return "noH"
    parts = []
    if hm & 1:
        parts.append("H0")
    if hm & 2:
        parts.append("H1")
    if hm & 4:
        parts.append("H2")
    if hm & 8:
        parts.append("H3")
    return "+".join(parts)


class Band332:
    def __init__(
        self, lib, n_nodes: int, b_init_q6: np.ndarray,
        C: int, pool: list[tuple] | None = None,
        share_from: int = -1, share_ta_cred: int = 1,
        w_rsh: int = 4, step_w: int = 24, step_b: int = 32,
        ta_skip: int = 4,
        k_mem: int = 5, k_fgt: int = 3, k_ib: int = 4, k_t2: int = 6,
        k_reinf: int = 3, boot_k: int = 2, k_ib_cl: int | None = None,
        l1_shr: int = 12, seed: int = 3301,
    ):
        self.n_nodes = int(n_nodes)
        self.C = int(C)
        self.share_from = int(share_from)
        if k_ib_cl is None:
            k_ib_cl = max(16, self.C // 64) if self.share_from < 0 else 0

        if self.share_from < 0:
            if pool is None:
                pool = b5_pool(self.C, 2)
            self.w_lo, self.w_hi, self.l_max = _expand_pool_spec(pool)
            assert len(self.w_lo) == self.C
            assert int(self.l_max.max()) <= 2, "v33.2 uint16[2] sparse packing requires l_max <= 2"
            self.bp = np.empty((self.C, 5, NW_CTX), dtype=np.uint64)
            self.inc = np.empty((self.C, NW_CTX), dtype=np.uint64)
            self.n_inc = np.empty(self.C, dtype=np.uint8)
            self.lit0 = np.empty(self.C, dtype=np.uint16)
            self.lit1 = np.empty(self.C, dtype=np.uint16)
            lib.v332_init_ta6_c(
                self.C, 30, 3, seed,
                _ptr(self.w_lo, ctypes.c_uint8), _ptr(self.w_hi, ctypes.c_uint8),
                _ptr(self.bp, ctypes.c_uint64), _ptr(self.inc, ctypes.c_uint64),
                _ptr(self.n_inc, ctypes.c_uint8), _ptr(self.lit0, ctypes.c_uint16),
                _ptr(self.lit1, ctypes.c_uint16),
            )
        else:
            self.w_lo = self.w_hi = self.l_max = None
            self.bp = self.inc = self.n_inc = self.lit0 = self.lit1 = None

        self.W_q6 = np.zeros((self.n_nodes, self.C), dtype=np.int16)
        self.W_8 = np.zeros((self.n_nodes, self.C), dtype=np.int8)
        self.b_q6 = np.ascontiguousarray(b_init_q6.astype(np.int32).copy())
        self.b8 = np.ascontiguousarray((self.b_q6 >> 6).astype(np.int32))
        self.node_hits = np.zeros(self.n_nodes, dtype=np.uint32)
        self.stats = np.zeros(8, dtype=np.uint64)

        self.s = V332BandStruct(
            n_nodes=self.n_nodes, C=self.C,
            share_from=self.share_from, share_ta_cred=int(share_ta_cred),
            w_rsh=w_rsh, step_w=step_w, step_b=step_b, freeze_ta=0, ta_skip=ta_skip,
            k_mem=k_mem, k_fgt=k_fgt, k_ib=k_ib, k_t2=k_t2,
            k_reinf=k_reinf, boot_k=boot_k, k_ib_cl=k_ib_cl, l1_shr=l1_shr,
            w_lo=_ptr(self.w_lo, ctypes.c_uint8), w_hi=_ptr(self.w_hi, ctypes.c_uint8),
            l_max=_ptr(self.l_max, ctypes.c_uint8),
            bp=_ptr(self.bp, ctypes.c_uint64), inc=_ptr(self.inc, ctypes.c_uint64),
            n_inc=_ptr(self.n_inc, ctypes.c_uint8),
            lit0=_ptr(self.lit0, ctypes.c_uint16), lit1=_ptr(self.lit1, ctypes.c_uint16),
            W_q6=_ptr(self.W_q6, ctypes.c_int16), b_q6=_ptr(self.b_q6, ctypes.c_int32),
            node_hits=_ptr(self.node_hits, ctypes.c_uint32),
            W_8=_ptr(self.W_8, ctypes.c_int8), b8=_ptr(self.b8, ctypes.c_int32),
            stats=_ptr(self.stats, ctypes.c_uint64),
        )

    def sync_eval(self):
        self.W_8[:] = q6_to_i8(self.W_q6)
        self.b8[:] = (self.b_q6 >> 6).astype(np.int32)

    def footprint_bytes(self, sparse: bool = True) -> int:
        tot = self.n_nodes * self.C + self.n_nodes * 2  # int8 W + packed int16 bias
        if self.share_from < 0:
            tot += (self.C * 4) if sparse else (self.inc.nbytes + self.C * 3)
        return tot


def run_v332_cfg(
    lib, sig, d: dict, tree: dict, name: str,
    cuts: tuple[int, ...], band_cfgs: list[dict],
    epochs: int = 2, step_copy: int = 48,
    attn_win: int = 256, h2_win: int = 0, head_mask: int = 15,
    h3_win: int = 2048, h3_content_only: int = 0, h3_scale: int = 64, h3_smooth_q8: int = 256,
    ta_freeze_ep: int = 1, sw_decay: bool = True,
    print_ep1: bool = False, check_parity: bool = False, bench_standalone: bool = True,
    seed: int = 3301,
):
    bs = split_tree_tiers(tree, cuts)
    n_bands = bs["n_bands"]
    assert len(band_cfgs) == n_bands
    holders = [
        Band332(lib, bs["n_nodes_b"][i], bs["b_init_b"][i], seed=seed + i * 1009, **band_cfgs[i])
        for i in range(n_bands)
    ]
    MD = tree["MD"]
    n_nodes_tot = tree["n_nodes"]

    w_copy_q6 = np.zeros(3 * MD, dtype=np.int32)
    w_head_q6 = np.zeros(N_HEADS * MD, dtype=np.int32)
    if head_mask < 0:
        w_copy_q6[:MD] = 32 * 64
        w_copy_q6[MD : 2 * MD] = 64 * 64
        w_copy_q6[2 * MD :] = 16 * 64
    else:
        # Sensible pure-integer init matching v33.1 scale (vote is Q4 ~0..48, >>4)
        w_head_q6[0 * MD : 1 * MD] = 24 * 64   # H0u
        w_head_q6[1 * MD : 2 * MD] = 48 * 64   # H0b
        w_head_q6[2 * MD : 3 * MD] = 12 * 64   # H1
        w_head_q6[3 * MD : 4 * MD] = 12 * 64   # H2
        w_head_q6[4 * MD : 5 * MD] = 24 * 64   # H3

    arr_t = V332BandStruct * n_bands
    base_sw = [h.s.step_w for h in holders]
    base_sb = [h.s.step_b for h in holders]

    def _pack_bands(ep: int):
        cb = arr_t()
        for bi, h in enumerate(holders):
            h.s.freeze_ta = 1 if (ep >= ta_freeze_ep) else 0
            if sw_decay and ep > 0:
                sh = min(ep, 2)
                h.s.step_w = max(6, base_sw[bi] >> sh) if base_sw[bi] > 0 else 0
                h.s.step_b = max(4, base_sb[bi] >> sh) if base_sb[bi] > 0 else 0
            else:
                h.s.step_w = base_sw[bi]
                h.s.step_b = base_sb[bi]
            cb[bi] = h.s
        return cb

    def _eval(e_ids, e_rst, e_bytes, use_dense: int = 0):
        cb = arr_t()
        for bi, h in enumerate(holders):
            h.sync_eval()
            cb[bi] = h.s
        wh8 = np.ascontiguousarray((w_head_q6 >> 6).astype(np.int32))
        wc8 = np.ascontiguousarray((w_copy_q6 >> 6).astype(np.int32))
        lo = np.empty((len(e_ids), MD), dtype=np.int32)
        pr = np.empty(len(e_ids), dtype=np.uint16)
        ns = np.zeros(12, dtype=np.uint64)
        lib.v332_eval_int8_c(
            len(e_ids), _ptr(e_ids, ctypes.c_uint16), _ptr(e_rst, ctypes.c_uint8),
            MD, n_nodes_tot, attn_win, h2_win, head_mask,
            h3_win, h3_content_only, h3_scale, h3_smooth_q8,
            use_dense, n_bands, cb,
            _ptr(bs["node_band"], ctypes.c_uint8), _ptr(bs["node_bidx"], ctypes.c_int32),
            _ptr(bs["node_p1_q8"], ctypes.c_uint8),
            _ptr(d["tok_c64"], ctypes.c_uint64), _ptr(d["tok_bloom"], ctypes.c_uint16),
            _ptr(d["is_content"], ctypes.c_uint8), _ptr(d["tok_tier"], ctypes.c_uint8),
            _ptr(d["parity_toks"], ctypes.c_uint16), d["nl_id"],
            _ptr(tree["path_len"], ctypes.c_uint8), _ptr(tree["path_nodes"], ctypes.c_int32),
            _ptr(tree["path_bits"], ctypes.c_uint8),
            _ptr(tree["child_l"], ctypes.c_int32), _ptr(tree["child_r"], ctypes.c_int32),
            _ptr(wh8, ctypes.c_int32), _ptr(wc8, ctypes.c_int32),
            _ptr(lo, ctypes.c_int32), _ptr(pr, ctypes.c_uint16), _ptr(ns, ctypes.c_uint64),
        )
        ev = eval_btree_bpb(lo, e_ids, e_rst, e_bytes, tree)
        vi = ev["valid_idx"]
        nt = max(1, len(vi))
        ev["t1"] = 100.0 * float((pr[vi] == e_ids[vi]).mean())
        ev["us_g"] = float(ns[1]) / (1000.0 * nt)
        ev["us_tot"] = float(ns[2]) / (1000.0 * nt)
        ev["us_ctx"] = float(ns[3]) / (1000.0 * nt)
        ev["us_cl"] = float(ns[4]) / (1000.0 * nt)
        ev["us_wk"] = float(ns[5]) / (1000.0 * nt)
        ev["us_ps"] = float(ns[6]) / (1000.0 * nt)
        ev["fs"] = [float(ns[8 + bi]) / nt for bi in range(n_bands)]
        ev["lo"] = lo
        ev["pr"] = pr
        if bench_standalone and use_dense == 0:
            pr2 = np.empty(len(e_ids), dtype=np.uint16)
            el = lib.v332_bench_greedy_c(
                len(e_ids), _ptr(e_ids, ctypes.c_uint16), _ptr(e_rst, ctypes.c_uint8),
                MD, n_nodes_tot, attn_win, h2_win, head_mask,
                h3_win, h3_content_only, h3_scale, h3_smooth_q8,
                0, n_bands, cb,
                _ptr(bs["node_band"], ctypes.c_uint8), _ptr(bs["node_bidx"], ctypes.c_int32),
                _ptr(bs["node_p1_q8"], ctypes.c_uint8),
                _ptr(d["tok_c64"], ctypes.c_uint64), _ptr(d["tok_bloom"], ctypes.c_uint16),
                _ptr(d["is_content"], ctypes.c_uint8), _ptr(d["tok_tier"], ctypes.c_uint8),
                _ptr(d["parity_toks"], ctypes.c_uint16), d["nl_id"],
                _ptr(tree["path_len"], ctypes.c_uint8), _ptr(tree["path_nodes"], ctypes.c_int32),
                _ptr(tree["path_bits"], ctypes.c_uint8),
                _ptr(tree["child_l"], ctypes.c_int32), _ptr(tree["child_r"], ctypes.c_int32),
                _ptr(wh8, ctypes.c_int32), _ptr(wc8, ctypes.c_int32),
                _ptr(pr2, ctypes.c_uint16),
            )
            assert np.array_equal(pr, pr2), "Standalone bench pred mismatch!"
            ev["us_sa"] = float(el) / (1000.0 * nt)
        else:
            ev["us_sa"] = ev["us_tot"]
        return ev

    fixed_b = n_nodes_tot * 4 + d["tok_c64"].nbytes + (3 if head_mask < 0 else N_HEADS) * MD * 2
    if head_mask >= 0 and (head_mask & 8):
        fixed_b += n_nodes_tot  # node_p1_q8 (1 B/node)
    fp_sp_mb = (sum(h.footprint_bytes(sparse=True) for h in holders) + fixed_b) / (1024.0 * 1024.0)
    fp_dn_mb = (sum(h.footprint_bytes(sparse=False) for h in holders) + fixed_b) / (1024.0 * 1024.0)

    def _report(suffix: str, tr_s: float):
        ev = _eval(d["va_ids"], d["va_rst"], d["va_bytes"], 0)
        te = _eval(d["tr_ev_ids"], d["tr_ev_rst"], d["tr_ev_bytes"], 0)
        fstr = "/".join(f"{x:.0f}" for x in ev["fs"])
        tstr = f"{ev['us_sa']:4.1f}us({ev['us_ctx']:.1f}+{ev['us_cl']:.1f}+{ev['us_wk']:.1f}+{ev['us_ps']:.1f})"
        print(
            f"  {name + suffix:42s} | {fp_sp_mb:4.2f}MB | Tr={te['bpb_cal']:.4f} BPB={ev['bpb_cal']:.4f} "
            f"(nat64={ev['bpb_nat64']:.4f}, d07={ev['bpb_d07']:.4f}+d8p={ev['bpb_d8p']:.4f}) "
            f"| T1={ev['t1']:5.2f}% | {tstr} | f={fstr} | {tr_s:4.1f}s",
            flush=True,
        )
        if check_parity:
            ev_d = _eval(d["va_ids"], d["va_rst"], d["va_bytes"], 1)
            mdiff = int(np.max(np.abs(ev["lo"] - ev_d["lo"])))
            pdiff = int(np.sum(ev["pr"] != ev_d["pr"]))
            cb = arr_t()
            for bi, h in enumerate(holders):
                cb[bi] = h.s
            wh8 = np.ascontiguousarray((w_head_q6 >> 6).astype(np.int32))
            wc8 = np.ascontiguousarray((w_copy_q6 >> 6).astype(np.int32))
            pr_d = np.empty(len(d["va_ids"]), dtype=np.uint16)
            el_d = lib.v332_bench_greedy_c(
                len(d["va_ids"]), _ptr(d["va_ids"], ctypes.c_uint16), _ptr(d["va_rst"], ctypes.c_uint8),
                MD, n_nodes_tot, attn_win, h2_win, head_mask,
                h3_win, h3_content_only, h3_scale, h3_smooth_q8,
                1, n_bands, cb,
                _ptr(bs["node_band"], ctypes.c_uint8), _ptr(bs["node_bidx"], ctypes.c_int32),
                _ptr(bs["node_p1_q8"], ctypes.c_uint8),
                _ptr(d["tok_c64"], ctypes.c_uint64), _ptr(d["tok_bloom"], ctypes.c_uint16),
                _ptr(d["is_content"], ctypes.c_uint8), _ptr(d["tok_tier"], ctypes.c_uint8),
                _ptr(d["parity_toks"], ctypes.c_uint16), d["nl_id"],
                _ptr(tree["path_len"], ctypes.c_uint8), _ptr(tree["path_nodes"], ctypes.c_int32),
                _ptr(tree["path_bits"], ctypes.c_uint8),
                _ptr(tree["child_l"], ctypes.c_int32), _ptr(tree["child_r"], ctypes.c_int32),
                _ptr(wh8, ctypes.c_int32), _ptr(wc8, ctypes.c_int32),
                _ptr(pr_d, ctypes.c_uint16),
            )
            us_d = float(el_d) / (1000.0 * max(1, len(ev["valid_idx"])))
            print(
                f"    [PARITY] sparse vs dense: logit_max_abs_diff={mdiff}, pred_diffs={pdiff} "
                f"| dense={fp_dn_mb:.2f}MB ({us_d:.1f}us) -> sparse={fp_sp_mb:.2f}MB ({ev['us_sa']:.1f}us, "
                f"{us_d / max(0.01, ev['us_sa']):.2f}x speedup, -{fp_dn_mb - fp_sp_mb:.2f}MB)",
                flush=True,
            )
            assert mdiff == 0 and pdiff == 0, f"Parity failed! mdiff={mdiff}, pdiff={pdiff}"
        return ev, te

    t0 = time.time()
    nt = len(d["tr_ids"])
    for ep in range(epochs):
        cb = _pack_bands(ep)
        sc = max(4, step_copy >> min(ep, 2)) if (sw_decay and ep > 0 and step_copy > 0) else step_copy
        lib.v332_train_epoch_c(
            nt, _ptr(d["tr_ids"], ctypes.c_uint16), _ptr(d["tr_rst"], ctypes.c_uint8),
            MD, n_nodes_tot, attn_win, h2_win, head_mask, sc,
            h3_win, h3_content_only, h3_scale, h3_smooth_q8,
            n_bands, cb,
            _ptr(bs["node_band"], ctypes.c_uint8), _ptr(bs["node_bidx"], ctypes.c_int32),
            _ptr(bs["node_p1_q8"], ctypes.c_uint8),
            _ptr(d["tok_c64"], ctypes.c_uint64), _ptr(d["tok_bloom"], ctypes.c_uint16),
            _ptr(d["is_content"], ctypes.c_uint8), _ptr(d["tok_tier"], ctypes.c_uint8),
            _ptr(d["parity_toks"], ctypes.c_uint16), d["nl_id"],
            _ptr(tree["path_len"], ctypes.c_uint8), _ptr(tree["path_nodes"], ctypes.c_int32),
            _ptr(tree["path_bits"], ctypes.c_uint8),
            _ptr(sig, ctypes.c_uint16), _ptr(w_head_q6, ctypes.c_int32), _ptr(w_copy_q6, ctypes.c_int32),
            seed + ep * 313,
        )
        if print_ep1 and ep == 0 and epochs > 1:
            _report(" [1e]", time.time() - t0)
    ev, te = _report("", time.time() - t0)
    if head_mask >= 0:
        wh8 = (w_head_q6 >> 6).reshape(N_HEADS, MD)
        nm = ["H0u", "H0b", "H1", "H2", "H3"]
        gsum = " ".join(f"{nm[h]}={wh8[h, :12].mean():.0f}/{wh8[h, 12:].mean():.0f}" for h in range(N_HEADS))
        print(f"    [GATES d<12/d>=12] {gsum}", flush=True)
    return ev, te, holders


# -------------------------------------------------------------------------
# 2. Preset Configs & CLI
# -------------------------------------------------------------------------

def get_band_preset(name: str):
    """Return (cuts, band_cfgs) tuple."""
    if name == "2t_4k_512":
        return (8,), [
            dict(C=4096, w_rsh=4, step_w=24),
            dict(C=512, w_rsh=2, step_w=48),
        ]
    if name == "3t_8k_4k_384":
        return (4, 8), [
            dict(C=8192, w_rsh=5, step_w=20),
            dict(C=4096, w_rsh=4, step_w=24),
            dict(C=384, w_rsh=2, step_w=48),
        ]
    if name == "3t_8k_4k_512":
        return (4, 8), [
            dict(C=8192, w_rsh=5, step_w=20),
            dict(C=4096, w_rsh=4, step_w=24),
            dict(C=512, w_rsh=2, step_w=48),
        ]
    if name == "3t_8ks_4k_512":
        return (4, 8), [
            dict(C=8192, pool=b5_pool_nested(8192, 4096), w_rsh=5, step_w=20),
            dict(C=4096, share_from=0, share_ta_cred=1, w_rsh=4, step_w=24),
            dict(C=512, w_rsh=2, step_w=48),
        ]
    if name == "3t_8ks_2k_512":
        return (4, 8), [
            dict(C=8192, pool=b5_pool_nested(8192, 2048), w_rsh=5, step_w=20),
            dict(C=2048, share_from=0, share_ta_cred=1, w_rsh=3, step_w=32),
            dict(C=512, w_rsh=2, step_w=48),
        ]
    if name == "3t_8k_4k_448":
        return (4, 8), [
            dict(C=8192, w_rsh=5, step_w=20),
            dict(C=4096, w_rsh=4, step_w=24),
            dict(C=448, w_rsh=2, step_w=48),
        ]
    if name == "3t_16k_4k_448":
        return (4, 8), [
            dict(C=16384, w_rsh=6, step_w=16),
            dict(C=4096, w_rsh=4, step_w=24),
            dict(C=448, w_rsh=2, step_w=48),
        ]
    if name == "3t_16ks_4k_448":
        return (4, 8), [
            dict(C=16384, pool=b5_pool_nested(16384, 4096), w_rsh=6, step_w=16),
            dict(C=4096, share_from=0, share_ta_cred=1, w_rsh=4, step_w=24),
            dict(C=448, w_rsh=2, step_w=48),
        ]
    if name == "3t_16k_4k_512":
        return (4, 8), [
            dict(C=16384, w_rsh=6, step_w=16),
            dict(C=4096, w_rsh=4, step_w=24),
            dict(C=512, w_rsh=2, step_w=48),
        ]
    if name == "3t_16ks_4k_512":
        return (4, 8), [
            dict(C=16384, pool=b5_pool_nested(16384, 4096), w_rsh=6, step_w=16),
            dict(C=4096, share_from=0, share_ta_cred=1, w_rsh=4, step_w=24),
            dict(C=512, w_rsh=2, step_w=48),
        ]
    if name == "3t_16ks_8k_512":
        return (4, 8), [
            dict(C=16384, pool=b5_pool_nested(16384, 8192), w_rsh=6, step_w=16),
            dict(C=8192, share_from=0, share_ta_cred=1, w_rsh=5, step_w=20),
            dict(C=512, w_rsh=2, step_w=48),
        ]
    if name == "3t_6ks_3k_512":
        return (4, 8), [
            dict(C=6144, pool=b5_pool_nested(6144, 3072), w_rsh=4, step_w=20),
            dict(C=3072, share_from=0, share_ta_cred=1, w_rsh=4, step_w=28),
            dict(C=512, w_rsh=2, step_w=48),
        ]
    if name == "3t_8ks_4k_448":
        return (4, 8), [
            dict(C=8192, pool=b5_pool_nested(8192, 4096), w_rsh=5, step_w=20),
            dict(C=4096, share_from=0, share_ta_cred=1, w_rsh=4, step_w=24),
            dict(C=448, w_rsh=2, step_w=48),
        ]
    if name == "3t_8ks_4k_512_wr4":
        return (4, 8), [
            dict(C=8192, pool=b5_pool_nested(8192, 4096), w_rsh=4, step_w=16),
            dict(C=4096, share_from=0, share_ta_cred=1, w_rsh=4, step_w=24),
            dict(C=512, w_rsh=2, step_w=48),
        ]
    if name == "3t_8ks_4k_640":
        return (4, 8), [
            dict(C=8192, pool=b5_pool_nested(8192, 4096), w_rsh=5, step_w=20),
            dict(C=4096, share_from=0, share_ta_cred=1, w_rsh=4, step_w=24),
            dict(C=640, w_rsh=2, step_w=48),
        ]
    raise ValueError(f"Unknown preset: {name}")


def main():
    ap = argparse.ArgumentParser(description="v33.2 Sparse 3-Tier 4-Head BS-CTM")
    ap.add_argument("--mode", required=True, choices=["parity_heads", "heads_h3", "tiers_a", "tiers_b", "run"])
    ap.add_argument("--train-toks", type=int, default=400_000)
    ap.add_argument("--tree", default="sem_freq", choices=["sem_freq", "v15_algn"])
    ap.add_argument("--preset", default="3t_8ks_4k_512")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--attn-win", type=int, default=1024)
    ap.add_argument("--h2-win", type=int, default=256)
    ap.add_argument("--head-mask", type=int, default=15)
    ap.add_argument("--h3-win", type=int, default=2048)
    ap.add_argument("--h3-content-only", type=int, default=0)
    ap.add_argument("--h3-scale", type=int, default=64)
    ap.add_argument("--step-copy", type=int, default=48)
    ap.add_argument("--print-ep1", action="store_true")
    ap.add_argument("--check-parity", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    lib = load_v332_kernel()
    sig = build_sigmoid_lut_q16()
    d = prepare_wt2(args.train_toks)
    sf = build_binary_tree(d["emb"], d["counts"], "sem_freq", max_depth=22)
    v15 = None
    if Path("/tmp/v24_wt2_prep.npz").exists():
        v15 = build_v15_aligned_tree(d["emb"], d["counts"], np.load("/tmp/v24_wt2_prep.npz")["tok_to_cls"])

    print("=" * 130)
    print(f"[v33.2] Sparse 3-Tier 4-Head BS-CTM (0 n-grams, 0 FP, 0 BP) | mode={args.mode} | train={args.train_toks:,}")
    print("        Refs: v33.1 SemFreq B5 4096/512 (5.77MB)=2.0380 (400k 2e, 35.0us) / 1.9420 (2.0M 1e) / 1.9085 (2.0M 2e, 37.3us)")
    print("        Time format: standalone_incl_push_us (ctx+clause+walk+push)")
    print("=" * 130, flush=True)

    if args.mode == "parity_heads":
        bs3 = split_tree_tiers(sf, (4, 8))
        print(f"  [SemFreq node counts] 2-tier d0-7/d8+ = {split_tree_tiers(sf, (8,))['n_nodes_b']} | 3-tier d0-3/d4-7/d8+ = {bs3['n_nodes_b']}", flush=True)
        cuts, cfgs = get_band_preset("2t_4k_512")
        run_v332_cfg(lib, sig, d, sf, "SF 4k/512 leg1H W=256 (PARITY)", cuts, cfgs, head_mask=-1, attn_win=256, check_parity=True)
        run_v332_cfg(lib, sig, d, sf, "SF 4k/512 noH (mem cls only)", cuts, cfgs, head_mask=0, attn_win=256, step_copy=0)
        run_v332_cfg(lib, sig, d, sf, "SF 4k/512 H0 (top4 u+b) W=256", cuts, cfgs, head_mask=1, attn_win=256)
        run_v332_cfg(lib, sig, d, sf, "SF 4k/512 H0+H1 W=256", cuts, cfgs, head_mask=3, attn_win=256)
        run_v332_cfg(lib, sig, d, sf, "SF 4k/512 H0+H1+H2 W=256", cuts, cfgs, head_mask=7, attn_win=256)
        run_v332_cfg(lib, sig, d, sf, "SF 4k/512 4H W256 H3(w2048,sc64)", cuts, cfgs, head_mask=15, attn_win=256, h2_win=256, h3_win=2048, h3_scale=64)
        run_v332_cfg(lib, sig, d, sf, "SF 4k/512 4H W1024/256 H3(w2048,sc64)", cuts, cfgs, head_mask=15, attn_win=1024, h2_win=256, h3_win=2048, h3_scale=64)

    elif args.mode == "heads_h3":
        cuts, cfgs = get_band_preset("2t_4k_512")
        run_v332_cfg(lib, sig, d, sf, "SF 4k/512 H0+H3 W256 H3(w2048,sc64)", cuts, cfgs, head_mask=9, attn_win=256, h3_win=2048, h3_scale=64)
        run_v332_cfg(lib, sig, d, sf, "SF 4k/512 H3-only W256 H3(w2048,sc64)", cuts, cfgs, head_mask=8, attn_win=256, h3_win=2048, h3_scale=64)
        run_v332_cfg(lib, sig, d, sf, "SF 4k/512 4H W512/256 H3(w2048,sc64)", cuts, cfgs, head_mask=15, attn_win=512, h2_win=256, h3_win=2048, h3_scale=64)
        run_v332_cfg(lib, sig, d, sf, "SF 4k/512 4H W1024/256 H3(w2048,sc64)", cuts, cfgs, head_mask=15, attn_win=1024, h2_win=256, h3_win=2048, h3_scale=64)
        run_v332_cfg(lib, sig, d, sf, "SF 4k/512 4H W2048/256 H3(w2048,sc64)", cuts, cfgs, head_mask=15, attn_win=2048, h2_win=256, h3_win=2048, h3_scale=64)
        run_v332_cfg(lib, sig, d, sf, "SF 4k/512 4H W1024/128 H3(w2048,sc64)", cuts, cfgs, head_mask=15, attn_win=1024, h2_win=128, h3_win=2048, h3_scale=64)

    elif args.mode == "tiers_a":
        hm, aw, h2w, hs, hw = args.head_mask, args.attn_win, args.h2_win, args.h3_scale, args.h3_win
        for pn in ("2t_4k_512", "3t_6ks_3k_512", "3t_8ks_4k_448", "3t_8ks_4k_512", "3t_8ks_4k_512_wr4", "3t_8k_4k_384"):
            cuts, cfgs = get_band_preset(pn)
            run_v332_cfg(lib, sig, d, sf, f"SF {pn} {head_mask_label(hm)} W{aw}/{h2w}", cuts, cfgs,
                         head_mask=hm, attn_win=aw, h2_win=h2w, h3_scale=hs, h3_win=hw,
                         h3_content_only=args.h3_content_only, check_parity=(pn == "3t_8ks_4k_512"))

    elif args.mode == "tiers_b":
        hm, aw, h2w, hs, hw = args.head_mask, args.attn_win, args.h2_win, args.h3_scale, args.h3_win
        for pn in ("3t_16ks_4k_512", "3t_16ks_8k_512", "3t_8ks_4k_640"):
            cuts, cfgs = get_band_preset(pn)
            run_v332_cfg(lib, sig, d, sf, f"SF {pn} {head_mask_label(hm)} W{aw}/{h2w}", cuts, cfgs,
                         head_mask=hm, attn_win=aw, h2_win=h2w, h3_scale=hs, h3_win=hw,
                         h3_content_only=args.h3_content_only)
        cuts, cfgs = get_band_preset("3t_8ks_4k_512")
        run_v332_cfg(lib, sig, d, sf, f"SF 3t_8ks_4k_512 3ep {head_mask_label(hm)}", cuts, cfgs,
                     epochs=3, head_mask=hm, attn_win=aw, h2_win=h2w, h3_scale=hs, h3_win=hw,
                     h3_content_only=args.h3_content_only)
        if v15 is not None:
            run_v332_cfg(lib, sig, d, v15, f"v15 3t_8ks_4k_512 {head_mask_label(hm)}", cuts, cfgs,
                         epochs=2, head_mask=hm, attn_win=aw, h2_win=h2w, h3_scale=hs, h3_win=hw,
                         h3_content_only=args.h3_content_only)

    elif args.mode == "run":
        tr_obj = sf if args.tree == "sem_freq" else v15
        assert tr_obj is not None
        cuts, cfgs = get_band_preset(args.preset)
        lbl = args.tag or f"{args.tree[:3]} {args.preset} {head_mask_label(args.head_mask)} W{args.attn_win}/{args.h2_win} {args.epochs}e"
        run_v332_cfg(
            lib, sig, d, tr_obj, lbl, cuts, cfgs,
            epochs=args.epochs, step_copy=args.step_copy,
            attn_win=args.attn_win, h2_win=args.h2_win, head_mask=args.head_mask,
            h3_win=args.h3_win, h3_content_only=args.h3_content_only, h3_scale=args.h3_scale,
            print_ep1=args.print_ep1, check_parity=args.check_parity,
        )


if __name__ == "__main__":
    main()
