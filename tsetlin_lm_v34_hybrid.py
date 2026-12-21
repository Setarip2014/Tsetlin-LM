#!/usr/bin/env python3
"""
tsetlin_lm_v34_hybrid.py

Track A — Pure-Integer, Zero-FP, Zero-BPTT `minGRU-q8s8 -> SemFreq Binary Tree` Hybrid (`v34`).

Replaces the dense `H x V` softmax (`8,192` dot products/token) of the `v34` FineWeb-Edu gate
with a depth-banded `O(log V)` `SemFreq` binary-tree readout (`~12` dot products/token) paired
with optional `v33.3`-compatible `H0-H3` POPCNT induction + `O(1)` Bayesian Dirichlet cache.

Runtime C99 OpenMP kernel (`tsetlin_v34_hybrid_kernel.c`):
  - 0 FP instructions in compiled `.so` (verified via `objdump -d`)
  - 0 cross-layer BPTT (strictly forward-only within-layer diagonal RTRL + 1-step `TokEmb`)
  - Exact `int8` `[-127, 127]` inter-layer recurrent state + pure-integer `Int-RMSNorm`
  - Deterministic OpenMP chunk-parallel training (bit-identical across thread counts `T`)

Floating-point arithmetic is used strictly offline for LUT generation, PPMI-SVD tree building,
and BPB evaluation.

Modes:
  --mode verify    : 6-way bit-exact parity, RTRL-vs-0BPTT check, round-trip, & decode latency
  --mode tune      : Fast 100k-tok WT2 shift / step-size sanity sweep
  --mode bench_wt2 : WT2 (400k -> 2.0M) benchmark vs v33.2/v30 + H=512 (<=16 MB) decode probe
  --mode gate_fw   : FineWeb-Edu 50m -> 250m (<=16 MB) OpenMP runner (reuses `v28_data/`)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tsetlin_lm_v33_binary import (
    SIG_TAU,
    build_binary_tree,
    build_sigmoid_lut_q16,
    eval_btree_bpb,
    prepare_wt2,
    q6_to_i8,
)
from tsetlin_lm_v33_2 import head_mask_label, split_tree_tiers
from tsetlin_lm_v33_3 import build_exp_lut_q16, build_log_sig_lut_q9

C_SRC = ROOT / "tsetlin_v34_hybrid_kernel.c"
SO_PATH = Path("/tmp/libtsetlin_v34.so")
N_HEADS = 5  # H0u, H0b, H1, H2, H3
V34_LUT_HALF = 256
V34_W_CAP_Q6 = 8128
V34_W_CAP_I4_Q6 = 14280
V34_B_CAP_Q6 = 32768

p_i8 = ctypes.POINTER(ctypes.c_int8)
p_u8 = ctypes.POINTER(ctypes.c_uint8)
p_i16 = ctypes.POINTER(ctypes.c_int16)
p_u16 = ctypes.POINTER(ctypes.c_uint16)
p_i32 = ctypes.POINTER(ctypes.c_int32)
p_u64 = ctypes.POINTER(ctypes.c_uint64)
c_i32 = ctypes.c_int32
c_u64 = ctypes.c_uint64


def _ptr(arr: np.ndarray | None, ct):
    if arr is None:
        return ctypes.POINTER(ct)()
    return arr.ctypes.data_as(ctypes.POINTER(ct))


def v34_row_bytes_i4(cols: int) -> int:
    return (int(cols) + 1) // 2


def v34_row_bytes_t5(cols: int) -> int:
    return (int(cols) + 4) // 5


def v34_row_bytes_mode(cols: int, bits: int) -> int:
    if bits == 2:
        return v34_row_bytes_t5(cols)
    if bits == 4:
        return v34_row_bytes_i4(cols)
    return int(cols)


class V34EvalView(ctypes.Structure):
    _fields_ = [
        ("V", c_i32), ("n_nodes", c_i32), ("MD", c_i32), ("n_coarse", c_i32), ("n_fine", c_i32),
        ("L", c_i32), ("H", c_i32), ("fine_l0", c_i32), ("D_c", c_i32), ("D_f", c_i32),
        ("in_rsh", c_i32), ("rsh_c", c_i32), ("rsh_f", c_i32),
        ("head_mask", c_i32), ("attn_win", c_i32), ("h2_win", c_i32),
        ("h3_win", c_i32), ("h3_scale", c_i32), ("h3_smooth_q8", c_i32),
        ("E_8", p_i8), ("Wz_8", p_i8), ("Wh_8", p_i8),
        ("bz_8", p_i32), ("bh_8", p_i32), ("gam_8", p_i8),
        ("Wc_8", p_i8), ("bc_8", p_i32), ("Wf_8", p_i8), ("bf_8", p_i32),
        ("wh_8", p_i32),
        ("node_is_fine", p_u8), ("node_bidx", p_i32), ("node_p1_q8", p_u8),
        ("path_len", p_u8), ("path_nodes", p_i32), ("path_bits", p_u8),
        ("child_l", p_i32), ("child_r", p_i32),
        ("tok_c64", p_u64), ("sig_q8", p_u16), ("tanh_q7", p_i8),
        ("w_bits", c_i32), ("head_bits", c_i32),
        ("use_shift", c_i32), ("spatial_bp", c_i32),
        ("E_4", p_u8), ("Es", p_u8),
        ("Wz_4", p_u8), ("Wzs", p_u8),
        ("Wh_4", p_u8), ("Whs", p_u8),
        ("Wc_4", p_u8), ("Wcs", p_u8),
        ("Wf_4", p_u8), ("Wfs", p_u8),
        ("use_resid", c_i32), ("wc_per_layer", c_i32),
        ("i4_cap_q6", c_i32),
    ]


p_view = ctypes.POINTER(V34EvalView)


SIMD_NAMES = {0: "scalar", 1: "avx2", 2: "neon", 3: "neon_dotprod"}


def load_v34_kernel(
    so_path: Path | None = None,
    force_rebuild: bool = False,
    extra_flags: tuple[str, ...] = (),
) -> ctypes.CDLL:
    sp = SO_PATH if so_path is None else Path(so_path)
    hdr = ROOT / "v28_scaling" / "v28_integer_math.h"
    need = force_rebuild or (not sp.exists())
    if not need:
        sm = sp.stat().st_mtime
        if C_SRC.stat().st_mtime > sm or (hdr.exists() and hdr.stat().st_mtime > sm):
            need = True
    if need:
        from tsetlin_lm_v33_3 import compile_openmp_shared
        compile_openmp_shared(C_SRC, sp, extra_flags=(f"-I{ROOT}", *extra_flags))
    lib = ctypes.CDLL(str(sp))
    lib.v34_omp_max_threads_c.argtypes = []
    lib.v34_omp_max_threads_c.restype = c_i32
    lib.v34_simd_mode_c.argtypes = []
    lib.v34_simd_mode_c.restype = c_i32
    lib.v34_dot_i8_c.argtypes = [p_i8, p_i8, c_i32]
    lib.v34_dot_i8_c.restype = c_i32
    lib.v34_dot_i4_i8_c.argtypes = [p_u8, p_i8, c_i32]
    lib.v34_dot_i4_i8_c.restype = c_i32
    lib.v34_dot_t5_i8_c.argtypes = [p_u8, p_i8, c_i32]
    lib.v34_dot_t5_i8_c.restype = c_i32
    lib.v34_pack_rows_i4_c.argtypes = [p_i16, c_i32, c_i32, p_u8, p_u8]
    lib.v34_pack_rows_i4_c.restype = None
    lib.v34_unpack_rows_i4_c.argtypes = [p_u8, p_u8, c_i32, c_i32, p_i8]
    lib.v34_unpack_rows_i4_c.restype = None
    lib.v34_pack_rows_t5_c.argtypes = [p_i16, c_i32, c_i32, p_u8, p_u8]
    lib.v34_pack_rows_t5_c.restype = None
    lib.v34_unpack_rows_t5_c.argtypes = [p_u8, p_u8, c_i32, c_i32, p_i8]
    lib.v34_unpack_rows_t5_c.restype = None
    lib.v34_pack_rows_per_layer_c.argtypes = [p_i16, c_i32, c_i32, c_i32, c_i32, p_u8, p_u8]
    lib.v34_pack_rows_per_layer_c.restype = None
    lib.v34_unpack_rows_per_layer_c.argtypes = [p_u8, p_u8, c_i32, c_i32, c_i32, c_i32, p_i8]
    lib.v34_unpack_rows_per_layer_c.restype = None

    lib.v34_train_epoch_c.argtypes = [
        c_i32, p_u16, p_u8,
        c_i32, p_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32, c_i32,
        p_view, p_u16,
        p_i16, p_i8, p_i32, p_i32,
        p_i16, p_i8, p_i32, p_i32,
        p_i16, p_i8, p_i32, p_i32,
        p_i32, p_i32, p_i32, p_i32,
        p_i32, p_i32, p_i32, p_i32,
        p_i16, p_i8, p_i32, p_i32,
        p_i16, p_i8, p_i32, p_i32,
        p_i32, p_i32, p_i32, p_i32,
        p_i16, p_i8, p_i32, p_i32,
        p_i32, p_i32, p_i32, p_i32,
        p_i32, p_i32, p_i32, p_i32,
        p_u8, p_u8,
        p_u8, p_u8,
        p_u8, p_u8,
        p_u8, p_u8,
        p_u8, p_u8,
    ]
    lib.v34_train_epoch_c.restype = None

    lib.v34_eval_stream_c.argtypes = [
        c_i32, p_u16, p_u8, p_view, c_i32, p_i32, p_u16, p_u64,
    ]
    lib.v34_eval_stream_c.restype = c_u64

    lib.v34_bench_greedy_c.argtypes = [
        c_i32, p_u16, p_u8, p_view, p_u16,
    ]
    lib.v34_bench_greedy_c.restype = c_u64

    lib.v34_generate_batch_c.argtypes = [
        c_i32, p_u16, p_i32,
        c_i32, c_i32, c_i32, c_i32,
        p_view, p_u16, p_i16, p_u16,
        c_u64, p_u16,
    ]
    lib.v34_generate_batch_c.restype = c_u64
    return lib


# -------------------------------------------------------------------------
# 1. Offline Pure-Integer Activation LUTs (Q5 input -> Q8 sig / Q7 tanh)
# -------------------------------------------------------------------------

def build_sig_q8_lut() -> np.ndarray:
    """Q5 input [-256..256] ([-8.0, +8.0]) -> uint16 in [1..255] (rounded sigmoid * 256)."""
    xs = np.arange(-V34_LUT_HALF, V34_LUT_HALF + 1, dtype=np.float64) / 32.0
    ps = 1.0 / (1.0 + np.exp(-xs))
    return np.ascontiguousarray(np.clip(np.rint(ps * 256.0), 1, 255).astype(np.uint16))


def build_tanh_q7_lut() -> np.ndarray:
    """Q5 input [-256..256] ([-8.0, +8.0]) -> int8 in [-127..127] (rounded tanh * 127)."""
    xs = np.arange(-V34_LUT_HALF, V34_LUT_HALF + 1, dtype=np.float64) / 32.0
    ts = np.tanh(xs)
    return np.ascontiguousarray(np.clip(np.rint(ts * 127.0), -127, 127).astype(np.int8))


def default_shifts(H: int, D_c: int, D_f: int) -> tuple[int, int, int]:
    """Scale-matched bit shifts keeping pre-activations in unit-variance linear zone."""
    in_rsh = max(8, int(round(0.5 * math.log2(max(16, H)) + 6.0)))
    rsh_c = max(7, int(round(0.5 * math.log2(max(16, D_c)) + 5.0)))
    rsh_f = max(7, int(round(0.5 * math.log2(max(16, D_f)) + 5.0)))
    return in_rsh, rsh_c, rsh_f


# -------------------------------------------------------------------------
# 2. V34HybridModel (minGRU -> SemFreq Binary Tree + H0-H3 Induction)
# -------------------------------------------------------------------------

class V34HybridModel:
    def __init__(
        self,
        lib: ctypes.CDLL,
        tree: dict,
        V: int | None = None,
        H: int = 256,
        n_layers: int = 4,
        fine_layers: int = 1,
        fine_l0: int = 0,
        coarse_cut: int = 8,
        head_mask: int = 15,
        in_rsh: int | None = None,
        rsh_c: int | None = None,
        rsh_f: int | None = None,
        emb_std: float = 52.0,
        w_std: float = 24.0,
        out_std: float = 3.0,
        chrono_bias: bool = True,
        init_emb: np.ndarray | None = None,
        seed: int = 3401,
        eval_only: bool = False,
        w_bits: int = 8,
        head_bits: int = 8,
        use_shift: int = 0,
        spatial_bp: int = 0,
        use_resid: int = 0,
        wc_per_layer: int = 0,
        i4_cap_q6: int = V34_W_CAP_Q6,
    ):
        assert 1 <= n_layers <= 8, f"n_layers must be 1..8, got {n_layers}"
        assert 16 <= H <= 512, f"H must be 16..512, got {H}"
        assert 1 <= fine_layers <= n_layers, f"fine_layers must be 1..{n_layers}"
        assert w_bits in (2, 4, 8), f"w_bits must be 2, 4, or 8, got {w_bits}"
        assert head_bits in (2, 4, 8), f"head_bits must be 2, 4, or 8, got {head_bits}"
        assert V34_W_CAP_Q6 <= int(i4_cap_q6) <= V34_W_CAP_I4_Q6, (
            f"i4_cap_q6 must be in [{V34_W_CAP_Q6}..{V34_W_CAP_I4_Q6}], got {i4_cap_q6}"
        )
        if fine_l0 < 0:
            fine_l0 = n_layers - fine_layers
        assert 0 <= fine_l0 <= n_layers - fine_layers, f"fine_l0={fine_l0} out of range for L={n_layers}, F={fine_layers}"
        self.lib = lib
        self.tree = tree
        self.V = int(len(tree["path_len"]) if V is None else V)
        self.n_nodes = int(tree["n_nodes"])
        self.MD = int(tree["MD"])
        self.L = int(n_layers)
        self.H = int(H)
        self.fine_layers = int(fine_layers)
        self.fine_l0 = int(fine_l0)
        self.coarse_cut = int(coarse_cut)
        self.D_c = self.L * self.H
        self.D_f = self.fine_layers * self.H
        self.head_mask = int(head_mask)
        self.eval_only = bool(eval_only)
        self.w_bits = int(w_bits)
        self.head_bits = int(head_bits)
        self.use_shift = int(bool(use_shift))
        self.spatial_bp = int(bool(spatial_bp))
        self.use_resid = int(bool(use_resid))
        self.wc_per_layer = int(bool(wc_per_layer)) if self.head_bits <= 4 else 0
        self.i4_cap_q6 = int(i4_cap_q6)
        self._backbone_frozen = False

        di, dc, df = default_shifts(self.H, self.D_c, self.D_f)
        self.in_rsh = int(di if in_rsh is None else in_rsh)
        self.rsh_c = int(dc if rsh_c is None else rsh_c)
        self.rsh_f = int(df if rsh_f is None else rsh_f)

        self.bs = split_tree_tiers(tree, (self.coarse_cut,))
        self.n_coarse = int(self.bs["n_nodes_b"][0])
        self.n_fine = int(self.bs["n_nodes_b"][1])
        self.node_is_fine = np.ascontiguousarray(self.bs["node_band"], dtype=np.uint8)
        self.node_bidx = np.ascontiguousarray(self.bs["node_bidx"], dtype=np.int32)
        self.node_p1_q8 = np.ascontiguousarray(self.bs["node_p1_q8"], dtype=np.uint8)

        self.sig_q8 = build_sig_q8_lut()
        self.tanh_q7 = build_tanh_q7_lut()

        # Ensure contiguous tree arrays
        self._path_len = np.ascontiguousarray(tree["path_len"], dtype=np.uint8)
        self._path_nodes = np.ascontiguousarray(tree["path_nodes"], dtype=np.int32)
        self._path_bits = np.ascontiguousarray(tree["path_bits"], dtype=np.uint8)
        self._child_l = np.ascontiguousarray(tree["child_l"], dtype=np.int32)
        self._child_r = np.ascontiguousarray(tree["child_r"], dtype=np.int32)
        self._dummy_c64 = np.zeros(self.V, dtype=np.uint64)

        if eval_only:
            self._init_eval_only()
        else:
            self._init_trainable(emb_std, w_std, out_std, chrono_bias, init_emb, seed)
        self.sync_eval()

    def _alloc_eval_mirrors(self) -> None:
        rb_e = v34_row_bytes_i4(self.H)
        rb_w = v34_row_bytes_mode(self.H, self.w_bits)
        nf = max(1, self.n_fine)
        if self.w_bits <= 4:
            self.E_8 = self.Wz_8 = self.Wh_8 = None
            self.E_4 = np.zeros((self.V, rb_e), dtype=np.uint8)
            self.Es = np.ones(self.V, dtype=np.uint8)
            self.Wz_4 = np.zeros((self.L, self.H, rb_w), dtype=np.uint8)
            self.Wzs = np.ones((self.L, self.H), dtype=np.uint8)
            self.Wh_4 = np.zeros((self.L, self.H, rb_w), dtype=np.uint8)
            self.Whs = np.ones((self.L, self.H), dtype=np.uint8)
        else:
            self.E_4 = self.Es = self.Wz_4 = self.Wzs = self.Wh_4 = self.Whs = None
            self.E_8 = np.zeros((self.V, self.H), dtype=np.int8)
            self.Wz_8 = np.zeros((self.L, self.H, self.H), dtype=np.int8)
            self.Wh_8 = np.zeros((self.L, self.H, self.H), dtype=np.int8)

        if self.head_bits <= 4:
            self.Wc_8 = self.Wf_8 = None
            if self.wc_per_layer:
                rb_hh = v34_row_bytes_mode(self.H, self.head_bits)
                self.Wc_4 = np.zeros((self.n_coarse, self.L * rb_hh), dtype=np.uint8)
                self.Wcs = np.ones((self.n_coarse, self.L), dtype=np.uint8)
                self.Wf_4 = np.zeros((nf, self.fine_layers * rb_hh), dtype=np.uint8)
                self.Wfs = np.ones((nf, self.fine_layers), dtype=np.uint8)
            else:
                rb_dc = v34_row_bytes_mode(self.D_c, self.head_bits)
                rb_df = v34_row_bytes_mode(self.D_f, self.head_bits)
                self.Wc_4 = np.zeros((self.n_coarse, rb_dc), dtype=np.uint8)
                self.Wcs = np.ones(self.n_coarse, dtype=np.uint8)
                self.Wf_4 = np.zeros((nf, rb_df), dtype=np.uint8)
                self.Wfs = np.ones(nf, dtype=np.uint8)
        else:
            self.Wc_4 = self.Wcs = self.Wf_4 = self.Wfs = None
            self.Wc_8 = np.zeros((self.n_coarse, self.D_c), dtype=np.int8)
            self.Wf_8 = np.zeros((nf, self.D_f), dtype=np.int8)

        self.bz_8 = np.zeros((self.L, self.H), dtype=np.int32)
        self.bh_8 = np.zeros((self.L, self.H), dtype=np.int32)
        self.gm_8 = np.full((self.L, self.H), 64, dtype=np.int8)
        self.bc_8 = np.zeros(self.n_coarse, dtype=np.int32)
        self.bf_8 = np.zeros(nf, dtype=np.int32)
        self.wh_8 = np.zeros((N_HEADS, self.MD), dtype=np.int32)

    def _init_eval_only(self) -> None:
        self.E_q6 = self.Wz_q6 = self.Wh_q6 = self.gm_q6 = self.Wc_q6 = self.Wf_q6 = None
        self.bz_q6 = self.bh_q6 = self.bc_q6 = self.bf_q6 = self.wh_q6 = None
        self._opt: dict[str, np.ndarray] = {}
        self._alloc_eval_mirrors()

    def _init_trainable(
        self, emb_std: float, w_std: float, out_std: float, chrono_bias: bool,
        init_emb: np.ndarray | None, seed: int,
    ) -> None:
        rng = np.random.default_rng(seed)

        def _rn(shape, std_i8):
            arr = np.rint(rng.normal(0.0, std_i8 * 64.0, size=shape))
            return np.ascontiguousarray(np.clip(arr, -V34_W_CAP_Q6, V34_W_CAP_Q6).astype(np.int16))

        if init_emb is not None and init_emb.shape[0] == self.V:
            # Strictly train-only PPMI-SVD warm start projected via deterministic orthogonal-ish matrix
            d0 = init_emb.shape[1]
            proj = rng.normal(0.0, 1.0 / math.sqrt(max(1, d0)), size=(d0, self.H)).astype(np.float64)
            with np.errstate(all="ignore"):
                e = init_emb.astype(np.float64) @ proj
            assert np.isfinite(e).all(), "Non-finite value in SVD embedding projection!"
            rms = float(np.sqrt(np.mean(e * e))) + 1e-8
            e = e * (emb_std / rms)
            self.E_q6 = np.ascontiguousarray(
                np.clip(np.rint(e * 64.0), -V34_W_CAP_Q6, V34_W_CAP_Q6).astype(np.int16)
            )
        else:
            self.E_q6 = _rn((self.V, self.H), emb_std)
        self.Wz_q6 = _rn((self.L, self.H, self.H), w_std)
        self.Wh_q6 = _rn((self.L, self.H, self.H), w_std)
        self.bz_q6 = np.zeros((self.L, self.H), dtype=np.int32)
        if chrono_bias:
            for l in range(self.L):
                lo = -48.0 - 16.0 * min(l, 4)  # Q5: [-1.5..-3.5] (slow memory)
                hi = 32.0                      # Q5: +1.0 (fast local syntax)
                vals = np.rint(np.linspace(lo, hi, self.H) * 64.0)
                self.bz_q6[l] = np.clip(vals, -V34_B_CAP_Q6, V34_B_CAP_Q6).astype(np.int32)
        self.bh_q6 = np.zeros((self.L, self.H), dtype=np.int32)
        self.gm_q6 = np.full((self.L, self.H), 64 * 64, dtype=np.int16)

        self.Wc_q6 = _rn((self.n_coarse, self.D_c), out_std)
        self.bc_q6 = np.ascontiguousarray(
            np.clip(self.bs["b_init_b"][0].copy(), -V34_B_CAP_Q6, V34_B_CAP_Q6), dtype=np.int32
        )
        if self.n_fine > 0:
            self.Wf_q6 = _rn((self.n_fine, self.D_f), out_std)
            self.bf_q6 = np.ascontiguousarray(
                np.clip(self.bs["b_init_b"][1].copy(), -V34_B_CAP_Q6, V34_B_CAP_Q6), dtype=np.int32
            )
        else:
            self.Wf_q6 = np.zeros((1, self.D_f), dtype=np.int16)
            self.bf_q6 = np.zeros(1, dtype=np.int32)

        self.wh_q6 = np.zeros((N_HEADS, self.MD), dtype=np.int32)
        init_h = (24, 48, 12, 12, 24)
        for h, v in enumerate(init_h):
            self.wh_q6[h, :] = v * 64

        self._alloc_eval_mirrors()

        # Pure-integer L1-Adam state (int32 Q4 EMA)
        self._opt = {}
        for name, ref in (
            ("E", self.E_q6), ("Wz", self.Wz_q6), ("Wh", self.Wh_q6),
            ("bz", self.bz_q6), ("bh", self.bh_q6), ("gm", self.gm_q6),
            ("Wc", self.Wc_q6), ("bc", self.bc_q6), ("Wf", self.Wf_q6),
            ("bf", self.bf_q6), ("wh", self.wh_q6),
        ):
            self._opt[f"m{name}"] = np.zeros(ref.shape, dtype=np.int32)
            self._opt[f"v{name}"] = np.zeros(ref.shape, dtype=np.int32)

    def sync_eval(self, sync_backbone: bool | None = None, sync_head: bool = True) -> None:
        if self.E_q6 is None:
            return
        do_bb = (not self._backbone_frozen) if sync_backbone is None else bool(sync_backbone)
        if do_bb:
            if self.w_bits <= 4:
                self.lib.v34_pack_rows_i4_c(
                    _ptr(self.E_q6, ctypes.c_int16), self.V, self.H,
                    _ptr(self.E_4, ctypes.c_uint8), _ptr(self.Es, ctypes.c_uint8),
                )
                pack_fn = self.lib.v34_pack_rows_t5_c if self.w_bits == 2 else self.lib.v34_pack_rows_i4_c
                pack_fn(
                    _ptr(self.Wz_q6, ctypes.c_int16), self.L * self.H, self.H,
                    _ptr(self.Wz_4, ctypes.c_uint8), _ptr(self.Wzs, ctypes.c_uint8),
                )
                pack_fn(
                    _ptr(self.Wh_q6, ctypes.c_int16), self.L * self.H, self.H,
                    _ptr(self.Wh_4, ctypes.c_uint8), _ptr(self.Whs, ctypes.c_uint8),
                )
            else:
                self.E_8[:] = q6_to_i8(self.E_q6)
                self.Wz_8[:] = q6_to_i8(self.Wz_q6)
                self.Wh_8[:] = q6_to_i8(self.Wh_q6)
            self.bz_8[:] = (self.bz_q6 >> 6).astype(np.int32)
            self.bh_8[:] = (self.bh_q6 >> 6).astype(np.int32)
            self.gm_8[:] = np.clip(q6_to_i8(self.gm_q6).astype(np.int32), 8, 127).astype(np.int8)
        if sync_head:
            if self.head_bits <= 4:
                if self.wc_per_layer:
                    self.lib.v34_pack_rows_per_layer_c(
                        _ptr(self.Wc_q6, ctypes.c_int16), self.n_coarse, self.L, self.H, self.head_bits,
                        _ptr(self.Wc_4, ctypes.c_uint8), _ptr(self.Wcs, ctypes.c_uint8),
                    )
                    self.lib.v34_pack_rows_per_layer_c(
                        _ptr(self.Wf_q6, ctypes.c_int16), max(1, self.n_fine), self.fine_layers, self.H, self.head_bits,
                        _ptr(self.Wf_4, ctypes.c_uint8), _ptr(self.Wfs, ctypes.c_uint8),
                    )
                else:
                    pack_fn = self.lib.v34_pack_rows_t5_c if self.head_bits == 2 else self.lib.v34_pack_rows_i4_c
                    pack_fn(
                        _ptr(self.Wc_q6, ctypes.c_int16), self.n_coarse, self.D_c,
                        _ptr(self.Wc_4, ctypes.c_uint8), _ptr(self.Wcs, ctypes.c_uint8),
                    )
                    pack_fn(
                        _ptr(self.Wf_q6, ctypes.c_int16), max(1, self.n_fine), self.D_f,
                        _ptr(self.Wf_4, ctypes.c_uint8), _ptr(self.Wfs, ctypes.c_uint8),
                    )
            else:
                self.Wc_8[:] = q6_to_i8(self.Wc_q6)
                self.Wf_8[:] = q6_to_i8(self.Wf_q6)
            self.bc_8[:] = (self.bc_q6 >> 6).astype(np.int32)
            self.bf_8[:] = (self.bf_q6 >> 6).astype(np.int32)
            self.wh_8[:] = np.clip((self.wh_q6 >> 6).astype(np.int32), 0, 256)

    def param_count(self) -> int:
        p = self.V * self.H + 2 * self.L * self.H * self.H + 3 * self.L * self.H
        p += self.n_coarse * (self.D_c + 1) + self.n_fine * (self.D_f + 1)
        if self.head_mask != 0:
            p += N_HEADS * self.MD
        return int(p)

    def footprint_bytes(self) -> int:
        """Exact packed static inference footprint in bytes (0 hidden tables, 0 B unpack RAM)."""
        if self.w_bits <= 4:
            rb_e = v34_row_bytes_i4(self.H)
            rb_w = v34_row_bytes_mode(self.H, self.w_bits)
            b_emb = self.V * (rb_e + 1)
            b_cell = 2 * self.L * self.H * (rb_w + 1) + 2 * self.L * self.H * 2 + self.L * self.H
        else:
            b_emb = self.V * self.H
            b_cell = 2 * self.L * self.H * self.H + 2 * self.L * self.H * 2 + self.L * self.H
        if self.head_bits <= 4:
            if self.wc_per_layer:
                rb_hh = v34_row_bytes_mode(self.H, self.head_bits)
                b_c = self.n_coarse * (self.L * (rb_hh + 1) + 2)
                b_f = self.n_fine * (self.fine_layers * (rb_hh + 1) + 2)
            else:
                b_c = self.n_coarse * (v34_row_bytes_mode(self.D_c, self.head_bits) + 1 + 2)
                b_f = self.n_fine * (v34_row_bytes_mode(self.D_f, self.head_bits) + 1 + 2)
        else:
            b_c = self.n_coarse * (self.D_c + 2)
            b_f = self.n_fine * (self.D_f + 2)
        b_tree = self.n_nodes * 4  # int16 child_l, child_r
        b_lut = len(self.sig_q8) * 2 + len(self.tanh_q7)
        b_h = 0
        if self.head_mask != 0:
            if self.head_mask & 4:
                b_h += self.V * 8
            b_h += N_HEADS * self.MD * 2
            if self.head_mask & 8:
                b_h += self.n_nodes
        return int(b_emb + b_cell + b_c + b_f + b_tree + b_lut + b_h)

    def footprint_mb(self) -> float:
        return self.footprint_bytes() / (1024.0 * 1024.0)

    def _make_view(
        self, tok_c64: np.ndarray | None,
        attn_win: int = 2048, h2_win: int = 128, h3_win: int = 2048,
        h3_scale: int = 64, h3_smooth_q8: int = 256,
        head_mask_override: int | None = None,
    ) -> V34EvalView:
        c64 = self._dummy_c64 if tok_c64 is None else np.ascontiguousarray(tok_c64, dtype=np.uint64)
        self._last_c64_ref = c64
        v = V34EvalView()
        v.V = self.V
        v.n_nodes = self.n_nodes
        v.MD = self.MD
        v.n_coarse = self.n_coarse
        v.n_fine = self.n_fine
        v.L = self.L
        v.H = self.H
        v.fine_l0 = self.fine_l0
        v.D_c = self.D_c
        v.D_f = self.D_f
        v.in_rsh = self.in_rsh
        v.rsh_c = self.rsh_c
        v.rsh_f = self.rsh_f
        if head_mask_override is not None and head_mask_override >= 0:
            v.head_mask = int(self.head_mask & int(head_mask_override))
        else:
            v.head_mask = self.head_mask
        v.attn_win = int(attn_win)
        v.h2_win = int(h2_win)
        v.h3_win = int(h3_win)
        v.h3_scale = int(h3_scale)
        v.h3_smooth_q8 = int(h3_smooth_q8)
        v.E_8 = _ptr(self.E_8, ctypes.c_int8)
        v.Wz_8 = _ptr(self.Wz_8, ctypes.c_int8)
        v.Wh_8 = _ptr(self.Wh_8, ctypes.c_int8)
        v.bz_8 = _ptr(self.bz_8, ctypes.c_int32)
        v.bh_8 = _ptr(self.bh_8, ctypes.c_int32)
        v.gam_8 = _ptr(self.gm_8, ctypes.c_int8)
        v.Wc_8 = _ptr(self.Wc_8, ctypes.c_int8)
        v.bc_8 = _ptr(self.bc_8, ctypes.c_int32)
        v.Wf_8 = _ptr(self.Wf_8, ctypes.c_int8)
        v.bf_8 = _ptr(self.bf_8, ctypes.c_int32)
        v.wh_8 = _ptr(self.wh_8, ctypes.c_int32)
        v.node_is_fine = _ptr(self.node_is_fine, ctypes.c_uint8)
        v.node_bidx = _ptr(self.node_bidx, ctypes.c_int32)
        v.node_p1_q8 = _ptr(self.node_p1_q8, ctypes.c_uint8)
        v.path_len = _ptr(self._path_len, ctypes.c_uint8)
        v.path_nodes = _ptr(self._path_nodes, ctypes.c_int32)
        v.path_bits = _ptr(self._path_bits, ctypes.c_uint8)
        v.child_l = _ptr(self._child_l, ctypes.c_int32)
        v.child_r = _ptr(self._child_r, ctypes.c_int32)
        v.tok_c64 = _ptr(c64, ctypes.c_uint64)
        v.sig_q8 = _ptr(self.sig_q8, ctypes.c_uint16)
        v.tanh_q7 = _ptr(self.tanh_q7, ctypes.c_int8)
        v.w_bits = self.w_bits
        v.head_bits = self.head_bits
        v.use_shift = self.use_shift
        v.spatial_bp = self.spatial_bp
        v.E_4 = _ptr(self.E_4, ctypes.c_uint8)
        v.Es = _ptr(self.Es, ctypes.c_uint8)
        v.Wz_4 = _ptr(self.Wz_4, ctypes.c_uint8)
        v.Wzs = _ptr(self.Wzs, ctypes.c_uint8)
        v.Wh_4 = _ptr(self.Wh_4, ctypes.c_uint8)
        v.Whs = _ptr(self.Whs, ctypes.c_uint8)
        v.Wc_4 = _ptr(self.Wc_4, ctypes.c_uint8)
        v.Wcs = _ptr(self.Wcs, ctypes.c_uint8)
        v.Wf_4 = _ptr(self.Wf_4, ctypes.c_uint8)
        v.Wfs = _ptr(self.Wfs, ctypes.c_uint8)
        v.use_resid = self.use_resid
        v.wc_per_layer = self.wc_per_layer
        v.i4_cap_q6 = self.i4_cap_q6
        return v

    def train_epoch(
        self,
        ids: np.ndarray,
        rst: np.ndarray | None,
        aux: dict,
        sig_lut: np.ndarray,
        ep: int = 0,
        chunk_len: int = 128,
        overlap: int = 64,
        batch_chunks: int = 8,
        n_threads: int = 0,
        use_rtrl: int = 1,
        step_cell: int = 48,
        step_emb: int = 64,
        step_tree: int = 64,
        step_head: int = 48,
        wd_sh: int = 11,
        decay: bool = True,
        attn_win: int = 2048,
        h2_win: int = 128,
        h3_win: int = 2048,
        h3_scale: int = 64,
        h3_smooth_q8: int = 256,
        seed: int = 3401,
        shuffle: bool = True,
    ) -> dict[str, Any]:
        assert self.E_q6 is not None, "Model was loaded eval_only=True"
        if step_cell > 0 or step_emb > 0:
            self._backbone_frozen = False
        self.sync_eval()
        ids = np.ascontiguousarray(ids, dtype=np.uint16)
        N = len(ids)
        if N < 2:
            return {"tok_s": 0.0, "n_steps": 0, "sec": 0.0}
        rst_a = None if rst is None else np.ascontiguousarray(rst, dtype=np.uint8)
        starts = np.arange(0, N - 1, chunk_len, dtype=np.int32)
        if shuffle and len(starts) > 1:
            rng = np.random.default_rng(seed)
            rng.shuffle(starts)
        starts = np.ascontiguousarray(starts, dtype=np.int32)

        if n_threads <= 0:
            n_threads = int(self.lib.v34_omp_max_threads_c())
        sh = min(ep, 2) if decay and ep > 0 else 0
        sc = max(4, step_cell >> sh) if step_cell > 0 else 0
        se = max(4, step_emb >> sh) if step_emb > 0 else 0
        st = max(4, step_tree >> sh) if step_tree > 0 else 0
        shd = max(4, step_head >> sh) if step_head > 0 else 0

        ov = overlap if (self.head_mask != 0 or overlap > 0) else 0
        view = self._make_view(aux.get("tok_c64"), attn_win, h2_win, h3_win, h3_scale, h3_smooth_q8)
        o = self._opt
        t0 = time.perf_counter()
        self.lib.v34_train_epoch_c(
            N, _ptr(ids, ctypes.c_uint16), _ptr(rst_a, ctypes.c_uint8),
            len(starts), _ptr(starts, ctypes.c_int32), int(chunk_len), int(ov),
            int(batch_chunks), int(n_threads), int(use_rtrl),
            int(sc), int(se), int(st), int(shd), int(wd_sh),
            ctypes.byref(view), _ptr(sig_lut, ctypes.c_uint16),
            _ptr(self.E_q6, ctypes.c_int16), _ptr(self.E_8, ctypes.c_int8),
            _ptr(o["mE"], ctypes.c_int32), _ptr(o["vE"], ctypes.c_int32),
            _ptr(self.Wz_q6, ctypes.c_int16), _ptr(self.Wz_8, ctypes.c_int8),
            _ptr(o["mWz"], ctypes.c_int32), _ptr(o["vWz"], ctypes.c_int32),
            _ptr(self.Wh_q6, ctypes.c_int16), _ptr(self.Wh_8, ctypes.c_int8),
            _ptr(o["mWh"], ctypes.c_int32), _ptr(o["vWh"], ctypes.c_int32),
            _ptr(self.bz_q6, ctypes.c_int32), _ptr(self.bz_8, ctypes.c_int32),
            _ptr(o["mbz"], ctypes.c_int32), _ptr(o["vbz"], ctypes.c_int32),
            _ptr(self.bh_q6, ctypes.c_int32), _ptr(self.bh_8, ctypes.c_int32),
            _ptr(o["mbh"], ctypes.c_int32), _ptr(o["vbh"], ctypes.c_int32),
            _ptr(self.gm_q6, ctypes.c_int16), _ptr(self.gm_8, ctypes.c_int8),
            _ptr(o["mgm"], ctypes.c_int32), _ptr(o["vgm"], ctypes.c_int32),
            _ptr(self.Wc_q6, ctypes.c_int16), _ptr(self.Wc_8, ctypes.c_int8),
            _ptr(o["mWc"], ctypes.c_int32), _ptr(o["vWc"], ctypes.c_int32),
            _ptr(self.bc_q6, ctypes.c_int32), _ptr(self.bc_8, ctypes.c_int32),
            _ptr(o["mbc"], ctypes.c_int32), _ptr(o["vbc"], ctypes.c_int32),
            _ptr(self.Wf_q6, ctypes.c_int16), _ptr(self.Wf_8, ctypes.c_int8),
            _ptr(o["mWf"], ctypes.c_int32), _ptr(o["vWf"], ctypes.c_int32),
            _ptr(self.bf_q6, ctypes.c_int32), _ptr(self.bf_8, ctypes.c_int32),
            _ptr(o["mbf"], ctypes.c_int32), _ptr(o["vbf"], ctypes.c_int32),
            _ptr(self.wh_q6, ctypes.c_int32), _ptr(self.wh_8, ctypes.c_int32),
            _ptr(o["mwh"], ctypes.c_int32), _ptr(o["vwh"], ctypes.c_int32),
            _ptr(self.E_4, ctypes.c_uint8), _ptr(self.Es, ctypes.c_uint8),
            _ptr(self.Wz_4, ctypes.c_uint8), _ptr(self.Wzs, ctypes.c_uint8),
            _ptr(self.Wh_4, ctypes.c_uint8), _ptr(self.Whs, ctypes.c_uint8),
            _ptr(self.Wc_4, ctypes.c_uint8), _ptr(self.Wcs, ctypes.c_uint8),
            _ptr(self.Wf_4, ctypes.c_uint8), _ptr(self.Wfs, ctypes.c_uint8),
        )
        sec = time.perf_counter() - t0
        n_steps = (len(starts) + batch_chunks - 1) // batch_chunks
        return {"sec": sec, "tok_s": (N - 1) / max(sec, 1e-9), "n_steps": n_steps, "T": n_threads}

    def eval_stream(
        self,
        e_ids: np.ndarray,
        e_rst: np.ndarray | None,
        e_bytes: int,
        aux: dict,
        attn_win: int = 2048,
        h2_win: int = 128,
        h3_win: int = 2048,
        h3_scale: int = 64,
        h3_smooth_q8: int = 256,
        bench_standalone: bool = True,
    ) -> dict[str, Any]:
        self.sync_eval()
        e_ids = np.ascontiguousarray(e_ids, dtype=np.uint16)
        rst_a = np.zeros(len(e_ids), dtype=np.uint8) if e_rst is None else np.ascontiguousarray(e_rst, dtype=np.uint8)
        N = len(e_ids)
        # C kernel writes predictions for ids[p+1] at index p; offset by 1 to match eval_btree_bpb.
        lo = np.zeros((N, self.MD), dtype=np.int32)
        pr = np.zeros(N, dtype=np.uint16)
        lo_s = lo[1:]
        pr_s = pr[1:]
        ns = np.zeros(4, dtype=np.uint64)
        view = self._make_view(aux.get("tok_c64"), attn_win, h2_win, h3_win, h3_scale, h3_smooth_q8)
        tot_ns = self.lib.v34_eval_stream_c(
            N, _ptr(e_ids, ctypes.c_uint16), _ptr(rst_a, ctypes.c_uint8),
            ctypes.byref(view), 1,
            _ptr(lo_s, ctypes.c_int32), _ptr(pr_s, ctypes.c_uint16), _ptr(ns, ctypes.c_uint64),
        )
        ev = eval_btree_bpb(lo, e_ids, rst_a, e_bytes, self.tree)
        vi = ev["valid_idx"]
        nt = max(1, len(vi))
        ev["t1"] = 100.0 * float((pr[vi] == e_ids[vi]).mean())
        ev["us_rnn"] = float(ns[0]) / (1000.0 * nt)
        ev["us_attn"] = float(ns[1]) / (1000.0 * nt)
        ev["us_tree"] = float(ns[2]) / (1000.0 * nt)
        ev["us_tot"] = float(tot_ns) / (1000.0 * nt)
        ev["lo"] = lo
        ev["pr"] = pr
        if bench_standalone:
            pr2 = np.zeros(N, dtype=np.uint16)
            pr2_s = pr2[1:]
            el = self.lib.v34_bench_greedy_c(
                N, _ptr(e_ids, ctypes.c_uint16), _ptr(rst_a, ctypes.c_uint8),
                ctypes.byref(view), _ptr(pr2_s, ctypes.c_uint16),
            )
            assert np.array_equal(pr[1:], pr2[1:]), "v34 standalone bench pred mismatch!"
            ev["us_sa"] = float(el) / (1000.0 * nt)
        else:
            ev["us_sa"] = ev["us_tot"]
        return ev

    def generate_batch(
        self,
        prompts: list[np.ndarray],
        aux: dict,
        sig_lut: np.ndarray,
        log_sig_lut: np.ndarray,
        exp_lut_q16: np.ndarray,
        gen_len: int = 80,
        top_k: int = 1,
        beam_w: int = 16,
        no_repeat_ngram: int = 0,
        attn_win: int = 2048,
        h2_win: int = 128,
        h3_win: int = 2048,
        h3_scale: int = 64,
        h3_smooth_q8: int = 256,
        seed: int = 3400,
        gen_head_mask: int = -1,
    ) -> tuple[np.ndarray, float]:
        self.sync_eval()
        offs = [0]
        flat = []
        for p in prompts:
            arr = np.asarray(p, dtype=np.uint16).ravel()
            flat.append(arr)
            offs.append(offs[-1] + len(arr))
        p_ids = np.ascontiguousarray(np.concatenate(flat), dtype=np.uint16)
        p_off = np.ascontiguousarray(offs, dtype=np.int32)
        out = np.empty((len(prompts), gen_len), dtype=np.uint16)
        view = self._make_view(
            aux.get("tok_c64"), attn_win, h2_win, h3_win, h3_scale, h3_smooth_q8,
            head_mask_override=(gen_head_mask if gen_head_mask >= 0 else None),
        )
        el = self.lib.v34_generate_batch_c(
            len(prompts), _ptr(p_ids, ctypes.c_uint16), _ptr(p_off, ctypes.c_int32),
            int(gen_len), int(top_k), int(beam_w), int(no_repeat_ngram),
            ctypes.byref(view),
            _ptr(sig_lut, ctypes.c_uint16), _ptr(log_sig_lut, ctypes.c_int16),
            _ptr(exp_lut_q16, ctypes.c_uint16),
            int(seed), _ptr(out, ctypes.c_uint16),
        )
        us_tok = float(el) / (1000.0 * max(1, len(prompts) * gen_len))
        return out, us_tok

    def to_payload(self) -> dict[str, np.ndarray]:
        self.sync_eval()
        cfg = np.array(
            [self.V, self.L, self.H, self.fine_layers, self.coarse_cut,
             self.head_mask, self.in_rsh, self.rsh_c, self.rsh_f, self.fine_l0,
             self.w_bits, self.head_bits, self.use_shift, self.spatial_bp,
             self.use_resid, self.wc_per_layer],
            dtype=np.int32,
        )
        out: dict[str, np.ndarray] = {
            "cfg": cfg,
            "node_p1_q8": self.node_p1_q8.copy(),
            "bz_8": self.bz_8.astype(np.int16),
            "bh_8": self.bh_8.astype(np.int16),
            "gm_8": self.gm_8.copy(),
            "bc_8": self.bc_8.astype(np.int16),
            "bf_8": self.bf_8[: max(1, self.n_fine)].astype(np.int16),
            "wh_8": self.wh_8.astype(np.int16),
        }
        if self.w_bits <= 4:
            out["E_4"] = self.E_4.copy()
            out["Es"] = self.Es.copy()
            out["Wz_4"] = self.Wz_4.copy()
            out["Wzs"] = self.Wzs.copy()
            out["Wh_4"] = self.Wh_4.copy()
            out["Whs"] = self.Whs.copy()
        else:
            out["E_8"] = self.E_8.copy()
            out["Wz_8"] = self.Wz_8.copy()
            out["Wh_8"] = self.Wh_8.copy()
        if self.head_bits <= 4:
            out["Wc_4"] = self.Wc_4.copy()
            out["Wcs"] = self.Wcs.copy()
            out["Wf_4"] = self.Wf_4[: max(1, self.n_fine)].copy()
            out["Wfs"] = self.Wfs[: max(1, self.n_fine)].copy()
        else:
            out["Wc_8"] = self.Wc_8.copy()
            out["Wf_8"] = self.Wf_8[: max(1, self.n_fine)].copy()
        return out

    @classmethod
    def from_payload(cls, lib: ctypes.CDLL, tree: dict, d: dict[str, np.ndarray]) -> "V34HybridModel":
        vals = [int(x) for x in d["cfg"].tolist()]
        V, L, H, F, cc, hm, ir, rc, rf = vals[:9]
        fl0 = vals[9] if len(vals) >= 10 else (L - F)
        wb = vals[10] if len(vals) >= 11 else 8
        hb = vals[11] if len(vals) >= 12 else 8
        ush = vals[12] if len(vals) >= 13 else 0
        sbp = vals[13] if len(vals) >= 14 else 0
        ures = vals[14] if len(vals) >= 15 else 0
        wcpl = vals[15] if len(vals) >= 16 else 0
        m = cls(
            lib, tree, V=V, H=H, n_layers=L, fine_layers=F, fine_l0=fl0, coarse_cut=cc,
            head_mask=hm, in_rsh=ir, rsh_c=rc, rsh_f=rf, eval_only=True,
            w_bits=wb, head_bits=hb, use_shift=ush, spatial_bp=sbp,
            use_resid=ures, wc_per_layer=wcpl,
        )
        m.node_p1_q8[:] = d["node_p1_q8"]
        if wb <= 4:
            m.E_4[:] = d["E_4"]
            m.Es[:] = d["Es"]
            m.Wz_4[:] = d["Wz_4"]
            m.Wzs[:] = d["Wzs"]
            m.Wh_4[:] = d["Wh_4"]
            m.Whs[:] = d["Whs"]
        else:
            m.E_8[:] = d["E_8"]
            m.Wz_8[:] = d["Wz_8"]
            m.Wh_8[:] = d["Wh_8"]
        m.bz_8[:] = d["bz_8"].astype(np.int32)
        m.bh_8[:] = d["bh_8"].astype(np.int32)
        m.gm_8[:] = d["gm_8"]
        if hb <= 4:
            m.Wc_4[:] = d["Wc_4"]
            m.Wcs[:] = d["Wcs"]
            m.Wf_4[:] = d["Wf_4"]
            m.Wfs[:] = d["Wfs"]
        else:
            m.Wc_8[:] = d["Wc_8"]
            m.Wf_8[:] = d["Wf_8"]
        m.bc_8[:] = d["bc_8"].astype(np.int32)
        m.bf_8[:] = d["bf_8"].astype(np.int32)
        m.wh_8[:] = d["wh_8"].astype(np.int32)
        return m

    def save_int8(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **self.to_payload())

    def to_train_state(self, meta_json: str = "") -> dict[str, np.ndarray]:
        """Serialize full Q6 master weights + L1-Adam m/v state for exact multi-stage resume."""
        assert self.E_q6 is not None, "Cannot save training state from eval_only model!"
        cfg = np.array(
            [self.V, self.L, self.H, self.fine_layers, self.coarse_cut,
             self.head_mask, self.in_rsh, self.rsh_c, self.rsh_f, self.fine_l0,
             self.w_bits, self.head_bits, self.use_shift, self.spatial_bp,
             self.use_resid, self.wc_per_layer],
            dtype=np.int32,
        )
        out: dict[str, np.ndarray] = {
            "cfg": cfg,
            "node_p1_q8": self.node_p1_q8.copy(),
            "E_q6": self.E_q6.copy(),
            "Wz_q6": self.Wz_q6.copy(),
            "Wh_q6": self.Wh_q6.copy(),
            "bz_q6": self.bz_q6.copy(),
            "bh_q6": self.bh_q6.copy(),
            "gm_q6": self.gm_q6.copy(),
            "Wc_q6": self.Wc_q6.copy(),
            "bc_q6": self.bc_q6.copy(),
            "Wf_q6": self.Wf_q6.copy(),
            "bf_q6": self.bf_q6.copy(),
            "wh_q6": self.wh_q6.copy(),
            "meta_utf8": np.frombuffer(meta_json.encode("utf-8"), dtype=np.uint8).copy(),
        }
        for k, arr in self._opt.items():
            out[f"opt_{k}"] = arr.copy()
        return out

    def load_train_state(self, d: dict[str, np.ndarray], reset_opt: bool = False) -> str:
        """Restore full Q6 master weights + L1-Adam m/v state into a matching trainable model."""
        assert self.E_q6 is not None, "Cannot load training state into eval_only model!"
        expected = [
            self.V, self.L, self.H, self.fine_layers, self.coarse_cut,
            self.head_mask, self.in_rsh, self.rsh_c, self.rsh_f, self.fine_l0,
            self.w_bits, self.head_bits, self.use_shift, self.spatial_bp,
            self.use_resid, self.wc_per_layer,
        ]
        got = [int(x) for x in d["cfg"].tolist()]
        assert got == expected, f"Train checkpoint cfg mismatch: got {got}, expected {expected}"
        self.node_p1_q8[:] = d["node_p1_q8"]
        for name in ("E_q6", "Wz_q6", "Wh_q6", "bz_q6", "bh_q6", "gm_q6", "Wc_q6", "bc_q6", "Wf_q6", "bf_q6", "wh_q6"):
            dst = getattr(self, name)
            src = d[name]
            assert dst.shape == src.shape, f"Shape mismatch for {name}: {src.shape} vs {dst.shape}"
            dst[:] = src
        for k, dst in self._opt.items():
            if reset_opt:
                dst.fill(0)
            else:
                src = d[f"opt_{k}"]
                assert dst.shape == src.shape, f"Shape mismatch for opt_{k}: {src.shape} vs {dst.shape}"
                dst[:] = src
        self._backbone_frozen = False
        self.sync_eval(sync_backbone=True, sync_head=True)
        if "meta_utf8" in d and len(d["meta_utf8"]) > 0:
            return bytes(d["meta_utf8"].tolist()).decode("utf-8", errors="replace")
        return ""

    def save_train_state(self, path: Path, meta_json: str = "") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **self.to_train_state(meta_json=meta_json))

    def load_train_state_file(self, path: Path, reset_opt: bool = False) -> str:
        with np.load(path, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        return self.load_train_state(d, reset_opt=reset_opt)

    def _unpack_to_q6(
        self, pk: np.ndarray, sc: np.ndarray, shape: tuple[int, ...],
        bits: int = 4, per_layer: int = 0, n_ly: int = 1,
    ) -> np.ndarray:
        cols = int(shape[-1])
        n_rows = int(np.prod(shape[:-1]))
        tmp = np.empty(shape, dtype=np.int8)
        if per_layer:
            self.lib.v34_unpack_rows_per_layer_c(
                _ptr(pk, ctypes.c_uint8), _ptr(sc, ctypes.c_uint8),
                n_rows, int(n_ly), int(cols // n_ly), int(bits), _ptr(tmp, ctypes.c_int8),
            )
        elif bits == 2:
            self.lib.v34_unpack_rows_t5_c(
                _ptr(pk, ctypes.c_uint8), _ptr(sc, ctypes.c_uint8),
                n_rows, cols, _ptr(tmp, ctypes.c_int8),
            )
        else:
            self.lib.v34_unpack_rows_i4_c(
                _ptr(pk, ctypes.c_uint8), _ptr(sc, ctypes.c_uint8),
                n_rows, cols, _ptr(tmp, ctypes.c_int8),
            )
        return np.ascontiguousarray(tmp.astype(np.int16) * np.int16(64))

    def enable_online_learn(self) -> None:
        """Lazily restore Q6 master weights & L1-Adam state from int8/int4/t5 mirrors for live /learn."""
        if self.E_q6 is not None:
            return
        if self.w_bits <= 4:
            self.E_q6 = self._unpack_to_q6(self.E_4, self.Es, (self.V, self.H), bits=4)
            self.Wz_q6 = self._unpack_to_q6(self.Wz_4, self.Wzs, (self.L, self.H, self.H), bits=self.w_bits)
            self.Wh_q6 = self._unpack_to_q6(self.Wh_4, self.Whs, (self.L, self.H, self.H), bits=self.w_bits)
        else:
            self.E_q6 = np.ascontiguousarray(self.E_8.astype(np.int16) * np.int16(64))
            self.Wz_q6 = np.ascontiguousarray(self.Wz_8.astype(np.int16) * np.int16(64))
            self.Wh_q6 = np.ascontiguousarray(self.Wh_8.astype(np.int16) * np.int16(64))
        self.bz_q6 = np.ascontiguousarray(self.bz_8.astype(np.int32) * np.int32(64))
        self.bh_q6 = np.ascontiguousarray(self.bh_8.astype(np.int32) * np.int32(64))
        self.gm_q6 = np.ascontiguousarray(self.gm_8.astype(np.int16) * np.int16(64))
        if self.head_bits <= 4:
            self.Wc_q6 = self._unpack_to_q6(
                self.Wc_4, self.Wcs, (self.n_coarse, self.D_c),
                bits=self.head_bits, per_layer=self.wc_per_layer, n_ly=self.L,
            )
            self.Wf_q6 = self._unpack_to_q6(
                self.Wf_4, self.Wfs, (max(1, self.n_fine), self.D_f),
                bits=self.head_bits, per_layer=self.wc_per_layer, n_ly=self.fine_layers,
            )
        else:
            self.Wc_q6 = np.ascontiguousarray(self.Wc_8.astype(np.int16) * np.int16(64))
            self.Wf_q6 = np.ascontiguousarray(self.Wf_8.astype(np.int16) * np.int16(64))
        self.bc_q6 = np.ascontiguousarray(self.bc_8.astype(np.int32) * np.int32(64))
        self.bf_q6 = np.ascontiguousarray(self.bf_8.astype(np.int32) * np.int32(64))
        self.wh_q6 = np.ascontiguousarray(self.wh_8.astype(np.int32) * np.int32(64))
        self._opt = {}
        for name, ref in (
            ("E", self.E_q6), ("Wz", self.Wz_q6), ("Wh", self.Wh_q6),
            ("bz", self.bz_q6), ("bh", self.bh_q6), ("gm", self.gm_q6),
            ("Wc", self.Wc_q6), ("bc", self.bc_q6), ("Wf", self.Wf_q6),
            ("bf", self.bf_q6), ("wh", self.wh_q6),
        ):
            self._opt[f"m{name}"] = np.zeros(ref.shape, dtype=np.int32)
            self._opt[f"v{name}"] = np.zeros(ref.shape, dtype=np.int32)
        self.eval_only = False
        self._backbone_frozen = True

    def online_learn(
        self,
        ids: np.ndarray,
        aux: dict,
        sig_lut: np.ndarray,
        passes: int = 3,
        step_tree: int = 256,
        step_head: int = 32,
        chunk_len: int = 128,
        attn_win: int = 1024,
        h2_win: int = 128,
        h3_win: int = 1024,
        h3_scale: int = 64,
        seed: int = 700,
    ) -> float:
        """Frozen-backbone online integer update on SemFreq tree head (+ H0-H3 gates). Returns ms."""
        self.enable_online_learn()
        arr = np.ascontiguousarray(ids, dtype=np.uint16)
        if len(arr) < 2:
            return 0.0
        rst = np.zeros(len(arr), dtype=np.uint8)
        cl = max(2, min(int(chunk_len), len(arr) - 1))
        t0 = time.perf_counter()
        for r in range(max(1, int(passes))):
            self.train_epoch(
                arr, rst, aux, sig_lut, ep=0,
                chunk_len=cl, overlap=0, batch_chunks=1, n_threads=1,
                use_rtrl=0, step_cell=0, step_emb=0,
                step_tree=int(step_tree), step_head=int(step_head), wd_sh=0,
                decay=False, attn_win=attn_win, h2_win=h2_win, h3_win=h3_win,
                h3_scale=h3_scale, seed=int(seed) + r, shuffle=False,
            )
        return (time.perf_counter() - t0) * 1000.0

    def gate_summary(self) -> str:
        if self.head_mask == 0:
            return "noH"
        names = ("H0u", "H0b", "H1", "H2", "H3")
        parts = []
        for h, nm in enumerate(names):
            c = int(np.rint(self.wh_8[h, : min(8, self.MD)].mean()))
            f = int(np.rint(self.wh_8[h, 8 : min(16, self.MD)].mean())) if self.MD > 8 else c
            parts.append(f"{nm}={c}/{f}")
        return " ".join(parts)


# -------------------------------------------------------------------------
# 3. Verification, Tuning, WT2 Benchmark & Optional FineWeb Gate
# -------------------------------------------------------------------------

def run_verify() -> None:
    lib = load_v34_kernel()
    simd_id = int(lib.v34_simd_mode_c())
    simd_name = SIMD_NAMES.get(simd_id, str(simd_id))
    sig = build_sigmoid_lut_q16()
    lsig = build_log_sig_lut_q9()
    elut = build_exp_lut_q16()
    print("=" * 86)
    print(f"[v34 Hybrid] MODE: verify | simd={simd_name} | max_threads={lib.v34_omp_max_threads_c()}")
    print("=" * 86)

    # Synthetic tiny vocab for fast exact checks
    rng = np.random.default_rng(7)
    V = 256
    ids = rng.integers(0, V, size=4096, dtype=np.uint16)
    # Inject strong 3-token repeating motif so RTRL beats 0-BPTT cleanly
    for i in range(0, len(ids) - 10, 12):
        a = int(rng.integers(10, 60))
        ids[i] = a
        ids[i + 1 : i + 5] = rng.integers(60, 120, size=4)
        ids[i + 5] = a + 100
    rst = np.zeros(len(ids), dtype=np.uint8)
    rst[1024] = 1
    rst[2048] = 1
    counts = np.bincount(ids, minlength=V).astype(np.float64) + 1.0
    emb = rng.normal(0, 1, size=(V, 32)).astype(np.float32)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
    tree = build_binary_tree(emb, counts, "sem_freq", max_depth=16)
    c64 = rng.integers(0, 2**63, size=V, dtype=np.uint64)
    aux = {"tok_c64": c64}

    # [1/10] SIMD vs V34_FORCE_SCALAR bit-exact parity (int8, int4 & t5, n=1..513 incl. -128 + H sweep)
    lib_sc = load_v34_kernel(Path("/tmp/libtsetlin_v34_scalar.so"), extra_flags=("-DV34_FORCE_SCALAR",))
    assert int(lib_sc.v34_simd_mode_c()) == 0
    a_full = rng.integers(-128, 128, size=513, dtype=np.int8)
    b_full = rng.integers(-128, 128, size=513, dtype=np.int8)
    a_ext = np.full(513, -128, dtype=np.int8)
    b_ext = np.full(513, -128, dtype=np.int8)
    wq_full = rng.integers(-8128, 8129, size=513, dtype=np.int16)
    p4_buf = np.empty(v34_row_bytes_i4(513), dtype=np.uint8)
    t5_buf = np.empty(v34_row_bytes_t5(513), dtype=np.uint8)
    sc_buf = np.empty(1, dtype=np.uint8)
    for n in range(1, 514):
        for aa, bb in ((a_full, b_full), (a_ext, b_ext), (a_ext, b_full)):
            d_simd = int(lib.v34_dot_i8_c(_ptr(aa, ctypes.c_int8), _ptr(bb, ctypes.c_int8), n))
            d_scal = int(lib_sc.v34_dot_i8_c(_ptr(aa, ctypes.c_int8), _ptr(bb, ctypes.c_int8), n))
            assert d_simd == d_scal, f"dot_i8 mismatch at n={n}: simd={d_simd} scalar={d_scal}"
        lib.v34_pack_rows_i4_c(_ptr(wq_full, ctypes.c_int16), 1, n, _ptr(p4_buf, ctypes.c_uint8), _ptr(sc_buf, ctypes.c_uint8))
        lib.v34_pack_rows_t5_c(_ptr(wq_full, ctypes.c_int16), 1, n, _ptr(t5_buf, ctypes.c_uint8), _ptr(sc_buf, ctypes.c_uint8))
        for xx in (b_full, b_ext):
            d4_simd = int(lib.v34_dot_i4_i8_c(_ptr(p4_buf, ctypes.c_uint8), _ptr(xx, ctypes.c_int8), n))
            d4_scal = int(lib_sc.v34_dot_i4_i8_c(_ptr(p4_buf, ctypes.c_uint8), _ptr(xx, ctypes.c_int8), n))
            assert d4_simd == d4_scal, f"dot_i4 mismatch at n={n}: simd={d4_simd} scalar={d4_scal}"
            d2_simd = int(lib.v34_dot_t5_i8_c(_ptr(t5_buf, ctypes.c_uint8), _ptr(xx, ctypes.c_int8), n))
            d2_scal = int(lib_sc.v34_dot_t5_i8_c(_ptr(t5_buf, ctypes.c_uint8), _ptr(xx, ctypes.c_int8), n))
            assert d2_simd == d2_scal, f"dot_t5 mismatch at n={n}: simd={d2_simd} scalar={d2_scal}"
    for H in (16, 48, 64, 80, 128, 176, 224, 256, 384, 512):
        ms1 = V34HybridModel(lib, tree, V=V, H=H, n_layers=1, fine_layers=1, head_mask=15, seed=3)
        ms2 = V34HybridModel(lib_sc, tree, V=V, H=H, n_layers=1, fine_layers=1, head_mask=15, seed=3)
        ms1.train_epoch(ids[:256], rst[:256], aux, sig, chunk_len=32, overlap=8, batch_chunks=4, n_threads=2, seed=9)
        ms2.train_epoch(ids[:256], rst[:256], aux, sig, chunk_len=32, overlap=8, batch_chunks=4, n_threads=2, seed=9)
        es1 = ms1.eval_stream(ids[:128], rst[:128], 512, aux, bench_standalone=False)
        es2 = ms2.eval_stream(ids[:128], rst[:128], 512, aux, bench_standalone=False)
        diff = int(np.max(np.abs(es1["lo"] - es2["lo"])))
        assert diff == 0, f"SIMD vs scalar mismatch H={H}: {diff}"
    print(f"  [1/10] SIMD ({simd_name}) vs scalar (int8, int4 & t5, n=1..513 incl. -128 + H=16..512): max_abs_diff = 0 [PASS]")

    # [2/10] T=1 vs T=2 vs T=4 bit-exact determinism (both head_mask=0 and 15)
    for hm in (0, 15):
        m1 = V34HybridModel(lib, tree, V=V, H=64, n_layers=3, fine_layers=2, head_mask=hm, seed=11)
        m2 = V34HybridModel(lib, tree, V=V, H=64, n_layers=3, fine_layers=2, head_mask=hm, seed=11)
        m4 = V34HybridModel(lib, tree, V=V, H=64, n_layers=3, fine_layers=2, head_mask=hm, seed=11)
        m1.train_epoch(ids, rst, aux, sig, chunk_len=64, overlap=32, batch_chunks=8, n_threads=1, seed=99)
        m2.train_epoch(ids, rst, aux, sig, chunk_len=64, overlap=32, batch_chunks=8, n_threads=2, seed=99)
        m4.train_epoch(ids, rst, aux, sig, chunk_len=64, overlap=32, batch_chunks=8, n_threads=4, seed=99)
        e1 = m1.eval_stream(ids[:1024], rst[:1024], 4096, aux, bench_standalone=True)
        e2 = m2.eval_stream(ids[:1024], rst[:1024], 4096, aux, bench_standalone=False)
        e4 = m4.eval_stream(ids[:1024], rst[:1024], 4096, aux, bench_standalone=False)
        d12 = int(np.max(np.abs(e1["lo"] - e2["lo"])))
        d14 = int(np.max(np.abs(e1["lo"] - e4["lo"])))
        assert d12 == 0 and d14 == 0, f"Thread mismatch hm={hm}: d12={d12}, d14={d14}"
        assert np.array_equal(e1["pr"], e2["pr"]) and np.array_equal(e1["pr"], e4["pr"])
    print("  [2/10] OpenMP bit-exact determinism (T=1 vs T=2 vs T=4, hm=0 & 15): max_abs_diff = 0 [PASS]")

    # [3/10] Loss decrease & RTRL > 0-BPTT on delayed-copy motif (no induction heads)
    m_r = V34HybridModel(lib, tree, V=V, H=64, n_layers=2, fine_layers=1, head_mask=0, seed=21)
    m_z = V34HybridModel(lib, tree, V=V, H=64, n_layers=2, fine_layers=1, head_mask=0, seed=21)
    b0 = m_r.eval_stream(ids[:2048], rst[:2048], 8192, aux, bench_standalone=False)["bpb_nat64"]
    for ep in range(6):
        m_r.train_epoch(ids, rst, aux, sig, ep=0, chunk_len=64, overlap=16, batch_chunks=4, n_threads=2, use_rtrl=1, step_cell=96, step_emb=96, step_tree=96, seed=200 + ep)
        m_z.train_epoch(ids, rst, aux, sig, ep=0, chunk_len=64, overlap=16, batch_chunks=4, n_threads=2, use_rtrl=0, step_cell=96, step_emb=96, step_tree=96, seed=200 + ep)
    br = m_r.eval_stream(ids[:2048], rst[:2048], 8192, aux, bench_standalone=False)["bpb_nat64"]
    bz = m_z.eval_stream(ids[:2048], rst[:2048], 8192, aux, bench_standalone=False)["bpb_nat64"]
    assert br < b0 - 0.1 and bz < b0 - 0.05, f"Loss failed to drop: init={b0:.4f} rtrl={br:.4f} 0bptt={bz:.4f}"
    print(f"  [3/10] Delayed-motif learning: init={b0:.4f} -> RTRL={br:.4f} vs 0-BPTT={bz:.4f} [PASS]")

    # [4/10] generate_batch(top_k=1) == eval_stream greedy on causal prefixes (hm=0 & 15)
    for hm in (0, 15):
        m = m1 if hm == 15 else m_r
        ev = m.eval_stream(ids[:600], None, 2400, aux, bench_standalone=True)
        for plen in (1, 17, 128, 300):
            out, _ = m.generate_batch([ids[:plen]], aux, sig, lsig, elut, gen_len=1, top_k=1, no_repeat_ngram=0)
            assert int(out[0, 0]) == int(ev["pr"][plen]), f"Gen mismatch hm={hm} plen={plen}: {out[0,0]} vs {ev['pr'][plen]}"
    print("  [4/10] generate_batch(top_k=1) == eval_stream greedy (hm=0 & 15): 0 diff [PASS]")

    # [5/10] Beam Top-4 + nr4 & ancestral smoke test
    out_t4, us_t4 = m1.generate_batch([ids[:64], ids[64:140]], aux, sig, lsig, elut, gen_len=24, top_k=4, beam_w=16, no_repeat_ngram=4, seed=42)
    out_an, _ = m1.generate_batch([ids[:64]], aux, sig, lsig, elut, gen_len=24, top_k=0, seed=42)
    assert out_t4.shape == (2, 24) and out_an.shape == (1, 24)
    print(f"  [5/10] Beam-16 top4_nr4 ({us_t4:.1f} us/tok) & ancestral smoke test: [PASS]")

    # [6/10] to_payload / from_payload round-trip exact parity
    pay = m1.to_payload()
    m_rt = V34HybridModel.from_payload(lib, tree, pay)
    ea = m1.eval_stream(ids[:512], rst[:512], 2048, aux, bench_standalone=False)
    eb = m_rt.eval_stream(ids[:512], rst[:512], 2048, aux, bench_standalone=False)
    assert np.array_equal(ea["lo"], eb["lo"]) and np.array_equal(ea["pr"], eb["pr"])
    print("  [6/10] int8 payload save/load round-trip: max_abs_diff = 0 [PASS]")

    # [7/10] Frozen-backbone online_learn: 0 backbone drift, SemFreq tree updates & BPB drops
    bb_snap = {k: getattr(m_rt, k).copy() for k in ("E_8", "Wz_8", "Wh_8", "bz_8", "bh_8", "gm_8")}
    wc_before = m_rt.Wc_8.copy()
    snip = np.ascontiguousarray(ids[2500:2628], dtype=np.uint16)
    ol_b0 = m_rt.eval_stream(snip, None, 512, aux, bench_standalone=False)["bpb_nat64"]
    ol_ms = m_rt.online_learn(snip, aux, sig, passes=6, step_tree=256, step_head=32)
    ol_b1 = m_rt.eval_stream(snip, None, 512, aux, bench_standalone=False)["bpb_nat64"]
    for k, ref in bb_snap.items():
        assert np.array_equal(getattr(m_rt, k), ref), f"online_learn mutated frozen backbone tensor {k}!"
    assert not np.array_equal(m_rt.Wc_8, wc_before), "online_learn failed to update SemFreq head!"
    assert ol_b1 < ol_b0, f"online_learn did not reduce BPB: {ol_b0:.4f} -> {ol_b1:.4f}"
    print(f"  [7/10] Frozen-backbone online_learn (128 tok x6 in {ol_ms:.1f} ms): backbone_diff=0, BPB {ol_b0:.4f}->{ol_b1:.4f} [PASS]")

    # [8/10] v34+ upgrades: packed int4 (w4/h4), L=5, shift=1, spatial_bp=1, T=1/4 determinism, SIMD=scalar, round-trip, gen_head_mask=8
    m4a = V34HybridModel(lib, tree, V=V, H=80, n_layers=5, fine_layers=1, head_mask=15, w_bits=4, head_bits=4, use_shift=1, spatial_bp=1, seed=31)
    m4b = V34HybridModel(lib, tree, V=V, H=80, n_layers=5, fine_layers=1, head_mask=15, w_bits=4, head_bits=4, use_shift=1, spatial_bp=1, seed=31)
    m4s = V34HybridModel(lib_sc, tree, V=V, H=80, n_layers=5, fine_layers=1, head_mask=15, w_bits=4, head_bits=4, use_shift=1, spatial_bp=1, seed=31)
    assert m4a.E_8 is None and m4a.Wc_8 is None, "int4 model should hold 0 B unpacked eval mirrors!"
    b4_0 = m4a.eval_stream(ids[:1024], rst[:1024], 4096, aux, bench_standalone=False)["bpb_nat64"]
    for ep in range(3):
        m4a.train_epoch(ids, rst, aux, sig, ep=0, chunk_len=64, overlap=16, batch_chunks=8, n_threads=1, step_cell=96, step_emb=128, step_tree=128, seed=400 + ep)
        m4b.train_epoch(ids, rst, aux, sig, ep=0, chunk_len=64, overlap=16, batch_chunks=8, n_threads=4, step_cell=96, step_emb=128, step_tree=128, seed=400 + ep)
        m4s.train_epoch(ids, rst, aux, sig, ep=0, chunk_len=64, overlap=16, batch_chunks=8, n_threads=2, step_cell=96, step_emb=128, step_tree=128, seed=400 + ep)
    e4a = m4a.eval_stream(ids[:1024], rst[:1024], 4096, aux, bench_standalone=True)
    e4b = m4b.eval_stream(ids[:1024], rst[:1024], 4096, aux, bench_standalone=False)
    e4s = m4s.eval_stream(ids[:1024], rst[:1024], 4096, aux, bench_standalone=False)
    assert np.array_equal(e4a["lo"], e4b["lo"]) and np.array_equal(e4a["pr"], e4b["pr"]), "v34 int4 T=1 vs T=4 mismatch!"
    assert np.array_equal(e4a["lo"], e4s["lo"]) and np.array_equal(e4a["pr"], e4s["pr"]), "v34 int4 SIMD vs scalar mismatch!"
    assert e4a["bpb_nat64"] < b4_0 - 0.1, f"v34 int4 failed to learn: {b4_0:.4f} -> {e4a['bpb_nat64']:.4f}"
    m4_rt = V34HybridModel.from_payload(lib, tree, m4a.to_payload())
    e4_rt = m4_rt.eval_stream(ids[:512], rst[:512], 2048, aux, bench_standalone=True)
    e4_ref = m4a.eval_stream(ids[:512], rst[:512], 2048, aux, bench_standalone=False)
    assert np.array_equal(e4_rt["lo"], e4_ref["lo"]) and np.array_equal(e4_rt["pr"], e4_ref["pr"]), "v34 int4 round-trip mismatch!"
    g4_h3, _ = m4_rt.generate_batch([ids[:64]], aux, sig, lsig, elut, gen_len=16, top_k=1, gen_head_mask=8)
    assert g4_h3.shape == (1, 16)
    e4_snap = m4_rt.E_4.copy()
    m4_rt.online_learn(snip, aux, sig, passes=3, step_tree=256, step_head=32)
    assert np.array_equal(m4_rt.E_4, e4_snap), "v34 int4 online_learn mutated frozen E_4!"
    print(f"  [8/10] v34+ (w4/h4, L=5, H=80, shift=1, sbp=1): BPB {b4_0:.4f}->{e4a['bpb_nat64']:.4f}, T=1/4=scalar=RT=0 diff [PASS]")

    # [9/10] v34++ upgrades: ternary t5 (w2h2 & w2h4), use_resid=1, wc_per_layer=1, T=1/4=scalar=RT, 0-drift online_learn
    for wb, hb, H_t in ((2, 2, 96), (2, 4, 80)):
        m2a = V34HybridModel(lib, tree, V=V, H=H_t, n_layers=4, fine_layers=1, head_mask=15, w_bits=wb, head_bits=hb, use_shift=1, spatial_bp=1, use_resid=1, wc_per_layer=1, seed=41)
        m2b = V34HybridModel(lib, tree, V=V, H=H_t, n_layers=4, fine_layers=1, head_mask=15, w_bits=wb, head_bits=hb, use_shift=1, spatial_bp=1, use_resid=1, wc_per_layer=1, seed=41)
        m2s = V34HybridModel(lib_sc, tree, V=V, H=H_t, n_layers=4, fine_layers=1, head_mask=15, w_bits=wb, head_bits=hb, use_shift=1, spatial_bp=1, use_resid=1, wc_per_layer=1, seed=41)
        assert m2a.E_8 is None and m2a.Wc_8 is None and m2a.Wcs.shape == (m2a.n_coarse, 4)
        b2_0 = m2a.eval_stream(ids[:1024], rst[:1024], 4096, aux, bench_standalone=False)["bpb_nat64"]
        for ep in range(3):
            m2a.train_epoch(ids, rst, aux, sig, ep=0, chunk_len=64, overlap=16, batch_chunks=8, n_threads=1, step_cell=96, step_emb=128, step_tree=128, seed=500 + ep)
            m2b.train_epoch(ids, rst, aux, sig, ep=0, chunk_len=64, overlap=16, batch_chunks=8, n_threads=4, step_cell=96, step_emb=128, step_tree=128, seed=500 + ep)
            m2s.train_epoch(ids, rst, aux, sig, ep=0, chunk_len=64, overlap=16, batch_chunks=8, n_threads=2, step_cell=96, step_emb=128, step_tree=128, seed=500 + ep)
        e2a = m2a.eval_stream(ids[:1024], rst[:1024], 4096, aux, bench_standalone=True)
        e2b = m2b.eval_stream(ids[:1024], rst[:1024], 4096, aux, bench_standalone=False)
        e2s = m2s.eval_stream(ids[:1024], rst[:1024], 4096, aux, bench_standalone=False)
        assert np.array_equal(e2a["lo"], e2b["lo"]) and np.array_equal(e2a["pr"], e2b["pr"]), f"v34++ w{wb}h{hb} T=1/4 mismatch!"
        assert np.array_equal(e2a["lo"], e2s["lo"]) and np.array_equal(e2a["pr"], e2s["pr"]), f"v34++ w{wb}h{hb} SIMD/scalar mismatch!"
        assert e2a["bpb_nat64"] < b2_0 - 0.1, f"v34++ w{wb}h{hb} failed to learn: {b2_0:.4f} -> {e2a['bpb_nat64']:.4f}"
        m2_rt = V34HybridModel.from_payload(lib, tree, m2a.to_payload())
        e2_rt = m2_rt.eval_stream(ids[:512], rst[:512], 2048, aux, bench_standalone=True)
        e2_ref = m2a.eval_stream(ids[:512], rst[:512], 2048, aux, bench_standalone=False)
        assert np.array_equal(e2_rt["lo"], e2_ref["lo"]) and np.array_equal(e2_rt["pr"], e2_ref["pr"]), f"v34++ w{wb}h{hb} round-trip mismatch!"
        wz_snap = m2_rt.Wz_4.copy()
        m2_rt.online_learn(snip, aux, sig, passes=3, step_tree=256, step_head=32)
        assert np.array_equal(m2_rt.Wz_4, wz_snap), f"v34++ w{wb}h{hb} online_learn mutated frozen Wz_4!"
    # Also verify bit-exact full-state save/resume training parity + i4_cap_q6=14280 (sc > 145) on w4h4 fl3 + res + pl
    mr1 = V34HybridModel(lib, tree, V=V, H=80, n_layers=4, fine_layers=1, fine_l0=3, head_mask=15, w_bits=4, head_bits=4, use_shift=1, spatial_bp=1, use_resid=1, wc_per_layer=1, i4_cap_q6=V34_W_CAP_I4_Q6, seed=51)
    # Pre-seed one Wz and one Wc row above 8128 (Q6=11200 -> sc=200) to confirm cap=14280 preserves sc > 145 cleanly
    mr1.Wz_q6[0, 0] = np.where(mr1.Wz_q6[0, 0] >= 0, 11200, -11200).astype(np.int16)
    mr1.Wc_q6[0, :80] = np.where(mr1.Wc_q6[0, :80] >= 0, 11200, -11200).astype(np.int16)
    mr1.sync_eval()
    mr1.train_epoch(ids, rst, aux, sig, ep=0, chunk_len=64, overlap=16, batch_chunks=8, n_threads=2, step_cell=96, step_emb=128, step_tree=128, seed=601)
    assert int(mr1.Wzs[0, 0]) > 145 and int(mr1.Wcs[0, 0]) > 145, f"cap=14280 failed to unlock sc>145: Wzs={mr1.Wzs[0,0]}, Wcs={mr1.Wcs[0,0]}"
    assert int(mr1.Es.max()) <= 145, f"E_4 scale should stay <=145, got {int(mr1.Es.max())}"
    ts_state = mr1.to_train_state(meta_json='{"step":1}')
    mr2 = V34HybridModel(lib, tree, V=V, H=80, n_layers=4, fine_layers=1, fine_l0=3, head_mask=15, w_bits=4, head_bits=4, use_shift=1, spatial_bp=1, use_resid=1, wc_per_layer=1, i4_cap_q6=V34_W_CAP_I4_Q6, seed=999)
    mrs = V34HybridModel(lib_sc, tree, V=V, H=80, n_layers=4, fine_layers=1, fine_l0=3, head_mask=15, w_bits=4, head_bits=4, use_shift=1, spatial_bp=1, use_resid=1, wc_per_layer=1, i4_cap_q6=V34_W_CAP_I4_Q6, seed=999)
    assert mr2.load_train_state(ts_state, reset_opt=False) == '{"step":1}'
    assert mrs.load_train_state(ts_state, reset_opt=False) == '{"step":1}'
    mr1.train_epoch(ids, rst, aux, sig, ep=0, chunk_len=64, overlap=16, batch_chunks=8, n_threads=2, step_cell=48, step_emb=64, step_tree=64, seed=602)
    mr2.train_epoch(ids, rst, aux, sig, ep=0, chunk_len=64, overlap=16, batch_chunks=8, n_threads=2, step_cell=48, step_emb=64, step_tree=64, seed=602)
    mrs.train_epoch(ids, rst, aux, sig, ep=0, chunk_len=64, overlap=16, batch_chunks=8, n_threads=1, step_cell=48, step_emb=64, step_tree=64, seed=602)
    er1 = mr1.eval_stream(ids[:512], rst[:512], 2048, aux, bench_standalone=False)
    er2 = mr2.eval_stream(ids[:512], rst[:512], 2048, aux, bench_standalone=False)
    ers = mrs.eval_stream(ids[:512], rst[:512], 2048, aux, bench_standalone=False)
    assert np.array_equal(er1["lo"], er2["lo"]) and np.array_equal(er1["pr"], er2["pr"]), "v34++ train-state resume mismatch!"
    assert np.array_equal(er1["lo"], ers["lo"]) and np.array_equal(er1["pr"], ers["pr"]), "v34++ cap=14280 SIMD/scalar mismatch!"
    print(f"  [9/10] v34++ (w2h2, w2h4, w4h4 fl3+res+pl, cap=14280 sc={int(mr1.Wzs[0,0])}/{int(mr1.Wcs[0,0])} & resume): BPB {b2_0:.4f}->{e2a['bpb_nat64']:.4f}, T=1/4=scalar=RT=resume=0 diff [PASS]")

    # [10/10] V=8192 footprint & single-core standalone greedy decode latency probe
    d = prepare_wt2(train_toks=200_000)
    tr_w = build_binary_tree(d["emb"], d["counts"], "sem_freq", max_depth=22)
    aux_w = {"tok_c64": d["tok_c64"]}
    s_ids = np.ascontiguousarray(d["va_ids"][:2048], dtype=np.uint16)
    s_rst = np.ascontiguousarray(d["va_rst"][:2048], dtype=np.uint8)
    print("  [10/10] V=8192 Static Footprint & 1-Core Standalone Greedy Decode (2,048 toks):")
    for L, H, F, hm, wb, hb, ures, wcpl in (
        (2, 256, 1, 15, 8, 8, 0, 0),
        (4, 256, 1, 15, 8, 8, 0, 0),
        (4, 256, 2, 15, 8, 8, 0, 0),
        (4, 384, 2, 15, 8, 8, 0, 0),
        (4, 512, 2, 0, 8, 8, 0, 0),
        (4, 512, 2, 15, 8, 8, 0, 0),
        (5, 160, 1, 15, 4, 4, 1, 1),
        (4, 224, 1, 15, 2, 4, 1, 1),
        (4, 288, 1, 15, 2, 2, 1, 1),
    ):
        mw = V34HybridModel(lib, tr_w, V=d["V"], H=H, n_layers=L, fine_layers=F, head_mask=hm, eval_only=True, w_bits=wb, head_bits=hb, use_resid=ures, wc_per_layer=wcpl)
        # Warm 1 pass then time
        mw.eval_stream(s_ids[:256], s_rst[:256], 1024, aux_w, bench_standalone=True)
        ev = mw.eval_stream(s_ids, s_rst, 8192, aux_w, bench_standalone=True)
        print(
            f"    L={L} H={H:3d} F={F} w{wb}h{hb} r{ures}pl{wcpl} {head_mask_label(hm):4s} | {mw.footprint_mb():5.2f} MiB | "
            f"1c greedy={ev['us_sa']:6.1f} us/tok (rnn={ev['us_rnn']:5.1f} + attn={ev['us_attn']:4.1f} + tree={ev['us_tree']:4.1f})",
            flush=True,
        )
    print("  [ALL PASS] v34 hybrid kernel & driver verified!")


def run_tune(threads: int) -> None:
    lib = load_v34_kernel()
    sig = build_sigmoid_lut_q16()
    d = prepare_wt2(train_toks=120_000)
    tree = build_binary_tree(d["emb"], d["counts"], "sem_freq", max_depth=22)
    aux = {"tok_c64": d["tok_c64"]}
    print("\n" + "=" * 92)
    print("[v34 Hybrid] MODE: tune | 120k WT2 (1e) shift & step-size sanity sweep (L=2, H=256, F=1)")
    print("=" * 92)
    for tag, kw in (
        ("rnd_s128_192_c128_b4",  dict(hm=0,  sc=128, se=192, st=192, cl=128, bc=4, svd=False, rd=0)),
        ("rnd_s192_256_c64_b4",   dict(hm=0,  sc=192, se=256, st=256, cl=64,  bc=4, svd=False, rd=0)),
        ("svd_s128_192_c128_b4",  dict(hm=0,  sc=128, se=192, st=192, cl=128, bc=4, svd=True,  rd=0)),
        ("svd_s192_256_c64_b4",   dict(hm=0,  sc=192, se=256, st=256, cl=64,  bc=4, svd=True,  rd=0)),
        ("svd_s256_384_c64_b4",   dict(hm=0,  sc=256, se=384, st=384, cl=64,  bc=4, svd=True,  rd=0)),
        ("svd_s192_256_c64_b4_0", dict(hm=0,  sc=192, se=256, st=256, cl=64,  bc=4, svd=True,  rd=0, rtrl=0)),
        ("svd_s192_256_c64_b4_H", dict(hm=15, sc=192, se=256, st=256, cl=64,  bc=4, svd=True,  rd=0)),
        ("svd_s192_256_c64_b4_r", dict(hm=15, sc=192, se=256, st=256, cl=64,  bc=4, svd=True,  rd=-1)),
    ):
        di, dc, df = default_shifts(256, 512, 256)
        rd = kw["rd"]
        m = V34HybridModel(lib, tree, V=d["V"], H=256, n_layers=2, fine_layers=1, head_mask=kw["hm"],
                           in_rsh=di, rsh_c=dc + rd, rsh_f=df + rd,
                           init_emb=(d["emb"] if kw["svd"] else None), seed=3401)
        st = m.train_epoch(
            d["tr_ids"], d["tr_rst"], aux, sig, ep=0, chunk_len=kw["cl"], overlap=64 if kw["hm"] else 16,
            batch_chunks=kw["bc"], n_threads=threads, use_rtrl=kw.get("rtrl", 1),
            step_cell=kw["sc"], step_emb=kw["se"], step_tree=kw["st"], step_head=64,
        )
        ev = m.eval_stream(d["va_ids"], d["va_rst"], d["va_bytes"], aux, bench_standalone=False)
        print(
            f"  {tag:22s} | Val={ev['bpb_cal']:.4f} (nat64={ev['bpb_nat64']:.4f}, tau={ev['best_tau']:.0f}, "
            f"d07={ev['bpb_d07']:.4f}+d8p={ev['bpb_d8p']:.4f}) | T1={ev['t1']:5.2f}% | "
            f"{st['sec']:5.1f}s ({st['tok_s']/1e3:5.1f}k tok/s) | {m.gate_summary()}",
            flush=True,
        )


def run_bench_wt2(args) -> None:
    lib = load_v34_kernel()
    sig = build_sigmoid_lut_q16()
    d = prepare_wt2(train_toks=args.train_toks)
    # Build SemFreq tree matching v33.2/v33.3 exactly
    tree = build_binary_tree(d["emb"], d["counts"], "sem_freq", max_depth=22)
    aux = {"tok_c64": d["tok_c64"]}

    print("\n" + "=" * 100)
    print(
        f"[v34 Hybrid] MODE: bench_wt2 | train={args.train_toks:,} toks | ep={args.epochs} | "
        f"L={args.layers} H={args.hidden} F={args.fine_layers} fl0={args.fine_l0} "
        f"w{args.w_bits}h{args.head_bits} sh={int(args.use_shift)} sbp={int(args.spatial_bp)} "
        f"res={int(args.use_resid)} pl={int(args.wc_per_layer)} "
        f"hm={args.head_mask} rtrl={args.use_rtrl} svd={int(args.svd_emb)} | "
        f"chunk={args.chunk_len} ov={args.overlap} bc={args.batch_chunks} | T={args.threads}"
    )
    print("=" * 100)
    print("  Locked WT2 Val-100KB Baselines:")
    print("    400k (2e): v30 2L-Joint=2.0012 (143.1 us) | v33.2 2t W256=1.9679 (12.7 us) | v33.2 3t W2048/128=1.9102 (5.05 MiB, 21.6 us)")
    print("    2.0M (2e): v33.2 2t W256=1.8393 (12.4 us) | v33.2 2t W2048/128=1.7964 (4.98 MiB, 16.1 us)")
    print("    2.7M (2e): v33.2 3t W2048/128=1.7897 (5.08 MiB, 21.6 us, T1=21.45%)")

    di, dc, df = default_shifts(args.hidden, args.layers * args.hidden, args.fine_layers * args.hidden)
    m = V34HybridModel(
        lib, tree, V=d["V"], H=args.hidden, n_layers=args.layers, fine_layers=args.fine_layers,
        fine_l0=args.fine_l0, head_mask=args.head_mask,
        in_rsh=args.in_rsh if args.in_rsh > 0 else di,
        rsh_c=args.rsh_c if args.rsh_c > 0 else dc,
        rsh_f=args.rsh_f if args.rsh_f > 0 else df,
        init_emb=(d["emb"] if args.svd_emb else None),
        seed=args.seed,
        w_bits=args.w_bits,
        head_bits=args.head_bits,
        use_shift=int(args.use_shift),
        spatial_bp=int(args.spatial_bp),
        use_resid=int(args.use_resid),
        wc_per_layer=int(args.wc_per_layer),
    )
    print(
        f"  Model: {m.footprint_mb():.2f} MiB ({m.footprint_bytes():,} B, {m.param_count()/1e3:.1f}k params) | "
        f"shifts=({m.in_rsh},{m.rsh_c},{m.rsh_f}) | n_coarse={m.n_coarse} (D={m.D_c}) | n_fine={m.n_fine} (D={m.D_f}, l0={m.fine_l0})",
        flush=True,
    )
    if args.init_ckpt and Path(args.init_ckpt).exists():
        z = np.load(args.init_ckpt)
        m_load = V34HybridModel.from_payload(lib, tree, {k: z[k] for k in z.files})
        m_load.enable_online_learn()
        m.E_q6[:] = m_load.E_q6
        m.Wz_q6[:] = m_load.Wz_q6
        m.Wh_q6[:] = m_load.Wh_q6
        m.bz_q6[:] = m_load.bz_q6
        m.bh_q6[:] = m_load.bh_q6
        m.gm_q6[:] = m_load.gm_q6
        m.Wc_q6[:] = m_load.Wc_q6
        m.bc_q6[:] = m_load.bc_q6
        m.Wf_q6[:] = m_load.Wf_q6
        m.bf_q6[:] = m_load.bf_q6
        m.wh_q6[:] = m_load.wh_q6
        m.sync_eval()
        print(f"  [Resumed weights from {args.init_ckpt}]", flush=True)

    tr_s = d["tr_ids"]
    tr_r = d["tr_rst"]
    if args.slice_end > 0 or args.slice_start > 0:
        s0 = max(0, args.slice_start)
        s1 = len(tr_s) if args.slice_end <= 0 else min(len(tr_s), args.slice_end)
        tr_s = np.ascontiguousarray(tr_s[s0:s1])
        tr_r = np.ascontiguousarray(tr_r[s0:s1])
        print(f"  [Token slice [{s0:,}:{s1:,}] = {len(tr_s):,} toks]", flush=True)

    tot_s = 0.0
    for ep in range(args.epochs):
        st = m.train_epoch(
            tr_s, tr_r, aux, sig, ep=ep + args.ep_offset,
            chunk_len=args.chunk_len, overlap=args.overlap, batch_chunks=args.batch_chunks,
            n_threads=args.threads, use_rtrl=args.use_rtrl,
            step_cell=args.step_cell, step_emb=args.step_emb, step_tree=args.step_tree,
            step_head=args.step_head, wd_sh=args.wd_sh,
            attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win,
            seed=args.seed + (ep + args.ep_offset) * 313,
        )
        tot_s += st["sec"]
        ev = m.eval_stream(
            d["va_ids"], d["va_rst"], d["va_bytes"], aux,
            attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win,
            bench_standalone=(ep == args.epochs - 1),
        )
        print(
            f"  ep {ep+1+args.ep_offset}/{args.epochs+args.ep_offset} ({st['sec']:5.1f}s, {st['tok_s']/1e3:5.1f}k tok/s) | "
            f"Val-100K={ev['bpb_cal']:.4f} (nat64={ev['bpb_nat64']:.4f}, tau={ev['best_tau']:.0f}, "
            f"d07={ev['bpb_d07']:.4f}+d8p={ev['bpb_d8p']:.4f}) | T1={ev['t1']:5.2f}% | "
            f"1c={ev['us_sa']:5.1f} us/tok ({ev['us_rnn']:.1f}+{ev['us_attn']:.1f}+{ev['us_tree']:.1f}) | {m.gate_summary()}",
            flush=True,
        )
    if args.save_ckpt:
        m.save_int8(Path(args.save_ckpt))
        print(f"  [Saved ckpt] {args.save_ckpt} ({Path(args.save_ckpt).stat().st_size/1024/1024:.2f} MiB)", flush=True)
    # Also evaluate strict W=256 and pure-noH ablation on final checkpoint if head_mask=15
    if args.head_mask != 0 and args.ablate_eval:
        ev256 = m.eval_stream(d["va_ids"], d["va_rst"], d["va_bytes"], aux, attn_win=256, h2_win=256, h3_win=0, bench_standalone=True)
        print(
            f"  [Abl W=256 noH3] Val-100K={ev256['bpb_cal']:.4f} (d07={ev256['bpb_d07']:.4f}+d8p={ev256['bpb_d8p']:.4f}) | "
            f"T1={ev256['t1']:5.2f}% | 1c={ev256['us_sa']:5.1f} us/tok",
            flush=True,
        )
        saved_hm = m.head_mask
        m.head_mask = 0
        ev0 = m.eval_stream(d["va_ids"], d["va_rst"], d["va_bytes"], aux, bench_standalone=True)
        m.head_mask = saved_hm
        print(
            f"  [Abl backbone-only] Val-100K={ev0['bpb_cal']:.4f} (d07={ev0['bpb_d07']:.4f}+d8p={ev0['bpb_d8p']:.4f}) | "
            f"T1={ev0['t1']:5.2f}% | 1c={ev0['us_sa']:5.1f} us/tok",
            flush=True,
        )


def run_gate_fw(args) -> None:
    """OpenMP FineWeb-Edu 50m -> 250m (<=16 MB) gate reusing cached v28_data/ shards."""
    v28_dir = ROOT / "v28_scaling"
    if str(v28_dir) not in sys.path:
        sys.path.insert(0, str(v28_dir))
    from v33_3_fineweb_gate import load_or_build_v333_env

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = load_or_build_v333_env(data_dir)
    tree, aux = env["tree"], env["aux"]
    V = len(env["vocab"])
    sig = build_sigmoid_lut_q16()
    lib = load_v34_kernel()
    scales = [s.strip() for s in args.scales.split(",") if s.strip()]
    tag = args.tag or f"tsetlin_v34_hyb_L{args.layers}H{args.hidden}F{args.fine_layers}_w{args.w_bits}h{args.head_bits}_hm{args.head_mask}"

    print("=" * 100)
    print(f"[v34 Hybrid] MODE: gate_fw | tag={tag} | scales={scales} | T={args.threads}")
    print("=" * 100)

    for sc in scales:
        jpath = out_dir / f"res_{tag}_{sc}_16mb.json"
        if jpath.exists() and (not args.force):
            print(f"  [Skip existing] {jpath}")
            continue
        shard = data_dir / f"train_{sc}.u16"
        assert shard.exists(), f"Missing {shard}"
        tr_ids = np.fromfile(shard, dtype=np.uint16)
        n_ep = 2 if sc == "50m" else 1
        di, dc, df = default_shifts(args.hidden, args.layers * args.hidden, args.fine_layers * args.hidden)
        m = V34HybridModel(
            lib, tree, V=V, H=args.hidden, n_layers=args.layers, fine_layers=args.fine_layers,
            fine_l0=args.fine_l0, head_mask=args.head_mask,
            in_rsh=args.in_rsh if args.in_rsh > 0 else di,
            rsh_c=args.rsh_c if args.rsh_c > 0 else dc,
            rsh_f=args.rsh_f if args.rsh_f > 0 else df,
            init_emb=(env.get("emb") if args.svd_emb else None),
            seed=args.seed,
            w_bits=args.w_bits,
            head_bits=args.head_bits,
            use_shift=int(args.use_shift),
            spatial_bp=int(args.spatial_bp),
        )
        assert m.footprint_mb() <= 16.0, f"Exceeded 16.0 MiB: {m.footprint_mb():.2f}"
        print(f"\n  >>> [{tag} | {sc} | {m.footprint_mb():.2f}/16.00 MiB | N={len(tr_ids):,} toks | ep={n_ep}]", flush=True)
        tr_s = 0.0
        for ep in range(n_ep):
            st = m.train_epoch(
                tr_ids, None, aux, sig, ep=ep,
                chunk_len=args.chunk_len, overlap=args.overlap, batch_chunks=args.batch_chunks,
                n_threads=args.threads, use_rtrl=args.use_rtrl,
                step_cell=args.step_cell, step_emb=args.step_emb, step_tree=args.step_tree,
                step_head=args.step_head, wd_sh=args.wd_sh,
                attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win,
                seed=args.seed + ep * 313,
            )
            tr_s += st["sec"]
            ev1 = m.eval_stream(env["val_100k"], None, env["val_100k_bytes"], aux,
                                attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win,
                                bench_standalone=False)
            print(
                f"    ep {ep+1}/{n_ep} ({st['sec']:.1f}s, {st['tok_s']/1e3:.1f}k tok/s) | "
                f"Val-100K={ev1['bpb_cal']:.4f} (d07={ev1['bpb_d07']:.4f}+d8p={ev1['bpb_d8p']:.4f}) | T1={ev1['t1']:.2f}%",
                flush=True,
            )
        ev1 = m.eval_stream(env["val_100k"], None, env["val_100k_bytes"], aux,
                            attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win,
                            bench_standalone=True)
        ev5 = m.eval_stream(env["val_500k"], None, env["val_500k_bytes"], aux,
                            attn_win=args.attn_win, h2_win=args.h2_win, h3_win=args.h3_win,
                            bench_standalone=False)
        print(
            f"  [{tag} {sc} | {m.footprint_mb():.2f}/16 MB] Val-100KB={ev1['bpb_cal']:.4f} (T1={ev1['t1']:.2f}%) | "
            f"Val-500KB={ev5['bpb_cal']:.4f} (T1={ev5['t1']:.2f}%) | {ev1['us_sa']:.1f} us/tok | tr={tr_s:.1f}s",
            flush=True,
        )
        rec = {
            "budget_mb": 16, "model": tag, "scale": sc, "train_toks": int(len(tr_ids)),
            "footprint_mb": round(m.footprint_mb(), 3),
            "val_100k_bpb": round(ev1["bpb_cal"], 4), "val_100k_t1": round(ev1["t1"], 2),
            "val_500k_bpb": round(ev5["bpb_cal"], 4), "val_500k_t1": round(ev5["t1"], 2),
            "decode_us_tok": round(ev1["us_sa"], 2), "train_sec": round(tr_s, 1),
        }
        jpath.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        m.save_int8(out_dir / "v34_hybrid_ckpts" / f"{tag}_{sc}_16mb_int8.npz")


def main() -> None:
    ap = argparse.ArgumentParser(description="v34 Pure-Integer minGRU -> SemFreq Binary Tree Hybrid")
    ap.add_argument("--mode", choices=["verify", "tune", "bench_wt2", "gate_fw"], default="verify")
    ap.add_argument("--train-toks", type=int, default=400_000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--ep-offset", type=int, default=0)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--fine-layers", type=int, default=1)
    ap.add_argument("--fine-l0", type=int, default=0, help="Start layer for fine d8+ tree (0=bottom, -1=top L-F)")
    ap.add_argument("--w-bits", type=int, choices=[2, 4, 8], default=8, help="Backbone precision (2=5-trits/B ternary + int4 E, 4=int4, 8=int8)")
    ap.add_argument("--head-bits", type=int, choices=[2, 4, 8], default=8, help="SemFreq tree head precision (2=5-trits/B ternary, 4=int4, 8=int8)")
    ap.add_argument("--use-shift", action="store_true", help="Enable zero-byte 75/25 1-token channel shift on every layer")
    ap.add_argument("--spatial-bp", action="store_true", help="Enable same-timestep instantaneous cross-layer gradient (0 BPTT)")
    ap.add_argument("--use-resid", action="store_true", help="Enable zero-byte variance-preserving residual skip for layers l >= 1")
    ap.add_argument("--wc-per-layer", action="store_true", help="Use independent per-layer scales and packing on packed SemFreq head")
    ap.add_argument("--slice-start", type=int, default=0)
    ap.add_argument("--slice-end", type=int, default=0)
    ap.add_argument("--head-mask", type=int, default=15)
    ap.add_argument("--use-rtrl", type=int, default=1)
    ap.add_argument("--in-rsh", type=int, default=0)
    ap.add_argument("--rsh-c", type=int, default=0)
    ap.add_argument("--rsh-f", type=int, default=0)
    ap.add_argument("--chunk-len", type=int, default=128)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--batch-chunks", type=int, default=4)
    ap.add_argument("--step-cell", type=int, default=128)
    ap.add_argument("--step-emb", type=int, default=192)
    ap.add_argument("--step-tree", type=int, default=192)
    ap.add_argument("--step-head", type=int, default=64)
    ap.add_argument("--wd-sh", type=int, default=11)
    ap.add_argument("--attn-win", type=int, default=2048)
    ap.add_argument("--h2-win", type=int, default=128)
    ap.add_argument("--h3-win", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=3401)
    ap.add_argument("--init-ckpt", default=None)
    ap.add_argument("--save-ckpt", default=None)
    ap.add_argument("--svd-emb", action="store_true", help="Warm-start TokEmb from train-only PPMI-SVD projection")
    ap.add_argument("--ablate-eval", action="store_true")
    ap.add_argument("--data-dir", default="v28_scaling/v28_data")
    ap.add_argument("--out-dir", default="v28_scaling/v28_results")
    ap.add_argument("--scales", default="50m,250m")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.mode == "verify":
        run_verify()
    elif args.mode == "tune":
        run_tune(args.threads)
    elif args.mode == "bench_wt2":
        run_bench_wt2(args)
    else:
        run_gate_fw(args)


if __name__ == "__main__":
    main()
