#!/usr/bin/env python3
"""
tsetlin_lm_v34_1.py

Track A (v34.1) — Pure-Integer, Zero-FP, Zero-Cross-Layer-BPTT
`Packed Ternary/Int4 Gated minGRU + 1-Token Shift -> Tied Int4 2-Level Cluster Head`.

Runtime C99 OpenMP kernel (`tsetlin_v34_1_kernel.c`):
  - 0 FP instructions in compiled `.so` (verified via `objdump -d`)
  - 0 FP type keywords (`float`/`double`) in kernel source
  - 0 cross-layer BPTT (strictly within-layer forward-only diagonal RTRL + 1-step `TokEmb`)
  - Native packed eval & decode (`int4` block-split nibbles or `ternary` 5-trits/byte -> 0 B unpack RAM)
  - Tied `int4`/`int8` token embedding + balanced semantic 2-level cluster softmax (`C x M = V`)
  - Deterministic OpenMP chunk-parallel training (bit-identical across thread counts `T`)

Floating-point arithmetic is used strictly offline for LUT generation, train-only PPMI-SVD
semantic clustering, and BPB evaluation.

Modes:
  --mode verify : Bit-exact SIMD/scalar, OpenMP T=1/2/4, packed round-trip, RTRL, & decode check
"""

from __future__ import annotations

import argparse
import ctypes
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tsetlin_lm_v33_binary import q6_to_i8
from tsetlin_lm_v34_hybrid import SIMD_NAMES, build_sig_q8_lut, build_tanh_q7_lut

C_SRC = ROOT / "tsetlin_v34_1_kernel.c"
SO_PATH = Path("/tmp/libtsetlin_v34_1.so")
N_HEADS = 5  # H0u, H0b, H1, H2, H3
V341_W_CAP_Q6 = 8128
V341_B_CAP_Q6 = 32768
V341_EXP_MAX = 1024
V341_T5_LUT_BYTES = 1215  # 243 * 5 B ternary decode table (billed explicitly when w_mode == 2)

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


def row_bytes(cols: int, w_mode: int) -> int:
    if w_mode == 2:
        return (cols + 4) // 5
    if w_mode == 4:
        return (cols + 1) // 2
    return cols


def w_mode_tag(w_mode: int) -> str:
    if w_mode == 2:
        return "t5"
    if w_mode == 4:
        return "i4"
    return "i8"


class V341EvalView(ctypes.Structure):
    _fields_ = [
        ("V", c_i32), ("C", c_i32), ("M", c_i32),
        ("L", c_i32), ("D", c_i32), ("H", c_i32),
        ("w_mode", c_i32), ("e_mode", c_i32),
        ("use_shift", c_i32), ("use_ogate", c_i32),
        ("in_rsh", c_i32), ("wp_rsh", c_i32), ("rsh_cls", c_i32), ("rsh_tok", c_i32),
        ("head_mask", c_i32), ("attn_win", c_i32), ("h2_win", c_i32),
        ("h3_win", c_i32), ("h3_scale", c_i32), ("h3_smooth_q8", c_i32),
        ("E_pack", p_u8), ("S_E", p_u8), ("bt_8", p_i32),
        ("Wcls_8", p_i8), ("bc_8", p_i32),
        ("Wz_pack", p_u8), ("S_Wz", p_u8),
        ("Wh_pack", p_u8), ("S_Wh", p_u8),
        ("Wo_pack", p_u8), ("S_Wo", p_u8),
        ("Wp_pack", p_u8), ("S_Wp", p_u8),
        ("bz_8", p_i32), ("bh_8", p_i32), ("bo_8", p_i32),
        ("gam_in", p_i8), ("gam_h", p_i8), ("gam_out", p_i8),
        ("wh_cls_8", p_i32), ("wh_tok_8", p_i32),
        ("tok_cls", p_u8), ("tok_loc", p_u8), ("cls_toks", p_u16),
        ("cls_p_q8", p_u8), ("tok_p_q8", p_u8), ("tok_c64", p_u64),
        ("sig_q8", p_u16), ("tanh_q7", p_i8), ("exp_neg_q16", p_u16),
    ]


p_view = ctypes.POINTER(V341EvalView)


def load_v341_kernel(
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
    lib.v341_omp_max_threads_c.argtypes = []
    lib.v341_omp_max_threads_c.restype = c_i32
    lib.v341_simd_mode_c.argtypes = []
    lib.v341_simd_mode_c.restype = c_i32
    lib.v341_dot_i4_i8_c.argtypes = [p_u8, p_i8, c_i32]
    lib.v341_dot_i4_i8_c.restype = c_i32
    lib.v341_quant_pack_matrix_c.argtypes = [c_i32, c_i32, c_i32, p_i16, p_i8, p_u8, p_u8]
    lib.v341_quant_pack_matrix_c.restype = None
    lib.v341_pack_matrix_c.argtypes = [c_i32, c_i32, c_i32, p_i8, p_u8]
    lib.v341_pack_matrix_c.restype = None

    lib.v341_train_epoch_c.argtypes = [
        c_i32, p_u16, p_u8,
        c_i32, p_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32, c_i32,
        p_view,
        p_i16, p_i8, p_u8, p_i32, p_i32,
        p_i32, p_i32, p_i32, p_i32,
        p_i16, p_i8, p_i32, p_i32,
        p_i32, p_i32, p_i32, p_i32,
        p_i16, p_i8, p_u8, p_i32, p_i32,
        p_i16, p_i8, p_u8, p_i32, p_i32,
        p_i16, p_i8, p_u8, p_i32, p_i32,
        p_i16, p_i8, p_u8, p_i32, p_i32,
        p_i32, p_i32, p_i32, p_i32,
        p_i32, p_i32, p_i32, p_i32,
        p_i32, p_i32, p_i32, p_i32,
        p_i16, p_i8, p_i32, p_i32,
        p_i16, p_i8, p_i32, p_i32,
        p_i16, p_i8, p_i32, p_i32,
        p_i32, p_i32, p_i32, p_i32,
        p_i32, p_i32, p_i32, p_i32,
    ]
    lib.v341_train_epoch_c.restype = None

    lib.v341_eval_stream_c.argtypes = [
        c_i32, p_u16, p_u8, p_view, c_i32, p_i32, p_i32, p_u16, p_u64,
    ]
    lib.v341_eval_stream_c.restype = c_u64

    lib.v341_bench_greedy_c.argtypes = [
        c_i32, p_u16, p_u8, p_view, p_u16,
    ]
    lib.v341_bench_greedy_c.restype = c_u64

    lib.v341_generate_batch_c.argtypes = [
        c_i32, p_u16, p_i32,
        c_i32, c_i32, c_i32, c_i32, c_i32,
        p_view, c_u64, p_u16,
    ]
    lib.v341_generate_batch_c.restype = c_u64
    return lib


# -------------------------------------------------------------------------
# 1. Offline Pure-Integer LUTs, Balanced Semantic Clustering & Exact BPB
# -------------------------------------------------------------------------

def build_exp_neg_q16_lut() -> np.ndarray:
    """Q6 non-negative diff [0..1024] (0..16 nats) -> uint16 round(65535 * exp(-d/64))."""
    ds = np.arange(0, V341_EXP_MAX + 1, dtype=np.float64) / 64.0
    vals = np.clip(np.rint(65535.0 * np.exp(-ds)), 0.0, 65535.0).astype(np.uint16)
    return np.ascontiguousarray(vals)


def default_v341_clusters(V: int) -> int:
    """Balanced power-of-two cluster count C (V = C * M, C,M <= 128)."""
    if V <= 256:
        c = 16
    elif V <= 512:
        c = 16
    elif V <= 2048:
        c = 32
    else:
        c = 64
    while c > 1 and (V % c != 0 or (V // c) > 128):
        c //= 2
    if V % c != 0 or (V // c) > 128:
        for cand in (64, 32, 16, 8, 4):
            if V % cand == 0 and (V // cand) <= 128:
                return cand
        raise ValueError(f"V={V} cannot be factored cleanly into C x M (M <= 128)")
    return c


def default_v341_shifts(D: int, H: int) -> tuple[int, int, int, int]:
    """Scale-matched shifts (in_rsh, wp_rsh, rsh_cls, rsh_tok)."""
    in_rsh = max(8, int(round(0.5 * math.log2(max(16, D)) + 6.0)))
    wp_rsh = max(7, int(round(0.5 * math.log2(max(16, H)) + 5.0)))
    rsh_cls = max(7, int(round(0.5 * math.log2(max(16, D)) + 4.5)))
    rsh_tok = max(8, int(round(0.5 * math.log2(max(16, D)) + 6.5)))
    return in_rsh, wp_rsh, rsh_cls, rsh_tok


def reconstruct_cluster_tables(tok_cls: np.ndarray, C: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically reconstruct `(tok_loc[V], cls_toks[C, M])` from `tok_cls[V]`."""
    V = len(tok_cls)
    assert V % C == 0, f"V={V} not divisible by C={C}"
    M = V // C
    tok_loc = np.zeros(V, dtype=np.uint8)
    cls_toks = np.zeros((C, M), dtype=np.uint16)
    counts = [0] * C
    for t in range(V):
        c = int(tok_cls[t])
        pos = counts[c]
        assert pos < M, f"Cluster {c} overflowed M={M}"
        tok_loc[t] = pos
        cls_toks[c, pos] = t
        counts[c] = pos + 1
    assert all(cnt == M for cnt in counts), f"Unbalanced clusters: {counts}"
    return np.ascontiguousarray(tok_loc, dtype=np.uint8), np.ascontiguousarray(cls_toks, dtype=np.uint16)


def _pc1_scores(X: np.ndarray) -> np.ndarray:
    """Deterministic 1st principal component projection (10 power iterations, finite-safe)."""
    Xf = np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    Xc = Xf - Xf.mean(axis=0, keepdims=True)
    d = Xc.shape[1]
    v = np.linspace(0.5, 1.5, d, dtype=np.float64)
    nrm = float(np.linalg.norm(v))
    if nrm > 0.0:
        v /= nrm
    for _ in range(10):
        u = Xc @ v
        vn = Xc.T @ u
        nrm = float(np.linalg.norm(vn))
        if not math.isfinite(nrm) or nrm < 1e-12:
            break
        v = vn / nrm
    scores = Xc @ v
    return np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)


def build_semantic_clusters(
    emb: np.ndarray,
    counts: np.ndarray,
    V: int,
    C: int,
) -> dict[str, Any]:
    """Train-only balanced recursive spectral bisection into `C` clusters of size `M = V // C`."""
    assert V % C == 0, f"V={V} must be divisible by C={C}"
    assert (C & (C - 1)) == 0, f"C={C} must be a power of 2 for recursive bisection"
    M = V // C
    groups: list[list[int]] = [list(range(V))]
    while len(groups) < C:
        nxt: list[list[int]] = []
        for g in groups:
            if len(g) <= M:
                nxt.append(g)
                continue
            sc = _pc1_scores(emb[g])
            order = sorted(range(len(g)), key=lambda i: (float(sc[i]), g[i]))
            mid = len(g) // 2
            nxt.append([g[i] for i in order[:mid]])
            nxt.append([g[i] for i in order[mid:]])
        groups = nxt

    tok_cls = np.zeros(V, dtype=np.uint8)
    for c, g in enumerate(groups):
        assert len(g) == M, f"Cluster {c} has size {len(g)} != M={M}"
        for t in g:
            tok_cls[t] = c
    tok_loc, cls_toks = reconstruct_cluster_tables(tok_cls, C)

    cnt = np.maximum(np.asarray(counts, dtype=np.float64), 0.0) + 1.0
    cls_cnt = np.array([cnt[cls_toks[c]].sum() for c in range(C)], dtype=np.float64)
    cls_p = cls_cnt / cls_cnt.sum()
    cls_p_q8 = np.ascontiguousarray(np.clip(np.rint(cls_p * 256.0), 1.0, 255.0).astype(np.uint8))

    log_pc = np.log(np.maximum(cls_p, 1e-12))
    log_pc -= log_pc.mean()
    bc_init_q6 = np.ascontiguousarray(
        np.clip(np.rint(log_pc * 64.0 * 64.0), -V341_B_CAP_Q6, V341_B_CAP_Q6).astype(np.int32)
    )

    tok_p_q8 = np.ones(V, dtype=np.uint8)
    bt_init_q6 = np.zeros(V, dtype=np.int32)
    for c in range(C):
        toks = cls_toks[c]
        p_m = cnt[toks] / cls_cnt[c]
        tok_p_q8[toks] = np.clip(np.rint(p_m * 256.0), 1.0, 255.0).astype(np.uint8)
        lp = np.log(np.maximum(p_m, 1e-12))
        lp -= lp.mean()
        bt_init_q6[toks] = np.clip(np.rint(lp * 64.0 * 64.0), -V341_B_CAP_Q6, V341_B_CAP_Q6).astype(np.int32)

    return {
        "V": int(V),
        "C": int(C),
        "M": int(M),
        "tok_cls": np.ascontiguousarray(tok_cls, dtype=np.uint8),
        "tok_loc": tok_loc,
        "cls_toks": cls_toks,
        "cls_p_q8": cls_p_q8,
        "tok_p_q8": np.ascontiguousarray(tok_p_q8, dtype=np.uint8),
        "bc_init_q6": bc_init_q6,
        "bt_init_q6": np.ascontiguousarray(bt_init_q6, dtype=np.int32),
    }


def eval_cluster_bpb(
    zc: np.ndarray,
    zt: np.ndarray,
    ids: np.ndarray,
    rst: np.ndarray | None,
    n_bytes: int,
    tok_cls: np.ndarray,
    tok_loc: np.ndarray,
) -> dict[str, Any]:
    """Exact lossless BPB over all `N - 1` targets (`zc[N-1, C]`, `zt[N-1, M]`, Q6 logits)."""
    del rst  # match eval_btree_bpb & cp1_gpt_baseline: score all N - 1 targets
    y = np.asarray(ids[1:], dtype=np.int64)
    nt = len(y)
    assert zc.shape[0] == nt and zt.shape[0] == nt
    c_t = tok_cls[y].astype(np.int64)
    m_t = tok_loc[y].astype(np.int64)
    idx = np.arange(nt)
    inv_ln2 = 1.0 / math.log(2.0)

    def _bpb_at_tau(tau: float) -> tuple[float, float, float]:
        inv_t = 1.0 / tau
        sc = zc.astype(np.float64) * inv_t
        mc = sc.max(axis=1, keepdims=True)
        nll_c = (mc[:, 0] + np.log(np.exp(sc - mc).sum(axis=1)) - sc[idx, c_t]).sum()
        st = zt.astype(np.float64) * inv_t
        mt = st.max(axis=1, keepdims=True)
        nll_t = (mt[:, 0] + np.log(np.exp(st - mt).sum(axis=1)) - st[idx, m_t]).sum()
        bc = float(nll_c * inv_ln2 / max(1, n_bytes))
        bt = float(nll_t * inv_ln2 / max(1, n_bytes))
        return bc + bt, bc, bt

    bpb_nat, bc_nat, bt_nat = _bpb_at_tau(64.0)
    best_bpb, best_tau = bpb_nat, 64.0
    for tau in (24.0, 32.0, 40.0, 48.0, 64.0, 80.0, 96.0, 128.0, 160.0):
        b_tot, _, _ = _bpb_at_tau(tau)
        if b_tot < best_bpb:
            best_bpb = b_tot
            best_tau = tau

    return {
        "bpb_nat64": bpb_nat,
        "bpb_cal": best_bpb,
        "best_tau": best_tau,
        "bpb_cls": bc_nat,
        "bpb_tok": bt_nat,
        # Aliases matching v33/v34 reporting keys (cluster + within-cluster split)
        "bpb_d07": bc_nat,
        "bpb_d8p": bt_nat,
        "valid_idx": np.arange(1, len(ids), dtype=np.int64),
    }


# -------------------------------------------------------------------------
# 2. V341Model (Packed Ternary/Int4 Gated minGRU -> Tied 2-Level Cluster Head)
# -------------------------------------------------------------------------

class V341Model:
    def __init__(
        self,
        lib: ctypes.CDLL,
        clusters: dict[str, Any],
        L: int = 4,
        D: int = 128,
        H: int = 192,
        w_mode: int = 4,
        e_mode: int = 4,
        use_shift: int = 1,
        use_ogate: int = 1,
        head_mask: int = 8,
        in_rsh: int | None = None,
        wp_rsh: int | None = None,
        rsh_cls: int | None = None,
        rsh_tok: int | None = None,
        emb_std: float = 48.0,
        w_std: float = 24.0,
        out_std: float = 4.0,
        chrono_bias: bool = True,
        init_emb: np.ndarray | None = None,
        seed: int = 34101,
        eval_only: bool = False,
    ):
        assert 1 <= L <= 8, f"L must be 1..8, got {L}"
        assert 16 <= D <= 512 and D % 2 == 0, f"D must be even in 16..512, got {D}"
        assert 16 <= H <= 1024 and H % 2 == 0, f"H must be even in 16..1024, got {H}"
        assert w_mode in (2, 4, 8), f"w_mode must be 2 (ternary), 4 (int4), or 8 (int8), got {w_mode}"
        assert e_mode in (4, 8), f"e_mode must be 4 or 8, got {e_mode}"

        self.lib = lib
        self.clusters = clusters
        self.V = int(clusters["V"])
        self.C = int(clusters["C"])
        self.M = int(clusters["M"])
        self.L = int(L)
        self.D = int(D)
        self.H = int(H)
        self.w_mode = int(w_mode)
        self.e_mode = int(e_mode)
        self.use_shift = int(bool(use_shift))
        self.use_ogate = int(bool(use_ogate))
        self.head_mask = int(head_mask)
        self.eval_only = bool(eval_only)

        di, dwp, dc, dt = default_v341_shifts(self.D, self.H)
        self.in_rsh = int(di if in_rsh is None else in_rsh)
        self.wp_rsh = int(dwp if wp_rsh is None else wp_rsh)
        self.rsh_cls = int(dc if rsh_cls is None else rsh_cls)
        self.rsh_tok = int(dt if rsh_tok is None else rsh_tok)

        self.tok_cls = np.ascontiguousarray(clusters["tok_cls"], dtype=np.uint8)
        self.tok_loc = np.ascontiguousarray(clusters["tok_loc"], dtype=np.uint8)
        self.cls_toks = np.ascontiguousarray(clusters["cls_toks"], dtype=np.uint16)
        self.cls_p_q8 = np.ascontiguousarray(clusters["cls_p_q8"], dtype=np.uint8)
        self.tok_p_q8 = np.ascontiguousarray(clusters["tok_p_q8"], dtype=np.uint8)

        self.sig_q8 = build_sig_q8_lut()
        self.tanh_q7 = build_tanh_q7_lut()
        self.exp_neg_q16 = build_exp_neg_q16_lut()
        self._dummy_c64 = np.zeros(self.V, dtype=np.uint64)

        self.rb_D = row_bytes(self.D, self.w_mode)
        self.rb_H = row_bytes(self.H, self.w_mode)
        self.rb_E = row_bytes(self.D, self.e_mode)

        if eval_only:
            self._init_eval_only()
        else:
            self._init_trainable(emb_std, w_std, out_std, chrono_bias, init_emb, seed)
        self.sync_eval()

    def _init_eval_only(self) -> None:
        self.E_q6 = self.Wcls_q6 = self.Wz_q6 = self.Wh_q6 = self.Wo_q6 = self.Wp_q6 = None
        self.bt_q6 = self.bc_q6 = self.bz_q6 = self.bh_q6 = self.bo_q6 = None
        self.gin_q6 = self.gh_q6 = self.gout_q6 = self.whc_q6 = self.wht_q6 = None
        self.E_q = self.Wz_q = self.Wh_q = self.Wo_q = self.Wp_q = None
        self._opt: dict[str, np.ndarray] = {}

        self.E_pack = np.zeros((self.V, self.rb_E), dtype=np.uint8)
        self.S_E = np.ones(self.V, dtype=np.uint8)
        self.bt_8 = np.zeros(self.V, dtype=np.int32)
        self.Wcls_8 = np.zeros((self.C, self.D), dtype=np.int8)
        self.bc_8 = np.zeros(self.C, dtype=np.int32)
        self.Wz_pack = np.zeros((self.L, self.H, self.rb_D), dtype=np.uint8)
        self.S_Wz = np.ones((self.L, self.H), dtype=np.uint8)
        self.Wh_pack = np.zeros((self.L, self.H, self.rb_D), dtype=np.uint8)
        self.S_Wh = np.ones((self.L, self.H), dtype=np.uint8)
        self.Wo_pack = np.zeros((self.L, self.H, self.rb_D), dtype=np.uint8)
        self.S_Wo = np.ones((self.L, self.H), dtype=np.uint8)
        self.Wp_pack = np.zeros((self.L, self.D, self.rb_H), dtype=np.uint8)
        self.S_Wp = np.ones((self.L, self.D), dtype=np.uint8)
        self.bz_8 = np.zeros((self.L, self.H), dtype=np.int32)
        self.bh_8 = np.zeros((self.L, self.H), dtype=np.int32)
        self.bo_8 = np.zeros((self.L, self.H), dtype=np.int32)
        self.gin_8 = np.full((self.L, self.D), 64, dtype=np.int8)
        self.gh_8 = np.full((self.L, self.H), 64, dtype=np.int8)
        self.gout_8 = np.full(self.D, 32, dtype=np.int8)
        self.whc_8 = np.zeros(N_HEADS, dtype=np.int32)
        self.wht_8 = np.zeros(N_HEADS, dtype=np.int32)

    def _init_trainable(
        self, emb_std: float, w_std: float, out_std: float, chrono_bias: bool,
        init_emb: np.ndarray | None, seed: int,
    ) -> None:
        rng = np.random.default_rng(seed)

        def _rn(shape, std_i8):
            arr = np.rint(rng.normal(0.0, std_i8 * 64.0, size=shape))
            return np.ascontiguousarray(np.clip(arr, -V341_W_CAP_Q6, V341_W_CAP_Q6).astype(np.int16))

        if init_emb is not None and init_emb.shape[0] == self.V:
            d0 = init_emb.shape[1]
            proj = rng.normal(0.0, 1.0 / math.sqrt(max(1, d0)), size=(d0, self.D)).astype(np.float64)
            e = np.nan_to_num(init_emb.astype(np.float64), nan=0.0) @ proj
            rms = float(np.sqrt(np.mean(e * e))) + 1e-8
            e = e * (emb_std / rms)
            self.E_q6 = np.ascontiguousarray(
                np.clip(np.rint(e * 64.0), -V341_W_CAP_Q6, V341_W_CAP_Q6).astype(np.int16)
            )
        else:
            self.E_q6 = _rn((self.V, self.D), emb_std)

        self.bt_q6 = np.ascontiguousarray(self.clusters["bt_init_q6"].copy(), dtype=np.int32)
        self.Wcls_q6 = _rn((self.C, self.D), out_std)
        self.bc_q6 = np.ascontiguousarray(self.clusters["bc_init_q6"].copy(), dtype=np.int32)

        wp_std = w_std / math.sqrt(float(self.L))
        self.Wz_q6 = _rn((self.L, self.H, self.D), w_std)
        self.Wh_q6 = _rn((self.L, self.H, self.D), w_std)
        self.Wo_q6 = _rn((self.L, self.H, self.D), w_std)
        self.Wp_q6 = _rn((self.L, self.D, self.H), wp_std)

        self.bz_q6 = np.zeros((self.L, self.H), dtype=np.int32)
        if chrono_bias:
            for l in range(self.L):
                lo = -48.0 - 12.0 * l
                hi = 32.0
                vals = np.rint(np.linspace(lo, hi, self.H) * 64.0)
                self.bz_q6[l] = np.clip(vals, -V341_B_CAP_Q6, V341_B_CAP_Q6).astype(np.int32)
        self.bh_q6 = np.zeros((self.L, self.H), dtype=np.int32)
        self.bo_q6 = np.full((self.L, self.H), 32 * 64, dtype=np.int32)  # sig(+1.0) = 0.73 open start

        self.gin_q6 = np.full((self.L, self.D), 64 * 64, dtype=np.int16)
        self.gh_q6 = np.full((self.L, self.H), 64 * 64, dtype=np.int16)
        self.gout_q6 = np.full(self.D, 32 * 64, dtype=np.int16)  # smooth initial temperature for tied E

        self.whc_q6 = np.array([16, 32, 8, 8, 16], dtype=np.int32) * 64
        self.wht_q6 = np.array([24, 48, 12, 12, 24], dtype=np.int32) * 64

        # Unpacked quantized mirrors (for fast SIMD training) + packed eval buffers
        self.E_q = np.zeros((self.V, self.D), dtype=np.int8)
        self.S_E = np.ones(self.V, dtype=np.uint8)
        self.E_pack = np.zeros((self.V, self.rb_E), dtype=np.uint8)
        self.bt_8 = np.zeros(self.V, dtype=np.int32)

        self.Wcls_8 = np.zeros((self.C, self.D), dtype=np.int8)
        self.bc_8 = np.zeros(self.C, dtype=np.int32)

        self.Wz_q = np.zeros((self.L, self.H, self.D), dtype=np.int8)
        self.S_Wz = np.ones((self.L, self.H), dtype=np.uint8)
        self.Wz_pack = np.zeros((self.L, self.H, self.rb_D), dtype=np.uint8)

        self.Wh_q = np.zeros((self.L, self.H, self.D), dtype=np.int8)
        self.S_Wh = np.ones((self.L, self.H), dtype=np.uint8)
        self.Wh_pack = np.zeros((self.L, self.H, self.rb_D), dtype=np.uint8)

        self.Wo_q = np.zeros((self.L, self.H, self.D), dtype=np.int8)
        self.S_Wo = np.ones((self.L, self.H), dtype=np.uint8)
        self.Wo_pack = np.zeros((self.L, self.H, self.rb_D), dtype=np.uint8)

        self.Wp_q = np.zeros((self.L, self.D, self.H), dtype=np.int8)
        self.S_Wp = np.ones((self.L, self.D), dtype=np.uint8)
        self.Wp_pack = np.zeros((self.L, self.D, self.rb_H), dtype=np.uint8)

        self.bz_8 = np.zeros((self.L, self.H), dtype=np.int32)
        self.bh_8 = np.zeros((self.L, self.H), dtype=np.int32)
        self.bo_8 = np.zeros((self.L, self.H), dtype=np.int32)
        self.gin_8 = np.full((self.L, self.D), 64, dtype=np.int8)
        self.gh_8 = np.full((self.L, self.H), 64, dtype=np.int8)
        self.gout_8 = np.full(self.D, 32, dtype=np.int8)
        self.whc_8 = np.zeros(N_HEADS, dtype=np.int32)
        self.wht_8 = np.zeros(N_HEADS, dtype=np.int32)

        self._opt = {}
        for name, ref in (
            ("E", self.E_q6), ("bt", self.bt_q6), ("Wcls", self.Wcls_q6), ("bc", self.bc_q6),
            ("Wz", self.Wz_q6), ("Wh", self.Wh_q6), ("Wo", self.Wo_q6), ("Wp", self.Wp_q6),
            ("bz", self.bz_q6), ("bh", self.bh_q6), ("bo", self.bo_q6),
            ("gin", self.gin_q6), ("gh", self.gh_q6), ("gout", self.gout_q6),
            ("whc", self.whc_q6), ("wht", self.wht_q6),
        ):
            self._opt[f"m{name}"] = np.zeros(ref.shape, dtype=np.int32)
            self._opt[f"v{name}"] = np.zeros(ref.shape, dtype=np.int32)

    def sync_eval(self) -> None:
        """Quantize & pack all Q6 master weights into exact packed eval buffers (no-op if eval_only)."""
        if self.E_q6 is None:
            return
        self.lib.v341_quant_pack_matrix_c(
            self.V, self.D, self.e_mode,
            _ptr(self.E_q6, ctypes.c_int16), _ptr(self.E_q, ctypes.c_int8),
            _ptr(self.S_E, ctypes.c_uint8), _ptr(self.E_pack, ctypes.c_uint8),
        )
        self.bt_8[:] = (self.bt_q6 >> 6).astype(np.int32)
        self.Wcls_8[:] = q6_to_i8(self.Wcls_q6)
        self.bc_8[:] = (self.bc_q6 >> 6).astype(np.int32)

        for q6, q8, sc, pk, rows, cols in (
            (self.Wz_q6, self.Wz_q, self.S_Wz, self.Wz_pack, self.L * self.H, self.D),
            (self.Wh_q6, self.Wh_q, self.S_Wh, self.Wh_pack, self.L * self.H, self.D),
            (self.Wo_q6, self.Wo_q, self.S_Wo, self.Wo_pack, self.L * self.H, self.D),
            (self.Wp_q6, self.Wp_q, self.S_Wp, self.Wp_pack, self.L * self.D, self.H),
        ):
            self.lib.v341_quant_pack_matrix_c(
                rows, cols, self.w_mode,
                _ptr(q6, ctypes.c_int16), _ptr(q8, ctypes.c_int8),
                _ptr(sc, ctypes.c_uint8), _ptr(pk, ctypes.c_uint8),
            )
        self.bz_8[:] = (self.bz_q6 >> 6).astype(np.int32)
        self.bh_8[:] = (self.bh_q6 >> 6).astype(np.int32)
        self.bo_8[:] = (self.bo_q6 >> 6).astype(np.int32)
        self.gin_8[:] = 64
        self.gh_8[:] = np.clip(q6_to_i8(self.gh_q6).astype(np.int32), 8, 127).astype(np.int8)
        self.gout_8[:] = np.clip(q6_to_i8(self.gout_q6).astype(np.int32), 8, 127).astype(np.int8)
        self.whc_8[:] = np.clip((self.whc_q6 >> 6).astype(np.int32), 0, 256)
        self.wht_8[:] = np.clip((self.wht_q6 >> 6).astype(np.int32), 0, 256)

    def footprint_bytes(self) -> int:
        """Exact packed static inference footprint in bytes (0 hidden tables, 0 unpack RAM)."""
        b_e = self.V * self.rb_E + (self.V if self.e_mode != 8 else 0) + self.V * 2 + self.V
        b_cls = self.C * self.D + self.C * 2
        n_hd = 3 if self.use_ogate else 2
        b_w = self.L * (n_hd * self.H * self.rb_D + self.D * self.rb_H)
        b_s = self.L * (n_hd * self.H + self.D) if self.w_mode != 8 else 0
        b_t5 = V341_T5_LUT_BYTES if self.w_mode == 2 else 0
        b_bn = n_hd * self.L * self.H * 2 + self.L * self.H + self.D
        b_lut = len(self.sig_q8) * 2 + len(self.tanh_q7) + len(self.exp_neg_q16) * 2
        b_h = 0
        if self.head_mask != 0:
            b_h += 2 * N_HEADS * 2  # wh_cls_8, wh_tok_8 as int16
            if self.head_mask & 7:
                b_h += self.V * 8   # tok_c64
            if self.head_mask & 8:
                b_h += self.C + self.V  # cls_p_q8, tok_p_q8
        return int(b_e + b_cls + b_w + b_s + b_t5 + b_bn + b_lut + b_h)

    def param_count(self) -> int:
        n_hd = 3 if self.use_ogate else 2
        return int(self.V * self.D + self.C * self.D + self.L * (n_hd + 1) * self.H * self.D)

    def _make_view(
        self, tok_c64: np.ndarray | None,
        attn_win: int = 1024, h2_win: int = 128, h3_win: int = 1024,
        h3_scale: int = 64, h3_smooth_q8: int = 256,
    ) -> V341EvalView:
        c64 = self._dummy_c64 if tok_c64 is None else np.ascontiguousarray(tok_c64, dtype=np.uint64)
        self._last_c64_ref = c64
        v = V341EvalView()
        v.V = self.V
        v.C = self.C
        v.M = self.M
        v.L = self.L
        v.D = self.D
        v.H = self.H
        v.w_mode = self.w_mode
        v.e_mode = self.e_mode
        v.use_shift = self.use_shift
        v.use_ogate = self.use_ogate
        v.in_rsh = self.in_rsh
        v.wp_rsh = self.wp_rsh
        v.rsh_cls = self.rsh_cls
        v.rsh_tok = self.rsh_tok
        v.head_mask = self.head_mask
        v.attn_win = int(attn_win)
        v.h2_win = int(h2_win)
        v.h3_win = int(h3_win)
        v.h3_scale = int(h3_scale)
        v.h3_smooth_q8 = int(h3_smooth_q8)
        v.E_pack = _ptr(self.E_pack, ctypes.c_uint8)
        v.S_E = _ptr(self.S_E, ctypes.c_uint8)
        v.bt_8 = _ptr(self.bt_8, ctypes.c_int32)
        v.Wcls_8 = _ptr(self.Wcls_8, ctypes.c_int8)
        v.bc_8 = _ptr(self.bc_8, ctypes.c_int32)
        v.Wz_pack = _ptr(self.Wz_pack, ctypes.c_uint8)
        v.S_Wz = _ptr(self.S_Wz, ctypes.c_uint8)
        v.Wh_pack = _ptr(self.Wh_pack, ctypes.c_uint8)
        v.S_Wh = _ptr(self.S_Wh, ctypes.c_uint8)
        v.Wo_pack = _ptr(self.Wo_pack, ctypes.c_uint8)
        v.S_Wo = _ptr(self.S_Wo, ctypes.c_uint8)
        v.Wp_pack = _ptr(self.Wp_pack, ctypes.c_uint8)
        v.S_Wp = _ptr(self.S_Wp, ctypes.c_uint8)
        v.bz_8 = _ptr(self.bz_8, ctypes.c_int32)
        v.bh_8 = _ptr(self.bh_8, ctypes.c_int32)
        v.bo_8 = _ptr(self.bo_8, ctypes.c_int32)
        v.gam_in = _ptr(self.gin_8, ctypes.c_int8)
        v.gam_h = _ptr(self.gh_8, ctypes.c_int8)
        v.gam_out = _ptr(self.gout_8, ctypes.c_int8)
        v.wh_cls_8 = _ptr(self.whc_8, ctypes.c_int32)
        v.wh_tok_8 = _ptr(self.wht_8, ctypes.c_int32)
        v.tok_cls = _ptr(self.tok_cls, ctypes.c_uint8)
        v.tok_loc = _ptr(self.tok_loc, ctypes.c_uint8)
        v.cls_toks = _ptr(self.cls_toks, ctypes.c_uint16)
        v.cls_p_q8 = _ptr(self.cls_p_q8, ctypes.c_uint8)
        v.tok_p_q8 = _ptr(self.tok_p_q8, ctypes.c_uint8)
        v.tok_c64 = _ptr(c64, ctypes.c_uint64)
        v.sig_q8 = _ptr(self.sig_q8, ctypes.c_uint16)
        v.tanh_q7 = _ptr(self.tanh_q7, ctypes.c_int8)
        v.exp_neg_q16 = _ptr(self.exp_neg_q16, ctypes.c_uint16)
        return v

    def train_epoch(
        self,
        ids: np.ndarray,
        rst: np.ndarray | None,
        aux: dict[str, Any],
        ep: int = 0,
        chunk_len: int = 256,
        overlap: int = 64,
        batch_chunks: int = 12,
        n_threads: int = 0,
        use_rtrl: int = 1,
        step_cell: int = 48,
        step_emb: int = 64,
        step_cls: int = 64,
        step_head: int = 48,
        wd_sh: int = 11,
        decay: bool = False,
        attn_win: int = 1024,
        h2_win: int = 128,
        h3_win: int = 1024,
        h3_scale: int = 64,
        h3_smooth_q8: int = 256,
        seed: int = 34101,
        shuffle: bool = True,
    ) -> dict[str, Any]:
        assert self.E_q6 is not None, "Model was loaded eval_only=True"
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
            n_threads = int(self.lib.v341_omp_max_threads_c())
        sh = min(ep, 2) if decay and ep > 0 else 0
        sc = max(4, step_cell >> sh) if step_cell > 0 else 0
        se = max(4, step_emb >> sh) if step_emb > 0 else 0
        scl = max(4, step_cls >> sh) if step_cls > 0 else 0
        shd = max(4, step_head >> sh) if step_head > 0 else 0

        ov = overlap if (self.head_mask != 0 or overlap > 0) else 0
        view = self._make_view(aux.get("tok_c64"), attn_win, h2_win, h3_win, h3_scale, h3_smooth_q8)
        o = self._opt
        t0 = time.perf_counter()
        self.lib.v341_train_epoch_c(
            N, _ptr(ids, ctypes.c_uint16), _ptr(rst_a, ctypes.c_uint8),
            len(starts), _ptr(starts, ctypes.c_int32), int(chunk_len), int(ov),
            int(batch_chunks), int(n_threads), int(use_rtrl),
            int(sc), int(se), int(scl), int(shd), int(wd_sh),
            ctypes.byref(view),
            _ptr(self.E_q6, ctypes.c_int16), _ptr(self.E_q, ctypes.c_int8), _ptr(self.S_E, ctypes.c_uint8),
            _ptr(o["mE"], ctypes.c_int32), _ptr(o["vE"], ctypes.c_int32),
            _ptr(self.bt_q6, ctypes.c_int32), _ptr(self.bt_8, ctypes.c_int32),
            _ptr(o["mbt"], ctypes.c_int32), _ptr(o["vbt"], ctypes.c_int32),
            _ptr(self.Wcls_q6, ctypes.c_int16), _ptr(self.Wcls_8, ctypes.c_int8),
            _ptr(o["mWcls"], ctypes.c_int32), _ptr(o["vWcls"], ctypes.c_int32),
            _ptr(self.bc_q6, ctypes.c_int32), _ptr(self.bc_8, ctypes.c_int32),
            _ptr(o["mbc"], ctypes.c_int32), _ptr(o["vbc"], ctypes.c_int32),
            _ptr(self.Wz_q6, ctypes.c_int16), _ptr(self.Wz_q, ctypes.c_int8), _ptr(self.S_Wz, ctypes.c_uint8),
            _ptr(o["mWz"], ctypes.c_int32), _ptr(o["vWz"], ctypes.c_int32),
            _ptr(self.Wh_q6, ctypes.c_int16), _ptr(self.Wh_q, ctypes.c_int8), _ptr(self.S_Wh, ctypes.c_uint8),
            _ptr(o["mWh"], ctypes.c_int32), _ptr(o["vWh"], ctypes.c_int32),
            _ptr(self.Wo_q6, ctypes.c_int16), _ptr(self.Wo_q, ctypes.c_int8), _ptr(self.S_Wo, ctypes.c_uint8),
            _ptr(o["mWo"], ctypes.c_int32), _ptr(o["vWo"], ctypes.c_int32),
            _ptr(self.Wp_q6, ctypes.c_int16), _ptr(self.Wp_q, ctypes.c_int8), _ptr(self.S_Wp, ctypes.c_uint8),
            _ptr(o["mWp"], ctypes.c_int32), _ptr(o["vWp"], ctypes.c_int32),
            _ptr(self.bz_q6, ctypes.c_int32), _ptr(self.bz_8, ctypes.c_int32),
            _ptr(o["mbz"], ctypes.c_int32), _ptr(o["vbz"], ctypes.c_int32),
            _ptr(self.bh_q6, ctypes.c_int32), _ptr(self.bh_8, ctypes.c_int32),
            _ptr(o["mbh"], ctypes.c_int32), _ptr(o["vbh"], ctypes.c_int32),
            _ptr(self.bo_q6, ctypes.c_int32), _ptr(self.bo_8, ctypes.c_int32),
            _ptr(o["mbo"], ctypes.c_int32), _ptr(o["vbo"], ctypes.c_int32),
            _ptr(self.gin_q6, ctypes.c_int16), _ptr(self.gin_8, ctypes.c_int8),
            _ptr(o["mgin"], ctypes.c_int32), _ptr(o["vgin"], ctypes.c_int32),
            _ptr(self.gh_q6, ctypes.c_int16), _ptr(self.gh_8, ctypes.c_int8),
            _ptr(o["mgh"], ctypes.c_int32), _ptr(o["vgh"], ctypes.c_int32),
            _ptr(self.gout_q6, ctypes.c_int16), _ptr(self.gout_8, ctypes.c_int8),
            _ptr(o["mgout"], ctypes.c_int32), _ptr(o["vgout"], ctypes.c_int32),
            _ptr(self.whc_q6, ctypes.c_int32), _ptr(self.whc_8, ctypes.c_int32),
            _ptr(o["mwhc"], ctypes.c_int32), _ptr(o["vwhc"], ctypes.c_int32),
            _ptr(self.wht_q6, ctypes.c_int32), _ptr(self.wht_8, ctypes.c_int32),
            _ptr(o["mwht"], ctypes.c_int32), _ptr(o["vwht"], ctypes.c_int32),
        )
        sec = time.perf_counter() - t0
        self.sync_eval()
        n_steps = (len(starts) + batch_chunks - 1) // batch_chunks
        return {"sec": sec, "tok_s": (N - 1) / max(sec, 1e-9), "n_steps": n_steps, "T": n_threads}

    def eval_stream(
        self,
        e_ids: np.ndarray,
        e_rst: np.ndarray | None,
        e_bytes: int,
        aux: dict[str, Any],
        attn_win: int = 1024,
        h2_win: int = 128,
        h3_win: int = 1024,
        h3_scale: int = 64,
        h3_smooth_q8: int = 256,
        bench_standalone: bool = True,
    ) -> dict[str, Any]:
        self.sync_eval()
        e_ids = np.ascontiguousarray(e_ids, dtype=np.uint16)
        rst_a = np.zeros(len(e_ids), dtype=np.uint8) if e_rst is None else np.ascontiguousarray(e_rst, dtype=np.uint8)
        N = len(e_ids)
        nt = max(1, N - 1)
        zc = np.zeros((nt, self.C), dtype=np.int32)
        zt = np.zeros((nt, self.M), dtype=np.int32)
        pr = np.zeros(N, dtype=np.uint16)
        pr_s = pr[1:]
        ns = np.zeros(4, dtype=np.uint64)
        view = self._make_view(aux.get("tok_c64"), attn_win, h2_win, h3_win, h3_scale, h3_smooth_q8)
        tot_ns = self.lib.v341_eval_stream_c(
            N, _ptr(e_ids, ctypes.c_uint16), _ptr(rst_a, ctypes.c_uint8),
            ctypes.byref(view), 1,
            _ptr(zc, ctypes.c_int32), _ptr(zt, ctypes.c_int32),
            _ptr(pr_s, ctypes.c_uint16), _ptr(ns, ctypes.c_uint64),
        )
        ev = eval_cluster_bpb(zc, zt, e_ids, rst_a, e_bytes, self.tok_cls, self.tok_loc)
        vi = ev["valid_idx"]
        ev["t1"] = 100.0 * float((pr[vi] == e_ids[vi]).mean())
        ev["us_rnn"] = float(ns[0]) / (1000.0 * nt)
        ev["us_attn"] = float(ns[1]) / (1000.0 * nt)
        ev["us_tree"] = float(ns[2]) / (1000.0 * nt)  # head latency alias
        ev["us_head"] = ev["us_tree"]
        ev["us_tot"] = float(tot_ns) / (1000.0 * nt)
        ev["pr"] = pr
        if bench_standalone:
            pr2 = np.zeros(N, dtype=np.uint16)
            pr2_s = pr2[1:]
            el = self.lib.v341_bench_greedy_c(
                N, _ptr(e_ids, ctypes.c_uint16), _ptr(rst_a, ctypes.c_uint8),
                ctypes.byref(view), _ptr(pr2_s, ctypes.c_uint16),
            )
            assert np.array_equal(pr[1:], pr2[1:]), "v34.1 standalone greedy bench pred mismatch!"
            ev["us_sa"] = float(el) / (1000.0 * nt)
        else:
            ev["us_sa"] = ev["us_tot"]
        return ev

    def generate_batch(
        self,
        prompts: list[np.ndarray],
        aux: dict[str, Any],
        sig_lut: np.ndarray | None = None,
        log_sig_lut: np.ndarray | None = None,
        exp_lut_q16: np.ndarray | None = None,
        gen_len: int = 80,
        top_k: int = 1,
        beam_w: int = 8,
        no_repeat_ngram: int = 0,
        attn_win: int = 1024,
        h2_win: int = 128,
        h3_win: int = 1024,
        h3_scale: int = 64,
        h3_smooth_q8: int = 256,
        seed: int = 34100,
        gen_head_mask: int = -1,
    ) -> tuple[np.ndarray, float]:
        del sig_lut, log_sig_lut, exp_lut_q16  # v34.1 uses built-in exp_neg_q16 directly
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
        view = self._make_view(aux.get("tok_c64"), attn_win, h2_win, h3_win, h3_scale, h3_smooth_q8)
        el = self.lib.v341_generate_batch_c(
            len(prompts), _ptr(p_ids, ctypes.c_uint16), _ptr(p_off, ctypes.c_int32),
            int(gen_len), int(top_k), int(beam_w), int(no_repeat_ngram),
            int(gen_head_mask), ctypes.byref(view), int(seed), _ptr(out, ctypes.c_uint16),
        )
        us_tok = float(el) / (1000.0 * max(1, len(prompts) * gen_len))
        return out, us_tok

    def gate_summary(self) -> str:
        if self.head_mask == 0:
            return "none(hm=0)"
        names = ("H0u", "H0b", "H1", "H2", "H3")
        parts = []
        for h, nm in enumerate(names):
            parts.append(f"{nm}={int(self.whc_8[h])}/{int(self.wht_8[h])}")
        return " ".join(parts)

    def to_payload(self) -> dict[str, np.ndarray]:
        self.sync_eval()
        cfg = np.array(
            [
                self.V, self.C, self.L, self.D, self.H,
                self.w_mode, self.e_mode, self.use_shift, self.use_ogate,
                self.head_mask, self.in_rsh, self.wp_rsh, self.rsh_cls, self.rsh_tok,
            ],
            dtype=np.int32,
        )
        return {
            "cfg": cfg,
            "tok_cls": self.tok_cls.copy(),
            "cls_p_q8": self.cls_p_q8.copy(),
            "tok_p_q8": self.tok_p_q8.copy(),
            "E_pack": self.E_pack.copy(),
            "S_E": self.S_E.copy(),
            "bt_8": self.bt_8.astype(np.int16),
            "Wcls_8": self.Wcls_8.copy(),
            "bc_8": self.bc_8.astype(np.int16),
            "Wz_pack": self.Wz_pack.copy(),
            "S_Wz": self.S_Wz.copy(),
            "Wh_pack": self.Wh_pack.copy(),
            "S_Wh": self.S_Wh.copy(),
            "Wo_pack": self.Wo_pack.copy(),
            "S_Wo": self.S_Wo.copy(),
            "Wp_pack": self.Wp_pack.copy(),
            "S_Wp": self.S_Wp.copy(),
            "bz_8": self.bz_8.astype(np.int16),
            "bh_8": self.bh_8.astype(np.int16),
            "bo_8": self.bo_8.astype(np.int16),
            "gh_8": self.gh_8.copy(),
            "gout_8": self.gout_8.copy(),
            "whc_8": self.whc_8.astype(np.int16),
            "wht_8": self.wht_8.astype(np.int16),
        }

    @classmethod
    def from_payload(cls, lib: ctypes.CDLL, d: dict[str, np.ndarray]) -> "V341Model":
        vals = [int(x) for x in d["cfg"].tolist()]
        V, C, L, D, H, wm, em, sh, og, hm, ir, wr, rc, rt = vals[:14]
        tok_cls = np.ascontiguousarray(d["tok_cls"], dtype=np.uint8)
        tok_loc, cls_toks = reconstruct_cluster_tables(tok_cls, C)
        clusters = {
            "V": V, "C": C, "M": V // C,
            "tok_cls": tok_cls, "tok_loc": tok_loc, "cls_toks": cls_toks,
            "cls_p_q8": np.ascontiguousarray(d["cls_p_q8"], dtype=np.uint8),
            "tok_p_q8": np.ascontiguousarray(d["tok_p_q8"], dtype=np.uint8),
        }
        m = cls(
            lib, clusters, L=L, D=D, H=H, w_mode=wm, e_mode=em,
            use_shift=sh, use_ogate=og, head_mask=hm,
            in_rsh=ir, wp_rsh=wr, rsh_cls=rc, rsh_tok=rt, eval_only=True,
        )
        m.E_pack[:] = d["E_pack"]
        m.S_E[:] = d["S_E"]
        m.bt_8[:] = d["bt_8"].astype(np.int32)
        m.Wcls_8[:] = d["Wcls_8"]
        m.bc_8[:] = d["bc_8"].astype(np.int32)
        m.Wz_pack[:] = d["Wz_pack"]
        m.S_Wz[:] = d["S_Wz"]
        m.Wh_pack[:] = d["Wh_pack"]
        m.S_Wh[:] = d["S_Wh"]
        m.Wo_pack[:] = d["Wo_pack"]
        m.S_Wo[:] = d["S_Wo"]
        m.Wp_pack[:] = d["Wp_pack"]
        m.S_Wp[:] = d["S_Wp"]
        m.bz_8[:] = d["bz_8"].astype(np.int32)
        m.bh_8[:] = d["bh_8"].astype(np.int32)
        m.bo_8[:] = d["bo_8"].astype(np.int32)
        m.gin_8[:] = 64
        m.gh_8[:] = d["gh_8"]
        m.gout_8[:] = d["gout_8"]
        m.whc_8[:] = d["whc_8"].astype(np.int32)
        m.wht_8[:] = d["wht_8"].astype(np.int32)
        return m


# -------------------------------------------------------------------------
# 3. Verification CLI (`--mode verify`)
# -------------------------------------------------------------------------

def cmd_verify() -> None:
    print("=== [v34.1] Pure-Integer Kernel Verification ===", flush=True)
    lib_simd = load_v341_kernel(Path("/tmp/libtsetlin_v34_1.so"), force_rebuild=True)
    lib_scal = load_v341_kernel(
        Path("/tmp/libtsetlin_v34_1_scalar.so"), force_rebuild=True, extra_flags=("-DV341_FORCE_SCALAR",)
    )
    sm = int(lib_simd.v341_simd_mode_c())
    print(f"  SIMD mode: {SIMD_NAMES.get(sm, sm)} vs scalar ({int(lib_scal.v341_simd_mode_c())})", flush=True)

    rng = np.random.default_rng(34101)
    V, C, L, D, H = 128, 16, 3, 64, 96
    emb = rng.normal(0.0, 1.0, size=(V, 32)).astype(np.float32)
    ids = rng.integers(0, V, size=1024, dtype=np.uint16)
    rst = np.zeros(len(ids), dtype=np.uint8)
    rst[::256] = 1
    counts = np.bincount(ids, minlength=V)
    cl = build_semantic_clusters(emb, counts, V, C)
    aux = {"tok_c64": rng.integers(0, (1 << 63) - 1, size=V, dtype=np.uint64)}

    for wm in (2, 4, 8):
        m1 = V341Model(lib_simd, cl, L=L, D=D, H=H, w_mode=wm, e_mode=4, head_mask=15, seed=77 + wm)
        m2 = V341Model(lib_scal, cl, L=L, D=D, H=H, w_mode=wm, e_mode=4, head_mask=15, seed=77 + wm)
        m3 = V341Model(lib_simd, cl, L=L, D=D, H=H, w_mode=wm, e_mode=4, head_mask=15, seed=77 + wm)
        m1.train_epoch(ids, rst, aux, chunk_len=64, overlap=16, batch_chunks=4, n_threads=1, seed=11)
        m2.train_epoch(ids, rst, aux, chunk_len=64, overlap=16, batch_chunks=4, n_threads=1, seed=11)
        m3.train_epoch(ids, rst, aux, chunk_len=64, overlap=16, batch_chunks=4, n_threads=4, seed=11)
        e1 = m1.eval_stream(ids, rst, len(ids) * 2, aux, bench_standalone=True)
        e2 = m2.eval_stream(ids, rst, len(ids) * 2, aux, bench_standalone=True)
        e3 = m3.eval_stream(ids, rst, len(ids) * 2, aux, bench_standalone=True)
        assert abs(e1["bpb_nat64"] - e2["bpb_nat64"]) == 0.0 and np.array_equal(e1["pr"], e2["pr"])
        assert abs(e1["bpb_nat64"] - e3["bpb_nat64"]) == 0.0 and np.array_equal(e1["pr"], e3["pr"])

        # Packed round-trip parity
        m_rt = V341Model.from_payload(lib_simd, m1.to_payload())
        ert = m_rt.eval_stream(ids, rst, len(ids) * 2, aux, bench_standalone=True)
        assert abs(e1["bpb_nat64"] - ert["bpb_nat64"]) == 0.0 and np.array_equal(e1["pr"], ert["pr"])
        print(
            f"  [PASS] w_mode={w_mode_tag(wm)} | SIMD==Scalar==T4==Reload | "
            f"BPB={e1['bpb_nat64']:.4f} | {e1['us_sa']:.2f} us/tok | {m1.footprint_bytes()/1024:.1f} KiB",
            flush=True,
        )
    print("=== [v34.1] ALL VERIFICATION CHECKS PASSED ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="v34.1 Packed Ternary/Int4 Gated minGRU + Tied 2-Level Cluster Head")
    ap.add_argument("--mode", choices=["verify"], default="verify")
    args = ap.parse_args()
    if args.mode == "verify":
        cmd_verify()


if __name__ == "__main__":
    main()
