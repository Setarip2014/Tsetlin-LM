#!/usr/bin/env python3
"""
tsetlin_lm_v30_deep.py

Pure-Integer, Zero-Float, Zero-BPTT Deep Local-Loss Compositional Tsetlin Engine (`v30`)
Python wrapper + WikiText-2 CPU proof-of-concept ablation harness.

Reused cleanly by `v28_scaling/v30_scaling_suite.py` for bit-exact CPU<->GPU parity
verification (`max_abs_diff == 0`), the 50m FineWeb-Edu 16 MB ablation gate, and the
16 MB / 64 MB `50m -> 250m -> 1g` Wall #3 scaling-law sweep.
"""

import argparse
import ctypes
import math
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
V30_C_SRC = ROOT / "tsetlin_v30_deep_kernel.c"
V30_INC_DIR = ROOT / "v28_scaling"
V30_SO = Path("/tmp/libtsetlin_v30.so")


def load_v30_kernel() -> ctypes.CDLL:
    deps = [V30_C_SRC, V30_INC_DIR / "v28_integer_math.h", V30_INC_DIR / "v30_delta_mem.h"]
    need_build = (not V30_SO.exists()) or any(d.stat().st_mtime > V30_SO.stat().st_mtime for d in deps)
    if need_build:
        cmd = [
            "gcc", "-O3", "-march=native", "-fopenmp", "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC", f"-I{V30_INC_DIR}", "-o", str(V30_SO), str(V30_C_SRC),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(V30_SO))

    p_i8  = ctypes.POINTER(ctypes.c_int8)
    p_u8  = ctypes.POINTER(ctypes.c_uint8)
    p_i16 = ctypes.POINTER(ctypes.c_int16)
    p_u16 = ctypes.POINTER(ctypes.c_uint16)
    p_i32 = ctypes.POINTER(ctypes.c_int32)
    p_u32 = ctypes.POINTER(ctypes.c_uint32)
    p_u64 = ctypes.POINTER(ctypes.c_uint64)
    c_i32 = ctypes.c_int32

    lib.train_v30_deep_epoch_c.argtypes = [
        c_i32, p_i32, p_i32, p_u16, p_u8, p_u8, p_u16, p_u64,
        p_i16, p_i16, p_u16, p_u32, p_u32, p_u32, p_u16, p_u16,
        # 12 shape/mode ints
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        # 18 shift/hyperparam ints
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        p_i32, c_i32,
        # 16 weights
        p_i16, p_i16, p_i16, p_i16, p_i16, p_i16, p_i16, p_i16,
        p_i32, p_i32, p_i16, p_i16, p_i32, p_i32, p_i16, p_i16,
        # 16 M buffers
        p_i32, p_i32, p_i32, p_i32, p_i32, p_i32, p_i32, p_i32,
        p_i32, p_i32, p_i32, p_i32, p_i32, p_i32, p_i32, p_i32,
        # 16 V buffers
        p_i32, p_i32, p_i32, p_i32, p_i32, p_i32, p_i32, p_i32,
        p_i32, p_i32, p_i32, p_i32, p_i32, p_i32, p_i32, p_i32,
        # v31 ternary-latch controls + T_thr + stats_out
        c_i32, c_i32, c_i32, c_i32, p_i16, p_u64,
        # v32 DFA controls + fixed random B_cls [L, H, V_cls]
        c_i32, c_i32, p_i8,
    ]
    lib.train_v30_deep_epoch_c.restype = None

    lib.eval_v30_int8_stream_c.argtypes = [
        c_i32, p_u16, p_u8, p_u16, p_u32, p_u32, p_u32, p_u16, p_u16,
        p_u8, p_u16, p_u64,
        # 11 shape/mode ints
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        # 8 shift ints
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        # 16 quantized weights/biases
        p_i8, p_i8, p_i8, p_i8, p_i8, p_i8, p_i8, p_i8,
        p_i32, p_i32, p_i8, p_i8, p_i32, p_i32, p_i8, p_i8,
        # Outputs
        p_i32, p_i32, p_u64,
        # v31 ternary-latch controls + T_thr
        c_i32, c_i32, p_i16,
    ]
    lib.eval_v30_int8_stream_c.restype = None
    return lib


def _ptr(arr, ctype):
    if arr is None:
        return ctypes.POINTER(ctype)()
    return arr.ctypes.data_as(ctypes.POINTER(ctype))


def _q6_to_i8_np(w16: np.ndarray) -> np.ndarray:
    x = w16.astype(np.int32)
    v = (x + 32 + (x >> 31)) >> 6
    return np.clip(v, -127, 127).astype(np.int8)


def _shr_trunc_np(x: np.ndarray, sh: int) -> np.ndarray:
    if sh <= 0:
        return x.astype(np.int32)
    x32 = x.astype(np.int32)
    mask = (1 << sh) - 1
    return ((x32 + ((x32 >> 31) & mask)) >> sh).astype(np.int32)


def build_v30_delta_mem_codes(V: int, tok_to_cls: np.ndarray, cls_members: np.ndarray, seed: int = 3001):
    """
    Zero-supervision deterministic balanced bipolar codes for v30 16-head Bipolar-Delta Memory:
      - `tok_key_u32[V]`      : balanced 32-bit key per token (16 ones, 16 zeros)
      - `cls_key_u32[256]`    : balanced 32-bit key per concept class (16 ones, 16 zeros)
      - `cls_val_u16[4, 256]` : 4 independent balanced 16-bit codebooks for Stage-1 classes
      - `wrd_val_u16[4, V]`   : 4 independent balanced 16-bit codebooks for Stage-2 cls-packed slots
      - `tok_val_u32[4, V]`   : pre-packed `(cls_val_u16[cb, c] << 16) | wrd_val_u16[cb, slot]`
    """
    rng = np.random.default_rng(seed)

    def _bal_u32(n: int) -> np.ndarray:
        # Fast vectorized balanced 32-bit generator (16 ones, 16 zeros)
        keys = rng.random((n, 32))
        idx = np.argpartition(keys, 16, axis=1)[:, :16]
        out = np.zeros(n, dtype=np.uint32)
        for col in range(16):
            out |= (np.uint32(1) << idx[:, col].astype(np.uint32))
        return out

    def _bal_u16(n: int) -> np.ndarray:
        keys = rng.random((n, 16))
        idx = np.argpartition(keys, 8, axis=1)[:, :8]
        out = np.zeros(n, dtype=np.uint16)
        for col in range(8):
            out |= (np.uint16(1) << idx[:, col].astype(np.uint16))
        return out

    tok_key_u32 = _bal_u32(V)
    cls_key_u32 = _bal_u32(256)
    cls_val_u16 = np.stack([_bal_u16(256) for _ in range(4)], axis=0)
    wrd_val_u16 = np.stack([_bal_u16(V) for _ in range(4)], axis=0)
    tok_val_u32 = np.zeros((4, V), dtype=np.uint32)
    cls_m_i = cls_members.astype(np.int64)
    c_of_slot = tok_to_cls[cls_m_i].astype(np.int64)
    for cb in range(4):
        packed = (cls_val_u16[cb, c_of_slot].astype(np.uint32) << np.uint32(16)) | wrd_val_u16[cb].astype(np.uint32)
        tok_val_u32[cb, cls_m_i] = packed
    return (
        np.ascontiguousarray(tok_key_u32, dtype=np.uint32),
        np.ascontiguousarray(cls_key_u32, dtype=np.uint32),
        np.ascontiguousarray(tok_val_u32, dtype=np.uint32),
        np.ascontiguousarray(cls_val_u16, dtype=np.uint16),
        np.ascontiguousarray(wrd_val_u16, dtype=np.uint16),
    )


class V30DeepCompositionalModule:
    """
    Pure-Integer, Zero-Float, Zero-BPTT Deep Local-Loss Compositional Tsetlin Engine (`v30`).
    Holds all 16 master Q6 weights + 32 persistent L1-Adam optimizer buffers cleanly for
    identical CPU C99 and GPU CUDA execution (`max_abs_diff == 0`).
    """

    def __init__(
        self,
        lib,
        N_in: int = 512,
        K_in: int = 10,
        V_cls: int = 256,
        V_wrd: int = 8192,
        n_layers: int = 4,
        H: int = 512,
        H_s2: int = 288,
        use_tok_emb: int = 1,
        n_mem_heads: int = 16,
        delta_overwrite: int = 1,
        seed: int = 3000,
        ternary_mode: int = 0,
        density_shift: int = 2,
        t_init: int | None = None,
        t_min: int = 2,
        t_max: int = 248,
        shift_adj: int | None = None,
        rec_shift_adj: int = 0,
        dfa_mode: int = 0,
        dfa_rsh: int | None = None,
        dfa_kind: str = "ternary",
    ):
        assert H >= 256 and (H % 256 == 0), f"H must be a multiple of 256 (got {H})"
        assert 0 <= H_s2 <= H and (H_s2 % 4 == 0), f"H_s2 must be 0..H and multiple of 4 (got {H_s2})"
        assert 1 <= n_layers <= 6, f"n_layers must be 1..6 (got {n_layers})"
        assert n_mem_heads in (0, 4, 8, 16), f"n_mem_heads must be 0/4/8/16 (got {n_mem_heads})"
        assert ternary_mode in (0, 1, 2), f"ternary_mode must be 0/1/2 (got {ternary_mode})"
        assert 1 <= density_shift <= 5, f"density_shift must be 1..5 (got {density_shift})"
        assert dfa_mode in (0, 1, 2, 3, 4), f"dfa_mode must be 0..4 (got {dfa_mode})"

        self.lib = lib
        self.N_in = int(N_in)
        self.K_in = int(K_in)
        self.V_cls = int(V_cls)
        self.V_wrd = int(V_wrd)
        self.n_layers = int(n_layers)
        self.H = int(H)
        self.H_s2 = int(H_s2)
        self.use_tok_emb = int(use_tok_emb)
        self.n_mem_heads = int(n_mem_heads)
        self.delta_overwrite = int(delta_overwrite)
        self.ternary_mode = int(ternary_mode)
        self.density_shift = int(density_shift)
        if t_init is None:
            self.t_init = {1: 128, 2: 192, 3: 216}.get(self.density_shift, 192)
        else:
            self.t_init = int(t_init)
        self.t_min = int(t_min)
        self.t_max = int(t_max)
        self.dfa_mode = int(dfa_mode)
        self.dfa_kind = str(dfa_kind)
        if dfa_rsh is None:
            self.dfa_rsh = {"ternary": 3, "bipolar": 4, "int8": 8, "ternary_s": 2}.get(self.dfa_kind, 3)
        else:
            self.dfa_rsh = int(dfa_rsh)

        # Scale-invariant pure-integer right shifts (accounts for total summed width across layers)
        self.in_u_sh = 1 if K_in >= 6 else 2
        self.in_g_rsh = 1 if K_in >= 6 else 0
        self.rec_u_rsh = 1
        self.rec_g_rsh = 4 if H <= 256 else (5 if H <= 1024 else 6)
        self.up_u_rsh = 1 if H <= 512 else 2
        self.up_g_rsh = 4 if H <= 512 else 5
        eff_H = H if self.dfa_mode == 2 else H * (2 if n_layers >= 3 else 1)
        eff_Hs2 = H_s2 if self.dfa_mode == 2 else H_s2 * (2 if n_layers >= 3 else 1)
        self.out_cls_rsh = 4 if eff_H <= 256 else (5 if eff_H <= 1024 else 6)
        self.out_wrd_rsh = 2 if eff_Hs2 <= 64 else (3 if eff_Hs2 <= 256 else (4 if eff_Hs2 <= 1024 else 5))
        self.s2_cred_rsh = 6

        # v31: Ternary s in {-1, 0, +1} at 12.5%-50% density shrinks RMS(s) ~5x-8.5x vs v30 int4 [-7,+7].
        # Keep rec shifts at v30 defaults (rec_shift_adj=0) to avoid slamming W_u_rec into the +-256 tanh
        # rail, and compensate readout/upward shifts to preserve native T=96 Boltzmann calibration.
        if self.ternary_mode > 0:
            adj = (3 if self.density_shift <= 2 else 4) if shift_adj is None else int(shift_adj)
            radj = int(rec_shift_adj)
            if radj != 0:
                self.rec_u_rsh = max(-2, self.rec_u_rsh - min(2, radj))
                self.rec_g_rsh = max(0, self.rec_g_rsh - radj)
            self.up_u_rsh = max(0, self.up_u_rsh - min(2, adj))
            self.up_g_rsh = max(0, self.up_g_rsh - min(2, adj))
            self.out_cls_rsh = max(0, self.out_cls_rsh - adj)
            self.out_wrd_rsh = max(0, self.out_wrd_rsh - adj)

        # Per-latch int16 deadband threshold array for v31 homeostasis (even if ternary_mode == 0 for uniform ABI)
        self.T_thr = np.full((n_layers, H), self.t_init, dtype=np.int16)

        # Fixed random training-only feedback matrix B_cls [L, H, V_cls] for v32 DFA (0 inference bytes!)
        if self.dfa_mode > 0:
            brng = np.random.default_rng(int(seed) + 7777)
            if self.dfa_kind == "ternary":
                b_arr = brng.integers(-1, 2, size=(n_layers, H, V_cls), dtype=np.int8)
            elif self.dfa_kind == "bipolar":
                b_arr = (brng.integers(0, 2, size=(n_layers, H, V_cls), dtype=np.int8) * np.int8(2) - np.int8(1))
            elif self.dfa_kind == "ternary_s":
                # Sparse ternary (~20% nonzero: 10% -1, 80% 0, 10% +1)
                u = brng.integers(0, 10, size=(n_layers, H, V_cls), dtype=np.int8)
                b_arr = np.where(u == 0, -1, np.where(u == 9, 1, 0)).astype(np.int8)
            elif self.dfa_kind == "int8":
                b_arr = brng.integers(-32, 33, size=(n_layers, H, V_cls), dtype=np.int8)
            else:
                raise ValueError(f"Unsupported dfa_kind: {self.dfa_kind}")
            self.B_cls = np.ascontiguousarray(b_arr, dtype=np.int8)
        else:
            self.B_cls = None

        rng = np.random.default_rng(seed)

        in_rng = 1024 if K_in >= 6 else 1536
        self.W_u_in  = np.ascontiguousarray(rng.integers(-in_rng, in_rng + 1, size=(N_in, H), dtype=np.int16))
        self.W_g_in  = np.ascontiguousarray(rng.integers(-512, 513, size=(N_in, 4), dtype=np.int16))

        if self.use_tok_emb:
            self.W_tok_u  = np.zeros((V_wrd, H), dtype=np.int16)
            self.W_tok_gb = np.zeros((V_wrd, 4), dtype=np.int16)
        else:
            self.W_tok_u  = np.zeros((1,), dtype=np.int16)
            self.W_tok_gb = np.zeros((1,), dtype=np.int16)

        if n_layers > 1:
            up_rng = 512 if H <= 512 else 384
            self.W_up   = np.ascontiguousarray(rng.integers(-up_rng, up_rng + 1, size=(n_layers - 1, H, H), dtype=np.int16))
            self.W_g_up = np.ascontiguousarray(rng.integers(-256, 257, size=(n_layers - 1, H, 4), dtype=np.int16))
        else:
            self.W_up   = np.zeros((1,), dtype=np.int16)
            self.W_g_up = np.zeros((1,), dtype=np.int16)

        self.W_u_rec = np.ascontiguousarray(rng.integers(-512, 513, size=(n_layers, H, 64), dtype=np.int16))
        self.W_g_rec = np.ascontiguousarray(rng.integers(-256, 257, size=(n_layers, H), dtype=np.int16))
        self.b_u     = np.zeros((n_layers, H), dtype=np.int32)

        # Progressive multi-timescale zone hold-gate bias across zones (Fast/Med/Slow/Doc) and depth
        base_bg = [8, 24, 40, 52]
        b_g = np.zeros((n_layers, 4), dtype=np.int32)
        for l in range(n_layers):
            for ts in range(4):
                b_g[l, ts] = min(56, base_bg[ts] + 4 * l) * 64
        self.b_g = np.ascontiguousarray(b_g, dtype=np.int32)

        # Small symmetric readout init so 1-hop Int-eProp flows into ALL layers from batch 1!
        self.W_out_cls = np.ascontiguousarray(rng.integers(-128, 129, size=(n_layers, H, V_cls), dtype=np.int16))
        if H_s2 > 0:
            self.W_out_wrd = np.ascontiguousarray(rng.integers(-96, 97, size=(n_layers, H_s2, V_wrd), dtype=np.int16))
        else:
            self.W_out_wrd = np.zeros((1,), dtype=np.int16)
        # In DFA-Top (dfa_mode == 2), only the final layer L-1 reads out; zero intermediate heads
        # so existing eval kernels remain 100% bit-exact with zero ABI changes.
        if self.dfa_mode == 2 and n_layers > 1:
            self.W_out_cls[:-1].fill(0)
            if H_s2 > 0:
                self.W_out_wrd[:-1].fill(0)

        self.b_cls = np.zeros(V_cls, dtype=np.int32)
        self.b_wrd = np.zeros(V_wrd, dtype=np.int32)

        # Direct Bipolar-Delta per-head readout scales (16 heads max; small positive init = +1 in int8)
        self.W_mem_cls = np.full(16, 64, dtype=np.int16)
        self.W_mem_wrd = np.full(16, 64, dtype=np.int16)

        # Persistent pure-integer Q4 EMA L1-Adam optimizer states
        self._weight_names = [
            "W_u_in", "W_g_in", "W_tok_u", "W_tok_gb", "W_up", "W_g_up", "W_u_rec", "W_g_rec",
            "b_u", "b_g", "W_out_cls", "W_out_wrd", "b_cls", "b_wrd", "W_mem_cls", "W_mem_wrd",
        ]
        self.M = {k: np.zeros_like(getattr(self, k), dtype=np.int32) for k in self._weight_names}
        self.V = {k: np.zeros_like(getattr(self, k), dtype=np.int32) for k in self._weight_names}

    def weight_param_count(self) -> int:
        n = self.W_u_in.size + self.W_g_in.size + self.W_u_rec.size + self.W_g_rec.size
        n_head_layers = 1 if self.dfa_mode == 2 else self.n_layers
        n += self.b_u.size + self.b_g.size + (n_head_layers * self.H * self.V_cls) + self.b_cls.size + self.b_wrd.size
        if self.use_tok_emb:
            n += self.W_tok_u.size + self.W_tok_gb.size
        if self.n_layers > 1:
            n += self.W_up.size + self.W_g_up.size
        if self.H_s2 > 0:
            n += n_head_layers * self.H_s2 * self.V_wrd
        if self.n_mem_heads > 0:
            n += 2 * self.n_mem_heads
        if self.ternary_mode == 1:
            n += self.T_thr.size
        return int(n)

    def footprint_bytes(self, include_fixed_tables: bool = True, extra_anchor_bytes: int = 0) -> int:
        """Exact int8 inference footprint in bytes (weights=1B, biases=4B, optional BPE/MH/codebook tables)."""
        b = 0
        b += self.W_u_in.size + self.W_g_in.size
        if self.use_tok_emb:
            b += self.W_tok_u.size + self.W_tok_gb.size
        if self.n_layers > 1:
            b += self.W_up.size + self.W_g_up.size
        b += self.W_u_rec.size + self.W_g_rec.size
        n_head_layers = 1 if self.dfa_mode == 2 else self.n_layers
        b += n_head_layers * self.H * self.V_cls
        if self.H_s2 > 0:
            b += n_head_layers * self.H_s2 * self.V_wrd
        if self.n_mem_heads > 0:
            b += 2 * self.n_mem_heads
        # int32 shifted biases
        b += 4 * (self.b_u.size + self.b_g.size + self.b_cls.size + self.b_wrd.size)
        if self.ternary_mode == 1:
            b += 2 * self.T_thr.size
        if include_fixed_tables:
            # Shared BPE-8192 vocab (~128 KB) + hierarchy & MH tables (~128 KB)
            b += 256 * 1024
            if self.n_mem_heads > 0:
                # tok_key_u32(32KB) + cls_key_u32(1KB) + 4 codebooks cls_val(2KB) + wrd_val(64KB) + SRAM(2KB*H)
                b += (self.V_wrd * 4) + (256 * 4) + (4 * 256 * 2) + (4 * self.V_wrd * 2) + (self.n_mem_heads * 2048)
        b += int(extra_anchor_bytes)
        return int(b)

    def train_epoch_cpu(
        self,
        chunk_off: np.ndarray,
        chunk_order: np.ndarray,
        ids: np.ndarray,
        tok_to_cls: np.ndarray,
        tok_to_loc: np.ndarray,
        cls_off: np.ndarray,
        wrd_off: np.ndarray | None,
        base_cls: np.ndarray | None,
        base_wrd: np.ndarray | None,
        feat_table: np.ndarray,
        exp_lut: np.ndarray,
        mem_codes=None,
        local_mode: int = 2,
        active_layer: int = 0,
        batch_chunks: int = 32,
        step_cls: int = 16,
        step_wrd: int = 16,
        step_w: int = 12,
        step_g: int = 10,
        step_tok: int = 16,
        step_mem: int = 12,
        wd_shift: int = 10,
        wd_shift_wrd: int = 9,
        collect_stats: bool = True,
    ) -> dict[str, float | int]:
        tk_k = ck_k = tv_u = cv_u = wv_u = None
        if mem_codes is not None:
            tk_k, ck_k, tv_u, cv_u, wv_u = mem_codes
        w_args = [
            _ptr(getattr(self, k), ctypes.c_int32 if k.startswith("b_") else ctypes.c_int16)
            for k in self._weight_names
        ]
        m_args = [_ptr(self.M[k], ctypes.c_int32) for k in self._weight_names]
        v_args = [_ptr(self.V[k], ctypes.c_int32) for k in self._weight_names]
        stats_arr = np.zeros(4, dtype=np.uint64) if collect_stats else None
        self.lib.train_v30_deep_epoch_c(
            len(chunk_order),
            _ptr(chunk_off, ctypes.c_int32),
            _ptr(chunk_order, ctypes.c_int32),
            _ptr(ids, ctypes.c_uint16),
            _ptr(tok_to_cls, ctypes.c_uint8),
            _ptr(tok_to_loc, ctypes.c_uint8),
            _ptr(cls_off, ctypes.c_uint16),
            _ptr(wrd_off, ctypes.c_uint64),
            _ptr(base_cls, ctypes.c_int16),
            _ptr(base_wrd, ctypes.c_int16),
            _ptr(feat_table, ctypes.c_uint16),
            _ptr(tk_k, ctypes.c_uint32),
            _ptr(ck_k, ctypes.c_uint32),
            _ptr(tv_u, ctypes.c_uint32),
            _ptr(cv_u, ctypes.c_uint16),
            _ptr(wv_u, ctypes.c_uint16),
            self.K_in, self.N_in, self.V_cls, self.V_wrd,
            self.n_layers, self.H, self.H_s2, self.use_tok_emb,
            self.n_mem_heads, self.delta_overwrite, int(local_mode), int(active_layer),
            self.in_u_sh, self.in_g_rsh, self.rec_u_rsh, self.rec_g_rsh,
            self.up_u_rsh, self.up_g_rsh, self.out_cls_rsh, self.out_wrd_rsh, self.s2_cred_rsh,
            int(batch_chunks), int(step_cls), int(step_wrd), int(step_w), int(step_g),
            int(step_tok), int(step_mem), int(wd_shift), int(wd_shift_wrd),
            _ptr(exp_lut, ctypes.c_int32), len(exp_lut),
            *w_args, *m_args, *v_args,
            self.ternary_mode, self.density_shift, self.t_min, self.t_max,
            _ptr(self.T_thr, ctypes.c_int16), _ptr(stats_arr, ctypes.c_uint64),
            self.dfa_mode, self.dfa_rsh, _ptr(self.B_cls, ctypes.c_int8),
        )
        if stats_arr is None:
            return {}
        fires = int(stats_arr[0])
        steps = int(stats_arr[1])
        dead = int(stats_arr[2])
        sum_t = int(stats_arr[3])
        end_layer = int(active_layer) if int(local_mode) == 0 else (self.n_layers - 1)
        return {
            "total_fires": fires,
            "latch_steps": steps,
            "density_pct": (100.0 * fires / steps) if steps > 0 else 0.0,
            "dead_latches": dead,
            "total_latches": (end_layer + 1) * self.H,
            "sum_T": sum_t,
            "mean_T": float(sum_t) / max(1, self.n_layers * self.H),
        }

    def export_quantized_int8(self) -> dict[str, np.ndarray]:
        out = {
            "Wuin8":  _q6_to_i8_np(self.W_u_in),
            "Wgin8":  _q6_to_i8_np(self.W_g_in),
            "Wtoku8": _q6_to_i8_np(self.W_tok_u),
            "Wtokg8": _q6_to_i8_np(self.W_tok_gb),
            "Wup8":   _q6_to_i8_np(self.W_up),
            "Wgup8":  _q6_to_i8_np(self.W_g_up),
            "Wurec8": _q6_to_i8_np(self.W_u_rec),
            "Wgrec8": _q6_to_i8_np(self.W_g_rec),
            "bu_e":   _shr_trunc_np(self.b_u, 5),
            "bg_e":   _shr_trunc_np(self.b_g, 6),
            "Wocls8": _q6_to_i8_np(self.W_out_cls),
            "Wowrd8": _q6_to_i8_np(self.W_out_wrd),
            "bc_e":   _shr_trunc_np(self.b_cls, 5),
            "bw_e":   _shr_trunc_np(self.b_wrd, 5),
            "Wmc8":   _q6_to_i8_np(self.W_mem_cls),
            "Wmw8":   _q6_to_i8_np(self.W_mem_wrd),
        }
        if self.ternary_mode == 1:
            out["T_thr"] = np.ascontiguousarray(self.T_thr, dtype=np.int16)
        return out

    def eval_stream_int8_cpu(
        self,
        ids: np.ndarray,
        feat_table: np.ndarray,
        tok_to_cls: np.ndarray,
        cls_off: np.ndarray,
        wrd_off: np.ndarray,
        reset_flags: np.ndarray | None = None,
        mem_codes=None,
        eval_layers: int | None = None,
    ):
        N = len(ids)
        q = self.export_quantized_int8()
        out_cls = np.empty((N, self.V_cls), dtype=np.int32)
        out_wrd = np.empty(int(wrd_off[-1]), dtype=np.int32)
        out_ns = np.zeros(1, dtype=np.uint64)
        tk_k = ck_k = tv_u = cv_u = wv_u = None
        if mem_codes is not None:
            tk_k, ck_k, tv_u, cv_u, wv_u = mem_codes
        el = self.n_layers if eval_layers is None else int(eval_layers)

        self.lib.eval_v30_int8_stream_c(
            N,
            _ptr(ids, ctypes.c_uint16),
            _ptr(reset_flags, ctypes.c_uint8),
            _ptr(feat_table, ctypes.c_uint16),
            _ptr(tk_k, ctypes.c_uint32),
            _ptr(ck_k, ctypes.c_uint32),
            _ptr(tv_u, ctypes.c_uint32),
            _ptr(cv_u, ctypes.c_uint16),
            _ptr(wv_u, ctypes.c_uint16),
            _ptr(tok_to_cls, ctypes.c_uint8),
            _ptr(cls_off, ctypes.c_uint16),
            _ptr(wrd_off, ctypes.c_uint64),
            self.K_in, self.N_in, self.V_cls, self.V_wrd,
            self.n_layers, el, self.H, self.H_s2, self.use_tok_emb,
            self.n_mem_heads, self.delta_overwrite,
            self.in_u_sh, self.in_g_rsh, self.rec_u_rsh, self.rec_g_rsh,
            self.up_u_rsh, self.up_g_rsh, self.out_cls_rsh, self.out_wrd_rsh,
            _ptr(q["Wuin8"], ctypes.c_int8),  _ptr(q["Wgin8"], ctypes.c_int8),
            _ptr(q["Wtoku8"], ctypes.c_int8), _ptr(q["Wtokg8"], ctypes.c_int8),
            _ptr(q["Wup8"], ctypes.c_int8),   _ptr(q["Wgup8"], ctypes.c_int8),
            _ptr(q["Wurec8"], ctypes.c_int8), _ptr(q["Wgrec8"], ctypes.c_int8),
            _ptr(q["bu_e"], ctypes.c_int32),  _ptr(q["bg_e"], ctypes.c_int32),
            _ptr(q["Wocls8"], ctypes.c_int8), _ptr(q["Wowrd8"], ctypes.c_int8),
            _ptr(q["bc_e"], ctypes.c_int32),  _ptr(q["bw_e"], ctypes.c_int32),
            _ptr(q["Wmc8"], ctypes.c_int8),   _ptr(q["Wmw8"], ctypes.c_int8),
            _ptr(out_cls, ctypes.c_int32),
            _ptr(out_wrd, ctypes.c_int32),
            _ptr(out_ns, ctypes.c_uint64),
            self.ternary_mode, self.density_shift, _ptr(self.T_thr, ctypes.c_int16),
        )
        us_tok = float(out_ns[0]) / (1000.0 * max(1, N - 1))
        return out_cls, out_wrd, us_tok


def eval_bpb_from_logits(
    out_cls: np.ndarray,
    out_wrd: np.ndarray,
    ids: np.ndarray,
    val_bytes: int,
    tok_to_cls: np.ndarray,
    tok_to_loc: np.ndarray,
    cls_sizes: np.ndarray,
    wrd_off: np.ndarray,
    base_cls: np.ndarray | None = None,
    base_wrd: np.ndarray | None = None,
) -> dict[str, float]:
    import torch
    import torch.nn.functional as F

    sc_c_np = out_cls[1:].astype(np.int32)
    if base_cls is not None:
        sc_c_np = sc_c_np + base_cls[1:].astype(np.int32)
    sc_c = torch.from_numpy(sc_c_np.astype(np.float32))
    y_c_np = tok_to_cls[ids[1:]]
    y_m_np = tok_to_loc[ids[1:]]
    y_c_t = torch.from_numpy(y_c_np.astype(np.int64))
    pred_c = sc_c.argmax(dim=-1).numpy()

    cls_nats_96 = F.cross_entropy(sc_c / 96.0, y_c_t, reduction="sum").item()
    best_c_nats = cls_nats_96
    for tc in (72.0, 84.0, 96.0, 108.0, 120.0, 144.0):
        nv = F.cross_entropy(sc_c / tc, y_c_t, reduction="sum").item()
        if nv < best_c_nats:
            best_c_nats = nv

    sc_w_flat = out_wrd.astype(np.int32)
    if base_wrd is not None:
        sc_w_flat = sc_w_flat + base_wrd.astype(np.int32)
    mc_np = cls_sizes[y_c_np]
    multi_idx = np.nonzero(mc_np > 1)[0]
    max_mc = int(cls_sizes.max())
    w_mat = np.full((len(multi_idx), max_mc), -1e9, dtype=np.float32)
    w_tgt = np.empty(len(multi_idx), dtype=np.int64)
    for ri, k in enumerate(multi_idx):
        t = int(k) + 1
        mc = int(mc_np[k])
        off0 = int(wrd_off[t])
        w_mat[ri, :mc] = sc_w_flat[off0 : off0 + mc]
        w_tgt[ri] = int(y_m_np[k])
    w_t = torch.from_numpy(w_mat)
    wt_t = torch.from_numpy(w_tgt)
    wrd_nats_96 = F.cross_entropy(w_t / 96.0, wt_t, reduction="sum").item() if len(multi_idx) else 0.0
    best_w_nats = wrd_nats_96
    if len(multi_idx):
        for tw in (72.0, 84.0, 96.0, 108.0, 120.0, 144.0):
            nv = F.cross_entropy(w_t / tw, wt_t, reduction="sum").item()
            if nv < best_w_nats:
                best_w_nats = nv

    cls_hit = (pred_c == y_c_np)
    wrd_ok = np.ones(len(y_c_np), dtype=bool)
    if len(multi_idx):
        wrd_ok[multi_idx] = (w_t.argmax(dim=-1).numpy() == w_tgt)
    top1 = 100.0 * float(np.mean(cls_hit & wrd_ok))
    denom = float(val_bytes) * math.log(2.0)
    return {
        "bpb_cal": (best_c_nats + best_w_nats) / denom,
        "cls_bpb": best_c_nats / denom,
        "wrd_bpb": best_w_nats / denom,
        "bpb_nat96": (cls_nats_96 + wrd_nats_96) / denom,
        "top1": top1,
    }


def run_wt2_cpu_ablations(
    train_toks: int = 400_000,
    epochs: int = 2,
    part: str = "all",
    t_init: int | None = None,
    t_min: int = 2,
    t_max: int = 248,
    shift_adj: int | None = None,
) -> None:
    """
    Fast CPU proof-of-concept ablation suite on WikiText-2 (100% solo, 0 n-gram clauses!):
      1. Bank-Gated Presynaptic Int-eProp parity vs v29 Solo-Q4+Tok (2.0612 BPB)
      2. Isolated Bipolar-Delta Fast-Weight Memory: 0H / 4H (8KB) / 8H (16KB) / 16H (32KB) / 16H-Hebbian
      3. Equal-Byte Width vs Local-Loss Depth: 1L-Wide (H=512, H_s2=256) vs 4L (H=256, H_s2=128)
         across greedy_freeze (0), simul_cascade (1), and simul_joint (2)
    """
    from wt_bpe8192 import get_wikitext2_bpe8192
    from tsetlin_lm_v15_factorized import EXP_LUT_NP
    from tsetlin_lm_v26_prose_bridge import build_chunks_from_boundaries
    from tsetlin_lm_v27_stage2_steering import build_mh_lex_bloom_table

    print("=" * 78)
    print(f"[v30] WT2 Solo CPU Proof-of-Concept Ablations ({train_toks:,} train toks, {epochs} ep, 0 clauses)")
    print("=" * 78)

    lib = load_v30_kernel()
    b2 = get_wikitext2_bpe8192()
    tr_ids = np.ascontiguousarray(b2["train_full_ids"], dtype=np.uint16)
    va_sub = np.ascontiguousarray(b2["val_100k_ids"], dtype=np.uint16)
    va_bytes = int(b2["val_100k_bytes"])
    V = len(b2["vocab"])
    tr_sub = np.ascontiguousarray(tr_ids[:train_toks], dtype=np.uint16)

    pr_npz = np.load("/tmp/v24_wt2_prep.npz")
    tok_to_cls = np.ascontiguousarray(pr_npz["tok_to_cls"], dtype=np.uint8)
    tok_to_loc = np.ascontiguousarray(pr_npz["tok_to_loc"], dtype=np.uint8)
    cls_sizes = np.ascontiguousarray(pr_npz["cls_sizes"], dtype=np.uint16)
    cls_off = np.ascontiguousarray(pr_npz["cls_off"], dtype=np.uint16)
    cls_members = np.ascontiguousarray(pr_npz["cls_members"], dtype=np.uint16)
    mh_bits = pr_npz["mh_bits"]
    is_glue = pr_npz["is_glue"]
    nl_id = int(pr_npz["nl_id_arr"][0])

    feat_table = np.ascontiguousarray(build_mh_lex_bloom_table(mh_bits, is_glue), dtype=np.uint16)
    N_in, K_in = 512, feat_table.shape[1]
    mem_codes = build_v30_delta_mem_codes(V, tok_to_cls, cls_members, seed=3001)

    tr_reset = np.zeros(len(tr_sub), dtype=np.uint8)
    tr_reset[2:] = ((tr_sub[1:-1] == nl_id) & (tr_sub[:-2] == nl_id)).astype(np.uint8)
    va_reset = np.zeros(len(va_sub), dtype=np.uint8)
    va_reset[2:] = ((va_sub[1:-1] == nl_id) & (va_sub[:-2] == nl_id)).astype(np.uint8)

    chunk_off = np.ascontiguousarray(build_chunks_from_boundaries(len(tr_sub), tr_reset, chunk_len=128), dtype=np.int32)
    nc = len(chunk_off) - 1

    va_wl = cls_sizes[tok_to_cls[va_sub]].astype(np.uint64)
    va_wo = np.zeros(len(va_sub) + 1, dtype=np.uint64)
    va_wo[1:] = np.cumsum(va_wl)

    def _run_cfg(
        name, n_layers, H, H_s2, n_mem_heads, delta_ow, local_mode,
        ep_override=None, ternary_mode=0, density_shift=2, cfg_shift_adj=None,
    ):
        mod = V30DeepCompositionalModule(
            lib, N_in=N_in, K_in=K_in, V_cls=256, V_wrd=V,
            n_layers=n_layers, H=H, H_s2=H_s2, use_tok_emb=1,
            n_mem_heads=n_mem_heads, delta_overwrite=delta_ow, seed=3000,
            ternary_mode=ternary_mode, density_shift=density_shift,
            t_init=t_init, t_min=t_min, t_max=t_max,
            shift_adj=shift_adj if cfg_shift_adj is None else cfg_shift_adj,
        )
        t0 = time.time()
        n_ep = epochs if ep_override is None else ep_override
        last_st = {}
        if local_mode == 0 and n_layers > 1:
            for al in range(n_layers):
                ep_l = 2 if al == 0 else 1
                for ep in range(ep_l):
                    div = 1 if ep == 0 else 3
                    cord = np.ascontiguousarray(np.random.default_rng(3100 + al * 17 + ep).permutation(nc), dtype=np.int32)
                    last_st = mod.train_epoch_cpu(
                        chunk_off, cord, tr_sub, tok_to_cls, tok_to_loc, cls_off, None, None, None,
                        feat_table, EXP_LUT_NP, mem_codes=mem_codes, local_mode=0, active_layer=al,
                        batch_chunks=16, step_cls=30 // div, step_wrd=30 // div,
                        step_w=28 // div, step_g=16 // div, step_tok=28 // div, step_mem=24 // div,
                    )
        else:
            for ep in range(n_ep):
                div = 1 if ep == 0 else (3 if n_ep == 2 else (2 if ep == 1 else 4))
                cord = np.ascontiguousarray(np.random.default_rng(3100 + ep * 31).permutation(nc), dtype=np.int32)
                last_st = mod.train_epoch_cpu(
                    chunk_off, cord, tr_sub, tok_to_cls, tok_to_loc, cls_off, None, None, None,
                    feat_table, EXP_LUT_NP, mem_codes=mem_codes, local_mode=local_mode, active_layer=0,
                    batch_chunks=16, step_cls=max(2, 30 // div), step_wrd=max(2, 30 // div),
                    step_w=max(2, 28 // div), step_g=max(2, 16 // div),
                    step_tok=max(2, 28 // div), step_mem=max(2, 24 // div),
                )
        tr_s = time.time() - t0
        oc, ow, us_tok = mod.eval_stream_int8_cpu(
            va_sub, feat_table, tok_to_cls, cls_off, va_wo, reset_flags=va_reset, mem_codes=mem_codes,
        )
        ev = eval_bpb_from_logits(oc, ow, va_sub, va_bytes, tok_to_cls, tok_to_loc, cls_sizes, va_wo)
        mb = mod.footprint_bytes(include_fixed_tables=False) / (1024.0 * 1024.0)
        st_txt = ""
        if last_st:
            sh_str = f"{mod.rec_u_rsh}/{mod.up_u_rsh}/{mod.out_cls_rsh}/{mod.out_wrd_rsh}"
            st_txt = (
                f" | dens={last_st['density_pct']:5.1f}% dead={last_st['dead_latches']}/{last_st['total_latches']}"
                f" meanT={last_st['mean_T']:5.1f} sh={sh_str}"
            )
        print(
            f"  {name:38s} | {mb:5.2f} MB | BPB={ev['bpb_cal']:.4f} "
            f"(nat96={ev['bpb_nat96']:.4f}, Cls {ev['cls_bpb']:.4f} + Wrd {ev['wrd_bpb']:.4f}) | "
            f"T1={ev['top1']:5.2f}% | {us_tok:5.1f} us/tok | tr={tr_s:5.1f}s{st_txt}",
            flush=True,
        )
        return ev, mod, last_st

    if part in ("A", "all"):
        print("\n--- [A] Leaky int8 Presynaptic Int-eProp & Bipolar-Delta Mode Isolation (L=1, H=256, H_s2=64) ---")
        print("  (Reference v29 Solo-Q4+Tok 2ep on exact same 400k WT2 split: BPB=2.0612, 2.89 MB)")
        _run_cfg("v30-1L-H256 (0H, 0KB SRAM)",         1, 256, 64,  0, 2, 2)
        _run_cfg("v30-1L-H256 (4H, 8KB Hybrid-D)",     1, 256, 64,  4, 2, 2)
        _run_cfg("v30-1L-H256 (8H, 16KB Hybrid-D)",    1, 256, 64,  8, 2, 2)
        _run_cfg("v30-1L-H256 (16H, 32KB Hard-Delta)", 1, 256, 64, 16, 1, 2)
        _run_cfg("v30-1L-H256 (16H, 32KB Hebbian)",    1, 256, 64, 16, 0, 2)
        _run_cfg("v30-1L-H256 (16H, 32KB Hybrid-D)",   1, 256, 64, 16, 2, 2)

    if part in ("B", "all"):
        print("\n--- [B] Equal-Byte Width vs Local-Loss Depth (~6.5 MB weights, 16H Hybrid-Delta) ---")
        _run_cfg("v30-1L-Wide  (H=512, Hs2=256)",      1, 512, 256, 16, 2, 2)
        _run_cfg("v30-4L-Greed (H=256, Hs2=128)",      4, 256, 128, 16, 2, 0)
        _run_cfg("v30-4L-Casc  (H=256, Hs2=128)",      4, 256, 128, 16, 2, 1)
        _run_cfg("v30-4L-Joint (H=256, Hs2=128)",      4, 256, 128, 16, 2, 2)

    if part in ("v31", "all"):
        print(f"\n--- [v31] Phase 1 Ternary-Latch Ablation (2L-Joint, H=512, Hs2=128, 16H Hybrid-D, T=[{t_min},{t_max}]) ---")
        print("  (t_init=%s, shift_adj=%s; sh = rec_u/up_u/out_cls/out_wrd)" % (str(t_init), str(shift_adj)))
        _run_cfg("v30-2L-Joint  int4 [-7,+7] (ctrl)",   2, 512, 128, 16, 2, 2, ternary_mode=0, density_shift=2)
        _run_cfg("v31-2L-Joint  DB-STE   50.0% (s=1)",  2, 512, 128, 16, 2, 2, ternary_mode=1, density_shift=1)
        _run_cfg("v31-2L-Joint  DB-STE   25.0% (s=2)",  2, 512, 128, 16, 2, 2, ternary_mode=1, density_shift=2)
        _run_cfg("v31-2L-Joint  DB-STE   12.5% (s=3)",  2, 512, 128, 16, 2, 2, ternary_mode=1, density_shift=3)
        _run_cfg("v31-2L-Joint  k-WTA    12.5% (s=3)",  2, 512, 128, 16, 2, 2, ternary_mode=2, density_shift=3)


def main() -> None:
    p = argparse.ArgumentParser(description="v30/v31 Deep Local-Loss Compositional Tsetlin WT2 CPU Ablations")
    p.add_argument("--train-toks", type=int, default=400_000)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--part", default="all", choices=["A", "B", "v31", "all"])
    p.add_argument("--t-init", type=int, default=None)
    p.add_argument("--t-min", type=int, default=2)
    p.add_argument("--t-max", type=int, default=248)
    p.add_argument("--shift-adj", type=int, default=None, help="Override v31 right-shift reduction (default: 2 for s<=2, 3 for s>=3)")
    args = p.parse_args()
    run_wt2_cpu_ablations(
        train_toks=args.train_toks, epochs=args.epochs, part=args.part,
        t_init=args.t_init, t_min=args.t_min, t_max=args.t_max, shift_adj=args.shift_adj,
    )


if __name__ == "__main__":
    main()
