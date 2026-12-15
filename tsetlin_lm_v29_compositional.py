#!/usr/bin/env python3
"""
tsetlin_lm_v29_compositional.py

Pure-Integer, Zero-Float, Zero-BPTT Deep Compositional Tsetlin Architecture (`v29`)
Controlled Ablation Suite on WikiText-2 (V = 8,192 WordBoundaryBPE, 2.70M train / Val-100KB).

Tests:
  1. `v29` Compositional Upgrades (both Fused on frozen `v20` Full & Standalone `Solo` with 0 clauses):
     - `v29-Ref`  : Exact `v27-D` parity (`H1=256 4x64, H1_s2=64, MH+Lex`)
     - `v29-A`    : `+TokEmb` (collision-free learned per-token `int8` embeddings `W1_tok_u[V,256]`
                    + 4-bank retention gates `W1_tok_gb[V,4]`, sparse token-triggered L1-Adam)
     - `v29-B`    : `+L2 Ternary SwiGLU` (`H2=256, H2_s2=128, h2 in {-1, 0, +1}`, zero multiplies)
     - `v29-C`    : `+L2 int4 SwiGLU` (`H2=256, H2_s2=128, h2 in {-7..+7}`, 4-bit gated integer SwiGLU)
     - `v29-D`    : `+Bipolar-Delta Mem` (`4x32x32` 8 KB SRAM Zero-Float Fast-Weight Delta Memory
                    + 1-cycle XNOR-POPCNT direct induction readout + 128-bit L2 recall feed)
     - `v29-Solo` : Standalone (`solo_mode=1`, ZERO `v20` n-gram clauses!) pure-integer LM
  2. `v28` GPU Pass-1 Hogwild Diagnosis & Fix Simulation on WT2:
     - Compares `WAVE=65536` un-averaged Hogwild updates vs Synchronous Mini-Batch `WAVE=2048`
       with Hot-Clause (`cid < 4096`) / Bias / MH exact averaging + L1 shrinkage.

All compute kernels are 100% pure integer (0 FP instructions verified via `objdump -d`).
"""

import argparse
import ctypes
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from wt_bpe8192 import FastHeapBPE, get_wikitext2_bpe8192
from tsetlin_lm_v15_factorized import EXP_LUT_NP, compute_exact_chain_rule_bpb
from tsetlin_lm_v20_unified import build_ht, load_v20_kernel
from tsetlin_lm_v26_prose_bridge import build_chunks_from_boundaries
from tsetlin_lm_v27_stage2_steering import (
    _q8,
    _q8_gate,
    build_mh_lex_bloom_table,
    extract_stage12_base_for_v20,
    load_v27_kernel,
)

ROOT = Path(__file__).resolve().parent
V29_C_SRC = ROOT / "tsetlin_v29_deep_kernel.c"
V29_SO = Path("/tmp/libtsetlin_v29.so")


def load_v29_kernel() -> ctypes.CDLL:
    if (not V29_SO.exists()) or (V29_C_SRC.stat().st_mtime > V29_SO.stat().st_mtime):
        cmd = [
            "gcc", "-O3", "-march=native", "-fopenmp", "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC", "-o", str(V29_SO), str(V29_C_SRC),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(V29_SO))

    p_i8  = ctypes.POINTER(ctypes.c_int8)
    p_u8  = ctypes.POINTER(ctypes.c_uint8)
    p_i16 = ctypes.POINTER(ctypes.c_int16)
    p_u16 = ctypes.POINTER(ctypes.c_uint16)
    p_i32 = ctypes.POINTER(ctypes.c_int32)
    p_u32 = ctypes.POINTER(ctypes.c_uint32)
    p_u64 = ctypes.POINTER(ctypes.c_uint64)
    c_i32 = ctypes.c_int32

    lib.train_v29_deep_epoch_c.argtypes = [
        c_i32, p_i32, p_i32, p_u16, p_u8, p_u8, p_u16, p_u64,
        p_i16, p_i16, p_u16, p_u32, p_u32, p_u16, p_u16,
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        p_i32, c_i32,
        # Trainable weights (20)
        p_i16, p_i16, p_i16, p_i16, p_i32, p_i32,
        p_i16, p_i16, p_i16, p_i16, p_i32, p_i32,
        p_i16, p_i32, p_i16, p_i16, p_i32, p_i16,
        p_i16, p_i16,
        # M buffers (20)
        p_i32, p_i32, p_i32, p_i32, p_i32, p_i32,
        p_i32, p_i32, p_i32, p_i32, p_i32, p_i32,
        p_i32, p_i32, p_i32, p_i32, p_i32, p_i32,
        p_i32, p_i32,
        # V buffers (20)
        p_i32, p_i32, p_i32, p_i32, p_i32, p_i32,
        p_i32, p_i32, p_i32, p_i32, p_i32, p_i32,
        p_i32, p_i32, p_i32, p_i32, p_i32, p_i32,
        p_i32, p_i32,
    ]
    lib.train_v29_deep_epoch_c.restype = None

    lib.eval_v29_int8_stream_c.argtypes = [
        c_i32, p_u16, p_u8, p_u16, p_u32, p_u32, p_u16, p_u16,
        p_u8, p_u16, p_u64,
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        p_i8, p_i8, p_i8, p_i8, p_i32, p_i32,
        p_i8, p_i8, p_i8, p_i8, p_i32, p_i32,
        p_i8, p_i32, p_i8, p_i8, p_i32, p_i8,
        p_i8, p_i8,
        p_i32, p_i32, p_u64,
    ]
    lib.eval_v29_int8_stream_c.restype = None
    return lib


def _ptr(arr, ctype):
    if arr is None:
        return ctypes.POINTER(ctype)()
    return arr.ctypes.data_as(ctypes.POINTER(ctype))


def _q6_to_i8_np(w16: np.ndarray) -> np.ndarray:
    x = w16.astype(np.int32)
    v = (x + 32 + (x >> 31)) >> 6
    return np.clip(v, -127, 127).astype(np.int8)


def build_delta_mem_codes(V: int, tok_to_cls: np.ndarray, cls_members: np.ndarray, seed: int = 2901):
    """
    Deterministic zero-supervision balanced 32-bit bipolar codes for Bipolar-Delta Fast-Weight Memory:
      - `tok_key_u32[V]` : balanced 32-bit key hash per token (16 ones, 16 zeros -> near-orthogonal)
      - `cls_val_u16[256]`: balanced 16-bit code per concept class (8 ones, 8 zeros)
      - `wrd_val_u16[V]`  : balanced 16-bit code per word slot (in cls-packed order!)
      - `tok_val_u32[V]`  : `(cls_val_u16[tok_to_cls[v]] << 16) | wrd_val_u16_by_tok[v]`
    """
    rng = np.random.default_rng(seed)

    def _bal_u32(n):
        out = np.zeros(n, dtype=np.uint32)
        for i in range(n):
            bits = rng.choice(32, size=16, replace=False)
            m = np.uint32(0)
            for b in bits:
                m |= np.uint32(1 << int(b))
            out[i] = m
        return out

    def _bal_u16(n):
        out = np.zeros(n, dtype=np.uint16)
        for i in range(n):
            bits = rng.choice(16, size=8, replace=False)
            m = np.uint16(0)
            for b in bits:
                m |= np.uint16(1 << int(b))
            out[i] = m
        return out

    tok_key_u32 = _bal_u32(V)
    cls_val_u16 = _bal_u16(256)
    wrd_val_u16 = _bal_u16(V)  # indexed by cls-packed slot `coff + m`
    tok_val_u32 = np.zeros(V, dtype=np.uint32)
    for slot in range(V):
        tok = int(cls_members[slot])
        c = int(tok_to_cls[tok])
        tok_val_u32[tok] = (np.uint32(cls_val_u16[c]) << np.uint32(16)) | np.uint32(wrd_val_u16[slot])
    return (
        np.ascontiguousarray(tok_key_u32, dtype=np.uint32),
        np.ascontiguousarray(tok_val_u32, dtype=np.uint32),
        np.ascontiguousarray(cls_val_u16, dtype=np.uint16),
        np.ascontiguousarray(wrd_val_u16, dtype=np.uint16),
    )


class V29CompositionalModule:
    """Pure-Integer, Zero-Float, Zero-BPTT Deep Compositional Tsetlin Module (`v29`)."""

    def __init__(
        self,
        lib,
        N_in: int = 512,
        K_in: int = 10,
        V_cls: int = 256,
        V_wrd: int = 8192,
        H1: int = 256,
        H2: int = 0,
        H1_s2: int = 64,
        H2_s2: int = 0,
        use_tok_emb: int = 0,
        use_delta_mem: int = 0,
        l2_act_mode: int = 0,
        l1_act_mode: int = 0,
        solo_mode: int = 0,
        seed: int = 2900,
    ):
        self.lib = lib
        self.N_in = N_in
        self.K_in = K_in
        self.V_cls = V_cls
        self.V_wrd = V_wrd
        self.H1 = H1
        self.Hg = H1 // 4
        self.H2 = H2
        self.H1_s2 = H1_s2
        self.H2_s2 = H2_s2 if H2 > 0 else 0
        self.use_tok_emb = int(use_tok_emb)
        self.use_delta_mem = int(use_delta_mem)
        self.l1_act_mode = int(l1_act_mode)
        self.l2_act_mode = int(l2_act_mode)
        self.act_flags = ((self.l1_act_mode & 1) << 1) | (self.l2_act_mode & 1)
        self.solo_mode = int(solo_mode)
        self.D_z = H1 + (128 if self.use_delta_mem else 0)

        # Exact scale-invariant integer shifts (bit-exact v27 parity for L1!)
        self.in_u_sh = 1 if K_in >= 6 else 2
        self.in_g_rsh = 1 if K_in >= 6 else 0
        self.rec_u_sh = 1 if self.Hg <= 64 else 0
        self.rec_g_rsh = 1 if self.Hg <= 64 else 2
        self.out_cls_rsh = 0 if H1 <= 64 else (1 if H1 <= 128 else 2)
        self.out_wrd_rsh = 0 if H1_s2 <= 64 else 1
        self.l2_in_rsh = 4 if self.D_z <= 256 else 5
        self.l2_out_cls_rsh = 2 if H2 <= 256 else 3
        self.l2_out_wrd_rsh = 1 if self.H2_s2 <= 128 else 2
        self.s2_cred_rsh = 6

        rng = np.random.default_rng(seed)

        # L1 block-recurrent weights (exact v27 initialization!)
        in_rng = 1024 if K_in >= 6 else 1536
        self.W1_u_in  = np.ascontiguousarray(rng.integers(-in_rng, in_rng + 1, size=(N_in, H1), dtype=np.int16))
        self.W1_g_in  = np.ascontiguousarray(rng.integers(-512, 513, size=(N_in, H1), dtype=np.int16))
        self.W1_u_rec = np.ascontiguousarray(rng.integers(-512, 513, size=(H1, self.Hg), dtype=np.int16))
        self.W1_g_rec = np.ascontiguousarray(rng.integers(-256, 257, size=(H1, self.Hg), dtype=np.int16))
        self.b1_u     = np.zeros(H1, dtype=np.int32)
        b1_g = np.zeros(H1, dtype=np.int32)
        # Exact v27 multi-timescale hold-gate bias init across the 4 recurrent banks
        for j in range(0, 64):    b1_g[j] = int((4 + (j * 8) // 64) * 64)
        for j in range(64, 128):  b1_g[j] = int((20 + ((j - 64) * 12) // 64) * 64)
        for j in range(128, 192): b1_g[j] = int((36 + ((j - 128) * 12) // 64) * 64)
        for j in range(192, 208): b1_g[j] = 24 * 64
        for j in range(208, 224): b1_g[j] = 38 * 64
        for j in range(224, 240): b1_g[j] = 46 * 64
        for j in range(240, 256): b1_g[j] = 54 * 64
        self.b1_g = np.ascontiguousarray(b1_g, dtype=np.int32)

        # Upgrade 1: Collision-free learned per-token int8 embeddings + 4-bank gates
        if self.use_tok_emb:
            self.W1_tok_u  = np.zeros((V_wrd, H1), dtype=np.int16)
            self.W1_tok_gb = np.zeros((V_wrd, 4), dtype=np.int16)
        else:
            self.W1_tok_u  = np.zeros((1,), dtype=np.int16)
            self.W1_tok_gb = np.zeros((1,), dtype=np.int16)

        # Upgrade 3: Layer-2 Cross-Bank Gated SwiGLU-Boolean Composition
        if self.H2 > 0:
            self.W2_u     = np.ascontiguousarray(rng.integers(-512, 513, size=(self.D_z, H2), dtype=np.int16))
            self.W2_g     = np.ascontiguousarray(rng.integers(-384, 385, size=(self.D_z, H2), dtype=np.int16))
            self.b2_u     = np.zeros(H2, dtype=np.int32)
            self.b2_g     = np.full(H2, 512, dtype=np.int32)
            # Small symmetric readout init so top-down Int-TP flows into L2 & L1 from Step 1!
            self.W_l2_cls = np.ascontiguousarray(rng.integers(-128, 129, size=(H2, V_cls), dtype=np.int16))
            self.W_l2_wrd = np.ascontiguousarray(rng.integers(-96, 97, size=(max(1, self.H2_s2), V_wrd), dtype=np.int16)) if self.H2_s2 > 0 else np.zeros((1,), dtype=np.int16)
        else:
            self.W2_u = self.W2_g = self.W_l2_cls = self.W_l2_wrd = np.zeros((1,), dtype=np.int16)
            self.b2_u = self.b2_g = np.zeros((1,), dtype=np.int32)

        # Stage-1 & Stage-2 Skip Readouts (exact v27 small symmetric init for instant Int-TP!)
        self.W_s1_cls = np.ascontiguousarray(rng.integers(-128, 129, size=(H1, V_cls), dtype=np.int16))
        self.b_cls    = np.zeros(V_cls, dtype=np.int32)
        self.W_s1_wrd = np.ascontiguousarray(rng.integers(-96, 97, size=(max(1, H1_s2), V_wrd), dtype=np.int16)) if H1_s2 > 0 else np.zeros((1,), dtype=np.int16)
        self.b_wrd    = np.zeros(V_wrd, dtype=np.int32)

        # Direct XNOR-POPCNT readout weights for Bipolar-Delta Memory (4 heads each)
        self.W_mem_cls = np.zeros(4, dtype=np.int16)
        self.W_mem_wrd = np.zeros(4, dtype=np.int16)

        # Pure-integer L1-Adam optimizer states
        self._init_opt()

    def _init_opt(self):
        self.M = {}
        self.V = {}
        for name in (
            "W1_u_in", "W1_g_in", "W1_u_rec", "W1_g_rec", "b1_u", "b1_g",
            "W1_tok_u", "W1_tok_gb", "W2_u", "W2_g", "b2_u", "b2_g",
            "W_s1_cls", "b_cls", "W_l2_cls", "W_s1_wrd", "b_wrd", "W_l2_wrd",
            "W_mem_cls", "W_mem_wrd",
        ):
            arr = getattr(self, name)
            self.M[name] = np.zeros(arr.shape, dtype=np.int32)
            self.V[name] = np.zeros(arr.shape, dtype=np.int32)

    def save_ckpt(self, path: str, ep_done: int):
        d = {"ep_done": np.array([ep_done], dtype=np.int32)}
        for name in self.M:
            d[f"W__{name}"] = getattr(self, name)
            d[f"M__{name}"] = self.M[name]
            d[f"V__{name}"] = self.V[name]
        np.savez(path, **d)

    def load_ckpt(self, path: str) -> int:
        d = np.load(path)
        for name in self.M:
            getattr(self, name)[:] = d[f"W__{name}"]
            self.M[name][:] = d[f"M__{name}"]
            self.V[name][:] = d[f"V__{name}"]
        return int(d["ep_done"][0])

    def footprint_kb(self) -> float:
        """Exact bit-packed int8 inference footprint in KB (every single weight & bias billed!)."""
        b = 0
        # L1 int8 weights + int16/int32 biases
        b += self.N_in * self.H1 * 2 + self.H1 * self.Hg * 2 + self.H1 * 4
        # Stage-1 readout
        b += self.H1 * self.V_cls + self.V_cls * 2
        if self.H1_s2 > 0:
            b += self.H1_s2 * self.V_wrd + self.V_wrd * 2
        if self.use_tok_emb:
            b += self.V_wrd * self.H1 + self.V_wrd * 4
        if self.H2 > 0:
            b += self.D_z * self.H2 * 2 + self.H2 * 4 + self.H2 * self.V_cls
            if self.H2_s2 > 0:
                b += self.H2_s2 * self.V_wrd
        if self.use_delta_mem:
            b += self.V_wrd * 8 + 8
        return b / 1024.0

    def train_epoch(
        self,
        tr_ids, tr_chunks, tok_to_cls, tok_to_loc, cls_off, wrd_off,
        base_cls, base_wrd, feat_table, tok_key_u32, tok_val_u32, cls_val_u16, wrd_val_u16,
        ep: int = 0, total_ep: int = 2, batch_chunks: int = 16, seed: int = 100,
    ):
        n_chunks = len(tr_chunks) - 1
        rng = np.random.default_rng(seed + ep * 17)
        order = np.ascontiguousarray(rng.permutation(n_chunks).astype(np.int32))

        # Exact v27 Q6 L1-Adam step schedule (solo mode gets 2.5x larger readout step to learn from scratch!)
        div = 1 if ep == 0 else (3 if total_ep == 2 else (2 if ep == 1 else 4))
        solo_mul = 3 if self.solo_mode else 1
        step_cls = max(2, (10 * solo_mul) // div)
        step_wrd = max(2, (10 * solo_mul) // div)
        step_w1  = max(2, (14 * (2 if self.solo_mode else 1)) // div)
        step_g1  = max(2, (8 * (2 if self.solo_mode else 1)) // div)
        step_tok = max(2, (14 * (2 if self.solo_mode else 1)) // div)
        step_l2  = max(2, (14 * (2 if self.solo_mode else 1)) // div)

        t0 = time.time()
        self.lib.train_v29_deep_epoch_c(
            n_chunks,
            _ptr(tr_chunks, ctypes.c_int32),
            _ptr(order, ctypes.c_int32),
            _ptr(tr_ids, ctypes.c_uint16),
            _ptr(tok_to_cls, ctypes.c_uint8),
            _ptr(tok_to_loc, ctypes.c_uint8),
            _ptr(cls_off, ctypes.c_uint16),
            _ptr(wrd_off, ctypes.c_uint64),
            _ptr(None if self.solo_mode else base_cls, ctypes.c_int16),
            _ptr(None if self.solo_mode else base_wrd, ctypes.c_int16),
            _ptr(feat_table, ctypes.c_uint16),
            _ptr(tok_key_u32 if self.use_delta_mem else None, ctypes.c_uint32),
            _ptr(tok_val_u32 if self.use_delta_mem else None, ctypes.c_uint32),
            _ptr(cls_val_u16 if self.use_delta_mem else None, ctypes.c_uint16),
            _ptr(wrd_val_u16 if self.use_delta_mem else None, ctypes.c_uint16),
            self.K_in, self.N_in, self.V_cls, self.V_wrd,
            self.H1, self.H2, self.H1_s2, self.H2_s2,
            self.use_tok_emb, self.use_delta_mem, self.act_flags, self.solo_mode,
            self.in_u_sh, self.in_g_rsh, self.rec_u_sh, self.rec_g_rsh,
            self.out_cls_rsh, self.out_wrd_rsh,
            self.l2_in_rsh, self.l2_out_cls_rsh, self.l2_out_wrd_rsh, self.s2_cred_rsh,
            batch_chunks,
            step_cls, step_wrd, step_w1, step_g1, step_tok, step_l2,
            256, 10, 9,
            _ptr(EXP_LUT_NP, ctypes.c_int32), len(EXP_LUT_NP),
            # Weights (20)
            _ptr(self.W1_u_in, ctypes.c_int16), _ptr(self.W1_g_in, ctypes.c_int16),
            _ptr(self.W1_u_rec, ctypes.c_int16), _ptr(self.W1_g_rec, ctypes.c_int16),
            _ptr(self.b1_u, ctypes.c_int32), _ptr(self.b1_g, ctypes.c_int32),
            _ptr(self.W1_tok_u, ctypes.c_int16), _ptr(self.W1_tok_gb, ctypes.c_int16),
            _ptr(self.W2_u, ctypes.c_int16), _ptr(self.W2_g, ctypes.c_int16),
            _ptr(self.b2_u, ctypes.c_int32), _ptr(self.b2_g, ctypes.c_int32),
            _ptr(self.W_s1_cls, ctypes.c_int16), _ptr(self.b_cls, ctypes.c_int32),
            _ptr(self.W_l2_cls, ctypes.c_int16),
            _ptr(self.W_s1_wrd, ctypes.c_int16), _ptr(self.b_wrd, ctypes.c_int32),
            _ptr(self.W_l2_wrd, ctypes.c_int16),
            _ptr(self.W_mem_cls, ctypes.c_int16), _ptr(self.W_mem_wrd, ctypes.c_int16),
            # M (20)
            _ptr(self.M["W1_u_in"], ctypes.c_int32), _ptr(self.M["W1_g_in"], ctypes.c_int32),
            _ptr(self.M["W1_u_rec"], ctypes.c_int32), _ptr(self.M["W1_g_rec"], ctypes.c_int32),
            _ptr(self.M["b1_u"], ctypes.c_int32), _ptr(self.M["b1_g"], ctypes.c_int32),
            _ptr(self.M["W1_tok_u"], ctypes.c_int32), _ptr(self.M["W1_tok_gb"], ctypes.c_int32),
            _ptr(self.M["W2_u"], ctypes.c_int32), _ptr(self.M["W2_g"], ctypes.c_int32),
            _ptr(self.M["b2_u"], ctypes.c_int32), _ptr(self.M["b2_g"], ctypes.c_int32),
            _ptr(self.M["W_s1_cls"], ctypes.c_int32), _ptr(self.M["b_cls"], ctypes.c_int32),
            _ptr(self.M["W_l2_cls"], ctypes.c_int32),
            _ptr(self.M["W_s1_wrd"], ctypes.c_int32), _ptr(self.M["b_wrd"], ctypes.c_int32),
            _ptr(self.M["W_l2_wrd"], ctypes.c_int32),
            _ptr(self.M["W_mem_cls"], ctypes.c_int32), _ptr(self.M["W_mem_wrd"], ctypes.c_int32),
            # V (20)
            _ptr(self.V["W1_u_in"], ctypes.c_int32), _ptr(self.V["W1_g_in"], ctypes.c_int32),
            _ptr(self.V["W1_u_rec"], ctypes.c_int32), _ptr(self.V["W1_g_rec"], ctypes.c_int32),
            _ptr(self.V["b1_u"], ctypes.c_int32), _ptr(self.V["b1_g"], ctypes.c_int32),
            _ptr(self.V["W1_tok_u"], ctypes.c_int32), _ptr(self.V["W1_tok_gb"], ctypes.c_int32),
            _ptr(self.V["W2_u"], ctypes.c_int32), _ptr(self.V["W2_g"], ctypes.c_int32),
            _ptr(self.V["b2_u"], ctypes.c_int32), _ptr(self.V["b2_g"], ctypes.c_int32),
            _ptr(self.V["W_s1_cls"], ctypes.c_int32), _ptr(self.V["b_cls"], ctypes.c_int32),
            _ptr(self.V["W_l2_cls"], ctypes.c_int32),
            _ptr(self.V["W_s1_wrd"], ctypes.c_int32), _ptr(self.V["b_wrd"], ctypes.c_int32),
            _ptr(self.V["W_l2_wrd"], ctypes.c_int32),
            _ptr(self.V["W_mem_cls"], ctypes.c_int32), _ptr(self.V["W_mem_wrd"], ctypes.c_int32),
        )
        return time.time() - t0

    def eval_stream_int8(
        self,
        va_ids, va_reset, feat_table, tok_key_u32, tok_val_u32, cls_val_u16, wrd_val_u16,
        tok_to_cls, cls_off, va_wrd_off,
    ):
        N = len(va_ids)
        out_dc = np.zeros((N, self.V_cls), dtype=np.int32)
        out_dw = np.zeros(int(va_wrd_off[-1]), dtype=np.int32)
        ns = ctypes.c_uint64(0)

        W1ui8  = np.ascontiguousarray(_q6_to_i8_np(self.W1_u_in))
        W1gi8  = np.ascontiguousarray(_q6_to_i8_np(self.W1_g_in))
        W1ur8  = np.ascontiguousarray(_q6_to_i8_np(self.W1_u_rec))
        W1gr8  = np.ascontiguousarray(_q6_to_i8_np(self.W1_g_rec))
        Wtoku8 = np.ascontiguousarray(_q6_to_i8_np(self.W1_tok_u))
        Wtokg8 = np.ascontiguousarray(_q6_to_i8_np(self.W1_tok_gb))
        W2u8   = np.ascontiguousarray(_q6_to_i8_np(self.W2_u))
        W2g8   = np.ascontiguousarray(_q6_to_i8_np(self.W2_g))
        Ws1c8  = np.ascontiguousarray(_q6_to_i8_np(self.W_s1_cls))
        Wl2c8  = np.ascontiguousarray(_q6_to_i8_np(self.W_l2_cls))
        Ws1w8  = np.ascontiguousarray(_q6_to_i8_np(self.W_s1_wrd))
        Wl2w8  = np.ascontiguousarray(_q6_to_i8_np(self.W_l2_wrd))
        Wmc8   = np.ascontiguousarray(_q6_to_i8_np(self.W_mem_cls))
        Wmw8   = np.ascontiguousarray(_q6_to_i8_np(self.W_mem_wrd))

        self.lib.eval_v29_int8_stream_c(
            N,
            _ptr(va_ids, ctypes.c_uint16),
            _ptr(va_reset, ctypes.c_uint8),
            _ptr(feat_table, ctypes.c_uint16),
            _ptr(tok_key_u32 if self.use_delta_mem else None, ctypes.c_uint32),
            _ptr(tok_val_u32 if self.use_delta_mem else None, ctypes.c_uint32),
            _ptr(cls_val_u16 if self.use_delta_mem else None, ctypes.c_uint16),
            _ptr(wrd_val_u16 if self.use_delta_mem else None, ctypes.c_uint16),
            _ptr(tok_to_cls, ctypes.c_uint8),
            _ptr(cls_off, ctypes.c_uint16),
            _ptr(va_wrd_off, ctypes.c_uint64),
            self.K_in, self.N_in, self.V_cls, self.V_wrd,
            self.H1, self.H2, self.H1_s2, self.H2_s2,
            self.use_tok_emb, self.use_delta_mem, self.act_flags,
            self.in_u_sh, self.in_g_rsh, self.rec_u_sh, self.rec_g_rsh,
            self.out_cls_rsh, self.out_wrd_rsh,
            self.l2_in_rsh, self.l2_out_cls_rsh, self.l2_out_wrd_rsh,
            _ptr(W1ui8, ctypes.c_int8), _ptr(W1gi8, ctypes.c_int8),
            _ptr(W1ur8, ctypes.c_int8), _ptr(W1gr8, ctypes.c_int8),
            _ptr(self.b1_u, ctypes.c_int32), _ptr(self.b1_g, ctypes.c_int32),
            _ptr(Wtoku8, ctypes.c_int8), _ptr(Wtokg8, ctypes.c_int8),
            _ptr(W2u8, ctypes.c_int8), _ptr(W2g8, ctypes.c_int8),
            _ptr(self.b2_u, ctypes.c_int32), _ptr(self.b2_g, ctypes.c_int32),
            _ptr(Ws1c8, ctypes.c_int8), _ptr(self.b_cls, ctypes.c_int32),
            _ptr(Wl2c8, ctypes.c_int8),
            _ptr(Ws1w8, ctypes.c_int8), _ptr(self.b_wrd, ctypes.c_int32),
            _ptr(Wl2w8, ctypes.c_int8),
            _ptr(Wmc8, ctypes.c_int8), _ptr(Wmw8, ctypes.c_int8),
            _ptr(out_dc, ctypes.c_int32),
            _ptr(out_dw, ctypes.c_int32),
            ctypes.byref(ns),
        )
        us_per_tok = (ns.value / 1e3) / max(1, N - 1)
        return out_dc, out_dw, us_per_tok


def load_wt2_env():
    lib20 = load_v20_kernel()
    lib27 = load_v27_kernel()
    lib29 = load_v29_kernel()

    b2 = get_wikitext2_bpe8192()
    tr_ids = np.ascontiguousarray(b2["train_full_ids"], dtype=np.uint16)
    va_ids = np.ascontiguousarray(b2["val_100k_ids"], dtype=np.uint16)
    val_bytes = int(b2["val_100k_bytes"])
    V = len(b2["vocab"])

    pr_npz = np.load("/tmp/v24_wt2_prep.npz")
    prep = {k: pr_npz[k] for k in pr_npz.files}
    prep["nl_id"] = int(prep["nl_id_arr"][0])

    ck1 = np.load("/tmp/v19_wt2_pass1.npz")
    ck2 = np.load("/tmp/v19_wt2_pass2.npz")
    cka = np.load("/tmp/v20_wt2_attn.npz")
    ck3 = np.load("/tmp/v20_wt2_pass3.npz")

    p2 = {k: ck2[k] for k in ck2.files if k not in ("W_p2_cls", "W_p2_wrd")}
    p2["n_C_p2c"] = len(p2["p2c_keys"])
    p2["n_C_p2w"] = len(p2["p2w_keys"])

    ht_keys, ht_vals, ht_mask = build_ht(lib20, prep["wrd_keys"])
    ht2_keys, ht2_vals, ht2_mask = build_ht(lib20, p2["p2w_keys"])

    dense_full = {
        "W_cls_i8": _q8(ck1["W_cls"]), "W_mh1_i8": _q8(ck1["W_mh1"]), "W_cls_st_i8": _q8(ck1["W_cls_st"]),
        "W_p2_cls_i8": _q8(ck2["W_p2_cls"]), "W_acls_i8": _q8(ck3["W_acls"]),
        "W_wrd_i8": _q8(ck1["W_wrd"]), "wrd_row_off": prep["wrd_row_off"], "W_mh2_i8": _q8(ck1["W_mh2"]),
        "W_wrd_st_i8": _q8(ck1["W_wrd_st"]), "W_p2_wrd_i8": _q8(ck2["W_p2_wrd"]), "p2w_row_off": p2["p2w_row_off"],
        "bias_cls": ck3["bias_cls"], "w_echo_cls": ck3["w_echo_cls"], "w_attn_cls": ck3["w_attn_cls"],
        "W_gate_cls_i8": _q8_gate(ck3["W_gate_cls"]),
        "bias_wrd": ck3["bias_wrd"], "w_echo_wrd": ck3["w_echo_wrd"], "w_attn_wrd": ck3["w_attn_wrd"],
        "W_gate_wrd_i8": _q8_gate(ck3["W_gate_wrd"]),
    }

    feat_lex = build_mh_lex_bloom_table(prep["mh_bits"], prep["is_glue"])
    nl_id = prep["nl_id"]
    tr_reset = np.zeros(len(tr_ids), dtype=np.uint8)
    tr_reset[2:] = ((tr_ids[1:-1] == nl_id) & (tr_ids[:-2] == nl_id)).astype(np.uint8)
    va_reset = np.zeros(len(va_ids), dtype=np.uint8)
    va_reset[2:] = ((va_ids[1:-1] == nl_id) & (va_ids[:-2] == nl_id)).astype(np.uint8)

    # Extract & cache full v20 Stage-1 + Stage-2 base logits ONCE
    base_cache = Path("/tmp/v29_wt2_v20full_base.npz")
    if base_cache.exists():
        bc = np.load(base_cache)
        tr_bc, tr_bw, tr_wo = bc["tr_bc"], bc["tr_bw"], bc["tr_wo"]
        va_bc, va_bw, va_wo = bc["va_bc"], bc["va_bw"], bc["va_wo"]
    else:
        print("  Extracting exact v20 Full Stage-1+2 base logits (one-time ~6s)...", flush=True)
        t0 = time.time()
        attn_cls_cap = np.array([320, 256, 224, 192], dtype=np.int32)
        attn_wrd_cap = np.array([448, 352, 288, 256], dtype=np.int32)
        tr_bc, tr_bw, tr_wo = extract_stage12_base_for_v20(
            lib27, tr_ids, prep, p2, cka["tr_acls"], cka["tr_atoks"], cka["tr_awts"], cka["tr_acnts"],
            0, attn_cls_cap, attn_wrd_cap, dense=dense_full,
        )
        va_bc, va_bw, va_wo = extract_stage12_base_for_v20(
            lib27, va_ids, prep, p2, cka["va_acls"], cka["va_atoks"], cka["va_awts"], cka["va_acnts"],
            0, attn_cls_cap, attn_wrd_cap, dense=dense_full,
        )
        np.savez(base_cache, tr_bc=tr_bc, tr_bw=tr_bw, tr_wo=tr_wo, va_bc=va_bc, va_bw=va_bw, va_wo=va_wo)
        print(f"  Cached base logits at {base_cache} in {time.time() - t0:.1f}s", flush=True)

    tok_key_u32, tok_val_u32, cls_val_u16, wrd_val_u16 = build_delta_mem_codes(
        V, prep["tok_to_cls"], prep["cls_members"], seed=2901
    )

    return {
        "lib29": lib29,
        "V": V, "vocab": b2["vocab"],
        "tr_ids": tr_ids, "va_ids": va_ids, "val_bytes": val_bytes,
        "tr_reset": tr_reset, "va_reset": va_reset,
        "prep": prep, "feat_lex": feat_lex,
        "tr_bc": np.ascontiguousarray(tr_bc, dtype=np.int16),
        "tr_bw": np.ascontiguousarray(tr_bw, dtype=np.int16),
        "tr_wo": np.ascontiguousarray(tr_wo, dtype=np.uint64),
        "va_bc": np.ascontiguousarray(va_bc, dtype=np.int16),
        "va_bw": np.ascontiguousarray(va_bw, dtype=np.int16),
        "va_wo": np.ascontiguousarray(va_wo, dtype=np.uint64),
        "tok_key_u32": tok_key_u32, "tok_val_u32": tok_val_u32,
        "cls_val_u16": cls_val_u16, "wrd_val_u16": wrd_val_u16,
    }


def eval_stage12_metrics(sc_c, sc_w, wrd_off, va_ids, tok_to_cls, tok_to_loc, cls_sizes, val_bytes):
    sc_c = np.ascontiguousarray(sc_c, dtype=np.int32)
    sc_w = np.ascontiguousarray(sc_w, dtype=np.int32)
    wrd_off_u32 = np.ascontiguousarray(wrd_off, dtype=np.uint32)
    bpb_96, bpb_cal, bpb_c, bpb_w, tau_c, tau_w, cls_t1 = compute_exact_chain_rule_bpb(
        sc_c, sc_w, wrd_off_u32, va_ids, tok_to_cls, tok_to_loc, cls_sizes, val_bytes,
    )
    # Also compute exact oracle-class Stage-2 word Top-1 & combined exact Top-1 (both cls & loc right!)
    y_tok = va_ids[1:]
    y_c = tok_to_cls[y_tok]
    y_m = tok_to_loc[y_tok]
    pred_c = sc_c[1:].argmax(axis=1)
    hits_both = 0
    for i in range(len(y_tok)):
        if int(pred_c[i]) != int(y_c[i]):
            continue
        mc = int(cls_sizes[int(y_c[i])])
        if mc <= 1:
            hits_both += 1
        else:
            o = int(wrd_off_u32[i + 1])
            if int(sc_w[o : o + mc].argmax()) == int(y_m[i]):
                hits_both += 1
    top1_chain = hits_both * 100.0 / max(1, len(y_tok))
    return {
        "bpb_nat": float(bpb_96),
        "bpb_cal": float(bpb_cal),
        "bpb_c": float(bpb_c),
        "bpb_w": float(bpb_w),
        "tau_c": float(tau_c),
        "tau_w": float(tau_w),
        "cls_top1": float(cls_t1),
        "top1": float(top1_chain),
        "top3": float(cls_t1),
    }


def eval_v29_config(env, mod: V29CompositionalModule):
    dc, dw, us_tok = mod.eval_stream_int8(
        env["va_ids"], env["va_reset"], env["feat_lex"],
        env["tok_key_u32"], env["tok_val_u32"], env["cls_val_u16"], env["wrd_val_u16"],
        env["prep"]["tok_to_cls"], env["prep"]["cls_off"], env["va_wo"],
    )
    if mod.solo_mode:
        sc_c = dc
        sc_w = dw
    else:
        sc_c = env["va_bc"].astype(np.int32) + dc
        sc_w = env["va_bw"].astype(np.int32) + dw
    ev = eval_stage12_metrics(
        sc_c, sc_w, env["va_wo"], env["va_ids"],
        env["prep"]["tok_to_cls"], env["prep"]["tok_to_loc"], env["prep"]["cls_sizes"],
        env["val_bytes"],
    )
    ev["us_tok"] = us_tok
    ev["kb"] = mod.footprint_kb()
    return ev


def run_ablation_suite(max_toks: int = 0, epochs: int = 2, only: str = "", ckpt_dir: str = "", max_ep_run: int = 99):
    env = load_wt2_env()
    tr_ids = env["tr_ids"]
    tr_reset = env["tr_reset"]
    tr_bc, tr_bw, tr_wo = env["tr_bc"], env["tr_bw"], env["tr_wo"]

    if max_toks > 0 and max_toks < len(tr_ids):
        tr_ids = np.ascontiguousarray(tr_ids[:max_toks])
        tr_reset = np.ascontiguousarray(tr_reset[:max_toks])
        tr_bc = np.ascontiguousarray(tr_bc[:max_toks])
        tr_wo = np.ascontiguousarray(tr_wo[: max_toks + 1])
        tr_bw = np.ascontiguousarray(tr_bw[: int(tr_wo[-1])])

    tr_chunks = build_chunks_from_boundaries(len(tr_ids), tr_reset, chunk_len=128)
    print("\n" + "=" * 112, flush=True)
    print(f"v29 DEEP COMPOSITIONAL TSETLIN ABLATION SUITE | WT2 train={len(tr_ids):,} toks | Val-100KB={len(env['va_ids']):,} toks | ep={epochs}", flush=True)
    print("=" * 112, flush=True)

    # Exact frozen v20 Full baseline
    ev_v20 = eval_stage12_metrics(
        env["va_bc"].astype(np.int32), env["va_bw"].astype(np.int32), env["va_wo"], env["va_ids"],
        env["prep"]["tok_to_cls"], env["prep"]["tok_to_loc"], env["prep"]["cls_sizes"], env["val_bytes"],
    )
    print(
        f"  [Baseline] v20 Full Frozen         | CalBPB={ev_v20['bpb_cal']:.4f} (nat96={ev_v20['bpb_nat']:.4f}, "
        f"Cls={ev_v20['bpb_c']:.4f}+Wrd={ev_v20['bpb_w']:.4f}) | ClsT1={ev_v20['cls_top1']:.2f}% ExactT1={ev_v20['top1']:.2f}%",
        flush=True,
    )

    configs = [
        # (key, label, kwargs)
        ("ref",          "v29-Ref (v27-D parity: H1=256 bipolar)",        dict(H2=0,   H1_s2=64, H2_s2=0,   use_tok_emb=0, use_delta_mem=0, l1_act_mode=0, l2_act_mode=0, solo_mode=0)),
        ("q4",           "v29-Q4 (Sparse int4 L1, SAME 0.86 MB!)",        dict(H2=0,   H1_s2=64, H2_s2=0,   use_tok_emb=0, use_delta_mem=0, l1_act_mode=1, l2_act_mode=0, solo_mode=0)),
        ("tok",          "v29-A (Bipolar L1 + TokEmb)",                   dict(H2=0,   H1_s2=64, H2_s2=0,   use_tok_emb=1, use_delta_mem=0, l1_act_mode=0, l2_act_mode=0, solo_mode=0)),
        ("q4_tok",       "v29-Q4+Tok (Sparse int4 L1 + TokEmb)",          dict(H2=0,   H1_s2=64,  H2_s2=0,   use_tok_emb=1, use_delta_mem=0, l1_act_mode=1, l2_act_mode=0, solo_mode=0)),
        ("q4_tok_s128",  "v29-Q4+Tok+S2w128 (int4 L1 + Tok + H1_s2=128)", dict(H2=0, H1_s2=128, H2_s2=0,   use_tok_emb=1, use_delta_mem=0, l1_act_mode=1, l2_act_mode=0, solo_mode=0)),
        ("dmem",         "v29-M (+TokEmb + Bipolar-Delta 8KB SRAM)",      dict(H2=0,   H1_s2=64,  H2_s2=0,   use_tok_emb=1, use_delta_mem=1, l1_act_mode=0, l2_act_mode=0, solo_mode=0)),
        ("q4_dmem",      "v29-Q4+Tok+Delta (int4 L1 + Tok + DeltaMem)",   dict(H2=0,   H1_s2=64,  H2_s2=0,   use_tok_emb=1, use_delta_mem=1, l1_act_mode=1, l2_act_mode=0, solo_mode=0)),
        ("l2t",          "v29-B (+TokEmb + L2-256 Ternary SwiGLU)",       dict(H2=256, H1_s2=64,  H2_s2=128, use_tok_emb=1, use_delta_mem=0, l1_act_mode=0, l2_act_mode=0, solo_mode=0)),
        ("q4_l2",        "v29-Q4+Tok+L2q4 (int4 L1 + Tok + L2 int4)",     dict(H2=256, H1_s2=64,  H2_s2=128, use_tok_emb=1, use_delta_mem=0, l1_act_mode=1, l2_act_mode=1, solo_mode=0)),
        ("q4_full",      "v29-Q4-Full (int4 L1 + Tok + Delta + L2 int4)", dict(H2=256, H1_s2=64,  H2_s2=128, use_tok_emb=1, use_delta_mem=1, l1_act_mode=1, l2_act_mode=1, solo_mode=0)),
        # Standalone Solo (0 n-gram clauses!) — pure compositional expressivity test
        ("solo_ref",     "Solo-Ref (0 cl., v27-D bipolar L1, 0.86 MB)",   dict(H2=0,   H1_s2=64,  H2_s2=0,   use_tok_emb=0, use_delta_mem=0, l1_act_mode=0, l2_act_mode=0, solo_mode=1)),
        ("solo_q4",      "Solo-Q4  (0 cl., Sparse int4 L1, 0.86 MB!)",    dict(H2=0,   H1_s2=64,  H2_s2=0,   use_tok_emb=0, use_delta_mem=0, l1_act_mode=1, l2_act_mode=0, solo_mode=1)),
        ("solo_q4_tok",  "Solo-Q4+Tok (0 cl., int4 L1 + TokEmb)",         dict(H2=0,   H1_s2=64,  H2_s2=0,   use_tok_emb=1, use_delta_mem=0, l1_act_mode=1, l2_act_mode=0, solo_mode=1)),
        ("solo_q4_s128", "Solo-Q4+Tok+S2w128 (0 cl., H1_s2=128)",         dict(H2=0,   H1_s2=128, H2_s2=0,   use_tok_emb=1, use_delta_mem=0, l1_act_mode=1, l2_act_mode=0, solo_mode=1)),
        ("solo_q4_dmem", "Solo-Q4+Tok+Delta (0 cl., +8KB DeltaMem)",      dict(H2=0,   H1_s2=64,  H2_s2=0,   use_tok_emb=1, use_delta_mem=1, l1_act_mode=1, l2_act_mode=0, solo_mode=1)),
        ("solo_q4_l2",   "Solo-Q4+Tok+L2q4 (0 cl., +L2 int4 SwiGLU)",     dict(H2=256, H1_s2=64,  H2_s2=128, use_tok_emb=1, use_delta_mem=0, l1_act_mode=1, l2_act_mode=1, solo_mode=1)),
        ("solo_q4_full", "Solo-Q4-Full (0 cl., Tok + Delta + L2 int4)",   dict(H2=256, H1_s2=64,  H2_s2=128, use_tok_emb=1, use_delta_mem=1, l1_act_mode=1, l2_act_mode=1, solo_mode=1)),
    ]
    only_set = set(x.strip() for x in only.split(",") if x.strip()) if only else None
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)

    rows = []
    for key, label, kw in configs:
        if only_set and key not in only_set:
            continue
        mod = V29CompositionalModule(env["lib29"], N_in=512, K_in=10, V_cls=256, V_wrd=env["V"], H1=256, seed=2910, **kw)
        start_ep = 0
        ckpt_path = os.path.join(ckpt_dir, f"v29_{key}.npz") if ckpt_dir else ""
        if ckpt_path and os.path.exists(ckpt_path):
            start_ep = mod.load_ckpt(ckpt_path)
            print(f"\n--- [{key}] {label} | Resumed from ep {start_ep}/{epochs} ({ckpt_path})", flush=True)
        else:
            print(f"\n--- [{key}] {label} | Module={mod.footprint_kb()/1024.0:.2f} MB ({mod.footprint_kb():.1f} KB)", flush=True)
        ev = None
        ep_ran = 0
        for ep in range(start_ep, epochs):
            dt = mod.train_epoch(
                tr_ids, tr_chunks, env["prep"]["tok_to_cls"], env["prep"]["tok_to_loc"],
                env["prep"]["cls_off"], tr_wo, tr_bc, tr_bw, env["feat_lex"],
                env["tok_key_u32"], env["tok_val_u32"], env["cls_val_u16"], env["wrd_val_u16"],
                ep=ep, total_ep=epochs, batch_chunks=16, seed=2950,
            )
            ev = eval_v29_config(env, mod)
            tps = len(tr_ids) / max(1e-6, dt)
            mem_info = ""
            if mod.use_delta_mem:
                mem_info = f" | Wmc={_q6_to_i8_np(mod.W_mem_cls).tolist()} Wmw={_q6_to_i8_np(mod.W_mem_wrd).tolist()}"
            print(
                f"    ep {ep+1}/{epochs} ({dt:5.1f}s, {tps/1e3:5.1f}k tok/s) | "
                f"CalBPB={ev['bpb_cal']:.4f} (nat96={ev['bpb_nat']:.4f}, Cls={ev['bpb_c']:.4f}+Wrd={ev['bpb_w']:.4f}) | "
                f"ExactT1={ev['top1']:.2f}% ClsT1={ev['cls_top1']:.2f}% | {ev['us_tok']:.1f} us/tok{mem_info}",
                flush=True,
            )
            if ckpt_path:
                mod.save_ckpt(ckpt_path, ep + 1)
            ep_ran += 1
            if ep_ran >= max_ep_run and (ep + 1) < epochs:
                print(f"    [Paused after ep {ep+1}/{epochs}; checkpoint saved to {ckpt_path}]", flush=True)
                break
        if ev is None:
            ev = eval_v29_config(env, mod)
        rows.append((key, label, mod.footprint_kb() / 1024.0, ev))

    print("\n" + "=" * 112, flush=True)
    print(f"{'Model':<48s} | {'Mod MB':>6s} | {'CalBPB':>7s} | {'dV20':>7s} | {'Cls':>6s} | {'Wrd':>6s} | {'T1%':>6s} | {'us/tok':>6s}", flush=True)
    print("-" * 112, flush=True)
    print(f"{'v20 Full Frozen (Baseline)':<48s} | {0.00:6.2f} | {ev_v20['bpb_cal']:7.4f} | {0.0:+7.4f} | {ev_v20['bpb_c']:6.4f} | {ev_v20['bpb_w']:6.4f} | {ev_v20['top1']:5.2f}% | {'--':>6s}", flush=True)
    for key, label, mb, ev in rows:
        print(
            f"{label:<48s} | {mb:6.2f} | {ev['bpb_cal']:7.4f} | {ev['bpb_cal']-ev_v20['bpb_cal']:+7.4f} | "
            f"{ev['bpb_c']:6.4f} | {ev['bpb_w']:6.4f} | {ev['top1']:5.2f}% | {ev['us_tok']:6.1f}",
            flush=True,
        )
    print("=" * 112, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-toks", type=int, default=0, help="0 = full 2.70M WT2; >0 = fast prefix ablation")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--only", type=str, default="", help="Comma-separated config keys (ref,q4,q4_tok,solo_ref,solo_q4,...)")
    ap.add_argument("--ckpt-dir", type=str, default="", help="Optional directory for per-epoch resumable checkpoints")
    ap.add_argument("--max-ep-run", type=int, default=99, help="Max epochs per invocation before saving & pausing")
    args = ap.parse_args()
    run_ablation_suite(max_toks=args.max_toks, epochs=args.epochs, only=args.only, ckpt_dir=args.ckpt_dir, max_ep_run=args.max_ep_run)


if __name__ == "__main__":
    main()
