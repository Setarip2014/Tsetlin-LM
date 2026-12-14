#!/usr/bin/env python3
"""
tsetlin_lm_v27_stage2_steering.py

v27: Joint Stage-1 + Stage-2 Recurrent Entity Steering (Closing the v26 Entity Drift Gap)
==========================================================================================
Directly solves the open-domain entity/topic drift bottleneck exposed in v26 (where attaching
129 KB of v25 1L H=128 strictly to Stage-1 V_c=256 achieved an 8.4x Pareto jump and fixed
syntactic closure, but left Stage-2 within-class word selection Wrd=0.498 completely untouched).

Key Architectural Upgrades (100% Pure-Integer, 0 FP Instructions, 0 BPTT):
  1. Block-Diagonal Multi-Timescale Recurrent Banks (`H1 = 256`, `G = 4` banks of `Hg = 64`
     bipolar {-1, +1} latches): doubles recurrent capacity (128 -> 256) at identical recurrent
     compute (`4 * 64^2 = 16,384` = `128^2`) and 16 KB/matrix recurrent footprint.
  2. Joint Stage-1 (`W_out_cls [256, 256]`) + Stage-2 Within-Class Entity Readout
     (`W_out_wrd [H_s2, 8192]` in class-contiguous slot order reading `s1[H1 - H_s2 .. H1 - 1]`):
     - Exact factorized Stage-2 Boltzmann softmax over `Mc <= 80` words inside `y_c` during
       training (~1% compute overhead) and Top-6/Top-8 classes during live causal inference.
     - Sparse class-triggered pure-integer L1-Adam on `W_out_wrd` (zero phantom decay on
       unvisited rare entity classes).
  3. Joint Stage-1 + Stage-2 `Int-TP` Credit into `L1` + Forward-Only Q12 `Int-eProp`:
     drives slow latches in Bank 3 to specialize on persistent domain topics & entities.
  4. Input Representation Ablation: Pure Multi-Hot (`N_in = 256`, `K = 8`) vs. Multi-Hot +
     Zero-Table 2-Hash Non-Glue Lexical Entity Bloom (`N_in = 512`, `K = 10`).

Strict Equal-Byte Billing:
  Every single byte of v27 (weights + biases) is strictly deducted from v20's sparse budget
  so EVERY 4.00 MB and 8.00 MB competitor sits strictly `<= 4.00 MB` / `<= 8.00 MB`.
"""

import argparse
import ctypes
import math
import os
import subprocess
import time
import numpy as np

from wt_bpe8192 import FastHeapBPE, get_wikitext2_bpe8192
from tsetlin_lm_v15_factorized import (
    EXP_LUT_LEN,
    EXP_LUT_NP,
    compute_stage1_tier_keys,
    compute_stage2_base_tiers,
    compute_exact_chain_rule_bpb,
)
from tsetlin_lm_v16_attention import ATTN_LUT_NP, ATTN_LUT_LEN
from tsetlin_lm_v19_multihot import load_v19_kernel, _q8, _ptr
from tsetlin_lm_v20_unified import (
    load_v20_kernel,
    build_ht,
    _q8_gate,
    prepare_v20_prune_pool,
)
from tsetlin_lm_v26_prose_bridge import (
    load_v26_kernel,
    V26BooleanProseModule,
    build_chunks_from_boundaries,
    per_token_bits_chain,
    evaluate_v20_with_scores,
    build_v20_budget_model,
    eval_fused_v20_plus_v26,
    generate_v26_rollout,
    compute_rollout_syntax_health,
    _save_sp_dict,
    _load_sp_dict,
)

KERNEL_V27_C = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tsetlin_v27_entity_kernel.c")
KERNEL_V27_SO = "/tmp/libtsetlin_v27.so"


def load_v27_kernel():
    need = (not os.path.exists(KERNEL_V27_SO)) or (os.path.getmtime(KERNEL_V27_C) > os.path.getmtime(KERNEL_V27_SO))
    if need:
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-fopenmp", "-Wall", "-Wextra", "-Werror",
             "-shared", "-fPIC", "-o", KERNEL_V27_SO, KERNEL_V27_C],
            check=True,
        )
    lib = ctypes.CDLL(KERNEL_V27_SO)
    i32 = ctypes.c_int32
    i64 = ctypes.c_int64
    u64 = ctypes.c_uint64
    i32p = ctypes.POINTER(ctypes.c_int32)
    i16p = ctypes.POINTER(ctypes.c_int16)
    i8p  = ctypes.POINTER(ctypes.c_int8)
    u64p = ctypes.POINTER(ctypes.c_uint64)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u16p = ctypes.POINTER(ctypes.c_uint16)
    u8p  = ctypes.POINTER(ctypes.c_uint8)

    lib.quantize_i16_to_i8_v27.argtypes = [i64, i16p, i8p]

    lib.extract_v20_stage12_base_c.argtypes = [
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        u16p, u8p, u8p, u8p, u16p, u64p,
        u32p, u8p, u32p, u8p, u32p, u8p, u32p, u8p,
        u8p, u8p, u16p, u8p, u8p,
        u8p, u16p, u8p, u8p,
        i8p, i8p, i8p, i8p, i8p, i8p, u64p, i8p, i8p, i8p, u64p,
        u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p,
        u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p,
        i32p, i32p, i32p, i8p, i32p,
        i32p, i32p, i32p, i8p, i32p,
        i16p, i16p,
    ]

    lib.train_v27_joint_epoch_c.argtypes = [
        i32, i32p, i32p, u16p, u8p, u8p, u16p, u64p, i16p, i16p, u16p,
        i32, i32, i32, i32, i32, i32, i32, i32,
        i32, i32, i32, i32, i32, i32, i32,
        i32, i32, i32, i32, i32, i32, i32, i32,
        i32p, i32,
        i16p, i16p, i16p, i16p, i32p, i32p, i16p, i32p, i16p, i32p,
        i32p, i32p, i32p, i32p, i32p, i32p, i32p, i32p, i32p, i32p,
        i32p, i32p, i32p, i32p, i32p, i32p, i32p, i32p, i32p, i32p,
    ]

    lib.eval_v27_int8_stream_c.argtypes = [
        i32, u16p, u8p, u16p, u8p, u16p, u32p,
        i32, i32, i32, i32, i32, i32, i32,
        i32, i32, i32, i32, i32, i32,
        i8p, i8p, i8p, i8p, i32p, i32p, i8p, i32p, i8p, i32p,
        i32p, i32p, i8p, u64p,
    ]

    lib.eval_v27_fused_causal_top13_c.argtypes = [
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        u16p, u8p, u8p, u8p, u16p, u16p, i32p, i8p, i8p, i32p,
        u64p, u8p, u64p, u32p, u64,
        u64p, u8p, u64p, u32p, u64,
        u8p, u8p, u16p, u8p, u8p, u16p, u8p, u8p,
        i32p, i32,
        i8p, u64p, i8p, i8p, i8p, u64p,
        u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p,
        i32p, i32p, i32p, i8p, i32p,
        i32p, i32p, u64p,
    ]

    lib.decode_next_v27_fused_int8.argtypes = [
        i32, i32, i32, i32, i32,
        u16p, u8p, u8p, u8p, u16p, u16p, u8p,
        u64p, u64p, u64p,
        u32p, i32, u32p, i32, u64p, i32, u64p, i32,
        u64p, u32p, u64, u64p, u32p, u64,
        u8p, i32, u16p, u8p, i32,
        u16p, i32, i32,
        i32p, i32, i32p, i32,
        i32p, i8p, i8p, i32p, i32, i32,
        i8p, i8p, i8p, i8p, i8p, i8p, u64p, i8p, i8p, i8p, u64p,
        u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p,
        u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p,
        i32p, i32p, i32p, i8p, i32p,
        i32p, i32p, i32p, i8p, i32p,
        u64p,
    ]
    lib.decode_next_v27_fused_int8.restype = ctypes.c_uint16
    return lib


def build_mh_lex_bloom_table(mh_bits: np.ndarray, is_glue: np.ndarray) -> np.ndarray:
    """Zero-table deterministic 2-hash lexical Bloom appended to K=8/256 multi-hot (N_in=512, K_in=10)."""
    V = mh_bits.shape[0]
    ft = np.full((V, 10), 0xFFFF, dtype=np.uint16)
    ft[:, :8] = mh_bits.astype(np.uint16)
    for t in range(V):
        if int(is_glue[t]) == 0:
            h1 = (((t * 0x9E3779B1 + 0x517CC1B7) & 0xFFFFFFFF) >> 16) & 127
            h2 = (((t * 0x85EBCA77 + 0xC2B2AE3D) & 0xFFFFFFFF) >> 16) & 127
            ft[t, 8] = np.uint16(256 + h1)
            ft[t, 9] = np.uint16(384 + h2)
    return np.ascontiguousarray(ft)


# ======================================================================================
# 1. V27 JOINT STAGE-1 + STAGE-2 ENTITY STEERING MODULE (0 FP, 0 BPTT, BLOCK-RECURRENT)
# ======================================================================================

class V27EntitySteerModule:
    def __init__(
        self, lib, N_in: int, K_in: int, V_cls: int, V_wrd: int,
        H1: int = 256, n_groups: int = 4, H_s2: int = 64,
        train_l1: int = 1, s2_cred_rsh: int = 6, seed: int = 2701
    ):
        assert H1 % n_groups == 0
        self.lib = lib
        self.N_in = N_in
        self.K_in = K_in
        self.V_cls = V_cls
        self.V_wrd = V_wrd
        self.H1 = H1
        self.n_groups = n_groups
        self.Hg = H1 // n_groups
        self.H_s2 = H_s2
        self.train_l1 = train_l1
        self.s2_cred_rsh = s2_cred_rsh

        # Exact scale-invariant integer shifts (matching v25/v26 dynamic range across H1, Hg, H_s2!)
        self.in_u_sh     = 1 if K_in >= 6 else 2
        self.in_g_rsh    = 1 if K_in >= 6 else 0
        self.rec_u_sh    = 1 if self.Hg <= 64 else 0
        self.rec_g_rsh   = 1 if self.Hg <= 64 else 2
        self.out_cls_rsh = 0 if H1 <= 64 else (1 if H1 <= 128 else 2)
        self.out_wrd_rsh = 0 if H_s2 <= 64 else 1

        rng = np.random.default_rng(seed)
        in_rng = 1024 if K_in >= 6 else 1536
        rec_rng = 512

        self.W1_u_in  = np.ascontiguousarray(rng.integers(-in_rng, in_rng + 1, size=(N_in, H1), dtype=np.int16))
        self.W1_g_in  = np.ascontiguousarray(rng.integers(-512, 513, size=(N_in, H1), dtype=np.int16))
        self.W1_u_rec = np.ascontiguousarray(rng.integers(-rec_rng, rec_rng + 1, size=(H1, self.Hg), dtype=np.int16))
        self.W1_g_rec = np.ascontiguousarray(rng.integers(-256, 257, size=(H1, self.Hg), dtype=np.int16))
        self.b1_u = np.zeros(H1, dtype=np.int32)

        # Multi-timescale hold-gate bias init across the 4 recurrent banks (Bank 3 spans clause->article!)
        b1_g = np.zeros(H1, dtype=np.int32)
        if n_groups == 4 and H1 == 256:
            # Bank 0: fast local syntax (~8.5-9.5/16)
            for j in range(0, 64):
                b1_g[j] = int((4 + (j * 8) // 64) * 64)
            # Bank 1: clause / bracket / SVA scope (~10.5-12.0/16)
            for j in range(64, 128):
                b1_g[j] = int((20 + ((j - 64) * 12) // 64) * 64)
            # Bank 2: sentence / discourse (~12.5-14.0/16)
            for j in range(128, 192):
                b1_g[j] = int((36 + ((j - 128) * 12) // 64) * 64)
            # Bank 3 (Stage-2 steering bank): 16 clause + 16 sentence + 16 multi-sent + 16 article
            for j in range(192, 208): b1_g[j] = 24 * 64
            for j in range(208, 224): b1_g[j] = 38 * 64
            for j in range(224, 240): b1_g[j] = 46 * 64
            for j in range(240, 256): b1_g[j] = 54 * 64
        else:
            for j in range(H1):
                frac = j / max(1, H1 - 1)
                if frac < 0.25:   b1_g[j] = +8 * 64
                elif frac < 0.65: b1_g[j] = +28 * 64
                else:             b1_g[j] = +48 * 64
        self.b1_g = np.ascontiguousarray(b1_g, dtype=np.int32)

        # Small symmetric residual readout init (near-zero perturbation + instant Int-TP symmetry breaking)
        self.W_out_cls = np.ascontiguousarray(rng.integers(-128, 129, size=(H1, V_cls), dtype=np.int16))
        self.b_out_cls = np.zeros(V_cls, dtype=np.int32)

        if H_s2 > 0:
            self.W_out_wrd = np.ascontiguousarray(rng.integers(-96, 97, size=(H_s2, V_wrd), dtype=np.int16))
            self.b_out_wrd = np.zeros(V_wrd, dtype=np.int32)
        else:
            self.W_out_wrd = np.zeros(1, dtype=np.int16)
            self.b_out_wrd = np.zeros(1, dtype=np.int32)

        # Pure-integer L1-Adam buffers
        self._init_opt()

        # Bit-exact int8 inference weights
        self.W1_u_in_i8   = np.zeros_like(self.W1_u_in, dtype=np.int8)
        self.W1_g_in_i8   = np.zeros_like(self.W1_g_in, dtype=np.int8)
        self.W1_u_rec_i8  = np.zeros_like(self.W1_u_rec, dtype=np.int8)
        self.W1_g_rec_i8  = np.zeros_like(self.W1_g_rec, dtype=np.int8)
        self.W_out_cls_i8 = np.zeros_like(self.W_out_cls, dtype=np.int8)
        self.W_out_wrd_i8 = np.zeros_like(self.W_out_wrd, dtype=np.int8)
        self.sync_int8()

    def _init_opt(self):
        self.M1_u_in   = np.zeros(self.W1_u_in.shape, dtype=np.int32)
        self.M1_g_in   = np.zeros(self.W1_g_in.shape, dtype=np.int32)
        self.M1_u_rec  = np.zeros(self.W1_u_rec.shape, dtype=np.int32)
        self.M1_g_rec  = np.zeros(self.W1_g_rec.shape, dtype=np.int32)
        self.Mb1_u     = np.zeros(self.b1_u.shape, dtype=np.int32)
        self.Mb1_g     = np.zeros(self.b1_g.shape, dtype=np.int32)
        self.M_cls     = np.zeros(self.W_out_cls.shape, dtype=np.int32)
        self.Mb_cls    = np.zeros(self.b_out_cls.shape, dtype=np.int32)
        self.M_wrd     = np.zeros(self.W_out_wrd.shape, dtype=np.int32)
        self.Mb_wrd    = np.zeros(self.b_out_wrd.shape, dtype=np.int32)

        self.V1_u_in   = np.zeros(self.W1_u_in.shape, dtype=np.int32)
        self.V1_g_in   = np.zeros(self.W1_g_in.shape, dtype=np.int32)
        self.V1_u_rec  = np.zeros(self.W1_u_rec.shape, dtype=np.int32)
        self.V1_g_rec  = np.zeros(self.W1_g_rec.shape, dtype=np.int32)
        self.Vb1_u     = np.zeros(self.b1_u.shape, dtype=np.int32)
        self.Vb1_g     = np.zeros(self.b1_g.shape, dtype=np.int32)
        self.V_cls_rms = np.zeros(self.W_out_cls.shape, dtype=np.int32)
        self.Vb_cls_rms = np.zeros(self.b_out_cls.shape, dtype=np.int32)
        self.V_wrd_rms = np.zeros(self.W_out_wrd.shape, dtype=np.int32)
        self.Vb_wrd_rms = np.zeros(self.b_out_wrd.shape, dtype=np.int32)

    def footprint_kb(self) -> float:
        nb = (
            self.W1_u_in_i8.nbytes + self.W1_g_in_i8.nbytes +
            self.W1_u_rec_i8.nbytes + self.W1_g_rec_i8.nbytes +
            self.W_out_cls_i8.nbytes + (self.H1 * 2 + self.V_cls) * 2
        )
        if self.H_s2 > 0:
            nb += self.W_out_wrd_i8.nbytes + self.V_wrd * 2
        return nb / 1024.0

    def sync_int8(self):
        for src, dst in [
            (self.W1_u_in, self.W1_u_in_i8), (self.W1_g_in, self.W1_g_in_i8),
            (self.W1_u_rec, self.W1_u_rec_i8), (self.W1_g_rec, self.W1_g_rec_i8),
            (self.W_out_cls, self.W_out_cls_i8), (self.W_out_wrd, self.W_out_wrd_i8),
        ]:
            self.lib.quantize_i16_to_i8_v27(src.size, _ptr(src, ctypes.c_int16), _ptr(dst, ctypes.c_int8))

    def save_ckpt(self, path: str, save_opt: bool = False):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = dict(
            meta=np.array([self.N_in, self.K_in, self.V_cls, self.V_wrd, self.H1, self.n_groups, self.H_s2, self.train_l1, self.s2_cred_rsh], dtype=np.int32),
            W1_u_in=self.W1_u_in, W1_g_in=self.W1_g_in, W1_u_rec=self.W1_u_rec, W1_g_rec=self.W1_g_rec,
            b1_u=self.b1_u, b1_g=self.b1_g,
            W_out_cls=self.W_out_cls, b_out_cls=self.b_out_cls,
            W_out_wrd=self.W_out_wrd, b_out_wrd=self.b_out_wrd,
        )
        if save_opt:
            payload.update(dict(
                M1_u_in=self.M1_u_in, M1_g_in=self.M1_g_in, M1_u_rec=self.M1_u_rec, M1_g_rec=self.M1_g_rec,
                Mb1_u=self.Mb1_u, Mb1_g=self.Mb1_g, M_cls=self.M_cls, Mb_cls=self.Mb_cls, M_wrd=self.M_wrd, Mb_wrd=self.Mb_wrd,
                V1_u_in=self.V1_u_in, V1_g_in=self.V1_g_in, V1_u_rec=self.V1_u_rec, V1_g_rec=self.V1_g_rec,
                Vb1_u=self.Vb1_u, Vb1_g=self.Vb1_g, V_cls_rms=self.V_cls_rms, Vb_cls_rms=self.Vb_cls_rms, V_wrd_rms=self.V_wrd_rms, Vb_wrd_rms=self.Vb_wrd_rms,
            ))
        np.savez(path, **payload)

    @classmethod
    def load_ckpt(cls, lib, path: str):
        d = np.load(path)
        N_in, K_in, V_cls, V_wrd, H1, n_groups, H_s2, train_l1, s2_cred_rsh = [int(x) for x in d["meta"]]
        m = cls(lib, N_in, K_in, V_cls, V_wrd, H1=H1, n_groups=n_groups, H_s2=H_s2, train_l1=train_l1, s2_cred_rsh=s2_cred_rsh)
        for k in ("W1_u_in", "W1_g_in", "W1_u_rec", "W1_g_rec", "b1_u", "b1_g", "W_out_cls", "b_out_cls", "W_out_wrd", "b_out_wrd"):
            setattr(m, k, np.ascontiguousarray(d[k]))
        for k in ("M1_u_in", "M1_g_in", "M1_u_rec", "M1_g_rec", "Mb1_u", "Mb1_g", "M_cls", "Mb_cls", "M_wrd", "Mb_wrd",
                  "V1_u_in", "V1_g_in", "V1_u_rec", "V1_g_rec", "Vb1_u", "Vb1_g", "V_cls_rms", "Vb_cls_rms", "V_wrd_rms", "Vb_wrd_rms"):
            if k in d.files:
                setattr(m, k, np.ascontiguousarray(d[k]))
        m.sync_int8()
        return m

    def train_epoch(
        self, chunk_off, ids, tok_to_cls, tok_to_loc, cls_off, wrd_off_u64,
        base_cls, base_wrd, feat_table, epoch_seed: int,
        step_cls: int, step_wrd: int, step_w: int, step_g: int,
        batch_chunks: int = 16, margin_h: int = 256, wd_shift: int = 10, wd_shift_wrd: int = 9
    ):
        n_chunks = len(chunk_off) - 1
        rng = np.random.default_rng(epoch_seed)
        order = np.ascontiguousarray(rng.permutation(n_chunks).astype(np.int32))
        self.lib.train_v27_joint_epoch_c(
            n_chunks, _ptr(chunk_off, ctypes.c_int32), _ptr(order, ctypes.c_int32),
            _ptr(ids, ctypes.c_uint16), _ptr(tok_to_cls, ctypes.c_uint8), _ptr(tok_to_loc, ctypes.c_uint8),
            _ptr(cls_off, ctypes.c_uint16), _ptr(wrd_off_u64, ctypes.c_uint64),
            _ptr(base_cls, ctypes.c_int16),
            _ptr(base_wrd, ctypes.c_int16) if (self.H_s2 > 0 and base_wrd is not None) else None,
            _ptr(feat_table, ctypes.c_uint16),
            self.K_in, self.N_in, self.V_cls, self.V_wrd, self.H1, self.n_groups, self.H_s2, self.train_l1,
            self.in_u_sh, self.in_g_rsh, self.rec_u_sh, self.rec_g_rsh, self.out_cls_rsh, self.out_wrd_rsh, self.s2_cred_rsh,
            batch_chunks, step_cls, step_wrd, step_w, step_g, margin_h, wd_shift, wd_shift_wrd,
            _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN,
            _ptr(self.W1_u_in, ctypes.c_int16), _ptr(self.W1_g_in, ctypes.c_int16),
            _ptr(self.W1_u_rec, ctypes.c_int16), _ptr(self.W1_g_rec, ctypes.c_int16),
            _ptr(self.b1_u, ctypes.c_int32), _ptr(self.b1_g, ctypes.c_int32),
            _ptr(self.W_out_cls, ctypes.c_int16), _ptr(self.b_out_cls, ctypes.c_int32),
            _ptr(self.W_out_wrd, ctypes.c_int16), _ptr(self.b_out_wrd, ctypes.c_int32),
            _ptr(self.M1_u_in, ctypes.c_int32), _ptr(self.M1_g_in, ctypes.c_int32),
            _ptr(self.M1_u_rec, ctypes.c_int32), _ptr(self.M1_g_rec, ctypes.c_int32),
            _ptr(self.Mb1_u, ctypes.c_int32), _ptr(self.Mb1_g, ctypes.c_int32),
            _ptr(self.M_cls, ctypes.c_int32), _ptr(self.Mb_cls, ctypes.c_int32),
            _ptr(self.M_wrd, ctypes.c_int32), _ptr(self.Mb_wrd, ctypes.c_int32),
            _ptr(self.V1_u_in, ctypes.c_int32), _ptr(self.V1_g_in, ctypes.c_int32),
            _ptr(self.V1_u_rec, ctypes.c_int32), _ptr(self.V1_g_rec, ctypes.c_int32),
            _ptr(self.Vb1_u, ctypes.c_int32), _ptr(self.Vb1_g, ctypes.c_int32),
            _ptr(self.V_cls_rms, ctypes.c_int32), _ptr(self.Vb_cls_rms, ctypes.c_int32),
            _ptr(self.V_wrd_rms, ctypes.c_int32), _ptr(self.Vb_wrd_rms, ctypes.c_int32),
        )

    def eval_stream_int8(self, ids, feat_table, tok_to_cls, cls_off, wrd_off_u32=None, reset_mask=None, return_s1: bool = True):
        self.sync_int8()
        N = len(ids)
        out_dc = np.zeros((N, self.V_cls), dtype=np.int32)
        need_dw = (self.H_s2 > 0 and wrd_off_u32 is not None)
        out_dw = np.zeros(int(wrd_off_u32[-1]), dtype=np.int32) if need_dw else None
        out_s1 = np.zeros((N, self.H1), dtype=np.int8) if (return_s1 or need_dw) else None
        ns = ctypes.c_uint64(0)
        self.lib.eval_v27_int8_stream_c(
            N, _ptr(ids, ctypes.c_uint16), _ptr(reset_mask, ctypes.c_uint8), _ptr(feat_table, ctypes.c_uint16),
            _ptr(tok_to_cls, ctypes.c_uint8), _ptr(cls_off, ctypes.c_uint16),
            _ptr(wrd_off_u32, ctypes.c_uint32) if need_dw else None,
            self.K_in, self.N_in, self.V_cls, self.V_wrd, self.H1, self.n_groups, self.H_s2,
            self.in_u_sh, self.in_g_rsh, self.rec_u_sh, self.rec_g_rsh, self.out_cls_rsh, self.out_wrd_rsh,
            _ptr(self.W1_u_in_i8, ctypes.c_int8), _ptr(self.W1_g_in_i8, ctypes.c_int8),
            _ptr(self.W1_u_rec_i8, ctypes.c_int8), _ptr(self.W1_g_rec_i8, ctypes.c_int8),
            _ptr(self.b1_u, ctypes.c_int32), _ptr(self.b1_g, ctypes.c_int32),
            _ptr(self.W_out_cls_i8, ctypes.c_int8), _ptr(self.b_out_cls, ctypes.c_int32),
            _ptr(self.W_out_wrd_i8, ctypes.c_int8) if self.H_s2 > 0 else None,
            _ptr(self.b_out_wrd, ctypes.c_int32) if self.H_s2 > 0 else None,
            _ptr(out_dc, ctypes.c_int32),
            _ptr(out_dw, ctypes.c_int32) if need_dw else None,
            _ptr(out_s1, ctypes.c_int8) if out_s1 is not None else None,
            ctypes.byref(ns),
        )
        us_l1_s1 = (ns.value / 1000.0) / max(1, N - 1)
        return out_dc, out_dw, out_s1, us_l1_s1


def extract_stage12_base_for_v20(
    lib27, ids, prep, p2, a_cls, a_toks, a_wts, a_cnts,
    is_sparse: int, attn_cls_cap, attn_wrd_cap, dense=None, sp=None
):
    N = len(ids)
    V = len(prep["tok_to_cls"])
    y_cls = prep["tok_to_cls"][ids]
    wrd_off = np.zeros(N + 1, dtype=np.uint64)
    np.cumsum(prep["cls_sizes"][y_cls].astype(np.uint64), out=wrd_off[1:])
    out_cls = np.zeros((N, 256), dtype=np.int16)
    out_wrd = np.zeros(int(wrd_off[-1]), dtype=np.int16)

    is_tr = (N == len(prep["tr_cids"]))
    cids = prep["tr_cids"] if is_tr else prep["va_cids"]
    ccnt = prep["tr_ccnt"] if is_tr else prep["va_ccnt"]
    wids = prep["tr_wids"] if is_tr else prep["va_wids"]
    wcnt = prep["tr_wcnt"] if is_tr else prep["va_wcnt"]
    p2c  = p2["tr_p2c_cids"] if is_tr else p2["va_p2c_cids"]
    p2cc = p2["tr_p2c_ccnt"] if is_tr else p2["va_p2c_ccnt"]
    p2w  = p2["tr_p2w_cids"] if is_tr else p2["va_p2w_cids"]
    p2wc = p2["tr_p2w_ccnt"] if is_tr else p2["va_p2w_ccnt"]
    sb   = prep["tr_st_bits"] if is_tr else prep["va_st_bits"]
    sc   = prep["tr_st_cnt"] if is_tr else prep["va_st_cnt"]
    et   = prep["tr_etok"] if is_tr else prep["va_etok"]
    ech  = prep["tr_ech"] if is_tr else prep["va_ech"]
    ecnt = prep["tr_ecnt"] if is_tr else prep["va_ecnt"]

    def _g(d, k): return None if d is None else d.get(k, None)
    src = sp if is_sparse else dense
    lib27.extract_v20_stage12_base_c(
        N, V, 256, cids.shape[1], wids.shape[1], p2c.shape[1], p2w.shape[1], 16, is_sparse, 1,
        _ptr(ids, ctypes.c_uint16), _ptr(prep["mh_bits"], ctypes.c_uint8),
        _ptr(prep["tok_to_cls"], ctypes.c_uint8), _ptr(prep["tok_to_loc"], ctypes.c_uint8),
        _ptr(prep["cls_off"], ctypes.c_uint16), _ptr(wrd_off, ctypes.c_uint64),
        _ptr(cids, ctypes.c_uint32), _ptr(ccnt, ctypes.c_uint8),
        _ptr(wids, ctypes.c_uint32), _ptr(wcnt, ctypes.c_uint8),
        _ptr(p2c, ctypes.c_uint32), _ptr(p2cc, ctypes.c_uint8),
        _ptr(p2w, ctypes.c_uint32), _ptr(p2wc, ctypes.c_uint8),
        _ptr(sb, ctypes.c_uint8), _ptr(sc, ctypes.c_uint8),
        _ptr(et, ctypes.c_uint16), _ptr(ech, ctypes.c_uint8), _ptr(ecnt, ctypes.c_uint8),
        _ptr(a_cls, ctypes.c_uint8), _ptr(a_toks, ctypes.c_uint16), _ptr(a_wts, ctypes.c_uint8), _ptr(a_cnts, ctypes.c_uint8),
        _ptr(_g(dense, "W_cls_i8"), ctypes.c_int8), _ptr(_g(dense, "W_mh1_i8"), ctypes.c_int8),
        _ptr(_g(dense, "W_cls_st_i8"), ctypes.c_int8), _ptr(_g(dense, "W_p2_cls_i8"), ctypes.c_int8),
        _ptr(_g(dense, "W_acls_i8"), ctypes.c_int8),
        _ptr(_g(dense, "W_wrd_i8"), ctypes.c_int8), _ptr(_g(dense, "wrd_row_off"), ctypes.c_uint64),
        _ptr(_g(dense, "W_mh2_i8"), ctypes.c_int8), _ptr(_g(dense, "W_wrd_st_i8"), ctypes.c_int8),
        _ptr(_g(dense, "W_p2_wrd_i8"), ctypes.c_int8), _ptr(_g(dense, "p2w_row_off"), ctypes.c_uint64),
        _ptr(_g(sp, "c_rp"), ctypes.c_uint32), _ptr(_g(sp, "c_ci"), ctypes.c_uint8), _ptr(_g(sp, "c_vi8"), ctypes.c_int8),
        _ptr(_g(sp, "mh1_rp"), ctypes.c_uint32), _ptr(_g(sp, "mh1_ci"), ctypes.c_uint8), _ptr(_g(sp, "mh1_vi8"), ctypes.c_int8),
        _ptr(_g(sp, "cs_rp"), ctypes.c_uint32), _ptr(_g(sp, "cs_ci"), ctypes.c_uint8), _ptr(_g(sp, "cs_vi8"), ctypes.c_int8),
        _ptr(_g(sp, "p2c_rp"), ctypes.c_uint32), _ptr(_g(sp, "p2c_ci"), ctypes.c_uint8), _ptr(_g(sp, "p2c_vi8"), ctypes.c_int8),
        _ptr(_g(sp, "ac_rp"), ctypes.c_uint32), _ptr(_g(sp, "ac_ci"), ctypes.c_uint8), _ptr(_g(sp, "ac_vi8"), ctypes.c_int8),
        _ptr(_g(sp, "w_rp"), ctypes.c_uint32), _ptr(_g(sp, "w_ci"), ctypes.c_uint8), _ptr(_g(sp, "w_vi8"), ctypes.c_int8),
        _ptr(_g(sp, "mh2_rp"), ctypes.c_uint32), _ptr(_g(sp, "mh2_ci"), ctypes.c_uint8), _ptr(_g(sp, "mh2_vi8"), ctypes.c_int8),
        _ptr(_g(sp, "ws_rp"), ctypes.c_uint32), _ptr(_g(sp, "ws_ci"), ctypes.c_uint8), _ptr(_g(sp, "ws_vi8"), ctypes.c_int8),
        _ptr(_g(sp, "p2w_rp"), ctypes.c_uint32), _ptr(_g(sp, "p2w_ci"), ctypes.c_uint8), _ptr(_g(sp, "p2w_vi8"), ctypes.c_int8),
        _ptr(src["bias_cls"], ctypes.c_int32), _ptr(src["w_echo_cls"], ctypes.c_int32),
        _ptr(src["w_attn_cls"], ctypes.c_int32), _ptr(src["W_gate_cls_i8"], ctypes.c_int8), _ptr(attn_cls_cap, ctypes.c_int32),
        _ptr(src["bias_wrd"], ctypes.c_int32), _ptr(src["w_echo_wrd"], ctypes.c_int32),
        _ptr(src["w_attn_wrd"], ctypes.c_int32), _ptr(src["W_gate_wrd_i8"], ctypes.c_int8), _ptr(attn_wrd_cap, ctypes.c_int32),
        _ptr(out_cls, ctypes.c_int16), _ptr(out_wrd, ctypes.c_int16),
    )
    return out_cls, out_wrd, wrd_off


def eval_fused_v20_plus_v27(
    lib27, va_ids, val_bytes, prep, p2, va_atoks, va_awts, va_acnts, ht_all, attn_wrd_cap,
    base_ev, v27_mod, feat_table, va_reset, is_sparse: int, dense=None, sp=None
):
    """Exact bit-exact int8 fused evaluation: v20 + v27 Stage-1 + Stage-2 deltas + genuine Top-6 causal decode."""
    dc, dw, s1_va, us_l1_s1 = v27_mod.eval_stream_int8(
        va_ids, feat_table, prep["tok_to_cls"], prep["cls_off"],
        wrd_off_u32=base_ev["wrd_off"], reset_mask=va_reset, return_s1=True,
    )
    tot_cls = np.ascontiguousarray(base_ev["cls_scores"] + dc, dtype=np.int32)
    tot_wrd = np.ascontiguousarray(base_ev["wrd_scores"] + dw, dtype=np.int32) if dw is not None else base_ev["wrd_scores"]
    bpb_96, bpb_cal, bpb_c, bpb_w, tau_c, tau_w, cls_t1 = compute_exact_chain_rule_bpb(
        tot_cls, tot_wrd, base_ev["wrd_off"], va_ids,
        prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"], val_bytes,
    )
    t1_c = ctypes.c_int32(0)
    t3_c = ctypes.c_int32(0)
    s2_ns = ctypes.c_uint64(0)
    ht_k, ht_v, ht_m, ht2_k, ht2_v, ht2_m = ht_all
    src = sp if is_sparse else dense
    def _g(d, k): return None if d is None else d.get(k, None)
    lib27.eval_v27_fused_causal_top13_c(
        len(va_ids), len(prep["tok_to_cls"]), 256, prep["va_bkeys"].shape[1], p2["va_p2w_bkeys"].shape[1], 16,
        is_sparse, 1, v27_mod.H1, v27_mod.H_s2, v27_mod.out_wrd_rsh,
        _ptr(va_ids, ctypes.c_uint16), _ptr(prep["mh_bits"], ctypes.c_uint8),
        _ptr(prep["tok_to_cls"], ctypes.c_uint8), _ptr(prep["tok_to_loc"], ctypes.c_uint8),
        _ptr(prep["cls_off"], ctypes.c_uint16), _ptr(prep["cls_members"], ctypes.c_uint16),
        _ptr(tot_cls, ctypes.c_int32),
        _ptr(s1_va, ctypes.c_int8) if v27_mod.H_s2 > 0 else None,
        _ptr(v27_mod.W_out_wrd_i8, ctypes.c_int8) if v27_mod.H_s2 > 0 else None,
        _ptr(v27_mod.b_out_wrd, ctypes.c_int32) if v27_mod.H_s2 > 0 else None,
        _ptr(prep["va_bkeys"], ctypes.c_uint64), _ptr(prep["va_bcnt"], ctypes.c_uint8),
        _ptr(ht_k, ctypes.c_uint64), _ptr(ht_v, ctypes.c_uint32), ctypes.c_uint64(int(ht_m)),
        _ptr(p2["va_p2w_bkeys"], ctypes.c_uint64), _ptr(p2["va_p2w_bcnt"], ctypes.c_uint8),
        _ptr(ht2_k, ctypes.c_uint64), _ptr(ht2_v, ctypes.c_uint32), ctypes.c_uint64(int(ht2_m)),
        _ptr(prep["va_st_bits"], ctypes.c_uint8), _ptr(prep["va_st_cnt"], ctypes.c_uint8),
        _ptr(prep["va_etok"], ctypes.c_uint16), _ptr(prep["va_ech"], ctypes.c_uint8), _ptr(prep["va_ecnt"], ctypes.c_uint8),
        _ptr(va_atoks, ctypes.c_uint16), _ptr(va_awts, ctypes.c_uint8), _ptr(va_acnts, ctypes.c_uint8),
        _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN,
        _ptr(_g(dense, "W_wrd_i8"), ctypes.c_int8), _ptr(_g(dense, "wrd_row_off"), ctypes.c_uint64),
        _ptr(_g(dense, "W_mh2_i8"), ctypes.c_int8), _ptr(_g(dense, "W_wrd_st_i8"), ctypes.c_int8),
        _ptr(_g(dense, "W_p2_wrd_i8"), ctypes.c_int8), _ptr(_g(dense, "p2w_row_off"), ctypes.c_uint64),
        _ptr(_g(sp, "w_rp"), ctypes.c_uint32), _ptr(_g(sp, "w_ci"), ctypes.c_uint8), _ptr(_g(sp, "w_vi8"), ctypes.c_int8),
        _ptr(_g(sp, "mh2_rp"), ctypes.c_uint32), _ptr(_g(sp, "mh2_ci"), ctypes.c_uint8), _ptr(_g(sp, "mh2_vi8"), ctypes.c_int8),
        _ptr(_g(sp, "ws_rp"), ctypes.c_uint32), _ptr(_g(sp, "ws_ci"), ctypes.c_uint8), _ptr(_g(sp, "ws_vi8"), ctypes.c_int8),
        _ptr(_g(sp, "p2w_rp"), ctypes.c_uint32), _ptr(_g(sp, "p2w_ci"), ctypes.c_uint8), _ptr(_g(sp, "p2w_vi8"), ctypes.c_int8),
        _ptr(src["bias_wrd"], ctypes.c_int32), _ptr(src["w_echo_wrd"], ctypes.c_int32),
        _ptr(src["w_attn_wrd"], ctypes.c_int32), _ptr(src["W_gate_wrd_i8"], ctypes.c_int8),
        _ptr(attn_wrd_cap, ctypes.c_int32), ctypes.byref(t1_c), ctypes.byref(t3_c), ctypes.byref(s2_ns),
    )
    n_ev = len(va_ids) - 1
    us_s2 = (s2_ns.value / 1000.0) / float(n_ev)
    return {
        "bpb_cal": bpb_cal, "bpb_96": bpb_96, "bpb_c": bpb_c, "bpb_w": bpb_w,
        "tau_c": tau_c, "tau_w": tau_w, "cls_top1": cls_t1,
        "top1": t1_c.value * 100.0 / n_ev, "top3": t3_c.value * 100.0 / n_ev,
        "us_v20": base_ev["us_tok"], "us_v27_l1": us_l1_s1, "us_v27_s2": us_s2,
        "us_tok": base_ev["us_tok"] + us_l1_s1 + us_s2,
        "cls_scores": tot_cls, "wrd_scores": tot_wrd, "wrd_off": base_ev["wrd_off"],
        "s1_va": s1_va, "dc_std": float(dc[1:].std() / 96.0),
        "dw_std": float(dw.std() / 96.0) if dw is not None else 0.0,
    }


def generate_v27_rollout(
    lib27, lib19, prompt_ids: np.ndarray, max_new: int, top_k: int, seed: int,
    prep, p2, sig_syn, sig_doc, q_next, ht_all, attn_cls_cap, attn_wrd_cap,
    sp_v20, v27_mod=None, feat_table=None, is_sparse: int = 1, dense_v20=None
) -> np.ndarray:
    """True live causal rollout of v20 + v27 (Joint Stage-1 + Stage-2 steering + Guardrail-2 + 3-gram no-repeat)."""
    V = len(prep["tok_to_cls"])
    E_max = 16
    ids_list = [int(x) for x in prompt_ids]
    rng_state = ctypes.c_uint64(seed)
    src = sp_v20 if is_sparse else dense_v20
    rec_pen = (int(src["w_attn_wrd"].sum()) + int(src["w_echo_wrd"].max()) + 96) if top_k > 1 else 0
    ht_k, ht_v, ht_m, ht2_k, ht2_v, ht2_m = ht_all
    cls_keys = prep["cls_keys"]
    p2c_keys = p2["p2c_keys"]
    mh_bits = prep["mh_bits"]
    tok_to_cls = prep["tok_to_cls"]
    pos_tok = prep["pos_tok"]
    nl_id = int(prep["nl_id"])
    def _g(d, k): return None if d is None else d.get(k, None)

    for _step in range(max_new):
        seq = np.array(ids_list + [0], dtype=np.uint16)
        L = len(seq)
        idx = L - 1

        st_bits = np.zeros((L, 12), dtype=np.uint8)
        st_cnt  = np.zeros(L, dtype=np.uint8)
        doc_top = np.zeros((L, 2), dtype=np.uint8)
        toptop  = np.zeros(L, dtype=np.uint8)
        etok    = np.zeros((L, E_max), dtype=np.uint16)
        ech     = np.zeros((L, E_max), dtype=np.uint8)
        ecnt    = np.zeros(L, dtype=np.uint8)
        lib19.extract_v19_multihot_state_and_cache(
            L, E_max, _ptr(seq, ctypes.c_uint16), _ptr(pos_tok, ctypes.c_uint8),
            _ptr(prep["topic_tok"], ctypes.c_uint8), _ptr(tok_to_cls, ctypes.c_uint8),
            _ptr(mh_bits, ctypes.c_uint8), _ptr(prep["is_glue"], ctypes.c_uint8),
            _ptr(prep["parity_toks"], ctypes.c_uint16), _ptr(prep["rare_tok"], ctypes.c_uint8),
            ctypes.c_uint16(nl_id),
            _ptr(st_bits, ctypes.c_uint8), _ptr(st_cnt, ctypes.c_uint8),
            _ptr(doc_top, ctypes.c_uint8), _ptr(toptop, ctypes.c_uint8),
            _ptr(etok, ctypes.c_uint16), _ptr(ech, ctypes.c_uint8), _ptr(ecnt, ctypes.c_uint8),
        )

        s1_tiers = compute_stage1_tier_keys(seq, tok_to_cls, pos_tok, toptop, scale_mult=1)
        c1_list = []
        for keys, valid, _, _ in s1_tiers:
            if valid[idx]:
                k = keys[idx]
                pos = int(np.searchsorted(cls_keys, k))
                if pos < len(cls_keys) and cls_keys[pos] == k:
                    c1_list.append(pos)
        cls_cids_1 = np.array(c1_list, dtype=np.uint32)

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

        s2_tiers = compute_stage2_base_tiers(seq, tok_to_cls, pos_tok, toptop, scale_mult=1)
        wrd_bkeys_1 = np.array([keys[idx] for keys, valid, _, _ in s2_tiers if valid[idx]], dtype=np.uint64)
        p2w_b = []
        if idx >= 1 and dt0 < 128: p2w_b.append((31 << 56) | (dt0 << 21) | (t1 << 8))
        if idx >= 1 and dt1 < 128: p2w_b.append((32 << 56) | (dt1 << 21) | (t1 << 8))
        if idx >= 2: p2w_b.append((33 << 56) | (s2 << 21) | (t1 << 8))
        if idx >= 2 and dt0 < 128: p2w_b.append((34 << 56) | (dt0 << 34) | (t2 << 21) | (t1 << 8))
        if idx >= 2: p2w_b.append((35 << 56) | (s2 << 15) | (s1 << 8))
        if idx >= 4: p2w_b.append((36 << 56) | ((t4 & 0x7FF) << 47) | (t3 << 34) | (t2 << 21) | (t1 << 8))
        p2w_bkeys_1 = np.array(p2w_b, dtype=np.uint64)

        ext_dc_1 = None
        ext_s1_s2 = None
        H_s2 = 0
        out_wrd_rsh = 0
        W_wrd_ptr = None
        b_wrd_ptr = None
        if v27_mod is not None:
            dc_all, _, s1_all, _ = v27_mod.eval_stream_int8(seq, feat_table, tok_to_cls, prep["cls_off"], wrd_off_u32=None, reset_mask=None, return_s1=True)
            ext_dc_1 = np.ascontiguousarray(dc_all[idx], dtype=np.int32)
            if v27_mod.H_s2 > 0:
                H_s2 = v27_mod.H_s2
                out_wrd_rsh = v27_mod.out_wrd_rsh
                ext_s1_s2 = np.ascontiguousarray(s1_all[idx, v27_mod.H1 - H_s2:], dtype=np.int8)
                W_wrd_ptr = _ptr(v27_mod.W_out_wrd_i8, ctypes.c_int8)
                b_wrd_ptr = _ptr(v27_mod.b_out_wrd, ctypes.c_int32)

        rec = np.array([x for x in ids_list[-12:] if tok_to_cls[x] >= 24], dtype=np.uint16)
        seq_prefix = np.ascontiguousarray(ids_list, dtype=np.uint16)
        st_1 = np.ascontiguousarray(st_bits[idx, :st_cnt[idx]], dtype=np.uint8)
        et_1 = np.ascontiguousarray(etok[idx, :ecnt[idx]], dtype=np.uint16)
        ec_1 = np.ascontiguousarray(ech[idx, :ecnt[idx]], dtype=np.uint8)

        nxt = lib27.decode_next_v27_fused_int8(
            len(seq_prefix), V, 256, is_sparse, top_k,
            _ptr(seq_prefix, ctypes.c_uint16), _ptr(mh_bits, ctypes.c_uint8),
            _ptr(tok_to_cls, ctypes.c_uint8), _ptr(prep["tok_to_loc"], ctypes.c_uint8),
            _ptr(prep["cls_off"], ctypes.c_uint16), _ptr(prep["cls_members"], ctypes.c_uint16),
            _ptr(prep["rare_tok"], ctypes.c_uint8),
            _ptr(sig_syn, ctypes.c_uint64), _ptr(sig_doc, ctypes.c_uint64), _ptr(q_next, ctypes.c_uint64),
            _ptr(cls_cids_1, ctypes.c_uint32), len(cls_cids_1),
            _ptr(p2c_cids_1, ctypes.c_uint32), len(p2c_cids_1),
            _ptr(wrd_bkeys_1, ctypes.c_uint64), len(wrd_bkeys_1),
            _ptr(p2w_bkeys_1, ctypes.c_uint64), len(p2w_bkeys_1),
            _ptr(ht_k, ctypes.c_uint64), _ptr(ht_v, ctypes.c_uint32), ctypes.c_uint64(int(ht_m)),
            _ptr(ht2_k, ctypes.c_uint64), _ptr(ht2_v, ctypes.c_uint32), ctypes.c_uint64(int(ht2_m)),
            _ptr(st_1, ctypes.c_uint8), len(st_1),
            _ptr(et_1, ctypes.c_uint16), _ptr(ec_1, ctypes.c_uint8), len(et_1),
            _ptr(rec, ctypes.c_uint16), len(rec), rec_pen,
            _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN, _ptr(ATTN_LUT_NP, ctypes.c_int32), ATTN_LUT_LEN,
            _ptr(ext_dc_1, ctypes.c_int32), _ptr(ext_s1_s2, ctypes.c_int8), W_wrd_ptr, b_wrd_ptr, H_s2, out_wrd_rsh,
            _ptr(_g(dense_v20, "W_cls_i8"), ctypes.c_int8), _ptr(_g(dense_v20, "W_mh1_i8"), ctypes.c_int8),
            _ptr(_g(dense_v20, "W_cls_st_i8"), ctypes.c_int8), _ptr(_g(dense_v20, "W_p2_cls_i8"), ctypes.c_int8),
            _ptr(_g(dense_v20, "W_acls_i8"), ctypes.c_int8),
            _ptr(_g(dense_v20, "W_wrd_i8"), ctypes.c_int8), _ptr(_g(dense_v20, "wrd_row_off"), ctypes.c_uint64),
            _ptr(_g(dense_v20, "W_mh2_i8"), ctypes.c_int8), _ptr(_g(dense_v20, "W_wrd_st_i8"), ctypes.c_int8),
            _ptr(_g(dense_v20, "W_p2_wrd_i8"), ctypes.c_int8), _ptr(_g(dense_v20, "p2w_row_off"), ctypes.c_uint64),
            _ptr(_g(sp_v20, "c_rp"), ctypes.c_uint32), _ptr(_g(sp_v20, "c_ci"), ctypes.c_uint8), _ptr(_g(sp_v20, "c_vi8"), ctypes.c_int8),
            _ptr(_g(sp_v20, "mh1_rp"), ctypes.c_uint32), _ptr(_g(sp_v20, "mh1_ci"), ctypes.c_uint8), _ptr(_g(sp_v20, "mh1_vi8"), ctypes.c_int8),
            _ptr(_g(sp_v20, "cs_rp"), ctypes.c_uint32), _ptr(_g(sp_v20, "cs_ci"), ctypes.c_uint8), _ptr(_g(sp_v20, "cs_vi8"), ctypes.c_int8),
            _ptr(_g(sp_v20, "p2c_rp"), ctypes.c_uint32), _ptr(_g(sp_v20, "p2c_ci"), ctypes.c_uint8), _ptr(_g(sp_v20, "p2c_vi8"), ctypes.c_int8),
            _ptr(_g(sp_v20, "ac_rp"), ctypes.c_uint32), _ptr(_g(sp_v20, "ac_ci"), ctypes.c_uint8), _ptr(_g(sp_v20, "ac_vi8"), ctypes.c_int8),
            _ptr(_g(sp_v20, "w_rp"), ctypes.c_uint32), _ptr(_g(sp_v20, "w_ci"), ctypes.c_uint8), _ptr(_g(sp_v20, "w_vi8"), ctypes.c_int8),
            _ptr(_g(sp_v20, "mh2_rp"), ctypes.c_uint32), _ptr(_g(sp_v20, "mh2_ci"), ctypes.c_uint8), _ptr(_g(sp_v20, "mh2_vi8"), ctypes.c_int8),
            _ptr(_g(sp_v20, "ws_rp"), ctypes.c_uint32), _ptr(_g(sp_v20, "ws_ci"), ctypes.c_uint8), _ptr(_g(sp_v20, "ws_vi8"), ctypes.c_int8),
            _ptr(_g(sp_v20, "p2w_rp"), ctypes.c_uint32), _ptr(_g(sp_v20, "p2w_ci"), ctypes.c_uint8), _ptr(_g(sp_v20, "p2w_vi8"), ctypes.c_int8),
            _ptr(src["bias_cls"], ctypes.c_int32), _ptr(src["w_echo_cls"], ctypes.c_int32),
            _ptr(src["w_attn_cls"], ctypes.c_int32), _ptr(src["W_gate_cls_i8"], ctypes.c_int8), _ptr(attn_cls_cap, ctypes.c_int32),
            _ptr(src["bias_wrd"], ctypes.c_int32), _ptr(src["w_echo_wrd"], ctypes.c_int32),
            _ptr(src["w_attn_wrd"], ctypes.c_int32), _ptr(src["W_gate_wrd_i8"], ctypes.c_int8), _ptr(attn_wrd_cap, ctypes.c_int32),
            ctypes.byref(rng_state),
        )
        ids_list.append(int(nxt))
    return np.array(ids_list, dtype=np.uint16)


def run_entity_latch_interpretability_probe(v27_mod, s1_va, va_ids, vocab, prep):
    """Inspect WHICH slow Bank-3 latches (s1[H1-H_s2 .. H1-1]) specialized for which domain entities!"""
    print("\n--- [DIAG 5] Unsupervised Stage-2 Entity Latch Interpretability Probe (Bank 3: s1[192..255]) ---")
    s2_off = v27_mod.H1 - v27_mod.H_s2
    W_wrd = v27_mod.W_out_wrd_i8  # (H_s2, V) in class-contiguous slot order
    cls_members = prep["cls_members"]
    cls_off = prep["cls_off"]
    cls_sizes = prep["cls_sizes"]
    is_glue = prep["is_glue"]

    # Map slot index (coff + m) -> token ID, masking out singleton classes and glue tokens
    slot_to_tok = cls_members.astype(np.int32)
    valid_slot = np.zeros(len(slot_to_tok), dtype=bool)
    for c in range(256):
        if cls_sizes[c] > 1:
            c0, c1 = int(cls_off[c]), int(cls_off[c + 1])
            for s in range(c0, c1):
                tk = int(slot_to_tok[s])
                st = vocab[tk].strip()
                if (not is_glue[tk]) and len(st) >= 3 and st.isalpha():
                    valid_slot[s] = True

    # Score each Bank-3 latch by its peak Stage-2 lexical selectivity (mean |top-8 weights| on content words)
    # and also check its learned hold-gate bias b1_g (timescale!)
    latch_scores = []
    for k in range(v27_mod.H_s2):
        row = W_wrd[k].astype(np.int32)
        pos_w = np.where(valid_slot, row, -999)
        neg_w = np.where(valid_slot, -row, -999)
        top_p = np.argsort(-pos_w)[:8]
        top_n = np.argsort(-neg_w)[:8]
        strength = float(pos_w[top_p].mean() + neg_w[top_n].mean())
        al_bias = max(0, min(16, (int(v27_mod.b1_g[s2_off + k]) // 64 + 64) >> 3))
        act_rate = float((s1_va[1:, s2_off + k] > 0).mean() * 100.0)
        p_words = [f"{vocab[int(slot_to_tok[s])].strip()}({int(row[s]):+d})" for s in top_p[:6]]
        n_words = [f"{vocab[int(slot_to_tok[s])].strip()}({int(row[s]):+d})" for s in top_n[:6]]
        latch_scores.append((strength, s2_off + k, al_bias, act_rate, p_words, n_words))

    latch_scores.sort(reverse=True)
    print(f"  Showing Top-8 most selective Stage-2 steering latches (purely unsupervised Int-eProp + Int-TP, ZERO dictionaries):")
    for strength, j, al_b, act_r, pw, nw in latch_scores[:8]:
        print(f"    Latch h1[{j:3d}] (alpha_bias={al_b:2d}/16, +1 rate={act_r:4.1f}%):")
        print(f"      s=+1 promotes: {', '.join(pw)}")
        print(f"      s=-1 promotes: {', '.join(nw)}")


def run_v27_wt2(lib27, lib26, stage: str = "all", only: str = "", epochs: int = 2, max_ep_run: int = 2):
    only_set = set(x.strip() for x in only.split(",") if x.strip()) if only else None
    print("\n" + "=" * 126)
    print(f"v27 — JOINT STAGE-1 + STAGE-2 RECURRENT ENTITY STEERING [stage={stage}, only={only or 'ALL'}, epochs={epochs}]")
    print("Block-Recurrent 4x64 (H1=256) + Stage-2 Entity Readout (W_out_wrd) + Joint Int-TP Credit | Strict Equal-Byte 4M / 8M / Full")
    print("=" * 126)

    sp_dir_v26 = "/tmp/v26_wt2_sp_cache"
    sp_dir_v27 = "/tmp/v27_wt2_sp_cache"
    ckpt_dir = "/tmp/v27_wt2_ckpts"
    os.makedirs(sp_dir_v27, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    lib19 = load_v19_kernel()
    lib20 = load_v20_kernel()

    b2 = get_wikitext2_bpe8192()
    tr_ids = np.ascontiguousarray(b2["train_full_ids"], dtype=np.uint16)
    va_ids = np.ascontiguousarray(b2["val_100k_ids"], dtype=np.uint16)
    val_bytes = int(b2["val_100k_bytes"])
    vocab = b2["vocab"]
    V = len(vocab)
    bpe = FastHeapBPE(V)
    bpe.vocab = b2["vocab"]; bpe.merges = b2["merges"]
    bpe.char_to_id = b2["char_to_id"]; bpe.merge_rank = {p: i for i, p in enumerate(bpe.merges)}

    t0 = time.time()
    pr_npz = np.load("/tmp/v24_wt2_prep.npz")
    prep = {k: pr_npz[k] for k in pr_npz.files}
    prep["nl_id"] = int(prep["nl_id_arr"][0])

    ck1 = np.load("/tmp/v19_wt2_pass1.npz")
    W_cls, W_mh1, W_cls_st = ck1["W_cls"], ck1["W_mh1"], ck1["W_cls_st"]
    W_wrd, W_mh2, W_wrd_st = ck1["W_wrd"], ck1["W_mh2"], ck1["W_wrd_st"]

    ck2 = np.load("/tmp/v19_wt2_pass2.npz")
    W_p2_cls, W_p2_wrd = ck2["W_p2_cls"], ck2["W_p2_wrd"]
    p2 = {k: ck2[k] for k in ck2.files if k not in ("W_p2_cls", "W_p2_wrd")}
    p2["n_C_p2c"] = len(p2["p2c_keys"]); p2["n_C_p2w"] = len(p2["p2w_keys"])

    cka = np.load("/tmp/v20_wt2_attn.npz")
    sig_syn, sig_doc, q_next = cka["sig_syn"], cka["sig_doc"], cka["q_next"]
    tr_acls, tr_atoks, tr_awts, tr_acnts = cka["tr_acls"], cka["tr_atoks"], cka["tr_awts"], cka["tr_acnts"]
    va_acls, va_atoks, va_awts, va_acnts = cka["va_acls"], cka["va_atoks"], cka["va_awts"], cka["va_acnts"]
    probe_mask = cka["probe_mask"]

    ck3 = np.load("/tmp/v20_wt2_pass3.npz")
    W_acls = ck3["W_acls"]
    bias_cls, w_echo_cls, w_attn_cls, W_gate_cls = ck3["bias_cls"], ck3["w_echo_cls"], ck3["w_attn_cls"], ck3["W_gate_cls"]
    bias_wrd, w_echo_wrd, w_attn_wrd, W_gate_wrd = ck3["bias_wrd"], ck3["w_echo_wrd"], ck3["w_attn_wrd"], ck3["W_gate_wrd"]

    ht_keys, ht_vals, ht_mask = build_ht(lib20, prep["wrd_keys"])
    ht2_keys, ht2_vals, ht2_mask = build_ht(lib20, p2["p2w_keys"])
    ht_all = (ht_keys, ht_vals, ht_mask, ht2_keys, ht2_vals, ht2_mask)

    vocab_bytes = sum(len(s.encode("utf-8")) + 1 for s in vocab) + len(b2["merges"]) * 4
    v19_meta_bytes = vocab_bytes + V * 6 + 257 * 2 + 256 * 2 + V * 2 + V * 8
    v20_attn_bytes = V * 16 * 3 + 256 * 4 * 2
    overhead_kb = (v19_meta_bytes + v20_attn_bytes) / 1024.0

    echo_cls_cap = np.array([288, 224, 160, 128, 128], dtype=np.int32)
    echo_wrd_cap = np.array([384, 288, 192, 160, 192], dtype=np.int32)
    attn_cls_cap = np.array([320, 256, 224, 192], dtype=np.int32)
    attn_wrd_cap = np.array([448, 352, 288, 256], dtype=np.int32)

    feat_mh  = np.ascontiguousarray(prep["mh_bits"].astype(np.uint16))
    feat_lex = build_mh_lex_bloom_table(prep["mh_bits"], prep["is_glue"])

    nl_id = prep["nl_id"]
    tr_reset = np.zeros(len(tr_ids), dtype=np.uint8)
    tr_reset[2:] = ((tr_ids[1:-1] == nl_id) & (tr_ids[:-2] == nl_id)).astype(np.uint8)
    va_reset = np.zeros(len(va_ids), dtype=np.uint8)
    va_reset[2:] = ((va_ids[1:-1] == nl_id) & (va_ids[:-2] == nl_id)).astype(np.uint8)
    tr_chunks = build_chunks_from_boundaries(len(tr_ids), tr_reset, chunk_len=128)

    # Exact v27 module footprints
    kb_s1_256  = V27EntitySteerModule(lib27, 256, 8,  256, V, H1=256, n_groups=4, H_s2=0).footprint_kb()
    kb_c32_mh  = V27EntitySteerModule(lib27, 256, 8,  256, V, H1=256, n_groups=4, H_s2=32).footprint_kb()
    kb_c32_lx  = V27EntitySteerModule(lib27, 512, 10, 256, V, H1=256, n_groups=4, H_s2=32).footprint_kb()
    kb_j64_mh  = V27EntitySteerModule(lib27, 256, 8,  256, V, H1=256, n_groups=4, H_s2=64).footprint_kb()
    kb_j64_lx  = V27EntitySteerModule(lib27, 512, 10, 256, V, H1=256, n_groups=4, H_s2=64).footprint_kb()
    print(f"  Loaded WT2 checkpoints ({time.time()-t0:.1f}s) | Static Overhead={overhead_kb:.1f} KB")
    print(f"  Exact v27 Footprints (4x64=256 latches): S1-Only={kb_s1_256:.1f} KB | "
          f"H_s2=32 MH={kb_c32_mh:.1f} KB / Lex={kb_c32_lx:.1f} KB | "
          f"H_s2=64 MH={kb_j64_mh:.1f} KB / Lex={kb_j64_lx:.1f} KB")

    # Strict equal-byte v20 sparse caches
    sp_specs = {
        "4m":     (os.path.join(sp_dir_v26, "sp_4m.npz"),     4.00),
        "4m_v26": (os.path.join(sp_dir_v26, "sp_4m_t.npz"),   4.00 - 145.3 / 1024.0),
        "4m_c32": (os.path.join(sp_dir_v27, "sp_4m_c32.npz"), 4.00 - kb_c32_mh / 1024.0),
        "4m_l32": (os.path.join(sp_dir_v27, "sp_4m_l32.npz"), 4.00 - kb_c32_lx / 1024.0),
        "8m":     (os.path.join(sp_dir_v26, "sp_8m.npz"),     8.00),
        "8m_v26": (os.path.join(sp_dir_v26, "sp_8m_t.npz"),   8.00 - 145.3 / 1024.0),
        "8m_s1":  (os.path.join(sp_dir_v27, "sp_8m_s1.npz"),  8.00 - kb_s1_256 / 1024.0),
        "8m_mh":  (os.path.join(sp_dir_v27, "sp_8m_mh.npz"),  8.00 - kb_j64_mh / 1024.0),
        "8m_lx":  (os.path.join(sp_dir_v27, "sp_8m_lx.npz"),  8.00 - kb_j64_lx / 1024.0),
    }

    need_pool = any(not os.path.exists(p) for p, _ in sp_specs.values())
    pool = None
    if need_pool:
        t_pl = time.time()
        pool = prepare_v20_prune_pool(
            W_cls, W_mh1, W_cls_st, prep["cls_hits"],
            W_wrd, prep["wrd_row_off"], prep["wrd_hits"], W_mh2, W_wrd_st,
            W_p2_cls, p2["p2c_hits"], W_p2_wrd, p2["p2w_row_off"], p2["p2w_hits"],
            W_acls, prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_members"],
            max_budget_kb=8.0 * 1024.0, overhead_kb=overhead_kb,
        )
        print(f"  Prepared v20 prune pool in {time.time()-t_pl:.1f}s")

    _sp_mem = {}
    def _get_sp(key):
        if key in _sp_mem:
            return _sp_mem[key]
        path, mb = sp_specs[key]
        if os.path.exists(path):
            sp = _load_sp_dict(path)
            ev = evaluate_v20_with_scores(
                lib20, va_ids, val_bytes, prep["mh_bits"], prep["tok_to_cls"], prep["tok_to_loc"],
                prep["cls_off"], prep["cls_members"], prep["cls_sizes"],
                prep["rare_tok"], sig_syn, sig_doc, q_next,
                prep["va_cids"], prep["va_ccnt"], prep["va_wids"], prep["va_wcnt"], prep["va_bkeys"], prep["va_bcnt"],
                ht_keys, ht_vals, ht_mask, p2, (ht2_keys, ht2_vals, ht2_mask),
                prep["va_st_bits"], prep["va_st_cnt"], prep["va_etok"], prep["va_ech"], prep["va_ecnt"],
                sp["bias_cls"], sp["w_echo_cls"], sp["w_attn_cls"], sp["W_gate_cls_i8"], attn_cls_cap,
                sp["bias_wrd"], sp["w_echo_wrd"], sp["w_attn_wrd"], sp["W_gate_wrd_i8"], attn_wrd_cap,
                is_sparse=1, use_attn=1, sparse=sp, probe_mask=probe_mask,
            )
        else:
            t_b = time.time()
            sp, ev = build_v20_budget_model(
                lib20, pool, mb, overhead_kb, prep, tr_ids, va_ids, val_bytes,
                tr_acls, tr_atoks, tr_awts, tr_acnts, sig_syn, sig_doc, q_next, p2,
                ht_all, bias_cls, w_echo_cls, w_attn_cls, W_gate_cls, attn_cls_cap,
                bias_wrd, w_echo_wrd, w_attn_wrd, W_gate_wrd, attn_wrd_cap,
                echo_cls_cap, echo_wrd_cap, probe_mask,
            )
            _save_sp_dict(path, sp)
            print(f"    Built & cached {key} ({sp['tot_kb']/1024.0:.3f} MB, target {mb:.3f} MB) | "
                  f"CalBPB={ev['bpb_cal']:.3f} (Cls={ev['bpb_c']:.3f}+Wrd={ev['bpb_w']:.3f}) | T1={ev['top1']:.2f}% ({time.time()-t_b:.1f}s)")
        _sp_mem[key] = (sp, ev)
        return sp, ev

    if stage == "prep_sp":
        for k in ("4m_c32", "4m_l32", "8m_s1", "8m_mh", "8m_lx"):
            sp, ev = _get_sp(k)
            print(f"  [READY] {k:<8s}: {sp['tot_kb']/1024.0:.3f} MB | CalBPB={ev['bpb_cal']:.3f} (Cls={ev['bpb_c']:.3f}+Wrd={ev['bpb_w']:.3f}) | T1={ev['top1']:.2f}%")
        return

    dense_full = {
        "W_cls_i8": _q8(W_cls), "W_mh1_i8": _q8(W_mh1), "W_cls_st_i8": _q8(W_cls_st),
        "W_p2_cls_i8": _q8(W_p2_cls), "W_acls_i8": _q8(W_acls),
        "W_wrd_i8": _q8(W_wrd), "wrd_row_off": prep["wrd_row_off"], "W_mh2_i8": _q8(W_mh2),
        "W_wrd_st_i8": _q8(W_wrd_st), "W_p2_wrd_i8": _q8(W_p2_wrd), "p2w_row_off": p2["p2w_row_off"],
        "bias_cls": bias_cls, "w_echo_cls": w_echo_cls, "w_attn_cls": w_attn_cls, "W_gate_cls_i8": _q8_gate(W_gate_cls),
        "bias_wrd": bias_wrd, "w_echo_wrd": w_echo_wrd, "w_attn_wrd": w_attn_wrd, "W_gate_wrd_i8": _q8_gate(W_gate_wrd),
    }
    nnz_all = sum(int((dense_full[k] != 0).sum()) for k in ("W_cls_i8","W_mh1_i8","W_cls_st_i8","W_p2_cls_i8","W_acls_i8","W_wrd_i8","W_mh2_i8","W_wrd_st_i8","W_p2_wrd_i8"))
    mb_full = (overhead_kb * 1024 + nnz_all * 2 + (len(prep["cls_hits"]) + len(prep["wrd_hits"]) + p2["n_C_p2c"] + p2["n_C_p2w"] + 1029) * 4) / (1024.0 * 1024.0)
    del W_cls, W_mh1, W_cls_st, W_wrd, W_mh2, W_wrd_st, W_p2_cls, W_p2_wrd, W_acls
    if pool is not None:
        del pool

    # --- [VERIFY] Bit-exact verification of Stage-1 + Stage-2 extractor & Top-6 causal decoder ---
    if stage == "verify":
        sp_8m, ev_8m = _get_sp("8m")
        bc_va, bw_va, wo_va = extract_stage12_base_for_v20(
            lib27, va_ids, prep, p2, va_acls, va_atoks, va_awts, va_acnts,
            1, attn_cls_cap, attn_wrd_cap, sp=sp_8m,
        )
        cls_diff = int(np.abs(bc_va[1:].astype(np.int32) - np.clip(ev_8m["cls_scores"][1:], -30000, 30000)).max())
        # Compare wrd_scores on all Mc > 1 positions
        max_w_diff = 0
        for t in range(1, len(va_ids)):
            yc = int(prep["tok_to_cls"][va_ids[t]])
            if prep["cls_sizes"][yc] > 1:
                o0, o1 = int(wo_va[t]), int(wo_va[t + 1])
                d = int(np.abs(bw_va[o0:o1].astype(np.int32) - np.clip(ev_8m["wrd_scores"][o0:o1], -30000, 30000)).max())
                if d > max_w_diff:
                    max_w_diff = d
        # Also verify zero-delta eval_v27_fused_causal_top13_c matches evaluate_v20_with_scores identically!
        zero_mod = V27EntitySteerModule(lib27, 256, 8, 256, V, H1=256, n_groups=4, H_s2=64)
        zero_mod.W_out_cls[:] = 0; zero_mod.b_out_cls[:] = 0
        zero_mod.W_out_wrd[:] = 0; zero_mod.b_out_wrd[:] = 0
        zero_mod.sync_int8()
        ev_z = eval_fused_v20_plus_v27(
            lib27, va_ids, val_bytes, prep, p2, va_atoks, va_awts, va_acnts, ht_all, attn_wrd_cap,
            ev_8m, zero_mod, feat_mh, va_reset, is_sparse=1, sp=sp_8m,
        )
        print(f"  [BIT-EXACT VERIFY] Stage-1 max_abs_diff={cls_diff} | Stage-2 max_abs_diff={max_w_diff}")
        print(f"  [ZERO-DELTA VERIFY] v20 T1={ev_8m['top1']:.4f}% T3={ev_8m['top3']:.4f}% BPB={ev_8m['bpb_cal']:.5f} vs "
              f"v27-zero T1={ev_z['top1']:.4f}% T3={ev_z['top3']:.4f}% BPB={ev_z['bpb_cal']:.5f} "
              f"(L1+S1={ev_z['us_v27_l1']:.2f} us/tok, S2-Top6={ev_z['us_v27_s2']:.2f} us/tok)")
        assert cls_diff == 0 and max_w_diff == 0, "Mismatch in Stage-1/2 base extraction!"
        assert abs(ev_8m["top1"] - ev_z["top1"]) < 1e-6 and abs(ev_8m["top3"] - ev_z["top3"]) < 1e-6, "Mismatch in Top-6 decode!"
        print("  [PASS] 100% BIT-EXACT VERIFICATION PASSED!")
        return

    # Lazy base cache (Stage-1 + Stage-2 train base logits)
    _base_cache = {}
    def _get_base(tag, is_sp, sp_m, dn_m):
        if tag not in _base_cache:
            t_ex = time.time()
            bc, bw, wo = extract_stage12_base_for_v20(
                lib27, tr_ids, prep, p2, tr_acls, tr_atoks, tr_awts, tr_acnts,
                is_sp, attn_cls_cap, attn_wrd_cap, dense=dn_m, sp=sp_m,
            )
            _base_cache[tag] = (bc, bw, wo)
            print(f"  Extracted frozen v20 ({tag}) Stage-1+2 train base logits in {time.time()-t_ex:.1f}s "
                  f"(cls={bc.nbytes/1e6:.1f} MB, wrd={bw.nbytes/1e6:.1f} MB)")
        return _base_cache[tag]

    def _train_or_load(key, label, base_fn, base_ev, base_mb, is_sparse, sp_m, dense_m,
                       N_in, K_in, feat_t, H1, n_groups, H_s2, train_l1, s2_cred_rsh, n_ep, seed):
        if only_set is not None and key not in only_set:
            return None, None, 0.0
        p_ck = os.path.join(ckpt_dir, f"res_{key}.npz")
        p_ep1 = os.path.join(ckpt_dir, f"res_{key}_ep1.npz")
        if os.path.exists(p_ck):
            mod = V27EntitySteerModule.load_ckpt(lib27, p_ck)
            ev_ep = eval_fused_v20_plus_v27(
                lib27, va_ids, val_bytes, prep, p2, va_atoks, va_awts, va_acnts, ht_all, attn_wrd_cap,
                base_ev, mod, feat_t, va_reset, is_sparse=is_sparse, dense=dense_m, sp=sp_m,
            )
            tot_mb = base_mb + mod.footprint_kb() / 1024.0
            print(
                f"    [{label} (cached)] {tot_mb:.2f} MB | CalBPB={ev_ep['bpb_cal']:.3f} (nat96={ev_ep['bpb_96']:.3f} | "
                f"Cls={ev_ep['bpb_c']:.3f} + Wrd={ev_ep['bpb_w']:.3f}) | T1={ev_ep['top1']:.2f}% T3={ev_ep['top3']:.2f}% "
                f"| {ev_ep['us_tok']:.2f} us/tok (L1={ev_ep['us_v27_l1']:.1f}+S2={ev_ep['us_v27_s2']:.1f})"
            )
            return mod, ev_ep, tot_mb

        bc_tr, bw_tr, wo_tr = base_fn()
        start_ep = 0
        if os.path.exists(p_ep1) and n_ep >= 2:
            mod = V27EntitySteerModule.load_ckpt(lib27, p_ep1)
            start_ep = 1
            print(f"    [{label}] Resuming from epoch-1 checkpoint {p_ep1}")
        else:
            mod = V27EntitySteerModule(
                lib27, N_in, K_in, 256, V, H1=H1, n_groups=n_groups, H_s2=H_s2,
                train_l1=train_l1, s2_cred_rsh=s2_cred_rsh, seed=seed,
            )

        t_tr = time.time()
        ev_ep = None
        eps_done_here = 0
        for ep in range(start_ep, n_ep):
            div = 1 if ep == 0 else (3 if n_ep == 2 else (2 if ep == 1 else 4))
            mod.train_epoch(
                tr_chunks, tr_ids, prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_off"], wo_tr,
                bc_tr, bw_tr if H_s2 > 0 else None, feat_t, epoch_seed=seed * 100 + ep,
                step_cls=max(2, 10 // div), step_wrd=max(2, 10 // div),
                step_w=max(2, 14 // div), step_g=max(2, 8 // div),
                batch_chunks=16, margin_h=256, wd_shift=10, wd_shift_wrd=9,
            )
            ev_ep = eval_fused_v20_plus_v27(
                lib27, va_ids, val_bytes, prep, p2, va_atoks, va_awts, va_acnts, ht_all, attn_wrd_cap,
                base_ev, mod, feat_t, va_reset, is_sparse=is_sparse, dense=dense_m, sp=sp_m,
            )
            print(
                f"    [{label}] ep {ep+1}/{n_ep} ({time.time()-t_tr:.1f}s) | "
                f"CalBPB={ev_ep['bpb_cal']:.3f} (nat96={ev_ep['bpb_96']:.3f} | Cls={ev_ep['bpb_c']:.3f} + Wrd={ev_ep['bpb_w']:.3f}) | "
                f"T1={ev_ep['top1']:.2f}% T3={ev_ep['top3']:.2f}% (ClsT1={ev_ep['cls_top1']:.2f}%) | "
                f"dc={ev_ep['dc_std']:.2f} dw={ev_ep['dw_std']:.2f} nats"
            )
            eps_done_here += 1
            if ep == 0 and n_ep >= 2:
                mod.save_ckpt(p_ep1, save_opt=True)
            if eps_done_here >= max_ep_run and (ep + 1) < n_ep:
                print(f"    [{label}] Paused cleanly after ep {ep+1}/{n_ep} (checkpointed at {p_ep1})")
                return mod, ev_ep, base_mb + mod.footprint_kb() / 1024.0
        mod.save_ckpt(p_ck, save_opt=False)
        if os.path.exists(p_ep1):
            os.remove(p_ep1)
        tot_mb = base_mb + mod.footprint_kb() / 1024.0
        return mod, ev_ep, tot_mb

    # ==================================================================================
    # STAGE 8M: CONTROLLED ABLATION MATRIX AT STRICT EQUAL-BYTE 8.00 MB
    # ==================================================================================
    if stage in ("all", "8m", "diag"):
        print("\n--- [STAGE 8M] Strict Equal-Byte 8.00 MB Controlled Ablation Matrix (Every Byte Strictly <= 8.00 MB!) ---")
        sp_8m_s1, ev_b_s1 = _get_sp("8m_s1")
        sp_8m_mh, ev_b_mh = _get_sp("8m_mh")
        sp_8m_lx, ev_b_lx = _get_sp("8m_lx")
        fn_s1 = lambda: _get_base("8m_s1", 1, sp_8m_s1, None)
        fn_mh = lambda: _get_base("8m_mh", 1, sp_8m_mh, None)
        fn_lx = lambda: _get_base("8m_lx", 1, sp_8m_lx, None)

        m_8m_frz, e_8m_frz, b_8m_frz = _train_or_load(
            "8m_frz",  "v27-A Frozen-L1 (256, S1+S2, MH)", fn_mh, ev_b_mh, sp_8m_mh["tot_kb"]/1024.0,
            1, sp_8m_mh, None, 256, 8,  feat_mh,  256, 4, 64, 0, 6, epochs, 2710,
        )
        m_8m_s1,  e_8m_s1,  b_8m_s1  = _train_or_load(
            "8m_s1",   "v27-B S1-Only Scale (256, MH)",    fn_s1, ev_b_s1, sp_8m_s1["tot_kb"]/1024.0,
            1, sp_8m_s1, None, 256, 8,  feat_mh,  256, 4, 0,  1, 6, epochs, 2711,
        )
        m_8m_mh,  e_8m_mh,  b_8m_mh  = _train_or_load(
            "8m_mh",   "v27-C Joint S1+S2 (256, MH)",      fn_mh, ev_b_mh, sp_8m_mh["tot_kb"]/1024.0,
            1, sp_8m_mh, None, 256, 8,  feat_mh,  256, 4, 64, 1, 6, epochs, 2712,
        )
        m_8m_lx,  e_8m_lx,  b_8m_lx  = _train_or_load(
            "8m_lx",   "v27-D Joint S1+S2 (256, MH+Lex)",  fn_lx, ev_b_lx, sp_8m_lx["tot_kb"]/1024.0,
            1, sp_8m_lx, None, 512, 10, feat_lex, 256, 4, 64, 1, 6, epochs, 2713,
        )
        _base_cache.clear()
        if stage == "8m":
            return

    # ==================================================================================
    # STAGE 4M: COMPACT EQUAL-BYTE 4.00 MB (H1=256, G=4, H_s2=32)
    # ==================================================================================
    if stage in ("all", "4m", "diag"):
        print("\n--- [STAGE 4M] Strict Equal-Byte 4.00 MB Compact Joint S1+S2 (H1=256, 4x64, H_s2=32) ---")
        sp_4m_c32, ev_b_4c = _get_sp("4m_c32")
        sp_4m_l32, ev_b_4l = _get_sp("4m_l32")
        fn_4c = lambda: _get_base("4m_c32", 1, sp_4m_c32, None)
        fn_4l = lambda: _get_base("4m_l32", 1, sp_4m_l32, None)

        m_4m_mh, e_4m_mh, b_4m_mh = _train_or_load(
            "4m_mh", "4M + v27-Compact S1+S2 (H_s2=32, MH)",     fn_4c, ev_b_4c, sp_4m_c32["tot_kb"]/1024.0,
            1, sp_4m_c32, None, 256, 8,  feat_mh,  256, 4, 32, 1, 6, epochs, 2720,
        )
        m_4m_lx, e_4m_lx, b_4m_lx = _train_or_load(
            "4m_lx", "4M + v27-Compact S1+S2 (H_s2=32, MH+Lex)", fn_4l, ev_b_4l, sp_4m_l32["tot_kb"]/1024.0,
            1, sp_4m_l32, None, 512, 10, feat_lex, 256, 4, 32, 1, 6, epochs, 2721,
        )
        _base_cache.clear()
        if stage == "4m":
            return

    # ==================================================================================
    # STAGE FULL: ASYMPTOTIC CEILING (UNPRUNED v20 67.03 MB + v27 JOINT S1+S2)
    # ==================================================================================
    if stage in ("all", "full", "diag"):
        print("\n--- [STAGE FULL] Asymptotic Ceiling (Unpruned v20 67.03 MB + v27 Joint S1+S2 H_s2=64) ---")
        ev_v20_full = evaluate_v20_with_scores(
            lib20, va_ids, val_bytes, prep["mh_bits"], prep["tok_to_cls"], prep["tok_to_loc"],
            prep["cls_off"], prep["cls_members"], prep["cls_sizes"],
            prep["rare_tok"], sig_syn, sig_doc, q_next,
            prep["va_cids"], prep["va_ccnt"], prep["va_wids"], prep["va_wcnt"], prep["va_bkeys"], prep["va_bcnt"],
            ht_keys, ht_vals, ht_mask, p2, (ht2_keys, ht2_vals, ht2_mask),
            prep["va_st_bits"], prep["va_st_cnt"], prep["va_etok"], prep["va_ech"], prep["va_ecnt"],
            bias_cls, w_echo_cls, w_attn_cls, dense_full["W_gate_cls_i8"], attn_cls_cap,
            bias_wrd, w_echo_wrd, w_attn_wrd, dense_full["W_gate_wrd_i8"], attn_wrd_cap,
            is_sparse=0, use_attn=1, dense=dense_full, probe_mask=probe_mask,
        )
        fn_fl = lambda: _get_base("Full", 0, None, dense_full)
        m_fl_mh, e_fl_mh, b_fl_mh = _train_or_load(
            "fl_mh", "Full + v27 Joint S1+S2 (256, MH)",     fn_fl, ev_v20_full, mb_full,
            0, None, dense_full, 256, 8,  feat_mh,  256, 4, 64, 1, 6, epochs, 2730,
        )
        m_fl_lx, e_fl_lx, b_fl_lx = _train_or_load(
            "fl_lx", "Full + v27 Joint S1+S2 (256, MH+Lex)", fn_fl, ev_v20_full, mb_full,
            0, None, dense_full, 512, 10, feat_lex, 256, 4, 64, 1, 6, epochs, 2731,
        )
        _base_cache.clear()
        if stage == "full":
            return

    # ==================================================================================
    # FULL DIAGNOSTIC REPORT: LOAD v20 & v26 WINNERS SIDE-BY-SIDE WITH v27!
    # ==================================================================================
    sp_4m, ev_v20_4m     = _get_sp("4m")
    sp_4m_v26, ev_4m_b26 = _get_sp("4m_v26")
    sp_8m, ev_v20_8m     = _get_sp("8m")
    sp_8m_v26, ev_8m_b26 = _get_sp("8m_v26")

    mod_v26_4m = V26BooleanProseModule.load_ckpt(lib26, "/tmp/v26_wt2_ckpts_bd0/res_4m_1l128.npz")
    ev_v26_4m  = eval_fused_v20_plus_v26(lib26, va_ids, val_bytes, prep, p2, va_atoks, va_awts, va_acnts, ht_all, attn_wrd_cap, ev_4m_b26, mod_v26_4m, feat_mh, va_reset, 1, sp=sp_4m_v26)
    mb_v26_4m  = sp_4m_v26["tot_kb"]/1024.0 + mod_v26_4m.footprint_kb()/1024.0

    mod_v26_8m = V26BooleanProseModule.load_ckpt(lib26, "/tmp/v26_wt2_ckpts_bd0/res_8m_1l128.npz")
    ev_v26_8m  = eval_fused_v20_plus_v26(lib26, va_ids, val_bytes, prep, p2, va_atoks, va_awts, va_acnts, ht_all, attn_wrd_cap, ev_8m_b26, mod_v26_8m, feat_mh, va_reset, 1, sp=sp_8m_v26)
    mb_v26_8m  = sp_8m_v26["tot_kb"]/1024.0 + mod_v26_8m.footprint_kb()/1024.0

    mod_v26_fl = V26BooleanProseModule.load_ckpt(lib26, "/tmp/v26_wt2_ckpts_bd0/res_fl_1l128.npz")
    ev_v26_fl  = eval_fused_v20_plus_v26(lib26, va_ids, val_bytes, prep, p2, va_atoks, va_awts, va_acnts, ht_all, attn_wrd_cap, ev_v20_full, mod_v26_fl, feat_mh, va_reset, 0, dense=dense_full)
    mb_v26_fl  = mb_full + mod_v26_fl.footprint_kb()/1024.0

    # Pick best 8M v27 Joint variant (MH vs MH+Lex)
    cands_8m = [
        ("v27-C(MH)",     m_8m_mh, e_8m_mh, sp_8m_mh, feat_mh),
        ("v27-D(MH+Lex)", m_8m_lx, e_8m_lx, sp_8m_lx, feat_lex),
    ]
    best_name, best_mod, best_ev, best_sp, best_ft = min(cands_8m, key=lambda x: x[2]["bpb_cal"])

    # [DIAG 1] OVERALL VAL-100KB EQUAL-BYTE TABLE
    print("\n" + "=" * 126)
    print("[DIAG 1] OVERALL VAL-100KB EQUAL-BYTE COMPARISON (25,443 toks / 100,000 B | ZERO FLOATS, ZERO BPTT)")
    print("=" * 126)
    rows = [
        ("v20 Unified Baseline (4.00 MB)",            sp_4m["tot_kb"]/1024.0, ev_v20_4m),
        ("v26 Winner: v20+1L(128, S1-only) <=4M",     mb_v26_4m,              ev_v26_4m),
        ("v27-Compact S1+S2 (256, H_s2=32, MH)",      b_4m_mh,                e_4m_mh),
        ("v27-Compact S1+S2 (256, H_s2=32, MH+Lex)",  b_4m_lx,                e_4m_lx),
        ("v20 Unified Baseline (8.00 MB)",            sp_8m["tot_kb"]/1024.0, ev_v20_8m),
        ("v26 Winner: v20+1L(128, S1-only) <=8M",     mb_v26_8m,              ev_v26_8m),
        ("v27-A Frozen-L1 (256, S1+S2, MH)",          b_8m_frz,               e_8m_frz),
        ("v27-B S1-Only Scale (256, MH)",             b_8m_s1,                e_8m_s1),
        ("v27-C Joint S1+S2 (256, H_s2=64, MH)",      b_8m_mh,                e_8m_mh),
        ("v27-D Joint S1+S2 (256, H_s2=64, MH+Lex)",  b_8m_lx,                e_8m_lx),
        ("v20 Unified Full Ceiling (67.03 MB)",       mb_full,                ev_v20_full),
        ("v26 Full + 1L(128, S1-only)",               mb_v26_fl,              ev_v26_fl),
        ("v27 Full + Joint S1+S2 (256, MH)",          b_fl_mh,                e_fl_mh),
        ("v27 Full + Joint S1+S2 (256, MH+Lex)",      b_fl_lx,                e_fl_lx),
    ]
    for lbl, mb, ev in rows:
        print(
            f"  {lbl:<42s} | {mb:5.2f} MB | CalBPB={ev['bpb_cal']:.3f} (nat96={ev['bpb_96']:.3f} | "
            f"Cls={ev['bpb_c']:.3f} + Wrd={ev['bpb_w']:.3f}) | T1={ev['top1']:5.2f}% T3={ev['top3']:5.2f}% "
            f"(ClsT1={ev['cls_top1']:5.2f}%) | {ev['us_tok']:5.2f} us/tok"
        )

    # [DIAG 2] 6 COMPOSITIONAL NOVELTY & LOCAL-PRIOR HIJACKING SLICES (8.00 MB)
    N_va = len(va_ids)
    tr_u = tr_ids.astype(np.uint64); va_u = va_ids.astype(np.uint64)
    bg_k, bg_c = np.unique((tr_u[:-1] << 13) | tr_u[1:], return_counts=True)
    tg_k, tg_c = np.unique((tr_u[:-2] << 26) | (tr_u[1:-1] << 13) | tr_u[2:], return_counts=True)
    va_bg = np.zeros(N_va, dtype=np.uint64); va_bg[2:] = (va_u[:-2] << 13) | va_u[1:-1]
    va_tg = np.zeros(N_va, dtype=np.uint64); va_tg[3:] = (va_u[:-3] << 26) | (va_u[1:-2] << 13) | va_u[2:-1]
    def _lkp(uk, uc, q):
        pos = np.searchsorted(uk, q); ok = pos < len(uk); ok[ok] &= (uk[pos[ok]] == q[ok])
        o = np.zeros(len(q), dtype=np.int64); o[ok] = uc[pos[ok]]; return o
    va_bg_cnt = _lkp(bg_k, bg_c, va_bg); va_tg_cnt = _lkp(tg_k, tg_c, va_tg)
    tok_freq = np.bincount(tr_ids, minlength=V)
    top10_toks = set(int(x) for x in np.argsort(-tok_freq)[:10])
    va_t1 = np.zeros(N_va, dtype=np.int32); va_t1[1:] = va_ids[:-1]
    is_top10_prev = np.array([int(t) in top10_toks for t in va_t1], dtype=bool)
    tok_blen = np.array([len(vocab[int(i)].encode("utf-8")) for i in va_ids], dtype=np.float64)
    valid_all = np.zeros(N_va, dtype=bool); valid_all[3:] = True

    def _ptb(ev):
        return per_token_bits_chain(ev["cls_scores"], ev["wrd_scores"], ev["wrd_off"], va_ids,
                                    prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"], ev["tau_c"], ev["tau_w"])

    b_v20 = _ptb(ev_v20_8m)
    b_v26 = _ptb(ev_v26_8m)
    b_frz = _ptb(e_8m_frz)
    b_s1  = _ptb(e_8m_s1)
    b_mh  = _ptb(e_8m_mh)
    b_lx  = _ptb(e_8m_lx)
    b_bst = _ptb(best_ev)
    is_post_surp = np.zeros(N_va, dtype=bool); is_post_surp[4:] = b_v20[3:-1] >= 6.0

    slices = [
        ("Seen Surface Trigrams (cnt>=5)",       valid_all & (va_tg_cnt >= 5)),
        ("Unseen Surface Trigrams (cnt==0)",     valid_all & (va_tg_cnt == 0)),
        ("Unseen/Rare Surface Bigrams (cnt<=2)", valid_all & (va_bg_cnt <= 2)),
        ("Local-Hijack: Top-10 Freq Prev Tok",   valid_all & is_top10_prev),
        ("Post-Surprise Recovery (prev>=6b)",    valid_all & is_post_surp),
        ("Zero-Exact-Match Recurring Probe",     valid_all & probe_mask),
    ]
    print("\n--- [DIAG 2] Compositional Novelty & Local-Prior Hijacking Slices (Strict 8.00 MB Equal-Byte) ---")
    print(f"  {'Slice':<38s} | {'Toks':>6s} | {'v20-8M':>6s} | {'v26-8M':>6s} | {'FrzL1':>6s} | {'S1-256':>6s} | {'v27-MH':>6s} | {'v27-Lx':>6s} | {'d(B-v26)':>8s}")
    print("  " + "-" * 116)
    for sname, mask in slices:
        tb = float(tok_blen[mask].sum())
        r0 = float(b_v20[mask].sum()) / tb
        r26 = float(b_v26[mask].sum()) / tb
        rf = float(b_frz[mask].sum()) / tb
        rs1 = float(b_s1[mask].sum()) / tb
        rmh = float(b_mh[mask].sum()) / tb
        rlx = float(b_lx[mask].sum()) / tb
        rb = float(b_bst[mask].sum()) / tb
        print(f"  {sname:<38s} | {int(mask.sum()):6d} | {r0:6.3f} | {r26:6.3f} | {rf:6.3f} | {rs1:6.3f} | {rmh:6.3f} | {rlx:6.3f} | {rb - r26:+8.3f}")

    # [DIAG 3] 200-CONTEXT UNSUPERVISED PARAPHRASE-SWAP STABILITY PROBE (EXACT v24/v26 PROTOCOL!)
    print("\n--- [DIAG 3] 200-Context Unsupervised Paraphrase-Swap Stability Probe (Strict 8.00 MB Equal-Byte) ---")
    mh = prep["mh_bits"]; is_glue = prep["is_glue"]
    nn_map = np.full(V, -1, dtype=np.int32)
    for c in range(256):
        mems = prep["cls_members"][prep["cls_off"][c]:prep["cls_off"][c + 1]]
        if len(mems) < 2: continue
        for w in mems:
            if is_glue[w] or tok_freq[w] < 30: continue
            mw = mh[w]; best_o, best_v = -1, -1
            for cand in mems:
                if cand == w or is_glue[cand] or tok_freq[cand] < 20: continue
                ov = int(np.isin(mw, mh[cand]).sum())
                if ov > best_o: best_o, best_v = ov, int(cand)
            if best_o >= 4: nn_map[w] = best_v

    para_positions = []
    for t in range(96, N_va - 1):
        w2 = int(va_ids[t - 2]); w2p = int(nn_map[w2])
        if w2p < 0: continue
        new_bg = (np.uint64(w2p) << np.uint64(13)) | np.uint64(va_ids[t - 1])
        pos = int(np.searchsorted(bg_k, new_bg))
        if pos < len(bg_k) and bg_k[pos] == new_bg: continue
        para_positions.append((t, w2, w2p))
        if len(para_positions) >= 200: break

    def _eval_para(mod_sub: bool):
        win_L = 96; M = len(para_positions)
        stream = np.zeros(M * win_L, dtype=np.uint16)
        rm = np.zeros(M * win_L, dtype=np.uint8)
        eval_idx = np.zeros(M, dtype=np.int32)
        for i, (t, w2, w2p) in enumerate(para_positions):
            seg = va_ids[t - (win_L - 1):t + 1].copy()
            if mod_sub: seg[win_L - 3] = np.uint16(w2p)
            stream[i * win_L:(i + 1) * win_L] = seg
            rm[i * win_L] = 1
            eval_idx[i] = i * win_L + (win_L - 1)
        L = len(stream)
        st_b = np.zeros((L, 12), dtype=np.uint8); st_c = np.zeros(L, dtype=np.uint8)
        dt = np.zeros((L, 2), dtype=np.uint8); tp = np.zeros(L, dtype=np.uint8)
        et = np.zeros((L, 16), dtype=np.uint16); ec = np.zeros((L, 16), dtype=np.uint8); ecn = np.zeros(L, dtype=np.uint8)
        lib19.extract_v19_multihot_state_and_cache(
            L, 16, _ptr(stream, ctypes.c_uint16), _ptr(prep["pos_tok"], ctypes.c_uint8),
            _ptr(prep["topic_tok"], ctypes.c_uint8), _ptr(prep["tok_to_cls"], ctypes.c_uint8),
            _ptr(mh, ctypes.c_uint8), _ptr(is_glue, ctypes.c_uint8),
            _ptr(prep["parity_toks"], ctypes.c_uint16), _ptr(prep["rare_tok"], ctypes.c_uint8),
            ctypes.c_uint16(nl_id),
            _ptr(st_b, ctypes.c_uint8), _ptr(st_c, ctypes.c_uint8), _ptr(dt, ctypes.c_uint8), _ptr(tp, ctypes.c_uint8),
            _ptr(et, ctypes.c_uint16), _ptr(ec, ctypes.c_uint8), _ptr(ecn, ctypes.c_uint8),
        )
        s1_t = compute_stage1_tier_keys(stream, prep["tok_to_cls"], prep["pos_tok"], tp, scale_mult=1)
        ck = prep["cls_keys"]; n_C = len(ck)
        scids = np.zeros((L, len(s1_t)), dtype=np.uint32); sccnt = np.zeros(L, dtype=np.uint8)
        for keys, valid, _, _ in s1_t:
            idx = np.where(valid)[0]; pos = np.searchsorted(ck, keys[idx])
            ok = pos < n_C; ok[ok] &= (ck[pos[ok]] == keys[idx][ok])
            mi = idx[ok]; scids[mi, sccnt[mi]] = pos[ok].astype(np.uint32); sccnt[mi] += 1
        s2_t = compute_stage2_base_tiers(stream, prep["tok_to_cls"], prep["pos_tok"], tp, scale_mult=1)
        sbk = np.zeros((L, len(s2_t)), dtype=np.uint64); sbc = np.zeros(L, dtype=np.uint8)
        for bkeys, valid, _, _ in s2_t:
            idx = np.where(valid)[0]; sbk[idx, sbc[idx]] = bkeys[idx]; sbc[idx] += 1
        yc_s = prep["tok_to_cls"][stream]
        wk = prep["wrd_keys"]; n_W = len(wk)
        swids = np.zeros((L, len(s2_t)), dtype=np.uint32); swcnt = np.zeros(L, dtype=np.uint8)
        for col in range(len(s2_t)):
            idx = np.where(col < sbc)[0]
            fk = sbk[idx, col] | yc_s[idx].astype(np.uint64)
            pos = np.searchsorted(wk, fk); ok = pos < n_W; ok[ok] &= (wk[pos[ok]] == fk[ok])
            mi = idx[ok]; swids[mi, swcnt[mi]] = pos[ok].astype(np.uint32); swcnt[mi] += 1

        u = stream.astype(np.uint64)
        bs0 = (mh[stream, 4] - 128).astype(np.uint64)
        def _sh(a, k): o = np.zeros(L, dtype=np.uint64); o[k:] = a[:-k]; return o
        t1, t2, t3, t4 = _sh(u, 1), _sh(u, 2), _sh(u, 3), _sh(u, 4)
        s1_a, s2_a, s3_a = _sh(bs0, 1), _sh(bs0, 2), _sh(bs0, 3)
        dt0, dt1 = dt[:, 0].astype(np.uint64), dt[:, 1].astype(np.uint64)
        v1 = np.ones(L, dtype=bool); v1[:1] = False
        v2 = np.ones(L, dtype=bool); v2[:2] = False
        v3 = np.ones(L, dtype=bool); v3[:3] = False
        v4 = np.ones(L, dtype=bool); v4[:4] = False
        p2ck = p2["p2c_keys"]; n_p2c = len(p2ck)
        sp2c = np.zeros((L, 8), dtype=np.uint32); sp2cc = np.zeros(L, dtype=np.uint8)
        for keys, valid in [
            ((np.uint64(23) << 56) | (dt0 << 13) | t1, v1 & (dt0 < 128)),
            ((np.uint64(24) << 56) | (dt1 << 13) | t1, v1 & (dt1 < 128)),
            ((np.uint64(25) << 56) | (dt0 << 26) | (t2 << 13) | t1, v2 & (dt0 < 128)),
            ((np.uint64(26) << 56) | (s2_a << 13) | t1, v2),
            ((np.uint64(27) << 56) | (s3_a << 13) | t1, v3),
            ((np.uint64(28) << 56) | ((t4 & 0x1FFF) << 39) | (t3 << 26) | (t2 << 13) | t1, v4),
        ]:
            idx = np.where(valid)[0]; pos = np.searchsorted(p2ck, keys[idx])
            ok = pos < n_p2c; ok[ok] &= (p2ck[pos[ok]] == keys[idx][ok])
            mi = idx[ok]; ok2 = sp2cc[mi] < 8; mi = mi[ok2]
            sp2c[mi, sp2cc[mi]] = pos[ok][ok2].astype(np.uint32); sp2cc[mi] += 1
        p2_t21 = p2ck[(p2ck >> np.uint64(56)) == 21]; p2_t22 = p2ck[(p2ck >> np.uint64(56)) == 22]
        p2_cid2 = np.full(65536, 0xFFFFFFFF, dtype=np.uint32)
        if len(p2_t21): p2_cid2[(p2_t21 & np.uint64(0xFFFF)).astype(np.uint32)] = np.searchsorted(p2ck, p2_t21).astype(np.uint32)
        p2_cid3 = np.full(65536, 0xFFFFFFFF, dtype=np.uint32)
        if len(p2_t22): p2_cid3[(p2_t22 & np.uint64(0xFFFF)).astype(np.uint32)] = np.searchsorted(p2ck, p2_t22).astype(np.uint32)
        lib19.map_bitpairs_to_cids_c(L, 8, _ptr(stream, ctypes.c_uint16), _ptr(mh, ctypes.c_uint8), 2, _ptr(p2_cid2, ctypes.c_uint32), _ptr(sp2c, ctypes.c_uint32), _ptr(sp2cc, ctypes.c_uint8))
        lib19.map_bitpairs_to_cids_c(L, 8, _ptr(stream, ctypes.c_uint16), _ptr(mh, ctypes.c_uint8), 3, _ptr(p2_cid3, ctypes.c_uint32), _ptr(sp2c, ctypes.c_uint32), _ptr(sp2cc, ctypes.c_uint8))

        sp2wbk = np.zeros((L, 6), dtype=np.uint64); sp2wbc = np.zeros(L, dtype=np.uint8)
        for bk, vl in [
            ((np.uint64(31) << 56) | (dt0 << 21) | (t1 << 8), v1 & (dt0 < 128)),
            ((np.uint64(32) << 56) | (dt1 << 21) | (t1 << 8), v1 & (dt1 < 128)),
            ((np.uint64(33) << 56) | (s2_a << 21) | (t1 << 8), v2),
            ((np.uint64(34) << 56) | (dt0 << 34) | (t2 << 21) | (t1 << 8), v2 & (dt0 < 128)),
            ((np.uint64(35) << 56) | (s2_a << 15) | (s1_a << 8), v2),
            ((np.uint64(36) << 56) | ((t4 & 0x7FF) << 47) | (t3 << 34) | (t2 << 21) | (t1 << 8), v4),
        ]:
            idx = np.where(vl)[0]; sp2wbk[idx, sp2wbc[idx]] = bk[idx]; sp2wbc[idx] += 1
        p2wk = p2["p2w_keys"]; n_p2w = len(p2wk)
        sp2w = np.zeros((L, 6), dtype=np.uint32); sp2wc = np.zeros(L, dtype=np.uint8)
        for col in range(6):
            idx = np.where(col < sp2wbc)[0]
            fk = sp2wbk[idx, col] | yc_s[idx].astype(np.uint64)
            pos = np.searchsorted(p2wk, fk); ok = pos < n_p2w; ok[ok] &= (p2wk[pos[ok]] == fk[ok])
            mi = idx[ok]; sp2w[mi, sp2wc[mi]] = pos[ok].astype(np.uint32); sp2wc[mi] += 1
        sub_p2 = dict(p2)
        sub_p2.update({"va_p2c_cids": sp2c, "va_p2c_ccnt": sp2cc, "va_p2w_cids": sp2w, "va_p2w_ccnt": sp2wc, "va_p2w_bkeys": sp2wbk, "va_p2w_bcnt": sp2wbc})

        def _ev_sp(sp_m):
            return evaluate_v20_with_scores(
                lib20, stream, 10000, mh, prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_off"], prep["cls_members"], prep["cls_sizes"],
                prep["rare_tok"], sig_syn, sig_doc, q_next, scids, sccnt, swids, swcnt, sbk, sbc, ht_keys, ht_vals, ht_mask,
                sub_p2, (ht2_keys, ht2_vals, ht2_mask), st_b, st_c, et, ec, ecn,
                sp_m["bias_cls"], sp_m["w_echo_cls"], sp_m["w_attn_cls"], sp_m["W_gate_cls_i8"], attn_cls_cap,
                sp_m["bias_wrd"], sp_m["w_echo_wrd"], sp_m["w_attn_wrd"], sp_m["W_gate_wrd_i8"], attn_wrd_cap,
                is_sparse=1, use_attn=1, sparse=sp_m,
            )

        e0   = _ev_sp(sp_8m)
        e26  = _ev_sp(sp_8m_v26)
        emh  = _ev_sp(sp_8m_mh)
        elx  = _ev_sp(sp_8m_lx)
        blens = np.array([len(vocab[int(stream[i])].encode("utf-8")) for i in eval_idx], dtype=np.float64)

        d26, h26, _ = mod_v26_8m.eval_stream_int8(stream, feat_mh, reset_mask=rm, return_h1=True)
        dc_mh, dw_mh, s1_mh, _ = m_8m_mh.eval_stream_int8(stream, feat_mh, prep["tok_to_cls"], prep["cls_off"], wrd_off_u32=emh["wrd_off"], reset_mask=rm, return_s1=True)
        dc_lx, dw_lx, s1_lx, _ = m_8m_lx.eval_stream_int8(stream, feat_lex, prep["tok_to_cls"], prep["cls_off"], wrd_off_u32=elx["wrd_off"], reset_mask=rm, return_s1=True)

        b0   = per_token_bits_chain(e0["cls_scores"], e0["wrd_scores"], e0["wrd_off"], stream, prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"], ev_v20_8m["tau_c"], ev_v20_8m["tau_w"])
        b26  = per_token_bits_chain(e26["cls_scores"] + d26, e26["wrd_scores"], e26["wrd_off"], stream, prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"], ev_v26_8m["tau_c"], ev_v26_8m["tau_w"])
        bmh  = per_token_bits_chain(emh["cls_scores"] + dc_mh, emh["wrd_scores"] + dw_mh, emh["wrd_off"], stream, prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"], e_8m_mh["tau_c"], e_8m_mh["tau_w"])
        blx  = per_token_bits_chain(elx["cls_scores"] + dc_lx, elx["wrd_scores"] + dw_lx, elx["wrd_off"], stream, prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"], e_8m_lx["tau_c"], e_8m_lx["tau_w"])
        return (
            float(b0[eval_idx].sum() / blens.sum()),
            float(b26[eval_idx].sum() / blens.sum()),
            float(bmh[eval_idx].sum() / blens.sum()),
            float(blx[eval_idx].sum() / blens.sum()),
            h26[eval_idx], (s1_mh[eval_idx] > 0), (s1_lx[eval_idx] > 0),
        )

    p0_o, p26_o, pmh_o, plx_o, h26_o, hmh_o, hlx_o = _eval_para(False)
    p0_s, p26_s, pmh_s, plx_s, h26_s, hmh_s, hlx_s = _eval_para(True)
    print(f"  v20 Unified Baseline (8.00 MB)       : Orig={p0_o:.3f} -> Para={p0_s:.3f} (degrad={p0_s-p0_o:+.3f})")
    print(f"  v26 Winner 1L(128, S1-only) (7.98 MB): Orig={p26_o:.3f} -> Para={p26_s:.3f} (degrad={p26_s-p26_o:+.3f} | H1-Sim={(h26_o==h26_s).mean()*100:.1f}% | vs v20={p26_s-p0_s:+.3f})")
    print(f"  v27-C Joint S1+S2 Pure-MH   (8.00 MB): Orig={pmh_o:.3f} -> Para={pmh_s:.3f} (degrad={pmh_s-pmh_o:+.3f} | H1-Sim={(hmh_o==hmh_s).mean()*100:.1f}% | vs v20={pmh_s-p0_s:+.3f})")
    print(f"  v27-D Joint S1+S2 MH+Lex    (8.00 MB): Orig={plx_o:.3f} -> Para={plx_s:.3f} (degrad={plx_s-plx_o:+.3f} | H1-Sim={(hlx_o==hlx_s).mean()*100:.1f}% | vs v20={plx_s-p0_s:+.3f})")

    # [DIAG 4] 50 HELD-OUT 80-TOKEN LIVE CAUSAL ROLLOUTS (v20 vs v26 vs v27-C vs v27-D)
    print(f"\n--- [DIAG 4] 50 Held-Out 80-Token Live Causal Rollouts (Strict 8.00 MB: v20 vs v26 vs v27-C vs v27-D, ZERO Cherry-Picking!) ---")
    prompts = []
    stride = (N_va - 120) // 50
    for i in range(50):
        s0 = 16 + i * stride
        for off in range(16):
            if int(va_ids[s0 + off]) == nl_id and s0 + off + 25 < N_va:
                s0 = s0 + off + 1
                break
        prompts.append(va_ids[s0:s0 + 24].copy())

    def _run_50(label, sp_m, mod_kind, mod_obj, ft, top_k: int):
        t_r = time.time()
        outs = []
        loop4 = 0; d2_l, d3_l, e_ov, l_ov = [], [], [], []
        def _sem_set(toks):
            s = set()
            for tk in toks:
                if not is_glue[tk]:
                    for b in mh[tk, 4:]: s.add(int(b))
            return s
        for pi, pr in enumerate(prompts):
            sd = 26000 + pi * 131 + top_k  # EXACT same RNG seeds as v26 for apples-to-apples rollout comparison!
            if mod_kind == "v20":
                seq = generate_v26_rollout(lib26, lib19, pr, 80, top_k, sd, prep, p2, sig_syn, sig_doc, q_next, ht_all, attn_cls_cap, attn_wrd_cap, sp_m, None, feat_mh, 1)
            elif mod_kind == "v26":
                seq = generate_v26_rollout(lib26, lib19, pr, 80, top_k, sd, prep, p2, sig_syn, sig_doc, q_next, ht_all, attn_cls_cap, attn_wrd_cap, sp_m, mod_obj, feat_mh, 1)
            else:
                seq = generate_v27_rollout(lib27, lib19, pr, 80, top_k, sd, prep, p2, sig_syn, sig_doc, q_next, ht_all, attn_cls_cap, attn_wrd_cap, sp_m, mod_obj, ft, 1)
            outs.append(seq)
            gen = seq[len(pr):]
            g4 = [tuple(gen[j:j + 4]) for j in range(len(gen) - 3)]
            if len(set(g4)) < len(g4): loop4 += 1
            g2 = [tuple(gen[j:j + 2]) for j in range(len(gen) - 1)]
            g3 = [tuple(gen[j:j + 3]) for j in range(len(gen) - 2)]
            d2_l.append(len(set(g2)) / max(1, len(g2)) * 100.0)
            d3_l.append(len(set(g3)) / max(1, len(g3)) * 100.0)
            ps = _sem_set(pr)
            if len(ps):
                e_ov.append(len(ps & _sem_set(gen[:40])) / len(ps) * 100.0)
                l_ov.append(len(ps & _sem_set(gen[40:])) / len(ps) * 100.0)
        syn = compute_rollout_syntax_health(outs, vocab, 24)
        em, lm = float(np.mean(e_ov)), float(np.mean(l_ov))
        print(
            f"  [{label:<38s}] 4g-Loop={loop4/50.0*100.0:5.1f}% | Dist2/3={np.mean(d2_l):4.1f}/{np.mean(d3_l):4.1f}% | "
            f"TopicRet={em:4.1f}%/{lm:4.1f}% ({lm-em:+5.1f}%) | "
            f"ParenBal={syn['paren_bal']:4.0f}% QuoteBal={syn['quote_bal']:4.0f}% DblFunc={syn['dbl_func_pct']:.2f}% | {time.time()-t_r:.1f}s"
        )
        return outs

    r_v20_k1 = _run_50("v20 Unified 8.00 MB (K=1 Greedy)",        sp_8m,     "v20", None,       feat_mh,  1)
    r_v26_k1 = _run_50("v26 1L(128) S1-Only 7.98 MB (K=1)",       sp_8m_v26, "v26", mod_v26_8m, feat_mh,  1)
    r_v27_k1 = _run_50(f"{best_name} Joint 8.00 MB (K=1 Greedy)", best_sp,   "v27", best_mod,   best_ft,  1)
    r_v20_k4 = _run_50("v20 Unified 8.00 MB (K=4 Int-Sharp)",     sp_8m,     "v20", None,       feat_mh,  4)
    r_v26_k4 = _run_50("v26 1L(128) S1-Only 7.98 MB (K=4)",       sp_8m_v26, "v26", mod_v26_8m, feat_mh,  4)
    r_mh_k4  = _run_50("v27-C Joint Pure-MH 8.00 MB (K=4)",       sp_8m_mh,  "v27", m_8m_mh,    feat_mh,  4)
    r_lx_k4  = _run_50("v27-D Joint MH+Lex  8.00 MB (K=4)",       sp_8m_lx,  "v27", m_8m_lx,    feat_lex, 4)

    r_bst_k4 = r_mh_k4 if best_name == "v27-C(MH)" else r_lx_k4

    print(f"\n--- Unfiltered Fixed-Index Verbatim 80-Token Rollouts (Indices #0, #10, #25, K=4, Strict 8.00 MB: v20 vs v26 vs {best_name}) ---")
    for idx in (0, 10, 25):
        pr_txt = "".join(vocab[int(x)] for x in prompts[idx]).replace("\n", " / ")
        t20 = "".join(vocab[int(x)] for x in r_v20_k4[idx][24:]).replace("\n", " / ")
        t26 = "".join(vocab[int(x)] for x in r_v26_k4[idx][24:]).replace("\n", " / ")
        t27 = "".join(vocab[int(x)] for x in r_bst_k4[idx][24:]).replace("\n", " / ")
        print(f"  [Rollout #{idx}] Prompt : {pr_txt}")
        print(f"    v20 (8.00 MB)                : {t20}")
        print(f"    v26 1L(128) S1-only (7.98 MB): {t26}")
        print(f"    {best_name:<28s} : {t27}")

    print(f"\n--- Classic v20 Wikipedia Prompts (48 Tokens, K=4, Strict 8.00 MB: v20 vs v26 vs {best_name}) ---")
    for pi, pr_s in enumerate([
        " = Battle of Jutland = \n The naval battle was fought between the British Grand Fleet and the German High Seas Fleet in May 1916 . During the engagement , the British",
        " = Pacific Hurricane = \n The tropical cyclone formed over warm waters in September 1998 and reached peak winds near the coast . As the storm moved north ,",
        " The album was released",
    ]):
        p_ids = np.array(bpe.encode(pr_s), dtype=np.uint16)
        s20 = generate_v26_rollout(lib26, lib19, p_ids, 48, 4, 26500 + pi, prep, p2, sig_syn, sig_doc, q_next, ht_all, attn_cls_cap, attn_wrd_cap, sp_8m, None, feat_mh, 1)
        s26 = generate_v26_rollout(lib26, lib19, p_ids, 48, 4, 26500 + pi, prep, p2, sig_syn, sig_doc, q_next, ht_all, attn_cls_cap, attn_wrd_cap, sp_8m_v26, mod_v26_8m, feat_mh, 1)
        s27 = generate_v27_rollout(lib27, lib19, p_ids, 48, 4, 26500 + pi, prep, p2, sig_syn, sig_doc, q_next, ht_all, attn_cls_cap, attn_wrd_cap, best_sp, best_mod, best_ft, 1)
        print(f"  [Classic #{pi+1}] {pr_s.replace(chr(10), ' / ')}")
        print(f"    v20 (8.00 MB)                -> {bpe.decode(s20[len(p_ids):].tolist()).replace(chr(10), ' / ')}")
        print(f"    v26 1L(128) S1-only (7.98 MB)-> {bpe.decode(s26[len(p_ids):].tolist()).replace(chr(10), ' / ')}")
        print(f"    {best_name:<28s} -> {bpe.decode(s27[len(p_ids):].tolist()).replace(chr(10), ' / ')}")

    # [DIAG 5] ENTITY LATCH INTERPRETABILITY PROBE
    run_entity_latch_interpretability_probe(best_mod, best_ev["s1_va"], va_ids, vocab, prep)

    # Summary Verdict
    best_4m = min((e_4m_mh, e_4m_lx), key=lambda e: e["bpb_cal"])
    best_fl = min((e_fl_mh, e_fl_lx), key=lambda e: e["bpb_cal"])
    print("\n" + "=" * 126)
    print("v27 JOINT STAGE-1 + STAGE-2 ENTITY STEERING SUMMARY (STRICT EQUAL-BYTE):")
    print(f"  4.00 MB Cap : v20={ev_v20_4m['bpb_cal']:.3f} (Wrd={ev_v20_4m['bpb_w']:.3f}) | v26={ev_v26_4m['bpb_cal']:.3f} (Wrd={ev_v26_4m['bpb_w']:.3f}) -> "
          f"Best v27={best_4m['bpb_cal']:.3f} (Cls={best_4m['bpb_c']:.3f}, Wrd={best_4m['bpb_w']:.3f}, T1={best_4m['top1']:.2f}%) | "
          f"vs v20={best_4m['bpb_cal']-ev_v20_4m['bpb_cal']:+.3f} | vs v26={best_4m['bpb_cal']-ev_v26_4m['bpb_cal']:+.3f}")
    print(f"  8.00 MB Cap : v20={ev_v20_8m['bpb_cal']:.3f} (Wrd={ev_v20_8m['bpb_w']:.3f}) | v26={ev_v26_8m['bpb_cal']:.3f} (Wrd={ev_v26_8m['bpb_w']:.3f}) -> "
          f"{best_name}={best_ev['bpb_cal']:.3f} (Cls={best_ev['bpb_c']:.3f}, Wrd={best_ev['bpb_w']:.3f}, T1={best_ev['top1']:.2f}%) | "
          f"vs v20={best_ev['bpb_cal']-ev_v20_8m['bpb_cal']:+.3f} | vs v26={best_ev['bpb_cal']-ev_v26_8m['bpb_cal']:+.3f} | "
          f"vs FrzL1={best_ev['bpb_cal']-e_8m_frz['bpb_cal']:+.3f} | vs S1-Only={best_ev['bpb_cal']-e_8m_s1['bpb_cal']:+.3f}")
    print(f"  Full Ceiling: v20={ev_v20_full['bpb_cal']:.3f} (Wrd={ev_v20_full['bpb_w']:.3f}) | v26={ev_v26_fl['bpb_cal']:.3f} (Wrd={ev_v26_fl['bpb_w']:.3f}) -> "
          f"Best Full+v27={best_fl['bpb_cal']:.3f} (Cls={best_fl['bpb_c']:.3f}, Wrd={best_fl['bpb_w']:.3f}, T1={best_fl['top1']:.2f}%) | "
          f"vs v20={best_fl['bpb_cal']-ev_v20_full['bpb_cal']:+.3f} | vs v26={best_fl['bpb_cal']-ev_v26_fl['bpb_cal']:+.3f}")
    print("=" * 126)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["verify", "prep_sp", "8m", "4m", "full", "diag", "all"], default="all")
    parser.add_argument("--only", type=str, default="", help="Comma-separated model keys to run")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-ep-run", type=int, default=2)
    args = parser.parse_args()

    t_all = time.time()
    lib27 = load_v27_kernel()
    lib26 = load_v26_kernel()
    run_v27_wt2(lib27, lib26, stage=args.stage, only=args.only, epochs=args.epochs, max_ep_run=args.max_ep_run)

    print("\n--- [0-FP AUDIT] Strict Mnemonic-Column objdump -d Audit ---")
    for name, path in [
        ("libtsetlin_v27.so", KERNEL_V27_SO),
        ("libtsetlin_v26.so", "/tmp/libtsetlin_v26.so"),
        ("libtsetlin_v20.so", "/tmp/libtsetlin_v20.so"),
        ("libtsetlin_v19.so", "/tmp/libtsetlin_v19.so"),
    ]:
        if os.path.exists(path):
            cmd = (
                f"objdump -d {path} | awk -F'\\t' 'NF>=3{{print $3}}' | "
                f"grep -E '\\b(v?(add|sub|mul|div|sqrt|fmadd|fmsub|cvt|ucomi|comi|mov)(ss|sd|ps|pd)|fld|fst|fadd|fmul|fdiv)\\b' | wc -l"
            )
            cnt = int(subprocess.check_output(cmd, shell=True).decode().strip())
            print(f"  {name:<20s}: {cnt} FP instructions")
    print(f"\nTotal v27 wall time (stage={args.stage}): {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
