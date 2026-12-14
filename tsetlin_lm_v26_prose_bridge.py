#!/usr/bin/env python3
"""
tsetlin_lm_v26_prose_bridge.py

v26: The Honest Bridge to Real Open-Domain Prose
=================================================
Tests whether v25's pure-integer, backprop-free multi-hot recurrent boolean module
(`6a: Rec L1 -> FF L2`, bipolar {-1, +1} latches, Q12 Int-eProp + Int-TP + Int-L1Adam)
improves real open-domain prose when fused into v20 Unified Engine (`V = 8,192`, WikiText-2)
and on a TinyStories BPE-512 prose check (`606k` matched split).

Two core architectural choices for V = 8,192 open-domain prose:
  1. Attach Int-eProp + Int-TP strictly to Stage 1 (`V_c = 256` concept classes), where clause
     scope, tense, subject number, and pending-verb structure live (zero 8,192-way inner bottleneck).
  2. Feed v19/v20's `K = 8/256` multi-hot distributed bit-codes (`N_in = 256`) into L1 instead of
     8,192 one-hots — keeping the entire 6a module to 60.9 KB (H=64) or 145.3 KB (H=128) and
     extending v25's zero-shot OOD syntactic generalization directly to rare/unseen words.

Strict Scientific Controls:
  - ZERO floats at training AND inference (`0` FP instructions audited via mnemonic-column `objdump -d`)
  - ZERO BPTT (strictly causal forward-only Q12 Int-eProp traces)
  - STRICT equal-byte comparisons (`4.00 MB`, `8.00 MB`, and `Full int8` ceiling on WT2;
    `251.6 KB` and standalone on TinyStories)
  - Direct ablations: `Frozen-L1` (`train_l1=0`), `1L Int-TP`, `6a Rec-L1->FF-L2 Int-TP` (H=64 & H=128)
  - Full WT2 diagnostic suite: (a) Val-100KB BPB (Cls + Wrd, nat96, CalBPB, Causal T1/T3, LIVE us/tok)
    + 6 compositional/hijacking slices, (b) 200-context unseen-bigram paraphrase-swap stability probe,
    (c) 50 held-out 80-token live causal rollouts (K=1 & K=4) + syntactic health + unfiltered samples.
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
    build_v15_concept_hierarchy,
    compute_stage1_tier_keys,
    build_stage1_tables,
    compute_stage2_base_tiers,
    build_stage2_tables,
    compute_exact_chain_rule_bpb,
)
from tsetlin_lm_v16_attention import N_HEADS, ATTN_K, ATTN_LUT_NP, ATTN_LUT_LEN
from tsetlin_lm_v19_multihot import load_v19_kernel, build_v19_multihot_codes, _q8, _ptr
from tsetlin_lm_v20_unified import (
    load_v20_kernel,
    build_ht,
    _q8_gate,
    prepare_v20_prune_pool,
    prune_v20_from_pool,
    evaluate_v20,
)

KERNEL_V26_C = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tsetlin_v26_prose_kernel.c")
KERNEL_V26_SO = "/tmp/libtsetlin_v26.so"


def load_v26_kernel():
    need = (not os.path.exists(KERNEL_V26_SO)) or (os.path.getmtime(KERNEL_V26_C) > os.path.getmtime(KERNEL_V26_SO))
    if need:
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-fopenmp", "-Wall", "-Wextra", "-Werror",
             "-shared", "-fPIC", "-o", KERNEL_V26_SO, KERNEL_V26_C],
            check=True,
        )
    lib = ctypes.CDLL(KERNEL_V26_SO)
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

    lib.quantize_i16_to_i8_v26.argtypes = [i64, i16p, i8p]

    lib.extract_v20_stage1_base_c.argtypes = [
        i32, i32, i32, i32, i32, i32, i32,
        u16p, u8p, u8p,
        u32p, u8p, u32p, u8p,
        u8p, u8p, u16p, u8p, u8p,
        u8p, u16p, u8p, u8p,
        i8p, i8p, i8p, i8p, i8p,
        u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p,
        i32p, i32p, i32p, i8p, i32p,
        i16p,
    ]

    lib.train_v26_prose_epoch_c.argtypes = [
        i32, i32p, i32p, u16p, u16p, i16p, u16p,
        i32, i32, i32, i32, i32, i32, i32, i32,
        i32, i32, i32, i32, i32,
        i32, i32, i32, i32, i32, i32, i32, u64,
        i32p, i32,
        i16p, i16p, i32p, i32p, i16p, i32p, i16p, i32p,
        i32p, i32p, i32p, i32p, i32p, i32p, i32p, i32p,
        i32p, i32p, i32p, i32p, i32p, i32p, i32p, i32p,
        i8p, i8p,
    ]

    lib.eval_v26_int8_stream_c.argtypes = [
        i32, u16p, u8p, u16p,
        i32, i32, i32, i32, i32, i32,
        i32, i32, i32, i32, i32,
        i8p, i8p, i32p, i32p, i8p, i32p, i8p, i32p,
        i32p, u8p, u64p,
    ]

    lib.eval_v26_fused_causal_top13_c.argtypes = [
        i32, i32, i32, i32, i32, i32, i32, i32,
        u16p, u8p, u8p, u8p, u16p, u16p, i32p,
        u64p, u8p, u64p, u32p, u64,
        u64p, u8p, u64p, u32p, u64,
        u8p, u8p, u16p, u8p, u8p, u16p, u8p, u8p,
        i32p, i32,
        i8p, u64p, i8p, i8p, i8p, u64p,
        u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p,
        i32p, i32p, i32p, i8p, i32p,
        i32p, i32p,
    ]

    lib.decode_next_v26_fused_int8.argtypes = [
        i32, i32, i32, i32, i32,
        u16p, u8p, u8p, u8p, u16p, u16p, u8p,
        u64p, u64p, u64p,
        u32p, i32, u32p, i32, u64p, i32, u64p, i32,
        u64p, u32p, u64, u64p, u32p, u64,
        u8p, i32, u16p, u8p, i32,
        u16p, i32, i32,
        i32p, i32, i32p, i32,
        i32p,
        i8p, i8p, i8p, i8p, i8p, i8p, u64p, i8p, i8p, i8p, u64p,
        u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p,
        u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p, u32p, u8p, i8p,
        i32p, i32p, i32p, i8p, i32p,
        i32p, i32p, i32p, i8p, i32p,
        u64p,
    ]
    lib.decode_next_v26_fused_int8.restype = ctypes.c_uint16
    return lib


# ======================================================================================
# 1. V26 PURE-INTEGER MULTI-HOT BOOLEAN MODULE (`6a: Rec L1 -> FF L2` or `1L`)
# ======================================================================================

class V26BooleanProseModule:
    def __init__(
        self, lib, N_in: int, K_in: int, V_out: int,
        H1: int = 128, H2: int = 128, n_layers: int = 2,
        train_l1: int = 1, use_dfa: int = 0, residual_init: bool = True, seed: int = 2601
    ):
        self.lib = lib
        self.N_in = N_in
        self.K_in = K_in
        self.V_out = V_out
        self.H1 = H1
        self.H2 = H2 if n_layers >= 2 else 0
        self.n_layers = n_layers
        self.train_l1 = train_l1
        self.use_dfa = use_dfa

        # Exact dynamic-range shifts matching v25 (proven 99.6% SVA / 98.2% Dyck-2)
        self.in_u_sh   = 1 if K_in >= 6 else 2
        self.in_g_rsh  = 1 if K_in >= 6 else 0
        self.rec_u_sh  = 1 if H1 <= 64 else 0
        self.rec_g_rsh = 1 if H1 <= 64 else 2
        self.H_top     = (self.H1 + self.H2) if n_layers == 3 else (self.H2 if n_layers == 2 else self.H1)
        self.out_rsh   = 0 if self.H_top <= 64 else 1

        rng = np.random.default_rng(seed)
        F1_tot = N_in + H1

        self.W1_u = np.zeros((F1_tot, H1), dtype=np.int16)
        in_rng = 1024 if K_in >= 6 else 1536
        rec_rng = 512
        self.W1_u[:N_in] = rng.integers(-in_rng, in_rng + 1, size=(N_in, H1), dtype=np.int16)
        self.W1_u[N_in:] = rng.integers(-rec_rng, rec_rng + 1, size=(H1, H1), dtype=np.int16)
        self.W1_u = np.ascontiguousarray(self.W1_u)

        self.W1_g = np.zeros((F1_tot, H1), dtype=np.int16)
        self.W1_g[:N_in] = rng.integers(-512, 513, size=(N_in, H1), dtype=np.int16)
        self.W1_g[N_in:] = rng.integers(-256, 257, size=(H1, H1), dtype=np.int16)
        self.W1_g = np.ascontiguousarray(self.W1_g)

        self.b1_u = np.zeros(H1, dtype=np.int32)
        # Multi-timescale hold-gate bias init (fast syntactic -> medium clause -> slow discourse latches)
        b1_g = np.zeros(H1, dtype=np.int32)
        for j in range(H1):
            frac = j / max(1, H1 - 1)
            if frac < 0.25:
                b1_g[j] = +8 * 64    # fast local syntax (~9/16)
            elif frac < 0.65:
                b1_g[j] = +28 * 64   # clause-span (~11.5/16)
            else:
                b1_g[j] = +46 * 64   # multi-clause / paragraph (~13.8/16)
        self.b1_g = np.ascontiguousarray(b1_g, dtype=np.int32)

        if n_layers >= 2:
            w2_rng = 384 if H1 <= 64 else 512
            self.W2_u = np.ascontiguousarray(rng.integers(-w2_rng, w2_rng + 1, size=(H1, H2), dtype=np.int16))
            self.b2_u = np.zeros(H2, dtype=np.int32)
        else:
            self.W2_u = np.zeros(1, dtype=np.int16)
            self.b2_u = np.zeros(1, dtype=np.int32)

        # Tiny symmetric W_out init: near-zero residual perturbation while breaking Int-TP symmetry on step 1!
        wo_rng = 128 if residual_init else 384
        self.W_out = np.ascontiguousarray(rng.integers(-wo_rng, wo_rng + 1, size=(self.H_top, V_out), dtype=np.int16))
        self.b_out = np.zeros(V_out, dtype=np.int32)

        self.B1_dfa = np.ascontiguousarray(rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(H1, V_out)))
        self.B2_dfa = np.ascontiguousarray(rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(max(1, self.H2), V_out)))

        # Pure-integer L1-Adam buffers
        self.M1_u = np.zeros(self.W1_u.shape, dtype=np.int32)
        self.M1_g = np.zeros(self.W1_g.shape, dtype=np.int32)
        self.Mb1_u = np.zeros(self.b1_u.shape, dtype=np.int32)
        self.Mb1_g = np.zeros(self.b1_g.shape, dtype=np.int32)
        self.M2_u = np.zeros(self.W2_u.shape, dtype=np.int32)
        self.Mb2_u = np.zeros(self.b2_u.shape, dtype=np.int32)
        self.M_out = np.zeros(self.W_out.shape, dtype=np.int32)
        self.Mb_out = np.zeros(self.b_out.shape, dtype=np.int32)

        self.V1_u = np.zeros(self.W1_u.shape, dtype=np.int32)
        self.V1_g = np.zeros(self.W1_g.shape, dtype=np.int32)
        self.Vb1_u = np.zeros(self.b1_u.shape, dtype=np.int32)
        self.Vb1_g = np.zeros(self.b1_g.shape, dtype=np.int32)
        self.V2_u = np.zeros(self.W2_u.shape, dtype=np.int32)
        self.Vb2_u = np.zeros(self.b2_u.shape, dtype=np.int32)
        self.V_out_rms = np.zeros(self.W_out.shape, dtype=np.int32)
        self.Vb_out_rms = np.zeros(self.b_out.shape, dtype=np.int32)

        # Bit-exact int8 inference weights
        self.W1_u_i8 = np.zeros_like(self.W1_u, dtype=np.int8)
        self.W1_g_i8 = np.zeros_like(self.W1_g, dtype=np.int8)
        self.W2_u_i8 = np.zeros_like(self.W2_u, dtype=np.int8)
        self.W_out_i8 = np.zeros_like(self.W_out, dtype=np.int8)
        self.sync_int8()

    def footprint_kb(self) -> float:
        nb = self.W1_u_i8.nbytes + self.W1_g_i8.nbytes + self.W_out_i8.nbytes
        nb += (self.H1 * 2 + self.V_out) * 2  # int16 biases
        if self.n_layers >= 2:
            nb += self.W2_u_i8.nbytes + self.H2 * 2
        return nb / 1024.0

    def sync_int8(self):
        for src, dst in [
            (self.W1_u, self.W1_u_i8), (self.W1_g, self.W1_g_i8),
            (self.W2_u, self.W2_u_i8), (self.W_out, self.W_out_i8),
        ]:
            self.lib.quantize_i16_to_i8_v26(src.size, _ptr(src, ctypes.c_int16), _ptr(dst, ctypes.c_int8))

    def save_ckpt(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(
            path,
            meta=np.array([self.N_in, self.K_in, self.V_out, self.H1, self.H2, self.n_layers, self.train_l1, self.use_dfa], dtype=np.int32),
            W1_u=self.W1_u, W1_g=self.W1_g, b1_u=self.b1_u, b1_g=self.b1_g,
            W2_u=self.W2_u, b2_u=self.b2_u, W_out=self.W_out, b_out=self.b_out,
        )

    @classmethod
    def load_ckpt(cls, lib, path: str):
        d = np.load(path)
        N_in, K_in, V_out, H1, H2, n_layers, train_l1, use_dfa = [int(x) for x in d["meta"]]
        m = cls(lib, N_in, K_in, V_out, H1=H1, H2=H2, n_layers=n_layers, train_l1=train_l1, use_dfa=use_dfa, residual_init=True)
        m.W1_u = np.ascontiguousarray(d["W1_u"]); m.W1_g = np.ascontiguousarray(d["W1_g"])
        m.b1_u = np.ascontiguousarray(d["b1_u"]); m.b1_g = np.ascontiguousarray(d["b1_g"])
        m.W2_u = np.ascontiguousarray(d["W2_u"]); m.b2_u = np.ascontiguousarray(d["b2_u"])
        m.W_out = np.ascontiguousarray(d["W_out"]); m.b_out = np.ascontiguousarray(d["b_out"])
        m.sync_int8()
        return m

    def train_epoch(
        self, chunk_off, ids, tgt_cls, base_cls, feat_table, epoch_seed: int,
        step_out: int, step_w: int, step_g: int,
        batch_chunks: int = 16, base_drop_mask: int = 0, margin_h: int = 256, wd_shift: int = 10
    ):
        n_chunks = len(chunk_off) - 1
        rng = np.random.default_rng(epoch_seed)
        order = np.ascontiguousarray(rng.permutation(n_chunks).astype(np.int32))
        self.lib.train_v26_prose_epoch_c(
            n_chunks, _ptr(chunk_off, ctypes.c_int32), _ptr(order, ctypes.c_int32),
            _ptr(ids, ctypes.c_uint16), _ptr(tgt_cls, ctypes.c_uint16),
            _ptr(base_cls, ctypes.c_int16), _ptr(feat_table, ctypes.c_uint16),
            self.K_in, self.N_in, self.V_out, self.H1, self.H2, self.n_layers, self.train_l1, self.use_dfa,
            self.in_u_sh, self.in_g_rsh, self.rec_u_sh, self.rec_g_rsh, self.out_rsh,
            batch_chunks, base_drop_mask, step_out, step_w, step_g, margin_h, wd_shift, ctypes.c_uint64(epoch_seed),
            _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN,
            _ptr(self.W1_u, ctypes.c_int16), _ptr(self.W1_g, ctypes.c_int16),
            _ptr(self.b1_u, ctypes.c_int32), _ptr(self.b1_g, ctypes.c_int32),
            _ptr(self.W2_u, ctypes.c_int16), _ptr(self.b2_u, ctypes.c_int32),
            _ptr(self.W_out, ctypes.c_int16), _ptr(self.b_out, ctypes.c_int32),
            _ptr(self.M1_u, ctypes.c_int32), _ptr(self.M1_g, ctypes.c_int32),
            _ptr(self.Mb1_u, ctypes.c_int32), _ptr(self.Mb1_g, ctypes.c_int32),
            _ptr(self.M2_u, ctypes.c_int32), _ptr(self.Mb2_u, ctypes.c_int32),
            _ptr(self.M_out, ctypes.c_int32), _ptr(self.Mb_out, ctypes.c_int32),
            _ptr(self.V1_u, ctypes.c_int32), _ptr(self.V1_g, ctypes.c_int32),
            _ptr(self.Vb1_u, ctypes.c_int32), _ptr(self.Vb1_g, ctypes.c_int32),
            _ptr(self.V2_u, ctypes.c_int32), _ptr(self.Vb2_u, ctypes.c_int32),
            _ptr(self.V_out_rms, ctypes.c_int32), _ptr(self.Vb_out_rms, ctypes.c_int32),
            _ptr(self.B1_dfa, ctypes.c_int8), _ptr(self.B2_dfa, ctypes.c_int8),
        )

    def eval_stream_int8(self, ids, feat_table, reset_mask=None, return_h1: bool = False):
        self.sync_int8()
        N = len(ids)
        out_delta = np.zeros((N, self.V_out), dtype=np.int32)
        out_h1 = np.zeros((N, self.H1), dtype=np.uint8) if return_h1 else None
        ns = ctypes.c_uint64(0)
        self.lib.eval_v26_int8_stream_c(
            N, _ptr(ids, ctypes.c_uint16), _ptr(reset_mask, ctypes.c_uint8), _ptr(feat_table, ctypes.c_uint16),
            self.K_in, self.N_in, self.V_out, self.H1, self.H2, self.n_layers,
            self.in_u_sh, self.in_g_rsh, self.rec_u_sh, self.rec_g_rsh, self.out_rsh,
            _ptr(self.W1_u_i8, ctypes.c_int8), _ptr(self.W1_g_i8, ctypes.c_int8),
            _ptr(self.b1_u, ctypes.c_int32), _ptr(self.b1_g, ctypes.c_int32),
            _ptr(self.W2_u_i8, ctypes.c_int8), _ptr(self.b2_u, ctypes.c_int32),
            _ptr(self.W_out_i8, ctypes.c_int8), _ptr(self.b_out, ctypes.c_int32),
            _ptr(out_delta, ctypes.c_int32), _ptr(out_h1, ctypes.c_uint8) if return_h1 else None,
            ctypes.byref(ns),
        )
        us_tok = (ns.value / 1000.0) / max(1, N - 1)
        return out_delta, out_h1, us_tok


def build_chunks_from_boundaries(N: int, reset_mask: np.ndarray, chunk_len: int = 128) -> np.ndarray:
    """Split [0..N) into contiguous chunks of length <= chunk_len never crossing document boundaries."""
    offs = [0]
    cur = 0
    while cur < N - 1:
        nxt = min(N, cur + chunk_len)
        # Snap to earliest causal reset inside (cur+16 .. nxt)
        for p in range(cur + 16, nxt):
            if reset_mask[p]:
                nxt = p
                break
        if nxt - cur >= 4:
            offs.append(nxt)
        cur = nxt
    if offs[-1] < N and N - offs[-1] >= 4:
        offs.append(N)
    return np.ascontiguousarray(offs, dtype=np.int32)


def stage1_bpb_from_scores(scores: np.ndarray, targets: np.ndarray, total_bytes: int, start_idx: int = 1):
    """Exact Stage-1 BPB (raw nat96 and single-tau calibrated) plus Top-1 & Top-3 accuracy."""
    sc = scores[start_idx:].astype(np.float64)
    yt = targets[start_idx:].astype(np.int64)
    n = len(yt)
    top1 = float((sc.argmax(axis=1) == yt).mean() * 100.0)
    top3_idx = np.argpartition(-sc, 3, axis=1)[:, :3]
    top3 = float((top3_idx == yt[:, None]).any(axis=1).mean() * 100.0)

    def _bpb(tau: float) -> float:
        z = sc / tau
        z -= z.max(axis=1, keepdims=True)
        lse = np.log(np.exp(z).sum(axis=1))
        nll = (lse - z[np.arange(n), yt]).sum()
        return float(nll / math.log(2.0) / total_bytes)

    bpb96 = _bpb(96.0)
    best_bpb, best_tau = bpb96, 96.0
    for tau in (64.0, 76.0, 84.0, 90.0, 96.0, 104.0, 114.0, 128.0, 144.0):
        b = _bpb(tau)
        if b < best_bpb:
            best_bpb, best_tau = b, tau
    return best_bpb, bpb96, best_tau, top1, top3


def per_token_bits_chain(
    cls_scores: np.ndarray, wrd_scores: np.ndarray, wrd_off: np.ndarray,
    ids: np.ndarray, tok_to_cls: np.ndarray, tok_to_loc: np.ndarray, cls_sizes: np.ndarray,
    tau_c: float = 96.0, tau_w: float = 96.0,
) -> np.ndarray:
    """Exact per-token bits (Stage-1 + Stage-2) for slice and paraphrase probes."""
    N = len(ids)
    out = np.zeros(N, dtype=np.float64)
    inv_ln2 = 1.0 / math.log(2.0)
    for t in range(1, N):
        yc = int(tok_to_cls[ids[t]])
        yl = int(tok_to_loc[ids[t]])
        z = cls_scores[t].astype(np.float64) / tau_c
        zm = z.max()
        bc = (math.log(np.exp(z - zm).sum()) - (z[yc] - zm)) * inv_ln2
        bw = 0.0
        if cls_sizes[yc] > 1:
            zw = wrd_scores[wrd_off[t]:wrd_off[t + 1]].astype(np.float64) / tau_w
            zwm = zw.max()
            bw = (math.log(np.exp(zw - zwm).sum()) - (zw[yl] - zwm)) * inv_ln2
        out[t] = bc + bw
    return out


# ======================================================================================
# 2. TRACK 2: QUICK TINYSTORIES PROSE CHECK (606k BPE-512, EXACT v12 MATCHED SPLIT!)
# ======================================================================================

def run_tinystories_prose_check(lib26, epochs: int = 12, ts_part: str = "all"):
    print("\n" + "=" * 124)
    print(f"TRACK 2 — TINYSTORIES PROSE CHECK [part={ts_part}] (Exact v12 606k BPE-512 Split, Val-12KB = 4,036 toks / 11,985 B)")
    print("Standalone v25 (1L / 6a / 6b-Skip) Pure-Integer Recurrent Boolean LM vs. Fused v12 + v25 vs. DeltaNet (1.443) & MKN-4/5 (1.285)")
    print("=" * 124)

    from tsetlin_lm_v10_deep_pos import WordBoundaryBPE, load_tinystories_text
    from tsetlin_lm_v12_unsupervised_latches import (
        learn_popcount_pos_clusters,
        discover_unsupervised_parity_tokens,
        discover_unsupervised_long_range_latches,
        build_v12_stream,
        UnsupervisedLatchTsetlinLM,
        COMPACT_251_TIERS,
    )
    import collections, torch

    ts_file = "/tmp/tinystories_620k.txt" if os.path.exists("/tmp/tinystories_620k.txt") else None
    raw = load_tinystories_text(ts_file, max_chars=620_000).lower()
    text = "".join(ch if (32 <= ord(ch) < 127 or ch == "\n") else " " for ch in raw)
    va_text = text[108_000:120_000]
    tr_text = text[:107_000] + "\n\n" + text[121_000:]
    base_chars = sorted(list(set(text)))

    tok = WordBoundaryBPE.train(tr_text, base_chars, vocab_size=512)
    tr_ids = np.ascontiguousarray(tok.encode(tr_text), dtype=np.uint16)
    va_ids = np.ascontiguousarray(tok.encode(va_text), dtype=np.uint16)
    V = tok.V
    eos_id = tok.tok_strs.index("\n\n")
    val_bytes = len("".join(tok.tok_strs[int(i)] for i in va_ids[6:]).encode("utf-8"))
    print(f"Vocab=BPE-{V} ({val_bytes / (len(va_ids) - 6):.2f} B/tok) | Train={len(tr_ids):,} toks | Val-12KB={len(va_ids)-6:,} toks ({val_bytes:,} B)")

    # Story-boundary causal reset masks
    tr_reset = np.zeros(len(tr_ids), dtype=np.uint8)
    tr_reset[1:] = (tr_ids[:-1] == eos_id).astype(np.uint8)
    va_reset = np.zeros(len(va_ids), dtype=np.uint8)
    va_reset[1:] = (va_ids[:-1] == eos_id).astype(np.uint8)
    tr_chunks = build_chunks_from_boundaries(len(tr_ids), tr_reset, chunk_len=128)

    # Feature tables: (a) 1-hot N_in=512 (K=1), (b) Unsupervised Multi-Hot K=8/256 (N_in=256)
    ft_oh = np.arange(V, dtype=np.uint16).reshape(V, 1)
    mh_ts, _, _ = build_v19_multihot_codes(tr_ids, V, tok.tok_strs, verbose=False)
    ft_mh = np.ascontiguousarray(mh_ts.astype(np.uint16))

    # --- PART 1: Fast C99 Standalone v25 Models (ZERO n-gram table, ZERO floats, ZERO BPTT!) ---
    if ts_part in ("all", "1"):
        print("\n  [Part 1] Standalone Pure-Integer Recurrent Boolean LMs (ZERO n-gram table, ZERO floats, ZERO BPTT):")
        standalone_specs = [
            ("A. Standalone v25 6a Frozen-L1 (H=128)",  dict(N_in=V,   K_in=1, H1=128, H2=128, n_layers=2, train_l1=0, ft=ft_oh, eps=epochs, st=(16, 16, 10))),
            ("B. Standalone v25 1L Int-TP (H=128)",     dict(N_in=V,   K_in=1, H1=128, H2=0,   n_layers=1, train_l1=1, ft=ft_oh, eps=epochs, st=(16, 16, 10))),
            ("C. Standalone v25 6a Int-TP (H=128, 1H)", dict(N_in=V,   K_in=1, H1=128, H2=128, n_layers=2, train_l1=1, ft=ft_oh, eps=epochs, st=(16, 16, 10))),
            ("D. Standalone v25 6a Int-TP (H=128, MH)", dict(N_in=256, K_in=8, H1=128, H2=128, n_layers=2, train_l1=1, ft=ft_mh, eps=epochs, st=(16, 16, 10))),
        ]
        best_standalone = None
        best_s_bpb = 99.0
        for idx, (lbl, cfg) in enumerate(standalone_specs):
            mod = V26BooleanProseModule(
                lib26, cfg["N_in"], cfg["K_in"], V, H1=cfg["H1"], H2=cfg["H2"],
                n_layers=cfg["n_layers"], train_l1=cfg["train_l1"], use_dfa=0,
                residual_init=False, seed=2620 + idx,
            )
            t0 = time.time()
            so0, sw0, sg0 = cfg["st"]
            n_ep = cfg["eps"]
            for ep in range(n_ep):
                div = 1 if ep < n_ep // 2 else (2 if ep < (3 * n_ep) // 4 else 4)
                mod.train_epoch(
                    tr_chunks, tr_ids, tr_ids, None, cfg["ft"], epoch_seed=26200 + idx * 100 + ep,
                    step_out=max(2, so0 // div), step_w=max(2, sw0 // div), step_g=max(2, sg0 // div),
                    batch_chunks=16, base_drop_mask=0, margin_h=256, wd_shift=10,
                )
            dt = time.time() - t0
            va_d, _, us = mod.eval_stream_int8(va_ids, cfg["ft"], reset_mask=va_reset)
            b_cal, b_96, tau_b, t1, t3 = stage1_bpb_from_scores(va_d, va_ids, val_bytes, start_idx=6)
            print(
                f"  {lbl:<40s} | {mod.footprint_kb():6.1f} KB | Val-12KB BPB={b_cal:.3f} (nat96={b_96:.3f}, tau={tau_b:.0f}) | "
                f"T1={t1:5.1f}% T3={t3:5.1f}% | {us:5.2f} us/tok | {dt:4.1f}s"
            )
            if b_cal < best_s_bpb:
                best_s_bpb = b_cal
                best_standalone = (lbl, mod, cfg["ft"])

        if best_standalone is not None:
            lbl_s, mod_s, ft_s = best_standalone
            print(f"\n  --- Live Pure-Integer TinyStories Rollouts ({lbl_s}, ZERO n-gram table, ZERO floats!) ---")
            for pi, pr in enumerate([
                "once upon a time, there was a little boy named max.",
                "once upon a time, there was a little girl named lily.",
                "once upon a time, there was a little dragon named zorb.",
                "lily and max went to the park.",
            ]):
                seq = list(tok.encode(pr))
                rng_g = np.random.default_rng(2690 + pi)
                for _ in range(72):
                    arr = np.array(seq + [0], dtype=np.uint16)
                    rm = np.zeros(len(arr), dtype=np.uint8)
                    rm[1:] = (arr[:-1] == eos_id).astype(np.uint8)
                    sc, _, _ = mod_s.eval_stream_int8(arr, ft_s, reset_mask=rm)
                    logits = sc[-1].astype(np.float64)
                    top4 = np.argsort(-logits)[:4]
                    mx = logits[top4[0]]
                    wts = np.array([int(EXP_LUT_NP[min(EXP_LUT_LEN - 1, max(0, int(mx - logits[c])))]) for c in top4], dtype=np.int64)
                    wts = np.maximum(wts, 1)
                    pick = int(rng_g.integers(0, int(wts.sum())))
                    acc, nxt = 0, int(top4[0])
                    for c, w in zip(top4, wts):
                        acc += int(w)
                        if pick < acc:
                            nxt = int(c)
                            break
                    seq.append(nxt)
                    if nxt == eos_id and len(seq) > 45:
                        break
                print(f"    Prompt '{pr}'")
                print(f"      [INT-K4] -> {tok.decode(seq).strip().replace(chr(10), ' / ')}")

    if ts_part not in ("all", "2", "2b"):
        return

    # --- PART 2: 6b-Skip Standalone Check + Equal-Byte <= 251.6 KB Fusion (v12 150 KB + v25) ---
    if ts_part in ("all", "2"):
        print("\n  [Part 2A] 6b-Skip Dual-Path Readout (`Rec L1 -> [s1 || FF L2] -> Readout`) Standalone Check:")
        mod_skip = V26BooleanProseModule(lib26, V, 1, V, H1=96, H2=64, n_layers=3, train_l1=1, use_dfa=0, residual_init=False, seed=2628)
        t_sk = time.time()
        for ep in range(epochs):
            div = 1 if ep < epochs // 2 else (2 if ep < (3 * epochs) // 4 else 4)
            mod_skip.train_epoch(
                tr_chunks, tr_ids, tr_ids, None, ft_oh, epoch_seed=262800 + ep,
                step_out=max(2, 16 // div), step_w=max(2, 16 // div), step_g=max(2, 10 // div),
                batch_chunks=16, base_drop_mask=0, margin_h=256, wd_shift=10,
            )
        va_sk, _, us_sk = mod_skip.eval_stream_int8(va_ids, ft_oh, reset_mask=va_reset)
        b_skc, b_sk96, tau_sk, t1_sk, t3_sk = stage1_bpb_from_scores(va_sk, va_ids, val_bytes, start_idx=6)
        print(
            f"  {'D2. Standalone v25 6b-Skip (96+64, 1H)':<40s} | {mod_skip.footprint_kb():6.1f} KB | "
            f"Val-12KB BPB={b_skc:.3f} (nat96={b_sk96:.3f}, tau={tau_sk:.0f}) | "
            f"T1={t1_sk:5.1f}% T3={t3_sk:5.1f}% | {us_sk:5.2f} us/tok | {time.time()-t_sk:4.1f}s"
        )

    print("\n  [Part 2B] Equal-Byte <= 251.6 KB Residual Fusion (v12 150 KB Base + v25 vs v12 251.6 KB = 1.333 BPB):")
    v12_cache = "/tmp/v26_ts_v12_150k.npz"
    if os.path.exists(v12_cache):
        ck = np.load(v12_cache)
        v12_tr_sc = ck["v12_tr_sc"]; v12_va_sc = ck["v12_va_sc"]; kb_150 = float(ck["kb_150"][0])
        print(f"  Loaded cached v12 150 KB base ({kb_150:.1f} KB) from {v12_cache}")
    else:
        t_v12 = time.time()
        tr_list, va_list = tr_ids.tolist(), va_ids.tolist()
        pos_id, medoid_pos_names, _ = learn_popcount_pos_clusters(tr_list, tok, n_clusters=24)
        parity_info = discover_unsupervised_parity_tokens(tr_list, tok, eos_id, max_parity=1)
        parity_toks = [t for t, _, _ in parity_info]
        tok_to_latch, latch_names, _ = discover_unsupervised_long_range_latches(tr_list, tok, eos_id, n_latches=13)
        tf = collections.Counter(tr_list)
        rare_mask = [(t != eos_id and tf[t] * 1500 < len(tr_list)) for t in range(V)]
        non_stop_mask = [(t != eos_id and tf[t] * 40 < len(tr_list)) for t in range(V)]
        X_tr, Y_tr, P_tr, A_tr, E_tr, st_hits = build_v12_stream(tr_list, pos_id, tok_to_latch, parity_toks, eos_id, rare_mask, non_stop_mask, n_latches=len(latch_names), window=6)
        X_va, Y_va, P_va, A_va, E_va, _ = build_v12_stream(va_list, pos_id, tok_to_latch, parity_toks, eos_id, rare_mask, non_stop_mask, n_latches=len(latch_names), window=6)

        tm = UnsupervisedLatchTsetlinLM(window=6, V=V, n_pos=len(medoid_pos_names), n_state_bits=1 + 2 + len(latch_names), max_clauses_per_tier=COMPACT_251_TIERS, rec_state_cap=8)
        tm.discover_clauses(X_tr, P_tr, A_tr, st_hits, min_freq=2)
        fired_tr, abits_tr, etok_tr, ech_tr = tm.precompute_firing_cache(X_tr, P_tr, A_tr, E_tr)
        fired_va, abits_va, etok_va, ech_va = tm.precompute_firing_cache(X_va, P_va, A_va, E_va)
        for ep, (st, l1) in enumerate([(12, 2), (8, 2), (5, 1)]):
            tm.train_epoch_boltzmann(fired_tr, abits_tr, Y_tr, etok_tr, ech_tr, step_size=st, w_clamp=508, l1_shrink=l1, seed=1200 + ep)
            print(f"    v12 prep ep {ep+1}/3 done ({time.time()-t_v12:.1f}s)")
        W_150, Ws_150, kb_150, _, _, _ = tm.prune_to_budget_int8(150.0)
        W_150, Ws_150, b_150, e_150, kb_150, _, _, _ = tm.recalibrate_masked_int8(
            W_150, Ws_150, fired_tr, abits_tr, Y_tr, etok_tr, ech_tr, step_schedule=(3,), w_clamp=508, seed=1299
        )

        def _extract_v12_scores(fired_c, abits_c, etok_c, ech_c, N_tot, W_m, Ws_m, b_m, e_m, dtype):
            out = np.zeros((N_tot, V), dtype=dtype)
            for i in range(len(fired_c)):
                sc = b_m.clone()
                f_i = fired_c[i]
                if f_i is not None:
                    sc += W_m[f_i].sum(dim=0)
                s_i = abits_c[i]
                if s_i is not None:
                    sc += Ws_m[s_i].sum(dim=0)
                et_i = etok_c[i]
                if et_i is not None:
                    sc.index_add_(0, et_i, e_m[ech_c[i]])
                arr = sc.numpy()
                if dtype == np.int16:
                    out[i + 6] = np.clip(arr, -30000, 30000).astype(np.int16)
                else:
                    out[i + 6] = arr.astype(np.int32)
            return out

        v12_tr_sc = _extract_v12_scores(fired_tr, abits_tr, etok_tr, ech_tr, len(tr_ids), W_150, Ws_150, b_150, e_150, np.int16)
        v12_va_sc = _extract_v12_scores(fired_va, abits_va, etok_va, ech_va, len(va_ids), W_150, Ws_150, b_150, e_150, np.int32)
        np.savez(v12_cache, v12_tr_sc=v12_tr_sc, v12_va_sc=v12_va_sc, kb_150=np.array([kb_150], dtype=np.float64))
        print(f"  Cached v12 150 KB base ({kb_150:.1f} KB, prep {time.time() - t_v12:.1f}s) -> {v12_cache}")

    b_150_c, b_150_96, _, t1_150, t3_150 = stage1_bpb_from_scores(v12_va_sc, va_ids, val_bytes, start_idx=6)
    print(f"  v12 Trimmed Base ({kb_150:5.1f} KB)             | Val-12KB BPB={b_150_c:.3f} (nat96={b_150_96:.3f}) | T1={t1_150:.1f}% T3={t3_150:.1f}%")

    fused_specs = [
        ("E. Fused v12(150K)+1L(H=64,MH,bd=0)",     dict(N_in=256, K_in=8, H1=64, H2=0,  n_layers=1, train_l1=1, ft=ft_mh, eps=8, st=(10, 14, 8), bd=0)),
        ("F. Fused v12(150K)+6b-Skip(64+32,MH)",  dict(N_in=256, K_in=8, H1=64, H2=32, n_layers=3, train_l1=1, ft=ft_mh, eps=8, st=(10, 14, 8), bd=0)),
        ("G. Fused v12(150K)+6a(H=64,MH,bd=0)",   dict(N_in=256, K_in=8, H1=64, H2=64, n_layers=2, train_l1=1, ft=ft_mh, eps=8, st=(10, 14, 8), bd=0)),
        ("H. Fused v12(150K)+6a(H=64,MH,bd=7)",   dict(N_in=256, K_in=8, H1=64, H2=64, n_layers=2, train_l1=1, ft=ft_mh, eps=8, st=(10, 14, 8), bd=7)),
    ]
    for idx, (lbl, cfg) in enumerate(fused_specs):
        mod = V26BooleanProseModule(
            lib26, cfg["N_in"], cfg["K_in"], V, H1=cfg["H1"], H2=cfg["H2"],
            n_layers=cfg["n_layers"], train_l1=cfg["train_l1"], use_dfa=0,
            residual_init=True, seed=2630 + idx,
        )
        t0 = time.time()
        so0, sw0, sg0 = cfg["st"]
        n_ep = cfg["eps"]
        for ep in range(n_ep):
            div = 1 if ep < n_ep // 2 else (2 if ep < (3 * n_ep) // 4 else 4)
            mod.train_epoch(
                tr_chunks, tr_ids, tr_ids, v12_tr_sc, cfg["ft"], epoch_seed=26300 + idx * 100 + ep,
                step_out=max(2, so0 // div), step_w=max(2, sw0 // div), step_g=max(2, sg0 // div),
                batch_chunks=16, base_drop_mask=cfg["bd"], margin_h=256, wd_shift=10,
            )
        dt = time.time() - t0
        va_d, _, us = mod.eval_stream_int8(va_ids, cfg["ft"], reset_mask=va_reset)
        va_tot = v12_va_sc + va_d
        b_cal, b_96, tau_b, t1, t3 = stage1_bpb_from_scores(va_tot, va_ids, val_bytes, start_idx=6)
        tot_kb = kb_150 + mod.footprint_kb()
        print(
            f"  {lbl:<40s} | {tot_kb:6.1f} KB | Val-12KB BPB={b_cal:.3f} (nat96={b_96:.3f}, tau={tau_b:.0f}) | "
            f"T1={t1:5.1f}% T3={t3:5.1f}% | {us:5.2f} us/tok | {dt:4.1f}s"
        )


# ======================================================================================
# 3. TRACK 1: PRIMARY BENCHMARK — WIKITEXT-2 (V = 8,192) v20 + v25 (6a) EQUAL-BYTE BRIDGE
# ======================================================================================

def evaluate_v20_with_scores(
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

    return {
        "bpb_96": bpb_96, "bpb_cal": bpb_cal, "bpb_c": bpb_c, "bpb_w": bpb_w,
        "tau_c": tau_c, "tau_w": tau_w, "cls_top1": cls_top1,
        "top1": top1_cnt.value / float(N_va - 1) * 100.0,
        "top3": top3_cnt.value / float(N_va - 1) * 100.0,
        "us_tok": (decode_ns.value / 1000.0) / float(N_va - 1),
        "cls_scores": out_cls_scores, "wrd_scores": out_wrd_scores, "wrd_off": out_wrd_off,
    }


def build_v20_budget_model(lib20, pool, target_mb: float, overhead_kb: float, prep, tr_ids, va_ids, val_bytes,
                           tr_acls, tr_atoks, tr_awts, tr_acnts, sig_syn, sig_doc, q_next, p2,
                           ht_all, bias_cls, w_echo_cls, w_attn_cls, W_gate_cls, attn_cls_cap,
                           bias_wrd, w_echo_wrd, w_attn_wrd, W_gate_wrd, attn_wrd_cap,
                           echo_cls_cap, echo_wrd_cap, probe_mask, seed: int = 2026):
    """Prune v20 pool to exact `target_mb` (strictly including overhead_kb) + exact v20 2-half recalib."""
    b_kb = target_mb * 1024.0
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

    N_tr = len(tr_ids)
    rng_r = np.random.default_rng(seed)
    perm = rng_r.permutation(N_tr).astype(np.uint32)
    half = N_tr // 2
    for hi, (p_sub, (sc_s, sw_s, smh_s, sst_s, sp2_s, sat_s)) in enumerate([
        (np.ascontiguousarray(perm[:half], dtype=np.uint32), (3, 3, 1, 1, 1, 2)),
        (np.ascontiguousarray(perm[half:], dtype=np.uint32), (1, 1, 1, 1, 1, 1)),
    ]):
        lib20.recalib_epoch_v20_sparse(
            len(p_sub), 256, prep["tr_cids"].shape[1], prep["tr_wids"].shape[1],
            p2["tr_p2c_cids"].shape[1], p2["tr_p2w_cids"].shape[1], 16,
            _ptr(p_sub, ctypes.c_uint32), _ptr(tr_ids, ctypes.c_uint16), _ptr(prep["mh_bits"], ctypes.c_uint8),
            _ptr(prep["tok_to_cls"], ctypes.c_uint8), _ptr(prep["tok_to_loc"], ctypes.c_uint8), _ptr(prep["cls_off"], ctypes.c_uint16),
            _ptr(prep["tr_cids"], ctypes.c_uint32), _ptr(prep["tr_ccnt"], ctypes.c_uint8),
            _ptr(prep["tr_wids"], ctypes.c_uint32), _ptr(prep["tr_wcnt"], ctypes.c_uint8),
            _ptr(p2["tr_p2c_cids"], ctypes.c_uint32), _ptr(p2["tr_p2c_ccnt"], ctypes.c_uint8),
            _ptr(p2["tr_p2w_cids"], ctypes.c_uint32), _ptr(p2["tr_p2w_ccnt"], ctypes.c_uint8),
            _ptr(prep["tr_st_bits"], ctypes.c_uint8), _ptr(prep["tr_st_cnt"], ctypes.c_uint8),
            _ptr(prep["tr_etok"], ctypes.c_uint16), _ptr(prep["tr_ech"], ctypes.c_uint8), _ptr(prep["tr_ecnt"], ctypes.c_uint8),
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
            sc_s, sw_s, smh_s, sst_s, sp2_s, sat_s, 508, ctypes.c_uint64(int(target_mb * 1000) + 41337 + hi * 997),
        )

    sp = {
        "c_rp": c_rp, "c_ci": c_ci, "c_vi8": _q8(c_val),
        "mh1_rp": mh1_rp, "mh1_ci": mh1_ci, "mh1_vi8": _q8(mh1_val),
        "cs_rp": cs_rp, "cs_ci": cs_ci, "cs_vi8": _q8(cs_val),
        "p2c_rp": p2c_rp, "p2c_ci": p2c_ci, "p2c_vi8": _q8(p2c_val),
        "ac_rp": ac_rp, "ac_ci": ac_ci, "ac_vi8": _q8(ac_val),
        "w_rp": w_rp, "w_ci": w_ci, "w_vi8": _q8(w_val),
        "mh2_rp": mh2_rp, "mh2_ci": mh2_ci, "mh2_vi8": _q8(mh2_val),
        "ws_rp": ws_rp, "ws_ci": ws_ci, "ws_vi8": _q8(ws_val),
        "p2w_rp": p2w_rp, "p2w_ci": p2w_ci, "p2w_vi8": _q8(p2w_val),
        "bias_cls": bc_r, "w_echo_cls": ec_r, "w_attn_cls": wa_c, "W_gate_cls_i8": _q8_gate(wg_c),
        "bias_wrd": bw_r, "w_echo_wrd": ew_r, "w_attn_wrd": wa_w, "W_gate_wrd_i8": _q8_gate(wg_w),
        "tot_kb": tot_kb,
    }
    ht_k, ht_v, ht_m, ht2_k, ht2_v, ht2_m = ht_all
    r_ev = evaluate_v20_with_scores(
        lib20, va_ids, val_bytes, prep["mh_bits"], prep["tok_to_cls"], prep["tok_to_loc"],
        prep["cls_off"], prep["cls_members"], prep["cls_sizes"],
        prep["rare_tok"], sig_syn, sig_doc, q_next,
        prep["va_cids"], prep["va_ccnt"], prep["va_wids"], prep["va_wcnt"], prep["va_bkeys"], prep["va_bcnt"],
        ht_k, ht_v, ht_m, p2, (ht2_k, ht2_v, ht2_m),
        prep["va_st_bits"], prep["va_st_cnt"], prep["va_etok"], prep["va_ech"], prep["va_ecnt"],
        sp["bias_cls"], sp["w_echo_cls"], sp["w_attn_cls"], sp["W_gate_cls_i8"], attn_cls_cap,
        sp["bias_wrd"], sp["w_echo_wrd"], sp["w_attn_wrd"], sp["W_gate_wrd_i8"], attn_wrd_cap,
        is_sparse=1, use_attn=1, sparse=sp, probe_mask=probe_mask,
    )
    return sp, r_ev


def extract_stage1_base_for_v20(lib26, ids, prep, p2, a_cls, a_toks, a_wts, a_cnts,
                                is_sparse: int, attn_cls_cap, dense=None, sp=None):
    N = len(ids)
    out = np.zeros((N, 256), dtype=np.int16)
    is_tr = (N == len(prep["tr_cids"]))
    cids = prep["tr_cids"] if is_tr else prep["va_cids"]
    ccnt = prep["tr_ccnt"] if is_tr else prep["va_ccnt"]
    p2c  = p2["tr_p2c_cids"] if is_tr else p2["va_p2c_cids"]
    p2cc = p2["tr_p2c_ccnt"] if is_tr else p2["va_p2c_ccnt"]
    sb   = prep["tr_st_bits"] if is_tr else prep["va_st_bits"]
    sc   = prep["tr_st_cnt"] if is_tr else prep["va_st_cnt"]
    et   = prep["tr_etok"] if is_tr else prep["va_etok"]
    ech  = prep["tr_ech"] if is_tr else prep["va_ech"]
    ecnt = prep["tr_ecnt"] if is_tr else prep["va_ecnt"]

    def _g(d, k): return None if d is None else d.get(k, None)
    src = sp if is_sparse else dense
    lib26.extract_v20_stage1_base_c(
        N, 256, cids.shape[1], p2c.shape[1], 16, is_sparse, 1,
        _ptr(ids, ctypes.c_uint16), _ptr(prep["mh_bits"], ctypes.c_uint8), _ptr(prep["tok_to_cls"], ctypes.c_uint8),
        _ptr(cids, ctypes.c_uint32), _ptr(ccnt, ctypes.c_uint8),
        _ptr(p2c, ctypes.c_uint32), _ptr(p2cc, ctypes.c_uint8),
        _ptr(sb, ctypes.c_uint8), _ptr(sc, ctypes.c_uint8),
        _ptr(et, ctypes.c_uint16), _ptr(ech, ctypes.c_uint8), _ptr(ecnt, ctypes.c_uint8),
        _ptr(a_cls, ctypes.c_uint8), _ptr(a_toks, ctypes.c_uint16), _ptr(a_wts, ctypes.c_uint8), _ptr(a_cnts, ctypes.c_uint8),
        _ptr(_g(dense, "W_cls_i8"), ctypes.c_int8), _ptr(_g(dense, "W_mh1_i8"), ctypes.c_int8),
        _ptr(_g(dense, "W_cls_st_i8"), ctypes.c_int8), _ptr(_g(dense, "W_p2_cls_i8"), ctypes.c_int8),
        _ptr(_g(dense, "W_acls_i8"), ctypes.c_int8),
        _ptr(_g(sp, "c_rp"), ctypes.c_uint32), _ptr(_g(sp, "c_ci"), ctypes.c_uint8), _ptr(_g(sp, "c_vi8"), ctypes.c_int8),
        _ptr(_g(sp, "mh1_rp"), ctypes.c_uint32), _ptr(_g(sp, "mh1_ci"), ctypes.c_uint8), _ptr(_g(sp, "mh1_vi8"), ctypes.c_int8),
        _ptr(_g(sp, "cs_rp"), ctypes.c_uint32), _ptr(_g(sp, "cs_ci"), ctypes.c_uint8), _ptr(_g(sp, "cs_vi8"), ctypes.c_int8),
        _ptr(_g(sp, "p2c_rp"), ctypes.c_uint32), _ptr(_g(sp, "p2c_ci"), ctypes.c_uint8), _ptr(_g(sp, "p2c_vi8"), ctypes.c_int8),
        _ptr(_g(sp, "ac_rp"), ctypes.c_uint32), _ptr(_g(sp, "ac_ci"), ctypes.c_uint8), _ptr(_g(sp, "ac_vi8"), ctypes.c_int8),
        _ptr(src["bias_cls"], ctypes.c_int32), _ptr(src["w_echo_cls"], ctypes.c_int32),
        _ptr(src["w_attn_cls"], ctypes.c_int32), _ptr(src["W_gate_cls_i8"], ctypes.c_int8),
        _ptr(attn_cls_cap, ctypes.c_int32), _ptr(out, ctypes.c_int16),
    )
    return out


def eval_fused_v20_plus_v26(
    lib26, va_ids, val_bytes, prep, p2, va_atoks, va_awts, va_acnts, ht_all, attn_wrd_cap,
    base_ev, v26_mod, feat_table, va_reset, is_sparse: int, dense=None, sp=None, probe_mask=None
):
    """Exact bit-exact int8 fused evaluation: v20 + v25 (6a) Stage-1 delta + genuine Top-6 causal Stage-2 decode."""
    delta_va, h1_va, us_v26 = v26_mod.eval_stream_int8(va_ids, feat_table, reset_mask=va_reset, return_h1=True)
    tot_cls = np.ascontiguousarray(base_ev["cls_scores"] + delta_va, dtype=np.int32)
    bpb_96, bpb_cal, bpb_c, bpb_w, tau_c, tau_w, cls_t1 = compute_exact_chain_rule_bpb(
        tot_cls, base_ev["wrd_scores"], base_ev["wrd_off"], va_ids,
        prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"], val_bytes,
    )
    t1_c = ctypes.c_int32(0)
    t3_c = ctypes.c_int32(0)
    ht_k, ht_v, ht_m, ht2_k, ht2_v, ht2_m = ht_all
    src = sp if is_sparse else dense
    def _g(d, k): return None if d is None else d.get(k, None)
    lib26.eval_v26_fused_causal_top13_c(
        len(va_ids), len(prep["tok_to_cls"]), 256, prep["va_bkeys"].shape[1], p2["va_p2w_bkeys"].shape[1], 16,
        is_sparse, 1,
        _ptr(va_ids, ctypes.c_uint16), _ptr(prep["mh_bits"], ctypes.c_uint8),
        _ptr(prep["tok_to_cls"], ctypes.c_uint8), _ptr(prep["tok_to_loc"], ctypes.c_uint8),
        _ptr(prep["cls_off"], ctypes.c_uint16), _ptr(prep["cls_members"], ctypes.c_uint16),
        _ptr(tot_cls, ctypes.c_int32),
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
        _ptr(attn_wrd_cap, ctypes.c_int32), ctypes.byref(t1_c), ctypes.byref(t3_c),
    )
    n_ev = len(va_ids) - 1
    return {
        "bpb_cal": bpb_cal, "bpb_96": bpb_96, "bpb_c": bpb_c, "bpb_w": bpb_w,
        "tau_c": tau_c, "tau_w": tau_w, "cls_top1": cls_t1,
        "top1": t1_c.value * 100.0 / n_ev, "top3": t3_c.value * 100.0 / n_ev,
        "us_v20": base_ev["us_tok"], "us_v26": us_v26, "us_tok": base_ev["us_tok"] + us_v26,
        "cls_scores": tot_cls, "wrd_scores": base_ev["wrd_scores"], "wrd_off": base_ev["wrd_off"],
        "h1_va": h1_va, "delta_va": delta_va,
    }


def generate_v26_rollout(
    lib26, lib19, prompt_ids: np.ndarray, max_new: int, top_k: int, seed: int,
    prep, p2, sig_syn, sig_doc, q_next, ht_all, attn_cls_cap, attn_wrd_cap,
    sp_v20, v26_mod=None, feat_table=None, is_sparse: int = 1, dense_v20=None
) -> np.ndarray:
    """True live causal rollout of v20 (or fused v20 + v25 6a) with Guardrail-2 + 3-gram no-repeat."""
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

        ext_delta_1 = None
        if v26_mod is not None:
            d_all, _, _ = v26_mod.eval_stream_int8(seq, feat_table, reset_mask=None)
            ext_delta_1 = np.ascontiguousarray(d_all[idx], dtype=np.int32)

        rec = np.array([x for x in ids_list[-12:] if tok_to_cls[x] >= 24], dtype=np.uint16)
        seq_prefix = np.ascontiguousarray(ids_list, dtype=np.uint16)
        st_1 = np.ascontiguousarray(st_bits[idx, :st_cnt[idx]], dtype=np.uint8)
        et_1 = np.ascontiguousarray(etok[idx, :ecnt[idx]], dtype=np.uint16)
        ec_1 = np.ascontiguousarray(ech[idx, :ecnt[idx]], dtype=np.uint8)

        nxt = lib26.decode_next_v26_fused_int8(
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
            _ptr(ext_delta_1, ctypes.c_int32),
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


def compute_rollout_syntax_health(rollouts: list[np.ndarray], vocab: list[str], prompt_len: int):
    """Automated objective grammar/syntax health metrics across 50 80-token live rollouts."""
    punct_set = {",", ".", ";", ":", ")", "]", "!", "?"}
    det_set = {"the", "a", "an", "his", "her", "their", "its", "this", "that"}
    verb_be = {"was", "were", "is", "are", "had", "has"}
    bal_paren = 0
    bal_quote = 0
    dbl_punct = 0
    dbl_func = 0
    tot_pairs = 0
    sent_end_ok = 0

    for seq in rollouts:
        gen = seq[prompt_len:]
        words = [vocab[int(x)].strip().lower() for x in gen]
        txt = "".join(vocab[int(x)] for x in gen)
        # Balanced parens and quotes
        p_depth = 0
        p_bad = False
        for ch in txt:
            if ch == "(": p_depth += 1
            elif ch == ")":
                p_depth -= 1
                if p_depth < 0: p_bad = True
        if (not p_bad) and p_depth == 0:
            bal_paren += 1
        if txt.count('"') % 2 == 0:
            bal_quote += 1
        if "." in words:
            sent_end_ok += 1
        for a, b in zip(words[:-1], words[1:]):
            if not a or not b: continue
            tot_pairs += 1
            if a in punct_set and b in punct_set and a == b:
                dbl_punct += 1
            if (a in det_set and b in det_set) or (a in verb_be and b in verb_be):
                dbl_func += 1

    n = max(1, len(rollouts))
    return {
        "paren_bal": bal_paren * 100.0 / n,
        "quote_bal": bal_quote * 100.0 / n,
        "sent_end": sent_end_ok * 100.0 / n,
        "dbl_punct_pct": dbl_punct * 100.0 / max(1, tot_pairs),
        "dbl_func_pct": dbl_func * 100.0 / max(1, tot_pairs),
    }


def _save_sp_dict(path: str, sp: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    to_save = {k: (np.array([v], dtype=np.float64) if isinstance(v, float) else v) for k, v in sp.items()}
    np.savez(path, **to_save)


def _load_sp_dict(path: str) -> dict:
    d = np.load(path)
    out = {}
    for k in d.files:
        if k == "tot_kb":
            out[k] = float(d[k][0])
        else:
            out[k] = np.ascontiguousarray(d[k])
    return out


def run_wt2_prose_bridge(lib26, epochs: int = 3, base_drop: int = 0, wt2_stage: str = "all", wt2_only: str = ""):
    only_set = set(x.strip() for x in wt2_only.split(",") if x.strip()) if wt2_only else None
    print("\n" + "=" * 124)
    print(f"TRACK 1 — WIKITEXT-2 OPEN-DOMAIN PROSE BRIDGE [stage={wt2_stage}, bd={base_drop}, only={wt2_only or 'ALL'}] (`v20 Unified + v25 1L/6a/6b-Skip`, V = 8,192)")
    print("Stage-1 Residual (V_c=256) fed v19/v20 K=8/256 Multi-Hot Bit-Codes (N_in=256) | Strict Equal-Byte 4.00 MB & 8.00 MB + Full")
    print("=" * 124)

    ckpt_dir = f"/tmp/v26_wt2_ckpts_bd{base_drop}"
    sp_dir = "/tmp/v26_wt2_sp_cache"
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(sp_dir, exist_ok=True)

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

    print(f"  Loaded cached WT2 v19+v20 checkpoints in {time.time() - t0:.1f}s | Static Overhead={overhead_kb:.1f} KB")

    feat_mh = np.ascontiguousarray(prep["mh_bits"].astype(np.uint16))
    tr_tgt_cls = np.ascontiguousarray(prep["tok_to_cls"][tr_ids].astype(np.uint16))
    va_tgt_cls = np.ascontiguousarray(prep["tok_to_cls"][va_ids].astype(np.uint16))

    nl_id = prep["nl_id"]
    tr_reset = np.zeros(len(tr_ids), dtype=np.uint8)
    tr_reset[2:] = ((tr_ids[1:-1] == nl_id) & (tr_ids[:-2] == nl_id)).astype(np.uint8)
    va_reset = np.zeros(len(va_ids), dtype=np.uint8)
    va_reset[2:] = ((va_ids[1:-1] == nl_id) & (va_ids[:-2] == nl_id)).astype(np.uint8)
    tr_chunks = build_chunks_from_boundaries(len(tr_ids), tr_reset, chunk_len=128)
    print(f"  WT2 Train={len(tr_ids):,} toks ({len(tr_chunks) - 1:,} chunks, avg len={len(tr_ids)/(len(tr_chunks)-1):.1f}) | Val-100KB={len(va_ids):,} toks ({val_bytes:,} B)")

    kb_6a_64  = V26BooleanProseModule(lib26, 256, 8, 256, H1=64,  H2=64,  n_layers=2).footprint_kb()
    kb_1l_128 = V26BooleanProseModule(lib26, 256, 8, 256, H1=128, H2=0,   n_layers=1).footprint_kb()
    kb_sk_96  = V26BooleanProseModule(lib26, 256, 8, 256, H1=96,  H2=64,  n_layers=3).footprint_kb()
    kb_6a_128 = V26BooleanProseModule(lib26, 256, 8, 256, H1=128, H2=128, n_layers=2).footprint_kb()
    print(f"  Exact Stage-1 footprints (N_in=256 MH, V_c=256): 6a(64)={kb_6a_64:.1f} KB | 6b-Skip(96+64)={kb_sk_96:.1f} KB | 1L(128)={kb_1l_128:.1f} KB | 6a(128)={kb_6a_128:.1f} KB")

    sp_files = {
        "4m":   (os.path.join(sp_dir, "sp_4m.npz"),   4.00),
        "4m_t": (os.path.join(sp_dir, "sp_4m_t.npz"), 4.00 - kb_6a_128 / 1024.0),
        "8m":   (os.path.join(sp_dir, "sp_8m.npz"),   8.00),
        "8m_t": (os.path.join(sp_dir, "sp_8m_t.npz"), 8.00 - kb_6a_128 / 1024.0),
    }
    need_pool = any(not os.path.exists(p) for p, _ in sp_files.values())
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
        print(f"  Prepared v20 global prune pool in {time.time() - t_pl:.1f}s")

    def _get_sp(key):
        path, mb = sp_files[key]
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
            return sp, ev
        sp, ev = build_v20_budget_model(
            lib20, pool, mb, overhead_kb, prep, tr_ids, va_ids, val_bytes,
            tr_acls, tr_atoks, tr_awts, tr_acnts, sig_syn, sig_doc, q_next, p2,
            ht_all, bias_cls, w_echo_cls, w_attn_cls, W_gate_cls, attn_cls_cap,
            bias_wrd, w_echo_wrd, w_attn_wrd, W_gate_wrd, attn_wrd_cap,
            echo_cls_cap, echo_wrd_cap, probe_mask,
        )
        _save_sp_dict(path, sp)
        return sp, ev

    sp_4m,   ev_v20_4m   = _get_sp("4m")
    sp_4m_t, ev_v20_4m_t = _get_sp("4m_t")
    sp_8m,   ev_v20_8m   = _get_sp("8m")
    sp_8m_t, ev_v20_8m_t = _get_sp("8m_t")

    dense_full = {
        "W_cls_i8": _q8(W_cls), "W_mh1_i8": _q8(W_mh1), "W_cls_st_i8": _q8(W_cls_st),
        "W_p2_cls_i8": _q8(W_p2_cls), "W_acls_i8": _q8(W_acls),
        "W_wrd_i8": _q8(W_wrd), "wrd_row_off": prep["wrd_row_off"], "W_mh2_i8": _q8(W_mh2),
        "W_wrd_st_i8": _q8(W_wrd_st), "W_p2_wrd_i8": _q8(W_p2_wrd), "p2w_row_off": p2["p2w_row_off"],
        "bias_cls": bias_cls, "w_echo_cls": w_echo_cls, "w_attn_cls": w_attn_cls, "W_gate_cls_i8": _q8_gate(W_gate_cls),
        "bias_wrd": bias_wrd, "w_echo_wrd": w_echo_wrd, "w_attn_wrd": w_attn_wrd, "W_gate_wrd_i8": _q8_gate(W_gate_wrd),
    }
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
    nnz_all = sum(int((dense_full[k] != 0).sum()) for k in ("W_cls_i8","W_mh1_i8","W_cls_st_i8","W_p2_cls_i8","W_acls_i8","W_wrd_i8","W_mh2_i8","W_wrd_st_i8","W_p2_wrd_i8"))
    mb_full = (overhead_kb * 1024 + nnz_all * 2 + (len(prep["cls_hits"]) + len(prep["wrd_hits"]) + p2["n_C_p2c"] + p2["n_C_p2w"] + 1029) * 4) / (1024.0 * 1024.0)
    del W_cls, W_mh1, W_cls_st, W_wrd, W_mh2, W_wrd_st, W_p2_cls, W_p2_wrd, W_acls
    if pool is not None:
        del pool

    def _run_or_load_solo(key, label, H1, H2, n_layers, seed):
        if only_set is not None and key not in only_set:
            return
        p_ck = os.path.join(ckpt_dir, f"solo_{key}.npz")
        if os.path.exists(p_ck):
            mod = V26BooleanProseModule.load_ckpt(lib26, p_ck)
            dt = 0.0
        else:
            mod = V26BooleanProseModule(lib26, 256, 8, 256, H1=H1, H2=H2, n_layers=n_layers, train_l1=1, use_dfa=0, residual_init=False, seed=seed)
            t_s = time.time()
            for ep in range(epochs):
                div = 1 if ep == 0 else (3 if epochs == 2 else (2 if ep == 1 else 4))
                mod.train_epoch(
                    tr_chunks, tr_ids, tr_tgt_cls, None, feat_mh, epoch_seed=seed * 100 + ep,
                    step_out=max(2, 16 // div), step_w=max(2, 16 // div), step_g=max(2, 10 // div),
                    batch_chunks=16, base_drop_mask=0, margin_h=256, wd_shift=10,
                )
                sc_e, _, _ = mod.eval_stream_int8(va_ids, feat_mh, reset_mask=va_reset)
                bc_e, b96_e, _, t1_e, t3_e = stage1_bpb_from_scores(sc_e, va_tgt_cls, val_bytes)
                print(f"    [{label}] ep {ep+1}/{epochs} ({time.time()-t_s:.1f}s) | Stage-1 Cls BPB={bc_e:.3f} (nat96={b96_e:.3f}) | Cls T1={t1_e:5.2f}% T3={t3_e:5.2f}%")
            dt = time.time() - t_s
            mod.save_ckpt(p_ck)
        sc, _, us = mod.eval_stream_int8(va_ids, feat_mh, reset_mask=va_reset)
        b_c, b_96, _, t1, t3 = stage1_bpb_from_scores(sc, va_tgt_cls, val_bytes)
        print(f"  {label:<38s} | {mod.footprint_kb():5.1f} KB | Stage-1 Cls BPB={b_c:.3f} (nat96={b_96:.3f}) | Cls T1={t1:5.2f}% T3={t3:5.2f}% | {us:5.2f} us/tok | {dt:4.1f}s")

    if wt2_stage in ("all", "0", "diag"):
        print("\n--- [PROBE 0] Standalone v25 Stage-1 Probe on WT2 (256 classes, ZERO n-gram table, ZERO floats) ---")
        _run_or_load_solo("1l_128",  "Standalone v25 1L Int-TP (H=128)",      128, 0,  1, 2601)
        _run_or_load_solo("sk_96",   "Standalone v25 6b-Skip (H1=96, H2=64)", 96,  64, 3, 2602)
        _run_or_load_solo("6a_128",  "Standalone v25 6a Int-TP (H=128)",      128, 128, 2, 2600)
        if wt2_stage == "0":
            return

    def _train_or_load_res(key, label, base_fn, base_ev, base_mb, is_sparse, sp_m, dense_m,
                           H1, H2, n_layers, train_l1, use_dfa, n_ep, seed, bd=0):
        if only_set is not None and key not in only_set:
            return None, None, 0.0
        p_ck = os.path.join(ckpt_dir, f"res_{key}.npz")
        if os.path.exists(p_ck):
            mod = V26BooleanProseModule.load_ckpt(lib26, p_ck)
            ev_ep = eval_fused_v20_plus_v26(
                lib26, va_ids, val_bytes, prep, p2, va_atoks, va_awts, va_acnts, ht_all, attn_wrd_cap,
                base_ev, mod, feat_mh, va_reset, is_sparse=is_sparse, dense=dense_m, sp=sp_m, probe_mask=probe_mask,
            )
            tot_mb = base_mb + mod.footprint_kb() / 1024.0
            print(
                f"    [{label} (cached)] CalBPB={ev_ep['bpb_cal']:.3f} (nat96={ev_ep['bpb_96']:.3f} | "
                f"Cls={ev_ep['bpb_c']:.3f} + Wrd={ev_ep['bpb_w']:.3f}) | T1={ev_ep['top1']:.2f}% T3={ev_ep['top3']:.2f}% "
                f"(ClsT1={ev_ep['cls_top1']:.2f}%) | |delta|_std={ev_ep['delta_va'][1:].std()/96.0:.2f} nats"
            )
            return mod, ev_ep, tot_mb
        base_tr_i16 = base_fn()
        mod = V26BooleanProseModule(
            lib26, 256, 8, 256, H1=H1, H2=H2, n_layers=n_layers,
            train_l1=train_l1, use_dfa=use_dfa, residual_init=True, seed=seed,
        )
        t_tr = time.time()
        for ep in range(n_ep):
            div = 1 if ep == 0 else (3 if n_ep == 2 else (2 if ep == 1 else 4))
            mod.train_epoch(
                tr_chunks, tr_ids, tr_tgt_cls, base_tr_i16, feat_mh, epoch_seed=seed * 100 + ep,
                step_out=max(2, 10 // div), step_w=max(2, 14 // div), step_g=max(2, 8 // div),
                batch_chunks=16, base_drop_mask=bd, margin_h=256, wd_shift=10,
            )
            ev_ep = eval_fused_v20_plus_v26(
                lib26, va_ids, val_bytes, prep, p2, va_atoks, va_awts, va_acnts, ht_all, attn_wrd_cap,
                base_ev, mod, feat_mh, va_reset, is_sparse=is_sparse, dense=dense_m, sp=sp_m, probe_mask=probe_mask,
            )
            print(
                f"    [{label}] ep {ep+1}/{n_ep} ({time.time()-t_tr:.1f}s) | "
                f"CalBPB={ev_ep['bpb_cal']:.3f} (nat96={ev_ep['bpb_96']:.3f} | Cls={ev_ep['bpb_c']:.3f} + Wrd={ev_ep['bpb_w']:.3f}) | "
                f"T1={ev_ep['top1']:.2f}% T3={ev_ep['top3']:.2f}% (ClsT1={ev_ep['cls_top1']:.2f}%) | "
                f"|delta|_std={ev_ep['delta_va'][1:].std()/96.0:.2f} nats"
            )
        mod.save_ckpt(p_ck)
        tot_mb = base_mb + mod.footprint_kb() / 1024.0
        return mod, ev_ep, tot_mb

    # Lazy base extractors (only run if a checkpoint needs training!)
    _base_cache = {}
    def _get_base(tag, is_sp, sp_m, dn_m):
        if tag not in _base_cache:
            t_ex = time.time()
            _base_cache[tag] = extract_stage1_base_for_v20(lib26, tr_ids, prep, p2, tr_acls, tr_atoks, tr_awts, tr_acnts, is_sp, attn_cls_cap, dense=dn_m, sp=sp_m)
            print(f"  Extracted frozen v20 ({tag}) Stage-1 train base logits in {time.time() - t_ex:.1f}s")
        return _base_cache[tag]

    if wt2_stage in ("all", "4m", "diag"):
        print(f"\n--- [STAGE A] Strict Equal-Byte 4.00 MB Head-to-Head (v20 4.00 MB vs v20 3.86 MB + v25 <= 0.14 MB, bd={base_drop}) ---")
        fn4 = lambda: _get_base("3.86M", 1, sp_4m_t, None)
        mod_4m_64,  ev_4m_64,  mb_4m_64  = _train_or_load_res("4m_6a64",  "4M + 6a(H=64)",       fn4, ev_v20_4m_t, sp_4m_t["tot_kb"]/1024.0, 1, sp_4m_t, None, 64,  64,  2, 1, 0, epochs, 2610, bd=base_drop)
        mod_4m_1l,  ev_4m_1l,  mb_4m_1l  = _train_or_load_res("4m_1l128", "4M + 1L(H=128)",      fn4, ev_v20_4m_t, sp_4m_t["tot_kb"]/1024.0, 1, sp_4m_t, None, 128, 0,   1, 1, 0, epochs, 2612, bd=base_drop)
        mod_4m_sk,  ev_4m_sk,  mb_4m_sk  = _train_or_load_res("4m_sk96",  "4M + 6b-Skip(96+64)", fn4, ev_v20_4m_t, sp_4m_t["tot_kb"]/1024.0, 1, sp_4m_t, None, 96,  64,  3, 1, 0, epochs, 2613, bd=base_drop)
        mod_4m_128, ev_4m_128, mb_4m_128 = _train_or_load_res("4m_6a128", "4M + 6a(H=128)",      fn4, ev_v20_4m_t, sp_4m_t["tot_kb"]/1024.0, 1, sp_4m_t, None, 128, 128, 2, 1, 0, epochs, 2611, bd=base_drop)
        _base_cache.clear()
        if wt2_stage == "4m":
            return

    if wt2_stage in ("all", "8m", "diag"):
        print(f"\n--- [STAGE B] Strict Equal-Byte 8.00 MB Head-to-Head + Ablations (Frozen-L1 vs 1L vs 6b-Skip vs 6a, bd={base_drop}) ---")
        fn8 = lambda: _get_base("7.86M", 1, sp_8m_t, None)
        mod_8m_frz, ev_8m_frz, mb_8m_frz = _train_or_load_res("8m_frz",   "8M + Frozen-L1(128)", fn8, ev_v20_8m_t, sp_8m_t["tot_kb"]/1024.0, 1, sp_8m_t, None, 128, 128, 2, 0, 0, epochs, 2620, bd=base_drop)
        mod_8m_1l,  ev_8m_1l,  mb_8m_1l  = _train_or_load_res("8m_1l128", "8M + 1L Int-TP(128)", fn8, ev_v20_8m_t, sp_8m_t["tot_kb"]/1024.0, 1, sp_8m_t, None, 128, 0,   1, 1, 0, epochs, 2621, bd=base_drop)
        mod_8m_sk,  ev_8m_sk,  mb_8m_sk  = _train_or_load_res("8m_sk96",  "8M + 6b-Skip(96+64)", fn8, ev_v20_8m_t, sp_8m_t["tot_kb"]/1024.0, 1, sp_8m_t, None, 96,  64,  3, 1, 0, epochs, 2623, bd=base_drop)
        mod_8m_6a,  ev_8m_6a,  mb_8m_6a  = _train_or_load_res("8m_6a128", "8M + 6a Int-TP(128)", fn8, ev_v20_8m_t, sp_8m_t["tot_kb"]/1024.0, 1, sp_8m_t, None, 128, 128, 2, 1, 0, epochs, 2622, bd=base_drop)
        _base_cache.clear()
        if wt2_stage == "8m":
            return

    if wt2_stage in ("all", "full", "diag"):
        print(f"\n--- [STAGE C] Asymptotic Ceiling (Full Unpruned v20 67.03 MB + v25 <= 0.14 MB, bd={base_drop}) ---")
        fnf = lambda: _get_base("Full", 0, None, dense_full)
        mod_fl_1l, ev_fl_1l, mb_fl_1l = _train_or_load_res("fl_1l128", "Full + 1L Int-TP(128)", fnf, ev_v20_full, mb_full, 0, None, dense_full, 128, 0,   1, 1, 0, epochs, 2631, bd=base_drop)
        mod_fl_sk, ev_fl_sk, mb_fl_sk = _train_or_load_res("fl_sk96",  "Full + 6b-Skip(96+64)", fnf, ev_v20_full, mb_full, 0, None, dense_full, 96,  64,  3, 1, 0, epochs, 2632, bd=base_drop)
        mod_fl_6a, ev_fl_6a, mb_fl_6a = _train_or_load_res("fl_6a128", "Full + 6a Int-TP(128)", fnf, ev_v20_full, mb_full, 0, None, dense_full, 128, 128, 2, 1, 0, epochs, 2630, bd=base_drop)
        _base_cache.clear()
        if wt2_stage == "full":
            return

    # Select best equal-byte 8.00 MB candidate for deep paraphrase + 50-rollout diagnostics
    cand_8m = [
        ("1L(128)",       mod_8m_1l, ev_8m_1l),
        ("6b-Skip(96+64)",mod_8m_sk, ev_8m_sk),
        ("6a(128)",       mod_8m_6a, ev_8m_6a),
    ]
    best_8m_name, mod_8m_best, ev_8m_best = min(cand_8m, key=lambda x: x[2]["bpb_cal"])
    print(f"\n  >> Selected Best Equal-Byte 8.00 MB Residual Variant for Deep Probes & 50 Rollouts: {best_8m_name} (CalBPB={ev_8m_best['bpb_cal']:.3f})")

    # ==================================================================================
    # [DIAG 1] OVERALL VAL-100KB EQUAL-BYTE SUMMARY TABLE
    # ==================================================================================
    print("\n" + "=" * 124)
    print("[DIAG 1] OVERALL VAL-100KB EQUAL-BYTE COMPARISON (25,443 toks / 100,000 B, ZERO FLOATS, ZERO BPTT)")
    print("=" * 124)
    rows_diag1 = [
        ("v20 Unified Baseline (4.00 MB)",        sp_4m["tot_kb"]/1024.0,   ev_v20_4m),
        ("v20(3.86M) + v25 6a H=64  (<=4.00 MB)", mb_4m_64,                 ev_4m_64),
        ("v20(3.86M) + v25 1L H=128 (<=4.00 MB)", mb_4m_1l,                 ev_4m_1l),
        ("v20(3.86M) + v25 6b-Skip  (<=4.00 MB)", mb_4m_sk,                 ev_4m_sk),
        ("v20(3.86M) + v25 6a H=128 (4.00 MB)",   mb_4m_128,                ev_4m_128),
        ("v20 Unified Baseline (8.00 MB)",        sp_8m["tot_kb"]/1024.0,   ev_v20_8m),
        ("v20(7.86M) + Frozen-L1 H=128 (8.00M)",  mb_8m_frz,                ev_8m_frz),
        ("v20(7.86M) + v25 1L H=128 (<=8.00M)",   mb_8m_1l,                 ev_8m_1l),
        ("v20(7.86M) + v25 6b-Skip  (<=8.00M)",   mb_8m_sk,                 ev_8m_sk),
        ("v20(7.86M) + v25 6a H=128 (8.00 MB)",   mb_8m_6a,                 ev_8m_6a),
        ("v20 Unified Full Ceiling (67.03 MB)",   mb_full,                  ev_v20_full),
        ("v20 Full + v25 1L H=128   (67.16 MB)",  mb_fl_1l,                 ev_fl_1l),
        ("v20 Full + v25 6b-Skip    (67.14 MB)",  mb_fl_sk,                 ev_fl_sk),
        ("v20 Full + v25 6a H=128   (67.17 MB)",  mb_fl_6a,                 ev_fl_6a),
    ]
    for lbl, mb, ev in rows_diag1:
        print(
            f"  {lbl:<40s} | {mb:5.2f} MB | CalBPB={ev['bpb_cal']:.3f} (nat96={ev['bpb_96']:.3f} | "
            f"Cls={ev['bpb_c']:.3f} + Wrd={ev['bpb_w']:.3f}) | T1={ev['top1']:5.2f}% T3={ev['top3']:5.2f}% "
            f"(ClsT1={ev['cls_top1']:5.2f}%) | {ev['us_tok']:5.2f} us/tok"
        )

    # ==================================================================================
    # [DIAG 2] COMPOSITIONAL NOVELTY & LOCAL-PRIOR HIJACKING SLICES (8.00 MB EQUAL-BYTE)
    # ==================================================================================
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

    b_v20_8 = per_token_bits_chain(ev_v20_8m["cls_scores"], ev_v20_8m["wrd_scores"], ev_v20_8m["wrd_off"], va_ids, prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"], ev_v20_8m["tau_c"], ev_v20_8m["tau_w"])
    b_frz_8 = per_token_bits_chain(ev_8m_frz["cls_scores"], ev_8m_frz["wrd_scores"], ev_8m_frz["wrd_off"], va_ids, prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"], ev_8m_frz["tau_c"], ev_8m_frz["tau_w"])
    b_1l_8  = per_token_bits_chain(ev_8m_1l["cls_scores"],  ev_8m_1l["wrd_scores"],  ev_8m_1l["wrd_off"],  va_ids, prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"], ev_8m_1l["tau_c"],  ev_8m_1l["tau_w"])
    b_sk_8  = per_token_bits_chain(ev_8m_sk["cls_scores"],  ev_8m_sk["wrd_scores"],  ev_8m_sk["wrd_off"],  va_ids, prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"], ev_8m_sk["tau_c"],  ev_8m_sk["tau_w"])
    b_6a_8  = per_token_bits_chain(ev_8m_6a["cls_scores"],  ev_8m_6a["wrd_scores"],  ev_8m_6a["wrd_off"],  va_ids, prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"], ev_8m_6a["tau_c"],  ev_8m_6a["tau_w"])
    b_bst_8 = per_token_bits_chain(ev_8m_best["cls_scores"], ev_8m_best["wrd_scores"], ev_8m_best["wrd_off"], va_ids, prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"], ev_8m_best["tau_c"], ev_8m_best["tau_w"])
    is_post_surp = np.zeros(N_va, dtype=bool); is_post_surp[4:] = b_v20_8[3:-1] >= 6.0

    slices = [
        ("Seen Surface Trigrams (cnt>=5)",       valid_all & (va_tg_cnt >= 5)),
        ("Unseen Surface Trigrams (cnt==0)",     valid_all & (va_tg_cnt == 0)),
        ("Unseen/Rare Surface Bigrams (cnt<=2)", valid_all & (va_bg_cnt <= 2)),
        ("Local-Hijack: Top-10 Freq Prev Tok",   valid_all & is_top10_prev),
        ("Post-Surprise Recovery (prev>=6b)",    valid_all & is_post_surp),
        ("Zero-Exact-Match Recurring Probe",     valid_all & probe_mask),
    ]
    print("\n--- [DIAG 2] Compositional Novelty & Local-Prior Hijacking Slices (Strict 8.00 MB Equal-Byte) ---")
    print(f"  {'Slice':<38s} | {'Toks':>6s} | {'v20-8M':>6s} | {'FrzL1':>6s} | {'+1L':>6s} | {'+Skip':>6s} | {'+6a':>6s} | {'d(Bst-v20)':>10s} | {'d(Bst-Frz)':>10s}")
    print("  " + "-" * 116)
    for sname, mask in slices:
        tb = float(tok_blen[mask].sum())
        r0 = float(b_v20_8[mask].sum()) / tb
        rf = float(b_frz_8[mask].sum()) / tb
        r1 = float(b_1l_8[mask].sum()) / tb
        rs = float(b_sk_8[mask].sum()) / tb
        r6 = float(b_6a_8[mask].sum()) / tb
        rb = float(b_bst_8[mask].sum()) / tb
        print(f"  {sname:<38s} | {int(mask.sum()):6d} | {r0:6.3f} | {rf:6.3f} | {r1:6.3f} | {rs:6.3f} | {r6:6.3f} | {rb - r0:+10.3f} | {rb - rf:+10.3f}")

    # ==================================================================================
    # [DIAG 3] 200-CONTEXT UNSUPERVISED PARAPHRASE-SWAP STABILITY PROBE (EXACT v24 PROTOCOL!)
    # ==================================================================================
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

    para_positions = []; para_examples = []
    for t in range(96, N_va - 1):
        w2 = int(va_ids[t - 2]); w2p = int(nn_map[w2])
        if w2p < 0: continue
        new_bg = (np.uint64(w2p) << np.uint64(13)) | np.uint64(va_ids[t - 1])
        pos = int(np.searchsorted(bg_k, new_bg))
        if pos < len(bg_k) and bg_k[pos] == new_bg: continue
        para_positions.append((t, w2, w2p))
        if len(para_examples) < 5:
            para_examples.append((vocab[w2].strip(), vocab[w2p].strip(), vocab[int(va_ids[t - 1])].strip(), vocab[int(va_ids[t])].strip()))
        if len(para_positions) >= 200: break

    def _eval_para_windows(mod_sub: bool):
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
        # Map true Stage-2 wids for exact chain-rule BPB
        yc_s = prep["tok_to_cls"][stream]
        wk = prep["wrd_keys"]; n_W = len(wk)
        swids = np.zeros((L, len(s2_t)), dtype=np.uint32); swcnt = np.zeros(L, dtype=np.uint8)
        for col in range(len(s2_t)):
            idx = np.where(col < sbc)[0]
            fk = sbk[idx, col] | yc_s[idx].astype(np.uint64)
            pos = np.searchsorted(wk, fk); ok = pos < n_W; ok[ok] &= (wk[pos[ok]] == fk[ok])
            mi = idx[ok]; swids[mi, swcnt[mi]] = pos[ok].astype(np.uint32); swcnt[mi] += 1

        # Pass-2 Stage-1 & Stage-2 keys
        u = stream.astype(np.uint64); c_arr = yc_s.astype(np.uint64)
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

        e_v20_8 = evaluate_v20_with_scores(
            lib20, stream, 10000, mh, prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_off"], prep["cls_members"], prep["cls_sizes"],
            prep["rare_tok"], sig_syn, sig_doc, q_next, scids, sccnt, swids, swcnt, sbk, sbc, ht_keys, ht_vals, ht_mask,
            sub_p2, (ht2_keys, ht2_vals, ht2_mask), st_b, st_c, et, ec, ecn,
            sp_8m["bias_cls"], sp_8m["w_echo_cls"], sp_8m["w_attn_cls"], sp_8m["W_gate_cls_i8"], attn_cls_cap,
            sp_8m["bias_wrd"], sp_8m["w_echo_wrd"], sp_8m["w_attn_wrd"], sp_8m["W_gate_wrd_i8"], attn_wrd_cap,
            is_sparse=1, use_attn=1, sparse=sp_8m,
        )
        e_v20_t = evaluate_v20_with_scores(
            lib20, stream, 10000, mh, prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_off"], prep["cls_members"], prep["cls_sizes"],
            prep["rare_tok"], sig_syn, sig_doc, q_next, scids, sccnt, swids, swcnt, sbk, sbc, ht_keys, ht_vals, ht_mask,
            sub_p2, (ht2_keys, ht2_vals, ht2_mask), st_b, st_c, et, ec, ecn,
            sp_8m_t["bias_cls"], sp_8m_t["w_echo_cls"], sp_8m_t["w_attn_cls"], sp_8m_t["W_gate_cls_i8"], attn_cls_cap,
            sp_8m_t["bias_wrd"], sp_8m_t["w_echo_wrd"], sp_8m_t["w_attn_wrd"], sp_8m_t["W_gate_wrd_i8"], attn_wrd_cap,
            is_sparse=1, use_attn=1, sparse=sp_8m_t,
        )
        d_fr, h1_fr, _ = mod_8m_frz.eval_stream_int8(stream, feat_mh, reset_mask=rm, return_h1=True)
        d_1l, h1_1l, _ = mod_8m_1l.eval_stream_int8(stream, feat_mh, reset_mask=rm, return_h1=True)
        d_sk, h1_sk, _ = mod_8m_sk.eval_stream_int8(stream, feat_mh, reset_mask=rm, return_h1=True)
        d_6a, h1_6a, _ = mod_8m_6a.eval_stream_int8(stream, feat_mh, reset_mask=rm, return_h1=True)

        blens = np.array([len(vocab[int(stream[i])].encode("utf-8")) for i in eval_idx], dtype=np.float64)
        b0 = per_token_bits_chain(e_v20_8["cls_scores"], e_v20_8["wrd_scores"], e_v20_8["wrd_off"], stream, prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"], ev_v20_8m["tau_c"], ev_v20_8m["tau_w"])
        bf = per_token_bits_chain(e_v20_t["cls_scores"] + d_fr, e_v20_t["wrd_scores"], e_v20_t["wrd_off"], stream, prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"], ev_8m_frz["tau_c"], ev_8m_frz["tau_w"])
        b1 = per_token_bits_chain(e_v20_t["cls_scores"] + d_1l, e_v20_t["wrd_scores"], e_v20_t["wrd_off"], stream, prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"], ev_8m_1l["tau_c"], ev_8m_1l["tau_w"])
        bs = per_token_bits_chain(e_v20_t["cls_scores"] + d_sk, e_v20_t["wrd_scores"], e_v20_t["wrd_off"], stream, prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"], ev_8m_sk["tau_c"], ev_8m_sk["tau_w"])
        b6 = per_token_bits_chain(e_v20_t["cls_scores"] + d_6a, e_v20_t["wrd_scores"], e_v20_t["wrd_off"], stream, prep["tok_to_cls"], prep["tok_to_loc"], prep["cls_sizes"], ev_8m_6a["tau_c"], ev_8m_6a["tau_w"])
        return (
            float(b0[eval_idx].sum() / blens.sum()),
            float(bf[eval_idx].sum() / blens.sum()),
            float(b1[eval_idx].sum() / blens.sum()),
            float(bs[eval_idx].sum() / blens.sum()),
            float(b6[eval_idx].sum() / blens.sum()),
            h1_fr[eval_idx], h1_1l[eval_idx], h1_sk[eval_idx], h1_6a[eval_idx],
        )

    p0_o, pf_o, p1_o, ps_o, p6_o, hf_o, h1_o, hs_o, h6_o = _eval_para_windows(mod_sub=False)
    p0_s, pf_s, p1_s, ps_s, p6_s, hf_s, h1_s, hs_s, h6_s = _eval_para_windows(mod_sub=True)
    print(f"  Evaluated {len(para_positions)} unseen-bigram paraphrase swaps | Samples: "
          + ", ".join(f"'{a}'->'{b}' before '{c}' (y='{y}')" for a, b, c, y in para_examples))
    print(f"  v20 Unified Baseline (8.00 MB)       : Orig={p0_o:.3f} -> Para={p0_s:.3f} (degrad={p0_s - p0_o:+.3f})")
    print(f"  v20(7.86M) + Frozen-L1 H=128 (8.00M) : Orig={pf_o:.3f} -> Para={pf_s:.3f} (degrad={pf_s - pf_o:+.3f} | H1-Sim={(hf_o == hf_s).mean()*100:.1f}% | vs v20={pf_s - p0_s:+.3f})")
    print(f"  v20(7.86M) + v25 1L H=128   (<=8.00M): Orig={p1_o:.3f} -> Para={p1_s:.3f} (degrad={p1_s - p1_o:+.3f} | H1-Sim={(h1_o == h1_s).mean()*100:.1f}% | vs v20={p1_s - p0_s:+.3f})")
    print(f"  v20(7.86M) + v25 6b-Skip    (<=8.00M): Orig={ps_o:.3f} -> Para={ps_s:.3f} (degrad={ps_s - ps_o:+.3f} | H1-Sim={(hs_o == hs_s).mean()*100:.1f}% | vs v20={ps_s - p0_s:+.3f})")
    print(f"  v20(7.86M) + v25 6a H=128   (8.00 MB): Orig={p6_o:.3f} -> Para={p6_s:.3f} (degrad={p6_s - p6_o:+.3f} | H1-Sim={(h6_o == h6_s).mean()*100:.1f}% | vs v20={p6_s - p0_s:+.3f})")

    # ==================================================================================
    # [DIAG 4] 50 HELD-OUT 80-TOKEN LIVE CAUSAL ROLLOUTS + SYNTACTIC HEALTH + SAMPLES
    # ==================================================================================
    print(f"\n--- [DIAG 4] 50 Held-Out 80-Token Live Causal Rollouts (Strict 8.00 MB, v20 vs v20+{best_8m_name}, ZERO Cherry-Picking!) ---")
    prompts = []
    stride = (N_va - 120) // 50
    for i in range(50):
        s0 = 16 + i * stride
        for off in range(16):
            if int(va_ids[s0 + off]) == nl_id and s0 + off + 25 < N_va:
                s0 = s0 + off + 1
                break
        prompts.append(va_ids[s0:s0 + 24].copy())

    def _run_50_rollouts(label, sp_m, v26_m, top_k: int):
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
            seq = generate_v26_rollout(
                lib26, lib19, pr, 80, top_k, 26000 + pi * 131 + top_k,
                prep, p2, sig_syn, sig_doc, q_next, ht_all, attn_cls_cap, attn_wrd_cap,
                sp_m, v26_mod=v26_m, feat_table=feat_mh, is_sparse=1,
            )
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

    r_v20_k1 = _run_50_rollouts("v20 Unified 8.00 MB (K=1 Greedy)",        sp_8m,   None,        1)
    r_v26_k1 = _run_50_rollouts(f"v20+{best_8m_name} 8.00 MB (K=1 Greedy)",  sp_8m_t, mod_8m_best, 1)
    r_v20_k4 = _run_50_rollouts("v20 Unified 8.00 MB (K=4 Int-Sharp)",     sp_8m,   None,        4)
    r_v26_k4 = _run_50_rollouts(f"v20+{best_8m_name} 8.00 MB (K=4 Sharp)",   sp_8m_t, mod_8m_best, 4)

    print(f"\n--- Unfiltered Fixed-Index Verbatim 80-Token Rollouts (Indices #0, #10, #25, K=4, Strict 8.00 MB, v20 vs v20+{best_8m_name}) ---")
    for idx in (0, 10, 25):
        pr_txt = "".join(vocab[int(x)] for x in prompts[idx]).replace("\n", " / ")
        t20 = "".join(vocab[int(x)] for x in r_v20_k4[idx][24:]).replace("\n", " / ")
        t26 = "".join(vocab[int(x)] for x in r_v26_k4[idx][24:]).replace("\n", " / ")
        print(f"  [Rollout #{idx}] Prompt : {pr_txt}")
        print(f"    v20 (8.00 MB)                : {t20}")
        print(f"    v20+{best_8m_name:<12s} (8.00 MB) : {t26}")

    print(f"\n--- Classic v20 Wikipedia Prompts (48 Tokens, K=4, Strict 8.00 MB, v20 vs v20+{best_8m_name}) ---")
    for pi, pr_s in enumerate([
        " = Battle of Jutland = \n The naval battle was fought between the British Grand Fleet and the German High Seas Fleet in May 1916 . During the engagement , the British",
        " = Pacific Hurricane = \n The tropical cyclone formed over warm waters in September 1998 and reached peak winds near the coast . As the storm moved north ,",
        " The album was released",
    ]):
        p_ids = np.array(bpe.encode(pr_s), dtype=np.uint16)
        s20 = generate_v26_rollout(lib26, lib19, p_ids, 48, 4, 26500 + pi, prep, p2, sig_syn, sig_doc, q_next, ht_all, attn_cls_cap, attn_wrd_cap, sp_8m, None, feat_mh, 1)
        s26 = generate_v26_rollout(lib26, lib19, p_ids, 48, 4, 26500 + pi, prep, p2, sig_syn, sig_doc, q_next, ht_all, attn_cls_cap, attn_wrd_cap, sp_8m_t, mod_8m_best, feat_mh, 1)
        print(f"  [Classic #{pi+1}] {pr_s.replace(chr(10), ' / ')}")
        print(f"    v20 (8.00 MB)               -> {bpe.decode(s20[len(p_ids):].tolist()).replace(chr(10), ' / ')}")
        print(f"    v20+{best_8m_name:<12s} (8.00 MB) -> {bpe.decode(s26[len(p_ids):].tolist()).replace(chr(10), ' / ')}")

    # Summary Verdict
    best_4m_ev = min((ev_4m_64, ev_4m_1l, ev_4m_sk, ev_4m_128), key=lambda e: e["bpb_cal"])
    best_fl_ev = min((ev_fl_1l, ev_fl_sk, ev_fl_6a), key=lambda e: e["bpb_cal"])
    print("\n" + "=" * 124)
    print("v26 WIKITEXT-2 BRIDGE SUMMARY (STRICT EQUAL-BYTE):")
    print(f"  4.00 MB Cap : v20={ev_v20_4m['bpb_cal']:.3f} (Cls={ev_v20_4m['bpb_c']:.3f}, T1={ev_v20_4m['top1']:.2f}%) -> "
          f"Best v20+v25={best_4m_ev['bpb_cal']:.3f} (Cls={best_4m_ev['bpb_c']:.3f}, T1={best_4m_ev['top1']:.2f}%) | "
          f"Delta={best_4m_ev['bpb_cal'] - ev_v20_4m['bpb_cal']:+.3f} BPB (Cls {best_4m_ev['bpb_c'] - ev_v20_4m['bpb_c']:+.3f})")
    print(f"  8.00 MB Cap : v20={ev_v20_8m['bpb_cal']:.3f} (Cls={ev_v20_8m['bpb_c']:.3f}, T1={ev_v20_8m['top1']:.2f}%) -> "
          f"v20+{best_8m_name}={ev_8m_best['bpb_cal']:.3f} (Cls={ev_8m_best['bpb_c']:.3f}, T1={ev_8m_best['top1']:.2f}%) | "
          f"Delta={ev_8m_best['bpb_cal'] - ev_v20_8m['bpb_cal']:+.3f} BPB (Cls {ev_8m_best['bpb_c'] - ev_v20_8m['bpb_c']:+.3f}) | "
          f"vs Frozen-L1={ev_8m_best['bpb_cal'] - ev_8m_frz['bpb_cal']:+.3f}")
    print(f"  Full Ceiling: v20={ev_v20_full['bpb_cal']:.3f} (Cls={ev_v20_full['bpb_c']:.3f}, T1={ev_v20_full['top1']:.2f}%) -> "
          f"Best Full+v25={best_fl_ev['bpb_cal']:.3f} (Cls={best_fl_ev['bpb_c']:.3f}, T1={best_fl_ev['top1']:.2f}%) | "
          f"Delta={best_fl_ev['bpb_cal'] - ev_v20_full['bpb_cal']:+.3f} BPB (Cls {best_fl_ev['bpb_c'] - ev_v20_full['bpb_c']:+.3f})")
    print("=" * 124)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=["tinystories", "wt2", "all"], default="all")
    parser.add_argument("--ts-part", choices=["all", "1", "2", "2b"], default="all")
    parser.add_argument("--wt2-stage", choices=["all", "0", "4m", "8m", "full", "diag"], default="all")
    parser.add_argument("--wt2-only", type=str, default="", help="Comma-separated model keys to run in this batch")
    parser.add_argument("--wt2-epochs", type=int, default=3)
    parser.add_argument("--ts-epochs", type=int, default=12)
    parser.add_argument("--base-drop", type=int, default=0, help="0=exact residual; 7=drop base 1/8 of steps")
    args = parser.parse_args()

    t_all = time.time()
    lib26 = load_v26_kernel()

    if args.track in ("tinystories", "all"):
        run_tinystories_prose_check(lib26, epochs=args.ts_epochs, ts_part=args.ts_part)
    if args.track in ("wt2", "all"):
        run_wt2_prose_bridge(lib26, epochs=args.wt2_epochs, base_drop=args.base_drop, wt2_stage=args.wt2_stage, wt2_only=args.wt2_only)

    print("\n--- [0-FP AUDIT] Strict Mnemonic-Column objdump -d Audit ---")
    for name, path in [("libtsetlin_v26.so", KERNEL_V26_SO), ("libtsetlin_v20.so", "/tmp/libtsetlin_v20.so"), ("libtsetlin_v19.so", "/tmp/libtsetlin_v19.so")]:
        if os.path.exists(path):
            cmd = (
                f"objdump -d {path} | awk -F'\\t' 'NF>=3{{print $3}}' | "
                f"grep -E '\\b(v?(add|sub|mul|div|sqrt|fmadd|fmsub|cvt|ucomi|comi|mov)(ss|sd|ps|pd)|fld|fst|fadd|fmul|fdiv)\\b' | wc -l"
            )
            cnt = int(subprocess.check_output(cmd, shell=True).decode().strip())
            print(f"  {name:<20s}: {cnt} FP instructions")
    print(f"\nTotal v26 wall time ({args.track}): {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
