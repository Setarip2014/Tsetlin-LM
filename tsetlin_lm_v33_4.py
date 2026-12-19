#!/usr/bin/env python3
"""
tsetlin_lm_v33_4.py

Pure-Integer, Zero-FP, Zero-Backprop, Zero-Hash Superposition Tsetlin LM (`v33.4`).

Wraps `tsetlin_v33_4_kernel.c`, extending `v33.3` with two orthogonal, individually
toggleable pure-bitwise mechanisms:
  1. Scoped VSA Permutation-XOR Context-Binding (`xor_ctx=1`):
     Appends 4 non-commutative hyperdimensional binding word pairs (`c1 ^ rotl(c2, 1)`,
     `c1 ^ rotl(sf, 13)`, `c1 ^ rotl(sm, 29)`, `c1 ^ rotl(ss, 43)`) to `v33.3`'s 23-word
     context vector (`0` extra inference bytes).
  2. Signed Ternary-POPCNT Clauses (`C_pop > 0`, `pop_nw in {1, 2}`, `pop_mode in {1, 2}`):
     Each clause stores disjoint `(pos, neg)` bitmasks (`pos & neg == 0`) derived from a
     single signed `int8` TA counter per literal (`{-1, 0, +1}`) and evaluates an exact
     bipolar ternary dot product via `AND + POPCNT` (`0` multiplies, `0` FP) with online
     straight-through `SemFreq` path credit and homeostatic selectivity control.

When `xor_ctx=0` and `C_pop=0`, `v33.4` is bit-exact with `v33.3`.
"""

from __future__ import annotations

import argparse
import ctypes
from pathlib import Path
from typing import Any

import numpy as np

from tsetlin_lm_v33_1_stacked import _expand_pool_spec
from tsetlin_lm_v33_2 import b5_pool, split_tree_tiers
from tsetlin_lm_v33_3 import (
    N_HEADS,
    build_exp_lut_q16,
    build_log_sig_lut_q9,
    compile_openmp_shared,
)
from tsetlin_lm_v33_binary import (
    build_binary_tree,
    build_ecoc_codes,
    build_sigmoid_lut_q16,
    build_tok_aux_tables,
    eval_btree_bpb,
    q6_to_i8,
)

ROOT = Path(__file__).resolve().parent
C_SRC = ROOT / "tsetlin_v33_4_kernel.c"
SO_PATH = Path("/tmp/libtsetlin_v33_4.so")
NW_BASE = 23
NW_CTX = 31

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


class V334BandStruct(ctypes.Structure):
    _fields_ = [
        ("n_nodes", c_i32),
        ("C_and", c_i32),
        ("C_pop", c_i32),
        ("pop_nw", c_i32),
        ("pop_mode", c_i32),
        ("pop_z_q2", c_i32),
        ("pop_t_inc", c_i32),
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
        ("pop_pos", p_u64), ("pop_neg", p_u64), ("pop_slot", p_u8), ("pop_mthr", p_u8),
        ("pop_ta", p_i8), ("pop_k", p_u8), ("pop_tbias", p_i8), ("pop_hits", p_u16),
        ("W_q6", p_i16), ("b_q6", p_i32), ("node_hits", p_u32),
        ("W_8", p_i8), ("b8", p_i32),
        ("stats", p_u64),
    ]


def load_v334_kernel(so_path: Path | None = None) -> ctypes.CDLL:
    sp = SO_PATH if so_path is None else Path(so_path)
    if (not sp.exists()) or (C_SRC.exists() and C_SRC.stat().st_mtime > sp.stat().st_mtime):
        compile_openmp_shared(C_SRC, sp)
    lib = ctypes.CDLL(str(sp))

    lib.v334_omp_max_threads_c.argtypes = []
    lib.v334_omp_max_threads_c.restype = c_i32

    lib.v334_init_ta6_c.argtypes = [
        c_i32, c_i32, c_i32, c_u64, p_u8, p_u8,
        p_u64, p_u64, p_u8, p_u16, p_u16,
    ]
    lib.v334_init_ta6_c.restype = None

    lib.v334_init_pop_c.argtypes = [
        c_i32, c_i32, p_i8, p_u64, p_u64, p_u8, p_u8, p_i8, p_u16,
    ]
    lib.v334_init_pop_c.restype = None

    lib.v334_train_epoch_omp_c.argtypes = [
        c_i32, p_u16, p_u8,
        c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32, ctypes.POINTER(V334BandStruct),
        p_u8, p_i32, p_u8,
        p_u64, p_u16, p_u8, p_u8, p_u16, c_u16,
        p_u8, p_i32, p_u8,
        p_u16, p_i32, p_i32, c_u64,
    ]
    lib.v334_train_epoch_omp_c.restype = None

    lib.v334_eval_int8_c.argtypes = [
        c_i32, p_u16, p_u8,
        c_i32, c_i32,
        c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32,
        c_i32, ctypes.POINTER(V334BandStruct),
        p_u8, p_i32, p_u8,
        p_u64, p_u16, p_u8, p_u8, p_u16, c_u16,
        p_u8, p_i32, p_u8,
        p_i32, p_i32, p_i32, p_i32,
        p_i32, p_u16, p_u64,
    ]
    lib.v334_eval_int8_c.restype = None

    lib.v334_bench_greedy_c.argtypes = [
        c_i32, p_u16, p_u8,
        c_i32, c_i32,
        c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32,
        c_i32, ctypes.POINTER(V334BandStruct),
        p_u8, p_i32, p_u8,
        p_u64, p_u16, p_u8, p_u8, p_u16, c_u16,
        p_u8, p_i32, p_u8,
        p_i32, p_i32, p_i32, p_i32,
        p_u16,
    ]
    lib.v334_bench_greedy_c.restype = c_u64

    lib.v334_generate_batch_c.argtypes = [
        c_i32, p_u16, p_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32,
        c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32,
        c_i32, ctypes.POINTER(V334BandStruct),
        p_u8, p_i32, p_u8,
        p_u64, p_u16, p_u8, p_u8, p_u16, c_u16,
        p_u8, p_i32, p_u8,
        p_i32, p_i32, p_i32, p_i32,
        p_u16, p_i16, p_u16,
        c_u64, p_u16,
    ]
    lib.v334_generate_batch_c.restype = c_u64
    return lib


# -------------------------------------------------------------------------
# 1. Clause Pool Builders (L<=2 with Scoped XOR + Signed Ternary-POPCNT)
# -------------------------------------------------------------------------

def safe_b5_pool_v334(C: int, lm: int = 2, xor_ctx: int = 0) -> list[tuple[int, int, int, int]]:
    """Balanced L<=2 pool; when xor_ctx=1 dedicates ~18-20pct to VSA-XOR words 23..31."""
    if C == 0:
        return []
    assert C >= 64 and C % 64 == 0, f"C_and must be 0 or multiple of 64 (got {C})"
    nb = C // 64
    if not xor_ctx:
        if C >= 512:
            return b5_pool(C, lm)
        if nb == 1:
            return [(64, 0, 12, lm)]
        if nb == 2:
            return [(64, 0, 4, lm), (64, 0, 12, lm)]
        if nb == 3:
            return [(64, 0, 4, lm), (64, 0, 8, lm), (64, 0, 12, lm)]
        if nb == 4:
            return [(64, 0, 4, lm), (64, 0, 8, lm), (64, 0, 12, lm), (64, 19, 23, lm)]
        if nb == 5:
            return [(64, 0, 4, lm), (64, 0, 8, lm), (64, 0, 12, lm), (64, 12, 19, lm), (64, 19, 23, lm)]
        c_t1 = 128
        c_t12 = 64 if nb == 6 else 128
        return [(c_t1, 0, 4, lm), (c_t12, 0, 8, lm), (64, 0, 12, lm), (64, 12, 19, lm), (64, 19, 23, lm)]

    # xor_ctx == 1: preserve raw slices + add dedicated VSA-XOR slices [23..27) and [25..31)
    if nb == 1:
        return [(32, 0, 12, lm), (32, 23, 31, lm)]
    if nb == 2:
        return [(32, 0, 4, lm), (32, 0, 12, lm), (32, 12, 23, lm), (32, 23, 31, lm)]
    if nb == 3:
        return [(64, 0, 4, lm), (64, 0, 12, lm), (32, 12, 23, lm), (32, 23, 31, lm)]
    if nb == 4:
        return [(64, 0, 4, lm), (64, 0, 8, lm), (32, 0, 12, lm), (32, 19, 23, lm), (64, 23, 31, lm)]
    if nb == 5:
        return [
            (64, 0, 4, lm), (64, 0, 8, lm), (64, 0, 12, lm),
            (32, 12, 19, lm), (32, 19, 23, lm), (64, 23, 31, lm),
        ]
    c_t1 = max(64, int(round(nb * 0.22)) * 64)
    c_t12 = max(64, int(round(nb * 0.22)) * 64)
    c_loc = max(64, int(round(nb * 0.16)) * 64)
    c_st = max(64, int(round(nb * 0.10)) * 64)
    c_xbi = max(32, int(round(nb * 0.09)) * 64)
    c_xst = max(32, int(round(nb * 0.09)) * 64)
    c_mem = C - (c_t1 + c_t12 + c_loc + c_st + c_xbi + c_xst)
    if c_mem < 64:
        diff = 64 - c_mem
        c_t1 = max(64, c_t1 - diff)
        c_mem = C - (c_t1 + c_t12 + c_loc + c_st + c_xbi + c_xst)
    out = [
        (c_t1, 0, 4, lm),
        (c_t12, 0, 8, lm),
        (c_loc, 0, 12, lm),
        (c_st, 12, 19, lm),
        (c_mem, 19, 23, lm),
        (c_xbi, 23, 27, lm),
        (c_xst, 25, 31, lm),
    ]
    return [t for t in out if t[0] > 0]


def safe_b5_nested_multi_v334(cuts_c: list[int], lm: int = 2, xor_ctx: int = 0) -> list[tuple[int, int, int, int]]:
    prev = 0
    spec: list[tuple[int, int, int, int]] = []
    for c in sorted(set(x for x in cuts_c if x > 0)):
        assert c > prev and (c - prev) % 64 == 0, f"Invalid nested C_and cutoff {c} after {prev}"
        spec.extend(safe_b5_pool_v334(c - prev, lm, xor_ctx=xor_ctx))
        prev = c
    return spec


# Balanced 32-entry slot templates over dense bipolar words:
# 0=c1, 1=c2, 2=c3, 3=c4, 4=sf, 5=sm, 6=ss, 7=ce, 8=cf,
# 9=c1^rot1(c2), 10=c1^rot13(sf), 11=c1^rot29(sm), 12=c1^rot43(ss)
_POP_SLOTS_NW1_NOXOR: tuple[tuple[int, int], ...] = (
    (0, 8), (1, 6), (2, 3), (3, 2), (4, 4), (5, 3), (6, 2), (7, 2), (8, 2),
)
_POP_SLOTS_NW1_XOR: tuple[tuple[int, int], ...] = (
    (0, 6), (1, 4), (2, 2), (3, 1), (4, 3), (5, 3), (6, 2), (7, 2), (8, 1),
    (9, 3), (10, 2), (11, 2), (12, 1),
)
_POP_SLOTS_NW2_NOXOR: tuple[tuple[tuple[int, int], int], ...] = (
    ((0, 1), 8), ((0, 4), 5), ((0, 5), 4), ((1, 2), 4), ((0, 2), 2),
    ((4, 5), 2), ((5, 6), 2), ((0, 6), 2), ((0, 7), 2), ((7, 8), 1),
)
_POP_SLOTS_NW2_XOR: tuple[tuple[tuple[int, int], int], ...] = (
    ((0, 1), 6), ((0, 4), 4), ((0, 5), 3), ((1, 2), 3), ((0, 2), 2),
    ((4, 5), 2), ((5, 6), 2), ((0, 7), 2),
    ((9, 2), 2), ((9, 4), 2), ((10, 5), 2), ((11, 6), 2),
)


def pop_slot_pool(C_pop: int, pop_nw: int = 1, xor_ctx: int = 0) -> np.ndarray:
    """Assign balanced bipolar semantic word slots to C_pop clauses."""
    assert pop_nw in (1, 2), f"pop_nw must be 1 or 2 (got {pop_nw})"
    if C_pop <= 0:
        return np.zeros((0, pop_nw), dtype=np.uint8)
    slots: list[tuple[int, ...]] = []
    if pop_nw == 1:
        tmpl = _POP_SLOTS_NW1_XOR if xor_ctx else _POP_SLOTS_NW1_NOXOR
        cycle = [s for s, wt in tmpl for _ in range(wt)]
        for i in range(C_pop):
            slots.append((cycle[i % len(cycle)],))
    else:
        tmpl2 = _POP_SLOTS_NW2_XOR if xor_ctx else _POP_SLOTS_NW2_NOXOR
        cycle2 = [pair for pair, wt in tmpl2 for _ in range(wt)]
        for i in range(C_pop):
            slots.append(cycle2[i % len(cycle2)])
    return np.ascontiguousarray(np.array(slots, dtype=np.uint8).reshape(C_pop, pop_nw))


def pop_slot_nested_multi(cuts_pop: list[int], pop_nw: int = 1, xor_ctx: int = 0) -> np.ndarray:
    """Build nested prefix slot array so every shared prefix cutoff has the full balanced slot mix."""
    prev = 0
    parts: list[np.ndarray] = []
    for c in sorted(set(x for x in cuts_pop if x > 0)):
        assert c > prev, f"Invalid nested C_pop cutoff {c} after {prev}"
        parts.append(pop_slot_pool(c - prev, pop_nw=pop_nw, xor_ctx=xor_ctx))
        prev = c
    if not parts:
        return np.zeros((0, pop_nw), dtype=np.uint8)
    return np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.uint8)


# -------------------------------------------------------------------------
# 2. Band & Model Holder (`Band334`, `V334Model`)
# -------------------------------------------------------------------------

class Band334:
    def __init__(
        self, lib, n_nodes: int, b_init_q6: np.ndarray,
        C_and: int = 0, C_pop: int = 0,
        pop_nw: int = 1, pop_mode: int = 1, pop_z_q2: int = 8, pop_t_inc: int = 16,
        pool: list[tuple[int, int, int, int]] | None = None,
        pop_slot: np.ndarray | None = None,
        xor_ctx: int = 0,
        share_from: int = -1, share_ta_cred: int = 1,
        w_rsh: int = 4, step_w: int = 24, step_b: int = 32,
        ta_skip: int = 4,
        k_mem: int = 5, k_fgt: int = 3, k_ib: int = 4, k_t2: int = 6,
        k_reinf: int = 3, boot_k: int = 2, k_ib_cl: int | None = None,
        l1_shr: int = 12, seed: int = 3301, eval_only: bool = False,
    ):
        self.n_nodes = int(n_nodes)
        self.C_and = int(C_and)
        self.C_pop = int(C_pop)
        self.C = self.C_and + self.C_pop
        assert self.C > 0, "Band334 requires C_and + C_pop > 0"
        self.pop_nw = int(pop_nw) if self.C_pop > 0 else 1
        self.pop_mode = int(pop_mode) if self.C_pop > 0 else 0
        self.pop_z_q2 = int(pop_z_q2)
        self.pop_t_inc = int(pop_t_inc)
        self.share_from = int(share_from)
        self.eval_only = bool(eval_only)

        if k_ib_cl is None:
            k_ib_cl = max(16, self.C_and // 64) if (self.share_from < 0 and self.C_and > 0) else 0

        # L<=2 sparse Tsetlin arrays
        if self.share_from < 0 and self.C_and > 0:
            self.lit0 = np.empty(self.C_and, dtype=np.uint16)
            self.lit1 = np.empty(self.C_and, dtype=np.uint16)
            if not self.eval_only:
                if pool is None:
                    pool = safe_b5_pool_v334(self.C_and, 2, xor_ctx=xor_ctx)
                self.w_lo, self.w_hi, self.l_max = _expand_pool_spec(pool)
                assert len(self.w_lo) == self.C_and
                assert int(self.l_max.max()) <= 2
                max_w = NW_CTX if xor_ctx else NW_BASE
                assert int(self.w_hi.max()) <= max_w, f"Pool w_hi {int(self.w_hi.max())} > {max_w} for xor_ctx={xor_ctx}"
                self.bp = np.empty((self.C_and, 5, NW_CTX), dtype=np.uint64)
                self.inc = np.empty((self.C_and, NW_CTX), dtype=np.uint64)
                self.n_inc = np.empty(self.C_and, dtype=np.uint8)
                lib.v334_init_ta6_c(
                    self.C_and, 30, 3, seed,
                    _ptr(self.w_lo, ctypes.c_uint8), _ptr(self.w_hi, ctypes.c_uint8),
                    _ptr(self.bp, ctypes.c_uint64), _ptr(self.inc, ctypes.c_uint64),
                    _ptr(self.n_inc, ctypes.c_uint8), _ptr(self.lit0, ctypes.c_uint16),
                    _ptr(self.lit1, ctypes.c_uint16),
                )
            else:
                self.w_lo = self.w_hi = self.l_max = self.bp = self.inc = self.n_inc = None
        else:
            self.w_lo = self.w_hi = self.l_max = self.bp = self.inc = self.n_inc = self.lit0 = self.lit1 = None

        # Signed Ternary-POPCNT arrays
        if self.share_from < 0 and self.C_pop > 0:
            self.pop_pos = np.zeros((self.C_pop, self.pop_nw), dtype=np.uint64)
            self.pop_neg = np.zeros((self.C_pop, self.pop_nw), dtype=np.uint64)
            if pop_slot is not None:
                self.pop_slot = np.ascontiguousarray(pop_slot, dtype=np.uint8).reshape(self.C_pop, self.pop_nw)
            else:
                self.pop_slot = pop_slot_pool(self.C_pop, pop_nw=self.pop_nw, xor_ctx=xor_ctx)
            self.pop_mthr = np.full(self.C_pop, 255, dtype=np.uint8)
            if not self.eval_only:
                self.pop_ta = np.zeros((self.C_pop, self.pop_nw * 64), dtype=np.int8)
                self.pop_k = np.zeros(self.C_pop, dtype=np.uint8)
                self.pop_tbias = np.zeros(self.C_pop, dtype=np.int8)
                self.pop_hits = np.zeros(self.C_pop, dtype=np.uint16)
                lib.v334_init_pop_c(
                    self.C_pop, self.pop_nw,
                    _ptr(self.pop_ta, ctypes.c_int8),
                    _ptr(self.pop_pos, ctypes.c_uint64),
                    _ptr(self.pop_neg, ctypes.c_uint64),
                    _ptr(self.pop_k, ctypes.c_uint8),
                    _ptr(self.pop_mthr, ctypes.c_uint8),
                    _ptr(self.pop_tbias, ctypes.c_int8),
                    _ptr(self.pop_hits, ctypes.c_uint16),
                )
            else:
                self.pop_ta = self.pop_k = self.pop_tbias = self.pop_hits = None
        else:
            self.pop_pos = self.pop_neg = self.pop_slot = self.pop_mthr = None
            self.pop_ta = self.pop_k = self.pop_tbias = self.pop_hits = None

        self.W_q6 = None if self.eval_only else np.zeros((self.n_nodes, self.C), dtype=np.int16)
        self.W_8 = np.zeros((self.n_nodes, self.C), dtype=np.int8)
        self.b_q6 = None if self.eval_only else np.ascontiguousarray(b_init_q6.astype(np.int32).copy())
        self.b8 = np.ascontiguousarray((b_init_q6.astype(np.int32) >> 6))
        self.node_hits = None if self.eval_only else np.zeros(self.n_nodes, dtype=np.uint32)
        self.stats = np.zeros(12, dtype=np.uint64)

        self.s = V334BandStruct(
            n_nodes=self.n_nodes, C_and=self.C_and, C_pop=self.C_pop,
            pop_nw=self.pop_nw, pop_mode=self.pop_mode, pop_z_q2=self.pop_z_q2, pop_t_inc=self.pop_t_inc,
            share_from=self.share_from, share_ta_cred=int(share_ta_cred),
            w_rsh=w_rsh, step_w=step_w, step_b=step_b,
            freeze_ta=1 if self.eval_only else 0, ta_skip=ta_skip,
            k_mem=k_mem, k_fgt=k_fgt, k_ib=k_ib, k_t2=k_t2,
            k_reinf=k_reinf, boot_k=boot_k, k_ib_cl=k_ib_cl, l1_shr=l1_shr,
            w_lo=_ptr(self.w_lo, ctypes.c_uint8), w_hi=_ptr(self.w_hi, ctypes.c_uint8),
            l_max=_ptr(self.l_max, ctypes.c_uint8),
            bp=_ptr(self.bp, ctypes.c_uint64), inc=_ptr(self.inc, ctypes.c_uint64),
            n_inc=_ptr(self.n_inc, ctypes.c_uint8),
            lit0=_ptr(self.lit0, ctypes.c_uint16), lit1=_ptr(self.lit1, ctypes.c_uint16),
            pop_pos=_ptr(self.pop_pos, ctypes.c_uint64), pop_neg=_ptr(self.pop_neg, ctypes.c_uint64),
            pop_slot=_ptr(self.pop_slot, ctypes.c_uint8), pop_mthr=_ptr(self.pop_mthr, ctypes.c_uint8),
            pop_ta=_ptr(self.pop_ta, ctypes.c_int8), pop_k=_ptr(self.pop_k, ctypes.c_uint8),
            pop_tbias=_ptr(self.pop_tbias, ctypes.c_int8), pop_hits=_ptr(self.pop_hits, ctypes.c_uint16),
            W_q6=_ptr(self.W_q6, ctypes.c_int16), b_q6=_ptr(self.b_q6, ctypes.c_int32),
            node_hits=_ptr(self.node_hits, ctypes.c_uint32),
            W_8=_ptr(self.W_8, ctypes.c_int8), b8=_ptr(self.b8, ctypes.c_int32),
            stats=_ptr(self.stats, ctypes.c_uint64),
        )

    def sync_eval(self):
        if self.W_q6 is not None:
            self.W_8[:] = q6_to_i8(self.W_q6)
        if self.b_q6 is not None:
            self.b8[:] = (self.b_q6 >> 6).astype(np.int32)

    def footprint_bytes(self) -> int:
        tot = self.n_nodes * self.C + self.n_nodes * 2
        if self.share_from < 0:
            tot += self.C_and * 4
            if self.C_pop > 0:
                tot += self.C_pop * (self.pop_nw * 16 + self.pop_nw + 1)
        return int(tot)


class V334Model:
    def __init__(
        self, lib, tree: dict, cuts: tuple[int, ...], band_cfgs: list[dict],
        xor_ctx: int = 1, head_mask: int = 15, seed: int = 3301, eval_only: bool = False,
    ):
        self.lib = lib
        self.tree = tree
        self.cuts = tuple(cuts)
        self.xor_ctx = int(xor_ctx)
        self.head_mask = int(head_mask)
        self.bs = split_tree_tiers(tree, self.cuts)
        self.n_bands = self.bs["n_bands"]
        assert len(band_cfgs) == self.n_bands
        self.holders = [
            Band334(
                lib, self.bs["n_nodes_b"][i], self.bs["b_init_b"][i],
                xor_ctx=self.xor_ctx, seed=seed + i * 1009, eval_only=eval_only, **band_cfgs[i]
            )
            for i in range(self.n_bands)
        ]
        # Ensure shared bands inherit pop_nw / pop_mode from their source band
        for h in self.holders:
            if h.share_from >= 0:
                src = self.holders[h.share_from]
                h.pop_nw = src.pop_nw
                h.pop_mode = src.pop_mode if h.C_pop > 0 else 0
                h.s.pop_nw = h.pop_nw
                h.s.pop_mode = h.pop_mode

        self.base_sw = [h.s.step_w for h in self.holders]
        self.base_sb = [h.s.step_b for h in self.holders]
        MD = tree["MD"]
        self.w_copy_q6 = np.zeros(3 * MD, dtype=np.int32)
        self.w_head_q6 = np.zeros(N_HEADS * MD, dtype=np.int32)
        if head_mask < 0:
            self.w_copy_q6[:MD] = 32 * 64
            self.w_copy_q6[MD : 2 * MD] = 64 * 64
            self.w_copy_q6[2 * MD :] = 16 * 64
        else:
            self.w_head_q6[0 * MD : 1 * MD] = 24 * 64
            self.w_head_q6[1 * MD : 2 * MD] = 48 * 64
            self.w_head_q6[2 * MD : 3 * MD] = 12 * 64
            self.w_head_q6[3 * MD : 4 * MD] = 12 * 64
            self.w_head_q6[4 * MD : 5 * MD] = 24 * 64
        self.wh8 = np.ascontiguousarray((self.w_head_q6 >> 6).astype(np.int32))
        self.wc8 = np.ascontiguousarray((self.w_copy_q6 >> 6).astype(np.int32))
        if eval_only:
            self.w_head_q6 = None
            self.w_copy_q6 = None
        self.arr_t = V334BandStruct * self.n_bands

    def footprint_bytes(self, tok_c64_nbytes: int = 8192 * 8) -> int:
        MD = self.tree["MD"]
        nn = self.tree["n_nodes"]
        fixed = nn * 4 + tok_c64_nbytes + (3 if self.head_mask < 0 else N_HEADS) * MD * 2
        if self.head_mask >= 0 and (self.head_mask & 8):
            fixed += nn
        return int(sum(h.footprint_bytes() for h in self.holders) + fixed)

    def sync_eval(self):
        for h in self.holders:
            h.sync_eval()
        if self.w_head_q6 is not None:
            self.wh8[:] = (self.w_head_q6 >> 6).astype(np.int32)
        if self.w_copy_q6 is not None:
            self.wc8[:] = (self.w_copy_q6 >> 6).astype(np.int32)

    def _c_bands(self):
        cb = self.arr_t()
        for bi, h in enumerate(self.holders):
            cb[bi] = h.s
        return cb

    def train_epoch(
        self, ids: np.ndarray, rst: np.ndarray, aux: dict, sig_lut: np.ndarray,
        ep: int = 0, ta_freeze_ep: int = 1, sw_decay: bool = True,
        step_copy: int = 48, attn_win: int = 1024, h2_win: int = 128,
        h3_win: int = 2048, h3_content_only: int = 0, h3_scale: int = 64, h3_smooth_q8: int = 256,
        n_threads: int = 1, sync_chunk: int = 32768, ta_warm_toks: int = 0, merge_mode: int = 2,
        seed: int = 3301,
    ):
        for bi, h in enumerate(self.holders):
            h.s.freeze_ta = 1 if (ep >= ta_freeze_ep) else 0
            if sw_decay and ep > 0:
                sh = min(ep, 2)
                h.s.step_w = max(6, self.base_sw[bi] >> sh) if self.base_sw[bi] > 0 else 0
                h.s.step_b = max(4, self.base_sb[bi] >> sh) if self.base_sb[bi] > 0 else 0
            else:
                h.s.step_w = self.base_sw[bi]
                h.s.step_b = self.base_sb[bi]
        sc = max(4, step_copy >> min(ep, 2)) if (sw_decay and ep > 0 and step_copy > 0) else step_copy
        cb = self._c_bands()
        self.lib.v334_train_epoch_omp_c(
            len(ids), _ptr(ids, ctypes.c_uint16), _ptr(rst, ctypes.c_uint8),
            self.tree["MD"], self.tree["n_nodes"],
            attn_win, h2_win, self.head_mask, sc,
            h3_win, h3_content_only, h3_scale, h3_smooth_q8,
            self.xor_ctx,
            int(n_threads), int(sync_chunk), int(ta_warm_toks if ep == 0 else 0), int(merge_mode),
            self.n_bands, cb,
            _ptr(self.bs["node_band"], ctypes.c_uint8), _ptr(self.bs["node_bidx"], ctypes.c_int32),
            _ptr(self.bs["node_p1_q8"], ctypes.c_uint8),
            _ptr(aux["tok_c64"], ctypes.c_uint64), _ptr(aux["tok_bloom"], ctypes.c_uint16),
            _ptr(aux["is_content"], ctypes.c_uint8), _ptr(aux["tok_tier"], ctypes.c_uint8),
            _ptr(aux["parity_toks"], ctypes.c_uint16), int(aux["nl_id"]),
            _ptr(self.tree["path_len"], ctypes.c_uint8), _ptr(self.tree["path_nodes"], ctypes.c_int32),
            _ptr(self.tree["path_bits"], ctypes.c_uint8),
            _ptr(sig_lut, ctypes.c_uint16), _ptr(self.w_head_q6, ctypes.c_int32),
            _ptr(self.w_copy_q6, ctypes.c_int32), int(seed),
        )
        for bi, h in enumerate(self.holders):
            h.s.freeze_ta = cb[bi].freeze_ta

    def eval_stream(
        self, e_ids: np.ndarray, e_rst: np.ndarray, e_bytes: int, aux: dict,
        attn_win: int = 1024, h2_win: int = 128,
        h3_win: int = 2048, h3_content_only: int = 0, h3_scale: int = 64, h3_smooth_q8: int = 256,
        bench_standalone: bool = True,
    ) -> dict[str, Any]:
        self.sync_eval()
        cb = self._c_bands()
        MD = self.tree["MD"]
        lo = np.empty((len(e_ids), MD), dtype=np.int32)
        pr = np.empty(len(e_ids), dtype=np.uint16)
        ns = np.zeros(14, dtype=np.uint64)
        self.lib.v334_eval_int8_c(
            len(e_ids), _ptr(e_ids, ctypes.c_uint16), _ptr(e_rst, ctypes.c_uint8),
            MD, self.tree["n_nodes"], attn_win, h2_win, self.head_mask,
            h3_win, h3_content_only, h3_scale, h3_smooth_q8,
            self.xor_ctx, self.n_bands, cb,
            _ptr(self.bs["node_band"], ctypes.c_uint8), _ptr(self.bs["node_bidx"], ctypes.c_int32),
            _ptr(self.bs["node_p1_q8"], ctypes.c_uint8),
            _ptr(aux["tok_c64"], ctypes.c_uint64), _ptr(aux["tok_bloom"], ctypes.c_uint16),
            _ptr(aux["is_content"], ctypes.c_uint8), _ptr(aux["tok_tier"], ctypes.c_uint8),
            _ptr(aux["parity_toks"], ctypes.c_uint16), int(aux["nl_id"]),
            _ptr(self.tree["path_len"], ctypes.c_uint8), _ptr(self.tree["path_nodes"], ctypes.c_int32),
            _ptr(self.tree["path_bits"], ctypes.c_uint8),
            _ptr(self.tree["child_l"], ctypes.c_int32), _ptr(self.tree["child_r"], ctypes.c_int32),
            _ptr(self.wh8, ctypes.c_int32), _ptr(self.wc8, ctypes.c_int32),
            _ptr(lo, ctypes.c_int32), _ptr(pr, ctypes.c_uint16), _ptr(ns, ctypes.c_uint64),
        )
        ev = eval_btree_bpb(lo, e_ids, e_rst, e_bytes, self.tree)
        vi = ev["valid_idx"]
        nt = max(1, len(vi))
        ev["t1"] = 100.0 * float((pr[vi] == e_ids[vi]).mean())
        ev["us_ctx"] = float(ns[3]) / (1000.0 * nt)
        ev["us_cl"] = float(ns[4]) / (1000.0 * nt)
        ev["us_wk"] = float(ns[5]) / (1000.0 * nt)
        ev["us_ps"] = float(ns[6]) / (1000.0 * nt)
        ev["us_tot"] = float(ns[2]) / (1000.0 * nt)
        ev["fs_and"] = [float(ns[8 + bi]) / nt for bi in range(self.n_bands)]
        ev["fs_pop"] = [float(ns[11 + bi]) / nt for bi in range(self.n_bands)]
        ev["fs"] = [ev["fs_and"][bi] + ev["fs_pop"][bi] for bi in range(self.n_bands)]
        ev["lo"] = lo
        ev["pr"] = pr
        if bench_standalone:
            pr2 = np.empty(len(e_ids), dtype=np.uint16)
            el = self.lib.v334_bench_greedy_c(
                len(e_ids), _ptr(e_ids, ctypes.c_uint16), _ptr(e_rst, ctypes.c_uint8),
                MD, self.tree["n_nodes"], attn_win, h2_win, self.head_mask,
                h3_win, h3_content_only, h3_scale, h3_smooth_q8,
                self.xor_ctx, self.n_bands, cb,
                _ptr(self.bs["node_band"], ctypes.c_uint8), _ptr(self.bs["node_bidx"], ctypes.c_int32),
                _ptr(self.bs["node_p1_q8"], ctypes.c_uint8),
                _ptr(aux["tok_c64"], ctypes.c_uint64), _ptr(aux["tok_bloom"], ctypes.c_uint16),
                _ptr(aux["is_content"], ctypes.c_uint8), _ptr(aux["tok_tier"], ctypes.c_uint8),
                _ptr(aux["parity_toks"], ctypes.c_uint16), int(aux["nl_id"]),
                _ptr(self.tree["path_len"], ctypes.c_uint8), _ptr(self.tree["path_nodes"], ctypes.c_int32),
                _ptr(self.tree["path_bits"], ctypes.c_uint8),
                _ptr(self.tree["child_l"], ctypes.c_int32), _ptr(self.tree["child_r"], ctypes.c_int32),
                _ptr(self.wh8, ctypes.c_int32), _ptr(self.wc8, ctypes.c_int32),
                _ptr(pr2, ctypes.c_uint16),
            )
            assert np.array_equal(pr, pr2), "v33.4 standalone bench pred mismatch!"
            ev["us_sa"] = float(el) / (1000.0 * nt)
        else:
            ev["us_sa"] = ev["us_tot"]
        return ev

    def generate_batch(
        self, prompts: list[np.ndarray], aux: dict, sig_lut: np.ndarray,
        log_sig_lut: np.ndarray, exp_lut_q16: np.ndarray,
        gen_len: int = 80, top_k: int = 1, beam_w: int = 16, no_repeat_ngram: int = 0,
        attn_win: int = 1024, h2_win: int = 128,
        h3_win: int = 2048, h3_content_only: int = 0, h3_scale: int = 64, h3_smooth_q8: int = 256,
        seed: int = 3100, gen_head_mask: int = -1,
    ) -> tuple[np.ndarray, float]:
        self.sync_eval()
        cb = self._c_bands()
        hm = self.head_mask if gen_head_mask < 0 else int(gen_head_mask)
        offs = [0]
        flat = []
        for p in prompts:
            arr = np.asarray(p, dtype=np.uint16).ravel()
            flat.append(arr)
            offs.append(offs[-1] + len(arr))
        p_ids = np.ascontiguousarray(np.concatenate(flat), dtype=np.uint16)
        p_off = np.ascontiguousarray(offs, dtype=np.int32)
        out = np.empty((len(prompts), gen_len), dtype=np.uint16)
        el = self.lib.v334_generate_batch_c(
            len(prompts), _ptr(p_ids, ctypes.c_uint16), _ptr(p_off, ctypes.c_int32),
            int(gen_len), int(top_k), int(beam_w), int(no_repeat_ngram),
            self.tree["MD"], self.tree["n_nodes"],
            int(attn_win), int(h2_win), hm,
            int(h3_win), int(h3_content_only), int(h3_scale), int(h3_smooth_q8),
            self.xor_ctx, self.n_bands, cb,
            _ptr(self.bs["node_band"], ctypes.c_uint8), _ptr(self.bs["node_bidx"], ctypes.c_int32),
            _ptr(self.bs["node_p1_q8"], ctypes.c_uint8),
            _ptr(aux["tok_c64"], ctypes.c_uint64), _ptr(aux["tok_bloom"], ctypes.c_uint16),
            _ptr(aux["is_content"], ctypes.c_uint8), _ptr(aux["tok_tier"], ctypes.c_uint8),
            _ptr(aux["parity_toks"], ctypes.c_uint16), int(aux["nl_id"]),
            _ptr(self.tree["path_len"], ctypes.c_uint8), _ptr(self.tree["path_nodes"], ctypes.c_int32),
            _ptr(self.tree["path_bits"], ctypes.c_uint8),
            _ptr(self.tree["child_l"], ctypes.c_int32), _ptr(self.tree["child_r"], ctypes.c_int32),
            _ptr(self.wh8, ctypes.c_int32), _ptr(self.wc8, ctypes.c_int32),
            _ptr(sig_lut, ctypes.c_uint16), _ptr(log_sig_lut, ctypes.c_int16),
            _ptr(exp_lut_q16, ctypes.c_uint16),
            int(seed), _ptr(out, ctypes.c_uint16),
        )
        us_tok = float(el) / (1000.0 * max(1, len(prompts) * gen_len))
        return out, us_tok

    def to_payload(self) -> dict[str, np.ndarray]:
        self.sync_eval()
        payload: dict[str, np.ndarray] = {
            "cuts": np.array(self.cuts, dtype=np.int32),
            "xor_ctx": np.array(self.xor_ctx, dtype=np.int32),
            "head_mask": np.array(self.head_mask, dtype=np.int32),
            "wh8": self.wh8.copy(),
            "wc8": self.wc8.copy(),
            "node_p1_q8": self.bs["node_p1_q8"].copy(),
            "band_Cand": np.array([h.C_and for h in self.holders], dtype=np.int32),
            "band_Cpop": np.array([h.C_pop for h in self.holders], dtype=np.int32),
            "band_pop_nw": np.array([h.pop_nw for h in self.holders], dtype=np.int32),
            "band_pop_mode": np.array([h.pop_mode for h in self.holders], dtype=np.int32),
            "band_share": np.array([h.share_from for h in self.holders], dtype=np.int32),
            "band_wr": np.array([h.s.w_rsh for h in self.holders], dtype=np.int32),
        }
        for bi, h in enumerate(self.holders):
            payload[f"W8_{bi}"] = h.W_8.copy()
            payload[f"b8_{bi}"] = h.b8.copy()
            if h.share_from < 0:
                if h.C_and > 0:
                    payload[f"lit0_{bi}"] = h.lit0.copy()
                    payload[f"lit1_{bi}"] = h.lit1.copy()
                if h.C_pop > 0:
                    payload[f"pop_pos_{bi}"] = h.pop_pos.copy()
                    payload[f"pop_neg_{bi}"] = h.pop_neg.copy()
                    payload[f"pop_slot_{bi}"] = h.pop_slot.copy()
                    payload[f"pop_mthr_{bi}"] = h.pop_mthr.copy()
        return payload

    @classmethod
    def from_payload(cls, lib, tree: dict, d: dict[str, np.ndarray]) -> "V334Model":
        cuts = tuple(int(x) for x in d["cuts"].tolist())
        xor_ctx = int(d["xor_ctx"])
        hm = int(d["head_mask"])
        bCa = d["band_Cand"].tolist()
        bCp = d["band_Cpop"].tolist()
        bNw = d["band_pop_nw"].tolist()
        bPm = d["band_pop_mode"].tolist()
        bSh = d["band_share"].tolist()
        bWr = d["band_wr"].tolist()
        cfgs = [
            dict(
                C_and=int(ca), C_pop=int(cp), pop_nw=int(nw), pop_mode=int(pm),
                share_from=int(sh), w_rsh=int(wr),
            )
            for ca, cp, nw, pm, sh, wr in zip(bCa, bCp, bNw, bPm, bSh, bWr)
        ]
        m = cls(lib, tree, cuts, cfgs, xor_ctx=xor_ctx, head_mask=hm, eval_only=True)
        m.wh8[:] = d["wh8"]
        m.wc8[:] = d["wc8"]
        m.w_head_q6 = None
        m.w_copy_q6 = None
        m.bs["node_p1_q8"][:] = d["node_p1_q8"]
        for bi, h in enumerate(m.holders):
            h.W_8[:] = d[f"W8_{bi}"]
            h.b8[:] = d[f"b8_{bi}"]
            if h.share_from < 0:
                if h.C_and > 0:
                    h.lit0[:] = d[f"lit0_{bi}"]
                    h.lit1[:] = d[f"lit1_{bi}"]
                if h.C_pop > 0:
                    h.pop_pos[:] = d[f"pop_pos_{bi}"]
                    h.pop_neg[:] = d[f"pop_neg_{bi}"]
                    h.pop_slot[:] = d[f"pop_slot_{bi}"]
                    h.pop_mthr[:] = d[f"pop_mthr_{bi}"]
        return m

    def gate_summary(self) -> str:
        if self.head_mask < 0:
            return f"legacy={self.wc8[:6].tolist()}"
        MD = self.tree["MD"]
        wh = self.wh8.reshape(N_HEADS, MD)
        nm = ["H0u", "H0b", "H1", "H2", "H3"]
        return " ".join(f"{nm[h]}={wh[h, :12].mean():.0f}/{wh[h, 12:].mean():.0f}" for h in range(N_HEADS))

    def clause_summary(self) -> str:
        parts = []
        for bi, h in enumerate(self.holders):
            if h.share_from >= 0:
                continue
            nt = max(1, int(h.stats[0]))
            segs = []
            if h.C_and > 0:
                fa = float(h.stats[1]) / nt
                avgl = float(h.stats[2]) / max(1, h.C_and)
                emp = int(h.stats[3])
                segs.append(f"and={fa:.1f}/{h.C_and}(L={avgl:.2f},e={emp})")
            if h.C_pop > 0:
                fp = float(h.stats[4]) / nt
                avgk = float(h.stats[5]) / max(1, h.C_pop)
                pemp = int(h.stats[6])
                segs.append(f"pop={fp:.1f}/{h.C_pop}(K={avgk:.1f},e={pemp})")
            parts.append(f"b{bi}:{'+'.join(segs)}")
        return " ".join(parts)


# -------------------------------------------------------------------------
# 3. Synthetic Self-Test (`--mode verify`)
# -------------------------------------------------------------------------

def run_verify() -> None:
    from tsetlin_lm_v33_3 import V333Model, load_v333_kernel

    lib333 = load_v333_kernel()
    lib334 = load_v334_kernel()

    rng = np.random.default_rng(3340)
    V = 64
    vocab = [chr(32 + (i % 90)) for i in range(V)]
    vocab[0] = "\n"
    # Synthetic Markov corpus with clear bigram/trigram patterns
    tr_ids = np.empty(6000, dtype=np.uint16)
    va_ids = np.empty(600, dtype=np.uint16)
    tr_ids[0] = 1
    for i in range(1, len(tr_ids)):
        prev = int(tr_ids[i - 1])
        tr_ids[i] = (prev + 1) % V if (i % 3 != 0) else int(rng.integers(0, V))
    va_ids[0] = 1
    for i in range(1, len(va_ids)):
        prev = int(va_ids[i - 1])
        va_ids[i] = (prev + 1) % V if (i % 3 != 0) else int(rng.integers(0, V))
    tr_rst = np.zeros(len(tr_ids), dtype=np.uint8)
    va_rst = np.zeros(len(va_ids), dtype=np.uint8)

    counts = np.bincount(tr_ids, minlength=V).astype(np.int64) + 1
    emb = rng.standard_normal((V, 32)).astype(np.float32)
    tree = build_binary_tree(emb, counts, "sem_freq", max_depth=12)
    tok_bloom, is_content, tok_tier, _, parity_toks, nl_id = build_tok_aux_tables(V, counts, vocab)
    c64_u64, _, _ = build_ecoc_codes(emb, counts, 64, "simhash", seed=3311)
    aux = {
        "tok_c64": np.ascontiguousarray(c64_u64[:, 0], dtype=np.uint64),
        "tok_bloom": tok_bloom, "is_content": is_content,
        "tok_tier": tok_tier, "parity_toks": parity_toks, "nl_id": int(nl_id),
    }
    sig = build_sigmoid_lut_q16()
    lsig = build_log_sig_lut_q9()
    elut = build_exp_lut_q16()

    # 1. Bit-exactness with v33.3 when xor_ctx=0, C_pop=0
    cuts = (3,)
    cfgs3 = [
        dict(C=256, pool=safe_b5_nested_multi_v334([128, 256], xor_ctx=0), w_rsh=2, step_w=32),
        dict(C=128, share_from=0, share_ta_cred=1, w_rsh=2, step_w=32),
    ]
    cfgs4 = [
        dict(C_and=256, C_pop=0, pool=safe_b5_nested_multi_v334([128, 256], xor_ctx=0), w_rsh=2, step_w=32),
        dict(C_and=128, C_pop=0, share_from=0, share_ta_cred=1, w_rsh=2, step_w=32),
    ]
    m3 = V333Model(lib333, tree, cuts, cfgs3, head_mask=15, seed=123)
    m4 = V334Model(lib334, tree, cuts, cfgs4, xor_ctx=0, head_mask=15, seed=123)
    m3.train_epoch(tr_ids, tr_rst, aux, sig, ep=0, ta_freeze_ep=1, n_threads=1, seed=777)
    m4.train_epoch(tr_ids, tr_rst, aux, sig, ep=0, ta_freeze_ep=1, n_threads=1, seed=777)
    ev3 = m3.eval_stream(va_ids, va_rst, len(va_ids), aux, bench_standalone=True)
    ev4 = m4.eval_stream(va_ids, va_rst, len(va_ids), aux, bench_standalone=True)
    assert np.array_equal(ev3["lo"], ev4["lo"]), "v33.4 (xor=0, C_pop=0) logits differ from v33.3!"
    assert np.array_equal(ev3["pr"], ev4["pr"]), "v33.4 (xor=0, C_pop=0) preds differ from v33.3!"
    print(f"[PASS 1/4] Bit-exact parity with v33.3 (xor=0, C_pop=0): BPB={ev4['bpb_nat64']:.4f}")

    # 2. Signed Ternary-POPCNT + XOR hybrid (pop_nw=2, pop_mode=1 & 2) + pos&neg==0 + payload roundtrip
    for pm in (1, 2):
        cfgs_h = [
            dict(
                C_and=128, C_pop=128, pop_nw=2, pop_mode=pm,
                pool=safe_b5_nested_multi_v334([64, 128], xor_ctx=1),
                pop_slot=pop_slot_nested_multi([64, 128], pop_nw=2, xor_ctx=1),
                w_rsh=1, step_w=32,
            ),
            dict(C_and=64, C_pop=64, pop_nw=2, pop_mode=pm, share_from=0, share_ta_cred=1, w_rsh=1, step_w=32),
        ]
        mh = V334Model(lib334, tree, cuts, cfgs_h, xor_ctx=1, head_mask=15, seed=321)
        ev0 = mh.eval_stream(va_ids, va_rst, len(va_ids), aux, bench_standalone=False)
        mh.train_epoch(tr_ids, tr_rst, aux, sig, ep=0, ta_freeze_ep=1, n_threads=2, sync_chunk=512, ta_warm_toks=2000, seed=555)
        ev1 = mh.eval_stream(va_ids, va_rst, len(va_ids), aux, bench_standalone=True)
        # Disjoint ternary mask invariant
        assert int((mh.holders[0].pop_pos & mh.holders[0].pop_neg).any()) == 0, "pos & neg overlap!"
        assert ev1["bpb_nat64"] < ev0["bpb_nat64"] - 0.5, f"POPCNT hybrid failed to learn: {ev0['bpb_nat64']} -> {ev1['bpb_nat64']}"
        # Reload round-trip
        mh2 = V334Model.from_payload(lib334, tree, mh.to_payload())
        ev2 = mh2.eval_stream(va_ids, va_rst, len(va_ids), aux, bench_standalone=True)
        assert np.array_equal(ev1["lo"], ev2["lo"]), f"Reload mismatch in pop_mode={pm}!"
        out_g, _ = mh2.generate_batch([va_ids[:16]], aux, sig, lsig, elut, gen_len=16, top_k=4, no_repeat_ngram=4)
        assert out_g.shape == (1, 16)
        print(
            f"[PASS {pm+1}/4] Hybrid xor=1 pop_nw=2 pop_mode={pm}: "
            f"BPB {ev0['bpb_nat64']:.3f} -> {ev1['bpb_nat64']:.3f} | {mh.clause_summary()}"
        )

    # 3. Pure Signed Ternary-POPCNT (C_and=0) + OpenMP T=2 determinism
    cfgs_p = [
        dict(C_and=0, C_pop=128, pop_nw=1, pop_mode=1, pop_slot=pop_slot_nested_multi([64, 128], pop_nw=1, xor_ctx=1), w_rsh=1, step_w=32),
        dict(C_and=0, C_pop=64, pop_nw=1, pop_mode=1, share_from=0, share_ta_cred=1, w_rsh=1, step_w=32),
    ]
    mp1 = V334Model(lib334, tree, cuts, cfgs_p, xor_ctx=1, head_mask=15, seed=99)
    mp2 = V334Model(lib334, tree, cuts, cfgs_p, xor_ctx=1, head_mask=15, seed=99)
    mp1.train_epoch(tr_ids, tr_rst, aux, sig, ep=0, ta_freeze_ep=1, n_threads=2, sync_chunk=512, ta_warm_toks=2000, seed=888)
    mp2.train_epoch(tr_ids, tr_rst, aux, sig, ep=0, ta_freeze_ep=1, n_threads=2, sync_chunk=512, ta_warm_toks=2000, seed=888)
    ep1 = mp1.eval_stream(va_ids, va_rst, len(va_ids), aux, bench_standalone=True)
    ep2 = mp2.eval_stream(va_ids, va_rst, len(va_ids), aux, bench_standalone=True)
    assert np.array_equal(ep1["lo"], ep2["lo"]), "Pure POPCNT T=2 non-deterministic!"
    print(f"[PASS 4/4] Pure POPCNT (C_and=0) T=2 deterministic: BPB={ep1['bpb_nat64']:.3f} | {mp1.clause_summary()}")


def main() -> None:
    ap = argparse.ArgumentParser(description="v33.4 Pure-Bitwise Superposition Tsetlin LM")
    ap.add_argument("--mode", choices=["verify"], default="verify")
    args = ap.parse_args()
    if args.mode == "verify":
        run_verify()


if __name__ == "__main__":
    main()
