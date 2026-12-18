#!/usr/bin/env python3
"""
tsetlin_lm_v33_3.py

Pure-Integer, Zero-FP, Zero-Backprop, Zero-Hash OpenMP Sparse 3-Tier 4-Head BS-CTM (`v33.3`).

Adds two capabilities on top of `v33.2` (keeping `n_threads=1` bit-exact with `v33.2`):
  1. Pure-integer streaming rollout audit (`greedy`, `top4` beam-16, `ancestral`, `*_nr4`)
     with exact `v30` structural metrics (`ParenBal`, `QuoteBal`, `TopicRet`, `4g-Loop`,
     `ZeroLoop`, `SentEnd`) and int8 `.npz` checkpoint save/load.
  2. Deterministic, race-free OpenMP wave-synchronous training with adaptive hit-scaled
     row-wise merging (verified for `T=1` bit-exactness, `T>1` determinism, and merge-mode
     stability up to `T=16`), plus 16 MB presets (`C2 = 1536–1920`).

The FineWeb-Edu 50m -> 250m (16 MB) scaling gate runner lives in
`v28_scaling/v33_3_fineweb_gate.py` and reuses all helpers from this module.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from tsetlin_lm_v33_binary import (
    SIG_TAU,
    build_binary_tree,
    build_sigmoid_lut_q16,
    eval_btree_bpb,
    prepare_wt2,
    q6_to_i8,
)
from tsetlin_lm_v33_1_stacked import _expand_pool_spec
from tsetlin_lm_v33_2 import b5_pool, head_mask_label, split_tree_tiers

ROOT = Path(__file__).resolve().parent
C_SRC = ROOT / "tsetlin_v33_3_kernel.c"
SO_PATH = Path("/tmp/libtsetlin_v33_3.so")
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


class V333BandStruct(ctypes.Structure):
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


def compile_openmp_shared(src: Path, out: Path, extra_flags: tuple[str, ...] = ()) -> None:
    """Compile a C99 shared library with OpenMP on Linux/macOS, falling back to 1-thread if absent."""
    import platform
    import shutil
    import sys

    out.parent.mkdir(parents=True, exist_ok=True)
    is_mac = sys.platform == "darwin"
    mach = platform.machine().lower()
    if is_mac and mach in ("arm64", "aarch64"):
        arch_opts = [["-mcpu=native"], ["-march=native"], []]
    else:
        arch_opts = [["-march=native"], []]
    warn = ["-Wall", "-Wextra", "-Wno-unknown-pragmas"] if is_mac else ["-Wall", "-Wextra", "-Werror"]
    tail = ["-shared", "-fPIC", *extra_flags, "-o", str(out), str(src)]

    # Build ordered (cmd, has_omp) list
    cmds: list[tuple[list[str], bool]] = []
    if is_mac:
        omp_prefixes: list[Path] = [Path("/opt/homebrew/opt/libomp"), Path("/usr/local/opt/libomp")]
        brew = shutil.which("brew")
        if brew:
            pr = subprocess.run([brew, "--prefix", "libomp"], capture_output=True, text=True)
            if pr.returncode == 0 and pr.stdout.strip():
                p = Path(pr.stdout.strip())
                if p not in omp_prefixes:
                    omp_prefixes.insert(0, p)
        for pfx in omp_prefixes:
            if (pfx / "include" / "omp.h").exists() and (pfx / "lib").exists():
                for a in arch_opts:
                    cmds.append(([
                        "cc", "-O3", *a, "-Xpreprocessor", "-fopenmp",
                        f"-I{pfx}/include", f"-L{pfx}/lib", f"-Wl,-rpath,{pfx}/lib", "-lomp",
                        *warn, *tail,
                    ], True))
                break
        for gcc_name in ("gcc-15", "gcc-14", "gcc-13"):
            if shutil.which(gcc_name):
                for a in arch_opts:
                    cmds.append(([gcc_name, "-O3", *a, "-fopenmp", *warn, *tail], True))
                break
        for a in arch_opts:
            cmds.append((["cc", "-O3", *a, *warn, *tail], False))
    else:
        for cc in ("gcc", "cc"):
            if shutil.which(cc):
                for a in arch_opts:
                    cmds.append(([cc, "-O3", *a, "-fopenmp", *warn, *tail], True))
                for a in arch_opts:
                    cmds.append(([cc, "-O3", *a, "-Wall", "-Wextra", "-Wno-unknown-pragmas", *tail], False))
                break

    last_err = ""
    for cmd, has_omp in cmds:
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            if not has_omp and is_mac:
                print(
                    f"[build] Compiled {src.name} without OpenMP (1-thread; run 'brew install libomp' "
                    f"and remove {out} for multi-core).",
                    flush=True,
                )
            return
        last_err = res.stderr or res.stdout
    raise RuntimeError(f"Failed to compile {src} -> {out}:\n{last_err}")


def load_v333_kernel(so_path: Path | None = None) -> ctypes.CDLL:
    sp = SO_PATH if so_path is None else Path(so_path)
    if (not sp.exists()) or (C_SRC.exists() and C_SRC.stat().st_mtime > sp.stat().st_mtime):
        compile_openmp_shared(C_SRC, sp)
    lib = ctypes.CDLL(str(sp))
    lib.v333_omp_max_threads_c.argtypes = []
    lib.v333_omp_max_threads_c.restype = c_i32

    lib.v333_init_ta6_c.argtypes = [
        c_i32, c_i32, c_i32, c_u64, p_u8, p_u8,
        p_u64, p_u64, p_u8, p_u16, p_u16,
    ]
    lib.v333_init_ta6_c.restype = None

    lib.v333_train_epoch_omp_c.argtypes = [
        c_i32, p_u16, p_u8,
        c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32, ctypes.POINTER(V333BandStruct),
        p_u8, p_i32, p_u8,
        p_u64, p_u16, p_u8, p_u8, p_u16, c_u16,
        p_u8, p_i32, p_u8,
        p_u16, p_i32, p_i32, c_u64,
    ]
    lib.v333_train_epoch_omp_c.restype = None

    lib.v333_eval_int8_c.argtypes = [
        c_i32, p_u16, p_u8,
        c_i32, c_i32,
        c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32,
        c_i32, ctypes.POINTER(V333BandStruct),
        p_u8, p_i32, p_u8,
        p_u64, p_u16, p_u8, p_u8, p_u16, c_u16,
        p_u8, p_i32, p_u8,
        p_i32, p_i32, p_i32, p_i32,
        p_i32, p_u16, p_u64,
    ]
    lib.v333_eval_int8_c.restype = None

    lib.v333_bench_greedy_c.argtypes = [
        c_i32, p_u16, p_u8,
        c_i32, c_i32,
        c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32, ctypes.POINTER(V333BandStruct),
        p_u8, p_i32, p_u8,
        p_u64, p_u16, p_u8, p_u8, p_u16, c_u16,
        p_u8, p_i32, p_u8,
        p_i32, p_i32, p_i32, p_i32,
        p_u16,
    ]
    lib.v333_bench_greedy_c.restype = c_u64

    lib.v333_generate_batch_c.argtypes = [
        c_i32, p_u16, p_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32,
        c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_i32, ctypes.POINTER(V333BandStruct),
        p_u8, p_i32, p_u8,
        p_u64, p_u16, p_u8, p_u8, p_u16, c_u16,
        p_u8, p_i32, p_u8,
        p_i32, p_i32, p_i32, p_i32,
        p_u16, p_i16, p_u16,
        c_u64, p_u16,
    ]
    lib.v333_generate_batch_c.restype = c_u64
    return lib


# -------------------------------------------------------------------------
# 1. Pure-Integer Generation LUTs & Multi-Prefix Pool Helpers
# -------------------------------------------------------------------------

def build_log_sig_lut_q9() -> np.ndarray:
    """Q9 table of ln(sigmoid((i - 512) / SIG_TAU)) <= 0 for i = 0..1024."""
    xs = (np.arange(1025, dtype=np.float64) - 512.0) / float(SIG_TAU)
    # Numerically stable -log(1 + exp(-x))
    ls = -np.logaddexp(0.0, -xs)
    return np.ascontiguousarray(np.clip(np.rint(ls * 512.0), -32000, 0).astype(np.int16))


def build_exp_lut_q16() -> np.ndarray:
    """Q16 table of exp(-i / 128) for i = 0..1024 (covers 8 nats)."""
    xs = np.arange(1025, dtype=np.float64) / 128.0
    ev = np.exp(-xs) * 65535.0
    return np.ascontiguousarray(np.clip(np.rint(ev), 1, 65535).astype(np.uint16))


def b5_pool_nested_multi(cuts_c: list[int], lm: int = 2) -> list[tuple]:
    """Build pool where every cumulative cutoff in ascending `cuts_c` is a balanced B5 pool."""
    prev = 0
    spec: list[tuple] = []
    for c in cuts_c:
        assert c > prev and (c - prev) % 64 == 0, f"Invalid nested cutoff {c} after {prev}"
        spec.extend(b5_pool(c - prev, lm))
        prev = c
    return spec


def get_band_preset_v333(name: str):
    """Return (cuts, band_cfgs) tuple. Includes ~5 MB WT2 and ~16 MB FineWeb-Edu presets."""
    # ~5 MB (v33.2) presets
    if name == "2t_4k_512":
        return (8,), [dict(C=4096, w_rsh=4, step_w=24), dict(C=512, w_rsh=2, step_w=48)]
    if name == "3t_6ks_3k_512":
        return (4, 8), [
            dict(C=6144, pool=b5_pool_nested_multi([3072, 6144]), w_rsh=4, step_w=20),
            dict(C=3072, share_from=0, share_ta_cred=1, w_rsh=4, step_w=28),
            dict(C=512, w_rsh=2, step_w=48),
        ]
    if name == "3t_8ks_4k_512":
        return (4, 8), [
            dict(C=8192, pool=b5_pool_nested_multi([4096, 8192]), w_rsh=5, step_w=20),
            dict(C=4096, share_from=0, share_ta_cred=1, w_rsh=4, step_w=24),
            dict(C=512, w_rsh=2, step_w=48),
        ]

    # ~16 MB (v33.3 FineWeb-Edu) presets — all <= 16.00 MB static int8 footprint
    if name == "2t_4k_1920":
        return (8,), [
            dict(C=4096, w_rsh=4, step_w=24),
            dict(C=1920, w_rsh=3, step_w=28),
        ]
    if name == "2t_4k_1920s":
        return (8,), [
            dict(C=4096, pool=b5_pool_nested_multi([1920, 4096]), w_rsh=4, step_w=24),
            dict(C=1920, share_from=0, share_ta_cred=0, w_rsh=3, step_w=28),
        ]
    if name == "2t_4k_1920s_wr4":
        return (8,), [
            dict(C=4096, pool=b5_pool_nested_multi([1920, 4096]), w_rsh=4, step_w=24),
            dict(C=1920, share_from=0, share_ta_cred=0, w_rsh=4, step_w=32),
        ]
    if name == "3t_6ks_3k_1920s":
        return (4, 8), [
            dict(C=6144, pool=b5_pool_nested_multi([1920, 3072, 6144]), w_rsh=4, step_w=20),
            dict(C=3072, share_from=0, share_ta_cred=1, w_rsh=4, step_w=28),
            dict(C=1920, share_from=0, share_ta_cred=0, w_rsh=3, step_w=28),
        ]
    if name == "3t_6ks_3k_1920":
        return (4, 8), [
            dict(C=6144, pool=b5_pool_nested_multi([3072, 6144]), w_rsh=4, step_w=20),
            dict(C=3072, share_from=0, share_ta_cred=1, w_rsh=4, step_w=28),
            dict(C=1920, w_rsh=3, step_w=28),
        ]
    if name == "3t_8ks_4k_1792s":
        return (4, 8), [
            dict(C=8192, pool=b5_pool_nested_multi([1792, 4096, 8192]), w_rsh=5, step_w=20),
            dict(C=4096, share_from=0, share_ta_cred=1, w_rsh=4, step_w=24),
            dict(C=1792, share_from=0, share_ta_cred=0, w_rsh=3, step_w=28),
        ]
    if name == "3t_8ks_4k_1792":
        return (4, 8), [
            dict(C=8192, pool=b5_pool_nested_multi([4096, 8192]), w_rsh=5, step_w=20),
            dict(C=4096, share_from=0, share_ta_cred=1, w_rsh=4, step_w=24),
            dict(C=1792, w_rsh=3, step_w=28),
        ]
    if name == "3t_8ks_4k_1536s":
        return (4, 8), [
            dict(C=8192, pool=b5_pool_nested_multi([1536, 4096, 8192]), w_rsh=5, step_w=20),
            dict(C=4096, share_from=0, share_ta_cred=1, w_rsh=4, step_w=24),
            dict(C=1536, share_from=0, share_ta_cred=0, w_rsh=3, step_w=32),
        ]
    if name == "3t_8ks_4k_1920s":
        return (4, 8), [
            dict(C=8192, pool=b5_pool_nested_multi([1920, 4096, 8192]), w_rsh=5, step_w=20),
            dict(C=4096, share_from=0, share_ta_cred=1, w_rsh=4, step_w=24),
            dict(C=1920, share_from=0, share_ta_cred=0, w_rsh=3, step_w=28),
        ]
    raise ValueError(f"Unknown v33.3 preset: {name}")


# -------------------------------------------------------------------------
# 2. Band & Model Holder (Train + Eval + Checkpoint Save/Load + Generate)
# -------------------------------------------------------------------------

class Band333:
    def __init__(
        self, lib, n_nodes: int, b_init_q6: np.ndarray,
        C: int, pool: list[tuple] | None = None,
        share_from: int = -1, share_ta_cred: int = 1,
        w_rsh: int = 4, step_w: int = 24, step_b: int = 32,
        ta_skip: int = 4,
        k_mem: int = 5, k_fgt: int = 3, k_ib: int = 4, k_t2: int = 6,
        k_reinf: int = 3, boot_k: int = 2, k_ib_cl: int | None = None,
        l1_shr: int = 12, seed: int = 3301, eval_only: bool = False,
    ):
        self.n_nodes = int(n_nodes)
        self.C = int(C)
        self.share_from = int(share_from)
        self.eval_only = bool(eval_only)
        if k_ib_cl is None:
            k_ib_cl = max(16, self.C // 64) if self.share_from < 0 else 0

        if self.share_from < 0:
            self.lit0 = np.empty(self.C, dtype=np.uint16)
            self.lit1 = np.empty(self.C, dtype=np.uint16)
            if not self.eval_only:
                if pool is None:
                    pool = b5_pool(self.C, 2)
                self.w_lo, self.w_hi, self.l_max = _expand_pool_spec(pool)
                assert len(self.w_lo) == self.C
                assert int(self.l_max.max()) <= 2
                self.bp = np.empty((self.C, 5, NW_CTX), dtype=np.uint64)
                self.inc = np.empty((self.C, NW_CTX), dtype=np.uint64)
                self.n_inc = np.empty(self.C, dtype=np.uint8)
                lib.v333_init_ta6_c(
                    self.C, 30, 3, seed,
                    _ptr(self.w_lo, ctypes.c_uint8), _ptr(self.w_hi, ctypes.c_uint8),
                    _ptr(self.bp, ctypes.c_uint64), _ptr(self.inc, ctypes.c_uint64),
                    _ptr(self.n_inc, ctypes.c_uint8), _ptr(self.lit0, ctypes.c_uint16),
                    _ptr(self.lit1, ctypes.c_uint16),
                )
            else:
                self.w_lo = self.w_hi = self.l_max = self.bp = self.inc = self.n_inc = None
        else:
            self.w_lo = self.w_hi = self.l_max = self.bp = self.inc = self.n_inc = self.lit0 = self.lit1 = None

        self.W_q6 = None if self.eval_only else np.zeros((self.n_nodes, self.C), dtype=np.int16)
        self.W_8 = np.zeros((self.n_nodes, self.C), dtype=np.int8)
        self.b_q6 = None if self.eval_only else np.ascontiguousarray(b_init_q6.astype(np.int32).copy())
        self.b8 = np.ascontiguousarray((b_init_q6.astype(np.int32) >> 6))
        self.node_hits = None if self.eval_only else np.zeros(self.n_nodes, dtype=np.uint32)
        self.stats = np.zeros(8, dtype=np.uint64)

        self.s = V333BandStruct(
            n_nodes=self.n_nodes, C=self.C,
            share_from=self.share_from, share_ta_cred=int(share_ta_cred),
            w_rsh=w_rsh, step_w=step_w, step_b=step_b, freeze_ta=1 if self.eval_only else 0, ta_skip=ta_skip,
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
        if self.W_q6 is not None:
            self.W_8[:] = q6_to_i8(self.W_q6)
        if self.b_q6 is not None:
            self.b8[:] = (self.b_q6 >> 6).astype(np.int32)

    def footprint_bytes(self) -> int:
        tot = self.n_nodes * self.C + self.n_nodes * 2
        if self.share_from < 0:
            tot += self.C * 4
        return tot


class V333Model:
    def __init__(
        self, lib, tree: dict, cuts: tuple[int, ...], band_cfgs: list[dict],
        head_mask: int = 15, seed: int = 3301, eval_only: bool = False,
    ):
        self.lib = lib
        self.tree = tree
        self.cuts = tuple(cuts)
        self.head_mask = int(head_mask)
        self.bs = split_tree_tiers(tree, self.cuts)
        self.n_bands = self.bs["n_bands"]
        assert len(band_cfgs) == self.n_bands
        self.holders = [
            Band333(lib, self.bs["n_nodes_b"][i], self.bs["b_init_b"][i],
                    seed=seed + i * 1009, eval_only=eval_only, **band_cfgs[i])
            for i in range(self.n_bands)
        ]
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
        self.arr_t = V333BandStruct * self.n_bands

    def footprint_bytes(self, tok_c64_nbytes: int = 8192 * 8) -> int:
        MD = self.tree["MD"]
        nn = self.tree["n_nodes"]
        fixed = nn * 4 + tok_c64_nbytes + (3 if self.head_mask < 0 else N_HEADS) * MD * 2
        if self.head_mask >= 0 and (self.head_mask & 8):
            fixed += nn
        return sum(h.footprint_bytes() for h in self.holders) + fixed

    def footprint_mb(self, tok_c64_nbytes: int = 8192 * 8) -> float:
        return self.footprint_bytes(tok_c64_nbytes) / (1024.0 * 1024.0)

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
        self.lib.v333_train_epoch_omp_c(
            len(ids), _ptr(ids, ctypes.c_uint16), _ptr(rst, ctypes.c_uint8),
            self.tree["MD"], self.tree["n_nodes"],
            attn_win, h2_win, self.head_mask, sc,
            h3_win, h3_content_only, h3_scale, h3_smooth_q8,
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
        # Keep freeze_ta state mirrored back on Python struct copies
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
        ns = np.zeros(12, dtype=np.uint64)
        self.lib.v333_eval_int8_c(
            len(e_ids), _ptr(e_ids, ctypes.c_uint16), _ptr(e_rst, ctypes.c_uint8),
            MD, self.tree["n_nodes"], attn_win, h2_win, self.head_mask,
            h3_win, h3_content_only, h3_scale, h3_smooth_q8,
            0, self.n_bands, cb,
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
        ev["fs"] = [float(ns[8 + bi]) / nt for bi in range(self.n_bands)]
        ev["lo"] = lo
        ev["pr"] = pr
        if bench_standalone:
            pr2 = np.empty(len(e_ids), dtype=np.uint16)
            el = self.lib.v333_bench_greedy_c(
                len(e_ids), _ptr(e_ids, ctypes.c_uint16), _ptr(e_rst, ctypes.c_uint8),
                MD, self.tree["n_nodes"], attn_win, h2_win, self.head_mask,
                h3_win, h3_content_only, h3_scale, h3_smooth_q8,
                self.n_bands, cb,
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
            assert np.array_equal(pr, pr2), "Standalone bench pred mismatch!"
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
        seed: int = 3100,
    ) -> tuple[np.ndarray, float]:
        self.sync_eval()
        cb = self._c_bands()
        offs = [0]
        flat = []
        for p in prompts:
            arr = np.asarray(p, dtype=np.uint16).ravel()
            flat.append(arr)
            offs.append(offs[-1] + len(arr))
        p_ids = np.ascontiguousarray(np.concatenate(flat), dtype=np.uint16)
        p_off = np.ascontiguousarray(offs, dtype=np.int32)
        out = np.empty((len(prompts), gen_len), dtype=np.uint16)
        el = self.lib.v333_generate_batch_c(
            len(prompts), _ptr(p_ids, ctypes.c_uint16), _ptr(p_off, ctypes.c_int32),
            int(gen_len), int(top_k), int(beam_w), int(no_repeat_ngram),
            self.tree["MD"], self.tree["n_nodes"],
            int(attn_win), int(h2_win), int(self.head_mask),
            int(h3_win), int(h3_content_only), int(h3_scale), int(h3_smooth_q8),
            self.n_bands, cb,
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

    def save_int8_ckpt(self, path: Path, meta: dict[str, Any]):
        self.sync_eval()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "meta_json": np.array(json.dumps(meta)),
            "cuts": np.array(self.cuts, dtype=np.int32),
            "head_mask": np.array(self.head_mask, dtype=np.int32),
            "wh8": self.wh8.copy(),
            "wc8": self.wc8.copy(),
            "node_p1_q8": self.bs["node_p1_q8"].copy(),
            "band_C": np.array([h.C for h in self.holders], dtype=np.int32),
            "band_share": np.array([h.share_from for h in self.holders], dtype=np.int32),
            "band_wr": np.array([h.s.w_rsh for h in self.holders], dtype=np.int32),
        }
        for bi, h in enumerate(self.holders):
            payload[f"W8_{bi}"] = h.W_8.copy()
            payload[f"b8_{bi}"] = h.b8.copy()
            if h.share_from < 0:
                payload[f"lit0_{bi}"] = h.lit0.copy()
                payload[f"lit1_{bi}"] = h.lit1.copy()
        np.savez(path, **payload)

    @classmethod
    def load_int8_ckpt(cls, lib, path: Path, tree: dict) -> tuple["V333Model", dict[str, Any]]:
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta_json"]))
        cuts = tuple(int(x) for x in z["cuts"].tolist())
        head_mask = int(z["head_mask"])
        bC = z["band_C"].tolist()
        bS = z["band_share"].tolist()
        bW = z["band_wr"].tolist()
        cfgs = [dict(C=int(c), share_from=int(s), w_rsh=int(w)) for c, s, w in zip(bC, bS, bW)]
        m = cls(lib, tree, cuts, cfgs, head_mask=head_mask, eval_only=True)
        m.wh8[:] = z["wh8"]
        m.wc8[:] = z["wc8"]
        m.w_head_q6 = None
        m.w_copy_q6 = None
        m.bs["node_p1_q8"][:] = z["node_p1_q8"]
        for bi, h in enumerate(m.holders):
            h.W_8[:] = z[f"W8_{bi}"]
            h.b8[:] = z[f"b8_{bi}"]
            if h.share_from < 0:
                h.lit0[:] = z[f"lit0_{bi}"]
                h.lit1[:] = z[f"lit1_{bi}"]
        return m, meta

    def gate_summary(self) -> str:
        if self.head_mask < 0:
            return f"legacy={self.wc8[:6].tolist()}"
        MD = self.tree["MD"]
        wh = self.wh8.reshape(N_HEADS, MD)
        nm = ["H0u", "H0b", "H1", "H2", "H3"]
        return " ".join(f"{nm[h]}={wh[h, :12].mean():.0f}/{wh[h, 12:].mean():.0f}" for h in range(N_HEADS))


# -------------------------------------------------------------------------
# 3. Rollout Audit Helpers (Exact `v30` Metric Definitions)
# -------------------------------------------------------------------------

def extract_heldout_prompts(
    val_ids: np.ndarray, vocab: list[str], n_prompts: int = 15, prompt_len: int = 40, start_lo: int = 0
) -> list[np.ndarray]:
    N = len(val_ids)
    lo = min(start_lo, max(0, N - n_prompts * (prompt_len + 100)))
    span = max(1, (N - prompt_len - 10) - lo)
    prompts: list[np.ndarray] = []
    for i in range(n_prompts):
        target = lo + int((i * span) // max(1, n_prompts))
        best = target
        for off in range(0, min(200, N - target - prompt_len - 2)):
            tok_s = vocab[int(val_ids[target + off])]
            if tok_s.endswith("\n") or tok_s.endswith(".") or tok_s.endswith("?"):
                best = target + off + 1
                break
        prompts.append(np.ascontiguousarray(val_ids[best : best + prompt_len], dtype=np.uint16))
    return prompts


def score_rollout_metrics(
    prompt_ids: np.ndarray, gen_ids: list[int], vocab: list[str],
    cls_tok: np.ndarray | None, is_glue: np.ndarray,
) -> dict[str, Any]:
    gen_txt = "".join(vocab[t] for t in gen_ids)
    depth = 0
    paren_ok = True
    has_paren = False
    for ch in gen_txt:
        if ch == "(":
            depth += 1; has_paren = True
        elif ch == ")":
            depth -= 1; has_paren = True
            if depth < 0:
                paren_ok = False
    if depth != 0:
        paren_ok = False
    n_quotes = gen_txt.count('"')
    quote_ok = (n_quotes % 2 == 0)
    p_content = {int(t) for t in prompt_ids if int(is_glue[t]) == 0 and len(vocab[int(t)].strip()) >= 3}
    g_content = {int(t) for t in gen_ids if int(is_glue[t]) == 0 and len(vocab[int(t)].strip()) >= 3}
    topic_tok_hit = 1 if (p_content and len(p_content & g_content) >= 1) else 0
    if cls_tok is not None:
        p_cls = {int(cls_tok[t]) for t in p_content}
        g_cls = {int(cls_tok[t]) for t in g_content}
        topic_cls_hit = 1 if (len(p_cls & g_cls) >= min(2, len(p_cls)) and len(p_cls) > 0) else 0
    else:
        topic_cls_hit = 0
    n4 = max(0, len(gen_ids) - 3)
    seen4: set[tuple[int, int, int, int]] = set()
    rep4 = 0
    for i in range(n4):
        g4 = (gen_ids[i], gen_ids[i + 1], gen_ids[i + 2], gen_ids[i + 3])
        if g4 in seen4:
            rep4 += 1
        else:
            seen4.add(g4)
    loop_rate = (rep4 / n4) if n4 > 0 else 0.0
    sent_end = 1 if any(c in gen_txt for c in ".?!") else 0
    return {
        "paren_bal": int(paren_ok),
        "has_paren": int(has_paren),
        "quote_bal": int(quote_ok),
        "has_quote": int(n_quotes > 0),
        "topic_ret_tok": int(topic_tok_hit),
        "topic_ret_cls": int(topic_cls_hit),
        "loop_4g_rate": float(loop_rate),
        "zero_4g_loop": int(rep4 == 0),
        "sent_end": int(sent_end),
    }


def run_rollout_audit_on_model(
    m: V333Model, prompts: list[np.ndarray], vocab: list[str], aux: dict,
    cls_tok: np.ndarray | None, is_glue: np.ndarray,
    sig_lut: np.ndarray, log_sig_lut: np.ndarray, exp_lut_q16: np.ndarray,
    label: str, gen_len: int = 80,
    attn_win: int = 2048, h2_win: int = 128, h3_win: int = 2048, h3_scale: int = 64,
    modes: list[tuple[str, int, int, int]] | None = None,
    out_txt: Path | None = None, print_samples: int = 3,
) -> dict[str, Any]:
    """Run pure-integer rollout audit. `modes` items: (name, top_k, beam_w, no_repeat_ngram)."""
    if modes is None:
        modes = [
            ("greedy", 1, 16, 0),
            ("top4", 4, 16, 0),
            ("ancestral", 0, 16, 0),
            ("greedy_nr4", 1, 16, 4),
            ("top4_nr4", 4, 16, 4),
        ]
    n_prompts = len(prompts)
    print(f"\n=== [Rollout Audit] {label} | W={attn_win}/{h2_win} H3=w{h3_win}/sc{h3_scale} | {n_prompts}x{gen_len} toks ===", flush=True)
    lines = [f"=== [Rollout Audit] {label} | W={attn_win}/{h2_win} H3=w{h3_win}/sc{h3_scale} | {n_prompts}x{gen_len} toks ==="]
    summary: dict[str, Any] = {"label": label, "modes": {}}

    for mname, tk, bw, nr in modes:
        out_ids, us_tok = m.generate_batch(
            prompts, aux, sig_lut, log_sig_lut, exp_lut_q16,
            gen_len=gen_len, top_k=tk, beam_w=bw, no_repeat_ngram=nr,
            attn_win=attn_win, h2_win=h2_win, h3_win=h3_win, h3_scale=h3_scale, seed=3100,
        )
        agg = {k: 0.0 for k in ["paren_bal", "quote_bal", "topic_ret_tok", "topic_ret_cls", "loop_4g_rate", "zero_4g_loop", "sent_end"]}
        n_hp = n_hq = n_hp_ok = n_hq_ok = 0
        recs = []
        lines.append(f"\n--- MODE: {mname.upper()} (top_k={tk}, beam_w={bw}, nr={nr}, {us_tok:.1f} us/tok, pure-int 0-FP) ---")
        for pi, p_ids in enumerate(prompts):
            g_ids = [int(x) for x in out_ids[pi].tolist()]
            mt = score_rollout_metrics(p_ids, g_ids, vocab, cls_tok, is_glue)
            for k in agg:
                agg[k] += mt[k]
            if mt["has_paren"]:
                n_hp += 1; n_hp_ok += mt["paren_bal"]
            if mt["has_quote"]:
                n_hq += 1; n_hq_ok += mt["quote_bal"]
            p_txt = "".join(vocab[int(t)] for t in p_ids).replace("\n", "\\n")
            g_txt = "".join(vocab[int(t)] for t in g_ids).replace("\n", "\\n")
            recs.append((pi + 1, p_txt, g_txt, mt))
            lines.append(f"[{pi+1:02d}] PROMPT: {p_txt}")
            lines.append(f"     GEN   : {g_txt}")
            lines.append(
                f"     STATS : ParenBal={mt['paren_bal']} QuoteBal={mt['quote_bal']} "
                f"TopicRet={mt['topic_ret_tok']}/{mt['topic_ret_cls']} "
                f"4g-Loop={mt['loop_4g_rate']*100:.1f}% SentEnd={mt['sent_end']}"
            )
        ms = {k: round(v / max(1, n_prompts) * 100.0, 2) for k, v in agg.items()}
        ms["us_per_tok"] = round(us_tok, 1)
        ms["paren_active"] = f"{n_hp_ok}/{n_hp}"
        ms["quote_active"] = f"{n_hq_ok}/{n_hq}"
        summary["modes"][mname] = ms
        s_line = (
            f"  [{mname.upper():10s}] ParenBal={ms['paren_bal']:5.1f}% ({n_hp_ok}/{n_hp}) | "
            f"QuoteBal={ms['quote_bal']:5.1f}% ({n_hq_ok}/{n_hq}) | "
            f"TopicRet(tok/cls)={ms['topic_ret_tok']:5.1f}%/{ms['topic_ret_cls']:5.1f}% | "
            f"4g-Loop={ms['loop_4g_rate']:5.1f}% (ZeroLoop={ms['zero_4g_loop']:5.1f}%) | "
            f"SentEnd={ms['sent_end']:5.1f}% | {us_tok:6.1f} us/tok"
        )
        print(s_line, flush=True)
        lines.insert(1, s_line)
        for idx, pt, gt, _ in recs[:print_samples]:
            print(f"    P{idx:02d}: {pt[:110]}")
            print(f"      -> {gt[:180]}", flush=True)

    if out_txt is not None:
        out_txt.parent.mkdir(parents=True, exist_ok=True)
        with open(out_txt, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n\n")
    return summary


# -------------------------------------------------------------------------
# 4. CLI Modes: verify_omp, rollout_wt2, bench_16mb
# -------------------------------------------------------------------------

def cmd_verify_omp(lib, train_toks: int = 400_000):
    from tsetlin_lm_v33_2 import load_v332_kernel, get_band_preset, run_v332_cfg

    sig = build_sigmoid_lut_q16()
    d = prepare_wt2(train_toks)
    sf = build_binary_tree(d["emb"], d["counts"], "sem_freq", max_depth=22)
    print(f"=== [v33.3] OpenMP Verification & Merge-Mode Sweep (max_threads={lib.v333_omp_max_threads_c()}) ===", flush=True)

    # [1/3] Bit-exact T=1 parity vs v33.2 on first 100k tokens (2 epochs)
    lib2 = load_v332_kernel()
    d_small = dict(d, tr_ids=d["tr_ids"][:100_000], tr_rst=d["tr_rst"][:100_000])
    c2, b2 = get_band_preset("3t_8ks_4k_512")
    ev2, _, _ = run_v332_cfg(lib2, sig, d_small, sf, "v33.2 ref 3t_8ks_4k_512 (100k)", c2, b2,
                             epochs=2, head_mask=15, attn_win=1024, h2_win=128, h3_win=2048, h3_scale=64, bench_standalone=False)
    c3, b3 = get_band_preset_v333("3t_8ks_4k_512")
    m3 = V333Model(lib, sf, c3, b3, head_mask=15, seed=3301)
    for ep in range(2):
        m3.train_epoch(d_small["tr_ids"], d_small["tr_rst"], d_small, sig, ep=ep, n_threads=1, seed=3301 + ep * 313)
    ev3 = m3.eval_stream(d_small["va_ids"], d_small["va_rst"], d_small["va_bytes"], d_small, bench_standalone=True)
    ldiff = int(np.max(np.abs(ev2["lo"] - ev3["lo"])))
    pdiff = int(np.sum(ev2["pr"] != ev3["pr"]))
    print(f"  [1/3] T=1 vs v33.2 bit-exact parity: logit_max_abs_diff={ldiff}, pred_diffs={pdiff} [{'PASS' if ldiff==0 and pdiff==0 else 'FAIL'}]", flush=True)
    assert ldiff == 0 and pdiff == 0

    # Also verify generate_batch greedy matches eval greedy on first 10 prompts (token 0)
    lsig = build_log_sig_lut_q9()
    elut = build_exp_lut_q16()
    pr_sub = [d_small["va_ids"][:k] for k in (10, 50, 200, 1000)]
    g1, _ = m3.generate_batch(pr_sub, d_small, sig, lsig, elut, gen_len=1, top_k=1, no_repeat_ngram=0, attn_win=1024, h2_win=128, h3_win=2048, h3_scale=64)
    exp_toks = [int(ev3["pr"][k]) for k in (10, 50, 200, 1000)]
    got_toks = [int(g1[i, 0]) for i in range(4)]
    assert exp_toks == got_toks, f"Greedy gen mismatch: {got_toks} vs {exp_toks}"
    print(f"        generate_batch(top_k=1) == bench_greedy on 4 causal prefixes: {got_toks} [PASS]", flush=True)

    # [2/3] Determinism check at T=2 and T=4 (two runs -> exact 0 diff)
    for T in (2, 4):
        c3, b3a = get_band_preset_v333("2t_4k_512")
        _, b3b = get_band_preset_v333("2t_4k_512")
        ma = V333Model(lib, sf, c3, b3a, head_mask=15, seed=3301)
        mb = V333Model(lib, sf, c3, b3b, head_mask=15, seed=3301)
        for ep in range(2):
            ma.train_epoch(d_small["tr_ids"], d_small["tr_rst"], d_small, sig, ep=ep, n_threads=T, sync_chunk=8192, ta_warm_toks=24000, merge_mode=2, seed=3301 + ep * 313)
            mb.train_epoch(d_small["tr_ids"], d_small["tr_rst"], d_small, sig, ep=ep, n_threads=T, sync_chunk=8192, ta_warm_toks=24000, merge_mode=2, seed=3301 + ep * 313)
        eva = ma.eval_stream(d_small["va_ids"], d_small["va_rst"], d_small["va_bytes"], d_small, bench_standalone=False)
        evb = mb.eval_stream(d_small["va_ids"], d_small["va_rst"], d_small["va_bytes"], d_small, bench_standalone=False)
        dd = int(np.max(np.abs(eva["lo"] - evb["lo"])))
        print(f"  [2/3] T={T} determinism (2 repeated runs): logit_max_abs_diff={dd} [{'PASS' if dd==0 else 'FAIL'}]", flush=True)
        assert dd == 0

    # [3/3] Merge-mode & thread-count fidelity sweep on 400k (2t_4k_512, 2e, ta_warm=100k)
    print(f"\n  [3/3] Merge-Mode & Thread-Count Sweep on WT2 {train_toks:,} (2t_4k_512, 2e, W1024/128, ta_warm=100k):", flush=True)
    mm_names = {0: "fedavg", 1: "rsqrt", 2: "adapt", 3: "rawsum"}
    configs = [
        (1, 0, 16384),
        (2, 0, 16384),
        (2, 2, 16384),
        (4, 0, 16384),
        (4, 1, 16384),
        (4, 2, 16384),
        (8, 0, 16384),
        (8, 2, 16384),
        (16, 0, 8192),
        (16, 2, 8192),
        (16, 1, 8192),
        (16, 3, 8192),
    ]
    ref_bpb = None
    for T, mm, sc in configs:
        c, b = get_band_preset_v333("2t_4k_512")
        m = V333Model(lib, sf, c, b, head_mask=15, seed=3301)
        t0 = time.time()
        for ep in range(2):
            m.train_epoch(d["tr_ids"], d["tr_rst"], d, sig, ep=ep, n_threads=T, sync_chunk=sc,
                          ta_warm_toks=100_000, merge_mode=mm, seed=3301 + ep * 313)
        dt = time.time() - t0
        ev = m.eval_stream(d["va_ids"], d["va_rst"], d["va_bytes"], d, bench_standalone=True)
        if ref_bpb is None:
            ref_bpb = ev["bpb_cal"]
        delta = ev["bpb_cal"] - ref_bpb
        lbl = f"T={T:2d} mm={mm_names[mm]:6s} chunk={sc:5d}"
        print(f"    {lbl:28s} | BPB={ev['bpb_cal']:.4f} (nat64={ev['bpb_nat64']:.4f}, d={delta:+.4f}) | T1={ev['t1']:5.2f}% | {ev['us_sa']:4.1f}us | {dt:4.1f}s", flush=True)


def cmd_rollout_wt2(lib, ckpt_path: Path, out_log: Path, preset: str, train_toks: int, n_threads: int, sync_chunk: int):
    sig = build_sigmoid_lut_q16()
    lsig = build_log_sig_lut_q9()
    elut = build_exp_lut_q16()
    d = prepare_wt2(train_toks)
    sf = build_binary_tree(d["emb"], d["counts"], "sem_freq", max_depth=22)

    if ckpt_path.exists():
        m, meta = V333Model.load_int8_ckpt(lib, ckpt_path, sf)
        print(f"[Loaded ckpt] {ckpt_path} ({meta})", flush=True)
    else:
        cuts, cfgs = get_band_preset_v333(preset)
        m = V333Model(lib, sf, cuts, cfgs, head_mask=15, seed=3301)
        t0 = time.time()
        for ep in range(2):
            m.train_epoch(
                d["tr_ids"], d["tr_rst"], d, sig, ep=ep,
                attn_win=2048, h2_win=128, h3_win=2048, h3_scale=64,
                n_threads=n_threads, sync_chunk=sync_chunk, ta_warm_toks=400_000, merge_mode=2,
                seed=3301 + ep * 313,
            )
            if ep == 0:
                ev1 = m.eval_stream(d["va_ids"], d["va_rst"], d["va_bytes"], d,
                                    attn_win=2048, h2_win=128, h3_win=2048, h3_scale=64, bench_standalone=False)
                print(f"  [1e] {preset} ({m.footprint_mb():.2f}MB) BPB={ev1['bpb_cal']:.4f} (T1={ev1['t1']:.2f}%) | {time.time()-t0:.1f}s", flush=True)
        dt = time.time() - t0
        ev2 = m.eval_stream(d["va_ids"], d["va_rst"], d["va_bytes"], d,
                            attn_win=2048, h2_win=128, h3_win=2048, h3_scale=64, bench_standalone=True)
        print(
            f"  [2e] {preset} ({m.footprint_mb():.2f}MB) BPB={ev2['bpb_cal']:.4f} "
            f"(nat64={ev2['bpb_nat64']:.4f}, d07={ev2['bpb_d07']:.4f}+d8p={ev2['bpb_d8p']:.4f}) "
            f"| T1={ev2['t1']:.2f}% | {ev2['us_sa']:.1f}us | {dt:.1f}s | {m.gate_summary()}",
            flush=True,
        )
        meta = {
            "preset": preset, "train_toks": train_toks, "mb": round(m.footprint_mb(), 3),
            "val_bpb": round(ev2["bpb_cal"], 4), "val_t1": round(ev2["t1"], 2), "n_threads": n_threads,
        }
        m.save_int8_ckpt(ckpt_path, meta)
        print(f"  [Saved ckpt] {ckpt_path}", flush=True)

    cls_tok = None
    is_glue = (1 - d["is_content"]).astype(np.uint8)
    if Path("/tmp/v24_wt2_prep.npz").exists():
        z = np.load("/tmp/v24_wt2_prep.npz")
        cls_tok = z["tok_to_cls"].astype(np.uint8)
        if "is_glue" in z:
            is_glue = z["is_glue"].astype(np.uint8)

    # Retrieve vocab directly from wt2_bpe8192
    from wt_bpe8192 import get_wikitext2_bpe8192
    vocab = get_wikitext2_bpe8192()["vocab"]
    prompts = extract_heldout_prompts(d["va_ids"], vocab, n_prompts=15, prompt_len=40, start_lo=0)

    if out_log.exists():
        out_log.unlink()
    out_log.parent.mkdir(parents=True, exist_ok=True)
    out_log.write_text(
        f"# v33.3 Live Rollout Audit on WikiText-2 Held-Out Val (15 x 80 toks, prompt_len=40, 0 FP)\n"
        f"# Model: {meta}\n"
        f"# Note: v30 reference (87.8% greedy / 40.3% top4 4g-Loop) was measured on FineWeb-Edu Val-500KB (61.54 MB 1g).\n\n",
        encoding="utf-8",
    )
    run_rollout_audit_on_model(
        m, prompts, vocab, d, cls_tok, is_glue, sig, lsig, elut,
        label=f"WT2 {meta['preset']} ({meta['mb']:.2f}MB, BPB={meta['val_bpb']})",
        gen_len=80, attn_win=2048, h2_win=128, h3_win=2048, h3_scale=64,
        out_txt=out_log, print_samples=3,
    )
    run_rollout_audit_on_model(
        m, prompts, vocab, d, cls_tok, is_glue, sig, lsig, elut,
        label=f"WT2 {meta['preset']} (strict W=256 eval on same ckpt)",
        gen_len=80, attn_win=256, h2_win=256, h3_win=2048, h3_scale=64,
        modes=[("greedy", 1, 16, 0), ("top4", 4, 16, 0), ("top4_nr4", 4, 16, 4)],
        out_txt=out_log, print_samples=2,
    )
    print(f"  [Saved full 15x80 rollouts] -> {out_log}", flush=True)


def cmd_bench_16mb(lib, train_toks: int = 400_000, n_threads: int = 2, merge_mode: int = 2):
    sig = build_sigmoid_lut_q16()
    d = prepare_wt2(train_toks)
    sf = build_binary_tree(d["emb"], d["counts"], "sem_freq", max_depth=22)
    print(f"=== [v33.3] 16 MB Preset Footprint & Single-Core Decode Check (WT2 {train_toks:,}, T={n_threads}, mm={merge_mode}) ===", flush=True)
    for pn in ("2t_4k_512", "2t_4k_1920s", "2t_4k_1920s_wr4", "2t_4k_1920", "3t_6ks_3k_1920s", "3t_8ks_4k_1792s", "3t_8ks_4k_1792"):
        cuts, cfgs = get_band_preset_v333(pn)
        m = V333Model(lib, sf, cuts, cfgs, head_mask=15, seed=3301)
        mb = m.footprint_mb()
        t0 = time.time()
        for ep in range(2):
            m.train_epoch(d["tr_ids"], d["tr_rst"], d, sig, ep=ep, attn_win=2048, h2_win=128,
                          h3_win=2048, h3_scale=64, n_threads=n_threads, sync_chunk=16384,
                          ta_warm_toks=100_000, merge_mode=merge_mode, seed=3301 + ep * 313)
        dt = time.time() - t0
        ev = m.eval_stream(d["va_ids"], d["va_rst"], d["va_bytes"], d,
                           attn_win=2048, h2_win=128, h3_win=2048, h3_scale=64, bench_standalone=True)
        ev256 = m.eval_stream(d["va_ids"], d["va_rst"], d["va_bytes"], d,
                              attn_win=256, h2_win=256, h3_win=2048, h3_scale=64, bench_standalone=True)
        fstr = "/".join(f"{x:.0f}" for x in ev["fs"])
        tstr = f"{ev['us_sa']:4.1f}us({ev['us_ctx']:.1f}+{ev['us_cl']:.1f}+{ev['us_wk']:.1f}+{ev['us_ps']:.1f})"
        print(
            f"  {pn:18s} | {mb:5.2f}MB | W2048 BPB={ev['bpb_cal']:.4f} (d07={ev['bpb_d07']:.4f}+d8p={ev['bpb_d8p']:.4f}) "
            f"| {tstr} | W256={ev256['bpb_cal']:.4f} ({ev256['us_sa']:.1f}us) | f={fstr} | {dt:4.1f}s",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser(description="v33.3 OpenMP Sparse 3-Tier 4-Head BS-CTM")
    ap.add_argument("--mode", required=True, choices=["verify_omp", "rollout_wt2", "bench_16mb"])
    ap.add_argument("--train-toks", type=int, default=400_000)
    ap.add_argument("--preset", default="3t_8ks_4k_512")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--sync-chunk", type=int, default=32768)
    ap.add_argument("--merge-mode", type=int, default=2)
    ap.add_argument("--ckpt", default="/tmp/v333_wt2_27m_ckpt.npz")
    ap.add_argument("--out-log", default="logs/v33_3_wt2_rollouts.log")
    args = ap.parse_args()

    lib = load_v333_kernel()
    if args.mode == "verify_omp":
        cmd_verify_omp(lib, train_toks=args.train_toks)
    elif args.mode == "rollout_wt2":
        cmd_rollout_wt2(lib, Path(args.ckpt), Path(args.out_log), args.preset, args.train_toks, args.threads, args.sync_chunk)
    elif args.mode == "bench_16mb":
        cmd_bench_16mb(lib, train_toks=args.train_toks, n_threads=args.threads, merge_mode=args.merge_mode)


if __name__ == "__main__":
    main()
