#!/usr/bin/env python3
"""
spec_drafter.py — Zero-Copy ctypes Bridge to Play B (libtm_drafter.so / .dylib, Strictly 0-FP).

Exposes:
  - TsetlinDrafter: 64–256 MiB consolidated multi-order + Dual-Key Register MoE CPU drafter
  - PLDDrafter:     C-speed Prompt Lookup Decoding baseline (exact same C library, fair C-vs-C!)
"""

from __future__ import annotations

import ctypes
import platform
import subprocess
from pathlib import Path


def load_drafter_lib(lib_dir: Path | None = None) -> ctypes.CDLL:
    here = lib_dir or Path(__file__).resolve().parent
    is_mac = platform.system() == "Darwin"
    lib_name = "libtm_drafter.dylib" if is_mac else "libtm_drafter.so"
    lib_path = here / lib_name
    if not lib_path.exists():
        src = here / "tm_drafter.c"
        cc = "clang" if is_mac else "gcc"
        arch = "-mcpu=native" if is_mac else "-march=native"
        cmd = [cc, "-O3", "-std=c99", "-Wall", "-Wextra", "-Werror", arch, "-shared", "-fPIC", str(src), "-o", str(lib_path)]
        subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(str(lib_path))
    lib.tm_create.argtypes = [ctypes.c_size_t, ctypes.c_int]
    lib.tm_create.restype = ctypes.c_void_p

    lib.tm_destroy.argtypes = [ctypes.c_void_p]
    lib.tm_destroy.restype = None

    lib.tm_set_pld_head.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.tm_set_pld_head.restype = None

    lib.tm_bytes.argtypes = [ctypes.c_void_p]
    lib.tm_bytes.restype = ctypes.c_size_t

    lib.tm_set_prompt.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_int]
    lib.tm_set_prompt.restype = None

    lib.tm_ingest.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_int]
    lib.tm_ingest.restype = None

    lib.tm_draft.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.tm_draft.restype = ctypes.c_int

    lib.tm_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.tm_save.restype = ctypes.c_int

    lib.tm_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.tm_load.restype = ctypes.c_int

    lib.tm_avg_draft_ns.argtypes = [ctypes.c_void_p]
    lib.tm_avg_draft_ns.restype = ctypes.c_uint64

    lib.pld_draft.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.pld_draft.restype = ctypes.c_int
    return lib


class PLDDrafter:
    """Fast C99 Prompt Lookup Decoding baseline (exact suffix match inside current prompt window)."""

    def __init__(self, lib: ctypes.CDLL | None = None):
        self.lib = lib or load_drafter_lib()
        self._out = (ctypes.c_uint32 * 16)()

    def draft(self, ctx_ids: list[int], k_max: int = 6) -> list[int]:
        n = len(ctx_ids)
        if n < 2:
            return []
        arr = (ctypes.c_uint32 * n)(*ctx_ids)
        k = self.lib.pld_draft(arr, n, k_max, self._out)
        return [int(self._out[i]) for i in range(k)]


class TsetlinDrafter:
    """Strictly 0-FP 64–256 MiB Online-Adaptive CPU Speculative Drafter."""

    def __init__(self, mib: int = 64, consolidate: bool = True, use_pld_head: bool = True, lib: ctypes.CDLL | None = None):
        self.lib = lib or load_drafter_lib()
        self.ptr = self.lib.tm_create(mib, 1 if consolidate else 0)
        if not self.ptr:
            raise MemoryError(f"tm_create({mib} MiB) failed")
        self.lib.tm_set_pld_head(self.ptr, 1 if use_pld_head else 0)
        self._out_t = (ctypes.c_uint32 * 16)()
        self._out_p = (ctypes.c_uint32 * 16)()

    @property
    def nbytes(self) -> int:
        return int(self.lib.tm_bytes(self.ptr))

    def set_prompt(self, ctx_ids: list[int]) -> None:
        if not ctx_ids:
            return
        n = len(ctx_ids)
        arr = (ctypes.c_uint32 * n)(*ctx_ids)
        self.lib.tm_set_prompt(self.ptr, arr, n)

    def ingest(self, tok_ids: list[int]) -> None:
        if len(tok_ids) < 2:
            return
        n = len(tok_ids)
        arr = (ctypes.c_uint32 * n)(*tok_ids)
        self.lib.tm_ingest(self.ptr, arr, n)

    def draft(self, ctx_ids: list[int], k_max: int = 6, min_conf: float = 0.25) -> tuple[list[int], list[float]]:
        n = len(ctx_ids)
        if n < 1:
            return [], []
        arr = (ctypes.c_uint32 * n)(*ctx_ids)
        min_q16 = max(0, min(65535, int(round(min_conf * 65536.0))))
        k = self.lib.tm_draft(self.ptr, arr, n, k_max, min_q16, self._out_t, self._out_p)
        toks = [int(self._out_t[i]) for i in range(k)]
        probs = [float(self._out_p[i]) / 65536.0 for i in range(k)]
        return toks, probs

    def save(self, path: str | Path) -> bool:
        return self.lib.tm_save(self.ptr, str(path).encode("utf-8")) == 0

    def load(self, path: str | Path) -> bool:
        return self.lib.tm_load(self.ptr, str(path).encode("utf-8")) == 0

    def avg_draft_us(self) -> float:
        return float(self.lib.tm_avg_draft_ns(self.ptr)) / 1000.0

    def close(self) -> None:
        if getattr(self, "ptr", None):
            self.lib.tm_destroy(self.ptr)
            self.ptr = None

    def __del__(self) -> None:
        self.close()
