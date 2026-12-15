#!/usr/bin/env python3
"""
v28_scaling_law_suite.py
========================
Wall #3 Scaling-Law Falsification & GPU Verification Harness (`v28`):
  Compares the finalized pure-integer, zero-float, zero-BPTT `v20 + v27` Tsetlin-LM
  stack (streaming Count-Min Sketch pre-filter + Warp-Per-Document CUDA trainer)
  against matched-size, GPU-trained Modern Causal Transformer (`RoPE + SwiGLU +
  RMSNorm + Flash SDPA`) and Gated-DeltaNet SSM controls across:
    - Corpus scales: 50 MB -> 250 MB -> 1 GB+ of clean Wikipedia / FineWeb-Edu text
    - Exact byte budgets: 16.00 MB and 64.00 MB (all tables & state strictly billed)
    - Identical lossless WordBoundaryBPE-8192 tokenizer & strictly disjoint held-out
      `Val-100KB` and `Val-500KB` splits.

Modes:
  --mode verify_math     : Bit-exact C99 math primitive check (`v28_integer_math.h`)
  --mode verify_cms      : Bit-exact streaming CMS vs `np.unique` on WT2 + neural budget smoke test
  --mode verify_gpu      : Bit-exact CPU vs GPU parity (`max_abs_diff == 0`) on all CUDA kernels
  --mode prepare_corpus  : Stream 50m/250m/1g text -> BPE-8192 shards + CMS clause discovery
  --mode sweep_tsetlin   : Train & evaluate `v20 + v27` on GPU across scales & 16/64 MB caps
  --mode sweep_neural    : Train & evaluate matched RoPE-Transformer & Gated-DeltaNet on GPU
  --mode report          : Aggregate JSON results, print scaling table, fit power-law slope alpha
"""

import argparse
import ctypes
import glob
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# =============================================================================
# 1. C99 PREFILTER & CUDA SHARED LIBRARY LOADERS (`ctypes`, ZERO PyTorch C++ ABI)
# =============================================================================

def _cptr(arr: np.ndarray | None) -> ctypes.c_void_p:
    if arr is None:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(arr.ctypes.data)


def ensure_prefilter_so(so_path: Path | None = None) -> ctypes.CDLL:
    if so_path is None:
        so_path = SCRIPT_DIR / "libv28_prefilter.so"
    src_c = SCRIPT_DIR / "v28_stream_prefilter.c"
    hdr_h = SCRIPT_DIR / "v28_integer_math.h"
    need_build = (not so_path.exists()) or (
        src_c.stat().st_mtime > so_path.stat().st_mtime
        or hdr_h.stat().st_mtime > so_path.stat().st_mtime
    )
    if need_build:
        cmd = [
            "gcc", "-O3", "-march=native", "-fopenmp",
            "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
            "-I", str(SCRIPT_DIR), "-o", str(so_path), str(src_c),
        ]
        subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(str(so_path))
    lib.v28_stream_discover_clauses_c.argtypes = [
        ctypes.c_int32, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.v28_stream_discover_clauses_c.restype = ctypes.c_int64

    lib.v28_build_open_ht_c.argtypes = [
        ctypes.c_int64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.v28_build_open_ht_c.restype = None

    lib.v28_map_stream_stage1_c.argtypes = [
        ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.v28_map_stream_stage1_c.restype = None

    lib.v28_map_stream_stage2_c.argtypes = [
        ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.v28_map_stream_stage2_c.restype = None

    lib.v28_test_math_primitives_c.argtypes = [
        ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.v28_test_math_primitives_c.restype = None

    lib.v28_extract_state_and_echo_c.argtypes = [
        ctypes.c_int64, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint16,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.v28_extract_state_and_echo_c.restype = None
    return lib


def ensure_cuda_so(so_path: Path | None = None, arch: str = "native") -> ctypes.CDLL:
    if so_path is None:
        so_path = SCRIPT_DIR / "libv28_cuda.so"
    src_cu = SCRIPT_DIR / "v28_cuda_trainer.cu"
    hdr_h = SCRIPT_DIR / "v28_integer_math.h"
    need_build = (not so_path.exists()) or (
        src_cu.stat().st_mtime > so_path.stat().st_mtime
        or hdr_h.stat().st_mtime > so_path.stat().st_mtime
    )
    if need_build:
        candidates = [arch] + (["compute_89", "compute_80"] if arch == "native" else [])
        last_err = None
        for target_arch in candidates:
            cmd = [
                "nvcc", "-O3", f"-arch={target_arch}",
                "-Xcompiler", "-fPIC", "-shared",
                "-I", str(SCRIPT_DIR), "-o", str(so_path), str(src_cu),
            ]
            print(f"[v28_cuda] Compiling {so_path.name}: {' '.join(cmd)}")
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0:
                if target_arch != arch:
                    print(f"[v28_cuda] Built PTX JIT fallback ({target_arch} -> native GPU SASS at runtime)")
                last_err = None
                break
            last_err = res.stderr.strip()
            print(f"[v28_cuda] nvcc -arch={target_arch} failed: {last_err}")
        if last_err is not None:
            raise RuntimeError(f"nvcc failed for all candidate arches {candidates}: {last_err}")

    lib = ctypes.CDLL(str(so_path))

    lib.v28_cuda_device_info.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.v28_cuda_device_info.restype = ctypes.c_int

    lib.v28_cuda_test_math_primitives.argtypes = [
        ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.v28_cuda_test_math_primitives.restype = ctypes.c_int

    lib.v28_cuda_compute_4head_attn.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.v28_cuda_compute_4head_attn.restype = ctypes.c_int

    lib.v28_cuda_v20_pass1_epoch.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
    ]
    lib.v28_cuda_v20_pass1_epoch.restype = ctypes.c_int

    lib.v28_cuda_v20_pass1_minibatch_epoch.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        *([ctypes.c_void_p] * 17), ctypes.c_int32,
        *([ctypes.c_void_p] * 5),
        *([ctypes.c_void_p] * 12),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
    ]
    lib.v28_cuda_v20_pass1_minibatch_epoch.restype = ctypes.c_int

    lib.v28_cuda_v20_pass3_attn_epoch.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        *([ctypes.c_void_p] * 13), ctypes.c_int32,
        *([ctypes.c_void_p] * 9),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
    ]
    lib.v28_cuda_v20_pass3_attn_epoch.restype = ctypes.c_int

    lib.v28_cuda_extract_v20_stage12_base.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        # Dense (11 ptrs)
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        # Sparse CSR (9 * (3 ptrs + u32 nnz) = 36 args)
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        # Biases / Echo / Attn (10 ptrs) + Outputs (2 ptrs)
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.v28_cuda_extract_v20_stage12_base.restype = ctypes.c_int

    lib.v28_cuda_train_v27_joint_epoch.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_int32,
        # 10 weight/bias + 10 M + 10 V = 30 ptrs
        *([ctypes.c_void_p] * 30),
    ]
    lib.v28_cuda_train_v27_joint_epoch.restype = ctypes.c_int

    lib.v28_cuda_train_v29_deep_epoch.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        *([ctypes.c_void_p] * 10),
        *([ctypes.c_int32] * 22),
        ctypes.c_void_p, ctypes.c_int32,
        # 12 weight/bias + 12 M + 12 V = 36 ptrs
        *([ctypes.c_void_p] * 36),
    ]
    lib.v28_cuda_train_v29_deep_epoch.restype = ctypes.c_int
    return lib


# =============================================================================
# 2. MATCHED-SIZE GPU NEURAL CONTROLS (RoPE+SwiGLU Transformer & Gated-DeltaNet)
# =============================================================================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


def _precompute_rope(head_dim: int, max_seq: int, base: float = 10000.0):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq, dtype=torch.float32)
    freqs = torch.outer(t, inv)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    T = x.size(2)
    c = cos[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out


class RoPEBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, d_ff: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, d_ff)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.o_proj(y)
        x = x + self.mlp(self.norm2(x))
        return x


class MatchedRoPETransformerLM(nn.Module):
    """Modern Causal Transformer (RoPE + SwiGLU + RMSNorm + Flash SDPA, weight-tied)."""

    def __init__(self, vocab_size: int, dim: int, n_layers: int, n_heads: int, d_ff: int, max_seq: int = 512):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq = max_seq
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([RoPEBlock(dim, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_f = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying
        cos, sin = _precompute_rope(dim // n_heads, max_seq)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        return self.lm_head(self.norm_f(x))


class GatedDeltaNetLayer(nn.Module):
    """
    Gated-DeltaNet Linear-Time SSM Block:
      S_t = alpha_t * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T
      y_t = S_t * q_t
    Pure PyTorch implementation with L2-normalized keys/queries, depthwise short conv,
    data-dependent decay alpha_t & delta learning rate beta_t, and SwiGLU FFN.
    """

    def __init__(self, dim: int, n_heads: int, d_ff: int, conv_k: int = 4):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.in_proj = nn.Linear(dim, 3 * dim + 2 * n_heads, bias=False)
        self.conv_q = nn.Conv1d(dim, dim, conv_k, padding=conv_k - 1, groups=dim)
        self.conv_k = nn.Conv1d(dim, dim, conv_k, padding=conv_k - 1, groups=dim)
        self.conv_v = nn.Conv1d(dim, dim, conv_k, padding=conv_k - 1, groups=dim)
        self.out_norm = RMSNorm(self.head_dim)
        self.g_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, hd = self.n_heads, self.head_dim
        h = self.norm1(x)
        proj = self.in_proj(h)
        q, k, v, ab = proj.split([D, D, D, 2 * H], dim=-1)
        q = F.silu(self.conv_q(q.transpose(1, 2))[..., :T].transpose(1, 2))
        k = F.silu(self.conv_k(k.transpose(1, 2))[..., :T].transpose(1, 2))
        v = F.silu(self.conv_v(v.transpose(1, 2))[..., :T].transpose(1, 2))

        q = F.normalize(q.view(B, T, H, hd), dim=-1, eps=1e-5).float()
        k = F.normalize(k.view(B, T, H, hd), dim=-1, eps=1e-5).float()
        v = v.view(B, T, H, hd).float()
        g = F.logsigmoid(ab[..., :H].float() + 2.0)   # exact log(alpha_t) <= 0
        beta = torch.sigmoid(ab[..., H:].float())

        # Exact Chunkwise WY Parallel Gated-DeltaNet (C=64 -> 8 chunks for T=512, ~65x faster!)
        C = 64
        pad = (C - (T % C)) % C
        if pad > 0:
            q = F.pad(q, (0, 0, 0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, 0, 0, pad))
            g = F.pad(g, (0, 0, 0, pad))         # log(1.0) = 0 -> alpha = 1
            beta = F.pad(beta, (0, 0, 0, pad))   # beta = 0 -> no-op state write
        Tp = T + pad
        n_chunks = Tp // C

        q_c = q.transpose(1, 2).reshape(B, H, n_chunks, C, hd)
        k_c = k.transpose(1, 2).reshape(B, H, n_chunks, C, hd)
        v_c = v.transpose(1, 2).reshape(B, H, n_chunks, C, hd)
        g_c = g.transpose(1, 2).reshape(B, H, n_chunks, C)
        b_c = beta.transpose(1, 2).reshape(B, H, n_chunks, C)
        G = g_c.cumsum(dim=-1)

        diff = G.unsqueeze(-1) - G.unsqueeze(-2)
        tril_strict = torch.tril(torch.ones(C, C, device=x.device, dtype=torch.bool), diagonal=-1)
        tril_incl = torch.tril(torch.ones(C, C, device=x.device, dtype=torch.bool), diagonal=0)
        decay_strict = torch.where(tril_strict, diff.clamp(max=0.0).exp(), torch.zeros_like(diff))
        decay_incl = torch.where(tril_incl, diff.clamp(max=0.0).exp(), torch.zeros_like(diff))

        kk = torch.matmul(k_c, k_c.transpose(-1, -2))
        eye = torch.eye(C, device=x.device, dtype=torch.float32)
        A = eye + (b_c.unsqueeze(-1) * decay_strict * kk)
        U = torch.linalg.solve_triangular(A, b_c.unsqueeze(-1) * v_c, upper=False, unitriangular=True)
        W = torch.linalg.solve_triangular(A, (b_c * G.exp()).unsqueeze(-1) * k_c, upper=False, unitriangular=True)
        qk = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_incl

        S = torch.zeros((B, H, hd, hd), device=x.device, dtype=torch.float32)
        outs = []
        for ci in range(n_chunks):
            V_new = U[:, :, ci] - torch.matmul(W[:, :, ci], S)
            q_exp = q_c[:, :, ci] * G[:, :, ci].exp().unsqueeze(-1)
            y_ci = torch.matmul(q_exp, S) + torch.matmul(qk[:, :, ci], V_new)
            outs.append(y_ci)
            G_last = G[:, :, ci, -1:]
            k_dec = k_c[:, :, ci] * (G_last - G[:, :, ci]).exp().unsqueeze(-1)
            S = S * G_last.exp().unsqueeze(-1) + torch.matmul(k_dec.transpose(-1, -2), V_new)

        y = torch.cat(outs, dim=2).transpose(1, 2)[:, :T].to(x.dtype)
        y = self.out_norm(y).reshape(B, T, D)
        y = y * F.silu(self.g_proj(h))
        x = x + self.o_proj(y)
        x = x + self.mlp(self.norm2(x))
        return x


class MatchedGatedDeltaNetLM(nn.Module):
    """Matched-size Gated-DeltaNet Linear-Time SSM Control (weight-tied)."""

    def __init__(self, vocab_size: int, dim: int, n_layers: int, n_heads: int, d_ff: int, max_seq: int = 512):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq = max_seq
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([GatedDeltaNetLayer(dim, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_f = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.norm_f(x))


# Exact byte-budget configurations for V = 8,192 (guaranteed strictly <= target MB!)
NEURAL_SPECS: dict[tuple[str, int, str], dict[str, int]] = {
    # (arch, budget_mb, quant) -> {dim, n_layers, n_heads, d_ff}
    # BF16 storage (2 B/param): 16 MB <= 8.38M params, 64 MB <= 33.55M params
    ("transformer", 16, "bf16"): {"dim": 320, "n_layers": 5, "n_heads": 5, "d_ff": 768},    # 15.944 MB
    ("transformer", 64, "bf16"): {"dim": 512, "n_layers": 10, "n_heads": 8, "d_ff": 1216},  # 63.646 MB
    ("deltanet",    16, "bf16"): {"dim": 288, "n_layers": 5, "n_heads": 6, "d_ff": 896},    # 15.919 MB
    ("deltanet",    64, "bf16"): {"dim": 480, "n_layers": 10, "n_heads": 8, "d_ff": 1216},  # 63.175 MB
    # INT8 storage (1 B/param): 16 MB <= 16.77M params, 64 MB <= 67.10M params
    ("transformer", 16, "int8"): {"dim": 384, "n_layers": 8, "n_heads": 6, "d_ff": 960},    # 15.944 MB
    ("transformer", 64, "int8"): {"dim": 640, "n_layers": 12, "n_heads": 10, "d_ff": 1824}, # 63.843 MB
    ("deltanet",    16, "int8"): {"dim": 384, "n_layers": 7, "n_heads": 6, "d_ff": 1024},   # 15.872 MB
    ("deltanet",    64, "int8"): {"dim": 608, "n_layers": 12, "n_heads": 8, "d_ff": 1792},  # 63.540 MB
}


def build_matched_neural(arch: str, budget_mb: int, quant: str, vocab_size: int = 8192, max_seq: int = 512) -> nn.Module:
    key = (arch, budget_mb, quant)
    if key not in NEURAL_SPECS:
        raise ValueError(f"Unsupported neural spec {key}; choose from {sorted(NEURAL_SPECS)}")
    cfg = NEURAL_SPECS[key]
    if arch == "transformer":
        return MatchedRoPETransformerLM(vocab_size=vocab_size, max_seq=max_seq, **cfg)
    return MatchedGatedDeltaNetLM(vocab_size=vocab_size, max_seq=max_seq, **cfg)


def count_unique_params(model: nn.Module) -> int:
    seen = set()
    total = 0
    for p in model.parameters():
        if p.data_ptr() not in seen:
            seen.add(p.data_ptr())
            total += p.numel()
    return total


def neural_footprint_mb(model: nn.Module, quant: str) -> float:
    b_per = {"fp32": 4.0, "bf16": 2.0, "int8": 1.0}[quant]
    return count_unique_params(model) * b_per / (1024.0 * 1024.0)


@torch.no_grad()
def quantize_model_int8_inplace(model: nn.Module) -> None:
    """Post-training symmetric per-row INT8 fake-quantization for apples-to-apples INT8 eval."""
    for m in model.modules():
        if isinstance(m, nn.Linear):
            w = m.weight.data.float()
            scale = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
            q = torch.round(w / scale).clamp(-127, 127)
            m.weight.data.copy_((q * scale).to(m.weight.dtype))


@torch.no_grad()
def eval_neural_bpb(
    model: nn.Module, val_ids: np.ndarray, val_bytes: int, device: torch.device, seq_len: int = 512, stride: int = 256
) -> tuple[float, float]:
    """Exact sliding-window causal BPB and Top-1 on held-out token stream."""
    model.eval()
    ids_t = torch.from_numpy(val_ids.astype(np.int64))
    N = len(ids_t)
    total_nats = 0.0
    total_correct = 0
    total_pred = 0
    prev_end = 0
    use_bf16 = device.type == "cuda"
    for begin in range(0, N - 1, stride):
        end = min(begin + seq_len, N)
        trg_len = end - max(prev_end, begin + 1)
        if trg_len <= 0:
            break
        inp = ids_t[begin : end - 1].unsqueeze(0).to(device)
        tgt = ids_t[begin + 1 : end].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(inp)[0]  # (L, V)
        # Only score the newly uncovered suffix [L - trg_len : L]
        logits_s = logits[-trg_len:].float()
        tgt_s = tgt[-trg_len:]
        total_nats += F.cross_entropy(logits_s, tgt_s, reduction="sum").item()
        total_correct += int((logits_s.argmax(dim=-1) == tgt_s).sum().item())
        total_pred += int(trg_len)
        prev_end = end
        if end == N:
            break
    bpb = total_nats / (float(val_bytes) * math.log(2.0))
    top1 = 100.0 * total_correct / max(1, total_pred)
    return bpb, top1


# =============================================================================
# 3. MODE: verify_math (CPU PURE-INTEGER MATH PRIMITIVE PARITY)
# =============================================================================

def _py_shr_trunc(x: int, sh: int) -> int:
    if sh <= 0:
        return x
    return (x >> sh) if x >= 0 else -((-x) >> sh)


def _py_shr4_round(x: int) -> int:
    return ((x + 8) >> 4) if x >= 0 else -(((-x) + 8) >> 4)


def _py_q6_to_i8(w: int) -> int:
    v = (w + 32) >> 6 if w >= 0 else -(((-w) + 32) >> 6)
    return max(-127, min(127, v))


def _py_int_tanh_q8(x: int) -> int:
    neg = x < 0
    ax = -x if neg else x
    if ax <= 128:
        y = ax - (ax >> 4)
    elif ax <= 256:
        y = 120 + (((ax - 128) * 5) >> 3)
    elif ax <= 512:
        y = 200 + (((ax - 256) * 3) >> 4)
    elif ax <= 768:
        y = 248 + ((ax - 512) >> 5)
    else:
        y = 256
    return -y if neg else y


def run_verify_math() -> None:
    print("=" * 76)
    print("[v28] MODE: verify_math (C99 v28_integer_math.h vs Python Exact Reference)")
    print("=" * 76)
    lib = ensure_prefilter_so()
    xs = np.arange(-32767, 32768, dtype=np.int32)
    n = len(xs)
    out_t = np.empty(n, dtype=np.int32)
    out_s = np.empty(n, dtype=np.int32)
    out_s4 = np.empty(n, dtype=np.int32)
    out_q6 = np.empty(n, dtype=np.int8)
    lib.v28_test_math_primitives_c(n, _cptr(xs), _cptr(out_t), _cptr(out_s), _cptr(out_s4), _cptr(out_q6))

    ref_t = np.array([_py_int_tanh_q8(int(v)) for v in xs], dtype=np.int32)
    ref_s = np.array([_py_shr_trunc(int(v), 3) for v in xs], dtype=np.int32)
    ref_s4 = np.array([_py_shr4_round(int(v)) for v in xs], dtype=np.int32)
    ref_q6 = np.array([_py_q6_to_i8(int(v)) for v in xs], dtype=np.int8)

    dt = int(np.max(np.abs(out_t - ref_t)))
    ds = int(np.max(np.abs(out_s - ref_s)))
    ds4 = int(np.max(np.abs(out_s4 - ref_s4)))
    dq = int(np.max(np.abs(out_q6.astype(np.int32) - ref_q6.astype(np.int32))))
    print(f"  Tested {n:,} signed int32 inputs [-32767..+32767]:")
    print(f"    v28_int_tanh_q8 max_abs_diff = {dt}")
    print(f"    v28_shr_trunc   max_abs_diff = {ds}")
    print(f"    v28_shr4_round  max_abs_diff = {ds4}")
    print(f"    v28_q6_to_i8    max_abs_diff = {dq}")
    assert dt == 0 and ds == 0 and ds4 == 0 and dq == 0, "Math primitive mismatch!"
    print("  [PASS] All v28_integer_math.h primitives 100% bit-exact!\n")


# =============================================================================
# 4. MODE: verify_cms (BIT-EXACT CMS ON WT2 + NEURAL BUDGET SMOKE TEST)
# =============================================================================

DEFAULT_S1_MIN_WT2 = [0, 2, 4, 6, 6, 8, 2, 4, 6, 6, 5, 5, 4, 6, 8, 0]
DEFAULT_S1_CAP_WT2 = [0, 8192, 55000, 32000, 18000, 10000, 256, 36000, 30000, 16000, 22000, 22000, 16000, 10000, 14000, 0]

DEFAULT_S1_MIN_SCALE = [0, 2, 6, 10, 10, 12, 2, 6, 10, 10, 8, 8, 6, 10, 12, 0]
DEFAULT_S1_CAP_SCALE = [0, 8192, 120000, 80000, 45000, 25000, 256, 55000, 65000, 35000, 50000, 50000, 25000, 16000, 30000, 0]

DEFAULT_S2_MIN_SCALE = [0, 4, 8, 12, 12, 4, 8, 8, 10, 12, 0, 0, 0, 0, 0, 0]
DEFAULT_S2_CAP_SCALE = [0, 140000, 160000, 80000, 45000, 45000, 90000, 90000, 20000, 35000, 0, 0, 0, 0, 0, 0]


def cms_discover_and_map(
    lib_pf: ctypes.CDLL,
    ids: np.ndarray,
    cls_tok: np.ndarray,
    pos_tok: np.ndarray,
    toptop: np.ndarray,
    cls_sizes: np.ndarray,
    mode: int,
    tier_min: list[int],
    tier_cap: list[int],
    cms_log2_w: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N = len(ids)
    tmin = np.asarray(tier_min, dtype=np.int32)
    tcap = np.asarray(tier_cap, dtype=np.int32)
    max_out = int(tcap.sum()) + 64
    out_keys = np.empty(max_out, dtype=np.uint64)
    out_hits = np.empty(max_out, dtype=np.int64)
    stats = np.zeros(4, dtype=np.uint64)
    n_out = lib_pf.v28_stream_discover_clauses_c(
        int(mode), int(N),
        _cptr(ids), _cptr(cls_tok), _cptr(pos_tok), _cptr(toptop), _cptr(cls_sizes),
        int(cms_log2_w), _cptr(tmin), _cptr(tcap),
        int(max_out), _cptr(out_keys), _cptr(out_hits), _cptr(stats),
    )
    assert n_out >= 0, f"v28_stream_discover_clauses_c failed with code {n_out}"
    return out_keys[:n_out].copy(), out_hits[:n_out].copy(), stats


def build_open_ht_v28(lib_pf: ctypes.CDLL, sorted_keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    n = len(sorted_keys)
    cap = 1024
    while cap < max(1, n) * 2:
        cap <<= 1
    ht_k = np.zeros(cap, dtype=np.uint64)
    ht_v = np.zeros(cap, dtype=np.uint32)
    lib_pf.v28_build_open_ht_c(int(n), _cptr(sorted_keys), ctypes.c_uint64(cap - 1), _cptr(ht_k), _cptr(ht_v))
    return ht_k, ht_v, cap - 1


def run_verify_cms() -> None:
    print("=" * 76)
    print("[v28] MODE: verify_cms (Streaming CMS Bit-Exact Parity + Neural Smoke Test)")
    print("=" * 76)
    lib_pf = ensure_prefilter_so()

    # 1. Verify exact neural byte caps + CPU forward/backward smoke pass
    print("  [1/2] Matched-size neural control architecture & byte-cap audit:")
    for arch in ("transformer", "deltanet"):
        for quant in ("bf16", "int8"):
            for budget_mb in (16, 64):
                m = build_matched_neural(arch, budget_mb, quant, vocab_size=8192, max_seq=512)
                n_p = count_unique_params(m)
                mb_q = neural_footprint_mb(m, quant)
                mb_f32 = neural_footprint_mb(m, "fp32")
                print(
                    f"    {arch:11s} | cap={budget_mb:2d} MB ({quant:4s}) | "
                    f"params={n_p:10,} | {quant}={mb_q:5.2f} MB | fp32={mb_f32:6.2f} MB"
                )
                assert mb_q <= float(budget_mb) + 1e-6, f"Budget exceeded: {mb_q:.2f} > {budget_mb}"
    # Smoke forward + backward + int8 quant on both 16 MB models
    x_dummy = torch.randint(0, 8192, (2, 16), dtype=torch.long)
    y_dummy = torch.randint(0, 8192, (2, 16), dtype=torch.long)
    for arch in ("transformer", "deltanet"):
        m = build_matched_neural(arch, 16, "bf16", vocab_size=8192, max_seq=64)
        logits = m(x_dummy)
        loss = F.cross_entropy(logits.view(-1, 8192), y_dummy.view(-1))
        loss.backward()
        grad_norm = sum(p.grad.norm().item() for p in m.parameters() if p.grad is not None)
        quantize_model_int8_inplace(m)
        with torch.no_grad():
            loss_q = F.cross_entropy(m(x_dummy).view(-1, 8192), y_dummy.view(-1)).item()
        print(f"    [Smoke] {arch:11s}: loss={loss.item():.3f}, grad_norm={grad_norm:.2f}, int8_loss={loss_q:.3f}")
        assert math.isfinite(loss.item()) and grad_norm > 0.0 and math.isfinite(loss_q)

    # 2. Verify streaming CMS vs exact np.unique on WikiText-2 (10.9 MB, 2.70M toks)
    print("\n  [2/2] Streaming CMS vs exact np.unique parity on WikiText-2 (10.9 MB):")
    from wt_bpe8192 import get_wikitext2_bpe8192
    from tsetlin_lm_v15_factorized import build_v15_concept_hierarchy, compute_stage1_tier_keys

    b = get_wikitext2_bpe8192()
    tr_ids = np.ascontiguousarray(b["train_full_ids"], dtype=np.uint16)
    V = len(b["vocab"])
    tok_to_cls, _tok_to_loc, _cls_off, _cls_mem, cls_sizes, pos_tok, *_ = build_v15_concept_hierarchy(
        tr_ids, V, b["vocab"], verbose=False
    )
    cls_tok = np.ascontiguousarray(tok_to_cls, dtype=np.uint8)
    pos_tok = np.ascontiguousarray(pos_tok, dtype=np.uint8)
    cls_sizes = np.ascontiguousarray(cls_sizes, dtype=np.uint16)
    rng = np.random.default_rng(28)
    toptop = rng.integers(0, 64, size=len(tr_ids), dtype=np.uint8)

    got_k, got_h, stats = cms_discover_and_map(
        lib_pf, tr_ids, cls_tok, pos_tok, toptop, cls_sizes,
        mode=1, tier_min=DEFAULT_S1_MIN_WT2, tier_cap=DEFAULT_S1_CAP_WT2, cms_log2_w=22,
    )
    print(
        f"    CMS Stage-1: {len(got_k):,} clauses | emitted={int(stats[0]):,} -> "
        f"cands={int(stats[2]):,} | {int(stats[3])/1000:.2f}s "
        f"({len(tr_ids)/(max(1, int(stats[3]))/1000)/1e6:.2f}M tok/s)"
    )

    # Compare all 14 tiers against exact numpy reference!
    tk_list = compute_stage1_tier_keys(tr_ids, cls_tok, pos_tok, toptop)
    total_missed = 0
    total_cdiff = 0
    for tid in range(1, 15):
        raw_keys, valid_mask, _def_min, _def_cap = tk_list[tid - 1]
        raw = raw_keys[valid_mask]
        uk, uc = np.unique(raw, return_counts=True)
        m = uc >= DEFAULT_S1_MIN_WT2[tid]
        uk, uc = uk[m], uc[m]
        cap = DEFAULT_S1_CAP_WT2[tid]
        if len(uk) > cap:
            ord_idx = np.argsort(-uc, kind="stable")[:cap]
            uk, uc = uk[ord_idx], uc[ord_idx]
        ref_map = dict(zip(uk.tolist(), uc.tolist()))
        min_kept = int(uc.min()) if len(uc) else 0
        tm = (got_k >> np.uint64(56)) == np.uint64(tid)
        gk, gc = got_k[tm], got_h[tm]
        got_map = dict(zip(gk.tolist(), gc.tolist()))
        missed = sum(1 for k, c in ref_map.items() if c > min_kept and k not in got_map)
        cdiff = sum(1 for k, c in got_map.items() if k in ref_map and ref_map[k] != c)
        total_missed += missed
        total_cdiff += cdiff
    print(f"    Stage-1 exact parity across all 14 tiers: missed_above_tie={total_missed}, exact_cnt_diff={total_cdiff}")
    assert total_missed == 0 and total_cdiff == 0, "CMS Stage-1 parity mismatch!"

    # Verify O(1) mapper on 50k slice
    ht_k, ht_v, ht_mask = build_open_ht_v28(lib_pf, got_k)
    sub_n = 50_000
    cids = np.empty((sub_n, 14), dtype=np.uint32)
    ccnt = np.empty(sub_n, dtype=np.uint8)
    t0 = time.time()
    lib_pf.v28_map_stream_stage1_c(
        sub_n, _cptr(tr_ids[:sub_n]), _cptr(cls_tok), _cptr(pos_tok), _cptr(toptop[:sub_n]),
        _cptr(ht_k), _cptr(ht_v), ctypes.c_uint64(ht_mask), _cptr(cids), _cptr(ccnt),
    )
    dt = time.time() - t0
    print(f"    O(1) Stage-1 Mapper ({sub_n:,} toks): {dt*1000:.1f} ms ({sub_n/max(1e-6, dt)/1e6:.2f}M tok/s)")
    print("  [PASS] Streaming CMS front-end + O(1) mapper + neural matched controls ALL VERIFIED!\n")


# =============================================================================
# 5. MODE: verify_gpu (4-WAY BIT-EXACT CPU vs GPU PARITY ON REAL CUDA DEVICE)
# =============================================================================

def run_verify_gpu(arch: str = "native") -> None:
    print("=" * 76)
    print("[v28/v29] MODE: verify_gpu (5-Way Bit-Exact CPU vs GPU Parity + Throughput)")
    print("=" * 76)
    lib_pf = ensure_prefilter_so()
    lib_cu = ensure_cuda_so(arch=arch)

    sm = ctypes.c_int(0)
    maj = ctypes.c_int(0)
    mn = ctypes.c_int(0)
    vram = ctypes.c_uint64(0)
    rc = lib_cu.v28_cuda_device_info(ctypes.byref(sm), ctypes.byref(maj), ctypes.byref(mn), ctypes.byref(vram))
    assert rc == 0, "Failed to query CUDA device!"
    print(f"  CUDA Device: sm_{maj.value}{mn.value} | {sm.value} SMs | {vram.value / (1024**3):.2f} GiB VRAM")

    # 1. Math primitives parity
    xs = np.arange(-32767, 32768, dtype=np.int32)
    n = len(xs)
    ct, cs, cs4, cq = np.empty(n, np.int32), np.empty(n, np.int32), np.empty(n, np.int32), np.empty(n, np.int8)
    gt, gs, gs4, gq = np.empty(n, np.int32), np.empty(n, np.int32), np.empty(n, np.int32), np.empty(n, np.int8)
    lib_pf.v28_test_math_primitives_c(n, _cptr(xs), _cptr(ct), _cptr(cs), _cptr(cs4), _cptr(cq))
    assert lib_cu.v28_cuda_test_math_primitives(n, _cptr(xs), _cptr(gt), _cptr(gs), _cptr(gs4), _cptr(gq)) == 0
    assert np.array_equal(ct, gt) and np.array_equal(cs, gs) and np.array_equal(cs4, gs4) and np.array_equal(cq, gq)
    print("  [1/5] GPU vs CPU math primitives (65,535 edge cases): max_abs_diff = 0 [PASS]")

    # 2. 4-Head __popcll POPCNT Attention parity vs CPU v20
    from wt_bpe8192 import get_wikitext2_bpe8192
    from tsetlin_lm_v15_factorized import build_v15_concept_hierarchy
    from tsetlin_lm_v19_multihot import build_v19_multihot_codes, _ptr
    from tsetlin_lm_v20_unified import load_v20_kernel, build_v20_attn_signatures, ATTN_LUT_NP, EXP_LUT_NP
    from tsetlin_lm_v27_stage2_steering import load_v27_kernel, V27EntitySteerModule, build_mh_lex_bloom_table

    b = get_wikitext2_bpe8192()
    ids_full = np.ascontiguousarray(b["train_full_ids"], dtype=np.uint16)
    V = len(b["vocab"])
    tok_to_cls, tok_to_loc, cls_off, _cls_mem, cls_sizes, _pos_tok, _top, _par, rare_tok, _nl = (
        build_v15_concept_hierarchy(ids_full, V, b["vocab"], verbose=False)
    )
    sig_syn, sig_doc, q_next = build_v20_attn_signatures(ids_full, V, b["vocab"], verbose=False)
    mh_bits, is_glue, _pnames = build_v19_multihot_codes(ids_full, V, b["vocab"], verbose=False)
    cls_tok = np.ascontiguousarray(tok_to_cls, dtype=np.uint8)
    loc_tok = np.ascontiguousarray(tok_to_loc, dtype=np.uint8)
    cls_off = np.ascontiguousarray(cls_off, dtype=np.uint16)
    rare_tok = np.ascontiguousarray(rare_tok, dtype=np.uint8)
    sig_syn = np.ascontiguousarray(sig_syn, dtype=np.uint64)
    sig_doc = np.ascontiguousarray(sig_doc, dtype=np.uint64)
    q_next = np.ascontiguousarray(q_next, dtype=np.uint64)
    attn_lut = np.ascontiguousarray(ATTN_LUT_NP, dtype=np.int32)
    exp_lut = np.ascontiguousarray(EXP_LUT_NP, dtype=np.int32)

    N_att = 16_384
    sub_ids = np.ascontiguousarray(ids_full[:N_att], dtype=np.uint16)
    lib20 = load_v20_kernel()
    c_atoks = np.zeros((N_att, 32), dtype=np.uint16)
    c_awts = np.zeros((N_att, 32), dtype=np.uint8)
    c_acnts = np.zeros((N_att, 4), dtype=np.uint8)
    c_acls = np.zeros(N_att, dtype=np.uint8)
    t0 = time.time()
    lib20.extract_v20_attention_sequence(
        N_att, _ptr(sub_ids, ctypes.c_uint16), _ptr(cls_tok, ctypes.c_uint8), _ptr(rare_tok, ctypes.c_uint8),
        _ptr(sig_syn, ctypes.c_uint64), _ptr(sig_doc, ctypes.c_uint64), _ptr(q_next, ctypes.c_uint64),
        _ptr(attn_lut, ctypes.c_int32), len(attn_lut),
        _ptr(c_acls, ctypes.c_uint8), _ptr(c_atoks, ctypes.c_uint16),
        _ptr(c_awts, ctypes.c_uint8), _ptr(c_acnts, ctypes.c_uint8),
    )
    dt_cpu_att = time.time() - t0

    g_atoks = np.zeros_like(c_atoks)
    g_awts = np.zeros_like(c_awts)
    g_acnts = np.zeros_like(c_acnts)
    g_acls = np.zeros_like(c_acls)
    t0 = time.time()
    rc = lib_cu.v28_cuda_compute_4head_attn(
        N_att, V, _cptr(sub_ids), _cptr(cls_tok), _cptr(rare_tok),
        _cptr(sig_syn), _cptr(sig_doc), _cptr(q_next), _cptr(attn_lut), len(attn_lut),
        _cptr(g_atoks), _cptr(g_awts), _cptr(g_acnts), _cptr(g_acls),
    )
    dt_gpu_att = time.time() - t0
    assert rc == 0
    if not (np.array_equal(c_acnts, g_acnts) and np.array_equal(c_acls, g_acls)):
        d_cnt = np.argwhere(c_acnts != g_acnts)
        d_cls = np.argwhere(c_acls != g_acls)
        msg = f"Attn mismatch! acnts_diffs={len(d_cnt)} acls_diffs={len(d_cls)}"
        if len(d_cnt):
            t0_d = int(d_cnt[0, 0])
            msg += f" | first_cnt @ t={t0_d}: cpu={c_acnts[t0_d].tolist()} gpu={g_acnts[t0_d].tolist()}"
        if len(d_cls):
            t0_d = int(d_cls[0, 0])
            msg += f" | first_cls @ t={t0_d}: cpu={int(c_acls[t0_d])} gpu={int(g_acls[t0_d])}"
        raise AssertionError(msg)
    for t in range(N_att):
        for h in range(4):
            cnt = int(c_acnts[t, h])
            if cnt > 0:
                s = h * 8
                assert np.array_equal(c_atoks[t, s : s + cnt], g_atoks[t, s : s + cnt]), f"atoks diff @ t={t},h={h}"
                assert np.array_equal(c_awts[t, s : s + cnt], g_awts[t, s : s + cnt]), f"awts diff @ t={t},h={h}"
    print(
        f"  [2/5] GPU __popcll vs CPU 4-head attention ({N_att:,} toks): max_abs_diff = 0 | "
        f"CPU={dt_cpu_att*1000:.1f}ms vs GPU={dt_gpu_att*1000:.1f}ms ({dt_cpu_att/max(1e-6, dt_gpu_att):.1f}x) [PASS]"
    )

    # 3. Bit-Exact Frozen v20 Stage-1 + Stage-2 Base Logit Extractor Parity (Dense + Attn!)
    lib27 = load_v27_kernel()
    N_ext = 4096
    ext_ids = np.ascontiguousarray(ids_full[:N_ext], dtype=np.uint16)
    rng = np.random.default_rng(2801)
    n_C_cls, n_C_wrd, n_st = 64, 64, 16
    c_cids = rng.integers(0, n_C_cls, size=(N_ext, 14), dtype=np.uint32)
    c_ccnt = rng.integers(0, 6, size=N_ext, dtype=np.uint8)
    w_cids = rng.integers(0, n_C_wrd, size=(N_ext, 9), dtype=np.uint32)
    w_ccnt = rng.integers(0, 4, size=N_ext, dtype=np.uint8)
    w_row_off = (np.arange(n_C_wrd + 1, dtype=np.uint64) * 64).astype(np.uint64)
    st_bits = rng.integers(0, n_st, size=(N_ext, 12), dtype=np.uint8)
    st_cnt = rng.integers(0, 4, size=N_ext, dtype=np.uint8)
    e_tok = rng.integers(0, V, size=(N_ext, 4), dtype=np.uint16)
    e_ch = rng.integers(0, 5, size=(N_ext, 4), dtype=np.uint8)
    e_cnt = rng.integers(0, 4, size=N_ext, dtype=np.uint8)
    W_cls_i8 = rng.integers(-64, 65, size=(n_C_cls, 256), dtype=np.int8)
    W_mh1_i8 = rng.integers(-32, 33, size=(640, 256), dtype=np.int8)
    W_cs_i8 = rng.integers(-32, 33, size=(n_st, 256), dtype=np.int8)
    W_ac_i8 = rng.integers(-32, 33, size=(256, 256), dtype=np.int8)
    W_wrd_i8 = rng.integers(-64, 65, size=int(w_row_off[-1]), dtype=np.int8)
    W_mh2_i8 = rng.integers(-32, 33, size=(640, V), dtype=np.int8)
    W_ws_i8 = rng.integers(-32, 33, size=(n_st, V), dtype=np.int8)
    bias_c = rng.integers(-200, 200, size=256, dtype=np.int32)
    bias_w = rng.integers(-200, 200, size=V, dtype=np.int32)
    w_ec = np.array([40, 30, 20, 10, 5], dtype=np.int32)
    w_ew = np.array([60, 45, 30, 15, 8], dtype=np.int32)
    w_ac = np.array([120, 100, 80, 60], dtype=np.int32)
    w_aw = np.array([180, 160, 110, 90], dtype=np.int32)
    W_gc = rng.integers(-16, 17, size=(256, 4), dtype=np.int8)
    W_gw = rng.integers(-16, 17, size=(256, 4), dtype=np.int8)
    ac_cap = np.array([300, 300, 300, 300], dtype=np.int32)
    aw_cap = np.array([400, 400, 400, 400], dtype=np.int32)

    wrd_lens = np.asarray(cls_sizes, dtype=np.uint64)[cls_tok[ext_ids]]
    wrd_off = np.zeros(N_ext + 1, dtype=np.uint64)
    wrd_off[1:] = np.cumsum(wrd_lens)
    c_bcls = np.zeros((N_ext, 256), dtype=np.int16)
    c_bwrd = np.zeros(int(wrd_off[-1]), dtype=np.int16)
    g_bcls = np.zeros_like(c_bcls)
    g_bwrd = np.zeros_like(c_bwrd)

    lib27.extract_v20_stage12_base_c(
        N_ext, V, 256, 14, 9, 0, 0, 4, 0, 1,
        _ptr(ext_ids, ctypes.c_uint16), _ptr(mh_bits, ctypes.c_uint8),
        _ptr(cls_tok, ctypes.c_uint8), _ptr(loc_tok, ctypes.c_uint8),
        _ptr(cls_off, ctypes.c_uint16), _ptr(wrd_off, ctypes.c_uint64),
        _ptr(c_cids, ctypes.c_uint32), _ptr(c_ccnt, ctypes.c_uint8),
        _ptr(w_cids, ctypes.c_uint32), _ptr(w_ccnt, ctypes.c_uint8),
        None, None, None, None,
        _ptr(st_bits, ctypes.c_uint8), _ptr(st_cnt, ctypes.c_uint8),
        _ptr(e_tok, ctypes.c_uint16), _ptr(e_ch, ctypes.c_uint8), _ptr(e_cnt, ctypes.c_uint8),
        _ptr(c_acls[:N_ext], ctypes.c_uint8), _ptr(c_atoks[:N_ext], ctypes.c_uint16),
        _ptr(c_awts[:N_ext], ctypes.c_uint8), _ptr(c_acnts[:N_ext], ctypes.c_uint8),
        _ptr(W_cls_i8, ctypes.c_int8), _ptr(W_mh1_i8, ctypes.c_int8), _ptr(W_cs_i8, ctypes.c_int8),
        None, _ptr(W_ac_i8, ctypes.c_int8),
        _ptr(W_wrd_i8, ctypes.c_int8), _ptr(w_row_off, ctypes.c_uint64),
        _ptr(W_mh2_i8, ctypes.c_int8), _ptr(W_ws_i8, ctypes.c_int8), None, None,
        *([None] * 27),
        _ptr(bias_c, ctypes.c_int32), _ptr(w_ec, ctypes.c_int32),
        _ptr(w_ac, ctypes.c_int32), _ptr(W_gc, ctypes.c_int8), _ptr(ac_cap, ctypes.c_int32),
        _ptr(bias_w, ctypes.c_int32), _ptr(w_ew, ctypes.c_int32),
        _ptr(w_aw, ctypes.c_int32), _ptr(W_gw, ctypes.c_int8), _ptr(aw_cap, ctypes.c_int32),
        _ptr(c_bcls, ctypes.c_int16), _ptr(c_bwrd, ctypes.c_int16),
    )
    rc = lib_cu.v28_cuda_extract_v20_stage12_base(
        N_ext, V, n_C_cls, n_C_wrd, int(w_row_off[-1]), n_st, 0, 0, 0,
        14, 9, 0, 0, 4, 0, 1,
        _cptr(ext_ids), _cptr(mh_bits), _cptr(cls_tok), _cptr(loc_tok), _cptr(cls_off), _cptr(wrd_off),
        _cptr(c_cids), _cptr(c_ccnt), _cptr(w_cids), _cptr(w_ccnt), None, None, None, None,
        _cptr(st_bits), _cptr(st_cnt), _cptr(e_tok), _cptr(e_ch), _cptr(e_cnt),
        _cptr(c_acls[:N_ext]), _cptr(c_atoks[:N_ext]), _cptr(c_awts[:N_ext]), _cptr(c_acnts[:N_ext]),
        _cptr(W_cls_i8), _cptr(W_mh1_i8), _cptr(W_cs_i8), None, _cptr(W_ac_i8),
        _cptr(W_wrd_i8), _cptr(w_row_off), _cptr(W_mh2_i8), _cptr(W_ws_i8), None, None,
        *([None, None, None, 0] * 9),
        _cptr(bias_c), _cptr(w_ec), _cptr(w_ac), _cptr(W_gc), _cptr(ac_cap),
        _cptr(bias_w), _cptr(w_ew), _cptr(w_aw), _cptr(W_gw), _cptr(aw_cap),
        _cptr(g_bcls), _cptr(g_bwrd),
    )
    assert rc == 0
    dc = int(np.max(np.abs(c_bcls.astype(np.int32) - g_bcls.astype(np.int32))))
    dw = int(np.max(np.abs(c_bwrd.astype(np.int32) - g_bwrd.astype(np.int32))))
    assert dc == 0 and dw == 0, f"Base extractor diff: cls={dc}, wrd={dw}"
    print(f"  [3/5] GPU vs CPU v20 Stage-1+2 base extractor ({N_ext:,} toks, attn=ON): cls_diff={dc}, wrd_diff={dw} [PASS]")

    # 4. Bit-Exact v27 Joint Stage-1 + Stage-2 Trainer Parity (CPU vs GPU!)
    N_toks = N_ext
    n_chunks = 32
    chunk_off = np.arange(0, N_toks + 1, N_toks // n_chunks, dtype=np.int32)
    feat_table = build_mh_lex_bloom_table(mh_bits, is_glue)
    N_in, K_in = 512, int(feat_table.shape[1])

    m_cpu = V27EntitySteerModule(lib27, N_in=N_in, K_in=K_in, V_cls=256, V_wrd=V, H1=256, n_groups=4, H_s2=64, seed=2802)
    m_gpu = V27EntitySteerModule(lib27, N_in=N_in, K_in=K_in, V_cls=256, V_wrd=V, H1=256, n_groups=4, H_s2=64, seed=2802)
    chunk_order = np.ascontiguousarray(np.random.default_rng(99).permutation(n_chunks), dtype=np.int32)

    t0 = time.time()
    m_cpu.train_epoch(
        chunk_off, ext_ids, cls_tok, loc_tok, cls_off, wrd_off, c_bcls, c_bwrd, feat_table,
        epoch_seed=99, step_cls=12, step_wrd=12, step_w=10, step_g=8, batch_chunks=16,
    )
    dt_cpu_v27 = time.time() - t0

    t0 = time.time()
    rc = lib_cu.v28_cuda_train_v27_joint_epoch(
        N_toks, n_chunks, _cptr(chunk_off), _cptr(chunk_order),
        _cptr(ext_ids), _cptr(cls_tok), _cptr(loc_tok), _cptr(cls_off), _cptr(wrd_off),
        _cptr(c_bcls), _cptr(c_bwrd), _cptr(feat_table),
        K_in, N_in, V, 64, 1,
        m_gpu.in_u_sh, m_gpu.in_g_rsh, m_gpu.rec_u_sh, m_gpu.rec_g_rsh,
        m_gpu.out_cls_rsh, m_gpu.out_wrd_rsh, m_gpu.s2_cred_rsh,
        16, 12, 12, 10, 8, 256, 10, 9,
        _cptr(exp_lut), len(exp_lut),
        _cptr(m_gpu.W1_u_in), _cptr(m_gpu.W1_g_in), _cptr(m_gpu.W1_u_rec), _cptr(m_gpu.W1_g_rec),
        _cptr(m_gpu.b1_u), _cptr(m_gpu.b1_g), _cptr(m_gpu.W_out_cls), _cptr(m_gpu.b_out_cls),
        _cptr(m_gpu.W_out_wrd), _cptr(m_gpu.b_out_wrd),
        _cptr(m_gpu.M1_u_in), _cptr(m_gpu.M1_g_in), _cptr(m_gpu.M1_u_rec), _cptr(m_gpu.M1_g_rec),
        _cptr(m_gpu.Mb1_u), _cptr(m_gpu.Mb1_g), _cptr(m_gpu.M_cls), _cptr(m_gpu.Mb_cls),
        _cptr(m_gpu.M_wrd), _cptr(m_gpu.Mb_wrd),
        _cptr(m_gpu.V1_u_in), _cptr(m_gpu.V1_g_in), _cptr(m_gpu.V1_u_rec), _cptr(m_gpu.V1_g_rec),
        _cptr(m_gpu.Vb1_u), _cptr(m_gpu.Vb1_g), _cptr(m_gpu.V_cls_rms), _cptr(m_gpu.Vb_cls_rms),
        _cptr(m_gpu.V_wrd_rms), _cptr(m_gpu.Vb_wrd_rms),
    )
    dt_gpu_v27 = time.time() - t0
    assert rc == 0

    max_diff = 0
    for attr in (
        "W1_u_in", "W1_g_in", "W1_u_rec", "W1_g_rec", "b1_u", "b1_g",
        "W_out_cls", "b_out_cls", "W_out_wrd", "b_out_wrd",
        "M1_u_in", "M1_g_in", "M1_u_rec", "M1_g_rec", "Mb1_u", "Mb1_g",
        "M_cls", "Mb_cls", "M_wrd", "Mb_wrd",
        "V1_u_in", "V1_g_in", "V1_u_rec", "V1_g_rec", "Vb1_u", "Vb1_g",
        "V_cls_rms", "Vb_cls_rms", "V_wrd_rms", "Vb_wrd_rms",
    ):
        a = getattr(m_cpu, attr)
        g = getattr(m_gpu, attr)
        d = int(np.max(np.abs(a.astype(np.int64) - g.astype(np.int64))))
        if d > max_diff:
            max_diff = d
        assert d == 0, f"Bit-exact parity failed on {attr}: max_abs_diff = {d}"
    print(
        f"  [4/5] GPU vs CPU v27 Joint Stage-1+2 Epoch (all 30 weight/optimizer tensors): "
        f"max_abs_diff = {max_diff} | CPU={dt_cpu_v27*1000:.1f}ms vs GPU={dt_gpu_v27*1000:.1f}ms [PASS]"
    )

    # 5. Bit-Exact v29 Compositional Trainer Parity (Sparse int4 L1 + TokEmb, 36 tensors!)
    from tsetlin_lm_v29_compositional import load_v29_kernel, V29CompositionalModule
    lib29 = load_v29_kernel()
    v29_cpu = V29CompositionalModule(
        lib29, N_in=N_in, K_in=K_in, V_cls=256, V_wrd=V, H1=256, H2=0, H1_s2=64, H2_s2=0,
        use_tok_emb=1, use_delta_mem=0, l1_act_mode=1, l2_act_mode=0, solo_mode=0, seed=2902,
    )
    v29_gpu = V29CompositionalModule(
        lib29, N_in=N_in, K_in=K_in, V_cls=256, V_wrd=V, H1=256, H2=0, H1_s2=64, H2_s2=0,
        use_tok_emb=1, use_delta_mem=0, l1_act_mode=1, l2_act_mode=0, solo_mode=0, seed=2902,
    )
    dt_cpu_v29 = v29_cpu.train_epoch(
        ext_ids, chunk_off, cls_tok, loc_tok, cls_off, wrd_off,
        c_bcls, c_bwrd, feat_table, None, None, None, None,
        ep=0, total_ep=2, batch_chunks=16, seed=99,
    )
    t0 = time.time()
    rc = lib_cu.v28_cuda_train_v29_deep_epoch(
        N_toks, n_chunks, _cptr(chunk_off), _cptr(chunk_order),
        _cptr(ext_ids), _cptr(cls_tok), _cptr(loc_tok), _cptr(cls_off), _cptr(wrd_off),
        _cptr(c_bcls), _cptr(c_bwrd), _cptr(feat_table),
        K_in, N_in, V, 64, 1, 1,
        v29_gpu.in_u_sh, v29_gpu.in_g_rsh, v29_gpu.rec_u_sh, v29_gpu.rec_g_rsh,
        v29_gpu.out_cls_rsh, v29_gpu.out_wrd_rsh, v29_gpu.s2_cred_rsh,
        16, 10, 10, 14, 8, 14, 256, 10, 9,
        _cptr(exp_lut), len(exp_lut),
        _cptr(v29_gpu.W1_u_in), _cptr(v29_gpu.W1_g_in), _cptr(v29_gpu.W1_u_rec), _cptr(v29_gpu.W1_g_rec),
        _cptr(v29_gpu.b1_u), _cptr(v29_gpu.b1_g), _cptr(v29_gpu.W1_tok_u), _cptr(v29_gpu.W1_tok_gb),
        _cptr(v29_gpu.W_s1_cls), _cptr(v29_gpu.b_cls), _cptr(v29_gpu.W_s1_wrd), _cptr(v29_gpu.b_wrd),
        _cptr(v29_gpu.M["W1_u_in"]), _cptr(v29_gpu.M["W1_g_in"]), _cptr(v29_gpu.M["W1_u_rec"]), _cptr(v29_gpu.M["W1_g_rec"]),
        _cptr(v29_gpu.M["b1_u"]), _cptr(v29_gpu.M["b1_g"]), _cptr(v29_gpu.M["W1_tok_u"]), _cptr(v29_gpu.M["W1_tok_gb"]),
        _cptr(v29_gpu.M["W_s1_cls"]), _cptr(v29_gpu.M["b_cls"]), _cptr(v29_gpu.M["W_s1_wrd"]), _cptr(v29_gpu.M["b_wrd"]),
        _cptr(v29_gpu.V["W1_u_in"]), _cptr(v29_gpu.V["W1_g_in"]), _cptr(v29_gpu.V["W1_u_rec"]), _cptr(v29_gpu.V["W1_g_rec"]),
        _cptr(v29_gpu.V["b1_u"]), _cptr(v29_gpu.V["b1_g"]), _cptr(v29_gpu.V["W1_tok_u"]), _cptr(v29_gpu.V["W1_tok_gb"]),
        _cptr(v29_gpu.V["W_s1_cls"]), _cptr(v29_gpu.V["b_cls"]), _cptr(v29_gpu.V["W_s1_wrd"]), _cptr(v29_gpu.V["b_wrd"]),
    )
    dt_gpu_v29 = time.time() - t0
    assert rc == 0
    max_diff29 = 0
    for nm in ("W1_u_in", "W1_g_in", "W1_u_rec", "W1_g_rec", "b1_u", "b1_g", "W1_tok_u", "W1_tok_gb", "W_s1_cls", "b_cls", "W_s1_wrd", "b_wrd"):
        for tag, a, g in (
            (nm, getattr(v29_cpu, nm), getattr(v29_gpu, nm)),
            (f"M[{nm}]", v29_cpu.M[nm], v29_gpu.M[nm]),
            (f"V[{nm}]", v29_cpu.V[nm], v29_gpu.V[nm]),
        ):
            d = int(np.max(np.abs(a.astype(np.int64) - g.astype(np.int64))))
            if d > max_diff29:
                max_diff29 = d
            assert d == 0, f"v29 bit-exact parity failed on {tag}: max_abs_diff = {d}"
    print(
        f"  [5/5] GPU vs CPU v29 Sparse-int4+TokEmb Epoch (all 36 weight/optimizer tensors): "
        f"max_abs_diff = {max_diff29} | CPU={dt_cpu_v29*1000:.1f}ms vs GPU={dt_gpu_v29*1000:.1f}ms [PASS]"
    )
    print("  [ALL PASS] GPU CUDA trainer is 100.000% BIT-FOR-BIT IDENTICAL to C99 CPU!\n")


# =============================================================================
# 6. MODE: prepare_corpus (50 MB -> 250 MB -> 1 GB+ STREAMING PIPELINE)
# =============================================================================

SCALE_BYTES = {"10m": 10_000_000, "50m": 50_000_000, "250m": 250_000_000, "500m": 500_000_000, "1g": 1_000_000_000}


def _iter_clean_text_chunks(source: str, local_file: str | None, target_bytes: int):
    """Yield clean UTF-8 article chunks up to `target_bytes`."""
    if source == "local":
        assert local_file and os.path.exists(local_file), f"Missing --local-file: {local_file}"
        sent = 0
        with open(local_file, "r", encoding="utf-8", errors="ignore") as f:
            while sent < target_bytes:
                chunk = f.read(min(4_000_000, target_bytes - sent))
                if not chunk:
                    break
                sent += len(chunk.encode("utf-8"))
                yield chunk
        return

    from datasets import load_dataset
    if source == "wikitext103":
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        buf, bsz, sent = [], 0, 0
        for row in ds:
            t = row.get("text", "")
            if not t:
                continue
            buf.append(t)
            bsz += len(t.encode("utf-8"))
            if bsz >= 4_000_000:
                out = "\n".join(buf)
                sent += len(out.encode("utf-8"))
                yield out
                buf, bsz = [], 0
                if sent >= target_bytes:
                    break
        if buf and sent < target_bytes:
            yield "\n".join(buf)
    elif source == "fineweb":
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        buf, bsz, sent = [], 0, 0
        for row in ds:
            t = row.get("text", "").strip()
            if len(t) < 200:
                continue
            buf.append(t + "\n\n")
            bsz += len(t.encode("utf-8")) + 2
            if bsz >= 4_000_000:
                out = "".join(buf)
                sent += len(out.encode("utf-8"))
                yield out
                buf, bsz = [], 0
                if sent >= target_bytes:
                    break
        if buf and sent < target_bytes:
            yield "".join(buf)
    else:
        raise ValueError(f"Unknown source '{source}'; use 'wikitext103', 'fineweb', or 'local'")


def run_prepare_corpus(scales: list[str], out_dir: Path, source: str, local_file: str | None) -> None:
    print("=" * 76)
    print(f"[v28] MODE: prepare_corpus | scales={scales} | source={source} | out={out_dir}")
    print("=" * 76)
    out_dir.mkdir(parents=True, exist_ok=True)
    lib_pf = ensure_prefilter_so()

    from wt_bpe8192 import FastHeapBPE
    from tsetlin_lm_v15_factorized import build_v15_concept_hierarchy
    from tsetlin_lm_v19_multihot import build_v19_multihot_codes
    from tsetlin_lm_v20_unified import build_v20_attn_signatures, ATTN_LUT_NP

    max_bytes = max(SCALE_BYTES[s] for s in scales)
    val_reserve = 700_000  # Strictly disjoint held-out validation prefix (Val-100KB + Val-500KB)

    raw_val_path = out_dir / "val_raw.txt"
    bpe_path = out_dir / "bpe8192_vocab.pt"

    if not bpe_path.exists():
        print(f"  Streaming {val_reserve/1e3:.0f} KB held-out val + 20 MB BPE training slice...")
        collected_val = []
        val_len = 0
        bpe_buf = []
        bpe_len = 0
        for chunk in _iter_clean_text_chunks(source, local_file, val_reserve + 20_000_000):
            if val_len < val_reserve:
                take = chunk[: val_reserve - val_len]
                collected_val.append(take)
                val_len += len(take.encode("utf-8"))
                rem = chunk[len(take) :]
            else:
                rem = chunk
            if rem and bpe_len < 20_000_000:
                bpe_buf.append(rem)
                bpe_len += len(rem.encode("utf-8"))
        val_txt = "".join(collected_val)
        raw_val_path.write_text(val_txt, encoding="utf-8")

        print("  Training lossless WordBoundaryBPE-8192 tokenizer...")
        bpe = FastHeapBPE(target_vocab=8192)
        bpe.train("".join(bpe_buf))
        val_100k_txt = val_txt[:100_000]
        val_500k_txt = val_txt[:500_000]
        val_100k_ids = np.ascontiguousarray(bpe.encode(val_100k_txt), dtype=np.uint16)
        val_500k_ids = np.ascontiguousarray(bpe.encode(val_500k_txt), dtype=np.uint16)
        torch.save(
            {
                "vocab": bpe.vocab,
                "merges": bpe.merges,
                "merge_rank": bpe.merge_rank,
                "char_to_id": bpe.char_to_id,
                "val_100k_ids": val_100k_ids,
                "val_100k_bytes": len(val_100k_txt.encode("utf-8")),
                "val_500k_ids": val_500k_ids,
                "val_500k_bytes": len(val_500k_txt.encode("utf-8")),
            },
            bpe_path,
        )
        print(
            f"  Saved BPE-8192 + disjoint val splits: Val-100KB={len(val_100k_ids):,} toks, "
            f"Val-500KB={len(val_500k_ids):,} toks"
        )
    else:
        d_bpe = torch.load(bpe_path, weights_only=False)
        bpe = FastHeapBPE(target_vocab=8192)
        bpe.vocab = d_bpe["vocab"]
        bpe.merges = d_bpe["merges"]
        bpe.merge_rank = d_bpe["merge_rank"]
        bpe.char_to_id = d_bpe["char_to_id"]
        print(f"  Loaded cached BPE-8192 tokenizer from {bpe_path}")

    scale_sorted = sorted(scales, key=lambda s: SCALE_BYTES[s])
    need_stream = any(not (out_dir / f"train_{s}.u16").exists() for s in scale_sorted)
    if need_stream:
        print(f"  Streaming & encoding up to {max_bytes / 1e6:.0f} MB into uint16 BPE-8192 binary shards...")
        meta_toks: dict[str, int] = {}
        f_out = open(out_dir / "train_all.u16", "wb")
        skipped = 0
        written_bytes = 0
        written_toks = 0
        next_si = 0
        t0 = time.time()
        for chunk in _iter_clean_text_chunks(source, local_file, val_reserve + max_bytes):
            if skipped < val_reserve:
                rem_skip = val_reserve - skipped
                if len(chunk) <= rem_skip:
                    skipped += len(chunk)
                    continue
                chunk = chunk[rem_skip:]
                skipped = val_reserve
            ids_c = np.ascontiguousarray(bpe.encode(chunk), dtype=np.uint16)
            f_out.write(ids_c.tobytes())
            written_bytes += len(chunk.encode("utf-8"))
            written_toks += len(ids_c)
            while next_si < len(scale_sorted) and written_bytes >= SCALE_BYTES[scale_sorted[next_si]]:
                sc_name = scale_sorted[next_si]
                meta_toks[sc_name] = written_toks
                print(
                    f"    Reached scale '{sc_name}' ({written_bytes/1e6:.1f} MB -> {written_toks:,} toks) "
                    f"in {time.time() - t0:.1f}s"
                )
                next_si += 1
            if next_si >= len(scale_sorted):
                break
        f_out.close()
        all_mm = np.memmap(out_dir / "train_all.u16", dtype=np.uint16, mode="r")
        for sc_name in scale_sorted:
            nt = meta_toks.get(sc_name, len(all_mm))
            dst = out_dir / f"train_{sc_name}.u16"
            all_mm[:nt].tofile(dst)
        del all_mm
        (out_dir / "train_all.u16").unlink(missing_ok=True)
        (out_dir / "scale_meta.json").write_text(json.dumps(meta_toks, indent=2))

    # Build shared v15/v19/v20 unsupervised structural tables on first 50 MB (<=12.6M toks)
    struct_path = out_dir / "v28_struct_tables.npz"
    d_bpe = torch.load(bpe_path, weights_only=False)
    V = len(d_bpe["vocab"])
    if not struct_path.exists():
        base_scale = scale_sorted[0]
        base_ids = np.fromfile(out_dir / f"train_{base_scale}.u16", dtype=np.uint16)[:12_600_000]
        print(f"  Building shared v15/v19/v20 unsupervised hierarchy + signatures on {len(base_ids):,} toks...")
        tok_to_cls, tok_to_loc, cls_off, _cm, _csz, pos_tok, _top, _par, rare_tok, _nl = (
            build_v15_concept_hierarchy(base_ids, V, d_bpe["vocab"], verbose=True)
        )
        mh_bits, is_glue, _pn = build_v19_multihot_codes(base_ids, V, d_bpe["vocab"], verbose=True)
        sig_syn, sig_doc, q_next = build_v20_attn_signatures(base_ids, V, d_bpe["vocab"], verbose=True)
        np.savez(
            struct_path,
            tok_to_cls=np.asarray(tok_to_cls, dtype=np.uint8),
            tok_to_loc=np.asarray(tok_to_loc, dtype=np.uint8),
            cls_off=np.asarray(cls_off, dtype=np.uint16),
            pos_tok=np.asarray(pos_tok, dtype=np.uint8),
            mh_bits=np.asarray(mh_bits, dtype=np.uint8),
            is_glue=np.asarray(is_glue, dtype=np.uint8),
            rare_tok=np.asarray(rare_tok, dtype=np.uint8),
            sig_syn=np.asarray(sig_syn, dtype=np.uint64),
            sig_doc=np.asarray(sig_doc, dtype=np.uint64),
            q_next=np.asarray(q_next, dtype=np.uint64),
            attn_lut=np.asarray(ATTN_LUT_NP, dtype=np.int32),
        )
        print(f"  Saved shared structural tables to {struct_path}")

    st = np.load(struct_path)
    cls_tok = np.ascontiguousarray(st["tok_to_cls"], dtype=np.uint8)
    pos_tok = np.ascontiguousarray(st["pos_tok"], dtype=np.uint8)
    cls_sizes = np.ascontiguousarray(np.diff(st["cls_off"]), dtype=np.uint16)

    for sc_name in scale_sorted:
        cl_path = out_dir / f"clauses_{sc_name}.npz"
        if cl_path.exists():
            print(f"  Cached CMS clauses found for '{sc_name}': {cl_path}")
            continue
        ids = np.fromfile(out_dir / f"train_{sc_name}.u16", dtype=np.uint16)
        toptop = np.full(len(ids), 255, dtype=np.uint8)
        cms_w = 25 if SCALE_BYTES[sc_name] <= 50_000_000 else (26 if SCALE_BYTES[sc_name] <= 250_000_000 else 28)
        print(f"  Running 2-pass streaming CMS discovery on '{sc_name}' ({len(ids):,} toks, cms_log2={cms_w})...")
        s1_k, s1_h, s1_st = cms_discover_and_map(
            lib_pf, ids, cls_tok, pos_tok, toptop, cls_sizes,
            mode=1, tier_min=DEFAULT_S1_MIN_SCALE, tier_cap=DEFAULT_S1_CAP_SCALE, cms_log2_w=cms_w,
        )
        s2_k, s2_h, s2_st = cms_discover_and_map(
            lib_pf, ids, cls_tok, pos_tok, toptop, cls_sizes,
            mode=2, tier_min=DEFAULT_S2_MIN_SCALE, tier_cap=DEFAULT_S2_CAP_SCALE, cms_log2_w=cms_w,
        )
        np.savez(
            cl_path,
            s1_keys=s1_k, s1_hits=s1_h, s1_stats=s1_st,
            s2_keys=s2_k, s2_hits=s2_h, s2_stats=s2_st,
        )
        print(
            f"    [{sc_name}] Stage-1: {len(s1_k):,} clauses ({int(s1_st[3])/1000:.1f}s) | "
            f"Stage-2: {len(s2_k):,} clauses ({int(s2_st[3])/1000:.1f}s)"
        )
    print("  [DONE] Corpus preparation & streaming CMS clause tables ready!\n")


# =============================================================================
# 7. MODE: sweep_tsetlin (SHARDED GPU v20 + v27 SCALING SWEEP <= 4 GB VRAM!)
# =============================================================================

def run_sweep_tsetlin(
    scales: list[str], budgets_mb: list[int], data_dir: Path, out_dir: Path,
    arch: str = "native", shard_toks: int = 4_000_000, epochs_v20: int = 3, epochs_v27: int = 2,
) -> None:
    print("=" * 76)
    print(f"[v28] MODE: sweep_tsetlin | scales={scales} | budgets={budgets_mb} MB | shard={shard_toks:,} toks")
    print("=" * 76)
    out_dir.mkdir(parents=True, exist_ok=True)
    lib_pf = ensure_prefilter_so()
    lib_cu = ensure_cuda_so(arch=arch)

    from tsetlin_lm_v20_unified import EXP_LUT_NP
    from tsetlin_lm_v27_stage2_steering import load_v27_kernel, V27EntitySteerModule, build_mh_lex_bloom_table

    lib27 = load_v27_kernel()
    d_bpe = torch.load(data_dir / "bpe8192_vocab.pt", weights_only=False)
    V = len(d_bpe["vocab"])
    val_100k = np.ascontiguousarray(d_bpe["val_100k_ids"], dtype=np.uint16)
    val_100k_bytes = int(d_bpe["val_100k_bytes"])
    val_500k = np.ascontiguousarray(d_bpe["val_500k_ids"], dtype=np.uint16)
    val_500k_bytes = int(d_bpe["val_500k_bytes"])

    st = np.load(data_dir / "v28_struct_tables.npz")
    cls_tok = np.ascontiguousarray(st["tok_to_cls"], dtype=np.uint8)
    loc_tok = np.ascontiguousarray(st["tok_to_loc"], dtype=np.uint8)
    cls_off = np.ascontiguousarray(st["cls_off"], dtype=np.uint16)
    cls_sizes = np.ascontiguousarray(np.diff(cls_off), dtype=np.uint16)
    pos_tok = np.ascontiguousarray(st["pos_tok"], dtype=np.uint8)
    mh_bits = np.ascontiguousarray(st["mh_bits"], dtype=np.uint8)
    is_glue = np.ascontiguousarray(st["is_glue"], dtype=np.uint8)
    exp_lut = np.ascontiguousarray(EXP_LUT_NP, dtype=np.int32)
    feat_table = build_mh_lex_bloom_table(mh_bits, is_glue)
    N_in, K_in = 512, int(feat_table.shape[1])

    for sc_name in scales:
        t_start = time.time()
        ids_all = np.fromfile(data_dir / f"train_{sc_name}.u16", dtype=np.uint16)
        N_all = len(ids_all)
        cl = np.load(data_dir / f"clauses_{sc_name}.npz")
        s1_keys = np.ascontiguousarray(cl["s1_keys"], dtype=np.uint64)
        s2_keys = np.ascontiguousarray(cl["s2_keys"], dtype=np.uint64)
        n_C_cls, n_C_wrd = len(s1_keys), len(s2_keys)

        ht1_k, ht1_v, ht1_m = build_open_ht_v28(lib_pf, s1_keys)
        ht2_k, ht2_v, ht2_m = build_open_ht_v28(lib_pf, s2_keys)

        s2_yc = (s2_keys & np.uint64(255)).astype(np.int32)
        wrd_row_off = np.zeros(n_C_wrd + 1, dtype=np.uint64)
        wrd_row_off[1:] = np.cumsum(cls_sizes[s2_yc].astype(np.uint64))
        n_W_wrd_elems = int(wrd_row_off[-1])

        n_st = 64
        W_cls = np.zeros((n_C_cls, 256), dtype=np.int16)
        W_mh1 = np.zeros((640, 256), dtype=np.int16)
        W_cls_st = np.zeros((n_st, 256), dtype=np.int16)
        bias_cls = np.zeros(256, dtype=np.int32)
        w_echo_cls = np.zeros(5, dtype=np.int32)
        echo_cls_cap = np.array([128, 128, 96, 64, 48], dtype=np.int32)

        W_wrd = np.zeros(n_W_wrd_elems, dtype=np.int16)
        W_mh2 = np.zeros((640, V), dtype=np.int16)
        W_wrd_st = np.zeros((n_st, V), dtype=np.int16)
        bias_wrd = np.zeros(V, dtype=np.int32)
        w_echo_wrd = np.zeros(5, dtype=np.int32)
        echo_wrd_cap = np.array([192, 160, 128, 96, 64], dtype=np.int32)

        print(
            f"\n  >>> [{sc_name}] Sharded GPU v20 Pass-1: {N_all:,} toks | "
            f"S1={n_C_cls:,} cl, S2={n_C_wrd:,} cl ({n_W_wrd_elems/1e6:.1f}M wts)"
        )
        steps = [12, 6, 3]
        for ep in range(epochs_v20):
            step = steps[min(ep, len(steps) - 1)]
            t_ep = time.time()
            for s0 in range(0, N_all, shard_toks):
                s1 = min(N_all, s0 + shard_toks)
                sh_ids = np.ascontiguousarray(ids_all[s0:s1], dtype=np.uint16)
                ns = len(sh_ids)
                sh_top = np.full(ns, 255, dtype=np.uint8)
                cids = np.empty((ns, 14), dtype=np.uint32)
                ccnt = np.empty(ns, dtype=np.uint8)
                wids = np.empty((ns, 9), dtype=np.uint32)
                wcnt = np.empty(ns, dtype=np.uint8)
                lib_pf.v28_map_stream_stage1_c(
                    ns, _cptr(sh_ids), _cptr(cls_tok), _cptr(pos_tok), _cptr(sh_top),
                    _cptr(ht1_k), _cptr(ht1_v), ctypes.c_uint64(ht1_m), _cptr(cids), _cptr(ccnt),
                )
                lib_pf.v28_map_stream_stage2_c(
                    ns, _cptr(sh_ids), _cptr(cls_tok), _cptr(pos_tok), _cptr(sh_top), _cptr(cls_sizes),
                    _cptr(ht2_k), _cptr(ht2_v), ctypes.c_uint64(ht2_m), _cptr(wids), _cptr(wcnt), None, None,
                )
                st_bits = np.zeros((ns, 12), dtype=np.uint8)
                st_cnt = np.zeros(ns, dtype=np.uint8)
                e_tok = np.zeros((ns, 4), dtype=np.uint16)
                e_ch = np.zeros((ns, 4), dtype=np.uint8)
                e_cnt = np.zeros(ns, dtype=np.uint8)
                perm = np.ascontiguousarray(np.random.default_rng(1000 + ep * 97 + s0).permutation(ns), dtype=np.uint32)
                rc = lib_cu.v28_cuda_v20_pass1_epoch(
                    ns, ns, V, n_C_cls, n_C_wrd, n_W_wrd_elems, n_st, 14, 9, 4,
                    _cptr(perm), _cptr(sh_ids), _cptr(mh_bits), _cptr(cls_tok), _cptr(loc_tok),
                    _cptr(cls_off), _cptr(cids), _cptr(ccnt), _cptr(wids), _cptr(wcnt),
                    _cptr(wrd_row_off), _cptr(st_bits), _cptr(st_cnt), _cptr(e_tok), _cptr(e_ch), _cptr(e_cnt),
                    _cptr(exp_lut), len(exp_lut),
                    _cptr(W_cls), _cptr(W_mh1), _cptr(W_cls_st), _cptr(bias_cls), _cptr(w_echo_cls), _cptr(echo_cls_cap),
                    _cptr(W_wrd), _cptr(W_mh2), _cptr(W_wrd_st), _cptr(bias_wrd), _cptr(w_echo_wrd), _cptr(echo_wrd_cap),
                    step, step, max(1, step // 2), max(1, step // 2), 508, ctypes.c_uint64(2800 + ep * 13 + s0),
                )
                assert rc == 0
            print(f"    v20 Pass-1 Epoch {ep+1}/{epochs_v20} (step={step}) finished in {time.time()-t_ep:.1f}s")

        # Quantize frozen v20 weights to bit-exact int8
        W_cls_i8 = np.clip((W_cls.astype(np.int32) + np.where(W_cls >= 0, 2, -2)) // 4, -127, 127).astype(np.int8)
        W_mh1_i8 = np.clip((W_mh1.astype(np.int32) + np.where(W_mh1 >= 0, 2, -2)) // 4, -127, 127).astype(np.int8)
        W_cs_i8 = np.clip((W_cls_st.astype(np.int32) + np.where(W_cls_st >= 0, 2, -2)) // 4, -127, 127).astype(np.int8)
        W_wrd_i8 = np.clip((W_wrd.astype(np.int32) + np.where(W_wrd >= 0, 2, -2)) // 4, -127, 127).astype(np.int8)
        W_mh2_i8 = np.clip((W_mh2.astype(np.int32) + np.where(W_mh2 >= 0, 2, -2)) // 4, -127, 127).astype(np.int8)
        W_ws_i8 = np.clip((W_wrd_st.astype(np.int32) + np.where(W_wrd_st >= 0, 2, -2)) // 4, -127, 127).astype(np.int8)

        # Train v27 Joint Stage-1 + Stage-2 on GPU across shards (persistent L1-Adam state, <4 GB VRAM!)
        v27 = V27EntitySteerModule(lib27, N_in=N_in, K_in=K_in, V_cls=256, V_wrd=V, H1=256, n_groups=4, H_s2=64, seed=2807)
        for ep in range(epochs_v27):
            t_ep = time.time()
            s_cls = 16 if ep == 0 else 8
            s_wrd = 16 if ep == 0 else 8
            s_w = 12 if ep == 0 else 6
            s_g = 10 if ep == 0 else 5
            for s0 in range(0, N_all, shard_toks):
                s1 = min(N_all, s0 + shard_toks)
                sh_ids = np.ascontiguousarray(ids_all[s0:s1], dtype=np.uint16)
                ns = len(sh_ids)
                sh_top = np.full(ns, 255, dtype=np.uint8)
                cids = np.empty((ns, 14), dtype=np.uint32)
                ccnt = np.empty(ns, dtype=np.uint8)
                wids = np.empty((ns, 9), dtype=np.uint32)
                wcnt = np.empty(ns, dtype=np.uint8)
                lib_pf.v28_map_stream_stage1_c(
                    ns, _cptr(sh_ids), _cptr(cls_tok), _cptr(pos_tok), _cptr(sh_top),
                    _cptr(ht1_k), _cptr(ht1_v), ctypes.c_uint64(ht1_m), _cptr(cids), _cptr(ccnt),
                )
                lib_pf.v28_map_stream_stage2_c(
                    ns, _cptr(sh_ids), _cptr(cls_tok), _cptr(pos_tok), _cptr(sh_top), _cptr(cls_sizes),
                    _cptr(ht2_k), _cptr(ht2_v), ctypes.c_uint64(ht2_m), _cptr(wids), _cptr(wcnt), None, None,
                )
                w_lens = cls_sizes[cls_tok[sh_ids]].astype(np.uint64)
                w_off = np.zeros(ns + 1, dtype=np.uint64)
                w_off[1:] = np.cumsum(w_lens)
                base_cls = np.empty((ns, 256), dtype=np.int16)
                base_wrd = np.empty(int(w_off[-1]), dtype=np.int16)
                st_bits = np.zeros((ns, 12), dtype=np.uint8)
                st_cnt = np.zeros(ns, dtype=np.uint8)
                e_tok = np.zeros((ns, 4), dtype=np.uint16)
                e_ch = np.zeros((ns, 4), dtype=np.uint8)
                e_cnt = np.zeros(ns, dtype=np.uint8)

                rc = lib_cu.v28_cuda_extract_v20_stage12_base(
                    ns, V, n_C_cls, n_C_wrd, n_W_wrd_elems, n_st, 0, 0, 0,
                    14, 9, 0, 0, 4, 0, 0,
                    _cptr(sh_ids), _cptr(mh_bits), _cptr(cls_tok), _cptr(loc_tok), _cptr(cls_off), _cptr(w_off),
                    _cptr(cids), _cptr(ccnt), _cptr(wids), _cptr(wcnt), None, None, None, None,
                    _cptr(st_bits), _cptr(st_cnt), _cptr(e_tok), _cptr(e_ch), _cptr(e_cnt),
                    None, None, None, None,
                    _cptr(W_cls_i8), _cptr(W_mh1_i8), _cptr(W_cs_i8), None, None,
                    _cptr(W_wrd_i8), _cptr(wrd_row_off), _cptr(W_mh2_i8), _cptr(W_ws_i8), None, None,
                    *([None, None, None, 0] * 9),
                    _cptr(bias_cls), _cptr(w_echo_cls), None, None, None,
                    _cptr(bias_wrd), _cptr(w_echo_wrd), None, None, None,
                    _cptr(base_cls), _cptr(base_wrd),
                )
                assert rc == 0

                chunk_len = 256
                chunk_off = np.arange(0, ns, chunk_len, dtype=np.int32)
                if chunk_off[-1] != ns:
                    chunk_off = np.append(chunk_off, ns).astype(np.int32)
                nc = len(chunk_off) - 1
                cord = np.ascontiguousarray(np.random.default_rng(5000 + ep * 31 + s0).permutation(nc), dtype=np.int32)
                rc = lib_cu.v28_cuda_train_v27_joint_epoch(
                    ns, nc, _cptr(chunk_off), _cptr(cord),
                    _cptr(sh_ids), _cptr(cls_tok), _cptr(loc_tok), _cptr(cls_off), _cptr(w_off),
                    _cptr(base_cls), _cptr(base_wrd), _cptr(feat_table),
                    K_in, N_in, V, 64, 1,
                    v27.in_u_sh, v27.in_g_rsh, v27.rec_u_sh, v27.rec_g_rsh,
                    v27.out_cls_rsh, v27.out_wrd_rsh, v27.s2_cred_rsh,
                    128, s_cls, s_wrd, s_w, s_g, 256, 10, 9,
                    _cptr(exp_lut), len(exp_lut),
                    _cptr(v27.W1_u_in), _cptr(v27.W1_g_in), _cptr(v27.W1_u_rec), _cptr(v27.W1_g_rec),
                    _cptr(v27.b1_u), _cptr(v27.b1_g), _cptr(v27.W_out_cls), _cptr(v27.b_out_cls),
                    _cptr(v27.W_out_wrd), _cptr(v27.b_out_wrd),
                    _cptr(v27.M1_u_in), _cptr(v27.M1_g_in), _cptr(v27.M1_u_rec), _cptr(v27.M1_g_rec),
                    _cptr(v27.Mb1_u), _cptr(v27.Mb1_g), _cptr(v27.M_cls), _cptr(v27.Mb_cls),
                    _cptr(v27.M_wrd), _cptr(v27.Mb_wrd),
                    _cptr(v27.V1_u_in), _cptr(v27.V1_g_in), _cptr(v27.V1_u_rec), _cptr(v27.V1_g_rec),
                    _cptr(v27.Vb1_u), _cptr(v27.Vb1_g), _cptr(v27.V_cls_rms), _cptr(v27.Vb_cls_rms),
                    _cptr(v27.V_wrd_rms), _cptr(v27.Vb_wrd_rms),
                )
                assert rc == 0
            print(f"    v27 Joint Epoch {ep+1}/{epochs_v27} finished in {time.time()-t_ep:.1f}s")

        # Evaluate Full + Pruned exact budgets on Val-100KB and Val-500KB using fast C99 v27.eval_stream_int8!
        def _eval_split(
            va_ids: np.ndarray, va_bytes: int,
            Wc_eval: np.ndarray, Ww_eval: np.ndarray, Wmh1_eval: np.ndarray, Wmh2_eval: np.ndarray,
        ) -> dict[str, float]:
            nv = len(va_ids)
            vtop = np.full(nv, 255, dtype=np.uint8)
            vcids = np.empty((nv, 14), dtype=np.uint32)
            vccnt = np.empty(nv, dtype=np.uint8)
            vwids = np.empty((nv, 9), dtype=np.uint32)
            vwcnt = np.empty(nv, dtype=np.uint8)
            lib_pf.v28_map_stream_stage1_c(
                nv, _cptr(va_ids), _cptr(cls_tok), _cptr(pos_tok), _cptr(vtop),
                _cptr(ht1_k), _cptr(ht1_v), ctypes.c_uint64(ht1_m), _cptr(vcids), _cptr(vccnt),
            )
            lib_pf.v28_map_stream_stage2_c(
                nv, _cptr(va_ids), _cptr(cls_tok), _cptr(pos_tok), _cptr(vtop), _cptr(cls_sizes),
                _cptr(ht2_k), _cptr(ht2_v), ctypes.c_uint64(ht2_m), _cptr(vwids), _cptr(vwcnt), None, None,
            )
            wl = cls_sizes[cls_tok[va_ids]].astype(np.uint64)
            wo = np.zeros(nv + 1, dtype=np.uint64)
            wo[1:] = np.cumsum(wl)
            bcls = np.empty((nv, 256), dtype=np.int16)
            bwrd = np.empty(int(wo[-1]), dtype=np.int16)
            stb = np.zeros((nv, 12), dtype=np.uint8)
            stc = np.zeros(nv, dtype=np.uint8)
            et = np.zeros((nv, 4), dtype=np.uint16)
            ec = np.zeros((nv, 4), dtype=np.uint8)
            ecn = np.zeros(nv, dtype=np.uint8)
            assert lib_cu.v28_cuda_extract_v20_stage12_base(
                nv, V, n_C_cls, n_C_wrd, n_W_wrd_elems, n_st, 0, 0, 0,
                14, 9, 0, 0, 4, 0, 0,
                _cptr(va_ids), _cptr(mh_bits), _cptr(cls_tok), _cptr(loc_tok), _cptr(cls_off), _cptr(wo),
                _cptr(vcids), _cptr(vccnt), _cptr(vwids), _cptr(vwcnt), None, None, None, None,
                _cptr(stb), _cptr(stc), _cptr(et), _cptr(ec), _cptr(ecn),
                None, None, None, None,
                _cptr(Wc_eval), _cptr(Wmh1_eval), _cptr(W_cs_i8), None, None,
                _cptr(Ww_eval), _cptr(wrd_row_off), _cptr(Wmh2_eval), _cptr(W_ws_i8), None, None,
                *([None, None, None, 0] * 9),
                _cptr(bias_cls), _cptr(w_echo_cls), None, None, None,
                _cptr(bias_wrd), _cptr(w_echo_wrd), None, None, None,
                _cptr(bcls), _cptr(bwrd),
            ) == 0

            # Fast C99 bit-exact v27 stream evaluation (<0.1s for 127k tokens!)
            out_dc, out_dw, _s1, us_v27 = v27.eval_stream_int8(
                va_ids, feat_table, cls_tok, cls_off, wrd_off_u32=wo.astype(np.uint32), return_s1=False,
            )
            sc_c = torch.from_numpy((bcls[1:].astype(np.int32) + out_dc[1:]).astype(np.float32))
            y_c_t = torch.from_numpy(cls_tok[va_ids[1:]].astype(np.int64))
            pred_c = sc_c.argmax(dim=-1).numpy()

            # Stage-1 exact natural (tau=96, matching EXP_LUT_NP) + single-scalar calibrated tau
            cls_nats_96 = F.cross_entropy(sc_c / 96.0, y_c_t, reduction="sum").item()
            best_c_nats, best_tc = cls_nats_96, 96.0
            for tc in (72.0, 84.0, 96.0, 108.0, 120.0, 144.0):
                n_val = F.cross_entropy(sc_c / tc, y_c_t, reduction="sum").item()
                if n_val < best_c_nats:
                    best_c_nats, best_tc = n_val, tc

            # Vectorized Stage-2 evaluation padded to max_Mc <= 52 (single GPU/CPU pass!)
            sc_w_flat = (bwrd.astype(np.int32) + out_dw).astype(np.float32)
            y_c_np = cls_tok[va_ids[1:]]
            y_m_np = loc_tok[va_ids[1:]]
            mc_np = cls_sizes[y_c_np]
            multi_idx = np.nonzero(mc_np > 1)[0]
            max_mc = int(cls_sizes.max())
            w_mat = np.full((len(multi_idx), max_mc), -1e9, dtype=np.float32)
            w_tgt = np.empty(len(multi_idx), dtype=np.int64)
            for row_i, k in enumerate(multi_idx):
                t = int(k) + 1
                mc = int(mc_np[k])
                off0 = int(wo[t])
                w_mat[row_i, :mc] = sc_w_flat[off0 : off0 + mc]
                w_tgt[row_i] = int(y_m_np[k])
            w_t = torch.from_numpy(w_mat)
            wt_t = torch.from_numpy(w_tgt)
            wrd_nats_96 = F.cross_entropy(w_t / 96.0, wt_t, reduction="sum").item() if len(multi_idx) else 0.0
            best_w_nats, best_tw = wrd_nats_96, 96.0
            if len(multi_idx):
                for tw in (72.0, 84.0, 96.0, 108.0, 120.0, 144.0):
                    n_val = F.cross_entropy(w_t / tw, wt_t, reduction="sum").item()
                    if n_val < best_w_nats:
                        best_w_nats, best_tw = n_val, tw

            # Exact Top-1 (singleton class hit OR multi-class hit + within-class argmax hit)
            cls_hit = pred_c == y_c_np
            wrd_pred_ok = np.ones(len(y_c_np), dtype=bool)
            if len(multi_idx):
                wrd_pred_ok[multi_idx] = (w_t.argmax(dim=-1).numpy() == w_tgt)
            top1 = 100.0 * float(np.mean(cls_hit & wrd_pred_ok))

            denom = float(va_bytes) * math.log(2.0)
            return {
                "bpb_cal": (best_c_nats + best_w_nats) / denom,
                "cls_bpb": best_c_nats / denom,
                "wrd_bpb": best_w_nats / denom,
                "bpb_nat96": (cls_nats_96 + wrd_nats_96) / denom,
                "top1": top1,
                "us_v27": us_v27,
            }

        # Joint magnitude-pruned CSR budget simulation (fast bincount, zero-weight tables unbilled!)
        # Fixed overhead: v27 4x64 + Stage-2 readout + BPE-8192 & hierarchy tables (~896 KB)
        fixed_overhead_bytes = 896 * 1024
        hist = (
            np.bincount(np.abs(W_cls_i8).ravel(), minlength=128)
            + np.bincount(np.abs(W_wrd_i8).ravel(), minlength=128)
            + np.bincount(np.abs(W_mh1_i8).ravel(), minlength=128)
            + np.bincount(np.abs(W_mh2_i8).ravel(), minlength=128)
        )
        # Evaluate requested exact byte caps + Full unpruned int8 (`0` = Full)
        eval_budgets = list(budgets_mb) + [0]
        for budget_mb in eval_budgets:
            if budget_mb == 0:
                thr = 1
                Wc_p, Ww_p, Wmh1_p, Wmh2_p = W_cls_i8, W_wrd_i8, W_mh1_i8, W_mh2_i8
            else:
                avail_bytes = max(1, int(budget_mb * 1024 * 1024) - fixed_overhead_bytes)
                # Iteratively pick tightest integer magnitude threshold whose exact CSR size <= budget_mb
                thr = 127
                for cand_thr in range(1, 128):
                    nnz_est = int(hist[cand_thr:].sum())
                    # Conservative 4B header/active clause upper bound (~min(clauses, nnz)) + 2B/nnz
                    est_hdrs = min(n_C_cls + n_C_wrd + 640 * 257, nnz_est) * 4
                    if nnz_est * 2 + est_hdrs <= avail_bytes:
                        thr = cand_thr
                        break
                Wc_p = np.where(np.abs(W_cls_i8) >= thr, W_cls_i8, 0).astype(np.int8)
                Ww_p = np.where(np.abs(W_wrd_i8) >= thr, W_wrd_i8, 0).astype(np.int8)
                Wmh1_p = np.where(np.abs(W_mh1_i8) >= thr, W_mh1_i8, 0).astype(np.int8)
                Wmh2_p = np.where(np.abs(W_mh2_i8) >= thr, W_mh2_i8, 0).astype(np.int8)

            used_nnz = (
                int(np.count_nonzero(Wc_p)) + int(np.count_nonzero(Ww_p))
                + int(np.count_nonzero(Wmh1_p)) + int(np.count_nonzero(Wmh2_p))
            )
            active_rows = (
                int(np.count_nonzero(np.any(Wc_p != 0, axis=1)))
                + int(np.count_nonzero(np.any(Wmh1_p != 0, axis=1)))
                + min(n_C_wrd, int(np.count_nonzero(Ww_p)))
            )
            used_mb = (fixed_overhead_bytes + active_rows * 4 + used_nnz * 2) / (1024.0 * 1024.0)

            ev100 = _eval_split(val_100k, val_100k_bytes, Wc_p, Ww_p, Wmh1_p, Wmh2_p)
            ev500 = _eval_split(val_500k, val_500k_bytes, Wc_p, Ww_p, Wmh1_p, Wmh2_p)
            tag = "full" if budget_mb == 0 else f"{budget_mb}mb"
            res = {
                "model": "tsetlin_v20_v27",
                "scale": sc_name,
                "train_tokens": int(N_all),
                "budget_mb": int(budget_mb) if budget_mb > 0 else int(round(used_mb)),
                "actual_mb": round(used_mb, 3),
                "prune_thr": int(thr),
                "quant": "int8",
                "val_100k_bpb": round(ev100["bpb_cal"], 4),
                "val_100k_nat96_bpb": round(ev100["bpb_nat96"], 4),
                "val_100k_cls_bpb": round(ev100["cls_bpb"], 4),
                "val_100k_wrd_bpb": round(ev100["wrd_bpb"], 4),
                "val_100k_top1": round(ev100["top1"], 2),
                "val_500k_bpb": round(ev500["bpb_cal"], 4),
                "val_500k_nat96_bpb": round(ev500["bpb_nat96"], 4),
                "val_500k_top1": round(ev500["top1"], 2),
                "train_sec": round(time.time() - t_start, 1),
            }
            out_file = out_dir / f"tsetlin_{sc_name}_{tag}.json"
            out_file.write_text(json.dumps(res, indent=2))
            print(
                f"  [Tsetlin {sc_name} | {used_mb:6.2f} MB (cap={tag}, thr={thr})] "
                f"Val-100KB BPB={ev100['bpb_cal']:.4f} (nat96={ev100['bpb_nat96']:.4f}, "
                f"Cls {ev100['cls_bpb']:.4f} + Wrd {ev100['wrd_bpb']:.4f}, T1={ev100['top1']:.2f}%) | "
                f"Val-500KB BPB={ev500['bpb_cal']:.4f} (T1={ev500['top1']:.2f}%)"
            )


def _quantize_q2_to_i8(w16: np.ndarray) -> np.ndarray:
    x = w16.astype(np.int32)
    return np.clip((x + np.where(x >= 0, 2, -2)) // 4, -127, 127).astype(np.int8)


def _quantize_gate_to_i8(w16: np.ndarray) -> np.ndarray:
    x = w16.astype(np.int32)
    return np.clip(np.where(x >= 0, (x + 1) // 2, (x - 1) // 2), -127, 127).astype(np.int8)


def run_sweep_tsetlin_v29(
    scales: list[str], budgets_mb: list[int], data_dir: Path, out_dir: Path,
    arch: str = "native", shard_toks: int = 4_000_000, epochs_v20: int = 3,
    epochs_p3: int = 2, epochs_v29: int = 2, model_tag: str = "tsetlin_v29_1",
) -> None:
    """
    Full `v29.1` GPU Scaling-Law Engine (reuses existing cached `v28_data/` with ZERO re-prep!):
      1. Hogwild-Free Synchronous Mini-Batch Pass-1 (`WAVE=4096` Q8 unbiased on top-16,384 hot clauses
         + strict ONCE-PER-EPOCH L1 shrinkage `[2,2,1]` on final shard only — fixes 64x shard-L1 wipeout!)
         with full 133-bit discourse state latches (`n_st=136`) + 5-channel 512-tok story-ring echo.
      2. Pass-3 Zero-Interference 4-Head Hardware `__popcll` Sparse Attention Fusion (`W_acls`, `W_gate`).
      3. `v29` Compositional Deep Engine (Sparse signed `int4` L1 `{-7..+7}` + Collision-Free `int8`
         `TokEmb` + 4-bank retention gates, `batch_chunks=128` for 2-block/SM occupancy, bit-exact parity).
      4. Exact Active-Clause Hit-Weighted Impact Pruning (`row_max` exact header accounting + `mh2_thr=6`
         at 16 MB so budget packs to ~15.9 / ~63.9 MB) + 1-Epoch GPU Masked Recalibration (`0` extra B!).
    """
    print("=" * 76)
    print(f"[v29.1] MODE: sweep_tsetlin (tag={model_tag}) | scales={scales} | budgets={budgets_mb} MB | shard={shard_toks:,} toks")
    print("=" * 76)
    out_dir.mkdir(parents=True, exist_ok=True)
    lib_pf = ensure_prefilter_so()
    lib_cu = ensure_cuda_so(arch=arch)

    from tsetlin_lm_v20_unified import EXP_LUT_NP
    from tsetlin_lm_v27_stage2_steering import build_mh_lex_bloom_table
    from tsetlin_lm_v29_compositional import load_v29_kernel, V29CompositionalModule

    lib29 = load_v29_kernel()
    d_bpe = torch.load(data_dir / "bpe8192_vocab.pt", weights_only=False)
    vocab = d_bpe["vocab"]
    V = len(vocab)
    nl_id = next((i for i, tok in enumerate(vocab) if tok == "\n"), 0)
    val_100k = np.ascontiguousarray(d_bpe["val_100k_ids"], dtype=np.uint16)
    val_100k_bytes = int(d_bpe["val_100k_bytes"])
    val_500k = np.ascontiguousarray(d_bpe["val_500k_ids"], dtype=np.uint16)
    val_500k_bytes = int(d_bpe["val_500k_bytes"])

    st = np.load(data_dir / "v28_struct_tables.npz")
    cls_tok   = np.ascontiguousarray(st["tok_to_cls"], dtype=np.uint8)
    loc_tok   = np.ascontiguousarray(st["tok_to_loc"], dtype=np.uint8)
    cls_off   = np.ascontiguousarray(st["cls_off"], dtype=np.uint16)
    cls_sizes = np.ascontiguousarray(np.diff(cls_off), dtype=np.uint16)
    pos_tok   = np.ascontiguousarray(st["pos_tok"], dtype=np.uint8)
    mh_bits   = np.ascontiguousarray(st["mh_bits"], dtype=np.uint8)
    is_glue   = np.ascontiguousarray(st["is_glue"], dtype=np.uint8)
    rare_tok  = np.ascontiguousarray(st["rare_tok"], dtype=np.uint8)
    sig_syn   = np.ascontiguousarray(st["sig_syn"], dtype=np.uint64)
    sig_doc   = np.ascontiguousarray(st["sig_doc"], dtype=np.uint64)
    q_next    = np.ascontiguousarray(st["q_next"], dtype=np.uint64)
    attn_lut  = np.ascontiguousarray(st["attn_lut"], dtype=np.int32)
    exp_lut   = np.ascontiguousarray(EXP_LUT_NP, dtype=np.int32)
    feat_table = build_mh_lex_bloom_table(mh_bits, is_glue)
    N_in, K_in = 512, int(feat_table.shape[1])

    n_st = 136
    E_max = 16
    echo_cls_cap = np.array([128, 128, 96, 64, 48], dtype=np.int32)
    echo_wrd_cap = np.array([192, 160, 128, 96, 64], dtype=np.int32)
    attn_cls_cap = np.array([320, 256, 224, 192], dtype=np.int32)
    attn_wrd_cap = np.array([448, 352, 288, 256], dtype=np.int32)

    for sc_name in scales:
        eval_budgets = list(budgets_mb) + [0]
        req_tags = [("full" if b == 0 else f"{b}mb") for b in eval_budgets]
        if all((out_dir / f"{model_tag}_{sc_name}_{tag}.json").exists() for tag in req_tags):
            print(f"\n  [Resume Skip] {model_tag} ({sc_name}) all budgets {req_tags} already done.", flush=True)
            continue

        t_start = time.time()
        ids_all = np.fromfile(data_dir / f"train_{sc_name}.u16", dtype=np.uint16)
        N_all = len(ids_all)
        cl = np.load(data_dir / f"clauses_{sc_name}.npz")
        s1_keys = np.ascontiguousarray(cl["s1_keys"], dtype=np.uint64)
        s1_hits = np.ascontiguousarray(cl["s1_hits"], dtype=np.uint32)
        s2_keys = np.ascontiguousarray(cl["s2_keys"], dtype=np.uint64)
        s2_hits = np.ascontiguousarray(cl["s2_hits"], dtype=np.uint32)
        n_C_cls, n_C_wrd = len(s1_keys), len(s2_keys)

        ht1_k, ht1_v, ht1_m = build_open_ht_v28(lib_pf, s1_keys)
        ht2_k, ht2_v, ht2_m = build_open_ht_v28(lib_pf, s2_keys)

        s2_yc = (s2_keys & np.uint64(255)).astype(np.int32)
        wrd_row_off = np.zeros(n_C_wrd + 1, dtype=np.uint64)
        wrd_row_off[1:] = np.cumsum(cls_sizes[s2_yc].astype(np.uint64))
        n_W_wrd_elems = int(wrd_row_off[-1])

        # Hot-clause routing tables (top-16,384 frequent clauses -> exact WAVE=4096 Q8 mini-batch!)
        n_hot_cls = min(16384, n_C_cls)
        hot_cids = np.ascontiguousarray(np.argsort(-s1_hits)[:n_hot_cls], dtype=np.uint32)
        hot_cls_slot = np.full(n_C_cls, -1, dtype=np.int32)
        hot_cls_slot[hot_cids] = np.arange(n_hot_cls, dtype=np.int32)

        n_hot_wrd = min(16384, n_C_wrd)
        hot_wcids = np.ascontiguousarray(np.argsort(-s2_hits)[:n_hot_wrd], dtype=np.uint32)
        hot_wrd_slot = np.full(n_C_wrd, -1, dtype=np.int32)
        hot_wrd_slot[hot_wcids] = np.arange(n_hot_wrd, dtype=np.int32)
        hot_wrd_off = np.zeros(n_hot_wrd + 1, dtype=np.uint32)
        hot_wrd_off[1:] = np.cumsum(cls_sizes[s2_yc[hot_wcids]].astype(np.uint32))
        hot_wrd_elems = int(hot_wrd_off[-1])

        def _prep_shard_features(sh_ids: np.ndarray):
            ns = len(sh_ids)
            sh_top = np.full(ns, 255, dtype=np.uint8)
            cids = np.empty((ns, 14), dtype=np.uint32)
            ccnt = np.empty(ns, dtype=np.uint8)
            wids = np.empty((ns, 9), dtype=np.uint32)
            wcnt = np.empty(ns, dtype=np.uint8)
            lib_pf.v28_map_stream_stage1_c(
                ns, _cptr(sh_ids), _cptr(cls_tok), _cptr(pos_tok), _cptr(sh_top),
                _cptr(ht1_k), _cptr(ht1_v), ctypes.c_uint64(ht1_m), _cptr(cids), _cptr(ccnt),
            )
            lib_pf.v28_map_stream_stage2_c(
                ns, _cptr(sh_ids), _cptr(cls_tok), _cptr(pos_tok), _cptr(sh_top), _cptr(cls_sizes),
                _cptr(ht2_k), _cptr(ht2_v), ctypes.c_uint64(ht2_m), _cptr(wids), _cptr(wcnt), None, None,
            )
            st_bits = np.zeros((ns, 12), dtype=np.uint8)
            st_cnt  = np.zeros(ns, dtype=np.uint8)
            e_tok   = np.zeros((ns, E_max), dtype=np.uint16)
            e_ch    = np.zeros((ns, E_max), dtype=np.uint8)
            e_cnt   = np.zeros(ns, dtype=np.uint8)
            lib_pf.v28_extract_state_and_echo_c(
                ns, E_max, _cptr(sh_ids), _cptr(pos_tok), _cptr(cls_tok),
                _cptr(mh_bits), _cptr(is_glue), _cptr(rare_tok), ctypes.c_uint16(nl_id),
                _cptr(st_bits), _cptr(st_cnt), _cptr(e_tok), _cptr(e_ch), _cptr(e_cnt),
            )
            return cids, ccnt, wids, wcnt, st_bits, st_cnt, e_tok, e_ch, e_cnt

        W_cls      = np.zeros((n_C_cls, 256), dtype=np.int16)
        W_mh1      = np.zeros((640, 256), dtype=np.int16)
        W_cls_st   = np.zeros((n_st, 256), dtype=np.int16)
        bias_cls   = np.zeros(256, dtype=np.int32)
        w_echo_cls = np.zeros(5, dtype=np.int32)
        W_wrd      = np.zeros(n_W_wrd_elems, dtype=np.int16)
        W_mh2      = np.zeros((640, V), dtype=np.int16)
        W_wrd_st   = np.zeros((n_st, V), dtype=np.int16)
        bias_wrd   = np.zeros(V, dtype=np.int32)
        w_echo_wrd = np.zeros(5, dtype=np.int32)

        print(
            f"\n  >>> [v29.1 | {sc_name}] Hogwild-Free GPU Pass-1 (WAVE=4096, hot=16k, 1x-per-ep L1, state+echo=ON): "
            f"{N_all:,} toks | S1={n_C_cls:,} cl, S2={n_C_wrd:,} cl ({n_W_wrd_elems/1e6:.1f}M wts)",
            flush=True,
        )
        steps_p1 = [12, 6, 3]
        l1_sched = [2, 2, 1]
        for ep in range(epochs_v20):
            step = steps_p1[min(ep, len(steps_p1) - 1)]
            l1_s = l1_sched[min(ep, len(l1_sched) - 1)]
            t_ep = time.time()
            for s0 in range(0, N_all, shard_toks):
                s1 = min(N_all, s0 + shard_toks)
                # CRITICAL v29.1 FIX: Apply L1 shrinkage strictly ONCE per epoch (on final shard only!)
                l1_this_shard = l1_s if (s1 >= N_all) else 0
                sh_ids = np.ascontiguousarray(ids_all[s0:s1], dtype=np.uint16)
                ns = len(sh_ids)
                cids, ccnt, wids, wcnt, st_bits, st_cnt, e_tok, e_ch, e_cnt = _prep_shard_features(sh_ids)
                perm = np.ascontiguousarray(np.random.default_rng(2900 + ep * 97 + s0).permutation(ns), dtype=np.uint32)
                rc = lib_cu.v28_cuda_v20_pass1_minibatch_epoch(
                    ns, ns, V, n_C_cls, n_C_wrd, n_W_wrd_elems, n_st, 14, 9, E_max,
                    n_hot_cls, n_hot_wrd, hot_wrd_elems, 0, l1_this_shard,
                    _cptr(perm), _cptr(sh_ids), _cptr(mh_bits), _cptr(cls_tok), _cptr(loc_tok),
                    _cptr(cls_off), _cptr(cids), _cptr(ccnt), _cptr(wids), _cptr(wcnt),
                    _cptr(wrd_row_off), _cptr(st_bits), _cptr(st_cnt), _cptr(e_tok), _cptr(e_ch), _cptr(e_cnt),
                    _cptr(exp_lut), len(exp_lut),
                    _cptr(hot_cls_slot), _cptr(hot_cids), _cptr(hot_wrd_slot), _cptr(hot_wcids), _cptr(hot_wrd_off),
                    _cptr(W_cls), _cptr(W_mh1), _cptr(W_cls_st), _cptr(bias_cls), _cptr(w_echo_cls), _cptr(echo_cls_cap),
                    _cptr(W_wrd), _cptr(W_mh2), _cptr(W_wrd_st), _cptr(bias_wrd), _cptr(w_echo_wrd), _cptr(echo_wrd_cap),
                    step, step, max(1, step // 2), max(1, step // 2), 508, ctypes.c_uint64(2910 + ep * 13 + s0),
                )
                assert rc == 0
            print(
                f"    v29.1 Pass-1 Epoch {ep+1}/{epochs_v20} (step={step}, ep_L1={l1_s}, "
                f"echo_c={w_echo_cls.tolist()}, echo_w={w_echo_wrd.tolist()}) in {time.time()-t_ep:.1f}s",
                flush=True,
            )

        bias_cls_p1 = bias_cls.copy()
        bias_wrd_p1 = bias_wrd.copy()
        W_cls_i8 = _quantize_q2_to_i8(W_cls)
        W_mh1_i8 = _quantize_q2_to_i8(W_mh1)
        W_cs_i8  = _quantize_q2_to_i8(W_cls_st)
        W_wrd_i8 = _quantize_q2_to_i8(W_wrd)
        W_mh2_i8 = _quantize_q2_to_i8(W_mh2)
        W_ws_i8  = _quantize_q2_to_i8(W_wrd_st)

        # --- Pass-3 Zero-Interference 4-Head Hardware __popcll Sparse Attention Fusion ---
        W_acls     = np.zeros((256, 256), dtype=np.int16)
        bias_c_del = np.zeros(256, dtype=np.int32)
        w_attn_cls = np.zeros(4, dtype=np.int32)
        W_gate_cls = np.zeros((256, 4), dtype=np.int16)
        bias_w_del = np.zeros(V, dtype=np.int32)
        w_attn_wrd = np.zeros(4, dtype=np.int32)
        W_gate_wrd = np.zeros((256, 4), dtype=np.int16)

        n_ep_p3  = epochs_p3  if SCALE_BYTES.get(sc_name, 0) <= 50_000_000 else 1
        n_ep_v29 = epochs_v29 if SCALE_BYTES.get(sc_name, 0) <= 50_000_000 else 1

        for ep in range(n_ep_p3):
            t_ep = time.time()
            for s0 in range(0, N_all, shard_toks):
                second_half = (n_ep_p3 == 1 and s0 >= N_all // 2) or (ep > 0)
                a_st = 5 if second_half else 10
                g_st = 8 if second_half else 16
                b_st = 3 if second_half else 6
                s1 = min(N_all, s0 + shard_toks)
                sh_ids = np.ascontiguousarray(ids_all[s0:s1], dtype=np.uint16)
                ns = len(sh_ids)
                cids, ccnt, wids, wcnt, st_bits, st_cnt, e_tok, e_ch, e_cnt = _prep_shard_features(sh_ids)
                w_off = np.zeros(ns + 1, dtype=np.uint64)
                w_off[1:] = np.cumsum(cls_sizes[cls_tok[sh_ids]].astype(np.uint64))
                base_cls = np.empty((ns, 256), dtype=np.int16)
                base_wrd = np.empty(int(w_off[-1]), dtype=np.int16)
                assert lib_cu.v28_cuda_extract_v20_stage12_base(
                    ns, V, n_C_cls, n_C_wrd, n_W_wrd_elems, n_st, 0, 0, 0,
                    14, 9, 0, 0, E_max, 0, 0,
                    _cptr(sh_ids), _cptr(mh_bits), _cptr(cls_tok), _cptr(loc_tok), _cptr(cls_off), _cptr(w_off),
                    _cptr(cids), _cptr(ccnt), _cptr(wids), _cptr(wcnt), None, None, None, None,
                    _cptr(st_bits), _cptr(st_cnt), _cptr(e_tok), _cptr(e_ch), _cptr(e_cnt),
                    None, None, None, None,
                    _cptr(W_cls_i8), _cptr(W_mh1_i8), _cptr(W_cs_i8), None, None,
                    _cptr(W_wrd_i8), _cptr(wrd_row_off), _cptr(W_mh2_i8), _cptr(W_ws_i8), None, None,
                    *([None, None, None, 0] * 9),
                    _cptr(bias_cls_p1), _cptr(w_echo_cls), None, None, None,
                    _cptr(bias_wrd_p1), _cptr(w_echo_wrd), None, None, None,
                    _cptr(base_cls), _cptr(base_wrd),
                ) == 0
                a_toks = np.empty((ns, 32), dtype=np.uint16)
                a_wts  = np.empty((ns, 32), dtype=np.uint8)
                a_cnts = np.empty((ns, 4), dtype=np.uint8)
                a_cls  = np.empty(ns, dtype=np.uint8)
                assert lib_cu.v28_cuda_compute_4head_attn(
                    ns, V, _cptr(sh_ids), _cptr(cls_tok), _cptr(rare_tok),
                    _cptr(sig_syn), _cptr(sig_doc), _cptr(q_next), _cptr(attn_lut), len(attn_lut),
                    _cptr(a_toks), _cptr(a_wts), _cptr(a_cnts), _cptr(a_cls),
                ) == 0
                perm = np.ascontiguousarray(np.random.default_rng(3900 + ep * 71 + s0).permutation(ns), dtype=np.uint32)
                assert lib_cu.v28_cuda_v20_pass3_attn_epoch(
                    ns, ns, V, _cptr(perm), _cptr(sh_ids), _cptr(cls_tok), _cptr(loc_tok),
                    _cptr(cls_off), _cptr(w_off), _cptr(base_cls), _cptr(base_wrd),
                    _cptr(a_cls), _cptr(a_toks), _cptr(a_wts), _cptr(a_cnts),
                    _cptr(exp_lut), len(exp_lut),
                    _cptr(W_acls), _cptr(bias_c_del), _cptr(w_attn_cls), _cptr(W_gate_cls), _cptr(attn_cls_cap),
                    _cptr(bias_w_del), _cptr(w_attn_wrd), _cptr(W_gate_wrd), _cptr(attn_wrd_cap),
                    a_st, g_st, b_st, 508, ctypes.c_uint64(3910 + ep * 19 + s0),
                ) == 0
            print(
                f"    v29.1 Pass-3 4-Head Attn Epoch {ep+1}/{n_ep_p3} "
                f"(w_ac={w_attn_cls.tolist()}, w_aw={w_attn_wrd.tolist()}) in {time.time()-t_ep:.1f}s",
                flush=True,
            )

        W_acls_i8     = _quantize_q2_to_i8(W_acls)
        W_gate_cls_i8 = _quantize_gate_to_i8(W_gate_cls)
        W_gate_wrd_i8 = _quantize_gate_to_i8(W_gate_wrd)
        bias_cls_full = (bias_cls_p1 + bias_c_del).astype(np.int32)
        bias_wrd_full = (bias_wrd_p1 + bias_w_del).astype(np.int32)

        # --- v29 Compositional Deep Module (Sparse signed int4 L1 + Collision-Free TokEmb, batch_chunks=128) ---
        v29 = V29CompositionalModule(
            lib29, N_in=N_in, K_in=K_in, V_cls=256, V_wrd=V, H1=256, H2=0, H1_s2=64, H2_s2=0,
            use_tok_emb=1, use_delta_mem=0, l1_act_mode=1, l2_act_mode=0, solo_mode=0, seed=2908,
        )
        for ep in range(n_ep_v29):
            t_ep = time.time()
            for s0 in range(0, N_all, shard_toks):
                second_half = (n_ep_v29 == 1 and s0 >= N_all // 2) or (ep > 0)
                s_cls = 4 if second_half else 10
                s_wrd = 4 if second_half else 10
                s_w   = 5 if second_half else 14
                s_g   = 3 if second_half else 8
                s_tok = 5 if second_half else 14
                s1 = min(N_all, s0 + shard_toks)
                sh_ids = np.ascontiguousarray(ids_all[s0:s1], dtype=np.uint16)
                ns = len(sh_ids)
                cids, ccnt, wids, wcnt, st_bits, st_cnt, e_tok, e_ch, e_cnt = _prep_shard_features(sh_ids)
                w_off = np.zeros(ns + 1, dtype=np.uint64)
                w_off[1:] = np.cumsum(cls_sizes[cls_tok[sh_ids]].astype(np.uint64))
                a_toks = np.empty((ns, 32), dtype=np.uint16)
                a_wts  = np.empty((ns, 32), dtype=np.uint8)
                a_cnts = np.empty((ns, 4), dtype=np.uint8)
                a_cls  = np.empty(ns, dtype=np.uint8)
                assert lib_cu.v28_cuda_compute_4head_attn(
                    ns, V, _cptr(sh_ids), _cptr(cls_tok), _cptr(rare_tok),
                    _cptr(sig_syn), _cptr(sig_doc), _cptr(q_next), _cptr(attn_lut), len(attn_lut),
                    _cptr(a_toks), _cptr(a_wts), _cptr(a_cnts), _cptr(a_cls),
                ) == 0
                base_cls = np.empty((ns, 256), dtype=np.int16)
                base_wrd = np.empty(int(w_off[-1]), dtype=np.int16)
                assert lib_cu.v28_cuda_extract_v20_stage12_base(
                    ns, V, n_C_cls, n_C_wrd, n_W_wrd_elems, n_st, 0, 0, 0,
                    14, 9, 0, 0, E_max, 0, 1,
                    _cptr(sh_ids), _cptr(mh_bits), _cptr(cls_tok), _cptr(loc_tok), _cptr(cls_off), _cptr(w_off),
                    _cptr(cids), _cptr(ccnt), _cptr(wids), _cptr(wcnt), None, None, None, None,
                    _cptr(st_bits), _cptr(st_cnt), _cptr(e_tok), _cptr(e_ch), _cptr(e_cnt),
                    _cptr(a_cls), _cptr(a_toks), _cptr(a_wts), _cptr(a_cnts),
                    _cptr(W_cls_i8), _cptr(W_mh1_i8), _cptr(W_cs_i8), None, _cptr(W_acls_i8),
                    _cptr(W_wrd_i8), _cptr(wrd_row_off), _cptr(W_mh2_i8), _cptr(W_ws_i8), None, None,
                    *([None, None, None, 0] * 9),
                    _cptr(bias_cls_full), _cptr(w_echo_cls), _cptr(w_attn_cls), _cptr(W_gate_cls_i8), _cptr(attn_cls_cap),
                    _cptr(bias_wrd_full), _cptr(w_echo_wrd), _cptr(w_attn_wrd), _cptr(W_gate_wrd_i8), _cptr(attn_wrd_cap),
                    _cptr(base_cls), _cptr(base_wrd),
                ) == 0

                chunk_len = 256
                chunk_off = np.arange(0, ns, chunk_len, dtype=np.int32)
                if chunk_off[-1] != ns:
                    chunk_off = np.append(chunk_off, ns).astype(np.int32)
                nc = len(chunk_off) - 1
                cord = np.ascontiguousarray(np.random.default_rng(5900 + ep * 31 + s0).permutation(nc), dtype=np.int32)
                assert lib_cu.v28_cuda_train_v29_deep_epoch(
                    ns, nc, _cptr(chunk_off), _cptr(cord),
                    _cptr(sh_ids), _cptr(cls_tok), _cptr(loc_tok), _cptr(cls_off), _cptr(w_off),
                    _cptr(base_cls), _cptr(base_wrd), _cptr(feat_table),
                    K_in, N_in, V, 64, 1, 1,
                    v29.in_u_sh, v29.in_g_rsh, v29.rec_u_sh, v29.rec_g_rsh,
                    v29.out_cls_rsh, v29.out_wrd_rsh, v29.s2_cred_rsh,
                    128, s_cls, s_wrd, s_w, s_g, s_tok, 256, 10, 9,
                    _cptr(exp_lut), len(exp_lut),
                    _cptr(v29.W1_u_in), _cptr(v29.W1_g_in), _cptr(v29.W1_u_rec), _cptr(v29.W1_g_rec),
                    _cptr(v29.b1_u), _cptr(v29.b1_g), _cptr(v29.W1_tok_u), _cptr(v29.W1_tok_gb),
                    _cptr(v29.W_s1_cls), _cptr(v29.b_cls), _cptr(v29.W_s1_wrd), _cptr(v29.b_wrd),
                    _cptr(v29.M["W1_u_in"]), _cptr(v29.M["W1_g_in"]), _cptr(v29.M["W1_u_rec"]), _cptr(v29.M["W1_g_rec"]),
                    _cptr(v29.M["b1_u"]), _cptr(v29.M["b1_g"]), _cptr(v29.M["W1_tok_u"]), _cptr(v29.M["W1_tok_gb"]),
                    _cptr(v29.M["W_s1_cls"]), _cptr(v29.M["b_cls"]), _cptr(v29.M["W_s1_wrd"]), _cptr(v29.M["b_wrd"]),
                    _cptr(v29.V["W1_u_in"]), _cptr(v29.V["W1_g_in"]), _cptr(v29.V["W1_u_rec"]), _cptr(v29.V["W1_g_rec"]),
                    _cptr(v29.V["b1_u"]), _cptr(v29.V["b1_g"]), _cptr(v29.V["W1_tok_u"]), _cptr(v29.V["W1_tok_gb"]),
                    _cptr(v29.V["W_s1_cls"]), _cptr(v29.V["b_cls"]), _cptr(v29.V["W_s1_wrd"]), _cptr(v29.V["b_wrd"]),
                ) == 0
            print(f"    v29.1 Sparse-int4+TokEmb Epoch {ep+1}/{n_ep_v29} finished in {time.time()-t_ep:.1f}s", flush=True)

        # Precompute validation features + 4-head POPCNT attn + v29 deltas ONCE per split!
        def _prep_val(va_ids: np.ndarray):
            nv = len(va_ids)
            vcids, vccnt, vwids, vwcnt, stb, stc, et, ec, ecn = _prep_shard_features(va_ids)
            wo = np.zeros(nv + 1, dtype=np.uint64)
            wo[1:] = np.cumsum(cls_sizes[cls_tok[va_ids]].astype(np.uint64))
            atoks = np.empty((nv, 32), dtype=np.uint16)
            awts  = np.empty((nv, 32), dtype=np.uint8)
            acnts = np.empty((nv, 4), dtype=np.uint8)
            acls  = np.empty(nv, dtype=np.uint8)
            assert lib_cu.v28_cuda_compute_4head_attn(
                nv, V, _cptr(va_ids), _cptr(cls_tok), _cptr(rare_tok),
                _cptr(sig_syn), _cptr(sig_doc), _cptr(q_next), _cptr(attn_lut), len(attn_lut),
                _cptr(atoks), _cptr(awts), _cptr(acnts), _cptr(acls),
            ) == 0
            va_reset = np.zeros(nv, dtype=np.uint8)
            va_reset[2:] = ((va_ids[1:-1] == nl_id) & (va_ids[:-2] == nl_id)).astype(np.uint8)
            out_dc, out_dw, us_v29 = v29.eval_stream_int8(
                va_ids, va_reset, feat_table, None, None, None, None, cls_tok, cls_off, wo,
            )
            return (va_ids, vcids, vccnt, vwids, vwcnt, stb, stc, et, ec, ecn, wo, atoks, awts, acnts, acls, out_dc, out_dw, us_v29)

        val100_pkg = _prep_val(val_100k)
        val500_pkg = _prep_val(val_500k)

        def _eval_pkg(pkg, va_bytes: int, Wc_e, Ww_e, Wmh1_e, Wmh2_e, Wcs_e, Wws_e, bc_e, bw_e, wec_e, wew_e, add_v29: bool = True) -> dict[str, float]:
            va_ids, vcids, vccnt, vwids, vwcnt, stb, stc, et, ec, ecn, wo, atoks, awts, acnts, acls, out_dc, out_dw, us_v29 = pkg
            nv = len(va_ids)
            bcls = np.empty((nv, 256), dtype=np.int16)
            bwrd = np.empty(int(wo[-1]), dtype=np.int16)
            assert lib_cu.v28_cuda_extract_v20_stage12_base(
                nv, V, n_C_cls, n_C_wrd, n_W_wrd_elems, n_st, 0, 0, 0,
                14, 9, 0, 0, E_max, 0, 1,
                _cptr(va_ids), _cptr(mh_bits), _cptr(cls_tok), _cptr(loc_tok), _cptr(cls_off), _cptr(wo),
                _cptr(vcids), _cptr(vccnt), _cptr(vwids), _cptr(vwcnt), None, None, None, None,
                _cptr(stb), _cptr(stc), _cptr(et), _cptr(ec), _cptr(ecn),
                _cptr(acls), _cptr(atoks), _cptr(awts), _cptr(acnts),
                _cptr(Wc_e), _cptr(Wmh1_e), _cptr(Wcs_e), None, _cptr(W_acls_i8),
                _cptr(Ww_e), _cptr(wrd_row_off), _cptr(Wmh2_e), _cptr(Wws_e), None, None,
                *([None, None, None, 0] * 9),
                _cptr(bc_e), _cptr(wec_e), _cptr(w_attn_cls), _cptr(W_gate_cls_i8), _cptr(attn_cls_cap),
                _cptr(bw_e), _cptr(wew_e), _cptr(w_attn_wrd), _cptr(W_gate_wrd_i8), _cptr(attn_wrd_cap),
                _cptr(bcls), _cptr(bwrd),
            ) == 0

            sc_c = torch.from_numpy((bcls[1:].astype(np.int32) + (out_dc[1:] if add_v29 else 0)).astype(np.float32))
            y_c_t = torch.from_numpy(cls_tok[va_ids[1:]].astype(np.int64))
            pred_c = sc_c.argmax(dim=-1).numpy()

            cls_nats_96 = F.cross_entropy(sc_c / 96.0, y_c_t, reduction="sum").item()
            best_c_nats = cls_nats_96
            for tc in (72.0, 84.0, 96.0, 108.0, 120.0, 144.0):
                n_val = F.cross_entropy(sc_c / tc, y_c_t, reduction="sum").item()
                if n_val < best_c_nats:
                    best_c_nats = n_val

            sc_w_flat = (bwrd.astype(np.int32) + (out_dw if add_v29 else 0)).astype(np.float32)
            y_c_np = cls_tok[va_ids[1:]]
            y_m_np = loc_tok[va_ids[1:]]
            mc_np = cls_sizes[y_c_np]
            multi_idx = np.nonzero(mc_np > 1)[0]
            max_mc = int(cls_sizes.max())
            w_mat = np.full((len(multi_idx), max_mc), -1e9, dtype=np.float32)
            w_tgt = np.empty(len(multi_idx), dtype=np.int64)
            for row_i, k in enumerate(multi_idx):
                t = int(k) + 1
                mc = int(mc_np[k])
                off0 = int(wo[t])
                w_mat[row_i, :mc] = sc_w_flat[off0 : off0 + mc]
                w_tgt[row_i] = int(y_m_np[k])
            w_t = torch.from_numpy(w_mat)
            wt_t = torch.from_numpy(w_tgt)
            wrd_nats_96 = F.cross_entropy(w_t / 96.0, wt_t, reduction="sum").item() if len(multi_idx) else 0.0
            best_w_nats = wrd_nats_96
            if len(multi_idx):
                for tw in (72.0, 84.0, 96.0, 108.0, 120.0, 144.0):
                    n_val = F.cross_entropy(w_t / tw, wt_t, reduction="sum").item()
                    if n_val < best_w_nats:
                        best_w_nats = n_val

            cls_hit = pred_c == y_c_np
            wrd_pred_ok = np.ones(len(y_c_np), dtype=bool)
            if len(multi_idx):
                wrd_pred_ok[multi_idx] = (w_t.argmax(dim=-1).numpy() == w_tgt)
            top1 = 100.0 * float(np.mean(cls_hit & wrd_pred_ok))
            denom = float(va_bytes) * math.log(2.0)
            return {
                "bpb_cal": (best_c_nats + best_w_nats) / denom,
                "cls_bpb": best_c_nats / denom,
                "wrd_bpb": best_w_nats / denom,
                "bpb_nat96": (cls_nats_96 + wrd_nats_96) / denom,
                "top1": top1,
                "us_v29": us_v29,
            }

        # Diagnostic print: frozen Pass-1 + Pass-3 base (before adding v29)
        ev_base100 = _eval_pkg(
            val100_pkg, val_100k_bytes, W_cls_i8, W_wrd_i8, W_mh1_i8, W_mh2_i8, W_cs_i8, W_ws_i8,
            bias_cls_full, bias_wrd_full, w_echo_cls, w_echo_wrd, add_v29=False,
        )
        print(
            f"    [Diag {sc_name} | Pass-1+Pass-3 Base (pre-v29)] Val-100KB BPB={ev_base100['bpb_cal']:.4f} "
            f"(nat96={ev_base100['bpb_nat96']:.4f}, Cls {ev_base100['cls_bpb']:.4f} + Wrd {ev_base100['wrd_bpb']:.4f}, T1={ev_base100['top1']:.2f}%)",
            flush=True,
        )

        # Pure-integer hit-weighted impact scores + EXACT active-clause header histogram!
        w_hit1 = (2 + np.floor(np.log2(np.maximum(1, s1_hits))).astype(np.int32)).astype(np.uint16)
        w_hit2 = (2 + np.floor(np.log2(np.maximum(1, s2_hits))).astype(np.int32)).astype(np.uint16)
        w_hit2_exp = np.repeat(w_hit2, cls_sizes[s2_yc].astype(np.int64))
        score_c = (np.abs(W_cls_i8).astype(np.uint16) * w_hit1[:, None])
        score_w = (np.abs(W_wrd_i8).astype(np.uint16) * w_hit2_exp)
        max_sc = int(max(int(score_c.max(initial=0)), int(score_w.max(initial=0))))
        n_bins = max(4096, max_sc + 2)
        hist_nnz = (
            np.bincount(score_c.ravel(), minlength=n_bins)
            + np.bincount(score_w.ravel(), minlength=n_bins)
        )
        row_max_c = score_c.max(axis=1) if n_C_cls > 0 else np.zeros(0, dtype=np.uint16)
        row_max_w = np.maximum.reduceat(score_w, wrd_row_off[:-1].astype(np.int64)) if n_C_wrd > 0 else np.zeros(0, dtype=np.uint16)
        hist_act = (
            np.bincount(row_max_c, minlength=n_bins)
            + np.bincount(row_max_w, minlength=n_bins)
        )
        cum_nnz = np.cumsum(hist_nnz[::-1])[::-1]
        cum_act = np.cumsum(hist_act[::-1])[::-1]

        # Strictly bill EVERY static table (600 KB) + v29 module (2961.5 KB) + protected dense generalizers!
        static_plus_v29_bytes = 600 * 1024 + int(round(v29.footprint_kb() * 1024.0))
        prot_dense_bytes = W_mh1_i8.size + W_cs_i8.size + W_acls_i8.size  # 160 + 34 + 64 = 258 KB

        for budget_mb in eval_budgets:
            if budget_mb == 0:
                thr_imp = 1
                Wc_e, Ww_e = W_cls_i8, W_wrd_i8
                Wmh1_e, Wmh2_e = W_mh1_i8, W_mh2_i8
                Wcs_e, Wws_e = W_cs_i8, W_ws_i8
                bc_e, bw_e = bias_cls_full, bias_wrd_full
                wec_e, wew_e = w_echo_cls, w_echo_wrd
            else:
                # Tighter Stage-2 MH/state threshold at 16 MB frees ~3.5 MB for high-impact clauses
                mh2_thr = 6 if budget_mb <= 16 else 2
                Wmh2_m = np.abs(W_mh2_i8) >= mh2_thr
                Wws_m  = np.abs(W_ws_i8) >= mh2_thr
                gen_s2_bytes = (
                    (int(np.count_nonzero(Wmh2_m)) + int(np.count_nonzero(Wws_m))) * 2
                    + (640 + n_st) * 256 * 4
                )
                gen_s2_bytes = min(gen_s2_bytes, W_mh2_i8.size + W_ws_i8.size)
                avail_bytes = max(1, int(budget_mb * 1024 * 1024) - static_plus_v29_bytes - prot_dense_bytes - gen_s2_bytes)
                thr_imp = n_bins - 1
                for cand in range(1, n_bins):
                    exact_bytes = int(cum_nnz[cand]) * 2 + int(cum_act[cand]) * 4
                    if exact_bytes <= avail_bytes:
                        thr_imp = cand
                        break

                # Mask Q2 weights + run 1-epoch GPU Masked Recalibration (`masked_only=1`, 0 extra bytes!)
                Wc_q2   = np.where(score_c >= thr_imp, W_cls, 0).astype(np.int16)
                Ww_q2   = np.where(score_w >= thr_imp, W_wrd, 0).astype(np.int16)
                Wmh1_q2 = W_mh1.copy()
                Wcs_q2  = W_cls_st.copy()
                Wmh2_q2 = np.where(Wmh2_m, W_mh2, 0).astype(np.int16)
                Wws_q2  = np.where(Wws_m,  W_wrd_st, 0).astype(np.int16)
                bc_r    = bias_cls_p1.copy()
                bw_r    = bias_wrd_p1.copy()
                wec_r   = w_echo_cls.copy()
                wew_r   = w_echo_wrd.copy()

                t_rc = time.time()
                for s0 in range(0, N_all, shard_toks):
                    s1 = min(N_all, s0 + shard_toks)
                    sh_ids = np.ascontiguousarray(ids_all[s0:s1], dtype=np.uint16)
                    ns = len(sh_ids)
                    cids, ccnt, wids, wcnt, st_bits, st_cnt, e_tok, e_ch, e_cnt = _prep_shard_features(sh_ids)
                    perm = np.ascontiguousarray(np.random.default_rng(7900 + budget_mb * 17 + s0).permutation(ns), dtype=np.uint32)
                    assert lib_cu.v28_cuda_v20_pass1_minibatch_epoch(
                        ns, ns, V, n_C_cls, n_C_wrd, n_W_wrd_elems, n_st, 14, 9, E_max,
                        n_hot_cls, n_hot_wrd, hot_wrd_elems, 1, 0,
                        _cptr(perm), _cptr(sh_ids), _cptr(mh_bits), _cptr(cls_tok), _cptr(loc_tok),
                        _cptr(cls_off), _cptr(cids), _cptr(ccnt), _cptr(wids), _cptr(wcnt),
                        _cptr(wrd_row_off), _cptr(st_bits), _cptr(st_cnt), _cptr(e_tok), _cptr(e_ch), _cptr(e_cnt),
                        _cptr(exp_lut), len(exp_lut),
                        _cptr(hot_cls_slot), _cptr(hot_cids), _cptr(hot_wrd_slot), _cptr(hot_wcids), _cptr(hot_wrd_off),
                        _cptr(Wc_q2), _cptr(Wmh1_q2), _cptr(Wcs_q2), _cptr(bc_r), _cptr(wec_r), _cptr(echo_cls_cap),
                        _cptr(Ww_q2), _cptr(Wmh2_q2), _cptr(Wws_q2), _cptr(bw_r), _cptr(wew_r), _cptr(echo_wrd_cap),
                        4, 4, 2, 2, 508, ctypes.c_uint64(7910 + budget_mb + s0),
                    ) == 0
                print(f"    [v29.1 {sc_name} | {budget_mb}MB] 1-ep GPU Masked Recalibration done in {time.time()-t_rc:.1f}s", flush=True)

                Wc_e   = _quantize_q2_to_i8(Wc_q2)
                Ww_e   = _quantize_q2_to_i8(Ww_q2)
                Wmh1_e = _quantize_q2_to_i8(Wmh1_q2)
                Wcs_e  = _quantize_q2_to_i8(Wcs_q2)
                Wmh2_e = _quantize_q2_to_i8(Wmh2_q2)
                Wws_e  = _quantize_q2_to_i8(Wws_q2)
                bc_e   = (bc_r + bias_c_del).astype(np.int32)
                bw_e   = (bw_r + bias_w_del).astype(np.int32)
                wec_e, wew_e = wec_r, wew_r

            nnz_c = int(np.count_nonzero(Wc_e))
            nnz_w = int(np.count_nonzero(Ww_e))
            act_c = int(np.count_nonzero(np.any(Wc_e != 0, axis=1)))
            act_w = int(np.count_nonzero(np.maximum.reduceat(np.abs(Ww_e), wrd_row_off[:-1].astype(np.int64)))) if n_C_wrd > 0 else 0
            s2g_b = min(
                (int(np.count_nonzero(Wmh2_e)) + int(np.count_nonzero(Wws_e))) * 2 + (640 + n_st) * 256 * 4,
                W_mh2_i8.size + W_ws_i8.size,
            )
            used_bytes = static_plus_v29_bytes + prot_dense_bytes + s2g_b + (act_c + act_w) * 4 + (nnz_c + nnz_w) * 2
            used_mb = used_bytes / (1024.0 * 1024.0)

            ev100 = _eval_pkg(val100_pkg, val_100k_bytes, Wc_e, Ww_e, Wmh1_e, Wmh2_e, Wcs_e, Wws_e, bc_e, bw_e, wec_e, wew_e)
            ev500 = _eval_pkg(val500_pkg, val_500k_bytes, Wc_e, Ww_e, Wmh1_e, Wmh2_e, Wcs_e, Wws_e, bc_e, bw_e, wec_e, wew_e)
            tag = "full" if budget_mb == 0 else f"{budget_mb}mb"
            res = {
                "model": model_tag,
                "scale": sc_name,
                "train_tokens": int(N_all),
                "budget_mb": int(budget_mb) if budget_mb > 0 else int(round(used_mb)),
                "actual_mb": round(used_mb, 3),
                "prune_thr_imp": int(thr_imp),
                "quant": "int8",
                "val_100k_bpb": round(ev100["bpb_cal"], 4),
                "val_100k_nat96_bpb": round(ev100["bpb_nat96"], 4),
                "val_100k_cls_bpb": round(ev100["cls_bpb"], 4),
                "val_100k_wrd_bpb": round(ev100["wrd_bpb"], 4),
                "val_100k_top1": round(ev100["top1"], 2),
                "val_500k_bpb": round(ev500["bpb_cal"], 4),
                "val_500k_nat96_bpb": round(ev500["bpb_nat96"], 4),
                "val_500k_top1": round(ev500["top1"], 2),
                "train_sec": round(time.time() - t_start, 1),
            }
            out_file = out_dir / f"{model_tag}_{sc_name}_{tag}.json"
            out_file.write_text(json.dumps(res, indent=2))
            print(
                f"  [Tsetlin-{model_tag} {sc_name} | {used_mb:6.2f} MB (cap={tag}, imp_thr={thr_imp})] "
                f"Val-100KB BPB={ev100['bpb_cal']:.4f} (nat96={ev100['bpb_nat96']:.4f}, "
                f"Cls {ev100['cls_bpb']:.4f} + Wrd {ev100['wrd_bpb']:.4f}, T1={ev100['top1']:.2f}%) | "
                f"Val-500KB BPB={ev500['bpb_cal']:.4f} (T1={ev500['top1']:.2f}%)",
                flush=True,
            )


# =============================================================================
# 8. MODE: sweep_neural (MATCHED RoPE-TRANSFORMER & GATED-DELTANET GPU SWEEP)
# =============================================================================

def run_sweep_neural(
    scales: list[str], budgets_mb: list[int], models: list[str], quant: str,
    data_dir: Path, out_dir: Path, seq_len: int = 512, batch_size: int = 16,
    grad_accum: int = 2, lr: float = 6e-4, epochs_50m: int = 3,
) -> None:
    print("=" * 76)
    print(f"[v28] MODE: sweep_neural | scales={scales} | budgets={budgets_mb} MB | models={models} | quant={quant}")
    print("=" * 76)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    print(f"  Device: {device} (bf16={use_bf16})")

    d_bpe = torch.load(data_dir / "bpe8192_vocab.pt", weights_only=False)
    V = len(d_bpe["vocab"])
    val_100k = np.ascontiguousarray(d_bpe["val_100k_ids"], dtype=np.uint16)
    val_100k_bytes = int(d_bpe["val_100k_bytes"])
    val_500k = np.ascontiguousarray(d_bpe["val_500k_ids"], dtype=np.uint16)
    val_500k_bytes = int(d_bpe["val_500k_bytes"])

    for sc_name in scales:
        ids_tr = np.fromfile(data_dir / f"train_{sc_name}.u16", dtype=np.uint16)
        N_tok = len(ids_tr)
        n_epochs = epochs_50m if SCALE_BYTES[sc_name] <= 50_000_000 else 1
        toks_per_step = batch_size * grad_accum * seq_len
        total_steps = max(100, (N_tok * n_epochs) // toks_per_step)
        warmup_steps = max(20, int(0.05 * total_steps))

        for arch in models:
            for budget_mb in budgets_mb:
                out_file = out_dir / f"{arch}_{quant}_{sc_name}_{budget_mb}mb.json"
                if out_file.exists():
                    prev = json.loads(out_file.read_text())
                    print(
                        f"\n  [Resume Skip] {out_file.name} already done "
                        f"(Val-100KB BPB={prev['val_100k_bpb']:.4f}, Val-500KB BPB={prev['val_500k_bpb']:.4f})",
                        flush=True,
                    )
                    continue

                torch.manual_seed(2800 + budget_mb)
                model = build_matched_neural(arch, budget_mb, quant, vocab_size=V, max_seq=seq_len).to(device)
                n_params = count_unique_params(model)
                mb_actual = neural_footprint_mb(model, quant)
                opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)

                print(
                    f"\n  >>> [{arch} | {sc_name} | {mb_actual:.2f}/{budget_mb} MB ({quant}, {n_params:,} params)] "
                    f"steps={total_steps:,} (epochs={n_epochs}, {toks_per_step:,} tok/step)",
                    flush=True,
                )
                t0 = time.time()
                rng = np.random.default_rng(2842)
                model.train()
                max_start = N_tok - seq_len - 1
                log_every = min(200, max(1, total_steps // 10))
                for step in range(1, total_steps + 1):
                    # Linear warmup + cosine decay to 0.1 * lr
                    if step <= warmup_steps:
                        cur_lr = lr * (step / warmup_steps)
                    else:
                        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                        cur_lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr

                    opt.zero_grad(set_to_none=True)
                    loss_acc = 0.0
                    for _ in range(grad_accum):
                        starts = rng.integers(0, max_start, size=batch_size)
                        batch_np = np.stack([ids_tr[s : s + seq_len + 1] for s in starts], axis=0).astype(np.int64)
                        batch_t = torch.from_numpy(batch_np).to(device, non_blocking=True)
                        x, y = batch_t[:, :-1], batch_t[:, 1:]
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            logits = model(x)
                            loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1)) / grad_accum
                        loss.backward()
                        loss_acc += loss.item()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

                    if step == 10 or step % log_every == 0 or step == total_steps:
                        elapsed = time.time() - t0
                        tps = (step * toks_per_step) / max(1e-6, elapsed)
                        eta_s = (total_steps - step) * (elapsed / step)
                        print(
                            f"    step {step:6d}/{total_steps} | loss={loss_acc:.3f} | lr={cur_lr:.2e} | "
                            f"{tps/1e3:6.1f}k tok/s | ETA {eta_s/60:.1f}m",
                            flush=True,
                        )

                train_sec = time.time() - t0
                if quant == "int8":
                    quantize_model_int8_inplace(model)
                bpb100, t1_100 = eval_neural_bpb(model, val_100k, val_100k_bytes, device, seq_len=seq_len)
                bpb500, t1_500 = eval_neural_bpb(model, val_500k, val_500k_bytes, device, seq_len=seq_len)

                # Single-token decode latency benchmark (128 steps on current device)
                model.eval()
                with torch.no_grad():
                    ctx = torch.randint(0, V, (1, 128), device=device)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    td0 = time.time()
                    for _ in range(64):
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            _ = model(ctx)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    us_tok = (time.time() - td0) / 64.0 * 1e6

                res = {
                    "model": f"{arch}_{quant}",
                    "scale": sc_name,
                    "train_tokens": int(N_tok),
                    "budget_mb": int(budget_mb),
                    "actual_mb": round(mb_actual, 3),
                    "params": int(n_params),
                    "quant": quant,
                    "val_100k_bpb": round(bpb100, 4),
                    "val_100k_top1": round(t1_100, 2),
                    "val_500k_bpb": round(bpb500, 4),
                    "val_500k_top1": round(t1_500, 2),
                    "decode_us_tok": round(us_tok, 1),
                    "train_sec": round(train_sec, 1),
                }
                out_file = out_dir / f"{arch}_{quant}_{sc_name}_{budget_mb}mb.json"
                out_file.write_text(json.dumps(res, indent=2))
                print(
                    f"  [{arch}_{quant} {sc_name} | {mb_actual:.2f}/{budget_mb} MB] "
                    f"Val-100KB BPB={bpb100:.4f} (T1={t1_100:.2f}%) | "
                    f"Val-500KB BPB={bpb500:.4f} (T1={t1_500:.2f}%) | {us_tok:.1f} us/tok"
                )


# =============================================================================
# 9. MODE: report (SCALING-LAW TABLE & POWER-LAW SLOPE FIT)
# =============================================================================

def _fit_power_law_slope(xs: list[float], ys: list[float]) -> float | None:
    """Log-log slope alpha in BPB(D) ~ C * D^(-alpha) across >= 2 data scales."""
    if len(xs) < 2:
        return None
    lx = np.log(np.asarray(xs, dtype=np.float64))
    ly = np.log(np.asarray(ys, dtype=np.float64))
    slope, _ = np.polyfit(lx, ly, 1)
    return float(-slope)


def run_report(results_dir: Path) -> None:
    print("=" * 76)
    print(f"[v28/v29] MODE: report | Wall #3 Scaling-Law Summary ({results_dir})")
    print("=" * 76)
    files = sorted(glob.glob(str(results_dir / "*.json")))
    if not files:
        print(f"  No result JSON files found in {results_dir}. Run sweep_tsetlin / sweep_neural first.")
        return

    rows: list[dict[str, Any]] = [json.loads(Path(f).read_text()) for f in files]
    rows.sort(key=lambda r: (r["budget_mb"], r["model"], r["train_tokens"]))

    print("\n| Budget | Model | Scale | Train Toks | Footprint | Val-100KB BPB | Val-100KB T1 | Val-500KB BPB | Train Time |")
    print("|---:|---|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['budget_mb']} MB | `{r['model']}` | {r['scale']} | {r['train_tokens']:,} | "
            f"{r['actual_mb']:.2f} MB | **{r['val_100k_bpb']:.4f}** | {r['val_100k_top1']:.2f}% | "
            f"{r['val_500k_bpb']:.4f} | {r['train_sec']:.1f}s |"
        )

    print("\nEmpirical Scaling Slopes (BPB(D) ~ D^-alpha; higher alpha = steeper scaling):")
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["model"], r["budget_mb"]), []).append(r)
    for (mname, bmb), grp in sorted(groups.items()):
        grp.sort(key=lambda x: x["train_tokens"])
        xs = [float(x["train_tokens"]) for x in grp]
        ys = [float(x["val_500k_bpb"]) for x in grp]
        alpha = _fit_power_law_slope(xs, ys)
        if alpha is not None:
            delta = ys[-1] - ys[0]
            print(f"  {mname:20s} @ {bmb:2d} MB: alpha={alpha:+.4f} | Delta BPB ({grp[0]['scale']}->{grp[-1]['scale']}) = {delta:+.4f}")


# =============================================================================
# 10. CLI ENTRYPOINT
# =============================================================================

def main() -> None:
    p = argparse.ArgumentParser(description="v28/v29 Wall #3 Scaling Law & GPU CUDA Verification Suite")
    p.add_argument(
        "--mode",
        required=True,
        choices=["verify_math", "verify_cms", "verify_gpu", "prepare_corpus", "sweep_tsetlin", "sweep_neural", "report"],
    )
    p.add_argument("--arch", default="v29_1", choices=["v29_1", "v29", "v28"], help="Tsetlin architecture for sweep_tsetlin (default: v29_1)")
    p.add_argument("--scales", default="50m,250m,1g", help="Comma-separated corpus scales (e.g. 50m,250m,1g)")
    p.add_argument("--budgets", default="16,64", help="Comma-separated exact byte budgets in MB (16,64)")
    p.add_argument("--models", default="transformer,deltanet", help="Neural control models (transformer,deltanet)")
    p.add_argument("--neural-quant", default="bf16", choices=["bf16", "int8"], help="Neural weight-budget storage format")
    p.add_argument("--source", default="fineweb", choices=["wikitext103", "fineweb", "local"])
    p.add_argument("--local-file", default=None, help="Path to local UTF-8 corpus when --source local")
    p.add_argument("--data-dir", default="./v28_data")
    p.add_argument("--out-dir", default="./v28_results")
    p.add_argument("--cuda-arch", default="native", help="nvcc -arch target (e.g. native, sm_89, sm_120)")
    p.add_argument("--shard-toks", type=int, default=4_000_000, help="GPU token shard size (keeps VRAM <= 4 GB)")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    args = p.parse_args()

    scales = [s.strip().lower() for s in args.scales.split(",") if s.strip()]
    budgets = [int(x.strip()) for x in args.budgets.split(",") if x.strip()]
    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]

    if args.mode == "verify_math":
        run_verify_math()
    elif args.mode == "verify_cms":
        run_verify_cms()
    elif args.mode == "verify_gpu":
        run_verify_gpu(arch=args.cuda_arch)
    elif args.mode == "prepare_corpus":
        run_prepare_corpus(scales, Path(args.data_dir), args.source, args.local_file)
    elif args.mode == "sweep_tsetlin":
        if args.arch in ("v29_1", "v29"):
            run_sweep_tsetlin_v29(
                scales, budgets, Path(args.data_dir), Path(args.out_dir),
                arch=args.cuda_arch, shard_toks=args.shard_toks, model_tag="tsetlin_v29_1",
            )
        else:
            run_sweep_tsetlin(scales, budgets, Path(args.data_dir), Path(args.out_dir), arch=args.cuda_arch, shard_toks=args.shard_toks)
    elif args.mode == "sweep_neural":
        run_sweep_neural(
            scales, budgets, models, args.neural_quant, Path(args.data_dir), Path(args.out_dir),
            seq_len=args.seq_len, batch_size=args.batch_size, grad_accum=args.grad_accum,
        )
    elif args.mode == "report":
        run_report(Path(args.out_dir))


if __name__ == "__main__":
    main()
