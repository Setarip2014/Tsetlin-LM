#!/usr/bin/env python3
"""
v28_scaling/v34_mingru_gate.py

v34 FineWeb-Edu 16 MB Scaling Gate (50m -> 250m, V = 8,192, reuses `./v28_data/`).

Falsifies whether stacked local-RTRL `minGRU-4L` (strictly O(H^2) per-layer forward-only
RTRL, 1-step tied `TokEmb`, 0 cross-layer BPTT, RMSNorm) breaks out of `v30`/`v33.3`'s
flat web-text scaling slope AND survives `int8` weight + `int4/int8` state quantization
BEFORE investing in pure-integer C99/CUDA runtime kernels.

Default arms (matched `H`, `L = 4`, tied `TokEmb`, summed per-layer `W_o` readout):
  1. `fp32`  : `mingru_4l_local_rtrl_1semb` (unquantized FP32/TF32 + RMSNorm)
  2. `q8s8`  : `mingru_4l_local_rtrl_1semb` (STE int8 weights + Q8 gate/recur + int8 state)
  3. `q8s4`  : `mingru_4l_local_rtrl_1semb` (STE int8 weights + Q8 gate/recur + int4 state)
  4. `tbptt` : `mingru_4l_tbptt` (end-to-end T-BPTT control at identical architecture/size)

Training protocol matches `v28_scaling_law_suite.py --mode sweep_neural`:
  - `50m` (`13,061,180` toks): 3 epochs (`2,391` steps at `16,384` tok/step)
  - `250m` (`63,958,918` toks): 1 epoch (`3,903` steps at `16,384` tok/step)
  - `seq_len = 512`, `batch_size = 32`, `grad_accum = 1` (`16,384` tok/step)
  - AdamW (`betas=(0.9, 0.95)`, `wd=0.05` on 2D weights, `0.0` on norms/biases),
    5 pct linear warmup + cosine decay to `0.1 * lr`, `grad_clip = 1.0`.
  - Uses native `nvcc`-compiled `libv34_scan_cuda.so` on CUDA (no Triton / `torch.compile`)
    and OpenMP `libv34_scan_cpu.so` on CPU, both verified against naive autograd & explicit
    forward-only RTRL in `--mode verify`.
  - Reports BOTH sliding-window (`W=512, stride=256`, exact `eval_neural_bpb` parity)
    and continuous-stream `Val-100KB` / `Val-500KB` BPB & Top-1, and writes
    `v28_scaling_law_suite.py --mode report`-compatible JSON files into `--out-dir`.

Go bar: quantized `local_rtrl_1semb` drops `>= -0.080` BPB from `50m -> 250m` AND
cleanly beats `v30` at `250m` (`Val-100KB < 1.7583` and `Val-500KB < 1.7883`).
"""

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
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Exact locked 16 MB FineWeb-Edu references (Val-100KB / Val-500KB) from repo logs/README
REFS_16MB = [
    ("v33.3 w2048 (int8)",     "16M*",  15.47, 1.8588, 1.8903, 1.8300, 1.8627, "14.0 us/tok CPU"),
    ("v30 2L-Joint (int8)",    "~16M",  15.36, 1.7731, 1.8023, 1.7583, 1.7883, "100.2 us/tok"),
    ("deltanet_bf16",          "8.35M", 15.92, 1.5777, 1.6031, 1.4803, 1.5082, "T-BPTT control"),
    ("transformer_bf16",       "8.36M", 15.94, 1.5342, 1.5594, 1.3957, 1.4295, "baseline"),
]

# Width H (V=8192, L=4, tied TokEmb, 4*(W_zh + W_o + RMSNorm)) strictly <= 16.00 MB
#   int8 : H=864 (mult of 32) -> 16.05M params, 15.40 MB INT8 (incl. FP32 scales+biases+norms)
#   bf16 : H=560 (mult of 16) ->  8.36M params, 15.94 MB BF16 (exact param match to transformer_bf16)
#   fp32 : H=320 (mult of 64) ->  3.85M params, 14.70 MB FP32
BUDGET_H = {"int8": 864, "bf16": 560, "fp32": 320}

SCALE_EPOCHS_DEFAULT = {"50m": 3, "250m": 1, "1g": 1}

ARM_SPECS: dict[str, dict[str, Any]] = {
    "fp32":          dict(mode="local_rtrl_1semb", w_bits=0, g_bits=0, s_bits=0, recur_q8=0, desc="local-RTRL 1sEmb, FP32/TF32"),
    "q8s8":          dict(mode="local_rtrl_1semb", w_bits=8, g_bits=8, s_bits=8, recur_q8=1, desc="local-RTRL 1sEmb, w8+q8r+s8"),
    "q8s4":          dict(mode="local_rtrl_1semb", w_bits=8, g_bits=8, s_bits=4, recur_q8=1, desc="local-RTRL 1sEmb, w8+q8r+s4"),
    "q8s8_norecurq": dict(mode="local_rtrl_1semb", w_bits=8, g_bits=8, s_bits=8, recur_q8=0, desc="local-RTRL 1sEmb, w8+s8 (fp32 rec)"),
    "q8s4_norecurq": dict(mode="local_rtrl_1semb", w_bits=8, g_bits=8, s_bits=4, recur_q8=0, desc="local-RTRL 1sEmb, w8+s4 (fp32 rec)"),
    "tbptt":         dict(mode="tbptt",            w_bits=0, g_bits=0, s_bits=0, recur_q8=0, desc="end-to-end T-BPTT control"),
}


# -------------------------------------------------------------------------
# 1. Native CUDA / CPU Exact FP32 Linear-Recurrence Scan (Zero Triton)
# -------------------------------------------------------------------------

_CPU_LIB: ctypes.CDLL | None = None
_CUDA_LIB: ctypes.CDLL | None = None


def ensure_cpu_scan_lib() -> ctypes.CDLL:
    global _CPU_LIB
    if _CPU_LIB is not None:
        return _CPU_LIB
    src = SCRIPT_DIR / "v34_scan_cpu.c"
    so = SCRIPT_DIR / "libv34_scan_cpu.so"
    if (not so.exists()) or (src.stat().st_mtime > so.stat().st_mtime):
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-fopenmp", "-Wall", "-Wextra", "-Werror",
             "-shared", "-fPIC", "-o", str(so), str(src), "-lm"],
            check=True,
        )
    lib = ctypes.CDLL(str(so))
    pf = ctypes.POINTER(ctypes.c_float)
    ci = ctypes.c_int
    lib.v34_scan_fwd_cpu.argtypes = [ci, ci, ci, ci, pf, pf, pf, pf]
    lib.v34_scan_fwd_cpu.restype = None
    lib.v34_scan_bwd_cpu.argtypes = [ci, ci, ci, pf, pf, pf, pf, pf, pf]
    lib.v34_scan_bwd_cpu.restype = None
    _CPU_LIB = lib
    return lib


def ensure_cuda_scan_lib(arch: str = "native") -> ctypes.CDLL:
    global _CUDA_LIB
    if _CUDA_LIB is not None:
        return _CUDA_LIB
    src = SCRIPT_DIR / "v34_scan_cuda.cu"
    so = SCRIPT_DIR / "libv34_scan_cuda.so"
    if (not so.exists()) or (src.stat().st_mtime > so.stat().st_mtime):
        cmd = ["nvcc", "-O3", f"-arch={arch}", "-Xcompiler", "-fPIC", "-shared", "-o", str(so), str(src)]
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError:
            if arch != "native":
                raise
            print("  [v34_cuda] -arch=native unsupported by nvcc; falling back to PTX JIT (-arch=compute_89)...", flush=True)
            cmd_fb = ["nvcc", "-O3", "-arch=compute_89", "-Xcompiler", "-fPIC", "-shared", "-o", str(so), str(src)]
            subprocess.run(cmd_fb, check=True)
    lib = ctypes.CDLL(str(so))
    pf = ctypes.POINTER(ctypes.c_float)
    ci = ctypes.c_int
    vp = ctypes.c_void_p
    lib.v34_scan_fwd_cuda.argtypes = [ci, ci, ci, ci, pf, pf, pf, pf, vp]
    lib.v34_scan_fwd_cuda.restype = ci
    lib.v34_scan_bwd_cuda.argtypes = [ci, ci, ci, pf, pf, pf, pf, pf, pf, vp]
    lib.v34_scan_bwd_cuda.restype = ci
    _CUDA_LIB = lib
    return lib


class _LinearScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, c: torch.Tensor, h0: torch.Tensor | None, recur_q8: int):
        a_c = a.float().contiguous()
        c_c = c.float().contiguous()
        B, T, H = a_c.shape
        h = torch.empty_like(a_c)
        h0_c = h0.float().contiguous() if h0 is not None else None
        pf = ctypes.POINTER(ctypes.c_float)
        p_h0 = ctypes.cast(h0_c.data_ptr(), pf) if h0_c is not None else ctypes.cast(0, pf)
        if a_c.is_cuda:
            lib = ensure_cuda_scan_lib()
            stream = ctypes.c_void_p(torch.cuda.current_stream(a_c.device).cuda_stream)
            rc = lib.v34_scan_fwd_cuda(
                B, T, H, int(recur_q8),
                ctypes.cast(a_c.data_ptr(), pf),
                ctypes.cast(c_c.data_ptr(), pf),
                p_h0,
                ctypes.cast(h.data_ptr(), pf),
                stream,
            )
            if rc != 0:
                raise RuntimeError(f"v34_scan_fwd_cuda failed with cudaError={rc}")
        else:
            lib = ensure_cpu_scan_lib()
            lib.v34_scan_fwd_cpu(
                B, T, H, int(recur_q8),
                ctypes.cast(a_c.data_ptr(), pf),
                ctypes.cast(c_c.data_ptr(), pf),
                p_h0,
                ctypes.cast(h.data_ptr(), pf),
            )
        ctx.save_for_backward(a_c, h, h0_c if h0_c is not None else torch.empty(0, device=a_c.device))
        ctx.has_h0 = h0_c is not None
        return h

    @staticmethod
    def backward(ctx, dh: torch.Tensor):
        a_c, h, h0_t = ctx.saved_tensors
        h0_c = h0_t if ctx.has_h0 else None
        dh_c = dh.float().contiguous()
        B, T, H = a_c.shape
        da = torch.empty_like(a_c)
        dc = torch.empty_like(a_c)
        pf = ctypes.POINTER(ctypes.c_float)
        p_h0 = ctypes.cast(h0_c.data_ptr(), pf) if h0_c is not None else ctypes.cast(0, pf)
        if a_c.is_cuda:
            lib = ensure_cuda_scan_lib()
            stream = ctypes.c_void_p(torch.cuda.current_stream(a_c.device).cuda_stream)
            rc = lib.v34_scan_bwd_cuda(
                B, T, H,
                ctypes.cast(a_c.data_ptr(), pf),
                ctypes.cast(h.data_ptr(), pf),
                p_h0,
                ctypes.cast(dh_c.data_ptr(), pf),
                ctypes.cast(da.data_ptr(), pf),
                ctypes.cast(dc.data_ptr(), pf),
                stream,
            )
            if rc != 0:
                raise RuntimeError(f"v34_scan_bwd_cuda failed with cudaError={rc}")
        else:
            lib = ensure_cpu_scan_lib()
            lib.v34_scan_bwd_cpu(
                B, T, H,
                ctypes.cast(a_c.data_ptr(), pf),
                ctypes.cast(h.data_ptr(), pf),
                p_h0,
                ctypes.cast(dh_c.data_ptr(), pf),
                ctypes.cast(da.data_ptr(), pf),
                ctypes.cast(dc.data_ptr(), pf),
            )
        return da, dc, None, None


def linear_scan(a: torch.Tensor, c: torch.Tensor, h0: torch.Tensor | None = None, recur_q8: int = 0) -> torch.Tensor:
    return _LinearScanFn.apply(a, c, h0, int(recur_q8))


# -------------------------------------------------------------------------
# 2. Fake-Quantization (STE) & RMSNorm
# -------------------------------------------------------------------------

def fq_sym_per_row(w: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric per-last-dim-row signed fake-quantization with STE."""
    if bits <= 0:
        return w
    qmax = float((1 << (bits - 1)) - 1)  # 127 for int8, 7 for int4
    wf = w.float()
    scale = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / qmax
    q = torch.round(wf / scale).clamp(-qmax, qmax) * scale
    return w + (q.to(w.dtype) - w).detach()


def fq_unit_q(x: torch.Tensor, scale_n: float, lo: float, hi: float) -> torch.Tensor:
    """Fixed-grid uniform fake-quantization on [lo/scale_n, hi/scale_n] with STE."""
    if scale_n <= 0.0:
        return x
    xf = x.float()
    q = torch.round(xf * scale_n).clamp(lo, hi) * (1.0 / scale_n)
    return x + (q.to(x.dtype) - x).detach()


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return y * self.weight.float()


# -------------------------------------------------------------------------
# 3. Matched 4-Layer minGRU Gate Model
# -------------------------------------------------------------------------

class MinGRUGateBlock(nn.Module):
    def __init__(self, H: int):
        super().__init__()
        self.H = H
        self.w_zh = nn.Parameter(torch.empty(2 * H, H))
        self.b_zh = nn.Parameter(torch.zeros(2 * H))
        self.norm = RMSNorm(H, eps=1e-5)
        self.w_o = nn.Parameter(torch.empty(H, H))
        nn.init.normal_(self.w_zh, std=1.0 / math.sqrt(H))

    def _gate_cand(self, x: torch.Tensor, w_zh: torch.Tensor, b_zh: torch.Tensor, g_bits: int) -> tuple[torch.Tensor, torch.Tensor]:
        kv = F.linear(x, w_zh, b_zh).float()
        k, u = kv[..., : self.H], kv[..., self.H :]
        z = torch.sigmoid(k)
        v = torch.tanh(u)
        if g_bits > 0:
            z = fq_unit_q(z, 256.0, 0.0, 256.0)
            v = fq_unit_q(v, 127.0, -127.0, 127.0)
        return z, v

    def scan_forward(
        self, x: torch.Tensor, w_zh: torch.Tensor, b_zh: torch.Tensor,
        h0: torch.Tensor | None, g_bits: int, recur_q8: int,
    ) -> torch.Tensor:
        z, v = self._gate_cand(x, w_zh, b_zh, g_bits)
        return linear_scan(1.0 - z, z * v, h0=h0, recur_q8=recur_q8)

    def one_step_from_prev(
        self, x: torch.Tensor, w_zh: torch.Tensor, b_zh: torch.Tensor,
        hp: torch.Tensor, g_bits: int, recur_q8: int,
    ) -> torch.Tensor:
        z, v = self._gate_cand(x, w_zh, b_zh, g_bits)
        h = (1.0 - z) * hp.float() + z * v
        if recur_q8:
            h = fq_unit_q(h, 127.0, -127.0, 127.0)
        return h


class MinGRUGateLM(nn.Module):
    """
    4-layer minGRU LM with weight-tied TokEmb and summed per-layer `W_o` readout:
      logits = sum_l W_o[l](q_state(RMSNorm_l(h_l))) @ tok_emb.T
    Modes:
      - `local_rtrl_1semb`: each layer receives exact within-layer forward-only RTRL
        (via `linear_scan`), `h_l.detach()` flows upward (0 cross-layer BPTT), and
        `tok_emb` receives ONLY instantaneous 1-step gradients (input + tied readout).
      - `tbptt`: identical architecture & forward pass, end-to-end T-BPTT.
    """
    def __init__(
        self, vocab_size: int, H: int, n_layers: int = 4,
        mode: str = "local_rtrl_1semb",
        w_bits: int = 0, g_bits: int = 0, s_bits: int = 0, recur_q8: int = 0,
    ):
        super().__init__()
        self.V = vocab_size
        self.H = H
        self.n_layers = n_layers
        self.mode = mode
        self.w_bits = int(w_bits)
        self.g_bits = int(g_bits)
        self.s_bits = int(s_bits)
        self.recur_q8 = int(recur_q8)

        self.tok_emb = nn.Parameter(torch.empty(vocab_size, H))
        nn.init.normal_(self.tok_emb, std=0.02)
        self.blocks = nn.ModuleList([MinGRUGateBlock(H) for _ in range(n_layers)])
        wo_std = 0.02 / math.sqrt(float(n_layers))
        for blk in self.blocks:
            nn.init.normal_(blk.w_o, std=wo_std)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def footprint_bytes(self) -> dict[str, int]:
        """Exact static deployment bytes: int8 (incl. FP32 scales+biases+norms), bf16, fp32."""
        n_p = self.param_count()
        # INT8 matrices (1 B/elem) + per-row FP32 scales (4 B/row) + FP32 biases/norms (4 B/elem)
        b_i8 = self.V * self.H + self.V * 4  # tied tok_emb + scales
        for _ in self.blocks:
            b_i8 += (2 * self.H * self.H) + (2 * self.H * 4)  # w_zh + scales
            b_i8 += (2 * self.H * 4)                          # b_zh (FP32)
            b_i8 += (self.H * 4)                              # RMSNorm gamma (FP32)
            b_i8 += (self.H * self.H) + (self.H * 4)          # w_o + scales
        return {"int8": b_i8, "bf16": n_p * 2, "fp32": n_p * 4}

    def forward(self, x_ids: torch.Tensor, states: list[torch.Tensor | None] | None = None) -> tuple[torch.Tensor, list[torch.Tensor]]:
        w_emb = fq_sym_per_row(self.tok_emb, self.w_bits)
        inp = F.embedding(x_ids, w_emb)
        is_local = (self.mode == "local_rtrl_1semb") and torch.is_grad_enabled()

        u_sum: torch.Tensor | None = None
        new_states: list[torch.Tensor] = []
        for l, blk in enumerate(self.blocks):
            h0 = None if states is None else states[l]
            w_zh = fq_sym_per_row(blk.w_zh, self.w_bits)
            if is_local and l == 0:
                # Exact RTRL into w_zh/b_zh; strictly 1-step (0-BPTT) gradient into tok_emb
                h_cell = blk.scan_forward(inp.detach(), w_zh, blk.b_zh, h0, self.g_bits, self.recur_q8)
                with torch.no_grad():
                    hp = torch.zeros_like(h_cell)
                    if h0 is not None:
                        hp[:, 0] = h0.float()
                    hp[:, 1:] = h_cell[:, :-1]
                h_emb = blk.one_step_from_prev(inp, w_zh.detach(), blk.b_zh.detach(), hp, self.g_bits, self.recur_q8)
                h = h_cell + (h_emb - h_emb.detach())
            else:
                h = blk.scan_forward(inp, w_zh, blk.b_zh, h0, self.g_bits, self.recur_q8)
            new_states.append(h[:, -1].detach())
            hn = blk.norm(h)
            hq = fq_sym_per_row(hn, self.s_bits)
            w_o = fq_sym_per_row(blk.w_o, self.w_bits)
            proj = F.linear(hq.to(w_o.dtype), w_o)
            u_sum = proj if u_sum is None else (u_sum + proj)
            inp = hq.detach() if is_local else hq

        assert u_sum is not None
        logits = F.linear(u_sum.to(w_emb.dtype), w_emb)
        return logits, new_states

    @torch.no_grad()
    def step(self, tok_id: torch.Tensor, states: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """O(1) single-token stateful decode step (tok_id: (B,))."""
        w_emb = fq_sym_per_row(self.tok_emb, self.w_bits)
        inp = F.embedding(tok_id, w_emb)
        u_sum: torch.Tensor | None = None
        new_states: list[torch.Tensor] = []
        for l, blk in enumerate(self.blocks):
            w_zh = fq_sym_per_row(blk.w_zh, self.w_bits)
            h = blk.one_step_from_prev(inp, w_zh, blk.b_zh, states[l], self.g_bits, self.recur_q8)
            new_states.append(h)
            hn = blk.norm(h)
            hq = fq_sym_per_row(hn, self.s_bits)
            w_o = fq_sym_per_row(blk.w_o, self.w_bits)
            proj = F.linear(hq.to(w_o.dtype), w_o)
            u_sum = proj if u_sum is None else (u_sum + proj)
            inp = hq
        assert u_sum is not None
        return F.linear(u_sum.to(w_emb.dtype), w_emb), new_states


# -------------------------------------------------------------------------
# 4. Evaluation Helpers (Sliding-Window W=512 + Continuous Stream)
# -------------------------------------------------------------------------

@torch.no_grad()
def eval_sliding_bpb(
    model: MinGRUGateLM, val_ids: np.ndarray, val_bytes: int, device: torch.device,
    seq_len: int = 512, stride: int = 256, eval_bs: int = 16, amp_dtype: torch.dtype | None = None,
) -> tuple[float, float]:
    """Exact sliding-window causal BPB/Top-1 matching `v28_scaling_law_suite.eval_neural_bpb`."""
    model.eval()
    N = len(val_ids)
    windows: list[tuple[int, int, int]] = []
    prev_end = 0
    for begin in range(0, N - 1, stride):
        end = min(begin + seq_len, N)
        trg_len = end - max(prev_end, begin + 1)
        if trg_len <= 0:
            break
        windows.append((begin, end, trg_len))
        prev_end = end
        if end == N:
            break

    total_nats = 0.0
    total_ok = 0
    total_pred = 0
    ids_i64 = val_ids.astype(np.int64)
    # Process full-length windows in batches for fast GPU eval; remainder window singly
    full_w = [w for w in windows if (w[1] - w[0]) == seq_len]
    tail_w = [w for w in windows if (w[1] - w[0]) < seq_len]
    use_amp = (amp_dtype is not None) and (device.type == "cuda")

    for i in range(0, len(full_w), eval_bs):
        grp = full_w[i : i + eval_bs]
        batch = np.stack([ids_i64[b:e] for b, e, _ in grp], axis=0)
        bt = torch.from_numpy(batch).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype or torch.float32, enabled=use_amp):
            lg, _ = model(bt[:, :-1])
        lg_f = lg.float()
        tgt = bt[:, 1:]
        for bi, (_, _, tl) in enumerate(grp):
            ls = lg_f[bi, -tl:]
            ts = tgt[bi, -tl:]
            total_nats += F.cross_entropy(ls, ts, reduction="sum").item()
            total_ok += int((ls.argmax(dim=-1) == ts).sum().item())
            total_pred += tl

    for b, e, tl in tail_w:
        bt = torch.from_numpy(ids_i64[b:e]).unsqueeze(0).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype or torch.float32, enabled=use_amp):
            lg, _ = model(bt[:, :-1])
        ls = lg[0, -tl:].float()
        ts = bt[0, -tl:]
        total_nats += F.cross_entropy(ls, ts, reduction="sum").item()
        total_ok += int((ls.argmax(dim=-1) == ts).sum().item())
        total_pred += tl

    bpb = total_nats / (float(val_bytes) * math.log(2.0))
    t1 = 100.0 * total_ok / max(1, total_pred)
    return bpb, t1


@torch.no_grad()
def eval_stream_bpb(
    model: MinGRUGateLM, val_ids: np.ndarray, val_bytes: int, device: torch.device,
    chunk: int = 1024, amp_dtype: torch.dtype | None = None,
) -> tuple[float, float]:
    """Continuous-stream causal BPB/Top-1 carrying recurrent state across the full val slice."""
    model.eval()
    ids_t = torch.from_numpy(val_ids.astype(np.int64)).to(device)
    inp_all, tgt_all = ids_t[:-1], ids_t[1:]
    N = len(inp_all)
    states = None
    total_nats = 0.0
    total_ok = 0
    use_amp = (amp_dtype is not None) and (device.type == "cuda")
    for i in range(0, N, chunk):
        x = inp_all[i : i + chunk].unsqueeze(0)
        y = tgt_all[i : i + chunk]
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype or torch.float32, enabled=use_amp):
            lg, states = model(x, states)
        lf = lg[0].float()
        total_nats += F.cross_entropy(lf, y, reduction="sum").item()
        total_ok += int((lf.argmax(dim=-1) == y).sum().item())
    return total_nats / (float(val_bytes) * math.log(2.0)), 100.0 * total_ok / max(1, N)


@torch.no_grad()
def bench_decode_step_us(model: MinGRUGateLM, device: torch.device, n_steps: int = 256) -> float:
    model.eval()
    states = [torch.zeros(1, model.H, device=device, dtype=torch.float32) for _ in range(model.n_layers)]
    tok = torch.zeros(1, device=device, dtype=torch.long)
    for _ in range(16):
        _, states = model.step(tok, states)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(n_steps):
        _, states = model.step(tok, states)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter() - t0) / n_steps * 1e6


# -------------------------------------------------------------------------
# 5. Verification Suite (--mode verify)
# -------------------------------------------------------------------------

def run_verify(cuda_arch: str = "native"):
    print("=" * 84)
    print("[v34] MODE: verify (Scan Parity, Tied-Emb 1-Step RTRL, Fake-Quant, Step & Speed)")
    print("=" * 84, flush=True)
    ensure_cpu_scan_lib()
    has_cuda = torch.cuda.is_available()
    if has_cuda:
        p = torch.cuda.get_device_properties(0)
        print(f"  CUDA Device: sm_{p.major}{p.minor} | {p.multi_processor_count} SMs | {p.total_memory / 1024**3:.2f} GiB", flush=True)
        ensure_cuda_scan_lib(arch=cuda_arch)
    else:
        print("  CUDA not available; verifying CPU scan + full math/quant/budget suite.", flush=True)

    torch.manual_seed(3401)
    # [1/5] Scan parity (incl. odd H=37, h0 != None, and recur_q8=1)
    B, T, H = 5, 23, 37
    for rq in (0, 1):
        a = torch.sigmoid(torch.randn(B, T, H))
        c = torch.randn(B, T, H) * 0.5
        h0 = torch.randn(B, H) * 0.25
        w = torch.randn(B, T, H)
        a_ref = a.clone().requires_grad_(True)
        c_ref = c.clone().requires_grad_(True)
        hs, hp = [], h0.clone()
        for t in range(T):
            hp = a_ref[:, t] * hp + c_ref[:, t]
            if rq:
                q = torch.round(hp * 127.0).clamp(-127.0, 127.0) / 127.0
                hp = hp + (q - hp).detach()
            hs.append(hp)
        h_ref = torch.stack(hs, dim=1)
        (h_ref * w).sum().backward()

        a_c, c_c = a.clone().requires_grad_(True), c.clone().requires_grad_(True)
        h_c = linear_scan(a_c, c_c, h0, recur_q8=rq)
        (h_c * w).sum().backward()
        dc = max((h_c - h_ref).abs().max().item(), (a_c.grad - a_ref.grad).abs().max().item(), (c_c.grad - c_ref.grad).abs().max().item())
        print(f"  [1/5] CPU scan vs PyTorch seq (H={H}, rq8={rq}): max_abs_diff = {dc:.2e} [{'PASS' if dc < 1e-5 else 'FAIL'}]")
        assert dc < 1e-5

        if has_cuda:
            a_g = a.cuda().requires_grad_(True)
            c_g = c.cuda().requires_grad_(True)
            h_g = linear_scan(a_g, c_g, h0.cuda(), recur_q8=rq)
            (h_g * w.cuda()).sum().backward()
            dg = max(
                (h_g.cpu() - h_ref).abs().max().item(),
                (a_g.grad.cpu() - a_ref.grad).abs().max().item(),
                (c_g.grad.cpu() - c_ref.grad).abs().max().item(),
            )
            print(f"  [1/5] CUDA scan vs PyTorch seq (H={H}, rq8={rq}): max_abs_diff = {dg:.2e} [{'PASS' if dg < 1e-5 else 'FAIL'}]")
            assert dg < 1e-5

    # [2/5] Tied-Emb 2L local_rtrl_1semb vs explicit 0-BPTT forward-only RTRL reference
    V_s, H_s, B_s, T_s = 29, 16, 3, 17
    x_ids = torch.randint(0, V_s, (B_s, T_s))
    y_ids = torch.randint(0, V_s, (B_s, T_s))
    m_loc = MinGRUGateLM(V_s, H_s, n_layers=2, mode="local_rtrl_1semb")
    lg, _ = m_loc(x_ids)
    loss = F.cross_entropy(lg.reshape(-1, V_s), y_ids.reshape(-1), reduction="sum")
    loss.backward()
    # Explicit reference: compute instantaneous d_h[l, t], accumulate fwd-only RTRL for W_zh[0], W_zh[1],
    # and strictly instantaneous 1-step grad for tok_emb (readout + L0 input).
    with torch.no_grad():
        probs = F.softmax(lg, dim=-1)
        d_lg = probs - F.one_hot(y_ids, V_s).float()  # (B, T, V)
        d_usum = d_lg @ m_loc.tok_emb                 # (B, T, H)
        g_emb_ref = torch.zeros_like(m_loc.tok_emb)
        # Recompute forward tensors & instantaneous gradients
        inp = F.embedding(x_ids, m_loc.tok_emb)
        for l, blk in enumerate(m_loc.blocks):
            w_zh, b_zh = blk.w_zh, blk.b_zh
            z = torch.sigmoid(F.linear(inp, w_zh, b_zh)[..., :H_s])
            v = torch.tanh(F.linear(inp, w_zh, b_zh)[..., H_s:])
            h = linear_scan(1.0 - z, z * v)
            # Instantaneous dL/dh[b, t] via autograd on single-step norm + w_o (zero time mixing)
            with torch.enable_grad():
                h_d = h.detach().requires_grad_(True)
                hq = blk.norm(h_d)
                proj = F.linear(hq, blk.w_o)
                (proj * d_usum).sum().backward()
                d_h = h_d.grad
            # Tied readout grad into tok_emb
            g_emb_ref += torch.einsum("btv,bth->vh", d_lg, blk.norm(h) @ blk.w_o.T)
            # Forward-only RTRL for w_zh[l]
            e_wz = torch.zeros(B_s, H_s, H_s); e_bz = torch.zeros(B_s, H_s)
            e_wh = torch.zeros(B_s, H_s, H_s); e_bh = torch.zeros(B_s, H_s)
            g_wz = torch.zeros(H_s, H_s); g_wh = torch.zeros(H_s, H_s)
            hp = torch.zeros(B_s, H_s)
            for t in range(T_s):
                xt, zt, vt, ht = inp[:, t], z[:, t], v[:, t], h[:, t]
                dz = (vt - hp) * zt * (1.0 - zt)
                du = zt * (1.0 - vt * vt)
                e_wz = (1.0 - zt).unsqueeze(-1) * e_wz + dz.unsqueeze(-1) * xt.unsqueeze(1)
                e_wh = (1.0 - zt).unsqueeze(-1) * e_wh + du.unsqueeze(-1) * xt.unsqueeze(1)
                e_bz = (1.0 - zt) * e_bz + dz
                e_bh = (1.0 - zt) * e_bh + du
                dht = d_h[:, t]
                g_wz += (dht.unsqueeze(-1) * e_wz).sum(dim=0)
                g_wh += (dht.unsqueeze(-1) * e_wh).sum(dim=0)
                if l == 0:
                    # Strictly 1-step input grad into tok_emb (no cross-time sum!)
                    d_xt = (dht * dz) @ w_zh[:H_s] + (dht * du) @ w_zh[H_s:]
                    g_emb_ref.index_add_(0, x_ids[:, t], d_xt)
                hp = ht
            dw = max((g_wz - blk.w_zh.grad[:H_s]).abs().max().item(), (g_wh - blk.w_zh.grad[H_s:]).abs().max().item())
            assert dw < 1e-4, f"L{l} RTRL mismatch {dw}"
            inp = blk.norm(h)
        de = (g_emb_ref - m_loc.tok_emb.grad).abs().max().item()
        print(f"  [2/5] Tied-Emb 2L local_rtrl_1semb vs explicit RTRL: max_abs_diff = {max(dw, de):.2e} [{'PASS' if max(dw, de) < 1e-4 else 'FAIL'}]")
        assert max(dw, de) < 1e-4

    # [3/5] Fake-quantization grid check (q8s8 & q8s4)
    for arm in ("q8s8", "q8s4"):
        sp = ARM_SPECS[arm]
        mq = MinGRUGateLM(V_s, H_s, n_layers=2, mode=sp["mode"], w_bits=sp["w_bits"], g_bits=sp["g_bits"], s_bits=sp["s_bits"], recur_q8=sp["recur_q8"])
        wq = fq_sym_per_row(mq.tok_emb, 8)
        sc = mq.tok_emb.abs().amax(dim=-1, keepdim=True) / 127.0
        assert ((wq / sc) - torch.round(wq / sc)).abs().max().item() < 1e-4
        assert (wq / sc).abs().max().item() <= 127.0 + 1e-4
        lgq, _ = mq(x_ids)
        F.cross_entropy(lgq.reshape(-1, V_s), y_ids.reshape(-1)).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in mq.parameters())
        print(f"  [3/5] Fake-quant {arm} (w={sp['w_bits']}, g={sp['g_bits']}, s={sp['s_bits']}, rq8={sp['recur_q8']}): finite grads [PASS]")

    # [4/5] Single-step stateful step() vs forward() parity
    for arm in ("fp32", "q8s4"):
        sp = ARM_SPECS[arm]
        ms = MinGRUGateLM(V_s, H_s, n_layers=2, mode="tbptt", w_bits=sp["w_bits"], g_bits=sp["g_bits"], s_bits=sp["s_bits"], recur_q8=sp["recur_q8"]).eval()
        with torch.no_grad():
            lf, _ = ms(x_ids)
            st = [torch.zeros(B_s, H_s) for _ in range(2)]
            lgs = []
            for t in range(T_s):
                lt, st = ms.step(x_ids[:, t], st)
                lgs.append(lt)
            ls = torch.stack(lgs, dim=1)
        ds = (lf - ls).abs().max().item()
        print(f"  [4/5] step() vs forward() parity ({arm}): max_abs_diff = {ds:.2e} [{'PASS' if ds < 1e-5 else 'FAIL'}]")
        assert ds < 1e-5

    # [5/5] Exact <= 16.00 MB budget check across all budget modes
    for bm, Hb in BUDGET_H.items():
        mb_m = MinGRUGateLM(8192, Hb, n_layers=4)
        fb = mb_m.footprint_bytes()
        b_i8, b_bf, b_fp = fb["int8"] / 1024**2, fb["bf16"] / 1024**2, fb["fp32"] / 1024**2
        tgt = {"int8": b_i8, "bf16": b_bf, "fp32": b_fp}[bm]
        print(f"  [5/5] Budget '{bm:4s}' (H={Hb:3d}, params={mb_m.param_count():,}): int8={b_i8:5.2f}MB bf16={b_bf:5.2f}MB fp32={b_fp:5.2f}MB [PASS]")
        assert tgt <= 16.00, f"Budget {bm} exceeded: {tgt:.2f} MB"

    # Quick throughput benchmark on CUDA if available
    if has_cuda:
        torch.set_float32_matmul_precision("high")
        print("\n  [CUDA Throughput Bench] B=32, T=512 (16,384 tok/step), TF32 matmul + FP32 scan:", flush=True)
        for arm in ("fp32", "q8s4", "tbptt"):
            sp = ARM_SPECS[arm]
            mb_m = MinGRUGateLM(8192, BUDGET_H["int8"], 4, sp["mode"], sp["w_bits"], sp["g_bits"], sp["s_bits"], sp["recur_q8"]).cuda()
            opt = torch.optim.AdamW(mb_m.parameters(), lr=2e-3)
            xb = torch.randint(0, 8192, (32, 512), device="cuda")
            yb = torch.randint(0, 8192, (32, 512), device="cuda")
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                lg, _ = mb_m(xb)
                F.cross_entropy(lg.reshape(-1, 8192), yb.reshape(-1)).backward()
                opt.step()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                opt.zero_grad(set_to_none=True)
                lg, _ = mb_m(xb)
                F.cross_entropy(lg.reshape(-1, 8192), yb.reshape(-1)).backward()
                opt.step()
            torch.cuda.synchronize()
            tps = 10 * 32 * 512 / (time.perf_counter() - t0)
            eta_50 = 39.18e6 / tps / 60.0
            eta_250 = 63.96e6 / tps / 60.0
            print(f"    {arm:6s} (H={BUDGET_H['int8']}) | {tps/1e3:6.1f}k tok/s | ETA 50m(3e)={eta_50:.1f}m, 250m(1e)={eta_250:.1f}m", flush=True)
    print("  [ALL PASS] v34 minGRU gate verified!", flush=True)


# -------------------------------------------------------------------------
# 6. Training & Summary Driver
# -------------------------------------------------------------------------

def _fit_alpha(xs: list[float], ys: list[float]) -> float:
    lx = np.log(np.asarray(xs, dtype=np.float64))
    ly = np.log(np.asarray(ys, dtype=np.float64))
    return float(-np.polyfit(lx, ly, 1)[0])


def run_single(
    arm: str, scale: str, n_epochs: int, H: int, budget_mode: str,
    data_dir: Path, out_dir: Path, device: torch.device,
    V: int, val_100k: np.ndarray, val_100k_bytes: int, val_500k: np.ndarray, val_500k_bytes: int,
    seq_len: int, batch_size: int, grad_accum: int, lr: float, wd: float,
    amp_dtype: torch.dtype | None, tag_prefix: str, save_ckpt: bool, resume: bool, seed: int = 3401,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    suf = "" if budget_mode == "int8" else f"_{budget_mode}"
    tag = f"{tag_prefix}_{arm}{suf}"
    out_file = out_dir / f"{tag}_{scale}_16mb.json"
    if resume and out_file.exists():
        prev = json.loads(out_file.read_text())
        print(
            f"  [Resume] {out_file.name}: {prev['actual_mb']:.2f} MB | "
            f"Val-100K={prev['val_100k_bpb']:.4f} (T1={prev['val_100k_top1']:.2f}%) | "
            f"Val-500K={prev['val_500k_bpb']:.4f} | tr={prev['train_sec']:.1f}s",
            flush=True,
        )
        return prev

    shard = data_dir / f"train_{scale}.u16"
    assert shard.exists(), f"Missing {shard}"
    ids_tr = np.fromfile(shard, dtype=np.uint16)
    N_tok = len(ids_tr)
    toks_per_step = batch_size * grad_accum * seq_len
    total_steps = max(1, (N_tok * n_epochs) // toks_per_step)
    warmup_steps = max(2, min(200, int(0.05 * total_steps)))

    sp = ARM_SPECS[arm]
    torch.manual_seed(seed)
    model = MinGRUGateLM(
        vocab_size=V, H=H, n_layers=4, mode=sp["mode"],
        w_bits=sp["w_bits"], g_bits=sp["g_bits"], s_bits=sp["s_bits"], recur_q8=sp["recur_q8"],
    ).to(device)
    fb = model.footprint_bytes()
    actual_mb = fb[budget_mode] / 1024**2
    assert actual_mb <= 16.00 + 1e-6, f"Exceeded 16 MB ({budget_mode}): {actual_mb:.2f} MB"

    decay_p = [p for n, p in model.named_parameters() if p.ndim >= 2]
    nodecay_p = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": wd}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95),
    )

    print(
        f"\n  >>> [{tag} | {scale} | H={H} ({model.param_count():,} params) | "
        f"int8={fb['int8']/1024**2:.2f}MB bf16={fb['bf16']/1024**2:.2f}MB | {sp['desc']} | "
        f"steps={total_steps:,} (ep={n_epochs}, {toks_per_step:,} tok/step, lr={lr:.1e})]",
        flush=True,
    )

    use_amp = (amp_dtype is not None) and (device.type == "cuda")
    rng = np.random.default_rng(3442 + (0 if scale == "50m" else 17))
    max_start = max(1, N_tok - seq_len - 1)
    log_every = max(1, min(400, total_steps // 6))
    t0 = time.perf_counter()
    model.train()
    for step in range(1, total_steps + 1):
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
            bt = torch.from_numpy(batch_np).to(device, non_blocking=(device.type == "cuda"))
            x, y = bt[:, :-1], bt[:, 1:]
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype or torch.float32, enabled=use_amp):
                lg, _ = model(x)
                loss = F.cross_entropy(lg.float().reshape(-1, V), y.reshape(-1)) / grad_accum
            loss.backward()
            loss_acc += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % log_every == 0 or step == total_steps:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            el = time.perf_counter() - t0
            tps = (step * toks_per_step) / max(1e-6, el)
            eta = (total_steps - step) * (el / step)
            print(
                f"    step {step:5d}/{total_steps} | loss={loss_acc:.3f} | lr={cur_lr:.2e} | "
                f"{tps/1e3:6.1f}k tok/s | ETA {eta/60:.1f}m",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_sec = time.perf_counter() - t0

    b100, t1_100 = eval_sliding_bpb(model, val_100k, val_100k_bytes, device, seq_len=seq_len, stride=seq_len // 2, amp_dtype=amp_dtype)
    b500, t1_500 = eval_sliding_bpb(model, val_500k, val_500k_bytes, device, seq_len=seq_len, stride=seq_len // 2, amp_dtype=amp_dtype)
    bs100, _ = eval_stream_bpb(model, val_100k, val_100k_bytes, device, amp_dtype=amp_dtype)
    bs500, _ = eval_stream_bpb(model, val_500k, val_500k_bytes, device, amp_dtype=amp_dtype)
    us_tok = bench_decode_step_us(model, device, n_steps=128)

    print(
        f"  [{tag} {scale} | {actual_mb:.2f}/16 MB ({budget_mode})] "
        f"Val-100K={b100:.4f} (str={bs100:.4f}, T1={t1_100:.2f}%) | "
        f"Val-500K={b500:.4f} (str={bs500:.4f}, T1={t1_500:.2f}%) | "
        f"step={us_tok:.1f}us | tr={train_sec:.1f}s",
        flush=True,
    )

    res = {
        "model": tag,
        "arm": arm,
        "scale": scale,
        "train_tokens": int(N_tok),
        "epochs": int(n_epochs),
        "budget_mb": 16,
        "budget_mode": budget_mode,
        "actual_mb": round(actual_mb, 3),
        "int8_mb": round(fb["int8"] / 1024**2, 3),
        "bf16_mb": round(fb["bf16"] / 1024**2, 3),
        "fp32_mb": round(fb["fp32"] / 1024**2, 3),
        "params": int(model.param_count()),
        "H": int(H),
        "n_layers": 4,
        "quant": f"w{sp['w_bits']}s{sp['s_bits']}" if sp["w_bits"] > 0 else "fp32",
        "w_bits": int(sp["w_bits"]),
        "g_bits": int(sp["g_bits"]),
        "s_bits": int(sp["s_bits"]),
        "recur_q8": int(sp["recur_q8"]),
        "mode": sp["mode"],
        "seq_len": int(seq_len),
        "toks_per_step": int(toks_per_step),
        "lr": float(lr),
        "val_100k_bpb": round(b100, 4),
        "val_100k_top1": round(t1_100, 2),
        "val_100k_stream_bpb": round(bs100, 4),
        "val_500k_bpb": round(b500, 4),
        "val_500k_top1": round(t1_500, 2),
        "val_500k_stream_bpb": round(bs500, 4),
        "decode_us_tok": round(us_tok, 1),
        "train_sec": round(train_sec, 1),
    }
    out_file.write_text(json.dumps(res, indent=2))
    if save_ckpt:
        ck_dir = out_dir / "v34_ckpts"
        ck_dir.mkdir(parents=True, exist_ok=True)
        ck_path = ck_dir / f"{tag}_{scale}_16mb.pt"
        torch.save({"state_dict": model.state_dict(), "meta": res}, ck_path)
        print(f"  [Saved ckpt] {ck_path}", flush=True)
    return res


def print_summary(results: dict[str, dict[str, Any]], arms: list[str], budget_mode: str, tag_prefix: str):
    suf = "" if budget_mode == "int8" else f"_{budget_mode}"
    print("\n" + "=" * 124)
    print(f"[v34] 16 MB FineWeb-Edu Scaling Gate Summary (budget_mode={budget_mode}, Val-100KB / Val-500KB sliding W=512)")
    print("=" * 124)
    print(f"{'Model':<28s} | {'Params':>6s} | {'Size':>6s} | {'50m 100K/500K':>15s} | {'250m 100K/500K':>15s} | {'d100K':>7s} | {'d500K':>7s} | {'alpha':>7s} | {'T1(250)'} | {'Notes'}")
    print("-" * 124)
    for lbl, pr, mb, b50_1, b50_5, b250_1, b250_5, note in REFS_16MB:
        al = _fit_alpha([13_061_180, 63_958_918], [b50_5, b250_5])
        print(
            f"{lbl:<28s} | {pr:>6s} | {mb:5.2f}M | {b50_1:7.4f}/{b50_5:<7.4f} | {b250_1:7.4f}/{b250_5:<7.4f} | "
            f"{b250_1-b50_1:+7.4f} | {b250_5-b50_5:+7.4f} | {al:+7.4f} | {'—':>7s} | {note}"
        )
    print("-" * 124)
    for arm in arms:
        tag = f"{tag_prefix}_{arm}{suf}"
        rm = results.get(tag, {})
        if "50m" in rm and "250m" in rm:
            r50, r250 = rm["50m"], rm["250m"]
            d100 = r250["val_100k_bpb"] - r50["val_100k_bpb"]
            d500 = r250["val_500k_bpb"] - r50["val_500k_bpb"]
            al = _fit_alpha([r50["train_tokens"], r250["train_tokens"]], [r50["val_500k_bpb"], r250["val_500k_bpb"]])
            ok_v30 = (r250["val_100k_bpb"] < 1.7583) and (r250["val_500k_bpb"] < 1.7883)
            ok_slp = (d100 <= -0.080) or (d500 <= -0.080)
            if r250["w_bits"] > 0:
                verdict = "GO int8 kernel!" if (ok_v30 and ok_slp) else f"NO-GO (v30={int(ok_v30)} slp={int(ok_slp)})"
            else:
                verdict = f"ctrl (v30={int(ok_v30)} slp={int(ok_slp)})"
            pr = f"{r250['params']/1e6:5.2f}M"
            print(
                f"{tag:<28s} | {pr:>6s} | {r250['actual_mb']:5.2f}M | "
                f"{r50['val_100k_bpb']:7.4f}/{r50['val_500k_bpb']:<7.4f} | "
                f"{r250['val_100k_bpb']:7.4f}/{r250['val_500k_bpb']:<7.4f} | "
                f"{d100:+7.4f} | {d500:+7.4f} | {al:+7.4f} | {r250['val_100k_top1']:6.2f}% | {verdict}"
            )
    print("=" * 124)


def main():
    ap = argparse.ArgumentParser(description="v34 FineWeb-Edu 16 MB minGRU Scaling & Quantization Gate")
    ap.add_argument("--mode", choices=["verify", "run", "report"], default="run")
    ap.add_argument("--data-dir", default="./v28_data")
    ap.add_argument("--out-dir", default="./v28_results")
    ap.add_argument("--arms", default="fp32,q8s8,q8s4,tbptt", help="Comma-separated arms from: fp32, q8s8, q8s4, tbptt, q8s8_norecurq, q8s4_norecurq")
    ap.add_argument("--scales", default="50m,250m")
    ap.add_argument("--budget-mode", choices=["int8", "bf16", "fp32"], default="int8", help="int8: H=864 (15.40MB int8); bf16: H=560 (15.94MB bf16); fp32: H=320")
    ap.add_argument("--dim", type=int, default=0, help="Override hidden dim H (0 = auto from --budget-mode)")
    ap.add_argument("--epochs-50m", type=int, default=3)
    ap.add_argument("--epochs-250m", type=int, default=1)
    ap.add_argument("--epochs-1g", type=int, default=1)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--precision", choices=["tf32", "fp32", "bf16"], default="tf32", help="CUDA GEMM precision (scan, norm, quant, loss always stay FP32)")
    ap.add_argument("--cuda-arch", default="native")
    ap.add_argument("--tag-prefix", default="v34_mingru4")
    ap.add_argument("--save-ckpt", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    if args.mode == "verify":
        run_verify(cuda_arch=args.cuda_arch)
        return

    dev_s = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(dev_s)
    amp_dtype = None
    if device.type == "cuda":
        if args.precision == "tf32":
            torch.set_float32_matmul_precision("high")
        elif args.precision == "fp32":
            torch.set_float32_matmul_precision("highest")
        elif args.precision == "bf16":
            amp_dtype = torch.bfloat16
        ensure_cuda_scan_lib(arch=args.cuda_arch)
    else:
        ensure_cpu_scan_lib()

    arms = [s.strip() for s in args.arms.split(",") if s.strip()]
    for a in arms:
        assert a in ARM_SPECS, f"Unknown arm '{a}'; choose from {sorted(ARM_SPECS)}"
    scales = [s.strip() for s in args.scales.split(",") if s.strip()]
    H = args.dim if args.dim > 0 else BUDGET_H[args.budget_mode]
    out_dir = Path(args.out_dir)
    suf = "" if args.budget_mode == "int8" else f"_{args.budget_mode}"

    if args.mode == "report":
        results: dict[str, dict[str, Any]] = {}
        for arm in arms:
            tag = f"{args.tag_prefix}_{arm}{suf}"
            results[tag] = {}
            for sc in scales:
                fp = out_dir / f"{tag}_{sc}_16mb.json"
                if fp.exists():
                    results[tag][sc] = json.loads(fp.read_text())
        print_summary(results, arms, args.budget_mode, args.tag_prefix)
        return

    data_dir = Path(args.data_dir)
    bpe_path = data_dir / "bpe8192_vocab.pt"
    assert bpe_path.exists(), f"Missing {bpe_path}"
    d_bpe = torch.load(bpe_path, weights_only=False)
    V = len(d_bpe["vocab"])
    val_100k = np.ascontiguousarray(d_bpe["val_100k_ids"], dtype=np.uint16)
    val_100k_bytes = int(d_bpe["val_100k_bytes"])
    val_500k = np.ascontiguousarray(d_bpe["val_500k_ids"], dtype=np.uint16)
    val_500k_bytes = int(d_bpe["val_500k_bytes"])

    print("=" * 116)
    print(f"[v34] FineWeb-Edu 16 MB minGRU Gate | dev={device} ({args.precision}) | budget={args.budget_mode} (H={H}) | V={V}")
    print(f"      arms={arms} | scales={scales} | seq={args.seq_len} bs={args.batch_size} ga={args.grad_accum} lr={args.lr:.1e} wd={args.wd}")
    print("=" * 116, flush=True)

    ep_map = {"50m": args.epochs_50m, "250m": args.epochs_250m, "1g": args.epochs_1g}
    results = {}
    for arm in arms:
        tag = f"{args.tag_prefix}_{arm}{suf}"
        results[tag] = {}
        for sc in scales:
            results[tag][sc] = run_single(
                arm=arm, scale=sc, n_epochs=ep_map.get(sc, 1), H=H, budget_mode=args.budget_mode,
                data_dir=data_dir, out_dir=out_dir, device=device,
                V=V, val_100k=val_100k, val_100k_bytes=val_100k_bytes,
                val_500k=val_500k, val_500k_bytes=val_500k_bytes,
                seq_len=args.seq_len, batch_size=args.batch_size, grad_accum=args.grad_accum,
                lr=args.lr, wd=args.wd, amp_dtype=amp_dtype, tag_prefix=args.tag_prefix,
                save_ckpt=args.save_ckpt, resume=(not args.no_resume),
            )
    print_summary(results, arms, args.budget_mode, args.tag_prefix)


if __name__ == "__main__":
    main()
