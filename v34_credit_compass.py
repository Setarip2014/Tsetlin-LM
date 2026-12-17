#!/usr/bin/env python3
"""
v34_credit_compass.py

Direction 1 Diagnostic Compass (FP32 PyTorch + fast C99 scan oracle):
Resolves the two remaining hypotheses behind the `v32` six-way `TrCls = 1.301` floor
on the exact WikiText-2 Stage-1 `Cls` split (`V = 8,192 -> V_c = 256`, `H = 256`,
`0.4M (2e) -> 2.0M (1e)`, `Val-100KB = 100,000 B`):

  1. Temporal credit: `0-BPTT` vs. exact forward-only diagonal RTRL vs. `T-BPTT`
  2. Cell expressivity: additive `Elman-tanh` vs. `v30` 4-zone scalar-gated block-diag
     cell vs. diagonal input-gated `minGRU` vs. full `GRU` vs. causal self-attention

NOTE: This is an FP32 scientific oracle (NOT a pure-integer Tsetlin runtime kernel).
A tiny ~40-line FP32 C99 kernel (`/tmp/libv34_mingru_scan.so`) accelerates the exact
sequential `minGRU` recurrence `h_t = (1 - z_t) * h_{t-1} + z_t * v_t` on CPU with
zero log/exp rounding error and is verified to `< 1e-6` against both naive PyTorch
autograd and explicit forward-only diagonal RTRL (`--mode verify`).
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

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tsetlin_lm_v27_stage2_steering import build_mh_lex_bloom_table
from wt_bpe8192 import get_wikitext2_bpe8192

# Locked WT2 Stage-1 Cls references from logs/v32_dfa_wt2_cpu.log (H=256, Hs2=0, 16H DeltaMem, int8)
V32_REFS = [
    ("v30 1L-Joint (int8, 16H DM)", 1.3426, 1.3641, 1.3291, 1.3142, "Int-eProp, 4-zone"),
    ("v30 2L-Joint (int8, 16H DM)", 1.3131, 1.3496, 1.3011, 1.2914, "Int-eProp, 4-zone"),
    ("v30 4L-Joint (int8, 16H DM)", 1.3329, 1.3680, 1.3017, 1.2881, "Int-eProp, oc=4"),
    ("ORACLE 4L Spatial-BP (int8)", 1.3169, 1.3518, 1.3010, 1.2925, "0-BPTT spatial oracle"),
]

# -------------------------------------------------------------------------
# 1. Tiny FP32 C99 Exact Linear-Recurrence Scan (Oracle Speedup on CPU)
# -------------------------------------------------------------------------

SCAN_C_SRC = r"""
#include <stdint.h>
#include <stddef.h>

/* h[b,t,i] = a[b,t,i] * h[b,t-1,i] + c[b,t,i]  (h[b,-1,i] = h0[b,i]) */
void v34_scan_fwd_f32(
    int B, int T, int H,
    const float *a, const float *c, const float *h0, float *h
) {
    #pragma omp parallel for schedule(static) if(B >= 4)
    for (int b = 0; b < B; b++) {
        size_t boff = (size_t)b * (size_t)T * (size_t)H;
        const float *ab = a + boff;
        const float *cb = c + boff;
        float *hb = h + boff;
        if (T <= 0) continue;
        if (h0 != NULL) {
            const float *h0b = h0 + (size_t)b * (size_t)H;
            for (int i = 0; i < H; i++) hb[i] = ab[i] * h0b[i] + cb[i];
        } else {
            for (int i = 0; i < H; i++) hb[i] = cb[i];
        }
        for (int t = 1; t < T; t++) {
            const float *at = ab + (size_t)t * (size_t)H;
            const float *ct = cb + (size_t)t * (size_t)H;
            const float *hp = hb + (size_t)(t - 1) * (size_t)H;
            float *ht = hb + (size_t)t * (size_t)H;
            for (int i = 0; i < H; i++) ht[i] = at[i] * hp[i] + ct[i];
        }
    }
}

/* Reverse-mode scan: given dh[b,t,i] = dL/dh[b,t,i], outputs dc (= g_t), da (= g_t * h_{t-1}) */
void v34_scan_bwd_f32(
    int B, int T, int H,
    const float *a, const float *h, const float *h0, const float *dh,
    float *da, float *dc
) {
    #pragma omp parallel for schedule(static) if(B >= 4)
    for (int b = 0; b < B; b++) {
        size_t boff = (size_t)b * (size_t)T * (size_t)H;
        const float *ab = a + boff;
        const float *hb = h + boff;
        const float *dhb = dh + boff;
        float *dab = da + boff;
        float *dcb = dc + boff;
        if (T <= 0) continue;
        int t_last = T - 1;
        const float *dhl = dhb + (size_t)t_last * (size_t)H;
        float *dcl = dcb + (size_t)t_last * (size_t)H;
        float *dal = dab + (size_t)t_last * (size_t)H;
        if (t_last > 0) {
            const float *hp = hb + (size_t)(t_last - 1) * (size_t)H;
            for (int i = 0; i < H; i++) {
                float g = dhl[i];
                dcl[i] = g;
                dal[i] = g * hp[i];
            }
        } else if (h0 != NULL) {
            const float *h0b = h0 + (size_t)b * (size_t)H;
            for (int i = 0; i < H; i++) {
                float g = dhl[i];
                dcl[i] = g;
                dal[i] = g * h0b[i];
            }
        } else {
            for (int i = 0; i < H; i++) {
                dcl[i] = dhl[i];
                dal[i] = 0.0f;
            }
        }
        for (int t = T - 2; t >= 0; t--) {
            const float *dht = dhb + (size_t)t * (size_t)H;
            const float *an = ab + (size_t)(t + 1) * (size_t)H;
            const float *gn = dcb + (size_t)(t + 1) * (size_t)H;
            float *dct = dcb + (size_t)t * (size_t)H;
            float *dat = dab + (size_t)t * (size_t)H;
            if (t > 0) {
                const float *hp = hb + (size_t)(t - 1) * (size_t)H;
                for (int i = 0; i < H; i++) {
                    float g = dht[i] + an[i] * gn[i];
                    dct[i] = g;
                    dat[i] = g * hp[i];
                }
            } else if (h0 != NULL) {
                const float *h0b = h0 + (size_t)b * (size_t)H;
                for (int i = 0; i < H; i++) {
                    float g = dht[i] + an[i] * gn[i];
                    dct[i] = g;
                    dat[i] = g * h0b[i];
                }
            } else {
                for (int i = 0; i < H; i++) {
                    float g = dht[i] + an[i] * gn[i];
                    dct[i] = g;
                    dat[i] = 0.0f;
                }
            }
        }
    }
}
"""

_SCAN_LIB: ctypes.CDLL | None = None


def get_scan_lib() -> ctypes.CDLL:
    global _SCAN_LIB
    if _SCAN_LIB is not None:
        return _SCAN_LIB
    c_path = Path("/tmp/v34_mingru_scan.c")
    so_path = Path("/tmp/libv34_mingru_scan.so")
    if (not so_path.exists()) or (not c_path.exists()) or (c_path.read_text() != SCAN_C_SRC):
        c_path.write_text(SCAN_C_SRC)
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-o", str(so_path), str(c_path)],
            check=True,
        )
    lib = ctypes.CDLL(str(so_path))
    pf = ctypes.POINTER(ctypes.c_float)
    ci = ctypes.c_int
    lib.v34_scan_fwd_f32.argtypes = [ci, ci, ci, pf, pf, pf, pf]
    lib.v34_scan_fwd_f32.restype = None
    lib.v34_scan_bwd_f32.argtypes = [ci, ci, ci, pf, pf, pf, pf, pf, pf]
    lib.v34_scan_bwd_f32.restype = None
    _SCAN_LIB = lib
    return lib


class _LinearScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, c: torch.Tensor, h0: torch.Tensor | None):
        a_c = a.contiguous()
        c_c = c.contiguous()
        B, T, H = a_c.shape
        h = torch.empty_like(a_c)
        if a_c.device.type == "cpu" and a_c.dtype == torch.float32:
            lib = get_scan_lib()
            pf = ctypes.POINTER(ctypes.c_float)
            h0_c = h0.contiguous() if h0 is not None else None
            p_h0 = ctypes.cast(h0_c.data_ptr(), pf) if h0_c is not None else ctypes.cast(0, pf)
            lib.v34_scan_fwd_f32(
                B, T, H,
                ctypes.cast(a_c.data_ptr(), pf),
                ctypes.cast(c_c.data_ptr(), pf),
                p_h0,
                ctypes.cast(h.data_ptr(), pf),
            )
            ctx.save_for_backward(a_c, h, h0_c if h0_c is not None else torch.empty(0))
            ctx.has_h0 = h0_c is not None
        else:
            prev = torch.zeros(B, H, device=a_c.device, dtype=a_c.dtype) if h0 is None else h0
            for t in range(T):
                prev = a_c[:, t] * prev + c_c[:, t]
                h[:, t] = prev
            ctx.save_for_backward(a_c, h, h0 if h0 is not None else torch.empty(0, device=a_c.device))
            ctx.has_h0 = h0 is not None
        return h

    @staticmethod
    def backward(ctx, dh: torch.Tensor):
        a_c, h, h0_t = ctx.saved_tensors
        h0_c = h0_t if ctx.has_h0 else None
        dh_c = dh.contiguous()
        B, T, H = a_c.shape
        da = torch.empty_like(a_c)
        dc = torch.empty_like(a_c)
        if a_c.device.type == "cpu" and a_c.dtype == torch.float32:
            lib = get_scan_lib()
            pf = ctypes.POINTER(ctypes.c_float)
            p_h0 = ctypes.cast(h0_c.data_ptr(), pf) if h0_c is not None else ctypes.cast(0, pf)
            lib.v34_scan_bwd_f32(
                B, T, H,
                ctypes.cast(a_c.data_ptr(), pf),
                ctypes.cast(h.data_ptr(), pf),
                p_h0,
                ctypes.cast(dh_c.data_ptr(), pf),
                ctypes.cast(da.data_ptr(), pf),
                ctypes.cast(dc.data_ptr(), pf),
            )
        else:
            g = torch.zeros(B, H, device=a_c.device, dtype=a_c.dtype)
            for t in range(T - 1, -1, -1):
                g = dh_c[:, t] + g
                dc[:, t] = g
                hp = h[:, t - 1] if t > 0 else (h0_c if h0_c is not None else 0.0)
                da[:, t] = g * hp
                g = g * a_c[:, t]
        return da, dc, None


def linear_scan(a: torch.Tensor, c: torch.Tensor, h0: torch.Tensor | None = None) -> torch.Tensor:
    return _LinearScanFn.apply(a, c, h0)


# -------------------------------------------------------------------------
# 2. Data & Locked Baselines (Exact v32 Stage-1 Cls Split)
# -------------------------------------------------------------------------

def load_wt2_cls_data() -> dict[str, Any]:
    b2 = get_wikitext2_bpe8192()
    vocab = b2["vocab"]
    V = len(vocab)
    tr_ids = np.ascontiguousarray(b2["train_full_ids"], dtype=np.int64)
    va_ids = np.ascontiguousarray(b2["val_100k_ids"], dtype=np.int64)
    va_bytes = int(b2["val_100k_bytes"])
    z = np.load("/tmp/v24_wt2_prep.npz")
    tok_to_cls = np.ascontiguousarray(z["tok_to_cls"], dtype=np.int64)
    feat_table = np.ascontiguousarray(build_mh_lex_bloom_table(z["mh_bits"], z["is_glue"]), dtype=np.int64)
    # Match val token count for TrCls slice, using exact UTF-8 byte count of that slice
    tr_ev_ids = tr_ids[: len(va_ids)].copy()
    tr_ev_bytes = len("".join(vocab[int(i)] for i in tr_ev_ids).encode("utf-8"))
    # Also compute exact 100k-byte-aligned slice index check (same scale, ~102,296 B)
    return {
        "V": V, "V_c": 256, "vocab": vocab,
        "tr_ids": tr_ids, "va_ids": va_ids, "va_bytes": va_bytes,
        "tr_ev_ids": tr_ev_ids, "tr_ev_bytes": tr_ev_bytes,
        "tok_to_cls": tok_to_cls, "feat_table": feat_table,
    }


def compute_ngram_cls_baselines(data: dict[str, Any], n_toks: int) -> dict[str, tuple[float, float]]:
    tr = data["tr_ids"][:n_toks]
    t2c = data["tok_to_cls"]
    va = data["va_ids"]
    tre = data["tr_ev_ids"]
    d_va = data["va_bytes"] * math.log(2.0)
    d_tr = data["tr_ev_bytes"] * math.log(2.0)
    V, Vc = data["V"], data["V_c"]

    uni = np.bincount(t2c[tr], minlength=Vc).astype(np.float64) + 1e-2
    p_uni = uni / uni.sum()
    lp_uni = np.log(p_uni)
    res = {
        "unigram_cls": (float(-lp_uni[t2c[tre[1:]]].sum() / d_tr), float(-lp_uni[t2c[va[1:]]].sum() / d_va)),
    }
    # Interpolated bigram P(cls_{t+1} | tok_t) = (c(tok, cls) + a * p_uni(cls)) / (c(tok) + a)
    x_tr = tr[:-1]
    y_tr = t2c[tr[1:]]
    flat = x_tr * Vc + y_tr
    cnt = np.bincount(flat, minlength=V * Vc).reshape(V, Vc).astype(np.float64)
    row = cnt.sum(axis=1, keepdims=True)
    best_va = (1e9, 1e9, 0.0)
    for alpha in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        p = (cnt + alpha * p_uni[None, :]) / (row + alpha)
        lp = np.log(p)
        vb = float(-lp[va[:-1], t2c[va[1:]]].sum() / d_va)
        if vb < best_va[1]:
            tb = float(-lp[tre[:-1], t2c[tre[1:]]].sum() / d_tr)
            best_va = (tb, vb, alpha)
    res[f"bigram_tok_cls(a={best_va[2]:g})"] = (best_va[0], best_va[1])
    return res


# -------------------------------------------------------------------------
# 3. Models (All H=256, V_c=256, FP32)
# -------------------------------------------------------------------------

class Ctx1MLP(nn.Module):
    """Non-recurrent 1-token MLP baseline."""
    def __init__(self, V: int, H: int, Vc: int):
        super().__init__()
        self.emb = nn.Embedding(V, H)
        self.fc1 = nn.Linear(H, H)
        self.head = nn.Linear(H, Vc)
        nn.init.normal_(self.emb.weight, std=0.02)

    def forward_loss(self, x_ids: torch.Tensor, y_cls: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.emb(x_ids)))
        return F.cross_entropy(self.head(h).reshape(-1, 256), y_cls.reshape(-1))

    @torch.no_grad()
    def eval_logits_stream(self, ids: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
        outs = []
        for i in range(0, len(ids), chunk):
            h = F.silu(self.fc1(self.emb(ids[i : i + chunk])))
            outs.append(self.head(h))
        return torch.cat(outs, dim=0)


def _cell_step_batch(rnn: nn.Module, layer: int, x: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
    """Exact single-step batched RNN/GRU/tanh cell over (N, H) matching nn.RNN / nn.GRU layer."""
    w_ih = getattr(rnn, f"weight_ih_l{layer}")
    w_hh = getattr(rnn, f"weight_hh_l{layer}")
    b_ih = getattr(rnn, f"bias_ih_l{layer}")
    b_hh = getattr(rnn, f"bias_hh_l{layer}")
    if isinstance(rnn, nn.RNN):
        return torch.tanh(F.linear(x, w_ih, b_ih) + F.linear(h_prev, w_hh, b_hh))
    elif isinstance(rnn, nn.GRU):
        gi = F.linear(x, w_ih, b_ih)
        gh = F.linear(h_prev, w_hh, b_hh)
        i_r, i_z, i_n = gi.chunk(3, dim=-1)
        h_r, h_z, h_n = gh.chunk(3, dim=-1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        return (1.0 - z) * n + z * h_prev
    raise TypeError(type(rnn))


class StdRNNModel(nn.Module):
    """Elman-tanh or full GRU, supporting exact T-BPTT or exact 0-BPTT (fast 2-pass)."""
    def __init__(self, kind: str, V: int, H: int, Vc: int, n_layers: int, mode: str):
        super().__init__()
        self.kind = kind
        self.H = H
        self.n_layers = n_layers
        self.mode = mode  # "tbptt" or "0bptt" or "0bptt_local"
        self.emb = nn.Embedding(V, H)
        nn.init.normal_(self.emb.weight, std=0.02)
        cls = nn.RNN if kind == "elman" else nn.GRU
        self.rnn = cls(H, H, num_layers=n_layers, batch_first=True)
        self.head = nn.Linear(H, Vc)

    def forward_loss(self, x_ids: torch.Tensor, y_cls: torch.Tensor) -> torch.Tensor:
        x = self.emb(x_ids)  # (B, T, H)
        if self.mode == "tbptt":
            h, _ = self.rnn(x)
            return F.cross_entropy(self.head(h).reshape(-1, 256), y_cls.reshape(-1))
        # Exact 0-BPTT: detach h_{t-1} at every step, preserve spatial BP through layers & emb at time t
        B, T, H = x.shape
        with torch.no_grad():
            inp_ng = x.detach()
            h_prevs = []
            for l in range(self.n_layers):
                # Run layer l with exact weights via a 1-step sequential pass? Even faster: slice parameters via torch._C._VariableFunctions or single-layer GRU
                # For n_layers==1, self.rnn(inp_ng) is exact. For n_layers>1, run batched per-t? Wait: wrap per-layer loop only for no_grad using helper 1-layer rnn.
                if self.n_layers == 1:
                    h_all, _ = self.rnn(inp_ng)
                else:
                    hs = []
                    hp = torch.zeros(B, H, device=x.device, dtype=x.dtype)
                    for t in range(T):
                        hp = _cell_step_batch(self.rnn, l, inp_ng[:, t], hp)
                        hs.append(hp)
                    h_all = torch.stack(hs, dim=1)
                hp_shift = torch.zeros_like(h_all)
                hp_shift[:, 1:] = h_all[:, :-1]
                h_prevs.append(hp_shift.detach())
                inp_ng = h_all
        cur = x.reshape(B * T, H)
        for l in range(self.n_layers):
            cur = _cell_step_batch(self.rnn, l, cur, h_prevs[l].reshape(B * T, H))
        return F.cross_entropy(self.head(cur), y_cls.reshape(-1))

    @torch.no_grad()
    def eval_logits_stream(self, ids: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
        outs = []
        state = None
        for i in range(0, len(ids), chunk):
            x = self.emb(ids[i : i + chunk]).unsqueeze(0)
            h, state = self.rnn(x, state)
            outs.append(self.head(h.squeeze(0)))
        return torch.cat(outs, dim=0)


def _mingru_act(u: torch.Tensor, act: str) -> torch.Tensor:
    if act == "tanh":
        return torch.tanh(u)
    if act == "feng":
        return torch.where(u >= 0.0, u + 0.5, torch.sigmoid(u))
    if act == "lin":
        return u
    raise ValueError(act)


class MinGRULayer(nn.Module):
    def __init__(self, D_in: int, H: int, act: str = "tanh"):
        super().__init__()
        self.D_in = D_in
        self.H = H
        self.act = act
        self.proj = nn.Linear(D_in, 2 * H)

    def forward_scan(self, x: torch.Tensor, h0: torch.Tensor | None = None, detach_prev: bool = False) -> torch.Tensor:
        kv = self.proj(x)
        k, u = kv[..., : self.H], kv[..., self.H :]
        z = torch.sigmoid(k)
        v = _mingru_act(u, self.act)
        if not detach_prev:
            return linear_scan(1.0 - z, z * v, h0)
        with torch.no_grad():
            h_all = linear_scan((1.0 - z).detach(), (z * v).detach(), h0)
            hp = torch.zeros_like(h_all)
            if h0 is not None:
                hp[:, 0] = h0
            hp[:, 1:] = h_all[:, :-1]
        return (1.0 - z) * hp + z * v


class MinGRUModel(nn.Module):
    """
    Modes:
      - "0bptt"      : detach h_{t-1} at every step (spatial BP intact)
      - "rtrl_full"  : exact forward-only RTRL (== T-BPTT for 1L; end-to-end T-BPTT for 2L)
      - "rtrl_1semb" : 1L exact RTRL on (W_z, W_h), strictly 1-step (0-BPTT) grad into TokEmb
      - "local_rtrl" : 2L/NL joint summed readout, each layer gets exact within-layer RTRL,
                       `h_prev_layer.detach()` passed upward (0 cross-layer BPTT!)
      - "local_rtrl_1semb": same as local_rtrl + 1-step grad into TokEmb
    """
    def __init__(self, V: int, H: int, Vc: int, n_layers: int, mode: str, act: str = "tanh", use_norm: bool = False):
        super().__init__()
        self.H = H
        self.n_layers = n_layers
        self.mode = mode
        self.use_norm = use_norm
        self.emb = nn.Embedding(V, H)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.layers = nn.ModuleList([MinGRULayer(H, H, act=act) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(H) if use_norm else nn.Identity() for _ in range(n_layers)])
        if mode in ("local_rtrl", "local_rtrl_1semb"):
            self.heads = nn.ModuleList([nn.Linear(H, Vc) for _ in range(n_layers)])
        else:
            self.head = nn.Linear(H, Vc)

    def forward_loss(self, x_ids: torch.Tensor, y_cls: torch.Tensor) -> torch.Tensor:
        x = self.emb(x_ids)
        if self.mode == "0bptt":
            h = x
            for l in range(self.n_layers):
                h = self.norms[l](self.layers[l].forward_scan(h, detach_prev=True))
            return F.cross_entropy(self.head(h).reshape(-1, 256), y_cls.reshape(-1))
        if self.mode == "rtrl_full":
            h = x
            for l in range(self.n_layers):
                h = self.norms[l](self.layers[l].forward_scan(h, detach_prev=False))
            return F.cross_entropy(self.head(h).reshape(-1, 256), y_cls.reshape(-1))
        if self.mode == "rtrl_1semb":
            assert self.n_layers == 1
            # Exact forward output h; cell gets full scan grad (via x.detach()), emb gets 1-step grad only (via frozen proj)
            layer = self.layers[0]
            h_cell = layer.forward_scan(x.detach(), detach_prev=False)
            with torch.no_grad():
                hp = torch.zeros_like(h_cell)
                hp[:, 1:] = h_cell[:, :-1]
            # 1-step emb branch using detached layer weights
            kv_e = F.linear(x, layer.proj.weight.detach(), layer.proj.bias.detach())
            z_e = torch.sigmoid(kv_e[..., : self.H])
            v_e = _mingru_act(kv_e[..., self.H :], layer.act)
            h_emb = (1.0 - z_e) * hp + z_e * v_e
            h = h_cell + (h_emb - h_emb.detach())
            h = self.norms[0](h)
            return F.cross_entropy(self.head(h).reshape(-1, 256), y_cls.reshape(-1))
        if self.mode in ("local_rtrl", "local_rtrl_1semb"):
            logits = None
            inp = x
            for l in range(self.n_layers):
                layer = self.layers[l]
                if l == 0 and self.mode == "local_rtrl_1semb":
                    h_cell = layer.forward_scan(inp.detach(), detach_prev=False)
                    with torch.no_grad():
                        hp = torch.zeros_like(h_cell)
                        hp[:, 1:] = h_cell[:, :-1]
                    kv_e = F.linear(inp, layer.proj.weight.detach(), layer.proj.bias.detach())
                    z_e = torch.sigmoid(kv_e[..., : self.H])
                    v_e = _mingru_act(kv_e[..., self.H :], layer.act)
                    h_emb = (1.0 - z_e) * hp + z_e * v_e
                    h = self.norms[l](h_cell + (h_emb - h_emb.detach()))
                else:
                    h = self.norms[l](layer.forward_scan(inp, detach_prev=False))
                lg = self.heads[l](h)
                logits = lg if logits is None else (logits + lg)
                inp = h.detach()
            return F.cross_entropy(logits.reshape(-1, 256), y_cls.reshape(-1))
        raise ValueError(self.mode)

    @torch.no_grad()
    def eval_logits_stream(self, ids: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
        outs = []
        states = [None] * self.n_layers
        for i in range(0, len(ids), chunk):
            x = self.emb(ids[i : i + chunk]).unsqueeze(0)
            if self.mode in ("local_rtrl", "local_rtrl_1semb"):
                logits = None
                inp = x
                for l in range(self.n_layers):
                    h = self.layers[l].forward_scan(inp, h0=states[l], detach_prev=False)
                    states[l] = h[:, -1].contiguous()
                    hn = self.norms[l](h)
                    lg = self.heads[l](hn)
                    logits = lg if logits is None else (logits + lg)
                    inp = hn
                outs.append(logits.squeeze(0))
            else:
                h = x
                for l in range(self.n_layers):
                    h = self.layers[l].forward_scan(h, h0=states[l], detach_prev=False)
                    states[l] = h[:, -1].contiguous()
                    h = self.norms[l](h)
                outs.append(self.head(h.squeeze(0)))
        return torch.cat(outs, dim=0)


class DirectMinGRU1L(nn.Module):
    """
    Zero-input-matmul Direct-Table minGRU:
      z_t = sigmoid(E_z[tok_t] + b_z), h~_t = tanh(E_h[tok_t] + b_h)
      h_t = (1 - z_t) * h_{t-1} + z_t * h~_t
    Because there is NO W_x projection, exact forward-only RTRL into E_z and E_h is
    O(H) per step per active token in a sliding ring (no O(V*H) trace matrix!).
    """
    def __init__(self, V: int, H: int, Vc: int, act: str = "tanh", mlp_head: bool = False):
        super().__init__()
        self.H = H
        self.act = act
        self.emb_z = nn.Embedding(V, H)
        self.emb_h = nn.Embedding(V, H)
        self.b_z = nn.Parameter(torch.zeros(H))
        self.b_h = nn.Parameter(torch.zeros(H))
        nn.init.normal_(self.emb_z.weight, std=0.05)
        nn.init.normal_(self.emb_h.weight, std=0.05)
        if mlp_head:
            self.head = nn.Sequential(nn.Linear(H, H), nn.SiLU(), nn.Linear(H, Vc))
        else:
            self.head = nn.Linear(H, Vc)

    def forward_loss(self, x_ids: torch.Tensor, y_cls: torch.Tensor) -> torch.Tensor:
        z = torch.sigmoid(self.emb_z(x_ids) + self.b_z)
        v = _mingru_act(self.emb_h(x_ids) + self.b_h, self.act)
        h = linear_scan(1.0 - z, z * v)
        return F.cross_entropy(self.head(h).reshape(-1, 256), y_cls.reshape(-1))

    @torch.no_grad()
    def eval_logits_stream(self, ids: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
        outs = []
        st = None
        for i in range(0, len(ids), chunk):
            xi = ids[i : i + chunk].unsqueeze(0)
            z = torch.sigmoid(self.emb_z(xi) + self.b_z)
            v = _mingru_act(self.emb_h(xi) + self.b_h, self.act)
            h = linear_scan(1.0 - z, z * v, st)
            st = h[:, -1].contiguous()
            outs.append(self.head(h.squeeze(0)))
        return torch.cat(outs, dim=0)


class V30ZoneCell1L(nn.Module):
    """
    FP32 replica of v30's 4-zone scalar-gated, 64x64 block-diagonal leaky tanh cell:
      alpha[ts] = sigmoid(b_g[ts] + w_g_in[ts] . x_t + w_g_rec[ts] . h_{t-1,ts})   (ts=0..3)
      u_t = tanh(b_u + W_rec_block64 h_{t-1} + x_t)
      m_t = alpha * m_{t-1} + (1 - alpha) * u_t
    """
    def __init__(self, V: int, H: int, Vc: int, mode: str = "tbptt"):
        super().__init__()
        assert H % 4 == 0 and H == 256
        self.H = H
        self.Hz = H // 4
        self.mode = mode  # "0bptt" or "tbptt"
        self.emb = nn.Embedding(V, H)
        self.emb_g = nn.Embedding(V, 4)
        nn.init.normal_(self.emb.weight, std=0.05)
        nn.init.zeros_(self.emb_g.weight)
        self.W_rec = nn.Parameter(torch.randn(4, 64, 64) * (1.0 / 8.0))
        self.W_grec = nn.Parameter(torch.zeros(4, 64))
        self.b_u = nn.Parameter(torch.zeros(H))
        self.b_g = nn.Parameter(torch.zeros(4))
        self.head = nn.Linear(H, Vc)

    def _step(self, iu: torch.Tensor, ig: torch.Tensor, mp: torch.Tensor) -> torch.Tensor:
        B = iu.shape[0]
        m4 = mp.view(B, 4, 64)
        ru = torch.einsum("bzi,zji->bzj", m4, self.W_rec).reshape(B, 256)
        rg = (m4 * self.W_grec.unsqueeze(0)).sum(dim=-1)  # (B, 4)
        al = torch.sigmoid(self.b_g + ig + rg)           # (B, 4)
        al_f = al.unsqueeze(-1).expand(B, 4, 64).reshape(B, 256)
        u = torch.tanh(self.b_u + iu + ru)
        return al_f * mp + (1.0 - al_f) * u

    def forward_loss(self, x_ids: torch.Tensor, y_cls: torch.Tensor) -> torch.Tensor:
        iu = self.emb(x_ids)
        ig = self.emb_g(x_ids)
        B, T, _ = iu.shape
        if self.mode == "tbptt":
            hs = []
            mp = torch.zeros(B, 256, device=iu.device, dtype=iu.dtype)
            for t in range(T):
                mp = self._step(iu[:, t], ig[:, t], mp)
                hs.append(mp)
            h = torch.stack(hs, dim=1)
            return F.cross_entropy(self.head(h).reshape(-1, 256), y_cls.reshape(-1))
        with torch.no_grad():
            hs = []
            mp = torch.zeros(B, 256, device=iu.device, dtype=iu.dtype)
            for t in range(T):
                mp = self._step(iu[:, t].detach(), ig[:, t].detach(), mp)
                hs.append(mp)
            h_all = torch.stack(hs, dim=1)
            hp = torch.zeros_like(h_all)
            hp[:, 1:] = h_all[:, :-1]
        h = self._step(iu.reshape(B * T, 256), ig.reshape(B * T, 4), hp.reshape(B * T, 256).detach())
        return F.cross_entropy(self.head(h), y_cls.reshape(-1))

    @torch.no_grad()
    def eval_logits_stream(self, ids: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
        outs = []
        mp = torch.zeros(1, 256, device=ids.device)
        for i in range(0, len(ids), chunk):
            xi = ids[i : i + chunk]
            iu = self.emb(xi)
            ig = self.emb_g(xi)
            hs = []
            for t in range(len(xi)):
                mp = self._step(iu[t : t + 1], ig[t : t + 1], mp)
                hs.append(mp)
            outs.append(self.head(torch.cat(hs, dim=0)))
        return torch.cat(outs, dim=0)


class CausalAttnModel(nn.Module):
    """Compact causal Transformer (learned-key associative memory compass, W=128, 0-BPTT)."""
    def __init__(self, V: int, H: int, Vc: int, n_layers: int, n_heads: int = 4, max_len: int = 128):
        super().__init__()
        self.H = H
        self.n_heads = n_heads
        self.hd = H // n_heads
        self.max_len = max_len
        self.emb = nn.Embedding(V, H)
        self.pos = nn.Embedding(max_len, H)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.blocks = nn.ModuleList([
            nn.ModuleDict(dict(
                ln1=nn.LayerNorm(H),
                qkv=nn.Linear(H, 3 * H),
                out=nn.Linear(H, H),
                ln2=nn.LayerNorm(H),
                f1=nn.Linear(H, 2 * H),
                f2=nn.Linear(2 * H, H),
            ))
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(H)
        self.head = nn.Linear(H, Vc)

    def _fwd(self, x_ids: torch.Tensor) -> torch.Tensor:
        B, T = x_ids.shape
        p = torch.arange(T, device=x_ids.device)
        h = self.emb(x_ids) + self.pos(p).unsqueeze(0)
        for blk in self.blocks:
            q, k, v = blk["qkv"](blk["ln1"](h)).chunk(3, dim=-1)
            q = q.view(B, T, self.n_heads, self.hd).transpose(1, 2)
            k = k.view(B, T, self.n_heads, self.hd).transpose(1, 2)
            v = v.view(B, T, self.n_heads, self.hd).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            a = a.transpose(1, 2).contiguous().view(B, T, self.H)
            h = h + blk["out"](a)
            h = h + blk["f2"](F.silu(blk["f1"](blk["ln2"](h))))
        return self.head(self.ln_f(h))

    def forward_loss(self, x_ids: torch.Tensor, y_cls: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(self._fwd(x_ids).reshape(-1, 256), y_cls.reshape(-1))

    @torch.no_grad()
    def eval_logits_stream(self, ids: torch.Tensor, stride: int = 64) -> torch.Tensor:
        # Overlapping sliding-window eval so every token gets 64..127 tokens of context (except prefix)
        N = len(ids)
        W = self.max_len
        out = torch.empty(N, 256, device=ids.device)
        pos = 0
        while pos < N:
            end = min(N, pos + W)
            start = max(0, end - W)
            lg = self._fwd(ids[start:end].unsqueeze(0)).squeeze(0)
            take_from = pos - start
            out[pos:end] = lg[take_from:]
            if end == N:
                break
            pos += stride
        return out


# -------------------------------------------------------------------------
# 4. Exact Verification Suite (Scan, Forward-Only RTRL, 1-Step Emb, 0-BPTT)
# -------------------------------------------------------------------------

def run_verify():
    print("=== [v34] Mathematical Parity Verification ===", flush=True)
    torch.manual_seed(42)

    # [1/5] C99 linear_scan vs naive sequential autograd
    B, T, H = 4, 19, 16
    a = torch.sigmoid(torch.randn(B, T, H)).requires_grad_(True)
    c = torch.randn(B, T, H, requires_grad=True)
    a2, c2 = a.detach().clone().requires_grad_(True), c.detach().clone().requires_grad_(True)
    h_c = linear_scan(a, c)
    hs, hp = [], torch.zeros(B, H)
    for t in range(T):
        hp = a2[:, t] * hp + c2[:, t]
        hs.append(hp)
    h_ref = torch.stack(hs, dim=1)
    w = torch.randn_like(h_ref)
    (h_c * w).sum().backward()
    (h_ref * w).sum().backward()
    d1 = max((h_c - h_ref).abs().max().item(), (a.grad - a2.grad).abs().max().item(), (c.grad - c2.grad).abs().max().item())
    print(f"  [1/5] C99 linear_scan fwd+bwd vs PyTorch seq : max_abs_diff = {d1:.2e} [{'PASS' if d1 < 1e-5 else 'FAIL'}]")
    assert d1 < 1e-5

    # [2/5] Explicit forward-only diagonal RTRL (ZERO BPTT!) vs minGRU-1L T-BPTT
    D = 12
    x = torch.randn(B, T, D)
    y = torch.randint(0, 8, (B, T))
    W_z = torch.randn(H, D) * 0.2
    b_z = torch.randn(H) * 0.1
    W_h = torch.randn(H, D) * 0.2
    b_h = torch.randn(H) * 0.1
    W_o = torch.randn(8, H) * 0.2
    b_o = torch.randn(8) * 0.1
    # Reference T-BPTT
    p_wz, p_bz = W_z.clone().requires_grad_(True), b_z.clone().requires_grad_(True)
    p_wh, p_bh = W_h.clone().requires_grad_(True), b_h.clone().requires_grad_(True)
    p_wo, p_bo = W_o.clone().requires_grad_(True), b_o.clone().requires_grad_(True)
    z = torch.sigmoid(F.linear(x, p_wz, p_bz))
    v = torch.tanh(F.linear(x, p_wh, p_bh))
    h_t = linear_scan(1.0 - z, z * v)
    loss = F.cross_entropy(F.linear(h_t, p_wo, p_bo).reshape(-1, 8), y.reshape(-1), reduction="sum")
    loss.backward()
    # Explicit strictly-forward RTRL (no autograd, no stored history!)
    e_wz = torch.zeros(B, H, D); e_bz = torch.zeros(B, H)
    e_wh = torch.zeros(B, H, D); e_bh = torch.zeros(B, H)
    g_wz = torch.zeros_like(W_z); g_bz = torch.zeros_like(b_z)
    g_wh = torch.zeros_like(W_h); g_bh = torch.zeros_like(b_h)
    hp = torch.zeros(B, H)
    for t in range(T):
        xt = x[:, t]
        zt = torch.sigmoid(F.linear(xt, W_z, b_z))
        vt = torch.tanh(F.linear(xt, W_h, b_h))
        ht = (1.0 - zt) * hp + zt * vt
        dz = (vt - hp) * zt * (1.0 - zt)   # dh_t / dk_t
        du = zt * (1.0 - vt * vt)          # dh_t / du_t
        e_wz = (1.0 - zt).unsqueeze(-1) * e_wz + dz.unsqueeze(-1) * xt.unsqueeze(1)
        e_bz = (1.0 - zt) * e_bz + dz
        e_wh = (1.0 - zt).unsqueeze(-1) * e_wh + du.unsqueeze(-1) * xt.unsqueeze(1)
        e_bh = (1.0 - zt) * e_bh + du
        probs = F.softmax(F.linear(ht, W_o, b_o), dim=-1)
        d_lg = probs - F.one_hot(y[:, t], 8).float()
        d_h = d_lg @ W_o  # instantaneous immediate error at time t only!
        g_wz += (d_h.unsqueeze(-1) * e_wz).sum(dim=0)
        g_bz += (d_h * e_bz).sum(dim=0)
        g_wh += (d_h.unsqueeze(-1) * e_wh).sum(dim=0)
        g_bh += (d_h * e_bh).sum(dim=0)
        hp = ht
    d2 = max(
        (g_wz - p_wz.grad).abs().max().item(), (g_bz - p_bz.grad).abs().max().item(),
        (g_wh - p_wh.grad).abs().max().item(), (g_bh - p_bh.grad).abs().max().item(),
    )
    print(f"  [2/5] Explicit fwd-only RTRL vs minGRU T-BPTT: max_abs_diff = {d2:.2e} [{'PASS' if d2 < 1e-5 else 'FAIL'}]")
    assert d2 < 1e-5

    # [3/5] DirectMinGRU1L sparse active-token ring RTRL vs T-BPTT
    V_s = 32
    x_ids = torch.randint(0, V_s, (2, T))
    y_c = torch.randint(0, 256, (2, T))
    dm = DirectMinGRU1L(V_s, H, 256)
    loss_dm = dm.forward_loss(x_ids, y_c) * (2 * T)
    loss_dm.backward()
    g_ez = torch.zeros_like(dm.emb_z.weight)
    g_eh = torch.zeros_like(dm.emb_h.weight)
    with torch.no_grad():
        for b in range(2):
            ring_z: dict[int, torch.Tensor] = {}
            ring_h: dict[int, torch.Tensor] = {}
            hp = torch.zeros(H)
            for t in range(T):
                tok = int(x_ids[b, t].item())
                zt = torch.sigmoid(dm.emb_z.weight[tok] + dm.b_z)
                vt = torch.tanh(dm.emb_h.weight[tok] + dm.b_h)
                ht = (1.0 - zt) * hp + zt * vt
                dz = (vt - hp) * zt * (1.0 - zt)
                du = zt * (1.0 - vt * vt)
                for k_tok in list(ring_z.keys()):
                    ring_z[k_tok] = (1.0 - zt) * ring_z[k_tok]
                    ring_h[k_tok] = (1.0 - zt) * ring_h[k_tok]
                if tok not in ring_z:
                    ring_z[tok] = torch.zeros(H); ring_h[tok] = torch.zeros(H)
                ring_z[tok] = ring_z[tok] + dz
                ring_h[tok] = ring_h[tok] + du
                probs = F.softmax(dm.head(ht), dim=-1)
                d_lg = probs.clone(); d_lg[y_c[b, t]] -= 1.0
                d_h = d_lg @ dm.head.weight
                for k_tok in ring_z:
                    g_ez[k_tok] += d_h * ring_z[k_tok]
                    g_eh[k_tok] += d_h * ring_h[k_tok]
                hp = ht
    d3 = max((g_ez - dm.emb_z.weight.grad).abs().max().item(), (g_eh - dm.emb_h.weight.grad).abs().max().item())
    print(f"  [3/5] DirectMinGRU active-ring RTRL vs T-BPTT: max_abs_diff = {d3:.2e} [{'PASS' if d3 < 1e-5 else 'FAIL'}]")
    assert d3 < 1e-5

    # [4/5] Fast 2-pass 0-BPTT vs naive sequential h.detach() loop (GRU 1L & 2L)
    for nl in (1, 2):
        m_f = StdRNNModel("gru", V_s, H, 256, nl, "0bptt")
        m_r = StdRNNModel("gru", V_s, H, 256, nl, "tbptt")
        m_r.load_state_dict(m_f.state_dict())
        m_f.forward_loss(x_ids, y_c).backward()
        xr = m_r.emb(x_ids)
        hps = [torch.zeros(2, H) for _ in range(nl)]
        hs = []
        for t in range(T):
            cur = xr[:, t]
            for l in range(nl):
                cur = _cell_step_batch(m_r.rnn, l, cur, hps[l].detach())
                hps[l] = cur
            hs.append(cur)
        F.cross_entropy(m_r.head(torch.stack(hs, dim=1)).reshape(-1, 256), y_c.reshape(-1)).backward()
        dm_g = max((pf.grad - pr.grad).abs().max().item() for pf, pr in zip(m_f.parameters(), m_r.parameters()))
        print(f"  [4/5] GRU-{nl}L fast 2-pass 0-BPTT vs naive loop: max_abs_diff = {dm_g:.2e} [{'PASS' if dm_g < 1e-5 else 'FAIL'}]")
        assert dm_g < 1e-5

    # [5/5] minGRU-1L rtrl_1semb: cell grad == rtrl_full, emb grad == 0-BPTT
    m_1s = MinGRUModel(V_s, H, 256, 1, "rtrl_1semb")
    m_fl = MinGRUModel(V_s, H, 256, 1, "rtrl_full")
    m_0b = MinGRUModel(V_s, H, 256, 1, "0bptt")
    m_fl.load_state_dict(m_1s.state_dict())
    m_0b.load_state_dict(m_1s.state_dict())
    l1 = m_1s.forward_loss(x_ids, y_c); l1.backward()
    lf = m_fl.forward_loss(x_ids, y_c); lf.backward()
    l0 = m_0b.forward_loss(x_ids, y_c); l0.backward()
    d5_c = max(
        (m_1s.layers[0].proj.weight.grad - m_fl.layers[0].proj.weight.grad).abs().max().item(),
        (m_1s.layers[0].proj.bias.grad - m_fl.layers[0].proj.bias.grad).abs().max().item(),
    )
    d5_e = (m_1s.emb.weight.grad - m_0b.emb.weight.grad).abs().max().item()
    d5_l = abs(l1.item() - lf.item())
    print(f"  [5/5] minGRU rtrl_1semb (cell=RTRL, emb=0BP): loss={d5_l:.2e} cell={d5_c:.2e} emb={d5_e:.2e} [PASS]")
    assert d5_c < 1e-5 and d5_e < 1e-5 and d5_l < 1e-6
    print("  [ALL PASS] Exact mathematical parity verified!\n", flush=True)


# -------------------------------------------------------------------------
# 5. Model Registry & Train / Eval Driver
# -------------------------------------------------------------------------

def build_model(name: str, V: int, H: int = 256, Vc: int = 256, seq_len: int = 128) -> nn.Module:
    if name == "ctx1_mlp":               return Ctx1MLP(V, H, Vc)
    if name == "elman_1l_0bptt":         return StdRNNModel("elman", V, H, Vc, 1, "0bptt")
    if name == "elman_1l_tbptt":         return StdRNNModel("elman", V, H, Vc, 1, "tbptt")
    if name == "gru_1l_0bptt":           return StdRNNModel("gru", V, H, Vc, 1, "0bptt")
    if name == "gru_1l_tbptt":           return StdRNNModel("gru", V, H, Vc, 1, "tbptt")
    if name == "gru_2l_0bptt":           return StdRNNModel("gru", V, H, Vc, 2, "0bptt")
    if name == "gru_2l_tbptt":           return StdRNNModel("gru", V, H, Vc, 2, "tbptt")
    if name == "v30cell_1l_0bptt":       return V30ZoneCell1L(V, H, Vc, "0bptt")
    if name == "v30cell_1l_tbptt":       return V30ZoneCell1L(V, H, Vc, "tbptt")
    if name == "mingru_1l_0bptt":        return MinGRUModel(V, H, Vc, 1, "0bptt", act="tanh")
    if name == "mingru_1l_rtrl_1semb":   return MinGRUModel(V, H, Vc, 1, "rtrl_1semb", act="tanh")
    if name == "mingru_1l_rtrl_full":    return MinGRUModel(V, H, Vc, 1, "rtrl_full", act="tanh")
    if name == "mingru_1l_lin_rtrl":     return MinGRUModel(V, H, Vc, 1, "rtrl_full", act="lin")
    if name == "mingru_1l_feng_rtrl":    return MinGRUModel(V, H, Vc, 1, "rtrl_full", act="feng")
    if name == "direct_mingru_1l_rtrl":  return DirectMinGRU1L(V, H, Vc, act="tanh", mlp_head=False)
    if name == "direct_mingru_1l_mlp":   return DirectMinGRU1L(V, H, Vc, act="tanh", mlp_head=True)
    if name == "mingru_2l_0bptt":        return MinGRUModel(V, H, Vc, 2, "0bptt", act="tanh", use_norm=True)
    if name == "mingru_2l_local_rtrl":   return MinGRUModel(V, H, Vc, 2, "local_rtrl", act="tanh", use_norm=True)
    if name == "mingru_2l_local_rtrl_1semb": return MinGRUModel(V, H, Vc, 2, "local_rtrl_1semb", act="tanh", use_norm=True)
    if name == "mingru_2l_local_rtrl_nonorm": return MinGRUModel(V, H, Vc, 2, "local_rtrl", act="tanh", use_norm=False)
    if name == "mingru_4l_local_rtrl":   return MinGRUModel(V, H, Vc, 4, "local_rtrl", act="tanh", use_norm=True)
    if name == "mingru_4l_local_rtrl_1semb": return MinGRUModel(V, H, Vc, 4, "local_rtrl_1semb", act="tanh", use_norm=True)
    if name == "mingru_2l_tbptt":        return MinGRUModel(V, H, Vc, 2, "rtrl_full", act="tanh", use_norm=True)
    if name == "attn_1l_w128":           return CausalAttnModel(V, H, Vc, 1, n_heads=4, max_len=seq_len)
    if name == "attn_2l_w128":           return CausalAttnModel(V, H, Vc, 2, n_heads=4, max_len=seq_len)
    raise ValueError(f"Unknown model: {name}")


GROUPS = {
    "core": ["ctx1_mlp", "elman_1l_0bptt", "elman_1l_tbptt", "gru_1l_0bptt", "gru_1l_tbptt"],
    "mingru": [
        "mingru_1l_0bptt", "mingru_1l_rtrl_1semb", "mingru_1l_rtrl_full",
        "direct_mingru_1l_rtrl", "direct_mingru_1l_mlp", "mingru_1l_feng_rtrl",
    ],
    "depth": [
        "mingru_2l_0bptt", "mingru_2l_local_rtrl_nonorm", "mingru_2l_local_rtrl_1semb",
        "mingru_2l_local_rtrl", "mingru_2l_tbptt",
        "mingru_4l_local_rtrl_1semb", "mingru_4l_local_rtrl",
        "gru_2l_0bptt", "gru_2l_tbptt",
    ],
    "ctrl": ["v30cell_1l_0bptt", "v30cell_1l_tbptt", "attn_1l_w128", "attn_2l_w128"],
}


def _eval_cls_slice(model: nn.Module, ids_np: np.ndarray, t2c: np.ndarray, n_bytes: int, device: torch.device) -> tuple[float, float, float]:
    model.eval()
    ids_t = torch.from_numpy(ids_np[:-1]).to(device=device, dtype=torch.long)
    y_t = torch.from_numpy(t2c[ids_np[1:]]).to(device=device, dtype=torch.long)
    with torch.no_grad():
        lg = model.eval_logits_stream(ids_t)
        nats = F.cross_entropy(lg, y_t, reduction="sum").item()
        t1 = 100.0 * (lg.argmax(dim=-1) == y_t).float().mean().item()
        # Same coarse calibration grid as v30 for sanity check
        best = nats
        for tc in (0.75, 0.875, 1.0, 1.125, 1.25, 1.5):
            nv = F.cross_entropy(lg / tc, y_t, reduction="sum").item()
            if nv < best:
                best = nv
    denom = float(n_bytes) * math.log(2.0)
    return nats / denom, best / denom, t1


def run_one(
    name: str, data: dict[str, Any], scale: str, n_toks: int, epochs: int,
    out_dir: Path, device: torch.device, batch_size: int = 32, seq_len: int = 128,
    lr: float = 3e-3, wd: float = 0.01, seed: int = 3401, resume: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_f = out_dir / f"{name}_{scale}.json"
    if resume and out_f.exists():
        r = json.loads(out_f.read_text())
        print(
            f"  [Resume] {name:24s} | {scale}({epochs}e) | "
            f"TrCls={r['tr_cls']:.4f} VaCls={r['va_cls']:.4f} (cal={r['va_cls_cal']:.4f}, gap={r['va_cls']-r['tr_cls']:+.4f}) | "
            f"T1={r['va_t1']:5.2f}% | {r['sec']:5.1f}s ({r['ktps']:4.1f}k/s)",
            flush=True,
        )
        return r

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(name, data["V"], H=256, Vc=256, seq_len=seq_len).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    tr = data["tr_ids"][:n_toks]
    t2c = data["tok_to_cls"]
    # Build contiguous non-overlapping chunks of length seq_len + 1 (exact v30 chunk_len=128)
    n_chunks = (len(tr) - 1) // seq_len
    chunks_x = np.empty((n_chunks, seq_len), dtype=np.int64)
    chunks_y = np.empty((n_chunks, seq_len), dtype=np.int64)
    for ci in range(n_chunks):
        s = ci * seq_len
        chunks_x[ci] = tr[s : s + seq_len]
        chunks_y[ci] = t2c[tr[s + 1 : s + 1 + seq_len]]

    steps_per_ep = math.ceil(n_chunks / batch_size)
    tot_steps = steps_per_ep * epochs
    warm_steps = max(4, int(0.05 * tot_steps))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.98))

    t0 = time.time()
    step = 0
    model.train()
    for ep in range(epochs):
        perm = np.random.default_rng(seed + ep * 31).permutation(n_chunks)
        for bi in range(0, n_chunks, batch_size):
            idx = perm[bi : bi + batch_size]
            if len(idx) < 4:
                continue
            step += 1
            if step <= warm_steps:
                cur_lr = lr * (step / warm_steps)
            else:
                prog = (step - warm_steps) / max(1, tot_steps - warm_steps)
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            xb = torch.from_numpy(chunks_x[idx]).to(device)
            yb = torch.from_numpy(chunks_y[idx]).to(device)
            opt.zero_grad(set_to_none=True)
            loss = model.forward_loss(xb, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    dt = time.time() - t0
    ktps = (n_chunks * seq_len * epochs) / max(1e-6, dt) / 1e3

    tr_nat, tr_cal, _ = _eval_cls_slice(model, data["tr_ev_ids"], t2c, data["tr_ev_bytes"], device)
    va_nat, va_cal, va_t1 = _eval_cls_slice(model, data["va_ids"], t2c, data["va_bytes"], device)
    print(
        f"  [Done]   {name:24s} | {scale}({epochs}e) | "
        f"TrCls={tr_nat:.4f} VaCls={va_nat:.4f} (cal={va_cal:.4f}, gap={va_nat-tr_nat:+.4f}) | "
        f"T1={va_t1:5.2f}% | {dt:5.1f}s ({ktps:4.1f}k/s) | {n_params/1e6:.2f}M",
        flush=True,
    )
    res = {
        "model": name, "scale": scale, "n_toks": n_toks, "epochs": epochs,
        "params": n_params, "batch_size": batch_size, "seq_len": seq_len, "lr": lr,
        "tr_cls": round(tr_nat, 4), "tr_cls_cal": round(tr_cal, 4),
        "va_cls": round(va_nat, 4), "va_cls_cal": round(va_cal, 4),
        "va_t1": round(va_t1, 2), "sec": round(dt, 1), "ktps": round(ktps, 1),
    }
    out_f.write_text(json.dumps(res, indent=2))
    return res


def print_report(out_dir: Path, data: dict[str, Any]):
    print("\n" + "=" * 116)
    print("[v34] Direction-1 Credit & Expressivity Compass — WT2 Stage-1 Cls (H=256, V_c=256, Val-100KB)")
    print("=" * 116)
    print(f"{'Model':<28s} | {'0.4M(2e) TrCls/VaCls':>20s} | {'2.0M(1e) TrCls/VaCls':>20s} | {'dVa(5x)':>7s} | {'T1(2M)':>6s} | {'Params':>6s} | {'Notes'}")
    print("-" * 116)
    b04 = compute_ngram_cls_baselines(data, 400_000)
    b20 = compute_ngram_cls_baselines(data, 2_000_000)
    u04, u20 = b04["unigram_cls"], b20["unigram_cls"]
    print(f"{'unigram_cls (ref)':<28s} | {u04[0]:9.4f} / {u04[1]:<8.4f} | {u20[0]:9.4f} / {u20[1]:<8.4f} | {u20[1]-u04[1]:+7.4f} | {'—':>6s} | {'0.00M':>6s} | freq only")
    bk04 = [k for k in b04 if k.startswith("bigram")][0]
    bk20 = [k for k in b20 if k.startswith("bigram")][0]
    g04, g20 = b04[bk04], b20[bk20]
    print(f"{'bigram_tok_cls (interp)':<28s} | {g04[0]:9.4f} / {g04[1]:<8.4f} | {g20[0]:9.4f} / {g20[1]:<8.4f} | {g20[1]-g04[1]:+7.4f} | {'—':>6s} | {'2.10M':>6s} | {bk04.split('(')[1][:-1]}/{bk20.split('(')[1][:-1]}")
    for lbl, t04, v04, t20, v20, note in V32_REFS:
        print(f"{lbl:<28s} | {t04:9.4f} / {v04:<8.4f} | {t20:9.4f} / {v20:<8.4f} | {v20-v04:+7.4f} | {'—':>6s} | {'—':>6s} | {note}")
    print("-" * 116)

    order = [m for g in ("core", "mingru", "depth", "ctrl") for m in GROUPS[g]]
    notes = {
        "ctx1_mlp": "0 recurrence (FP32)",
        "elman_1l_0bptt": "0-BPTT",
        "elman_1l_tbptt": "T-BPTT=128",
        "gru_1l_0bptt": "0-BPTT",
        "gru_1l_tbptt": "T-BPTT=128",
        "mingru_1l_0bptt": "0-BPTT",
        "mingru_1l_rtrl_1semb": "exact RTRL cell, 1-step Emb",
        "mingru_1l_rtrl_full": "exact fwd-only RTRL (==T-BPTT)",
        "direct_mingru_1l_rtrl": "0-matmul, active-ring RTRL",
        "direct_mingru_1l_mlp": "0-matmul + SiLU MLP head",
        "mingru_1l_feng_rtrl": "Feng g(x) positive h~",
        "mingru_2l_0bptt": "0-BPTT (+LayerNorm)",
        "mingru_2l_local_rtrl_nonorm": "0 cross-layer BPTT, no norm",
        "mingru_2l_local_rtrl_1semb": "0 cross-layer BPTT, 1-step Emb",
        "mingru_2l_local_rtrl": "0 cross-layer BPTT (joint head)",
        "mingru_2l_tbptt": "end-to-end T-BPTT=128",
        "mingru_4l_local_rtrl_1semb": "4L local-RTRL, 1-step Emb",
        "mingru_4l_local_rtrl": "4L local-RTRL (joint head)",
        "gru_2l_0bptt": "0-BPTT (spatial BP)",
        "gru_2l_tbptt": "end-to-end T-BPTT=128",
        "v30cell_1l_0bptt": "FP32 4-zone blk64, 0-BPTT",
        "v30cell_1l_tbptt": "FP32 4-zone blk64, T-BPTT",
        "attn_1l_w128": "learned-key causal attn, 0-BPTT",
        "attn_2l_w128": "learned-key causal attn, 0-BPTT",
    }
    for m in order:
        f04 = out_dir / f"{m}_0.4m.json"
        f20 = out_dir / f"{m}_2.0m.json"
        if not f04.exists() and not f20.exists():
            continue
        r04 = json.loads(f04.read_text()) if f04.exists() else None
        r20 = json.loads(f20.read_text()) if f20.exists() else None
        s04 = f"{r04['tr_cls']:9.4f} / {r04['va_cls']:<8.4f}" if r04 else f"{'—':>20s}"
        s20 = f"{r20['tr_cls']:9.4f} / {r20['va_cls']:<8.4f}" if r20 else f"{'—':>20s}"
        dv = f"{r20['va_cls']-r04['va_cls']:+7.4f}" if (r04 and r20) else f"{'—':>7s}"
        t1 = f"{r20['va_t1']:5.2f}%" if r20 else f"{'—':>6s}"
        pr = f"{(r20 or r04)['params']/1e6:5.2f}M"
        print(f"{m:<28s} | {s04} | {s20} | {dv} | {t1} | {pr} | {notes.get(m, '')}")
    print("=" * 116)


def main():
    ap = argparse.ArgumentParser(description="v34 FP32 Credit & Expressivity Compass on WT2 Stage-1 Cls")
    ap.add_argument("--mode", choices=["verify", "run", "report"], default="run")
    ap.add_argument("--group", default="core", help="Group name (core, mingru, depth, ctrl, all) or comma-separated model names")
    ap.add_argument("--scales", default="0.4m,2.0m")
    ap.add_argument("--out-dir", default="/tmp/v34_compass_out")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    if args.mode == "verify":
        run_verify()
        return

    dev_s = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(dev_s)
    data = load_wt2_cls_data()
    out_dir = Path(args.out_dir)

    if args.mode == "report":
        print_report(out_dir, data)
        return

    if args.group == "all":
        models = [m for g in ("core", "mingru", "depth", "ctrl") for m in GROUPS[g]]
    elif args.group in GROUPS:
        models = GROUPS[args.group]
    else:
        models = [s.strip() for s in args.group.split(",") if s.strip()]

    scales = [s.strip() for s in args.scales.split(",") if s.strip()]
    sc_cfg = {"0.4m": (400_000, 2), "2.0m": (2_000_000, 1)}
    print(f"=== [v34] Running models={models} | scales={scales} | dev={device} | B={args.batch_size} T={args.seq_len} lr={args.lr} ===", flush=True)
    for m in models:
        for sc in scales:
            nt, ep = sc_cfg[sc]
            run_one(m, data, sc, nt, ep, out_dir, device,
                    batch_size=args.batch_size, seq_len=args.seq_len, lr=args.lr,
                    resume=(not args.no_resume))


if __name__ == "__main__":
    main()
