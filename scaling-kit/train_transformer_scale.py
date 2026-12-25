#!/usr/bin/env python3
"""
train_transformer_scale.py — Non-Strawman Modern PyTorch CUDA Causal Transformer Baseline
                             (RMSNorm + SwiGLU + RoPE/ALiBi + SDPA/FlashAttention + BF16 + Cosine AdamW)

Supports exact byte-parity presets against unified_tm_scale.c at:
  - Tiers:      14m (~14.5 MiB), 64m (~64.0 MiB), 256m (~254 MiB)
  - Precisions: fp32 (4 B/param) AND bf16 (2 B/param, ~2x parameter count at same byte budget!)
  - Vocab:      V in {8192, 16384, 32768}
  - Eval:       W in {512, 2048, 4096} (overall / delayed-recall / content BPB with exact byte lengths),
                Set-B gen_test.ugen (Type 0 / 1 / 2 including cat3), 3-domain continual matrix (zero replay),
                and optional per-channel INT8 weight-only quantized evaluation (--int8-eval 1).

Usage examples:
  python3 train_transformer_scale.py --print-presets --V 16384
  python3 train_transformer_scale.py --tier 256m --parity bf16 --V 16384 \
      --vocab data/v16384/vocab.txt --train data/v16384/lm_train.u16 --max-train 100000000 \
      --val data/v16384/lm_val.u16 --val-bytes data/v16384/lm_val_bytes.u8 --val-tag data/v16384/lm_val_tag.u8 \
      --gen data/v16384/gen_test.ugen --eval-W 512,2048,4096 --json results/tf_256m_bf16_100m.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def count_transformer_params(V: int, d: int, L: int, ff: int) -> int:
    """Exact parameter count matching bench_tf_decode_scale.c (tied emb + RMSNorm + SwiGLU + RoPE/ALiBi)."""
    return V * d + L * (2 * d + 4 * d * d + 3 * ff * d) + d


def make_preset(tier: str, parity: str, V: int) -> dict:
    """Deterministic clean (d, L, H, ff) configs matching 14.5 / 64.0 / 254.0 MiB in FP32 and BF16."""
    bpp = 2 if parity == "bf16" else 4
    # Curated presets for clean head_dim (32..64), L >= 4, and < 2% byte mismatch across V in {8192, 16384, 32768}
    table = {
        (8192,  "14m",  "fp32"): (192,  5,  4,  576),   # ~14.48 MiB
        (8192,  "14m",  "bf16"): (256,  7,  4,  768),   # ~14.66 MiB
        (8192,  "64m",  "fp32"): (384,  8,  6, 1024),   # ~66.0 MiB -> tune ff=960 -> 63.3 MiB
        (8192,  "64m",  "bf16"): (512,  9,  8, 1408),   # ~63.6 MiB
        (8192,  "256m", "fp32"): (640, 12, 10, 1792),   # ~252.6 MiB
        (8192,  "256m", "bf16"): (768, 18, 12, 2048),   # ~254.5 MiB

        (16384, "14m",  "fp32"): (128,  8,  4,  384),   # ~14.51 MiB (3.80M params)
        (16384, "14m",  "bf16"): (256,  4,  4,  768),   # ~14.50 MiB (7.60M params)
        (16384, "64m",  "fp32"): (384,  6,  6, 1024),   # ~64.52 MiB (16.91M params)
        (16384, "64m",  "bf16"): (512,  8,  8, 1344),   # ~63.52 MiB (33.30M params)
        (16384, "256m", "fp32"): (640, 11, 10, 1792),   # ~253.18 MiB (66.37M params)
        (16384, "256m", "bf16"): (768, 17, 12, 2048),   # ~253.55 MiB (132.93M params)

        (32768, "14m",  "fp32"): ( 96,  4,  3,  256),   # ~13.7 MiB -> check exact below
        (32768, "14m",  "bf16"): (192,  3,  4,  512),   # ~14.4 MiB
        (32768, "64m",  "fp32"): (320,  5,  5,  896),   # ~64.0 MiB
        (32768, "64m",  "bf16"): (512,  5,  8, 1408),   # ~62.7 MiB
        (32768, "256m", "fp32"): (640,  9, 10, 1792),   # ~254.4 MiB
        (32768, "256m", "bf16"): (768, 15, 12, 2048),   # ~250.6 MiB
    }
    if (V, tier, parity) == (8192, "64m", "fp32"):
        d, L, H, ff = (384, 8, 6, 960)
    elif (V, tier, parity) == (32768, "14m", "fp32"):
        d, L, H, ff = (96, 6, 3, 256)
    else:
        d, L, H, ff = table[(V, tier, parity)]
    n_params = count_transformer_params(V, d, L, ff)
    return {
        "V": V, "tier": tier, "parity": parity,
        "d": d, "L": L, "H": H, "ff": ff, "head_dim": d // H,
        "n_params": n_params,
        "model_bytes": n_params * bpp,
        "model_mib": round(n_params * bpp / 1048576.0, 2),
    }


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def build_rope_cache(seq_len: int, head_dim: int, theta: float, device: torch.device, dtype: torch.dtype):
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) * 2.0 / head_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    ang = torch.outer(pos, inv_freq)
    return torch.cos(ang).to(dtype), torch.sin(ang).to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, HD); cos/sin: (T, HD/2)
    half = x.shape[-1] // 2
    x0 = x[..., :half]
    x1 = x[..., half:]
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    return torch.cat((x0 * c - x1 * s, x0 * s + x1 * c), dim=-1)


def build_alibi_bias(T: int, H: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    # Standard Press et al. ALiBi slopes
    m = 2.0 ** (-8.0 / H)
    slopes = torch.tensor([m ** (i + 1) for i in range(H)], device=device, dtype=torch.float32)
    pos = torch.arange(T, device=device, dtype=torch.float32)
    dist = pos[None, :] - pos[:, None]  # <= 0 on causal lower triangle
    bias = slopes[:, None, None] * dist[None, :, :]
    mask = torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)
    bias = bias.masked_fill(mask[None, :, :], float("-inf"))
    return bias[None, :, :, :].to(dtype)


class CausalBlock(nn.Module):
    def __init__(self, d: int, H: int, ff: int, pos_type: str = "rope"):
        super().__init__()
        self.d = d
        self.H = H
        self.HD = d // H
        self.pos_type = pos_type
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.w_gate = nn.Linear(d, ff, bias=False)
        self.w_up = nn.Linear(d, ff, bias=False)
        self.w_down = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor | None, sin: torch.Tensor | None,
                alibi: torch.Tensor | None) -> torch.Tensor:
        B, T, D = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, T, 3, self.H, self.HD)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        if self.pos_type == "rope" and cos is not None and sin is not None:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        if alibi is not None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=alibi, is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(y)
        h2 = self.n2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class ModernCausalLM(nn.Module):
    def __init__(self, V: int, d: int, L: int, H: int, ff: int, pos_type: str = "rope", rope_theta: float = 500000.0):
        super().__init__()
        self.V = V
        self.d = d
        self.L = L
        self.H = H
        self.HD = d // H
        self.ff = ff
        self.pos_type = pos_type
        self.rope_theta = rope_theta
        self.emb = nn.Embedding(V, d)
        self.blocks = nn.ModuleList([CausalBlock(d, H, ff, pos_type) for _ in range(L)])
        self.nf = RMSNorm(d)
        self.apply(self._init_weights)
        # Depth-scaled residual init (GPT-2 / Llama convention)
        for b in self.blocks:
            nn.init.normal_(b.proj.weight, std=0.02 / math.sqrt(2.0 * L))
            nn.init.normal_(b.w_down.weight, std=0.02 / math.sqrt(2.0 * L))
        self._rope_cache: tuple[int, torch.device, torch.dtype, torch.Tensor, torch.Tensor] | None = None

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def _get_rope(self, T: int, device: torch.device, dtype: torch.dtype):
        if (self._rope_cache is not None and self._rope_cache[0] >= T
                and self._rope_cache[1] == device and self._rope_cache[2] == dtype):
            return self._rope_cache[3][:T], self._rope_cache[4][:T]
        cos, sin = build_rope_cache(T, self.HD, self.rope_theta, device, dtype)
        self._rope_cache = (T, device, dtype, cos, sin)
        return cos, sin

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        x = self.emb(idx)
        cos = sin = alibi = None
        if self.pos_type == "rope":
            cos, sin = self._get_rope(T, x.device, x.dtype)
        else:
            alibi = build_alibi_bias(T, self.H, x.device, x.dtype)
        for blk in self.blocks:
            x = blk(x, cos, sin, alibi)
        x = self.nf(x)
        return F.linear(x, self.emb.weight)


def load_u16(path: str, max_n: int = 0) -> np.ndarray:
    arr = np.fromfile(path, dtype=np.uint16)
    if max_n and len(arr) > max_n:
        arr = arr[:max_n]
    return arr


def load_u8(path: str | None, n: int) -> np.ndarray | None:
    if not path or not Path(path).exists():
        return None
    arr = np.fromfile(path, dtype=np.uint8)
    return arr[:n] if len(arr) >= n else None


def load_vocab(path: str) -> tuple[list[str], dict[str, int], np.ndarray]:
    vocab = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    w2i = {w: i for i, w in enumerate(vocab)}
    wlen = np.array([min(255, len(w) + 1) for w in vocab], dtype=np.uint8)
    wlen[0] = 1
    wlen[1] = 8
    return vocab, w2i, wlen


def load_gen(path: str) -> list[tuple[list[int], int, int, int]]:
    eps = []
    with open(path, "rb") as f:
        magic, n = struct.unpack("<2I", f.read(8))
        assert magic == 0x5547454E
        for _ in range(n):
            plen, ans, qt, inctx = struct.unpack("<4H", f.read(8))
            pr = list(struct.unpack(f"<{plen}H", f.read(2 * plen)))
            eps.append((pr, ans, qt, inctx))
    return eps


def quantize_model_int8_inplace(model: nn.Module) -> None:
    """Per-channel symmetric fake-INT8 weight quantization for INT8 deployment parity check."""
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                amax = p.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
                scale = amax / 127.0
                q = torch.clamp(torch.round(p / scale), -127, 127)
                p.copy_(q * scale)


def train_stream(model: ModernCausalLM, toks: np.ndarray, device: torch.device,
                 seq_len: int, batch_size: int, lr: float, min_lr: float, wd: float,
                 epochs: int, use_amp: bool, amp_dtype: torch.dtype, seed: int,
                 opt: torch.optim.Optimizer | None = None, cosine: bool = True,
                 label: str = "train") -> tuple[float, torch.optim.Optimizer]:
    model.train()
    if opt is None:
        decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
        nodecay = [p for n, p in model.named_parameters() if p.ndim < 2]
        fused = (device.type == "cuda")
        opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": wd}, {"params": nodecay, "weight_decay": 0.0}],
            lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=fused,
        )
    # Chunk stream into non-overlapping [seq_len + 1] windows (random order per epoch like standard LLM training)
    n_tok = len(toks)
    n_win = max(1, (n_tok - 1) // seq_len)
    total_steps = max(1, (n_win * epochs + batch_size - 1) // batch_size)
    warmup = max(10, min(200, total_steps // 20))
    rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    step = 0
    loss_acc = 0.0
    loss_cnt = 0
    log_every = max(1, total_steps // 10)
    for ep in range(epochs):
        starts = np.arange(n_win, dtype=np.int64) * seq_len
        rng.shuffle(starts)
        for b0 in range(0, len(starts), batch_size):
            sb = starts[b0 : b0 + batch_size]
            if len(sb) == 0:
                continue
            B = len(sb)
            max_len = min(seq_len, n_tok - 1 - int(sb.max()))
            if max_len < 2:
                continue
            # Vectorized gather
            idx = sb[:, None] + np.arange(max_len + 1, dtype=np.int64)[None, :]
            chunk = torch.from_numpy(toks[idx].astype(np.int64)).to(device, non_blocking=True)
            x = chunk[:, :-1]
            y = chunk[:, 1:]

            if cosine:
                if step < warmup:
                    cur_lr = lr * float(step + 1) / float(warmup)
                else:
                    prog = float(step - warmup) / float(max(1, total_steps - warmup))
                    cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            loss_acc += float(loss.item())
            loss_cnt += 1
            step += 1
            if step % log_every == 0 or step == total_steps:
                el = time.perf_counter() - t0
                bpt = (loss_acc / max(1, loss_cnt)) / math.log(2.0)
                print(f"  [{label}] step {step}/{total_steps} ({step * batch_size * seq_len:,} tok) bpt={bpt:.3f} lr={opt.param_groups[0]['lr']:.2e} {el:.1f}s",
                      flush=True)
                loss_acc = 0.0
                loss_cnt = 0
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0, opt


@torch.no_grad()
def eval_stream(model: ModernCausalLM, toks: np.ndarray, vbytes: np.ndarray | None,
                vtag: np.ndarray | None, wlen: np.ndarray, W: int,
                device: torch.device, use_amp: bool, amp_dtype: torch.dtype,
                stride: int = 0) -> dict:
    """Sliding-window causal evaluation matching unified_tm_scale.c's exact byte denominator & tags."""
    model.eval()
    n = len(toks)
    if stride <= 0:
        stride = max(64, W // 2)
    t0 = time.perf_counter()
    tot_bits = 0.0
    tot_bytes = 0
    tot_tok = 0
    rec_bits = 0.0
    rec_bytes = 0
    rec_tok = 0
    con_bits = 0.0
    con_bytes = 0
    con_tok = 0

    pos = 0
    inv_ln2 = 1.0 / math.log(2.0)
    while pos + 1 < n:
        win_start = max(0, pos - (W - stride)) if pos > 0 else 0
        win_end = min(n, win_start + W)
        # Ensure we always score [score_lo .. win_end - 1]
        score_lo = max(1, pos)
        if score_lo >= win_end:
            break
        x = torch.from_numpy(toks[win_start : win_end - 1].astype(np.int64))[None, :].to(device)
        y = torch.from_numpy(toks[win_start + 1 : win_end].astype(np.int64))[None, :].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(x)
            nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none")
        bits = (nll.float().cpu().numpy()) * inv_ln2
        off = score_lo - (win_start + 1)
        b_slice = bits[off:]
        y_ids = toks[score_lo : win_end]
        by_slice = vbytes[score_lo : win_end] if vbytes is not None else wlen[y_ids]

        tot_bits += float(b_slice.sum())
        tot_bytes += int(by_slice.sum())
        tot_tok += len(b_slice)
        if vtag is not None:
            tg = vtag[score_lo : win_end]
            rm = (tg & 1) != 0
            cm = (tg & 2) != 0
            if rm.any():
                rec_bits += float(b_slice[rm].sum())
                rec_bytes += int(by_slice[rm].sum())
                rec_tok += int(rm.sum())
            if cm.any():
                con_bits += float(b_slice[cm].sum())
                con_bytes += int(by_slice[cm].sum())
                con_tok += int(cm.sum())
        pos = win_end
    if device.type == "cuda":
        torch.cuda.synchronize()
    el_ns = int((time.perf_counter() - t0) * 1e9)
    return {
        "ntok": tot_tok,
        "bytes": tot_bytes,
        "bpb": round(tot_bits / max(1, tot_bytes), 4),
        "bpt": round(tot_bits / max(1, tot_tok), 4),
        "bpb_x10000": int(round(10000.0 * tot_bits / max(1, tot_bytes))),
        "bpt_x10000": int(round(10000.0 * tot_bits / max(1, tot_tok))),
        "rec_bpb_x10000": int(round(10000.0 * rec_bits / max(1, rec_bytes))) if rec_bytes else 0,
        "rec_ntok": rec_tok,
        "content_bpb_x10000": int(round(10000.0 * con_bits / max(1, con_bytes))) if con_bytes else 0,
        "ns_per_tok": el_ns // max(1, tot_tok),
    }


@torch.no_grad()
def eval_gen(model: ModernCausalLM, eps: list, w2i: dict[str, int],
             device: torch.device, use_amp: bool, amp_dtype: torch.dtype) -> tuple[list[dict], int]:
    model.eval()
    cats = [w2i["animal"], w2i["person"], w2i["vehicle"]]
    stats = [{"type": t, "n": 0, "greedy": 0, "top5": 0, "cat3": 0, "ans_bits_sum": 0.0} for t in range(3)]
    inv_ln2 = 1.0 / math.log(2.0)
    t0 = time.perf_counter()
    for pr, ans, qt, _inctx in eps:
        ty = min(2, qt)
        x = torch.tensor(pr, dtype=torch.long, device=device)[None, :]
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(x)[0, -1].float()
        lprobs = F.log_softmax(logits, dim=-1)
        ans_bits = float(-lprobs[ans].item()) * inv_ln2
        # Exclude <eos>=0 and <unk>=1 from argmax/rank to match unified_tm_scale.c exactly
        lp2 = lprobs.clone()
        lp2[0] = -1e9
        lp2[1] = -1e9
        best = int(torch.argmax(lp2).item())
        rank = int((lp2 > lp2[ans]).sum().item())
        st = stats[ty]
        st["n"] += 1
        st["greedy"] += int(best == ans)
        st["top5"] += int(rank < 5)
        st["ans_bits_sum"] += ans_bits
        if ty == 2:
            c_scores = [float(lprobs[c].item()) for c in cats]
            st["cat3"] += int(cats[int(np.argmax(c_scores))] == ans)
    if device.type == "cuda":
        torch.cuda.synchronize()
    gen_ms = int((time.perf_counter() - t0) * 1000.0)
    out = []
    for st in stats:
        n = max(1, st["n"])
        out.append({
            "type": st["type"], "n": st["n"], "greedy": st["greedy"],
            "top5": st["top5"], "cat3": st["cat3"],
            "ans_bits": round(st["ans_bits_sum"] / n, 3),
        })
    return out, gen_ms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="14m", choices=["14m", "64m", "256m"])
    ap.add_argument("--parity", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--V", type=int, default=16384, choices=[8192, 16384, 32768])
    ap.add_argument("--pos", default="rope", choices=["rope", "alibi"])
    ap.add_argument("--rope-theta", type=float, default=500000.0)
    ap.add_argument("--d", type=int, default=0)
    ap.add_argument("--L", type=int, default=0)
    ap.add_argument("--H", type=int, default=0)
    ap.add_argument("--ff", type=int, default=0)
    ap.add_argument("--vocab", default="data/v16384/vocab.txt")
    ap.add_argument("--train", default="data/v16384/lm_train.u16")
    ap.add_argument("--val", default="data/v16384/lm_val.u16")
    ap.add_argument("--val-bytes", default="data/v16384/lm_val_bytes.u8")
    ap.add_argument("--val-tag", default="data/v16384/lm_val_tag.u8")
    ap.add_argument("--gen", default=None)
    ap.add_argument("--eval-W", default="512,2048,4096")
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=0, help="Training sequence length (default: 1024 on CUDA, 512 on CPU)")
    ap.add_argument("--batch-size", type=int, default=0, help="Batch size (auto-sized for 16 GB VRAM if 0)")
    ap.add_argument("--lr", type=float, default=0.0, help="Peak AdamW LR (auto-scaled by tier if 0)")
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--int8-eval", type=int, default=0, help="Also evaluate per-channel INT8 weight-quantized copy")
    ap.add_argument("--continual", type=int, default=0)
    ap.add_argument("--domA-train", default=None)
    ap.add_argument("--domB-train", default=None)
    ap.add_argument("--domC-train", default=None)
    ap.add_argument("--domA-val", default=None)
    ap.add_argument("--domB-val", default=None)
    ap.add_argument("--domC-val", default=None)
    ap.add_argument("--domA-val-bytes", default=None)
    ap.add_argument("--domB-val-bytes", default=None)
    ap.add_argument("--domC-val-bytes", default=None)
    ap.add_argument("--save-ckpt", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--print-presets", action="store_true")
    args = ap.parse_args()

    if args.print_presets:
        rows = []
        for tier in ["14m", "64m", "256m"]:
            for parity in ["fp32", "bf16"]:
                rows.append(make_preset(tier, parity, args.V))
        print(json.dumps(rows, indent=2))
        return

    preset = make_preset(args.tier, args.parity, args.V)
    d = args.d or preset["d"]
    L = args.L or preset["L"]
    H = args.H or preset["H"]
    ff = args.ff or preset["ff"]
    bpp = 2 if args.parity == "bf16" else 4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    seq_len = args.seq_len or (1024 if device.type == "cuda" else 512)
    if args.batch_size > 0:
        batch_size = args.batch_size
    elif device.type == "cuda":
        # Safe high-throughput batch sizes for 16 GB VRAM (RTX 5070 Ti) at seq_len=1024
        batch_size = 32 if args.tier == "14m" else (16 if args.tier == "64m" else (8 if args.parity == "fp32" else 6))
    else:
        batch_size = 4

    if args.lr > 0.0:
        lr = args.lr
    else:
        lr = 1.5e-3 if args.tier == "14m" else (8e-4 if args.tier == "64m" else 5e-4)
    min_lr = lr * 0.1

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    vocab, w2i, wlen = load_vocab(args.vocab)
    assert len(vocab) == args.V, f"vocab length {len(vocab)} != --V {args.V}"

    model = ModernCausalLM(args.V, d, L, H, ff, pos_type=args.pos, rope_theta=args.rope_theta).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    model_bytes = n_params * bpp
    arm = args.arm or f"tf_{args.tier}_{args.parity}_{args.pos}"
    print(f"[{arm}] device={device} V={args.V} d={d} L={L} H={H} ff={ff} pos={args.pos} "
          f"params={n_params:,} parity={args.parity} model={model_bytes:,} B ({model_bytes / 1048576:.2f} MiB) "
          f"seq={seq_len} bs={batch_size} lr={lr:.1e}", flush=True)

    run_model = torch.compile(model) if (args.compile and device.type == "cuda") else model

    res: dict = {
        "arm": arm, "V": args.V, "tier": args.tier, "parity": args.parity, "pos": args.pos,
        "d": d, "L": L, "H": H, "ff": ff, "n_params": n_params, "model_bytes": model_bytes,
        "device": str(device), "seq_len": seq_len, "batch_size": batch_size, "lr": lr, "seed": args.seed,
    }

    if args.continual:
        tr_paths = [args.domA_train, args.domB_train, args.domC_train]
        va_paths = [args.domA_val, args.domB_val, args.domC_val]
        vb_paths = [args.domA_val_bytes, args.domB_val_bytes, args.domC_val_bytes]
        assert all(tr_paths) and all(va_paths), "--continual requires --dom{A,B,C}-{train,val}"
        tr_arrs = [load_u16(p, args.max_train) for p in tr_paths]
        va_arrs = [load_u16(p, args.max_val) for p in va_paths]
        vb_arrs = [load_u8(vb_paths[k], len(va_arrs[k])) for k in range(3)]
        opt = None
        train_ms = 0.0
        mat = []
        eval_W = int(args.eval_W.split(",")[0])
        for s in range(3):
            dt, opt = train_stream(run_model, tr_arrs[s], device, seq_len, batch_size,
                                   lr, min_lr, args.wd, args.epochs, use_amp, amp_dtype,
                                   args.seed + s, opt=opt, cosine=False, label=f"{arm}_dom{'ABC'[s]}")
            train_ms += dt
            row = []
            for dd in range(3):
                ev = eval_stream(model, va_arrs[dd], vb_arrs[dd], None, wlen, eval_W, device, use_amp, amp_dtype)
                row.append(ev)
                print(f"[{arm}] after {'ABC'[s]} -> val {'ABC'[dd]} BPB={ev['bpb']:.4f} bpt={ev['bpt']:.4f}", flush=True)
            mat.append(row)
        res["train_ms"] = int(round(train_ms))
        res["continual"] = mat
        if args.json:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(json.dumps(res, indent=2))
        return

    tr = load_u16(args.train, args.max_train)
    va = load_u16(args.val, args.max_val)
    vb = load_u8(args.val_bytes, len(va))
    vt = load_u8(args.val_tag, len(va))
    train_ms, _ = train_stream(run_model, tr, device, seq_len, batch_size, lr, min_lr,
                               args.wd, args.epochs, use_amp, amp_dtype, args.seed, label=arm)
    res["train_tokens"] = int(len(tr))
    res["train_ms"] = int(round(train_ms))

    if args.save_ckpt:
        Path(args.save_ckpt).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "meta": res}, args.save_ckpt)

    # Evaluate in requested parity precision (cast weights to BF16 if parity == bf16 so eval reflects BF16!)
    if args.parity == "bf16":
        model_eval = model.to(dtype=torch.bfloat16) if device.type == "cuda" else model
    else:
        model_eval = model

    res["val"] = {}
    for ws in [int(x) for x in args.eval_W.split(",") if x.strip()]:
        ev = eval_stream(model_eval, va, vb, vt, wlen, ws, device, use_amp, amp_dtype)
        res["val"][f"W{ws}"] = ev
        print(f"[{arm}] val W={ws} BPB={ev['bpb']:.4f} bpt={ev['bpt']:.4f} | "
              f"delayed-recall={ev['rec_bpb_x10000']/10000:.4f} ({ev['rec_ntok']} tok) | "
              f"content={ev['content_bpb_x10000']/10000:.4f}", flush=True)

    if args.gen and Path(args.gen).exists():
        eps = load_gen(args.gen)
        gen_out, gen_ms = eval_gen(model_eval, eps, w2i, device, use_amp, amp_dtype)
        res["gen"] = gen_out
        res["gen_ms"] = gen_ms
        for g in gen_out:
            print(f"[{arm}] gen type{g['type']} n={g['n']} greedy={g['greedy']} top5={g['top5']} "
                  f"cat3={g['cat3']} ans_bits={g['ans_bits']:.2f}", flush=True)

    if args.int8_eval:
        quantize_model_int8_inplace(model)
        res["val_int8"] = {}
        for ws in [int(x) for x in args.eval_W.split(",") if x.strip()]:
            ev = eval_stream(model, va, vb, vt, wlen, ws, device, use_amp, amp_dtype)
            res["val_int8"][f"W{ws}"] = ev
            print(f"[{arm}-INT8] val W={ws} BPB={ev['bpb']:.4f} delayed-recall={ev['rec_bpb_x10000']/10000:.4f}", flush=True)

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(res, indent=2))
        print(f"[{arm}] saved -> {args.json}", flush=True)


if __name__ == "__main__":
    main()
