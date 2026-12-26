#!/usr/bin/env python3
"""
train_tf_1m.py — 1.02M-Parameter Modern Causal Transformer (RMSNorm + SwiGLU + RoPE + SDPA + KV-Cache)
                 for the M5 Pro 1M-Parameter Showdown (Apple Silicon MPS / CUDA / CPU).

Matches comp_tm_chat.c (~0.99M trainable params, V=2048 BPE) at exact 1M-parameter parity:
  - V=2048, d=128, L=4, H=4 (head_dim=32), SwiGLU ff=320, tied embeddings -> 1,016,960 params
  - Exact token-for-token BPB/PPL evaluation on data/val_chat.u16 + val_chat_bytes.u8 at W=256 & W=1024
  - Real incremental KV-cache autoregressive decoding & latency benchmark (1-core CPU + MPS/GPU)
  - Zero-replay continual learning track (Domain A Everyday Chat -> Domain B Factual Q&A)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ID_UNK = 0
ID_USER = 1
ID_ASST = 2
ID_END = 3


def pick_device(req: str) -> torch.device:
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(req)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


def build_rope_cache(max_seq: int, head_dim: int, base: float = 10000.0, device=None):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, hd], cos/sin: [T, hd//2]
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    c = cos.unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin.unsqueeze(0).unsqueeze(0).to(x.dtype)
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        assert d % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, T, hd]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if past_kv is not None:
            pk, pv = past_kv
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))

        y = y.transpose(1, 2).contiguous().view(B, T, D)
        new_kv = (k, v) if use_cache else None
        return self.o_proj(y), new_kv


class SwiGLU(nn.Module):
    def __init__(self, d: int, ff: int):
        super().__init__()
        self.w1 = nn.Linear(d, ff, bias=False)
        self.w2 = nn.Linear(ff, d, bias=False)
        self.w3 = nn.Linear(d, ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, ff: int):
        super().__init__()
        self.norm1 = RMSNorm(d)
        self.attn = CausalSelfAttention(d, n_heads)
        self.norm2 = RMSNorm(d)
        self.mlp = SwiGLU(d, ff)

    def forward(self, x, cos, sin, past_kv=None, use_cache=False):
        a, new_kv = self.attn(self.norm1(x), cos, sin, past_kv=past_kv, use_cache=use_cache)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x, new_kv


class TinyModernTransformer(nn.Module):
    def __init__(self, V: int = 2048, d: int = 128, L: int = 4, H: int = 4, ff: int = 320, max_seq: int = 2048):
        super().__init__()
        self.cfg = {"V": V, "d": d, "L": L, "H": H, "ff": ff, "max_seq": max_seq}
        self.tok_emb = nn.Embedding(V, d)
        self.blocks = nn.ModuleList([TransformerBlock(d, H, ff) for _ in range(L)])
        self.norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, V, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # Tied input/output embeddings

        cos, sin = build_rope_cache(max_seq, d // H)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.o_proj.weight, std=0.02 / math.sqrt(2.0 * L))
            nn.init.normal_(blk.mlp.w2.weight, std=0.02 / math.sqrt(2.0 * L))

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def count_params(self) -> int:
        # Tied weight counted once (exact unique trainable parameter count)
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        B, T = idx.shape
        pos0 = 0 if past_kvs is None else past_kvs[0][0].shape[2]
        if pos0 + T > self.rope_cos.shape[0]:
            cos, sin = build_rope_cache(pos0 + T + 256, self.cfg["d"] // self.cfg["H"], device=idx.device)
            self.rope_cos = cos
            self.rope_sin = sin
        cos = self.rope_cos[pos0 : pos0 + T]
        sin = self.rope_sin[pos0 : pos0 + T]

        x = self.tok_emb(idx)
        new_kvs = [] if use_cache else None
        for i, blk in enumerate(self.blocks):
            pkv = None if past_kvs is None else past_kvs[i]
            x, nkv = blk(x, cos, sin, past_kv=pkv, use_cache=use_cache)
            if use_cache:
                new_kvs.append(nkv)
        logits = self.lm_head(self.norm(x))
        return logits, new_kvs


def load_u16(path: str, max_n: int = 0) -> np.ndarray:
    arr = np.fromfile(path, dtype=np.uint16)
    if max_n > 0 and len(arr) > max_n:
        arr = arr[:max_n]
    return arr


@torch.no_grad()
def eval_stream(
    model: TinyModernTransformer,
    val_toks: np.ndarray,
    val_bytes: np.ndarray,
    W: int,
    device: torch.device,
    stride: int | None = None,
) -> dict:
    """Exact sliding-window log-likelihood evaluation matching comp_tm_chat token-for-token."""
    model.eval()
    n = len(val_toks)
    if stride is None:
        stride = max(64, W // 2)
    total_nats = 0.0
    total_bytes = 0
    total_toks = 0

    t0 = time.perf_counter()
    scored_up_to = 0  # We score targets val_toks[1..n-1]
    start = 0
    while scored_up_to < n - 1:
        end = min(n, start + W + 1)
        chunk = torch.from_numpy(val_toks[start:end].astype(np.int64)).unsqueeze(0).to(device)
        x = chunk[:, :-1]
        y = chunk[:, 1:]
        logits, _ = model(x)
        # Position k in y predicts val_toks[start + 1 + k]
        skip = max(0, scored_up_to - start)
        if skip < y.shape[1]:
            losses = F.cross_entropy(
                logits[0, skip:].float(),
                y[0, skip:],
                reduction="none",
            )
            total_nats += float(losses.sum().item())
            t_lo = start + 1 + skip
            t_hi = end
            total_bytes += int(val_bytes[t_lo:t_hi].sum())
            total_toks += (t_hi - t_lo)
            scored_up_to = t_hi - 1
        if end >= n:
            break
        start += stride

    elapsed_ns = int((time.perf_counter() - t0) * 1e9)
    bits = total_nats / math.log(2.0)
    bpb = bits / max(1, total_bytes)
    bpt = bits / max(1, total_toks)
    return {
        "bits_q16": int(round(bits * 65536.0)),
        "bytes": int(total_bytes),
        "ntok": int(total_toks),
        "bpb_x10000": int(round(bpb * 10000.0)),
        "bpt_x10000": int(round(bpt * 10000.0)),
        "ns_per_tok": int(elapsed_ns / max(1, total_toks)),
    }


def train_pass(
    model: TinyModernTransformer,
    tr_toks: np.ndarray,
    device: torch.device,
    seq_len: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    use_bf16: bool,
    tag: str = "tf_1m",
) -> int:
    model.train()
    n = len(tr_toks)
    n_seqs = (n - 1) // seq_len
    n_steps = max(1, n_seqs // batch_size)
    rng = np.random.default_rng(seed)

    # Shuffle non-overlapping contiguous chat blocks cleanly (1 exact epoch over tr_toks)
    starts = np.arange(n_seqs, dtype=np.int64) * seq_len
    rng.shuffle(starts)

    decay_p = [p for p in model.parameters() if p.dim() >= 2]
    nodecay_p = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": weight_decay}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )

    amp_dtype = None
    if use_bf16 and device.type in ("cuda", "mps"):
        try:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                _ = torch.zeros(1, device=device)
            amp_dtype = torch.bfloat16
        except Exception:
            amp_dtype = None

    warmup = max(10, n_steps // 20)
    t0 = time.perf_counter()
    log_every = max(1, n_steps // 8)
    ema_loss = None

    for step in range(n_steps):
        # Cosine schedule with linear warmup
        if step < warmup:
            cur_lr = lr * float(step + 1) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, n_steps - warmup))
            cur_lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        b_starts = starts[step * batch_size : (step + 1) * batch_size]
        idx_mat = b_starts[:, None] + np.arange(seq_len + 1, dtype=np.int64)[None, :]
        batch = torch.from_numpy(tr_toks[idx_mat].astype(np.int64)).to(device, non_blocking=True)
        x = batch[:, :-1]
        y = batch[:, 1:]

        opt.zero_grad(set_to_none=True)
        if amp_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                logits, _ = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        else:
            logits, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        lv = float(loss.item())
        ema_loss = lv if ema_loss is None else (0.9 * ema_loss + 0.1 * lv)
        if (step + 1) % log_every == 0 or step == n_steps - 1:
            dt = time.perf_counter() - t0
            toks_done = (step + 1) * batch_size * seq_len
            print(
                f"  [{tag}] step {step+1:4d}/{n_steps} ({toks_done/1e6:5.2f}M tok) | "
                f"bpt={ema_loss/math.log(2.0):.3f} | {toks_done/max(1e-6, dt)/1e3:6.1f}k tok/s",
                flush=True,
            )

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    return int((time.perf_counter() - t0) * 1000.0)


@torch.no_grad()
def bench_decode_kv(
    model: TinyModernTransformer,
    val_toks: np.ndarray,
    ws: list[int],
    n_steps: int,
    device: torch.device,
    one_core_cpu: bool = False,
) -> dict:
    """Honest incremental KV-cache autoregressive decode benchmark (exact argmax over V=2048)."""
    prev_threads = torch.get_num_threads()
    if one_core_cpu:
        torch.set_num_threads(1)
        dev = torch.device("cpu")
    else:
        dev = device
    m = model.to(dev).eval()
    out = {}
    warmup = 16

    for W in ws:
        pref = torch.from_numpy(val_toks[:W].astype(np.int64)).unsqueeze(0).to(dev)
        logits, past = m(pref, use_cache=True)
        nx = logits[:, -1:, :].argmax(dim=-1)
        t0 = 0.0
        for s in range(warmup + n_steps):
            if s == warmup:
                if dev.type == "mps":
                    torch.mps.synchronize()
                elif dev.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
            logits, past = m(nx, past_kvs=past, use_cache=True)
            nx = logits[:, -1:, :].argmax(dim=-1)
            # Keep KV cache bounded at W (sliding window)
            if past[0][0].shape[2] > W:
                past = [(k[:, :, -W:, :], v[:, :, -W:, :]) for (k, v) in past]
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize()
        ns_tok = int(((time.perf_counter() - t0) * 1e9) / max(1, n_steps))
        out[f"W{W}"] = ns_tok
        label = "cpu-1core" if one_core_cpu else dev.type
        print(f"  [tf-bench-decode {label}] W={W} | {ns_tok/1000.0:.2f} us/tok ({1e9/max(1, ns_tok):,.0f} tok/s)", flush=True)

    if one_core_cpu:
        torch.set_num_threads(prev_threads)
    model.to(device)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train_chat.u16")
    ap.add_argument("--val", default="data/val_chat.u16")
    ap.add_argument("--val-bytes", default="data/val_chat_bytes.u8")
    ap.add_argument("--domA-train", default="data/cont_domA_train.u16")
    ap.add_argument("--domA-val", default="data/cont_domA_val.u16")
    ap.add_argument("--domA-val-bytes", default="data/cont_domA_val_bytes.u8")
    ap.add_argument("--domB-train", default="data/cont_domB_train.u16")
    ap.add_argument("--domB-val", default="data/cont_domB_val.u16")
    ap.add_argument("--domB-val-bytes", default="data/cont_domB_val_bytes.u8")
    ap.add_argument("--max-train", type=int, default=20_000_000)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3.0e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--eval-W", default="256,1024")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--bf16", type=int, default=1)
    ap.add_argument("--continual", type=int, default=0)
    ap.add_argument("--bench-decode", type=int, default=200)
    ap.add_argument("--save", default=None)
    ap.add_argument("--load", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--arm", default="tf_1m")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)
    ws = [int(x.strip()) for x in args.eval_W.split(",") if x.strip()]

    model = TinyModernTransformer(V=2048, d=128, L=4, H=4, ff=320, max_seq=2048).to(device)
    if args.load:
        ck = torch.load(args.load, map_location=device, weights_only=True)
        model.load_state_dict(ck["state_dict"])
    nparams = model.count_params()
    fp32_bytes = nparams * 4
    bf16_bytes = nparams * 2
    print(
        f"[{args.arm}] device={device} | params={nparams:,} ({nparams/1e6:.3f}M) | "
        f"FP32={fp32_bytes/1048576:.2f} MiB | BF16={bf16_bytes/1048576:.2f} MiB",
        flush=True,
    )

    if args.continual:
        trA = load_u16(args.domA_train, args.max_train)
        vaA = load_u16(args.domA_val, args.max_val)
        vbA = np.fromfile(args.domA_val_bytes, dtype=np.uint8)[: len(vaA)]
        trB = load_u16(args.domB_train, args.max_train)
        vaB = load_u16(args.domB_val, args.max_val)
        vbB = np.fromfile(args.domB_val_bytes, dtype=np.uint8)[: len(vaB)]

        mat = [[None, None], [None, None]]
        t_ms = 0
        for s, tr in enumerate([trA, trB]):
            t_ms += train_pass(model, tr, device, args.seq_len, args.batch_size, args.lr, args.wd, args.seed + s, bool(args.bf16), tag=f"{args.arm}_dom{chr(65+s)}")
            for d, (va, vb) in enumerate([(vaA, vbA), (vaB, vbB)]):
                res = eval_stream(model, va, vb, W=args.seq_len, device=device)
                mat[s][d] = {"bpb_x10000": res["bpb_x10000"], "bpt_x10000": res["bpt_x10000"]}
                print(f"  [{args.arm}] after {chr(65+s)} -> val {chr(65+d)} BPB={res['bpb_x10000']/10000:.4f}", flush=True)
        out = {
            "arm": args.arm,
            "device": str(device),
            "V": 2048,
            "params": nparams,
            "model_bytes_fp32": fp32_bytes,
            "model_bytes_bf16": bf16_bytes,
            "train_ms": t_ms,
            "continual": mat,
        }
        if args.json:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        return

    va = load_u16(args.val, args.max_val)
    vb = np.fromfile(args.val_bytes, dtype=np.uint8)[: len(va)]
    train_ms = 0
    ntr = 0
    if not args.load:
        tr = load_u16(args.train, args.max_train)
        ntr = len(tr)
        train_ms = train_pass(model, tr, device, args.seq_len, args.batch_size, args.lr, args.wd, args.seed, bool(args.bf16), tag=args.arm)
        if args.save:
            Path(args.save).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"cfg": model.cfg, "params": nparams, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, args.save)
            print(f"[ckpt] saved {args.save}", flush=True)

    val_res = {}
    for W in ws:
        r = eval_stream(model, va, vb, W=W, device=device)
        val_res[f"W{W}"] = r
        print(f"  [{args.arm}] val W={W} BPB={r['bpb_x10000']/10000:.4f} bits/tok={r['bpt_x10000']/10000:.4f}", flush=True)

    decode_lat = {}
    if args.bench_decode > 0:
        decode_lat["cpu_1core_ns"] = bench_decode_kv(model, va, ws, args.bench_decode, device, one_core_cpu=True)
        if device.type != "cpu":
            decode_lat[f"{device.type}_ns"] = bench_decode_kv(model, va, ws, args.bench_decode, device, one_core_cpu=False)

    out = {
        "arm": args.arm,
        "device": str(device),
        "V": 2048,
        "params": nparams,
        "model_bytes_fp32": fp32_bytes,
        "model_bytes_bf16": bf16_bytes,
        "train_tokens": ntr,
        "train_ms": train_ms,
        "val": val_res,
        "decode_ns_per_tok": decode_lat,
    }
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
