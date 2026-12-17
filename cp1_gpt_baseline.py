#!/usr/bin/env python3
"""
cp1_gpt_baseline.py

Size-matched modern RoPE + RMSNorm + SwiGLU Transformer (tied embeddings) for
apples-to-apples `CP-1` (`<= 1.00 MiB` incl. serialized BPE) comparison against
`v33` and `v34` inside `cp1_chat_demo.py`.

Supports three honest weight-storage budgets (matching `v34`'s `~894 KB` total):
  - `fp32`: 4 B/param (all weights & norms FP32)
  - `bf16`: 2 B/param for tied `tok_emb` & linears + 4 B/param for RMSNorms
            (actually cast to `bfloat16` for eval/save/load)
  - `int8`: 1 B/param symmetric per-row `int8` `[-127, 127]` + FP32 per-row scales
            + FP32 RMSNorms (actually quantized for eval/save/load)

Training uses AdamW + cosine decay (optionally on `cuda`/`mps`/`cpu`).
Standalone decode latency is always measured KV-cached on **1 CPU core**
(`torch.set_num_threads(1)`) for direct comparison with `v33`/`v34` `us/tok`.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Presets sized to match v34 (894.4 KB) / v33 (906.9 KB) strictly <= 1.000 MiB incl. BPE
# Format: (n_layers, d_model, n_heads, d_ff_swiglu)
GPT_PRESETS: dict[tuple[int, str], tuple[int, int, int, int]] = {
    (1024, "fp32"): (3, 64, 4, 192),   # 225,728 params -> ~881.8 KB + 8 KB BPE = ~889.8 KB
    (1024, "bf16"): (3, 96, 4, 288),   # 458,400 params -> ~896.6 KB + 8 KB BPE = ~904.6 KB
    (1024, "int8"): (4, 128, 4, 320),  # 885,888 params -> ~892.5 KB + 8 KB BPE = ~900.5 KB
    (2048, "fp32"): (2, 64, 4, 192),   # 237,888 params -> ~929.3 KB + 18 KB BPE = ~947.3 KB
    (2048, "bf16"): (3, 96, 4, 224),   # 501,504 params -> ~980.8 KB + 18 KB BPE = ~998.8 KB
    (2048, "int8"): (3, 128, 4, 384),  # 902,272 params -> ~909.0 KB + 18 KB BPE = ~927.0 KB
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * inv * self.weight


def _rope_cache(max_seq: int, head_dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    theta = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
    pos = torch.arange(max_seq, dtype=torch.float32)
    freqs = torch.outer(pos, theta)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [T, D/2]
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    c = cos.unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin.unsqueeze(0).unsqueeze(0).to(x.dtype)
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    return torch.stack((y1, y2), dim=-1).flatten(-2)


class CausalSelfAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_rope(q.transpose(1, 2), cos, sin)
        k = _apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        if kv_cache is not None:
            pk, pv = kv_cache
            k = torch.cat((pk, k), dim=2)
            v = torch.cat((pv, v), dim=2)
            new_kv = (k, v)
            is_c = (T > 1 and pk.shape[2] == 0)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=is_c)
        else:
            new_kv = None
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C)), new_kv


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = CausalSelfAttn(d_model, n_heads)
        self.ln2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        a, nkv = self.attn(self.ln1(x), cos, sin, kv_cache=kv_cache)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, nkv


class RoPEGPTModule(nn.Module):
    def __init__(self, V: int, n_layers: int, d_model: int, n_heads: int, d_ff: int, max_seq: int = 1024):
        super().__init__()
        self.V = V
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.max_seq = max_seq
        self.tok_emb = nn.Embedding(V, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.ln_f = RMSNorm(d_model)
        cos, sin = _rope_cache(max_seq, d_model // n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        res_std = 0.02 / math.sqrt(2.0 * self.n_layers)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.qkv.weight, mean=0.0, std=0.02)
            nn.init.normal_(blk.attn.proj.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.mlp.w1.weight, mean=0.0, std=0.02)
            nn.init.normal_(blk.mlp.w3.weight, mean=0.0, std=0.02)
            nn.init.normal_(blk.mlp.w2.weight, mean=0.0, std=res_std)

    def forward(
        self, idx: torch.Tensor, pos_off: int = 0,
        kv_list: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        T = idx.shape[1]
        x = self.tok_emb(idx)
        cos = self.rope_cos[pos_off : pos_off + T]
        sin = self.rope_sin[pos_off : pos_off + T]
        out_kv = [] if kv_list is not None else None
        for i, blk in enumerate(self.blocks):
            x, nkv = blk(x, cos, sin, kv_cache=(None if kv_list is None else kv_list[i]))
            if out_kv is not None:
                assert nkv is not None
                out_kv.append(nkv)
        x = self.ln_f(x)
        logits = F.linear(x, self.tok_emb.weight)  # tied input/output embeddings
        return logits, out_kv


def _quantize_row_i8(w: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    wf = w.detach().to("cpu", dtype=torch.float32)
    sc = (wf.abs().amax(dim=-1) / 127.0).clamp_min(1e-8)
    q = torch.clamp(torch.round(wf / sc.unsqueeze(-1)), -127, 127).to(torch.int8)
    return np.ascontiguousarray(q.numpy()), np.ascontiguousarray(sc.numpy())


def _is_norm_key(name: str) -> bool:
    return (".ln1." in name) or (".ln2." in name) or name.startswith("ln_f.")


def _blocked_ngram(hist: list[int], cand: int, nr: int) -> bool:
    if nr < 2 or len(hist) < nr - 1:
        return False
    nm1 = nr - 1
    tail = hist[-nm1:]
    for i in range(len(hist) - nr + 1):
        if hist[i + nm1] == cand and hist[i : i + nm1] == tail:
            return True
    return False


def pick_device(req: str = "auto") -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class CP1GPTModel:
    """Wrapper matching the `cp1_chat_demo.py` backend interface."""

    def __init__(
        self,
        V: int = 1024,
        quant: str = "int8",
        max_seq: int = 1024,
        seed: int = 3401,
        preset: tuple[int, int, int, int] | None = None,
    ):
        assert quant in ("fp32", "bf16", "int8"), f"Unsupported quant: {quant}"
        if preset is None:
            assert (V, quant) in GPT_PRESETS, f"No GPT preset for V={V}, quant={quant}"
            preset = GPT_PRESETS[(V, quant)]
        self.V = int(V)
        self.quant = quant
        self.n_layers, self.d_model, self.n_heads, self.d_ff = [int(x) for x in preset]
        self.max_seq = int(max_seq)
        self.seed = int(seed)
        self.is_quantized = False
        self.preset_name = f"gpt_{quant}_L{self.n_layers}_d{self.d_model}_h{self.n_heads}_m{self.d_ff}"

        torch.manual_seed(self.seed)
        self.net = RoPEGPTModule(
            self.V, self.n_layers, self.d_model, self.n_heads, self.d_ff, max_seq=self.max_seq
        )

    def n_params(self) -> int:
        return sum(int(p.numel()) for p in self.net.parameters())

    def footprint_bytes(self) -> int:
        """Exact packed static inference footprint in bytes (0 hidden tables, tied emb counted once)."""
        tot = 0
        for name, p in self.net.named_parameters():
            if self.quant == "fp32" or _is_norm_key(name):
                tot += int(p.numel()) * 4
            elif self.quant == "bf16":
                tot += int(p.numel()) * 2
            else:  # int8 symmetric per-row + FP32 scale per row
                tot += int(p.numel()) * 1 + int(p.shape[0]) * 4
        return tot

    def apply_quantization_(self) -> None:
        """Apply true in-place weight-only quantization (dequantized back to FP32 for CPU/MPS exec)."""
        if self.quant == "fp32":
            self.is_quantized = True
            return
        with torch.no_grad():
            for name, p in self.net.named_parameters():
                if _is_norm_key(name):
                    continue
                if self.quant == "bf16":
                    p.copy_(p.to(torch.bfloat16).to(p.dtype))
                else:
                    q, sc = _quantize_row_i8(p)
                    deq = torch.from_numpy(q).to(torch.float32) * torch.from_numpy(sc).unsqueeze(-1)
                    p.copy_(deq.to(p.device, dtype=p.dtype))
        self.is_quantized = True

    def fit(
        self,
        tr_ids: np.ndarray,
        va_ids: np.ndarray,
        va_rst: np.ndarray,
        va_bytes: int,
        epochs: int = 2,
        ctx_len: int = 256,
        batch_size: int = 16,
        lr: float = 3e-3,
        wd: float = 0.05,
        threads: int = 0,
        device_req: str = "auto",
    ) -> dict[str, Any]:
        dev = pick_device(device_req)
        if dev.type == "cpu" and threads > 0:
            torch.set_num_threads(int(threads))
        self.net.to(dev)
        self.net.train()
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        # Build non-overlapping ctx_len+1 training windows
        N = len(tr_ids)
        n_win = max(1, (N - 1) // ctx_len)
        starts = np.arange(n_win, dtype=np.int64) * ctx_len
        if len(starts) == 1 and N <= ctx_len:
            ctx_len = max(2, N - 1)
            starts = np.array([0], dtype=np.int64)
        ids_t = torch.from_numpy(np.asarray(tr_ids, dtype=np.int64))

        decay_p = [p for n, p in self.net.named_parameters() if (p.ndim >= 2 and not _is_norm_key(n))]
        nodecay_p = [p for n, p in self.net.named_parameters() if (p.ndim < 2 or _is_norm_key(n))]
        opt = torch.optim.AdamW(
            [{"params": decay_p, "weight_decay": wd}, {"params": nodecay_p, "weight_decay": 0.0}],
            lr=lr, betas=(0.9, 0.95),
        )
        steps_per_ep = max(1, (len(starts) + batch_size - 1) // batch_size)
        tot_steps = steps_per_ep * epochs
        warmup = min(max(10, tot_steps // 20), max(1, tot_steps // 3))

        def _lr_at(step: int) -> float:
            if step < warmup:
                return lr * float(step + 1) / float(warmup)
            prog = float(step - warmup) / float(max(1, tot_steps - warmup))
            return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        g_step = 0
        t0 = time.perf_counter()
        last_ev: dict[str, Any] = {}
        for ep in range(epochs):
            te = time.perf_counter()
            self.net.train()
            order = rng.permutation(len(starts))
            for b0 in range(0, len(order), batch_size):
                bi = order[b0 : b0 + batch_size]
                s_idx = starts[bi]
                blk = torch.stack([ids_t[s : s + ctx_len + 1] for s in s_idx], dim=0).to(dev)
                x, y = blk[:, :-1], blk[:, 1:]
                cur_lr = _lr_at(g_step)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                opt.zero_grad(set_to_none=True)
                logits, _ = self.net(x)
                loss = F.cross_entropy(logits.reshape(-1, self.V), y.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                g_step += 1
            ep_s = time.perf_counter() - te
            ev = self.eval_stream(va_ids, va_rst, va_bytes, aux={}, eval_win=512, bench_standalone=False, device=dev)
            last_ev = ev
            print(
                f"  ep {ep+1}/{epochs} ({ep_s:5.1f}s, {len(tr_ids)/max(ep_s,1e-9)/1e3:5.1f}k tok/s) | "
                f"Val BPB={ev['bpb_cal']:.4f} (fp32-train) | T1={ev['t1']:5.2f}%",
                flush=True,
            )
        tr_sec = time.perf_counter() - t0
        self.net.to("cpu")
        bpb_pre = float(last_ev.get("bpb_cal", 0.0))
        self.apply_quantization_()
        ev_q = self.eval_stream(va_ids, va_rst, va_bytes, aux={}, eval_win=512, bench_standalone=True, device=torch.device("cpu"))
        if self.quant != "fp32":
            print(
                f"  [Quant -> {self.quant}] Val BPB={ev_q['bpb_cal']:.4f} (pre={bpb_pre:.4f}, "
                f"delta={ev_q['bpb_cal']-bpb_pre:+.4f}) | T1={ev_q['t1']:5.2f}% | "
                f"1c KV-cached={ev_q['us_sa']:.1f} us/tok",
                flush=True,
            )
        else:
            print(f"  [Eval fp32] 1c KV-cached={ev_q['us_sa']:.1f} us/tok", flush=True)
        return {"ev": ev_q, "bpb_pre": bpb_pre, "tr_sec": tr_sec, "device": str(dev), "steps": g_step}

    @torch.no_grad()
    def eval_stream(
        self,
        e_ids: np.ndarray,
        e_rst: np.ndarray | None,
        e_bytes: int,
        aux: dict,
        eval_win: int = 512,
        bench_standalone: bool = True,
        device: torch.device | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Exact causal BPB over all N-1 targets [1..N-1], matching v33/v34 reset boundaries."""
        del aux, kwargs
        dev = next(self.net.parameters()).device if device is None else device
        self.net.eval()
        arr = np.asarray(e_ids, dtype=np.int64)
        N = len(arr)
        if e_rst is not None and len(e_rst) == N:
            cuts = [0] + [int(i) for i in np.nonzero(e_rst)[0].tolist() if i > 0] + [N]
        else:
            cuts = [0, N]
        stride = max(1, eval_win // 2)
        tot_nats = 0.0
        tot_hit = 0
        tot_cnt = 0

        for si in range(len(cuts) - 1):
            s = cuts[si]
            e = cuts[si + 1]
            # Extend by 1 token so the token at index `e` (predicted from `e-1` BEFORE reset at `e`)
            # is scored identically to v33/v34 (exact N-1 total targets, zero leakage into next seg).
            seg_end = min(e + 1, N)
            seg = arr[s:seg_end]
            L = len(seg)
            if L < 2:
                continue
            seg_t = torch.from_numpy(seg).unsqueeze(0).to(dev)
            prev_end = 1
            for w0 in range(0, L - 1, stride):
                w1 = min(w0 + eval_win, L - 1)
                x = seg_t[:, w0:w1]
                y = seg_t[:, w0 + 1 : w1 + 1]
                logits, _ = self.net(x)
                # Score only positions >= prev_end (target index = w0 + 1 + j)
                j0 = max(0, prev_end - (w0 + 1))
                lo_s = logits[0, j0:, :]
                y_s = y[0, j0:]
                if y_s.numel() > 0:
                    tot_nats += float(F.cross_entropy(lo_s, y_s, reduction="sum").item())
                    tot_hit += int((lo_s.argmax(dim=-1) == y_s).sum().item())
                    tot_cnt += int(y_s.numel())
                prev_end = w1 + 1
                if w1 >= L - 1:
                    break

        assert tot_cnt == N - 1, f"GPT eval target count mismatch: {tot_cnt} vs {N - 1}"
        bpb = tot_nats / (float(e_bytes) * math.log(2.0))
        t1 = 100.0 * float(tot_hit) / float(max(1, tot_cnt))
        us_sa = 0.0
        if bench_standalone:
            us_sa = self._bench_1c_kv(n_steps=256)
        return {
            "bpb_cal": bpb, "bpb_nat64": bpb, "bpb_d07": 0.0, "bpb_d8p": 0.0,
            "t1": t1, "us_sa": us_sa, "n_scored": tot_cnt,
        }

    @torch.no_grad()
    def _bench_1c_kv(self, n_steps: int = 256) -> float:
        old_dev = next(self.net.parameters()).device
        old_t = torch.get_num_threads()
        try:
            self.net.to("cpu").eval()
            torch.set_num_threads(1)
            tok = torch.zeros((1, 1), dtype=torch.long)
            kv = [
                (torch.empty((1, self.n_heads, 0, self.d_model // self.n_heads)),
                 torch.empty((1, self.n_heads, 0, self.d_model // self.n_heads)))
                for _ in range(self.n_layers)
            ]
            # Warmup 16 tokens
            for p in range(16):
                lo, kv = self.net(tok, pos_off=p, kv_list=kv)
                tok = lo[:, -1:, :].argmax(dim=-1)
            t0 = time.perf_counter_ns()
            for p in range(16, 16 + n_steps):
                lo, kv = self.net(tok, pos_off=p, kv_list=kv)
                tok = lo[:, -1:, :].argmax(dim=-1)
            el_ns = time.perf_counter_ns() - t0
            return float(el_ns) / (1000.0 * float(n_steps))
        finally:
            torch.set_num_threads(old_t)
            if old_dev.type != "cpu":
                self.net.to(old_dev)

    @torch.no_grad()
    def generate_batch(
        self,
        prompts: list[np.ndarray],
        aux: dict,
        sig_lut: np.ndarray,
        log_sig_lut: np.ndarray,
        exp_lut_q16: np.ndarray,
        gen_len: int = 48,
        top_k: int = 1,
        beam_w: int = 16,
        no_repeat_ngram: int = 0,
        seed: int = 3400,
        **kwargs,
    ) -> tuple[np.ndarray, float]:
        del aux, sig_lut, log_sig_lut, exp_lut_q16, beam_w, kwargs
        self.net.to("cpu").eval()
        rng = np.random.default_rng(seed)
        out = np.zeros((len(prompts), gen_len), dtype=np.uint16)
        gen_ns = 0
        for pi, p_arr in enumerate(prompts):
            p_list = [int(x) for x in np.asarray(p_arr).ravel().tolist()]
            if len(p_list) == 0:
                p_list = [0]
            # Keep prompt short enough that prompt + gen_len fits max_seq
            keep = max(1, self.max_seq - gen_len - 1)
            if len(p_list) > keep:
                p_list = p_list[-keep:]
            hist = list(p_list)
            kv = [
                (torch.empty((1, self.n_heads, 0, self.d_model // self.n_heads)),
                 torch.empty((1, self.n_heads, 0, self.d_model // self.n_heads)))
                for _ in range(self.n_layers)
            ]
            # Prefill prompt
            inp = torch.tensor([p_list], dtype=torch.long)
            lo, kv = self.net(inp, pos_off=0, kv_list=kv)
            pos = len(p_list)
            t0 = time.perf_counter_ns()
            for g in range(gen_len):
                logits = lo[0, -1, :].numpy().astype(np.float64)
                if top_k == 1 and no_repeat_ngram < 2:
                    nt = int(np.argmax(logits))
                elif top_k == 0:
                    logits = logits - logits.max()
                    probs = np.exp(logits)
                    probs /= probs.sum()
                    nt = int(rng.choice(self.V, p=probs))
                else:
                    k_scan = min(self.V, max(top_k * 8, 32)) if no_repeat_ngram >= 2 else min(self.V, top_k)
                    cand = np.argpartition(-logits, k_scan - 1)[:k_scan]
                    cand = cand[np.argsort(-logits[cand])]
                    picked = [int(c) for c in cand if not _blocked_ngram(hist, int(c), no_repeat_ngram)]
                    if not picked:
                        picked = [int(cand[0])]
                    if top_k == 1 or len(picked) == 1:
                        nt = picked[0]
                    else:
                        picked = picked[:top_k]
                        sc = logits[picked]
                        sc = sc - sc.max()
                        probs = np.exp(sc)
                        probs /= probs.sum()
                        nt = int(rng.choice(picked, p=probs))
                out[pi, g] = nt
                hist.append(nt)
                if g + 1 < gen_len:
                    if pos >= self.max_seq:
                        # Slide KV cache by dropping oldest half
                        drop = self.max_seq // 2
                        p_sub = torch.tensor([hist[-drop:]], dtype=torch.long)
                        kv = [
                            (torch.empty((1, self.n_heads, 0, self.d_model // self.n_heads)),
                             torch.empty((1, self.n_heads, 0, self.d_model // self.n_heads)))
                            for _ in range(self.n_layers)
                        ]
                        lo, kv = self.net(p_sub, pos_off=0, kv_list=kv)
                        pos = drop
                    else:
                        lo, kv = self.net(torch.tensor([[nt]], dtype=torch.long), pos_off=pos, kv_list=kv)
                        pos += 1
            gen_ns += time.perf_counter_ns() - t0
        us_tok = float(gen_ns) / (1000.0 * max(1, len(prompts) * gen_len))
        return out, us_tok

    def to_payload(self) -> dict[str, np.ndarray]:
        self.apply_quantization_()
        q_code = {"fp32": 0, "bf16": 1, "int8": 2}[self.quant]
        d: dict[str, np.ndarray] = {
            "cfg": np.array(
                [self.V, q_code, self.n_layers, self.d_model, self.n_heads, self.d_ff, self.max_seq],
                dtype=np.int32,
            )
        }
        for name, p in self.net.named_parameters():
            key = name.replace(".", "__")
            if self.quant == "fp32" or _is_norm_key(name):
                d[f"w_{key}"] = np.ascontiguousarray(p.detach().to("cpu", dtype=torch.float32).numpy())
            elif self.quant == "bf16":
                d[f"b_{key}"] = np.ascontiguousarray(
                    p.detach().to("cpu", dtype=torch.bfloat16).view(torch.uint16).numpy()
                )
            else:
                q, sc = _quantize_row_i8(p)
                d[f"q_{key}"] = q
                d[f"s_{key}"] = sc
        return d

    @classmethod
    def from_payload(cls, d: dict[str, np.ndarray]) -> "CP1GPTModel":
        V, q_code, L, dm, nh, df, ms = [int(x) for x in d["cfg"].tolist()]
        quant = {0: "fp32", 1: "bf16", 2: "int8"}[q_code]
        m = cls(V=V, quant=quant, max_seq=ms, preset=(L, dm, nh, df))
        with torch.no_grad():
            for name, p in m.net.named_parameters():
                key = name.replace(".", "__")
                if f"w_{key}" in d:
                    p.copy_(torch.from_numpy(np.ascontiguousarray(d[f"w_{key}"])).to(torch.float32))
                elif f"b_{key}" in d:
                    u16 = torch.from_numpy(np.ascontiguousarray(d[f"b_{key}"], dtype=np.uint16))
                    p.copy_(u16.view(torch.bfloat16).to(torch.float32))
                elif f"q_{key}" in d:
                    q = torch.from_numpy(np.ascontiguousarray(d[f"q_{key}"], dtype=np.int8)).to(torch.float32)
                    sc = torch.from_numpy(np.ascontiguousarray(d[f"s_{key}"], dtype=np.float32)).unsqueeze(-1)
                    p.copy_(q * sc)
                else:
                    raise KeyError(f"Missing GPT weight {name} in checkpoint")
        m.is_quantized = True
        return m
