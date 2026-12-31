#!/usr/bin/env python3
"""
backbone_hooks.py — 100% Frozen Transformer Backbone + Pre-RoPE Neural KV Tap & Injection
                    for Adaptor-TM Stage 1 (adapt_kv) & Optional One-Time Calibration Fallback.

Supports two backends behind ONE unified interface:
  1. LocalAdaptorTransformer: Pure PyTorch modern Causal Transformer (RMSNorm + SwiGLU + RoPE
     + SDPA + rolling W_stm KV cache) with exact pre-RoPE K capture and dynamic on-the-fly
     rotation of retrieved Top-k K_pre_rope vectors to fixed relative offset -W_stm.
  2. HFAdaptorTransformer (--backend hf): Wraps any frozen HuggingFace Qwen2 / Llama
     CausalLM (e.g. Qwen2.5-0.5B / Qwen2.5-1.5B on Apple Silicon MPS or RTX 5070 Ti CUDA)
     with exact pre-RoPE K capture at tapped layers l in {L//2, 3*L//4}.

CRITICAL INVARIANT:
  The backbone is strictly locked in eval() mode with requires_grad_(False) and verified by
  SHA-256 weight checksum before and after every benchmark (0.000 bits modified).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from adaptor_bridge import (
    AD_FB_SHOULD_WRITE,
    AdaptorCoreBridge,
    DriftFreeAddressor,
    DualBandHybridAddressor,
    KVQuantizer,
)


def weight_checksum(model: nn.Module) -> str:
    """Deterministic SHA-256 over all frozen backbone parameters (0 extra GPU VRAM!)."""
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        h.update(name.encode("utf-8"))
        # Copy raw parameter bytes to CPU before hashing (prevents 2+ GiB FP32 GPU OOM on 7B bf16!)
        t = p.detach().contiguous().cpu().view(torch.uint8)
        h.update(t.numpy().tobytes())
    return h.hexdigest()


# ---------- Modern PyTorch Causal Transformer (Pre-RoPE Native) ----------

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


def build_inv_freq(head_dim: int, theta: float = 500000.0, device=None) -> torch.Tensor:
    return 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))


def rope_cos_sin(positions: torch.Tensor, inv_freq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """positions: [T] float32 (may be negative for fixed relative anchors!); returns cos, sin [T, hd//2]."""
    freqs = torch.outer(positions.float(), inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, T, hd], cos/sin: [T, hd//2]."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    c = cos.unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin.unsqueeze(0).unsqueeze(0).to(x.dtype)
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class SwiGLU(nn.Module):
    def __init__(self, d: int, ff: int):
        super().__init__()
        self.w1 = nn.Linear(d, ff, bias=False)
        self.w2 = nn.Linear(ff, d, bias=False)
        self.w3 = nn.Linear(d, ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class AdaptCausalSelfAttention(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        assert d % n_heads == 0
        self.d = d
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward_step(
        self,
        x: torch.Tensor,
        pos_q: int,
        inv_freq: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None,
        w_stm: int,
        ext_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        beta_gate: float = -12.0,
        delta_slot: torch.Tensor | None = None,
        anchor_offset: int | None = None,
        use_post_rope_bug: bool = False,
        ext_proj: tuple[nn.Linear, nn.Linear] | None = None,
        capture_pre_rope: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None]:
        """
        Single-token incremental attention step with optional external Pre-RoPE KV injection:
          Attn_l(Q_t) = Softmax( (Q_t . [K_stm ; RoPE(K_adapt)]^T)/sqrt(d_k) + [0 ; beta_gate + delta] )
                        * [V_stm ; V_adapt]
        """
        B, T, D = x.shape
        assert T == 1
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q_pre, k_pre, v_raw = qkv.unbind(dim=2)
        q_pre = q_pre.transpose(1, 2)  # [B, H, 1, hd]
        k_pre = k_pre.transpose(1, 2)
        v_raw = v_raw.transpose(1, 2)

        pos_t = torch.tensor([float(pos_q)], device=x.device, dtype=torch.float32)
        cos_q, sin_q = rope_cos_sin(pos_t, inv_freq)
        q_rot = apply_rope(q_pre, cos_q, sin_q)
        k_rot = apply_rope(k_pre, cos_q, sin_q)

        # Capture strictly Pre-RoPE K (or post-RoPE ONLY when testing the RoPE-bug ablation!)
        captured = None
        if capture_pre_rope:
            k_cap = k_rot[0, :, 0, :] if use_post_rope_bug else k_pre[0, :, 0, :]
            v_cap = v_raw[0, :, 0, :]
            captured = (k_cap, v_cap)

        # Rolling W_stm short-term KV cache (strictly bounded VRAM/compute!)
        if past_kv is not None:
            pk, pv = past_kv
            k_stm = torch.cat([pk, k_rot], dim=2)
            v_stm = torch.cat([pv, v_raw], dim=2)
            if w_stm > 0 and k_stm.shape[2] > w_stm:
                k_stm = k_stm[:, :, -w_stm:, :]
                v_stm = v_stm[:, :, -w_stm:, :]
        else:
            k_stm = k_rot
            v_stm = v_raw

        # Concatenate external Top-k memory slots if active and gate is not silent
        if ext_kv is not None and ext_kv[0].shape[2] > 0 and beta_gate > -11.5:
            k_ext_in, v_ext_in = ext_kv  # [1, H, k, hd]
            k_len = k_ext_in.shape[2]
            if ext_proj is not None:
                # Optional one-time frozen-backbone linear dialect adapter (identity-residual)
                wk_ext, wv_ext = ext_proj
                ke_flat = k_ext_in.transpose(1, 2).contiguous().view(1, k_len, D)
                ve_flat = v_ext_in.transpose(1, 2).contiguous().view(1, k_len, D)
                k_ext_in = (ke_flat + wk_ext(ke_flat)).view(1, k_len, self.n_heads, self.head_dim).transpose(1, 2)
                v_ext_in = (ve_flat + wv_ext(ve_flat)).view(1, k_len, self.n_heads, self.head_dim).transpose(1, 2)

            if use_post_rope_bug:
                k_ext_rot = k_ext_in
            else:
                # Rotate retrieved Pre-RoPE K vectors on the fly to fixed anchor offset (-W_stm)
                off = int(anchor_offset if anchor_offset is not None else max(1, w_stm))
                anchor_pos = torch.full((k_len,), float(pos_q - off), device=x.device, dtype=torch.float32)
                cos_a, sin_a = rope_cos_sin(anchor_pos, inv_freq)
                k_ext_rot = apply_rope(k_ext_in, cos_a, sin_a)

            k_all = torch.cat([k_stm, k_ext_rot], dim=2)
            v_all = torch.cat([v_stm, v_ext_in], dim=2)

            n_stm = k_stm.shape[2]
            attn_bias = torch.zeros((1, 1, 1, n_stm + k_len), device=x.device, dtype=q_rot.dtype)
            if delta_slot is not None and len(delta_slot) == k_len:
                attn_bias[0, 0, 0, n_stm:] = float(beta_gate) + delta_slot.to(device=x.device, dtype=q_rot.dtype)
            else:
                attn_bias[0, 0, 0, n_stm:] = float(beta_gate)

            y = F.scaled_dot_product_attention(q_rot, k_all, v_all, attn_mask=attn_bias, is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q_rot, k_stm, v_stm, is_causal=False)

        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(y), (k_stm, v_stm), captured

    def forward_seq(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Fast batched causal forward for pretraining / long-context ceiling evaluation."""
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), cos, sin)
        k = apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(y)


class AdaptTransformerBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, ff: int):
        super().__init__()
        self.norm1 = RMSNorm(d)
        self.attn = AdaptCausalSelfAttention(d, n_heads)
        self.norm2 = RMSNorm(d)
        self.mlp = SwiGLU(d, ff)

    def forward_seq(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn.forward_seq(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x

    def forward_step(
        self,
        x: torch.Tensor,
        pos_q: int,
        inv_freq: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None,
        w_stm: int,
        ext_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        beta_gate: float = -12.0,
        delta_slot: torch.Tensor | None = None,
        anchor_offset: int | None = None,
        use_post_rope_bug: bool = False,
        ext_proj: tuple[nn.Linear, nn.Linear] | None = None,
        capture_pre_rope: bool = False,
        delta_lora_fn: Any = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None]:
        a, new_kv, cap = self.attn.forward_step(
            self.norm1(x), pos_q, inv_freq, past_kv, w_stm,
            ext_kv=ext_kv, beta_gate=beta_gate, delta_slot=delta_slot,
            anchor_offset=anchor_offset, use_post_rope_bug=use_post_rope_bug,
            ext_proj=ext_proj, capture_pre_rope=capture_pre_rope,
        )
        x = x + a
        x = x + self.mlp(self.norm2(x))
        if delta_lora_fn is not None:
            x = x + delta_lora_fn(x)
        return x, new_kv, cap


class LocalAdaptorTransformer(nn.Module):
    """
    Modern Causal Transformer compatible with TinyModernTransformer state_dicts AND
    native Pre-RoPE KV tapping/injection at middle-to-upper layers l in {L//2, 3*L//4}.
    """

    def __init__(
        self,
        V: int = 2048,
        d: int = 128,
        L: int = 4,
        H: int = 4,
        ff: int = 320,
        max_seq: int = 4096,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        self.cfg = {
            "V": V, "d": d, "L": L, "H": H, "ff": ff,
            "max_seq": max_seq, "rope_theta": rope_theta,
        }
        self.tok_emb = nn.Embedding(V, d)
        self.blocks = nn.ModuleList([AdaptTransformerBlock(d, H, ff) for _ in range(L)])
        self.norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, V, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # Tied weights
        self.register_buffer("inv_freq", build_inv_freq(d // H, theta=rope_theta), persistent=False)

        self.apply(self._init_weights)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.o_proj.weight, std=0.02 / math.sqrt(2.0 * L))
            nn.init.normal_(blk.mlp.w2.weight, std=0.02 / math.sqrt(2.0 * L))

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def default_tapped_layers(self) -> list[int]:
        L = len(self.blocks)
        if L <= 4:
            return [1, 2] if L >= 3 else [max(0, L - 1)]
        return sorted(list({L // 2, (3 * L) // 4}))

    def forward_seq(self, idx: torch.Tensor) -> torch.Tensor:
        """Standard causal sequence forward for pretraining and W_long ceiling eval."""
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device, dtype=torch.float32)
        cos, sin = rope_cos_sin(pos, self.inv_freq)
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk.forward_seq(x, cos, sin)
        return self.lm_head(self.norm(x))

    @torch.no_grad()
    def forward_lower(
        self,
        tok_id: int,
        pos_q: int,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor] | None],
        w_stm: int,
        tap0: int,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """
        Run untouched lower layers 0 .. tap0-1 ONCE per step.
        Returns invariant hidden state h_{tap0} ([1, 1, d]) and updated lower KVs.
        """
        device = self.tok_emb.weight.device
        idx = torch.tensor([[int(tok_id)]], device=device, dtype=torch.long)
        x = self.tok_emb(idx)
        lower_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i in range(tap0):
            x, nkv, _ = self.blocks[i].forward_step(
                x, pos_q, self.inv_freq, past_kvs[i], w_stm
            )
            lower_kvs.append(nkv)
        return x, lower_kvs

    @torch.no_grad()
    def forward_upper(
        self,
        h_tap0: torch.Tensor,
        pos_q: int,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor] | None],
        w_stm: int,
        tapped_layers: list[int],
        ext_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        beta_gate: float = -12.0,
        delta_slot: torch.Tensor | None = None,
        anchor_offset: int | None = None,
        use_post_rope_bug: bool = False,
        ext_projs: dict[int, tuple[nn.Linear, nn.Linear]] | None = None,
        capture_pre_rope: bool = False,
        delta_lora_fns: dict[int, Any] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor]]]:
        """
        Run upper layers tap0 .. L-1 starting from invariant h_tap0.
        Because Base Pass and Adapted Pass share forward_lower, checking NLL_base vs NLL_adapt
        only evaluates layers tap0..L-1!
        """
        tap0 = tapped_layers[0]
        tap_map = {l: idx for idx, l in enumerate(tapped_layers)}
        x = h_tap0
        upper_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        captured_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []

        for l in range(tap0, len(self.blocks)):
            is_tapped = l in tap_map
            ekv = None
            eproj = None
            if is_tapped and ext_kvs is not None and len(ext_kvs) > tap_map[l]:
                ekv = ext_kvs[tap_map[l]]
            if is_tapped and ext_projs is not None and l in ext_projs:
                eproj = ext_projs[l]
            dl_fn = delta_lora_fns.get(l) if delta_lora_fns is not None else None

            x, nkv, cap = self.blocks[l].forward_step(
                x, pos_q, self.inv_freq, past_kvs[l], w_stm,
                ext_kv=ekv,
                beta_gate=beta_gate if is_tapped else -12.0,
                delta_slot=delta_slot if is_tapped else None,
                anchor_offset=anchor_offset,
                use_post_rope_bug=use_post_rope_bug,
                ext_proj=eproj,
                capture_pre_rope=(capture_pre_rope and is_tapped),
                delta_lora_fn=dl_fn,
            )
            upper_kvs.append(nkv)
            if cap is not None:
                captured_kvs.append(cap)

        logits = self.lm_head(self.norm(x))[0, 0]  # [V]
        return logits, upper_kvs, captured_kvs


# ---------- Optional One-Time Frozen-Backbone Calibration Fallback (W_K^ext, W_V^ext) ----------

class ExtKVCalibrator(nn.Module):
    """
    Optional tiny identity-residual linear adapters (W_K^ext, W_V^ext) applied ONLY to
    retrieved external slots, calibrated once while keeping 100% of the backbone frozen.
    """

    def __init__(self, d_kv: int, tapped_layers: list[int]):
        super().__init__()
        self.tapped_layers = list(tapped_layers)
        self.projs = nn.ModuleDict()
        for l in self.tapped_layers:
            wk = nn.Linear(d_kv, d_kv, bias=False)
            wv = nn.Linear(d_kv, d_kv, bias=False)
            nn.init.zeros_(wk.weight)
            nn.init.zeros_(wv.weight)
            self.projs[f"k_{l}"] = wk
            self.projs[f"v_{l}"] = wv

    def layer_dict(self) -> dict[int, tuple[nn.Linear, nn.Linear]]:
        return {l: (self.projs[f"k_{l}"], self.projs[f"v_{l}"]) for l in self.tapped_layers}


# ---------- Streaming Adaptor-TM Runner (Zero-Backprop Online Loop) ----------

@dataclass
class StepOutcome:
    nll_base: float
    nll_adapt: float
    n_ret: int
    top1_pop: int
    beta_gate: float
    top1_pred_base: int
    top1_pred_adapt: int
    fb_flags: int
    wrote_slot: bool


class AdaptorStreamSession:
    """
    Runs a 100% frozen LocalAdaptorTransformer paired with the 0-FP Adaptor-TM C99 control plane.

    Key causality & memory alignment:
      - At step p (reading token x[p], predicting target y = x[p+1]):
          1. Lower layers 0..tap0-1 produce invariant h_tap0[p] -> drift-free 128 B address b_p.
          2. If a pending write was queued at step p-1 (for surprising token x[p]!), we capture
             (K_pre_rope[p], V_adapt[p]) at tapped layers and commit it under address b_{p-1}!
          3. Query adaptor_core(b_p) -> Top-k active slots, beta_gate, delta_slot, INT8 KV payloads.
          4. Run adapted upper pass (and base upper pass ONLY during online learning).
          5. Local 1-bit counterfactual feedback (NLL_adapt vs NLL_base) updates GateTM/RouteTM/VetoTM
             in microseconds and tells WriteTM whether to queue a pending write for y = x[p+1]!
    """

    def __init__(
        self,
        model: LocalAdaptorTransformer,
        core: AdaptorCoreBridge,
        addressor: DriftFreeAddressor,
        quantizer: KVQuantizer,
        w_stm: int = 256,
        top_k: int = 12,
        anchor_offset: int | None = None,
        use_post_rope_bug: bool = False,
        calibrator: ExtKVCalibrator | None = None,
        delta_lora_fns: dict[int, Any] | None = None,
    ):
        self.model = model
        self.core = core
        self.addressor = addressor
        self.quantizer = quantizer
        self.w_stm = int(w_stm)
        self.top_k = int(top_k)
        self.anchor_offset = anchor_offset
        self.use_post_rope_bug = use_post_rope_bug
        self.calibrator = calibrator
        self.delta_lora_fns = delta_lora_fns
        self.tapped_layers = model.default_tapped_layers()
        self.tap0 = self.tapped_layers[0]
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.reset_stm()

    def reset_stm(self) -> None:
        """Reset short-term sliding KV window (simulates new session / flushed context)."""
        self.pos = 0
        self.past_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.model.blocks)
        self.pending_write: tuple[np.ndarray, int, int, bool] | None = None
        self._h_ema: torch.Tensor | None = None

    @torch.no_grad()
    def step(
        self,
        tok_id: int,
        target_id: int | None = None,
        learn: bool = True,
        adapt_enabled: bool = True,
        entity_hash: int = 0,
        rel_hash: int = 0,
        probe_when_closed: bool = True,
        probe_beta: float = 0.5,
        score_base: bool = False,
    ) -> StepOutcome:
        """
        Process one token tok_id (and optionally score/learn against target_id = x[t+1]).
        Note: During normal inference (learn=False, score_base=False), only ONE single forward pass runs!
        """
        pos_q = self.pos
        h_tap0, lower_kvs = self.model.forward_lower(tok_id, pos_q, self.past_kvs, self.w_stm, self.tap0)
        h_u = F.normalize(h_tap0[0, 0].float(), dim=-1)
        self._h_ema = h_u if self._h_ema is None else (0.76 * self._h_ema + h_u)
        b_l = self.addressor.encode(self._h_ema)

        # Capture Pre-RoPE KV if previous step triggered a surprise write for this token!
        need_capture = self.pending_write is not None
        ext_projs = self.calibrator.layer_dict() if self.calibrator is not None else None

        # Query 0-FP Adaptor-TM C99 control plane
        if adapt_enabled:
            ret_ids, _scores, delta_np, raw_kv, beta_gate, top1_pop = self.core.query(b_l, top_k=self.top_k)
            n_ret = int(len(ret_ids))
        else:
            ret_ids = np.zeros(0, dtype=np.uint32)
            delta_np = np.zeros(0, dtype=np.float32)
            raw_kv = np.zeros(0, dtype=np.uint8)
            beta_gate = -12.0
            top1_pop = 0
            n_ret = 0

        ext_kvs = None
        delta_t = None
        if n_ret > 0:
            ext_kvs = self.quantizer.unpack_batch(raw_kv, n_ret, device=self.device, dtype=self.dtype)
            delta_t = torch.from_numpy(delta_np)

        # Adapted pass (also captures Pre-RoPE K_p, V_p cleanly because K_pre/V_raw depend only on h_l!)
        # Wait: for l > tap0, if a pending_write is active, capture from clean base state so stored KV
        # is never corrupted by an earlier retrieved memory!
        if learn or score_base or not adapt_enabled or need_capture or beta_gate <= -11.5 or n_ret == 0:
            logits_base, upper_kvs_base, captured_base = self.model.forward_upper(
                h_tap0, pos_q, self.past_kvs, self.w_stm, self.tapped_layers,
                ext_kvs=None, beta_gate=-12.0,
                use_post_rope_bug=self.use_post_rope_bug,
                capture_pre_rope=need_capture,
            )
        else:
            logits_base = None
            upper_kvs_base = None
            captured_base = []

        # Commit pending surprise-gated write from step p-1 using clean Pre-RoPE KV of token x[p]!
        wrote_slot = False
        if self.pending_write is not None and len(captured_base) == len(self.tapped_layers):
            prev_b, prev_eh, prev_rh, prev_force = self.pending_write
            payload = self.quantizer.pack(captured_base)
            self.core.write(prev_b, payload, entity_hash=prev_eh, rel_hash=prev_rh, force_retract=prev_force)
            wrote_slot = True
        self.pending_write = None

        # Compute adapted logits (if gate is silent, adapted == base with zero extra compute!)
        eff_beta = beta_gate
        probed = False
        if adapt_enabled and n_ret > 0 and beta_gate > -11.5:
            logits_adapt, upper_kvs_adapt, _ = self.model.forward_upper(
                h_tap0, pos_q, self.past_kvs, self.w_stm, self.tapped_layers,
                ext_kvs=ext_kvs, beta_gate=eff_beta, delta_slot=delta_t,
                anchor_offset=self.anchor_offset,
                use_post_rope_bug=self.use_post_rope_bug,
                ext_projs=ext_projs,
                delta_lora_fns=self.delta_lora_fns,
            )
        elif adapt_enabled and learn and probe_when_closed and n_ret > 0 and target_id is not None:
            # Counterfactual exploration probe during online learning: measure what WOULD happen
            # if GateTM opened on this candidate so GateTM gets exact +/- labels (never runs at eval!)
            probed = True
            logits_probe, _, _ = self.model.forward_upper(
                h_tap0, pos_q, self.past_kvs, self.w_stm, self.tapped_layers,
                ext_kvs=ext_kvs, beta_gate=probe_beta, delta_slot=delta_t,
                anchor_offset=self.anchor_offset,
                use_post_rope_bug=self.use_post_rope_bug,
                ext_projs=ext_projs,
                delta_lora_fns=self.delta_lora_fns,
            )
            logits_adapt = logits_base
            upper_kvs_adapt = upper_kvs_base
        else:
            logits_adapt = logits_base
            upper_kvs_adapt = upper_kvs_base

        # Advance STM KV cache (keep clean STM cache when base ran, or adapted STM during eval-only)
        use_upper = upper_kvs_base if upper_kvs_base is not None else upper_kvs_adapt
        self.past_kvs = lower_kvs + use_upper
        self.pos += 1

        # Score against target_id & run local 1-bit C99 counterfactual update
        nll_base = 0.0
        nll_adapt = 0.0
        fb_flags = 0
        pred_base = int(torch.argmax(logits_base).item()) if logits_base is not None else -1
        pred_adapt = int(torch.argmax(logits_adapt).item()) if logits_adapt is not None else pred_base

        if target_id is not None:
            tgt = torch.tensor([int(target_id)], device=self.device, dtype=torch.long)
            if logits_base is not None:
                nll_base = float(F.cross_entropy(logits_base.unsqueeze(0).float(), tgt).item())
            if logits_adapt is not None:
                nll_adapt = float(F.cross_entropy(logits_adapt.unsqueeze(0).float(), tgt).item())
            else:
                nll_adapt = nll_base

            if learn and adapt_enabled:
                # If we probed while closed, feed the counterfactual probe NLL to GateTM/RouteTM/VetoTM
                nll_fb = float(F.cross_entropy(logits_probe.unsqueeze(0).float(), tgt).item()) if probed else nll_adapt
                fb_flags = self.core.feedback(
                    b_l, ret_ids, top1_pop, nll_base, nll_fb,
                    entity_hash=entity_hash, rel_hash=rel_hash,
                )
                if fb_flags & AD_FB_SHOULD_WRITE:
                    self.pending_write = (b_l.copy(), entity_hash, rel_hash, bool(fb_flags & 0x02))

        return StepOutcome(
            nll_base=nll_base,
            nll_adapt=nll_adapt,
            n_ret=n_ret,
            top1_pop=top1_pop,
            beta_gate=beta_gate,
            top1_pred_base=pred_base,
            top1_pred_adapt=pred_adapt,
            fb_flags=fb_flags,
            wrote_slot=wrote_slot,
        )


# ---------- HuggingFace Qwen2 / Llama Frozen Backend (CPU / MPS / CUDA) ----------

def _hf_rope_theta(cfg) -> float:
    rp = getattr(cfg, "rope_parameters", None)
    if isinstance(rp, dict) and rp.get("rope_theta") is not None:
        return float(rp["rope_theta"])
    rs = getattr(cfg, "rope_scaling", None)
    if isinstance(rs, dict) and rs.get("rope_theta") is not None:
        return float(rs["rope_theta"])
    rt = getattr(cfg, "rope_theta", None)
    if rt is not None:
        return float(rt)
    return 1000000.0


_DEFAULT_CALIB_PROSE = (
    "Across temperate mountain valleys, river basins carry seasonal snowmelt past terraced "
    "orchards, limestone bridges, and quiet market towns. Botanists cataloging alpine meadows "
    "record blooming dates alongside barometric pressure and evening frost readings in ledger "
    "notebooks. Over decades, careful observers notice subtle shifts in migration timing, soil "
    "moisture, and canopy density that single-season surveys routinely overlook. Local archives "
    "preserve these handwritten measurements so future researchers can compare long-term climate "
    "patterns without relying on fragile instruments."
)


@torch.no_grad()
def detect_induction_layers(
    model,
    tokenizer,
    n_tap_layers: int | None = None,
    min_layer: int | None = None,
    mass_threshold: float | None = 0.90,
    min_taps: int = 6,
    max_taps: int = 12,
) -> tuple[list[int], list[tuple[int, float]]]:
    """
    Generic, zero-leakage 1-pass induction-head detector for any frozen HF CausalLM.
    Runs a single tiny synthetic key-value repetition probe (~0.2s) and ranks layers
    l >= min_layer by max-head attention onto the repeated value position.

    Layer selection modes:
      - If `n_tap_layers` is given (> 0): select exact top-`n_tap_layers` layers.
      - Otherwise (`n_tap_layers is None` or `<= 0`): accumulate layers in descending score
        order until cumulative induction mass >= `mass_threshold` (default 90%), clamped to
        `[min_taps, max_taps]`. Automatically adapts from compact 0.5B models to distributed 7B+
        induction circuits without hand-tuned fixed caps.
    """
    n_layers = int(model.config.num_hidden_layers)
    lo = (n_layers // 4) if min_layer is None else int(min_layer)
    device = next(model.parameters()).device

    probe_prefix = "Item alpha has tag"
    probe_full = "Item alpha has tag cobalt. Item beta has tag quartz. Item gamma has tag bronze. Item alpha has tag"
    p_pref = tokenizer.encode(probe_prefix, add_special_tokens=False)
    p_full = tokenizer.encode(probe_full, add_special_tokens=False)
    val_pos = len(p_pref)

    # Temporarily switch to eager attention if needed to read attention weights cleanly
    orig_impl = getattr(model.config, "_attn_implementation", None)
    if orig_impl != "eager" and hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation("eager")
        except Exception:
            pass
    out = model(torch.tensor([p_full], device=device, dtype=torch.long), output_attentions=True)
    if orig_impl is not None and orig_impl != "eager" and hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation(orig_impl)
        except Exception:
            pass

    ranked: list[tuple[float, int]] = []
    for l, att in enumerate(out.attentions):
        if l < lo:
            continue
        score = float(att[0, :, -1, val_pos].max().item())
        ranked.append((score, l))
    del out
    if device.type == "cuda":
        torch.cuda.empty_cache()
    ranked.sort(reverse=True)

    if n_tap_layers is not None and int(n_tap_layers) > 0:
        chosen = sorted([l for _, l in ranked[: min(int(n_tap_layers), len(ranked))]])
    else:
        th = 0.90 if mass_threshold is None else float(mass_threshold)
        total_mass = sum(max(0.0, sc) for sc, _ in ranked)
        lo_k = min(max(1, int(min_taps)), len(ranked))
        hi_k = min(max(lo_k, int(max_taps)), len(ranked))
        picked: list[int] = []
        cum = 0.0
        for sc, l in ranked[:hi_k]:
            picked.append(l)
            cum += max(0.0, sc)
            if len(picked) >= lo_k and (total_mass <= 1e-9 or (cum / total_mass) >= th):
                break
        chosen = sorted(picked)
    return chosen, [(l, round(sc, 4)) for sc, l in ranked]


# ---------- Contiguous All-Layer Episode KV Store (BF16 / Symmetric INT8) ----------

@dataclass
class EpisodeKVEntry:
    episode_id: int
    tok_ids: list[int]
    layers_raw: list[tuple[torch.Tensor, torch.Tensor]] | None
    layers_q8: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] | None
    nbytes: int


def quantize_kv_span_int8(
    k_pre: torch.Tensor, v_raw: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric per-head per-token INT8 quantization for [Hkv, m, hd] -> 50% BF16 / 25% FP32 RAM."""
    kf = k_pre.detach().float()
    vf = v_raw.detach().float()
    ks = kf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    vs = vf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    kq = torch.round(kf / ks).clamp(-127, 127).to(torch.int8).cpu()
    vq = torch.round(vf / vs).clamp(-127, 127).to(torch.int8).cpu()
    return kq, ks.to(torch.float16).cpu(), vq, vs.to(torch.float16).cpu()


def dequantize_kv_span_int8(
    q_tup: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    kq, ks, vq, vs = q_tup
    k = (kq.to(device=device, dtype=torch.float32) * ks.to(device=device, dtype=torch.float32)).to(dtype)
    v = (vq.to(device=device, dtype=torch.float32) * vs.to(device=device, dtype=torch.float32)).to(dtype)
    return k, v


class HFAdaptorSession:
    """
    Frozen HuggingFace Qwen2 / Llama CausalLM wrapper (e.g. Qwen2.5-0.5B / 1.5B / 7B on CPU/MPS/CUDA).

    Supports two neural KV injection modes behind ONE unified interface (100% SHA-256 frozen backbone):
      1. `vprefix_mode=True` (v4 Production Default — Contiguous All-Layer INT8 Non-Destructive VPrefix-Replay):
         - 0-FP C99 arena stores ONLY the lightweight 128 B binary trigger index (`kv_bytes=0`, ~153 B/slot,
           scaling to 5M+ slots in RAM at <2 ms).
         - Contiguous all-layer (`L/L`) Pre-RoPE episode KVs are stored in symmetric INT8 (50% BF16 RAM,
           ~0.003 NLL quantization delta) with ZERO Swiss-cheese gaps.
         - When 0-FP C99 GateTM opens, runs ONE short batched forward pass of the active clause over
           `[RoPE(ep_kv, -m..-1) ; prior_stm ; clause]` at `beta=0.0` (non-destructive: preserves prior
           sentences and unmounts cleanly at sentence boundaries!), while keeping Layer-2 addressing 100%
           drift-free via a clean 2-layer `_addr_past_kvs`.
      2. `vprefix_mode=False` (Legacy v3 Partial-Layer Single-Step Injection — kept for ablations such as
         Post-RoPE Bug and Blind [L/2, 3L/4]).
    """

    def __init__(
        self,
        model_id: str,
        w_stm: int = 256,
        top_k: int = 12,
        device: str = "auto",
        dtype: str = "float16",
        tapped_layers: list[int] | None = None,
        n_auto_taps: int | None = None,
        mass_threshold: float = 0.90,
        addr_layer: int | None = None,
        sink_tokens: int = 4,
        beta_scale: float = 1.0,
        use_post_rope_bug: bool = False,
        center_addr: bool = True,
        vprefix_mode: bool = False,
        quant_int8: bool = True,
        vprefix_beta: float = 0.0,
        pretrained_model=None,
        pretrained_tokenizer=None,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        if device == "auto":
            if torch.cuda.is_available():
                dev = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                dev = torch.device("mps")
            else:
                dev = torch.device("cpu")
        else:
            dev = torch.device(device)

        if dtype == "auto":
            if dev.type == "cuda":
                dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            elif dev.type == "mps":
                dt = torch.bfloat16
            else:
                dt = torch.float32
        else:
            dt = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
            if dev.type == "cpu" and dt == torch.float16:
                dt = torch.float32

        self.model_id = str(model_id)
        self.device = dev
        self.dtype = dt
        self.w_stm = int(w_stm)
        self.top_k = int(top_k)
        self.sink_tokens = max(0, int(sink_tokens))
        self.beta_scale = float(beta_scale)
        self.use_post_rope_bug = bool(use_post_rope_bug)
        self.center_addr = bool(center_addr)
        self.vprefix_mode = bool(vprefix_mode)
        self.quant_int8 = bool(quant_int8)
        self.vprefix_beta = float(vprefix_beta)

        self.tokenizer = pretrained_tokenizer if pretrained_tokenizer is not None else AutoTokenizer.from_pretrained(model_id)
        if pretrained_model is not None:
            self.model = pretrained_model
            self.device = next(self.model.parameters()).device
            self.dtype = next(self.model.parameters()).dtype
        else:
            try:
                self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt).to(dev)
            except TypeError:
                self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dt).to(dev)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        cfg = self.model.config
        self.n_layers = int(cfg.num_hidden_layers)
        self.d_model = int(cfg.hidden_size)
        self.n_heads = int(cfg.num_attention_heads)
        self.n_kv_heads = int(getattr(cfg, "num_key_value_heads", self.n_heads))
        self.head_dim = int(getattr(cfg, "head_dim", self.d_model // self.n_heads))

        if self.vprefix_mode:
            self.tapped_layers = list(range(self.n_layers)) if tapped_layers is None else sorted(list(set(int(l) for l in tapped_layers)))
            self.tap0 = self.tapped_layers[0]
            self.addr_layer = 2 if addr_layer is None else max(0, int(addr_layer))
        else:
            if tapped_layers is not None:
                self.tapped_layers = sorted(list(set(int(l) for l in tapped_layers)))
            else:
                n_arg = None if (n_auto_taps is None or int(n_auto_taps) <= 0) else int(n_auto_taps)
                self.tapped_layers, _ = detect_induction_layers(
                    self.model, self.tokenizer, n_tap_layers=n_arg, mass_threshold=mass_threshold
                )
            self.tap0 = self.tapped_layers[0]
            self.addr_layer = min(self.tap0, 2 if addr_layer is None else max(0, int(addr_layer)))
        self._tap_set = set(self.tapped_layers)

        self.rope_theta = _hf_rope_theta(cfg)
        self.inv_freq = build_inv_freq(self.head_dim, theta=self.rope_theta, device=self.device)
        self.sem_layer = max(self.addr_layer + 1, self.n_layers // 2)

        self.addressor = DriftFreeAddressor(self.d_model, device=self.device)
        self.hybrid_addressor = DualBandHybridAddressor(self.d_model, device=self.device)
        self.quantizer = KVQuantizer(len(self.tapped_layers), self.n_kv_heads, self.head_dim)
        self.core = AdaptorCoreBridge(0 if self.vprefix_mode else self.quantizer.slot_bytes, top_k=top_k)
        self.episodes: dict[int, EpisodeKVEntry] = {}
        self.calibrator: ExtKVCalibrator | None = None
        self._addr_mu: torch.Tensor | None = None
        self._sem_mu: torch.Tensor | None = None
        self.calib_mean_nll: float = 4.4
        self.calib_std_nll: float = 3.0
        self.calib_bg_mean: float = 10.0
        self.calib_bg_p95: int = 15
        self.calib_bg_max: int = 20
        self.recommended_tau_write: float = 2.2
        self.recommended_tau_filler: float = 2.75
        self.recommended_gate_open_pop: int = 25
        self.recommended_gate_peak_floor: int = 12
        self.recommended_hybrid_open_pop: int = 22
        self.recommended_hybrid_peak_floor: int = 10
        self._cap_active: bool = False
        self._cap_ep_id: int = 0
        self._cap_written: bool = False
        self._cap_toks: list[int] = []
        self._cap_k: dict[int, list[torch.Tensor]] = {}
        self._cap_v: dict[int, list[torch.Tensor]] = {}
        self._calibrate_backbone_stats()
        self.reset_stm()

    @torch.no_grad()
    def _calibrate_backbone_stats(self) -> None:
        """
        Single deterministic reference pass over neutral generic prose (cached on `self.model`)
        producing:
          1. `mu_ref` & `mu_sem`: fixed Layer-`addr_layer` and Layer-`sem_layer` (`L//2`) mean
             vectors eliminating Qwen2.5 anisotropy/outlier channels with ZERO cross-session drift.
          2. `recommended_tau_write` / `recommended_tau_filler`: relative WriteTM surprise cutoffs
             scaled to the frozen backbone's own baseline NLL.
          3. `recommended_gate_open_pop` / `recommended_gate_peak_floor` (+ hybrid Dual-Band floors):
             auto-calibrated GateTM clean-prose POPCNT & peak-SNR floors on `_DEFAULT_CALIB_PROSE`.
        """
        cache = getattr(self.model, "_adaptor_calib_cache", None)
        if cache is None:
            cache = {}
            setattr(self.model, "_adaptor_calib_cache", cache)
        key = (self.addr_layer, self.sem_layer, self.center_addr)
        if key not in cache:
            ids = self.tokenizer.encode(_DEFAULT_CALIB_PROSE, add_special_tokens=False)
            inp = torch.tensor([ids], device=self.device, dtype=torch.long)
            out = self.model(inp, output_hidden_states=True, use_cache=False)
            h_all = out.hidden_states[self.addr_layer][0].float()  # [T, d_model]
            h_sem_all = out.hidden_states[self.sem_layer][0].float()  # [T, d_model]
            mu_cpu = (h_all[1:] if h_all.shape[0] > 2 else h_all).mean(dim=0).detach().cpu()
            sem_mu_cpu = (h_sem_all[1:] if h_sem_all.shape[0] > 2 else h_sem_all).mean(dim=0).detach().cpu()
            logits = out.logits[0, :-1].float()
            tgts = inp[0, 1:]
            nlls = F.cross_entropy(logits, tgts, reduction="none")
            sl = nlls[4:] if nlls.numel() > 8 else nlls
            mean_nll = float(sl.mean().item())
            std_nll = float(sl.std().item()) if sl.numel() > 1 else 2.5

            self._addr_mu = mu_cpu.to(device=self.device, dtype=torch.float32) if self.center_addr else None
            self._sem_mu = sem_mu_cpu.to(device=self.device, dtype=torch.float32) if self.center_addr else None
            hn = self._norm_addr_vec(h_all)
            ema = None
            keys_b: list[np.ndarray] = []
            for t in range(int(hn.shape[0])):
                ema = hn[t] if ema is None else (0.76 * ema + hn[t])
                if t >= 4:
                    keys_b.append(self.addressor.encode(ema))
            if len(keys_b) >= 24:
                max_pops = []
                for i in range(len(keys_b)):
                    ki = keys_b[i]
                    best = 0
                    for j in range(len(keys_b)):
                        if abs(i - j) < 12:
                            continue
                        ov = sum(int(bin(int(x)).count("1")) for x in (ki & keys_b[j]))
                        if ov > best:
                            best = ov
                    max_pops.append(best)
                bg_mean = float(np.mean(max_pops))
                bg_p95 = int(round(float(np.percentile(max_pops, 95))))
                bg_max = int(max(max_pops))
            else:
                bg_mean, bg_p95, bg_max = 10.0, 15, 20

            # Calibrate Dual-Band Hybrid clean-prose background floor across non-overlapping 16-tok spans
            hs_n = self._norm_sem_vec(h_sem_all)
            hyb_keys: list[np.ndarray] = []
            span = 16
            for st in range(0, max(0, len(ids) - span + 1), span):
                seg_ids = ids[st : st + span]
                seg_txt = self.tokenizer.decode(seg_ids, skip_special_tokens=True)
                seg_h = hs_n[st : st + span].mean(dim=0)
                hyb_keys.append(self.hybrid_addressor.encode(seg_h, seg_txt))
            if len(hyb_keys) >= 4:
                hyb_ovs = []
                for i in range(len(hyb_keys)):
                    for j in range(i + 1, len(hyb_keys)):
                        ov = sum(int(bin(int(x)).count("1")) for x in (hyb_keys[i] & hyb_keys[j]))
                        hyb_ovs.append(ov)
                hyb_p95 = int(round(float(np.percentile(hyb_ovs, 95))))
                hyb_mean = float(np.mean(hyb_ovs))
            else:
                hyb_p95, hyb_mean = 11, 7.0

            del out, h_all, h_sem_all, hn, hs_n, logits, nlls
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            cache[key] = (mu_cpu, sem_mu_cpu, mean_nll, std_nll, bg_mean, bg_p95, bg_max, hyb_mean, hyb_p95)
        mu_cpu, sem_mu_cpu, mean_nll, std_nll, bg_mean, bg_p95, bg_max, hyb_mean, hyb_p95 = cache[key]
        self._addr_mu = mu_cpu.to(device=self.device, dtype=torch.float32) if self.center_addr else None
        self._sem_mu = sem_mu_cpu.to(device=self.device, dtype=torch.float32) if self.center_addr else None
        self.calib_mean_nll = round(mean_nll, 4)
        self.calib_std_nll = round(std_nll, 4)
        self.calib_bg_mean = round(bg_mean, 2)
        self.calib_bg_p95 = int(bg_p95)
        self.calib_bg_max = int(bg_max)
        self.recommended_tau_write = round(max(1.40, min(2.30, 0.50 * mean_nll)), 2)
        self.recommended_tau_filler = round(self.recommended_tau_write * 1.25, 2)
        self.recommended_gate_open_pop = max(22, min(38, int(bg_p95) + 10))
        self.recommended_gate_peak_floor = max(13, min(15, self.recommended_gate_open_pop - int(round(bg_mean)) - 2))
        self.recommended_hybrid_open_pop = max(18, min(23, int(hyb_p95) + 6))
        self.recommended_hybrid_peak_floor = max(7, min(10, int(hyb_p95 - round(hyb_mean)) + 3))
        self.core.set_gate_floors(self.recommended_gate_open_pop, self.recommended_gate_peak_floor)

    def _norm_addr_vec(self, h: torch.Tensor) -> torch.Tensor:
        """
        Drift-free anisotropy removal (0-training, 100% deterministic across sessions):
        subtracts fixed backbone reference mean `mu_ref` and clamps extreme outlier channels
        at +-3*RMS before L2-normalizing into the 64-of-1024 SimHash addressor.
        """
        hf = h.float()
        if self._addr_mu is not None:
            hf = hf - self._addr_mu
            rms = torch.sqrt(torch.mean(hf * hf, dim=-1, keepdim=True) + 1e-8)
            hf = torch.clamp(hf, -3.0 * rms, 3.0 * rms)
        return F.normalize(hf, dim=-1)

    def _norm_sem_vec(self, h: torch.Tensor) -> torch.Tensor:
        """Anisotropy removal on mid-layer `sem_layer` (L//2) for semantic Dual-Band keys."""
        hf = h.float()
        if self._sem_mu is not None:
            hf = hf - self._sem_mu
            rms = torch.sqrt(torch.mean(hf * hf, dim=-1, keepdim=True) + 1e-8)
            hf = torch.clamp(hf, -3.0 * rms, 3.0 * rms)
        return F.normalize(hf, dim=-1)

    @torch.no_grad()
    def _forward_capture(
        self,
        ids: list[int],
        compute_kv: bool = False,
        need_sem: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor, dict[int, torch.Tensor], dict[int, torch.Tensor]]:
        T = len(ids)
        x = self.model.model.embed_tokens(torch.tensor([ids], device=self.device, dtype=torch.long))
        pos_t = torch.arange(0, T, device=self.device, dtype=torch.float32)
        mask = torch.zeros((1, 1, T, T), device=self.device, dtype=self.dtype)
        future = torch.triu(torch.ones((T, T), device=self.device, dtype=torch.bool), diagonal=1)
        mask.masked_fill_(future, float("-inf"))
        rep = self.n_heads // self.n_kv_heads

        cap_k: dict[int, torch.Tensor] = {}
        cap_v: dict[int, torch.Tensor] = {}
        h_sem_seq: torch.Tensor | None = None

        for l in range(self.n_layers):
            layer = self.model.model.layers[l]
            attn = layer.self_attn
            res = x
            h = layer.input_layernorm(x)
            q_pre = attn.q_proj(h).view(1, T, self.n_heads, self.head_dim).transpose(1, 2)
            k_pre = attn.k_proj(h).view(1, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v_raw = attn.v_proj(h).view(1, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
            q_rot = self._apply_hf_rope(q_pre, pos_t)
            k_rot = self._apply_hf_rope(k_pre, pos_t)
            if compute_kv and l in self._tap_set:
                cap_k[l] = k_rot[0] if self.use_post_rope_bug else k_pre[0]
                cap_v[l] = v_raw[0]
            k_use = k_rot.repeat_interleave(rep, dim=1) if rep > 1 else k_rot
            v_use = v_raw.repeat_interleave(rep, dim=1) if rep > 1 else v_raw
            y = F.scaled_dot_product_attention(q_rot, k_use, v_use, attn_mask=mask, is_causal=False)
            y = y.transpose(1, 2).contiguous().view(1, T, self.d_model)
            x = res + attn.o_proj(y)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
            if need_sem and l + 1 == self.sem_layer:
                h_sem_seq = x[0].float()

        logits = self.model.lm_head(self.model.model.norm(x))[0].float() if need_sem else torch.empty(0)
        return h_sem_seq, logits, cap_k, cap_v

    @torch.no_grad()
    def encode_text_semantic(
        self,
        text: str,
        compute_kv: bool = False,
        kv_prefix_text: str = "",
        kv_suffix_text: str = "",
        compute_key: bool = True,
        sentence_spans: list[tuple[int, int, str]] | None = None,
    ) -> dict[str, Any]:
        """
        Batched forward pass (no STM side-effects!) producing:
          - `h_sem`: clean surprise-salience-weighted Layer-(L//2) semantic vector [d_model]
            computed strictly on raw `text` (never shifted by `[title p.N]` citation prefixes!)
          - `b_hybrid`: 128 B Dual-Band (24b semantic + <=40b Disjunctive Bloom) uint64[16] key
          - `sent_keys` (if `sentence_spans` provided): contextualized per-sentence 128 B keys
            sliced directly from `h_sem_seq` with ZERO extra forward passes!
          - `tok_ids`, `cap_k`, `cap_v` (if `compute_kv=True`): all-layer Pre-RoPE K/V for
            `kv_prefix_text + text + kv_suffix_text` ready for INT8 storage
          - `mean_nll`: frozen backbone surprise across the text
        """
        out: dict[str, Any] = {}
        offsets: list[tuple[int, int]] | None = None
        if compute_key and sentence_spans and len(sentence_spans) > 1:
            try:
                enc_tok = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
                clean_ids = list(enc_tok["input_ids"])
                offsets = list(enc_tok["offset_mapping"])
            except Exception:
                clean_ids = self.tokenizer.encode(text, add_special_tokens=False)
        else:
            clean_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not clean_ids:
            clean_ids = [self.tokenizer.eos_token_id or 0]

        has_affix = bool(kv_prefix_text or kv_suffix_text)
        kv_ids = (
            self.tokenizer.encode(f"{kv_prefix_text}{text}{kv_suffix_text}", add_special_tokens=False)
            if (compute_kv and has_affix)
            else clean_ids
        )
        if not kv_ids:
            kv_ids = [self.tokenizer.eos_token_id or 0]

        if compute_key:
            # If no prefix/suffix, capture KV + clean semantic key in a single forward pass!
            h_sem_seq, logits, cap_k, cap_v = self._forward_capture(
                clean_ids, compute_kv=(compute_kv and not has_affix), need_sem=True,
            )
            T = len(clean_ids)
            if T >= 2:
                tgts = torch.tensor(clean_ids[1:], device=self.device, dtype=torch.long)
                tok_nlls = F.cross_entropy(logits[:-1], tgts, reduction="none")
                weights = torch.ones(T, device=self.device, dtype=torch.float32)
                weights[1:] = torch.clamp(tok_nlls, 0.25, 10.0)
                weights[0] = 0.5
                mean_nll = float(tok_nlls.mean().item())
            else:
                weights = torch.ones(T, device=self.device, dtype=torch.float32)
                mean_nll = 0.0

            hs = self._norm_sem_vec(h_sem_seq)
            w_sl = weights.unsqueeze(-1)
            h_pool = (hs * w_sl).sum(dim=0) / (w_sl.sum() + 1e-6)
            h_sem = F.normalize(0.90 * F.normalize(h_pool, dim=-1) + 0.10 * hs[-1], dim=-1)
            b_hybrid = self.hybrid_addressor.encode(h_sem, text)
            out["h_sem"] = h_sem.detach().cpu()
            out["b_hybrid"] = b_hybrid
            out["mean_nll"] = mean_nll
            out["tok_ids"] = kv_ids

            # Zero-cost contextualized sentence keys sliced from the same forward pass!
            if sentence_spans and len(sentence_spans) > 1 and T >= 2:
                sent_keys: list[np.ndarray] = []
                n_chars = max(1, len(text))
                for cs, ce, s_txt in sentence_spans:
                    if len(s_txt) < 18:
                        continue
                    if offsets is not None and len(offsets) == T:
                        idxs = [ti for ti, (a, b) in enumerate(offsets) if b > cs and a < ce]
                        if not idxs:
                            continue
                        lo, hi = idxs[0], idxs[-1] + 1
                    else:
                        lo = max(0, min(T - 1, int(T * cs / n_chars)))
                        hi = max(lo + 1, min(T, int(T * ce / n_chars) + 1))
                    hs_s = hs[lo:hi]
                    ws_s = w_sl[lo:hi]
                    hp_s = (hs_s * ws_s).sum(dim=0) / (ws_s.sum() + 1e-6)
                    h_sent = F.normalize(0.90 * F.normalize(hp_s, dim=-1) + 0.10 * hs_s[-1], dim=-1)
                    sent_keys.append(self.hybrid_addressor.encode(h_sent, s_txt))
                out["sent_keys"] = sent_keys

            if compute_kv and not has_affix:
                out["cap_k"] = cap_k
                out["cap_v"] = cap_v
            elif compute_kv and has_affix:
                _, _, cap_k2, cap_v2 = self._forward_capture(kv_ids, compute_kv=True, need_sem=False)
                out["cap_k"] = cap_k2
                out["cap_v"] = cap_v2
        elif compute_kv:
            # Fast lazy KV materialization path (no key recomputation!)
            _, _, cap_k2, cap_v2 = self._forward_capture(kv_ids, compute_kv=True, need_sem=False)
            out["tok_ids"] = kv_ids
            out["cap_k"] = cap_k2
            out["cap_v"] = cap_v2
        return out

    def _store_episode_kv(
        self, ep_id: int, tok_ids: list[int], cap_k: dict[int, torch.Tensor], cap_v: dict[int, torch.Tensor]
    ) -> None:
        nbytes = 0
        if self.quant_int8:
            q_list = []
            for l in self.tapped_layers:
                qt = quantize_kv_span_int8(cap_k[l], cap_v[l])
                q_list.append(qt)
                nbytes += sum(t.numel() * t.element_size() for t in qt)
            self.episodes[ep_id] = EpisodeKVEntry(ep_id, list(tok_ids), None, q_list, nbytes)
        else:
            r_list = []
            for l in self.tapped_layers:
                kc = cap_k[l].detach().cpu().clone()
                vc = cap_v[l].detach().cpu().clone()
                r_list.append((kc, vc))
                nbytes += kc.numel() * kc.element_size() + vc.numel() * vc.element_size()
            self.episodes[ep_id] = EpisodeKVEntry(ep_id, list(tok_ids), r_list, None, nbytes)

    def _unpack_episode_kv(self, ep_id: int) -> dict[int, tuple[torch.Tensor, torch.Tensor]] | None:
        ent = self.episodes.get(ep_id)
        if ent is None:
            return None
        out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        if ent.layers_q8 is not None:
            for l, q_tup in zip(self.tapped_layers, ent.layers_q8):
                k, v = dequantize_kv_span_int8(q_tup, self.device, self.dtype)
                out[l] = (k.unsqueeze(0), v.unsqueeze(0))
        elif ent.layers_raw is not None:
            for l, (k, v) in zip(self.tapped_layers, ent.layers_raw):
                out[l] = (k.unsqueeze(0).to(self.device, self.dtype), v.unsqueeze(0).to(self.device, self.dtype))
        return out

    def ep_store_mib(self) -> float:
        return sum(e.nbytes for e in self.episodes.values()) / (1024.0 * 1024.0)

    def finalize_episode(self) -> None:
        """Commit any pending contiguous captured episode KV span into the INT8/BF16 episode store."""
        if not self.vprefix_mode:
            return
        if self._cap_active and self._cap_written and self._cap_ep_id > 0 and self._cap_toks:
            if all(len(self._cap_k.get(l, [])) == len(self._cap_toks) for l in self.tapped_layers):
                cap_k = {l: torch.cat(self._cap_k[l], dim=1) for l in self.tapped_layers}
                cap_v = {l: torch.cat(self._cap_v[l], dim=1) for l in self.tapped_layers}
                self._store_episode_kv(self._cap_ep_id, self._cap_toks, cap_k, cap_v)
        self._cap_active = False
        self._cap_ep_id = 0
        self._cap_written = False
        self._cap_toks = []
        self._cap_k = {}
        self._cap_v = {}

    def _start_capture_episode(self, ep_id: int) -> None:
        self._cap_active = True
        self._cap_ep_id = int(ep_id)
        self._cap_written = False
        self._cap_toks = []
        self._cap_k = {l: [] for l in self.tapped_layers}
        self._cap_v = {l: [] for l in self.tapped_layers}

    def reset_stm(self) -> None:
        self.finalize_episode()
        self.pos = 0
        self.past_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * self.n_layers
        self.pending_write: tuple[np.ndarray, int, int, bool] | None = None
        self._h_ema: torch.Tensor | None = None
        self._clause_toks: list[int] = []
        self._replayed_ep: int | None = None
        self._mounted_ep_len: int = 0
        self._clause_base_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * self.n_layers
        self._clause_base_pos: int = 0
        self._addr_pos: int = 0
        self._addr_past_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * self.addr_layer
        self._caches_diverged: bool = False

    def new_episode(self, reset_ema: bool = True, reset_stm: bool = False) -> int:
        """
        Mark a hard episode/turn boundary: commits any pending captured episode KV,
        optionally resets EMA/STM, and advances the 0-FP C99 episode_id.
        """
        self.finalize_episode()
        self.pending_write = None
        if reset_stm:
            self.reset_stm()
        elif reset_ema:
            self._h_ema = None
        ep_id = self.core.next_episode()
        if self.vprefix_mode:
            self._start_capture_episode(ep_id)
        return ep_id

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def _apply_hf_rope(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Exact HuggingFace Qwen2/Llama half-split RoPE at arbitrary positions."""
        freqs = torch.outer(positions.float(), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().unsqueeze(0).unsqueeze(0).to(x.dtype)
        sin = emb.sin().unsqueeze(0).unsqueeze(0).to(x.dtype)
        return (x * cos) + (self._rotate_half(x) * sin)

    def _trim_stm(self, k_stm: torch.Tensor, v_stm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m_ep = self._mounted_ep_len if self.vprefix_mode else 0
        limit = self.w_stm + m_ep
        if self.w_stm > 0 and k_stm.shape[2] > limit:
            s = min(self.sink_tokens, self.w_stm // 4) + m_ep
            if s > 0 and s < limit:
                keep = limit - s
                k_stm = torch.cat([k_stm[:, :, :s, :], k_stm[:, :, -keep:, :]], dim=2)
                v_stm = torch.cat([v_stm[:, :, :s, :], v_stm[:, :, -keep:, :]], dim=2)
            else:
                k_stm = k_stm[:, :, -limit:, :]
                v_stm = v_stm[:, :, -limit:, :]
        return k_stm, v_stm

    @torch.no_grad()
    def _run_hf_layer(
        self,
        layer_idx: int,
        x: torch.Tensor,
        pos_q: int,
        ext_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        beta_gate: float = -12.0,
        delta_slot: torch.Tensor | None = None,
        capture_pre_rope: bool = False,
        delta_pockets: list[tuple[nn.Module, float]] | None = None,
        use_addr_cache: bool = False,
        trim_stm: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None]:
        layer = self.model.model.layers[layer_idx]
        attn = layer.self_attn
        residual = x
        h = layer.input_layernorm(x)

        B, T, _ = h.shape
        q_pre = attn.q_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k_pre = attn.k_proj(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_raw = attn.v_proj(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        pos_t = torch.arange(pos_q, pos_q + T, device=self.device, dtype=torch.float32)
        q_rot = self._apply_hf_rope(q_pre, pos_t)
        k_rot = self._apply_hf_rope(k_pre, pos_t)

        if capture_pre_rope:
            if T == 1 and not self.vprefix_mode:
                k_cap = k_rot[0, :, 0, :] if self.use_post_rope_bug else k_pre[0, :, 0, :]
                cap = (k_cap, v_raw[0, :, 0, :])
            else:
                k_cap = k_rot[0] if self.use_post_rope_bug else k_pre[0]
                cap = (k_cap, v_raw[0])
        else:
            cap = None

        pkv = self._addr_past_kvs[layer_idx] if use_addr_cache else self.past_kvs[layer_idx]
        if pkv is not None:
            k_stm = torch.cat([pkv[0], k_rot], dim=2)
            v_stm = torch.cat([pkv[1], v_raw], dim=2)
        else:
            k_stm, v_stm = k_rot, v_raw
        if trim_stm and (T == 1 or self.w_stm >= T):
            k_stm, v_stm = self._trim_stm(k_stm, v_stm)

        rep = self.n_heads // self.n_kv_heads
        if ext_kv is not None and ext_kv[0].shape[2] > 0 and beta_gate > -11.5 and T == 1:
            k_ext_in, v_ext_in = ext_kv
            k_len = k_ext_in.shape[2]
            if self.use_post_rope_bug:
                k_ext_rot = k_ext_in
            else:
                anchor = torch.full((k_len,), float(pos_q - self.w_stm), device=self.device, dtype=torch.float32)
                k_ext_rot = self._apply_hf_rope(k_ext_in, anchor)
            k_all = torch.cat([k_stm, k_ext_rot], dim=2)
            v_all = torch.cat([v_stm, v_ext_in], dim=2)
            if rep > 1:
                k_all = k_all.repeat_interleave(rep, dim=1)
                v_all = v_all.repeat_interleave(rep, dim=1)
            n_stm = k_stm.shape[2]
            bias = torch.zeros((1, 1, 1, n_stm + k_len), device=self.device, dtype=q_rot.dtype)
            eff_beta = float(beta_gate) * self.beta_scale
            if delta_slot is not None and len(delta_slot) == k_len:
                bias[0, 0, 0, n_stm:] = eff_beta + delta_slot.to(device=self.device, dtype=q_rot.dtype)
            else:
                bias[0, 0, 0, n_stm:] = eff_beta
            y = F.scaled_dot_product_attention(q_rot, k_all, v_all, attn_mask=bias, is_causal=False)
        else:
            k_use = k_stm.repeat_interleave(rep, dim=1) if rep > 1 else k_stm
            v_use = v_stm.repeat_interleave(rep, dim=1) if rep > 1 else v_stm
            if T == 1:
                y = F.scaled_dot_product_attention(q_rot, k_use, v_use, is_causal=False)
            else:
                total_k = k_use.shape[2]
                past_len = total_k - T
                mask = torch.zeros((1, 1, T, total_k), device=self.device, dtype=q_rot.dtype)
                future = torch.triu(torch.ones((T, T), device=self.device, dtype=torch.bool), diagonal=1)
                mask[:, :, :, past_len:].masked_fill_(future, float("-inf"))
                y = F.scaled_dot_product_attention(q_rot, k_use, v_use, attn_mask=mask, is_causal=False)

        y = y.transpose(1, 2).contiguous().view(B, T, self.d_model)
        x = residual + attn.o_proj(y)
        x = x + layer.mlp(layer.post_attention_layernorm(x))
        if delta_pockets:
            for pkt, g in delta_pockets:
                if str(layer_idx) in pkt.A:
                    x = x + g * pkt.delta(layer_idx, x)
        return x, (k_stm, v_stm), cap

    @torch.no_grad()
    def _replay_clause_over_episode(
        self,
        clause_toks: list[int],
        ep_kv: dict[int, tuple[torch.Tensor, torch.Tensor]],
        beta_ext: float = 0.0,
        prior_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        base_pos: int = 0,
        delta_pockets: list[tuple[nn.Module, float]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], int]:
        """
        Non-Destructive Virtual-Prefix Clause Replay:
        Mounts cached all-layer Pre-RoPE episode KV at virtual prefix positions `[-m..-1]`,
        preserves prior-sentence STM `prior_kvs` untouched at `[0..base_pos-1]`, and replays
        ONLY `clause_toks` (`C` tokens) at `[base_pos .. base_pos+C-1]` in ONE batched pass.
        """
        C = len(clause_toks)
        sample_k = next(iter(ep_kv.values()))[0]
        m = int(sample_k.shape[2])
        ep_pos = torch.arange(-m, 0, device=self.device, dtype=torch.float32)
        cl_pos = torch.arange(base_pos, base_pos + C, device=self.device, dtype=torch.float32)
        rep = self.n_heads // self.n_kv_heads

        s_prev = int(prior_kvs[0][0].shape[2]) if (prior_kvs is not None and prior_kvs[0] is not None) else 0
        prefix_len = m + s_prev

        mask = torch.zeros((1, 1, C, prefix_len + C), device=self.device, dtype=self.dtype)
        if abs(beta_ext) > 1e-6:
            mask[:, :, :, :m] = float(beta_ext)
        future = torch.triu(torch.ones((C, C), device=self.device, dtype=torch.bool), diagonal=1)
        mask[:, :, :, prefix_len:].masked_fill_(future, float("-inf"))

        x = self.model.model.embed_tokens(torch.tensor([clause_toks], device=self.device, dtype=torch.long))
        out_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for l in range(self.n_layers):
            layer = self.model.model.layers[l]
            attn = layer.self_attn
            res = x
            h = layer.input_layernorm(x)
            q_pre = attn.q_proj(h).view(1, C, self.n_heads, self.head_dim).transpose(1, 2)
            k_pre = attn.k_proj(h).view(1, C, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v_raw = attn.v_proj(h).view(1, C, self.n_kv_heads, self.head_dim).transpose(1, 2)
            q_rot = self._apply_hf_rope(q_pre, cl_pos)
            k_rot = self._apply_hf_rope(k_pre, cl_pos)

            pk = prior_kvs[l] if (prior_kvs is not None and prior_kvs[l] is not None) else None
            if l in ep_kv:
                k_ep_in, v_ep_in = ep_kv[l]
                k_ep_rot = k_ep_in if self.use_post_rope_bug else self._apply_hf_rope(k_ep_in, ep_pos)
                if pk is not None:
                    k_cat = torch.cat([k_ep_rot, pk[0], k_rot], dim=2)
                    v_cat = torch.cat([v_ep_in, pk[1], v_raw], dim=2)
                else:
                    k_cat = torch.cat([k_ep_rot, k_rot], dim=2)
                    v_cat = torch.cat([v_ep_in, v_raw], dim=2)
                k_use = k_cat.repeat_interleave(rep, dim=1) if rep > 1 else k_cat
                v_use = v_cat.repeat_interleave(rep, dim=1) if rep > 1 else v_cat
                y = F.scaled_dot_product_attention(q_rot, k_use, v_use, attn_mask=mask, is_causal=False)
                out_kvs.append((k_cat, v_cat))
            else:
                if pk is not None:
                    k_cat = torch.cat([pk[0], k_rot], dim=2)
                    v_cat = torch.cat([pk[1], v_raw], dim=2)
                else:
                    k_cat, v_cat = k_rot, v_raw
                k_use = k_cat.repeat_interleave(rep, dim=1) if rep > 1 else k_cat
                v_use = v_cat.repeat_interleave(rep, dim=1) if rep > 1 else v_cat
                y = F.scaled_dot_product_attention(q_rot, k_use, v_use, attn_mask=mask[:, :, :, m:], is_causal=False)
                out_kvs.append((k_cat, v_cat))
            y = y.transpose(1, 2).contiguous().view(1, C, self.d_model)
            x = res + attn.o_proj(y)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
            if delta_pockets:
                for pkt, g in delta_pockets:
                    if str(l) in pkt.A:
                        x = x + g * pkt.delta(l, x)
        logits_last = self.model.lm_head(self.model.model.norm(x))[0, -1]
        return logits_last, out_kvs, m

    @torch.no_grad()
    def prefill_tokens(
        self,
        tok_ids: list[int],
        chunk_size: int = 64,
        write_surprise: bool = True,
        tau_write: float = 2.5,
        delta_pockets: list[tuple[nn.Module, float]] | None = None,
    ) -> int:
        """
        Fast chunked prefill for long distractor prose streams (and fast episode ingestion).
        In `vprefix_mode=True`, stores each chunk as a real contiguous INT8/BF16 all-layer
        episode whenever at least one surprise trigger fires (non-strawman filler!).
        """
        if self.vprefix_mode:
            return self._vprefix_prefill_tokens(
                tok_ids, chunk_size=chunk_size, write_surprise=write_surprise,
                tau_write=tau_write, delta_pockets=delta_pockets,
            )

        written = 0
        tap_map = {l: idx for idx, l in enumerate(self.tapped_layers)}
        n_tok = len(tok_ids)
        idx = 0
        while idx < n_tok:
            ch = tok_ids[idx : min(n_tok, idx + chunk_size)]
            T = len(ch)
            pos_start = self.pos
            x = self.model.model.embed_tokens(torch.tensor([ch], device=self.device, dtype=torch.long))
            h_addr = x if self.addr_layer == 0 else None
            for l in range(self.tap0):
                x, nkv, _ = self._run_hf_layer(l, x, pos_start)
                self.past_kvs[l] = nkv
                if l + 1 == self.addr_layer:
                    h_addr = x
            h_tap0 = x
            if h_addr is None:
                h_addr = h_tap0

            b_list: list[np.ndarray] = []
            h_norm = self._norm_addr_vec(h_addr[0])
            for t in range(T):
                self._h_ema = h_norm[t] if self._h_ema is None else (0.76 * self._h_ema + h_norm[t])
                if write_surprise:
                    b_list.append(self.addressor.encode(self._h_ema))

            cap_k: dict[int, torch.Tensor] = {}
            cap_v: dict[int, torch.Tensor] = {}
            xb = h_tap0
            for l in range(self.tap0, self.n_layers):
                if write_surprise and l in tap_map:
                    layer = self.model.model.layers[l]
                    attn = layer.self_attn
                    hn = layer.input_layernorm(xb)
                    kp = attn.k_proj(hn).view(1, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
                    vr = attn.v_proj(hn).view(1, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
                    if self.use_post_rope_bug:
                        pos_t = torch.arange(pos_start, pos_start + T, device=self.device, dtype=torch.float32)
                        kp = self._apply_hf_rope(kp, pos_t)
                    cap_k[l] = kp[0]
                    cap_v[l] = vr[0]
                xb, nkv, _ = self._run_hf_layer(l, xb, pos_start, delta_pockets=delta_pockets)
                self.past_kvs[l] = nkv

            if write_surprise and T >= 2:
                logits = self.model.lm_head(self.model.model.norm(xb))[0]
                tgts = torch.tensor(ch[1:], device=self.device, dtype=torch.long)
                nlls = F.cross_entropy(logits[:-1].float(), tgts, reduction="none").tolist()
                for t, nll in enumerate(nlls):
                    if nll >= tau_write:
                        caps_t = [(cap_k[l][:, t + 1, :], cap_v[l][:, t + 1, :]) for l in self.tapped_layers]
                        self.core.write(b_list[t], self.quantizer.pack(caps_t), tok_id=int(ch[t + 1]))
                        written += 1

            self.pos += T
            idx += T
        self.pending_write = None
        return written

    @torch.no_grad()
    def _vprefix_prefill_tokens(
        self,
        tok_ids: list[int],
        chunk_size: int = 16,
        write_surprise: bool = True,
        tau_write: float = 2.5,
        delta_pockets: list[tuple[nn.Module, float]] | None = None,
    ) -> int:
        # If caller opened an explicit episode via new_episode() and hasn't written tokens to it yet,
        # treat this prefill call as that single contiguous episode!
        explicit_ep = self._cap_ep_id if (self._cap_active and not self._cap_toks and self._cap_ep_id > 0) else 0
        if explicit_ep > 0:
            self._cap_active = False
            self._cap_ep_id = 0
        else:
            self.finalize_episode()

        empty_kv = np.zeros(0, dtype=np.uint8)
        eff_cs = len(tok_ids) if explicit_ep > 0 else min(max(8, int(chunk_size)), 24)
        written = 0
        n_tok = len(tok_ids)
        idx = 0
        while idx < n_tok:
            ch = tok_ids[idx : min(n_tok, idx + eff_cs)]
            T = len(ch)
            ep_id = explicit_ep if (explicit_ep > 0 and idx == 0) else (self.core.next_episode() if write_surprise else 0)
            if write_surprise and explicit_ep > 0 and idx == 0:
                self._h_ema = None
            pos_start = self.pos
            x = self.model.model.embed_tokens(torch.tensor([ch], device=self.device, dtype=torch.long))
            h_addr = x if self.addr_layer == 0 else None
            cap_k: dict[int, torch.Tensor] = {}
            cap_v: dict[int, torch.Tensor] = {}
            for l in range(self.n_layers):
                x, nkv, cap = self._run_hf_layer(
                    l, x, pos_start,
                    capture_pre_rope=(write_surprise and l in self._tap_set),
                    delta_pockets=delta_pockets,
                )
                self.past_kvs[l] = nkv
                if cap is not None:
                    cap_k[l], cap_v[l] = cap
                if l + 1 == self.addr_layer:
                    h_addr = x

            h_norm = self._norm_addr_vec(h_addr[0])
            b_list: list[np.ndarray] = []
            for t in range(T):
                self._h_ema = h_norm[t] if self._h_ema is None else (0.76 * self._h_ema + h_norm[t])
                if write_surprise:
                    b_list.append(self.addressor.encode(self._h_ema))

            ep_w = 0
            if write_surprise and T >= 2:
                logits = self.model.lm_head(self.model.model.norm(x))[0]
                tgts = torch.tensor(ch[1:], device=self.device, dtype=torch.long)
                nlls = F.cross_entropy(logits[:-1].float(), tgts, reduction="none").tolist()
                for t, nll in enumerate(nlls):
                    if nll >= tau_write:
                        self.core.write(b_list[t], empty_kv, tok_id=int(ch[t + 1]))
                        ep_w += 1
                        written += 1
            if ep_w > 0 and ep_id > 0:
                self._store_episode_kv(ep_id, ch, cap_k, cap_v)

            self.pos += T
            idx += T

        # Keep clean addr cache & clause base synced after prefill
        self._addr_past_kvs = list(self.past_kvs[: self.addr_layer])
        self._addr_pos = self.pos
        self._clause_base_kvs = list(self.past_kvs)
        self._clause_base_pos = self.pos
        self._clause_toks = []
        self._replayed_ep = None
        self._mounted_ep_len = 0
        self._caches_diverged = False
        self.pending_write = None
        return written

    @torch.no_grad()
    def _vprefix_step(
        self,
        tok_id: int,
        target_id: int | None = None,
        learn: bool = True,
        adapt_enabled: bool = True,
        entity_hash: int = 0,
        rel_hash: int = 0,
        score_base: bool = False,
        probe_when_closed: bool = False,
        probe_beta: float = 3.0,
        delta_pockets: list[tuple[nn.Module, float]] | None = None,
        allow_write: bool = True,
    ) -> StepOutcome:
        pos_q = self.pos
        addr_pos = self._addr_pos
        t_str = self.tokenizer.decode([int(tok_id)])
        is_sent_end = ("." in t_str or "\n" in t_str or "!" in t_str or "?" in t_str)

        if learn or self._cap_active:
            # --- Online Streaming Learning / Contiguous Episode Capture Path ---
            if learn and self._mounted_ep_len > 0:
                m = self._mounted_ep_len
                self.past_kvs = [
                    (pk[0][:, :, m:, :], pk[1][:, :, m:, :]) if (pk is not None and pk[0].shape[2] > m) else pk
                    for pk in self.past_kvs
                ]
                self._mounted_ep_len = 0
                self._replayed_ep = None
            if not self._cap_active and learn and allow_write:
                # Auto-segment sentence episodes on unstructured streams (zero manual episode tags!)
                self._start_capture_episode(self.core.next_episode())

            emb = self.model.model.embed_tokens(torch.tensor([[int(tok_id)]], device=self.device, dtype=torch.long))
            x = emb
            h_addr = x if self.addr_layer == 0 else None
            new_kvs = []
            for l in range(self.n_layers):
                x, nkv, cap = self._run_hf_layer(
                    l, x, pos_q,
                    capture_pre_rope=(self._cap_active and l in self._tap_set),
                    delta_pockets=delta_pockets,
                )
                new_kvs.append(nkv)
                if cap is not None and self._cap_active:
                    self._cap_k[l].append(cap[0])  # [Hkv, 1, hd]
                    self._cap_v[l].append(cap[1])
                if l + 1 == self.addr_layer:
                    h_addr = x
            if self._cap_active:
                self._cap_toks.append(int(tok_id))
            self._clause_toks.append(int(tok_id))
            logits_base = self.model.lm_head(self.model.model.norm(x))[0, 0]

            h_u = self._norm_addr_vec(h_addr[0, 0])
            self._h_ema = h_u if self._h_ema is None else (0.76 * self._h_ema + h_u)
            b_l = self.addressor.encode(self._h_ema)

            ret_ids = np.zeros(0, dtype=np.uint32)
            beta_gate, top1_pop, n_ret = -12.0, 0, 0
            logits_probe = logits_base
            logits_adapt = logits_base
            fb_flags = 0
            wrote_slot = False

            if adapt_enabled and target_id is not None:
                ret_ids, _, _, _, beta_gate, top1_pop = self.core.query(b_l, top_k=self.top_k)
                n_ret = int(len(ret_ids))
                diag_q = self.core.last_query_diag() if n_ret > 0 else {}
                ret_ep = int(diag_q.get("top1_episode_id", 0))
                run_ad = (n_ret > 0 and beta_gate > -11.5)
                do_probe = (learn and probe_when_closed and n_ret > 0 and beta_gate <= -11.5 and top1_pop >= 12)
                if run_ad or do_probe:
                    ep_kv = self._unpack_episode_kv(ret_ep)
                    if ep_kv is not None and len(self._clause_toks) >= 2:
                        logits_probe, _, _ = self._replay_clause_over_episode(
                            self._clause_toks, ep_kv, beta_ext=self.vprefix_beta,
                        )
                    elif ep_kv is not None:
                        eff_b = self.vprefix_beta if run_ad else probe_beta
                        xa = emb
                        for l in range(self.n_layers):
                            ekv = ep_kv[l] if l in ep_kv else None
                            xa, _, _ = self._run_hf_layer(l, xa, pos_q, ext_kv=ekv, beta_gate=eff_b if ekv is not None else -12.0)
                        logits_probe = self.model.lm_head(self.model.model.norm(xa))[0, 0]
                    if run_ad:
                        logits_adapt = logits_probe

            self.past_kvs = new_kvs
            self._addr_past_kvs = list(new_kvs[: self.addr_layer])
            self.pos += 1
            self._addr_pos = self.pos

            nll_base = nll_adapt = 0.0
            pred_base = int(torch.argmax(logits_base).item())
            pred_adapt = int(torch.argmax(logits_adapt).item())
            if target_id is not None:
                tgt = torch.tensor([int(target_id)], device=self.device, dtype=torch.long)
                nll_base = float(F.cross_entropy(logits_base.unsqueeze(0).float(), tgt).item())
                nll_adapt = float(F.cross_entropy(logits_adapt.unsqueeze(0).float(), tgt).item())
                if learn and adapt_enabled:
                    nll_fb = float(F.cross_entropy(logits_probe.unsqueeze(0).float(), tgt).item())
                    fb_flags = self.core.feedback(
                        b_l, ret_ids, top1_pop, nll_base, nll_fb,
                        entity_hash, rel_hash, target_tok_id=int(target_id),
                    )
                    if allow_write and (fb_flags & AD_FB_SHOULD_WRITE):
                        empty_kv = np.zeros(0, dtype=np.uint8)
                        self.core.write(
                            b_l, empty_kv,
                            entity_hash=entity_hash, rel_hash=rel_hash,
                            force_retract=bool(fb_flags & 0x02),
                            tok_id=int(target_id),
                        )
                        self._cap_written = True
                        wrote_slot = True

            if is_sent_end:
                self.finalize_episode()
                self._clause_toks = []
                self._clause_base_kvs = list(self.past_kvs)
                self._clause_base_pos = self.pos

            eff_out_beta = self.vprefix_beta if (n_ret > 0 and beta_gate > -11.5) else -12.0
            return StepOutcome(nll_base, nll_adapt, n_ret, top1_pop, eff_out_beta, pred_base, pred_adapt, fb_flags, wrote_slot)

        # --- Read-Only Streaming Evaluation & Generation Path (Non-Destructive VPrefix-Replay) ---
        if len(self._clause_toks) >= 48 and self._replayed_ep is None:
            self._clause_base_kvs = list(self.past_kvs)
            self._clause_base_pos = pos_q
            self._clause_toks = []
        self._clause_toks.append(int(tok_id))
        emb = self.model.model.embed_tokens(torch.tensor([[int(tok_id)]], device=self.device, dtype=torch.long))

        # 100% drift-free lower pass (0..addr_layer-1) using untouched _addr_past_kvs
        x_addr = emb
        addr_kvs = []
        for l in range(self.addr_layer):
            x_addr, nkv, _ = self._run_hf_layer(l, x_addr, addr_pos, use_addr_cache=True)
            addr_kvs.append(nkv)
        self._addr_past_kvs = addr_kvs
        self._addr_pos += 1
        h_u = self._norm_addr_vec(x_addr[0, 0])
        self._h_ema = h_u if self._h_ema is None else (0.76 * self._h_ema + h_u)
        b_l = self.addressor.encode(self._h_ema)

        ret_ids = np.zeros(0, dtype=np.uint32)
        beta_gate, top1_pop, n_ret = -12.0, 0, 0
        ret_ep = 0
        ep_kv = None
        gate_open = False
        if adapt_enabled and len(self._clause_toks) >= 3:
            ret_ids, _, _, _, beta_gate, top1_pop = self.core.query(b_l, top_k=self.top_k)
            n_ret = int(len(ret_ids))
            if n_ret > 0 and beta_gate > -11.5:
                diag_q = self.core.last_query_diag()
                ret_ep = int(diag_q.get("top1_episode_id", 0))
                ep_kv = self._unpack_episode_kv(ret_ep)
                gate_open = (ep_kv is not None)

        caches_synced = (not self._caches_diverged) and (pos_q == addr_pos) and (not delta_pockets)
        need_replay = (gate_open and ep_kv is not None and ret_ep != self._replayed_ep)

        logits_base = None
        if need_replay:
            if score_base and target_id is not None:
                xb = x_addr if caches_synced else emb
                for l in range(self.addr_layer if caches_synced else 0, self.n_layers):
                    xb, _, _ = self._run_hf_layer(l, xb, pos_q, delta_pockets=delta_pockets)
                logits_base = self.model.lm_head(self.model.model.norm(xb))[0, 0]

            # 0-FP GateTM Arbitration: yield Stage-2 style deltas during episodic replay so
            # retrieved episodic KV speaks uncontested at lm_head (Stage-2 stays 100% active when closed!)
            logits_adapt, comb_kvs, m_len = self._replay_clause_over_episode(
                self._clause_toks, ep_kv, beta_ext=self.vprefix_beta,
                prior_kvs=self._clause_base_kvs, base_pos=self._clause_base_pos,
                delta_pockets=None,
            )
            self.past_kvs = comb_kvs
            self._mounted_ep_len = m_len
            self._replayed_ep = ret_ep
            self._caches_diverged = True
            self.pos = self._clause_base_pos + len(self._clause_toks)
            active_mem = True
        else:
            active_mem = (self._replayed_ep is not None)
            # Yield Stage-2 pockets while an episodic memory is actively mounted for this clause
            step_pockets = None if active_mem else delta_pockets
            if caches_synced and not step_pockets:
                xb = x_addr
                step_kvs = list(addr_kvs)
                start_l = self.addr_layer
            else:
                xb = emb
                step_kvs = []
                start_l = 0
            for l in range(start_l, self.n_layers):
                xb, nkv, _ = self._run_hf_layer(l, xb, pos_q, delta_pockets=step_pockets)
                step_kvs.append(nkv)
            logits_adapt = self.model.lm_head(self.model.model.norm(xb))[0, 0]
            self.past_kvs = step_kvs
            self.pos += 1
            if not active_mem:
                logits_base = logits_adapt

        if is_sent_end:
            if self._mounted_ep_len > 0:
                m = self._mounted_ep_len
                self.past_kvs = [
                    (pk[0][:, :, m:, :], pk[1][:, :, m:, :]) if (pk is not None and pk[0].shape[2] > m) else pk
                    for pk in self.past_kvs
                ]
                self._mounted_ep_len = 0
            self._clause_base_kvs = list(self.past_kvs)
            self._clause_base_pos = self.pos
            self._clause_toks = []
            self._replayed_ep = None

        nll_base = nll_adapt = 0.0
        pred_adapt = int(torch.argmax(logits_adapt).item())
        pred_base = int(torch.argmax(logits_base).item()) if logits_base is not None else pred_adapt
        if target_id is not None:
            tgt = torch.tensor([int(target_id)], device=self.device, dtype=torch.long)
            nll_adapt = float(F.cross_entropy(logits_adapt.unsqueeze(0).float(), tgt).item())
            if logits_base is not None:
                nll_base = float(F.cross_entropy(logits_base.unsqueeze(0).float(), tgt).item())
            else:
                nll_base = nll_adapt

        eff_beta = self.vprefix_beta if active_mem else -12.0
        return StepOutcome(nll_base, nll_adapt, n_ret, top1_pop, eff_beta, pred_base, pred_adapt, 0, False)

    @torch.no_grad()
    def step(
        self,
        tok_id: int,
        target_id: int | None = None,
        learn: bool = True,
        adapt_enabled: bool = True,
        entity_hash: int = 0,
        rel_hash: int = 0,
        score_base: bool = False,
        probe_when_closed: bool = False,
        probe_beta: float = 3.0,
        delta_pockets: list[tuple[nn.Module, float]] | None = None,
        suppress_sids: set[int] | None = None,
        allow_write: bool = True,
    ) -> StepOutcome:
        if self.vprefix_mode:
            return self._vprefix_step(
                tok_id, target_id=target_id, learn=learn, adapt_enabled=adapt_enabled,
                entity_hash=entity_hash, rel_hash=rel_hash, score_base=score_base,
                probe_when_closed=probe_when_closed, probe_beta=probe_beta,
                delta_pockets=delta_pockets, allow_write=allow_write,
            )

        pos_q = self.pos
        x = self.model.model.embed_tokens(torch.tensor([[int(tok_id)]], device=self.device, dtype=torch.long))
        h_addr = x if self.addr_layer == 0 else None
        lower_kvs = []
        for l in range(self.tap0):
            x, nkv, _ = self._run_hf_layer(l, x, pos_q)
            lower_kvs.append(nkv)
            if l + 1 == self.addr_layer:
                h_addr = x
        h_tap0 = x
        if h_addr is None:
            h_addr = h_tap0
        h_u = self._norm_addr_vec(h_addr[0, 0])
        self._h_ema = h_u if self._h_ema is None else (0.76 * self._h_ema + h_u)
        b_l = self.addressor.encode(self._h_ema)

        need_capture = self.pending_write is not None
        if adapt_enabled:
            ret_ids, _, delta_np, raw_kv, beta_gate, top1_pop = self.core.query(b_l, top_k=self.top_k)
            n_ret = int(len(ret_ids))
            if suppress_sids and n_ret > 0 and int(ret_ids[0]) in suppress_sids:
                beta_gate = -12.0
        else:
            ret_ids = np.zeros(0, dtype=np.uint32)
            delta_np = np.zeros(0, dtype=np.float32)
            raw_kv = np.zeros(0, dtype=np.uint8)
            beta_gate, top1_pop, n_ret = -12.0, 0, 0

        ext_kvs = self.quantizer.unpack_batch(raw_kv, n_ret, device=self.device, dtype=self.dtype) if n_ret > 0 else None
        if ext_kvs is not None and self.calibrator is not None:
            ext_kvs = [self.calibrator(i, ek, ev) for i, (ek, ev) in enumerate(ext_kvs)]
        delta_t = torch.from_numpy(delta_np) if n_ret > 0 else None
        tap_map = {l: idx for idx, l in enumerate(self.tapped_layers)}

        logits_base = None
        upper_base = None
        caps = []
        if learn or score_base or not adapt_enabled or need_capture or beta_gate <= -11.5 or n_ret == 0:
            xb = h_tap0
            upper_base = []
            for l in range(self.tap0, self.n_layers):
                xb, nkv, cap = self._run_hf_layer(
                    l, xb, pos_q, capture_pre_rope=(need_capture and l in tap_map),
                    delta_pockets=delta_pockets,
                )
                upper_base.append(nkv)
                if cap is not None:
                    caps.append(cap)
            logits_base = self.model.lm_head(self.model.model.norm(xb))[0, 0]

        wrote_slot = False
        if self.pending_write is not None and len(caps) == len(self.tapped_layers):
            prev_b, prev_eh, prev_rh, prev_force = self.pending_write
            self.core.write(
                prev_b, self.quantizer.pack(caps),
                entity_hash=prev_eh, rel_hash=prev_rh, force_retract=prev_force,
                tok_id=int(tok_id),
            )
            wrote_slot = True
        self.pending_write = None

        do_probe = (
            learn and probe_when_closed and adapt_enabled and target_id is not None
            and n_ret > 0 and beta_gate <= -11.5 and top1_pop >= 20
        )
        run_adapt = (adapt_enabled and n_ret > 0 and beta_gate > -11.5)
        if run_adapt or do_probe:
            eff_b = beta_gate if run_adapt else probe_beta
            xa = h_tap0
            upper_adapt = []
            adapt_pockets = None if run_adapt else delta_pockets
            for l in range(self.tap0, self.n_layers):
                ekv = ext_kvs[tap_map[l]] if (ext_kvs is not None and l in tap_map) else None
                xa, nkv, _ = self._run_hf_layer(
                    l, xa, pos_q, ext_kv=ekv,
                    beta_gate=eff_b if l in tap_map else -12.0,
                    delta_slot=delta_t if l in tap_map else None,
                    delta_pockets=adapt_pockets,
                )
                upper_adapt.append(nkv)
            logits_probe = self.model.lm_head(self.model.model.norm(xa))[0, 0]
            logits_adapt = logits_probe if run_adapt else logits_base
        else:
            logits_probe = logits_base
            logits_adapt = logits_base
            upper_adapt = upper_base

        self.past_kvs = lower_kvs + (upper_base if upper_base is not None else upper_adapt)
        self.pos += 1

        nll_base = nll_adapt = 0.0
        fb_flags = 0
        pred_base = int(torch.argmax(logits_base).item()) if logits_base is not None else -1
        pred_adapt = int(torch.argmax(logits_adapt).item()) if logits_adapt is not None else pred_base
        if target_id is not None:
            tgt = torch.tensor([int(target_id)], device=self.device, dtype=torch.long)
            if logits_base is not None:
                nll_base = float(F.cross_entropy(logits_base.unsqueeze(0).float(), tgt).item())
            if logits_adapt is not None:
                nll_adapt = float(F.cross_entropy(logits_adapt.unsqueeze(0).float(), tgt).item())
            if learn and adapt_enabled:
                nll_fb = (
                    float(F.cross_entropy(logits_probe.unsqueeze(0).float(), tgt).item())
                    if do_probe and logits_probe is not None
                    else nll_adapt
                )
                fb_flags = self.core.feedback(
                    b_l, ret_ids, top1_pop, nll_base, nll_fb, entity_hash, rel_hash,
                    target_tok_id=int(target_id),
                )
                if allow_write and (fb_flags & AD_FB_SHOULD_WRITE):
                    self.pending_write = (b_l.copy(), entity_hash, rel_hash, bool(fb_flags & 0x02))

        return StepOutcome(nll_base, nll_adapt, n_ret, top1_pop, beta_gate, pred_base, pred_adapt, fb_flags, wrote_slot)

    def format_last_diag(self) -> dict:
        """Returns 0-FP C99 last_query_diag enriched with decoded top-1 retrieved token string."""
        d = self.core.last_query_diag()
        tid = d.get("top1_tok_id", 0)
        d["retrieved_tok"] = self.tokenizer.decode([tid]) if (d["n_cand"] > 0 and tid > 0) else ""
        if self.vprefix_mode:
            d["mounted_ep"] = self._replayed_ep or 0
            d["ep_kv_mib"] = round(self.ep_store_mib(), 2)
        return d

    def save_snapshot(self, path: str | Path) -> bool:
        """Save 0-FP C99 ADT1 snapshot (+ companion .epkv INT8 episode KV archive in vprefix_mode)."""
        self.finalize_episode()
        p = Path(path)
        ok = self.core.save(p)
        if ok and self.vprefix_mode:
            ep_path = p.with_suffix(".epkv")
            payload = {
                "version": 1,
                "quant_int8": self.quant_int8,
                "tapped_layers": self.tapped_layers,
                "episodes": {
                    ep_id: {
                        "tok_ids": ent.tok_ids,
                        "layers_raw": ent.layers_raw,
                        "layers_q8": ent.layers_q8,
                        "nbytes": ent.nbytes,
                    }
                    for ep_id, ent in self.episodes.items()
                },
            }
            torch.save(payload, ep_path)
        return ok

    def load_snapshot(self, path: str | Path) -> bool:
        """Reload 0-FP C99 ADT1 snapshot (+ companion .epkv INT8 episode KV archive in vprefix_mode)."""
        p = Path(path)
        ok = self.core.load(p)
        if ok and self.vprefix_mode:
            ep_path = p.with_suffix(".epkv")
            if not ep_path.exists():
                return False
            payload = torch.load(ep_path, map_location="cpu", weights_only=False)
            self.episodes = {}
            for ep_id, d in payload["episodes"].items():
                self.episodes[int(ep_id)] = EpisodeKVEntry(
                    episode_id=int(ep_id),
                    tok_ids=list(d["tok_ids"]),
                    layers_raw=d["layers_raw"],
                    layers_q8=d["layers_q8"],
                    nbytes=int(d["nbytes"]),
                )
        return ok

    @torch.no_grad()
    def generate(
        self,
        prompt_text: str,
        max_new_tokens: int = 16,
        adapt_enabled: bool = True,
        delta_pockets: list[tuple[nn.Module, float]] | None = None,
        stop_strings: tuple[str, ...] = ("\n", "."),
    ) -> str:
        """Greedy decoding from a fresh STM window, with or without Adaptor-TM / Stage-2 pockets."""
        self.reset_stm()
        self.last_gen_diag: dict | None = None
        ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        if not ids:
            return ""
        for j in range(len(ids) - 1):
            self.step(ids[j], target_id=None, learn=False, adapt_enabled=adapt_enabled, delta_pockets=delta_pockets)
        cur = ids[-1]
        gen_ids: list[int] = []
        used_sids: set[int] = set()
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        for step_i in range(max_new_tokens):
            out = self.step(
                cur, target_id=None, learn=False, adapt_enabled=adapt_enabled,
                delta_pockets=delta_pockets,
                suppress_sids=(used_sids if (adapt_enabled and not self.vprefix_mode) else None),
            )
            if adapt_enabled:
                d = self.format_last_diag()
                if step_i == 0:
                    self.last_gen_diag = d
                if not self.vprefix_mode and out.beta_gate > -11.5 and d["n_cand"] > 0:
                    used_sids.add(int(d["top1_id"]))
            nxt = out.top1_pred_adapt if adapt_enabled else out.top1_pred_base
            if eos_id is not None and nxt == eos_id:
                break
            gen_ids.append(nxt)
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            if any(s in text for s in stop_strings):
                break
            cur = nxt
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True)

    @staticmethod
    def _concat_episode_kvs(
        ep_kvs_list: list[dict[int, tuple[torch.Tensor, torch.Tensor]]],
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor]] | None:
        """Concatenate 1..K unpacked all-layer Pre-RoPE episode KV dicts along sequence dim=2."""
        valid = [kv for kv in ep_kvs_list if kv]
        if not valid:
            return None
        if len(valid) == 1:
            return valid[0]
        layers = sorted(valid[0].keys())
        comb: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for l in layers:
            ks = [kv[l][0] for kv in valid if l in kv]
            vs = [kv[l][1] for kv in valid if l in kv]
            if ks:
                comb[l] = (torch.cat(ks, dim=2), torch.cat(vs, dim=2))
        return comb

    @torch.no_grad()
    def score_continuation_over_episodes(
        self,
        prompt_text: str,
        target_text: str,
        ep_kvs_list: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] | None = None,
        beta_ext: float = 0.0,
    ) -> dict[str, Any]:
        """
        Evaluate exact NLL and Top-1 on the first answer token(s) of `target_text` given
        `prompt_text` mounted over 0..K pre-computed INT8 episode KVs (zero text re-prefill!).
        """
        import time as _time

        p_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        full_ids = self.tokenizer.encode(prompt_text + target_text, add_special_tokens=False)
        if len(full_ids) > len(p_ids) and full_ids[: len(p_ids)] == p_ids:
            t_ids = full_ids[len(p_ids) :]
        else:
            t_ids = self.tokenizer.encode(target_text, add_special_tokens=False)
        if not p_ids or not t_ids:
            return {"hit1": 0, "nll_first": 20.0, "nll_mean": 20.0, "ttft_ms": 0.0, "pred_tok": ""}

        t0 = _time.perf_counter()
        comb_ep = self._concat_episode_kvs(ep_kvs_list or [])
        if comb_ep is not None:
            logits0, past_kvs, m_len = self._replay_clause_over_episode(
                p_ids, comb_ep, beta_ext=beta_ext, prior_kvs=None, base_pos=0,
            )
        else:
            # Pure frozen base forward pass over prompt_ids only
            self.reset_stm()
            T = len(p_ids)
            x = self.model.model.embed_tokens(torch.tensor([p_ids], device=self.device, dtype=torch.long))
            past_kvs = []
            for l in range(self.n_layers):
                x, nkv, _ = self._run_hf_layer(l, x, 0, trim_stm=False)
                past_kvs.append(nkv)
            logits0 = self.model.lm_head(self.model.model.norm(x))[0, -1]
            m_len = 0
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elif self.device.type == "mps":
            torch.mps.synchronize()
        ttft_ms = (_time.perf_counter() - t0) * 1000.0

        tgt0 = torch.tensor([int(t_ids[0])], device=self.device, dtype=torch.long)
        nll0 = float(F.cross_entropy(logits0.unsqueeze(0).float(), tgt0).item())
        pred0 = int(torch.argmax(logits0).item())
        nlls = [nll0]

        # Score any remaining subword tokens of the answer cleanly over the mounted cache
        if len(t_ids) > 1:
            self.past_kvs = past_kvs
            self._mounted_ep_len = m_len
            cur_pos = len(p_ids)
            for k in range(len(t_ids) - 1):
                emb = self.model.model.embed_tokens(torch.tensor([[int(t_ids[k])]], device=self.device, dtype=torch.long))
                xk = emb
                new_kvs = []
                for l in range(self.n_layers):
                    xk, nkv, _ = self._run_hf_layer(l, xk, cur_pos, trim_stm=False)
                    new_kvs.append(nkv)
                self.past_kvs = new_kvs
                cur_pos += 1
                lk = self.model.lm_head(self.model.model.norm(xk))[0, 0]
                tk = torch.tensor([int(t_ids[k + 1])], device=self.device, dtype=torch.long)
                nlls.append(float(F.cross_entropy(lk.unsqueeze(0).float(), tk).item()))

        return {
            "hit1": int(pred0 == int(t_ids[0])),
            "nll_first": nll0,
            "nll_mean": float(np.mean(nlls)),
            "ttft_ms": ttft_ms,
            "pred_tok": self.tokenizer.decode([pred0]),
            "mounted_kv_toks": m_len,
            "prompt_toks": len(p_ids),
        }

    @torch.no_grad()
    def generate_over_episodes(
        self,
        prompt_text: str,
        ep_kvs_list: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] | None = None,
        max_new_tokens: int = 24,
        beta_ext: float = 0.0,
        stop_strings: tuple[str, ...] = ("\n",),
    ) -> tuple[str, float]:
        """
        Fast batched Multi-Episode VPrefix-Replay generation (0 raw-text chunk re-prefill!).
        Returns (generated_text, ttft_ms).
        """
        import time as _time

        p_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        if not p_ids:
            return "", 0.0

        t0 = _time.perf_counter()
        comb_ep = self._concat_episode_kvs(ep_kvs_list or [])
        if comb_ep is not None:
            logits, past_kvs, m_len = self._replay_clause_over_episode(
                p_ids, comb_ep, beta_ext=beta_ext, prior_kvs=None, base_pos=0,
            )
        else:
            self.reset_stm()
            x = self.model.model.embed_tokens(torch.tensor([p_ids], device=self.device, dtype=torch.long))
            past_kvs = []
            for l in range(self.n_layers):
                x, nkv, _ = self._run_hf_layer(l, x, 0, trim_stm=False)
                past_kvs.append(nkv)
            logits = self.model.lm_head(self.model.model.norm(x))[0, -1]
            m_len = 0
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elif self.device.type == "mps":
            torch.mps.synchronize()
        ttft_ms = (_time.perf_counter() - t0) * 1000.0

        self.past_kvs = past_kvs
        self._mounted_ep_len = m_len
        cur_pos = len(p_ids)
        eos_raw = getattr(self.tokenizer, "eos_token_id", None)
        eos_ids: set[int] = set()
        if isinstance(eos_raw, int):
            eos_ids.add(eos_raw)
        elif isinstance(eos_raw, (list, tuple, set)):
            eos_ids.update(int(x) for x in eos_raw)
        for sp_tok in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
            tid = self.tokenizer.convert_tokens_to_ids(sp_tok)
            if isinstance(tid, int) and tid >= 0:
                eos_ids.add(tid)
        gen_ids: list[int] = []
        nxt = int(torch.argmax(logits).item())
        for _ in range(max_new_tokens):
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            txt = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            if any(s in txt for s in stop_strings):
                break
            emb = self.model.model.embed_tokens(torch.tensor([[nxt]], device=self.device, dtype=torch.long))
            xk = emb
            new_kvs = []
            for l in range(self.n_layers):
                xk, nkv, _ = self._run_hf_layer(l, xk, cur_pos, trim_stm=False)
                new_kvs.append(nkv)
            self.past_kvs = new_kvs
            cur_pos += 1
            nxt = int(torch.argmax(self.model.lm_head(self.model.model.norm(xk))[0, 0]).item())
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True), ttft_ms

