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
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from adaptor_bridge import (
    AD_FB_SHOULD_WRITE,
    AdaptorCoreBridge,
    DriftFreeAddressor,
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


class HFAdaptorSession:
    """
    Frozen HuggingFace Qwen2 / Llama CausalLM wrapper (e.g. Qwen2.5-0.5B / 1.5B / 7B on CPU/MPS/CUDA).
    Captures exact Pre-RoPE K via self_attn.k_proj, rotates retrieved Top-k K_pre_rope on the fly
    to anchor offset -W_stm using the model's exact rope_theta, and injects [K_stm ; RoPE(K_adapt)]
    with additive attention bias [0 ; beta_gate + delta_slot].

    Also supports:
      - Automatic 1-pass cumulative-mass induction-head detection (`tapped_layers=None`).
      - Drift-free anisotropy removal (deterministic backbone reference centering `mu_ref` +
        +-3*RMS outlier clamping) and relative NLL surprise calibration (`recommended_tau_write`).
      - Lower-layer drift-free addressing (`addr_layer <= tap0`, strictly untouched by Stage 1 & 2).
      - StreamingLLM attention-sink preservation (sink_tokens=4) for stable W_stm sliding on Qwen2.
      - Fast chunked prefill (`prefill_tokens`) with surprise-gated Pre-RoPE KV writing.
      - Post-RoPE bug ablation (`use_post_rope_bug=True`).
      - Optional Stage-2 consolidated `DeltaPocket` composition (`delta_pockets`).
      - Greedy text generation (`generate`) with or without Adaptor-TM.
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

        self.device = dev
        self.dtype = dt
        self.w_stm = int(w_stm)
        self.top_k = int(top_k)
        self.sink_tokens = max(0, int(sink_tokens))
        self.beta_scale = float(beta_scale)
        self.use_post_rope_bug = bool(use_post_rope_bug)
        self.center_addr = bool(center_addr)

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
        if tapped_layers is not None:
            self.tapped_layers = sorted(list(set(int(l) for l in tapped_layers)))
        else:
            n_arg = None if (n_auto_taps is None or int(n_auto_taps) <= 0) else int(n_auto_taps)
            self.tapped_layers, _ = detect_induction_layers(
                self.model, self.tokenizer, n_tap_layers=n_arg, mass_threshold=mass_threshold
            )
        self.tap0 = self.tapped_layers[0]
        # Address from an untouched lower layer (default 2, strictly <= tap0 -> crisp lexical+local syntax!)
        self.addr_layer = min(self.tap0, 2 if addr_layer is None else max(0, int(addr_layer)))
        self.rope_theta = _hf_rope_theta(cfg)
        self.inv_freq = build_inv_freq(self.head_dim, theta=self.rope_theta, device=self.device)

        self.addressor = DriftFreeAddressor(self.d_model, device=self.device)
        self.quantizer = KVQuantizer(len(self.tapped_layers), self.n_kv_heads, self.head_dim)
        self.core = AdaptorCoreBridge(self.quantizer.slot_bytes, top_k=top_k)
        self.calibrator: ExtKVCalibrator | None = None
        self._addr_mu: torch.Tensor | None = None
        self.calib_mean_nll: float = 4.4
        self.calib_std_nll: float = 3.0
        self.calib_bg_mean: float = 10.0
        self.calib_bg_p95: int = 15
        self.calib_bg_max: int = 20
        self.recommended_tau_write: float = 2.2
        self.recommended_tau_filler: float = 2.75
        self.recommended_gate_open_pop: int = 25
        self.recommended_gate_peak_floor: int = 12
        self._calibrate_backbone_stats()
        self.reset_stm()

    @torch.no_grad()
    def _calibrate_backbone_stats(self) -> None:
        """
        Single deterministic reference pass over neutral generic prose (cached on `self.model`)
        producing:
          1. `mu_ref`: fixed Layer-`addr_layer` mean vector to eliminate Qwen2.5 anisotropy/outlier
             channels (25x channel spikes) with ZERO cross-session drift across snapshot reloads.
          2. `recommended_tau_write` / `recommended_tau_filler`: relative WriteTM surprise cutoffs
             scaled to the frozen backbone's own baseline NLL (prevents smarter 7B+ backbones from
             under-writing fact tokens).
          3. `recommended_gate_open_pop` / `recommended_gate_peak_floor`: auto-calibrated GateTM
             clean-prose POPCNT & peak-SNR floors measured from non-adjacent (|i-j| >= 12) rolling
             EMA keys on `_DEFAULT_CALIB_PROSE` (strictly disjoint from all eval benchmarks).
        """
        cache = getattr(self.model, "_adaptor_calib_cache", None)
        if cache is None:
            cache = {}
            setattr(self.model, "_adaptor_calib_cache", cache)
        key = (self.addr_layer, self.center_addr)
        if key not in cache:
            ids = self.tokenizer.encode(_DEFAULT_CALIB_PROSE, add_special_tokens=False)
            inp = torch.tensor([ids], device=self.device, dtype=torch.long)
            out = self.model(inp, output_hidden_states=True, use_cache=False)
            h_all = out.hidden_states[self.addr_layer][0].float()  # [T, d_model]
            mu_cpu = (h_all[1:] if h_all.shape[0] > 2 else h_all).mean(dim=0).detach().cpu()
            logits = out.logits[0, :-1].float()
            tgts = inp[0, 1:]
            nlls = F.cross_entropy(logits, tgts, reduction="none")
            sl = nlls[4:] if nlls.numel() > 8 else nlls
            mean_nll = float(sl.mean().item())
            std_nll = float(sl.std().item()) if sl.numel() > 1 else 2.5

            # Measure non-adjacent (|i-j| >= 12) clean-prose background POPCNT distribution
            self._addr_mu = mu_cpu.to(device=self.device, dtype=torch.float32) if self.center_addr else None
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

            del out, h_all, hn, logits, nlls
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            cache[key] = (mu_cpu, mean_nll, std_nll, bg_mean, bg_p95, bg_max)
        mu_cpu, mean_nll, std_nll, bg_mean, bg_p95, bg_max = cache[key]
        self._addr_mu = mu_cpu.to(device=self.device, dtype=torch.float32) if self.center_addr else None
        self.calib_mean_nll = round(mean_nll, 4)
        self.calib_std_nll = round(std_nll, 4)
        self.calib_bg_mean = round(bg_mean, 2)
        self.calib_bg_p95 = int(bg_p95)
        self.calib_bg_max = int(bg_max)
        self.recommended_tau_write = round(max(1.40, min(2.30, 0.50 * mean_nll)), 2)
        self.recommended_tau_filler = round(self.recommended_tau_write * 1.25, 2)
        self.recommended_gate_open_pop = max(22, min(38, int(bg_p95) + 10))
        self.recommended_gate_peak_floor = max(10, min(14, self.recommended_gate_open_pop - int(round(bg_mean)) - 3))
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

    def reset_stm(self) -> None:
        self.pos = 0
        self.past_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * self.n_layers
        self.pending_write: tuple[np.ndarray, int, int, bool] | None = None
        self._h_ema: torch.Tensor | None = None

    def new_episode(self, reset_ema: bool = True, reset_stm: bool = False) -> int:
        """
        Mark a hard episode/turn boundary: drops any dangling pending_write from the
        previous episode, optionally resets EMA/STM so the next episode starts clean,
        and advances the 0-FP C99 episode_id used for Top-k retrieval isolation.
        """
        self.pending_write = None
        if reset_stm:
            self.reset_stm()
        elif reset_ema:
            self._h_ema = None
        return self.core.next_episode()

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
        if self.w_stm > 0 and k_stm.shape[2] > self.w_stm:
            s = min(self.sink_tokens, self.w_stm // 4)
            if s > 0:
                keep = self.w_stm - s
                k_stm = torch.cat([k_stm[:, :, :s, :], k_stm[:, :, -keep:, :]], dim=2)
                v_stm = torch.cat([v_stm[:, :, :s, :], v_stm[:, :, -keep:, :]], dim=2)
            else:
                k_stm = k_stm[:, :, -self.w_stm:, :]
                v_stm = v_stm[:, :, -self.w_stm:, :]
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
            k_cap = k_rot[0, :, 0, :] if self.use_post_rope_bug else k_pre[0, :, 0, :]
            cap = (k_cap, v_raw[0, :, 0, :])
        else:
            cap = None

        pkv = self.past_kvs[layer_idx]
        if pkv is not None:
            k_stm = torch.cat([pkv[0], k_rot], dim=2)
            v_stm = torch.cat([pkv[1], v_raw], dim=2)
            k_stm, v_stm = self._trim_stm(k_stm, v_stm)
        else:
            k_stm, v_stm = self._trim_stm(k_rot, v_raw)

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
                # Exact causal mask over [past_len + T]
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
    def prefill_tokens(
        self,
        tok_ids: list[int],
        chunk_size: int = 64,
        write_surprise: bool = True,
        tau_write: float = 2.5,
        delta_pockets: list[tuple[nn.Module, float]] | None = None,
    ) -> int:
        """
        Fast chunked prefill for long distractor prose streams on CPU/GPU/MPS.
        Maintains exact sliding W_stm KV cache, exact rolling 0.76 EMA addressing,
        and writes surprise-gated Pre-RoPE KV slots into the 0-FP C99 arena.
        Returns number of slots written.
        """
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
            h_tap0 = x  # [1, T, d]
            if h_addr is None:
                h_addr = h_tap0

            # Update rolling 0.76 EMA across every token in the chunk
            b_list: list[np.ndarray] = []
            h_norm = self._norm_addr_vec(h_addr[0])
            for t in range(T):
                self._h_ema = h_norm[t] if self._h_ema is None else (0.76 * self._h_ema + h_norm[t])
                if write_surprise:
                    b_list.append(self.addressor.encode(self._h_ema))

            # Capture Pre-RoPE K/V for tapped layers across the chunk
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
                    cap_k[l] = kp[0]  # [Hkv, T, hd]
                    cap_v[l] = vr[0]  # [Hkv, T, hd]
                xb, nkv, _ = self._run_hf_layer(l, xb, pos_start, delta_pockets=delta_pockets)
                self.past_kvs[l] = nkv

            if write_surprise and T >= 2:
                logits = self.model.lm_head(self.model.model.norm(xb))[0]  # [T, V]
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
    ) -> StepOutcome:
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
                # Top-1 retrieved slot was already emitted earlier in this generation -> avoid KV echo loop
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

        # Counterfactual probe when GateTM is closed during online learning
        do_probe = (
            learn and probe_when_closed and adapt_enabled and target_id is not None
            and n_ret > 0 and beta_gate <= -11.5 and top1_pop >= 20
        )
        run_adapt = (adapt_enabled and n_ret > 0 and beta_gate > -11.5)
        if run_adapt or do_probe:
            eff_b = beta_gate if run_adapt else probe_beta
            xa = h_tap0
            upper_adapt = []
            # 0-FP GateTM Arbitration: when Stage-1 fires OPEN on an exact episodic match,
            # yield procedural Stage-2 style deltas on that token so episodic KV retrieval
            # speaks uncontested at lm_head (Stage-2 stays 100% active whenever GateTM is closed).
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
                if fb_flags & AD_FB_SHOULD_WRITE:
                    self.pending_write = (b_l.copy(), entity_hash, rel_hash, bool(fb_flags & 0x02))

        return StepOutcome(nll_base, nll_adapt, n_ret, top1_pop, beta_gate, pred_base, pred_adapt, fb_flags, wrote_slot)

    def format_last_diag(self) -> dict:
        """Returns 0-FP C99 last_query_diag enriched with decoded top-1 retrieved token string."""
        d = self.core.last_query_diag()
        tid = d.get("top1_tok_id", 0)
        d["retrieved_tok"] = self.tokenizer.decode([tid]) if (d["n_cand"] > 0 and tid > 0) else ""
        return d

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
                delta_pockets=delta_pockets, suppress_sids=used_sids if adapt_enabled else None,
            )
            if adapt_enabled:
                d = self.format_last_diag()
                if step_i == 0:
                    self.last_gen_diag = d
                if out.beta_gate > -11.5 and d["n_cand"] > 0:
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
