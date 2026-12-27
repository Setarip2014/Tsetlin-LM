#!/usr/bin/env python3
"""
step1_ceiling_probe.py — Fast Step-1 Diagnostic Ceiling Test for Adaptor-TM (All-Layer Contiguous
                         Episode-Span KV Injection + Anchor Sweep + INT8 Audit + Q-K3 Reversals).

Isolates cleanly why frozen Qwen2.5-7B gets 12/12 (100.0%, NLL 0.158) in-span while partial-layer
Swiss-cheese zero-shot KV injection stalled at 8/12 (66.7%, NLL 1.852):
  1. Partial-layer blindness (10/28 vs all 28/28 layers)
  2. Swiss-cheese WriteTM gaps + flat same-position RoPE vs contiguous episode-span KV + contiguous RoPE
  3. Anchor distance sweep (-16, -32, -64, -256, and fixed virtual prefix [-m..-1]) + beta sweep (0.0..+3.0)
  4. Query-step-only injection vs Clause-pinned injection (all tokens of the active query clause see the
     retrieved episode span across all 28 layers once GateTM opens, matching in-span lower-layer physics!)
  5. Unquantized BF16/FP32 vs symmetric INT8 all-layer KV quantization (50% RAM footprint)
  6. Full Q-K1 (12 buried facts + 4096t filler + clean prose dBPB) & Q-K3 (8 April->Dec reversals, Pure Neural VetoTM)

100% Frozen Backbone Guarantee:
  Verifies exact SHA-256 weight checksum before and after the entire probe.

Usage (RTX 5070 Ti, ~60-90s per model):
  python3 step1_ceiling_probe.py --model Qwen/Qwen2.5-7B   --dtype bfloat16 --gap 4096 --out results/step1_ceiling_7b.json
  python3 step1_ceiling_probe.py --model Qwen/Qwen2.5-1.5B --dtype bfloat16 --gap 4096 --out results/step1_ceiling_15b.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from adaptor_bridge import AD_FB_SHOULD_WRITE, AD_FB_VETO_FIRED, AdaptorCoreBridge, DriftFreeAddressor
from backbone_hooks import _DEFAULT_CALIB_PROSE, _hf_rope_theta, build_inv_freq, detect_induction_layers, weight_checksum
from qwen25_acid_test import (
    CLEAN_PROSE_EVAL,
    QK1_FACTS,
    QK3_APRIL_TO_DEC,
    QK3_DOM_B_FACTS,
    QK3_DOM_C_FACTS,
    _cleanup_device,
    _resolve_device_dtype,
    build_filler_tokens,
    encode_fact_parts,
)


# ---------- Per-Episode Contiguous All-Layer Pre-RoPE KV Store (BF16 or INT8) ----------

@dataclass
class EpisodeKVEntry:
    ep_id: int
    tok_ids: list[int]
    # Either raw bf16/fp32 tensors on CPU [(k[Hkv, m, hd], v[Hkv, m, hd])] or INT8 quantized tuples
    layers_raw: list[tuple[torch.Tensor, torch.Tensor]] | None
    layers_q8: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] | None  # (kq, ks, vq, vs)
    nbytes: int


def quantize_kv_span_int8(
    k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric per-(head, token) INT8 quantization of [Hkv, m, hd] Pre-RoPE K and V."""
    kf = k.detach().float()
    vf = v.detach().float()
    ks = (kf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-6)
    vs = (vf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-6)
    kq = torch.clamp(torch.round(kf / ks), -127, 127).to(torch.int8).cpu()
    vq = torch.clamp(torch.round(vf / vs), -127, 127).to(torch.int8).cpu()
    return kq, ks.to(torch.float16).cpu(), vq, vs.to(torch.float16).cpu()


def dequantize_kv_span_int8(
    entry: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    kq, ks, vq, vs = entry
    k = (kq.to(device=device, dtype=torch.float32) * ks.to(device=device, dtype=torch.float32)).to(dtype)
    v = (vq.to(device=device, dtype=torch.float32) * vs.to(device=device, dtype=torch.float32)).to(dtype)
    return k, v


# ---------- Contiguous Episode-Span All-Layer Frozen HF Session ----------

class ContiguousEpisodeAdaptor:
    """
    Hybrid 0-FP C99 Index + Contiguous Episode-Span All-Layer Pre-RoPE KV Engine:
      - Cold index (`adaptor_core.c`, 0-FP): stores ONLY 128 B binary addresses + episode_id + tok_id
        (kv_bytes=0 in C99 -> scales to 5M+ slots in ~1.4 GB RAM regardless of model depth!).
      - Hot episode KV store: holds contiguous Pre-RoPE (K, V) spans across `inject_layers`
        (either subset or ALL L layers 0..L-1), in BF16 or symmetric INT8 (50% RAM).
      - Retrieval injects the FULL contiguous episode span at contiguous relative RoPE positions
        (no Swiss-cheese gaps, no same-position RoPE collapse, zero per-slot delta suppression!).
    """

    def __init__(
        self,
        model,
        tokenizer,
        w_stm: int = 256,
        inject_layers: list[int] | None = None,
        addr_layer: int = 2,
        sink_tokens: int = 4,
        quant_int8: bool = False,
        anchor_mode: str = "rel",     # "rel" (pos_q - anchor - m + 1 .. pos_q - anchor) | "prefix" (-m .. -1) | "flat" (bug ablation)
        anchor_dist: int = 32,
        beta_override: float | None = None,  # None = use GateTM Q4 beta; float = fixed beta when GateTM is OPEN
        clause_pin: bool = False,     # True = once GateTM opens during a query clause, keep span pinned across subsequent tokens
        replay_clause: bool = False,  # True = on GateTM open, replay current short clause [0..t] over cached [RoPE(ep_kv,-m..-1); clause]
        min_pop: int = 12,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.w_stm = int(w_stm)
        self.sink_tokens = max(0, int(sink_tokens))
        self.quant_int8 = bool(quant_int8)
        self.anchor_mode = anchor_mode
        self.anchor_dist = int(anchor_dist)
        self.beta_override = beta_override
        self.clause_pin = bool(clause_pin)
        self.replay_clause = bool(replay_clause)

        cfg = model.config
        self.n_layers = int(cfg.num_hidden_layers)
        self.d_model = int(cfg.hidden_size)
        self.n_heads = int(cfg.num_attention_heads)
        self.n_kv_heads = int(getattr(cfg, "num_key_value_heads", self.n_heads))
        self.head_dim = int(getattr(cfg, "head_dim", self.d_model // self.n_heads))
        self.inject_layers = sorted(list(range(self.n_layers))) if inject_layers is None else sorted(list(set(inject_layers)))
        self.inject_set = set(self.inject_layers)
        self.addr_layer = min(self.n_layers - 1, max(0, int(addr_layer)))
        self.rope_theta = _hf_rope_theta(cfg)
        self.inv_freq = build_inv_freq(self.head_dim, theta=self.rope_theta, device=self.device)

        self.addressor = DriftFreeAddressor(self.d_model, device=self.device)
        # kv_bytes=0 inside 0-FP C99 arena: C99 holds pure 128B keys + episode_id + tok_id + Tsetlin controllers!
        self.core = AdaptorCoreBridge(kv_bytes_per_slot=0, initial_cap=4096, top_k=12)
        self.episodes: dict[int, EpisodeKVEntry] = {}
        self.ep_slot_ids: dict[int, list[int]] = {}
        self._pinned_ep: int | None = None
        self._pinned_beta: float = -12.0
        self._pin_ttl: int = 0
        self._clause_toks: list[int] = []
        self._replayed_ep: int | None = None
        self._replayed_pop: int = 0
        self._addr_pos: int = 0
        self._addr_past_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * self.addr_layer
        self._caches_diverged: bool = False

        self._calibrate()
        self.core.set_episode_isolation(True)
        self.core.configure(
            learn_gate=1, learn_route=1, veto_enabled=1,
            static_beta=3.0, min_pop=min_pop, tau_write=self.tau_write,
            conflict_pop=48, conflict_harm=0.5, session_id=1,
        )
        self.reset_stm()

    @torch.no_grad()
    def _calibrate(self) -> None:
        cache = getattr(self.model, "_step1_calib_cache", None)
        if cache is None:
            cache = {}
            setattr(self.model, "_step1_calib_cache", cache)
        key = (self.addr_layer,)
        if key not in cache:
            ids = self.tokenizer.encode(_DEFAULT_CALIB_PROSE, add_special_tokens=False)
            inp = torch.tensor([ids], device=self.device, dtype=torch.long)
            out = self.model(inp, output_hidden_states=True, use_cache=False)
            h_all = out.hidden_states[self.addr_layer][0].float()
            mu_cpu = (h_all[1:] if h_all.shape[0] > 2 else h_all).mean(dim=0).detach().cpu()
            logits = out.logits[0, :-1].float()
            nlls = F.cross_entropy(logits, inp[0, 1:], reduction="none")
            sl = nlls[4:] if nlls.numel() > 8 else nlls
            mean_nll = float(sl.mean().item())

            self._addr_mu = mu_cpu.to(device=self.device, dtype=torch.float32)
            hn = self._norm_addr(h_all)
            ema = None
            keys_b: list[np.ndarray] = []
            for t in range(int(hn.shape[0])):
                ema = hn[t] if ema is None else (0.76 * ema + hn[t])
                if t >= 4:
                    keys_b.append(self.addressor.encode(ema))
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
            del out, h_all, hn, logits, nlls
            _cleanup_device(self.device)
            cache[key] = (mu_cpu, mean_nll, bg_mean, bg_p95)
        mu_cpu, mean_nll, bg_mean, bg_p95 = cache[key]
        self._addr_mu = mu_cpu.to(device=self.device, dtype=torch.float32)
        self.calib_mean_nll = round(mean_nll, 4)
        self.tau_write = round(max(1.40, min(2.30, 0.50 * mean_nll)), 2)
        self.tau_filler = round(self.tau_write * 1.25, 2)
        self.gate_open_pop = max(22, min(38, int(bg_p95) + 10))
        self.gate_peak_floor = max(12, min(14, self.gate_open_pop - int(round(bg_mean)) - 3))
        self.core.set_gate_floors(self.gate_open_pop, self.gate_peak_floor)

    def _norm_addr(self, h: torch.Tensor) -> torch.Tensor:
        hf = h.float() - self._addr_mu
        rms = torch.sqrt(torch.mean(hf * hf, dim=-1, keepdim=True) + 1e-8)
        hf = torch.clamp(hf, -3.0 * rms, 3.0 * rms)
        return F.normalize(hf, dim=-1)

    def reset_stm(self) -> None:
        self.pos = 0
        self.past_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * self.n_layers
        self._h_ema: torch.Tensor | None = None
        self._pinned_ep = None
        self._pinned_beta = -12.0
        self._pin_ttl = 0
        self._clause_toks = []
        self._replayed_ep = None
        self._replayed_pop = 0
        self._mounted_ep_len = 0
        self._clause_base_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * self.n_layers
        self._clause_base_pos: int = 0
        self._addr_pos = 0
        self._addr_past_kvs = [None] * self.addr_layer
        self._caches_diverged = False

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def _apply_rope(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        freqs = torch.outer(positions.float(), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().unsqueeze(0).unsqueeze(0).to(x.dtype)
        sin = emb.sin().unsqueeze(0).unsqueeze(0).to(x.dtype)
        return (x * cos) + (self._rotate_half(x) * sin)

    def _trim_stm(self, k_stm: torch.Tensor, v_stm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        limit = self.w_stm + getattr(self, "_mounted_ep_len", 0)
        if self.w_stm > 0 and k_stm.shape[2] > limit:
            s = min(self.sink_tokens, self.w_stm // 4) + getattr(self, "_mounted_ep_len", 0)
            if s > 0 and s < limit:
                keep = limit - s
                k_stm = torch.cat([k_stm[:, :, :s, :], k_stm[:, :, -keep:, :]], dim=2)
                v_stm = torch.cat([v_stm[:, :, :s, :], v_stm[:, :, -keep:, :]], dim=2)
            else:
                k_stm = k_stm[:, :, -limit :, :]
                v_stm = v_stm[:, :, -limit :, :]
        return k_stm, v_stm

    def _unpack_episode_kv(self, ep_id: int) -> dict[int, tuple[torch.Tensor, torch.Tensor]] | None:
        ent = self.episodes.get(ep_id)
        if ent is None:
            return None
        out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        if ent.layers_q8 is not None:
            for l, q_tup in zip(self.inject_layers, ent.layers_q8):
                k, v = dequantize_kv_span_int8(q_tup, self.device, self.dtype)
                out[l] = (k.unsqueeze(0), v.unsqueeze(0))
        elif ent.layers_raw is not None:
            for l, (k, v) in zip(self.inject_layers, ent.layers_raw):
                out[l] = (k.unsqueeze(0).to(self.device, self.dtype), v.unsqueeze(0).to(self.device, self.dtype))
        return out

    def _store_episode_kv(self, ep_id: int, tok_ids: list[int], cap_k: dict[int, torch.Tensor], cap_v: dict[int, torch.Tensor]) -> None:
        nbytes = 0
        if self.quant_int8:
            q_list = []
            for l in self.inject_layers:
                qt = quantize_kv_span_int8(cap_k[l], cap_v[l])
                q_list.append(qt)
                nbytes += sum(t.numel() * t.element_size() for t in qt)
            self.episodes[ep_id] = EpisodeKVEntry(ep_id, list(tok_ids), None, q_list, nbytes)
        else:
            r_list = []
            for l in self.inject_layers:
                kc = cap_k[l].detach().cpu().clone()
                vc = cap_v[l].detach().cpu().clone()
                r_list.append((kc, vc))
                nbytes += kc.numel() * kc.element_size() + vc.numel() * vc.element_size()
            self.episodes[ep_id] = EpisodeKVEntry(ep_id, list(tok_ids), r_list, None, nbytes)

    @torch.no_grad()
    def _run_layer(
        self,
        layer_idx: int,
        x: torch.Tensor,
        pos_q: int,
        ext_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        beta_gate: float = -12.0,
        use_addr_cache: bool = False,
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
        q_rot = self._apply_rope(q_pre, pos_t)
        k_rot = self._apply_rope(k_pre, pos_t)
        cap = (k_pre[0], v_raw[0]) if layer_idx in self.inject_set else None

        pkv = self._addr_past_kvs[layer_idx] if use_addr_cache else self.past_kvs[layer_idx]
        if pkv is not None:
            k_stm = torch.cat([pkv[0], k_rot], dim=2)
            v_stm = torch.cat([pkv[1], v_raw], dim=2)
            k_stm, v_stm = self._trim_stm(k_stm, v_stm)
        else:
            k_stm, v_stm = self._trim_stm(k_rot, v_raw)

        rep = self.n_heads // self.n_kv_heads
        if ext_kv is not None and ext_kv[0].shape[2] > 0 and beta_gate > -11.5 and T == 1:
            k_ext_in, v_ext_in = ext_kv
            m = k_ext_in.shape[2]
            if self.anchor_mode == "flat":
                ep_pos = torch.full((m,), float(pos_q - self.anchor_dist), device=self.device, dtype=torch.float32)
            elif self.anchor_mode == "prefix":
                ep_pos = torch.arange(-m, 0, device=self.device, dtype=torch.float32)
            else:  # "rel": contiguous span ending at pos_q - anchor_dist!
                ep_pos = torch.arange(pos_q - self.anchor_dist - m + 1, pos_q - self.anchor_dist + 1, device=self.device, dtype=torch.float32)
            k_ext_rot = self._apply_rope(k_ext_in, ep_pos)
            k_all = torch.cat([k_stm, k_ext_rot], dim=2)
            v_all = torch.cat([v_stm, v_ext_in], dim=2)
            if rep > 1:
                k_all = k_all.repeat_interleave(rep, dim=1)
                v_all = v_all.repeat_interleave(rep, dim=1)
            n_stm = k_stm.shape[2]
            bias = torch.zeros((1, 1, 1, n_stm + m), device=self.device, dtype=q_rot.dtype)
            bias[0, 0, 0, n_stm:] = float(beta_gate)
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
        return x, (k_stm, v_stm), cap

    @torch.no_grad()
    def _replay_clause_over_episode(
        self,
        clause_toks: list[int],
        ep_kv: dict[int, tuple[torch.Tensor, torch.Tensor]],
        beta_ext: float = 0.0,
        prior_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        base_pos: int = 0,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], int]:
        """
        Non-Destructive Virtual-Prefix Clause Replay (0 extra parameters, 100% frozen backbone!):
        Mounts the ALREADY-CACHED all-layer Pre-RoPE episode KV at virtual prefix positions `[-m..-1]`
        (strictly before position 0 -> zero RoPE collision with prior STM context!), preserves any
        existing prior-sentence STM context `prior_kvs[l]` untouched at `[0..base_pos-1]`, and runs
        ONE short batched forward pass of `clause_toks` at `[base_pos .. base_pos+C-1]`.
        By RoPE translation invariance, on standalone queries (`base_pos == 0`), `[-m..-1]` + `[0..C-1]`
        is mathematically identical to `[0..m-1]` + `[m..m+C-1]`!
        Returns (last_token_logits, combined_past_kvs[L], mounted_ep_len).
        """
        C = len(clause_toks)
        sample_k = next(iter(ep_kv.values()))[0]
        m = int(sample_k.shape[2])
        ep_pos = torch.arange(-m, 0, device=self.device, dtype=torch.float32)
        cl_pos = torch.arange(base_pos, base_pos + C, device=self.device, dtype=torch.float32)
        rep = self.n_heads // self.n_kv_heads

        s_prev = 0
        if prior_kvs is not None and prior_kvs[0] is not None:
            s_prev = int(prior_kvs[0][0].shape[2])
        prefix_len = m + s_prev

        # Causal mask over [m episode tokens (all visible) ; s_prev prior STM tokens (all visible) ; C clause tokens (causal)]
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
            q_rot = self._apply_rope(q_pre, cl_pos)
            k_rot = self._apply_rope(k_pre, cl_pos)

            pk = prior_kvs[l] if (prior_kvs is not None and prior_kvs[l] is not None) else None
            if l in ep_kv:
                k_ep_in, v_ep_in = ep_kv[l]
                k_ep_rot = self._apply_rope(k_ep_in, ep_pos)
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
        logits_last = self.model.lm_head(self.model.model.norm(x))[0, -1]
        return logits_last, out_kvs, m

    def _retract_episode_slots(self, stale_ep: int) -> None:
        """Retract all C99 index slots belonging to a VetoTM-superseded episode."""
        for sid in self.ep_slot_ids.get(stale_ep, []):
            self.core.retract_slot(sid)

    @torch.no_grad()
    def ingest_episode(
        self,
        tok_ids: list[int],
        tau_write: float | None = None,
        run_veto_feedback: bool = False,
        probe_beta: float = 3.0,
    ) -> tuple[int, int]:
        """
        Ingest ONE contiguous clause/episode:
          - Captures the FULL contiguous Pre-RoPE KV span `[0..T-1]` across `inject_layers` (zero Swiss-cheese!).
          - Indexes high-surprise trigger keys into the 0-FP C99 arena tagged with `ep_id`.
          - When `run_veto_feedback=True` (for Q-K3 continual updates), runs live counterfactual
            query + VetoTM feedback on each token so stale superseded episodes retract cleanly!
        """
        tw = self.tau_write if tau_write is None else float(tau_write)
        ep_id = self.core.next_episode()
        self.ep_slot_ids[ep_id] = []
        self._h_ema = None
        T = len(tok_ids)
        empty_kv = np.zeros(0, dtype=np.uint8)
        n_keys_written = 0

        if not run_veto_feedback:
            # Fast single chunk forward pass capturing exact contiguous Pre-RoPE K/V & trigger keys
            pos_start = self.pos
            x = self.model.model.embed_tokens(torch.tensor([tok_ids], device=self.device, dtype=torch.long))
            h_addr = x if self.addr_layer == 0 else None
            cap_k: dict[int, torch.Tensor] = {}
            cap_v: dict[int, torch.Tensor] = {}
            for l in range(self.n_layers):
                x, nkv, cap = self._run_layer(l, x, pos_start)
                self.past_kvs[l] = nkv
                if cap is not None:
                    cap_k[l], cap_v[l] = cap
                if l + 1 == self.addr_layer:
                    h_addr = x
            logits = self.model.lm_head(self.model.model.norm(x))[0]  # [T, V]
            self.pos += T

            hn = self._norm_addr(h_addr[0])
            b_list: list[np.ndarray] = []
            for t in range(T):
                self._h_ema = hn[t] if self._h_ema is None else (0.76 * self._h_ema + hn[t])
                b_list.append(self.addressor.encode(self._h_ema))

            if T >= 2:
                tgts = torch.tensor(tok_ids[1:], device=self.device, dtype=torch.long)
                nlls = F.cross_entropy(logits[:-1].float(), tgts, reduction="none").tolist()
                for t, nll in enumerate(nlls):
                    if nll >= tw:
                        sid = self.core.write(b_list[t], empty_kv, tok_id=int(tok_ids[t + 1]))
                        self.ep_slot_ids[ep_id].append(sid)
                        n_keys_written += 1
            if n_keys_written > 0:
                self._store_episode_kv(ep_id, tok_ids, cap_k, cap_v)
            return ep_id, n_keys_written

        # Token-by-token streaming ingest with live 0-FP VetoTM contradiction detection (zero entity tags!)
        cap_k_cols: dict[int, list[torch.Tensor]] = {l: [] for l in self.inject_layers}
        cap_v_cols: dict[int, list[torch.Tensor]] = {l: [] for l in self.inject_layers}
        for t in range(T):
            tid = int(tok_ids[t])
            tgt = int(tok_ids[t + 1]) if (t + 1 < T) else None
            pos_q = self.pos

            # 1. Base forward pass capturing exact Pre-RoPE K/V & Layer-addr_layer address
            x = self.model.model.embed_tokens(torch.tensor([[tid]], device=self.device, dtype=torch.long))
            h_addr = x if self.addr_layer == 0 else None
            new_kvs = []
            for l in range(self.n_layers):
                x, nkv, cap = self._run_layer(l, x, pos_q)
                new_kvs.append(nkv)
                if cap is not None:
                    cap_k_cols[l].append(cap[0])  # [Hkv, 1, hd]
                    cap_v_cols[l].append(cap[1])
                if l + 1 == self.addr_layer:
                    h_addr = x
            logits_base = self.model.lm_head(self.model.model.norm(x))[0, 0]

            h_u = self._norm_addr(h_addr[0, 0])
            self._h_ema = h_u if self._h_ema is None else (0.76 * self._h_ema + h_u)
            b_l = self.addressor.encode(self._h_ema)

            if tgt is not None:
                ret_ids, _, _, _, beta_gate, top1_pop = self.core.query(b_l, top_k=12)
                n_ret = int(len(ret_ids))
                diag_q = self.core.last_query_diag() if n_ret > 0 else {}
                ret_ep = int(diag_q.get("top1_episode_id", 0))
                tgt_t = torch.tensor([tgt], device=self.device, dtype=torch.long)
                nll_base = float(F.cross_entropy(logits_base.unsqueeze(0).float(), tgt_t).item())

                # Counterfactual adapted evaluation if GateTM opens or high-overlap probe triggers
                do_probe = (n_ret > 0 and beta_gate <= -11.5 and top1_pop >= 20)
                run_ad = (n_ret > 0 and beta_gate > -11.5)
                if run_ad or do_probe:
                    ep_kv = self._unpack_episode_kv(ret_ep)
                    if ep_kv is not None and self.replay_clause and t >= 2:
                        logits_ad, _, _ = self._replay_clause_over_episode(tok_ids[: t + 1], ep_kv, beta_ext=0.0)
                    else:
                        eff_b = (self.beta_override if (self.beta_override is not None and run_ad) else (beta_gate if run_ad else probe_beta))
                        xa = self.model.model.embed_tokens(torch.tensor([[tid]], device=self.device, dtype=torch.long))
                        for l in range(self.n_layers):
                            ekv = ep_kv[l] if (ep_kv is not None and l in ep_kv) else None
                            xa, _, _ = self._run_layer(l, xa, pos_q, ext_kv=ekv, beta_gate=eff_b if ekv is not None else -12.0)
                        logits_ad = self.model.lm_head(self.model.model.norm(xa))[0, 0]
                    nll_ad = float(F.cross_entropy(logits_ad.unsqueeze(0).float(), tgt_t).item())
                else:
                    nll_ad = nll_base

                fb_flags = self.core.feedback(
                    b_l, ret_ids, top1_pop, nll_base, nll_ad, 0, 0, target_tok_id=tgt
                )
                if fb_flags & AD_FB_SHOULD_WRITE:
                    sid = self.core.write(b_l, empty_kv, tok_id=tgt)
                    self.ep_slot_ids[ep_id].append(sid)
                    n_keys_written += 1

            self.past_kvs = new_kvs
            self.pos += 1

        if n_keys_written > 0:
            cap_k = {l: torch.cat(cap_k_cols[l], dim=1) for l in self.inject_layers}
            cap_v = {l: torch.cat(cap_v_cols[l], dim=1) for l in self.inject_layers}
            self._store_episode_kv(ep_id, tok_ids, cap_k, cap_v)
        return ep_id, n_keys_written

    @torch.no_grad()
    def ingest_filler_stream(self, filler_ids: list[int], chunk_size: int = 16, tau_write: float | None = None) -> int:
        """Ingest distractor prose as real 16-token contiguous episodes (non-strawman!)."""
        tf = self.tau_filler if tau_write is None else float(tau_write)
        total_w = 0
        for i in range(0, len(filler_ids), chunk_size):
            ch = filler_ids[i : i + chunk_size]
            if len(ch) < 2:
                break
            _, nw = self.ingest_episode(ch, tau_write=tf, run_veto_feedback=False)
            total_w += nw
        return total_w

    @torch.no_grad()
    def step_eval(self, tok_id: int, target_id: int | None = None, adapt_enabled: bool = True) -> tuple[int, float, float, bool, dict]:
        """
        Read-only evaluation step (100% streaming, zero prompt-boundary hints):
          1. Computes Layer-`addr_layer` address using clean frozen `_addr_past_kvs` (zero feedback drift!).
          2. Queries 0-FP C99 vpopcntq + GateTM (~5-20 us).
          3. If GateTM opens:
             - `replay_clause=True`: runs ONE native batched pass of the short active clause `_clause_toks`
               over cached `[RoPE(ep_kv, 0..m-1) ; clause(m..m+C-1)]` at `beta_ext` (default 0.0!),
               and installs the resulting combined KV into `past_kvs`. Subsequent tokens in the clause
               (and generated continuations) run natively as standard 1-token steps over `past_kvs`
               unless a strictly higher-pop episode supersedes it!
             - Otherwise: injects the retrieved contiguous episode KV span into `inject_layers`.
        Returns (pred_id, nll_adapt, nll_base, memory_active, diag).
        """
        pos_q = self.pos
        addr_pos = self._addr_pos
        if len(self._clause_toks) >= 48 and self._replayed_ep is None:
            self._clause_base_kvs = list(self.past_kvs)
            self._clause_base_pos = pos_q
            self._clause_toks = []
        self._clause_toks.append(int(tok_id))
        emb = self.model.model.embed_tokens(torch.tensor([[int(tok_id)]], device=self.device, dtype=torch.long))

        # 100% drift-free lower pass (0..addr_layer-1) using clean frozen _addr_past_kvs
        x_addr = emb
        addr_kvs = []
        for l in range(self.addr_layer):
            x_addr, nkv, _ = self._run_layer(l, x_addr, addr_pos, use_addr_cache=True)
            addr_kvs.append(nkv)
        self._addr_past_kvs = addr_kvs
        self._addr_pos += 1
        h_u = self._norm_addr(x_addr[0, 0])
        self._h_ema = h_u if self._h_ema is None else (0.76 * self._h_ema + h_u)
        b_l = self.addressor.encode(self._h_ema)

        # Clear stale clause pin on sentence boundaries
        t_str = self.tokenizer.decode([int(tok_id)])
        is_sent_end = ("." in t_str or "\n" in t_str or "!" in t_str or "?" in t_str)
        if self.clause_pin and self._pinned_ep is not None and (is_sent_end or self._pin_ttl <= 0):
            self._pinned_ep = None
            self._pin_ttl = 0

        ep_kv = None
        eff_beta = -12.0
        gate_open = False
        ret_ep = 0
        top1_pop = 0
        diag: dict = {}

        if adapt_enabled:
            ret_ids, _, _, _, beta_gate, top1_pop = self.core.query(b_l, top_k=12)
            diag = self.core.last_query_diag()
            if len(ret_ids) > 0 and beta_gate > -11.5:
                ret_ep = int(diag["top1_episode_id"])
                ep_kv = self._unpack_episode_kv(ret_ep)
                eff_beta = float(self.beta_override) if self.beta_override is not None else float(beta_gate)
                gate_open = (ep_kv is not None)
                if self.clause_pin and gate_open:
                    self._pinned_ep = ret_ep
                    self._pinned_beta = eff_beta
                    self._pin_ttl = 12
            elif self.clause_pin and self._pinned_ep is not None and self._pin_ttl > 0:
                ret_ep = self._pinned_ep
                ep_kv = self._unpack_episode_kv(ret_ep)
                eff_beta = self._pinned_beta
                gate_open = (ep_kv is not None)
                self._pin_ttl -= 1

        caches_synced = (not self._caches_diverged) and (pos_q == addr_pos)
        active_mem = False

        if self.replay_clause:
            # Whenever GateTM opens on a DIFFERENT active episode at the current (fullest-context!) token,
            # replay the clause non-destructively over [ep_kv(-m..-1) ; prior_stm ; clause]
            need_replay = (gate_open and ep_kv is not None and ret_ep != self._replayed_ep)
            if need_replay:
                b_ext = 0.0 if self.beta_override is None else float(self.beta_override)
                logits_ad, comb_kvs, m_len = self._replay_clause_over_episode(
                    self._clause_toks, ep_kv, beta_ext=b_ext,
                    prior_kvs=self._clause_base_kvs, base_pos=self._clause_base_pos,
                )
                self.past_kvs = comb_kvs
                self._mounted_ep_len = m_len
                self._replayed_ep = ret_ep
                self._replayed_pop = int(top1_pop)
                self._caches_diverged = True
                self.pos = self._clause_base_pos + len(self._clause_toks)
                active_mem = True
            else:
                if caches_synced:
                    xb = x_addr
                    step_kvs = list(addr_kvs)
                    start_l = self.addr_layer
                else:
                    xb = emb
                    step_kvs = []
                    start_l = 0
                for l in range(start_l, self.n_layers):
                    xb, nkv, _ = self._run_layer(l, xb, pos_q)
                    step_kvs.append(nkv)
                logits_ad = self.model.lm_head(self.model.model.norm(xb))[0, 0]
                self.past_kvs = step_kvs
                self.pos += 1
                active_mem = (self._replayed_ep is not None)
        elif gate_open and ep_kv is not None:
            xa = emb
            ad_kvs = []
            start_l = 0 if (min(self.inject_layers) < self.addr_layer or not caches_synced) else self.addr_layer
            if start_l == self.addr_layer:
                xa = x_addr
                ad_kvs = list(addr_kvs)
            for l in range(start_l, self.n_layers):
                ekv = ep_kv[l] if l in ep_kv else None
                xa, nkv, _ = self._run_layer(l, xa, pos_q, ext_kv=ekv, beta_gate=eff_beta if ekv is not None else -12.0)
                ad_kvs.append(nkv)
            logits_ad = self.model.lm_head(self.model.model.norm(xa))[0, 0]
            if self.clause_pin:
                self.past_kvs = ad_kvs
                self._caches_diverged = True
            else:
                xb = x_addr if caches_synced else emb
                base_kvs = list(addr_kvs) if caches_synced else []
                for l in range(self.addr_layer if caches_synced else 0, self.n_layers):
                    xb, nkv, _ = self._run_layer(l, xb, pos_q)
                    base_kvs.append(nkv)
                self.past_kvs = base_kvs
            self.pos += 1
            active_mem = True
        else:
            if caches_synced:
                xb = x_addr
                step_kvs = list(addr_kvs)
                start_l = self.addr_layer
            else:
                xb = emb
                step_kvs = []
                start_l = 0
            for l in range(start_l, self.n_layers):
                xb, nkv, _ = self._run_layer(l, xb, pos_q)
                step_kvs.append(nkv)
            logits_ad = self.model.lm_head(self.model.model.norm(xb))[0, 0]
            self.past_kvs = step_kvs
            self.pos += 1
            active_mem = False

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
            self._replayed_pop = 0

        pred = int(torch.argmax(logits_ad).item())
        nll_ad = 0.0
        if target_id is not None:
            tgt = torch.tensor([int(target_id)], device=self.device, dtype=torch.long)
            nll_ad = float(F.cross_entropy(logits_ad.unsqueeze(0).float(), tgt).item())
        return pred, nll_ad, nll_ad, active_mem, diag

    @torch.no_grad()
    def generate(self, prompt_text: str, max_new_tokens: int = 10, adapt_enabled: bool = True) -> str:
        self.reset_stm()
        ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        if not ids:
            return ""
        for j in range(len(ids) - 1):
            self.step_eval(ids[j], target_id=None, adapt_enabled=adapt_enabled)
        cur = ids[-1]
        gen: list[int] = []
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        for _ in range(max_new_tokens):
            nxt, _, _, _, _ = self.step_eval(cur, target_id=None, adapt_enabled=adapt_enabled)
            if eos_id is not None and nxt == eos_id:
                break
            gen.append(nxt)
            txt = self.tokenizer.decode(gen, skip_special_tokens=True)
            if "\n" in txt or "." in txt:
                break
            cur = nxt
        return self.tokenizer.decode(gen, skip_special_tokens=True)

    def ep_store_mib(self) -> float:
        return sum(e.nbytes for e in self.episodes.values()) / (1024.0 * 1024.0)

    def close(self) -> None:
        self.core.close()


# ---------- Clean Evaluation Helpers ----------

@torch.no_grad()
def compute_clean_prose_base(sess: ContiguousEpisodeAdaptor) -> tuple[float, int]:
    """Compute exact unadapted base NLL sum & byte count on CLEAN_PROSE_EVAL once."""
    tok = sess.tokenizer
    pids = tok.encode(CLEAN_PROSE_EVAL, add_special_tokens=False)
    sess.reset_stm()
    tb = 0.0
    nbytes = 0
    for j in range(len(pids) - 1):
        _, nb, _, _, _ = sess.step_eval(pids[j], target_id=pids[j + 1], adapt_enabled=False)
        if j >= 8:
            tb += nb
            nbytes += max(1, len(tok.decode([pids[j + 1]]).encode("utf-8")))
    return tb, nbytes


def eval_qk1_suite(
    sess: ContiguousEpisodeAdaptor,
    facts: list[tuple[str, str, str]],
    eval_prose: bool = True,
    collect_gens: bool = False,
    base_prose_ref: tuple[float, int] | None = None,
) -> dict:
    tok = sess.tokenizer
    hits = 0
    f_open = 0
    nlls = []
    misses = []
    gens = []

    for sub, rel, val in facts:
        sess.reset_stm()
        _, vids, _, pq = encode_fact_parts(tok, sub, rel, val)
        stream_prefix = (sess.clause_pin or sess.replay_clause)
        for j in range(len(pq) - 1):
            sess.step_eval(pq[j], target_id=None, adapt_enabled=stream_prefix)
        pred, nll_a, _, opened, diag = sess.step_eval(pq[-1], target_id=vids[0], adapt_enabled=True)
        if pred == vids[0]:
            hits += 1
        else:
            misses.append({
                "fact": f"{sub} {rel}",
                "target": val,
                "pred": tok.decode([pred]),
                "nll": round(nll_a, 3),
                "pop": diag.get("top1_pop", 0),
                "pk": diag.get("peak", 0),
                "beta": diag.get("beta", -12.0),
                "opened": opened,
            })
        if opened:
            f_open += 1
        nlls.append(nll_a)

    if collect_gens:
        for sub, rel, val in facts[:6]:
            p = f"Recall: {sub} {rel}"
            gens.append({
                "prompt": p,
                "target": val,
                "adaptor": sess.generate(p, max_new_tokens=8, adapt_enabled=True).strip(),
            })

    prose_dbpb = 0.0
    prose_open_pct = 0.0
    if eval_prose:
        tb, nbytes = base_prose_ref if base_prose_ref is not None else compute_clean_prose_base(sess)
        pids = tok.encode(CLEAN_PROSE_EVAL, add_special_tokens=False)
        sess.reset_stm()
        ta = 0.0
        oc = ec = 0
        for j in range(len(pids) - 1):
            _, na, _, op, _ = sess.step_eval(pids[j], target_id=pids[j + 1], adapt_enabled=True)
            if j >= 8:
                ta += na
                if op:
                    oc += 1
                ec += 1
        prose_dbpb = round(((ta - tb) / math.log(2.0)) / max(1, nbytes), 4)
        prose_open_pct = round(100.0 * oc / max(1, ec), 1)

    st = sess.core.stats()
    return {
        "hits": hits,
        "total": len(facts),
        "acc": round(hits / len(facts), 4),
        "mean_nll": round(float(np.mean(nlls)), 4),
        "fact_open_pct": round(100.0 * f_open / len(facts), 1),
        "prose_delta_bpb": prose_dbpb,
        "prose_open_pct": prose_open_pct,
        "n_slots": st["n_slots"],
        "n_episodes": len(sess.episodes),
        "ep_kv_mib": round(sess.ep_store_mib(), 2),
        "avg_query_us": st["avg_query_us"],
        "misses": misses,
        "sample_gens": gens,
    }


def eval_qk3_contiguous(
    model, tok, inject_layers: list[int], w_stm: int,
    anchor_mode: str, anchor_dist: int, beta_override: float | None,
    quant_int8: bool, clause_pin: bool, replay_clause: bool = False,
) -> dict:
    """Verify Pure Schema-Free Neural VetoTM (zero tags!) on all 8 April->Dec reversals + DomB + DomC."""
    t0 = time.perf_counter()
    sess = ContiguousEpisodeAdaptor(
        model, tok, w_stm=w_stm, inject_layers=inject_layers,
        quant_int8=quant_int8, anchor_mode=anchor_mode, anchor_dist=anchor_dist,
        beta_override=beta_override, clause_pin=clause_pin, replay_clause=replay_clause,
    )
    april_facts = [(s, r, ov) for s, r, ov, _ in QK3_APRIL_TO_DEC]
    dec_revs = [(s, r, nv) for s, r, _, nv in QK3_APRIL_TO_DEC]

    def ingest_sess(sid: int, facts_list, off: int):
        sess.core.set_session(sid)
        sess.reset_stm()
        for idx, (sub, rel, val) in enumerate(facts_list):
            pf, vids, eids, _ = encode_fact_parts(tok, sub, rel, val)
            sess.ingest_episode(pf + vids + eids, run_veto_feedback=True)
            sess.ingest_filler_stream(build_filler_tokens(tok, 24, offset=off + idx), chunk_size=24)

    ingest_sess(1, april_facts, 0)
    ingest_sess(2, QK3_DOM_B_FACTS, 3)
    ingest_sess(3, dec_revs + QK3_DOM_C_FACTS, 6)

    dec_h = stale_h = domB_h = domC_h = 0
    gens = []
    misses = []
    stream_prefix = (sess.clause_pin or sess.replay_clause)
    for sub, rel, old_v, new_v in QK3_APRIL_TO_DEC:
        sess.reset_stm()
        _, old_ids, _, pq = encode_fact_parts(tok, sub, rel, old_v)
        _, new_ids, _, _ = encode_fact_parts(tok, sub, rel, new_v)
        for j in range(len(pq) - 1):
            sess.step_eval(pq[j], target_id=None, adapt_enabled=stream_prefix)
        pred, nll_a, _, op, diag = sess.step_eval(pq[-1], target_id=new_ids[0], adapt_enabled=True)
        if pred == new_ids[0]:
            dec_h += 1
        elif pred == old_ids[0]:
            stale_h += 1
            misses.append(f"STALE:{sub}->{old_v}(pop={diag.get('top1_pop')})")
        else:
            misses.append(f"MISS:{sub}->pred={tok.decode([pred])!r}(nll={nll_a:.2f},pop={diag.get('top1_pop')},op={op})")
        if len(gens) < 4:
            gens.append({"prompt": f"Recall: {sub} {rel}", "old": old_v, "new": new_v, "gen": sess.generate(f"Recall: {sub} {rel}", max_new_tokens=6).strip()})

    for sub, rel, val in QK3_DOM_B_FACTS:
        sess.reset_stm()
        _, vids, _, pq = encode_fact_parts(tok, sub, rel, val)
        for j in range(len(pq) - 1):
            sess.step_eval(pq[j], target_id=None, adapt_enabled=stream_prefix)
        pred, _, _, _, _ = sess.step_eval(pq[-1], target_id=vids[0], adapt_enabled=True)
        if pred == vids[0]:
            domB_h += 1

    for sub, rel, val in QK3_DOM_C_FACTS:
        sess.reset_stm()
        _, vids, _, pq = encode_fact_parts(tok, sub, rel, val)
        for j in range(len(pq) - 1):
            sess.step_eval(pq[j], target_id=None, adapt_enabled=stream_prefix)
        pred, _, _, _, _ = sess.step_eval(pq[-1], target_id=vids[0], adapt_enabled=True)
        if pred == vids[0]:
            domC_h += 1

    st = sess.core.stats()
    sess.close()
    _cleanup_device(next(model.parameters()).device)
    return {
        "dec_hits": dec_h,
        "dec_total": len(QK3_APRIL_TO_DEC),
        "dec_acc": round(dec_h / len(QK3_APRIL_TO_DEC), 4),
        "stale_hits": stale_h,
        "stale_rate": round(stale_h / len(QK3_APRIL_TO_DEC), 4),
        "domB_hits": domB_h,
        "domB_total": len(QK3_DOM_B_FACTS),
        "domC_hits": domC_h,
        "domC_total": len(QK3_DOM_C_FACTS),
        "vetoed": st["n_retracted"],
        "misses": misses,
        "sample_gens": gens,
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--w-stm", type=int, default=256)
    ap.add_argument("--gap", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results/step1_ceiling_probe.json")
    args = ap.parse_args()

    dev, dt, dt_str = _resolve_device_dtype(args.device, args.dtype)
    if dev.type == "cpu":
        torch.set_num_threads(args.threads)

    t_all = time.perf_counter()
    print(f"[Step-1 Ceiling Probe] Loading 100% frozen {args.model} ({dev}, {dt_str}) ...")
    tok = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt).to(dev)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dt).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    sha_before = weight_checksum(model)
    n_layers = int(model.config.num_hidden_layers)
    all_layers = list(range(n_layers))
    top10_layers, _ = detect_induction_layers(model, tok, n_tap_layers=10)
    print(
        f"  Loaded {args.model}: L={n_layers} d={model.config.hidden_size} "
        f"Hq={model.config.num_attention_heads} Hkv={model.config.num_key_value_heads} | sha256={sha_before[:16]}"
    )
    print(f"  Partial Top-10 layers={top10_layers} | All layers=0..{n_layers - 1} ({n_layers}/{n_layers})")

    filler = build_filler_tokens(tok, args.gap, offset=2)

    # 1. Build ONE shared all-layer BF16 bank (4096t filler!), ONE Partial Top-10 bank, and ONE INT8 bank
    print(f"\n[1/3] Ingesting 12 unseen QK1 facts + {args.gap} filler tokens into Contiguous All-Layer ({n_layers}/{n_layers}) KV Store ...")
    t_ing = time.perf_counter()
    sess_all_bf16 = ContiguousEpisodeAdaptor(model, tok, w_stm=args.w_stm, inject_layers=all_layers, quant_int8=False)
    for idx, (sub, rel, val) in enumerate(QK1_FACTS):
        pf, vids, eids, _ = encode_fact_parts(tok, sub, rel, val)
        sess_all_bf16.ingest_episode(pf + vids + eids, run_veto_feedback=False)
        sess_all_bf16.ingest_filler_stream(build_filler_tokens(tok, 16, offset=idx), chunk_size=16)
    sess_all_bf16.ingest_filler_stream(filler, chunk_size=16)
    print(
        f"  BF16 All-Layer ingested in {time.perf_counter()-t_ing:.1f}s | "
        f"slots={sess_all_bf16.core.stats()['n_slots']} | episodes={len(sess_all_bf16.episodes)} | "
        f"KV={sess_all_bf16.ep_store_mib():.1f} MiB | gate_pop={sess_all_bf16.gate_open_pop} pk={sess_all_bf16.gate_peak_floor}",
        flush=True,
    )

    t_p10 = time.perf_counter()
    sess_top10 = ContiguousEpisodeAdaptor(model, tok, w_stm=args.w_stm, inject_layers=top10_layers, quant_int8=False)
    for idx, (sub, rel, val) in enumerate(QK1_FACTS):
        pf, vids, eids, _ = encode_fact_parts(tok, sub, rel, val)
        sess_top10.ingest_episode(pf + vids + eids, run_veto_feedback=False)
        sess_top10.ingest_filler_stream(build_filler_tokens(tok, 16, offset=idx), chunk_size=16)
    sess_top10.ingest_filler_stream(filler, chunk_size=16)
    print(f"  BF16 Top-10    ingested in {time.perf_counter()-t_p10:.1f}s | KV={sess_top10.ep_store_mib():.1f} MiB", flush=True)

    t_q8 = time.perf_counter()
    sess_all_q8 = ContiguousEpisodeAdaptor(model, tok, w_stm=args.w_stm, inject_layers=all_layers, quant_int8=True)
    for idx, (sub, rel, val) in enumerate(QK1_FACTS):
        pf, vids, eids, _ = encode_fact_parts(tok, sub, rel, val)
        sess_all_q8.ingest_episode(pf + vids + eids, run_veto_feedback=False)
        sess_all_q8.ingest_filler_stream(build_filler_tokens(tok, 16, offset=idx), chunk_size=16)
    sess_all_q8.ingest_filler_stream(filler, chunk_size=16)
    print(f"  INT8 All-Layer ingested in {time.perf_counter()-t_q8:.1f}s | KV={sess_all_q8.ep_store_mib():.1f} MiB (50% RAM!)", flush=True)

    # Exact unadapted prose baseline (computed ONCE!)
    base_prose_ref = compute_clean_prose_base(sess_all_bf16)

    # 2. Fast Matrix Sweep (zero re-ingestion!)
    print("\n" + "=" * 96)
    print(f"  [2/3] STEP-1 CEILING SWEEP — 12 Buried Facts ({args.gap}t past W_stm={args.w_stm}) + Clean Prose")
    print("=" * 96)
    configs = [
        # (label, sess_obj, anchor_mode, anchor_dist, beta_override, clause_pin, replay_clause, eval_prose, collect_gens)
        ("Top-10 Contig | flat -256  | GateTM",   sess_top10,    "flat",   256, None, False, False, False, False),
        ("Top-10 Contig | rel  -16   | GateTM",   sess_top10,    "rel",     16, None, False, False, False, False),
        ("All-L  Contig | rel  -256  | GateTM",   sess_all_bf16, "rel",    256, None, False, False, True,  False),
        ("All-L  Contig | rel  -32   | beta=+2",  sess_all_bf16, "rel",     32,  2.0, False, False, False, False),
        ("All-L  Contig | rel  -16   | GateTM",   sess_all_bf16, "rel",     16, None, False, False, True,  False),
        ("All-L  ClausePin | prefix  | beta=0.0", sess_all_bf16, "prefix",   0,  0.0, True,  False, True,  False),
        ("All-L  ClausePin | prefix  | beta=+1",  sess_all_bf16, "prefix",   0,  1.0, True,  False, True,  False),
        ("All-L  VPrefix-Replay      | beta=0.0", sess_all_bf16, "prefix",   0,  0.0, False, True,  True,  True),
        ("All-L  VPrefix-Replay      | beta=+1",  sess_all_bf16, "prefix",   0,  1.0, False, True,  True,  False),
        ("INT8 All-L VPrefix-Replay  | beta=0.0", sess_all_q8,   "prefix",   0,  0.0, False, True,  True,  True),
        ("INT8 All-L ClsPin | prefix | beta=0.0", sess_all_q8,   "prefix",   0,  0.0, True,  False, True,  False),
    ]

    sweep_rows = []
    best_cfg = None
    best_score = -1e9
    for label, s_obj, amode, adist, bov, cpin, rplay, do_p, do_g in configs:
        t0 = time.perf_counter()
        s_obj.anchor_mode = amode
        s_obj.anchor_dist = adist
        s_obj.beta_override = bov
        s_obj.clause_pin = cpin
        s_obj.replay_clause = rplay
        r = eval_qk1_suite(s_obj, QK1_FACTS, eval_prose=do_p, collect_gens=do_g, base_prose_ref=base_prose_ref)
        r["label"] = label
        r["wall_s"] = round(time.perf_counter() - t0, 1)
        sweep_rows.append(r)
        p_str = f"Prose dBPB={r['prose_delta_bpb']:+.4f} (P={r['prose_open_pct']:4.1f}%)" if do_p else "Prose=skip"
        print(
            f"  [{label:38s}] Acc={r['hits']:2d}/12 ({r['acc']*100:5.1f}%) | "
            f"NLL={r['mean_nll']:5.3f} | F_op={r['fact_open_pct']:5.1f}% | {p_str:27s} | "
            f"KV={r['ep_kv_mib']:5.1f}MiB | {r['wall_s']:4.1f}s",
            flush=True,
        )
        if r["misses"] and r["hits"] >= 9:
            m_str = ", ".join(f"{m['fact']}->{m['pred']!r}(nll={m['nll']})" for m in r["misses"][:3])
            print(f"      misses: {m_str}", flush=True)
        if do_p and abs(r["prose_delta_bpb"]) <= 0.01:
            sc = r["hits"] * 10.0 - r["mean_nll"]
            if sc > best_score:
                best_score = sc
                best_cfg = (label, s_obj.inject_layers, amode, adist, bov, s_obj.quant_int8, cpin, rplay, r)

    if best_cfg and best_cfg[8].get("sample_gens"):
        print(f"\n  --- Sample Greedy Generations ({best_cfg[0]}) ---")
        for g in best_cfg[8]["sample_gens"]:
            print(f"    {g['prompt']!r} (target={g['target']!r}) -> {g['adaptor']!r}")

    sess_top10.close()
    sess_all_bf16.close()
    sess_all_q8.close()
    _cleanup_device(dev)

    # 3. Verify Q-K3 (8 April -> Dec Reversals, Pure Neural VetoTM, ZERO entity tags!) with the winning Step-1 config!
    print("\n" + "=" * 96)
    print(f"  [3/3] Q-K3 PURE NEURAL VetoTM VERIFICATION ON WINNING STEP-1 CONFIG")
    print("=" * 96)
    if best_cfg is not None:
        w_label, w_layers, w_amode, w_adist, w_bov, w_q8, w_cpin, w_rplay, _ = best_cfg
    else:
        w_label, w_layers, w_amode, w_adist, w_bov, w_q8, w_cpin, w_rplay = ("All-L VPrefix-Replay | beta=0.0", all_layers, "prefix", 0, 0.0, False, False, True)
    print(f"  Running Q-K3 with: {w_label} (int8={w_q8}, replay={w_rplay}, clause_pin={w_cpin}) ...", flush=True)
    qk3_res = eval_qk3_contiguous(model, tok, w_layers, args.w_stm, w_amode, w_adist, w_bov, w_q8, w_cpin, replay_clause=w_rplay)
    print(
        f"  [Pure Neural VetoTM (0 tags)] DecTruth={qk3_res['dec_hits']}/{qk3_res['dec_total']} ({qk3_res['dec_acc']*100:5.1f}%) | "
        f"Stale={qk3_res['stale_hits']}/{qk3_res['dec_total']} ({qk3_res['stale_rate']*100:4.1f}%) | "
        f"DomB={qk3_res['domB_hits']}/{qk3_res['domB_total']} | DomC={qk3_res['domC_hits']}/{qk3_res['domC_total']} | "
        f"vetoed={qk3_res['vetoed']} | {qk3_res['wall_s']}s",
        flush=True,
    )
    if qk3_res["misses"]:
        print(f"    Q-K3 misses: {qk3_res['misses']}")
    for g in qk3_res["sample_gens"]:
        print(f"    {g['prompt']!r} -> {g['gen']!r}  (new={g['new']!r}, stale={g['old']!r})")

    sha_after = weight_checksum(model)
    assert sha_before == sha_after, "FATAL: Frozen backbone modified!"
    print(f"\n[Integrity Audit] sha256_before == sha256_after ({sha_after[:16]}) -> 100% FROZEN VERIFIED! (total {time.perf_counter()-t_all:.1f}s)")

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({
        "model": args.model,
        "device": str(dev),
        "dtype": dt_str,
        "w_stm": args.w_stm,
        "gap": args.gap,
        "sha256": sha_after,
        "best_config": w_label,
        "sweep": sweep_rows,
        "qk3_pure_neural": qk3_res,
    }, indent=2) + "\n")
    print(f"Saved Step-1 Ceiling Probe report -> {out_p}")


if __name__ == "__main__":
    main()
