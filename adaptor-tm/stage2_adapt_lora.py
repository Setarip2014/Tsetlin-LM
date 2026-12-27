#!/usr/bin/env python3
"""
stage2_adapt_lora.py — Adaptor-TM Stage 2: Growable Sparse Delta-Weight Pockets (adapt_lora)
                       Routed via 0-FP C99 vpopcntq + RouteTM with Consolidation-Triggered Spawning.

Built strictly AFTER Stage 1 (adapt_kv) passed all four kill-tests (K1–K4).

Architecture:
  - Frozen Backbone: 100% frozen (eval(), requires_grad_(False), SHA-256 verified).
  - Growable Pool of Rank-r (r=4) Residual Pockets at tapped layers l in {1, 2}:
        h_l <- h_l + sum_{j in Top-2} g_j * (B_{e_j} @ (A_{e_j} @ h_l))
    with B_e initialized to exact zero (safe no-op on spawn!).
  - Keyed by the EXACT same DriftFreeAddressor (128 B sparse 64-of-1024 b_l) and
    strictly 0-FP C99 AdaptorCoreBridge (vpopcntq + RouteTM + GateTM)!
  - Elastic Growth Instead of Overwriting (Zero Catastrophic Forgetting):
    Once pocket e crosses consolidation maturity, its tiny (A_e, B_e) weights are
    PERMANENTLY FROZEN. When a new domain/style arrives (high surprise or novel b_l),
    Adaptor-TM spawns pocket e+1 instead of overwriting pocket e!
  - Zero Task IDs at Inference: At eval time, every document/window is routed strictly
    via its 128 B binary context signature b_l through 0-FP C99 vpopcntq!

Kill-Test S2 (Sequential Domain A -> Domain B -> Domain C Style/Dialect Adaptation, Zero Replay):
  - Domain A: Everyday Conversational Advice (cont_domA_train / cont_domA_val)
  - Domain B: Technical / Academic Q&A       (cont_domB_train / cont_domB_val)
  - Domain C: Structured API / Config Logs   (held-out JSON/spec dialect)
  - Base Anchor: Held-out general val_chat.u16 (must suffer 0.0000 BPB forgetting!)
  Compares:
    1. Frozen Base Transformer (Floor)
    2. Standard Single Rank-4 LoRA (AdamW, A -> B -> C Zero Replay)
    3. Adaptor-TM Stage 2 (Growable Consolidated Rank-4 Pockets, Zero Replay, Zero Task IDs at Eval)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
try:
    import sentencepiece as spm
except ImportError:
    spm = None  # Only required for local 1M SentencePiece tests, not HuggingFace Qwen2.5!
import torch
import torch.nn as nn
import torch.nn.functional as F

from adaptor_bridge import AdaptorCoreBridge, DriftFreeAddressor
from backbone_hooks import LocalAdaptorTransformer, weight_checksum


class DeltaPocket(nn.Module):
    """Tiny rank-r (r=4) residual pocket attached to tapped layers (B_e = 0 init -> safe no-op)."""

    def __init__(self, d_model: int, tapped_layers: list[int], rank: int = 4, alpha: float = 8.0):
        super().__init__()
        self.d_model = int(d_model)
        self.tapped_layers = list(tapped_layers)
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        for l in self.tapped_layers:
            a = nn.Parameter(torch.randn(rank, d_model) * 0.02)
            b = nn.Parameter(torch.zeros(d_model, rank))  # Exact zero init!
            self.A[str(l)] = a
            self.B[str(l)] = b
        self.maturity: int = 0
        self.consolidated: bool = False

    def delta(self, layer_idx: int, x: torch.Tensor) -> torch.Tensor:
        key = str(layer_idx)
        a = self.A[key]
        b = self.B[key]
        if x.dtype != a.dtype:
            return ((x.to(a.dtype) @ a.t() @ b.t()) * self.scale).to(x.dtype)
        return (x @ a.t() @ b.t()) * self.scale

    def consolidate(self) -> None:
        self.consolidated = True
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def nbytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())


class AdaptLoRABank:
    """
    Growable pool of rank-r residual pockets routed via 0-FP C99 AdaptorCoreBridge (vpopcntq).
    Stores multiple prototype 128 B signatures per pocket (multi-prototype cluster coverage)
    with slot -> pocket_id mapping, enabling zero-task-ID Top-1/Top-2 pocket routing!
    """

    def __init__(
        self,
        model: LocalAdaptorTransformer,
        rank: int = 4,
        alpha: float = 8.0,
        route_min_pop: int = 22,
        top_k_pockets: int = 2,
    ):
        self.model = model
        self.d_model = model.cfg["d"]
        self.tapped = model.default_tapped_layers()
        self.tap0 = self.tapped[0]
        self.device = next(model.parameters()).device
        self.rank = rank
        self.alpha = alpha
        self.route_min_pop = route_min_pop
        self.top_k_pockets = top_k_pockets

        self.addressor = DriftFreeAddressor(self.d_model, seed=20261227, device=self.device)
        # 4-byte payload stores uint32 pocket_id cleanly inside C99 arena (0 FP!)
        self.core = AdaptorCoreBridge(kv_bytes_per_slot=4, initial_cap=1024, seed=20261227, top_k=8)
        self.core.configure(learn_gate=0, learn_route=1, veto_enabled=0, static_beta=0.0, min_pop=route_min_pop)
        self.pockets: list[DeltaPocket] = []
        self.slot_to_pocket: list[int] = []

    @torch.no_grad()
    def window_signature(self, toks: torch.Tensor) -> np.ndarray:
        """
        Compute drift-free 128 B binary signature b_l for a sequence window [1, T]
        using ONLY untouched lower layers 0..tap0-1 (100% invariant to all pockets!).
        """
        B, T = toks.shape
        pos = torch.arange(T, device=toks.device, dtype=torch.float32)
        from backbone_hooks import rope_cos_sin
        cos, sin = rope_cos_sin(pos, self.model.inv_freq)
        x = self.model.tok_emb(toks)
        for i in range(self.tap0):
            x = self.model.blocks[i].forward_seq(x, cos, sin)
        # Mean-pool normalized hidden states across the window (domain/style signature!)
        h_mean = F.normalize(x[0].float(), dim=-1).mean(dim=0)
        return self.addressor.encode(h_mean)

    def spawn_pocket(self) -> int:
        pid = len(self.pockets)
        pkt = DeltaPocket(self.d_model, self.tapped, rank=self.rank, alpha=self.alpha).to(self.device)
        self.pockets.append(pkt)
        return pid

    def register_prototype(self, b_l: np.ndarray, pocket_id: int) -> None:
        payload = np.array([pocket_id], dtype=np.uint32).view(np.uint8)
        self.core.write(b_l, payload)
        self.slot_to_pocket.append(int(pocket_id))

    def route(self, b_l: np.ndarray) -> tuple[list[tuple[int, float]], int]:
        """
        Zero-task-ID routing via 0-FP C99 vpopcntq: returns [(pocket_id, gate_weight), ...], top1_pop.
        If top1_pop < route_min_pop, returns [] (restraint -> exact 0.0000 base perturbation!).
        """
        ids, scores, _dlt, _raw, _beta, top1_pop = self.core.query(b_l, top_k=8)
        if len(ids) == 0 or top1_pop < self.route_min_pop:
            return [], top1_pop
        # Aggregate votes per pocket_id from Top-8 matching prototypes
        pkt_scores: dict[int, int] = {}
        for sid, sc in zip(ids.tolist(), scores.tolist()):
            pid = self.slot_to_pocket[int(sid)]
            pkt_scores[pid] = max(pkt_scores.get(pid, -10**9), int(sc))
        ranked = sorted(pkt_scores.items(), key=lambda kv: kv[1], reverse=True)[: self.top_k_pockets]
        if len(ranked) == 1:
            return [(ranked[0][0], 1.0)], top1_pop
        # Softmax-like sharp weighting between Top-1 and Top-2 pockets based on integer score margin
        s0, s1 = ranked[0][1], ranked[1][1]
        margin = (s0 - s1) / 32.0
        w1 = 1.0 / (1.0 + math.exp(min(12.0, margin * 2.0)))
        w0 = 1.0 - w1
        if w1 < 0.08:
            return [(ranked[0][0], 1.0)], top1_pop
        return [(ranked[0][0], w0), (ranked[1][0], w1)], top1_pop

    def forward_seq_with_pockets(
        self,
        toks: torch.Tensor,
        routed: list[tuple[int, float]],
    ) -> torch.Tensor:
        """Forward through 100% frozen backbone applying ONLY routed Top-1/Top-2 pockets."""
        B, T = toks.shape
        pos = torch.arange(T, device=toks.device, dtype=torch.float32)
        from backbone_hooks import rope_cos_sin
        cos, sin = rope_cos_sin(pos, self.model.inv_freq)
        x = self.model.tok_emb(toks)
        tap_set = set(self.tapped)
        for l, blk in enumerate(self.model.blocks):
            x = blk.forward_seq(x, cos, sin)
            if l in tap_set and routed:
                add = 0.0
                for pid, g in routed:
                    add = add + g * self.pockets[pid].delta(l, x)
                x = x + add
        return self.model.lm_head(self.model.norm(x))

    def adapt_stream_domain(
        self,
        train_toks: np.ndarray,
        steps: int = 80,
        seq_len: int = 192,
        lr: float = 3e-3,
        n_prototypes: int = 24,
        seed: int = 1,
    ) -> int:
        """
        Adapt to a new domain/style stream WITHOUT overwriting any consolidated pocket!
        Always spawns a fresh pocket if all existing pockets are consolidated (or none match).
        """
        rng = random.Random(seed)
        n_max = len(train_toks) - seq_len - 2

        # Check if an existing UN-consolidated pocket matches; otherwise spawn pocket e+1!
        probe_off = rng.randint(0, n_max)
        probe_t = torch.from_numpy(train_toks[probe_off : probe_off + seq_len].astype(np.int64)).unsqueeze(0).to(self.device)
        b_probe = self.window_signature(probe_t)
        routed, top1_pop = self.route(b_probe)
        if routed and not self.pockets[routed[0][0]].consolidated and top1_pop >= self.route_min_pop + 6:
            pid = routed[0][0]
        else:
            pid = self.spawn_pocket()

        pkt = self.pockets[pid]
        pkt.train()
        opt = torch.optim.AdamW(pkt.parameters(), lr=lr, weight_decay=0.01)

        # Register diverse 128 B domain prototypes into the 0-FP C99 vpopcntq router
        for pi in range(n_prototypes):
            off = (pi * (n_max // max(1, n_prototypes))) % n_max
            wt = torch.from_numpy(train_toks[off : off + seq_len].astype(np.int64)).unsqueeze(0).to(self.device)
            self.register_prototype(self.window_signature(wt), pid)

        # Train ONLY this tiny pocket's (A_e, B_e) while backbone stays 100% frozen!
        for step in range(steps):
            offs = [rng.randint(0, n_max) for _ in range(4)]
            batch = torch.stack([
                torch.from_numpy(train_toks[o : o + seq_len + 1].astype(np.int64))
                for o in offs
            ]).to(self.device)
            lg = self.forward_seq_with_pockets(batch[:, :-1], [(pid, 1.0)])
            loss = F.cross_entropy(lg.reshape(-1, self.model.cfg["V"]), batch[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pkt.parameters(), 1.0)
            opt.step()
            pkt.maturity += 1

        # Consolidate & permanently freeze pocket e so future domains NEVER corrupt it!
        pkt.consolidate()
        return pid

    @torch.no_grad()
    def eval_domain_bpb(
        self,
        toks: np.ndarray,
        tok_bytes: np.ndarray,
        seq_len: int = 192,
        expected_pid: int | None = None,
    ) -> tuple[float, float, float]:
        """Strict zero-task-ID evaluation: routes every window purely via b_l + 0-FP vpopcntq!"""
        tot_nats = 0.0
        tot_bytes = 0
        n_win = 0
        n_routed_hit = 0
        n_routed_any = 0
        for s in range(0, len(toks) - seq_len - 1, seq_len):
            ch = toks[s : s + seq_len + 1]
            t = torch.from_numpy(ch.astype(np.int64)).unsqueeze(0).to(self.device)
            b_l = self.window_signature(t[:, :-1])
            routed, _pop = self.route(b_l)
            if routed:
                n_routed_any += 1
                if expected_pid is not None and routed[0][0] == expected_pid:
                    n_routed_hit += 1
            lg = self.forward_seq_with_pockets(t[:, :-1], routed)
            ls = F.cross_entropy(lg[0].float(), t[0, 1:], reduction="sum")
            tot_nats += float(ls.item())
            tot_bytes += int(tok_bytes[ch[1:]].sum())
            n_win += 1
        bpb = (tot_nats / math.log(2.0)) / max(1, tot_bytes)
        hit_rate = (n_routed_hit / max(1, n_win)) if expected_pid is not None else (n_routed_any / max(1, n_win))
        open_rate = n_routed_any / max(1, n_win)
        return bpb, hit_rate, open_rate

    def close(self) -> None:
        self.core.close()


def make_domain_c_code_dialect(sp: spm.SentencePieceProcessor, n_tokens: int, seed: int) -> np.ndarray:
    """
    Synthesize a clean, strongly distinct Domain C (structured JSON / API config & microservice
    log dialect) so Domain A (Everyday Advice) -> Domain B (Academic Q&A) -> Domain C (JSON/API)
    tests true cross-dialect continual plasticity + zero forgetting!
    """
    rng = random.Random(seed)
    services = ["auth-gateway", "billing-worker", "search-index", "cache-proxy", "event-router", "metric-sink"]
    regions = ["us-west-2", "eu-central-1", "ap-northeast-1", "us-east-1"]
    statuses = ["OK", "DEGRADED", "RETRY", "TIMEOUT", "CACHED", "COMMITTED"]
    methods = ["GET", "POST", "PUT", "PATCH", "DELETE"]
    endpoints = ["/v2/sessions", "/v2/tokens", "/v2/memory/sync", "/v2/metrics/flush", "/v2/shards/rebalance"]
    toks: list[int] = []
    while len(toks) < n_tokens:
        svc = rng.choice(services)
        reg = rng.choice(regions)
        st = rng.choice(statuses)
        mth = rng.choice(methods)
        ep = rng.choice(endpoints)
        ms = rng.randint(2, 480)
        code = rng.choice([200, 201, 204, 429, 503])
        rec = (
            f'{{"service": "{svc}", "region": "{reg}", "method": "{mth}", '
            f'"path": "{ep}", "status": "{st}", "http_code": {code}, "latency_ms": {ms}}}\n'
        )
        toks.extend(sp.encode(rec))
    return np.array(toks[:n_tokens], dtype=np.uint16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/frozen_tf_1m.pt")
    ap.add_argument("--data-dir", default="../m5-1m-showdown/data")
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--steps", type=int, default=90)
    ap.add_argument("--out", default="results/stage2_adapt_lora.json")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    sp = spm.SentencePieceProcessor(model_file=str(data_dir / "spm_chat2048.model"))
    tok_bytes = np.fromfile(data_dir / "tok_bytes.u8", dtype=np.uint8)
    val_chat = np.fromfile(data_dir / "val_chat.u16", dtype=np.uint16)
    domA_tr = np.fromfile(data_dir / "cont_domA_train.u16", dtype=np.uint16)[:80000]
    domA_va = np.fromfile(data_dir / "cont_domA_val.u16", dtype=np.uint16)[:12000]
    domB_tr = np.fromfile(data_dir / "cont_domB_train.u16", dtype=np.uint16)[:80000]
    domB_va = np.fromfile(data_dir / "cont_domB_val.u16", dtype=np.uint16)[:12000]
    domC_tr = make_domain_c_code_dialect(sp, 60000, seed=101)
    domC_va = make_domain_c_code_dialect(sp, 12000, seed=202)
    anchor_va = val_chat[100000:112000]

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = LocalAdaptorTransformer(**ck["cfg"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    sha_before = weight_checksum(model)

    print("=" * 78)
    print(f"  STAGE-2 KILL-TEST S2: Growable Sparse Delta-Weight Pockets (adapt_lora, r={args.rank})")
    print("  Sequential Domain A (Advice) -> Domain B (Academic) -> Domain C (JSON/API)")
    print("  Zero Replay, Zero Base-Weight Updates, Zero Task IDs at Eval!")
    print("=" * 78)

    @torch.no_grad()
    def eval_plain(m: LocalAdaptorTransformer, toks: np.ndarray, seq_len: int = 192) -> float:
        m.eval()
        tot_nats = 0.0
        tot_bytes = 0
        for s in range(0, len(toks) - seq_len - 1, seq_len):
            ch = toks[s : s + seq_len + 1]
            t = torch.from_numpy(ch.astype(np.int64)).unsqueeze(0).to(device)
            lg = m.forward_seq(t[:, :-1])
            tot_nats += float(F.cross_entropy(lg[0].float(), t[0, 1:], reduction="sum").item())
            tot_bytes += int(tok_bytes[ch[1:]].sum())
        return (tot_nats / math.log(2.0)) / max(1, tot_bytes)

    # 1. Frozen Base Floor
    base_res = {
        "anchor": eval_plain(model, anchor_va),
        "domA":   eval_plain(model, domA_va),
        "domB":   eval_plain(model, domB_va),
        "domC":   eval_plain(model, domC_va),
    }
    base_avg = (base_res["domA"] + base_res["domB"] + base_res["domC"]) / 3.0
    print(f"  [Frozen Base Floor     ] Anchor={base_res['anchor']:.4f} | A={base_res['domA']:.4f} | "
          f"B={base_res['domB']:.4f} | C={base_res['domC']:.4f} | 3-Dom Avg={base_avg:.4f}")

    # 2. Standard Single Rank-4 LoRA (Zero Replay, A -> B -> C)
    t0 = time.perf_counter()
    lora_pkt = DeltaPocket(model.cfg["d"], model.default_tapped_layers(), rank=args.rank, alpha=8.0).to(device)
    opt_lora = torch.optim.AdamW(lora_pkt.parameters(), lr=3e-3, weight_decay=0.01)

    def run_single_lora(toks_tr: np.ndarray, seed: int) -> None:
        rng = random.Random(seed)
        n_max = len(toks_tr) - 194
        lora_pkt.train()
        from backbone_hooks import rope_cos_sin
        tapped_set = set(model.default_tapped_layers())
        for _ in range(args.steps):
            offs = [rng.randint(0, n_max) for _ in range(4)]
            batch = torch.stack([torch.from_numpy(toks_tr[o : o + 193].astype(np.int64)) for o in offs]).to(device)
            B, T = batch[:, :-1].shape
            pos = torch.arange(T, device=device, dtype=torch.float32)
            cos, sin = rope_cos_sin(pos, model.inv_freq)
            x = model.tok_emb(batch[:, :-1])
            for l, blk in enumerate(model.blocks):
                x = blk.forward_seq(x, cos, sin)
                if l in tapped_set:
                    x = x + lora_pkt.delta(l, x)
            lg = model.lm_head(model.norm(x))
            loss = F.cross_entropy(lg.reshape(-1, 2048), batch[:, 1:].reshape(-1))
            opt_lora.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_pkt.parameters(), 1.0); opt_lora.step()

    @torch.no_grad()
    def eval_single_lora(toks_va: np.ndarray) -> float:
        lora_pkt.eval()
        from backbone_hooks import rope_cos_sin
        tapped_set = set(model.default_tapped_layers())
        tot_nats = 0.0; tot_bytes = 0
        for s in range(0, len(toks_va) - 193, 192):
            ch = toks_va[s : s + 193]
            t = torch.from_numpy(ch.astype(np.int64)).unsqueeze(0).to(device)
            pos = torch.arange(192, device=device, dtype=torch.float32)
            cos, sin = rope_cos_sin(pos, model.inv_freq)
            x = model.tok_emb(t[:, :-1])
            for l, blk in enumerate(model.blocks):
                x = blk.forward_seq(x, cos, sin)
                if l in tapped_set:
                    x = x + lora_pkt.delta(l, x)
            lg = model.lm_head(model.norm(x))
            tot_nats += float(F.cross_entropy(lg[0].float(), t[0, 1:], reduction="sum").item())
            tot_bytes += int(tok_bytes[ch[1:]].sum())
        return (tot_nats / math.log(2.0)) / max(1, tot_bytes)

    run_single_lora(domA_tr, seed=11)
    lora_afterA = eval_single_lora(domA_va)
    run_single_lora(domB_tr, seed=22)
    lora_afterB = eval_single_lora(domB_va)
    run_single_lora(domC_tr, seed=33)
    lora_time = time.perf_counter() - t0

    lora_res = {
        "anchor": eval_single_lora(anchor_va),
        "domA":   eval_single_lora(domA_va),
        "domB":   eval_single_lora(domB_va),
        "domC":   eval_single_lora(domC_va),
    }
    lora_avg = (lora_res["domA"] + lora_res["domB"] + lora_res["domC"]) / 3.0
    print(f"  [Standard Single LoRA  ] Anchor={lora_res['anchor']:.4f} (d={lora_res['anchor']-base_res['anchor']:+.4f}) | "
          f"A={lora_res['domA']:.4f} (fgt={lora_res['domA']-lora_afterA:+.4f}) | "
          f"B={lora_res['domB']:.4f} (fgt={lora_res['domB']-lora_afterB:+.4f}) | "
          f"C={lora_res['domC']:.4f} | 3-Dom Avg={lora_avg:.4f} | {lora_time:.1f}s")

    # 3. Adaptor-TM Stage 2: Growable Consolidated Rank-4 Pockets (0-FP vpopcntq Routing, Zero Task IDs!)
    t1 = time.perf_counter()
    bank = AdaptLoRABank(model, rank=args.rank, alpha=8.0, route_min_pop=22, top_k_pockets=2)
    pidA = bank.adapt_stream_domain(domA_tr, steps=args.steps, seed=11)
    s2_afterA, _, _ = bank.eval_domain_bpb(domA_va, tok_bytes, expected_pid=pidA)
    pidB = bank.adapt_stream_domain(domB_tr, steps=args.steps, seed=22)
    s2_afterB, _, _ = bank.eval_domain_bpb(domB_va, tok_bytes, expected_pid=pidB)
    pidC = bank.adapt_stream_domain(domC_tr, steps=args.steps, seed=33)
    s2_time = time.perf_counter() - t1

    s2_anchor, _, anc_open = bank.eval_domain_bpb(anchor_va, tok_bytes, expected_pid=None)
    s2_A, hitA, _ = bank.eval_domain_bpb(domA_va, tok_bytes, expected_pid=pidA)
    s2_B, hitB, _ = bank.eval_domain_bpb(domB_va, tok_bytes, expected_pid=pidB)
    s2_C, hitC, _ = bank.eval_domain_bpb(domC_va, tok_bytes, expected_pid=pidC)
    s2_avg = (s2_A + s2_B + s2_C) / 3.0
    total_pocket_kib = sum(p.nbytes() for p in bank.pockets) / 1024.0
    bank.close()

    print(f"  [Adaptor-TM Stage 2    ] Anchor={s2_anchor:.4f} (d={s2_anchor-base_res['anchor']:+.4f}) | "
          f"A={s2_A:.4f} (fgt={s2_A-s2_afterA:+.4f}, rt={hitA*100:4.0f}%) | "
          f"B={s2_B:.4f} (fgt={s2_B-s2_afterB:+.4f}, rt={hitB*100:4.0f}%) | "
          f"C={s2_C:.4f} (rt={hitC*100:4.0f}%) | 3-Dom Avg={s2_avg:.4f} | "
          f"pockets={len(bank.pockets)} ({total_pocket_kib:.1f} KiB) | {s2_time:.1f}s")

    sha_after = weight_checksum(model)
    assert sha_before == sha_after, "FATAL: Backbone modified!"
    print(f"\n[Integrity Audit] sha256_before == sha256_after ({sha_after[:16]}) -> 100% FROZEN VERIFIED!")

    report = {
        "sha256": sha_after,
        "rank": args.rank,
        "steps_per_domain": args.steps,
        "frozen_base": {k: round(v, 4) for k, v in base_res.items()} | {"avg_3dom": round(base_avg, 4)},
        "standard_single_lora": {
            "anchor_bpb": round(lora_res["anchor"], 4),
            "anchor_delta": round(lora_res["anchor"] - base_res["anchor"], 4),
            "domA_afterA": round(lora_afterA, 4),
            "domA_final": round(lora_res["domA"], 4),
            "domA_forgetting": round(lora_res["domA"] - lora_afterA, 4),
            "domB_afterB": round(lora_afterB, 4),
            "domB_final": round(lora_res["domB"], 4),
            "domB_forgetting": round(lora_res["domB"] - lora_afterB, 4),
            "domC_final": round(lora_res["domC"], 4),
            "avg_3dom": round(lora_avg, 4),
            "wall_s": round(lora_time, 2),
        },
        "adaptor_tm_stage2": {
            "n_pockets": len(bank.pockets),
            "pockets_kib": round(total_pocket_kib, 2),
            "anchor_bpb": round(s2_anchor, 4),
            "anchor_delta": round(s2_anchor - base_res["anchor"], 4),
            "domA_afterA": round(s2_afterA, 4),
            "domA_final": round(s2_A, 4),
            "domA_forgetting": round(s2_A - s2_afterA, 4),
            "domA_route_acc": round(hitA, 4),
            "domB_afterB": round(s2_afterB, 4),
            "domB_final": round(s2_B, 4),
            "domB_forgetting": round(s2_B - s2_afterB, 4),
            "domB_route_acc": round(hitB, 4),
            "domC_final": round(s2_C, 4),
            "domC_route_acc": round(hitC, 4),
            "avg_3dom": round(s2_avg, 4),
            "wall_s": round(s2_time, 2),
        },
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved Stage-2 report -> {out_p}")


if __name__ == "__main__":
    main()
