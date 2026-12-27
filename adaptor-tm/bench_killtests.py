#!/usr/bin/env python3
"""
bench_killtests.py — Stage-1 Falsification Suite (K1, K2, K3, K4) for Adaptor-TM.

Tests strictly against non-strawman baselines:
  - K1 (Short-Term vs. Long-Term Split, 16K stream, W_stm=256):
      (a) Frozen TF W_stm=256 floor
      (b) Frozen TF W_long ceiling (true in-context recall)
      (c) Static FP32 Cosine-KV injection baseline
      (d) Adaptor-TM (0-FP C99 GateTM/RouteTM/WriteTM/VetoTM, raw Pre-RoPE K/V)
      (e) Post-RoPE Bug Ablation (verifying Pre-RoPE rotation necessity)
      (f) Optional One-Time (W_K^ext, W_V^ext) Calibration Fallback (reported candidly)
  - K2 (Does Tsetlin Learning Actually Help?):
      Hostile distractor prose + repeated templates + clean prose:
      Static Untrained vpopcntq KV (beta sweep) vs. Online-Learned GateTM + RouteTM.
  - K3 (Continual Adaptation Domain A -> B -> C + April -> Dec Fact Reversals, Zero Replay):
      (a) Standard LoRA Fine-Tuning (r=4, AdamW, zero replay)
      (b) Static kNN-KV (no retraction)
      (c) Adaptor-TM Pure Schema-Free Neural VetoTM (entity_hash=0)
      (d) Adaptor-TM Entity-Tagged VetoTM
  - K4 (Indefinite Growth Latency, 1K -> 10K -> 100K -> 1M slots):
      End-to-end CPU lookup + Top-k transfer + W_stm+k step vs. Long-Context TF decode.

Supports --backend local (default, runs on VM/CPU/GPU) and --backend hf (Qwen2.5-0.5B/1.5B).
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

from adaptor_bridge import (
    AdaptorCoreBridge,
    DriftFreeAddressor,
    KVQuantizer,
    fnv1a_32,
)
from backbone_hooks import (
    AdaptorStreamSession,
    ExtKVCalibrator,
    LocalAdaptorTransformer,
    weight_checksum,
)


# ---------- Strictly Unseen Test Fact Pools (ZERO overlap with prep_frozen_backbone.py!) ----------

K1_FACTS = [
    ("Project Apollo",  "uses",          "SQLite",   "Postgres"),
    ("Project Zephyr",  "uses",          "Redis",    "Oracle"),
    ("Project Meridian","uses",          "Kafka",    "Docker"),
    ("Project Cascade", "uses",          "GraphQL",  "Nginx"),
    ("Project Nimbus",  "uses",          "MongoDB",  "Hadoop"),
    ("Project Citadel", "uses",          "Spark",    "Tensor"),
    ("Analyst Maya",    "is located in", "Denver",   "Seattle"),
    ("Engineer Samir",  "is located in", "Portland", "Newark"),
    ("Director Hannah", "is located in", "Toronto",  "London"),
    ("Architect Owen",  "is located in", "Dublin",   "Berlin"),
    ("Scientist Priya", "is located in", "Athens",   "Vienna"),
    ("Lead Marcus",     "is located in", "Madrid",   "Lisbon"),
    ("Vault Horizon",   "assigned code", "falcon",   "badger"),
    ("Vault Summit",    "assigned code", "cedar",    "willow"),
    ("Vault Glacier",   "assigned code", "crimson",  "indigo"),
    ("Vault Canyon",    "assigned code", "velvet",   "bronze"),
    ("Vault Harbor",    "assigned code", "anchor",   "beacon"),
    ("Vault Meadow",    "assigned code", "clover",   "thistle"),
    ("Squad Griffin",   "reports to",    "Elena",    "Arthur"),
    ("Squad Phoenix",   "reports to",    "Daniel",   "Rachel"),
    ("Squad Kestrel",   "reports to",    "Sophia",   "Martin"),
    ("Squad Panther",   "reports to",    "Julian",   "Hannah"),
    ("Squad Condor",    "reports to",    "Miriam",   "Thomas"),
    ("Squad Osprey",    "reports to",    "Gabriel",  "Claire"),
]

# K3 Continual Domain Facts (12 April->Dec reversals + 12 Domain B July facts + 8 Domain C facts)
K3_APRIL_TO_DEC = [
    ("Project Apollo",  "uses",          "Postgres", "SQLite"),
    ("Project Zephyr",  "uses",          "MySQL",    "Redis"),
    ("Project Beacon",  "uses",          "Oracle",   "DuckDB"),
    ("Project Atlas",   "uses",          "MongoDB",  "Kafka"),
    ("Analyst Maya",    "is located in", "Seattle",  "Denver"),
    ("Engineer Samir",  "is located in", "London",   "Portland"),
    ("Director Hannah", "is located in", "Berlin",   "Toronto"),
    ("Architect Owen",  "is located in", "Paris",    "Dublin"),
    ("Vault Horizon",   "assigned code", "badger",   "falcon"),
    ("Vault Summit",    "assigned code", "willow",   "cedar"),
    ("Squad Griffin",   "reports to",    "Arthur",   "Elena"),
    ("Squad Phoenix",   "reports to",    "Rachel",   "Daniel"),
]

K3_DOM_B_FACTS = [
    ("Module Quartz",   "uses",          "WebAssembly"),
    ("Module Cobalt",   "uses",          "Protobuf"),
    ("Module Argon",    "uses",          "Parquet"),
    ("Module Neon",     "uses",          "Brotli"),
    ("Cluster Delta",   "is located in", "Tokyo"),
    ("Cluster Ridge",   "is located in", "Seoul"),
    ("Cluster Valley",  "is located in", "Sydney"),
    ("Cluster Coast",   "is located in", "Oslo"),
]

K3_DOM_C_FACTS = [
    ("Protocol Helix",  "assigned code", "prism"),
    ("Protocol Matrix", "assigned code", "vector"),
    ("Protocol Cipher", "assigned code", "lattice"),
    ("Protocol Signal", "assigned code", "pulse"),
    ("Division Spark",  "reports to",    "Isabel"),
    ("Division Orbit",  "reports to",    "Nathan"),
    ("Division Pulse",  "reports to",    "Celine"),
    ("Division Drift",  "reports to",    "Trevor"),
]


def load_frozen_local(ckpt_path: Path, device: torch.device) -> tuple[LocalAdaptorTransformer, str]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = LocalAdaptorTransformer(**ck["cfg"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, weight_checksum(model)


def encode_fact_and_query(sp: spm.SentencePieceProcessor, subj: str, rel: str, val: str):
    prefix_fact = sp.encode(f" Record: {subj} {rel}")
    val_ids = sp.encode(f" {val}")
    end_ids = sp.encode(".")
    prefix_q = sp.encode(f" Recall: {subj} {rel}")
    return prefix_fact, val_ids, end_ids, prefix_q


# ---------- Static FP32 Cosine-KV Baseline (Non-Strawman for K1) ----------

class StaticCosineKVBaseline:
    """
    Non-strawman static FP32 cosine-similarity KV memory bank (no Tsetlin learning,
    no GateTM restraint, no RouteTM re-ranking, no VetoTM retraction).
    """

    def __init__(self, model: LocalAdaptorTransformer, w_stm: int = 256, top_k: int = 12,
                 beta: float = 1.0, min_cos: float = 0.55, tau_write: float = 2.0):
        self.model = model
        self.w_stm = w_stm
        self.top_k = top_k
        self.beta = beta
        self.min_cos = min_cos
        self.tau_write = tau_write
        self.tapped_layers = model.default_tapped_layers()
        self.tap0 = self.tapped_layers[0]
        self.device = next(model.parameters()).device
        self.d = model.cfg["d"]
        self.cap = 2048
        self.n_keys = 0
        self.Kmat = torch.zeros((self.cap, self.d), device=self.device, dtype=torch.float32)
        self.kvs: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
        self.reset_stm()

    def _append_slot(self, h_vec: torch.Tensor, cap: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        if self.n_keys >= self.cap:
            new_cap = self.cap * 2
            nk = torch.zeros((new_cap, self.d), device=self.device, dtype=torch.float32)
            nk[: self.n_keys] = self.Kmat[: self.n_keys]
            self.Kmat = nk
            self.cap = new_cap
        self.Kmat[self.n_keys] = h_vec
        self.n_keys += 1
        self.kvs.append([(k.clone(), v.clone()) for k, v in cap])

    def reset_stm(self) -> None:
        self.pos = 0
        self.past_kvs = [None] * len(self.model.blocks)
        self.pending_h: torch.Tensor | None = None
        self._h_ema: torch.Tensor | None = None

    @torch.no_grad()
    def step(self, tok_id: int, target_id: int | None = None, learn: bool = True) -> tuple[float, float, int]:
        pos_q = self.pos
        h_tap0, lower_kvs = self.model.forward_lower(tok_id, pos_q, self.past_kvs, self.w_stm, self.tap0)
        h_u = F.normalize(h_tap0[0, 0].float(), dim=-1)
        self._h_ema = h_u if self._h_ema is None else (0.76 * self._h_ema + h_u)
        h_vec = F.normalize(self._h_ema, dim=-1)

        need_cap = self.pending_h is not None
        logits_base, upper_base, caps = self.model.forward_upper(
            h_tap0, pos_q, self.past_kvs, self.w_stm, self.tapped_layers,
            ext_kvs=None, beta_gate=-12.0, capture_pre_rope=need_cap,
        )
        if self.pending_h is not None and len(caps) == len(self.tapped_layers):
            self._append_slot(self.pending_h, caps)
        self.pending_h = None

        # Cosine lookup over stored FP32 vectors
        ext_kvs = None
        if self.n_keys > 0:
            sims = torch.matmul(self.Kmat[: self.n_keys], h_vec)  # [N]
            k = min(self.top_k, self.n_keys)
            vals, idxs = torch.topk(sims, k)
            keep = idxs[vals >= self.min_cos]
            if len(keep) > 0:
                ext_kvs = []
                for ti in range(len(self.tapped_layers)):
                    ks = torch.stack([self.kvs[int(i)][ti][0] for i in keep], dim=1).unsqueeze(0)  # [1,H,k,hd]
                    vs = torch.stack([self.kvs[int(i)][ti][1] for i in keep], dim=1).unsqueeze(0)
                    ext_kvs.append((ks, vs))

        if ext_kvs is not None:
            logits_ad, _, _ = self.model.forward_upper(
                h_tap0, pos_q, self.past_kvs, self.w_stm, self.tapped_layers,
                ext_kvs=ext_kvs, beta_gate=self.beta,
            )
        else:
            logits_ad = logits_base

        self.past_kvs = lower_kvs + upper_base
        self.pos += 1

        nll_b = nll_a = 0.0
        pred_a = int(torch.argmax(logits_ad).item())
        if target_id is not None:
            tgt = torch.tensor([int(target_id)], device=self.device, dtype=torch.long)
            nll_b = float(F.cross_entropy(logits_base.unsqueeze(0).float(), tgt).item())
            nll_a = float(F.cross_entropy(logits_ad.unsqueeze(0).float(), tgt).item())
            if learn and nll_b >= self.tau_write and nll_a >= 1.5:
                self.pending_h = h_vec.clone()
        return nll_b, nll_a, pred_a


# ---------- Optional One-Time Calibrator Fallback Helper ----------

def calibrate_ext_kv_once(
    model: LocalAdaptorTransformer,
    sp: spm.SentencePieceProcessor,
    val_toks: np.ndarray,
    w_stm: int,
    steps: int = 120,
) -> ExtKVCalibrator:
    """
    One-time calibration of tiny identity-residual (W_K^ext, W_V^ext) on disjoint synthetic
    pairs while keeping 100% of the Transformer backbone strictly frozen (requires_grad=False).
    """
    device = next(model.parameters()).device
    tapped = model.default_tapped_layers()
    d = model.cfg["d"]
    cal = ExtKVCalibrator(d, tapped).to(device)
    opt = torch.optim.AdamW(cal.parameters(), lr=3e-3, weight_decay=1e-4)
    rng = random.Random(999)
    cal_subs = ["Item Alpha", "Item Beta", "Item Gamma", "Item Delta", "Item Echo", "Item Nova"]
    cal_vals = ["copper", "silver", "cobalt", "marble", "quartz", "timber"]

    # Collect clean Pre-RoPE (K, V) from disjoint statements and optimize calibrated attention
    for step in range(steps):
        sub = rng.choice(cal_subs)
        val = rng.choice(cal_vals)
        pf, vids, _, pq = encode_fact_and_query(sp, sub, "assigned code", val)
        # Capture clean KV at value token (with no grad)
        with torch.no_grad():
            past = [None] * len(model.blocks)
            pos = 0
            for tid in pf:
                h0, lkv = model.forward_lower(tid, pos, past, w_stm, tapped[0])
                _, ukv, _ = model.forward_upper(h0, pos, past, w_stm, tapped)
                past = lkv + ukv
                pos += 1
            h0, _ = model.forward_lower(vids[0], pos, past, w_stm, tapped[0])
            _, _, cap = model.forward_upper(h0, pos, past, w_stm, tapped, capture_pre_rope=True)
            # Run query prefix up to last token
            past_q = [None] * len(model.blocks)
            pos_q = 0
            for tid in pq[:-1]:
                h0, lkv = model.forward_lower(tid, pos_q, past_q, w_stm, tapped[0])
                _, ukv, _ = model.forward_upper(h0, pos_q, past_q, w_stm, tapped)
                past_q = lkv + ukv
                pos_q += 1
            h_q, _ = model.forward_lower(pq[-1], pos_q, past_q, w_stm, tapped[0])

        # Differentiable upper pass through frozen backbone + trainable cal ONLY
        ext_kvs = [(k.unsqueeze(0).unsqueeze(2), v.unsqueeze(0).unsqueeze(2)) for k, v in cap]
        x = h_q.detach()
        tap_map = {l: i for i, l in enumerate(tapped)}
        projs = cal.layer_dict()
        for l in range(tapped[0], len(model.blocks)):
            ekv = ext_kvs[tap_map[l]] if l in tap_map else None
            eproj = projs.get(l)
            x, _, _ = model.blocks[l].forward_step(
                x, pos_q, model.inv_freq, past_q[l], w_stm,
                ext_kv=ekv, beta_gate=1.5 if l in tap_map else -12.0,
                ext_proj=eproj,
            )
        logits = model.lm_head(model.norm(x))[0, 0]
        loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([vids[0]], device=device))
        opt.zero_grad()
        loss.backward()
        opt.step()
    cal.eval()
    for p in cal.parameters():
        p.requires_grad_(False)
    return cal


# ---------- KILL-TEST K1: Short-Term vs Long-Term Split (16K Token Stream) ----------

def run_k1(
    model: LocalAdaptorTransformer,
    sp: spm.SentencePieceProcessor,
    val_toks: np.ndarray,
    val_bytes: np.ndarray,
    w_stm: int = 256,
    stream_len: int = 16384,
    top_k: int = 12,
) -> dict:
    print("\n" + "=" * 76)
    print(f"  KILL-TEST K1: Short-Term vs. Long-Term Split (Stream={stream_len:,} tok, W_stm={w_stm})")
    print("=" * 76)
    device = next(model.parameters()).device
    d_model = model.cfg["d"]
    n_heads = model.cfg["H"]
    head_dim = d_model // n_heads
    tapped = model.default_tapped_layers()

    # Build 16K stream:
    #   [0 .. ~3500]: 24 unseen facts interleaved with real held-out English prose
    #   [~3500 .. ~13500]: ~10,000 tokens of real held-out English prose (pushes facts 10K-14K behind!)
    #   [~13500 .. end]: 24 fact recall queries interleaved with real prose
    rng = random.Random(2026)
    stream: list[int] = []
    prose_pos = 1000
    fact_positions = []

    def take_prose(n_tok: int) -> list[int]:
        nonlocal prose_pos
        if prose_pos + n_tok >= len(val_toks) - 100:
            prose_pos = 1000
        out = val_toks[prose_pos : prose_pos + n_tok].tolist()
        prose_pos += n_tok
        return out

    stream.extend(take_prose(64))
    for subj, rel, val, _alt in K1_FACTS:
        pf, vids, eids, _ = encode_fact_and_query(sp, subj, rel, val)
        fact_positions.append(len(stream))
        stream.extend(pf)
        stream.extend(vids)
        stream.extend(eids)
        stream.extend(take_prose(110))

    # Huge prose gap so every fact is 9,000 .. 13,500 tokens before its query!
    gap_start = len(stream)
    target_gap = max(2048, stream_len - len(stream) - 1200)
    stream.extend(take_prose(target_gap))
    gap_end = len(stream)

    # Append queries at end of 16K stream; record exact (step_idx, target_tok_id, val_ids)
    query_eval_pts: list[tuple[int, int, str, int]] = []  # (pos_predicting_first_val_tok, first_val_tok, label, dist)
    for fi, (subj, rel, val, _alt) in enumerate(K1_FACTS):
        _, vids, eids, pq = encode_fact_and_query(sp, subj, rel, val)
        stream.extend(pq)
        q_pos = len(stream) - 1  # position of last token of pq, predicting vids[0]!
        dist = q_pos - fact_positions[fi]
        query_eval_pts.append((q_pos, vids[0], f"{subj}->{val}", dist))
        stream.extend(vids)
        stream.extend(eids)
        stream.extend(take_prose(24))

    total_len = len(stream)
    min_dist = min(x[3] for x in query_eval_pts)
    max_dist = max(x[3] for x in query_eval_pts)
    print(f"  Stream built: {total_len:,} tokens | 24 unseen facts buried {min_dist:,}..{max_dist:,} tokens back")

    # (b) Compute TRUE In-Context Ceiling (fact inside model's trained span ~180 tok)
    #     AND Extrapolated Long-Context Ceiling (W_long ~1.5K) for complete honesty!
    in_nlls, in_hits = [], 0
    ceil_nlls, ceil_hits = [], 0
    for fi, (subj, rel, val, _alt) in enumerate(K1_FACTS):
        pf, vids, eids, pq = encode_fact_and_query(sp, subj, rel, val)
        # In-span ceiling: fact + ~150 tok of real prose + query (~180 tok, inside W_stm)
        fp = fact_positions[fi]
        inp_in = stream[fp : fp + 160] + pq
        # Extrapolated W_long ceiling: ~1,400 tok window containing the fact
        ctx = stream[fact_positions[0] : fact_positions[0] + 1400]
        if fp - fact_positions[0] >= 1350:
            ctx = stream[fp - 120 : fp + 1280]
        inp_long = ctx + pq
        with torch.no_grad():
            t = torch.tensor([vids[0]], device=device)
            lg_in = model.forward_seq(torch.tensor([inp_in], device=device))[0, -1]
            in_nlls.append(float(F.cross_entropy(lg_in.unsqueeze(0).float(), t).item()))
            if int(torch.argmax(lg_in).item()) == vids[0]:
                in_hits += 1
            lg = model.forward_seq(torch.tensor([inp_long], device=device))[0, -1]
            ceil_nlls.append(float(F.cross_entropy(lg.unsqueeze(0).float(), t).item()))
            if int(torch.argmax(lg).item()) == vids[0]:
                ceil_hits += 1
    in_nll = float(np.mean(in_nlls))
    in_acc = in_hits / len(K1_FACTS)
    ceil_nll = float(np.mean(ceil_nlls))
    ceil_acc = ceil_hits / len(K1_FACTS)
    print(f"  [Ceiling-InCtx] Frozen TF (~180t in-span) | Fact Top1={in_acc*100:5.1f}% ({in_hits:2d}/24) | Fact NLL={in_nll:.3f}")
    print(f"  [Ceiling-Long ] Frozen TF (~1.5K W_long ) | Fact Top1={ceil_acc*100:5.1f}% ({ceil_hits:2d}/24) | Fact NLL={ceil_nll:.3f}")

    # Helper to run a full streaming pass over the 16K doc for Adaptor-TM variants
    # Note: to keep VM CPU runtime brisk (~15-25s per 16K stream), we process every token cleanly
    # through the sliding-window model!
    tok_bytes_arr = np.fromfile("../m5-1m-showdown/data/tok_bytes.u8", dtype=np.uint8)
    query_map = {pos: (tid, lbl) for pos, tid, lbl, _ in query_eval_pts}
    prose_eval_lo = gap_start + 512
    prose_eval_hi = min(gap_end - 64, prose_eval_lo + 1500)

    def run_adaptor_variant(name: str, use_post_rope_bug: bool = False,
                            calibrator: ExtKVCalibrator | None = None,
                            learn_gate: int = 1, learn_route: int = 1,
                            static_beta: float = 2.5, tau_write: float = 3.0) -> dict:
        t0 = time.perf_counter()
        addr = DriftFreeAddressor(d_model, device=device)
        quant = KVQuantizer(len(tapped), n_heads, head_dim)
        core = AdaptorCoreBridge(quant.slot_bytes, initial_cap=4096, top_k=top_k)
        core.configure(
            learn_gate=learn_gate, learn_route=learn_route, veto_enabled=1,
            static_beta=static_beta, min_pop=12, tau_write=tau_write, conflict_pop=48,
        )
        sess = AdaptorStreamSession(
            model, core, addr, quant, w_stm=w_stm, top_k=top_k,
            use_post_rope_bug=use_post_rope_bug, calibrator=calibrator,
        )

        base_fact_nlls, ad_fact_nlls = [], []
        base_hits, ad_hits = 0, 0
        base_prose_nats = ad_prose_nats = 0.0
        prose_bytes = 0

        # Stream the entire 16K document token-by-token!
        # Wait: running 16K tokens step-by-step in Python takes ~12-18s on CPU.
        # In the middle 10K prose gap, we can advance fast by skipping Base+Adapt double-pass on pure
        # filler after first 1500 prose tokens, OR run the full stream cleanly — let's measure!
        for i in range(total_len - 1):
            tok = stream[i]
            nxt = stream[i + 1]
            in_query = i in query_map
            in_prose_eval = prose_eval_lo <= i < prose_eval_hi
            # During evaluation windows (prose_eval and final query_eval), disable writes/learning
            # on the exact scored query token so evaluation is 100% causal and read-only!
            is_fact_region = i < gap_start + 256
            do_learn = is_fact_region or (gap_start + 256 <= i < prose_eval_lo)

            # Fast-forward deep middle filler beyond W_stm once STM is flushed?
            # NO — run every single token so W_stm and WriteTM are 100% genuine and unapproximated!
            out = sess.step(
                tok, target_id=nxt,
                learn=do_learn,
                adapt_enabled=True,
                probe_when_closed=do_learn,
                probe_beta=3.0,
                score_base=(in_query or in_prose_eval),
            )
            if in_query:
                base_fact_nlls.append(out.nll_base)
                ad_fact_nlls.append(out.nll_adapt)
                if out.top1_pred_base == nxt:
                    base_hits += 1
                if out.top1_pred_adapt == nxt:
                    ad_hits += 1
            elif in_prose_eval:
                base_prose_nats += out.nll_base
                ad_prose_nats += out.nll_adapt
                prose_bytes += int(tok_bytes_arr[nxt])

        dt = time.perf_counter() - t0
        st = core.stats()
        core.close()
        base_bpb = (base_prose_nats / math.log(2.0)) / max(1, prose_bytes)
        ad_bpb = (ad_prose_nats / math.log(2.0)) / max(1, prose_bytes)
        res = {
            "name": name,
            "fact_top1_acc": round(ad_hits / len(K1_FACTS), 4),
            "fact_hits": ad_hits,
            "fact_total": len(K1_FACTS),
            "fact_nll": round(float(np.mean(ad_fact_nlls)), 4),
            "base_fact_top1_acc": round(base_hits / len(K1_FACTS), 4),
            "base_fact_nll": round(float(np.mean(base_fact_nlls)), 4),
            "prose_bpb": round(ad_bpb, 4),
            "base_prose_bpb": round(base_bpb, 4),
            "prose_delta_bpb": round(ad_bpb - base_bpb, 4),
            "slots_written": st["n_slots"],
            "avg_query_us": st["avg_query_us"],
            "wall_s": round(dt, 2),
        }
        print(
            f"  [{name:28s}] Fact Top1={res['fact_top1_acc']*100:5.1f}% ({ad_hits:2d}/24) | "
            f"Fact NLL={res['fact_nll']:.3f} (base {res['base_fact_nll']:.3f}) | "
            f"Prose BPB={res['prose_bpb']:.4f} (d={res['prose_delta_bpb']:+.4f}) | "
            f"slots={st['n_slots']} | {dt:.1f}s",
            flush=True,
        )
        return res

    # Run (d) Adaptor-TM Raw Zero-Shot Pre-RoPE FIRST!
    res_raw = run_adaptor_variant("Adaptor-TM Raw Pre-RoPE", use_post_rope_bug=False, calibrator=None)
    # Run (e) Post-RoPE Bug Ablation
    res_bug = run_adaptor_variant("Ablation: Post-RoPE Bug", use_post_rope_bug=True, calibrator=None)

    # Run (c) Static FP32 Cosine-KV Injection Baseline
    t0 = time.perf_counter()
    cos_bl = StaticCosineKVBaseline(model, w_stm=w_stm, top_k=top_k, beta=2.5, min_cos=0.60, tau_write=3.0)
    cos_fact_nlls, cos_hits = [], 0
    cos_prose_nats, prose_bytes = 0.0, 0
    for i in range(total_len - 1):
        tok, nxt = stream[i], stream[i + 1]
        do_learn = i < prose_eval_lo
        nb, na, pa = cos_bl.step(tok, target_id=nxt, learn=do_learn)
        if i in query_map:
            cos_fact_nlls.append(na)
            if pa == nxt:
                cos_hits += 1
        elif prose_eval_lo <= i < prose_eval_hi:
            cos_prose_nats += na
            prose_bytes += int(tok_bytes_arr[nxt])
    cos_bpb = (cos_prose_nats / math.log(2.0)) / max(1, prose_bytes)
    res_cos = {
        "name": "Static FP32 Cosine-KV",
        "fact_top1_acc": round(cos_hits / len(K1_FACTS), 4),
        "fact_hits": cos_hits,
        "fact_total": len(K1_FACTS),
        "fact_nll": round(float(np.mean(cos_fact_nlls)), 4),
        "prose_bpb": round(cos_bpb, 4),
        "prose_delta_bpb": round(cos_bpb - res_raw["base_prose_bpb"], 4),
        "slots_written": cos_bl.n_keys,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    print(
        f"  [{'Static FP32 Cosine-KV':28s}] Fact Top1={res_cos['fact_top1_acc']*100:5.1f}% ({cos_hits:2d}/24) | "
        f"Fact NLL={res_cos['fact_nll']:.3f} | Prose BPB={res_cos['prose_bpb']:.4f} "
        f"(d={res_cos['prose_delta_bpb']:+.4f}) | slots={cos_bl.n_keys} | {res_cos['wall_s']:.1f}s",
        flush=True,
    )

    # Honest Fallback Check: if raw zero-shot recovered < 75% of in-context ceiling, also test one-time calibration!
    res_cal = None
    best_ceil_acc = max(in_acc, ceil_acc)
    if res_raw["fact_top1_acc"] < best_ceil_acc * 0.75:
        print("  [Fallback Triggered] Raw zero-shot < 75% of ceiling -> testing one-time (W_K^ext, W_V^ext) calibration ...")
        cal = calibrate_ext_kv_once(model, sp, val_toks, w_stm=w_stm, steps=120)
        res_cal = run_adaptor_variant("Adaptor-TM Calibrated KV", use_post_rope_bug=False, calibrator=cal)

    return {
        "stream_len": total_len,
        "w_stm": w_stm,
        "fact_dist_range": [min_dist, max_dist],
        "floor_w_stm": {
            "fact_top1_acc": res_raw["base_fact_top1_acc"],
            "fact_nll": res_raw["base_fact_nll"],
            "prose_bpb": res_raw["base_prose_bpb"],
        },
        "ceiling_in_ctx": {
            "fact_top1_acc": round(in_acc, 4),
            "fact_hits": in_hits,
            "fact_nll": round(in_nll, 4),
        },
        "ceiling_w_long": {
            "fact_top1_acc": round(ceil_acc, 4),
            "fact_hits": ceil_hits,
            "fact_nll": round(ceil_nll, 4),
        },
        "static_cosine_kv": res_cos,
        "adaptor_tm_raw": res_raw,
        "post_rope_bug_ablation": res_bug,
        "adaptor_tm_calibrated": res_cal,
    }


# ---------- KILL-TEST K2: Does Tsetlin Learning Actually Help? ----------

def run_k2(
    model: LocalAdaptorTransformer,
    sp: spm.SentencePieceProcessor,
    val_toks: np.ndarray,
    w_stm: int = 256,
    top_k: int = 12,
) -> dict:
    print("\n" + "=" * 76)
    print("  KILL-TEST K2: Does Tsetlin Learning (GateTM + RouteTM) Actually Help?")
    print("  (Hostile Distractors + Repeated Entity Templates + Clean Prose Guard)")
    print("=" * 76)
    device = next(model.parameters()).device
    d_model = model.cfg["d"]
    n_heads = model.cfg["H"]
    head_dim = d_model // n_heads
    tapped = model.default_tapped_layers()
    tok_bytes_arr = np.fromfile("../m5-1m-showdown/data/tok_bytes.u8", dtype=np.uint8)

    # Hostile setup:
    #   1. Store 24 true facts + 72 noisy distractor slots sharing identical relation templates
    #      AND near-collision templates ("Record: Project Apollo ..." vs "Record: Project Apogee ...")
    #   2. Online adaptation phase: stream 40 calibration query/clean-prose chunks where GateTM & RouteTM
    #      observe 1-bit counterfactual feedback (NLL_adapt vs NLL_base) with ZERO backprop.
    #   3. Strict read-only evaluation (learn=False):
    #      - Buried-fact Recall & NLL (24 true facts, STM flushed!)
    #      - Clean Held-Out Prose BPB (2,000 real English tokens from val_chat.u16 -> false-positive test!)
    distractor_subs = [
        f"Project Sector{i}" for i in range(18)
    ] + [
        f"Analyst Clerk{i}" for i in range(18)
    ] + [
        f"Vault Locker{i}" for i in range(18)
    ] + [
        f"Squad Unit{i}" for i in range(18)
    ]
    distractor_vals = ["Cobalt", "Marble", "Copper", "Velvet", "Quartz", "Amber", "Nickel", "Timber"]

    def eval_mode(label: str, learn_gate: int, learn_route: int, static_beta: float = 1.5,
                  do_online_adapt: bool = True) -> dict:
        addr = DriftFreeAddressor(d_model, device=device)
        quant = KVQuantizer(len(tapped), n_heads, head_dim)
        core = AdaptorCoreBridge(quant.slot_bytes, initial_cap=4096, top_k=top_k)
        core.configure(
            learn_gate=learn_gate, learn_route=learn_route, veto_enabled=1,
            static_beta=static_beta, min_pop=10, tau_write=1.8,
        )
        sess = AdaptorStreamSession(model, core, addr, quant, w_stm=w_stm, top_k=top_k)

        # Phase 1: Ingest 72 distractors + 24 true facts interleaved with prose
        rng = random.Random(777)
        prose_off = 25000
        # Write 72 distractor facts first
        for di, ds in enumerate(distractor_subs):
            rel = ["uses", "is located in", "assigned code", "reports to"][di // 18]
            dv = distractor_vals[di % len(distractor_vals)]
            pf, vids, eids, _ = encode_fact_and_query(sp, ds, rel, dv)
            chunk = pf + vids + eids + val_toks[prose_off : prose_off + 20].tolist()
            prose_off += 20
            for j in range(len(chunk) - 1):
                sess.step(chunk[j], target_id=chunk[j + 1], learn=True, adapt_enabled=True)

        # Write 24 true facts + some random prose noise slots
        for subj, rel, val, _ in K1_FACTS:
            pf, vids, eids, _ = encode_fact_and_query(sp, subj, rel, val)
            chunk = pf + vids + eids + val_toks[prose_off : prose_off + 30].tolist()
            prose_off += 30
            for j in range(len(chunk) - 1):
                sess.step(chunk[j], target_id=chunk[j + 1], learn=True, adapt_enabled=True)

        # Phase 2: Online 1-bit counterfactual learning pass (ONLY when do_online_adapt=True)
        # Uses ONLY the first 12 facts + 1,000 tokens of prose (held-out split: facts 12..23 +
        # fresh 1,500 tokens of prose are NEVER seen during Phase 2!)
        if do_online_adapt:
            for round_idx in range(2):
                # Interleave clean prose (teaches GateTM restraint!) and calibration queries (facts 0..11)
                sess.reset_stm()
                cal_prose = val_toks[50000 + round_idx * 600 : 50000 + (round_idx + 1) * 600].tolist()
                for j in range(len(cal_prose) - 1):
                    sess.step(cal_prose[j], target_id=cal_prose[j + 1], learn=True, adapt_enabled=True,
                              probe_when_closed=True, probe_beta=3.0)
                for subj, rel, val, _ in K1_FACTS[:12]:
                    sess.reset_stm()
                    _, vids, eids, pq = encode_fact_and_query(sp, subj, rel, val)
                    seq = pq + vids + eids
                    for j in range(len(seq) - 1):
                        sess.step(seq[j], target_id=seq[j + 1], learn=True, adapt_enabled=True,
                                  probe_when_closed=True, probe_beta=3.0)

        # Phase 3: STRICT READ-ONLY EVAL (learn=False) on:
        #   (A) Held-out 12 unseen queries (K1_FACTS[12:24]) + all 24 queries (STM flushed!)
        #   (B) Fresh 1,500-token clean held-out English prose (val_toks[80000:81500])
        heldout_nlls, heldout_hits = [], 0
        all_nlls, all_hits = [], 0
        gate_open_on_facts = 0
        for fi, (subj, rel, val, _) in enumerate(K1_FACTS):
            sess.reset_stm()
            _, vids, _, pq = encode_fact_and_query(sp, subj, rel, val)
            for j in range(len(pq) - 1):
                sess.step(pq[j], target_id=None, learn=False, adapt_enabled=True)
            out = sess.step(pq[-1], target_id=vids[0], learn=False, adapt_enabled=True)
            if out.beta_gate > -11.5:
                gate_open_on_facts += 1
            all_nlls.append(out.nll_adapt)
            if out.top1_pred_adapt == vids[0]:
                all_hits += 1
            if fi >= 12:
                heldout_nlls.append(out.nll_adapt)
                if out.top1_pred_adapt == vids[0]:
                    heldout_hits += 1

        # Clean prose false-positive spike check
        sess.reset_stm()
        eval_prose = val_toks[80000:81500].tolist()
        base_nats = ad_nats = 0.0
        p_bytes = 0
        gate_open_on_prose = 0
        spikes = 0
        for j in range(len(eval_prose) - 1):
            out = sess.step(eval_prose[j], target_id=eval_prose[j + 1], learn=False, adapt_enabled=True)
            # Also compute exact base_nats when GateTM opened (when closed, nll_adapt == nll_base!)
            if j >= 32:
                nb = out.nll_base if out.nll_base > 0 else out.nll_adapt
                if out.beta_gate > -11.5:
                    gate_open_on_prose += 1
                ad_nats += out.nll_adapt
                p_bytes += int(tok_bytes_arr[eval_prose[j + 1]])
                if out.nll_adapt - nb > 0.25:
                    spikes += 1

        # Exact base prose BPB (adapt_enabled=False) for exact delta comparison
        sess.reset_stm()
        for j in range(len(eval_prose) - 1):
            out_b = sess.step(eval_prose[j], target_id=eval_prose[j + 1], learn=False, adapt_enabled=False)
            if j >= 32:
                base_nats += out_b.nll_base

        base_bpb = (base_nats / math.log(2.0)) / max(1, p_bytes)
        ad_bpb = (ad_nats / math.log(2.0)) / max(1, p_bytes)
        st = core.stats()
        core.close()

        res = {
            "label": label,
            "heldout_fact_acc": round(heldout_hits / 12.0, 4),
            "heldout_fact_nll": round(float(np.mean(heldout_nlls)), 4),
            "all_fact_acc": round(all_hits / 24.0, 4),
            "all_fact_nll": round(float(np.mean(all_nlls)), 4),
            "clean_prose_bpb": round(ad_bpb, 4),
            "base_prose_bpb": round(base_bpb, 4),
            "prose_fp_delta_bpb": round(ad_bpb - base_bpb, 4),
            "gate_open_facts_pct": round(100.0 * gate_open_on_facts / 24.0, 1),
            "gate_open_prose_pct": round(100.0 * gate_open_on_prose / max(1, len(eval_prose) - 33), 1),
            "slots": st["n_slots"],
        }
        print(
            f"  [{label:30s}] HeldOut Acc={res['heldout_fact_acc']*100:5.1f}% NLL={res['heldout_fact_nll']:.3f} | "
            f"All24 Acc={res['all_fact_acc']*100:5.1f}% | "
            f"CleanProse dBPB={res['prose_fp_delta_bpb']:+.4f} "
            f"(open: facts={res['gate_open_facts_pct']:4.1f}% prose={res['gate_open_prose_pct']:4.1f}%)",
            flush=True,
        )
        return res

    static_b0  = eval_mode("Static vpopcntq (beta=0.0)",  learn_gate=0, learn_route=0, static_beta=0.0, do_online_adapt=False)
    static_b15 = eval_mode("Static vpopcntq (beta=+1.5)", learn_gate=0, learn_route=0, static_beta=1.5, do_online_adapt=False)
    static_b30 = eval_mode("Static vpopcntq (beta=+3.0)", learn_gate=0, learn_route=0, static_beta=3.0, do_online_adapt=False)
    learned    = eval_mode("Adaptor-TM (GateTM+RouteTM ON)", learn_gate=1, learn_route=1, static_beta=1.5, do_online_adapt=True)

    return {
        "static_beta_0": static_b0,
        "static_beta_1_5": static_b15,
        "static_beta_3_0": static_b30,
        "adaptor_tm_learned": learned,
    }


# ---------- KILL-TEST K3: Continual Adaptation (A -> B -> C) + April->Dec Fact Reversals ----------

class LoRALinear(nn.Module):
    """Standard rank-r LoRA wrapper for the K3 baseline comparison."""
    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 8.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        self.r = r
        self.scale = alpha / float(r)
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) * 0.02)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scale


def run_k3(
    model: LocalAdaptorTransformer,
    sp: spm.SentencePieceProcessor,
    val_toks: np.ndarray,
    domA_toks: np.ndarray,
    domB_toks: np.ndarray,
    w_stm: int = 256,
    top_k: int = 12,
) -> dict:
    print("\n" + "=" * 76)
    print("  KILL-TEST K3: Continual Adaptation (A -> B -> C) + April->Dec Fact Reversals")
    print("  (Zero Replay, Zero Base-Weight Updates vs. Standard LoRA & Static kNN-KV)")
    print("=" * 76)
    device = next(model.parameters()).device
    d_model = model.cfg["d"]
    n_heads = model.cfg["H"]
    head_dim = d_model // n_heads
    tapped = model.default_tapped_layers()
    tok_bytes_arr = np.fromfile("../m5-1m-showdown/data/tok_bytes.u8", dtype=np.uint8)

    # Anchor held-out eval slice (to measure EXACT base-model forgetting!)
    anchor_toks = val_toks[120000:122000]

    @torch.no_grad()
    def eval_model_bpb(m: LocalAdaptorTransformer, toks: np.ndarray) -> float:
        m.eval()
        tot_nats = 0.0
        tot_bytes = 0
        for s in range(0, len(toks) - 1, w_stm):
            ch = toks[s : min(len(toks), s + w_stm + 1)]
            if len(ch) < 4:
                continue
            t = torch.from_numpy(ch.astype(np.int64)).unsqueeze(0).to(device)
            lg = m.forward_seq(t[:, :-1])
            ls = F.cross_entropy(lg[0].float(), t[0, 1:], reduction="sum")
            tot_nats += float(ls.item())
            tot_bytes += int(tok_bytes_arr[ch[1:]].sum())
        return (tot_nats / math.log(2.0)) / max(1, tot_bytes)

    base_anchor_bpb = eval_model_bpb(model, anchor_toks)
    print(f"  Frozen Base Anchor BPB (val_chat): {base_anchor_bpb:.4f}")

    # Build sequential domain streams (Domain A = Chat + April facts, Domain B = Tech Q&A + July facts,
    # Domain C = Spec Prose + December superseding reversals + New Dec facts)
    def build_dom_seq(prose: np.ndarray, facts: list[tuple[str, str, str]], prose_per: int = 45) -> list[int]:
        out: list[int] = []
        off = 0
        for s, r, v in facts:
            pf, vids, eids, _ = encode_fact_and_query(sp, s, r, v)
            out.extend(pf + vids + eids)
            out.extend(prose[off : off + prose_per].tolist())
            off += prose_per
        return out

    april_facts = [(s, r, old_v) for s, r, old_v, _ in K3_APRIL_TO_DEC]
    dec_reversals = [(s, r, new_v) for s, r, _, new_v in K3_APRIL_TO_DEC]

    # --- (a) Standard LoRA Fine-Tuning Baseline (r=4, AdamW, Zero Replay, A -> B -> C) ---
    t0_lora = time.perf_counter()
    lora_model = copy.deepcopy(model)
    for l in tapped:
        lora_model.blocks[l].attn.qkv = LoRALinear(lora_model.blocks[l].attn.qkv, r=4, alpha=8.0)
        lora_model.blocks[l].attn.o_proj = LoRALinear(lora_model.blocks[l].attn.o_proj, r=4, alpha=8.0)
    lora_params = [p for p in lora_model.parameters() if p.requires_grad]
    opt_lora = torch.optim.AdamW(lora_params, lr=4e-3)

    def lora_train_domain(facts_list, prose_arr, epochs=35):
        lora_model.train()
        # Train on facts + domain prose sequentially (zero replay of previous domains!)
        seqs = []
        for s, r, v in facts_list:
            pf, vids, eids, pq = encode_fact_and_query(sp, s, r, v)
            seqs.append((pf + vids + eids, len(pf) - 1))
            seqs.append((pq + vids + eids, len(pq) - 1))
        for ep in range(epochs):
            p_off = (ep * 128) % (len(prose_arr) - 256)
            p_t = torch.from_numpy(prose_arr[p_off : p_off + 256].astype(np.int64)).unsqueeze(0).to(device)
            lg = lora_model.forward_seq(p_t[:, :-1])
            loss = F.cross_entropy(lg.reshape(-1, 2048), p_t[:, 1:].reshape(-1))
            f_loss = 0.0
            for sq, ans_pos in seqs:
                st = torch.tensor([sq], device=device, dtype=torch.long)
                lgs = lora_model.forward_seq(st[:, :-1])
                all_l = F.cross_entropy(lgs.reshape(-1, 2048), st[:, 1:].reshape(-1))
                ans_l = F.cross_entropy(lgs[0, ans_pos : ans_pos + 1], st[0, ans_pos + 1 : ans_pos + 2])
                f_loss = f_loss + 0.3 * all_l + 0.7 * ans_l
            tot_loss = 0.25 * loss + 0.75 * (f_loss / len(seqs))
            opt_lora.zero_grad()
            tot_loss.backward()
            opt_lora.step()

    lora_train_domain(april_facts, domA_toks, epochs=35)
    lora_train_domain(K3_DOM_B_FACTS, domB_toks, epochs=35)
    lora_train_domain(dec_reversals + K3_DOM_C_FACTS, val_toks[150000:170000], epochs=35)
    lora_time = time.perf_counter() - t0_lora

    lora_anchor_bpb = eval_model_bpb(lora_model, anchor_toks)
    lora_domB_hits = lora_domC_hits = lora_dec_hits = lora_stale_hits = 0
    with torch.no_grad():
        lora_model.eval()
        for s, r, old_v, new_v in K3_APRIL_TO_DEC:
            _, old_ids, _, pq = encode_fact_and_query(sp, s, r, old_v)
            _, new_ids, _, _ = encode_fact_and_query(sp, s, r, new_v)
            lg = lora_model.forward_seq(torch.tensor([pq], device=device))[0, -1]
            p = int(torch.argmax(lg).item())
            if p == new_ids[0]:
                lora_dec_hits += 1
            elif p == old_ids[0]:
                lora_stale_hits += 1
        for s, r, v in K3_DOM_B_FACTS:
            _, vids, _, pq = encode_fact_and_query(sp, s, r, v)
            if int(torch.argmax(lora_model.forward_seq(torch.tensor([pq], device=device))[0, -1]).item()) == vids[0]:
                lora_domB_hits += 1
        for s, r, v in K3_DOM_C_FACTS:
            _, vids, _, pq = encode_fact_and_query(sp, s, r, v)
            if int(torch.argmax(lora_model.forward_seq(torch.tensor([pq], device=device))[0, -1]).item()) == vids[0]:
                lora_domC_hits += 1

    res_lora = {
        "name": "Standard LoRA (r=4, Zero Replay)",
        "base_anchor_forgetting_bpb": round(lora_anchor_bpb - base_anchor_bpb, 4),
        "dec_updated_acc": round(lora_dec_hits / len(K3_APRIL_TO_DEC), 4),
        "stale_april_poison_rate": round(lora_stale_hits / len(K3_APRIL_TO_DEC), 4),
        "domB_retention_acc": round(lora_domB_hits / len(K3_DOM_B_FACTS), 4),
        "domC_acc": round(lora_domC_hits / len(K3_DOM_C_FACTS), 4),
        "wall_s": round(lora_time, 2),
    }
    print(
        f"  [{res_lora['name']:34s}] BaseForget={res_lora['base_anchor_forgetting_bpb']:+.4f} BPB | "
        f"DecTruth={res_lora['dec_updated_acc']*100:5.1f}% | StalePoison={res_lora['stale_april_poison_rate']*100:4.1f}% | "
        f"DomB_Ret={res_lora['domB_retention_acc']*100:5.1f}% | DomC={res_lora['domC_acc']*100:5.1f}% | {lora_time:.1f}s",
        flush=True,
    )

    # --- Helper for Static kNN-KV (no veto) & Adaptor-TM (Neural VetoTM + Tagged VetoTM) ---
    def run_kv_continual(label: str, veto_enabled: int, use_entity_tags: bool,
                         learn_gate: int, learn_route: int) -> dict:
        t0 = time.perf_counter()
        addr = DriftFreeAddressor(d_model, device=device)
        quant = KVQuantizer(len(tapped), n_heads, head_dim)
        core = AdaptorCoreBridge(quant.slot_bytes, initial_cap=4096, top_k=top_k)
        core.configure(
            learn_gate=learn_gate, learn_route=learn_route, veto_enabled=veto_enabled,
            static_beta=2.5, min_pop=12, tau_write=2.5,
            conflict_pop=48, conflict_harm=0.5, session_id=1,
        )
        sess = AdaptorStreamSession(model, core, addr, quant, w_stm=w_stm, top_k=top_k)

        def ingest_domain(session_id: int, facts_list, prose_arr):
            core.set_session(session_id)
            sess.reset_stm()
            off = 0
            for s, r, v in facts_list:
                pf, vids, eids, _ = encode_fact_and_query(sp, s, r, v)
                eh = fnv1a_32(s) if use_entity_tags else 0
                rh = fnv1a_32(r) if use_entity_tags else 0
                # Stream fact tokens; tag the token predicting the value with (eh, rh) when tagged
                seq = pf + vids + eids
                for j in range(len(seq) - 1):
                    is_val_pred = (j == len(pf) - 1)
                    sess.step(
                        seq[j], target_id=seq[j + 1], learn=True, adapt_enabled=True,
                        entity_hash=eh if is_val_pred else 0,
                        rel_hash=rh if is_val_pred else 0,
                        probe_when_closed=True, probe_beta=3.0,
                    )
                # Stream domain prose between facts
                p_ch = prose_arr[off : off + 40].tolist()
                off += 40
                for j in range(len(p_ch) - 1):
                    sess.step(p_ch[j], target_id=p_ch[j + 1], learn=True, adapt_enabled=True,
                              probe_when_closed=True, probe_beta=3.0)

        # Sequential A -> B -> C (ZERO REPLAY!)
        ingest_domain(1, april_facts, domA_toks)
        ingest_domain(2, K3_DOM_B_FACTS, domB_toks)
        ingest_domain(3, dec_reversals + K3_DOM_C_FACTS, val_toks[150000:170000])
        wall = time.perf_counter() - t0

        # Evaluate read-only (STM flushed!)
        dec_hits = stale_hits = domB_hits = domC_hits = 0
        for s, r, old_v, new_v in K3_APRIL_TO_DEC:
            sess.reset_stm()
            _, old_ids, _, pq = encode_fact_and_query(sp, s, r, old_v)
            _, new_ids, _, _ = encode_fact_and_query(sp, s, r, new_v)
            for j in range(len(pq) - 1):
                sess.step(pq[j], target_id=None, learn=False, adapt_enabled=True)
            out = sess.step(pq[-1], target_id=new_ids[0], learn=False, adapt_enabled=True)
            if out.top1_pred_adapt == new_ids[0]:
                dec_hits += 1
            elif out.top1_pred_adapt == old_ids[0]:
                stale_hits += 1

        for s, r, v in K3_DOM_B_FACTS:
            sess.reset_stm()
            _, vids, _, pq = encode_fact_and_query(sp, s, r, v)
            for j in range(len(pq) - 1):
                sess.step(pq[j], target_id=None, learn=False, adapt_enabled=True)
            out = sess.step(pq[-1], target_id=vids[0], learn=False, adapt_enabled=True)
            if out.top1_pred_adapt == vids[0]:
                domB_hits += 1

        for s, r, v in K3_DOM_C_FACTS:
            sess.reset_stm()
            _, vids, _, pq = encode_fact_and_query(sp, s, r, v)
            for j in range(len(pq) - 1):
                sess.step(pq[j], target_id=None, learn=False, adapt_enabled=True)
            out = sess.step(pq[-1], target_id=vids[0], learn=False, adapt_enabled=True)
            if out.top1_pred_adapt == vids[0]:
                domC_hits += 1

        # Exact base-model anchor BPB check (0.0000 guaranteed because backbone is frozen!)
        after_anchor_bpb = eval_model_bpb(model, anchor_toks)
        st = core.stats()
        core.close()

        res = {
            "name": label,
            "base_anchor_forgetting_bpb": round(after_anchor_bpb - base_anchor_bpb, 6),
            "dec_updated_acc": round(dec_hits / len(K3_APRIL_TO_DEC), 4),
            "stale_april_poison_rate": round(stale_hits / len(K3_APRIL_TO_DEC), 4),
            "domB_retention_acc": round(domB_hits / len(K3_DOM_B_FACTS), 4),
            "domC_acc": round(domC_hits / len(K3_DOM_C_FACTS), 4),
            "retracted_slots": st["n_retracted"],
            "active_slots": st["n_active"],
            "wall_s": round(wall, 2),
        }
        print(
            f"  [{label:34s}] BaseForget={res['base_anchor_forgetting_bpb']:+.4f} BPB | "
            f"DecTruth={res['dec_updated_acc']*100:5.1f}% | StalePoison={res['stale_april_poison_rate']*100:4.1f}% | "
            f"DomB_Ret={res['domB_retention_acc']*100:5.1f}% | DomC={res['domC_acc']*100:5.1f}% | "
            f"vetoed={st['n_retracted']} | {wall:.1f}s",
            flush=True,
        )
        return res

    res_static_knn = run_kv_continual("Static kNN-KV (No Retraction)",    veto_enabled=0, use_entity_tags=False, learn_gate=0, learn_route=0)
    res_neural_veto = run_kv_continual("Adaptor-TM Pure Neural VetoTM",   veto_enabled=1, use_entity_tags=False, learn_gate=1, learn_route=1)
    res_tagged_veto = run_kv_continual("Adaptor-TM Entity-Tagged VetoTM", veto_enabled=1, use_entity_tags=True,  learn_gate=1, learn_route=1)

    return {
        "base_anchor_bpb": round(base_anchor_bpb, 4),
        "lora_baseline": res_lora,
        "static_knn_no_retract": res_static_knn,
        "adaptor_tm_neural_veto": res_neural_veto,
        "adaptor_tm_tagged_veto": res_tagged_veto,
    }


# ---------- KILL-TEST K4: Indefinite Growth Latency (1K -> 100K -> 1M Slots vs Long-Context TF) ----------

def run_k4(model: LocalAdaptorTransformer, w_stm: int = 256, top_k: int = 12) -> dict:
    print("\n" + "=" * 76)
    print(f"  KILL-TEST K4: Indefinite Growth Latency (1K -> 100K -> 1M Slots, W_stm={w_stm}, k={top_k})")
    print("=" * 76)
    device = next(model.parameters()).device
    d_model = model.cfg["d"]
    n_heads = model.cfg["H"]
    head_dim = d_model // n_heads
    tapped = model.default_tapped_layers()

    # 1. Benchmark full Long-Context Transformer 1-token decode across W = 256, 2048, 4096, 8192, 16384
    tf_bench = {}
    for W in [256, 2048, 4096, 8192, 16384]:
        # Build synthetic past KV cache of length W on backbone
        past_kvs = [
            (torch.randn(1, n_heads, W, head_dim, device=device),
             torch.randn(1, n_heads, W, head_dim, device=device))
            for _ in range(len(model.blocks))
        ]
        kv_mib = (len(model.blocks) * 2 * n_heads * W * head_dim * 4) / (1024.0 * 1024.0)
        n_rep = 20 if W >= 8192 else 40
        # Warmup
        for _ in range(3):
            h0, _ = model.forward_lower(42, W, past_kvs, W + 1, tapped[0])
            model.forward_upper(h0, W, past_kvs, W + 1, tapped)
        t0 = time.perf_counter()
        for _ in range(n_rep):
            h0, _ = model.forward_lower(42, W, past_kvs, W + 1, tapped[0])
            model.forward_upper(h0, W, past_kvs, W + 1, tapped)
        ms = (time.perf_counter() - t0) * 1000.0 / n_rep
        tf_bench[str(W)] = {"step_ms": round(ms, 3), "backbone_kv_mib": round(kv_mib, 2)}
        print(f"  [Long-Ctx TF] W={W:5d} | decode={ms:7.3f} ms/tok | backbone KV RAM={kv_mib:6.2f} MiB", flush=True)

    # 2. Benchmark Adaptor-TM end-to-end (Addressor + C99 vpopcntq/RouteTM/GateTM + INT8 unpack + W_stm+k TF)
    addr = DriftFreeAddressor(d_model, device=device)
    quant = KVQuantizer(len(tapped), n_heads, head_dim)
    core = AdaptorCoreBridge(quant.slot_bytes, initial_cap=1024, top_k=top_k)
    core.configure(learn_gate=1, learn_route=1, static_beta=1.5, min_pop=10)

    # Fixed flat W_stm backbone KV cache!
    flat_past = [
        (torch.randn(1, n_heads, w_stm, head_dim, device=device),
         torch.randn(1, n_heads, w_stm, head_dim, device=device))
        for _ in range(len(model.blocks))
    ]
    flat_kv_mib = (len(model.blocks) * 2 * n_heads * w_stm * head_dim * 4) / (1024.0 * 1024.0)
    rng = np.random.default_rng(12345)
    dummy_kv = np.zeros(quant.slot_bytes, dtype=np.uint8)
    probe_h = torch.randn(d_model, device=device)
    needle_b = addr.encode(probe_h)
    core.write(needle_b, dummy_kv)
    cur = 1

    # Fast batch-generate random 64-of-1024 uint64[16] keys to fill up to 100K / 1M slots cleanly
    adapt_bench = {}
    for target in [1000, 10000, 100000, 1000000]:
        # Fill arena using random sparse bitboards (4 random words x 16 bits each ~ 64 bits)
        batch = target - cur
        if batch > 0:
            # Vectorized generation of ~64-bit sparse masks in chunks of 10k
            rem = batch
            while rem > 0:
                ch = min(rem, 10000)
                # Pick 64 random bit indices in [0..1023] per slot via fast bitwise shifts
                bits = rng.integers(0, 1024, size=(ch, 64), dtype=np.uint32)
                keys = np.zeros((ch, 16), dtype=np.uint64)
                rows = np.arange(ch)[:, None]
                np.bitwise_or.at(keys, (rows, bits >> 6), np.uint64(1) << (bits & 63).astype(np.uint64))
                for r in range(ch):
                    core.write(keys[r], dummy_kv)
                rem -= ch
            cur = target

        # Measure pure C99 lookup+gather AND full end-to-end step (flat W_stm + Top-k!)
        n_q = 20 if target >= 1000000 else (40 if target >= 100000 else 80)
        # Warmup
        for _ in range(3):
            ret_ids, _, delta_np, raw_kv, beta, _ = core.query(needle_b, top_k=top_k)
        t_c0 = time.perf_counter()
        for _ in range(n_q):
            ret_ids, _, delta_np, raw_kv, beta, _ = core.query(needle_b, top_k=top_k)
        c_ms = (time.perf_counter() - t_c0) * 1000.0 / n_q

        t_e0 = time.perf_counter()
        for _ in range(n_q):
            h0, _ = model.forward_lower(42, w_stm, flat_past, w_stm + 1, tapped[0])
            b_q = addr.encode(h0[0, 0])
            ret_ids, _, delta_np, raw_kv, beta, _ = core.query(needle_b, top_k=top_k)
            ekvs = quant.unpack_batch(raw_kv, len(ret_ids), device=device)
            dt = torch.from_numpy(delta_np)
            model.forward_upper(h0, w_stm, flat_past, w_stm + 1, tapped, ext_kvs=ekvs, beta_gate=1.0, delta_slot=dt)
        e2e_ms = (time.perf_counter() - t_e0) * 1000.0 / n_q

        st = core.stats()
        adapt_bench[str(target)] = {
            "cpu_lookup_ms": round(c_ms, 3),
            "e2e_step_ms": round(e2e_ms, 3),
            "flat_backbone_kv_mib": round(flat_kv_mib, 2),
            "hot_index_mib": round(st["key_index_bytes"] / (1024.0 * 1024.0), 2),
            "cpu_arena_mib": round(st["total_arena_bytes"] / (1024.0 * 1024.0), 2),
        }
        print(
            f"  [Adaptor-TM ] slots={target:7d} | CPU lookup={c_ms:6.3f} ms | "
            f"E2E step={e2e_ms:6.3f} ms | Backbone KV={flat_kv_mib:.2f} MiB (FLAT!) | "
            f"CPU RAM={adapt_bench[str(target)]['cpu_arena_mib']:6.2f} MiB "
            f"(hot idx={adapt_bench[str(target)]['hot_index_mib']:.2f} MiB)",
            flush=True,
        )

    core.close()
    return {"long_ctx_tf": tf_bench, "adaptor_tm": adapt_bench}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/frozen_tf_1m.pt")
    ap.add_argument("--data-dir", default="../m5-1m-showdown/data")
    ap.add_argument("--w-stm", type=int, default=256)
    ap.add_argument("--k1-len", type=int, default=16384)
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--tests", default="k1,k2,k3,k4")
    ap.add_argument("--out", default="results/stage1_killtests.json")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    sp = spm.SentencePieceProcessor(model_file=str(data_dir / "spm_chat2048.model"))
    val_toks = np.fromfile(data_dir / "val_chat.u16", dtype=np.uint16)
    val_bytes = np.fromfile(data_dir / "val_chat_bytes.u8", dtype=np.uint8)
    domA_toks = np.fromfile(data_dir / "cont_domA_train.u16", dtype=np.uint16)
    domB_toks = np.fromfile(data_dir / "cont_domB_train.u16", dtype=np.uint16)

    model, sha_before = load_frozen_local(Path(args.ckpt), device)
    print(f"[Adaptor-TM Stage-1 Kill-Tests] device={device} params={model.count_params():,} sha256_before={sha_before[:16]}")

    want = {x.strip().lower() for x in args.tests.split(",")}
    report: dict = {"sha256_before": sha_before, "w_stm": args.w_stm, "top_k": args.top_k}

    if "k1" in want:
        report["K1"] = run_k1(model, sp, val_toks, val_bytes, w_stm=args.w_stm, stream_len=args.k1_len, top_k=args.top_k)
    if "k2" in want:
        report["K2"] = run_k2(model, sp, val_toks, w_stm=args.w_stm, top_k=args.top_k)
    if "k3" in want:
        report["K3"] = run_k3(model, sp, val_toks, domA_toks, domB_toks, w_stm=args.w_stm, top_k=args.top_k)
    if "k4" in want:
        report["K4"] = run_k4(model, w_stm=args.w_stm, top_k=args.top_k)

    sha_after = weight_checksum(model)
    report["sha256_after"] = sha_after
    report["backbone_100pct_frozen"] = (sha_before == sha_after)
    assert sha_before == sha_after, "FATAL: Frozen backbone weights were modified!"
    print(f"\n[Integrity Audit] sha256_before == sha256_after ({sha_after[:16]}) -> 100% FROZEN VERIFIED!")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved full Stage-1 kill-test report -> {out_path}")


if __name__ == "__main__":
    main()
