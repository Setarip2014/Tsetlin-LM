#!/usr/bin/env python3
"""
qwen25_acid_test.py — Real Production-LLM Acid Test for Adaptor-TM on 100%-Frozen Qwen/Qwen2.5-0.5B
                      (494M params, L=24, d=896, GQA 14Q / 2KV heads, RoPE theta=1,000,000)

Runs strictly hardware-independent falsification tests on a real pretrained GQA Transformer:
  Phase 0: Layer-Tap Induction Head Sweep across Qwen2.5-0.5B's 24 layers (finding optimal raw Pre-RoPE taps).
  Phase 1 (Q-K1): 2,048-Token Buried Unseen Facts (W_stm=256) vs. Frozen Floor, In-Span Gold Ceiling,
                  Post-RoPE Bug Ablation, and Static FP32 Cosine-KV, with real greedy English generations.
  Phase 2 (Q-K2): Hostile Near-Collision Distractors + Clean Prose Restraint (GateTM + RouteTM ON vs Static).
  Phase 3 (Q-K3): Sequential April -> July (Dom B) -> December Fact Reversals (Zero Replay)
                  comparing Static kNN-KV vs Pure Schema-Free Neural VetoTM vs Entity-Tagged VetoTM,
                  plus cross-session "ADT1" binary snapshot save/reload verification.

100% Frozen Backbone Guarantee:
  Verifies exact SHA-256 weight checksum before and after the entire suite.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from adaptor_bridge import fnv1a_32
from backbone_hooks import HFAdaptorSession, detect_induction_layers, weight_checksum


# ---------- Strictly Unseen Fictional Facts (Zero Pretraining Memorization) ----------

QK1_FACTS = [
    ("Project Kestrel",   "uses database",  "DuckDB"),
    ("Analyst Marisol",   "lives in",       "Reykjavik"),
    ("Vault Calypso",     "assigned code",  "terracotta"),
    ("Squad Torrens",     "reports to",     "Nadia"),
    ("Facility Halcyon",  "runs on",        "FreeBSD"),
    ("Cluster Verbena",   "located in",     "Ljubljana"),
    ("Station Orpheus",   "stores logs in", "ClickHouse"),
    ("Beacon Sycamore",   "assigned code",  "obsidian"),
    ("Division Albatross","reports to",     "Kenji"),
    ("Server Coriander",  "uses protocol",  "WireGuard"),
    ("Archive Bramble",   "located in",     "Tallinn"),
    ("Module Cypress",    "written in",     "Zig"),
]

# Hostile near-collision distractors sharing identical templates & prefixes for Q-K2
QK2_DISTRACTORS = [
    ("Project Sparrow",   "uses database",  "MySQL"),
    ("Project Falcon",    "uses database",  "Oracle"),
    ("Project Osprey",    "uses database",  "MariaDB"),
    ("Analyst Camila",    "lives in",       "Lisbon"),
    ("Analyst Valeria",   "lives in",       "Prague"),
    ("Analyst Luciana",   "lives in",       "Vienna"),
    ("Vault Artemis",     "assigned code",  "cobalt"),
    ("Vault Minerva",     "assigned code",  "saffron"),
    ("Vault Demeter",     "assigned code",  "emerald"),
    ("Squad Caldera",     "reports to",     "Tomas"),
    ("Squad Meridian",    "reports to",     "Sonia"),
    ("Squad Solstice",    "reports to",     "Victor"),
    ("Facility Zephyr",   "runs on",        "Debian"),
    ("Facility Borealis", "runs on",        "Fedora"),
    ("Facility Pelagic",  "runs on",        "Alpine"),
    ("Cluster Lavender",  "located in",     "Graz"),
    ("Cluster Juniper",   "located in",     "Basel"),
    ("Cluster Marigold",  "located in",     "Ghent"),
    ("Station Hermes",    "stores logs in", "Elastic"),
    ("Station Apollo",    "stores logs in", "InfluxDB"),
    ("Station Theseus",   "stores logs in", "Loki"),
    ("Beacon Redwood",    "assigned code",  "granite"),
    ("Beacon Hemlock",    "assigned code",  "amber"),
    ("Beacon Chestnut",   "assigned code",  "quartz"),
    ("Division Petrel",   "reports to",     "Hana"),
    ("Division Fulmar",   "reports to",     "Marco"),
    ("Division Gannet",   "reports to",     "Claire"),
    ("Server Cardamom",   "uses protocol",  "QUIC"),
    ("Server Turmeric",   "uses protocol",  "gRPC"),
    ("Server Cinnamon",   "uses protocol",  "MQTT"),
    ("Archive Thistle",   "located in",     "Riga"),
    ("Archive Heather",   "located in",     "Vilnius"),
    ("Archive Nettle",    "located in",     "Tartu"),
    ("Module Sequoia",    "written in",     "Rust"),
    ("Module Juniper",    "written in",     "OCaml"),
    ("Module Chestnut",   "written in",     "Elixir"),
]

# Q-K3: April -> December fact reversals + Domain B retention + Domain C new facts
QK3_APRIL_TO_DEC = [
    ("Project Apollo",    "uses database",  "PostgreSQL", "SQLite"),
    ("Analyst Maya",      "lives in",       "Seattle",    "Denver"),
    ("Vault Horizon",     "assigned code",  "badger",     "falcon"),
    ("Squad Griffin",     "reports to",     "Arthur",     "Elena"),
    ("Facility Nimbus",   "runs on",        "Ubuntu",     "OpenBSD"),
    ("Cluster Prism",     "located in",     "Boston",     "Austin"),
    ("Station Polaris",   "stores logs in", "Cassandra",  "Parquet"),
    ("Server Saffron",    "uses protocol",  "HTTP",       "gRPC"),
]

QK3_DOM_B_FACTS = [
    ("Pipeline Vesper",   "runs on",        "Kubernetes"),
    ("Lab Solstice",      "located in",     "Zurich"),
    ("Engine Kestrel",    "written in",     "C99"),
    ("Gateway Cobalt",    "uses protocol",  "TLS"),
    ("Director Rowan",    "reports to",     "Priya"),
    ("Vault Meridian",    "assigned code",  "birch"),
]

QK3_DOM_C_FACTS = [
    ("Protocol Helix",    "assigned code",  "prism"),
    ("Division Orbit",    "reports to",     "Nathan"),
    ("Cluster Quartz",    "located in",     "Oslo"),
    ("Service Cedar",     "uses database",  "Redis"),
]

# Diverse real English distractor paragraphs (avoid repeating one identical block)
DISTRACTOR_PARAGRAPHS = [
    (
        "Modern distributed storage systems balance write amplification, tail latency, and crash "
        "consistency across heterogeneous NVMe arrays. When background compaction runs concurrently "
        "with user queries, scheduling fairness prevents read latency spikes from cascading through "
        "upstream microservices. Engineers regularly audit page-cache hit ratios and queue depths "
        "before altering replication topologies in production clusters. "
    ),
    (
        "Marine biologists studying deep hydrothermal vents have documented thriving microbial "
        "ecosystems that rely entirely on chemosynthesis rather than sunlight. Hydrogen sulfide "
        "emerging from mineral chimneys fuels specialized bacteria, which in turn sustain tube "
        "worms, blind shrimp, and pale crabs under crushing abyssal pressures. Mapping thermal "
        "plumes with autonomous submersibles reveals how quickly life colonizes newly formed vents. "
    ),
    (
        "During the nineteenth century, mechanical chronometers transformed maritime navigation by "
        "allowing crews to determine longitude accurately across weeks at sea. Watchmakers solved "
        "temperature drift with bimetallic balance wheels and friction losses with jeweled bearings. "
        "Port observatories later dropped time balls at noon so departing vessels could calibrate "
        "their instruments against astronomical reference clocks before clearing the harbor. "
    ),
    (
        "Urban transit planners evaluating light rail corridors weigh station spacing against "
        "average operating speeds and neighborhood walkability. Closer stops expand catchment areas "
        "for local riders, while wider spacing favors longer regional commutes. Signal priority at "
        "arterial intersections and level boarding platforms consistently deliver larger reliability "
        "gains per dollar than marginal increases in top vehicle speed. "
    ),
    (
        "In acoustic guitar luthiery, the stiffness-to-weight ratio of the spruce soundboard "
        "governs both projection and harmonic overtone decay. Artisans tap-tune scalloped X-braces "
        "by shaving fractions of a millimeter off individual tone bars while listening for subtle "
        "shifts in resonant pitch. Seasonal humidity control inside the workshop remains essential "
        "so cured timber does not crack once strings bring the bridge under full tension. "
    ),
    (
        "Agricultural soil scientists monitor organic carbon turnover by tracking fungal hyphae "
        "networks and earthworm burrowing depth across multi-year crop rotations. Cover crops such "
        "as crimson clover and winter rye shield topsoil from spring runoff while fixing atmospheric "
        "nitrogen for subsequent plantings. Reduced tillage preserves aggregate stability and helps "
        "fields retain moisture through prolonged mid-summer dry spells. "
    ),
    (
        "Compilers targeting modern superscalar processors apply loop unrolling, register coloring, "
        "and instruction scheduling to hide memory load latency. Branch mispredictions remain costly "
        "on deep pipelines, motivating conditional moves and profile-guided layout that keep hot "
        "basic blocks contiguous in the instruction cache. Vectorization passes pack independent "
        "scalar operations into wide SIMD lanes whenever alias analysis proves memory safety. "
    ),
    (
        "Alpine glaciologists deploy radar interferometry and automated weather stations along high "
        "accumulation basins to measure seasonal mass balance. Dark mineral dust blown from arid "
        "plateaus lowers surface albedo on summer snowpacks, accelerating meltwater discharge into "
        "downstream reservoirs. Long-term borehole temperature profiles preserve a multi-decade "
        "thermodynamic record of regional atmospheric warming at high elevations. "
    ),
]

CLEAN_PROSE_EVAL = (
    "When designing reliable command-line utilities, clear error messages and predictable exit "
    "codes matter far more than elaborate visual formatting. Users often chain small tools "
    "together inside automated pipelines where unexpected warnings on standard output can break "
    "downstream parsers. Separating diagnostic logs onto standard error, supporting explicit "
    "flags over hidden environment state, and keeping startup latency below a few milliseconds "
    "make software feel effortless during daily debugging sessions. Across decades of Unix "
    "history, the tools that endured longest were almost always the ones that did a single job "
    "cleanly, documented their edge cases honestly, and avoided surprising behavior when given "
    "empty inputs or large files. "
)

CLEAN_PROSE_TRAIN = (
    "Careful engineering teams treat observability as a first-class feature rather than an "
    "afterthought bolted on after an outage. Structured metrics, bounded histograms, and low-"
    "overhead tracing spans reveal whether slow requests stem from lock contention, garbage "
    "collection pauses, or saturated network links. Reviewing latency percentiles alongside "
    "resource utilization charts helps operators distinguish genuine capacity limits from "
    "configuration bugs introduced during routine deployments. "
)


def build_filler_tokens(tok, target_len: int, offset: int = 0) -> list[int]:
    out: list[int] = []
    i = offset
    while len(out) < target_len:
        p = DISTRACTOR_PARAGRAPHS[i % len(DISTRACTOR_PARAGRAPHS)]
        out.extend(tok.encode(p, add_special_tokens=False))
        i += 1
    return out[:target_len]


def encode_fact_parts(tok, s: str, r: str, v: str) -> tuple[list[int], list[int], list[int], list[int]]:
    """
    Returns (prefix_fact_ids, val_ids, end_ids, prefix_query_ids) carefully aligned on BPE boundaries!
    """
    pf_str = f"Note: {s} {r}"
    full_str = f"Note: {s} {r} {v}."
    pq_str = f"Recall: {s} {r}"
    pf = tok.encode(pf_str, add_special_tokens=False)
    full = tok.encode(full_str, add_special_tokens=False)
    pq = tok.encode(pq_str, add_special_tokens=False)
    # Extract exact continuation tokens for ` {v}` inside full
    val_only = tok.encode(f" {v}", add_special_tokens=False)
    # Verify prefix alignment; fallback cleanly if BPE merges boundary
    if full[: len(pf)] == pf:
        rest = full[len(pf) :]
        vids = rest[: len(val_only)]
        eids = rest[len(val_only) :]
    else:
        vids = val_only
        eids = tok.encode(".", add_special_tokens=False)
    return pf, vids, eids, pq


def eval_clean_prose_bpb(sess: HFAdaptorSession, prose_text: str, adapt_enabled: bool = True) -> tuple[float, float, float]:
    """Returns (adapt_bpb, base_bpb, gate_open_pct) on clean prose (strictly read-only)."""
    tok = sess.tokenizer
    ids = tok.encode(prose_text, add_special_tokens=False)
    tot_bytes = 0
    for j in range(len(ids) - 1):
        if j >= 8:
            tot_bytes += max(1, len(tok.decode([ids[j + 1]]).encode("utf-8")))

    if sess.vprefix_mode and adapt_enabled:
        # Compute exact unadapted frozen base_bpb separately so any multi-token ripple is 100% captured!
        sess.reset_stm()
        tot_base = 0.0
        for j in range(len(ids) - 1):
            ob = sess.step(ids[j], target_id=ids[j + 1], learn=False, adapt_enabled=False, score_base=False)
            if j >= 8:
                tot_base += ob.nll_base
        sess.reset_stm()
        tot_adapt = 0.0
        open_cnt = 0
        eval_cnt = 0
        for j in range(len(ids) - 1):
            oa = sess.step(ids[j], target_id=ids[j + 1], learn=False, adapt_enabled=True, score_base=False)
            if j >= 8:
                tot_adapt += oa.nll_adapt
                if oa.beta_gate > -11.5:
                    open_cnt += 1
                eval_cnt += 1
        b_bpb = (tot_base / math.log(2.0)) / max(1, tot_bytes)
        a_bpb = (tot_adapt / math.log(2.0)) / max(1, tot_bytes)
        open_pct = 100.0 * open_cnt / max(1, eval_cnt)
        return a_bpb, b_bpb, open_pct

    sess.reset_stm()
    tot_base = 0.0
    tot_adapt = 0.0
    open_cnt = 0
    eval_cnt = 0
    for j in range(len(ids) - 1):
        out = sess.step(ids[j], target_id=ids[j + 1], learn=False, adapt_enabled=adapt_enabled, score_base=True)
        if j >= 8:
            tot_base += out.nll_base
            tot_adapt += out.nll_adapt
            if out.beta_gate > -11.5:
                open_cnt += 1
            eval_cnt += 1
    b_bpb = (tot_base / math.log(2.0)) / max(1, tot_bytes)
    a_bpb = (tot_adapt / math.log(2.0)) / max(1, tot_bytes)
    open_pct = 100.0 * open_cnt / max(1, eval_cnt)
    return a_bpb, b_bpb, open_pct


# ---------- Static FP32 Cosine-KV Non-Strawman Baseline for HF Qwen2.5 ----------

class StaticHFCosineKV:
    """
    Non-strawman FP32 continuous Cosine-KV baseline on identical frozen Qwen2.5-0.5B:
    identical rolling 0.76 EMA addressing, identical Pre-RoPE K/V & -W_stm rotation,
    fixed beta_gate=+2.5, NO GateTM / RouteTM / VetoTM.
    """

    def __init__(self, sess: HFAdaptorSession, top_k: int = 12, fixed_beta: float = 2.5):
        self.sess = sess
        self.top_k = top_k
        self.fixed_beta = fixed_beta
        self.keys: list[torch.Tensor] = []  # normalized [d_model]
        self.kvs: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
        self._kmat: torch.Tensor | None = None
        self._dirty = False

    def write(self, h_ema: torch.Tensor, caps: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        u = F.normalize(h_ema.detach().float().cpu(), dim=-1)
        self.keys.append(u)
        self.kvs.append([(k.detach().cpu().clone(), v.detach().cpu().clone()) for k, v in caps])
        self._dirty = True

    def retrieve(self, h_ema: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
        if not self.keys:
            return None
        if self._dirty or self._kmat is None:
            self._kmat = torch.stack(self.keys, dim=0)  # [N, d]
            self._dirty = False
        q = F.normalize(h_ema.detach().float().cpu(), dim=-1)
        sims = self._kmat @ q
        k = min(self.top_k, len(self.keys))
        idxs = torch.topk(sims, k=k).indices.tolist()
        n_tap = len(self.sess.tapped_layers)
        dev, dt = self.sess.device, self.sess.dtype
        out = []
        for li in range(n_tap):
            ks = torch.stack([self.kvs[idx][li][0] for idx in idxs], dim=1).unsqueeze(0).to(dev, dt)
            vs = torch.stack([self.kvs[idx][li][1] for idx in idxs], dim=1).unsqueeze(0).to(dev, dt)
            out.append((ks, vs))
        return out

    @torch.no_grad()
    def ingest_facts_and_filler(self, facts: list[tuple[str, str, str]], filler_ids: list[int], tau_write: float = 2.5) -> None:
        s = self.sess
        tok = s.tokenizer
        s.reset_stm()
        # Stream facts token-by-token, writing surprise Pre-RoPE K/V
        for sub, rel, val in facts:
            pf, vids, eids, _ = encode_fact_parts(tok, sub, rel, val)
            seq = pf + vids + eids
            self._stream_write_seq(seq, tau_write=tau_write)
            mini = build_filler_tokens(tok, 16, offset=len(self.keys))
            self._stream_write_seq(mini, tau_write=tau_write)
        # Chunked prefill of filler prose into static cosine bank
        self._prefill_write_chunks(filler_ids, chunk_size=64, tau_write=tau_write)

    @torch.no_grad()
    def _stream_write_seq(self, seq: list[int], tau_write: float = 2.5) -> None:
        self._prefill_write_chunks(seq, chunk_size=len(seq), tau_write=tau_write)

    @torch.no_grad()
    def _prefill_write_chunks(self, tok_ids: list[int], chunk_size: int = 64, tau_write: float = 2.5) -> None:
        s = self.sess
        tap_set = set(s.tapped_layers)
        idx = 0
        while idx < len(tok_ids):
            ch = tok_ids[idx : min(len(tok_ids), idx + chunk_size)]
            T = len(ch)
            pos_start = s.pos
            x = s.model.model.embed_tokens(torch.tensor([ch], device=s.device, dtype=torch.long))
            h_addr = x if s.addr_layer == 0 else None
            for l in range(s.tap0):
                x, nkv, _ = s._run_hf_layer(l, x, pos_start)
                s.past_kvs[l] = nkv
                if l + 1 == s.addr_layer:
                    h_addr = x
            h_tap0 = x
            if h_addr is None:
                h_addr = h_tap0
            emas = []
            hn = F.normalize(h_addr[0].float(), dim=-1)
            for t in range(T):
                s._h_ema = hn[t] if s._h_ema is None else (0.76 * s._h_ema + hn[t])
                emas.append(s._h_ema.clone())
            cap_k, cap_v = {}, {}
            xb = h_tap0
            for l in range(s.tap0, s.n_layers):
                if l in tap_set:
                    layer = s.model.model.layers[l]
                    attn = layer.self_attn
                    h_ln = layer.input_layernorm(xb)
                    cap_k[l] = attn.k_proj(h_ln).view(1, T, s.n_kv_heads, s.head_dim).transpose(1, 2)[0]
                    cap_v[l] = attn.v_proj(h_ln).view(1, T, s.n_kv_heads, s.head_dim).transpose(1, 2)[0]
                xb, nkv, _ = s._run_hf_layer(l, xb, pos_start)
                s.past_kvs[l] = nkv
            if T >= 2:
                logits = s.model.lm_head(s.model.model.norm(xb))[0]
                tgts = torch.tensor(ch[1:], device=s.device, dtype=torch.long)
                nlls = F.cross_entropy(logits[:-1].float(), tgts, reduction="none").tolist()
                for t, nll in enumerate(nlls):
                    if nll >= tau_write:
                        caps_t = [(cap_k[l][:, t + 1, :], cap_v[l][:, t + 1, :]) for l in s.tapped_layers]
                        self.write(emas[t], caps_t)
            s.pos += T
            idx += T

    @torch.no_grad()
    def eval_query_token(self, pq: list[int], ans_id: int) -> tuple[bool, float]:
        s = self.sess
        s.reset_stm()
        tap_map = {l: i for i, l in enumerate(s.tapped_layers)}
        for j, tid in enumerate(pq):
            pos_q = s.pos
            x = s.model.model.embed_tokens(torch.tensor([[int(tid)]], device=s.device, dtype=torch.long))
            h_addr = x if s.addr_layer == 0 else None
            for l in range(s.tap0):
                x, nkv, _ = s._run_hf_layer(l, x, pos_q)
                s.past_kvs[l] = nkv
                if l + 1 == s.addr_layer:
                    h_addr = x
            if h_addr is None:
                h_addr = x
            h_u = F.normalize(h_addr[0, 0].float(), dim=-1)
            s._h_ema = h_u if s._h_ema is None else (0.76 * s._h_ema + h_u)
            ext_kvs = self.retrieve(s._h_ema) if j == len(pq) - 1 else None
            for l in range(s.tap0, s.n_layers):
                ekv = ext_kvs[tap_map[l]] if (ext_kvs is not None and l in tap_map) else None
                x, nkv, _ = s._run_hf_layer(
                    l, x, pos_q, ext_kv=ekv,
                    beta_gate=self.fixed_beta if ekv is not None else -12.0,
                )
                s.past_kvs[l] = nkv
            s.pos += 1
        logits = s.model.lm_head(s.model.model.norm(x))[0, 0]
        pred = int(torch.argmax(logits).item())
        nll = float(F.cross_entropy(logits.unsqueeze(0).float(), torch.tensor([ans_id], device=s.device)).item())
        return (pred == ans_id), nll

    @torch.no_grad()
    def eval_prose_bpb(self, prose_text: str) -> float:
        s = self.sess
        tok = s.tokenizer
        ids = tok.encode(prose_text, add_special_tokens=False)
        s.reset_stm()
        tap_map = {l: i for i, l in enumerate(s.tapped_layers)}
        tot_nats = 0.0
        tot_bytes = 0
        for j in range(len(ids) - 1):
            pos_q = s.pos
            x = s.model.model.embed_tokens(torch.tensor([[int(ids[j])]], device=s.device, dtype=torch.long))
            h_addr = x if s.addr_layer == 0 else None
            for l in range(s.tap0):
                x, nkv, _ = s._run_hf_layer(l, x, pos_q)
                s.past_kvs[l] = nkv
                if l + 1 == s.addr_layer:
                    h_addr = x
            if h_addr is None:
                h_addr = x
            h_u = F.normalize(h_addr[0, 0].float(), dim=-1)
            s._h_ema = h_u if s._h_ema is None else (0.76 * s._h_ema + h_u)
            ext_kvs = self.retrieve(s._h_ema) if j >= 8 else None
            for l in range(s.tap0, s.n_layers):
                ekv = ext_kvs[tap_map[l]] if (ext_kvs is not None and l in tap_map) else None
                x, nkv, _ = s._run_hf_layer(
                    l, x, pos_q, ext_kv=ekv,
                    beta_gate=self.fixed_beta if ekv is not None else -12.0,
                )
                s.past_kvs[l] = nkv
            s.pos += 1
            if j >= 8:
                logits = s.model.lm_head(s.model.model.norm(x))[0, 0]
                tot_nats += float(F.cross_entropy(logits.unsqueeze(0).float(), torch.tensor([ids[j + 1]], device=s.device)).item())
                tot_bytes += max(1, len(tok.decode([ids[j + 1]]).encode("utf-8")))
        return (tot_nats / math.log(2.0)) / max(1, tot_bytes)


# ---------- Helper: Clean Device/Dtype Resolution & Fact Episode Ingestion ----------

def _resolve_device_dtype(device: str, dtype: str) -> tuple[torch.device, torch.dtype, str]:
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
            dt_str = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
        elif dev.type == "mps":
            dt_str = "bfloat16"
        else:
            dt_str = "float32"
    else:
        dt_str = dtype
    dt = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dt_str]
    if dev.type == "cpu" and dt == torch.float16:
        dt, dt_str = torch.float32, "float32"
    return dev, dt, dt_str


def _cleanup_device(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def _ingest_fact_seq(
    sess: HFAdaptorSession,
    tok,
    sub: str,
    rel: str,
    val: str,
    episode_isolate: bool = True,
    entity_hash: int = 0,
    rel_hash: int = 0,
    probe_when_closed: bool = False,
    probe_beta: float = 3.0,
) -> None:
    pf, vids, eids, _ = encode_fact_parts(tok, sub, rel, val)
    seq = pf + vids + eids
    if episode_isolate:
        sess.new_episode(reset_ema=True, reset_stm=False)
    for j in range(len(seq)):
        tgt = seq[j + 1] if (j + 1 < len(seq)) else None
        is_val = (j == len(pf) - 1)
        sess.step(
            seq[j],
            target_id=tgt,
            learn=(tgt is not None),
            adapt_enabled=True,
            entity_hash=entity_hash if is_val else 0,
            rel_hash=rel_hash if is_val else 0,
            probe_when_closed=probe_when_closed,
            probe_beta=probe_beta,
        )
    sess.pending_write = None


# ---------- Phase 0: Automatic 1-Pass Induction-Head Discovery & Layer Sweep ----------

def run_layer_sweep(model, tok, model_id: str, w_stm: int = 256, episode_isolate: bool = True) -> tuple[list[int], dict]:
    n_layers = int(model.config.num_hidden_layers)
    n_q = int(model.config.num_attention_heads)
    n_kv = int(getattr(model.config, "num_key_value_heads", n_q))
    min_l = max(4, n_layers // 4)
    blind_pair = [n_layers // 2, (3 * n_layers) // 4]
    dev = next(model.parameters()).device

    print("\n" + "=" * 78)
    print(f"  PHASE 0: {model_id} 1-Pass Induction-Head Discovery (L={n_layers}, GQA {n_q}Q/{n_kv}KV)")
    print("=" * 78)
    t_det = time.perf_counter()
    auto_mass, ranked = detect_induction_layers(
        model, tok, n_tap_layers=None, min_layer=min_l, mass_threshold=0.90, min_taps=6, max_taps=12
    )
    det_ms = (time.perf_counter() - t_det) * 1000.0
    total_mass = sum(max(0.0, sc) for _, sc in ranked)
    mass_set = set(auto_mass)
    cov_mass = sum(max(0.0, sc) for l, sc in ranked if l in mass_set) / max(1e-9, total_mass)
    print(
        f"  1-pass generic KV induction detector ({det_ms:.0f} ms) top-12 layers (l>={min_l}): {ranked[:12]}\n"
        f"  Auto 90%-Mass selected {len(auto_mass)} layers ({cov_mass*100:.1f}% mass): {auto_mass}"
    )

    raw_cands: list[tuple[str, list[int]]] = [
        (f"Blind {blind_pair}", blind_pair),
        ("Auto Top-6",          sorted([l for l, _ in ranked[: min(6, len(ranked))]])),
        ("Auto Top-8",          sorted([l for l, _ in ranked[: min(8, len(ranked))]])),
        ("Auto Top-10",         sorted([l for l, _ in ranked[: min(10, len(ranked))]])),
        ("Auto Top-12",         sorted([l for l, _ in ranked[: min(12, len(ranked))]])),
        (f"Auto 90%-Mass({len(auto_mass)})", auto_mass),
    ]
    # Deduplicate identical tap sets cleanly (annotating matching Top-K with 90%M)
    candidates: list[tuple[str, list[int]]] = []
    seen_taps: dict[tuple[int, ...], int] = {}
    for cname, taps in raw_cands:
        tk = tuple(taps)
        if tk in seen_taps:
            prev_i = seen_taps[tk]
            if "90%-Mass" in cname:
                candidates[prev_i] = (f"{candidates[prev_i][0]} [90%M]", candidates[prev_i][1])
            continue
        seen_taps[tk] = len(candidates)
        candidates.append((cname, taps))

    probe_facts = QK1_FACTS[:6]
    filler = build_filler_tokens(tok, 512, offset=0)
    results = []
    best_cfg = auto_mass
    best_score = -1e9
    calib_info: dict = {}

    for cname, taps in candidates:
        t0 = time.perf_counter()
        sess = HFAdaptorSession(
            model_id, w_stm=w_stm, top_k=12,
            tapped_layers=taps, pretrained_model=model, pretrained_tokenizer=tok,
        )
        if not calib_info:
            calib_info = {
                "calib_mean_nll": sess.calib_mean_nll,
                "calib_std_nll": sess.calib_std_nll,
                "calib_bg_mean": sess.calib_bg_mean,
                "calib_bg_p95": sess.calib_bg_p95,
                "calib_bg_max": sess.calib_bg_max,
                "tau_write": sess.recommended_tau_write,
                "tau_filler": sess.recommended_tau_filler,
                "gate_open_pop": sess.recommended_gate_open_pop,
                "gate_peak_floor": sess.recommended_gate_peak_floor,
                "center_addr": sess.center_addr,
            }
            print(
                f"  Backbone calibration: mean_nll={sess.calib_mean_nll:.3f} (std={sess.calib_std_nll:.2f}) -> "
                f"tau_write={sess.recommended_tau_write:.2f}, tau_filler={sess.recommended_tau_filler:.2f} | "
                f"bg_p95={sess.calib_bg_p95} (mean={sess.calib_bg_mean:.1f}) -> "
                f"gate_pop={sess.recommended_gate_open_pop}, gate_pk={sess.recommended_gate_peak_floor}, center={sess.center_addr}",
                flush=True,
            )
        tw = sess.recommended_tau_write
        tf = sess.recommended_tau_filler
        sess.core.set_episode_isolation(episode_isolate)
        sess.core.configure(learn_gate=1, learn_route=1, veto_enabled=0, static_beta=3.5, min_pop=12, tau_write=tw)
        for idx, (sub, rel, val) in enumerate(probe_facts):
            _ingest_fact_seq(sess, tok, sub, rel, val, episode_isolate=episode_isolate)
            sess.core.set_episode(0)
            sess._h_ema = None
            sess.prefill_tokens(build_filler_tokens(tok, 16, offset=idx), chunk_size=16, write_surprise=True, tau_write=tw)
        sess.core.set_episode(0)
        sess._h_ema = None
        sess.prefill_tokens(filler, chunk_size=64, write_surprise=True, tau_write=tf)

        hits = 0
        nlls = []
        for sub, rel, val in probe_facts:
            sess.reset_stm()
            _, vids, _, pq = encode_fact_parts(tok, sub, rel, val)
            for j in range(len(pq) - 1):
                sess.step(pq[j], target_id=None, learn=False, adapt_enabled=True)
            o = sess.step(pq[-1], target_id=vids[0], learn=False, adapt_enabled=True, score_base=True)
            if o.top1_pred_adapt == vids[0]:
                hits += 1
            nlls.append(o.nll_adapt)
        mean_nll = float(np.mean(nlls))
        slot_b = sess.quantizer.slot_bytes
        sess.core.close()
        _cleanup_device(dev)
        rec = {
            "label": cname,
            "tapped_layers": taps,
            "slot_bytes": slot_b,
            "hits": hits,
            "total": len(probe_facts),
            "acc": round(hits / len(probe_facts), 4),
            "mean_nll": round(mean_nll, 4),
            "wall_s": round(time.perf_counter() - t0, 1),
        }
        results.append(rec)
        print(
            f"  [{cname:18s}] taps={str(taps):42s} | slot={slot_b:4d}B | Acc={hits}/{len(probe_facts)} ({rec['acc']*100:5.1f}%) | "
            f"Mean NLL={mean_nll:6.3f} | {rec['wall_s']:.1f}s",
            flush=True,
        )
        score = hits * 10.0 - mean_nll - 0.08 * len(taps)
        if score > best_score:
            best_score = score
            best_cfg = taps

    print(f"  --> Selected best raw Pre-RoPE tap layers: {best_cfg}", flush=True)
    return best_cfg, {
        "detect_ms": round(det_ms, 1),
        "min_layer": min_l,
        "auto_90pct_mass_layers": auto_mass,
        "auto_90pct_mass_cov": round(cov_mass, 4),
        "calibration": calib_info,
        "ranked_layers": ranked[:14],
        "sweep": results,
    }


# ---------- Phase 1 (Q-K1): Long-Gap Buried Unseen Facts ----------

def run_qk1(
    model, tok, model_id: str, taps: list[int], w_stm: int = 256, gap_tokens: int = 2048,
    episode_isolate: bool = True, vprefix_mode: bool = True, quant_int8: bool = True,
) -> dict:
    dev = next(model.parameters()).device
    mode_tag = f"All-L VPrefix-{'INT8' if quant_int8 else 'BF16'}" if vprefix_mode else f"Partial taps={taps}"
    print("\n" + "=" * 78)
    print(f"  PHASE 1 (Q-K1): {model_id} Buried Unseen Facts (gap={gap_tokens}t, W_stm={w_stm}, ingest_pos=131K, {mode_tag}, ep_iso={episode_isolate})")
    print("=" * 78)
    filler = build_filler_tokens(tok, gap_tokens, offset=2)

    # 1. Frozen Floor (W_stm=256, zero memory) & Gold In-Span Ceiling (~180t in-context)
    sess_ref = HFAdaptorSession(
        model_id, w_stm=w_stm, top_k=12,
        tapped_layers=taps, pretrained_model=model, pretrained_tokenizer=tok,
    )
    cal_tw = sess_ref.recommended_tau_write
    cal_tf = sess_ref.recommended_tau_filler
    cal_gp = sess_ref.recommended_gate_open_pop
    cal_pk = sess_ref.recommended_gate_peak_floor
    floor_hits = 0
    floor_nlls = []
    ceil_hits = 0
    ceil_nlls = []
    for sub, rel, val in QK1_FACTS:
        pf, vids, eids, pq = encode_fact_parts(tok, sub, rel, val)
        sess_ref.reset_stm()
        for j in range(len(pq) - 1):
            sess_ref.step(pq[j], target_id=None, learn=False, adapt_enabled=False)
        of = sess_ref.step(pq[-1], target_id=vids[0], learn=False, adapt_enabled=False, score_base=True)
        if of.top1_pred_base == vids[0]:
            floor_hits += 1
        floor_nlls.append(of.nll_base)

        sess_ref.reset_stm()
        in_ctx = pf + vids + eids + build_filler_tokens(tok, 100, offset=1) + pq
        sess_ref.prefill_tokens(in_ctx[:-1], chunk_size=64, write_surprise=False)
        oc = sess_ref.step(in_ctx[-1], target_id=vids[0], learn=False, adapt_enabled=False, score_base=True)
        if oc.top1_pred_base == vids[0]:
            ceil_hits += 1
        ceil_nlls.append(oc.nll_base)

    _, base_prose_bpb, _ = eval_clean_prose_bpb(sess_ref, CLEAN_PROSE_EVAL, adapt_enabled=False)
    sess_ref.core.close()
    _cleanup_device(dev)

    print(f"  [Calibrated Cutoffs           ] tau_write={cal_tw:.2f} | tau_filler={cal_tf:.2f} | gate_pop={cal_gp} gate_pk={cal_pk} | center_addr=True")
    print(f"  [Frozen W_stm={w_stm} Floor       ] Acc={floor_hits:2d}/{len(QK1_FACTS)} ({100*floor_hits/len(QK1_FACTS):5.1f}%) | Mean NLL={np.mean(floor_nlls):.3f} | Base Prose BPB={base_prose_bpb:.4f}")
    print(f"  [Frozen In-Span Ceiling       ] Acc={ceil_hits:2d}/{len(QK1_FACTS)} ({100*ceil_hits/len(QK1_FACTS):5.1f}%) | Mean NLL={np.mean(ceil_nlls):.3f}", flush=True)

    # 2. Adaptor-TM Raw Zero-Shot Pre-RoPE (0-FP) AND Post-RoPE Bug Ablation
    def eval_adaptor_variant(name: str, use_post_rope_bug: bool, collect_gens: bool = False) -> dict:
        t0 = time.perf_counter()
        sess = HFAdaptorSession(
            model_id, w_stm=w_stm, top_k=12,
            tapped_layers=(None if vprefix_mode else taps),
            use_post_rope_bug=use_post_rope_bug,
            vprefix_mode=vprefix_mode,
            quant_int8=quant_int8,
            vprefix_beta=0.0,
            pretrained_model=model, pretrained_tokenizer=tok,
        )
        tw = sess.recommended_tau_write
        tf = sess.recommended_tau_filler
        sess.core.set_episode_isolation(episode_isolate)
        sess.core.configure(learn_gate=1, learn_route=1, veto_enabled=1, static_beta=3.0, min_pop=12, tau_write=tw)
        # Simulate a realistic cross-session memory bank cursor (pos = 131,072 — 1x Qwen2.5's 128K
        # rope_theta=1M period, well inside Adaptor-TM's 1M-5M slot horizon) with 256t contiguous
        # warm-up filler so STM & episode keys stay causally aligned during ingestion for BOTH
        # Pre-RoPE (session-position invariant) and Post-RoPE Bug (true cross-session rotary drift).
        ingest_pos_offset = 131072
        sess.pos = ingest_pos_offset
        sess._addr_pos = ingest_pos_offset
        sess.prefill_tokens(build_filler_tokens(tok, min(w_stm, 256), offset=9), chunk_size=64, write_surprise=False)
        sess._h_ema = None
        for idx, (sub, rel, val) in enumerate(QK1_FACTS):
            _ingest_fact_seq(sess, tok, sub, rel, val, episode_isolate=episode_isolate)
            sess.finalize_episode()
            sess.core.set_episode(0)
            sess._h_ema = None
            sess.prefill_tokens(build_filler_tokens(tok, 16, offset=idx), chunk_size=16, write_surprise=True, tau_write=round(tw * 1.12, 2))
        sess.finalize_episode()
        sess.core.set_episode(0)
        sess._h_ema = None
        sess.prefill_tokens(filler, chunk_size=(16 if vprefix_mode else 64), write_surprise=True, tau_write=tf)

        hits = 0
        fact_open = 0
        nlls = []
        base_nlls = []
        generations = []
        for sub, rel, val in QK1_FACTS:
            sess.reset_stm()
            _, vids, _, pq = encode_fact_parts(tok, sub, rel, val)
            for j in range(len(pq) - 1):
                sess.step(pq[j], target_id=None, learn=False, adapt_enabled=True)
            o = sess.step(pq[-1], target_id=vids[0], learn=False, adapt_enabled=True, score_base=True)
            if o.top1_pred_adapt == vids[0]:
                hits += 1
            if o.beta_gate > -11.5:
                fact_open += 1
            nlls.append(o.nll_adapt)
            base_nlls.append(o.nll_base)

        if collect_gens:
            for sub, rel, val in QK1_FACTS[:6]:
                prompt = f"Recall: {sub} {rel}"
                g_base = sess.generate(prompt, max_new_tokens=8, adapt_enabled=False)
                g_ad = sess.generate(prompt, max_new_tokens=8, adapt_enabled=True)
                generations.append({"prompt": prompt, "target": val, "base_gen": g_base.strip(), "adaptor_gen": g_ad.strip()})

        ad_prose_bpb, b_prose_bpb, open_pct = eval_clean_prose_bpb(sess, CLEAN_PROSE_EVAL, adapt_enabled=True)
        st = sess.core.stats()
        ep_mib = round(sess.ep_store_mib(), 2) if vprefix_mode else round(st["total_arena_bytes"] / (1024.0 * 1024.0), 2)
        n_eps = len(sess.episodes) if vprefix_mode else 0
        sess.core.close()
        _cleanup_device(dev)
        wall = time.perf_counter() - t0
        fact_open_pct = round(100.0 * fact_open / len(QK1_FACTS), 1)
        res = {
            "name": name,
            "vprefix_mode": vprefix_mode,
            "quant_int8": quant_int8,
            "fact_hits": hits,
            "fact_total": len(QK1_FACTS),
            "fact_top1_acc": round(hits / len(QK1_FACTS), 4),
            "fact_nll": round(float(np.mean(nlls)), 4),
            "base_fact_nll": round(float(np.mean(base_nlls)), 4),
            "fact_gate_open_pct": fact_open_pct,
            "prose_bpb": round(ad_prose_bpb, 4),
            "base_prose_bpb": round(b_prose_bpb, 4),
            "prose_delta_bpb": round(ad_prose_bpb - b_prose_bpb, 4),
            "prose_gate_open_pct": round(open_pct, 1),
            "slots_written": st["n_slots"],
            "n_episodes": n_eps,
            "kv_mib": ep_mib,
            "avg_query_us": st["avg_query_us"],
            "wall_s": round(wall, 1),
        }
        if collect_gens:
            res["sample_generations"] = generations
        print(
            f"  [{name:32s}] Acc={hits:2d}/{len(QK1_FACTS)} ({res['fact_top1_acc']*100:5.1f}%) | "
            f"NLL={res['fact_nll']:.3f} | "
            f"Prose dBPB={res['prose_delta_bpb']:+.4f} (open F={fact_open_pct:5.1f}% P={open_pct:4.1f}%) | "
            f"slots={st['n_slots']} KV={ep_mib:.1f}MiB | q={st['avg_query_us']:.1f}us | {wall:.1f}s",
            flush=True,
        )
        return res

    res_post_rope = eval_adaptor_variant("Ablation: Post-RoPE Bug", use_post_rope_bug=True, collect_gens=False)
    ad_label = f"Adaptor-TM VPrefix-{'INT8' if quant_int8 else 'BF16'} (0-FP)" if vprefix_mode else "Adaptor-TM Raw Pre-RoPE (0-FP)"
    res_adaptor   = eval_adaptor_variant(ad_label, use_post_rope_bug=False, collect_gens=True)

    # 3. Static FP32 Cosine-KV Non-Strawman Baseline (using same calibrated tau_filler!)
    t0_cos = time.perf_counter()
    sess_cos = HFAdaptorSession(
        model_id, w_stm=w_stm, top_k=12,
        tapped_layers=taps, pretrained_model=model, pretrained_tokenizer=tok,
    )
    cos_kv = StaticHFCosineKV(sess_cos, top_k=12, fixed_beta=2.5)
    cos_kv.ingest_facts_and_filler(QK1_FACTS, filler, tau_write=sess_cos.recommended_tau_filler)
    cos_hits = 0
    cos_nlls = []
    for sub, rel, val in QK1_FACTS:
        _, vids, _, pq = encode_fact_parts(tok, sub, rel, val)
        hit, nll = cos_kv.eval_query_token(pq, vids[0])
        if hit:
            cos_hits += 1
        cos_nlls.append(nll)
    cos_prose_bpb = cos_kv.eval_prose_bpb(CLEAN_PROSE_EVAL)
    sess_cos.core.close()
    _cleanup_device(dev)
    res_cos = {
        "name": "Static FP32 Cosine-KV (beta=+2.5)",
        "fact_hits": cos_hits,
        "fact_total": len(QK1_FACTS),
        "fact_top1_acc": round(cos_hits / len(QK1_FACTS), 4),
        "fact_nll": round(float(np.mean(cos_nlls)), 4),
        "prose_bpb": round(cos_prose_bpb, 4),
        "prose_delta_bpb": round(cos_prose_bpb - base_prose_bpb, 4),
        "slots_written": len(cos_kv.keys),
        "wall_s": round(time.perf_counter() - t0_cos, 1),
    }
    print(
        f"  [{res_cos['name']:32s}] Acc={cos_hits:2d}/{len(QK1_FACTS)} ({res_cos['fact_top1_acc']*100:5.1f}%) | "
        f"NLL={res_cos['fact_nll']:.3f} | Prose dBPB={res_cos['prose_delta_bpb']:+.4f} | "
        f"slots={res_cos['slots_written']} | {res_cos['wall_s']:.1f}s",
        flush=True,
    )

    if res_adaptor.get("sample_generations"):
        print(f"\n  --- Sample Greedy English Generations (Buried {gap_tokens}+ tokens past W_stm={w_stm}!) ---")
        for g in res_adaptor["sample_generations"]:
            print(f"    Prompt: {g['prompt']!r} (target={g['target']!r})")
            print(f"      Frozen Base : {g['base_gen']!r}")
            print(f"      Adaptor-TM  : {g['adaptor_gen']!r}")

    return {
        "gap_tokens": gap_tokens,
        "w_stm": w_stm,
        "ingest_pos_offset": 131072,
        "vprefix_mode": vprefix_mode,
        "quant_int8": quant_int8,
        "tapped_layers": list(range(int(model.config.num_hidden_layers))) if vprefix_mode else taps,
        "episode_isolate": episode_isolate,
        "tau_write": cal_tw,
        "tau_filler": cal_tf,
        "floor": {"fact_hits": floor_hits, "fact_total": len(QK1_FACTS), "fact_top1_acc": round(floor_hits / len(QK1_FACTS), 4), "fact_nll": round(float(np.mean(floor_nlls)), 4), "prose_bpb": round(base_prose_bpb, 4)},
        "ceiling": {"fact_hits": ceil_hits, "fact_total": len(QK1_FACTS), "fact_top1_acc": round(ceil_hits / len(QK1_FACTS), 4), "fact_nll": round(float(np.mean(ceil_nlls)), 4)},
        "post_rope_bug_ablation": res_post_rope,
        "static_cosine_kv": res_cos,
        "adaptor_tm_raw": res_adaptor,
    }


# ---------- Phase 2 (Q-K2): GateTM + RouteTM Online Learning vs Hostile Distractors ----------

def run_qk2(
    model, tok, model_id: str, taps: list[int], w_stm: int = 256,
    episode_isolate: bool = True, vprefix_mode: bool = True, quant_int8: bool = True,
) -> dict:
    dev = next(model.parameters()).device
    print("\n" + "=" * 78)
    print(f"  PHASE 2 (Q-K2): {model_id} GateTM + RouteTM Learning vs 36 Hostile Distractors (vprefix={vprefix_mode})")
    print("=" * 78)
    filler_bg = build_filler_tokens(tok, 512, offset=4)

    def eval_variant(label: str, learn_gate: int, learn_route: int, static_beta: float, do_online_adapt: bool) -> dict:
        t0 = time.perf_counter()
        sess = HFAdaptorSession(
            model_id, w_stm=w_stm, top_k=12,
            tapped_layers=(None if vprefix_mode else taps),
            vprefix_mode=vprefix_mode,
            quant_int8=quant_int8,
            vprefix_beta=(0.0 if learn_gate else static_beta),
            pretrained_model=model, pretrained_tokenizer=tok,
        )
        tw = sess.recommended_tau_write
        tf = sess.recommended_tau_filler
        sess.core.set_episode_isolation(episode_isolate)
        sess.core.configure(
            learn_gate=learn_gate, learn_route=learn_route, veto_enabled=0,
            static_beta=static_beta, min_pop=12, tau_write=tw,
        )
        # Ingest all 36 hostile near-collision distractors + 12 true facts + background prose
        for idx, (sub, rel, val) in enumerate(QK2_DISTRACTORS + QK1_FACTS):
            pf, vids, eids, _ = encode_fact_parts(tok, sub, rel, val)
            seq = pf + vids + eids
            if episode_isolate:
                sess.new_episode(reset_ema=True, reset_stm=False)
            sess.prefill_tokens(seq, chunk_size=len(seq), write_surprise=True, tau_write=tw)
            if idx % 4 == 3:
                sess.reset_stm()
        sess.finalize_episode()
        sess.core.set_episode(0)
        sess._h_ema = None
        sess.prefill_tokens(filler_bg, chunk_size=(16 if vprefix_mode else 64), write_surprise=True, tau_write=tf)

        # Online 1-bit counterfactual adaptation ONLY on facts[0:6] + disjoint CLEAN_PROSE_TRAIN
        if do_online_adapt:
            train_ids = tok.encode(CLEAN_PROSE_TRAIN, add_special_tokens=False)
            for ep in range(2):
                for sub, rel, val in QK1_FACTS[:6]:
                    sess.reset_stm()
                    _, vids, _, pq = encode_fact_parts(tok, sub, rel, val)
                    for j in range(len(pq) - 1):
                        sess.step(pq[j], target_id=None, learn=False, adapt_enabled=(not vprefix_mode))
                    sess.step(pq[-1], target_id=vids[0], learn=True, adapt_enabled=True, probe_when_closed=True, probe_beta=3.0, allow_write=False)
                sess.reset_stm()
                for j in range(len(train_ids) - 1):
                    sess.step(train_ids[j], target_id=train_ids[j + 1], learn=True, adapt_enabled=True, probe_when_closed=True, probe_beta=3.0, allow_write=False)

        # Strictly read-only eval on held-out unseen facts[6:12], all 12 facts, and held-out CLEAN_PROSE_EVAL
        held_hits = all_hits = open_facts = 0
        held_nlls, all_nlls = [], []
        for idx, (sub, rel, val) in enumerate(QK1_FACTS):
            sess.reset_stm()
            _, vids, _, pq = encode_fact_parts(tok, sub, rel, val)
            for j in range(len(pq) - 1):
                sess.step(pq[j], target_id=None, learn=False, adapt_enabled=True)
            o = sess.step(pq[-1], target_id=vids[0], learn=False, adapt_enabled=True, score_base=True)
            hit = int(o.top1_pred_adapt == vids[0])
            all_hits += hit
            all_nlls.append(o.nll_adapt)
            if o.beta_gate > -11.5:
                open_facts += 1
            if idx >= 6:
                held_hits += hit
                held_nlls.append(o.nll_adapt)

        ad_bpb, base_bpb, open_prose = eval_clean_prose_bpb(sess, CLEAN_PROSE_EVAL, adapt_enabled=True)
        fp_diag = []
        if learn_gate and open_prose > 0.0:
            eval_ids = tok.encode(CLEAN_PROSE_EVAL, add_special_tokens=False)
            sess.reset_stm()
            for j in range(len(eval_ids) - 1):
                op = sess.step(eval_ids[j], target_id=eval_ids[j + 1], learn=False, adapt_enabled=True)
                dq = sess.core.last_query_diag()
                if j >= 8 and dq["beta"] > -11.5:
                    rtok = tok.decode([dq["top1_tok_id"]]) if dq.get("top1_tok_id", 0) > 0 else ""
                    fp_diag.append(
                        f"j={j} tok={tok.decode([eval_ids[j]])!r} pop1={dq['top1_pop']} "
                        f"pk={dq['peak']} br={dq['gate_branch']}(+{dq['gate_pos_updates']}/-{dq['gate_neg_updates']}) "
                        f"gv={dq['gate_vote']:+d} ev={dq['eff_gate_vote']:+d} ret={rtok!r}"
                    )
                    if len(fp_diag) >= 3:
                        break
        st = sess.core.stats()
        sess.core.close()
        _cleanup_device(dev)
        res = {
            "label": label,
            "heldout_hits": held_hits,
            "heldout_acc": round(held_hits / 6.0, 4),
            "heldout_nll": round(float(np.mean(held_nlls)), 4),
            "all12_hits": all_hits,
            "all12_acc": round(all_hits / 12.0, 4),
            "all12_nll": round(float(np.mean(all_nlls)), 4),
            "clean_prose_bpb": round(ad_bpb, 4),
            "base_prose_bpb": round(base_bpb, 4),
            "prose_fp_delta_bpb": round(ad_bpb - base_bpb, 4),
            "gate_open_facts_pct": round(100.0 * open_facts / 12.0, 1),
            "gate_open_prose_pct": round(open_prose, 1),
            "slots": st["n_slots"],
            "wall_s": round(time.perf_counter() - t0, 1),
        }
        print(
            f"  [{label:30s}] HeldOut={held_hits}/6 ({res['heldout_acc']*100:5.1f}%, NLL={res['heldout_nll']:.3f}) | "
            f"All12={all_hits:2d}/12 ({res['all12_acc']*100:5.1f}%) | "
            f"Prose dBPB={res['prose_fp_delta_bpb']:+.4f} (open F={res['gate_open_facts_pct']:5.1f}% P={res['gate_open_prose_pct']:5.1f}%) | {res['wall_s']:.1f}s",
            flush=True,
        )
        if fp_diag:
            print(f"    [Q-K2 prose false-open diag] {' | '.join(fp_diag)}", flush=True)
        return res

    return {
        "static_beta_0": eval_variant("Static vpopcntq (beta=0.0)", 0, 0, 0.0, False),
        "static_beta_1_5": eval_variant("Static vpopcntq (beta=+1.5)", 0, 0, 1.5, False),
        "static_beta_3_0": eval_variant("Static vpopcntq (beta=+3.0)", 0, 0, 3.0, False),
        "adaptor_tm_learned": eval_variant("Adaptor-TM (GateTM+RouteTM ON)", 1, 1, 1.5, True),
    }


# ---------- Phase 3 (Q-K3): April -> Dec Reversals + Cross-Session ADT1 Snapshot ----------

def run_qk3(
    model, tok, model_id: str, taps: list[int], w_stm: int = 256,
    episode_isolate: bool = True, vprefix_mode: bool = True, quant_int8: bool = True,
) -> dict:
    dev = next(model.parameters()).device
    print("\n" + "=" * 78)
    print(f"  PHASE 3 (Q-K3): {model_id} Continual A->B->C + April->Dec Reversals + Snapshot (vprefix={vprefix_mode})")
    print("=" * 78)
    april_facts = [(s, r, old_v) for s, r, old_v, _ in QK3_APRIL_TO_DEC]
    dec_reversals = [(s, r, new_v) for s, r, _, new_v in QK3_APRIL_TO_DEC]

    def run_variant(label: str, veto_enabled: int, use_entity_tags: bool, learn_gate: int, learn_route: int, test_snapshot: bool = False) -> dict:
        t0 = time.perf_counter()
        sess = HFAdaptorSession(
            model_id, w_stm=w_stm, top_k=12,
            tapped_layers=(None if vprefix_mode else taps),
            vprefix_mode=vprefix_mode,
            quant_int8=quant_int8,
            vprefix_beta=0.0,
            pretrained_model=model, pretrained_tokenizer=tok,
        )
        tw = sess.recommended_tau_write
        tf = sess.recommended_tau_filler
        sess.core.set_episode_isolation(episode_isolate)
        sess.core.configure(
            learn_gate=learn_gate, learn_route=learn_route, veto_enabled=veto_enabled,
            static_beta=2.5, min_pop=12, tau_write=tw,
            conflict_pop=48, conflict_harm=0.5, session_id=1,
        )
        is_neural_veto = (veto_enabled == 1 and not use_entity_tags)
        rev_ingest_diags: list[dict] = []

        def ingest_session(sid: int, facts_list, prose_off: int, track_reversals: bool = False):
            sess.core.set_session(sid)
            sess.reset_stm()
            for idx, (sub, rel, val) in enumerate(facts_list):
                eh = fnv1a_32(sub) if use_entity_tags else 0
                rh = fnv1a_32(rel) if use_entity_tags else 0
                pf, vids, eids, _ = encode_fact_parts(tok, sub, rel, val)
                seq = pf + vids + eids
                if episode_isolate:
                    sess.new_episode(reset_ema=True, reset_stm=False)
                for j in range(len(seq)):
                    tgt = seq[j + 1] if (j + 1 < len(seq)) else None
                    is_val = (j == len(pf) - 1)
                    out = sess.step(
                        seq[j],
                        target_id=tgt,
                        learn=(tgt is not None),
                        adapt_enabled=True,
                        entity_hash=eh if is_val else 0,
                        rel_hash=rh if is_val else 0,
                        probe_when_closed=True,
                        probe_beta=3.0,
                    )
                    if track_reversals and is_val and idx < len(QK3_APRIL_TO_DEC):
                        d = sess.format_last_diag()
                        rev_ingest_diags.append({
                            "fact": f"{sub} {rel}",
                            "new_val": val,
                            "top1_pop": d["top1_pop"],
                            "top2_pop": d["top2_pop"],
                            "top8_pop": d["top8_pop"],
                            "margin": d["top1_pop"] - d["top2_pop"],
                            "peak": d["top1_pop"] - d["top8_pop"],
                            "ret_tok": d["retrieved_tok"],
                            "veto_fired": bool(out.fb_flags & 0x02),
                            "nll_base": round(out.nll_base, 2),
                            "nll_adapt": round(out.nll_adapt, 2),
                        })
                sess.finalize_episode()
                sess.pending_write = None
                sess.core.set_episode(0)
                sess._h_ema = None
                sess.prefill_tokens(build_filler_tokens(tok, 24, offset=prose_off + idx), chunk_size=24, write_surprise=True, tau_write=tf)

        # Sequential A -> B -> C (ZERO REPLAY!)
        ingest_session(1, april_facts, 0)
        ingest_session(2, QK3_DOM_B_FACTS, 3)
        ingest_session(3, dec_reversals + QK3_DOM_C_FACTS, 6, track_reversals=is_neural_veto)

        def eval_all(s_obj: HFAdaptorSession, log_misses: bool = False) -> tuple[int, int, int, int, list[dict]]:
            dec_h = stale_h = domB_h = domC_h = 0
            gens = []
            for ridx, (sub, rel, old_v, new_v) in enumerate(QK3_APRIL_TO_DEC):
                s_obj.reset_stm()
                _, old_ids, _, pq = encode_fact_parts(tok, sub, rel, old_v)
                _, new_ids, _, _ = encode_fact_parts(tok, sub, rel, new_v)
                for j in range(len(pq) - 1):
                    s_obj.step(pq[j], target_id=None, learn=False, adapt_enabled=True)
                o = s_obj.step(pq[-1], target_id=new_ids[0], learn=False, adapt_enabled=True)
                if o.top1_pred_adapt == new_ids[0]:
                    dec_h += 1
                elif o.top1_pred_adapt == old_ids[0]:
                    stale_h += 1
                    if log_misses:
                        d = s_obj.format_last_diag()
                        ing = rev_ingest_diags[ridx] if ridx < len(rev_ingest_diags) else {}
                        print(
                            f"    [Q-K3 STALE SLIP] {sub} {rel}: predicted={old_v!r} instead of {new_v!r} | "
                            f"ingest(pop={ing.get('top1_pop')},m={ing.get('margin')},pk={ing.get('peak')},veto={ing.get('veto_fired')},ret={ing.get('ret_tok')!r}) | "
                            f"eval(pop={d['top1_pop']},pk={d['peak']},ret={d['retrieved_tok']!r},beta={d['beta']:+.2f})"
                        )
                elif log_misses:
                    d = s_obj.format_last_diag()
                    ing = rev_ingest_diags[ridx] if ridx < len(rev_ingest_diags) else {}
                    pred_str = tok.decode([o.top1_pred_adapt])
                    print(
                        f"    [Q-K3 MISS] {sub} {rel}: predicted={pred_str!r} instead of {new_v!r} | "
                        f"ingest(pop={ing.get('top1_pop')},m={ing.get('margin')},pk={ing.get('peak')},veto={ing.get('veto_fired')}) | "
                        f"eval(pop={d['top1_pop']},pk={d['peak']},ret={d['retrieved_tok']!r},beta={d['beta']:+.2f})"
                    )
                if len(gens) < 4:
                    g = s_obj.generate(f"Recall: {sub} {rel}", max_new_tokens=6, adapt_enabled=True)
                    gens.append({"prompt": f"Recall: {sub} {rel}", "old": old_v, "new": new_v, "gen": g.strip()})
            for sub, rel, val in QK3_DOM_B_FACTS:
                s_obj.reset_stm()
                _, vids, _, pq = encode_fact_parts(tok, sub, rel, val)
                for j in range(len(pq) - 1):
                    s_obj.step(pq[j], target_id=None, learn=False, adapt_enabled=True)
                o = s_obj.step(pq[-1], target_id=vids[0], learn=False, adapt_enabled=True)
                if o.top1_pred_adapt == vids[0]:
                    domB_h += 1
                elif log_misses:
                    d = s_obj.format_last_diag()
                    print(f"    [Q-K3 DOMB MISS] {sub} {rel}: pred={tok.decode([o.top1_pred_adapt])!r} tgt={val!r} (pop={d['top1_pop']},ep={d.get('mounted_ep',0)})")
            for sub, rel, val in QK3_DOM_C_FACTS:
                s_obj.reset_stm()
                _, vids, _, pq = encode_fact_parts(tok, sub, rel, val)
                for j in range(len(pq) - 1):
                    s_obj.step(pq[j], target_id=None, learn=False, adapt_enabled=True)
                o = s_obj.step(pq[-1], target_id=vids[0], learn=False, adapt_enabled=True)
                if o.top1_pred_adapt == vids[0]:
                    domC_h += 1
                elif log_misses:
                    d = s_obj.format_last_diag()
                    print(f"    [Q-K3 DOMC MISS] {sub} {rel}: pred={tok.decode([o.top1_pred_adapt])!r} tgt={val!r} (pop={d['top1_pop']},ep={d.get('mounted_ep',0)})")
            return dec_h, stale_h, domB_h, domC_h, gens

        dec_h, stale_h, domB_h, domC_h, gens = eval_all(sess, log_misses=is_neural_veto)
        st = sess.core.stats()

        snap_verified = None
        if test_snapshot:
            snap_path = Path("/tmp/qwen25_acid_test.adt1")
            ep_path = snap_path.with_suffix(".epkv")
            ok_save = sess.save_snapshot(snap_path)
            sess_fresh = HFAdaptorSession(
                model_id, w_stm=w_stm, top_k=12,
                tapped_layers=(None if vprefix_mode else taps),
                vprefix_mode=vprefix_mode,
                quant_int8=quant_int8,
                vprefix_beta=0.0,
                pretrained_model=model, pretrained_tokenizer=tok,
            )
            sess_fresh.core.set_episode_isolation(episode_isolate)
            sess_fresh.core.configure(
                learn_gate=learn_gate, learn_route=learn_route, veto_enabled=veto_enabled,
                static_beta=2.5, min_pop=12, tau_write=tw,
                conflict_pop=48, conflict_harm=0.5, session_id=3,
            )
            ok_load = sess_fresh.load_snapshot(snap_path)
            d2, st2, b2, c2, _ = eval_all(sess_fresh)
            snap_verified = bool(ok_save and ok_load and (d2, st2, b2, c2) == (dec_h, stale_h, domB_h, domC_h))
            snap_bytes = (snap_path.stat().st_size if snap_path.exists() else 0) + (ep_path.stat().st_size if ep_path.exists() else 0)
            snap_kb = round(snap_bytes / 1024.0, 1)
            print(f"  [ADT1+EPKV Cross-Session Snapshot] saved={ok_save} loaded={ok_load} size={snap_kb} KiB | exact_parity={snap_verified} ({d2}/{len(QK3_APRIL_TO_DEC)} Dec, {st2} stale, {b2}/{len(QK3_DOM_B_FACTS)} DomB)")
            sess_fresh.core.close()
            if snap_path.exists():
                snap_path.unlink()
            if ep_path.exists():
                ep_path.unlink()

        sess.core.close()
        _cleanup_device(dev)
        wall = time.perf_counter() - t0
        res = {
            "name": label,
            "vprefix_mode": vprefix_mode,
            "quant_int8": quant_int8,
            "base_forgetting_bpb": 0.0,
            "dec_hits": dec_h,
            "dec_updated_acc": round(dec_h / len(QK3_APRIL_TO_DEC), 4),
            "stale_hits": stale_h,
            "stale_april_poison_rate": round(stale_h / len(QK3_APRIL_TO_DEC), 4),
            "domB_hits": domB_h,
            "domB_retention_acc": round(domB_h / len(QK3_DOM_B_FACTS), 4),
            "domC_hits": domC_h,
            "domC_acc": round(domC_h / len(QK3_DOM_C_FACTS), 4),
            "retracted_slots": st["n_retracted"],
            "active_slots": st["n_active"],
            "sample_generations": gens,
            "snapshot_parity_verified": snap_verified,
            "wall_s": round(wall, 1),
        }
        if is_neural_veto:
            res["reversal_ingest_diags"] = rev_ingest_diags
        print(
            f"  [{label:34s}] DecTruth={dec_h}/{len(QK3_APRIL_TO_DEC)} ({res['dec_updated_acc']*100:5.1f}%) | "
            f"StalePoison={stale_h}/{len(QK3_APRIL_TO_DEC)} ({res['stale_april_poison_rate']*100:4.1f}%) | "
            f"DomB_Ret={domB_h}/{len(QK3_DOM_B_FACTS)} ({res['domB_retention_acc']*100:5.1f}%) | "
            f"DomC={domC_h}/{len(QK3_DOM_C_FACTS)} ({res['domC_acc']*100:5.1f}%) | vetoed={st['n_retracted']} | {wall:.1f}s",
            flush=True,
        )
        return res

    r_knn = run_variant("Static kNN-KV (No Retraction)", 0, False, 0, 0, test_snapshot=False)
    r_neu = run_variant("Adaptor-TM Pure Neural VetoTM", 1, False, 1, 1, test_snapshot=False)
    r_tag = run_variant("Adaptor-TM Entity-Tagged VetoTM", 1, True, 1, 1, test_snapshot=True)

    print(f"\n  --- Sample {model_id} Reversal Generations (Pure Neural VetoTM) ---")
    for g in r_neu["sample_generations"]:
        print(f"    {g['prompt']!r} -> {g['gen']!r}  (new={g['new']!r}, retracted_stale={g['old']!r})")

    return {
        "static_knn_no_retract": r_knn,
        "adaptor_tm_neural_veto": r_neu,
        "adaptor_tm_tagged_veto": r_tag,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--device", default="auto", help="auto|cuda|mps|cpu")
    ap.add_argument("--dtype", default="auto", help="auto|bfloat16|float16|float32")
    ap.add_argument("--w-stm", type=int, default=256)
    ap.add_argument("--gap", type=int, default=2048)
    ap.add_argument("--phases", default="1,2,3")
    ap.add_argument("--taps", default="", help="Optional comma-separated tapped layers (for legacy --vprefix 0 or Static Cosine-KV)")
    ap.add_argument("--vprefix", type=int, default=1, help="1 = All-Layer Non-Destructive VPrefix-Replay (v4 default), 0 = legacy v3 partial-layer")
    ap.add_argument("--int8", type=int, default=1, help="1 = Symmetric INT8 episode KV (50%% RAM, default), 0 = full BF16/FP32")
    ap.add_argument("--episode-isolate", type=int, default=1, help="1 = hard episode_id isolation (default)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results/qwen25_05b_acid_test.json")
    args = ap.parse_args()

    dev, dt, dt_str = _resolve_device_dtype(args.device, args.dtype)
    if dev.type == "cpu":
        torch.set_num_threads(args.threads)

    t_all = time.perf_counter()
    print(f"[Qwen2.5 Acid Test] Loading 100% frozen {args.model} (device={dev}, dtype={dt_str}, vprefix={bool(args.vprefix)}, int8={bool(args.int8)}) ...")
    tok = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt).to(dev)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dt).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    sha_before = weight_checksum(model)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"  Loaded {args.model}: params={n_params:,} | device={dev} dtype={dt_str} | "
        f"L={model.config.num_hidden_layers} d={model.config.hidden_size} "
        f"Hq={model.config.num_attention_heads} Hkv={model.config.num_key_value_heads} | sha256={sha_before[:16]}"
    )

    out_p = Path(args.out)
    report: dict = {}
    if out_p.exists():
        try:
            report = json.loads(out_p.read_text())
        except Exception:
            report = {}

    want = {x.strip() for x in args.phases.split(",") if x.strip()}
    ep_iso = bool(args.episode_isolate)
    use_vp = bool(args.vprefix)
    use_q8 = bool(args.int8)
    if args.taps:
        best_taps = [int(x) for x in args.taps.split(",") if x.strip()]
    elif "best_tapped_layers" in report and report.get("model") == args.model and "0" not in want:
        best_taps = [int(x) for x in report["best_tapped_layers"]]
    elif "0" not in want:
        best_taps, _ = detect_induction_layers(model, tok, n_tap_layers=None, mass_threshold=0.90)
    else:
        best_taps = []

    if "0" in want:
        best_taps, sweep_res = run_layer_sweep(model, tok, args.model, w_stm=args.w_stm, episode_isolate=ep_iso)
        report["best_tapped_layers"] = best_taps
        report["phase0_layer_sweep"] = sweep_res
    if "1" in want:
        report["Q_K1"] = run_qk1(
            model, tok, args.model, taps=best_taps, w_stm=args.w_stm, gap_tokens=args.gap,
            episode_isolate=ep_iso, vprefix_mode=use_vp, quant_int8=use_q8,
        )
    if "2" in want:
        report["Q_K2"] = run_qk2(
            model, tok, args.model, taps=best_taps, w_stm=args.w_stm,
            episode_isolate=ep_iso, vprefix_mode=use_vp, quant_int8=use_q8,
        )
    if "3" in want:
        report["Q_K3"] = run_qk3(
            model, tok, args.model, taps=best_taps, w_stm=args.w_stm,
            episode_isolate=ep_iso, vprefix_mode=use_vp, quant_int8=use_q8,
        )

    sha_after = weight_checksum(model)
    assert sha_before == sha_after, "FATAL: Frozen Qwen2.5 weights changed!"
    print(f"\n[Integrity Audit] sha256_before == sha256_after ({sha_after[:16]}) -> 100% FROZEN VERIFIED! (total {time.perf_counter()-t_all:.1f}s)")

    report.update({
        "model": args.model,
        "device": str(dev),
        "dtype": dt_str,
        "vprefix_mode": use_vp,
        "quant_int8": use_q8,
        "episode_isolate": ep_iso,
        "params": n_params,
        "sha256_before": sha_before,
        "sha256_after": sha_after,
        "backbone_100pct_frozen": (sha_before == sha_after),
        "best_tapped_layers": best_taps,
    })
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {args.model} Acid Test report -> {out_p}")


if __name__ == "__main__":
    main()
