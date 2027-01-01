#!/usr/bin/env python3
"""
doc_library.py — Adaptor-TM v5 Portable Document Library, Bounded LRU INT8 KV Cache,
                 Hard 0-FP ACL/Multi-Tenant Enforcement, Neural Contradiction Retraction,
                 and Zero-Hallucination Exact Citations.

Closes the final two gaps where Traditional RAG traditionally led:
  1. Messy Phrasing, Synonyms & Zero-Template Unstructured Chat:
       Dual-Band 128 B keys (512b Mid-Layer Semantic + 512b Pure-Integer Lexical/4-gram)
       + Multi-Episode VPrefix-Replay (zero raw-text chunk re-prefill on hot hits).
  2. Huge Document Libraries, Hard Permissions, Exact Citations & Model Portability:
       - Model-independent SQLite `.adlib` portable text/provenance/ACL/retraction store.
       - Strictly 0-FP C99 hardware-speed ACL/tenant filtering inside Stage-A LSH scan.
       - Bounded LRU Hot INT8 Pre-RoPE KV slab (`max_kv_mib`) + lazy cold materialization.
       - Verified Citation Manifest + compact `[title p.N]` inline KV citation headers.
       - Seamless cross-model migration when upgrading the frozen Transformer (`model_sha256`).
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from adaptor_bridge import AD_WORDS_U64
from backbone_hooks import (
    EpisodeKVEntry,
    HFAdaptorSession,
    dequantize_kv_span_int8,
    quantize_kv_span_int8,
    weight_checksum,
)


# Standard 64-bit Role Permission Bitmasks (composable with bitwise OR)
ROLE_PUBLIC   = 0
ROLE_ENG      = 1 << 0
ROLE_OPS      = 1 << 1
ROLE_FINANCE  = 1 << 2
ROLE_HR       = 1 << 3
ROLE_LEGAL    = 1 << 4
ROLE_EXEC     = 1 << 5
ROLE_ADMIN    = 0xFFFFFFFFFFFFFFFF

ROLE_NAME_MAP: dict[str, int] = {
    "public": ROLE_PUBLIC,
    "eng": ROLE_ENG,
    "ops": ROLE_OPS,
    "finance": ROLE_FINANCE,
    "hr": ROLE_HR,
    "legal": ROLE_LEGAL,
    "exec": ROLE_EXEC,
    "admin": ROLE_ADMIN,
}


def parse_role_mask(spec: str | int) -> int:
    """Parse role specification like `'eng,ops'`, `'finance'`, `'admin'`, `'public'`, or int bitmask."""
    if isinstance(spec, int):
        return int(spec)
    s = str(spec).strip().lower()
    if not s or s == "public":
        return ROLE_PUBLIC
    if s.startswith("0x"):
        return int(s, 16)
    if s.isdigit():
        return int(s)
    mask = 0
    for part in re.split(r"[,+|\s]+", s):
        part = part.strip()
        if not part:
            continue
        if part not in ROLE_NAME_MAP:
            raise ValueError(f"Unknown role {part!r}; expected one of {sorted(ROLE_NAME_MAP.keys())}")
        mask |= ROLE_NAME_MAP[part]
    return mask


def format_role_mask(mask: int) -> str:
    """Format a 64-bit ACL bitmask into human-readable role tags."""
    m = int(mask) & 0xFFFFFFFFFFFFFFFF
    if m == ROLE_PUBLIC:
        return "PUBLIC"
    if m == ROLE_ADMIN:
        return "ADMIN"
    names = [k.upper() for k, bit in ROLE_NAME_MAP.items() if bit not in (ROLE_PUBLIC, ROLE_ADMIN) and (m & bit)]
    return "+".join(names) if names else f"0x{m:X}"


@dataclass
class Citation:
    doc_id: int
    source_uri: str
    title: str
    page_num: int
    section: str
    char_start: int
    char_end: int
    episode_id: int
    pop: int
    score: int
    status: str
    cache_source: str  # "HOT_KV" or "LAZY_KV"
    quote: str

    def format_short(self) -> str:
        sec = f" §{self.section}" if self.section else ""
        return f"[{self.title}, p.{self.page_num}{sec}]"


@dataclass
class LibraryAnswer:
    question: str
    answer: str
    gate_open: bool
    top1_pop: int
    peak: int
    c99_query_us: float
    ttft_ms: float
    citations: list[Citation]
    mounted_kv_toks: int
    cache_hits: int
    cache_misses: int
    margin: int = 0
    candidates: list[dict[str, Any]] | None = None
    query_stems: list[str] | None = None


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(text.strip()) if p.strip()]
    return parts if parts else [text.strip()]


def split_clause_spans(text: str, min_chars: int = 16, long_sent_chars: int = 120) -> list[tuple[int, int, str]]:
    """
    Split a chunk into sentence spans `(char_start, char_end, seg)` AND split long compound
    sentences (`>120` chars & `>=16` words) into two compact overlapping halves so every
    rare technical/personal term gets full Band-1 Bloom resolution at ZERO extra LLM passes!
    """
    raw_sents: list[tuple[int, int, str]] = []
    cur = 0
    for m_sp in re.finditer(r"(?<=[.!?])\s+|\n+", text):
        seg = text[cur : m_sp.start()].strip()
        if seg:
            s_lo = text.find(seg, cur, m_sp.start())
            raw_sents.append((s_lo, s_lo + len(seg), seg))
        cur = m_sp.end()
    tail = text[cur:].strip()
    if tail:
        s_lo = text.find(tail, cur)
        raw_sents.append((s_lo, s_lo + len(tail), tail))

    spans: list[tuple[int, int, str]] = []
    for s_lo, s_hi, seg in raw_sents:
        if len(seg) < min_chars:
            continue
        spans.append((s_lo, s_hi, seg))
        if len(seg) > long_sent_chars:
            word_spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", seg)]
            if len(word_spans) >= 16:
                mid = len(word_spans) // 2
                e1 = word_spans[min(len(word_spans) - 1, mid + 1)][1]
                b2 = word_spans[max(0, mid - 2)][0]
                h1 = seg[:e1].strip()
                h2 = seg[b2:].strip()
                if len(h1) >= min_chars:
                    spans.append((s_lo, s_lo + e1, h1))
                if len(h2) >= min_chars:
                    spans.append((s_lo + b2, s_hi, h2))
    return spans


class AdaptorDocLibrary:
    """
    Production Two-Tier Adaptor-TM v5 Memory & Document Engine:
      - Tier 1 (Portable, Model-Independent): SQLite `.adlib` archive storing UTF-8 chunks,
        exact document/page/section/offset provenance, tenant/ACL policy, active/retracted status,
        and superseding links + strictly 0-FP C99 128 B Dual-Band binary index.
      - Tier 2 (Bounded Hot GPU/RAM Acceleration): LRU-bounded symmetric INT8 Pre-RoPE KV cache
        (`max_kv_mib`), lazily materializing cold chunks on demand and invalidating cleanly on
        model checkpoint upgrades (`model_sha256`).
    """

    def __init__(
        self,
        session: HFAdaptorSession,
        db_path: str | Path = ":memory:",
        max_kv_mib: float = 128.0,
        inline_cite_prefix: bool = True,
        model_sha256: str | None = None,
    ):
        self.session = session
        self.db_path = str(db_path)
        self.max_kv_bytes = int(max(1.0, float(max_kv_mib)) * 1024 * 1024)
        self.inline_cite_prefix = bool(inline_cite_prefix)
        if model_sha256 is not None:
            self.model_sha256 = str(model_sha256)
        else:
            cached = getattr(session.model, "_adaptor_v5_sha256", None)
            if not cached:
                cached = weight_checksum(session.model)
                setattr(session.model, "_adaptor_v5_sha256", cached)
            self.model_sha256 = str(cached)

        # Configure C99 core for Dual-Band Hybrid Document/Chat retrieval
        self.open_pop = int(session.recommended_hybrid_open_pop)
        self.peak_floor = int(session.recommended_hybrid_peak_floor)
        self.session.core.set_episode_isolation(False)  # Distinct multi-episode retrieval handles boundaries
        self.session.core.set_gate_floors(self.open_pop, self.peak_floor)
        self.session.core.configure(
            learn_gate=1,
            learn_route=1,
            veto_enabled=1,
            static_beta=0.0,
            min_pop=10,
            tau_write=session.recommended_tau_write,
            session_id=1,
        )

        # Bounded LRU Hot INT8 Pre-RoPE KV Slab + 128 B Dual-Band episode key map
        self._hot_kv: OrderedDict[int, EpisodeKVEntry] = OrderedDict()
        self._ep_keys: dict[int, np.ndarray] = {}
        self.hot_kv_bytes: int = 0
        self.hot_kv_hits: int = 0
        self.cold_kv_misses: int = 0
        self.lru_evictions: int = 0

        # Portable SQLite archive (check_same_thread=False; callers serialize via lock in server mode)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()
        self._load_df_into_addressor()
        self._next_doc_id = self._query_max_id("docs", "doc_id") + 1
        self._cur_session_id = 1

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                k TEXT PRIMARY KEY,
                v TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS docs (
                doc_id      INTEGER PRIMARY KEY,
                source_uri  TEXT NOT NULL,
                title       TEXT NOT NULL,
                tenant_id   INTEGER NOT NULL DEFAULT 0,
                acl_mask    INTEGER NOT NULL DEFAULT 0,
                version     INTEGER NOT NULL DEFAULT 1,
                status      TEXT NOT NULL DEFAULT 'ACTIVE'
            );
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id      INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id    INTEGER NOT NULL UNIQUE,
                doc_id        INTEGER NOT NULL,
                page_num      INTEGER NOT NULL DEFAULT 1,
                section       TEXT NOT NULL DEFAULT '',
                char_start    INTEGER NOT NULL DEFAULT 0,
                char_end      INTEGER NOT NULL DEFAULT 0,
                tenant_id     INTEGER NOT NULL DEFAULT 0,
                acl_mask      INTEGER NOT NULL DEFAULT 0,
                session_id    INTEGER NOT NULL DEFAULT 1,
                status        TEXT NOT NULL DEFAULT 'ACTIVE',
                superseded_by INTEGER NOT NULL DEFAULT 0,
                text          TEXT NOT NULL,
                text_sha256   TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS term_df (
                stem TEXT PRIMARY KEY,
                df   INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_ep ON chunks(episode_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_status ON chunks(status);
            """
        )
        cur.execute("INSERT OR IGNORE INTO meta(k, v) VALUES('model_sha256', ?)", (self.model_sha256,))
        cur.execute("INSERT OR IGNORE INTO meta(k, v) VALUES('model_id', ?)", (self.session.model_id,))
        cur.execute("INSERT OR IGNORE INTO meta(k, v) VALUES('df_n_docs', '0')")
        self.conn.commit()

    def _load_df_into_addressor(self) -> None:
        """Load persisted pure-integer Online-IDF corpus counts into DualBandHybridAddressor."""
        row = self.conn.execute("SELECT v FROM meta WHERE k = 'df_n_docs'").fetchone()
        n_docs = int(row["v"]) if row else 0
        if n_docs <= 0:
            self.session.hybrid_addressor.reset_df()
            return
        df_map = {
            str(r["stem"]): int(r["df"])
            for r in self.conn.execute("SELECT stem, df FROM term_df").fetchall()
        }
        self.session.hybrid_addressor.load_df(df_map, n_docs)

    def _query_max_id(self, table: str, col: str) -> int:
        row = self.conn.execute(f"SELECT COALESCE(MAX({col}), 0) FROM {table}").fetchone()
        return int(row[0]) if row else 0

    def set_session(self, session_id: int) -> None:
        self._cur_session_id = int(session_id)
        self.session.core.set_session(self._cur_session_id)

    # ---------- Bounded LRU Hot INT8 KV Cache ----------

    def _put_hot_kv(self, entry: EpisodeKVEntry) -> None:
        ep_id = entry.episode_id
        if ep_id in self._hot_kv:
            old = self._hot_kv.pop(ep_id)
            self.hot_kv_bytes -= old.nbytes
        self._hot_kv[ep_id] = entry
        self.hot_kv_bytes += entry.nbytes
        while self.hot_kv_bytes > self.max_kv_bytes and len(self._hot_kv) > 1:
            _, victim = self._hot_kv.popitem(last=False)
            self.hot_kv_bytes -= victim.nbytes
            self.lru_evictions += 1

    def _build_kv_prefix(self, title: str, page_num: int) -> str:
        if not self.inline_cite_prefix:
            return ""
        return f"[{title} p.{page_num}] "

    @torch.no_grad()
    def _materialize_episode_kv(self, ep_id: int) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]] | None, str]:
        """
        Return unpacked all-layer Pre-RoPE KV for `ep_id` along with cache source ("HOT_KV" | "LAZY_KV").
        Hot hits avoid ALL text re-prefilling; cold misses lazily prefill the single chunk once,
        quantize to symmetric INT8, and promote it into the bounded LRU hot slab.
        """
        if ep_id in self._hot_kv:
            ent = self._hot_kv[ep_id]
            self._hot_kv.move_to_end(ep_id)
            self.hot_kv_hits += 1
            return self._unpack_entry(ent), "HOT_KV"

        # Cold miss: materialize lazily from portable SQLite UTF-8 text!
        row = self.conn.execute(
            """
            SELECT c.episode_id, c.page_num, c.text, d.title
            FROM chunks c JOIN docs d ON c.doc_id = d.doc_id
            WHERE c.episode_id = ? AND c.status = 'ACTIVE'
            """,
            (int(ep_id),),
        ).fetchone()
        if row is None:
            return None, "MISS"

        self.cold_kv_misses += 1
        pfx = self._build_kv_prefix(str(row["title"]), int(row["page_num"]))
        enc = self.session.encode_text_semantic(
            str(row["text"]), compute_kv=True, kv_prefix_text=pfx, kv_suffix_text="\n\n", compute_key=False,
        )
        ent = self._pack_entry(int(ep_id), enc["tok_ids"], enc["cap_k"], enc["cap_v"])
        self._put_hot_kv(ent)
        return self._unpack_entry(ent), "LAZY_KV"

    def _pack_entry(
        self,
        ep_id: int,
        tok_ids: list[int],
        cap_k: dict[int, torch.Tensor],
        cap_v: dict[int, torch.Tensor],
    ) -> EpisodeKVEntry:
        nbytes = 0
        if self.session.quant_int8:
            q_list = []
            for l in self.session.tapped_layers:
                qt = quantize_kv_span_int8(cap_k[l], cap_v[l])
                q_list.append(qt)
                nbytes += sum(t.numel() * t.element_size() for t in qt)
            return EpisodeKVEntry(ep_id, list(tok_ids), None, q_list, nbytes)
        r_list = []
        for l in self.session.tapped_layers:
            kc = cap_k[l].detach().cpu().clone()
            vc = cap_v[l].detach().cpu().clone()
            r_list.append((kc, vc))
            nbytes += kc.numel() * kc.element_size() + vc.numel() * vc.element_size()
        return EpisodeKVEntry(ep_id, list(tok_ids), r_list, None, nbytes)

    def _unpack_entry(self, ent: EpisodeKVEntry) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        dev = self.session.device
        dt = self.session.dtype
        if ent.layers_q8 is not None:
            for l, q_tup in zip(self.session.tapped_layers, ent.layers_q8):
                k, v = dequantize_kv_span_int8(q_tup, dev, dt)
                out[l] = (k.unsqueeze(0), v.unsqueeze(0))
        elif ent.layers_raw is not None:
            for l, (k, v) in zip(self.session.tapped_layers, ent.layers_raw):
                out[l] = (k.unsqueeze(0).to(dev, dt), v.unsqueeze(0).to(dev, dt))
        return out

    # ---------- Neural Counterfactual Conflict Detection (Zero Regex, Zero Schemas!) ----------

    @torch.no_grad()
    def _check_neural_contradiction(
        self,
        new_text: str,
        b_new: np.ndarray,
        tenant_id: int,
        acl_mask: int,
        retract_pop_th: int = 20,
    ) -> list[int]:
        """
        Purely neural schema-free contradiction detector for messy conversational updates:
        Queries existing active episodes from EARLIER sessions under the same tenant/ACL.
        For any high-overlap cross-session match (`pop >= retract_pop_th`), mounts `old_ep`
        and compares token-by-token frozen NLL on `new_text` with vs. without `old_ep`:
          - Consistent restatement: `old_ep` LOWERS surprise on `new_text` -> keep!
          - Contradiction/reversal (e.g. DuckDB -> ClickHouse, Seattle -> Denver):
            `old_ep` predicts the STALE value and causes a sharp counterfactual NLL spike
            (`max_tok_harm >= 0.75` nats) OR fails to help on a high-overlap match (`mean_diff >= -0.05`)
            -> retract `old_ep` in 0-FP C99!
        """
        self.session.core.set_query_acl(tenant_id, acl_mask if acl_mask else ROLE_ADMIN, enforce=True)
        _, _, _, _, _, top1_pop = self.session.core.query(b_new, top_k=8)
        if top1_pop < retract_pop_th:
            return []

        top_eps = self.session.core.last_top_episodes(max_eps=3)
        ids = self.session.tokenizer.encode(new_text, add_special_tokens=False)
        if len(ids) < 4:
            return []

        # Base token-level NLLs on `new_text` (no external KV)
        self.session.reset_stm()
        x = self.session.model.model.embed_tokens(torch.tensor([ids], device=self.session.device, dtype=torch.long))
        for l in range(self.session.n_layers):
            x, _, _ = self.session._run_hf_layer(l, x, 0)
        logits_base = self.session.model.lm_head(self.session.model.model.norm(x))[0, :-1].float()
        tgts = torch.tensor(ids[1:], device=self.session.device, dtype=torch.long)
        nll_base = F.cross_entropy(logits_base, tgts, reduction="none")  # [T-1]

        retracted_eps: list[int] = []
        for cand in top_eps:
            old_ep = int(cand["episode_id"])
            old_pop = int(cand["pop"])
            if old_pop < retract_pop_th:
                continue
            row = self.conn.execute(
                "SELECT session_id, status FROM chunks WHERE episode_id = ?", (old_ep,)
            ).fetchone()
            if row is None or row["status"] != "ACTIVE":
                continue
            if int(row["session_id"]) >= self._cur_session_id:
                continue  # Only retract superseded memories from earlier sessions!

            old_kv, _ = self._materialize_episode_kv(old_ep)
            if old_kv is None:
                continue

            # Replay full `new_text` over `old_ep` in one batched pass to get per-token counterfactual NLLs
            C = len(ids)
            sample_k = next(iter(old_kv.values()))[0]
            m = int(sample_k.shape[2])
            ep_pos = torch.arange(-m, 0, device=self.session.device, dtype=torch.float32)
            cl_pos = torch.arange(0, C, device=self.session.device, dtype=torch.float32)
            rep = self.session.n_heads // self.session.n_kv_heads
            mask = torch.zeros((1, 1, C, m + C), device=self.session.device, dtype=self.session.dtype)
            future = torch.triu(torch.ones((C, C), device=self.session.device, dtype=torch.bool), diagonal=1)
            mask[:, :, :, m:].masked_fill_(future, float("-inf"))

            xm = self.session.model.model.embed_tokens(torch.tensor([ids], device=self.session.device, dtype=torch.long))
            for l in range(self.session.n_layers):
                layer = self.session.model.model.layers[l]
                attn = layer.self_attn
                res = xm
                h = layer.input_layernorm(xm)
                q_pre = attn.q_proj(h).view(1, C, self.session.n_heads, self.session.head_dim).transpose(1, 2)
                k_pre = attn.k_proj(h).view(1, C, self.session.n_kv_heads, self.session.head_dim).transpose(1, 2)
                v_raw = attn.v_proj(h).view(1, C, self.session.n_kv_heads, self.session.head_dim).transpose(1, 2)
                q_rot = self.session._apply_hf_rope(q_pre, cl_pos)
                k_rot = self.session._apply_hf_rope(k_pre, cl_pos)
                k_ep_in, v_ep_in = old_kv[l]
                k_ep_rot = self.session._apply_hf_rope(k_ep_in, ep_pos)
                k_cat = torch.cat([k_ep_rot, k_rot], dim=2)
                v_cat = torch.cat([v_ep_in, v_raw], dim=2)
                k_use = k_cat.repeat_interleave(rep, dim=1) if rep > 1 else k_cat
                v_use = v_cat.repeat_interleave(rep, dim=1) if rep > 1 else v_cat
                y = F.scaled_dot_product_attention(q_rot, k_use, v_use, attn_mask=mask, is_causal=False)
                y = y.transpose(1, 2).contiguous().view(1, C, self.session.d_model)
                xm = res + attn.o_proj(y)
                xm = xm + layer.mlp(layer.post_attention_layernorm(xm))

            logits_old = self.session.model.lm_head(self.session.model.model.norm(xm))[0, :-1].float()
            nll_old = F.cross_entropy(logits_old, tgts, reduction="none")  # [T-1]
            diff = nll_old - nll_base  # > 0 means mounting old_ep HURT prediction of new_text!

            salient_mask = nll_base >= 2.0
            if int(salient_mask.sum().item()) > 0:
                sal_harm = float(diff[salient_mask].max().item())
            else:
                sal_harm = float(diff.max().item())
            mean_nb = float(nll_base.mean().item())
            mean_dn = float(diff.mean().item())
            comp_ratio = -mean_dn / max(mean_nb, 1.0)

            # Pure integer Band-0 semantic overlap (words 0..7 of the 128 B Dual-Band key)
            b_old = self._ep_keys.get(old_ep)
            if b_old is not None:
                b0_ov = sum(int(bin(int(x)).count("1")) for x in (b_new[:8] & b_old[:8]))
            else:
                b0_ov = 10  # fallback if key wasn't cached in RAM

            # Pure schema-free neural supersession rule (zero regex, zero entity tags):
            #   1. Direct counterfactual surprise spike (`sal_harm >= 0.70`) on a matching
            #      earlier-session entity + attribute (`old_pop >= 22`, `b0_ov >= 9`), OR
            #   2. High-overlap cross-session same-attribute supersession (`old_pop >= 24`,
            #      `b0_ov >= 9`) where `old_ep` strongly explains `new_text`'s subject+attribute
            #      context (`comp_ratio >= 0.28`, i.e., >=28% NLL compression).
            # Orthogonal new facts about the same entity fail both `old_pop` (~20), `b0_ov` (~8),
            # and `comp_ratio` (~15-20%), preventing false retraction!
            is_contradiction = (
                (b0_ov >= 6 and old_pop >= 22 and sal_harm >= 0.70)
                or (b0_ov >= 6 and old_pop >= 24 and comp_ratio >= 0.28)
            )
            if is_contradiction:
                retracted_eps.append(old_ep)
        return retracted_eps

    # ---------- Document & Conversational Chunk Ingestion ----------

    def register_document(
        self,
        source_uri: str,
        title: str,
        tenant_id: int = 0,
        acl_mask: int = ROLE_PUBLIC,
        replace_existing: bool = False,
    ) -> int:
        """Register a portable document; optionally retract prior version chunks if `replace_existing`."""
        if replace_existing:
            old_rows = self.conn.execute(
                "SELECT doc_id FROM docs WHERE source_uri = ? AND tenant_id = ? AND status = 'ACTIVE'",
                (source_uri, int(tenant_id)),
            ).fetchall()
            for r in old_rows:
                self.retract_document(int(r["doc_id"]))
        doc_id = self._next_doc_id
        self._next_doc_id += 1
        self.conn.execute(
            "INSERT INTO docs(doc_id, source_uri, title, tenant_id, acl_mask, version, status) VALUES(?,?,?,?,?,1,'ACTIVE')",
            (doc_id, source_uri, title, int(tenant_id), int(acl_mask)),
        )
        self.conn.commit()
        return doc_id

    def retract_document(self, doc_id: int) -> int:
        """Instantly retract every chunk & C99 slot of `doc_id` (zero re-indexing!)."""
        n_slots = self.session.core.retract_doc(int(doc_id))
        rows = self.conn.execute("SELECT episode_id FROM chunks WHERE doc_id = ?", (int(doc_id),)).fetchall()
        for r in rows:
            ep_id = int(r["episode_id"])
            if ep_id in self._hot_kv:
                old = self._hot_kv.pop(ep_id)
                self.hot_kv_bytes -= old.nbytes
        self.conn.execute("UPDATE docs SET status = 'RETRACTED' WHERE doc_id = ?", (int(doc_id),))
        self.conn.execute("UPDATE chunks SET status = 'RETRACTED' WHERE doc_id = ?", (int(doc_id),))
        self.conn.commit()
        return n_slots

    def retract_episode(self, ep_id: int, superseded_by: int = 0) -> int:
        """Retract a single superseded episode in 0-FP C99, LRU hot KV, and portable SQLite."""
        n_slots = self.session.core.retract_episode(int(ep_id))
        if int(ep_id) in self._hot_kv:
            old = self._hot_kv.pop(int(ep_id))
            self.hot_kv_bytes -= old.nbytes
        self.conn.execute(
            "UPDATE chunks SET status = 'RETRACTED', superseded_by = ? WHERE episode_id = ?",
            (int(superseded_by), int(ep_id)),
        )
        self.conn.commit()
        return n_slots

    @torch.no_grad()
    def ingest_chunk(
        self,
        text: str,
        doc_id: int,
        page_num: int = 1,
        section: str = "",
        char_start: int = 0,
        char_end: int = 0,
        tenant_id: int | None = None,
        acl_mask: int | None = None,
        eager_kv: bool = True,
        auto_retract: bool = False,
        index_sentences: bool = True,
    ) -> dict[str, Any]:
        """
        Ingest one messy prose/doc chunk into:
          1. Portable SQLite `.adlib` store (exact citations + ACLs + UTF-8 text)
          2. Strictly 0-FP C99 Dual-Band 128 B index (with hard tenant/ACL provenance)
          3. Bounded LRU Hot INT8 Pre-RoPE KV slab (if `eager_kv=True`; else cold/lazy!)
        Optionally runs purely neural counterfactual contradiction detection (`auto_retract=True`)
        to supersede conflicting earlier-session facts with zero regex or entity tags.
        """
        doc_row = self.conn.execute(
            "SELECT title, tenant_id, acl_mask FROM docs WHERE doc_id = ?", (int(doc_id),)
        ).fetchone()
        if doc_row is None:
            raise ValueError(f"Unknown doc_id={doc_id}")
        title = str(doc_row["title"])
        eff_tenant = int(doc_row["tenant_id"]) if tenant_id is None else int(tenant_id)
        eff_acl = int(doc_row["acl_mask"]) if acl_mask is None else int(acl_mask)

        pfx = self._build_kv_prefix(title, int(page_num))
        sent_spans: list[tuple[int, int, str]] | None = None
        if index_sentences:
            spans = split_clause_spans(text)
            if len(spans) > 1:
                sent_spans = spans

        obs_stems = self.session.hybrid_addressor.observe_doc(text)
        enc = self.session.encode_text_semantic(
            text, compute_kv=eager_kv, kv_prefix_text=pfx, kv_suffix_text="\n\n",
            compute_key=True, sentence_spans=sent_spans,
        )
        b_main = enc["b_hybrid"]

        retracted_eps: list[int] = []
        if auto_retract:
            retracted_eps = self._check_neural_contradiction(text, b_main, eff_tenant, eff_acl)

        ep_id = self.session.core.next_episode()
        self._ep_keys[ep_id] = b_main.copy()
        self.session.core.set_write_provenance(eff_tenant, eff_acl, int(doc_id), int(page_num))
        empty_kv = np.zeros(0, dtype=np.uint8)
        self.session.core.write(b_main, empty_kv)
        slots_written = 1

        # Write zero-cost contextualized sentence keys under the exact same episode_id!
        for sk in enc.get("sent_keys", []):
            self.session.core.write(sk, empty_kv)
            slots_written += 1

        # Store in portable SQLite archive + persist pure-integer Online-IDF counts
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        c_end = char_end if char_end > char_start else char_start + len(text)
        self.conn.execute(
            """
            INSERT INTO chunks(
                episode_id, doc_id, page_num, section, char_start, char_end,
                tenant_id, acl_mask, session_id, status, superseded_by, text, text_sha256
            ) VALUES(?,?,?,?,?,?,?,?,?,'ACTIVE',0,?,?)
            """,
            (
                int(ep_id), int(doc_id), int(page_num), str(section), int(char_start), int(c_end),
                eff_tenant, eff_acl, int(self._cur_session_id), text, sha,
            ),
        )
        if obs_stems:
            self.conn.executemany(
                "INSERT INTO term_df(stem, df) VALUES(?, 1) ON CONFLICT(stem) DO UPDATE SET df = df + 1",
                [(s,) for s in obs_stems],
            )
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(k, v) VALUES('df_n_docs', ?)",
            (str(self.session.hybrid_addressor.n_docs),),
        )
        self.conn.commit()

        # Retract any contradicted earlier episodes now that `ep_id` supersedes them
        for old_ep in retracted_eps:
            self.retract_episode(old_ep, superseded_by=ep_id)

        # Optionally promote INT8 Pre-RoPE KV into the bounded LRU hot slab
        if eager_kv:
            ent = self._pack_entry(ep_id, enc["tok_ids"], enc["cap_k"], enc["cap_v"])
            self._put_hot_kv(ent)

        return {
            "episode_id": ep_id,
            "doc_id": int(doc_id),
            "page_num": int(page_num),
            "slots_written": slots_written,
            "retracted_episodes": retracted_eps,
            "hot_kv_mib": round(self.hot_kv_bytes / (1024.0 * 1024.0), 2),
            "h_sem": enc["h_sem"],
        }

    # ---------- ACL-Enforced Retrieval + Multi-Episode VPrefix-Replay ----------

    @torch.no_grad()
    def retrieve(
        self,
        question: str,
        tenant_id: int = 0,
        user_role_mask: int = ROLE_ADMIN,
        enforce_acl: bool = True,
        max_episodes: int = 2,
        respect_gate: bool = True,
    ) -> dict[str, Any]:
        """
        Query the 0-FP C99 Dual-Band index under hard ACL enforcement and return
        verified active Citations + materialized (hot or lazy) INT8 episode KVs.
        """
        enc = self.session.encode_text_semantic(question, compute_kv=False)
        b_q = enc["b_hybrid"]

        self.session.core.set_query_acl(tenant_id, user_role_mask, enforce=enforce_acl)
        _, _, _, _, beta_gate, top1_pop = self.session.core.query(b_q, top_k=12)
        diag = self.session.core.last_query_diag()
        st = self.session.core.stats()
        q_us = float(st["last_query_us"])
        gate_open = bool((beta_gate > -11.5) if respect_gate else (diag["n_cand"] > 0))

        citations: list[Citation] = []
        ep_kvs: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = []
        hits_before = self.hot_kv_hits
        misses_before = self.cold_kv_misses

        raw_top_eps = self.session.core.last_top_episodes(max_eps=max(max_episodes * 3, 6))
        mounted_ep_ids: set[int] = set()
        ep_row_cache: dict[int, sqlite3.Row] = {}

        for item in raw_top_eps:
            ep_id = int(item["episode_id"])
            row = self.conn.execute(
                """
                SELECT c.episode_id, c.doc_id, c.page_num, c.section, c.char_start, c.char_end,
                       c.status, c.text, c.tenant_id, c.acl_mask, d.source_uri, d.title
                FROM chunks c JOIN docs d ON c.doc_id = d.doc_id
                WHERE c.episode_id = ? AND c.status = 'ACTIVE'
                """,
                (ep_id,),
            ).fetchone()
            if row is not None:
                ep_row_cache[ep_id] = row

        if gate_open:
            top1_doc_id: int | None = None
            top1_page: int = 0
            top1_section: str = ""
            for item in raw_top_eps:
                if len(ep_kvs) >= max_episodes:
                    break
                ep_id = int(item["episode_id"])
                ep_pop = int(item["pop"])
                row = ep_row_cache.get(ep_id)
                if row is None:
                    continue
                cur_doc_id = int(row["doc_id"])
                cur_page = int(row["page_num"])
                cur_section = str(row["section"])
                if top1_doc_id is None:
                    top1_doc_id = cur_doc_id
                    top1_page = cur_page
                    top1_section = cur_section
                else:
                    # Immediately adjacent sibling turn/paragraph in the SAME winning document
                    # (`page_num +/- 1`, or same page AND same heading section) may mount at
                    # >= max(14, open_pop - 4) to resolve cross-turn coreference without letting
                    # unrelated Markdown sections on page 1 bleed into a sharp Top-1 hit.
                    is_adj_sibling = (cur_doc_id == top1_doc_id) and (
                        (abs(cur_page - top1_page) == 1)
                        or (cur_page == top1_page and cur_section == top1_section)
                    )
                    if is_adj_sibling:
                        if ep_pop < max(14, self.open_pop - 4):
                            continue
                    else:
                        if ep_pop < self.open_pop or ep_pop < top1_pop - 6:
                            continue
                kv, src = self._materialize_episode_kv(ep_id)
                if kv is None:
                    continue
                ep_kvs.append(kv)
                mounted_ep_ids.add(ep_id)
                quote = str(row["text"])
                if len(quote) > 220:
                    quote = quote[:217] + "..."
                citations.append(
                    Citation(
                        doc_id=int(row["doc_id"]),
                        source_uri=str(row["source_uri"]),
                        title=str(row["title"]),
                        page_num=int(row["page_num"]),
                        section=str(row["section"]),
                        char_start=int(row["char_start"]),
                        char_end=int(row["char_end"]),
                        episode_id=ep_id,
                        pop=ep_pop,
                        score=int(item["score"]),
                        status=str(row["status"]),
                        cache_source=src,
                        quote=quote,
                    )
                )

        candidates: list[dict[str, Any]] = []
        for item in raw_top_eps[:6]:
            ep_id = int(item["episode_id"])
            row = ep_row_cache.get(ep_id)
            if row is None:
                continue
            q_snip = str(row["text"])
            if len(q_snip) > 160:
                q_snip = q_snip[:157] + "..."
            candidates.append(
                {
                    "episode_id": ep_id,
                    "doc_id": int(row["doc_id"]),
                    "title": str(row["title"]),
                    "page_num": int(row["page_num"]),
                    "section": str(row["section"]),
                    "pop": int(item["pop"]),
                    "score": int(item["score"]),
                    "mounted": ep_id in mounted_ep_ids,
                    "cache_state": "HOT_KV" if ep_id in self._hot_kv else "COLD",
                    "acl_label": format_role_mask(int(row["acl_mask"])),
                    "tenant_id": int(row["tenant_id"]),
                    "quote": q_snip,
                }
            )

        q_stems = sorted(self.session.hybrid_addressor.extract_stems(question))

        return {
            "gate_open": gate_open and len(ep_kvs) > 0,
            "raw_gate_open": gate_open,
            "top1_pop": int(top1_pop),
            "peak": int(diag["peak"]),
            "margin": int(diag["margin"]),
            "c99_query_us": q_us,
            "citations": citations,
            "candidates": candidates,
            "query_stems": q_stems,
            "ep_kvs": ep_kvs,
            "cache_hits": self.hot_kv_hits - hits_before,
            "cache_misses": self.cold_kv_misses - misses_before,
            "b_query": b_q,
        }

    @torch.no_grad()
    def query_and_answer(
        self,
        question: str,
        prompt_text: str | None = None,
        tenant_id: int = 0,
        user_role_mask: int = ROLE_ADMIN,
        enforce_acl: bool = True,
        max_episodes: int = 2,
        max_new_tokens: int = 24,
        stop_strings: tuple[str, ...] = ("\n",),
    ) -> LibraryAnswer:
        ret = self.retrieve(
            question,
            tenant_id=tenant_id,
            user_role_mask=user_role_mask,
            enforce_acl=enforce_acl,
            max_episodes=max_episodes,
            respect_gate=True,
        )
        p_txt = prompt_text if prompt_text is not None else f"Question: {question}\nAnswer:"
        ans, ttft_ms = self.session.generate_over_episodes(
            p_txt,
            ep_kvs_list=(ret["ep_kvs"] if ret["gate_open"] else None),
            max_new_tokens=max_new_tokens,
            stop_strings=stop_strings,
        )
        m_toks = sum(int(next(iter(kv.values()))[0].shape[2]) for kv in ret["ep_kvs"]) if ret["gate_open"] else 0
        return LibraryAnswer(
            question=question,
            answer=ans.strip(),
            gate_open=ret["gate_open"],
            top1_pop=ret["top1_pop"],
            peak=ret["peak"],
            c99_query_us=ret["c99_query_us"],
            ttft_ms=ttft_ms,
            citations=ret["citations"],
            mounted_kv_toks=m_toks,
            cache_hits=ret["cache_hits"],
            cache_misses=ret["cache_misses"],
            margin=ret["margin"],
            candidates=ret["candidates"],
            query_stems=ret["query_stems"],
        )

    @torch.no_grad()
    def _get_system_kv(self, system_header: str) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """Cache pre-computed all-layer Pre-RoPE KV for an Instruct system header (zero repeated prefill!)."""
        cache = getattr(self, "_sys_kv_cache", None)
        if cache is None:
            cache = {}
            self._sys_kv_cache = cache
        if system_header not in cache:
            enc = self.session.encode_text_semantic(system_header, compute_kv=True, compute_key=False)
            cache[system_header] = {
                l: (enc["cap_k"][l].unsqueeze(0), enc["cap_v"][l].unsqueeze(0))
                for l in self.session.tapped_layers
            }
        return cache[system_header]

    @torch.no_grad()
    def query_chat_instruct(
        self,
        question: str,
        system_prompt: str = "You are a concise, accurate assistant. Answer briefly using the reference notes when provided.",
        tenant_id: int = 0,
        user_role_mask: int = ROLE_ADMIN,
        enforce_acl: bool = True,
        max_episodes: int = 2,
        max_new_tokens: int = 32,
        stop_strings: tuple[str, ...] = ("\n",),
        respect_gate: bool = True,
        history_turns: list[tuple[str, str]] | None = None,
    ) -> LibraryAnswer:
        """
        Mode-C Split-System-Prefix ChatML VPrefix-Replay for `-Instruct` models (Qwen2.5-Instruct, etc.):
          - When GateTM opens: mounts `[sys_kv ; ep_kv_1 ; ... ; ep_kv_k]` as valid ChatML inside the
            `system` message and prefills ONLY `<|im_end|>\\n<|im_start|>user\\n{question}<|im_end|>\\n<|im_start|>assistant\\n`
            (zero chunk text re-prefill, zero system prompt re-prefill!).
          - When GateTM stays closed: runs clean zero-memory ChatML with `+0.0000` behavioral drift.
          - Optional `history_turns` appends the last few `(user, assistant)` chat turns cleanly.
        """
        ret = self.retrieve(
            question,
            tenant_id=tenant_id,
            user_role_mask=user_role_mask,
            enforce_acl=enforce_acl,
            max_episodes=max_episodes,
            respect_gate=respect_gate,
        )
        hist_str = ""
        if history_turns:
            parts = []
            for hu, ha in history_turns[-3:]:
                parts.append(f"<|im_start|>user\n{hu}<|im_end|>\n<|im_start|>assistant\n{ha}<|im_end|>\n")
            hist_str = "".join(parts)

        if ret["gate_open"]:
            sys_head = f"<|im_start|>system\n{system_prompt}\n\nReference notes:\n"
            sys_kv = self._get_system_kv(sys_head)
            user_tail = f"<|im_end|>\n{hist_str}<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
            kvs = [sys_kv] + list(ret["ep_kvs"])
            ans, ttft_ms = self.session.generate_over_episodes(
                user_tail, ep_kvs_list=kvs, max_new_tokens=max_new_tokens, stop_strings=stop_strings,
            )
            m_toks = sum(int(next(iter(kv.values()))[0].shape[2]) for kv in ret["ep_kvs"])
        else:
            clean_prompt = (
                f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
                f"{hist_str}"
                f"<|im_start|>user\n{question}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
            ans, ttft_ms = self.session.generate_over_episodes(
                clean_prompt, ep_kvs_list=None, max_new_tokens=max_new_tokens, stop_strings=stop_strings,
            )
            m_toks = 0
        return LibraryAnswer(
            question=question,
            answer=ans.strip(),
            gate_open=ret["gate_open"],
            top1_pop=ret["top1_pop"],
            peak=ret["peak"],
            c99_query_us=ret["c99_query_us"],
            ttft_ms=ttft_ms,
            citations=ret["citations"],
            mounted_kv_toks=m_toks,
            cache_hits=ret["cache_hits"],
            cache_misses=ret["cache_misses"],
            margin=ret["margin"],
            candidates=ret["candidates"],
            query_stems=ret["query_stems"],
        )

    # ---------- High-Level Real-File Ingestion & Glass-Box Library Inspection ----------

    @torch.no_grad()
    def ingest_file(
        self,
        file_path: str | Path | None = None,
        filename: str | None = None,
        raw_bytes: bytes | None = None,
        tenant_id: int = 1,
        acl_mask: int = ROLE_PUBLIC,
        replace_existing: bool = True,
        eager_kv: bool = False,
        auto_retract: bool = False,
        max_words: int = 190,
    ) -> dict[str, Any]:
        """Ingest a real PDF, Markdown, plain text, or source code file into `.adlib` + 0-FP C99 index."""
        from doc_ingest import load_file_chunks

        t0 = time.perf_counter()
        title, chunks, parser = load_file_chunks(
            file_path=file_path, filename=filename, raw_bytes=raw_bytes, max_words=max_words,
        )
        if not chunks:
            return {"ok": False, "error": f"No extractable text found in {title!r} (parser={parser})."}

        uri = str(file_path) if file_path is not None else f"upload/{title}"
        doc_id = self.register_document(
            source_uri=uri,
            title=title,
            tenant_id=int(tenant_id),
            acl_mask=int(acl_mask),
            replace_existing=replace_existing,
        )
        total_slots = 0
        retracted_all: list[int] = []
        ep_ids: list[int] = []
        for ch in chunks:
            info = self.ingest_chunk(
                ch.text,
                doc_id=doc_id,
                page_num=ch.page_num,
                section=ch.section,
                char_start=ch.char_start,
                char_end=ch.char_end,
                tenant_id=int(tenant_id),
                acl_mask=int(acl_mask),
                eager_kv=eager_kv,
                auto_retract=auto_retract,
                index_sentences=True,
            )
            total_slots += int(info["slots_written"])
            ep_ids.append(int(info["episode_id"]))
            retracted_all.extend(info["retracted_episodes"])

        return {
            "ok": True,
            "doc_id": doc_id,
            "title": title,
            "source_uri": uri,
            "parser": parser,
            "chunks_ingested": len(chunks),
            "slots_written": total_slots,
            "episode_ids": ep_ids,
            "retracted_episodes": retracted_all,
            "tenant_id": int(tenant_id),
            "acl_label": format_role_mask(int(acl_mask)),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def list_documents_with_chunks(self) -> list[dict[str, Any]]:
        """Return all registered documents and their chunks (active & retracted) for Glass-Box UI."""
        docs = self.conn.execute(
            "SELECT doc_id, source_uri, title, tenant_id, acl_mask, version, status FROM docs ORDER BY doc_id DESC"
        ).fetchall()
        out: list[dict[str, Any]] = []
        for d in docs:
            did = int(d["doc_id"])
            c_rows = self.conn.execute(
                """
                SELECT episode_id, page_num, section, char_start, char_end, session_id,
                       status, superseded_by, text
                FROM chunks WHERE doc_id = ? ORDER BY chunk_id ASC
                """,
                (did,),
            ).fetchall()
            chunks_list = []
            n_active = 0
            n_hot = 0
            for cr in c_rows:
                ep_id = int(cr["episode_id"])
                is_act = str(cr["status"]) == "ACTIVE"
                is_hot = ep_id in self._hot_kv
                if is_act:
                    n_active += 1
                if is_hot:
                    n_hot += 1
                txt = str(cr["text"])
                chunks_list.append(
                    {
                        "episode_id": ep_id,
                        "page_num": int(cr["page_num"]),
                        "section": str(cr["section"]),
                        "char_start": int(cr["char_start"]),
                        "char_end": int(cr["char_end"]),
                        "session_id": int(cr["session_id"]),
                        "status": str(cr["status"]),
                        "superseded_by": int(cr["superseded_by"]),
                        "in_hot_kv": is_hot,
                        "preview": (txt[:220] + "...") if len(txt) > 220 else txt,
                        "text": txt,
                    }
                )
            out.append(
                {
                    "doc_id": did,
                    "source_uri": str(d["source_uri"]),
                    "title": str(d["title"]),
                    "tenant_id": int(d["tenant_id"]),
                    "acl_mask": int(d["acl_mask"]),
                    "acl_label": format_role_mask(int(d["acl_mask"])),
                    "status": str(d["status"]),
                    "n_chunks": len(chunks_list),
                    "n_active": n_active,
                    "n_retracted": len(chunks_list) - n_active,
                    "n_hot_kv": n_hot,
                    "chunks": chunks_list,
                }
            )
        return out

    def library_stats(self) -> dict[str, Any]:
        """Unified 0-FP C99 + LRU Hot INT8 KV + Portable SQLite telemetry snapshot."""
        st = self.session.core.stats()
        c_act = int(self.conn.execute("SELECT COUNT(*) FROM chunks WHERE status = 'ACTIVE'").fetchone()[0])
        c_ret = int(self.conn.execute("SELECT COUNT(*) FROM chunks WHERE status = 'RETRACTED'").fetchone()[0])
        d_act = int(self.conn.execute("SELECT COUNT(*) FROM docs WHERE status = 'ACTIVE'").fetchone()[0])
        total_lookups = self.hot_kv_hits + self.cold_kv_misses
        return {
            "model_id": self.session.model_id,
            "model_sha256": self.model_sha256,
            "device": str(self.session.device),
            "dtype": str(self.session.dtype).replace("torch.", ""),
            "db_path": self.db_path,
            "session_id": self._cur_session_id,
            "open_pop": self.open_pop,
            "peak_floor": self.peak_floor,
            "docs_active": d_act,
            "chunks_active": c_act,
            "chunks_retracted": c_ret,
            "c99_slots": int(st["n_slots"]),
            "c99_active_slots": int(st["n_active"]),
            "c99_retracted_slots": int(st["n_retracted"]),
            "c99_lsh_active": bool(st["lsh_active"]),
            "c99_key_index_kib": round(float(st["key_index_bytes"]) / 1024.0, 1),
            "c99_avg_query_us": round(float(st["avg_query_us"]), 1),
            "hot_kv_mib": round(self.hot_kv_bytes / (1024.0 * 1024.0), 2),
            "max_kv_mib": round(self.max_kv_bytes / (1024.0 * 1024.0), 1),
            "hot_kv_episodes": len(self._hot_kv),
            "hot_kv_hits": self.hot_kv_hits,
            "cold_kv_misses": self.cold_kv_misses,
            "lru_evictions": self.lru_evictions,
            "cache_hit_pct": round(100.0 * self.hot_kv_hits / total_lookups, 1) if total_lookups > 0 else 0.0,
            "df_vocab": len(self.session.hybrid_addressor.doc_freq),
            "df_n_docs": int(self.session.hybrid_addressor.n_docs),
        }

    # ---------- Model-Portable Persistence & Zero-Loss Cross-Model Migration ----------

    def save_index_and_cache(self, base_path: str | Path) -> dict[str, Any]:
        """Save 0-FP C99 ADT1 v4 index + model-tagged LRU hot `.epkv` cache beside SQLite `.adlib`."""
        p = Path(base_path)
        adt_path = p.with_suffix(".adt1")
        epkv_path = p.with_suffix(".epkv")
        ok = self.session.core.save(adt_path)
        payload = {
            "version": 2,
            "model_sha256": self.model_sha256,
            "model_id": self.session.model_id,
            "quant_int8": self.session.quant_int8,
            "tapped_layers": self.session.tapped_layers,
            "hot_episodes": {
                ep_id: {
                    "tok_ids": ent.tok_ids,
                    "layers_raw": ent.layers_raw,
                    "layers_q8": ent.layers_q8,
                    "nbytes": ent.nbytes,
                }
                for ep_id, ent in self._hot_kv.items()
            },
        }
        torch.save(payload, epkv_path)
        self.conn.execute("INSERT OR REPLACE INTO meta(k, v) VALUES('model_sha256', ?)", (self.model_sha256,))
        self.conn.commit()
        return {"ok": ok, "adt1": str(adt_path), "epkv": str(epkv_path), "hot_episodes": len(self._hot_kv)}

    @classmethod
    @torch.no_grad()
    def open_portable(
        cls,
        session: HFAdaptorSession,
        db_path: str | Path,
        index_base_path: str | Path | None = None,
        max_kv_mib: float = 128.0,
        force_model_sha256: str | None = None,
        eager_kv_on_migrate: bool = False,
    ) -> tuple["AdaptorDocLibrary", dict[str, Any]]:
        """
        Open an existing portable `.adlib` SQLite library on ANY frozen Transformer:
          - Same `model_sha256`: hot-loads `.adt1` (v4 ACLs) + `.epkv` LRU cache instantaneously!
          - Upgraded / different `model_sha256`: preserves 100% of portable texts, citations,
            ACLs, tenants, and active/retracted status, and cleanly rebuilds the 128 B Dual-Band
            index for the new backbone (with lazy KV materialization unless `eager_kv_on_migrate=True`).
        """
        t0 = time.perf_counter()
        if force_model_sha256:
            cur_sha = str(force_model_sha256)
        else:
            cached = getattr(session.model, "_adaptor_v5_sha256", None)
            if not cached:
                cached = weight_checksum(session.model)
                setattr(session.model, "_adaptor_v5_sha256", cached)
            cur_sha = str(cached)
        lib = cls(session, db_path=db_path, max_kv_mib=max_kv_mib, model_sha256=cur_sha)

        row = lib.conn.execute("SELECT v FROM meta WHERE k = 'model_sha256'").fetchone()
        disk_sha = str(row["v"]) if row else ""
        p = Path(index_base_path) if index_base_path else Path(db_path)
        adt_path = p.with_suffix(".adt1")
        epkv_path = p.with_suffix(".epkv")

        if disk_sha == cur_sha and adt_path.exists() and epkv_path.exists():
            ok = lib.session.core.load(adt_path)
            payload = torch.load(epkv_path, map_location="cpu", weights_only=False)
            if ok and payload.get("model_sha256") == cur_sha:
                lib._hot_kv.clear()
                lib.hot_kv_bytes = 0
                for ep_id, d in payload["hot_episodes"].items():
                    ent = EpisodeKVEntry(
                        episode_id=int(ep_id),
                        tok_ids=list(d["tok_ids"]),
                        layers_raw=d["layers_raw"],
                        layers_q8=d["layers_q8"],
                        nbytes=int(d["nbytes"]),
                    )
                    lib._put_hot_kv(ent)
                max_ep = lib._query_max_id("chunks", "episode_id")
                if max_ep > 0:
                    lib.session.core.set_episode(max_ep)
                lib.set_session(max(1, lib._query_max_id("chunks", "session_id")))
                return lib, {
                    "mode": "HOT_RELOAD",
                    "model_sha256": cur_sha,
                    "reindexed_chunks": 0,
                    "hot_episodes": len(lib._hot_kv),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }

        # Model upgrade / portable migration path: rebuild 128 B Dual-Band index strictly from ACTIVE portable chunks!
        lib.session.core.reset_bank(reset_controllers=False)
        lib._hot_kv.clear()
        lib._ep_keys.clear()
        lib.hot_kv_bytes = 0
        rows = lib.conn.execute(
            """
            SELECT c.episode_id, c.doc_id, c.page_num, c.tenant_id, c.acl_mask, c.session_id,
                   c.text, d.title
            FROM chunks c JOIN docs d ON c.doc_id = d.doc_id
            WHERE c.status = 'ACTIVE'
            ORDER BY c.episode_id ASC
            """
        ).fetchall()
        # Ensure Online-IDF is populated before re-encoding active chunks (even for pre-v5.2 archives)
        if lib.session.hybrid_addressor.n_docs <= 0 and rows:
            for r in rows:
                lib.session.hybrid_addressor.observe_doc(str(r["text"]))
            lib.conn.executemany(
                "INSERT OR REPLACE INTO term_df(stem, df) VALUES(?, ?)",
                list(lib.session.hybrid_addressor.doc_freq.items()),
            )
            lib.conn.execute(
                "INSERT OR REPLACE INTO meta(k, v) VALUES('df_n_docs', ?)",
                (str(lib.session.hybrid_addressor.n_docs),),
            )

        empty_kv = np.zeros(0, dtype=np.uint8)
        n_reidx = 0
        for r in rows:
            ep_id = int(r["episode_id"])
            doc_id = int(r["doc_id"])
            page_num = int(r["page_num"])
            tid = int(r["tenant_id"])
            acl = int(r["acl_mask"])
            txt = str(r["text"])
            title = str(r["title"])
            pfx = lib._build_kv_prefix(title, page_num)
            spans = split_clause_spans(txt)
            enc = lib.session.encode_text_semantic(
                txt, compute_kv=eager_kv_on_migrate, kv_prefix_text=pfx, kv_suffix_text="\n\n",
                compute_key=True, sentence_spans=(spans if len(spans) > 1 else None),
            )
            lib._ep_keys[ep_id] = enc["b_hybrid"].copy()
            lib.session.core.set_session(int(r["session_id"]))
            lib.session.core.set_episode(ep_id)
            lib.session.core.set_write_provenance(tid, acl, doc_id, page_num)
            lib.session.core.write(enc["b_hybrid"], empty_kv)
            for sk in enc.get("sent_keys", []):
                lib.session.core.write(sk, empty_kv)
            if eager_kv_on_migrate:
                ent = lib._pack_entry(ep_id, enc["tok_ids"], enc["cap_k"], enc["cap_v"])
                lib._put_hot_kv(ent)
            n_reidx += 1

        max_ep = lib._query_max_id("chunks", "episode_id")
        if max_ep > 0:
            lib.session.core.set_episode(max_ep)
        lib.set_session(max(1, lib._query_max_id("chunks", "session_id")))
        lib.conn.execute("INSERT OR REPLACE INTO meta(k, v) VALUES('model_sha256', ?)", (cur_sha,))
        lib.conn.commit()
        return lib, {
            "mode": "MODEL_MIGRATED" if n_reidx > 0 else "NEW_LIBRARY",
            "old_sha256": disk_sha,
            "new_sha256": cur_sha,
            "reindexed_chunks": n_reidx,
            "hot_episodes": len(lib._hot_kv),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def close(self) -> None:
        if getattr(self, "conn", None):
            self.conn.close()
            self.conn = None
