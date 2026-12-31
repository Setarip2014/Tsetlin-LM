#!/usr/bin/env python3
"""
bench_public_stress.py — Zero-Tuning Public Dataset Stress Test (Step 1)
                         Adaptor-TM v5.1 vs. Traditional Hybrid RAG on Frozen `-Instruct` Models

Real External Datasets (auto-downloaded to data_public/, ZERO synthetic templates, ZERO test-set tuning):
  - Suite P1 (SQuAD v2 Wikipedia Library — `rajpurkar/squad_v2` validation split):
      * 150 real multi-sentence Wikipedia paragraphs across 25 diverse articles (100-250 words each).
      * P1a: 40 real human-written answerable questions (Gold-Paragraph R@1/R@2, Verified Citations,
             SQuAD Token F1, Normalized Ans-Match, CPU Lookup us, TTFT speedup vs. Hybrid RAG).
      * P1b: 20 real out-of-library questions from 10 completely held-out Wikipedia articles
             (real-world GateTM restraint & clean-answer dNLL drift vs. Hybrid RAG 100% always-stuffing).
  - Suite P2 (LongMemEval Multi-Session Personal Memory — `xiaowu0162/longmemeval-cleaned`):
      * P2a (`single-session-user`): 24 real personal-memory episodes pooled into one ~150-turn
            conversational memory bank (heavy lowercase everyday speech, zero proper nouns in many turns!).
      * P2b (`knowledge-update`): 16 real multi-session user fact changes across distinct dates
            (pure schema-free Neural VetoTM supersession vs. Hybrid RAG stale-session collisions).
      * P2c (`abstention` / out-of-memory chat): 16 real personal-memory questions from held-out users
            not in the P2a bank (GateTM silence vs. Hybrid RAG hallucination/noise injection).

Mode-C ChatML VPrefix-Replay (`[sys_kv ; ep_kv_1..k]` + user suffix only) vs. Full-Text ChatML Hybrid RAG
(`Exact Okapi BM25 + Exact FP32 Dense Cosine on same Layer L//2 + RRF`) on 100% SHA-256 Frozen `-Instruct`.

Usage:
  python3 bench_public_stress.py --model Qwen/Qwen2.5-0.5B-Instruct --out results/public_stress_05b_inst.json
  python3 bench_public_stress.py --model Qwen/Qwen2.5-1.5B-Instruct --dtype bfloat16 --out results/public_stress_15b_inst.json
  python3 bench_public_stress.py --model Qwen/Qwen2.5-7B-Instruct   --dtype bfloat16 --out results/public_stress_7b_inst.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import string
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from backbone_hooks import HFAdaptorSession, weight_checksum
from bench_rag_showdown import TraditionalHybridRAG, _resolve_device_dtype
from doc_library import ROLE_PUBLIC, AdaptorDocLibrary


DATA_DIR = Path(__file__).resolve().parent / "data_public"
SQUAD_URL = "https://huggingface.co/datasets/rajpurkar/squad_v2/resolve/main/squad_v2/validation-00000-of-00001.parquet"
LME_URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json"

SYS_QA = (
    "You are a concise, factual assistant. Answer the question directly in a few words "
    "using the reference notes when provided."
)
SYS_MEM = (
    "You are a concise personal memory assistant. Answer the user's question directly in a few words "
    "using the user's past conversation notes when provided. If a later date updates an earlier fact, "
    "always use the most recent information."
)


# ---------- Official SQuAD Normalization & Generative QA Metrics ----------

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNC_TABLE = str.maketrans("", "", string.punctuation)


def normalize_answer(s: str) -> str:
    s = s.lower().translate(_PUNC_TABLE)
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def token_f1(pred: str, golds: list[str]) -> float:
    p_toks = normalize_answer(pred).split()
    if not p_toks:
        return 0.0
    best = 0.0
    for g in golds:
        g_toks = normalize_answer(g).split()
        if not g_toks:
            continue
        common = Counter(p_toks) & Counter(g_toks)
        n_same = sum(common.values())
        if n_same == 0:
            continue
        prec = n_same / len(p_toks)
        rec = n_same / len(g_toks)
        f1 = 2.0 * prec * rec / (prec + rec)
        if f1 > best:
            best = f1
    return best


def expand_gold_variants(gold: str) -> list[str]:
    """Handle LongMemEval parenthetical alternatives like '25 minutes and 50 seconds (or 25:50)'."""
    g = str(gold).strip()
    out = [g]
    m = re.search(r"\((?:or\s+)?([^)]+)\)", g, flags=re.IGNORECASE)
    if m:
        alt = m.group(1).strip()
        main = re.sub(r"\s*\([^)]*\)", "", g).strip()
        if main:
            out.append(main)
        if alt:
            out.append(alt)
    # Also split simple comma/slash alternatives if short
    if "/" in g and len(g) < 40:
        out.extend(x.strip() for x in g.split("/") if len(x.strip()) >= 2)
    return list(dict.fromkeys(out))


def answer_match(pred: str, golds: list[str]) -> int:
    """Normalized substring match (or high token overlap >= 0.70 for multi-word answers)."""
    np_str = normalize_answer(pred)
    if not np_str:
        return 0
    expanded: list[str] = []
    for g in golds:
        expanded.extend(expand_gold_variants(g))
    for g in expanded:
        ng = normalize_answer(g)
        if not ng:
            continue
        if ng in np_str:
            return 1
        # Short numeric/word recall inside verbose model answer
        gt = ng.split()
        if len(gt) >= 2:
            pt = set(np_str.split())
            cov = sum(1 for w in gt if w in pt) / len(gt)
            if cov >= 0.75:
                return 1
    return 0


def ensure_public_datasets() -> tuple[Path, Path]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sq_p = DATA_DIR / "squad_v2_val.parquet"
    lme_p = DATA_DIR / "longmemeval_oracle.json"
    if not sq_p.exists():
        print(f"  [download] Fetching SQuAD v2 validation -> {sq_p} ...", flush=True)
        urllib.request.urlretrieve(SQUAD_URL, sq_p)
    if not lme_p.exists():
        print(f"  [download] Fetching LongMemEval oracle -> {lme_p} ...", flush=True)
        urllib.request.urlretrieve(LME_URL, lme_p)
    return sq_p, lme_p


def build_chatml_rag_prompt(system_prompt: str, docs: list[dict[str, Any]], question: str) -> str:
    ctx_lines = [f"[{d['title']} p.{d['page_num']}] {d['text']}" for d in docs]
    notes = "\n\n".join(ctx_lines) + "\n\n"
    return (
        f"<|im_start|>system\n{system_prompt}\n\nReference notes:\n{notes}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
    )


def build_chatml_clean_prompt(system_prompt: str, question: str) -> str:
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
    )


# ---------- Suite P1: SQuAD v2 Real Wikipedia Library Stress Test ----------

def run_suite_p1_squad(
    model,
    tok,
    model_id: str,
    sq_path: Path,
    n_articles: int = 25,
    paras_per_article: int = 6,
    n_ans_queries: int = 40,
    n_ool_queries: int = 20,
) -> dict[str, Any]:
    print("\n" + "=" * 90)
    print(f"  SUITE P1: SQuAD v2 Real Wikipedia Library ({n_articles} articles, {n_ans_queries} Qs + {n_ool_queries} Held-Out OOL Qs)")
    print("=" * 90)

    rows = pq.read_table(sq_path).to_pylist()
    # Group answerable questions by (title -> context -> list[row]) deterministically
    by_title: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["answers"]["text"]:
            by_title[r["title"]][r["context"]].append(r)

    all_titles = sorted(by_title.keys())
    in_titles = all_titles[:n_articles]
    ool_titles = all_titles[n_articles:]

    # Build real Wikipedia library: up to `paras_per_article` real paragraphs per article (zero cherry-picking!)
    library_paras: list[dict[str, Any]] = []
    for title in in_titles:
        ctxs = list(by_title[title].keys())[:paras_per_article]
        for p_idx, ctx in enumerate(ctxs, start=1):
            library_paras.append({
                "title": title,
                "page_num": p_idx,
                "context": ctx,
                "qas": by_title[title][ctx],
            })

    # Pick stratified answerable queries across ingested paragraphs (1-2 per article, deterministic round-robin)
    ans_queries: list[dict[str, Any]] = []
    by_in_t: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for lp in library_paras:
        by_in_t[lp["title"]].append(lp)
    rnd = 0
    while len(ans_queries) < n_ans_queries:
        added = False
        for t in in_titles:
            if rnd < len(by_in_t[t]) and len(ans_queries) < n_ans_queries:
                lp = by_in_t[t][rnd]
                qa = lp["qas"][0]
                ans_queries.append({
                    "title": lp["title"],
                    "page_num": lp["page_num"],
                    "question": qa["question"],
                    "golds": list(dict.fromkeys(qa["answers"]["text"])),
                })
                added = True
        if not added:
            break
        rnd += 1

    # Pick out-of-library real Wikipedia questions from the 10 COMPLETELY HELD-OUT articles!
    ool_queries: list[dict[str, Any]] = []
    rnd = 0
    while len(ool_queries) < n_ool_queries and ool_titles:
        added = False
        for t in ool_titles:
            ctxs = list(by_title[t].keys())
            if rnd < len(ctxs) and len(ool_queries) < n_ool_queries:
                qa = by_title[t][ctxs[rnd]][0]
                ool_queries.append({"title": t, "question": qa["question"], "golds": list(qa["answers"]["text"])})
                added = True
        if not added:
            break
        rnd += 1

    sess = HFAdaptorSession(
        model_id, w_stm=256, top_k=12, vprefix_mode=True, quant_int8=True,
        pretrained_model=model, pretrained_tokenizer=tok,
    )
    lib = AdaptorDocLibrary(sess, db_path=":memory:", max_kv_mib=512.0, inline_cite_prefix=True)
    rag = TraditionalHybridRAG(sess)

    t0 = time.perf_counter()
    doc_ids: dict[str, int] = {}
    for pi_i, lp in enumerate(library_paras, start=1):
        t = lp["title"]
        if t not in doc_ids:
            doc_ids[t] = lib.register_document(f"wiki/{t}.md", t, tenant_id=1, acl_mask=ROLE_PUBLIC)
        # Two-Tier portable ingestion: 1 single forward pass indexes BOTH paragraph + contextualized
        # sentence keys (`eager_kv=False`, cold INT8 KV materialized lazily on first retrieval!).
        info = lib.ingest_chunk(
            lp["context"], doc_id=doc_ids[t], page_num=lp["page_num"], section=f"p{lp['page_num']}",
            eager_kv=False, index_sentences=True,
        )
        rag.add_chunk(lp["context"], t, lp["page_num"], info["h_sem"], meta={"title": t, "page_num": lp["page_num"]})
        if pi_i % 50 == 0 or pi_i == len(library_paras):
            print(f"    [P1 ingest] {pi_i}/{len(library_paras)} paragraphs ({time.perf_counter()-t0:.1f}s) ...", flush=True)
    ing_s = time.perf_counter() - t0
    print(f"  Ingested {len(library_paras)} real Wikipedia paragraphs ({len(in_titles)} articles) in {ing_s:.1f}s | "
          f"slots={sess.core.stats()['n_slots']} | open_pop={lib.open_pop}, pk={lib.peak_floor}", flush=True)

    # P1a: Answerable real Wikipedia questions
    base_m = rag_m = v5_m = 0
    base_f1s, rag_f1s, v5_f1s = [], [], []
    rag_r1 = rag_r2 = rag_cite = 0
    v5_r1 = v5_r2 = v5_cite = v5_open = 0
    rag_qus, v5_qus, rag_ttfts, v5_ttfts = [], [], [], []
    v5_misses: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []

    for idx, item in enumerate(ans_queries):
        q, golds = item["question"], item["golds"]
        gt, gp = item["title"], item["page_num"]

        # (a) Frozen Base -Instruct
        p_clean = build_chatml_clean_prompt(SYS_QA, q)
        gb, _ = sess.generate_over_episodes(p_clean, ep_kvs_list=None, max_new_tokens=28, stop_strings=("\n",))
        base_m += answer_match(gb, golds)
        base_f1s.append(token_f1(gb, golds))

        # (b) Traditional Hybrid RAG (BM25 + FP32 Cosine + RRF + Top-2 ChatML Stuffing)
        q_enc = sess.encode_text_semantic(q, compute_kv=False)
        r_docs, r_us = rag.retrieve(q, q_enc["h_sem"], top_k=2)
        rag_qus.append(r_us)
        if r_docs and r_docs[0]["title"] == gt and r_docs[0]["page_num"] == gp:
            rag_r1 += 1
            rag_cite += 1
        if any(d["title"] == gt and d["page_num"] == gp for d in r_docs):
            rag_r2 += 1
        p_rag = build_chatml_rag_prompt(SYS_QA, r_docs, q)
        gr, r_ttft = sess.generate_over_episodes(p_rag, ep_kvs_list=None, max_new_tokens=28, stop_strings=("\n",))
        rag_ttfts.append(r_ttft)
        rag_m += answer_match(gr, golds)
        rag_f1s.append(token_f1(gr, golds))

        # (c) Adaptor-TM v5.1 (0-FP DualBand + Mode-C Split-System ChatML INT8 VPrefix-Replay)
        la = lib.query_chat_instruct(
            q, system_prompt=SYS_QA, tenant_id=1, user_role_mask=ROLE_PUBLIC,
            enforce_acl=True, max_episodes=2, max_new_tokens=28, stop_strings=("\n",), respect_gate=True,
        )
        v5_qus.append(la.c99_query_us)
        v5_ttfts.append(la.ttft_ms)
        if la.gate_open:
            v5_open += 1
        cites = la.citations
        hit_r1 = bool(cites and cites[0].title == gt and cites[0].page_num == gp)
        hit_r2 = any(c.title == gt and c.page_num == gp for c in cites)
        if hit_r1:
            v5_r1 += 1
            v5_cite += 1
        if hit_r2:
            v5_r2 += 1
        m5 = answer_match(la.answer, golds)
        f5 = token_f1(la.answer, golds)
        v5_m += m5
        v5_f1s.append(f5)

        if idx < 4:
            samples.append({
                "q": q, "gold": golds[0], "v5": la.answer, "rag": gr.strip(),
                "cite": cites[0].format_short() if cites else "[NONE]", "pop1": la.top1_pop,
            })
        if (not hit_r2 or not m5) and len(v5_misses) < 8:
            v5_misses.append({
                "idx": idx, "gold_doc": f"{gt}:p{gp}",
                "got_docs": [f"{c.title}:p{c.page_num}" for c in cites],
                "open": la.gate_open, "pop1": la.top1_pop, "pk": la.peak,
                "q": q, "gold": golds[0], "v5": la.answer, "rag_hit": int(answer_match(gr, golds)),
            })

    n = len(ans_queries)
    ttft_sp = float(np.mean(rag_ttfts)) / max(1e-3, float(np.mean(v5_ttfts)))
    q_sp = float(np.mean(rag_qus)) / max(1e-3, float(np.mean(v5_qus)))
    print(f"  [P1a Frozen Base (-Instruct)    ] Ans-Match={base_m:2d}/{n} ({100*base_m/n:5.1f}%) | F1={np.mean(base_f1s):.3f}")
    print(f"  [P1a Trad Hybrid RAG (BM25+Cos) ] Ans-Match={rag_m:2d}/{n} ({100*rag_m/n:5.1f}%) | F1={np.mean(rag_f1s):.3f} | "
          f"R@1={rag_r1}/{n} R@2={rag_r2}/{n} Cite={rag_cite}/{n} | q={np.mean(rag_qus):6.1f}us | TTFT={np.mean(rag_ttfts):6.1f}ms")
    print(f"  [P1a Adaptor-TM v5.2 (0-FP)     ] Ans-Match={v5_m:2d}/{n} ({100*v5_m/n:5.1f}%) | F1={np.mean(v5_f1s):.3f} | "
          f"R@1={v5_r1}/{n} R@2={v5_r2}/{n} Cite={v5_cite}/{n} (open={v5_open}/{n}) | "
          f"q={np.mean(v5_qus):5.1f}us ({q_sp:.1f}x) | TTFT={np.mean(v5_ttfts):6.1f}ms ({ttft_sp:.2f}x faster TTFT!)")
    for s in samples:
        print(f"    Q: {s['q']}")
        print(f"       v5={s['v5']!r} | RAG={s['rag']!r} | gold={s['gold']!r} | Cite={s['cite']} pop1={s['pop1']}")
    if v5_misses:
        print(f"  --- P1a Top Miss Diagnostics (first {len(v5_misses)}) ---")
        for mm in v5_misses[:6]:
            print(f"    [#{mm['idx']:2d}] open={mm['open']} pop1={mm['pop1']} pk={mm['pk']} gold={mm['gold_doc']} got={mm['got_docs']} rag_hit={mm['rag_hit']} | Q={mm['q'][:65]!r}")

    # P1b: Out-of-Library Real Wikipedia Questions (Held-Out Articles!)
    rag_ool_open = v5_ool_open = 0
    base_ool_nlls, rag_ool_nlls, v5_ool_nlls = [], [], []
    rag_ool_ttft, v5_ool_ttft = [], []
    ool_false_details: list[dict[str, Any]] = []

    for item in ool_queries:
        q = item["question"]
        p_clean = build_chatml_clean_prompt(SYS_QA, q)
        ref_gen, _ = sess.generate_over_episodes(p_clean, ep_kvs_list=None, max_new_tokens=8, stop_strings=("\n",))
        tgt = (" " + ref_gen.strip()) if ref_gen.strip() else " The"
        sb = sess.score_continuation_over_episodes(p_clean, tgt, ep_kvs_list=None)
        base_ool_nlls.append(sb["nll_mean"])

        # Hybrid RAG always stuffs Top-2 irrelevant Wikipedia paragraphs!
        qe = sess.encode_text_semantic(q, compute_kv=False)
        r_docs, _ = rag.retrieve(q, qe["h_sem"], top_k=2)
        if r_docs:
            rag_ool_open += 1
        p_rag = build_chatml_rag_prompt(SYS_QA, r_docs, q)
        sr = sess.score_continuation_over_episodes(p_rag, tgt, ep_kvs_list=None)
        rag_ool_nlls.append(sr["nll_mean"])
        rag_ool_ttft.append(sr["ttft_ms"])

        # Adaptor-TM v5.2 GateTM restraint
        ret_o = lib.retrieve(q, tenant_id=1, user_role_mask=ROLE_PUBLIC, enforce_acl=True, max_episodes=2, respect_gate=True)
        if ret_o["gate_open"]:
            v5_ool_open += 1
            sys_head = f"<|im_start|>system\n{SYS_QA}\n\nReference notes:\n"
            sys_kv = lib._get_system_kv(sys_head)
            user_tail = f"<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
            s5 = sess.score_continuation_over_episodes(user_tail, tgt, ep_kvs_list=[sys_kv] + list(ret_o["ep_kvs"]))
            ool_false_details.append({
                "ool_art": item["title"], "q": q, "pop1": ret_o["top1_pop"], "pk": ret_o["peak"],
                "got": [c.title for c in ret_o["citations"]],
            })
        else:
            s5 = sess.score_continuation_over_episodes(p_clean, tgt, ep_kvs_list=None)
        v5_ool_nlls.append(s5["nll_mean"])
        v5_ool_ttft.append(s5["ttft_ms"])

    no = len(ool_queries)
    rag_drift = float(np.mean(rag_ool_nlls) - np.mean(base_ool_nlls))
    v5_drift = float(np.mean(v5_ool_nlls) - np.mean(base_ool_nlls))
    ool_sp = float(np.mean(rag_ool_ttft)) / max(1e-3, float(np.mean(v5_ool_ttft)))
    print(f"\n  [P1b OOL Trad Hybrid RAG        ] False-Inject={rag_ool_open:2d}/{no} ({100*rag_ool_open/no:5.1f}%) | "
          f"dNLL={rag_drift:+.4f} | TTFT={np.mean(rag_ool_ttft):6.1f}ms")
    print(f"  [P1b OOL Adaptor-TM v5.2 GateTM ] False-Open  ={v5_ool_open:2d}/{no} ({100*v5_ool_open/no:5.1f}%) | "
          f"dNLL={v5_drift:+.4f} | TTFT={np.mean(v5_ool_ttft):6.1f}ms ({ool_sp:.2f}x faster!)")
    for fd in ool_false_details[:4]:
        print(f"    [P1b false-open] ool={fd['ool_art']} got={fd['got']} pop1={fd['pop1']} pk={fd['pk']} Q={fd['q'][:65]!r}")

    lib.close()
    sess.core.close()
    return {
        "n_articles": len(in_titles),
        "n_paragraphs": len(library_paras),
        "n_ans_queries": n,
        "base_match": base_m, "base_f1": round(float(np.mean(base_f1s)), 4),
        "rag_match": rag_m, "rag_f1": round(float(np.mean(rag_f1s)), 4),
        "rag_r1": rag_r1, "rag_r2": rag_r2, "rag_cite": rag_cite,
        "rag_query_us": round(float(np.mean(rag_qus)), 1), "rag_ttft_ms": round(float(np.mean(rag_ttfts)), 2),
        "v5_match": v5_m, "v5_f1": round(float(np.mean(v5_f1s)), 4),
        "v5_r1": v5_r1, "v5_r2": v5_r2, "v5_cite": v5_cite, "v5_open": v5_open,
        "v5_query_us": round(float(np.mean(v5_qus)), 1), "v5_ttft_ms": round(float(np.mean(v5_ttfts)), 2),
        "ttft_speedup": round(ttft_sp, 2), "query_speedup": round(q_sp, 1),
        "ool": {
            "n_ool": no,
            "rag_false_inject": rag_ool_open, "rag_dnll": round(rag_drift, 4), "rag_ttft_ms": round(float(np.mean(rag_ool_ttft)), 2),
            "v5_false_open": v5_ool_open, "v5_dnll": round(v5_drift, 4), "v5_ttft_ms": round(float(np.mean(v5_ool_ttft)), 2),
            "ttft_speedup": round(ool_sp, 2),
            "false_open_details": ool_false_details,
        },
        "samples": samples,
        "misses": v5_misses,
    }


# ---------- Suite P2: LongMemEval Multi-Session Conversational Memory Stress Test ----------

def _extract_user_turns(session_turns: list[dict[str, Any]], date_str: str, min_chars: int = 24) -> tuple[str, list[str]]:
    """
    Extract clean user messages from a LongMemEval session (NEVER peeking at has_answer!).
    Returns `(short_date, clean_user_turns)` so date metadata stays in the document citation/KV
    header (`[sid (YYYY/MM/DD) p.N] `) without polluting semantic/lexical body keys with boilerplate.
    """
    out = []
    short_date = str(date_str).split()[0] if date_str else "unknown"
    for t in session_turns:
        if t.get("role") == "user":
            txt = " ".join(str(t.get("content", "")).split())
            if len(txt) >= min_chars:
                # Truncate extremely long pasted essays cleanly at ~480 chars for fair chunking
                if len(txt) > 480:
                    txt = txt[:480]
                out.append(txt)
    return short_date, out


def run_suite_p2_longmemeval(
    model,
    tok,
    model_id: str,
    lme_path: Path,
    n_ssu: int = 24,
    n_ku: int = 16,
    n_oom: int = 16,
) -> dict[str, Any]:
    print("\n" + "=" * 90)
    print(f"  SUITE P2: LongMemEval Real Multi-Session Conversations ({n_ssu} SSU + {n_ku} Knowledge-Update + {n_oom} OOM)")
    print("=" * 90)

    data = json.loads(lme_path.read_text(encoding="utf-8"))
    ssu_all = [d for d in data if d["question_type"] == "single-session-user" and not str(d["question_id"]).endswith("_abs")]
    ku_all = [
        d for d in data
        if d["question_type"] == "knowledge-update"
        and not str(d["question_id"]).endswith("_abs")
        and len(d.get("haystack_sessions", [])) >= 2
    ]

    ssu_eval = ssu_all[:n_ssu]
    oom_eval = ssu_all[n_ssu : n_ssu + n_oom]  # Held-out real personal questions NOT in P2a memory bank!
    ku_eval = ku_all[:n_ku]

    # --- P2a + P2c: Pooled Personal Memory Bank (~140-180 real messy user turns from 24 sessions!) ---
    sess = HFAdaptorSession(
        model_id, w_stm=256, top_k=12, vprefix_mode=True, quant_int8=True,
        pretrained_model=model, pretrained_tokenizer=tok,
    )
    lib = AdaptorDocLibrary(sess, db_path=":memory:", max_kv_mib=512.0, inline_cite_prefix=True)
    rag = TraditionalHybridRAG(sess)

    t0 = time.perf_counter()
    total_turns = 0
    for ep_i, item in enumerate(ssu_eval, start=1):
        sid = str(item["haystack_session_ids"][0])
        dt_s = str(item["haystack_dates"][0])
        short_date, turns = _extract_user_turns(item["haystack_sessions"][0], dt_s)
        title_d = f"{sid} ({short_date})"
        did = lib.register_document(f"lme/{sid}.txt", title_d, tenant_id=1, acl_mask=ROLE_PUBLIC)
        for ti, utxt in enumerate(turns, start=1):
            info = lib.ingest_chunk(utxt, doc_id=did, page_num=ti, section=f"turn{ti}", eager_kv=False, index_sentences=True)
            rag.add_chunk(utxt, title_d, ti, info["h_sem"], meta={"sid": sid, "turn": ti})
            total_turns += 1
    ing_s = time.perf_counter() - t0
    print(f"  [P2a] Ingested {total_turns} real user turns across {len(ssu_eval)} LongMemEval sessions in {ing_s:.1f}s | "
          f"slots={sess.core.stats()['n_slots']} | open_pop={lib.open_pop}, pk={lib.peak_floor}", flush=True)

    base_m = rag_m = v5_m = 0
    base_f1s, rag_f1s, v5_f1s = [], [], []
    rag_r1 = rag_r2 = v5_r1 = v5_r2 = v5_open = 0
    rag_qus, v5_qus, rag_ttfts, v5_ttfts = [], [], [], []
    p2a_misses: list[dict[str, Any]] = []

    for idx, item in enumerate(ssu_eval):
        q = str(item["question"])
        golds = [str(item["answer"])]
        gold_sid = str(item["haystack_session_ids"][0])

        p_clean = build_chatml_clean_prompt(SYS_MEM, q)
        gb, _ = sess.generate_over_episodes(p_clean, ep_kvs_list=None, max_new_tokens=28, stop_strings=("\n",))
        base_m += answer_match(gb, golds)
        base_f1s.append(token_f1(gb, golds))

        qe = sess.encode_text_semantic(q, compute_kv=False)
        r_docs, r_us = rag.retrieve(q, qe["h_sem"], top_k=2)
        rag_qus.append(r_us)
        if r_docs and r_docs[0]["meta"].get("sid") == gold_sid:
            rag_r1 += 1
        if any(d["meta"].get("sid") == gold_sid for d in r_docs):
            rag_r2 += 1
        p_rag = build_chatml_rag_prompt(SYS_MEM, r_docs, q)
        gr, r_ttft = sess.generate_over_episodes(p_rag, ep_kvs_list=None, max_new_tokens=28, stop_strings=("\n",))
        rag_ttfts.append(r_ttft)
        rag_m += answer_match(gr, golds)
        rag_f1s.append(token_f1(gr, golds))

        la = lib.query_chat_instruct(
            q, system_prompt=SYS_MEM, tenant_id=1, user_role_mask=ROLE_PUBLIC,
            enforce_acl=True, max_episodes=2, max_new_tokens=28, stop_strings=("\n",), respect_gate=True,
        )
        v5_qus.append(la.c99_query_us)
        v5_ttfts.append(la.ttft_ms)
        if la.gate_open:
            v5_open += 1
        cites = la.citations
        hit_r1 = bool(cites and cites[0].source_uri == f"lme/{gold_sid}.txt")
        hit_r2 = any(c.source_uri == f"lme/{gold_sid}.txt" for c in cites)
        if hit_r1:
            v5_r1 += 1
        if hit_r2:
            v5_r2 += 1
        m5 = answer_match(la.answer, golds)
        v5_m += m5
        v5_f1s.append(token_f1(la.answer, golds))

        if (not hit_r2 or not m5) and len(p2a_misses) < 8:
            p2a_misses.append({
                "idx": idx, "open": la.gate_open, "pop1": la.top1_pop, "pk": la.peak,
                "hit_r2": hit_r2, "q": q, "gold": golds[0], "v5": la.answer, "rag": gr.strip(),
            })

    n_a = len(ssu_eval)
    p2a_sp = float(np.mean(rag_ttfts)) / max(1e-3, float(np.mean(v5_ttfts)))
    p2a_qsp = float(np.mean(rag_qus)) / max(1e-3, float(np.mean(v5_qus)))
    print(f"  [P2a SSU Frozen Base (-Inst)    ] Ans-Match={base_m:2d}/{n_a} ({100*base_m/n_a:5.1f}%) | F1={np.mean(base_f1s):.3f}")
    print(f"  [P2a SSU Trad Hybrid RAG        ] Ans-Match={rag_m:2d}/{n_a} ({100*rag_m/n_a:5.1f}%) | F1={np.mean(rag_f1s):.3f} | "
          f"Sess R@1={rag_r1}/{n_a} R@2={rag_r2}/{n_a} | q={np.mean(rag_qus):6.1f}us | TTFT={np.mean(rag_ttfts):6.1f}ms")
    print(f"  [P2a SSU Adaptor-TM v5.2 (0-FP) ] Ans-Match={v5_m:2d}/{n_a} ({100*v5_m/n_a:5.1f}%) | F1={np.mean(v5_f1s):.3f} | "
          f"Sess R@1={v5_r1}/{n_a} R@2={v5_r2}/{n_a} (open={v5_open}/{n_a}) | "
          f"q={np.mean(v5_qus):5.1f}us ({p2a_qsp:.1f}x) | TTFT={np.mean(v5_ttfts):6.1f}ms ({p2a_sp:.2f}x faster!)")
    for mm in p2a_misses[:5]:
        print(f"    [P2a miss #{mm['idx']:2d}] open={mm['open']} pop1={mm['pop1']} pk={mm['pk']} r2={mm['hit_r2']} | Q={mm['q'][:58]!r} | gold={mm['gold']!r} | v5={mm['v5'][:45]!r}")

    # --- P2c: Out-of-Memory Personal Questions (Held-Out Users NOT in Bank!) ---
    rag_oom_open = v5_oom_open = 0
    base_oom_nlls, rag_oom_nlls, v5_oom_nlls = [], [], []
    rag_oom_ttft, v5_oom_ttft = [], []
    for item in oom_eval:
        q = str(item["question"])
        p_clean = build_chatml_clean_prompt(SYS_MEM, q)
        ref_gen, _ = sess.generate_over_episodes(p_clean, ep_kvs_list=None, max_new_tokens=8, stop_strings=("\n",))
        tgt = (" " + ref_gen.strip()) if ref_gen.strip() else " I"
        sb = sess.score_continuation_over_episodes(p_clean, tgt, ep_kvs_list=None)
        base_oom_nlls.append(sb["nll_mean"])

        qe = sess.encode_text_semantic(q, compute_kv=False)
        r_docs, _ = rag.retrieve(q, qe["h_sem"], top_k=2)
        if r_docs:
            rag_oom_open += 1
        sr = sess.score_continuation_over_episodes(build_chatml_rag_prompt(SYS_MEM, r_docs, q), tgt, ep_kvs_list=None)
        rag_oom_nlls.append(sr["nll_mean"])
        rag_oom_ttft.append(sr["ttft_ms"])

        ret_o = lib.retrieve(q, tenant_id=1, user_role_mask=ROLE_PUBLIC, enforce_acl=True, max_episodes=2, respect_gate=True)
        if ret_o["gate_open"]:
            v5_oom_open += 1
            sys_head = f"<|im_start|>system\n{SYS_MEM}\n\nReference notes:\n"
            sys_kv = lib._get_system_kv(sys_head)
            user_tail = f"<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
            s5 = sess.score_continuation_over_episodes(user_tail, tgt, ep_kvs_list=[sys_kv] + list(ret_o["ep_kvs"]))
        else:
            s5 = sess.score_continuation_over_episodes(p_clean, tgt, ep_kvs_list=None)
        v5_oom_nlls.append(s5["nll_mean"])
        v5_oom_ttft.append(s5["ttft_ms"])

    n_o = len(oom_eval)
    oom_rag_d = float(np.mean(rag_oom_nlls) - np.mean(base_oom_nlls))
    oom_v5_d = float(np.mean(v5_oom_nlls) - np.mean(base_oom_nlls))
    oom_sp = float(np.mean(rag_oom_ttft)) / max(1e-3, float(np.mean(v5_oom_ttft)))
    print(f"\n  [P2c OOM Trad Hybrid RAG        ] False-Inject={rag_oom_open:2d}/{n_o} ({100*rag_oom_open/n_o:5.1f}%) | "
          f"dNLL={oom_rag_d:+.4f} | TTFT={np.mean(rag_oom_ttft):6.1f}ms")
    print(f"  [P2c OOM Adaptor-TM v5.2 GateTM ] False-Open  ={v5_oom_open:2d}/{n_o} ({100*v5_oom_open/n_o:5.1f}%) | "
          f"dNLL={oom_v5_d:+.4f} | TTFT={np.mean(v5_oom_ttft):6.1f}ms ({oom_sp:.2f}x faster!)")

    lib.close()
    sess.core.close()

    # --- P2b: Real Multi-Session Knowledge-Update (real changing-fact dialogues!) ---
    print(f"\n  [P2b] Running {len(ku_eval)} real LongMemEval `knowledge-update` episodes (with 12 distractor turns each) ...", flush=True)
    # Prepare 12 shared distractor user turns from held-out SSU sessions (clean body text, date in title)
    distractor_turns: list[tuple[str, str]] = []
    for ditem in ssu_all[n_ssu + n_oom : n_ssu + n_oom + 6]:
        sd, dts = _extract_user_turns(ditem["haystack_sessions"][0], ditem["haystack_dates"][0])
        for ut in dts[:2]:
            distractor_turns.append((f"distractor ({sd})", ut))
    distractor_turns = distractor_turns[:12]

    ku_rag_m = ku_v5_m = 0
    ku_rag_f1s, ku_v5_f1s = [], []
    ku_rag_stale_cites = ku_v5_stale_cites = 0
    ku_v5_retracted_eps = 0
    ku_v5_latest_hit = ku_rag_latest_hit = 0
    ku_details: list[dict[str, Any]] = []

    sess_ku = HFAdaptorSession(
        model_id, w_stm=256, top_k=12, vprefix_mode=True, quant_int8=True,
        pretrained_model=model, pretrained_tokenizer=tok,
    )
    # Pre-encode shared distractor keys ONCE so we don't re-encode 12 distractors x 16 episodes!
    sess_ku.hybrid_addressor.reset_df()
    dist_encoded = [sess_ku.encode_text_semantic(dt_txt, compute_kv=False) for _, dt_txt in distractor_turns]

    t_ku = time.perf_counter()
    for ki, item in enumerate(ku_eval):
        sess_ku.core.reset_bank(reset_controllers=True)
        lib_k = AdaptorDocLibrary(sess_ku, db_path=":memory:", max_kv_mib=128.0, inline_cite_prefix=True)
        rag_k = TraditionalHybridRAG(sess_ku)

        # Order haystack sessions chronologically by haystack_dates
        s_list = list(zip(item["haystack_dates"], item["haystack_session_ids"], item["haystack_sessions"]))
        s_list.sort(key=lambda x: str(x[0]))
        n_s = len(s_list)

        # Session 1..n-1 (Earlier sessions + cached distractor turns)
        lib_k.set_session(1)
        d_dist = lib_k.register_document("lme/distractors.txt", "distractors", tenant_id=1, acl_mask=ROLE_PUBLIC)
        empty_kv = np.zeros(0, dtype=np.uint8)
        for di, ((dt_title, dt_txt), de) in enumerate(zip(distractor_turns, dist_encoded), start=1):
            sess_ku.hybrid_addressor.observe_doc(dt_txt)
            ep_d = sess_ku.core.next_episode()
            lib_k._ep_keys[ep_d] = de["b_hybrid"].copy()
            sess_ku.core.set_write_provenance(1, ROLE_PUBLIC, d_dist, di)
            sess_ku.core.write(de["b_hybrid"], empty_kv)
            lib_k.conn.execute(
                "INSERT INTO chunks(episode_id,doc_id,page_num,section,char_start,char_end,tenant_id,acl_mask,session_id,status,superseded_by,text,text_sha256) VALUES(?,?,?,'dist',0,?,1,?,1,'ACTIVE',0,?,?)",
                (ep_d, d_dist, di, len(dt_txt), ROLE_PUBLIC, dt_txt, f"d{di}"),
            )
            rag_k.add_chunk(dt_txt, dt_title, di, de["h_sem"], meta={"stage": "dist"})
        lib_k.conn.commit()

        earlier_uris: set[str] = set()
        for s_idx, (dt_s, sid, sturns) in enumerate(s_list):
            is_latest = (s_idx == n_s - 1)
            lib_k.set_session(2 if is_latest else 1)
            tag = "latest" if is_latest else "earlier"
            uri_s = f"lme/{sid}.txt"
            if not is_latest:
                earlier_uris.add(uri_s)
            short_date, uturns = _extract_user_turns(sturns, dt_s)
            title_s = f"{sid} ({short_date})"
            did = lib_k.register_document(uri_s, title_s, tenant_id=1, acl_mask=ROLE_PUBLIC)
            for ti, utxt in enumerate(uturns, start=1):
                info = lib_k.ingest_chunk(
                    utxt, doc_id=did, page_num=ti, section=tag,
                    eager_kv=False, auto_retract=is_latest, index_sentences=True,
                )
                if is_latest:
                    ku_v5_retracted_eps += len(info["retracted_episodes"])
                rag_k.add_chunk(utxt, title_s, ti, info["h_sem"], meta={"stage": tag, "sid": str(sid)})

        q = str(item["question"])
        golds = [str(item["answer"])]
        latest_sid = str(s_list[-1][1])
        latest_uri = f"lme/{latest_sid}.txt"

        # Hybrid RAG
        qe = sess_ku.encode_text_semantic(q, compute_kv=False)
        r_docs, _ = rag_k.retrieve(q, qe["h_sem"], top_k=2)
        if any(d["meta"].get("stage") == "earlier" for d in r_docs):
            ku_rag_stale_cites += 1
        if any(d["meta"].get("sid") == latest_sid for d in r_docs):
            ku_rag_latest_hit += 1
        gr, _ = sess_ku.generate_over_episodes(build_chatml_rag_prompt(SYS_MEM, r_docs, q), ep_kvs_list=None, max_new_tokens=32, stop_strings=("\n",))
        ku_rag_m += answer_match(gr, golds)
        ku_rag_f1s.append(token_f1(gr, golds))

        # Adaptor-TM v5.2
        la = lib_k.query_chat_instruct(
            q, system_prompt=SYS_MEM, tenant_id=1, user_role_mask=ROLE_PUBLIC,
            enforce_acl=True, max_episodes=2, max_new_tokens=32, stop_strings=("\n",), respect_gate=True,
        )
        if any(c.source_uri in earlier_uris for c in la.citations):
            ku_v5_stale_cites += 1
        if any(c.source_uri == latest_uri for c in la.citations):
            ku_v5_latest_hit += 1
        m5 = answer_match(la.answer, golds)
        ku_v5_m += m5
        ku_v5_f1s.append(token_f1(la.answer, golds))
        if ki < 5:
            ku_details.append({
                "q": q, "gold": golds[0], "v5": la.answer, "rag": gr.strip(),
                "v5_cites": [f"{c.title}({c.section})" for c in la.citations],
                "rag_cites": [f"{d['title']}({d['meta']['stage']})" for d in r_docs],
            })
        lib_k.close()
        if (ki + 1) % 4 == 0 or (ki + 1) == len(ku_eval):
            print(f"    [P2b progress] {ki+1}/{len(ku_eval)} episodes ({time.perf_counter()-t_ku:.1f}s) | retracted={ku_v5_retracted_eps} ...", flush=True)
    sess_ku.core.close()

    nk = len(ku_eval)
    print(f"  [P2b KU Trad Hybrid RAG         ] Ans-Match={ku_rag_m:2d}/{nk} ({100*ku_rag_m/nk:5.1f}%) | F1={np.mean(ku_rag_f1s):.3f} | "
          f"Latest R@2={ku_rag_latest_hit}/{nk} | Stale Earlier Citations={ku_rag_stale_cites}/{nk}")
    print(f"  [P2b KU Adaptor-TM v5.2 (VetoTM)] Ans-Match={ku_v5_m:2d}/{nk} ({100*ku_v5_m/nk:5.1f}%) | F1={np.mean(ku_v5_f1s):.3f} | "
          f"Latest R@2={ku_v5_latest_hit}/{nk} | Stale Earlier Citations={ku_v5_stale_cites}/{nk} | Auto-Retracted={ku_v5_retracted_eps} turns")
    for kd in ku_details[:4]:
        print(f"    KU Q: {kd['q']}")
        print(f"       gold={kd['gold']!r} | v5={kd['v5']!r} {kd['v5_cites']} | RAG={kd['rag']!r} {kd['rag_cites']}")

    return {
        "p2a_ssu": {
            "n_sessions": n_a, "n_turns": total_turns,
            "base_match": base_m, "base_f1": round(float(np.mean(base_f1s)), 4),
            "rag_match": rag_m, "rag_f1": round(float(np.mean(rag_f1s)), 4),
            "rag_r1": rag_r1, "rag_r2": rag_r2,
            "rag_query_us": round(float(np.mean(rag_qus)), 1), "rag_ttft_ms": round(float(np.mean(rag_ttfts)), 2),
            "v5_match": v5_m, "v5_f1": round(float(np.mean(v5_f1s)), 4),
            "v5_r1": v5_r1, "v5_r2": v5_r2, "v5_open": v5_open,
            "v5_query_us": round(float(np.mean(v5_qus)), 1), "v5_ttft_ms": round(float(np.mean(v5_ttfts)), 2),
            "ttft_speedup": round(p2a_sp, 2), "query_speedup": round(p2a_qsp, 1),
            "misses": p2a_misses,
        },
        "p2c_oom": {
            "n_oom": n_o,
            "rag_false_inject": rag_oom_open, "rag_dnll": round(oom_rag_d, 4), "rag_ttft_ms": round(float(np.mean(rag_oom_ttft)), 2),
            "v5_false_open": v5_oom_open, "v5_dnll": round(oom_v5_d, 4), "v5_ttft_ms": round(float(np.mean(v5_oom_ttft)), 2),
            "ttft_speedup": round(oom_sp, 2),
        },
        "p2b_ku": {
            "n_episodes": nk,
            "rag_match": ku_rag_m, "rag_f1": round(float(np.mean(ku_rag_f1s)), 4),
            "rag_latest_r2": ku_rag_latest_hit, "rag_stale_cites": ku_rag_stale_cites,
            "v5_match": ku_v5_m, "v5_f1": round(float(np.mean(ku_v5_f1s)), 4),
            "v5_latest_r2": ku_v5_latest_hit, "v5_stale_cites": ku_v5_stale_cites,
            "v5_retracted_turns": ku_v5_retracted_eps,
            "samples": ku_details,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Adaptor-TM v5.1 Zero-Tuning Public Dataset Stress Test (SQuAD v2 + LongMemEval)")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--suites", default="p1,p2", help="Comma-separated suites: p1 (SQuAD v2), p2 (LongMemEval)")
    ap.add_argument("--p1-articles", type=int, default=25)
    ap.add_argument("--p1-paras-per-art", type=int, default=6)
    ap.add_argument("--p1-queries", type=int, default=40)
    ap.add_argument("--p1-ool", type=int, default=20)
    ap.add_argument("--p2-ssu", type=int, default=24)
    ap.add_argument("--p2-ku", type=int, default=16)
    ap.add_argument("--p2-oom", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results/public_stress.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    sq_path, lme_path = ensure_public_datasets()

    dev, dt = _resolve_device_dtype(args.device, args.dtype)
    print(f"[Adaptor-TM Public Stress Test] Loading 100% frozen {args.model} (device={dev}, dtype={dt}) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt).to(dev)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dt).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    sha_before = weight_checksum(model)
    setattr(model, "_adaptor_v5_sha256", sha_before)
    print(f"  Loaded {args.model}: params={sum(p.numel() for p in model.parameters()):,} | sha256={sha_before}", flush=True)

    suites = {s.strip().lower() for s in args.suites.split(",") if s.strip()}
    t0 = time.perf_counter()
    report: dict[str, Any] = {
        "model_id": args.model,
        "device": str(dev),
        "dtype": str(dt),
        "sha256_before": sha_before,
    }

    if "p1" in suites:
        report["suite_p1_squad_v2"] = run_suite_p1_squad(
            model, tok, args.model, sq_path,
            n_articles=args.p1_articles, paras_per_article=args.p1_paras_per_art,
            n_ans_queries=args.p1_queries, n_ool_queries=args.p1_ool,
        )
    if "p2" in suites:
        report["suite_p2_longmemeval"] = run_suite_p2_longmemeval(
            model, tok, args.model, lme_path,
            n_ssu=args.p2_ssu, n_ku=args.p2_ku, n_oom=args.p2_oom,
        )

    sha_after = weight_checksum(model)
    report["sha256_after"] = sha_after
    report["weights_100pct_frozen"] = (sha_before == sha_after)
    report["total_wall_s"] = round(time.perf_counter() - t0, 1)
    assert sha_before == sha_after, "FATAL: Frozen backbone modified!"
    print(f"\n[Integrity Audit] sha256_before == sha256_after ({sha_after}) -> 100% FROZEN VERIFIED! (total {report['total_wall_s']}s)")

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Public Stress Test report -> {out_p}")


if __name__ == "__main__":
    main()
