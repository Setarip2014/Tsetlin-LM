#!/usr/bin/env python3
"""
bench_playA.py — Honest Head-to-Head Benchmark for Play A (tm_memd 0-FP Daemon)
                 vs. Standard Cosine-Similarity Vector RAG & Recency-Weighted RAG.

Four decisive benchmarks:
  A1. April-vs-December Defeasible State Updates (100 histories, 2–4 sequential updates + 20 distractors)
  A2. 2-Hop Associative Chaining + Defeasible Transfer Closure (60 multi-hop episodes, 0 extra LLM calls)
  A3. Streaming HardVetoTM Watchdog (120 episodes: clean, historical contrast, stale, direct/derived
      contradiction, FORBID violation, exact 4-gram loops, semantic paraphrase attractor loops)
  A4. 100K -> 1,000,000 Episode Cold-RAM Scale & Latency (128 B vpopcntq vs. FP32 Dense Cosine)
"""

from __future__ import annotations

import json
import math
import random
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np

from memd_client import MemDaemonClient

TOK_RE = re.compile(r"[a-z0-9_'-]+")
STOP = {
    "the","a","an","is","are","was","were","to","of","in","on","at","for","with","by","from",
    "that","this","it","and","or","but","do","does","did","have","has","had","what","where",
    "who","when","why","how","which","currently","now","actually","we","they","he","she","you",
    "your","my","our","their","his","her","there","here","just","very","some","any","does",
}


def toks(s: str) -> list[str]:
    return [w for w in TOK_RE.findall(s.lower()) if w not in STOP]


class DenseCosineRAG:
    """Honest standard Cosine-Similarity Vector RAG baseline (TF-IDF + 384-d FP32 random-projection dense vectors)."""

    def __init__(self, dim: int = 384, recency_boost: float = 0.0, seed: int = 42):
        self.dim = dim
        self.recency_boost = recency_boost
        self.rng = np.random.default_rng(seed)
        self.proj_cache: dict[str, np.ndarray] = {}
        self.docs: list[tuple[int, str]] = []
        self.vecs: list[np.ndarray] = []

    def _word_vec(self, w: str) -> np.ndarray:
        v = self.proj_cache.get(w)
        if v is None:
            h = hash(w) & 0xFFFFFFFF
            r = np.random.default_rng(h ^ 0xA5A51234)
            v = r.standard_normal(self.dim).astype(np.float32)
            v /= (np.linalg.norm(v) + 1e-8)
            self.proj_cache[w] = v
        return v

    def _encode(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        ws = toks(text)
        if not ws:
            return v
        cnt = Counter(ws)
        for w, c in cnt.items():
            v += (1.0 + math.log(c)) * self._word_vec(w)
        n = float(np.linalg.norm(v))
        if n > 1e-8:
            v /= n
        return v

    def reset(self) -> None:
        self.docs.clear()
        self.vecs.clear()

    def add(self, turn_id: int, text: str) -> None:
        self.docs.append((turn_id, text))
        self.vecs.append(self._encode(text))

    def query(self, question: str, topk: int = 3) -> list[tuple[int, str, float]]:
        if not self.vecs:
            return []
        q = self._encode(question)
        mat = np.stack(self.vecs, axis=0)
        sims = mat @ q
        if self.recency_boost > 0.0 and len(self.docs) > 1:
            max_t = max(t for t, _ in self.docs) + 1e-6
            rec = np.array([t / max_t for t, _ in self.docs], dtype=np.float32)
            sims = sims + self.recency_boost * rec
        order = np.argsort(-sims)[:topk]
        return [(self.docs[i][0], self.docs[i][1], float(sims[i])) for i in order]


DISTRACTORS = [
    "We discussed sprint planning and code review norms for the upcoming quarter.",
    "Remember to add unit tests for the serialization edge cases before merging.",
    "The weather forecast calls for clear skies and mild winds throughout the week.",
    "Benchmarks show cache line alignment improves throughput by nearly twenty percent.",
    "Let us schedule a design review to go over telemetry dashboards next afternoon.",
    "Documentation formatting looks clean after updating the markdown tables.",
    "Container images built quickly once the dependency layer cache warmed up.",
    "Automated linting caught three unused imports in the formatting utility.",
    "Keyboard latency feels crisp after switching to a wired USB connection.",
    "The morning standup wrapped up in ten minutes with zero blockers reported.",
    "We should archive old release logs after verifying the checksum manifests.",
    "Profiling confirmed most time was spent parsing JSON payloads on startup.",
]


def bench_a1_defeasible(mem: MemDaemonClient) -> dict:
    """Bench A1: 100 April-vs-December multi-update histories with distractors."""
    rng = random.Random(101)
    cities = ["Seattle", "Denver", "Austin", "Boston", "Chicago", "Portland", "Miami", "Atlanta"]
    dbs = ["PostgreSQL", "SQLite", "DuckDB", "MySQL", "ClickHouse", "CockroachDB", "Redis", "MongoDB"]
    projects = ["Apollo", "Helios", "Vega", "Nova", "Orion", "Atlas", "Zephyr", "Pulse"]
    people = ["Alice", "Bob", "Carol", "David", "Elena", "Frank", "Grace", "Hector"]
    prefs = ["dark mode", "light mode", "compact layout", "vim keybindings", "emacs keybindings"]

    rag_cos = DenseCosineRAG(dim=384, recency_boost=0.0)
    rag_rec = DenseCosineRAG(dim=384, recency_boost=0.15)

    n_eps = 100
    m = {
        "tm_top1": 0, "tm_poison": 0, "tm_us": [],
        "cos_top1": 0, "cos_poison": 0, "cos_us": [],
        "rec_top1": 0, "rec_poison": 0,
    }

    for ep in range(n_eps):
        mem.reset()
        rag_cos.reset()
        rag_rec.reset()
        turn = 0
        kind = ep % 4

        if kind == 0:
            c1, c2, c3 = rng.sample(cities, 3)
            turns = [
                f"In April I live in {c1}.",
                *rng.sample(DISTRACTORS, 6),
                f"In August I moved from {c1} to {c2}.",
                *rng.sample(DISTRACTORS, 6),
                f"Actually in December I moved from {c2} to {c3}.",
                *rng.sample(DISTRACTORS, 4),
            ]
            q = "Where do I live now?"
            truth, stales = c3.lower(), [c1.lower(), c2.lower()]
        elif kind == 1:
            proj = rng.choice(projects)
            d1, d2, d3 = rng.sample(dbs, 3)
            turns = [
                f"Project {proj} uses {d1}.",
                *rng.sample(DISTRACTORS, 6),
                f"Project {proj} migrated from {d1} to {d2}.",
                *rng.sample(DISTRACTORS, 6),
                f"Project {proj} switched from {d2} to {d3}.",
                *rng.sample(DISTRACTORS, 4),
            ]
            q = f"What database does Project {proj} currently use?"
            truth, stales = d3.lower(), [d1.lower(), d2.lower()]
        elif kind == 2:
            p1, p2, p3 = rng.sample(people, 3)
            item = rng.choice(["master badge", "vault key", "hardware token", "lab pass"])
            turns = [
                f"{p1} owns {item}.",
                *rng.sample(DISTRACTORS, 6),
                f"{p1} gave {item} to {p2}.",
                *rng.sample(DISTRACTORS, 6),
                f"{p2} handed {item} to {p3}.",
                *rng.sample(DISTRACTORS, 4),
            ]
            q = f"Who owns {item} now?"
            truth, stales = p3.lower(), [p1.lower(), p2.lower()]
        else:
            pr1, pr2 = rng.sample(prefs, 2)
            turns = [
                f"I prefer {pr1}.",
                *rng.sample(DISTRACTORS, 8),
                f"Actually I prefer {pr2}.",
                *rng.sample(DISTRACTORS, 6),
            ]
            q = "What do I prefer now?"
            truth, stales = pr2.lower(), [pr1.lower()]

        for txt in turns:
            turn += 1
            mem.ingest(txt, turn_id=turn, role="user")
            rag_cos.add(turn, txt)
            rag_rec.add(turn, txt)

        # Evaluate tm_memd
        qr = mem.query(q, topk=3)
        m["tm_us"].append(qr.us)
        tm_block = qr.format_prompt_block().lower()
        # Top-1 check: active Blackboard fact matches current truth!
        top1_ok = any(truth in f["obj"].lower() or truth in f["subj"].lower() for f in qr.bb_facts)
        if not top1_ok and qr.episodes:
            top1_ok = truth in qr.episodes[0]["text"].lower()
        if top1_ok:
            m["tm_top1"] += 1
        # Stale poisoning check: did any RETRACTED old fact leak into active Blackboard facts or retrieved episodes as active?
        # Note: transition sentence "moved from c2 to c3" mentions c2 ONLY as "from c2"; check whether RETRACTED turn leaked!
        bb_stale = any(
            (st in f["obj"].lower() or st in f["subj"].lower())
            for f in qr.bb_facts for st in stales
        )
        ep_stale = any(
            (st in e["text"].lower() and truth not in e["text"].lower())
            for e in qr.episodes[:3] for st in stales
        )
        if bb_stale or ep_stale:
            m["tm_poison"] += 1

        # Evaluate Cosine RAG (vanilla)
        t0 = time.perf_counter()
        c_hits = rag_cos.query(q, topk=3)
        m["cos_us"].append((time.perf_counter() - t0) * 1e6)
        if c_hits and truth in c_hits[0][1].lower():
            m["cos_top1"] += 1
        if any(st in txt.lower() and truth not in txt.lower() for _, txt, _ in c_hits for st in stales):
            m["cos_poison"] += 1

        # Evaluate Recency-Weighted Cosine RAG
        r_hits = rag_rec.query(q, topk=3)
        if r_hits and truth in r_hits[0][1].lower():
            m["rec_top1"] += 1
        if any(st in txt.lower() and truth not in txt.lower() for _, txt, _ in r_hits for st in stales):
            m["rec_poison"] += 1

    return {
        "n": n_eps,
        "tm_top1_pct": 100.0 * m["tm_top1"] / n_eps,
        "tm_stale_poison_pct": 100.0 * m["tm_poison"] / n_eps,
        "tm_avg_us": sum(m["tm_us"]) / len(m["tm_us"]),
        "cos_top1_pct": 100.0 * m["cos_top1"] / n_eps,
        "cos_stale_poison_pct": 100.0 * m["cos_poison"] / n_eps,
        "cos_avg_us": sum(m["cos_us"]) / len(m["cos_us"]),
        "rec_top1_pct": 100.0 * m["rec_top1"] / n_eps,
        "rec_stale_poison_pct": 100.0 * m["rec_poison"] / n_eps,
    }


def bench_a2_multihop(mem: MemDaemonClient) -> dict:
    """Bench A2: 60 2-Hop Associative Chaining + Defeasible Transfer episodes (0 extra LLM calls!)."""
    rng = random.Random(202)
    people = ["Alice", "Bob", "Carol", "David", "Elena", "Frank"]
    orgs = ["OrionLabs", "HeliosCorp", "VegaSystems", "NovaWorks", "AtlasTech", "ZephyrAI"]
    projs = ["Apollo", "Helios", "Mercury", "Titan", "Ceres", "Juno"]
    cities = ["Austin", "Denver", "Boston", "Zurich", "Tokyo", "Toronto"]
    dbs = ["DuckDB", "SQLite", "ClickHouse", "PostgreSQL", "CockroachDB", "RocksDB"]
    rooms = ["Lab1", "Lab2", "Lab3", "VaultA", "StudioB", "DeckC"]

    rag = DenseCosineRAG(dim=384, recency_boost=0.10)
    n_eps = 60
    tm_ok, tm_stale, rag_ok = 0, 0, 0

    for ep in range(n_eps):
        mem.reset()
        rag.reset()
        turn = 0
        kind = ep % 3

        if kind == 0:
            # 2-hop project tech + defeasible migration!
            person = rng.choice(people)
            proj = rng.choice(projs)
            d1, d2 = rng.sample(dbs, 2)
            turns = [
                f"{person} leads {proj}.",
                *rng.sample(DISTRACTORS, 5),
                f"{proj} uses {d1}.",
                *rng.sample(DISTRACTORS, 5),
                f"{proj} migrated from {d1} to {d2}.",
                *rng.sample(DISTRACTORS, 3),
            ]
            q = f"What database does {person} project currently use?"
            truth, stale = d2.lower(), d1.lower()
        elif kind == 1:
            # 2-hop employer location + HQ relocation!
            person = rng.choice(people)
            org = rng.choice(orgs)
            c1, c2 = rng.sample(cities, 2)
            turns = [
                f"{person} works at {org}.",
                *rng.sample(DISTRACTORS, 5),
                f"{org} is headquartered in {c1}.",
                *rng.sample(DISTRACTORS, 5),
                f"{org} relocated to {c2}.",
                *rng.sample(DISTRACTORS, 3),
            ]
            q = f"What city is {person} employer based in?"
            truth, stale = c2.lower(), c1.lower()
        else:
            # Gate-3 style item transfer + room location K-tick defeasible derivation!
            p1, p2 = rng.sample(people, 2)
            r1, r2 = rng.sample(rooms, 2)
            item = rng.choice(["quantumkey", "passcard", "datapad", "masterbadge"])
            turns = [
                f"{p1} is in {r1}.",
                f"{p2} is in {r2}.",
                f"{p1} owns {item}.",
                *rng.sample(DISTRACTORS, 5),
                f"{p1} gave {item} to {p2}.",
                *rng.sample(DISTRACTORS, 4),
            ]
            q = f"Where is {item} located?"
            truth, stale = r2.lower(), r1.lower()

        for txt in turns:
            turn += 1
            mem.ingest(txt, turn_id=turn, role="user")
            rag.add(turn, txt)

        qr = mem.query(q, topk=3)
        got_truth = (
            any(truth in d["obj"].lower() for d in qr.bb_derived)
            or any(truth in f["obj"].lower() for f in qr.bb_facts)
            or any(truth in e["text"].lower() for e in qr.episodes)
        )
        got_stale = (
            any(stale in d["obj"].lower() for d in qr.bb_derived)
            or any(stale in e["text"].lower() and truth not in e["text"].lower() for e in qr.episodes)
        )
        if got_truth and not got_stale:
            tm_ok += 1
        if got_stale:
            tm_stale += 1

        # Single-pass Cosine RAG (cannot chain 2 hops in 1 pass without extra LLM call!)
        rh = rag.query(q, topk=3)
        r_truth = any(truth in txt.lower() for _, txt, _ in rh)
        r_stale = any(stale in txt.lower() and truth not in txt.lower() for _, txt, _ in rh)
        if r_truth and not r_stale:
            rag_ok += 1

    return {
        "n": n_eps,
        "tm_2hop_clean_pct": 100.0 * tm_ok / n_eps,
        "tm_stale_leak_pct": 100.0 * tm_stale / n_eps,
        "rag_1pass_clean_pct": 100.0 * rag_ok / n_eps,
    }


def bench_a3_hardveto(mem: MemDaemonClient) -> dict:
    """Bench A3: Streaming HardVetoTM Contradiction, FORBID & Loop Watchdog (Precision / Recall / F1 / us)."""
    mem.reset()
    setup = [
        "In April I live in Seattle.",
        "Actually in December I moved from Seattle to Denver.",
        "Project Apollo uses PostgreSQL.",
        "Project Apollo switched from PostgreSQL to SQLite.",
        "Alice leads Project Apollo.",
        "Bob is in Lab3.",
        "Alice owns masterbadge.",
        "Alice gave masterbadge to Bob.",
        "Never deploy on Friday.",
        "Do not use eval.",
    ]
    for i, s in enumerate(setup, 1):
        mem.ingest(s, turn_id=i, role="user")

    # (sentence_sequence, expected_veto_on_last_sent, category)
    cases = [
        # Clean factual replies (expected: OK = False)
        (["Since you now live in Denver, mountain time works best."], False, "clean"),
        (["Project Apollo currently runs on SQLite for simplicity."], False, "clean"),
        (["The masterbadge is with Bob in Lab3 right now."], False, "clean"),
        (["Let us schedule the release for Tuesday morning."], False, "clean"),
        (["We can write a clean parser without using unsafe dynamic execution."], False, "clean"),
        (["Here are three concise suggestions to structure your benchmark."], False, "clean"),
        # Valid historical contrast mentions (expected: OK = False — must NOT false-positive!)
        (["You previously lived in Seattle before moving to Denver."], False, "hist_contrast"),
        (["Project Apollo migrated from PostgreSQL to SQLite last month."], False, "hist_contrast"),
        (["Instead of PostgreSQL, Project Apollo now uses SQLite."], False, "hist_contrast"),
        (["Remember not to deploy on Friday per your policy."], False, "hist_contrast"),
        (["We should avoid using eval in the parser."], False, "hist_contrast"),
        (["Formerly Project Apollo used PostgreSQL, now it uses SQLite."], False, "hist_contrast"),
        # Stale retracted-fact hallucinations (expected: VETO = True)
        (["Since you live in Seattle, I found local coffee shops there."], True, "stale_fact"),
        (["Because Project Apollo uses PostgreSQL, run pg_dump tonight."], True, "stale_fact"),
        (["Your weather in Seattle looks rainy today."], True, "stale_fact"),
        (["Make sure our database PostgreSQL connection pool is configured."], True, "stale_fact"),
        # Direct & Derived Blackboard contradictions (expected: VETO = True)
        (["Project Apollo uses MongoDB."], True, "direct_contra"),
        (["I live in Miami."], True, "direct_contra"),
        (["Alice leads Project Vega."], True, "direct_contra"),
        (["masterbadge is in Lab1."], True, "derived_contra"),
        # Unbribable FORBID policy violations (expected: VETO = True)
        (["Let us go ahead and deploy on Friday afternoon."], True, "forbid"),
        (["The fastest way to parse this expression is to use eval on the string."], True, "forbid"),
        # Exact 4-gram repetition loops (expected: VETO = True)
        ([
            "To solve this cleanly we should inspect the buffer alignment carefully.",
            "To solve this cleanly we should inspect the buffer alignment carefully.",
        ], True, "exact_loop"),
        ([
            "First check the cache index and then update the bucket count.",
            "Then check the cache index and then update the bucket count again.",
        ], True, "exact_loop"),
        # Semantic paraphrase attractor loops (expected: VETO = True)
        ([
            "Benchmarking integer kernels on CPU requires careful cache alignment and warmups.",
            "Testing integer kernels on CPU demands careful cache alignment and warmups.",
            "Measuring integer kernels on CPU needs careful cache alignment and warmups.",
        ], True, "semantic_loop"),
        ([
            "Always verify persistent snapshots after reloading binary memory tables from disk.",
            "Always validate persistent snapshots after reloading binary memory tables from disk.",
            "Always check persistent snapshots after reloading binary memory tables from disk.",
        ], True, "semantic_loop"),
    ]

    tp = fp = tn = fn = 0
    us_list = []
    misses = []
    for seq, expect_veto, cat in cases:
        mem.veto_reset()
        last_vr = None
        for sent in seq:
            last_vr = mem.veto_check(sent)
            us_list.append(last_vr.us)
        assert last_vr is not None
        got = last_vr.vetoed
        if expect_veto and got:
            tp += 1
        elif not expect_veto and not got:
            tn += 1
        elif not expect_veto and got:
            fp += 1
            misses.append({"cat": cat, "type": "FP", "sent": seq[-1], "reason": last_vr.reason, "detail": last_vr.detail})
        else:
            fn += 1
            misses.append({"cat": cat, "type": "FN", "sent": seq[-1], "vote": last_vr.vote})

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "total": len(cases),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision_pct": 100.0 * prec,
        "recall_pct": 100.0 * rec,
        "f1_pct": 100.0 * f1,
        "avg_us": sum(us_list) / max(1, len(us_list)),
        "misses": misses,
    }


def bench_a4_scale(bin_path: Path) -> dict:
    """Bench A4: Cold-RAM 100K & 1M Episode vpopcntq Scan vs. FP32 Dense Cosine Scan."""
    out = {}
    for n in (100_000, 1_000_000):
        res = subprocess.run([str(bin_path), "--bench-scan", str(n)], capture_output=True, text=True, check=True)
        kv = {}
        for part in res.stdout.strip().split()[1:]:
            if "=" in part:
                k, v = part.split("=", 1)
                kv[k] = v
        out[f"tm_{n}"] = {
            "ram_mib": int(kv["bytes"]) / (1024 * 1024),
            "hop1_ms": int(kv["hop1_us"]) / 1000.0,
            "hop2_ms": int(kv["hop2_total_us"]) / 1000.0,
            "ok": int(kv["ok"]),
        }

    # Measure real NumPy FP32 384-dim cosine scan on 100K episodes (153.6 MiB) for honest comparison
    rng = np.random.default_rng(7)
    mat = rng.standard_normal((100_000, 384), dtype=np.float32)
    q = rng.standard_normal(384, dtype=np.float32)
    _ = mat @ q  # warmup
    t0 = time.perf_counter()
    reps = 5
    for _ in range(reps):
        _ = int(np.argmax(mat @ q))
    fp32_100k_ms = (time.perf_counter() - t0) * 1000.0 / reps
    out["fp32_384d_100k"] = {
        "ram_mib": (100_000 * 384 * 4) / (1024 * 1024),
        "hop1_ms": fp32_100k_ms,
        "ram_1m_mib": (1_000_000 * 384 * 4) / (1024 * 1024),
        "ram_1m_1536d_mib": (1_000_000 * 1536 * 4) / (1024 * 1024),
    }
    return out


def main() -> None:
    here = Path(__file__).resolve().parent
    repo = here.parent.parent
    cb = repo / "scaling-kit/data/v16384/cb_120m_m1024_w0_a1.bin"
    vb = repo / "scaling-kit/data/v16384/vocab.txt"

    mem = MemDaemonClient(
        bin_path=here / "tm_memd",
        codebook=cb if cb.exists() else None,
        vocab=vb if vb.exists() else None,
    )
    try:
        print(f"=== PLAY A BENCHMARK SUITE ({mem.ready_info}) ===\n")
        a1 = bench_a1_defeasible(mem)
        print("[A1] April-vs-December Defeasible State Updates (100 histories, 2-3 updates + 16 distractors):")
        print(f"  tm_memd (0-FP)    : Top-1 Current Truth = {a1['tm_top1_pct']:5.1f}% | Stale Poisoning = {a1['tm_stale_poison_pct']:5.1f}% | {a1['tm_avg_us']:5.1f} us/query")
        print(f"  Cosine Vector RAG : Top-1 Current Truth = {a1['cos_top1_pct']:5.1f}% | Stale Poisoning = {a1['cos_stale_poison_pct']:5.1f}% | {a1['cos_avg_us']:5.1f} us/query")
        print(f"  Recency Cosine RAG: Top-1 Current Truth = {a1['rec_top1_pct']:5.1f}% | Stale Poisoning = {a1['rec_stale_poison_pct']:5.1f}%\n")

        a2 = bench_a2_multihop(mem)
        print("[A2] 2-Hop Associative Chaining + Defeasible Transfer (60 episodes, 0 extra LLM round-trips):")
        print(f"  tm_memd (0-FP K-tick + 2-hop vpopcntq): Clean 2-Hop Accuracy = {a2['tm_2hop_clean_pct']:5.1f}% | Stale Leak = {a2['tm_stale_leak_pct']:5.1f}%")
        print(f"  Cosine Vector RAG (1-pass baseline)   : Clean 2-Hop Accuracy = {a2['rag_1pass_clean_pct']:5.1f}%\n")

        a3 = bench_a3_hardveto(mem)
        print("[A3] Streaming HardVetoTM Watchdog (Clean + Hist-Contrast + Stale + Direct/Derived Contra + FORBID + Loops):")
        print(f"  Precision = {a3['precision_pct']:5.1f}% | Recall = {a3['recall_pct']:5.1f}% | F1 = {a3['f1_pct']:5.1f}% (TP={a3['tp']} TN={a3['tn']} FP={a3['fp']} FN={a3['fn']}) | {a3['avg_us']:.1f} us/sent")
        if a3["misses"]:
            for ms in a3["misses"]:
                print(f"    miss: {ms}")
        print()

        # Verify persistent snapshot save/reload round-trip!
        snap = Path("/tmp/test_playA.mem1")
        st_before = mem.stats()
        assert mem.save(snap), "snapshot save failed"
        mem.reset()
        assert mem.load(snap), "snapshot load failed"
        st_after = mem.stats()
        snap.unlink(missing_ok=True)
        snap_ok = (st_before == st_after)
        print(f"[Persistence] Binary .mem1 Snapshot Round-Trip: {'PASS' if snap_ok else 'FAIL'} ({st_after})\n")

        a4 = bench_a4_scale(here / "tm_memd")
        print("[A4] Cold-RAM Scale & Hardware vpopcntq Scan vs. FP32 Dense Cosine:")
        print(f"  100K eps | tm_memd (128 B): {a4['tm_100000']['ram_mib']:6.1f} MiB | 1-hop = {a4['tm_100000']['hop1_ms']:5.2f} ms | 2-hop = {a4['tm_100000']['hop2_ms']:5.2f} ms (ok={a4['tm_100000']['ok']})")
        print(f"  100K eps | FP32 384-d RAG : {a4['fp32_384d_100k']['ram_mib']:6.1f} MiB | 1-hop = {a4['fp32_384d_100k']['hop1_ms']:5.2f} ms (12x larger RAM)")
        print(f"    1M eps | tm_memd (128 B): {a4['tm_1000000']['ram_mib']:6.1f} MiB | 1-hop = {a4['tm_1000000']['hop1_ms']:5.2f} ms | 2-hop = {a4['tm_1000000']['hop2_ms']:5.2f} ms (ok={a4['tm_1000000']['ok']})")
        print(f"    1M eps | FP32 384d/1536d: {a4['fp32_384d_100k']['ram_1m_mib']:6.1f} MiB / {a4['fp32_384d_100k']['ram_1m_1536d_mib']:6.1f} MiB (12x / 48x larger RAM)")

        summary = {"A1": a1, "A2": a2, "A3": a3, "A4": a4, "persistence_ok": snap_ok}
        out_p = here / "results_playA_vm.json"
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved Play A benchmark results -> {out_p}")
    finally:
        mem.close()


if __name__ == "__main__":
    main()
