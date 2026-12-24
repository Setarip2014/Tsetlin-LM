#!/usr/bin/env python3
"""Codebook-resolution upgrade: build a broad 100M+ word corpus (FineWeb-Edu + Wikipedia +
UltraChat dialogue + the original TinyStories-mix) tokenized into the EXISTING Wall 2
word vocab (concept-tm/data/vocab.txt, V=8192, ids unchanged so every codebook / consumer
stays compatible).

Raw parquet shards are expected in /home/antigravity/wide_raw (fetched with curl from
huggingface.co; see concept-tm/README.md). The last HOLDOUT docs of each web shard are
never written here; unified-tm/prep_unified_data.py takes its long validation documents
from that held-out tail.

Outputs (git-ignored):
  concept-tm/data/wide_train.u16    uint16 word ids, <eos>=0 between documents
  concept-tm/data/wide_counts.u32   per-id counts on wide_train
  concept-tm/data/wide_meta.json    per-source word counts and <unk> rates
"""

from __future__ import annotations

import array
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import pyarrow.parquet as pq

REPO = Path("/home/antigravity/Setarip2014/Tsetlin-LM")
RAW = Path("/home/antigravity/wide_raw")
DATA = REPO / "concept-tm/data"
WORD_RE = re.compile(r"[a-z]+")
HOLDOUT_ROWS = 4000  # tail rows of each web shard reserved for unified-tm validation

SOURCES = {
    # name: (parquet file, text column kind, word budget)
    "fineweb_edu": ("fwe_000.parquet", "text", 45_000_000),
    "wikipedia": ("wiki_01.parquet", "text", 35_000_000),
    "ultrachat": ("ultrachat_0.parquet", "messages", 15_000_000),
}


def load_vocab() -> dict[str, int]:
    words = (DATA / "vocab.txt").read_text(encoding="utf-8").split("\n")
    return {w: i for i, w in enumerate(words) if w}


def encode_source(name: str) -> tuple[str, bytes, int, int]:
    fname, kind, budget = SOURCES[name]
    w2i = load_vocab()
    pf = pq.ParquetFile(RAW / fname)
    n_rows = pf.metadata.num_rows
    stop_row = n_rows - HOLDOUT_ROWS
    out = array.array("H")
    n_words = 0
    n_unk = 0
    row = 0
    col = "text" if kind == "text" else "messages"
    for batch in pf.iter_batches(batch_size=256, columns=[col]):
        for item in batch.column(0).to_pylist():
            if row >= stop_row or n_words >= budget:
                break
            row += 1
            if not item:
                continue
            if kind == "messages":
                txt = "\n".join(m.get("content", "") for m in item if m)
            else:
                txt = item
            ws = WORD_RE.findall(txt.lower())
            if len(ws) < 20:
                continue
            ids = [w2i.get(w, 1) for w in ws]
            n_unk += sum(1 for i in ids if i == 1)
            out.extend(ids)
            out.append(0)
            n_words += len(ids)
        if row >= stop_row or n_words >= budget:
            break
    print(f"[{name}] rows={row}/{n_rows} words={n_words} unk={100.0 * n_unk / max(1, n_words):.2f}%",
          file=sys.stderr, flush=True)
    return name, out.tobytes(), n_words, n_unk


def main() -> None:
    with Pool(len(SOURCES)) as pool:
        parts = pool.map(encode_source, list(SOURCES))
    ts = array.array("H")
    ts.frombytes((DATA / "train_words.u16").read_bytes())
    meta = {"sources": {}, "vocab": "concept-tm/data/vocab.txt (unchanged ids)"}
    full = array.array("H")
    # Interleave in fixed order: TinyStories-mix first, then web/dialogue shards.
    full.extend(ts)
    meta["sources"]["tinystories_mix"] = {"words": len(ts), "unk_pct": round(100.0 * ts.count(1) / len(ts), 3)}
    for name, raw, n_words, n_unk in parts:
        a = array.array("H")
        a.frombytes(raw)
        full.extend(a)
        meta["sources"][name] = {"words": n_words, "unk_pct": round(100.0 * n_unk / max(1, n_words), 3)}
    counts = array.array("I", [0] * 8192)
    for t in full:
        counts[t] += 1
    (DATA / "wide_train.u16").write_bytes(full.tobytes())
    (DATA / "wide_counts.u32").write_bytes(counts.tobytes())
    meta["total_tokens"] = len(full)
    meta["unk_pct_total"] = round(100.0 * counts[1] / len(full), 3)
    (DATA / "wide_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
