#!/usr/bin/env python3
"""unified-tm data: long-document LM streams, generative recall/synthesis episodes, continual domains.

All tokens use the unchanged Wall 2 word vocab (concept-tm/data/vocab.txt, V=8192, <eos>=0, <unk>=1).

Outputs (unified-tm/data/, git-ignored):
  lm_train.u16        FineWeb-Edu documents (rows >= 100000; codebook used rows < 57448) interleaved
                      with Set-A generative episodes (training format: ctx <eos> query <eos> the ANSWER <eos>)
  lm_val.u16          held-out FineWeb-Edu tail documents (last 4000 rows, never seen by codebook or LM)
  lm_val_bytes.u8     true byte length (word chars + 1 space) of every val token, <unk> included
  lm_val_tag.u8       bit0: delayed-recall token (content word whose most recent previous occurrence in
                      the same document lies 100..1500 tokens back); bit1: content token (id>=24, not <unk>)
  gen_test.ugen       Set-B episodes (zero word overlap with Set A): prompt = ctx <eos> query <eos> the
                      types: 0 = 1-hop synonym recall (answer in context), 1 = 2-hop chain (answer in context),
                             2 = category synthesis (answer NOT in context: animal / person / vehicle)
  meta.json
"""

from __future__ import annotations

import array
import importlib.util
import json
import random
import re
import struct
from pathlib import Path

import pyarrow.parquet as pq

REPO = Path("/home/antigravity/Setarip2014/Tsetlin-LM")
RAW = Path("/home/antigravity/wide_raw")
OUT = REPO / "unified-tm/data"
OUT.mkdir(parents=True, exist_ok=True)
WORD_RE = re.compile(r"[a-z]+")

spec = importlib.util.spec_from_file_location("w3", REPO / "kv-attn-tm/prep_wall3_data.py")
w3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w3)
w2i, vocab = w3.w2i, w3.vocab

LM_TRAIN_TOKENS = 5_000_000
VAL_TOKENS = 300_000
HOLDOUT = 4000
CUE = [0, w2i["the"]]
CAT_WORD = {"animal": w2i["animal"], "person": w2i["person"], "vehicle": w2i["vehicle"]}


def fwe_docs(row_lo: int, row_hi: int | None, min_words: int):
    pf = pq.ParquetFile(RAW / "fwe_000.parquet")
    n_rows = pf.metadata.num_rows
    hi = n_rows if row_hi is None else row_hi
    if row_lo < 0:
        row_lo = n_rows + row_lo
    row = 0
    for batch in pf.iter_batches(batch_size=512, columns=["text"]):
        for txt in batch.column(0).to_pylist():
            r = row
            row += 1
            if r < row_lo:
                continue
            if r >= hi:
                return
            ws = WORD_RE.findall((txt or "").lower())
            if len(ws) >= min_words:
                yield ws


def gen_category_episode(rng: random.Random, split: str, W: int):
    """3 facts 'the [X] waited near the [PL]' with X from animal/person/vehicle (one each).
    Query names the target place by its held-out synonym; answer = category word of X (never in context)."""
    S = w3.SETS[split]
    cats = ["animal", "person", "vehicle"]
    rng.shuffle(cats)
    subj = []
    for c in cats:
        a, b = rng.choice(S[c])
        subj.append((c, a if rng.random() < 0.5 else b))
    pls = rng.sample(S["place"], 3)
    pls = [(a, b) if rng.random() < 0.5 else (b, a) for a, b in pls]
    facts = [w3.tok_ids(["the", subj[i][1], "waited", "near", "the", pls[i][0]]) for i in range(3)]
    qry = ["what", "stayed", "close", "to", "the", pls[0][1]]
    banned = w3.ALL_CONCEPT_IDS | {w2i[w] for w in qry} | set(CAT_WORD.values())
    ep = w3.build_episode(rng, W, w3.prose_all, facts, qry, subj[0][1], 6, banned, 0, 100)
    if ep is None:
        return None
    ctx, q, _tid, tpos, _qt = ep
    return ctx, q, CAT_WORD[subj[0][0]], tpos, 2


def episode_stream(ep):
    ctx, q, ans, _tpos, _qt = ep
    return list(ctx) + [0] + list(q) + CUE + [ans, 0]


def make_eps(split: str, n_each: int, seed: int):
    rng = random.Random(seed)
    eps = []
    makers = [
        lambda: (lambda e: None if e is None else (e[0], e[1], e[2], e[3], 0))(w3.gen_task1_episode(rng, split, 256, w3.prose_all, 100)),
        lambda: (lambda e: None if e is None else (e[0], e[1], e[2], e[3], 1))(w3.gen_task2_2hop_episode(rng, split, 512, w3.prose_all)),
        lambda: gen_category_episode(rng, split, 256),
    ]
    for mk in makers:
        got = 0
        while got < n_each:
            e = mk()
            if e is not None:
                eps.append(e)
                got += 1
    return eps


def main() -> None:
    meta: dict = {}
    # ---- Set-A training episodes and Set-B test episodes ----
    train_eps = make_eps("A", 1000, 7001)
    test_eps = make_eps("B", 300, 7002)
    rng = random.Random(7003)
    rng.shuffle(train_eps)

    # ---- LM train: FineWeb-Edu docs interleaved with training episodes ----
    docs = []
    n_tok = 0
    for ws in fwe_docs(100_000, None, 400):
        ids = [w2i.get(w, 1) for w in ws]
        docs.append(ids)
        n_tok += len(ids) + 1
        if n_tok >= LM_TRAIN_TOKENS:
            break
    stream = array.array("H")
    ep_every = max(1, len(docs) // max(1, len(train_eps)))
    ei = 0
    for di, d in enumerate(docs):
        stream.extend(d)
        stream.append(0)
        if di % ep_every == 0 and ei < len(train_eps):
            stream.extend(episode_stream(train_eps[ei]))
            ei += 1
    while ei < len(train_eps):
        stream.extend(episode_stream(train_eps[ei]))
        ei += 1
    (OUT / "lm_train.u16").write_bytes(stream.tobytes())
    meta["lm_train_tokens"] = len(stream)
    meta["lm_train_fineweb_docs"] = len(docs)
    meta["lm_train_episodes"] = len(train_eps)
    meta["lm_train_unk_pct"] = round(100.0 * stream.count(1) / len(stream), 3)

    # ---- LM val: held-out tail docs with byte lengths and delayed-recall tags ----
    val = array.array("H")
    vbytes = array.array("B")
    vtag = array.array("B")
    n_docs = 0
    for ws in fwe_docs(-HOLDOUT, None, 1000):
        last: dict[int, int] = {}
        for pos, w in enumerate(ws):
            t = w2i.get(w, 1)
            tag = 0
            if t >= 24:
                tag |= 2
                if t in last and 100 <= pos - last[t] <= 1500:
                    tag |= 1
                last[t] = pos
            val.append(t)
            vbytes.append(min(255, len(w) + 1))
            vtag.append(tag)
        val.append(0)
        vbytes.append(1)
        vtag.append(0)
        n_docs += 1
        if len(val) >= VAL_TOKENS:
            break
    (OUT / "lm_val.u16").write_bytes(val.tobytes())
    (OUT / "lm_val_bytes.u8").write_bytes(vbytes.tobytes())
    (OUT / "lm_val_tag.u8").write_bytes(vtag.tobytes())
    meta["lm_val_tokens"] = len(val)
    meta["lm_val_docs"] = n_docs
    meta["lm_val_bytes"] = int(sum(vbytes))
    meta["lm_val_unk_pct"] = round(100.0 * val.count(1) / len(val), 3)
    meta["lm_val_delayed_recall_tokens"] = int(sum(1 for x in vtag if x & 1))
    meta["lm_val_content_tokens"] = int(sum(1 for x in vtag if x & 2))

    # ---- Generative test episodes (Set B) ----
    with open(OUT / "gen_test.ugen", "wb") as f:
        f.write(struct.pack("<2I", 0x5547454E, len(test_eps)))
        for ctx, q, ans, _tpos, qt in test_eps:
            prompt = list(ctx) + [0] + list(q) + CUE
            in_ctx = 1 if ans in ctx else 0
            f.write(struct.pack("<4H", len(prompt), ans, qt, in_ctx))
            f.write(struct.pack(f"<{len(prompt)}H", *prompt))
    meta["gen_test_episodes"] = len(test_eps)
    meta["gen_types"] = {"0": "1-hop synonym recall W=256", "1": "2-hop chain W=512", "2": "category synthesis W=256 (answer not in context)"}
    meta["cue"] = "<eos> the"
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
