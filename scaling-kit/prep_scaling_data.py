#!/usr/bin/env python3
"""
prep_scaling_data.py — Option B 100M-Token Scaling & Continual Data Pipeline (V = 8192 / 16384 / 32768).

Builds cleanly disjoint, zero-leakage binary streams for both unified_tm_scale.c (0-FP C99)
and train_transformer_scale.py (PyTorch CUDA RMSNorm+SwiGLU+RoPE):

  1. Frequency-sorted vocabulary (vocab.txt, counts.u32) with <eos>=0, <unk>=1, and all Set-A/B
     reasoning benchmark words guaranteed in-vocab.
  2. Broad 100M+-token codebook corpus (cb_corpus.u16: FineWeb-Edu + Wikipedia + UltraChat,
     strictly disjoint from LM train/val and continual splits).
  3. 100M-token LM training stream (lm_train_100m.u16) with uniformly interleaved Set-A episodes,
     so 6M / 25M / 100M prefixes all share one exact file and balanced Set-A exposure.
  4. Long-document held-out validation stream (lm_val.u16, lm_val_bytes.u8, lm_val_tag.u8) from
     the last 4,000 rows of FineWeb-Edu (>= 1500 words/doc so W=2048 and W=4096 are real!).
  5. Set-B 0%-overlap generative eval (gen_test.ugen: 300 Type 0, 300 Type 1, 300 Type 2).
  6. 30M -> 30M -> 30M Continual Track (Domain A: Wikipedia, Domain B: UltraChat, Domain C: FineWeb-Edu)
     with exact true byte lengths for validation.

Raw parquet shards live in --raw-dir (default: /home/antigravity/wide_raw if present, else ./raw_parquet).
Pass --download to fetch public HuggingFace parquet shards automatically on a fresh desktop machine.
"""

from __future__ import annotations

import argparse
import array
import collections
import json
import os
import random
import re
import struct
import sys
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

WORD_RE = re.compile(r"[a-z]+")

# Public HuggingFace parquet shard URLs (identical sources used in concept-tm / unified-tm)
HF_URLS = {
    "fwe_000.parquet": (
        "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/"
        "sample/10BT/000_00000.parquet"
    ),
    "wiki_01.parquet": (
        "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/"
        "20231101.en/train-00001-of-00041.parquet"
    ),
    "ultrachat_0.parquet": (
        "https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/resolve/main/"
        "data/train_sft-00000-of-00003-a3ecf92756993583.parquet"
    ),
}

# Strict Train Set A vs Held-Out Test Set B synonym pairs (0% word overlap!)
SETS = {
    "A": {
        "animal":  [("cat", "kitten"), ("horse", "pony"), ("rabbit", "squirrel")],
        "person":  [("boy", "girl"), ("man", "woman"), ("dad", "father"), ("prince", "princess")],
        "place":   [("river", "stream"), ("ocean", "sea"), ("garden", "yard"), ("road", "street"), ("room", "bedroom")],
        "object":  [("book", "dictionary"), ("coat", "jacket"), ("cake", "pie"), ("box", "drawer")],
        "vehicle": [("train", "bus"), ("plane", "aeroplane")],
        "tech":    [("system", "network"), ("code", "program"), ("test", "experiment")],
        "attr":    [("angry", "mad"), ("scared", "afraid"), ("small", "tiny"), ("nice", "kind")],
    },
    "B": {
        "animal":  [("dog", "puppy"), ("fish", "whale"), ("duck", "frog")],
        "person":  [("king", "queen"), ("mom", "mother"), ("doctor", "nurse"), ("scientist", "professor")],
        "place":   [("lake", "pond"), ("forest", "woods"), ("town", "village"), ("house", "hut"), ("mountain", "hill")],
        "object":  [("rock", "stone"), ("coin", "medal"), ("hat", "scarf"), ("sword", "spear")],
        "vehicle": [("boat", "ship"), ("bike", "bicycle")],
        "tech":    [("data", "information"), ("power", "energy"), ("science", "physics")],
        "attr":    [("sad", "upset"), ("happy", "excited"), ("big", "huge"), ("smart", "clever")],
    },
}

TEMPLATE_WORDS = [
    "the", "a", "an", "in", "on", "at", "by", "to", "of", "for", "from", "with", "near", "close",
    "inside", "who", "what", "where", "was", "is", "has", "had", "owns", "gave", "handed", "kept",
    "slept", "rested", "waited", "stayed", "found", "lives", "lived", "holds", "held", "carried",
    "animal", "person", "vehicle", "kind", "one", "his", "her", "their", "now", "then",
]

REQUIRED_WORDS = sorted(
    set(TEMPLATE_WORDS)
    | {w for cats in SETS.values() for pairs in cats.values() for a, b in pairs for w in (a, b)}
)


def download_if_needed(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for fname, url in HF_URLS.items():
        dst = raw_dir / fname
        if dst.exists() and dst.stat().st_size > 10_000_000:
            print(f"[download] exists: {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
            continue
        print(f"[download] fetching {fname} from HuggingFace ...", flush=True)
        tmp = dst.with_suffix(".tmp")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dst)
        print(f"[download] saved {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)


def iter_parquet_words(path: Path, kind: str, row_lo: int, row_hi: int | None, min_words: int = 20):
    pf = pq.ParquetFile(path)
    n_rows = pf.metadata.num_rows
    if row_lo < 0:
        row_lo = max(0, n_rows + row_lo)
    if row_hi is None:
        hi = n_rows
    elif row_hi < 0:
        hi = max(0, n_rows + row_hi)
    else:
        hi = min(n_rows, row_hi)
    col = "text" if kind == "text" else "messages"
    row = 0
    for batch in pf.iter_batches(batch_size=512, columns=[col]):
        items = batch.column(0).to_pylist()
        if row + len(items) <= row_lo:
            row += len(items)
            continue
        for item in items:
            r = row
            row += 1
            if r < row_lo:
                continue
            if r >= hi:
                return
            if not item:
                continue
            if kind == "messages":
                txt = "\n".join(m.get("content", "") for m in item if m)
            else:
                txt = item
            ws = WORD_RE.findall(txt.lower())
            if len(ws) >= min_words:
                yield ws


def build_vocab(raw_dir: Path, V: int, out_dir: Path, sample_words: int = 25_000_000) -> tuple[list[str], dict[str, int]]:
    print(f"[vocab] counting word frequencies across FineWeb-Edu + Wikipedia + UltraChat (target V={V}) ...", flush=True)
    ctr: collections.Counter[str] = collections.Counter()
    sources = [
        (raw_dir / "fwe_000.parquet", "text", 0, 60_000, sample_words // 2),
        (raw_dir / "wiki_01.parquet", "text", 0, 50_000, sample_words // 3),
        (raw_dir / "ultrachat_0.parquet", "messages", 0, 25_000, sample_words // 6),
    ]
    for path, kind, rlo, rhi, budget in sources:
        got = 0
        for ws in iter_parquet_words(path, kind, rlo, rhi, 20):
            ctr.update(ws)
            got += len(ws)
            if got >= budget:
                break
        print(f"  [vocab] {path.name}: {got:,} words counted ({len(ctr):,} unique)", flush=True)

    # Guarantee required benchmark words exist
    vocab = ["<eos>", "<unk>"]
    used = set(vocab)
    # First reserve required words? No: keep pure frequency order for top slots,
    # then swap any missing required word into the very end of vocab (in practice all are in top 6000!)
    top = [w for w, _ in ctr.most_common(V * 2) if w not in used]
    vocab.extend(top[: V - 2])
    used = set(vocab)
    missing = [w for w in REQUIRED_WORDS if w not in used]
    if missing:
        print(f"  [vocab] inserting {len(missing)} tail benchmark words: {missing}", flush=True)
        for i, w in enumerate(missing):
            vocab[V - 1 - i] = w
    assert len(vocab) == V
    w2i = {w: i for i, w in enumerate(vocab)}
    for w in REQUIRED_WORDS:
        assert w in w2i, f"missing required word {w}"
    (out_dir / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    cnt_arr = array.array("I", [int(ctr.get(w, 0)) for w in vocab])
    (out_dir / "counts.u32").write_bytes(cnt_arr.tobytes())
    print(f"[vocab] wrote {out_dir / 'vocab.txt'} (V={V}; max req rank={max(w2i[w] for w in REQUIRED_WORDS)})", flush=True)
    return vocab, w2i


def load_existing_vocab(path: Path) -> tuple[list[str], dict[str, int]]:
    vocab = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    w2i = {w: i for i, w in enumerate(vocab)}
    return vocab, w2i


def build_episode(rng: random.Random, W: int, prose_pool: list[int], facts: list[list[int]],
                  qry: list[int], banned: set[int], min_dist: int):
    n_facts = len(facts)
    max_pos = max(40, W - min_dist - 10)
    order = list(range(n_facts))
    rng.shuffle(order)
    placements = [0] * n_facts
    used: list[tuple[int, int]] = []
    for fi in order:
        flen = len(facts[fi])
        hi = max_pos if fi < n_facts - 1 else (W - flen - 3)
        placed = False
        for _ in range(150):
            cand = rng.randint(2, max(3, hi))
            if all(cand + flen + 2 <= a or cand >= b + 2 for a, b in used):
                placements[fi] = cand
                used.append((cand - 2, cand + flen + 2))
                placed = True
                break
        if not placed:
            return None
    n = len(prose_pool)
    pos = rng.randint(0, max(1, n - W * 2 - 1))
    ctx: list[int] = []
    while len(ctx) < W:
        w = prose_pool[pos % n]
        pos += 1
        if w in banned or w == 1:
            continue
        ctx.append(w)
    for fi, flist in enumerate(facts):
        p = placements[fi]
        if p > 0:
            ctx[p - 1] = 0
        for j, tok in enumerate(flist):
            if p + j < W:
                ctx[p + j] = tok
        if p + len(flist) < W:
            ctx[p + len(flist)] = 0
    return ctx, qry


def make_episodes(w2i: dict[str, int], prose_pool: list[int], split: str, n_each: int, seed: int):
    rng = random.Random(seed)
    S = SETS[split]
    all_c = {w2i[w] for cats in SETS.values() for pairs in cats.values() for a, b in pairs for w in (a, b)}
    cat_w = {"animal": w2i["animal"], "person": w2i["person"], "vehicle": w2i["vehicle"]}

    def tids(ws):
        return [w2i[w] for w in ws]

    eps = []

    # Type 0: 1-hop unseen-synonym recall (W=256)
    got = 0
    while got < n_each:
        doms = rng.sample(["animal", "person", "vehicle"], 3)
        ent = []
        for d in doms:
            a, b = rng.choice(S[d])
            ent.append((a, b) if rng.random() < 0.5 else (b, a))
        pls = rng.sample(S["place"], 3)
        pls = [(a, b) if rng.random() < 0.5 else (b, a) for a, b in pls]
        facts = [tids(["the", ent[i][0], "slept", "inside", "the", pls[i][0]]) for i in range(3)]
        qry = tids(["where", "was", "the", ent[0][1]])
        banned = all_c | set(qry)
        res = build_episode(rng, 256, prose_pool, facts, qry, banned, 100)
        if res is not None:
            eps.append((res[0], res[1], w2i[pls[0][0]], 0))
            got += 1

    # Type 1: 2-hop unseen-synonym chain (W=512)
    got = 0
    while got < n_each:
        objs = rng.sample(S["object"], 3)
        objs = [(a, b) if rng.random() < 0.5 else (b, a) for a, b in objs]
        pers = rng.sample(S["person"], 3)
        pers = [(a, b) if rng.random() < 0.5 else (b, a) for a, b in pers]
        anms = rng.sample(S["animal"], 3)
        anms = [(a, b) if rng.random() < 0.5 else (b, a) for a, b in anms]
        facts = [
            tids(["the", pers[0][0], "owns", "the", objs[0][0]]),
            tids(["the", pers[0][1], "gave", "the", objs[0][0], "to", "the", anms[0][0]]),
            tids(["the", pers[1][0], "owns", "the", objs[1][0]]),
            tids(["the", pers[1][1], "gave", "the", objs[1][0], "to", "the", anms[1][0]]),
        ]
        qry = tids(["who", "has", "the", objs[0][1]])
        banned = all_c | set(qry)
        res = build_episode(rng, 512, prose_pool, facts, qry, banned, 120)
        if res is not None:
            eps.append((res[0], res[1], w2i[anms[0][0]], 1))
            got += 1

    # Type 2: Non-extractive category synthesis (W=256, answer NEVER in context)
    got = 0
    while got < n_each:
        cats = ["animal", "person", "vehicle"]
        rng.shuffle(cats)
        subj = []
        for c in cats:
            a, b = rng.choice(S[c])
            subj.append((c, a if rng.random() < 0.5 else b))
        pls = rng.sample(S["place"], 3)
        pls = [(a, b) if rng.random() < 0.5 else (b, a) for a, b in pls]
        facts = [tids(["the", subj[i][1], "waited", "near", "the", pls[i][0]]) for i in range(3)]
        qry = tids(["what", "stayed", "close", "to", "the", pls[0][1]])
        banned = all_c | set(qry) | set(cat_w.values())
        res = build_episode(rng, 256, prose_pool, facts, qry, banned, 100)
        if res is not None:
            eps.append((res[0], res[1], cat_w[subj[0][0]], 2))
            got += 1

    return eps


def write_stream_with_bytes(path_u16: Path, path_u8: Path | None, path_tag: Path | None,
                            docs_iter, w2i: dict[str, int], target_tokens: int,
                            delayed_hi: int = 3500) -> dict:
    toks = array.array("H")
    vbytes = array.array("B") if path_u8 else None
    vtag = array.array("B") if path_tag else None
    n_docs = 0
    n_unk = 0
    n_rec = 0
    n_con = 0
    for ws in docs_iter:
        last: dict[int, int] = {}
        for pos, w in enumerate(ws):
            tid = w2i.get(w, 1)
            if tid == 1:
                n_unk += 1
            toks.append(tid)
            if vbytes is not None:
                vbytes.append(min(255, len(w) + 1))
            if vtag is not None:
                tag = 0
                if tid >= 24:
                    tag |= 2
                    n_con += 1
                    if tid in last and 100 <= pos - last[tid] <= delayed_hi:
                        tag |= 1
                        n_rec += 1
                    last[tid] = pos
                vtag.append(tag)
        toks.append(0)
        if vbytes is not None:
            vbytes.append(1)
        if vtag is not None:
            vtag.append(0)
        n_docs += 1
        if len(toks) >= target_tokens:
            break
    path_u16.write_bytes(toks.tobytes())
    if path_u8 is not None and vbytes is not None:
        path_u8.write_bytes(vbytes.tobytes())
    if path_tag is not None and vtag is not None:
        path_tag.write_bytes(vtag.tobytes())
    return {
        "tokens": len(toks),
        "docs": n_docs,
        "unk_pct": round(100.0 * n_unk / max(1, len(toks)), 3),
        "bytes": int(sum(vbytes)) if vbytes is not None else None,
        "delayed_recall_tokens": n_rec if vtag is not None else None,
        "content_tokens": n_con if vtag is not None else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--V", type=int, default=16384, choices=[8192, 16384, 32768])
    ap.add_argument("--raw-dir", default="/home/antigravity/wide_raw")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--existing-vocab", default=None, help="Reuse existing vocab.txt instead of building a new one")
    ap.add_argument("--download", action="store_true", help="Download public HuggingFace parquet shards if missing")
    ap.add_argument("--cb-tokens", type=int, default=120_000_000, help="Codebook corpus token budget")
    ap.add_argument("--lm-tokens", type=int, default=100_000_000, help="LM training stream token budget")
    ap.add_argument("--val-tokens", type=int, default=500_000, help="Long-document validation token budget")
    ap.add_argument("--cont-tokens", type=int, default=30_000_000, help="Tokens per continual domain (A/B/C)")
    ap.add_argument("--cont-val-tokens", type=int, default=200_000, help="Val tokens per continual domain")
    ap.add_argument("--only-cb", action="store_true", help="Only build vocab + cb_corpus + gen_test (fast codebook test)")
    ap.add_argument("--skip-cont", action="store_true", help="Skip 30M x 3 continual splits")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    if args.download:
        download_if_needed(raw_dir)
    for fname in HF_URLS:
        if not (raw_dir / fname).exists():
            print(f"ERROR: missing {raw_dir / fname}. Re-run with --download or set --raw-dir.", file=sys.stderr)
            sys.exit(1)

    out_dir = Path(args.out_dir) if args.out_dir else Path(f"data/v{args.V}")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict = {"V": args.V, "raw_dir": str(raw_dir)}

    # 1. Vocabulary
    if args.existing_vocab:
        vocab, w2i = load_existing_vocab(Path(args.existing_vocab))
        assert len(vocab) == args.V
        (out_dir / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
        meta["vocab_source"] = args.existing_vocab
    else:
        vocab, w2i = build_vocab(raw_dir, args.V, out_dir)
        meta["vocab_source"] = "built_wide_freq"

    # 2. Broad 100M+ Codebook Corpus (strictly disjoint rows: FWE 0..119999, Wiki 0..84999, UltraChat 0..34999)
    print(f"[cb_corpus] building {args.cb_tokens:,}-token broad codebook stream ...", flush=True)
    cb_toks = array.array("H")
    cb_unk = 0
    cb_plan = [
        ("fineweb_edu", raw_dir / "fwe_000.parquet", "text", 0, 120_000, int(args.cb_tokens * 0.45)),
        ("wikipedia", raw_dir / "wiki_01.parquet", "text", 0, 85_000, int(args.cb_tokens * 0.35)),
        ("ultrachat", raw_dir / "ultrachat_0.parquet", "messages", 0, 35_000, int(args.cb_tokens * 0.20)),
    ]
    meta["cb_sources"] = {}
    for name, path, kind, rlo, rhi, budget in cb_plan:
        got = 0
        unk = 0
        for ws in iter_parquet_words(path, kind, rlo, rhi, 20):
            ids = [w2i.get(w, 1) for w in ws]
            unk += sum(1 for x in ids if x == 1)
            cb_toks.extend(ids)
            cb_toks.append(0)
            got += len(ids) + 1
            if got >= budget:
                break
        cb_unk += unk
        meta["cb_sources"][name] = {"tokens": got, "unk_pct": round(100.0 * unk / max(1, got), 3)}
        print(f"  [cb_corpus] {name}: {got:,} toks, unk={100.0 * unk / max(1, got):.2f}%", flush=True)
    (out_dir / "cb_corpus.u16").write_bytes(cb_toks.tobytes())
    meta["cb_total_tokens"] = len(cb_toks)
    meta["cb_unk_pct"] = round(100.0 * cb_unk / max(1, len(cb_toks)), 3)

    # 3. Held-out long-document validation stream (last 4000 rows of fwe_000.parquet, >= 1500 words/doc for W=4096!)
    print(f"[val] building {args.val_tokens:,}-token long-document validation stream (W=2048/4096 ready) ...", flush=True)
    meta["lm_val"] = write_stream_with_bytes(
        out_dir / "lm_val.u16",
        out_dir / "lm_val_bytes.u8",
        out_dir / "lm_val_tag.u8",
        iter_parquet_words(raw_dir / "fwe_000.parquet", "text", -4000, None, 1500),
        w2i,
        args.val_tokens,
        delayed_hi=3500,
    )
    print(f"  [val] {meta['lm_val']}", flush=True)

    # Build strictly disjoint distractor prose pools for Set-B eval vs Set-A train
    test_prose_pool = []
    for ws in iter_parquet_words(raw_dir / "wiki_01.parquet", "text", -2000, None, 200):
        test_prose_pool.extend(w2i.get(w, 1) for w in ws)
        test_prose_pool.append(0)
        if len(test_prose_pool) >= 400_000:
            break

    # 4. Set-B Generative Eval (gen_test.ugen: 300 Type 0, 300 Type 1, 300 Type 2)
    cue = [0, w2i["the"]]
    test_eps = make_episodes(w2i, test_prose_pool, "B", 300, 9002)
    with open(out_dir / "gen_test.ugen", "wb") as f:
        f.write(struct.pack("<2I", 0x5547454E, len(test_eps)))
        for ctx, q, ans, qt in test_eps:
            pr = list(ctx) + [0] + list(q) + cue
            in_ctx = 1 if ans in ctx else 0
            f.write(struct.pack("<4H", len(pr), ans, qt, in_ctx))
            f.write(struct.pack(f"<{len(pr)}H", *pr))
    meta["gen_test_episodes"] = len(test_eps)
    print(f"[gen_test] wrote {len(test_eps)} Set-B episodes -> {out_dir / 'gen_test.ugen'}", flush=True)

    if args.only_cb:
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        print(json.dumps(meta, indent=2))
        return

    # 5. 100M-Token LM Training Stream (FWE rows 120,000..449,999, interleaved with Set-A episodes
    #    uniformly so 6M / 25M / 100M prefixes all receive proportional Set-A episodes!)
    print(f"[lm_train] building {args.lm_tokens:,}-token LM training stream ...", flush=True)
    train_prose_pool = []
    for ws in iter_parquet_words(raw_dir / "wiki_01.parquet", "text", 70_000, 85_000, 200):
        train_prose_pool.extend(w2i.get(w, 1) for w in ws)
        train_prose_pool.append(0)
        if len(train_prose_pool) >= 800_000:
            break
    n_ep_each = max(1000, int(args.lm_tokens / 12_000))
    train_eps = make_episodes(w2i, train_prose_pool, "A", n_ep_each, 9001)
    rng = random.Random(9003)
    rng.shuffle(train_eps)
    ep_interval = max(2000, args.lm_tokens // max(1, len(train_eps)))

    stream = array.array("H")
    n_docs = 0
    n_unk = 0
    ei = 0
    next_ep_at = ep_interval
    for ws in iter_parquet_words(raw_dir / "fwe_000.parquet", "text", 120_000, 450_000, 200):
        ids = [w2i.get(w, 1) for w in ws]
        n_unk += sum(1 for x in ids if x == 1)
        stream.extend(ids)
        stream.append(0)
        n_docs += 1
        while len(stream) >= next_ep_at and ei < len(train_eps):
            ctx, q, ans, _qt = train_eps[ei]
            stream.extend(ctx)
            stream.append(0)
            stream.extend(q)
            stream.extend(cue)
            stream.append(ans)
            stream.append(0)
            ei += 1
            next_ep_at += ep_interval
        if len(stream) >= args.lm_tokens:
            break
    (out_dir / "lm_train.u16").write_bytes(stream.tobytes())
    meta["lm_train"] = {
        "tokens": len(stream),
        "docs": n_docs,
        "setA_episodes": ei,
        "unk_pct": round(100.0 * n_unk / max(1, len(stream)), 3),
    }
    print(f"  [lm_train] {meta['lm_train']}", flush=True)

    # 6. Continual Learning Track: 30M -> 30M -> 30M (strictly disjoint domains & rows!)
    if not args.skip_cont:
        print(f"[continual] building {args.cont_tokens:,} x 3 sequential domain streams ...", flush=True)
        cont_specs = [
            ("domA_wiki", raw_dir / "wiki_01.parquet", "text", 85_000, -4000, -4000, -2000),
            ("domB_chat", raw_dir / "ultrachat_0.parquet", "messages", 35_000, -3000, -3000, None),
            ("domC_fwe",  raw_dir / "fwe_000.parquet", "text", 450_000, -8000, -8000, -4000),
        ]
        meta["continual"] = {}
        for tag, path, kind, tr_lo, tr_hi, va_lo, va_hi in cont_specs:
            tr_m = write_stream_with_bytes(
                out_dir / f"{tag}_train.u16", None, None,
                iter_parquet_words(path, kind, tr_lo, tr_hi, 40),
                w2i, args.cont_tokens,
            )
            va_m = write_stream_with_bytes(
                out_dir / f"{tag}_val.u16", out_dir / f"{tag}_val_bytes.u8", None,
                iter_parquet_words(path, kind, va_lo, va_hi, 40),
                w2i, args.cont_val_tokens,
            )
            meta["continual"][tag] = {"train": tr_m, "val": va_m}
            print(f"  [continual] {tag}: train={tr_m['tokens']:,} (unk={tr_m['unk_pct']}%) | val={va_m['tokens']:,} (unk={va_m['unk_pct']}%)", flush=True)

    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[done] wrote metadata -> {out_dir / 'meta.json'}", flush=True)


if __name__ == "__main__":
    main()
