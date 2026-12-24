#!/usr/bin/env python3
"""Prepare Wall 2 (Distributional Concept Bitboards) word-level V=8192 corpus,
frequency-matched synonym / paraphrase / polysemy eval sets, zero-shot transfer sets,
and 3 disjoint continual-learning domains (Nature/Animals -> People/Society -> Science/Tech)."""

from __future__ import annotations

import array
import json
import random
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

REPO = Path("/home/antigravity/Setarip2014/Tsetlin-LM")
TS_TRAIN = REPO / "alien-chat/data/raw/tinystories_v2_55m.txt"
TS_VAL   = REPO / "alien-chat/data/raw/tinystories_val_3m.txt"
COSMO    = REPO / "alien-chat/data/raw/cosmopedia_0.parquet"
OUT_DIR  = REPO / "concept-tm/data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VOCAB_SIZE = 8192
WORD_RE = re.compile(r"[a-z]+")


def iter_tinystories_docs(path: Path, max_words: int):
    words_total = 0
    buf: list[str] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "<|endoftext|>" in line:
                parts = line.split("<|endoftext|>")
                for idx, p in enumerate(parts):
                    w = WORD_RE.findall(p.lower())
                    if w:
                        buf.extend(w)
                    if idx < len(parts) - 1 and buf:
                        yield buf
                        words_total += len(buf)
                        buf = []
                        if words_total >= max_words:
                            return
            else:
                w = WORD_RE.findall(line.lower())
                if w:
                    buf.extend(w)
                elif len(buf) >= 30:
                    yield buf
                    words_total += len(buf)
                    buf = []
                    if words_total >= max_words:
                        return
    if buf and words_total < max_words:
        yield buf


def iter_cosmo_docs(path: Path, start_row: int, end_row: int, max_words: int):
    pf = pq.ParquetFile(path)
    seen = 0
    words_total = 0
    for batch in pf.iter_batches(batch_size=512, columns=["text"]):
        texts = batch.column(0).to_pylist()
        for txt in texts:
            if seen < start_row:
                seen += 1
                continue
            if seen >= end_row:
                return
            seen += 1
            if not txt:
                continue
            w = WORD_RE.findall(txt.lower())
            if len(w) >= 20:
                yield w
                words_total += len(w)
                if words_total >= max_words:
                    return


def encode_docs(docs: list[list[str]], w2i: dict[str, int], max_toks: int = 0) -> array.array:
    out = array.array("H")
    for d in docs:
        for w in d:
            out.append(w2i.get(w, 1))
        out.append(0)  # <eos>
        if max_toks > 0 and len(out) >= max_toks:
            return out[:max_toks]
    return out


def main() -> None:
    rng = random.Random(42)
    print("Loading TinyStories + Cosmopedia raw documents...", flush=True)
    ts_tr_docs = list(iter_tinystories_docs(TS_TRAIN, 5_000_000))
    ts_va_docs = list(iter_tinystories_docs(TS_VAL,     150_000))
    co_tr_docs = list(iter_cosmo_docs(COSMO, 0, 44_000, 5_000_000))
    co_va_docs = list(iter_cosmo_docs(COSMO, 44_000, 50_000, 150_000))
    print(f"Docs loaded: ts_tr={len(ts_tr_docs)} co_tr={len(co_tr_docs)} ts_va={len(ts_va_docs)} co_va={len(co_va_docs)}", flush=True)

    # Interleave train docs deterministically so both registers appear evenly
    train_docs: list[list[str]] = []
    i_t = i_c = 0
    while i_t < len(ts_tr_docs) or i_c < len(co_tr_docs):
        for _ in range(3):
            if i_t < len(ts_tr_docs):
                train_docs.append(ts_tr_docs[i_t]); i_t += 1
        if i_c < len(co_tr_docs):
            train_docs.append(co_tr_docs[i_c]); i_c += 1

    val_docs = ts_va_docs + co_va_docs

    # Build V = 8192 vocabulary from train_docs ONLY (zero val leakage!)
    cnt = Counter()
    for d in train_docs:
        cnt.update(d)

    vocab = ["<eos>", "<unk>"] + [w for w, _ in cnt.most_common(VOCAB_SIZE - 2)]
    w2i = {w: i for i, w in enumerate(vocab)}
    counts = array.array("I", [0] * VOCAB_SIZE)
    counts[0] = len(train_docs)
    unk_c = 0
    for w, c in cnt.items():
        idx = w2i.get(w, 1)
        if idx == 1:
            unk_c += c
        else:
            counts[idx] = c
    counts[1] = unk_c

    (OUT_DIR / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    with (OUT_DIR / "word_counts.u32").open("wb") as f:
        counts.tofile(f)

    tr_arr = encode_docs(train_docs, w2i, 10_000_000)
    va_arr = encode_docs(val_docs, w2i, 200_000)
    with (OUT_DIR / "train_words.u16").open("wb") as f:
        tr_arr.tofile(f)
    with (OUT_DIR / "val_words.u16").open("wb") as f:
        va_arr.tofile(f)
    print(f"Encoded train={len(tr_arr):,} val={len(va_arr):,} unk_rate={100.0*unk_c/sum(cnt.values()):.2f}%", flush=True)

    # ---------- 1. Curated Synonym Pairs + Frequency-Matched Negatives ----------
    raw_syns = [
        # Animals & Nature
        ("dog", "puppy", "A"), ("cat", "kitten", "A"), ("bird", "eagle", "A"),
        ("fish", "whale", "A"), ("horse", "pony", "A"), ("bear", "wolf", "A"),
        ("forest", "woods", "A"), ("ocean", "sea", "A"), ("river", "stream", "A"),
        ("lake", "pond", "A"), ("tree", "plant", "A"), ("flower", "rose", "A"),
        ("mountain", "hill", "A"), ("rock", "stone", "A"), ("rain", "storm", "A"),
        ("wind", "breeze", "A"), ("sun", "sunshine", "A"), ("animal", "creature", "A"),
        ("duck", "frog", "A"), ("rabbit", "squirrel", "A"),
        # People, Royalty, Family & Places
        ("mom", "mother", "B"), ("dad", "father", "B"), ("king", "queen", "B"),
        ("prince", "princess", "B"), ("boy", "girl", "B"), ("kid", "child", "B"),
        ("man", "woman", "B"), ("friend", "buddy", "B"), ("teacher", "student", "B"),
        ("house", "home", "B"), ("city", "town", "B"), ("village", "community", "B"),
        ("country", "nation", "B"), ("school", "classroom", "B"), ("room", "bedroom", "B"),
        ("castle", "palace", "B"), ("garden", "yard", "B"), ("road", "street", "B"),
        ("family", "parents", "B"), ("people", "individuals", "B"),
        # Emotions, Qualities & Everyday Verbs
        ("happy", "glad", "B"), ("happy", "joyful", "B"), ("sad", "upset", "B"),
        ("angry", "mad", "B"), ("scared", "afraid", "B"), ("big", "huge", "B"),
        ("big", "large", "B"), ("small", "tiny", "B"), ("small", "little", "B"),
        ("fast", "quick", "C"), ("fast", "rapid", "C"), ("smart", "clever", "B"),
        ("nice", "kind", "B"), ("good", "great", "B"), ("bad", "terrible", "B"),
        ("cold", "chilly", "A"), ("warm", "hot", "A"), ("begin", "start", "C"),
        ("end", "finish", "C"), ("laugh", "giggle", "B"), ("cry", "weep", "B"),
        ("ran", "walked", "A"), ("jumped", "leaped", "A"), ("said", "replied", "B"),
        ("looked", "watched", "B"), ("found", "discovered", "C"),
        # Science, Tech, Vehicles & Engineering
        ("car", "truck", "C"), ("car", "vehicle", "C"), ("boat", "ship", "C"),
        ("train", "bus", "C"), ("plane", "airplane", "C"), ("computer", "software", "C"),
        ("code", "program", "C"), ("data", "information", "C"), ("test", "experiment", "C"),
        ("error", "mistake", "C"), ("problem", "issue", "C"), ("solution", "answer", "C"),
        ("build", "create", "C"), ("make", "produce", "C"), ("study", "research", "C"),
        ("science", "physics", "C"), ("doctor", "nurse", "C"), ("medicine", "treatment", "C"),
        ("power", "energy", "C"), ("machine", "device", "C"), ("system", "network", "C"),
        ("money", "cash", "B"), ("work", "job", "B"), ("help", "assist", "C"),
    ]
    valid_syns = []
    seen_pairs = set()
    for a, b, dom in raw_syns:
        if a in w2i and b in w2i and counts[w2i[a]] >= 40 and counts[w2i[b]] >= 40:
            key = tuple(sorted((a, b)))
            if key not in seen_pairs:
                seen_pairs.add(key)
                valid_syns.append((w2i[a], w2i[b], a, b, dom))

    # Build frequency-matched random negatives (4 per synonym, same rank band ±300!)
    syn_lines = []
    dom_syn_lines = {"A": [], "B": [], "C": []}
    for ia, ib, a, b, dom in valid_syns:
        line = f"1 {ia} {ib} {a} {b} {dom}"
        syn_lines.append(line)
        dom_syn_lines[dom].append(line)
        for _ in range(4):
            lo = max(20, ib - 300)
            hi = min(VOCAB_SIZE - 1, ib + 300)
            ic = rng.randint(lo, hi)
            while ic == ia or ic == ib or tuple(sorted((vocab[ia], vocab[ic]))) in seen_pairs:
                ic = rng.randint(lo, hi)
            nline = f"0 {ia} {ic} {a} {vocab[ic]} {dom}"
            syn_lines.append(nline)
            dom_syn_lines[dom].append(nline)

    (OUT_DIR / "syn_pairs.txt").write_text("\n".join(syn_lines) + "\n", encoding="utf-8")
    for d in ("A", "B", "C"):
        (OUT_DIR / f"syn_{d}.txt").write_text("\n".join(dom_syn_lines[d]) + "\n", encoding="utf-8")
    print(f"Verified synonyms: total={len(valid_syns)} (A={sum(1 for x in valid_syns if x[4]=='A')}, "
          f"B={sum(1 for x in valid_syns if x[4]=='B')}, C={sum(1 for x in valid_syns if x[4]=='C')})", flush=True)

    # ---------- 2. Zero-Word-Overlap Paraphrase Sentence Pairs ----------
    raw_paras = [
        ("little puppy felt glad",              "small dog was happy"),
        ("tiny kitten drank warm milk",         "little cat sipped hot water"),
        ("huge bear walked through woods",      "large wolf moved across forest"),
        ("bright sun shone over ocean",         "warm sunshine glowed above sea"),
        ("mother cooked nice dinner home",      "mom made good food house"),
        ("father built wooden boat river",      "dad created small ship stream"),
        ("king lived inside big castle",        "queen stayed within large palace"),
        ("smart kid solved hard problem",       "clever child found difficult answer"),
        ("scared boy began crying loudly",      "afraid girl started weeping softly"),
        ("quick car drove down street",         "fast vehicle moved along road"),
        ("new computer software analyzed data", "modern machine program studied information"),
        ("scientist ran careful experiment",    "researcher did detailed test"),
        ("doctor gave medicine sick patient",   "nurse provided treatment ill person"),
        ("happy friend laughed together park",  "joyful buddy giggled outside garden"),
        ("angry man shouted terrible words",    "mad woman yelled bad things"),
        ("cold rain fell near mountain",        "chilly storm came by hill"),
        ("giant whale swam deep sea",           "huge fish moved dark ocean"),
        ("young student studied math school",   "little child learned science classroom"),
        ("strong energy powered big machine",   "great power ran large device"),
        ("team fixed software error quickly",   "group solved program mistake rapidly"),
        ("rabbit jumped across green yard",     "squirrel leaped over grass garden"),
        ("nation built clean city roads",       "country created safe town streets"),
        ("teacher helped children finish work", "professor assisted students end job"),
        ("horse ran quickly toward village",    "pony moved fast near community"),
    ]
    para_lines = []
    valid_paras = []
    for s1, s2 in raw_paras:
        t1 = [w2i[w] for w in s1.split() if w in w2i]
        t2 = [w2i[w] for w in s2.split() if w in w2i]
        if len(t1) >= 3 and len(t2) >= 3 and len(set(t1) & set(t2)) == 0:
            valid_paras.append((t1, t2, s1, s2))
    for idx, (t1, t2, s1, s2) in enumerate(valid_paras):
        para_lines.append(f"1 {','.join(map(str, t1))} {','.join(map(str, t2))}")
        # 2 mismatched negative pairs
        for off in (7, 13):
            _, nt2, _, _ = valid_paras[(idx + off) % len(valid_paras)]
            para_lines.append(f"0 {','.join(map(str, t1))} {','.join(map(str, nt2))}")
    (OUT_DIR / "paraphrase_pairs.txt").write_text("\n".join(para_lines) + "\n", encoding="utf-8")
    print(f"Verified zero-overlap paraphrase pairs: {len(valid_paras)}", flush=True)

    # ---------- 3. Polysemy Context Disambiguation Pairs ----------
    raw_poly = [
        ("bank",   "sat down beside the river bank",           "saved her money at the bank"),
        ("star",   "saw a bright star in the night sky",       "met a famous movie star on stage"),
        ("park",   "played with her dog in the green park",    "tried to park the car near home"),
        ("watch",  "loved to watch the funny movie show",      "looked at his gold watch for time"),
        ("light",  "turned on the bright light in the room",   "carried a very light bag up the hill"),
        ("plant",  "watered the green plant in the garden",    "worked at the power plant in town"),
        ("train",  "rode the fast train to the big city",      "wanted to train her puppy every day"),
        ("play",   "went outside to play with her friends",    "watched a wonderful play on the stage"),
        ("rock",   "found a smooth rock near the stream",      "listened to loud rock music at home"),
        ("spring", "flowers bloom during the warm spring",     "drank cold water from the mountain spring"),
        ("run",    "loved to run fast across the field",       "learned to run the new software program"),
        ("cold",   "shivered outside in the cold winter wind", "stayed in bed with a bad cold today"),
    ]
    poly_lines = []
    for target, ctx1, ctx2 in raw_poly:
        if target not in w2i:
            continue
        tid = w2i[target]
        c1 = [w2i.get(w, 1) for w in ctx1.split()]
        c2 = [w2i.get(w, 1) for w in ctx2.split()]
        if tid in c1 and tid in c2:
            p1 = c1.index(tid)
            p2 = c2.index(tid)
            poly_lines.append(f"{tid} {target} {p1} {','.join(map(str, c1))} {p2} {','.join(map(str, c2))}")
    (OUT_DIR / "polysemy_pairs.txt").write_text("\n".join(poly_lines) + "\n", encoding="utf-8")
    print(f"Verified polysemy pairs: {len(poly_lines)}", flush=True)

    # ---------- 4. Zero-Shot Synonym Transfer Categories (Disjoint Set A Train / Set B Test) ----------
    raw_cats = [
        ("animal",  ["dog", "cat", "bird", "fish", "horse", "bear", "duck", "rabbit"],
                    ["puppy", "kitten", "eagle", "whale", "pony", "wolf", "frog", "squirrel"]),
        ("family",  ["mom", "dad", "boy", "girl", "man", "woman", "king", "prince"],
                    ["mother", "father", "child", "kid", "person", "lady", "queen", "princess"]),
        ("place",   ["house", "city", "school", "room", "garden", "road", "castle", "village"],
                    ["home", "town", "classroom", "bedroom", "yard", "street", "palace", "community"]),
        ("vehicle", ["car", "truck", "boat", "train"],
                    ["vehicle", "bus", "ship", "plane"]),
        ("nature",  ["forest", "ocean", "river", "lake", "tree", "mountain", "rock", "rain"],
                    ["woods", "sea", "stream", "pond", "plant", "hill", "stone", "storm"]),
        ("emo_pos", ["happy", "nice", "good", "smart", "kind", "fun"],
                    ["glad", "joyful", "great", "clever", "sweet", "excited"]),
        ("emo_neg", ["sad", "angry", "scared", "bad", "lonely", "tired"],
                    ["upset", "mad", "afraid", "terrible", "worried", "hurt"]),
        ("tech",    ["computer", "data", "science", "code", "system", "power", "machine", "test"],
                    ["software", "information", "physics", "program", "network", "energy", "device", "experiment"]),
    ]
    cat_lines = []
    cat_meta = {}
    for cid, (cname, set_a, set_b) in enumerate(raw_cats):
        ia = [w2i[w] for w in set_a if w in w2i and counts[w2i[w]] >= 40]
        ib = [w2i[w] for w in set_b if w in w2i and counts[w2i[w]] >= 40]
        assert set(ia).isdisjoint(set(ib)), f"Overlap in {cname}"
        cat_meta[cname] = {"id": cid, "train_A": [vocab[i] for i in ia], "test_B": [vocab[i] for i in ib]}
        cat_lines.append(f"{cid} {cname} {','.join(map(str, ia))} {','.join(map(str, ib))}")
    (OUT_DIR / "transfer_cats.txt").write_text("\n".join(cat_lines) + "\n", encoding="utf-8")
    print(f"Verified 8-class zero-shot transfer sets: A={sum(len(v['train_A']) for v in cat_meta.values())} words, "
          f"B={sum(len(v['test_B']) for v in cat_meta.values())} disjoint unseen synonyms", flush=True)

    # ---------- 5. 3 Disjoint Continual Learning Domains (Nature/Animals -> People/Society -> Science/Tech) ----------
    kw_a = {"dog", "puppy", "cat", "kitten", "bird", "eagle", "fish", "whale", "horse", "pony", "bear", "wolf",
            "forest", "woods", "ocean", "sea", "river", "stream", "lake", "pond", "tree", "flower", "mountain",
            "animal", "animals", "wildlife", "nature", "rabbit", "duck", "frog", "squirrel", "rain", "storm"}
    kw_b = {"king", "queen", "prince", "princess", "castle", "palace", "mom", "mother", "dad", "father",
            "family", "school", "teacher", "student", "city", "town", "village", "country", "nation",
            "history", "government", "society", "people", "community", "friend", "friends", "birthday"}
    kw_c = {"computer", "software", "code", "program", "data", "algorithm", "science", "physics", "chemistry",
            "technology", "network", "system", "machine", "device", "energy", "power", "experiment", "research",
            "car", "vehicle", "truck", "ship", "boat", "airplane", "doctor", "medicine", "patient", "treatment",
            "engineering", "electric", "digital", "model", "math"}

    all_docs = train_docs + val_docs
    dom_buckets: dict[str, list[list[str]]] = {"A": [], "B": [], "C": []}
    for d in all_docs:
        s = set(d)
        sa = len(s & kw_a)
        sb = len(s & kw_b)
        sc = len(s & kw_c)
        mx = max(sa, sb, sc)
        if mx < 2:
            continue
        # Require clean topical dominance so domains are genuinely distinct
        if sa == mx and sa > sb and sa > sc:
            dom_buckets["A"].append(d)
        elif sb == mx and sb > sa and sb > sc:
            dom_buckets["B"].append(d)
        elif sc == mx and sc > sa and sc > sb:
            dom_buckets["C"].append(d)

    dom_meta = {}
    for dname in ("A", "B", "C"):
        docs = dom_buckets[dname]
        rng.shuffle(docs)
        n_val_docs = max(120, len(docs) // 12)
        va_d = docs[:n_val_docs]
        tr_d = docs[n_val_docs:]
        tr_u = encode_docs(tr_d, w2i, 1_200_000)
        va_u = encode_docs(va_d, w2i, 80_000)
        with (OUT_DIR / f"dom_{dname}_train.u16").open("wb") as f:
            tr_u.tofile(f)
        with (OUT_DIR / f"dom_{dname}_val.u16").open("wb") as f:
            va_u.tofile(f)
        dom_meta[dname] = {"docs": len(docs), "train_words": len(tr_u), "val_words": len(va_u)}
        print(f"Domain {dname}: docs={len(docs):,} train={len(tr_u):,} val={len(va_u):,}", flush=True)

    meta = {
        "vocab_size": VOCAB_SIZE,
        "train_words": len(tr_arr),
        "val_words": len(va_arr),
        "n_syn_pairs": len(valid_syns),
        "n_para_pairs": len(valid_paras),
        "n_poly_pairs": len(poly_lines),
        "transfer_cats": cat_meta,
        "domains": dom_meta,
    }
    (OUT_DIR / "wall2_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("Saved Wall 2 data ->", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
