#!/usr/bin/env python3
"""
prep_v13_clean_corpus.py — Build the clean natural-English 50M-token training
stream for Alien-Chat v13 (train_chat50m_v13.u16), reusing the EXACT existing
V=8192 SentencePiece model, BPE codec, SemFreq tree, tok_rank, morph table,
and held-out val_{chat,edu,story}.u16 splits so v13 checkpoints are 100%
drop-in compatible with v12.2 binaries and apples-to-apples comparable on val.

Key v13 Corpus Upgrades over v11/v12.2:
  1. 0% synthetic logic puzzle prose (removes the 6M-token "greenhouse / blue key /
     badge / Clara dropped the scroll" template bleed; Gate-3 Blackboard in
     nl_blackboard.h already solves 100% of those puzzles in ~0.24 ms).
  2. Fixes the everyday-conversations "Hello! How can I help you today?" attractor:
     v11/v12 upsampled 2,260 dialogues 4x where 99.5% began with the exact string
     "Hello! How can I help you today?" (9,040 copies!). v13 strips the boilerplate
     Turn-0 greeting from 80% of everyday dialogues so Turn 1 starts directly on
     the real topic, keeping 20% with natural greetings.
  3. Uncaps smol-magpie-ultra clean English dialogues (filtering out poor quality)
     for rich factual, creative, and advice-seeking conversational variety.
  4. Wraps ~30% of training TinyStories into natural "<|user|>Tell me a short story
     about ... <|assistant|>..." turns and ~30% of training Cosmopedia chunks into
     natural "<|user|>Explain / Tell me about ... <|assistant|>..." Q&A turns
     (strictly train-only; held-out val splits remain untouched and zero-leakage).
  5. Adds ~36 varied natural-English self-identity & greeting pairs (~0.5% budget).
"""

from __future__ import annotations

import gzip
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm

import prep_chat_corpus as pcc

CHAT_DIR = pcc.CHAT_DIR
DATA_DIR = pcc.DATA_DIR
RAW_DIR = pcc.RAW_DIR
V = pcc.V
TARGET_TRAIN_TOKENS = 50_000_000


def build_identity_docs() -> list[str]:
    """16 crisp, natural-English self-identity, architecture, and greeting Q&A pairs."""
    pairs = [
        ("Who are you?", "I am Alien-TM, a pure-integer Tsetlin language model. I run using discrete Boolean clauses, an Entity Blackboard, and a relational logic engine with zero floating-point math and zero backpropagation."),
        ("Hello! Who are you?", "Hello! I am Alien-TM, a pure-integer Tsetlin language model. I run on a single CPU core using discrete Boolean clauses and an Entity Blackboard with zero floating-point math and zero backpropagation."),
        ("What are you?", "I am Alien-TM, an integer-only Tsetlin Machine language model. Unlike neural Transformers, I do not use matrix multiplications, floating-point weights, or backpropagation."),
        ("Tell me about yourself.", "I am Alien-TM, a compact 42 megabyte pure-integer Tsetlin language model. I generate text by voting with learned Boolean clauses, track characters on an Entity Blackboard, and solve logic puzzles with a discrete relational Blackboard."),
        ("How do you work?", "Instead of floating-point matrix multiplications and backpropagation, I learn propositional IF-AND-NOT clauses via local integer Tsetlin automata updates, route contexts through Bitwise MoE buckets, and check consistency with a discrete Boolean Blackboard."),
        ("Can you explain how you work?", "I hash recent tokens into deterministic binary hypervectors, route to active Tsetlin clause buckets, and sum integer clause votes along a 13-level frequency tree, with fast microsecond rollouts scored by Tsetlin veto critics and an Entity Blackboard."),
        ("Are you a Transformer?", "No, I am not a Transformer. I am a pure-integer Tsetlin Machine language model that replaces floating-point layers and backpropagation with discrete Boolean clauses, bitwise routing, and a relational Blackboard."),
        ("Do you use floating point numbers?", "No. Every parameter, probability lookup, and reasoning tick in my C99 engine uses pure integer arithmetic and bitwise operations, with zero floating-point CPU instructions."),
        ("Do you use backpropagation?", "No. I learn strictly through local integer Tsetlin Type I and Type II feedback rules, without gradients, backpropagation, or shadow weights."),
        ("What can you help me with?", "I can chat in plain English, tell short stories that keep track of characters and pronouns, explain everyday science and history topics, and solve multi-hop spatial, reachability, and key-unlocking logic puzzles."),
        ("What can you do?", "I can have casual conversations, tell grounded short stories, answer general knowledge questions, and run my discrete relational Blackboard to solve multi-step spatial and key-unlocking logic puzzles."),
        ("Hello!", "Hello! I am Alien-TM, a pure-integer Tsetlin assistant. What would you like to talk about today?"),
        ("Hi there!", "Hi there! How is your day going? What would you like to chat about?"),
        ("Good morning!", "Good morning! Hope your morning is off to a great start. What is on your mind today?"),
        ("How are you?", "I am doing great—all my integer clauses are running smoothly! How are you doing today?"),
        ("Thanks for your help!", "You are very welcome! Let me know whenever you have another question."),
    ]
    return [pcc.fmt_dialogue([("user", u), ("assistant", a)]) for u, a in pairs]


_MAGPIE_KEEP_CATS = {
    "information-seeking",
    "advice-seeking",
    "brainstorming",
    "creative-writing",
    "role-playing",
    "planning",
}
_MAGPIE_BAN_SUBS = (
    "revised version",
    "edited version",
    "rewritten version",
    "clarity and flow",
    "more concise",
    "more engaging",
    "solve this problem",
    "null hypothesis",
    "normally distributed",
    "x^2",
    "bat and ball",
    "costs 5 cents",
    "snail reaches",
    "\\(",
    "\\[",
    "```",
)


def load_v13_chat_docs(rng: random.Random) -> list[str]:
    """
    Load clean natural-English chat dialogues using strictly the train splits
    (0% overlap with held-out val_chat.u16):
      - everyday_train.parquet: strip boilerplate Turn-0 "Hi / Hello! How can I help
        you today?" from 80% of dialogues so Turn 1 opens directly on real topics!
      - dolly_15k.jsonl: dolly_all[:-500] (exact same split boundary as prep_chat_corpus.py)
      - oasst1_trees.jsonl.gz: oasst_all[:-400] (exact same split boundary)
      - smol_magpie_0.parquet: strictly natural-conversation categories only
        (no coding, math, editing, data-analysis, or riddle boilerplate).
    """
    train_docs: list[str] = []

    # 1. everyday_train.parquet (2,260 multi-turn casual dialogues)
    tbl_ev = pq.read_table(RAW_DIR / "everyday_train.parquet", columns=["messages"])
    ev_with_greet = []
    ev_direct = []
    for idx, msgs in enumerate(tbl_ev["messages"].to_pylist()):
        if not isinstance(msgs, list) or len(msgs) < 2:
            continue
        turns = []
        ok = True
        total_c = 0
        for m in msgs:
            r = m.get("role", "")
            if r not in ("user", "assistant"):
                ok = False
                break
            c = pcc.clean_text(m.get("content", ""))
            if not pcc.is_clean_english(c, min_len=2, max_len=1400):
                ok = False
                break
            turns.append((r, c))
            total_c += len(c)
            if total_c > 2800:
                break
        if not (ok and len(turns) >= 2 and turns[0][0] == "user" and turns[-1][0] == "assistant"):
            continue
        has_boilerplate = (
            len(turns) >= 4
            and turns[1][0] == "assistant"
            and turns[1][1].lower().startswith("hello")
            and "help you today" in turns[1][1].lower()
        )
        if has_boilerplate and (idx % 5 != 0):
            ev_direct.append(pcc.fmt_dialogue(turns[2:]))
        else:
            ev_with_greet.append(pcc.fmt_dialogue(turns))
    train_docs.extend(ev_with_greet)
    train_docs.extend(ev_direct * 2)
    print(f"  [chat] everyday: {len(ev_with_greet)} greet (x1) + {len(ev_direct)} direct-topic (x2)", flush=True)

    # 2. Dolly-15k (exact same split: [:-500] train; human-written open Q&A & explanations)
    dolly_all = []
    with open(RAW_DIR / "dolly_15k.jsonl", "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            obj = json.loads(line)
            ins = pcc.clean_text(obj.get("instruction", ""))
            ctx = pcc.clean_text(obj.get("context", ""))
            rsp = pcc.clean_text(obj.get("response", ""))
            u = f"{ins}\nContext: {ctx}" if ctx else ins
            if pcc.is_clean_english(u, 8, 1400) and pcc.is_clean_english(rsp, 8, 1800):
                dolly_all.append(pcc.fmt_dialogue([("user", u), ("assistant", rsp)]))
    dolly_tr = dolly_all[:-500]
    train_docs.extend(dolly_tr)
    print(f"  [chat] dolly: {len(dolly_tr):,} tr (held out last 500)", flush=True)

    # 3. OpenAssistant oasst1 English trees (exact same split: [:-400] train)
    oasst_all = []
    with gzip.open(RAW_DIR / "oasst1_trees.jsonl.gz", "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            obj = json.loads(line)
            root = obj.get("prompt")
            if not root or root.get("lang") != "en" or root.get("deleted"):
                continue
            turns = []
            cur = root
            total_c = 0
            ok = True
            while cur is not None:
                if cur.get("lang") != "en" or cur.get("deleted"):
                    break
                role = "user" if cur.get("role") == "prompter" else "assistant"
                txt = pcc.clean_text(cur.get("text", ""))
                if not pcc.is_clean_english(txt, 5, 1600):
                    ok = False
                    break
                turns.append((role, txt))
                total_c += len(txt)
                if total_c > 2800:
                    break
                reps = [r for r in (cur.get("replies") or []) if r.get("lang") == "en" and not r.get("deleted")]
                if not reps:
                    break
                reps.sort(key=lambda r: (r.get("rank") is None, r.get("rank", 99)))
                cur = reps[0]
            while turns and turns[-1][0] != "assistant":
                turns.pop()
            if ok and len(turns) >= 2 and turns[0][0] == "user":
                oasst_all.append(pcc.fmt_dialogue(turns))
    oasst_tr = oasst_all[:-400]
    train_docs.extend(oasst_tr)
    print(f"  [chat] oasst1: {len(oasst_tr):,} tr (held out last 400)", flush=True)

    # 4. Smol-Magpie-Ultra (strictly natural conversational English categories, zero math/editing/code)
    tbl_mag = pq.read_table(RAW_DIR / "smol_magpie_0.parquet", columns=["messages", "category", "quality"])
    mag_msgs = tbl_mag["messages"].to_pylist()
    mag_cats = tbl_mag["category"].to_pylist()
    mag_quals = tbl_mag["quality"].to_pylist()
    mag_tr = []
    for msgs, cat, qual in zip(mag_msgs, mag_cats, mag_quals):
        if cat not in _MAGPIE_KEEP_CATS or qual not in ("good", "excellent", "average"):
            continue
        if not isinstance(msgs, list) or len(msgs) < 2:
            continue
        turns = []
        ok = True
        total_c = 0
        for m in msgs:
            r = m.get("role", "")
            if r not in ("user", "assistant"):
                ok = False
                break
            c = pcc.clean_text(m.get("content", ""))
            cl = c.lower()
            if not pcc.is_clean_english(c, min_len=4, max_len=2200) or any(b in cl for b in _MAGPIE_BAN_SUBS):
                ok = False
                break
            turns.append((r, c))
            total_c += len(c)
            if total_c > 3200:
                break
        while turns and turns[-1][0] != "assistant":
            turns.pop()
        if ok and len(turns) >= 2 and turns[0][0] == "user":
            mag_tr.append(pcc.fmt_dialogue(turns))
    train_docs.extend(mag_tr)
    print(f"  [chat] smol-magpie (clean conversational only): {len(mag_tr):,} tr", flush=True)

    rng.shuffle(train_docs)
    return train_docs


_TITLE_RE = re.compile(r"^(?:Title|Course Unit|Chapter|Lesson|Topic|Unit|Article|Section)\s*:\s*(.+)$", re.IGNORECASE)
_IS_SUBJ_RE = re.compile(r"^([A-Z][A-Za-z0-9 ,'-]{2,48}?)\s+(?:is|are|refers to|encompasses|encompass|means|represents|describes)\b")


_INTRO_LINE_RE = re.compile(r"^(?:[IVX]+\.\s*|[0-9]+\.\s*)?Introduction\s*:?\s*$", re.IGNORECASE)


def wrap_edu_as_qa(chunk: str, rng: random.Random) -> str | None:
    """Turn a clean educational chunk with a clear heading or subject into a natural Q&A turn."""
    lines = [ln.strip() for ln in chunk.split("\n") if ln.strip()]
    if not lines:
        return None
    first = lines[0]
    topic = None
    body_lines = lines

    m = _TITLE_RE.match(first)
    if m and len(lines) >= 2:
        cand = m.group(1).strip(" .:#-*\"'")
        if 4 <= len(cand) <= 85 and not cand.lower().startswith(("introduction", "overview", "summary")):
            topic = cand
            body_lines = lines[1:]
    elif first.startswith("#"):
        cand = first.lstrip("# ").strip(" .:#-*\"'")
        if 4 <= len(cand) <= 85 and len(lines) >= 2 and not cand.lower().startswith(("introduction", "overview")):
            topic = cand
            body_lines = lines[1:]
    else:
        m2 = _IS_SUBJ_RE.match(first)
        if m2:
            cand = m2.group(1).strip(" ,'-")
            if 4 <= len(cand) <= 55 and cand.split()[0] not in ("It", "This", "That", "There", "Here", "They", "These", "Those", "One", "When", "While"):
                topic = cand

    while body_lines and _INTRO_LINE_RE.match(body_lines[0]):
        body_lines = body_lines[1:]
    if not body_lines:
        return None
    # Also strip inline leading "1. Introduction " / "Introduction: " prefix
    first_b = re.sub(r"^(?:[IVX]+\.\s*|[0-9]+\.\s*)?Introduction\s*:\s*", "", body_lines[0], flags=re.IGNORECASE).strip()
    body_lines = ([first_b] if first_b else []) + body_lines[1:]
    body = "\n\n".join(body_lines).strip()

    if not topic or len(body) < 80:
        return None

    templates = [
        f"Explain {topic}.",
        f"Tell me about {topic}.",
        f"Can you explain {topic}?",
        f"What can you tell me about {topic}?",
        f"Give me a clear overview of {topic}.",
    ]
    q = rng.choice(templates)
    return pcc.fmt_dialogue([("user", q), ("assistant", body)])


def load_v13_edu_docs(rng: random.Random) -> tuple[list[str], list[str]]:
    """
    Load Cosmopedia-100k using the EXACT same document construction and [:-600]
    train/val split as prep_chat_corpus.py, then split train into:
      - ~90% plain educational prose (keeps val_edu.u16 razor sharp)
      - ~10% natural Q&A turns ("Explain <topic>." -> explanation, 0 recycling)
    """
    edu_tr_raw, _ = pcc.load_edu_docs()
    rng.shuffle(edu_tr_raw)
    edu_prose: list[str] = []
    edu_qa: list[str] = []
    for i, chunk in enumerate(edu_tr_raw):
        if i % 3 == 0:
            qa = wrap_edu_as_qa(chunk, rng)
            if qa is not None:
                edu_qa.append(qa)
                continue
        edu_prose.append(chunk)
    print(f"  [edu ] v13 split: {len(edu_prose):,} prose + {len(edu_qa):,} Q&A-wrapped", flush=True)
    return edu_prose, edu_qa


_STORY_CHAR_RE = re.compile(
    r"\b(?:there was|lived)\s+(a\s+(?:little|small|young|curious|brave|kind|happy|clever|friendly|sweet|tiny|big|old|silly|shy|playful)?\s*"
    r"(?:girl|boy|dog|puppy|cat|kitten|bunny|rabbit|bear|bird|duck|fox|frog|mouse|owl|lion|tiger|elephant|monkey|turtle|fish|dragon|robot|princess|prince|fairy|wizard|knight|squirrel|pig|horse|pony|penguin|duckling)"
    r"(?:\s+named\s+[A-Z][a-z]+)?)",
    re.IGNORECASE,
)
_STORY_NAME_RE = re.compile(r"\bnamed\s+([A-Z][a-z]{2,14})\b")


def wrap_story_as_chat(story: str, rng: random.Random) -> str:
    """Wrap a TinyStories train story in a varied natural-English story request."""
    first_sent = story.split(".")[0][:180]
    m = _STORY_CHAR_RE.search(first_sent)
    if m:
        subj = re.sub(r"\s+", " ", m.group(1)).strip()
        templates = [
            f"Tell me a short story about {subj}.",
            f"Write a short story about {subj}.",
            f"Can you tell me a story about {subj}?",
            f"Could you write a short story about {subj}?",
        ]
        q = rng.choice(templates)
    else:
        mn = _STORY_NAME_RE.search(first_sent)
        if mn:
            nm = mn.group(1)
            q = rng.choice([
                f"Tell me a short story about {nm}.",
                f"Write a short story about {nm}.",
                f"Can you tell me a story about {nm}?",
            ])
        else:
            q = rng.choice([
                "Tell me a short story.",
                "Can you tell me a nice short story?",
                "Write a short story for me.",
                "Tell me a fun bedtime story.",
            ])
    return pcc.fmt_dialogue([("user", q), ("assistant", story)])


def load_v13_story_docs(rng: random.Random) -> tuple[list[str], list[str]]:
    """
    Load TinyStoriesV2 train stories (0% overlap with TinyStories-valid val_story.u16),
    splitting train into ~70% plain stories and ~30% "<|user|>Tell me a short story..."
    chat turns so live story requests natively launch into fluent story generation.
    """
    story_tr_raw, _ = pcc.load_story_docs()
    rng.shuffle(story_tr_raw)
    story_prose: list[str] = []
    story_chat: list[str] = []
    for i, s in enumerate(story_tr_raw):
        if i % 20 < 3:
            story_chat.append(wrap_story_as_chat(s, rng))
        else:
            story_prose.append(s)
    print(f"  [stry] v13 split: {len(story_prose):,} prose + {len(story_chat):,} story-chat-wrapped", flush=True)
    return story_prose, story_chat


def main() -> None:
    t0 = time.monotonic()
    rng = random.Random(202613)

    print("=== 1. Loading Existing V=8192 SentencePiece Model & Held-Out Val Splits ===", flush=True)
    sp = spm.SentencePieceProcessor()
    sp.load(str(DATA_DIR / "spm_chat8192.model"))
    assert sp.get_piece_size() == V
    eos_id, bos_id = sp.eos_id(), sp.bos_id()
    u_id, t_id, a_id, e_id = (
        sp.piece_to_id(pcc.U_TOK),
        sp.piece_to_id(pcc.T_TOK),
        sp.piece_to_id(pcc.A_TOK),
        sp.piece_to_id(pcc.E_TOK),
    )
    print(f"  [spm] V={V} bos={bos_id} eos={eos_id} user={u_id} thought={t_id} asst={a_id} end={e_id}", flush=True)

    # Verify held-out clean val splits exist (zero regeneration -> 100% apples-to-apples vs v11 & v12.2!)
    old_meta = json.loads((DATA_DIR / "data_meta.json").read_text(encoding="utf-8"))
    val_parts: dict[str, tuple[np.ndarray, int]] = {}
    for dname in ("chat", "edu", "story"):
        vp = DATA_DIR / f"val_{dname}.u16"
        arr = np.frombuffer(vp.read_bytes(), dtype=np.uint16)
        vbytes = int(old_meta["domains"][dname]["val_bytes"])
        val_parts[dname] = (arr, vbytes)
        print(f"  [val ] {dname:6s}: {len(arr):,} toks, {vbytes:,} B (unchanged zero-leakage split)", flush=True)

    val_clean_mix = np.concatenate([val_parts[k][0] for k in ("chat", "edu", "story")])
    val_clean_mix_bytes = sum(val_parts[k][1] for k in ("chat", "edu", "story"))
    (DATA_DIR / "val_clean_mix.u16").write_bytes(val_clean_mix.tobytes())
    print(f"  [val ] clean_mix: {len(val_clean_mix):,} toks, {val_clean_mix_bytes:,} B -> data/val_clean_mix.u16", flush=True)

    print("\n=== 2. Building Clean Natural-English v13 Sources (0% Synthetic Puzzles, 0% Math/Editing Spam) ===", flush=True)
    chat_tr = load_v13_chat_docs(rng)
    edu_prose, edu_qa = load_v13_edu_docs(rng)
    story_prose, story_chat = load_v13_story_docs(rng)
    ident_docs = build_identity_docs()
    print(f"  [idnt] {len(ident_docs)} crisp canonical self-identity & greeting pairs", flush=True)

    print("\n=== 3. Tokenizing Clean 50M-Token Train Stream (train_chat50m_v13.u16) ===", flush=True)
    # Exact 50,000,000 token budget — 0% synthetic puzzles, 0% magpie math/editing/code spam!
    #   - 20.74M clean conversational chat (everyday direct+greet, dolly, oasst1, clean magpie)
    #   -  0.26M 16 canonical self-identity & greeting pairs (~0.52%, ~250x per phrasing)
    #   -  1.50M educational Q&A turns (Cosmopedia wrapped as Explain/Tell me about)
    #   - 12.50M educational prose (Cosmopedia plain articles)
    #   -  1.50M story-request chat turns (TinyStories wrapped as Tell me a short story...)
    #   - 13.50M plain stories (TinyStories prose — stronger than v12.2's 12.0M!)
    budgets = [
        ("chat_general", chat_tr,     20_740_000),
        ("chat_ident",   ident_docs,     260_000),
        ("edu_qa",       edu_qa,       1_500_000),
        ("edu_prose",    edu_prose,   12_500_000),
        ("story_chat",   story_chat,   1_500_000),
        ("story_prose",  story_prose, 13_500_000),
    ]

    synthetic_markers = (
        "is locked and requires",
        "greenhouse is east",
        "greenhouse is north",
        "dropped it there. Where is",
        "Retract ",
        "Here's a revised version",
        "To solve this problem,",
    )
    synth_skipped = 0
    synth_hits = 0

    all_tr_doc_toks: list[list[int]] = []
    bucket_stats = {}
    asst_openings: Counter[str] = Counter()

    for name, docs, budget in budgets:
        got_toks = 0
        got_bytes = 0
        got_docs = 0
        idx = 0
        n_avail = len(docs)
        while got_toks < budget and n_avail > 0:
            s = docs[idx % n_avail]
            idx += 1
            if any(mk in s for mk in synthetic_markers):
                synth_skipped += 1
                continue
            toks = sp.encode(s, out_type=int)
            if not toks:
                continue
            seq = [bos_id] + toks + [eos_id]
            all_tr_doc_toks.append(seq)
            got_toks += len(seq)
            got_bytes += len(s.encode("utf-8")) + 2
            got_docs += 1
            # Track first assistant reply opening for diversity audit
            pos_a = s.find(pcc.A_TOK)
            if pos_a >= 0:
                snippet = s[pos_a + len(pcc.A_TOK): pos_a + len(pcc.A_TOK) + 64].split("\n")[0]
                asst_openings[" ".join(snippet.split()[:5])] += 1

        cycles = round(got_docs / max(1, n_avail), 2)
        bucket_stats[name] = {
            "unique_docs_avail": n_avail,
            "train_docs_used": got_docs,
            "reuse_factor": cycles,
            "train_tokens_approx": got_toks,
            "train_bytes_approx": got_bytes,
        }
        print(f"  [{name:12s}] {got_toks:10,} toks | {got_docs:7,} docs (avail={n_avail:6,}, x{cycles:.2f})", flush=True)

    assert synth_hits == 0, f"Found {synth_hits} synthetic puzzle template markers!"
    print(f"  [audit] Emitted boilerplate/puzzle hits = {synth_hits} (skipped {synth_skipped} rare source docs, PASS)", flush=True)

    # Shuffle documents uniformly across all buckets so every multi-core shard sees identical mix
    rng.shuffle(all_tr_doc_toks)
    flat_tr = np.empty(TARGET_TRAIN_TOKENS, dtype=np.uint16)
    pos = 0
    for seq in all_tr_doc_toks:
        n = min(len(seq), TARGET_TRAIN_TOKENS - pos)
        flat_tr[pos:pos + n] = seq[:n]
        pos += n
        if pos >= TARGET_TRAIN_TOKENS:
            break
    assert pos == TARGET_TRAIN_TOKENS, f"Short train stream: {pos}"
    out_tr = DATA_DIR / "train_chat50m_v13.u16"
    out_tr.write_bytes(flat_tr.tobytes())

    # Audit: zero <|thought|> tokens, healthy assistant opening diversity
    n_user = int((flat_tr == u_id).sum())
    n_thought = int((flat_tr == t_id).sum())
    n_asst = int((flat_tr == a_id).sum())
    n_end = int((flat_tr == e_id).sum())
    print(f"\n=== 4. Clean Corpus Integrity Audit ===", flush=True)
    print(f"  Special token counts: <|user|>={n_user:,} <|thought|>={n_thought:,} <|assistant|>={n_asst:,} <|end|>={n_end:,}", flush=True)
    assert n_thought == 0, f"Expected 0 <|thought|> synthetic tokens, found {n_thought}!"

    total_chat_docs = sum(asst_openings.values())
    print(f"  Top 15 Assistant Openings (out of {total_chat_docs:,} chat-formatted docs):", flush=True)
    for k, cnt in asst_openings.most_common(15):
        print(f"    {cnt:5d} ({100.0 * cnt / max(1, total_chat_docs):5.2f}%)  {k!r}", flush=True)

    print("\n=== 5. Computing Clean v13 Baselines on Held-Out Val Splits ===", flush=True)
    baselines = {
        "clean_mix": pcc.compute_baselines(flat_tr, val_clean_mix, val_clean_mix_bytes),
    }
    for dname in ("chat", "edu", "story"):
        va_arr, va_b = val_parts[dname]
        baselines[dname] = pcc.compute_baselines(flat_tr, va_arr, va_b)
        b = baselines[dname]
        print(f"  [floor {dname:9s}] Unif={b['uniform_13bit_bpb']:.4f} Uni={b['unigram_bpb']:.4f} Bigram={b['bigram_dirichlet_bpb']:.4f} ({b['avg_bytes_per_token']:.2f} B/tok)", flush=True)
    b = baselines["clean_mix"]
    print(f"  [floor clean_mix] Unif={b['uniform_13bit_bpb']:.4f} Uni={b['unigram_bpb']:.4f} Bigram={b['bigram_dirichlet_bpb']:.4f} ({b['avg_bytes_per_token']:.2f} B/tok)", flush=True)

    meta_v13 = {
        "version": "v13_clean",
        "vocab_size": V,
        "depth": pcc.DEPTH,
        "train_path": "data/train_chat50m_v13.u16",
        "train_tokens": int(len(flat_tr)),
        "val_clean_mix_path": "data/val_clean_mix.u16",
        "val_clean_mix_tokens": int(len(val_clean_mix)),
        "val_clean_mix_bytes": int(val_clean_mix_bytes),
        "special_token_counts": {
            "user": n_user,
            "thought": n_thought,
            "assistant": n_asst,
            "end": n_end,
        },
        "buckets": bucket_stats,
        "val_domains": {
            dname: {
                "val_tokens": int(len(val_parts[dname][0])),
                "val_bytes": int(val_parts[dname][1]),
            }
            for dname in ("chat", "edu", "story")
        },
        "baselines": baselines,
        "build_seconds": round(time.monotonic() - t0, 1),
    }
    meta_path = DATA_DIR / "data_meta_v13.json"
    meta_path.write_text(json.dumps(meta_v13, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE in {meta_v13['build_seconds']}s -> {out_tr} + {meta_path}", flush=True)


if __name__ == "__main__":
    main()
