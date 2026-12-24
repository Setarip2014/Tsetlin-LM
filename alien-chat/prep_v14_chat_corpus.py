#!/usr/bin/env python3
"""
prep_v14_chat_corpus.py — Build the 100% Pure-Chat 25M-token corpus for
Alien-Chat v14a (train_chat25m_v14.u16) plus a clean conversational held-out
split (val_chat_clean.u16) and a clean exemplar/knowledge source dump for v14b
POPCNT Associative Memory (data/assoc_seed_v14.jsonl).

Reuses the EXACT existing V=8192 SentencePiece model, BPE codec, SemFreq tree,
tok_rank, morph table, and untouched val_chat.u16 split (zero leakage).

Key v14a Pure-Chat Hygiene Upgrades:
  1. 100% conversational dialogues (<|user|>...<|assistant|>...<|end|>):
     - ZERO TinyStories prose soup ("little boy named Tim" never teleports into chat)
     - ZERO Cosmopedia textbook walls ("II. Understanding..." never appears)
     - ZERO synthetic logic puzzles (Gate-3 Blackboard handles 100% of logic in ~0.24 ms)
     - ZERO coding, math, editing, data-analysis, or markdown-list essay walls
  2. Natural casing & punctuation variety on user prompts (including lowercase and
     unpunctuated forms like "hi", "hello", "how do you work", "who are you") so
     real desktop users typing casual lowercase prompts get crisp, grounded replies.
  3. Concise natural-English assistant replies (caps long LLM essay walls <= 900 chars,
     strips markdown bold/headers/numbered lists) while retaining multi-turn context.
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

DATA_DIR = pcc.DATA_DIR
RAW_DIR = pcc.RAW_DIR
V = pcc.V
TARGET_TRAIN_TOKENS = 25_000_000
TARGET_VAL_TOKENS = 50_000

_MAGPIE_KEEP_CATS = {
    "information-seeking",
    "advice-seeking",
    "brainstorming",
    "creative-writing",
    "role-playing",
    "planning",
}

_BAN_SUBS = (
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
    "sense of purpose and direction",
    "overall well-being",
    "long-term career goals",
    "is locked and requires",
    "greenhouse is east",
    "greenhouse is north",
    "dropped it there. where is",
    "retract ",
    "\\(",
    "\\[",
    "```",
)

_ROMAN_HDR_RE = re.compile(r"(?:^|\n)\s*[IVX]+\.\s+[A-Z]")
_MD_HDR_RE = re.compile(r"(?:^|\n)\s*#{1,6}\s*")


def clean_chat_text(raw: str, trim_chars: int = 950) -> str:
    """Clean prose and strip markdown bold/headings without losing natural conversational replies."""
    s = pcc.clean_text(raw)
    if not s:
        return ""
    s = s.replace("**", "").replace("__", "")
    s = _MD_HDR_RE.sub("\n", s).strip()
    if len(s) > trim_chars:
        # Trim cleanly at last sentence boundary <= trim_chars (if >= 180 chars)
        cut = s[:trim_chars]
        best = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "), cut.rfind(".\n"))
        if best >= 180:
            s = cut[:best + 1].strip()
    return s


def is_clean_chat_turn(text: str, min_len: int = 2, max_len: int = 1350) -> bool:
    if not pcc.is_clean_english(text, min_len=min_len, max_len=max_len):
        return False
    low = text.lower()
    if any(b in low for b in _BAN_SUBS):
        return False
    if _ROMAN_HDR_RE.search(text):
        return False
    # Reject dense numbered outlines (>= 4 items) while keeping normal short conversational tips
    if text.count("\n1. ") >= 1 and text.count("\n4. ") >= 1:
        return False
    return True


def vary_user_prompt(u: str, rng: random.Random) -> str:
    """Apply natural desktop typing variation (lowercase / drop trailing punct) to 30% of short prompts."""
    r = rng.random()
    out = u
    if len(out) <= 90:
        if r < 0.20:
            out = out.lower()
        elif r < 0.30 and len(out) > 1:
            out = out[0].lower() + out[1:]
        if rng.random() < 0.25 and out.endswith((".", "!", "?")) and len(out) > 2:
            out = out[:-1].rstrip()
    return out


def build_identity_and_greeting_docs(rng: random.Random) -> list[str]:
    """Diverse natural-English greetings, meta-chat, and Alien-TM self-identity turns."""
    greeting_users = [
        "hi", "Hi!", "hi there", "Hi there!", "hello", "Hello!", "hello there",
        "hey", "Hey!", "hey there", "good morning", "Good morning!",
        "good afternoon", "good evening", "howdy",
    ]
    greeting_replies = [
        "Hello! How can I help you today?",
        "Hi there! What is on your mind today?",
        "Hey! Good to hear from you. What would you like to talk about?",
        "Hello! I am Alien-TM, a pure-integer Tsetlin assistant. What can I help you with?",
        "Hi! How is your day going so far?",
        "Hey there! Ask me a question, chat about a topic, or try a logic puzzle.",
        "Good to see you! What would you like to explore today?",
    ]
    core_pairs = [
        ("who are you", "I am Alien-TM, a pure-integer Tsetlin language model. I run on your CPU using discrete Boolean clauses, an Entity Blackboard, and a relational logic engine with zero floating-point math and zero backpropagation."),
        ("Hello! Who are you?", "Hello! I am Alien-TM, a pure-integer Tsetlin language model running on a single CPU core with zero floating-point instructions and zero backpropagation."),
        ("what are you", "I am Alien-TM, an integer-only Tsetlin Machine language model. Unlike neural Transformers, I do not use matrix multiplications, floating-point weights, or backpropagation."),
        ("tell me about yourself", "I am Alien-TM, a compact 42 megabyte pure-integer Tsetlin language model. I vote with learned Boolean clauses, track context with a discrete Blackboard, and solve multi-step logic puzzles in under a millisecond."),
        ("how do you work", "Instead of floating-point matrix multiplications and backpropagation, I learn propositional IF-AND-NOT clauses via local integer Tsetlin updates, route prompts through Bitwise MoE buckets, and check consistency with a discrete Boolean Blackboard."),
        ("can you explain how you work", "I convert recent words into deterministic binary hypervectors, route to active Tsetlin clause buckets, and vote along a 13-level frequency tree. At decode time, I run fast microsecond rollouts checked by Tsetlin veto critics and a relational Blackboard."),
        ("are you a transformer", "No, I am not a Transformer. I am a pure-integer Tsetlin Machine language model built from discrete Boolean clauses, bitwise routing, and a relational Blackboard."),
        ("do you use floating point numbers", "No. Every parameter, probability lookup, and reasoning tick in my C99 engine uses pure integer arithmetic and bitwise operations, with zero floating-point CPU instructions."),
        ("do you use backpropagation", "No. I learn strictly through local integer Tsetlin Type I and Type II feedback rules, without gradients, backpropagation, or Adam."),
        ("what can you help me with", "I can chat in plain English, answer general knowledge questions, brainstorm everyday ideas, and solve multi-hop spatial, reachability, and key-unlocking logic puzzles with my discrete Blackboard."),
        ("what can you do", "I can hold casual conversations, answer general questions, and run my Gate-3 relational Blackboard co-processor to solve multi-step spatial and key-unlocking logic puzzles in under a millisecond."),
        ("how are you", "I am doing great! All my integer clauses are running smoothly. How are you doing today?"),
        ("how are you doing", "Doing well and running fast on pure integer math! How about you?"),
        ("thanks", "You are very welcome! Let me know if there is anything else I can help with."),
        ("thank you", "Happy to help! What would you like to talk about next?"),
        ("thanks for your help", "You are very welcome! Feel free to ask anytime."),
        ("goodbye", "Goodbye! It was great chatting with you. Have a wonderful day!"),
        ("bye", "Bye! Take care and come back anytime."),
        ("can you answer a different way", "Sure! Tell me what topic or question you have in mind, and I will give you a fresh, direct answer."),
        ("can you answer any other way", "Yes, of course! Give me a specific question, topic, or logic puzzle and I will try a cleaner angle."),
        ("try again", "Sure thing—let us try that again. What would you like to ask or talk about?"),
        ("tell me a joke", "Why do programmers prefer dark mode? Because light attracts bugs!"),
    ]

    docs: list[str] = []
    # Varied natural greetings (105 clean combinations so no single canned phrase dominates)
    for u in greeting_users:
        for a in greeting_replies:
            if "morning" in u.lower():
                a2 = "Good morning! Hope your morning is off to a great start. What is on your mind?"
                docs.append(pcc.fmt_dialogue([("user", u), ("assistant", a2)]))
            elif "evening" in u.lower():
                a2 = "Good evening! How has your day been so far?"
                docs.append(pcc.fmt_dialogue([("user", u), ("assistant", a2)]))
            elif "afternoon" in u.lower():
                a2 = "Good afternoon! How is your day treating you?"
                docs.append(pcc.fmt_dialogue([("user", u), ("assistant", a2)]))
            else:
                docs.append(pcc.fmt_dialogue([("user", u), ("assistant", a)]))
    # Core identity & conversational pairs in both canonical and natural casual casing
    for u, a in core_pairs:
        docs.append(pcc.fmt_dialogue([("user", u), ("assistant", a)]))
        u_cap = u[0].upper() + u[1:]
        if not u_cap.endswith(("?", "!", ".")):
            u_cap += "?" if u.split()[0].lower() in ("who", "what", "how", "are", "do", "can") else "."
        docs.append(pcc.fmt_dialogue([("user", u_cap), ("assistant", a)]))
    rng.shuffle(docs)
    return docs


def load_clean_chat_sources(rng: random.Random) -> tuple[dict[str, list[str]], list[str], list[dict]]:
    """
    Load 100% pure conversational sources (strictly train/val separated from val_chat.u16)
    and also collect clean concise Q&A exemplars for v14b POPCNT Associative Memory.
    """
    # Ensure shard 1 of smol-magpie-ultra is cached locally for ample zero-recycle clean chat
    mag1_p = pcc.download_file(
        "https://huggingface.co/datasets/HuggingFaceTB/smoltalk/resolve/main/data/smol-magpie-ultra/train-00001-of-00006.parquet",
        RAW_DIR / "smol_magpie_1.parquet",
    )

    assoc_seed: list[dict] = []

    # 1. everyday-conversations (train + test)
    ev_greet_alts = [
        "Hi! How can I help you today?",
        "Hello! What is on your mind today?",
        "Hey there! How is your day going?",
        "Hi there! What would you like to talk about?",
    ]

    def parse_everyday(path: Path, is_train: bool) -> list[str]:
        tbl = pq.read_table(path, columns=["messages"])
        out = []
        for idx, msgs in enumerate(tbl["messages"].to_pylist()):
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            turns = []
            ok = True
            for m in msgs:
                r = m.get("role", "")
                if r not in ("user", "assistant"):
                    ok = False
                    break
                c = pcc.clean_text(m.get("content", ""))
                if not is_clean_chat_turn(c, min_len=2, max_len=900):
                    ok = False
                    break
                turns.append((r, c))
            while turns and turns[-1][0] != "assistant":
                turns.pop()
            if not (ok and len(turns) >= 2 and turns[0][0] == "user"):
                continue
            has_boiler = (
                len(turns) >= 4
                and turns[1][0] == "assistant"
                and turns[1][1].lower().startswith("hello")
                and "help you today" in turns[1][1].lower()
            )
            if is_train and has_boiler:
                if idx % 4 != 0:
                    turns = turns[2:]  # 75% start directly on real conversational topic!
                else:
                    # Diversify greeting reply & vary user greeting casing
                    turns[0] = ("user", vary_user_prompt(turns[0][1], rng))
                    turns[1] = ("assistant", ev_greet_alts[idx % len(ev_greet_alts)])
            elif is_train:
                turns[0] = ("user", vary_user_prompt(turns[0][1], rng))
            out.append(pcc.fmt_dialogue(turns))
            # Seed v14b memory with crisp 1st substantive turn from train everyday chats
            if is_train:
                for ti in range(0, len(turns) - 1, 2):
                    uq, ar = turns[ti][1], turns[ti + 1][1]
                    if len(uq) >= 15 and len(ar) >= 25 and len(ar) <= 280:
                        assoc_seed.append({"q": uq, "a": ar, "src": "everyday"})
                        break
        return out

    ev_tr = parse_everyday(RAW_DIR / "everyday_train.parquet", True)
    ev_va = parse_everyday(RAW_DIR / "everyday_test.parquet", False)
    print(f"  [everyday] {len(ev_tr):,} tr, {len(ev_va):,} val", flush=True)

    # 2. Dolly-15k (exact same [:-500] train / [-500:] val boundary as prep_chat_corpus.py!)
    dolly_all: list[tuple[str, str, str]] = []
    with open(RAW_DIR / "dolly_15k.jsonl", "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            obj = json.loads(line)
            ins = pcc.clean_text(obj.get("instruction", ""))
            ctx = pcc.clean_text(obj.get("context", ""))
            rsp = pcc.clean_text(obj.get("response", ""))
            u = f"{ins}\nContext: {ctx}" if ctx else ins
            if pcc.is_clean_english(u, 8, 1400) and pcc.is_clean_english(rsp, 8, 1800):
                dolly_all.append((ins, u, rsp))
    dolly_tr_raw = dolly_all[:-500]
    dolly_va_raw = dolly_all[-500:]

    dolly_tr = []
    for ins, u, rsp in dolly_tr_raw:
        if not (is_clean_chat_turn(u, 6, 900) and is_clean_chat_turn(rsp, 8, 900)):
            continue
        u_v = vary_user_prompt(u, rng) if "\nContext:" not in u else u
        dolly_tr.append(pcc.fmt_dialogue([("user", u_v), ("assistant", rsp)]))
        if "\nContext:" not in u and len(ins) >= 12 and 25 <= len(rsp) <= 320:
            assoc_seed.append({"q": ins, "a": rsp, "src": "dolly"})
    dolly_va = [
        pcc.fmt_dialogue([("user", u), ("assistant", rsp)])
        for _, u, rsp in dolly_va_raw
        if is_clean_chat_turn(u, 6, 900) and is_clean_chat_turn(rsp, 8, 900)
    ]
    print(f"  [dolly   ] {len(dolly_tr):,} concise tr, {len(dolly_va):,} val", flush=True)

    # 3. OpenAssistant oasst1 English trees (exact same [:-400] / [-400:] boundary!)
    oasst_all: list[list[tuple[str, str]]] = []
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
                oasst_all.append(turns)
    oasst_tr_raw = oasst_all[:-400]
    oasst_va_raw = oasst_all[-400:]

    oasst_tr = []
    for turns in oasst_tr_raw:
        t_cl = [(r, clean_chat_text(c, 1100)) for r, c in turns]
        if all(is_clean_chat_turn(c, 4, 1300) for _, c in t_cl):
            t2 = [(r, vary_user_prompt(c, rng) if r == "user" else c) for r, c in t_cl]
            oasst_tr.append(pcc.fmt_dialogue(t2))
            if len(t_cl[0][1]) >= 12 and 25 <= len(t_cl[1][1]) <= 340:
                assoc_seed.append({"q": t_cl[0][1], "a": t_cl[1][1], "src": "oasst1"})
    oasst_va = [
        pcc.fmt_dialogue([(r, clean_chat_text(c, 1100)) for r, c in turns])
        for turns in oasst_va_raw
        if all(is_clean_chat_turn(clean_chat_text(c, 1100), 4, 1300) for _, c in turns)
    ]
    print(f"  [oasst1  ] {len(oasst_tr):,} concise tr, {len(oasst_va):,} val", flush=True)

    # 4. Smol-Magpie-Ultra shards 0 + 1 (concise, natural conversational only; zero essays/math/code/editing)
    def parse_magpie(path: Path, is_train: bool, max_docs: int = 50000) -> list[str]:
        tbl = pq.read_table(path, columns=["messages", "category", "quality"])
        out = []
        for msgs, cat, qual in zip(
            tbl["messages"].to_pylist(),
            tbl["category"].to_pylist(),
            tbl["quality"].to_pylist(),
        ):
            if cat not in _MAGPIE_KEEP_CATS or qual not in ("good", "excellent", "average"):
                continue
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            turns = []
            ok = True
            tot = 0
            for m in msgs:
                r = m.get("role", "")
                if r not in ("user", "assistant"):
                    ok = False
                    break
                c = clean_chat_text(m.get("content", ""), 950)
                if not is_clean_chat_turn(c, min_len=4, max_len=1350):
                    ok = False
                    break
                turns.append((r, c))
                tot += len(c)
                if tot > 2600:
                    break
            while turns and turns[-1][0] != "assistant":
                turns.pop()
            if ok and len(turns) >= 2 and turns[0][0] == "user":
                if is_train:
                    t2 = [(r, vary_user_prompt(c, rng) if r == "user" else c) for r, c in turns]
                    out.append(pcc.fmt_dialogue(t2))
                    if len(turns[0][1]) >= 12 and 25 <= len(turns[1][1]) <= 340 and len(assoc_seed) < 20000:
                        assoc_seed.append({"q": turns[0][1], "a": turns[1][1], "src": f"magpie_{cat}"})
                else:
                    out.append(pcc.fmt_dialogue(turns))
                if len(out) >= max_docs:
                    break
        return out

    mag_tr = parse_magpie(RAW_DIR / "smol_magpie_0.parquet", True) + parse_magpie(mag1_p, True)
    mag_va = parse_magpie(RAW_DIR / "smol_magpie_test.parquet", False, max_docs=600)
    print(f"  [magpie  ] {len(mag_tr):,} concise clean tr (shards 0+1), {len(mag_va):,} val", flush=True)

    ident_tr = build_identity_and_greeting_docs(rng)
    print(f"  [ident   ] {len(ident_tr):,} varied greeting/identity/meta-chat docs", flush=True)

    for lst in (ev_tr, dolly_tr, oasst_tr, mag_tr):
        rng.shuffle(lst)
    val_clean_docs = ev_va + dolly_va + oasst_va + mag_va
    rng.shuffle(val_clean_docs)

    return (
        {
            "everyday": ev_tr,
            "dolly": dolly_tr,
            "oasst1": oasst_tr,
            "magpie": mag_tr,
            "ident": ident_tr,
        },
        val_clean_docs,
        assoc_seed,
    )


def main() -> None:
    t0 = time.monotonic()
    rng = random.Random(202614)

    print("=== 1. Loading Existing V=8192 SentencePiece Model & Untouched val_chat.u16 ===", flush=True)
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

    old_meta = json.loads((DATA_DIR / "data_meta.json").read_text(encoding="utf-8"))
    val_chat_arr = np.frombuffer((DATA_DIR / "val_chat.u16").read_bytes(), dtype=np.uint16)
    val_chat_bytes = int(old_meta["domains"]["chat"]["val_bytes"])
    print(f"  [val_chat] {len(val_chat_arr):,} toks, {val_chat_bytes:,} B (untouched legacy split)", flush=True)

    print("\n=== 2. Building 100% Pure-Chat v14a Sources (0% Stories, 0% Textbooks, 0% Puzzles) ===", flush=True)
    sources, val_clean_docs, assoc_seed = load_clean_chat_sources(rng)

    # Save clean Q&A seed dump for v14b POPCNT Associative Memory (zero val leakage!)
    seed_path = DATA_DIR / "assoc_seed_v14.jsonl"
    with open(seed_path, "w", encoding="utf-8") as f:
        for row in assoc_seed:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")
    print(f"  [v14b seed] Saved {len(assoc_seed):,} clean Q&A exemplars -> {seed_path.name}", flush=True)

    # Build zero-leakage clean conversational held-out split (50K tokens)
    val_clean_arr, val_clean_bytes, val_clean_ndocs = pcc.encode_docs_capped(sp, val_clean_docs, TARGET_VAL_TOKENS)
    (DATA_DIR / "val_chat_clean.u16").write_bytes(val_clean_arr.tobytes())
    print(f"  [val_chat_clean] {len(val_clean_arr):,} toks ({val_clean_bytes:,} B, {val_clean_ndocs} docs)", flush=True)

    print("\n=== 3. Tokenizing 25M-Token 100% Pure-Chat Stream (train_chat25m_v14.u16) ===", flush=True)
    # Exact 25,000,000 token pure-chat budget (every single document is <|user|>...<|assistant|>...<|end|>!):
    #   -  2.50M everyday-conversations (casual warm multi-turn English)
    #   -  5.00M dolly-15k (concise human-written open Q&A & general knowledge)
    #   -  2.00M oasst1 (concise human multi-turn English)
    #   - 14.75M smol-magpie shards 0+1 (concise conversational English, markdown-stripped)
    #   -  0.75M varied greetings, meta-chat & Alien-TM self-identity (3.0%)
    budgets = [
        ("everyday", sources["everyday"],  2_500_000),
        ("dolly",    sources["dolly"],     5_000_000),
        ("oasst1",   sources["oasst1"],    2_000_000),
        ("magpie",   sources["magpie"],   14_750_000),
        ("ident",    sources["ident"],       750_000),
    ]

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
            toks = sp.encode(s, out_type=int)
            if not toks:
                continue
            seq = [bos_id] + toks + [eos_id]
            all_tr_doc_toks.append(seq)
            got_toks += len(seq)
            got_bytes += len(s.encode("utf-8")) + 2
            got_docs += 1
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
        print(f"  [{name:10s}] {got_toks:10,} toks | {got_docs:7,} docs (avail={n_avail:6,}, x{cycles:.2f})", flush=True)

    rng.shuffle(all_tr_doc_toks)
    flat_tr = np.empty(TARGET_TRAIN_TOKENS, dtype=np.uint16)
    pos = 0
    for seq in all_tr_doc_toks:
        n = min(len(seq), TARGET_TRAIN_TOKENS - pos)
        flat_tr[pos:pos + n] = seq[:n]
        pos += n
        if pos >= TARGET_TRAIN_TOKENS:
            break
    assert pos == TARGET_TRAIN_TOKENS, f"Short stream: {pos}"
    out_tr = DATA_DIR / "train_chat25m_v14.u16"
    out_tr.write_bytes(flat_tr.tobytes())

    n_user = int((flat_tr == u_id).sum())
    n_thought = int((flat_tr == t_id).sum())
    n_asst = int((flat_tr == a_id).sum())
    n_end = int((flat_tr == e_id).sum())
    assert n_thought == 0
    total_docs = sum(asst_openings.values())
    print(f"\n=== 4. Pure-Chat v14a Integrity Audit ===", flush=True)
    print(f"  Special counts: <|user|>={n_user:,} <|thought|>={n_thought:,} <|assistant|>={n_asst:,} <|end|>={n_end:,}", flush=True)
    print(f"  Top 15 Assistant Openings (out of {total_docs:,} dialogues — 100% pure chat!):", flush=True)
    for k, cnt in asst_openings.most_common(15):
        print(f"    {cnt:5d} ({100.0 * cnt / max(1, total_docs):5.2f}%)  {k!r}", flush=True)

    print("\n=== 5. Computing Held-Out Baselines ===", flush=True)
    baselines = {
        "val_chat":       pcc.compute_baselines(flat_tr, val_chat_arr, val_chat_bytes),
        "val_chat_clean": pcc.compute_baselines(flat_tr, val_clean_arr, val_clean_bytes),
    }
    for k, b in baselines.items():
        print(f"  [floor {k:14s}] Unif={b['uniform_13bit_bpb']:.4f} Uni={b['unigram_bpb']:.4f} Bigram={b['bigram_dirichlet_bpb']:.4f} ({b['avg_bytes_per_token']:.2f} B/tok)", flush=True)

    meta = {
        "version": "v14a_pure_chat",
        "vocab_size": V,
        "depth": pcc.DEPTH,
        "train_path": "data/train_chat25m_v14.u16",
        "train_tokens": int(len(flat_tr)),
        "val_chat_tokens": int(len(val_chat_arr)),
        "val_chat_bytes": int(val_chat_bytes),
        "val_chat_clean_tokens": int(len(val_clean_arr)),
        "val_chat_clean_bytes": int(val_clean_bytes),
        "assoc_seed_rows": len(assoc_seed),
        "special_token_counts": {
            "user": n_user,
            "thought": n_thought,
            "assistant": n_asst,
            "end": n_end,
        },
        "buckets": bucket_stats,
        "baselines": baselines,
        "build_seconds": round(time.monotonic() - t0, 1),
    }
    meta_path = DATA_DIR / "data_meta_v14.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE in {meta['build_seconds']}s -> {out_tr} + {meta_path}", flush=True)


if __name__ == "__main__":
    main()
