#!/usr/bin/env python3
"""
prep_chat_1m.py — Pure-Chat, Zero-TinyStories 20M-Token Corpus & Lossless V=2048 BPE Builder
                  for the M5 Pro 1M-Parameter Showdown (1M Tsetlin 0-FP vs. 1M Transformer).

Sources (100% clean conversational English, ZERO TinyStories, ZERO Cosmopedia textbook walls):
  1. HuggingFaceTB/smoltalk (everyday-conversations train + held-out test)
  2. OpenAssistant/oasst1 (top-ranked English conversational threads)
  3. databricks/databricks-dolly-15k (clean conversational & factual Q&A)
  4. HuggingFaceTB/smoltalk (smol-magpie-ultra shards 0 & 1 + held-out test, concise chat only)

Outputs under --out-dir (default: data/):
  - spm_chat2048.model / .vocab  : Lossless byte-fallback V=2048 SentencePiece BPE (0 <unk>!)
  - vocab.txt                    : 2048 printable token pieces (1 line per ID, for C99)
  - tok_bytes.u8                 : Exact decoded UTF-8 byte length per token ID (exact BPB parity)
  - train_chat.u16               : Main 20M-token pure-chat training stream
  - val_chat.u16 / _bytes.u8     : Disjoint 200K-token held-out chat validation (W=256 & W=1024)
  - cont_domA_train.u16 (+val)   : Disjoint 2M-token Everyday Chat (Continual Domain A)
  - cont_domB_train.u16 (+val)   : Disjoint 2M-token Factual/Knowledge Q&A (Continual Domain B)
  - meta.json                    : Exact token counts, split provenance, and tokenizer metadata

Automatically reuses cached raw files from ../alien-chat/data/raw if present; otherwise downloads
directly from HuggingFace with zero extra dependencies beyond pyarrow, sentencepiece, and numpy.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm

V_SIZE = 2048
ID_UNK = 0
ID_USER = 1
ID_ASST = 2
ID_END = 3

URLS = {
    "everyday_train.parquet": "https://huggingface.co/datasets/HuggingFaceTB/smoltalk/resolve/main/data/everyday-conversations/train-00000-of-00001.parquet",
    "everyday_test.parquet": "https://huggingface.co/datasets/HuggingFaceTB/smoltalk/resolve/main/data/everyday-conversations/test-00000-of-00001.parquet",
    "dolly_15k.jsonl": "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl",
    "oasst1_trees.jsonl.gz": "https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/2023-04-12_oasst_ready.trees.jsonl.gz",
    "smol_magpie_0.parquet": "https://huggingface.co/datasets/HuggingFaceTB/smoltalk/resolve/main/data/smol-magpie-ultra/train-00000-of-00006.parquet",
    "smol_magpie_1.parquet": "https://huggingface.co/datasets/HuggingFaceTB/smoltalk/resolve/main/data/smol-magpie-ultra/train-00001-of-00006.parquet",
    "smol_magpie_test.parquet": "https://huggingface.co/datasets/HuggingFaceTB/smoltalk/resolve/main/data/smol-magpie-ultra/test-00000-of-00001.parquet",
}

MAGPIE_CHAT_CATS = {
    "information-seeking",
    "advice-seeking",
    "brainstorming",
    "planning",
}

BAN_SUBS = (
    "```",
    "\\frac",
    "\\begin{",
    "\\(",
    "\\[",
    "http://",
    "https://",
    "revised version",
    "edited version",
    "rewritten version",
    "clarity and flow",
    "null hypothesis",
    "normally distributed",
    "as an ai language model",
    "sense of purpose and direction",
    "overall well-being",
    "long-term career goals",
)

_ROMAN_HDR = re.compile(r"(?:^|\n)\s*[IVX]+\.\s+[A-Z]")
_MD_HDR = re.compile(r"(?:^|\n)\s*#{1,6}\s*")
_MULTI_NL = re.compile(r"\n{3,}")
_MULTI_SP = re.compile(r"[ \t]{2,}")


def ensure_raw_file(name: str, raw_dir: Path, cache_dirs: list[Path]) -> Path:
    dst = raw_dir / name
    if dst.exists() and dst.stat().st_size > 1024:
        return dst
    for cd in cache_dirs:
        cand = cd / name
        if cand.exists() and cand.stat().st_size > 1024:
            print(f"  [cache] reusing {cand}", flush=True)
            return cand
    raw_dir.mkdir(parents=True, exist_ok=True)
    url = URLS[name]
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"  [download] {name} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Tsetlin-LM-M5-Showdown/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp.replace(dst)
    print(f"  [download] {name} ({dst.stat().st_size / 1048576.0:.1f} MiB)", flush=True)
    return dst


def clean_text(raw: str, trim_chars: int = 680) -> str:
    if not isinstance(raw, str):
        return ""
    s = raw.replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2014", " - ").replace("\u2013", "-").replace("\u00a0", " ")
    s = s.replace("**", "").replace("__", "")
    s = _MD_HDR.sub("\n", s)
    s = _MULTI_SP.sub(" ", s)
    s = _MULTI_NL.sub("\n\n", s).strip()
    if len(s) > trim_chars:
        cut = s[:trim_chars]
        best = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "), cut.rfind(".\n"))
        if best >= 140:
            s = cut[: best + 1].strip()
        else:
            return ""
    return s


def is_clean_turn(s: str, min_len: int = 2, max_len: int = 720) -> bool:
    if len(s) < min_len or len(s) > max_len:
        return False
    # Strictly ASCII-dominant clean English
    non_ascii = sum(1 for ch in s if ord(ch) > 126 and ch != "\n")
    if non_ascii > max(2, len(s) // 40):
        return False
    low = s.lower()
    if any(b in low for b in BAN_SUBS):
        return False
    if _ROMAN_HDR.search(s):
        return False
    if s.count("\n1. ") >= 1 and s.count("\n3. ") >= 1:
        return False
    if s.count("\n- ") >= 4 or s.count("\n* ") >= 4:
        return False
    return True


def vary_user_prompt(u: str, rng: random.Random) -> str:
    out = u
    if len(out) <= 85:
        r = rng.random()
        if r < 0.22:
            out = out.lower()
        elif r < 0.34 and len(out) > 1:
            out = out[0].lower() + out[1:]
        if rng.random() < 0.25 and out.endswith((".", "!", "?")) and len(out) > 2:
            out = out[:-1].rstrip()
    return out


def fmt_dialogue(turns: list[tuple[str, str]]) -> str:
    parts = []
    for role, text in turns:
        tag = "<|user|>" if role == "user" else "<|assistant|>"
        parts.append(f"{tag} {text.strip()}")
    return " ".join(parts) + " <|end|>"


def build_neutral_greetings(rng: random.Random) -> list[str]:
    """Neutral, natural conversational greetings & short small talk (fair to BOTH models)."""
    greets = [
        ("hi", "Hi there! How is your day going?"),
        ("Hi!", "Hello! What is on your mind today?"),
        ("hello", "Hello! Good to chat with you. How can I help?"),
        ("Hello!", "Hi! Nice to hear from you. What would you like to talk about?"),
        ("hey", "Hey! How are things going?"),
        ("hey there", "Hey there! What are you up to today?"),
        ("good morning", "Good morning! Hope your morning is off to a great start."),
        ("good afternoon", "Good afternoon! How has your day been so far?"),
        ("good evening", "Good evening! Winding down for the night?"),
        ("how are you", "I am doing well, thanks for asking! How are you doing?"),
        ("how are you doing?", "Doing great! What is new with you today?"),
        ("what's up", "Not much, just ready to chat! What is going on with you?"),
        ("thanks", "You are very welcome! Let me know if you need anything else."),
        ("thank you", "Happy to help! Anything else on your mind?"),
        ("bye", "Bye! Take care and have a great rest of your day."),
        ("goodbye", "Goodbye! It was nice chatting with you."),
        ("tell me a joke", "Why did the scarecrow win an award? Because he was outstanding in his field!"),
        ("tell me another joke", "Why don't scientists trust atoms? Because they make up everything!"),
        ("i am bored", "Let us fix that! We could brainstorm a fun project, play trivia, or talk about a movie or book you like."),
        ("just testing", "Sounds good! Fire away with whatever questions or prompts you want to try."),
        ("i am running some tests", "Nice! Feel free to test me with casual chat, trivia, or quick questions."),
        ("interesting", "Right? What part caught your attention most?"),
        ("makes sense", "Glad that helped! Want to dig into anything else?"),
        ("what can you do", "I can have casual conversations, answer general questions, brainstorm ideas, and help explain everyday topics."),
    ]
    out = []
    for u, a in greets:
        out.append(fmt_dialogue([("user", u), ("assistant", a)]))
        u_cap = u[0].upper() + u[1:]
        if not u_cap.endswith(("?", "!", ".")):
            u_cap += "?" if u.split()[0].lower() in ("how", "what", "what's") else "!"
        out.append(fmt_dialogue([("user", u_cap), ("assistant", a)]))
    rng.shuffle(out)
    return out


def load_sources(raw_dir: Path, cache_dirs: list[Path], rng: random.Random) -> dict[str, list[str]]:
    paths = {k: ensure_raw_file(k, raw_dir, cache_dirs) for k in URLS}

    ev_greet_alts = [
        "Hi! How can I help you today?",
        "Hello! What is on your mind?",
        "Hey there! How is your day going?",
        "Hi there! What would you like to chat about?",
    ]

    def parse_everyday(p: Path, is_train: bool) -> list[str]:
        tbl = pq.read_table(p, columns=["messages"])
        docs = []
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
                c = clean_text(m.get("content", ""), trim_chars=600)
                if not is_clean_turn(c, min_len=2, max_len=650):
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
                    turns = turns[2:]
                else:
                    turns[0] = ("user", vary_user_prompt(turns[0][1], rng))
                    turns[1] = ("assistant", ev_greet_alts[idx % len(ev_greet_alts)])
            elif is_train:
                turns[0] = ("user", vary_user_prompt(turns[0][1], rng))
            docs.append(fmt_dialogue(turns))
        return docs

    def parse_magpie(p: Path, is_train: bool, want_cats: set[str]) -> tuple[list[str], list[str]]:
        """Returns (general_chat_docs, factual_qa_docs)."""
        tbl = pq.read_table(p, columns=["messages", "category"])
        convs = tbl["messages"].to_pylist()
        cats = tbl["category"].to_pylist()
        chat_docs, qa_docs = [], []
        for msgs, cat in zip(convs, cats):
            if cat not in want_cats or not isinstance(msgs, list) or len(msgs) < 2:
                continue
            turns = []
            ok = True
            for m in msgs[:6]:  # Keep compact <= 3-exchange conversations
                r = m.get("role", "")
                if r not in ("user", "assistant"):
                    ok = False
                    break
                c = clean_text(m.get("content", ""), trim_chars=600)
                if not is_clean_turn(c, min_len=4, max_len=650):
                    ok = False
                    break
                turns.append((r, c))
            while turns and turns[-1][0] != "assistant":
                turns.pop()
            if not (ok and len(turns) >= 2 and turns[0][0] == "user"):
                continue
            if is_train:
                turns[0] = ("user", vary_user_prompt(turns[0][1], rng))
            doc = fmt_dialogue(turns)
            if cat == "information-seeking":
                qa_docs.append(doc)
            else:
                chat_docs.append(doc)
        return chat_docs, qa_docs

    def parse_oasst(p: Path) -> list[str]:
        docs = []
        with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    tree = json.loads(line)
                except Exception:
                    continue
                node = tree.get("prompt")
                if not isinstance(node, dict) or node.get("lang") != "en":
                    continue
                turns = []
                ok = True
                while isinstance(node, dict) and len(turns) < 6:
                    role = "user" if node.get("role") == "prompter" else "assistant"
                    c = clean_text(node.get("text", ""), trim_chars=600)
                    if not is_clean_turn(c, min_len=3, max_len=650):
                        ok = False
                        break
                    turns.append((role, c))
                    reps = node.get("replies") or []
                    en_reps = [r for r in reps if isinstance(r, dict) and r.get("lang") == "en"]
                    if not en_reps:
                        break
                    en_reps.sort(key=lambda r: (r.get("rank") if r.get("rank") is not None else 99))
                    node = en_reps[0]
                while turns and turns[-1][0] != "assistant":
                    turns.pop()
                if ok and len(turns) >= 2 and turns[0][0] == "user":
                    turns[0] = ("user", vary_user_prompt(turns[0][1], rng))
                    docs.append(fmt_dialogue(turns))
        return docs

    def parse_dolly(p: Path) -> tuple[list[str], list[str]]:
        chat_docs, qa_docs = [], []
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                cat = rec.get("category", "")
                if rec.get("context", "").strip():
                    continue  # Skip context-paste reading comprehension
                u = clean_text(rec.get("instruction", ""), trim_chars=300)
                a = clean_text(rec.get("response", ""), trim_chars=600)
                if not (is_clean_turn(u, min_len=6, max_len=320) and is_clean_turn(a, min_len=8, max_len=650)):
                    continue
                doc = fmt_dialogue([("user", vary_user_prompt(u, rng)), ("assistant", a)])
                if cat in ("open_qa", "general_qa"):
                    qa_docs.append(doc)
                elif cat in ("brainstorming", "creative_writing"):
                    chat_docs.append(doc)
        return chat_docs, qa_docs

    ev_tr = parse_everyday(paths["everyday_train.parquet"], is_train=True)
    ev_te = parse_everyday(paths["everyday_test.parquet"], is_train=False)
    oasst = parse_oasst(paths["oasst1_trees.jsonl.gz"])
    rng.shuffle(oasst)
    oasst_val, oasst_tr = oasst[:400], oasst[400:]

    dolly_chat, dolly_qa = parse_dolly(paths["dolly_15k.jsonl"])
    rng.shuffle(dolly_chat)
    rng.shuffle(dolly_qa)
    dolly_val, dolly_qa_tr = dolly_qa[:400], dolly_qa[400:]

    m0_chat, m0_qa = parse_magpie(paths["smol_magpie_0.parquet"], is_train=True, want_cats=MAGPIE_CHAT_CATS)
    m1_chat, m1_qa = parse_magpie(paths["smol_magpie_1.parquet"], is_train=True, want_cats=MAGPIE_CHAT_CATS)
    mt_chat, mt_qa = parse_magpie(paths["smol_magpie_test.parquet"], is_train=False, want_cats=MAGPIE_CHAT_CATS)

    print(
        f"  [loaded] everyday={len(ev_tr)}/{len(ev_te)} oasst={len(oasst_tr)}/{len(oasst_val)} "
        f"dolly_qa={len(dolly_qa_tr)}/{len(dolly_val)} magpie_chat={len(m0_chat)+len(m1_chat)}/{len(mt_chat)} "
        f"magpie_qa={len(m0_qa)+len(m1_qa)}/{len(mt_qa)}",
        flush=True,
    )

    return {
        "ev_tr": ev_tr,
        "ev_te": ev_te,
        "oasst_tr": oasst_tr,
        "oasst_val": oasst_val,
        "dolly_chat": dolly_chat,
        "dolly_qa_tr": dolly_qa_tr,
        "dolly_val": dolly_val,
        "mag_chat_tr": m0_chat + m1_chat,
        "mag_qa_tr": m0_qa + m1_qa,
        "mag_chat_te": mt_chat,
        "mag_qa_te": mt_qa,
    }


def train_spm_2048(docs: list[str], out_dir: Path, rng: random.Random) -> spm.SentencePieceProcessor:
    sample_path = out_dir / "_spm_sample.txt"
    sample = list(docs)
    rng.shuffle(sample)
    total_bytes = 0
    with open(sample_path, "w", encoding="utf-8") as f:
        for d in sample:
            # Strip special tokens so SPM doesn't learn fragments of <|user|>
            clean = d.replace("<|user|>", "").replace("<|assistant|>", "").replace("<|end|>", "")
            f.write(clean.strip() + "\n")
            total_bytes += len(clean)
            if total_bytes >= 12_000_000:
                break

    prefix = str(out_dir / "spm_chat2048")
    spm.SentencePieceTrainer.train(
        input=str(sample_path),
        model_prefix=prefix,
        model_type="bpe",
        vocab_size=V_SIZE,
        byte_fallback=True,
        split_digits=True,
        normalization_rule_name="identity",
        character_coverage=1.0,
        unk_id=ID_UNK,
        bos_id=-1,
        eos_id=-1,
        pad_id=-1,
        user_defined_symbols=["<|user|>", "<|assistant|>", "<|end|>"],
        max_sentence_length=4096,
        input_sentence_size=120000,
        shuffle_input_sentence=True,
        num_threads=4,
    )
    sample_path.unlink(missing_ok=True)
    sp = spm.SentencePieceProcessor()
    sp.load(prefix + ".model")
    assert sp.get_piece_size() == V_SIZE
    assert sp.piece_to_id("<|user|>") == ID_USER
    assert sp.piece_to_id("<|assistant|>") == ID_ASST
    assert sp.piece_to_id("<|end|>") == ID_END
    return sp


def write_vocab_and_bytes(sp: spm.SentencePieceProcessor, out_dir: Path) -> np.ndarray:
    tok_bytes = np.ones(V_SIZE, dtype=np.uint8)
    lines = []
    for i in range(V_SIZE):
        piece = sp.id_to_piece(i)
        if i in (ID_UNK, ID_USER, ID_ASST, ID_END):
            blen = 1
        elif piece.startswith("<0x") and piece.endswith(">"):
            blen = 1
        else:
            decoded = piece.replace("\u2581", " ")
            blen = max(1, min(255, len(decoded.encode("utf-8"))))
        tok_bytes[i] = blen
        safe = piece.replace("\n", "<nl>").replace("\r", "<cr>")
        lines.append(safe)
    (out_dir / "vocab.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    tok_bytes.tofile(out_dir / "tok_bytes.u8")
    return tok_bytes


def encode_dialogue(sp: spm.SentencePieceProcessor, doc: str) -> list[int]:
    """Encode '<|user|> ... <|assistant|> ... <|end|>' structurally with zero phantom space tokens."""
    ids: list[int] = []
    # Split on special markers cleanly while preserving exact turn boundaries
    parts = re.split(r"(<\|user\|>|<\|assistant\|>|<\|end\|>)", doc)
    for p in parts:
        if p == "<|user|>":
            ids.append(ID_USER)
        elif p == "<|assistant|>":
            ids.append(ID_ASST)
        elif p == "<|end|>":
            ids.append(ID_END)
        else:
            txt = p.strip()
            if txt:
                ids.extend(sp.encode(txt, out_type=int))
    if not ids or ids[-1] != ID_END:
        ids.append(ID_END)
    return ids


def encode_stream(
    sp: spm.SentencePieceProcessor,
    docs: list[str],
    target_tokens: int,
    rng: random.Random,
    allow_repeat: bool = True,
) -> np.ndarray:
    buf: list[int] = []
    pool = list(docs)
    if not pool:
        raise RuntimeError("Empty document pool!")
    passes = 0
    while len(buf) < target_tokens:
        rng.shuffle(pool)
        passes += 1
        for d in pool:
            buf.extend(encode_dialogue(sp, d))
            if len(buf) >= target_tokens:
                break
        if not allow_repeat:
            break
    arr = np.array(buf[:target_tokens], dtype=np.uint16)
    print(f"    encoded {len(arr):,} tokens ({passes} pass(es) over {len(pool):,} docs)", flush=True)
    return arr


def save_split(prefix: Path, arr: np.ndarray, tok_bytes: np.ndarray, save_bytes: bool = False) -> None:
    arr.tofile(str(prefix) + ".u16")
    if save_bytes:
        b = tok_bytes[arr]
        b.tofile(str(prefix) + "_bytes.u8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--raw-dir", default="raw_data")
    ap.add_argument("--train-tokens", type=int, default=20_000_000)
    ap.add_argument("--val-tokens", type=int, default=200_000)
    ap.add_argument("--cont-tokens", type=int, default=2_000_000)
    ap.add_argument("--cont-val-tokens", type=int, default=80_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    raw_dir = Path(args.raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_dirs = [
        Path("../alien-chat/data/raw"),
        Path("/home/antigravity/Setarip2014/Tsetlin-LM/alien-chat/data/raw"),
    ]

    print(f"[prep_chat_1m] Building pure-chat V={V_SIZE} corpus ({args.train_tokens:,} train tok) ...", flush=True)
    src = load_sources(raw_dir, cache_dirs, rng)
    greets = build_neutral_greetings(rng)

    # Main training mix: clean everyday chat + natural human oasst1 + practical Q&A (zero story/fiction workshop slop)
    main_train_docs = (
        src["ev_tr"] * 6
        + greets * 40
        + src["oasst_tr"] * 2
        + src["dolly_qa_tr"] * 2
        + src["mag_chat_tr"]
        + src["mag_qa_tr"]
    )
    main_val_docs = src["ev_te"] * 2 + src["oasst_val"] + src["dolly_val"] + src["mag_chat_te"] + src["mag_qa_te"]

    print("  [spm] Training lossless byte-fallback V=2048 BPE tokenizer ...", flush=True)
    sp = train_spm_2048(main_train_docs, out_dir, rng)
    tok_bytes = write_vocab_and_bytes(sp, out_dir)

    print("  [encode] Main chat train & held-out val ...", flush=True)
    tr_arr = encode_stream(sp, main_train_docs, args.train_tokens, rng, allow_repeat=True)
    va_arr = encode_stream(sp, main_val_docs, args.val_tokens, rng, allow_repeat=False)
    save_split(out_dir / "train_chat", tr_arr, tok_bytes, save_bytes=False)
    save_split(out_dir / "val_chat", va_arr, tok_bytes, save_bytes=True)

    # Disjoint Continual Learning Track:
    #   Domain A = Everyday Casual Chat (everyday-conversations + conversational oasst1 + non-QA magpie)
    #   Domain B = Factual Knowledge Q&A (dolly open/general QA + information-seeking magpie)
    domA_tr_docs = src["ev_tr"] * 3 + greets * 15 + src["oasst_tr"] + src["mag_chat_tr"]
    domA_va_docs = src["ev_te"] * 2 + src["oasst_val"] + src["mag_chat_te"]
    domB_tr_docs = src["dolly_qa_tr"] * 2 + src["mag_qa_tr"]
    domB_va_docs = src["dolly_val"] * 2 + src["mag_qa_te"]

    print("  [encode] Continual Domain A (Everyday Chat) & Domain B (Factual Q&A) ...", flush=True)
    da_tr = encode_stream(sp, domA_tr_docs, args.cont_tokens, rng, allow_repeat=True)
    da_va = encode_stream(sp, domA_va_docs, args.cont_val_tokens, rng, allow_repeat=False)
    db_tr = encode_stream(sp, domB_tr_docs, args.cont_tokens, rng, allow_repeat=True)
    db_va = encode_stream(sp, domB_va_docs, args.cont_val_tokens, rng, allow_repeat=False)

    save_split(out_dir / "cont_domA_train", da_tr, tok_bytes, save_bytes=False)
    save_split(out_dir / "cont_domA_val", da_va, tok_bytes, save_bytes=True)
    save_split(out_dir / "cont_domB_train", db_tr, tok_bytes, save_bytes=False)
    save_split(out_dir / "cont_domB_val", db_va, tok_bytes, save_bytes=True)

    # Quick sanity stats
    mean_bpt = float(tok_bytes[va_arr].mean())
    meta = {
        "V": V_SIZE,
        "special_ids": {"unk": ID_UNK, "user": ID_USER, "assistant": ID_ASST, "end": ID_END},
        "train_tokens": int(len(tr_arr)),
        "val_tokens": int(len(va_arr)),
        "val_bytes": int(tok_bytes[va_arr].sum()),
        "mean_bytes_per_tok": round(mean_bpt, 4),
        "cont_domA_train_tokens": int(len(da_tr)),
        "cont_domA_val_tokens": int(len(da_va)),
        "cont_domB_train_tokens": int(len(db_tr)),
        "cont_domB_val_tokens": int(len(db_va)),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[prep_chat_1m] Done in {meta['elapsed_sec']:.1f}s | val={len(va_arr):,} tok ({meta['val_bytes']:,} B, {mean_bpt:.2f} B/tok)", flush=True)


if __name__ == "__main__":
    main()
