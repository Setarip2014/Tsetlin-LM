#!/usr/bin/env python3
"""
prep_chat_corpus.py — Build the 50M-token V=8192 English + Chat + Reasoning corpus
for Alien-Chat (hd_tm_chat + alien_chat), plus deterministic pure-integer artifacts:
  - spm_chat8192.model / .vocab
  - bpe8192_codec.bin      (pure-integer BPE encode/decode table for 0-FP C99)
  - semfreq_tree_chat8192.bin (balanced depth-13 SemFreq binary tree)
  - tok_rank_chat8192.u16  (frequency rank map for balanced MoE bucket striping)
  - morph_chat8192.bin     (dynamic morphology table for vocab-agnostic StreamEntityBB)
  - train_chat50m.u16      (50,000,000 shuffled balanced multi-domain tokens)
  - val_mix.u16 + val_{chat,edu,story,reason}.u16 (zero-leakage held-out Val splits)
  - data_meta.json         (exact counts, hashes, per-domain Unigram/Bigram BPB floors)
"""

from __future__ import annotations

import gzip
import json
import math
import random
import re
import struct
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm

CHAT_DIR = Path(__file__).resolve().parent
DATA_DIR = CHAT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

V = 8192
DEPTH = 13
TARGET_TRAIN_TOKENS = 50_000_000
VAL_PER_DOMAIN = 50_000

# Special user-defined symbols (IDs 3, 4, 5, 6 after 0=<unk>, 1=<s>, 2=</s>)
U_TOK = "<|user|>"
T_TOK = "<|thought|>"
A_TOK = "<|assistant|>"
E_TOK = "<|end|>"
SPECIAL_CHAT_SYMS = [U_TOK, T_TOK, A_TOK, E_TOK]

# Morphological flag bits (exact match with hd-tm/stream_bb_dyn.h)
TF_STARTS_WORD = 1 << 0
TF_BARE_SPACE  = 1 << 1
TF_CAP_SP      = 1 << 2
TF_CAP_RAW     = 1 << 3
TF_ALPHA_CONT  = 1 << 4
TF_PUNCT       = 1 << 5
TF_SENT_END    = 1 << 6
TF_QUOTE       = 1 << 7
TF_KNOWN_NAME  = 1 << 8
TF_NONNAME_CAP = 1 << 9
TF_FEM_CUE     = 1 << 10
TF_MASC_CUE    = 1 << 11
TF_PLUR_CUE    = 1 << 12
TF_FEM_PRON    = 1 << 13
TF_MASC_PRON   = 1 << 14
TF_PLUR_PRON   = 1 << 15
TF_ROLE_NOUN   = 1 << 16
TF_STOP_NOUN   = 1 << 17
TF_FULL_WORD   = 1 << 18

SPECIAL_PIECES = [
    "\u2581a", "\u2581an", "\u2581the", "\u2581The", "\u2581and", "\u2581to",
    "\u2581with", "\u2581said", "\u2581asked", "\u2581named", "\u2581who", "\u2581that",
    ".", ",", '"', "!", "?",
    "\u2581She", "\u2581He", "\u2581They", "\u2581she", "\u2581he",
    "\u2581her", "\u2581his", "\u2581him", "\u2581their", "\u2581them", "\u2581they",
    "\u2581called", "\u2581end", "\u2581Once", "\u2581upon",
]
assert len(SPECIAL_PIECES) == 32

NONNAME_CAPS = {
    "Once", "One", "The", "They", "Then", "There", "This", "That", "These", "Those",
    "When", "Where", "What", "Who", "Why", "While", "With", "Without", "Within",
    "After", "Before", "Soon", "Suddenly", "Finally", "Now", "Next", "Later", "Today",
    "Tomorrow", "Yesterday", "Every", "Everyone", "Everybody", "Everything", "All",
    "Some", "Someone", "Somebody", "Something", "Many", "Most", "More", "Much", "No",
    "Not", "Never", "Nothing", "Nobody", "None", "Yes", "Yeah", "Oh", "Ah", "Uh",
    "Hey", "Hi", "Hello", "Goodbye", "Bye", "Please", "Thank", "Thanks", "Sorry",
    "Excuse", "Well", "Look", "Come", "Go", "Stop", "Wait", "Help", "Let", "Lets",
    "Don", "Do", "Did", "Does", "Can", "Could", "Will", "Would", "Should", "May",
    "Might", "Must", "Have", "Has", "Had", "Are", "Is", "Was", "Were", "Be", "Being",
    "It", "Its", "He", "She", "His", "Her", "Him", "We", "Us", "Our", "You", "Your",
    "My", "Me", "I", "In", "On", "At", "To", "For", "From", "By", "Of", "As", "But",
    "And", "Or", "So", "If", "Because", "Since", "Although", "Though", "However",
    "Still", "Just", "Only", "Even", "Also", "Too", "Very", "Really", "Always",
    "Sometimes", "Often", "Here", "How", "Good", "Great", "Big", "Little", "Small",
    "Old", "New", "Happy", "Sad", "Fun", "Time", "Day", "Night", "Morning", "Evening",
    "Spring", "Summer", "Autumn", "Fall", "Winter", "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday", "Christmas", "Easter", "Halloween",
    "Birthday", "Mom", "Mommy", "Mother", "Dad", "Daddy", "Father", "Grandma",
    "Grandpa", "Sister", "Brother", "Baby", "Doctor", "Teacher", "King", "Queen",
    "Princess", "Prince", "Bear", "Cat", "Dog", "Bird", "Bunny", "Duck", "Frog",
    "Fox", "Owl", "Mouse", "Pig", "Cow", "Horse", "Sheep", "Goat", "Lion", "Tiger",
    "Elephant", "Monkey", "Turtle", "Fish", "Whale", "Shark", "Dragon", "Monster",
    "Robot", "Fairy", "Wizard", "Witch", "Pirate", "Knight", "Giant", "Elf",
    "Wow", "Yay", "Oops", "Ouch", "Hurray", "Hooray", "Aha", "Hmm", "Shh", "Brr",
    "First", "Second", "Third", "Last", "Each", "Both", "Either", "Neither", "Other",
    "Another", "Such", "Into", "Onto", "Over", "Under", "Above", "Below", "Between",
    "Through", "During", "Until", "Toward", "Towards", "Around", "Near", "Far",
    "Up", "Down", "Out", "Off", "Away", "Back", "Inside", "Outside", "Along",
    "Across", "Behind", "Beside", "Beyond", "Despite", "Except", "Instead",
    "Maybe", "Perhaps", "Sure", "Okay", "Ok", "Right", "Left", "True", "False",
    "Watch", "Listen", "Remember", "Forget", "Think", "Know", "See", "Try", "Take",
    "Give", "Make", "Keep", "Find", "Put", "Tell", "Ask", "Say", "Run", "Jump",
    "Play", "Eat", "Drink", "Sleep", "Wake", "Open", "Close", "Hold", "Pull", "Push",
    "Stay", "Leave", "Start", "Begin", "End", "Finish", "Ready", "Steady", "Set",
    "Careful", "English", "Science", "History", "Earth", "Water", "World", "Human",
    "Step", "Answer", "Question", "Summary", "Note", "Example", "Result", "Conclusion",
    "Introduction", "Overview", "Reason", "Fact", "Facts", "Rule", "Plan", "Goal",
}

FEM_WORDS = {
    "she", "her", "hers", "herself", "girl", "mom", "mommy", "mother", "mama",
    "grandma", "grandmother", "sister", "aunt", "woman", "lady", "queen",
    "princess", "daughter", "wife", "niece", "witch", "fairy", "waitress",
    "actress", "hen", "cow", "mare", "girlfriend",
    "Lily", "Mia", "Lucy", "Anna", "Emma", "Sara", "Sarah", "Sue", "Amy",
    "Ella", "Eva", "May", "Maya", "Zoe", "Zoey", "Chloe", "Grace", "Hannah",
    "Kate", "Katie", "Molly", "Nora", "Olivia", "Ruby", "Sophie", "Sophia",
    "Bella", "Daisy", "Rosie", "Rose", "Alice", "Clara", "Emily", "Jane",
    "Jenny", "Jill", "Julia", "Laura", "Lilly", "Lola", "Maggie", "Mary",
    "Megan", "Nina", "Penny", "Polly", "Rachel", "Roxy", "Sally", "Stella",
    "Tessa", "Tina", "Wendy", "Mila", "Aria", "Layla", "Ellie", "Abby",
    "Elena", "Diana", "Fiona", "Helena", "Iris", "Jade", "Klara", "Lina",
    "Maren", "Nadia", "Opal", "Petra", "Quinn", "Rhea", "Sonia", "Talia",
    "Uma", "Vera", "Wren", "Yara", "Zara", "Claire", "Helen", "Lisa", "Marie",
}

MASC_WORDS = {
    "he", "him", "his", "himself", "boy", "dad", "daddy", "father", "papa",
    "grandpa", "grandfather", "brother", "uncle", "man", "gentleman", "king",
    "prince", "son", "husband", "nephew", "wizard", "knight", "waiter",
    "actor", "rooster", "bull", "boyfriend",
    "Tim", "Timmy", "Tom", "Tommy", "Sam", "Sammy", "Ben", "Benny", "Max",
    "Jack", "Bob", "Bobby", "Billy", "Bill", "Charlie", "Dan", "Danny",
    "David", "Eddie", "Fred", "Freddy", "George", "Harry", "Henry", "Jake",
    "James", "Jim", "Jimmy", "Joe", "Joey", "John", "Johnny", "Leo", "Liam",
    "Lucas", "Luke", "Mark", "Matt", "Mike", "Mikey", "Nick", "Noah", "Oliver",
    "Oscar", "Owen", "Paul", "Pete", "Peter", "Ricky", "Rob", "Ryan", "Spot",
    "Ted", "Teddy", "Toby", "Tony", "Will", "Alex", "Andy", "Carl", "Frank",
    "Marcus", "Arthur", "Bruno", "Caleb", "Dorian", "Elias", "Felix", "Gideon",
    "Hugo", "Ivan", "Jasper", "Kieran", "Lucian", "Mateo", "Nolan", "Orin",
    "Pavel", "Roman", "Silas", "Theo", "Victor", "Walter", "Xavier", "Yusuf",
}

ROLE_NOUNS = {
    "girl", "boy", "mom", "mommy", "mother", "dad", "daddy", "father",
    "grandma", "grandpa", "sister", "brother", "baby", "child", "kid", "friend",
    "teacher", "doctor", "nurse", "king", "queen", "princess", "prince",
    "man", "woman", "lady", "farmer", "baker", "chef", "captain", "pirate",
    "knight", "wizard", "witch", "fairy", "giant", "elf", "monster", "robot",
    "dragon", "unicorn", "mermaid", "alien", "ghost", "clown", "hero",
    "dog", "puppy", "cat", "kitten", "kitty", "bird", "duck", "duckling",
    "bunny", "rabbit", "bear", "teddy", "fox", "wolf", "owl", "mouse", "rat",
    "squirrel", "frog", "toad", "turtle", "fish", "whale", "shark", "dolphin",
    "pig", "piggy", "cow", "horse", "pony", "sheep", "lamb", "goat", "chicken",
    "hen", "rooster", "chick", "lion", "tiger", "elephant", "monkey", "giraffe",
    "zebra", "penguin", "panda", "koala", "deer", "bee", "butterfly", "bug",
    "spider", "ant", "snail", "worm", "snake", "lizard", "dinosaur", "dino",
    "pet", "animal", "creature", "student", "scientist", "explorer", "traveler",
    "guard", "merchant", "builder", "artist", "writer", "singer", "pilot",
    "engineer", "programmer", "researcher", "person", "people", "user", "assistant",
}

SKIP_ROLE_WORDS = {
    "day", "time", "way", "thing", "place", "lot", "bit", "part", "kind",
    "idea", "story", "game", "fun", "work", "play", "help", "look", "smile",
    "laugh", "cry", "hug", "kiss", "nap", "walk", "run", "jump", "ride",
    "trip", "party", "picnic", "surprise", "secret", "wish", "dream", "plan",
    "problem", "mess", "noise", "sound", "voice", "song", "music", "dance",
    "picture", "book", "page", "letter", "word", "name", "number", "color",
    "shape", "size", "side", "top", "bottom", "end", "start", "middle",
    "morning", "afternoon", "evening", "night", "week", "month", "year",
    "sun", "moon", "star", "sky", "cloud", "rain", "snow", "wind", "storm",
    "water", "air", "fire", "ice", "mud", "sand", "dirt", "grass", "leaf",
    "tree", "flower", "plant", "rock", "stone", "stick", "wood", "park",
    "yard", "garden", "forest", "woods", "hill", "mountain", "river", "lake",
    "pond", "pool", "beach", "ocean", "sea", "island", "field", "farm",
    "zoo", "school", "store", "shop", "town", "city", "street", "road", "path",
    "house", "home", "room", "bedroom", "kitchen", "bathroom", "door", "window",
    "wall", "floor", "roof", "bed", "chair", "table", "couch", "desk", "shelf",
    "box", "bag", "basket", "bucket", "cup", "bowl", "plate", "spoon", "fork",
    "food", "snack", "lunch", "dinner", "breakfast", "cake", "cookie", "pie",
    "bread", "milk", "juice", "tea", "apple", "banana", "berry", "carrot",
    "candy", "treat", "toy", "ball", "doll", "block", "car", "truck", "train",
    "bus", "bike", "boat", "plane", "kite", "swing", "slide", "hat", "coat",
    "shirt", "dress", "shoe", "sock", "blanket", "pillow", "towel", "soap",
    "key", "ring", "coin", "gift", "present", "balloon", "rope", "paper",
    "pencil", "pen", "note", "card", "phone", "clock", "bell", "light", "lamp",
    "hand", "foot", "head", "face", "eye", "ear", "nose", "mouth", "hair",
    "arm", "leg", "tail", "wing", "paw", "heart", "mind", "life", "world",
    "question", "answer", "fact", "rule", "step", "reason", "example", "goal",
}

KNOWN_NAMES = (
    {w for w in FEM_WORDS if w[0].isupper()}
    | {w for w in MASC_WORDS if w[0].isupper()}
)

_TRANS_ASCII = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u00a0": " ",
    "\u2022": "-", "\t": " ", "\r": "",
})
_NON_PRINT = re.compile(r"[^\n\x20-\x7e]")
_MULTI_NL = re.compile(r"\n{3,}")
_MULTI_SP = re.compile(r"[ ]{2,}")


def clean_text(s: str) -> str:
    if not s:
        return ""
    s = s.translate(_TRANS_ASCII)
    s = _NON_PRINT.sub("", s)
    s = _MULTI_NL.sub("\n\n", s)
    s = _MULTI_SP.sub(" ", s)
    return s.strip()


def is_clean_english(s: str, min_len: int = 20, max_len: int = 2800) -> bool:
    if len(s) < min_len or len(s) > max_len:
        return False
    if "```" in s or "\\frac" in s or "\\begin{" in s or "http://" in s or "https://" in s:
        return False
    # Reject control-token spoofing
    if "<|" in s or "|>" in s or "<s>" in s or "</s>" in s:
        return False
    alpha = sum(1 for c in s if c.isalpha())
    if alpha < len(s) * 0.55:
        return False
    return True


def download_file(url: str, dest: Path, max_bytes: int | None = None) -> Path:
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"  [cache] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest
    print(f"  [fetch] {url} -> {dest.name} ...", flush=True)
    headers = {"User-Agent": "Mozilla/5.0"}
    if max_bytes is not None:
        headers["Range"] = f"bytes=0-{max_bytes - 1}"
    req = urllib.request.Request(url, headers=headers)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        got = 0
        while True:
            buf = r.read(1 << 20)
            if not buf:
                break
            f.write(buf)
            got += len(buf)
            if max_bytes is not None and got >= max_bytes:
                break
    tmp.replace(dest)
    print(f"  [done ] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
    return dest


def fmt_dialogue(turns: list[tuple[str, str]]) -> str:
    parts = []
    for role, text in turns:
        if role == "user":
            parts.append(f"{U_TOK}{text}\n")
        elif role == "thought":
            parts.append(f"{T_TOK}{text}\n")
        elif role == "assistant":
            parts.append(f"{A_TOK}{text}{E_TOK}\n")
    return "".join(parts).strip()


def load_chat_docs() -> tuple[list[str], list[str]]:
    """Load everyday-conversations + dolly-15k + oasst1 + smol-magpie-ultra."""
    ev_tr_p = download_file(
        "https://huggingface.co/datasets/HuggingFaceTB/smoltalk/resolve/main/data/everyday-conversations/train-00000-of-00001.parquet",
        RAW_DIR / "everyday_train.parquet",
    )
    ev_te_p = download_file(
        "https://huggingface.co/datasets/HuggingFaceTB/smoltalk/resolve/main/data/everyday-conversations/test-00000-of-00001.parquet",
        RAW_DIR / "everyday_test.parquet",
    )
    dolly_p = download_file(
        "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl",
        RAW_DIR / "dolly_15k.jsonl",
    )
    oasst_p = download_file(
        "https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/2023-04-12_oasst_ready.trees.jsonl.gz",
        RAW_DIR / "oasst1_trees.jsonl.gz",
    )
    mag_tr_p = download_file(
        "https://huggingface.co/datasets/HuggingFaceTB/smoltalk/resolve/main/data/smol-magpie-ultra/train-00000-of-00006.parquet",
        RAW_DIR / "smol_magpie_0.parquet",
    )
    mag_te_p = download_file(
        "https://huggingface.co/datasets/HuggingFaceTB/smoltalk/resolve/main/data/smol-magpie-ultra/test-00000-of-00001.parquet",
        RAW_DIR / "smol_magpie_test.parquet",
    )

    train_docs: list[str] = []
    val_docs: list[str] = []

    def parse_smoltalk_parquet(path: Path, max_docs: int) -> list[str]:
        tbl = pq.read_table(path, columns=["messages"])
        out = []
        for msgs in tbl["messages"].to_pylist():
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
                c = clean_text(m.get("content", ""))
                if not is_clean_english(c, min_len=2, max_len=1400):
                    ok = False
                    break
                turns.append((r, c))
                total_c += len(c)
                if total_c > 2600:
                    break
            if ok and len(turns) >= 2 and turns[0][0] == "user" and turns[-1][0] == "assistant":
                out.append(fmt_dialogue(turns))
                if len(out) >= max_docs:
                    break
        return out

    ev_tr = parse_smoltalk_parquet(ev_tr_p, 10000)
    ev_te = parse_smoltalk_parquet(ev_te_p, 2000)
    # Upsample crisp everyday greetings/multi-turn chats 4x so casual chat is fluent
    train_docs.extend(ev_tr * 4)
    val_docs.extend(ev_te)
    print(f"  [chat] everyday: {len(ev_tr)} tr (x4), {len(ev_te)} val", flush=True)

    # Dolly-15k
    dolly_all = []
    with open(dolly_p, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            obj = json.loads(line)
            ins = clean_text(obj.get("instruction", ""))
            ctx = clean_text(obj.get("context", ""))
            rsp = clean_text(obj.get("response", ""))
            u = f"{ins}\nContext: {ctx}" if ctx else ins
            if is_clean_english(u, 8, 1400) and is_clean_english(rsp, 8, 1600):
                dolly_all.append(fmt_dialogue([("user", u), ("assistant", rsp)]))
    train_docs.extend(dolly_all[:-500])
    val_docs.extend(dolly_all[-500:])
    print(f"  [chat] dolly: {len(dolly_all) - 500} tr, 500 val", flush=True)

    # OpenAssistant oasst1 English trees (walk top-ranked linear threads)
    oasst_all = []
    with gzip.open(oasst_p, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            obj = json.loads(line)
            root = obj.get("prompt")
            if not root or root.get("lang") != "en" or root.get("deleted"):
                continue
            # Extract best linear path
            turns = []
            cur = root
            total_c = 0
            ok = True
            while cur is not None:
                if cur.get("lang") != "en" or cur.get("deleted"):
                    break
                role = "user" if cur.get("role") == "prompter" else "assistant"
                txt = clean_text(cur.get("text", ""))
                if not is_clean_english(txt, 5, 1400):
                    ok = False
                    break
                turns.append((role, txt))
                total_c += len(txt)
                if total_c > 2600:
                    break
                reps = [r for r in (cur.get("replies") or []) if r.get("lang") == "en" and not r.get("deleted")]
                if not reps:
                    break
                reps.sort(key=lambda r: (r.get("rank") is None, r.get("rank", 99)))
                cur = reps[0]
            while turns and turns[-1][0] != "assistant":
                turns.pop()
            if ok and len(turns) >= 2 and turns[0][0] == "user":
                oasst_all.append(fmt_dialogue(turns))
    train_docs.extend(oasst_all[:-400])
    val_docs.extend(oasst_all[-400:])
    print(f"  [chat] oasst1: {len(oasst_all) - 400} tr, 400 val", flush=True)

    # Smol-Magpie-Ultra concise high-quality English dialogues
    mag_tr = parse_smoltalk_parquet(mag_tr_p, 48000)
    mag_te = parse_smoltalk_parquet(mag_te_p, 800)
    train_docs.extend(mag_tr)
    val_docs.extend(mag_te)
    print(f"  [chat] smol-magpie: {len(mag_tr)} tr, {len(mag_te)} val", flush=True)
    return train_docs, val_docs


def load_edu_docs() -> tuple[list[str], list[str]]:
    """Load Cosmopedia-100k clean educational articles + Q&A snippets."""
    cosmo_p = download_file(
        "https://huggingface.co/datasets/HuggingFaceTB/cosmopedia-100k/resolve/main/data/train-00000-of-00002.parquet",
        RAW_DIR / "cosmopedia_0.parquet",
    )
    tbl = pq.read_table(cosmo_p, columns=["text", "audience", "format"])
    texts = tbl["text"].to_pylist()
    docs = []
    for t in texts:
        c = clean_text(t)
        if not c or "<|" in c or "```" in c or "\\frac" in c:
            continue
        # Split long articles into coherent <= 1800-char paragraph chunks
        paras = [p.strip() for p in c.split("\n\n") if len(p.strip()) >= 40]
        cur = []
        clen = 0
        for p in paras:
            if clen + len(p) > 1800 and cur:
                chunk = "\n\n".join(cur)
                if is_clean_english(chunk, 80, 2200):
                    docs.append(chunk)
                cur = [p]
                clen = len(p)
            else:
                cur.append(p)
                clen += len(p) + 2
        if cur:
            chunk = "\n\n".join(cur)
            if is_clean_english(chunk, 80, 2200):
                docs.append(chunk)
        if len(docs) >= 65000:
            break
    print(f"  [edu ] cosmopedia chunks: {len(docs) - 600} tr, 600 val", flush=True)
    return docs[:-600], docs[-600:]


def load_story_docs() -> tuple[list[str], list[str]]:
    """Fetch 55MB slice of TinyStoriesV2-GPT4-train + 3MB of TinyStories-valid."""
    tr_p = download_file(
        "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt",
        RAW_DIR / "tinystories_v2_55m.txt",
        max_bytes=55_000_000,
    )
    va_p = download_file(
        "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt",
        RAW_DIR / "tinystories_val_3m.txt",
        max_bytes=3_000_000,
    )

    def split_stories(path: Path) -> list[str]:
        raw = path.read_text(encoding="utf-8", errors="ignore")
        parts = raw.split("<|endoftext|>")
        if len(parts) > 1:
            parts = parts[:-1]  # drop partial tail story from range slice
        out = []
        for p in parts:
            s = clean_text(p)
            if is_clean_english(s, 60, 2600):
                out.append(s)
        return out

    tr = split_stories(tr_p)
    va = split_stories(va_p)
    print(f"  [stry] tinystories: {len(tr)} tr, {len(va)} val", flush=True)
    return tr, va


def generate_reasoning_docs(n_train: int, n_val: int) -> tuple[list[str], list[str]]:
    """
    Deterministic English multi-hop spatial, defeasible retraction, key-vault planning,
    and conversational identity/arithmetic traces using STRICTLY DISJOINT train vs val entities.
    """
    rng = random.Random(20260401)

    tr_people = [
        "Alice", "Bob", "Clara", "David", "Emma", "Frank", "Grace", "Henry",
        "Iris", "Jack", "Kate", "Liam", "Maya", "Noah", "Olivia", "Paul",
        "Quinn", "Rose", "Sam", "Tina", "Uma", "Victor", "Wendy", "Owen",
        "Nora", "Leo", "Ruby", "Luke", "Hannah", "Peter", "Sarah", "Max",
    ]
    va_people = [
        "Marcus", "Elena", "Dorian", "Nadia", "Gideon", "Talia", "Silas", "Vera",
        "Kieran", "Maren", "Caleb", "Sonia", "Lucian", "Petra", "Orin", "Yara",
    ]

    tr_places = [
        "hall", "kitchen", "garden", "attic", "cellar", "library", "study",
        "porch", "barn", "tower", "vault", "chapel", "gallery", "office",
        "workshop", "greenhouse", "pantry", "balcony", "lobby", "plaza",
    ]
    va_places = [
        "courtyard", "observatory", "belfry", "cloister", "sanctum", "terrace",
        "conservatory", "rotunda", "atrium", "crypt", "pavilion", "citadel",
    ]

    tr_items = [
        "red key", "blue key", "brass key", "silver coin", "gold ring",
        "lantern", "compass", "scroll", "emerald", "ruby", "map", "diary",
        "medallion", "flute", "mirror", "watch", "crystal", "badge",
    ]
    va_items = [
        "obsidian key", "amber key", "ivory seal", "sapphire", "astrolabe",
        "chalice", "relic", "signet", "prism", "amulet",
    ]

    identity_pairs = [
        ("Who are you?", "I am Alien-TM, a pure-integer Tsetlin language model. I run using discrete Boolean clauses, an Entity Blackboard, and a relational logic engine with zero floating-point math and zero backpropagation."),
        ("How do you work?", "Instead of floating-point matrix multiplications and backpropagation, I learn propositional IF-AND-NOT clauses via local Tsetlin automata updates, route contexts through Bitwise MoE buckets, and check consistency with a discrete Boolean Blackboard."),
        ("Do you use floating point numbers?", "No. Every parameter, probability lookup, and reasoning tick in my C99 engine uses pure integer arithmetic and bitwise operations, with zero floating-point CPU instructions."),
        ("What can you help me with?", "I can chat in plain English, tell grounded stories that keep track of characters and pronouns, answer general knowledge questions, and solve multi-hop spatial, reachability, and key-unlocking logic puzzles."),
        ("Hello!", "Hello! I am Alien-TM, a pure-integer Tsetlin assistant. What would you like to talk about or figure out today?"),
        ("Hi there!", "Hi! How can I help you today?"),
        ("Good morning!", "Good morning! Hope your day is going well. What is on your mind?"),
        ("Thanks for your help!", "You are very welcome! Let me know if you have another question."),
    ]

    def make_one(people: list[str], places: list[str], items: list[str], is_val: bool) -> str:
        kind = rng.randrange(100)
        if kind < 4 and not is_val:
            u, a = rng.choice(identity_pairs)
            return fmt_dialogue([("user", u), ("assistant", a)])

        if kind < 36:
            # Multi-hop spatial transitivity (NorthOf / EastOf / TallerThan)
            k = rng.randint(3, 6)
            nodes = rng.sample(places, k)
            rel_mode = rng.choice(["north", "east"])
            phrase = "is north of" if rel_mode == "north" else "is east of"
            sents = [f"The {nodes[i]} {phrase} the {nodes[i+1]}." for i in range(k - 1)]
            # Optional distractor
            if rng.random() < 0.5:
                p = rng.choice(people)
                sents.insert(rng.randint(0, len(sents)), f"{p} walked quietly through the {nodes[rng.randrange(k)]}.")
            rng.shuffle(sents)
            if rng.random() < 0.5:
                i = rng.randint(0, k - 3)
                j = rng.randint(i + 2, k - 1)
                q = f"Is the {nodes[i]} {rel_mode} of the {nodes[j]}?"
                chain = " -> ".join(nodes[i:j + 1])
                th = f"Chain ({rel_mode}): {chain}. Since {nodes[i]} precedes {nodes[j]} in the chain, the relation holds."
                ans = f"Yes, the {nodes[i]} {phrase} the {nodes[j]} (via {' -> '.join(nodes[i:j+1])})."
            else:
                j = rng.randint(0, k - 3)
                i = rng.randint(j + 2, k - 1)
                q = f"Is the {nodes[i]} {rel_mode} of the {nodes[j]}?"
                chain = " -> ".join(nodes[j:i + 1])
                th = f"Chain ({rel_mode}): {chain}. That goes from {nodes[j]} to {nodes[i]}, so the reverse does not hold."
                ans = f"No, the {nodes[i]} is not {rel_mode} of the {nodes[j]}; in fact, the {nodes[j]} {phrase} the {nodes[i]}."
            return fmt_dialogue([("user", " ".join(sents) + " " + q), ("thought", th), ("assistant", ans)])

        if kind < 68:
            # Defeasible possession & location tracking with give / drop / move retractions
            p1, p2 = rng.sample(people, 2)
            r1, r2, r3 = rng.sample(places, 3)
            it = rng.choice(items)
            story = [
                f"{p1} was in the {r1} holding the {it}.",
                f"{p2} waited in the {r2}.",
            ]
            holder = p1
            item_loc = r1
            steps = [f"Start: {p1} has {it} at {r1}."]
            act = rng.randrange(3)
            if act == 0:
                story.append(f"{p1} walked to the {r2} and gave the {it} to {p2}.")
                holder = p2
                item_loc = r2
                steps.append(f"Retract {p1} carries {it}; now {p2} carries {it} at {r2}.")
                if rng.random() < 0.6:
                    story.append(f"Then {p2} went to the {r3} and dropped it there.")
                    holder = "nobody"
                    item_loc = r3
                    steps.append(f"Retract {p2} carries {it}; {it} is now loose in {r3}.")
            elif act == 1:
                story.append(f"{p1} dropped the {it} in the {r1} and went to the {r3}.")
                holder = "nobody"
                item_loc = r1
                steps.append(f"{p1} moved to {r3}, leaving {it} behind in {r1}.")
            else:
                story.append(f"{p1} carried the {it} from the {r1} to the {r3}.")
                holder = p1
                item_loc = r3
                steps.append(f"{p1} moved to {r3} still carrying {it}.")
            if rng.random() < 0.5:
                q = f"Where is the {it} now?"
                ans = f"The {it} is in the {item_loc}." + (f" {holder} is carrying it." if holder != "nobody" else " Nobody is carrying it.")
            else:
                q = f"Who has the {it} now?"
                ans = f"{holder} has the {it} in the {item_loc}." if holder != "nobody" else f"Nobody is carrying the {it}; it was left in the {item_loc}."
            return fmt_dialogue([("user", " ".join(story) + " " + q), ("thought", " ".join(steps)), ("assistant", ans)])

        if kind < 88:
            # Reachability & locked door / key-unlocking micro-plan
            p = rng.choice(people)
            r1, r2, r3, r4 = rng.sample(places, 4)
            key = rng.choice([x for x in items if "key" in x] or items)
            treasure = rng.choice([x for x in items if "key" not in x] or items)
            locked = rng.random() < 0.65
            has_key_loc = rng.choice([r1, r2])
            story = [
                f"{p} is in the {r1}.",
                f"There is a door from the {r1} to the {r2}, and from the {r2} to the {r3}.",
                f"The {key} is in the {has_key_loc}.",
                f"The {treasure} is inside the {r3}.",
            ]
            if locked:
                story.append(f"The door between the {r2} and the {r3} is locked and requires the {key}.")
                if has_key_loc == r1:
                    th = f"Goal: get {treasure} in {r3}. {r2}->{r3} is locked (needs {key} at {r1}). Plan: take {key}, move {r2}, unlock {r3}, move {r3}, take {treasure}."
                    ans = f"To get the {treasure}: pick up the {key} in the {r1}, go to the {r2}, unlock the door to the {r3}, enter the {r3}, and pick up the {treasure}."
                else:
                    th = f"Goal: get {treasure} in {r3}. {key} is in {r2}. Plan: move {r2}, take {key}, unlock {r3}, move {r3}, take {treasure}."
                    ans = f"To get the {treasure}: go to the {r2}, pick up the {key}, unlock the door to the {r3}, enter the {r3}, and pick up the {treasure}."
            else:
                story.append(f"The door from the {r2} to the {r3} is open, while the {r4} is collapsed.")
                th = f"Path {r1} -> {r2} -> {r3} is open and passable. No key needed."
                ans = f"The {r3} is directly reachable. Go from the {r1} to the {r2}, enter the {r3}, and pick up the {treasure}."
            q = f"How can {p} get the {treasure}?"
            return fmt_dialogue([("user", " ".join(story) + " " + q), ("thought", th), ("assistant", ans)])

        # Concise integer arithmetic / comparison
        a = rng.randint(2, 95)
        b = rng.randint(2, 45)
        op = rng.choice(["+", "-", "*"])
        if op == "+":
            res = a + b
            q = f"What is {a} plus {b}?"
            th = f"Add {a} and {b}: {a} + {b} = {res}."
            ans = f"{a} plus {b} equals {res}."
        elif op == "-":
            if a < b:
                a, b = b, a
            res = a - b
            q = f"What is {a} minus {b}?"
            th = f"Subtract {b} from {a}: {a} - {b} = {res}."
            ans = f"{a} minus {b} equals {res}."
        else:
            a2 = rng.randint(2, 15)
            b2 = rng.randint(2, 15)
            res = a2 * b2
            q = f"What is {a2} times {b2}?"
            th = f"Multiply {a2} by {b2}: {a2} * {b2} = {res}."
            ans = f"{a2} times {b2} equals {res}."
        return fmt_dialogue([("user", q), ("thought", th), ("assistant", ans)])

    tr = [make_one(tr_people, tr_places, tr_items, False) for _ in range(n_train)]
    va = [make_one(va_people, va_places, va_items, True) for _ in range(n_val)]
    print(f"  [reas] synthetic reasoning (disjoint OOD val): {len(tr)} tr, {len(va)} val", flush=True)
    return tr, va


def train_or_load_spm(sample_docs: list[str], prefix: Path) -> spm.SentencePieceProcessor:
    model_file = Path(f"{prefix}.model")
    if not model_file.exists():
        sample_txt = RAW_DIR / "spm_chat_sample.txt"
        acc, total = [], 0
        for s in sample_docs:
            # Strip special tokens from SPM training sample so SPM doesn't merge pieces across them
            s_clean = s
            for sym in SPECIAL_CHAT_SYMS:
                s_clean = s_clean.replace(sym, " ")
            acc.append(s_clean)
            total += len(s_clean) + 1
            if total >= 16_000_000:
                break
        sample_txt.write_text("\n".join(acc) + "\n", encoding="utf-8")
        print(f"[spm] Training SentencePiece BPE V={V} on {total / 1e6:.1f} MB sample -> {model_file} ...", flush=True)
        spm.SentencePieceTrainer.train(
            input=str(sample_txt),
            model_prefix=str(prefix),
            vocab_size=V,
            model_type="bpe",
            character_coverage=1.0,
            byte_fallback=True,
            normalization_rule_name="identity",
            add_dummy_prefix=True,
            split_digits=True,
            allow_whitespace_only_pieces=True,
            user_defined_symbols=SPECIAL_CHAT_SYMS,
            unk_id=0,
            bos_id=1,
            eos_id=2,
            pad_id=-1,
            minloglevel=2,
            num_threads=4,
        )
    sp = spm.SentencePieceProcessor()
    sp.load(str(model_file))
    assert sp.get_piece_size() == V, f"Expected {V}, got {sp.get_piece_size()}"
    for idx, sym in enumerate(SPECIAL_CHAT_SYMS, start=3):
        assert sp.piece_to_id(sym) == idx, f"Expected {sym} at id {idx}, got {sp.piece_to_id(sym)}"
    print(f"[spm] Loaded {model_file} (V={V}, user={sp.piece_to_id(U_TOK)}, thought={sp.piece_to_id(T_TOK)}, asst={sp.piece_to_id(A_TOK)}, end={sp.piece_to_id(E_TOK)})", flush=True)
    return sp


def export_bpe_codec_bin(sp: spm.SentencePieceProcessor, out_path: Path) -> dict:
    """
    Export a 100% pure-integer BPE codec binary table (bpe8192_codec.bin) for C99 (0 FP):
      Header: uint32 magic=0x42504538, uint32 V, uint32 bos_id, uint32 eos_id,
              uint32 user_id, uint32 thought_id, uint32 asst_id, uint32 end_id,
              uint32 byte_base_id (first <0x00> token id), uint32 pool_bytes
      Tables: int32  score_q[V]       (integer BPE merge priority; higher = merge earlier)
              uint32 piece_off[V]     (byte offset in UTF-8 piece pool)
              uint16 piece_len[V]     (byte length of piece in UTF-8)
              uint8  piece_type[V]    (0=normal, 1=control/unk/bos/eos, 2=user_defined, 3=byte)
              uint8  pool[pool_bytes] (raw UTF-8 piece strings, NUL-terminated)
    """
    byte_base = sp.piece_to_id("<0x00>")
    assert byte_base >= 0 and sp.id_to_piece(byte_base) == "<0x00>", f"Missing <0x00> byte fallback! got {byte_base}"
    for b in range(256):
        assert sp.id_to_piece(byte_base + b) == f"<0x{b:02X}>", f"Non-contiguous byte token at {b}"

    scores_i32 = np.zeros(V, dtype=np.int32)
    piece_off = np.zeros(V, dtype=np.uint32)
    piece_len = np.zeros(V, dtype=np.uint16)
    piece_type = np.zeros(V, dtype=np.uint8)
    pool = bytearray()

    for tid in range(V):
        p = sp.id_to_piece(tid)
        if tid <= 2:
            ptype = 1
            sc = -1_000_000_000
        elif tid in (3, 4, 5, 6):
            ptype = 2
            sc = 1_000_000_000
        elif byte_base <= tid < byte_base + 256:
            ptype = 3
            sc = -500_000_000
            p = bytes([tid - byte_base]).decode("latin1")
        else:
            ptype = 0
            # SentencePiece BPE scores are negative integer merge ranks (-0, -1, -2, ...).
            # Multiply by 1000 and round to exact int32 so ordering is 100% lossless with 0 FP in C!
            sc = int(round(sp.get_score(tid) * 1000.0))

        b_str = bytes([tid - byte_base]) if ptype == 3 else p.encode("utf-8")
        piece_off[tid] = len(pool)
        piece_len[tid] = len(b_str)
        piece_type[tid] = ptype
        scores_i32[tid] = sc
        pool.extend(b_str)
        pool.append(0)

    with open(out_path, "wb") as f:
        f.write(struct.pack(
            "<IIIIIIIIII",
            0x42504538, V, sp.bos_id(), sp.eos_id(),
            sp.piece_to_id(U_TOK), sp.piece_to_id(T_TOK),
            sp.piece_to_id(A_TOK), sp.piece_to_id(E_TOK),
            byte_base, len(pool),
        ))
        f.write(scores_i32.tobytes())
        f.write(piece_off.tobytes())
        f.write(piece_len.tobytes())
        f.write(piece_type.tobytes())
        f.write(bytes(pool))

    return {"codec_bytes": out_path.stat().st_size, "byte_base_id": byte_base, "pool_bytes": len(pool)}


def encode_docs_capped(sp: spm.SentencePieceProcessor, docs: list[str], target_toks: int) -> tuple[np.ndarray, int, int]:
    eos_id = sp.eos_id()
    bos_id = sp.bos_id()
    ids: list[int] = []
    tot_bytes = 0
    n_docs = 0
    for s in docs:
        toks = sp.encode(s, out_type=int)
        if not toks:
            continue
        ids.append(bos_id)
        ids.extend(toks)
        ids.append(eos_id)
        tot_bytes += len(s.encode("utf-8")) + 2
        n_docs += 1
        if len(ids) >= target_toks:
            break
    if len(ids) > target_toks:
        # Trim proportionally to exact target_toks while computing exact UTF-8 byte count
        ids = ids[:target_toks]
        tot_bytes = len(sp.decode([t for t in ids if t not in (bos_id, eos_id)]).encode("utf-8")) + 2 * ids.count(eos_id)
    return np.asarray(ids, dtype=np.uint16), tot_bytes, n_docs


def fnv1a_u16(seq: list[int]) -> int:
    h = 14695981039346656037
    mask = (1 << 64) - 1
    for x in seq:
        h = ((h ^ (x & 0xFF)) * 1099511628211) & mask
        h = ((h ^ ((x >> 8) & 0xFF)) * 1099511628211) & mask
    return h


def build_semfreq_tree_fast(train_ids: np.ndarray, out_path: Path) -> dict:
    counts = np.bincount(train_ids, minlength=V).astype(np.float64)
    # Sample 4M tokens uniformly across the shuffled 50M corpus for balanced PPMI
    stride = max(1, len(train_ids) // 4_000_000)
    sub = train_ids[::stride][:4_000_000].astype(np.int64)

    rows_l, cols_l, vals_l = [], [], []
    for lag in (1, 2):
        w_lag = 1.0 / float(lag)
        a, b = sub[:-lag], sub[lag:]
        k1 = a * V + b
        u1, c1 = np.unique(k1, return_counts=True)
        rows_l.append(u1 // V)
        cols_l.append(u1 % V)
        vals_l.append(c1.astype(np.float64) * w_lag)
        rows_l.append(u1 % V)
        cols_l.append(u1 // V)
        vals_l.append(c1.astype(np.float64) * w_lag)

    all_r = np.concatenate(rows_l)
    all_c = np.concatenate(cols_l)
    all_v = np.concatenate(vals_l)
    flat_k = all_r * V + all_c
    order = np.argsort(flat_k)
    flat_k = flat_k[order]
    all_v = all_v[order]
    uniq_mask = np.empty(len(flat_k), dtype=bool)
    uniq_mask[0] = True
    uniq_mask[1:] = flat_k[1:] != flat_k[:-1]
    starts = np.nonzero(uniq_mask)[0]
    uk = flat_k[starts]
    uv = np.add.reduceat(all_v, starts)
    ur = uk // V
    uc = uk % V

    tot = float(uv.sum()) + 1e-9
    row_s = np.bincount(ur, weights=uv, minlength=V) + 1e-9
    col_s = np.bincount(uc, weights=uv, minlength=V) + 1e-9
    pmi = np.log((uv * tot) / (row_s[ur] * col_s[uc]) + 1e-12)
    pos = pmi > 0.0
    pr, pc, pv = ur[pos], uc[pos], pmi[pos]

    def matmul_ppmi(X: np.ndarray) -> np.ndarray:
        Y = np.zeros((V, X.shape[1]), dtype=np.float64)
        for j in range(X.shape[1]):
            Y[:, j] = np.bincount(pr, weights=pv * X[pc, j], minlength=V)
        return Y

    rng = np.random.default_rng(42)
    Q, _ = np.linalg.qr(matmul_ppmi(rng.standard_normal((V, 32))))
    for _ in range(2):
        Q, _ = np.linalg.qr(matmul_ppmi(Q))
    B = Q.T @ matmul_ppmi(Q)
    eigvals, eigvecs = np.linalg.eigh(B)
    idx_top = np.argsort(np.abs(eigvals))[::-1][:16]
    emb = (Q @ eigvecs[:, idx_top]) * np.sqrt(np.maximum(np.abs(eigvals[idx_top]), 1e-12))[None, :]
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)

    w = counts + 1.0
    child_l: list[int] = []
    child_r: list[int] = []

    def pc1_proj(idxs: np.ndarray) -> np.ndarray:
        X = emb[idxs]
        wt = w[idxs]
        wt = wt / wt.sum()
        Xc = X - (X * wt[:, None]).sum(axis=0, keepdims=True)
        _, ev = np.linalg.eigh((Xc * wt[:, None]).T @ Xc)
        v = ev[:, -1]
        if v[np.argmax(np.abs(v))] < 0:
            v = -v
        return Xc @ v

    def rec(idxs: np.ndarray, d: int) -> int:
        n = len(idxs)
        if n == 1:
            return -(int(idxs[0]) + 1)
        nid = len(child_l)
        child_l.append(0)
        child_r.append(0)
        s = idxs[np.argsort(pc1_proj(idxs), kind="stable")]
        mid = n // 2
        if w[s[mid:]].sum() > w[s[:mid]].sum():
            s = s[::-1]
        child_l[nid] = rec(s[:mid], d + 1)
        child_r[nid] = rec(s[mid:], d + 1)
        return nid

    rec(np.arange(V, dtype=np.int32), 0)
    path_nodes = np.zeros((V, DEPTH), dtype=np.uint16)
    path_bits = np.zeros((V, DEPTH), dtype=np.uint8)

    def walk(u: int, d: int, pn: list[int], pb: list[int]) -> None:
        if u < 0:
            tok = -(u + 1)
            path_nodes[tok, :] = pn
            path_bits[tok, :] = pb
            return
        walk(child_l[u], d + 1, pn + [u], pb + [0])
        walk(child_r[u], d + 1, pn + [u], pb + [1])

    walk(0, 0, [], [])
    with open(out_path, "wb") as f:
        f.write(struct.pack("<III", 0x54524539, V, DEPTH))
        f.write(path_nodes.tobytes())
        f.write(path_bits.tobytes())
        f.write(np.asarray(child_l, dtype=np.int32).tobytes())
        f.write(np.asarray(child_r, dtype=np.int32).tobytes())

    root_l = float(w[path_bits[:, 0] == 0].sum() / w.sum())
    return {"root_left_mass": round(root_l, 4), "nodes": V - 1, "depth": DEPTH}


def build_tok_rank(train_ids: np.ndarray, out_path: Path) -> None:
    counts = np.bincount(train_ids, minlength=V)
    order = np.argsort(-counts, kind="stable")
    tok_rank = np.empty(V, dtype=np.uint16)
    for r, tok in enumerate(order):
        tok_rank[int(tok)] = r
    out_path.write_bytes(tok_rank.tobytes())


def build_morph_bin(sp: spm.SentencePieceProcessor, out_path: Path) -> dict:
    flags = np.zeros(V, dtype=np.uint32)
    single_names, single_roles = 0, 0
    for tid in range(V):
        if tid <= 6:
            continue
        p = sp.id_to_piece(tid)
        if p.startswith("<0x") and p.endswith(">"):
            continue
        f = 0
        has_sp = p.startswith("\u2581")
        body = p[1:] if has_sp else p
        if has_sp:
            f |= TF_STARTS_WORD
            if body == "":
                f |= TF_BARE_SPACE
            elif body[0].isupper() and body.isalpha():
                f |= TF_CAP_SP
        else:
            if len(body) > 0 and body.isalpha():
                f |= TF_CAP_RAW if body[0].isupper() else TF_ALPHA_CONT

        if body in (".", "!", "?"):
            f |= TF_PUNCT | TF_SENT_END
        elif body in (",", ";", ":", "-", "..."):
            f |= TF_PUNCT
        elif body in ('"', "'", "``", "''"):
            f |= TF_QUOTE

        if has_sp and body.isalpha() and len(body) >= 2:
            bl = body.lower()
            if body in KNOWN_NAMES:
                f |= TF_KNOWN_NAME | TF_FULL_WORD
                single_names += 1
            if body in NONNAME_CAPS:
                f |= TF_NONNAME_CAP | TF_FULL_WORD
            if bl in ("she", "her", "hers", "herself"):
                f |= TF_FEM_PRON | TF_FEM_CUE | TF_FULL_WORD
            if bl in ("he", "him", "his", "himself"):
                f |= TF_MASC_PRON | TF_MASC_CUE | TF_FULL_WORD
            if bl in ("they", "them", "their", "theirs", "themselves", "we", "us", "our"):
                f |= TF_PLUR_PRON | TF_PLUR_CUE | TF_FULL_WORD
            if body in FEM_WORDS or bl in FEM_WORDS:
                f |= TF_FEM_CUE
            if body in MASC_WORDS or bl in MASC_WORDS:
                f |= TF_MASC_CUE
            if bl in ROLE_NOUNS and not body[0].isupper():
                f |= TF_ROLE_NOUN | TF_FULL_WORD
                single_roles += 1
            if bl in SKIP_ROLE_WORDS:
                f |= TF_STOP_NOUN
            if len(body) >= 3:
                f |= TF_FULL_WORD
        flags[tid] = f

    sp_ids = np.full(32, -1, dtype=np.int32)
    for i, piece in enumerate(SPECIAL_PIECES):
        tid = sp.piece_to_id(piece)
        if tid != sp.unk_id() and sp.id_to_piece(tid) == piece:
            sp_ids[i] = tid

    def hash_words(words: set[str]) -> np.ndarray:
        hs = set()
        for w in words:
            toks = sp.encode(w, out_type=int)
            if toks:
                hs.add(fnv1a_u16(toks))
        return np.asarray(sorted(hs), dtype=np.uint64)

    h_non = hash_words(NONNAME_CAPS)
    h_fem = hash_words(FEM_WORDS)
    h_mas = hash_words(MASC_WORDS)
    h_skp = hash_words(SKIP_ROLE_WORDS)

    with open(out_path, "wb") as f:
        f.write(struct.pack("<IIIIIII", 0x4D525048, V, sp.eos_id(),
                            len(h_non), len(h_fem), len(h_mas), len(h_skp)))
        f.write(flags.tobytes())
        f.write(sp_ids.tobytes())
        f.write(h_non.tobytes())
        f.write(h_fem.tobytes())
        f.write(h_mas.tobytes())
        f.write(h_skp.tobytes())

    return {
        "single_tok_known_names": single_names,
        "single_tok_role_nouns": single_roles,
        "special_found": int((sp_ids >= 0).sum()),
        "morph_bytes": out_path.stat().st_size,
    }


def compute_baselines(train_ids: np.ndarray, val_ids: np.ndarray, val_bytes: int) -> dict:
    uni_cnt = np.bincount(train_ids, minlength=V).astype(np.float64) + 1.0
    uni_p = uni_cnt / uni_cnt.sum()
    tgt = val_ids[1:]
    uni_bpb = float(-np.log2(uni_p[tgt]).sum() / float(val_bytes))

    # Build sparse bigram table on first 12M tokens (fast & accurate)
    sub = train_ids[:min(len(train_ids), 12_000_000)]
    keys = sub[:-1].astype(np.uint32) * np.uint32(V) + sub[1:].astype(np.uint32)
    ukeys, ucnts = np.unique(keys, return_counts=True)
    row_sums = np.bincount(sub[:-1], minlength=V).astype(np.float64)
    bi_map = dict(zip(ukeys.tolist(), ucnts.tolist()))

    vprev = val_ids[:-1].astype(np.int64)
    vcurr = val_ids[1:].astype(np.int64)
    vkeys = (vprev * V + vcurr).tolist()
    vcnts = np.asarray([bi_map.get(k, 0) for k in vkeys], dtype=np.float64)
    vrows = row_sums[vprev]
    vuni = uni_p[vcurr]
    best_bi = 999.0
    for alpha in (0.5, 0.1, 0.05, 0.01):
        p = (vcnts + alpha * vuni * V) / (vrows + alpha * V)
        bpb = float(-np.log2(p).sum() / float(val_bytes))
        if bpb < best_bi:
            best_bi = bpb
    unif_bpb = float((DEPTH * len(tgt)) / float(val_bytes))
    return {
        "uniform_13bit_bpb": round(unif_bpb, 4),
        "unigram_bpb": round(uni_bpb, 4),
        "bigram_dirichlet_bpb": round(best_bi, 4),
        "avg_bytes_per_token": round(float(val_bytes / len(val_ids)), 3),
    }


def main() -> None:
    t0 = time.monotonic()
    print("=== 1. Fetching & Parsing Multi-Domain English + Chat + Reasoning Sources ===", flush=True)
    chat_tr, chat_va = load_chat_docs()
    edu_tr, edu_va = load_edu_docs()
    story_tr, story_va = load_story_docs()
    reas_tr, reas_va = generate_reasoning_docs(n_train=60000, n_val=800)

    rng = random.Random(42)
    rng.shuffle(chat_tr)
    rng.shuffle(edu_tr)
    rng.shuffle(story_tr)
    rng.shuffle(reas_tr)

    # Balanced SPM training sample across all 4 domains
    sample_docs = []
    for i in range(max(len(chat_tr), len(edu_tr), len(story_tr), len(reas_tr))):
        if i < len(chat_tr): sample_docs.append(chat_tr[i])
        if i < len(edu_tr): sample_docs.append(edu_tr[i])
        if i < len(story_tr): sample_docs.append(story_tr[i])
        if i < len(reas_tr): sample_docs.append(reas_tr[i])
        if len(sample_docs) >= 40000:
            break

    print("\n=== 2. Training / Loading SentencePiece BPE-8192 & Exporting Pure-Int Codec ===", flush=True)
    sp = train_or_load_spm(sample_docs, DATA_DIR / "spm_chat8192")
    codec_info = export_bpe_codec_bin(sp, DATA_DIR / "bpe8192_codec.bin")
    print("  codec:", codec_info, flush=True)

    print("\n=== 3. Tokenizing Balanced 50M-Token Train & 200K Held-Out Val Splits ===", flush=True)
    # Target token budgets per domain (sum = 50,000,000)
    budgets = [
        ("chat",   chat_tr,  chat_va,  18_000_000),
        ("edu",    edu_tr,   edu_va,   14_000_000),
        ("story",  story_tr, story_va, 12_000_000),
        ("reason", reas_tr,  reas_va,   6_000_000),
    ]
    # Encode per-domain documents into token blocks, then interleave/shuffle at document level
    eos_id, bos_id = sp.eos_id(), sp.bos_id()
    all_tr_doc_toks: list[list[int]] = []
    domain_stats = {}
    val_parts: dict[str, tuple[np.ndarray, int]] = {}

    for name, tr_list, va_list, budget in budgets:
        got_toks = 0
        got_bytes = 0
        got_docs = 0
        # Loop over list (recycling only if a source falls slightly short, never recycling val)
        idx = 0
        while got_toks < budget and len(tr_list) > 0:
            s = tr_list[idx % len(tr_list)]
            idx += 1
            toks = sp.encode(s, out_type=int)
            if not toks:
                continue
            seq = [bos_id] + toks + [eos_id]
            all_tr_doc_toks.append(seq)
            got_toks += len(seq)
            got_bytes += len(s.encode("utf-8")) + 2
            got_docs += 1

        va_arr, va_bytes, va_ndocs = encode_docs_capped(sp, va_list, VAL_PER_DOMAIN)
        (DATA_DIR / f"val_{name}.u16").write_bytes(va_arr.tobytes())
        val_parts[name] = (va_arr, va_bytes)
        domain_stats[name] = {
            "train_tokens_approx": got_toks,
            "train_bytes_approx": got_bytes,
            "train_docs": got_docs,
            "val_tokens": int(len(va_arr)),
            "val_bytes": int(va_bytes),
            "val_docs": va_ndocs,
        }
        print(f"  [{name:6s}] train={got_toks:,} toks ({got_docs:,} docs, {got_bytes/1e6:.1f} MB) | val={len(va_arr):,} toks ({va_bytes:,} B)", flush=True)

    # Shuffle documents across all 4 domains so every multi-core shard sees identical mix!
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
    (DATA_DIR / "train_chat50m.u16").write_bytes(flat_tr.tobytes())

    val_mix = np.concatenate([val_parts[k][0] for k in ("chat", "edu", "story", "reason")])
    val_mix_bytes = sum(val_parts[k][1] for k in ("chat", "edu", "story", "reason"))
    (DATA_DIR / "val_mix.u16").write_bytes(val_mix.tobytes())
    print(f"  [TOTAL ] train_chat50m.u16 = {len(flat_tr):,} toks | val_mix.u16 = {len(val_mix):,} toks ({val_mix_bytes:,} B)", flush=True)

    print("\n=== 4. Building SemFreq Depth-13 Tree, Token Ranks, Morph Table & Baselines ===", flush=True)
    tree_info = build_semfreq_tree_fast(flat_tr, DATA_DIR / "semfreq_tree_chat8192.bin")
    build_tok_rank(flat_tr, DATA_DIR / "tok_rank_chat8192.u16")
    morph_info = build_morph_bin(sp, DATA_DIR / "morph_chat8192.bin")

    baselines = {"mix": compute_baselines(flat_tr, val_mix, val_mix_bytes)}
    for name in ("chat", "edu", "story", "reason"):
        va_arr, va_b = val_parts[name]
        baselines[name] = compute_baselines(flat_tr, va_arr, va_b)
        print(f"  [floor {name:6s}] Unif={baselines[name]['uniform_13bit_bpb']:.4f} Uni={baselines[name]['unigram_bpb']:.4f} Bigram={baselines[name]['bigram_dirichlet_bpb']:.4f} ({baselines[name]['avg_bytes_per_token']:.2f} B/tok)", flush=True)
    print(f"  [floor mix   ] Unif={baselines['mix']['uniform_13bit_bpb']:.4f} Uni={baselines['mix']['unigram_bpb']:.4f} Bigram={baselines['mix']['bigram_dirichlet_bpb']:.4f} ({baselines['mix']['avg_bytes_per_token']:.2f} B/tok)", flush=True)

    meta = {
        "vocab_size": V,
        "depth": DEPTH,
        "train_tokens": int(len(flat_tr)),
        "val_mix_tokens": int(len(val_mix)),
        "val_mix_bytes": int(val_mix_bytes),
        "special_ids": {
            "unk": 0, "bos": 1, "eos": 2,
            "user": 3, "thought": 4, "assistant": 5, "end": 6,
            "byte_base": codec_info["byte_base_id"],
        },
        "codec": codec_info,
        "tree": tree_info,
        "morph": morph_info,
        "domains": domain_stats,
        "baselines": baselines,
        "build_seconds": round(time.monotonic() - t0, 1),
    }
    (DATA_DIR / "data_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE in {meta['build_seconds']}s -> {DATA_DIR / 'data_meta.json'}", flush=True)


if __name__ == "__main__":
    main()
