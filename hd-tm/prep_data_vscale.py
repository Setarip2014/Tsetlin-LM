#!/usr/bin/env python3
"""
prep_data_vscale.py — Prepare TinyStories BPE V=4096 (depth 12) and V=8192 (depth 13)
datasets + generalized SemFreq trees + token ranks + binary morphological tables
(plus binary morph table for existing V=512), using the EXACT SAME raw train/val
stories as V=512 for strict apples-to-apples cross-vocab BPB comparison.
"""

from __future__ import annotations

import json
import math
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sentencepiece as spm

HD_DIR = Path(__file__).resolve().parent
DATA512 = HD_DIR / "data"
RAW_TRAIN = DATA512 / "tinystories_train_raw.txt"
RAW_VAL = DATA512 / "tinystories_val_raw.txt"
META512 = DATA512 / "data_meta.json"

_NON_ASCII = re.compile(r"[^\n\x20-\x7e]")

# Morphological flag bits (exact match with alien-tm/bpe512_morph.h & stream_bb512.h)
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

# Special closed-class token slots in morph_v<V>.bin (32 int32s)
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
    "Careful", "Be", "Don't", "Can't", "Won't", "Isn't", "Aren't", "Wasn't", "Weren't",
    "It's", "That's", "There's", "Here's", "What's", "Who's", "Let's", "I'm", "You're",
    "We're", "They're", "He's", "She's", "I'll", "You'll", "We'll", "They'll",
    "I've", "You've", "We've", "They've", "I'd", "You'd", "He'd", "She'd",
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
    "pet", "animal", "creature", "birdie", "doggy", "doggie",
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
    "key", "ring", "coin", "gift", "present", "balloon", "stick", "rope",
    "brush", "paint", "crayon", "paper", "pencil", "pen", "note", "card",
    "phone", "clock", "bell", "light", "lamp", "fire", "smoke", "shadow",
    "hand", "foot", "head", "face", "eye", "ear", "nose", "mouth", "hair",
    "arm", "leg", "tail", "wing", "paw", "heart", "mind", "life", "world",
}

KNOWN_NAMES = {
    "Lily", "Tim", "Timmy", "Tom", "Tommy", "Sam", "Sammy", "Ben", "Benny",
    "Max", "Mia", "Lucy", "Anna", "Emma", "Sara", "Sarah", "Jack", "Sue",
    "Spot", "Amy", "Bob", "Billy", "Charlie", "Daisy", "Ella", "Emily",
    "Grace", "Hannah", "Henry", "Jake", "Jane", "Jenny", "Jill", "Joe",
    "John", "Kate", "Katie", "Leo", "Liam", "Lola", "Lucas", "Luke", "Mary",
    "Maya", "Molly", "Nick", "Noah", "Nora", "Oliver", "Olivia", "Oscar",
    "Owen", "Paul", "Penny", "Pete", "Peter", "Polly", "Rose", "Rosie",
    "Roxy", "Ruby", "Ryan", "Sally", "Sophie", "Sophia", "Stella", "Ted",
    "Teddy", "Toby", "Zoe", "Zoey", "Bella", "Chloe", "Alice", "Clara",
    "Dan", "Danny", "David", "Fred", "George", "Harry", "James", "Jim",
    "Jimmy", "Joey", "Johnny", "Laura", "Lilly", "Maggie", "Mark", "Matt",
    "May", "Megan", "Mike", "Mila", "Nina", "Rachel", "Tessa", "Tina",
    "Wendy", "Will", "Alex", "Andy", "Carl", "Eddie", "Eva", "Frank",
    "Abby", "Aria", "Ellie", "Layla", "Rob", "Tony", "Bill", "Bobby",
}


def fnv1a_u16(seq: list[int]) -> int:
    h = 14695981039346656037
    mask = (1 << 64) - 1
    for x in seq:
        h = ((h ^ (x & 0xFF)) * 1099511628211) & mask
        h = ((h ^ ((x >> 8) & 0xFF)) * 1099511628211) & mask
    return h


def parse_stories(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    parts = text.split("<|endoftext|>")
    if len(parts) > 1:
        parts = parts[:-1]
    stories = []
    for p in parts:
        s = _NON_ASCII.sub(" ", p).strip()
        if len(s) >= 20:
            stories.append(s)
    return stories


def train_or_load_spm(stories: list[str], prefix: Path, vocab_size: int) -> spm.SentencePieceProcessor:
    model_file = Path(f"{prefix}.model")
    if not model_file.exists():
        sample_txt = DATA512 / "spm_sample_vscale.txt"
        if not sample_txt.exists():
            acc, total = [], 0
            for s in stories:
                acc.append(s)
                total += len(s) + 1
                if total >= 6_000_000:
                    break
            sample_txt.write_text("\n".join(acc) + "\n", encoding="utf-8")
        print(f"[spm] Training SentencePiece BPE V={vocab_size} -> {model_file} ...")
        spm.SentencePieceTrainer.train(
            input=str(sample_txt),
            model_prefix=str(prefix),
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=1.0,
            byte_fallback=False,
            normalization_rule_name="identity",
            add_dummy_prefix=True,
            unk_id=0,
            bos_id=1,
            eos_id=2,
            pad_id=-1,
            minloglevel=2,
            num_threads=1,
        )
    sp = spm.SentencePieceProcessor()
    sp.load(str(model_file))
    assert sp.get_piece_size() == vocab_size, f"Expected {vocab_size}, got {sp.get_piece_size()}"
    return sp


def encode_exact_stories(sp: spm.SentencePieceProcessor, stories: list[str], n_stories: int) -> tuple[np.ndarray, int]:
    eos_id = sp.eos_id()
    ids: list[int] = []
    total_bytes = 0
    for s in stories[:n_stories]:
        toks = sp.encode(s, out_type=int)
        if not toks:
            continue
        ids.extend(toks)
        ids.append(eos_id)
        total_bytes += len(sp.decode(toks).encode("utf-8")) + 2
    return np.asarray(ids, dtype=np.uint16), total_bytes


def compute_baselines_sparse(train_ids: np.ndarray, val_ids: np.ndarray, val_bytes: int, V: int, depth: int) -> dict:
    uni_cnt = np.bincount(train_ids, minlength=V).astype(np.float64) + 1.0
    uni_p = uni_cnt / uni_cnt.sum()
    tgt = val_ids[1:]
    uni_bits = float(-np.log2(uni_p[tgt]).sum())
    uni_bpb = uni_bits / float(val_bytes)
    uni_bpt = uni_bits / float(len(tgt))

    # Sparse bigram counts
    keys = train_ids[:-1].astype(np.uint32) * np.uint32(V) + train_ids[1:].astype(np.uint32)
    ukeys, ucnts = np.unique(keys, return_counts=True)
    row_sums = np.bincount(train_ids[:-1], minlength=V).astype(np.float64)
    bi_map = dict(zip(ukeys.tolist(), ucnts.tolist()))

    vprev = val_ids[:-1].astype(np.int64)
    vcurr = val_ids[1:].astype(np.int64)
    vkeys = (vprev * V + vcurr).tolist()
    vcnts = np.asarray([bi_map.get(k, 0) for k in vkeys], dtype=np.float64)
    vrows = row_sums[vprev]
    vuni = uni_p[vcurr]

    best_bi_bpb = 999.0
    best_cfg = ""
    for alpha in (1.0, 0.5, 0.1, 0.05, 0.01):
        p = (vcnts + alpha * vuni * V) / (vrows + alpha * V)
        bpb = float(-np.log2(p).sum() / float(val_bytes))
        if bpb < best_bi_bpb:
            best_bi_bpb = bpb
            best_cfg = f"dirichlet_alpha={alpha}"

    p_lap = (vcnts + 1.0) / (vrows + float(V))
    bi_lap_bpb = float(-np.log2(p_lap).sum() / float(val_bytes))
    unif_bpb = float((depth * len(tgt)) / float(val_bytes))

    return {
        "unigram_bpb": uni_bpb,
        "unigram_bpt": uni_bpt,
        "bigram_dirichlet_bpb": best_bi_bpb,
        "bigram_dirichlet_cfg": best_cfg,
        "bigram_laplace_bpb": bi_lap_bpb,
        f"uniform_{depth}bit_bpb": unif_bpb,
        "avg_bytes_per_token": float(val_bytes / len(val_ids)),
    }


def build_semfreq_tree_fast(train_ids: np.ndarray, V: int, depth: int, out_path: Path) -> dict:
    """
    Build balanced exact-depth SemFreq binary tree over V = 2^depth leaves (V-1 internal nodes)
    using fast sparse randomized SVD on shifted PPMI co-occurrence (runs in <2s even for V=8192).
    """
    assert V == (1 << depth)
    counts = np.bincount(train_ids, minlength=V).astype(np.float64)
    sub = train_ids[: min(len(train_ids), 2_000_000)].astype(np.int64)

    # Sparse symmetric +-2 co-occurrence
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
    # Merge duplicates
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
    pr = ur[pos]
    pc = uc[pos]
    pv = pmi[pos]

    def matmul_ppmi(X: np.ndarray) -> np.ndarray:
        # Compute PPMI @ X using fast bincount/add.at per column
        k = X.shape[1]
        Y = np.zeros((V, k), dtype=np.float64)
        for j in range(k):
            Y[:, j] = np.bincount(pr, weights=pv * X[pc, j], minlength=V)
        return Y

    # Deterministic randomized SVD (k=16, oversample=16, 2 power steps)
    rng = np.random.default_rng(42)
    Omega = rng.standard_normal((V, 32))
    Y = matmul_ppmi(Omega)
    Q, _ = np.linalg.qr(Y)
    for _ in range(2):
        Y = matmul_ppmi(Q)
        Q, _ = np.linalg.qr(Y)
    # Symmetric PPMI -> B = Q^T @ PPMI @ Q
    AQ = matmul_ppmi(Q)
    B = Q.T @ AQ
    eigvals, eigvecs = np.linalg.eigh(B)
    idx_top = np.argsort(np.abs(eigvals))[::-1][:16]
    U16 = Q @ eigvecs[:, idx_top]
    S16 = np.abs(eigvals[idx_top])
    emb = U16 * np.sqrt(np.maximum(S16, 1e-12))[None, :]
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)

    w = counts + 1.0
    child_l: list[int] = []
    child_r: list[int] = []

    def pc1_proj(idxs: np.ndarray) -> np.ndarray:
        X = emb[idxs]
        wt = w[idxs]
        wt = wt / wt.sum()
        mu = (X * wt[:, None]).sum(axis=0, keepdims=True)
        Xc = X - mu
        cov = (Xc * wt[:, None]).T @ Xc
        _, ev = np.linalg.eigh(cov)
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
        proj = pc1_proj(idxs)
        s = idxs[np.argsort(proj, kind="stable")]
        mid = n // 2
        if w[s[mid:]].sum() > w[s[:mid]].sum():
            s = s[::-1]
        child_l[nid] = rec(s[:mid], d + 1)
        child_r[nid] = rec(s[mid:], d + 1)
        return nid

    rec(np.arange(V, dtype=np.int32), 0)
    assert len(child_l) == V - 1

    path_nodes = np.zeros((V, depth), dtype=np.uint16)
    path_bits = np.zeros((V, depth), dtype=np.uint8)

    def walk(u: int, d: int, pn: list[int], pb: list[int]) -> None:
        if u < 0:
            tok = -(u + 1)
            assert d == depth
            path_nodes[tok, :] = pn
            path_bits[tok, :] = pb
            return
        walk(child_l[u], d + 1, pn + [u], pb + [0])
        walk(child_r[u], d + 1, pn + [u], pb + [1])

    walk(0, 0, [], [])

    with open(out_path, "wb") as f:
        f.write(struct.pack("<III", 0x54524539, V, depth))
        f.write(path_nodes.tobytes())
        f.write(path_bits.tobytes())
        f.write(np.asarray(child_l, dtype=np.int32).tobytes())
        f.write(np.asarray(child_r, dtype=np.int32).tobytes())

    root_l = float(w[path_bits[:, 0] == 0].sum() / w.sum())
    return {"root_left_mass": round(root_l, 4), "nodes": V - 1, "depth": depth}


def build_tok_rank(train_ids: np.ndarray, V: int, out_path: Path) -> None:
    counts = np.bincount(train_ids, minlength=V)
    order = np.argsort(-counts, kind="stable")
    tok_rank = np.empty(V, dtype=np.uint16)
    for r, tok in enumerate(order):
        tok_rank[int(tok)] = r
    out_path.write_bytes(tok_rank.tobytes())


def build_morph_bin(sp: spm.SentencePieceProcessor, V: int, out_path: Path) -> dict:
    """
    Generate generalized pure-integer binary morph table morph_v<V>.bin:
      Header: uint32 magic=0x4D525048, uint32 V, uint32 eos_id,
              uint32 n_nonname, uint32 n_fem, uint32 n_masc, uint32 n_skiprole
      Body:   uint32 tok_flags[V]
              int32  sp_ids[32]
              uint64 nonname_hashes[n_nonname]  (sorted)
              uint64 fem_hashes[n_fem]          (sorted)
              uint64 masc_hashes[n_masc]        (sorted)
              uint64 skiprole_hashes[n_skiprole](sorted)
    """
    flags = np.zeros(V, dtype=np.uint32)
    single_names = 0
    single_roles = 0
    for tid in range(V):
        if tid <= 2:
            continue
        p = sp.id_to_piece(tid)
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
                if body[0].isupper():
                    f |= TF_CAP_RAW
                else:
                    f |= TF_ALPHA_CONT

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


def main() -> None:
    meta512 = json.loads(META512.read_text(encoding="utf-8"))
    n_train_stories = int(meta512["train_stories"])
    n_val_stories = int(meta512["val_stories"])

    print(f"[prep] Loading raw TinyStories ({n_train_stories} train stories, {n_val_stories} val stories)...")
    train_stories = parse_stories(RAW_TRAIN)
    val_stories = parse_stories(RAW_VAL)
    print(f"[prep] Parsed {len(train_stories)} train stories, {len(val_stories)} val stories.")

    # 1. Also build morph_v512.bin for existing V=512 data dir so v10_scale handles V=512 identically!
    sp512 = spm.SentencePieceProcessor(model_file=str(DATA512 / "spm_bpe512.model"))
    m512 = build_morph_bin(sp512, 512, DATA512 / "morph_v512.bin")
    print(f"[V=512 ] morph_v512.bin -> {m512}")

    # 2. Build V=4096 (depth 12) and V=8192 (depth 13)
    for V, depth in ((4096, 12), (8192, 13)):
        out_dir = HD_DIR / f"data_v{V}"
        out_dir.mkdir(parents=True, exist_ok=True)
        sp = train_or_load_spm(train_stories, out_dir / f"spm_bpe{V}", V)

        train_ids, train_bytes = encode_exact_stories(sp, train_stories, n_train_stories)
        val_ids, val_bytes = encode_exact_stories(sp, val_stories, n_val_stories)
        (out_dir / f"train_bpe{V}.u16").write_bytes(train_ids.tobytes())
        (out_dir / f"val_bpe{V}.u16").write_bytes(val_ids.tobytes())

        baselines = compute_baselines_sparse(train_ids, val_ids, val_bytes, V, depth)
        tree_info = build_semfreq_tree_fast(train_ids, V, depth, out_dir / f"semfreq_tree_v{V}.bin")
        build_tok_rank(train_ids, V, out_dir / f"tok_rank_v{V}.u16")
        morph_info = build_morph_bin(sp, V, out_dir / f"morph_v{V}.bin")

        meta = {
            "vocab_size": V,
            "tree_depth": depth,
            "train_tokens": int(len(train_ids)),
            "train_bytes": int(train_bytes),
            "val_tokens": int(len(val_ids)),
            "val_bytes": int(val_bytes),
            "train_stories": n_train_stories,
            "val_stories": n_val_stories,
            "eos_id": int(sp.eos_id()),
            "baselines": baselines,
            "tree": tree_info,
            "morph": morph_info,
        }
        (out_dir / "data_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(
            f"[V={V}] train_toks={len(train_ids):,} ({train_bytes:,}B) "
            f"val_toks={len(val_ids):,} ({val_bytes:,}B, {baselines['avg_bytes_per_token']:.2f} B/tok) | "
            f"Unigram={baselines['unigram_bpb']:.4f} Bigram={baselines['bigram_dirichlet_bpb']:.4f} "
            f"Unif{depth}b={baselines[f'uniform_{depth}bit_bpb']:.4f} | "
            f"names={morph_info['single_tok_known_names']} roles={morph_info['single_tok_role_nouns']} "
            f"rootL={tree_info['root_left_mass']:.3f}"
        )


if __name__ == "__main__":
    main()
