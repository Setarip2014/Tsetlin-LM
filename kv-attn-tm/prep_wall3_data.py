#!/usr/bin/env python3
"""
prep_wall3_data.py — Build strictly disjoint, zero-word-overlap Wall 3 datasets:
  Task 1: Zero-Overlap Long-Range Semantic Recall (200-450 toks at W=512, 800-1800 toks at W=2048)
  Task 2: Multi-Hop Associative Chaining (2-hop & 3-hop, 100+ toks between hops, 0% overlap)
  Task 3: Sequential Domain A -> B -> C Continual QA Retention (disjoint domains & prose registers)

Zero hardcoded shortcuts:
  - Uses ONLY real in-vocab words from concept-tm/data/vocab.txt (V=8192).
  - Embeds facts inside real TinyStories / Cosmopedia prose from dom_{A,B,C}_val.u16.
  - Strict Train Set A vs Held-Out Test Set B disjointness (0% shared content vocabulary).
  - Every fact-query pair has 0% content-word overlap.
  - Output binary format (.w3bin) is shared identically by kv_attn_tm.c and baseline_transformer.c.
"""

import array
import json
import os
import random
import struct

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONCEPT_DATA = os.path.join(ROOT, "concept-tm", "data")
OUT_DIR = os.path.join(ROOT, "kv-attn-tm", "data")
os.makedirs(OUT_DIR, exist_ok=True)

MAGIC_W3EP = 0x57334550  # "W3EP"
Q_MAX = 8

vocab = [l.strip() for l in open(os.path.join(CONCEPT_DATA, "vocab.txt"))]
w2i = {w: i for i, w in enumerate(vocab)}

def load_u16(path):
    arr = array.array("H")
    with open(path, "rb") as f:
        arr.frombytes(f.read())
    return list(arr)

prose_A = load_u16(os.path.join(CONCEPT_DATA, "dom_A_val.u16"))
prose_B = load_u16(os.path.join(CONCEPT_DATA, "dom_B_val.u16"))
prose_C = load_u16(os.path.join(CONCEPT_DATA, "dom_C_val.u16"))
prose_all = load_u16(os.path.join(CONCEPT_DATA, "val_words.u16"))

# Verify all words exist in vocab.txt
# Strict Train Set A vs Held-Out Test Set B synonym pairs (0% overlap!)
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

# Validate strict disjointness and vocab membership
words_A = set()
words_B = set()
for split, cats in SETS.items():
    for cname, pairs in cats.items():
        for a, b in pairs:
            assert a in w2i, f"Missing vocab word: {a}"
            assert b in w2i, f"Missing vocab word: {b}"
            if split == "A":
                words_A.add(a); words_A.add(b)
            else:
                words_B.add(a); words_B.add(b)
assert len(words_A & words_B) == 0, f"Leakage between A and B: {words_A & words_B}"

ALL_CONCEPT_IDS = {w2i[w] for w in (words_A | words_B)}

def tok_ids(words):
    out = []
    for w in words:
        assert w in w2i, f"Template word missing: {w}"
        out.append(w2i[w])
    return out

def sample_clean_prose(rng, pool, length, banned_ids):
    """Extract a real English prose span of exact length, skipping banned entity words."""
    n = len(pool)
    pos = rng.randint(0, n - length * 2 - 1)
    out = []
    # Also avoid placing <eos> inside nothing; keep natural <eos> boundaries
    while len(out) < length:
        w = pool[pos % n]
        pos += 1
        if w in banned_ids or w == 1:  # skip banned concept words and <unk>
            continue
        out.append(w)
    return out

def build_episode(rng, W, prose_pool, facts_with_target, qry_words, target_word, q_type, banned_ids, target_fact_idx, min_dist):
    """
    facts_with_target: list of token-id lists (each terminated by <eos>=0).
    Places ALL facts at uniformly randomized, non-overlapping positions inside
    [2 .. W - min_dist] (so target_fact has ZERO positional/order bias relative
    to competing distractor facts while guaranteeing >= min_dist tokens to query!),
    and fills all gaps with clean real English prose.
    """
    n_facts = len(facts_with_target)
    max_pos = max(40, W - min_dist - 10)
    # Shuffle placement order so target_fact is equally likely to be 1st, 2nd, 3rd, or 4th!
    order = list(range(n_facts))
    rng.shuffle(order)

    placements = [None] * n_facts
    used = []
    for fi in order:
        flen = len(facts_with_target[fi])
        # Competing facts all live in [2 .. max_pos] (last cross-template distractor may sit anywhere)
        hi = max_pos if fi < n_facts - 1 else (W - flen - 3)
        placed = False
        for _ in range(150):
            cand = rng.randint(2, max(3, hi))
            ok = True
            for a, b in used:
                if not (cand + flen + 2 <= a or cand >= b + 2):
                    ok = False
                    break
            if ok:
                placements[fi] = cand
                used.append((cand - 2, cand + flen + 2))
                placed = True
                break
        if not placed:
            return None

    # Fill entire W-token context with clean real prose, then splice facts with <eos> bookends
    ctx = sample_clean_prose(rng, prose_pool, W, banned_ids)
    target_pos = -1
    target_id = w2i[target_word]
    for fi, f_toks in enumerate(facts_with_target):
        p = placements[fi]
        if p > 0:
            ctx[p - 1] = 0  # <eos> before fact
        for k, tid in enumerate(f_toks):
            ctx[p + k] = tid
            if fi == target_fact_idx and tid == target_id and target_pos < 0:
                target_pos = p + k
        if p + len(f_toks) < W:
            ctx[p + len(f_toks)] = 0  # <eos> after fact

    assert target_pos >= 0, f"Target {target_word} not found in fact!"
    qry = tok_ids(qry_words)
    assert len(qry) <= Q_MAX
    # Verify ZERO content word overlap between target fact and query!
    fact_set = {t for t in facts_with_target[target_fact_idx] if t >= 21}
    qry_set = {t for t in qry if t >= 21}
    assert len(fact_set & qry_set) == 0, f"Content overlap! {[vocab[t] for t in (fact_set & qry_set)]}"

    return (ctx, qry, target_id, target_pos, q_type)


# ==============================================================================
# TASK 1: Zero-Overlap Long-Range Semantic Recall (6 diverse L/R relation types)
# ==============================================================================
# Every episode embeds 3 COMPETING IDENTICAL-TEMPLATE facts + 1 cross-template
# distractor fact (4 facts total) inside real English prose!
# This guarantees raw_hv cannot cheat via verb matching (raw_hv chance ~ 33.3%),
# surface_copy gets 0.0%, and ONLY genuine synonym concept matching + directional
# role binding can succeed!
def gen_task1_episode(rng, split, W, prose_pool, min_dist):
    S = SETS[split]
    def sample_pairs(cat, k):
        chosen = rng.sample(S[cat], k)
        return [(a, b) if rng.random() < 0.5 else (b, a) for a, b in chosen]

    ans = sample_pairs("animal", 3)
    pes = sample_pairs("person", 3)
    pls = sample_pairs("place", 3)
    obs = sample_pairs("object", 3)
    ves = sample_pairs("vehicle", 2)
    tes = sample_pairs("tech", 3)
    ats = sample_pairs("attr", 3)

    # 6 distinct templates covering Left-context targets AND Right-context targets:
    #   qtype 0 (LEFT  -> PLACE):  3x "the [AN] slept inside the [PL]"      | Q: "where was the [AN2]"        -> PL[0]
    #   qtype 1 (LEFT  -> PLACE):  3x "the [VE/AN] arrived beside the [PL]" | Q: "where did the [VE2] stop"   -> PL[0]
    #   qtype 2 (LEFT  -> OBJECT): 3x "the [PE] kept the [OB]"              | Q: "what did the [PE2] hold"    -> OB[0]
    #   qtype 3 (RIGHT -> PERSON): 3x "the [PE] carried the [OB]"           | Q: "who had the [OB2]"          -> PE[0]
    #   qtype 4 (LEFT  -> ATTR):   3x "the [PE] felt very [AT]"             | Q: "how was the [PE2] feeling"  -> AT[0]
    #   qtype 5 (LEFT  -> PERSON): 3x "the [TE] helped the [PE]"            | Q: "who used the [TE2]"         -> PE[0]
    q_type = rng.randint(0, 5)
    if q_type == 0:
        facts = [
            tok_ids(["the", ans[0][0], "slept", "inside", "the", pls[0][0]]),
            tok_ids(["the", ans[1][0], "slept", "inside", "the", pls[1][0]]),
            tok_ids(["the", ans[2][0], "slept", "inside", "the", pls[2][0]]),
            tok_ids(["the", pes[0][0], "kept", "the", obs[0][0]]),
        ]
        qry = ["where", "was", "the", ans[0][1]]
        tgt = pls[0][0]
    elif q_type == 1:
        facts = [
            tok_ids(["the", ves[0][0], "arrived", "beside", "the", pls[0][0]]),
            tok_ids(["the", ves[1][0], "arrived", "beside", "the", pls[1][0]]),
            tok_ids(["the", ans[0][0], "arrived", "beside", "the", pls[2][0]]),
            tok_ids(["the", tes[0][0], "helped", "the", pes[0][0]]),
        ]
        qry = ["where", "did", "the", ves[0][1], "stop"]
        tgt = pls[0][0]
    elif q_type == 2:
        facts = [
            tok_ids(["the", pes[0][0], "kept", "the", obs[0][0]]),
            tok_ids(["the", pes[1][0], "kept", "the", obs[1][0]]),
            tok_ids(["the", pes[2][0], "kept", "the", obs[2][0]]),
            tok_ids(["the", ans[0][0], "slept", "inside", "the", pls[0][0]]),
        ]
        qry = ["what", "did", "the", pes[0][1], "hold"]
        tgt = obs[0][0]
    elif q_type == 3:
        # RIGHT-context target! Answer PE[0] is to the LEFT of OB[0]!
        facts = [
            tok_ids(["the", pes[0][0], "carried", "the", obs[0][0]]),
            tok_ids(["the", pes[1][0], "carried", "the", obs[1][0]]),
            tok_ids(["the", pes[2][0], "carried", "the", obs[2][0]]),
            tok_ids(["the", ans[0][0], "slept", "inside", "the", pls[0][0]]),
        ]
        qry = ["who", "had", "the", obs[0][1]]
        tgt = pes[0][0]
    elif q_type == 4:
        facts = [
            tok_ids(["the", pes[0][0], "felt", "very", ats[0][0]]),
            tok_ids(["the", pes[1][0], "felt", "very", ats[1][0]]),
            tok_ids(["the", pes[2][0], "felt", "very", ats[2][0]]),
            tok_ids(["the", pes[0][0], "kept", "the", obs[0][0]]),
        ]
        qry = ["how", "was", "the", pes[0][1], "feeling"]
        tgt = ats[0][0]
    else:  # q_type == 5
        facts = [
            tok_ids(["the", tes[0][0], "helped", "the", pes[0][0]]),
            tok_ids(["the", tes[1][0], "helped", "the", pes[1][0]]),
            tok_ids(["the", tes[2][0], "helped", "the", pes[2][0]]),
            tok_ids(["the", ves[0][0], "arrived", "beside", "the", pls[0][0]]),
        ]
        qry = ["who", "used", "the", tes[0][1]]
        tgt = pes[0][0]

    banned = ALL_CONCEPT_IDS | {w2i[w] for w in qry}
    return build_episode(rng, W, prose_pool, facts, qry, tgt, q_type, banned, 0, min_dist)


# ==============================================================================
# TASK 2: Multi-Hop Associative Chaining (2-Hop AND 3-Hop, 0% overlap, 100+ gap)
# ==============================================================================
def gen_task2_2hop_episode(rng, split, W, prose_pool):
    """
    3 competing 2-hop chains separated by >= 100 tokens of real prose!
    ZERO content word overlap between Fact 1, Fact 2, and Query!
    Three relation types:
      Type 0 (Object -> Person Bridge -> Place Answer):
        Fact 1: "the [PE_1] kept the [OB_1]"
        Fact 2: "the [PE_2] went into the [PL]"
        Query:  "where is the [OB_2] now" -> [PL]
      Type 1 (Object -> Person Bridge -> Recipient Person Answer):
        Fact 1: "the [PE_1] kept the [OB_1]"
        Fact 2: "the [PE_2] gave a gift to the [RECIP]"
        Query:  "who got the [OB_2]" -> [RECIP]
      Type 2 (Animal -> Vehicle Bridge -> Place Answer):
        Fact 1: "the [AN_1] rode the [VE_1]"
        Fact 2: "the [VE_2] stopped near the [PL]"
        Query:  "where did the [AN_2] go" -> [PL]
    """
    S = SETS[split]
    q_type = rng.randint(0, 2)

    def sample_distinct(cat, k):
        pairs = rng.sample(S[cat], k)
        out = []
        for a, b in pairs:
            out.append((a, b) if rng.random() < 0.5 else (b, a))
        return out

    if q_type == 0:
        # 3 chains: (PE_a -> OB_a) + (PE_b -> PL)
        pes = sample_distinct("person", 3)
        obs = sample_distinct("object", 3)
        pls = sample_distinct("place", 3)
        f1s = [tok_ids(["the", pes[i][0], "kept", "the", obs[i][0]]) for i in range(3)]
        f2s = [tok_ids(["the", pes[i][1], "went", "into", "the", pls[i][0]]) for i in range(3)]
        qry = ["where", "is", "the", obs[0][1], "now"]
        tgt = pls[0][0]
    elif q_type == 1:
        # 2 chains (need 4 distinct people: 2 bridges + 2 recipients!)
        pes = sample_distinct("person", 4)
        obs = sample_distinct("object", 2)
        f1s = [tok_ids(["the", pes[i][0], "kept", "the", obs[i][0]]) for i in range(2)]
        f2s = [tok_ids(["the", pes[i][1], "handed", "a", "gift", "to", "the", pes[i + 2][0]]) for i in range(2)]
        qry = ["who", "got", "the", obs[0][1]]
        tgt = pes[2][0]
    else:
        # 2 chains (2 vehicles available per split)
        ans = sample_distinct("animal", 2)
        ves = sample_distinct("vehicle", 2)
        pls = sample_distinct("place", 2)
        f1s = [tok_ids(["the", ans[i][0], "rode", "the", ves[i][0]]) for i in range(2)]
        f2s = [tok_ids(["the", ves[i][1], "stopped", "near", "the", pls[i][0]]) for i in range(2)]
        qry = ["where", "did", "the", ans[0][1], "go"]
        tgt = pls[0][0]

    # Place Fact 1s in early third [4 .. W//3 - 20], Fact 2s in middle/late [W//3 + 90 .. W - 110]
    # Guarantee >= 100 tokens between Target Fact 1, Target Fact 2, and Query (end of ctx)!
    n_chains = len(f1s)
    banned = ALL_CONCEPT_IDS | {w2i[w] for w in qry}
    ctx = sample_clean_prose(rng, prose_pool, W, banned)

    # Order: Target F1 in [4..100], Target F2 in [220..360] -> gap(F1, F2) >= 110, gap(F2, Q) >= 140!
    p1_slots = sorted(rng.sample(range(4, 130, 18), n_chains))
    p2_slots = sorted(rng.sample(range(240, 380, 18), n_chains))
    rng.shuffle(p1_slots)
    rng.shuffle(p2_slots)

    target_pos = -1
    target_id = w2i[tgt]
    for ci in range(n_chains):
        for kind, p, ftoks in ((0, p1_slots[ci], f1s[ci]), (1, p2_slots[ci], f2s[ci])):
            if p > 0:
                ctx[p - 1] = 0
            for k, tid in enumerate(ftoks):
                ctx[p + k] = tid
                if ci == 0 and kind == 1 and tid == target_id and target_pos < 0:
                    target_pos = p + k
            if p + len(ftoks) < W:
                ctx[p + len(ftoks)] = 0

    assert target_pos >= 0
    q_ids = tok_ids(qry)
    # Verify 0% content overlap across F1, F2, Query!
    s_f1 = {t for t in f1s[0] if t >= 21}
    s_f2 = {t for t in f2s[0] if t >= 21}
    s_q  = {t for t in q_ids if t >= 21}
    assert len(s_f1 & s_f2) == 0 and len(s_f1 & s_q) == 0 and len(s_f2 & s_q) == 0
    return (ctx, q_ids, target_id, target_pos, q_type)


def gen_task2_3hop_episode(rng, split, W, prose_pool):
    """
    2 competing 3-hop chains with 0% word overlap across Fact 1 -> Fact 2 -> Fact 3 -> Query!
      Fact 1: "the [AN_1] kept the [OB_1]"
      Fact 2: "the [AN_2] followed the [PE_1]"
      Fact 3: "the [PE_2] lived inside the [PL]"
      Query:  "where is the [OB_2] stored" -> [PL]
      Chain:  OB_2 (~OB_1) -> AN_1 (~AN_2) -> PE_1 (~PE_2) -> PL (3 hops!)
    """
    S = SETS[split]
    def sample_distinct(cat, k):
        pairs = rng.sample(S[cat], k)
        return [(a, b) if rng.random() < 0.5 else (b, a) for a, b in pairs]

    obs = sample_distinct("object", 2)
    ans = sample_distinct("animal", 2)
    pes = sample_distinct("person", 2)
    pls = sample_distinct("place", 2)

    f1s = [tok_ids(["the", ans[i][0], "kept", "the", obs[i][0]]) for i in range(2)]
    f2s = [tok_ids(["the", ans[i][1], "sat", "beside", "the", pes[i][0]]) for i in range(2)]
    f3s = [tok_ids(["the", pes[i][1], "lived", "inside", "the", pls[i][0]]) for i in range(2)]
    qry = ["where", "is", "the", obs[0][1], "stored"]
    tgt = pls[0][0]

    banned = ALL_CONCEPT_IDS | {w2i[w] for w in qry}
    ctx = sample_clean_prose(rng, prose_pool, W, banned)

    p1 = rng.sample([6, 42, 78], 2)
    p2 = rng.sample([170, 210, 250], 2)
    p3 = rng.sample([340, 380, 420], 2)
    target_pos = -1
    target_id = w2i[tgt]
    for ci in range(2):
        for kind, p, ftoks in ((0, p1[ci], f1s[ci]), (1, p2[ci], f2s[ci]), (2, p3[ci], f3s[ci])):
            ctx[p - 1] = 0
            for k, tid in enumerate(ftoks):
                ctx[p + k] = tid
                if ci == 0 and kind == 2 and tid == target_id and target_pos < 0:
                    target_pos = p + k
            ctx[p + len(ftoks)] = 0

    assert target_pos >= 0
    q_ids = tok_ids(qry)
    return (ctx, q_ids, target_id, target_pos, 3)


# ==============================================================================
# TASK 3: Continual Domain A -> B -> C Retention (disjoint domains & registers)
#   Domain A (Nature/Animals, prose_A):
#     "where was the [AN2]" -> [PL1]  |  "which creature stayed near the [PL2]" -> [AN1]
#   Domain B (People/Objects/Emotions, prose_B):
#     "what did the [PE2] hold" -> [OB1]  |  "how was the [PE4] feeling" -> [AT1]
#     "who had the [OB2]" -> [PE1]
#   Domain C (Science/Tech/Transport, prose_C):
#     "where did the [VE2] stop" -> [PL3]  |  "who used the [TE2]" -> [PE3]
#     "what method helped the [PE4]" -> [TE1]
# ==============================================================================
def gen_task3_episode(rng, dom, split, W):
    S = SETS[split]
    def sample_pairs(cat, k):
        chosen = rng.sample(S[cat], k)
        return [(a, b) if rng.random() < 0.5 else (b, a) for a, b in chosen]

    ans = sample_pairs("animal", 3)
    pes = sample_pairs("person", 3)
    pls = sample_pairs("place", 3)
    obs = sample_pairs("object", 3)
    ves = sample_pairs("vehicle", 2)
    tes = sample_pairs("tech", 3)
    ats = sample_pairs("attr", 3)

    if dom == "A":
        pool = prose_A
        sub = rng.randint(0, 1)
        if sub == 0:
            facts = [
                tok_ids(["the", ans[0][0], "slept", "inside", "the", pls[0][0]]),
                tok_ids(["the", ans[1][0], "slept", "inside", "the", pls[1][0]]),
                tok_ids(["the", ans[2][0], "slept", "inside", "the", pls[2][0]]),
                tok_ids(["the", pes[0][0], "kept", "the", obs[0][0]]),
            ]
            qry = ["where", "was", "the", ans[0][1]]
            tgt = pls[0][0]
            qt = 0
        else:
            facts = [
                tok_ids(["the", ans[0][0], "lived", "beside", "the", pls[0][0]]),
                tok_ids(["the", ans[1][0], "lived", "beside", "the", pls[1][0]]),
                tok_ids(["the", ans[2][0], "lived", "beside", "the", pls[2][0]]),
                tok_ids(["the", pes[0][0], "felt", "very", ats[0][0]]),
            ]
            qry = ["which", "creature", "stayed", "near", "the", pls[0][1]]
            tgt = ans[0][0]
            qt = 1
    elif dom == "B":
        pool = prose_B
        sub = rng.randint(0, 2)
        if sub == 0:
            facts = [
                tok_ids(["the", pes[0][0], "kept", "the", obs[0][0]]),
                tok_ids(["the", pes[1][0], "kept", "the", obs[1][0]]),
                tok_ids(["the", pes[2][0], "kept", "the", obs[2][0]]),
                tok_ids(["the", ans[0][0], "slept", "inside", "the", pls[0][0]]),
            ]
            qry = ["what", "did", "the", pes[0][1], "hold"]
            tgt = obs[0][0]
            qt = 2
        elif sub == 1:
            facts = [
                tok_ids(["the", pes[0][0], "felt", "very", ats[0][0]]),
                tok_ids(["the", pes[1][0], "felt", "very", ats[1][0]]),
                tok_ids(["the", pes[2][0], "felt", "very", ats[2][0]]),
                tok_ids(["the", ans[0][0], "slept", "inside", "the", pls[0][0]]),
            ]
            qry = ["how", "was", "the", pes[0][1], "feeling"]
            tgt = ats[0][0]
            qt = 3
        else:
            facts = [
                tok_ids(["the", pes[0][0], "carried", "the", obs[0][0]]),
                tok_ids(["the", pes[1][0], "carried", "the", obs[1][0]]),
                tok_ids(["the", pes[2][0], "carried", "the", obs[2][0]]),
                tok_ids(["the", ans[0][0], "slept", "inside", "the", pls[0][0]]),
            ]
            qry = ["who", "had", "the", obs[0][1]]
            tgt = pes[0][0]
            qt = 4
    else:  # dom == "C"
        pool = prose_C
        sub = rng.randint(0, 2)
        if sub == 0:
            facts = [
                tok_ids(["the", ves[0][0], "arrived", "beside", "the", pls[0][0]]),
                tok_ids(["the", ves[1][0], "arrived", "beside", "the", pls[1][0]]),
                tok_ids(["the", ans[0][0], "arrived", "beside", "the", pls[2][0]]),
                tok_ids(["the", tes[0][0], "helped", "the", pes[0][0]]),
            ]
            qry = ["where", "did", "the", ves[0][1], "stop"]
            tgt = pls[0][0]
            qt = 5
        elif sub == 1:
            facts = [
                tok_ids(["the", tes[0][0], "helped", "the", pes[0][0]]),
                tok_ids(["the", tes[1][0], "helped", "the", pes[1][0]]),
                tok_ids(["the", tes[2][0], "helped", "the", pes[2][0]]),
                tok_ids(["the", ves[0][0], "arrived", "beside", "the", pls[0][0]]),
            ]
            qry = ["who", "used", "the", tes[0][1]]
            tgt = pes[0][0]
            qt = 6
        else:
            facts = [
                tok_ids(["the", tes[0][0], "guided", "the", pes[0][0]]),
                tok_ids(["the", tes[1][0], "guided", "the", pes[1][0]]),
                tok_ids(["the", tes[2][0], "guided", "the", pes[2][0]]),
                tok_ids(["the", ves[0][0], "arrived", "beside", "the", pls[0][0]]),
            ]
            qry = ["what", "method", "helped", "the", pes[0][1]]
            tgt = tes[0][0]
            qt = 7

    banned = ALL_CONCEPT_IDS | {w2i[w] for w in qry}
    return build_episode(rng, W, pool, facts, qry, tgt, qt, banned, 0, min_dist=200)


def write_episodes(path, episodes, W):
    with open(path, "wb") as f:
        f.write(struct.pack("<4I", MAGIC_W3EP, len(episodes), W, Q_MAX))
        for ctx, qry, tgt, tpos, qt in episodes:
            assert len(ctx) == W
            q_pad = qry + [0] * (Q_MAX - len(qry))
            f.write(struct.pack(f"<{W}H", *ctx))
            f.write(struct.pack(f"<{Q_MAX}H", *q_pad))
            f.write(struct.pack("<4H", len(qry), tgt, tpos, qt))


def make_dataset(name, gen_fn, n_ep, W, seed):
    rng = random.Random(seed)
    eps = []
    while len(eps) < n_ep:
        ep = gen_fn(rng)
        if ep is not None:
            eps.append(ep)
    path = os.path.join(OUT_DIR, f"{name}.w3bin")
    write_episodes(path, eps, W)
    dists = [W - ep[3] for ep in eps]
    print(f"  wrote {name:22s}: n={len(eps):4d}  W={W:4d}  dist=[{min(dists)}..{max(dists)}] (mean={sum(dists)/len(dists):.1f})")
    return path


def main():
    print("Building Wall 3 datasets (strict Train Set A vs Held-Out Test Set B disjointness)...")
    # Task 1: Zero-Overlap Long-Range Semantic Recall
    make_dataset("t1_train_A_512",  lambda r: gen_task1_episode(r, "A", 512,  prose_all, 200), 2400, 512,  1001)
    make_dataset("t1_val_A_512",    lambda r: gen_task1_episode(r, "A", 512,  prose_all, 200),  400, 512,  1002)
    make_dataset("t1_test_B_512",   lambda r: gen_task1_episode(r, "B", 512,  prose_all, 200),  600, 512,  1003)
    make_dataset("t1_test_B_2048",  lambda r: gen_task1_episode(r, "B", 2048, prose_all, 800),  300, 2048, 1004)

    # Task 2: Multi-Hop Associative Chaining (2-Hop and 3-Hop)
    make_dataset("t2_train_A_2hop", lambda r: gen_task2_2hop_episode(r, "A", 512, prose_all), 2400, 512, 2001)
    make_dataset("t2_val_A_2hop",   lambda r: gen_task2_2hop_episode(r, "A", 512, prose_all),  400, 512, 2002)
    make_dataset("t2_test_B_2hop",  lambda r: gen_task2_2hop_episode(r, "B", 512, prose_all),  600, 512, 2003)

    make_dataset("t2_train_A_3hop", lambda r: gen_task2_3hop_episode(r, "A", 512, prose_all), 1600, 512, 2101)
    make_dataset("t2_test_B_3hop",  lambda r: gen_task2_3hop_episode(r, "B", 512, prose_all),  400, 512, 2102)

    # Task 3: Sequential Domain A -> B -> C Continual QA Retention
    # Train on Set A, Test on Set B (zero-overlap!) for EVERY domain!
    for idx, dom in enumerate(["A", "B", "C"]):
        make_dataset(f"t3_dom{dom}_train", lambda r, d=dom: gen_task3_episode(r, d, "A", 512), 1600, 512, 3001 + idx * 10)
        make_dataset(f"t3_dom{dom}_test",  lambda r, d=dom: gen_task3_episode(r, d, "B", 512),  400, 512, 3002 + idx * 10)

    meta = {
        "vocab_size": len(vocab),
        "n_train_set_A_words": len(words_A),
        "n_test_set_B_words": len(words_B),
        "overlap_A_B": len(words_A & words_B),
        "sets": SETS,
    }
    with open(os.path.join(OUT_DIR, "wall3_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Done! Set A={len(words_A)} words, Set B={len(words_B)} words, overlap={len(words_A & words_B)}.")


if __name__ == "__main__":
    main()
