"""
v17 Unified Pure-Boolean Reasoning Engine:
  v15 Whole-Word Concepts + v16 Bitwise POPCNT Span-Attention + v13 Dynamic Role-CAM + <thought>

ZERO floats at inference, ZERO backpropagation, ZERO hardcoded English word lists, ZERO fixed [-4..+4] offsets!

Directly resolves v13's biggest remaining limitation (fixed [-4..+4] displacement offsets) on
free-form natural-language multi-hop passage QA with BOTH guardrails enforced:
  1. Variable-distance & paraphrased passages:
       - Active AND passive/inverted voice ("Mira, who arrived from the northern harbor before dawn,
         carefully carries the jade mask ." AND "the jade mask , found near the sunken chapel by
         twilight , was entrusted to mira .")
       - Relative-clause, prepositional, and comma-less distractors containing real distractor
         noun phrases (entity-to-attribute distances from 3 to 15 tokens in train, extrapolated to
         16-24 tokens in Val-OOD-Long!)
       - 100% unseen OOD entities (people, items, doors, AND distractor places/times!)
  2. Generation-time repetition guardrail:
       - Recency penalty strictly above max attention/pointer weight inside <thought> traces so
         strong prompt salience never loops on adjectives during autonomous multi-hop rollouts.

Head-to-head controls on exact same splits:
  - Vanilla Tsetlin (no working memory)
  - v13 Fixed-Offset CAM-WM ([-4..+4] exact displacements) -> empirically shows where fixed offsets break!
  - Matched FP32 Gated-DeltaNet (~230k params, AdamW backprop)
  - Matched FP32 CleanGPT Causal Transformer (~250k params, SDPA, AdamW backprop)
  - v17 Unified (v15 Popcount Concepts + v16 POPCNT Span-Attention + Dynamic Role-CAM + <thought>)
"""

import argparse
import collections
import math
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from v13_reasoning_binding_probe import (
    EXP_LUT_SCALE,
    EXP_LUT_LEN,
    EXP_LUT,
    int_boltzmann_probs_q16,
    ExactCAMWorkingMemory,
    ReasoningTsetlinLM,
    GatedDeltaNetLM,
)

torch.set_num_threads(2)


# ======================================================================================
# 1. VARIABLE-DISTANCE, PARAPHRASED, VOICE-INVERTED MULTI-HOP NATURAL-LANGUAGE QA SUITE
# ======================================================================================

SEEN_PEOPLE = [
    "alice", "bob", "carol", "dave", "erin", "frank", "grace", "henry",
    "iris", "jack", "kate", "leo", "nina", "oscar", "paul", "quinn",
]
OOD_PEOPLE = [
    "mira", "torin", "vey", "keln", "orin", "syla", "lyra", "darius",
    "elara", "fen", "korin", "zera",
]

SEEN_ADJS = ["red", "blue", "green", "gold", "silver", "black", "white", "iron", "oak", "copper"]
SEEN_NOUNS = ["key", "coin", "ring", "gem", "book", "bell", "map", "orb"]
OOD_ADJS = ["jade", "amber", "rust", "sage", "opal", "ruby", "onyx", "ivory"]
OOD_NOUNS = ["mask", "seal", "horn", "flask", "scroll", "flute"]

SEEN_DOOR_ADJS = ["north", "south", "east", "west", "stone", "cedar", "steel", "pine"]
OOD_DOOR_ADJS = ["glass", "brass", "quartz", "marble", "basalt", "coral"]
DOOR_NOUNS = ["door", "gate", "vault"]

SEEN_PLACES = [
    ("northern", "harbor"), ("old", "abbey"), ("quiet", "village"), ("misty", "valley"),
    ("river", "bridge"), ("eastern", "ridge"), ("stone", "market"), ("high", "tower"),
]
OOD_PLACES = [
    ("frozen", "pier"), ("sunken", "chapel"), ("ash", "canyon"), ("western", "cliff"),
    ("salt", "marsh"), ("silver", "quay"), ("broken", "arch"), ("outer", "fort"),
]
SEEN_TIMES = [
    ["before", "dawn"], ["last", "autumn"], ["after", "dusk"],
    ["at", "noon"], ["during", "winter"], ["near", "sunrise"],
]
OOD_TIMES = [
    ["by", "twilight"], ["before", "midnight"], ["since", "spring"], ["at", "daybreak"],
]

HOLD_VERBS = ["carries", "guards", "holds", "keeps"]
PASSIVE_HOLD = [
    ["was", "entrusted", "to"],
    ["belongs", "to"],
    ["was", "handed", "to"],
]
REL_VERBS = [
    ["who", "arrived", "from", "the"],
    ["who", "traveled", "past", "the"],
    ["who", "rested", "near", "the"],
    ["who", "walked", "through", "the"],
]
ITEM_REL = [
    ["found", "near", "the"],
    ["recovered", "from", "the"],
    ["forged", "inside", "the"],
]
DOOR_REL = [
    ["standing", "beside", "the"],
    ["built", "near", "the"],
    ["set", "above", "the"],
]
DOOR_VERBS = [
    ["requires", "the"],
    ["needs", "the"],
    ["opens", "only", "with", "the"],
]
ADV_MODS = ["carefully", "quietly", "still", "safely"]


def build_qa_vocab():
    """Shared open vocabulary including BOTH seen and 100% unseen OOD tokens (OOD masked during training!)."""
    special = ["<pad>", "<eos>", "<thought>", "</thought>", "->"]
    func = [
        ".", ",", "?", "the", "a", "who", "what", "which", "does", "is", "can", "by", "to", "from",
        "near", "past", "through", "inside", "beside", "above", "with", "only", "after", "crossing",
        "carry", "kept", "belongs", "item", "person", "unlocks", "open", "unseals", "unseal",
        "was", "entrusted", "handed", "found", "recovered", "forged", "standing", "built", "set",
        "arrived", "traveled", "rested", "walked", "requires", "needs", "opens",
        "before", "dawn", "last", "autumn", "dusk", "at", "noon", "during", "winter", "sunrise",
        "twilight", "midnight", "since", "spring", "daybreak",
    ] + HOLD_VERBS + ADV_MODS + DOOR_NOUNS
    seen_ent = (
        SEEN_PEOPLE + SEEN_ADJS + SEEN_NOUNS + SEEN_DOOR_ADJS
        + [w for pair in SEEN_PLACES for w in pair]
    )
    ood_ent = (
        OOD_PEOPLE + OOD_ADJS + OOD_NOUNS + OOD_DOOR_ADJS
        + [w for pair in OOD_PLACES for w in pair]
    )
    vocab = list(dict.fromkeys(special + func + seen_ent + ood_ent))
    stoi = {w: i for i, w in enumerate(vocab)}
    return vocab, stoi


def _sample_poss_sent(rng: random.Random, person: str, item: tuple[str, str],
                      places: list, times: list, long_extrap: bool = False) -> tuple[list[str], int]:
    """Generate a paraphrased active or passive possession sentence with variable distractor distance."""
    pl = rng.choice(places)
    tm = rng.choice(times)
    if long_extrap:
        pl2 = rng.choice([p for p in places if p != pl])
        tm2 = rng.choice([t for t in times if t != tm])
        mode = rng.choice([0, 1])
        if mode == 0:
            # 17-20 token distance between person and item!
            rel = rng.choice(REL_VERBS)
            s = [person, ","] + rel + [pl[0], pl[1]] + tm + ["after", "crossing", "the", pl2[0], pl2[1]] + tm2 + [",", rng.choice(ADV_MODS), rng.choice(HOLD_VERBS), "the", item[0], item[1], "."]
        else:
            # 17-20 token passive voice!
            irel = rng.choice(ITEM_REL)
            s = ["the", item[0], item[1], ","] + irel + [pl[0], pl[1]] + tm + ["after", "crossing", "the", pl2[0], pl2[1]] + tm2 + [","] + rng.choice(PASSIVE_HOLD) + [person, "."]
    else:
        mode = rng.choices([0, 1, 2, 3, 4], weights=[15, 35, 15, 25, 10])[0]
        if mode == 0:
            # Short active (dist = 3)
            s = [person, rng.choice(HOLD_VERBS), "the", item[0], item[1], "."]
        elif mode == 1:
            # Relative clause with commas (dist = 11-13)
            rel = rng.choice(REL_VERBS)
            s = [person, ","] + rel + [pl[0], pl[1]] + tm + [",", rng.choice(ADV_MODS), rng.choice(HOLD_VERBS), "the", item[0], item[1], "."]
        elif mode == 2:
            # Comma-less prepositional distractor (dist = 8-9)
            s = [person, "from", "the", pl[0], pl[1]] + tm + [rng.choice(HOLD_VERBS), "the", item[0], item[1], "."]
        elif mode == 3:
            # Passive / inverted voice + relative distractor (dist = 10-13, item BEFORE person!)
            irel = rng.choice(ITEM_REL)
            s = ["the", item[0], item[1], ","] + irel + [pl[0], pl[1]] + tm + [","] + rng.choice(PASSIVE_HOLD) + [person, "."]
        else:
            # Short passive / inverted voice (dist = 3-5)
            s = ["the", item[0], item[1]] + rng.choice(PASSIVE_HOLD) + [person, "."]
    p_idx = s.index(person)
    i_idx = s.index(item[0])
    return s, abs(p_idx - i_idx)


def _sample_door_sent(rng: random.Random, door: tuple[str, str], item: tuple[str, str],
                      places: list, times: list, long_extrap: bool = False) -> tuple[list[str], int]:
    """Generate a paraphrased active or passive door-requirement sentence with distractors."""
    pl = rng.choice(places)
    tm = rng.choice(times)
    if long_extrap:
        pl2 = rng.choice([p for p in places if p != pl])
        tm2 = rng.choice([t for t in times if t != tm])
        drel = rng.choice(DOOR_REL)
        s = ["the", door[0], door[1], ","] + drel + [pl[0], pl[1]] + tm + ["after", "crossing", "the", pl2[0], pl2[1]] + tm2 + [","] + rng.choice(DOOR_VERBS) + [item[0], item[1], "."]
    else:
        mode = rng.choices([0, 1, 2, 3], weights=[20, 40, 25, 15])[0]
        if mode == 0:
            s = ["the", door[0], door[1]] + rng.choice(DOOR_VERBS) + [item[0], item[1], "."]
        elif mode == 1:
            drel = rng.choice(DOOR_REL)
            s = ["the", door[0], door[1], ","] + drel + [pl[0], pl[1]] + tm + [","] + rng.choice(DOOR_VERBS) + [item[0], item[1], "."]
        elif mode == 2:
            # Passive / inverted voice: item unlocks door!
            irel = rng.choice(ITEM_REL)
            s = ["the", item[0], item[1], ","] + irel + [pl[0], pl[1]] + tm + [",", "unlocks", "the", door[0], door[1], "."]
        else:
            s = ["the", item[0], item[1], "can", "unseal", "the", door[0], door[1], "."]
    d_idx = s.index(door[0])
    i_idx = s.index(item[0])
    return s, abs(d_idx - i_idx)


def make_1hop_dataset(n: int, people: list, adjs: list, nouns: list, places: list, times: list,
                      stoi: dict, seed: int, long_extrap: bool = False):
    rng = random.Random(seed)
    items_pool = [(a, nn) for a in adjs for nn in nouns]
    seqs, prompts, targets, dists = [], [], [], []
    for _ in range(n):
        ps = rng.sample(people, 4)
        its = rng.sample(items_pool, 4)
        toks = []
        sent_dists = {}
        for p, it in zip(ps, its):
            s, d = _sample_poss_sent(rng, p, it, places, times, long_extrap=long_extrap)
            toks.extend(s)
            sent_dists[p] = d
        q_idx = rng.randrange(4)
        qp, qit = ps[q_idx], its[q_idx]
        q_form = rng.choice([
            ["what", "does", qp, "carry", "?"],
            ["which", "item", "belongs", "to", qp, "?"],
            ["what", "is", "kept", "by", qp, "?"],
        ])
        pr = toks + q_form
        ans = [qit[0], qit[1], "<eos>"]
        seqs.append([stoi[w] for w in pr + ans])
        prompts.append([stoi[w] for w in pr])
        targets.append((stoi[qit[0]], stoi[qit[1]]))
        dists.append(sent_dists[qp])
    return seqs, prompts, targets, dists


def make_2hop_dataset(n: int, people: list, adjs: list, nouns: list, door_adjs: list,
                      places: list, times: list, stoi: dict, seed: int,
                      use_thought: bool = True, long_extrap: bool = False):
    rng = random.Random(seed)
    items_pool = [(a, nn) for a in adjs for nn in nouns]
    doors_pool = [(da, dn) for da in door_adjs for dn in DOOR_NOUNS]
    seqs, prompts, targets, mid_items, dists = [], [], [], [], []
    for _ in range(n):
        ps = rng.sample(people, 4)
        its = rng.sample(items_pool, 4)
        drs = rng.sample(doors_pool, 2)
        d_its = rng.sample(its, 2)
        # Shuffle sentences (people & doors interleaved!) to prevent rigid passage-position shortcuts!
        sents = []
        p_dist_map = {}
        d_dist_map = {}
        for p, it in zip(ps, its):
            s, d = _sample_poss_sent(rng, p, it, places, times, long_extrap=long_extrap)
            sents.append(s)
            p_dist_map[it] = d
        for dr, it in zip(drs, d_its):
            s, d = _sample_door_sent(rng, dr, it, places, times, long_extrap=long_extrap)
            sents.append(s)
            d_dist_map[dr] = d
        rng.shuffle(sents)
        toks = [w for s in sents for w in s]

        q_k = rng.randrange(2)
        q_dr = drs[q_k]
        q_it = d_its[q_k]
        q_p = ps[its.index(q_it)]

        q_form = rng.choice([
            ["who", "unlocks", "the", q_dr[0], q_dr[1], "?"],
            ["who", "can", "open", "the", q_dr[0], q_dr[1], "?"],
            ["which", "person", "unseals", "the", q_dr[0], q_dr[1], "?"],
        ])
        pr = toks + q_form
        if use_thought:
            ans = ["<thought>", q_it[0], q_it[1], "->", q_p, "</thought>", q_p, "<eos>"]
        else:
            ans = [q_p, "<eos>"]
        seqs.append([stoi[w] for w in pr + ans])
        prompts.append([stoi[w] for w in pr])
        targets.append(stoi[q_p])
        mid_items.append((stoi[q_it[0]], stoi[q_it[1]]))
        dists.append((d_dist_map[q_dr], p_dist_map[q_it]))
    return seqs, prompts, targets, mid_items, dists


# ======================================================================================
# 2. v17 UNIFIED ARCHITECTURE: v15 CONCEPTS + v16 POPCNT SPAN-ATTENTION + DYNAMIC ROLE-CAM
# ======================================================================================

def _popcnt_u64(x: np.ndarray) -> np.ndarray:
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int32)


class POPCNTSpanAttentionCAM:
    """
    100% Unsupervised, Pure-Integer Bitwise POPCNT Span-Attention + Dynamic In-Context Role-CAM!
    ZERO hardcoded English words, ZERO fixed [-4..+4] offsets, ZERO floats!

    Pipeline:
      1. Unsupervised corpus discovery (train sequences only):
           - `pos_tok[V]`: 24 Popcount-POS clusters from ±1 syntactic PMI lift (UNK=24 for unseen OOD!)
           - `sig_syn[V]`: 64-bit left + 64-bit right syntactic signature for POPCNT Dice similarity
           - `sent_sep`: auto-discovered sentence boundary delimiter (highest-freq repeating separator)
           - `app_tok`: auto-discovered even-parity appositive/clause delimiter (',' with >90% even count/sent!)
           - `key_allowed[V]`: rare/content/OOD entity tokens (tf < 1.2% of corpus, incl. tf == 0 OOD!)
      2. Runtime Span Retrieval (arbitrary distance: 2 to 30+ tokens, active OR passive voice!):
           - Splits prefix `seq[:t]` into earlier sentences strictly before the current question/thought span.
           - Extracts active query key tokens from the current question/thought span (the last 1-2
             key-allowed tokens before `t`, e.g. ["brass", "door"] at Hop 1 or ["jade", "mask"] at Hop 2!).
           - Scores every earlier sentence `S_k` by exact key hits + contiguous 2-token pair match +
             POPCNT syntactic Dice similarity with query context -> retrieves the matched span `S*`!
      3. Dynamic In-Context Role Signature `K_ctx(p)` (112 bits, works identically for 100% unseen OOD words!):
           - Encodes each candidate token `w = seq[p]` inside `S*` purely from its seen neighbors
             `(pos[p-1], pos[p+1], pos[p-2], pos[p+2])` + unsupervised structural flags
             `(S_start, S_end, p<q, p>q, in_appositive_parity, follows_prev_emitted, pair_1st, pair_2nd, singleton)`!
           - Also exposes 4 recent-thought copy slots (for `</thought> -> final_answer`).
    """

    N_POS = 24
    POS_OOD = 24
    POS_BND = 25
    N_ROLE_BITS = 120  # 4 * (24 + OOD + BND) neighbor POS + 12 structural + 4 recent-thought slots

    def __init__(self, V: int, train_seqs: list[list[int]], vocab: list[str] | None = None, verbose: bool = True):
        self.V = V
        flat = [tok for s in train_seqs for tok in s]
        N = len(flat)
        ids = np.array(flat, dtype=np.int64)
        tf = np.bincount(ids, minlength=V).astype(np.int64)
        rank = np.argsort(-tf)

        # 1. Auto-discover ±1 syntactic 64-bit signatures & 24 Popcount-POS clusters (pure integer!)
        n_anc = min(32, int((tf > 0).sum()))
        anc = rank[:n_anc]
        anc_map = np.full(V, -1, dtype=np.int32)
        anc_map[anc] = np.arange(n_anc, dtype=np.int32)
        anc_tf = tf[anc]

        al = anc_map[ids[:-1]]; ml = al >= 0
        cl = np.bincount(ids[1:][ml] * n_anc + al[ml], minlength=V * n_anc).reshape(V, n_anc)
        ar = anc_map[ids[1:]]; mr = ar >= 0
        cr = np.bincount(ids[:-1][mr] * n_anc + ar[mr], minlength=V * n_anc).reshape(V, n_anc)

        bl = (cl * (N * 4) > (tf[:, None] * anc_tf[None, :]) * 5) & (cl >= 3)
        br = (cr * (N * 4) > (tf[:, None] * anc_tf[None, :]) * 5) & (cr >= 3)

        sig_u64 = np.zeros(V, dtype=np.uint64)
        for b in range(n_anc):
            sig_u64[bl[:, b]] |= (np.uint64(1) << np.uint64(b))
            sig_u64[br[:, b]] |= (np.uint64(1) << np.uint64(32 + b))
        self.sig_u64 = sig_u64
        self.sig_pop = _popcnt_u64(sig_u64)

        # Pure-integer Hamming k-medoids into 24 POS clusters over seen tokens; UNK/OOD -> 24
        seen_idx = np.where(tf > 0)[0]
        pos_tok = np.full(V, self.N_POS, dtype=np.int32)
        seeds = []
        for t in rank:
            if tf[t] > 0 and sig_u64[t] != 0:
                seeds.append(int(t))
                break
        if seeds:
            min_d = np.full(V, 1000, dtype=np.int32)
            while len(seeds) < min(self.N_POS, len(seen_idx)):
                d = _popcnt_u64(sig_u64 ^ sig_u64[seeds[-1]])
                min_d = np.minimum(min_d, d)
                sc = min_d.astype(np.int64) * 1000 + np.minimum(tf, 5000)
                sc[tf == 0] = -1
                for s in seeds:
                    sc[s] = -1
                seeds.append(int(np.argmax(sc)))
            cent = sig_u64[seeds].copy()
            K = len(cent)
            lbl = np.zeros(V, dtype=np.int32)
            for _ in range(6):
                best_d = np.full(V, 1000, dtype=np.int32)
                for k in range(K):
                    d = _popcnt_u64(sig_u64 ^ cent[k])
                    m = (tf > 0) & (d < best_d)
                    best_d[m] = d[m]; lbl[m] = k
                for k in range(K):
                    mem = np.where((tf > 0) & (lbl == k))[0]
                    if len(mem) == 0: continue
                    mw = np.minimum(tf[mem], 4000) + 1
                    half = int(mw.sum()) // 2
                    acc = np.uint64(0)
                    for b in range(64):
                        mk = np.uint64(1) << np.uint64(b)
                        if int(mw[(sig_u64[mem] & mk) != 0].sum()) > half:
                            acc |= mk
                    cent[k] = acc
            pos_tok[seen_idx] = lbl[seen_idx]
        self.pos_tok = pos_tok

        # 2. Auto-discover sentence separator (`sent_sep`, e.g. '.') via sequence-initial distribution alignment!
        # A true sentence delimiter occurs >=3x/seq, never adjacent to itself, and its immediate right-neighbors
        # strongly match the start-of-sequence token distribution {s[0]} (whereas determiners 'the' & commas ',' do not!).
        n_seq = len(train_seqs)
        start_toks = set(s[0] for s in train_seqs if s)
        sep_best = (-1, -1)
        for tid in rank[:12]:
            tid = int(tid)
            cnt_per_seq = tf[tid] / max(1, n_seq)
            if cnt_per_seq < 3.0:
                continue
            adj_self = int(((ids[:-1] == tid) & (ids[1:] == tid)).sum())
            if adj_self > 0:
                continue
            r_nb = ids[1:][ids[:-1] == tid]
            if len(r_nb) == 0:
                continue
            r_in_start = sum(1 for x in r_nb.tolist() if x in start_toks)
            frac_start = (r_in_start * 1000) // len(r_nb)
            r_div = len(set(r_nb.tolist()))
            score = frac_start * 100 + r_div
            if score > sep_best[0]:
                sep_best = (score, tid)
        self.sent_sep = sep_best[1]

        # Auto-discover balanced appositive delimiter (`app_tok`, e.g. ','): occurs EVEN times in >=85% of sentences!
        app_best = (-1, -1)
        for tid in rank[:16]:
            tid = int(tid)
            if tid == self.sent_sep:
                continue
            even_s = act_s = 0
            for s in train_seqs[:300]:
                cur_c = 0
                for tok in s:
                    if tok == self.sent_sep:
                        if cur_c > 0:
                            act_s += 1
                            if (cur_c & 1) == 0:
                                even_s += 1
                        cur_c = 0
                    elif tok == tid:
                        cur_c += 1
            if act_s >= 30 and even_s * 100 >= act_s * 85:
                if even_s > app_best[0]:
                    app_best = (even_s, tid)
        self.app_tok = app_best[1]

        # Auto-discover structural/question-trigger delimiters (tokens occurring exactly once in >=95% of sequences!)
        sub_seqs = train_seqs[:400]
        n_sub = max(1, len(sub_seqs))
        self.once_toks = set()
        for tid in rank[:40]:
            tid = int(tid)
            c1 = sum(1 for s in sub_seqs if s.count(tid) == 1)
            if c1 * 100 >= 95 * n_sub:
                self.once_toks.add(tid)

        # Pure-integer unsupervised IDF over passage sentences + question-frame specificity!
        # Separates rare/content/OOD entity tokens from passage glue AND question-frame words
        # ("carry", "belongs", "unlocks", "kept") with ZERO hardcoded English word lists!
        df_sent = np.zeros(V, dtype=np.int64)
        df_q = np.zeros(V, dtype=np.int64)
        n_sents_tot = 0
        sep = self.sent_sep
        for s in train_seqs:
            st = 0
            last_sep = -1
            for i, tok in enumerate(s):
                if tok == sep:
                    if i > st:
                        n_sents_tot += 1
                        for u in set(s[st:i]):
                            df_sent[u] += 1
                    st = i + 1
                    last_sep = i
            if last_sep + 1 < len(s):
                # Tokens in question/answer suffix (before 1st once_tok if present, else suffix)
                q_end = len(s)
                for j in range(last_sep + 1, len(s)):
                    if s[j] in self.once_toks:
                        q_end = j
                        break
                for u in set(s[last_sep + 1 : q_end]):
                    df_q[u] += 1

        idf_w = np.zeros(V, dtype=np.int32)
        for i in range(V):
            if i == self.sent_sep or i == self.app_tok or i in self.once_toks:
                idf_w[i] = 0
            elif tf[i] == 0:
                # 100% unseen OOD entity token -> maximum entity weight!
                idf_w[i] = 256
            elif df_sent[i] == 0:
                # Only appears in questions/markers, never inside passage sentences
                idf_w[i] = 0
            else:
                # Pure-integer log2 IDF; downweight high-df sentence glue & frequent question-frame words
                if df_sent[i] * 4 >= n_sents_tot:
                    idf_w[i] = 0
                else:
                    base_idf = max(32, min(256, int(round(48.0 * math.log2(n_sents_tot / float(df_sent[i]))))))
                    if df_q[i] * 5 >= n_seq:
                        # Frequent question-frame word (e.g. "belongs", "unlocks", "door"): weak secondary tie-breaker
                        idf_w[i] = base_idf >> 2
                    else:
                        idf_w[i] = base_idf
        self.idf_w = idf_w

        # Entity-key flag for pair/singleton structural bits & v13 baseline fairness
        self.key_allowed = [bool(idf_w[i] >= 48) for i in range(V)]
        # Frequent structural glue (> 1.8% of corpus) or question-only markers excluded from entity candidates
        glue_thresh = max(20, int(0.018 * N))
        self.is_glue = [
            (tf[i] >= glue_thresh) or (i == self.sent_sep) or (i == self.app_tok)
            or (i in self.once_toks) or (tf[i] > 0 and df_sent[i] == 0)
            for i in range(V)
        ]

        if verbose and vocab is not None:
            s_nm = repr(vocab[self.sent_sep]) if self.sent_sep >= 0 else "None"
            a_nm = repr(vocab[self.app_tok]) if self.app_tok >= 0 else "None"
            o_nm = [vocab[i] for i in sorted(self.once_toks)]
            print(
                f"  v17 Unsupervised Discovery -> sent_sep={s_nm} | appositive_parity={a_nm} | "
                f"once_markers={o_nm} | idf_entities={sum(self.key_allowed)}/{V} (incl. 100% OOD)"
            )

    def _dice_64(self, a: int, b: int) -> int:
        pa, pb = int(self.sig_pop[a]), int(self.sig_pop[b])
        if pa == 0 or pb == 0:
            return 0
        ov = int(int(self.sig_u64[a] & self.sig_u64[b]).bit_count())
        return (ov << 7) // (pa + pb + 2)

    def _split_prior_sentences(self, seq: list[int], t: int) -> tuple[list[tuple[int, int]], int]:
        """Return list of (start, end) for completed sentences strictly before the active question/thought span."""
        sep = self.sent_sep
        sents = []
        st = 0
        for i in range(t):
            if seq[i] == sep:
                if i > st:
                    sents.append((st, i))
                st = i + 1
        return sents, st  # `st` is start of the current question+thought suffix!

    def extract_candidates(self, seq: list[int], t: int) -> list[tuple[int, list[int]]]:
        """
        Pure-integer POPCNT Span-Attention -> returns list of (cand_tok, active_role_bit_indices)
        for all candidates in the attention-matched passage span(s) + recent <thought> copy slots!
        ZERO fixed [-4..+4] offsets!
        """
        if t < 4:
            return []
        sents, q_start = self._split_prior_sentences(seq, t)
        if not sents:
            return []

        ka = self.key_allowed
        idf_w = self.idf_w
        glue = self.is_glue
        pos_tok = self.pos_tok
        app_tok = self.app_tok
        once_toks = self.once_toks
        NP = self.N_POS + 2  # 26 (0..23 seen POS, 24 = OOD/UNK, 25 = SENT_BOUNDARY)

        # 1. Segment the active question/thought suffix seq[q_start:t] by unsupervised `once_toks`!
        #    - Each segment collects its IDF-bearing tokens (`idf_w[w] > 0`).
        #    - If `seq[t-1]` is a mid-phrase key token (not in `once_toks`) and the current segment
        #      only has 1 token so far (e.g. `? <thought> jade` or `? jade`), retain the immediately
        #      preceding segment as secondary grounding so shared adjectives ("jade mask" vs "jade ring")
        #      disambiguate 100% cleanly!
        segs: list[list[int]] = []
        cur_seg: list[int] = []
        cur_ctx: list[int] = []
        for j in range(q_start, t):
            w = seq[j]
            if w in once_toks:
                if cur_seg:
                    segs.append(cur_seg)
                    cur_seg = []
            else:
                if idf_w[w] > 0:
                    cur_seg.append(w)
                cur_ctx.append(w)
        ended_at_marker = seq[t - 1] in once_toks
        if cur_seg:
            segs.append(cur_seg)
        if not segs:
            return []

        q_keys = segs[-1]
        # Secondary grounding segment ONLY when mid-phrase completing a 1-token prefix!
        prev_keys = segs[-2] if ((not ended_at_marker) and len(q_keys) == 1 and len(segs) >= 2) else []

        q_key_set = set(q_keys)
        prev_key_set = set(prev_keys)

        # 2. Score every completed prior sentence S_k by Pure-Integer IDF Entity Match + Contiguous Pair + POPCNT Dice!
        scored_sents = []
        max_ent_sc = 0
        for s_lo, s_hi in sents:
            ent_sc = 0
            hit_positions = []
            matched_q = set()
            matched_p = set()
            for p in range(s_lo, s_hi):
                wp = seq[p]
                if wp in q_key_set:
                    if wp not in matched_q:
                        ent_sc += int(idf_w[wp])
                        matched_q.add(wp)
                    hit_positions.append(p)
                if prev_key_set and wp in prev_key_set and wp not in matched_p:
                    ent_sc += int(idf_w[wp]) >> 1
                    matched_p.add(wp)
            if not hit_positions:
                continue
            # Contiguous 2-token query pair bonus (e.g. "jade mask" vs "jade ring", "brass door" vs "brass gate")
            if len(q_keys) >= 2:
                for qi in range(len(q_keys) - 1):
                    q0, q1 = q_keys[qi], q_keys[qi + 1]
                    if idf_w[q0] >= 48 and idf_w[q1] >= 32:
                        for p in range(s_lo, s_hi - 1):
                            if seq[p] == q0 and seq[p + 1] == q1:
                                ent_sc += 192
                                break
            if len(prev_keys) >= 2:
                for qi in range(len(prev_keys) - 1):
                    q0, q1 = prev_keys[qi], prev_keys[qi + 1]
                    if idf_w[q0] >= 48 and idf_w[q1] >= 32:
                        for p in range(s_lo, s_hi - 1):
                            if seq[p] == q0 and seq[p + 1] == q1:
                                ent_sc += 96
                                break
            # Pure-integer POPCNT syntactic overlap with query context (secondary tie-breaker)
            syn_sc = 0
            for qc in cur_ctx[-3:]:
                if self.sig_pop[qc] > 0:
                    mx_d = 0
                    for p in range(s_lo, s_hi):
                        d = self._dice_64(qc, seq[p])
                        if d > mx_d:
                            mx_d = d
                    syn_sc += (mx_d >> 3)

            if ent_sc > max_ent_sc:
                max_ent_sc = ent_sc
            scored_sents.append((ent_sc, syn_sc, s_lo, s_hi, hit_positions))

        if max_ent_sc <= 0:
            return []

        # Keep top-2 sentences sharing near-maximal entity match (within 48 of max_ent_sc,
        # so Hop-2 joins like "jade mask ->" ALWAYS retain BOTH the door span AND the person span!)
        top_sents = [x for x in scored_sents if x[0] >= max_ent_sc - 48]
        top_sents.sort(key=lambda x: (x[0], x[1]), reverse=True)
        best_sents = [(x[2], x[3], x[4]) for x in top_sents[:2]]

        # 3. For every non-glue candidate in matched span(s), build its 116-bit Dynamic Role Signature K_ctx(p)!
        prev_emitted = seq[t - 1]
        cand_map: dict[int, list[int]] = {}
        for s_lo, s_hi, hit_pos in best_sents:
            q_mid = hit_pos[0]
            # Track unsupervised balanced appositive parity inside sentence S*
            in_app = 0
            app_state = [0] * (s_hi - s_lo)
            for idx_s, p in enumerate(range(s_lo, s_hi)):
                if app_tok >= 0 and seq[p] == app_tok:
                    in_app ^= 1
                app_state[idx_s] = in_app

            for idx_s, p in enumerate(range(s_lo, s_hi)):
                w = seq[p]
                if glue[w] or (w in q_key_set):
                    continue
                pl1 = int(pos_tok[seq[p - 1]]) if p > s_lo else self.POS_BND
                pr1 = int(pos_tok[seq[p + 1]]) if (p + 1) < s_hi else self.POS_BND
                pl2 = int(pos_tok[seq[p - 2]]) if (p - 2) >= s_lo else self.POS_BND
                pr2 = int(pos_tok[seq[p + 2]]) if (p + 2) < s_hi else self.POS_BND

                bits = [
                    pl1,
                    NP + pr1,
                    2 * NP + pl2,
                    3 * NP + pr2,
                ]
                base = 4 * NP  # 104
                if p == s_lo: bits.append(base + 0)
                if p == s_hi - 1: bits.append(base + 1)
                if p < q_mid: bits.append(base + 2)
                if p > q_mid: bits.append(base + 3)
                if app_state[idx_s]: bits.append(base + 4)
                else: bits.append(base + 5)
                if p > s_lo and seq[p - 1] == prev_emitted:
                    bits.append(base + 6)
                left_ent = (p > s_lo) and ka[seq[p - 1]]
                right_ent = (p + 1 < s_hi) and ka[seq[p + 1]]
                if right_ent and not left_ent: bits.append(base + 7)      # pair 1st (adj)
                elif left_ent and not right_ent: bits.append(base + 8)   # pair 2nd (noun)
                elif (not left_ent) and (not right_ent): bits.append(base + 9)  # singleton entity (person)
                else: bits.append(base + 10)
                if not app_state[idx_s]:
                    bits.append(base + 11)

                if w not in cand_map:
                    cand_map[w] = bits

        # 4. Also expose recent <thought> copy slots (rel_lag = 2, 3, 4, 5 inside current suffix)
        base_rec = 4 * NP + 12  # 116
        for ri, lag in enumerate((2, 3, 4, 5)):
            pos_r = t - lag
            if pos_r >= q_start:
                w = seq[pos_r]
                if not glue[w]:
                    cand_map.setdefault(w, []).append(base_rec + ri)

        return list(cand_map.items())


class UnifiedV17TsetlinLM:
    """
    v17 Unified Pure-Integer Reasoning Engine:
      - Lexical + Unsupervised Popcount-POS clauses (W[n_C, V])
      - Bitwise POPCNT Span-Attention Dynamic Role-CAM (W_role[n_C, 120]):
        Zero fixed offsets, pure-integer bit-masked addition, Boltzmann Q16 training, zero backprop!
      - Guardrail 2 generation decoder: recency penalty strictly above max pointer boost inside
        <thought> traces so strong prompt salience never loops on adjectives!
    """

    def __init__(self, V: int, span_cam: POPCNTSpanAttentionCAM):
        self.V = V
        self.cam = span_cam
        self.key_to_cid: dict[tuple, int] = {}
        self.n_C = 0
        self.W: torch.Tensor | None = None
        self.W_role: torch.Tensor | None = None
        self.bias = torch.zeros(V, dtype=torch.int32)
        self.cid_is_ptr: torch.Tensor | None = None

    def _keys_for_step(self, seq: list[int], t: int) -> list[tuple]:
        t1 = seq[t - 1] if t >= 1 else -1
        t2 = seq[t - 2] if t >= 2 else -1
        t3 = seq[t - 3] if t >= 3 else -1
        t4 = seq[t - 4] if t >= 4 else -1
        t5 = seq[t - 5] if t >= 5 else -1
        pos = self.cam.pos_tok
        p1 = int(pos[t1]) if t1 >= 0 else self.cam.POS_OOD
        p2 = int(pos[t2]) if t2 >= 0 else self.cam.POS_OOD
        return [
            (0,),
            (1, t1),
            (2, t2, t1),
            (3, t3, t2, t1),
            (4, t3, t1),
            (5, t4, t1),
            (6, p2, p1),       # v15 Popcount-POS concept bigram
            (7, p1),           # v15 Popcount-POS unigram
            (12, t2),          # positional single-literal anchors (fire even when t1 is 100% OOD!)
            (13, t3),
            (14, t4),
            (15, t5),
        ]

    def build_samples(self, seqs: list[list[int]], discover: bool = False):
        samples = []
        if discover:
            freq = collections.Counter()
            for seq in seqs:
                for t in range(1, len(seq)):
                    for k in self._keys_for_step(seq, t):
                        freq[k] += 1
            for k, cnt in freq.most_common(12000):
                if cnt >= 2 or k[0] in (0, 1, 6, 7, 12, 13, 14, 15):
                    self.key_to_cid[k] = self.n_C
                    self.n_C += 1
            self.W = torch.zeros((self.n_C, self.V), dtype=torch.int32)
            self.W_role = torch.zeros((self.n_C, self.cam.N_ROLE_BITS), dtype=torch.int32)
            self.cid_is_ptr = torch.zeros(self.n_C, dtype=torch.bool)
            # Attach W_role strictly to positional anchor markers (1, 12, 13, 14, 15) — NOT global (0,)
            # or seen-entity POS (7, p1) — so pointer votes never leak into delimiter transitions ('->', '</thought>')!
            for k, cid in self.key_to_cid.items():
                if k[0] in (1, 12, 13, 14, 15):
                    self.cid_is_ptr[cid] = True

        g_get = self.key_to_cid.get
        for seq in seqs:
            for t in range(1, len(seq)):
                cids = [cid for k in self._keys_for_step(seq, t) if (cid := g_get(k)) is not None]
                f_idx = torch.tensor(cids, dtype=torch.long) if cids else None
                cands = self.cam.extract_candidates(seq, t)
                samples.append((f_idx, cands, seq[t], t, seq))
        return samples

    def fit(self, train_samples, epochs: int = 5, step_schedule=(16, 12, 8, 6, 4),
            w_clamp: int = 640, seed: int = 42, seen_vocab: torch.Tensor | None = None,
            drop_tok_mask: list[bool] | None = None, answer_only_after: set[int] | None = None):
        W = self.W
        W_role = self.W_role
        bias = self.bias
        V = self.V
        unseen_vocab = (~seen_vocab) if seen_vocab is not None else None
        cid_is_ptr = self.cid_is_ptr
        NP = self.cam.N_POS + 2
        pos_ood = self.cam.POS_OOD
        n_pos = self.cam.N_POS

        cid_drop = torch.zeros(self.n_C, dtype=torch.bool)
        if drop_tok_mask is not None:
            for k, cid in self.key_to_cid.items():
                if k[0] in (6, 7):
                    # Also drop seen POS clauses during OOD-simulation coin flips so positional anchors
                    # (12, '->'), (13, '<thought>'), etc. carry 100% of structural syntax on unseen OOD words!
                    cid_drop[cid] = True
                    continue
                for tok in k[1:]:
                    if 0 <= tok < V and drop_tok_mask[tok]:
                        cid_drop[cid] = True

        # Focus training heavily on QA/reasoning positions (and sample background passage positions)
        qa_samples = []
        bg_samples = []
        for smp in train_samples:
            _, _, _, t, seq = smp
            in_qa = False
            if answer_only_after is not None:
                for mk in answer_only_after:
                    if mk in seq[:t]:
                        in_qa = True
                        break
            else:
                in_qa = True
            if in_qa:
                qa_samples.append(smp)
            else:
                bg_samples.append(smp)

        rng = random.Random(seed)
        g_rng = torch.Generator().manual_seed(seed)

        for ep in range(epochs):
            step = step_schedule[min(ep, len(step_schedule) - 1)]
            ep_list = list(qa_samples)
            if bg_samples:
                ep_list.extend(rng.sample(bg_samples, min(len(bg_samples), len(qa_samples))))
            rng.shuffle(ep_list)

            for f_idx, cands, y, _, _ in ep_list:
                scores = bias.clone()
                do_ood_sim = bool(drop_tok_mask is not None and rng.random() < 0.5)
                if f_idx is not None:
                    if do_ood_sim:
                        f_use = f_idx[~cid_drop[f_idx]]
                    else:
                        f_use = f_idx
                    if len(f_use) > 0:
                        scores.add_(W[f_use].sum(dim=0, dtype=torch.int32))
                else:
                    f_use = None

                ptr_f = f_use[cid_is_ptr[f_use]] if (f_use is not None and len(f_use) > 0) else None
                cand_dict = {}
                y_ptr_score = 0
                if cands and ptr_f is not None and len(ptr_f) > 0:
                    q_vec = W_role[ptr_f].sum(dim=0, dtype=torch.int32)
                    for w, bits in cands:
                        # During OOD-simulation steps, randomly mask seen neighbor POS slots (< 24)
                        # to POS_OOD (24) — never touching SENT_BOUNDARY (25) — so W_role never cheats
                        # on seen entity POS clusters and transfers 100% zero-shot to OOD entities!
                        if do_ood_sim:
                            b_use = [
                                (b // NP) * NP + pos_ood
                                if (b < 4 * NP and (b % NP) < n_pos and rng.random() < 0.45)
                                else b
                                for b in bits
                            ]
                        else:
                            b_use = bits
                        s_add = int(q_vec[b_use].sum().item())
                        scores[w] += s_add
                        cand_dict[w] = b_use
                        if w == y:
                            y_ptr_score = s_add

                # OOD-target simulation: when y is a retrievable entity, simulate y being 100% unseen
                # (lexical score == 0) so W_role MUST beat every seen-entity lexical prior (e.g. after '</thought>')!
                sim_unseen_y = bool(do_ood_sim and drop_tok_mask is not None and drop_tok_mask[y] and (y in cand_dict))
                if sim_unseen_y:
                    scores[y] = y_ptr_score

                if unseen_vocab is not None:
                    scores[unseen_vocab] = -100000
                probs_q16 = int_boltzmann_probs_q16(scores)
                if unseen_vocab is not None:
                    probs_q16[unseen_vocab] = 0
                p_y = int(probs_q16[y].item())
                do_pos = int(torch.randint(0, 65536, (1,), generator=g_rng).item()) >= p_y
                r_vec = torch.randint(0, 65536, (V,), generator=g_rng, dtype=torch.int32)
                neg_mask = r_vec < probs_q16
                neg_mask[y] = False
                neg_ids = neg_mask.nonzero(as_tuple=True)[0]

                if not do_pos and len(neg_ids) == 0:
                    continue

                if do_pos:
                    if not sim_unseen_y:
                        bias[y] = max(-1024, min(1024, int(bias[y].item()) + step))
                        if f_use is not None and len(f_use) > 0:
                            W[f_use, y] = (W[f_use, y] + step).clamp(-w_clamp, w_clamp)
                    if ptr_f is not None and len(ptr_f) > 0 and y in cand_dict:
                        b_idx = torch.tensor(cand_dict[y], dtype=torch.long)
                        for ci in ptr_f.tolist():
                            W_role[ci, b_idx] = (W_role[ci, b_idx] + step).clamp(-w_clamp, w_clamp)

                if len(neg_ids) > 0:
                    bias[neg_ids] = (bias[neg_ids] - step).clamp(-1024, 1024)
                    if f_use is not None and len(f_use) > 0:
                        W[f_use[:, None], neg_ids[None, :]] = (
                            W[f_use[:, None], neg_ids[None, :]] - step
                        ).clamp(-w_clamp, w_clamp)
                    if ptr_f is not None and len(ptr_f) > 0 and cand_dict:
                        for wn in neg_ids.tolist():
                            if wn in cand_dict:
                                b_idx = torch.tensor(cand_dict[wn], dtype=torch.long)
                                for ci in ptr_f.tolist():
                                    W_role[ci, b_idx] = (W_role[ci, b_idx] - step).clamp(-w_clamp, w_clamp)

    def predict_scores(self, seq: list[int], t: int, thought_toks_emitted: set[int] | None = None,
                       apply_rep_guardrail: bool = False) -> torch.Tensor:
        """Pure-integer zero-float prediction with Guardrail-2 repetition protection inside <thought>."""
        scores = self.bias.clone()
        g_get = self.key_to_cid.get
        cids = [cid for k in self._keys_for_step(seq, t) if (cid := g_get(k)) is not None]
        ptr_cids = [c for c in cids if self.cid_is_ptr[c]]
        if cids:
            scores.add_(self.W[cids].sum(dim=0, dtype=torch.int32))
        max_ptr = 0
        if ptr_cids:
            cands = self.cam.extract_candidates(seq, t)
            if cands:
                q_vec = self.W_role[ptr_cids].sum(dim=0, dtype=torch.int32)
                for w, bits in cands:
                    s_add = int(q_vec[bits].sum().item())
                    scores[w] += s_add
                    if s_add > max_ptr:
                        max_ptr = s_add
        # Guardrail 2: inside <thought> traces, enforce integer recency penalty STRICTLY ABOVE max pointer boost
        if apply_rep_guardrail and thought_toks_emitted:
            pen = max(384, max_ptr + 128)
            for wt in thought_toks_emitted:
                scores[wt] -= pen
        return scores

    def generate_autonomous(self, prompt: list[int], max_new: int, eos_id: int,
                            thought_start: int | None = None, thought_end: int | None = None) -> list[int]:
        seq = list(prompt)
        in_thought = False
        thought_emitted: set[int] = set()
        for _ in range(max_new):
            sc = self.predict_scores(
                seq, len(seq),
                thought_toks_emitted=thought_emitted if in_thought else None,
                apply_rep_guardrail=in_thought,
            )
            nxt = int(sc.argmax().item())
            seq.append(nxt)
            if thought_start is not None and nxt == thought_start:
                in_thought = True
                thought_emitted.clear()
            elif thought_end is not None and nxt == thought_end:
                in_thought = False
                thought_emitted.clear()
            elif in_thought and (not self.cam.is_glue[nxt]):
                thought_emitted.add(nxt)
            if nxt == eos_id:
                break
        return seq[len(prompt):]


# ======================================================================================
# 3. MATCHED FP32 NEURAL CONTROL: CleanGPT CAUSAL TRANSFORMER (SDPA + SINUSOIDAL POS)
# ======================================================================================

class CleanGPTQA(nn.Module):
    """nanoGPT-style Pre-LN Causal Transformer with Sinusoidal PE (~250k params, SDPA)."""
    def __init__(self, V: int, d: int = 96, n_layers: int = 3, n_heads: int = 4, d_ff: int = 256, max_len: int = 192):
        super().__init__()
        self.d = d; self.n_heads = n_heads; self.max_len = max_len
        self.tok = nn.Embedding(V, d)
        nn.init.normal_(self.tok.weight, std=0.02)
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div) * 0.1
        pe[:, 1::2] = torch.cos(pos * div) * 0.1
        self.register_buffer("pe", pe)
        self.blocks = nn.ModuleList([nn.ModuleDict({
            "ln1": nn.LayerNorm(d), "qkv": nn.Linear(d, 3 * d, bias=False), "proj": nn.Linear(d, d, bias=False),
            "ln2": nn.LayerNorm(d), "fc1": nn.Linear(d, d_ff, bias=False), "fc2": nn.Linear(d_ff, d, bias=False),
        }) for _ in range(n_layers)])
        for blk in self.blocks:
            for k in ("qkv", "proj", "fc1", "fc2"):
                nn.init.normal_(blk[k].weight, std=0.02)
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        h = self.tok(x) + self.pe[:T].unsqueeze(0)
        hd = self.d // self.n_heads
        for blk in self.blocks:
            q, k, v = blk["qkv"](blk["ln1"](h)).chunk(3, dim=-1)
            q = q.view(B, T, self.n_heads, hd).transpose(1, 2)
            k = k.view(B, T, self.n_heads, hd).transpose(1, 2)
            v = v.view(B, T, self.n_heads, hd).transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            h = h + blk["proj"](y.transpose(1, 2).contiguous().view(B, T, self.d))
            h = h + blk["fc2"](F.gelu(blk["fc1"](blk["ln2"](h))))
        return self.head(self.ln_f(h))


def train_neural_qa(model: nn.Module, seqs: list[list[int]], V: int, steps: int = 500,
                    lr: float = 3e-3, is_deltanet: bool = False, qmark_id: int = -1,
                    seen_vocab: torch.Tensor | None = None):
    """Fair neural QA control: standard GPT/DeltaNet init + focused supervision on post-'?' answer/<thought> tokens."""
    torch.set_num_threads(1 if is_deltanet else 2)
    torch.manual_seed(42)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(42)
    bs = 16 if is_deltanet else 32
    unseen_vocab = (~seen_vocab) if seen_vocab is not None else None
    model.train()
    for st in range(1, steps + 1):
        lr_now = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * st / steps)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        batch = [rng.choice(seqs) for _ in range(bs)]
        L = max(len(s) for s in batch)
        X = torch.zeros((bs, L - 1), dtype=torch.long)
        Y = torch.full((bs, L - 1), -100, dtype=torch.long)
        for bi, s in enumerate(batch):
            X[bi, : len(s) - 1] = torch.tensor(s[:-1], dtype=torch.long)
            qm = s.index(qmark_id) if (qmark_id >= 0 and qmark_id in s) else len(s) - 4
            Y[bi, qm : len(s) - 1] = torch.tensor(s[qm + 1 :], dtype=torch.long)
        if is_deltanet:
            logits, _, _ = model(X)
        else:
            logits = model(X)
        if unseen_vocab is not None:
            logits = logits.masked_fill(unseen_vocab.view(1, 1, V), -1e9)
        loss = F.cross_entropy(logits.reshape(-1, V), Y.reshape(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.set_num_threads(2)


@torch.no_grad()
def eval_neural_1hop(model: nn.Module, prompts, targets, is_deltanet: bool = False) -> float:
    torch.set_num_threads(1 if is_deltanet else 2)
    model.eval()
    ok = 0
    for pr, (t0, t1) in zip(prompts, targets):
        if is_deltanet:
            x = torch.tensor([pr], dtype=torch.long)
            lg, st, cv = model(x)
            n0 = int(lg[0, -1].argmax().item())
            lg2, _, _ = model(torch.tensor([[n0]], dtype=torch.long), states=st, convs=cv)
            n1 = int(lg2[0, -1].argmax().item())
            out = (n0, n1)
        else:
            seq = list(pr)
            out_l = []
            for _ in range(2):
                x = torch.tensor([seq], dtype=torch.long)
                nxt = int(model(x)[0, -1].argmax().item())
                seq.append(nxt); out_l.append(nxt)
            out = tuple(out_l)
        if out == (t0, t1):
            ok += 1
    torch.set_num_threads(2)
    return 100.0 * ok / max(1, len(prompts))


@torch.no_grad()
def eval_neural_2hop(model: nn.Module, prompts, targets, eos_id: int, max_new: int = 10,
                     is_deltanet: bool = False) -> tuple[float, list]:
    torch.set_num_threads(1 if is_deltanet else 2)
    model.eval()
    ok = 0
    traces = []
    for i, (pr, tgt) in enumerate(zip(prompts, targets)):
        gen = []
        if is_deltanet:
            lg, st, cv = model(torch.tensor([pr], dtype=torch.long))
            nxt = int(lg[0, -1].argmax().item())
            gen.append(nxt)
            for _ in range(max_new - 1):
                if nxt == eos_id:
                    break
                lg, st, cv = model(torch.tensor([[nxt]], dtype=torch.long), states=st, convs=cv)
                nxt = int(lg[0, -1].argmax().item())
                gen.append(nxt)
        else:
            seq = list(pr)
            for _ in range(max_new):
                x = torch.tensor([seq], dtype=torch.long)
                nxt = int(model(x)[0, -1].argmax().item())
                seq.append(nxt); gen.append(nxt)
                if nxt == eos_id:
                    break
        ans = gen[-2] if (len(gen) >= 2 and gen[-1] == eos_id) else (gen[-1] if gen else -1)
        if ans == tgt:
            ok += 1
        if i < 2:
            traces.append((pr, gen, tgt))
    torch.set_num_threads(2)
    return 100.0 * ok / max(1, len(prompts)), traces


def eval_v13_1hop(tm: ReasoningTsetlinLM, prompts, targets) -> float:
    ok = 0
    for pr, (t0, t1) in zip(prompts, targets):
        seq = list(pr)
        out = []
        for _ in range(2):
            nxt = int(tm.predict_scores_int(seq).argmax().item())
            seq.append(nxt); out.append(nxt)
        if tuple(out) == (t0, t1):
            ok += 1
    return 100.0 * ok / max(1, len(prompts))


def eval_v13_2hop(tm: ReasoningTsetlinLM, prompts, targets, eos_id: int, max_new: int = 10):
    ok = 0
    for pr, tgt in zip(prompts, targets):
        seq = list(pr)
        gen = []
        for _ in range(max_new):
            nxt = int(tm.predict_scores_int(seq).argmax().item())
            seq.append(nxt); gen.append(nxt)
            if nxt == eos_id:
                break
        ans = gen[-2] if (len(gen) >= 2 and gen[-1] == eos_id) else (gen[-1] if gen else -1)
        if ans == tgt:
            ok += 1
    return 100.0 * ok / max(1, len(prompts))


def eval_v17_1hop(tm: UnifiedV17TsetlinLM, prompts, targets, eos_id: int) -> tuple[float, float]:
    ok = 0
    t0 = time.perf_counter()
    n_toks = 0
    for pr, (a0, a1) in zip(prompts, targets):
        gen = tm.generate_autonomous(pr, max_new=3, eos_id=eos_id)
        n_toks += len(gen)
        if len(gen) >= 2 and gen[0] == a0 and gen[1] == a1:
            ok += 1
    us = (time.perf_counter() - t0) * 1e6 / max(1, n_toks)
    return 100.0 * ok / max(1, len(prompts)), us


def eval_v17_2hop(tm: UnifiedV17TsetlinLM, prompts, targets, mid_items, eos_id: int,
                  t_start: int, t_end: int, max_new: int = 10):
    ok_ans = ok_hop1 = loops = 0
    traces = []
    t0 = time.perf_counter()
    n_toks = 0
    for i, (pr, tgt, mid) in enumerate(zip(prompts, targets, mid_items)):
        gen = tm.generate_autonomous(pr, max_new=max_new, eos_id=eos_id,
                                     thought_start=t_start, thought_end=t_end)
        n_toks += len(gen)
        ans = gen[-2] if (len(gen) >= 2 and gen[-1] == eos_id) else (gen[-1] if gen else -1)
        if ans == tgt:
            ok_ans += 1
        if len(gen) >= 3 and gen[0] == t_start and gen[1] == mid[0] and gen[2] == mid[1]:
            ok_hop1 += 1
        # Check for repetition loop inside <thought>
        if t_start in gen and t_end in gen:
            ti0, ti1 = gen.index(t_start) + 1, gen.index(t_end)
            seg = gen[ti0:ti1]
            if len(seg) != len(set(seg)):
                loops += 1
        elif len(gen) == max_new:
            loops += 1
        if i < 4:
            traces.append((pr, gen, mid, tgt))
    us = (time.perf_counter() - t0) * 1e6 / max(1, n_toks)
    n = max(1, len(prompts))
    return 100.0 * ok_ans / n, 100.0 * ok_hop1 / n, loops, us, traces


# ======================================================================================
# 4. MAIN BENCHMARK RUNNER (PROBES A, B, C: 1-HOP, 2-HOP, & EXTREME-DISTANCE EXTRAPOLATION)
# ======================================================================================

def run_v17_suite():
    vocab, stoi = build_qa_vocab()
    V = len(vocab)
    eos_id = stoi["<eos>"]
    qmark_id = stoi["?"]
    th_s = stoi["<thought>"]
    th_e = stoi["</thought>"]

    print("=" * 106)
    print(f"v17 UNIFIED PURE-BOOLEAN REASONING BENCHMARK (v15 Concepts + v16 POPCNT Span-Attn + Role-CAM + <thought>)")
    print(f"Open Vocab: {V} words (Seen + 100% Unseen OOD People, Items, Doors, & Distractor Places/Times)")
    print("=" * 106)

    # ==================================================================================
    # PROBE A: VARIABLE-DISTANCE PARAPHRASED 1-HOP PASSAGE QA (ACTIVE + PASSIVE + DISTRACTORS)
    # ==================================================================================
    print("\n" + "=" * 106)
    print("PROBE A — VARIABLE-DISTANCE PARAPHRASED 1-HOP PASSAGE QA (Active/Passive + Relative Distractors)")
    print("=" * 106)
    tr1_s, _, _, tr1_d = make_1hop_dataset(700, SEEN_PEOPLE, SEEN_ADJS, SEEN_NOUNS, SEEN_PLACES, SEEN_TIMES, stoi, seed=101)
    vs1_s, vs1_p, vs1_t, vs1_d = make_1hop_dataset(200, SEEN_PEOPLE, SEEN_ADJS, SEEN_NOUNS, SEEN_PLACES, SEEN_TIMES, stoi, seed=202)
    vo1_s, vo1_p, vo1_t, vo1_d = make_1hop_dataset(200, OOD_PEOPLE, OOD_ADJS, OOD_NOUNS, OOD_PLACES, OOD_TIMES, stoi, seed=303)
    vl1_s, vl1_p, vl1_t, vl1_d = make_1hop_dataset(200, OOD_PEOPLE, OOD_ADJS, OOD_NOUNS, OOD_PLACES, OOD_TIMES, stoi, seed=404, long_extrap=True)
    print(
        f"  Entity<->Attr Distance: Train=[{min(tr1_d)}..{max(tr1_d)}] (avg {np.mean(tr1_d):.1f}) | "
        f"Val-OOD=[{min(vo1_d)}..{max(vo1_d)}] (avg {np.mean(vo1_d):.1f}) | "
        f"Val-OOD-Long=[{min(vl1_d)}..{max(vl1_d)}] (avg {np.mean(vl1_d):.1f} toks!)"
    )

    seen_mask1 = torch.zeros(V, dtype=torch.bool)
    for s in tr1_s:
        for tok in s:
            seen_mask1[tok] = True
    cam1 = POPCNTSpanAttentionCAM(V, tr1_s, vocab, verbose=True)

    def _qa_focused_samples(samples, seed=42):
        qa_s, bg_s = [], []
        for smp in samples:
            t_i, sq_i = smp[-2], smp[-1]
            if qmark_id in sq_i[:t_i]:
                qa_s.append(smp)
            else:
                bg_s.append(smp)
        r = random.Random(seed)
        return qa_s + r.sample(bg_s, min(len(bg_s), len(qa_s)))

    # 1. Vanilla Tsetlin (no working memory)
    t0 = time.time()
    van1 = ReasoningTsetlinLM(V, wm_engine=None, eos_id=eos_id)
    van1.fit(_qa_focused_samples(van1.build_samples(tr1_s, discover=True)), epochs=5, seen_vocab=seen_mask1)
    print(
        f"  Vanilla Tsetlin (no WM)             | Val-Seen: {eval_v13_1hop(van1, vs1_p, vs1_t):5.1f}% | "
        f"Val-OOD: {eval_v13_1hop(van1, vo1_p, vo1_t):5.1f}% | Val-OOD-Long: {eval_v13_1hop(van1, vl1_p, vl1_t):5.1f}% | {time.time()-t0:.1f}s"
    )

    # 2. v13 Fixed-Offset CAM-WM ([-4..+4]) -> directly shows where fixed offsets break!
    t0 = time.time()
    wm_v13_1 = ExactCAMWorkingMemory(cam1.key_allowed)
    m_v13_1 = ReasoningTsetlinLM(V, wm_engine=wm_v13_1, eos_id=eos_id)
    m_v13_1.fit(_qa_focused_samples(m_v13_1.build_samples(tr1_s, discover=True)), epochs=5, seen_vocab=seen_mask1, drop_tok_mask=cam1.key_allowed)
    print(
        f"  v13 Fixed-Offset CAM-WM ([-4..+4])  | Val-Seen: {eval_v13_1hop(m_v13_1, vs1_p, vs1_t):5.1f}% | "
        f"Val-OOD: {eval_v13_1hop(m_v13_1, vo1_p, vo1_t):5.1f}% | Val-OOD-Long: {eval_v13_1hop(m_v13_1, vl1_p, vl1_t):5.1f}% | {time.time()-t0:.1f}s"
    )

    # 3. Matched FP32 CleanGPT Causal Transformer (~277k params)
    t0 = time.time()
    tf1 = CleanGPTQA(V, d=96, n_layers=3, n_heads=4, d_ff=256)
    train_neural_qa(tf1, tr1_s, V, steps=550, lr=3e-3, qmark_id=qmark_id, seen_vocab=seen_mask1)
    print(
        f"  FP32 CleanGPT ({sum(p.numel() for p in tf1.parameters())//1000}k, 550 st)       | Val-Seen: {eval_neural_1hop(tf1, vs1_p, vs1_t):5.1f}% | "
        f"Val-OOD: {eval_neural_1hop(tf1, vo1_p, vo1_t):5.1f}% | Val-OOD-Long: {eval_neural_1hop(tf1, vl1_p, vl1_t):5.1f}% | {time.time()-t0:.1f}s"
    )

    # 4. v17 Unified (POPCNT Span-Attention + Dynamic Role-CAM, ZERO fixed offsets!)
    t0 = time.time()
    v17_1 = UnifiedV17TsetlinLM(V, cam1)
    v17_1.fit(
        v17_1.build_samples(tr1_s, discover=True), epochs=5, seen_vocab=seen_mask1,
        drop_tok_mask=cam1.key_allowed, answer_only_after={qmark_id},
    )
    a_vs, _ = eval_v17_1hop(v17_1, vs1_p, vs1_t, eos_id)
    a_vo, us1 = eval_v17_1hop(v17_1, vo1_p, vo1_t, eos_id)
    a_vl, _ = eval_v17_1hop(v17_1, vl1_p, vl1_t, eos_id)
    print(
        f"  v17 Unified POPCNT-Attn + Role-CAM  | Val-Seen: {a_vs:5.1f}% | "
        f"Val-OOD: {a_vo:5.1f}% | Val-OOD-Long: {a_vl:5.1f}% | {us1:5.0f} us/tok | {time.time()-t0:.1f}s"
    )

    # ==================================================================================
    # PROBE B & C: VARIABLE-DISTANCE PARAPHRASED 2-HOP MULTI-HOP QA (<thought> + EXTREME EXTRAP)
    # ==================================================================================
    print("\n" + "=" * 106)
    print("PROBE B & C — VARIABLE-DISTANCE PARAPHRASED 2-HOP MULTI-HOP QA (Autonomous <thought> + Extreme Long Extrap)")
    print("=" * 106)
    tr2_s, _, _, _, tr2_d = make_2hop_dataset(900, SEEN_PEOPLE, SEEN_ADJS, SEEN_NOUNS, SEEN_DOOR_ADJS, SEEN_PLACES, SEEN_TIMES, stoi, seed=501, use_thought=True)
    vs2_s, vs2_p, vs2_t, vs2_m, vs2_d = make_2hop_dataset(200, SEEN_PEOPLE, SEEN_ADJS, SEEN_NOUNS, SEEN_DOOR_ADJS, SEEN_PLACES, SEEN_TIMES, stoi, seed=602, use_thought=True)
    vo2_s, vo2_p, vo2_t, vo2_m, vo2_d = make_2hop_dataset(200, OOD_PEOPLE, OOD_ADJS, OOD_NOUNS, OOD_DOOR_ADJS, OOD_PLACES, OOD_TIMES, stoi, seed=703, use_thought=True)
    vl2_s, vl2_p, vl2_t, vl2_m, vl2_d = make_2hop_dataset(200, OOD_PEOPLE, OOD_ADJS, OOD_NOUNS, OOD_DOOR_ADJS, OOD_PLACES, OOD_TIMES, stoi, seed=804, use_thought=True, long_extrap=True)

    # Also build Direct-Answer [No <thought>] split to re-verify Depth Wall on variable-distance prose!
    tr2d_s, _, _, _, _ = make_2hop_dataset(900, SEEN_PEOPLE, SEEN_ADJS, SEEN_NOUNS, SEEN_DOOR_ADJS, SEEN_PLACES, SEEN_TIMES, stoi, seed=501, use_thought=False)
    vo2d_s, vo2d_p, vo2d_t, vo2d_m, _ = make_2hop_dataset(200, OOD_PEOPLE, OOD_ADJS, OOD_NOUNS, OOD_DOOR_ADJS, OOD_PLACES, OOD_TIMES, stoi, seed=703, use_thought=False)

    print(
        f"  Hop1/Hop2 Distance: Train=({np.mean([x[0] for x in tr2_d]):.1f}, {np.mean([x[1] for x in tr2_d]):.1f}) | "
        f"Val-OOD=({np.mean([x[0] for x in vo2_d]):.1f}, {np.mean([x[1] for x in vo2_d]):.1f}) | "
        f"Val-OOD-Long=({np.mean([x[0] for x in vl2_d]):.1f}, {np.mean([x[1] for x in vl2_d]):.1f} toks, max={max(max(x) for x in vl2_d)}!)"
    )

    seen_mask2 = torch.zeros(V, dtype=torch.bool)
    for s in tr2_s:
        for tok in s:
            seen_mask2[tok] = True
    cam2 = POPCNTSpanAttentionCAM(V, tr2_s, vocab, verbose=True)

    # 1. Vanilla Tsetlin (no WM, <thought>)
    t0 = time.time()
    van2 = ReasoningTsetlinLM(V, wm_engine=None, eos_id=eos_id)
    van2.fit(_qa_focused_samples(van2.build_samples(tr2_s, discover=True)), epochs=5, seen_vocab=seen_mask2)
    print(
        f"  Vanilla Tsetlin (<thought>, no WM)  | Val-Seen: {eval_v13_2hop(van2, vs2_p, vs2_t, eos_id):5.1f}% | "
        f"Val-OOD: {eval_v13_2hop(van2, vo2_p, vo2_t, eos_id):5.1f}% | Val-OOD-Long: {eval_v13_2hop(van2, vl2_p, vl2_t, eos_id):5.1f}% | {time.time()-t0:.1f}s"
    )

    # 2. v13 Fixed-Offset CAM-WM ([-4..+4], <thought>)
    t0 = time.time()
    wm_v13_2 = ExactCAMWorkingMemory(cam2.key_allowed)
    m_v13_2 = ReasoningTsetlinLM(V, wm_engine=wm_v13_2, eos_id=eos_id)
    m_v13_2.fit(_qa_focused_samples(m_v13_2.build_samples(tr2_s, discover=True)), epochs=5, seen_vocab=seen_mask2, drop_tok_mask=cam2.key_allowed)
    print(
        f"  v13 Fixed-Offset CAM-WM ([-4..+4])  | Val-Seen: {eval_v13_2hop(m_v13_2, vs2_p, vs2_t, eos_id):5.1f}% | "
        f"Val-OOD: {eval_v13_2hop(m_v13_2, vo2_p, vo2_t, eos_id):5.1f}% | Val-OOD-Long: {eval_v13_2hop(m_v13_2, vl2_p, vl2_t, eos_id):5.1f}% | {time.time()-t0:.1f}s"
    )

    # 3. Matched FP32 Gated-DeltaNet (~237k params, <thought>)
    t0 = time.time()
    dn2 = GatedDeltaNetLM(V=V, d=88, n_layers=3, n_heads=4, d_ff=124, ternary=False)
    train_neural_qa(dn2, tr2_s, V, steps=160, lr=3e-3, is_deltanet=True, qmark_id=qmark_id, seen_vocab=seen_mask2)
    dn_vs, _ = eval_neural_2hop(dn2, vs2_p, vs2_t, eos_id, is_deltanet=True)
    dn_vo, _ = eval_neural_2hop(dn2, vo2_p, vo2_t, eos_id, is_deltanet=True)
    dn_vl, _ = eval_neural_2hop(dn2, vl2_p, vl2_t, eos_id, is_deltanet=True)
    print(
        f"  FP32 Gated-DeltaNet ({sum(p.numel() for p in dn2.parameters())//1000}k, 160 st)  | Val-Seen: {dn_vs:5.1f}% | "
        f"Val-OOD: {dn_vo:5.1f}% | Val-OOD-Long: {dn_vl:5.1f}% | {time.time()-t0:.1f}s"
    )

    # 4. Matched FP32 CleanGPT Causal Transformer (~277k params, <thought>)
    t0 = time.time()
    tf2 = CleanGPTQA(V, d=96, n_layers=3, n_heads=4, d_ff=256)
    train_neural_qa(tf2, tr2_s, V, steps=650, lr=3e-3, is_deltanet=False, qmark_id=qmark_id, seen_vocab=seen_mask2)
    tf_vs, _ = eval_neural_2hop(tf2, vs2_p, vs2_t, eos_id)
    tf_vo, _ = eval_neural_2hop(tf2, vo2_p, vo2_t, eos_id)
    tf_vl, _ = eval_neural_2hop(tf2, vl2_p, vl2_t, eos_id)
    print(
        f"  FP32 CleanGPT ({sum(p.numel() for p in tf2.parameters())//1000}k, 650 st)       | Val-Seen: {tf_vs:5.1f}% | "
        f"Val-OOD: {tf_vo:5.1f}% | Val-OOD-Long: {tf_vl:5.1f}% | {time.time()-t0:.1f}s"
    )

    # 5. v17 Unified Direct (NO <thought> — Depth Wall verification!)
    t0 = time.time()
    v17_2d = UnifiedV17TsetlinLM(V, cam2)
    v17_2d.fit(
        v17_2d.build_samples(tr2d_s, discover=True), epochs=4, seen_vocab=seen_mask2,
        drop_tok_mask=cam2.key_allowed, answer_only_after={qmark_id},
    )
    d_vo, _, _, _, _ = eval_v17_2hop(v17_2d, vo2d_p, vo2d_t, vo2d_m, eos_id, th_s, th_e, max_new=3)
    print(f"  v17 Unified Direct (NO <thought>)   | Val-OOD Direct: {d_vo:5.1f}% (confirms Depth Wall!) | {time.time()-t0:.1f}s")

    # 6. v17 Unified FULL (v15 Concepts + v16 POPCNT Span-Attention + Dynamic Role-CAM + <thought>!)
    t0 = time.time()
    v17_2 = UnifiedV17TsetlinLM(V, cam2)
    v17_2.fit(
        v17_2.build_samples(tr2_s, discover=True), epochs=5, seen_vocab=seen_mask2,
        drop_tok_mask=cam2.key_allowed, answer_only_after={qmark_id},
    )
    vs_ans, vs_h1, vs_lp, _, _ = eval_v17_2hop(v17_2, vs2_p, vs2_t, vs2_m, eos_id, th_s, th_e)
    vo_ans, vo_h1, vo_lp, us2, vo_traces = eval_v17_2hop(v17_2, vo2_p, vo2_t, vo2_m, eos_id, th_s, th_e)
    vl_ans, vl_h1, vl_lp, _, vl_traces = eval_v17_2hop(v17_2, vl2_p, vl2_t, vl2_m, eos_id, th_s, th_e)
    nnz_w = int((v17_2.W != 0).sum().item())
    nnz_r = int((v17_2.W_role != 0).sum().item())
    kb_v17 = (nnz_w * 2 + nnz_r * 2 + V * 12) / 1024.0
    print(
        f"  v17 Unified POPCNT+Role-CAM+<thgt>  | Val-Seen: {vs_ans:5.1f}% (Hop1={vs_h1:5.1f}%) | "
        f"Val-OOD: {vo_ans:5.1f}% (Hop1={vo_h1:5.1f}%, loops={vo_lp}) | "
        f"Val-OOD-Long: {vl_ans:5.1f}% (Hop1={vl_h1:5.1f}%, loops={vl_lp}) | "
        f"{kb_v17:.1f} KB | {us2:5.0f} us/tok | {time.time()-t0:.1f}s"
    )

    print("\n--- Sample Autonomous v17 Zero-Float 2-Hop <thought> Traces (100% Unseen OOD Entities + Distractors) ---")
    for idx_t, (pr, gen, mid, tgt) in enumerate(vo_traces[:3]):
        p_str = " ".join(vocab[w] for w in pr)
        g_str = " ".join(vocab[w] for w in gen if w != eos_id)
        print(f"  [Val-OOD #{idx_t+1}] Passage+Q: {p_str}")
        print(f"    -> Rollout: {g_str}   [True: {vocab[mid[0]]} {vocab[mid[1]]} -> {vocab[tgt]}]")

    print("\n--- Sample Autonomous v17 Extreme-Distance Extrapolation Traces (Val-OOD-Long: 17-22 Tok Distractors!) ---")
    for idx_t, (pr, gen, mid, tgt) in enumerate(vl_traces[:2]):
        p_str = " ".join(vocab[w] for w in pr)
        g_str = " ".join(vocab[w] for w in gen if w != eos_id)
        print(f"  [Val-OOD-Long #{idx_t+1}] Passage+Q: {p_str}")
        print(f"    -> Rollout: {g_str}   [True: {vocab[mid[0]]} {vocab[mid[1]]} -> {vocab[tgt]}]")


if __name__ == "__main__":
    run_v17_suite()
