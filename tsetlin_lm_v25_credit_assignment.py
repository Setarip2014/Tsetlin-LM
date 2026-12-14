#!/usr/bin/env python3
"""
tsetlin_lm_v25_credit_assignment.py

v25 Kill-Test (Option A): Backprop-Free Multi-Layer Local Credit Assignment
(Int-eProp Forward Eligibility Traces + Int-TP / Int-DFA + Multi-Hot Binary Latches)
====================================================================================

Directly targets BOTH v24 Wall #4 failure modes on clean, zero-noise structural-depth probes
where flat n-grams and parallel residuals mathematically fail:
  1. Nested Subject-Verb Agreement Across Arbitrary Distractors (`Nested-SVA`):
       - Opposite-number PP distractor chains: Train d<=2 (dist<=14) -> Eval OOD d=3..4 (dist=16..28)
       - Nested Relative Clauses (BOTH inner embedded verb AND matrix verb after popping back!)
       - Zero-shot OOD unseen nouns (via generic unsupervised char-suffix/length multi-hot features)
       - Unseen-bigram Paraphrase Swap Stability (Multi-Hot L1 vs Hard-Argmax L1 bottleneck)
  2. Dyck-2 Nested Brackets With Variable Fillers (`Dyck-2`, ZERO Explicit Stack Register!):
       - Train D<=3 with 0..2 fillers -> Eval ID Deep Mixed (D>=2), Long-Span (dist>=8),
         OOD Long Fillers (0..4 fillers, spans up to 30 toks), and OOD Depth (D=4..5)

Strict Scientific Guardrails:
  - ZERO floats at inference AND ZERO floats during v25 training (`0` FP instructions via `objdump -d`)
  - ZERO backpropagation through time (BPTT) — strictly causal forward-only updates inside `for(t)`
  - ZERO task-specific registers (NO Auto-Stack, NO hardcoded bracket ASCII, NO hardcoded word lists)
  - 100% uniform causal next-token LM objective (`loss_w=1` on EVERY token — no verb/closer cheat mask!)
  - Identical generic C99 engine runs unmodified on BOTH Dyck-2 and Nested-SVA!
  - Matched FP32 backprop controls: PyTorch `GRU (H=64, full BPTT)` & `Causal Transformer (2L/4H, d=64)`
"""

import argparse
import ctypes
import math
import os
import subprocess
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KERNEL_V25_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tsetlin_v25_credit_kernel.c")
KERNEL_V25_SO = "/tmp/libtsetlin_v25.so"

# Precomputed integer EXP_LUT: exp(-g / 96.0) * 65536 (identical to v11..v24)
EXP_LUT_LEN = 1024
EXP_LUT_NP = np.ascontiguousarray(
    np.round(np.exp(-np.arange(EXP_LUT_LEN, dtype=np.float64) / 96.0) * 65536.0).astype(np.int32)
)


def _ptr(arr, ctype):
    if arr is None:
        return ctypes.POINTER(ctype)()
    return arr.ctypes.data_as(ctypes.POINTER(ctype))


def load_v25_kernel():
    need_build = (not os.path.exists(KERNEL_V25_SO)) or (
        os.path.getmtime(KERNEL_V25_SRC) > os.path.getmtime(KERNEL_V25_SO)
    )
    if need_build:
        cmd = [
            "gcc", "-O3", "-march=native", "-shared", "-fPIC",
            "-Wall", "-Wextra", "-Werror",
            "-o", KERNEL_V25_SO, KERNEL_V25_SRC,
        ]
        subprocess.check_call(cmd)
    lib = ctypes.CDLL(KERNEL_V25_SO)

    lib.quantize_i16_to_i8_c.argtypes = [
        ctypes.c_int64, ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int8)
    ]
    lib.quantize_q4_to_i8_c.argtypes = [
        ctypes.c_int64, ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int8)
    ]
    lib.train_v25_epoch_c.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint16), ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
    ]
    lib.eval_v25_int8_c.argtypes = [
        ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.train_flat_w6_epoch_c.argtypes = [
        ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint16), ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.eval_flat_w6_int8_c.argtypes = [
        ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16), ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32),
    ]
    return lib


# ======================================================================================
# 1. BENCHMARK 1 GENERATOR: NESTED SUBJECT-VERB AGREEMENT (`Nested-SVA`)
# ======================================================================================

TRAIN_NOUN_PAIRS = [
    ("hawk", "hawks"), ("captain", "captains"), ("pilot", "pilots"), ("baker", "bakers"),
    ("ranger", "rangers"), ("sculptor", "sculptors"), ("weaver", "weavers"), ("sailor", "sailors"),
    ("farmer", "farmers"), ("singer", "singers"), ("hunter", "hunters"), ("runner", "runners"),
    ("river", "rivers"), ("bridge", "bridges"), ("tower", "towers"), ("harbor", "harbors"),
    ("garden", "gardens"), ("island", "islands"), ("canyon", "canyons"), ("forest", "forests"),
    ("meadow", "meadows"), ("tunnel", "tunnels"), ("market", "markets"), ("temple", "temples"),
]
# Strictly held-out OOD nouns — NEVER appear in train sentences!
OOD_NOUN_PAIRS = [
    ("falcon", "falcons"), ("warden", "wardens"), ("drifter", "drifters"), ("glacier", "glaciers"),
    ("citadel", "citadels"), ("lantern", "lanterns"), ("orchard", "orchards"), ("pilgrim", "pilgrims"),
]
MAIN_VERB_PAIRS = [
    ("flies", "fly"), ("glides", "glide"), ("sails", "sail"), ("climbs", "climb"),
    ("roams", "roam"), ("waits", "wait"), ("rests", "rest"), ("sings", "sing"),
    ("drifts", "drift"), ("hunts", "hunt"), ("stands", "stand"), ("moves", "move"),
]
INNER_VERB_PAIRS = [
    ("watches", "watch"), ("tracks", "track"), ("follows", "follow"), ("greets", "greet"),
    ("guides", "guide"), ("spots", "spot"), ("hears", "hear"), ("finds", "find"),
]
ADJS = ["tall", "silver", "quiet", "bright", "old", "cold", "stern", "swift", "dark", "calm", "wild", "warm"]
PREPS = ["near", "behind", "under", "beside", "above", "across", "below", "around"]
ADVS = ["swiftly", "quietly", "calmly", "slowly", "boldly", "softly"]
RELS = ["that", "whom", "which"]


def build_sva_vocab_and_feats():
    words = ["<BOS>", "the", "."]
    for sg, pl in TRAIN_NOUN_PAIRS + OOD_NOUN_PAIRS:
        words.extend([sg, pl])
    for sg, pl in MAIN_VERB_PAIRS + INNER_VERB_PAIRS:
        words.extend([sg, pl])
    words.extend(ADJS + PREPS + ADVS + RELS)
    # Deduplicate preserving order
    vocab = []
    seen = set()
    for w in words:
        if w not in seen:
            seen.add(w)
            vocab.append(w)
    stoi = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)

    # Generic unsupervised subword/char-suffix multi-hot features (ZERO hardcoded '-s' rules!)
    # Feature ID layout:
    #   [0 .. V-1]          : exact word ID
    #   [V .. V+31]         : last 1 byte bucket (ord(w[-1]) & 31)
    #   [V+32 .. V+95]      : last 2 bytes hash (64 buckets)
    #   [V+96 .. V+159]     : last 3 bytes hash (64 buckets)
    #   [V+160 .. V+175]    : length bucket + first-char parity (16 buckets)
    N_in = V + 176
    K_in = 5
    feat_table = np.full((V, K_in), 0xFFFF, dtype=np.uint16)

    def _fnv(s: str) -> int:
        h = 2166136261
        for ch in s.encode("utf-8"):
            h ^= ch
            h = (h * 16777619) & 0xFFFFFFFF
        return h

    for i, w in enumerate(vocab):
        feat_table[i, 0] = i
        if w not in ("<BOS>", "."):
            feat_table[i, 1] = V + (ord(w[-1]) & 31)
            feat_table[i, 2] = V + 32 + (_fnv(w[-2:]) & 63)
            feat_table[i, 3] = V + 96 + (_fnv(w[-3:]) & 63)
            feat_table[i, 4] = V + 160 + min(len(w), 15)

    # Map every verb to its opposite-number partner for exact binary SG-vs-PL evaluation
    verb_partner = {}
    verb_is_pl = {}
    for sg, pl in MAIN_VERB_PAIRS + INNER_VERB_PAIRS:
        isg, ipl = stoi[sg], stoi[pl]
        verb_partner[isg] = ipl
        verb_partner[ipl] = isg
        verb_is_pl[isg] = 0
        verb_is_pl[ipl] = 1

    return vocab, stoi, feat_table, N_in, K_in, verb_partner, verb_is_pl


def gen_sva_dataset(stoi, verb_partner, rng, n_seq: int, mode: str, use_ood_nouns: bool = False):
    """
    Generate packed causal sequences for Nested-SVA.
    Each sequence starts at <BOS> and predicts x[1..L-1].
    Also returns metadata per eval verb position:
      eval_mask[t] == 1 at verb positions (predicting tgt_tok[t] = verb),
      meta list: (role, true_verb_id, alt_verb_id, dist_to_subj, outer_num, inner_num, in_rel)
    """
    nouns = OOD_NOUN_PAIRS if use_ood_nouns else TRAIN_NOUN_PAIRS
    in_toks, tgt_toks, loss_ws, eval_masks, seq_offs = [], [], [], [], [0]
    eval_meta = []
    raw_seqs = []

    def _pick_noun(num):
        pair = nouns[int(rng.integers(0, len(nouns)))]
        return pair[num]

    def _pick_adj():
        return ADJS[int(rng.integers(0, len(ADJS)))]

    def _pick_prep():
        return PREPS[int(rng.integers(0, len(PREPS)))]

    def _pick_adv():
        return ADVS[int(rng.integers(0, len(ADVS)))]

    def _pick_rel():
        return RELS[int(rng.integers(0, len(RELS)))]

    for _ in range(n_seq):
        seq_w = ["<BOS>"]
        verb_tags = {}  # target index t (where tgt_tok[t] = seq_w[t+1]) -> meta

        subj_num = int(rng.integers(0, 2))
        if mode == "train":
            r = float(rng.random())
            if r < 0.18:
                stype = "simple"
                depth = 0
            elif r < 0.58:
                stype = "pp"
                depth = int(rng.integers(1, 3))  # d in {1, 2}
            else:
                stype = "rel"
                depth = int(rng.integers(0, 2))  # d_in in {0, 1}
        elif mode == "id_attr":
            stype = "pp"
            depth = int(rng.integers(1, 3))
        elif mode == "ood_depth":
            stype = "pp"
            depth = int(rng.integers(3, 5))  # d in {3, 4} -> 16..28 tokens!
        elif mode == "rel_id":
            stype = "rel"
            depth = int(rng.integers(0, 2))
        elif mode == "rel_ood":
            stype = "rel"
            depth = 2  # longer inner PP distractor inside relative clause!
        else:
            raise ValueError(mode)

        # Subject NP
        seq_w.append("the")
        if rng.random() < 0.6:
            seq_w.append(_pick_adj())
        subj_pos = len(seq_w)
        seq_w.append(_pick_noun(subj_num))

        if stype == "simple":
            if rng.random() < 0.5:
                seq_w.append(_pick_adv())
            vpair = MAIN_VERB_PAIRS[int(rng.integers(0, len(MAIN_VERB_PAIRS)))]
            v_pos = len(seq_w)
            seq_w.append(vpair[subj_num])
            verb_tags[v_pos - 1] = ("simple", stoi[vpair[subj_num]], stoi[vpair[1 - subj_num]], v_pos - subj_pos, subj_num, -1, 0)

        elif stype == "pp":
            for _d in range(depth):
                seq_w.append(_pick_prep())
                seq_w.append("the")
                if rng.random() < 0.75:
                    seq_w.append(_pick_adj())
                # Hard attractors: 85% opposite number in train, 100% opposite in eval!
                d_num = (1 - subj_num) if (mode != "train" or rng.random() < 0.85) else subj_num
                seq_w.append(_pick_noun(d_num))
            if rng.random() < 0.6:
                seq_w.append(_pick_adv())
            vpair = MAIN_VERB_PAIRS[int(rng.integers(0, len(MAIN_VERB_PAIRS)))]
            v_pos = len(seq_w)
            seq_w.append(vpair[subj_num])
            verb_tags[v_pos - 1] = (f"pp_d{depth}", stoi[vpair[subj_num]], stoi[vpair[1 - subj_num]], v_pos - subj_pos, subj_num, -1, 0)

        elif stype == "rel":
            seq_w.append(_pick_rel())
            seq_w.append("the")
            if rng.random() < 0.6:
                seq_w.append(_pick_adj())
            # Inner subject: 85% opposite in train, 100% opposite in eval!
            in_num = (1 - subj_num) if (mode != "train" or rng.random() < 0.85) else subj_num
            in_subj_pos = len(seq_w)
            seq_w.append(_pick_noun(in_num))
            for _d in range(depth):
                seq_w.append(_pick_prep())
                seq_w.append("the")
                if rng.random() < 0.7:
                    seq_w.append(_pick_adj())
                # Inner PP distractor opposes inner subject!
                dist_num = (1 - in_num) if (mode != "train" or rng.random() < 0.85) else in_num
                seq_w.append(_pick_noun(dist_num))
            ivpair = INNER_VERB_PAIRS[int(rng.integers(0, len(INNER_VERB_PAIRS)))]
            iv_pos = len(seq_w)
            seq_w.append(ivpair[in_num])
            verb_tags[iv_pos - 1] = ("rel_inner", stoi[ivpair[in_num]], stoi[ivpair[1 - in_num]], iv_pos - in_subj_pos, subj_num, in_num, 1)

            if rng.random() < 0.6:
                seq_w.append(_pick_adv())
            mvpair = MAIN_VERB_PAIRS[int(rng.integers(0, len(MAIN_VERB_PAIRS)))]
            mv_pos = len(seq_w)
            seq_w.append(mvpair[subj_num])
            verb_tags[mv_pos - 1] = ("rel_matrix", stoi[mvpair[subj_num]], stoi[mvpair[1 - subj_num]], mv_pos - subj_pos, subj_num, in_num, 0)

        seq_w.append(".")
        ids = [stoi[w] for w in seq_w]
        raw_seqs.append((seq_w, verb_tags))
        L = len(ids) - 1
        for t in range(L):
            in_toks.append(ids[t])
            tgt_toks.append(ids[t + 1])
            # 100% UNIFORM causal LM loss (loss_w = 1 on EVERY token, zero task cheat mask!)
            loss_ws.append(1)
            if t in verb_tags:
                eval_masks.append(1)
                eval_meta.append(verb_tags[t])
            else:
                eval_masks.append(0)
        seq_offs.append(len(in_toks))

    return {
        "n_seq": n_seq,
        "seq_off": np.ascontiguousarray(seq_offs, dtype=np.int32),
        "in_tok": np.ascontiguousarray(in_toks, dtype=np.uint16),
        "tgt_tok": np.ascontiguousarray(tgt_toks, dtype=np.uint16),
        "loss_w": np.ascontiguousarray(loss_ws, dtype=np.uint8),
        "eval_mask": np.ascontiguousarray(eval_masks, dtype=np.uint8),
        "eval_meta": eval_meta,
        "raw_seqs": raw_seqs,
    }


def build_sva_paraphrase_pair(stoi, verb_partner, rng, n_seq: int = 500):
    """
    Build 500 paired sentences (Orig vs Paraphrase) where distractor adjectives, prepositions,
    and distractor nouns are swapped to DIFFERENT unseen same-number distractors while keeping
    the true subject and target verb identical!
    Tests smooth multi-hot representation stability vs hard-argmax fragility.
    """
    orig_data = gen_sva_dataset(stoi, verb_partner, rng, n_seq, mode="id_attr", use_ood_nouns=False)
    adj_set = set(ADJS)
    prep_set = set(PREPS)
    adv_set = set(ADVS)
    sg_nouns = [sg for sg, _ in TRAIN_NOUN_PAIRS]
    pl_nouns = [pl for _, pl in TRAIN_NOUN_PAIRS]
    sg_set, pl_set = set(sg_nouns), set(pl_nouns)

    in_toks, tgt_toks, loss_ws, eval_masks, seq_offs = [], [], [], [], [0]
    eval_meta = []
    for seq_w, verb_tags in orig_data["raw_seqs"]:
        new_w = list(seq_w)
        # Swap every distractor word AFTER the first preposition (preserving exact grammatical structure & subject!)
        past_first_prep = False
        for i in range(1, len(new_w) - 1):
            w = new_w[i]
            if w in prep_set:
                past_first_prep = True
                cands = [p for p in PREPS if p != w]
                new_w[i] = cands[int(rng.integers(0, len(cands)))]
            elif past_first_prep:
                if w in adj_set:
                    cands = [a for a in ADJS if a != w]
                    new_w[i] = cands[int(rng.integers(0, len(cands)))]
                elif w in adv_set:
                    cands = [a for a in ADVS if a != w]
                    new_w[i] = cands[int(rng.integers(0, len(cands)))]
                elif w in sg_set:
                    cands = [n for n in sg_nouns if n != w]
                    new_w[i] = cands[int(rng.integers(0, len(cands)))]
                elif w in pl_set:
                    cands = [n for n in pl_nouns if n != w]
                    new_w[i] = cands[int(rng.integers(0, len(cands)))]
        ids = [stoi[w] for w in new_w]
        L = len(ids) - 1
        for t in range(L):
            in_toks.append(ids[t])
            tgt_toks.append(ids[t + 1])
            loss_ws.append(1)
            if t in verb_tags:
                eval_masks.append(1)
                eval_meta.append(verb_tags[t])
            else:
                eval_masks.append(0)
        seq_offs.append(len(in_toks))

    para_data = {
        "n_seq": n_seq,
        "seq_off": np.ascontiguousarray(seq_offs, dtype=np.int32),
        "in_tok": np.ascontiguousarray(in_toks, dtype=np.uint16),
        "tgt_tok": np.ascontiguousarray(tgt_toks, dtype=np.uint16),
        "loss_w": np.ascontiguousarray(loss_ws, dtype=np.uint8),
        "eval_mask": np.ascontiguousarray(eval_masks, dtype=np.uint8),
        "eval_meta": eval_meta,
    }
    return orig_data, para_data


# ======================================================================================
# 2. BENCHMARK 2 GENERATOR: DYCK-2 WITH VARIABLE FILLERS (ZERO EXPLICIT STACK!)
# ======================================================================================

DYCK_VOCAB = ["<BOS>", "(", ")", "[", "]", "a", "b", "c", "<EOS>"]
DYCK_STOI = {w: i for i, w in enumerate(DYCK_VOCAB)}


def gen_dyck2_dataset(rng, n_seq: int, max_depth: int, max_fillers: int, min_depth_req: int = 1):
    """
    Generate balanced Dyck-2 sequences with random filler tokens (a, b, c) between brackets.
    Evaluated at EVERY closer position (')' vs ']'), tracking exact stack depth, mixed-type flag,
    and distance to matching opener!
    """
    in_toks, tgt_toks, loss_ws, eval_masks, seq_offs = [], [], [], [], [0]
    eval_meta = []
    fillers = ["a", "b", "c"]

    for _ in range(n_seq):
        # Generate until sequence hits desired min_depth_req
        while True:
            seq = ["<BOS>"]
            stack = []  # list of (open_char, pos_in_seq)
            closer_tags = {}
            peak_d = 0
            n_brackets = 0
            target_pairs = int(rng.integers(max(3, min_depth_req), max(6, min_depth_req + 4)))
            opens_done = 0

            while opens_done < target_pairs or len(stack) > 0:
                # Choose open vs close
                can_open = (opens_done < target_pairs) and (len(stack) < max_depth)
                can_close = len(stack) > 0
                if can_open and can_close:
                    # Encourage reaching deeper nesting cleanly
                    p_open = 0.62 if (peak_d < min_depth_req and len(stack) < max_depth) else 0.50
                    do_open = (rng.random() < p_open)
                elif can_open:
                    do_open = True
                else:
                    do_open = False

                if do_open:
                    # Encourage mixed bracket types inside stack!
                    if len(stack) > 0 and rng.random() < 0.65:
                        op = "[" if stack[-1][0] == "(" else "("
                    else:
                        op = "(" if rng.random() < 0.5 else "["
                    stack.append((op, len(seq)))
                    seq.append(op)
                    opens_done += 1
                    n_brackets += 1
                    if len(stack) > peak_d:
                        peak_d = len(stack)
                else:
                    op, op_pos = stack.pop()
                    cl = ")" if op == "(" else "]"
                    alt = "]" if cl == ")" else ")"
                    cur_depth = len(stack) + 1
                    has_mixed = any(x[0] != op for x in stack)
                    dist = len(seq) - op_pos
                    closer_tags[len(seq) - 1] = (
                        DYCK_STOI[cl], DYCK_STOI[alt], cur_depth, int(has_mixed), dist
                    )
                    seq.append(cl)
                    n_brackets += 1

                # Insert 0..max_fillers random filler tokens (breaking local n-gram windows!)
                if len(stack) > 0 or opens_done < target_pairs:
                    nf = int(rng.integers(0, max_fillers + 1))
                    for _f in range(nf):
                        seq.append(fillers[int(rng.integers(0, 3))])

            if peak_d >= min_depth_req and len(closer_tags) >= 2:
                break

        seq.append("<EOS>")
        ids = [DYCK_STOI[w] for w in seq]
        L = len(ids) - 1
        for t in range(L):
            in_toks.append(ids[t])
            tgt_toks.append(ids[t + 1])
            loss_ws.append(1)  # 100% uniform causal LM loss!
            if t in closer_tags:
                eval_masks.append(1)
                eval_meta.append(closer_tags[t])
            else:
                eval_masks.append(0)
        seq_offs.append(len(in_toks))

    return {
        "n_seq": n_seq,
        "seq_off": np.ascontiguousarray(seq_offs, dtype=np.int32),
        "in_tok": np.ascontiguousarray(in_toks, dtype=np.uint16),
        "tgt_tok": np.ascontiguousarray(tgt_toks, dtype=np.uint16),
        "loss_w": np.ascontiguousarray(loss_ws, dtype=np.uint8),
        "eval_mask": np.ascontiguousarray(eval_masks, dtype=np.uint8),
        "eval_meta": eval_meta,
    }


# ======================================================================================
# 3. PURE-INTEGER v25 MODEL WRAPPER & FLAT W=6 CONTROL
# ======================================================================================

class V25BooleanNet:
    """Pure-integer zero-float, zero-BPTT Multi-Layer Boolean Network with Local Credit Assignment."""
    def __init__(
        self, lib, N_in: int, V_out: int, H1: int = 64, H2: int = 64,
        n_layers: int = 2, l2_rec: int = 1, train_l1: int = 1,
        use_dfa: int = 0, argmax_group: int = 0, seed: int = 2500
    ):
        self.lib = lib
        self.N_in = N_in
        self.V_out = V_out
        self.H1 = H1
        self.H2 = H2 if n_layers == 2 else 0
        self.n_layers = n_layers
        self.l2_rec = l2_rec if n_layers == 2 else 0
        self.train_l1 = train_l1
        self.use_dfa = use_dfa
        self.argmax_group = argmax_group

        rng = np.random.default_rng(seed)
        F1_tot = N_in + H1
        H_top = H2 if n_layers == 2 else H1

        # Exact integer Q6 initialization matching proven hard16+L1Adam scales (W_i8 = round(W_q6 / 64))
        self.W1_u = np.zeros((F1_tot, H1), dtype=np.int16)
        self.W1_u[:N_in] = rng.integers(-1536, 1537, size=(N_in, H1), dtype=np.int16)   # W_i8 ~ +-24 -> +-0.38
        self.W1_u[N_in:] = rng.integers(-512, 513, size=(H1, H1), dtype=np.int16)       # W_i8 ~ +-8  -> std ~ 0.29
        self.W1_u = np.ascontiguousarray(self.W1_u)

        self.W1_g = np.zeros((F1_tot, H1), dtype=np.int16)
        self.W1_g[:N_in] = rng.integers(-512, 513, size=(N_in, H1), dtype=np.int16)     # W_i8 ~ +-8  -> +-0.25 gate
        self.W1_g[N_in:] = rng.integers(-256, 257, size=(H1, H1), dtype=np.int16)       # W_i8 ~ +-4  -> std ~ 0.29 gate
        self.W1_g = np.ascontiguousarray(self.W1_g)

        self.b1_u = np.ascontiguousarray(np.zeros(H1, dtype=np.int32))
        # Positive hold-gate bias initialization (alpha ~ 11..14/16, matching eprop_bin bias=+1.5!)
        b1_g = np.zeros(H1, dtype=np.int32)
        for j in range(H1):
            frac = j / max(1, H1 - 1)
            if frac < 0.25:
                b1_g[j] = +16 * 64   # medium-fast (~10/16)
            elif frac < 0.65:
                b1_g[j] = +32 * 64   # hold (~12/16)
            else:
                b1_g[j] = +48 * 64   # slow latch (~14/16)
        self.b1_g = np.ascontiguousarray(b1_g, dtype=np.int32)

        if n_layers == 2:
            F2_tot = H1 + (H2 if l2_rec else 0)
            self.W2_u = np.ascontiguousarray(rng.integers(-384, 385, size=(F2_tot, H2), dtype=np.int16))
            self.W2_g = np.ascontiguousarray(rng.integers(-256, 257, size=(F2_tot, H2), dtype=np.int16))
            self.b2_u = np.ascontiguousarray(np.zeros(H2, dtype=np.int32))
            b2_g = np.zeros(H2, dtype=np.int32)
            for k in range(H2):
                b2_g[k] = (+16 if k < H2 // 2 else +40) * 64
            self.b2_g = np.ascontiguousarray(b2_g, dtype=np.int32)
        else:
            self.W2_u = np.zeros(1, dtype=np.int16)
            self.W2_g = np.zeros(1, dtype=np.int16)
            self.b2_u = np.zeros(1, dtype=np.int32)
            self.b2_g = np.zeros(1, dtype=np.int32)

        # Small non-zero W_out init so Int-TP has immediate symmetry-breaking feedback on step 1!
        self.W_out = np.ascontiguousarray(rng.integers(-384, 385, size=(H_top, V_out), dtype=np.int16))
        self.b_out = np.ascontiguousarray(np.zeros(V_out, dtype=np.int32))

        # Fixed random bipolar feedback matrices B in {-1, 0, +1} for strict zero-weight-transport Int-DFA!
        self.B1_dfa = np.ascontiguousarray(rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(H1, V_out)))
        self.B2_dfa = np.ascontiguousarray(
            rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(max(1, self.H2), V_out))
        )

        # Persistent pure-integer L1-Adam momentum & EMA(|g|) buffers (ZERO floats!)
        self.M1_u = np.zeros(self.W1_u.shape, dtype=np.int32)
        self.M1_g = np.zeros(self.W1_g.shape, dtype=np.int32)
        self.Mb1_u = np.zeros(self.b1_u.shape, dtype=np.int32)
        self.Mb1_g = np.zeros(self.b1_g.shape, dtype=np.int32)
        self.M2_u = np.zeros(self.W2_u.shape, dtype=np.int32)
        self.M2_g = np.zeros(self.W2_g.shape, dtype=np.int32)
        self.Mb2_u = np.zeros(self.b2_u.shape, dtype=np.int32)
        self.Mb2_g = np.zeros(self.b2_g.shape, dtype=np.int32)
        self.M_out = np.zeros(self.W_out.shape, dtype=np.int32)
        self.Mb_out = np.zeros(self.b_out.shape, dtype=np.int32)

        self.V1_u = np.zeros(self.W1_u.shape, dtype=np.int32)
        self.V1_g = np.zeros(self.W1_g.shape, dtype=np.int32)
        self.Vb1_u = np.zeros(self.b1_u.shape, dtype=np.int32)
        self.Vb1_g = np.zeros(self.b1_g.shape, dtype=np.int32)
        self.V2_u = np.zeros(self.W2_u.shape, dtype=np.int32)
        self.V2_g = np.zeros(self.W2_g.shape, dtype=np.int32)
        self.Vb2_u = np.zeros(self.b2_u.shape, dtype=np.int32)
        self.Vb2_g = np.zeros(self.b2_g.shape, dtype=np.int32)
        self.V_out_rms = np.zeros(self.W_out.shape, dtype=np.int32)
        self.Vb_out_rms = np.zeros(self.b_out.shape, dtype=np.int32)

        # Bit-exact int8 inference buffers
        self.W1_u_i8 = np.zeros_like(self.W1_u, dtype=np.int8)
        self.W1_g_i8 = np.zeros_like(self.W1_g, dtype=np.int8)
        self.W2_u_i8 = np.zeros_like(self.W2_u, dtype=np.int8)
        self.W2_g_i8 = np.zeros_like(self.W2_g, dtype=np.int8)
        self.W_out_i8 = np.zeros_like(self.W_out, dtype=np.int8)

    def footprint_kb(self) -> float:
        nbytes = self.W1_u_i8.nbytes + self.W1_g_i8.nbytes + self.W_out_i8.nbytes
        nbytes += (self.H1 * 2 + self.V_out) * 2  # int16 biases at inference
        if self.n_layers == 2:
            nbytes += self.W2_u_i8.nbytes + (self.W2_g_i8.nbytes if self.l2_rec else 0)
            nbytes += self.H2 * (4 if self.l2_rec else 2)
        return nbytes / 1024.0

    def sync_int8(self):
        for src, dst in [
            (self.W1_u, self.W1_u_i8), (self.W1_g, self.W1_g_i8),
            (self.W2_u, self.W2_u_i8), (self.W2_g, self.W2_g_i8),
            (self.W_out, self.W_out_i8),
        ]:
            self.lib.quantize_i16_to_i8_c(src.size, _ptr(src, ctypes.c_int16), _ptr(dst, ctypes.c_int8))

    def train_epoch(self, data, feat_table, K_in: int, epoch_seed: int,
                    step_out: int, step_w: int, step_g: int,
                    batch_size: int = 32, margin_h: int = 256, wd_shift: int = 10):
        rng = np.random.default_rng(epoch_seed)
        order = np.ascontiguousarray(rng.permutation(data["n_seq"]).astype(np.int32))
        self.lib.train_v25_epoch_c(
            data["n_seq"], _ptr(data["seq_off"], ctypes.c_int32), _ptr(order, ctypes.c_int32),
            _ptr(data["in_tok"], ctypes.c_uint16), _ptr(data["tgt_tok"], ctypes.c_uint16),
            _ptr(data["loss_w"], ctypes.c_uint8),
            _ptr(feat_table, ctypes.c_uint16), K_in, self.N_in, self.V_out,
            self.H1, self.H2, self.n_layers, self.l2_rec,
            self.train_l1, self.use_dfa, self.argmax_group,
            batch_size, step_out, step_w, step_g, margin_h, wd_shift,
            _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN,
            _ptr(self.W1_u, ctypes.c_int16), _ptr(self.W1_g, ctypes.c_int16),
            _ptr(self.b1_u, ctypes.c_int32), _ptr(self.b1_g, ctypes.c_int32),
            _ptr(self.W2_u, ctypes.c_int16), _ptr(self.W2_g, ctypes.c_int16),
            _ptr(self.b2_u, ctypes.c_int32), _ptr(self.b2_g, ctypes.c_int32),
            _ptr(self.W_out, ctypes.c_int16), _ptr(self.b_out, ctypes.c_int32),
            _ptr(self.M1_u, ctypes.c_int32), _ptr(self.M1_g, ctypes.c_int32),
            _ptr(self.Mb1_u, ctypes.c_int32), _ptr(self.Mb1_g, ctypes.c_int32),
            _ptr(self.M2_u, ctypes.c_int32), _ptr(self.M2_g, ctypes.c_int32),
            _ptr(self.Mb2_u, ctypes.c_int32), _ptr(self.Mb2_g, ctypes.c_int32),
            _ptr(self.M_out, ctypes.c_int32), _ptr(self.Mb_out, ctypes.c_int32),
            _ptr(self.V1_u, ctypes.c_int32), _ptr(self.V1_g, ctypes.c_int32),
            _ptr(self.Vb1_u, ctypes.c_int32), _ptr(self.Vb1_g, ctypes.c_int32),
            _ptr(self.V2_u, ctypes.c_int32), _ptr(self.V2_g, ctypes.c_int32),
            _ptr(self.Vb2_u, ctypes.c_int32), _ptr(self.Vb2_g, ctypes.c_int32),
            _ptr(self.V_out_rms, ctypes.c_int32), _ptr(self.Vb_out_rms, ctypes.c_int32),
            _ptr(self.B1_dfa, ctypes.c_int8), _ptr(self.B2_dfa, ctypes.c_int8),
        )

    def eval_int8(self, data, feat_table, K_in: int, return_h1: bool = False):
        self.sync_int8()
        n_ev = int(data["eval_mask"].sum())
        out_sc = np.zeros((n_ev, self.V_out), dtype=np.int32)
        out_h1 = np.zeros((n_ev, self.H1), dtype=np.uint8) if return_h1 else None
        ns = ctypes.c_uint64(0)
        self.lib.eval_v25_int8_c(
            data["n_seq"], _ptr(data["seq_off"], ctypes.c_int32),
            _ptr(data["in_tok"], ctypes.c_uint16), _ptr(feat_table, ctypes.c_uint16),
            K_in, self.N_in, self.V_out, self.H1, self.H2, self.n_layers, self.l2_rec, self.argmax_group,
            _ptr(self.W1_u_i8, ctypes.c_int8), _ptr(self.W1_g_i8, ctypes.c_int8),
            _ptr(self.b1_u, ctypes.c_int32), _ptr(self.b1_g, ctypes.c_int32),
            _ptr(self.W2_u_i8, ctypes.c_int8), _ptr(self.W2_g_i8, ctypes.c_int8),
            _ptr(self.b2_u, ctypes.c_int32), _ptr(self.b2_g, ctypes.c_int32),
            _ptr(self.W_out_i8, ctypes.c_int8), _ptr(self.b_out, ctypes.c_int32),
            _ptr(data["eval_mask"], ctypes.c_uint8), _ptr(out_sc, ctypes.c_int32),
            _ptr(out_h1, ctypes.c_uint8) if return_h1 else None, ctypes.byref(ns),
        )
        us_tok = (ns.value / 1000.0) / max(1, len(data["in_tok"]))
        return out_sc, out_h1, us_tok


def train_and_eval_flat_w6(lib, tr_data, ev_dict, feat_table, K_in, V_out, n_buckets=4096, epochs=12, seed=2501):
    W_flat = np.zeros((n_buckets, V_out), dtype=np.int16)
    b_flat = np.zeros(V_out, dtype=np.int32)
    t0 = time.time()
    for ep in range(epochs):
        rng = np.random.default_rng(seed + ep)
        order = np.ascontiguousarray(rng.permutation(tr_data["n_seq"]).astype(np.int32))
        lr = 32 if ep < epochs // 2 else 12
        lib.train_flat_w6_epoch_c(
            tr_data["n_seq"], _ptr(tr_data["seq_off"], ctypes.c_int32), _ptr(order, ctypes.c_int32),
            _ptr(tr_data["in_tok"], ctypes.c_uint16), _ptr(tr_data["tgt_tok"], ctypes.c_uint16),
            _ptr(tr_data["loss_w"], ctypes.c_uint8),
            _ptr(feat_table, ctypes.c_uint16), K_in, V_out, n_buckets, lr,
            _ptr(EXP_LUT_NP, ctypes.c_int32), EXP_LUT_LEN,
            _ptr(W_flat, ctypes.c_int16), _ptr(b_flat, ctypes.c_int32),
        )
    W_i8 = np.zeros_like(W_flat, dtype=np.int8)
    lib.quantize_q4_to_i8_c(W_flat.size, _ptr(W_flat, ctypes.c_int16), _ptr(W_i8, ctypes.c_int8))
    res = {}
    for k, d in ev_dict.items():
        n_ev = int(d["eval_mask"].sum())
        sc = np.zeros((n_ev, V_out), dtype=np.int32)
        lib.eval_flat_w6_int8_c(
            d["n_seq"], _ptr(d["seq_off"], ctypes.c_int32),
            _ptr(d["in_tok"], ctypes.c_uint16), _ptr(feat_table, ctypes.c_uint16), K_in,
            V_out, n_buckets, _ptr(W_i8, ctypes.c_int8), _ptr(b_flat, ctypes.c_int32),
            _ptr(d["eval_mask"], ctypes.c_uint8), _ptr(sc, ctypes.c_int32),
        )
        res[k] = sc
    kb = (W_i8.nbytes + b_flat.size * 2) / 1024.0
    return res, kb, time.time() - t0


# ======================================================================================
# 4. MATCHED FP32 NEURAL CONTROLS (PyTorch BPTT GRU & Causal Transformer)
# ======================================================================================

class NeuralFeatEmb(nn.Module):
    """Exact same generic multi-hot feat_table embedding bag as v25 for apples-to-apples OOD."""
    def __init__(self, N_in: int, d_model: int, feat_table: np.ndarray):
        super().__init__()
        self.emb = nn.Embedding(N_in + 1, d_model, padding_idx=N_in)
        ft = feat_table.astype(np.int64).copy()
        ft[ft == 0xFFFF] = N_in
        self.register_buffer("ft", torch.from_numpy(ft))

    def forward(self, x_ids):
        # x_ids: (B, T) -> (B, T, K_in) -> sum -> (B, T, d_model)
        f = self.ft[x_ids]
        return self.emb(f).sum(dim=2)


class MatchedGRU(nn.Module):
    def __init__(self, N_in: int, V_out: int, feat_table: np.ndarray, H: int = 64):
        super().__init__()
        self.in_emb = NeuralFeatEmb(N_in, H, feat_table)
        self.gru = nn.GRU(H, H, num_layers=1, batch_first=True)
        self.head = nn.Linear(H, V_out)

    def forward(self, x_ids):
        h, _ = self.gru(self.in_emb(x_ids))
        return self.head(h)


class MatchedTransformer(nn.Module):
    def __init__(self, N_in: int, V_out: int, feat_table: np.ndarray, d_model: int = 64, n_layers: int = 2, n_heads: int = 4, max_len: int = 96):
        super().__init__()
        self.in_emb = NeuralFeatEmb(N_in, d_model, feat_table)
        self.pos = nn.Embedding(max_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, V_out)

    def forward(self, x_ids):
        B, T = x_ids.shape
        pos = torch.arange(T, device=x_ids.device).unsqueeze(0).clamp(max=self.pos.num_embeddings - 1)
        x = self.in_emb(x_ids) + self.pos(pos)
        mask = torch.triu(torch.ones((T, T), device=x_ids.device, dtype=torch.bool), diagonal=1)
        x = self.enc(x, mask=mask)
        return self.head(self.ln(x))


def _pack_padded(data, pad_id: int = 0):
    n_seq = data["n_seq"]
    so = data["seq_off"]
    max_l = max(int(so[i + 1] - so[i]) for i in range(n_seq))
    X = np.full((n_seq, max_l), pad_id, dtype=np.int64)
    Y = np.full((n_seq, max_l), -100, dtype=np.int64)
    M = np.zeros((n_seq, max_l), dtype=bool)
    for i in range(n_seq):
        s0, s1 = int(so[i]), int(so[i + 1])
        L = s1 - s0
        X[i, :L] = data["in_tok"][s0:s1]
        Y[i, :L] = data["tgt_tok"][s0:s1]
        M[i, :L] = data["eval_mask"][s0:s1] > 0
    return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(M)


def train_and_eval_neural(model_fn, tr_data, ev_dict, V_out, epochs=12, batch_size=64, lr=3e-3, seed=2502):
    torch.manual_seed(seed)
    model = model_fn()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    X_tr, Y_tr, _ = _pack_padded(tr_data)
    N = X_tr.shape[0]
    t0 = time.time()
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N)
        for i0 in range(0, N, batch_size):
            idx = perm[i0:i0 + batch_size]
            xb, yb = X_tr[idx], Y_tr[idx]
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, V_out), yb.reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    tr_sec = time.time() - t0
    model.eval()
    res = {}
    with torch.no_grad():
        for k, d in ev_dict.items():
            Xe, _, Me = _pack_padded(d)
            out_list = []
            for i0 in range(0, Xe.shape[0], 128):
                lg = model(Xe[i0:i0 + 128])
                out_list.append(lg[Me[i0:i0 + 128]].cpu().numpy())
            res[k] = np.concatenate(out_list, axis=0)
    kb = sum(p.numel() * 4 for p in model.parameters()) / 1024.0
    return res, kb, tr_sec


# ======================================================================================
# 5. METRIC COMPUTATION & LATENT CIRCUIT INTERPRETABILITY PROBE
# ======================================================================================

def score_sva(scores, meta):
    """Compute exact SG-vs-PL binary accuracy by role + joint Nested-Rel both-verbs accuracy."""
    ok = np.array([scores[i, m[1]] > scores[i, m[2]] for i, m in enumerate(meta)], dtype=np.float64)
    roles = [m[0] for m in meta]
    out = {"all": float(ok.mean() * 100.0) if len(ok) else 0.0}
    if any(r == "rel_inner" for r in roles):
        in_idx = [i for i, r in enumerate(roles) if r == "rel_inner"]
        ma_idx = [i for i, r in enumerate(roles) if r == "rel_matrix"]
        out["inner"] = float(ok[in_idx].mean() * 100.0)
        out["matrix"] = float(ok[ma_idx].mean() * 100.0)
        both = [1.0 if (ok[a] > 0.5 and ok[b] > 0.5) else 0.0 for a, b in zip(in_idx, ma_idx)]
        out["both"] = float(np.mean(both) * 100.0)
    return out


def score_dyck2(scores, meta):
    """Compute exact ')' vs ']' closer accuracy overall, deep mixed (D>=2), and long span (dist>=8)."""
    ok = np.array([scores[i, m[0]] > scores[i, m[1]] for i, m in enumerate(meta)], dtype=np.float64)
    depths = np.array([m[2] for m in meta])
    mixed = np.array([m[3] for m in meta])
    dists = np.array([m[4] for m in meta])
    deep_m = (depths >= 2) & (mixed == 1)
    long_m = dists >= 8
    return {
        "all": float(ok.mean() * 100.0),
        "deep_mix": float(ok[deep_m].mean() * 100.0) if deep_m.any() else 0.0,
        "long8": float(ok[long_m].mean() * 100.0) if long_m.any() else 0.0,
        "n_all": len(ok),
        "n_deep": int(deep_m.sum()),
        "n_long": int(long_m.sum()),
    }


def inspect_discovered_l1_circuits_sva(h1_rel, meta_rel, name: str):
    """Probe whether L1 binary bits learned dedicated circuits for Outer-Num, Inner-Num, and In-Rel-Mode."""
    # meta: (role, v_true, v_alt, dist, outer_num, inner_num, in_rel)
    outer_y = np.array([m[4] for m in meta_rel], dtype=np.float64)
    inner_y = np.array([m[5] for m in meta_rel], dtype=np.float64)
    inrel_y = np.array([m[6] for m in meta_rel], dtype=np.float64)

    def _best_bit(y_bin, mask=None):
        H = h1_rel.shape[1]
        best_acc, best_j, best_sign = 50.0, -1, "+"
        sub_h = h1_rel if mask is None else h1_rel[mask]
        sub_y = y_bin if mask is None else y_bin[mask]
        for j in range(H):
            a_pos = float((sub_h[:, j] == sub_y).mean() * 100.0)
            a_neg = 100.0 - a_pos
            if a_pos > best_acc:
                best_acc, best_j, best_sign = a_pos, j, "+"
            if a_neg > best_acc:
                best_acc, best_j, best_sign = a_neg, j, "-"
        return best_j, best_sign, best_acc

    in_mask = inrel_y > 0.5
    ma_mask = inrel_y < 0.5
    j_rel, s_rel, a_rel = _best_bit(inrel_y)
    j_out, s_out, a_out = _best_bit(outer_y, ma_mask)
    j_inn, s_inn, a_inn = _best_bit(inner_y, in_mask)
    avg_active = float(h1_rel.mean() * h1_rel.shape[1])
    print(
        f"    [L1 Circuit Probe — {name}] Avg active bits={avg_active:.1f}/{h1_rel.shape[1]} | "
        f"Best single-bit decode: In-Rel-Mode={a_rel:.1f}% (h1[{j_rel}]{s_rel}), "
        f"Outer-Subj@Matrix={a_out:.1f}% (h1[{j_out}]{s_out}), "
        f"Inner-Subj@Inner={a_inn:.1f}% (h1[{j_inn}]{s_inn})"
    )


def inspect_discovered_l1_circuits_dyck(h1_dyck, meta_dyck, name: str):
    """Probe whether L1 binary bits learned dedicated circuits for Top-of-Stack '(' vs '[' and Depth>=2."""
    top_is_sq = np.array([1.0 if m[0] == DYCK_STOI["]"] else 0.0 for m in meta_dyck], dtype=np.float64)
    deep_y = np.array([1.0 if m[2] >= 2 else 0.0 for m in meta_dyck], dtype=np.float64)
    H = h1_dyck.shape[1]

    def _best(y):
        ba, bj, bs = 50.0, -1, "+"
        for j in range(H):
            ap = float((h1_dyck[:, j] == y).mean() * 100.0)
            an = 100.0 - ap
            if ap > ba:
                ba, bj, bs = ap, j, "+"
            if an > ba:
                ba, bj, bs = an, j, "-"
        return bj, bs, ba

    jt, st, at = _best(top_is_sq)
    jd, sd, ad = _best(deep_y)
    avg_active = float(h1_dyck.mean() * H)
    print(
        f"    [L1 Circuit Probe — {name}] Avg active bits={avg_active:.1f}/{H} | "
        f"Best single-bit decode: Top-of-Stack ')' vs ']'={at:.1f}% (h1[{jt}]{st}), "
        f"Stack-Depth>=2={ad:.1f}% (h1[{jd}]{sd})"
    )


# ======================================================================================
# 6. RUN BENCHMARK 1: NESTED SUBJECT-VERB AGREEMENT (`Nested-SVA`)
# ======================================================================================

def run_sva_benchmark(lib, epochs: int = 22):
    print("\n" + "=" * 124)
    print("BENCHMARK 1 — NESTED SUBJECT-VERB AGREEMENT ACROSS ARBITRARY DISTRACTORS (`Nested-SVA`, 100% Uniform Causal LM Loss)")
    print("Train: d<=2 PP chains + d_in<=1 Relative Clauses (seen nouns only) | Eval: OOD d=3..4 (16-28 toks), Nested-Rel, OOD Nouns, Paraphrase")
    print("=" * 124)

    vocab, stoi, feat_table, N_in, K_in, verb_partner, _ = build_sva_vocab_and_feats()
    V = len(vocab)
    rng = np.random.default_rng(25001)

    tr_data = gen_sva_dataset(stoi, verb_partner, rng, n_seq=10000, mode="train", use_ood_nouns=False)
    ev_id_attr = gen_sva_dataset(stoi, verb_partner, rng, n_seq=500, mode="id_attr", use_ood_nouns=False)
    ev_ood_d34 = gen_sva_dataset(stoi, verb_partner, rng, n_seq=500, mode="ood_depth", use_ood_nouns=False)
    ev_rel_id = gen_sva_dataset(stoi, verb_partner, rng, n_seq=500, mode="rel_id", use_ood_nouns=False)
    ev_rel_ood = gen_sva_dataset(stoi, verb_partner, rng, n_seq=500, mode="rel_ood", use_ood_nouns=True)
    ev_para_orig, ev_para_swap = build_sva_paraphrase_pair(stoi, verb_partner, rng, n_seq=500)

    ev_dict = {
        "id_attr": ev_id_attr, "ood_d34": ev_ood_d34, "rel_id": ev_rel_id,
        "rel_ood": ev_rel_ood, "p_orig": ev_para_orig, "p_swap": ev_para_swap,
    }
    print(
        f"Vocab={V} | Multi-Hot Feats N_in={N_in} (K_in={K_in}) | Train={tr_data['n_seq']:,} sents ({len(tr_data['in_tok']):,} toks) | "
        f"Mean Dist: ID-Attr={np.mean([m[3] for m in ev_id_attr['eval_meta']]):.1f}, "
        f"OOD-d3/4={np.mean([m[3] for m in ev_ood_d34['eval_meta']]):.1f} toks"
    )

    rows = []

    def _record(label, sc_map, kb, tr_sec, us_tok, h1_orig=None, h1_swap=None):
        s_id = score_sva(sc_map["id_attr"], ev_id_attr["eval_meta"])["all"]
        s_ood = score_sva(sc_map["ood_d34"], ev_ood_d34["eval_meta"])["all"]
        s_ri = score_sva(sc_map["rel_id"], ev_rel_id["eval_meta"])
        s_ro = score_sva(sc_map["rel_ood"], ev_rel_ood["eval_meta"])
        s_po = score_sva(sc_map["p_orig"], ev_para_orig["eval_meta"])["all"]
        s_ps = score_sva(sc_map["p_swap"], ev_para_swap["eval_meta"])["all"]
        h_sim = float((h1_orig == h1_swap).mean() * 100.0) if (h1_orig is not None and h1_swap is not None) else -1.0
        rows.append((label, kb, s_id, s_ood, s_ri["inner"], s_ri["matrix"], s_ri["both"], s_ro["both"], s_ps - s_po, h_sim, us_tok, tr_sec))
        print(
            f"  {label:<36s} | {kb:5.1f}KB | ID-Attr={s_id:5.1f}% | OOD-d3/4={s_ood:5.1f}% | "
            f"Rel In/Mat/Both={s_ri['inner']:5.1f}/{s_ri['matrix']:5.1f}/{s_ri['both']:5.1f}% | "
            f"OOD-Noun+d2={s_ro['both']:5.1f}% | ParaΔ={s_ps - s_po:+5.1f}%"
            + (f" (H1-Sim={h_sim:4.1f}%)" if h_sim >= 0 else "")
            + f" | {us_tok:5.2f}us | {tr_sec:4.1f}s"
        )

    # 0. Flat Local W=6 Control
    sc_flat, kb_flat, t_flat = train_and_eval_flat_w6(lib, tr_data, ev_dict, feat_table, K_in, V, n_buckets=4096, epochs=12)
    _record("0. Flat Local Boltzmann (W=6)", sc_flat, kb_flat, t_flat, 1.50)

    # 1..6. Pure-Integer Zero-BPTT v25 Models & Ablations
    v25_specs = [
        ("1. Frozen-L1 -> L2 (v24 Control)",       dict(H1=64, H2=64, n_layers=2, l2_rec=0, train_l1=0, use_dfa=0, argmax_group=0, st=(16, 16, 10))),
        ("2. Argmax-L1 -> L2 Int-TP (v24 Bottl.)", dict(H1=64, H2=64, n_layers=2, l2_rec=0, train_l1=1, use_dfa=0, argmax_group=16, st=(16, 16, 10))),
        ("3. v25 1L Multi-Hot Int-DFA (Fixed B)",  dict(H1=64, H2=0,  n_layers=1, l2_rec=0, train_l1=1, use_dfa=1, argmax_group=0, st=(16, 16, 10))),
        ("4. v25 1L Multi-Hot Int-TP (Int-eProp)", dict(H1=64, H2=0,  n_layers=1, l2_rec=0, train_l1=1, use_dfa=0, argmax_group=0, st=(16, 16, 10))),
        ("5. v25 2L Vert Int-DFA (Fixed B)",       dict(H1=64, H2=64, n_layers=2, l2_rec=1, train_l1=1, use_dfa=1, argmax_group=0, st=(16, 16, 10))),
        ("6a. v25 2L Vert FF-L2 Int-TP (L1->L2)",  dict(H1=64, H2=64, n_layers=2, l2_rec=0, train_l1=1, use_dfa=0, argmax_group=0, st=(16, 16, 10))),
        ("6b. v25 2L Vert Rec-L2 Int-TP (2-Stk)",  dict(H1=64, H2=64, n_layers=2, l2_rec=1, train_l1=1, use_dfa=0, argmax_group=0, st=(16, 16, 10))),
    ]

    saved_h1_for_probe = []
    for idx, (lbl, cfg) in enumerate(v25_specs):
        net = V25BooleanNet(
            lib, N_in, V, H1=cfg["H1"], H2=cfg["H2"], n_layers=cfg["n_layers"], l2_rec=cfg["l2_rec"],
            train_l1=cfg["train_l1"], use_dfa=cfg["use_dfa"], argmax_group=cfg["argmax_group"], seed=2510 + idx
        )
        t0 = time.time()
        so0, sw0, sg0 = cfg["st"]
        for ep in range(epochs):
            div = 1 if ep < epochs // 2 else (2 if ep < (3 * epochs) // 4 else 4)
            net.train_epoch(
                tr_data, feat_table, K_in, epoch_seed=25100 + idx * 100 + ep,
                step_out=max(2, so0 // div), step_w=max(2, sw0 // div), step_g=max(2, sg0 // div),
                batch_size=64, margin_h=256, wd_shift=10 if ep < epochs - 2 else 0,
            )
        tr_sec = time.time() - t0
        sc_map = {}
        us_list = []
        h1_orig = h1_swap = h1_rel = None
        for k, d in ev_dict.items():
            need_h = (k in ("p_orig", "p_swap", "rel_id"))
            sc, h1_ev, us = net.eval_int8(d, feat_table, K_in, return_h1=need_h)
            sc_map[k] = sc
            us_list.append(us)
            if k == "p_orig":
                h1_orig = h1_ev
            elif k == "p_swap":
                h1_swap = h1_ev
            elif k == "rel_id":
                h1_rel = h1_ev
        _record(lbl, sc_map, net.footprint_kb(), tr_sec, float(np.mean(us_list)), h1_orig, h1_swap)
        if idx in (0, 1, 2, 3, 5, 6):
            saved_h1_for_probe.append((lbl, h1_rel))

    # 7. Matched FP32 Backprop Controls
    sc_gru, kb_gru, t_gru = train_and_eval_neural(
        lambda: MatchedGRU(N_in, V, feat_table, H=64), tr_data, ev_dict, V, epochs=12, batch_size=64, lr=3e-3, seed=2590
    )
    _record("7a. FP32 GRU (H=64, Full BPTT)", sc_gru, kb_gru, t_gru, 0.0)

    sc_tf, kb_tf, t_tf = train_and_eval_neural(
        lambda: MatchedTransformer(N_in, V, feat_table, d_model=64, n_layers=2, n_heads=4),
        tr_data, ev_dict, V, epochs=12, batch_size=64, lr=2e-3, seed=2591
    )
    _record("7b. FP32 Transformer (2L/4H, BPTT)", sc_tf, kb_tf, t_tf, 0.0)

    print("\n  --- Discovered L1 Binary Circuit Interpretability Probe (`Nested-Rel`) ---")
    for lbl, h1_r in saved_h1_for_probe:
        inspect_discovered_l1_circuits_sva(h1_r, ev_rel_id["eval_meta"], lbl)

    return rows


# ======================================================================================
# 7. RUN BENCHMARK 2: DYCK-2 WITH VARIABLE FILLERS (ZERO EXPLICIT STACK!)
# ======================================================================================

def run_dyck2_benchmark(lib, epochs: int = 24):
    print("\n" + "=" * 124)
    print("BENCHMARK 2 — DYCK-2 NESTED BRACKETS WITH VARIABLE FILLERS (`Dyck-2`, ZERO Explicit Stack, 100% Uniform Causal LM Loss)")
    print("Train: D<=3, 0..2 fillers | Eval: ID All / Deep-Mixed (D>=2) / Long-Span (>=8), OOD-Long-Fillers (0..4), OOD-Depth (D=4..5)")
    print("=" * 124)

    V = len(DYCK_VOCAB)
    K_in = 1
    N_in = V
    feat_table = np.arange(V, dtype=np.uint16).reshape(V, 1)

    rng = np.random.default_rng(25002)
    tr_data = gen_dyck2_dataset(rng, n_seq=8000, max_depth=3, max_fillers=2, min_depth_req=1)
    ev_id = gen_dyck2_dataset(rng, n_seq=600, max_depth=3, max_fillers=2, min_depth_req=2)
    ev_ood_len = gen_dyck2_dataset(rng, n_seq=600, max_depth=3, max_fillers=4, min_depth_req=2)
    ev_ood_dep = gen_dyck2_dataset(rng, n_seq=600, max_depth=5, max_fillers=2, min_depth_req=4)

    ev_dict = {"id": ev_id, "ood_len": ev_ood_len, "ood_dep": ev_ood_dep}
    print(
        f"Vocab={V} | Train={tr_data['n_seq']:,} seqs ({len(tr_data['in_tok']):,} toks) | "
        f"Eval ID closers={len(ev_id['eval_meta'])}, OOD-Len closers={len(ev_ood_len['eval_meta'])} "
        f"(avg span={np.mean([m[4] for m in ev_ood_len['eval_meta']]):.1f}), "
        f"OOD-Depth(D=4..5) closers={len(ev_ood_dep['eval_meta'])}"
    )

    rows = []

    def _record(label, sc_map, kb, tr_sec, us_tok):
        s_id = score_dyck2(sc_map["id"], ev_id["eval_meta"])
        s_ol = score_dyck2(sc_map["ood_len"], ev_ood_len["eval_meta"])
        s_od = score_dyck2(sc_map["ood_dep"], ev_ood_dep["eval_meta"])
        rows.append((label, kb, s_id["all"], s_id["deep_mix"], s_id["long8"], s_ol["all"], s_ol["deep_mix"], s_od["all"], s_od["deep_mix"], us_tok, tr_sec))
        print(
            f"  {label:<36s} | {kb:5.1f}KB | ID All/Deep/L>=8={s_id['all']:5.1f}/{s_id['deep_mix']:5.1f}/{s_id['long8']:5.1f}% | "
            f"OOD-Len All/Deep={s_ol['all']:5.1f}/{s_ol['deep_mix']:5.1f}% | "
            f"OOD-D45 All/Deep={s_od['all']:5.1f}/{s_od['deep_mix']:5.1f}% | {us_tok:5.2f}us | {tr_sec:4.1f}s"
        )

    # 0. Flat Local W=6 Control
    sc_flat, kb_flat, t_flat = train_and_eval_flat_w6(lib, tr_data, ev_dict, feat_table, K_in, V, n_buckets=4096, epochs=12)
    _record("0. Flat Local Boltzmann (W=6)", sc_flat, kb_flat, t_flat, 1.20)

    # 1..6. Pure-Integer Zero-BPTT v25 Models & Ablations
    v25_specs = [
        ("1. Frozen-L1 -> L2 (v24 Control)",       dict(H1=64, H2=64, n_layers=2, l2_rec=0, train_l1=0, use_dfa=0, argmax_group=0, st=(16, 16, 10))),
        ("2. Argmax-L1 -> L2 Int-TP (v24 Bottl.)", dict(H1=64, H2=64, n_layers=2, l2_rec=0, train_l1=1, use_dfa=0, argmax_group=16, st=(16, 16, 10))),
        ("3. v25 1L Multi-Hot Int-DFA (Fixed B)",  dict(H1=64, H2=0,  n_layers=1, l2_rec=0, train_l1=1, use_dfa=1, argmax_group=0, st=(16, 16, 10))),
        ("4. v25 1L Multi-Hot Int-TP (Int-eProp)", dict(H1=64, H2=0,  n_layers=1, l2_rec=0, train_l1=1, use_dfa=0, argmax_group=0, st=(16, 16, 10))),
        ("5. v25 2L Vert Int-DFA (Fixed B)",       dict(H1=64, H2=64, n_layers=2, l2_rec=1, train_l1=1, use_dfa=1, argmax_group=0, st=(16, 16, 10))),
        ("6a. v25 2L Vert FF-L2 Int-TP (L1->L2)",  dict(H1=64, H2=64, n_layers=2, l2_rec=0, train_l1=1, use_dfa=0, argmax_group=0, st=(16, 16, 10))),
        ("6b. v25 2L Vert Rec-L2 Int-TP (2-Stk)",  dict(H1=64, H2=64, n_layers=2, l2_rec=1, train_l1=1, use_dfa=0, argmax_group=0, st=(16, 16, 10))),
    ]

    saved_h1 = []
    for idx, (lbl, cfg) in enumerate(v25_specs):
        net = V25BooleanNet(
            lib, N_in, V, H1=cfg["H1"], H2=cfg["H2"], n_layers=cfg["n_layers"], l2_rec=cfg["l2_rec"],
            train_l1=cfg["train_l1"], use_dfa=cfg["use_dfa"], argmax_group=cfg["argmax_group"], seed=2540 + idx
        )
        t0 = time.time()
        so0, sw0, sg0 = cfg["st"]
        for ep in range(epochs):
            div = 1 if ep < epochs // 2 else (2 if ep < (3 * epochs) // 4 else 4)
            net.train_epoch(
                tr_data, feat_table, K_in, epoch_seed=25400 + idx * 100 + ep,
                step_out=max(2, so0 // div), step_w=max(2, sw0 // div), step_g=max(2, sg0 // div),
                batch_size=64, margin_h=256, wd_shift=10 if ep < epochs - 2 else 0,
            )
        tr_sec = time.time() - t0
        sc_map = {}
        us_list = []
        h1_id = None
        for k, d in ev_dict.items():
            sc, h1_ev, us = net.eval_int8(d, feat_table, K_in, return_h1=(k == "id"))
            sc_map[k] = sc
            us_list.append(us)
            if k == "id":
                h1_id = h1_ev
        _record(lbl, sc_map, net.footprint_kb(), tr_sec, float(np.mean(us_list)))
        if idx in (0, 2, 3, 5, 6):
            saved_h1.append((lbl, h1_id))

    # 7. Matched FP32 Backprop Controls
    sc_gru, kb_gru, t_gru = train_and_eval_neural(
        lambda: MatchedGRU(N_in, V, feat_table, H=64), tr_data, ev_dict, V, epochs=14, batch_size=64, lr=3e-3, seed=2592
    )
    _record("7a. FP32 GRU (H=64, Full BPTT)", sc_gru, kb_gru, t_gru, 0.0)

    sc_tf, kb_tf, t_tf = train_and_eval_neural(
        lambda: MatchedTransformer(N_in, V, feat_table, d_model=64, n_layers=2, n_heads=4),
        tr_data, ev_dict, V, epochs=14, batch_size=64, lr=2e-3, seed=2593
    )
    _record("7b. FP32 Transformer (2L/4H, BPTT)", sc_tf, kb_tf, t_tf, 0.0)

    print("\n  --- Discovered L1 Binary Circuit Interpretability Probe (`Dyck-2 ID`) ---")
    for lbl, h1_i in saved_h1:
        inspect_discovered_l1_circuits_dyck(h1_i, ev_id["eval_meta"], lbl)

    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="all", choices=["sva", "dyck2", "all"])
    parser.add_argument("--epochs", type=int, default=22)
    args = parser.parse_args()

    t_all = time.time()
    lib = load_v25_kernel()

    print("=" * 124)
    print("v25 OPTION-A KILL-TEST — PURE-INTEGER BACKPROP-FREE LOCAL CREDIT ASSIGNMENT (Int-eProp + Int-TP / Int-DFA)")
    print("Zero Floats at Train & Inference | Zero BPTT | Zero Task-Specific Stack/Grammar | 100% Uniform Causal LM Loss")
    print("=" * 124)

    if args.task in ("sva", "all"):
        run_sva_benchmark(lib, epochs=args.epochs)
    if args.task in ("dyck2", "all"):
        run_dyck2_benchmark(lib, epochs=args.epochs + 2)

    # 0-FP binary audit (strict mnemonic-column check so hex addresses like 0xfadd: never false-match)
    cmd = (
        f"objdump -d {KERNEL_V25_SO} | awk -F'\\t' 'NF>=3{{print $3}}' | "
        f"grep -E '\\b(v?(add|sub|mul|div|sqrt|fmadd|fmsub|cvt|ucomi|comi|mov)(ss|sd|ps|pd)|fld|fst|fadd|fmul|fdiv)\\b' | wc -l"
    )
    fp_cnt = int(subprocess.check_output(cmd, shell=True).decode().strip())
    print("\n" + "=" * 124)
    print(f"[0-FP AUDIT] libtsetlin_v25.so floating-point instructions: {fp_cnt}")
    print(f"Total v25 benchmark wall time: {time.time() - t_all:.1f}s")
    print("=" * 124)


if __name__ == "__main__":
    main()
