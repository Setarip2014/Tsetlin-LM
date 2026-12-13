"""
v18 Unified Pure-Boolean Coreference & Multi-Hop Reasoning Engine:
  v12 Unsupervised Coref Latches + Latch-Indexed Entity-Slot CAM
  + v15 Popcount-POS Concepts + v16 Bitwise POPCNT Span-Attention
  + v17 Dynamic Role-CAM + <thought>

ZERO floats at inference | ZERO backpropagation | ZERO hardcoded English pronouns or gender/animacy lists | ZERO fixed [-4..+4] offsets!

Directly attacks v17's remaining frontier: cross-sentence anaphora & multi-sentence coreference
with ZERO surface entity overlap between the query entity and the target fact sentence, across
intervening cross-gender / cross-animacy distractor sentences AND 100% unseen OOD entities!

Example (100% Unseen OOD Double-Anaphora 2-Hop Passage):
  "mira , the woman from the frozen pier , arrived before midnight .
   torin , the knight from the ash canyon , rested at daybreak .
   the jade mask , an ancient relic from the sunken chapel , was forged by twilight .
   vey , the lord from the salt marsh , walked through the outer fort .
   it unlocks the brass vault .
   she carefully carries the jade mask .
   he quietly guards the ruby horn .
   who unlocks the brass vault ?"
  -> Autonomous zero-float rollout: "<thought> jade mask -> mira </thought> mira"

How v18 discovers & resolves anaphora 100% UNSUPERVISED (pure integer logic):
  1. Unsupervised Pronoun Discovery: High-frequency tokens that NEVER open passage-initial
     sentences (S_0 rate ~0%) yet match high-IDF open-class entity slots via 128-bit POPCNT
     syntactic Dice overlap -> auto-isolates {'she', 'he', 'her', 'him', 'it'} with ZERO lists!
  2. Unsupervised Coreference Latch Discovery (v12 backward cross-sentence PMI + Jaccard merge):
     Computes pure-integer backward PMI lift from each pronoun sentence to prior sentences,
     merging case pairs sharing >=35% trigger overlap ({she, her} -> {woman, girl, lady, ...};
     {he, him} -> {man, boy, knight, lord, ...}; {it} -> {relic, artifact, forged, carved, ...}).
  3. Latch-Indexed Entity-Slot CAM (~64 B SRAM):
     Scans completed sentences causally: resolves each pronoun to the antecedent entity span
     stored in its active Latch-CAM slot BEFORE updating Latch-CAM with newly triggered entities
     (preserving older latches cleanly across intervening cross-type distractor sentences!).
  4. Feeds the coref-resolved spans directly into v17's POPCNT Span-Attention + 120-bit Dynamic
     Role-CAM + <thought> with Guardrail-2 repetition protection (zero loops!).
"""

import collections
import math
import random
import time
import numpy as np
import torch

from v13_reasoning_binding_probe import (
    ExactCAMWorkingMemory,
    ReasoningTsetlinLM,
    GatedDeltaNetLM,
)
from v17_unified_qa_reasoning import (
    POPCNTSpanAttentionCAM,
    UnifiedV17TsetlinLM,
    CleanGPTQA,
    train_neural_qa,
    eval_neural_1hop,
    eval_neural_2hop,
    eval_v13_1hop,
    eval_v13_2hop,
    eval_v17_1hop,
    eval_v17_2hop,
    _popcnt_u64,
)

torch.set_num_threads(2)


# ======================================================================================
# 1. CROSS-SENTENCE ANAPHORA & DOUBLE-ANAPHORA MULTI-HOP QA SUITE (SEEN vs 100% OOD)
# ======================================================================================

SEEN_FEMALES = ["alice", "carol", "erin", "grace", "iris", "kate", "nina", "claire"]
SEEN_MALES   = ["bob", "dave", "frank", "henry", "jack", "leo", "oscar", "paul"]
OOD_FEMALES  = ["mira", "syla", "lyra", "elara", "zera", "nyra"]
OOD_MALES    = ["torin", "vey", "keln", "orin", "darius", "korin"]

FEM_DESCS = ["woman", "girl", "lady", "maiden", "sister", "queen"]
MAL_DESCS = ["man", "boy", "lord", "knight", "brother", "king"]
OBJ_DESCS = ["relic", "artifact", "charm", "talisman"]
OBJ_VERBS = ["forged", "carved", "crafted", "shaped"]

SEEN_ADJS = ["red", "blue", "green", "gold", "silver", "black", "white", "iron", "oak", "copper"]
SEEN_NOUNS = ["key", "coin", "ring", "gem", "book", "bell", "map", "orb"]
OOD_ADJS = ["jade", "amber", "rust", "sage", "opal", "ruby", "onyx", "ivory"]
OOD_NOUNS = ["mask", "seal", "horn", "flask", "scroll", "flute"]

SEEN_DOOR_ADJS = ["north", "south", "east", "west", "stone", "cedar", "steel", "pine"]
OOD_DOOR_ADJS  = ["glass", "brass", "quartz", "marble", "basalt", "coral"]
DOOR_NOUNS     = ["door", "gate", "vault"]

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

INTRO_VERBS  = ["arrived", "rested", "waited", "stopped"]
HOLD_VERBS   = ["carries", "guards", "holds", "keeps"]
PASSIVE_HOLD = [["was", "entrusted", "to"], ["belongs", "to"], ["was", "handed", "to"]]
ADV_MODS     = ["carefully", "quietly", "still", "safely"]
DOOR_VERBS   = [["requires"], ["needs"], ["opens", "only", "with"]]
DOOR_REL     = [["standing", "beside", "the"], ["built", "near", "the"], ["set", "above", "the"]]


def build_v18_vocab():
    special = ["<pad>", "<eos>", "<thought>", "</thought>", "->"]
    func = [
        ".", ",", "?", "the", "a", "an", "ancient", "rare", "bright", "young", "tall", "brave",
        "she", "he", "her", "him", "it",
        "who", "what", "which", "does", "is", "can", "by", "to", "from", "near", "inside",
        "beside", "above", "with", "only", "after", "crossing", "passed", "entered",
        "carry", "kept", "belongs", "item", "person", "unlocks", "open", "unseals", "unseal",
        "was", "entrusted", "handed", "found", "recovered", "standing", "built", "set",
        "requires", "needs", "opens",
        "before", "dawn", "last", "autumn", "dusk", "at", "noon", "during", "winter", "sunrise",
        "twilight", "midnight", "since", "spring", "daybreak",
    ] + FEM_DESCS + MAL_DESCS + OBJ_DESCS + OBJ_VERBS + INTRO_VERBS + HOLD_VERBS + ADV_MODS + DOOR_NOUNS
    seen_ent = (
        SEEN_FEMALES + SEEN_MALES + SEEN_ADJS + SEEN_NOUNS + SEEN_DOOR_ADJS
        + [w for pair in SEEN_PLACES for w in pair]
    )
    ood_ent = (
        OOD_FEMALES + OOD_MALES + OOD_ADJS + OOD_NOUNS + OOD_DOOR_ADJS
        + [w for pair in OOD_PLACES for w in pair]
    )
    vocab = list(dict.fromkeys(special + func + seen_ent + ood_ent))
    stoi = {w: i for i, w in enumerate(vocab)}
    return vocab, stoi


def _person_intro(rng: random.Random, name: str, is_fem: bool, places: list, times: list,
                  long_extrap: bool = False) -> list[str]:
    desc = rng.choice(FEM_DESCS if is_fem else MAL_DESCS)
    pl = rng.choice(places)
    tm = rng.choice(times)
    if long_extrap:
        pl2 = rng.choice([p for p in places if p != pl])
        tm2 = rng.choice([t for t in times if t != tm])
        return (
            [name, ",", "the", desc, "from", "the", pl[0], pl[1], "after", "crossing", "the", pl2[0], pl2[1]]
            + tm2 + [",", rng.choice(INTRO_VERBS)] + tm + ["."]
        )
    mode = rng.choice([0, 1, 2])
    if mode == 0:
        return [name, ",", "the", desc, "from", "the", pl[0], pl[1], ",", rng.choice(INTRO_VERBS)] + tm + ["."]
    elif mode == 1:
        adj = rng.choice(["young", "brave", "tall"])
        return [name, ",", "a", adj, desc, "near", "the", pl[0], pl[1], ",", rng.choice(INTRO_VERBS)] + tm + ["."]
    else:
        # Comma-less intro!
        return [name, "the", desc, rng.choice(INTRO_VERBS), "from", "the", pl[0], pl[1]] + tm + ["."]


def _obj_intro(rng: random.Random, item: tuple[str, str], places: list, times: list,
               long_extrap: bool = False) -> list[str]:
    desc = rng.choice(OBJ_DESCS)
    verb = rng.choice(OBJ_VERBS)
    pl = rng.choice(places)
    tm = rng.choice(times)
    if long_extrap:
        pl2 = rng.choice([p for p in places if p != pl])
        tm2 = rng.choice([t for t in times if t != tm])
        return (
            ["the", item[0], item[1], ",", "an", "ancient", desc, "from", "the", pl[0], pl[1],
             "after", "crossing", "the", pl2[0], pl2[1]] + tm2 + [",", "was", verb] + tm + ["."]
        )
    mode = rng.choice([0, 1, 2])
    if mode == 0:
        return ["the", item[0], item[1], ",", "an", "ancient", desc, "from", "the", pl[0], pl[1], ",", "was", verb] + tm + ["."]
    elif mode == 1:
        return ["the", item[0], item[1], ",", "a", "rare", desc, ",", "was", verb, "inside", "the", pl[0], pl[1]] + tm + ["."]
    else:
        # Comma-less object intro!
        return ["the", item[0], item[1], "was", verb, "inside", "the", pl[0], pl[1]] + tm + ["."]


def _anaphoric_poss_sent(rng: random.Random, is_fem: bool, item: tuple[str, str],
                         places: list, times: list, long_extrap: bool = False) -> list[str]:
    subj_p = "she" if is_fem else "he"
    obj_p  = "her" if is_fem else "him"
    pl = rng.choice(places)
    tm = rng.choice(times)
    if long_extrap:
        pl2 = rng.choice([p for p in places if p != pl])
        tm2 = rng.choice([t for t in times if t != tm])
        if rng.random() < 0.5:
            return (
                [subj_p, ",", "after", "crossing", "the", pl[0], pl[1]] + tm
                + ["near", "the", pl2[0], pl2[1]] + tm2
                + [",", rng.choice(ADV_MODS), rng.choice(HOLD_VERBS), "the", item[0], item[1], "."]
            )
        else:
            return (
                ["the", item[0], item[1], ",", "found", "near", "the", pl[0], pl[1]] + tm
                + ["after", "crossing", "the", pl2[0], pl2[1]] + tm2
                + [","] + rng.choice(PASSIVE_HOLD) + [obj_p, "."]
            )
    mode = rng.choices([0, 1, 2, 3], weights=[30, 25, 25, 20])[0]
    if mode == 0:
        return [subj_p, rng.choice(ADV_MODS), rng.choice(HOLD_VERBS), "the", item[0], item[1], "."]
    elif mode == 1:
        return [subj_p, ",", "after", "crossing", "the", pl[0], pl[1]] + tm + [",", rng.choice(HOLD_VERBS), "the", item[0], item[1], "."]
    elif mode == 2:
        # Passive with object pronoun ("her" / "him")!
        return ["the", item[0], item[1], ",", "found", "near", "the", pl[0], pl[1]] + tm + [","] + rng.choice(PASSIVE_HOLD) + [obj_p, "."]
    else:
        return ["the", item[0], item[1]] + rng.choice(PASSIVE_HOLD) + [obj_p, "."]


def _direct_poss_sent(rng: random.Random, name: str, item: tuple[str, str], places: list, times: list) -> list[str]:
    pl = rng.choice(places)
    tm = rng.choice(times)
    if rng.random() < 0.5:
        return [name, rng.choice(ADV_MODS), rng.choice(HOLD_VERBS), "the", item[0], item[1], "."]
    return ["the", item[0], item[1], ",", "found", "near", "the", pl[0], pl[1]] + tm + [","] + rng.choice(PASSIVE_HOLD) + [name, "."]


def _direct_door_sent(rng: random.Random, door: tuple[str, str], item: tuple[str, str]) -> list[str]:
    if rng.random() < 0.5:
        return ["the", door[0], door[1]] + rng.choice(DOOR_VERBS) + ["the", item[0], item[1], "."]
    return ["the", item[0], item[1], "can", "unseal", "the", door[0], door[1], "."]


def _anaphoric_door_sent(rng: random.Random, door: tuple[str, str], places: list, times: list,
                         long_extrap: bool = False) -> list[str]:
    pl = rng.choice(places)
    tm = rng.choice(times)
    if long_extrap:
        pl2 = rng.choice([p for p in places if p != pl])
        tm2 = rng.choice([t for t in times if t != tm])
        if rng.random() < 0.5:
            drel = rng.choice(DOOR_REL)
            return (
                ["the", door[0], door[1], ","] + drel + [pl[0], pl[1]] + tm
                + ["after", "crossing", "the", pl2[0], pl2[1]] + tm2
                + [","] + rng.choice(DOOR_VERBS) + ["it", "."]
            )
        else:
            return (
                ["it", ",", "found", "near", "the", pl[0], pl[1]] + tm
                + ["after", "crossing", "the", pl2[0], pl2[1]] + tm2
                + [",", "unlocks", "the", door[0], door[1], "."]
            )
    mode = rng.choices([0, 1, 2, 3], weights=[25, 30, 25, 20])[0]
    if mode == 0:
        return ["it", "can", "unseal", "the", door[0], door[1], "."]
    elif mode == 1:
        return ["it", ",", "found", "near", "the", pl[0], pl[1]] + tm + [",", "unlocks", "the", door[0], door[1], "."]
    elif mode == 2:
        drel = rng.choice(DOOR_REL)
        return ["the", door[0], door[1], ","] + drel + [pl[0], pl[1]] + tm + [","] + rng.choice(DOOR_VERBS) + ["it", "."]
    else:
        return ["the", door[0], door[1]] + rng.choice(DOOR_VERBS) + ["it", "."]


def make_v18_1hop_dataset(n: int, females: list, males: list, adjs: list, nouns: list,
                          places: list, times: list, stoi: dict, seed: int,
                          long_extrap: bool = False, is_train: bool = False):
    """
    1-Hop Cross-Sentence Anaphora QA with INTERVENING cross-gender/object distractors!
    - On ALL eval splits (`is_train=False`): 100% hard interleaved cross-gender blocks (every queried
      person has >=1 intervening cross-gender/object distractor sentence between intro & pronoun!).
    - On train (`is_train=True`): 40% natural single-gender stories + 60% interleaved cross-gender
      stories (mirroring real prose where female & male discourses don't have constant 1.0 marginal!).
    """
    rng = random.Random(seed)
    items_pool = [(a, nn) for a in adjs for nn in nouns]
    seqs, prompts, targets, sent_gaps = [], [], [], []
    for idx_ex in range(n):
        its = rng.sample(items_pool, 5)
        sents = []
        gap_map = {}
        people_items = []

        if is_train and (idx_ex % 2 == 0):
            # Natural single-gender story (50% of train: 25% female-only, 25% male-only;
            # ALL eval splits have is_train=False -> 100% hard interleaved cross-gender!)
            is_fem_story = (idx_ex % 4 == 0)
            pool = females if is_fem_story else males
            ps = rng.sample(pool, 3)
            if idx_ex % 8 == 0:
                sents.append(_direct_poss_sent(rng, ps[2], its[4], places, times))
            for k in range(2):
                sents.append(_person_intro(rng, ps[k], is_fem_story, places, times, long_extrap=False))
                p_i = len(sents) - 1
                sents.append(_obj_intro(rng, its[4], places, times, long_extrap=False))
                sents.append(_anaphoric_poss_sent(rng, is_fem_story, its[k], places, times, long_extrap=False))
                gap_map[ps[k]] = (len(sents) - 1) - p_i
                people_items.append((ps[k], its[k]))
        else:
            fs = rng.sample(females, 2)
            ms = rng.sample(males, 2)
            if is_train and (idx_ex % 4 == 1):
                extra_p = rng.choice([p for p in females + males if p not in fs and p not in ms])
                sents.append(_direct_poss_sent(rng, extra_p, its[4], places, times))

            for blk in range(2):
                f_nm, m_nm = fs[blk], ms[blk]
                it_f, it_m = its[blk * 2], its[blk * 2 + 1]
                f_first = rng.random() < 0.5
                if f_first:
                    sents.append(_person_intro(rng, f_nm, True, places, times, long_extrap=long_extrap))
                    p_f_intro = len(sents) - 1
                    sents.append(_person_intro(rng, m_nm, False, places, times, long_extrap=long_extrap))
                    p_m_intro = len(sents) - 1
                else:
                    sents.append(_person_intro(rng, m_nm, False, places, times, long_extrap=long_extrap))
                    p_m_intro = len(sents) - 1
                    sents.append(_person_intro(rng, f_nm, True, places, times, long_extrap=long_extrap))
                    p_f_intro = len(sents) - 1

                if long_extrap:
                    sents.append(_obj_intro(rng, its[4], places, times, long_extrap=True))

                if f_first:
                    sents.append(_anaphoric_poss_sent(rng, True, it_f, places, times, long_extrap=long_extrap))
                    gap_map[f_nm] = (len(sents) - 1) - p_f_intro
                    sents.append(_anaphoric_poss_sent(rng, False, it_m, places, times, long_extrap=long_extrap))
                    gap_map[m_nm] = (len(sents) - 1) - p_m_intro
                else:
                    sents.append(_anaphoric_poss_sent(rng, False, it_m, places, times, long_extrap=long_extrap))
                    gap_map[m_nm] = (len(sents) - 1) - p_m_intro
                    sents.append(_anaphoric_poss_sent(rng, True, it_f, places, times, long_extrap=long_extrap))
                    gap_map[f_nm] = (len(sents) - 1) - p_f_intro
            people_items = [(fs[0], its[0]), (ms[0], its[1]), (fs[1], its[2]), (ms[1], its[3])]

        qp, qit = rng.choice(people_items)
        toks = [w for s in sents for w in s]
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
        sent_gaps.append(gap_map[qp])
    return seqs, prompts, targets, sent_gaps


def make_v18_2hop_dataset(n: int, females: list, males: list, adjs: list, nouns: list,
                          door_adjs: list, places: list, times: list, stoi: dict, seed: int,
                          use_thought: bool = True, long_extrap: bool = False, is_train: bool = False):
    """
    2-Hop DOUBLE-ANAPHORA Multi-Sentence QA:
      - Hop 1 (Door -> Item): crosses INANIMATE OBJECT anaphor ("it") across an intervening person sentence!
      - Hop 2 (Item -> Person): crosses GENDER anaphor ("she"/"her" or "he"/"him") across intervening distractors!
      - On ALL eval splits (`is_train=False`): 100% hard interleaved cross-gender + object double-anaphora!
      - On train (`is_train=True`): 40% single-gender/direct-door variety so unsupervised backward PMI
        cleanly separates female, male, and inanimate-object coreference latches!
    """
    rng = random.Random(seed)
    items_pool = [(a, nn) for a in adjs for nn in nouns]
    doors_pool = [(da, dn) for da in door_adjs for dn in DOOR_NOUNS]
    seqs, prompts, targets, mid_items, gaps_info = [], [], [], [], []

    for idx_ex in range(n):
        fs = rng.sample(females, 2)
        ms = rng.sample(males, 2)
        its = rng.sample(items_pool, 3)
        drs = rng.sample(doors_pool, 2)

        sents = []
        door_to_ans = {}

        if is_train and (idx_ex % 5 in (0, 1)):
            # Natural single-gender + direct-door training passages (40% of train: 20% fem-only, 20% male-only;
            # ALL eval splits have is_train=False -> 100% hard interleaved double-anaphora!)
            is_fem_story = (idx_ex % 5 == 0)
            pool = fs if is_fem_story else ms
            if idx_ex % 10 == 0:
                sents.append(_direct_door_sent(rng, drs[1], its[2]))
            elif idx_ex % 10 == 1:
                sents.append(_direct_poss_sent(rng, pool[1], its[2], places, times))
            for k in range(2):
                sents.append(_person_intro(rng, pool[k], is_fem_story, places, times, long_extrap=False))
                p_pi = len(sents) - 1
                sents.append(_direct_door_sent(rng, drs[k], its[k]))
                sents.append(_anaphoric_poss_sent(rng, is_fem_story, its[k], places, times, long_extrap=False))
                g2 = (len(sents) - 1) - p_pi
                door_to_ans[drs[k]] = (its[k], pool[k], 0, g2)
            q_dr = rng.choice(drs)
        elif is_train and (idx_ex % 5 == 2):
            # Natural object-anaphor + direct-possession training passages (20% of train -> gives 'it' symmetric contrast!)
            p_pool = [fs[0], ms[0]]
            rng.shuffle(p_pool)
            for k in range(2):
                sents.append(_obj_intro(rng, its[k], places, times, long_extrap=False))
                p_oi = len(sents) - 1
                if rng.random() < 0.5:
                    sents.append(_direct_poss_sent(rng, p_pool[k], its[k], places, times))
                    sents.append(_anaphoric_door_sent(rng, drs[k], places, times, long_extrap=False))
                    g1 = (len(sents) - 1) - p_oi
                else:
                    sents.append(_anaphoric_door_sent(rng, drs[k], places, times, long_extrap=False))
                    g1 = (len(sents) - 1) - p_oi
                    sents.append(_direct_poss_sent(rng, p_pool[k], its[k], places, times))
                door_to_ans[drs[k]] = (its[k], p_pool[k], g1, 0)
            q_dr = rng.choice(drs)
        else:
            ep_specs = [
                (drs[0], its[0], fs[0], True,  ms[0], False),
                (drs[1], its[1], ms[1], False, fs[1], True),
            ]
            rng.shuffle(ep_specs)

            for dr, it, p_main, is_main_fem, p_dist, is_dist_fem in ep_specs:
                sents.append(_person_intro(rng, p_main, is_main_fem, places, times, long_extrap=long_extrap))
                p_pers_idx = len(sents) - 1
                sents.append(_obj_intro(rng, it, places, times, long_extrap=long_extrap))
                p_obj_idx = len(sents) - 1
                sents.append(_person_intro(rng, p_dist, is_dist_fem, places, times, long_extrap=long_extrap))
                if long_extrap:
                    extra_f = not is_main_fem
                    extra_p = rng.choice([x for x in (females if extra_f else males) if x != p_main and x != p_dist])
                    sents.append(_person_intro(rng, extra_p, extra_f, places, times, long_extrap=True))

                if rng.random() < 0.5:
                    sents.append(_anaphoric_door_sent(rng, dr, places, times, long_extrap=long_extrap))
                    g1 = (len(sents) - 1) - p_obj_idx
                    sents.append(_anaphoric_poss_sent(rng, is_main_fem, it, places, times, long_extrap=long_extrap))
                    g2 = (len(sents) - 1) - p_pers_idx
                else:
                    sents.append(_anaphoric_poss_sent(rng, is_main_fem, it, places, times, long_extrap=long_extrap))
                    g2 = (len(sents) - 1) - p_pers_idx
                    sents.append(_anaphoric_door_sent(rng, dr, places, times, long_extrap=long_extrap))
                    g1 = (len(sents) - 1) - p_obj_idx
                sents.append(_anaphoric_poss_sent(rng, is_dist_fem, its[2], places, times, long_extrap=False))

                door_to_ans[dr] = (it, p_main, g1, g2)
            q_dr = rng.choice(drs)

        q_it, q_p, g1, g2 = door_to_ans[q_dr]
        toks = [w for s in sents for w in s]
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
        gaps_info.append((g1, g2))
    return seqs, prompts, targets, mid_items, gaps_info


# ======================================================================================
# 2. v18 UNSUPERVISED LATCH-CAM COREFERENCE + POPCNT SPAN-ATTENTION ENGINE
# ======================================================================================

class LatchCorefSpanAttentionCAM(POPCNTSpanAttentionCAM):
    """
    v18 Unsupervised Coreference Latch-CAM + v17 POPCNT Span-Attention!
    ZERO hardcoded English pronouns, ZERO hardcoded gender/animacy word lists, ZERO floats!

    Extends v17 POPCNTSpanAttentionCAM with:
      1. Unsupervised Pronoun Discovery:
           - Finds high-frequency non-marker tokens whose passage-initial (S_0) rate is ~0%
             while their later-sentence rate is >= 2.5%, AND whose 64-bit syntactic signature
             matches open-class high-IDF entity slots via POPCNT Dice!
      2. Unsupervised Backward-PMI + Pure-Integer Chi-Square Coreference Latches (v12 extension):
           - Computes exact pure-integer 2x2 Pearson Chi-Square (zero floats) on prior 1..4 sentences.
           - Merges case-variant pronouns via trigger overlap + Zero-Contradiction Chi-Square Test
             ({she, her}, {he, him}, {it}) so distinct genders/animacies never merge even over shared genre words.
           - Retains strictly contrastive Chi-Square-weighted triggers (p < 0.008 pooled, p < 0.025 pairwise).
      3. Causal Latch-Indexed Entity-Slot CAM (~64 B SRAM):
           - Streams completed sentences S_0..S_{m-1} in strict chronological order.
           - Resolves pronouns in S_k to their active Latch-CAM antecedent span BEFORE updating
             Latch-CAM slots with newly triggered entities in S_k (preserving other latches cleanly
             across intervening cross-gender/cross-type distractor sentences!).
           - `naive_prev_only=True` provides a clean ablation baseline that ignores unsupervised
             latches and binds every pronoun blindly to the immediately preceding sentence's entity.
    """

    def __init__(self, V: int, train_seqs: list[list[int]], vocab: list[str] | None = None,
                 verbose: bool = True, naive_prev_only: bool = False, disable_coref: bool = False):
        super().__init__(V, train_seqs, vocab=None, verbose=False)
        self.naive_prev_only = naive_prev_only
        self.disable_coref = disable_coref
        self._rediscover_general_delimiters(train_seqs, vocab, verbose)
        self.anaphors: set[int] = set()
        self.anaphor_to_latch: dict[int, int] = {}
        self.latch_triggers: list[set[int]] = []
        self.latch_trig_w: list[dict[int, int]] = []
        self.n_coref_latches: int = 0
        self._coref_cache_key: tuple[int, ...] | None = None
        self._coref_cache_val: list[list[int]] = []
        if not disable_coref:
            self._discover_unsupervised_coref_latches(train_seqs, vocab, verbose)

    def _rediscover_general_delimiters(self, train_seqs: list[list[int]], vocab: list[str] | None, verbose: bool):
        """
        Generalizes v17 delimiter discovery to long multi-sentence passages (150-350 tokens):
          - `sent_sep`: maximizes unique sequence-initial right-neighbors `|{s[i+1] in start_toks}|`
            (17+ for '.' vs <=1 for prepositions 'from'/'near' or ',').
          - `once_toks`: scans full vocab `range(V)` (not just rank[:40]) so once-per-passage markers
            ('?', '<thought>', '</thought>', '->', '<eos>') are always recovered on long passages.
        """
        V = self.V
        flat = [tok for s in train_seqs for tok in s]
        N = len(flat)
        ids = np.array(flat, dtype=np.int64)
        tf = np.bincount(ids, minlength=V).astype(np.int64)
        rank = np.argsort(-tf)
        n_seq = len(train_seqs)

        start_toks = set(s[0] for s in train_seqs if s)
        sep_best = (-1, -1)
        for tid in rank[:24]:
            tid = int(tid)
            if tf[tid] / max(1, n_seq) < 3.0:
                continue
            if int(((ids[:-1] == tid) & (ids[1:] == tid)).sum()) > 0:
                continue
            r_nb = ids[1:][ids[:-1] == tid]
            l_nb = ids[:-1][ids[1:] == tid]
            if len(r_nb) == 0 or len(l_nb) == 0:
                continue
            r_start_uniq = len(set(r_nb.tolist()) & start_toks)
            l_div = len(set(l_nb.tolist()))
            r_div = len(set(r_nb.tolist()))
            score = r_start_uniq * 10000 + min(l_div, r_div) * 100 + int(tf[tid] // max(1, n_seq))
            if score > sep_best[0]:
                sep_best = (score, tid)
        self.sent_sep = sep_best[1]

        # Re-discover balanced appositive delimiter (',') given exact sent_sep
        app_best = (-1, -1)
        for tid in rank[:20]:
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

        # Scan full vocab for once-per-sequence structural delimiters
        sub_seqs = train_seqs[:400]
        n_sub = max(1, len(sub_seqs))
        self.once_toks = set()
        for tid in range(V):
            if tf[tid] == 0:
                continue
            c1 = sum(1 for s in sub_seqs if s.count(tid) == 1)
            if c1 * 100 >= 95 * n_sub:
                self.once_toks.add(tid)

        # Recompute pure-integer sentence IDF & glue masks cleanly with exact sent_sep & once_toks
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
                idf_w[i] = 256
            elif df_sent[i] == 0:
                idf_w[i] = 0
            elif df_sent[i] * 4 >= n_sents_tot:
                idf_w[i] = 0
            else:
                base_idf = max(32, min(256, int(round(48.0 * math.log2(n_sents_tot / float(df_sent[i]))))))
                idf_w[i] = (base_idf >> 2) if (df_q[i] * 5 >= n_seq) else base_idf
        self.idf_w = idf_w
        self.key_allowed = [bool(idf_w[i] >= 48) for i in range(V)]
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
                f"  v18 Unsupervised Delimiters -> sent_sep={s_nm} | appositive_parity={a_nm} | "
                f"once_markers={o_nm} | idf_entities={sum(self.key_allowed)}/{V} (incl. 100% OOD)"
            )

    def _discover_unsupervised_coref_latches(self, train_seqs: list[list[int]],
                                             vocab: list[str] | None, verbose: bool):
        V = self.V
        sep = self.sent_sep
        once = self.once_toks

        # Split every training passage into completed sentences (before question/answer suffix)
        passages: list[list[list[int]]] = []
        s0_cnt = np.zeros(V, dtype=np.int64)
        slater_cnt = np.zeros(V, dtype=np.int64)
        occ_tot = np.zeros(V, dtype=np.int64)
        bnd_slot_cnt = np.zeros(V, dtype=np.int64)
        n_s0 = 0
        n_slater = 0
        for s in train_seqs:
            sents = []
            st = 0
            for i, tok in enumerate(s):
                if tok == sep:
                    if i > st:
                        sents.append(s[st:i])
                    st = i + 1
            if len(sents) < 2:
                continue
            passages.append(sents)
            n_s0 += 1
            for u in set(sents[0]):
                s0_cnt[u] += 1
            for idx_sk, sk in enumerate(sents):
                L_sk = len(sk)
                for pos_w, w in enumerate(sk):
                    occ_tot[w] += 1
                    # Standalone argument slot: sentence-initial (p == 0) OR sentence-final (p == L-1)
                    if pos_w == 0 or pos_w == L_sk - 1:
                        bnd_slot_cnt[w] += 1
                if idx_sk >= 1:
                    n_slater += 1
                    for u in set(sk):
                        slater_cnt[u] += 1

        # 1. Auto-discover anaphors (pronouns) via 3 purely unsupervised linguistic laws:
        #    (a) High frequency in later sentences (>= 2.5% of S_{>=1})
        #    (b) Virtually NEVER start passage-initial S_0 (s0_rate <= 0.05 * later_rate!)
        #    (c) Standalone argument slot (p==0 or p==L-1 in >=85% of occurrences, excluding
        #        nouns modified by a preceding high-IDF adjective, verbs, adverbs, & prepositions!)
        #    (d) Positive POPCNT syntactic Dice overlap with high-IDF S_0 entities!
        s0_rare = [w for w in range(V) if s0_cnt[w] > 0 and self.idf_w[w] >= 120 and self.sig_pop[w] > 0]
        anaphor_cands = []
        for w in range(V):
            if w == sep or w == self.app_tok or w in once:
                continue
            if slater_cnt[w] * 1000 < 25 * max(1, n_slater):
                continue
            if s0_cnt[w] * max(1, n_slater) * 20 > slater_cnt[w] * max(1, n_s0):
                continue
            if occ_tot[w] == 0 or bnd_slot_cnt[w] * 100 < 85 * occ_tot[w]:
                continue
            mx_dice = 0
            if self.sig_pop[w] > 0:
                for ew in s0_rare[:64]:
                    d = self._dice_64(w, ew)
                    if d > mx_dice:
                        mx_dice = d
            if mx_dice >= 16:
                anaphor_cands.append(w)

        cand_set = set(anaphor_cands)

        # Pure-integer exact 2x2 Pearson Chi-Square (10 * chi^2, ZERO floats!)
        def _int_chi2_x10(a: int, n1: int, c: int, n2: int) -> tuple[int, bool]:
            b = n1 - a
            d = n2 - c
            tot = n1 + n2
            den = n1 * n2 * (a + c) * (b + d)
            if den <= 0:
                return 0, False
            diff = a * d - b * c
            return (10 * diff * diff * tot) // den, (diff > 0)

        # 2. Unsupervised backward cross-sentence PMI & Chi-Square stats (prior 1..4 sentences)
        total_sent = max(1, n_s0 + n_slater)
        df_all = s0_cnt + slater_cnt
        p_occ = {p: 0 for p in anaphor_cands}
        p_back = {p: np.zeros(V, dtype=np.int64) for p in anaphor_cands}
        tot_win_sents = 0
        prior_df = np.zeros(V, dtype=np.int64)

        for sents in passages:
            for k in range(1, len(sents)):
                lo = max(0, k - 4)
                win_toks = set()
                for j in range(lo, k):
                    win_toks.update(sents[j])
                tot_win_sents += 1
                for u in win_toks:
                    prior_df[u] += 1
                sk_set = set(sents[k])
                for p in anaphor_cands:
                    if p in sk_set:
                        p_occ[p] += 1
                        arr = p_back[p]
                        for u in win_toks:
                            arr[u] += 1

        # Extract sharp backward trigger sets per anaphor (pure-integer lift >= 1.25x & count >= 20)
        p_trigs: dict[int, set[int]] = {}
        valid_anaphors = []
        for p in anaphor_cands:
            trigs = set()
            po = max(1, p_occ[p])
            arr = p_back[p]
            for u in range(V):
                if u in cand_set or u == sep or u == self.app_tok or u in once:
                    continue
                if df_all[u] * 100 >= 45 * total_sent:
                    continue
                c_pu = int(arr[u])
                if c_pu < 20 or prior_df[u] < 20:
                    continue
                if c_pu * tot_win_sents * 100 >= 125 * po * int(prior_df[u]):
                    trigs.add(u)
            if len(trigs) >= 2:
                p_trigs[p] = trigs
                valid_anaphors.append(p)

        self.anaphors = set(valid_anaphors)

        # 3. Merge case-variant pronouns via Trigger Overlap + Zero-Contradiction Chi-Square Test!
        #    Case variants ({she, her} or {he, him}) share positive backward triggers AND have
        #    ZERO statistically significant antecedent contradictions (contra_chi2 < 400),
        #    whereas distinct genders/animacies ({she} vs {he} or {it}) fail violently (contra_chi2 >> 1000)!
        groups: list[list[int]] = []
        used = set()
        for p in sorted(valid_anaphors):
            if p in used:
                continue
            grp = [p]
            used.add(p)
            tp = p_trigs[p]
            po, ap = p_occ[p], p_back[p]
            for q in sorted(valid_anaphors):
                if q in used:
                    continue
                tq = p_trigs[q]
                inter = len(tp & tq)
                union = max(1, len(tp | tq))
                if inter < 2 or inter * 100 < 25 * union:
                    continue
                qo, aq = p_occ[q], p_back[q]
                contra_sum = 0
                for u in range(V):
                    if u in cand_set or u == sep or u == self.app_tok or u in once:
                        continue
                    c2, _ = _int_chi2_x10(int(ap[u]), po, int(aq[u]), qo)
                    if c2 >= 50:  # chi^2 >= 5.0
                        contra_sum += c2
                if contra_sum < 400:
                    grp.append(q)
                    used.add(q)
            groups.append(grp)

        # 4. Build crisp latch-exclusive weighted trigger sets via pooled pure-integer Chi-Square!
        #    Word u triggers latch li iff u is statistically enriched for li over BOTH:
        #      (a) pooled other latches (ratio >= 1.25x & chi^2 >= 10.0, p < 0.0015), AND
        #      (b) EVERY individual other latch oj != li (ratio >= 1.20x & chi^2 >= 6.0)!
        #    This eliminates ALL random noise ('rested', 'young', 'charm') AND shared genre words ('unlocks')!
        g_occ = [sum(p_occ[p] for p in grp) for grp in groups]
        g_back = [sum(p_back[p] for p in grp) for grp in groups]
        n_g = len(groups)

        self.latch_triggers = [set() for _ in groups]
        self.latch_trig_w = [{} for _ in groups]
        for li in range(n_g):
            n1 = g_occ[li]
            arr1 = g_back[li]
            n2_pool = sum(g_occ[oj] for oj in range(n_g) if oj != li)
            for u in range(V):
                if u in cand_set or u == sep or u == self.app_tok or u in once:
                    continue
                if df_all[u] * 100 >= 45 * total_sent:
                    continue
                a = int(arr1[u])
                if a < 25:
                    continue
                c_all = int(prior_df[u])
                if a * tot_win_sents * 100 < 120 * n1 * max(1, c_all):
                    continue
                if n_g == 1:
                    if a * tot_win_sents * 100 >= 130 * n1 * max(1, c_all):
                        w_u = min(500, (a * tot_win_sents * 100) // max(1, n1 * c_all))
                        self.latch_triggers[li].add(u)
                        self.latch_trig_w[li][u] = w_u
                    continue
                c_pool = sum(int(g_back[oj][u]) for oj in range(n_g) if oj != li)
                c2_pool, pos_pool = _int_chi2_x10(a, n1, c_pool, n2_pool)
                if (not pos_pool) or c2_pool < 70 or (a * n2_pool * 100 < 125 * c_pool * n1):
                    continue
                beats_all = True
                for oj in range(n_g):
                    if oj == li:
                        continue
                    c_oj = int(g_back[oj][u])
                    n2_oj = g_occ[oj]
                    c2_oj, pos_oj = _int_chi2_x10(a, n1, c_oj, n2_oj)
                    if (not pos_oj) or c2_oj < 50 or (a * n2_oj * 100 < 120 * c_oj * n1):
                        beats_all = False
                        break
                if beats_all:
                    self.latch_triggers[li].add(u)
                    self.latch_trig_w[li][u] = min(500, c2_pool)

        self.anaphor_to_latch = {}
        for li, grp in enumerate(groups):
            for p in grp:
                self.anaphor_to_latch[p] = li
        self.n_coref_latches = len(groups)

        # Mark discovered pronouns as glue so they aren't chosen as answers when resolved
        for p in self.anaphors:
            self.is_glue[p] = True
            self.idf_w[p] = 0
            self.key_allowed[p] = False

        if verbose and vocab is not None:
            mode_tag = "NAIVE-PREV-ABLATION" if self.naive_prev_only else "UNSUPERVISED-LATCH-CAM"
            print(f"  v18 Coref Discovery [{mode_tag}] -> auto-anaphors={[vocab[p] for p in sorted(self.anaphors)]}")
            for li, grp in enumerate(groups):
                a_names = [vocab[p] for p in grp]
                t_names = sorted(
                    self.latch_triggers[li],
                    key=lambda u: self.latch_trig_w[li].get(u, 0),
                    reverse=True,
                )
                print(
                    f"    COREF_LATCH[{li}] anaphors={a_names} | "
                    f"top_triggers={[vocab[u] for u in t_names[:10]]} ({len(t_names)} total)"
                )

    def _extract_primary_entity_span(self, sent: list[int], app_tok: int) -> list[int]:
        """
        Extract the primary non-appositive high-IDF entity span (1 or 2 contiguous tokens)
        from a sentence (works identically on 100% unseen OOD names & 2-token OOD items!).
        """
        in_app = 0
        span = []
        for w in sent:
            if app_tok >= 0 and w == app_tok:
                in_app ^= 1
                if span:
                    break
                continue
            if in_app:
                continue
            # High-IDF non-glue entity token (incl. 100% OOD with idf_w == 256!)
            if (not self.is_glue[w]) and self.idf_w[w] >= 120:
                span.append(w)
                if len(span) >= 2:
                    break
            elif span:
                break
        return span

    def _resolve_prior_sentences(self, seq: list[int], t: int) -> tuple[list[list[int]], int]:
        """
        Stream completed prior sentences causally through Latch-Indexed Entity-Slot CAM (~64 B SRAM):
          1. Resolve any discovered anaphors in sentence S_k using active Latch-CAM slots from S_0..S_{k-1}.
          2. Update Latch-CAM slots with newly triggered primary entity spans in S_k.
        """
        raw_spans, q_start = self._split_prior_sentences(seq, t)
        if not raw_spans:
            return [], q_start

        # Exact causal streaming cache: once completed sentences seq[:q_start] are frozen,
        # Latch-CAM resolves them once at the '.' boundary rather than re-scanning on every token.
        cache_key = tuple(seq[:q_start])
        if cache_key == self._coref_cache_key:
            return self._coref_cache_val, q_start

        app_tok = self.app_tok
        a2l = self.anaphor_to_latch
        trig_w = self.latch_trig_w
        n_l = self.n_coref_latches

        latch_slot: list[list[int]] = [[] for _ in range(n_l)]
        last_entity: list[int] = []
        resolved_sents: list[list[int]] = []

        for s_lo, s_hi in raw_spans:
            sent = seq[s_lo:s_hi]
            # 1. Resolve anaphors in `sent` strictly from prior Latch-CAM state!
            res_s: list[int] = []
            has_anaphor_for_latch = set()
            for w in sent:
                li = a2l.get(w, -1)
                if li >= 0:
                    has_anaphor_for_latch.add(li)
                    ant = last_entity if self.naive_prev_only else latch_slot[li]
                    if ant:
                        res_s.extend(ant)
                    else:
                        res_s.append(w)
                else:
                    res_s.append(w)
            resolved_sents.append(res_s)

            # 2. Update Latch-CAM slots with any newly introduced subject entity in `sent`!
            #    (If `sent[0]` is already a pronoun, the sentence continues an existing entity rather than
            #    introducing a new subject, so do not mistake its verb phrase for a new entity!)
            prim = [] if (sent and sent[0] in a2l) else self._extract_primary_entity_span(sent, app_tok)
            if prim:
                last_entity = prim
                if not self.naive_prev_only:
                    s_set = set(sent)
                    # Pure-integer chi2-weighted latch scoring across non-entity descriptor/predicate words
                    best_li, best_sc = -1, 0
                    for li in range(n_l):
                        if li in has_anaphor_for_latch:
                            continue
                        tw = trig_w[li]
                        sc = sum(tw[u] for u in s_set if (u in tw) and (u not in prim))
                        if sc > best_sc:
                            best_sc = sc
                            best_li = li
                    if best_li >= 0:
                        latch_slot[best_li] = prim

        self._coref_cache_key = cache_key
        self._coref_cache_val = resolved_sents
        return resolved_sents, q_start

    def extract_candidates(self, seq: list[int], t: int) -> list[tuple[int, list[int]]]:
        """
        Pure-integer Latch-CAM Coref Resolution -> POPCNT Span-Attention -> 120-bit Dynamic Role Signature!
        """
        if t < 4:
            return []
        res_sents, q_start = self._resolve_prior_sentences(seq, t)
        if not res_sents:
            return []

        ka = self.key_allowed
        idf_w = self.idf_w
        glue = self.is_glue
        pos_tok = self.pos_tok
        app_tok = self.app_tok
        once_toks = self.once_toks
        NP = self.N_POS + 2  # 26 (0..23 seen POS, 24 = OOD, 25 = SENT_BOUNDARY)

        # 1. Segment active question/thought suffix seq[q_start:t] by unsupervised `once_toks`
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
        prev_keys = segs[-2] if ((not ended_at_marker) and len(q_keys) == 1 and len(segs) >= 2) else []
        q_key_set = set(q_keys)
        prev_key_set = set(prev_keys)

        # 2. Score every coref-resolved prior sentence by IDF Entity Match + Contiguous Pair + POPCNT Dice!
        #    Note: For a query entity like ["mira"], BOTH its intro sentence ("mira , the woman ... arrived .")
        #    AND its resolved anaphoric possession sentence ("[mira] carefully carries the jade mask .")
        #    contain "mira"! Keep top-3 tied entity-match sentences so BOTH intro & possession/door spans are seen!
        scored_sents = []
        max_ent_sc = 0
        for rs in res_sents:
            ent_sc = 0
            hit_positions = []
            matched_q = set()
            matched_p = set()
            for p, wp in enumerate(rs):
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
            if len(q_keys) >= 2:
                for qi in range(len(q_keys) - 1):
                    q0, q1 = q_keys[qi], q_keys[qi + 1]
                    if idf_w[q0] >= 48 and idf_w[q1] >= 32:
                        for p in range(len(rs) - 1):
                            if rs[p] == q0 and rs[p + 1] == q1:
                                ent_sc += 192
                                break
            if len(prev_keys) >= 2:
                for qi in range(len(prev_keys) - 1):
                    q0, q1 = prev_keys[qi], prev_keys[qi + 1]
                    if idf_w[q0] >= 48 and idf_w[q1] >= 32:
                        for p in range(len(rs) - 1):
                            if rs[p] == q0 and rs[p + 1] == q1:
                                ent_sc += 96
                                break
            syn_sc = 0
            for qc in cur_ctx[-3:]:
                if self.sig_pop[qc] > 0:
                    mx_d = 0
                    for wp in rs:
                        d = self._dice_64(qc, wp)
                        if d > mx_d:
                            mx_d = d
                    syn_sc += (mx_d >> 3)

            if ent_sc > max_ent_sc:
                max_ent_sc = ent_sc
            scored_sents.append((ent_sc, syn_sc, rs, hit_positions))

        if max_ent_sc <= 0:
            return []

        # Retain up to 3 sentences within 48 of max_ent_sc so intro + resolved possession + door joins are ALL kept!
        top_sents = [x for x in scored_sents if x[0] >= max_ent_sc - 48]
        top_sents.sort(key=lambda x: (x[0], x[1]), reverse=True)
        best_sents = [(x[2], x[3]) for x in top_sents[:3]]

        # 3. Build 120-bit Dynamic Role Signature K_ctx(p) for every candidate in matched resolved spans!
        prev_emitted = seq[t - 1]
        cand_map: dict[int, list[int]] = {}
        for rs, hit_pos in best_sents:
            L_rs = len(rs)
            q_mid = hit_pos[0]
            in_app = 0
            app_state = [0] * L_rs
            for p in range(L_rs):
                if app_tok >= 0 and rs[p] == app_tok:
                    in_app ^= 1
                app_state[p] = in_app

            for p in range(L_rs):
                w = rs[p]
                if glue[w] or (w in q_key_set):
                    continue
                pl1 = int(pos_tok[rs[p - 1]]) if p > 0 else self.POS_BND
                pr1 = int(pos_tok[rs[p + 1]]) if (p + 1) < L_rs else self.POS_BND
                pl2 = int(pos_tok[rs[p - 2]]) if (p - 2) >= 0 else self.POS_BND
                pr2 = int(pos_tok[rs[p + 2]]) if (p + 2) < L_rs else self.POS_BND

                bits = [pl1, NP + pr1, 2 * NP + pl2, 3 * NP + pr2]
                base = 4 * NP  # 104
                if p == 0: bits.append(base + 0)
                if p == L_rs - 1: bits.append(base + 1)
                if p < q_mid: bits.append(base + 2)
                if p > q_mid: bits.append(base + 3)
                if app_state[p]: bits.append(base + 4)
                else: bits.append(base + 5)
                if p > 0 and rs[p - 1] == prev_emitted:
                    bits.append(base + 6)
                left_ent = (p > 0) and ka[rs[p - 1]]
                right_ent = (p + 1 < L_rs) and ka[rs[p + 1]]
                if right_ent and not left_ent: bits.append(base + 7)
                elif left_ent and not right_ent: bits.append(base + 8)
                elif (not left_ent) and (not right_ent): bits.append(base + 9)
                else: bits.append(base + 10)
                if not app_state[p]:
                    bits.append(base + 11)

                if w not in cand_map:
                    cand_map[w] = bits

        # 4. Recent <thought> copy slots (for </thought> -> final_answer)
        base_rec = 4 * NP + 12  # 116
        for ri, lag in enumerate((2, 3, 4, 5)):
            pos_r = t - lag
            if pos_r >= q_start:
                w = seq[pos_r]
                if not glue[w]:
                    cand_map.setdefault(w, []).append(base_rec + ri)

        return list(cand_map.items())


# ======================================================================================
# 3. MAIN BENCHMARK RUNNER (PROBES A, B, C: CROSS-SENTENCE ANAPHORA + DOUBLE-ANAPHORA 2-HOP)
# ======================================================================================

def run_v18_suite():
    vocab, stoi = build_v18_vocab()
    V = len(vocab)
    eos_id = stoi["<eos>"]
    qmark_id = stoi["?"]
    th_s = stoi["<thought>"]
    th_e = stoi["</thought>"]

    print("=" * 108)
    print("v18 UNIFIED PURE-BOOLEAN COREFERENCE BENCHMARK (v12 Unsupervised Latches + Latch-CAM + v17 POPCNT + <thought>)")
    print(f"Open Vocab: {V} words (Seen + 100% Unseen OOD People, Items, Doors, Places, & Times | ZERO Pronoun Lists)")
    print("=" * 108)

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

    def _build_samples_fast(model, seqs, bg_prob=0.15, seed=42):
        """Discover clauses over 100% of tokens; extract candidates for 100% of QA tokens + 15% bg sample."""
        freq = collections.Counter()
        for seq in seqs:
            for t in range(1, len(seq)):
                for k in model._keys_for_step(seq, t):
                    freq[k] += 1
        for k, cnt in freq.most_common(12000):
            if cnt >= 2 or k[0] in (0, 1, 6, 7, 12, 13, 14, 15):
                model.key_to_cid[k] = model.n_C
                model.n_C += 1
        model.W = torch.zeros((model.n_C, model.V), dtype=torch.int32)
        model.W_role = torch.zeros((model.n_C, model.cam.N_ROLE_BITS), dtype=torch.int32)
        model.cid_is_ptr = torch.zeros(model.n_C, dtype=torch.bool)
        for k, cid in model.key_to_cid.items():
            if k[0] in (1, 12, 13, 14, 15):
                model.cid_is_ptr[cid] = True
        rng = random.Random(seed)
        g_get = model.key_to_cid.get
        samples = []
        for seq in seqs:
            q_pos = seq.index(qmark_id) if qmark_id in seq else len(seq)
            for t in range(1, len(seq)):
                if t <= q_pos and rng.random() >= bg_prob:
                    continue
                cids = [cid for k in model._keys_for_step(seq, t) if (cid := g_get(k)) is not None]
                f_idx = torch.tensor(cids, dtype=torch.long) if cids else None
                cands = model.cam.extract_candidates(seq, t)
                samples.append((f_idx, cands, seq[t], t, seq))
        return samples

    # ==================================================================================
    # PROBE A: 1-HOP CROSS-SENTENCE ANAPHORA QA (ZERO SURFACE OVERLAP + INTERVENING DISTRACTORS)
    # ==================================================================================
    print("\n" + "=" * 108)
    print("PROBE A — 1-HOP CROSS-SENTENCE ANAPHORA QA (Zero Surface Overlap + Intervening Cross-Gender Distractors)")
    print("=" * 108)
    tr1_s, _, _, tr1_g = make_v18_1hop_dataset(700, SEEN_FEMALES, SEEN_MALES, SEEN_ADJS, SEEN_NOUNS, SEEN_PLACES, SEEN_TIMES, stoi, seed=111, is_train=True)
    vs1_s, vs1_p, vs1_t, _     = make_v18_1hop_dataset(200, SEEN_FEMALES, SEEN_MALES, SEEN_ADJS, SEEN_NOUNS, SEEN_PLACES, SEEN_TIMES, stoi, seed=222)
    vo1_s, vo1_p, vo1_t, vo1_g = make_v18_1hop_dataset(200, OOD_FEMALES, OOD_MALES, OOD_ADJS, OOD_NOUNS, OOD_PLACES, OOD_TIMES, stoi, seed=333)
    vl1_s, vl1_p, vl1_t, vl1_g = make_v18_1hop_dataset(200, OOD_FEMALES, OOD_MALES, OOD_ADJS, OOD_NOUNS, OOD_PLACES, OOD_TIMES, stoi, seed=444, long_extrap=True)
    print(
        f"  Antecedent->Pronoun Gap (sents): Train=[{min(tr1_g)}..{max(tr1_g)}] (avg {np.mean(tr1_g):.1f}) | "
        f"Val-OOD=[{min(vo1_g)}..{max(vo1_g)}] (avg {np.mean(vo1_g):.1f}) | "
        f"Val-OOD-Long=[{min(vl1_g)}..{max(vl1_g)}] (avg {np.mean(vl1_g):.1f} sents + 20-tok clauses!)"
    )

    sm1 = torch.zeros(V, dtype=torch.bool)
    for s in tr1_s:
        for tok in s: sm1[tok] = True

    cam_v17_1 = LatchCorefSpanAttentionCAM(V, tr1_s, vocab, verbose=False, disable_coref=True)
    cam_naive_1 = LatchCorefSpanAttentionCAM(V, tr1_s, vocab, verbose=False, naive_prev_only=True)
    cam_v18_1 = LatchCorefSpanAttentionCAM(V, tr1_s, vocab, verbose=True, naive_prev_only=False)

    # 1. v13 Fixed-Offset CAM-WM
    t0 = time.time()
    m13_1 = ReasoningTsetlinLM(V, wm_engine=ExactCAMWorkingMemory(cam_v17_1.key_allowed), eos_id=eos_id)
    m13_1.fit(_qa_focused_samples(m13_1.build_samples(tr1_s, discover=True)), epochs=5, seen_vocab=sm1, drop_tok_mask=cam_v17_1.key_allowed)
    print(
        f"  v13 Fixed-Offset CAM-WM ([-4..+4])      | Val-Seen: {eval_v13_1hop(m13_1, vs1_p, vs1_t):5.1f}% | "
        f"Val-OOD: {eval_v13_1hop(m13_1, vo1_p, vo1_t):5.1f}% | Val-OOD-Long: {eval_v13_1hop(m13_1, vl1_p, vl1_t):5.1f}% | {time.time()-t0:.1f}s"
    )

    # 2. v17 POPCNT Span-Attention (NO Latch-CAM Coref -> proves v17 fails without coreference!)
    t0 = time.time()
    m17_1 = UnifiedV17TsetlinLM(V, cam_v17_1)
    m17_1.fit(_build_samples_fast(m17_1, tr1_s), epochs=5, seen_vocab=sm1, drop_tok_mask=cam_v17_1.key_allowed, answer_only_after={qmark_id})
    s17, _ = eval_v17_1hop(m17_1, vs1_p, vs1_t, eos_id)
    o17, _ = eval_v17_1hop(m17_1, vo1_p, vo1_t, eos_id)
    l17, _ = eval_v17_1hop(m17_1, vl1_p, vl1_t, eos_id)
    print(f"  v17 POPCNT-Attn (NO Coref Latch-CAM)    | Val-Seen: {s17:5.1f}% | Val-OOD: {o17:5.1f}% | Val-OOD-Long: {l17:5.1f}% | {time.time()-t0:.1f}s")

    # 3. v18-Ablation: Naive Prev-Sentence Pronoun Binding (NO Unsupervised Latches!)
    t0 = time.time()
    m_nv1 = UnifiedV17TsetlinLM(V, cam_naive_1)
    m_nv1.fit(_build_samples_fast(m_nv1, tr1_s), epochs=5, seen_vocab=sm1, drop_tok_mask=cam_naive_1.key_allowed, answer_only_after={qmark_id})
    snv, _ = eval_v17_1hop(m_nv1, vs1_p, vs1_t, eos_id)
    onv, _ = eval_v17_1hop(m_nv1, vo1_p, vo1_t, eos_id)
    lnv, _ = eval_v17_1hop(m_nv1, vl1_p, vl1_t, eos_id)
    print(f"  v18-Ablation (Naive Prev-Sent, No Latch)| Val-Seen: {snv:5.1f}% | Val-OOD: {onv:5.1f}% | Val-OOD-Long: {lnv:5.1f}% | {time.time()-t0:.1f}s")

    # 4. Matched FP32 CleanGPT Causal Transformer (~280k params)
    t0 = time.time()
    tf1 = CleanGPTQA(V, d=96, n_layers=3, n_heads=4, d_ff=256, max_len=320)
    train_neural_qa(tf1, tr1_s, V, steps=550, lr=3e-3, qmark_id=qmark_id, seen_vocab=sm1)
    print(
        f"  FP32 CleanGPT ({sum(p.numel() for p in tf1.parameters())//1000}k, 550 st)           | Val-Seen: {eval_neural_1hop(tf1, vs1_p, vs1_t):5.1f}% | "
        f"Val-OOD: {eval_neural_1hop(tf1, vo1_p, vo1_t):5.1f}% | Val-OOD-Long: {eval_neural_1hop(tf1, vl1_p, vl1_t):5.1f}% | {time.time()-t0:.1f}s"
    )

    # 5. v18 Unified (Unsupervised Latch-CAM Coref + POPCNT Span-Attn + Dynamic Role-CAM!)
    t0 = time.time()
    m18_1 = UnifiedV17TsetlinLM(V, cam_v18_1)
    m18_1.fit(_build_samples_fast(m18_1, tr1_s), epochs=5, seen_vocab=sm1, drop_tok_mask=cam_v18_1.key_allowed, answer_only_after={qmark_id})
    s18, _   = eval_v17_1hop(m18_1, vs1_p, vs1_t, eos_id)
    o18, us1 = eval_v17_1hop(m18_1, vo1_p, vo1_t, eos_id)
    l18, _   = eval_v17_1hop(m18_1, vl1_p, vl1_t, eos_id)
    print(f"  v18 Unified Unsup-Latch-CAM + POPCNT    | Val-Seen: {s18:5.1f}% | Val-OOD: {o18:5.1f}% | Val-OOD-Long: {l18:5.1f}% | {us1:5.0f} us/tok | {time.time()-t0:.1f}s")

    # ==================================================================================
    # PROBE B & C: 2-HOP DOUBLE-ANAPHORA MULTI-SENTENCE QA ("it" + "she/he/her/him" + <thought>)
    # ==================================================================================
    print("\n" + "=" * 108)
    print("PROBE B & C — 2-HOP DOUBLE-ANAPHORA MULTI-SENTENCE QA (Object 'it' + Person 'she/he/her/him' + <thought>)")
    print("=" * 108)
    tr2_s, _, _, _, tr2_g = make_v18_2hop_dataset(900, SEEN_FEMALES, SEEN_MALES, SEEN_ADJS, SEEN_NOUNS, SEEN_DOOR_ADJS, SEEN_PLACES, SEEN_TIMES, stoi, seed=511, use_thought=True, is_train=True)
    vs2_s, vs2_p, vs2_t, vs2_m, _     = make_v18_2hop_dataset(200, SEEN_FEMALES, SEEN_MALES, SEEN_ADJS, SEEN_NOUNS, SEEN_DOOR_ADJS, SEEN_PLACES, SEEN_TIMES, stoi, seed=622, use_thought=True)
    vo2_s, vo2_p, vo2_t, vo2_m, vo2_g = make_v18_2hop_dataset(200, OOD_FEMALES, OOD_MALES, OOD_ADJS, OOD_NOUNS, OOD_DOOR_ADJS, OOD_PLACES, OOD_TIMES, stoi, seed=733, use_thought=True)
    vl2_s, vl2_p, vl2_t, vl2_m, vl2_g = make_v18_2hop_dataset(200, OOD_FEMALES, OOD_MALES, OOD_ADJS, OOD_NOUNS, OOD_DOOR_ADJS, OOD_PLACES, OOD_TIMES, stoi, seed=844, use_thought=True, long_extrap=True)
    tr2d_s, _, _, _, _ = make_v18_2hop_dataset(900, SEEN_FEMALES, SEEN_MALES, SEEN_ADJS, SEEN_NOUNS, SEEN_DOOR_ADJS, SEEN_PLACES, SEEN_TIMES, stoi, seed=511, use_thought=False, is_train=True)
    vo2d_s, vo2d_p, vo2d_t, vo2d_m, _ = make_v18_2hop_dataset(200, OOD_FEMALES, OOD_MALES, OOD_ADJS, OOD_NOUNS, OOD_DOOR_ADJS, OOD_PLACES, OOD_TIMES, stoi, seed=733, use_thought=False)

    print(
        f"  Hop1(it)/Hop2(she/he) Sent Gap: Train=({np.mean([x[0] for x in tr2_g]):.1f}, {np.mean([x[1] for x in tr2_g]):.1f}) | "
        f"Val-OOD=({np.mean([x[0] for x in vo2_g]):.1f}, {np.mean([x[1] for x in vo2_g]):.1f}) | "
        f"Val-OOD-Long=({np.mean([x[0] for x in vl2_g]):.1f}, {np.mean([x[1] for x in vl2_g]):.1f} sents + 20-tok clauses!)"
    )

    sm2 = torch.zeros(V, dtype=torch.bool)
    for s in tr2_s:
        for tok in s: sm2[tok] = True

    cam_v17_2 = LatchCorefSpanAttentionCAM(V, tr2_s, vocab, verbose=False, disable_coref=True)
    cam_naive_2 = LatchCorefSpanAttentionCAM(V, tr2_s, vocab, verbose=False, naive_prev_only=True)
    cam_v18_2 = LatchCorefSpanAttentionCAM(V, tr2_s, vocab, verbose=True, naive_prev_only=False)

    # 1. v17 POPCNT Span-Attention (NO Latch-CAM Coref)
    t0 = time.time()
    m17_2 = UnifiedV17TsetlinLM(V, cam_v17_2)
    m17_2.fit(_build_samples_fast(m17_2, tr2_s), epochs=5, seen_vocab=sm2, drop_tok_mask=cam_v17_2.key_allowed, answer_only_after={qmark_id})
    vs17, _, _, _, _ = eval_v17_2hop(m17_2, vs2_p, vs2_t, vs2_m, eos_id, th_s, th_e)
    vo17, _, _, _, _ = eval_v17_2hop(m17_2, vo2_p, vo2_t, vo2_m, eos_id, th_s, th_e)
    vl17, _, _, _, _ = eval_v17_2hop(m17_2, vl2_p, vl2_t, vl2_m, eos_id, th_s, th_e)
    print(f"  v17 POPCNT-Attn (NO Coref Latch-CAM)    | Val-Seen: {vs17:5.1f}% | Val-OOD: {vo17:5.1f}% | Val-OOD-Long: {vl17:5.1f}% | {time.time()-t0:.1f}s")

    # 2. v18-Ablation: Naive Prev-Sentence Pronoun Binding (NO Unsupervised Latches)
    t0 = time.time()
    m_nv2 = UnifiedV17TsetlinLM(V, cam_naive_2)
    m_nv2.fit(_build_samples_fast(m_nv2, tr2_s), epochs=5, seen_vocab=sm2, drop_tok_mask=cam_naive_2.key_allowed, answer_only_after={qmark_id})
    vsnv, _, _, _, _ = eval_v17_2hop(m_nv2, vs2_p, vs2_t, vs2_m, eos_id, th_s, th_e)
    vonv, _, _, _, _ = eval_v17_2hop(m_nv2, vo2_p, vo2_t, vo2_m, eos_id, th_s, th_e)
    vlnv, _, _, _, _ = eval_v17_2hop(m_nv2, vl2_p, vl2_t, vl2_m, eos_id, th_s, th_e)
    print(f"  v18-Ablation (Naive Prev-Sent, No Latch)| Val-Seen: {vsnv:5.1f}% | Val-OOD: {vonv:5.1f}% | Val-OOD-Long: {vlnv:5.1f}% | {time.time()-t0:.1f}s")

    # 3. Matched FP32 CleanGPT (~280k params, <thought>)
    t0 = time.time()
    tf2 = CleanGPTQA(V, d=96, n_layers=3, n_heads=4, d_ff=256, max_len=360)
    train_neural_qa(tf2, tr2_s, V, steps=550, lr=3e-3, is_deltanet=False, qmark_id=qmark_id, seen_vocab=sm2)
    tf_vs, _ = eval_neural_2hop(tf2, vs2_p, vs2_t, eos_id)
    tf_vo, _ = eval_neural_2hop(tf2, vo2_p, vo2_t, eos_id)
    tf_vl, _ = eval_neural_2hop(tf2, vl2_p, vl2_t, eos_id)
    print(f"  FP32 CleanGPT ({sum(p.numel() for p in tf2.parameters())//1000}k, 550 st, <thgt>)   | Val-Seen: {tf_vs:5.1f}% | Val-OOD: {tf_vo:5.1f}% | Val-OOD-Long: {tf_vl:5.1f}% | {time.time()-t0:.1f}s")

    # 4. v18 Direct (NO <thought> -> Depth Wall verification!)
    t0 = time.time()
    m18_2d = UnifiedV17TsetlinLM(V, cam_v18_2)
    m18_2d.fit(_build_samples_fast(m18_2d, tr2d_s), epochs=4, seen_vocab=sm2, drop_tok_mask=cam_v18_2.key_allowed, answer_only_after={qmark_id})
    d_vo, _, _, _, _ = eval_v17_2hop(m18_2d, vo2d_p, vo2d_t, vo2d_m, eos_id, th_s, th_e, max_new=3)
    print(f"  v18 Unified Direct (NO <thought>)       | Val-OOD Direct: {d_vo:5.1f}% (confirms Depth Wall!) | {time.time()-t0:.1f}s")

    # 5. v18 Unified FULL (v12 Unsupervised Latch-CAM Coref + v17 POPCNT + Role-CAM + <thought>!)
    t0 = time.time()
    m18_2 = UnifiedV17TsetlinLM(V, cam_v18_2)
    m18_2.fit(_build_samples_fast(m18_2, tr2_s), epochs=5, seen_vocab=sm2, drop_tok_mask=cam_v18_2.key_allowed, answer_only_after={qmark_id})
    vs_ans, vs_h1, vs_lp, _, _ = eval_v17_2hop(m18_2, vs2_p, vs2_t, vs2_m, eos_id, th_s, th_e)
    vo_ans, vo_h1, vo_lp, us2, vo_traces = eval_v17_2hop(m18_2, vo2_p, vo2_t, vo2_m, eos_id, th_s, th_e)
    vl_ans, vl_h1, vl_lp, _, vl_traces = eval_v17_2hop(m18_2, vl2_p, vl2_t, vl2_m, eos_id, th_s, th_e)
    nnz_w = int((m18_2.W != 0).sum().item())
    nnz_r = int((m18_2.W_role != 0).sum().item())
    coref_bytes = sum(len(tw) for tw in cam_v18_2.latch_trig_w) * 4 + len(cam_v18_2.anaphor_to_latch) * 2 + 64
    kb_v18 = (nnz_w * 2 + nnz_r * 2 + V * 12 + coref_bytes) / 1024.0
    print(
        f"  v18 Unified Unsup-Latch-CAM + <thought> | Val-Seen: {vs_ans:5.1f}% (H1={vs_h1:5.1f}%) | "
        f"Val-OOD: {vo_ans:5.1f}% (H1={vo_h1:5.1f}%, lp={vo_lp}) | "
        f"Val-OOD-Long: {vl_ans:5.1f}% (H1={vl_h1:5.1f}%, lp={vl_lp}) | {kb_v18:.1f} KB | {us2:5.0f} us/tok | {time.time()-t0:.1f}s"
    )

    print("\n--- Sample Autonomous v18 Zero-Float 2-Hop DOUBLE-ANAPHORA Traces (100% Unseen OOD, ZERO Surface Overlap!) ---")
    for idx_t, (pr, gen, mid, tgt) in enumerate(vo_traces[:3]):
        p_str = " ".join(vocab[w] for w in pr)
        g_str = " ".join(vocab[w] for w in gen if w != eos_id)
        print(f"  [Val-OOD #{idx_t+1}] Passage+Q: {p_str}")
        print(f"    -> Rollout: {g_str}   [True: {vocab[mid[0]]} {vocab[mid[1]]} -> {vocab[tgt]}]")

    print("\n--- Sample Autonomous v18 Extreme Multi-Sentence Extrapolation Traces (Val-OOD-Long) ---")
    for idx_t, (pr, gen, mid, tgt) in enumerate(vl_traces[:2]):
        p_str = " ".join(vocab[w] for w in pr)
        g_str = " ".join(vocab[w] for w in gen if w != eos_id)
        print(f"  [Val-OOD-Long #{idx_t+1}] Passage+Q: {p_str}")
        print(f"    -> Rollout: {g_str}   [True: {vocab[mid[0]]} {vocab[mid[1]]} -> {vocab[tgt]}]")


if __name__ == "__main__":
    run_v18_suite()
