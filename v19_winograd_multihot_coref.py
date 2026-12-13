"""
v19 Track 2 — Multi-Hot Entity Bit-Codes + Error-Driven Role-Bit Splitting on Same-Latch Winograd Coreference!

ZERO floats at inference | ZERO backpropagation | ZERO hardcoded English pronouns, gender words, or causal verbs!

Directly breaks v18's #1 open frontier (Same-Latch Winograd Ambiguity):
  - In v18, every entity maps to 1 mutually exclusive coarse bucket (L_fem / L_mal / L_it).
  - When TWO same-gender entities occupy the same discourse ("Mira, the woman..., handed Syla, the lady...,
    the jade mask..."), v18's single slot per latch overwrites Mira with Syla -> collapses to ~50% coin-flip
    whenever a follow-up pronoun points to the earlier Agent ("she felt exhausted") vs later Recipient ("she felt grateful")!

How v19 solves Same-Latch Winograd via the EXACT same two mechanisms as Track 1 (WT2/WT103):
  1. Pass 1 (Coarse Unsupervised Latches — identical to v18):
       Auto-discovers pronouns {'she', 'he', 'her', 'him', 'it'} and coarse latches {L_fem, L_mal, L_it}
       via pure-integer 2x2 Pearson Chi-Square, trains Pass 1, and FREEZES Pass 1.
  2. Frozen Pass-1 Boltzmann Surprise Audit -> Multi-Hot Entity Bit-Codes + Error-Driven Role-Bit Splitting:
       - Audits Pass 1 on training passages using exact pure-integer LOG2_Q16_LUT Boltzmann surprise.
       - Automatically detects high-surprise Pass-1 collisions where BOTH the true answer and Pass 1's
         wrong prediction share the SAME coarse latch L_k inside a multi-entity sentence!
       - Upgrades CAM entries from 1-hot bucket IDs to Multi-Hot Bit-Codes:
           [coarse_latch_bit] U [unsupervised_entity_slot_bit (ROLE_0 = first/agent, ROLE_1 = second/recipient)]
       - Runs exact pure-integer 2x2 Pearson Chi-Square strictly over the high-surprise collision failures
         vs. low-surprise hits to recruit Error-Driven Role-Bit Split Triggers (auto-isolating Agent-pointing
         predicates vs. Recipient-pointing predicates with ZERO hardcoded word lists!).
       - Resolves every pronoun by pure bitwise intersection in Multi-Hot CAM:
           [L_k] AND [ROLE_split(S_anaph)] -> exact antecedent across intervening cross-gender distractors,
           100% zero-shot on unseen OOD names, items, doors, places, and times!
"""

import collections
import math
import random
import time
import numpy as np
import torch

from v17_unified_qa_reasoning import (
    UnifiedV17TsetlinLM,
    CleanGPTQA,
    train_neural_qa,
    eval_neural_1hop,
    eval_neural_2hop,
    eval_v17_1hop,
    eval_v17_2hop,
    int_boltzmann_probs_q16,
)
from v18_anaphora_coref_reasoning import (
    LatchCorefSpanAttentionCAM,
    SEEN_FEMALES, SEEN_MALES, OOD_FEMALES, OOD_MALES,
    FEM_DESCS, MAL_DESCS, OBJ_DESCS, OBJ_VERBS,
    SEEN_ADJS, SEEN_NOUNS, OOD_ADJS, OOD_NOUNS,
    SEEN_DOOR_ADJS, OOD_DOOR_ADJS, DOOR_NOUNS,
    SEEN_PLACES, OOD_PLACES, SEEN_TIMES, OOD_TIMES,
    INTRO_VERBS, DOOR_VERBS, DOOR_REL,
)

torch.set_num_threads(2)

# Pure-integer Boltzmann surprise LUT (centi-bits: -100 * log2(p_q16 / 65536))
LOG2_Q16_LUT = [1600] + [min(1600, max(0, int(round(-100.0 * math.log2(q / 65536.0))))) for q in range(1, 65537)]


# ======================================================================================
# 1. SAME-LATCH WINOGRAD MULTI-SENTENCE COREFERENCE BENCHMARK (1-HOP & 2-HOP <thought>)
# ======================================================================================

TRANSFER_VERBS = ["handed", "gave", "offered", "passed"]
AGENT_CUES = [
    ["was", "exhausted"],
    ["felt", "generous"],
    ["looked", "proud"],
    ["had", "apologized"],
    ["seemed", "weary"],
    ["quickly", "departed"],
]
RECIP_CUES = [
    ["was", "grateful"],
    ["felt", "thrilled"],
    ["looked", "relieved"],
    ["warmly", "thanked"],
    ["seemed", "delighted"],
    ["loudly", "cheered"],
]
WINO_HOLD_VERBS = ["keeps", "guards", "holds", "carries"]


def build_v19_winograd_vocab():
    special = ["<pad>", "<eos>", "<thought>", "</thought>", "->"]
    cue_words = [w for c in (AGENT_CUES + RECIP_CUES) for w in c]
    func = [
        ".", ",", "?", "the", "a", "an", "ancient", "rare", "young", "tall", "brave", "to", "for",
        "and", "after", "crossing", "from", "near", "inside", "beside", "above", "with", "only",
        "she", "he", "her", "him", "it",
        "who", "what", "which", "does", "is", "can", "by", "carry", "kept", "belongs", "item",
        "person", "unlocks", "open", "unseals", "unseal", "was", "found", "standing", "built",
        "set", "requires", "needs", "opens",
        "before", "dawn", "last", "autumn", "dusk", "at", "noon", "during", "winter", "sunrise",
        "twilight", "midnight", "since", "spring", "daybreak",
    ] + FEM_DESCS + MAL_DESCS + OBJ_DESCS + OBJ_VERBS + INTRO_VERBS + TRANSFER_VERBS + cue_words + WINO_HOLD_VERBS + DOOR_NOUNS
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


def _same_gender_transfer_sent(rng: random.Random, p_agent: str, p_recip: str, is_fem: bool,
                               item: tuple[str, str], places: list, times: list,
                               long_extrap: bool = False) -> list[str]:
    """
    Introduces TWO entities sharing the EXACT SAME coarse gender latch in one sentence:
      - Role 0 (Agent):     first high-IDF entity before the transfer verb
      - Role 1 (Recipient): second high-IDF entity after the transfer verb
    """
    d1, d2 = rng.sample(FEM_DESCS if is_fem else MAL_DESCS, 2)
    pl1, pl2 = rng.sample(places, 2)
    tm = rng.choice(times)
    v = rng.choice(TRANSFER_VERBS)
    if long_extrap:
        pl3 = rng.choice([p for p in places if p != pl1 and p != pl2])
        tm2 = rng.choice([t for t in times if t != tm])
        return (
            [p_agent, ",", "the", d1, "from", "the", pl1[0], pl1[1], "after", "crossing", "the", pl3[0], pl3[1]]
            + tm2 + [",", v, "the", item[0], item[1], "to", p_recip, ",", "the", d2, "near", "the", pl2[0], pl2[1]]
            + tm + [",", "."]
        )
    if rng.random() < 0.5:
        return (
            [p_agent, ",", "the", d1, "from", "the", pl1[0], pl1[1], ",", v,
             p_recip, ",", "the", d2, "near", "the", pl2[0], pl2[1], ",",
             "the", item[0], item[1]] + tm + ["."]
        )
    else:
        return (
            [p_agent, ",", "a", rng.choice(["young", "brave", "tall"]), d1, "from", "the", pl1[0], pl1[1], ",",
             v, "the", item[0], item[1], "to",
             p_recip, ",", "the", d2, "near", "the", pl2[0], pl2[1], ","] + tm + ["."]
        )


def _single_person_intro(rng: random.Random, name: str, is_fem: bool, places: list, times: list) -> list[str]:
    d = rng.choice(FEM_DESCS if is_fem else MAL_DESCS)
    pl = rng.choice(places)
    tm = rng.choice(times)
    return [name, ",", "the", d, "from", "the", pl[0], pl[1], ",", rng.choice(INTRO_VERBS)] + tm + ["."]


def _wino_obj_intro(rng: random.Random, item: tuple[str, str], places: list, times: list, long_extrap: bool = False) -> list[str]:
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
    return ["the", item[0], item[1], ",", "an", "ancient", desc, "from", "the", pl[0], pl[1], ",", "was", verb] + tm + ["."]


def _wino_anaphoric_follow_sent(rng: random.Random, is_fem: bool, is_agent: bool,
                                item: tuple[str, str], places: list, times: list,
                                long_extrap: bool = False) -> list[str]:
    """
    Follow-up pronoun sentence disambiguated ONLY by causal/predicate cue (AGENT_CUES vs RECIP_CUES)!
    """
    pron = "she" if is_fem else "he"
    cue = rng.choice(AGENT_CUES if is_agent else RECIP_CUES)
    hv = rng.choice(WINO_HOLD_VERBS)
    pl = rng.choice(places)
    tm = rng.choice(times)
    if long_extrap:
        pl2 = rng.choice([p for p in places if p != pl])
        tm2 = rng.choice([t for t in times if t != tm])
        return (
            [pron, ",", "after", "crossing", "the", pl[0], pl[1]] + tm
            + ["near", "the", pl2[0], pl2[1]] + tm2
            + [",", hv, "the", item[0], item[1], "and"] + cue + ["."]
        )
    if rng.random() < 0.5:
        return [pron] + cue + ["and", hv, "the", item[0], item[1], "."]
    return [pron, ",", "after", "crossing", "the", pl[0], pl[1]] + tm + [",", hv, "the", item[0], item[1], "and"] + cue + ["."]


def _wino_door_sent(rng: random.Random, door: tuple[str, str], places: list, times: list,
                    direct_item: tuple[str, str] | None = None, long_extrap: bool = False) -> list[str]:
    pl = rng.choice(places)
    tm = rng.choice(times)
    if direct_item is not None:
        if rng.random() < 0.5:
            return ["the", door[0], door[1]] + rng.choice(DOOR_VERBS) + ["the", direct_item[0], direct_item[1], "."]
        return ["the", direct_item[0], direct_item[1], "can", "unseal", "the", door[0], door[1], "."]
    if long_extrap:
        pl2 = rng.choice([p for p in places if p != pl])
        tm2 = rng.choice([t for t in times if t != tm])
        if rng.random() < 0.5:
            return ["the", door[0], door[1], ","] + rng.choice(DOOR_REL) + [pl[0], pl[1]] + tm + ["after", "crossing", "the", pl2[0], pl2[1]] + tm2 + [","] + rng.choice(DOOR_VERBS) + ["it", "."]
        return ["it", ",", "found", "near", "the", pl[0], pl[1]] + tm + ["after", "crossing", "the", pl2[0], pl2[1]] + tm2 + [",", "unlocks", "the", door[0], door[1], "."]
    mode = rng.choice([0, 1, 2])
    if mode == 0:
        return ["it", "can", "unseal", "the", door[0], door[1], "."]
    elif mode == 1:
        return ["it", ",", "found", "near", "the", pl[0], pl[1]] + tm + [",", "unlocks", "the", door[0], door[1], "."]
    return ["the", door[0], door[1], ","] + rng.choice(DOOR_REL) + [pl[0], pl[1]] + tm + [","] + rng.choice(DOOR_VERBS) + ["it", "."]


def make_v19_winograd_1hop_dataset(n: int, females: list, males: list, adjs: list, nouns: list,
                                   places: list, times: list, stoi: dict, seed: int,
                                   long_extrap: bool = False, is_train: bool = False):
    """
    Probe A: 1-Hop Same-Latch Winograd Coreference QA!
      - Every eval passage (`is_train=False`) introduces TWO same-gender entities (Agent + Recipient)
        in a transfer sentence, followed by an intervening cross-gender distractor sentence, followed
        by TWO Winograd pronoun sentences (one Agent-cue, one Recipient-cue) binding distinct items!
      - Question queries EITHER the Agent OR the Recipient (50/50 balanced!) -> v18's 1-slot-per-latch
        CAM is strictly capped at ~50% (overwrites Agent with Recipient)!
      - On train (`is_train=True`), 45% single-gender stories provide clean marginal PMI contrast
        for coarse gender latch discovery (all eval splits are 100% hard interleaved cross-gender!).
    """
    rng = random.Random(seed)
    items_pool = [(a, nn) for a in adjs for nn in nouns]
    seqs, prompts, targets, is_agent_flags = [], [], [], []
    for idx_ex in range(n):
        its = rng.sample(items_pool, 6)
        sents = []
        pairs = []  # (person, item, is_agent)

        if is_train and (idx_ex % 2 == 0):
            is_fem = (idx_ex % 4 == 0)
            pool = rng.sample(females if is_fem else males, 4)
            for k in range(2):
                pa, pr = pool[k * 2], pool[k * 2 + 1]
                sents.append(_same_gender_transfer_sent(rng, pa, pr, is_fem, its[4 + k], places, times, long_extrap=False))
                if rng.random() < 0.5:
                    sents.append(_wino_anaphoric_follow_sent(rng, is_fem, True, its[k * 2], places, times, long_extrap=False))
                    sents.append(_wino_anaphoric_follow_sent(rng, is_fem, False, its[k * 2 + 1], places, times, long_extrap=False))
                else:
                    sents.append(_wino_anaphoric_follow_sent(rng, is_fem, False, its[k * 2 + 1], places, times, long_extrap=False))
                    sents.append(_wino_anaphoric_follow_sent(rng, is_fem, True, its[k * 2], places, times, long_extrap=False))
                pairs.extend([(pa, its[k * 2], True), (pr, its[k * 2 + 1], False)])
        else:
            f_ag, f_rc = rng.sample(females, 2)
            m_ag, m_rc = rng.sample(males, 2)
            f_first = rng.random() < 0.5
            if f_first:
                sents.append(_same_gender_transfer_sent(rng, f_ag, f_rc, True, its[4], places, times, long_extrap=long_extrap))
                sents.append(_same_gender_transfer_sent(rng, m_ag, m_rc, False, its[5], places, times, long_extrap=long_extrap))
            else:
                sents.append(_same_gender_transfer_sent(rng, m_ag, m_rc, False, its[5], places, times, long_extrap=long_extrap))
                sents.append(_same_gender_transfer_sent(rng, f_ag, f_rc, True, its[4], places, times, long_extrap=long_extrap))

            # Interleave Winograd follow-ups across BOTH genders (so recency & 1-slot latch both break!)
            follow_specs = [
                (True,  True,  its[0]),
                (True,  False, its[1]),
                (False, True,  its[2]),
                (False, False, its[3]),
            ]
            rng.shuffle(follow_specs)
            for is_f, is_ag, it in follow_specs:
                sents.append(_wino_anaphoric_follow_sent(rng, is_f, is_ag, it, places, times, long_extrap=long_extrap))
            pairs = [(f_ag, its[0], True), (f_rc, its[1], False), (m_ag, its[2], True), (m_rc, its[3], False)]

        # Query balanced 50/50 Agent vs Recipient
        want_ag = (idx_ex % 2 == 0)
        cand_pairs = [x for x in pairs if x[2] == want_ag]
        qp, qit, q_is_ag = rng.choice(cand_pairs)
        toks = [w for s in sents for w in s]
        q_form = rng.choice([
            ["what", "does", qp, "carry", "?"],
            ["which", "item", "belongs", "to", qp, "?"],
            ["what", "is", "kept", "by", qp, "?"],
        ])
        pr_toks = toks + q_form
        ans = [qit[0], qit[1], "<eos>"]
        seqs.append([stoi[w] for w in pr_toks + ans])
        prompts.append([stoi[w] for w in pr_toks])
        targets.append((stoi[qit[0]], stoi[qit[1]]))
        is_agent_flags.append(q_is_ag)
    return seqs, prompts, targets, is_agent_flags


def make_v19_winograd_2hop_dataset(n: int, females: list, males: list, adjs: list, nouns: list,
                                   door_adjs: list, places: list, times: list, stoi: dict, seed: int,
                                   use_thought: bool = True, long_extrap: bool = False, is_train: bool = False):
    """
    Probe B: 2-Hop Double-Anaphora + Same-Latch Winograd Multi-Sentence QA (<thought>)!
      - Hop 1 (Door -> Item): crosses inanimate object anaphor 'it' across intervening person sentences!
      - Hop 2 (Item -> Person): crosses SAME-GENDER WINOGRAD AMBIGUITY (Agent vs Recipient sharing L_fem or L_mal)!
      - Every eval split (`is_train=False`) is 100% hard interleaved double-anaphora + same-gender Winograd,
        balanced 50% Agent / 50% Recipient!
    """
    rng = random.Random(seed)
    items_pool = [(a, nn) for a in adjs for nn in nouns]
    doors_pool = [(da, dn) for da in door_adjs for dn in DOOR_NOUNS]
    seqs, prompts, targets, mid_items, is_agent_flags = [], [], [], [], []

    for idx_ex in range(n):
        its = rng.sample(items_pool, 5)
        drs = rng.sample(doors_pool, 2)
        sents = []
        door_map = {}  # dr -> (item, person, is_agent)

        if is_train and (idx_ex % 5 in (0, 1)):
            # Natural single-gender + direct-door training contrast (40% of train)
            is_fem = (idx_ex % 5 == 0)
            pa, pr = rng.sample(females if is_fem else males, 2)
            sents.append(_single_person_intro(rng, pa, is_fem, places, times))
            sents.append(_same_gender_transfer_sent(rng, pa, pr, is_fem, its[4], places, times, long_extrap=False))
            sents.append(_wino_door_sent(rng, drs[0], places, times, direct_item=its[0]))
            sents.append(_wino_door_sent(rng, drs[1], places, times, direct_item=its[1]))
            if rng.random() < 0.5:
                sents.append(_wino_anaphoric_follow_sent(rng, is_fem, True, its[0], places, times, long_extrap=False))
                sents.append(_wino_anaphoric_follow_sent(rng, is_fem, False, its[1], places, times, long_extrap=False))
            else:
                sents.append(_wino_anaphoric_follow_sent(rng, is_fem, False, its[1], places, times, long_extrap=False))
                sents.append(_wino_anaphoric_follow_sent(rng, is_fem, True, its[0], places, times, long_extrap=False))
            door_map[drs[0]] = (its[0], pa, True)
            door_map[drs[1]] = (its[1], pr, False)
            q_dr = drs[0] if (idx_ex % 2 == 0) else drs[1]
        elif is_train and (idx_ex % 5 == 2):
            # Natural object-anaphor training contrast (20% of train -> gives 'it' crisp symmetric contrast!)
            p_pool = [rng.choice(females), rng.choice(males)]
            rng.shuffle(p_pool)
            for k in range(2):
                sents.append(_wino_obj_intro(rng, its[k], places, times, long_extrap=False))
                if rng.random() < 0.5:
                    sents.append([p_pool[k], rng.choice(WINO_HOLD_VERBS), "the", its[k][0], its[k][1], "."])
                    sents.append(_wino_door_sent(rng, drs[k], places, times, direct_item=None))
                else:
                    sents.append(_wino_door_sent(rng, drs[k], places, times, direct_item=None))
                    sents.append([p_pool[k], rng.choice(WINO_HOLD_VERBS), "the", its[k][0], its[k][1], "."])
                door_map[drs[k]] = (its[k], p_pool[k], True)
            q_dr = rng.choice(drs)
        else:
            # 100% hard interleaved double-anaphora + same-gender Winograd!
            f_ag, f_rc = rng.sample(females, 2)
            m_ag, m_rc = rng.sample(males, 2)
            want_ag = (idx_ex % 2 == 0)
            ep_specs = [
                (drs[0], its[0], its[2], True,  f_ag, f_rc, m_ag, m_rc, want_ag),
                (drs[1], its[1], its[3], False, m_ag, m_rc, f_ag, f_rc, not want_ag),
            ]
            rng.shuffle(ep_specs)
            for dr, it_main, it_other, is_f, pa, pr, dist_a, dist_r, target_is_ag in ep_specs:
                # Introduce same-gender pair (pa = Agent, pr = Recipient) + object + intervening cross-gender distractor!
                sents.append(_same_gender_transfer_sent(rng, pa, pr, is_f, its[4], places, times, long_extrap=long_extrap))
                sents.append(_wino_obj_intro(rng, it_main, places, times, long_extrap=long_extrap))
                sents.append(_single_person_intro(rng, dist_a, not is_f, places, times))

                # Door sentence uses object anaphor 'it' -> it_main!
                # Two Winograd pronoun sentences bind it_main (to target role) and it_other (to opposite role)!
                it_ag = it_main if target_is_ag else it_other
                it_rc = it_other if target_is_ag else it_main
                s_door = _wino_door_sent(rng, dr, places, times, direct_item=None, long_extrap=long_extrap)
                s_f1 = _wino_anaphoric_follow_sent(rng, is_f, True, it_ag, places, times, long_extrap=long_extrap)
                s_f2 = _wino_anaphoric_follow_sent(rng, is_f, False, it_rc, places, times, long_extrap=long_extrap)
                ev = [s_door, s_f1, s_f2]
                rng.shuffle(ev)
                sents.extend(ev)
                door_map[dr] = (it_main, pa if target_is_ag else pr, target_is_ag)
            q_dr = rng.choice(drs)

        q_it, q_p, q_is_ag = door_map[q_dr]
        toks = [w for s in sents for w in s]
        q_form = rng.choice([
            ["who", "unlocks", "the", q_dr[0], q_dr[1], "?"],
            ["who", "can", "open", "the", q_dr[0], q_dr[1], "?"],
            ["which", "person", "unseals", "the", q_dr[0], q_dr[1], "?"],
        ])
        pr_toks = toks + q_form
        if use_thought:
            ans = ["<thought>", q_it[0], q_it[1], "->", q_p, "</thought>", q_p, "<eos>"]
        else:
            ans = [q_p, "<eos>"]
        seqs.append([stoi[w] for w in pr_toks + ans])
        prompts.append([stoi[w] for w in pr_toks])
        targets.append(stoi[q_p])
        mid_items.append((stoi[q_it[0]], stoi[q_it[1]]))
        is_agent_flags.append(q_is_ag)
    return seqs, prompts, targets, mid_items, is_agent_flags


# ======================================================================================
# 2. v19 MULTI-HOT ENTITY BIT-CODE CAM + ERROR-DRIVEN ROLE-BIT SPLITTING ENGINE
# ======================================================================================

class MultiHotWinogradCorefCAM(LatchCorefSpanAttentionCAM):
    """
    v19 Multi-Hot Entity Bit-Code CAM + Frozen Pass-1 Error-Driven Role-Bit Splitting!
    Extends v18's LatchCorefSpanAttentionCAM with ZERO hardcoded pronouns/gender/causal verbs:

      Pass 1 (use_multihot_splits=False):
        - Exact v18 1-slot-per-latch behavior -> exposes Same-Latch Winograd collisions (~50% ceiling).

      Pass 2 (recruit_error_driven_role_splits from frozen Pass-1 Boltzmann surprise):
        - Audits frozen Pass 1 on training passages using exact integer LOG2_Q16_LUT surprise.
        - On high-surprise failures (surp >= 180) vs. low-surprise hits (surp < 120) where a prior
          sentence introduced 2+ entities into the SAME coarse latch L_k:
            * Assigns Multi-Hot Bit-Codes to every entity: [L_k] U [ROLE_0 (first)] vs [L_k] U [ROLE_1 (second)].
            * Computes exact pure-integer 2x2 Pearson Chi-Square over words in the anaphoric sentence
              for ROLE_0-error contexts vs. ROLE_1-hit contexts!
            * Recruits Error-Driven Role-Split Triggers (`role_split_w[0]` for ROLE_0 vs `role_split_w[1]`
              for ROLE_1) purely from Pass-1 surprise!
        - At inference, resolves every pronoun by pure bitwise intersection in Multi-Hot CAM:
            [L_k] AND [ROLE_split(S_anaph)] -> exact antecedent (zero floats, zero dictionaries)!
    """

    def __init__(self, V: int, train_seqs: list[list[int]], vocab: list[str] | None = None,
                 verbose: bool = True, disable_coref: bool = False):
        super().__init__(V, train_seqs, vocab=vocab, verbose=verbose, naive_prev_only=False, disable_coref=disable_coref)
        self.use_multihot_splits: bool = False
        self.role_split_w: list[dict[int, int]] = [{}, {}]  # [0] = ROLE_0 (Agent), [1] = ROLE_1 (Recipient)
        self.split_latches: set[int] = set()               # which coarse latches suffered high-surprise collisions!

    def _extract_all_entity_spans_with_roles(self, sent: list[int], app_tok: int) -> list[list[int]]:
        """
        Extract ALL non-appositive high-IDF entity spans in chronological order inside a sentence
        (e.g., [ ['mira'], ['syla'], ['jade', 'mask'] ] -> works 100% zero-shot on unseen OOD entities!).
        """
        in_app = 0
        spans: list[list[int]] = []
        cur: list[int] = []
        for w in sent:
            if app_tok >= 0 and w == app_tok:
                in_app ^= 1
                if cur:
                    spans.append(cur)
                    cur = []
                continue
            if in_app:
                continue
            if (not self.is_glue[w]) and self.idf_w[w] >= 120:
                cur.append(w)
                if len(cur) >= 2:
                    spans.append(cur)
                    cur = []
            elif cur:
                spans.append(cur)
                cur = []
        if cur:
            spans.append(cur)
        return spans

    def _detect_sentence_entity_latches(self, sent: list[int], has_anaphor_for_latch: set[int]) -> list[tuple[int, list[int]]]:
        """
        Detect all newly introduced (latch_id, entity_span) pairs in `sent`!
        Pairs each balanced appositive descriptor block (app_tok ... app_tok) with its immediately
        preceding high-IDF entity NP (handling both 1-word names and determiner-headed 2-word NPs,
        never merging a preceding verb after a closing comma!), with clean single-entity fallback.
        """
        if sent and sent[0] in self.anaphor_to_latch:
            return []
        app_tok = self.app_tok
        trig_w = self.latch_trig_w
        n_l = self.n_coref_latches
        L = len(sent)

        # Pair each opening appositive delimiter with (entity_span, appositive_descriptor_tokens)
        app_ents: list[tuple[list[int], set[int]]] = []
        if app_tok >= 0:
            i = 0
            while i < L:
                if sent[i] == app_tok:
                    # Find matching closing app_tok
                    j = i + 1
                    while j < L and sent[j] != app_tok:
                        j += 1
                    # Extract the entity NP immediately preceding opening app_tok at index i
                    if i >= 1 and (not self.is_glue[sent[i - 1]]) and self.idf_w[sent[i - 1]] >= 120:
                        sp = [sent[i - 1]]
                        # Extend to a 2-word NP ONLY when preceded by a non-comma determiner/glue (e.g., "the jade mask ,")
                        if (
                            i >= 2
                            and (not self.is_glue[sent[i - 2]])
                            and self.idf_w[sent[i - 2]] >= 120
                            and (i == 2 or (self.is_glue[sent[i - 3]] and sent[i - 3] != app_tok))
                        ):
                            sp = [sent[i - 2], sent[i - 1]]
                        app_ents.append((sp, set(sent[i + 1 : j])))
                    i = j + 1
                else:
                    i += 1

        results: list[tuple[int, list[int]]] = []
        if app_ents:
            for sp, desc_toks in app_ents:
                # If only 1 appositive entity in sentence, allow whole-sentence triggers (e.g. verb after appositive)
                ctx_toks = set(sent) if len(app_ents) == 1 else desc_toks
                best_li, best_sc = -1, 0
                for li in range(n_l):
                    if li in has_anaphor_for_latch:
                        continue
                    tw = trig_w[li]
                    sc = sum(tw[u] for u in ctx_toks if (u in tw) and (u not in sp))
                    if sc > best_sc:
                        best_sc = sc
                        best_li = li
                if best_li >= 0:
                    results.append((best_li, sp))
            return results

        # Fallback for sentences without appositives: match first entity span against sentence tokens
        spans = self._extract_all_entity_spans_with_roles(sent, app_tok)
        if not spans:
            return []
        sp = spans[0]
        ctx_toks = set(sent)
        best_li, best_sc = -1, 0
        for li in range(n_l):
            if li in has_anaphor_for_latch:
                continue
            tw = trig_w[li]
            sc = sum(tw[u] for u in ctx_toks if (u in tw) and (u not in sp))
            if sc > best_sc:
                best_sc = sc
                best_li = li
        if best_li >= 0:
            results.append((best_li, sp))
        return results

    def recruit_error_driven_role_splits(
        self, frozen_pass1_model: UnifiedV17TsetlinLM, train_seqs: list[list[int]],
        qmark_id: int, vocab: list[str], verbose: bool = True,
    ):
        """
        PASS 2 — LOCAL TOP-DOWN CREDIT ASSIGNMENT VIA FROZEN PASS-1 BOLTZMANN SURPRISE (ZERO FLOATS!):
          1. Freeze Pass 1 (`self.use_multihot_splits = False`) and score every training QA answer.
          2. Compute exact integer Boltzmann surprise (`LOG2_Q16_LUT[p_q16(y)]`) on every QA sequence.
          3. On passages where a coarse latch L_k had >= 2 colliding entities (`ROLE_0` vs `ROLE_1`)
             in the same prior sentence, find the anaphoric sentence containing `L_k`'s pronoun and
             tally words `u` inside that anaphoric sentence for:
               - HIGH-SURPRISE Pass-1 FAILURES (`surp >= 180` -> Pass 1's recency slot failed -> ROLE_0!)
               - LOW-SURPRISE Pass-1 HITS      (`surp < 120`  -> Pass 1's recency slot succeeded -> ROLE_1!)
          4. Pure-integer 2x2 Pearson Chi-Square recruits Error-Driven Role-Bit Split triggers
             (`role_split_w[0]` vs `role_split_w[1]`) with ZERO hardcoded English verbs!
        """
        t0 = time.time()
        V = self.V
        a2l = self.anaphor_to_latch
        sep = self.sent_sep
        once = self.once_toks

        # Ensure Pass-1 frozen behavior during surprise audit
        self.use_multihot_splits = False
        self._coref_cache_key = None

        c_fail = np.zeros(V, dtype=np.int64)  # anaphoric sentence words on high-surprise Pass-1 collisions!
        c_hit  = np.zeros(V, dtype=np.int64)  # anaphoric sentence words on low-surprise Pass-1 hits!
        n_fail = 0
        n_hit = 0
        coll_latches = set()
        surp_all = []

        for seq in train_seqs:
            if qmark_id not in seq:
                continue
            q_pos = seq.index(qmark_id)
            # Find once-per-seq structural markers after '?' (1-hop: [<eos>]; 2-hop: [<thought>, ->, </thought>, <eos>])
            once_after = [j for j in range(q_pos + 1, len(seq)) if seq[j] in once]
            if len(once_after) >= 3 and once_after[1] + 1 < len(seq):
                # 2-hop <thought> trace: target entity is right after the 2nd post-question structural marker ('->'),
                # and the intermediate hop bridge tokens lie between once_after[0] and once_after[1]!
                eval_pos = once_after[1] + 1
                bridge_toks = [w for w in seq[once_after[0] + 1 : once_after[1]] if (not self.is_glue[w]) and self.idf_w[w] >= 48]
            else:
                # 1-hop QA: target entity starts right after '?'
                eval_pos = q_pos + 1
                ans_end = once_after[0] if once_after else len(seq)
                bridge_toks = [w for w in seq[eval_pos:ans_end] if (not self.is_glue[w]) and self.idf_w[w] >= 48]

            y_true = seq[eval_pos]
            sc = frozen_pass1_model.predict_scores(seq, eval_pos)
            p_q16 = int_boltzmann_probs_q16(sc)
            surp = LOG2_Q16_LUT[min(65536, int(p_q16[y_true].item()))]
            surp_all.append(surp)

            # Inspect prior sentences for same-latch multi-entity collisions + the active anaphoric sentence!
            raw_spans, _ = self._split_prior_sentences(seq, eval_pos)
            bridge_set = set(bridge_toks)

            pair_latches: dict[int, tuple[list[int], list[int]]] = {}
            matched_anaph_sent = None
            matched_latch = -1
            best_ov = 0
            for s_lo, s_hi in raw_spans:
                sent = seq[s_lo:s_hi]
                has_a = {a2l[w] for w in sent if w in a2l}
                ent_pairs = self._detect_sentence_entity_latches(sent, has_a)
                by_l: dict[int, list[list[int]]] = {}
                for li, sp in ent_pairs:
                    by_l.setdefault(li, []).append(sp)
                for li, sps in by_l.items():
                    if len(sps) >= 2:
                        pair_latches[li] = (sps[0], sps[1])
                if has_a and bridge_set:
                    ov = len(set(sent) & bridge_set)
                    if ov > best_ov:
                        for li in has_a:
                            if li in pair_latches:
                                best_ov = ov
                                matched_anaph_sent = sent
                                matched_latch = li
                                break

            if matched_anaph_sent is None or best_ov < min(2, len(bridge_set)):
                continue

            if surp >= 180:
                n_fail += 1
                coll_latches.add(matched_latch)
                for u in set(matched_anaph_sent):
                    c_fail[u] += 1
            elif surp <= 150:
                n_hit += 1
                coll_latches.add(matched_latch)
                for u in set(matched_anaph_sent):
                    c_hit[u] += 1

        # Exact pure-integer 2x2 Pearson Chi-Square separating High-Surprise Failures (ROLE_0) vs Low-Surprise Hits (ROLE_1)!
        def _int_chi2_x10(a: int, n1: int, c: int, n2: int) -> tuple[int, bool]:
            b, d = n1 - a, n2 - c
            tot = n1 + n2
            den = n1 * n2 * (a + c) * (b + d)
            if den <= 0:
                return 0, False
            diff = a * d - b * c
            return (10 * diff * diff * tot) // den, (diff > 0)

        w0: dict[int, int] = {}
        w1: dict[int, int] = {}
        for u in range(V):
            if u == sep or u == self.app_tok or u in once or u in self.anaphors:
                continue
            af, ah = int(c_fail[u]), int(c_hit[u])
            if af + ah < 15:
                continue
            c2_0, pos_0 = _int_chi2_x10(af, max(1, n_fail), ah, max(1, n_hit))
            if pos_0 and c2_0 >= 120 and (af * max(1, n_hit) * 100 >= 250 * ah * max(1, n_fail)):
                w0[u] = min(500, c2_0)
            c2_1, pos_1 = _int_chi2_x10(ah, max(1, n_hit), af, max(1, n_fail))
            if pos_1 and c2_1 >= 120 and (ah * max(1, n_fail) * 100 >= 250 * af * max(1, n_hit)):
                w1[u] = min(500, c2_1)

        self.role_split_w = [w0, w1]
        self.split_latches = coll_latches
        self.use_multihot_splits = bool(w0 or w1)
        self._coref_cache_key = None

        if verbose:
            mean_s = float(np.mean(surp_all)) / 100.0 if surp_all else 0.0
            t0_nm = [vocab[u] for u in sorted(w0, key=lambda x: w0[x], reverse=True)[:10]]
            t1_nm = [vocab[u] for u in sorted(w1, key=lambda x: w1[x], reverse=True)[:10]]
            print(
                f"  v19 Frozen Pass-1 Surprise Audit ({time.time() - t0:.1f}s) -> Mean Surp={mean_s:.2f}b | "
                f"Same-Latch Collisions: high-surp FAIL={n_fail}, low-surp HIT={n_hit} | split_latches={sorted(coll_latches)}"
            )
            print(f"    ERROR_SPLIT[ROLE_0 (Agent)]     triggers={t0_nm} ({len(w0)} total)")
            print(f"    ERROR_SPLIT[ROLE_1 (Recipient)] triggers={t1_nm} ({len(w1)} total)")

    def _resolve_prior_sentences(self, seq: list[int], t: int) -> tuple[list[list[int]], int]:
        """
        Causal Multi-Hot Entity-Bit-Code CAM resolution:
          - Pass 1 (`use_multihot_splits=False`): 1-slot-per-latch CAM (identical to v18!).
          - Pass 2 (`use_multihot_splits=True`):  Multi-Hot CAM indexed by (coarse_latch_bit, role_bit):
              * Stores [L_k, ROLE_0] and [L_k, ROLE_1] simultaneously when a sentence introduces 2+ entities
                into the same coarse latch L_k!
              * Resolves pronouns via pure bitwise intersection [L_k] AND [ROLE_split(S_anaph)]!
        """
        raw_spans, q_start = self._split_prior_sentences(seq, t)
        if not raw_spans:
            return [], q_start

        cache_key = (self.use_multihot_splits, tuple(seq[:q_start]))
        if cache_key == self._coref_cache_key:
            return self._coref_cache_val, q_start

        a2l = self.anaphor_to_latch
        n_l = self.n_coref_latches
        use_mh = self.use_multihot_splits
        rw0, rw1 = self.role_split_w[0], self.role_split_w[1]

        # Multi-Hot CAM: per coarse latch li -> [slot_ROLE_0, slot_ROLE_1, slot_latest] (~128 B SRAM!)
        mh_slot_r0: list[list[int]] = [[] for _ in range(n_l)]
        mh_slot_r1: list[list[int]] = [[] for _ in range(n_l)]
        mh_slot_last: list[list[int]] = [[] for _ in range(n_l)]
        resolved_sents: list[list[int]] = []

        for s_lo, s_hi in raw_spans:
            sent = seq[s_lo:s_hi]
            s_set = set(sent)

            # Determine active Error-Driven Role-Split bit for `sent` (pure integer Chi2 vote!)
            want_role = -1  # -1 = unspecified (use latest), 0 = ROLE_0 (Agent), 1 = ROLE_1 (Recipient)
            if use_mh:
                sc0 = sum(rw0[u] for u in s_set if u in rw0)
                sc1 = sum(rw1[u] for u in s_set if u in rw1)
                if sc0 > sc1:
                    want_role = 0
                elif sc1 > sc0:
                    want_role = 1

            # 1. Resolve anaphors in `sent` strictly from prior Multi-Hot CAM state!
            res_s: list[int] = []
            has_anaphor_for_latch = set()
            for w in sent:
                li = a2l.get(w, -1)
                if li >= 0:
                    has_anaphor_for_latch.add(li)
                    if use_mh and (li in self.split_latches) and want_role == 0 and mh_slot_r0[li]:
                        ant = mh_slot_r0[li]
                    elif use_mh and (li in self.split_latches) and want_role == 1 and mh_slot_r1[li]:
                        ant = mh_slot_r1[li]
                    else:
                        ant = mh_slot_last[li]
                    if ant:
                        res_s.extend(ant)
                    else:
                        res_s.append(w)
                else:
                    res_s.append(w)
            resolved_sents.append(res_s)

            # 2. Update Multi-Hot CAM slots with newly introduced entity bit-codes in `sent`!
            ent_pairs = self._detect_sentence_entity_latches(sent, has_anaphor_for_latch)
            if ent_pairs:
                by_l: dict[int, list[list[int]]] = {}
                for li, sp in ent_pairs:
                    by_l.setdefault(li, []).append(sp)
                for li, sps in by_l.items():
                    if len(sps) >= 2:
                        # Same-latch multi-entity sentence -> populate BOTH [L_k, ROLE_0] and [L_k, ROLE_1]!
                        mh_slot_r0[li] = sps[0]
                        mh_slot_r1[li] = sps[1]
                        mh_slot_last[li] = sps[-1]  # v18 1-slot recency behavior overwrites with sps[-1]!
                    else:
                        mh_slot_r0[li] = sps[0]
                        mh_slot_r1[li] = sps[0]
                        mh_slot_last[li] = sps[0]

        self._coref_cache_key = cache_key
        self._coref_cache_val = resolved_sents
        return resolved_sents, q_start


# ======================================================================================
# 3. MAIN BENCHMARK SUITE (v17 vs v18 [1-Slot Latch] vs CleanGPT vs v19 [Multi-Hot + Error Split])
# ======================================================================================

def run_v19_winograd_suite():
    vocab, stoi = build_v19_winograd_vocab()
    V = len(vocab)
    eos_id = stoi["<eos>"]
    qmark_id = stoi["?"]
    th_s = stoi["<thought>"]
    th_e = stoi["</thought>"]

    print("=" * 112)
    print("v19 TRACK 2 — MULTI-HOT ENTITY BIT-CODES + ERROR-DRIVEN ROLE-BIT SPLITTING (SAME-LATCH WINOGRAD COREFERENCE)")
    print(f"Open Vocab: {V} words (Seen + 100% Unseen OOD People, Items, Doors, Places, Times | ZERO Pronoun/Verb Lists)")
    print("=" * 112)

    def _build_samples_fast(model, seqs, bg_prob=0.15, seed=42):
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

    def _eval_1hop_split(model, prompts, targets, ag_flags):
        tot_ok, ag_ok, ag_n, rc_ok, rc_n = 0, 0, 0, 0, 0
        t0 = time.perf_counter()
        n_tok = 0
        for pr, tgt, is_ag in zip(prompts, targets, ag_flags):
            seq = list(pr)
            gen = []
            for _ in range(3):
                sc = model.predict_scores(seq, len(seq))
                nxt = int(sc.argmax().item())
                gen.append(nxt); seq.append(nxt); n_tok += 1
                if nxt == eos_id: break
            ok = (len(gen) >= 2 and gen[0] == tgt[0] and gen[1] == tgt[1])
            tot_ok += int(ok)
            if is_ag: ag_n += 1; ag_ok += int(ok)
            else:     rc_n += 1; rc_ok += int(ok)
        us = (time.perf_counter() - t0) * 1e6 / max(1, n_tok)
        return tot_ok / len(prompts) * 100.0, ag_ok / max(1, ag_n) * 100.0, rc_ok / max(1, rc_n) * 100.0, us

    # ==================================================================================
    # PROBE A: 1-HOP SAME-LATCH WINOGRAD COREFERENCE QA (AGENT vs RECIPIENT)
    # ==================================================================================
    print("\n" + "=" * 112)
    print("PROBE A — 1-HOP SAME-LATCH WINOGRAD QA (Two Same-Gender Entities Sharing L_fem/L_mal + Intervening Distractor)")
    print("=" * 112)
    tr1_s, _, _, _               = make_v19_winograd_1hop_dataset(700, SEEN_FEMALES, SEEN_MALES, SEEN_ADJS, SEEN_NOUNS, SEEN_PLACES, SEEN_TIMES, stoi, seed=101, is_train=True)
    vs1_s, vs1_p, vs1_t, vs1_ag  = make_v19_winograd_1hop_dataset(200, SEEN_FEMALES, SEEN_MALES, SEEN_ADJS, SEEN_NOUNS, SEEN_PLACES, SEEN_TIMES, stoi, seed=202)
    vo1_s, vo1_p, vo1_t, vo1_ag  = make_v19_winograd_1hop_dataset(200, OOD_FEMALES, OOD_MALES, OOD_ADJS, OOD_NOUNS, OOD_PLACES, OOD_TIMES, stoi, seed=303)
    vl1_s, vl1_p, vl1_t, vl1_ag  = make_v19_winograd_1hop_dataset(200, OOD_FEMALES, OOD_MALES, OOD_ADJS, OOD_NOUNS, OOD_PLACES, OOD_TIMES, stoi, seed=404, long_extrap=True)

    sm1 = torch.zeros(V, dtype=torch.bool)
    for s in tr1_s:
        for tok in s: sm1[tok] = True

    cam_v17_1 = MultiHotWinogradCorefCAM(V, tr1_s, vocab, verbose=False, disable_coref=True)
    cam_v19_1 = MultiHotWinogradCorefCAM(V, tr1_s, vocab, verbose=True, disable_coref=False)

    # 1. v17 (NO Coref Latch-CAM)
    t0 = time.time()
    m17_1 = UnifiedV17TsetlinLM(V, cam_v17_1)
    m17_1.fit(_build_samples_fast(m17_1, tr1_s), epochs=5, seen_vocab=sm1, drop_tok_mask=cam_v17_1.key_allowed, answer_only_after={qmark_id})
    s17, _, _, _ = _eval_1hop_split(m17_1, vs1_p, vs1_t, vs1_ag)
    o17, _, _, _ = _eval_1hop_split(m17_1, vo1_p, vo1_t, vo1_ag)
    l17, _, _, _ = _eval_1hop_split(m17_1, vl1_p, vl1_t, vl1_ag)
    print(f"  v17 POPCNT-Attn (NO Coref Latch-CAM)       | Val-Seen: {s17:5.1f}% | Val-OOD: {o17:5.1f}% | Val-OOD-Long: {l17:5.1f}% | {time.time()-t0:.1f}s")

    # 2. v18 / v19 PASS 1 (1-Slot-Per-Latch Coarse Coref -> proves 50% Same-Latch Winograd Ceiling!)
    t0 = time.time()
    m18_1 = UnifiedV17TsetlinLM(V, cam_v19_1)
    m18_1.fit(_build_samples_fast(m18_1, tr1_s), epochs=5, seen_vocab=sm1, drop_tok_mask=cam_v19_1.key_allowed, answer_only_after={qmark_id})
    s18, _, _, _ = _eval_1hop_split(m18_1, vs1_p, vs1_t, vs1_ag)
    o18, o18_ag, o18_rc, _ = _eval_1hop_split(m18_1, vo1_p, vo1_t, vo1_ag)
    l18, _, _, _ = _eval_1hop_split(m18_1, vl1_p, vl1_t, vl1_ag)
    print(
        f"  v18 / v19-Pass1 (1-Slot Coarse Latch)      | Val-Seen: {s18:5.1f}% | "
        f"Val-OOD: {o18:5.1f}% (Agent={o18_ag:4.1f}%, Recip={o18_rc:4.1f}%) | Val-OOD-Long: {l18:5.1f}% | {time.time()-t0:.1f}s"
    )

    # 3. Matched FP32 CleanGPT (~280k params)
    t0 = time.time()
    tf1 = CleanGPTQA(V, d=96, n_layers=3, n_heads=4, d_ff=256, max_len=320)
    train_neural_qa(tf1, tr1_s, V, steps=450, lr=3e-3, qmark_id=qmark_id, seen_vocab=sm1)
    print(
        f"  FP32 CleanGPT ({sum(p.numel() for p in tf1.parameters())//1000}k, 450 st)              | "
        f"Val-Seen: {eval_neural_1hop(tf1, vs1_p, vs1_t):5.1f}% | Val-OOD: {eval_neural_1hop(tf1, vo1_p, vo1_t):5.1f}% | "
        f"Val-OOD-Long: {eval_neural_1hop(tf1, vl1_p, vl1_t):5.1f}% | {time.time()-t0:.1f}s"
    )

    # 4. v19 PASS 2 (Frozen Pass-1 Surprise Audit -> Multi-Hot Entity Bit-Codes + Error-Driven Role-Bit Split!)
    t0 = time.time()
    cam_v19_1.recruit_error_driven_role_splits(m18_1, tr1_s, qmark_id, vocab, verbose=True)
    m19_1 = UnifiedV17TsetlinLM(V, cam_v19_1)
    m19_1.fit(_build_samples_fast(m19_1, tr1_s), epochs=5, seen_vocab=sm1, drop_tok_mask=cam_v19_1.key_allowed, answer_only_after={qmark_id})
    s19, _, _, _ = _eval_1hop_split(m19_1, vs1_p, vs1_t, vs1_ag)
    o19, o19_ag, o19_rc, us1 = _eval_1hop_split(m19_1, vo1_p, vo1_t, vo1_ag)
    l19, l19_ag, l19_rc, _ = _eval_1hop_split(m19_1, vl1_p, vl1_t, vl1_ag)
    print(
        f"  v19 Pass-2 Multi-Hot + Error-Split CAM     | Val-Seen: {s19:5.1f}% | "
        f"Val-OOD: {o19:5.1f}% (Agent={o19_ag:4.1f}%, Recip={o19_rc:4.1f}%) | "
        f"Val-OOD-Long: {l19:5.1f}% (Ag={l19_ag:4.1f}%, Rc={l19_rc:4.1f}%) | {us1:4.0f} us/tok | {time.time()-t0:.1f}s"
    )

    # ==================================================================================
    # PROBE B: 2-HOP DOUBLE-ANAPHORA + SAME-LATCH WINOGRAD MULTI-SENTENCE QA (<thought>)
    # ==================================================================================
    print("\n" + "=" * 112)
    print("PROBE B — 2-HOP DOUBLE-ANAPHORA + SAME-LATCH WINOGRAD QA (Object 'it' + Same-Gender Winograd + <thought>)")
    print("=" * 112)
    tr2_s, _, _, _, _               = make_v19_winograd_2hop_dataset(900, SEEN_FEMALES, SEEN_MALES, SEEN_ADJS, SEEN_NOUNS, SEEN_DOOR_ADJS, SEEN_PLACES, SEEN_TIMES, stoi, seed=501, use_thought=True, is_train=True)
    vs2_s, vs2_p, vs2_t, vs2_m, vs2_ag = make_v19_winograd_2hop_dataset(200, SEEN_FEMALES, SEEN_MALES, SEEN_ADJS, SEEN_NOUNS, SEEN_DOOR_ADJS, SEEN_PLACES, SEEN_TIMES, stoi, seed=602, use_thought=True)
    vo2_s, vo2_p, vo2_t, vo2_m, vo2_ag = make_v19_winograd_2hop_dataset(200, OOD_FEMALES, OOD_MALES, OOD_ADJS, OOD_NOUNS, OOD_DOOR_ADJS, OOD_PLACES, OOD_TIMES, stoi, seed=703, use_thought=True)
    vl2_s, vl2_p, vl2_t, vl2_m, vl2_ag = make_v19_winograd_2hop_dataset(200, OOD_FEMALES, OOD_MALES, OOD_ADJS, OOD_NOUNS, OOD_DOOR_ADJS, OOD_PLACES, OOD_TIMES, stoi, seed=804, use_thought=True, long_extrap=True)

    sm2 = torch.zeros(V, dtype=torch.bool)
    for s in tr2_s:
        for tok in s: sm2[tok] = True

    cam_v17_2 = MultiHotWinogradCorefCAM(V, tr2_s, vocab, verbose=False, disable_coref=True)
    cam_v19_2 = MultiHotWinogradCorefCAM(V, tr2_s, vocab, verbose=True, disable_coref=False)

    # 1. v17 (NO Coref)
    t0 = time.time()
    m17_2 = UnifiedV17TsetlinLM(V, cam_v17_2)
    m17_2.fit(_build_samples_fast(m17_2, tr2_s), epochs=5, seen_vocab=sm2, drop_tok_mask=cam_v17_2.key_allowed, answer_only_after={qmark_id})
    vs17, _, _, _, _ = eval_v17_2hop(m17_2, vs2_p, vs2_t, vs2_m, eos_id, th_s, th_e)
    vo17, _, _, _, _ = eval_v17_2hop(m17_2, vo2_p, vo2_t, vo2_m, eos_id, th_s, th_e)
    vl17, _, _, _, _ = eval_v17_2hop(m17_2, vl2_p, vl2_t, vl2_m, eos_id, th_s, th_e)
    print(f"  v17 POPCNT-Attn (NO Coref Latch-CAM)       | Val-Seen: {vs17:5.1f}% | Val-OOD: {vo17:5.1f}% | Val-OOD-Long: {vl17:5.1f}% | {time.time()-t0:.1f}s")

    # 2. v18 / v19 PASS 1 (1-Slot Coarse Latch -> ~50% ceiling on Same-Gender Winograd!)
    t0 = time.time()
    m18_2 = UnifiedV17TsetlinLM(V, cam_v19_2)
    m18_2.fit(_build_samples_fast(m18_2, tr2_s), epochs=5, seen_vocab=sm2, drop_tok_mask=cam_v19_2.key_allowed, answer_only_after={qmark_id})
    vs18, vs18_h1, _, _, _ = eval_v17_2hop(m18_2, vs2_p, vs2_t, vs2_m, eos_id, th_s, th_e)
    vo18, vo18_h1, _, _, _ = eval_v17_2hop(m18_2, vo2_p, vo2_t, vo2_m, eos_id, th_s, th_e)
    vl18, vl18_h1, _, _, _ = eval_v17_2hop(m18_2, vl2_p, vl2_t, vl2_m, eos_id, th_s, th_e)
    print(
        f"  v18 / v19-Pass1 (1-Slot Coarse Latch)      | Val-Seen: {vs18:5.1f}% (H1={vs18_h1:5.1f}%) | "
        f"Val-OOD: {vo18:5.1f}% (H1={vo18_h1:5.1f}%) | Val-OOD-Long: {vl18:5.1f}% (H1={vl18_h1:5.1f}%) | {time.time()-t0:.1f}s"
    )

    # 3. Matched FP32 CleanGPT (~280k params, <thought>)
    t0 = time.time()
    tf2 = CleanGPTQA(V, d=96, n_layers=3, n_heads=4, d_ff=256, max_len=380)
    train_neural_qa(tf2, tr2_s, V, steps=450, lr=3e-3, is_deltanet=False, qmark_id=qmark_id, seen_vocab=sm2)
    tf_vs, _ = eval_neural_2hop(tf2, vs2_p, vs2_t, eos_id)
    tf_vo, _ = eval_neural_2hop(tf2, vo2_p, vo2_t, eos_id)
    tf_vl, _ = eval_neural_2hop(tf2, vl2_p, vl2_t, eos_id)
    print(f"  FP32 CleanGPT ({sum(p.numel() for p in tf2.parameters())//1000}k, 450 st, <thgt>)      | Val-Seen: {tf_vs:5.1f}% | Val-OOD: {tf_vo:5.1f}% | Val-OOD-Long: {tf_vl:5.1f}% | {time.time()-t0:.1f}s")

    # 4. v19 PASS 2 (Frozen Pass-1 Surprise Audit -> Multi-Hot Bit-Codes + Error-Driven Role-Bit Split + <thought>!)
    t0 = time.time()
    cam_v19_2.recruit_error_driven_role_splits(m18_2, tr2_s, qmark_id, vocab, verbose=True)
    m19_2 = UnifiedV17TsetlinLM(V, cam_v19_2)
    m19_2.fit(_build_samples_fast(m19_2, tr2_s), epochs=5, seen_vocab=sm2, drop_tok_mask=cam_v19_2.key_allowed, answer_only_after={qmark_id})
    vs19, vs19_h1, _, _, _ = eval_v17_2hop(m19_2, vs2_p, vs2_t, vs2_m, eos_id, th_s, th_e)
    vo19, vo19_h1, vo19_lp, us2, vo_traces = eval_v17_2hop(m19_2, vo2_p, vo2_t, vo2_m, eos_id, th_s, th_e)
    vl19, vl19_h1, vl19_lp, _, vl_traces = eval_v17_2hop(m19_2, vl2_p, vl2_t, vl2_m, eos_id, th_s, th_e)
    nnz_w = int((m19_2.W != 0).sum().item())
    nnz_r = int((m19_2.W_role != 0).sum().item())
    coref_b = (
        sum(len(tw) for tw in cam_v19_2.latch_trig_w) * 4
        + sum(len(rw) for rw in cam_v19_2.role_split_w) * 4
        + len(cam_v19_2.anaphor_to_latch) * 2
        + 128
    )
    kb_v19 = (nnz_w * 2 + nnz_r * 2 + V * 12 + coref_b) / 1024.0
    print(
        f"  v19 Pass-2 Multi-Hot + Error-Split + <thgt>| Val-Seen: {vs19:5.1f}% (H1={vs19_h1:5.1f}%) | "
        f"Val-OOD: {vo19:5.1f}% (H1={vo19_h1:5.1f}%, lp={vo19_lp}) | "
        f"Val-OOD-Long: {vl19:5.1f}% (H1={vl19_h1:5.1f}%, lp={vl19_lp}) | {kb_v19:.1f} KB | {us2:4.0f} us/tok | {time.time()-t0:.1f}s"
    )

    print("\n--- Sample Autonomous v19 Zero-Float 2-Hop SAME-GENDER WINOGRAD Traces (100% Unseen OOD!) ---")
    for idx_t, (pr, gen, mid, tgt) in enumerate(vo_traces[:3]):
        p_str = " ".join(vocab[w] for w in pr)
        g_str = " ".join(vocab[w] for w in gen if w != eos_id)
        print(f"  [Val-OOD #{idx_t+1}] Passage+Q: {p_str}")
        print(f"    -> Rollout: {g_str}   [True: {vocab[mid[0]]} {vocab[mid[1]]} -> {vocab[tgt]}]")

    print("\n--- Sample Autonomous v19 Extreme Extrapolation Winograd Trace (Val-OOD-Long) ---")
    for idx_t, (pr, gen, mid, tgt) in enumerate(vl_traces[:1]):
        p_str = " ".join(vocab[w] for w in pr)
        g_str = " ".join(vocab[w] for w in gen if w != eos_id)
        print(f"  [Val-OOD-Long #1] Passage+Q: {p_str}")
        print(f"    -> Rollout: {g_str}   [True: {vocab[mid[0]]} {vocab[mid[1]]} -> {vocab[tgt]}]")


if __name__ == "__main__":
    run_v19_winograd_suite()
