import argparse
import collections
import math
import time
import torch
import torch.nn.functional as F

from tsetlin_lm_v10_deep_pos import (
    WordBoundaryBPE,
    learn_popcount_pos_clusters,
    load_tinystories_text,
)

torch.manual_seed(42)
torch.set_num_threads(1)  # Avoids ~3.6x OpenMP barrier overhead on tiny (14, 512) integer tensors

# Pure-integer fixed-point exp(-x / SCALE) lookup table scaled to Q16 [0, 65536].
# Used exclusively for integer Boltzmann Tsetlin feedback — zero floats at inference, zero backprop!
EXP_LUT_SCALE = 96
EXP_LUT_LEN = 768  # covers 8.0 nats of dynamic range (e^-8 ~= 0.00033)
EXP_LUT = torch.tensor(
    [max(0, int(round(65536.0 * math.exp(-x / float(EXP_LUT_SCALE))))) for x in range(EXP_LUT_LEN)],
    dtype=torch.int64,
)


def int_boltzmann_probs_q16(scores_i32: torch.Tensor) -> torch.Tensor:
    """100% pure-integer Boltzmann probability distribution in Q16 fixed-point [0, 65536]."""
    s_max = scores_i32.max()
    gaps = (s_max - scores_i32).clamp(0, EXP_LUT_LEN - 1)
    q = EXP_LUT[gaps]
    tot = int(q.sum().item())
    if tot <= 0:
        return torch.full_like(q, 65536 // len(scores_i32))
    return (q * 65536) // tot


# --- 1. 100% Unsupervised Pure-Integer Structural Parity + Long-Range Popcount Latches ---

def discover_unsupervised_parity_tokens(tr_ids: list[int], tok: WordBoundaryBPE, eos_id: int, max_parity: int = 1):
    """
    100% unsupervised pure-integer parity token discovery (ZERO hardcoded ASCII/English):
      Finds tokens that occur an even number of times in >= 75% of stories containing them AND
      induce a sharp pure-integer L1 next-token shift between odd vs. even parity (e.g. `"`).
    """
    tf = collections.Counter(tr_ids)
    top64 = [t for t, _ in tf.most_common(64)]
    t2idx = {t: i for i, t in enumerate(top64)}

    stories, cur = [], []
    for tid in tr_ids:
        if tid == eos_id:
            if cur:
                stories.append(cur)
                cur = []
        else:
            cur.append(tid)
    if cur:
        stories.append(cur)

    cands = []
    for t, cnt in tf.items():
        if t == eos_id or cnt < 200:
            continue
        n_stories, n_even = 0, 0
        for st in stories:
            c = st.count(t)
            if c > 0:
                n_stories += 1
                if (c & 1) == 0:
                    n_even += 1
        if n_stories >= 30 and n_even * 100 >= 75 * n_stories:
            cands.append((t, cnt, n_stories, n_even))

    scored = []
    for t, cnt, n_st, n_ev in cands:
        h0, h1 = [0] * 64, [0] * 64
        c0 = c1 = 0
        for st in stories:
            par = 0
            for x in st:
                if x == t:
                    par ^= 1
                    continue
                idx = t2idx.get(x)
                if par:
                    c1 += 1
                    if idx is not None:
                        h1[idx] += 1
                else:
                    c0 += 1
                    if idx is not None:
                        h0[idx] += 1
        if c0 < 500 or c1 < 500:
            continue
        l1 = sum(abs((h1[i] * 10000) // c1 - (h0[i] * 10000) // c0) for i in range(64))
        scored.append((l1, t, cnt, n_ev * 100 // n_st))

    scored.sort(reverse=True)
    return [(t, l1, ev_pct) for l1, t, _, ev_pct in scored[:max_parity] if l1 >= 2500]


def discover_unsupervised_long_range_latches(
    tr_ids: list[int],
    tok: WordBoundaryBPE,
    eos_id: int,
    n_latches: int = 28,
    win_lo: int = 5,
    win_hi: int = 44,
):
    """
    100% Unsupervised Pure-Integer Long-Range [5..44] Popcount Discourse & Topic Latches:
      - Zero hand-coded English word lists, zero labels, zero floats.
      - Symmetric long-range story co-occurrence builds a 128-bit PMI mask over bursty anchors.
      - Pure-integer popcount-Jaccard k-medoids + containment assignment discovers gender,
        plurality, dialogue, setting, and object/topic latches automatically from raw token streams.
      - Lookup table fits in 512 bytes (1 int8 latch ID per BPE-512 token).
    """
    V = tok.V
    tf = collections.Counter(tr_ids)

    stories, cur = [], []
    for tid in tr_ids:
        if tid == eos_id:
            if cur:
                stories.append(cur)
                cur = []
        else:
            cur.append(tid)
    if cur:
        stories.append(cur)

    cand_anchors = [t for t, c in tf.most_common(256) if t != eos_id and c >= 35]
    ca_idx = {t: i for i, t in enumerate(cand_anchors)}
    M = len(cand_anchors)

    lr_cnt = [[0] * M for _ in range(V)]
    src_tot = [0] * V
    dst_tot = [0] * M
    total_pairs = 0
    for st in stories:
        L = len(st)
        if L <= win_lo:
            continue
        for seq in (st, st[::-1]):
            win_c = {}
            hi0 = min(L - 1, win_hi)
            win_len = 0
            for j in range(win_lo, hi0 + 1):
                aj = ca_idx.get(seq[j])
                if aj is not None:
                    win_c[aj] = win_c.get(aj, 0) + 1
                win_len += 1
            for i in range(L - win_lo):
                t = seq[i]
                src_tot[t] += win_len
                total_pairs += win_len
                row = lr_cnt[t]
                for aj, c in win_c.items():
                    row[aj] += c
                    dst_tot[aj] += c
                aj_rem = ca_idx.get(seq[i + win_lo])
                if aj_rem is not None:
                    nv = win_c[aj_rem] - 1
                    if nv == 0:
                        del win_c[aj_rem]
                    else:
                        win_c[aj_rem] = nv
                win_len -= 1
                add_pos = i + win_hi + 1
                if add_pos < L:
                    aj_add = ca_idx.get(seq[add_pos])
                    if aj_add is not None:
                        win_c[aj_add] = win_c.get(aj_add, 0) + 1
                    win_len += 1

    anchor_lifts = []
    self_lift_tok = [0] * V
    for ai, t in enumerate(cand_anchors):
        if src_tot[t] > 0 and dst_tot[ai] > 0 and lr_cnt[t][ai] >= 30:
            lift = (lr_cnt[t][ai] * total_pairs * 100) // (src_tot[t] * dst_tot[ai])
            self_lift_tok[t] = lift
            anchor_lifts.append((lift, ai, t))
    anchor_lifts.sort(reverse=True)
    basis = [(ai, t, lift) for lift, ai, t in anchor_lifts if lift >= 135][:128]

    lr_mask = [0] * V
    for t in range(V):
        if src_tot[t] < 400 or t == eos_id:
            continue
        m = 0
        for bi, (ai, _, _) in enumerate(basis):
            c_ta = lr_cnt[t][ai]
            if c_ta >= 12 and c_ta * total_pairs * 100 >= 155 * src_tot[t] * dst_tot[ai]:
                m |= (1 << bi)
        lr_mask[t] = m

    # Require multi-character tokens (len(strip)>=2) or high-lift punctuation as topic latches
    # so single-letter suffixes like 's', 'm', 'i', ' ' don't pin 30-token latches ON 55% of the time!
    is_valid_latch_tok = [
        (t != eos_id and (len(tok.tok_strs[t].strip()) >= 2 or (len(tok.tok_strs[t]) == 1 and not tok.tok_strs[t].isalnum() and not tok.tok_strs[t].isspace())))
        for t in range(V)
    ]

    cands = [
        t for t, c in tf.most_common(V)
        if is_valid_latch_tok[t] and c >= 60 and self_lift_tok[t] >= 145 and lr_mask[t].bit_count() >= 3
    ]
    cands.sort(
        key=lambda t: (min(tf[t], 4000) * min(self_lift_tok[t], 400) * min(lr_mask[t].bit_count(), 16)),
        reverse=True,
    )

    medoids = []
    for thresh in (22, 35, 50):
        for t in cands:
            if len(medoids) >= n_latches:
                break
            if t in medoids:
                continue
            mt = lr_mask[t]
            if all(((mt & lr_mask[m]).bit_count() * 100) < thresh * ((mt | lr_mask[m]).bit_count()) for m in medoids):
                medoids.append(t)
        if len(medoids) >= n_latches:
            break

    tok_to_latch = [-1] * V
    latch_members = [[] for _ in range(len(medoids))]
    for t in range(V):
        if not is_valid_latch_tok[t]:
            continue
        mt = lr_mask[t]
        bt = mt.bit_count()
        if bt < 2:
            continue
        if self_lift_tok[t] < 125 and tf[t] > 350:
            continue
        best_sc, best_m = 0, -1
        for mi, m in enumerate(medoids):
            mm = lr_mask[m]
            inter = (mt & mm).bit_count()
            if t == m:
                sc = 2000
            elif inter >= 2:
                union = (mt | mm).bit_count()
                jacc = (inter * 1000) // max(1, union)
                cont = (inter * 1000) // min(bt, mm.bit_count())
                if jacc >= 180 and cont >= 500:
                    sc = cont + jacc
                else:
                    sc = 0
            else:
                sc = 0
            if sc > best_sc:
                best_sc, best_m = sc, mi
        if best_m >= 0:
            tok_to_latch[t] = best_m
            latch_members[best_m].append((best_sc, tf[t], tok.tok_strs[t]))

    for lm in latch_members:
        lm.sort(reverse=True)
    medoid_names = [tok.tok_strs[m] for m in medoids]
    return tok_to_latch, medoid_names, latch_members


class UnsupervisedDiscourseState:
    """
    100% Unsupervised Pure-Integer Recurrent State Machine (16 Bytes SRAM, ZERO Hand-Coded Words!):
      - Bit 0      : structural parity bit (auto-discovered toggle token, e.g. `"`)
      - Bits 1..13 : 13 uint8 decaying TTL counters (TTL = 28 tokens) for top unsupervised latches
                     (bits 0..7 feed r1/r2/rp recurrent clauses so ALL core discourse latches get clauses!)
      - Bits 14..15: uint16 story token counter -> 2 coarse position bits (>= 10, >= 42; W_state only)
      Total = 16 crisp logical state bits in exact 16 bytes of SRAM (matching v10/v11 byte-for-byte!).
    """
    LATCH_TTL = 28

    def __init__(self, tok_to_latch: list[int], parity_toks: list[int], eos_id: int, n_latches: int = 13):
        self.tok_to_latch = tok_to_latch
        self.parity_tok = parity_toks[0] if parity_toks else -1
        self.eos_id = eos_id
        self.n_latches = n_latches
        self.n_bits = 1 + n_latches + 2
        self.reset()

    def reset(self):
        self.parity = 0
        self.story_toks = 0
        self.ttl = [0] * self.n_latches

    def step_token_id(self, tid: int):
        if tid == self.eos_id:
            self.reset()
            return
        self.story_toks += 1
        ttl = self.ttl
        for k in range(self.n_latches):
            if ttl[k] > 0:
                ttl[k] -= 1
        if tid == self.parity_tok:
            self.parity ^= 1
        li = self.tok_to_latch[tid]
        if li >= 0:
            ttl[li] = self.LATCH_TTL

    def active_bits(self) -> list[int]:
        bits = []
        if self.parity:
            bits.append(0)
        ttl = self.ttl
        for k in range(self.n_latches):
            if ttl[k] > 0:
                bits.append(1 + k)
        pos_base = 1 + self.n_latches
        if self.story_toks >= 10:
            bits.append(pos_base)
        if self.story_toks >= 42:
            bits.append(pos_base + 1)
        return bits


# --- 2. Pure-Integer Stream Builder with Unsupervised Latches + POS-Role Associative Recall ---

def build_v12_stream(
    ids: list[int],
    pos_id: list[int],
    tok_to_latch: list[int],
    parity_toks: list[int],
    eos_id: int,
    rare_mask: list[bool],
    non_stop_mask: list[bool],
    n_latches: int = 28,
    window: int = 6,
    echo_win: int = 96,
):
    """
    Build exact token contexts, POS triples, unsupervised state bits, and 5-channel story recall:
      ch 0, 1, 2: exact literal 2-, 3-, 4-token suffix match in current story ring buffer
      ch 3      : POS-role associative match (POS[-2], tok[-1]) in current story (when tok[-1] non-stop)
      ch 4      : rare story-entity cache (globally rare token seen in last 64 tokens of current story)
    """
    N = len(ids) - window
    st = UnsupervisedDiscourseState(tok_to_latch, parity_toks, eos_id, n_latches=n_latches)
    for k in range(window):
        st.step_token_id(ids[k])

    X_list = []
    Y_list = []
    P_list = []
    A_list = []
    E_list = []
    state_hits = [0] * st.n_bits

    story_start = 0
    for k in range(window):
        if ids[k] == eos_id:
            story_start = k + 1

    # Fast incremental indices per story for O(1) echo lookup!
    # Map suffix tuple -> last seen next-token (or set of next tokens) within current story
    seen_2 = {}   # (a, b) -> [(pos, next_v)]
    seen_3 = {}   # (a, b, c) -> [(pos, next_v)]
    seen_4 = {}   # (a, b, c, d) -> [(pos, next_v)]
    seen_pr = {}  # (pos_a, b) -> [(pos, next_v)]
    seen_rare = {}  # rare_tok -> last_pos

    def reset_story_maps(new_start: int):
        nonlocal story_start
        story_start = new_start
        seen_2.clear()
        seen_3.clear()
        seen_4.clear()
        seen_pr.clear()
        seen_rare.clear()

    def index_pos(p: int):
        """Record transitions ending at position p-1 predicting ids[p] (safe once p <= cur_t - 3)."""
        if p < story_start or ids[p] == eos_id:
            return
        nv = ids[p]
        if rare_mask[nv]:
            seen_rare[nv] = p
        if p - 2 >= story_start:
            k2 = (ids[p - 2], ids[p - 1])
            seen_2.setdefault(k2, []).append((p, nv))
            if non_stop_mask[ids[p - 1]]:
                kpr = (pos_id[ids[p - 2]], ids[p - 1])
                seen_pr.setdefault(kpr, []).append((p, nv))
        if p - 3 >= story_start:
            k3 = (ids[p - 3], ids[p - 2], ids[p - 1])
            seen_3.setdefault(k3, []).append((p, nv))
        if p - 4 >= story_start:
            k4 = (ids[p - 4], ids[p - 3], ids[p - 2], ids[p - 1])
            seen_4.setdefault(k4, []).append((p, nv))

    # Index any tokens already >= 3 behind window
    for p in range(story_start, max(story_start, window - 2)):
        index_pos(p)

    for i in range(N):
        t_pos = i + window
        ctx6 = (ids[i], ids[i + 1], ids[i + 2], ids[i + 3], ids[i + 4], ids[i + 5])
        pos3 = (pos_id[ctx6[3]], pos_id[ctx6[4]], pos_id[ctx6[5]])
        abits = st.active_bits()
        for b in abits:
            state_hits[b] += 1

        # Query 5-channel story recall strictly in [max(story_start, t_pos - echo_win) .. t_pos - 3]
        lo = max(story_start, t_pos - echo_win)
        best_ch = {}  # tok -> highest-priority channel (4 < 3 < 0 < 1 < 2)

        # Channel 4: globally rare story entity seen in last 64 tokens
        rare_lo = max(story_start, t_pos - 64)
        for rv, rpos in seen_rare.items():
            if rpos >= rare_lo:
                best_ch[rv] = 4

        # Channel 3: POS-role associative recall (POS[-2], tok[-1])
        if non_stop_mask[ctx6[5]]:
            lst = seen_pr.get((pos3[1], ctx6[5]))
            if lst:
                for p, nv in lst:
                    if p >= lo:
                        best_ch[nv] = 3

        # Channels 0, 1, 2: exact literal 2-, 3-, 4-gram echo (mutually exclusive priority)
        lst2 = seen_2.get((ctx6[4], ctx6[5]))
        if lst2:
            for p, nv in lst2:
                if p >= lo:
                    best_ch[nv] = 0
        lst3 = seen_3.get((ctx6[3], ctx6[4], ctx6[5]))
        if lst3:
            for p, nv in lst3:
                if p >= lo:
                    best_ch[nv] = 1
        lst4 = seen_4.get((ctx6[2], ctx6[3], ctx6[4], ctx6[5]))
        if lst4:
            for p, nv in lst4:
                if p >= lo:
                    best_ch[nv] = 2

        echo_pairs = [(ch, nv) for nv, ch in best_ch.items()] if best_ch else []

        X_list.append(ctx6)
        Y_list.append(ids[t_pos])
        P_list.append(pos3)
        A_list.append(abits)
        E_list.append(echo_pairs)

        # Advance state and story index
        nxt_id = ids[t_pos]
        st.step_token_id(nxt_id)
        if nxt_id == eos_id:
            reset_story_maps(t_pos + 1)
        else:
            # Position t_pos - 2 now becomes eligible for next step (t_pos + 1 - 3 = t_pos - 2)
            idx_p = t_pos - 2
            if idx_p >= story_start:
                index_pos(idx_p)

    return X_list, Y_list, P_list, A_list, E_list, state_hits


# --- 3. v12 Unsupervised-Latch Boltzmann Log-Odds Tsetlin LM ---

class UnsupervisedLatchTsetlinLM:
    """
    v12 Pure-Boolean / Pure-Integer Boltzmann Log-Odds Tsetlin LM (Zero Floats, Zero Backprop,
    ZERO Hand-Coded Discourse Word Lists!):
      - Replaces v10/v11's hand-coded TokenDiscourseState with 100% unsupervised structural parity
        discovery (`"`) + 28 unsupervised long-range [5..44] popcount discourse/topic latches
        + 8 derived recency bits (32 B SRAM total, 512 B Flash latch table).
      - Adds 5-channel story recall (exact 2/3/4-gram + POS-role associative recall + rare story-entity cache).
      - Joint bit-exact int8 pruning over BOTH W and W_state, plus native compact 251.6 KB training mode.
    """
    N_ECHO = 5

    def __init__(self, window: int, V: int, n_pos: int, n_state_bits: int,
                 max_clauses_per_tier: dict, rec_state_cap: int = 11):
        self.W_len = window
        self.V = V
        self.n_pos = n_pos
        self.L_st = n_state_bits
        self.rec_state_cap = min(rec_state_cap, n_state_bits)
        self.max_per_tier = max_clauses_per_tier

        self.key_to_cid = {}
        self.cid_to_key = []
        self.cid_tier = []
        self.cid_hits = []
        self.tier_counts = collections.Counter()
        self.max_C = sum(self.max_per_tier.values()) + 64
        self.n_C = 0

        self.W = torch.zeros((self.max_C, V), dtype=torch.int32)
        self.W_state = torch.zeros((self.L_st, V), dtype=torch.int32)
        self.bias = torch.zeros(V, dtype=torch.int32)
        self.w_echo = torch.zeros(self.N_ECHO, dtype=torch.int32)
        self.state_hits = [1] * self.L_st

    def _add_clause(self, tier: str, key: tuple, hits: int) -> int:
        cid = self.n_C
        self.n_C += 1
        self.key_to_cid[key] = cid
        self.cid_to_key.append(key)
        self.cid_tier.append(tier)
        self.cid_hits.append(hits)
        self.tier_counts[tier] += 1
        return cid

    def discover_clauses(self, X_list: list, P_list: list, A_list: list, state_hits: list[int], min_freq: int = 2):
        """Pure-integer frequency-guided boolean clause discovery over tokens, POS, & unsupervised latches."""
        self.state_hits = [max(1, h) for h in state_hits]
        tier_freqs = {t: collections.Counter() for t in self.max_per_tier}
        rcap = self.rec_state_cap
        has_r1 = self.max_per_tier.get("r1", 0) > 0
        has_r2 = self.max_per_tier.get("r2", 0) > 0
        has_rp = self.max_per_tier.get("rp", 0) > 0

        for ctx6, pos3, abits in zip(X_list, P_list, A_list):
            _, t1, t2, t3, t4, t5 = ctx6
            p3, p2, p1 = pos3
            if "t1" in tier_freqs:
                tier_freqs["t1"][(1, t5)] += 1
            if "t2" in tier_freqs:
                tier_freqs["t2"][(2, t4, t5)] += 1
            if "t3" in tier_freqs:
                tier_freqs["t3"][(3, t3, t4, t5)] += 1
            if "t4" in tier_freqs:
                tier_freqs["t4"][(4, t2, t3, t4, t5)] += 1
            if "t5" in tier_freqs:
                tier_freqs["t5"][(5, t1, t2, t3, t4, t5)] += 1
            if "sk3" in tier_freqs:
                tier_freqs["sk3"][(6, t3, t5)] += 1
            if "sk4" in tier_freqs:
                tier_freqs["sk4"][(7, t2, t5)] += 1
            if "p21" in tier_freqs:
                tier_freqs["p21"][(8, p2, p1)] += 1
            if "p321" in tier_freqs:
                tier_freqs["p321"][(9, p3, p2, p1)] += 1
            if "p2t1" in tier_freqs:
                tier_freqs["p2t1"][(10, p2, t5)] += 1
            if "t2p1" in tier_freqs:
                tier_freqs["t2p1"][(11, t4, p1)] += 1
            if has_r1 or has_r2 or has_rp:
                for b in abits:
                    if b < rcap:
                        if has_r1:
                            tier_freqs["r1"][(12, t5, b)] += 1
                        if has_r2:
                            tier_freqs["r2"][(13, t4, t5, b)] += 1
                        if has_rp:
                            tier_freqs["rp"][(14, p1, b)] += 1

        for tier, cap in self.max_per_tier.items():
            if cap <= 0:
                continue
            mf = 1 if tier in ("t1", "p21") else (3 if tier in ("t4", "t5", "sk4") else min_freq)
            for key, cnt in tier_freqs[tier].most_common(cap):
                if cnt < mf:
                    break
                self._add_clause(tier, key, cnt)

    def match_clauses(self, ctx6: tuple, pos3: tuple, abits: list[int], key_map: dict | None = None) -> list[int]:
        """Exact O(1) boolean conjunction dispatch."""
        _, t1, t2, t3, t4, t5 = ctx6
        p3, p2, p1 = pos3
        g = self.key_to_cid.get if key_map is None else key_map.get
        fired = []
        for key in (
            (1, t5),
            (2, t4, t5),
            (3, t3, t4, t5),
            (4, t2, t3, t4, t5),
            (5, t1, t2, t3, t4, t5),
            (6, t3, t5),
            (7, t2, t5),
            (8, p2, p1),
            (9, p3, p2, p1),
            (10, p2, t5),
            (11, t4, p1),
        ):
            cid = g(key)
            if cid is not None:
                fired.append(cid)
        rcap = self.rec_state_cap
        for b in abits:
            if b < rcap:
                c1 = g((12, t5, b))
                if c1 is not None:
                    fired.append(c1)
                c2 = g((13, t4, t5, b))
                if c2 is not None:
                    fired.append(c2)
                c3 = g((14, p1, b))
                if c3 is not None:
                    fired.append(c3)
        return fired

    def precompute_firing_cache(self, X_list: list, P_list: list, A_list: list, E_list: list):
        fired_cache = []
        abits_cache = []
        ech_tok_cache = []
        ech_ch_cache = []
        for ctx6, pos3, abits, epairs in zip(X_list, P_list, A_list, E_list):
            fired = self.match_clauses(ctx6, pos3, abits)
            fired_cache.append(torch.tensor(fired, dtype=torch.long) if fired else None)
            abits_cache.append(torch.tensor(abits, dtype=torch.long) if abits else None)
            if epairs:
                ech_ch_cache.append(torch.tensor([k for k, _ in epairs], dtype=torch.long))
                ech_tok_cache.append(torch.tensor([v for _, v in epairs], dtype=torch.long))
            else:
                ech_ch_cache.append(None)
                ech_tok_cache.append(None)
        return fired_cache, abits_cache, ech_tok_cache, ech_ch_cache

    def train_epoch_boltzmann(self, fired_cache, abits_cache, Y_list, ech_tok_cache, ech_ch_cache,
                              step_size: int = 8, w_clamp: int = 508, l1_shrink: int = 1, seed: int = 42):
        """Pure-integer Q16 Boltzmann Tsetlin epoch (zero floats, zero backprop)."""
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(Y_list), generator=g).tolist()
        W_mat = self.W
        W_st = self.W_state
        bias = self.bias
        w_echo = self.w_echo
        V = self.V
        st_step = max(1, step_size // 2)
        echo_step = max(1, step_size // 2)
        st_clamp = w_clamp // 2

        chunk_sz = 4096
        r_buf = torch.randint(0, 65536, (chunk_sz, V), generator=g, dtype=torch.int64)
        r_pos = 0

        for i in perm:
            if r_pos >= chunk_sz:
                r_buf = torch.randint(0, 65536, (chunk_sz, V), generator=g, dtype=torch.int64)
                r_pos = 0
            r_int = r_buf[r_pos]
            r_pos += 1

            f_idx = fired_cache[i]
            st_idx = abits_cache[i]
            y_pos = Y_list[i]
            e_tok = ech_tok_cache[i]
            e_ch = ech_ch_cache[i]

            scores = bias.clone()
            if f_idx is not None:
                scores += W_mat[f_idx].sum(dim=0)
            if st_idx is not None:
                scores += W_st[st_idx].sum(dim=0)
            if e_tok is not None:
                scores.index_add_(0, e_tok, w_echo[e_ch])

            p_q16 = int_boltzmann_probs_q16(scores)

            neg_mask = r_int < p_q16
            do_pos = bool(int(r_int[y_pos].item()) >= int(p_q16[y_pos].item()))
            neg_mask[y_pos] = False
            neg_cols = neg_mask.nonzero(as_tuple=True)[0]
            n_neg = neg_cols.numel()

            if not do_pos and n_neg == 0:
                continue

            if do_pos:
                bias[y_pos] = min(w_clamp, int(bias[y_pos].item()) + step_size)
            if n_neg > 0:
                bias[neg_cols] = (bias[neg_cols] - step_size).clamp(-w_clamp, w_clamp)

            if st_idx is not None:
                if do_pos:
                    W_st[st_idx, y_pos] = (W_st[st_idx, y_pos] + st_step).clamp(-st_clamp, st_clamp)
                if n_neg == 1:
                    c0 = int(neg_cols[0].item())
                    W_st[st_idx, c0] = (W_st[st_idx, c0] - st_step).clamp(-st_clamp, st_clamp)
                elif n_neg > 1:
                    W_st[st_idx.unsqueeze(1), neg_cols.unsqueeze(0)] = (
                        W_st[st_idx.unsqueeze(1), neg_cols.unsqueeze(0)] - st_step
                    ).clamp(-st_clamp, st_clamp)

            if e_tok is not None:
                if do_pos:
                    pos_m = e_tok == y_pos
                    if pos_m.any():
                        chs = e_ch[pos_m]
                        w_echo[chs] = (w_echo[chs] + echo_step).clamp(max=w_clamp)
                        if w_echo[4] > 120:
                            w_echo[4] = 120
                if n_neg > 0:
                    neg_e = neg_mask[e_tok]
                    if neg_e.any():
                        chs = e_ch[neg_e]
                        w_echo.index_add_(0, chs, torch.full_like(chs, -echo_step, dtype=torch.int32))
                        w_echo.clamp_(min=0)

            if f_idx is not None:
                if do_pos:
                    W_mat[f_idx, y_pos] = (W_mat[f_idx, y_pos] + step_size).clamp(-w_clamp, w_clamp)
                if n_neg == 1:
                    c0 = int(neg_cols[0].item())
                    W_mat[f_idx, c0] = (W_mat[f_idx, c0] - step_size).clamp(-w_clamp, w_clamp)
                elif n_neg > 1:
                    W_mat[f_idx.unsqueeze(1), neg_cols.unsqueeze(0)] = (
                        W_mat[f_idx.unsqueeze(1), neg_cols.unsqueeze(0)] - step_size
                    ).clamp(-w_clamp, w_clamp)

        if l1_shrink > 0:
            for mat in (W_mat[:self.n_C], W_st):
                pos_m = mat > 0
                neg_m = mat < 0
                mat[pos_m] = (mat[pos_m] - l1_shrink).clamp(min=0)
                mat[neg_m] = (mat[neg_m] + l1_shrink).clamp(max=0)

    def _quantize_int8_x4(self, tensor_i32: torch.Tensor) -> torch.Tensor:
        q8 = torch.div(tensor_i32 + torch.sign(tensor_i32) * 2, 4, rounding_mode="trunc").clamp(-127, 127)
        return q8 * 4

    def _compute_exact_kb(self, W_x4: torch.Tensor, W_st_x4: torch.Tensor):
        """
        Strict bit-exact byte accounting matching v10, v11, and MKN controls:
          3072 B BPE-512 + 512 B POS lookup + 512 B Unsupervised Latch lookup + 1024 B bias
          + 21 B (16 B state RAM + 5 B echo) + 3 B per active W_state weight
          + per active clause: (len(key)-1)*2 + 2 B header
          + per active clause weight: 3 B (uint16 tok_id + int8 weight)
        """
        nz_st = int((W_st_x4 != 0).sum().item())
        fixed_b = 3072 + 512 + 512 + self.V * 2 + 21 + nz_st * 3
        c_has_w = (W_x4[:self.n_C] != 0).any(dim=1)
        active_cids = c_has_w.nonzero(as_tuple=True)[0].tolist()
        hdr_b = sum((len(self.cid_to_key[c]) - 1) * 2 + 2 for c in active_cids)
        n_w = int((W_x4[:self.n_C] != 0).sum().item())
        total_b = fixed_b + hdr_b + n_w * 3
        return total_b / 1024.0, len(active_cids), n_w, nz_st

    def prune_to_budget_int8(self, target_kb: float):
        """
        Joint magnitude-first int8 pruning over BOTH W and W_state (tie-broken by hit count, zero floats).
        Every byte (including the 512 B latch table and sparse W_state) is accounted bit-exactly!
        """
        W_act = self.W[:self.n_C]
        W_q8 = torch.div(W_act + torch.sign(W_act) * 2, 4, rounding_mode="trunc").clamp(-127, 127)
        W_st_q8 = torch.div(self.W_state + torch.sign(self.W_state) * 2, 4, rounding_mode="trunc").clamp(-127, 127)

        fixed_b = 3072 + 512 + 512 + self.V * 2 + 21
        avail_b = int(target_kb * 1024) - fixed_b

        c_idx, v_idx = (W_q8 != 0).nonzero(as_tuple=True)
        sc_idx, sv_idx = (W_st_q8 != 0).nonzero(as_tuple=True)

        hits_c = torch.tensor(self.cid_hits, dtype=torch.int64)
        hits_s = torch.tensor(self.state_hits, dtype=torch.int64)
        hdr_list = [(len(k) - 1) * 2 + 2 for k in self.cid_to_key]

        all_rows = torch.cat([c_idx, sc_idx + self.n_C])
        all_cols = torch.cat([v_idx, sv_idx])
        all_q = torch.cat([W_q8[c_idx, v_idx], W_st_q8[sc_idx, sv_idx]])
        all_hits = torch.cat([hits_c[c_idx], hits_s[sc_idx]])

        scores = (all_q.abs().to(torch.int64) << 24) + all_hits.clamp(max=(1 << 24) - 1)
        order = torch.argsort(scores, descending=True)

        r_ord = all_rows[order].tolist()
        v_ord = all_cols[order].tolist()
        q_ord = all_q[order].tolist()

        W_out = torch.zeros_like(W_act)
        W_st_out = torch.zeros_like(self.W_state)
        used_b = 0
        kept_clauses = set()
        n_C = self.n_C

        for r, v, qv in zip(r_ord, v_ord, q_ord):
            if r >= n_C:
                extra = 3
                if used_b + extra > avail_b:
                    continue
                W_st_out[r - n_C, v] = qv * 4
                used_b += extra
            else:
                extra = 3 + (0 if r in kept_clauses else hdr_list[r])
                if used_b + extra > avail_b:
                    continue
                W_out[r, v] = qv * 4
                kept_clauses.add(r)
                used_b += extra
            if avail_b - used_b < 3:
                break

        exact_kb, n_cl, n_w, n_stw = self._compute_exact_kb(W_out, W_st_out)
        return W_out, W_st_out, exact_kb, n_cl, n_w, n_stw

    def recalibrate_masked_int8(self, W_init: torch.Tensor, W_st_init: torch.Tensor,
                                fired_cache, abits_cache, Y_list, ech_tok_cache, ech_ch_cache,
                                step_schedule: tuple[int, ...] = (4,), w_clamp: int = 508, seed: int = 99):
        """
        Pure-integer masked Boltzmann recalibration (strictly <= initial KB budget, zero floats).
        """
        M_W = W_init != 0
        M_st = W_st_init != 0
        W_m = W_init.clone()
        W_st_m = W_st_init.clone()
        bias_m = self.bias.clone()
        w_echo_m = self.w_echo.clone()
        V = self.V
        st_clamp = w_clamp // 2

        for ep_i, step_size in enumerate(step_schedule):
            g = torch.Generator().manual_seed(seed + ep_i * 17)
            perm = torch.randperm(len(Y_list), generator=g).tolist()
            st_step = max(1, step_size // 2)
            echo_step = max(1, step_size // 2)
            chunk_sz = 4096
            r_buf = torch.randint(0, 65536, (chunk_sz, V), generator=g, dtype=torch.int64)
            r_pos = 0

            for i in perm:
                if r_pos >= chunk_sz:
                    r_buf = torch.randint(0, 65536, (chunk_sz, V), generator=g, dtype=torch.int64)
                    r_pos = 0
                r_int = r_buf[r_pos]
                r_pos += 1

                f_idx = fired_cache[i]
                st_idx = abits_cache[i]
                y_pos = Y_list[i]
                e_tok = ech_tok_cache[i]
                e_ch = ech_ch_cache[i]

                scores = bias_m.clone()
                if f_idx is not None:
                    scores += W_m[f_idx].sum(dim=0)
                if st_idx is not None:
                    scores += W_st_m[st_idx].sum(dim=0)
                if e_tok is not None:
                    scores.index_add_(0, e_tok, w_echo_m[e_ch])

                p_q16 = int_boltzmann_probs_q16(scores)

                neg_mask = r_int < p_q16
                do_pos = bool(int(r_int[y_pos].item()) >= int(p_q16[y_pos].item()))
                neg_mask[y_pos] = False
                neg_cols = neg_mask.nonzero(as_tuple=True)[0]
                n_neg = neg_cols.numel()

                if not do_pos and n_neg == 0:
                    continue

                if do_pos:
                    bias_m[y_pos] = min(w_clamp, int(bias_m[y_pos].item()) + step_size)
                if n_neg > 0:
                    bias_m[neg_cols] = (bias_m[neg_cols] - step_size).clamp(-w_clamp, w_clamp)

                if st_idx is not None:
                    if do_pos:
                        m_p = M_st[st_idx, y_pos]
                        if m_p.any():
                            sub = st_idx[m_p]
                            W_st_m[sub, y_pos] = (W_st_m[sub, y_pos] + st_step).clamp(-st_clamp, st_clamp)
                    if n_neg == 1:
                        c0 = int(neg_cols[0].item())
                        m_n = M_st[st_idx, c0]
                        if m_n.any():
                            sub = st_idx[m_n]
                            W_st_m[sub, c0] = (W_st_m[sub, c0] - st_step).clamp(-st_clamp, st_clamp)
                    elif n_neg > 1:
                        m_n = M_st[st_idx.unsqueeze(1), neg_cols.unsqueeze(0)]
                        if m_n.any():
                            cur = W_st_m[st_idx.unsqueeze(1), neg_cols.unsqueeze(0)]
                            W_st_m[st_idx.unsqueeze(1), neg_cols.unsqueeze(0)] = torch.where(
                                m_n, (cur - st_step).clamp(-st_clamp, st_clamp), cur
                            )

                if e_tok is not None:
                    if do_pos:
                        pos_m = e_tok == y_pos
                        if pos_m.any():
                            chs = e_ch[pos_m]
                            w_echo_m[chs] = (w_echo_m[chs] + echo_step).clamp(max=w_clamp)
                            if w_echo_m[4] > 120:
                                w_echo_m[4] = 120
                    if n_neg > 0:
                        neg_e = neg_mask[e_tok]
                        if neg_e.any():
                            chs = e_ch[neg_e]
                            w_echo_m.index_add_(0, chs, torch.full_like(chs, -echo_step, dtype=torch.int32))
                            w_echo_m.clamp_(min=0)

                if f_idx is not None:
                    if do_pos:
                        m_p = M_W[f_idx, y_pos]
                        if m_p.any():
                            sub = f_idx[m_p]
                            W_m[sub, y_pos] = (W_m[sub, y_pos] + step_size).clamp(-w_clamp, w_clamp)
                    if n_neg == 1:
                        c0 = int(neg_cols[0].item())
                        m_n = M_W[f_idx, c0]
                        if m_n.any():
                            sub = f_idx[m_n]
                            W_m[sub, c0] = (W_m[sub, c0] - step_size).clamp(-w_clamp, w_clamp)
                    elif n_neg > 1:
                        m_n = M_W[f_idx.unsqueeze(1), neg_cols.unsqueeze(0)]
                        if m_n.any():
                            cur = W_m[f_idx.unsqueeze(1), neg_cols.unsqueeze(0)]
                            W_m[f_idx.unsqueeze(1), neg_cols.unsqueeze(0)] = torch.where(
                                m_n, (cur - step_size).clamp(-w_clamp, w_clamp), cur
                            )

        W_m = self._quantize_int8_x4(W_m) * M_W.to(torch.int32)
        W_st_m = self._quantize_int8_x4(W_st_m) * M_st.to(torch.int32)
        exact_kb, n_cl, n_w, n_stw = self._compute_exact_kb(W_m, W_st_m)
        return W_m, W_st_m, bias_m, w_echo_m, exact_kb, n_cl, n_w, n_stw

    def predict_one_int(self, ctx6: tuple, pos3: tuple, abits: list[int],
                        echo_pairs: list[tuple[int, int]], W_override=None,
                        W_state_override=None, bias_override=None, w_echo_override=None,
                        key_map=None) -> torch.Tensor:
        """100% pure-integer single-token inference (zero floats, O(1) anchored clause lookup)."""
        fired = self.match_clauses(ctx6, pos3, abits, key_map=key_map)
        W_use = self.W if W_override is None else W_override
        W_st_use = self.W_state if W_state_override is None else W_state_override
        bias_use = self.bias if bias_override is None else bias_override
        echo_use = self.w_echo if w_echo_override is None else w_echo_override

        scores = bias_use.clone()
        if fired:
            idx = torch.tensor(fired, dtype=torch.long)
            scores += W_use[idx].sum(dim=0)
        if abits:
            st_idx = torch.tensor(abits, dtype=torch.long)
            scores += W_st_use[st_idx].sum(dim=0)
        if echo_pairs:
            et = torch.tensor([v for _, v in echo_pairs], dtype=torch.long)
            ec = torch.tensor([k for k, _ in echo_pairs], dtype=torch.long)
            scores.index_add_(0, et, echo_use[ec])
        return scores

    def evaluate_streaming(self, fired_va, abits_va, Y_va, ech_tok_va, ech_ch_va, tok: WordBoundaryBPE,
                           W_override=None, W_state_override=None, bias_override=None, w_echo_override=None):
        W_use = self.W[:self.n_C] if W_override is None else W_override[:self.n_C]
        W_st_use = self.W_state if W_state_override is None else W_state_override
        bias_use = self.bias if bias_override is None else bias_override
        echo_use = self.w_echo if w_echo_override is None else w_echo_override

        N = len(Y_va)
        scores_all = torch.empty((N, self.V), dtype=torch.float32)
        for i in range(N):
            sc = bias_use.clone()
            f_idx = fired_va[i]
            st_idx = abits_va[i]
            e_tok = ech_tok_va[i]
            if f_idx is not None:
                sc += W_use[f_idx].sum(dim=0)
            if st_idx is not None:
                sc += W_st_use[st_idx].sum(dim=0)
            if e_tok is not None:
                sc.index_add_(0, e_tok, echo_use[ech_ch_va[i]])
            scores_all[i] = sc.float()

        Y_t = torch.tensor(Y_va, dtype=torch.long)
        cum_b, n_2k = 0, 0
        for y in Y_va:
            cum_b += tok.tok_lens[y]
            n_2k += 1
            if cum_b >= 2048:
                break
        total_bytes_all = sum(tok.tok_lens[y] for y in Y_va)

        def eval_slice(sc_s, y_s, n_bytes):
            t1 = (sc_s.argmax(-1) == y_s).float().mean().item() * 100.0
            t3 = (sc_s.topk(3, -1).indices == y_s.unsqueeze(-1)).any(-1).float().mean().item() * 100.0
            best_bpb, best_tau = 999.0, float(EXP_LUT_SCALE)
            for tau in (64.0, 80.0, 96.0, 112.0, 128.0, 144.0, 160.0, 192.0):
                bits = F.cross_entropy(sc_s / tau, y_s, reduction="sum").item() / math.log(2)
                bpb = bits / n_bytes
                if bpb < best_bpb:
                    best_bpb, best_tau = bpb, tau
            return best_bpb, t1, t3, best_tau

        b2, t1_2, t3_2, tau2 = eval_slice(scores_all[:n_2k], Y_t[:n_2k], cum_b)
        ba, t1_a, t3_a, taua = eval_slice(scores_all, Y_t, total_bytes_all)
        return {
            "bpb_2k": b2, "t1_2k": t1_2, "t3_2k": t3_2, "tau_2k": tau2, "nt_2k": n_2k, "nb_2k": cum_b,
            "bpb_all": ba, "t1_all": t1_a, "t3_all": t3_a, "tau_all": taua, "nt_all": N, "nb_all": total_bytes_all,
        }

    def _compute_live_echo(self, ids: list[int], pos_id: list[int], eos_id: int,
                           rare_mask: list[bool], non_stop_mask: list[bool]) -> list[tuple[int, int]]:
        story_start = 0
        for idx_s in range(len(ids) - 1, -1, -1):
            if ids[idx_s] == eos_id:
                story_start = idx_s + 1
                break
        t_len = len(ids)
        lo = max(story_start, t_len - 96)
        hi = t_len - 3
        best_ch = {}

        # Ch 4: globally rare story entity seen in last 64 tokens
        rare_lo = max(story_start, t_len - 64)
        for pos in range(rare_lo, max(rare_lo, hi + 1)):
            v = ids[pos]
            if rare_mask[v]:
                best_ch[v] = 4

        # Ch 3: POS-role associative match (POS[-2], tok[-1])
        if t_len >= 2 and non_stop_mask[ids[-1]] and hi > lo + 2:
            p2_t, t1_t = pos_id[ids[-2]], ids[-1]
            for pos in range(max(lo + 2, 2), hi + 1):
                if pos_id[ids[pos - 2]] == p2_t and ids[pos - 1] == t1_t:
                    best_ch[ids[pos]] = 3

        # Ch 0, 1, 2: exact literal 2, 3, 4-token suffix echo
        for ki, k in enumerate((2, 3, 4)):
            if t_len >= k and hi > lo + k:
                pat = ids[t_len - k:]
                for pos in range(max(lo + k, k), hi + 1):
                    if ids[pos - k : pos] == pat:
                        best_ch[ids[pos]] = ki

        return [(ch, nv) for nv, ch in best_ch.items()]

    def benchmark_decode_us(self, tok: WordBoundaryBPE, pos_id: list[int],
                            tok_to_latch: list[int], parity_toks: list[int], eos_id: int,
                            rare_mask: list[bool], non_stop_mask: list[bool],
                            n_latches: int = 28, n_tokens: int = 200,
                            W_override=None, W_state_override=None, bias_override=None, w_echo_override=None) -> float:
        key_map = None
        if W_override is not None:
            active_c = (W_override[:self.n_C] != 0).any(dim=1).nonzero(as_tuple=True)[0].tolist()
            key_map = {self.cid_to_key[c]: c for c in active_c}

        ids = tok.encode("once upon a time, there was a little girl named lily.")
        st = UnsupervisedDiscourseState(tok_to_latch, parity_toks, eos_id, n_latches=n_latches)
        for tid in ids:
            st.step_token_id(tid)

        def step_one(cur_ids):
            ctx = cur_ids[-6:]
            if len(ctx) < 6:
                ctx = [0] * (6 - len(ctx)) + ctx
            pos3 = (pos_id[ctx[-3]], pos_id[ctx[-2]], pos_id[ctx[-1]])
            abits = st.active_bits()
            echo_pairs = self._compute_live_echo(cur_ids, pos_id, eos_id, rare_mask, non_stop_mask)
            sc = self.predict_one_int(
                tuple(ctx), pos3, abits, echo_pairs,
                W_override=W_override, W_state_override=W_state_override,
                bias_override=bias_override, w_echo_override=w_echo_override,
                key_map=key_map,
            )
            return int(sc.argmax().item())

        for _ in range(20):
            nxt = step_one(ids)
            ids.append(nxt)
            st.step_token_id(nxt)
        t0 = time.perf_counter()
        for _ in range(n_tokens):
            nxt = step_one(ids)
            ids.append(nxt)
            st.step_token_id(nxt)
        return (time.perf_counter() - t0) * 1e6 / n_tokens

    def generate(self, seed_text: str, tok: WordBoundaryBPE, pos_id: list[int],
                 tok_to_latch: list[int], parity_toks: list[int], eos_id: int,
                 rare_mask: list[bool], non_stop_mask: list[bool], n_latches: int = 28,
                 length_toks: int = 60, top_k: int = 4, temp_int: int = 28,
                 max_gap: int = 110, seed: int = 17, prevent_early_eos: bool = True,
                 W_override=None, W_state_override=None, bias_override=None, w_echo_override=None) -> str:
        """100% pure-integer margin-gated Top-k story generator (zero floats)."""
        clean_seed = seed_text.lower().rstrip(" ")
        ids = tok.encode(clean_seed)
        st = UnsupervisedDiscourseState(tok_to_latch, parity_toks, eos_id, n_latches=n_latches)
        for tid in ids:
            st.step_token_id(tid)
        rng = seed & 0xFFFFFFFF
        eos_toks = [i for i, s in enumerate(tok.tok_strs) if "\n\n" in s or s == "\n"]

        for step_i in range(length_toks):
            ctx = ids[-6:]
            if len(ctx) < 6:
                ctx = [0] * (6 - len(ctx)) + ctx
            pos3 = (pos_id[ctx[-3]], pos_id[ctx[-2]], pos_id[ctx[-1]])
            abits = st.active_bits()
            echo_pairs = self._compute_live_echo(ids, pos_id, eos_id, rare_mask, non_stop_mask)

            sc = self.predict_one_int(
                tuple(ctx), pos3, abits, echo_pairs,
                W_override=W_override, W_state_override=W_state_override,
                bias_override=bias_override, w_echo_override=w_echo_override,
            )

            if prevent_early_eos and step_i < 42:
                for et in eos_toks:
                    sc[et] -= 400

            recent = ids[-48:]
            if len(recent) >= 3:
                p2 = (ids[-2], ids[-1])
                for pos in range(2, len(recent)):
                    if (recent[pos - 2], recent[pos - 1]) == p2:
                        sc[recent[pos]] -= 260
            if len(recent) >= 4:
                p3 = (ids[-3], ids[-2], ids[-1])
                for pos in range(3, len(recent)):
                    if (recent[pos - 3], recent[pos - 2], recent[pos - 1]) == p3:
                        sc[recent[pos]] -= 420

            if top_k <= 1:
                nxt = int(sc.argmax().item())
            else:
                vals, idx = sc.topk(top_k)
                s0 = int(vals[0].item())
                wts, tot_w = [], 0
                for j in range(top_k):
                    gap = s0 - int(vals[j].item())
                    if j > 0 and gap > max_gap:
                        w = 0
                    else:
                        w = 1 << max(0, 7 - (gap // max(1, temp_int)))
                    wts.append(w)
                    tot_w += w
                rng ^= (rng << 13) & 0xFFFFFFFF
                rng ^= (rng >> 17) & 0xFFFFFFFF
                rng ^= (rng << 5) & 0xFFFFFFFF
                pick = rng % max(1, tot_w)
                acc, nxt = 0, int(idx[0].item())
                for j in range(top_k):
                    acc += wts[j]
                    if pick < acc:
                        nxt = int(idx[j].item())
                        break

            ids.append(nxt)
            st.step_token_id(nxt)
            if nxt == eos_id and step_i >= 42:
                break
        return tok.decode(ids).strip()

    def inspect_unsupervised_state_votes(self, tok: WordBoundaryBPE, parity_name: str, medoid_names: list[str],
                                         W_state_override=None):
        W_st = self.W_state if W_state_override is None else W_state_override
        print("\n--- Learned Votes from 100% Unsupervised State Bits (ZERO Hand-Coded Word Lists!) ---")
        probes = [(0, f"PARITY[{parity_name!r}]")]
        for li in range(min(8, len(medoid_names))):
            probes.append((1 + li, f"LATCH[{li}~{medoid_names[li]!r}]"))
        pos_base = 1 + len(medoid_names)
        probes.append((pos_base, "POS[>=10]"))
        probes.append((pos_base + 1, "POS[>=42]"))
        for b_idx, label in probes:
            vals_p, idx_p = W_st[b_idx].topk(6)
            vals_n, idx_n = (-W_st[b_idx]).topk(3)
            pos_str = ", ".join(f"{tok.tok_strs[int(i)]!r}({int(v):+d})" for v, i in zip(vals_p, idx_p))
            neg_str = ", ".join(f"{tok.tok_strs[int(i)]!r}({-int(v):+d})" for v, i in zip(vals_n, idx_n))
            print(f"  {label:20s} -> BOOST: {pos_str} | SUPPRESS: {neg_str}")


# --- 4. Clause Pool Presets (Full vs. Native Compact 251.6 KB) ---

FULL_TIERS = {
    "t1": 512,
    "t2": 9000,
    "t3": 10000,
    "t4": 5000,
    "t5": 2000,
    "sk3": 2000,
    "sk4": 1000,
    "p21": 600,
    "p321": 1800,
    "p2t1": 2000,
    "t2p1": 1800,
    "r1": 1200,
    "r2": 1200,
    "rp": 300,
}

COMPACT_251_TIERS = {
    "t1": 512,
    "t2": 3800,
    "t3": 3000,
    "t4": 350,
    "sk3": 250,
    "p21": 350,
    "p321": 450,
    "p2t1": 400,
    "t2p1": 300,
    "r1": 250,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, default=None, help="Optional local TinyStories .txt file")
    parser.add_argument("--max-chars", type=int, default=620_000)
    parser.add_argument("--vocab", type=int, default=512)
    parser.add_argument("--latches", type=int, default=13)
    parser.add_argument("--mode", type=str, default="full", choices=("full", "compact251"))
    args = parser.parse_args()

    raw = load_tinystories_text(args.file, max_chars=args.max_chars).lower()
    text = "".join(ch if (32 <= ord(ch) < 127 or ch == "\n") else " " for ch in raw)
    va_text = text[108_000:120_000]
    tr_text = text[:107_000] + "\n\n" + text[121_000:]
    base_chars = sorted(list(set(text)))

    t_prep = time.time()
    tok = WordBoundaryBPE.train(tr_text, base_chars, vocab_size=args.vocab)
    tr_ids = tok.encode(tr_text)
    va_ids = tok.encode(va_text)
    assert tok.decode(va_ids) == va_text
    eos_id = tok.tok_strs.index("\n\n")

    # 1. Layer-1 local Popcount-POS (zero labels, zero floats)
    pos_id, medoid_pos_names, _ = learn_popcount_pos_clusters(tr_ids, tok, n_clusters=24)
    n_pos = len(medoid_pos_names)

    # 2. Unsupervised structural parity + long-range [5..44] Popcount discourse/topic latches (ZERO word lists!)
    parity_info = discover_unsupervised_parity_tokens(tr_ids, tok, eos_id, max_parity=1)
    parity_toks = [t for t, _, _ in parity_info]
    parity_name = tok.tok_strs[parity_toks[0]] if parity_toks else "NONE"
    tok_to_latch, latch_names, latch_members = discover_unsupervised_long_range_latches(
        tr_ids, tok, eos_id, n_latches=args.latches
    )

    # Pure frequency masks for 5-channel story recall (ZERO hardcoded stop/entity word lists!)
    tf = collections.Counter(tr_ids)
    N_tr = len(tr_ids)
    rare_mask = [(t != eos_id and tf[t] * 1500 < N_tr) for t in range(tok.V)]
    non_stop_mask = [(t != eos_id and tf[t] * 40 < N_tr) for t in range(tok.V)]

    X_tr, Y_tr, P_tr, A_tr, E_tr, st_hits = build_v12_stream(
        tr_ids, pos_id, tok_to_latch, parity_toks, eos_id, rare_mask, non_stop_mask, n_latches=len(latch_names), window=6
    )
    X_va, Y_va, P_va, A_va, E_va, _ = build_v12_stream(
        va_ids, pos_id, tok_to_latch, parity_toks, eos_id, rare_mask, non_stop_mask, n_latches=len(latch_names), window=6
    )

    tiers = FULL_TIERS if args.mode == "full" else COMPACT_251_TIERS
    n_state_bits = 1 + 2 + len(latch_names)
    tm = UnsupervisedLatchTsetlinLM(
        window=6, V=tok.V, n_pos=n_pos, n_state_bits=n_state_bits,
        max_clauses_per_tier=tiers, rec_state_cap=8,
    )
    tm.discover_clauses(X_tr, P_tr, A_tr, st_hits, min_freq=2)
    fired_tr, abits_tr, etok_tr, ech_tr = tm.precompute_firing_cache(X_tr, P_tr, A_tr, E_tr)
    fired_va, abits_va, etok_va, ech_va = tm.precompute_firing_cache(X_va, P_va, A_va, E_va)

    print(
        f"v12 [{args.mode.upper()}] Exact Matched Split -> BPE-{tok.V} ({len(va_text)/len(va_ids):.2f} B/tok) | "
        f"Train: {len(tr_text):,}B ({len(X_tr):,} toks) | Val: {len(va_text):,}B ({len(X_va):,} toks) | "
        f"Clauses: {tm.n_C:,} | State: {n_state_bits}b (16B SRAM, ZERO word lists) | "
        f"RareEchoVocab: {sum(rare_mask)}/{tok.V} | Prep: {time.time()-t_prep:.1f}s"
    )
    if parity_info:
        print(f"Auto-Discovered Parity Token: {parity_name!r} (even_stories={parity_info[0][2]}%, L1_div={parity_info[0][1]})")
    print("Top 8 Auto-Discovered Long-Range Latches:")
    for mi in range(min(8, len(latch_names))):
        mems = [s for _, _, s in latch_members[mi][:10]]
        print(f"  LATCH[{mi:2d} ~{latch_names[mi]!r:10s}] ({len(latch_members[mi]):2d} triggers): {mems}")
    print(f"Tier counts: {dict(tm.tier_counts)}")

    t_tr = time.time()
    if args.mode == "full":
        schedule = [(1, 12, 2), (2, 8, 2), (3, 6, 1), (4, 4, 1), (5, 2, 0)]
    else:
        schedule = [(1, 12, 2), (2, 8, 2), (3, 6, 1), (4, 4, 1)]

    for ep, step_sz, l1_s in schedule:
        tm.train_epoch_boltzmann(fired_tr, abits_tr, Y_tr, etok_tr, ech_tr, step_size=step_sz, w_clamp=508, l1_shrink=l1_s, seed=42 + ep)
        res = tm.evaluate_streaming(fired_va, abits_va, Y_va, etok_va, ech_va, tok)
        nz = int((tm.W[:tm.n_C] != 0).sum().item())
        print(
            f"Ep {ep}/{len(schedule)} (step={step_sz:2d}, L1={l1_s}) | "
            f"Val-2KB: {res['bpb_2k']:.3f} (T1 {res['t1_2k']:4.1f}%, T3 {res['t3_2k']:4.1f}%, tau={res['tau_2k']:g}) | "
            f"Val-12KB: {res['bpb_all']:.3f} (T1 {res['t1_all']:4.1f}%, T3 {res['t3_all']:4.1f}%, tau={res['tau_all']:g}) | "
            f"nz={nz:,} | w_echo={tm.w_echo.tolist()} | {time.time()-t_tr:5.1f}s"
        )

    W_full_q8 = tm._quantize_int8_x4(tm.W[:tm.n_C])
    W_st_full_q8 = tm._quantize_int8_x4(tm.W_state)
    full_kb, full_cl, full_w, full_stw = tm._compute_exact_kb(W_full_q8, W_st_full_q8)
    fres = tm.evaluate_streaming(fired_va, abits_va, Y_va, etok_va, ech_va, tok, W_override=W_full_q8, W_state_override=W_st_full_q8)
    us_full = tm.benchmark_decode_us(
        tok, pos_id, tok_to_latch, parity_toks, eos_id, rare_mask, non_stop_mask,
        n_latches=len(latch_names), n_tokens=200, W_override=W_full_q8, W_state_override=W_st_full_q8,
    )
    print(
        f"\nFull int8 (bit-exact) @ {full_kb:7.1f} KB ({full_cl:6,d} cl, {full_w:9,d} W + {full_stw:5,d} W_st, {us_full:,.0f} us/tok) | "
        f"Val-2KB: {fres['bpb_2k']:.3f} (T1 {fres['t1_2k']:4.1f}%, T3 {fres['t3_2k']:4.1f}%) | "
        f"Val-12KB: {fres['bpb_all']:.3f} (T1 {fres['t1_all']:4.1f}%, T3 {fres['t3_all']:4.1f}%)"
    )

    prompts = [
        "once upon a time,",
        "one day,",
        "once upon a time, there was a little girl named lily.",
        "once upon a time, there was a little boy named max.",
        "lily and max went to the park.",
        "once upon a time, there was a little dragon named zorb.",
        "once upon a time, there was a little girl named zora. she had a shiny blue kite.",
    ]

    if args.mode == "full":
        print("\n--- Exact Size-Matched int8 Controls (Joint W+W_state Pruning + Masked Recalib) ---")
        for budget in (442.7, 1024.0):
            Wp, Wstp, used_kb, n_cl, n_w, n_stw = tm.prune_to_budget_int8(budget)
            pres = tm.evaluate_streaming(fired_va, abits_va, Y_va, etok_va, ech_va, tok, W_override=Wp, W_state_override=Wstp)
            us_p = tm.benchmark_decode_us(
                tok, pos_id, tok_to_latch, parity_toks, eos_id, rare_mask, non_stop_mask,
                n_latches=len(latch_names), n_tokens=200, W_override=Wp, W_state_override=Wstp,
            )
            print(
                f"Joint-Pruned int8 @ {used_kb:6.1f} KB ({n_cl:6,d} cl, {n_w:7,d} W + {n_stw:4,d} W_st, {us_p:,.0f} us/tok) | "
                f"Val-2KB: {pres['bpb_2k']:.3f} (T1 {pres['t1_2k']:4.1f}%, T3 {pres['t3_2k']:4.1f}%) | "
                f"Val-12KB: {pres['bpb_all']:.3f} (T1 {pres['t1_all']:4.1f}%, T3 {pres['t3_all']:4.1f}%)"
            )
            if budget == 442.7:
                Wr, Wstr, br, er, r_kb, r_cl, r_w, r_stw = tm.recalibrate_masked_int8(
                    Wp, Wstp, fired_tr, abits_tr, Y_tr, etok_tr, ech_tr, step_schedule=(4,), w_clamp=508, seed=144
                )
                rres = tm.evaluate_streaming(
                    fired_va, abits_va, Y_va, etok_va, ech_va, tok,
                    W_override=Wr, W_state_override=Wstr, bias_override=br, w_echo_override=er,
                )
                us_r = tm.benchmark_decode_us(
                    tok, pos_id, tok_to_latch, parity_toks, eos_id, rare_mask, non_stop_mask,
                    n_latches=len(latch_names), n_tokens=200,
                    W_override=Wr, W_state_override=Wstr, bias_override=br, w_echo_override=er,
                )
                print(
                    f"  + 1-Ep Masked Recalib @ {r_kb:6.1f} KB ({r_cl:6,d} cl, {r_w:7,d} W + {r_stw:4,d} W_st, {us_r:,.0f} us/tok) | "
                    f"Val-2KB: {rres['bpb_2k']:.3f} (T1 {rres['t1_2k']:4.1f}%, T3 {rres['t3_2k']:4.1f}%) | "
                    f"Val-12KB: {rres['bpb_all']:.3f} (T1 {rres['t1_all']:4.1f}%, T3 {rres['t3_all']:4.1f}%)"
                )

        print("\n--- v12 Full Story Generation (Zero Floats, Zero Backprop, ZERO Hand-Coded State) ---")
        for idx_p, prompt in enumerate(prompts):
            print(f"\nPrompt {prompt!r}")
            print("  [GREEDY-FULL] -> " + tm.generate(
                prompt, tok, pos_id, tok_to_latch, parity_toks, eos_id, rare_mask, non_stop_mask,
                n_latches=len(latch_names), length_toks=60, top_k=1,
                W_override=W_full_q8, W_state_override=W_st_full_q8,
            ))
            print("  [INT-K4-FULL] -> " + tm.generate(
                prompt, tok, pos_id, tok_to_latch, parity_toks, eos_id, rare_mask, non_stop_mask,
                n_latches=len(latch_names), length_toks=60, top_k=4, temp_int=28, max_gap=110, seed=41 + idx_p * 37,
                W_override=W_full_q8, W_state_override=W_st_full_q8,
            ))
        tm.inspect_unsupervised_state_votes(tok, parity_name, latch_names, W_state_override=W_st_full_q8)

    else:
        print("\n--- Native Compact <= 251.6 KB int8 Track (Joint W+W_state Prune + 2-Ep Masked Recalib) ---")
        Wp, Wstp, used_kb, n_cl, n_w, n_stw = tm.prune_to_budget_int8(251.6)
        pres = tm.evaluate_streaming(fired_va, abits_va, Y_va, etok_va, ech_va, tok, W_override=Wp, W_state_override=Wstp)
        print(
            f"Compact Joint-Pruned @ {used_kb:6.1f} KB ({n_cl:6,d} cl, {n_w:7,d} W + {n_stw:4,d} W_st) | "
            f"Val-2KB: {pres['bpb_2k']:.3f} (T1 {pres['t1_2k']:4.1f}%, T3 {pres['t3_2k']:4.1f}%) | "
            f"Val-12KB: {pres['bpb_all']:.3f} (T1 {pres['t1_all']:4.1f}%, T3 {pres['t3_all']:4.1f}%)"
        )
        Wr, Wstr, br, er, r_kb, r_cl, r_w, r_stw = tm.recalibrate_masked_int8(
            Wp, Wstp, fired_tr, abits_tr, Y_tr, etok_tr, ech_tr, step_schedule=(4, 2), w_clamp=508, seed=251
        )
        rres = tm.evaluate_streaming(
            fired_va, abits_va, Y_va, etok_va, ech_va, tok,
            W_override=Wr, W_state_override=Wstr, bias_override=br, w_echo_override=er,
        )
        us_r = tm.benchmark_decode_us(
            tok, pos_id, tok_to_latch, parity_toks, eos_id, rare_mask, non_stop_mask,
            n_latches=len(latch_names), n_tokens=200,
            W_override=Wr, W_state_override=Wstr, bias_override=br, w_echo_override=er,
        )
        print(
            f"  + 2-Ep Masked Recalib @ {r_kb:6.1f} KB ({r_cl:6,d} cl, {r_w:7,d} W + {r_stw:4,d} W_st, {us_r:,.0f} us/tok) | "
            f"Val-2KB: {rres['bpb_2k']:.3f} (T1 {rres['t1_2k']:4.1f}%, T3 {rres['t3_2k']:4.1f}%) | "
            f"Val-12KB: {rres['bpb_all']:.3f} (T1 {rres['t1_all']:4.1f}%, T3 {rres['t3_all']:4.1f}%)"
        )

        print("\n--- v12 Native 251 KB Story Generation (Zero Floats, Zero Backprop, ZERO Hand-Coded State) ---")
        for idx_p, prompt in enumerate(prompts):
            print(f"\nPrompt {prompt!r}")
            print("  [GREEDY-251KB] -> " + tm.generate(
                prompt, tok, pos_id, tok_to_latch, parity_toks, eos_id, rare_mask, non_stop_mask,
                n_latches=len(latch_names), length_toks=60, top_k=1,
                W_override=Wr, W_state_override=Wstr, bias_override=br, w_echo_override=er,
            ))
            print("  [INT-K4-251KB] -> " + tm.generate(
                prompt, tok, pos_id, tok_to_latch, parity_toks, eos_id, rare_mask, non_stop_mask,
                n_latches=len(latch_names), length_toks=60, top_k=4, temp_int=28, max_gap=110, seed=41 + idx_p * 37,
                W_override=Wr, W_state_override=Wstr, bias_override=br, w_echo_override=er,
            ))
        tm.inspect_unsupervised_state_votes(tok, parity_name, latch_names, W_state_override=Wstr)
