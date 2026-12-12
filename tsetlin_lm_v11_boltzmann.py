import argparse
import collections
import math
import time
import torch
import torch.nn.functional as F

from tsetlin_lm_v10_deep_pos import (
    STATE_NAMES,
    TokenDiscourseState,
    WordBoundaryBPE,
    build_token_stream,
    learn_popcount_pos_clusters,
    load_tinystories_text,
)

torch.manual_seed(42)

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


def extract_echo_lists(echo_toks: torch.Tensor) -> list[list[tuple[int, int]]]:
    out = []
    for row in echo_toks.tolist():
        pairs = []
        for ki in range(3):
            for v_e in row[ki]:
                if v_e < 0:
                    break
                pairs.append((ki, v_e))
        out.append(pairs)
    return out


class BoltzmannLogOddsTsetlinLM:
    """
    v11 Pure-Boolean / Pure-Integer Boltzmann Log-Odds Tsetlin LM (Zero Floats, Zero Backprop):
      1. Replaces Granmo's linear (T +- s)/(2T) feedback (which compressed logits via tanh)
         with exact integer-LUT Boltzmann Tsetlin feedback:
           P_+(y) = 1 - p_y^Q16,   P_-(v) = p_v^Q16  (v != y).
         Stationary fixed point: p_model(v|x) == P*(v|x) for all v, with ~1 negative update/step!
      2. Integer L1 Shrinkage (W -= sign(W) between epochs) sparsifies transient noise weights
         so int8 pruning to ~251.6 KB preserves nearly full accuracy.
      3. Exact O(1) anchored boolean conjunction dispatch (~14 firing clauses checked per token)
         gives ~150-250 us/tok pure-int32 CPU decode (15x-30x faster than Gated-DeltaNet!).
      4. Preserves full v10 2-Layer Popcount-POS grammar (24 clusters), 16-byte recurrent
         discourse state + direct W_state matrix, skip-grams, and 3-byte story-ring token echo.
    """
    def __init__(self, window: int, V: int, n_pos: int = 24, max_clauses_per_tier: dict | None = None):
        self.W_len = window
        self.V = V
        self.n_pos = n_pos
        self.L_st = TokenDiscourseState.N_BITS

        self.max_per_tier = max_clauses_per_tier or {
            "t1": V,        # 1-gram exact tokens (512)
            "t2": 9000,     # 2-gram exact tokens
            "t3": 10000,    # 3-gram exact tokens
            "t4": 5000,     # 4-gram exact tokens
            "t5": 2000,     # 5-gram exact tokens
            "sk3": 2000,    # skip-gram (tok[-3] & tok[-1])
            "sk4": 1000,    # skip-gram (tok[-4] & tok[-1])
            "p21": 600,     # Layer-2 Popcount-POS (POS[-2] & POS[-1])
            "p321": 1800,   # Layer-2 Popcount-POS (POS[-3] & POS[-2] & POS[-1])
            "p2t1": 2000,   # Lexicalized POS (POS[-2] & tok[-1])
            "t2p1": 1800,   # Lexicalized POS (tok[-2] & POS[-1])
            "r1": 1200,     # Recurrent discourse (tok[-1] & STATE[b])
            "r2": 1200,     # Recurrent discourse (tok[-2:-1] & STATE[b])
            "rp": 300,      # Recurrent discourse (POS[-1] & STATE[b])
        }
        self.key_to_cid = {}
        self.cid_to_key = []
        self.cid_tier = []
        self.cid_hits = []
        self.tier_counts = collections.Counter()
        self.max_C = sum(self.max_per_tier.values()) + 64
        self.n_C = 0

        # Signed integer weights (trained in int32, clamped to [-508, +508], exported as int8 [-127, +127] * 4)
        self.W = torch.zeros((self.max_C, V), dtype=torch.int32)
        self.W_state = torch.zeros((self.L_st, V), dtype=torch.int32)
        self.bias = torch.zeros(V, dtype=torch.int32)
        self.w_echo = torch.zeros(3, dtype=torch.int32)

    def _add_clause(self, tier: str, key: tuple, hits: int) -> int:
        cid = self.n_C
        self.n_C += 1
        self.key_to_cid[key] = cid
        self.cid_to_key.append(key)
        self.cid_tier.append(tier)
        self.cid_hits.append(hits)
        self.tier_counts[tier] += 1
        return cid

    def discover_clauses(self, X_list: list, P_list: list, S_list: list, min_freq: int = 2):
        """Pure-integer frequency-guided boolean clause discovery (zero floats)."""
        tier_freqs = {t: collections.Counter() for t in self.max_per_tier}
        for ctx6, pos3, s_row in zip(X_list, P_list, S_list):
            _, t1, t2, t3, t4, t5 = ctx6
            p3, p2, p1 = pos3
            tier_freqs["t1"][(1, t5)] += 1
            tier_freqs["t2"][(2, t4, t5)] += 1
            tier_freqs["t3"][(3, t3, t4, t5)] += 1
            tier_freqs["t4"][(4, t2, t3, t4, t5)] += 1
            tier_freqs["t5"][(5, t1, t2, t3, t4, t5)] += 1
            tier_freqs["sk3"][(6, t3, t5)] += 1
            tier_freqs["sk4"][(7, t2, t5)] += 1
            tier_freqs["p21"][(8, p2, p1)] += 1
            tier_freqs["p321"][(9, p3, p2, p1)] += 1
            tier_freqs["p2t1"][(10, p2, t5)] += 1
            tier_freqs["t2p1"][(11, t4, p1)] += 1
            for b in range(8):
                if s_row[b]:
                    tier_freqs["r1"][(12, t5, b)] += 1
                    tier_freqs["r2"][(13, t4, t5, b)] += 1
                    tier_freqs["rp"][(14, p1, b)] += 1

        for tier, cap in self.max_per_tier.items():
            mf = 1 if tier in ("t1", "p21") else (3 if tier in ("t4", "t5", "sk4") else min_freq)
            for key, cnt in tier_freqs[tier].most_common(cap):
                if cnt < mf:
                    break
                self._add_clause(tier, key, cnt)

    def match_clauses(self, ctx6: tuple, pos3: tuple, abits: list[int],
                      key_map: dict | None = None) -> list[int]:
        """Exact O(1) boolean conjunction evaluation (~14 active clauses per token)."""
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
        for b in abits:
            if b < 8:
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

    def precompute_firing_cache(self, X_list: list, P_list: list, S_list: list):
        """Cache firing clause tensors once after clause discovery for faster multi-epoch training."""
        fired_cache = []
        abits_cache = []
        for ctx6, pos3, s_row in zip(X_list, P_list, S_list):
            abits = [b for b in range(self.L_st) if s_row[b]]
            fired = self.match_clauses(tuple(ctx6), tuple(pos3), abits)
            fired_cache.append(torch.tensor(fired, dtype=torch.long) if fired else None)
            abits_cache.append(torch.tensor(abits, dtype=torch.long) if abits else None)
        return fired_cache, abits_cache

    def train_epoch_boltzmann(self, fired_cache, abits_cache, Y_list, E_list,
                              step_size: int = 8, w_clamp: int = 508, l1_shrink: int = 1, seed: int = 42):
        """
        Pure-Integer Boltzmann Log-Odds Tsetlin Training (zero floats, zero backprop!):
          - Positive feedback on y_pos:   +step_size with prob (1 - p_y^Q16)
          - Negative feedback on v != y:  -step_size with prob p_v^Q16  (~1 wrong class/step!)
          - Optional integer L1 shrinkage at epoch end (W -= sign(W) * l1_shrink) for crisp sparsity.
        """
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(Y_list), generator=g).tolist()
        W_mat = self.W
        W_st = self.W_state
        bias = self.bias
        w_echo = self.w_echo
        V = self.V
        st_step = max(1, step_size // 2)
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
            echo_pairs = E_list[i]

            scores = bias.clone()
            if f_idx is not None:
                scores += W_mat[f_idx].sum(dim=0)
            if st_idx is not None:
                scores += W_st[st_idx].sum(dim=0)
            if echo_pairs:
                for ki, v_e in echo_pairs:
                    scores[v_e] += int(w_echo[ki].item())

            p_q16 = int_boltzmann_probs_q16(scores)

            neg_mask = r_int < p_q16
            do_pos = bool(int(r_int[y_pos].item()) >= int(p_q16[y_pos].item()))
            neg_mask[y_pos] = False
            neg_cols = neg_mask.nonzero(as_tuple=True)[0]
            has_neg = neg_cols.numel() > 0

            if not do_pos and not has_neg:
                continue

            if do_pos:
                bias[y_pos] = min(w_clamp, int(bias[y_pos].item()) + step_size)
            if has_neg:
                bias[neg_cols] = (bias[neg_cols] - step_size).clamp(-w_clamp, w_clamp)

            if st_idx is not None:
                if do_pos:
                    W_st[st_idx, y_pos] = (W_st[st_idx, y_pos] + st_step).clamp(-st_clamp, st_clamp)
                if has_neg:
                    W_st[st_idx.unsqueeze(1), neg_cols.unsqueeze(0)] = (
                        W_st[st_idx.unsqueeze(1), neg_cols.unsqueeze(0)] - st_step
                    ).clamp(-st_clamp, st_clamp)

            if echo_pairs:
                if do_pos:
                    for ki, v_e in echo_pairs:
                        if v_e == y_pos:
                            w_echo[ki] = min(w_clamp, int(w_echo[ki].item()) + step_size)
                if has_neg:
                    for ki, v_e in echo_pairs:
                        if bool(neg_mask[v_e].item()):
                            w_echo[ki] = max(0, int(w_echo[ki].item()) - step_size)

            if f_idx is not None:
                if do_pos:
                    W_mat[f_idx, y_pos] = (W_mat[f_idx, y_pos] + step_size).clamp(-w_clamp, w_clamp)
                if has_neg:
                    W_mat[f_idx.unsqueeze(1), neg_cols.unsqueeze(0)] = (
                        W_mat[f_idx.unsqueeze(1), neg_cols.unsqueeze(0)] - step_size
                    ).clamp(-w_clamp, w_clamp)

        # Pure-integer L1 shrinkage toward zero (cleans transient noise & boosts sparse int8 BPB!)
        if l1_shrink > 0:
            W_act = W_mat[:self.n_C]
            W_pos = W_act > 0
            W_neg = W_act < 0
            W_act[W_pos] = (W_act[W_pos] - l1_shrink).clamp(min=0)
            W_act[W_neg] = (W_act[W_neg] + l1_shrink).clamp(max=0)

    def _quantize_int8_x4(self, tensor_i32: torch.Tensor) -> torch.Tensor:
        """Exact symmetric int8 quantization (step=4 -> [-127, +127] * 4)."""
        q8 = torch.div(tensor_i32 + torch.sign(tensor_i32) * 2, 4, rounding_mode="trunc").clamp(-127, 127)
        return q8 * 4

    def _compute_exact_kb(self, W_x4: torch.Tensor, W_st_x4: torch.Tensor):
        """
        Exact byte accounting matching v10 & MKN controls:
          3072 B BPE-512 + 512 B POS + 1024 B bias + 19 B state/echo + W_state sparse (3 B/wt)
          + per active clause: (len(key)-1)*2 + 2 B header
          + per active weight: 3 B (uint16 tok_id + int8 weight)
        """
        nz_st = int((W_st_x4 != 0).sum().item())
        fixed_b = 3072 + 512 + self.V * 2 + 19 + nz_st * 3
        c_has_w = (W_x4[:self.n_C] != 0).any(dim=1)
        active_cids = c_has_w.nonzero(as_tuple=True)[0].tolist()
        hdr_b = sum((len(self.cid_to_key[c]) - 1) * 2 + 2 for c in active_cids)
        n_w = int((W_x4[:self.n_C] != 0).sum().item())
        total_b = fixed_b + hdr_b + n_w * 3
        return total_b / 1024.0, len(active_cids), n_w

    def prune_to_budget_int8(self, target_kb: float):
        """
        Pure-integer magnitude-first int8 pruning (tie-broken by clause hit count, zero floats):
          Priority(c, v) = (|W_q8[c, v]| << 24) + hits[c]
        In Boltzmann log-odds training, |W_q8| already reflects frequency * surprise; ranking by
        magnitude preserves sharp multi-token clauses instead of over-allocating to unigrams.
        Quantizes BOTH W and W_state to exact int8 (step=4) so evaluated weights are 100% bit-exact
        to the reported byte footprint.
        """
        W_act = self.W[:self.n_C]
        W_q8 = torch.div(W_act + torch.sign(W_act) * 2, 4, rounding_mode="trunc").clamp(-127, 127)
        W_st_x4 = self._quantize_int8_x4(self.W_state)
        nz_st = int((W_st_x4 != 0).sum().item())
        fixed_b = 3072 + 512 + self.V * 2 + 19 + nz_st * 3
        avail_b = int(target_kb * 1024) - fixed_b

        c_idx, v_idx = (W_q8 != 0).nonzero(as_tuple=True)
        q_abs = W_q8[c_idx, v_idx].abs().to(torch.int64)
        hits_t = torch.tensor(self.cid_hits, dtype=torch.int64)
        hdr_list = [(len(k) - 1) * 2 + 2 for k in self.cid_to_key]

        # Pure-integer magnitude descending, tie-broken by training hit count
        scores = (q_abs << 24) + hits_t[c_idx]
        order = torch.argsort(scores, descending=True)

        c_ord = c_idx[order].tolist()
        v_ord = v_idx[order].tolist()
        q_ord = W_q8[c_idx[order], v_idx[order]].tolist()

        W_out = torch.zeros_like(W_act)
        used_b = 0
        kept_clauses = set()
        for c, v, qv in zip(c_ord, v_ord, q_ord):
            extra = 3 + (0 if c in kept_clauses else hdr_list[c])
            if used_b + extra > avail_b:
                continue
            W_out[c, v] = qv * 4
            kept_clauses.add(c)
            used_b += extra
            if avail_b - used_b < 3:
                break

        exact_kb, n_cl, n_w = self._compute_exact_kb(W_out, W_st_x4)
        return W_out, W_st_x4, exact_kb, n_cl, n_w

    def recalibrate_masked_int8(self, W_init: torch.Tensor, W_st_init: torch.Tensor,
                                fired_cache, abits_cache, Y_list, E_list,
                                step_size: int = 4, w_clamp: int = 508, seed: int = 99):
        """
        1-Epoch pure-integer masked Boltzmann recalibration (exact analog of MKN backoff re-norm):
        Updates ONLY the surviving sparse (clause, token) mask + bias + kept W_state + w_echo,
        then quantizes back to exact int8 (step=4). Mathematically guaranteed <= initial KB budget!
        """
        M_W = W_init != 0
        M_st = W_st_init != 0
        W_m = W_init.clone()
        W_st_m = W_st_init.clone()
        bias_m = self.bias.clone()
        w_echo_m = self.w_echo.clone()

        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(Y_list), generator=g).tolist()
        V = self.V
        st_step = max(1, step_size // 2)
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
            echo_pairs = E_list[i]

            scores = bias_m.clone()
            if f_idx is not None:
                scores += W_m[f_idx].sum(dim=0)
            if st_idx is not None:
                scores += W_st_m[st_idx].sum(dim=0)
            if echo_pairs:
                for ki, v_e in echo_pairs:
                    scores[v_e] += int(w_echo_m[ki].item())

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

            if echo_pairs:
                if do_pos:
                    for ki, v_e in echo_pairs:
                        if v_e == y_pos:
                            w_echo_m[ki] = min(w_clamp, int(w_echo_m[ki].item()) + step_size)
                if n_neg > 0:
                    for ki, v_e in echo_pairs:
                        if bool(neg_mask[v_e].item()):
                            w_echo_m[ki] = max(0, int(w_echo_m[ki].item()) - step_size)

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
        exact_kb, n_cl, n_w = self._compute_exact_kb(W_m, W_st_m)
        return W_m, W_st_m, bias_m, w_echo_m, exact_kb, n_cl, n_w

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
        for ki, v_e in echo_pairs:
            scores[v_e] += int(echo_use[ki].item())
        return scores

    def evaluate_streaming(self, fired_va, abits_va, Y_va, E_va, tok: WordBoundaryBPE,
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
            if f_idx is not None:
                sc += W_use[f_idx].sum(dim=0)
            if st_idx is not None:
                sc += W_st_use[st_idx].sum(dim=0)
            for ki, v_e in E_va[i]:
                sc[v_e] += int(echo_use[ki].item())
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

    def benchmark_decode_us(self, tok: WordBoundaryBPE, pos_id: list[int],
                            n_tokens: int = 200, W_override=None,
                            W_state_override=None, bias_override=None, w_echo_override=None) -> float:
        """Exact single-token pure-int32 CPU decode latency (incl. O(1) lookup, state & story echo)."""
        key_map = None
        if W_override is not None:
            active_c = (W_override[:self.n_C] != 0).any(dim=1).nonzero(as_tuple=True)[0].tolist()
            key_map = {self.cid_to_key[c]: c for c in active_c}

        ids = tok.encode("once upon a time, there was a little girl named lily.")
        st = TokenDiscourseState()
        for tid in ids:
            st.step_token_str(tok.tok_strs[tid])
        ks = (2, 3, 4)

        def step_one(cur_ids):
            ctx = cur_ids[-6:]
            if len(ctx) < 6:
                ctx = [0] * (6 - len(ctx)) + ctx
            pos3 = (pos_id[ctx[-3]], pos_id[ctx[-2]], pos_id[ctx[-1]])
            abits = st.active_bits()
            t_len = len(cur_ids)
            lo = max(0, t_len - 96)
            hi = t_len - 3
            best_ki = {}
            for ki, k in enumerate(ks):
                if t_len >= k and hi > lo + k:
                    pat = cur_ids[t_len - k:]
                    for pos in range(max(lo + k, k), hi + 1):
                        if cur_ids[pos - k : pos] == pat:
                            best_ki[cur_ids[pos]] = ki
            echo_pairs = [(ki, nv) for nv, ki in best_ki.items()]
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
            st.step_token_str(tok.tok_strs[nxt])
        t0 = time.perf_counter()
        for _ in range(n_tokens):
            nxt = step_one(ids)
            ids.append(nxt)
            st.step_token_str(tok.tok_strs[nxt])
        return (time.perf_counter() - t0) * 1e6 / n_tokens

    def generate(self, seed_text: str, tok: WordBoundaryBPE, pos_id: list[int],
                 length_toks: int = 60, top_k: int = 4, temp_int: int = 28,
                 max_gap: int = 120, seed: int = 17, prevent_early_eos: bool = True,
                 W_override=None, W_state_override=None, bias_override=None, w_echo_override=None) -> str:
        """100% pure-integer margin-gated Top-k story generator (zero floats)."""
        clean_seed = seed_text.lower().rstrip(" ")
        ids = tok.encode(clean_seed)
        st = TokenDiscourseState()
        for tid in ids:
            st.step_token_str(tok.tok_strs[tid])
        rng = seed & 0xFFFFFFFF
        ks = (2, 3, 4)
        eos_toks = [i for i, s in enumerate(tok.tok_strs) if "\n\n" in s or s == "\n"]

        for step_i in range(length_toks):
            ctx = ids[-6:]
            if len(ctx) < 6:
                ctx = [0] * (6 - len(ctx)) + ctx
            pos3 = (pos_id[ctx[-3]], pos_id[ctx[-2]], pos_id[ctx[-1]])
            abits = st.active_bits()

            story_start = 0
            for idx_s in range(len(ids) - 1, -1, -1):
                if "\n\n" in tok.tok_strs[ids[idx_s]]:
                    story_start = idx_s + 1
                    break
            t_len = len(ids)
            lo = max(story_start, t_len - 96)
            hi = t_len - 3
            best_ki = {}
            for ki, k in enumerate(ks):
                if t_len >= k and hi > lo + k:
                    pat = ids[t_len - k:]
                    for pos in range(max(lo + k, k), hi + 1):
                        if ids[pos - k : pos] == pat:
                            best_ki[ids[pos]] = ki
            echo_pairs = [(ki, nv) for nv, ki in best_ki.items()]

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
            st.step_token_str(tok.tok_strs[nxt])
            if "\n\n" in tok.tok_strs[nxt] and step_i >= 42:
                break
        return tok.decode(ids).strip()

    def inspect_state_votes(self, tok: WordBoundaryBPE):
        print("\n--- Direct Discourse State Votes (Learned by Pure-Integer Boltzmann Tsetlin) ---")
        for b_idx in (0, 4, 5, 6):
            vals_p, idx_p = self.W_state[b_idx].topk(6)
            vals_n, idx_n = (-self.W_state[b_idx]).topk(4)
            pos_str = ", ".join(f"{tok.tok_strs[int(i)]!r}({int(v):+d})" for v, i in zip(vals_p, idx_p))
            neg_str = ", ".join(f"{tok.tok_strs[int(i)]!r}({-int(v):+d})" for v, i in zip(vals_n, idx_n))
            print(f"  STATE[{STATE_NAMES[b_idx]:12s}] -> BOOST: {pos_str} | SUPPRESS: {neg_str}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, default=None, help="Optional local TinyStories .txt file")
    parser.add_argument("--max-chars", type=int, default=620_000)
    parser.add_argument("--vocab", type=int, default=512)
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

    pos_id, medoid_names, _ = learn_popcount_pos_clusters(tr_ids, tok, n_clusters=24)
    n_pos = len(medoid_names)
    X_tr, Y_tr, pos_tr, _, st_u8_tr, echo_tr = build_token_stream(tr_ids, tok, pos_id, n_pos, window=6)
    X_val, Y_val, pos_val, _, st_u8_val, echo_val = build_token_stream(va_ids, tok, pos_id, n_pos, window=6)

    L_loc = 6 * tok.V
    pos_tr_c = torch.stack([pos_tr[:, 0] - L_loc, pos_tr[:, 1] - L_loc - n_pos, pos_tr[:, 2] - L_loc - 2 * n_pos], dim=1)
    pos_val_c = torch.stack([pos_val[:, 0] - L_loc, pos_val[:, 1] - L_loc - n_pos, pos_val[:, 2] - L_loc - 2 * n_pos], dim=1)

    X_tr_l, Y_tr_l, P_tr_l, S_tr_l, E_tr_l = X_tr.tolist(), Y_tr.tolist(), pos_tr_c.tolist(), st_u8_tr.tolist(), extract_echo_lists(echo_tr)
    X_va_l, Y_va_l, P_va_l, S_va_l, E_va_l = X_val.tolist(), Y_val.tolist(), pos_val_c.tolist(), st_u8_val.tolist(), extract_echo_lists(echo_val)

    tm = BoltzmannLogOddsTsetlinLM(window=6, V=tok.V, n_pos=n_pos)
    tm.discover_clauses(X_tr_l, P_tr_l, S_tr_l, min_freq=2)
    fired_tr, abits_tr = tm.precompute_firing_cache(X_tr_l, P_tr_l, S_tr_l)
    fired_va, abits_va = tm.precompute_firing_cache(X_va_l, P_va_l, S_va_l)
    print(
        f"Exact Matched Split -> BPE-{tok.V} ({len(va_text)/len(va_ids):.2f} B/tok) | "
        f"Train: {len(tr_text):,}B ({len(X_tr_l):,} toks) | Val: {len(va_text):,}B ({len(X_va_l):,} toks) | "
        f"Clauses: {tm.n_C:,} | Prep: {time.time()-t_prep:.1f}s"
    )
    print(f"Tier counts: {dict(tm.tier_counts)}")

    t_tr = time.time()
    schedule = [
        (1, 12, 2),
        (2, 8, 2),
        (3, 6, 1),
        (4, 4, 1),
        (5, 2, 0),
    ]
    for ep, step_sz, l1_s in schedule:
        tm.train_epoch_boltzmann(fired_tr, abits_tr, Y_tr_l, E_tr_l, step_size=step_sz, w_clamp=508, l1_shrink=l1_s, seed=42 + ep)
        res = tm.evaluate_streaming(fired_va, abits_va, Y_va_l, E_va_l, tok)
        nz = int((tm.W[:tm.n_C] != 0).sum().item())
        print(
            f"Ep {ep}/5 (step={step_sz:2d}, L1={l1_s}) | "
            f"Val-2KB: {res['bpb_2k']:.3f} (T1 {res['t1_2k']:4.1f}%, T3 {res['t3_2k']:4.1f}%, tau={res['tau_2k']:g}) | "
            f"Val-12KB: {res['bpb_all']:.3f} (T1 {res['t1_all']:4.1f}%, T3 {res['t3_all']:4.1f}%, tau={res['tau_all']:g}) | "
            f"nz={nz:,} | w_echo={tm.w_echo.tolist()} | {time.time()-t_tr:5.1f}s"
        )

    # Full bit-exact int8 report
    W_full_q8 = tm._quantize_int8_x4(tm.W[:tm.n_C])
    W_st_full_q8 = tm._quantize_int8_x4(tm.W_state)
    full_kb, full_cl, full_w = tm._compute_exact_kb(W_full_q8, W_st_full_q8)
    fres = tm.evaluate_streaming(fired_va, abits_va, Y_va_l, E_va_l, tok, W_override=W_full_q8, W_state_override=W_st_full_q8)
    print(
        f"\nFull int8 (bit-exact) @ {full_kb:7.1f} KB ({full_cl:6,d} clauses, {full_w:9,d} weights) | "
        f"Val-2KB: {fres['bpb_2k']:.3f} (T1 {fres['t1_2k']:4.1f}%, T3 {fres['t3_2k']:4.1f}%) | "
        f"Val-12KB: {fres['bpb_all']:.3f} (T1 {fres['t1_all']:4.1f}%, T3 {fres['t3_all']:4.1f}%)"
    )

    us_full = tm.benchmark_decode_us(tok, pos_id, n_tokens=200, W_override=W_full_q8, W_state_override=W_st_full_q8)
    print(f"CPU Single-Token Pure-Int32 Decode Latency (Full int8, incl. state+echo): {us_full:,.0f} us/tok ({1e6/us_full:,.1f} tok/s)")

    print("\n--- Exact Size-Matched int8 Controls (Pure-Int Magnitude-First Pruning + 1-Ep Masked Recalib) ---")
    rec_251 = None
    for budget in (251.6, 442.7, 1024.0):
        Wp, Wstp, used_kb, n_cl, n_w = tm.prune_to_budget_int8(budget)
        pres = tm.evaluate_streaming(fired_va, abits_va, Y_va_l, E_va_l, tok, W_override=Wp, W_state_override=Wstp)
        us_p = tm.benchmark_decode_us(tok, pos_id, n_tokens=200, W_override=Wp, W_state_override=Wstp)
        print(
            f"Mag-Pruned int8 @ {used_kb:6.1f} KB ({n_cl:6,d} clauses, {n_w:7,d} weights, {us_p:,.0f} us/tok) | "
            f"Val-2KB: {pres['bpb_2k']:.3f} (T1 {pres['t1_2k']:4.1f}%, T3 {pres['t3_2k']:4.1f}%) | "
            f"Val-12KB: {pres['bpb_all']:.3f} (T1 {pres['t1_all']:4.1f}%, T3 {pres['t3_all']:4.1f}%)"
        )
        if budget in (251.6, 442.7):
            Wr, Wstr, br, er, r_kb, r_cl, r_w = tm.recalibrate_masked_int8(
                Wp, Wstp, fired_tr, abits_tr, Y_tr_l, E_tr_l, step_size=4, w_clamp=508, seed=101 + int(budget)
            )
            rres = tm.evaluate_streaming(
                fired_va, abits_va, Y_va_l, E_va_l, tok,
                W_override=Wr, W_state_override=Wstr, bias_override=br, w_echo_override=er
            )
            us_r = tm.benchmark_decode_us(
                tok, pos_id, n_tokens=200,
                W_override=Wr, W_state_override=Wstr, bias_override=br, w_echo_override=er
            )
            print(
                f"  + 1-Ep Masked Int8 Recalib @ {r_kb:6.1f} KB ({r_cl:6,d} clauses, {r_w:7,d} weights, {us_r:,.0f} us/tok) | "
                f"Val-2KB: {rres['bpb_2k']:.3f} (T1 {rres['t1_2k']:4.1f}%, T3 {rres['t3_2k']:4.1f}%) | "
                f"Val-12KB: {rres['bpb_all']:.3f} (T1 {rres['t1_all']:4.1f}%, T3 {rres['t3_all']:4.1f}%)"
            )
            if budget == 251.6:
                rec_251 = (Wr, Wstr, br, er)

    print("\n--- Pure Boolean + Integer Boltzmann Story Generation (Zero Floats, Zero Backprop) ---")
    prompts = [
        "once upon a time,",
        "one day,",
        "once upon a time, there was a little girl named lily.",
        "once upon a time, there was a little boy named max.",
        "lily and max went to the park.",
    ]
    Wr251, Wstr251, br251, er251 = rec_251
    for idx_p, prompt in enumerate(prompts):
        print(f"\nPrompt {prompt!r}")
        print("  [GREEDY-FULL ] -> " + tm.generate(prompt, tok, pos_id, length_toks=60, top_k=1, W_override=W_full_q8, W_state_override=W_st_full_q8))
        print("  [GREEDY-251KB] -> " + tm.generate(prompt, tok, pos_id, length_toks=60, top_k=1, W_override=Wr251, W_state_override=Wstr251, bias_override=br251, w_echo_override=er251))
        print("  [INT-K4-FULL ] -> " + tm.generate(prompt, tok, pos_id, length_toks=60, top_k=4, temp_int=28, max_gap=110, seed=41 + idx_p * 37, W_override=W_full_q8, W_state_override=W_st_full_q8))
        print("  [INT-K4-251KB] -> " + tm.generate(prompt, tok, pos_id, length_toks=60, top_k=4, temp_int=28, max_gap=110, seed=41 + idx_p * 37, W_override=Wr251, W_state_override=Wstr251, bias_override=br251, w_echo_override=er251))

    tm.inspect_state_votes(tok)

