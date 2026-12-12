import collections
import math
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmark_v10_vs_deltanet import GatedDeltaNetLM

torch.manual_seed(42)
torch.set_num_threads(1)

# Pure-integer Q16 Boltzmann LUT (identical to v11/v12 — zero floats at inference, zero backprop!)
EXP_LUT_SCALE = 96
EXP_LUT_LEN = 768
EXP_LUT = torch.tensor(
    [max(0, int(round(65536.0 * math.exp(-x / float(EXP_LUT_SCALE))))) for x in range(EXP_LUT_LEN)],
    dtype=torch.int64,
)


def int_boltzmann_probs_q16(scores_i32: torch.Tensor) -> torch.Tensor:
    s_max = scores_i32.max()
    gaps = (s_max - scores_i32).clamp(0, EXP_LUT_LEN - 1)
    q = EXP_LUT[gaps]
    tot = int(q.sum().item())
    if tot <= 0:
        return torch.full_like(q, 65536 // len(scores_i32))
    return (q * 65536) // tot


# ======================================================================================
# 1. UNSUPERVISED PURE-INTEGER PUSH/POP STACK DISCOVERY (WALL 2 — ZERO HARDCODED CHARS!)
# ======================================================================================

def discover_unsupervised_push_pop_pairs(seqs: list[list[int]], V: int, eos_id: int) -> list[tuple[int, int]]:
    """
    100% unsupervised pure-integer structural bracket/stack pair discovery (zero hardcoded ASCII!):
    An ordered pair (o, c) with o != c is a Push/Pop stack pair iff:
      1. Both appear frequently (>= 50 times).
      2. count(o) == count(c) in >= 95% of sequences containing o or c.
      3. Causal prefix dominance: prefix_count(o) >= prefix_count(c) at >= 98% of positions.
      4. Adjacent inner-pair closure (o immediately followed by c) occurs frequently.
    """
    tf = collections.Counter(t for s in seqs for t in s if t != eos_id)
    cands = [t for t, c in tf.items() if c >= 50]
    adj = collections.Counter()
    for s in seqs:
        for a, b in zip(s, s[1:]):
            adj[(a, b)] += 1

    pairs = []
    used = set()
    scored = []
    for o in cands:
        for c in cands:
            if o == c or adj[(o, c)] < 15:
                continue
            n_seq, n_bal = 0, 0
            n_pos, n_dom = 0, 0
            for s in seqs:
                co = cc = 0
                has = False
                for x in s:
                    if x == o:
                        co += 1
                        has = True
                    elif x == c:
                        cc += 1
                        has = True
                    if has:
                        n_pos += 1
                        if co >= cc:
                            n_dom += 1
                if has:
                    n_seq += 1
                    if co == cc:
                        n_bal += 1
            if n_seq >= 20 and n_bal * 100 >= 95 * n_seq and n_dom * 100 >= 98 * max(1, n_pos):
                scored.append((adj[(o, c)], o, c))
    scored.sort(reverse=True)
    for _, o, c in scored:
        if o not in used and c not in used:
            pairs.append((o, c))
            used.add(o)
            used.add(c)
    return pairs


class PureIntStackRegister:
    """32-byte pure-integer push/pop stack driven by unsupervised discovered pairs."""
    MAX_DEPTH = 32

    def __init__(self, pairs: list[tuple[int, int]], eos_id: int):
        self.open_to_idx = {o: i for i, (o, _) in enumerate(pairs)}
        self.close_to_idx = {c: i for i, (_, c) in enumerate(pairs)}
        self.eos_id = eos_id
        self.n_types = len(pairs)
        self.reset()

    def reset(self):
        self.stack = []

    def step(self, tid: int):
        if tid == self.eos_id:
            self.reset()
            return
        oi = self.open_to_idx.get(tid)
        if oi is not None:
            if len(self.stack) < self.MAX_DEPTH:
                self.stack.append(oi)
            return
        ci = self.close_to_idx.get(tid)
        if ci is not None and self.stack and self.stack[-1] == ci:
            self.stack.pop()

    def state_id(self) -> int:
        # 0 = empty stack, 1..n_types = top-of-stack type (depth 1), n_types+1..2*n_types = TOS type (depth >= 2)
        if not self.stack:
            return 0
        tos = self.stack[-1]
        return 1 + tos if len(self.stack) == 1 else (1 + self.n_types + tos)


# ======================================================================================
# 2. PURE-INTEGER WORKING MEMORY ENGINES (WALL 3: EXACT CAM RING vs. 512-BIT HDC XOR)
# ======================================================================================

QUERY_OFFSETS = (-1, -2, -3, -4, -5)
REL_DELTAS = (-4, -3, -2, -1, 0, 1, 2, 3, 4)
N_PTR_CH = len(QUERY_OFFSETS) * len(REL_DELTAS)  # 45 relative pointer channels


NONZERO_DELTAS = tuple(d for d in REL_DELTAS if d != 0)
NONZERO_TO_REL_IDX = tuple(di for di, d in enumerate(REL_DELTAS) if d != 0)


class ExactCAMWorkingMemory:
    """
    Pure-integer Content-Addressable Working Memory (~256 B SRAM, ZERO hardcoded words, ZERO floats):
    Stores the live prompt token ring; for any recent non-glue query token at `ids[t + q]`
    and relative displacement `d`, resolves bound tokens `ids[p + d]` across earlier occurrences
    `p < t + q` (with d=0 providing direct copy of `ids[t + q]` itself).
    """
    def __init__(self, key_allowed: list[bool]):
        self.key_allowed = key_allowed

    def query_channels(self, seq: list[int], t: int) -> list[tuple[int, int]]:
        if t < 2:
            return []
        out = []
        seen_pairs = set()
        n_d = len(REL_DELTAS)
        for qi, q in enumerate(QUERY_OFFSETS):
            q_pos = t + q
            if q_pos < 0:
                continue
            q_tok = seq[q_pos]
            if not self.key_allowed[q_tok]:
                continue
            base_ch = qi * n_d
            # Direct copy channel (d == 0 -> q_tok itself, e.g. copying answer across '</thought>')
            p0 = (base_ch + 4, q_tok)
            if p0 not in seen_pairs:
                seen_pairs.add(p0)
                out.append(p0)
            # Scan all earlier occurrences p < q_pos of q_tok (supports multi-occurrence 2-hop joins!)
            for p in range(q_pos - 1, -1, -1):
                if seq[p] != q_tok:
                    continue
                for di, d in enumerate(REL_DELTAS):
                    if d == 0:
                        continue
                    tp = p + d
                    if 0 <= tp < q_pos:
                        pair = (base_ch + di, seq[tp])
                        if pair not in seen_pairs:
                            seen_pairs.add(pair)
                            out.append(pair)
        return out

    def query_sequence(self, seq: list[int]) -> list[list[tuple[int, int]]]:
        return [self.query_channels(seq, t) for t in range(len(seq))]


class PureIntHDCWorkingMemory:
    """
    Pure-integer Holographic Bipolar XOR-Binding Working Memory (D=1024 bipolar {-1,+1} hypervectors):
      - Binding: elementwise product / XOR (pure int32)
      - Incremental storage: M_d = sum_p (H[seq[p]] * H[seq[p + d]]) in int32 (8 offsets x D dims)
      - Unbinding: v_hat = M_d * H[q_tok], pure-integer dot product over active prompt tokens,
        returning all superposed codebook matches >= D/2 (supports multi-occurrence 2-hop joins!).
    Zero floats, zero backprop, zero hardcoded keywords — distributed superposition memory!
    """
    def __init__(self, V: int, key_allowed: list[bool], dim: int = 1024, seed: int = 123):
        self.key_allowed = key_allowed
        self.dim = dim
        self.thresh = dim // 2
        g = torch.Generator().manual_seed(seed)
        self.H = (torch.randint(0, 2, (V, dim), generator=g, dtype=torch.int16) * 2 - 1).to(torch.int32)

    def _unbind_at(self, seq: list[int], t: int, M_mat: torch.Tensor, seen_toks: list[int], H_cand: torch.Tensor):
        H = self.H
        out = []
        seen_pairs = set()
        n_d = len(REL_DELTAS)
        thresh = self.thresh
        prefix_set = None
        for qi, q in enumerate(QUERY_OFFSETS):
            q_pos = t + q
            if q_pos < 0:
                continue
            q_tok = seq[q_pos]
            if not self.key_allowed[q_tok]:
                continue
            base_ch = qi * n_d
            p0 = (base_ch + 4, q_tok)
            if p0 not in seen_pairs:
                seen_pairs.add(p0)
                out.append(p0)
            if q_tok not in seq[:q_pos]:
                continue
            hq = H[q_tok]
            # Vectorized pure-integer unbinding across all 8 displacements at once: (n_seen, 8)
            sims = H_cand @ (M_mat * hq.unsqueeze(0)).T
            hit_c, hit_ni = (sims >= thresh).nonzero(as_tuple=True)
            if hit_c.numel() > 0:
                for ci, ni in zip(hit_c.tolist(), hit_ni.tolist()):
                    pair = (base_ch + NONZERO_TO_REL_IDX[ni], seen_toks[ci])
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        out.append(pair)
        return out

    def query_sequence(self, seq: list[int]) -> list[list[tuple[int, int]]]:
        """O(T) incremental holographic superposition update across the sequence."""
        H = self.H
        L = len(seq)
        res = [[] for _ in range(L)]
        M_mat = torch.zeros((len(NONZERO_DELTAS), self.dim), dtype=torch.int32)
        has_any = False
        seen_set = set()
        seen_toks = []

        for t in range(1, L):
            tok_prev = seq[t - 1]
            if tok_prev not in seen_set:
                seen_set.add(tok_prev)
                seen_toks.append(tok_prev)
            # Pairs strictly inside seq[:t-1] (max(p, p + d) == t - 2)
            new_idx = t - 2
            if new_idx >= 0:
                for ni, d in enumerate(NONZERO_DELTAS):
                    if d > 0:
                        p1, p2 = new_idx - d, new_idx
                    else:
                        p1, p2 = new_idx, new_idx + d
                    if 0 <= p1 <= new_idx and 0 <= p2 <= new_idx and self.key_allowed[seq[p1]]:
                        M_mat[ni] += H[seq[p1]] * H[seq[p2]]
                        has_any = True
            if t >= 3 and has_any:
                H_cand = H[seen_toks]
                res[t] = self._unbind_at(seq, t, M_mat, seen_toks, H_cand)
        return res

    def query_channels(self, seq: list[int], t: int) -> list[tuple[int, int]]:
        if t < 3:
            return []
        H = self.H
        seen_toks = list(dict.fromkeys(seq[:t]))
        H_cand = H[seen_toks]
        M_mat = torch.zeros((len(NONZERO_DELTAS), self.dim), dtype=torch.int32)
        has_any = False
        for ni, d in enumerate(NONZERO_DELTAS):
            for p in range(t - 1):
                tp = p + d
                if 0 <= tp < t - 1 and self.key_allowed[seq[p]]:
                    M_mat[ni] += H[seq[p]] * H[seq[tp]]
                    has_any = True
        if not has_any:
            return []
        return self._unbind_at(seq, t, M_mat, seen_toks, H_cand)


# ======================================================================================
# 3. UNIFIED PURE-INTEGER BOLTZMANN TSETLIN LM WITH OPTIONAL STACK + POINTER CLAUSES
# ======================================================================================

class ReasoningTsetlinLM:
    """
    Pure-Boolean / Pure-Integer Boltzmann Tsetlin LM for Reasoning & Working-Memory Probes:
      - Exact O(1) lexical clauses (1..5-grams, skip-grams, positional anchors t-2..t-5, stack/parity)
      - Optional Pointer Clauses W_ptr[cid, 45]: learn to route pure-integer votes directly onto
        whatever token ID is returned by CAM-WM or HDC-WM — enabling 100% zero-shot unseen binding!
      - Zero floats at inference, zero backpropagation!
    """
    def __init__(self, V: int, use_stack: bool = False, stack_pairs: list | None = None,
                 use_parity: bool = False, parity_toks: list | None = None,
                 wm_engine=None, eos_id: int = 0):
        self.V = V
        self.use_stack = use_stack
        self.stack_pairs = stack_pairs or []
        self.use_parity = use_parity
        self.parity_toks = parity_toks or []
        self.wm = wm_engine
        self.eos_id = eos_id

        self.key_to_cid = {}
        self.n_C = 0
        self.W = None
        self.W_ptr = None
        self.bias = torch.zeros(V, dtype=torch.int32)

    def _state_val(self, seq: list[int], t: int) -> int:
        if self.use_stack and self.stack_pairs:
            sr = PureIntStackRegister(self.stack_pairs, self.eos_id)
            for x in seq[:t]:
                sr.step(x)
            return sr.state_id()
        if self.use_parity and self.parity_toks:
            mask = 0
            for bi, pt in enumerate(self.parity_toks[:4]):
                if seq[:t].count(pt) & 1:
                    mask |= (1 << bi)
            return mask
        return 0

    def _keys_for_step(self, seq: list[int], t: int, st_val: int) -> list[tuple]:
        t1 = seq[t - 1] if t >= 1 else -1
        t2 = seq[t - 2] if t >= 2 else -1
        t3 = seq[t - 3] if t >= 3 else -1
        t4 = seq[t - 4] if t >= 4 else -1
        t5 = seq[t - 5] if t >= 5 else -1
        keys = [
            (0,),                  # global anchor
            (1, t1),
            (2, t2, t1),
            (3, t3, t2, t1),
            (4, t4, t3, t2, t1),
            (5, t5, t4, t3, t2, t1),
            (6, t3, t1),           # skip-gram
            (7, t5, t1),           # question frame skip-gram
            (8, t4, t1),
            (12, t2),              # positional single-literal anchors (fire even when t1 is OOD!)
            (13, t3),
            (14, t4),
            (15, t5),
        ]
        if self.use_stack or self.use_parity:
            keys.append((9, st_val))
            keys.append((10, t1, st_val))
            keys.append((11, t2, t1, st_val))
        return keys

    def build_samples(self, seqs: list[list[int]], discover: bool = False):
        samples = []
        if discover:
            freq = collections.Counter()
            for seq in seqs:
                sr = PureIntStackRegister(self.stack_pairs, self.eos_id) if (self.use_stack and self.stack_pairs) else None
                par = 0
                for t in range(1, len(seq)):
                    prev = seq[t - 1]
                    if sr is not None:
                        sr.step(prev)
                        st_v = sr.state_id()
                    elif self.use_parity and self.parity_toks:
                        for bi, pt in enumerate(self.parity_toks[:4]):
                            if prev == pt:
                                par ^= (1 << bi)
                        st_v = par
                    else:
                        st_v = 0
                    for k in self._keys_for_step(seq, t, st_v):
                        freq[k] += 1
            for k, cnt in freq.most_common(12000):
                if cnt >= 2 or k[0] in (0, 1, 9, 10, 12, 13, 14, 15):
                    self.key_to_cid[k] = self.n_C
                    self.n_C += 1
            self.W = torch.zeros((self.n_C, self.V), dtype=torch.int32)
            if self.wm is not None:
                self.W_ptr = torch.zeros((self.n_C, N_PTR_CH), dtype=torch.int32)

        g_get = self.key_to_cid.get
        for seq in seqs:
            sr = PureIntStackRegister(self.stack_pairs, self.eos_id) if (self.use_stack and self.stack_pairs) else None
            par = 0
            wm_seq = self.wm.query_sequence(seq) if self.wm is not None else None
            for t in range(1, len(seq)):
                prev = seq[t - 1]
                if sr is not None:
                    sr.step(prev)
                    st_v = sr.state_id()
                elif self.use_parity and self.parity_toks:
                    for bi, pt in enumerate(self.parity_toks[:4]):
                        if prev == pt:
                            par ^= (1 << bi)
                    st_v = par
                else:
                    st_v = 0
                cids = [cid for k in self._keys_for_step(seq, t, st_v) if (cid := g_get(k)) is not None]
                f_idx = torch.tensor(cids, dtype=torch.long) if cids else None
                if wm_seq is not None and wm_seq[t]:
                    q_pairs = wm_seq[t]
                    p_ch = torch.tensor([ch for ch, _ in q_pairs], dtype=torch.long)
                    p_tok = torch.tensor([v for _, v in q_pairs], dtype=torch.long)
                else:
                    p_ch = p_tok = None
                samples.append((f_idx, p_ch, p_tok, seq[t], t, seq))
        return samples

    def fit(self, train_samples, epochs: int = 5, step_schedule=(16, 12, 8, 6, 4), w_clamp: int = 640,
            seed: int = 42, seen_vocab: torch.Tensor | None = None, drop_tok_mask: list[bool] | None = None):
        W = self.W
        W_ptr = self.W_ptr
        bias = self.bias
        V = self.V
        unseen_vocab = (~seen_vocab) if seen_vocab is not None else None

        # Attach W_ptr strictly to single-literal positional anchor clauses (0, 1, 12..15) so
        # multi-token lexical clauses on seen entity names cannot hog pointer credit during training.
        cid_is_ptr = torch.zeros(self.n_C, dtype=torch.bool)
        cid_drop = torch.zeros(self.n_C, dtype=torch.bool)
        for k, cid in self.key_to_cid.items():
            if k[0] in (0, 1, 12, 13, 14, 15):
                cid_is_ptr[cid] = True
            if drop_tok_mask is not None:
                for tok in k[1:]:
                    if 0 <= tok < V and drop_tok_mask[tok]:
                        cid_drop[cid] = True
                        break
        self.cid_is_ptr = cid_is_ptr

        for ep in range(epochs):
            step_sz = step_schedule[min(ep, len(step_schedule) - 1)]
            ptr_step = step_sz
            g = torch.Generator().manual_seed(seed + ep * 13)
            perm = torch.randperm(len(train_samples), generator=g).tolist()
            chunk_sz = 2048
            r_buf = torch.randint(0, 65536, (chunk_sz, V), generator=g, dtype=torch.int64)
            d_buf = torch.randint(0, 2, (chunk_sz,), generator=g, dtype=torch.int64)
            r_pos = 0
            for idx in perm:
                if r_pos >= chunk_sz:
                    r_buf = torch.randint(0, 65536, (chunk_sz, V), generator=g, dtype=torch.int64)
                    d_buf = torch.randint(0, 2, (chunk_sz,), generator=g, dtype=torch.int64)
                    r_pos = 0
                r_int = r_buf[r_pos]
                do_drop = bool(drop_tok_mask is not None and d_buf[r_pos].item() == 1)
                r_pos += 1
                f_idx, p_ch, p_tok, y_pos, _, _ = train_samples[idx]

                if f_idx is not None and do_drop:
                    f_idx = f_idx[~cid_drop[f_idx]]
                    if f_idx.numel() == 0:
                        f_idx = None
                p_fidx = f_idx[cid_is_ptr[f_idx]] if (f_idx is not None and W_ptr is not None) else None
                if p_fidx is not None and p_fidx.numel() == 0:
                    p_fidx = None

                scores = bias.clone()
                if f_idx is not None:
                    scores += W[f_idx].sum(dim=0, dtype=torch.int32)
                if p_fidx is not None and p_ch is not None:
                    pw = W_ptr[p_fidx][:, p_ch].sum(dim=0, dtype=torch.int32)
                    scores.index_add_(0, p_tok, pw)

                if unseen_vocab is not None:
                    scores_tr = scores.clone()
                    scores_tr[unseen_vocab] = -100000
                    p_q16 = int_boltzmann_probs_q16(scores_tr)
                    p_q16[unseen_vocab] = 0
                else:
                    p_q16 = int_boltzmann_probs_q16(scores)

                neg_mask = r_int < p_q16
                do_pos = bool(int(r_int[y_pos].item()) >= int(p_q16[y_pos].item()))
                neg_mask[y_pos] = False
                neg_cols = neg_mask.nonzero(as_tuple=True)[0]
                n_neg = neg_cols.numel()
                if not do_pos and n_neg == 0:
                    continue

                if do_pos:
                    bias[y_pos] = min(w_clamp, int(bias[y_pos].item()) + step_sz)
                if n_neg > 0:
                    bias[neg_cols] = (bias[neg_cols] - step_sz).clamp(-w_clamp, w_clamp)

                if f_idx is not None:
                    if do_pos:
                        W[f_idx, y_pos] = (W[f_idx, y_pos] + step_sz).clamp(-w_clamp, w_clamp)
                    if n_neg == 1:
                        c0 = int(neg_cols[0].item())
                        W[f_idx, c0] = (W[f_idx, c0] - step_sz).clamp(-w_clamp, w_clamp)
                    elif n_neg > 1:
                        W[f_idx.unsqueeze(1), neg_cols.unsqueeze(0)] = (
                            W[f_idx.unsqueeze(1), neg_cols.unsqueeze(0)] - step_sz
                        ).clamp(-w_clamp, w_clamp)

                if p_fidx is not None and p_ch is not None:
                    if do_pos:
                        pm = p_tok == y_pos
                        if pm.any():
                            chs = p_ch[pm].unique()
                            W_ptr[p_fidx.unsqueeze(1), chs.unsqueeze(0)] = (
                                W_ptr[p_fidx.unsqueeze(1), chs.unsqueeze(0)] + ptr_step
                            ).clamp(-w_clamp, w_clamp)
                    if n_neg > 0:
                        nm = neg_mask[p_tok]
                        if nm.any():
                            chs = p_ch[nm].unique()
                            W_ptr[p_fidx.unsqueeze(1), chs.unsqueeze(0)] = (
                                W_ptr[p_fidx.unsqueeze(1), chs.unsqueeze(0)] - ptr_step
                            ).clamp(-w_clamp, w_clamp)

    def predict_scores_int(self, seq_prefix: list[int]) -> torch.Tensor:
        t = len(seq_prefix)
        st_v = self._state_val(seq_prefix, t)
        g_get = self.key_to_cid.get
        cids = [cid for k in self._keys_for_step(seq_prefix, t, st_v) if (cid := g_get(k)) is not None]
        scores = self.bias.clone()
        if cids:
            f_idx = torch.tensor(cids, dtype=torch.long)
            scores += self.W[f_idx].sum(dim=0, dtype=torch.int32)
            if self.W_ptr is not None and self.wm is not None:
                p_fidx = f_idx[self.cid_is_ptr[f_idx]]
                if p_fidx.numel() > 0:
                    q_pairs = self.wm.query_channels(seq_prefix, t)
                    if q_pairs:
                        p_ch = torch.tensor([ch for ch, _ in q_pairs], dtype=torch.long)
                        p_tok = torch.tensor([v for _, v in q_pairs], dtype=torch.long)
                        pw = self.W_ptr[p_fidx][:, p_ch].sum(dim=0, dtype=torch.int32)
                        scores.index_add_(0, p_tok, pw)
        return scores

    def predict_next_int(self, seq_prefix: list[int]) -> int:
        return int(self.predict_scores_int(seq_prefix).argmax().item())


# ======================================================================================
# 4. MATCHED ~220k–240k FP32 NEURAL CONTROLS (GATED-DELTANET + CAUSAL TRANSFORMER)
# ======================================================================================

class TinyTransformerLM(nn.Module):
    """Matched ~235k FP32 3-layer Causal Transformer with sinusoidal positions (length-extrapolatable)."""
    def __init__(self, V: int, d: int = 80, n_layers: int = 3, n_heads: int = 4, max_len: int = 128):
        super().__init__()
        self.tok = nn.Embedding(V, d)
        pe = torch.zeros(max_len, d)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
        layer = nn.TransformerEncoderLayer(
            d, n_heads, d * 4, dropout=0.0, batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        h = self.tok(x) + self.pe[:T].unsqueeze(0)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        return self.head(self.ln(self.enc(h, mask=mask, is_causal=True)))


def train_deltanet_control(train_seqs: list[list[int]], V: int, pad_id: int,
                           steps: int = 180, batch_size: int = 32, lr: float = 3e-3,
                           seed: int = 42, q_ends: list[int] | None = None,
                           seen_vocab: torch.Tensor | None = None):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = GatedDeltaNetLM(V=V, d=88, n_layers=3, n_heads=4, d_ff=124, ternary=False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    unseen_vocab = (~seen_vocab) if seen_vocab is not None else None

    model.train()
    for _ in range(1, steps + 1):
        idxs = [rng.randrange(len(train_seqs)) for _ in range(batch_size)]
        ml = max(len(train_seqs[i]) for i in idxs)
        X = torch.full((batch_size, ml - 1), pad_id, dtype=torch.long)
        Y = torch.full((batch_size, ml - 1), -100, dtype=torch.long)
        for bi, ii in enumerate(idxs):
            s = train_seqs[ii]
            L = len(s) - 1
            X[bi, :L] = torch.tensor(s[:-1], dtype=torch.long)
            if q_ends is not None:
                qe = q_ends[ii]
                Y[bi, qe - 1 : L] = torch.tensor(s[qe:], dtype=torch.long)
            else:
                Y[bi, :L] = torch.tensor(s[1:], dtype=torch.long)
        logits, _, _ = model(X)
        if unseen_vocab is not None:
            logits = logits.masked_fill(unseen_vocab.view(1, 1, V), -1e9)
        loss = F.cross_entropy(logits.reshape(-1, V), Y.reshape(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    torch.set_num_threads(1)
    return model


def train_transformer_control(train_seqs: list[list[int]], V: int, pad_id: int,
                              steps: int = 600, batch_size: int = 32, lr: float = 3e-3,
                              seed: int = 42, q_ends: list[int] | None = None,
                              seen_vocab: torch.Tensor | None = None):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    model = TinyTransformerLM(V=V, d=80, n_layers=3, n_heads=4, max_len=128)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    rng = random.Random(seed)
    unseen_vocab = (~seen_vocab) if seen_vocab is not None else None

    model.train()
    for _ in range(1, steps + 1):
        idxs = [rng.randrange(len(train_seqs)) for _ in range(batch_size)]
        ml = max(len(train_seqs[i]) for i in idxs)
        X = torch.full((batch_size, ml - 1), pad_id, dtype=torch.long)
        Y = torch.full((batch_size, ml - 1), -100, dtype=torch.long)
        for bi, ii in enumerate(idxs):
            s = train_seqs[ii]
            L = len(s) - 1
            X[bi, :L] = torch.tensor(s[:-1], dtype=torch.long)
            if q_ends is not None:
                qe = q_ends[ii]
                Y[bi, qe - 1 : L] = torch.tensor(s[qe:], dtype=torch.long)
            else:
                Y[bi, :L] = torch.tensor(s[1:], dtype=torch.long)
        logits = model(X)
        if unseen_vocab is not None:
            logits = logits.masked_fill(unseen_vocab.view(1, 1, V), -1e9)
        loss = F.cross_entropy(logits.reshape(-1, V), Y.reshape(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    model.eval()
    torch.set_num_threads(1)
    return model


@torch.no_grad()
def deltanet_predict_next(model: GatedDeltaNetLM, seq_prefix: list[int]) -> int:
    x = torch.tensor([seq_prefix], dtype=torch.long)
    logits, _, _ = model(x)
    return int(logits[0, -1].argmax().item())


@torch.no_grad()
def transformer_predict_next(model: TinyTransformerLM, seq_prefix: list[int]) -> int:
    x = torch.tensor([seq_prefix], dtype=torch.long)
    logits = model(x)
    return int(logits[0, -1].argmax().item())


# ======================================================================================
# PROBE 1: DYCK-2 NESTED BRACKETS (WALL 2 — ALGORITHMIC DEPTH / STACK STATE)
# ======================================================================================

def generate_dyck2(n_seqs: int, min_depth: int, max_depth: int, target_len: int, rng: random.Random):
    # Vocab: 0=<EOS>, 1=<BOS>, 2='(', 3=')', 4='[', 5=']'
    seqs = []
    while len(seqs) < n_seqs:
        seq = [1]
        stack = []
        peak_d = 0
        while len(seq) < target_len - len(stack) - 1:
            can_open = len(stack) < max_depth and (len(seq) + len(stack) + 2 < target_len)
            can_close = len(stack) > 0
            if can_open and (not can_close or rng.random() < 0.56):
                b = rng.choice((2, 4))
                seq.append(b)
                stack.append(b + 1)
                peak_d = max(peak_d, len(stack))
            elif can_close:
                seq.append(stack.pop())
            else:
                break
        while stack:
            seq.append(stack.pop())
        seq.append(0)
        if peak_d >= min_depth:
            seqs.append(seq)
    return seqs


def run_probe_1_dyck2():
    print("=" * 94)
    print("PROBE 1 (WALL 2: ALGORITHMIC DEPTH) — DYCK-2 NESTED BRACKETS (TRAIN D<=5 -> TEST D=5..8)")
    print("=" * 94)
    rng = random.Random(101)
    itos = {0: "<EOS>", 1: "<BOS>", 2: "(", 3: ")", 4: "[", 5: "]"}
    V = 6
    tr_seqs = generate_dyck2(1500, min_depth=2, max_depth=5, target_len=24, rng=rng)
    # Length & depth extrapolation test set! (Strictly deeper nesting up to depth 8, len up to 34!)
    te_seqs = generate_dyck2(300, min_depth=5, max_depth=8, target_len=34, rng=rng)

    # Unsupervised discovery of push/pop bracket pairs (zero hardcoded '(' / '[')
    pairs = discover_unsupervised_push_pop_pairs(tr_seqs, V, eos_id=0)
    print("Auto-discovered push/pop pairs (ZERO hardcoded ASCII):", [(itos[o], itos[c]) for o, c in pairs])

    def eval_dyck_scores(get_seq_scores_fn, seqs: list[list[int]]):
        """
        Reports standard Chomsky-hierarchy Dyck-2 Closing-Bracket Type Discrimination (')' vs ']')
        on both All Closers and Deep Ambiguous Closers (D>=3 with BOTH '(' and '[' open),
        plus raw 6-way Argmax accuracy on closers.
        """
        tot_cl = cor_type = cor_raw = tot_amb = cor_amb_type = cor_amb_raw = 0
        for s in seqs:
            sc_seq = get_seq_scores_fn(s)  # shape (len(s)-1, V)
            stack = []
            for t in range(1, len(s)):
                prev = s[t - 1]
                if prev in (2, 4):
                    stack.append(prev + 1)
                elif prev in (3, 5) and stack:
                    stack.pop()
                tgt = s[t]
                if tgt in (3, 5):
                    sc = sc_seq[t - 1]
                    pred_raw = int(sc.argmax().item())
                    pred_type = 3 if float(sc[3].item()) >= float(sc[5].item()) else 5
                    tot_cl += 1
                    cor_type += int(pred_type == tgt)
                    cor_raw += int(pred_raw == tgt)
                    if (3 in stack and 5 in stack) and len(stack) >= 3:
                        tot_amb += 1
                        cor_amb_type += int(pred_type == tgt)
                        cor_amb_raw += int(pred_raw == tgt)
        return (
            100.0 * cor_type / max(1, tot_cl),
            100.0 * cor_amb_type / max(1, tot_amb),
            100.0 * cor_raw / max(1, tot_cl),
            tot_cl, tot_amb,
        )

    def tm_scores_seq(model: ReasoningTsetlinLM, s: list[int]) -> torch.Tensor:
        return torch.stack([model.predict_scores_int(s[:t]) for t in range(1, len(s))], dim=0)

    @torch.no_grad()
    def dn_scores_seq(model: GatedDeltaNetLM, s: list[int]) -> torch.Tensor:
        logits, _, _ = model(torch.tensor([s[:-1]], dtype=torch.long))
        return logits[0]

    @torch.no_grad()
    def tf_scores_seq(model: TinyTransformerLM, s: list[int]) -> torch.Tensor:
        return model(torch.tensor([s[:-1]], dtype=torch.long))[0]

    # 1. Vanilla v12 (local 1..5-gram + 1-bit parity, NO stack)
    t0 = time.time()
    tm_v12 = ReasoningTsetlinLM(V=V, use_parity=True, parity_toks=[2, 4], eos_id=0)
    tm_v12.fit(tm_v12.build_samples(tr_seqs, discover=True), epochs=5)
    t12, a12, r12, ncl, namb = eval_dyck_scores(lambda s: tm_scores_seq(tm_v12, s), te_seqs)
    print(f"  Vanilla v12 (Parity, NO Stack)        | Closer Type: {t12:5.1f}% | Deep Ambig (D>=3): {a12:5.1f}% | Raw Argmax: {r12:5.1f}% | {time.time()-t0:4.1f}s")

    # 2. Matched FP32 Gated-DeltaNet
    t0 = time.time()
    dn = train_deltanet_control(tr_seqs, V=V, pad_id=0, steps=180, batch_size=32, lr=3e-3, seed=42)
    dn_k = sum(p.numel() for p in dn.parameters()) // 1000
    tdn, adn, rdn, _, _ = eval_dyck_scores(lambda s: dn_scores_seq(dn, s), te_seqs)
    print(f"  FP32 Gated-DeltaNet ({dn_k}k, Backprop)  | Closer Type: {tdn:5.1f}% | Deep Ambig (D>=3): {adn:5.1f}% | Raw Argmax: {rdn:5.1f}% | {time.time()-t0:4.1f}s")

    # 3. Matched FP32 Causal Transformer (Sinusoidal Pos)
    t0 = time.time()
    tf = train_transformer_control(tr_seqs, V=V, pad_id=0, steps=450, batch_size=32, lr=3e-3, seed=42)
    tf_k = sum(p.numel() for p in tf.parameters()) // 1000
    ttf, atf, rtf, _, _ = eval_dyck_scores(lambda s: tf_scores_seq(tf, s), te_seqs)
    print(f"  FP32 Causal Transformer ({tf_k}k, 450st) | Closer Type: {ttf:5.1f}% | Deep Ambig (D>=3): {atf:5.1f}% | Raw Argmax: {rtf:5.1f}% | {time.time()-t0:4.1f}s")

    # 4. v13 Tsetlin + Unsupervised 32B Pure-Integer Stack Register
    t0 = time.time()
    tm_v13 = ReasoningTsetlinLM(V=V, use_stack=True, stack_pairs=pairs, eos_id=0)
    tm_v13.fit(tm_v13.build_samples(tr_seqs, discover=True), epochs=5)
    t13, a13, r13, _, _ = eval_dyck_scores(lambda s: tm_scores_seq(tm_v13, s), te_seqs)
    print(f"  v13 Tsetlin + Auto-Stack (32B SRAM)   | Closer Type: {t13:5.1f}% | Deep Ambig (D>=3): {a13:5.1f}% | Raw Argmax: {r13:5.1f}% | {time.time()-t0:4.1f}s")
    print(f"    (Eval points: {ncl:,} total closers, {namb:,} deep ambiguous D>=3 mixed-stack closers)")


# ======================================================================================
# PROBE 2 & 3: ARBITRARY VARIABLE BINDING (1-HOP & 2-HOP WITH HORIZONTAL <thought>)
# ======================================================================================

TRAIN_NAMES = ["alice", "bob", "cara", "dan", "eva", "finn", "gina", "hugo", "iris", "jack", "kate", "leo", "maya", "noah", "olga", "paul"]
TRAIN_ATTRS = ["red", "blue", "green", "gold", "pink", "gray", "dark", "soft", "warm", "cool", "tall", "tiny"]
TRAIN_OBJS = ["key", "box", "cup", "hat", "pen", "map", "gem", "orb"]
TRAIN_DOORS = ["oak", "pine", "ash", "elm", "birch", "cedar", "maple", "stone"]

OOD_NAMES = ["zora", "keln", "mira", "dax", "vey", "torin", "nyla", "orin", "syla", "brin", "lyra", "kade"]
OOD_ATTRS = ["cyan", "amber", "jade", "onyx", "ruby", "teal", "plum", "sage", "opal", "rust"]
OOD_OBJS = ["wand", "coin", "ring", "bell", "lamp", "mask"]
OOD_DOORS = ["iron", "steel", "brass", "glass", "slate", "flint"]

STRUCT_WORDS = [
    "<EOS>", "<BOS>", "has", "the", ".", "who", "?", "what", "does", "have",
    "door", "needs", "opens", "<thought>", "->", "</thought>",
]


def build_binding_vocab():
    all_w = STRUCT_WORDS + TRAIN_NAMES + TRAIN_ATTRS + TRAIN_OBJS + TRAIN_DOORS + OOD_NAMES + OOD_ATTRS + OOD_OBJS + OOD_DOORS
    stoi = {w: i for i, w in enumerate(all_w)}
    itos = {i: w for i, w in enumerate(all_w)}
    return stoi, itos


def make_1hop_dataset(n: int, names, attrs, objs, stoi, rng: random.Random):
    """
    3 to 5 random facts per prompt (random order, random distractors), querying EITHER:
      - Subject:   "<name> has the <attr> <obj> . ... who has the <attr> <obj> ? <name> <EOS>"
      - Attribute: "<name> has the <attr> <obj> . ... what does <name> have ? the <attr> <obj> <EOS>"
    """
    seqs = []
    meta = []  # (q_end_idx, answer_tok_ids, q_type)
    for _ in range(n):
        k = rng.randint(3, 5)
        ns = rng.sample(names, k)
        ats = rng.sample(attrs, k)
        obs = rng.sample(objs, k)
        toks = ["<BOS>"]
        for nm, at, ob in zip(ns, ats, obs):
            toks.extend([nm, "has", "the", at, ob, "."])
        qi = rng.randrange(k)
        if rng.random() < 0.5:
            toks.extend(["who", "has", "the", ats[qi], obs[qi], "?"])
            q_end = len(toks)
            ans = [ns[qi]]
            q_type = "subj"
        else:
            toks.extend(["what", "does", ns[qi], "have", "?", "the"])
            q_end = len(toks)
            ans = [ats[qi], obs[qi]]
            q_type = "obj"
        toks.extend(ans + ["<EOS>"])
        ids = [stoi[w] for w in toks]
        seqs.append(ids)
        meta.append((q_end, [stoi[w] for w in ans], q_type))
    return seqs, meta


def make_2hop_dataset(n: int, names, attrs, objs, doors, stoi, rng: random.Random, with_thought: bool):
    """
    2-Hop Transitive Binding:
      "<n1> has the <a1> <o1> . ... <nk> has the <ak> <ok> .
       the <d1> door needs the <a_i> <o_i> . the <d2> door needs the <a_j> <o_j> .
       who opens the <d_target> door ?"
      - Direct:    "<n_target> <EOS>"
      - <thought>: "<thought> <a_target> <o_target> -> <n_target> </thought> <n_target> <EOS>"
    """
    seqs = []
    meta = []  # (q_end_idx, target_name_id, full_trace_ids)
    for _ in range(n):
        k = rng.randint(3, 4)
        ns = rng.sample(names, k)
        ats = rng.sample(attrs, k)
        obs = rng.sample(objs, k)
        ds = rng.sample(doors, 2)
        door_map = rng.sample(range(k), 2)

        toks = ["<BOS>"]
        for nm, at, ob in zip(ns, ats, obs):
            toks.extend([nm, "has", "the", at, ob, "."])
        for di_idx, fi in enumerate(door_map):
            toks.extend(["the", ds[di_idx], "door", "needs", "the", ats[fi], obs[fi], "."])

        pick_d = rng.randrange(2)
        fi = door_map[pick_d]
        toks.extend(["who", "opens", "the", ds[pick_d], "door", "?"])
        q_end = len(toks)
        if with_thought:
            trace = ["<thought>", ats[fi], obs[fi], "->", ns[fi], "</thought>", ns[fi]]
        else:
            trace = [ns[fi]]
        toks.extend(trace + ["<EOS>"])
        ids = [stoi[w] for w in toks]
        seqs.append(ids)
        meta.append((q_end, stoi[ns[fi]], [stoi[w] for w in trace]))
    return seqs, meta


def eval_binding_exact(predict_fn, seqs, meta, max_gen: int = 1):
    exact = 0
    for s, (q_end, target_or_ans, _) in zip(seqs, meta):
        prefix = list(s[:q_end])
        if isinstance(target_or_ans, list):
            gen = []
            for _ in range(len(target_or_ans)):
                nxt = predict_fn(prefix)
                gen.append(nxt)
                prefix.append(nxt)
            if gen == target_or_ans:
                exact += 1
        else:
            # Autoregressive generation up to max_gen tokens; final token before <EOS> must equal target_name_id
            gen = []
            for _ in range(max_gen):
                nxt = predict_fn(prefix)
                if nxt == 0:
                    break
                gen.append(nxt)
                prefix.append(nxt)
            if gen and gen[-1] == target_or_ans:
                exact += 1
    return 100.0 * exact / max(1, len(seqs))


def run_probe_2_binding(stoi, itos):
    print("\n" + "=" * 94)
    print("PROBE 2 (WALL 3: ARBITRARY VARIABLE BINDING) — 1-HOP FACT RECALL (SEEN NOVEL vs 100% OOD)")
    print("=" * 94)
    V = len(stoi)
    rng = random.Random(202)
    tr_seqs, tr_meta = make_1hop_dataset(1400, TRAIN_NAMES, TRAIN_ATTRS, TRAIN_OBJS, stoi, rng)
    tr_qends = [m[0] for m in tr_meta]
    va_seen_seqs, va_seen_meta = make_1hop_dataset(200, TRAIN_NAMES, TRAIN_ATTRS, TRAIN_OBJS, stoi, rng)
    va_ood_seqs, va_ood_meta = make_1hop_dataset(200, OOD_NAMES, OOD_ATTRS, OOD_OBJS, stoi, rng)

    # Pure frequency-based masks (ZERO hardcoded English stop words!)
    tf = collections.Counter(t for s in tr_seqs for t in s)
    N_tr = sum(tf.values())
    seen_vocab = torch.tensor([tf[t] > 0 for t in range(V)], dtype=torch.bool)
    # Any token with corpus frequency < 6.5% (including 0-freq unseen OOD tokens!) is allowed as a WM key
    key_allowed = [(t not in (0, 1) and tf[t] * 1000 < 65 * N_tr) for t in range(V)]
    tail_mask = [(t not in (0, 1) and tf[t] * 1000 < 18 * N_tr) for t in range(V)]

    # 1. Vanilla v12 (NO working memory)
    t0 = time.time()
    tm_v12 = ReasoningTsetlinLM(V=V, wm_engine=None, eos_id=0)
    tm_v12.fit(tm_v12.build_samples(tr_seqs, discover=True), epochs=4, seen_vocab=seen_vocab)
    s12 = eval_binding_exact(tm_v12.predict_next_int, va_seen_seqs, va_seen_meta)
    o12 = eval_binding_exact(tm_v12.predict_next_int, va_ood_seqs, va_ood_meta)
    print(f"  Vanilla v12 (No Working Memory)       | Val-Seen (Novel Pair): {s12:5.1f}% | Val-OOD (100% Unseen): {o12:5.1f}% | {time.time()-t0:4.1f}s")

    # 2. Matched FP32 Gated-DeltaNet (SFT completion loss)
    t0 = time.time()
    dn = train_deltanet_control(tr_seqs, V=V, pad_id=0, steps=180, batch_size=32, lr=3e-3, seed=42, q_ends=tr_qends)
    dn_k = sum(p.numel() for p in dn.parameters()) // 1000
    sdn = eval_binding_exact(lambda p: deltanet_predict_next(dn, p), va_seen_seqs, va_seen_meta)
    odn = eval_binding_exact(lambda p: deltanet_predict_next(dn, p), va_ood_seqs, va_ood_meta)
    print(f"  FP32 Gated-DeltaNet ({dn_k}k, SFT 180st) | Val-Seen (Novel Pair): {sdn:5.1f}% | Val-OOD (100% Unseen): {odn:5.1f}% | {time.time()-t0:4.1f}s")

    # 3. Matched FP32 Causal Transformer (SFT completion loss, 600 steps)
    t0 = time.time()
    tf_m = train_transformer_control(tr_seqs, V=V, pad_id=0, steps=600, batch_size=32, lr=3e-3, seed=42, q_ends=tr_qends)
    tf_k = sum(p.numel() for p in tf_m.parameters()) // 1000
    stf = eval_binding_exact(lambda p: transformer_predict_next(tf_m, p), va_seen_seqs, va_seen_meta)
    otf = eval_binding_exact(lambda p: transformer_predict_next(tf_m, p), va_ood_seqs, va_ood_meta)
    print(f"  FP32 Causal Transformer ({tf_k}k, 600st) | Val-Seen (Novel Pair): {stf:5.1f}% | Val-OOD (100% Unseen): {otf:5.1f}% | {time.time()-t0:4.1f}s")

    # 4. v13 + Pure-Int Holographic HDC XOR-Binding Working Memory (D=1024 bipolar bits)
    t0 = time.time()
    hdc = PureIntHDCWorkingMemory(V=V, key_allowed=key_allowed, dim=1024, seed=123)
    tm_hdc = ReasoningTsetlinLM(V=V, wm_engine=hdc, eos_id=0)
    tm_hdc.fit(tm_hdc.build_samples(tr_seqs, discover=True), epochs=4, seen_vocab=seen_vocab, drop_tok_mask=tail_mask)
    shdc = eval_binding_exact(tm_hdc.predict_next_int, va_seen_seqs, va_seen_meta)
    ohdc = eval_binding_exact(tm_hdc.predict_next_int, va_ood_seqs, va_ood_meta)
    print(f"  v13 Tsetlin + 1024b HDC XOR-Binding WM| Val-Seen (Novel Pair): {shdc:5.1f}% | Val-OOD (100% Unseen): {ohdc:5.1f}% | {time.time()-t0:4.1f}s")

    # 5. v13 + Pure-Int Exact CAM Pointer Working Memory (~256B SRAM)
    t0 = time.time()
    cam = ExactCAMWorkingMemory(key_allowed=key_allowed)
    tm_cam = ReasoningTsetlinLM(V=V, wm_engine=cam, eos_id=0)
    tm_cam.fit(tm_cam.build_samples(tr_seqs, discover=True), epochs=4, seen_vocab=seen_vocab, drop_tok_mask=tail_mask)
    scam = eval_binding_exact(tm_cam.predict_next_int, va_seen_seqs, va_seen_meta)
    ocam = eval_binding_exact(tm_cam.predict_next_int, va_ood_seqs, va_ood_meta)
    print(f"  v13 Tsetlin + Exact CAM Pointer WM    | Val-Seen (Novel Pair): {scam:5.1f}% | Val-OOD (100% Unseen): {ocam:5.1f}% | {time.time()-t0:4.1f}s")

    # Show 2 live zero-shot OOD traces!
    print("\n  Sample Zero-Shot 100% Unseen-Entity Probes (v13 CAM-WM):")
    for idx in range(2):
        s = va_ood_seqs[idx]
        q_end, ans_ids, _ = va_ood_meta[idx]
        pref = list(s[:q_end])
        gen = []
        for _ in range(len(ans_ids)):
            nxt = tm_cam.predict_next_int(pref)
            gen.append(nxt)
            pref.append(nxt)
        p_txt = " ".join(itos[x] for x in s[1:q_end])
        g_txt = " ".join(itos[x] for x in gen)
        a_txt = " ".join(itos[x] for x in ans_ids)
        print(f"    Prompt: {p_txt}")
        print(f"      -> Pred: {g_txt!r} (True: {a_txt!r})")


def run_probe_3_multihop(stoi, itos, mode: str = "3"):
    if mode in ("3", "3a"):
        print("\n" + "=" * 94)
        print("PROBE 3 (WALL 2 + WALL 3) — 2-HOP TRANSITIVE DEDUCTION: DIRECT vs HORIZONTAL <thought>")
        print("=" * 94)
    V = len(stoi)

    if mode in ("3", "3a"):
        rng = random.Random(303)
        # --- 3A: Direct 1-Step Answer (NO scratchpad) ---
        tr_d, tr_dm = make_2hop_dataset(1400, TRAIN_NAMES, TRAIN_ATTRS, TRAIN_OBJS, TRAIN_DOORS, stoi, rng, with_thought=False)
        tr_dq = [m[0] for m in tr_dm]
        vs_d, ms_d = make_2hop_dataset(200, TRAIN_NAMES, TRAIN_ATTRS, TRAIN_OBJS, TRAIN_DOORS, stoi, rng, with_thought=False)
        vo_d, mo_d = make_2hop_dataset(200, OOD_NAMES, OOD_ATTRS, OOD_OBJS, OOD_DOORS, stoi, rng, with_thought=False)

        tf_d = collections.Counter(t for s in tr_d for t in s)
        N_d = sum(tf_d.values())
        seen_d = torch.tensor([tf_d[t] > 0 for t in range(V)], dtype=torch.bool)
        key_d = [(t not in (0, 1) and tf_d[t] * 1000 < 50 * N_d) for t in range(V)]
        tail_d = [(t not in (0, 1) and tf_d[t] * 1000 < 18 * N_d) for t in range(V)]

        print("  [3A] Direct 2-Hop (No Scratchpad — single forward step after '?'):")
        t0 = time.time()
        dn_d = train_deltanet_control(tr_d, V=V, pad_id=0, steps=180, batch_size=32, lr=3e-3, seed=42, q_ends=tr_dq)
        sdn = eval_binding_exact(lambda p: deltanet_predict_next(dn_d, p), vs_d, ms_d, max_gen=1)
        odn = eval_binding_exact(lambda p: deltanet_predict_next(dn_d, p), vo_d, mo_d, max_gen=1)
        print(f"    FP32 Gated-DeltaNet (Direct, SFT)  | Val-Seen: {sdn:5.1f}% | Val-OOD (100% Unseen): {odn:5.1f}% | {time.time()-t0:4.1f}s")

        t0 = time.time()
        tf_d_m = train_transformer_control(tr_d, V=V, pad_id=0, steps=600, batch_size=32, lr=3e-3, seed=42, q_ends=tr_dq)
        stfd = eval_binding_exact(lambda p: transformer_predict_next(tf_d_m, p), vs_d, ms_d, max_gen=1)
        otfd = eval_binding_exact(lambda p: transformer_predict_next(tf_d_m, p), vo_d, mo_d, max_gen=1)
        print(f"    FP32 Causal Transformer (Direct)   | Val-Seen: {stfd:5.1f}% | Val-OOD (100% Unseen): {otfd:5.1f}% | {time.time()-t0:4.1f}s")

        t0 = time.time()
        cam_d = ExactCAMWorkingMemory(key_allowed=key_d)
        tm_d = ReasoningTsetlinLM(V=V, wm_engine=cam_d, eos_id=0)
        tm_d.fit(tm_d.build_samples(tr_d, discover=True), epochs=4, seen_vocab=seen_d, drop_tok_mask=tail_d)
        sc_d = eval_binding_exact(tm_d.predict_next_int, vs_d, ms_d, max_gen=1)
        oc_d = eval_binding_exact(tm_d.predict_next_int, vo_d, mo_d, max_gen=1)
        print(f"    v13 Tsetlin + CAM-WM (Direct)      | Val-Seen: {sc_d:5.1f}% | Val-OOD (100% Unseen): {oc_d:5.1f}% | {time.time()-t0:4.1f}s")

    if mode in ("3", "3b"):
        # --- 3B: Horizontal <thought> Scratchpad (Trading Vertical Depth for Horizontal Token Steps!) ---
        rng_t = random.Random(303)
        tr_t, tr_tm = make_2hop_dataset(1400, TRAIN_NAMES, TRAIN_ATTRS, TRAIN_OBJS, TRAIN_DOORS, stoi, rng_t, with_thought=True)
        tr_tq = [m[0] for m in tr_tm]
        vs_t, ms_t = make_2hop_dataset(200, TRAIN_NAMES, TRAIN_ATTRS, TRAIN_OBJS, TRAIN_DOORS, stoi, rng_t, with_thought=True)
        vo_t, mo_t = make_2hop_dataset(200, OOD_NAMES, OOD_ATTRS, OOD_OBJS, OOD_DOORS, stoi, rng_t, with_thought=True)

        tf_t = collections.Counter(t for s in tr_t for t in s)
        N_t = sum(tf_t.values())
        seen_t = torch.tensor([tf_t[t] > 0 for t in range(V)], dtype=torch.bool)
        key_t = [(t not in (0, 1) and tf_t[t] * 1000 < 50 * N_t) for t in range(V)]
        tail_t = [(t not in (0, 1) and tf_t[t] * 1000 < 18 * N_t) for t in range(V)]

        print("\n  [3B] Horizontal <thought> Scratchpad (Shallow Depth-2 -> Multi-Step State Machine):")
        t0 = time.time()
        tm_v12_t = ReasoningTsetlinLM(V=V, wm_engine=None, eos_id=0)
        tm_v12_t.fit(tm_v12_t.build_samples(tr_t, discover=True), epochs=4, seen_vocab=seen_t)
        sv12 = eval_binding_exact(tm_v12_t.predict_next_int, vs_t, ms_t, max_gen=8)
        ov12 = eval_binding_exact(tm_v12_t.predict_next_int, vo_t, mo_t, max_gen=8)
        print(f"    Vanilla v12 + <thought> (No WM)    | Val-Seen: {sv12:5.1f}% | Val-OOD (100% Unseen): {ov12:5.1f}% | {time.time()-t0:4.1f}s")

        t0 = time.time()
        dn_t = train_deltanet_control(tr_t, V=V, pad_id=0, steps=180, batch_size=32, lr=3e-3, seed=42, q_ends=tr_tq)
        sdnt = eval_binding_exact(lambda p: deltanet_predict_next(dn_t, p), vs_t, ms_t, max_gen=8)
        odnt = eval_binding_exact(lambda p: deltanet_predict_next(dn_t, p), vo_t, mo_t, max_gen=8)
        print(f"    FP32 Gated-DeltaNet + <thought>    | Val-Seen: {sdnt:5.1f}% | Val-OOD (100% Unseen): {odnt:5.1f}% | {time.time()-t0:4.1f}s")

        t0 = time.time()
        tf_t_m = train_transformer_control(tr_t, V=V, pad_id=0, steps=600, batch_size=32, lr=3e-3, seed=42, q_ends=tr_tq)
        stft = eval_binding_exact(lambda p: transformer_predict_next(tf_t_m, p), vs_t, ms_t, max_gen=8)
        otft = eval_binding_exact(lambda p: transformer_predict_next(tf_t_m, p), vo_t, mo_t, max_gen=8)
        print(f"    FP32 Causal Transformer + <thought>| Val-Seen: {stft:5.1f}% | Val-OOD (100% Unseen): {otft:5.1f}% | {time.time()-t0:4.1f}s")

        t0 = time.time()
        hdc_t = PureIntHDCWorkingMemory(V=V, key_allowed=key_t, dim=1024, seed=123)
        tm_hdct = ReasoningTsetlinLM(V=V, wm_engine=hdc_t, eos_id=0)
        tm_hdct.fit(tm_hdct.build_samples(tr_t, discover=True), epochs=4, seen_vocab=seen_t, drop_tok_mask=tail_t)
        shdct = eval_binding_exact(tm_hdct.predict_next_int, vs_t, ms_t, max_gen=8)
        ohdct = eval_binding_exact(tm_hdct.predict_next_int, vo_t, mo_t, max_gen=8)
        print(f"    v13 + 1024b HDC XOR + <thought>    | Val-Seen: {shdct:5.1f}% | Val-OOD (100% Unseen): {ohdct:5.1f}% | {time.time()-t0:4.1f}s")

        t0 = time.time()
        cam_t = ExactCAMWorkingMemory(key_allowed=key_t)
        tm_camt = ReasoningTsetlinLM(V=V, wm_engine=cam_t, eos_id=0)
        tm_camt.fit(tm_camt.build_samples(tr_t, discover=True), epochs=4, seen_vocab=seen_t, drop_tok_mask=tail_t)
        scamt = eval_binding_exact(tm_camt.predict_next_int, vs_t, ms_t, max_gen=8)
        ocamt = eval_binding_exact(tm_camt.predict_next_int, vo_t, mo_t, max_gen=8)
        print(f"    v13 + Exact CAM-WM + <thought>     | Val-Seen: {scamt:5.1f}% | Val-OOD (100% Unseen): {ocamt:5.1f}% | {time.time()-t0:4.1f}s")

        # Print live autoregressive 2-hop <thought> chains on 100% UNSEEN entities!
        print("\n  Sample Autonomous 2-Hop <thought> Traces on 100% Unseen Entities (v13 CAM-WM, ZERO Floats):")
        for idx in range(3):
            s = vo_t[idx]
            q_end, tgt_id, _ = mo_t[idx]
            pref = list(s[:q_end])
            gen = []
            for _ in range(8):
                nxt = tm_camt.predict_next_int(pref)
                if nxt == 0:
                    break
                gen.append(nxt)
                pref.append(nxt)
            p_txt = " ".join(itos[x] for x in s[1:q_end])
            g_txt = " ".join(itos[x] for x in gen)
            print(f"    Prompt: {p_txt}")
            print(f"      -> Rollout: {g_txt}   [True answer: {itos[tgt_id]}]")

        print("\n  Sample Autonomous 2-Hop <thought> Traces on 100% Unseen Entities (v13 1024b HDC-WM, ZERO Floats):")
        for idx in range(2):
            s = vo_t[idx]
            q_end, tgt_id, _ = mo_t[idx]
            pref = list(s[:q_end])
            gen = []
            for _ in range(8):
                nxt = tm_hdct.predict_next_int(pref)
                if nxt == 0:
                    break
                gen.append(nxt)
                pref.append(nxt)
            p_txt = " ".join(itos[x] for x in s[1:q_end])
            g_txt = " ".join(itos[x] for x in gen)
            print(f"    Prompt: {p_txt}")
            print(f"      -> Rollout: {g_txt}   [True answer: {itos[tgt_id]}]")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", choices=["all", "1", "2", "3", "3a", "3b"], default="all")
    args = parser.parse_args()
    t_all = time.time()
    stoi, itos = build_binding_vocab()
    if args.probe in ("all", "1"):
        run_probe_1_dyck2()
    if args.probe in ("all", "2"):
        run_probe_2_binding(stoi, itos)
    if args.probe in ("all", "3", "3a", "3b"):
        run_probe_3_multihop(stoi, itos, mode="3" if args.probe == "all" else args.probe)
    print(f"\nTotal v13 Reasoning & Binding Probe Runtime ({args.probe}): {time.time() - t_all:.1f}s")
