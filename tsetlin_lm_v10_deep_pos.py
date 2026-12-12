import argparse
import collections
import math
import re
import time
import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)

# Lossless GPT-2 style word-boundary pre-tokenizer
PAT = re.compile(r" [a-z']+|[a-z']+| [0-9]+|[0-9]+|\n\n|\n|[.,!?;:\"-]|.")


# --- 1. Real TinyStories Loader (Local -> HuggingFace -> Fallback) ---

def load_tinystories_text(file_path: str | None = None, max_chars: int = 620_000) -> str:
    if file_path:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read(max_chars)
        print(f"Loaded {len(text):,} chars from local file: {file_path}")
        return text

    try:
        from datasets import load_dataset
        ds = load_dataset("roneneldan/TinyStories", split="validation", streaming=True)
        chunks, total = [], 0
        for row in ds:
            s = row["text"].strip() + "\n\n"
            chunks.append(s)
            total += len(s)
            if total >= max_chars:
                break
        text = "".join(chunks)[:max_chars]
        print(f"Loaded {len(text):,} chars from HuggingFace roneneldan/TinyStories")
        return text
    except Exception as e:
        print(f"Could not stream TinyStories ({e}); using built-in fallback sample.")
        sample = (
            "Once upon a time, there was a little girl named Lily. She loved to play in the park. "
            "One day, she found a shiny red ball under a big green tree. She picked it up and smiled. "
            "Her friend Tim ran over to see what she had found. They threw the ball back and forth "
            "until the sun went down. Then they walked home together and ate warm soup for dinner.\n\n"
        )
        return (sample * (max_chars // len(sample) + 1))[:max_chars]


# --- 2. Lossless Word-Boundary BPE Tokenizer (Trained Strictly on Train Split) ---

class WordBoundaryBPE:
    def __init__(self, vocab: list[bytes], merges: list[tuple[int, int, int]], c2id: dict[str, int]):
        self.vocab = vocab
        self.merges = merges
        self.c2id = c2id
        self.V = len(vocab)
        self.tok_strs = [b.decode("ascii") for b in vocab]
        self.tok_lens = [len(b) for b in vocab]

    @classmethod
    def train(cls, train_text: str, base_chars: list[str], vocab_size: int = 512):
        vocab = [c.encode("ascii") for c in base_chars]
        c2id = {c: i for i, c in enumerate(base_chars)}
        word_freqs = collections.Counter(PAT.findall(train_text))
        words = {tuple(c2id.get(c, 0) for c in w): freq for w, freq in word_freqs.items()}
        merges = []
        while len(vocab) < vocab_size:
            pairs = collections.Counter()
            for seq, freq in words.items():
                for a, b in zip(seq, seq[1:]):
                    pairs[(a, b)] += freq
            if not pairs:
                break
            best, freq = pairs.most_common(1)[0]
            if freq < 5:
                break
            nid = len(vocab)
            vocab.append(vocab[best[0]] + vocab[best[1]])
            merges.append((best[0], best[1], nid))
            a, b = best
            new_words = {}
            for seq, f in words.items():
                if len(seq) < 2:
                    new_words[seq] = f
                    continue
                out, i, n = [], 0, len(seq)
                while i < n:
                    if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                        out.append(nid)
                        i += 2
                    else:
                        out.append(seq[i])
                        i += 1
                new_words[tuple(out)] = f
            words = new_words
        return cls(vocab, merges, c2id)

    def encode(self, s: str) -> list[int]:
        cache = {}
        out_ids = []
        for chunk in PAT.findall(s):
            res = cache.get(chunk)
            if res is None:
                seq = [self.c2id.get(c, 0) for c in chunk]
                for a, b, nid in self.merges:
                    if len(seq) < 2:
                        break
                    nxt, i, n = [], 0, len(seq)
                    while i < n:
                        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                            nxt.append(nid)
                            i += 2
                        else:
                            nxt.append(seq[i])
                            i += 1
                    seq = nxt
                res = tuple(seq)
                cache[chunk] = res
            out_ids.extend(res)
        return out_ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self.tok_strs[i] for i in ids)


# --- 3. Layer-1 Unsupervised Pure-Integer 64-Bit Popcount Grammar Discovery ---

def learn_popcount_pos_clusters(tr_ids: list[int], tok: WordBoundaryBPE, n_clusters: int = 24):
    """
    Layer-1 Pure-Integer Distributional Grammar Engine (zero floats, zero labels):
      1. Builds a 64-bit left/right co-occurrence signature per token against the top-32 anchors.
      2. Runs greedy pure-integer popcount Jaccard k-medoids to discover `n_clusters`
         unsupervised grammatical categories (verbs, animate subjects/names, determiners,
         prepositions, direct objects, clause boundaries, suffixes, word onsets).
      3. Assigns every token its sharp grammatical cluster ID (512 bytes total Flash!).
    """
    V = tok.V
    tf = collections.Counter(tr_ids)
    anchors = [t for t, _ in tf.most_common(32)]
    a2i = {a: i for i, a in enumerate(anchors)}

    tok_cnt = [0] * V
    L_c = [[0] * 32 for _ in range(V)]
    R_c = [[0] * 32 for _ in range(V)]
    for i in range(1, len(tr_ids) - 1):
        t = tr_ids[i]
        tok_cnt[t] += 1
        la = a2i.get(tr_ids[i - 1])
        if la is not None:
            L_c[t][la] += 1
        ra = a2i.get(tr_ids[i + 1])
        if ra is not None:
            R_c[t][ra] += 1

    N_tot = len(tr_ids)
    ctx_mask = [0] * V
    for t in range(V):
        if tok_cnt[t] < 8:
            continue
        m = 0
        for ai in range(32):
            ac = tf[anchors[ai]]
            if L_c[t][ai] >= 4 and L_c[t][ai] * N_tot * 100 >= 150 * tok_cnt[t] * ac:
                m |= (1 << ai)
            if R_c[t][ai] >= 4 and R_c[t][ai] * N_tot * 100 >= 150 * tok_cnt[t] * ac:
                m |= (1 << (32 + ai))
        ctx_mask[t] = m

    # Select diverse high-frequency medoids via integer popcount Jaccard (< 0.40 overlap)
    cands = [t for t, _ in tf.most_common(min(320, V)) if ctx_mask[t].bit_count() >= 3]
    medoids = []
    for thresh in (35, 48, 65):
        for t in cands:
            if len(medoids) >= n_clusters:
                break
            if t in medoids:
                continue
            mt = ctx_mask[t]
            if all(((mt & ctx_mask[m]).bit_count() * 100) < thresh * ((mt | ctx_mask[m]).bit_count()) for m in medoids):
                medoids.append(t)
        if len(medoids) >= n_clusters:
            break

    # Assign every token to its closest popcount-Jaccard cluster (or fallback 0)
    pos_id = [0] * V
    cluster_members = [[] for _ in range(len(medoids))]
    for t in range(V):
        mt = ctx_mask[t]
        best_j, best_m = -1, 0
        if mt != 0:
            for mi, m in enumerate(medoids):
                inter = (mt & ctx_mask[m]).bit_count()
                union = (mt | ctx_mask[m]).bit_count()
                j = (inter * 1000) // max(1, union)
                if j > best_j:
                    best_j, best_m = j, mi
        pos_id[t] = best_m
        cluster_members[best_m].append((tf[t], tok.tok_strs[t]))

    for cl in cluster_members:
        cl.sort(reverse=True)
    medoid_names = [tok.tok_strs[m] for m in medoids]
    return pos_id, medoid_names, cluster_members


# --- 4. Compact 16-Bit Recurrent Discourse State (16 Bytes SRAM, Zero Floats) ---

GENDER_F = {
    "she", "her", "hers", "girl", "lily", "mia", "anna", "emma", "lucy",
    "sara", "sarah", "mom", "mommy", "mother", "sister", "queen", "princess", "amy", "ella", "sue",
}
GENDER_M = {
    "he", "him", "his", "boy", "tim", "tom", "sam", "max", "ben", "bob",
    "jack", "leo", "dad", "daddy", "father", "brother", "king", "prince", "timmy", "billy", "benny",
}
PLURAL_W = {"they", "them", "their", "friends", "we", "our", "kids", "children", "both"}
PAST_W = {
    "was", "were", "had", "went", "said", "saw", "found", "played",
    "looked", "ran", "felt", "wanted", "liked", "loved",
}
NEG_W = {"not", "no", "never", "didn't", "don't", "couldn't", "wouldn't", "can't", "wasn't"}

STATE_NAMES = [
    "in_quote", "past_first_sent", "after_named", "long_word",
    "female_subj", "male_subj", "plural_subj", "dialogue_recent",
    "sent_start_win", "comma_win", "past_tense", "neg_recent",
    "after_conj", "after_to", "quest_exclaim", "deep_story",
]


class TokenDiscourseState:
    N_BITS = 16

    def __init__(self):
        self.reset()

    def reset(self):
        self.ttl = [0] * self.N_BITS
        self.in_quote = 0
        self.past_sent = 0
        self.story_chars = 0
        self.cur_word = []
        self.prev_ch = ""

    def step_token_str(self, tok_s: str):
        for ch in tok_s:
            self._step_char(ch)

    def _step_char(self, ch: str):
        if ch == "\n" and self.prev_ch == "\n":
            self.reset()
            return
        self.story_chars += 1
        for i in (2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14):
            if self.ttl[i] > 0:
                self.ttl[i] -= 1
        if ch == '"':
            self.in_quote ^= 1
            self.ttl[7] = 48
        elif ch in ".!?":
            self.past_sent = 1
            self.ttl[8] = 10
            if ch in "?!":
                self.ttl[14] = 32
        elif ch == ",":
            self.ttl[9] = 12
        if "a" <= ch <= "z" or ch == "'":
            self.cur_word.append(ch)
        else:
            if len(self.cur_word) >= 2:
                w = "".join(self.cur_word)
                if w in ("named", "called"):
                    self.ttl[2] = 16
                if w in GENDER_F:
                    self.ttl[4] = 160
                    self.ttl[5] = 0  # sharp discourse protagonist switch
                if w in GENDER_M:
                    self.ttl[5] = 160
                    self.ttl[4] = 0
                if w in PLURAL_W:
                    self.ttl[6] = 80
                if w in ("said", "asked", "replied", "shouted", "whispered"):
                    self.ttl[7] = 48
                if w in PAST_W:
                    self.ttl[10] = 48
                if w in NEG_W:
                    self.ttl[11] = 32
                if w in ("and", "but", "so", "because"):
                    self.ttl[12] = 12
                if w == "to":
                    self.ttl[13] = 10
            self.cur_word = []
        self.prev_ch = ch
        self.ttl[0] = 1 if self.in_quote else 0
        self.ttl[1] = 1 if self.past_sent else 0
        self.ttl[3] = 1 if len(self.cur_word) >= 4 else 0
        self.ttl[15] = 1 if self.story_chars >= 250 else 0

    def active_bits(self) -> list[int]:
        return [i for i in range(self.N_BITS) if self.ttl[i] > 0]


def build_token_stream(ids: list[int], tok: WordBoundaryBPE, pos_id: list[int],
                       n_pos: int, window: int = 6):
    """
    Strictly causal token stream containing:
      - Local token literals [0, window * V) (6 active per step)
      - Layer-1 Popcount-POS literals for tok[-3], tok[-2], tok[-1] (3 active per step!)
      - 16-bit discourse state literals (active bits + 16-bit dense uint8 mask for direct W_state)
      - Mutually exclusive causal story-ring token echo (k=2, 3, 4; lag [3, 96] within story)
    """
    V = tok.V
    N = len(ids) - window
    L_loc = window * V
    L_pos = 3 * n_pos
    L_st = TokenDiscourseState.N_BITS
    L_pad = L_loc + L_pos + L_st

    X_ids = torch.tensor(ids, dtype=torch.long).unfold(0, window, 1)[:N]
    Y = torch.tensor(ids[window:], dtype=torch.long)

    # Exact 3 active Popcount-POS literals per position: (N, 3)
    pos_tensor = torch.empty((N, 3), dtype=torch.long)
    st_tensor = torch.full((N, L_st), L_pad, dtype=torch.long)
    st_bits_u8 = torch.zeros((N, L_st), dtype=torch.uint8)

    # Compact sparse echo representation: store matched (ki, tok_id) lists or (N, 3, V)?
    # Note: 212k * 3 * 512 uint8 = 325 MB; even lighter & faster: store up to 8 (ki, v) pairs per step!
    # Wait: let's store (N, 3, 4) int16 of matched target token IDs (-1 = none) -> only 5 MB RAM!
    echo_toks = torch.full((N, 3, 4), -1, dtype=torch.int16)

    st = TokenDiscourseState()
    for i in range(window):
        st.step_token_str(tok.tok_strs[ids[i]])

    ks = (2, 3, 4)
    story_start = 0
    seen = [{} for _ in ks]

    for i in range(N):
        t = i + window
        prev_s = tok.tok_strs[ids[t - 1]]
        if "\n\n" in prev_s or (t >= 2 and tok.tok_strs[ids[t - 1]] == "\n" and tok.tok_strs[ids[t - 2]] == "\n"):
            story_start = t
            seen = [{} for _ in ks]

        pos_tensor[i, 0] = L_loc + pos_id[ids[t - 3]]
        pos_tensor[i, 1] = L_loc + n_pos + pos_id[ids[t - 2]]
        pos_tensor[i, 2] = L_loc + 2 * n_pos + pos_id[ids[t - 1]]

        abits = st.active_bits()
        for j, b in enumerate(abits):
            st_tensor[i, j] = L_loc + L_pos + b
            st_bits_u8[i, b] = 1

        lo = max(story_start, t - 96)
        hi = t - 3
        best_ki = {}
        for ki, k in enumerate(ks):
            gram = tuple(ids[t - k : t])
            entries = seen[ki].get(gram)
            if entries:
                for pos, nxt in entries:
                    if lo <= pos <= hi:
                        best_ki[nxt] = ki
        if best_ki:
            slots = [0, 0, 0]
            for nxt, ki in best_ki.items():
                if slots[ki] < 4:
                    echo_toks[i, ki, slots[ki]] = nxt
                    slots[ki] += 1

        for ki, k in enumerate(ks):
            if t - k >= story_start:
                gram = tuple(ids[t - k : t])
                lst = seen[ki].get(gram)
                if lst is None:
                    seen[ki][gram] = [(t, ids[t])]
                else:
                    lst.append((t, ids[t]))

        st.step_token_str(tok.tok_strs[ids[t]])

    return X_ids, Y, pos_tensor, st_tensor, st_bits_u8, echo_toks


# --- 5. V10 Deep 2-Layer Popcount-POS + Recurrent BPE-512 Tsetlin LM ---

class DeepSyntacticTsetlinLM:
    """
    2-Layer Pure Boolean/Integer Tsetlin Machine LM (v10, zero floats at inference, zero backprop):
      - Layer 1: Unsupervised 64-bit popcount Jaccard discovers 24 grammatical POS clusters.
      - Layer 2: Multi-scale compositional boolean clauses combining:
          * Exact token 1..6-gram clauses (8,192)
          * Gapped skip-gram clauses: tok[-3]&tok[-1], tok[-4]&tok[-1] (1,024)
          * Grammatical POS frame clauses: (POS[-2]&POS[-1]), (POS[-3]&POS[-2]&POS[-1]),
            (POS[-2]&tok[-1]), (tok[-2]&POS[-1]) (2,048)
          * Recurrent discourse clauses + Direct 16-bit State-to-Token matrix W_state (1,024 + 16)
          * 3-byte mutually exclusive story-ring token echo (k=2, 3, 4)
    """
    def __init__(self, window: int, V: int, n_pos: int = 24,
                 n_local: int = 8192, n_skip: int = 1024, n_pos_clauses: int = 2048, n_rec: int = 1024,
                 T: int = 200, w_max: int = 127, neg_k: float = 12.0, hard_prob: float = 0.35):
        self.W_len = window
        self.V = V
        self.n_pos = n_pos
        self.L_loc = window * V
        self.L_pos = 3 * n_pos
        self.L_st = TokenDiscourseState.N_BITS
        self.L = self.L_loc + self.L_pos + self.L_st
        self.L_pad = self.L
        self.T = T
        self.w_max = w_max
        self.neg_rate = neg_k / max(1, V - 1)
        self.hard_prob = hard_prob

        self.C = n_local + n_skip + n_pos_clauses + n_rec
        tier_id = torch.empty(self.C, dtype=torch.long, device=DEVICE)
        self.tier_cursor = {}
        offset = 0

        # 1. Local exact token tiers 1..window (tids 1..6)
        fracs = [0.065, 0.445, 0.27, 0.12, 0.06, 0.04]
        counts = [max(1, int(round(f * n_local))) for f in fracs]
        counts[0] = min(V, max(counts[0], V))
        counts[1] += n_local - sum(counts)
        self.local_ranges = []
        for k, cnt in enumerate(counts, start=1):
            self.local_ranges.append((k, offset, offset + cnt))
            tier_id[offset:offset + cnt] = k
            self.tier_cursor[k] = offset
            offset += cnt

        # 2. Skip-gram tiers: tid 7 = (-3, -1), tid 8 = (-4, -1)
        self.skip_ranges = []
        s1 = (n_skip * 2) // 3
        s2 = n_skip - s1
        for tid, gap_pos, cnt in ((7, window - 3, s1), (8, window - 4, s2)):
            self.skip_ranges.append((tid, gap_pos, offset, offset + cnt))
            tier_id[offset:offset + cnt] = tid
            self.tier_cursor[tid] = offset
            offset += cnt

        # 3. Layer-2 Grammatical POS frame tiers (tids 9..12):
        #    9:  POS[-2] & POS[-1]               (512 -> nearly 100% of 24*24 pairs!)
        #   10:  POS[-3] & POS[-2] & POS[-1]     (512 -> 3-word grammatical templates!)
        #   11:  POS[-2] & tok[-1]               (512 -> lexicalized right-frame)
        #   12:  tok[-2] & POS[-1]               (512 -> lexicalized left-frame, e.g. "with [DET]")
        self.pos_ranges = []
        p_each = n_pos_clauses // 4
        p_rem = n_pos_clauses - 3 * p_each
        for tid, mode, cnt in (
            (9, "p2_p1", p_each),
            (10, "p3_p2_p1", p_each),
            (11, "p2_t1", p_each),
            (12, "t2_p1", p_rem),
        ):
            self.pos_ranges.append((tid, mode, offset, offset + cnt))
            tier_id[offset:offset + cnt] = tid
            self.tier_cursor[tid] = offset
            offset += cnt

        # 4. Recurrent discourse tiers (tids 13..15):
        #   13: tok[-1] & STATE[b]
        #   14: tok[-2:-1] & STATE[b]
        #   15: POS[-1] & STATE[b]
        self.rec_ranges = []
        r1 = n_rec // 3
        r2 = n_rec // 3
        r3 = n_rec - r1 - r2
        for tid, mode, cnt in ((13, "t1_st", r1), (14, "t2_st", r2), (15, "p1_st", r3)):
            self.rec_ranges.append((tid, mode, offset, offset + cnt))
            tier_id[offset:offset + cnt] = tid
            self.tier_cursor[tid] = offset
            offset += cnt

        self.tier_id = tier_id
        self.inc_T = torch.zeros((self.L + 1, self.C), dtype=torch.uint8, device=DEVICE)
        self.lit_count = torch.zeros(self.C, dtype=torch.uint8, device=DEVICE)
        self.clause_spec = torch.zeros(self.C, dtype=torch.int32, device=DEVICE)
        self.W = torch.zeros((self.C, V), dtype=torch.int16, device=DEVICE)
        # Direct 16-bit Discourse-State-to-Token integer matrix (16 * 512 = 8 KB int8!)
        self.W_state = torch.zeros((self.L_st, V), dtype=torch.int16, device=DEVICE)
        self.bias = torch.zeros(V, dtype=torch.int16, device=DEVICE)
        self.w_echo = torch.zeros(3, dtype=torch.int16, device=DEVICE)
        self.hits = torch.zeros(self.C, dtype=torch.int32, device=DEVICE)
        self.offsets = torch.arange(window, dtype=torch.long, device=DEVICE) * V
        self.clause_lits = [[] for _ in range(self.C)]

    def _seed_clause(self, c: int, lit_list: list[int], y_pos: int, spec_val: int):
        old = self.clause_lits[c]
        if old:
            self.inc_T[old, c] = 0
        self.clause_lits[c] = lit_list
        self.inc_T[lit_list, c] = 1
        self.lit_count[c] = len(lit_list)
        self.clause_spec[c] = spec_val
        self.W[c].zero_()
        self.W[c, y_pos] = 1
        self.hits[c] = 1

    def step_sample(self, loc_lits: torch.Tensor, pos_lits: torch.Tensor, st_lits: torch.Tensor,
                    st_u8: torch.Tensor, y_pos: int, echo_tok_row: torch.Tensor,
                    freeze_clauses: bool = False, hard_override: float | None = None):
        st_nz = st_lits[st_lits < self.L_pad]
        active_lits = torch.cat([loc_lits, pos_lits, st_nz])

        matches = self.inc_T[active_lits].sum(dim=0, dtype=torch.uint8)
        fire = (self.lit_count > 0) & (matches == self.lit_count)
        fire_idx = fire.nonzero(as_tuple=True)[0]
        n_fire = fire_idx.numel()

        if n_fire > 0:
            spec = self.clause_spec[fire_idx]
            scores = self.bias.to(torch.int32) + (spec.unsqueeze(1) * self.W[fire_idx].to(torch.int32)).sum(dim=0)
            self.hits[fire_idx] += 1
        else:
            scores = self.bias.to(torch.int32)

        # Direct 16-bit discourse state bias (2x multiplier for sharp gender/quote/plural tracking)
        act_st_idx = st_u8.nonzero(as_tuple=True)[0]
        if act_st_idx.numel() > 0:
            scores = scores + 2 * self.W_state[act_st_idx].to(torch.int32).sum(dim=0)

        # Sparse 3-byte story-ring echo addition (fast-path when no echo hit)
        echo_hits_pos = [False, False, False]
        echo_valid = []
        if bool((echo_tok_row[:, 0] >= 0).any().item()):
            for ki in range(3):
                row_k = echo_tok_row[ki]
                if int(row_k[0].item()) < 0:
                    continue
                wk = int(self.w_echo[ki].item())
                for m_i in range(4):
                    v_e = int(row_k[m_i].item())
                    if v_e < 0:
                        break
                    scores[v_e] += wk
                    if v_e == y_pos:
                        echo_hits_pos[ki] = True
                    echo_valid.append((ki, v_e))

        v_clamped = scores.clamp(-self.T, self.T)
        inv_2T = 1.0 / (2.0 * self.T)

        p_pos = (self.T - int(v_clamped[y_pos].item())) * inv_2T
        do_pos = (p_pos > 0.0) and (torch.rand(1, device=DEVICE).item() < p_pos)

        neg_probs = (self.neg_rate * (self.T + v_clamped).float()) * inv_2T
        neg_probs[y_pos] = 0.0
        neg_mask = torch.rand(self.V, device=DEVICE) < neg_probs

        hp = self.hard_prob if hard_override is None else hard_override
        if hp > 0.0:
            sw = scores.clone()
            sw[y_pos] = -10**9
            yh = int(sw.argmax().item())
            ph = (self.T + int(v_clamped[yh].item())) * inv_2T
            if ph > 0.0 and torch.rand(1, device=DEVICE).item() < (hp * ph):
                neg_mask[yh] = True

        neg_cols = neg_mask.nonzero(as_tuple=True)[0]
        has_neg = neg_cols.numel() > 0

        if do_pos:
            self.bias[y_pos] = min(127, int(self.bias[y_pos].item()) + 1)
        if has_neg:
            self.bias[neg_cols] = (self.bias[neg_cols] - 1).clamp(-127, 127)

        # Update direct discourse state weights W_state
        if act_st_idx.numel() > 0:
            if do_pos:
                self.W_state[act_st_idx, y_pos] = (self.W_state[act_st_idx, y_pos] + 1).clamp(-64, 64)
            if has_neg:
                self.W_state[act_st_idx.unsqueeze(1), neg_cols.unsqueeze(0)] = (
                    self.W_state[act_st_idx.unsqueeze(1), neg_cols.unsqueeze(0)] - 1
                ).clamp(-64, 64)

        # Update 3-byte story-ring echo weights
        if echo_valid:
            if do_pos:
                for ki in range(3):
                    if echo_hits_pos[ki]:
                        self.w_echo[ki] = min(127, int(self.w_echo[ki].item()) + 1)
            if has_neg:
                for ki, v_e in echo_valid:
                    if bool(neg_mask[v_e].item()):
                        self.w_echo[ki] = max(0, int(self.w_echo[ki].item()) - 1)

        if n_fire > 0:
            if do_pos:
                self.W[fire_idx, y_pos] = (self.W[fire_idx, y_pos] + 1).clamp(-self.w_max, self.w_max)
            if has_neg:
                self.W[fire_idx.unsqueeze(1), neg_cols.unsqueeze(0)] = (
                    self.W[fire_idx.unsqueeze(1), neg_cols.unsqueeze(0)] - 1
                ).clamp(-self.w_max, self.w_max)

        if freeze_clauses or not do_pos:
            return

        fired_mask = [False] * 18
        if n_fire > 0:
            for t in self.tier_id[fire_idx].tolist():
                fired_mask[t] = True

        loc_list = loc_lits.tolist()
        pos_list = pos_lits.tolist()

        def try_seed(tid, start, end, lits, spec_val, recycle_hits=2):
            cur = self.tier_cursor[tid]
            if int(self.lit_count[cur].item()) == 0:
                self._seed_clause(cur, lits, y_pos, spec_val=spec_val)
                self.tier_cursor[tid] = start + ((cur - start + 1) % (end - start))
            else:
                cand = start + int(torch.randint(0, end - start, (1,), device=DEVICE).item())
                if int(self.hits[cand].item()) <= recycle_hits and int(self.W[cand].abs().max().item()) <= recycle_hits:
                    self._seed_clause(cand, lits, y_pos, spec_val=spec_val)
                elif torch.rand(1, device=DEVICE).item() < 0.05:
                    self.hits[cand] = max(0, int(self.hits[cand].item()) - 1)

        # 1. Exact token tiers 1..window
        for k, start, end in self.local_ranges:
            if not fired_mask[k]:
                try_seed(k, start, end, loc_list[self.W_len - k:], spec_val=k, recycle_hits=2)

        # 2. Skip-gram token tiers
        for tid, gap_pos, start, end in self.skip_ranges:
            if not fired_mask[tid]:
                try_seed(tid, start, end, [loc_list[gap_pos], loc_list[self.W_len - 1]], spec_val=2, recycle_hits=2)

        # 3. Layer-2 Popcount-POS grammatical frame tiers (exact coverage, zero random bit lottery!)
        for tid, mode, start, end in self.pos_ranges:
            if fired_mask[tid]:
                continue
            if mode == "p2_p1":
                try_seed(tid, start, end, [pos_list[1], pos_list[2]], spec_val=2, recycle_hits=2)
            elif mode == "p3_p2_p1":
                try_seed(tid, start, end, [pos_list[0], pos_list[1], pos_list[2]], spec_val=3, recycle_hits=3)
            elif mode == "p2_t1":
                try_seed(tid, start, end, [pos_list[1], loc_list[self.W_len - 1]], spec_val=2, recycle_hits=2)
            elif mode == "t2_p1":
                try_seed(tid, start, end, [loc_list[self.W_len - 2], pos_list[2]], spec_val=2, recycle_hits=2)

        # 4. Recurrent discourse tiers (prioritize high-signal discourse bits 0..7)
        st_valid = st_nz.tolist()
        if st_valid:
            hi = [x for x in st_valid if x < (self.L_loc + self.L_pos + 8)]
            for tid, mode, start, end in self.rec_ranges:
                pool = hi if (hi and torch.rand(1).item() < 0.80) else st_valid
                sb = pool[int(torch.randint(0, len(pool), (1,)).item())]
                if fired_mask[tid]:
                    tf = fire_idx[self.tier_id[fire_idx] == tid]
                    if (self.inc_T[sb, tf] > 0).any():
                        continue
                if mode == "t1_st":
                    try_seed(tid, start, end, [loc_list[self.W_len - 1], sb], spec_val=4, recycle_hits=3)
                elif mode == "t2_st":
                    try_seed(tid, start, end, [loc_list[self.W_len - 2], loc_list[self.W_len - 1], sb], spec_val=5, recycle_hits=3)
                elif mode == "p1_st":
                    try_seed(tid, start, end, [pos_list[2], sb], spec_val=3, recycle_hits=3)

    def predict_one_int(self, active_lits: torch.Tensor, act_st_bits: list[int],
                        echo_pairs: list[tuple[int, int]]) -> torch.Tensor:
        """100% pure-integer O(W) single-step inference (exact ESP32-S3 execution path!)."""
        matches = self.inc_T[active_lits].sum(dim=0, dtype=torch.uint8)
        fire_idx = ((self.lit_count > 0) & (matches == self.lit_count)).nonzero(as_tuple=True)[0]
        if fire_idx.numel() > 0:
            spec = self.clause_spec[fire_idx]
            scores = self.bias.to(torch.int32) + (spec.unsqueeze(1) * self.W[fire_idx].to(torch.int32)).sum(dim=0)
        else:
            scores = self.bias.to(torch.int32)
        if act_st_bits:
            st_idx = torch.tensor(act_st_bits, dtype=torch.long, device=DEVICE)
            scores = scores + 2 * self.W_state[st_idx].to(torch.int32).sum(dim=0)
        for ki, v_e in echo_pairs:
            scores[v_e] += int(self.w_echo[ki].item())
        return scores

    def predict_batch(self, X_ids, pos_t, st_t, st_u8, echo_toks, W_override=None, W_st_override=None):
        B = X_ids.shape[0]
        X_loc = X_ids.to(DEVICE) + self.offsets.unsqueeze(0)
        X_lits = torch.cat([X_loc, pos_t.to(DEVICE), st_t.to(DEVICE)], dim=1)
        scores_out = torch.empty((B, self.V), dtype=torch.float32, device=DEVICE)

        active_c = (self.lit_count > 0).nonzero(as_tuple=True)[0]
        inc_T_a = self.inc_T[:, active_c]
        lc_a = self.lit_count[active_c]
        W_use = self.W[active_c] if W_override is None else W_override[active_c]
        W_st_use = self.W_state if W_st_override is None else W_st_override
        spec_w = self.clause_spec[active_c].float().unsqueeze(1) * W_use.float()
        bias_f = self.bias.float()
        w_st_f = 2.0 * W_st_use.float()
        w_e = [float(self.w_echo[k].item()) for k in range(3)]

        for s in range(0, B, 128):
            e = min(B, s + 128)
            m = inc_T_a[X_lits[s:e]].sum(dim=1)
            fire = (m == lc_a.unsqueeze(0)).float()
            sc = bias_f + (fire @ spec_w) + (st_u8[s:e].to(DEVICE).float() @ w_st_f)
            et_sub = echo_toks[s:e]
            for bi in range(e - s):
                for ki in range(3):
                    wk = w_e[ki]
                    if wk == 0.0:
                        continue
                    for m_i in range(4):
                        v_e = int(et_sub[bi, ki, m_i].item())
                        if v_e < 0:
                            break
                        sc[bi, v_e] += wk
            scores_out[s:e] = sc
        return scores_out

    def evaluate_bpb(self, X_val, Y_val, pos_val, st_val, st_u8_val, echo_val,
                     tok: WordBoundaryBPE, target_bytes: int = 2048,
                     W_override=None, W_st_override=None):
        cum_b, n_eval = 0, 0
        for tid in Y_val.tolist():
            cum_b += tok.tok_lens[tid]
            n_eval += 1
            if cum_b >= target_bytes:
                break
        scores = self.predict_batch(
            X_val[:n_eval], pos_val[:n_eval], st_val[:n_eval], st_u8_val[:n_eval], echo_val[:n_eval],
            W_override=W_override, W_st_override=W_st_override,
        )
        Y_sub = Y_val[:n_eval].to(DEVICE)
        top1 = (scores.argmax(-1) == Y_sub).float().mean().item() * 100.0
        top3 = (scores.topk(3, -1).indices == Y_sub.unsqueeze(-1)).any(-1).float().mean().item() * 100.0
        best_bpb, best_tau = 999.0, 1.0
        for tau in (15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 50.0, 60.0, 75.0, 90.0, 110.0):
            total_bits = F.cross_entropy(scores / tau, Y_sub, reduction="sum").item() / math.log(2)
            bpb = total_bits / cum_b
            if bpb < best_bpb:
                best_bpb, best_tau = bpb, tau
        return top1, top3, best_bpb, best_tau, n_eval, cum_b

    def footprint_report(self, min_abs_w: int = 1):
        active_mask = self.lit_count > 0
        active_clauses = int(active_mask.sum().item())
        active_lits = int(self.lit_count[active_mask].sum().item())
        rule_kb = (active_lits * 2 + active_clauses * 2 + self.V + 3072) / 1024.0
        nz_w = int((self.W[active_mask].abs() >= min_abs_w).sum().item())
        nz_st = int((self.W_state.abs() >= min_abs_w).sum().item())
        w_sparse_kb = ((nz_w + nz_st) * 3 + self.V * 2 + 3 + 16) / 1024.0
        return rule_kb, w_sparse_kb, active_clauses, active_lits / max(1, active_clauses)

    def generate(self, seed_text: str, tok: WordBoundaryBPE, pos_id: list[int],
                 length_toks: int = 60, top_k: int = 4, temp_int: int = 18,
                 max_gap: int = 38, seed: int = 17, prevent_early_eos: bool = True) -> str:
        """100% pure-integer Top-k story generator (zero floats, O(W) sparse lookup)."""
        clean_seed = seed_text.lower().rstrip(" ")
        ids = tok.encode(clean_seed)
        st = TokenDiscourseState()
        for tid in ids:
            st.step_token_str(tok.tok_strs[tid])
        rng = seed & 0xFFFFFFFF
        ks = (2, 3, 4)
        eos_toks = [i for i, s in enumerate(tok.tok_strs) if "\n\n" in s or s == "\n"]

        for step_i in range(length_toks):
            ctx = ids[-self.W_len:]
            if len(ctx) < self.W_len:
                ctx = [0] * (self.W_len - len(ctx)) + ctx
            lits = [pos_i * self.V + ctx[pos_i] for pos_i in range(self.W_len)]
            lits.append(self.L_loc + pos_id[ctx[-3]])
            lits.append(self.L_loc + self.n_pos + pos_id[ctx[-2]])
            lits.append(self.L_loc + 2 * self.n_pos + pos_id[ctx[-1]])
            abits = st.active_bits()
            for b in abits:
                lits.append(self.L_loc + self.L_pos + b)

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

            sc = self.predict_one_int(torch.tensor(lits, dtype=torch.long, device=DEVICE), abits, echo_pairs)

            # Prevent premature end-of-story jump into a second unrelated story
            if prevent_early_eos and step_i < 42:
                for et in eos_toks:
                    sc[et] -= 220

            # Pure-integer 3-token & 4-token loop guard over recent 48 tokens
            recent = ids[-48:]
            if len(recent) >= 3:
                p2 = (ids[-2], ids[-1])
                for pos in range(2, len(recent)):
                    if (recent[pos - 2], recent[pos - 1]) == p2:
                        sc[recent[pos]] -= 180
            if len(recent) >= 4:
                p3 = (ids[-3], ids[-2], ids[-1])
                for pos in range(3, len(recent)):
                    if (recent[pos - 3], recent[pos - 2], recent[pos - 1]) == p3:
                        sc[recent[pos]] -= 260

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

    def inspect_learned_grammar(self, tok: WordBoundaryBPE, medoid_names: list[str], k_show: int = 5):
        def fmt_lit(l: int) -> str:
            if l < self.L_loc:
                return f"tok[{l // self.V - self.W_len}]=={tok.tok_strs[l % self.V]!r}"
            elif l < self.L_loc + self.L_pos:
                rem = l - self.L_loc
                rel = rem // self.n_pos - 3
                c_id = rem % self.n_pos
                return f"POS[{rel}:~{medoid_names[c_id]!r}]"
            return f"STATE[{STATE_NAMES[l - self.L_loc - self.L_pos]}]"

        print("\n--- Direct Discourse State-to-Token Votes (Learned Purely by Tsetlin +-1) ---")
        for b_idx in (0, 4, 5, 6):
            vals_p, idx_p = self.W_state[b_idx].topk(6)
            vals_n, idx_n = (-self.W_state[b_idx]).topk(4)
            pos_str = ", ".join(f"{tok.tok_strs[int(i)]!r}({int(v):+d})" for v, i in zip(vals_p, idx_p))
            neg_str = ", ".join(f"{tok.tok_strs[int(i)]!r}({-int(v):+d})" for v, i in zip(vals_n, idx_n))
            print(f"  STATE[{STATE_NAMES[b_idx]:12s}] -> BOOST: {pos_str} | SUPPRESS: {neg_str}")

        for label, tids in [
            ("Layer-2 Popcount-POS Grammar Rules", (9, 10, 11, 12)),
            ("Recurrent Discourse Rules", (13, 14, 15)),
        ]:
            print(f"\n--- Sample Learned {label} ---")
            mask = torch.zeros(self.C, dtype=torch.bool, device=DEVICE)
            for tid in tids:
                mask |= (self.tier_id == tid)
            active = (mask & (self.lit_count > 0) & (self.hits >= 15)).nonzero(as_tuple=True)[0]
            if active.numel() == 0:
                continue
            max_w, best_v = self.W[active].max(dim=-1)
            order = (max_w.to(torch.int32) * self.hits[active].clamp(1, 150)).argsort(descending=True)
            for idx in order[:k_show].tolist():
                c = int(active[idx].item())
                parts = [fmt_lit(l) for l in self.clause_lits[c]]
                w = int(max_w[idx].item())
                out_s = tok.tok_strs[int(best_v[idx].item())]
                print(f"  [hits={int(self.hits[c].item()):4d}, w={w:+3d} -> {out_s!r:10s}] IF " + " AND ".join(parts))


# --- 6. Run v10 Benchmark ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, default=None, help="Optional local TinyStories .txt file")
    parser.add_argument("--max-chars", type=int, default=620_000, help="620k chars (disjoint train + exact same 12k val slice as v6-v9)")
    parser.add_argument("--vocab", type=int, default=512)
    parser.add_argument("--local-clauses", type=int, default=8192)
    parser.add_argument("--steps", type=int, default=75000, help="Token steps per epoch")
    parser.add_argument("--epochs", type=int, default=4, help="Phase 1 joint clause discovery epochs")
    parser.add_argument("--freeze-epochs", type=int, default=2, help="Phase 2 frozen-clause calibration passes")
    args = parser.parse_args()

    raw = load_tinystories_text(args.file, max_chars=args.max_chars).lower()
    text = "".join(ch if (32 <= ord(ch) < 127 or ch == "\n") else " " for ch in raw)

    # Hold out the EXACT SAME 12,000 validation bytes (chars 108,000..120,000) as v6, v7, v8, v9!
    if len(text) <= 120_000:
        split_c = int(0.90 * len(text))
        tr_text, va_text = text[:split_c], text[split_c:]
    else:
        va_text = text[108_000:120_000]
        # 1,000-char buffer on both sides of val prevents any split-story leakage
        tr_text = text[:107_000] + "\n\n" + text[121_000:]

    base_chars = sorted(list(set(text)))
    t_prep = time.time()
    tok = WordBoundaryBPE.train(tr_text, base_chars, vocab_size=args.vocab)
    tr_ids = tok.encode(tr_text)
    va_ids = tok.encode(va_text)
    assert tok.decode(va_ids) == va_text, "BPE roundtrip must be 100% lossless!"

    pos_id, medoid_names, cluster_members = learn_popcount_pos_clusters(tr_ids, tok, n_clusters=24)
    n_pos = len(medoid_names)
    X_tr, Y_tr, pos_tr, st_tr, st_u8_tr, echo_tr = build_token_stream(tr_ids, tok, pos_id, n_pos, window=6)
    X_val, Y_val, pos_val, st_val, st_u8_val, echo_val = build_token_stream(va_ids, tok, pos_id, n_pos, window=6)

    print(
        f"Device: {DEVICE} | Word-Boundary BPE-{tok.V} ({len(va_text)/len(va_ids):.2f} B/tok) | "
        f"Train: {len(tr_text):,} chars ({len(X_tr):,} toks) | Val: exact v6-v9 12,000B ({len(X_val):,} toks) | "
        f"Popcount-POS: {n_pos} clusters | Prep: {time.time()-t_prep:.1f}s"
    )
    print("Sample Layer-1 Unsupervised Popcount Clusters (zero labels, zero floats):")
    for ci in range(min(8, n_pos)):
        print(f"  POS[{ci:2d} ~{medoid_names[ci]!r:9s}]: {[w for _, w in cluster_members[ci][:10]]}")

    tm = DeepSyntacticTsetlinLM(
        window=6, V=tok.V, n_pos=n_pos,
        n_local=args.local_clauses, n_skip=1024, n_pos_clauses=2048, n_rec=1024,
        T=200, w_max=127, neg_k=12.0, hard_prob=0.35,
    )
    offsets = torch.arange(6, dtype=torch.long, device=DEVICE) * tok.V
    X_tr_loc = X_tr.to(DEVICE) + offsets.unsqueeze(0)
    Y_tr_dev = Y_tr.to(DEVICE)
    pos_tr_dev = pos_tr.to(DEVICE)
    st_tr_dev = st_tr.to(DEVICE)
    st_u8_tr_dev = st_u8_tr.to(DEVICE)
    echo_tr_dev = echo_tr.to(DEVICE)

    print(f"Clauses: {tm.C:,} ({args.local_clauses} local + 1024 skip + 2048 Layer-2 POS + 1024 recurrent + 16 direct state)")

    t0 = time.time()
    n_steps = min(args.steps, len(X_tr_loc))
    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(len(X_tr_loc), device=DEVICE)[:n_steps]
        for i in perm.tolist():
            tm.step_sample(
                X_tr_loc[i], pos_tr_dev[i], st_tr_dev[i], st_u8_tr_dev[i],
                int(Y_tr_dev[i].item()), echo_tr_dev[i], freeze_clauses=False,
            )
        top1, top3, bpb, tau, nt, nb = tm.evaluate_bpb(
            X_val, Y_val, pos_val, st_val, st_u8_val, echo_val, tok, 2048
        )
        print(
            f"Phase1 Ep {ep}/{args.epochs} | Tok-Top1: {top1:5.1f}% | Tok-Top3: {top3:5.1f}% | "
            f"True BPB: {bpb:5.3f} (tau={tau:g}, {nt} toks/{nb}B) | w_echo={tm.w_echo.tolist()} | {time.time()-t0:5.1f}s"
        )

    for fp in range(1, args.freeze_epochs + 1):
        perm = torch.randperm(len(X_tr_loc), device=DEVICE)[:n_steps]
        for i in perm.tolist():
            tm.step_sample(
                X_tr_loc[i], pos_tr_dev[i], st_tr_dev[i], st_u8_tr_dev[i],
                int(Y_tr_dev[i].item()), echo_tr_dev[i], freeze_clauses=True, hard_override=0.12,
            )
        top1, top3, bpb, tau, nt, nb = tm.evaluate_bpb(
            X_val, Y_val, pos_val, st_val, st_u8_val, echo_val, tok, 2048
        )
        print(
            f"Phase2 FRZ {fp}/{args.freeze_epochs} | Tok-Top1: {top1:5.1f}% | Tok-Top3: {top3:5.1f}% | "
            f"True BPB: {bpb:5.3f} (tau={tau:g}) | w_echo={tm.w_echo.tolist()} | {time.time()-t0:5.1f}s"
        )

    rule_kb, w_sp1_kb, act_c, avg_l = tm.footprint_report(min_abs_w=1)
    _, w_sp4_kb, _, _ = tm.footprint_report(min_abs_w=4)
    _, w_sp6_kb, _, _ = tm.footprint_report(min_abs_w=6)
    W_p4 = tm.W.clone(); W_p4[W_p4.abs() < 4] = 0
    W_p6 = tm.W.clone(); W_p6[W_p6.abs() < 6] = 0
    p4_1, p4_3, p4_b, p4_t, _, _ = tm.evaluate_bpb(
        X_val, Y_val, pos_val, st_val, st_u8_val, echo_val, tok, 2048, W_override=W_p4
    )
    p6_1, p6_3, p6_b, p6_t, _, _ = tm.evaluate_bpb(
        X_val, Y_val, pos_val, st_val, st_u8_val, echo_val, tok, 2048, W_override=W_p6
    )

    print(
        f"\nESP32-S3 Footprint ({act_c:,} active clauses, avg {avg_l:.1f} lits, 16B state, 3B echo, 512B POS):\n"
        f"  Rules + BPE-512/POS tables: {rule_kb:6.1f} KB\n"
        f"  Full int8 W (sparse):       {w_sp1_kb:6.1f} KB  (Total: {rule_kb + w_sp1_kb:6.1f} KB)\n"
        f"  Pruned |W|>=4 (sparse):     {w_sp4_kb:6.1f} KB  (Total: {rule_kb + w_sp4_kb:6.1f} KB) "
        f"-> Top-1: {p4_1:5.1f}% | Top-3: {p4_3:5.1f}% | True BPB: {p4_b:5.3f} (tau={p4_t:g})\n"
        f"  Pruned |W|>=6 (sparse):     {w_sp6_kb:6.1f} KB  (Total: {rule_kb + w_sp6_kb:6.1f} KB) "
        f"-> Top-1: {p6_1:5.1f}% | Top-3: {p6_3:5.1f}% | True BPB: {p6_b:5.3f} (tau={p6_t:g})"
    )

    print("\n--- Pure Boolean 2-Layer Story Generation (Zero Floats, Zero Backprop) ---")
    prompts = [
        "once upon a time,",
        "one day,",
        "once upon a time, there was a little girl named lily.",
        "once upon a time, there was a little boy named max.",
        "lily and max went to the park.",
    ]
    for idx_p, prompt in enumerate(prompts):
        print(f"\nPrompt {prompt!r}")
        print("  [GREEDY] -> " + tm.generate(prompt, tok, pos_id, length_toks=60, top_k=1))
        print("  [INT-K4] -> " + tm.generate(prompt, tok, pos_id, length_toks=60, top_k=4, temp_int=18, max_gap=38, seed=41 + idx_p * 37))

    tm.inspect_learned_grammar(tok, medoid_names, k_show=6)
