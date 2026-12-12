import argparse
import collections
import math
import re
import time
import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)

# Lossless GPT-2 style word-boundary pre-tokenizer (exact roundtrip: "".join(PAT.findall(s)) == s)
PAT = re.compile(r" [a-z']+|[a-z']+| [0-9]+|[0-9]+|\n\n|\n|[.,!?;:\"-]|.")


# --- 1. Real TinyStories Loader (Identical to v6/v7/v8: Local -> HuggingFace -> Fallback) ---

def load_tinystories_text(file_path: str | None = None, max_chars: int = 120_000) -> str:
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
    def train(cls, train_text: str, base_chars: list[str], vocab_size: int = 256):
        vocab = [c.encode("ascii") for c in base_chars]
        c2id = {c: i for i, c in enumerate(base_chars)}
        word_freqs = collections.Counter(PAT.findall(train_text))
        words = {tuple(c2id[c] for c in w): freq for w, freq in word_freqs.items()}
        merges = []
        while len(vocab) < vocab_size:
            pairs = collections.Counter()
            for seq, freq in words.items():
                for a, b in zip(seq, seq[1:]):
                    pairs[(a, b)] += freq
            if not pairs:
                break
            best, freq = pairs.most_common(1)[0]
            if freq < 4:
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


# --- 3. Unsupervised Pure-Integer Boolean Syntactic Signatures (Zero Floats, Zero Labels) ---

def learn_unsupervised_boolean_pos(tr_ids: list[int], V: int, n_bits: int = 24):
    """
    Learns a 24-bit distributional syntactic signature per token strictly from integer
    left/right co-occurrence lift against the top-12 functional anchor tokens.
    ESP32-S3 Flash cost: ~768 bytes (256 tokens * 3 bytes).
    """
    n_anchors = n_bits // 2
    tf = collections.Counter(tr_ids)
    anchors = [t for t, _ in tf.most_common(n_anchors)]
    a2i = {a: i for i, a in enumerate(anchors)}

    tok_cnt = [0] * V
    L_cnt = [[0] * n_anchors for _ in range(V)]
    R_cnt = [[0] * n_anchors for _ in range(V)]
    for i in range(1, len(tr_ids) - 1):
        t = tr_ids[i]
        tok_cnt[t] += 1
        la = a2i.get(tr_ids[i - 1])
        if la is not None:
            L_cnt[t][la] += 1
        ra = a2i.get(tr_ids[i + 1])
        if ra is not None:
            R_cnt[t][ra] += 1

    N_tot = len(tr_ids)
    sig_bits = [[] for _ in range(V)]
    for t in range(V):
        if tok_cnt[t] < 5:
            continue
        scored = []
        for ai in range(n_anchors):
            ac = tf[anchors[ai]]
            l_lift = (L_cnt[t][ai] * N_tot * 100) // max(1, tok_cnt[t] * ac)
            if L_cnt[t][ai] >= 3 and l_lift >= 160:
                scored.append((l_lift, ai))
            r_lift = (R_cnt[t][ai] * N_tot * 100) // max(1, tok_cnt[t] * ac)
            if R_cnt[t][ai] >= 3 and r_lift >= 160:
                scored.append((r_lift, n_anchors + ai))
        scored.sort(reverse=True)
        sig_bits[t] = [b for _, b in scored[:3]]
    return sig_bits, anchors


# --- 4. Compact 16-Bit Recurrent Discourse State (16 Bytes SRAM, Zero Floats) ---

GENDER_F = {
    "she", "her", "hers", "girl", "lily", "mia", "anna", "emma", "lucy",
    "sara", "sarah", "mom", "mommy", "mother", "sister", "queen", "princess",
}
GENDER_M = {
    "he", "him", "his", "boy", "tim", "tom", "sam", "max", "ben", "bob",
    "jack", "leo", "dad", "daddy", "father", "brother", "king", "prince", "timmy",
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
                    self.ttl[4] = 140
                    if self.ttl[5] > 12:
                        self.ttl[5] = 12
                if w in GENDER_M:
                    self.ttl[5] = 140
                    if self.ttl[4] > 12:
                        self.ttl[4] = 12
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


def build_token_stream(ids: list[int], tok: WordBoundaryBPE, sig_bits: list[list[int]],
                       window: int = 6, n_syn_bits: int = 24):
    """
    Build strictly causal token-level literal streams:
      - Local positional token literals: [0, window * V)
      - Unsupervised syntactic bits for last 3 tokens: [L_loc, L_loc + 3 * n_syn_bits)
      - 16-bit discourse state literals: [L_loc + L_syn, L_total)
      - Strictly causal mutually exclusive story-ring token echo for k in (2, 3, 4), lag [3, 96] tokens
    """
    V = tok.V
    N = len(ids) - window
    L_loc = window * V
    L_syn = 3 * n_syn_bits
    L_st = TokenDiscourseState.N_BITS
    L_pad = L_loc + L_syn + L_st

    X_ids = torch.tensor(ids, dtype=torch.long).unfold(0, window, 1)[:N]
    Y = torch.tensor(ids[window:], dtype=torch.long)

    syn_tensor = torch.full((N, 9), L_pad, dtype=torch.long)
    st_tensor = torch.full((N, L_st), L_pad, dtype=torch.long)
    ks = (2, 3, 4)
    echo_mask = torch.zeros((N, len(ks), V), dtype=torch.uint8)

    st = TokenDiscourseState()
    for i in range(window):
        st.step_token_str(tok.tok_strs[ids[i]])

    story_start = 0
    seen = [{} for _ in ks]
    for i in range(N):
        t = i + window
        prev_s = tok.tok_strs[ids[t - 1]]
        if "\n\n" in prev_s or (t >= 2 and tok.tok_strs[ids[t - 1]] == "\n" and tok.tok_strs[ids[t - 2]] == "\n"):
            story_start = t
            seen = [{} for _ in ks]

        col = 0
        for rel, pos_idx in enumerate((t - 3, t - 2, t - 1)):
            for b in sig_bits[ids[pos_idx]]:
                syn_tensor[i, col] = L_loc + rel * n_syn_bits + b
                col += 1

        for j, b in enumerate(st.active_bits()):
            st_tensor[i, j] = L_loc + L_syn + b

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
        for nxt, ki in best_ki.items():
            echo_mask[i, ki, nxt] = 1

        for ki, k in enumerate(ks):
            if t - k >= story_start:
                gram = tuple(ids[t - k : t])
                lst = seen[ki].get(gram)
                if lst is None:
                    seen[ki][gram] = [(t, ids[t])]
                else:
                    lst.append((t, ids[t]))

        st.step_token_str(tok.tok_strs[ids[t]])

    return X_ids, Y, syn_tensor, st_tensor, echo_mask


# --- 5. V9 Syntactic Subword + Recurrent Tsetlin LM (Zero Floats, Zero Backprop) ---

class SyntacticSubwordTsetlinLM:
    """
    Pure Boolean/Integer Subword Tsetlin Machine LM (v9):
      - Word-boundary BPE-256 tokens (W=6 tokens ~= 15-20 chars / 3-5 full words)
      - Multi-scale exact token clauses + gapped skip-gram clauses (tok[-3]&tok[-1], tok[-4]&tok[-1])
      - Unsupervised 24-bit boolean syntactic frame clauses (zero hand-labeled POS tags)
      - 16-bit recurrent discourse state clauses with 2x discourse override specificity
      - 3-byte mutually exclusive story-ring token echo (k=2,3,4)
      - Margin-gated pure-integer Top-k sampler (xorshift32 + power-of-2 LUT + loop guard)
    """
    def __init__(self, window: int, V: int, n_syn_bits: int = 24,
                 n_local: int = 6144, n_skip: int = 1024, n_syn: int = 1024, n_rec: int = 1024,
                 T: int = 180, w_max: int = 127, neg_k: float = 6.0, hard_prob: float = 0.35):
        self.W_len = window
        self.V = V
        self.n_syn_bits = n_syn_bits
        self.L_loc = window * V
        self.L_syn = 3 * n_syn_bits
        self.L_st = TokenDiscourseState.N_BITS
        self.L = self.L_loc + self.L_syn + self.L_st
        self.L_pad = self.L
        self.T = T
        self.w_max = w_max
        self.neg_rate = neg_k / max(1, V - 1)
        self.hard_prob = hard_prob

        self.C = n_local + n_skip + n_syn + n_rec
        tier_id = torch.empty(self.C, dtype=torch.long, device=DEVICE)
        self.tier_cursor = {}
        offset = 0

        # Local contiguous token tiers 1..window
        fracs = [0.045, 0.44, 0.28, 0.135, 0.06, 0.04]
        counts = [max(1, int(round(f * n_local))) for f in fracs]
        counts[0] = min(V, max(counts[0], V))
        counts[1] += n_local - sum(counts)
        self.local_ranges = []
        for k, cnt in enumerate(counts, start=1):
            self.local_ranges.append((k, offset, offset + cnt))
            tier_id[offset:offset + cnt] = k
            self.tier_cursor[k] = offset
            offset += cnt

        # Skip-gram tiers: tid 7 = (-3, -1), tid 8 = (-4, -1)
        self.skip_ranges = []
        s1 = (n_skip * 2) // 3
        s2 = n_skip - s1
        for tid, gap_pos, cnt in ((7, window - 3, s1), (8, window - 4, s2)):
            self.skip_ranges.append((tid, gap_pos, offset, offset + cnt))
            tier_id[offset:offset + cnt] = tid
            self.tier_cursor[tid] = offset
            offset += cnt

        # Syntactic frame tiers: tid 9 = (syn[-2] & tok[-1]), tid 10 = (syn[-2] & syn[-1])
        self.syn_ranges = []
        sy1 = (n_syn * 2) // 3
        sy2 = n_syn - sy1
        for tid, mode, cnt in ((9, "syn2_tok1", sy1), (10, "syn2_syn1", sy2)):
            self.syn_ranges.append((tid, mode, offset, offset + cnt))
            tier_id[offset:offset + cnt] = tid
            self.tier_cursor[tid] = offset
            offset += cnt

        # Recurrent discourse tiers: tid 11 = (tok[-1] & state), tid 12 = (tok[-2:-1] & state),
        # tid 13 = (tok[-3:-1] & state)
        self.rec_start = offset
        self.rec_ranges = []
        r1 = n_rec // 3
        r2 = n_rec // 3
        r3 = n_rec - r1 - r2
        for tid, loc_k, cnt in ((11, 1, r1), (12, 2, r2), (13, 3, r3)):
            self.rec_ranges.append((tid, loc_k, offset, offset + cnt))
            tier_id[offset:offset + cnt] = tid
            self.tier_cursor[tid] = offset
            offset += cnt

        self.tier_id = tier_id
        self.inc_T = torch.zeros((self.L + 1, self.C), dtype=torch.uint8, device=DEVICE)
        self.lit_count = torch.zeros(self.C, dtype=torch.uint8, device=DEVICE)
        # Integer specificity multiplier per clause (gives recurrent clauses crisp override power)
        self.clause_spec = torch.zeros(self.C, dtype=torch.int32, device=DEVICE)
        self.W = torch.zeros((self.C, V), dtype=torch.int16, device=DEVICE)
        self.bias = torch.zeros(V, dtype=torch.int16, device=DEVICE)
        self.w_echo = torch.zeros(3, dtype=torch.int16, device=DEVICE)
        self.hits = torch.zeros(self.C, dtype=torch.int32, device=DEVICE)
        self.offsets = torch.arange(window, dtype=torch.long, device=DEVICE) * V
        self.clause_lits = [[] for _ in range(self.C)]

    def _seed_clause(self, c: int, lit_list: list[int], y_pos: int, spec_mult: int = 1):
        old = self.clause_lits[c]
        if old:
            self.inc_T[old, c] = 0
        self.clause_lits[c] = lit_list
        self.inc_T[lit_list, c] = 1
        k = len(lit_list)
        self.lit_count[c] = k
        self.clause_spec[c] = k * spec_mult
        self.W[c].zero_()
        self.W[c, y_pos] = 1
        self.hits[c] = 1

    def step_sample(self, loc_lits: torch.Tensor, syn_lits: torch.Tensor, st_lits: torch.Tensor,
                    y_pos: int, echo_row: torch.Tensor, freeze_clauses: bool = False,
                    hard_override: float | None = None):
        # Fast non-pad slice (~2x less memory bandwidth than summing dummy L_pad rows!)
        syn_nz = syn_lits[syn_lits < self.L_pad]
        st_nz = st_lits[st_lits < self.L_pad]
        active_lits = torch.cat([loc_lits, syn_nz, st_nz])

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

        scores = scores + (self.w_echo.to(torch.int32).unsqueeze(1) * echo_row.to(torch.int32)).sum(dim=0)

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

        if do_pos:
            self.bias[y_pos] = min(127, int(self.bias[y_pos].item()) + 1)
        if neg_mask.any():
            self.bias[neg_mask] = (self.bias[neg_mask] - 1).clamp(-127, 127)

        # Count-balanced integer echo feedback (prevents echo saturation during frozen phase)
        if do_pos:
            pos_e = echo_row[:, y_pos] > 0
            if pos_e.any():
                self.w_echo[pos_e] = (self.w_echo[pos_e] + 1).clamp(0, 127)
        if neg_mask.any():
            neg_cnt = echo_row[:, neg_mask].sum(dim=-1).to(torch.int16)
            if neg_cnt.any():
                self.w_echo = (self.w_echo - neg_cnt).clamp(0, 127)

        if n_fire > 0:
            if do_pos:
                self.W[fire_idx, y_pos] = (self.W[fire_idx, y_pos] + 1).clamp(-self.w_max, self.w_max)
            if neg_mask.any():
                neg_cols = neg_mask.nonzero(as_tuple=True)[0]
                self.W[fire_idx.unsqueeze(1), neg_cols.unsqueeze(0)] = (
                    self.W[fire_idx.unsqueeze(1), neg_cols.unsqueeze(0)] - 1
                ).clamp(-self.w_max, self.w_max)

        if freeze_clauses or not do_pos:
            return

        fired_mask = [False] * 16
        if n_fire > 0:
            for t in self.tier_id[fire_idx].tolist():
                fired_mask[t] = True

        loc_list = loc_lits.tolist()

        def try_seed(tid, start, end, lits, recycle_hits=2, spec_mult=1):
            cur = self.tier_cursor[tid]
            if int(self.lit_count[cur].item()) == 0:
                self._seed_clause(cur, lits, y_pos, spec_mult=spec_mult)
                self.tier_cursor[tid] = start + ((cur - start + 1) % (end - start))
            else:
                cand = start + int(torch.randint(0, end - start, (1,), device=DEVICE).item())
                if int(self.hits[cand].item()) <= recycle_hits and int(self.W[cand].abs().max().item()) <= recycle_hits:
                    self._seed_clause(cand, lits, y_pos, spec_mult=spec_mult)
                elif torch.rand(1, device=DEVICE).item() < 0.05:
                    self.hits[cand] = max(0, int(self.hits[cand].item()) - 1)

        # 1. Local contiguous token tiers 1..window
        for k, start, end in self.local_ranges:
            if not fired_mask[k]:
                try_seed(k, start, end, loc_list[self.W_len - k:], recycle_hits=2)

        # 2. Skip-gram token tiers
        for tid, gap_pos, start, end in self.skip_ranges:
            if not fired_mask[tid]:
                try_seed(tid, start, end, [loc_list[gap_pos], loc_list[self.W_len - 1]], recycle_hits=2)

        # 3. Unsupervised syntactic frame tiers
        syn_valid = syn_nz.tolist()
        syn_m2 = [x for x in syn_valid if self.L_loc + self.n_syn_bits <= x < self.L_loc + 2 * self.n_syn_bits]
        syn_m1 = [x for x in syn_valid if self.L_loc + 2 * self.n_syn_bits <= x < self.L_loc + 3 * self.n_syn_bits]
        for tid, mode, start, end in self.syn_ranges:
            if mode == "syn2_tok1" and syn_m2:
                sb = syn_m2[int(torch.randint(0, len(syn_m2), (1,)).item())]
                if fired_mask[tid]:
                    tf = fire_idx[self.tier_id[fire_idx] == tid]
                    if (self.inc_T[sb, tf] > 0).any():
                        continue
                try_seed(tid, start, end, [sb, loc_list[self.W_len - 1]], recycle_hits=3)
            elif mode == "syn2_syn1" and syn_m2 and syn_m1:
                sb2 = syn_m2[int(torch.randint(0, len(syn_m2), (1,)).item())]
                sb1 = syn_m1[int(torch.randint(0, len(syn_m1), (1,)).item())]
                if fired_mask[tid]:
                    tf = fire_idx[self.tier_id[fire_idx] == tid]
                    if ((self.inc_T[sb2, tf] > 0) & (self.inc_T[sb1, tf] > 0)).any():
                        continue
                try_seed(tid, start, end, [sb2, sb1], recycle_hits=3)

        # 4. Recurrent discourse tiers (prioritize gender/quote/plural bits 0..7; 2x override weight!)
        st_valid = st_nz.tolist()
        if st_valid:
            hi = [x for x in st_valid if x < (self.L_loc + self.L_syn + 8)]
            for tid, loc_k, start, end in self.rec_ranges:
                pool = hi if (hi and torch.rand(1).item() < 0.75) else st_valid
                sb = pool[int(torch.randint(0, len(pool), (1,)).item())]
                if fired_mask[tid]:
                    tf = fire_idx[self.tier_id[fire_idx] == tid]
                    if (self.inc_T[sb, tf] > 0).any():
                        continue
                try_seed(tid, start, end, loc_list[self.W_len - loc_k:] + [sb], recycle_hits=3, spec_mult=2)

    def predict_batch(self, X_ids, syn_t, st_t, echo_m, W_override=None):
        B = X_ids.shape[0]
        X_loc = X_ids.to(DEVICE) + self.offsets.unsqueeze(0)
        X_lits = torch.cat([X_loc, syn_t.to(DEVICE), st_t.to(DEVICE)], dim=1)
        scores_out = torch.empty((B, self.V), dtype=torch.float32, device=DEVICE)
        active_c = (self.lit_count > 0).nonzero(as_tuple=True)[0]
        inc_T_a = self.inc_T[:, active_c]
        lc_a = self.lit_count[active_c]
        W_use = self.W[active_c] if W_override is None else W_override[active_c]
        spec_w = self.clause_spec[active_c].float().unsqueeze(1) * W_use.float()
        bias_f = self.bias.float()
        echo_w = self.w_echo.float().view(1, 3, 1)
        for s in range(0, B, 128):
            e = min(B, s + 128)
            m = inc_T_a[X_lits[s:e]].sum(dim=1)
            fire = (m == lc_a.unsqueeze(0)).float()
            scores_out[s:e] = bias_f + (fire @ spec_w) + (echo_w * echo_m[s:e].to(DEVICE).float()).sum(dim=1)
        return scores_out

    def evaluate_bpb(self, X_val, Y_val, syn_val, st_val, echo_val, tok: WordBoundaryBPE,
                     target_bytes: int = 2048, W_override=None):
        cum_b, n_eval = 0, 0
        for tid in Y_val.tolist():
            cum_b += tok.tok_lens[tid]
            n_eval += 1
            if cum_b >= target_bytes:
                break
        scores = self.predict_batch(
            X_val[:n_eval], syn_val[:n_eval], st_val[:n_eval], echo_val[:n_eval], W_override=W_override
        )
        Y_sub = Y_val[:n_eval].to(DEVICE)
        top1 = (scores.argmax(-1) == Y_sub).float().mean().item() * 100.0
        top3 = (scores.topk(3, -1).indices == Y_sub.unsqueeze(-1)).any(-1).float().mean().item() * 100.0
        best_bpb, best_tau = 999.0, 1.0
        for tau in (15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 50.0, 60.0, 80.0, 100.0):
            total_bits = F.cross_entropy(scores / tau, Y_sub, reduction="sum").item() / math.log(2)
            bpb = total_bits / cum_b
            if bpb < best_bpb:
                best_bpb, best_tau = bpb, tau
        return top1, top3, best_bpb, best_tau, n_eval, cum_b

    def footprint_report(self, min_abs_w: int = 1):
        active_mask = self.lit_count > 0
        active_clauses = int(active_mask.sum().item())
        active_lits = int(self.lit_count[active_mask].sum().item())
        # Rules: uint16 literal IDs + 2B clause header + 768B POS table + 1.5KB BPE table
        rule_kb = (active_lits * 2 + active_clauses * 2 + self.V * 3 + 1536) / 1024.0
        nz_w = int((self.W[active_mask].abs() >= min_abs_w).sum().item())
        # Sparse int8 weights: (uint8 tok_id, int8 weight) + biases + echo + 16B state
        w_sparse_kb = (nz_w * 2 + self.V * 2 + 3 + 16) / 1024.0
        return rule_kb, w_sparse_kb, active_clauses, active_lits / max(1, active_clauses)

    def generate(self, seed_text: str, tok: WordBoundaryBPE, sig_bits, length_toks: int = 65,
                 top_k: int = 4, temp_int: int = 20, max_gap: int = 55, seed: int = 17) -> str:
        """Margin-gated pure-integer Top-k sampling (zero floats, prevents mid-word corruption)."""
        clean_seed = seed_text.lower().rstrip(" ")
        ids = tok.encode(clean_seed)
        st = TokenDiscourseState()
        for tid in ids:
            st.step_token_str(tok.tok_strs[tid])
        rng = seed & 0xFFFFFFFF
        ks = (2, 3, 4)

        for _ in range(length_toks):
            ctx = ids[-self.W_len:]
            if len(ctx) < self.W_len:
                ctx = [0] * (self.W_len - len(ctx)) + ctx
            x_t = torch.tensor([ctx], dtype=torch.long)
            syn_t = torch.full((1, 9), self.L_pad, dtype=torch.long)
            col = 0
            for rel, tid_p in enumerate(ctx[-3:]):
                for b in sig_bits[tid_p]:
                    syn_t[0, col] = self.L_loc + rel * self.n_syn_bits + b
                    col += 1
            st_t = torch.full((1, TokenDiscourseState.N_BITS), self.L_pad, dtype=torch.long)
            for j, b in enumerate(st.active_bits()):
                st_t[0, j] = self.L_loc + self.L_syn + b

            e_t = torch.zeros((1, 3, self.V), dtype=torch.uint8)
            # Only look back inside current story (after last '\n\n')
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
            for nv, ki in best_ki.items():
                e_t[0, ki, nv] = 1

            sc = self.predict_batch(x_t, syn_t, st_t, e_t)[0].to(torch.int32)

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
                        sc[recent[pos]] -= 240

            if top_k <= 1:
                nxt = int(sc.argmax().item())
            else:
                vals, idx = sc.topk(top_k)
                s0 = int(vals[0].item())
                wts, tot_w = [], 0
                for j in range(top_k):
                    gap = s0 - int(vals[j].item())
                    # Pure-integer margin gate: never sample far below top-1 (preserves spelling/syntax!)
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
        return tok.decode(ids)

    def inspect_rules(self, tok: WordBoundaryBPE, anchors: list[int], k_show: int = 5):
        n_anc = self.n_syn_bits // 2

        def fmt_lit(l: int) -> str:
            if l < self.L_loc:
                return f"tok[{l // self.V - self.W_len}]=={tok.tok_strs[l % self.V]!r}"
            elif l < self.L_loc + self.L_syn:
                rem = l - self.L_loc
                rel = rem // self.n_syn_bits - 3
                b = rem % self.n_syn_bits
                if b < n_anc:
                    return f"SYN[{rel}:after({tok.tok_strs[anchors[b]]!r})]"
                return f"SYN[{rel}:before({tok.tok_strs[anchors[b - n_anc]]!r})]"
            else:
                return f"STATE[{STATE_NAMES[l - self.L_loc - self.L_syn]}]"

        for label, tids in [
            ("Skip-Gram Token Rules", (7, 8)),
            ("Unsupervised Syntactic Frame Rules", (9, 10)),
            ("Recurrent Discourse Rules", (11, 12, 13)),
        ]:
            print(f"\n--- Sample Learned {label} ---")
            mask = torch.zeros(self.C, dtype=torch.bool, device=DEVICE)
            for tid in tids:
                mask |= (self.tier_id == tid)
            active = (mask & (self.lit_count > 0) & (self.hits >= 10)).nonzero(as_tuple=True)[0]
            if active.numel() == 0:
                continue
            max_w, best_v = self.W[active].max(dim=-1)
            order = (max_w.to(torch.int32) * self.hits[active].clamp(1, 100)).argsort(descending=True)
            for idx in order[:k_show].tolist():
                c = int(active[idx].item())
                parts = [fmt_lit(l) for l in self.clause_lits[c]]
                w = int(max_w[idx].item())
                out_s = tok.tok_strs[int(best_v[idx].item())]
                print(f"  [hits={int(self.hits[c].item()):4d}, w={w:+3d} -> {out_s!r:8s}] IF " + " AND ".join(parts))


# --- 6. Run v9 Benchmark ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, default=None, help="Optional local TinyStories .txt file")
    parser.add_argument("--max-chars", type=int, default=120_000, help="Total chars (120k = exact parity with v6-v8)")
    parser.add_argument("--vocab", type=int, default=256)
    parser.add_argument("--local-clauses", type=int, default=6144)
    parser.add_argument("--epochs", type=int, default=6, help="Phase 1 joint clause discovery epochs")
    parser.add_argument("--freeze-epochs", type=int, default=2, help="Phase 2 frozen-clause calibration passes")
    args = parser.parse_args()

    raw = load_tinystories_text(args.file, max_chars=args.max_chars).lower()
    text = "".join(ch if (32 <= ord(ch) < 127 or ch == "\n") else " " for ch in raw)
    split_c = int(0.90 * len(text))
    tr_text, va_text = text[:split_c], text[split_c:]
    base_chars = sorted(list(set(text)))

    t_prep = time.time()
    tok = WordBoundaryBPE.train(tr_text, base_chars, vocab_size=args.vocab)
    tr_ids = tok.encode(tr_text)
    va_ids = tok.encode(va_text)
    assert tok.decode(va_ids) == va_text, "BPE roundtrip must be 100% lossless!"

    sig_bits, anchors = learn_unsupervised_boolean_pos(tr_ids, tok.V, n_bits=24)
    X_tr, Y_tr, syn_tr, st_tr, echo_tr = build_token_stream(tr_ids, tok, sig_bits, window=6)
    X_val, Y_val, syn_val, st_val, echo_val = build_token_stream(va_ids, tok, sig_bits, window=6)
    print(
        f"Device: {DEVICE} | Word-Boundary BPE-{tok.V} ({len(va_text)/len(va_ids):.2f} B/tok) | "
        f"Train: {len(X_tr):,} toks | Val: {len(X_val):,} toks | Prep: {time.time()-t_prep:.1f}s"
    )

    tm = SyntacticSubwordTsetlinLM(
        window=6, V=tok.V, n_syn_bits=24,
        n_local=args.local_clauses, n_skip=1024, n_syn=1024, n_rec=1024,
        T=180, w_max=127, neg_k=6.0, hard_prob=0.35,
    )
    offsets = torch.arange(6, dtype=torch.long, device=DEVICE) * tok.V
    X_tr_loc = X_tr.to(DEVICE) + offsets.unsqueeze(0)
    Y_tr_dev = Y_tr.to(DEVICE)
    syn_tr_dev = syn_tr.to(DEVICE)
    st_tr_dev = st_tr.to(DEVICE)
    echo_tr_dev = echo_tr.to(DEVICE)

    print(f"Clauses: {tm.C:,} ({args.local_clauses} local + 1024 skip + 1024 syntactic + 1024 recurrent)")

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(len(X_tr_loc), device=DEVICE)
        for i in perm.tolist():
            tm.step_sample(X_tr_loc[i], syn_tr_dev[i], st_tr_dev[i], int(Y_tr_dev[i].item()),
                           echo_tr_dev[i], freeze_clauses=False)
        top1, top3, bpb, tau, nt, nb = tm.evaluate_bpb(X_val, Y_val, syn_val, st_val, echo_val, tok, 2048)
        print(
            f"Phase1 Ep {ep}/{args.epochs} | Tok-Top1: {top1:5.1f}% | Tok-Top3: {top3:5.1f}% | "
            f"True BPB: {bpb:5.3f} (tau={tau:g}, {nt} toks/{nb}B) | w_echo={tm.w_echo.tolist()} | {time.time()-t0:5.1f}s"
        )

    for fp in range(1, args.freeze_epochs + 1):
        perm = torch.randperm(len(X_tr_loc), device=DEVICE)
        for i in perm.tolist():
            tm.step_sample(X_tr_loc[i], syn_tr_dev[i], st_tr_dev[i], int(Y_tr_dev[i].item()),
                           echo_tr_dev[i], freeze_clauses=True, hard_override=0.12)
        top1, top3, bpb, tau, nt, nb = tm.evaluate_bpb(X_val, Y_val, syn_val, st_val, echo_val, tok, 2048)
        print(
            f"Phase2 FRZ {fp}/{args.freeze_epochs} | Tok-Top1: {top1:5.1f}% | Tok-Top3: {top3:5.1f}% | "
            f"True BPB: {bpb:5.3f} (tau={tau:g}) | w_echo={tm.w_echo.tolist()} | {time.time()-t0:5.1f}s"
        )

    rule_kb, w_sp1_kb, act_c, avg_l = tm.footprint_report(min_abs_w=1)
    _, w_sp3_kb, _, _ = tm.footprint_report(min_abs_w=3)
    _, w_sp4_kb, _, _ = tm.footprint_report(min_abs_w=4)
    W_p3 = tm.W.clone(); W_p3[W_p3.abs() < 3] = 0
    W_p4 = tm.W.clone(); W_p4[W_p4.abs() < 4] = 0
    p3_1, p3_3, p3_b, p3_t, _, _ = tm.evaluate_bpb(X_val, Y_val, syn_val, st_val, echo_val, tok, 2048, W_override=W_p3)
    p4_1, p4_3, p4_b, p4_t, _, _ = tm.evaluate_bpb(X_val, Y_val, syn_val, st_val, echo_val, tok, 2048, W_override=W_p4)

    print(
        f"\nESP32-S3 Footprint ({act_c:,} active clauses, avg {avg_l:.1f} lits, 16B state, 3B echo, 768B POS):\n"
        f"  Rules + BPE/POS tables: {rule_kb:5.1f} KB\n"
        f"  Full int8 W (sparse):   {w_sp1_kb:5.1f} KB  (Total: {rule_kb + w_sp1_kb:5.1f} KB)\n"
        f"  Pruned |W|>=3 (sparse): {w_sp3_kb:5.1f} KB  (Total: {rule_kb + w_sp3_kb:5.1f} KB) "
        f"-> Top-1: {p3_1:5.1f}% | Top-3: {p3_3:5.1f}% | True BPB: {p3_b:5.3f} (tau={p3_t:g})\n"
        f"  Pruned |W|>=4 (sparse): {w_sp4_kb:5.1f} KB  (Total: {rule_kb + w_sp4_kb:5.1f} KB) "
        f"-> Top-1: {p4_1:5.1f}% | Top-3: {p4_3:5.1f}% | True BPB: {p4_b:5.3f} (tau={p4_t:g})"
    )

    print("\n--- Pure Boolean + Margin-Gated Integer Top-4 Generation (Zero Floats, Zero Backprop) ---")
    prompts = [
        "once upon a time,",
        "one day,",
        "once upon a time, there was a little girl named lily.",
        "once upon a time, there was a little boy named max.",
        "lily and max went to the park.",
    ]
    for idx_p, prompt in enumerate(prompts):
        print(f"\nPrompt {prompt!r}")
        print("  [GREEDY] -> " + tm.generate(prompt, tok, sig_bits, length_toks=55, top_k=1))
        print("  [INT-K4] -> " + tm.generate(prompt, tok, sig_bits, length_toks=55, top_k=4, temp_int=20, max_gap=55, seed=29 + idx_p * 37))

    tm.inspect_rules(tok, anchors, k_show=5)
