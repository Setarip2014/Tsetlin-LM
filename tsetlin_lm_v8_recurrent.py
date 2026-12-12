import argparse
import math
import time
import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)

# --- 1. Real TinyStories Loader (Identical to v6 & v7: Local -> HuggingFace -> Fallback) ---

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


# --- 2. Compact 16-Bit Recurrent Discourse/Structural State (16 Bytes SRAM, Zero Floats) ---

GENDER_F = {
    "she", "her", "hers", "girl", "lily", "mia", "anna", "emma", "lucy",
    "sara", "sarah", "mom", "mommy", "mother", "sister", "queen", "princess",
}
GENDER_M = {
    "he", "him", "his", "boy", "tim", "tom", "sam", "max", "ben", "bob",
    "jack", "leo", "dad", "daddy", "father", "brother", "king", "prince",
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


class CompactBitwiseState:
    """
    16-bit sticky TTL bitwise recurrent state register (16 bytes SRAM, zero floats).
    Tracks discourse & structural state far beyond the 8-char positional window and
    resets cleanly on story boundaries ('\\n\\n').
    """
    N_BITS = 16

    def __init__(self):
        self.reset()

    def reset(self):
        self.ttl = [0] * self.N_BITS
        self.in_quote = 0
        self.past_sent = 0
        self.story_pos = 0
        self.cur_word = []
        self.prev_ch = ""

    def step_char(self, ch: str):
        if ch == "\n" and self.prev_ch == "\n":
            self.reset()
            return
        self.story_pos += 1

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
                    self.ttl[4] = 120
                    if self.ttl[5] > 16:
                        self.ttl[5] = 16
                if w in GENDER_M:
                    self.ttl[5] = 120
                    if self.ttl[4] > 16:
                        self.ttl[4] = 16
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
        self.ttl[3] = 1 if len(self.cur_word) >= 5 else 0
        self.ttl[15] = 1 if self.story_pos >= 250 else 0

    def active_bits(self) -> list[int]:
        return [i for i in range(self.N_BITS) if self.ttl[i] > 0]


def build_dataset(text: str, window: int = 8, lowercase: bool = True):
    if lowercase:
        text = text.lower()
    text = "".join(ch if (32 <= ord(ch) < 127 or ch == "\n") else " " for ch in text)
    chars = sorted(list(set(text)))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    V = len(chars)

    ids = [stoi[c] for c in text]
    N = len(ids) - window
    L_local = window * V
    L_pad = L_local + CompactBitwiseState.N_BITS

    X_ids = torch.tensor(ids, dtype=torch.long).unfold(0, window, 1)[:N]
    Y = torch.tensor(ids[window:], dtype=torch.long)

    st = CompactBitwiseState()
    state_tensor = torch.full((N, CompactBitwiseState.N_BITS), L_pad, dtype=torch.long)

    # Strictly causal pure-boolean story-ring echo: longest matching suffix k in (2..6)
    # within lag [8, 256] inside the same story (mutually exclusive per target char v).
    ks = (2, 3, 4, 5, 6)
    echo_mask = torch.zeros((N, len(ks), V), dtype=torch.uint8)
    story_start = 0
    nl_id = stoi.get("\n", -1)
    seen = [{} for _ in ks]

    for i in range(window):
        st.step_char(text[i])

    for i in range(N):
        t = i + window
        if t >= 2 and ids[t - 1] == nl_id and ids[t - 2] == nl_id:
            story_start = t
            seen = [{} for _ in ks]

        for j, b in enumerate(st.active_bits()):
            state_tensor[i, j] = L_local + b

        lo = max(story_start, t - 256)
        hi = t - 8
        # Assign each candidate char v ONLY to its longest matching echo order (no double-counting)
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

        # Insert (t, ids[t]) AFTER querying (100% strictly causal)
        for ki, k in enumerate(ks):
            if t - k >= story_start:
                gram = tuple(ids[t - k : t])
                lst = seen[ki].get(gram)
                if lst is None:
                    seen[ki][gram] = [(t, ids[t])]
                else:
                    lst.append((t, ids[t]))

        st.step_char(text[t])

    split = int(0.90 * N)
    return (
        X_ids[:split], Y[:split], state_tensor[:split], echo_mask[:split],
        X_ids[split:], Y[split:], state_tensor[split:], echo_mask[split:],
        stoi, itos, V, window,
    )


# --- 3. V8 Recurrent Coalesced Integer Tsetlin LM (Zero Floats, Zero Backprop) ---

class RecurrentCoalescedTsetlinLM:
    """
    Pure Boolean/Integer Recurrent Tsetlin Machine LM (v8):
      - Local multi-scale coalesced clause bank (tiers 1..8 over 8-char window)
      - Compact 16-bit recurrent discourse/structural state bank (16 bytes SRAM)
      - Mutually exclusive 5-byte pure-boolean story-ring echo (lag 8..256 within story)
      - Two-phase training: clause discovery + frozen-clause balanced Granmo calibration
      - Pure-integer Top-k sampler (power-of-2 LUT + xorshift32 + n-gram loop guard)
    """
    def __init__(self, window: int, n_classes: int, n_local: int = 5120, n_rec: int = 640,
                 T: int = 180, s: float = 12.0, n_states: int = 100, w_max: int = 127,
                 neg_k: float = 2.0, hard_prob: float = 0.35, use_echo: bool = True):
        self.W_len = window
        self.V = n_classes
        self.L_local = window * n_classes
        self.L_state = CompactBitwiseState.N_BITS
        self.L = self.L_local + self.L_state
        self.L_pad = self.L  # dummy zero row for fixed-width sparse lookup
        self.n_local = n_local
        self.n_rec = n_rec
        self.C = n_local + n_rec
        self.T = T
        self.s = s
        self.N = n_states
        self.w_max = w_max
        self.neg_rate = neg_k / max(1, n_classes - 1)
        self.hard_prob = hard_prob
        self.use_echo = use_echo

        tier_fracs = [0.008, 0.1125, 0.35, 0.255, 0.14, 0.07, 0.037, 0.0275]
        counts = [max(1, int(round(f * n_local))) for f in tier_fracs]
        if n_local >= 256:
            counts[0] = min(n_classes, max(counts[0], n_classes))
        counts[2] += n_local - sum(counts)

        self.local_ranges = []
        tier_id = torch.empty(self.C, dtype=torch.long, device=DEVICE)
        offset = 0
        for k, cnt in enumerate(counts, start=1):
            self.local_ranges.append((k, offset, offset + cnt))
            tier_id[offset:offset + cnt] = k
            offset += cnt

        self.rec_ranges = []
        if n_rec > 0:
            r1 = n_rec // 2
            r2 = n_rec - r1
            self.rec_ranges.append((2, 9, offset, offset + r1))
            tier_id[offset:offset + r1] = 9
            offset += r1
            self.rec_ranges.append((3, 10, offset, offset + r2))
            tier_id[offset:offset + r2] = 10
            offset += r2

        self.tier_id = tier_id
        self.tier_cursor = {}
        for k, st, _ in self.local_ranges:
            self.tier_cursor[k] = st
        for _, tid, st, _ in self.rec_ranges:
            self.tier_cursor[tid] = st

        self.ta = torch.full((self.C, self.L), n_states - 15, dtype=torch.int16, device=DEVICE)
        self.inc_T = torch.zeros((self.L + 1, self.C), dtype=torch.uint8, device=DEVICE)
        self.lit_count = torch.zeros(self.C, dtype=torch.uint8, device=DEVICE)
        self.W = torch.zeros((self.C, n_classes), dtype=torch.int16, device=DEVICE)
        self.bias = torch.zeros(n_classes, dtype=torch.int16, device=DEVICE)
        # 5 integer echo weights (k = 2, 3, 4, 5, 6) -> 5 bytes!
        self.w_echo = torch.zeros(5, dtype=torch.int16, device=DEVICE)
        self.hits = torch.zeros(self.C, dtype=torch.int32, device=DEVICE)
        self.offsets = torch.arange(window, dtype=torch.long, device=DEVICE) * n_classes
        self.spec_lut = torch.arange(window + 5, dtype=torch.int32, device=DEVICE)

    def _sync_one(self, c: int):
        inc_row = (self.ta[c] > self.N).to(torch.uint8)
        self.inc_T[:self.L, c] = inc_row
        self.lit_count[c] = int(inc_row.sum().item())

    def _seed_local(self, c: int, local_lits: torch.Tensor, k: int, y_pos: int):
        self.ta[c].fill_(self.N - 15)
        seed_lits = local_lits[self.W_len - k:]
        self.ta[c, seed_lits] = self.N + 3
        self.inc_T[:self.L, c] = 0
        self.inc_T[seed_lits, c] = 1
        self.lit_count[c] = k
        self.W[c].zero_()
        self.W[c, y_pos] = 1
        self.hits[c] = 1

    def _seed_recurrent(self, c: int, local_lits: torch.Tensor, state_lit: int, loc_k: int, y_pos: int):
        self.ta[c].fill_(self.N - 15)
        seed_loc = local_lits[self.W_len - loc_k:]
        self.ta[c, seed_loc] = self.N + 3
        self.ta[c, state_lit] = self.N + 3
        self.inc_T[:self.L, c] = 0
        self.inc_T[seed_loc, c] = 1
        self.inc_T[state_lit, c] = 1
        self.lit_count[c] = loc_k + 1
        self.W[c].zero_()
        self.W[c, y_pos] = 1
        self.hits[c] = 1

    def step_sample(self, local_lits: torch.Tensor, state_lits: torch.Tensor, y_pos: int,
                    echo_row: torch.Tensor | None = None, freeze_clauses: bool = False,
                    hard_override: float | None = None):
        active_lits = torch.cat([local_lits, state_lits]) if self.n_rec > 0 else local_lits
        matches = self.inc_T[active_lits].sum(dim=0, dtype=torch.uint8)
        fire = (self.lit_count > 0) & (matches == self.lit_count)
        fire_idx = fire.nonzero(as_tuple=True)[0]
        n_fire = fire_idx.numel()

        if n_fire > 0:
            spec = self.spec_lut[self.lit_count[fire_idx].long()]
            scores = self.bias.to(torch.int32) + (spec.unsqueeze(1) * self.W[fire_idx].to(torch.int32)).sum(dim=0)
            self.hits[fire_idx] += 1
        else:
            scores = self.bias.to(torch.int32)

        if self.use_echo and echo_row is not None:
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

        if self.use_echo and echo_row is not None:
            if do_pos:
                pos_e = echo_row[:, y_pos] > 0
                if pos_e.any():
                    self.w_echo[pos_e] = (self.w_echo[pos_e] + 1).clamp(0, 127)
            if neg_mask.any():
                neg_e = (echo_row[:, neg_mask].sum(dim=-1) > 0)
                if neg_e.any():
                    self.w_echo[neg_e] = (self.w_echo[neg_e] - 1).clamp(0, 127)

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

        # Type-Ia TA reinforcement on local firing clauses
        if n_fire > 0:
            pos_fire = fire_idx[(fire_idx < self.n_local) & (self.W[fire_idx, y_pos] > 0)]
            if pos_fire.numel() > 0:
                inc_act = self.inc_T[local_lits][:, pos_fire].T.bool()
                r_keep = (torch.rand_like(inc_act, dtype=torch.float32) < (self.s - 1.0) / self.s) & inc_act
                r_grow = (torch.rand_like(inc_act, dtype=torch.float32) < 0.12 / self.s) & (~inc_act)
                ta_act = self.ta[pos_fire.unsqueeze(1), local_lits.unsqueeze(0)]
                ta_act = (ta_act + r_keep.to(torch.int16) + r_grow.to(torch.int16)).clamp(1, 2 * self.N)
                self.ta[pos_fire.unsqueeze(1), local_lits.unsqueeze(0)] = ta_act
                if r_grow.any():
                    for c_i in pos_fire.tolist():
                        self._sync_one(c_i)

        # Near-miss Type-Ib skip-gram generalization on local clauses
        if torch.rand(1, device=DEVICE).item() < 0.15:
            loc_m = matches[:self.n_local]
            loc_lc = self.lit_count[:self.n_local]
            near_miss = (loc_lc >= 4) & (loc_m == (loc_lc - 1)) & (self.W[:self.n_local, y_pos] > 1)
            if near_miss.any():
                c_nm = int(near_miss.nonzero(as_tuple=True)[0][0].item())
                inc_col = self.inc_T[:self.L, c_nm].clone()
                inc_col[local_lits] = 0
                vl = inc_col.nonzero(as_tuple=True)[0]
                if vl.numel() > 0:
                    self.ta[c_nm, vl] = (self.ta[c_nm, vl] - 1).clamp(1, 2 * self.N)
                    self._sync_one(c_nm)

        # Multi-scale local clause seeding & hapax recycling
        fired_mask = [False] * 12
        if n_fire > 0:
            for t in self.tier_id[fire_idx].tolist():
                fired_mask[t] = True
        for k, start, end in self.local_ranges:
            if fired_mask[k]:
                continue
            cur = self.tier_cursor[k]
            if int(self.lit_count[cur].item()) == 0:
                self._seed_local(cur, local_lits, k, y_pos)
                self.tier_cursor[k] = start + ((cur - start + 1) % (end - start))
            else:
                cand = start + int(torch.randint(0, end - start, (1,), device=DEVICE).item())
                if int(self.hits[cand].item()) <= 2 and int(self.W[cand].abs().max().item()) <= 2:
                    self._seed_local(cand, local_lits, k, y_pos)
                elif torch.rand(1, device=DEVICE).item() < 0.05:
                    self.hits[cand] = max(0, int(self.hits[cand].item()) - 1)

        # Recurrent clause seeding (prioritize high-signal discourse bits 0..7 70% of the time)
        if self.n_rec > 0:
            valid_st = state_lits[state_lits < self.L_pad]
            if valid_st.numel() > 0:
                hi_st = valid_st[valid_st < (self.L_local + 8)]
                for loc_k, tid, start, end in self.rec_ranges:
                    pool = hi_st if (hi_st.numel() > 0 and torch.rand(1, device=DEVICE).item() < 0.70) else valid_st
                    st_lit = int(pool[int(torch.randint(0, pool.numel(), (1,), device=DEVICE).item())].item())
                    if fired_mask[tid]:
                        tier_fire = fire_idx[self.tier_id[fire_idx] == tid]
                        if (self.inc_T[st_lit, tier_fire] > 0).any():
                            continue
                    cur = self.tier_cursor[tid]
                    if int(self.lit_count[cur].item()) == 0:
                        self._seed_recurrent(cur, local_lits, st_lit, loc_k, y_pos)
                        self.tier_cursor[tid] = start + ((cur - start + 1) % (end - start))
                    else:
                        cand = start + int(torch.randint(0, end - start, (1,), device=DEVICE).item())
                        if int(self.hits[cand].item()) <= 3 and int(self.W[cand].abs().max().item()) <= 3:
                            self._seed_recurrent(cand, local_lits, st_lit, loc_k, y_pos)
                        elif torch.rand(1, device=DEVICE).item() < 0.06:
                            self.hits[cand] = max(0, int(self.hits[cand].item()) - 1)

    def predict_batch(self, X_ids: torch.Tensor, state_tensor: torch.Tensor,
                      echo_mask: torch.Tensor | None = None, W_override: torch.Tensor | None = None) -> torch.Tensor:
        B = X_ids.shape[0]
        X_loc = X_ids.to(DEVICE) + self.offsets.unsqueeze(0)
        X_lits = torch.cat([X_loc, state_tensor.to(DEVICE)], dim=1) if self.n_rec > 0 else X_loc
        scores_out = torch.empty((B, self.V), dtype=torch.float32, device=DEVICE)
        active_c = (self.lit_count > 0).nonzero(as_tuple=True)[0]
        if active_c.numel() == 0:
            scores_out[:] = self.bias.float()
            return scores_out

        inc_T_a = self.inc_T[:, active_c]
        lc_a = self.lit_count[active_c]
        W_use = self.W[active_c] if W_override is None else W_override[active_c]
        spec_w = self.spec_lut[lc_a.long()].float().unsqueeze(1) * W_use.float()
        bias_f = self.bias.float()
        echo_w = self.w_echo.float().view(1, 5, 1)

        for s in range(0, B, 128):
            e = min(B, s + 128)
            m = inc_T_a[X_lits[s:e]].sum(dim=1)
            fire = (m == lc_a.unsqueeze(0)).float()
            sc = bias_f + (fire @ spec_w)
            if self.use_echo and echo_mask is not None:
                sc = sc + (echo_w * echo_mask[s:e].to(DEVICE).float()).sum(dim=1)
            scores_out[s:e] = sc
        return scores_out

    def evaluate(self, X_val, Y_val, st_val, echo_val=None, max_eval: int = 2048,
                 W_override: torch.Tensor | None = None):
        scores = self.predict_batch(
            X_val[:max_eval], st_val[:max_eval],
            echo_val[:max_eval] if echo_val is not None else None,
            W_override=W_override,
        )
        Y_sub = Y_val[:max_eval].to(DEVICE)
        top1 = (scores.argmax(dim=-1) == Y_sub).float().mean().item() * 100.0
        top3 = (scores.topk(3, dim=-1).indices == Y_sub.unsqueeze(-1)).any(dim=-1).float().mean().item() * 100.0
        best_bpb, best_tau = 999.0, 1.0
        for tau in (10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0, 120.0):
            loss = F.cross_entropy(scores / tau, Y_sub).item()
            bpb = loss / math.log(2)
            if bpb < best_bpb:
                best_bpb, best_tau = bpb, tau
        return top1, top3, best_bpb, best_tau

    def footprint_report(self, min_abs_w: int = 1):
        active_mask = self.lit_count > 0
        active_clauses = int(active_mask.sum().item())
        active_lits = int(self.lit_count[active_mask].sum().item())
        rule_kb = (active_lits * 2 + active_clauses * 2) / 1024.0
        nz_w = int((self.W[active_mask].abs() >= min_abs_w).sum().item())
        # Sparse int8 weights + 40 int16 biases + 5 echo bytes + 16-byte state register
        w_sparse_kb = (nz_w * 2 + self.V * 2 + 5 + 16) / 1024.0
        return rule_kb, w_sparse_kb, active_clauses, active_lits / max(1, active_clauses)

    def generate_int_topk(self, seed_text: str, stoi, itos, length: int = 150,
                          top_k: int = 4, temp_int: int = 24, seed: int = 17) -> str:
        """100% pure-integer Top-k sampling (power-of-2 LUT + xorshift32 + 6-gram loop guard)."""
        out = seed_text.lower()
        st = CompactBitwiseState()
        for ch in out:
            st.step_char(ch)
        rng = seed & 0xFFFFFFFF
        ks = (2, 3, 4, 5, 6)

        for _ in range(length):
            ctx = out[-self.W_len:]
            if len(ctx) < self.W_len:
                ctx = (" " * (self.W_len - len(ctx))) + ctx
            ids = torch.tensor([[stoi.get(ch, 0) for ch in ctx]], dtype=torch.long)
            st_row = torch.full((1, CompactBitwiseState.N_BITS), self.L_pad, dtype=torch.long)
            for j, b in enumerate(st.active_bits()):
                st_row[0, j] = self.L_local + b

            e_row = torch.zeros((1, 5, self.V), dtype=torch.uint8)
            if self.use_echo:
                story = out.split("\n\n")[-1]
                s_ids = [stoi.get(ch, 0) for ch in story]
                t_len = len(s_ids)
                lo = max(0, t_len - 256)
                hi = t_len - 8
                best_ki = {}
                for ki, k in enumerate(ks):
                    if t_len >= k and hi > lo + k:
                        pat = s_ids[t_len - k:]
                        for pos in range(max(lo + k, k), hi + 1):
                            if s_ids[pos - k : pos] == pat:
                                best_ki[s_ids[pos]] = ki
                for nxt_v, ki in best_ki.items():
                    e_row[0, ki, nxt_v] = 1

            sc = self.predict_batch(ids, st_row, e_row)[0].to(torch.int32)

            # Pure-integer repeat loop guard over recent 120 chars (blocks 7-gram & 5-gram loops)
            recent = out[-120:]
            if len(recent) >= 7:
                p6 = out[-6:]
                for v in range(self.V):
                    if (p6 + itos[v]) in recent:
                        sc[v] -= 180
            recent_short = out[-36:]
            if len(recent_short) >= 5:
                p4 = out[-4:]
                for v in range(self.V):
                    if (p4 + itos[v]) in recent_short:
                        sc[v] -= 70

            if top_k <= 1:
                nxt = int(sc.argmax().item())
            else:
                vals, idx = sc.topk(top_k)
                s0 = int(vals[0].item())
                wts, total_w = [], 0
                for j in range(top_k):
                    gap = s0 - int(vals[j].item())
                    shift = max(0, 7 - (gap // max(1, temp_int)))
                    w = 1 << shift
                    wts.append(w)
                    total_w += w
                rng ^= (rng << 13) & 0xFFFFFFFF
                rng ^= (rng >> 17) & 0xFFFFFFFF
                rng ^= (rng << 5) & 0xFFFFFFFF
                pick = rng % total_w
                acc = 0
                nxt = int(idx[0].item())
                for j in range(top_k):
                    acc += wts[j]
                    if pick < acc:
                        nxt = int(idx[j].item())
                        break

            ch = itos[nxt]
            out += ch
            st.step_char(ch)
        return out

    def inspect_recurrent_rules(self, itos, k_show: int = 8):
        if self.n_rec <= 0:
            return
        print("\n--- Sample Learned Recurrent State Boolean Rules ---")
        rec_slice = torch.arange(self.n_local, self.C, device=DEVICE)
        active = rec_slice[(self.lit_count[rec_slice] > 0) & (self.hits[rec_slice] >= 20)]
        if active.numel() == 0:
            return
        max_w, best_v = self.W[active].max(dim=-1)
        order = (max_w.to(torch.int32) * self.hits[active].clamp(1, 200)).argsort(descending=True)
        for idx in order[:k_show].tolist():
            c = int(active[idx].item())
            lits = self.inc_T[:self.L, c].nonzero(as_tuple=True)[0].tolist()
            parts = []
            for l in lits:
                if l < self.L_local:
                    parts.append(f"pos[{l // self.V - self.W_len}]=={itos[l % self.V]!r}")
                else:
                    parts.append(f"STATE[{STATE_NAMES[l - self.L_local]}]")
            ch = itos[int(best_v[idx].item())]
            w = int(max_w[idx].item())
            print(f"  [hits={int(self.hits[c].item()):4d}, w={w:+3d} -> {ch!r}] IF " + " AND ".join(parts))


# --- 4. Run v8 Benchmark ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, default=None, help="Optional local TinyStories .txt file")
    parser.add_argument("--local-clauses", type=int, default=5120)
    parser.add_argument("--rec-clauses", type=int, default=640)
    parser.add_argument("--no-recurrent", action="store_true")
    parser.add_argument("--no-echo", action="store_true")
    parser.add_argument("--epochs", type=int, default=4, help="Phase 1 clause-discovery epochs (54k steps each)")
    parser.add_argument("--freeze-epochs", type=int, default=4, help="Phase 2 frozen-clause balanced calibration passes")
    parser.add_argument("--steps", type=int, default=54000)
    args = parser.parse_args()

    text = load_tinystories_text(args.file, max_chars=120_000)
    (
        X_tr, Y_tr, st_tr, echo_tr,
        X_val, Y_val, st_val, echo_val,
        stoi, itos, V, W,
    ) = build_dataset(text, window=8, lowercase=True)

    n_rec = 0 if args.no_recurrent else args.rec_clauses
    use_echo = not args.no_echo
    tm = RecurrentCoalescedTsetlinLM(
        window=W, n_classes=V, n_local=args.local_clauses, n_rec=n_rec,
        T=180, s=12.0, w_max=127, neg_k=2.0, hard_prob=0.35, use_echo=use_echo,
    )

    offsets = torch.arange(W, dtype=torch.long, device=DEVICE) * V
    X_tr_lits = X_tr.to(DEVICE) + offsets.unsqueeze(0)
    Y_tr_dev = Y_tr.to(DEVICE)
    st_tr_dev = st_tr.to(DEVICE)
    echo_tr_dev = echo_tr.to(DEVICE)

    print(
        f"Device: {DEVICE} | Vocab: {V} chars | Window: {W} | Local Clauses: {args.local_clauses} | "
        f"Recurrent Clauses: {n_rec} (16-bit state) | Story Echo: {use_echo}"
    )

    t0 = time.time()
    # Phase 1: Joint clause discovery + integer weight learning
    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(len(X_tr_lits), device=DEVICE)[:min(args.steps, len(X_tr_lits))]
        X_ep, Y_ep, S_ep, E_ep = X_tr_lits[perm], Y_tr_dev[perm], st_tr_dev[perm], echo_tr_dev[perm]
        for i in range(len(perm)):
            tm.step_sample(X_ep[i], S_ep[i], int(Y_ep[i].item()), E_ep[i], freeze_clauses=False)
        top1, top3, bpb, tau = tm.evaluate(X_val, Y_val, st_val, echo_val)
        rule_kb, w_sp_kb, act_c, avg_l = tm.footprint_report(min_abs_w=1)
        print(
            f"Phase1 Ep {ep}/{args.epochs} | Top-1: {top1:5.1f}% | Top-3: {top3:5.1f}% | "
            f"Calib BPB: {bpb:5.3f} (tau={tau:g}) | Avg Lits: {avg_l:4.1f} | "
            f"w_echo={tm.w_echo.tolist()} | {time.time()-t0:5.1f}s"
        )

    # Phase 2: Frozen-clause balanced Granmo calibration (hard_prob=0 -> exact integer log-odds)
    for fp in range(1, args.freeze_epochs + 1):
        perm = torch.randperm(len(X_tr_lits), device=DEVICE)
        X_ep, Y_ep, S_ep, E_ep = X_tr_lits[perm], Y_tr_dev[perm], st_tr_dev[perm], echo_tr_dev[perm]
        for i in range(len(perm)):
            tm.step_sample(X_ep[i], S_ep[i], int(Y_ep[i].item()), E_ep[i],
                           freeze_clauses=True, hard_override=0.0)
        top1, top3, bpb, tau = tm.evaluate(X_val, Y_val, st_val, echo_val)
        print(
            f"Phase2 FRZ {fp}/{args.freeze_epochs} | Top-1: {top1:5.1f}% | Top-3: {top3:5.1f}% | "
            f"Calib BPB: {bpb:5.3f} (tau={tau:g}) | w_echo={tm.w_echo.tolist()} | {time.time()-t0:5.1f}s"
        )

    rule_kb, w_sp1_kb, act_c, avg_l = tm.footprint_report(min_abs_w=1)
    _, w_sp3_kb, _, _ = tm.footprint_report(min_abs_w=3)
    W_pruned = tm.W.clone()
    W_pruned[W_pruned.abs() < 3] = 0
    pt1, pt3, pbpb, ptau = tm.evaluate(X_val, Y_val, st_val, echo_val, W_override=W_pruned)

    print(
        f"\nESP32-S3 Footprint ({act_c:,} active clauses, avg {avg_l:.1f} lits, 16-byte state, 5-byte echo):\n"
        f"  Rules (sparse uint16):  {rule_kb:5.1f} KB\n"
        f"  Full int8 W (sparse):   {w_sp1_kb:5.1f} KB  (Total: {rule_kb + w_sp1_kb:5.1f} KB)\n"
        f"  Pruned |W|>=3 (sparse): {w_sp3_kb:5.1f} KB  (Total: {rule_kb + w_sp3_kb:5.1f} KB) "
        f"-> Top-1: {pt1:5.1f}% | Top-3: {pt3:5.1f}% | Calib BPB: {pbpb:5.3f} (tau={ptau:g})"
    )

    print("\n--- Pure Boolean + Pure-Integer Top-4 Sampling (Zero Floats, Zero Backprop) ---")
    prompts = [
        "once upo",
        "one day,",
        "the litt",
        "once upon a time, there was a little girl named lily. ",
        "once upon a time, there was a little boy named max. ",
    ]
    for idx_p, prompt in enumerate(prompts):
        print(f"\nPrompt {prompt!r}")
        print("  [GREEDY] -> " + tm.generate_int_topk(prompt, stoi, itos, length=130, top_k=1))
        print("  [INT-K4] -> " + tm.generate_int_topk(prompt, stoi, itos, length=130, top_k=4, temp_int=22, seed=17 + idx_p * 31))

    tm.inspect_recurrent_rules(itos, k_show=8)
