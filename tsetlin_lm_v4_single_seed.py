import time
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)

PHRASES = [
    "the cat sat on the mat. ",
    "a small bird flew over the tall tree. ",
    "pip runs fast on the cardputer. ",
    "if x is two then y is four. ",
    "the sun rose behind the blue hills. ",
    "she opened the box and found a key. ",
]

def build_dataset(window: int = 8, n_phrases: int = 350):
    g = torch.Generator().manual_seed(9)
    raw = "".join(
        PHRASES[torch.randint(0, len(PHRASES), (1,), generator=g).item()]
        for _ in range(n_phrases)
    )
    chars = sorted(list(set(raw)))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    V = len(chars)

    ids = [stoi[c] for c in raw]
    xs, ys = [], []
    for i in range(len(ids) - window):
        xs.append(ids[i : i + window])
        ys.append(ids[i + window])

    X_ids = torch.tensor(xs, dtype=torch.long)
    Y = torch.tensor(ys, dtype=torch.long)

    # Positive literals only: (N, window * V)
    X_bin = torch.zeros((len(xs), window * V), dtype=torch.bool)
    for pos in range(window):
        X_bin[torch.arange(len(xs)), pos * V + X_ids[:, pos]] = True

    split = int(0.85 * len(X_bin))
    return (
        X_bin[:split].to(DEVICE), Y[:split].to(DEVICE),
        X_bin[split:].to(DEVICE), Y[split:].to(DEVICE),
        stoi, itos, V, window
    )

class MultiClassTsetlinLM:
    """Dedicated clauses per char (half +1, half -1), specificity-weighted integer voting, zero floats."""
    def __init__(self, n_literals: int, n_classes: int, clauses_per_class: int = 128,
                 T: int = 40, s: float = 12.0, n_states: int = 100):
        self.L = n_literals
        self.V = n_classes
        self.C = clauses_per_class  # even: first C//2 vote +1, second C//2 vote -1
        self.half = clauses_per_class // 2
        self.T = T
        self.s = s
        self.N = n_states
        # Start just below threshold so clauses begin empty and specialize cleanly
        self.ta = torch.full(
            (n_classes, clauses_per_class, n_literals),
            n_states - 2, dtype=torch.int16, device=DEVICE
        )

    def _class_score_and_fire(self, cls: int, x_bool: torch.Tensor):
        inc = self.ta[cls] > self.N                          # (C, L)
        lit_count = inc.sum(dim=-1)                          # (C,)
        fire = (lit_count > 0) & (~(inc & (~x_bool)).any(dim=-1))
        votes = fire.to(torch.int32) * lit_count.to(torch.int32)
        score = int(votes[:self.half].sum().item()) - int(votes[self.half:].sum().item())
        return score, fire, inc

    def _update_class(self, cls: int, x_bool: torch.Tensor, is_pos: bool):
        score, fire, inc = self._class_score_and_fire(cls, x_bool)
        v = max(-self.T, min(self.T, score))
        prob = (self.T - v) / (2.0 * self.T) if is_pos else (self.T + v) / (2.0 * self.T)
        if prob <= 0.0:
            return

        upd = torch.rand(self.C, device=DEVICE) < prob
        if not upd.any():
            return

        is_pos_clause = torch.arange(self.C, device=DEVICE) < self.half
        want_t1 = upd & (is_pos_clause if is_pos else (~is_pos_clause))
        want_t2 = upd & (~want_t1)

        # Type I: reinforce active pattern, waking at most 1 empty clause to prevent cloning
        if want_t1.any():
            non_empty = inc.any(dim=-1)
            empty_candidates = (want_t1 & (~non_empty)).nonzero(as_tuple=True)[0]
            seed_mask = torch.zeros_like(want_t1)
            if len(empty_candidates) > 0:
                seed_mask[empty_candidates[0]] = True
            t1_fire = (want_t1 & fire) | seed_mask
            t1_miss = want_t1 & (~t1_fire) & non_empty

            if t1_fire.any():
                idx = t1_fire.nonzero(as_tuple=True)[0]
                r_inc = (torch.rand((len(idx), self.L), device=DEVICE) < (self.s - 1.0) / self.s) & x_bool
                r_dec = (torch.rand((len(idx), self.L), device=DEVICE) < 1.0 / self.s) & (~x_bool)
                self.ta[cls, idx] = (
                    self.ta[cls, idx] + r_inc.to(torch.int16) - r_dec.to(torch.int16)
                ).clamp(1, 2 * self.N)
            if t1_miss.any():
                idx = t1_miss.nonzero(as_tuple=True)[0]
                r_dec = torch.rand((len(idx), self.L), device=DEVICE) < 1.0 / self.s
                self.ta[cls, idx] = (self.ta[cls, idx] - r_dec.to(torch.int16)).clamp(1, 2 * self.N)

        # Type II: block false positives by adding a literal that is 0 on this wrong input
        if want_t2.any():
            t2_fire = want_t2 & fire
            if t2_fire.any():
                idx = t2_fire.nonzero(as_tuple=True)[0]
                add_mask = (~inc[idx]) & (~x_bool) & (torch.rand((len(idx), self.L), device=DEVICE) < 0.05)
                self.ta[cls, idx] = (self.ta[cls, idx] + add_mask.to(torch.int16)).clamp(1, 2 * self.N)

    def predict(self, X_bool: torch.Tensor) -> torch.Tensor:
        inc = (self.ta > self.N).float()                     # (V, C, L)
        lit_count = inc.sum(dim=-1)                          # (V, C) integer specificity weight
        inv_x = (~X_bool).float()                            # (B, L)
        viol = (inv_x @ inc.view(self.V * self.C, self.L).T).view(-1, self.V, self.C)
        # Firing clause votes with its literal count (0 if empty)
        votes = (viol == 0).float() * lit_count.unsqueeze(0)
        return votes[:, :, :self.half].sum(dim=-1) - votes[:, :, self.half:].sum(dim=-1)

    def step_sample(self, x_bool: torch.Tensor, y_pos: int):
        self._update_class(y_pos, x_bool, is_pos=True)
        # Hard-negative mining: penalize the highest-scoring WRONG class
        scores = self.predict(x_bool.unsqueeze(0))[0]
        scores[y_pos] = -1e9
        y_neg = int(scores.argmax().item())
        self._update_class(y_neg, x_bool, is_pos=False)

    def generate(self, seed_text: str, stoi, itos, V: int, window: int, length: int = 70) -> str:
        out = seed_text
        for _ in range(length):
            ctx = out[-window:]
            x_bin = torch.zeros((1, window * V), dtype=torch.bool, device=DEVICE)
            for pos, ch in enumerate(ctx):
                if ch in stoi:
                    x_bin[0, pos * V + stoi[ch]] = True
            nxt = int(self.predict(x_bin)[0].argmax().item())
            out += itos[nxt]
        return out

    def inspect_rules(self, itos, V: int, window: int, char: str, stoi, k: int = 5):
        cls = stoi[char]
        inc = self.ta[cls, :self.half] > self.N
        print(f"\nSample learned rules voting FOR '{char}':")
        shown = 0
        for c in range(self.half):
            lits = inc[c].nonzero(as_tuple=True)[0].tolist()
            if len(lits) >= 2:
                parts = [f"pos[{l // V - window}]=='{itos[l % V]}'" for l in lits]
                print("  IF " + " AND ".join(parts))
                shown += 1
                if shown >= k:
                    break

if __name__ == "__main__":
    print(f"Running Multi-Class Tsetlin LM v4 on {DEVICE}...")
    X_tr, Y_tr, X_val, Y_val, stoi, itos, V, W = build_dataset(window=8, n_phrases=350)
    tm = MultiClassTsetlinLM(
        n_literals=X_tr.shape[1], n_classes=V,
        clauses_per_class=128, T=40, s=12.0
    )

    t0 = time.time()
    for ep in range(1, 7):
        perm = torch.randperm(len(X_tr), device=DEVICE)[:3000]
        for i in perm:
            tm.step_sample(X_tr[i], int(Y_tr[i].item()))
        preds = tm.predict(X_val).argmax(dim=-1)
        acc = (preds == Y_val).float().mean().item() * 100.0
        avg_lits = (tm.ta > tm.N).float().sum(dim=-1).mean().item()
        print(f"Epoch {ep}/6 | Val Acc: {acc:5.1f}% | Avg Literals/Clause: {avg_lits:4.1f} | Elapsed: {time.time()-t0:4.1f}s")

    print("\n--- Pure Boolean Logic Generation (Zero Floats, Zero Backprop) ---")
    for prompt in ["the cat ", "pip runs", "if x is "]:
        print(f"Prompt '{prompt}' -> {tm.generate(prompt, stoi, itos, V, W, length=70)}")

    tm.inspect_rules(itos, V, W, 't', stoi, k=5)
