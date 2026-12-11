import time
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)

# --- 1. Exact Track 2 Byte-Level English Corpus ---

PHRASES = [
    "the cat sat on the mat. ",
    "a small bird flew over the tall tree. ",
    "pip runs fast on the cardputer. ",
    "if x is two then y is four. ",
    "the sun rose behind the blue hills. ",
    "she opened the box and found a key. ",
]

def build_dataset(window: int = 8, n_phrases: int = 400):
    g = torch.Generator().manual_seed(9)
    raw = "".join(PHRASES[torch.randint(0, len(PHRASES), (1,), generator=g).item()] for _ in range(n_phrases))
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

    # Encode each 8-char window as a flat binary vector (window * V bits)
    X_bin = torch.zeros((len(xs), window * V), dtype=torch.float32)
    for pos in range(window):
        X_bin[torch.arange(len(xs)), pos * V + X_ids[:, pos]] = 1.0

    # Literals = [x, NOT x] -> shape (N, 2 * F)
    X_lit = torch.cat([X_bin, 1.0 - X_bin], dim=-1)

    split = int(0.85 * len(X_lit))
    return (
        X_lit[:split].to(DEVICE), Y[:split].to(DEVICE),
        X_lit[split:].to(DEVICE), Y[split:].to(DEVICE),
        stoi, itos, V, window
    )

# --- 2. Coalesced Tsetlin Machine (Zero Floats / Zero Backprop at Inference) ---

class CoalescedTsetlinLM:
    def __init__(self, n_literals: int, n_classes: int, n_clauses: int = 512,
                 T: int = 20, s: float = 5.0, n_states: int = 100):
        self.L = n_literals
        self.V = n_classes
        self.C = n_clauses
        self.T = T
        self.s = s
        self.N = n_states  # Threshold: state > N => literal is INCLUDED

        # TA states in [1, 2N], initialized just below threshold (sparse start)
        self.ta = torch.randint(n_states - 5, n_states + 1, (n_clauses, n_literals),
                                dtype=torch.int16, device=DEVICE)
        # Integer clause-to-class weights: initialized to {-1, +1}
        self.W = (torch.randint(0, 2, (n_classes, n_clauses), device=DEVICE) * 2 - 1).to(torch.int16)

    def eval_clauses(self, x_lit: torch.Tensor) -> torch.Tensor:
        """Pure boolean AND: clause fires iff NO included literal is 0."""
        inc = (self.ta > self.N).float()                 # (C, L)
        violations = (1.0 - x_lit) @ inc.T               # (B, C)
        return (violations == 0)                         # (B, C) bool

    def predict(self, x_lit: torch.Tensor) -> torch.Tensor:
        c = self.eval_clauses(x_lit).float()             # (B, C)
        return c @ self.W.float().T                      # (B, V)

    def step_sample(self, x_lit: torch.Tensor, y_pos: int):
        """Online Type I & Type II Tsetlin Automaton update for a single sample."""
        inc = (self.ta > self.N)                         # (C, L) bool
        # Clause fires iff no included literal is 0
        x_bool = x_lit > 0.5                             # (L,) bool
        c_fire = ~(inc & (~x_bool)).any(dim=-1)          # (C,) bool

        scores = (self.W[:, c_fire].sum(dim=-1) if c_fire.any()
                  else torch.zeros(self.V, dtype=torch.int32, device=DEVICE))

        # Pick a negative class (hardest wrong class 50% of the time, random 50%)
        if torch.rand(1, device=DEVICE).item() < 0.5:
            scores_masked = scores.clone()
            scores_masked[y_pos] = -10**9
            y_neg = int(scores_masked.argmax().item())
        else:
            y_neg = int(torch.randint(0, self.V - 1, (1,), device=DEVICE).item())
            if y_neg >= y_pos:
                y_neg += 1

        # Feedback probabilities clamped by threshold T
        v_pos = max(-self.T, min(self.T, int(scores[y_pos].item())))
        v_neg = max(-self.T, min(self.T, int(scores[y_neg].item())))
        p_pos = (self.T - v_pos) / (2.0 * self.T)
        p_neg = (self.T + v_neg) / (2.0 * self.T)

        for cls, prob, is_pos in ((y_pos, p_pos, True), (y_neg, p_neg, False)):
            if prob <= 0.0:
                continue
            update_c = torch.rand(self.C, device=DEVICE) < prob
            if not update_c.any():
                continue

            w_cls = self.W[cls]
            # Positive feedback if (is_pos and w >= 0) or (not is_pos and w < 0)
            want_type1 = update_c & ((w_cls >= 0) if is_pos else (w_cls < 0))
            want_type2 = update_c & (~want_type1)

            # Update integer weights for firing clauses
            fire_up = update_c & c_fire
            if fire_up.any():
                delta = 1 if is_pos else -1
                self.W[cls, fire_up] = (self.W[cls, fire_up] + delta).clamp(-64, 64)

            # --- Type I Feedback (Recognize Pattern) ---
            if want_type1.any():
                t1_fire = want_type1 & c_fire
                t1_miss = want_type1 & (~c_fire)
                if t1_fire.any():
                    idx = t1_fire.nonzero(as_tuple=True)[0]
                    # Reinforce matching literals (x=1) with prob (s-1)/s
                    r_inc = (torch.rand((len(idx), self.L), device=DEVICE) < (self.s - 1.0) / self.s) & x_bool
                    # Weaken non-matching literals (x=0) with prob 1/s
                    r_dec = (torch.rand((len(idx), self.L), device=DEVICE) < 1.0 / self.s) & (~x_bool)
                    self.ta[idx] = (self.ta[idx] + r_inc.to(torch.int16) - r_dec.to(torch.int16)).clamp(1, 2 * self.N)
                if t1_miss.any():
                    idx = t1_miss.nonzero(as_tuple=True)[0]
                    r_dec = torch.rand((len(idx), self.L), device=DEVICE) < 1.0 / self.s
                    self.ta[idx] = (self.ta[idx] - r_dec.to(torch.int16)).clamp(1, 2 * self.N)

            # --- Type II Feedback (Eliminate False Positives) ---
            if want_type2.any():
                t2_fire = want_type2 & c_fire
                if t2_fire.any():
                    idx = t2_fire.nonzero(as_tuple=True)[0]
                    # Push excluded 0-literals toward inclusion to block this false positive
                    add_mask = (~inc[idx]) & (~x_bool)
                    self.ta[idx] = (self.ta[idx] + add_mask.to(torch.int16)).clamp(1, 2 * self.N)

    def generate(self, seed_text: str, stoi, itos, V: int, window: int, length: int = 80) -> str:
        out = seed_text
        for _ in range(length):
            ctx = out[-window:]
            x_bin = torch.zeros((1, window * V), device=DEVICE)
            for pos, ch in enumerate(ctx):
                if ch in stoi:
                    x_bin[0, pos * V + stoi[ch]] = 1.0
            x_lit = torch.cat([x_bin, 1.0 - x_bin], dim=-1)
            nxt = int(self.predict(x_lit)[0].argmax().item())
            out += itos[nxt]
        return out

# --- 3. Train & Generate ---

if __name__ == "__main__":
    print(f"Running Coalesced Tsetlin LM on {DEVICE}...")
    X_tr, Y_tr, X_val, Y_val, stoi, itos, V, W = build_dataset(window=8, n_phrases=350)
    tm = CoalescedTsetlinLM(n_literals=X_tr.shape[1], n_classes=V, n_clauses=512, T=20, s=5.0)

    print(f"Vocab: {V} chars | Window: {W} | Literals: {X_tr.shape[1]} | Clauses: {tm.C}")
    t0 = time.time()
    n_epochs = 6
    n_steps_per_epoch = min(2500, len(X_tr))

    for ep in range(1, n_epochs + 1):
        perm = torch.randperm(len(X_tr), device=DEVICE)[:n_steps_per_epoch]
        for i in perm:
            tm.step_sample(X_tr[i], int(Y_tr[i].item()))

        preds = tm.predict(X_val).argmax(dim=-1)
        acc = (preds == Y_val).float().mean().item() * 100.0
        avg_lits = (tm.ta > tm.N).float().sum(dim=-1).mean().item()
        print(f"Epoch {ep}/{n_epochs} | Val Acc: {acc:5.1f}% | Avg Literals/Clause: {avg_lits:4.1f} | Elapsed: {time.time()-t0:4.1f}s")

    print("\n--- Pure Boolean Logic Generation (Zero Floats, Zero Backprop) ---")
    for prompt in ["the cat ", "pip runs", "if x is "]:
        print(f"Prompt '{prompt}' -> {tm.generate(prompt, stoi, itos, V, W, length=60)}")
