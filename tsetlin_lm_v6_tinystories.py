import argparse
import math
import time
import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)

# --- 1. Real TinyStories Loader (Local File -> HuggingFace -> Fallback) ---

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

def build_dataset(text: str, window: int = 8, lowercase: bool = True):
    if lowercase:
        text = text.lower()
    # Keep printable ASCII + newline
    text = "".join(ch if (32 <= ord(ch) < 127 or ch == "\n") else " " for ch in text)
    chars = sorted(list(set(text)))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    V = len(chars)

    ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    # Build sliding windows: (N, window)
    N = len(ids) - window
    X_ids = ids.unfold(0, window, 1)[:N]
    Y = ids[window:]

    split = int(0.90 * N)
    return X_ids[:split], Y[:split], X_ids[split:], Y[split:], stoi, itos, V, window

def encode_batch(X_ids: torch.Tensor, V: int, window: int) -> torch.Tensor:
    """Convert (B, window) char IDs into (B, window * V) boolean positive literals."""
    B = X_ids.shape[0]
    X_bin = torch.zeros((B, window * V), dtype=torch.bool, device=DEVICE)
    offsets = torch.arange(window, device=DEVICE).unsqueeze(0) * V
    X_bin.scatter_(1, X_ids.to(DEVICE) + offsets, True)
    return X_bin

# --- 2. V5 Multi-Class Tsetlin LM (Quadratic Specificity Voting) ---

class MultiClassTsetlinLM:
    def __init__(self, n_literals: int, n_classes: int, clauses_per_class: int = 128,
                 T: int = 160, s: float = 16.0, n_states: int = 100):
        self.L = n_literals
        self.V = n_classes
        self.C = clauses_per_class
        self.half = clauses_per_class // 2
        self.T = T
        self.s = s
        self.N = n_states
        self.ta = torch.full(
            (n_classes, clauses_per_class, n_literals),
            n_states - 1, dtype=torch.int16, device=DEVICE
        )

    def _class_score_and_fire(self, cls: int, x_bool: torch.Tensor):
        inc = self.ta[cls] > self.N
        lit_count = inc.sum(dim=-1).to(torch.int32)
        fire = (lit_count > 0) & (~(inc & (~x_bool)).any(dim=-1))
        votes = fire.to(torch.int32) * (lit_count * lit_count)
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

        if want_t2.any():
            t2_fire = want_t2 & fire
            if t2_fire.any():
                idx = t2_fire.nonzero(as_tuple=True)[0]
                add_mask = (~inc[idx]) & (~x_bool) & (torch.rand((len(idx), self.L), device=DEVICE) < 0.05)
                self.ta[cls, idx] = (self.ta[cls, idx] + add_mask.to(torch.int16)).clamp(1, 2 * self.N)

    def predict(self, X_bool: torch.Tensor) -> torch.Tensor:
        inc = (self.ta > self.N).float()
        lit_count = inc.sum(dim=-1)
        inv_x = (~X_bool).float()
        viol = (inv_x @ inc.view(self.V * self.C, self.L).T).view(-1, self.V, self.C)
        votes = (viol == 0).float() * (lit_count * lit_count).unsqueeze(0)
        return votes[:, :, :self.half].sum(dim=-1) - votes[:, :, self.half:].sum(dim=-1)

    def step_sample(self, x_bool: torch.Tensor, y_pos: int):
        self._update_class(y_pos, x_bool, is_pos=True)
        scores = self.predict(x_bool.unsqueeze(0))[0]
        scores[y_pos] = -1e9
        y_neg = int(scores.argmax().item())
        self._update_class(y_neg, x_bool, is_pos=False)

    def evaluate(self, X_ids: torch.Tensor, Y: torch.Tensor, V: int, window: int, max_eval: int = 2048):
        X_sub = encode_batch(X_ids[:max_eval], V, window)
        Y_sub = Y[:max_eval].to(DEVICE)
        scores = self.predict(X_sub)

        top1 = (scores.argmax(dim=-1) == Y_sub).float().mean().item() * 100.0
        top3 = (scores.topk(3, dim=-1).indices == Y_sub.unsqueeze(-1)).any(dim=-1).float().mean().item() * 100.0

        # Calibrate single temperature tau to compute apples-to-apples BPB
        best_bpb, best_tau = 999.0, 1.0
        for tau in (2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0):
            loss = F.cross_entropy(scores / tau, Y_sub).item()
            bpb = loss / math.log(2)
            if bpb < best_bpb:
                best_bpb, best_tau = bpb, tau
        return top1, top3, best_bpb, best_tau

    def footprint_report(self):
        inc = self.ta > self.N
        total_bits = self.V * self.C * self.L
        dense_kb = total_bits / 8.0 / 1024.0
        active_lits = int(inc.sum().item())
        active_clauses = int((inc.sum(dim=-1) > 0).sum().item())
        # Sparse storage: 2 bytes per active literal (uint16 literal ID) + 2 bytes per active clause header
        sparse_kb = (active_lits * 2 + active_clauses * 2) / 1024.0
        return dense_kb, sparse_kb, active_clauses, active_lits / max(1, active_clauses)

    def generate(self, seed_text: str, stoi, itos, V: int, window: int, length: int = 100) -> str:
        out = seed_text.lower()
        for _ in range(length):
            ctx = out[-window:]
            ids = torch.tensor([[stoi.get(ch, 0) for ch in ctx]], dtype=torch.long)
            x_bin = encode_batch(ids, V, window)
            nxt = int(self.predict(x_bin)[0].argmax().item())
            out += itos[nxt]
        return out

# --- 3. Run Stress Test ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, default=None, help="Optional local TinyStories .txt file")
    parser.add_argument("--clauses", type=int, default=128, help="Clauses per character class")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--steps", type=int, default=4000, help="Samples per epoch")
    args = parser.parse_args()

    text = load_tinystories_text(args.file, max_chars=120_000)
    X_tr, Y_tr, X_val, Y_val, stoi, itos, V, W = build_dataset(text, window=8, lowercase=True)
    tm = MultiClassTsetlinLM(
        n_literals=W * V, n_classes=V,
        clauses_per_class=args.clauses, T=160, s=16.0
    )

    print(f"Device: {DEVICE} | Vocab: {V} chars | Window: {W} | Literals: {W*V} | Clauses/Class: {args.clauses}")
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(len(X_tr))[:args.steps]
        X_ep = encode_batch(X_tr[perm], V, W)
        Y_ep = Y_tr[perm]
        for i in range(len(perm)):
            tm.step_sample(X_ep[i], int(Y_ep[i].item()))

        top1, top3, bpb, tau = tm.evaluate(X_val, Y_val, V, W)
        dense_kb, sparse_kb, act_c, avg_l = tm.footprint_report()
        print(
            f"Epoch {ep}/{args.epochs} | Top-1: {top1:5.1f}% | Top-3: {top3:5.1f}% | "
            f"Calib BPB: {bpb:5.3f} (tau={tau:g}) | Avg Lits: {avg_l:4.1f} | "
            f"Sparse: {sparse_kb:5.1f} KB | {time.time()-t0:5.1f}s"
        )

    dense_kb, sparse_kb, act_c, avg_l = tm.footprint_report()
    print(f"\nESP32-S3 Footprint -> Dense Bitmask: {dense_kb:.1f} KB | Sparse Rule List: {sparse_kb:.1f} KB ({act_c:,} active clauses)")

    print("\n--- Pure Boolean Logic TinyStories Generation ---")
    for prompt in ["once upo", "one day,", "the litt"]:
        print(f"Prompt '{prompt}' -> {tm.generate(prompt, stoi, itos, V, W, length=90)}")
