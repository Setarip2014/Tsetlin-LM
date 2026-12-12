"""
Apples-to-Apples Control Benchmark: v10 2-Layer Popcount-POS Tsetlin-LM
vs. Matched ~266k-Parameter Ternary (1.58-bit QAT) & FP32 Gated-DeltaNet

All models share the EXACT same:
  - Raw text: roneneldan/TinyStories (620,000 chars, lowercase printable ASCII + newline)
  - Disjoint train split: chars [0..107,000] + [121,000..620,000] (606,002 chars)
  - Held-out val split: exact v6-v10 chars [108,000..120,000] (12,000 bytes)
  - Lossless tokenizer: WordBoundaryBPE-512 (2.97 B/tok, trained strictly on train split)
  - True Lossless BPB = sum(-log2 P(tok)) / exact_val_bytes on BOTH:
      * Val-2KB  (first 2,048 bytes = 711 tokens, matching v6-v10 epoch tables)
      * Val-12KB (full 12,000-byte validation set = 4,030 tokens)
  - Single-token recurrent CPU decode latency (us/tok over 200 generated tokens)
"""

import argparse
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from tsetlin_lm_v10_deep_pos import (
    DeepSyntacticTsetlinLM,
    TokenDiscourseState,
    WordBoundaryBPE,
    build_token_stream,
    learn_popcount_pos_clusters,
    load_tinystories_text,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --- 1. Textbook Gated-DeltaNet (Yang et al., ICLR 2025) with Optional BitNet-b1.58 Ternary QAT ---

class TernaryLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, bias: bool = False, ternary: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None
        self.ternary = ternary

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        if self.ternary:
            scale = w.abs().mean().clamp(min=1e-5)
            w_q = (w / scale).round().clamp(-1.0, 1.0) * scale
            w = w + (w_q - w).detach()
        return F.linear(x, w, self.bias)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


class GatedDeltaNetBlock(nn.Module):
    """S_t = alpha_t * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T, o_t = S_t^T q_t."""
    def __init__(self, d: int = 88, n_heads: int = 4, d_ff: int = 124, ternary: bool = True):
        super().__init__()
        self.d = d
        self.h = n_heads
        self.hd = d // n_heads
        self.norm1 = RMSNorm(d)
        self.qkv = TernaryLinear(d, 3 * d, ternary=ternary)
        self.conv_qkv = nn.Conv1d(3 * d, 3 * d, kernel_size=4, padding=3, groups=3 * d)
        self.ab_proj = TernaryLinear(d, 2 * n_heads, bias=True, ternary=ternary)
        self.g_proj = TernaryLinear(d, d, ternary=ternary)
        self.o_proj = TernaryLinear(d, d, ternary=ternary)
        self.o_norm = RMSNorm(self.hd)

        self.norm2 = RMSNorm(d)
        self.w1 = TernaryLinear(d, d_ff, ternary=ternary)
        self.w2 = TernaryLinear(d, d_ff, ternary=ternary)
        self.w3 = TernaryLinear(d_ff, d, ternary=ternary)

    def forward(self, x: torch.Tensor, state=None, conv_cache=None):
        B, T, D = x.shape
        u = self.norm1(x)
        qkv_raw = self.qkv(u).transpose(1, 2)  # (B, 3D, T)
        if conv_cache is None:
            qkv = F.silu(self.conv_qkv(qkv_raw)[:, :, :T]).transpose(1, 2)
            new_conv = qkv_raw[:, :, -3:] if T >= 3 else F.pad(qkv_raw, (3 - T, 0))
        else:
            # Exact causal streaming conv1d with 3-step history cache
            cat = torch.cat([conv_cache, qkv_raw], dim=2)  # (B, 3D, 3 + T)
            qkv = F.silu(F.conv1d(cat, self.conv_qkv.weight, self.conv_qkv.bias, groups=3 * D)).transpose(1, 2)
            new_conv = cat[:, :, -3:]

        q, k, v = qkv.chunk(3, dim=-1)
        q = F.normalize(q.view(B, T, self.h, self.hd), p=2, dim=-1)
        k = F.normalize(k.view(B, T, self.h, self.hd), p=2, dim=-1)
        v = v.view(B, T, self.h, self.hd)

        ab = self.ab_proj(u)
        alpha = torch.sigmoid(ab[:, :, :self.h] + 2.0)
        beta = torch.sigmoid(ab[:, :, self.h:])

        BH = B * self.h
        S = torch.zeros(BH, self.hd, self.hd, device=x.device, dtype=x.dtype) if state is None else state
        outs = []
        for t in range(T):
            kt = k[:, t].reshape(BH, self.hd, 1)
            vt = v[:, t].reshape(BH, self.hd, 1)
            qt = q[:, t].reshape(BH, self.hd, 1)
            at = alpha[:, t].reshape(BH, 1, 1)
            bt = beta[:, t].reshape(BH, 1, 1)
            S = S * at
            sk = torch.bmm(S, kt)                      # (BH, hd, 1)
            delta = (vt - sk) * bt                     # (BH, hd, 1)
            S = S + torch.bmm(delta, kt.transpose(1, 2))
            ot = torch.bmm(S, qt).reshape(B, self.h, self.hd)
            outs.append(ot)

        y = self.o_norm(torch.stack(outs, dim=1)).reshape(B, T, D)
        y = self.o_proj(y * F.silu(self.g_proj(u)))
        x = x + y
        u2 = self.norm2(x)
        x = x + self.w3(F.silu(self.w1(u2)) * self.w2(u2))
        return x, S, new_conv


class GatedDeltaNetLM(nn.Module):
    def __init__(self, V: int = 512, d: int = 88, n_layers: int = 3, n_heads: int = 4,
                 d_ff: int = 124, ternary: bool = True):
        super().__init__()
        self.V = V
        self.d = d
        self.n_layers = n_layers
        self.ternary = ternary
        self.emb = nn.Embedding(V, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.layers = nn.ModuleList([GatedDeltaNetBlock(d, n_heads, d_ff, ternary=ternary) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.emb.weight  # tied embeddings

    def forward(self, idx: torch.Tensor, states=None, convs=None):
        x = self.emb(idx)
        new_states, new_convs = [], []
        for i, layer in enumerate(self.layers):
            st = None if states is None else states[i]
            cv = None if convs is None else convs[i]
            x, ns, nc = layer(x, st, cv)
            new_states.append(ns)
            new_convs.append(nc)
        return self.head(self.norm_f(x)), new_states, new_convs

    def footprint_kb(self):
        n_total = sum(p.numel() for p in self.parameters())
        n_tern = sum(
            m.weight.numel() for m in self.modules() if isinstance(m, TernaryLinear) and m.ternary
        )
        n_fp = n_total - n_tern
        if self.ternary:
            # 1.60 bits/weight packed ternary + fp16 for embeddings/norms/conv/scales
            packed_kb = (n_tern * 1.60 / 8.0 + n_fp * 2.0) / 1024.0
        else:
            packed_kb = (n_total * 4.0) / 1024.0
        # Recurrent state RAM (fp32): L * H * hd * hd * 4 + conv caches (L * 3D * 3 * 4)
        hd = self.d // 4
        state_kb = self.n_layers * (4 * hd * hd * 4 + 3 * self.d * 3 * 4) / 1024.0
        return n_total, packed_kb, state_kb


@torch.no_grad()
def evaluate_deltanet_streaming(model: GatedDeltaNetLM, va_ids: list[int], tok: WordBoundaryBPE,
                                start_idx: int = 6):
    """
    Strictly causal streaming evaluation carrying live DeltaNet recurrent state across each story
    (resetting state at '\\n\\n' story boundaries, identical to v10).
    Returns metrics on BOTH Val-2KB (first 2,048 bytes) AND Val-12KB (all remaining val bytes).
    """
    model.eval()
    states, convs = None, None
    total_bits_2k = total_bits_all = 0.0
    bytes_2k = bytes_all = 0
    toks_2k = toks_all = 0
    c1_2k = c3_2k = c1_all = c3_all = 0
    done_2k = False

    # Warm up state on the initial 6-token window (exact same starting target index=6 as v10!)
    for t in range(len(va_ids) - 1):
        cur_id = va_ids[t]
        nxt_id = va_ids[t + 1]
        x = torch.tensor([[cur_id]], dtype=torch.long, device=DEVICE)
        logits, states, convs = model(x, states, convs)
        logits = logits[0, 0]

        if t + 1 >= start_idx:
            nll_bits = F.cross_entropy(logits.unsqueeze(0), torch.tensor([nxt_id], device=DEVICE)).item() / math.log(2)
            b_len = tok.tok_lens[nxt_id]
            top3 = logits.topk(3).indices.tolist()
            hit1 = int(top3[0] == nxt_id)
            hit3 = int(nxt_id in top3)

            total_bits_all += nll_bits
            bytes_all += b_len
            toks_all += 1
            c1_all += hit1
            c3_all += hit3

            if not done_2k:
                total_bits_2k += nll_bits
                bytes_2k += b_len
                toks_2k += 1
                c1_2k += hit1
                c3_2k += hit3
                if bytes_2k >= 2048:
                    done_2k = True

        # Reset recurrent state cleanly on story boundary '\n\n'
        if "\n\n" in tok.tok_strs[nxt_id]:
            states, convs = None, None

    return {
        "bpb_2k": total_bits_2k / bytes_2k,
        "top1_2k": c1_2k / toks_2k * 100.0,
        "top3_2k": c3_2k / toks_2k * 100.0,
        "toks_2k": toks_2k,
        "bytes_2k": bytes_2k,
        "bpb_all": total_bits_all / bytes_all,
        "top1_all": c1_all / toks_all * 100.0,
        "top3_all": c3_all / toks_all * 100.0,
        "toks_all": toks_all,
        "bytes_all": bytes_all,
    }


@torch.no_grad()
def benchmark_deltanet_decode_us(model: GatedDeltaNetLM, n_tokens: int = 200) -> float:
    model.eval()
    states, convs = None, None
    x = torch.tensor([[1]], dtype=torch.long, device=DEVICE)
    # Warmup
    for _ in range(20):
        logits, states, convs = model(x, states, convs)
        x = logits[:, -1].argmax(dim=-1, keepdim=True)
    t0 = time.perf_counter()
    for _ in range(n_tokens):
        logits, states, convs = model(x, states, convs)
        x = logits[:, -1].argmax(dim=-1, keepdim=True)
    return (time.perf_counter() - t0) * 1e6 / n_tokens


@torch.no_grad()
def generate_deltanet(model: GatedDeltaNetLM, seed_text: str, tok: WordBoundaryBPE,
                      length_toks: int = 60, top_k: int = 1, temp: float = 0.8) -> str:
    model.eval()
    ids = tok.encode(seed_text.lower().rstrip(" "))
    states, convs = None, None
    for tid in ids[:-1]:
        _, states, convs = model(torch.tensor([[tid]], device=DEVICE), states, convs)
    cur = ids[-1]
    g = torch.Generator().manual_seed(42)
    for step_i in range(length_toks):
        logits, states, convs = model(torch.tensor([[cur]], device=DEVICE), states, convs)
        sc = logits[0, 0]
        if top_k <= 1:
            nxt = int(sc.argmax().item())
        else:
            vals, idx = sc.topk(top_k)
            probs = F.softmax(vals / temp, dim=-1)
            nxt = int(idx[torch.multinomial(probs, 1, generator=g).item()].item())
        ids.append(nxt)
        cur = nxt
        if "\n\n" in tok.tok_strs[nxt] and step_i >= 35:
            break
    return tok.decode(ids).strip()


def train_and_eval_deltanet(tr_ids: list[int], va_ids: list[int], tok: WordBoundaryBPE,
                            ternary: bool, steps: int = 300, batch_size: int = 32, seq_len: int = 64):
    torch.manual_seed(42)
    label = "Ternary-1.58b Gated-DeltaNet" if ternary else "FP32 Gated-DeltaNet"
    model = GatedDeltaNetLM(V=tok.V, d=88, n_layers=3, n_heads=4, d_ff=124, ternary=ternary).to(DEVICE)
    n_params, packed_kb, state_kb = model.footprint_kb()
    print(f"\n=== {label} | Params: {n_params:,} | Packed: {packed_kb:.1f} KB | State RAM: {state_kb:.1f} KB ===")

    tr_t = torch.tensor(tr_ids, dtype=torch.long)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=0.01)
    t0 = time.time()

    for step in range(1, steps + 1):
        # Linear warmup (20 steps) + cosine decay to 10% lr
        if step <= 20:
            lr = 4e-3 * (step / 20.0)
        else:
            prog = (step - 20) / max(1, steps - 20)
            lr = 4e-4 + 0.5 * (4e-3 - 4e-4) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        starts = torch.randint(0, len(tr_t) - seq_len - 1, (batch_size,))
        x = torch.stack([tr_t[s : s + seq_len] for s in starts]).to(DEVICE)
        y = torch.stack([tr_t[s + 1 : s + seq_len + 1] for s in starts]).to(DEVICE)

        model.train()
        opt.zero_grad()
        logits, _, _ = model(x)
        loss = F.cross_entropy(logits.view(-1, tok.V), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in (75, 150, 225, steps):
            res = evaluate_deltanet_streaming(model, va_ids, tok, start_idx=6)
            print(
                f"  Step {step:3d}/{steps} ({step*batch_size*seq_len:,} toks) | "
                f"Val-2KB BPB: {res['bpb_2k']:.3f} (Top1 {res['top1_2k']:4.1f}%, Top3 {res['top3_2k']:4.1f}%) | "
                f"Val-12KB BPB: {res['bpb_all']:.3f} (Top1 {res['top1_all']:4.1f}%) | {time.time()-t0:5.1f}s"
            )

    us_tok = benchmark_deltanet_decode_us(model, n_tokens=200)
    print(f"  CPU Single-Token Recurrent Decode Latency: {us_tok:,.0f} us/tok ({1e6/us_tok:,.1f} tok/s)")
    for p in ["once upon a time,", "one day,", "once upon a time, there was a little girl named lily.", "once upon a time, there was a little boy named max."]:
        print(f"  [GREEDY] {p!r} -> {generate_deltanet(model, p, tok, length_toks=55, top_k=1)}")
    return res, us_tok, packed_kb, state_kb


def train_and_eval_tsetlin_v10(tr_ids, va_ids, tok, steps_per_ep=68000):
    torch.manual_seed(42)
    print("\n=== v10 2-Layer Popcount-POS Tsetlin-LM (Zero Floats, Zero Backprop) ===")
    pos_id, medoid_names, _ = learn_popcount_pos_clusters(tr_ids, tok, n_clusters=24)
    n_pos = len(medoid_names)
    X_tr, Y_tr, pos_tr, st_tr, st_u8_tr, echo_tr = build_token_stream(tr_ids, tok, pos_id, n_pos, window=6)
    X_val, Y_val, pos_val, st_val, st_u8_val, echo_val = build_token_stream(va_ids, tok, pos_id, n_pos, window=6)

    tm = DeepSyntacticTsetlinLM(
        window=6, V=tok.V, n_pos=n_pos,
        n_local=8192, n_skip=1024, n_pos_clauses=2048, n_rec=1024,
        T=200, w_max=127, neg_k=12.0, hard_prob=0.35,
    )
    offsets = torch.arange(6, dtype=torch.long, device=DEVICE) * tok.V
    X_tr_loc = X_tr.to(DEVICE) + offsets.unsqueeze(0)
    t0 = time.time()
    n_steps = min(steps_per_ep, len(X_tr_loc))

    for ep in range(1, 5):
        perm = torch.randperm(len(X_tr_loc), device=DEVICE)[:n_steps]
        for i in perm.tolist():
            tm.step_sample(X_tr_loc[i], pos_tr[i], st_tr[i], st_u8_tr[i], int(Y_tr[i].item()), echo_tr[i], freeze_clauses=False)
    for fp in range(1, 3):
        perm = torch.randperm(len(X_tr_loc), device=DEVICE)[:n_steps]
        for i in perm.tolist():
            tm.step_sample(X_tr_loc[i], pos_tr[i], st_tr[i], st_u8_tr[i], int(Y_tr[i].item()), echo_tr[i], freeze_clauses=True, hard_override=0.12)

    t1_2k, t3_2k, bpb_2k, tau_2k, nt_2k, nb_2k = tm.evaluate_bpb(X_val, Y_val, pos_val, st_val, st_u8_val, echo_val, tok, target_bytes=2048)
    t1_all, t3_all, bpb_all, tau_all, nt_all, nb_all = tm.evaluate_bpb(X_val, Y_val, pos_val, st_val, st_u8_val, echo_val, tok, target_bytes=20000)

    W_p6 = tm.W.clone(); W_p6[W_p6.abs() < 6] = 0
    W_p4 = tm.W.clone(); W_p4[W_p4.abs() < 4] = 0
    _, _, p6_2k, _, _, _ = tm.evaluate_bpb(X_val, Y_val, pos_val, st_val, st_u8_val, echo_val, tok, target_bytes=2048, W_override=W_p6)
    _, _, p6_all, _, _, _ = tm.evaluate_bpb(X_val, Y_val, pos_val, st_val, st_u8_val, echo_val, tok, target_bytes=20000, W_override=W_p6)
    _, _, p4_2k, _, _, _ = tm.evaluate_bpb(X_val, Y_val, pos_val, st_val, st_u8_val, echo_val, tok, target_bytes=2048, W_override=W_p4)
    _, _, p4_all, _, _, _ = tm.evaluate_bpb(X_val, Y_val, pos_val, st_val, st_u8_val, echo_val, tok, target_bytes=20000, W_override=W_p4)

    r_kb, w4_kb, _, _ = tm.footprint_report(min_abs_w=4)
    _, w6_kb, _, _ = tm.footprint_report(min_abs_w=6)

    print(
        f"  Trained ({time.time()-t0:.1f}s) | Val-2KB ({nt_2k}t/{nb_2k}B): BPB={bpb_2k:.3f} (Top1 {t1_2k:.1f}%, Top3 {t3_2k:.1f}%, tau={tau_2k:g}) | "
        f"Val-12KB ({nt_all}t/{nb_all}B): BPB={bpb_all:.3f} (Top1 {t1_all:.1f}%, Top3 {t3_all:.1f}%, tau={tau_all:g})"
    )
    print(f"  Pruned |W|>=4 ({r_kb+w4_kb:.1f} KB): Val-2KB={p4_2k:.3f}, Val-12KB={p4_all:.3f}")
    print(f"  Pruned |W|>=6 ({r_kb+w6_kb:.1f} KB): Val-2KB={p6_2k:.3f}, Val-12KB={p6_all:.3f}")

    # Pure-integer single-token CPU decode latency microbenchmark (200 tokens warmed up, incl. state + echo)
    ids = tok.encode("once upon a time, there was a little girl named lily.")
    st = TokenDiscourseState()
    for tid in ids:
        st.step_token_str(tok.tok_strs[tid])
    ks = (2, 3, 4)

    def decode_one(cur_ids):
        ctx = cur_ids[-6:]
        if len(ctx) < 6:
            ctx = [0] * (6 - len(ctx)) + ctx
        lits = [pos_i * tok.V + ctx[pos_i] for pos_i in range(6)]
        lits.append(tm.L_loc + pos_id[ctx[-3]])
        lits.append(tm.L_loc + tm.n_pos + pos_id[ctx[-2]])
        lits.append(tm.L_loc + 2 * tm.n_pos + pos_id[ctx[-1]])
        abits = st.active_bits()
        for b in abits:
            lits.append(tm.L_loc + tm.L_pos + b)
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
        sc = tm.predict_one_int(torch.tensor(lits, dtype=torch.long), abits, echo_pairs)
        return int(sc.argmax().item())

    for _ in range(20):
        nxt = decode_one(ids)
        ids.append(nxt)
        st.step_token_str(tok.tok_strs[nxt])
    t_lat = time.perf_counter()
    for _ in range(200):
        nxt = decode_one(ids)
        ids.append(nxt)
        st.step_token_str(tok.tok_strs[nxt])
    us_tok = (time.perf_counter() - t_lat) * 1e6 / 200
    print(f"  CPU Single-Token Pure-Int32 Decode Latency (incl. state+echo): {us_tok:,.0f} us/tok ({1e6/us_tok:,.1f} tok/s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, default=None)
    parser.add_argument("--models", type=str, default="deltanet_ternary,deltanet_fp32,tsetlin_v10")
    parser.add_argument("--dn-steps", type=int, default=300, help="DeltaNet AdamW steps (300 * 32 * 64 = 614,400 toks)")
    args = parser.parse_args()

    raw = load_tinystories_text(args.file, max_chars=620_000).lower()
    text = "".join(ch if (32 <= ord(ch) < 127 or ch == "\n") else " " for ch in raw)
    va_text = text[108_000:120_000]
    tr_text = text[:107_000] + "\n\n" + text[121_000:]
    base_chars = sorted(list(set(text)))

    tok = WordBoundaryBPE.train(tr_text, base_chars, vocab_size=512)
    tr_ids = tok.encode(tr_text)
    va_ids = tok.encode(va_text)
    assert tok.decode(va_ids) == va_text
    print(
        f"Exact Matched Split -> BPE-{tok.V} ({len(va_text)/len(va_ids):.2f} B/tok) | "
        f"Train: {len(tr_text):,}B ({len(tr_ids):,} toks) | Val: {len(va_text):,}B ({len(va_ids):,} toks)"
    )

    wanted = [m.strip() for m in args.models.split(",") if m.strip()]
    if "deltanet_ternary" in wanted:
        train_and_eval_deltanet(tr_ids, va_ids, tok, ternary=True, steps=args.dn_steps)
    if "deltanet_fp32" in wanted:
        train_and_eval_deltanet(tr_ids, va_ids, tok, ternary=False, steps=args.dn_steps)
    if "tsetlin_v10" in wanted:
        train_and_eval_tsetlin_v10(tr_ids, va_ids, tok, steps_per_ep=68000)
