"""
Matched Statistical (Modified Kneser-Ney 4-gram) & Neural (FP32 Causal Transformer)
Data-Scaling Controls for v14 (Wall 1: WikiText-2 Diversity Crossover).

Evaluates strictly on the exact same lossless BPE-1024 WikiText-2 splits from wt2_bpe1024.py:
  - Train scales: 1.0 MB (373k toks), 4.0 MB (1.50M toks), 10.9 MB Full (4.09M toks)
  - Held-out eval: Val-100KB (exact first 100,000 bytes = 38,109 BPE-1024 tokens)
  - Metric: True Lossless Bits-Per-Byte (BPB), Token Top-1, Token Top-3, Footprint, CPU Decode Latency
"""

import argparse
import collections
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from wt2_bpe1024 import get_wikitext2_bpe1024


# ======================================================================================
# 1. EXACT MODIFIED KNESER-NEY 4-GRAM (UNPRUNED + SIZE-MATCHED 2.0 MB / 4.0 MB PRUNED)
# ======================================================================================

class FastMKN4:
    """
    Exact Interpolated Modified Kneser-Ney (Chen & Goodman 1998) for orders 1..4
    using integer-packed context keys for low RAM and fast execution over 4.1M tokens.
    """
    def __init__(self, V: int, order: int = 4):
        self.V = V
        self.order = order
        self.ctx_tables: list[dict] = [{} for _ in range(order + 1)]
        self.D = [None] * (order + 1)
        self.p_uni = None

    @staticmethod
    def _pack_ctx(ids: np.ndarray, pos: int, ctx_len: int) -> int:
        # Pack up to 3 token IDs (10 bits each -> 30 bits fits in int!)
        if ctx_len == 1:
            return int(ids[pos - 1])
        if ctx_len == 2:
            return (int(ids[pos - 2]) << 10) | int(ids[pos - 1])
        return (int(ids[pos - 3]) << 20) | (int(ids[pos - 2]) << 10) | int(ids[pos - 1])

    def fit_and_eval_budgets(self, train_ids: np.ndarray, val_ids: np.ndarray, val_bytes: int,
                             budgets_kb=(2048.0, 4096.0)):
        V = self.V
        ids = train_ids.tolist()
        N = len(ids)

        # Count n-grams for orders 1..4 (using packed int keys: (ctx << 10) | tok)
        raw_counts = [None, collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()]
        c1, c2, c3, c4 = raw_counts[1], raw_counts[2], raw_counts[3], raw_counts[4]
        for i in range(N):
            t0 = ids[i]
            c1[t0] += 1
            if i >= 1:
                k2 = (ids[i - 1] << 10) | t0
                c2[k2] += 1
                if i >= 2:
                    k3 = (ids[i - 2] << 20) | k2
                    c3[k3] += 1
                    if i >= 3:
                        k4 = (ids[i - 3] << 30) | k3
                        c4[k4] += 1

        def build_and_score(min_cnts: tuple[int, int, int, int], label: str):
            # Continuation counts for lower orders, raw counts for order 4
            # Wait: standard MKN uses continuation counts for orders 1..3 when order=4,
            # and count-pruning filters entries with count < min_cnt[n] BEFORE re-normalizing backoff!
            kept = [None, None, None, None, None]
            kept[1] = {k: v for k, v in c1.items() if v >= min_cnts[0]}
            kept[2] = {k: v for k, v in c2.items() if v >= min_cnts[1]}
            kept[3] = {k: v for k, v in c3.items() if v >= min_cnts[2]}
            kept[4] = {k: v for k, v in c4.items() if v >= min_cnts[3]}

            # Lower-order continuation counts from surviving (n+1)-grams
            cont = [None, collections.Counter(), collections.Counter(), collections.Counter()]
            for k in kept[2]:
                cont[1][k & 1023] += 1
            for k in kept[3]:
                cont[2][k & ((1 << 20) - 1)] += 1
            for k in kept[4]:
                cont[3][k & ((1 << 30) - 1)] += 1

            # Ensure unigram covers all V tokens smoothly
            tot_c1 = sum(cont[1].values())
            p_uni = np.full(V, 1e-6, dtype=np.float64)
            if tot_c1 > 0:
                for t, cnt in cont[1].items():
                    p_uni[t] = (cnt + 0.01) / (tot_c1 + 0.01 * V)
            p_uni /= p_uni.sum()

            # Compute Modified Kneser-Ney D1, D2, D3+ for orders 2..4
            tables = [None, None, {}, {}, {}]
            n_entries = V
            n_contexts = 1
            for n in (2, 3, 4):
                src = kept[4] if n == 4 else cont[n]
                # If a pruned lower order has fewer continuations than kept[n], union with kept[n] counts >=1
                if n < 4 and not src:
                    src = kept[n]
                n1 = n2 = n3 = n4 = 0
                ctx_map = collections.defaultdict(dict)
                for key, cnt in src.items():
                    if cnt == 1: n1 += 1
                    elif cnt == 2: n2 += 1
                    elif cnt == 3: n3 += 1
                    elif cnt == 4: n4 += 1
                    ctx = key >> 10
                    tok = key & 1023
                    ctx_map[ctx][tok] = cnt
                Y = n1 / max(1.0, n1 + 2.0 * n2)
                D1 = max(0.0, min(0.99, 1.0 - 2.0 * Y * (n2 / max(1.0, n1))))
                D2 = max(0.0, min(1.99, 2.0 - 3.0 * Y * (n3 / max(1.0, n2))))
                D3 = max(0.0, min(2.99, 3.0 - 4.0 * Y * (n4 / max(1.0, n3))))

                tab = {}
                for ctx, d_tok in ctx_map.items():
                    tot = 0
                    c_1 = c_2 = c_3p = 0
                    for cnt in d_tok.values():
                        tot += cnt
                        if cnt == 1: c_1 += 1
                        elif cnt == 2: c_2 += 1
                        else: c_3p += 1
                    inv_tot = 1.0 / tot
                    lam = (D1 * c_1 + D2 * c_2 + D3 * c_3p) * inv_tot
                    probs = {}
                    for tok, cnt in d_tok.items():
                        disc = D1 if cnt == 1 else (D2 if cnt == 2 else D3)
                        probs[tok] = max(0.0, cnt - disc) * inv_tot
                    tab[ctx] = (probs, lam)
                    n_contexts += 1
                    n_entries += len(probs)
                tables[n] = tab

            # Standard compact float32 n-gram storage accounting:
            # 4 bytes per context (key+backoff float) + 6 bytes per entry (uint16 tok + float32 prob)
            # Wait: matches benchmark_kneser_ney_control.py exact accounting (6 B/entry + 8 B/ctx)
            kb = (n_entries * 6 + n_contexts * 8) / 1024.0

            # Evaluate Val-100KB
            v_ids = val_ids.tolist()
            n_val = len(v_ids)
            total_nll_bits = 0.0
            top1 = 0
            top3 = 0
            t2, t3, t4 = tables[2], tables[3], tables[4]
            t_eval0 = time.perf_counter()

            # Precompute top-3 unigrams for fast fallback argmax check
            uni_top3 = np.argsort(-p_uni)[:3].tolist()
            for i in range(1, n_val):
                tgt = v_ids[i]
                # Query target probability (exact recursive MKN interpolation)
                p = float(p_uni[tgt])
                c2_k = v_ids[i - 1]
                e2 = t2.get(c2_k)
                if e2 is not None:
                    p = e2[0].get(tgt, 0.0) + e2[1] * p
                e3 = None
                if i >= 2:
                    c3_k = (v_ids[i - 2] << 10) | c2_k
                    e3 = t3.get(c3_k)
                    if e3 is not None:
                        p = e3[0].get(tgt, 0.0) + e3[1] * p
                e4 = None
                if i >= 3:
                    c4_k = (v_ids[i - 3] << 20) | ((v_ids[i - 2] << 10) | c2_k)
                    e4 = t4.get(c4_k)
                    if e4 is not None:
                        p = e4[0].get(tgt, 0.0) + e4[1] * p

                total_nll_bits += -math.log2(max(p, 1e-12))

                # Exact Top-1 / Top-3 over candidate union (all tokens in active backoff levels + uni_top3)
                cand = set(uni_top3)
                if e2 is not None: cand.update(e2[0].keys())
                if e3 is not None: cand.update(e3[0].keys())
                if e4 is not None: cand.update(e4[0].keys())
                best1_p = best2_p = best3_p = -1.0
                b1 = b2 = b3 = -1
                for tok in cand:
                    pt = float(p_uni[tok])
                    if e2 is not None: pt = e2[0].get(tok, 0.0) + e2[1] * pt
                    if e3 is not None: pt = e3[0].get(tok, 0.0) + e3[1] * pt
                    if e4 is not None: pt = e4[0].get(tok, 0.0) + e4[1] * pt
                    if pt > best1_p:
                        best3_p, b3 = best2_p, b2
                        best2_p, b2 = best1_p, b1
                        best1_p, b1 = pt, tok
                    elif pt > best2_p:
                        best3_p, b3 = best2_p, b2
                        best2_p, b2 = pt, tok
                    elif pt > best3_p:
                        best3_p, b3 = pt, tok
                if b1 == tgt:
                    top1 += 1
                    top3 += 1
                elif b2 == tgt or b3 == tgt:
                    top3 += 1

            dt_eval = time.perf_counter() - t_eval0
            us_tok = dt_eval * 1e6 / max(1, n_val - 1)
            bpb = total_nll_bits / float(val_bytes)
            t1_pct = 100.0 * top1 / max(1, n_val - 1)
            t3_pct = 100.0 * top3 / max(1, n_val - 1)
            print(
                f"  MKN-4 [{label:14s}] | Footprint: {kb:8.1f} KB ({n_entries:9,} ents) | "
                f"Val-100KB BPB: {bpb:6.3f} | Top-1: {t1_pct:5.1f}% | Top-3: {t3_pct:5.1f}% | {us_tok:6.1f} us/tok"
            )
            return kb, bpb, t1_pct, t3_pct

        # Unpruned MKN-4
        unpruned_kb, _, _, _ = build_and_score((1, 1, 1, 1), "Unpruned")

        # Exact count-pruned MKN-4 filling tightly up to each byte cap (2.0 MB, 4.0 MB):
        # Keep all unigrams + top-K highest-count (2,3,4)-grams by raw count until byte budget is reached.
        def build_top_budget(budget_kb: float, label: str):
            # Rank all 2/3/4-grams by (count, -order) so frequent lower-order backoffs are prioritized
            # Use numpy-friendly bucketing by count for speed over ~3.7M entries
            all_items = []
            for n, d_cnt in ((2, c2), (3, c3), (4, c4)):
                for k, cnt in d_cnt.items():
                    if cnt >= 2:
                        all_items.append((cnt, -n, n, k))
            all_items.sort(reverse=True)

            # Binary search prefix length M so exact footprint <= budget_kb
            def measure_prefix(M: int):
                kept_l = [None, c1, {}, {}, {}]
                for idx in range(M):
                    cnt, _, n, k = all_items[idx]
                    kept_l[n][k] = cnt
                # Build continuation counts exactly as in build_and_score
                cont = [None, collections.Counter(), collections.Counter(), collections.Counter()]
                for k in kept_l[2]: cont[1][k & 1023] += 1
                for k in kept_l[3]: cont[2][k & ((1 << 20) - 1)] += 1
                for k in kept_l[4]: cont[3][k & ((1 << 30) - 1)] += 1
                # Ensure surviving lower-order n-grams aren't lost when higher orders are pruned
                for n in (2, 3):
                    for k, cnt in kept_l[n].items():
                        if k not in cont[n]:
                            cont[n][k] = cnt
                n_ents = V
                n_ctxs = 1
                for n in (2, 3, 4):
                    src = kept_l[4] if n == 4 else cont[n]
                    n_ents += len(src)
                    n_ctxs += len({k >> 10 for k in src})
                return (n_ents * 6 + n_ctxs * 8) / 1024.0, kept_l, cont

            lo, hi = 0, len(all_items)
            best_M = 0
            while lo <= hi:
                mid = (lo + hi) // 2
                kb_m, _, _ = measure_prefix(mid)
                if kb_m <= budget_kb:
                    best_M = mid
                    lo = mid + 1
                else:
                    hi = mid - 1

            kb_got, kept_l, cont = measure_prefix(best_M)
            # Now build exact MKN-4 tables from kept_l + cont and score on Val-100KB
            tot_c1 = sum(cont[1].values())
            p_uni = np.full(V, 1e-6, dtype=np.float64)
            if tot_c1 > 0:
                for t, cnt in cont[1].items():
                    p_uni[t] = (cnt + 0.01) / (tot_c1 + 0.01 * V)
            p_uni /= p_uni.sum()

            tables = [None, None, {}, {}, {}]
            n_entries = V
            n_contexts = 1
            for n in (2, 3, 4):
                src = kept_l[4] if n == 4 else cont[n]
                n1 = n2 = n3 = n4 = 0
                ctx_map = collections.defaultdict(dict)
                for key, cnt in src.items():
                    if cnt == 1: n1 += 1
                    elif cnt == 2: n2 += 1
                    elif cnt == 3: n3 += 1
                    elif cnt == 4: n4 += 1
                    ctx_map[key >> 10][key & 1023] = cnt
                Y = n1 / max(1.0, n1 + 2.0 * n2)
                D1 = max(0.0, min(0.99, 1.0 - 2.0 * Y * (n2 / max(1.0, n1))))
                D2 = max(0.0, min(1.99, 2.0 - 3.0 * Y * (n3 / max(1.0, n2))))
                D3 = max(0.0, min(2.99, 3.0 - 4.0 * Y * (n4 / max(1.0, n3))))
                tab = {}
                for ctx, d_tok in ctx_map.items():
                    tot = sum(d_tok.values())
                    c_1 = sum(1 for c in d_tok.values() if c == 1)
                    c_2 = sum(1 for c in d_tok.values() if c == 2)
                    c_3p = len(d_tok) - c_1 - c_2
                    inv_tot = 1.0 / tot
                    lam = (D1 * c_1 + D2 * c_2 + D3 * c_3p) * inv_tot
                    probs = {tok: max(0.0, cnt - (D1 if cnt == 1 else (D2 if cnt == 2 else D3))) * inv_tot
                             for tok, cnt in d_tok.items()}
                    tab[ctx] = (probs, lam)
                    n_contexts += 1
                    n_entries += len(probs)
                tables[n] = tab

            kb = (n_entries * 6 + n_contexts * 8) / 1024.0
            v_ids = val_ids.tolist()
            n_val = len(v_ids)
            total_nll_bits = 0.0
            top1 = top3 = 0
            t2, t3, t4 = tables[2], tables[3], tables[4]
            uni_top3 = np.argsort(-p_uni)[:3].tolist()
            t_eval0 = time.perf_counter()
            for i in range(1, n_val):
                tgt = v_ids[i]
                p = float(p_uni[tgt])
                c2_k = v_ids[i - 1]
                e2 = t2.get(c2_k)
                if e2 is not None: p = e2[0].get(tgt, 0.0) + e2[1] * p
                e3 = None
                if i >= 2:
                    e3 = t3.get((v_ids[i - 2] << 10) | c2_k)
                    if e3 is not None: p = e3[0].get(tgt, 0.0) + e3[1] * p
                e4 = None
                if i >= 3:
                    e4 = t4.get((v_ids[i - 3] << 20) | ((v_ids[i - 2] << 10) | c2_k))
                    if e4 is not None: p = e4[0].get(tgt, 0.0) + e4[1] * p
                total_nll_bits += -math.log2(max(p, 1e-12))

                cand = set(uni_top3)
                if e2 is not None: cand.update(e2[0].keys())
                if e3 is not None: cand.update(e3[0].keys())
                if e4 is not None: cand.update(e4[0].keys())
                b1 = b2 = b3 = -1
                p1 = p2 = p3 = -1.0
                for tok in cand:
                    pt = float(p_uni[tok])
                    if e2 is not None: pt = e2[0].get(tok, 0.0) + e2[1] * pt
                    if e3 is not None: pt = e3[0].get(tok, 0.0) + e3[1] * pt
                    if e4 is not None: pt = e4[0].get(tok, 0.0) + e4[1] * pt
                    if pt > p1: p3, b3, p2, b2, p1, b1 = p2, b2, p1, b1, pt, tok
                    elif pt > p2: p3, b3, p2, b2 = p2, b2, pt, tok
                    elif pt > p3: p3, b3 = pt, tok
                if b1 == tgt: top1 += 1; top3 += 1
                elif b2 == tgt or b3 == tgt: top3 += 1
            us_tok = (time.perf_counter() - t_eval0) * 1e6 / max(1, n_val - 1)
            bpb = total_nll_bits / float(val_bytes)
            t1_pct = 100.0 * top1 / max(1, n_val - 1)
            t3_pct = 100.0 * top3 / max(1, n_val - 1)
            print(
                f"  MKN-4 [{label:14s}] | Footprint: {kb:8.1f} KB ({n_entries:9,} ents) | "
                f"Val-100KB BPB: {bpb:6.3f} | Top-1: {t1_pct:5.1f}% | Top-3: {t3_pct:5.1f}% | {us_tok:6.1f} us/tok"
            )

        for b_kb in budgets_kb:
            if unpruned_kb <= b_kb:
                print(f"  MKN-4 [<={b_kb/1024:.1f} MB] already fits unpruned ({unpruned_kb:.1f} KB <= {b_kb:.1f} KB)")
            else:
                build_top_budget(b_kb, f"Pruned<={b_kb/1024:.0f}MB")


# ======================================================================================
# 2. MATCHED FP32 CAUSAL TRANSFORMER (CleanGPT SDPA, 2.0 MB / 4.0 MB FP32, WARMUP+COSINE)
# ======================================================================================

class CausalTransformerLM(nn.Module):
    """nanoGPT-style Pre-LN Causal Transformer using PyTorch SDPA + GPT-2 residual init."""
    def __init__(self, V: int = 1024, d: int = 144, n_layers: int = 4, n_heads: int = 4,
                 d_ff: int = 448, max_len: int = 128, dropout: float = 0.05):
        super().__init__()
        self.max_len = max_len
        self.n_heads = n_heads
        self.d = d
        self.drop_p = dropout
        self.tok = nn.Embedding(V, d)
        self.pos = nn.Embedding(max_len, d)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([nn.ModuleDict({
            "ln1": nn.LayerNorm(d),
            "qkv": nn.Linear(d, 3 * d, bias=False),
            "proj": nn.Linear(d, d, bias=False),
            "ln2": nn.LayerNorm(d),
            "fc1": nn.Linear(d, d_ff, bias=False),
            "fc2": nn.Linear(d_ff, d, bias=False),
        }) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.tok.weight
        self._init_weights(n_layers)

    def _init_weights(self, n_layers: int):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        scale = 0.02 / math.sqrt(2.0 * n_layers)
        for blk in self.blocks:
            nn.init.normal_(blk["proj"].weight, mean=0.0, std=scale)
            nn.init.normal_(blk["fc2"].weight, mean=0.0, std=scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        h = self.drop(self.tok(x) + self.pos(torch.arange(T, device=x.device)))
        hd = self.d // self.n_heads
        dp = self.drop_p if self.training else 0.0
        for blk in self.blocks:
            q, k, v = blk["qkv"](blk["ln1"](h)).chunk(3, dim=-1)
            q = q.view(B, T, self.n_heads, hd).transpose(1, 2)
            k = k.view(B, T, self.n_heads, hd).transpose(1, 2)
            v = v.view(B, T, self.n_heads, hd).transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dp)
            h = h + self.drop(blk["proj"](y.transpose(1, 2).contiguous().view(B, T, self.d)))
            h = h + self.drop(blk["fc2"](F.gelu(blk["fc1"](blk["ln2"](h)))))
        return self.head(self.ln_f(h))


@torch.no_grad()
def eval_transformer_val100k(model: CausalTransformerLM, val_ids: np.ndarray, val_bytes: int,
                             V: int, stride: int = 64) -> tuple[float, float, float, float]:
    """
    Sliding-window causal evaluation over exact Val-100KB (64..128 context per token)
    plus single-token CPU decode latency measurement at context length 128.
    """
    model.eval()
    T = model.max_len
    ids = torch.tensor(val_ids, dtype=torch.long)
    N = len(ids)

    total_nll_nats = 0.0
    top1 = 0
    top3 = 0
    counted = 0

    pos = 0
    while pos < N - 1:
        end = min(pos + T + 1, N)
        chunk = ids[pos:end]
        x = chunk[:-1].unsqueeze(0)
        y = chunk[1:]
        logits = model(x)[0]
        start_s = 0 if pos == 0 else (T - stride)
        if start_s >= len(y):
            break
        lg = logits[start_s:]
        yt = y[start_s:]
        total_nll_nats += float(F.cross_entropy(lg, yt, reduction="sum").item())
        top1 += int((lg.argmax(dim=-1) == yt).sum().item())
        top3 += int((lg.topk(3, dim=-1).indices == yt.unsqueeze(-1)).any(dim=-1).sum().item())
        counted += len(yt)
        if end == N:
            break
        pos += stride

    bpb = (total_nll_nats / math.log(2.0)) / float(val_bytes)
    t1 = 100.0 * top1 / max(1, counted)
    t3 = 100.0 * top3 / max(1, counted)

    # Measure bare single-token CPU decode latency (context length 128, 100 steps)
    ctx = ids[:T].unsqueeze(0)
    t0 = time.perf_counter()
    for _ in range(100):
        _ = model(ctx)[0, -1].argmax()
    us_tok = (time.perf_counter() - t0) * 1e6 / 100.0
    return bpb, t1, t3, us_tok


def run_transformer_scale(scale_name: str, train_ids: np.ndarray, val_ids: np.ndarray, val_bytes: int,
                          V: int, vocab: list[str], steps: int, batch_size: int = 12,
                          d: int = 144, n_layers: int = 4, d_ff: int = 448, dropout: float = 0.05,
                          peak_lr: float = 3.5e-3, load_ckpt: str | None = None, save_ckpt: str | None = None,
                          step_offset: int = 0, total_steps: int | None = None):
    torch.set_num_threads(2)
    torch.manual_seed(42 + step_offset)
    T = 128
    model = CausalTransformerLM(V=V, d=d, n_layers=n_layers, n_heads=4, d_ff=d_ff, max_len=T, dropout=dropout)
    n_params = sum(p.numel() for p in model.parameters())
    fp32_mb = n_params * 4.0 / (1024.0 * 1024.0)
    int8_mb = n_params * 1.0 / (1024.0 * 1024.0)

    # Separate weight decay: apply decay only to >=2D Linear weights (NOT LayerNorm / embeddings)
    decay_p = [p for n, p in model.named_parameters() if p.dim() >= 2 and "tok" not in n and "pos" not in n]
    nodecay_p = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and "tok" not in n and "pos" not in n)]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.05}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=peak_lr, betas=(0.9, 0.95),
    )
    if load_ckpt:
        ck = torch.load(load_ckpt, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])

    tr_t = torch.tensor(train_ids, dtype=torch.long)
    N_tr = len(tr_t)
    g = torch.Generator().manual_seed(42 + step_offset)
    tot_st = total_steps or (step_offset + steps)
    warmup = min(100, tot_st // 10)
    min_lr = peak_lr * 0.05

    print(
        f"\n--- FP32 Causal Transformer (CleanGPT) [{scale_name}] | {n_params:,} params "
        f"({fp32_mb:.2f} MB FP32 / {int8_mb:.2f} MB int8) | Train: {N_tr:,} toks | "
        f"Steps: {step_offset+1}..{step_offset+steps}/{tot_st} (batch={batch_size}x{T}={batch_size*T:,}/st) ---"
    )
    t0 = time.time()
    model.train()
    eval_points = sorted(set([steps // 3, (2 * steps) // 3, steps]))
    for i_st in range(1, steps + 1):
        g_st = step_offset + i_st
        if g_st <= warmup:
            lr = peak_lr * (g_st / float(max(1, warmup)))
        else:
            prog = (g_st - warmup) / float(max(1, tot_st - warmup))
            lr = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        starts = torch.randint(0, N_tr - T - 1, (batch_size,), generator=g)
        X = torch.stack([tr_t[s : s + T] for s in starts], dim=0)
        Y = torch.stack([tr_t[s + 1 : s + T + 1] for s in starts], dim=0)
        logits = model(X)
        loss = F.cross_entropy(logits.reshape(-1, V), Y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if i_st in eval_points:
            bpb, t1, t3, us_tok = eval_transformer_val100k(model, val_ids, val_bytes, V)
            print(
                f"  Step {g_st:4d}/{tot_st} ({g_st*batch_size*T/1e6:4.2f}M toks, lr={lr:.4f}) | TrLoss: {loss.item():.3f} | "
                f"Val-100KB BPB: {bpb:6.3f} | Top-1: {t1:5.1f}% | Top-3: {t3:5.1f}% | "
                f"Decode: {us_tok:6.1f} us/tok | {time.time()-t0:5.1f}s"
            )
            model.train()

    if save_ckpt:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict()}, save_ckpt)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["mkn", "tf_1m", "tf_4m", "tf_full_4mb", "tf_full_2mb"], required=True)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--step_offset", type=int, default=0)
    parser.add_argument("--total_steps", type=int, default=None)
    parser.add_argument("--load_ckpt", type=str, default=None)
    parser.add_argument("--save_ckpt", type=str, default=None)
    args = parser.parse_args()

    b = get_wikitext2_bpe1024()
    V = b["V"]
    val_ids = b["val_100k_ids"]
    val_bytes = b["val_100k_bytes"]

    if args.mode == "mkn":
        print("=" * 96)
        print("WIKITEXT-2 BPE-1024 DATA-SCALING CONTROL: MODIFIED KNESER-NEY 4-GRAM (VAL-100KB)")
        print("=" * 96)
        for label, key in [("1.0 MB", "train_1m_ids"), ("4.0 MB", "train_4m_ids"), ("10.9 MB Full", "train_full_ids")]:
            print(f"\nScale: {label} ({len(b[key]):,} train tokens)")
            t0 = time.time()
            mkn = FastMKN4(V=V, order=4)
            mkn.fit_and_eval_budgets(b[key], val_ids, val_bytes, budgets_kb=(2048.0, 4096.0))
            print(f"  (Finished {label} MKN-4 sweep in {time.time() - t0:.1f}s)")
    elif args.mode == "tf_1m":
        run_transformer_scale(
            "1.0 MB / 4MB-FP32", b["train_1m_ids"], val_ids, val_bytes, V, b["vocab"],
            steps=args.steps or 2400, batch_size=12, d=144, n_layers=4, d_ff=448, dropout=0.10,
            load_ckpt=args.load_ckpt, save_ckpt=args.save_ckpt,
            step_offset=args.step_offset, total_steps=args.total_steps,
        )
    elif args.mode == "tf_4m":
        run_transformer_scale(
            "4.0 MB / 4MB-FP32", b["train_4m_ids"], val_ids, val_bytes, V, b["vocab"],
            steps=args.steps or 2800, batch_size=12, d=144, n_layers=4, d_ff=448, dropout=0.05,
            load_ckpt=args.load_ckpt, save_ckpt=args.save_ckpt,
            step_offset=args.step_offset, total_steps=args.total_steps,
        )
    elif args.mode == "tf_full_4mb":
        run_transformer_scale(
            "10.9 MB Full / 4MB-FP32", b["train_full_ids"], val_ids, val_bytes, V, b["vocab"],
            steps=args.steps or 3000, batch_size=12, d=144, n_layers=4, d_ff=448, dropout=0.02,
            load_ckpt=args.load_ckpt, save_ckpt=args.save_ckpt,
            step_offset=args.step_offset, total_steps=args.total_steps,
        )
    elif args.mode == "tf_full_2mb":
        run_transformer_scale(
            "10.9 MB Full / 2MB-FP32", b["train_full_ids"], val_ids, val_bytes, V, b["vocab"],
            steps=args.steps or 3000, batch_size=12, d=112, n_layers=3, d_ff=336, dropout=0.02,
            load_ckpt=args.load_ckpt, save_ckpt=args.save_ckpt,
            step_offset=args.step_offset, total_steps=args.total_steps,
        )
