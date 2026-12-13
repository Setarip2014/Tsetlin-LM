"""
Matched Controls for v15 (Whole-Word BPE-8192 & 50 MB WikiText-103 Scaling):
  1. `mkn_wt2_8k`: Exact Modified Kneser-Ney 4-gram on WikiText-2 BPE-8192 (Unpruned, <=4.0 MB, <=8.0 MB)
     so v15's BPE-8192 gains can be separated cleanly from pure tokenizer compression!
  2. `mkn_wt103_8k`: Exact Modified Kneser-Ney 4-gram on 50 MB WikiText-103 BPE-8192 (Unpruned, <=4/8/16 MB).
  3. `tf_wt103_4mb`: Matched 3.88 MB FP32 CleanGPT Causal Transformer on 50 MB WikiText-103
     (BPE-1024, same architecture as v14 WT2 so 1 MB -> 4 MB -> 10.9 MB -> 50 MB is seamless!).
"""

import argparse
import collections
import math
import os
import time
import numpy as np
import torch

from wt_bpe8192 import FastHeapBPE, get_wikitext2_bpe8192, get_wikitext103_50m_bpe8192, WT103_50M_TXT
from wt2_bpe1024 import get_wikitext2_bpe1024
from benchmark_wt2_controls import run_transformer_scale

CACHE_WT103_1K = "/tmp/wt103_50m_bpe1024_cache.pt"


class FastMKN4_13Bit:
    """Exact Interpolated Modified Kneser-Ney (orders 1..4) with 13-bit token packing for V <= 8192."""

    def __init__(self, V: int = 8192):
        self.V = V
        self.MASK = (1 << 13) - 1  # 8191

    def fit_and_eval_budgets(self, train_ids: np.ndarray, val_ids: np.ndarray, val_bytes: int,
                             budgets_kb=(4096.0, 8192.0)):
        V = self.V
        M1 = self.MASK
        M2 = (1 << 26) - 1
        M3 = (1 << 39) - 1
        ids = train_ids.tolist()
        N = len(ids)

        c1 = collections.Counter()
        c2 = collections.Counter()
        c3 = collections.Counter()
        c4 = collections.Counter()
        for i in range(N):
            t0 = ids[i]
            c1[t0] += 1
            if i >= 1:
                k2 = (ids[i - 1] << 13) | t0
                c2[k2] += 1
                if i >= 2:
                    k3 = (ids[i - 2] << 26) | k2
                    c3[k3] += 1
                    if i >= 3:
                        k4 = (ids[i - 3] << 39) | k3
                        c4[k4] += 1

        def score_tables(kept, label: str):
            cont = [None, collections.Counter(), collections.Counter(), collections.Counter()]
            for k in kept[2]: cont[1][k & M1] += 1
            for k in kept[3]: cont[2][k & M2] += 1
            for k in kept[4]: cont[3][k & M3] += 1
            for n in (2, 3):
                for k, cnt in kept[n].items():
                    if k not in cont[n]:
                        cont[n][k] = cnt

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
                src = kept[4] if n == 4 else cont[n]
                if n < 4 and not src:
                    src = kept[n]
                n1 = n2 = n3 = n4 = 0
                ctx_map = collections.defaultdict(dict)
                for key, cnt in src.items():
                    if cnt == 1: n1 += 1
                    elif cnt == 2: n2 += 1
                    elif cnt == 3: n3 += 1
                    elif cnt == 4: n4 += 1
                    ctx_map[key >> 13][key & M1] = cnt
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

            # Exact MKN compact float32 storage: 6 B/entry (uint16 tok + float32 prob) + 8 B/ctx
            kb = (n_entries * 6 + n_contexts * 8) / 1024.0

            v_ids = val_ids.tolist()
            n_val = len(v_ids)
            total_nll_bits = 0.0
            top1 = top3 = 0
            t2, t3, t4 = tables[2], tables[3], tables[4]
            uni_top3 = np.argsort(-p_uni)[:3].tolist()
            t0 = time.perf_counter()

            for i in range(1, n_val):
                tgt = v_ids[i]
                p = float(p_uni[tgt])
                c2_k = v_ids[i - 1]
                e2 = t2.get(c2_k)
                if e2 is not None:
                    p = e2[0].get(tgt, 0.0) + e2[1] * p
                e3 = None
                if i >= 2:
                    c3_k = (v_ids[i - 2] << 13) | c2_k
                    e3 = t3.get(c3_k)
                    if e3 is not None:
                        p = e3[0].get(tgt, 0.0) + e3[1] * p
                e4 = None
                if i >= 3:
                    c4_k = (v_ids[i - 3] << 26) | ((v_ids[i - 2] << 13) | c2_k)
                    e4 = t4.get(c4_k)
                    if e4 is not None:
                        p = e4[0].get(tgt, 0.0) + e4[1] * p

                total_nll_bits += -math.log2(max(p, 1e-12))

                cand = set(uni_top3)
                if e2 is not None: cand.update(e2[0].keys())
                if e3 is not None: cand.update(e3[0].keys())
                if e4 is not None: cand.update(e4[0].keys())
                b1p = b2p = b3p = -1.0
                b1 = b2 = b3 = -1
                for tok in cand:
                    pt = float(p_uni[tok])
                    if e2 is not None: pt = e2[0].get(tok, 0.0) + e2[1] * pt
                    if e3 is not None: pt = e3[0].get(tok, 0.0) + e3[1] * pt
                    if e4 is not None: pt = e4[0].get(tok, 0.0) + e4[1] * pt
                    if pt > b1p:
                        b3p, b3 = b2p, b2; b2p, b2 = b1p, b1; b1p, b1 = pt, tok
                    elif pt > b2p:
                        b3p, b3 = b2p, b2; b2p, b2 = pt, tok
                    elif pt > b3p:
                        b3p, b3 = pt, tok
                if b1 == tgt:
                    top1 += 1; top3 += 1
                elif b2 == tgt or b3 == tgt:
                    top3 += 1

            us_tok = (time.perf_counter() - t0) * 1e6 / max(1, n_val - 1)
            bpb = total_nll_bits / float(val_bytes)
            t1 = 100.0 * top1 / max(1, n_val - 1)
            t3 = 100.0 * top3 / max(1, n_val - 1)
            print(
                f"  MKN-4 BPE-8192 [{label:14s}] | Footprint: {kb:8.1f} KB ({n_entries:9,} ents) | "
                f"Val-100KB BPB: {bpb:6.3f} | Top-1: {t1:5.1f}% | Top-3: {t3:5.1f}% | {us_tok:6.1f} us/tok"
            )
            return kb

        unpruned_kb = score_tables([None, c1, c2, c3, c4], "Unpruned")

        # Count-ranked binary search pruning for exact byte caps
        all_items = []
        for n, d_cnt in ((2, c2), (3, c3), (4, c4)):
            for k, cnt in d_cnt.items():
                if cnt >= 2:
                    all_items.append((cnt, -n, n, k))
        all_items.sort(reverse=True)

        def measure_prefix(M: int):
            kept_l = [None, c1, {}, {}, {}]
            for idx in range(M):
                cnt, _, n, k = all_items[idx]
                kept_l[n][k] = cnt
            cont = [None, collections.Counter(), collections.Counter(), collections.Counter()]
            for k in kept_l[2]: cont[1][k & M1] += 1
            for k in kept_l[3]: cont[2][k & M2] += 1
            for k in kept_l[4]: cont[3][k & M3] += 1
            for n in (2, 3):
                for k, cnt in kept_l[n].items():
                    if k not in cont[n]:
                        cont[n][k] = cnt
            n_ents = V
            n_ctxs = 1
            for n in (2, 3, 4):
                src = kept_l[4] if n == 4 else cont[n]
                ctxs = set(k >> 13 for k in src)
                n_ctxs += len(ctxs)
                n_ents += len(src)
            return (n_ents * 6 + n_ctxs * 8) / 1024.0, kept_l

        for b_kb in budgets_kb:
            if unpruned_kb <= b_kb:
                continue
            lo, hi = 0, len(all_items)
            best_m = 0
            while lo <= hi:
                mid = (lo + hi) // 2
                kb_m, _ = measure_prefix(mid)
                if kb_m <= b_kb:
                    best_m = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            _, kept_best = measure_prefix(best_m)
            score_tables(kept_best, f"Pruned<={b_kb/1024:.0f}MB")


def get_wt103_50m_bpe1024():
    if os.path.exists(CACHE_WT103_1K):
        return torch.load(CACHE_WT103_1K, weights_only=False)
    # Ensure WT103 50MB text exists via BPE-8192 loader first
    _ = get_wikitext103_50m_bpe8192()
    b1k = get_wikitext2_bpe1024()
    bpe = FastHeapBPE(b1k["V"])
    bpe.vocab = b1k["vocab"]
    bpe.merges = b1k["merges"]
    bpe.char_to_id = b1k["char_to_id"]
    bpe.merge_rank = {p: i for i, p in enumerate(bpe.merges)}
    t0 = time.time()
    with open(WT103_50M_TXT, "r", encoding="utf-8") as f:
        raw = f.read()
    tr_ids = bpe.encode(raw)
    out = {"train_50m_ids": tr_ids, "train_50m_bytes": len(raw)}
    torch.save(out, CACHE_WT103_1K)
    print(f"Cached WT103 50MB BPE-1024 in {time.time()-t0:.1f}s ({len(tr_ids):,} toks, {len(raw)/len(tr_ids):.2f} B/tok)")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["mkn_wt2_8k", "mkn_wt103_8k", "tf_wt103_4mb"], required=True)
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--step_offset", type=int, default=0)
    parser.add_argument("--total_steps", type=int, default=7200)
    parser.add_argument("--load_ckpt", type=str, default=None)
    parser.add_argument("--save_ckpt", type=str, default=None)
    args = parser.parse_args()

    if args.mode == "mkn_wt2_8k":
        b = get_wikitext2_bpe8192()
        print("=" * 98)
        print(f"CONTROL: MODIFIED KNESER-NEY 4-GRAM ON WIKITEXT-2 BPE-8192 ({len(b['train_full_ids']):,} toks)")
        print("=" * 98)
        t0 = time.time()
        FastMKN4_13Bit(b["V"]).fit_and_eval_budgets(
            b["train_full_ids"], b["val_100k_ids"], b["val_100k_bytes"], budgets_kb=(4096.0, 8192.0)
        )
        print(f"Done in {time.time()-t0:.1f}s")
    elif args.mode == "mkn_wt103_8k":
        b2 = get_wikitext2_bpe8192()
        b103 = get_wikitext103_50m_bpe8192()
        print("=" * 98)
        print(f"CONTROL: MODIFIED KNESER-NEY 4-GRAM ON WIKITEXT-103 50MB BPE-8192 ({len(b103['train_50m_ids']):,} toks)")
        print("=" * 98)
        t0 = time.time()
        FastMKN4_13Bit(b2["V"]).fit_and_eval_budgets(
            b103["train_50m_ids"], b2["val_100k_ids"], b2["val_100k_bytes"], budgets_kb=(4096.0, 8192.0, 16384.0)
        )
        print(f"Done in {time.time()-t0:.1f}s")
    elif args.mode == "tf_wt103_4mb":
        b1k = get_wikitext2_bpe1024()
        b103 = get_wt103_50m_bpe1024()
        run_transformer_scale(
            "WT103 50MB / 4MB-FP32", b103["train_50m_ids"], b1k["val_100k_ids"], b1k["val_100k_bytes"],
            b1k["V"], b1k["vocab"], steps=args.steps, batch_size=12, d=144, n_layers=4, d_ff=448,
            dropout=0.0, load_ckpt=args.load_ckpt, save_ckpt=args.save_ckpt,
            step_offset=args.step_offset, total_steps=args.total_steps,
        )
