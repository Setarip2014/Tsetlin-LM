"""
Interpolated Modified Kneser-Ney (Chen & Goodman 1999) N-Gram Control Benchmark
on the EXACT same 606k BPE-512 TinyStories split & 12,000-byte validation slice
as v10 Tsetlin-LM and the ~266k Ternary/FP32 Gated-DeltaNet controls.

Evaluates:
  - Unpruned Modified Kneser-Ney (orders 3, 4, 5, 6)
  - Size-matched pruned Modified Kneser-Ney (~250 KB matching v10 |W|>=6 = 251.6 KB,
    and ~442 KB matching v10 |W|>=4 = 442.7 KB) via count-cutoff & top-K transition pruning
  - Exact probability normalization check (sum_v P(v|h) == 1.0)
  - Val-2KB (711 toks / 2,048 B) & Val-12KB (4,036 toks / 11,985 B) True Lossless BPB, Top-1, Top-3
  - CPU single-token decode latency (us/tok)
  - Greedy generation on the exact 4 prompts incl. "boy named max." pronoun check
"""

import argparse
import collections
import math
import time

from tsetlin_lm_v10_deep_pos import WordBoundaryBPE, load_tinystories_text


class ModifiedKneserNeyLM:
    """
    Exact Interpolated Modified Kneser-Ney (Chen & Goodman 1999) n-gram model.
    Supports exact order-n training, optional size-matched transition pruning (with exact
    recomputed backoff normalization), streaming evaluation, and greedy generation.
    """
    def __init__(self, order: int, V: int):
        self.order = order
        self.V = V
        # counts[k][ctx] = Counter({next_tok: count}) for k in 1..order (ctx length = k-1)
        # For k < order, these store Kneser-Ney continuation counts N_1+(• ctx w).
        self.counts = [collections.defaultdict(collections.Counter) for _ in range(order + 1)]
        self.D = [None] * (order + 1)          # (D1, D2, D3+) per order k
        self.totals = [{} for _ in range(order + 1)]
        self.gammas = [{} for _ in range(order + 1)]
        self.unigram_p = [1.0 / V] * V

    @staticmethod
    def _estimate_discounts(ctx_map):
        n1 = n2 = n3 = n4 = 0
        for ctr in ctx_map.values():
            for c in ctr.values():
                if c == 1:
                    n1 += 1
                elif c == 2:
                    n2 += 1
                elif c == 3:
                    n3 += 1
                elif c == 4:
                    n4 += 1
        if n1 == 0 or n2 == 0:
            return (0.75, 0.75, 0.75)
        Y = n1 / (n1 + 2.0 * n2)
        D1 = max(0.05, min(0.95, 1.0 - 2.0 * Y * (n2 / max(1, n1))))
        D2 = max(0.05, min(1.95, 2.0 - 3.0 * Y * (n3 / max(1, n2)))) if n3 > 0 else min(1.5, D1)
        D3 = max(0.05, min(2.95, 3.0 - 4.0 * Y * (n4 / max(1, n3)))) if (n3 > 0 and n4 > 0) else min(2.0, D2)
        return (D1, D2, D3)

    def _finalize_tables(self):
        # 1. Estimate Modified Kneser-Ney discounts per order and precompute totals & backoff gammas
        for k in range(1, self.order + 1):
            D1, D2, D3 = self._estimate_discounts(self.counts[k])
            self.D[k] = (D1, D2, D3)
            tot_map = {}
            gam_map = {}
            for ctx, ctr in self.counts[k].items():
                tot = 0
                n1 = n2 = n3p = 0
                for c in ctr.values():
                    tot += c
                    if c == 1:
                        n1 += 1
                    elif c == 2:
                        n2 += 1
                    else:
                        n3p += 1
                if tot > 0:
                    tot_map[ctx] = tot
                    gam_map[ctx] = (D1 * n1 + D2 * n2 + D3 * n3p) / tot
            self.totals[k] = tot_map
            self.gammas[k] = gam_map

        # 2. Precompute smoothed unigram continuation distribution (interpolated with uniform 1/V)
        u_ctr = self.counts[1].get((), {})
        u_tot = self.totals[1].get((), 0)
        u_gam = self.gammas[1].get((), 1.0)
        D1, D2, D3 = self.D[1]
        uni_floor = u_gam / self.V
        for w in range(self.V):
            c = u_ctr.get(w, 0)
            if c == 0 or u_tot == 0:
                self.unigram_p[w] = uni_floor
            else:
                d = D1 if c == 1 else (D2 if c == 2 else D3)
                self.unigram_p[w] = max(0.0, c - d) / u_tot + uni_floor

    def fit(self, tr_ids: list[int], tok: WordBoundaryBPE):
        """Train exact Modified Kneser-Ney respecting story boundaries ('\\n\\n')."""
        # Split training tokens into stories so n-grams never cross unrelated stories
        stories = []
        cur = []
        for tid in tr_ids:
            cur.append(tid)
            if "\n\n" in tok.tok_strs[tid]:
                stories.append(cur)
                cur = []
        if cur:
            stories.append(cur)

        # Collect raw n-gram counts for all orders 1..order
        raw_counts = [collections.defaultdict(collections.Counter) for _ in range(self.order + 1)]
        for st in stories:
            n_st = len(st)
            for i in range(n_st):
                w = st[i]
                max_k = min(self.order, i + 1)
                for k in range(1, max_k + 1):
                    ctx = tuple(st[i - k + 1 : i])
                    raw_counts[k][ctx][w] += 1

        # Highest order uses raw counts; lower orders 1..order-1 use exact Kneser-Ney continuation counts
        self.counts[self.order] = raw_counts[self.order]
        for k in range(self.order - 1, 0, -1):
            # Continuation count N_1+(• ctx w) = number of unique left-prefix tokens preceding (ctx, w)
            cont = collections.defaultdict(collections.Counter)
            for higher_ctx, ctr in raw_counts[k + 1].items():
                lower_ctx = higher_ctx[1:]  # drop leftmost token
                for w in ctr.keys():
                    cont[lower_ctx][w] += 1
            self.counts[k] = cont

        self._finalize_tables()

    def clone_pruned_by_budget(self, target_kb: float):
        """
        Prune higher-order n-gram transitions (keeping all unigrams intact) to hit target_kb
        using highest-count transition retention (keeps the most informative entries across orders 2..n),
        then recompute exact Modified Kneser-Ney discounts & backoff weights so sum_v P(v|h) == 1.0!
        """
        # Footprint model (exact apples-to-apples with v10's sparse accounting):
        #   3,072 B BPE-512 table + 4 B per unique context node (trie header + fp16 backoff)
        #   + 3 B per stored transition (uint16 tok_id + uint8 quantized log-prob)
        target_bytes = int(target_kb * 1024) - 3072
        # Gather all order >= 2 transitions with their count & order
        all_items = []
        for k in range(2, self.order + 1):
            for ctx, ctr in self.counts[k].items():
                for w, c in ctr.items():
                    # Tie-break higher count first, then lower order (broader coverage per byte)
                    all_items.append((c, -k, k, ctx, w))
        all_items.sort(reverse=True)

        pruned = ModifiedKneserNeyLM(self.order, self.V)
        # Always retain all unigrams (order 1: <= 512 entries ~= 1.5 KB)
        pruned.counts[1] = collections.defaultdict(collections.Counter)
        for ctx, ctr in self.counts[1].items():
            pruned.counts[1][ctx] = collections.Counter(ctr)

        used_bytes = 4 + len(pruned.counts[1][()]) * 3
        seen_ctxs = set()
        for c, _, k, ctx, w in all_items:
            key = (k, ctx)
            extra = 3 + (0 if key in seen_ctxs else 4)
            if used_bytes + extra > target_bytes:
                break
            pruned.counts[k][ctx][w] = c
            seen_ctxs.add(key)
            used_bytes += extra

        pruned._finalize_tables()
        return pruned

    def footprint_report(self):
        n_ctx = sum(len(self.counts[k]) for k in range(1, self.order + 1))
        n_trans = sum(len(ctr) for k in range(1, self.order + 1) for ctr in self.counts[k].values())
        # Compact KenLM-style trie accounting (matching v10's 3 B/weight + BPE table):
        #   4 B/context (node header + fp16 backoff) + 3 B/transition (uint16 tok + uint8 qprob) + 3 KB BPE
        compact_kb = (n_ctx * 4 + n_trans * 3 + 3072) / 1024.0
        return n_ctx, n_trans, compact_kb

    def full_probs(self, history: tuple[int, ...]) -> list[float]:
        """Compute exact normalized probability vector P(0..V-1 | history) via interpolated MKN."""
        p = list(self.unigram_p)
        max_k = min(self.order, len(history) + 1)
        for k in range(2, max_k + 1):
            ctx = history[-(k - 1):]
            tot = self.totals[k].get(ctx)
            if not tot:
                continue
            gam = self.gammas[k][ctx]
            # Scale lower-order distribution by backoff gamma
            for w in range(self.V):
                p[w] *= gam
            D1, D2, D3 = self.D[k]
            inv_tot = 1.0 / tot
            for w, c in self.counts[k][ctx].items():
                d = D1 if c == 1 else (D2 if c == 2 else D3)
                p[w] += (c - d) * inv_tot
        return p

    def eval_streaming(self, va_ids: list[int], tok: WordBoundaryBPE, start_idx: int = 6):
        """Exact causal streaming evaluation matching v10 & Gated-DeltaNet (story reset on '\\n\\n')."""
        total_bits_2k = total_bits_all = 0.0
        bytes_2k = bytes_all = 0
        toks_2k = toks_all = 0
        c1_2k = c3_2k = c1_all = c3_all = 0
        done_2k = False

        # Sanity-check exact probability normalization on first 10 contexts
        max_norm_err = 0.0
        hist = list(va_ids[:start_idx])
        for t in range(start_idx, len(va_ids)):
            # Reset history on story boundary '\n\n'
            if "\n\n" in tok.tok_strs[va_ids[t - 1]]:
                hist = [va_ids[t - 1]]
            ctx_h = tuple(hist[-(self.order - 1):]) if self.order > 1 else ()
            probs = self.full_probs(ctx_h)
            if toks_all < 10:
                max_norm_err = max(max_norm_err, abs(sum(probs) - 1.0))

            target = va_ids[t]
            nll_bits = -math.log2(max(probs[target], 1e-12))
            b_len = tok.tok_lens[target]

            # Exact Top-1 and Top-3
            top3 = sorted(range(self.V), key=probs.__getitem__, reverse=True)[:3]
            hit1 = int(top3[0] == target)
            hit3 = int(target in top3)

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

            hist.append(target)

        assert max_norm_err < 1e-9, f"Probability distribution not normalized! err={max_norm_err}"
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

    def benchmark_decode_us(self, tok: WordBoundaryBPE, n_tokens: int = 200) -> float:
        ids = tok.encode("once upon a time, there was a little girl named lily.")
        for _ in range(20):
            p = self.full_probs(tuple(ids[-(self.order - 1):]))
            ids.append(max(range(self.V), key=p.__getitem__))
        t0 = time.perf_counter()
        for _ in range(n_tokens):
            p = self.full_probs(tuple(ids[-(self.order - 1):]))
            ids.append(max(range(self.V), key=p.__getitem__))
        return (time.perf_counter() - t0) * 1e6 / n_tokens

    def generate_greedy(self, seed_text: str, tok: WordBoundaryBPE, length_toks: int = 55) -> str:
        ids = tok.encode(seed_text.lower().rstrip(" "))
        for step_i in range(length_toks):
            p = self.full_probs(tuple(ids[-(self.order - 1):]))
            nxt = max(range(self.V), key=p.__getitem__)
            ids.append(nxt)
            if "\n\n" in tok.tok_strs[nxt] and step_i >= 35:
                break
        return tok.decode(ids).strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, default=None)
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
        f"Train: {len(tr_text):,}B ({len(tr_ids):,} toks) | Val: {len(va_text):,}B ({len(va_ids):,} toks)\n"
    )

    best_model = None
    best_bpb = 999.0
    models = {}
    for order in (3, 4, 5, 6):
        t0 = time.time()
        lm = ModifiedKneserNeyLM(order=order, V=tok.V)
        lm.fit(tr_ids, tok)
        res = lm.eval_streaming(va_ids, tok, start_idx=6)
        n_ctx, n_tr, kb = lm.footprint_report()
        us_tok = lm.benchmark_decode_us(tok, n_tokens=200)
        print(
            f"Unpruned MKN-{order} | Ctx: {n_ctx:7,d} | Trans: {n_tr:7,d} | Trie: {kb:7.1f} KB | "
            f"Val-2KB: {res['bpb_2k']:.3f} (T1 {res['top1_2k']:4.1f}%, T3 {res['top3_2k']:4.1f}%) | "
            f"Val-12KB: {res['bpb_all']:.3f} (T1 {res['top1_all']:4.1f}%, T3 {res['top3_all']:4.1f}%) | "
            f"{us_tok:5.0f} us/tok | {time.time()-t0:.1f}s"
        )
        models[order] = lm
        if res["bpb_all"] < best_bpb:
            best_bpb = res["bpb_all"]
            best_model = (order, lm)

    print("\n--- Size-Matched Pruned Modified Kneser-Ney Controls (Exact Re-Normalized Backoff) ---")
    for order in (3, 4, 5):
        for budget_kb in (251.6, 442.7):
            p_lm = models[order].clone_pruned_by_budget(budget_kb)
            res = p_lm.eval_streaming(va_ids, tok, start_idx=6)
            n_ctx, n_tr, kb = p_lm.footprint_report()
            us_tok = p_lm.benchmark_decode_us(tok, n_tokens=200)
            print(
                f"Pruned MKN-{order} @ {kb:5.1f} KB | Ctx: {n_ctx:6,d} | Trans: {n_tr:6,d} | "
                f"Val-2KB: {res['bpb_2k']:.3f} (T1 {res['top1_2k']:4.1f}%, T3 {res['top3_2k']:4.1f}%) | "
                f"Val-12KB: {res['bpb_all']:.3f} (T1 {res['top1_all']:4.1f}%, T3 {res['top3_all']:4.1f}%) | "
                f"{us_tok:5.0f} us/tok"
            )

    best_ord, lm_best = best_model
    print(f"\n--- Greedy Generation Check (Best Unpruned MKN-{best_ord}) ---")
    for p in [
        "once upon a time,",
        "one day,",
        "once upon a time, there was a little girl named lily.",
        "once upon a time, there was a little boy named max.",
    ]:
        print(f"  [MKN-{best_ord}] {p!r} -> {lm_best.generate_greedy(p, tok, length_toks=55)}")
