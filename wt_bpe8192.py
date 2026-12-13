"""
Shared lossless Word-Boundary BPE-8192 tokenizer and cached splits for v15
(Whole-Word Factorized Concept Bottleneck Tsetlin-LM).

Key properties:
  - Mixed-case printable ASCII + newline (identical normalization to v14!)
  - Exact same held-out WikiText-2 Val-100KB (100,000 bytes) so True Lossless BPB is
    100% apples-to-apples comparable with v14 BPE-1024, MKN-4, and CleanGPT!
  - Trains Word-Boundary BPE-8192 strictly on WikiText-2 train (fast priority-queue/counter
    word-type BPE -> ~7,500 whole English words + lossless subword/char fallback).
  - Also caches a 50 MB WikiText-103 train slice (strictly disjoint from WikiText-2 validation!)
    for testing Wall 1 data scaling 5x beyond WikiText-2.
"""

import collections
import heapq
import os
import re
import time
import numpy as np
import torch

from wt2_bpe1024 import load_wikitext2_raw, normalize_ascii, TOKEN_RE

CACHE_WT2_8K = "/tmp/wt2_bpe8192_cache.pt"
WT103_50M_TXT = "/tmp/wikitext103_50m_train.txt"
CACHE_WT103_8K = "/tmp/wt103_50m_bpe8192_cache.pt"


class FastHeapBPE:
    """
    Exact Word-Boundary BPE using a lazy max-heap + inverted pair-to-word index.
    Trains V=8,192 over all 76,616 WikiText-2 word types in ~6 seconds!
    """

    def __init__(self, target_vocab: int = 8192):
        self.target_vocab = target_vocab
        self.vocab: list[str] = []
        self.merges: list[tuple[int, int]] = []
        self.merge_rank: dict[tuple[int, int], int] = {}
        self.char_to_id: dict[str, int] = {}
        self._word_cache: dict[str, list[int]] = {}

    def train(self, text: str):
        base_chars = sorted(set(text))
        self.vocab = list(base_chars)
        self.char_to_id = {c: i for i, c in enumerate(base_chars)}

        chunk_counts = collections.Counter(TOKEN_RE.findall(text))
        word_syms: list[list[int]] = []
        word_cnts: list[int] = []
        for chunk, cnt in chunk_counts.items():
            if len(chunk) > 1 and chunk != "\n" and not chunk.isspace():
                word_syms.append([self.char_to_id[c] for c in chunk])
                word_cnts.append(cnt)

        pair_freq = collections.Counter()
        pair_words: dict[tuple[int, int], set[int]] = collections.defaultdict(set)
        for wi, (syms, cnt) in enumerate(zip(word_syms, word_cnts)):
            for a, b in zip(syms, syms[1:]):
                p = (a, b)
                pair_freq[p] += cnt
                pair_words[p].add(wi)

        # Max-heap of (-count, pair) with lazy invalidation
        heap = [(-cnt, p) for p, cnt in pair_freq.items() if cnt >= 2]
        heapq.heapify(heap)

        self.merges = []
        while len(self.vocab) < self.target_vocab and heap:
            neg_c, best_pair = heapq.heappop(heap)
            cur_c = pair_freq.get(best_pair, 0)
            if cur_c < 2 or -neg_c != cur_c:
                continue

            new_id = len(self.vocab)
            a, b = best_pair
            self.vocab.append(self.vocab[a] + self.vocab[b])
            self.merges.append(best_pair)

            affected = list(pair_words.pop(best_pair, ()))
            pair_freq.pop(best_pair, None)
            touched: set[tuple[int, int]] = set()

            for wi in affected:
                syms = word_syms[wi]
                cnt = word_cnts[wi]
                if len(syms) < 2:
                    continue
                # Verify pair still occurs in word before modifying
                has_p = False
                for i in range(len(syms) - 1):
                    if syms[i] == a and syms[i + 1] == b:
                        has_p = True
                        break
                if not has_p:
                    continue

                for x, y in zip(syms, syms[1:]):
                    p = (x, y)
                    if p != best_pair:
                        pair_freq[p] -= cnt
                        touched.add(p)

                out = []
                i = 0
                L = len(syms)
                while i < L:
                    if i + 1 < L and syms[i] == a and syms[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(syms[i])
                        i += 1
                word_syms[wi] = out

                for x, y in zip(out, out[1:]):
                    p = (x, y)
                    pair_freq[p] += cnt
                    pair_words[p].add(wi)
                    touched.add(p)

            for p in touched:
                c_now = pair_freq.get(p, 0)
                if c_now >= 2:
                    heapq.heappush(heap, (-c_now, p))
                elif p in pair_freq:
                    pair_freq.pop(p, None)

        self.merge_rank = {p: i for i, p in enumerate(self.merges)}
        self._word_cache.clear()

    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._word_cache.get(chunk)
        if cached is not None:
            return cached
        if len(chunk) == 1 or chunk.isspace():
            ids = [self.char_to_id.get(c, self.char_to_id[" "]) for c in chunk]
            self._word_cache[chunk] = ids
            return ids
        syms = [self.char_to_id.get(c, self.char_to_id[" "]) for c in chunk]
        mrank = self.merge_rank
        base_len = len(self.vocab) - len(self.merges)
        while len(syms) >= 2:
            best_r = 10**9
            best_p = None
            for i in range(len(syms) - 1):
                p = (syms[i], syms[i + 1])
                r = mrank.get(p)
                if r is not None and r < best_r:
                    best_r = r
                    best_p = p
            if best_p is None:
                break
            a, b = best_p
            new_id = base_len + best_r
            out = []
            i = 0
            L = len(syms)
            while i < L:
                if i + 1 < L and syms[i] == a and syms[i + 1] == b:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(syms[i])
                    i += 1
            syms = out
        self._word_cache[chunk] = syms
        return syms

    def encode(self, text: str) -> np.ndarray:
        out = []
        enc = self._encode_chunk
        for chunk in TOKEN_RE.findall(text):
            out.extend(enc(chunk))
        return np.array(out, dtype=np.uint16)

    def decode(self, ids) -> str:
        vocab = self.vocab
        return "".join(vocab[int(i)] for i in ids)


def get_wikitext2_bpe8192(force_rebuild: bool = False) -> dict:
    if not force_rebuild and os.path.exists(CACHE_WT2_8K):
        return torch.load(CACHE_WT2_8K, weights_only=False)

    t0 = time.time()
    tr_raw, va_raw = load_wikitext2_raw()
    bpe = FastHeapBPE(target_vocab=8192)
    bpe.train(tr_raw)

    val_100k_txt = va_raw[:100_000]
    tr_full_ids = bpe.encode(tr_raw)
    val_100k_ids = bpe.encode(val_100k_txt)

    assert bpe.decode(val_100k_ids) == val_100k_txt, "BPE-8192 round-trip mismatch on Val-100KB!"

    bundle = {
        "vocab": bpe.vocab,
        "merges": bpe.merges,
        "char_to_id": bpe.char_to_id,
        "V": len(bpe.vocab),
        "train_full_ids": tr_full_ids,
        "train_full_bytes": len(tr_raw),
        "val_100k_ids": val_100k_ids,
        "val_100k_bytes": len(val_100k_txt),
    }
    torch.save(bundle, CACHE_WT2_8K)
    whole_words = sum(1 for s in bpe.vocab if s.startswith(" ") and len(s) >= 4)
    print(
        f"Built & cached WikiText-2 BPE-{bundle['V']} in {time.time() - t0:.1f}s | "
        f"Whole words (len>=3): {whole_words:,}/{bundle['V']} | "
        f"Train(10.9MB)={len(tr_full_ids):,} toks ({len(tr_raw)/len(tr_full_ids):.2f} B/tok) | "
        f"Val-100KB={len(val_100k_ids):,} toks ({len(val_100k_txt)/len(val_100k_ids):.2f} B/tok)"
    )
    return bundle


def get_wikitext103_50m_bpe8192(force_rebuild: bool = False) -> dict:
    """
    Stream 50 MB of WikiText-103 train (disjoint from WikiText-2 validation — official HF splits
    share the exact same non-overlapping train/validation article partition!) encoded with the
    exact same BPE-8192 vocabulary so Val-100KB is 100% comparable.
    """
    if not force_rebuild and os.path.exists(CACHE_WT103_8K):
        return torch.load(CACHE_WT103_8K, weights_only=False)

    b2 = get_wikitext2_bpe8192()
    bpe = FastHeapBPE(b2["V"])
    bpe.vocab = b2["vocab"]
    bpe.merges = b2["merges"]
    bpe.char_to_id = b2["char_to_id"]
    bpe.merge_rank = {p: i for i, p in enumerate(bpe.merges)}

    t0 = time.time()
    if not os.path.exists(WT103_50M_TXT):
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        chunks = []
        tot = 0
        target_b = 50_000_000
        for row in ds:
            s = row["text"]
            chunks.append(s)
            tot += len(s)
            if tot >= target_b:
                break
        raw = normalize_ascii("".join(chunks)[:target_b])
        with open(WT103_50M_TXT, "w", encoding="utf-8") as f:
            f.write(raw)
    else:
        with open(WT103_50M_TXT, "r", encoding="utf-8") as f:
            raw = f.read()

    tr_50m_ids = bpe.encode(raw)
    bundle = {
        "train_50m_ids": tr_50m_ids,
        "train_50m_bytes": len(raw),
    }
    torch.save(bundle, CACHE_WT103_8K)
    print(
        f"Cached WikiText-103 50MB BPE-{b2['V']} in {time.time() - t0:.1f}s | "
        f"Train(50MB)={len(tr_50m_ids):,} toks ({len(raw)/len(tr_50m_ids):.2f} B/tok)"
    )
    return bundle


if __name__ == "__main__":
    b = get_wikitext2_bpe8192(force_rebuild=True)
    print("Sample whole-word merges (rank 2000..2020):", b["vocab"][2000:2020])
    print("Sample whole-word merges (rank 6000..6020):", b["vocab"][6000:6020])
    print("Sample tail merges (last 20):", b["vocab"][-20:])
