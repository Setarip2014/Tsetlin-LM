"""
Shared lossless Word-Boundary BPE-1024 tokenizer and exact WikiText-2 data-scaling splits
for v14 (Wall 1: Data-Scaling & Semantic Diversity Crossover).

All models (Modified Kneser-Ney, FP32 Causal Transformer, v12 Flat-POS Tsetlin-LM,
and v14 Hierarchical Semantic-Bottleneck Tsetlin-LM) share the bit-exact same:
  - Mixed-case printable-ASCII + newline WikiText-2 text (NO lowercasing!)
  - Word-Boundary BPE-1024 vocabulary (V=1024, trained strictly on WikiText-2 train)
  - 3 train data scales: 1.0 MB, 4.0 MB, and 10.9 MB (full train)
  - Held-out Val-100KB (exact first 100,000 bytes of official WikiText-2 validation split)
"""

import collections
import os
import re
import time
import numpy as np
import torch

TRAIN_TXT_PATH = "/tmp/wikitext2_train.txt"
VAL_TXT_PATH = "/tmp/wikitext2_val.txt"
CACHE_PATH = "/tmp/wt2_bpe1024_cache.pt"

TOKEN_RE = re.compile(r" ?[^\s]+|\n| +")


def normalize_ascii(text: str) -> str:
    """Keep exact mixed-case printable ASCII (32..126) + newline; replace non-ASCII with space."""
    return "".join(ch if (32 <= ord(ch) < 127 or ch == "\n") else " " for ch in text)


def load_wikitext2_raw() -> tuple[str, str]:
    if not (os.path.exists(TRAIN_TXT_PATH) and os.path.exists(VAL_TXT_PATH)):
        from datasets import load_dataset
        for split, out_p in [("train", TRAIN_TXT_PATH), ("validation", VAL_TXT_PATH)]:
            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
            txt = "".join(row["text"] for row in ds)
            with open(out_p, "w", encoding="utf-8") as f:
                f.write(txt)
    with open(TRAIN_TXT_PATH, "r", encoding="utf-8") as f:
        tr_raw = normalize_ascii(f.read())
    with open(VAL_TXT_PATH, "r", encoding="utf-8") as f:
        va_raw = normalize_ascii(f.read())
    return tr_raw, va_raw


class FastWordBoundaryBPE:
    """Lossless Word-Boundary BPE trained strictly over word-type counts for <3s speed on 10.9 MB."""

    def __init__(self, target_vocab: int = 1024):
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

        # Count unique word-boundary chunks
        chunk_counts = collections.Counter(TOKEN_RE.findall(text))
        word_syms: list[list[int]] = []
        word_cnts: list[int] = []
        for chunk, cnt in chunk_counts.items():
            if len(chunk) > 1 and chunk != "\n" and not chunk.isspace():
                word_syms.append([self.char_to_id[c] for c in chunk])
                word_cnts.append(cnt)

        # Build initial pair frequency table + inverted index (pair -> set of word indices)
        pair_freq = collections.Counter()
        pair_words: dict[tuple[int, int], set[int]] = collections.defaultdict(set)
        for wi, (syms, cnt) in enumerate(zip(word_syms, word_cnts)):
            for a, b in zip(syms, syms[1:]):
                p = (a, b)
                pair_freq[p] += cnt
                pair_words[p].add(wi)

        self.merges = []
        while len(self.vocab) < self.target_vocab and pair_freq:
            best_pair, best_cnt = pair_freq.most_common(1)[0]
            if best_cnt < 2:
                break
            new_id = len(self.vocab)
            a, b = best_pair
            self.vocab.append(self.vocab[a] + self.vocab[b])
            self.merges.append(best_pair)

            affected = list(pair_words.pop(best_pair, ()))
            pair_freq.pop(best_pair, None)

            for wi in affected:
                syms = word_syms[wi]
                cnt = word_cnts[wi]
                if len(syms) < 2:
                    continue
                # Subtract old pair counts for this word
                for x, y in zip(syms, syms[1:]):
                    p = (x, y)
                    if p != best_pair:
                        pair_freq[p] -= cnt
                        if pair_freq[p] <= 0:
                            pair_freq.pop(p, None)
                # Merge occurrences of (a, b) -> new_id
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
                # Add new pair counts and register inverted index
                for x, y in zip(out, out[1:]):
                    p = (x, y)
                    pair_freq[p] += cnt
                    pair_words[p].add(wi)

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


def get_wikitext2_bpe1024(force_rebuild: bool = False) -> dict:
    if not force_rebuild and os.path.exists(CACHE_PATH):
        return torch.load(CACHE_PATH, weights_only=False)

    t0 = time.time()
    tr_raw, va_raw = load_wikitext2_raw()
    bpe = FastWordBoundaryBPE(target_vocab=1024)
    bpe.train(tr_raw)

    # Exact byte-aligned scaling prefixes on train + exact Val-100KB held-out slice
    val_100k_txt = va_raw[:100_000]
    tr_1m_txt = tr_raw[:1_000_000]
    tr_4m_txt = tr_raw[:4_000_000]

    train_full_ids = bpe.encode(tr_raw)
    train_1m_ids = bpe.encode(tr_1m_txt)
    train_4m_ids = bpe.encode(tr_4m_txt)
    val_100k_ids = bpe.encode(val_100k_txt)

    # Strict losslessness verification
    assert bpe.decode(val_100k_ids) == val_100k_txt, "BPE round-trip mismatch on Val-100KB!"
    assert bpe.decode(train_1m_ids[:5000]) == tr_1m_txt[:len(bpe.decode(train_1m_ids[:5000]))]

    tok_byte_lens = np.array([len(s.encode("utf-8")) for s in bpe.vocab], dtype=np.int32)
    bundle = {
        "vocab": bpe.vocab,
        "merges": bpe.merges,
        "char_to_id": bpe.char_to_id,
        "tok_byte_lens": tok_byte_lens,
        "V": len(bpe.vocab),
        "train_1m_ids": train_1m_ids,
        "train_1m_bytes": len(tr_1m_txt),
        "train_4m_ids": train_4m_ids,
        "train_4m_bytes": len(tr_4m_txt),
        "train_full_ids": train_full_ids,
        "train_full_bytes": len(tr_raw),
        "val_100k_ids": val_100k_ids,
        "val_100k_bytes": len(val_100k_txt),
    }
    torch.save(bundle, CACHE_PATH)
    print(
        f"Built & cached WikiText-2 BPE-{bundle['V']} in {time.time() - t0:.1f}s | "
        f"1MB={len(train_1m_ids):,} toks | 4MB={len(train_4m_ids):,} toks | "
        f"Full(10.9MB)={len(train_full_ids):,} toks ({len(tr_raw)/len(train_full_ids):.2f} B/tok) | "
        f"Val-100KB={len(val_100k_ids):,} toks ({len(val_100k_txt)/len(val_100k_ids):.2f} B/tok)"
    )
    return bundle


if __name__ == "__main__":
    b = get_wikitext2_bpe1024(force_rebuild=True)
    print("Sample merges (first 15):", [b["vocab"][len(b["char_to_id"]) + i] for i in range(15)])
    print("Sample merges (last 15):", b["vocab"][-15:])
