#!/usr/bin/env python3
"""
Prepare TinyStories SentencePiece BPE-512 train (~6.4M tokens) and held-out
val (100K tokens) binary token files, verify exact Unigram & Smoothed Bigram
BPB floors, and build the 9-level frequency-balanced SemFreq binary tree
(511 internal nodes, 512 leaves, exact depth 9).
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import sentencepiece as spm

HD_DIR = Path(__file__).resolve().parent
DATA_DIR = HD_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"
VAL_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"

RAW_TRAIN = DATA_DIR / "tinystories_train_raw.txt"
RAW_VAL = DATA_DIR / "tinystories_val_raw.txt"
SPM_PREFIX = DATA_DIR / "spm_bpe512"
TRAIN_BIN = DATA_DIR / "train_bpe512.u16"
VAL_BIN = DATA_DIR / "val_bpe512.u16"
TREE_BIN = DATA_DIR / "semfreq_tree.bin"
META_JSON = DATA_DIR / "data_meta.json"

TARGET_TRAIN_TOKENS = 6_400_000
TARGET_VAL_TOKENS = 100_000
VOCAB_SIZE = 512

_NON_ASCII = re.compile(r"[^\n\x20-\x7e]")


def download_range(url: str, out_path: Path, n_bytes: int) -> None:
    if out_path.exists() and out_path.stat().st_size >= n_bytes // 2:
        print(f"[data] Reusing existing {out_path} ({out_path.stat().st_size:,} B)")
        return
    print(f"[data] Downloading first {n_bytes:,} B of {url} -> {out_path}")
    cmd = ["curl", "-sSL", "-r", f"0-{n_bytes - 1}", "-o", str(out_path), url]
    subprocess.run(cmd, check=True)
    print(f"[data] Downloaded {out_path.stat().st_size:,} B")


def parse_stories(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    parts = text.split("<|endoftext|>")
    # Drop final partial story cut off by HTTP range
    if len(parts) > 1:
        parts = parts[:-1]
    stories = []
    for p in parts:
        s = _NON_ASCII.sub(" ", p).strip()
        if len(s) >= 20:
            stories.append(s)
    return stories


def train_spm(stories: list[str], prefix: Path, vocab_size: int = 512) -> spm.SentencePieceProcessor:
    model_file = Path(f"{prefix}.model")
    if not model_file.exists():
        sample_txt = DATA_DIR / "spm_sample.txt"
        # Use first ~2 MB of stories for fast, representative BPE-512 training
        acc = []
        total = 0
        for s in stories:
            acc.append(s)
            total += len(s) + 1
            if total >= 2_500_000:
                break
        sample_txt.write_text("\n".join(acc) + "\n", encoding="utf-8")
        print(f"[spm] Training SentencePiece BPE vocab={vocab_size} on {total:,} chars...")
        spm.SentencePieceTrainer.train(
            input=str(sample_txt),
            model_prefix=str(prefix),
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=1.0,
            byte_fallback=False,
            normalization_rule_name="identity",
            add_dummy_prefix=True,
            unk_id=0,
            bos_id=1,
            eos_id=2,
            pad_id=-1,
            minloglevel=2,
        )
    sp = spm.SentencePieceProcessor()
    sp.load(str(model_file))
    assert sp.get_piece_size() == vocab_size
    return sp


def encode_stories_to_limit(sp: spm.SentencePieceProcessor, stories: list[str], limit_tokens: int) -> tuple[np.ndarray, int, int]:
    """Encode stories separated by EOS (id=2) up to limit_tokens. Returns (ids, total_utf8_bytes, n_stories)."""
    eos_id = sp.eos_id()
    ids: list[int] = []
    total_bytes = 0
    n_stories = 0
    # Compute exact decoded byte length per token for accurate BPB accounting
    # Note: we compute exact UTF-8 bytes of the exact tokenized stream (with \n\n for EOS)
    for s in stories:
        toks = sp.encode(s, out_type=int)
        if not toks:
            continue
        if len(ids) + len(toks) + 1 > limit_tokens:
            rem = limit_tokens - len(ids)
            if rem > 0:
                sub = toks[:rem]
                ids.extend(sub)
                total_bytes += len(sp.decode(sub).encode("utf-8"))
            break
        ids.extend(toks)
        ids.append(eos_id)
        total_bytes += len(sp.decode(toks).encode("utf-8")) + 2  # "\n\n" separator
        n_stories += 1
        if len(ids) >= limit_tokens:
            break
    arr = np.asarray(ids[:limit_tokens], dtype=np.uint16)
    return arr, total_bytes, n_stories


def compute_baselines(train_ids: np.ndarray, val_ids: np.ndarray, val_bytes: int, V: int) -> dict:
    # Unigram (Laplace smoothed)
    uni_cnt = np.bincount(train_ids, minlength=V).astype(np.float64) + 1.0
    uni_p = uni_cnt / uni_cnt.sum()
    # Evaluate on val_ids[1:] (predicting token t from context < t)
    tgt = val_ids[1:]
    uni_bits = -np.log2(uni_p[tgt]).sum()
    uni_bpb = float(uni_bits / val_bytes)
    uni_bpt = float(uni_bits / len(tgt))

    # Bigram (interpolated / add-alpha smoothed, grid-searched on small alpha to see standard floor)
    bi = np.zeros((V, V), dtype=np.float64)
    np.add.at(bi, (train_ids[:-1], train_ids[1:]), 1.0)
    row_sum = bi.sum(axis=1, keepdims=True)

    # Add-k smoothing with k=0.1 and interpolated Kneser-Ney / Witten-Bell style
    best_bi_bpb = 999.0
    best_desc = ""
    for alpha in (1.0, 0.5, 0.1, 0.05):
        p_bi = (bi + alpha * uni_p[None, :] * V) / (row_sum + alpha * V)
        bits = -np.log2(p_bi[val_ids[:-1], val_ids[1:]]).sum()
        bpb = float(bits / val_bytes)
        if bpb < best_bi_bpb:
            best_bi_bpb = bpb
            best_desc = f"dirichlet_alpha={alpha}"
    # Also standard add-1 Laplace bigram
    p_bi_lap = (bi + 1.0) / (row_sum + V)
    bi_lap_bpb = float(-np.log2(p_bi_lap[val_ids[:-1], val_ids[1:]]).sum() / val_bytes)

    # Exact naive uniform 9-bit depth-9 baseline
    unif_bpb = float((9.0 * len(tgt)) / val_bytes)

    return {
        "unigram_bpb": uni_bpb,
        "unigram_bpt": uni_bpt,
        "bigram_dirichlet_bpb": best_bi_bpb,
        "bigram_dirichlet_cfg": best_desc,
        "bigram_laplace_bpb": bi_lap_bpb,
        "uniform_9bit_bpb": unif_bpb,
        "avg_bytes_per_token": float(val_bytes / len(val_ids)),
    }


def build_semfreq_depth9_tree(train_ids: np.ndarray, V: int = 512) -> dict:
    """
    Build a balanced depth-9 SemFreq binary tree over V=512 leaves (511 internal nodes).
    Uses PPMI-SVD semantic embeddings (top-16 singular vectors of shifted bigram PPMI)
    and recursively splits each node into exact halves (n/2, n/2) along PC1 so every
    token has exact depth 9, with semantically related tokens grouped in subtrees and
    frequency-weighted PC1 orientation.
    """
    counts = np.bincount(train_ids, minlength=V).astype(np.float64)
    # Build co-occurrence matrix (window +-2) on first 2M tokens for fast semantic embeddings
    sub = train_ids[: min(len(train_ids), 2_000_000)]
    cooc = np.zeros((V, V), dtype=np.float64)
    for lag in (1, 2):
        np.add.at(cooc, (sub[:-lag], sub[lag:]), 1.0 / lag)
        np.add.at(cooc, (sub[lag:], sub[:-lag]), 1.0 / lag)
    tot = cooc.sum() + 1e-9
    row_s = cooc.sum(axis=1, keepdims=True) + 1e-9
    col_s = cooc.sum(axis=0, keepdims=True) + 1e-9
    pmi = np.log((cooc * tot) / (row_s * col_s) + 1e-12)
    ppmi = np.maximum(pmi, 0.0)
    U, S, _ = np.linalg.svd(ppmi, full_matrices=False)
    emb = U[:, :16] * np.sqrt(np.maximum(S[:16], 1e-12))[None, :]
    # Normalize embeddings
    norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
    emb = emb / norms

    w = counts + 1.0
    child_l: list[int] = []
    child_r: list[int] = []

    def pc1_proj(idxs: np.ndarray) -> np.ndarray:
        X = emb[idxs]
        wt = w[idxs]
        wt = wt / wt.sum()
        mu = (X * wt[:, None]).sum(axis=0, keepdims=True)
        Xc = X - mu
        # Weighted covariance top eigenvector
        cov = (Xc * wt[:, None]).T @ Xc
        eigvals, eigvecs = np.linalg.eigh(cov)
        v = eigvecs[:, -1]
        # Deterministic sign canonicalization
        if v[np.argmax(np.abs(v))] < 0:
            v = -v
        return Xc @ v

    def rec(idxs: np.ndarray, depth: int) -> int:
        n = len(idxs)
        if n == 1:
            return -(int(idxs[0]) + 1)
        nid = len(child_l)
        child_l.append(0)
        child_r.append(0)
        proj = pc1_proj(idxs)
        s = idxs[np.argsort(proj, kind="stable")]
        mid = n // 2
        # Orient so heavier frequency mass is consistently on left (branch 0)
        if w[s[mid:]].sum() > w[s[:mid]].sum():
            s = s[::-1]
        child_l[nid] = rec(s[:mid], depth + 1)
        child_r[nid] = rec(s[mid:], depth + 1)
        return nid

    rec(np.arange(V, dtype=np.int32), 0)
    assert len(child_l) == V - 1

    path_nodes = np.zeros((V, 9), dtype=np.uint16)
    path_bits = np.zeros((V, 9), dtype=np.uint8)

    def walk(u: int, depth: int, pn: list[int], pb: list[int]) -> None:
        if u < 0:
            tok = -(u + 1)
            assert depth == 9, f"Expected depth 9, got {depth}"
            path_nodes[tok, :] = pn
            path_bits[tok, :] = pb
            return
        pn.append(u)
        pb.append(0)
        walk(child_l[u], depth + 1, pn, pb)
        pb[-1] = 1
        walk(child_r[u], depth + 1, pn, pb)
        pn.pop()
        pb.pop()

    walk(0, 0, [], [])
    return {
        "child_l": np.asarray(child_l, dtype=np.int32),
        "child_r": np.asarray(child_r, dtype=np.int32),
        "path_nodes": path_nodes,
        "path_bits": path_bits,
    }


def save_tree_bin(tree: dict, out_path: Path) -> None:
    # Binary format:
    # uint32 magic = 0x54524539 ("TRE9")
    # uint32 V = 512, uint32 depth = 9
    # uint16 path_nodes[512][9]
    # uint8  path_bits[512][9]
    # int32  child_l[511], int32 child_r[511]
    with open(out_path, "wb") as f:
        f.write(struct.pack("<III", 0x54524539, 512, 9))
        f.write(tree["path_nodes"].astype("<u2").tobytes())
        f.write(tree["path_bits"].astype("<u1").tobytes())
        f.write(tree["child_l"].astype("<i4").tobytes())
        f.write(tree["child_r"].astype("<i4").tobytes())


def main() -> None:
    # ~24 MB train text yields ~8M BPE-512 tokens (plenty for 6.4M); ~1.5 MB val yields ~500K tokens
    download_range(TRAIN_URL, RAW_TRAIN, 24_000_000)
    download_range(VAL_URL, RAW_VAL, 1_500_000)

    train_stories = parse_stories(RAW_TRAIN)
    val_stories = parse_stories(RAW_VAL)
    print(f"[data] Parsed {len(train_stories):,} train stories, {len(val_stories):,} val stories")

    sp = train_spm(train_stories, SPM_PREFIX, VOCAB_SIZE)

    train_ids, train_bytes, n_tr = encode_stories_to_limit(sp, train_stories, TARGET_TRAIN_TOKENS)
    val_ids, val_bytes, n_va = encode_stories_to_limit(sp, val_stories, TARGET_VAL_TOKENS)

    print(f"[data] Train: {len(train_ids):,} tokens ({train_bytes:,} UTF-8 B, {n_tr:,} stories, {train_bytes/len(train_ids):.4f} B/tok)")
    print(f"[data] Val:   {len(val_ids):,} tokens ({val_bytes:,} UTF-8 B, {n_va:,} stories, {val_bytes/len(val_ids):.4f} B/tok)")

    train_ids.astype("<u2").tofile(TRAIN_BIN)
    val_ids.astype("<u2").tofile(VAL_BIN)

    baselines = compute_baselines(train_ids, val_ids, val_bytes, VOCAB_SIZE)
    print(f"[floors] Uniform 9-bit BPB: {baselines['uniform_9bit_bpb']:.4f}")
    print(f"[floors] Unigram BPB:       {baselines['unigram_bpb']:.4f} ({baselines['unigram_bpt']:.4f} bits/tok)")
    print(f"[floors] Bigram (Dir) BPB:  {baselines['bigram_dirichlet_bpb']:.4f} ({baselines['bigram_dirichlet_cfg']})")
    print(f"[floors] Bigram (Lap) BPB:  {baselines['bigram_laplace_bpb']:.4f}")

    tree = build_semfreq_depth9_tree(train_ids, VOCAB_SIZE)
    save_tree_bin(tree, TREE_BIN)
    print(f"[tree] Saved 9-level SemFreq balanced tree -> {TREE_BIN} ({TREE_BIN.stat().st_size:,} B)")

    # Verify root node frequency split balance
    counts = np.bincount(train_ids, minlength=VOCAB_SIZE)
    root_l = counts[tree["path_bits"][:, 0] == 0].sum()
    root_r = counts[tree["path_bits"][:, 0] == 1].sum()
    print(f"[tree] Root branch balance: left={root_l:,} ({100.0*root_l/(root_l+root_r):.1f}%), right={root_r:,} ({100.0*root_r/(root_l+root_r):.1f}%)")

    meta = {
        "vocab_size": VOCAB_SIZE,
        "train_tokens": int(len(train_ids)),
        "train_bytes": int(train_bytes),
        "val_tokens": int(len(val_ids)),
        "val_bytes": int(val_bytes),
        "train_stories": n_tr,
        "val_stories": n_va,
        "eos_id": int(sp.eos_id()),
        "baselines": baselines,
    }
    META_JSON.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[meta] Saved {META_JSON}")


if __name__ == "__main__":
    main()
